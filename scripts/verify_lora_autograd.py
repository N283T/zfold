#!/usr/bin/env python3
"""Cross-verify zfold's pure-Zig reverse-mode autograd & AdamW against PyTorch torch.autograd.

Usage:
    uv run --with torch python3 scripts/verify_lora_autograd.py

Compiles a temporary Zig driver directly against `src/lora.zig`, `src/optim.zig`,
and `src/autograd.zig`, feeds identical deterministic FP32 tensors to both Zig and
PyTorch, and asserts max |grad_zig - grad_torch| < 1e-5 for every primitive:
  1. Linear + LoRA (dx, dA, dB, dW, db)
  2. LayerNorm (dx, dgamma, dbeta)
  3. RMSNorm eps_outside=True (SF2 QK-norm) & eps_outside=False (dx, dw)
  4. SiLU & GELU (exact erf + tanh approximation)
  5. SwiGLU with LoRA on w1, w2, w3 (dx, dA1..3, dB1..3)
  6. MultiHeadAttention (SDPA + QK RMSNorm + ND-RoPE + window + LoRA)
  7. AdaLN-DiT Block (full SF2 DiTBlock + LoRA on all 5 linear layers)
  8. FlowMatchingLoss (velocity MSE + pairwise distance MSE)
  9. 10-step AdamW (decoupled weight decay + bias correction + grad clipping + LR schedule)
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parent.parent
TOL = 1e-5

ZIG_DRIVER = r'''
const std = @import("std");
const lora = @import("lora.zig");
const optim = @import("optim.zig");
const ag = @import("autograd.zig");

fn readF32Slice(allocator: std.mem.Allocator, val: std.json.Value) ![]f32 {
    const arr = val.array.items;
    const out = try allocator.alloc(f32, arr.len);
    for (arr, 0..) |v, i| {
        out[i] = switch (v) {
            .float => |f| @floatCast(f),
            .integer => |n| @floatFromInt(n),
            else => return error.InvalidInput,
        };
    }
    return out;
}

fn writeF32Array(w: anytype, key: []const u8, data: []const f32, first: *bool) !void {
    if (!first.*) try w.writeAll(",");
    first.* = false;
    try w.print("\"{s}\":[", .{key});
    for (data, 0..) |v, i| {
        if (i > 0) try w.writeAll(",");
        try w.print("{d:.9}", .{v});
    }
    try w.writeAll("]");
}

fn writeF32Scalar(w: anytype, key: []const u8, val: f32, first: *bool) !void {
    if (!first.*) try w.writeAll(",");
    first.* = false;
    try w.print("\"{s}\":{d:.9}", .{ key, val });
}

fn makeAdapter(a: std.mem.Allocator, name: []const u8, in_d: u32, out_d: u32, r: u32, alpha: f32, ad: []f32, bd: []f32) !lora.LayerAdapter {
    return .{
        .name = try a.dupe(u8, name),
        .in_dim = in_d,
        .out_dim = out_d,
        .rank = r,
        .alpha = alpha,
        .a = ad,
        .b = bd,
    };
}

pub fn main(init: std.process.Init) !void {
    const a = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(a);
    if (args.len < 3) return error.InvalidArgs;
    const in_text = try std.Io.Dir.cwd().readFileAlloc(io, args[1], a, .unlimited);
    var parsed = try std.json.parseFromSlice(std.json.Value, a, in_text, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    var out_buf: std.Io.Writer.Allocating = .init(a);
    defer out_buf.deinit();
    const w = &out_buf.writer;
    try w.writeAll("{");
    var top_first = true;

    // 1. Linear + LoRA
    {
        const o = root.get("linear_lora").?.object;
        const m: usize = @intCast(o.get("m").?.integer);
        const in_d: usize = @intCast(o.get("in_dim").?.integer);
        const out_d: usize = @intCast(o.get("out_dim").?.integer);
        const r: usize = @intCast(o.get("rank").?.integer);
        const alpha: f32 = @floatCast(o.get("alpha").?.float);
        const x = try readF32Slice(a, o.get("x").?);
        const wt = try readF32Slice(a, o.get("w").?);
        const bi = try readF32Slice(a, o.get("b").?);
        const la = try readF32Slice(a, o.get("lora_a").?);
        const lb = try readF32Slice(a, o.get("lora_b").?);
        const dy = try readF32Slice(a, o.get("dy").?);
        var ad = try makeAdapter(a, "lin", @intCast(in_d), @intCast(out_d), @intCast(r), alpha, la, lb);
        var lg = try ag.LoraGrad.init(a, &ad);
        const lin = ag.LinearRef{ .w = wt, .b = bi, .in_dim = in_d, .out_dim = out_d, .adapter = &ad, .grad = &lg };
        const y = try a.alloc(f32, m * out_d);
        const h = try a.alloc(f32, m * r);
        const tmp = try a.alloc(f32, m * r);
        const dx = try a.alloc(f32, m * in_d);
        const dw = try a.alloc(f32, out_d * in_d);
        const db = try a.alloc(f32, out_d);
        @memset(dw, 0);
        @memset(db, 0);
        ag.linearForward(lin, x, y, m, h, tmp);
        ag.linearBackward(lin, x, dy, m, h, dx, false, dw, db, tmp);
        if (!top_first) try w.writeAll(",");
        top_first = false;
        try w.writeAll("\"linear_lora\":{");
        var f = true;
        try writeF32Array(w, "y", y, &f);
        try writeF32Array(w, "dx", dx, &f);
        try writeF32Array(w, "dw", dw, &f);
        try writeF32Array(w, "db", db, &f);
        try writeF32Array(w, "da", lg.da, &f);
        try writeF32Array(w, "db_lora", lg.db, &f);
        try w.writeAll("}");
    }

    // 2. LayerNorm
    {
        const o = root.get("layernorm").?.object;
        const rows: usize = @intCast(o.get("rows").?.integer);
        const dim: usize = @intCast(o.get("dim").?.integer);
        const eps: f32 = @floatCast(o.get("eps").?.float);
        const x = try readF32Slice(a, o.get("x").?);
        const g = try readF32Slice(a, o.get("gamma").?);
        const b = try readF32Slice(a, o.get("beta").?);
        const dy = try readF32Slice(a, o.get("dy").?);
        const y = try a.alloc(f32, rows * dim);
        const dx = try a.alloc(f32, rows * dim);
        const dg = try a.alloc(f32, dim);
        const db = try a.alloc(f32, dim);
        @memset(dg, 0);
        @memset(db, 0);
        ag.layerNormForward(x, g, b, y, null, null, rows, dim, eps);
        ag.layerNormBackward(x, g, dy, dx, dg, db, rows, dim, eps, false);
        try w.writeAll(",\"layernorm\":{");
        var f = true;
        try writeF32Array(w, "y", y, &f);
        try writeF32Array(w, "dx", dx, &f);
        try writeF32Array(w, "dg", dg, &f);
        try writeF32Array(w, "db", db, &f);
        try w.writeAll("}");
    }

    // 3. RMSNorm (both eps_outside=true and false)
    inline for (.{ "rmsnorm_out", "rmsnorm_in" }, .{ true, false }) |key, eps_out| {
        const o = root.get(key).?.object;
        const rows: usize = @intCast(o.get("rows").?.integer);
        const dim: usize = @intCast(o.get("dim").?.integer);
        const eps: f32 = @floatCast(o.get("eps").?.float);
        const x = try readF32Slice(a, o.get("x").?);
        const wt = try readF32Slice(a, o.get("w").?);
        const dy = try readF32Slice(a, o.get("dy").?);
        const y = try a.alloc(f32, rows * dim);
        const dx = try a.alloc(f32, rows * dim);
        const dw = try a.alloc(f32, dim);
        @memset(dw, 0);
        ag.rmsNormForward(x, wt, y, rows, dim, eps, eps_out);
        ag.rmsNormBackward(x, wt, dy, dx, dw, rows, dim, eps, eps_out, false);
        try w.print(",\"{s}\":{{", .{key});
        var f = true;
        try writeF32Array(w, "y", y, &f);
        try writeF32Array(w, "dx", dx, &f);
        try writeF32Array(w, "dw", dw, &f);
        try w.writeAll("}");
    }

    // 4. Activations (SiLU, GELU exact, GELU tanh)
    {
        const o = root.get("acts").?.object;
        const x = try readF32Slice(a, o.get("x").?);
        const dy = try readF32Slice(a, o.get("dy").?);
        const ys = try a.alloc(f32, x.len);
        const dxs = try a.alloc(f32, x.len);
        const yg = try a.alloc(f32, x.len);
        const dxg = try a.alloc(f32, x.len);
        const ygt = try a.alloc(f32, x.len);
        const dxgt = try a.alloc(f32, x.len);
        ag.siluForward(x, ys);
        ag.siluBackward(x, dy, dxs, false);
        ag.geluForward(x, yg, false);
        ag.geluBackward(x, dy, dxg, false, false);
        ag.geluForward(x, ygt, true);
        ag.geluBackward(x, dy, dxgt, true, false);
        try w.writeAll(",\"acts\":{");
        var f = true;
        try writeF32Array(w, "y_silu", ys, &f);
        try writeF32Array(w, "dx_silu", dxs, &f);
        try writeF32Array(w, "y_gelu", yg, &f);
        try writeF32Array(w, "dx_gelu", dxg, &f);
        try writeF32Array(w, "y_gelu_tanh", ygt, &f);
        try writeF32Array(w, "dx_gelu_tanh", dxgt, &f);
        try w.writeAll("}");
    }

    // 5. SwiGLU with LoRA on w1, w2, w3
    {
        const o = root.get("swiglu").?.object;
        const l: usize = @intCast(o.get("l").?.integer);
        const d: usize = @intCast(o.get("d").?.integer);
        const mh: usize = @intCast(o.get("mlp_h").?.integer);
        const r: usize = @intCast(o.get("rank").?.integer);
        const alpha: f32 = @floatCast(o.get("alpha").?.float);
        const x = try readF32Slice(a, o.get("x").?);
        const dy = try readF32Slice(a, o.get("dy").?);
        var ad1 = try makeAdapter(a, "w1", @intCast(d), @intCast(mh), @intCast(r), alpha, try readF32Slice(a, o.get("a1").?), try readF32Slice(a, o.get("b1").?));
        var ad2 = try makeAdapter(a, "w2", @intCast(mh), @intCast(d), @intCast(r), alpha, try readF32Slice(a, o.get("a2").?), try readF32Slice(a, o.get("b2").?));
        var ad3 = try makeAdapter(a, "w3", @intCast(d), @intCast(mh), @intCast(r), alpha, try readF32Slice(a, o.get("a3").?), try readF32Slice(a, o.get("b3").?));
        var g1 = try ag.LoraGrad.init(a, &ad1);
        var g2 = try ag.LoraGrad.init(a, &ad2);
        var g3 = try ag.LoraGrad.init(a, &ad3);
        const w1 = ag.LinearRef{ .w = try readF32Slice(a, o.get("w1").?), .in_dim = d, .out_dim = mh, .adapter = &ad1, .grad = &g1 };
        const w2 = ag.LinearRef{ .w = try readF32Slice(a, o.get("w2").?), .in_dim = mh, .out_dim = d, .adapter = &ad2, .grad = &g2 };
        const w3 = ag.LinearRef{ .w = try readF32Slice(a, o.get("w3").?), .in_dim = d, .out_dim = mh, .adapter = &ad3, .grad = &g3 };
        var cache = try ag.SwiGLUCache.init(a, l, mh, r, r, r);
        const y = try a.alloc(f32, l * d);
        const dx = try a.alloc(f32, l * d);
        const dz = try a.alloc(f32, l * mh);
        const du = try a.alloc(f32, l * mh);
        const dv = try a.alloc(f32, l * mh);
        const tmp = try a.alloc(f32, l * r);
        ag.swigluForward(w1, w2, w3, x, y, l, &cache, tmp);
        ag.swigluBackward(w1, w2, w3, x, dy, dx, false, &cache, dz, du, dv, tmp);
        try w.writeAll(",\"swiglu\":{");
        var f = true;
        try writeF32Array(w, "y", y, &f);
        try writeF32Array(w, "dx", dx, &f);
        try writeF32Array(w, "da1", g1.da, &f);
        try writeF32Array(w, "db1", g1.db, &f);
        try writeF32Array(w, "da2", g2.da, &f);
        try writeF32Array(w, "db2", g2.db, &f);
        try writeF32Array(w, "da3", g3.da, &f);
        try writeF32Array(w, "db3", g3.db, &f);
        try w.writeAll("}");
    }

    // 6. MHA (SDPA + QK RMSNorm + ND-RoPE + LoRA)
    {
        const o = root.get("mha").?.object;
        const l: usize = @intCast(o.get("l").?.integer);
        const d: usize = @intCast(o.get("d").?.integer);
        const h: usize = @intCast(o.get("h").?.integer);
        const hd = d / h;
        const r: usize = @intCast(o.get("rank").?.integer);
        const alpha: f32 = @floatCast(o.get("alpha").?.float);
        const x = try readF32Slice(a, o.get("x").?);
        const dy = try readF32Slice(a, o.get("dy").?);
        const qn = try readF32Slice(a, o.get("q_norm").?);
        const kn = try readF32Slice(a, o.get("k_norm").?);
        const cs = try readF32Slice(a, o.get("cos").?);
        const sn = try readF32Slice(a, o.get("sin").?);
        var ad_qkv = try makeAdapter(a, "qkv", @intCast(d), @intCast(3 * d), @intCast(r), alpha, try readF32Slice(a, o.get("aq").?), try readF32Slice(a, o.get("bq").?));
        var ad_proj = try makeAdapter(a, "proj", @intCast(d), @intCast(d), @intCast(r), alpha, try readF32Slice(a, o.get("ap").?), try readF32Slice(a, o.get("bp").?));
        var gq = try ag.LoraGrad.init(a, &ad_qkv);
        var gp = try ag.LoraGrad.init(a, &ad_proj);
        const dqn = try a.alloc(f32, hd);
        const dkn = try a.alloc(f32, hd);
        @memset(dqn, 0);
        @memset(dkn, 0);
        const spec = ag.MHASpec{
            .qkv = .{ .w = try readF32Slice(a, o.get("wqkv").?), .in_dim = d, .out_dim = 3 * d, .adapter = &ad_qkv, .grad = &gq },
            .proj = .{ .w = try readF32Slice(a, o.get("wproj").?), .in_dim = d, .out_dim = d, .adapter = &ad_proj, .grad = &gp },
            .q_norm = qn,
            .k_norm = kn,
            .dq_norm = dqn,
            .dk_norm = dkn,
            .cos_tab = cs,
            .sin_tab = sn,
            .qk_eps = 1e-8,
            .qk_eps_outside = true,
            .num_heads = h,
            .head_dim = hd,
        };
        var cache = try ag.MHACache.init(a, l, d, h, r, r);
        var ws = try ag.MHABackwardScratch.init(a, l, d);
        const y = try a.alloc(f32, l * d);
        const dx = try a.alloc(f32, l * d);
        const tmp = try a.alloc(f32, l * r);
        ag.mhaForward(spec, x, y, l, &cache, tmp);
        ag.mhaBackward(spec, x, dy, dx, false, l, &cache, &ws, tmp);
        try w.writeAll(",\"mha\":{");
        var f = true;
        try writeF32Array(w, "y", y, &f);
        try writeF32Array(w, "dx", dx, &f);
        try writeF32Array(w, "dqn", dqn, &f);
        try writeF32Array(w, "dkn", dkn, &f);
        try writeF32Array(w, "daq", gq.da, &f);
        try writeF32Array(w, "dbq", gq.db, &f);
        try writeF32Array(w, "dap", gp.da, &f);
        try writeF32Array(w, "dbp", gp.db, &f);
        try w.writeAll("}");
    }

    // 7. Full AdaLN-DiT Block
    {
        const o = root.get("dit").?.object;
        const l: usize = @intCast(o.get("l").?.integer);
        const d: usize = @intCast(o.get("d").?.integer);
        const h: usize = @intCast(o.get("h").?.integer);
        const mh: usize = @intCast(o.get("mlp_h").?.integer);
        const hd = d / h;
        const r: usize = @intCast(o.get("rank").?.integer);
        const alpha: f32 = @floatCast(o.get("alpha").?.float);
        const x = try readF32Slice(a, o.get("x").?);
        const c = try readF32Slice(a, o.get("c").?);
        const dy = try readF32Slice(a, o.get("dy").?);
        var ad_qkv = try makeAdapter(a, "qkv", @intCast(d), @intCast(3 * d), @intCast(r), alpha, try readF32Slice(a, o.get("aq").?), try readF32Slice(a, o.get("bq").?));
        var ad_proj = try makeAdapter(a, "proj", @intCast(d), @intCast(d), @intCast(r), alpha, try readF32Slice(a, o.get("ap").?), try readF32Slice(a, o.get("bp").?));
        var ad_w1 = try makeAdapter(a, "w1", @intCast(d), @intCast(mh), @intCast(r), alpha, try readF32Slice(a, o.get("a1").?), try readF32Slice(a, o.get("b1").?));
        var ad_w2 = try makeAdapter(a, "w2", @intCast(mh), @intCast(d), @intCast(r), alpha, try readF32Slice(a, o.get("a2").?), try readF32Slice(a, o.get("b2").?));
        var ad_w3 = try makeAdapter(a, "w3", @intCast(d), @intCast(mh), @intCast(r), alpha, try readF32Slice(a, o.get("a3").?), try readF32Slice(a, o.get("b3").?));
        var gq = try ag.LoraGrad.init(a, &ad_qkv);
        var gp = try ag.LoraGrad.init(a, &ad_proj);
        var g1 = try ag.LoraGrad.init(a, &ad_w1);
        var g2 = try ag.LoraGrad.init(a, &ad_w2);
        var g3 = try ag.LoraGrad.init(a, &ad_w3);
        const dqn = try a.alloc(f32, hd);
        const dkn = try a.alloc(f32, hd);
        @memset(dqn, 0);
        @memset(dkn, 0);
        const spec = ag.DiTBlockSpec{
            .mha = .{
                .qkv = .{ .w = try readF32Slice(a, o.get("wqkv").?), .in_dim = d, .out_dim = 3 * d, .adapter = &ad_qkv, .grad = &gq },
                .proj = .{ .w = try readF32Slice(a, o.get("wproj").?), .in_dim = d, .out_dim = d, .adapter = &ad_proj, .grad = &gp },
                .q_norm = try readF32Slice(a, o.get("q_norm").?),
                .k_norm = try readF32Slice(a, o.get("k_norm").?),
                .dq_norm = dqn,
                .dk_norm = dkn,
                .cos_tab = try readF32Slice(a, o.get("cos").?),
                .sin_tab = try readF32Slice(a, o.get("sin").?),
                .qk_eps = 1e-8,
                .qk_eps_outside = true,
                .num_heads = h,
                .head_dim = hd,
            },
            .w1 = .{ .w = try readF32Slice(a, o.get("w1").?), .in_dim = d, .out_dim = mh, .adapter = &ad_w1, .grad = &g1 },
            .w2 = .{ .w = try readF32Slice(a, o.get("w2").?), .in_dim = mh, .out_dim = d, .adapter = &ad_w2, .grad = &g2 },
            .w3 = .{ .w = try readF32Slice(a, o.get("w3").?), .in_dim = d, .out_dim = mh, .adapter = &ad_w3, .grad = &g3 },
            .ada_ln = .{ .w = try readF32Slice(a, o.get("wada").?), .b = try readF32Slice(a, o.get("bada").?), .in_dim = d, .out_dim = 6 * d },
            .ln_eps = 1e-6,
            .hidden_size = d,
            .mlp_hidden = mh,
        };
        var cache = try ag.DiTBlockCache.init(a, l, spec);
        var ws = try ag.DiTBackwardScratch.init(a, l, d, mh, r);
        const y = try a.alloc(f32, l * d);
        const dx = try a.alloc(f32, l * d);
        const dc = try a.alloc(f32, d);
        const dada_w = try a.alloc(f32, 6 * d * d);
        const dada_b = try a.alloc(f32, 6 * d);
        @memset(dc, 0);
        @memset(dada_w, 0);
        @memset(dada_b, 0);
        const tmp = try a.alloc(f32, l * r);
        ag.ditBlockForward(spec, x, c, y, l, &cache, tmp);
        ag.ditBlockBackward(spec, x, c, dy, dx, dc, dada_w, dada_b, l, &cache, &ws);
        try w.writeAll(",\"dit\":{");
        var f = true;
        try writeF32Array(w, "y", y, &f);
        try writeF32Array(w, "dx", dx, &f);
        try writeF32Array(w, "dc", dc, &f);
        try writeF32Array(w, "dada_w", dada_w, &f);
        try writeF32Array(w, "dada_b", dada_b, &f);
        try writeF32Array(w, "dqn", dqn, &f);
        try writeF32Array(w, "dkn", dkn, &f);
        try writeF32Array(w, "daq", gq.da, &f);
        try writeF32Array(w, "dbq", gq.db, &f);
        try writeF32Array(w, "dap", gp.da, &f);
        try writeF32Array(w, "dbp", gp.db, &f);
        try writeF32Array(w, "da1", g1.da, &f);
        try writeF32Array(w, "db1", g1.db, &f);
        try writeF32Array(w, "da2", g2.da, &f);
        try writeF32Array(w, "db2", g2.db, &f);
        try writeF32Array(w, "da3", g3.da, &f);
        try writeF32Array(w, "db3", g3.db, &f);
        try w.writeAll("}");
    }

    // 8. FlowMatchingLoss (velocity MSE + pairwise distance loss)
    {
        const o = root.get("flow_loss").?.object;
        const n_atoms: usize = @intCast(o.get("n_atoms").?.integer);
        const t_val: f32 = @floatCast(o.get("t").?.float);
        const dw: f32 = @floatCast(o.get("dist_weight").?.float);
        const x_t = try readF32Slice(a, o.get("x_t").?);
        const x_1 = try readF32Slice(a, o.get("x_1").?);
        const u_t = try readF32Slice(a, o.get("u_t").?);
        const v_pred = try readF32Slice(a, o.get("v_pred").?);
        const mask = try readF32Slice(a, o.get("mask").?);
        const dv = try a.alloc(f32, n_atoms * 3);
        const res = ag.flowMatchingLoss(x_t, x_1, u_t, v_pred, mask, n_atoms, t_val, dw, dv);
        try w.writeAll(",\"flow_loss\":{");
        var f = true;
        try writeF32Scalar(w, "total_loss", res.total_loss, &f);
        try writeF32Scalar(w, "vel_loss", res.vel_loss, &f);
        try writeF32Scalar(w, "dist_loss", res.dist_loss, &f);
        try writeF32Array(w, "dv_pred", dv, &f);
        try w.writeAll("}");
    }

    // 9. 10-step AdamW parity (with decoupled weight decay + grad clipping)
    {
        const o = root.get("adamw").?.object;
        const lr: f32 = @floatCast(o.get("lr").?.float);
        const wd: f32 = @floatCast(o.get("weight_decay").?.float);
        const clip: f32 = @floatCast(o.get("max_grad_norm").?.float);
        const p1 = try readF32Slice(a, o.get("p1").?);
        const p2 = try readF32Slice(a, o.get("p2").?);
        const g1 = try a.alloc(f32, p1.len);
        const g2 = try a.alloc(f32, p2.len);
        const refs = [_]optim.ParamRef{
            .{ .data = p1, .grad = g1 },
            .{ .data = p2, .grad = g2 },
        };
        var opt = try optim.AdamW.init(a, .{
            .lr = lr,
            .beta1 = 0.9,
            .beta2 = 0.999,
            .eps = 1e-8,
            .weight_decay = wd,
            .max_grad_norm = clip,
            .warmup_steps = 0,
            .total_steps = 10,
        }, &refs);
        const grads_list = o.get("grads").?.array.items;
        for (grads_list) |step_obj| {
            const gs1 = try readF32Slice(a, step_obj.object.get("g1").?);
            const gs2 = try readF32Slice(a, step_obj.object.get("g2").?);
            @memcpy(g1, gs1);
            @memcpy(g2, gs2);
            _ = opt.step(&refs, lr);
        }
        try w.writeAll(",\"adamw\":{");
        var f = true;
        try writeF32Array(w, "p1", p1, &f);
        try writeF32Array(w, "p2", p2, &f);
        try w.writeAll("}");
    }

    try w.writeAll("}\n");
    const out_file = try std.Io.Dir.cwd().createFile(io, args[2], .{});
    defer out_file.close(io);
    try out_file.writePositionalAll(io, out_buf.written(), 0);
}
'''


def apply_rope_nd(x: torch.Tensor, cos_t: torch.Tensor, sin_t: torch.Tensor) -> torch.Tensor:
    # x: [L, H, D], cos_t/sin_t: [L, D/2]
    even = x[..., 0::2]
    odd = x[..., 1::2]
    c = cos_t.unsqueeze(1)
    s = sin_t.unsqueeze(1)
    out = torch.empty_like(x)
    out[..., 0::2] = even * c - odd * s
    out[..., 1::2] = even * s + odd * c
    return out


def rms_norm_torch(x: torch.Tensor, w: torch.Tensor, eps: float, eps_outside: bool) -> torch.Tensor:
    ms = (x * x).mean(dim=-1, keepdim=True)
    denom = torch.sqrt(ms) + eps if eps_outside else torch.sqrt(ms + eps)
    return (x / denom) * w


def linear_lora_torch(x, w, b, a, lb, alpha):
    r = a.shape[0]
    y = F.linear(x, w, b)
    h = x @ a.t()
    y = y + (alpha / r) * (h @ lb.t())
    return y


def mha_torch(x, wqkv, wproj, aq, bq, ap, bp, qn, kn, cos_t, sin_t, h, alpha):
    l, d = x.shape
    hd = d // h
    qkv = linear_lora_torch(x, wqkv, None, aq, bq, alpha)
    q, k, v = qkv.split(d, dim=-1)
    q = apply_rope_nd(q.view(l, h, hd), cos_t, sin_t)
    k = apply_rope_nd(k.view(l, h, hd), cos_t, sin_t)
    q = rms_norm_torch(q, qn, 1e-8, True)
    k = rms_norm_torch(k, kn, 1e-8, True)
    v = v.view(l, h, hd)
    q_h = q.transpose(0, 1)  # [H, L, Hd]
    k_h = k.transpose(0, 1)
    v_h = v.transpose(0, 1)
    scores = (q_h @ k_h.transpose(-2, -1)) / math.sqrt(hd)
    probs = torch.softmax(scores, dim=-1)
    out = (probs @ v_h).transpose(0, 1).contiguous().view(l, d)
    return linear_lora_torch(out, wproj, None, ap, bp, alpha)


def max_err(name: str, z_vals, t_tensor: torch.Tensor) -> float:
    zt = torch.tensor(z_vals, dtype=torch.float32)
    tt = t_tensor.detach().reshape(-1).to(torch.float32)
    err = float((zt - tt).abs().max().item())
    status = "PASS" if err < TOL else "FAIL"
    print(f"  [{status}] {name:30s} max_err = {err:.3e}")
    return err


def main() -> int:
    torch.manual_seed(2026)
    torch.set_default_dtype(torch.float32)

    inp = {}
    refs = {}

    # 1. Linear + LoRA
    m, in_d, out_d, r, alpha = 5, 11, 7, 3, 6.0
    x = torch.randn(m, in_d, requires_grad=True)
    w = torch.randn(out_d, in_d, requires_grad=True)
    b = torch.randn(out_d, requires_grad=True)
    la = torch.randn(r, in_d, requires_grad=True)
    lb = torch.randn(out_d, r, requires_grad=True)
    dy = torch.randn(m, out_d)
    y = linear_lora_torch(x, w, b, la, lb, alpha)
    (y * dy).sum().backward()
    inp["linear_lora"] = {
        "m": m, "in_dim": in_d, "out_dim": out_d, "rank": r, "alpha": alpha,
        "x": x.detach().flatten().tolist(), "w": w.detach().flatten().tolist(),
        "b": b.detach().flatten().tolist(), "lora_a": la.detach().flatten().tolist(),
        "lora_b": lb.detach().flatten().tolist(), "dy": dy.flatten().tolist(),
    }
    refs["linear_lora"] = {"y": y, "dx": x.grad, "dw": w.grad, "db": b.grad, "da": la.grad, "db_lora": lb.grad}

    # 2. LayerNorm
    rows, dim, eps = 4, 16, 1e-6
    x = torch.randn(rows, dim, requires_grad=True)
    g = torch.randn(dim, requires_grad=True)
    b = torch.randn(dim, requires_grad=True)
    dy = torch.randn(rows, dim)
    y = F.layer_norm(x, (dim,), g, b, eps)
    (y * dy).sum().backward()
    inp["layernorm"] = {
        "rows": rows, "dim": dim, "eps": eps,
        "x": x.detach().flatten().tolist(), "gamma": g.detach().tolist(),
        "beta": b.detach().tolist(), "dy": dy.flatten().tolist(),
    }
    refs["layernorm"] = {"y": y, "dx": x.grad, "dg": g.grad, "db": b.grad}

    # 3. RMSNorm (outside & inside)
    for key, eps_out, eps_v in [("rmsnorm_out", True, 1e-8), ("rmsnorm_in", False, 1e-6)]:
        x = torch.randn(rows, dim, requires_grad=True)
        wt = torch.randn(dim, requires_grad=True)
        dy = torch.randn(rows, dim)
        y = rms_norm_torch(x, wt, eps_v, eps_out)
        (y * dy).sum().backward()
        inp[key] = {
            "rows": rows, "dim": dim, "eps": eps_v,
            "x": x.detach().flatten().tolist(), "w": wt.detach().tolist(), "dy": dy.flatten().tolist(),
        }
        refs[key] = {"y": y, "dx": x.grad, "dw": wt.grad}

    # 4. Activations
    x0 = torch.randn(32)
    dy = torch.randn(32)
    inp["acts"] = {"x": x0.tolist(), "dy": dy.tolist()}
    refs["acts"] = {}
    for nm, fn in [("silu", F.silu), ("gelu", lambda t: F.gelu(t, approximate="none")), ("gelu_tanh", lambda t: F.gelu(t, approximate="tanh"))]:
        xt = x0.clone().requires_grad_(True)
        yt = fn(xt)
        (yt * dy).sum().backward()
        refs["acts"][f"y_{nm}"] = yt
        refs["acts"][f"dx_{nm}"] = xt.grad

    # 5. SwiGLU + LoRA
    l, d, mh, r, alpha = 4, 12, 16, 3, 6.0
    x = torch.randn(l, d, requires_grad=True)
    dy = torch.randn(l, d)
    w1 = torch.randn(mh, d) * 0.3
    w2 = torch.randn(d, mh) * 0.3
    w3 = torch.randn(mh, d) * 0.3
    a1 = (torch.randn(r, d) * 0.2).requires_grad_(True)
    b1 = (torch.randn(mh, r) * 0.2).requires_grad_(True)
    a2 = (torch.randn(r, mh) * 0.2).requires_grad_(True)
    b2 = (torch.randn(d, r) * 0.2).requires_grad_(True)
    a3 = (torch.randn(r, d) * 0.2).requires_grad_(True)
    b3 = (torch.randn(mh, r) * 0.2).requires_grad_(True)
    u = linear_lora_torch(x, w1, None, a1, b1, alpha)
    v = linear_lora_torch(x, w3, None, a3, b3, alpha)
    y = linear_lora_torch(F.silu(u) * v, w2, None, a2, b2, alpha)
    (y * dy).sum().backward()
    inp["swiglu"] = {
        "l": l, "d": d, "mlp_h": mh, "rank": r, "alpha": alpha,
        "x": x.detach().flatten().tolist(), "dy": dy.flatten().tolist(),
        "w1": w1.flatten().tolist(), "w2": w2.flatten().tolist(), "w3": w3.flatten().tolist(),
        "a1": a1.detach().flatten().tolist(), "b1": b1.detach().flatten().tolist(),
        "a2": a2.detach().flatten().tolist(), "b2": b2.detach().flatten().tolist(),
        "a3": a3.detach().flatten().tolist(), "b3": b3.detach().flatten().tolist(),
    }
    refs["swiglu"] = {"y": y, "dx": x.grad, "da1": a1.grad, "db1": b1.grad, "da2": a2.grad, "db2": b2.grad, "da3": a3.grad, "db3": b3.grad}

    # 6. MHA (SDPA + QK RMSNorm + ND-RoPE + LoRA)
    l, d, h, r, alpha = 6, 16, 2, 2, 4.0
    hd = d // h
    x = torch.randn(l, d, requires_grad=True)
    dy = torch.randn(l, d)
    wqkv = torch.randn(3 * d, d) * 0.3
    wproj = torch.randn(d, d) * 0.3
    aq = (torch.randn(r, d) * 0.2).requires_grad_(True)
    bq = (torch.randn(3 * d, r) * 0.2).requires_grad_(True)
    ap = (torch.randn(r, d) * 0.2).requires_grad_(True)
    bp = (torch.randn(d, r) * 0.2).requires_grad_(True)
    qn = (torch.rand(hd) + 0.5).requires_grad_(True)
    kn = (torch.rand(hd) + 0.5).requires_grad_(True)
    ang = torch.randn(l, hd // 2)
    cos_t, sin_t = torch.cos(ang), torch.sin(ang)
    y = mha_torch(x, wqkv, wproj, aq, bq, ap, bp, qn, kn, cos_t, sin_t, h, alpha)
    (y * dy).sum().backward()
    inp["mha"] = {
        "l": l, "d": d, "h": h, "rank": r, "alpha": alpha,
        "x": x.detach().flatten().tolist(), "dy": dy.flatten().tolist(),
        "wqkv": wqkv.flatten().tolist(), "wproj": wproj.flatten().tolist(),
        "aq": aq.detach().flatten().tolist(), "bq": bq.detach().flatten().tolist(),
        "ap": ap.detach().flatten().tolist(), "bp": bp.detach().flatten().tolist(),
        "q_norm": qn.detach().tolist(), "k_norm": kn.detach().tolist(),
        "cos": cos_t.flatten().tolist(), "sin": sin_t.flatten().tolist(),
    }
    refs["mha"] = {"y": y, "dx": x.grad, "dqn": qn.grad, "dkn": kn.grad, "daq": aq.grad, "dbq": bq.grad, "dap": ap.grad, "dbp": bp.grad}

    # 7. Full AdaLN-DiT Block
    l, d, h, mh, r, alpha = 5, 16, 2, 12, 2, 4.0
    hd = d // h
    x = torch.randn(l, d, requires_grad=True)
    c = torch.randn(d, requires_grad=True)
    dy = torch.randn(l, d)
    wqkv = torch.randn(3 * d, d) * 0.25
    wproj = torch.randn(d, d) * 0.25
    w1 = torch.randn(mh, d) * 0.25
    w2 = torch.randn(d, mh) * 0.25
    w3 = torch.randn(mh, d) * 0.25
    wada = (torch.randn(6 * d, d) * 0.2).requires_grad_(True)
    bada = (torch.randn(6 * d) * 0.1).requires_grad_(True)
    aq = (torch.randn(r, d) * 0.2).requires_grad_(True)
    bq = (torch.randn(3 * d, r) * 0.2).requires_grad_(True)
    ap = (torch.randn(r, d) * 0.2).requires_grad_(True)
    bp = (torch.randn(d, r) * 0.2).requires_grad_(True)
    a1 = (torch.randn(r, d) * 0.2).requires_grad_(True)
    b1 = (torch.randn(mh, r) * 0.2).requires_grad_(True)
    a2 = (torch.randn(r, mh) * 0.2).requires_grad_(True)
    b2 = (torch.randn(d, r) * 0.2).requires_grad_(True)
    a3 = (torch.randn(r, d) * 0.2).requires_grad_(True)
    b3 = (torch.randn(mh, r) * 0.2).requires_grad_(True)
    qn = (torch.rand(hd) + 0.5).requires_grad_(True)
    kn = (torch.rand(hd) + 0.5).requires_grad_(True)
    ang = torch.randn(l, hd // 2)
    cos_t, sin_t = torch.cos(ang), torch.sin(ang)
    mod6 = F.linear(F.silu(c), wada, bada)
    sh1, sc1, g1, sh2, sc2, g2 = mod6.chunk(6)
    h1 = F.layer_norm(x, (d,), eps=1e-6) * (1.0 + sc1) + sh1
    aout = mha_torch(h1, wqkv, wproj, aq, bq, ap, bp, qn, kn, cos_t, sin_t, h, alpha)
    x1 = x + g1 * aout
    h2 = F.layer_norm(x1, (d,), eps=1e-6) * (1.0 + sc2) + sh2
    u = linear_lora_torch(h2, w1, None, a1, b1, alpha)
    v = linear_lora_torch(h2, w3, None, a3, b3, alpha)
    mout = linear_lora_torch(F.silu(u) * v, w2, None, a2, b2, alpha)
    y = x1 + g2 * mout
    (y * dy).sum().backward()
    inp["dit"] = {
        "l": l, "d": d, "h": h, "mlp_h": mh, "rank": r, "alpha": alpha,
        "x": x.detach().flatten().tolist(), "c": c.detach().tolist(), "dy": dy.flatten().tolist(),
        "wqkv": wqkv.flatten().tolist(), "wproj": wproj.flatten().tolist(),
        "w1": w1.flatten().tolist(), "w2": w2.flatten().tolist(), "w3": w3.flatten().tolist(),
        "wada": wada.detach().flatten().tolist(), "bada": bada.detach().tolist(),
        "aq": aq.detach().flatten().tolist(), "bq": bq.detach().flatten().tolist(),
        "ap": ap.detach().flatten().tolist(), "bp": bp.detach().flatten().tolist(),
        "a1": a1.detach().flatten().tolist(), "b1": b1.detach().flatten().tolist(),
        "a2": a2.detach().flatten().tolist(), "b2": b2.detach().flatten().tolist(),
        "a3": a3.detach().flatten().tolist(), "b3": b3.detach().flatten().tolist(),
        "q_norm": qn.detach().tolist(), "k_norm": kn.detach().tolist(),
        "cos": cos_t.flatten().tolist(), "sin": sin_t.flatten().tolist(),
    }
    refs["dit"] = {
        "y": y, "dx": x.grad, "dc": c.grad, "dada_w": wada.grad, "dada_b": bada.grad,
        "dqn": qn.grad, "dkn": kn.grad,
        "daq": aq.grad, "dbq": bq.grad, "dap": ap.grad, "dbp": bp.grad,
        "da1": a1.grad, "db1": b1.grad, "da2": a2.grad, "db2": b2.grad, "da3": a3.grad, "db3": b3.grad,
    }

    # 8. FlowMatchingLoss (velocity MSE + pairwise distance MSE)
    n_atoms, t_val, dw = 8, 0.37, 0.5
    x_t = torch.randn(n_atoms, 3)
    x_1 = torch.randn(n_atoms, 3)
    u_t = torch.randn(n_atoms, 3)
    v_pred = torch.randn(n_atoms, 3, requires_grad=True)
    mask = torch.tensor([1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0])
    w3 = mask.unsqueeze(1)
    vel_loss = (((v_pred - u_t) ** 2) * w3).sum() / (mask.sum() * 3.0)
    x1_hat = x_t + (1.0 - t_val) * v_pred
    idx_i, idx_j = torch.triu_indices(n_atoms, n_atoms, offset=1)
    wp = mask[idx_i] * mask[idx_j]
    dp_pred = torch.sqrt(((x1_hat[idx_i] - x1_hat[idx_j]) ** 2).sum(dim=-1) + 1e-8)
    dp_tgt = torch.sqrt(((x_1[idx_i] - x_1[idx_j]) ** 2).sum(dim=-1) + 1e-8)
    dist_loss = (wp * (dp_pred - dp_tgt) ** 2).sum() / wp.sum()
    total_loss = vel_loss + dw * dist_loss
    total_loss.backward()
    inp["flow_loss"] = {
        "n_atoms": n_atoms, "t": t_val, "dist_weight": dw,
        "x_t": x_t.flatten().tolist(), "x_1": x_1.flatten().tolist(),
        "u_t": u_t.flatten().tolist(), "v_pred": v_pred.detach().flatten().tolist(),
        "mask": mask.tolist(),
    }
    refs["flow_loss"] = {"total_loss": total_loss, "vel_loss": vel_loss, "dist_loss": dist_loss, "dv_pred": v_pred.grad}

    # 9. 10-step AdamW parity (with decoupled weight decay + grad clipping)
    lr, wd, clip = 3e-3, 0.02, 1.5
    p1 = torch.randn(17, requires_grad=True)
    p2 = torch.randn(9, requires_grad=True)
    p1_init = p1.detach().tolist()
    p2_init = p2.detach().tolist()
    opt = torch.optim.AdamW([p1, p2], lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=wd, foreach=False)
    grads_log = []
    for _ in range(10):
        opt.zero_grad()
        g1 = torch.randn_like(p1) * 1.2
        g2 = torch.randn_like(p2) * 1.2
        p1.grad = g1.clone()
        p2.grad = g2.clone()
        grads_log.append({"g1": g1.tolist(), "g2": g2.tolist()})
        torch.nn.utils.clip_grad_norm_([p1, p2], clip)
        opt.step()
    inp["adamw"] = {"lr": lr, "weight_decay": wd, "max_grad_norm": clip, "p1": p1_init, "p2": p2_init, "grads": grads_log}
    refs["adamw"] = {"p1": p1, "p2": p2}

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        # Symlink all src/*.zig and shaders so relative imports resolve cleanly
        src_dir = REPO_ROOT / "src"
        for src in src_dir.glob("*.zig"):
            (td_path / src.name).symlink_to(src)
        (td_path / "shaders").symlink_to(src_dir / "shaders")

        driver_zig = td_path / "driver.zig"
        driver_zig.write_text(ZIG_DRIVER)
        inp_json = td_path / "in.json"
        out_json = td_path / "out.json"
        inp_json.write_text(json.dumps(inp))
        bin_path = td_path / "driver"

        # Reuse zfold's zchem dependency via zig build-exe? Even simpler: autograd imports boltz2 which imports zchem only via root/structure_io? Let's locate zchem in zig-pkg.
        zchem_candidates = list((REPO_ROOT / "zig-pkg").glob("zchem-*/src/root.zig"))
        if not zchem_candidates:
            zchem_candidates = list((Path.home() / ".cache" / "zig" / "p").glob("zchem-*/src/root.zig"))
        cmd = [
            "zig", "build-exe", str(driver_zig),
            "-Odebug", "-lc",
            f"-femit-bin={bin_path}",
        ]
        if zchem_candidates:
            opts_zig = td_path / "zchem_options.zig"
            opts_zig.write_text("pub const inchi: bool = false;\n")
            cmd = [
                "zig", "build-exe",
                "-Odebug", "-lc",
                "--dep", "zchem",
                f"-Mroot={driver_zig}",
                "-Odebug",
                "--dep", "zchem_options",
                f"-Mzchem={zchem_candidates[0]}",
                f"-Mzchem_options={opts_zig}",
                f"-femit-bin={bin_path}",
            ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            print("Failed to compile Zig autograd verifier:", proc.stderr, file=sys.stderr)
            return 2
        proc = subprocess.run([str(bin_path), str(inp_json), str(out_json)], capture_output=True, text=True)
        if proc.returncode != 0:
            print("Failed to run Zig autograd verifier:", proc.stderr, file=sys.stderr)
            return 2
        zout = json.loads(out_json.read_text())

    worst = 0.0
    failed = 0
    for section, srefs in refs.items():
        print(f"=== {section} ===")
        for k, tval in srefs.items():
            zv = zout[section][k]
            e = max_err(f"{section}.{k}", [zv] if isinstance(zv, (int, float)) else zv, tval)
            worst = max(worst, e)
            if e >= TOL:
                failed += 1

    print(f"\nOverall max error: {worst:.3e} (tolerance: {TOL:.1e})")
    if failed:
        print(f"FAILED: {failed} tensor check(s) exceeded tolerance")
        return 1
    print("ALL CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
