//! Pure-Zig + Apple Metal AlphaFold 2 backend (monomer & multimer v3).
//!
//! Loads standard F32 `.safetensors` weights (`biofold-jl/alphafold2` layout:
//! `model_1_ptm.safetensors`..`model_5_ptm.safetensors`,
//! `model_1_multimer_v3.safetensors`..`model_5_multimer_v3.safetensors`).
//! Auto-detects monomer vs multimer from checkpoint tensor keys and runs:
//!   InputEmbedder + RecyclingEmbedder
//!   -> ExtraMSAStack (4 blocks, Global Column Attention)
//!   -> EvoformerStack (48 blocks, Row/Col Attention + OPM + TriMul + TriAttn + Transition)
//!   -> StructureModule (8 shared-weight IPA + QuatRigid iterations + AngleResnet + atom14->atom37)
//!   -> Auxiliary Heads (pLDDT + PAE / pTM / ipTM)

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = gpu.metal;
const st = @import("safetensors.zig");
const msa_mod = @import("msa.zig");
const af2c = @import("af2_constants.zig");
const ipsae_mod = @import("ipsae.zig");
const sio = @import("structure_io.zig");

const ln_eps: f32 = 1e-5;

const restype_chars = "ARNDCQEGHILKMFPSTWYV";

fn aaToIdx(ch: u8) u8 {
    const c = std.ascii.toUpper(ch);
    for (restype_chars, 0..) |r, i| {
        if (c == r) return @intCast(i);
    }
    return 20; // UNK / X
}

fn msaCharToIdx(ch: u8) u8 {
    if (ch == '-') return 21;
    return aaToIdx(ch);
}

fn deletionValue(d: f32) f32 {
    return (2.0 / std.math.pi) * std.math.atan(d / 3.0);
}

// ============================================================================
// Layer blocks
// ============================================================================

const LayerNorm = struct {
    w: metal.Buffer,
    b: metal.Buffer,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8) !LayerNorm {
        var buf: [256]u8 = undefined;
        const w = try eng.loadF32(store, try std.fmt.bufPrint(&buf, "{s}.scale", .{prefix}));
        errdefer w.deinit();
        const b = try eng.loadF32(store, try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix}));
        return .{ .w = w, .b = b };
    }

    fn deinit(self: LayerNorm) void {
        self.w.deinit();
        self.b.deinit();
    }

    fn forward(self: LayerNorm, eng: *const gpu.Engine, enc: *const metal.Encoder, x: metal.Buffer, y: metal.Buffer, rows: u32, dim: u32) void {
        eng.layerNorm(enc, x, self.w, self.b, y, rows, dim, ln_eps);
    }
};

fn loadF32Alloc(allocator: Allocator, store: *const st.Store, name: []const u8) ![]f32 {
    const info = store.get(name) orelse {
        std.debug.print("Missing AF2 tensor: {s}\n", .{name});
        return error.MissingTensor;
    };
    const out = try allocator.alloc(f32, info.numel());
    errdefer allocator.free(out);
    try store.copyAsF32(name, out);
    return out;
}

const GatedMha = struct {
    q: gpu.Linear,
    k: gpu.Linear,
    v: gpu.Linear,
    gate: gpu.Linear,
    out: gpu.Linear,
    num_heads: u32,
    head_dim: u32,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, num_heads: u32, prefer_bf16: bool) !GatedMha {
        var b: [256]u8 = undefined;
        const qkv_name = try std.fmt.bufPrint(&b, "{s}.qkv.weight", .{prefix});
        const info = store.get(qkv_name) orelse {
            std.debug.print("Missing AF2 MHA weight: {s}\n", .{qkv_name});
            return error.MissingTensor;
        };
        const out3: u32 = @intCast(info.shape[0]);
        const in_dim: u32 = @intCast(info.shape[1]);
        const w_dim: u32 = out3 / 3;
        const raw = try loadF32Alloc(allocator, store, qkv_name);
        defer allocator.free(raw);
        const chunk = @as(usize, w_dim) * in_dim;

        const q = try eng.createLinearFromF32(raw[0..chunk], w_dim, in_dim, null, prefer_bf16);
        errdefer q.deinit();
        const k = try eng.createLinearFromF32(raw[chunk .. 2 * chunk], w_dim, in_dim, null, prefer_bf16);
        errdefer k.deinit();
        const v = try eng.createLinearFromF32(raw[2 * chunk .. 3 * chunk], w_dim, in_dim, null, prefer_bf16);
        errdefer v.deinit();
        const gate = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.gate", .{prefix}), true, prefer_bf16);
        errdefer gate.deinit();
        const out = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.out", .{prefix}), true, prefer_bf16);
        return .{
            .q = q,
            .k = k,
            .v = v,
            .gate = gate,
            .out = out,
            .num_heads = num_heads,
            .head_dim = w_dim / num_heads,
        };
    }

    fn deinit(self: GatedMha) void {
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.gate.deinit();
        self.out.deinit();
    }
};

const MsaRowAttn = struct {
    norm_in: LayerNorm,
    norm_z: LayerNorm,
    linear_z: gpu.Linear,
    mha: GatedMha,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !MsaRowAttn {
        var b: [256]u8 = undefined;
        const norm_in = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm_in", .{prefix}));
        errdefer norm_in.deinit();
        const norm_z = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm_z", .{prefix}));
        errdefer norm_z.deinit();
        const linear_z = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_z", .{prefix}), false, prefer_bf16);
        errdefer linear_z.deinit();
        const mha = try GatedMha.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.mha", .{prefix}), linear_z.out_dim, prefer_bf16);
        return .{ .norm_in = norm_in, .norm_z = norm_z, .linear_z = linear_z, .mha = mha };
    }

    fn deinit(self: MsaRowAttn) void {
        self.norm_in.deinit();
        self.norm_z.deinit();
        self.linear_z.deinit();
        self.mha.deinit();
    }
};

const MsaColAttn = struct {
    norm: LayerNorm,
    mha: GatedMha,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, num_heads: u32, prefer_bf16: bool) !MsaColAttn {
        var b: [256]u8 = undefined;
        const norm = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm", .{prefix}));
        errdefer norm.deinit();
        const mha = try GatedMha.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.mha", .{prefix}), num_heads, prefer_bf16);
        return .{ .norm = norm, .mha = mha };
    }

    fn deinit(self: MsaColAttn) void {
        self.norm.deinit();
        self.mha.deinit();
    }
};

const MsaColGlobalAttn = struct {
    norm: LayerNorm,
    linear_q: gpu.Linear,
    linear_k: gpu.Linear,
    linear_v: gpu.Linear,
    linear_g: gpu.Linear,
    linear_o: gpu.Linear,
    num_heads: u32,
    head_dim: u32,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !MsaColGlobalAttn {
        var b: [256]u8 = undefined;
        const norm = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm", .{prefix}));
        errdefer norm.deinit();
        const lq = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_q", .{prefix}), false, prefer_bf16);
        errdefer lq.deinit();
        const lk = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_k", .{prefix}), false, prefer_bf16);
        errdefer lk.deinit();
        const lv = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_v", .{prefix}), false, prefer_bf16);
        errdefer lv.deinit();
        const lg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_g", .{prefix}), true, prefer_bf16);
        errdefer lg.deinit();
        const lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_o", .{prefix}), true, prefer_bf16);
        const head_dim = lk.out_dim;
        return .{
            .norm = norm,
            .linear_q = lq,
            .linear_k = lk,
            .linear_v = lv,
            .linear_g = lg,
            .linear_o = lo,
            .num_heads = lq.out_dim / head_dim,
            .head_dim = head_dim,
        };
    }

    fn deinit(self: MsaColGlobalAttn) void {
        self.norm.deinit();
        self.linear_q.deinit();
        self.linear_k.deinit();
        self.linear_v.deinit();
        self.linear_g.deinit();
        self.linear_o.deinit();
    }
};

const Transition = struct {
    norm: LayerNorm,
    linear_1: gpu.Linear,
    linear_2: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !Transition {
        var b: [256]u8 = undefined;
        const norm = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm", .{prefix}));
        errdefer norm.deinit();
        const l1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_1", .{prefix}), true, prefer_bf16);
        errdefer l1.deinit();
        const l2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_2", .{prefix}), true, prefer_bf16);
        return .{ .norm = norm, .linear_1 = l1, .linear_2 = l2 };
    }

    fn deinit(self: Transition) void {
        self.norm.deinit();
        self.linear_1.deinit();
        self.linear_2.deinit();
    }

    fn forwardAdd(self: Transition, eng: *const gpu.Engine, enc: *const metal.Encoder, x: metal.Buffer, rows: u32, x_norm: metal.Buffer, hidden: metal.Buffer) void {
        const c = self.linear_1.in_dim;
        const h = self.linear_1.out_dim;
        self.norm.forward(eng, enc, x, x_norm, rows, c);
        eng.linear(enc, x_norm, self.linear_1, hidden, rows);
        eng.reluInplace(enc, hidden, rows * h);
        eng.gemmNT(enc, hidden, self.linear_2.w, self.linear_2.b, x, rows, c, h, true);
    }
};

const Opm = struct {
    norm: LayerNorm,
    linear1: gpu.Linear,
    linear2: gpu.Linear,
    linear_out: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !Opm {
        var b: [256]u8 = undefined;
        const norm = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm", .{prefix}));
        errdefer norm.deinit();
        const l1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear1", .{prefix}), true, prefer_bf16);
        errdefer l1.deinit();
        const l2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear2", .{prefix}), true, prefer_bf16);
        errdefer l2.deinit();
        const lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_out", .{prefix}), true, prefer_bf16);
        return .{ .norm = norm, .linear1 = l1, .linear2 = l2, .linear_out = lo };
    }

    fn deinit(self: Opm) void {
        self.norm.deinit();
        self.linear1.deinit();
        self.linear2.deinit();
        self.linear_out.deinit();
    }
};

const TriMul = struct {
    norm_in: LayerNorm,
    p_in: gpu.Linear, // [2*H, C] with bias
    g_in: gpu.Linear, // [2*H, C] with bias
    norm_out: LayerNorm,
    p_out: gpu.Linear,
    g_out: gpu.Linear,
    outgoing: bool,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, outgoing: bool, prefer_bf16: bool) !TriMul {
        var b: [256]u8 = undefined;
        const norm_in = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm", .{prefix}));
        errdefer norm_in.deinit();

        const w_name = try std.fmt.bufPrint(&b, "{s}.core.glu_ab.linear.weight", .{prefix});
        const info = store.get(w_name) orelse return error.MissingTensor;
        const out4: u32 = @intCast(info.shape[0]);
        const in_dim: u32 = @intCast(info.shape[1]);
        const out2: u32 = out4 / 2;
        const raw_w = try loadF32Alloc(allocator, store, w_name);
        defer allocator.free(raw_w);
        const raw_b = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.core.glu_ab.linear.bias", .{prefix}));
        defer allocator.free(raw_b);
        const half_w = @as(usize, out2) * in_dim;

        const p_in = try eng.createLinearFromF32(raw_w[0..half_w], out2, in_dim, raw_b[0..out2], prefer_bf16);
        errdefer p_in.deinit();
        const g_in = try eng.createLinearFromF32(raw_w[half_w .. 2 * half_w], out2, in_dim, raw_b[out2..out4], prefer_bf16);
        errdefer g_in.deinit();

        const norm_out = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.core.layer_norm_out", .{prefix}));
        errdefer norm_out.deinit();
        const p_out = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.core.glu_out.linear", .{prefix}), true, prefer_bf16);
        errdefer p_out.deinit();
        const g_out = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.core.glu_out.gate", .{prefix}), true, prefer_bf16);
        return .{
            .norm_in = norm_in,
            .p_in = p_in,
            .g_in = g_in,
            .norm_out = norm_out,
            .p_out = p_out,
            .g_out = g_out,
            .outgoing = outgoing,
        };
    }

    fn deinit(self: TriMul) void {
        self.norm_in.deinit();
        self.p_in.deinit();
        self.g_in.deinit();
        self.norm_out.deinit();
        self.p_out.deinit();
        self.g_out.deinit();
    }
};

const TriAttn = struct {
    norm: LayerNorm,
    linear_b: gpu.Linear,
    mha: GatedMha,
    starting: bool,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, starting: bool, prefer_bf16: bool) !TriAttn {
        var b: [256]u8 = undefined;
        const norm = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm", .{prefix}));
        errdefer norm.deinit();
        const linear_b = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear", .{prefix}), false, prefer_bf16);
        errdefer linear_b.deinit();
        const mha = try GatedMha.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.mha", .{prefix}), linear_b.out_dim, prefer_bf16);
        return .{ .norm = norm, .linear_b = linear_b, .mha = mha, .starting = starting };
    }

    fn deinit(self: TriAttn) void {
        self.norm.deinit();
        self.linear_b.deinit();
        self.mha.deinit();
    }
};

const PairStack = struct {
    tri_mul_out: TriMul,
    tri_mul_in: TriMul,
    tri_att_start: TriAttn,
    tri_att_end: TriAttn,
    pair_transition: Transition,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !PairStack {
        var b: [256]u8 = undefined;
        const tmo = try TriMul.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.tri_mul_out", .{prefix}), true, prefer_bf16);
        errdefer tmo.deinit();
        const tmi = try TriMul.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.tri_mul_in", .{prefix}), false, prefer_bf16);
        errdefer tmi.deinit();
        const tas = try TriAttn.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.tri_att_start", .{prefix}), true, prefer_bf16);
        errdefer tas.deinit();
        const tae = try TriAttn.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.tri_att_end", .{prefix}), false, prefer_bf16);
        errdefer tae.deinit();
        const pt = try Transition.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pair_transition", .{prefix}), prefer_bf16);
        return .{
            .tri_mul_out = tmo,
            .tri_mul_in = tmi,
            .tri_att_start = tas,
            .tri_att_end = tae,
            .pair_transition = pt,
        };
    }

    fn deinit(self: PairStack) void {
        self.tri_mul_out.deinit();
        self.tri_mul_in.deinit();
        self.tri_att_start.deinit();
        self.tri_att_end.deinit();
        self.pair_transition.deinit();
    }
};

const ExtraMsaBlock = struct {
    msa_att_row: MsaRowAttn,
    msa_att_col: MsaColGlobalAttn,
    msa_transition: Transition,
    opm: Opm,
    pair_stack: PairStack,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, idx: usize, prefer_bf16: bool) !ExtraMsaBlock {
        var pfx_buf: [128]u8 = undefined;
        var b: [256]u8 = undefined;
        const pfx = try std.fmt.bufPrint(&pfx_buf, "extra_msa_stack.blocks.block_{d}", .{idx});
        const row = try MsaRowAttn.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.msa_att_row", .{pfx}), prefer_bf16);
        errdefer row.deinit();
        const col = try MsaColGlobalAttn.load(eng, store, try std.fmt.bufPrint(&b, "{s}.msa_att_col", .{pfx}), prefer_bf16);
        errdefer col.deinit();
        const tr = try Transition.load(eng, store, try std.fmt.bufPrint(&b, "{s}.msa_transition", .{pfx}), prefer_bf16);
        errdefer tr.deinit();
        const opm = try Opm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.outer_product_mean", .{pfx}), prefer_bf16);
        errdefer opm.deinit();
        const ps = try PairStack.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.pair_stack", .{pfx}), prefer_bf16);
        return .{ .msa_att_row = row, .msa_att_col = col, .msa_transition = tr, .opm = opm, .pair_stack = ps };
    }

    fn deinit(self: ExtraMsaBlock) void {
        self.msa_att_row.deinit();
        self.msa_att_col.deinit();
        self.msa_transition.deinit();
        self.opm.deinit();
        self.pair_stack.deinit();
    }
};

const EvoformerBlock = struct {
    msa_att_row: MsaRowAttn,
    msa_att_col: MsaColAttn,
    msa_transition: Transition,
    opm: Opm,
    pair_stack: PairStack,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, idx: usize, prefer_bf16: bool) !EvoformerBlock {
        var pfx_buf: [128]u8 = undefined;
        var b: [256]u8 = undefined;
        const pfx = try std.fmt.bufPrint(&pfx_buf, "evoformer.blocks.block_{d}", .{idx});
        const row = try MsaRowAttn.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.msa_att_row", .{pfx}), prefer_bf16);
        errdefer row.deinit();
        const col = try MsaColAttn.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.msa_att_col", .{pfx}), 8, prefer_bf16);
        errdefer col.deinit();
        const tr = try Transition.load(eng, store, try std.fmt.bufPrint(&b, "{s}.msa_transition", .{pfx}), prefer_bf16);
        errdefer tr.deinit();
        const opm = try Opm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.outer_product_mean", .{pfx}), prefer_bf16);
        errdefer opm.deinit();
        const ps = try PairStack.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.pair_stack", .{pfx}), prefer_bf16);
        return .{ .msa_att_row = row, .msa_att_col = col, .msa_transition = tr, .opm = opm, .pair_stack = ps };
    }

    fn deinit(self: EvoformerBlock) void {
        self.msa_att_row.deinit();
        self.msa_att_col.deinit();
        self.msa_transition.deinit();
        self.opm.deinit();
        self.pair_stack.deinit();
    }
};

const StructureModule = struct {
    layer_norm_s: LayerNorm,
    linear_in: gpu.Linear,
    layer_norm_z: LayerNorm,
    // IPA (unified: monomer fused KV / KV-pts are de-interleaved into separate K/V at load time!)
    ipa_q: gpu.Linear,
    ipa_k: gpu.Linear,
    ipa_v: gpu.Linear,
    ipa_q_pts: gpu.Linear,
    ipa_k_pts: gpu.Linear,
    ipa_v_pts: gpu.Linear,
    ipa_b: gpu.Linear,
    ipa_pw: metal.Buffer, // precomputed softplus(head_weights) * sqrt(1 / (Pq * 9/2)) [H]
    ipa_out: gpu.Linear,
    layer_norm_ipa: LayerNorm,
    trans_1: gpu.Linear,
    trans_2: gpu.Linear,
    trans_3: gpu.Linear,
    trans_norm: LayerNorm,
    backbone_update: gpu.Linear,
    // AngleResnet
    ar_in: gpu.Linear,
    ar_init: gpu.Linear,
    ar_b1_1: gpu.Linear,
    ar_b1_2: gpu.Linear,
    ar_b2_1: gpu.Linear,
    ar_b2_2: gpu.Linear,
    ar_out: gpu.Linear,

    const H: u32 = 12;
    const Cs: u32 = 16;
    const Pq: u32 = 4;
    const Pv: u32 = 8;

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, is_multimer: bool, prefer_bf16: bool) !StructureModule {
        const lns = try LayerNorm.load(eng, store, "structure_module.layer_norm_s");
        errdefer lns.deinit();
        const lin_in = try eng.loadLinear(store, "structure_module.linear_in", true, prefer_bf16);
        errdefer lin_in.deinit();
        const lnz = try LayerNorm.load(eng, store, "structure_module.layer_norm_z");
        errdefer lnz.deinit();

        const ipa_pfx = "structure_module.fold.ipa";
        var b: [256]u8 = undefined;

        var ipa_q: gpu.Linear = undefined;
        var ipa_k: gpu.Linear = undefined;
        var ipa_v: gpu.Linear = undefined;
        var ipa_q_pts: gpu.Linear = undefined;
        var ipa_k_pts: gpu.Linear = undefined;
        var ipa_v_pts: gpu.Linear = undefined;

        if (is_multimer) {
            ipa_q = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_q", .{ipa_pfx}), false, prefer_bf16);
            errdefer ipa_q.deinit();
            ipa_k = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_k", .{ipa_pfx}), false, prefer_bf16);
            errdefer ipa_k.deinit();
            ipa_v = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_v", .{ipa_pfx}), false, prefer_bf16);
            errdefer ipa_v.deinit();
            ipa_q_pts = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_q_pts.linear", .{ipa_pfx}), true, prefer_bf16);
            errdefer ipa_q_pts.deinit();
            ipa_k_pts = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_k_pts.linear", .{ipa_pfx}), true, prefer_bf16);
            errdefer ipa_k_pts.deinit();
            ipa_v_pts = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_v_pts.linear", .{ipa_pfx}), true, prefer_bf16);
            errdefer ipa_v_pts.deinit();
        } else {
            ipa_q = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_q", .{ipa_pfx}), true, prefer_bf16);
            errdefer ipa_q.deinit();

            // De-interleave linear_kv [H*2*Cs, C] -> k [H*Cs, C], v [H*Cs, C]
            const C_s: u32 = 384;
            const kv_w = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.linear_kv.weight", .{ipa_pfx}));
            defer allocator.free(kv_w);
            const kv_b = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.linear_kv.bias", .{ipa_pfx}));
            defer allocator.free(kv_b);
            const kw = try allocator.alloc(f32, H * Cs * C_s);
            defer allocator.free(kw);
            const vw = try allocator.alloc(f32, H * Cs * C_s);
            defer allocator.free(vw);
            const kb = try allocator.alloc(f32, H * Cs);
            defer allocator.free(kb);
            const vb = try allocator.alloc(f32, H * Cs);
            defer allocator.free(vb);
            for (0..H) |h| {
                for (0..Cs) |c| {
                    const src_k = (h * 2 * Cs + c);
                    const src_v = (h * 2 * Cs + Cs + c);
                    const dst = h * Cs + c;
                    kb[dst] = kv_b[src_k];
                    vb[dst] = kv_b[src_v];
                    @memcpy(kw[dst * C_s .. (dst + 1) * C_s], kv_w[src_k * C_s .. (src_k + 1) * C_s]);
                    @memcpy(vw[dst * C_s .. (dst + 1) * C_s], kv_w[src_v * C_s .. (src_v + 1) * C_s]);
                }
            }
            ipa_k = try eng.createLinearFromF32(kw, H * Cs, C_s, kb, prefer_bf16);
            errdefer ipa_k.deinit();
            ipa_v = try eng.createLinearFromF32(vw, H * Cs, C_s, vb, prefer_bf16);
            errdefer ipa_v.deinit();

            ipa_q_pts = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_q_pts.linear", .{ipa_pfx}), true, prefer_bf16);
            errdefer ipa_q_pts.deinit();

            // De-interleave linear_kv_pts [3*H*(Pq+Pv), C] (layout [3, H, Pq+Pv]) ->
            // k_pts [3*H*Pq, C] ([3, H, Pq]) and v_pts [3*H*Pv, C] ([3, H, Pv])
            const Pkv: usize = Pq + Pv;
            const kvp_w = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.linear_kv_pts.linear.weight", .{ipa_pfx}));
            defer allocator.free(kvp_w);
            const kvp_b = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.linear_kv_pts.linear.bias", .{ipa_pfx}));
            defer allocator.free(kvp_b);
            const kpw = try allocator.alloc(f32, 3 * H * Pq * C_s);
            defer allocator.free(kpw);
            const vpw = try allocator.alloc(f32, 3 * H * Pv * C_s);
            defer allocator.free(vpw);
            const kpb = try allocator.alloc(f32, 3 * H * Pq);
            defer allocator.free(kpb);
            const vpb = try allocator.alloc(f32, 3 * H * Pv);
            defer allocator.free(vpb);
            for (0..3) |xyz| {
                for (0..H) |h| {
                    for (0..Pq) |p| {
                        const src = (xyz * H + h) * Pkv + p;
                        const dst = (xyz * H + h) * Pq + p;
                        kpb[dst] = kvp_b[src];
                        @memcpy(kpw[dst * C_s .. (dst + 1) * C_s], kvp_w[src * C_s .. (src + 1) * C_s]);
                    }
                    for (0..Pv) |p| {
                        const src = (xyz * H + h) * Pkv + Pq + p;
                        const dst = (xyz * H + h) * Pv + p;
                        vpb[dst] = kvp_b[src];
                        @memcpy(vpw[dst * C_s .. (dst + 1) * C_s], kvp_w[src * C_s .. (src + 1) * C_s]);
                    }
                }
            }
            ipa_k_pts = try eng.createLinearFromF32(kpw, 3 * H * Pq, C_s, kpb, prefer_bf16);
            errdefer ipa_k_pts.deinit();
            ipa_v_pts = try eng.createLinearFromF32(vpw, 3 * H * Pv, C_s, vpb, prefer_bf16);
            errdefer ipa_v_pts.deinit();
        }

        const ipa_b = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_b", .{ipa_pfx}), true, prefer_bf16);
        errdefer ipa_b.deinit();
        const hw_raw = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&b, "{s}.head_weights.w", .{ipa_pfx}));
        defer allocator.free(hw_raw);
        const ipa_pw = try eng.allocF32(H);
        errdefer ipa_pw.deinit();
        const pw_scale: f32 = @sqrt(1.0 / (@as(f32, Pq) * 9.0 / 2.0));
        for (hw_raw, ipa_pw.slice(f32)[0..H]) |x, *dst| {
            // Numerically stable softplus(x) * pw_scale
            const sp: f32 = if (x > 20.0) x else @log(1.0 + @exp(x));
            dst.* = sp * pw_scale;
        }
        const ipa_out = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_out", .{ipa_pfx}), true, prefer_bf16);
        errdefer ipa_out.deinit();
        const ln_ipa = try LayerNorm.load(eng, store, "structure_module.fold.layer_norm_ipa");
        errdefer ln_ipa.deinit();
        const t1 = try eng.loadLinear(store, "structure_module.fold.transition.layers.layer_1.chain.layer_1", true, prefer_bf16);
        errdefer t1.deinit();
        const t2 = try eng.loadLinear(store, "structure_module.fold.transition.layers.layer_1.chain.layer_2", true, prefer_bf16);
        errdefer t2.deinit();
        const t3 = try eng.loadLinear(store, "structure_module.fold.transition.layers.layer_1.chain.layer_3", true, prefer_bf16);
        errdefer t3.deinit();
        const t_ln = try LayerNorm.load(eng, store, "structure_module.fold.transition.layer_norm");
        errdefer t_ln.deinit();
        const bb = try eng.loadLinear(store, "structure_module.fold.backbone_update.linear", true, prefer_bf16);
        errdefer bb.deinit();

        const ar_pfx = "structure_module.fold.angle_resnet";
        const ar_in = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_in", .{ar_pfx}), true, prefer_bf16);
        errdefer ar_in.deinit();
        const ar_init = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_initial", .{ar_pfx}), true, prefer_bf16);
        errdefer ar_init.deinit();
        const ar_b1_1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.blocks.layer_1.linear_1", .{ar_pfx}), true, prefer_bf16);
        errdefer ar_b1_1.deinit();
        const ar_b1_2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.blocks.layer_1.linear_2", .{ar_pfx}), true, prefer_bf16);
        errdefer ar_b1_2.deinit();
        const ar_b2_1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.blocks.layer_2.linear_1", .{ar_pfx}), true, prefer_bf16);
        errdefer ar_b2_1.deinit();
        const ar_b2_2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.blocks.layer_2.linear_2", .{ar_pfx}), true, prefer_bf16);
        errdefer ar_b2_2.deinit();
        const ar_out = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_out", .{ar_pfx}), true, prefer_bf16);

        return .{
            .layer_norm_s = lns,
            .linear_in = lin_in,
            .layer_norm_z = lnz,
            .ipa_q = ipa_q,
            .ipa_k = ipa_k,
            .ipa_v = ipa_v,
            .ipa_q_pts = ipa_q_pts,
            .ipa_k_pts = ipa_k_pts,
            .ipa_v_pts = ipa_v_pts,
            .ipa_b = ipa_b,
            .ipa_pw = ipa_pw,
            .ipa_out = ipa_out,
            .layer_norm_ipa = ln_ipa,
            .trans_1 = t1,
            .trans_2 = t2,
            .trans_3 = t3,
            .trans_norm = t_ln,
            .backbone_update = bb,
            .ar_in = ar_in,
            .ar_init = ar_init,
            .ar_b1_1 = ar_b1_1,
            .ar_b1_2 = ar_b1_2,
            .ar_b2_1 = ar_b2_1,
            .ar_b2_2 = ar_b2_2,
            .ar_out = ar_out,
        };
    }

    fn deinit(self: StructureModule) void {
        self.layer_norm_s.deinit();
        self.linear_in.deinit();
        self.layer_norm_z.deinit();
        self.ipa_q.deinit();
        self.ipa_k.deinit();
        self.ipa_v.deinit();
        self.ipa_q_pts.deinit();
        self.ipa_k_pts.deinit();
        self.ipa_v_pts.deinit();
        self.ipa_b.deinit();
        self.ipa_pw.deinit();
        self.ipa_out.deinit();
        self.layer_norm_ipa.deinit();
        self.trans_1.deinit();
        self.trans_2.deinit();
        self.trans_3.deinit();
        self.trans_norm.deinit();
        self.backbone_update.deinit();
        self.ar_in.deinit();
        self.ar_init.deinit();
        self.ar_b1_1.deinit();
        self.ar_b1_2.deinit();
        self.ar_b2_1.deinit();
        self.ar_b2_2.deinit();
        self.ar_out.deinit();
    }
};

// ============================================================================
// Input builder
// ============================================================================

pub const Af2Input = struct {
    allocator: Allocator,
    L: u32,
    S: u32,
    E: u32,
    is_multimer: bool,
    n_chains: u32,
    aatype: []u8, // [L] 0..20
    residue_index: []i32, // [L] 0-based per chain
    asym_id: []i32, // [L] 1-based chain index
    entity_id: []i32, // [L] 1-based entity index
    sym_id: []i32, // [L] 0-based symmetry index
    // GPU input buffers
    target_feat_buf: metal.Buffer, // [L, 21 or 22]
    relpos_feat_buf: metal.Buffer, // [L*L, 65 or 73]
    msa_feat_buf: metal.Buffer, // [S*L, 49]
    msa_mask_buf: metal.Buffer, // [S*L]
    extra_feat_buf: metal.Buffer, // [E*L, 25]
    extra_mask_buf: metal.Buffer, // [E*L]
    seq_mask_buf: metal.Buffer, // [L]

    /// Build AF2 input with per-chain MSAs (block-diagonal paired/unpaired multimer layout).
    pub fn buildMultiMsa(
        allocator: Allocator,
        eng: *gpu.Engine,
        chains: []const []const u8,
        chain_msas: ?[]const ?*const msa_mod.Msa,
        is_multimer: bool,
        max_msa: u32,
        max_extra: u32,
    ) !Af2Input {
        if (chain_msas == null or chains.len <= 1) {
            const first_m: ?*const msa_mod.Msa = if (chain_msas) |cm| (if (cm.len > 0) cm[0] else null) else null;
            return build(allocator, eng, chains, first_m, is_multimer, max_msa, max_extra);
        }
        const cm = chain_msas.?;
        var any_msa = false;
        for (cm) |om| if (om != null) {
            any_msa = true;
            break;
        };
        if (!any_msa) return build(allocator, eng, chains, null, is_multimer, max_msa, max_extra);

        // Compute total length & chain offsets
        var total_l: usize = 0;
        for (chains) |ch| total_l += ch.len;
        // Build combined block-diagonal MSA rows round-robin across chains
        var combined_rows: std.ArrayList([]u8) = .empty;
        defer {
            for (combined_rows.items) |r| allocator.free(r);
            combined_rows.deinit(allocator);
        }
        var combined_dels: std.ArrayList([]u16) = .empty;
        defer {
            for (combined_dels.items) |d| allocator.free(d);
            combined_dels.deinit(allocator);
        }
        // Row 0: concatenated query
        {
            const qrow = try allocator.alloc(u8, total_l);
            const qdel = try allocator.alloc(u16, total_l);
            @memset(qdel, 0);
            var off: usize = 0;
            for (chains) |ch| {
                @memcpy(qrow[off .. off + ch.len], ch);
                off += ch.len;
            }
            try combined_rows.append(allocator, qrow);
            try combined_dels.append(allocator, qdel);
        }
        const max_total = @as(usize, max_msa) + max_extra;
        const next_ri = try allocator.alloc(usize, cm.len);
        defer allocator.free(next_ri);
        @memset(next_ri, 1);
        var chain_offs = try allocator.alloc(usize, chains.len);
        defer allocator.free(chain_offs);
        {
            var off: usize = 0;
            for (chains, 0..) |ch, ci| {
                chain_offs[ci] = off;
                off += ch.len;
            }
        }
        while (combined_rows.items.len < max_total) {
            var progressed = false;
            for (chains, 0..) |ch, ci| {
                if (combined_rows.items.len >= max_total) break;
                if (ci >= cm.len) continue;
                const m = cm[ci] orelse continue;
                const ri = next_ri[ci];
                if (ri >= m.rows.len) continue;
                next_ri[ci] = ri + 1;
                progressed = true;
                const row = try allocator.alloc(u8, total_l);
                errdefer allocator.free(row);
                const del = try allocator.alloc(u16, total_l);
                errdefer allocator.free(del);
                @memset(row, '-');
                @memset(del, 0);
                const copy_len = @min(ch.len, m.rows[ri].len);
                @memcpy(row[chain_offs[ci] .. chain_offs[ci] + copy_len], m.rows[ri][0..copy_len]);
                if (ri < m.deletions.len) {
                    const dl = @min(copy_len, m.deletions[ri].len);
                    @memcpy(del[chain_offs[ci] .. chain_offs[ci] + dl], m.deletions[ri][0..dl]);
                }
                try combined_rows.append(allocator, row);
                try combined_dels.append(allocator, del);
            }
            if (!progressed) break;
        }
        const synth = msa_mod.Msa{
            .allocator = allocator,
            .rows = combined_rows.items,
            .deletions = combined_dels.items,
        };
        return build(allocator, eng, chains, &synth, is_multimer, max_msa, max_extra);
    }

    pub fn deinit(self: *Af2Input) void {
        self.allocator.free(self.aatype);
        self.allocator.free(self.residue_index);
        self.allocator.free(self.asym_id);
        self.allocator.free(self.entity_id);
        self.allocator.free(self.sym_id);
        self.target_feat_buf.deinit();
        self.relpos_feat_buf.deinit();
        self.msa_feat_buf.deinit();
        self.msa_mask_buf.deinit();
        self.extra_feat_buf.deinit();
        self.extra_mask_buf.deinit();
        self.seq_mask_buf.deinit();
        self.* = undefined;
    }

    pub fn build(
        allocator: Allocator,
        eng: *gpu.Engine,
        chains: []const []const u8,
        msa_opt: ?*const msa_mod.Msa,
        is_multimer: bool,
        max_msa: usize,
        max_extra: usize,
    ) !Af2Input {
        var total_l: usize = 0;
        for (chains) |c| total_l += c.len;
        if (total_l == 0) return error.EmptySequence;
        const L: u32 = @intCast(total_l);

        const aatype = try allocator.alloc(u8, total_l);
        errdefer allocator.free(aatype);
        const residue_index = try allocator.alloc(i32, total_l);
        errdefer allocator.free(residue_index);
        const asym_id = try allocator.alloc(i32, total_l);
        errdefer allocator.free(asym_id);
        const entity_id = try allocator.alloc(i32, total_l);
        errdefer allocator.free(entity_id);
        const sym_id = try allocator.alloc(i32, total_l);
        errdefer allocator.free(sym_id);

        // Map identical chain sequences to same entity_id with incrementing sym_id
        var uniq_seqs: std.ArrayList([]const u8) = .empty;
        defer uniq_seqs.deinit(allocator);
        var ent_counts: std.ArrayList(i32) = .empty;
        defer ent_counts.deinit(allocator);

        var pos: usize = 0;
        for (chains, 0..) |seq, ci| {
            var ent: i32 = 0;
            var sym: i32 = 0;
            var found = false;
            for (uniq_seqs.items, 0..) |u, ui| {
                if (std.mem.eql(u8, u, seq)) {
                    ent = @intCast(ui + 1);
                    sym = ent_counts.items[ui];
                    ent_counts.items[ui] += 1;
                    found = true;
                    break;
                }
            }
            if (!found) {
                try uniq_seqs.append(allocator, seq);
                try ent_counts.append(allocator, 1);
                ent = @intCast(uniq_seqs.items.len);
                sym = 0;
            }
            for (seq, 0..) |ch, ri| {
                aatype[pos] = aaToIdx(ch);
                residue_index[pos] = @intCast(ri);
                asym_id[pos] = @intCast(ci + 1);
                entity_id[pos] = ent;
                sym_id[pos] = sym;
                pos += 1;
            }
        }

        // target_feat: [L, 21] for multimer, [L, 22] (col 0 = 0, cols 1..21 = one_hot(aa, 21)) for monomer
        const tf_dim: usize = if (is_multimer) 21 else 22;
        const tf_buf = try eng.allocF32(total_l * tf_dim);
        errdefer tf_buf.deinit();
        const tf = tf_buf.slice(f32)[0 .. total_l * tf_dim];
        @memset(tf, 0.0);
        for (0..total_l) |i| {
            const off: usize = if (is_multimer) 0 else 1;
            tf[i * tf_dim + off + aatype[i]] = 1.0;
        }

        // relpos_feat: [L, L, 73] for multimer, [L, L, 65] for monomer
        const rp_dim: usize = if (is_multimer) 73 else 65;
        const rp_buf = try eng.allocF32(total_l * total_l * rp_dim);
        errdefer rp_buf.deinit();
        const rp = rp_buf.slice(f32)[0 .. total_l * total_l * rp_dim];
        @memset(rp, 0.0);
        for (0..total_l) |i| {
            for (0..total_l) |j| {
                const base = (i * total_l + j) * rp_dim;
                const diff = residue_index[i] - residue_index[j];
                const clipped: usize = @intCast(std.math.clamp(diff + 32, 0, 64));
                const same_chain = asym_id[i] == asym_id[j];
                if (is_multimer) {
                    const off_bin: usize = if (same_chain) clipped else 65;
                    rp[base + off_bin] = 1.0;
                    const same_ent = entity_id[i] == entity_id[j];
                    rp[base + 66] = if (same_ent) 1.0 else 0.0;
                    const rc: usize = @intCast(std.math.clamp(sym_id[i] - sym_id[j] + 2, 0, 4));
                    rp[base + 67 + (if (same_ent) rc else 5)] = 1.0;
                } else {
                    const off_bin: usize = if (same_chain) clipped else if (asym_id[i] > asym_id[j]) 64 else 0;
                    rp[base + off_bin] = 1.0;
                }
            }
        }

        // MSA + Extra MSA features
        var S_val: usize = 1;
        var E_val: usize = 1;
        var has_extra = false;
        const single_seq_multichain = (msa_opt == null and chains.len > 1);
        if (msa_opt) |m| {
            if (m.rows.len > 0 and m.rows[0].len == total_l) {
                S_val = @min(m.rows.len, max_msa);
                if (m.rows.len > S_val) {
                    E_val = @min(m.rows.len - S_val, max_extra);
                    has_extra = true;
                }
            }
        } else if (single_seq_multichain) {
            // ColabFold / AF2-Multimer single-sequence multi-chain: row 0 = query, rows 1..K = block-diagonal per-chain
            S_val = 1 + chains.len;
        }

        const msa_feat_buf = try eng.allocF32(S_val * total_l * 49);
        errdefer msa_feat_buf.deinit();
        const msa_mask_buf = try eng.allocF32(S_val * total_l);
        errdefer msa_mask_buf.deinit();
        const extra_feat_buf = try eng.allocF32(E_val * total_l * 25);
        errdefer extra_feat_buf.deinit();
        const extra_mask_buf = try eng.allocF32(E_val * total_l);
        errdefer extra_mask_buf.deinit();
        const seq_mask_buf = try eng.allocF32(total_l);
        errdefer seq_mask_buf.deinit();

        const mf = msa_feat_buf.slice(f32)[0 .. S_val * total_l * 49];
        const mm = msa_mask_buf.slice(f32)[0 .. S_val * total_l];
        const ef = extra_feat_buf.slice(f32)[0 .. E_val * total_l * 25];
        const em = extra_mask_buf.slice(f32)[0 .. E_val * total_l];
        const sm = seq_mask_buf.slice(f32)[0..total_l];
        @memset(mf, 0.0);
        @memset(mm, 1.0);
        @memset(ef, 0.0);
        @memset(em, 0.0);
        @memset(sm, 1.0);

        if (msa_opt) |m| {
            if (m.rows.len > 0 and m.rows[0].len == total_l) {
                // Nearest-neighbor cluster profile: assign each extra row to its closest cluster center (Hamming)
                const col_prof = try allocator.alloc(f32, S_val * total_l * 23);
                defer allocator.free(col_prof);
                const col_del = try allocator.alloc(f32, S_val * total_l);
                defer allocator.free(col_del);
                const cluster_cnt = try allocator.alloc(f32, S_val);
                defer allocator.free(cluster_cnt);
                @memset(col_prof, 0.0);
                @memset(col_del, 0.0);
                @memset(cluster_cnt, 0.0);
                for (0..S_val) |s| {
                    cluster_cnt[s] = 1.0;
                    for (0..total_l) |i| {
                        const code = msaCharToIdx(m.rows[s][i]);
                        col_prof[(s * total_l + i) * 23 + code] += 1.0;
                        if (s < m.deletions.len) col_del[s * total_l + i] += @floatFromInt(m.deletions[s][i]);
                    }
                }
                for (S_val..m.rows.len) |r| {
                    const erow = m.rows[r];
                    var best_s: usize = 0;
                    var best_match: usize = 0;
                    const max_cmp = @min(S_val, 64);
                    for (0..max_cmp) |s| {
                        const crow = m.rows[s];
                        var matches: usize = 0;
                        for (0..total_l) |i| {
                            if (erow[i] == crow[i]) matches += 1;
                        }
                        if (matches > best_match) {
                            best_match = matches;
                            best_s = s;
                        }
                    }
                    cluster_cnt[best_s] += 1.0;
                    for (0..total_l) |i| {
                        const code = msaCharToIdx(erow[i]);
                        col_prof[(best_s * total_l + i) * 23 + code] += 1.0;
                        if (r < m.deletions.len) col_del[best_s * total_l + i] += @floatFromInt(m.deletions[r][i]);
                    }
                }
                for (0..S_val) |s| {
                    const inv_c: f32 = 1.0 / cluster_cnt[s];
                    for (0..total_l) |i| {
                        const o49 = (s * total_l + i) * 49;
                        const code = msaCharToIdx(m.rows[s][i]);
                        mf[o49 + code] = 1.0;
                        const d: f32 = if (s < m.deletions.len) @floatFromInt(m.deletions[s][i]) else 0.0;
                        mf[o49 + 23] = if (d > 0.0) 1.0 else 0.0;
                        mf[o49 + 24] = deletionValue(d);
                        for (0..23) |k| {
                            mf[o49 + 25 + k] = col_prof[(s * total_l + i) * 23 + k] * inv_c;
                        }
                        mf[o49 + 48] = deletionValue(col_del[s * total_l + i] * inv_c);
                    }
                }
                if (has_extra) {
                    for (0..E_val) |e| {
                        const src_r = S_val + e;
                        for (0..total_l) |i| {
                            const o25 = (e * total_l + i) * 25;
                            const code = msaCharToIdx(m.rows[src_r][i]);
                            ef[o25 + code] = 1.0;
                            const d: f32 = if (src_r < m.deletions.len) @floatFromInt(m.deletions[src_r][i]) else 0.0;
                            ef[o25 + 23] = if (d > 0.0) 1.0 else 0.0;
                            ef[o25 + 24] = deletionValue(d);
                            em[e * total_l + i] = 1.0;
                        }
                    }
                } else {
                    for (0..total_l) |i| ef[i * 25 + 0] = 1.0;
                }
            } else {
                // Single-sequence fallback when MSA width doesn't match
                for (0..total_l) |i| {
                    const o49 = i * 49;
                    mf[o49 + aatype[i]] = 1.0;
                    mf[o49 + 25 + aatype[i]] = 1.0;
                    ef[i * 25 + 0] = 1.0;
                }
            }
        } else if (single_seq_multichain) {
            // Row 0 = full query; rows 1..K = each chain with gaps (21) elsewhere
            for (0..total_l) |i| {
                const o49 = i * 49;
                mf[o49 + aatype[i]] = 1.0;
                mf[o49 + 25 + aatype[i]] = 1.0;
                ef[i * 25 + 0] = 1.0;
            }
            for (0..chains.len) |ci| {
                const s = ci + 1;
                const cid: i32 = @intCast(ci + 1);
                for (0..total_l) |i| {
                    const o49 = (s * total_l + i) * 49;
                    const code: usize = if (asym_id[i] == cid) aatype[i] else 21;
                    mf[o49 + code] = 1.0;
                    mf[o49 + 25 + code] = 1.0;
                }
            }
        } else {
            for (0..total_l) |i| {
                const o49 = i * 49;
                mf[o49 + aatype[i]] = 1.0;
                mf[o49 + 25 + aatype[i]] = 1.0;
                ef[i * 25 + 0] = 1.0;
            }
        }

        return .{
            .allocator = allocator,
            .L = L,
            .S = @intCast(S_val),
            .E = @intCast(E_val),
            .is_multimer = is_multimer,
            .n_chains = @intCast(chains.len),
            .aatype = aatype,
            .residue_index = residue_index,
            .asym_id = asym_id,
            .entity_id = entity_id,
            .sym_id = sym_id,
            .target_feat_buf = tf_buf,
            .relpos_feat_buf = rp_buf,
            .msa_feat_buf = msa_feat_buf,
            .msa_mask_buf = msa_mask_buf,
            .extra_feat_buf = extra_feat_buf,
            .extra_mask_buf = extra_mask_buf,
            .seq_mask_buf = seq_mask_buf,
        };
    }
};

// ============================================================================
// AlphaFold2 Model
// ============================================================================

pub const Af2Result = struct {
    allocator: Allocator,
    L: u32,
    pos37: []f32, // [L, 37, 3]
    plddt: []f32, // [L] (0..100)
    mean_plddt: f32,
    ptm: f32,
    iptm: f32,
    ipsae: f32 = 0.0,
    pdockq: f32 = 0.0,
    pdockq2: f32 = 0.0,
    lis: f32 = 0.0,
    ranking_score: f32,
    has_tm: bool,
    // Optional captured Evoformer embeddings (`--save-emb` / `--embed-only`)
    single_emb: ?[]f32 = null, // [L, 384]
    pair_emb: ?[]f32 = null, // [L, L, 128]
    msa_first_emb: ?[]f32 = null, // [L, 256]

    pub fn deinit(self: *Af2Result) void {
        self.allocator.free(self.pos37);
        self.allocator.free(self.plddt);
        if (self.single_emb) |e| self.allocator.free(e);
        if (self.pair_emb) |e| self.allocator.free(e);
        if (self.msa_first_emb) |e| self.allocator.free(e);
        self.* = undefined;
    }
};

/// Per-residue structural template features for AF2 `TemplateEmbedding`.
pub const Af2Template = struct {
    allocator: Allocator,
    L: u32,
    aatype: []u8, // [L] 0..21 (20=UNK, 21=gap)
    pb_pos: [][3]f32, // [L] CB (or CA for GLY)
    pb_mask: []f32, // [L]
    n_pos: [][3]f32, // [L]
    ca_pos: [][3]f32, // [L]
    c_pos: [][3]f32, // [L]
    bb_mask: []f32, // [L] 1.0 if N, CA, C resolved
    n_mapped: usize,

    pub fn deinit(self: *Af2Template) void {
        self.allocator.free(self.aatype);
        self.allocator.free(self.pb_pos);
        self.allocator.free(self.pb_mask);
        self.allocator.free(self.n_pos);
        self.allocator.free(self.ca_pos);
        self.allocator.free(self.c_pos);
        self.allocator.free(self.bb_mask);
        self.* = undefined;
    }
};

/// Build an `Af2Template` from a parsed `.cif`/`.pdb` structure aligned onto `inp`.
pub fn buildTemplateFromParsed(
    allocator: Allocator,
    inp: *const Af2Input,
    parsed: *const sio.ParsedStructure,
    template_chain_id: ?[]const u8,
) !Af2Template {
    const L: usize = inp.L;
    const aatype = try allocator.alloc(u8, L);
    errdefer allocator.free(aatype);
    const pb_pos = try allocator.alloc([3]f32, L);
    errdefer allocator.free(pb_pos);
    const pb_mask = try allocator.alloc(f32, L);
    errdefer allocator.free(pb_mask);
    const n_pos = try allocator.alloc([3]f32, L);
    errdefer allocator.free(n_pos);
    const ca_pos = try allocator.alloc([3]f32, L);
    errdefer allocator.free(ca_pos);
    const c_pos = try allocator.alloc([3]f32, L);
    errdefer allocator.free(c_pos);
    const bb_mask = try allocator.alloc(f32, L);
    errdefer allocator.free(bb_mask);

    @memset(aatype, 0);
    @memset(pb_pos, .{ 0, 0, 0 });
    @memset(pb_mask, 0.0);
    @memset(n_pos, .{ 0, 0, 0 });
    @memset(ca_pos, .{ 0, 0, 0 });
    @memset(c_pos, .{ 0, 0, 0 });
    @memset(bb_mask, 0.0);

    // Group template polymer residues (optionally filtered by chain ID)
    const filter_cid: ?u8 = if (template_chain_id) |tc| (if (tc.len > 0) tc[0] else null) else null;
    const TplRes = struct { start: usize, end: usize, aa_idx: u8 };
    var tpl_res: std.ArrayList(TplRes) = .empty;
    defer tpl_res.deinit(allocator);
    {
        var ai: usize = 0;
        while (ai < parsed.atoms.len) {
            const a = parsed.atoms[ai];
            if (a.is_het or (filter_cid != null and a.chain_id != filter_cid.?)) {
                ai += 1;
                continue;
            }
            const rstart = ai;
            const rseq = a.resseq;
            const ins = a.ins_code;
            const cid = a.chain_id;
            ai += 1;
            while (ai < parsed.atoms.len) : (ai += 1) {
                const b = parsed.atoms[ai];
                if (b.is_het or b.chain_id != cid or b.resseq != rseq or b.ins_code != ins) break;
            }
            const aa1 = sio.res3ToAa1(a.compId()) orelse continue;
            try tpl_res.append(allocator, .{ .start = rstart, .end = ai, .aa_idx = aaToIdx(aa1) });
        }
    }

    // Simple position-aligned mapping per chain (exact match up to min length when residue order matches)
    var n_mapped: usize = 0;
    const n_copy = @min(L, tpl_res.items.len);
    for (0..n_copy) |ri| {
        const tr = tpl_res.items[ri];
        aatype[ri] = tr.aa_idx;
        var has_n = false;
        var has_ca = false;
        var has_c = false;
        var has_cb = false;
        for (parsed.atoms[tr.start..tr.end]) |at| {
            const an = at.atomName();
            if (std.mem.eql(u8, an, "N")) {
                n_pos[ri] = at.pos;
                has_n = true;
            } else if (std.mem.eql(u8, an, "CA")) {
                ca_pos[ri] = at.pos;
                has_ca = true;
            } else if (std.mem.eql(u8, an, "C")) {
                c_pos[ri] = at.pos;
                has_c = true;
            } else if (std.mem.eql(u8, an, "CB")) {
                pb_pos[ri] = at.pos;
                has_cb = true;
            }
        }
        if (has_cb) {
            pb_mask[ri] = 1.0;
            n_mapped += 1;
        } else if (has_ca) {
            pb_pos[ri] = ca_pos[ri];
            pb_mask[ri] = 1.0;
            n_mapped += 1;
        }
        if (has_n and has_ca and has_c) bb_mask[ri] = 1.0;
    }

    return .{
        .allocator = allocator,
        .L = inp.L,
        .aatype = aatype,
        .pb_pos = pb_pos,
        .pb_mask = pb_mask,
        .n_pos = n_pos,
        .ca_pos = ca_pos,
        .c_pos = c_pos,
        .bb_mask = bb_mask,
        .n_mapped = n_mapped,
    };
}

const TemplateEmbedder = struct {
    is_multimer: bool,
    // Pair embedder (combined [64, 88] + bias [64])
    emb_w: gpu.WeightBuf,
    emb_b: metal.Buffer,
    // Multimer query projection (optional)
    query_ln: ?LayerNorm = null,
    query_lin: ?gpu.Linear = null,
    linear_t: ?gpu.Linear = null, // [128, 64]
    // Monomer pointwise attention (optional)
    pw_q: ?gpu.WeightBuf = null, // [64, 128]
    pw_kv: ?gpu.WeightBuf = null, // [128, 64]
    pw_out: ?gpu.Linear = null, // [128, 64]
    // Shared 2-block template pair stack at C=64
    blocks: [2]PairStack,
    out_ln: LayerNorm,

    const c_tpl: u32 = 64;
    const feat_dim: usize = 88; // 39 dgram + 1 pb_mask + 22 aa1 + 22 aa2 + 3 unit_vec + 1 bb_mask
    const num_dgram_bins: usize = 39;

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, is_multimer: bool, prefer_bf16: bool) !?TemplateEmbedder {
        if (store.get("template_embedder.template_pair_stack.layer_norm.scale") == null) return null;
        var emb_w: gpu.WeightBuf = undefined;
        var emb_b: metal.Buffer = undefined;
        var query_ln: ?LayerNorm = null;
        var query_lin: ?gpu.Linear = null;
        var linear_t: ?gpu.Linear = null;
        var pw_q: ?gpu.WeightBuf = null;
        var pw_kv: ?gpu.WeightBuf = null;
        var pw_out: ?gpu.Linear = null;

        if (is_multimer) {
            // Fuse the 8 template feature linears into one [64, 88] weight + sum all 9 biases
            const specs = [_]struct { name: []const u8, cols: usize }{
                .{ .name = "template_embedder.template_pair_embedder.dgram_linear", .cols = 39 },
                .{ .name = "template_embedder.template_pair_embedder.pseudo_beta_mask_linear", .cols = 1 },
                .{ .name = "template_embedder.template_pair_embedder.aatype_linear_1", .cols = 22 },
                .{ .name = "template_embedder.template_pair_embedder.aatype_linear_2", .cols = 22 },
                .{ .name = "template_embedder.template_pair_embedder.x_linear", .cols = 1 },
                .{ .name = "template_embedder.template_pair_embedder.y_linear", .cols = 1 },
                .{ .name = "template_embedder.template_pair_embedder.z_linear", .cols = 1 },
                .{ .name = "template_embedder.template_pair_embedder.backbone_mask_linear", .cols = 1 },
            };
            const w88 = try allocator.alloc(f32, c_tpl * feat_dim);
            defer allocator.free(w88);
            const bsum = try allocator.alloc(f32, c_tpl);
            defer allocator.free(bsum);
            @memset(w88, 0.0);
            @memset(bsum, 0.0);
            var col_off: usize = 0;
            var kn: [256]u8 = undefined;
            for (specs) |sp| {
                const sw = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&kn, "{s}.weight", .{sp.name}));
                defer allocator.free(sw);
                const sb = try loadF32Alloc(allocator, store, try std.fmt.bufPrint(&kn, "{s}.bias", .{sp.name}));
                defer allocator.free(sb);
                for (0..c_tpl) |r| {
                    @memcpy(w88[r * feat_dim + col_off ..][0..sp.cols], sw[r * sp.cols ..][0..sp.cols]);
                    bsum[r] += sb[r];
                }
                col_off += sp.cols;
            }
            const qb = try loadF32Alloc(allocator, store, "template_embedder.template_pair_embedder.query_embedding_linear.bias");
            defer allocator.free(qb);
            for (0..c_tpl) |r| bsum[r] += qb[r];

            const w_buf = try eng.allocF32(c_tpl * feat_dim);
            errdefer w_buf.deinit();
            @memcpy(w_buf.slice(f32)[0 .. c_tpl * feat_dim], w88);
            emb_w = .{ .buf = w_buf, .kind = .f32 };

            emb_b = try eng.allocF32(c_tpl);
            errdefer emb_b.deinit();
            @memcpy(emb_b.slice(f32)[0..c_tpl], bsum);

            query_ln = try LayerNorm.load(eng, store, "template_embedder.template_pair_embedder.query_embedding_layer_norm");
            query_lin = try eng.loadLinear(store, "template_embedder.template_pair_embedder.query_embedding_linear", false, prefer_bf16);
            linear_t = try eng.loadLinear(store, "template_embedder.linear_t", true, prefer_bf16);
        } else {
            emb_w = try eng.loadWeight(store, "template_embedder.template_pair_embedder.linear.weight", false);
            errdefer emb_w.deinit();
            emb_b = try eng.loadF32(store, "template_embedder.template_pair_embedder.linear.bias");
            errdefer emb_b.deinit();
            pw_q = try eng.loadWeight(store, "template_embedder.template_pointwise_att.mha.qkv.q.weight", false);
            errdefer pw_q.?.deinit();
            pw_kv = try eng.loadWeight(store, "template_embedder.template_pointwise_att.mha.qkv.kv.weight", false);
            errdefer pw_kv.?.deinit();
            pw_out = try eng.loadLinear(store, "template_embedder.template_pointwise_att.mha.out", true, prefer_bf16);
        }
        errdefer {
            if (query_ln) |ln| ln.deinit();
            if (query_lin) |l| l.deinit();
            if (linear_t) |l| l.deinit();
            if (pw_q) |w| w.deinit();
            if (pw_kv) |w| w.deinit();
            if (pw_out) |l| l.deinit();
        }
        const b1 = try PairStack.load(allocator, eng, store, "template_embedder.template_pair_stack.blocks.block_1", prefer_bf16);
        errdefer b1.deinit();
        const b2 = try PairStack.load(allocator, eng, store, "template_embedder.template_pair_stack.blocks.block_2", prefer_bf16);
        errdefer b2.deinit();
        const out_ln = try LayerNorm.load(eng, store, "template_embedder.template_pair_stack.layer_norm");
        return .{
            .is_multimer = is_multimer,
            .emb_w = emb_w,
            .emb_b = emb_b,
            .query_ln = query_ln,
            .query_lin = query_lin,
            .linear_t = linear_t,
            .pw_q = pw_q,
            .pw_kv = pw_kv,
            .pw_out = pw_out,
            .blocks = .{ b1, b2 },
            .out_ln = out_ln,
        };
    }

    fn deinit(self: TemplateEmbedder) void {
        self.emb_w.deinit();
        self.emb_b.deinit();
        if (self.query_ln) |ln| ln.deinit();
        if (self.query_lin) |l| l.deinit();
        if (self.linear_t) |l| l.deinit();
        if (self.pw_q) |w| w.deinit();
        if (self.pw_kv) |w| w.deinit();
        if (self.pw_out) |l| l.deinit();
        self.blocks[0].deinit();
        self.blocks[1].deinit();
        self.out_ln.deinit();
    }

    fn fillPairFeats(tpl_opt: ?*const Af2Template, L: u32, dst: []f32) void {
        const lu: usize = L;
        @memset(dst, 0.0);
        // 39-bin Cβ distogram edges: linspace(3.25, 50.75, 38)
        var edges: [num_dgram_bins - 1]f32 = undefined;
        for (0..(num_dgram_bins - 1)) |bi| {
            edges[bi] = 3.25 + (50.75 - 3.25) * (@as(f32, @floatFromInt(bi)) / @as(f32, @floatFromInt(num_dgram_bins - 2)));
        }
        if (tpl_opt == null) {
            // Blank template: aatype=0, all masks=0, all positions=0 -> dgram bin 0, aa1[0]=1, aa2[0]=1
            for (0..lu * lu) |ij| {
                const base = ij * feat_dim;
                dst[base + 0] = 1.0; // distogram bin 0
                dst[base + 40] = 1.0; // aatype_1[0]
                dst[base + 62] = 1.0; // aatype_2[0]
            }
            return;
        }
        const tpl = tpl_opt.?;
        for (0..lu) |i| {
            const aa_i: usize = @min(tpl.aatype[i], 21);
            const pb_i = tpl.pb_pos[i];
            const pbm_i = tpl.pb_mask[i];
            const n_i = tpl.n_pos[i];
            const ca_i = tpl.ca_pos[i];
            const c_i = tpl.c_pos[i];
            const bbm_i = tpl.bb_mask[i];

            // Build orthonormal backbone frame at residue i: x = norm(C - CA), y = gram-schmidt(N - CA), z = x × y
            var ex: [3]f32 = .{ 1, 0, 0 };
            var ey: [3]f32 = .{ 0, 1, 0 };
            var ez: [3]f32 = .{ 0, 0, 1 };
            var frame_ok = false;
            if (bbm_i > 0.5) {
                const vx = [3]f32{ c_i[0] - ca_i[0], c_i[1] - ca_i[1], c_i[2] - ca_i[2] };
                const nx = @sqrt(vx[0] * vx[0] + vx[1] * vx[1] + vx[2] * vx[2]);
                if (nx > 1e-6) {
                    ex = .{ vx[0] / nx, vx[1] / nx, vx[2] / nx };
                    const u = [3]f32{ n_i[0] - ca_i[0], n_i[1] - ca_i[1], n_i[2] - ca_i[2] };
                    const dt = u[0] * ex[0] + u[1] * ex[1] + u[2] * ex[2];
                    const vy = [3]f32{ u[0] - dt * ex[0], u[1] - dt * ex[1], u[2] - dt * ex[2] };
                    const ny = @sqrt(vy[0] * vy[0] + vy[1] * vy[1] + vy[2] * vy[2]);
                    if (ny > 1e-6) {
                        ey = .{ vy[0] / ny, vy[1] / ny, vy[2] / ny };
                        ez = .{
                            ex[1] * ey[2] - ex[2] * ey[1],
                            ex[2] * ey[0] - ex[0] * ey[2],
                            ex[0] * ey[1] - ex[1] * ey[0],
                        };
                        frame_ok = true;
                    }
                }
            }
            for (0..lu) |j| {
                const base = (i * lu + j) * feat_dim;
                const pb_j = tpl.pb_pos[j];
                const dx = pb_i[0] - pb_j[0];
                const dy = pb_i[1] - pb_j[1];
                const dz = pb_i[2] - pb_j[2];
                const dist = @sqrt(dx * dx + dy * dy + dz * dz);
                var bin: usize = 0;
                for (edges) |e| {
                    if (dist > e) bin += 1;
                }
                dst[base + bin] = 1.0;
                dst[base + 39] = pbm_i * tpl.pb_mask[j];
                dst[base + 40 + aa_i] = 1.0;
                dst[base + 62 + @min(tpl.aatype[j], 21)] = 1.0;
                if (frame_ok and tpl.bb_mask[j] > 0.5) {
                    const ca_j = tpl.ca_pos[j];
                    const wx = ca_j[0] - ca_i[0];
                    const wy = ca_j[1] - ca_i[1];
                    const wz = ca_j[2] - ca_i[2];
                    const lx = ex[0] * wx + ex[1] * wy + ex[2] * wz;
                    const ly = ey[0] * wx + ey[1] * wy + ey[2] * wz;
                    const lz = ez[0] * wx + ez[1] * wy + ez[2] * wz;
                    const ln = @sqrt(lx * lx + ly * ly + lz * lz);
                    if (ln > 1e-6) {
                        dst[base + 84] = lx / ln;
                        dst[base + 85] = ly / ln;
                        dst[base + 86] = lz / ln;
                    }
                    dst[base + 87] = 1.0;
                }
            }
        }
    }

    fn forwardAdd(
        self: TemplateEmbedder,
        allocator: Allocator,
        eng: *gpu.Engine,
        z_buf: metal.Buffer, // [L*L, 128] updated in place
        templates: []const Af2Template,
        L: u32,
        z_norm_128: metal.Buffer, // scratch [L*L, 128]
    ) !void {
        // Multimer v3 runs 1 blank template even when T == 0; monomer skips when T == 0
        if (!self.is_multimer and templates.len == 0) return;
        const n_t: usize = if (templates.len == 0) 1 else templates.len;
        const LL_u: usize = @as(usize, L) * L;
        const LL: u32 = @intCast(LL_u);

        const feat_buf = try eng.allocF32(LL_u * feat_dim);
        defer feat_buf.deinit();
        const act_buf = try eng.allocF32(LL_u * c_tpl);
        defer act_buf.deinit();
        const acc_buf = try eng.allocF32(LL_u * c_tpl);
        defer acc_buf.deinit();
        @memset(acc_buf.slice(f32)[0 .. LL_u * c_tpl], 0.0);

        // Scratch for C=64 template pair stack
        const t_norm = try eng.allocF32(LL_u * c_tpl);
        defer t_norm.deinit();
        const t_2c_a = try eng.allocF32(LL_u * 2 * c_tpl);
        defer t_2c_a.deinit();
        const t_2c_b = try eng.allocF32(LL_u * 2 * c_tpl);
        defer t_2c_b.deinit();
        const t_tmp1 = try eng.allocF32(LL_u * c_tpl);
        defer t_tmp1.deinit();
        const t_tmp2 = try eng.allocF32(LL_u * c_tpl);
        defer t_tmp2.deinit();
        const t_bias = try eng.allocF32(LL_u * 4);
        defer t_bias.deinit();
        const t_q = try eng.allocF32(LL_u * c_tpl);
        defer t_q.deinit();
        const t_k = try eng.allocF32(LL_u * c_tpl);
        defer t_k.deinit();
        const t_v = try eng.allocF32(LL_u * c_tpl);
        defer t_v.deinit();
        const t_g = try eng.allocF32(LL_u * c_tpl);
        defer t_g.deinit();
        const t_o = try eng.allocF32(LL_u * c_tpl);
        defer t_o.deinit();
        const t_tr = try eng.allocF32(LL_u * 128);
        defer t_tr.deinit();

        // Precompute query_ln(z_buf) for multimer
        if (self.is_multimer) {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            self.query_ln.?.forward(eng, &enc, z_buf, z_norm_128, LL, 128);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // For monomer pointwise attention over templates, store reps [n_t, LL, 64]
        var mono_reps: ?[]f32 = null;
        defer if (mono_reps) |mr| allocator.free(mr);
        if (!self.is_multimer) {
            mono_reps = try allocator.alloc(f32, n_t * LL_u * c_tpl);
        }

        for (0..n_t) |ti| {
            const tpl_opt: ?*const Af2Template = if (templates.len == 0) null else &templates[ti];
            fillPairFeats(tpl_opt, L, feat_buf.slice(f32)[0 .. LL_u * feat_dim]);

            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.gemmNT(&enc, feat_buf, self.emb_w, self.emb_b, act_buf, LL, c_tpl, feat_dim, false);
            if (self.is_multimer) {
                eng.gemmNT(&enc, z_norm_128, self.query_lin.?.w, null, act_buf, LL, c_tpl, 128, true);
            }
            for (self.blocks) |ps| {
                if (self.is_multimer) {
                    encodePairStack(eng, &enc, ps, act_buf, L, t_norm, t_2c_a, t_2c_b, t_tmp1, t_tmp2, t_bias, t_q, t_k, t_v, t_g, t_o, t_tr);
                } else {
                    // Monomer order: attentions BEFORE multiplications
                    for ([_]TriAttn{ ps.tri_att_start, ps.tri_att_end }) |ta| {
                        const C = ta.mha.q.in_dim;
                        ta.norm.forward(eng, &enc, act_buf, t_norm, LL, C);
                        eng.linear(&enc, t_norm, ta.linear_b, t_bias, LL);
                        eng.linear(&enc, t_norm, ta.mha.q, t_q, LL);
                        eng.linear(&enc, t_norm, ta.mha.k, t_k, LL);
                        eng.linear(&enc, t_norm, ta.mha.v, t_v, LL);
                        eng.linear(&enc, t_norm, ta.mha.gate, t_g, LL);
                        eng.triAttn(&enc, t_q, t_k, t_v, t_g, t_bias, t_o, L, ta.mha.num_heads, ta.mha.head_dim, ta.starting);
                        eng.gemmNT(&enc, t_o, ta.mha.out.w, ta.mha.out.b, act_buf, LL, C, ta.mha.out.in_dim, true);
                    }
                    for ([_]TriMul{ ps.tri_mul_out, ps.tri_mul_in }) |tm| {
                        const C = tm.p_in.in_dim;
                        tm.norm_in.forward(eng, &enc, act_buf, t_norm, LL, C);
                        eng.linear(&enc, t_norm, tm.p_in, t_2c_a, LL);
                        eng.linear(&enc, t_norm, tm.g_in, t_2c_b, LL);
                        eng.sigmoidMul(&enc, t_2c_b, t_2c_a, t_2c_a, LL * 2 * C);
                        eng.triMulPacked(&enc, t_2c_a, t_tmp1, L, C, tm.outgoing);
                        tm.norm_out.forward(eng, &enc, t_tmp1, t_tmp2, LL, C);
                        eng.linear(&enc, t_tmp2, tm.p_out, t_tmp1, LL);
                        eng.linear(&enc, t_norm, tm.g_out, t_tmp2, LL);
                        eng.sigmoidMulAdd(&enc, act_buf, t_tmp2, t_tmp1, LL * C);
                    }
                    ps.pair_transition.forwardAdd(eng, &enc, act_buf, LL, t_norm, t_tr);
                }
            }
            self.out_ln.forward(eng, &enc, act_buf, act_buf, LL, c_tpl);
            if (self.is_multimer) {
                eng.addScaled(&enc, acc_buf, act_buf, @intCast(LL_u * c_tpl), 1.0 / @as(f32, @floatFromInt(n_t)));
            }
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);

            if (mono_reps) |mr| {
                @memcpy(mr[ti * LL_u * c_tpl ..][0 .. LL_u * c_tpl], act_buf.slice(f32)[0 .. LL_u * c_tpl]);
            }
        }

        if (self.is_multimer) {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.reluInplace(&enc, acc_buf, @intCast(LL_u * c_tpl));
            eng.gemmNT(&enc, acc_buf, self.linear_t.?.w, self.linear_t.?.b, z_buf, LL, 128, c_tpl, true);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        } else {
            // Monomer pointwise attention across templates at each (i, j) pair
            const q_buf = try eng.allocF32(LL_u * c_tpl);
            defer q_buf.deinit();
            const o_buf = try eng.allocF32(LL_u * c_tpl);
            defer o_buf.deinit();
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.gemmNT(&enc, z_buf, self.pw_q.?, null, q_buf, LL, c_tpl, 128, false);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            const kv_buf = try eng.allocF32(LL_u * 2 * c_tpl);
            defer kv_buf.deinit();
            const mr = mono_reps.?;
            const k_all = try allocator.alloc(f32, n_t * LL_u * c_tpl);
            defer allocator.free(k_all);
            const v_all = try allocator.alloc(f32, n_t * LL_u * c_tpl);
            defer allocator.free(v_all);
            for (0..n_t) |ti| {
                @memcpy(act_buf.slice(f32)[0 .. LL_u * c_tpl], mr[ti * LL_u * c_tpl ..][0 .. LL_u * c_tpl]);
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.gemmNT(&enc, act_buf, self.pw_kv.?, null, kv_buf, LL, 2 * c_tpl, c_tpl, false);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
                const kvs = kv_buf.slice(f32);
                for (0..LL_u) |ij| {
                    @memcpy(k_all[(ti * LL_u + ij) * c_tpl ..][0..c_tpl], kvs[ij * 2 * c_tpl ..][0..c_tpl]);
                    @memcpy(v_all[(ti * LL_u + ij) * c_tpl ..][0..c_tpl], kvs[ij * 2 * c_tpl + c_tpl ..][0..c_tpl]);
                }
            }
            const q_s = q_buf.slice(f32);
            const o_s = o_buf.slice(f32);
            const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(c_tpl)));
            for (0..LL_u) |ij| {
                const qr = q_s[ij * c_tpl ..][0..c_tpl];
                var logits: [16]f32 = undefined;
                const nt_eff = @min(n_t, 16);
                var mx: f32 = -std.math.inf(f32);
                for (0..nt_eff) |ti| {
                    const kr = k_all[(ti * LL_u + ij) * c_tpl ..][0..c_tpl];
                    var s: f32 = 0.0;
                    for (0..c_tpl) |d| s += qr[d] * kr[d];
                    logits[ti] = s * scale;
                    if (logits[ti] > mx) mx = logits[ti];
                }
                var sum_e: f32 = 0.0;
                for (0..nt_eff) |ti| {
                    logits[ti] = @exp(logits[ti] - mx);
                    sum_e += logits[ti];
                }
                const out_r = o_s[ij * c_tpl ..][0..c_tpl];
                @memset(out_r, 0.0);
                const inv_s: f32 = 1.0 / sum_e;
                for (0..nt_eff) |ti| {
                    const w = logits[ti] * inv_s;
                    const vr = v_all[(ti * LL_u + ij) * c_tpl ..][0..c_tpl];
                    for (0..c_tpl) |d| out_r[d] += w * vr[d];
                }
            }
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.gemmNT(&enc, o_buf, self.pw_out.?.w, self.pw_out.?.b, z_buf, LL, 128, c_tpl, true);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }
    }
};

pub const AlphaFold2 = struct {
    allocator: Allocator,
    eng: *gpu.Engine,
    is_multimer: bool,
    opm_first: bool,
    has_tm: bool,
    position_scale: f32,
    // InputEmbedder
    linear_i: gpu.Linear,
    linear_j: gpu.Linear,
    linear_target_msa: gpu.Linear,
    linear_msa: gpu.Linear,
    relpos_linear: gpu.Linear,
    // RecyclingEmbedder
    recycle_norm_m: LayerNorm,
    recycle_norm_z: LayerNorm,
    recycle_dgram: gpu.Linear,
    // ExtraMSA
    extra_embed: gpu.Linear,
    extra_blocks: []ExtraMsaBlock,
    // Evoformer
    evo_blocks: []EvoformerBlock,
    single_proj: gpu.Linear,
    // Optional TemplateEmbedder (multimer v3 & monomer pTM)
    template_embedder: ?TemplateEmbedder = null,
    // Structure Module
    sm: StructureModule,
    // Aux heads
    plddt_norm: LayerNorm,
    plddt_l1: gpu.Linear,
    plddt_l2: gpu.Linear,
    plddt_l3: gpu.Linear,
    tm_linear: ?gpu.Linear,

    pub fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefer_bf16: bool) !AlphaFold2 {
        eng.beginWeightCacheStore(store, prefer_bf16);
        errdefer eng.abortWeightCache();
        const is_multimer = store.get("structure_module.fold.ipa.linear_k.weight") != null;
        const has_tm = store.get("aux_heads.tm.linear.weight") != null;

        const linear_i = try eng.loadLinear(store, "input_embedder.linear_i", true, prefer_bf16);
        errdefer linear_i.deinit();
        const linear_j = try eng.loadLinear(store, "input_embedder.linear_j", true, prefer_bf16);
        errdefer linear_j.deinit();
        const linear_target_msa = try eng.loadLinear(store, "input_embedder.linear_target_msa", true, prefer_bf16);
        errdefer linear_target_msa.deinit();
        const linear_msa = try eng.loadLinear(store, "input_embedder.linear_msa", true, prefer_bf16);
        errdefer linear_msa.deinit();
        const relpos_linear = try eng.loadLinear(store, "input_embedder.relpos_encoding.linear", true, prefer_bf16);
        errdefer relpos_linear.deinit();

        const recycle_norm_m = try LayerNorm.load(eng, store, "recycling_embedder.layer_norm_m");
        errdefer recycle_norm_m.deinit();
        const recycle_norm_z = try LayerNorm.load(eng, store, "recycling_embedder.layer_norm_z");
        errdefer recycle_norm_z.deinit();
        const recycle_dgram = try eng.loadLinear(store, "recycling_embedder.linear", true, prefer_bf16);
        errdefer recycle_dgram.deinit();

        const extra_embed = try eng.loadLinear(store, "extra_msa_embedder.linear", true, prefer_bf16);
        errdefer extra_embed.deinit();

        // Count extra & evoformer blocks
        var n_extra: usize = 0;
        var nb: [128]u8 = undefined;
        while (store.get(try std.fmt.bufPrint(&nb, "extra_msa_stack.blocks.block_{d}.msa_transition.linear_1.bias", .{n_extra + 1})) != null) {
            n_extra += 1;
        }
        var n_evo: usize = 0;
        while (store.get(try std.fmt.bufPrint(&nb, "evoformer.blocks.block_{d}.msa_transition.linear_1.bias", .{n_evo + 1})) != null) {
            n_evo += 1;
        }
        if (n_evo == 0) return error.InvalidSafetensors;

        const extra_blocks = try allocator.alloc(ExtraMsaBlock, n_extra);
        var loaded_extra: usize = 0;
        errdefer {
            for (extra_blocks[0..loaded_extra]) |blk| blk.deinit();
            allocator.free(extra_blocks);
        }
        for (0..n_extra) |i| {
            extra_blocks[i] = try ExtraMsaBlock.load(allocator, eng, store, i + 1, prefer_bf16);
            loaded_extra += 1;
        }

        const evo_blocks = try allocator.alloc(EvoformerBlock, n_evo);
        var loaded_evo: usize = 0;
        errdefer {
            for (evo_blocks[0..loaded_evo]) |blk| blk.deinit();
            allocator.free(evo_blocks);
        }
        for (0..n_evo) |i| {
            evo_blocks[i] = try EvoformerBlock.load(allocator, eng, store, i + 1, prefer_bf16);
            loaded_evo += 1;
        }

        const single_proj = try eng.loadLinear(store, "evoformer.single_projection", true, prefer_bf16);
        errdefer single_proj.deinit();
        const sm = try StructureModule.load(allocator, eng, store, is_multimer, prefer_bf16);
        errdefer sm.deinit();

        const plddt_norm = try LayerNorm.load(eng, store, "aux_heads.plddt.layer_norm");
        errdefer plddt_norm.deinit();
        const plddt_l1 = try eng.loadLinear(store, "aux_heads.plddt.linear_1", true, prefer_bf16);
        errdefer plddt_l1.deinit();
        const plddt_l2 = try eng.loadLinear(store, "aux_heads.plddt.linear_2", true, prefer_bf16);
        errdefer plddt_l2.deinit();
        const plddt_l3 = try eng.loadLinear(store, "aux_heads.plddt.linear_3", true, prefer_bf16);
        errdefer plddt_l3.deinit();
        const tm_linear: ?gpu.Linear = if (has_tm) try eng.loadLinear(store, "aux_heads.tm.linear", true, prefer_bf16) else null;
        errdefer if (tm_linear) |tl| tl.deinit();
        const template_embedder = try TemplateEmbedder.load(allocator, eng, store, is_multimer, prefer_bf16);
        errdefer if (template_embedder) |te| te.deinit();

        eng.endWeightCache();
        return .{
            .allocator = allocator,
            .eng = eng,
            .is_multimer = is_multimer,
            .opm_first = is_multimer,
            .has_tm = has_tm,
            .position_scale = if (is_multimer) 20.0 else 10.0,
            .linear_i = linear_i,
            .linear_j = linear_j,
            .linear_target_msa = linear_target_msa,
            .linear_msa = linear_msa,
            .relpos_linear = relpos_linear,
            .recycle_norm_m = recycle_norm_m,
            .recycle_norm_z = recycle_norm_z,
            .recycle_dgram = recycle_dgram,
            .extra_embed = extra_embed,
            .extra_blocks = extra_blocks,
            .evo_blocks = evo_blocks,
            .single_proj = single_proj,
            .template_embedder = template_embedder,
            .sm = sm,
            .plddt_norm = plddt_norm,
            .plddt_l1 = plddt_l1,
            .plddt_l2 = plddt_l2,
            .plddt_l3 = plddt_l3,
            .tm_linear = tm_linear,
        };
    }

    pub fn deinit(self: *AlphaFold2) void {
        self.linear_i.deinit();
        self.linear_j.deinit();
        self.linear_target_msa.deinit();
        self.linear_msa.deinit();
        self.relpos_linear.deinit();
        self.recycle_norm_m.deinit();
        self.recycle_norm_z.deinit();
        self.recycle_dgram.deinit();
        self.extra_embed.deinit();
        for (self.extra_blocks) |blk| blk.deinit();
        self.allocator.free(self.extra_blocks);
        for (self.evo_blocks) |blk| blk.deinit();
        self.allocator.free(self.evo_blocks);
        self.evo_blocks = undefined;
        self.single_proj.deinit();
        self.sm.deinit();
        self.plddt_norm.deinit();
        self.plddt_l1.deinit();
        self.plddt_l2.deinit();
        self.plddt_l3.deinit();
        if (self.tm_linear) |tm| tm.deinit();
        if (self.template_embedder) |te| te.deinit();
        self.* = undefined;
    }

    pub fn predict(
        self: *const AlphaFold2,
        inp: *const Af2Input,
        recycles: u32,
        oracle_dir: ?[]const u8,
        io: ?std.Io,
    ) !Af2Result {
        return self.predictWithOptions(inp, recycles, oracle_dir, io, false, false, false);
    }

    pub fn predictWithOptions(
        self: *const AlphaFold2,
        inp: *const Af2Input,
        recycles: u32,
        oracle_dir: ?[]const u8,
        io: ?std.Io,
        capture_embeddings: bool,
        include_pair: bool,
        embed_only: bool,
    ) !Af2Result {
        return self.predictWithTemplates(inp, recycles, oracle_dir, io, capture_embeddings, include_pair, embed_only, &.{});
    }

    pub fn predictWithTemplates(
        self: *const AlphaFold2,
        inp: *const Af2Input,
        recycles: u32,
        oracle_dir: ?[]const u8,
        io: ?std.Io,
        capture_embeddings: bool,
        include_pair: bool,
        embed_only: bool,
        templates: []const Af2Template,
    ) !Af2Result {
        const eng = self.eng;
        const L = inp.L;
        const S = inp.S;
        const E = inp.E;
        const LL_u: usize = @as(usize, L) * L;
        const SL_u: usize = @as(usize, S) * L;
        const EL_u: usize = @as(usize, E) * L;
        const max_ms_u: usize = @max(SL_u, EL_u);
        const LL: u32 = @intCast(LL_u);
        const SL: u32 = @intCast(SL_u);
        const EL: u32 = @intCast(EL_u);

        // State buffers
        const m_buf = try eng.allocF32(SL_u * 256);
        defer m_buf.deinit();
        const e_buf = try eng.allocF32(EL_u * 64);
        defer e_buf.deinit();
        const z_buf = try eng.allocF32(LL_u * 128);
        defer z_buf.deinit();
        const prev_m = try eng.allocF32(@as(usize, L) * 256);
        defer prev_m.deinit();
        const prev_z = try eng.allocF32(LL_u * 128);
        defer prev_z.deinit();
        const dgram_buf = try eng.allocF32(LL_u * 15);
        defer dgram_buf.deinit();
        const single_buf = try eng.allocF32(@as(usize, L) * 384);
        defer single_buf.deinit();

        // Embedder scratch
        const left_buf = try eng.allocF32(@as(usize, L) * 128);
        defer left_buf.deinit();
        const right_buf = try eng.allocF32(@as(usize, L) * 128);
        defer right_buf.deinit();
        const target_msa_buf = try eng.allocF32(@as(usize, L) * 256);
        defer target_msa_buf.deinit();

        // Evoformer & ExtraMSA scratch
        const m_norm = try eng.allocF32(max_ms_u * 256);
        defer m_norm.deinit();
        const m_q = try eng.allocF32(max_ms_u * 256);
        defer m_q.deinit();
        const m_k = try eng.allocF32(max_ms_u * 256);
        defer m_k.deinit();
        const m_v = try eng.allocF32(max_ms_u * 256);
        defer m_v.deinit();
        const m_g = try eng.allocF32(max_ms_u * 256);
        defer m_g.deinit();
        const m_o = try eng.allocF32(max_ms_u * 256);
        defer m_o.deinit();
        const m_tr = try eng.allocF32(max_ms_u * 1024);
        defer m_tr.deinit();
        const q_avg = try eng.allocF32(@as(usize, L) * 64);
        defer q_avg.deinit();
        const opm_a = try eng.allocF32(max_ms_u * 32);
        defer opm_a.deinit();
        const opm_b = try eng.allocF32(max_ms_u * 32);
        defer opm_b.deinit();
        const opm_raw = try eng.allocF32(LL_u * 1024);
        defer opm_raw.deinit();
        const opm_norm = try eng.allocF32(LL_u);
        defer opm_norm.deinit();

        // Pair scratch
        const z_norm = try eng.allocF32(LL_u * 128);
        defer z_norm.deinit();
        const z_2c_a = try eng.allocF32(LL_u * 256);
        defer z_2c_a.deinit();
        const z_2c_b = try eng.allocF32(LL_u * 256);
        defer z_2c_b.deinit();
        const z_tmp1 = try eng.allocF32(LL_u * 128);
        defer z_tmp1.deinit();
        const z_tmp2 = try eng.allocF32(LL_u * 128);
        defer z_tmp2.deinit();
        const z_bias = try eng.allocF32(LL_u * 8);
        defer z_bias.deinit();
        const tri_q = try eng.allocF32(LL_u * 128);
        defer tri_q.deinit();
        const tri_k = try eng.allocF32(LL_u * 128);
        defer tri_k.deinit();
        const tri_v = try eng.allocF32(LL_u * 128);
        defer tri_v.deinit();
        const tri_g = try eng.allocF32(LL_u * 128);
        defer tri_g.deinit();
        const tri_o = try eng.allocF32(LL_u * 128);
        defer tri_o.deinit();
        const z_tr = try eng.allocF32(LL_u * 512);
        defer z_tr.deinit();

        // Structure module scratch
        const sm_s_init = try eng.allocF32(L * 384);
        defer sm_s_init.deinit();
        const sm_s = try eng.allocF32(L * 384);
        defer sm_s.deinit();
        const sm_z = try eng.allocF32(LL * 128);
        defer sm_z.deinit();
        const sm_b2d = try eng.allocF32(LL * 12);
        defer sm_b2d.deinit();
        const sm_rig = try eng.allocF32(L * 12);
        defer sm_rig.deinit();
        const sm_q_sc = try eng.allocF32(L * 192);
        defer sm_q_sc.deinit();
        const sm_k_sc = try eng.allocF32(L * 192);
        defer sm_k_sc.deinit();
        const sm_v_sc = try eng.allocF32(L * 192);
        defer sm_v_sc.deinit();
        const sm_qp_loc = try eng.allocF32(L * 144);
        defer sm_qp_loc.deinit();
        const sm_kp_loc = try eng.allocF32(L * 144);
        defer sm_kp_loc.deinit();
        const sm_vp_loc = try eng.allocF32(L * 288);
        defer sm_vp_loc.deinit();
        const sm_qp = try eng.allocF32(L * 144);
        defer sm_qp.deinit();
        const sm_kp = try eng.allocF32(L * 144);
        defer sm_kp.deinit();
        const sm_vp = try eng.allocF32(L * 288);
        defer sm_vp.deinit();
        const sm_attn = try eng.allocF32(LL * 12);
        defer sm_attn.deinit();
        const sm_fin = try eng.allocF32(L * 2112);
        defer sm_fin.deinit();
        const sm_h1 = try eng.allocF32(L * 384);
        defer sm_h1.deinit();
        const sm_h2 = try eng.allocF32(L * 384);
        defer sm_h2.deinit();
        const sm_upd = try eng.allocF32(L * 6);
        defer sm_upd.deinit();
        const ar_a = try eng.allocF32(L * 128);
        defer ar_a.deinit();
        const ar_h = try eng.allocF32(L * 128);
        defer ar_h.deinit();
        const ar_out = try eng.allocF32(L * 14);
        defer ar_out.deinit();

        // Head buffers
        const plddt_h1 = try eng.allocF32(L * 128);
        defer plddt_h1.deinit();
        const plddt_h2 = try eng.allocF32(L * 128);
        defer plddt_h2.deinit();
        const plddt_logits = try eng.allocF32(L * 50);
        defer plddt_logits.deinit();
        const pae_logits = try eng.allocF32(LL * 64);
        defer pae_logits.deinit();

        // Host pos37 (initialized to zero before pass 0)
        const pos37 = try self.allocator.alloc(f32, @as(usize, L) * 37 * 3);
        errdefer self.allocator.free(pos37);
        @memset(pos37, 0.0);
        @memset(prev_m.slice(f32)[0 .. L * 256], 0.0);
        @memset(prev_z.slice(f32)[0 .. LL * 128], 0.0);

        const plddt_host = try self.allocator.alloc(f32, L);
        errdefer self.allocator.free(plddt_host);

        var mean_plddt: f32 = 0.0;
        var ptm: f32 = 0.0;
        var iptm: f32 = 0.0;

        const prev_ca = try self.allocator.alloc([3]f32, L);
        defer self.allocator.free(prev_ca);
        var has_prev_ca = false;

        const passes = recycles + 1;
        for (0..passes) |pass| {
            const pool = metal.AutoreleasePool.push();
            defer pool.pop();

            // Build 15-bin pseudo-beta distogram from prev pos37
            fillPrevDgram(pos37, inp.aatype, dgram_buf.slice(f32)[0 .. LL * 15], L);

            // Reset rigid frames to identity on host before Structure Module
            {
                const rs = sm_rig.slice(f32)[0 .. L * 12];
                @memset(rs, 0.0);
                for (0..L) |i| {
                    rs[i * 12 + 0] = 1.0;
                    rs[i * 12 + 4] = 1.0;
                    rs[i * 12 + 8] = 1.0;
                }
            }

            // ---- Stage A: InputEmbedder + RecyclingEmbedder ----
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.linear(&enc, inp.target_feat_buf, self.linear_i, left_buf, L);
                eng.linear(&enc, inp.target_feat_buf, self.linear_j, right_buf, L);
                eng.linear(&enc, inp.relpos_feat_buf, self.relpos_linear, z_buf, LL);
                eng.pairOuterAddPair(&enc, z_buf, left_buf, right_buf, L, 128);

                eng.linear(&enc, inp.msa_feat_buf, self.linear_msa, m_buf, SL);
                eng.linear(&enc, inp.target_feat_buf, self.linear_target_msa, target_msa_buf, L);
                eng.addBroadcastRows(&enc, m_buf, target_msa_buf, SL, 256, L);

                // Recycling
                self.recycle_norm_m.forward(eng, &enc, prev_m, target_msa_buf, L, 256);
                eng.addScaled(&enc, m_buf, target_msa_buf, L * 256, 1.0); // row 0 only
                self.recycle_norm_z.forward(eng, &enc, prev_z, z_norm, LL, 128);
                eng.addScaled(&enc, z_buf, z_norm, LL * 128, 1.0);
                eng.gemmNT(&enc, dgram_buf, self.recycle_dgram.w, self.recycle_dgram.b, z_buf, LL, 128, 15, true);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }

            if (pass == 0) {
                if (oracle_dir) |od| {
                    if (io) |io_v| {
                        try checkOracle(self.allocator, io_v, od, "m_init", m_buf.slice(f32)[0 .. SL * 256]);
                        try checkOracle(self.allocator, io_v, od, "z_init", z_buf.slice(f32)[0 .. LL * 128]);
                    }
                }
            }

            // ---- Stage A2: TemplateEmbedding (multimer v3 runs 1 blank template even when T == 0) ----
            if (self.template_embedder) |te| {
                if (te.is_multimer or templates.len > 0) {
                    try te.forwardAdd(self.allocator, eng, z_buf, templates, L, z_norm);
                }
            }

            // ---- Stage B: ExtraMSAStack ----
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.linear(&enc, inp.extra_feat_buf, self.extra_embed, e_buf, EL);
                for (self.extra_blocks) |blk| {
                    if (self.opm_first) {
                        encodeOpm(eng, &enc, blk.opm, e_buf, inp.extra_mask_buf, z_buf, E, L, 64, m_norm, opm_a, opm_b, opm_raw, opm_norm, z_tmp1);
                    }
                    encodeMsaRowAttn(eng, &enc, blk.msa_att_row, e_buf, z_buf, inp.extra_mask_buf, E, L, 64, m_norm, z_norm, z_bias, m_q, m_k, m_v, m_g, m_o);
                    encodeMsaColGlobalAttn(eng, &enc, blk.msa_att_col, e_buf, inp.extra_mask_buf, E, L, 64, m_norm, q_avg, m_q, m_k, m_v, m_g, m_o);
                    blk.msa_transition.forwardAdd(eng, &enc, e_buf, EL, m_norm, m_tr);
                    if (!self.opm_first) {
                        encodeOpm(eng, &enc, blk.opm, e_buf, inp.extra_mask_buf, z_buf, E, L, 64, m_norm, opm_a, opm_b, opm_raw, opm_norm, z_tmp1);
                    }
                    encodePairStack(eng, &enc, blk.pair_stack, z_buf, L, z_norm, z_2c_a, z_2c_b, z_tmp1, z_tmp2, z_bias, tri_q, tri_k, tri_v, tri_g, tri_o, z_tr);
                }
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }

            if (pass == 0) {
                if (oracle_dir) |od| {
                    if (io) |io_v| {
                        try checkOracle(self.allocator, io_v, od, "z_after_extra", z_buf.slice(f32)[0 .. LL * 128]);
                    }
                }
            }

            // ---- Stage C: EvoformerStack (commit every 8 blocks to keep command buffers responsive) ----
            var b_idx: usize = 0;
            while (b_idx < self.evo_blocks.len) {
                const b_end = @min(b_idx + 8, self.evo_blocks.len);
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                for (self.evo_blocks[b_idx..b_end]) |blk| {
                    if (self.opm_first) {
                        encodeOpm(eng, &enc, blk.opm, m_buf, inp.msa_mask_buf, z_buf, S, L, 256, m_norm, opm_a, opm_b, opm_raw, opm_norm, z_tmp1);
                    }
                    encodeMsaRowAttn(eng, &enc, blk.msa_att_row, m_buf, z_buf, inp.msa_mask_buf, S, L, 256, m_norm, z_norm, z_bias, m_q, m_k, m_v, m_g, m_o);
                    encodeMsaColAttn(eng, &enc, blk.msa_att_col, m_buf, inp.msa_mask_buf, S, L, 256, m_norm, m_q, m_k, m_v, m_g, m_o);
                    blk.msa_transition.forwardAdd(eng, &enc, m_buf, SL, m_norm, m_tr);
                    if (!self.opm_first) {
                        encodeOpm(eng, &enc, blk.opm, m_buf, inp.msa_mask_buf, z_buf, S, L, 256, m_norm, opm_a, opm_b, opm_raw, opm_norm, z_tmp1);
                    }
                    encodePairStack(eng, &enc, blk.pair_stack, z_buf, L, z_norm, z_2c_a, z_2c_b, z_tmp1, z_tmp2, z_bias, tri_q, tri_k, tri_v, tri_g, tri_o, z_tr);
                }
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
                b_idx = b_end;
            }

            // ---- Stage D: Single projection + Structure Module + Heads ----
            if (embed_only and pass + 1 == passes) {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.linear(&enc, m_buf, self.single_proj, single_buf, L); // reads first L rows (m[0])
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
                continue;
            }
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);

                eng.linear(&enc, m_buf, self.single_proj, single_buf, L); // reads first L rows (m[0])

                // Structure module init
                self.sm.layer_norm_s.forward(eng, &enc, single_buf, sm_s_init, L, 384);
                eng.linear(&enc, sm_s_init, self.sm.linear_in, sm_s, L);
                self.sm.layer_norm_z.forward(eng, &enc, z_buf, sm_z, LL, 128);
                eng.linear(&enc, sm_z, self.sm.ipa_b, sm_b2d, LL);

                // 8 shared-weight IPA + QuatRigid iterations
                for (0..8) |_| {
                    eng.linear(&enc, sm_s, self.sm.ipa_q, sm_q_sc, L);
                    eng.linear(&enc, sm_s, self.sm.ipa_k, sm_k_sc, L);
                    eng.linear(&enc, sm_s, self.sm.ipa_v, sm_v_sc, L);
                    eng.linear(&enc, sm_s, self.sm.ipa_q_pts, sm_qp_loc, L);
                    eng.linear(&enc, sm_s, self.sm.ipa_k_pts, sm_kp_loc, L);
                    eng.linear(&enc, sm_s, self.sm.ipa_v_pts, sm_vp_loc, L);

                    eng.af2PtsGlobal(&enc, sm_qp_loc, sm_rig, sm_qp, L, StructureModule.H, StructureModule.Pq, 144, 0, self.is_multimer);
                    eng.af2PtsGlobal(&enc, sm_kp_loc, sm_rig, sm_kp, L, StructureModule.H, StructureModule.Pq, 144, 0, self.is_multimer);
                    eng.af2PtsGlobal(&enc, sm_vp_loc, sm_rig, sm_vp, L, StructureModule.H, StructureModule.Pv, 288, 0, self.is_multimer);

                    eng.af2IpaAttn(&enc, sm_q_sc, sm_k_sc, sm_qp, sm_kp, sm_b2d, self.sm.ipa_pw, inp.seq_mask_buf, sm_attn, .{
                        .L = L,
                        .H = StructureModule.H,
                        .Cs = StructureModule.Cs,
                        .Pq = StructureModule.Pq,
                        .q_stride = 192,
                        .q_head_stride = 16,
                        .k_stride = 192,
                        .k_off = 0,
                        .k_head_stride = 16,
                        .q_scale = 1.0 / @sqrt(@as(f32, StructureModule.Cs)),
                    });
                    eng.af2IpaOut(&enc, sm_attn, sm_v_sc, sm_vp, sm_z, sm_rig, sm_fin, .{
                        .L = L,
                        .H = StructureModule.H,
                        .Cs = StructureModule.Cs,
                        .Pv = StructureModule.Pv,
                        .Cz = 128,
                        .v_stride = 192,
                        .v_off = 0,
                        .v_head_stride = 16,
                    });
                    eng.gemmNT(&enc, sm_fin, self.sm.ipa_out.w, self.sm.ipa_out.b, sm_s, L, 384, 2112, true);
                    self.sm.layer_norm_ipa.forward(eng, &enc, sm_s, sm_h1, L, 384);
                    // Transition: 3 linears with ReLU + residual into sm_h1 -> LN into sm_s
                    eng.linear(&enc, sm_h1, self.sm.trans_1, sm_h2, L);
                    eng.reluInplace(&enc, sm_h2, L * 384);
                    eng.linear(&enc, sm_h2, self.sm.trans_2, sm_s, L);
                    eng.reluInplace(&enc, sm_s, L * 384);
                    eng.gemmNT(&enc, sm_s, self.sm.trans_3.w, self.sm.trans_3.b, sm_h1, L, 384, 384, true);
                    self.sm.trans_norm.forward(eng, &enc, sm_h1, sm_s, L, 384);
                    // Backbone update
                    eng.linear(&enc, sm_s, self.sm.backbone_update, sm_upd, L);
                    eng.af2RigidUpdate(&enc, sm_rig, sm_upd, L);
                }

                // AngleResnet (preserve sm_s in sm_s; use sm_h1/sm_h2 for ReLU copies)
                eng.copyCols(&enc, sm_s, sm_h1, L, 384, 384, 0, 384, 0);
                eng.reluInplace(&enc, sm_h1, L * 384);
                eng.linear(&enc, sm_h1, self.sm.ar_in, ar_a, L);
                eng.copyCols(&enc, sm_s_init, sm_h2, L, 384, 384, 0, 384, 0);
                eng.reluInplace(&enc, sm_h2, L * 384);
                eng.gemmNT(&enc, sm_h2, self.sm.ar_init.w, self.sm.ar_init.b, ar_a, L, 128, 384, true);

                // ResBlock 1
                eng.copyCols(&enc, ar_a, ar_h, L, 128, 128, 0, 128, 0);
                eng.reluInplace(&enc, ar_h, L * 128);
                eng.linear(&enc, ar_h, self.sm.ar_b1_1, plddt_h1, L);
                eng.reluInplace(&enc, plddt_h1, L * 128);
                eng.gemmNT(&enc, plddt_h1, self.sm.ar_b1_2.w, self.sm.ar_b1_2.b, ar_a, L, 128, 128, true);

                // ResBlock 2
                eng.copyCols(&enc, ar_a, ar_h, L, 128, 128, 0, 128, 0);
                eng.reluInplace(&enc, ar_h, L * 128);
                eng.linear(&enc, ar_h, self.sm.ar_b2_1, plddt_h1, L);
                eng.reluInplace(&enc, plddt_h1, L * 128);
                eng.gemmNT(&enc, plddt_h1, self.sm.ar_b2_2.w, self.sm.ar_b2_2.b, ar_a, L, 128, 128, true);

                eng.reluInplace(&enc, ar_a, L * 128);
                eng.linear(&enc, ar_a, self.sm.ar_out, ar_out, L);

                // pLDDT head
                self.plddt_norm.forward(eng, &enc, sm_s, sm_h1, L, 384);
                eng.linear(&enc, sm_h1, self.plddt_l1, plddt_h1, L);
                eng.reluInplace(&enc, plddt_h1, L * 128);
                eng.linear(&enc, plddt_h1, self.plddt_l2, plddt_h2, L);
                eng.reluInplace(&enc, plddt_h2, L * 128);
                eng.linear(&enc, plddt_h2, self.plddt_l3, plddt_logits, L);

                // PAE / pTM head
                if (self.tm_linear) |tm| {
                    eng.linear(&enc, z_buf, tm, pae_logits, LL);
                }

                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }

            // Reconstruct all-atom pos37 on CPU
            buildSidechains(ar_out.slice(f32)[0 .. L * 14], sm_rig.slice(f32)[0 .. L * 12], inp.aatype, self.position_scale, pos37, L);

            // Compute pLDDT & pTM/ipTM
            mean_plddt = computePlddt(plddt_logits.slice(f32)[0 .. L * 50], plddt_host, L);
            if (self.has_tm) {
                const tm_res = computeTmScores(pae_logits.slice(f32)[0 .. LL * 64], inp.asym_id, L, inp.n_chains > 1);
                ptm = tm_res.ptm;
                iptm = tm_res.iptm;
            }

            // Copy recycled m[0] & z
            @memcpy(prev_m.slice(f32)[0 .. L * 256], m_buf.slice(f32)[0 .. L * 256]);
            @memcpy(prev_z.slice(f32)[0 .. LL * 128], z_buf.slice(f32)[0 .. LL * 128]);

            // ColabFold recycle early stop (Cα displacement RMSD < 0.5 Å when recycles >= 3 and no oracle)
            if (oracle_dir == null and !embed_only and recycles >= 3 and pass + 1 < passes) {
                var sum_d2: f64 = 0.0;
                if (has_prev_ca) {
                    for (0..L) |ri| {
                        const ca_b = (ri * 37 + 1) * 3;
                        const dx = pos37[ca_b + 0] - prev_ca[ri][0];
                        const dy = pos37[ca_b + 1] - prev_ca[ri][1];
                        const dz = pos37[ca_b + 2] - prev_ca[ri][2];
                        sum_d2 += @as(f64, dx * dx + dy * dy + dz * dz);
                    }
                    const rmsd = @sqrt(sum_d2 / @as(f64, @floatFromInt(@max(L, 1))));
                    if (rmsd < 0.5) break;
                }
                for (0..L) |ri| {
                    const ca_b = (ri * 37 + 1) * 3;
                    prev_ca[ri] = .{ pos37[ca_b + 0], pos37[ca_b + 1], pos37[ca_b + 2] };
                }
                has_prev_ca = true;
            }
        }

        if (oracle_dir) |od| {
            if (io) |io_v| {
                try checkOracle(self.allocator, io_v, od, "single", single_buf.slice(f32)[0 .. L * 384]);
                try checkOracle(self.allocator, io_v, od, "pair", z_buf.slice(f32)[0 .. LL * 128]);
                try checkOracle(self.allocator, io_v, od, "sm_act", sm_s.slice(f32)[0 .. L * 384]);
                try checkOracle(self.allocator, io_v, od, "pos37", pos37);
                try checkOracle(self.allocator, io_v, od, "plddt", plddt_host);
                if (self.has_tm) {
                    try checkOracle(self.allocator, io_v, od, "pae_logits", pae_logits.slice(f32)[0 .. LL * 64]);
                }
            }
        }

        // Compute Dunbrack Lab ipSAE / pDockQ / pDockQ2 / LIS on multimer final PAE & Cβ coordinates
        var ipsae_v: f32 = 0.0;
        var pdockq_v: f32 = 0.0;
        var pdockq2_v: f32 = 0.0;
        var lis_v: f32 = 0.0;
        if (!embed_only and self.has_tm and inp.n_chains > 1) {
            const lu: usize = L;
            const pae_mat = try self.allocator.alloc(f32, lu * lu);
            defer self.allocator.free(pae_mat);
            const pae_raw = pae_logits.slice(f32)[0 .. LL * 64];
            const step_p: f64 = 31.0 / 62.0;
            var bin_c: [64]f64 = undefined;
            for (0..64) |b| {
                bin_c[b] = if (b < 63) @as(f64, @floatFromInt(b)) * step_p + step_p / 2.0 else 62.0 * step_p + step_p / 2.0 + step_p;
            }
            for (0..lu) |i| {
                for (0..lu) |j| {
                    const row = pae_raw[(i * lu + j) * 64 .. (i * lu + j + 1) * 64];
                    var mx: f32 = -std.math.inf(f32);
                    for (row) |v| mx = @max(mx, v);
                    var s: f64 = 0.0;
                    var ep: f64 = 0.0;
                    for (row, 0..) |v, b| {
                        const p = @exp(@as(f64, v - mx));
                        s += p;
                        ep += p * bin_c[b];
                    }
                    pae_mat[i * lu + j] = @floatCast(ep / s);
                }
            }
            const cb_coords = try self.allocator.alloc([3]f32, lu);
            defer self.allocator.free(cb_coords);
            const cids = try self.allocator.alloc(u32, lu);
            defer self.allocator.free(cids);
            const is_poly = try self.allocator.alloc(bool, lu);
            defer self.allocator.free(is_poly);
            const is_nuc = try self.allocator.alloc(bool, lu);
            defer self.allocator.free(is_nuc);
            @memset(is_poly, true);
            @memset(is_nuc, false);
            for (0..lu) |i| {
                // atom37: CA=1, CB=3; GLY is aatype 7
                const a_slot: usize = if (inp.aatype[i] == 7) 1 else 3;
                const off = (i * 37 + a_slot) * 3;
                cb_coords[i] = .{ pos37[off + 0], pos37[off + 1], pos37[off + 2] };
                cids[i] = @intCast(@max(inp.asym_id[i], 0));
            }
            var ir = try ipsae_mod.compute(
                self.allocator,
                pae_mat,
                cb_coords,
                plddt_host,
                cids,
                is_poly,
                is_nuc,
                ipsae_mod.default_pae_cutoff,
                ipsae_mod.default_dist_cutoff,
            );
            defer ir.deinit();
            ipsae_v = ir.ipsae;
            pdockq_v = ir.pdockq;
            pdockq2_v = ir.pdockq2;
            lis_v = ir.lis;
        }

        const ranking_score: f32 = if (self.has_tm and inp.n_chains > 1)
            0.8 * iptm + 0.2 * ptm
        else if (self.has_tm)
            ptm
        else
            mean_plddt / 100.0;

        var single_emb_out: ?[]f32 = null;
        errdefer if (single_emb_out) |e| self.allocator.free(e);
        var pair_emb_out: ?[]f32 = null;
        errdefer if (pair_emb_out) |e| self.allocator.free(e);
        var msa_first_out: ?[]f32 = null;
        errdefer if (msa_first_out) |e| self.allocator.free(e);
        if (capture_embeddings or embed_only) {
            single_emb_out = try self.allocator.dupe(f32, single_buf.slice(f32)[0 .. @as(usize, L) * 384]);
            msa_first_out = try self.allocator.dupe(f32, m_buf.slice(f32)[0 .. @as(usize, L) * 256]);
            if (include_pair) {
                pair_emb_out = try self.allocator.dupe(f32, z_buf.slice(f32)[0 .. @as(usize, LL) * 128]);
            }
        }

        return .{
            .allocator = self.allocator,
            .L = L,
            .pos37 = pos37,
            .plddt = plddt_host,
            .mean_plddt = mean_plddt,
            .ptm = ptm,
            .iptm = iptm,
            .ipsae = ipsae_v,
            .pdockq = pdockq_v,
            .pdockq2 = pdockq2_v,
            .lis = lis_v,
            .ranking_score = ranking_score,
            .has_tm = self.has_tm,
            .single_emb = single_emb_out,
            .pair_emb = pair_emb_out,
            .msa_first_emb = msa_first_out,
        };
    }
};

// ============================================================================
// Encoder helpers
// ============================================================================

fn encodeMsaRowAttn(
    eng: *const gpu.Engine,
    enc: *const metal.Encoder,
    l: MsaRowAttn,
    m: metal.Buffer,
    z: metal.Buffer,
    mask: metal.Buffer,
    S: u32,
    L: u32,
    C: u32,
    m_norm: metal.Buffer,
    z_norm: metal.Buffer,
    z_bias: metal.Buffer,
    q: metal.Buffer,
    k: metal.Buffer,
    v: metal.Buffer,
    g: metal.Buffer,
    o: metal.Buffer,
) void {
    const SL = S * L;
    const LL = L * L;
    l.norm_in.forward(eng, enc, m, m_norm, SL, C);
    l.norm_z.forward(eng, enc, z, z_norm, LL, 128);
    eng.linear(enc, z_norm, l.linear_z, z_bias, LL);
    eng.linear(enc, m_norm, l.mha.q, q, SL);
    eng.linear(enc, m_norm, l.mha.k, k, SL);
    eng.linear(enc, m_norm, l.mha.v, v, SL);
    eng.linear(enc, m_norm, l.mha.gate, g, SL);
    eng.af2MsaRowAttn(enc, q, k, v, g, z_bias, mask, o, S, L, l.mha.num_heads, l.mha.head_dim);
    eng.gemmNT(enc, o, l.mha.out.w, l.mha.out.b, m, SL, C, l.mha.out.in_dim, true);
}

fn encodeMsaColAttn(
    eng: *const gpu.Engine,
    enc: *const metal.Encoder,
    l: MsaColAttn,
    m: metal.Buffer,
    mask: metal.Buffer,
    S: u32,
    L: u32,
    C: u32,
    m_norm: metal.Buffer,
    q: metal.Buffer,
    k: metal.Buffer,
    v: metal.Buffer,
    g: metal.Buffer,
    o: metal.Buffer,
) void {
    const SL = S * L;
    l.norm.forward(eng, enc, m, m_norm, SL, C);
    eng.linear(enc, m_norm, l.mha.q, q, SL);
    eng.linear(enc, m_norm, l.mha.k, k, SL);
    eng.linear(enc, m_norm, l.mha.v, v, SL);
    eng.linear(enc, m_norm, l.mha.gate, g, SL);
    eng.af2MsaColAttn(enc, q, k, v, g, mask, o, S, L, l.mha.num_heads, l.mha.head_dim);
    eng.gemmNT(enc, o, l.mha.out.w, l.mha.out.b, m, SL, C, l.mha.out.in_dim, true);
}

fn encodeMsaColGlobalAttn(
    eng: *const gpu.Engine,
    enc: *const metal.Encoder,
    l: MsaColGlobalAttn,
    m: metal.Buffer,
    mask: metal.Buffer,
    S: u32,
    L: u32,
    C: u32,
    m_norm: metal.Buffer,
    q_avg: metal.Buffer,
    q: metal.Buffer,
    k: metal.Buffer,
    v: metal.Buffer,
    g: metal.Buffer,
    o: metal.Buffer,
) void {
    const SL = S * L;
    l.norm.forward(eng, enc, m, m_norm, SL, C);
    eng.af2MaskedColMean(enc, m_norm, mask, q_avg, S, L, C);
    eng.linear(enc, q_avg, l.linear_q, q, L);
    eng.linear(enc, m_norm, l.linear_k, k, SL);
    eng.linear(enc, m_norm, l.linear_v, v, SL);
    eng.linear(enc, m_norm, l.linear_g, g, SL);
    eng.af2GlobalColSdpa(enc, q, k, v, g, mask, o, S, L, l.num_heads, l.head_dim);
    eng.gemmNT(enc, o, l.linear_o.w, l.linear_o.b, m, SL, C, l.linear_o.in_dim, true);
}

fn encodeOpm(
    eng: *const gpu.Engine,
    enc: *const metal.Encoder,
    l: Opm,
    m: metal.Buffer,
    mask: metal.Buffer,
    z: metal.Buffer,
    S: u32,
    L: u32,
    C: u32,
    m_norm: metal.Buffer,
    opm_a: metal.Buffer,
    opm_b: metal.Buffer,
    opm_raw: metal.Buffer,
    opm_norm: metal.Buffer,
    z_tmp: metal.Buffer,
) void {
    const SL = S * L;
    const LL = L * L;
    l.norm.forward(eng, enc, m, m_norm, SL, C);
    eng.linear(enc, m_norm, l.linear1, opm_a, SL);
    eng.linear(enc, m_norm, l.linear2, opm_b, SL);
    eng.af2OpmRaw(enc, opm_a, opm_b, mask, opm_raw, opm_norm, S, L, 32);
    eng.linear(enc, opm_raw, l.linear_out, z_tmp, LL);
    eng.af2DivAddPair(enc, z, z_tmp, opm_norm, L, 128);
}

fn encodePairStack(
    eng: *const gpu.Engine,
    enc: *const metal.Encoder,
    ps: PairStack,
    z: metal.Buffer,
    L: u32,
    z_norm: metal.Buffer,
    z_2c_a: metal.Buffer,
    z_2c_b: metal.Buffer,
    z_tmp1: metal.Buffer,
    z_tmp2: metal.Buffer,
    z_bias: metal.Buffer,
    tri_q: metal.Buffer,
    tri_k: metal.Buffer,
    tri_v: metal.Buffer,
    tri_g: metal.Buffer,
    tri_o: metal.Buffer,
    z_tr: metal.Buffer,
) void {
    const LL = L * L;
    for ([_]TriMul{ ps.tri_mul_out, ps.tri_mul_in }) |tm| {
        const C = tm.p_in.in_dim;
        tm.norm_in.forward(eng, enc, z, z_norm, LL, C);
        eng.linear(enc, z_norm, tm.p_in, z_2c_a, LL);
        eng.linear(enc, z_norm, tm.g_in, z_2c_b, LL);
        eng.sigmoidMul(enc, z_2c_b, z_2c_a, z_2c_a, LL * 2 * C);
        eng.triMulPacked(enc, z_2c_a, z_tmp1, L, C, tm.outgoing);
        tm.norm_out.forward(eng, enc, z_tmp1, z_tmp2, LL, C);
        eng.linear(enc, z_tmp2, tm.p_out, z_tmp1, LL);
        eng.linear(enc, z_norm, tm.g_out, z_tmp2, LL);
        eng.sigmoidMulAdd(enc, z, z_tmp2, z_tmp1, LL * C);
    }
    for ([_]TriAttn{ ps.tri_att_start, ps.tri_att_end }) |ta| {
        const C = ta.mha.q.in_dim;
        ta.norm.forward(eng, enc, z, z_norm, LL, C);
        eng.linear(enc, z_norm, ta.linear_b, z_bias, LL);
        eng.linear(enc, z_norm, ta.mha.q, tri_q, LL);
        eng.linear(enc, z_norm, ta.mha.k, tri_k, LL);
        eng.linear(enc, z_norm, ta.mha.v, tri_v, LL);
        eng.linear(enc, z_norm, ta.mha.gate, tri_g, LL);
        eng.triAttn(enc, tri_q, tri_k, tri_v, tri_g, z_bias, tri_o, L, ta.mha.num_heads, ta.mha.head_dim, ta.starting);
        eng.gemmNT(enc, tri_o, ta.mha.out.w, ta.mha.out.b, z, LL, C, ta.mha.out.in_dim, true);
    }
    ps.pair_transition.forwardAdd(eng, enc, z, LL, z_norm, z_tr);
}

// ============================================================================
// CPU geometry, confidence, output & oracle helpers
// ============================================================================

fn fillPrevDgram(pos37: []const f32, aatype: []const u8, out: []f32, L: u32) void {
    const lu: usize = L;
    var pb_x: [4096]f32 = @splat(0.0);
    var pb_y: [4096]f32 = @splat(0.0);
    var pb_z: [4096]f32 = @splat(0.0);
    for (0..lu) |i| {
        const ai: usize = if (aatype[i] == 7) 1 else 3; // GLY -> CA, else CB
        const base = (i * 37 + ai) * 3;
        if (i < 4096) {
            pb_x[i] = pos37[base + 0];
            pb_y[i] = pos37[base + 1];
            pb_z[i] = pos37[base + 2];
        }
    }
    var sq_lo: [15]f32 = undefined;
    var sq_hi: [15]f32 = undefined;
    for (0..15) |b| {
        const lo = 3.25 + (20.75 - 3.25) * @as(f32, @floatFromInt(b)) / 14.0;
        const hi = 3.25 + (20.75 - 3.25) * @as(f32, @floatFromInt(b + 1)) / 14.0;
        sq_lo[b] = lo * lo;
        sq_hi[b] = if (b + 1 < 15) hi * hi else 1e8;
    }
    for (0..lu) |i| {
        const ix = if (i < 4096) pb_x[i] else pos37[(i * 37 + @as(usize, if (aatype[i] == 7) 1 else 3)) * 3 + 0];
        const iy = if (i < 4096) pb_y[i] else pos37[(i * 37 + @as(usize, if (aatype[i] == 7) 1 else 3)) * 3 + 1];
        const iz = if (i < 4096) pb_z[i] else pos37[(i * 37 + @as(usize, if (aatype[i] == 7) 1 else 3)) * 3 + 2];
        for (0..lu) |j| {
            const jx = if (j < 4096) pb_x[j] else pos37[(j * 37 + @as(usize, if (aatype[j] == 7) 1 else 3)) * 3 + 0];
            const jy = if (j < 4096) pb_y[j] else pos37[(j * 37 + @as(usize, if (aatype[j] == 7) 1 else 3)) * 3 + 1];
            const jz = if (j < 4096) pb_z[j] else pos37[(j * 37 + @as(usize, if (aatype[j] == 7) 1 else 3)) * 3 + 2];
            const dx = ix - jx;
            const dy = iy - jy;
            const dz = iz - jz;
            const d2 = dx * dx + dy * dy + dz * dz;
            const base = (i * lu + j) * 15;
            for (0..15) |b| {
                out[base + b] = if (d2 > sq_lo[b] and d2 < sq_hi[b]) 1.0 else 0.0;
            }
        }
    }
}

fn rapply(r: [12]f32, p: [3]f32) [3]f32 {
    return .{
        r[0] * p[0] + r[1] * p[1] + r[2] * p[2] + r[9],
        r[3] * p[0] + r[4] * p[1] + r[5] * p[2] + r[10],
        r[6] * p[0] + r[7] * p[1] + r[8] * p[2] + r[11],
    };
}

fn rcompose(a: [12]f32, b: [12]f32) [12]f32 {
    var out: [12]f32 = undefined;
    for (0..3) |row| {
        for (0..3) |col| {
            out[row * 3 + col] = a[row * 3 + 0] * b[0 * 3 + col] +
                a[row * 3 + 1] * b[1 * 3 + col] +
                a[row * 3 + 2] * b[2 * 3 + col];
        }
    }
    const t = rapply(a, .{ b[9], b[10], b[11] });
    out[9] = t[0];
    out[10] = t[1];
    out[11] = t[2];
    return out;
}

fn buildSidechains(unnorm: []const f32, rig: []const f32, aatype: []const u8, position_scale: f32, pos37: []f32, L: u32) void {
    for (0..L) |i| {
        const aa: usize = @min(aatype[i], 20);
        var bb: [12]f32 = undefined;
        @memcpy(&bb, rig[i * 12 .. (i + 1) * 12]);
        bb[9] *= position_scale;
        bb[10] *= position_scale;
        bb[11] *= position_scale;

        var sin_a: [8]f32 = undefined;
        var cos_a: [8]f32 = undefined;
        sin_a[0] = 0.0;
        cos_a[0] = 1.0;
        for (0..7) |q| {
            const s = unnorm[(i * 7 + q) * 2 + 0];
            const c = unnorm[(i * 7 + q) * 2 + 1];
            const inv = 1.0 / @sqrt(@max(s * s + c * c, 1e-12));
            sin_a[q + 1] = s * inv;
            cos_a[q + 1] = c * inv;
        }

        var frames: [8][12]f32 = undefined;
        for (0..8) |g| {
            const m = af2c.rigid_group_default_frame[(aa * 8 + g) * 16 .. (aa * 8 + g + 1) * 16];
            const d: [12]f32 = .{ m[0], m[1], m[2], m[4], m[5], m[6], m[8], m[9], m[10], m[3], m[7], m[11] };
            const rx: [12]f32 = .{ 1, 0, 0, 0, cos_a[g], -sin_a[g], 0, sin_a[g], cos_a[g], 0, 0, 0 };
            var f = rcompose(d, rx);
            f[9] = d[9];
            f[10] = d[10];
            f[11] = d[11];
            frames[g] = f;
        }
        frames[5] = rcompose(frames[4], frames[5]);
        frames[6] = rcompose(frames[5], frames[6]);
        frames[7] = rcompose(frames[6], frames[7]);

        var pos14: [14][3]f32 = undefined;
        for (0..14) |q| {
            const g: usize = @intCast(af2c.atom14_to_rigid_group[aa * 14 + q]);
            const glob = rcompose(bb, frames[g]);
            const lp = af2c.atom14_rigid_group_positions[(aa * 14 + q) * 3 .. (aa * 14 + q + 1) * 3];
            const p = rapply(glob, .{ lp[0], lp[1], lp[2] });
            const mask = af2c.atom14_mask[aa * 14 + q];
            pos14[q] = .{ p[0] * mask, p[1] * mask, p[2] * mask };
        }
        for (0..37) |q| {
            const idx14: usize = @intCast(af2c.atom37_to_atom14[aa * 37 + q]);
            const mask = af2c.atom37_mask[aa * 37 + q];
            const dst = (i * 37 + q) * 3;
            pos37[dst + 0] = pos14[idx14][0] * mask;
            pos37[dst + 1] = pos14[idx14][1] * mask;
            pos37[dst + 2] = pos14[idx14][2] * mask;
        }
    }
}

fn computePlddt(logits: []const f32, out: []f32, L: u32) f32 {
    var total: f64 = 0.0;
    for (0..L) |i| {
        const row = logits[i * 50 .. (i + 1) * 50];
        var mx: f32 = -std.math.inf(f32);
        for (row) |v| mx = @max(mx, v);
        var s: f64 = 0.0;
        var e: f64 = 0.0;
        for (row, 0..) |v, b| {
            const p = @exp(@as(f64, v - mx));
            s += p;
            e += p * (@as(f64, @floatFromInt(b)) + 0.5) * 2.0;
        }
        const val: f32 = @floatCast(e / s);
        out[i] = val;
        total += val;
    }
    return @floatCast(total / @as(f64, @floatFromInt(L)));
}

const TmScores = struct { ptm: f32, iptm: f32 };

fn computeTmScores(pae_logits: []const f32, asym_id: []const i32, L: u32, multi_chain: bool) TmScores {
    const lu: usize = L;
    const d0: f64 = 1.24 * std.math.cbrt(@as(f64, @floatFromInt(@max(L, 19))) - 15.0) - 1.8;
    const step: f64 = 31.0 / 62.0;
    var weights: [64]f64 = undefined;
    for (0..64) |b| {
        const c = if (b < 63) @as(f64, @floatFromInt(b)) * step + step / 2.0 else 62.0 * step + step / 2.0 + step;
        weights[b] = 1.0 / (1.0 + (c / d0) * (c / d0));
    }

    var best_ptm: f64 = 0.0;
    var best_iptm: f64 = 0.0;
    for (0..lu) |i| {
        var sum_all: f64 = 0.0;
        var sum_if: f64 = 0.0;
        var n_if: f64 = 0.0;
        for (0..lu) |j| {
            const row = pae_logits[(i * lu + j) * 64 .. (i * lu + j + 1) * 64];
            var mx: f32 = -std.math.inf(f32);
            for (row) |v| mx = @max(mx, v);
            var s: f64 = 0.0;
            var t: f64 = 0.0;
            for (row, 0..) |v, b| {
                const p = @exp(@as(f64, v - mx));
                s += p;
                t += p * weights[b];
            }
            const tm_ij = t / s;
            sum_all += tm_ij;
            if (multi_chain and asym_id[i] != asym_id[j]) {
                sum_if += tm_ij;
                n_if += 1.0;
            }
        }
        best_ptm = @max(best_ptm, sum_all / @as(f64, @floatFromInt(lu)));
        if (n_if > 0.0) {
            best_iptm = @max(best_iptm, sum_if / (n_if + 1e-8));
        }
    }
    return .{ .ptm = @floatCast(best_ptm), .iptm = @floatCast(best_iptm) };
}

fn checkOracle(allocator: Allocator, io: std.Io, dir: []const u8, name: []const u8, got: []const f32) !void {
    var pbuf: [512]u8 = undefined;
    const path = try std.fmt.bufPrint(&pbuf, "{s}/{s}.bin", .{ dir, name });
    const raw = std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited) catch |err| {
        std.debug.print("  [af2-oracle] {s}: SKIP ({any})\n", .{ name, err });
        return;
    };
    defer allocator.free(raw);
    const n_ref = raw.len / 4;
    if (n_ref != got.len) {
        std.debug.print("  [af2-oracle] {s}: SHAPE MISMATCH got={d} ref={d}\n", .{ name, got.len, n_ref });
        return;
    }
    const ref: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, raw));
    var diff_sq: f64 = 0.0;
    var ref_sq: f64 = 0.0;
    var max_abs: f64 = 0.0;
    for (got, ref) |g, r| {
        const d = @as(f64, g) - @as(f64, r);
        diff_sq += d * d;
        ref_sq += @as(f64, r) * @as(f64, r);
        max_abs = @max(max_abs, @abs(d));
    }
    const rel_l2 = @sqrt(diff_sq) / @max(@sqrt(ref_sq), 1e-12);
    const rmse = @sqrt(diff_sq / @as(f64, @floatFromInt(got.len)));
    std.debug.print("  [af2-oracle] {s: <14} rel_L2={e:.3}  rmse={d:.6}  max_abs={e:.3}\n", .{ name, rel_l2, rmse, max_abs });
}

/// Write AlphaFold 2 predicted structure as mmCIF into any `std.Io.Writer`.
pub fn writeCif(w: *std.Io.Writer, inp: *const Af2Input, res: *const Af2Result) !void {
    const chain_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    try w.writeAll(
        \\data_zfold_af2
        \\#
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_alt_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_entity_id
        \\_atom_site.label_seq_id
        \\_atom_site.pdbx_PDB_ins_code
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.occupancy
        \\_atom_site.B_iso_or_equiv
        \\_atom_site.auth_seq_id
        \\_atom_site.auth_asym_id
        \\_atom_site.pdbx_PDB_model_num
        \\
    );
    var serial: usize = 1;
    for (0..inp.L) |i| {
        const aa: usize = @min(inp.aatype[i], 20);
        const r3 = af2c.restype_names_3[aa];
        const ch = chain_chars[@as(usize, @intCast(inp.asym_id[i] - 1)) % chain_chars.len];
        const res_num = inp.residue_index[i] + 1;
        const bfac = res.plddt[i];
        for (0..37) |a| {
            if (af2c.atom37_mask[aa * 37 + a] == 0.0) continue;
            const aname = af2c.atom37_names[a];
            const p = res.pos37[(i * 37 + a) * 3 .. (i * 37 + a + 1) * 3];
            const elem = aname[0];
            try w.print(
                "ATOM {d} {c} {s} . {s} {c} {d} {d} ? {d:.3} {d:.3} {d:.3} 1.00 {d:.2} {d} {c} 1\n",
                .{ serial, elem, aname, r3, ch, inp.entity_id[i], res_num, p[0], p[1], p[2], bfac, res_num, ch },
            );
            serial += 1;
        }
    }
}

/// Write AlphaFold 2 predicted structure to `.cif` (default) or `.pdb`.
pub fn writeStructure(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    inp: *const Af2Input,
    res: *const Af2Result,
) !void {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(allocator);
    const is_pdb = std.mem.endsWith(u8, path, ".pdb");
    const chain_chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

    if (is_pdb) {
        var serial: usize = 1;
        for (0..inp.L) |i| {
            const aa: usize = @min(inp.aatype[i], 20);
            const r3 = af2c.restype_names_3[aa];
            const ch = chain_chars[@as(usize, @intCast(inp.asym_id[i] - 1)) % chain_chars.len];
            const res_num = inp.residue_index[i] + 1;
            const bfac = res.plddt[i];
            for (0..37) |a| {
                if (af2c.atom37_mask[aa * 37 + a] == 0.0) continue;
                const aname = af2c.atom37_names[a];
                const p = res.pos37[(i * 37 + a) * 3 .. (i * 37 + a + 1) * 3];
                var padded: [4]u8 = .{ ' ', ' ', ' ', ' ' };
                if (aname.len >= 4) {
                    @memcpy(padded[0..4], aname[0..4]);
                } else {
                    @memcpy(padded[1 .. 1 + aname.len], aname);
                }
                const elem = aname[0];
                try out.print(
                    allocator,
                    "ATOM  {d: >5} {s} {s} {c}{d: >4}    {d: >8.3}{d: >8.3}{d: >8.3}  1.00{d: >6.2}           {c}\n",
                    .{ serial % 100000, padded, r3, ch, @mod(res_num, 10000), p[0], p[1], p[2], bfac, elem },
                );
                serial += 1;
            }
        }
        try out.appendSlice(allocator, "END\n");
    } else {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        defer aw.deinit();
        try writeCif(&aw.writer, inp, res);
        try out.appendSlice(allocator, aw.written());
    }

    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);
    try file.writeStreamingAll(io, out.items);
}

test "AF2 sidechain reconstruction and confidence helpers" {
    // Identity backbone + zero angles for ALA + GLY produces valid peptide-scale bond lengths
    const aatype = [_]u8{ 0, 7 }; // ALA, GLY
    const unnorm: [28]f32 = .{ 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1 };
    var rig: [24]f32 = @splat(0.0);
    rig[0] = 1;
    rig[4] = 1;
    rig[8] = 1;
    rig[12] = 1;
    rig[16] = 1;
    rig[20] = 1;
    rig[21] = 0.38; // 3.8 A in scale=10
    var pos37: [2 * 37 * 3]f32 = @splat(0.0);
    buildSidechains(&unnorm, &rig, &aatype, 10.0, &pos37, 2);

    // ALA N-CA bond length should be ~1.458 A, CA-C ~1.525 A
    const n_p = pos37[0..3];
    const ca_p = pos37[3..6];
    const c_p = pos37[6..9];
    const d_nca = @sqrt((n_p[0] - ca_p[0]) * (n_p[0] - ca_p[0]) + (n_p[1] - ca_p[1]) * (n_p[1] - ca_p[1]) + (n_p[2] - ca_p[2]) * (n_p[2] - ca_p[2]));
    const d_cac = @sqrt((c_p[0] - ca_p[0]) * (c_p[0] - ca_p[0]) + (c_p[1] - ca_p[1]) * (c_p[1] - ca_p[1]) + (c_p[2] - ca_p[2]) * (c_p[2] - ca_p[2]));
    try std.testing.expectApproxEqAbs(@as(f32, 1.458), d_nca, 0.02);
    try std.testing.expectApproxEqAbs(@as(f32, 1.525), d_cac, 0.02);

    // Uniform pLDDT logits -> mean pLDDT == 50.0
    const logits: [100]f32 = @splat(0.0);
    var plddt: [2]f32 = undefined;
    const mean = computePlddt(&logits, &plddt, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 50.0), mean, 1e-4);
}
