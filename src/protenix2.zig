//! ByteDance Protenix-2 (`protenix_base_default_v2.0.0`) all-atom folding engine
//! in pure Zig + Apple Metal.
//!
//! Architecture (scaled AlphaFold 3):
//! - InputFeatureEmbedder: AtomAttentionEncoder (has_coords=false, c_atom=128,
//!   c_atompair=16, 3-block AtomTransformer W_q=32/W_k=128, H=4, D=32) -> s_inputs [T, 449]
//! - Trunk (N_cycle passes, default 4; official 10 via --recycles 9):
//!   - MSAModule (4 blocks, c_m=128, c_z=256: OuterProductMean(32) + 3x MSAStack + 4x PairformerBlock)
//!   - PairformerStack (48 blocks, c_s=384, c_z=256, H_tri=8/D_tri=32, H_apb=16/D_apb=24)
//! - DiffusionModule (sigma_data=16.0, Karras EDM 200 steps default, gamma0=0.8,
//!   gamma_min=1.0, noise_scale=1.003, step_scale=1.5):
//!   - DiffusionConditioning (pair_z [T, T, 256], single_s [T, 384] + Fourier(256))
//!   - AtomAttentionEncoder (has_coords=true, c_token=768)
//!   - 24-block DiffusionTransformer (c_a=768, c_s=384, c_z=256, H=16, D=48)
//!   - AtomAttentionDecoder (3-block AtomTransformer -> [N, 3])
//! - ConfidenceHead (4-block PairformerStack -> per-atom pLDDT, PAE, pTM, ipTM)

const std = @import("std");
const Allocator = std.mem.Allocator;
const metal = @import("metal.zig");
const st = @import("safetensors.zig");
const gpu = @import("gpu.zig");
const aa = @import("aa_templates.zig");
const nuc = @import("nucleic_templates.zig");
const ligand = @import("ligand.zig");
const boltz2 = @import("boltz2.zig");
const inpaint_mod = @import("inpaint.zig");
const ipsae_mod = @import("ipsae.zig");
const msa_mod = @import("msa.zig");
const cif_writer = @import("cif_writer.zig");

pub const c_s: u32 = 384;
pub const c_z: u32 = 256;
pub const c_m: u32 = 128;
pub const c_s_inputs: u32 = 449;
pub const c_token: u32 = 768;
pub const c_atom: u32 = 128;
pub const c_atompair: u32 = 16;
pub const c_noise: u32 = 256;
pub const n_msa_blocks: usize = 4;
pub const n_trunk_blocks: usize = 48;
pub const n_diff_blocks: usize = 24;
pub const n_atom_blocks: usize = 3;
pub const n_conf_blocks: usize = 4;
pub const h_tri: u32 = 8;
pub const d_tri: u32 = 32;
pub const h_apb_trunk: u32 = 16;
pub const d_apb_trunk: u32 = 24;
pub const h_apb_diff: u32 = 16;
pub const d_apb_diff: u32 = 48;
pub const h_atom: u32 = 4;
pub const d_atom: u32 = 32;
pub const w_q: u32 = 32;
pub const w_k: u32 = 128;
pub const relp_dim: u32 = 139;
pub const msa_feat_dim: u32 = 34;
pub const plddt_bins: u32 = 50;
pub const pae_bins: u32 = 64;
pub const dist_bins: u32 = 39;
pub const max_tokatoms: u32 = 24;
pub const sigma_data: f32 = 16.0;
pub const default_steps: u32 = 200;
pub const default_step_scale: f32 = 1.5;

const eps: f32 = 1e-5;

fn readF32Alloc(alloc: Allocator, store: *const st.Store, name: []const u8) ![]f32 {
    const info = store.get(name) orelse return error.MissingTensor;
    const out = try alloc.alloc(f32, info.numel());
    errdefer alloc.free(out);
    try store.copyAsF32(name, out);
    return out;
}

// ---- Weight structs ----

const LayerNormW = struct {
    w: metal.Buffer,
    b: ?metal.Buffer,
    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, has_bias: bool) !LayerNormW {
        var buf: [256]u8 = undefined;
        const wk = try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix});
        const w = try eng.loadF32(store, wk);
        errdefer w.deinit();
        var b: ?metal.Buffer = null;
        if (has_bias) {
            const bk = try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix});
            b = try eng.loadF32(store, bk);
        }
        return .{ .w = w, .b = b };
    }
    fn deinit(self: *LayerNormW) void {
        self.w.deinit();
        if (self.b) |bb| bb.deinit();
    }
};

const AdaLnW = struct {
    ln_s: LayerNormW, // no bias
    lin_s: gpu.Linear, // with bias (gate)
    lin_nb: gpu.Linear, // no bias (shift)

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !AdaLnW {
        var b: [256]u8 = undefined;
        var ln_s = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layernorm_s", .{prefix}), false);
        errdefer ln_s.deinit();
        var lin_s = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_s", .{prefix}), true, bf16);
        errdefer lin_s.deinit();
        var lin_nb = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_nobias_s", .{prefix}), false, bf16);
        errdefer lin_nb.deinit();
        return .{ .ln_s = ln_s, .lin_s = lin_s, .lin_nb = lin_nb };
    }
    fn deinit(self: *AdaLnW) void {
        self.ln_s.deinit();
        self.lin_s.deinit();
        self.lin_nb.deinit();
    }
};

const TransitionW = struct {
    ln: LayerNormW,
    lin_a: gpu.Linear,
    lin_b: gpu.Linear,
    lin_out: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TransitionW {
        var b: [256]u8 = undefined;
        var ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layernorm1", .{prefix}), true);
        errdefer ln.deinit();
        var la = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_a", .{prefix}), false, bf16);
        errdefer la.deinit();
        var lb = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_b", .{prefix}), false, bf16);
        errdefer lb.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias", .{prefix}), false, bf16);
        errdefer lo.deinit();
        return .{ .ln = ln, .lin_a = la, .lin_b = lb, .lin_out = lo };
    }
    fn deinit(self: *TransitionW) void {
        self.ln.deinit();
        self.lin_a.deinit();
        self.lin_b.deinit();
        self.lin_out.deinit();
    }
};

const CondTransitionW = struct {
    adaln: AdaLnW,
    lin_a1: gpu.Linear,
    lin_a2: gpu.Linear,
    lin_b: gpu.Linear,
    lin_s: gpu.Linear, // with bias

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !CondTransitionW {
        var b: [256]u8 = undefined;
        var ad = try AdaLnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.adaln", .{prefix}), bf16);
        errdefer ad.deinit();
        var a1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_nobias_a1", .{prefix}), false, bf16);
        errdefer a1.deinit();
        var a2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_nobias_a2", .{prefix}), false, bf16);
        errdefer a2.deinit();
        var lb = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_nobias_b", .{prefix}), false, bf16);
        errdefer lb.deinit();
        var ls = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_s", .{prefix}), true, bf16);
        errdefer ls.deinit();
        return .{ .adaln = ad, .lin_a1 = a1, .lin_a2 = a2, .lin_b = lb, .lin_s = ls };
    }
    fn deinit(self: *CondTransitionW) void {
        self.adaln.deinit();
        self.lin_a1.deinit();
        self.lin_a2.deinit();
        self.lin_b.deinit();
        self.lin_s.deinit();
    }
};

const TriMulW = struct {
    ln_in: LayerNormW,
    ln_out: LayerNormW,
    ab_p: gpu.Linear, // packed [2*C, C] from linear_a_p & linear_b_p
    ab_g: gpu.Linear, // packed [2*C, C] from linear_a_g & linear_b_g
    lin_z: gpu.Linear,
    lin_g: gpu.Linear,

    fn loadPacked(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, k1: []const u8, k2: []const u8, bf16: bool) !gpu.Linear {
        const w1 = try readF32Alloc(alloc, store, k1);
        defer alloc.free(w1);
        const w2 = try readF32Alloc(alloc, store, k2);
        defer alloc.free(w2);
        const s1 = store.get(k1).?;
        const out_half: u32 = @intCast(s1.shape[0]);
        const in_d: u32 = @intCast(s1.shape[1]);
        const comb = try alloc.alloc(f32, w1.len + w2.len);
        defer alloc.free(comb);
        @memcpy(comb[0..w1.len], w1);
        @memcpy(comb[w1.len..], w2);
        return eng.createLinearFromF32(comb, out_half * 2, in_d, null, bf16);
    }

    fn load(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TriMulW {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        var ln_in = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b1, "{s}.layer_norm_in", .{prefix}), true);
        errdefer ln_in.deinit();
        var ln_out = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b1, "{s}.layer_norm_out", .{prefix}), true);
        errdefer ln_out.deinit();
        var ab_p = try loadPacked(
            alloc,
            eng,
            store,
            try std.fmt.bufPrint(&b1, "{s}.linear_a_p.weight", .{prefix}),
            try std.fmt.bufPrint(&b2, "{s}.linear_b_p.weight", .{prefix}),
            bf16,
        );
        errdefer ab_p.deinit();
        var ab_g = try loadPacked(
            alloc,
            eng,
            store,
            try std.fmt.bufPrint(&b1, "{s}.linear_a_g.weight", .{prefix}),
            try std.fmt.bufPrint(&b2, "{s}.linear_b_g.weight", .{prefix}),
            bf16,
        );
        errdefer ab_g.deinit();
        var lz = try eng.loadLinear(store, try std.fmt.bufPrint(&b1, "{s}.linear_z", .{prefix}), false, bf16);
        errdefer lz.deinit();
        var lg = try eng.loadLinear(store, try std.fmt.bufPrint(&b1, "{s}.linear_g", .{prefix}), false, bf16);
        errdefer lg.deinit();
        return .{ .ln_in = ln_in, .ln_out = ln_out, .ab_p = ab_p, .ab_g = ab_g, .lin_z = lz, .lin_g = lg };
    }
    fn deinit(self: *TriMulW) void {
        self.ln_in.deinit();
        self.ln_out.deinit();
        self.ab_p.deinit();
        self.ab_g.deinit();
        self.lin_z.deinit();
        self.lin_g.deinit();
    }
};

const TriAttnW = struct {
    ln: LayerNormW,
    lin_b: gpu.Linear,
    lin_q: gpu.Linear,
    lin_k: gpu.Linear,
    lin_v: gpu.Linear,
    lin_g: gpu.Linear,
    lin_o: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TriAttnW {
        var b: [256]u8 = undefined;
        var ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm", .{prefix}), true);
        errdefer ln.deinit();
        var lb = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear", .{prefix}), false, bf16);
        errdefer lb.deinit();
        var lq = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.mha.linear_q", .{prefix}), false, bf16);
        errdefer lq.deinit();
        var lk = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.mha.linear_k", .{prefix}), false, bf16);
        errdefer lk.deinit();
        var lv = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.mha.linear_v", .{prefix}), false, bf16);
        errdefer lv.deinit();
        var lg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.mha.linear_g", .{prefix}), false, bf16);
        errdefer lg.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.mha.linear_o", .{prefix}), false, bf16);
        errdefer lo.deinit();
        return .{ .ln = ln, .lin_b = lb, .lin_q = lq, .lin_k = lk, .lin_v = lv, .lin_g = lg, .lin_o = lo };
    }
    fn deinit(self: *TriAttnW) void {
        self.ln.deinit();
        self.lin_b.deinit();
        self.lin_q.deinit();
        self.lin_k.deinit();
        self.lin_v.deinit();
        self.lin_g.deinit();
        self.lin_o.deinit();
    }
};

const ApbNoSW = struct {
    ln_a: LayerNormW,
    ln_z: LayerNormW,
    lin_z: gpu.Linear,
    lin_q: gpu.Linear, // with bias
    lin_k: gpu.Linear,
    lin_v: gpu.Linear,
    lin_g: gpu.Linear,
    lin_o: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !ApbNoSW {
        var b: [256]u8 = undefined;
        var lna = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layernorm_a", .{prefix}), true);
        errdefer lna.deinit();
        var lnz = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layernorm_z", .{prefix}), true);
        errdefer lnz.deinit();
        var lz = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_nobias_z", .{prefix}), false, bf16);
        errdefer lz.deinit();
        var lq = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.attention.linear_q", .{prefix}), true, bf16);
        errdefer lq.deinit();
        var lk = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.attention.linear_k", .{prefix}), false, bf16);
        errdefer lk.deinit();
        var lv = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.attention.linear_v", .{prefix}), false, bf16);
        errdefer lv.deinit();
        var lg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.attention.linear_g", .{prefix}), false, bf16);
        errdefer lg.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.attention.linear_o", .{prefix}), false, bf16);
        errdefer lo.deinit();
        return .{ .ln_a = lna, .ln_z = lnz, .lin_z = lz, .lin_q = lq, .lin_k = lk, .lin_v = lv, .lin_g = lg, .lin_o = lo };
    }
    fn deinit(self: *ApbNoSW) void {
        self.ln_a.deinit();
        self.ln_z.deinit();
        self.lin_z.deinit();
        self.lin_q.deinit();
        self.lin_k.deinit();
        self.lin_v.deinit();
        self.lin_g.deinit();
        self.lin_o.deinit();
    }
};

const ApbCondW = struct {
    adaln_a: AdaLnW,
    adaln_kv: ?AdaLnW, // present in AtomTransformer (cross_attention_mode=true)
    ln_z: LayerNormW, // no bias
    lin_z: gpu.Linear,
    lin_q: gpu.Linear, // with bias
    lin_k: gpu.Linear,
    lin_v: gpu.Linear,
    lin_g: gpu.Linear,
    lin_o: gpu.Linear,
    lin_a_last: gpu.Linear, // with bias

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, cross_mode: bool, bf16: bool) !ApbCondW {
        var b: [256]u8 = undefined;
        var aa_w = try AdaLnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layernorm_a", .{prefix}), bf16);
        errdefer aa_w.deinit();
        var akv: ?AdaLnW = null;
        if (cross_mode) {
            akv = try AdaLnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layernorm_kv", .{prefix}), bf16);
        }
        errdefer if (akv) |*x| x.deinit();
        var lnz = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layernorm_z", .{prefix}), false);
        errdefer lnz.deinit();
        var lz = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_nobias_z", .{prefix}), false, bf16);
        errdefer lz.deinit();
        var lq = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.attention.linear_q", .{prefix}), true, bf16);
        errdefer lq.deinit();
        var lk = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.attention.linear_k", .{prefix}), false, bf16);
        errdefer lk.deinit();
        var lv = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.attention.linear_v", .{prefix}), false, bf16);
        errdefer lv.deinit();
        var lg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.attention.linear_g", .{prefix}), false, bf16);
        errdefer lg.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.attention.linear_o", .{prefix}), false, bf16);
        errdefer lo.deinit();
        var ll = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_a_last", .{prefix}), true, bf16);
        errdefer ll.deinit();
        return .{
            .adaln_a = aa_w,
            .adaln_kv = akv,
            .ln_z = lnz,
            .lin_z = lz,
            .lin_q = lq,
            .lin_k = lk,
            .lin_v = lv,
            .lin_g = lg,
            .lin_o = lo,
            .lin_a_last = ll,
        };
    }
    fn deinit(self: *ApbCondW) void {
        self.adaln_a.deinit();
        if (self.adaln_kv) |*x| x.deinit();
        self.ln_z.deinit();
        self.lin_z.deinit();
        self.lin_q.deinit();
        self.lin_k.deinit();
        self.lin_v.deinit();
        self.lin_g.deinit();
        self.lin_o.deinit();
        self.lin_a_last.deinit();
    }
};

const DiffBlockW = struct {
    apb: ApbCondW,
    trans: CondTransitionW,
    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, cross_mode: bool, bf16: bool) !DiffBlockW {
        var b: [256]u8 = undefined;
        var apb = try ApbCondW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.attention_pair_bias", .{prefix}), cross_mode, bf16);
        errdefer apb.deinit();
        var tr = try CondTransitionW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.conditioned_transition_block", .{prefix}), bf16);
        errdefer tr.deinit();
        return .{ .apb = apb, .trans = tr };
    }
    fn deinit(self: *DiffBlockW) void {
        self.apb.deinit();
        self.trans.deinit();
    }
};

const AtomEncW = struct {
    lin_ref_pos: gpu.Linear,
    lin_ref_charge: gpu.Linear,
    lin_f: gpu.Linear,
    w_d: metal.Buffer, // [16, 3]
    w_invd: metal.Buffer, // [16]
    w_v: metal.Buffer, // [16]
    ln_s: ?LayerNormW,
    lin_s: ?gpu.Linear,
    ln_z: ?LayerNormW,
    lin_z: ?gpu.Linear,
    lin_r: ?gpu.Linear,
    lin_cl: gpu.Linear,
    lin_cm: gpu.Linear,
    mlp1: gpu.Linear,
    mlp3: gpu.Linear,
    mlp5: gpu.Linear,
    blocks: [n_atom_blocks]DiffBlockW,
    lin_q: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, has_coords: bool, bf16: bool) !AtomEncW {
        var b: [256]u8 = undefined;
        var rp = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_ref_pos", .{prefix}), false, false);
        errdefer rp.deinit();
        var rc = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_ref_charge", .{prefix}), false, bf16);
        errdefer rc.deinit();
        var lf = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_f", .{prefix}), false, bf16);
        errdefer lf.deinit();
        const wd = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_d.weight", .{prefix}));
        errdefer wd.deinit();
        const winvd = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_invd.weight", .{prefix}));
        errdefer winvd.deinit();
        const wv = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_v.weight", .{prefix}));
        errdefer wv.deinit();

        var ln_s: ?LayerNormW = null;
        var lin_s: ?gpu.Linear = null;
        var ln_z: ?LayerNormW = null;
        var lin_z: ?gpu.Linear = null;
        var lin_r: ?gpu.Linear = null;
        if (has_coords) {
            ln_s = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layernorm_s", .{prefix}), false);
            lin_s = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_s", .{prefix}), false, false);
            ln_z = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layernorm_z", .{prefix}), false);
            lin_z = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_z", .{prefix}), false, false);
            lin_r = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_r", .{prefix}), false, false);
        }
        errdefer {
            if (ln_s) |*x| x.deinit();
            if (lin_s) |x| x.deinit();
            if (ln_z) |*x| x.deinit();
            if (lin_z) |x| x.deinit();
            if (lin_r) |x| x.deinit();
        }

        var lcl = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_cl", .{prefix}), false, bf16);
        errdefer lcl.deinit();
        var lcm = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_cm", .{prefix}), false, bf16);
        errdefer lcm.deinit();
        var m1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.small_mlp.1", .{prefix}), false, bf16);
        errdefer m1.deinit();
        var m3 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.small_mlp.3", .{prefix}), false, bf16);
        errdefer m3.deinit();
        var m5 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.small_mlp.5", .{prefix}), false, bf16);
        errdefer m5.deinit();
        var blocks: [n_atom_blocks]DiffBlockW = undefined;
        var loaded: usize = 0;
        errdefer for (0..loaded) |i| blocks[i].deinit();
        for (0..n_atom_blocks) |i| {
            blocks[i] = try DiffBlockW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.atom_transformer.diffusion_transformer.blocks.{d}", .{ prefix, i }), true, bf16);
            loaded += 1;
        }
        var lq = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_q", .{prefix}), false, bf16);
        errdefer lq.deinit();
        return .{
            .lin_ref_pos = rp,
            .lin_ref_charge = rc,
            .lin_f = lf,
            .w_d = wd,
            .w_invd = winvd,
            .w_v = wv,
            .ln_s = ln_s,
            .lin_s = lin_s,
            .ln_z = ln_z,
            .lin_z = lin_z,
            .lin_r = lin_r,
            .lin_cl = lcl,
            .lin_cm = lcm,
            .mlp1 = m1,
            .mlp3 = m3,
            .mlp5 = m5,
            .blocks = blocks,
            .lin_q = lq,
        };
    }
    fn deinit(self: *AtomEncW) void {
        self.lin_ref_pos.deinit();
        self.lin_ref_charge.deinit();
        self.lin_f.deinit();
        self.w_d.deinit();
        self.w_invd.deinit();
        self.w_v.deinit();
        if (self.ln_s) |*x| x.deinit();
        if (self.lin_s) |x| x.deinit();
        if (self.ln_z) |*x| x.deinit();
        if (self.lin_z) |x| x.deinit();
        if (self.lin_r) |x| x.deinit();
        self.lin_cl.deinit();
        self.lin_cm.deinit();
        self.mlp1.deinit();
        self.mlp3.deinit();
        self.mlp5.deinit();
        for (&self.blocks) |*bl| bl.deinit();
        self.lin_q.deinit();
    }
};

const AtomDecW = struct {
    lin_a: gpu.Linear,
    blocks: [n_atom_blocks]DiffBlockW,
    ln_q: LayerNormW, // no bias
    lin_out: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !AtomDecW {
        var b: [256]u8 = undefined;
        var la = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_a", .{prefix}), false, bf16);
        errdefer la.deinit();
        var blocks: [n_atom_blocks]DiffBlockW = undefined;
        var loaded: usize = 0;
        errdefer for (0..loaded) |i| blocks[i].deinit();
        for (0..n_atom_blocks) |i| {
            blocks[i] = try DiffBlockW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.atom_transformer.diffusion_transformer.blocks.{d}", .{ prefix, i }), true, bf16);
            loaded += 1;
        }
        var lnq = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layernorm_q", .{prefix}), false);
        errdefer lnq.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_out", .{prefix}), false, false);
        errdefer lo.deinit();
        return .{ .lin_a = la, .blocks = blocks, .ln_q = lnq, .lin_out = lo };
    }
    fn deinit(self: *AtomDecW) void {
        self.lin_a.deinit();
        for (&self.blocks) |*bl| bl.deinit();
        self.ln_q.deinit();
        self.lin_out.deinit();
    }
};

const PairformerBlockW = struct {
    tri_out: TriMulW,
    tri_in: TriMulW,
    tri_att_s: TriAttnW,
    tri_att_e: TriAttnW,
    pair_trans: TransitionW,
    apb: ?ApbNoSW,
    single_trans: ?TransitionW,

    fn load(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, has_single: bool, bf16: bool) !PairformerBlockW {
        var b: [256]u8 = undefined;
        var to = try TriMulW.load(alloc, eng, store, try std.fmt.bufPrint(&b, "{s}.tri_mul_out", .{prefix}), bf16);
        errdefer to.deinit();
        var ti = try TriMulW.load(alloc, eng, store, try std.fmt.bufPrint(&b, "{s}.tri_mul_in", .{prefix}), bf16);
        errdefer ti.deinit();
        var tas = try TriAttnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_att_start", .{prefix}), bf16);
        errdefer tas.deinit();
        var tae = try TriAttnW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_att_end", .{prefix}), bf16);
        errdefer tae.deinit();
        var pt = try TransitionW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pair_transition", .{prefix}), bf16);
        errdefer pt.deinit();
        var apb: ?ApbNoSW = null;
        var st_w: ?TransitionW = null;
        if (has_single) {
            apb = try ApbNoSW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.attention_pair_bias", .{prefix}), bf16);
            errdefer if (apb) |*x| x.deinit();
            st_w = try TransitionW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.single_transition", .{prefix}), bf16);
        }
        return .{ .tri_out = to, .tri_in = ti, .tri_att_s = tas, .tri_att_e = tae, .pair_trans = pt, .apb = apb, .single_trans = st_w };
    }
    fn deinit(self: *PairformerBlockW) void {
        self.tri_out.deinit();
        self.tri_in.deinit();
        self.tri_att_s.deinit();
        self.tri_att_e.deinit();
        self.pair_trans.deinit();
        if (self.apb) |*x| x.deinit();
        if (self.single_trans) |*x| x.deinit();
    }
};

const OpmW = struct {
    ln: LayerNormW,
    lin1: gpu.Linear,
    lin2: gpu.Linear,
    lin_out: gpu.Linear, // with bias
    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !OpmW {
        var b: [256]u8 = undefined;
        var ln = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm", .{prefix}), true);
        errdefer ln.deinit();
        var l1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_1", .{prefix}), false, bf16);
        errdefer l1.deinit();
        var l2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_2", .{prefix}), false, bf16);
        errdefer l2.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear_out", .{prefix}), true, bf16);
        errdefer lo.deinit();
        return .{ .ln = ln, .lin1 = l1, .lin2 = l2, .lin_out = lo };
    }
    fn deinit(self: *OpmW) void {
        self.ln.deinit();
        self.lin1.deinit();
        self.lin2.deinit();
        self.lin_out.deinit();
    }
};

const MsaStackW = struct {
    ln_m: LayerNormW,
    lin_mv: gpu.Linear,
    ln_z: LayerNormW,
    lin_z: gpu.Linear,
    lin_mg: gpu.Linear,
    lin_out: gpu.Linear,
    trans_m: TransitionW,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !MsaStackW {
        var b: [256]u8 = undefined;
        var lnm = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.msa_pair_weighted_averaging.layernorm_m", .{prefix}), true);
        errdefer lnm.deinit();
        var lmv = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.msa_pair_weighted_averaging.linear_no_bias_mv", .{prefix}), false, bf16);
        errdefer lmv.deinit();
        var lnz = try LayerNormW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.msa_pair_weighted_averaging.layernorm_z", .{prefix}), true);
        errdefer lnz.deinit();
        var lz = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.msa_pair_weighted_averaging.linear_no_bias_z", .{prefix}), false, bf16);
        errdefer lz.deinit();
        var lmg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.msa_pair_weighted_averaging.linear_no_bias_mg", .{prefix}), false, bf16);
        errdefer lmg.deinit();
        var lo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.msa_pair_weighted_averaging.linear_no_bias_out", .{prefix}), false, bf16);
        errdefer lo.deinit();
        var tm = try TransitionW.load(eng, store, try std.fmt.bufPrint(&b, "{s}.transition_m", .{prefix}), bf16);
        errdefer tm.deinit();
        return .{ .ln_m = lnm, .lin_mv = lmv, .ln_z = lnz, .lin_z = lz, .lin_mg = lmg, .lin_out = lo, .trans_m = tm };
    }
    fn deinit(self: *MsaStackW) void {
        self.ln_m.deinit();
        self.lin_mv.deinit();
        self.ln_z.deinit();
        self.lin_z.deinit();
        self.lin_mg.deinit();
        self.lin_out.deinit();
        self.trans_m.deinit();
    }
};

const MsaBlockW = struct {
    opm: OpmW,
    msa_stack: ?MsaStackW,
    pair_stack: PairformerBlockW,

    fn load(alloc: Allocator, eng: *gpu.Engine, store: *const st.Store, idx: usize, bf16: bool) !MsaBlockW {
        var b: [256]u8 = undefined;
        var opm = try OpmW.load(eng, store, try std.fmt.bufPrint(&b, "msa_module.blocks.{d}.outer_product_mean_msa", .{idx}), bf16);
        errdefer opm.deinit();
        var ms: ?MsaStackW = null;
        if (idx + 1 < n_msa_blocks) {
            ms = try MsaStackW.load(eng, store, try std.fmt.bufPrint(&b, "msa_module.blocks.{d}.msa_stack", .{idx}), bf16);
        }
        errdefer if (ms) |*x| x.deinit();
        var ps = try PairformerBlockW.load(alloc, eng, store, try std.fmt.bufPrint(&b, "msa_module.blocks.{d}.pair_stack", .{idx}), false, bf16);
        errdefer ps.deinit();
        return .{ .opm = opm, .msa_stack = ms, .pair_stack = ps };
    }
    fn deinit(self: *MsaBlockW) void {
        self.opm.deinit();
        if (self.msa_stack) |*x| x.deinit();
        self.pair_stack.deinit();
    }
};

// ---- Input representation ----

pub const Px2Input = struct {
    allocator: Allocator,
    n_tokens: u32,
    n_atoms_real: u32,
    n_atoms_pad: u32,
    n_msa: u32,

    // GPU buffers
    ref_pos: metal.Buffer, // [N_pad, 3]
    ref_charge_asinh: metal.Buffer, // [N_pad, 1]
    ref_f: metal.Buffer, // [N_pad, 385] = [ref_mask(1) | ref_elem(128) | ref_chars(256)]
    atom_mask: metal.Buffer, // [N_pad]
    atom_uid: metal.Buffer, // [N_pad] u32 (1-based)
    atom_to_token: metal.Buffer, // [N_pad] u32
    atom_tokatom: metal.Buffer, // [N_pad] u32
    pool_idx: metal.Buffer, // [T, max_tokatoms] u32
    pool_w: metal.Buffer, // [T, max_tokatoms] f32
    tok_tail: metal.Buffer, // [T, 65] = [restype(32) | profile(32) | deletion_mean(1)]
    relp: metal.Buffer, // [T*T, 139]
    token_bonds: metal.Buffer, // [T*T, 1]
    msa_feat: metal.Buffer, // [S*T, 34]
    msa_mask: metal.Buffer, // [S*T] all 1.0

    // Host metadata
    rep_atom_idx: []u32, // [T]
    token_asym_id: []u32, // [T]
    atom_records: []boltz2.AtomRecord, // [N_real]

    pub fn deinit(self: *Px2Input) void {
        self.ref_pos.deinit();
        self.ref_charge_asinh.deinit();
        self.ref_f.deinit();
        self.atom_mask.deinit();
        self.atom_uid.deinit();
        self.atom_to_token.deinit();
        self.atom_tokatom.deinit();
        self.pool_idx.deinit();
        self.pool_w.deinit();
        self.tok_tail.deinit();
        self.relp.deinit();
        self.token_bonds.deinit();
        self.msa_feat.deinit();
        self.msa_mask.deinit();
        self.allocator.free(self.rep_atom_idx);
        self.allocator.free(self.token_asym_id);
        self.allocator.free(self.atom_records);
    }

    pub fn build(
        allocator: Allocator,
        eng: *gpu.Engine,
        chains: []const boltz2.ChainInput,
        chain_msas: ?[]const ?*const msa_mod.Msa,
        max_msa_rows: u32,
    ) !Px2Input {
        var asym_list: std.ArrayList(u32) = .empty;
        defer asym_list.deinit(allocator);
        var entity_list: std.ArrayList(u32) = .empty;
        defer entity_list.deinit(allocator);
        var sym_list: std.ArrayList(u32) = .empty;
        defer sym_list.deinit(allocator);
        var res_idx_list: std.ArrayList(u32) = .empty;
        defer res_idx_list.deinit(allocator);
        var restype_list: std.ArrayList(u32) = .empty;
        defer restype_list.deinit(allocator);
        var rep_atom_list: std.ArrayList(u32) = .empty;
        defer rep_atom_list.deinit(allocator);
        var tok_chain_idx: std.ArrayList(usize) = .empty;
        defer tok_chain_idx.deinit(allocator);
        var tok_local_res: std.ArrayList(usize) = .empty;
        defer tok_local_res.deinit(allocator);
        var tok_is_prot: std.ArrayList(bool) = .empty;
        defer tok_is_prot.deinit(allocator);

        var ref_pos_arr: std.ArrayList([3]f32) = .empty;
        defer ref_pos_arr.deinit(allocator);
        var ref_chg_arr: std.ArrayList(f32) = .empty;
        defer ref_chg_arr.deinit(allocator);
        var ref_elem_arr: std.ArrayList(u8) = .empty;
        defer ref_elem_arr.deinit(allocator);
        var ref_name_arr: std.ArrayList([4]u8) = .empty;
        defer ref_name_arr.deinit(allocator);
        var uid_arr: std.ArrayList(u32) = .empty;
        defer uid_arr.deinit(allocator);
        var a2t_arr: std.ArrayList(u32) = .empty;
        defer a2t_arr.deinit(allocator);
        var tokatom_arr: std.ArrayList(u32) = .empty;
        defer tokatom_arr.deinit(allocator);
        var records: std.ArrayList(boltz2.AtomRecord) = .empty;
        errdefer records.deinit(allocator);

        // Bond pairs between token indices (for ligands)
        var bond_pairs: std.ArrayList([2]u32) = .empty;
        defer bond_pairs.deinit(allocator);

        // Deduplicate entity_id by matching chain sequence / ligand comp_id
        var entity_ids = try allocator.alloc(u32, chains.len);
        defer allocator.free(entity_ids);
        var sym_ids = try allocator.alloc(u32, chains.len);
        defer allocator.free(sym_ids);
        var next_entity: u32 = 1;
        for (chains, 0..) |ch, ci| {
            var found: ?u32 = null;
            var sym_cnt: u32 = 0;
            for (0..ci) |pj| {
                const same = switch (ch) {
                    .protein => |s| switch (chains[pj]) {
                        .protein => |ps| std.mem.eql(u8, s, ps),
                        else => false,
                    },
                    .dna => |s| switch (chains[pj]) {
                        .dna => |ps| std.mem.eql(u8, s, ps),
                        else => false,
                    },
                    .rna => |s| switch (chains[pj]) {
                        .rna => |ps| std.mem.eql(u8, s, ps),
                        else => false,
                    },
                    .ligand => |l| switch (chains[pj]) {
                        .ligand => |pl| std.mem.eql(u8, l.comp_id, pl.comp_id),
                        else => false,
                    },
                };
                if (same) {
                    found = entity_ids[pj];
                    sym_cnt += 1;
                }
            }
            if (found) |eid| {
                entity_ids[ci] = eid;
                sym_ids[ci] = sym_cnt;
            } else {
                entity_ids[ci] = next_entity;
                sym_ids[ci] = 0;
                next_entity += 1;
            }
        }

        var next_uid: u32 = 1; // 1-based
        for (chains, 0..) |ch, ci| {
            const asym_id: u32 = @intCast(ci);
            const eid = entity_ids[ci];
            const sid = sym_ids[ci];
            const chain_char: u8 = if (ci < 26) @as(u8, 'A') + @as(u8, @intCast(ci)) else 'Z';

            switch (ch) {
                .protein => |seq| {
                    for (seq, 0..) |raw_c, ri| {
                        const c = std.ascii.toUpper(raw_c);
                        const tmpl = aa.lookupOrUnk(c) orelse return error.InvalidResidue;
                        const tok_idx: u32 = @intCast(restype_list.items.len);
                        const uid = next_uid;
                        next_uid += 1;

                        // Mean-center ref_pos per residue
                        var mean: [3]f32 = .{ 0, 0, 0 };
                        for (tmpl.atoms) |at| {
                            mean[0] += at.ref_pos[0];
                            mean[1] += at.ref_pos[1];
                            mean[2] += at.ref_pos[2];
                        }
                        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(tmpl.atoms.len));
                        mean[0] *= inv_n;
                        mean[1] *= inv_n;
                        mean[2] *= inv_n;

                        var rep_idx: u32 = @intCast(ref_pos_arr.items.len);
                        const rep_name: []const u8 = if (std.mem.eql(u8, &tmpl.code3, "GLY")) "CA" else "CB";
                        for (tmpl.atoms, 0..) |at, ai| {
                            const atom_idx: u32 = @intCast(ref_pos_arr.items.len);
                            if (std.mem.eql(u8, at.name, rep_name)) rep_idx = atom_idx;
                            try ref_pos_arr.append(allocator, .{ at.ref_pos[0] - mean[0], at.ref_pos[1] - mean[1], at.ref_pos[2] - mean[2] });
                            try ref_chg_arr.append(allocator, at.charge);
                            try ref_elem_arr.append(allocator, at.element);
                            try ref_name_arr.append(allocator, padName4(at.name));
                            try uid_arr.append(allocator, uid);
                            try a2t_arr.append(allocator, tok_idx);
                            try tokatom_arr.append(allocator, @intCast(ai));
                            try records.append(allocator, makeAtomRecord(false, chain_char, @intCast(ri + 1), &tmpl.code3, at.name, at.element));
                        }
                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, @intCast(ri));
                        try restype_list.append(allocator, tmpl.restype_idx);
                        try rep_atom_list.append(allocator, rep_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ri);
                        try tok_is_prot.append(allocator, true);
                    }
                },
                .dna => |seq| {
                    for (seq, 0..) |raw_c, ri| {
                        const c = std.ascii.toUpper(raw_c);
                        const tmpl = nuc.getDna(c) orelse return error.InvalidResidue;
                        const tok_idx: u32 = @intCast(restype_list.items.len);
                        const uid = next_uid;
                        next_uid += 1;
                        const rt: u32 = switch (c) {
                            'A' => 26,
                            'G' => 27,
                            'C' => 28,
                            'T' => 29,
                            else => 30,
                        };
                        var mean: [3]f32 = .{ 0, 0, 0 };
                        for (tmpl.atoms) |at| {
                            mean[0] += at.pos[0];
                            mean[1] += at.pos[1];
                            mean[2] += at.pos[2];
                        }
                        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(tmpl.atoms.len));
                        mean[0] *= inv_n;
                        mean[1] *= inv_n;
                        mean[2] *= inv_n;
                        const base_atom: u32 = @intCast(ref_pos_arr.items.len);
                        const rep_idx = base_atom + tmpl.disto_idx;
                        for (tmpl.atoms, 0..) |at, ai| {
                            try ref_pos_arr.append(allocator, .{ at.pos[0] - mean[0], at.pos[1] - mean[1], at.pos[2] - mean[2] });
                            try ref_chg_arr.append(allocator, at.charge);
                            try ref_elem_arr.append(allocator, at.element);
                            try ref_name_arr.append(allocator, padName4(at.name));
                            try uid_arr.append(allocator, uid);
                            try a2t_arr.append(allocator, tok_idx);
                            // RES_ATOMS_DICT has OP3 at slot 0, P at slot 1..
                            try tokatom_arr.append(allocator, @intCast(@min(ai + 1, max_tokatoms - 1)));
                            try records.append(allocator, makeAtomRecord(false, chain_char, @intCast(ri + 1), tmpl.comp_id, at.name, at.element));
                        }
                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, @intCast(ri));
                        try restype_list.append(allocator, rt);
                        try rep_atom_list.append(allocator, rep_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ri);
                        try tok_is_prot.append(allocator, false);
                    }
                },
                .rna => |seq| {
                    for (seq, 0..) |raw_c, ri| {
                        const c = std.ascii.toUpper(raw_c);
                        const tmpl = nuc.getRna(c) orelse return error.InvalidResidue;
                        const tok_idx: u32 = @intCast(restype_list.items.len);
                        const uid = next_uid;
                        next_uid += 1;
                        const rt: u32 = switch (c) {
                            'A' => 21,
                            'G' => 22,
                            'C' => 23,
                            'U' => 24,
                            else => 25,
                        };
                        var mean: [3]f32 = .{ 0, 0, 0 };
                        for (tmpl.atoms) |at| {
                            mean[0] += at.pos[0];
                            mean[1] += at.pos[1];
                            mean[2] += at.pos[2];
                        }
                        const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(tmpl.atoms.len));
                        mean[0] *= inv_n;
                        mean[1] *= inv_n;
                        mean[2] *= inv_n;
                        const base_atom: u32 = @intCast(ref_pos_arr.items.len);
                        const rep_idx = base_atom + tmpl.disto_idx;
                        for (tmpl.atoms, 0..) |at, ai| {
                            try ref_pos_arr.append(allocator, .{ at.pos[0] - mean[0], at.pos[1] - mean[1], at.pos[2] - mean[2] });
                            try ref_chg_arr.append(allocator, at.charge);
                            try ref_elem_arr.append(allocator, at.element);
                            try ref_name_arr.append(allocator, padName4(at.name));
                            try uid_arr.append(allocator, uid);
                            try a2t_arr.append(allocator, tok_idx);
                            try tokatom_arr.append(allocator, @intCast(@min(ai + 1, max_tokatoms - 1)));
                            try records.append(allocator, makeAtomRecord(false, chain_char, @intCast(ri + 1), tmpl.comp_id, at.name, at.element));
                        }
                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, @intCast(ri));
                        try restype_list.append(allocator, rt);
                        try rep_atom_list.append(allocator, rep_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ri);
                        try tok_is_prot.append(allocator, false);
                    }
                },
                .ligand => |lig| {
                    const uid = next_uid;
                    next_uid += 1;
                    const base_tok: u32 = @intCast(restype_list.items.len);
                    var mean: [3]f32 = .{ 0, 0, 0 };
                    for (lig.atoms) |at| {
                        mean[0] += at.pos[0];
                        mean[1] += at.pos[1];
                        mean[2] += at.pos[2];
                    }
                    const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(@max(lig.atoms.len, 1)));
                    mean[0] *= inv_n;
                    mean[1] *= inv_n;
                    mean[2] *= inv_n;
                    for (lig.atoms, 0..) |at, ai| {
                        const tok_idx: u32 = base_tok + @as(u32, @intCast(ai));
                        const atom_idx: u32 = @intCast(ref_pos_arr.items.len);
                        const aname = at.nameSlice();
                        try ref_pos_arr.append(allocator, .{ at.pos[0] - mean[0], at.pos[1] - mean[1], at.pos[2] - mean[2] });
                        try ref_chg_arr.append(allocator, at.charge);
                        try ref_elem_arr.append(allocator, at.element);
                        try ref_name_arr.append(allocator, padName4(aname));
                        try uid_arr.append(allocator, uid);
                        try a2t_arr.append(allocator, tok_idx);
                        try tokatom_arr.append(allocator, 0);
                        try records.append(allocator, makeAtomRecord(true, chain_char, 1, lig.comp_id, aname, at.element));

                        try asym_list.append(allocator, asym_id);
                        try entity_list.append(allocator, eid);
                        try sym_list.append(allocator, sid);
                        try res_idx_list.append(allocator, 0); // all ligand atoms share residue_index=0
                        try restype_list.append(allocator, 20); // UNK
                        try rep_atom_list.append(allocator, atom_idx);
                        try tok_chain_idx.append(allocator, ci);
                        try tok_local_res.append(allocator, ai);
                        try tok_is_prot.append(allocator, false);
                    }
                    for (lig.bonds) |bd| {
                        try bond_pairs.append(allocator, .{ base_tok + bd.a1, base_tok + bd.a2 });
                    }
                },
            }
        }

        const T: u32 = @intCast(restype_list.items.len);
        const N_real: u32 = @intCast(ref_pos_arr.items.len);
        const N_pad: u32 = ((N_real + w_q - 1) / w_q) * w_q;

        // Upload atom buffers
        const ref_pos_buf = try eng.allocF32(@as(usize, N_pad) * 3);
        errdefer ref_pos_buf.deinit();
        const ref_chg_buf = try eng.allocF32(N_pad);
        errdefer ref_chg_buf.deinit();
        const ref_f_buf = try eng.allocF32(@as(usize, N_pad) * 385);
        errdefer ref_f_buf.deinit();
        const atom_mask_buf = try eng.allocF32(N_pad);
        errdefer atom_mask_buf.deinit();
        const atom_uid_buf = try eng.allocU32(N_pad);
        errdefer atom_uid_buf.deinit();
        const a2t_buf = try eng.allocU32(N_pad);
        errdefer a2t_buf.deinit();
        const tokatom_buf = try eng.allocU32(N_pad);
        errdefer tokatom_buf.deinit();

        const rp_s = ref_pos_buf.slice(f32);
        @memset(rp_s, 0);
        const rc_s = ref_chg_buf.slice(f32);
        @memset(rc_s, 0);
        const rf_s = ref_f_buf.slice(f32);
        @memset(rf_s, 0);
        const am_s = atom_mask_buf.slice(f32);
        @memset(am_s, 0);
        const uid_s = atom_uid_buf.slice(u32);
        @memset(uid_s, 0);
        const a2t_s = a2t_buf.slice(u32);
        @memset(a2t_s, 0);
        const ta_s = tokatom_buf.slice(u32);
        @memset(ta_s, 0);

        for (0..N_real) |i| {
            rp_s[i * 3 + 0] = ref_pos_arr.items[i][0];
            rp_s[i * 3 + 1] = ref_pos_arr.items[i][1];
            rp_s[i * 3 + 2] = ref_pos_arr.items[i][2];
            rc_s[i] = std.math.asinh(ref_chg_arr.items[i]);
            am_s[i] = 1.0;
            uid_s[i] = uid_arr.items[i];
            a2t_s[i] = a2t_arr.items[i];
            ta_s[i] = tokatom_arr.items[i];

            const base = i * 385;
            rf_s[base] = 1.0; // ref_mask
            const z_el = ref_elem_arr.items[i];
            if (z_el >= 1 and z_el <= 128) {
                rf_s[base + 1 + @as(usize, z_el - 1)] = 1.0;
            }
            const nm = ref_name_arr.items[i];
            for (0..4) |ci| {
                const code: usize = if (nm[ci] >= 32) @min(@as(usize, nm[ci] - 32), 63) else 0;
                rf_s[base + 1 + 128 + ci * 64 + code] = 1.0;
            }
        }

        // Token pooling tables [T, max_tokatoms]
        const pool_idx_buf = try eng.allocU32(@as(usize, T) * max_tokatoms);
        errdefer pool_idx_buf.deinit();
        const pool_w_buf = try eng.allocF32(@as(usize, T) * max_tokatoms);
        errdefer pool_w_buf.deinit();
        const pidx = pool_idx_buf.slice(u32);
        const pw = pool_w_buf.slice(f32);
        @memset(pidx, 0);
        @memset(pw, 0);
        const counts = try allocator.alloc(u32, T);
        defer allocator.free(counts);
        @memset(counts, 0);
        for (0..N_real) |i| {
            const t = a2t_arr.items[i];
            const slot = counts[t];
            if (slot < max_tokatoms) {
                pidx[@as(usize, t) * max_tokatoms + slot] = @intCast(i);
                counts[t] = slot + 1;
            }
        }
        for (0..T) |t| {
            const cnt = counts[t];
            if (cnt > 0) {
                const inv: f32 = 1.0 / @as(f32, @floatFromInt(cnt));
                for (0..cnt) |s| pw[t * max_tokatoms + s] = inv;
            }
        }

        // Build MSA + profile + deletion_mean
        var n_msa: u32 = 1;
        if (chain_msas) |cm| {
            var extra: u32 = 0;
            for (cm) |opt_m| {
                if (opt_m) |m| {
                    if (m.rows.len > 1) extra += @intCast(m.rows.len - 1);
                }
            }
            n_msa = @min(1 + extra, @max(max_msa_rows, 1));
        }

        const msa_feat_buf = try eng.allocF32(@as(usize, n_msa) * T * msa_feat_dim);
        errdefer msa_feat_buf.deinit();
        const msa_mask_buf = try eng.allocF32(@as(usize, n_msa) * T);
        errdefer msa_mask_buf.deinit();
        const mf_s = msa_feat_buf.slice(f32);
        @memset(mf_s, 0);
        @memset(msa_mask_buf.slice(f32), 1.0);

        // Row 0: query sequence
        for (0..T) |t| {
            const rt = restype_list.items[t];
            mf_s[t * msa_feat_dim + rt] = 1.0;
        }
        // Extra MSA rows (round-robin block-diagonal unpaired per chain, gap=31 elsewhere)
        const del_sum_tok = try allocator.alloc(f64, T);
        defer allocator.free(del_sum_tok);
        const msa_cnt_tok = try allocator.alloc(usize, T);
        defer allocator.free(msa_cnt_tok);
        @memset(del_sum_tok, 0.0);
        @memset(msa_cnt_tok, 1);

        if (chain_msas) |cm| {
            const next_ri = try allocator.alloc(usize, cm.len);
            defer allocator.free(next_ri);
            @memset(next_ri, 1);
            var row_cursor: u32 = 1;
            while (row_cursor < n_msa) {
                var progressed = false;
                for (cm, 0..) |opt_m, ci| {
                    if (row_cursor >= n_msa) break;
                    const m = opt_m orelse continue;
                    const ri = next_ri[ci];
                    if (ri >= m.rows.len) continue;
                    next_ri[ci] = ri + 1;
                    progressed = true;
                    const row_base = @as(usize, row_cursor) * T * msa_feat_dim;
                    for (0..T) |t| {
                        if (tok_chain_idx.items[t] == ci and tok_is_prot.items[t]) {
                            const lpos = tok_local_res.items[t];
                            const ch_aa: u8 = if (lpos < m.rows[ri].len) m.rows[ri][lpos] else '-';
                            const code = msaProtCharToId(ch_aa);
                            mf_s[row_base + t * msa_feat_dim + code] = 1.0;
                            const dcnt: u16 = if (ri < m.deletions.len and lpos < m.deletions[ri].len) m.deletions[ri][lpos] else 0;
                            del_sum_tok[t] += @floatFromInt(dcnt);
                            msa_cnt_tok[t] += 1;
                            if (dcnt > 0) {
                                mf_s[row_base + t * msa_feat_dim + 32] = 1.0;
                                mf_s[row_base + t * msa_feat_dim + 33] = (2.0 / std.math.pi) * std.math.atan(@as(f32, @floatFromInt(dcnt)) / 3.0);
                            }
                        } else {
                            mf_s[row_base + t * msa_feat_dim + 31] = 1.0; // GAP
                        }
                    }
                    row_cursor += 1;
                }
                if (!progressed) break;
            }
            n_msa = row_cursor;
        }

        // Token tail [T, 65] = [restype(32) | profile(32) | deletion_mean(1)]
        const tok_tail_buf = try eng.allocF32(@as(usize, T) * 65);
        errdefer tok_tail_buf.deinit();
        const tt_s = tok_tail_buf.slice(f32);
        @memset(tt_s, 0);
        const inv_s: f32 = 1.0 / @as(f32, @floatFromInt(n_msa));
        for (0..T) |t| {
            tt_s[t * 65 + restype_list.items[t]] = 1.0;
            // profile = mean over n_msa of one_hot(msa, 32)
            for (0..n_msa) |s| {
                const mbase = (s * T + t) * msa_feat_dim;
                for (0..32) |k| tt_s[t * 65 + 32 + k] += mf_s[mbase + k] * inv_s;
            }
            // deletion_mean = (2/pi) * atan(mean_del / 3)
            const mean_d: f32 = @floatCast(del_sum_tok[t] / @as(f64, @floatFromInt(@max(msa_cnt_tok[t], 1))));
            tt_s[t * 65 + 64] = (2.0 / std.math.pi) * std.math.atan(mean_d / 3.0);
        }

        // RelativePositionEncoding [T*T, 139]
        const relp_buf = try eng.allocF32(@as(usize, T) * T * relp_dim);
        errdefer relp_buf.deinit();
        const rp2 = relp_buf.slice(f32);
        @memset(rp2, 0);
        for (0..T) |i| {
            for (0..T) |j| {
                const base = (i * T + j) * relp_dim;
                const same_chain = asym_list.items[i] == asym_list.items[j];
                const same_res = res_idx_list.items[i] == res_idx_list.items[j];
                const same_ent = entity_list.items[i] == entity_list.items[j];
                const d_res: usize = if (same_chain) blk: {
                    const diff: i64 = @as(i64, res_idx_list.items[i]) - @as(i64, res_idx_list.items[j]) + 32;
                    break :blk @intCast(std.math.clamp(diff, 0, 64));
                } else 65;
                rp2[base + d_res] = 1.0;

                const d_tok: usize = if (same_chain and same_res) blk: {
                    const diff: i64 = @as(i64, @intCast(i)) - @as(i64, @intCast(j)) + 32;
                    break :blk @intCast(std.math.clamp(diff, 0, 64));
                } else 65;
                rp2[base + 66 + d_tok] = 1.0;

                rp2[base + 132] = if (same_ent) 1.0 else 0.0;

                const d_chn: usize = if (same_ent) blk: {
                    const diff: i64 = @as(i64, sym_list.items[i]) - @as(i64, sym_list.items[j]) + 2;
                    break :blk @intCast(std.math.clamp(diff, 0, 4));
                } else 5;
                rp2[base + 133 + d_chn] = 1.0;
            }
        }

        // Token bonds [T*T, 1]
        const bonds_buf = try eng.allocF32(@as(usize, T) * T);
        errdefer bonds_buf.deinit();
        const bs = bonds_buf.slice(f32);
        @memset(bs, 0);
        for (bond_pairs.items) |bp| {
            bs[@as(usize, bp[0]) * T + bp[1]] = 1.0;
            bs[@as(usize, bp[1]) * T + bp[0]] = 1.0;
        }

        return .{
            .allocator = allocator,
            .n_tokens = T,
            .n_atoms_real = N_real,
            .n_atoms_pad = N_pad,
            .n_msa = n_msa,
            .ref_pos = ref_pos_buf,
            .ref_charge_asinh = ref_chg_buf,
            .ref_f = ref_f_buf,
            .atom_mask = atom_mask_buf,
            .atom_uid = atom_uid_buf,
            .atom_to_token = a2t_buf,
            .atom_tokatom = tokatom_buf,
            .pool_idx = pool_idx_buf,
            .pool_w = pool_w_buf,
            .tok_tail = tok_tail_buf,
            .relp = relp_buf,
            .token_bonds = bonds_buf,
            .msa_feat = msa_feat_buf,
            .msa_mask = msa_mask_buf,
            .rep_atom_idx = try rep_atom_list.toOwnedSlice(allocator),
            .token_asym_id = try asym_list.toOwnedSlice(allocator),
            .atom_records = try records.toOwnedSlice(allocator),
        };
    }
};

fn padName4(name: []const u8) [4]u8 {
    var out = [4]u8{ ' ', ' ', ' ', ' ' };
    const n = @min(name.len, 4);
    @memcpy(out[0..n], name[0..n]);
    return out;
}

fn elementSymbol(z: u8) []const u8 {
    return switch (z) {
        1 => "H",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        11 => "NA",
        12 => "MG",
        15 => "P",
        16 => "S",
        17 => "CL",
        19 => "K",
        20 => "CA",
        25 => "MN",
        26 => "FE",
        27 => "CO",
        28 => "NI",
        29 => "CU",
        30 => "ZN",
        34 => "SE",
        35 => "BR",
        53 => "I",
        else => "C",
    };
}

fn makeAtomRecord(is_het: bool, chain: u8, res_seq: u32, comp: []const u8, aname: []const u8, elem: u8) boltz2.AtomRecord {
    var rec: boltz2.AtomRecord = .{
        .is_het = is_het,
        .element = elem,
        .atom_name = .{ ' ', ' ', ' ', ' ' },
        .atom_name_len = @intCast(@min(aname.len, 4)),
        .comp_id = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' },
        .comp_id_len = @intCast(@min(comp.len, 8)),
        .chain_id = chain,
        .entity_id = 1,
        .resseq = res_seq,
    };
    @memcpy(rec.comp_id[0..rec.comp_id_len], comp[0..rec.comp_id_len]);
    @memcpy(rec.atom_name[0..rec.atom_name_len], aname[0..rec.atom_name_len]);
    return rec;
}

fn msaProtCharToId(ch_raw: u8) u32 {
    return switch (std.ascii.toUpper(ch_raw)) {
        'A' => 0,
        'R' => 1,
        'N' => 2,
        'D', 'B' => 3,
        'C', 'U' => 4,
        'Q' => 5,
        'E', 'Z' => 6,
        'G' => 7,
        'H' => 8,
        'I' => 9,
        'L' => 10,
        'K' => 11,
        'M' => 12,
        'F' => 13,
        'P' => 14,
        'S' => 15,
        'T' => 16,
        'W' => 17,
        'Y' => 18,
        'V' => 19,
        '-' => 31,
        else => 20, // X, J, O -> UNK
    };
}

// ---- Intermediate outputs ----

pub const TrunkOut = struct {
    s_inputs: metal.Buffer, // [T, 449]
    s_trunk: metal.Buffer, // [T, 384]
    z_trunk: metal.Buffer, // [T*T, 256]
    pub fn deinit(self: *TrunkOut) void {
        self.s_inputs.deinit();
        self.s_trunk.deinit();
        self.z_trunk.deinit();
    }
};

pub const DiffPrep = struct {
    pair_z: metal.Buffer, // [T*T, 256]
    single_s_base: metal.Buffer, // [T, 384]
    c_l: metal.Buffer, // [N_pad, 128]
    p_lm: metal.Buffer, // [N_pad*128, 16]
    enc_bias: [n_atom_blocks]metal.Buffer, // [N_pad*128, 4]
    dec_bias: [n_atom_blocks]metal.Buffer, // [N_pad*128, 4]
    diff_bias: [n_diff_blocks]metal.Buffer, // [T*T, 16]

    pub fn deinit(self: *DiffPrep) void {
        self.pair_z.deinit();
        self.single_s_base.deinit();
        self.c_l.deinit();
        self.p_lm.deinit();
        for (self.enc_bias) |b| b.deinit();
        for (self.dec_bias) |b| b.deinit();
        for (self.diff_bias) |b| b.deinit();
    }
};

pub const ConfidenceResult = struct {
    allocator: Allocator,
    plddt_atom: []f32, // [N_real] in [0, 1]
    mean_plddt: f32, // 0..100
    ptm: f32,
    iptm: f32,
    ipsae: f32 = 0.0,
    pdockq: f32 = 0.0,
    pdockq2: f32 = 0.0,
    lis: f32 = 0.0,

    pub fn deinit(self: *ConfidenceResult) void {
        self.allocator.free(self.plddt_atom);
    }
};

// ---- Model ----

pub const Model = struct {
    allocator: Allocator,

    // Input embedder + trunk init/recycle
    input_enc: AtomEncW,
    lin_sinit: gpu.Linear,
    lin_zinit1: gpu.Linear,
    lin_zinit2: gpu.Linear,
    lin_relpe: gpu.Linear,
    lin_token_bond: gpu.Linear,
    ln_z_cycle: LayerNormW,
    lin_z_cycle: gpu.Linear,
    ln_s_cycle: LayerNormW,
    lin_s_cycle: gpu.Linear,

    // MSA module
    msa_lin_m: gpu.Linear,
    msa_lin_s: gpu.Linear,
    msa_blocks: [n_msa_blocks]MsaBlockW,

    // 48-block PairformerStack
    trunk_blocks: []PairformerBlockW,

    // Diffusion module
    dc_relpe: gpu.Linear,
    dc_ln_z: LayerNormW, // no bias
    dc_lin_z: gpu.Linear,
    dc_tz1: TransitionW,
    dc_tz2: TransitionW,
    dc_ln_s: LayerNormW, // no bias
    dc_lin_s: gpu.Linear,
    dc_fw: []f32, // [256] host
    dc_fb: []f32, // [256] host
    dc_ln_n: LayerNormW, // no bias
    dc_lin_n: gpu.Linear,
    dc_ts1: TransitionW,
    dc_ts2: TransitionW,
    diff_enc: AtomEncW,
    diff_ln_s: LayerNormW, // no bias
    diff_lin_s: gpu.Linear,
    diff_blocks: []DiffBlockW,
    diff_ln_a: LayerNormW, // no bias
    diff_dec: AtomDecW,

    // Confidence head
    conf_ln_s: LayerNormW,
    conf_lin_s1: gpu.Linear,
    conf_lin_s2: gpu.Linear,
    conf_lower_bins: []f32, // [39] host
    conf_upper_bins: []f32, // [39] host
    conf_lin_d: gpu.Linear,
    conf_lin_d_raw: gpu.Linear,
    conf_blocks: [n_conf_blocks]PairformerBlockW,
    conf_pae_ln: LayerNormW,
    conf_lin_pae: gpu.Linear,
    conf_plddt_ln: LayerNormW,
    conf_plddt_w: metal.Buffer, // [24, 384, 50]

    pub fn load(allocator: Allocator, eng: *gpu.Engine, path: []const u8, bf16: bool) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();
        eng.beginWeightCacheStore(&store, bf16);
        errdefer eng.abortWeightCache();

        var b: [256]u8 = undefined;
        var input_enc = try AtomEncW.load(eng, &store, "input_embedder.atom_attention_encoder", false, bf16);
        errdefer input_enc.deinit();

        var lin_sinit = try eng.loadLinear(&store, "linear_no_bias_sinit", false, bf16);
        errdefer lin_sinit.deinit();
        var lin_zinit1 = try eng.loadLinear(&store, "linear_no_bias_zinit1", false, bf16);
        errdefer lin_zinit1.deinit();
        var lin_zinit2 = try eng.loadLinear(&store, "linear_no_bias_zinit2", false, bf16);
        errdefer lin_zinit2.deinit();
        var lin_relpe = try eng.loadLinear(&store, "relative_position_encoding.linear_no_bias", false, bf16);
        errdefer lin_relpe.deinit();
        var lin_tb = try eng.loadLinear(&store, "linear_no_bias_token_bond", false, bf16);
        errdefer lin_tb.deinit();
        var ln_zc = try LayerNormW.load(eng, &store, "layernorm_z_cycle", true);
        errdefer ln_zc.deinit();
        var lin_zc = try eng.loadLinear(&store, "linear_no_bias_z_cycle", false, bf16);
        errdefer lin_zc.deinit();
        var ln_sc = try LayerNormW.load(eng, &store, "layernorm_s", true);
        errdefer ln_sc.deinit();
        var lin_sc = try eng.loadLinear(&store, "linear_no_bias_s", false, bf16);
        errdefer lin_sc.deinit();

        var msa_lm = try eng.loadLinear(&store, "msa_module.linear_no_bias_m", false, bf16);
        errdefer msa_lm.deinit();
        var msa_ls = try eng.loadLinear(&store, "msa_module.linear_no_bias_s", false, bf16);
        errdefer msa_ls.deinit();
        var msa_blocks: [n_msa_blocks]MsaBlockW = undefined;
        var m_loaded: usize = 0;
        errdefer for (0..m_loaded) |i| msa_blocks[i].deinit();
        for (0..n_msa_blocks) |i| {
            msa_blocks[i] = try MsaBlockW.load(allocator, eng, &store, i, bf16);
            m_loaded += 1;
        }

        const trunk_blocks = try allocator.alloc(PairformerBlockW, n_trunk_blocks);
        var t_loaded: usize = 0;
        errdefer {
            for (0..t_loaded) |i| trunk_blocks[i].deinit();
            allocator.free(trunk_blocks);
        }
        for (0..n_trunk_blocks) |i| {
            trunk_blocks[i] = try PairformerBlockW.load(allocator, eng, &store, try std.fmt.bufPrint(&b, "pairformer_stack.blocks.{d}", .{i}), true, bf16);
            t_loaded += 1;
        }

        // Diffusion
        const dc = "diffusion_module.diffusion_conditioning";
        var dc_relpe = try eng.loadLinear(&store, try std.fmt.bufPrint(&b, "{s}.relpe.linear_no_bias", .{dc}), false, bf16);
        errdefer dc_relpe.deinit();
        var dc_ln_z = try LayerNormW.load(eng, &store, try std.fmt.bufPrint(&b, "{s}.layernorm_z", .{dc}), false);
        errdefer dc_ln_z.deinit();
        var dc_lin_z = try eng.loadLinear(&store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_z", .{dc}), false, false);
        errdefer dc_lin_z.deinit();
        var dc_tz1 = try TransitionW.load(eng, &store, try std.fmt.bufPrint(&b, "{s}.transition_z1", .{dc}), bf16);
        errdefer dc_tz1.deinit();
        var dc_tz2 = try TransitionW.load(eng, &store, try std.fmt.bufPrint(&b, "{s}.transition_z2", .{dc}), bf16);
        errdefer dc_tz2.deinit();
        var dc_ln_s = try LayerNormW.load(eng, &store, try std.fmt.bufPrint(&b, "{s}.layernorm_s", .{dc}), false);
        errdefer dc_ln_s.deinit();
        var dc_lin_s = try eng.loadLinear(&store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_s", .{dc}), false, false);
        errdefer dc_lin_s.deinit();
        const dc_fw = try readF32Alloc(allocator, &store, try std.fmt.bufPrint(&b, "{s}.fourier_embedding.w", .{dc}));
        errdefer allocator.free(dc_fw);
        const dc_fb = try readF32Alloc(allocator, &store, try std.fmt.bufPrint(&b, "{s}.fourier_embedding.b", .{dc}));
        errdefer allocator.free(dc_fb);
        var dc_ln_n = try LayerNormW.load(eng, &store, try std.fmt.bufPrint(&b, "{s}.layernorm_n", .{dc}), false);
        errdefer dc_ln_n.deinit();
        var dc_lin_n = try eng.loadLinear(&store, try std.fmt.bufPrint(&b, "{s}.linear_no_bias_n", .{dc}), false, false);
        errdefer dc_lin_n.deinit();
        var dc_ts1 = try TransitionW.load(eng, &store, try std.fmt.bufPrint(&b, "{s}.transition_s1", .{dc}), bf16);
        errdefer dc_ts1.deinit();
        var dc_ts2 = try TransitionW.load(eng, &store, try std.fmt.bufPrint(&b, "{s}.transition_s2", .{dc}), bf16);
        errdefer dc_ts2.deinit();

        var diff_enc = try AtomEncW.load(eng, &store, "diffusion_module.atom_attention_encoder", true, bf16);
        errdefer diff_enc.deinit();
        var diff_ln_s = try LayerNormW.load(eng, &store, "diffusion_module.layernorm_s", false);
        errdefer diff_ln_s.deinit();
        var diff_lin_s = try eng.loadLinear(&store, "diffusion_module.linear_no_bias_s", false, false);
        errdefer diff_lin_s.deinit();

        const diff_blocks = try allocator.alloc(DiffBlockW, n_diff_blocks);
        var d_loaded: usize = 0;
        errdefer {
            for (0..d_loaded) |i| diff_blocks[i].deinit();
            allocator.free(diff_blocks);
        }
        for (0..n_diff_blocks) |i| {
            diff_blocks[i] = try DiffBlockW.load(eng, &store, try std.fmt.bufPrint(&b, "diffusion_module.diffusion_transformer.blocks.{d}", .{i}), false, bf16);
            d_loaded += 1;
        }
        var diff_ln_a = try LayerNormW.load(eng, &store, "diffusion_module.layernorm_a", false);
        errdefer diff_ln_a.deinit();
        var diff_dec = try AtomDecW.load(eng, &store, "diffusion_module.atom_attention_decoder", bf16);
        errdefer diff_dec.deinit();

        // Confidence head
        var conf_ln_s = try LayerNormW.load(eng, &store, "confidence_head.input_strunk_ln", true);
        errdefer conf_ln_s.deinit();
        var conf_ls1 = try eng.loadLinear(&store, "confidence_head.linear_no_bias_s1", false, bf16);
        errdefer conf_ls1.deinit();
        var conf_ls2 = try eng.loadLinear(&store, "confidence_head.linear_no_bias_s2", false, bf16);
        errdefer conf_ls2.deinit();
        const conf_lo = try readF32Alloc(allocator, &store, "confidence_head.lower_bins");
        errdefer allocator.free(conf_lo);
        const conf_hi = try readF32Alloc(allocator, &store, "confidence_head.upper_bins");
        errdefer allocator.free(conf_hi);
        var conf_ld = try eng.loadLinear(&store, "confidence_head.linear_no_bias_d", false, bf16);
        errdefer conf_ld.deinit();
        var conf_ldr = try eng.loadLinear(&store, "confidence_head.linear_no_bias_d_wo_onehot", false, bf16);
        errdefer conf_ldr.deinit();
        var conf_blocks: [n_conf_blocks]PairformerBlockW = undefined;
        var c_loaded: usize = 0;
        errdefer for (0..c_loaded) |i| conf_blocks[i].deinit();
        for (0..n_conf_blocks) |i| {
            conf_blocks[i] = try PairformerBlockW.load(allocator, eng, &store, try std.fmt.bufPrint(&b, "confidence_head.pairformer_stack.blocks.{d}", .{i}), true, bf16);
            c_loaded += 1;
        }
        var conf_pae_ln = try LayerNormW.load(eng, &store, "confidence_head.pae_ln", true);
        errdefer conf_pae_ln.deinit();
        var conf_lin_pae = try eng.loadLinear(&store, "confidence_head.linear_no_bias_pae", false, false);
        errdefer conf_lin_pae.deinit();
        var conf_plddt_ln = try LayerNormW.load(eng, &store, "confidence_head.plddt_ln", true);
        errdefer conf_plddt_ln.deinit();
        const conf_plddt_w = try eng.loadF32(&store, "confidence_head.plddt_weight");
        errdefer conf_plddt_w.deinit();

        eng.endWeightCache();
        return .{
            .allocator = allocator,
            .input_enc = input_enc,
            .lin_sinit = lin_sinit,
            .lin_zinit1 = lin_zinit1,
            .lin_zinit2 = lin_zinit2,
            .lin_relpe = lin_relpe,
            .lin_token_bond = lin_tb,
            .ln_z_cycle = ln_zc,
            .lin_z_cycle = lin_zc,
            .ln_s_cycle = ln_sc,
            .lin_s_cycle = lin_sc,
            .msa_lin_m = msa_lm,
            .msa_lin_s = msa_ls,
            .msa_blocks = msa_blocks,
            .trunk_blocks = trunk_blocks,
            .dc_relpe = dc_relpe,
            .dc_ln_z = dc_ln_z,
            .dc_lin_z = dc_lin_z,
            .dc_tz1 = dc_tz1,
            .dc_tz2 = dc_tz2,
            .dc_ln_s = dc_ln_s,
            .dc_lin_s = dc_lin_s,
            .dc_fw = dc_fw,
            .dc_fb = dc_fb,
            .dc_ln_n = dc_ln_n,
            .dc_lin_n = dc_lin_n,
            .dc_ts1 = dc_ts1,
            .dc_ts2 = dc_ts2,
            .diff_enc = diff_enc,
            .diff_ln_s = diff_ln_s,
            .diff_lin_s = diff_lin_s,
            .diff_blocks = diff_blocks,
            .diff_ln_a = diff_ln_a,
            .diff_dec = diff_dec,
            .conf_ln_s = conf_ln_s,
            .conf_lin_s1 = conf_ls1,
            .conf_lin_s2 = conf_ls2,
            .conf_lower_bins = conf_lo,
            .conf_upper_bins = conf_hi,
            .conf_lin_d = conf_ld,
            .conf_lin_d_raw = conf_ldr,
            .conf_blocks = conf_blocks,
            .conf_pae_ln = conf_pae_ln,
            .conf_lin_pae = conf_lin_pae,
            .conf_plddt_ln = conf_plddt_ln,
            .conf_plddt_w = conf_plddt_w,
        };
    }

    pub fn deinit(self: *Model) void {
        self.input_enc.deinit();
        self.lin_sinit.deinit();
        self.lin_zinit1.deinit();
        self.lin_zinit2.deinit();
        self.lin_relpe.deinit();
        self.lin_token_bond.deinit();
        self.ln_z_cycle.deinit();
        self.lin_z_cycle.deinit();
        self.ln_s_cycle.deinit();
        self.lin_s_cycle.deinit();
        self.msa_lin_m.deinit();
        self.msa_lin_s.deinit();
        for (&self.msa_blocks) |*mb| mb.deinit();
        for (self.trunk_blocks) |*tb| tb.deinit();
        self.allocator.free(self.trunk_blocks);
        self.dc_relpe.deinit();
        self.dc_ln_z.deinit();
        self.dc_lin_z.deinit();
        self.dc_tz1.deinit();
        self.dc_tz2.deinit();
        self.dc_ln_s.deinit();
        self.dc_lin_s.deinit();
        self.allocator.free(self.dc_fw);
        self.allocator.free(self.dc_fb);
        self.dc_ln_n.deinit();
        self.dc_lin_n.deinit();
        self.dc_ts1.deinit();
        self.dc_ts2.deinit();
        self.diff_enc.deinit();
        self.diff_ln_s.deinit();
        self.diff_lin_s.deinit();
        for (self.diff_blocks) |*db| db.deinit();
        self.allocator.free(self.diff_blocks);
        self.diff_ln_a.deinit();
        self.diff_dec.deinit();
        self.conf_ln_s.deinit();
        self.conf_lin_s1.deinit();
        self.conf_lin_s2.deinit();
        self.allocator.free(self.conf_lower_bins);
        self.allocator.free(self.conf_upper_bins);
        self.conf_lin_d.deinit();
        self.conf_lin_d_raw.deinit();
        for (&self.conf_blocks) |*cb| cb.deinit();
        self.conf_pae_ln.deinit();
        self.conf_lin_pae.deinit();
        self.conf_plddt_ln.deinit();
        self.conf_plddt_w.deinit();
    }

    // ---- Shared GPU building blocks ----

    fn runTransition(eng: *gpu.Engine, enc: *const metal.Encoder, x: metal.Buffer, w: *const TransitionW, rows: u32, dim: u32, norm_buf: metal.Buffer, ha: metal.Buffer, hb: metal.Buffer, out_buf: metal.Buffer) void {
        const hid = w.lin_a.out_dim;
        eng.layerNorm(enc, x, w.ln.w, w.ln.b, norm_buf, rows, dim, eps);
        eng.linear(enc, norm_buf, w.lin_a, ha, rows);
        eng.linear(enc, norm_buf, w.lin_b, hb, rows);
        eng.siluMul(enc, ha, hb, ha, rows * hid);
        eng.linear(enc, ha, w.lin_out, out_buf, rows);
        eng.addScaled(enc, x, out_buf, rows * dim, 1.0);
    }

    fn runAdaLn(eng: *gpu.Engine, enc: *const metal.Encoder, a: metal.Buffer, s: metal.Buffer, w: *const AdaLnW, rows: u32, c_a: u32, c_s_d: u32, a_n: metal.Buffer, s_n: metal.Buffer, sc: metal.Buffer, sh: metal.Buffer, out: metal.Buffer) void {
        eng.layerNorm(enc, a, null, null, a_n, rows, c_a, eps);
        eng.layerNorm(enc, s, w.ln_s.w, null, s_n, rows, c_s_d, eps);
        eng.linear(enc, s_n, w.lin_s, sc, rows);
        eng.linear(enc, s_n, w.lin_nb, sh, rows);
        eng.sigmoidFma(enc, sc, a_n, sh, out, rows * c_a);
    }

    const PairScratch = struct {
        zn: metal.Buffer, // [T*T, 256]
        ab: metal.Buffer, // [T*T, 512]
        ab_g: metal.Buffer, // [T*T, 512]
        c_buf: metal.Buffer, // [T*T, 256]
        g_buf: metal.Buffer, // [T*T, 256]
        q: metal.Buffer, // [T*T, 256]
        k: metal.Buffer, // [T*T, 256]
        v: metal.Buffer, // [T*T, 256]
        o: metal.Buffer, // [T*T, 256]
        b_tri: metal.Buffer, // [T*T, 16] (used for 8-head tri_attn & 16-head APB)
        tr_a: metal.Buffer, // [T*T, 1024]
        tr_b: metal.Buffer, // [T*T, 1024]
        s_n: metal.Buffer, // [T, 384]
        s_q: metal.Buffer, // [T, 384]
        s_k: metal.Buffer, // [T, 384]
        s_v: metal.Buffer, // [T, 384]
        s_g: metal.Buffer, // [T, 384]
        s_o: metal.Buffer, // [T, 384]
        st_a: metal.Buffer, // [T, 1536]
        st_b: metal.Buffer, // [T, 1536]

        fn init(eng: *gpu.Engine, T: u32) !PairScratch {
            const tt: usize = @as(usize, T) * T;
            return .{
                .zn = try eng.allocF32(tt * c_z),
                .ab = try eng.allocF32(tt * c_z * 2),
                .ab_g = try eng.allocF32(tt * c_z * 2),
                .c_buf = try eng.allocF32(tt * c_z),
                .g_buf = try eng.allocF32(tt * c_z),
                .q = try eng.allocF32(tt * c_z),
                .k = try eng.allocF32(tt * c_z),
                .v = try eng.allocF32(tt * c_z),
                .o = try eng.allocF32(tt * c_z),
                .b_tri = try eng.allocF32(tt * 16),
                .tr_a = try eng.allocF32(tt * c_z * 4),
                .tr_b = try eng.allocF32(tt * c_z * 4),
                .s_n = try eng.allocF32(@as(usize, T) * c_s),
                .s_q = try eng.allocF32(@as(usize, T) * c_s),
                .s_k = try eng.allocF32(@as(usize, T) * c_s),
                .s_v = try eng.allocF32(@as(usize, T) * c_s),
                .s_g = try eng.allocF32(@as(usize, T) * c_s),
                .s_o = try eng.allocF32(@as(usize, T) * c_s),
                .st_a = try eng.allocF32(@as(usize, T) * c_s * 4),
                .st_b = try eng.allocF32(@as(usize, T) * c_s * 4),
            };
        }
        fn deinit(self: *PairScratch) void {
            self.zn.deinit();
            self.ab.deinit();
            self.ab_g.deinit();
            self.c_buf.deinit();
            self.g_buf.deinit();
            self.q.deinit();
            self.k.deinit();
            self.v.deinit();
            self.o.deinit();
            self.b_tri.deinit();
            self.tr_a.deinit();
            self.tr_b.deinit();
            self.s_n.deinit();
            self.s_q.deinit();
            self.s_k.deinit();
            self.s_v.deinit();
            self.s_g.deinit();
            self.s_o.deinit();
            self.st_a.deinit();
            self.st_b.deinit();
        }
    };

    fn runTriMul(eng: *gpu.Engine, enc: *const metal.Encoder, z: metal.Buffer, w: *const TriMulW, T: u32, outgoing: bool, sc: *const PairScratch) void {
        const tt = T * T;
        eng.layerNorm(enc, z, w.ln_in.w, w.ln_in.b, sc.zn, tt, c_z, eps);
        eng.linear(enc, sc.zn, w.ab_p, sc.ab, tt);
        eng.linear(enc, sc.zn, w.ab_g, sc.ab_g, tt);
        eng.sigmoidMul(enc, sc.ab_g, sc.ab, sc.ab, tt * c_z * 2);
        eng.triMulPacked(enc, sc.ab, sc.c_buf, T, c_z, outgoing);
        eng.layerNorm(enc, sc.c_buf, w.ln_out.w, w.ln_out.b, sc.o, tt, c_z, eps);
        eng.linear(enc, sc.o, w.lin_z, sc.c_buf, tt);
        eng.linear(enc, sc.zn, w.lin_g, sc.g_buf, tt);
        eng.sigmoidMulAdd(enc, z, sc.g_buf, sc.c_buf, tt * c_z);
    }

    fn runTriAttn(eng: *gpu.Engine, enc: *const metal.Encoder, z: metal.Buffer, w: *const TriAttnW, T: u32, starting: bool, sc: *const PairScratch) void {
        const tt = T * T;
        eng.layerNorm(enc, z, w.ln.w, w.ln.b, sc.zn, tt, c_z, eps);
        eng.linear(enc, sc.zn, w.lin_b, sc.b_tri, tt);
        eng.linear(enc, sc.zn, w.lin_q, sc.q, tt);
        eng.linear(enc, sc.zn, w.lin_k, sc.k, tt);
        eng.linear(enc, sc.zn, w.lin_v, sc.v, tt);
        eng.linear(enc, sc.zn, w.lin_g, sc.g_buf, tt);
        eng.triAttn(enc, sc.q, sc.k, sc.v, sc.g_buf, sc.b_tri, sc.o, T, h_tri, d_tri, starting);
        eng.linear(enc, sc.o, w.lin_o, sc.c_buf, tt);
        eng.addScaled(enc, z, sc.c_buf, tt * c_z, 1.0);
    }

    fn runPairformerBlock(eng: *gpu.Engine, enc: *const metal.Encoder, s_opt: ?metal.Buffer, z: metal.Buffer, blk: *const PairformerBlockW, T: u32, sc: *const PairScratch) void {
        const tt = T * T;
        runTriMul(eng, enc, z, &blk.tri_out, T, true, sc);
        runTriMul(eng, enc, z, &blk.tri_in, T, false, sc);
        runTriAttn(eng, enc, z, &blk.tri_att_s, T, true, sc);
        runTriAttn(eng, enc, z, &blk.tri_att_e, T, false, sc);
        runTransition(eng, enc, z, &blk.pair_trans, tt, c_z, sc.zn, sc.tr_a, sc.tr_b, sc.c_buf);

        if (s_opt) |s| {
            const apb = &blk.apb.?;
            eng.layerNorm(enc, s, apb.ln_a.w, apb.ln_a.b, sc.s_n, T, c_s, eps);
            eng.layerNorm(enc, z, apb.ln_z.w, apb.ln_z.b, sc.zn, tt, c_z, eps);
            eng.linear(enc, sc.zn, apb.lin_z, sc.b_tri, tt);
            eng.linear(enc, sc.s_n, apb.lin_q, sc.s_q, T);
            eng.linear(enc, sc.s_n, apb.lin_k, sc.s_k, T);
            eng.linear(enc, sc.s_n, apb.lin_v, sc.s_v, T);
            eng.linear(enc, sc.s_n, apb.lin_g, sc.s_g, T);
            eng.sdpaPairBiasGated(enc, sc.s_q, sc.s_k, sc.s_v, sc.s_g, sc.b_tri, sc.s_o, T, h_apb_trunk, d_apb_trunk, h_apb_trunk, 0);
            eng.linear(enc, sc.s_o, apb.lin_o, sc.s_n, T);
            eng.addScaled(enc, s, sc.s_n, T * c_s, 1.0);
            runTransition(eng, enc, s, &blk.single_trans.?, T, c_s, sc.s_n, sc.st_a, sc.st_b, sc.s_o);
        }
    }

    const AtomScratch = struct {
        a_n: metal.Buffer, // [N_pad, 128]
        s_n: metal.Buffer, // [N_pad, 128]
        sc: metal.Buffer, // [N_pad, 128]
        sh: metal.Buffer, // [N_pad, 128]
        q_norm: metal.Buffer, // [N_pad, 128]
        kv_norm: metal.Buffer, // [N_pad, 128]
        q_p: metal.Buffer, // [N_pad, 128]
        k_p: metal.Buffer, // [N_pad, 128]
        v_p: metal.Buffer, // [N_pad, 128]
        g_p: metal.Buffer, // [N_pad, 128]
        o_p: metal.Buffer, // [N_pad, 128]
        ff1: metal.Buffer, // [N_pad, 256]
        ff2: metal.Buffer, // [N_pad, 256]

        fn init(eng: *gpu.Engine, N_pad: u32) !AtomScratch {
            const n: usize = N_pad;
            return .{
                .a_n = try eng.allocF32(n * c_atom),
                .s_n = try eng.allocF32(n * c_atom),
                .sc = try eng.allocF32(n * c_atom),
                .sh = try eng.allocF32(n * c_atom),
                .q_norm = try eng.allocF32(n * c_atom),
                .kv_norm = try eng.allocF32(n * c_atom),
                .q_p = try eng.allocF32(n * c_atom),
                .k_p = try eng.allocF32(n * c_atom),
                .v_p = try eng.allocF32(n * c_atom),
                .g_p = try eng.allocF32(n * c_atom),
                .o_p = try eng.allocF32(n * c_atom),
                .ff1 = try eng.allocF32(n * c_atom * 2),
                .ff2 = try eng.allocF32(n * c_atom * 2),
            };
        }
        fn deinit(self: *AtomScratch) void {
            self.a_n.deinit();
            self.s_n.deinit();
            self.sc.deinit();
            self.sh.deinit();
            self.q_norm.deinit();
            self.kv_norm.deinit();
            self.q_p.deinit();
            self.k_p.deinit();
            self.v_p.deinit();
            self.g_p.deinit();
            self.o_p.deinit();
            self.ff1.deinit();
            self.ff2.deinit();
        }
    };

    fn runAtomTransformer(
        eng: *gpu.Engine,
        enc: *const metal.Encoder,
        q: metal.Buffer,
        c: metal.Buffer,
        biases: *const [n_atom_blocks]metal.Buffer,
        atom_mask: metal.Buffer,
        blocks: *const [n_atom_blocks]DiffBlockW,
        N_pad: u32,
        asc: *const AtomScratch,
    ) void {
        for (0..n_atom_blocks) |b| {
            const apb = &blocks[b].apb;
            // Chained AdaLN: q_norm = adaln_a(q, c), kv_norm = adaln_kv(q_norm, c)
            runAdaLn(eng, enc, q, c, &apb.adaln_a, N_pad, c_atom, c_atom, asc.a_n, asc.s_n, asc.sc, asc.sh, asc.q_norm);
            runAdaLn(eng, enc, asc.q_norm, c, &apb.adaln_kv.?, N_pad, c_atom, c_atom, asc.a_n, asc.s_n, asc.sc, asc.sh, asc.kv_norm);

            eng.linear(enc, asc.q_norm, apb.lin_q, asc.q_p, N_pad);
            eng.linear(enc, asc.kv_norm, apb.lin_k, asc.k_p, N_pad);
            eng.linear(enc, asc.kv_norm, apb.lin_v, asc.v_p, N_pad);
            eng.linear(enc, asc.q_norm, apb.lin_g, asc.g_p, N_pad);
            eng.atomWindowSdpa(enc, asc.q_p, asc.k_p, asc.v_p, asc.g_p, biases[b], atom_mask, asc.o_p, N_pad, h_atom, d_atom, h_atom, 0);
            eng.linear(enc, asc.o_p, apb.lin_o, asc.a_n, N_pad);
            eng.linear(enc, c, apb.lin_a_last, asc.sc, N_pad);
            eng.sigmoidMulAdd(enc, q, asc.sc, asc.a_n, N_pad * c_atom);

            const tr = &blocks[b].trans;
            runAdaLn(eng, enc, q, c, &tr.adaln, N_pad, c_atom, c_atom, asc.a_n, asc.s_n, asc.sc, asc.sh, asc.q_norm);
            eng.linear(enc, asc.q_norm, tr.lin_a1, asc.ff1, N_pad);
            eng.linear(enc, asc.q_norm, tr.lin_a2, asc.ff2, N_pad);
            eng.siluMul(enc, asc.ff1, asc.ff2, asc.ff1, N_pad * c_atom * 2);
            eng.linear(enc, asc.ff1, tr.lin_b, asc.a_n, N_pad);
            eng.linear(enc, c, tr.lin_s, asc.sc, N_pad);
            eng.sigmoidMulAdd(enc, q, asc.sc, asc.a_n, N_pad * c_atom);
        }
    }

    fn buildAtomPairAndCond(
        eng: *gpu.Engine,
        inp: *const Px2Input,
        w: *const AtomEncW,
        s_trunk_opt: ?metal.Buffer,
        pair_z_opt: ?metal.Buffer,
        c_l: metal.Buffer,
        p_lm: metal.Buffer,
    ) !void {
        const T = inp.n_tokens;
        const N_pad = inp.n_atoms_pad;
        const np = N_pad * w_k;

        const tmp_c = try eng.allocF32(@as(usize, N_pad) * c_atom);
        defer tmp_c.deinit();
        const c_q = try eng.allocF32(@as(usize, N_pad) * c_atompair);
        defer c_q.deinit();
        const c_k = try eng.allocF32(@as(usize, N_pad) * c_atompair);
        defer c_k.deinit();
        const p_h1 = try eng.allocF32(@as(usize, np) * c_atompair);
        defer p_h1.deinit();
        const p_h2 = try eng.allocF32(@as(usize, np) * c_atompair);
        defer p_h2.deinit();

        var z_n_opt: ?metal.Buffer = null;
        defer if (z_n_opt) |zb| zb.deinit();
        var z_p_opt: ?metal.Buffer = null;
        defer if (z_p_opt) |zb| zb.deinit();
        var s_n_opt: ?metal.Buffer = null;
        defer if (s_n_opt) |sb| sb.deinit();
        var s_p_opt: ?metal.Buffer = null;
        defer if (s_p_opt) |sb| sb.deinit();

        @memset(tmp_c.slice(f32), 0);
        @memset(p_h1.slice(f32), 0);

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        // c_l = (ref_pos_proj + ref_charge_proj + f_proj) * ref_mask
        eng.linear(&enc, inp.ref_pos, w.lin_ref_pos, c_l, N_pad);
        eng.linear(&enc, inp.ref_charge_asinh, w.lin_ref_charge, tmp_c, N_pad);
        eng.addScaled(&enc, c_l, tmp_c, N_pad * c_atom, 1.0);
        eng.linear(&enc, inp.ref_f, w.lin_f, tmp_c, N_pad);
        eng.addScaled(&enc, c_l, tmp_c, N_pad * c_atom, 1.0);

        // p_lm base
        eng.px2AtomPairInit(&enc, inp.ref_pos, inp.atom_mask, inp.atom_uid, w.w_d, w.w_invd, w.w_v, p_lm, N_pad, c_atompair);

        if (s_trunk_opt != null and pair_z_opt != null) {
            const tt = T * T;
            const z_n = try eng.allocF32(@as(usize, tt) * c_z);
            z_n_opt = z_n;
            const z_p = try eng.allocF32(@as(usize, tt) * c_atompair);
            z_p_opt = z_p;
            eng.layerNorm(&enc, pair_z_opt.?, w.ln_z.?.w, null, z_n, tt, c_z, eps);
            eng.linear(&enc, z_n, w.lin_z.?, z_p, tt);

            const s_n = try eng.allocF32(@as(usize, T) * c_s);
            s_n_opt = s_n;
            const s_p = try eng.allocF32(@as(usize, T) * c_atom);
            s_p_opt = s_p;
            eng.layerNorm(&enc, s_trunk_opt.?, w.ln_s.?.w, null, s_n, T, c_s, eps);
            eng.linear(&enc, s_n, w.lin_s.?, s_p, T);
            eng.gatherAddMasked(&enc, c_l, s_p, inp.atom_to_token, inp.atom_mask, N_pad, c_atom);
        }

        // p_lm += cl(relu(c_q)) + cm(relu(c_k)) (+ z_p)
        // Note: copy c_l -> tmp_c via copyCols (don't add onto dirty tmp_c!)
        eng.copyCols(&enc, c_l, tmp_c, N_pad, c_atom, c_atom, 0, c_atom, 0);
        eng.reluInplace(&enc, tmp_c, N_pad * c_atom);
        eng.linear(&enc, tmp_c, w.lin_cl, c_q, N_pad);
        eng.linear(&enc, tmp_c, w.lin_cm, c_k, N_pad);
        eng.atomPairAdd(&enc, p_lm, c_q, c_k, z_p_opt, inp.atom_to_token, inp.atom_mask, N_pad, T, c_atompair);

        // small_mlp: p_lm += L5(relu(L3(relu(L1(relu(p_lm))))))
        eng.copyCols(&enc, p_lm, p_h1, np, c_atompair, c_atompair, 0, c_atompair, 0);
        eng.reluInplace(&enc, p_h1, np * c_atompair);
        eng.linear(&enc, p_h1, w.mlp1, p_h2, np);
        eng.reluInplace(&enc, p_h2, np * c_atompair);
        eng.linear(&enc, p_h2, w.mlp3, p_h1, np);
        eng.reluInplace(&enc, p_h1, np * c_atompair);
        eng.linear(&enc, p_h1, w.mlp5, p_h2, np);
        eng.addScaled(&enc, p_lm, p_h2, np * c_atompair, 1.0);

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);
    }

    // ---- Stage 1: InputFeatureEmbedder + Trunk (MSA + 48-block PairformerStack) ----

    pub fn runTrunk(self: *const Model, eng: *gpu.Engine, inp: *const Px2Input, recycles: u32) !TrunkOut {
        const T = inp.n_tokens;
        const tt = T * T;
        const N_pad = inp.n_atoms_pad;
        const S = inp.n_msa;
        const n_cycles = recycles + 1;

        const s_inputs = try eng.allocF32(@as(usize, T) * c_s_inputs);
        errdefer s_inputs.deinit();
        const s_init = try eng.allocF32(@as(usize, T) * c_s);
        defer s_init.deinit();
        const z_init = try eng.allocF32(@as(usize, tt) * c_z);
        defer z_init.deinit();
        const s = try eng.allocF32(@as(usize, T) * c_s);
        errdefer s.deinit();
        const z = try eng.allocF32(@as(usize, tt) * c_z);
        errdefer z.deinit();
        @memset(s.slice(f32), 0);
        @memset(z.slice(f32), 0);

        // 1. InputFeatureEmbedder
        {
            const c_l = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer c_l.deinit();
            const q_l = try eng.allocF32(@as(usize, N_pad) * c_atom);
            defer q_l.deinit();
            const p_lm = try eng.allocF32(@as(usize, N_pad) * w_k * c_atompair);
            defer p_lm.deinit();
            const p_ln = try eng.allocF32(@as(usize, N_pad) * w_k * c_atompair);
            defer p_ln.deinit();
            var biases: [n_atom_blocks]metal.Buffer = undefined;
            for (0..n_atom_blocks) |b| biases[b] = try eng.allocF32(@as(usize, N_pad) * w_k * h_atom);
            defer for (biases) |b| b.deinit();
            var asc = try AtomScratch.init(eng, N_pad);
            defer asc.deinit();
            const q_tok = try eng.allocF32(@as(usize, N_pad) * c_s);
            defer q_tok.deinit();
            const a_tok = try eng.allocF32(@as(usize, T) * c_s);
            defer a_tok.deinit();
            const z1 = try eng.allocF32(@as(usize, T) * c_z);
            defer z1.deinit();
            const z2 = try eng.allocF32(@as(usize, T) * c_z);
            defer z2.deinit();
            const tb_p = try eng.allocF32(@as(usize, tt) * c_z);
            defer tb_p.deinit();

            try buildAtomPairAndCond(eng, inp, &self.input_enc, null, null, c_l, p_lm);
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            for (0..n_atom_blocks) |b| {
                const apb = &self.input_enc.blocks[b].apb;
                eng.layerNorm(&enc, p_lm, apb.ln_z.w, null, p_ln, N_pad * w_k, c_atompair, eps);
                eng.linear(&enc, p_ln, apb.lin_z, biases[b], N_pad * w_k);
            }
            eng.copyCols(&enc, c_l, q_l, N_pad, c_atom, c_atom, 0, c_atom, 0);
            runAtomTransformer(eng, &enc, q_l, c_l, &biases, inp.atom_mask, &self.input_enc.blocks, N_pad, &asc);

            eng.linear(&enc, q_l, self.input_enc.lin_q, q_tok, N_pad);
            eng.reluInplace(&enc, q_tok, N_pad * c_s);
            eng.poolTokens(&enc, q_tok, inp.pool_idx, inp.pool_w, a_tok, T, max_tokatoms, c_s);
            eng.copyCols(&enc, a_tok, s_inputs, T, c_s, c_s, 0, c_s_inputs, 0);
            eng.copyCols(&enc, inp.tok_tail, s_inputs, T, 65, 65, 0, c_s_inputs, c_s);

            eng.linear(&enc, s_inputs, self.lin_sinit, s_init, T);
            eng.linear(&enc, s_init, self.lin_zinit1, z1, T);
            eng.linear(&enc, s_init, self.lin_zinit2, z2, T);
            eng.linear(&enc, inp.relp, self.lin_relpe, z_init, tt);
            eng.pairOuterAddPair(&enc, z_init, z1, z2, T, c_z);
            eng.linear(&enc, inp.token_bonds, self.lin_token_bond, tb_p, tt);
            eng.addScaled(&enc, z_init, tb_p, tt * c_z, 1.0);

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // 2. Recycling loop
        var sc = try PairScratch.init(eng, T);
        defer sc.deinit();
        const m_buf = try eng.allocF32(@as(usize, S) * T * c_m);
        defer m_buf.deinit();
        const m_n = try eng.allocF32(@as(usize, S) * T * c_m);
        defer m_n.deinit();
        const m_s_proj = try eng.allocF32(@as(usize, T) * c_m);
        defer m_s_proj.deinit();
        const opm_a = try eng.allocF32(@as(usize, S) * T * 32);
        defer opm_a.deinit();
        const opm_b = try eng.allocF32(@as(usize, S) * T * 32);
        defer opm_b.deinit();
        const opm_raw = try eng.allocF32(@as(usize, tt) * 1024);
        defer opm_raw.deinit();
        const opm_norm = try eng.allocF32(tt);
        defer opm_norm.deinit();
        const m_v = try eng.allocF32(@as(usize, S) * T * 64);
        defer m_v.deinit();
        const m_g = try eng.allocF32(@as(usize, S) * T * 64);
        defer m_g.deinit();
        const m_o = try eng.allocF32(@as(usize, S) * T * 64);
        defer m_o.deinit();
        const m_tr_a = try eng.allocF32(@as(usize, S) * T * c_m * 4);
        defer m_tr_a.deinit();
        const m_tr_b = try eng.allocF32(@as(usize, S) * T * c_m * 4);
        defer m_tr_b.deinit();
        const m_out = try eng.allocF32(@as(usize, S) * T * c_m);
        defer m_out.deinit();

        for (0..n_cycles) |_| {
            // Recycle z + MSA module
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                eng.layerNorm(&enc, z, self.ln_z_cycle.w, self.ln_z_cycle.b, sc.zn, tt, c_z, eps);
                eng.linear(&enc, sc.zn, self.lin_z_cycle, z, tt);
                eng.addScaled(&enc, z, z_init, tt * c_z, 1.0);

                // MSA module
                eng.linear(&enc, inp.msa_feat, self.msa_lin_m, m_buf, S * T);
                eng.linear(&enc, s_inputs, self.msa_lin_s, m_s_proj, T);
                eng.addBroadcastRows(&enc, m_buf, m_s_proj, S * T, c_m, T);

                for (0..n_msa_blocks) |b| {
                    const mb = &self.msa_blocks[b];
                    eng.layerNorm(&enc, m_buf, mb.opm.ln.w, mb.opm.ln.b, m_n, S * T, c_m, eps);
                    eng.linear(&enc, m_n, mb.opm.lin1, opm_a, S * T);
                    eng.linear(&enc, m_n, mb.opm.lin2, opm_b, S * T);
                    eng.af2OpmRaw(&enc, opm_a, opm_b, inp.msa_mask, opm_raw, opm_norm, S, T, 32);
                    eng.linear(&enc, opm_raw, mb.opm.lin_out, sc.c_buf, tt);
                    eng.af2DivAddPair(&enc, z, sc.c_buf, opm_norm, T, c_z);

                    if (mb.msa_stack) |*ms| {
                        eng.layerNorm(&enc, m_buf, ms.ln_m.w, ms.ln_m.b, m_n, S * T, c_m, eps);
                        eng.linear(&enc, m_n, ms.lin_mv, m_v, S * T);
                        eng.linear(&enc, m_n, ms.lin_mg, m_g, S * T);
                        eng.layerNorm(&enc, z, ms.ln_z.w, ms.ln_z.b, sc.zn, tt, c_z, eps);
                        eng.linear(&enc, sc.zn, ms.lin_z, sc.b_tri, tt);
                        eng.pairSoftmaxJ(&enc, sc.b_tri, T, 8);
                        eng.msaPairAvg(&enc, m_v, m_g, sc.b_tri, m_o, S, T, 8, 8);
                        eng.linear(&enc, m_o, ms.lin_out, m_out, S * T);
                        eng.addScaled(&enc, m_buf, m_out, S * T * c_m, 1.0);
                        runTransition(eng, &enc, m_buf, &ms.trans_m, S * T, c_m, m_n, m_tr_a, m_tr_b, m_out);
                    }
                    runPairformerBlock(eng, &enc, null, z, &mb.pair_stack, T, &sc);
                }

                // Recycle s
                eng.layerNorm(&enc, s, self.ln_s_cycle.w, self.ln_s_cycle.b, sc.s_n, T, c_s, eps);
                eng.linear(&enc, sc.s_n, self.lin_s_cycle, s, T);
                eng.addScaled(&enc, s, s_init, T * c_s, 1.0);

                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }

            // 48 Pairformer blocks in batches of 8 to keep command buffers responsive
            var b: usize = 0;
            while (b < n_trunk_blocks) : (b += 8) {
                const end_b = @min(b + 8, n_trunk_blocks);
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                for (b..end_b) |bi| {
                    runPairformerBlock(eng, &enc, s, z, &self.trunk_blocks[bi], T, &sc);
                }
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
        }

        return .{ .s_inputs = s_inputs, .s_trunk = s, .z_trunk = z };
    }

    // ---- Stage 2: Prepare Diffusion invariant tensors ----

    pub fn prepareDiffusion(self: *const Model, eng: *gpu.Engine, inp: *const Px2Input, trunk: *const TrunkOut) !DiffPrep {
        const T = inp.n_tokens;
        const tt = T * T;
        const N_pad = inp.n_atoms_pad;
        const np = N_pad * w_k;

        const pair_z = try eng.allocF32(@as(usize, tt) * c_z);
        errdefer pair_z.deinit();
        const single_s_base = try eng.allocF32(@as(usize, T) * c_s);
        errdefer single_s_base.deinit();
        const c_l = try eng.allocF32(@as(usize, N_pad) * c_atom);
        errdefer c_l.deinit();
        const p_lm = try eng.allocF32(@as(usize, np) * c_atompair);
        errdefer p_lm.deinit();

        var enc_bias: [n_atom_blocks]metal.Buffer = undefined;
        var dec_bias: [n_atom_blocks]metal.Buffer = undefined;
        var diff_bias: [n_diff_blocks]metal.Buffer = undefined;
        for (0..n_atom_blocks) |i| {
            enc_bias[i] = try eng.allocF32(@as(usize, np) * h_atom);
            dec_bias[i] = try eng.allocF32(@as(usize, np) * h_atom);
        }
        for (0..n_diff_blocks) |i| diff_bias[i] = try eng.allocF32(@as(usize, tt) * h_apb_diff);

        const relpe_z = try eng.allocF32(@as(usize, tt) * c_z);
        defer relpe_z.deinit();
        const z_cat = try eng.allocF32(@as(usize, tt) * c_z * 2);
        defer z_cat.deinit();
        const z_cat_n = try eng.allocF32(@as(usize, tt) * c_z * 2);
        defer z_cat_n.deinit();
        const zn = try eng.allocF32(@as(usize, tt) * c_z);
        defer zn.deinit();
        const za = try eng.allocF32(@as(usize, tt) * c_z * 2);
        defer za.deinit();
        const zb = try eng.allocF32(@as(usize, tt) * c_z * 2);
        defer zb.deinit();
        const zo = try eng.allocF32(@as(usize, tt) * c_z);
        defer zo.deinit();
        const s_cat = try eng.allocF32(@as(usize, T) * (c_s + c_s_inputs));
        defer s_cat.deinit();
        const s_cat_n = try eng.allocF32(@as(usize, T) * (c_s + c_s_inputs));
        defer s_cat_n.deinit();
        const p_ln = try eng.allocF32(@as(usize, np) * c_atompair);
        defer p_ln.deinit();

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        // pair_z = lin_z(ln_z([z_trunk | relpe])) + tz1 + tz2
        eng.linear(&enc, inp.relp, self.dc_relpe, relpe_z, tt);
        eng.copyCols(&enc, trunk.z_trunk, z_cat, tt, c_z, c_z, 0, c_z * 2, 0);
        eng.copyCols(&enc, relpe_z, z_cat, tt, c_z, c_z, 0, c_z * 2, c_z);
        eng.layerNorm(&enc, z_cat, self.dc_ln_z.w, null, z_cat_n, tt, c_z * 2, eps);
        eng.linear(&enc, z_cat_n, self.dc_lin_z, pair_z, tt);
        runTransition(eng, &enc, pair_z, &self.dc_tz1, tt, c_z, zn, za, zb, zo);
        runTransition(eng, &enc, pair_z, &self.dc_tz2, tt, c_z, zn, za, zb, zo);

        // single_s_base = lin_s(ln_s([s_trunk | s_inputs]))
        eng.copyCols(&enc, trunk.s_trunk, s_cat, T, c_s, c_s, 0, c_s + c_s_inputs, 0);
        eng.copyCols(&enc, trunk.s_inputs, s_cat, T, c_s_inputs, c_s_inputs, 0, c_s + c_s_inputs, c_s);
        eng.layerNorm(&enc, s_cat, self.dc_ln_s.w, null, s_cat_n, T, c_s + c_s_inputs, eps);
        eng.linear(&enc, s_cat_n, self.dc_lin_s, single_s_base, T);

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        // Invariant atom encoder conditioning c_l, p_lm and all atom/diffusion biases
        try buildAtomPairAndCond(eng, inp, &self.diff_enc, trunk.s_trunk, pair_z, c_l, p_lm);
        const cb2 = try eng.dev.commandBuffer(&eng.diag);
        const enc2 = try cb2.encoder(&eng.diag);
        for (0..n_atom_blocks) |i| {
            eng.layerNorm(&enc2, p_lm, self.diff_enc.blocks[i].apb.ln_z.w, null, p_ln, np, c_atompair, eps);
            eng.linear(&enc2, p_ln, self.diff_enc.blocks[i].apb.lin_z, enc_bias[i], np);
            eng.layerNorm(&enc2, p_lm, self.diff_dec.blocks[i].apb.ln_z.w, null, p_ln, np, c_atompair, eps);
            eng.linear(&enc2, p_ln, self.diff_dec.blocks[i].apb.lin_z, dec_bias[i], np);
        }
        for (0..n_diff_blocks) |i| {
            eng.layerNorm(&enc2, pair_z, self.diff_blocks[i].apb.ln_z.w, null, zn, tt, c_z, eps);
            eng.linear(&enc2, zn, self.diff_blocks[i].apb.lin_z, diff_bias[i], tt);
        }

        enc2.end();
        cb2.commit();
        try cb2.wait(&eng.diag);

        return .{
            .pair_z = pair_z,
            .single_s_base = single_s_base,
            .c_l = c_l,
            .p_lm = p_lm,
            .enc_bias = enc_bias,
            .dec_bias = dec_bias,
            .diff_bias = diff_bias,
        };
    }

    // ---- Stage 3: Single denoising step & Karras EDM sampler ----

    const DiffScratch = struct {
        r_noisy: metal.Buffer, // [N_pad, 3]
        r_upd: metal.Buffer, // [N_pad, 3]
        noise_n: metal.Buffer, // [256]
        noise_ln: metal.Buffer, // [256]
        noise_s: metal.Buffer, // [384]
        single_s: metal.Buffer, // [T, 384]
        s_n: metal.Buffer, // [T, 384]
        s_ha: metal.Buffer, // [T, 768]
        s_hb: metal.Buffer, // [T, 768]
        s_o: metal.Buffer, // [T, 384]
        q_l: metal.Buffer, // [N_pad, 128]
        q_skip: metal.Buffer, // [N_pad, 128]
        q_tok: metal.Buffer, // [N_pad, 768]
        a_tok: metal.Buffer, // [T, 768]
        a_n: metal.Buffer, // [T, 768]
        a_sc: metal.Buffer, // [T, 768]
        a_sh: metal.Buffer, // [T, 768]
        a_mod: metal.Buffer, // [T, 768]
        q_p: metal.Buffer, // [T, 768]
        k_p: metal.Buffer, // [T, 768]
        v_p: metal.Buffer, // [T, 768]
        g_p: metal.Buffer, // [T, 768]
        o_p: metal.Buffer, // [T, 768]
        ff1: metal.Buffer, // [T, 1536]
        ff2: metal.Buffer, // [T, 1536]
        tok_to_atom: metal.Buffer, // [T, 128]
        asc: AtomScratch,
        cuda_graph: metal.CudaGraphSlot = .{},

        fn init(eng: *gpu.Engine, T: u32, N_pad: u32) !DiffScratch {
            return .{
                .r_noisy = try eng.allocF32(@as(usize, N_pad) * 3),
                .r_upd = try eng.allocF32(@as(usize, N_pad) * 3),
                .noise_n = try eng.allocF32(c_noise),
                .noise_ln = try eng.allocF32(c_noise),
                .noise_s = try eng.allocF32(c_s),
                .single_s = try eng.allocF32(@as(usize, T) * c_s),
                .s_n = try eng.allocF32(@as(usize, T) * c_s),
                .s_ha = try eng.allocF32(@as(usize, T) * c_s * 2),
                .s_hb = try eng.allocF32(@as(usize, T) * c_s * 2),
                .s_o = try eng.allocF32(@as(usize, T) * c_s),
                .q_l = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .q_skip = try eng.allocF32(@as(usize, N_pad) * c_atom),
                .q_tok = try eng.allocF32(@as(usize, N_pad) * c_token),
                .a_tok = try eng.allocF32(@as(usize, T) * c_token),
                .a_n = try eng.allocF32(@as(usize, T) * c_token),
                .a_sc = try eng.allocF32(@as(usize, T) * c_token),
                .a_sh = try eng.allocF32(@as(usize, T) * c_token),
                .a_mod = try eng.allocF32(@as(usize, T) * c_token),
                .q_p = try eng.allocF32(@as(usize, T) * c_token),
                .k_p = try eng.allocF32(@as(usize, T) * c_token),
                .v_p = try eng.allocF32(@as(usize, T) * c_token),
                .g_p = try eng.allocF32(@as(usize, T) * c_token),
                .o_p = try eng.allocF32(@as(usize, T) * c_token),
                .ff1 = try eng.allocF32(@as(usize, T) * c_token * 2),
                .ff2 = try eng.allocF32(@as(usize, T) * c_token * 2),
                .tok_to_atom = try eng.allocF32(@as(usize, T) * c_atom),
                .asc = try AtomScratch.init(eng, N_pad),
            };
        }
        fn deinit(self: *DiffScratch) void {
            self.r_noisy.deinit();
            self.r_upd.deinit();
            self.noise_n.deinit();
            self.noise_ln.deinit();
            self.noise_s.deinit();
            self.single_s.deinit();
            self.s_n.deinit();
            self.s_ha.deinit();
            self.s_hb.deinit();
            self.s_o.deinit();
            self.q_l.deinit();
            self.q_skip.deinit();
            self.q_tok.deinit();
            self.a_tok.deinit();
            self.a_n.deinit();
            self.a_sc.deinit();
            self.a_sh.deinit();
            self.a_mod.deinit();
            self.q_p.deinit();
            self.k_p.deinit();
            self.v_p.deinit();
            self.g_p.deinit();
            self.o_p.deinit();
            self.ff1.deinit();
            self.ff2.deinit();
            self.tok_to_atom.deinit();
            self.asc.deinit();
            self.cuda_graph.deinit();
        }
    };

    fn encodeDenoiseStep(
        self: *const Model,
        eng: *gpu.Engine,
        enc: *const metal.Encoder,
        inp: *const Px2Input,
        prep: *const DiffPrep,
        dsc: *const DiffScratch,
    ) void {
        const T = inp.n_tokens;
        const N_pad = inp.n_atoms_pad;

        // Single conditioning: single_s = single_s_base + noise_s + ts1 + ts2
        eng.layerNorm(enc, dsc.noise_n, self.dc_ln_n.w, null, dsc.noise_ln, 1, c_noise, eps);
        eng.linear(enc, dsc.noise_ln, self.dc_lin_n, dsc.noise_s, 1);
        eng.copyCols(enc, prep.single_s_base, dsc.single_s, T, c_s, c_s, 0, c_s, 0);
        eng.addBroadcastRows(enc, dsc.single_s, dsc.noise_s, T, c_s, 1);
        runTransition(eng, enc, dsc.single_s, &self.dc_ts1, T, c_s, dsc.s_n, dsc.s_ha, dsc.s_hb, dsc.s_o);
        runTransition(eng, enc, dsc.single_s, &self.dc_ts2, T, c_s, dsc.s_n, dsc.s_ha, dsc.s_hb, dsc.s_o);

        // AtomAttentionEncoder (has_coords=true): q_l = c_l + lin_r(r_noisy) -> 3-block AtomTransformer -> pool
        eng.linear(enc, dsc.r_noisy, self.diff_enc.lin_r.?, dsc.q_l, N_pad);
        eng.addScaled(enc, dsc.q_l, prep.c_l, N_pad * c_atom, 1.0);
        runAtomTransformer(eng, enc, dsc.q_l, prep.c_l, &prep.enc_bias, inp.atom_mask, &self.diff_enc.blocks, N_pad, &dsc.asc);

        // Save q_skip for decoder
        eng.copyCols(enc, dsc.q_l, dsc.q_skip, N_pad, c_atom, c_atom, 0, c_atom, 0);

        eng.linear(enc, dsc.q_l, self.diff_enc.lin_q, dsc.q_tok, N_pad);
        eng.reluInplace(enc, dsc.q_tok, N_pad * c_token);
        eng.poolTokens(enc, dsc.q_tok, inp.pool_idx, inp.pool_w, dsc.a_tok, T, max_tokatoms, c_token);

        // a_token += linear_no_bias_s(layernorm_s(single_s))
        eng.layerNorm(enc, dsc.single_s, self.diff_ln_s.w, null, dsc.s_n, T, c_s, eps);
        eng.linear(enc, dsc.s_n, self.diff_lin_s, dsc.a_n, T);
        eng.addScaled(enc, dsc.a_tok, dsc.a_n, T * c_token, 1.0);

        // 24-block DiffusionTransformer
        for (0..n_diff_blocks) |b| {
            const apb = &self.diff_blocks[b].apb;
            runAdaLn(eng, enc, dsc.a_tok, dsc.single_s, &apb.adaln_a, T, c_token, c_s, dsc.a_n, dsc.s_n, dsc.a_sc, dsc.a_sh, dsc.a_mod);
            eng.linear(enc, dsc.a_mod, apb.lin_q, dsc.q_p, T);
            eng.linear(enc, dsc.a_mod, apb.lin_k, dsc.k_p, T);
            eng.linear(enc, dsc.a_mod, apb.lin_v, dsc.v_p, T);
            eng.linear(enc, dsc.a_mod, apb.lin_g, dsc.g_p, T);
            eng.sdpaPairBiasGated(enc, dsc.q_p, dsc.k_p, dsc.v_p, dsc.g_p, prep.diff_bias[b], dsc.o_p, T, h_apb_diff, d_apb_diff, h_apb_diff, 0);
            eng.linear(enc, dsc.o_p, apb.lin_o, dsc.a_n, T);
            eng.linear(enc, dsc.single_s, apb.lin_a_last, dsc.a_sc, T);
            eng.sigmoidMulAdd(enc, dsc.a_tok, dsc.a_sc, dsc.a_n, T * c_token);

            const tr = &self.diff_blocks[b].trans;
            runAdaLn(eng, enc, dsc.a_tok, dsc.single_s, &tr.adaln, T, c_token, c_s, dsc.a_n, dsc.s_n, dsc.a_sc, dsc.a_sh, dsc.a_mod);
            eng.linear(enc, dsc.a_mod, tr.lin_a1, dsc.ff1, T);
            eng.linear(enc, dsc.a_mod, tr.lin_a2, dsc.ff2, T);
            eng.siluMul(enc, dsc.ff1, dsc.ff2, dsc.ff1, T * c_token * 2);
            eng.linear(enc, dsc.ff1, tr.lin_b, dsc.a_n, T);
            eng.linear(enc, dsc.single_s, tr.lin_s, dsc.a_sc, T);
            eng.sigmoidMulAdd(enc, dsc.a_tok, dsc.a_sc, dsc.a_n, T * c_token);
        }

        // a_token = layernorm_a(a_token)
        eng.layerNorm(enc, dsc.a_tok, self.diff_ln_a.w, null, dsc.a_n, T, c_token, eps);

        // AtomAttentionDecoder: q = q_skip + broadcast(lin_a(a_token)) -> 3-block AtomTransformer -> lin_out(ln_q(q))
        eng.linear(enc, dsc.a_n, self.diff_dec.lin_a, dsc.tok_to_atom, T);
        eng.gatherAddMasked(enc, dsc.q_skip, dsc.tok_to_atom, inp.atom_to_token, inp.atom_mask, N_pad, c_atom);
        runAtomTransformer(eng, enc, dsc.q_skip, prep.c_l, &prep.dec_bias, inp.atom_mask, &self.diff_dec.blocks, N_pad, &dsc.asc);
        eng.layerNorm(enc, dsc.q_skip, self.diff_dec.ln_q.w, null, dsc.asc.a_n, N_pad, c_atom, eps);
        eng.linear(enc, dsc.asc.a_n, self.diff_dec.lin_out, dsc.r_upd, N_pad);
    }

    fn denoiseStep(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Px2Input,
        prep: *const DiffPrep,
        x_noisy: []const f32,
        t_hat: f32,
        x_denoised: []f32,
        dsc: *DiffScratch,
    ) !void {
        const N_real: usize = inp.n_atoms_real;

        const c_in: f32 = 1.0 / @sqrt(sigma_data * sigma_data + t_hat * t_hat);
        const rn = dsc.r_noisy.slice(f32);
        @memset(rn, 0);
        for (0..N_real * 3) |i| rn[i] = x_noisy[i] * c_in;

        const t_log: f32 = @log(t_hat / sigma_data) * 0.25;
        const nn = dsc.noise_n.slice(f32);
        for (0..c_noise) |i| {
            nn[i] = @cos(2.0 * std.math.pi * (t_log * self.dc_fw[i] + self.dc_fb[i]));
        }

        if (dsc.cuda_graph.graph) |g| {
            dsc.r_noisy.flushHostToDevice();
            dsc.noise_n.flushHostToDevice();
            try g.launch(&eng.diag);
            dsc.r_upd.markDeviceDirty();
            try eng.dev.syncCuda(&eng.diag);
        } else {
            const do_capture = eng.dev.hasCudaGraphs() and !dsc.cuda_graph.failed and dsc.cuda_graph.steps == 1;
            if (do_capture) {
                dsc.r_noisy.flushHostToDevice();
                dsc.noise_n.flushHostToDevice();
            }
            const capturing = if (do_capture) eng.dev.beginCudaGraphCapture(&eng.diag) else false;
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            self.encodeDenoiseStep(eng, &enc, inp, prep, dsc);
            enc.end();
            cb.commit();
            if (capturing) {
                if (eng.dev.endCudaGraphCapture(&eng.diag)) |g| {
                    dsc.cuda_graph.graph = g;
                    try g.launch(&eng.diag);
                    dsc.r_upd.markDeviceDirty();
                    try eng.dev.syncCuda(&eng.diag);
                } else |_| {
                    dsc.cuda_graph.failed = true;
                    const cb2 = try eng.dev.commandBuffer(&eng.diag);
                    const enc2 = try cb2.encoder(&eng.diag);
                    self.encodeDenoiseStep(eng, &enc2, inp, prep, dsc);
                    enc2.end();
                    cb2.commit();
                    try cb2.wait(&eng.diag);
                }
            } else {
                try cb.wait(&eng.diag);
            }
            dsc.cuda_graph.steps +|= 1;
        }

        // EDM combine
        const s_ratio = t_hat / sigma_data;
        const c_skip = 1.0 / (1.0 + s_ratio * s_ratio);
        const c_out = t_hat / @sqrt(1.0 + s_ratio * s_ratio);
        const ru = dsc.r_upd.slice(f32);
        for (0..N_real * 3) |i| {
            x_denoised[i] = c_skip * x_noisy[i] + c_out * ru[i];
        }
    }

    pub fn sample(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Px2Input,
        prep: *const DiffPrep,
        n_steps: u32,
        seed: u64,
        step_scale: f32,
    ) ![]f32 {
        return self.sampleGuided(eng, inp, prep, n_steps, seed, step_scale, .{});
    }

    pub fn sampleGuided(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Px2Input,
        prep: *const DiffPrep,
        n_steps: u32,
        seed: u64,
        step_scale: f32,
        guidance: inpaint_mod.DiffusionGuidance,
    ) ![]f32 {
        const N_real: usize = inp.n_atoms_real;
        const N3 = N_real * 3;
        var dsc = try DiffScratch.init(eng, inp.n_tokens, inp.n_atoms_pad);
        defer dsc.deinit();

        const x = try self.allocator.alloc(f32, N3);
        errdefer self.allocator.free(x);
        const x_noisy = try self.allocator.alloc(f32, N3);
        defer self.allocator.free(x_noisy);
        const x_den = try self.allocator.alloc(f32, N3);
        defer self.allocator.free(x_den);

        const sched = try self.allocator.alloc(f32, n_steps + 1);
        defer self.allocator.free(sched);
        const s_max_r: f64 = std.math.pow(f64, 160.0, 1.0 / 7.0);
        const s_min_r: f64 = std.math.pow(f64, 4e-4, 1.0 / 7.0);
        for (0..n_steps) |i| {
            const frac = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(n_steps));
            sched[i] = @floatCast(16.0 * std.math.pow(f64, s_max_r + frac * (s_min_r - s_max_r), 7.0));
        }
        sched[n_steps] = 0.0;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        var inp_state: ?inpaint_mod.InpaintState = if (guidance.inpaint) |plan|
            try inpaint_mod.InpaintState.initFromPlan(self.allocator, plan)
        else
            null;
        defer if (inp_state) |*s| s.deinit();

        for (0..N3) |i| x[i] = sched[0] * rng.floatNorm(f32);

        for (0..n_steps) |si| {
            const c_last = sched[si];
            const c_cur = sched[si + 1];
            if (inp_state == null) {
                centreRandomAugment(x, N_real, rng);
            }

            const gamma: f32 = if (c_cur > 1.0) 0.8 else 0.0;
            const t_hat = c_last * (gamma + 1.0);
            const delta_s = @sqrt(@max(t_hat * t_hat - c_last * c_last, 0.0));
            for (0..N3) |i| {
                x_noisy[i] = x[i] + 1.003 * delta_s * rng.floatNorm(f32);
            }
            if (inp_state) |*st_i| {
                st_i.injectNoise(x_noisy, t_hat, rng);
            }
            try self.denoiseStep(eng, inp, prep, x_noisy, t_hat, x_den, &dsc);
            if (guidance.rgi) |re| {
                try re.minimize(x_den, t_hat);
            }
            if (guidance.sym_glue) |sg| {
                try sg.project(x_den, t_hat);
            }
            if (inp_state) |*st_i| {
                st_i.syncRigidAlign(x_noisy, x_den);
            }
            const dt = c_cur - t_hat;
            const coeff = step_scale * dt / t_hat;
            for (0..N3) |i| {
                x[i] = x_noisy[i] + coeff * (x_noisy[i] - x_den[i]);
            }
            if (inp_state) |*st_i| {
                st_i.resetFixed(x);
            }
        }

        if (guidance.inpaint) |plan| {
            if (plan.opts.lrd_enabled and plan.n_boundary_atoms > 0 and plan.opts.lrd_steps > 0) {
                const lrd_sigmas = try inpaint_mod.buildLrdSchedule(
                    self.allocator,
                    plan.opts.lrd_sigma_start,
                    16.0 * 4e-4,
                    7.0,
                    plan.opts.lrd_steps,
                );
                defer self.allocator.free(lrd_sigmas);
                var lrd_state = try inpaint_mod.InpaintState.initForLrd(self.allocator, plan, x);
                defer lrd_state.deinit();

                for (0..N3) |i| x[i] += lrd_sigmas[0] * rng.floatNorm(f32);
                lrd_state.resetFixed(x);

                for (0..plan.opts.lrd_steps) |si| {
                    const step_pool = metal.AutoreleasePool.push();
                    defer step_pool.pop();
                    const c_last = lrd_sigmas[si];
                    const c_cur = lrd_sigmas[si + 1];
                    const gamma: f32 = if (c_cur > 1.0) 0.8 else 0.0;
                    const t_hat = c_last * (gamma + 1.0);
                    const delta_s = @sqrt(@max(t_hat * t_hat - c_last * c_last, 0.0));
                    for (0..N3) |i| x_noisy[i] = x[i] + 1.003 * delta_s * rng.floatNorm(f32);
                    lrd_state.injectNoise(x_noisy, t_hat, rng);

                    try self.denoiseStep(eng, inp, prep, x_noisy, t_hat, x_den, &dsc);
                    if (guidance.rgi) |re| {
                        try re.minimize(x_den, t_hat);
                    }
                    if (guidance.sym_glue) |sg| {
                        try sg.project(x_den, t_hat);
                    }
                    lrd_state.syncRigidAlign(x_noisy, x_den);
                    const coeff = step_scale * (c_cur - t_hat) / t_hat;
                    for (0..N3) |i| x[i] = x_noisy[i] + coeff * (x_noisy[i] - x_den[i]);
                    lrd_state.resetFixed(x);
                }
            }
            inpaint_mod.alignBackToOriginal(plan, x);
        }

        return x;
    }

    // ---- Stage 4: ConfidenceHead ----

    pub fn runConfidence(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Px2Input,
        trunk: *const TrunkOut,
        coords: []const f32,
    ) !ConfidenceResult {
        const T = inp.n_tokens;
        const tt = T * T;
        const N_real = inp.n_atoms_real;

        const s = try eng.allocF32(@as(usize, T) * c_s);
        defer s.deinit();
        const s_clamped = try eng.allocF32(@as(usize, T) * c_s);
        defer s_clamped.deinit();
        const z = try eng.allocF32(@as(usize, tt) * c_z);
        defer z.deinit();
        const s1_p = try eng.allocF32(@as(usize, T) * c_z);
        defer s1_p.deinit();
        const s2_p = try eng.allocF32(@as(usize, T) * c_z);
        defer s2_p.deinit();
        const d_oh_buf = try eng.allocF32(@as(usize, tt) * dist_bins);
        defer d_oh_buf.deinit();
        const d_raw_buf = try eng.allocF32(tt);
        defer d_raw_buf.deinit();
        const pae_buf = try eng.allocF32(@as(usize, tt) * pae_bins);
        defer pae_buf.deinit();
        const plddt_buf = try eng.allocF32(N_real);
        defer plddt_buf.deinit();

        // Fill distance features on host
        const doh = d_oh_buf.slice(f32);
        @memset(doh, 0);
        const draw = d_raw_buf.slice(f32);
        for (0..T) |i| {
            const ai = inp.rep_atom_idx[i];
            const xi = coords[ai * 3 + 0];
            const yi = coords[ai * 3 + 1];
            const zi = coords[ai * 3 + 2];
            for (0..T) |j| {
                const aj = inp.rep_atom_idx[j];
                const dx = xi - coords[aj * 3 + 0];
                const dy = yi - coords[aj * 3 + 1];
                const dz = zi - coords[aj * 3 + 2];
                const dist = @sqrt(dx * dx + dy * dy + dz * dz);
                const ij = i * T + j;
                draw[ij] = dist;
                for (0..dist_bins) |b| {
                    if (dist >= self.conf_lower_bins[b] and dist < self.conf_upper_bins[b]) {
                        doh[ij * dist_bins + b] = 1.0;
                    }
                }
            }
        }

        var sc = try PairScratch.init(eng, T);
        defer sc.deinit();

        @memcpy(s_clamped.slice(f32), trunk.s_trunk.slice(f32));
        @memcpy(z.slice(f32), trunk.z_trunk.slice(f32));

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        eng.clipInplace(&enc, s_clamped, T * c_s, 512.0);
        eng.layerNorm(&enc, s_clamped, self.conf_ln_s.w, self.conf_ln_s.b, s, T, c_s, eps);
        eng.linear(&enc, trunk.s_inputs, self.conf_lin_s1, s1_p, T);
        eng.linear(&enc, trunk.s_inputs, self.conf_lin_s2, s2_p, T);
        // NOTE: s2 is row i, s1 is col j!
        eng.pairOuterAddPair(&enc, z, s2_p, s1_p, T, c_z);
        eng.linear(&enc, d_oh_buf, self.conf_lin_d, sc.c_buf, tt);
        eng.addScaled(&enc, z, sc.c_buf, tt * c_z, 1.0);
        eng.linear(&enc, d_raw_buf, self.conf_lin_d_raw, sc.c_buf, tt);
        eng.addScaled(&enc, z, sc.c_buf, tt * c_z, 1.0);

        for (0..n_conf_blocks) |b| {
            runPairformerBlock(eng, &enc, s, z, &self.conf_blocks[b], T, &sc);
        }

        eng.layerNorm(&enc, z, self.conf_pae_ln.w, self.conf_pae_ln.b, sc.zn, tt, c_z, eps);
        eng.linear(&enc, sc.zn, self.conf_lin_pae, pae_buf, tt);

        eng.layerNorm(&enc, s, self.conf_plddt_ln.w, self.conf_plddt_ln.b, sc.s_n, T, c_s, eps);
        eng.ef2PlddtAtom(&enc, sc.s_n, inp.atom_to_token, inp.atom_tokatom, self.conf_plddt_w, plddt_buf, N_real, c_s, plddt_bins);

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        const plddt_atom = try self.allocator.alloc(f32, N_real);
        const p_src = plddt_buf.slice(f32);
        var sum_plddt: f64 = 0;
        for (0..N_real) |ai| {
            const v = p_src[ai] * 100.0;
            plddt_atom[ai] = v;
            sum_plddt += v;
        }
        const mean_plddt: f32 = @floatCast(sum_plddt / @as(f64, @floatFromInt(@max(N_real, 1))));

        const pae_s = pae_buf.slice(f32);
        const scores = computePtmIptm(pae_s, inp.token_asym_id, T);
        var ipsae_v: f32 = 0.0;
        var pdq_v: f32 = 0.0;
        var pdq2_v: f32 = 0.0;
        var lis_v: f32 = 0.0;
        if (scores.iptm > 0.0) {
            const pae_mat = try self.allocator.alloc(f32, tt);
            defer self.allocator.free(pae_mat);
            for (0..T) |i| {
                for (0..T) |j| {
                    const base = (i * T + j) * pae_bins;
                    var mx: f32 = -std.math.inf(f32);
                    for (0..pae_bins) |b| mx = @max(mx, pae_s[base + b]);
                    var denom: f64 = 0.0;
                    var ep: f64 = 0.0;
                    for (0..pae_bins) |b| {
                        const w = @exp(@as(f64, pae_s[base + b] - mx));
                        denom += w;
                        ep += w * ((@as(f64, @floatFromInt(b)) + 0.5) * 0.5);
                    }
                    pae_mat[i * T + j] = @floatCast(ep / @max(denom, 1e-30));
                }
            }
            var ir = try ipsae_mod.computeFromAtoms(self.allocator, pae_mat, inp.atom_records, inp.rep_atom_idx, coords, plddt_atom, 100.0, inp.token_asym_id);
            defer ir.deinit();
            ipsae_v = ir.ipsae;
            pdq_v = ir.pdockq;
            pdq2_v = ir.pdockq2;
            lis_v = ir.lis;
        }
        return .{
            .allocator = self.allocator,
            .plddt_atom = plddt_atom,
            .mean_plddt = mean_plddt,
            .ptm = scores.ptm,
            .iptm = scores.iptm,
            .ipsae = ipsae_v,
            .pdockq = pdq_v,
            .pdockq2 = pdq2_v,
            .lis = lis_v,
        };
    }

    // ---- Stage-by-stage FP32 oracle verification ----

    pub fn verifyOracle(self: *const Model, eng: *gpu.Engine, inp: *const Px2Input, oracle_dir: []const u8, recycles: u32, io: std.Io) !void {
        var trunk = try self.runTrunk(eng, inp, recycles);
        defer trunk.deinit();

        try compareNpy(self.allocator, io, oracle_dir, "s_inputs.npy", trunk.s_inputs.slice(f32)[0 .. @as(usize, inp.n_tokens) * c_s_inputs]);
        try compareNpy(self.allocator, io, oracle_dir, "s_trunk.npy", trunk.s_trunk.slice(f32)[0 .. @as(usize, inp.n_tokens) * c_s]);
        try compareNpy(self.allocator, io, oracle_dir, "z_trunk.npy", trunk.z_trunk.slice(f32)[0 .. @as(usize, inp.n_tokens) * inp.n_tokens * c_z]);

        var prep = try self.prepareDiffusion(eng, inp, &trunk);
        defer prep.deinit();
        try compareNpy(self.allocator, io, oracle_dir, "pair_z.npy", prep.pair_z.slice(f32)[0 .. @as(usize, inp.n_tokens) * inp.n_tokens * c_z]);

        const x_noisy = try loadNpyF32(self.allocator, io, oracle_dir, "x_noisy.npy");
        defer self.allocator.free(x_noisy);
        const x_den = try self.allocator.alloc(f32, @as(usize, inp.n_atoms_real) * 3);
        defer self.allocator.free(x_den);
        var dsc = try DiffScratch.init(eng, inp.n_tokens, inp.n_atoms_pad);
        defer dsc.deinit();
        try self.denoiseStep(eng, inp, &prep, x_noisy, 20.0, x_den, &dsc);
        try compareNpy(self.allocator, io, oracle_dir, "x_denoised.npy", x_den);

        var conf = try self.runConfidence(eng, inp, &trunk, x_den);
        defer conf.deinit();
        try compareNpy(self.allocator, io, oracle_dir, "plddt_atom.npy", conf.plddt_atom);
        std.debug.print("  [oracle] Zig pLDDT={d:.2}  pTM={d:.4}\n", .{ conf.mean_plddt, conf.ptm });
    }
};

fn computePtmIptm(pae_logits: []const f32, asym_id: []const u32, T: u32) struct { ptm: f32, iptm: f32 } {
    const n_eff: f64 = @floatFromInt(@max(T, 19));
    const d0: f64 = 1.24 * std.math.cbrt(n_eff - 15.0) - 1.8;
    var best_ptm: f64 = 0.0;
    var best_iptm: f64 = 0.0;
    var has_inter = false;

    for (0..T) |i| {
        var sum_all: f64 = 0.0;
        var sum_inter: f64 = 0.0;
        var cnt_inter: usize = 0;
        for (0..T) |j| {
            const base = (i * T + j) * pae_bins;
            var mx: f32 = -std.math.inf(f32);
            for (0..pae_bins) |b| mx = @max(mx, pae_logits[base + b]);
            var denom: f64 = 0.0;
            var tm_ij: f64 = 0.0;
            for (0..pae_bins) |b| {
                const w: f64 = @exp(@as(f64, pae_logits[base + b] - mx));
                denom += w;
                const center: f64 = (@as(f64, @floatFromInt(b)) + 0.5) * 0.5;
                tm_ij += w / (1.0 + (center / d0) * (center / d0));
            }
            const val = tm_ij / @max(denom, 1e-30);
            sum_all += val;
            if (asym_id[i] != asym_id[j]) {
                sum_inter += val;
                cnt_inter += 1;
            }
        }
        best_ptm = @max(best_ptm, sum_all / @as(f64, @floatFromInt(@max(T, 1))));
        if (cnt_inter > 0) {
            has_inter = true;
            best_iptm = @max(best_iptm, sum_inter / @as(f64, @floatFromInt(cnt_inter)));
        }
    }
    return .{
        .ptm = @floatCast(best_ptm),
        .iptm = if (has_inter) @floatCast(best_iptm) else 0.0,
    };
}

fn centreRandomAugment(x: []f32, n: usize, rng: std.Random) void {
    var mean = [3]f64{ 0, 0, 0 };
    for (0..n) |i| {
        mean[0] += x[i * 3 + 0];
        mean[1] += x[i * 3 + 1];
        mean[2] += x[i * 3 + 2];
    }
    const inv = 1.0 / @as(f64, @floatFromInt(@max(n, 1)));
    mean[0] *= inv;
    mean[1] *= inv;
    mean[2] *= inv;

    // Uniform random unit quaternion -> SO(3) rotation matrix
    const q0 = rng.floatNorm(f64);
    const q1 = rng.floatNorm(f64);
    const q2 = rng.floatNorm(f64);
    const q3 = rng.floatNorm(f64);
    const qn = @sqrt(@max(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, 1e-12));
    const w = q0 / qn;
    const vx = q1 / qn;
    const vy = q2 / qn;
    const vz = q3 / qn;
    const R = [9]f64{
        1 - 2 * (vy * vy + vz * vz), 2 * (vx * vy - w * vz),      2 * (vx * vz + w * vy),
        2 * (vx * vy + w * vz),      1 - 2 * (vx * vx + vz * vz), 2 * (vy * vz - w * vx),
        2 * (vx * vz - w * vy),      2 * (vy * vz + w * vx),      1 - 2 * (vx * vx + vy * vy),
    };
    const tx = rng.floatNorm(f64);
    const ty = rng.floatNorm(f64);
    const tz = rng.floatNorm(f64);

    for (0..n) |i| {
        const px = @as(f64, x[i * 3 + 0]) - mean[0];
        const py = @as(f64, x[i * 3 + 1]) - mean[1];
        const pz = @as(f64, x[i * 3 + 2]) - mean[2];
        x[i * 3 + 0] = @floatCast(R[0] * px + R[1] * py + R[2] * pz + tx);
        x[i * 3 + 1] = @floatCast(R[3] * px + R[4] * py + R[5] * pz + ty);
        x[i * 3 + 2] = @floatCast(R[6] * px + R[7] * py + R[8] * pz + tz);
    }
}

fn loadNpyF32(allocator: Allocator, io: std.Io, dir: []const u8, name: []const u8) ![]f32 {
    const path = try std.fs.path.join(allocator, &.{ dir, name });
    defer allocator.free(path);
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);
    if (raw.len < 10 or !std.mem.eql(u8, raw[0..6], "\x93NUMPY")) return error.InvalidNpy;
    const hdr_len: usize = if (raw[6] == 1) std.mem.readInt(u16, raw[8..10], .little) else std.mem.readInt(u32, raw[8..12], .little);
    const data_off: usize = (if (raw[6] == 1) @as(usize, 10) else @as(usize, 12)) + hdr_len;
    const n = (raw.len - data_off) / 4;
    const out = try allocator.alloc(f32, n);
    for (0..n) |i| out[i] = @bitCast(std.mem.readInt(u32, raw[data_off + i * 4 ..][0..4], .little));
    return out;
}

fn compareNpy(allocator: Allocator, io: std.Io, dir: []const u8, name: []const u8, got: []const f32) !void {
    const ref = try loadNpyF32(allocator, io, dir, name);
    defer allocator.free(ref);
    if (ref.len != got.len) {
        std.debug.print("  [oracle] {s}: SHAPE MISMATCH ref={d} got={d}\n", .{ name, ref.len, got.len });
        return error.ShapeMismatch;
    }
    var sum_sq: f64 = 0;
    var max_abs: f64 = 0;
    var sum_ref_sq: f64 = 0;
    for (0..ref.len) |i| {
        const d = @as(f64, got[i]) - @as(f64, ref[i]);
        sum_sq += d * d;
        max_abs = @max(max_abs, @abs(d));
        sum_ref_sq += @as(f64, ref[i]) * @as(f64, ref[i]);
    }
    const rmse = @sqrt(sum_sq / @as(f64, @floatFromInt(@max(ref.len, 1))));
    const ref_rms = @sqrt(sum_ref_sq / @as(f64, @floatFromInt(@max(ref.len, 1))));
    std.debug.print("  [oracle] {s:<16} rmse={e:.3}  max={e:.3}  rel={e:.3}\n", .{ name, rmse, max_abs, rmse / @max(ref_rms, 1e-12) });
}

test "protenix2 msa char mapping and ptm" {
    try std.testing.expectEqual(@as(u32, 0), msaProtCharToId('A'));
    try std.testing.expectEqual(@as(u32, 19), msaProtCharToId('V'));
    try std.testing.expectEqual(@as(u32, 20), msaProtCharToId('X'));
    try std.testing.expectEqual(@as(u32, 31), msaProtCharToId('-'));

    var logits: [4 * pae_bins]f32 = undefined;
    @memset(&logits, 0.0);
    const asym = [_]u32{ 0, 1 };
    const sc = computePtmIptm(&logits, &asym, 2);
    try std.testing.expect(sc.ptm > 0.0 and sc.ptm < 1.0);
    try std.testing.expect(sc.iptm > 0.0 and sc.iptm < 1.0);
}
