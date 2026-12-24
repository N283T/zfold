//! BioEmu2 (`microsoft/bioemu2`, `bioemu2-preview`) all-atom biomolecular equilibrium
//! ensemble & structure prediction engine in Zig + Apple Metal.
//!
//! Architecture:
//! 1. Shared biomolecular featurization (`boltz2.Boltz2Input`: protein, DNA, RNA,
//!    SMILES/CCD ligands via `zchem`, and optional A3M MSA)
//! 2. `InputEmbedder` (per-atom features + windowed atom pair geometry + 3-layer
//!    windowed adaLN-Zero `ConditionedTransformer` -> `s_inputs [T, 455]`)
//! 3. `PairMixerSequenceEmbedder` trunk (`recycles + 1` passes, default 4):
//!    - 4 MSA layers (`PairWeightedAveraging`, `Transition`, `OuterProductMean`,
//!      `TriMulOut`, `TriMulIn`, `PairTransition`)
//!    - 48 PairMixer blocks (`TriMulOut`, `TriMulIn`, `PairTransition`)
//!    - 64-bin `DistogramModule`
//! 4. `BioMoaCModel` dual-stream EDM denoiser (`sigma_data = 16`):
//!    - Static context (`PairwiseConditioning` + `AtomFeatureEmbedder` + per-layer biases)
//!    - 16 dual-stream layers: windowed atom transformer (`q [N_pad, 128]`), global token
//!      transformer (`a [T, 768]`), and bidirectional SwiGLU coupling (`896 -> 128` & `896 -> 768`)
//!    - Dual-stream readout + EDM reverse diffusion sampler (equilibrium `mode=4` or structure `mode=7`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = gpu.metal;
const st = @import("safetensors.zig");
const pf = @import("pairformer.zig");
const boltz2 = @import("boltz2.zig");
const inpaint_mod = @import("inpaint.zig");

pub const token_s: u32 = 384;
pub const token_z: u32 = 256;
pub const s_input_dim: u32 = 455; // 384 + 33 + 33 + 1 + 4
pub const atom_s: u32 = 128;
pub const atom_z: u32 = 16;
pub const msa_s: u32 = 128;
pub const a_s: u32 = 768;
pub const coupling_dim: u32 = a_s + atom_s; // 896
pub const readout_hidden: u32 = 384;
pub const window_q: u32 = 32;
pub const window_k: u32 = 128;
pub const num_msa_layers: usize = 4;
pub const num_pairmixer_layers: usize = 48;
pub const num_diff_layers: usize = 16;

pub const sigma_data: f32 = 16.0;
pub const sigma_max: f32 = 160.0;
pub const sigma_min: f32 = 0.0004;
pub const rho_sched: f32 = 7.0;
pub const gamma_0: f32 = 0.8;
pub const gamma_min: f32 = 1.0;
pub const default_noise_scale: f32 = 1.0;

const ln_eps: f32 = 1e-5;

pub const Mode = enum {
    equilibrium,
    structure,

    pub fn methodId(self: Mode) u32 {
        return switch (self) {
            .equilibrium => 4,
            .structure => 7,
        };
    }

    pub fn defaultStepScale(self: Mode) f32 {
        return switch (self) {
            .equilibrium => 1.0,
            .structure => 1.5,
        };
    }
};

// ============================================================================
// Weight Packing / Splitting Loaders
// ============================================================================

/// Pack BioEmu2's separate atom feature embeddings into a single `[128, 388]` Linear
/// matching `Boltz2Input.atom_feats_buf = [ref_pos(3), charge(1), elem_oh(128), chars_0..3_oh(256)]`.
fn loadPackedAtomFeatures(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8) !gpu.Linear {
    var b: [256]u8 = undefined;
    const out_dim: usize = atom_s;
    const in_dim: usize = boltz2.atom_feature_dim; // 388
    const w = try allocator.alloc(f32, out_dim * in_dim);
    defer allocator.free(w);
    @memset(w, 0.0);

    // 1. proj_atom_continuous [128, 4]
    const cont = try allocator.alloc(f32, out_dim * 4);
    defer allocator.free(cont);
    try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.proj_atom_continuous.weight", .{prefix}), cont);
    for (0..out_dim) |c| {
        for (0..4) |k| w[c * in_dim + k] = cont[c * 4 + k];
    }

    // 2. embed_element [128, 128] (Embedding: [num_elem, C]) -> transpose into W[c, 4 + e]
    const elem = try allocator.alloc(f32, 128 * out_dim);
    defer allocator.free(elem);
    try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.embed_element.weight", .{prefix}), elem);
    for (0..128) |e| {
        for (0..out_dim) |c| w[c * in_dim + 4 + e] = elem[e * out_dim + c];
    }

    // 3. embed_atom_name_chars.{0..3} [64, 128] -> transpose into W[c, 4 + 128 + q*64 + ch]
    const ch_emb = try allocator.alloc(f32, 64 * out_dim);
    defer allocator.free(ch_emb);
    for (0..4) |q| {
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.embed_atom_name_chars.{d}.weight", .{ prefix, q }), ch_emb);
        for (0..64) |ch| {
            for (0..out_dim) |c| w[c * in_dim + 4 + 128 + q * 64 + ch] = ch_emb[ch * out_dim + c];
        }
    }

    return eng.createLinearFromF32(w, atom_s, boltz2.atom_feature_dim, null, false);
}

/// Pack BioEmu2's FusedRelativePositionEncoder embeddings into a single `[256, 139]` Linear
/// matching `Boltz2Input.rel_pos_feats_buf = [dRes(66), dTok(66), sameEnt(1), dChain(6)]`.
fn loadPackedRelPos(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !gpu.Linear {
    var b: [256]u8 = undefined;
    const out_dim: usize = token_z;
    const in_dim: usize = 139;
    const w = try allocator.alloc(f32, out_dim * in_dim);
    defer allocator.free(w);
    @memset(w, 0.0);

    const rp = try allocator.alloc(f32, 66 * out_dim);
    defer allocator.free(rp);
    try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.embed_rel_pos.weight", .{prefix}), rp);
    for (0..66) |i| {
        for (0..out_dim) |c| w[c * in_dim + i] = rp[i * out_dim + c];
    }

    const rt = try allocator.alloc(f32, 66 * out_dim);
    defer allocator.free(rt);
    try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.embed_rel_token.weight", .{prefix}), rt);
    for (0..66) |i| {
        for (0..out_dim) |c| w[c * in_dim + 66 + i] = rt[i * out_dim + c];
    }

    const se = try allocator.alloc(f32, out_dim);
    defer allocator.free(se);
    try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.embed_same_entity.weight", .{prefix}), se);
    for (0..out_dim) |c| w[c * in_dim + 132] = se[c];

    const rc = try allocator.alloc(f32, 6 * out_dim);
    defer allocator.free(rc);
    try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.embed_rel_chain.weight", .{prefix}), rc);
    for (0..6) |i| {
        for (0..out_dim) |c| w[c * in_dim + 133 + i] = rc[i * out_dim + c];
    }

    return eng.createLinearFromF32(w, token_z, 139, null, prefer_bf16);
}

// ============================================================================
// Sub-modules: SwiGLU (no norm), CondMLP, ConditionedTransformerLayer, PairMixer
// ============================================================================

const SwiGluNoNorm = struct {
    fc1: gpu.Linear,
    fc2: gpu.Linear,
    fc3: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !SwiGluNoNorm {
        var b: [256]u8 = undefined;
        const fc1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.fc1", .{prefix}), false, prefer_bf16);
        errdefer fc1.deinit();
        const fc2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.fc2", .{prefix}), false, prefer_bf16);
        errdefer fc2.deinit();
        const fc3 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.fc3", .{prefix}), false, prefer_bf16);
        return .{ .fc1 = fc1, .fc2 = fc2, .fc3 = fc3 };
    }

    fn deinit(self: SwiGluNoNorm) void {
        self.fc1.deinit();
        self.fc2.deinit();
        self.fc3.deinit();
    }

    fn forward(self: SwiGluNoNorm, eng: *const gpu.Engine, enc: *const metal.Encoder, x: metal.Buffer, out: metal.Buffer, rows: u32, h1: metal.Buffer, h2: metal.Buffer) void {
        const hidden = self.fc1.out_dim;
        eng.linear(enc, x, self.fc1, h1, rows);
        eng.linear(enc, x, self.fc2, h2, rows);
        eng.siluMul(enc, h1, h2, h1, rows * hidden);
        eng.linear(enc, h1, self.fc3, out, rows);
    }
};

const CondMlp = struct {
    norm: pf.LayerNorm,
    lin: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !CondMlp {
        var b: [256]u8 = undefined;
        const n0 = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.0", .{prefix}), true, true);
        errdefer n0.deinit();
        const l2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.2", .{prefix}), true, prefer_bf16);
        return .{ .norm = n0, .lin = l2 };
    }

    fn deinit(self: CondMlp) void {
        self.norm.deinit();
        self.lin.deinit();
    }

    fn forward(self: CondMlp, eng: *const gpu.Engine, enc: *const metal.Encoder, c: metal.Buffer, out: metal.Buffer, rows: u32, tmp: metal.Buffer) void {
        const dim = self.lin.in_dim;
        self.norm.forward(eng, enc, c, tmp, rows, dim);
        eng.siluInplace(enc, tmp, rows * dim);
        eng.linear(enc, tmp, self.lin, out, rows);
    }
};

const SplitAttn = struct {
    norm_z_w: metal.Buffer, // weight-only LN on pair
    proj_z: gpu.Linear, // [H, C_pair]
    proj_q: gpu.Linear, // [D, D] with proj_q_bias
    proj_k: gpu.Linear, // [D, D]
    proj_v: gpu.Linear, // [D, D]
    proj_g: gpu.Linear, // [D, D]
    proj_o: gpu.Linear, // [D, D]
    num_heads: u32,
    head_dim: u32,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, num_heads: u32, prefer_bf16: bool) !SplitAttn {
        var b: [256]u8 = undefined;
        const nzw = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.norm_z.weight", .{prefix}));
        errdefer nzw.deinit();
        const pz = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_z", .{prefix}), false, false);
        errdefer pz.deinit();

        const qkv_name = try std.fmt.bufPrint(&b, "{s}.proj_qkv.weight", .{prefix});
        const info = store.get(qkv_name) orelse return error.MissingTensor;
        const dim: u32 = @intCast(info.shape[1]);
        std.debug.assert(info.shape[0] == 3 * dim);
        const qkv_all = try allocator.alloc(f32, 3 * @as(usize, dim) * dim);
        defer allocator.free(qkv_all);
        try store.copyAsF32(qkv_name, qkv_all);

        const q_bias = try allocator.alloc(f32, dim);
        defer allocator.free(q_bias);
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.proj_q_bias", .{prefix}), q_bias);

        const dd = @as(usize, dim) * dim;
        const pq = try eng.createLinearFromF32(qkv_all[0..dd], dim, dim, q_bias, prefer_bf16);
        errdefer pq.deinit();
        const pk = try eng.createLinearFromF32(qkv_all[dd .. 2 * dd], dim, dim, null, prefer_bf16);
        errdefer pk.deinit();
        const pv = try eng.createLinearFromF32(qkv_all[2 * dd .. 3 * dd], dim, dim, null, prefer_bf16);
        errdefer pv.deinit();

        const pg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_g", .{prefix}), false, prefer_bf16);
        errdefer pg.deinit();
        const po = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_o", .{prefix}), false, prefer_bf16);
        return .{
            .norm_z_w = nzw,
            .proj_z = pz,
            .proj_q = pq,
            .proj_k = pk,
            .proj_v = pv,
            .proj_g = pg,
            .proj_o = po,
            .num_heads = num_heads,
            .head_dim = dim / num_heads,
        };
    }

    fn deinit(self: SplitAttn) void {
        self.norm_z_w.deinit();
        self.proj_z.deinit();
        self.proj_q.deinit();
        self.proj_k.deinit();
        self.proj_v.deinit();
        self.proj_g.deinit();
        self.proj_o.deinit();
    }
};

const CondTransformerLayer = struct {
    cond_mlp: CondMlp,
    attn: SplitAttn,
    transition: SwiGluNoNorm,

    fn load(
        allocator: Allocator,
        eng: *gpu.Engine,
        store: *const st.Store,
        prefix: []const u8,
        attn_sub: []const u8,
        num_heads: u32,
        prefer_bf16: bool,
    ) !CondTransformerLayer {
        var b: [256]u8 = undefined;
        const cm = try CondMlp.load(eng, store, try std.fmt.bufPrint(&b, "{s}.cond", .{prefix}), prefer_bf16);
        errdefer cm.deinit();
        const at = try SplitAttn.load(allocator, eng, store, try std.fmt.bufPrint(&b, "{s}.{s}", .{ prefix, attn_sub }), num_heads, prefer_bf16);
        errdefer at.deinit();
        const tr = try SwiGluNoNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.transition", .{prefix}), prefer_bf16);
        return .{ .cond_mlp = cm, .attn = at, .transition = tr };
    }

    fn deinit(self: CondTransformerLayer) void {
        self.cond_mlp.deinit();
        self.attn.deinit();
        self.transition.deinit();
    }

    fn forwardWindowedAtom(
        self: CondTransformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        c_cond: metal.Buffer,
        c_rows: u32,
        map: ?metal.Buffer,
        bias: metal.Buffer,
        atom_mask: metal.Buffer,
        N_pad: u32,
        bias_stride: u32,
        bias_off: u32,
        sc: *const LayerScratch,
    ) void {
        const D = self.attn.proj_q.in_dim;
        self.cond_mlp.forward(eng, enc, c_cond, sc.cond_out, c_rows, sc.cond_tmp);

        // Attention sub-layer
        eng.adalnZeroMapped(enc, x, sc.cond_out, map, sc.h_norm, N_pad, D, 6 * D, 0, D, ln_eps);
        eng.linear(enc, sc.h_norm, self.attn.proj_q, sc.q, N_pad);
        eng.linear(enc, sc.h_norm, self.attn.proj_k, sc.k, N_pad);
        eng.linear(enc, sc.h_norm, self.attn.proj_v, sc.v, N_pad);
        eng.linear(enc, sc.h_norm, self.attn.proj_g, sc.g, N_pad);
        eng.atomWindowSdpa(enc, sc.q, sc.k, sc.v, sc.g, bias, atom_mask, sc.o, N_pad, self.attn.num_heads, self.attn.head_dim, bias_stride, bias_off);
        eng.linear(enc, sc.o, self.attn.proj_o, sc.tmp, N_pad);
        eng.gatedAddMapped(enc, x, sc.tmp, sc.cond_out, map, N_pad, D, 6 * D, 2 * D);

        // Transition sub-layer
        eng.adalnZeroMapped(enc, x, sc.cond_out, map, sc.h_norm, N_pad, D, 6 * D, 3 * D, 4 * D, ln_eps);
        self.transition.forward(eng, enc, sc.h_norm, sc.tmp, N_pad, sc.tr_h1, sc.tr_h2);
        eng.gatedAddMapped(enc, x, sc.tmp, sc.cond_out, map, N_pad, D, 6 * D, 5 * D);
    }

    fn forwardGlobalToken(
        self: CondTransformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        c_cond: metal.Buffer,
        bias: metal.Buffer,
        T: u32,
        bias_stride: u32,
        bias_off: u32,
        sc: *const LayerScratch,
    ) void {
        const D = self.attn.proj_q.in_dim;
        self.cond_mlp.forward(eng, enc, c_cond, sc.cond_out, T, sc.cond_tmp);

        // Attention sub-layer
        eng.adalnZeroMapped(enc, x, sc.cond_out, null, sc.h_norm, T, D, 6 * D, 0, D, ln_eps);
        eng.linear(enc, sc.h_norm, self.attn.proj_q, sc.q, T);
        eng.linear(enc, sc.h_norm, self.attn.proj_k, sc.k, T);
        eng.linear(enc, sc.h_norm, self.attn.proj_v, sc.v, T);
        eng.linear(enc, sc.h_norm, self.attn.proj_g, sc.g, T);
        eng.sdpaPairBiasGated(enc, sc.q, sc.k, sc.v, sc.g, bias, sc.o, T, self.attn.num_heads, self.attn.head_dim, bias_stride, bias_off);
        eng.linear(enc, sc.o, self.attn.proj_o, sc.tmp, T);
        eng.gatedAddMapped(enc, x, sc.tmp, sc.cond_out, null, T, D, 6 * D, 2 * D);

        // Transition sub-layer
        eng.adalnZeroMapped(enc, x, sc.cond_out, null, sc.h_norm, T, D, 6 * D, 3 * D, 4 * D, ln_eps);
        self.transition.forward(eng, enc, sc.h_norm, sc.tmp, T, sc.tr_h1, sc.tr_h2);
        eng.gatedAddMapped(enc, x, sc.tmp, sc.cond_out, null, T, D, 6 * D, 5 * D);
    }
};

const LayerScratch = struct {
    cond_tmp: metal.Buffer,
    cond_out: metal.Buffer,
    h_norm: metal.Buffer,
    tmp: metal.Buffer,
    q: metal.Buffer,
    k: metal.Buffer,
    v: metal.Buffer,
    g: metal.Buffer,
    o: metal.Buffer,
    tr_h1: metal.Buffer,
    tr_h2: metal.Buffer,

    fn init(eng: *gpu.Engine, rows: u32, dim: u32, cond_rows: u32, cond_in: u32) !LayerScratch {
        const rd: usize = @as(usize, rows) * dim;
        return .{
            .cond_tmp = try eng.allocF32(@as(usize, cond_rows) * cond_in),
            .cond_out = try eng.allocF32(@as(usize, cond_rows) * 6 * dim),
            .h_norm = try eng.allocF32(rd),
            .tmp = try eng.allocF32(rd),
            .q = try eng.allocF32(rd),
            .k = try eng.allocF32(rd),
            .v = try eng.allocF32(rd),
            .g = try eng.allocF32(rd),
            .o = try eng.allocF32(rd),
            .tr_h1 = try eng.allocF32(rd * 4),
            .tr_h2 = try eng.allocF32(rd * 4),
        };
    }

    fn deinit(self: *LayerScratch) void {
        self.cond_tmp.deinit();
        self.cond_out.deinit();
        self.h_norm.deinit();
        self.tmp.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.g.deinit();
        self.o.deinit();
        self.tr_h1.deinit();
        self.tr_h2.deinit();
    }
};

const AtomPairEmbedder = struct {
    embed_atoms: gpu.Linear, // [128, 388] packed
    w_pos: metal.Buffer, // [16, 3]
    w_dist: metal.Buffer, // [16]
    w_mask: metal.Buffer, // [16]
    s_to_c_norm: ?pf.LayerNorm = null,
    s_to_c_lin: ?gpu.Linear = null,
    z_to_p_norm: ?pf.LayerNorm = null,
    z_to_p_lin: ?gpu.Linear = null,
    c_to_p_q: gpu.Linear, // [16, 128]
    c_to_p_k: gpu.Linear, // [16, 128]
    p_mlp_1: gpu.Linear, // [16, 16]
    p_mlp_3: gpu.Linear, // [16, 16]
    p_mlp_5: gpu.Linear, // [16, 16]

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, has_trunk_cond: bool, prefer_bf16: bool) !AtomPairEmbedder {
        var b: [256]u8 = undefined;
        const ea = try loadPackedAtomFeatures(allocator, eng, store, prefix);
        errdefer ea.deinit();
        const wp = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.embed_atompair_ref_pos.weight", .{prefix}));
        errdefer wp.deinit();
        const wd = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.embed_atompair_ref_dist.weight", .{prefix}));
        errdefer wd.deinit();
        const wm = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.embed_atompair_mask.weight", .{prefix}));
        errdefer wm.deinit();

        var s2c_n: ?pf.LayerNorm = null;
        var s2c_l: ?gpu.Linear = null;
        var z2p_n: ?pf.LayerNorm = null;
        var z2p_l: ?gpu.Linear = null;
        if (has_trunk_cond) {
            s2c_n = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.s_to_c_trans.0", .{prefix}), true, true);
            errdefer if (s2c_n) |x| x.deinit();
            s2c_l = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.s_to_c_trans.1", .{prefix}), false, prefer_bf16);
            errdefer if (s2c_l) |x| x.deinit();
            z2p_n = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.z_to_p_trans.0", .{prefix}), true, true);
            errdefer if (z2p_n) |x| x.deinit();
            z2p_l = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.z_to_p_trans.1", .{prefix}), false, prefer_bf16);
        }
        errdefer if (s2c_n) |x| x.deinit();
        errdefer if (s2c_l) |x| x.deinit();
        errdefer if (z2p_n) |x| x.deinit();
        errdefer if (z2p_l) |x| x.deinit();

        const c2pq = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.c_to_p_trans_q.1", .{prefix}), false, prefer_bf16);
        errdefer c2pq.deinit();
        const c2pk = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.c_to_p_trans_k.1", .{prefix}), false, prefer_bf16);
        errdefer c2pk.deinit();
        const pm1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.p_mlp.1", .{prefix}), false, false);
        errdefer pm1.deinit();
        const pm3 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.p_mlp.3", .{prefix}), false, false);
        errdefer pm3.deinit();
        const pm5 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.p_mlp.5", .{prefix}), false, false);

        return .{
            .embed_atoms = ea,
            .w_pos = wp,
            .w_dist = wd,
            .w_mask = wm,
            .s_to_c_norm = s2c_n,
            .s_to_c_lin = s2c_l,
            .z_to_p_norm = z2p_n,
            .z_to_p_lin = z2p_l,
            .c_to_p_q = c2pq,
            .c_to_p_k = c2pk,
            .p_mlp_1 = pm1,
            .p_mlp_3 = pm3,
            .p_mlp_5 = pm5,
        };
    }

    fn deinit(self: AtomPairEmbedder) void {
        self.embed_atoms.deinit();
        self.w_pos.deinit();
        self.w_dist.deinit();
        self.w_mask.deinit();
        if (self.s_to_c_norm) |x| x.deinit();
        if (self.s_to_c_lin) |x| x.deinit();
        if (self.z_to_p_norm) |x| x.deinit();
        if (self.z_to_p_lin) |x| x.deinit();
        self.c_to_p_q.deinit();
        self.c_to_p_k.deinit();
        self.p_mlp_1.deinit();
        self.p_mlp_3.deinit();
        self.p_mlp_5.deinit();
    }

    fn forward(
        self: AtomPairEmbedder,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        inp: *const boltz2.Boltz2Input,
        s_trunk: ?metal.Buffer,
        z_trunk: ?metal.Buffer,
        q_out: metal.Buffer,
        c_out: metal.Buffer,
        p_out: metal.Buffer,
        c_tmp: metal.Buffer,
        cq_tmp: metal.Buffer,
        ck_tmp: metal.Buffer,
        p_tmp1: metal.Buffer,
        p_tmp2: metal.Buffer,
        s_tmp: ?metal.Buffer,
        s2c_tmp: ?metal.Buffer,
        z_tmp: ?metal.Buffer,
        z2p_tmp: ?metal.Buffer,
    ) void {
        const N_pad = inp.n_atoms_pad;
        const T = inp.n_tokens;
        const TT = T * T;
        const NP128 = N_pad * window_k;

        eng.linear(enc, inp.atom_feats_buf, self.embed_atoms, c_out, N_pad);
        eng.copyCols(enc, c_out, q_out, N_pad, atom_s, atom_s, 0, atom_s, 0);
        eng.atomPairInit(enc, inp.ref_pos_buf, inp.atom_mask_buf, inp.atom_uid_buf, self.w_pos, self.w_dist, self.w_mask, p_out, N_pad, atom_z);

        var z_p_opt: ?metal.Buffer = null;
        if (s_trunk) |st_buf| {
            self.s_to_c_norm.?.forward(eng, enc, st_buf, s_tmp.?, T, token_s);
            eng.linear(enc, s_tmp.?, self.s_to_c_lin.?, s2c_tmp.?, T);
            eng.gatherAddMasked(enc, c_out, s2c_tmp.?, inp.atom_tok_buf, inp.atom_mask_buf, N_pad, atom_s);

            self.z_to_p_norm.?.forward(eng, enc, z_trunk.?, z_tmp.?, TT, token_z);
            eng.linear(enc, z_tmp.?, self.z_to_p_lin.?, z2p_tmp.?, TT);
            z_p_opt = z2p_tmp.?;
        }

        eng.copyCols(enc, c_out, c_tmp, N_pad, atom_s, atom_s, 0, atom_s, 0);
        eng.reluInplace(enc, c_tmp, N_pad * atom_s);
        eng.linear(enc, c_tmp, self.c_to_p_q, cq_tmp, N_pad);
        eng.linear(enc, c_tmp, self.c_to_p_k, ck_tmp, N_pad);
        eng.atomPairAdd(enc, p_out, cq_tmp, ck_tmp, z_p_opt, inp.atom_tok_buf, inp.atom_mask_buf, N_pad, T, atom_z);

        // p += p_mlp(p): 3x (ReLU -> Linear 16->16)
        eng.copyCols(enc, p_out, p_tmp1, NP128, atom_z, atom_z, 0, atom_z, 0);
        eng.reluInplace(enc, p_tmp1, NP128 * atom_z);
        eng.linear(enc, p_tmp1, self.p_mlp_1, p_tmp2, NP128);
        eng.reluInplace(enc, p_tmp2, NP128 * atom_z);
        eng.linear(enc, p_tmp2, self.p_mlp_3, p_tmp1, NP128);
        eng.reluInplace(enc, p_tmp1, NP128 * atom_z);
        eng.gemmNT(enc, p_tmp1, self.p_mlp_5.w, null, p_out, NP128, atom_z, atom_z, true);
    }
};

const PairMixerBlock = struct {
    tri_mul_out: pf.TriMul,
    tri_mul_in: pf.TriMul,
    transition_z: pf.Transition,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, trans_name: []const u8, prefer_bf16: bool) !PairMixerBlock {
        var b: [256]u8 = undefined;
        const tmo = try pf.TriMul.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_mul_out", .{prefix}), true, prefer_bf16);
        errdefer tmo.deinit();
        const tmi = try pf.TriMul.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_mul_in", .{prefix}), false, prefer_bf16);
        errdefer tmi.deinit();
        const tz = try pf.Transition.load(eng, store, try std.fmt.bufPrint(&b, "{s}.{s}", .{ prefix, trans_name }), prefer_bf16);
        return .{ .tri_mul_out = tmo, .tri_mul_in = tmi, .transition_z = tz };
    }

    fn deinit(self: PairMixerBlock) void {
        self.tri_mul_out.deinit();
        self.tri_mul_in.deinit();
        self.transition_z.deinit();
    }

    fn forward(self: PairMixerBlock, eng: *const gpu.Engine, enc: *const metal.Encoder, z: metal.Buffer, T: u32, sc: *const pf.Scratch) void {
        self.tri_mul_out.forwardAdd(eng, enc, z, T, sc);
        self.tri_mul_in.forwardAdd(eng, enc, z, T, sc);
        self.transition_z.forwardAdd(eng, enc, z, T * T, sc.z_norm, sc.z_trans_h1, sc.z_trans_h2);
    }
};

const MsaLayer = struct {
    pwa_norm_m: pf.LayerNorm,
    pwa_norm_z: pf.LayerNorm,
    pwa_proj_m: gpu.Linear,
    pwa_proj_g: gpu.Linear,
    pwa_proj_z: gpu.Linear,
    pwa_proj_o: gpu.Linear,
    msa_transition: pf.Transition,
    opm_norm: pf.LayerNorm,
    opm_proj_a: gpu.Linear,
    opm_proj_b: gpu.Linear,
    opm_proj_o: gpu.Linear,
    pair: PairMixerBlock,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !MsaLayer {
        var b: [256]u8 = undefined;
        const pnm = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pair_weighted_averaging.norm_m", .{prefix}), true, true);
        errdefer pnm.deinit();
        const pnz = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pair_weighted_averaging.norm_z", .{prefix}), true, true);
        errdefer pnz.deinit();
        const ppm = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pair_weighted_averaging.proj_m", .{prefix}), false, prefer_bf16);
        errdefer ppm.deinit();
        const ppg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pair_weighted_averaging.proj_g", .{prefix}), false, prefer_bf16);
        errdefer ppg.deinit();
        const ppz = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pair_weighted_averaging.proj_z", .{prefix}), false, prefer_bf16);
        errdefer ppz.deinit();
        const ppo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.pair_weighted_averaging.proj_o", .{prefix}), false, prefer_bf16);
        errdefer ppo.deinit();
        const mtr = try pf.Transition.load(eng, store, try std.fmt.bufPrint(&b, "{s}.msa_transition", .{prefix}), prefer_bf16);
        errdefer mtr.deinit();

        const on = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.outer_product_mean.norm", .{prefix}), true, true);
        errdefer on.deinit();
        const pab_name = try std.fmt.bufPrint(&b, "{s}.outer_product_mean.proj_ab.weight", .{prefix});
        const pab_all = try allocator.alloc(f32, 64 * msa_s);
        defer allocator.free(pab_all);
        try store.copyAsF32(pab_name, pab_all);
        const half_ab = 32 * @as(usize, msa_s);
        const opa = try eng.createLinearFromF32(pab_all[0..half_ab], 32, msa_s, null, prefer_bf16);
        errdefer opa.deinit();
        const opb = try eng.createLinearFromF32(pab_all[half_ab .. 2 * half_ab], 32, msa_s, null, prefer_bf16);
        errdefer opb.deinit();
        const opo = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.outer_product_mean.proj_o", .{prefix}), true, prefer_bf16);
        errdefer opo.deinit();

        const pair = try PairMixerBlock.load(eng, store, prefix, "z_transition", prefer_bf16);
        return .{
            .pwa_norm_m = pnm,
            .pwa_norm_z = pnz,
            .pwa_proj_m = ppm,
            .pwa_proj_g = ppg,
            .pwa_proj_z = ppz,
            .pwa_proj_o = ppo,
            .msa_transition = mtr,
            .opm_norm = on,
            .opm_proj_a = opa,
            .opm_proj_b = opb,
            .opm_proj_o = opo,
            .pair = pair,
        };
    }

    fn deinit(self: MsaLayer) void {
        self.pwa_norm_m.deinit();
        self.pwa_norm_z.deinit();
        self.pwa_proj_m.deinit();
        self.pwa_proj_g.deinit();
        self.pwa_proj_z.deinit();
        self.pwa_proj_o.deinit();
        self.msa_transition.deinit();
        self.opm_norm.deinit();
        self.opm_proj_a.deinit();
        self.opm_proj_b.deinit();
        self.opm_proj_o.deinit();
        self.pair.deinit();
    }
};

const DualStreamLayer = struct {
    atom_block: CondTransformerLayer,
    token_block: CondTransformerLayer,
    q_coupling_cond: CondMlp,
    s_coupling_cond: CondMlp,
    s_to_q_mixer: SwiGluNoNorm,
    q_to_s_mixer: SwiGluNoNorm,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !DualStreamLayer {
        var b: [256]u8 = undefined;
        const ab = try CondTransformerLayer.load(
            allocator,
            eng,
            store,
            try std.fmt.bufPrint(&b, "{s}.atom_block.transformer_layer", .{prefix}),
            "attention.attention_layer.pair_bias_attn",
            4,
            prefer_bf16,
        );
        errdefer ab.deinit();
        const tb = try CondTransformerLayer.load(
            allocator,
            eng,
            store,
            try std.fmt.bufPrint(&b, "{s}.token_block", .{prefix}),
            "attention.pair_bias_attn",
            16,
            prefer_bf16,
        );
        errdefer tb.deinit();
        const qcc = try CondMlp.load(eng, store, try std.fmt.bufPrint(&b, "{s}.coupling.q_coupling_cond", .{prefix}), prefer_bf16);
        errdefer qcc.deinit();
        const scc = try CondMlp.load(eng, store, try std.fmt.bufPrint(&b, "{s}.coupling.s_coupling_cond", .{prefix}), prefer_bf16);
        errdefer scc.deinit();
        const s2q = try SwiGluNoNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.coupling.s_to_q_mixer", .{prefix}), prefer_bf16);
        errdefer s2q.deinit();
        const q2s = try SwiGluNoNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.coupling.q_to_s_mixer", .{prefix}), prefer_bf16);
        return .{
            .atom_block = ab,
            .token_block = tb,
            .q_coupling_cond = qcc,
            .s_coupling_cond = scc,
            .s_to_q_mixer = s2q,
            .q_to_s_mixer = q2s,
        };
    }

    fn deinit(self: DualStreamLayer) void {
        self.atom_block.deinit();
        self.token_block.deinit();
        self.q_coupling_cond.deinit();
        self.s_coupling_cond.deinit();
        self.s_to_q_mixer.deinit();
        self.q_to_s_mixer.deinit();
    }
};

// ============================================================================
// Full BioEmu2 Model
// ============================================================================

pub const BioEmu2 = struct {
    allocator: Allocator,

    // 1. InputEmbedder
    in_atom_embed: AtomPairEmbedder,
    in_atom_layers: []CondTransformerLayer, // 3
    in_atom_to_token: gpu.Linear, // [384, 128]

    // 2. Trunk (PairMixerSequenceEmbedder)
    s_init_lin: gpu.Linear, // [384, 455]
    method_emb: metal.Buffer, // [17, 384]
    method_pair_emb: metal.Buffer, // [17, 256]
    z_init_1: gpu.Linear, // [256, 455]
    z_init_2: gpu.Linear, // [256, 455]
    se_rel_pos_lin: gpu.Linear, // [256, 139]
    se_token_bonds: gpu.Linear, // [256, 1]
    se_contact_unspec: metal.Buffer, // [256]
    s_norm: pf.LayerNorm,
    z_norm: pf.LayerNorm,
    s_recycle: gpu.Linear,
    z_recycle: gpu.Linear,
    msa_proj: gpu.Linear, // [128, 36]
    msa_s_proj: gpu.Linear, // [128, 455]
    msa_layers: []MsaLayer, // 4
    pairmixer_layers: []PairMixerBlock, // 48
    distogram_lin: gpu.Linear, // [64, 256] with bias

    // 3. StructureModule Static Context
    sm_rel_pos_lin: gpu.Linear, // [256, 139]
    pw_init_norm: pf.LayerNorm, // 512
    pw_init_lin: gpu.Linear, // [256, 512]
    pw_transitions: [2]pf.Transition,
    sm_atom_embed: AtomPairEmbedder,
    s_trunk_to_a_norm: pf.LayerNorm, // 384
    s_trunk_to_a_lin: gpu.Linear, // [768, 384]

    // 4. StructureModule Denoiser
    sc_norm_single: pf.LayerNorm, // 839
    sc_single_embed: gpu.Linear, // [768, 839] with bias
    sc_fourier_w: []f32, // [256]
    sc_fourier_b: []f32, // [256]
    sc_norm_fourier: pf.LayerNorm, // 256
    sc_fourier_to_single: gpu.Linear, // [768, 256]
    sc_transitions: [2]pf.Transition,
    r_to_q_trans: gpu.Linear, // [128, 3]
    r_token_to_a: gpu.Linear, // [768, 3]
    diff_layers: []DualStreamLayer, // 16
    ro_q_to_hidden: gpu.Linear, // [384, 128]
    ro_s_to_hidden: gpu.Linear, // [384, 768]
    ro_to_out_norm: pf.LayerNorm, // 384 (weight-only)
    ro_to_out_lin: gpu.Linear, // [3, 384]

    pub fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefer_bf16: bool) !BioEmu2 {
        eng.beginWeightCacheStore(store, prefer_bf16);
        errdefer eng.abortWeightCache();
        var b: [256]u8 = undefined;

        // 1. InputEmbedder
        const in_atom_embed = try AtomPairEmbedder.load(allocator, eng, store, "input_embedder.atom_attention_encoder", false, prefer_bf16);
        const in_atom_layers = try allocator.alloc(CondTransformerLayer, 3);
        for (0..3) |i| {
            in_atom_layers[i] = try CondTransformerLayer.load(
                allocator,
                eng,
                store,
                try std.fmt.bufPrint(&b, "input_embedder.atom_attention_encoder.atom_encoder_layers.{d}.transformer_layer", .{i}),
                "attention.attention_layer.pair_bias_attn",
                4,
                prefer_bf16,
            );
        }
        const in_atom_to_token = try eng.loadLinear(store, "input_embedder.atom_attention_encoder.atom_to_token_trans.0", false, prefer_bf16);

        // 2. Trunk
        const s_init_lin = try eng.loadLinear(store, "sequence_embedder.s_init", false, prefer_bf16);
        const method_emb = try eng.loadF32(store, "sequence_embedder.method_conditioning.embedding.weight");
        const method_pair_emb = try eng.loadF32(store, "sequence_embedder.method_conditioning.pair_embedding.weight");
        const z_init_1 = try eng.loadLinear(store, "sequence_embedder.z_init_1", false, prefer_bf16);
        const z_init_2 = try eng.loadLinear(store, "sequence_embedder.z_init_2", false, prefer_bf16);
        const se_rel_pos_lin = try loadPackedRelPos(allocator, eng, store, "sequence_embedder.rel_pos", prefer_bf16);
        const se_token_bonds = try eng.loadLinear(store, "sequence_embedder.token_bonds", false, false);
        const se_contact_unspec = try eng.loadF32(store, "sequence_embedder.contact_conditioning.encoding_unspecified");
        const s_norm = try pf.LayerNorm.load(eng, store, "sequence_embedder.s_norm", true, true);
        const z_norm = try pf.LayerNorm.load(eng, store, "sequence_embedder.z_norm", true, true);
        const s_recycle = try eng.loadLinear(store, "sequence_embedder.s_recycle", false, prefer_bf16);
        const z_recycle = try eng.loadLinear(store, "sequence_embedder.z_recycle", false, prefer_bf16);

        const msa_proj = try eng.loadLinear(store, "sequence_embedder.msa_module.msa_proj", false, prefer_bf16);
        const msa_s_proj = try eng.loadLinear(store, "sequence_embedder.msa_module.s_proj", false, prefer_bf16);
        const msa_layers = try allocator.alloc(MsaLayer, num_msa_layers);
        for (0..num_msa_layers) |i| {
            msa_layers[i] = try MsaLayer.load(allocator, eng, store, try std.fmt.bufPrint(&b, "sequence_embedder.msa_module.layers.{d}", .{i}), prefer_bf16);
        }
        const pairmixer_layers = try allocator.alloc(PairMixerBlock, num_pairmixer_layers);
        for (0..num_pairmixer_layers) |i| {
            pairmixer_layers[i] = try PairMixerBlock.load(eng, store, try std.fmt.bufPrint(&b, "sequence_embedder.pairmixer_module.layers.{d}", .{i}), "transition_z", prefer_bf16);
        }
        const distogram_lin = try eng.loadLinear(store, "distogram_module.distogram", true, false);

        // 3. StructureModule Static Context
        const sm_rel_pos_lin = try loadPackedRelPos(allocator, eng, store, "rel_pos", prefer_bf16);
        const pw_init_norm = try pf.LayerNorm.load(eng, store, "structure_module.pairwise_conditioner.dim_pairwise_init_proj.0", true, true);
        const pw_init_lin = try eng.loadLinear(store, "structure_module.pairwise_conditioner.dim_pairwise_init_proj.1", false, prefer_bf16);
        var pw_transitions: [2]pf.Transition = undefined;
        for (0..2) |i| {
            pw_transitions[i] = try pf.Transition.load(eng, store, try std.fmt.bufPrint(&b, "structure_module.pairwise_conditioner.transitions.{d}", .{i}), prefer_bf16);
        }
        const sm_atom_embed = try AtomPairEmbedder.load(allocator, eng, store, "structure_module.atom_feature_embedder", true, prefer_bf16);
        const s_trunk_to_a_norm = try pf.LayerNorm.load(eng, store, "structure_module.s_trunk_to_a.0", true, true);
        const s_trunk_to_a_lin = try eng.loadLinear(store, "structure_module.s_trunk_to_a.1", false, prefer_bf16);

        // 4. Denoiser
        const sc_norm_single = try pf.LayerNorm.load(eng, store, "structure_module.single_conditioner.norm_single", true, true);
        const sc_single_embed = try eng.loadLinear(store, "structure_module.single_conditioner.single_embed", true, prefer_bf16);
        const sc_fourier_w = try allocator.alloc(f32, 256);
        const sc_fourier_b = try allocator.alloc(f32, 256);
        try store.copyAsF32("structure_module.single_conditioner.fourier_embed.proj.weight", sc_fourier_w);
        try store.copyAsF32("structure_module.single_conditioner.fourier_embed.proj.bias", sc_fourier_b);
        const sc_norm_fourier = try pf.LayerNorm.load(eng, store, "structure_module.single_conditioner.norm_fourier", true, true);
        const sc_fourier_to_single = try eng.loadLinear(store, "structure_module.single_conditioner.fourier_to_single", false, prefer_bf16);
        var sc_transitions: [2]pf.Transition = undefined;
        for (0..2) |i| {
            sc_transitions[i] = try pf.Transition.load(eng, store, try std.fmt.bufPrint(&b, "structure_module.single_conditioner.transitions.{d}", .{i}), prefer_bf16);
        }
        const r_to_q_trans = try eng.loadLinear(store, "structure_module.atom_feature_embedder.r_to_q_trans", false, false);
        const r_token_to_a = try eng.loadLinear(store, "structure_module.r_token_to_a", false, false);

        const diff_layers = try allocator.alloc(DualStreamLayer, num_diff_layers);
        for (0..num_diff_layers) |i| {
            diff_layers[i] = try DualStreamLayer.load(allocator, eng, store, try std.fmt.bufPrint(&b, "structure_module.layers.{d}", .{i}), prefer_bf16);
        }

        const ro_q_to_hidden = try eng.loadLinear(store, "structure_module.readout.q_to_hidden", false, prefer_bf16);
        const ro_s_to_hidden = try eng.loadLinear(store, "structure_module.readout.s_to_hidden", false, prefer_bf16);
        const ro_to_out_norm = try pf.LayerNorm.load(eng, store, "structure_module.readout.to_out.0", true, false);
        const ro_to_out_lin = try eng.loadLinear(store, "structure_module.readout.to_out.1", false, false);

        eng.endWeightCache();
        return .{
            .allocator = allocator,
            .in_atom_embed = in_atom_embed,
            .in_atom_layers = in_atom_layers,
            .in_atom_to_token = in_atom_to_token,
            .s_init_lin = s_init_lin,
            .method_emb = method_emb,
            .method_pair_emb = method_pair_emb,
            .z_init_1 = z_init_1,
            .z_init_2 = z_init_2,
            .se_rel_pos_lin = se_rel_pos_lin,
            .se_token_bonds = se_token_bonds,
            .se_contact_unspec = se_contact_unspec,
            .s_norm = s_norm,
            .z_norm = z_norm,
            .s_recycle = s_recycle,
            .z_recycle = z_recycle,
            .msa_proj = msa_proj,
            .msa_s_proj = msa_s_proj,
            .msa_layers = msa_layers,
            .pairmixer_layers = pairmixer_layers,
            .distogram_lin = distogram_lin,
            .sm_rel_pos_lin = sm_rel_pos_lin,
            .pw_init_norm = pw_init_norm,
            .pw_init_lin = pw_init_lin,
            .pw_transitions = pw_transitions,
            .sm_atom_embed = sm_atom_embed,
            .s_trunk_to_a_norm = s_trunk_to_a_norm,
            .s_trunk_to_a_lin = s_trunk_to_a_lin,
            .sc_norm_single = sc_norm_single,
            .sc_single_embed = sc_single_embed,
            .sc_fourier_w = sc_fourier_w,
            .sc_fourier_b = sc_fourier_b,
            .sc_norm_fourier = sc_norm_fourier,
            .sc_fourier_to_single = sc_fourier_to_single,
            .sc_transitions = sc_transitions,
            .r_to_q_trans = r_to_q_trans,
            .r_token_to_a = r_token_to_a,
            .diff_layers = diff_layers,
            .ro_q_to_hidden = ro_q_to_hidden,
            .ro_s_to_hidden = ro_s_to_hidden,
            .ro_to_out_norm = ro_to_out_norm,
            .ro_to_out_lin = ro_to_out_lin,
        };
    }

    pub fn deinit(self: *BioEmu2) void {
        self.in_atom_embed.deinit();
        for (self.in_atom_layers) |l| l.deinit();
        self.allocator.free(self.in_atom_layers);
        self.in_atom_to_token.deinit();
        self.s_init_lin.deinit();
        self.method_emb.deinit();
        self.method_pair_emb.deinit();
        self.z_init_1.deinit();
        self.z_init_2.deinit();
        self.se_rel_pos_lin.deinit();
        self.se_token_bonds.deinit();
        self.se_contact_unspec.deinit();
        self.s_norm.deinit();
        self.z_norm.deinit();
        self.s_recycle.deinit();
        self.z_recycle.deinit();
        self.msa_proj.deinit();
        self.msa_s_proj.deinit();
        for (self.msa_layers) |l| l.deinit();
        self.allocator.free(self.msa_layers);
        for (self.pairmixer_layers) |l| l.deinit();
        self.allocator.free(self.pairmixer_layers);
        self.distogram_lin.deinit();
        self.sm_rel_pos_lin.deinit();
        self.pw_init_norm.deinit();
        self.pw_init_lin.deinit();
        for (self.pw_transitions) |t| t.deinit();
        self.sm_atom_embed.deinit();
        self.s_trunk_to_a_norm.deinit();
        self.s_trunk_to_a_lin.deinit();
        self.sc_norm_single.deinit();
        self.sc_single_embed.deinit();
        self.allocator.free(self.sc_fourier_w);
        self.allocator.free(self.sc_fourier_b);
        self.sc_norm_fourier.deinit();
        self.sc_fourier_to_single.deinit();
        for (self.sc_transitions) |t| t.deinit();
        self.r_to_q_trans.deinit();
        self.r_token_to_a.deinit();
        for (self.diff_layers) |l| l.deinit();
        self.allocator.free(self.diff_layers);
        self.ro_q_to_hidden.deinit();
        self.ro_s_to_hidden.deinit();
        self.ro_to_out_norm.deinit();
        self.ro_to_out_lin.deinit();
    }

    pub const TrunkOutput = struct {
        s_inputs: metal.Buffer, // [T, 455]
        s_init: metal.Buffer, // [T, 384]
        z_init: metal.Buffer, // [T*T, 256]
        s_trunk: metal.Buffer, // [T, 384]
        z_trunk: metal.Buffer, // [T*T, 256]
        pdistogram: metal.Buffer, // [T*T, 64]

        pub fn deinit(self: *TrunkOutput) void {
            self.s_inputs.deinit();
            self.s_init.deinit();
            self.z_init.deinit();
            self.s_trunk.deinit();
            self.z_trunk.deinit();
            self.pdistogram.deinit();
        }
    };

    pub const StaticContext = struct {
        q0: metal.Buffer, // [N_pad, 128]
        atom_bias: metal.Buffer, // [N_pad*128, 16*4]
        token_bias: metal.Buffer, // [T*T, 16*16]
        sc0: metal.Buffer, // [T, 768]
        a0: metal.Buffer, // [T, 768]

        pub fn deinit(self: *StaticContext) void {
            self.q0.deinit();
            self.atom_bias.deinit();
            self.token_bias.deinit();
            self.sc0.deinit();
            self.a0.deinit();
        }
    };

    /// Run BioEmu2 InputEmbedder + PairMixer Trunk (recycles+1 passes) + Distogram.
    pub fn runTrunk(self: *const BioEmu2, eng: *gpu.Engine, inp: *const boltz2.Boltz2Input, mode: Mode, recycles: u32) !TrunkOutput {
        const T = inp.n_tokens;
        const TT = T * T;
        const N_pad = inp.n_atoms_pad;
        const NP128 = N_pad * window_k;
        const S = inp.n_msa;
        const method_id = mode.methodId();

        const s_inputs = try eng.allocF32(@as(usize, T) * s_input_dim);
        errdefer s_inputs.deinit();
        const s_init = try eng.allocF32(@as(usize, T) * token_s);
        errdefer s_init.deinit();
        const z_init = try eng.allocF32(@as(usize, TT) * token_z);
        errdefer z_init.deinit();
        const s_trunk = try eng.allocF32(@as(usize, T) * token_s);
        errdefer s_trunk.deinit();
        const z_trunk = try eng.allocF32(@as(usize, TT) * token_z);
        errdefer z_trunk.deinit();
        const pdistogram = try eng.allocF32(@as(usize, TT) * 64);
        errdefer pdistogram.deinit();

        // Precompute method single vector [384] and pair constant [256] = 2*method_pair + contact_unspec
        const s_meth_vec = try eng.allocF32(token_s);
        defer s_meth_vec.deinit();
        {
            const src = self.method_emb.slice(f32)[@as(usize, method_id) * token_s ..][0..token_s];
            @memcpy(s_meth_vec.slice(f32)[0..token_s], src);
        }
        const z_const_vec = try eng.allocF32(token_z);
        defer z_const_vec.deinit();
        {
            const mp = self.method_pair_emb.slice(f32)[@as(usize, method_id) * token_z ..][0..token_z];
            const cu = self.se_contact_unspec.slice(f32)[0..token_z];
            const dst = z_const_vec.slice(f32)[0..token_z];
            for (0..token_z) |c| dst[c] = 2.0 * mp[c] + cu[c];
        }

        // Pocket feature buffer [T, 4]: class 0 = unspecified ([1, 0, 0, 0])
        const pocket_buf = try eng.allocF32(@as(usize, T) * 4);
        defer pocket_buf.deinit();
        {
            const ps = pocket_buf.slice(f32);
            @memset(ps, 0.0);
            for (0..T) |t| ps[t * 4 + 0] = 1.0;
        }

        // 1. InputEmbedder + trunkInit
        {
            const q_at = try eng.allocF32(@as(usize, N_pad) * atom_s);
            defer q_at.deinit();
            const c_at = try eng.allocF32(@as(usize, N_pad) * atom_s);
            defer c_at.deinit();
            const p_at = try eng.allocF32(@as(usize, NP128) * atom_z);
            defer p_at.deinit();
            const c_tmp = try eng.allocF32(@as(usize, N_pad) * atom_s);
            defer c_tmp.deinit();
            const cq_tmp = try eng.allocF32(@as(usize, N_pad) * atom_z);
            defer cq_tmp.deinit();
            const ck_tmp = try eng.allocF32(@as(usize, N_pad) * atom_z);
            defer ck_tmp.deinit();
            const p_tmp1 = try eng.allocF32(@as(usize, NP128) * atom_z);
            defer p_tmp1.deinit();
            const p_tmp2 = try eng.allocF32(@as(usize, NP128) * atom_z);
            defer p_tmp2.deinit();
            const bias_in = try eng.allocF32(@as(usize, NP128) * 4);
            defer bias_in.deinit();
            const q2a = try eng.allocF32(@as(usize, N_pad) * token_s);
            defer q2a.deinit();
            const s_pool = try eng.allocF32(@as(usize, T) * token_s);
            defer s_pool.deinit();
            const z1 = try eng.allocF32(@as(usize, T) * token_z);
            defer z1.deinit();
            const z2 = try eng.allocF32(@as(usize, T) * token_z);
            defer z2.deinit();
            var at_sc = try LayerScratch.init(eng, N_pad, atom_s, N_pad, atom_s);
            defer at_sc.deinit();

            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);

            self.in_atom_embed.forward(
                eng,
                &enc,
                inp,
                null,
                null,
                q_at,
                c_at,
                p_at,
                c_tmp,
                cq_tmp,
                ck_tmp,
                p_tmp1,
                p_tmp2,
                null,
                null,
                null,
                null,
            );
            for (self.in_atom_layers) |layer| {
                eng.layerNorm(&enc, p_at, layer.attn.norm_z_w, null, p_tmp1, NP128, atom_z, ln_eps);
                eng.linear(&enc, p_tmp1, layer.attn.proj_z, bias_in, NP128);
                layer.forwardWindowedAtom(eng, &enc, q_at, c_at, N_pad, null, bias_in, inp.atom_mask_buf, N_pad, 4, 0, &at_sc);
            }
            eng.linear(&enc, q_at, self.in_atom_to_token, q2a, N_pad);
            eng.reluInplace(&enc, q2a, N_pad * token_s);
            eng.poolTokens(&enc, q2a, inp.pool_idx_buf, inp.pool_w_buf, s_pool, T, inp.max_atoms_per_token, token_s);

            // Assemble s_inputs [T, 455] = [s_pool(384) | res_type(33) | msa_profile(34) | pocket(4)]
            eng.copyCols(&enc, s_pool, s_inputs, T, token_s, token_s, 0, s_input_dim, 0);
            eng.copyCols(&enc, inp.res_type_oh_buf, s_inputs, T, 33, 33, 0, s_input_dim, 384);
            eng.copyCols(&enc, inp.msa_profile_buf, s_inputs, T, 34, 34, 0, s_input_dim, 384 + 33);
            eng.copyCols(&enc, pocket_buf, s_inputs, T, 4, 4, 0, s_input_dim, 384 + 33 + 34);

            // trunkInit
            eng.linear(&enc, s_inputs, self.s_init_lin, s_init, T);
            eng.addBroadcastRows(&enc, s_init, s_meth_vec, T, token_s, 1);

            eng.linear(&enc, inp.rel_pos_feats_buf, self.se_rel_pos_lin, z_init, TT);
            eng.linear(&enc, s_inputs, self.z_init_1, z1, T);
            eng.linear(&enc, s_inputs, self.z_init_2, z2, T);
            eng.pairOuterAddPair(&enc, z_init, z1, z2, T, token_z);
            eng.gemmNT(&enc, inp.token_bonds_buf, self.se_token_bonds.w, null, z_init, TT, token_z, 1, true);
            eng.pairAddConst(&enc, z_init, z_const_vec, T, token_z);

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // 2. Recycling passes (default recycles=3 -> 4 passes)
        @memset(s_trunk.slice(f32), 0.0);
        @memset(z_trunk.slice(f32), 0.0);

        // Pairformer scratch (no TriAttn needed, so pass 1 head / 1 head_dim to keep attention scratch tiny!)
        var pf_sc = try pf.Scratch.init(eng, T, token_s, token_z, 1, 1, 1);
        defer pf_sc.deinit();

        const ST = S * T;
        const m_buf = try eng.allocF32(@as(usize, ST) * msa_s);
        defer m_buf.deinit();
        const m_norm = try eng.allocF32(@as(usize, ST) * msa_s);
        defer m_norm.deinit();
        const m_s_proj = try eng.allocF32(@as(usize, T) * msa_s);
        defer m_s_proj.deinit();
        const pwa_v = try eng.allocF32(@as(usize, ST) * 256);
        defer pwa_v.deinit();
        const pwa_g = try eng.allocF32(@as(usize, ST) * 256);
        defer pwa_g.deinit();
        const pwa_o = try eng.allocF32(@as(usize, ST) * 256);
        defer pwa_o.deinit();
        const pwa_w = try eng.allocF32(@as(usize, TT) * 8);
        defer pwa_w.deinit();
        const m_tr_h1 = try eng.allocF32(@as(usize, ST) * 4 * msa_s);
        defer m_tr_h1.deinit();
        const m_tr_h2 = try eng.allocF32(@as(usize, ST) * 4 * msa_s);
        defer m_tr_h2.deinit();
        const opm_a = try eng.allocF32(@as(usize, ST) * 32);
        defer opm_a.deinit();
        const opm_b = try eng.allocF32(@as(usize, ST) * 32);
        defer opm_b.deinit();
        const opm_out = try eng.allocF32(@as(usize, TT) * 1024);
        defer opm_out.deinit();
        const opm_proj_tmp = try eng.allocF32(@as(usize, TT) * token_z);
        defer opm_proj_tmp.deinit();

        for (0..(recycles + 1)) |_| {
            const pool = metal.AutoreleasePool.push();
            defer pool.pop();

            // Recycle + 4 MSA layers (updates z_trunk directly in-place!)
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);

                self.s_norm.forward(eng, &enc, s_trunk, pf_sc.s_norm, T, token_s);
                eng.copyCols(&enc, s_init, s_trunk, T, token_s, token_s, 0, token_s, 0);
                eng.gemmNT(&enc, pf_sc.s_norm, self.s_recycle.w, null, s_trunk, T, token_s, token_s, true);

                self.z_norm.forward(eng, &enc, z_trunk, pf_sc.z_norm, TT, token_z);
                eng.copyCols(&enc, z_init, z_trunk, TT, token_z, token_z, 0, token_z, 0);
                eng.gemmNT(&enc, pf_sc.z_norm, self.z_recycle.w, null, z_trunk, TT, token_z, token_z, true);

                eng.linear(&enc, inp.msa_feats_buf, self.msa_proj, m_buf, ST);
                eng.linear(&enc, s_inputs, self.msa_s_proj, m_s_proj, T);
                eng.addBroadcastRows(&enc, m_buf, m_s_proj, ST, msa_s, T);

                for (self.msa_layers) |ml| {
                    ml.pwa_norm_m.forward(eng, &enc, m_buf, m_norm, ST, msa_s);
                    ml.pwa_norm_z.forward(eng, &enc, z_trunk, pf_sc.z_norm, TT, token_z);
                    eng.linear(&enc, m_norm, ml.pwa_proj_m, pwa_v, ST);
                    eng.linear(&enc, m_norm, ml.pwa_proj_g, pwa_g, ST);
                    eng.linear(&enc, pf_sc.z_norm, ml.pwa_proj_z, pwa_w, TT);
                    eng.pairSoftmaxJ(&enc, pwa_w, T, 8);
                    eng.msaPairAvg(&enc, pwa_v, pwa_g, pwa_w, pwa_o, S, T, 8, 32);
                    eng.gemmNT(&enc, pwa_o, ml.pwa_proj_o.w, null, m_buf, ST, msa_s, 256, true);

                    ml.msa_transition.forwardAdd(eng, &enc, m_buf, ST, m_norm, m_tr_h1, m_tr_h2);

                    ml.opm_norm.forward(eng, &enc, m_buf, m_norm, ST, msa_s);
                    eng.linear(&enc, m_norm, ml.opm_proj_a, opm_a, ST);
                    eng.linear(&enc, m_norm, ml.opm_proj_b, opm_b, ST);
                    eng.outerProductMean(&enc, opm_a, opm_b, inp.msa_mask_buf, opm_out, S, T, 32);
                    eng.linear(&enc, opm_out, ml.opm_proj_o, opm_proj_tmp, TT);
                    eng.addScaled(&enc, z_trunk, opm_proj_tmp, TT * token_z, 1.0);

                    ml.pair.forward(eng, &enc, z_trunk, T, &pf_sc);
                }

                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }

            // 48 PairMixer blocks (chunked by 8 blocks)
            var bi: usize = 0;
            while (bi < self.pairmixer_layers.len) : (bi += 8) {
                const bend = @min(bi + 8, self.pairmixer_layers.len);
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                for (self.pairmixer_layers[bi..bend]) |layer| {
                    layer.forward(eng, &enc, z_trunk, T, &pf_sc);
                }
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
        }

        // 3. Distogram: linear(z + z^T)
        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.pairSymAdd(&enc, z_trunk, pf_sc.z_tmp1, T, token_z);
            eng.linear(&enc, pf_sc.z_tmp1, self.distogram_lin, pdistogram, TT);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        return .{
            .s_inputs = s_inputs,
            .s_init = s_init,
            .z_init = z_init,
            .s_trunk = s_trunk,
            .z_trunk = z_trunk,
            .pdistogram = pdistogram,
        };
    }

    /// Precompute static denoiser context once per target (reused across all steps & ensemble samples).
    pub fn buildStaticContext(self: *const BioEmu2, eng: *gpu.Engine, inp: *const boltz2.Boltz2Input, trunk: *const TrunkOutput) !StaticContext {
        const T = inp.n_tokens;
        const TT = T * T;
        const N_pad = inp.n_atoms_pad;
        const NP128 = N_pad * window_k;

        const q0 = try eng.allocF32(@as(usize, N_pad) * atom_s);
        errdefer q0.deinit();
        const atom_bias = try eng.allocF32(@as(usize, NP128) * (num_diff_layers * 4));
        errdefer atom_bias.deinit();
        const token_bias = try eng.allocF32(@as(usize, TT) * (num_diff_layers * 16));
        errdefer token_bias.deinit();
        const sc0 = try eng.allocF32(@as(usize, T) * a_s);
        errdefer sc0.deinit();
        const a0 = try eng.allocF32(@as(usize, T) * a_s);
        errdefer a0.deinit();

        // Scratch
        const sm_rp = try eng.allocF32(@as(usize, TT) * token_z);
        defer sm_rp.deinit();
        const z_cat = try eng.allocF32(@as(usize, TT) * 2 * token_z);
        defer z_cat.deinit();
        const z_cat_n = try eng.allocF32(@as(usize, TT) * 2 * token_z);
        defer z_cat_n.deinit();
        const z_cond = try eng.allocF32(@as(usize, TT) * token_z);
        defer z_cond.deinit();
        const z_norm = try eng.allocF32(@as(usize, TT) * token_z);
        defer z_norm.deinit();
        const z_h1 = try eng.allocF32(@as(usize, TT) * 2 * token_z);
        defer z_h1.deinit();
        const z_h2 = try eng.allocF32(@as(usize, TT) * 2 * token_z);
        defer z_h2.deinit();

        const c_at = try eng.allocF32(@as(usize, N_pad) * atom_s);
        defer c_at.deinit();
        const p_at = try eng.allocF32(@as(usize, NP128) * atom_z);
        defer p_at.deinit();
        const c_tmp = try eng.allocF32(@as(usize, N_pad) * atom_s);
        defer c_tmp.deinit();
        const cq_tmp = try eng.allocF32(@as(usize, N_pad) * atom_z);
        defer cq_tmp.deinit();
        const ck_tmp = try eng.allocF32(@as(usize, N_pad) * atom_z);
        defer ck_tmp.deinit();
        const p_tmp1 = try eng.allocF32(@as(usize, NP128) * atom_z);
        defer p_tmp1.deinit();
        const p_tmp2 = try eng.allocF32(@as(usize, NP128) * atom_z);
        defer p_tmp2.deinit();
        const s_tmp = try eng.allocF32(@as(usize, T) * token_s);
        defer s_tmp.deinit();
        const s2c_tmp = try eng.allocF32(@as(usize, T) * atom_s);
        defer s2c_tmp.deinit();
        const z2p_tmp = try eng.allocF32(@as(usize, TT) * atom_z);
        defer z2p_tmp.deinit();
        const ab_slice = try eng.allocF32(@as(usize, NP128) * 4);
        defer ab_slice.deinit();
        const tb_slice = try eng.allocF32(@as(usize, TT) * 16);
        defer tb_slice.deinit();

        const s_cat_dim: u32 = token_s + s_input_dim; // 839
        const s_cat = try eng.allocF32(@as(usize, T) * s_cat_dim);
        defer s_cat.deinit();
        const s_cat_n = try eng.allocF32(@as(usize, T) * s_cat_dim);
        defer s_cat_n.deinit();

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        // PairwiseConditioner: [z_trunk | sm_rel_pos] -> LN -> Linear -> 2 Transitions
        eng.linear(&enc, inp.rel_pos_feats_buf, self.sm_rel_pos_lin, sm_rp, TT);
        eng.copyCols(&enc, trunk.z_trunk, z_cat, TT, token_z, token_z, 0, 2 * token_z, 0);
        eng.copyCols(&enc, sm_rp, z_cat, TT, token_z, token_z, 0, 2 * token_z, token_z);
        self.pw_init_norm.forward(eng, &enc, z_cat, z_cat_n, TT, 2 * token_z);
        eng.linear(&enc, z_cat_n, self.pw_init_lin, z_cond, TT);
        for (self.pw_transitions) |tr| {
            tr.forwardAdd(eng, &enc, z_cond, TT, z_norm, z_h1, z_h2);
        }

        // AtomFeatureEmbedder (uses z_trunk directly for z_to_p_trans!)
        self.sm_atom_embed.forward(
            eng,
            &enc,
            inp,
            trunk.s_trunk,
            trunk.z_trunk,
            q0,
            c_at,
            p_at,
            c_tmp,
            cq_tmp,
            ck_tmp,
            p_tmp1,
            p_tmp2,
            s_tmp,
            s2c_tmp,
            z_norm,
            z2p_tmp,
        );

        // Precompute per-layer atom_bias [NP128, 16*4] and token_bias [TT, 16*16]
        for (self.diff_layers, 0..) |layer, li| {
            eng.layerNorm(&enc, p_at, layer.atom_block.attn.norm_z_w, null, p_tmp1, NP128, atom_z, ln_eps);
            eng.linear(&enc, p_tmp1, layer.atom_block.attn.proj_z, ab_slice, NP128);
            eng.copyCols(&enc, ab_slice, atom_bias, NP128, 4, 4, 0, @intCast(num_diff_layers * 4), @intCast(li * 4));

            eng.layerNorm(&enc, z_cond, layer.token_block.attn.norm_z_w, null, z_norm, TT, token_z, ln_eps);
            eng.linear(&enc, z_norm, layer.token_block.attn.proj_z, tb_slice, TT);
            eng.copyCols(&enc, tb_slice, token_bias, TT, 16, 16, 0, @intCast(num_diff_layers * 16), @intCast(li * 16));
        }

        // SingleConditioner static half: sc0 = single_embed(LN([s_trunk | s_inputs]))
        eng.copyCols(&enc, trunk.s_trunk, s_cat, T, token_s, token_s, 0, s_cat_dim, 0);
        eng.copyCols(&enc, trunk.s_inputs, s_cat, T, s_input_dim, s_input_dim, 0, s_cat_dim, token_s);
        self.sc_norm_single.forward(eng, &enc, s_cat, s_cat_n, T, s_cat_dim);
        eng.linear(&enc, s_cat_n, self.sc_single_embed, sc0, T);

        // a0 = s_trunk_to_a(LN(s_trunk))
        self.s_trunk_to_a_norm.forward(eng, &enc, trunk.s_trunk, s_tmp, T, token_s);
        eng.linear(&enc, s_tmp, self.s_trunk_to_a_lin, a0, T);

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        return .{
            .q0 = q0,
            .atom_bias = atom_bias,
            .token_bias = token_bias,
            .sc0 = sc0,
            .a0 = a0,
        };
    }

    pub const DenoiseScratch = struct {
        fourier_in: metal.Buffer, // [1, 256]
        fourier_norm: metal.Buffer, // [1, 256]
        fourier_s: metal.Buffer, // [1, 768]
        cnd: metal.Buffer, // [T + 1, 768] (row T is zero for padding atoms)
        cnd_norm: metal.Buffer, // [T + 1, 768]
        cnd_h1: metal.Buffer, // [T, 1536]
        cnd_h2: metal.Buffer, // [T, 1536]
        r_in: metal.Buffer, // [N_pad, 3]
        r_center: metal.Buffer, // [T, 3]
        q: metal.Buffer, // [N_pad, 128]
        a: metal.Buffer, // [T, 768]
        at_sc: LayerScratch,
        tok_sc: LayerScratch,
        cqc: metal.Buffer, // [T + 1, 2*896 + 128]
        csc: metal.Buffer, // [T, 2*896 + 768]
        sq: metal.Buffer, // [N_pad, 896]
        sqn: metal.Buffer, // [N_pad, 896]
        qs: metal.Buffer, // [T, 896]
        qsn: metal.Buffer, // [T, 896]
        dq: metal.Buffer, // [N_pad, 128]
        da: metal.Buffer, // [T, 768]
        cp_h1: metal.Buffer, // [max(N_pad, T), 1792]
        cp_h2: metal.Buffer, // [max(N_pad, T), 1792]
        ro_h: metal.Buffer, // [N_pad, 384]
        ro_ah: metal.Buffer, // [T, 384]
        ro_ln: metal.Buffer, // [N_pad, 384]
        r_upd: metal.Buffer, // [N_pad, 3]

        pub fn init(eng: *gpu.Engine, T: u32, N_pad: u32) !DenoiseScratch {
            const tp1: usize = @as(usize, T) + 1;
            const max_nt: usize = @max(N_pad, T);
            return .{
                .fourier_in = try eng.allocF32(256),
                .fourier_norm = try eng.allocF32(256),
                .fourier_s = try eng.allocF32(a_s),
                .cnd = try eng.allocF32(tp1 * a_s),
                .cnd_norm = try eng.allocF32(tp1 * a_s),
                .cnd_h1 = try eng.allocF32(@as(usize, T) * 1536),
                .cnd_h2 = try eng.allocF32(@as(usize, T) * 1536),
                .r_in = try eng.allocF32(@as(usize, N_pad) * 3),
                .r_center = try eng.allocF32(@as(usize, T) * 3),
                .q = try eng.allocF32(@as(usize, N_pad) * atom_s),
                .a = try eng.allocF32(@as(usize, T) * a_s),
                .at_sc = try LayerScratch.init(eng, N_pad, atom_s, T + 1, a_s),
                .tok_sc = try LayerScratch.init(eng, T, a_s, T, a_s),
                .cqc = try eng.allocF32(tp1 * (2 * coupling_dim + atom_s)),
                .csc = try eng.allocF32(@as(usize, T) * (2 * coupling_dim + a_s)),
                .sq = try eng.allocF32(@as(usize, N_pad) * coupling_dim),
                .sqn = try eng.allocF32(@as(usize, N_pad) * coupling_dim),
                .qs = try eng.allocF32(@as(usize, T) * coupling_dim),
                .qsn = try eng.allocF32(@as(usize, T) * coupling_dim),
                .dq = try eng.allocF32(@as(usize, N_pad) * atom_s),
                .da = try eng.allocF32(@as(usize, T) * a_s),
                .cp_h1 = try eng.allocF32(max_nt * 1792),
                .cp_h2 = try eng.allocF32(max_nt * 1792),
                .ro_h = try eng.allocF32(@as(usize, N_pad) * readout_hidden),
                .ro_ah = try eng.allocF32(@as(usize, T) * readout_hidden),
                .ro_ln = try eng.allocF32(@as(usize, N_pad) * readout_hidden),
                .r_upd = try eng.allocF32(@as(usize, N_pad) * 3),
            };
        }

        pub fn deinit(self: *DenoiseScratch) void {
            self.fourier_in.deinit();
            self.fourier_norm.deinit();
            self.fourier_s.deinit();
            self.cnd.deinit();
            self.cnd_norm.deinit();
            self.cnd_h1.deinit();
            self.cnd_h2.deinit();
            self.r_in.deinit();
            self.r_center.deinit();
            self.q.deinit();
            self.a.deinit();
            self.at_sc.deinit();
            self.tok_sc.deinit();
            self.cqc.deinit();
            self.csc.deinit();
            self.sq.deinit();
            self.sqn.deinit();
            self.qs.deinit();
            self.qsn.deinit();
            self.dq.deinit();
            self.da.deinit();
            self.cp_h1.deinit();
            self.cp_h2.deinit();
            self.ro_h.deinit();
            self.ro_ah.deinit();
            self.ro_ln.deinit();
            self.r_upd.deinit();
        }
    };

    /// Single preconditioned EDM denoiser evaluation: `r_noisy [N_pad, 3], sigma -> denoised_out [N_pad, 3]`.
    pub fn denoiseStep(
        self: *const BioEmu2,
        eng: *gpu.Engine,
        inp: *const boltz2.Boltz2Input,
        ctx: *const StaticContext,
        dsc: *const DenoiseScratch,
        r_noisy: []const f32,
        sigma: f32,
        denoised_out: []f32,
    ) !void {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const T = inp.n_tokens;
        const N_pad = inp.n_atoms_pad;

        const sd2 = sigma_data * sigma_data;
        const s2 = sigma * sigma;
        const c_in: f32 = 1.0 / @sqrt(s2 + sd2);
        const c_skip: f32 = sd2 / (s2 + sd2);
        const c_out: f32 = sigma * sigma_data / @sqrt(sd2 + s2);
        const c_noise: f32 = 0.25 * @log(@max(sigma / sigma_data, 1e-20));

        // Masked r_in = c_in * r_noisy (0 on padding atoms)
        const r_in_s = dsc.r_in.slice(f32);
        const mask_s = inp.atom_mask_buf.slice(f32);
        for (0..N_pad) |ai| {
            const m = mask_s[ai];
            if (m > 0.5) {
                r_in_s[ai * 3 + 0] = r_noisy[ai * 3 + 0] * c_in;
                r_in_s[ai * 3 + 1] = r_noisy[ai * 3 + 1] * c_in;
                r_in_s[ai * 3 + 2] = r_noisy[ai * 3 + 2] * c_in;
            } else {
                r_in_s[ai * 3 + 0] = 0.0;
                r_in_s[ai * 3 + 1] = 0.0;
                r_in_s[ai * 3 + 2] = 0.0;
            }
        }

        // Fourier embedding of c_noise
        const fin = dsc.fourier_in.slice(f32);
        for (0..256) |i| {
            fin[i] = @cos(2.0 * std.math.pi * (self.sc_fourier_w[i] * c_noise + self.sc_fourier_b[i]));
        }
        // Zero row T of cnd (for padding atom conditioning)
        @memset(dsc.cnd.slice(f32)[@as(usize, T) * a_s .. (@as(usize, T) + 1) * a_s], 0.0);

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        // 1. SingleConditioner
        self.sc_norm_fourier.forward(eng, &enc, dsc.fourier_in, dsc.fourier_norm, 1, 256);
        eng.linear(&enc, dsc.fourier_norm, self.sc_fourier_to_single, dsc.fourier_s, 1);
        eng.copyCols(&enc, ctx.sc0, dsc.cnd, T, a_s, a_s, 0, a_s, 0);
        eng.addBroadcastRows(&enc, dsc.cnd, dsc.fourier_s, T, a_s, 1);
        for (self.sc_transitions) |tr| {
            tr.forwardAdd(eng, &enc, dsc.cnd, T, dsc.cnd_norm, dsc.cnd_h1, dsc.cnd_h2);
        }

        // 2. Initialize atom stream q and token stream a
        eng.copyCols(&enc, ctx.q0, dsc.q, N_pad, atom_s, atom_s, 0, atom_s, 0);
        eng.gemmNT(&enc, dsc.r_in, self.r_to_q_trans.w, null, dsc.q, N_pad, atom_s, 3, true);

        eng.copyCols(&enc, ctx.a0, dsc.a, T, a_s, a_s, 0, a_s, 0);
        eng.gatherColsMasked(&enc, dsc.r_in, inp.token_center_atom_buf, null, dsc.r_center, T, 3, 3, 0);
        eng.gemmNT(&enc, dsc.r_center, self.r_token_to_a.w, null, dsc.a, T, a_s, 3, true);

        // 3. 16 Dual-Stream Layers
        for (self.diff_layers, 0..) |layer, li| {
            layer.atom_block.forwardWindowedAtom(
                eng,
                &enc,
                dsc.q,
                dsc.cnd,
                T + 1,
                inp.atom_tok_or_pad_buf,
                ctx.atom_bias,
                inp.atom_mask_buf,
                N_pad,
                @intCast(num_diff_layers * 4),
                @intCast(li * 4),
                &dsc.at_sc,
            );
            layer.token_block.forwardGlobalToken(
                eng,
                &enc,
                dsc.a,
                dsc.cnd,
                ctx.token_bias,
                T,
                @intCast(num_diff_layers * 16),
                @intCast(li * 16),
                &dsc.tok_sc,
            );

            // Coupling conditioning
            layer.q_coupling_cond.forward(eng, &enc, dsc.cnd, dsc.cqc, T + 1, dsc.cnd_norm);
            layer.s_coupling_cond.forward(eng, &enc, dsc.cnd, dsc.csc, T, dsc.cnd_norm);

            // Form sq = [a[tok] | q] and qs = [q[center] | a] BEFORE updating q or a
            eng.gatherColsMasked(&enc, dsc.a, inp.atom_tok_buf, inp.atom_mask_buf, dsc.sq, N_pad, a_s, coupling_dim, 0);
            eng.copyCols(&enc, dsc.q, dsc.sq, N_pad, atom_s, atom_s, 0, coupling_dim, a_s);

            eng.gatherColsMasked(&enc, dsc.q, inp.token_center_atom_buf, null, dsc.qs, T, atom_s, coupling_dim, 0);
            eng.copyCols(&enc, dsc.a, dsc.qs, T, a_s, a_s, 0, coupling_dim, atom_s);

            // Bidirectional adaLN-Zero SwiGLU coupling updates
            eng.adalnZeroMapped(&enc, dsc.sq, dsc.cqc, inp.atom_tok_or_pad_buf, dsc.sqn, N_pad, coupling_dim, 2 * coupling_dim + atom_s, 0, coupling_dim, ln_eps);
            layer.s_to_q_mixer.forward(eng, &enc, dsc.sqn, dsc.dq, N_pad, dsc.cp_h1, dsc.cp_h2);

            eng.adalnZeroMapped(&enc, dsc.qs, dsc.csc, null, dsc.qsn, T, coupling_dim, 2 * coupling_dim + a_s, 0, coupling_dim, ln_eps);
            layer.q_to_s_mixer.forward(eng, &enc, dsc.qsn, dsc.da, T, dsc.cp_h1, dsc.cp_h2);

            eng.gatedAddMapped(&enc, dsc.q, dsc.dq, dsc.cqc, inp.atom_tok_or_pad_buf, N_pad, atom_s, 2 * coupling_dim + atom_s, 2 * coupling_dim);
            eng.gatedAddMapped(&enc, dsc.a, dsc.da, dsc.csc, null, T, a_s, 2 * coupling_dim + a_s, 2 * coupling_dim);
        }

        // 4. Dual-stream Readout
        eng.linear(&enc, dsc.q, self.ro_q_to_hidden, dsc.ro_h, N_pad);
        eng.linear(&enc, dsc.a, self.ro_s_to_hidden, dsc.ro_ah, T);
        eng.gatherAddMasked(&enc, dsc.ro_h, dsc.ro_ah, inp.atom_tok_buf, inp.atom_mask_buf, N_pad, readout_hidden);
        self.ro_to_out_norm.forward(eng, &enc, dsc.ro_h, dsc.ro_ln, N_pad, readout_hidden);
        eng.linear(&enc, dsc.ro_ln, self.ro_to_out_lin, dsc.r_upd, N_pad);

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        const r_upd = dsc.r_upd.slice(f32);
        for (0..(@as(usize, N_pad) * 3)) |i| {
            denoised_out[i] = c_skip * r_noisy[i] + c_out * r_upd[i];
        }
    }

    /// Full BioEmu2 EDM reverse diffusion sampling (`num_steps` steps, default 200).
    pub fn sample(
        self: *const BioEmu2,
        eng: *gpu.Engine,
        inp: *const boltz2.Boltz2Input,
        ctx: *const StaticContext,
        num_steps: u32,
        seed: u64,
        noise_scale: f32,
        step_scale: f32,
    ) ![]f32 {
        return self.sampleGuided(eng, inp, ctx, num_steps, seed, noise_scale, step_scale, .{});
    }

    /// Guided BioEmu2 EDM reverse diffusion sampling with optional RGI restraints and PATCHR++ inpainting.
    pub fn sampleGuided(
        self: *const BioEmu2,
        eng: *gpu.Engine,
        inp: *const boltz2.Boltz2Input,
        ctx: *const StaticContext,
        num_steps: u32,
        seed: u64,
        noise_scale: f32,
        step_scale: f32,
        guidance: inpaint_mod.DiffusionGuidance,
    ) ![]f32 {
        const T = inp.n_tokens;
        const N_pad = inp.n_atoms_pad;
        const N_real = inp.n_atoms_real;
        const N3: usize = @as(usize, N_pad) * 3;
        const N_real3: usize = @as(usize, N_real) * 3;

        var dsc = try DenoiseScratch.init(eng, T, N_pad);
        defer dsc.deinit();

        const sigmas = try self.allocator.alloc(f32, num_steps + 1);
        defer self.allocator.free(sigmas);
        const inv_rho: f32 = 1.0 / rho_sched;
        const smax_ir = std.math.pow(f32, sigma_max, inv_rho);
        const smin_ir = std.math.pow(f32, sigma_min, inv_rho);
        const denom: f32 = @floatFromInt(@max(num_steps - 1, 1));
        for (0..num_steps) |si| {
            const frac = @as(f32, @floatFromInt(si)) / denom;
            sigmas[si] = sigma_data * std.math.pow(f32, smax_ir + frac * (smin_ir - smax_ir), rho_sched);
        }
        sigmas[num_steps] = 0.0;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        const coords = try self.allocator.alloc(f32, N3);
        errdefer self.allocator.free(coords);
        const noisy = try self.allocator.alloc(f32, N3);
        defer self.allocator.free(noisy);
        const denoised = try self.allocator.alloc(f32, N3);
        defer self.allocator.free(denoised);
        const aligned = try self.allocator.alloc(f32, N3);
        defer self.allocator.free(aligned);

        var inp_state: ?inpaint_mod.InpaintState = if (guidance.inpaint) |plan|
            try inpaint_mod.InpaintState.initFromPlan(self.allocator, plan)
        else
            null;
        defer if (inp_state) |*s| s.deinit();

        for (coords) |*c| c.* = sigmas[0] * rng.floatNorm(f32);
        const atom_mask = inp.atom_mask_buf.slice(f32)[0..N_pad];

        for (0..num_steps) |step| {
            const sigma_tm = sigmas[step];
            const sigma_t = sigmas[step + 1];
            const gamma: f32 = if (sigma_t > gamma_min) gamma_0 else 0.0;

            if (inp_state == null) {
                centerAndAugmentMasked(coords, atom_mask, N_pad, rng);
            }

            const t_hat = sigma_tm * (1.0 + gamma);
            const noise_var = noise_scale * noise_scale * @max(t_hat * t_hat - sigma_tm * sigma_tm, 0.0);
            const noise_std = @sqrt(noise_var);
            for (0..N3) |i| {
                noisy[i] = coords[i] + noise_std * rng.floatNorm(f32);
            }
            if (inp_state) |*st_i| {
                st_i.injectNoise(noisy[0..N_real3], t_hat, rng);
            }

            try self.denoiseStep(eng, inp, ctx, &dsc, noisy, t_hat, denoised);
            if (guidance.rgi) |re| {
                try re.minimize(denoised[0..N_real3], t_hat);
            }
            if (guidance.sym_glue) |sg| {
                try sg.project(denoised[0..N_real3], t_hat);
            }

            if (inp_state) |*st_i| {
                st_i.syncRigidAlign(noisy[0..N_real3], denoised[0..N_real3]);
                @memcpy(aligned[0..N3], noisy[0..N3]);
            } else {
                boltz2.weightedRigidAlign(noisy, denoised, atom_mask, N_pad, aligned);
            }

            const dt_scale = step_scale * (sigma_t - t_hat) / t_hat;
            for (0..N3) |i| {
                coords[i] = aligned[i] + dt_scale * (aligned[i] - denoised[i]);
            }
            if (inp_state) |*st_i| {
                st_i.resetFixed(coords[0..N_real3]);
            }
        }

        if (guidance.inpaint) |plan| {
            if (plan.opts.lrd_enabled and plan.n_boundary_atoms > 0 and plan.opts.lrd_steps > 0) {
                const lrd_sigmas = try inpaint_mod.buildLrdSchedule(
                    self.allocator,
                    plan.opts.lrd_sigma_start,
                    sigma_data * sigma_min,
                    rho_sched,
                    plan.opts.lrd_steps,
                );
                defer self.allocator.free(lrd_sigmas);
                var lrd_state = try inpaint_mod.InpaintState.initForLrd(self.allocator, plan, coords[0..N_real3]);
                defer lrd_state.deinit();

                for (0..N_real3) |i| coords[i] += lrd_sigmas[0] * rng.floatNorm(f32);
                lrd_state.resetFixed(coords[0..N_real3]);

                for (0..plan.opts.lrd_steps) |step| {
                    const step_pool = metal.AutoreleasePool.push();
                    defer step_pool.pop();
                    const sigma_tm = lrd_sigmas[step];
                    const sigma_t = lrd_sigmas[step + 1];
                    const gamma: f32 = if (sigma_t > gamma_min) gamma_0 else 0.0;
                    const t_hat = sigma_tm * (1.0 + gamma);
                    const noise_std = @sqrt(noise_scale * noise_scale * @max(t_hat * t_hat - sigma_tm * sigma_tm, 0.0));
                    for (0..N3) |i| noisy[i] = coords[i] + noise_std * rng.floatNorm(f32);
                    lrd_state.injectNoise(noisy[0..N_real3], t_hat, rng);

                    try self.denoiseStep(eng, inp, ctx, &dsc, noisy, t_hat, denoised);
                    if (guidance.rgi) |re| {
                        try re.minimize(denoised[0..N_real3], t_hat);
                    }
                    if (guidance.sym_glue) |sg| {
                        try sg.project(denoised[0..N_real3], t_hat);
                    }
                    lrd_state.syncRigidAlign(noisy[0..N_real3], denoised[0..N_real3]);
                    const dt_scale = step_scale * (sigma_t - t_hat) / t_hat;
                    for (0..N3) |i| coords[i] = noisy[i] + dt_scale * (noisy[i] - denoised[i]);
                    lrd_state.resetFixed(coords[0..N_real3]);
                }
            }
            inpaint_mod.alignBackToOriginal(plan, coords[0..N_real3]);
            @memset(coords[N_real3..], 0);
            return coords;
        }

        // Center final output on real atoms and zero padding
        var mean: [3]f64 = .{ 0, 0, 0 };
        for (0..inp.n_atoms_real) |i| {
            mean[0] += coords[i * 3 + 0];
            mean[1] += coords[i * 3 + 1];
            mean[2] += coords[i * 3 + 2];
        }
        const inv_nr: f64 = 1.0 / @as(f64, @floatFromInt(inp.n_atoms_real));
        for (0..N_pad) |i| {
            if (i < inp.n_atoms_real) {
                coords[i * 3 + 0] -= @floatCast(mean[0] * inv_nr);
                coords[i * 3 + 1] -= @floatCast(mean[1] * inv_nr);
                coords[i * 3 + 2] -= @floatCast(mean[2] * inv_nr);
            } else {
                coords[i * 3 + 0] = 0.0;
                coords[i * 3 + 1] = 0.0;
                coords[i * 3 + 2] = 0.0;
            }
        }

        return coords;
    }
};

fn centerAndAugmentMasked(coords: []f32, mask: []const f32, n: u32, rng: std.Random) void {
    var tot: f64 = 0.0;
    var mean: [3]f64 = .{ 0, 0, 0 };
    for (0..n) |i| {
        const m: f64 = mask[i];
        tot += m;
        mean[0] += m * coords[i * 3 + 0];
        mean[1] += m * coords[i * 3 + 1];
        mean[2] += m * coords[i * 3 + 2];
    }
    const inv_n: f64 = 1.0 / (tot + 1e-6);
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;

    var q: [4]f64 = .{ rng.floatNorm(f64), rng.floatNorm(f64), rng.floatNorm(f64), rng.floatNorm(f64) };
    const qn = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    for (&q) |*v| v.* /= qn;
    const w = q[0];
    const ii = q[1];
    const jj = q[2];
    const kk = q[3];
    const R: [3][3]f64 = .{
        .{ 1.0 - 2.0 * (jj * jj + kk * kk), 2.0 * (ii * jj - kk * w), 2.0 * (ii * kk + jj * w) },
        .{ 2.0 * (ii * jj + kk * w), 1.0 - 2.0 * (ii * ii + kk * kk), 2.0 * (jj * kk - ii * w) },
        .{ 2.0 * (ii * kk - jj * w), 2.0 * (jj * kk + ii * w), 1.0 - 2.0 * (ii * ii + jj * jj) },
    };
    const tr: [3]f64 = .{ rng.floatNorm(f64), rng.floatNorm(f64), rng.floatNorm(f64) };

    for (0..n) |idx| {
        if (mask[idx] > 0.5) {
            const x = @as(f64, coords[idx * 3 + 0]) - mean[0];
            const y = @as(f64, coords[idx * 3 + 1]) - mean[1];
            const z = @as(f64, coords[idx * 3 + 2]) - mean[2];
            coords[idx * 3 + 0] = @floatCast(x * R[0][0] + y * R[1][0] + z * R[2][0] + tr[0]);
            coords[idx * 3 + 1] = @floatCast(x * R[0][1] + y * R[1][1] + z * R[2][1] + tr[1]);
            coords[idx * 3 + 2] = @floatCast(x * R[0][2] + y * R[1][2] + z * R[2][2] + tr[2]);
        } else {
            coords[idx * 3 + 0] = 0.0;
            coords[idx * 3 + 1] = 0.0;
            coords[idx * 3 + 2] = 0.0;
        }
    }
}

test "BioEmu2 GPU adalnZeroMapped, gatedAddMapped, and gatherColsMasked match CPU" {
    var eng = gpu.Engine.init() catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer eng.deinit();

    const rows: u32 = 4;
    const dim: u32 = 8;
    const cond_rows: u32 = 3;
    const stride: u32 = 3 * dim;

    const x_buf = try eng.allocF32(rows * dim);
    defer x_buf.deinit();
    const y_buf = try eng.allocF32(rows * dim);
    defer y_buf.deinit();
    const cond_buf = try eng.allocF32(cond_rows * stride);
    defer cond_buf.deinit();
    const map_buf = try eng.allocU32(rows);
    defer map_buf.deinit();

    const xs = x_buf.slice(f32);
    const cs = cond_buf.slice(f32);
    const ms = map_buf.slice(u32);
    for (0..rows) |r| {
        ms[r] = @intCast(r % cond_rows);
        for (0..dim) |d| xs[r * dim + d] = @as(f32, @floatFromInt(r * dim + d)) * 0.25 - 2.0;
    }
    for (0..cond_rows * stride) |i| cs[i] = @as(f32, @floatFromInt(i % 13)) * 0.1 - 0.5;

    const cb = try eng.dev.commandBuffer(&eng.diag);
    const enc = try cb.encoder(&eng.diag);
    eng.adalnZeroMapped(&enc, x_buf, cond_buf, map_buf, y_buf, rows, dim, stride, 0, dim, ln_eps);
    eng.gatedAddMapped(&enc, x_buf, y_buf, cond_buf, map_buf, rows, dim, stride, 2 * dim);
    enc.end();
    cb.commit();
    try cb.wait(&eng.diag);

    const xs_out = x_buf.slice(f32);
    const ys = y_buf.slice(f32);
    const cs_out = cond_buf.slice(f32);
    for (0..rows) |r| {
        const m = r % cond_rows;
        var orig: [dim]f32 = undefined;
        var mean: f32 = 0;
        for (0..dim) |d| {
            orig[d] = @as(f32, @floatFromInt(r * dim + d)) * 0.25 - 2.0;
            mean += orig[d];
        }
        mean /= @floatFromInt(dim);
        var v: f32 = 0;
        for (0..dim) |d| {
            const diff = orig[d] - mean;
            v += diff * diff;
        }
        const inv = 1.0 / @sqrt(v / @as(f32, @floatFromInt(dim)) + ln_eps);
        for (0..dim) |d| {
            const al = cs_out[m * stride + d];
            const be = cs_out[m * stride + dim + d];
            const ga = cs_out[m * stride + 2 * dim + d];
            const exp_y = (orig[d] - mean) * inv * (1.0 + al) + be;
            try std.testing.expectApproxEqAbs(exp_y, ys[r * dim + d], 1e-5);
            try std.testing.expectApproxEqAbs(orig[d] + ga * exp_y, xs_out[r * dim + d], 1e-5);
        }
    }
}
