//! Boltz-2 all-atom biomolecular structure prediction engine in Zig + Apple Metal.
//!
//! Implements the full official Boltz-2 architecture (`jwohlwend/boltz`):
//! 1. Protein monomer/multimer + A3M MSA featurization (`W=32, H=128` padded atom windows)
//! 2. `InputEmbedder` (`AtomEncoder` + 3-layer `AtomAttentionEncoder` + residue/MSA/method embeddings)
//! 3. `RelativePositionEncoder` + `ContactConditioning` + `token_bonds_type`
//! 4. Recycling trunk (`recycles + 1` passes): `MSAModule` (4 blocks) + `PairformerModule` (64 blocks)
//! 5. `DistogramModule` (64 bins on `z + z^T`)
//! 6. `DiffusionConditioning` (`PairwiseConditioning` + `AtomEncoder` + per-layer bias projections)
//! 7. `AtomDiffusion` EDM sampler (`SingleConditioning`, `AtomAttentionEncoder`, 24-layer `TokenTransformer`,
//!    `AtomAttentionDecoder`, per-step SO(3) augmentation & Kabsch `weightedRigidAlign`)
//! 8. `ConfidenceModule` (8-block Pairformer + separate intra/inter PAE & PDE heads + pLDDT/pTM/ipTM/gPDE).

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = gpu.metal;
const st = @import("safetensors.zig");
const pf = @import("pairformer.zig");
const aa = @import("aa_templates.zig");
const na = @import("nucleic_templates.zig");
const lig_mod = @import("ligand.zig");
const feat = @import("featurize.zig");
const msa_mod = @import("msa.zig");
const conf_mod = @import("confidence.zig");
const inpaint_mod = @import("inpaint.zig");
const ipsae_mod = @import("ipsae.zig");
const sio = @import("structure_io.zig");
const zchem = @import("zchem");

pub const ChainKind = enum(u32) {
    protein = 0,
    dna = 1,
    rna = 2,
    nonpolymer = 3,
};

pub const ChainInput = union(enum) {
    protein: []const u8,
    dna: []const u8,
    rna: []const u8,
    ligand: *const lig_mod.Ligand,
};

pub const AtomRecord = struct {
    is_het: bool,
    element: u8,
    atom_name: [4]u8,
    atom_name_len: u8,
    comp_id: [8]u8,
    comp_id_len: u8,
    chain_id: u8,
    entity_id: u32,
    resseq: u32,

    pub fn atomName(self: *const AtomRecord) []const u8 {
        return self.atom_name[0..self.atom_name_len];
    }

    pub fn compId(self: *const AtomRecord) []const u8 {
        return self.comp_id[0..self.comp_id_len];
    }

    pub fn elementSymbol(self: *const AtomRecord) []const u8 {
        return zchem.element.symbol(self.element);
    }
};

pub const token_s: u32 = 384;
pub const token_z: u32 = 128;
pub const atom_s: u32 = 128;
pub const atom_z: u32 = 16;
pub const msa_s: u32 = 64;
pub const atom_feature_dim: u32 = 388;
pub const num_tokens: u32 = 33;
pub const num_elements: u32 = 128;
pub const window_q: u32 = 32;
pub const window_k: u32 = 128;
pub const sigma_data: f32 = 16.0;
pub const sigma_max: f32 = 160.0;
pub const sigma_min: f32 = 0.0004;
pub const rho_sched: f32 = 7.0;
pub const gamma_0: f32 = 0.8;
pub const gamma_min: f32 = 1.0;
pub const default_noise_scale: f32 = 1.003;
pub const default_step_scale: f32 = 1.5;

const ln_eps: f32 = 1e-5;
const method_xray: u32 = 1; // const.method_types_ids["x-ray diffraction"]

// ============================================================================
// Sub-modules: AdaLN, ConditionedTransitionBlock, DiffusionTransformer
// ============================================================================

const AdaLN = struct {
    s_norm_w: metal.Buffer, // weight-only LayerNorm
    s_scale: gpu.Linear, // with bias
    s_bias: gpu.Linear, // no bias
    s_sb_bf16: ?gpu.WeightBuf = null, // [2*dim, dim] bf16
    s_sb_bias: ?metal.Buffer = null, // [2*dim] f32 ([s_scale.b, 0..0])

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !AdaLN {
        var b: [256]u8 = undefined;
        const snw = try eng.loadF32(store, try std.fmt.bufPrint(&b, "{s}.s_norm.weight", .{prefix}));
        errdefer snw.deinit();
        const ss = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.s_scale", .{prefix}), true, prefer_bf16);
        errdefer ss.deinit();
        const sb = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.s_bias", .{prefix}), false, prefer_bf16);
        errdefer sb.deinit();
        const s_sb_bf16: ?gpu.WeightBuf = if (ss.out_dim == sb.out_dim and ss.in_dim == sb.in_dim)
            try eng.concatBf16Weights(&.{ ss.w, sb.w })
        else
            null;
        errdefer if (s_sb_bf16) |w| w.deinit();
        const s_sb_bias: ?metal.Buffer = if (s_sb_bf16 != null and ss.b != null) blk: {
            const dim = ss.out_dim;
            const buf = try eng.allocF32(@as(usize, dim) * 2);
            const dst = buf.slice(f32);
            @memcpy(dst[0..dim], ss.b.?.slice(f32)[0..dim]);
            @memset(dst[dim .. 2 * dim], 0.0);
            buf.freezeWeight();
            break :blk buf;
        } else null;
        return .{ .s_norm_w = snw, .s_scale = ss, .s_bias = sb, .s_sb_bf16 = s_sb_bf16, .s_sb_bias = s_sb_bias };
    }

    fn deinit(self: AdaLN) void {
        self.s_norm_w.deinit();
        self.s_scale.deinit();
        self.s_bias.deinit();
        if (self.s_sb_bf16) |w| w.deinit();
        if (self.s_sb_bias) |b| b.deinit();
    }

    fn forward(
        self: AdaLN,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        s: metal.Buffer,
        out: metal.Buffer,
        rows: u32,
        dim: u32,
        tmp_a: metal.Buffer,
        tmp_s: metal.Buffer,
        tmp_scale: metal.Buffer,
        tmp_bias: metal.Buffer,
    ) void {
        eng.layerNorm(enc, a, null, null, tmp_a, rows, dim, ln_eps);
        eng.layerNorm(enc, s, self.s_norm_w, null, tmp_s, rows, dim, ln_eps);
        eng.linear(enc, tmp_s, self.s_scale, tmp_scale, rows);
        eng.linear(enc, tmp_s, self.s_bias, tmp_bias, rows);
        eng.sigmoidFma(enc, tmp_scale, tmp_a, tmp_bias, out, rows * dim);
    }

    fn forwardCuda(
        self: AdaLN,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        s: metal.Buffer,
        out: metal.Buffer,
        rows: u32,
        dim: u32,
        tmp_s: metal.Buffer,
        tmp_sb: metal.Buffer,
    ) void {
        eng.layerNorm(enc, s, self.s_norm_w, null, tmp_s, rows, dim, ln_eps);
        eng.gemmNT(enc, tmp_s, self.s_sb_bf16.?, self.s_sb_bias, tmp_sb, rows, 2 * dim, dim, false);
        eng.adalnApplyF32(enc, a, tmp_sb, out, rows, dim, ln_eps);
    }

    fn forwardBf16(
        self: AdaLN,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        s: metal.Buffer,
        out_bf16: metal.Buffer,
        rows: u32,
        dim: u32,
        tmp_s_bf16: metal.Buffer,
        tmp_sb_f32: metal.Buffer,
    ) void {
        eng.layerNormToBf16(enc, s, self.s_norm_w, null, tmp_s_bf16, rows, dim, ln_eps);
        eng.gemmBf16X16(enc, tmp_s_bf16, self.s_sb_bf16.?, self.s_sb_bias, tmp_sb_f32, rows, 2 * dim, dim, false, false);
        eng.adalnApplyBf16(enc, a, tmp_sb_f32, out_bf16, rows, dim, ln_eps);
    }
};

const ConditionedTransition = struct {
    adaln: AdaLN,
    swish_gate: gpu.Linear, // [2 * dim_inner, dim]
    a_to_b: gpu.Linear, // [dim_inner, dim]
    b_to_a: gpu.Linear, // [dim, dim_inner]
    out_proj: gpu.Linear, // [dim, dim] with bias -> sigmoid
    swish_swiglu_bf16: ?gpu.WeightBuf = null,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !ConditionedTransition {
        var b: [256]u8 = undefined;
        const adaln = try AdaLN.load(eng, store, try std.fmt.bufPrint(&b, "{s}.adaln", .{prefix}), prefer_bf16);
        errdefer adaln.deinit();
        const sg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.swish_gate.0", .{prefix}), false, prefer_bf16);
        errdefer sg.deinit();
        const a2b = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.a_to_b", .{prefix}), false, prefer_bf16);
        errdefer a2b.deinit();
        const b2a = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.b_to_a", .{prefix}), false, prefer_bf16);
        errdefer b2a.deinit();
        const op = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.output_projection.0", .{prefix}), true, prefer_bf16);
        errdefer op.deinit();
        const swish_swiglu_bf16: ?gpu.WeightBuf = if (sg.out_dim == 2 * a2b.out_dim)
            try eng.packSwigluBoltzBf16Weights(sg.w, a2b.out_dim, a2b.in_dim)
        else
            null;
        return .{ .adaln = adaln, .swish_gate = sg, .a_to_b = a2b, .b_to_a = b2a, .out_proj = op, .swish_swiglu_bf16 = swish_swiglu_bf16 };
    }

    fn deinit(self: ConditionedTransition) void {
        self.adaln.deinit();
        self.swish_gate.deinit();
        self.a_to_b.deinit();
        self.b_to_a.deinit();
        self.out_proj.deinit();
        if (self.swish_swiglu_bf16) |w| w.deinit();
    }

    fn forwardAdd(
        self: ConditionedTransition,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        s: metal.Buffer,
        rows: u32,
        sc: *const DiffLayerScratch,
    ) void {
        const dim = self.a_to_b.in_dim;
        const inner = self.a_to_b.out_dim;
        self.adaln.forward(eng, enc, a, s, sc.b_norm, rows, dim, sc.tmp1, sc.tmp2, sc.tmp3, sc.tmp4);
        eng.linear(enc, sc.b_norm, self.swish_gate, sc.swish_in, rows);
        eng.linear(enc, sc.b_norm, self.a_to_b, sc.h_inner, rows);
        eng.swigluBoltzMul(enc, sc.swish_in, sc.h_inner, sc.h_inner, rows, inner);
        eng.linear(enc, sc.h_inner, self.b_to_a, sc.tmp1, rows);
        eng.linear(enc, s, self.out_proj, sc.tmp2, rows);
        eng.sigmoidMulAdd(enc, a, sc.tmp2, sc.tmp1, rows * dim);
    }

    fn forwardAddCudaWithGate(
        self: ConditionedTransition,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        s: metal.Buffer,
        rows: u32,
        sc: *const DiffLayerScratch,
        gate_sig_buf: metal.Buffer,
        gate_byte_off: usize,
    ) void {
        const dim = self.a_to_b.in_dim;
        const inner = self.a_to_b.out_dim;
        if (self.adaln.s_sb_bf16 != null) {
            self.adaln.forwardCuda(eng, enc, a, s, sc.b_norm, rows, dim, sc.tmp2, sc.h_inner);
        } else {
            self.adaln.forward(eng, enc, a, s, sc.b_norm, rows, dim, sc.tmp1, sc.tmp2, sc.tmp3, sc.tmp4);
        }
        eng.linear(enc, sc.b_norm, self.swish_gate, sc.swish_in, rows);
        eng.linear(enc, sc.b_norm, self.a_to_b, sc.h_inner, rows);
        eng.swigluBoltzMul(enc, sc.swish_in, sc.h_inner, sc.h_inner, rows, inner);
        eng.linear(enc, sc.h_inner, self.b_to_a, sc.tmp1, rows);
        eng.gatedAddF32Off(enc, a, gate_sig_buf, gate_byte_off, sc.tmp1, rows * dim);
    }

    fn forwardAddBf16WithGate(
        self: ConditionedTransition,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        a: metal.Buffer,
        s: metal.Buffer,
        rows: u32,
        b_norm_bf16: metal.Buffer,
        tmp_s_bf16: metal.Buffer,
        h_inner_bf16: metal.Buffer,
        gate_sig_buf: metal.Buffer,
        gate_byte_off: usize,
    ) void {
        const dim = self.a_to_b.in_dim;
        const inner = self.a_to_b.out_dim;
        self.adaln.forwardBf16(eng, enc, a, s, b_norm_bf16, rows, dim, tmp_s_bf16, h_inner_bf16);
        eng.gemmSwigluBf16(enc, b_norm_bf16, self.swish_swiglu_bf16.?, h_inner_bf16, rows, inner, dim);
        eng.gemmMulInplaceBf16(enc, b_norm_bf16, self.a_to_b.w, h_inner_bf16, rows, inner, dim);
        eng.gemmGatedAddBf16(enc, h_inner_bf16, self.b_to_a.w, gate_sig_buf, gate_byte_off, a, rows, dim, inner);
    }
};

const AtomLayerCond = struct {
    attn_scale_sig: metal.Buffer,
    attn_bias: metal.Buffer,
    attn_gate_sig: metal.Buffer,
    tr_scale_sig: metal.Buffer,
    tr_bias: metal.Buffer,
    tr_gate_sig: metal.Buffer,

    fn deinit(self: AtomLayerCond) void {
        self.attn_scale_sig.deinit();
        self.attn_bias.deinit();
        self.attn_gate_sig.deinit();
        self.tr_scale_sig.deinit();
        self.tr_bias.deinit();
        self.tr_gate_sig.deinit();
    }
};

const DiffusionTransformerLayer = struct {
    adaln: AdaLN,
    attn: pf.AttentionPairBias,
    out_proj: gpu.Linear, // [dim, dim] with bias -> sigmoid
    transition: ConditionedTransition,
    qkvg_bf16: ?gpu.WeightBuf = null,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, num_heads: u32, prefer_bf16: bool) !DiffusionTransformerLayer {
        var b: [256]u8 = undefined;
        const adaln = try AdaLN.load(eng, store, try std.fmt.bufPrint(&b, "{s}.adaln", .{prefix}), prefer_bf16);
        errdefer adaln.deinit();
        const attn = try pf.AttentionPairBias.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pair_bias_attn", .{prefix}), num_heads, false, prefer_bf16);
        errdefer attn.deinit();
        const op = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.output_projection.0", .{prefix}), true, prefer_bf16);
        errdefer op.deinit();
        const tr = try ConditionedTransition.load(eng, store, try std.fmt.bufPrint(&b, "{s}.transition", .{prefix}), prefer_bf16);
        errdefer tr.deinit();
        const qkvg_bf16: ?gpu.WeightBuf = if (attn.proj_q.out_dim == attn.proj_k.out_dim and
            attn.proj_q.out_dim == attn.proj_v.out_dim and
            attn.proj_q.out_dim == attn.proj_g.out_dim and
            attn.proj_q.in_dim == attn.proj_k.in_dim and
            attn.proj_q.in_dim == attn.proj_v.in_dim and
            attn.proj_q.in_dim == attn.proj_g.in_dim)
            try eng.concatBf16Weights(&.{ attn.proj_q.w, attn.proj_k.w, attn.proj_v.w, attn.proj_g.w })
        else
            null;
        return .{ .adaln = adaln, .attn = attn, .out_proj = op, .transition = tr, .qkvg_bf16 = qkvg_bf16 };
    }

    fn deinit(self: DiffusionTransformerLayer) void {
        self.adaln.deinit();
        self.attn.deinit();
        self.out_proj.deinit();
        self.transition.deinit();
        if (self.qkvg_bf16) |w| w.deinit();
    }

    fn forwardWindowedAtom(
        self: DiffusionTransformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        q_state: metal.Buffer,
        c_cond: metal.Buffer,
        bias: metal.Buffer,
        atom_mask: metal.Buffer,
        N_pad: u32,
        bias_stride: u32,
        bias_off: u32,
        sc: *const DiffLayerScratch,
    ) void {
        const dim = self.attn.proj_q.in_dim;
        self.adaln.forward(eng, enc, q_state, c_cond, sc.b_norm, N_pad, dim, sc.tmp1, sc.tmp2, sc.tmp3, sc.tmp4);
        eng.linear(enc, sc.b_norm, self.attn.proj_q, sc.q, N_pad);
        eng.linear(enc, sc.b_norm, self.attn.proj_k, sc.k, N_pad);
        eng.linear(enc, sc.b_norm, self.attn.proj_v, sc.v, N_pad);
        eng.linear(enc, sc.b_norm, self.attn.proj_g, sc.g, N_pad);
        eng.atomWindowSdpa(enc, sc.q, sc.k, sc.v, sc.g, bias, atom_mask, sc.o, N_pad, self.attn.num_heads, self.attn.head_dim, bias_stride, bias_off);
        eng.linear(enc, sc.o, self.attn.proj_o, sc.tmp1, N_pad);
        eng.linear(enc, c_cond, self.out_proj, sc.tmp2, N_pad);
        eng.sigmoidMulAdd(enc, q_state, sc.tmp2, sc.tmp1, N_pad * dim);
        self.transition.forwardAdd(eng, enc, q_state, c_cond, N_pad, sc);
    }

    fn forwardWindowedAtomPrecond(
        self: DiffusionTransformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        q_state: metal.Buffer,
        ac: AtomLayerCond,
        bias: metal.Buffer,
        atom_mask: metal.Buffer,
        N_pad: u32,
        bias_stride: u32,
        bias_off: u32,
        sc: *const DiffLayerScratch,
    ) void {
        const dim = self.attn.proj_q.in_dim;
        const inner = self.transition.a_to_b.out_dim;
        eng.adalnPresigBf16(enc, q_state, ac.attn_scale_sig, ac.attn_bias, sc.b_norm, N_pad, dim, ln_eps);
        eng.gemmBf16X16(enc, sc.b_norm, self.attn.proj_q.w, self.attn.proj_q.b, sc.q, N_pad, dim, dim, false, false);
        eng.gemmBf16X16(enc, sc.b_norm, self.attn.proj_k.w, null, sc.k, N_pad, dim, dim, false, false);
        eng.gemmBf16X16(enc, sc.b_norm, self.attn.proj_v.w, null, sc.v, N_pad, dim, dim, false, false);
        eng.gemmBf16X16(enc, sc.b_norm, self.attn.proj_g.w, null, sc.g, N_pad, dim, dim, false, false);
        eng.atomWindowSdpa(enc, sc.q, sc.k, sc.v, sc.g, bias, atom_mask, sc.o, N_pad, self.attn.num_heads, self.attn.head_dim, bias_stride, bias_off);
        eng.f32ToBf16(enc, sc.o, sc.tmp1, N_pad * dim);
        eng.gemmGatedAddBf16(enc, sc.tmp1, self.attn.proj_o.w, ac.attn_gate_sig, 0, q_state, N_pad, dim, dim);
        eng.adalnPresigBf16(enc, q_state, ac.tr_scale_sig, ac.tr_bias, sc.b_norm, N_pad, dim, ln_eps);
        eng.gemmSwigluBf16(enc, sc.b_norm, self.transition.swish_swiglu_bf16.?, sc.h_inner, N_pad, inner, dim);
        eng.gemmMulInplaceBf16(enc, sc.b_norm, self.transition.a_to_b.w, sc.h_inner, N_pad, inner, dim);
        eng.gemmGatedAddBf16(enc, sc.h_inner, self.transition.b_to_a.w, ac.tr_gate_sig, 0, q_state, N_pad, dim, inner);
    }

    fn forwardWindowedAtomPrecondCuda(
        self: DiffusionTransformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        q_state: metal.Buffer,
        ac: AtomLayerCond,
        bias: metal.Buffer,
        atom_mask: metal.Buffer,
        N_pad: u32,
        bias_stride: u32,
        bias_off: u32,
        sc: *const DiffLayerScratch,
    ) void {
        const dim = self.attn.proj_q.in_dim;
        const inner = self.transition.a_to_b.out_dim;
        eng.adalnPresigF32(enc, q_state, ac.attn_scale_sig, ac.attn_bias, sc.b_norm, N_pad, dim, ln_eps);
        eng.linear(enc, sc.b_norm, self.attn.proj_q, sc.q, N_pad);
        eng.linear(enc, sc.b_norm, self.attn.proj_k, sc.k, N_pad);
        eng.linear(enc, sc.b_norm, self.attn.proj_v, sc.v, N_pad);
        eng.linear(enc, sc.b_norm, self.attn.proj_g, sc.g, N_pad);
        eng.atomWindowSdpa(enc, sc.q, sc.k, sc.v, sc.g, bias, atom_mask, sc.o, N_pad, self.attn.num_heads, self.attn.head_dim, bias_stride, bias_off);
        eng.linear(enc, sc.o, self.attn.proj_o, sc.tmp1, N_pad);
        eng.gatedAddF32Off(enc, q_state, ac.attn_gate_sig, 0, sc.tmp1, N_pad * dim);
        eng.adalnPresigF32(enc, q_state, ac.tr_scale_sig, ac.tr_bias, sc.b_norm, N_pad, dim, ln_eps);
        eng.linear(enc, sc.b_norm, self.transition.swish_gate, sc.swish_in, N_pad);
        eng.linear(enc, sc.b_norm, self.transition.a_to_b, sc.h_inner, N_pad);
        eng.swigluBoltzMul(enc, sc.swish_in, sc.h_inner, sc.h_inner, N_pad, inner);
        eng.linear(enc, sc.h_inner, self.transition.b_to_a, sc.tmp1, N_pad);
        eng.gatedAddF32Off(enc, q_state, ac.tr_gate_sig, 0, sc.tmp1, N_pad * dim);
    }

    fn forwardGlobalTokenCudaWithGate(
        self: DiffusionTransformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        a_state: metal.Buffer,
        s_cond: metal.Buffer,
        bias: metal.Buffer,
        T: u32,
        bias_stride: u32,
        bias_off: u32,
        sc: *const DiffLayerScratch,
        gates_sig: metal.Buffer,
        attn_gate_off: usize,
        tr_gate_off: usize,
    ) void {
        const dim = self.attn.proj_q.in_dim;
        if (self.adaln.s_sb_bf16 != null) {
            self.adaln.forwardCuda(eng, enc, a_state, s_cond, sc.b_norm, T, dim, sc.tmp2, sc.h_inner);
        } else {
            self.adaln.forward(eng, enc, a_state, s_cond, sc.b_norm, T, dim, sc.tmp1, sc.tmp2, sc.tmp3, sc.tmp4);
        }
        eng.linear(enc, sc.b_norm, self.attn.proj_q, sc.q, T);
        eng.linear(enc, sc.b_norm, self.attn.proj_k, sc.k, T);
        eng.linear(enc, sc.b_norm, self.attn.proj_v, sc.v, T);
        eng.linear(enc, sc.b_norm, self.attn.proj_g, sc.g, T);
        eng.sdpaPairBiasGated(enc, sc.q, sc.k, sc.v, sc.g, bias, sc.o, T, self.attn.num_heads, self.attn.head_dim, bias_stride, bias_off);
        eng.linear(enc, sc.o, self.attn.proj_o, sc.tmp1, T);
        eng.gatedAddF32Off(enc, a_state, gates_sig, attn_gate_off, sc.tmp1, T * dim);
        self.transition.forwardAddCudaWithGate(eng, enc, a_state, s_cond, T, sc, gates_sig, tr_gate_off);
    }

    fn forwardGlobalToken(
        self: DiffusionTransformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        a_state: metal.Buffer,
        s_cond: metal.Buffer,
        bias: metal.Buffer,
        T: u32,
        bias_stride: u32,
        bias_off: u32,
        sc: *const DiffLayerScratch,
    ) void {
        const dim = self.attn.proj_q.in_dim;
        self.adaln.forward(eng, enc, a_state, s_cond, sc.b_norm, T, dim, sc.tmp1, sc.tmp2, sc.tmp3, sc.tmp4);
        eng.linear(enc, sc.b_norm, self.attn.proj_q, sc.q, T);
        eng.linear(enc, sc.b_norm, self.attn.proj_k, sc.k, T);
        eng.linear(enc, sc.b_norm, self.attn.proj_v, sc.v, T);
        eng.linear(enc, sc.b_norm, self.attn.proj_g, sc.g, T);
        eng.sdpaPairBiasGated(enc, sc.q, sc.k, sc.v, sc.g, bias, sc.o, T, self.attn.num_heads, self.attn.head_dim, bias_stride, bias_off);
        eng.linear(enc, sc.o, self.attn.proj_o, sc.tmp1, T);
        eng.linear(enc, s_cond, self.out_proj, sc.tmp2, T);
        eng.sigmoidMulAdd(enc, a_state, sc.tmp2, sc.tmp1, T * dim);
        self.transition.forwardAdd(eng, enc, a_state, s_cond, T, sc);
    }

    fn forwardGlobalTokenBf16WithGate(
        self: DiffusionTransformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        a_state: metal.Buffer,
        s_cond: metal.Buffer,
        bias_v3: metal.Buffer,
        bias_byte_off: usize,
        bias_stride: u32,
        T: u32,
        sc: *const DiffLayerScratch,
        gates_sig: metal.Buffer,
        attn_gate_off: usize,
        tr_gate_off: usize,
    ) void {
        const dim = self.attn.proj_q.in_dim;
        self.adaln.forwardBf16(eng, enc, a_state, s_cond, sc.b_norm, T, dim, sc.tmp1, sc.h_inner);
        eng.gemmBf16X16(enc, sc.b_norm, self.qkvg_bf16.?, null, sc.swish_in, T, 4 * dim, dim, true, false);
        eng.sdpaPbgV3Bf16D48(enc, sc.swish_in, self.attn.proj_q.b, bias_v3, bias_byte_off, sc.o, T, self.attn.num_heads, bias_stride);
        eng.gemmGatedAddBf16(enc, sc.o, self.attn.proj_o.w, gates_sig, attn_gate_off, a_state, T, dim, dim);
        self.transition.forwardAddBf16WithGate(eng, enc, a_state, s_cond, T, sc.b_norm, sc.tmp1, sc.h_inner, gates_sig, tr_gate_off);
    }
};

const DiffLayerScratch = struct {
    b_norm: metal.Buffer,
    tmp1: metal.Buffer,
    tmp2: metal.Buffer,
    tmp3: metal.Buffer,
    tmp4: metal.Buffer,
    q: metal.Buffer,
    k: metal.Buffer,
    v: metal.Buffer,
    g: metal.Buffer,
    o: metal.Buffer,
    swish_in: metal.Buffer, // [rows, 4 * dim]
    h_inner: metal.Buffer, // [rows, 2 * dim]

    fn init(eng: *gpu.Engine, rows: u32, dim: u32) !DiffLayerScratch {
        const rd: usize = @as(usize, rows) * dim;
        return .{
            .b_norm = try eng.allocF32(rd),
            .tmp1 = try eng.allocF32(rd),
            .tmp2 = try eng.allocF32(rd),
            .tmp3 = try eng.allocF32(rd),
            .tmp4 = try eng.allocF32(rd),
            .q = try eng.allocF32(rd),
            .k = try eng.allocF32(rd),
            .v = try eng.allocF32(rd),
            .g = try eng.allocF32(rd),
            .o = try eng.allocF32(rd),
            .swish_in = try eng.allocF32(rd * 4),
            .h_inner = try eng.allocF32(rd * 2),
        };
    }

    fn deinit(self: *DiffLayerScratch) void {
        self.b_norm.deinit();
        self.tmp1.deinit();
        self.tmp2.deinit();
        self.tmp3.deinit();
        self.tmp4.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.g.deinit();
        self.o.deinit();
        self.swish_in.deinit();
        self.h_inner.deinit();
    }
};

// ============================================================================
// AtomEncoder, AtomAttentionEncoder, AtomAttentionDecoder
// ============================================================================

const AtomEncoder = struct {
    embed_atom_features: gpu.Linear, // [128, 388] with bias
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
    structure_prediction: bool,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, structure_prediction: bool, prefer_bf16: bool) !AtomEncoder {
        var b: [256]u8 = undefined;
        const eaf = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.embed_atom_features", .{prefix}), true, prefer_bf16);
        errdefer eaf.deinit();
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
        if (structure_prediction) {
            s2c_n = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.s_to_c_trans.0", .{prefix}), true, true);
            errdefer if (s2c_n) |n| n.deinit();
            s2c_l = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.s_to_c_trans.1", .{prefix}), false, prefer_bf16);
            errdefer if (s2c_l) |l| l.deinit();
            z2p_n = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.z_to_p_trans.0", .{prefix}), true, true);
            errdefer if (z2p_n) |n| n.deinit();
            z2p_l = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.z_to_p_trans.1", .{prefix}), false, prefer_bf16);
        }
        errdefer if (s2c_n) |n| n.deinit();
        errdefer if (s2c_l) |l| l.deinit();
        errdefer if (z2p_n) |n| n.deinit();
        errdefer if (z2p_l) |l| l.deinit();

        const c2pq = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.c_to_p_trans_q.1", .{prefix}), false, prefer_bf16);
        errdefer c2pq.deinit();
        const c2pk = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.c_to_p_trans_k.1", .{prefix}), false, prefer_bf16);
        errdefer c2pk.deinit();
        const pm1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.p_mlp.1", .{prefix}), false, prefer_bf16);
        errdefer pm1.deinit();
        const pm3 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.p_mlp.3", .{prefix}), false, prefer_bf16);
        errdefer pm3.deinit();
        const pm5 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.p_mlp.5", .{prefix}), false, prefer_bf16);

        return .{
            .embed_atom_features = eaf,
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
            .structure_prediction = structure_prediction,
        };
    }

    fn deinit(self: AtomEncoder) void {
        self.embed_atom_features.deinit();
        self.w_pos.deinit();
        self.w_dist.deinit();
        self.w_mask.deinit();
        if (self.s_to_c_norm) |n| n.deinit();
        if (self.s_to_c_lin) |l| l.deinit();
        if (self.z_to_p_norm) |n| n.deinit();
        if (self.z_to_p_lin) |l| l.deinit();
        self.c_to_p_q.deinit();
        self.c_to_p_k.deinit();
        self.p_mlp_1.deinit();
        self.p_mlp_3.deinit();
        self.p_mlp_5.deinit();
    }

    fn forward(
        self: AtomEncoder,
        eng: *gpu.Engine,
        enc: *const metal.Encoder,
        inp: *const Boltz2Input,
        s_trunk: ?metal.Buffer,
        z_cond: ?metal.Buffer,
        q_out: metal.Buffer,
        c_out: metal.Buffer,
        p_out: metal.Buffer,
        c_tmp: metal.Buffer, // [N_pad, atom_s]
        cq_tmp: metal.Buffer, // [N_pad, atom_z]
        ck_tmp: metal.Buffer, // [N_pad, atom_z]
        p_tmp1: metal.Buffer, // [N_pad*128, atom_z]
        p_tmp2: metal.Buffer, // [N_pad*128, atom_z]
        s_tmp: ?metal.Buffer, // [T, token_s]
        s2c_tmp: ?metal.Buffer, // [T, atom_s]
        z_norm_tmp: ?metal.Buffer, // [T*T, token_z]
        z2p_tmp: ?metal.Buffer, // [T*T, atom_z]
    ) void {
        const N_pad = inp.n_atoms_pad;
        const T = inp.n_tokens;
        const NP128 = N_pad * window_k;

        eng.linear(enc, inp.atom_feats_buf, self.embed_atom_features, c_out, N_pad);
        // q = c (before s_to_c is added to c!)
        eng.copyCols(enc, c_out, q_out, N_pad, atom_s, atom_s, 0, atom_s, 0);

        // Initial pairwise geometric features
        eng.atomPairInit(enc, inp.ref_pos_buf, inp.atom_mask_buf, inp.atom_uid_buf, self.w_pos, self.w_dist, self.w_mask, p_out, N_pad, atom_z);

        var zp_opt: ?metal.Buffer = null;
        if (self.structure_prediction) {
            self.s_to_c_norm.?.forward(eng, enc, s_trunk.?, s_tmp.?, T, token_s);
            eng.linear(enc, s_tmp.?, self.s_to_c_lin.?, s2c_tmp.?, T);
            eng.gatherAddMasked(enc, c_out, s2c_tmp.?, inp.atom_tok_buf, inp.atom_mask_buf, N_pad, atom_s);

            self.z_to_p_norm.?.forward(eng, enc, z_cond.?, z_norm_tmp.?, T * T, token_z);
            eng.linear(enc, z_norm_tmp.?, self.z_to_p_lin.?, z2p_tmp.?, T * T);
            zp_opt = z2p_tmp.?;
        }

        // c_to_p_q(relu(c)) and c_to_p_k(relu(c))
        eng.copyCols(enc, c_out, c_tmp, N_pad, atom_s, atom_s, 0, atom_s, 0);
        eng.reluInplace(enc, c_tmp, N_pad * atom_s);
        eng.linear(enc, c_tmp, self.c_to_p_q, cq_tmp, N_pad);
        eng.linear(enc, c_tmp, self.c_to_p_k, ck_tmp, N_pad);
        eng.atomPairAdd(enc, p_out, cq_tmp, ck_tmp, zp_opt, inp.atom_tok_buf, inp.atom_mask_buf, N_pad, T, atom_z);

        // p += p_mlp(p): ReLU -> L1 -> ReLU -> L3 -> ReLU -> L5
        eng.copyCols(enc, p_out, p_tmp1, NP128, atom_z, atom_z, 0, atom_z, 0);
        eng.reluInplace(enc, p_tmp1, NP128 * atom_z);
        eng.linear(enc, p_tmp1, self.p_mlp_1, p_tmp2, NP128);
        eng.reluInplace(enc, p_tmp2, NP128 * atom_z);
        eng.linear(enc, p_tmp2, self.p_mlp_3, p_tmp1, NP128);
        eng.reluInplace(enc, p_tmp1, NP128 * atom_z);
        eng.gemmNT(enc, p_tmp1, self.p_mlp_5.w, null, p_out, NP128, atom_z, atom_z, true);
    }
};

// ============================================================================
// MSAModule (4 blocks)
// ============================================================================

const PairWeightedAvg = struct {
    norm_m: pf.LayerNorm,
    norm_z: pf.LayerNorm,
    proj_m: gpu.Linear, // [256, 64]
    proj_g: gpu.Linear, // [256, 64]
    proj_z: gpu.Linear, // [8, 128]
    proj_o: gpu.Linear, // [64, 256]

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !PairWeightedAvg {
        var b: [256]u8 = undefined;
        const nm = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.norm_m", .{prefix}), true, true);
        errdefer nm.deinit();
        const nz = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.norm_z", .{prefix}), true, true);
        errdefer nz.deinit();
        const pm = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_m", .{prefix}), false, prefer_bf16);
        errdefer pm.deinit();
        const pg = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_g", .{prefix}), false, prefer_bf16);
        errdefer pg.deinit();
        const pz = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_z", .{prefix}), false, prefer_bf16);
        errdefer pz.deinit();
        const po = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_o", .{prefix}), false, prefer_bf16);
        return .{ .norm_m = nm, .norm_z = nz, .proj_m = pm, .proj_g = pg, .proj_z = pz, .proj_o = po };
    }

    fn deinit(self: PairWeightedAvg) void {
        self.norm_m.deinit();
        self.norm_z.deinit();
        self.proj_m.deinit();
        self.proj_g.deinit();
        self.proj_z.deinit();
        self.proj_o.deinit();
    }
};

const OuterProductMean = struct {
    norm: pf.LayerNorm,
    proj_a: gpu.Linear, // [32, 64]
    proj_b: gpu.Linear, // [32, 64]
    proj_o: gpu.Linear, // [128, 1024] with bias!

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !OuterProductMean {
        var b: [256]u8 = undefined;
        const n = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.norm", .{prefix}), true, true);
        errdefer n.deinit();
        const pa = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_a", .{prefix}), false, prefer_bf16);
        errdefer pa.deinit();
        const pb = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_b", .{prefix}), false, prefer_bf16);
        errdefer pb.deinit();
        const po = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_o", .{prefix}), true, prefer_bf16);
        return .{ .norm = n, .proj_a = pa, .proj_b = pb, .proj_o = po };
    }

    fn deinit(self: OuterProductMean) void {
        self.norm.deinit();
        self.proj_a.deinit();
        self.proj_b.deinit();
        self.proj_o.deinit();
    }
};

const MsaLayer = struct {
    pwa: PairWeightedAvg,
    msa_transition: pf.Transition,
    opm: OuterProductMean,
    pair: pf.PairformerNoSeqLayer,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !MsaLayer {
        var b: [256]u8 = undefined;
        const pwa = try PairWeightedAvg.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pair_weighted_averaging", .{prefix}), prefer_bf16);
        errdefer pwa.deinit();
        const mt = try pf.Transition.load(eng, store, try std.fmt.bufPrint(&b, "{s}.msa_transition", .{prefix}), prefer_bf16);
        errdefer mt.deinit();
        const opm = try OuterProductMean.load(eng, store, try std.fmt.bufPrint(&b, "{s}.outer_product_mean", .{prefix}), prefer_bf16);
        errdefer opm.deinit();
        const pair = try pf.PairformerNoSeqLayer.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pairformer_layer", .{prefix}), prefer_bf16);
        return .{ .pwa = pwa, .msa_transition = mt, .opm = opm, .pair = pair };
    }

    fn deinit(self: MsaLayer) void {
        self.pwa.deinit();
        self.msa_transition.deinit();
        self.opm.deinit();
        self.pair.deinit();
    }
};

const ProjZLayer = struct {
    norm: pf.LayerNorm,
    lin: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !ProjZLayer {
        var b: [256]u8 = undefined;
        const n = try pf.LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.0", .{prefix}), true, true);
        errdefer n.deinit();
        const l = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.1", .{prefix}), false, prefer_bf16);
        return .{ .norm = n, .lin = l };
    }

    fn deinit(self: ProjZLayer) void {
        self.norm.deinit();
        self.lin.deinit();
    }
};

// ============================================================================
// Boltz-2 Input Featurization (Protein Monomer/Multimer + Optional A3M MSA)
// ============================================================================

pub const PocketCondition = struct {
    binder_asym: u32,
    pocket_tokens: []const u32,
    max_distance: f32 = 6.0,
};

pub const ContactCondition = struct {
    tok1: u32,
    tok2: u32,
    max_distance: f32 = 8.0,
};

const ContactCondWeights = struct {
    allocator: Allocator,
    encoding_unspecified: []f32, // [128]
    encoding_unselected: []f32, // [128]
    fourier_w: []f32, // [128]
    fourier_b: []f32, // [128]
    encoder_w: []f32, // [128 * 132]
    encoder_b: []f32, // [128]

    fn load(allocator: Allocator, store: *const st.Store, prefix: []const u8) !ContactCondWeights {
        var b: [256]u8 = undefined;
        const enc_unspec = try allocator.alloc(f32, token_z);
        errdefer allocator.free(enc_unspec);
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.encoding_unspecified", .{prefix}), enc_unspec);

        const enc_unsel = try allocator.alloc(f32, token_z);
        errdefer allocator.free(enc_unsel);
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.encoding_unselected", .{prefix}), enc_unsel);

        const fw = try allocator.alloc(f32, token_z);
        errdefer allocator.free(fw);
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.fourier_embedding.proj.weight", .{prefix}), fw);

        const fb = try allocator.alloc(f32, token_z);
        errdefer allocator.free(fb);
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.fourier_embedding.proj.bias", .{prefix}), fb);

        const ew = try allocator.alloc(f32, @as(usize, token_z) * 132);
        errdefer allocator.free(ew);
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.encoder.weight", .{prefix}), ew);

        const eb = try allocator.alloc(f32, token_z);
        errdefer allocator.free(eb);
        try store.copyAsF32(try std.fmt.bufPrint(&b, "{s}.encoder.bias", .{prefix}), eb);

        return .{
            .allocator = allocator,
            .encoding_unspecified = enc_unspec,
            .encoding_unselected = enc_unsel,
            .fourier_w = fw,
            .fourier_b = fb,
            .encoder_w = ew,
            .encoder_b = eb,
        };
    }

    fn deinit(self: ContactCondWeights) void {
        self.allocator.free(self.encoding_unspecified);
        self.allocator.free(self.encoding_unselected);
        self.allocator.free(self.fourier_w);
        self.allocator.free(self.fourier_b);
        self.allocator.free(self.encoder_w);
        self.allocator.free(self.encoder_b);
    }

    /// Exact Boltz-2 `ContactConditioning.forward` (`trunkv2.py:21-65`, `cutoff_min=4.0, cutoff_max=20.0`).
    /// Categories: 0=UNSPECIFIED, 1=UNSELECTED, 2=POCKET>BINDER, 3=BINDER>POCKET, 4=CONTACT.
    fn buildPairTensor(self: *const ContactCondWeights, eng: *gpu.Engine, T: u32, cat: []const u8, thresh: []const f32) !metal.Buffer {
        const tt: usize = @as(usize, T) * T;
        const buf = try eng.allocF32(tt * token_z);
        errdefer buf.deinit();
        const out = buf.slice(f32);

        const cutoff_min: f32 = 4.0;
        const cutoff_max: f32 = 20.0;
        const inv_span: f32 = 1.0 / (cutoff_max - cutoff_min);
        var cc_feat: [132]f32 = undefined;

        for (0..tt) |idx| {
            const dst = out[idx * token_z ..][0..token_z];
            const c = cat[idx];
            if (c == 0) {
                @memcpy(dst, self.encoding_unspecified);
            } else if (c == 1) {
                @memcpy(dst, self.encoding_unselected);
            } else {
                const t_norm = (thresh[idx] - cutoff_min) * inv_span;
                cc_feat[0] = if (c == 2) 1.0 else 0.0; // POCKET>BINDER
                cc_feat[1] = if (c == 3) 1.0 else 0.0; // BINDER>POCKET
                cc_feat[2] = if (c == 4) 1.0 else 0.0; // CONTACT
                cc_feat[3] = t_norm;
                for (0..token_z) |k| {
                    cc_feat[4 + k] = @cos(2.0 * std.math.pi * (t_norm * self.fourier_w[k] + self.fourier_b[k]));
                }
                for (0..token_z) |o| {
                    var sum: f32 = self.encoder_b[o];
                    const wrow = self.encoder_w[o * 132 ..][0..132];
                    for (0..132) |j| sum += wrow[j] * cc_feat[j];
                    dst[o] = sum;
                }
            }
        }
        return buf;
    }
};

/// Per-token structural template features for Boltz-2 `TemplateV2Module`.
pub const Boltz2Template = struct {
    allocator: Allocator,
    n_tokens: u32,
    res_type: []u32, // [T] Boltz-2 token ID (0..32, gap=1)
    cb_coords: [][3]f32, // [T] CB (or CA for Gly)
    cb_mask: []f32, // [T]
    ca_coords: [][3]f32, // [T] CA
    frame_rot: [][3][3]f32, // [T] columns = (e_x, e_y, e_z)
    frame_t: [][3]f32, // [T] frame origin (CA)
    frame_mask: []f32, // [T]
    visibility_ids: []u32, // [T]
    n_mapped_residues: usize,

    pub fn deinit(self: *Boltz2Template) void {
        self.allocator.free(self.res_type);
        self.allocator.free(self.cb_coords);
        self.allocator.free(self.cb_mask);
        self.allocator.free(self.ca_coords);
        self.allocator.free(self.frame_rot);
        self.allocator.free(self.frame_t);
        self.allocator.free(self.frame_mask);
        self.allocator.free(self.visibility_ids);
        self.* = undefined;
    }
};

fn buildBackboneFrame(n: [3]f32, ca: [3]f32, c: [3]f32) ?[3][3]f32 {
    var ex = [3]f32{ c[0] - ca[0], c[1] - ca[1], c[2] - ca[2] };
    const nx = @sqrt(ex[0] * ex[0] + ex[1] * ex[1] + ex[2] * ex[2]);
    if (nx < 1e-6) return null;
    ex[0] /= nx;
    ex[1] /= nx;
    ex[2] /= nx;
    const v = [3]f32{ n[0] - ca[0], n[1] - ca[1], n[2] - ca[2] };
    const dot = v[0] * ex[0] + v[1] * ex[1] + v[2] * ex[2];
    var ey = [3]f32{ v[0] - dot * ex[0], v[1] - dot * ex[1], v[2] - dot * ex[2] };
    const ny = @sqrt(ey[0] * ey[0] + ey[1] * ey[1] + ey[2] * ey[2]);
    if (ny < 1e-6) return null;
    ey[0] /= ny;
    ey[1] /= ny;
    ey[2] /= ny;
    const ez = [3]f32{
        ex[1] * ey[2] - ex[2] * ey[1],
        ex[2] * ey[0] - ex[0] * ey[2],
        ex[0] * ey[1] - ex[1] * ey[0],
    };
    return .{
        .{ ex[0], ey[0], ez[0] },
        .{ ex[1], ey[1], ez[1] },
        .{ ex[2], ey[2], ez[2] },
    };
}

/// Build a `Boltz2Template` from a parsed `.cif`/`.pdb` structure, mapping template residues onto `inp`.
pub fn buildTemplateFromParsed(
    allocator: Allocator,
    inp: *const Boltz2Input,
    parsed: *const sio.ParsedStructure,
    target_chain_idx: ?usize,
    template_chain_id: ?[]const u8,
    query_indices: []const u32,
    template_indices: []const u32,
) !Boltz2Template {
    const T: usize = inp.n_tokens;
    const res_type = try allocator.alloc(u32, T);
    errdefer allocator.free(res_type);
    const cb_coords = try allocator.alloc([3]f32, T);
    errdefer allocator.free(cb_coords);
    const cb_mask = try allocator.alloc(f32, T);
    errdefer allocator.free(cb_mask);
    const ca_coords = try allocator.alloc([3]f32, T);
    errdefer allocator.free(ca_coords);
    const frame_rot = try allocator.alloc([3][3]f32, T);
    errdefer allocator.free(frame_rot);
    const frame_t = try allocator.alloc([3]f32, T);
    errdefer allocator.free(frame_t);
    const frame_mask = try allocator.alloc(f32, T);
    errdefer allocator.free(frame_mask);
    const visibility_ids = try allocator.alloc(u32, T);
    errdefer allocator.free(visibility_ids);

    @memset(res_type, 1); // Boltz-2 gap token = 1
    @memset(cb_coords, .{ 0, 0, 0 });
    @memset(cb_mask, 0.0);
    @memset(ca_coords, .{ 0, 0, 0 });
    for (frame_rot) |*r| r.* = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    @memset(frame_t, .{ 0, 0, 0 });
    @memset(frame_mask, 0.0);
    @memcpy(visibility_ids, inp.asym_id);

    const fillResidue = struct {
        fn fill(
            parsed_s: *const sio.ParsedStructure,
            rstart: usize,
            rend: usize,
            t_idx: usize,
            rt_out: []u32,
            cb_out: [][3]f32,
            cbm_out: []f32,
            ca_out: [][3]f32,
            fr_out: [][3][3]f32,
            ft_out: [][3]f32,
            fm_out: []f32,
        ) bool {
            const comp = parsed_s.atoms[rstart].compId();
            if (sio.res3ToAa1(comp)) |aa1| {
                rt_out[t_idx] = aaCharToBoltzToken(aa1);
            } else if (sio.compToRna1(comp)) |r1| {
                rt_out[t_idx] = naCharToBoltzToken(r1, false);
            } else if (sio.compToDna1(comp)) |d1| {
                rt_out[t_idx] = naCharToBoltzToken(d1, true);
            }
            var n_pos: ?[3]f32 = null;
            var ca_pos: ?[3]f32 = null;
            var c_pos: ?[3]f32 = null;
            var cb_pos: ?[3]f32 = null;
            for (parsed_s.atoms[rstart..rend]) |at| {
                const an = at.atomName();
                if (std.mem.eql(u8, an, "N")) n_pos = at.pos else if (std.mem.eql(u8, an, "CA")) ca_pos = at.pos else if (std.mem.eql(u8, an, "C")) c_pos = at.pos else if (std.mem.eql(u8, an, "CB")) cb_pos = at.pos;
            }
            var mapped = false;
            if (cb_pos orelse ca_pos) |pb| {
                cb_out[t_idx] = pb;
                cbm_out[t_idx] = 1.0;
                mapped = true;
            }
            if (ca_pos) |ca| {
                ca_out[t_idx] = ca;
                ft_out[t_idx] = ca;
                if (n_pos) |np| if (c_pos) |cp| {
                    if (buildBackboneFrame(np, ca, cp)) |rm| {
                        fr_out[t_idx] = rm;
                        fm_out[t_idx] = 1.0;
                        mapped = true;
                    }
                };
            }
            return mapped;
        }
    }.fill;

    var n_mapped: usize = 0;

    // Group template polymer residues (optionally filtered by template_chain_id)
    const filter_cid: ?u8 = if (template_chain_id) |tc| (if (tc.len > 0) tc[0] else null) else null;
    const TplRes = struct { start: usize, end: usize, aa1: u8 };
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
            const aa1 = sio.res3ToAa1(a.compId()) orelse 'X';
            try tpl_res.append(allocator, .{ .start = rstart, .end = ai, .aa1 = aa1 });
        }
    }

    if (target_chain_idx != null and query_indices.len > 0 and query_indices.len == template_indices.len) {
        const target_asym: u32 = @intCast(target_chain_idx.?);
        var chain_toks: std.ArrayList(usize) = .empty;
        defer chain_toks.deinit(allocator);
        for (0..T) |t| {
            if (inp.asym_id[t] == target_asym) try chain_toks.append(allocator, t);
        }
        for (query_indices, template_indices) |qi, ti| {
            if (qi < chain_toks.items.len and ti < tpl_res.items.len) {
                const tr = tpl_res.items[ti];
                if (fillResidue(parsed, tr.start, tr.end, chain_toks.items[qi], res_type, cb_coords, cb_mask, ca_coords, frame_rot, frame_t, frame_mask)) {
                    n_mapped += 1;
                }
            }
        }
    } else {
        // Auto-align template onto target atoms via `sio.alignTemplateToTarget`
        const mapping = try sio.alignTemplateToTarget(allocator, parsed, inp.atoms);
        defer allocator.free(mapping.coords);
        defer allocator.free(mapping.mask);

        for (0..T) |t_idx| {
            if (target_chain_idx != null and inp.asym_id[t_idx] != target_chain_idx.?) continue;
            if (inp.mol_type[t_idx] != @backingInt(ChainKind.protein)) continue;
            const rep_a: usize = inp.token_to_rep_atom[t_idx];
            const ca_a: usize = inp.frames_idx[t_idx][1];
            const n_a: usize = inp.frames_idx[t_idx][0];
            const c_a: usize = inp.frames_idx[t_idx][2];
            res_type[t_idx] = inp.token_res_type[t_idx];
            if (rep_a < inp.atoms.len and mapping.mask[rep_a]) {
                cb_coords[t_idx] = .{ mapping.coords[rep_a * 3 + 0], mapping.coords[rep_a * 3 + 1], mapping.coords[rep_a * 3 + 2] };
                cb_mask[t_idx] = 1.0;
                n_mapped += 1;
            }
            if (ca_a < inp.atoms.len and mapping.mask[ca_a]) {
                const ca = [3]f32{ mapping.coords[ca_a * 3 + 0], mapping.coords[ca_a * 3 + 1], mapping.coords[ca_a * 3 + 2] };
                ca_coords[t_idx] = ca;
                frame_t[t_idx] = ca;
                if (n_a < inp.atoms.len and c_a < inp.atoms.len and mapping.mask[n_a] and mapping.mask[c_a]) {
                    const np = [3]f32{ mapping.coords[n_a * 3 + 0], mapping.coords[n_a * 3 + 1], mapping.coords[n_a * 3 + 2] };
                    const cp = [3]f32{ mapping.coords[c_a * 3 + 0], mapping.coords[c_a * 3 + 1], mapping.coords[c_a * 3 + 2] };
                    if (buildBackboneFrame(np, ca, cp)) |rm| {
                        frame_rot[t_idx] = rm;
                        frame_mask[t_idx] = 1.0;
                    }
                }
            }
        }
    }

    return .{
        .allocator = allocator,
        .n_tokens = @intCast(T),
        .res_type = res_type,
        .cb_coords = cb_coords,
        .cb_mask = cb_mask,
        .ca_coords = ca_coords,
        .frame_rot = frame_rot,
        .frame_t = frame_t,
        .frame_mask = frame_mask,
        .visibility_ids = visibility_ids,
        .n_mapped_residues = n_mapped,
    };
}

/// Official Boltz-2 `TemplateV2Module` (`boltz/model/modules/trunkv2.py:361-510`).
const TemplateV2Module = struct {
    z_norm: pf.LayerNorm, // [128]
    v_norm: pf.LayerNorm, // [64]
    z_proj: gpu.Linear, // [64, 128]
    a_proj: gpu.Linear, // [64, 109]
    u_proj: gpu.Linear, // [128, 64]
    layers: [2]pf.PairformerNoSeqLayer, // C=64

    const c_tpl: u32 = 64;
    const feat_dim: usize = 109; // 38 dgram + 1 cb_mask + 3 unit_vec + 1 frame_mask + 33 rt_i + 33 rt_j
    const num_bins: usize = 38;
    const min_dist: f32 = 3.25;
    const max_dist: f32 = 50.75;

    fn load(eng: *gpu.Engine, store: *const st.Store, prefer_bf16: bool) !?TemplateV2Module {
        if (store.get("template_module.a_proj.weight") == null) return null;
        const z_norm = try pf.LayerNorm.load(eng, store, "template_module.z_norm", true, true);
        errdefer z_norm.deinit();
        const v_norm = try pf.LayerNorm.load(eng, store, "template_module.v_norm", true, true);
        errdefer v_norm.deinit();
        const z_proj = try eng.loadLinear(store, "template_module.z_proj", false, prefer_bf16);
        errdefer z_proj.deinit();
        const a_proj = try eng.loadLinear(store, "template_module.a_proj", false, prefer_bf16);
        errdefer a_proj.deinit();
        const u_proj = try eng.loadLinear(store, "template_module.u_proj", false, prefer_bf16);
        errdefer u_proj.deinit();
        const l0 = try pf.PairformerNoSeqLayer.load(eng, store, "template_module.pairformer.layers.0", prefer_bf16);
        errdefer l0.deinit();
        const l1 = try pf.PairformerNoSeqLayer.load(eng, store, "template_module.pairformer.layers.1", prefer_bf16);
        return .{
            .z_norm = z_norm,
            .v_norm = v_norm,
            .z_proj = z_proj,
            .a_proj = a_proj,
            .u_proj = u_proj,
            .layers = .{ l0, l1 },
        };
    }

    fn deinit(self: TemplateV2Module) void {
        self.z_norm.deinit();
        self.v_norm.deinit();
        self.z_proj.deinit();
        self.a_proj.deinit();
        self.u_proj.deinit();
        self.layers[0].deinit();
        self.layers[1].deinit();
    }

    fn forwardAdd(
        self: TemplateV2Module,
        eng: *gpu.Engine,
        z_trunk: metal.Buffer, // [T*T, 128] updated in place
        templates: []const Boltz2Template,
        T: u32,
        z_norm_128: metal.Buffer, // scratch [T*T, 128]
    ) !void {
        if (templates.len == 0) return;
        var valid_count: usize = 0;
        for (templates) |tpl| {
            if (tpl.n_mapped_residues > 0 and tpl.n_tokens == T) valid_count += 1;
        }
        if (valid_count == 0) return;

        const TT: usize = @as(usize, T) * T;
        const a_buf = try eng.allocF32(TT * feat_dim);
        defer a_buf.deinit();
        const z_base = try eng.allocF32(TT * c_tpl);
        defer z_base.deinit();
        const v_buf = try eng.allocF32(TT * c_tpl);
        defer v_buf.deinit();
        const v_acc = try eng.allocF32(TT * c_tpl);
        defer v_acc.deinit();
        const u_buf = try eng.allocF32(TT * token_z);
        defer u_buf.deinit();
        var tpl_sc = try pf.Scratch.init(eng, T, c_tpl, c_tpl, 1, 4, 32);
        defer tpl_sc.deinit();

        @memset(v_acc.slice(f32)[0 .. TT * c_tpl], 0.0);

        // Precompute z_base = z_proj(z_norm(z_trunk))
        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            self.z_norm.forward(eng, &enc, z_trunk, z_norm_128, @intCast(TT), token_z);
            eng.linear(&enc, z_norm_128, self.z_proj, z_base, @intCast(TT));
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // Boundaries: linspace(3.25, 50.75, 37)
        var boundaries: [num_bins - 1]f32 = undefined;
        for (0..(num_bins - 1)) |bi| {
            boundaries[bi] = min_dist + (max_dist - min_dist) * (@as(f32, @floatFromInt(bi)) / @as(f32, @floatFromInt(num_bins - 2)));
        }

        for (templates) |tpl| {
            if (tpl.n_mapped_residues == 0 or tpl.n_tokens != T) continue;
            const a_s = a_buf.slice(f32)[0 .. TT * feat_dim];
            @memset(a_s, 0.0);
            for (0..T) |i| {
                const ri = tpl.res_type[i];
                const cb_i = tpl.cb_coords[i];
                const cbm_i = tpl.cb_mask[i];
                const rm_i = tpl.frame_rot[i];
                const ft_i = tpl.frame_t[i];
                const fm_i = tpl.frame_mask[i];
                const vis_i = tpl.visibility_ids[i];
                for (0..T) |j| {
                    const base = (i * T + j) * feat_dim;
                    const same_vis = (vis_i == tpl.visibility_ids[j]);
                    if (same_vis) {
                        const cb_j = tpl.cb_coords[j];
                        const dx = cb_i[0] - cb_j[0];
                        const dy = cb_i[1] - cb_j[1];
                        const dz = cb_i[2] - cb_j[2];
                        const dist = @sqrt(dx * dx + dy * dy + dz * dz);
                        var bin: usize = 0;
                        for (boundaries) |be| {
                            if (dist > be) bin += 1;
                        }
                        a_s[base + bin] = 1.0;
                        a_s[base + num_bins] = cbm_i * tpl.cb_mask[j];

                        // Unit vector of ca_j in frame i: R_i^T * (ca_j - frame_t_i)
                        const ca_j = tpl.ca_coords[j];
                        const vx = ca_j[0] - ft_i[0];
                        const vy = ca_j[1] - ft_i[1];
                        const vz = ca_j[2] - ft_i[2];
                        const lx = rm_i[0][0] * vx + rm_i[1][0] * vy + rm_i[2][0] * vz;
                        const ly = rm_i[0][1] * vx + rm_i[1][1] * vy + rm_i[2][1] * vz;
                        const lz = rm_i[0][2] * vx + rm_i[1][2] * vy + rm_i[2][2] * vz;
                        const ln = @sqrt(lx * lx + ly * ly + lz * lz);
                        if (ln > 1e-6) {
                            a_s[base + num_bins + 1] = lx / ln;
                            a_s[base + num_bins + 2] = ly / ln;
                            a_s[base + num_bins + 3] = lz / ln;
                        }
                        a_s[base + num_bins + 4] = fm_i * tpl.frame_mask[j];
                    }
                    const rj = tpl.res_type[j];
                    if (ri < num_tokens) a_s[base + num_bins + 5 + ri] = 1.0;
                    if (rj < num_tokens) a_s[base + num_bins + 5 + num_tokens + rj] = 1.0;
                }
            }

            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.linear(&enc, a_buf, self.a_proj, v_buf, @intCast(TT));
            eng.addScaled(&enc, v_buf, z_base, @intCast(TT * c_tpl), 1.0);
            for (self.layers) |layer| {
                layer.forward(eng, &enc, v_buf, T, &tpl_sc);
            }
            self.v_norm.forward(eng, &enc, v_buf, v_buf, @intCast(TT), c_tpl);
            eng.addScaled(&enc, v_acc, v_buf, @intCast(TT * c_tpl), 1.0 / @as(f32, @floatFromInt(valid_count)));
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // u = u_proj(relu(mean_v)); z_trunk += u
        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);
        eng.reluInplace(&enc, v_acc, @intCast(TT * c_tpl));
        eng.linear(&enc, v_acc, self.u_proj, u_buf, @intCast(TT));
        eng.addScaled(&enc, z_trunk, u_buf, @intCast(TT * token_z), 1.0);
        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);
    }
};

pub const Boltz2Input = struct {
    allocator: Allocator,
    n_chains: u32,
    n_tokens: u32,
    n_atoms_real: u32,
    n_atoms_pad: u32,
    n_msa: u32,
    max_atoms_per_token: u32,

    // Host metadata (for CIF output & confidence metrics)
    residue_index: []u32,
    asym_id: []u32,
    entity_id: []u32,
    sym_id: []u32,
    mol_type: []u32, // 0=PROTEIN, 1=DNA, 2=RNA, 3=NONPOLYMER
    token_res_type: []u32, // Boltz-2 token IDs (0..32)
    token_to_rep_atom: []u32, // CB/CA (protein), C4/C2 (DNA/RNA), atom (ligand)
    frames_idx: [][3]u32, // (N,CA,C) or (C1',C3',C4') or dynamic for ligands
    atom_to_token: []u32, // [n_atoms_pad]
    atoms: []AtomRecord, // [n_atoms_real]

    // GPU input buffers
    atom_feats_buf: metal.Buffer, // [N_pad, 388]
    ref_pos_buf: metal.Buffer, // [N_pad, 3]
    atom_mask_buf: metal.Buffer, // [N_pad]
    atom_uid_buf: metal.Buffer, // [N_pad] u32
    atom_tok_buf: metal.Buffer, // [N_pad] u32
    atom_tok_or_pad_buf: metal.Buffer, // [N_pad] u32 (atom_tok[a] for real, T for pad)
    token_center_atom_buf: metal.Buffer, // [T] u32 (CA / C1' / ligand atom)
    pool_idx_buf: metal.Buffer, // [T, max_atoms] u32
    pool_w_buf: metal.Buffer, // [T, max_atoms] f32
    res_type_oh_buf: metal.Buffer, // [T, 33]
    mol_type_buf: metal.Buffer, // [T] u32
    token_ones_buf: metal.Buffer, // [T] f32 (all 1.0)
    token_bonds_buf: metal.Buffer, // [T*T, 1] f32
    type_bonds_buf: metal.Buffer, // [T*T] u32
    msa_profile_buf: metal.Buffer, // [T, 34] ([profile(33), deletion_mean(1)])
    msa_profile_aff_buf: metal.Buffer, // [T, 34] single-seq (S=1) profile for InputEmbedder(affinity=True)
    rel_pos_feats_buf: metal.Buffer, // [T*T, 139]
    msa_feats_buf: metal.Buffer, // [S*T, 36] ([msa_oh(33), has_del(1), del_val(1), paired(1)])
    msa_mask_buf: metal.Buffer, // [S*T]
    // Optional native Boltz-2 ContactConditioning (pocket & contact constraints)
    contact_cat: ?[]u8 = null, // [T*T]: 0=UNSPECIFIED, 1=UNSELECTED, 2=POCKET>BINDER, 3=BINDER>POCKET, 4=CONTACT
    contact_thresh: ?[]f32 = null, // [T*T]: max_distance in Angstroms
    // Optional native Boltz-2 cyclic peptide conditioning (`cyclic_period` [T])
    cyclic_period: ?[]f32 = null,

    pub fn deinit(self: *Boltz2Input) void {
        if (self.contact_cat) |cc| self.allocator.free(cc);
        if (self.contact_thresh) |ct| self.allocator.free(ct);
        if (self.cyclic_period) |cp| self.allocator.free(cp);
        self.allocator.free(self.residue_index);
        self.allocator.free(self.asym_id);
        self.allocator.free(self.entity_id);
        self.allocator.free(self.sym_id);
        self.allocator.free(self.mol_type);
        self.allocator.free(self.token_res_type);
        self.allocator.free(self.token_to_rep_atom);
        self.allocator.free(self.frames_idx);
        self.allocator.free(self.atom_to_token);
        self.allocator.free(self.atoms);
        self.atom_feats_buf.deinit();
        self.ref_pos_buf.deinit();
        self.atom_mask_buf.deinit();
        self.atom_uid_buf.deinit();
        self.atom_tok_buf.deinit();
        self.atom_tok_or_pad_buf.deinit();
        self.token_center_atom_buf.deinit();
        self.pool_idx_buf.deinit();
        self.pool_w_buf.deinit();
        self.res_type_oh_buf.deinit();
        self.mol_type_buf.deinit();
        self.token_ones_buf.deinit();
        self.token_bonds_buf.deinit();
        self.type_bonds_buf.deinit();
        self.msa_profile_buf.deinit();
        self.msa_profile_aff_buf.deinit();
        self.rel_pos_feats_buf.deinit();
        self.msa_feats_buf.deinit();
        self.msa_mask_buf.deinit();
        self.* = undefined;
    }

    /// Configure native Boltz-2 `ContactConditioning` (`POCKET>BINDER`, `BINDER>POCKET`, `CONTACT`)
    /// matching `boltz/data/feature/featurizerv2.py:710-765`.
    pub fn setContactConditioning(
        self: *Boltz2Input,
        pockets: []const PocketCondition,
        contacts: []const ContactCondition,
    ) !void {
        if (pockets.len == 0 and contacts.len == 0) return;
        const T: usize = self.n_tokens;
        const tt = T * T;
        if (self.contact_cat) |old| self.allocator.free(old);
        if (self.contact_thresh) |old| self.allocator.free(old);

        const cat = try self.allocator.alloc(u8, tt);
        errdefer self.allocator.free(cat);
        const thresh = try self.allocator.alloc(f32, tt);
        errdefer self.allocator.free(thresh);
        // Official Boltz-2 initializes all pairs to UNSELECTED (1) when pocket/contact constraints are active
        @memset(cat, 1);
        @memset(thresh, 0.0);

        for (pockets) |pk| {
            for (0..T) |bi| {
                if (self.asym_id[bi] != pk.binder_asym) continue;
                for (pk.pocket_tokens) |pi| {
                    if (pi >= T) continue;
                    cat[bi * T + pi] = 3; // BINDER>POCKET
                    cat[pi * T + bi] = 2; // POCKET>BINDER
                    thresh[bi * T + pi] = pk.max_distance;
                    thresh[pi * T + bi] = pk.max_distance;
                }
            }
        }
        for (contacts) |ct| {
            if (ct.tok1 < T and ct.tok2 < T) {
                cat[@as(usize, ct.tok1) * T + ct.tok2] = 4; // CONTACT
                cat[@as(usize, ct.tok2) * T + ct.tok1] = 4; // CONTACT
                thresh[@as(usize, ct.tok1) * T + ct.tok2] = ct.max_distance;
                thresh[@as(usize, ct.tok2) * T + ct.tok1] = ct.max_distance;
            }
        }
        self.contact_cat = cat;
        self.contact_thresh = thresh;
    }

    pub fn build(
        allocator: Allocator,
        eng: *gpu.Engine,
        chains: []const []const u8,
        msa_opt: ?*const msa_mod.Msa,
        max_msa_seqs: u32,
        ref_pos_override: ?[]const f32,
    ) !Boltz2Input {
        const inputs = try allocator.alloc(ChainInput, chains.len);
        defer allocator.free(inputs);
        for (chains, inputs) |seq, *dst| dst.* = .{ .protein = seq };
        return buildComplex(allocator, eng, inputs, msa_opt, max_msa_seqs, ref_pos_override);
    }

    fn chainsSameEntity(a: ChainInput, b: ChainInput) bool {
        return switch (a) {
            .protein => |sa| switch (b) {
                .protein => |sb| std.mem.eql(u8, sa, sb),
                else => false,
            },
            .dna => |sa| switch (b) {
                .dna => |sb| std.mem.eql(u8, sa, sb),
                else => false,
            },
            .rna => |sa| switch (b) {
                .rna => |sb| std.mem.eql(u8, sa, sb),
                else => false,
            },
            .ligand => |la| switch (b) {
                .ligand => |lb| blk: {
                    if (la == lb) break :blk true;
                    if (!std.mem.eql(u8, la.comp_id, lb.comp_id)) break :blk false;
                    if (la.atoms.len != lb.atoms.len or la.bonds.len != lb.bonds.len) break :blk false;
                    for (la.atoms, lb.atoms) |aa_i, ab_i| {
                        if (aa_i.element != ab_i.element) break :blk false;
                    }
                    break :blk true;
                },
                else => false,
            },
        };
    }

    fn makeAtomRecord(
        is_het: bool,
        element: u8,
        name: []const u8,
        comp: []const u8,
        chain_id: u8,
        entity_id: u32,
        resseq: u32,
    ) AtomRecord {
        var an: [4]u8 = .{ ' ', ' ', ' ', ' ' };
        const an_len: usize = @min(name.len, 4);
        @memcpy(an[0..an_len], name[0..an_len]);
        var cid: [8]u8 = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' };
        const cid_len: usize = @min(comp.len, 8);
        @memcpy(cid[0..cid_len], comp[0..cid_len]);
        return .{
            .is_het = is_het,
            .element = element,
            .atom_name = an,
            .atom_name_len = @intCast(an_len),
            .comp_id = cid,
            .comp_id_len = @intCast(cid_len),
            .chain_id = chain_id,
            .entity_id = entity_id,
            .resseq = resseq,
        };
    }

    pub fn buildComplex(
        allocator: Allocator,
        eng: *gpu.Engine,
        chains: []const ChainInput,
        msa_opt: ?*const msa_mod.Msa,
        max_msa_seqs: u32,
        ref_pos_override: ?[]const f32,
    ) !Boltz2Input {
        return buildCropped(allocator, eng, chains, msa_opt, max_msa_seqs, ref_pos_override, null, null);
    }

    /// Build Boltz-2 input tensors with per-chain block-diagonal MSAs (unified YAML / AF3 JSON).
    pub fn buildComplexMultiMsa(
        allocator: Allocator,
        eng: *gpu.Engine,
        chains: []const ChainInput,
        chain_msas: ?[]const ?*const msa_mod.Msa,
        max_msa_seqs: u32,
        ref_pos_override: ?[]const f32,
    ) !Boltz2Input {
        var any_multi = false;
        var single_opt: ?*const msa_mod.Msa = null;
        if (chain_msas) |cm| {
            var count_nonnull: usize = 0;
            for (cm, 0..) |om, ci| {
                if (om) |m| {
                    if (m.rows.len > 1) {
                        count_nonnull += 1;
                        if (ci == 0) single_opt = m else any_multi = true;
                    }
                }
            }
            if (count_nonnull > 1) any_multi = true;
        }
        if (!any_multi) {
            return buildCropped(allocator, eng, chains, single_opt, max_msa_seqs, ref_pos_override, null, null);
        }
        // Build combined block-diagonal MSA across chains so every chain's homologs populate its exact token span
        var inp = try buildCropped(allocator, eng, chains, null, 1, ref_pos_override, null, null);
        errdefer inp.deinit();

        const cm = chain_msas.?;
        const T: usize = inp.n_tokens;
        var extra_rows: usize = 0;
        for (cm) |om| {
            if (om) |m| {
                if (m.rows.len > 1) extra_rows += m.rows.len - 1;
            }
        }
        const S: u32 = @intCast(@min(1 + extra_rows, @max(max_msa_seqs, 1)));
        if (S <= 1) return inp;

        const new_mf = try eng.allocF32(@as(usize, S) * T * (num_tokens + 3));
        errdefer new_mf.deinit();
        const new_mm = try eng.allocF32(@as(usize, S) * T);
        errdefer new_mm.deinit();
        const mf = new_mf.slice(f32);
        const mm = new_mm.slice(f32);
        @memset(mf, 0.0);
        @memset(mm, 1.0);

        const prof = inp.msa_profile_buf.slice(f32);
        const prof_aff = inp.msa_profile_aff_buf.slice(f32);
        @memset(prof, 0.0);
        @memset(prof_aff, 0.0);

        // Row 0: query sequence
        for (0..T) |ti| {
            const tok = inp.token_res_type[ti];
            const base = ti * (num_tokens + 3);
            mf[base + tok] = 1.0;
            mf[base + num_tokens + 2] = 1.0;
            prof_aff[ti * (num_tokens + 1) + tok] = 1.0;
        }

        // Fill per-chain unpaired rows round-robin across chains so later chains are never starved
        var next_ri = try allocator.alloc(usize, cm.len);
        defer allocator.free(next_ri);
        @memset(next_ri, 1);

        var row_cur: usize = 1;
        while (row_cur < S) {
            var progressed = false;
            for (cm, 0..) |om, ci| {
                if (row_cur >= S) break;
                const m = om orelse continue;
                const ri = next_ri[ci];
                if (ri >= m.rows.len) continue;
                next_ri[ci] = ri + 1;
                progressed = true;

                const row = m.rows[ri];
                const dels = if (ri < m.deletions.len) m.deletions[ri] else null;
                for (0..T) |ti| {
                    var tok: u32 = 1; // gap '-'
                    var d_cnt: f32 = 0.0;
                    const mt = inp.mol_type[ti];
                    if (inp.asym_id[ti] == ci and (mt == @backingInt(ChainKind.protein) or mt == @backingInt(ChainKind.rna))) {
                        const lpos = inp.residue_index[ti];
                        if (lpos < row.len) {
                            tok = if (mt == @backingInt(ChainKind.protein))
                                aaCharToBoltzToken(row[lpos])
                            else
                                naCharToBoltzToken(row[lpos], false);
                            if (dels) |ds| if (lpos < ds.len) {
                                d_cnt = @floatFromInt(ds[lpos]);
                            };
                        }
                    }
                    const has_del: f32 = if (d_cnt > 0.0) 1.0 else 0.0;
                    const del_val: f32 = (std.math.pi / 2.0) * std.math.atan(d_cnt / 3.0);
                    const base = (row_cur * T + ti) * (num_tokens + 3);
                    mf[base + tok] = 1.0;
                    mf[base + num_tokens + 0] = has_del;
                    mf[base + num_tokens + 1] = del_val;
                    mf[base + num_tokens + 2] = 0.0;
                }
                row_cur += 1;
            }
            if (!progressed) break;
        }
        const eff_s: u32 = @intCast(row_cur);
        const inv_s: f32 = 1.0 / @as(f32, @floatFromInt(eff_s));
        for (0..eff_s) |si| {
            for (0..T) |ti| {
                const base = (si * T + ti) * (num_tokens + 3);
                for (0..num_tokens) |k| {
                    prof[ti * (num_tokens + 1) + k] += mf[base + k] * inv_s;
                }
                prof[ti * (num_tokens + 1) + num_tokens] += mf[base + num_tokens + 1] * inv_s;
            }
        }

        inp.msa_feats_buf.deinit();
        inp.msa_mask_buf.deinit();
        inp.msa_feats_buf = new_mf;
        inp.msa_mask_buf = new_mm;
        inp.n_msa = eff_s;
        return inp;
    }

    /// Enable native Boltz-2 `cyclic_period` conditioning and cyclic relative residue encoding
    /// (`boltz/model/modules/encodersv2.py:64-70`) for the specified chain indices.
    pub fn setCyclicChains(self: *Boltz2Input, cyclic_chains: []const u32) !void {
        if (cyclic_chains.len == 0) return;
        const T: usize = self.n_tokens;
        const cp = if (self.cyclic_period) |old| old else blk: {
            const buf = try self.allocator.alloc(f32, T);
            self.cyclic_period = buf;
            break :blk buf;
        };
        @memset(cp, 0.0);

        // Compute per-chain token counts
        const ch_lens = try self.allocator.alloc(u32, self.n_chains);
        defer self.allocator.free(ch_lens);
        @memset(ch_lens, 0);
        for (self.asym_id) |aid| {
            if (aid < ch_lens.len) ch_lens[aid] += 1;
        }
        var any_cyc = false;
        for (0..T) |ti| {
            const aid = self.asym_id[ti];
            for (cyclic_chains) |cc| {
                if (aid == cc and aid < ch_lens.len and ch_lens[aid] > 1) {
                    cp[ti] = @floatFromInt(ch_lens[aid]);
                    any_cyc = true;
                    break;
                }
            }
        }
        if (!any_cyc) return;

        // Recompute d_residue one-hot slice (cols 0..65) in rel_pos_feats_buf with cyclic wrap
        const rpf = self.rel_pos_feats_buf.slice(f32);
        for (0..T) |i| {
            const pi = cp[i];
            for (0..T) |j| {
                const base = (i * T + j) * 139;
                if (self.asym_id[i] != self.asym_id[j]) continue;
                var d_res_f: f32 = @floatFromInt(@as(i64, self.residue_index[i]) - @as(i64, self.residue_index[j]));
                if (pi > 0.0) {
                    d_res_f = d_res_f - pi * @round(d_res_f / pi);
                }
                const d_bin: usize = @intCast(std.math.clamp(@as(i64, @intFromFloat(@round(d_res_f))) + 32, 0, 64));
                @memset(rpf[base .. base + 66], 0.0);
                rpf[base + d_bin] = 1.0;
            }
        }
    }

    /// Inject symmetric covalent bonds (e.g. disulfide, covalent ligand, cyclic peptide)
    /// into `token_bonds` and `type_bonds` (`boltz_bond_type = 6` for covalent, `1` for single).
    pub fn addTokenBonds(self: *Boltz2Input, pairs: []const [2]u32, boltz_bond_type: u32) void {
        const T: usize = self.n_tokens;
        const tb = self.token_bonds_buf.slice(f32);
        const ty = self.type_bonds_buf.slice(u32);
        for (pairs) |pr| {
            const a = pr[0];
            const b = pr[1];
            if (a < T and b < T and a != b) {
                tb[@as(usize, a) * T + b] = 1.0;
                tb[@as(usize, b) * T + a] = 1.0;
                ty[@as(usize, a) * T + b] = boltz_bond_type;
                ty[@as(usize, b) * T + a] = boltz_bond_type;
            }
        }
    }

    /// Build Boltz-2 input tensors, optionally keeping only tokens where `keep_token_mask[orig_t]` is true
    /// (preserving original `residue_index`, `asym_id`, `entity_id`, `sym_id`, ligand bonds, and MSA column alignment).
    /// When `kept_atom_indices_out` is non-null, appends the original uncropped atom index of each kept atom.
    pub fn buildCropped(
        allocator: Allocator,
        eng: *gpu.Engine,
        chains: []const ChainInput,
        msa_opt: ?*const msa_mod.Msa,
        max_msa_seqs: u32,
        ref_pos_override: ?[]const f32,
        keep_token_mask: ?[]const bool,
        kept_atom_indices_out: ?*std.ArrayList(u32),
    ) !Boltz2Input {
        var full_total_tokens: usize = 0;
        var total_tokens: usize = 0;
        var total_atoms: usize = 0;
        var max_apt: usize = 0;
        var first_protein_len: usize = 0;
        for (chains, 0..) |ch_in, c_idx| {
            switch (ch_in) {
                .protein => |seq| {
                    if (c_idx == 0) first_protein_len = seq.len;
                    for (seq) |ch| {
                        const tmpl = aa.lookupOrUnk(ch) orelse return error.UnknownAminoAcid;
                        const keep = if (keep_token_mask) |km| km[full_total_tokens] else true;
                        full_total_tokens += 1;
                        if (keep) {
                            total_tokens += 1;
                            total_atoms += tmpl.atoms.len;
                            max_apt = @max(max_apt, tmpl.atoms.len);
                        }
                    }
                },
                .dna => |seq| {
                    for (seq) |ch| {
                        const tmpl = na.getDna(ch) orelse return error.UnknownNucleotide;
                        const keep = if (keep_token_mask) |km| km[full_total_tokens] else true;
                        full_total_tokens += 1;
                        if (keep) {
                            total_tokens += 1;
                            total_atoms += tmpl.atoms.len;
                            max_apt = @max(max_apt, tmpl.atoms.len);
                        }
                    }
                },
                .rna => |seq| {
                    for (seq) |ch| {
                        const tmpl = na.getRna(ch) orelse return error.UnknownNucleotide;
                        const keep = if (keep_token_mask) |km| km[full_total_tokens] else true;
                        full_total_tokens += 1;
                        if (keep) {
                            total_tokens += 1;
                            total_atoms += tmpl.atoms.len;
                            max_apt = @max(max_apt, tmpl.atoms.len);
                        }
                    }
                },
                .ligand => |lig| {
                    if (lig.atoms.len == 0) return error.EmptyLigand;
                    for (0..lig.atoms.len) |_| {
                        const keep = if (keep_token_mask) |km| km[full_total_tokens] else true;
                        full_total_tokens += 1;
                        if (keep) {
                            total_tokens += 1;
                            total_atoms += 1;
                            max_apt = @max(max_apt, 1);
                        }
                    }
                },
            }
        }
        if (keep_token_mask) |km| {
            if (km.len != full_total_tokens) return error.InvalidCropMask;
        }
        if (total_tokens == 0) return error.EmptySequence;

        const T: u32 = @intCast(total_tokens);
        const N_real: u32 = @intCast(total_atoms);
        const N_pad: u32 = ((N_real + window_q - 1) / window_q) * window_q;
        const max_apt_u32: u32 = @intCast(max_apt);

        const orig_token_idx = try allocator.alloc(u32, T);
        defer allocator.free(orig_token_idx);
        const residue_index = try allocator.alloc(u32, T);
        errdefer allocator.free(residue_index);
        const asym_id = try allocator.alloc(u32, T);
        errdefer allocator.free(asym_id);
        const entity_id = try allocator.alloc(u32, T);
        errdefer allocator.free(entity_id);
        const sym_id = try allocator.alloc(u32, T);
        errdefer allocator.free(sym_id);
        const mol_type = try allocator.alloc(u32, T);
        errdefer allocator.free(mol_type);
        const token_res_type = try allocator.alloc(u32, T);
        errdefer allocator.free(token_res_type);
        const token_to_rep_atom = try allocator.alloc(u32, T);
        errdefer allocator.free(token_to_rep_atom);
        const frames_idx = try allocator.alloc([3]u32, T);
        errdefer allocator.free(frames_idx);
        const atom_to_token = try allocator.alloc(u32, N_pad);
        errdefer allocator.free(atom_to_token);
        @memset(atom_to_token, 0);
        const atoms_meta = try allocator.alloc(AtomRecord, N_real);
        errdefer allocator.free(atoms_meta);

        // Identify unique entities -> entity_id & sym_id
        var uniq_ents: std.ArrayList(ChainInput) = .empty;
        defer uniq_ents.deinit(allocator);
        var uniq_counts: std.ArrayList(u32) = .empty;
        defer uniq_counts.deinit(allocator);

        const atom_feats_buf = try eng.allocF32(@as(usize, N_pad) * atom_feature_dim);
        errdefer atom_feats_buf.deinit();
        const ref_pos_buf = try eng.allocF32(@as(usize, N_pad) * 3);
        errdefer ref_pos_buf.deinit();
        const atom_mask_buf = try eng.allocF32(N_pad);
        errdefer atom_mask_buf.deinit();
        const atom_uid_buf = try eng.allocU32(N_pad);
        errdefer atom_uid_buf.deinit();
        const atom_tok_buf = try eng.allocU32(N_pad);
        errdefer atom_tok_buf.deinit();
        const atom_tok_or_pad_buf = try eng.allocU32(N_pad);
        errdefer atom_tok_or_pad_buf.deinit();
        const token_center_atom_buf = try eng.allocU32(T);
        errdefer token_center_atom_buf.deinit();
        const pool_idx_buf = try eng.allocU32(@as(usize, T) * max_apt_u32);
        errdefer pool_idx_buf.deinit();
        const pool_w_buf = try eng.allocF32(@as(usize, T) * max_apt_u32);
        errdefer pool_w_buf.deinit();
        const res_type_oh_buf = try eng.allocF32(@as(usize, T) * num_tokens);
        errdefer res_type_oh_buf.deinit();
        const mol_type_buf = try eng.allocU32(T);
        errdefer mol_type_buf.deinit();
        const token_ones_buf = try eng.allocF32(T);
        errdefer token_ones_buf.deinit();
        const token_bonds_buf = try eng.allocF32(@as(usize, T) * T);
        errdefer token_bonds_buf.deinit();
        const type_bonds_buf = try eng.allocU32(@as(usize, T) * T);
        errdefer type_bonds_buf.deinit();

        const af = atom_feats_buf.slice(f32);
        const rp = ref_pos_buf.slice(f32);
        const am = atom_mask_buf.slice(f32);
        const auid = atom_uid_buf.slice(u32);
        const atok = atom_tok_buf.slice(u32);
        const atok_pad = atom_tok_or_pad_buf.slice(u32);
        const tcenter = token_center_atom_buf.slice(u32);
        const pidx = pool_idx_buf.slice(u32);
        const pw = pool_w_buf.slice(f32);
        const rtoh = res_type_oh_buf.slice(f32);
        const mt_gpu = mol_type_buf.slice(u32);
        const tones = token_ones_buf.slice(f32);
        const tbonds = token_bonds_buf.slice(f32);
        const tybonds = type_bonds_buf.slice(u32);

        @memset(af, 0.0);
        @memset(rp, 0.0);
        @memset(am, 0.0);
        @memset(auid, 0);
        @memset(atok, 0);
        @memset(atok_pad, T);
        @memset(tcenter, 0);
        @memset(pidx, 0);
        @memset(pw, 0.0);
        @memset(rtoh, 0.0);
        @memset(mt_gpu, 0);
        @memset(tones, 1.0);
        @memset(tbonds, 0.0);
        @memset(tybonds, 0);

        const chain_letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";

        var t_idx: u32 = 0;
        var a_idx: u32 = 0;
        var orig_t_idx: u32 = 0;
        var orig_a_idx: u32 = 0;
        var uid_counter: u32 = 0;

        for (chains, 0..) |ch_in, c_idx| {
            var eid: u32 = 0;
            var found = false;
            for (uniq_ents.items, 0..) |u, ui| {
                if (chainsSameEntity(u, ch_in)) {
                    eid = @intCast(ui);
                    found = true;
                    break;
                }
            }
            if (!found) {
                eid = @intCast(uniq_ents.items.len);
                try uniq_ents.append(allocator, ch_in);
                try uniq_counts.append(allocator, 0);
            }
            const sid = uniq_counts.items[eid];
            uniq_counts.items[eid] += 1;
            const chain_char: u8 = chain_letters[c_idx % chain_letters.len];

            switch (ch_in) {
                .protein => |seq| {
                    for (seq, 0..) |ch, r_idx| {
                        const tmpl = aa.lookupOrUnk(ch).?;
                        const keep = if (keep_token_mask) |km| km[orig_t_idx] else true;
                        const cur_orig_t = orig_t_idx;
                        orig_t_idx += 1;
                        if (!keep) {
                            orig_a_idx += @intCast(tmpl.atoms.len);
                            continue;
                        }
                        const boltz_tok: u32 = @as(u32, tmpl.restype_idx) + 2;
                        const cur_uid = uid_counter;
                        uid_counter += 1;

                        orig_token_idx[t_idx] = cur_orig_t;
                        residue_index[t_idx] = @intCast(r_idx);
                        asym_id[t_idx] = @intCast(c_idx);
                        entity_id[t_idx] = eid;
                        sym_id[t_idx] = sid;
                        mol_type[t_idx] = @backingInt(ChainKind.protein);
                        mt_gpu[t_idx] = mol_type[t_idx];
                        token_res_type[t_idx] = boltz_tok;
                        rtoh[@as(usize, t_idx) * num_tokens + boltz_tok] = 1.0;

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

                        const pool_weight: f32 = 1.0 / (@as(f32, @floatFromInt(tmpl.atoms.len)) + 1e-6);
                        token_to_rep_atom[t_idx] = a_idx + tmpl.rep_atom_local;
                        tcenter[t_idx] = a_idx + 1; // CA
                        frames_idx[t_idx] = .{ a_idx + 0, a_idx + 1, a_idx + 2 }; // N, CA, C

                        for (tmpl.atoms, 0..) |at, li| {
                            const cur_orig_a = orig_a_idx;
                            orig_a_idx += 1;
                            if (kept_atom_indices_out) |out_list| try out_list.append(allocator, cur_orig_a);
                            const px: f32 = if (ref_pos_override) |ov| ov[@as(usize, a_idx) * 3 + 0] else (at.ref_pos[0] - mean[0]);
                            const py: f32 = if (ref_pos_override) |ov| ov[@as(usize, a_idx) * 3 + 1] else (at.ref_pos[1] - mean[1]);
                            const pz: f32 = if (ref_pos_override) |ov| ov[@as(usize, a_idx) * 3 + 2] else (at.ref_pos[2] - mean[2]);
                            rp[@as(usize, a_idx) * 3 + 0] = px;
                            rp[@as(usize, a_idx) * 3 + 1] = py;
                            rp[@as(usize, a_idx) * 3 + 2] = pz;

                            const base = @as(usize, a_idx) * atom_feature_dim;
                            af[base + 0] = px;
                            af[base + 1] = py;
                            af[base + 2] = pz;
                            af[base + 3] = at.charge;
                            af[base + 4 + at.element] = 1.0;

                            for (0..4) |ci| {
                                const code: usize = if (ci < at.name.len) @as(usize, at.name[ci] - 32) else 0;
                                af[base + 4 + num_elements + ci * 64 + code] = 1.0;
                            }

                            am[a_idx] = 1.0;
                            auid[a_idx] = cur_uid;
                            atok[a_idx] = t_idx;
                            atok_pad[a_idx] = t_idx;
                            atom_to_token[a_idx] = t_idx;
                            atoms_meta[a_idx] = makeAtomRecord(false, at.element, at.name, &tmpl.code3, chain_char, eid + 1, @intCast(r_idx + 1));

                            pidx[@as(usize, t_idx) * max_apt_u32 + li] = a_idx;
                            pw[@as(usize, t_idx) * max_apt_u32 + li] = pool_weight;
                            a_idx += 1;
                        }
                        t_idx += 1;
                    }
                },
                .dna, .rna => |seq| {
                    const is_dna = (ch_in == .dna);
                    for (seq, 0..) |ch, r_idx| {
                        const tmpl = (if (is_dna) na.getDna(ch) else na.getRna(ch)).?;
                        const keep = if (keep_token_mask) |km| km[orig_t_idx] else true;
                        const cur_orig_t = orig_t_idx;
                        orig_t_idx += 1;
                        if (!keep) {
                            orig_a_idx += @intCast(tmpl.atoms.len);
                            continue;
                        }
                        const cur_uid = uid_counter;
                        uid_counter += 1;

                        orig_token_idx[t_idx] = cur_orig_t;
                        residue_index[t_idx] = @intCast(r_idx);
                        asym_id[t_idx] = @intCast(c_idx);
                        entity_id[t_idx] = eid;
                        sym_id[t_idx] = sid;
                        mol_type[t_idx] = tmpl.mol_type;
                        mt_gpu[t_idx] = tmpl.mol_type;
                        token_res_type[t_idx] = tmpl.token_id;
                        rtoh[@as(usize, t_idx) * num_tokens + tmpl.token_id] = 1.0;

                        const pool_weight: f32 = 1.0 / (@as(f32, @floatFromInt(tmpl.atoms.len)) + 1e-6);
                        token_to_rep_atom[t_idx] = a_idx + tmpl.disto_idx;
                        tcenter[t_idx] = a_idx + tmpl.center_idx; // C1'
                        frames_idx[t_idx] = .{
                            a_idx + tmpl.frame_idx[0],
                            a_idx + tmpl.frame_idx[1],
                            a_idx + tmpl.frame_idx[2],
                        };

                        for (tmpl.atoms, 0..) |at, li| {
                            const cur_orig_a = orig_a_idx;
                            orig_a_idx += 1;
                            if (kept_atom_indices_out) |out_list| try out_list.append(allocator, cur_orig_a);
                            const px: f32 = if (ref_pos_override) |ov| ov[@as(usize, a_idx) * 3 + 0] else at.pos[0];
                            const py: f32 = if (ref_pos_override) |ov| ov[@as(usize, a_idx) * 3 + 1] else at.pos[1];
                            const pz: f32 = if (ref_pos_override) |ov| ov[@as(usize, a_idx) * 3 + 2] else at.pos[2];
                            rp[@as(usize, a_idx) * 3 + 0] = px;
                            rp[@as(usize, a_idx) * 3 + 1] = py;
                            rp[@as(usize, a_idx) * 3 + 2] = pz;

                            const base = @as(usize, a_idx) * atom_feature_dim;
                            af[base + 0] = px;
                            af[base + 1] = py;
                            af[base + 2] = pz;
                            af[base + 3] = at.charge;
                            af[base + 4 + at.element] = 1.0;

                            for (0..4) |ci| {
                                const code: usize = if (ci < at.name.len) @as(usize, at.name[ci] - 32) else 0;
                                af[base + 4 + num_elements + ci * 64 + code] = 1.0;
                            }

                            am[a_idx] = 1.0;
                            auid[a_idx] = cur_uid;
                            atok[a_idx] = t_idx;
                            atok_pad[a_idx] = t_idx;
                            atom_to_token[a_idx] = t_idx;
                            atoms_meta[a_idx] = makeAtomRecord(false, at.element, at.name, tmpl.comp_id, chain_char, eid + 1, @intCast(r_idx + 1));

                            pidx[@as(usize, t_idx) * max_apt_u32 + li] = a_idx;
                            pw[@as(usize, t_idx) * max_apt_u32 + li] = pool_weight;
                            a_idx += 1;
                        }
                        t_idx += 1;
                    }
                },
                .ligand => |lig| {
                    // All heavy atoms of a nonpolymer ligand share the same ref_space_uid and res_idx=0
                    const lig_uid = uid_counter;
                    uid_counter += 1;
                    const pool_weight: f32 = 1.0 / (1.0 + 1e-6);
                    const lig_atom_to_tok = try allocator.alloc(?u32, lig.atoms.len);
                    defer allocator.free(lig_atom_to_tok);
                    @memset(lig_atom_to_tok, null);

                    for (lig.atoms, 0..) |at, la_i| {
                        const keep = if (keep_token_mask) |km| km[orig_t_idx] else true;
                        const cur_orig_t = orig_t_idx;
                        const cur_orig_a = orig_a_idx;
                        orig_t_idx += 1;
                        orig_a_idx += 1;
                        if (!keep) continue;
                        if (kept_atom_indices_out) |out_list| try out_list.append(allocator, cur_orig_a);
                        lig_atom_to_tok[la_i] = t_idx;

                        orig_token_idx[t_idx] = cur_orig_t;
                        residue_index[t_idx] = 0;
                        asym_id[t_idx] = @intCast(c_idx);
                        entity_id[t_idx] = eid;
                        sym_id[t_idx] = sid;
                        mol_type[t_idx] = @backingInt(ChainKind.nonpolymer);
                        mt_gpu[t_idx] = @backingInt(ChainKind.nonpolymer);
                        token_res_type[t_idx] = 22; // UNK
                        rtoh[@as(usize, t_idx) * num_tokens + 22] = 1.0;

                        token_to_rep_atom[t_idx] = a_idx;
                        tcenter[t_idx] = a_idx;
                        frames_idx[t_idx] = .{ 0, 0, 0 }; // Computed dynamically in ConfidenceModule

                        const px: f32 = if (ref_pos_override) |ov| ov[@as(usize, a_idx) * 3 + 0] else at.pos[0];
                        const py: f32 = if (ref_pos_override) |ov| ov[@as(usize, a_idx) * 3 + 1] else at.pos[1];
                        const pz: f32 = if (ref_pos_override) |ov| ov[@as(usize, a_idx) * 3 + 2] else at.pos[2];
                        rp[@as(usize, a_idx) * 3 + 0] = px;
                        rp[@as(usize, a_idx) * 3 + 1] = py;
                        rp[@as(usize, a_idx) * 3 + 2] = pz;

                        const base = @as(usize, a_idx) * atom_feature_dim;
                        af[base + 0] = px;
                        af[base + 1] = py;
                        af[base + 2] = pz;
                        af[base + 3] = at.charge;
                        af[base + 4 + at.element] = 1.0;

                        const aname = at.nameSlice();
                        for (0..4) |ci| {
                            const code: usize = if (ci < aname.len and aname[ci] >= 32 and aname[ci] < 96) @as(usize, aname[ci] - 32) else 0;
                            af[base + 4 + num_elements + ci * 64 + code] = 1.0;
                        }

                        am[a_idx] = 1.0;
                        auid[a_idx] = lig_uid;
                        atok[a_idx] = t_idx;
                        atok_pad[a_idx] = t_idx;
                        atom_to_token[a_idx] = t_idx;
                        atoms_meta[a_idx] = makeAtomRecord(true, at.element, aname, lig.comp_id, chain_char, eid + 1, 1);

                        pidx[@as(usize, t_idx) * max_apt_u32 + 0] = a_idx;
                        pw[@as(usize, t_idx) * max_apt_u32 + 0] = pool_weight;
                        a_idx += 1;
                        t_idx += 1;
                    }

                    // Populate symmetric token_bonds & type_bonds (+1 offset already in lig_mod.LigandBond.boltz_type)
                    for (lig.bonds) |bond| {
                        const ti = lig_atom_to_tok[bond.a1] orelse continue;
                        const tj = lig_atom_to_tok[bond.a2] orelse continue;
                        tbonds[@as(usize, ti) * T + tj] = 1.0;
                        tbonds[@as(usize, tj) * T + ti] = 1.0;
                        tybonds[@as(usize, ti) * T + tj] = bond.boltz_type;
                        tybonds[@as(usize, tj) * T + ti] = bond.boltz_type;
                    }
                },
            }
        }

        // RelativePositionEncoder features: [T*T, 139]
        // r_max=32 (66 + 66), same_entity (1), s_max=2 (6), fix_sym_check=true
        const rel_pos_feats_buf = try eng.allocF32(@as(usize, T) * T * 139);
        errdefer rel_pos_feats_buf.deinit();
        const rpf = rel_pos_feats_buf.slice(f32);
        @memset(rpf, 0.0);
        for (0..T) |i| {
            for (0..T) |j| {
                const base = (i * T + j) * 139;
                const same_chain = asym_id[i] == asym_id[j];
                const same_res = residue_index[i] == residue_index[j];
                const same_ent = entity_id[i] == entity_id[j];

                const d_res: usize = if (same_chain)
                    @intCast(std.math.clamp(@as(i64, residue_index[i]) - @as(i64, residue_index[j]) + 32, 0, 64))
                else
                    65;
                rpf[base + d_res] = 1.0;

                const d_tok: usize = if (same_chain and same_res)
                    @intCast(std.math.clamp(@as(i64, orig_token_idx[i]) - @as(i64, orig_token_idx[j]) + 32, 0, 64))
                else
                    65;
                rpf[base + 66 + d_tok] = 1.0;

                rpf[base + 132] = if (same_ent) 1.0 else 0.0;

                const d_chain: usize = if (!same_ent)
                    5
                else
                    @intCast(std.math.clamp(@as(i64, sym_id[i]) - @as(i64, sym_id[j]) + 2, 0, 4));
                rpf[base + 133 + d_chain] = 1.0;
            }
        }

        // MSA features ([S, T, 36]), profile ([T, 34]), and single-seq affinity profile ([T, 34])
        // Supports either full-width MSA (cols == full_total_tokens) or first-protein-chain MSA (cols == first_protein_len)
        const msa_cols: usize = if (msa_opt != null and msa_opt.?.rows.len > 0) msa_opt.?.rows[0].len else 0;
        const use_msa = (msa_cols > 0 and (msa_cols == full_total_tokens or (first_protein_len > 0 and msa_cols == first_protein_len)));
        const S: u32 = if (use_msa) @intCast(@min(msa_opt.?.rows.len, max_msa_seqs)) else 1;

        const msa_profile_buf = try eng.allocF32(@as(usize, T) * (num_tokens + 1));
        errdefer msa_profile_buf.deinit();
        const msa_profile_aff_buf = try eng.allocF32(@as(usize, T) * (num_tokens + 1));
        errdefer msa_profile_aff_buf.deinit();
        const msa_feats_buf = try eng.allocF32(@as(usize, S) * T * (num_tokens + 3));
        errdefer msa_feats_buf.deinit();
        const msa_mask_buf = try eng.allocF32(@as(usize, S) * T);
        errdefer msa_mask_buf.deinit();

        const prof = msa_profile_buf.slice(f32);
        const prof_aff = msa_profile_aff_buf.slice(f32);
        const mf = msa_feats_buf.slice(f32);
        const mm = msa_mask_buf.slice(f32);
        @memset(prof, 0.0);
        @memset(prof_aff, 0.0);
        @memset(mf, 0.0);
        @memset(mm, 1.0);

        if (use_msa) {
            const msa_data = msa_opt.?;
            const inv_s: f32 = 1.0 / @as(f32, @floatFromInt(S));
            for (0..S) |s_i| {
                const row = msa_data.rows[s_i];
                const dels = if (s_i < msa_data.deletions.len) msa_data.deletions[s_i] else null;
                const paired_val: f32 = if (s_i == 0) 1.0 else 0.0;
                for (0..T) |ti| {
                    const orig_ti: usize = orig_token_idx[ti];
                    const in_msa_span = (orig_ti < msa_cols);
                    const tok: u32 = if (s_i == 0)
                        token_res_type[ti]
                    else if (in_msa_span)
                        aaCharToBoltzToken(row[orig_ti])
                    else
                        1; // gap '-' for non-MSA chains on homologous rows
                    const d_cnt: f32 = if (in_msa_span) (if (dels) |ds| @floatFromInt(ds[orig_ti]) else 0.0) else 0.0;
                    const has_del: f32 = if (d_cnt > 0.0) 1.0 else 0.0;
                    const del_val: f32 = (std.math.pi / 2.0) * std.math.atan(d_cnt / 3.0);

                    const base = (s_i * T + ti) * (num_tokens + 3);
                    mf[base + tok] = 1.0;
                    mf[base + num_tokens + 0] = has_del;
                    mf[base + num_tokens + 1] = del_val;
                    mf[base + num_tokens + 2] = paired_val;

                    prof[ti * (num_tokens + 1) + tok] += inv_s;
                    prof[ti * (num_tokens + 1) + num_tokens] += del_val * inv_s;
                    if (s_i == 0) {
                        prof_aff[ti * (num_tokens + 1) + tok] = 1.0;
                        prof_aff[ti * (num_tokens + 1) + num_tokens] = del_val;
                    }
                }
            }
        } else {
            // Single-sequence dummy MSA (S = 1, paired = 1, deletions = 0)
            for (0..T) |ti| {
                const tok = token_res_type[ti];
                const base = ti * (num_tokens + 3);
                mf[base + tok] = 1.0;
                mf[base + num_tokens + 2] = 1.0; // msa_paired = 1 for query row
                prof[ti * (num_tokens + 1) + tok] = 1.0;
                prof_aff[ti * (num_tokens + 1) + tok] = 1.0;
            }
        }

        return .{
            .allocator = allocator,
            .n_chains = @intCast(chains.len),
            .n_tokens = T,
            .n_atoms_real = N_real,
            .n_atoms_pad = N_pad,
            .n_msa = S,
            .max_atoms_per_token = max_apt_u32,
            .residue_index = residue_index,
            .asym_id = asym_id,
            .entity_id = entity_id,
            .sym_id = sym_id,
            .mol_type = mol_type,
            .token_res_type = token_res_type,
            .token_to_rep_atom = token_to_rep_atom,
            .frames_idx = frames_idx,
            .atom_to_token = atom_to_token,
            .atoms = atoms_meta,
            .atom_feats_buf = atom_feats_buf,
            .ref_pos_buf = ref_pos_buf,
            .atom_mask_buf = atom_mask_buf,
            .atom_uid_buf = atom_uid_buf,
            .atom_tok_buf = atom_tok_buf,
            .atom_tok_or_pad_buf = atom_tok_or_pad_buf,
            .token_center_atom_buf = token_center_atom_buf,
            .pool_idx_buf = pool_idx_buf,
            .pool_w_buf = pool_w_buf,
            .res_type_oh_buf = res_type_oh_buf,
            .mol_type_buf = mol_type_buf,
            .token_ones_buf = token_ones_buf,
            .token_bonds_buf = token_bonds_buf,
            .type_bonds_buf = type_bonds_buf,
            .msa_profile_buf = msa_profile_buf,
            .msa_profile_aff_buf = msa_profile_aff_buf,
            .rel_pos_feats_buf = rel_pos_feats_buf,
            .msa_feats_buf = msa_feats_buf,
            .msa_mask_buf = msa_mask_buf,
        };
    }
};

fn aaCharToBoltzToken(ch: u8) u32 {
    if (ch == '-') return 1;
    if (aa.lookup(ch)) |tmpl| return @as(u32, tmpl.restype_idx) + 2;
    return 22; // UNK
}

fn naCharToBoltzToken(ch: u8, is_dna: bool) u32 {
    if (ch == '-') return 1;
    if (is_dna) {
        if (na.getDna(ch)) |t| return t.token_id;
        return 32; // DN
    }
    if (na.getRna(ch)) |t| return t.token_id;
    return 27; // N
}

// ============================================================================
// Full Boltz-2 Model Weights & Forward Passes
// ============================================================================

pub const ConfidenceResult = struct {
    allocator: Allocator,
    plddt_token: []f32, // [T] in [0, 100]
    plddt_atom: []f32, // [N_real] in [0, 100] (broadcast from token)
    mean_plddt: f32, // [0, 100]
    ptm: f32,
    iptm: f32,
    ligand_iptm: f32,
    gpde: f32,
    has_clash: bool,
    ranking_score: f32,
    ipsae: f32 = 0.0,
    pdockq: f32 = 0.0,
    pdockq2: f32 = 0.0,
    lis: f32 = 0.0,

    pub fn deinit(self: *ConfidenceResult) void {
        self.allocator.free(self.plddt_token);
        self.allocator.free(self.plddt_atom);
        self.* = undefined;
    }
};

pub const Boltz2 = struct {
    allocator: Allocator,

    // 1. InputEmbedder
    in_atom_encoder: AtomEncoder,
    in_atom_enc_proj_z: ProjZLayer,
    in_atom_layers: []DiffusionTransformerLayer, // 3
    in_atom_to_token: gpu.Linear, // [384, 128]
    res_type_encoding: gpu.Linear, // [384, 33]
    msa_profile_encoding: gpu.Linear, // [384, 34]
    in_const_s_table: metal.Buffer, // [4, 384] = method[1] + modified[0] + mol_type[0..3]
    cyclic_cond_lin: ?gpu.Linear = null, // [384, 1] input_embedder.cyclic_conditioning_init
    template_module: ?TemplateV2Module = null,

    // 2. Trunk init & recycle
    s_init_lin: gpu.Linear,
    z_init_1: gpu.Linear,
    z_init_2: gpu.Linear,
    rel_pos_lin: gpu.Linear, // [128, 139]
    token_bonds_lin: gpu.Linear, // [128, 1]
    token_bonds_type: metal.Buffer, // [7, 128]
    contact_unspecified: metal.Buffer, // [128]
    contact_cond: ContactCondWeights,
    s_norm: pf.LayerNorm,
    z_norm: pf.LayerNorm,
    s_recycle: gpu.Linear,
    z_recycle: gpu.Linear,

    // 3. MSAModule
    msa_proj: gpu.Linear, // [64, 36]
    msa_s_proj: gpu.Linear, // [64, 384]
    msa_layers: []MsaLayer, // 4

    // 4. PairformerModule (64) + Distogram
    pairformer_layers: []pf.PairformerLayer, // 64
    distogram_lin: gpu.Linear, // [64, 128] with bias

    // 5. DiffusionConditioning
    pw_init_norm: pf.LayerNorm, // 256
    pw_init_lin: gpu.Linear, // [128, 256]
    pw_transitions: [2]pf.Transition,
    dc_atom_encoder: AtomEncoder,
    dc_atom_enc_proj_z: [3]ProjZLayer,
    dc_atom_dec_proj_z: [3]ProjZLayer,
    dc_token_proj_z: []ProjZLayer, // 24

    // 6. DiffusionModule (Score Model)
    sc_norm_single: pf.LayerNorm, // 768
    sc_single_embed: gpu.Linear, // [768, 768] with bias
    sc_fourier_w: []f32, // [256] on CPU
    sc_fourier_b: []f32, // [256] on CPU
    sc_norm_fourier: pf.LayerNorm, // 256
    sc_fourier_to_single: gpu.Linear, // [768, 256]
    sc_transitions: [2]pf.Transition,
    sm_r_to_q: gpu.Linear, // [128, 3]
    sm_atom_enc_layers: []DiffusionTransformerLayer, // 3
    sm_atom_to_token: gpu.Linear, // [768, 128]
    sm_s_to_a_norm: pf.LayerNorm, // 768
    sm_s_to_a_lin: gpu.Linear, // [768, 768]
    sm_token_layers: []DiffusionTransformerLayer, // 24
    tok_all_gates_w: ?gpu.WeightBuf = null, // [48*768, 768] bf16
    tok_all_gates_b: ?metal.Buffer = null, // [48*768] f32
    sm_a_norm: pf.LayerNorm, // 768
    sm_a_to_q: gpu.Linear, // [128, 768]
    sm_atom_dec_layers: []DiffusionTransformerLayer, // 3
    sm_pos_norm: pf.LayerNorm, // 128
    sm_pos_lin: gpu.Linear, // [3, 128]

    // 7. ConfidenceModule
    conf_s_inputs_norm: pf.LayerNorm,
    conf_s_norm: pf.LayerNorm,
    conf_s_input_to_s: gpu.Linear,
    conf_z_norm: pf.LayerNorm,
    conf_rel_pos_lin: gpu.Linear,
    conf_token_bonds_lin: gpu.Linear, // [128, 1]
    conf_token_bonds_type: metal.Buffer, // [7, 128]
    conf_contact_unspecified: metal.Buffer, // [128]
    conf_contact_cond: ContactCondWeights,
    conf_s_to_z: gpu.Linear,
    conf_s_to_z_t: gpu.Linear,
    conf_s_to_z_p1: gpu.Linear,
    conf_s_to_z_p2: gpu.Linear,
    conf_s_to_z_pout: gpu.Linear,
    conf_boundaries: []f32, // [63]
    conf_dist_embed: metal.Buffer, // [64, 128]
    conf_pf_layers: []pf.PairformerLayer, // 8
    conf_plddt: gpu.Linear, // [50, 384]
    conf_pae_intra: gpu.Linear, // [64, 128]
    conf_pae_inter: gpu.Linear, // [64, 128]
    conf_pde_intra: gpu.Linear, // [64, 128]
    conf_pde_inter: gpu.Linear, // [64, 128]

    pub fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefer_bf16: bool) !Boltz2 {
        eng.beginWeightCacheStore(store, prefer_bf16);
        errdefer eng.abortWeightCache();
        var b: [256]u8 = undefined;

        const in_atom_encoder = try AtomEncoder.load(eng, store, "input_embedder.atom_encoder", false, prefer_bf16);
        const in_atom_enc_proj_z = try ProjZLayer.load(eng, store, "input_embedder.atom_enc_proj_z", prefer_bf16);
        const in_atom_layers = try allocator.alloc(DiffusionTransformerLayer, 3);
        for (0..3) |i| {
            in_atom_layers[i] = try DiffusionTransformerLayer.load(
                eng,
                store,
                try std.fmt.bufPrint(&b, "input_embedder.atom_attention_encoder.atom_encoder.diffusion_transformer.layers.{d}", .{i}),
                4,
                prefer_bf16,
            );
        }
        const in_atom_to_token = try eng.loadLinear(store, "input_embedder.atom_attention_encoder.atom_to_token_trans.0", false, prefer_bf16);
        const res_type_encoding = try eng.loadLinear(store, "input_embedder.res_type_encoding", false, prefer_bf16);
        errdefer res_type_encoding.deinit();
        const msa_profile_encoding = try eng.loadLinear(store, "input_embedder.msa_profile_encoding", false, prefer_bf16);
        errdefer msa_profile_encoding.deinit();
        const cyclic_cond_lin: ?gpu.Linear = if (store.get("input_embedder.cyclic_conditioning_init.weight") != null)
            try eng.loadLinear(store, "input_embedder.cyclic_conditioning_init", false, false)
        else
            null;
        errdefer if (cyclic_cond_lin) |cl| cl.deinit();
        const template_module = try TemplateV2Module.load(eng, store, prefer_bf16);
        errdefer if (template_module) |tm| tm.deinit();

        // Pre-sum constant conditioning vectors per mol_type (0=PROTEIN, 1=DNA, 2=RNA, 3=NONPOLYMER)
        const in_const_s_table = try eng.allocF32(4 * token_s);
        {
            const m_emb = try eng.loadF32(store, "input_embedder.method_conditioning_init.weight");
            defer m_emb.deinit();
            const mod_emb = try eng.loadF32(store, "input_embedder.modified_conditioning_init.weight");
            defer mod_emb.deinit();
            const mol_emb = try eng.loadF32(store, "input_embedder.mol_type_conditioning_init.weight");
            defer mol_emb.deinit();
            const dst = in_const_s_table.slice(f32);
            const ms = m_emb.slice(f32);
            const mods = mod_emb.slice(f32);
            const mols = mol_emb.slice(f32);
            for (0..4) |mt| {
                for (0..token_s) |c| {
                    dst[mt * token_s + c] = ms[method_xray * token_s + c] + mods[0 * token_s + c] + mols[mt * token_s + c];
                }
            }
        }

        const s_init_lin = try eng.loadLinear(store, "s_init", false, prefer_bf16);
        const z_init_1 = try eng.loadLinear(store, "z_init_1", false, prefer_bf16);
        const z_init_2 = try eng.loadLinear(store, "z_init_2", false, prefer_bf16);
        const rel_pos_lin = try eng.loadLinear(store, "rel_pos.linear_layer", false, prefer_bf16);
        const token_bonds_lin = try eng.loadLinear(store, "token_bonds", false, false);
        const token_bonds_type = try eng.loadF32(store, "token_bonds_type.weight");
        const contact_unspecified = try eng.loadF32(store, "contact_conditioning.encoding_unspecified");
        const contact_cond = try ContactCondWeights.load(allocator, store, "contact_conditioning");

        const s_norm = try pf.LayerNorm.load(eng, store, "s_norm", true, true);
        const z_norm = try pf.LayerNorm.load(eng, store, "z_norm", true, true);
        const s_recycle = try eng.loadLinear(store, "s_recycle", false, prefer_bf16);
        const z_recycle = try eng.loadLinear(store, "z_recycle", false, prefer_bf16);

        const msa_proj = try eng.loadLinear(store, "msa_module.msa_proj", false, prefer_bf16);
        const msa_s_proj = try eng.loadLinear(store, "msa_module.s_proj", false, prefer_bf16);
        const msa_layers = try allocator.alloc(MsaLayer, 4);
        for (0..4) |i| {
            msa_layers[i] = try MsaLayer.load(eng, store, try std.fmt.bufPrint(&b, "msa_module.layers.{d}", .{i}), prefer_bf16);
        }

        const pairformer_layers = try allocator.alloc(pf.PairformerLayer, 64);
        for (0..64) |i| {
            pairformer_layers[i] = try pf.PairformerLayer.load(eng, store, try std.fmt.bufPrint(&b, "pairformer_module.layers.{d}", .{i}), 16, prefer_bf16);
        }
        const distogram_lin = try eng.loadLinear(store, "distogram_module.distogram", true, false);

        // DiffusionConditioning
        const pw_init_norm = try pf.LayerNorm.load(eng, store, "diffusion_conditioning.pairwise_conditioner.dim_pairwise_init_proj.0", true, true);
        const pw_init_lin = try eng.loadLinear(store, "diffusion_conditioning.pairwise_conditioner.dim_pairwise_init_proj.1", false, prefer_bf16);
        var pw_transitions: [2]pf.Transition = undefined;
        for (0..2) |i| {
            pw_transitions[i] = try pf.Transition.load(eng, store, try std.fmt.bufPrint(&b, "diffusion_conditioning.pairwise_conditioner.transitions.{d}", .{i}), prefer_bf16);
        }
        const dc_atom_encoder = try AtomEncoder.load(eng, store, "diffusion_conditioning.atom_encoder", true, prefer_bf16);
        var dc_atom_enc_proj_z: [3]ProjZLayer = undefined;
        var dc_atom_dec_proj_z: [3]ProjZLayer = undefined;
        for (0..3) |i| {
            dc_atom_enc_proj_z[i] = try ProjZLayer.load(eng, store, try std.fmt.bufPrint(&b, "diffusion_conditioning.atom_enc_proj_z.{d}", .{i}), prefer_bf16);
            dc_atom_dec_proj_z[i] = try ProjZLayer.load(eng, store, try std.fmt.bufPrint(&b, "diffusion_conditioning.atom_dec_proj_z.{d}", .{i}), prefer_bf16);
        }
        const dc_token_proj_z = try allocator.alloc(ProjZLayer, 24);
        for (0..24) |i| {
            dc_token_proj_z[i] = try ProjZLayer.load(eng, store, try std.fmt.bufPrint(&b, "diffusion_conditioning.token_trans_proj_z.{d}", .{i}), prefer_bf16);
        }

        // DiffusionModule
        const sc_norm_single = try pf.LayerNorm.load(eng, store, "structure_module.score_model.single_conditioner.norm_single", true, true);
        const sc_single_embed = try eng.loadLinear(store, "structure_module.score_model.single_conditioner.single_embed", true, prefer_bf16);
        const sc_fourier_w = try allocator.alloc(f32, 256);
        const sc_fourier_b = try allocator.alloc(f32, 256);
        try store.copyAsF32("structure_module.score_model.single_conditioner.fourier_embed.proj.weight", sc_fourier_w);
        try store.copyAsF32("structure_module.score_model.single_conditioner.fourier_embed.proj.bias", sc_fourier_b);
        const sc_norm_fourier = try pf.LayerNorm.load(eng, store, "structure_module.score_model.single_conditioner.norm_fourier", true, true);
        const sc_fourier_to_single = try eng.loadLinear(store, "structure_module.score_model.single_conditioner.fourier_to_single", false, prefer_bf16);
        var sc_transitions: [2]pf.Transition = undefined;
        for (0..2) |i| {
            sc_transitions[i] = try pf.Transition.load(eng, store, try std.fmt.bufPrint(&b, "structure_module.score_model.single_conditioner.transitions.{d}", .{i}), prefer_bf16);
        }
        const sm_r_to_q = try eng.loadLinear(store, "structure_module.score_model.atom_attention_encoder.r_to_q_trans", false, false);
        const sm_atom_enc_layers = try allocator.alloc(DiffusionTransformerLayer, 3);
        for (0..3) |i| {
            sm_atom_enc_layers[i] = try DiffusionTransformerLayer.load(
                eng,
                store,
                try std.fmt.bufPrint(&b, "structure_module.score_model.atom_attention_encoder.atom_encoder.diffusion_transformer.layers.{d}", .{i}),
                4,
                prefer_bf16,
            );
        }
        const sm_atom_to_token = try eng.loadLinear(store, "structure_module.score_model.atom_attention_encoder.atom_to_token_trans.0", false, prefer_bf16);
        const sm_s_to_a_norm = try pf.LayerNorm.load(eng, store, "structure_module.score_model.s_to_a_linear.0", true, true);
        const sm_s_to_a_lin = try eng.loadLinear(store, "structure_module.score_model.s_to_a_linear.1", false, prefer_bf16);
        const sm_token_layers = try allocator.alloc(DiffusionTransformerLayer, 24);
        for (0..24) |i| {
            sm_token_layers[i] = try DiffusionTransformerLayer.load(
                eng,
                store,
                try std.fmt.bufPrint(&b, "structure_module.score_model.token_transformer.layers.{d}", .{i}),
                16,
                prefer_bf16,
            );
        }
        var tok_gate_ws: [48]gpu.WeightBuf = undefined;
        var all_gates_bf16 = true;
        for (0..24) |i| {
            tok_gate_ws[2 * i] = sm_token_layers[i].out_proj.w;
            tok_gate_ws[2 * i + 1] = sm_token_layers[i].transition.out_proj.w;
            if (tok_gate_ws[2 * i].kind != .bf16 or tok_gate_ws[2 * i + 1].kind != .bf16 or
                sm_token_layers[i].out_proj.b == null or sm_token_layers[i].transition.out_proj.b == null)
            {
                all_gates_bf16 = false;
            }
        }
        const tok_all_gates_w: ?gpu.WeightBuf = if (all_gates_bf16)
            try eng.concatBf16Weights(&tok_gate_ws)
        else
            null;
        errdefer if (tok_all_gates_w) |w| w.deinit();
        const tok_all_gates_b: ?metal.Buffer = if (tok_all_gates_w != null) blk: {
            const dim: usize = 2 * token_s;
            const buf = try eng.allocF32(48 * dim);
            const dst = buf.slice(f32);
            for (0..24) |i| {
                const b0 = sm_token_layers[i].out_proj.b.?.slice(f32);
                const b1 = sm_token_layers[i].transition.out_proj.b.?.slice(f32);
                @memcpy(dst[(2 * i) * dim .. (2 * i + 1) * dim], b0[0..dim]);
                @memcpy(dst[(2 * i + 1) * dim .. (2 * i + 2) * dim], b1[0..dim]);
            }
            buf.freezeWeight();
            break :blk buf;
        } else null;
        errdefer if (tok_all_gates_b) |gb| gb.deinit();
        const sm_a_norm = try pf.LayerNorm.load(eng, store, "structure_module.score_model.a_norm", true, true);
        const sm_a_to_q = try eng.loadLinear(store, "structure_module.score_model.atom_attention_decoder.a_to_q_trans", false, prefer_bf16);
        const sm_atom_dec_layers = try allocator.alloc(DiffusionTransformerLayer, 3);
        for (0..3) |i| {
            sm_atom_dec_layers[i] = try DiffusionTransformerLayer.load(
                eng,
                store,
                try std.fmt.bufPrint(&b, "structure_module.score_model.atom_attention_decoder.atom_decoder.diffusion_transformer.layers.{d}", .{i}),
                4,
                prefer_bf16,
            );
        }
        const sm_pos_norm = try pf.LayerNorm.load(eng, store, "structure_module.score_model.atom_attention_decoder.atom_feat_to_atom_pos_update.0", true, true);
        const sm_pos_lin = try eng.loadLinear(store, "structure_module.score_model.atom_attention_decoder.atom_feat_to_atom_pos_update.1", false, false);

        // ConfidenceModule
        const conf_s_inputs_norm = try pf.LayerNorm.load(eng, store, "confidence_module.s_inputs_norm", true, true);
        const conf_s_norm = try pf.LayerNorm.load(eng, store, "confidence_module.s_norm", true, true);
        const conf_s_input_to_s = try eng.loadLinear(store, "confidence_module.s_input_to_s", false, prefer_bf16);
        const conf_z_norm = try pf.LayerNorm.load(eng, store, "confidence_module.z_norm", true, true);
        const conf_rel_pos_lin = try eng.loadLinear(store, "confidence_module.rel_pos.linear_layer", false, prefer_bf16);
        const conf_token_bonds_lin = try eng.loadLinear(store, "confidence_module.token_bonds", false, false);
        const conf_token_bonds_type = try eng.loadF32(store, "confidence_module.token_bonds_type.weight");
        const conf_contact_unspecified = try eng.loadF32(store, "confidence_module.contact_conditioning.encoding_unspecified");
        const conf_contact_cond = try ContactCondWeights.load(allocator, store, "confidence_module.contact_conditioning");
        const conf_s_to_z = try eng.loadLinear(store, "confidence_module.s_to_z", false, prefer_bf16);
        const conf_s_to_z_t = try eng.loadLinear(store, "confidence_module.s_to_z_transpose", false, prefer_bf16);
        const conf_s_to_z_p1 = try eng.loadLinear(store, "confidence_module.s_to_z_prod_in1", false, prefer_bf16);
        const conf_s_to_z_p2 = try eng.loadLinear(store, "confidence_module.s_to_z_prod_in2", false, prefer_bf16);
        const conf_s_to_z_pout = try eng.loadLinear(store, "confidence_module.s_to_z_prod_out", false, prefer_bf16);
        const conf_boundaries = try allocator.alloc(f32, 63);
        try store.copyAsF32("confidence_module.boundaries", conf_boundaries);
        const conf_dist_embed = try eng.loadF32(store, "confidence_module.dist_bin_pairwise_embed.weight");
        const conf_pf_layers = try allocator.alloc(pf.PairformerLayer, 8);
        for (0..8) |i| {
            conf_pf_layers[i] = try pf.PairformerLayer.load(eng, store, try std.fmt.bufPrint(&b, "confidence_module.pairformer_stack.layers.{d}", .{i}), 16, prefer_bf16);
        }
        const conf_plddt = try eng.loadLinear(store, "confidence_module.confidence_heads.to_plddt_logits", false, false);
        const conf_pae_intra = try eng.loadLinear(store, "confidence_module.confidence_heads.to_pae_intra_logits", false, false);
        const conf_pae_inter = try eng.loadLinear(store, "confidence_module.confidence_heads.to_pae_inter_logits", false, false);
        const conf_pde_intra = try eng.loadLinear(store, "confidence_module.confidence_heads.to_pde_intra_logits", false, false);
        const conf_pde_inter = try eng.loadLinear(store, "confidence_module.confidence_heads.to_pde_inter_logits", false, false);

        eng.endWeightCache();
        return .{
            .allocator = allocator,
            .in_atom_encoder = in_atom_encoder,
            .in_atom_enc_proj_z = in_atom_enc_proj_z,
            .in_atom_layers = in_atom_layers,
            .in_atom_to_token = in_atom_to_token,
            .res_type_encoding = res_type_encoding,
            .msa_profile_encoding = msa_profile_encoding,
            .in_const_s_table = in_const_s_table,
            .cyclic_cond_lin = cyclic_cond_lin,
            .template_module = template_module,
            .s_init_lin = s_init_lin,
            .z_init_1 = z_init_1,
            .z_init_2 = z_init_2,
            .rel_pos_lin = rel_pos_lin,
            .token_bonds_lin = token_bonds_lin,
            .token_bonds_type = token_bonds_type,
            .contact_unspecified = contact_unspecified,
            .contact_cond = contact_cond,
            .s_norm = s_norm,
            .z_norm = z_norm,
            .s_recycle = s_recycle,
            .z_recycle = z_recycle,
            .msa_proj = msa_proj,
            .msa_s_proj = msa_s_proj,
            .msa_layers = msa_layers,
            .pairformer_layers = pairformer_layers,
            .distogram_lin = distogram_lin,
            .pw_init_norm = pw_init_norm,
            .pw_init_lin = pw_init_lin,
            .pw_transitions = pw_transitions,
            .dc_atom_encoder = dc_atom_encoder,
            .dc_atom_enc_proj_z = dc_atom_enc_proj_z,
            .dc_atom_dec_proj_z = dc_atom_dec_proj_z,
            .dc_token_proj_z = dc_token_proj_z,
            .sc_norm_single = sc_norm_single,
            .sc_single_embed = sc_single_embed,
            .sc_fourier_w = sc_fourier_w,
            .sc_fourier_b = sc_fourier_b,
            .sc_norm_fourier = sc_norm_fourier,
            .sc_fourier_to_single = sc_fourier_to_single,
            .sc_transitions = sc_transitions,
            .sm_r_to_q = sm_r_to_q,
            .sm_atom_enc_layers = sm_atom_enc_layers,
            .sm_atom_to_token = sm_atom_to_token,
            .sm_s_to_a_norm = sm_s_to_a_norm,
            .sm_s_to_a_lin = sm_s_to_a_lin,
            .sm_token_layers = sm_token_layers,
            .tok_all_gates_w = tok_all_gates_w,
            .tok_all_gates_b = tok_all_gates_b,
            .sm_a_norm = sm_a_norm,
            .sm_a_to_q = sm_a_to_q,
            .sm_atom_dec_layers = sm_atom_dec_layers,
            .sm_pos_norm = sm_pos_norm,
            .sm_pos_lin = sm_pos_lin,
            .conf_s_inputs_norm = conf_s_inputs_norm,
            .conf_s_norm = conf_s_norm,
            .conf_s_input_to_s = conf_s_input_to_s,
            .conf_z_norm = conf_z_norm,
            .conf_rel_pos_lin = conf_rel_pos_lin,
            .conf_token_bonds_lin = conf_token_bonds_lin,
            .conf_token_bonds_type = conf_token_bonds_type,
            .conf_contact_unspecified = conf_contact_unspecified,
            .conf_contact_cond = conf_contact_cond,
            .conf_s_to_z = conf_s_to_z,
            .conf_s_to_z_t = conf_s_to_z_t,
            .conf_s_to_z_p1 = conf_s_to_z_p1,
            .conf_s_to_z_p2 = conf_s_to_z_p2,
            .conf_s_to_z_pout = conf_s_to_z_pout,
            .conf_boundaries = conf_boundaries,
            .conf_dist_embed = conf_dist_embed,
            .conf_pf_layers = conf_pf_layers,
            .conf_plddt = conf_plddt,
            .conf_pae_intra = conf_pae_intra,
            .conf_pae_inter = conf_pae_inter,
            .conf_pde_intra = conf_pde_intra,
            .conf_pde_inter = conf_pde_inter,
        };
    }

    pub fn deinit(self: *Boltz2) void {
        self.in_atom_encoder.deinit();
        self.in_atom_enc_proj_z.deinit();
        for (self.in_atom_layers) |l| l.deinit();
        self.allocator.free(self.in_atom_layers);
        self.in_atom_to_token.deinit();
        self.res_type_encoding.deinit();
        self.msa_profile_encoding.deinit();
        self.in_const_s_table.deinit();
        if (self.cyclic_cond_lin) |cl| cl.deinit();
        if (self.template_module) |tm| tm.deinit();
        self.s_init_lin.deinit();
        self.z_init_1.deinit();
        self.z_init_2.deinit();
        self.rel_pos_lin.deinit();
        self.token_bonds_lin.deinit();
        self.token_bonds_type.deinit();
        self.contact_unspecified.deinit();
        self.contact_cond.deinit();
        self.s_norm.deinit();
        self.z_norm.deinit();
        self.s_recycle.deinit();
        self.z_recycle.deinit();
        self.msa_proj.deinit();
        self.msa_s_proj.deinit();
        for (self.msa_layers) |l| l.deinit();
        self.allocator.free(self.msa_layers);
        for (self.pairformer_layers) |l| l.deinit();
        self.allocator.free(self.pairformer_layers);
        self.distogram_lin.deinit();
        self.pw_init_norm.deinit();
        self.pw_init_lin.deinit();
        for (self.pw_transitions) |t| t.deinit();
        self.dc_atom_encoder.deinit();
        for (self.dc_atom_enc_proj_z) |p| p.deinit();
        for (self.dc_atom_dec_proj_z) |p| p.deinit();
        for (self.dc_token_proj_z) |p| p.deinit();
        self.allocator.free(self.dc_token_proj_z);
        self.sc_norm_single.deinit();
        self.sc_single_embed.deinit();
        self.allocator.free(self.sc_fourier_w);
        self.allocator.free(self.sc_fourier_b);
        self.sc_norm_fourier.deinit();
        self.sc_fourier_to_single.deinit();
        for (self.sc_transitions) |t| t.deinit();
        self.sm_r_to_q.deinit();
        for (self.sm_atom_enc_layers) |l| l.deinit();
        self.allocator.free(self.sm_atom_enc_layers);
        self.sm_atom_to_token.deinit();
        self.sm_s_to_a_norm.deinit();
        self.sm_s_to_a_lin.deinit();
        for (self.sm_token_layers) |l| l.deinit();
        self.allocator.free(self.sm_token_layers);
        if (self.tok_all_gates_w) |w| w.deinit();
        if (self.tok_all_gates_b) |gb| gb.deinit();
        self.sm_a_norm.deinit();
        self.sm_a_to_q.deinit();
        for (self.sm_atom_dec_layers) |l| l.deinit();
        self.allocator.free(self.sm_atom_dec_layers);
        self.sm_pos_norm.deinit();
        self.sm_pos_lin.deinit();
        self.conf_s_inputs_norm.deinit();
        self.conf_s_norm.deinit();
        self.conf_s_input_to_s.deinit();
        self.conf_z_norm.deinit();
        self.conf_rel_pos_lin.deinit();
        self.conf_token_bonds_lin.deinit();
        self.conf_token_bonds_type.deinit();
        self.conf_contact_unspecified.deinit();
        self.conf_contact_cond.deinit();
        self.conf_s_to_z.deinit();
        self.conf_s_to_z_t.deinit();
        self.conf_s_to_z_p1.deinit();
        self.conf_s_to_z_p2.deinit();
        self.conf_s_to_z_pout.deinit();
        self.allocator.free(self.conf_boundaries);
        self.conf_dist_embed.deinit();
        for (self.conf_pf_layers) |l| l.deinit();
        self.allocator.free(self.conf_pf_layers);
        self.conf_plddt.deinit();
        self.conf_pae_intra.deinit();
        self.conf_pae_inter.deinit();
        self.conf_pde_intra.deinit();
        self.conf_pde_inter.deinit();
    }

    pub const TrunkOutput = struct {
        s_inputs: metal.Buffer, // [T, 384]
        s_init: metal.Buffer, // [T, 384]
        z_init: metal.Buffer, // [T*T, 128]
        rel_pos_enc: metal.Buffer, // [T*T, 128]
        s_trunk: metal.Buffer, // [T, 384]
        z_trunk: metal.Buffer, // [T*T, 128]
        pdistogram: metal.Buffer, // [T*T, 64]

        pub fn deinit(self: *TrunkOutput) void {
            self.s_inputs.deinit();
            self.s_init.deinit();
            self.z_init.deinit();
            self.rel_pos_enc.deinit();
            self.s_trunk.deinit();
            self.z_trunk.deinit();
            self.pdistogram.deinit();
        }
    };

    pub const DiffCond = struct {
        q: metal.Buffer, // [N_pad, 128]
        c: metal.Buffer, // [N_pad, 128]
        atom_enc_bias: metal.Buffer, // [N_pad*128, 12]
        atom_dec_bias: metal.Buffer, // [N_pad*128, 12]
        token_trans_bias: metal.Buffer, // [T*T, 384] (24 * 16)
        token_trans_bias_v3: ?metal.Buffer = null, // [24, 16, T, alignUp(T, 64)] bf16
        token_trans_bias_stride: u32 = 0,
        atom_enc_cond: ?[3]AtomLayerCond = null,
        atom_dec_cond: ?[3]AtomLayerCond = null,

        pub fn deinit(self: *DiffCond) void {
            self.q.deinit();
            self.c.deinit();
            self.atom_enc_bias.deinit();
            self.atom_dec_bias.deinit();
            self.token_trans_bias.deinit();
            if (self.token_trans_bias_v3) |b| b.deinit();
            if (self.atom_enc_cond) |arr| {
                for (arr) |ac| ac.deinit();
            }
            if (self.atom_dec_cond) |arr| {
                for (arr) |ac| ac.deinit();
            }
        }
    };

    /// Compute InputEmbedder output `s_inputs` [T, 384].
    /// When `use_affinity_profile` is true, uses single-sequence (`S=1`) profile/deletion_mean
    /// matching official `self.input_embedder(feats, affinity=True)`.
    pub fn computeInputEmbed(
        self: *const Boltz2,
        eng: *gpu.Engine,
        inp: *const Boltz2Input,
        use_affinity_profile: bool,
    ) !metal.Buffer {
        const T = inp.n_tokens;
        const N_pad = inp.n_atoms_pad;
        const NP128 = N_pad * window_k;

        const s_inputs = try eng.allocF32(@as(usize, T) * token_s);
        errdefer s_inputs.deinit();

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
        const bias_in = try eng.allocF32(@as(usize, NP128) * 12);
        defer bias_in.deinit();
        const q2a = try eng.allocF32(@as(usize, N_pad) * token_s);
        defer q2a.deinit();
        var at_sc = try DiffLayerScratch.init(eng, N_pad, atom_s);
        defer at_sc.deinit();

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        self.in_atom_encoder.forward(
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
        self.in_atom_enc_proj_z.norm.forward(eng, &enc, p_at, p_tmp1, NP128, atom_z);
        eng.linear(&enc, p_tmp1, self.in_atom_enc_proj_z.lin, bias_in, NP128);
        for (self.in_atom_layers, 0..) |layer, li| {
            layer.forwardWindowedAtom(eng, &enc, q_at, c_at, bias_in, inp.atom_mask_buf, N_pad, 12, @intCast(li * 4), &at_sc);
        }
        eng.linear(&enc, q_at, self.in_atom_to_token, q2a, N_pad);
        eng.reluInplace(&enc, q2a, N_pad * token_s);
        eng.poolTokens(&enc, q2a, inp.pool_idx_buf, inp.pool_w_buf, s_inputs, T, inp.max_atoms_per_token, token_s);

        eng.gemmNT(&enc, inp.res_type_oh_buf, self.res_type_encoding.w, null, s_inputs, T, token_s, num_tokens, true);
        const prof_buf = if (use_affinity_profile) inp.msa_profile_aff_buf else inp.msa_profile_buf;
        eng.gemmNT(&enc, prof_buf, self.msa_profile_encoding.w, null, s_inputs, T, token_s, num_tokens + 1, true);
        eng.gatherAddMasked(&enc, s_inputs, self.in_const_s_table, inp.mol_type_buf, inp.token_ones_buf, T, token_s);
        var cyc_buf_opt: ?metal.Buffer = null;
        defer if (cyc_buf_opt) |cbuf| cbuf.deinit();
        if (self.cyclic_cond_lin) |cl| {
            if (inp.cyclic_period) |cp| {
                const cbuf = try eng.allocF32(T);
                const cs = cbuf.slice(f32);
                for (0..T) |ti| cs[ti] = std.math.clamp(cp[ti], 0.0, 1.0);
                cyc_buf_opt = cbuf;
                eng.gemmNT(&enc, cbuf, cl.w, null, s_inputs, T, token_s, 1, true);
            }
        }

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);
        return s_inputs;
    }

    /// Run InputEmbedder + Recycling Trunk (TemplateV2Module + MSAModule + 64-block Pairformer) + Distogram.
    pub fn runTrunk(self: *const Boltz2, eng: *gpu.Engine, inp: *const Boltz2Input, recycles: u32) !TrunkOutput {
        return self.runTrunkWithTemplates(eng, inp, recycles, &.{});
    }

    pub fn runTrunkWithTemplates(
        self: *const Boltz2,
        eng: *gpu.Engine,
        inp: *const Boltz2Input,
        recycles: u32,
        templates: []const Boltz2Template,
    ) !TrunkOutput {
        const T = inp.n_tokens;
        const TT = T * T;
        const N_pad = inp.n_atoms_pad;
        const NP128 = N_pad * window_k;
        const S = inp.n_msa;

        const s_inputs = try eng.allocF32(@as(usize, T) * token_s);
        errdefer s_inputs.deinit();
        const s_init = try eng.allocF32(@as(usize, T) * token_s);
        errdefer s_init.deinit();
        const z_init = try eng.allocF32(@as(usize, TT) * token_z);
        errdefer z_init.deinit();
        const rel_pos_enc = try eng.allocF32(@as(usize, TT) * token_z);
        errdefer rel_pos_enc.deinit();
        const s_trunk = try eng.allocF32(@as(usize, T) * token_s);
        errdefer s_trunk.deinit();
        const z_trunk = try eng.allocF32(@as(usize, TT) * token_z);
        errdefer z_trunk.deinit();
        const pdistogram = try eng.allocF32(@as(usize, TT) * 64);
        errdefer pdistogram.deinit();

        // 1. InputEmbedder + z_init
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
            const bias_in = try eng.allocF32(@as(usize, NP128) * 12);
            defer bias_in.deinit();
            const q2a = try eng.allocF32(@as(usize, N_pad) * token_s);
            defer q2a.deinit();
            const z1 = try eng.allocF32(@as(usize, T) * token_z);
            defer z1.deinit();
            const z2 = try eng.allocF32(@as(usize, T) * token_z);
            defer z2.deinit();
            var at_sc = try DiffLayerScratch.init(eng, N_pad, atom_s);
            defer at_sc.deinit();

            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);

            self.in_atom_encoder.forward(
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
            self.in_atom_enc_proj_z.norm.forward(eng, &enc, p_at, p_tmp1, NP128, atom_z);
            eng.linear(&enc, p_tmp1, self.in_atom_enc_proj_z.lin, bias_in, NP128);
            for (self.in_atom_layers, 0..) |layer, li| {
                layer.forwardWindowedAtom(eng, &enc, q_at, c_at, bias_in, inp.atom_mask_buf, N_pad, 12, @intCast(li * 4), &at_sc);
            }
            eng.linear(&enc, q_at, self.in_atom_to_token, q2a, N_pad);
            eng.reluInplace(&enc, q2a, N_pad * token_s);
            eng.poolTokens(&enc, q2a, inp.pool_idx_buf, inp.pool_w_buf, s_inputs, T, inp.max_atoms_per_token, token_s);

            eng.gemmNT(&enc, inp.res_type_oh_buf, self.res_type_encoding.w, null, s_inputs, T, token_s, num_tokens, true);
            eng.gemmNT(&enc, inp.msa_profile_buf, self.msa_profile_encoding.w, null, s_inputs, T, token_s, num_tokens + 1, true);
            eng.gatherAddMasked(&enc, s_inputs, self.in_const_s_table, inp.mol_type_buf, inp.token_ones_buf, T, token_s);
            var cyc_buf_opt: ?metal.Buffer = null;
            defer if (cyc_buf_opt) |cbuf| cbuf.deinit();
            if (self.cyclic_cond_lin) |cl| {
                if (inp.cyclic_period) |cp| {
                    const cbuf = try eng.allocF32(T);
                    const cs = cbuf.slice(f32);
                    for (0..T) |ti| cs[ti] = std.math.clamp(cp[ti], 0.0, 1.0);
                    cyc_buf_opt = cbuf;
                    eng.gemmNT(&enc, cbuf, cl.w, null, s_inputs, T, token_s, 1, true);
                }
            }

            eng.linear(&enc, s_inputs, self.s_init_lin, s_init, T);
            eng.linear(&enc, inp.rel_pos_feats_buf, self.rel_pos_lin, rel_pos_enc, TT);
            eng.copyCols(&enc, rel_pos_enc, z_init, TT, token_z, token_z, 0, token_z, 0);
            eng.linear(&enc, s_inputs, self.z_init_1, z1, T);
            eng.linear(&enc, s_inputs, self.z_init_2, z2, T);
            eng.pairOuterAddPair(&enc, z_init, z1, z2, T, token_z);
            eng.gemmNT(&enc, inp.token_bonds_buf, self.token_bonds_lin.w, null, z_init, TT, token_z, 1, true);
            eng.pairAddEmbed(&enc, z_init, self.token_bonds_type, inp.type_bonds_buf, T, token_z);
            var cc_buf_opt: ?metal.Buffer = null;
            defer if (cc_buf_opt) |b| b.deinit();
            if (inp.contact_cat) |cat| {
                cc_buf_opt = try self.contact_cond.buildPairTensor(eng, T, cat, inp.contact_thresh.?);
                eng.addScaled(&enc, z_init, cc_buf_opt.?, TT * token_z, 1.0);
            } else {
                eng.pairAddConst(&enc, z_init, self.contact_unspecified, T, token_z);
            }

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // 2. Recycling passes
        @memset(s_trunk.slice(f32), 0.0);
        @memset(z_trunk.slice(f32), 0.0);

        var pf_sc = try pf.Scratch.init(eng, T, token_s, token_z, 16, 4, 32);
        defer pf_sc.deinit();

        // MSA scratch buffers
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
        const z_msa = try eng.allocF32(@as(usize, TT) * token_z);
        defer z_msa.deinit();
        const opm_proj_tmp = try eng.allocF32(@as(usize, TT) * token_z);
        defer opm_proj_tmp.deinit();

        var pf_graph: metal.CudaGraphSlot = .{};
        defer pf_graph.deinit();
        const use_cuda_bf16_z = eng.isCudaAmperePlusBf16() and token_z == 128 and
            std.c.getenv("ZFOLD_NO_HALFZ") == null;
        const z_cuda_bf16_opt: ?metal.Buffer = if (use_cuda_bf16_z)
            try eng.dev.bufferUninit(@as(usize, TT) * token_z * 2, &eng.diag)
        else
            null;
        defer if (z_cuda_bf16_opt) |zb| zb.deinit();

        for (0..(recycles + 1)) |_| {
            const pool = metal.AutoreleasePool.push();
            defer pool.pop();

            // Recycle + MSA pass
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);

                self.s_norm.forward(eng, &enc, s_trunk, pf_sc.s_norm, T, token_s);
                eng.copyCols(&enc, s_init, s_trunk, T, token_s, token_s, 0, token_s, 0);
                eng.gemmNT(&enc, pf_sc.s_norm, self.s_recycle.w, null, s_trunk, T, token_s, token_s, true);

                self.z_norm.forward(eng, &enc, z_trunk, pf_sc.z_norm, TT, token_z);
                eng.copyCols(&enc, z_init, z_trunk, TT, token_z, token_z, 0, token_z, 0);
                eng.gemmNT(&enc, pf_sc.z_norm, self.z_recycle.w, null, z_trunk, TT, token_z, token_z, true);

                // MSAModule operates on a copy z_msa, then boltz2.py does `z = z + z_msa`!
                eng.copyCols(&enc, z_trunk, z_msa, TT, token_z, token_z, 0, token_z, 0);
                eng.linear(&enc, inp.msa_feats_buf, self.msa_proj, m_buf, ST);
                eng.linear(&enc, s_inputs, self.msa_s_proj, m_s_proj, T);
                eng.addBroadcastRows(&enc, m_buf, m_s_proj, ST, msa_s, T);

                for (self.msa_layers) |ml| {
                    // PairWeightedAveraging
                    ml.pwa.norm_m.forward(eng, &enc, m_buf, m_norm, ST, msa_s);
                    ml.pwa.norm_z.forward(eng, &enc, z_msa, pf_sc.z_norm, TT, token_z);
                    eng.linear(&enc, m_norm, ml.pwa.proj_m, pwa_v, ST);
                    eng.linear(&enc, m_norm, ml.pwa.proj_g, pwa_g, ST);
                    eng.linear(&enc, pf_sc.z_norm, ml.pwa.proj_z, pwa_w, TT);
                    eng.pairSoftmaxJ(&enc, pwa_w, T, 8);
                    eng.msaPairAvg(&enc, pwa_v, pwa_g, pwa_w, pwa_o, S, T, 8, 32);
                    eng.gemmNT(&enc, pwa_o, ml.pwa.proj_o.w, null, m_buf, ST, msa_s, 256, true);

                    // MSA Transition
                    ml.msa_transition.forwardAdd(eng, &enc, m_buf, ST, m_norm, m_tr_h1, m_tr_h2);

                    // OuterProductMean (has bias!)
                    ml.opm.norm.forward(eng, &enc, m_buf, m_norm, ST, msa_s);
                    eng.linear(&enc, m_norm, ml.opm.proj_a, opm_a, ST);
                    eng.linear(&enc, m_norm, ml.opm.proj_b, opm_b, ST);
                    eng.outerProductMean(&enc, opm_a, opm_b, inp.msa_mask_buf, opm_out, S, T, 32);
                    eng.linear(&enc, opm_out, ml.opm.proj_o, opm_proj_tmp, TT);
                    eng.addScaled(&enc, z_msa, opm_proj_tmp, TT * token_z, 1.0);

                    // PairformerNoSeqLayer
                    ml.pair.forward(eng, &enc, z_msa, T, &pf_sc);
                }
                eng.addScaled(&enc, z_trunk, z_msa, TT * token_z, 1.0);

                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }

            // Optional TemplateV2Module update before pairformer (runs on recycled z_trunk)
            if (self.template_module) |tm| {
                if (templates.len > 0) {
                    try tm.forwardAdd(eng, z_trunk, templates, T, pf_sc.z_norm);
                }
            }

            // 64 Pairformer blocks (batch CBs larger on T <= 512 to cut CPU-GPU flush overhead)
            const use_half_z = eng.isMetalMppBf16() and token_z == 128 and T >= 48 and
                eng.canTriMulFusedV4Bf16(T, token_z) and
                eng.p_mpp_gemm_tri_dual_add_bf16_halfz_64x128.obj != null and
                eng.p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt.obj != null and
                eng.p_layer_norm_f16_to_bf16.obj != null and
                eng.p_metal_f32_to_f16.obj != null and
                eng.p_metal_f16_to_f32.obj != null;
            const z_half_opt: ?metal.Buffer = if (use_half_z)
                try eng.dev.bufferUninit(@as(usize, TT) * token_z * 2, &eng.diag)
            else
                null;
            defer if (z_half_opt) |zh| zh.deinit();

            if (eng.dev.isCuda() and !use_half_z) {
                if (pf_graph.graph) |g| {
                    try g.launch(&eng.diag);
                    s_trunk.markDeviceDirty();
                    z_trunk.markDeviceDirty();
                    try eng.dev.syncCuda(&eng.diag);
                } else {
                    const do_capture = eng.dev.hasCudaGraphs() and !pf_graph.failed and pf_graph.steps == 1;
                    const capturing = if (do_capture) eng.dev.beginCudaGraphCapture(&eng.diag) else false;
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    if (use_cuda_bf16_z) {
                        eng.f32ToF16Cuda(&enc, z_trunk, z_cuda_bf16_opt.?, TT * token_z);
                    }
                    var z_norm_ready = false;
                    for (0..self.pairformer_layers.len) |li| {
                        const next_ln: ?pf.LayerNorm = if (li + 1 < self.pairformer_layers.len)
                            self.pairformer_layers[li + 1].pair.tri_mul_out.norm_in
                        else
                            null;
                        z_norm_ready = if (use_cuda_bf16_z)
                            self.pairformer_layers[li].forwardChainedHalfZ(eng, &enc, s_trunk, z_cuda_bf16_opt.?, T, &pf_sc, z_norm_ready, next_ln)
                        else
                            self.pairformer_layers[li].forwardChained(eng, &enc, s_trunk, z_trunk, T, &pf_sc, z_norm_ready, next_ln);
                    }
                    if (use_cuda_bf16_z) {
                        eng.f16ToF32Cuda(&enc, z_cuda_bf16_opt.?, z_trunk, TT * token_z);
                    }
                    enc.end();
                    cb.commit();
                    if (capturing) {
                        if (eng.dev.endCudaGraphCapture(&eng.diag)) |g| {
                            pf_graph.graph = g;
                            try g.launch(&eng.diag);
                            s_trunk.markDeviceDirty();
                            z_trunk.markDeviceDirty();
                            try eng.dev.syncCuda(&eng.diag);
                        } else |_| {
                            pf_graph.failed = true;
                            const cb2 = try eng.dev.commandBuffer(&eng.diag);
                            const enc2 = try cb2.encoder(&eng.diag);
                            if (use_cuda_bf16_z) {
                                eng.f32ToF16Cuda(&enc2, z_trunk, z_cuda_bf16_opt.?, TT * token_z);
                            }
                            var znr = false;
                            for (0..self.pairformer_layers.len) |li| {
                                const next_ln: ?pf.LayerNorm = if (li + 1 < self.pairformer_layers.len)
                                    self.pairformer_layers[li + 1].pair.tri_mul_out.norm_in
                                else
                                    null;
                                znr = if (use_cuda_bf16_z)
                                    self.pairformer_layers[li].forwardChainedHalfZ(eng, &enc2, s_trunk, z_cuda_bf16_opt.?, T, &pf_sc, znr, next_ln)
                                else
                                    self.pairformer_layers[li].forwardChained(eng, &enc2, s_trunk, z_trunk, T, &pf_sc, znr, next_ln);
                            }
                            if (use_cuda_bf16_z) {
                                eng.f16ToF32Cuda(&enc2, z_cuda_bf16_opt.?, z_trunk, TT * token_z);
                            }
                            enc2.end();
                            cb2.commit();
                            try cb2.wait(&eng.diag);
                        }
                    } else {
                        try cb.wait(&eng.diag);
                    }
                    pf_graph.steps +|= 1;
                }
            } else {
                const cb_step: usize = if (T <= 512) 32 else 16;
                var bi: usize = 0;
                var z_norm_ready = false;
                while (bi < self.pairformer_layers.len) : (bi += cb_step) {
                    const bend = @min(bi + cb_step, self.pairformer_layers.len);
                    const cb = try eng.dev.commandBuffer(&eng.diag);
                    const enc = try cb.encoder(&eng.diag);
                    if (use_half_z and bi == 0) {
                        eng.f32ToF16(&enc, z_trunk, z_half_opt.?, TT * token_z);
                    }
                    for (bi..bend) |li| {
                        const next_ln: ?pf.LayerNorm = if (li + 1 < self.pairformer_layers.len)
                            self.pairformer_layers[li + 1].pair.tri_mul_out.norm_in
                        else
                            null;
                        z_norm_ready = if (use_half_z)
                            self.pairformer_layers[li].forwardChainedHalfZ(eng, &enc, s_trunk, z_half_opt.?, T, &pf_sc, z_norm_ready, next_ln)
                        else
                            self.pairformer_layers[li].forwardChained(eng, &enc, s_trunk, z_trunk, T, &pf_sc, z_norm_ready, next_ln);
                    }
                    if (use_half_z and bend == self.pairformer_layers.len) {
                        eng.f16ToF32(&enc, z_half_opt.?, z_trunk, TT * token_z);
                    }
                    enc.end();
                    cb.commit();
                    try cb.wait(&eng.diag);
                }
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
            .rel_pos_enc = rel_pos_enc,
            .s_trunk = s_trunk,
            .z_trunk = z_trunk,
            .pdistogram = pdistogram,
        };
    }

    /// Precompute DiffusionConditioning tensors once per target (reused across all 200 steps & samples).
    pub fn runDiffusionConditioning(
        self: *const Boltz2,
        eng: *gpu.Engine,
        inp: *const Boltz2Input,
        trunk: *const TrunkOutput,
    ) !DiffCond {
        const T = inp.n_tokens;
        const TT = T * T;
        const N_pad = inp.n_atoms_pad;
        const NP128 = N_pad * window_k;

        const q = try eng.allocF32(@as(usize, N_pad) * atom_s);
        errdefer q.deinit();
        const c = try eng.allocF32(@as(usize, N_pad) * atom_s);
        errdefer c.deinit();
        const atom_enc_bias = try eng.allocF32(@as(usize, NP128) * 12);
        errdefer atom_enc_bias.deinit();
        const atom_dec_bias = try eng.allocF32(@as(usize, NP128) * 12);
        errdefer atom_dec_bias.deinit();
        const token_trans_bias = try eng.allocF32(@as(usize, TT) * (24 * 16));
        errdefer token_trans_bias.deinit();
        const bias_stride: u32 = std.mem.alignForward(u32, T, 64);
        const want_v3_bias = eng.isMetalMppBf16() and eng.p_metal_pair_bias_bf16.obj != null and
            eng.p_mpp_sdpa_pbg_v3_bf16_d48.obj != null and
            self.tok_all_gates_w != null and self.tok_all_gates_b != null and
            token_z == 128 and self.dc_token_proj_z[0].lin.w.kind == .bf16;
        const token_trans_bias_v3: ?metal.Buffer = if (want_v3_bias)
            try eng.dev.bufferUninit(@as(usize, 24) * 16 * T * bias_stride * 2, &eng.diag)
        else
            null;
        errdefer if (token_trans_bias_v3) |b| b.deinit();
        const want_atom_cond = (eng.isMetalMppBf16() and eng.p_metal_adaln_presig_bf16.obj != null) or eng.dev.isCuda();
        var atom_enc_cond: ?[3]AtomLayerCond = null;
        var atom_dec_cond: ?[3]AtomLayerCond = null;
        if (want_atom_cond) {
            var aec: [3]AtomLayerCond = undefined;
            var adc: [3]AtomLayerCond = undefined;
            for (0..3) |li| {
                aec[li] = .{
                    .attn_scale_sig = try eng.allocF32(@as(usize, N_pad) * atom_s),
                    .attn_bias = try eng.allocF32(@as(usize, N_pad) * atom_s),
                    .attn_gate_sig = try eng.allocF32(@as(usize, N_pad) * atom_s),
                    .tr_scale_sig = try eng.allocF32(@as(usize, N_pad) * atom_s),
                    .tr_bias = try eng.allocF32(@as(usize, N_pad) * atom_s),
                    .tr_gate_sig = try eng.allocF32(@as(usize, N_pad) * atom_s),
                };
                adc[li] = .{
                    .attn_scale_sig = try eng.allocF32(@as(usize, N_pad) * atom_s),
                    .attn_bias = try eng.allocF32(@as(usize, N_pad) * atom_s),
                    .attn_gate_sig = try eng.allocF32(@as(usize, N_pad) * atom_s),
                    .tr_scale_sig = try eng.allocF32(@as(usize, N_pad) * atom_s),
                    .tr_bias = try eng.allocF32(@as(usize, N_pad) * atom_s),
                    .tr_gate_sig = try eng.allocF32(@as(usize, N_pad) * atom_s),
                };
            }
            atom_enc_cond = aec;
            atom_dec_cond = adc;
        }
        errdefer if (atom_enc_cond) |arr| for (arr) |ac| ac.deinit();
        errdefer if (atom_dec_cond) |arr| for (arr) |ac| ac.deinit();

        // Scratch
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
        const bias_slice_at = try eng.allocF32(@as(usize, NP128) * 4);
        defer bias_slice_at.deinit();
        const bias_slice_tok = try eng.allocF32(@as(usize, TT) * 16);
        defer bias_slice_tok.deinit();

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        // PairwiseConditioning: cat([z_trunk, rel_pos_enc]) -> LN -> Linear -> 2 Transitions
        eng.copyCols(&enc, trunk.z_trunk, z_cat, TT, token_z, token_z, 0, 2 * token_z, 0);
        eng.copyCols(&enc, trunk.rel_pos_enc, z_cat, TT, token_z, token_z, 0, 2 * token_z, token_z);
        self.pw_init_norm.forward(eng, &enc, z_cat, z_cat_n, TT, 2 * token_z);
        eng.linear(&enc, z_cat_n, self.pw_init_lin, z_cond, TT);
        for (self.pw_transitions) |tr| {
            tr.forwardAdd(eng, &enc, z_cond, TT, z_norm, z_h1, z_h2);
        }

        // AtomEncoder(structure_prediction=True)
        self.dc_atom_encoder.forward(
            eng,
            &enc,
            inp,
            trunk.s_trunk,
            z_cond,
            q,
            c,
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

        // Precompute atom_enc_bias [NP128, 12], atom_dec_bias [NP128, 12], token_trans_bias [TT, 384]
        for (self.dc_atom_enc_proj_z, 0..) |pz, li| {
            pz.norm.forward(eng, &enc, p_at, p_tmp1, NP128, atom_z);
            eng.linear(&enc, p_tmp1, pz.lin, bias_slice_at, NP128);
            eng.copyCols(&enc, bias_slice_at, atom_enc_bias, NP128, 4, 4, 0, 12, @intCast(li * 4));
        }
        for (self.dc_atom_dec_proj_z, 0..) |pz, li| {
            pz.norm.forward(eng, &enc, p_at, p_tmp1, NP128, atom_z);
            eng.linear(&enc, p_tmp1, pz.lin, bias_slice_at, NP128);
            eng.copyCols(&enc, bias_slice_at, atom_dec_bias, NP128, 4, 4, 0, 12, @intCast(li * 4));
        }
        for (self.dc_token_proj_z, 0..) |pz, li| {
            if (token_trans_bias_v3) |bv3| {
                eng.layerNormToBf16(&enc, z_cond, pz.norm.w, pz.norm.b, z_norm, TT, token_z, ln_eps);
                const off: usize = li * 16 * @as(usize, T) * bias_stride * 2;
                eng.pairBiasBf16Off(&enc, z_norm, pz.lin.w, bv3, off, T, token_z, 16, bias_stride, false);
            } else {
                pz.norm.forward(eng, &enc, z_cond, z_norm, TT, token_z);
                eng.linear(&enc, z_norm, pz.lin, bias_slice_tok, TT);
                eng.copyCols(&enc, bias_slice_tok, token_trans_bias, TT, 16, 16, 0, 24 * 16, @intCast(li * 16));
            }
        }
        if (atom_enc_cond) |aec| {
            for (self.sm_atom_enc_layers, 0..) |layer, li| {
                const ac = aec[li];
                eng.layerNorm(&enc, c, layer.adaln.s_norm_w, null, c_tmp, N_pad, atom_s, ln_eps);
                eng.linear(&enc, c_tmp, layer.adaln.s_scale, ac.attn_scale_sig, N_pad);
                eng.linear(&enc, c_tmp, layer.adaln.s_bias, ac.attn_bias, N_pad);
                eng.linear(&enc, c, layer.out_proj, ac.attn_gate_sig, N_pad);
                eng.layerNorm(&enc, c, layer.transition.adaln.s_norm_w, null, c_tmp, N_pad, atom_s, ln_eps);
                eng.linear(&enc, c_tmp, layer.transition.adaln.s_scale, ac.tr_scale_sig, N_pad);
                eng.linear(&enc, c_tmp, layer.transition.adaln.s_bias, ac.tr_bias, N_pad);
                eng.linear(&enc, c, layer.transition.out_proj, ac.tr_gate_sig, N_pad);
            }
        }
        if (atom_dec_cond) |adc| {
            for (self.sm_atom_dec_layers, 0..) |layer, li| {
                const ac = adc[li];
                eng.layerNorm(&enc, c, layer.adaln.s_norm_w, null, c_tmp, N_pad, atom_s, ln_eps);
                eng.linear(&enc, c_tmp, layer.adaln.s_scale, ac.attn_scale_sig, N_pad);
                eng.linear(&enc, c_tmp, layer.adaln.s_bias, ac.attn_bias, N_pad);
                eng.linear(&enc, c, layer.out_proj, ac.attn_gate_sig, N_pad);
                eng.layerNorm(&enc, c, layer.transition.adaln.s_norm_w, null, c_tmp, N_pad, atom_s, ln_eps);
                eng.linear(&enc, c_tmp, layer.transition.adaln.s_scale, ac.tr_scale_sig, N_pad);
                eng.linear(&enc, c_tmp, layer.transition.adaln.s_bias, ac.tr_bias, N_pad);
                eng.linear(&enc, c, layer.transition.out_proj, ac.tr_gate_sig, N_pad);
            }
        }

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        // Apply sigmoid to precomputed atom scale and gate buffers once per target.
        const applySig = struct {
            fn f(buf: metal.Buffer) void {
                const s = buf.slice(f32);
                for (s) |*v| v.* = 1.0 / (1.0 + @exp(-v.*));
            }
        }.f;
        if (atom_enc_cond) |aec| {
            for (aec) |ac| {
                applySig(ac.attn_scale_sig);
                applySig(ac.attn_gate_sig);
                applySig(ac.tr_scale_sig);
                applySig(ac.tr_gate_sig);
            }
        }
        if (atom_dec_cond) |adc| {
            for (adc) |ac| {
                applySig(ac.attn_scale_sig);
                applySig(ac.attn_gate_sig);
                applySig(ac.tr_scale_sig);
                applySig(ac.tr_gate_sig);
            }
        }

        return .{
            .q = q,
            .c = c,
            .atom_enc_bias = atom_enc_bias,
            .atom_dec_bias = atom_dec_bias,
            .token_trans_bias = token_trans_bias,
            .token_trans_bias_v3 = token_trans_bias_v3,
            .token_trans_bias_stride = if (token_trans_bias_v3 != null) bias_stride else 0,
            .atom_enc_cond = atom_enc_cond,
            .atom_dec_cond = atom_dec_cond,
        };
    }

    pub const DiffusionScratch = struct {
        s_cat: metal.Buffer, // [T, 768]
        s_base: metal.Buffer, // [T, 768] = single_embed(norm_single(s_cat))
        s_cond: metal.Buffer, // [T, 768]
        s_norm_tmp: metal.Buffer, // [T, 768]
        s_h1: metal.Buffer, // [T, 1536]
        s_h2: metal.Buffer, // [T, 1536]
        fourier_in: metal.Buffer, // [1, 256]
        fourier_norm: metal.Buffer, // [1, 256]
        fourier_s: metal.Buffer, // [1, 768]
        r_in: metal.Buffer, // [N_pad, 3]
        q_cur: metal.Buffer, // [N_pad, 128]
        q_skip: metal.Buffer, // [N_pad, 128]
        q_to_a: metal.Buffer, // [N_pad, 768]
        a_tok: metal.Buffer, // [T, 768]
        a_norm_out: metal.Buffer, // [T, 768]
        a_to_q: metal.Buffer, // [T, 128]
        r_upd: metal.Buffer, // [N_pad, 3]
        at_sc: DiffLayerScratch,
        tok_sc: DiffLayerScratch,
        tok_gates_raw: ?metal.Buffer = null, // [T, 48*768] bf16
        tok_gates_sig: ?metal.Buffer = null, // [48, T, 768] f32
        cuda_graph: metal.CudaGraphSlot = .{},

        pub fn init(eng: *gpu.Engine, T: u32, N_pad: u32) !DiffusionScratch {
            const d2 = 2 * token_s; // 768
            const want_gates_metal = eng.isMetalMppBf16() and eng.p_metal_bias_sigmoid_split.obj != null;
            const want_gates_cuda = eng.dev.isCuda();
            const want_gates = want_gates_metal or want_gates_cuda;
            const raw_elem_bytes: usize = if (want_gates_cuda) 4 else 2;
            return .{
                .s_cat = try eng.allocF32(@as(usize, T) * d2),
                .s_base = try eng.allocF32(@as(usize, T) * d2),
                .s_cond = try eng.allocF32(@as(usize, T) * d2),
                .s_norm_tmp = try eng.allocF32(@as(usize, T) * d2),
                .s_h1 = try eng.allocF32(@as(usize, T) * 2 * d2),
                .s_h2 = try eng.allocF32(@as(usize, T) * 2 * d2),
                .fourier_in = try eng.allocF32(256),
                .fourier_norm = try eng.allocF32(256),
                .fourier_s = try eng.allocF32(d2),
                .r_in = try eng.allocF32(@as(usize, N_pad) * 3),
                .q_cur = try eng.allocF32(@as(usize, N_pad) * atom_s),
                .q_skip = try eng.allocF32(@as(usize, N_pad) * atom_s),
                .q_to_a = try eng.allocF32(@as(usize, N_pad) * d2),
                .a_tok = try eng.allocF32(@as(usize, T) * d2),
                .a_norm_out = try eng.allocF32(@as(usize, T) * d2),
                .a_to_q = try eng.allocF32(@as(usize, T) * atom_s),
                .r_upd = try eng.allocF32(@as(usize, N_pad) * 3),
                .at_sc = try DiffLayerScratch.init(eng, N_pad, atom_s),
                .tok_sc = try DiffLayerScratch.init(eng, T, d2),
                .tok_gates_raw = if (want_gates) try eng.dev.bufferUninit(@as(usize, T) * 48 * d2 * raw_elem_bytes, &eng.diag) else null,
                .tok_gates_sig = if (want_gates) try eng.allocF32(@as(usize, 48) * T * d2) else null,
            };
        }

        pub fn deinit(self: *DiffusionScratch) void {
            self.s_cat.deinit();
            self.s_base.deinit();
            self.s_cond.deinit();
            self.s_norm_tmp.deinit();
            self.s_h1.deinit();
            self.s_h2.deinit();
            self.fourier_in.deinit();
            self.fourier_norm.deinit();
            self.fourier_s.deinit();
            self.r_in.deinit();
            self.q_cur.deinit();
            self.q_skip.deinit();
            self.q_to_a.deinit();
            self.a_tok.deinit();
            self.a_norm_out.deinit();
            self.a_to_q.deinit();
            self.r_upd.deinit();
            self.at_sc.deinit();
            self.tok_sc.deinit();
            if (self.tok_gates_raw) |b| b.deinit();
            if (self.tok_gates_sig) |b| b.deinit();
            self.cuda_graph.deinit();
        }
    };

    /// Precompute `s_base = single_embed(norm_single([s_trunk, s_inputs]))` once before sampling.
    pub fn prepareSingleBase(
        self: *const Boltz2,
        eng: *gpu.Engine,
        trunk: *const TrunkOutput,
        dsc: *const DiffusionScratch,
        T: u32,
    ) !void {
        const d2 = 2 * token_s;
        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);
        eng.copyCols(&enc, trunk.s_trunk, dsc.s_cat, T, token_s, token_s, 0, d2, 0);
        eng.copyCols(&enc, trunk.s_inputs, dsc.s_cat, T, token_s, token_s, 0, d2, token_s);
        self.sc_norm_single.forward(eng, &enc, dsc.s_cat, dsc.s_norm_tmp, T, d2);
        eng.linear(&enc, dsc.s_norm_tmp, self.sc_single_embed, dsc.s_base, T);
        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);
    }

    fn encodeDenoiseStep(
        self: *const Boltz2,
        eng: *gpu.Engine,
        enc: *const metal.Encoder,
        inp: *const Boltz2Input,
        dc: *const DiffCond,
        dsc: *const DiffusionScratch,
    ) void {
        const T = inp.n_tokens;
        const N_pad = inp.n_atoms_pad;
        const d2 = 2 * token_s;

        // 1. SingleConditioning
        self.sc_norm_fourier.forward(eng, enc, dsc.fourier_in, dsc.fourier_norm, 1, 256);
        eng.linear(enc, dsc.fourier_norm, self.sc_fourier_to_single, dsc.fourier_s, 1);
        eng.copyCols(enc, dsc.s_base, dsc.s_cond, T, d2, d2, 0, d2, 0);
        eng.addBroadcastRows(enc, dsc.s_cond, dsc.fourier_s, T, d2, 1);
        for (self.sc_transitions) |tr| {
            tr.forwardAdd(eng, enc, dsc.s_cond, T, dsc.s_norm_tmp, dsc.s_h1, dsc.s_h2);
        }

        // 2. AtomAttentionEncoder
        eng.copyCols(enc, dc.q, dsc.q_cur, N_pad, atom_s, atom_s, 0, atom_s, 0);
        eng.gemmNT(enc, dsc.r_in, self.sm_r_to_q.w, null, dsc.q_cur, N_pad, atom_s, 3, true);
        const use_atom_precond = eng.isMetalMppBf16() and dc.atom_enc_cond != null and dc.atom_dec_cond != null and
            eng.p_metal_adaln_presig_bf16.obj != null and
            eng.p_mpp_gemm_bf16_gated_add_32x64.obj != null and
            eng.p_mpp_gemm_bf16_mul_inplace_y16_32x128.obj != null and
            self.sm_atom_enc_layers[0].transition.swish_swiglu_bf16 != null and
            self.sm_atom_dec_layers[0].transition.swish_swiglu_bf16 != null;
        const use_atom_precond_cuda = eng.dev.isCuda() and dc.atom_enc_cond != null and dc.atom_dec_cond != null;
        for (self.sm_atom_enc_layers, 0..) |layer, li| {
            if (use_atom_precond) {
                layer.forwardWindowedAtomPrecond(eng, enc, dsc.q_cur, dc.atom_enc_cond.?[li], dc.atom_enc_bias, inp.atom_mask_buf, N_pad, 12, @intCast(li * 4), &dsc.at_sc);
            } else if (use_atom_precond_cuda) {
                layer.forwardWindowedAtomPrecondCuda(eng, enc, dsc.q_cur, dc.atom_enc_cond.?[li], dc.atom_enc_bias, inp.atom_mask_buf, N_pad, 12, @intCast(li * 4), &dsc.at_sc);
            } else {
                layer.forwardWindowedAtom(eng, enc, dsc.q_cur, dc.c, dc.atom_enc_bias, inp.atom_mask_buf, N_pad, 12, @intCast(li * 4), &dsc.at_sc);
            }
        }
        eng.copyCols(enc, dsc.q_cur, dsc.q_skip, N_pad, atom_s, atom_s, 0, atom_s, 0);
        eng.linear(enc, dsc.q_cur, self.sm_atom_to_token, dsc.q_to_a, N_pad);
        eng.reluInplace(enc, dsc.q_to_a, N_pad * d2);
        eng.poolTokens(enc, dsc.q_to_a, inp.pool_idx_buf, inp.pool_w_buf, dsc.a_tok, T, inp.max_atoms_per_token, d2);

        // 3. TokenTransformer (24 layers)
        self.sm_s_to_a_norm.forward(eng, enc, dsc.s_cond, dsc.s_norm_tmp, T, d2);
        eng.gemmNT(enc, dsc.s_norm_tmp, self.sm_s_to_a_lin.w, null, dsc.a_tok, T, d2, d2, true);
        const use_tok_bf16 = eng.isMetalMppBf16() and
            self.tok_all_gates_w != null and self.tok_all_gates_b != null and
            dc.token_trans_bias_v3 != null and
            dsc.tok_gates_raw != null and dsc.tok_gates_sig != null and
            eng.p_mpp_sdpa_pbg_v3_bf16_d48.obj != null and
            eng.p_metal_adaln_apply_bf16.obj != null and
            eng.p_mpp_gemm_bf16_gated_add_64x128.obj != null and
            eng.p_mpp_gemm_bf16_mul_inplace_y16_64x128.obj != null and
            self.sm_token_layers[0].qkvg_bf16 != null and
            self.sm_token_layers[0].adaln.s_sb_bf16 != null and
            self.sm_token_layers[0].transition.adaln.s_sb_bf16 != null and
            self.sm_token_layers[0].transition.swish_swiglu_bf16 != null;
        const use_tok_cuda_gates = eng.dev.isCuda() and
            self.tok_all_gates_w != null and self.tok_all_gates_b != null and
            dsc.tok_gates_raw != null and dsc.tok_gates_sig != null;
        if (use_tok_bf16) {
            eng.f32ToBf16(enc, dsc.s_cond, dsc.s_norm_tmp, T * d2);
            eng.gemmBf16X16(enc, dsc.s_norm_tmp, self.tok_all_gates_w.?, null, dsc.tok_gates_raw.?, T, 48 * d2, d2, true, false);
            eng.biasSigmoidSplit(enc, dsc.tok_gates_raw.?, self.tok_all_gates_b.?, dsc.tok_gates_sig.?, T, 48, d2);
            const bstride = dc.token_trans_bias_stride;
            const gate_blk_bytes: usize = @as(usize, T) * d2 * 4;
            for (self.sm_token_layers, 0..) |layer, li| {
                const bias_off: usize = li * 16 * @as(usize, T) * bstride * 2;
                layer.forwardGlobalTokenBf16WithGate(
                    eng,
                    enc,
                    dsc.a_tok,
                    dsc.s_cond,
                    dc.token_trans_bias_v3.?,
                    bias_off,
                    bstride,
                    T,
                    &dsc.tok_sc,
                    dsc.tok_gates_sig.?,
                    (2 * li) * gate_blk_bytes,
                    (2 * li + 1) * gate_blk_bytes,
                );
            }
        } else if (use_tok_cuda_gates) {
            eng.gemmNT(enc, dsc.s_cond, self.tok_all_gates_w.?, null, dsc.tok_gates_raw.?, T, 48 * d2, d2, false);
            eng.biasSigmoidSplitF32(enc, dsc.tok_gates_raw.?, self.tok_all_gates_b.?, dsc.tok_gates_sig.?, T, 48, d2);
            const gate_blk_bytes: usize = @as(usize, T) * d2 * 4;
            for (self.sm_token_layers, 0..) |layer, li| {
                layer.forwardGlobalTokenCudaWithGate(
                    eng,
                    enc,
                    dsc.a_tok,
                    dsc.s_cond,
                    dc.token_trans_bias,
                    T,
                    24 * 16,
                    @intCast(li * 16),
                    &dsc.tok_sc,
                    dsc.tok_gates_sig.?,
                    (2 * li) * gate_blk_bytes,
                    (2 * li + 1) * gate_blk_bytes,
                );
            }
        } else {
            for (self.sm_token_layers, 0..) |layer, li| {
                layer.forwardGlobalToken(eng, enc, dsc.a_tok, dsc.s_cond, dc.token_trans_bias, T, 24 * 16, @intCast(li * 16), &dsc.tok_sc);
            }
        }
        self.sm_a_norm.forward(eng, enc, dsc.a_tok, dsc.a_norm_out, T, d2);

        // 4. AtomAttentionDecoder
        eng.linear(enc, dsc.a_norm_out, self.sm_a_to_q, dsc.a_to_q, T);
        eng.copyCols(enc, dsc.q_skip, dsc.q_cur, N_pad, atom_s, atom_s, 0, atom_s, 0);
        eng.gatherAddMasked(enc, dsc.q_cur, dsc.a_to_q, inp.atom_tok_buf, inp.atom_mask_buf, N_pad, atom_s);
        for (self.sm_atom_dec_layers, 0..) |layer, li| {
            if (use_atom_precond) {
                layer.forwardWindowedAtomPrecond(eng, enc, dsc.q_cur, dc.atom_dec_cond.?[li], dc.atom_dec_bias, inp.atom_mask_buf, N_pad, 12, @intCast(li * 4), &dsc.at_sc);
            } else if (use_atom_precond_cuda) {
                layer.forwardWindowedAtomPrecondCuda(eng, enc, dsc.q_cur, dc.atom_dec_cond.?[li], dc.atom_dec_bias, inp.atom_mask_buf, N_pad, 12, @intCast(li * 4), &dsc.at_sc);
            } else {
                layer.forwardWindowedAtom(eng, enc, dsc.q_cur, dc.c, dc.atom_dec_bias, inp.atom_mask_buf, N_pad, 12, @intCast(li * 4), &dsc.at_sc);
            }
        }
        self.sm_pos_norm.forward(eng, enc, dsc.q_cur, dsc.at_sc.tmp1, N_pad, atom_s);
        eng.linear(enc, dsc.at_sc.tmp1, self.sm_pos_lin, dsc.r_upd, N_pad);
    }

    /// Single preconditioned denoiser evaluation: `r_noisy [N_pad, 3], sigma -> denoised_out [N_pad, 3]`.
    pub fn denoiseStep(
        self: *const Boltz2,
        eng: *gpu.Engine,
        inp: *const Boltz2Input,
        dc: *const DiffCond,
        dsc: *DiffusionScratch,
        r_noisy: []const f32,
        sigma: f32,
        denoised_out: []f32,
    ) !void {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const N_pad = inp.n_atoms_pad;

        const sd2 = sigma_data * sigma_data;
        const s2 = sigma * sigma;
        const c_in: f32 = 1.0 / @sqrt(s2 + sd2);
        const c_skip: f32 = sd2 / (s2 + sd2);
        const c_out: f32 = sigma * sigma_data / @sqrt(sd2 + s2);
        const c_noise: f32 = 0.25 * @log(@max(sigma / sigma_data, 1e-20));

        // Write r_in = c_in * r_noisy and Fourier(c_noise)
        const r_in_s = dsc.r_in.slice(f32);
        for (0..(@as(usize, N_pad) * 3)) |i| r_in_s[i] = r_noisy[i] * c_in;

        const fin = dsc.fourier_in.slice(f32);
        for (0..256) |i| {
            fin[i] = @cos(2.0 * std.math.pi * (self.sc_fourier_w[i] * c_noise + self.sc_fourier_b[i]));
        }

        if (dsc.cuda_graph.graph) |g| {
            dsc.r_in.flushHostToDevice();
            dsc.fourier_in.flushHostToDevice();
            try g.launch(&eng.diag);
            dsc.r_upd.markDeviceDirty();
            try eng.dev.syncCuda(&eng.diag);
        } else {
            const do_capture = eng.dev.hasCudaGraphs() and !dsc.cuda_graph.failed and dsc.cuda_graph.steps == 1;
            if (do_capture) {
                dsc.r_in.flushHostToDevice();
                dsc.fourier_in.flushHostToDevice();
            }
            const capturing = if (do_capture) eng.dev.beginCudaGraphCapture(&eng.diag) else false;
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            self.encodeDenoiseStep(eng, &enc, inp, dc, dsc);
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
                    self.encodeDenoiseStep(eng, &enc2, inp, dc, dsc);
                    enc2.end();
                    cb2.commit();
                    try cb2.wait(&eng.diag);
                }
            } else {
                try cb.wait(&eng.diag);
            }
            dsc.cuda_graph.steps +|= 1;
        }

        const r_upd = dsc.r_upd.slice(f32);
        for (0..(@as(usize, N_pad) * 3)) |i| {
            denoised_out[i] = c_skip * r_noisy[i] + c_out * r_upd[i];
        }
    }

    /// Full Boltz-2 EDM reverse diffusion sampling (`num_steps` steps, default 200).
    /// Returns owned `[N_pad * 3]` coordinates in Angstroms (first `N_real` atoms are real).
    pub fn sample(
        self: *const Boltz2,
        eng: *gpu.Engine,
        inp: *const Boltz2Input,
        trunk: *const TrunkOutput,
        dc: *const DiffCond,
        num_steps: u32,
        seed: u64,
        noise_scale: f32,
        step_scale: f32,
    ) ![]f32 {
        return self.sampleGuided(eng, inp, trunk, dc, num_steps, seed, noise_scale, step_scale, .{});
    }

    /// Guided Boltz-2 EDM reverse diffusion with optional RGI restraints and PATCHR++ inpainting (TCD + LRD).
    pub fn sampleGuided(
        self: *const Boltz2,
        eng: *gpu.Engine,
        inp: *const Boltz2Input,
        trunk: *const TrunkOutput,
        dc: *const DiffCond,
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

        var dsc = try DiffusionScratch.init(eng, T, N_pad);
        defer dsc.deinit();
        try self.prepareSingleBase(eng, trunk, &dsc, T);

        // EDM sigma schedule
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

            // Center over all N_pad coords + random SO(3) rotation + translation (skipped during TCD inpainting)
            if (inp_state == null) {
                centerAndAugment(coords, N_pad, rng);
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

            try self.denoiseStep(eng, inp, dc, &dsc, noisy, t_hat, denoised);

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
                // alignment_reverse_diff = true: align `noisy` onto `denoised` over real atoms
                weightedRigidAlign(noisy, denoised, atom_mask, N_pad, aligned);
            }

            const dt_scale = step_scale * (sigma_t - t_hat) / t_hat;
            for (0..N3) |i| {
                coords[i] = aligned[i] + dt_scale * (aligned[i] - denoised[i]);
            }
            if (inp_state) |*st_i| {
                st_i.resetFixed(coords[0..N_real3]);
            }
        }

        // Stage 2: PATCHR LRD (Local Refinement Diffusion on ±window boundary protein residues)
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

                    try self.denoiseStep(eng, inp, dc, &dsc, noisy, t_hat, denoised);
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
            return coords;
        }

        // Center final output on real atoms
        var mean: [3]f64 = .{ 0, 0, 0 };
        for (0..inp.n_atoms_real) |i| {
            mean[0] += coords[i * 3 + 0];
            mean[1] += coords[i * 3 + 1];
            mean[2] += coords[i * 3 + 2];
        }
        const inv_nr: f64 = 1.0 / @as(f64, @floatFromInt(inp.n_atoms_real));
        for (0..inp.n_atoms_real) |i| {
            coords[i * 3 + 0] -= @floatCast(mean[0] * inv_nr);
            coords[i * 3 + 1] -= @floatCast(mean[1] * inv_nr);
            coords[i * 3 + 2] -= @floatCast(mean[2] * inv_nr);
        }

        return coords;
    }

    /// Run Boltz-2 ConfidenceModule (8-block Pairformer + separate intra/inter heads) on predicted coordinates.
    pub fn runConfidence(
        self: *const Boltz2,
        eng: *gpu.Engine,
        inp: *const Boltz2Input,
        trunk: *const TrunkOutput,
        coords: []const f32,
    ) !ConfidenceResult {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const T = inp.n_tokens;
        const TT = T * T;

        // Compute pairwise distances between token representative atoms (CB / CA)
        const dist_bins_buf = try eng.allocU32(TT);
        defer dist_bins_buf.deinit();
        const rep_dists = try self.allocator.alloc(f32, TT);
        defer self.allocator.free(rep_dists);
        const db = dist_bins_buf.slice(u32);
        for (0..T) |i| {
            const ai = inp.token_to_rep_atom[i];
            const xi = coords[ai * 3 + 0];
            const yi = coords[ai * 3 + 1];
            const zi = coords[ai * 3 + 2];
            for (0..T) |j| {
                const aj = inp.token_to_rep_atom[j];
                const dx = xi - coords[aj * 3 + 0];
                const dy = yi - coords[aj * 3 + 1];
                const dz = zi - coords[aj * 3 + 2];
                const d = @sqrt(dx * dx + dy * dy + dz * dz);
                rep_dists[i * T + j] = d;
                var bin: u32 = 0;
                for (self.conf_boundaries) |bnd| {
                    if (d > bnd) bin += 1;
                }
                db[i * T + j] = bin;
            }
        }

        const s_in_n = try eng.allocF32(@as(usize, T) * token_s);
        defer s_in_n.deinit();
        const s_c = try eng.allocF32(@as(usize, T) * token_s);
        defer s_c.deinit();
        const z_c = try eng.allocF32(@as(usize, TT) * token_z);
        defer z_c.deinit();
        const s2z_1 = try eng.allocF32(@as(usize, T) * token_z);
        defer s2z_1.deinit();
        const s2z_2 = try eng.allocF32(@as(usize, T) * token_z);
        defer s2z_2.deinit();
        var pf_sc = try pf.Scratch.init(eng, T, token_s, token_z, 16, 4, 32);
        defer pf_sc.deinit();

        const plddt_logits_buf = try eng.allocF32(@as(usize, T) * 50);
        defer plddt_logits_buf.deinit();
        const pae_intra_buf = try eng.allocF32(@as(usize, TT) * 64);
        defer pae_intra_buf.deinit();
        const pae_inter_buf = try eng.allocF32(@as(usize, TT) * 64);
        defer pae_inter_buf.deinit();
        const pde_intra_buf = try eng.allocF32(@as(usize, TT) * 64);
        defer pde_intra_buf.deinit();
        const pde_inter_buf = try eng.allocF32(@as(usize, TT) * 64);
        defer pde_inter_buf.deinit();

        const nres_f_pre: f64 = @floatFromInt(@max(T, 19));
        const d0_pre: f64 = 1.24 * std.math.cbrt(nres_f_pre - 15.0) - 1.8;
        const use_gpu_conf_reduce = eng.isMetalMppBf16() and eng.p_boltz2_conf_pair_reduce.obj != null;
        var asym_buf_opt: ?metal.Buffer = null;
        defer if (asym_buf_opt) |b| b.deinit();
        var tm_out_buf_opt: ?metal.Buffer = null;
        defer if (tm_out_buf_opt) |b| b.deinit();
        var pde_out_buf_opt: ?metal.Buffer = null;
        defer if (pde_out_buf_opt) |b| b.deinit();
        var probc_out_buf_opt: ?metal.Buffer = null;
        defer if (probc_out_buf_opt) |b| b.deinit();
        if (use_gpu_conf_reduce) {
            const ab = try eng.allocU32(T);
            const abs = ab.slice(u32);
            for (0..T) |ti| abs[ti] = inp.asym_id[ti];
            asym_buf_opt = ab;
            tm_out_buf_opt = try eng.allocF32(TT);
            pde_out_buf_opt = try eng.allocF32(TT);
            probc_out_buf_opt = try eng.allocF32(TT);
        }

        const use_conf_half_z = eng.isMetalMppBf16() and token_z == 128 and T >= 48 and
            eng.canTriMulFusedV4Bf16(T, token_z) and
            eng.p_mpp_gemm_tri_dual_add_bf16_halfz_64x128.obj != null and
            eng.p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt.obj != null and
            eng.p_layer_norm_f16_to_bf16.obj != null and
            eng.p_metal_f32_to_f16.obj != null and
            eng.p_metal_f16_to_f32.obj != null;
        const use_conf_cuda_bf16_z = eng.isCudaAmperePlusBf16() and token_z == 128 and
            std.c.getenv("ZFOLD_NO_HALFZ") == null;
        const z_c_half_opt: ?metal.Buffer = if (use_conf_half_z or use_conf_cuda_bf16_z)
            try eng.dev.bufferUninit(@as(usize, TT) * token_z * 2, &eng.diag)
        else
            null;
        defer if (z_c_half_opt) |zh| zh.deinit();

        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);

            self.conf_s_inputs_norm.forward(eng, &enc, trunk.s_inputs, s_in_n, T, token_s);
            self.conf_s_norm.forward(eng, &enc, trunk.s_trunk, s_c, T, token_s);
            eng.gemmNT(&enc, s_in_n, self.conf_s_input_to_s.w, null, s_c, T, token_s, token_s, true);

            self.conf_z_norm.forward(eng, &enc, trunk.z_trunk, z_c, TT, token_z);
            eng.gemmNT(&enc, inp.rel_pos_feats_buf, self.conf_rel_pos_lin.w, null, z_c, TT, token_z, 139, true);
            eng.gemmNT(&enc, inp.token_bonds_buf, self.conf_token_bonds_lin.w, null, z_c, TT, token_z, 1, true);
            eng.pairAddEmbed(&enc, z_c, self.conf_token_bonds_type, inp.type_bonds_buf, T, token_z);
            var conf_cc_opt: ?metal.Buffer = null;
            defer if (conf_cc_opt) |b| b.deinit();
            if (inp.contact_cat) |cat| {
                conf_cc_opt = try self.conf_contact_cond.buildPairTensor(eng, T, cat, inp.contact_thresh.?);
                eng.addScaled(&enc, z_c, conf_cc_opt.?, TT * token_z, 1.0);
            } else {
                eng.pairAddConst(&enc, z_c, self.conf_contact_unspecified, T, token_z);
            }

            eng.linear(&enc, s_in_n, self.conf_s_to_z, s2z_1, T);
            eng.linear(&enc, s_in_n, self.conf_s_to_z_t, s2z_2, T);
            eng.pairOuterAddPair(&enc, z_c, s2z_1, s2z_2, T, token_z);

            eng.linear(&enc, s_in_n, self.conf_s_to_z_p1, s2z_1, T);
            eng.linear(&enc, s_in_n, self.conf_s_to_z_p2, s2z_2, T);
            eng.pairOuterProd(&enc, pf_sc.z_tmp1, s2z_1, s2z_2, T, token_z);
            eng.gemmNT(&enc, pf_sc.z_tmp1, self.conf_s_to_z_pout.w, null, z_c, TT, token_z, token_z, true);

            eng.pairAddEmbed(&enc, z_c, self.conf_dist_embed, dist_bins_buf, T, token_z);

            if (use_conf_half_z) {
                eng.f32ToF16(&enc, z_c, z_c_half_opt.?, TT * token_z);
            } else if (use_conf_cuda_bf16_z) {
                eng.f32ToF16Cuda(&enc, z_c, z_c_half_opt.?, TT * token_z);
            }
            var z_norm_ready = false;
            for (0..self.conf_pf_layers.len) |li| {
                const next_ln: ?pf.LayerNorm = if (li + 1 < self.conf_pf_layers.len)
                    self.conf_pf_layers[li + 1].pair.tri_mul_out.norm_in
                else
                    null;
                z_norm_ready = if (use_conf_half_z or use_conf_cuda_bf16_z)
                    self.conf_pf_layers[li].forwardChainedHalfZ(eng, &enc, s_c, z_c_half_opt.?, T, &pf_sc, z_norm_ready, next_ln)
                else
                    self.conf_pf_layers[li].forwardChained(eng, &enc, s_c, z_c, T, &pf_sc, z_norm_ready, next_ln);
            }
            if (use_conf_half_z) {
                eng.f16ToF32(&enc, z_c_half_opt.?, z_c, TT * token_z);
            } else if (use_conf_cuda_bf16_z) {
                eng.f16ToF32Cuda(&enc, z_c_half_opt.?, z_c, TT * token_z);
            }

            eng.linear(&enc, s_c, self.conf_plddt, plddt_logits_buf, T);
            eng.linear(&enc, z_c, self.conf_pae_intra, pae_intra_buf, TT);
            eng.linear(&enc, z_c, self.conf_pae_inter, pae_inter_buf, TT);
            eng.pairSymAdd(&enc, z_c, pf_sc.z_tmp1, T, token_z);
            eng.linear(&enc, pf_sc.z_tmp1, self.conf_pde_intra, pde_intra_buf, TT);
            eng.linear(&enc, pf_sc.z_tmp1, self.conf_pde_inter, pde_inter_buf, TT);
            if (use_gpu_conf_reduce) {
                eng.boltz2ConfPairReduce(
                    &enc,
                    pae_intra_buf,
                    pae_inter_buf,
                    pde_intra_buf,
                    pde_inter_buf,
                    trunk.pdistogram,
                    asym_buf_opt.?,
                    tm_out_buf_opt.?,
                    pde_out_buf_opt.?,
                    probc_out_buf_opt.?,
                    T,
                    @floatCast(d0_pre),
                );
            }

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // Aggregate pLDDT (50 bins in [0, 1]) -> [0, 100]
        const plddt_token = try self.allocator.alloc(f32, T);
        errdefer self.allocator.free(plddt_token);
        const pl_s = plddt_logits_buf.slice(f32);
        var plddt_sum: f64 = 0.0;
        for (0..T) |i| {
            const v = softmaxExpectation(pl_s[i * 50 .. (i + 1) * 50], 1.0);
            plddt_token[i] = v * 100.0;
            plddt_sum += v * 100.0;
        }
        const mean_plddt: f32 = @floatCast(plddt_sum / @as(f64, @floatFromInt(T)));

        const plddt_atom = try self.allocator.alloc(f32, inp.n_atoms_real);
        errdefer self.allocator.free(plddt_atom);
        for (0..inp.n_atoms_real) |ai| {
            plddt_atom[ai] = plddt_token[inp.atom_to_token[ai]];
        }

        // Frame collinearity mask for pTM / ipTM (matching confidence_utils.py & compute_frame_pred)
        // Polymer tokens use fixed frames (N/CA/C or C1'/C3'/C4'); nonpolymer ligands with >=3 atoms
        // dynamically form (nearest_1, self, nearest_2) within their chain on predicted coords.
        const dyn_frames = try self.allocator.dupe([3]u32, inp.frames_idx);
        defer self.allocator.free(dyn_frames);
        const frame_valid = try self.allocator.alloc(bool, T);
        defer self.allocator.free(frame_valid);

        // Compute dynamic frames for NONPOLYMER chains
        {
            var t_pos: usize = 0;
            while (t_pos < T) {
                const cid = inp.asym_id[t_pos];
                var t_end = t_pos + 1;
                while (t_end < T and inp.asym_id[t_end] == cid) t_end += 1;
                const chain_len = t_end - t_pos;
                if (inp.mol_type[t_pos] == @backingInt(ChainKind.nonpolymer)) {
                    if (chain_len >= 3) {
                        for (t_pos..t_end) |ti| {
                            const ai = inp.token_to_rep_atom[ti];
                            const xi = coords[ai * 3 + 0];
                            const yi = coords[ai * 3 + 1];
                            const zi = coords[ai * 3 + 2];
                            var best1_d: f32 = std.math.inf(f32);
                            var best2_d: f32 = std.math.inf(f32);
                            var best1_a: u32 = ai;
                            var best2_a: u32 = ai;
                            for (t_pos..t_end) |tj| {
                                if (tj == ti) continue;
                                const aj = inp.token_to_rep_atom[tj];
                                const dx = xi - coords[aj * 3 + 0];
                                const dy = yi - coords[aj * 3 + 1];
                                const dz = zi - coords[aj * 3 + 2];
                                const d2 = dx * dx + dy * dy + dz * dz;
                                if (d2 < best1_d) {
                                    best2_d = best1_d;
                                    best2_a = best1_a;
                                    best1_d = d2;
                                    best1_a = aj;
                                } else if (d2 < best2_d) {
                                    best2_d = d2;
                                    best2_a = aj;
                                }
                            }
                            dyn_frames[ti] = .{ best1_a, ai, best2_a };
                        }
                    }
                }
                t_pos = t_end;
            }
        }

        for (0..T) |i| {
            const fi = dyn_frames[i];
            if (fi[0] == fi[1] or fi[1] == fi[2]) {
                frame_valid[i] = false;
                continue;
            }
            const v1 = [3]f32{
                coords[fi[1] * 3 + 0] - coords[fi[0] * 3 + 0],
                coords[fi[1] * 3 + 1] - coords[fi[0] * 3 + 1],
                coords[fi[1] * 3 + 2] - coords[fi[0] * 3 + 2],
            };
            const v2 = [3]f32{
                coords[fi[1] * 3 + 0] - coords[fi[2] * 3 + 0],
                coords[fi[1] * 3 + 1] - coords[fi[2] * 3 + 1],
                coords[fi[1] * 3 + 2] - coords[fi[2] * 3 + 2],
            };
            const n1 = @sqrt(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]);
            const n2 = @sqrt(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]);
            const cos_a = @abs((v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]) / ((n1 + 1e-6) * (n2 + 1e-6)));
            frame_valid[i] = (n1 > 1e-2 and n2 > 1e-2 and cos_a < 0.9063);
        }

        // pTM, ipTM, and ligand_ipTM from PAE logits (64 bins in [0, 32])
        const nres_f: f64 = @floatFromInt(@max(T, 19));
        const d0: f64 = 1.24 * std.math.cbrt(nres_f - 15.0) - 1.8;
        var tm_bin_w: [64]f64 = undefined;
        for (0..64) |b| {
            const e = (0.5 + @as(f64, @floatFromInt(b))) * 0.5;
            tm_bin_w[b] = 1.0 / (1.0 + (e / d0) * (e / d0));
        }

        const pae_in = pae_intra_buf.slice(f32);
        const pae_ex = pae_inter_buf.slice(f32);
        var ptm: f64 = 0.0;
        var iptm: f64 = 0.0;
        var ligand_iptm: f64 = 0.0;
        var has_multi_chain = false;
        const tm_gpu_opt: ?[]const f32 = if (tm_out_buf_opt) |b| b.slice(f32) else null;
        for (0..T) |i| {
            if (!frame_valid[i]) continue;
            var row_ptm: f64 = 0.0;
            var cnt_ptm: f64 = 0.0;
            var row_iptm: f64 = 0.0;
            var cnt_iptm: f64 = 0.0;
            var row_liptm: f64 = 0.0;
            var cnt_liptm: f64 = 0.0;
            const i_prot = (inp.mol_type[i] == @backingInt(ChainKind.protein));
            const i_lig = (inp.mol_type[i] == @backingInt(ChainKind.nonpolymer));
            for (0..T) |j| {
                const same = (inp.asym_id[i] == inp.asym_id[j]);
                if (!same) has_multi_chain = true;
                const tm_ij: f64 = if (tm_gpu_opt) |tm_g|
                    tm_g[i * T + j]
                else blk: {
                    const row = if (same) pae_in[(i * T + j) * 64 .. (i * T + j + 1) * 64] else pae_ex[(i * T + j) * 64 .. (i * T + j + 1) * 64];
                    break :blk softmaxWeighted(row, &tm_bin_w);
                };
                row_ptm += tm_ij;
                cnt_ptm += 1.0;
                if (!same) {
                    row_iptm += tm_ij;
                    cnt_iptm += 1.0;
                    const j_prot = (inp.mol_type[j] == @backingInt(ChainKind.protein));
                    const j_lig = (inp.mol_type[j] == @backingInt(ChainKind.nonpolymer));
                    if ((i_prot and j_lig) or (i_lig and j_prot)) {
                        row_liptm += tm_ij;
                        cnt_liptm += 1.0;
                    }
                }
            }
            if (cnt_ptm > 0.0) ptm = @max(ptm, row_ptm / cnt_ptm);
            if (cnt_iptm > 0.0) iptm = @max(iptm, row_iptm / cnt_iptm);
            if (cnt_liptm > 0.0) ligand_iptm = @max(ligand_iptm, row_liptm / cnt_liptm);
        }

        // gPDE weighted by predicted distogram contact prob (first 20 bins, matching confidencev2.py lines 442-458)
        const pde_in = pde_intra_buf.slice(f32);
        const pde_ex = pde_inter_buf.slice(f32);
        const pdist = trunk.pdistogram.slice(f32);
        const pde_gpu_opt: ?[]const f32 = if (pde_out_buf_opt) |b| b.slice(f32) else null;
        const probc_gpu_opt: ?[]const f32 = if (probc_out_buf_opt) |b| b.slice(f32) else null;
        var pde_num: f64 = 0.0;
        var pde_den: f64 = 0.0;
        for (0..T) |i| {
            for (0..T) |j| {
                if (i == j) continue;
                const pde_ij: f64 = if (pde_gpu_opt) |pg|
                    pg[i * T + j]
                else blk: {
                    const same = (inp.asym_id[i] == inp.asym_id[j]);
                    const pde_row = if (same) pde_in[(i * T + j) * 64 .. (i * T + j + 1) * 64] else pde_ex[(i * T + j) * 64 .. (i * T + j + 1) * 64];
                    break :blk softmaxExpectation(pde_row, 32.0);
                };
                const prob_c: f64 = if (probc_gpu_opt) |pcg|
                    pcg[i * T + j]
                else
                    softmaxPrefixSum(pdist[(i * T + j) * 64 .. (i * T + j + 1) * 64], 20);
                pde_num += pde_ij * prob_c;
                pde_den += prob_c;
            }
        }
        const gpde: f32 = if (pde_den > 0.0) @floatCast(pde_num / pde_den) else 0.0;

        // Boltz-2 confidence_score = (4 * complex_plddt + (iptm if multi else ptm)) / 5
        const tm_term = if (has_multi_chain and iptm > 0.0) iptm else ptm;
        const ranking: f32 = @floatCast((4.0 * (@as(f64, mean_plddt) / 100.0) + tm_term) / 5.0);

        // Compute Dunbrack ipSAE / pDockQ / pDockQ2 / LIS from expected PAE matrix when multi-chain
        var ipsae_v: f32 = 0.0;
        var pdq_v: f32 = 0.0;
        var pdq2_v: f32 = 0.0;
        var lis_v: f32 = 0.0;
        if (has_multi_chain) {
            const pae_mat = try self.allocator.alloc(f32, TT);
            defer self.allocator.free(pae_mat);
            for (0..T) |i| {
                for (0..T) |j| {
                    const same = (inp.asym_id[i] == inp.asym_id[j]);
                    const row = if (same) pae_in[(i * T + j) * 64 .. (i * T + j + 1) * 64] else pae_ex[(i * T + j) * 64 .. (i * T + j + 1) * 64];
                    pae_mat[i * T + j] = softmaxExpectation(row, 32.0);
                }
            }
            var ir = try ipsae_mod.computeFromAtoms(self.allocator, pae_mat, inp.atoms, inp.token_to_rep_atom, coords, plddt_atom, 1.0, inp.asym_id);
            defer ir.deinit();
            ipsae_v = ir.ipsae;
            pdq_v = ir.pdockq;
            pdq2_v = ir.pdockq2;
            lis_v = ir.lis;
        }

        return .{
            .allocator = self.allocator,
            .plddt_token = plddt_token,
            .plddt_atom = plddt_atom,
            .mean_plddt = mean_plddt,
            .ptm = @floatCast(ptm),
            .iptm = @floatCast(iptm),
            .ligand_iptm = @floatCast(ligand_iptm),
            .gpde = gpde,
            .has_clash = false,
            .ranking_score = ranking,
            .ipsae = ipsae_v,
            .pdockq = pdq_v,
            .pdockq2 = pdq2_v,
            .lis = lis_v,
        };
    }
};

// ============================================================================
// Pure-Zig Math Helpers: Random SO(3) Augmentation, 3x3 SVD Kabsch, Softmax
// ============================================================================

fn centerAndAugment(coords: []f32, n: u32, rng: std.Random) void {
    var mean: [3]f64 = .{ 0, 0, 0 };
    for (0..n) |i| {
        mean[0] += coords[i * 3 + 0];
        mean[1] += coords[i * 3 + 1];
        mean[2] += coords[i * 3 + 2];
    }
    const inv_n: f64 = 1.0 / @as(f64, @floatFromInt(n));
    mean[0] *= inv_n;
    mean[1] *= inv_n;
    mean[2] *= inv_n;

    // Random unit quaternion -> 3x3 rotation matrix
    var q: [4]f64 = .{ rng.floatNorm(f64), rng.floatNorm(f64), rng.floatNorm(f64), rng.floatNorm(f64) };
    const qn = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const sign: f64 = if (q[0] < 0.0) -1.0 else 1.0;
    for (&q) |*v| v.* /= (qn * sign);
    const r = q[0];
    const ii = q[1];
    const jj = q[2];
    const kk = q[3];
    const R: [3][3]f64 = .{
        .{ 1.0 - 2.0 * (jj * jj + kk * kk), 2.0 * (ii * jj - kk * r), 2.0 * (ii * kk + jj * r) },
        .{ 2.0 * (ii * jj + kk * r), 1.0 - 2.0 * (ii * ii + kk * kk), 2.0 * (jj * kk - ii * r) },
        .{ 2.0 * (ii * kk - jj * r), 2.0 * (jj * kk + ii * r), 1.0 - 2.0 * (ii * ii + jj * jj) },
    };
    const tr: [3]f64 = .{ rng.floatNorm(f64), rng.floatNorm(f64), rng.floatNorm(f64) };

    for (0..n) |idx| {
        const x = @as(f64, coords[idx * 3 + 0]) - mean[0];
        const y = @as(f64, coords[idx * 3 + 1]) - mean[1];
        const z = @as(f64, coords[idx * 3 + 2]) - mean[2];
        // Match einsum("bmd,bds->bms", coords, R) + tr
        coords[idx * 3 + 0] = @floatCast(x * R[0][0] + y * R[1][0] + z * R[2][0] + tr[0]);
        coords[idx * 3 + 1] = @floatCast(x * R[0][1] + y * R[1][1] + z * R[2][1] + tr[1]);
        coords[idx * 3 + 2] = @floatCast(x * R[0][2] + y * R[1][2] + z * R[2][2] + tr[2]);
    }
}

/// Align `true_coords` onto `pred_coords` using proper rotation (det(R)=+1) weighted by `mask`.
/// Matches `boltz.model.loss.diffusionv2.weighted_rigid_align`.
pub fn weightedRigidAlign(
    true_coords: []const f32,
    pred_coords: []const f32,
    mask: []const f32,
    n: u32,
    out: []f32,
) void {
    var wsum: f64 = 0.0;
    var tc: [3]f64 = .{ 0, 0, 0 };
    var pc: [3]f64 = .{ 0, 0, 0 };
    for (0..n) |i| {
        const w: f64 = mask[i];
        wsum += w;
        tc[0] += w * true_coords[i * 3 + 0];
        tc[1] += w * true_coords[i * 3 + 1];
        tc[2] += w * true_coords[i * 3 + 2];
        pc[0] += w * pred_coords[i * 3 + 0];
        pc[1] += w * pred_coords[i * 3 + 1];
        pc[2] += w * pred_coords[i * 3 + 2];
    }
    if (wsum < 1e-12) {
        @memcpy(out[0 .. n * 3], true_coords[0 .. n * 3]);
        return;
    }
    for (0..3) |d| {
        tc[d] /= wsum;
        pc[d] /= wsum;
    }

    // Covariance H[i][j] = sum_n w_n * (pred_n[i] - pc[i]) * (true_n[j] - tc[j])
    var H: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..n) |k| {
        const w: f64 = mask[k];
        if (w == 0.0) continue;
        const p = [3]f64{ pred_coords[k * 3 + 0] - pc[0], pred_coords[k * 3 + 1] - pc[1], pred_coords[k * 3 + 2] - pc[2] };
        const t = [3]f64{ true_coords[k * 3 + 0] - tc[0], true_coords[k * 3 + 1] - tc[1], true_coords[k * 3 + 2] - tc[2] };
        for (0..3) |i| {
            for (0..3) |j| H[i][j] += w * p[i] * t[j];
        }
    }

    const R = kabschRotation(H);
    for (0..n) |k| {
        const tx = @as(f64, true_coords[k * 3 + 0]) - tc[0];
        const ty = @as(f64, true_coords[k * 3 + 1]) - tc[1];
        const tz = @as(f64, true_coords[k * 3 + 2]) - tc[2];
        // out[n, j] = sum_i true_centered[n, i] * R[j, i] + pc[j]
        out[k * 3 + 0] = @floatCast(R[0][0] * tx + R[0][1] * ty + R[0][2] * tz + pc[0]);
        out[k * 3 + 1] = @floatCast(R[1][0] * tx + R[1][1] * ty + R[1][2] * tz + pc[1]);
        out[k * 3 + 2] = @floatCast(R[2][0] * tx + R[2][1] * ty + R[2][2] * tz + pc[2]);
    }
}

/// Optimal proper 3x3 rotation matrix R minimizing ||R * t - p||^2 for H = sum p t^T (via Jacobi SVD).
fn kabschRotation(H: [3][3]f64) [3][3]f64 {
    // Compute symmetric M = H^T H
    var M: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f64 = 0;
            for (0..3) |k| s += H[k][i] * H[k][j];
            M[i][j] = s;
        }
    }
    // Jacobi eigendecomposition of symmetric 3x3 M = V D V^T
    var V: [3][3]f64 = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } };
    for (0..50) |_| {
        var max_off: f64 = 0.0;
        var p: usize = 0;
        var q: usize = 1;
        inline for ([_][2]usize{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 2 } }) |pair| {
            const v = @abs(M[pair[0]][pair[1]]);
            if (v > max_off) {
                max_off = v;
                p = pair[0];
                q = pair[1];
            }
        }
        if (max_off < 1e-15) break;
        const diff = M[q][q] - M[p][p];
        const t = if (@abs(M[p][q]) < 1e-30)
            0.0
        else blk: {
            const phi = diff / (2.0 * M[p][q]);
            const sgn: f64 = if (phi >= 0.0) 1.0 else -1.0;
            break :blk sgn / (@abs(phi) + @sqrt(phi * phi + 1.0));
        };
        const c = 1.0 / @sqrt(1.0 + t * t);
        const s = t * c;
        const mpp = M[p][p];
        const mqq = M[q][q];
        const mpq = M[p][q];
        M[p][p] = c * c * mpp - 2.0 * s * c * mpq + s * s * mqq;
        M[q][q] = s * s * mpp + 2.0 * s * c * mpq + c * c * mqq;
        M[p][q] = 0.0;
        M[q][p] = 0.0;
        for (0..3) |r| {
            if (r != p and r != q) {
                const mrp = M[r][p];
                const mrq = M[r][q];
                M[r][p] = c * mrp - s * mrq;
                M[p][r] = M[r][p];
                M[r][q] = s * mrp + c * mrq;
                M[q][r] = M[r][q];
            }
            const vrp = V[r][p];
            const vrq = V[r][q];
            V[r][p] = c * vrp - s * vrq;
            V[r][q] = s * vrp + c * vrq;
        }
    }

    // Sort eigenvalues descending
    var order: [3]usize = .{ 0, 1, 2 };
    if (M[order[1]][order[1]] > M[order[0]][order[0]]) std.mem.swap(usize, &order[0], &order[1]);
    if (M[order[2]][order[2]] > M[order[1]][order[1]]) std.mem.swap(usize, &order[1], &order[2]);
    if (M[order[1]][order[1]] > M[order[0]][order[0]]) std.mem.swap(usize, &order[0], &order[1]);

    var Vs: [3][3]f64 = undefined;
    var sig: [3]f64 = undefined;
    for (0..3) |c_i| {
        const oi = order[c_i];
        sig[c_i] = @sqrt(@max(M[oi][oi], 0.0));
        for (0..3) |r_i| Vs[r_i][c_i] = V[r_i][oi];
    }

    // U[:, j] = H * Vs[:, j] / sig[j]
    var U: [3][3]f64 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (0..2) |j| {
        if (sig[j] > 1e-12) {
            for (0..3) |i| {
                var sum: f64 = 0;
                for (0..3) |k| sum += H[i][k] * Vs[k][j];
                U[i][j] = sum / sig[j];
            }
        } else {
            U[j][j] = 1.0;
        }
    }
    // 3rd column via cross product (guarantees orthonormal U; sign fixed by det(Vs) below)
    if (sig[2] > 1e-12) {
        for (0..3) |i| {
            var sum: f64 = 0;
            for (0..3) |k| sum += H[i][k] * Vs[k][2];
            U[i][2] = sum / sig[2];
        }
    } else {
        U[0][2] = U[1][0] * U[2][1] - U[2][0] * U[1][1];
        U[1][2] = U[2][0] * U[0][1] - U[0][0] * U[2][1];
        U[2][2] = U[0][0] * U[1][1] - U[1][0] * U[0][1];
    }

    // R0 = U * Vs^T; flip 3rd column of U if det(R0) < 0 so det(R) = +1
    const det_r = det3(mul3T(U, Vs));
    const s3: f64 = if (det_r < 0.0) -1.0 else 1.0;
    for (0..3) |i| U[i][2] *= s3;
    return mul3T(U, Vs);
}

fn mul3T(A: [3][3]f64, B: [3][3]f64) [3][3]f64 {
    var C: [3][3]f64 = undefined;
    for (0..3) |i| {
        for (0..3) |j| {
            C[i][j] = A[i][0] * B[j][0] + A[i][1] * B[j][1] + A[i][2] * B[j][2];
        }
    }
    return C;
}

fn det3(A: [3][3]f64) f64 {
    return A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
        A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
        A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
}

fn softmaxExpectation(logits: []const f32, end_val: f64) f32 {
    var mx: f64 = -std.math.inf(f64);
    for (logits) |v| mx = @max(mx, @as(f64, v));
    var se: f64 = 0.0;
    var acc: f64 = 0.0;
    const bw = end_val / @as(f64, @floatFromInt(logits.len));
    for (logits, 0..) |v, i| {
        const e = @exp(@as(f64, v) - mx);
        se += e;
        acc += e * ((@as(f64, @floatFromInt(i)) + 0.5) * bw);
    }
    return @floatCast(acc / se);
}

fn softmaxWeighted(logits: []const f32, weights: []const f64) f64 {
    var mx: f64 = -std.math.inf(f64);
    for (logits) |v| mx = @max(mx, @as(f64, v));
    var se: f64 = 0.0;
    var acc: f64 = 0.0;
    for (logits, weights) |v, w| {
        const e = @exp(@as(f64, v) - mx);
        se += e;
        acc += e * w;
    }
    return acc / se;
}

fn softmaxPrefixSum(logits: []const f32, k: usize) f64 {
    var mx: f64 = -std.math.inf(f64);
    for (logits) |v| mx = @max(mx, @as(f64, v));
    var se: f64 = 0.0;
    var acc: f64 = 0.0;
    for (logits, 0..) |v, i| {
        const e = @exp(@as(f64, v) - mx);
        se += e;
        if (i < k) acc += e;
    }
    return acc / se;
}

test "weightedRigidAlign recovers exact SO(3) rotation and translation" {
    const n: u32 = 12;
    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();

    var src: [n * 3]f32 = undefined;
    var dst: [n * 3]f32 = undefined;
    var mask: [n]f32 = undefined;
    var aligned: [n * 3]f32 = undefined;
    for (&src) |*v| v.* = (rng.float(f32) - 0.5) * 20.0;
    @memcpy(&dst, &src);
    centerAndAugment(&dst, n, rng);
    for (&mask) |*m| m.* = 1.0;

    weightedRigidAlign(&src, &dst, &mask, n, &aligned);
    for (0..(n * 3)) |i| {
        try std.testing.expectApproxEqAbs(dst[i], aligned[i], 1e-4);
    }
}
