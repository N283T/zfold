//! Biohub ESMFold2 (Experimental-Fast) all-atom structure prediction engine in Zig + Apple Metal.
//!
//! Architecture (`biohub/ESMFold2-Experimental-Fast` + `biohub/ESMC-6B`):
//!   1. ESMC-6B Language Model (`src/esmc.zig` with slot 0 = raw embed, 1..79 = blocks 0..78, 80 = final_norm)
//!      + `LanguageModelShim` (81-layer softmax mix -> 256 -> `SingleToPair([a*b | a-b])` -> GELU MLP -> LN)
//!   2. `InputsEmbedder` (`389 -> 128` atom features + 3-block SWA 3D+UID RoPE atom transformer -> `s_inputs [T, 451]`)
//!   3. `FoldingTrunk` (`num_loops + 1 = 4` passes x 24 pair-only blocks: `TriMulOut + TriMulIn + PairTransition`)
//!   4. `DiffusionModule` (2x Z-transition + 12-block pair-biased TokenTransformer + 3+3 SWA atom enc/dec)
//!      + Karras EDM sampler (14-step schedule capped at `sigma <= 256` -> 10 denoising steps)
//!   5. `ConfidenceHead` (4 pair blocks + RowAttentionPooling + per-atom 50-bin pLDDT + PAE / pTM / ipTM).

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = gpu.metal;
const st = @import("safetensors.zig");
const esmc_mod = @import("esmc.zig");
const aa = @import("aa_templates.zig");
const na = @import("nucleic_templates.zig");
const boltz2 = @import("boltz2.zig");
const inpaint_mod = @import("inpaint.zig");
const ipsae_mod = @import("ipsae.zig");
const ef2_const = @import("esmfold2_constants.zig");

pub const d_pair: u32 = 256;
pub const d_single: u32 = 384;
pub const d_inputs: u32 = 451;
pub const d_atom: u32 = 128;
pub const d_token: u32 = 768;
pub const d_lm: u32 = 2560;
pub const lm_layers: u32 = 81;
pub const atom_feat_dim: u32 = 389;
pub const atom_n_heads: u32 = 4;
pub const atom_head_dim: u32 = 32;
pub const atom_n_blocks: u32 = 3;
pub const atom_ffn_dim: u32 = 256;
pub const atom_half_window: u32 = 64;
pub const trunk_n_layers: u32 = 24;
pub const conf_n_layers: u32 = 4;
pub const token_n_blocks: u32 = 12;
pub const token_n_heads: u32 = 16;
pub const token_head_dim: u32 = 48;
pub const token_ffn_dim: u32 = 1536;
pub const fourier_dim: u32 = 256;
pub const relpos_dim: u32 = 139;
pub const num_res_types: u32 = 33;
pub const max_atoms_per_token: u32 = 23;
pub const plddt_bins: u32 = 50;
pub const pae_bins: u32 = 64;

pub const ln_eps: f32 = 1e-5;
pub const rms_eps: f32 = 1.1920928955078125e-7; // torch.finfo(torch.float32).eps

pub const sigma_data: f32 = 16.0;
pub const default_s_max: f32 = 160.0;
pub const default_s_min: f32 = 0.0004;
pub const default_rho: f32 = 7.0;
pub const default_max_sigma: f32 = 256.0;
pub const default_gamma_0: f32 = 0.8;
pub const default_gamma_min: f32 = 1.0;
pub const default_noise_scale: f32 = 1.003;
pub const default_step_scale: f32 = 1.5;
pub const default_steps: u32 = 14;
pub const default_recycles: u32 = 3;

const LayerNormParams = struct {
    w: metal.Buffer,
    b: metal.Buffer,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8) !LayerNormParams {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        const w = try eng.loadF32(store, try std.fmt.bufPrint(&b1, "{s}.weight", .{prefix}));
        errdefer w.deinit();
        const b = try eng.loadF32(store, try std.fmt.bufPrint(&b2, "{s}.bias", .{prefix}));
        return .{ .w = w, .b = b };
    }

    fn deinit(self: LayerNormParams) void {
        self.w.deinit();
        self.b.deinit();
    }

    fn forward(self: LayerNormParams, eng: *const gpu.Engine, enc: *const metal.Encoder, x: metal.Buffer, y: metal.Buffer, rows: u32, dim: u32) void {
        eng.layerNorm(enc, x, self.w, self.b, y, rows, dim, ln_eps);
    }
};

// ============================================================================
// SWA Atom Transformer (used in InputsEmbedder, AtomEncoder, AtomDecoder)
// ============================================================================

const SwaAtomBlock = struct {
    adaln_lin: gpu.Linear, // [6*128, 128]
    qkv: gpu.Linear, // [3*128, 128]
    gate_proj: gpu.Linear, // [128, 128]
    out_proj: gpu.Linear, // [128, 128]
    w_up: gpu.Linear, // [512, 128]
    w_down: gpu.Linear, // [128, 256]

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !SwaAtomBlock {
        var buf: [256]u8 = undefined;
        const adaln = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.adaln_modulation.1", .{prefix}), false, bf16);
        errdefer adaln.deinit();
        const qkv = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.attn.Wqkv", .{prefix}), false, bf16);
        errdefer qkv.deinit();
        const gp = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.attn.gate_proj", .{prefix}), false, bf16);
        errdefer gp.deinit();
        const op = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.attn.out_proj", .{prefix}), false, bf16);
        errdefer op.deinit();
        const wu = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.ffn.w_up", .{prefix}), false, bf16);
        errdefer wu.deinit();
        const wd = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.ffn.w_down", .{prefix}), false, bf16);
        return .{ .adaln_lin = adaln, .qkv = qkv, .gate_proj = gp, .out_proj = op, .w_up = wu, .w_down = wd };
    }

    fn deinit(self: SwaAtomBlock) void {
        self.adaln_lin.deinit();
        self.qkv.deinit();
        self.gate_proj.deinit();
        self.out_proj.deinit();
        self.w_up.deinit();
        self.w_down.deinit();
    }
};

const SwaScratch = struct {
    c_silu: metal.Buffer, // [A, 128]
    mod: metal.Buffer, // [A, 768]
    h: metal.Buffer, // [A, 128]
    qkv: metal.Buffer, // [A, 384]
    ctx: metal.Buffer, // [A, 128]
    gate: metal.Buffer, // [A, 128]
    out: metal.Buffer, // [A, 128]
    ffn_up: metal.Buffer, // [A, 512]
    ffn_mid: metal.Buffer, // [A, 256]

    fn init(eng: *gpu.Engine, A: u32) !SwaScratch {
        const a: usize = A;
        const c_silu = try eng.allocF32(a * d_atom);
        errdefer c_silu.deinit();
        const mod = try eng.allocF32(a * 6 * d_atom);
        errdefer mod.deinit();
        const h = try eng.allocF32(a * d_atom);
        errdefer h.deinit();
        const qkv = try eng.allocF32(a * 3 * d_atom);
        errdefer qkv.deinit();
        const ctx = try eng.allocF32(a * d_atom);
        errdefer ctx.deinit();
        const gate = try eng.allocF32(a * d_atom);
        errdefer gate.deinit();
        const out = try eng.allocF32(a * d_atom);
        errdefer out.deinit();
        const ffn_up = try eng.allocF32(a * 2 * atom_ffn_dim);
        errdefer ffn_up.deinit();
        const ffn_mid = try eng.allocF32(a * atom_ffn_dim);
        return .{ .c_silu = c_silu, .mod = mod, .h = h, .qkv = qkv, .ctx = ctx, .gate = gate, .out = out, .ffn_up = ffn_up, .ffn_mid = ffn_mid };
    }

    fn deinit(self: SwaScratch) void {
        self.c_silu.deinit();
        self.mod.deinit();
        self.h.deinit();
        self.qkv.deinit();
        self.ctx.deinit();
        self.gate.deinit();
        self.out.deinit();
        self.ffn_up.deinit();
        self.ffn_mid.deinit();
    }
};

fn runSwaStack(
    eng: *const gpu.Engine,
    enc: *const metal.Encoder,
    blocks: []const SwaAtomBlock,
    x: metal.Buffer,
    c: metal.Buffer,
    cos_t: metal.Buffer,
    sin_t: metal.Buffer,
    atom_mask: metal.Buffer,
    atom_rank: metal.Buffer,
    A: u32,
    sc: *const SwaScratch,
) void {
    // c_silu = silu(c)
    eng.copyCols(enc, c, sc.c_silu, A, d_atom, d_atom, 0, d_atom, 0);
    eng.siluInplace(enc, sc.c_silu, A * d_atom);

    for (blocks) |blk| {
        eng.linear(enc, sc.c_silu, blk.adaln_lin, sc.mod, A);

        // Attention: shift_a=0, scale_a=128, gate_a=256
        eng.ef2RmsModulate(enc, x, sc.mod, sc.h, A, d_atom, 6 * d_atom, 0, d_atom, rms_eps);
        eng.linear(enc, sc.h, blk.qkv, sc.qkv, A);
        eng.ef2SwaQkNormRope(enc, sc.qkv, cos_t, sin_t, A, atom_n_heads, atom_head_dim, rms_eps, true);
        eng.ef2SwaAttn(enc, sc.qkv, atom_mask, atom_rank, sc.ctx, A, atom_n_heads, atom_head_dim, atom_half_window);
        eng.linear(enc, sc.h, blk.gate_proj, sc.gate, A);
        eng.sigmoidMul(enc, sc.gate, sc.ctx, sc.ctx, A * d_atom);
        eng.linear(enc, sc.ctx, blk.out_proj, sc.out, A);
        eng.gatedAddMapped(enc, x, sc.out, sc.mod, null, A, d_atom, 6 * d_atom, 2 * d_atom);

        // FFN: shift_f=384, scale_f=512, gate_f=640
        eng.ef2RmsModulate(enc, x, sc.mod, sc.h, A, d_atom, 6 * d_atom, 3 * d_atom, 4 * d_atom, rms_eps);
        eng.linear(enc, sc.h, blk.w_up, sc.ffn_up, A);
        eng.swigluSplit(enc, sc.ffn_up, sc.ffn_mid, A, atom_ffn_dim);
        eng.linear(enc, sc.ffn_mid, blk.w_down, sc.out, A);
        eng.gatedAddMapped(enc, x, sc.out, sc.mod, null, A, d_atom, 6 * d_atom, 5 * d_atom);
    }
}

// ============================================================================
// Pair-Only Trunk Block (TriMulOut + TriMulIn + PairTransition)
// ============================================================================

const TriMul = struct {
    norm_start: LayerNormParams,
    norm_mix: LayerNormParams,
    proj_sig: gpu.Linear, // [512, 256] (first half of proj_bundle)
    proj_gate_ab: gpu.Linear, // [512, 256] (second half of proj_bundle)
    proj_emit: gpu.Linear, // [256, 256]
    proj_gate: gpu.Linear, // [256, 256]
    outgoing: bool,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, outgoing: bool, bf16: bool) !TriMul {
        var buf: [256]u8 = undefined;
        const ns = try LayerNormParams.load(eng, store, try std.fmt.bufPrint(&buf, "{s}._engine.norm_start", .{prefix}));
        errdefer ns.deinit();
        const nm = try LayerNormParams.load(eng, store, try std.fmt.bufPrint(&buf, "{s}._engine.norm_mix", .{prefix}));
        errdefer nm.deinit();

        // Split proj_bundle [1024, 256] into signal [512, 256] and gate [512, 256]
        const bundle_name = try std.fmt.bufPrint(&buf, "{s}._engine.proj_bundle.weight", .{prefix});
        const info = store.get(bundle_name) orelse return error.MissingTensor;
        const raw = try allocator.alloc(f32, info.numel());
        defer allocator.free(raw);
        try store.copyAsF32(bundle_name, raw);
        const half_n = @as(usize, 2 * d_pair) * d_pair;
        const proj_sig = try eng.createLinearFromF32(raw[0..half_n], 2 * d_pair, d_pair, null, bf16);
        errdefer proj_sig.deinit();
        const proj_gate_ab = try eng.createLinearFromF32(raw[half_n .. 2 * half_n], 2 * d_pair, d_pair, null, bf16);
        errdefer proj_gate_ab.deinit();

        const emit = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}._engine.proj_emit", .{prefix}), false, bf16);
        errdefer emit.deinit();
        const gate = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}._engine.proj_gate", .{prefix}), false, bf16);
        return .{
            .norm_start = ns,
            .norm_mix = nm,
            .proj_sig = proj_sig,
            .proj_gate_ab = proj_gate_ab,
            .proj_emit = emit,
            .proj_gate = gate,
            .outgoing = outgoing,
        };
    }

    fn deinit(self: TriMul) void {
        self.norm_start.deinit();
        self.norm_mix.deinit();
        self.proj_sig.deinit();
        self.proj_gate_ab.deinit();
        self.proj_emit.deinit();
        self.proj_gate.deinit();
    }
};

const PairTransition = struct {
    norm: LayerNormParams,
    w12: gpu.Linear, // [2048, 256]
    w3: gpu.Linear, // [256, 1024]

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !PairTransition {
        var buf: [256]u8 = undefined;
        const norm = try LayerNormParams.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.norm", .{prefix}));
        errdefer norm.deinit();
        const w12 = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.ffn.w12", .{prefix}), false, bf16);
        errdefer w12.deinit();
        const w3 = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.ffn.w3", .{prefix}), false, bf16);
        return .{ .norm = norm, .w12 = w12, .w3 = w3 };
    }

    fn deinit(self: PairTransition) void {
        self.norm.deinit();
        self.w12.deinit();
        self.w3.deinit();
    }
};

const TrunkBlock = struct {
    tri_out: TriMul,
    tri_in: TriMul,
    trans: PairTransition,

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TrunkBlock {
        var buf: [256]u8 = undefined;
        const to = try TriMul.load(allocator, eng, store, try std.fmt.bufPrint(&buf, "{s}.tri_mul_out", .{prefix}), true, bf16);
        errdefer to.deinit();
        const ti = try TriMul.load(allocator, eng, store, try std.fmt.bufPrint(&buf, "{s}.tri_mul_in", .{prefix}), false, bf16);
        errdefer ti.deinit();
        const tr = try PairTransition.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.pair_transition", .{prefix}), bf16);
        return .{ .tri_out = to, .tri_in = ti, .trans = tr };
    }

    fn deinit(self: TrunkBlock) void {
        self.tri_out.deinit();
        self.tri_in.deinit();
        self.trans.deinit();
    }
};

const TrunkScratch = struct {
    zn: metal.Buffer, // [TT, 256]
    ab: metal.Buffer, // [TT, 512]
    ab_g: metal.Buffer, // [TT, 512]
    c_buf: metal.Buffer, // [TT, 256]
    g_buf: metal.Buffer, // [TT, 256]
    tr_up: metal.Buffer, // [TT, 2048]
    tr_mid: metal.Buffer, // [TT, 1024]

    fn init(eng: *gpu.Engine, T: u32) !TrunkScratch {
        const tt: usize = @as(usize, T) * T;
        const zn = try eng.allocF32(tt * d_pair);
        errdefer zn.deinit();
        const ab = try eng.allocF32(tt * 2 * d_pair);
        errdefer ab.deinit();
        const ab_g = try eng.allocF32(tt * 2 * d_pair);
        errdefer ab_g.deinit();
        const c_buf = try eng.allocF32(tt * d_pair);
        errdefer c_buf.deinit();
        const g_buf = try eng.allocF32(tt * d_pair);
        errdefer g_buf.deinit();
        const tr_up = try eng.allocF32(tt * 8 * d_pair);
        errdefer tr_up.deinit();
        const tr_mid = try eng.allocF32(tt * 4 * d_pair);
        return .{ .zn = zn, .ab = ab, .ab_g = ab_g, .c_buf = c_buf, .g_buf = g_buf, .tr_up = tr_up, .tr_mid = tr_mid };
    }

    fn deinit(self: TrunkScratch) void {
        self.zn.deinit();
        self.ab.deinit();
        self.ab_g.deinit();
        self.c_buf.deinit();
        self.g_buf.deinit();
        self.tr_up.deinit();
        self.tr_mid.deinit();
    }
};

fn runTriMul(eng: *const gpu.Engine, enc: *const metal.Encoder, tm: TriMul, z: metal.Buffer, T: u32, sc: *const TrunkScratch) void {
    const tt = T * T;
    tm.norm_start.forward(eng, enc, z, sc.zn, tt, d_pair);
    eng.linear(enc, sc.zn, tm.proj_sig, sc.ab, tt);
    eng.linear(enc, sc.zn, tm.proj_gate_ab, sc.ab_g, tt);
    eng.sigmoidMul(enc, sc.ab_g, sc.ab, sc.ab, tt * 2 * d_pair);
    eng.triMulPacked(enc, sc.ab, sc.c_buf, T, d_pair, tm.outgoing);
    tm.norm_mix.forward(eng, enc, sc.c_buf, sc.c_buf, tt, d_pair);
    eng.linear(enc, sc.c_buf, tm.proj_emit, sc.ab, tt);
    eng.linear(enc, sc.zn, tm.proj_gate, sc.g_buf, tt);
    eng.sigmoidMulAdd(enc, z, sc.g_buf, sc.ab, tt * d_pair);
}

fn runTrunkBlock(eng: *const gpu.Engine, enc: *const metal.Encoder, blk: TrunkBlock, z: metal.Buffer, T: u32, sc: *const TrunkScratch) void {
    const tt = T * T;
    runTriMul(eng, enc, blk.tri_out, z, T, sc);
    runTriMul(eng, enc, blk.tri_in, z, T, sc);
    blk.trans.norm.forward(eng, enc, z, sc.zn, tt, d_pair);
    eng.linear(enc, sc.zn, blk.trans.w12, sc.tr_up, tt);
    eng.swigluSplit(enc, sc.tr_up, sc.tr_mid, tt, 4 * d_pair);
    eng.gemmNT(enc, sc.tr_mid, blk.trans.w3.w, null, z, tt, d_pair, 4 * d_pair, true);
}

// ============================================================================
// Diffusion Sub-modules (TransitionLayer, AdaLN, TokenBlock)
// ============================================================================

const TransitionLayer = struct {
    norm: LayerNormParams,
    a_proj: gpu.Linear,
    b_proj: gpu.Linear,
    out_proj: gpu.Linear,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !TransitionLayer {
        var buf: [256]u8 = undefined;
        const norm = try LayerNormParams.load(eng, store, try std.fmt.bufPrint(&buf, "{s}.norm", .{prefix}));
        errdefer norm.deinit();
        const ap = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.a_proj", .{prefix}), false, bf16);
        errdefer ap.deinit();
        const bp = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.b_proj", .{prefix}), false, bf16);
        errdefer bp.deinit();
        const op = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.out_proj", .{prefix}), false, bf16);
        return .{ .norm = norm, .a_proj = ap, .b_proj = bp, .out_proj = op };
    }

    fn deinit(self: TransitionLayer) void {
        self.norm.deinit();
        self.a_proj.deinit();
        self.b_proj.deinit();
        self.out_proj.deinit();
    }

    fn forwardAdd(self: TransitionLayer, eng: *const gpu.Engine, enc: *const metal.Encoder, x: metal.Buffer, rows: u32, h_buf: metal.Buffer, a_buf: metal.Buffer, b_buf: metal.Buffer) void {
        const C = self.a_proj.in_dim;
        const H = self.a_proj.out_dim;
        self.norm.forward(eng, enc, x, h_buf, rows, C);
        eng.linear(enc, h_buf, self.a_proj, a_buf, rows);
        eng.linear(enc, h_buf, self.b_proj, b_buf, rows);
        eng.siluMul(enc, a_buf, b_buf, a_buf, rows * H);
        eng.gemmNT(enc, a_buf, self.out_proj.w, null, x, rows, C, H, true);
    }
};

const Ef2AdaLN = struct {
    s_scale: metal.Buffer, // [768]
    s_gate: gpu.Linear, // [768, 768] + bias
    s_shift: gpu.Linear, // [768, 768]

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, bf16: bool) !Ef2AdaLN {
        var buf: [256]u8 = undefined;
        const ss = try eng.loadF32(store, try std.fmt.bufPrint(&buf, "{s}.s_scale", .{prefix}));
        errdefer ss.deinit();
        const sg = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.s_gate", .{prefix}), true, bf16);
        errdefer sg.deinit();
        const sh = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "{s}.s_shift", .{prefix}), false, bf16);
        return .{ .s_scale = ss, .s_gate = sg, .s_shift = sh };
    }

    fn deinit(self: Ef2AdaLN) void {
        self.s_scale.deinit();
        self.s_gate.deinit();
        self.s_shift.deinit();
    }

    fn forward(self: Ef2AdaLN, eng: *const gpu.Engine, enc: *const metal.Encoder, a: metal.Buffer, s: metal.Buffer, out: metal.Buffer, T: u32, tmp_a: metal.Buffer, tmp_s: metal.Buffer, tmp_g: metal.Buffer, tmp_sh: metal.Buffer) void {
        eng.layerNorm(enc, a, null, null, tmp_a, T, d_token, ln_eps);
        eng.layerNorm(enc, s, self.s_scale, null, tmp_s, T, d_token, ln_eps);
        eng.linear(enc, tmp_s, self.s_gate, tmp_g, T);
        eng.linear(enc, tmp_s, self.s_shift, tmp_sh, T);
        eng.sigmoidFma(enc, tmp_g, tmp_a, tmp_sh, out, T * d_token);
    }
};

const TokenBlock = struct {
    attn_adaln: Ef2AdaLN,
    pair_norm: LayerNormParams,
    pair_bias_proj: gpu.Linear, // [16, 256]
    q_proj: gpu.Linear, // [768, 768] + bias
    k_proj: gpu.Linear, // [768, 768] (split from kv_proj)
    v_proj: gpu.Linear, // [768, 768] (split from kv_proj)
    g_proj: gpu.Linear, // [768, 768]
    out_proj: gpu.Linear, // [768, 768]
    attn_out_gate: gpu.Linear, // [768, 768] + bias

    tr_adaln: Ef2AdaLN,
    lin_swish: gpu.Linear, // [3072, 768]
    lin_out: gpu.Linear, // [768, 1536]
    tr_out_gate: gpu.Linear, // [768, 768] + bias

    fn load(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, b: usize, bf16: bool) !TokenBlock {
        var buf: [256]u8 = undefined;
        const attn_adaln = try Ef2AdaLN.load(eng, store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.attn_blocks.{d}.adaln", .{b}), bf16);
        errdefer attn_adaln.deinit();
        const pn = try LayerNormParams.load(eng, store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.attn_blocks.{d}.pair_norm", .{b}));
        errdefer pn.deinit();
        const pbp = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.attn_blocks.{d}.pair_bias_proj", .{b}), false, bf16);
        errdefer pbp.deinit();
        const qp = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.attn_blocks.{d}.q_proj", .{b}), true, bf16);
        errdefer qp.deinit();

        const kv_name = try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.attn_blocks.{d}.kv_proj.weight", .{b});
        const kv_info = store.get(kv_name) orelse return error.MissingTensor;
        const kv_raw = try allocator.alloc(f32, kv_info.numel());
        defer allocator.free(kv_raw);
        try store.copyAsF32(kv_name, kv_raw);
        const half_kv = @as(usize, d_token) * d_token;
        const kp = try eng.createLinearFromF32(kv_raw[0..half_kv], d_token, d_token, null, bf16);
        errdefer kp.deinit();
        const vp = try eng.createLinearFromF32(kv_raw[half_kv .. 2 * half_kv], d_token, d_token, null, bf16);
        errdefer vp.deinit();

        const gp = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.attn_blocks.{d}.g_proj", .{b}), false, bf16);
        errdefer gp.deinit();
        const op = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.attn_blocks.{d}.out_proj", .{b}), false, bf16);
        errdefer op.deinit();
        const aog = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.attn_blocks.{d}.out_gate", .{b}), true, bf16);
        errdefer aog.deinit();

        const tr_adaln = try Ef2AdaLN.load(eng, store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.transition_blocks.{d}.adaln", .{b}), bf16);
        errdefer tr_adaln.deinit();
        const ls = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.transition_blocks.{d}.lin_swish", .{b}), false, bf16);
        errdefer ls.deinit();
        const lo = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.transition_blocks.{d}.lin_out", .{b}), false, bf16);
        errdefer lo.deinit();
        const tog = try eng.loadLinear(store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.token_transformer.transition_blocks.{d}.output_gate", .{b}), true, bf16);

        return .{
            .attn_adaln = attn_adaln,
            .pair_norm = pn,
            .pair_bias_proj = pbp,
            .q_proj = qp,
            .k_proj = kp,
            .v_proj = vp,
            .g_proj = gp,
            .out_proj = op,
            .attn_out_gate = aog,
            .tr_adaln = tr_adaln,
            .lin_swish = ls,
            .lin_out = lo,
            .tr_out_gate = tog,
        };
    }

    fn deinit(self: TokenBlock) void {
        self.attn_adaln.deinit();
        self.pair_norm.deinit();
        self.pair_bias_proj.deinit();
        self.q_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.g_proj.deinit();
        self.out_proj.deinit();
        self.attn_out_gate.deinit();
        self.tr_adaln.deinit();
        self.lin_swish.deinit();
        self.lin_out.deinit();
        self.tr_out_gate.deinit();
    }
};

// ============================================================================
// Input Featurization (Protein, Multimer, DNA, RNA, SMILES/CCD Ligands)
// ============================================================================

pub const Ef2Input = struct {
    allocator: Allocator,
    n_tokens: u32,
    n_atoms: u32, // padded to multiple of 32
    n_atoms_real: u32,
    protein_chains: [][]const u8, // owned slice of borrowed slices
    token_to_prot_idx: []i32, // [T]: index into concatenated protein tokens, or -1
    atom_records: []boltz2.AtomRecord, // [n_atoms_real]
    asym_id: []u32, // [T]
    distogram_atom_idx: []u32, // [T]
    atom_to_token: []u32, // [n_atoms]
    atom_mask_host: []f32, // [n_atoms]

    // GPU buffers
    atom_feats_buf: metal.Buffer, // [A, 389]
    atom_mask_buf: metal.Buffer, // [A]
    atom_rank_buf: metal.Buffer, // [A] u32
    atom_to_token_buf: metal.Buffer, // [A] u32
    atom_slot_buf: metal.Buffer, // [A] u32 (0..22 intra-token slot for pLDDT)
    cos_t: metal.Buffer, // [A, 16]
    sin_t: metal.Buffer, // [A, 16]
    pool_idx_buf: metal.Buffer, // [T, max_atoms_per_token] u32
    pool_w_buf: metal.Buffer, // [T, max_atoms_per_token] f32
    aa_tail_buf: metal.Buffer, // [T, 67] = [res_type_oh(33) | zeros(34)]
    rel_pos_feats_buf: metal.Buffer, // [T*T, 139]
    token_bonds_buf: metal.Buffer, // [T*T, 1]

    pub fn build(allocator: Allocator, eng: *gpu.Engine, chains: []const boltz2.ChainInput) !Ef2Input {
        var prot_list: std.ArrayList([]const u8) = .empty;
        errdefer prot_list.deinit(allocator);
        var tok_to_prot: std.ArrayList(i32) = .empty;
        errdefer tok_to_prot.deinit(allocator);
        var atom_recs: std.ArrayList(boltz2.AtomRecord) = .empty;
        errdefer atom_recs.deinit(allocator);

        var res_type_list: std.ArrayList(u32) = .empty;
        defer res_type_list.deinit(allocator);
        var res_idx_list: std.ArrayList(i32) = .empty;
        defer res_idx_list.deinit(allocator);
        var asym_list: std.ArrayList(u32) = .empty;
        errdefer asym_list.deinit(allocator);
        var entity_list: std.ArrayList(u32) = .empty;
        defer entity_list.deinit(allocator);
        var sym_list: std.ArrayList(u32) = .empty;
        defer sym_list.deinit(allocator);
        var rep_atom_list: std.ArrayList(u32) = .empty;
        errdefer rep_atom_list.deinit(allocator);

        // Per-atom temporary arrays
        var a_pos: std.ArrayList([3]f32) = .empty;
        defer a_pos.deinit(allocator);
        var a_chg: std.ArrayList(f32) = .empty;
        defer a_chg.deinit(allocator);
        var a_elem: std.ArrayList(u32) = .empty;
        defer a_elem.deinit(allocator);
        var a_chars: std.ArrayList([4]u32) = .empty;
        defer a_chars.deinit(allocator);
        var a_uid: std.ArrayList(u32) = .empty;
        defer a_uid.deinit(allocator);
        var a_tok: std.ArrayList(u32) = .empty;
        defer a_tok.deinit(allocator);

        var bond_pairs: std.ArrayList([2]u32) = .empty;
        defer bond_pairs.deinit(allocator);

        const encodeName = struct {
            fn enc(name: []const u8) [4]u32 {
                var out = [4]u32{ 0, 0, 0, 0 };
                for (0..4) |k| {
                    if (k < name.len and name[k] != ' ') {
                        out[k] = @as(u32, name[k]) - 32;
                    }
                }
                return out;
            }
        }.enc;

        const elemFromAtomName = struct {
            fn z(name: []const u8) u8 {
                if (name.len == 0) return 6;
                return switch (name[0]) {
                    'C' => 6,
                    'N' => 7,
                    'O' => 8,
                    'S' => 16,
                    'P' => 15,
                    else => 6,
                };
            }
        }.z;

        // Track entities for sym_id / entity_id
        const EntKey = struct { kind: u8, val: []const u8 };
        var ent_tags: std.ArrayList(EntKey) = .empty;
        defer ent_tags.deinit(allocator);
        var ent_counts: std.ArrayList(u32) = .empty;
        defer ent_counts.deinit(allocator);

        var prot_tok_cursor: i32 = 0;
        var tok_cursor: u32 = 0;

        for (chains, 0..) |ch, ci| {
            const chain_letter: u8 = if (ci < 26) @intCast('A' + ci) else @intCast('a' + (ci - 26) % 26);

            // Identify entity key (include chain kind so protein "A" != RNA "A" != DNA "A")
            const ent_kind: u8 = switch (ch) {
                .protein => 0,
                .dna => 1,
                .rna => 2,
                .ligand => 3,
            };
            const key_slice: []const u8 = switch (ch) {
                .protein => |s| s,
                .dna => |s| s,
                .rna => |s| s,
                .ligand => |l| l.comp_id,
            };
            var ent_id: u32 = 0;
            var sym_id: u32 = 0;
            var found_ent = false;
            for (ent_tags.items, 0..) |tag, ei| {
                if (tag.kind == ent_kind and std.mem.eql(u8, tag.val, key_slice)) {
                    ent_id = @intCast(ei);
                    sym_id = ent_counts.items[ei];
                    ent_counts.items[ei] += 1;
                    found_ent = true;
                    break;
                }
            }
            if (!found_ent) {
                ent_id = @intCast(ent_tags.items.len);
                sym_id = 0;
                try ent_tags.append(allocator, .{ .kind = ent_kind, .val = key_slice });
                try ent_counts.append(allocator, 1);
            }

            switch (ch) {
                .protein => |seq| {
                    try prot_list.append(allocator, seq);
                    const unk_atoms = [_][]const u8{ "N", "CA", "C", "O" };
                    for (seq, 0..) |c, ri| {
                        const tpl_opt = aa.lookup(c);
                        const aa_idx: usize = if (tpl_opt) |t| @intCast(t.restype_idx) else 20; // 0..19, 20=UNK
                        const res_type: u32 = if (aa_idx < 20) @intCast(aa_idx + 2) else 22;
                        const code3: [3]u8 = if (tpl_opt) |t| t.code3 else "UNK".*;
                        const n_at: usize = if (tpl_opt) |t| t.atoms.len else unk_atoms.len;
                        const first_atom: u32 = @intCast(a_pos.items.len);
                        var rep_atom: u32 = first_atom;
                        var has_cb = false;
                        for (0..n_at) |slot| {
                            const aname: []const u8 = if (tpl_opt) |t| t.atoms[slot].name else unk_atoms[slot];
                            if (std.mem.eql(u8, aname, "CB")) {
                                rep_atom = first_atom + @as(u32, @intCast(slot));
                                has_cb = true;
                            } else if (!has_cb and std.mem.eql(u8, aname, "CA")) {
                                rep_atom = first_atom + @as(u32, @intCast(slot));
                            }
                            const z_num = elemFromAtomName(aname);
                            try a_pos.append(allocator, ef2_const.protein_ref_pos[aa_idx][slot]);
                            try a_chg.append(allocator, ef2_const.protein_ref_charge[aa_idx][slot]);
                            try a_elem.append(allocator, z_num);
                            try a_chars.append(allocator, encodeName(aname));
                            try a_uid.append(allocator, tok_cursor);
                            try a_tok.append(allocator, tok_cursor);

                            var rec = boltz2.AtomRecord{
                                .is_het = false,
                                .element = z_num,
                                .atom_name = .{ ' ', ' ', ' ', ' ' },
                                .atom_name_len = @intCast(@min(aname.len, 4)),
                                .comp_id = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' },
                                .comp_id_len = 3,
                                .chain_id = chain_letter,
                                .entity_id = ent_id + 1,
                                .resseq = @intCast(ri + 1),
                            };
                            @memcpy(rec.atom_name[0..rec.atom_name_len], aname[0..rec.atom_name_len]);
                            @memcpy(rec.comp_id[0..3], code3[0..3]);
                            try atom_recs.append(allocator, rec);
                        }
                        try rep_atom_list.append(allocator, rep_atom);
                        try res_type_list.append(allocator, res_type);
                        try res_idx_list.append(allocator, @intCast(ri));
                        try asym_list.append(allocator, @intCast(ci));
                        try entity_list.append(allocator, ent_id);
                        try sym_list.append(allocator, sym_id);
                        try tok_to_prot.append(allocator, prot_tok_cursor);
                        prot_tok_cursor += 1;
                        tok_cursor += 1;
                    }
                },
                .dna, .rna => |seq| {
                    const is_dna = (ch == .dna);
                    for (seq, 0..) |c, ri| {
                        const base = if (is_dna) na.getDna(c) else na.getRna(c);
                        const tpl = base orelse (if (is_dna) na.getDna('A').? else na.getRna('A').?);
                        const res_type: u32 = if (is_dna) switch (std.ascii.toUpper(c)) {
                            'A' => 28,
                            'G' => 29,
                            'C' => 30,
                            'T' => 31,
                            else => 32,
                        } else switch (std.ascii.toUpper(c)) {
                            'A' => 23,
                            'G' => 24,
                            'C' => 25,
                            'U' => 26,
                            else => 27,
                        };
                        const first_atom: u32 = @intCast(a_pos.items.len);
                        var rep_atom: u32 = first_atom;
                        const want_rep: []const u8 = if (res_type == 23 or res_type == 24 or res_type == 28 or res_type == 29) "C4" else "C2";
                        for (tpl.atoms, 0..) |atom_info, slot| {
                            const aname = atom_info.name;
                            if (std.mem.eql(u8, aname, want_rep)) {
                                rep_atom = first_atom + @as(u32, @intCast(slot));
                            }
                            try a_pos.append(allocator, atom_info.pos);
                            try a_chg.append(allocator, atom_info.charge);
                            try a_elem.append(allocator, atom_info.element);
                            try a_chars.append(allocator, encodeName(aname));
                            try a_uid.append(allocator, tok_cursor);
                            try a_tok.append(allocator, tok_cursor);

                            var rec = boltz2.AtomRecord{
                                .is_het = false,
                                .element = atom_info.element,
                                .atom_name = .{ ' ', ' ', ' ', ' ' },
                                .atom_name_len = @intCast(@min(aname.len, 4)),
                                .comp_id = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' },
                                .comp_id_len = @intCast(@min(tpl.comp_id.len, 8)),
                                .chain_id = chain_letter,
                                .entity_id = ent_id + 1,
                                .resseq = @intCast(ri + 1),
                            };
                            @memcpy(rec.atom_name[0..rec.atom_name_len], aname[0..rec.atom_name_len]);
                            @memcpy(rec.comp_id[0..rec.comp_id_len], tpl.comp_id[0..rec.comp_id_len]);
                            try atom_recs.append(allocator, rec);
                        }
                        try rep_atom_list.append(allocator, rep_atom);
                        try res_type_list.append(allocator, res_type);
                        try res_idx_list.append(allocator, @intCast(ri));
                        try asym_list.append(allocator, @intCast(ci));
                        try entity_list.append(allocator, ent_id);
                        try sym_list.append(allocator, sym_id);
                        try tok_to_prot.append(allocator, -1);
                        tok_cursor += 1;
                    }
                },
                .ligand => |lig| {
                    const base_tok = tok_cursor;
                    for (lig.atoms, 0..) |la, ai| {
                        const aname = la.nameSlice();
                        const atom_idx: u32 = @intCast(a_pos.items.len);
                        try a_pos.append(allocator, la.pos);
                        try a_chg.append(allocator, la.charge);
                        try a_elem.append(allocator, la.element);
                        try a_chars.append(allocator, encodeName(aname));
                        try a_uid.append(allocator, base_tok);
                        try a_tok.append(allocator, tok_cursor);

                        var rec = boltz2.AtomRecord{
                            .is_het = true,
                            .element = la.element,
                            .atom_name = .{ ' ', ' ', ' ', ' ' },
                            .atom_name_len = @intCast(@min(aname.len, 4)),
                            .comp_id = .{ ' ', ' ', ' ', ' ', ' ', ' ', ' ', ' ' },
                            .comp_id_len = @intCast(@min(lig.comp_id.len, 8)),
                            .chain_id = chain_letter,
                            .entity_id = ent_id + 1,
                            .resseq = 1,
                        };
                        @memcpy(rec.atom_name[0..rec.atom_name_len], aname[0..rec.atom_name_len]);
                        @memcpy(rec.comp_id[0..rec.comp_id_len], lig.comp_id[0..rec.comp_id_len]);
                        try atom_recs.append(allocator, rec);

                        try rep_atom_list.append(allocator, atom_idx);
                        try res_type_list.append(allocator, 22); // MOL_NONPOLYMER -> UNK(22)
                        try res_idx_list.append(allocator, 0);
                        try asym_list.append(allocator, @intCast(ci));
                        try entity_list.append(allocator, ent_id);
                        try sym_list.append(allocator, sym_id);
                        try tok_to_prot.append(allocator, -1);
                        _ = ai;
                        tok_cursor += 1;
                    }
                    for (lig.bonds) |bd| {
                        try bond_pairs.append(allocator, .{ base_tok + bd.a1, base_tok + bd.a2 });
                    }
                },
            }
        }

        const T: u32 = tok_cursor;
        const A_real: u32 = @intCast(a_pos.items.len);
        const A: u32 = ((A_real + 31) / 32) * 32;

        const atom_to_token = try allocator.alloc(u32, A);
        errdefer allocator.free(atom_to_token);
        @memset(atom_to_token, 0);
        const atom_mask_host = try allocator.alloc(f32, A);
        errdefer allocator.free(atom_mask_host);
        @memset(atom_mask_host, 0.0);

        // GPU buffers
        const atom_feats_buf = try eng.allocF32(@as(usize, A) * atom_feat_dim);
        errdefer atom_feats_buf.deinit();
        const af = atom_feats_buf.slice(f32);
        @memset(af, 0.0);

        const atom_mask_buf = try eng.allocF32(A);
        errdefer atom_mask_buf.deinit();
        const atom_rank_buf = try eng.allocU32(A);
        errdefer atom_rank_buf.deinit();
        const atom_to_token_buf = try eng.allocU32(A);
        errdefer atom_to_token_buf.deinit();
        const atom_slot_buf = try eng.allocU32(A);
        errdefer atom_slot_buf.deinit();
        const cos_t = try eng.allocF32(@as(usize, A) * 16);
        errdefer cos_t.deinit();
        const sin_t = try eng.allocF32(@as(usize, A) * 16);
        errdefer sin_t.deinit();

        const am_s = atom_mask_buf.slice(f32);
        const ar_s = atom_rank_buf.slice(u32);
        const a2t_s = atom_to_token_buf.slice(u32);
        const slot_s = atom_slot_buf.slice(u32);
        @memset(am_s, 0.0);
        @memset(ar_s, 0);
        @memset(a2t_s, 0);
        @memset(slot_s, 0);

        const cos_s = cos_t.slice(f32);
        const sin_s = sin_t.slice(f32);
        @memset(cos_s, 0.0);
        @memset(sin_s, 0.0);

        const bf16Round = struct {
            fn f(v: f32) f32 {
                const bits: u32 = @bitCast(v);
                const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
                return @bitCast((bits +% rounding) & 0xFFFF0000);
            }
        }.f;

        var spatial_inv: [2]f32 = undefined;
        for (0..2) |k| spatial_inv[k] = 1.0 / std.math.pow(f32, 20.0, @as(f32, @floatFromInt(k)) / 2.0);
        var uid_inv: [10]f32 = undefined;
        for (0..10) |k| uid_inv[k] = 1.0 / std.math.pow(f32, 10000.0, @as(f32, @floatFromInt(k)) / 10.0);

        for (0..A) |ai| {
            const p: [3]f32 = if (ai < A_real) a_pos.items[ai] else .{ 0, 0, 0 };
            const uid_f: f32 = if (ai < A_real) @floatFromInt(a_uid.items[ai]) else 0.0;
            for (0..3) |axis| {
                for (0..2) |k| {
                    const ang = p[axis] * spatial_inv[k];
                    cos_s[ai * 16 + axis * 2 + k] = bf16Round(@cos(ang));
                    sin_s[ai * 16 + axis * 2 + k] = bf16Round(@sin(ang));
                }
            }
            for (0..10) |k| {
                const ang = uid_f * uid_inv[k];
                cos_s[ai * 16 + 6 + k] = bf16Round(@cos(ang));
                sin_s[ai * 16 + 6 + k] = bf16Round(@sin(ang));
            }
            if (ai < A_real) {
                atom_mask_host[ai] = 1.0;
                am_s[ai] = 1.0;
                ar_s[ai] = @intCast(ai);
                atom_to_token[ai] = a_tok.items[ai];
                a2t_s[ai] = a_tok.items[ai];

                const row = af[ai * atom_feat_dim .. (ai + 1) * atom_feat_dim];
                row[0] = p[0];
                row[1] = p[1];
                row[2] = p[2];
                row[3] = a_chg.items[ai];
                row[4] = 1.0;
                const el = a_elem.items[ai];
                if (el < 128) row[5 + el] = 1.0;
                const ch4 = a_chars.items[ai];
                for (0..4) |ci_char| {
                    if (ch4[ci_char] < 64) row[133 + ci_char * 64 + ch4[ci_char]] = 1.0;
                }
            }
        }

        // Intra-token atom slot (matches _compute_intra_token_idx)
        var cur_slot: u32 = 0;
        for (0..A) |ai| {
            if (ai > 0 and atom_to_token[ai] != atom_to_token[ai - 1]) cur_slot = 0;
            slot_s[ai] = @min(cur_slot, max_atoms_per_token - 1);
            cur_slot += 1;
        }

        // Pooling tables [T, max_atoms_per_token]
        const pool_idx_buf = try eng.allocU32(@as(usize, T) * max_atoms_per_token);
        errdefer pool_idx_buf.deinit();
        const pool_w_buf = try eng.allocF32(@as(usize, T) * max_atoms_per_token);
        errdefer pool_w_buf.deinit();
        const pi_s = pool_idx_buf.slice(u32);
        const pw_s = pool_w_buf.slice(f32);
        @memset(pi_s, 0);
        @memset(pw_s, 0.0);
        const tok_cnt = try allocator.alloc(u32, T);
        defer allocator.free(tok_cnt);
        @memset(tok_cnt, 0);
        for (0..A_real) |ai| {
            const t = atom_to_token[ai];
            const k = tok_cnt[t];
            if (k < max_atoms_per_token) {
                pi_s[@as(usize, t) * max_atoms_per_token + k] = @intCast(ai);
                tok_cnt[t] = k + 1;
            }
        }
        for (0..T) |t| {
            const c = tok_cnt[t];
            if (c > 0) {
                const w: f32 = 1.0 / @as(f32, @floatFromInt(c));
                for (0..c) |k| pw_s[t * max_atoms_per_token + k] = w;
            }
        }

        // aa_tail [T, 67] = [one_hot(res_type, 33) | zeros(34)]
        const aa_tail_buf = try eng.allocF32(@as(usize, T) * (2 * num_res_types + 1));
        errdefer aa_tail_buf.deinit();
        const tail_s = aa_tail_buf.slice(f32);
        @memset(tail_s, 0.0);
        for (0..T) |t| {
            const rt = res_type_list.items[t];
            if (rt < num_res_types) tail_s[t * (2 * num_res_types + 1) + rt] = 1.0;
        }

        // Relative position features [T*T, 139]
        const TT: usize = @as(usize, T) * T;
        const rel_pos_feats_buf = try eng.allocF32(TT * relpos_dim);
        errdefer rel_pos_feats_buf.deinit();
        const rp_s = rel_pos_feats_buf.slice(f32);
        @memset(rp_s, 0.0);
        const rb: i32 = 32;
        const cb: i32 = 2;
        const w_bin: usize = 66; // 2*32 + 2
        for (0..T) |i| {
            for (0..T) |j| {
                const same_chain = asym_list.items[i] == asym_list.items[j];
                const same_res = res_idx_list.items[i] == res_idx_list.items[j];
                const same_ent = entity_list.items[i] == entity_list.items[j];

                const d_res: usize = if (same_chain)
                    @intCast(std.math.clamp(res_idx_list.items[i] - res_idx_list.items[j] + rb, 0, 2 * rb))
                else
                    2 * rb + 1;
                const d_tok: usize = if (same_chain and same_res)
                    @intCast(std.math.clamp(@as(i32, @intCast(i)) - @as(i32, @intCast(j)) + rb, 0, 2 * rb))
                else
                    2 * rb + 1;
                const d_ch: usize = if (!same_ent)
                    2 * cb + 1
                else
                    @intCast(std.math.clamp(@as(i32, @intCast(sym_list.items[i])) - @as(i32, @intCast(sym_list.items[j])) + cb, 0, 2 * cb));

                const row = rp_s[(i * T + j) * relpos_dim .. (i * T + j + 1) * relpos_dim];
                row[d_res] = 1.0;
                row[w_bin + d_tok] = 1.0;
                if (same_ent) row[2 * w_bin] = 1.0;
                row[2 * w_bin + 1 + d_ch] = 1.0;
            }
        }

        // Token bonds [T*T, 1]
        const token_bonds_buf = try eng.allocF32(TT);
        errdefer token_bonds_buf.deinit();
        const tb_s = token_bonds_buf.slice(f32);
        @memset(tb_s, 0.0);
        for (bond_pairs.items) |bp| {
            tb_s[@as(usize, bp[0]) * T + bp[1]] = 1.0;
            tb_s[@as(usize, bp[1]) * T + bp[0]] = 1.0;
        }

        return .{
            .allocator = allocator,
            .n_tokens = T,
            .n_atoms = A,
            .n_atoms_real = A_real,
            .protein_chains = try prot_list.toOwnedSlice(allocator),
            .token_to_prot_idx = try tok_to_prot.toOwnedSlice(allocator),
            .atom_records = try atom_recs.toOwnedSlice(allocator),
            .asym_id = try asym_list.toOwnedSlice(allocator),
            .distogram_atom_idx = try rep_atom_list.toOwnedSlice(allocator),
            .atom_to_token = atom_to_token,
            .atom_mask_host = atom_mask_host,
            .atom_feats_buf = atom_feats_buf,
            .atom_mask_buf = atom_mask_buf,
            .atom_rank_buf = atom_rank_buf,
            .atom_to_token_buf = atom_to_token_buf,
            .atom_slot_buf = atom_slot_buf,
            .cos_t = cos_t,
            .sin_t = sin_t,
            .pool_idx_buf = pool_idx_buf,
            .pool_w_buf = pool_w_buf,
            .aa_tail_buf = aa_tail_buf,
            .rel_pos_feats_buf = rel_pos_feats_buf,
            .token_bonds_buf = token_bonds_buf,
        };
    }

    pub fn deinit(self: *Ef2Input) void {
        self.allocator.free(self.protein_chains);
        self.allocator.free(self.token_to_prot_idx);
        self.allocator.free(self.atom_records);
        self.allocator.free(self.asym_id);
        self.allocator.free(self.distogram_atom_idx);
        self.allocator.free(self.atom_to_token);
        self.allocator.free(self.atom_mask_host);
        self.atom_feats_buf.deinit();
        self.atom_mask_buf.deinit();
        self.atom_rank_buf.deinit();
        self.atom_to_token_buf.deinit();
        self.atom_slot_buf.deinit();
        self.cos_t.deinit();
        self.sin_t.deinit();
        self.pool_idx_buf.deinit();
        self.pool_w_buf.deinit();
        self.aa_tail_buf.deinit();
        self.rel_pos_feats_buf.deinit();
        self.token_bonds_buf.deinit();
        self.* = undefined;
    }
};

// ============================================================================
// ESMFold2 Model
// ============================================================================

pub const ConfidenceResult = struct {
    allocator: Allocator,
    plddt_atom: []f32, // [n_atoms_real] in [0, 100]
    pae: []f32, // [T*T]
    mean_plddt: f32, // [0, 100]
    ptm: f32,
    iptm: f32,
    ipsae: f32 = 0.0,
    pdockq: f32 = 0.0,
    pdockq2: f32 = 0.0,
    lis: f32 = 0.0,

    pub fn deinit(self: *ConfidenceResult) void {
        self.allocator.free(self.plddt_atom);
        self.allocator.free(self.pae);
        self.* = undefined;
    }
};

pub const TrunkOutput = struct {
    lm_z: metal.Buffer, // [T*T, 256] (retained for oracle check)
    s_inputs: metal.Buffer, // [T, 451]
    rel_pos: metal.Buffer, // [T*T, 256]
    z_init: metal.Buffer, // [T*T, 256]
    z_trunk: metal.Buffer, // [T*T, 256]

    pub fn deinit(self: *TrunkOutput) void {
        self.lm_z.deinit();
        self.s_inputs.deinit();
        self.rel_pos.deinit();
        self.z_init.deinit();
        self.z_trunk.deinit();
        self.* = undefined;
    }
};

pub const DiffusionPrep = struct {
    allocator: Allocator,
    c0_diff: metal.Buffer, // [A, 128]
    s_base: metal.Buffer, // [T, 768]
    pair_biases: [token_n_blocks]metal.Buffer, // each [T*T, 16]

    pub fn deinit(self: *DiffusionPrep) void {
        self.c0_diff.deinit();
        self.s_base.deinit();
        for (self.pair_biases) |b| b.deinit();
        self.* = undefined;
    }
};

pub const Model = struct {
    allocator: Allocator,

    // 1. Language Model Shim
    lm_mix: [lm_layers]f32, // softmax(base_z_combine)
    lm_norm: LayerNormParams,
    lm_proj: gpu.Linear, // [256, 2560]
    lm_down: gpu.Linear, // [256, 256] + bias
    lm_mlp0: gpu.Linear, // [256, 512] + bias
    lm_mlp2: gpu.Linear, // [256, 256] + bias
    lm_pair_norm: LayerNormParams,

    // 2. InputsEmbedder
    ie_atom_lin: gpu.Linear, // [128, 389]
    ie_atom_norm: LayerNormParams,
    ie_blocks: [atom_n_blocks]SwaAtomBlock,
    ie_to_token: gpu.Linear, // [384, 128]

    // 3. Trunk
    z_init_1: gpu.Linear, // [256, 451]
    z_init_2: gpu.Linear, // [256, 451]
    rel_pos_embed: gpu.Linear, // [256, 139]
    token_bonds_lin: gpu.Linear, // [256, 1]
    loop_norm: LayerNormParams,
    loop_proj: gpu.Linear, // [256, 256]
    trunk_blocks: [trunk_n_layers]TrunkBlock,

    // 4. Diffusion Module
    diff_z_in_norm: LayerNormParams, // 512
    diff_z_proj: gpu.Linear, // [256, 512]
    diff_z_trans: [2]TransitionLayer,
    diff_s_in_norm: LayerNormParams, // 451
    diff_s_proj: gpu.Linear, // [768, 451]
    diff_fourier_w: [fourier_dim]f32,
    diff_fourier_b: [fourier_dim]f32,
    diff_noise_norm: LayerNormParams, // 256
    diff_noise_proj: gpu.Linear, // [768, 256]
    diff_s_trans: [2]TransitionLayer,
    diff_s_step_norm: LayerNormParams, // 768
    diff_s_to_token: gpu.Linear, // [768, 768]
    diff_enc_atom_lin: gpu.Linear, // [128, 389]
    diff_enc_atom_norm: LayerNormParams,
    diff_enc_coords_lin: gpu.Linear, // [128, 6]
    diff_enc_blocks: [atom_n_blocks]SwaAtomBlock,
    diff_enc_to_token: gpu.Linear, // [768, 128]
    diff_token_blocks: [token_n_blocks]TokenBlock,
    diff_token_norm: LayerNormParams, // 768
    diff_dec_t2a: gpu.Linear, // [128, 768]
    diff_dec_blocks: [atom_n_blocks]SwaAtomBlock,
    diff_dec_norm: LayerNormParams, // 128
    diff_dec_out: gpu.Linear, // [3, 128]

    // 5. Confidence Head
    conf_s_in_norm: LayerNormParams, // 451
    conf_z_norm: LayerNormParams, // 256
    conf_s_to_z: gpu.Linear, // [256, 451]
    conf_s_to_z_t: gpu.Linear, // [256, 451]
    conf_s_to_z_p1: gpu.Linear, // [256, 451]
    conf_s_to_z_p2: gpu.Linear, // [256, 451]
    conf_s_to_z_pout: gpu.Linear, // [256, 256]
    conf_boundaries: [127]f32,
    conf_dist_embed: metal.Buffer, // [128, 256]
    conf_blocks: [conf_n_layers]TrunkBlock,
    conf_pool_attn: gpu.Linear, // [1, 256]
    conf_pool_out: gpu.Linear, // [384, 256]
    conf_plddt_ln: LayerNormParams, // 384
    conf_plddt_w: metal.Buffer, // [23, 384, 50]
    conf_pae_head: gpu.Linear, // [64, 256]

    pub fn load(allocator: Allocator, eng: *gpu.Engine, path: []const u8, bf16: bool) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();
        eng.beginWeightCacheStore(&store, bf16);
        errdefer eng.abortWeightCache();

        var m: Model = undefined;
        m.allocator = allocator;

        // 1. LM shim
        var raw_mix: [lm_layers]f32 = undefined;
        try store.copyAsF32("language_model.base_z_combine", &raw_mix);
        var mx: f32 = -std.math.inf(f32);
        for (raw_mix) |v| mx = @max(mx, v);
        var sm: f32 = 0.0;
        for (raw_mix, 0..) |v, i| {
            m.lm_mix[i] = @exp(v - mx);
            sm += m.lm_mix[i];
        }
        for (&m.lm_mix) |*v| v.* /= sm;

        m.lm_norm = try LayerNormParams.load(eng, &store, "language_model.base_z_linear.0");
        m.lm_proj = try eng.loadLinear(&store, "language_model.base_z_linear.1", false, bf16);
        m.lm_down = try eng.loadLinear(&store, "language_model.base_z_mlp.0.downproject", true, bf16);
        m.lm_mlp0 = try eng.loadLinear(&store, "language_model.base_z_mlp.0.output_mlp.0", true, bf16);
        m.lm_mlp2 = try eng.loadLinear(&store, "language_model.base_z_mlp.0.output_mlp.2", true, bf16);
        m.lm_pair_norm = try LayerNormParams.load(eng, &store, "language_model.base_z_mlp.1");

        // 2. InputsEmbedder
        m.ie_atom_lin = try eng.loadLinear(&store, "inputs_embedder.atom_attention_encoder.atom_linear", false, bf16);
        m.ie_atom_norm = try LayerNormParams.load(eng, &store, "inputs_embedder.atom_attention_encoder.atom_norm");
        var buf: [256]u8 = undefined;
        for (0..atom_n_blocks) |b| {
            m.ie_blocks[b] = try SwaAtomBlock.load(eng, &store, try std.fmt.bufPrint(&buf, "inputs_embedder.atom_attention_encoder.atom_transformer.blocks.{d}", .{b}), bf16);
        }
        m.ie_to_token = try eng.loadLinear(&store, "inputs_embedder.atom_attention_encoder.atom_to_token_linear", false, bf16);

        // 3. Trunk
        m.z_init_1 = try eng.loadLinear(&store, "z_init_1", false, bf16);
        m.z_init_2 = try eng.loadLinear(&store, "z_init_2", false, bf16);
        m.rel_pos_embed = try eng.loadLinear(&store, "rel_pos.embed", false, bf16);
        m.token_bonds_lin = try eng.loadLinear(&store, "token_bonds", false, bf16);
        m.loop_norm = try LayerNormParams.load(eng, &store, "pair_loop_proj.0");
        m.loop_proj = try eng.loadLinear(&store, "pair_loop_proj.1", false, bf16);
        for (0..trunk_n_layers) |b| {
            m.trunk_blocks[b] = try TrunkBlock.load(allocator, eng, &store, try std.fmt.bufPrint(&buf, "folding_trunk.blocks.{d}", .{b}), bf16);
        }

        // 4. Diffusion
        m.diff_z_in_norm = try LayerNormParams.load(eng, &store, "structure_head.diffusion_module.conditioning.z_input_norm");
        m.diff_z_proj = try eng.loadLinear(&store, "structure_head.diffusion_module.conditioning.z_proj", false, bf16);
        for (0..2) |l| {
            m.diff_z_trans[l] = try TransitionLayer.load(eng, &store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.conditioning.z_transitions.{d}", .{l}), bf16);
        }
        m.diff_s_in_norm = try LayerNormParams.load(eng, &store, "structure_head.diffusion_module.conditioning.s_input_norm");
        m.diff_s_proj = try eng.loadLinear(&store, "structure_head.diffusion_module.conditioning.s_proj", false, bf16);
        try store.copyAsF32("structure_head.diffusion_module.conditioning.fourier.w", &m.diff_fourier_w);
        try store.copyAsF32("structure_head.diffusion_module.conditioning.fourier.b", &m.diff_fourier_b);
        m.diff_noise_norm = try LayerNormParams.load(eng, &store, "structure_head.diffusion_module.conditioning.noise_norm");
        m.diff_noise_proj = try eng.loadLinear(&store, "structure_head.diffusion_module.conditioning.noise_proj", false, bf16);
        for (0..2) |l| {
            m.diff_s_trans[l] = try TransitionLayer.load(eng, &store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.conditioning.s_transitions.{d}", .{l}), bf16);
        }
        m.diff_s_step_norm = try LayerNormParams.load(eng, &store, "structure_head.diffusion_module.s_step_norm");
        m.diff_s_to_token = try eng.loadLinear(&store, "structure_head.diffusion_module.s_to_token", false, bf16);

        m.diff_enc_atom_lin = try eng.loadLinear(&store, "structure_head.diffusion_module.atom_encoder.atom_linear", false, bf16);
        m.diff_enc_atom_norm = try LayerNormParams.load(eng, &store, "structure_head.diffusion_module.atom_encoder.atom_norm");
        m.diff_enc_coords_lin = try eng.loadLinear(&store, "structure_head.diffusion_module.atom_encoder.coords_linear", false, bf16);
        for (0..atom_n_blocks) |b| {
            m.diff_enc_blocks[b] = try SwaAtomBlock.load(eng, &store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.atom_encoder.atom_transformer.blocks.{d}", .{b}), bf16);
        }
        m.diff_enc_to_token = try eng.loadLinear(&store, "structure_head.diffusion_module.atom_encoder.atom_to_token_linear", false, bf16);

        for (0..token_n_blocks) |b| {
            m.diff_token_blocks[b] = try TokenBlock.load(allocator, eng, &store, b, bf16);
        }
        m.diff_token_norm = try LayerNormParams.load(eng, &store, "structure_head.diffusion_module.token_norm");

        m.diff_dec_t2a = try eng.loadLinear(&store, "structure_head.diffusion_module.atom_decoder.token_to_atom_linear", false, bf16);
        for (0..atom_n_blocks) |b| {
            m.diff_dec_blocks[b] = try SwaAtomBlock.load(eng, &store, try std.fmt.bufPrint(&buf, "structure_head.diffusion_module.atom_decoder.atom_transformer.blocks.{d}", .{b}), bf16);
        }
        m.diff_dec_norm = try LayerNormParams.load(eng, &store, "structure_head.diffusion_module.atom_decoder.norm");
        m.diff_dec_out = try eng.loadLinear(&store, "structure_head.diffusion_module.atom_decoder.output_linear", false, bf16);

        // 5. Confidence Head
        m.conf_s_in_norm = try LayerNormParams.load(eng, &store, "confidence_head.s_inputs_norm");
        m.conf_z_norm = try LayerNormParams.load(eng, &store, "confidence_head.z_norm");
        m.conf_s_to_z = try eng.loadLinear(&store, "confidence_head.s_to_z", false, false);
        m.conf_s_to_z_t = try eng.loadLinear(&store, "confidence_head.s_to_z_transpose", false, false);
        m.conf_s_to_z_p1 = try eng.loadLinear(&store, "confidence_head.s_to_z_prod_in1", false, false);
        m.conf_s_to_z_p2 = try eng.loadLinear(&store, "confidence_head.s_to_z_prod_in2", false, false);
        m.conf_s_to_z_pout = try eng.loadLinear(&store, "confidence_head.s_to_z_prod_out", false, false);
        try store.copyAsF32("confidence_head.boundaries", &m.conf_boundaries);
        m.conf_dist_embed = try eng.loadF32(&store, "confidence_head.dist_bin_pairwise_embed.weight");
        for (0..conf_n_layers) |b| {
            m.conf_blocks[b] = try TrunkBlock.load(allocator, eng, &store, try std.fmt.bufPrint(&buf, "confidence_head.folding_trunk.blocks.{d}", .{b}), bf16);
        }
        m.conf_pool_attn = try eng.loadLinear(&store, "confidence_head.row_attention_pooling.attn_proj", false, false);
        m.conf_pool_out = try eng.loadLinear(&store, "confidence_head.row_attention_pooling.out_proj", false, false);
        m.conf_plddt_ln = try LayerNormParams.load(eng, &store, "confidence_head.plddt_ln");
        m.conf_plddt_w = try eng.loadF32(&store, "confidence_head.plddt_weight");
        m.conf_pae_head = try eng.loadLinear(&store, "confidence_head.pae_head", false, false);

        eng.endWeightCache();
        return m;
    }

    pub fn deinit(self: *Model) void {
        self.lm_norm.deinit();
        self.lm_proj.deinit();
        self.lm_down.deinit();
        self.lm_mlp0.deinit();
        self.lm_mlp2.deinit();
        self.lm_pair_norm.deinit();
        self.ie_atom_lin.deinit();
        self.ie_atom_norm.deinit();
        for (self.ie_blocks) |b| b.deinit();
        self.ie_to_token.deinit();
        self.z_init_1.deinit();
        self.z_init_2.deinit();
        self.rel_pos_embed.deinit();
        self.token_bonds_lin.deinit();
        self.loop_norm.deinit();
        self.loop_proj.deinit();
        for (self.trunk_blocks) |b| b.deinit();
        self.diff_z_in_norm.deinit();
        self.diff_z_proj.deinit();
        for (self.diff_z_trans) |t| t.deinit();
        self.diff_s_in_norm.deinit();
        self.diff_s_proj.deinit();
        self.diff_noise_norm.deinit();
        self.diff_noise_proj.deinit();
        for (self.diff_s_trans) |t| t.deinit();
        self.diff_s_step_norm.deinit();
        self.diff_s_to_token.deinit();
        self.diff_enc_atom_lin.deinit();
        self.diff_enc_atom_norm.deinit();
        self.diff_enc_coords_lin.deinit();
        for (self.diff_enc_blocks) |b| b.deinit();
        self.diff_enc_to_token.deinit();
        for (self.diff_token_blocks) |b| b.deinit();
        self.diff_token_norm.deinit();
        self.diff_dec_t2a.deinit();
        for (self.diff_dec_blocks) |b| b.deinit();
        self.diff_dec_norm.deinit();
        self.diff_dec_out.deinit();
        self.conf_s_in_norm.deinit();
        self.conf_z_norm.deinit();
        self.conf_s_to_z.deinit();
        self.conf_s_to_z_t.deinit();
        self.conf_s_to_z_p1.deinit();
        self.conf_s_to_z_p2.deinit();
        self.conf_s_to_z_pout.deinit();
        self.conf_dist_embed.deinit();
        for (self.conf_blocks) |b| b.deinit();
        self.conf_pool_attn.deinit();
        self.conf_pool_out.deinit();
        self.conf_plddt_ln.deinit();
        self.conf_plddt_w.deinit();
        self.conf_pae_head.deinit();
        self.* = undefined;
    }

    /// Run ESMC-6B + LanguageModelShim + InputsEmbedder + FoldingTrunk (`recycles + 1` passes).
    pub fn runTrunk(
        self: *const Model,
        eng: *gpu.Engine,
        esmc_model: *const esmc_mod.Model,
        inp: *const Ef2Input,
        recycles: u32,
    ) !TrunkOutput {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const T = inp.n_tokens;
        const TT = T * T;
        const A = inp.n_atoms;

        // 1. ESMC-6B per unique protein chain -> project & mix into s_lm [T, 256]
        const s_lm_buf = try eng.allocF32(@as(usize, T) * d_pair);
        defer s_lm_buf.deinit();
        const s_lm_host = s_lm_buf.slice(f32);
        @memset(s_lm_host, 0.0);

        // Compute zero-state token vector (for non-protein tokens: LN(0) = bias -> lm_proj)
        const zero_in = try eng.allocF32(d_lm);
        defer zero_in.deinit();
        @memset(zero_in.slice(f32), 0.0);
        const zero_ln = try eng.allocF32(d_lm);
        defer zero_ln.deinit();
        const zero_proj = try eng.allocF32(d_pair);
        defer zero_proj.deinit();
        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            self.lm_norm.forward(eng, &enc, zero_in, zero_ln, 1, d_lm);
            eng.linear(&enc, zero_ln, self.lm_proj, zero_proj, 1);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }
        const zp = zero_proj.slice(f32);

        // Embed protein chains (deduplicating identical sequences)
        var total_prot: usize = 0;
        for (inp.protein_chains) |s| total_prot += s.len;
        const prot_s_lm = try self.allocator.alloc(f32, total_prot * d_pair);
        defer self.allocator.free(prot_s_lm);

        if (total_prot > 0) {
            var p_off: usize = 0;
            for (inp.protein_chains, 0..) |seq, ci| {
                var reused = false;
                var prev_off: usize = 0;
                for (inp.protein_chains[0..ci]) |prev| {
                    if (std.mem.eql(u8, prev, seq)) {
                        @memcpy(prot_s_lm[p_off * d_pair ..][0 .. seq.len * d_pair], prot_s_lm[prev_off * d_pair ..][0 .. seq.len * d_pair]);
                        reused = true;
                        break;
                    }
                    prev_off += prev.len;
                }
                if (!reused) {
                    const hs = try esmc_model.embedSequenceWithEmbed(self.allocator, eng, seq);
                    defer self.allocator.free(hs);
                    // Project each layer k (0..80) on GPU and accumulate mix[k] * proj(LN(hs[:, k, :]))
                    const Lc: u32 = @intCast(seq.len);
                    const layer_in = try eng.allocF32(@as(usize, Lc) * d_lm);
                    defer layer_in.deinit();
                    const layer_ln = try eng.allocF32(@as(usize, Lc) * d_lm);
                    defer layer_ln.deinit();
                    const layer_pr = try eng.allocF32(@as(usize, Lc) * d_pair);
                    defer layer_pr.deinit();
                    const acc_buf = try eng.allocF32(@as(usize, Lc) * d_pair);
                    defer acc_buf.deinit();
                    @memset(acc_buf.slice(f32), 0.0);

                    for (0..lm_layers) |k| {
                        const li_s = layer_in.slice(f32);
                        for (0..seq.len) |pos| {
                            @memcpy(li_s[pos * d_lm ..][0..d_lm], hs[(pos * lm_layers + k) * d_lm ..][0..d_lm]);
                        }
                        const cb = try eng.dev.commandBuffer(&eng.diag);
                        const enc = try cb.encoder(&eng.diag);
                        self.lm_norm.forward(eng, &enc, layer_in, layer_ln, Lc, d_lm);
                        eng.linear(&enc, layer_ln, self.lm_proj, layer_pr, Lc);
                        eng.addScaled(&enc, acc_buf, layer_pr, Lc * d_pair, self.lm_mix[k]);
                        enc.end();
                        cb.commit();
                        try cb.wait(&eng.diag);
                    }
                    @memcpy(prot_s_lm[p_off * d_pair ..][0 .. seq.len * d_pair], acc_buf.slice(f32)[0 .. seq.len * d_pair]);
                }
                p_off += seq.len;
            }
        }

        const s_lm_host_fill = s_lm_buf.slice(f32);
        for (0..T) |t| {
            const pi = inp.token_to_prot_idx[t];
            if (pi >= 0) {
                @memcpy(s_lm_host_fill[t * d_pair ..][0..d_pair], prot_s_lm[@as(usize, @intCast(pi)) * d_pair ..][0..d_pair]);
            } else {
                @memcpy(s_lm_host_fill[t * d_pair ..][0..d_pair], zp[0..d_pair]);
            }
        }

        // SingleToPair -> lm_z [T*T, 256]
        const lm_z = try eng.allocF32(@as(usize, TT) * d_pair);
        errdefer lm_z.deinit();
        const s_lm_down = try eng.allocF32(@as(usize, T) * d_pair);
        defer s_lm_down.deinit();
        const pair_join = try eng.allocF32(@as(usize, TT) * 2 * d_pair);
        defer pair_join.deinit();
        const pair_hid = try eng.allocF32(@as(usize, TT) * d_pair);
        defer pair_hid.deinit();
        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.linear(&enc, s_lm_buf, self.lm_down, s_lm_down, T);
            eng.ef2PairJoin(&enc, s_lm_down, pair_join, T, d_pair);
            eng.linear(&enc, pair_join, self.lm_mlp0, pair_hid, TT);
            eng.geluInplace(&enc, pair_hid, TT * d_pair);
            eng.linear(&enc, pair_hid, self.lm_mlp2, lm_z, TT);
            self.lm_pair_norm.forward(eng, &enc, lm_z, lm_z, TT, d_pair);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // 2. InputsEmbedder -> s_inputs [T, 451]
        const s_inputs = try eng.allocF32(@as(usize, T) * d_inputs);
        errdefer s_inputs.deinit();
        {
            const c0 = try eng.allocF32(@as(usize, A) * d_atom);
            defer c0.deinit();
            const q = try eng.allocF32(@as(usize, A) * d_atom);
            defer q.deinit();
            const q_tok = try eng.allocF32(@as(usize, A) * d_single);
            defer q_tok.deinit();
            const a_pool = try eng.allocF32(@as(usize, T) * d_single);
            defer a_pool.deinit();
            const swa_sc = try SwaScratch.init(eng, A);
            defer swa_sc.deinit();

            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.linear(&enc, inp.atom_feats_buf, self.ie_atom_lin, c0, A);
            self.ie_atom_norm.forward(eng, &enc, c0, c0, A, d_atom);
            eng.copyCols(&enc, c0, q, A, d_atom, d_atom, 0, d_atom, 0);
            runSwaStack(eng, &enc, &self.ie_blocks, q, c0, inp.cos_t, inp.sin_t, inp.atom_mask_buf, inp.atom_rank_buf, A, &swa_sc);
            eng.linear(&enc, q, self.ie_to_token, q_tok, A);
            eng.reluInplace(&enc, q_tok, A * d_single);
            eng.poolTokens(&enc, q_tok, inp.pool_idx_buf, inp.pool_w_buf, a_pool, T, max_atoms_per_token, d_single);
            eng.copyCols(&enc, a_pool, s_inputs, T, d_single, d_single, 0, d_inputs, 0);
            eng.copyCols(&enc, inp.aa_tail_buf, s_inputs, T, 2 * num_res_types + 1, 2 * num_res_types + 1, 0, d_inputs, d_single);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // 3. z_init = z_init_1[i] + z_init_2[j] + rel_pos + token_bonds + lm_z
        const rel_pos = try eng.allocF32(@as(usize, TT) * d_pair);
        errdefer rel_pos.deinit();
        const z_init = try eng.allocF32(@as(usize, TT) * d_pair);
        errdefer z_init.deinit();
        const z_trunk = try eng.allocF32(@as(usize, TT) * d_pair);
        errdefer z_trunk.deinit();
        @memset(z_trunk.slice(f32), 0.0);

        {
            const zi1 = try eng.allocF32(@as(usize, T) * d_pair);
            defer zi1.deinit();
            const zi2 = try eng.allocF32(@as(usize, T) * d_pair);
            defer zi2.deinit();
            @memset(z_init.slice(f32), 0.0);

            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.linear(&enc, s_inputs, self.z_init_1, zi1, T);
            eng.linear(&enc, s_inputs, self.z_init_2, zi2, T);
            eng.pairOuterAddPair(&enc, z_init, zi1, zi2, T, d_pair);
            eng.linear(&enc, inp.rel_pos_feats_buf, self.rel_pos_embed, rel_pos, TT);
            eng.addScaled(&enc, z_init, rel_pos, TT * d_pair, 1.0);
            eng.gemmNT(&enc, inp.token_bonds_buf, self.token_bonds_lin.w, null, z_init, TT, d_pair, 1, true);
            eng.addScaled(&enc, z_init, lm_z, TT * d_pair, 1.0);
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // 4. FoldingTrunk (recycles + 1 passes x 24 blocks)
        const tr_sc = try TrunkScratch.init(eng, T);
        defer tr_sc.deinit();

        const n_passes = recycles + 1;
        for (0..n_passes) |_| {
            {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                self.loop_norm.forward(eng, &enc, z_trunk, tr_sc.zn, TT, d_pair);
                eng.copyCols(&enc, z_init, z_trunk, TT, d_pair, d_pair, 0, d_pair, 0);
                eng.gemmNT(&enc, tr_sc.zn, self.loop_proj.w, null, z_trunk, TT, d_pair, d_pair, true);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
            for (self.trunk_blocks) |blk| {
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);
                runTrunkBlock(eng, &enc, blk, z_trunk, T, &tr_sc);
                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);
            }
        }

        return .{
            .lm_z = lm_z,
            .s_inputs = s_inputs,
            .rel_pos = rel_pos,
            .z_init = z_init,
            .z_trunk = z_trunk,
        };
    }

    /// Precompute step-invariant diffusion tensors (`c0_diff`, `s_base`, and 12 per-block `pair_biases`).
    pub fn prepareDiffusion(self: *const Model, eng: *gpu.Engine, inp: *const Ef2Input, trunk: *const TrunkOutput) !DiffusionPrep {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const T = inp.n_tokens;
        const TT = T * T;
        const A = inp.n_atoms;

        // c0_diff [A, 128]
        const c0_diff = try eng.allocF32(@as(usize, A) * d_atom);
        errdefer c0_diff.deinit();

        // s_base [T, 768] = s_proj(s_input_norm(s_inputs))
        const s_base = try eng.allocF32(@as(usize, T) * d_token);
        errdefer s_base.deinit();

        // z_cond [T*T, 256]
        const z_cat = try eng.allocF32(@as(usize, TT) * 2 * d_pair);
        defer z_cat.deinit();
        const z_cond = try eng.allocF32(@as(usize, TT) * d_pair);
        defer z_cond.deinit();
        const z_h = try eng.allocF32(@as(usize, TT) * d_pair);
        defer z_h.deinit();
        const z_a = try eng.allocF32(@as(usize, TT) * 2 * d_pair);
        defer z_a.deinit();
        const z_b = try eng.allocF32(@as(usize, TT) * 2 * d_pair);
        defer z_b.deinit();
        const s_in_n = try eng.allocF32(@as(usize, T) * d_inputs);
        defer s_in_n.deinit();

        var pair_biases: [token_n_blocks]metal.Buffer = undefined;
        var built: usize = 0;
        errdefer for (pair_biases[0..built]) |b| b.deinit();
        for (0..token_n_blocks) |b| {
            pair_biases[b] = try eng.allocF32(@as(usize, TT) * token_n_heads);
            built += 1;
        }

        const cb = try eng.dev.commandBuffer(&eng.diag);
        const enc = try cb.encoder(&eng.diag);

        eng.linear(&enc, inp.atom_feats_buf, self.diff_enc_atom_lin, c0_diff, A);
        self.diff_enc_atom_norm.forward(eng, &enc, c0_diff, c0_diff, A, d_atom);

        self.diff_s_in_norm.forward(eng, &enc, trunk.s_inputs, s_in_n, T, d_inputs);
        eng.linear(&enc, s_in_n, self.diff_s_proj, s_base, T);

        eng.copyCols(&enc, trunk.z_trunk, z_cat, TT, d_pair, d_pair, 0, 2 * d_pair, 0);
        eng.copyCols(&enc, trunk.rel_pos, z_cat, TT, d_pair, d_pair, 0, 2 * d_pair, d_pair);
        self.diff_z_in_norm.forward(eng, &enc, z_cat, z_cat, TT, 2 * d_pair);
        eng.linear(&enc, z_cat, self.diff_z_proj, z_cond, TT);
        for (self.diff_z_trans) |zt| {
            zt.forwardAdd(eng, &enc, z_cond, TT, z_h, z_a, z_b);
        }
        for (self.diff_token_blocks, 0..) |blk, b| {
            blk.pair_norm.forward(eng, &enc, z_cond, z_h, TT, d_pair);
            eng.linear(&enc, z_h, blk.pair_bias_proj, pair_biases[b], TT);
        }

        enc.end();
        cb.commit();
        try cb.wait(&eng.diag);

        return .{
            .allocator = self.allocator,
            .c0_diff = c0_diff,
            .s_base = s_base,
            .pair_biases = pair_biases,
        };
    }

    const DenoiseScratch = struct {
        fourier: metal.Buffer, // [256]
        noise_s: metal.Buffer, // [768]
        s: metal.Buffer, // [T, 768]
        s_h: metal.Buffer, // [T, 768]
        s_a: metal.Buffer, // [T, 1536]
        s_b: metal.Buffer, // [T, 1536]
        r6: metal.Buffer, // [A, 6]
        q: metal.Buffer, // [A, 128]
        q_skip: metal.Buffer, // [A, 128]
        q_tok: metal.Buffer, // [A, 768]
        a: metal.Buffer, // [T, 768]
        a_norm: metal.Buffer, // [T, 768]
        t_x: metal.Buffer, // [T, 768]
        t_tmp_a: metal.Buffer, // [T, 768]
        t_tmp_s: metal.Buffer, // [T, 768]
        t_tmp_g: metal.Buffer, // [T, 768]
        t_tmp_sh: metal.Buffer, // [T, 768]
        t_q: metal.Buffer, // [T, 768]
        t_k: metal.Buffer, // [T, 768]
        t_v: metal.Buffer, // [T, 768]
        t_g: metal.Buffer, // [T, 768]
        t_ctx: metal.Buffer, // [T, 768]
        t_out: metal.Buffer, // [T, 768]
        t_og: metal.Buffer, // [T, 768]
        t_sw: metal.Buffer, // [T, 3072]
        t_mid: metal.Buffer, // [T, 1536]
        t2a_tok: metal.Buffer, // [T, 128]
        t2a_atom: metal.Buffer, // [A, 128]
        r_out: metal.Buffer, // [A, 3]
        swa: SwaScratch,

        fn init(eng: *gpu.Engine, T: u32, A: u32) !DenoiseScratch {
            const t: usize = T;
            const a: usize = A;
            return .{
                .fourier = try eng.allocF32(fourier_dim),
                .noise_s = try eng.allocF32(d_token),
                .s = try eng.allocF32(t * d_token),
                .s_h = try eng.allocF32(t * d_token),
                .s_a = try eng.allocF32(t * token_ffn_dim),
                .s_b = try eng.allocF32(t * token_ffn_dim),
                .r6 = try eng.allocF32(a * 6),
                .q = try eng.allocF32(a * d_atom),
                .q_skip = try eng.allocF32(a * d_atom),
                .q_tok = try eng.allocF32(a * d_token),
                .a = try eng.allocF32(t * d_token),
                .a_norm = try eng.allocF32(t * d_token),
                .t_x = try eng.allocF32(t * d_token),
                .t_tmp_a = try eng.allocF32(t * d_token),
                .t_tmp_s = try eng.allocF32(t * d_token),
                .t_tmp_g = try eng.allocF32(t * d_token),
                .t_tmp_sh = try eng.allocF32(t * d_token),
                .t_q = try eng.allocF32(t * d_token),
                .t_k = try eng.allocF32(t * d_token),
                .t_v = try eng.allocF32(t * d_token),
                .t_g = try eng.allocF32(t * d_token),
                .t_ctx = try eng.allocF32(t * d_token),
                .t_out = try eng.allocF32(t * d_token),
                .t_og = try eng.allocF32(t * d_token),
                .t_sw = try eng.allocF32(t * 2 * token_ffn_dim),
                .t_mid = try eng.allocF32(t * token_ffn_dim),
                .t2a_tok = try eng.allocF32(t * d_atom),
                .t2a_atom = try eng.allocF32(a * d_atom),
                .r_out = try eng.allocF32(a * 3),
                .swa = try SwaScratch.init(eng, A),
            };
        }

        fn deinit(self: DenoiseScratch) void {
            self.fourier.deinit();
            self.noise_s.deinit();
            self.s.deinit();
            self.s_h.deinit();
            self.s_a.deinit();
            self.s_b.deinit();
            self.r6.deinit();
            self.q.deinit();
            self.q_skip.deinit();
            self.q_tok.deinit();
            self.a.deinit();
            self.a_norm.deinit();
            self.t_x.deinit();
            self.t_tmp_a.deinit();
            self.t_tmp_s.deinit();
            self.t_tmp_g.deinit();
            self.t_tmp_sh.deinit();
            self.t_q.deinit();
            self.t_k.deinit();
            self.t_v.deinit();
            self.t_g.deinit();
            self.t_ctx.deinit();
            self.t_out.deinit();
            self.t_og.deinit();
            self.t_sw.deinit();
            self.t_mid.deinit();
            self.t2a_tok.deinit();
            self.t2a_atom.deinit();
            self.r_out.deinit();
            self.swa.deinit();
        }
    };

    fn denoiseStep(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Ef2Input,
        prep: *const DiffusionPrep,
        x_noisy: []const f32,
        t_hat: f32,
        x_denoised: []f32,
        sc: *const DenoiseScratch,
    ) !void {
        const T = inp.n_tokens;
        const A = inp.n_atoms;

        // Fourier embedding of t_noise = 0.25 * ln(t_hat / sigma)
        const t_noise: f32 = 0.25 * @log(@max(t_hat / sigma_data, 1e-20));
        const fs = sc.fourier.slice(f32);
        const two_pi: f32 = 2.0 * std.math.pi;
        for (0..fourier_dim) |k| {
            fs[k] = @cos(two_pi * (t_noise * self.diff_fourier_w[k] + self.diff_fourier_b[k]));
        }

        // Normalized noisy coords [A, 6] = [x_noisy / denom | 0]
        const s2: f32 = sigma_data * sigma_data;
        const t2: f32 = t_hat * t_hat;
        const denom: f32 = @sqrt(t2 + s2);
        const inv_denom: f32 = 1.0 / denom;
        const r6s = sc.r6.slice(f32);
        for (0..A) |ai| {
            r6s[ai * 6 + 0] = x_noisy[ai * 3 + 0] * inv_denom;
            r6s[ai * 6 + 1] = x_noisy[ai * 3 + 1] * inv_denom;
            r6s[ai * 6 + 2] = x_noisy[ai * 3 + 2] * inv_denom;
            r6s[ai * 6 + 3] = 0.0;
            r6s[ai * 6 + 4] = 0.0;
            r6s[ai * 6 + 5] = 0.0;
        }

        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);

            // Step conditioning s = s_base + noise_proj(noise_norm(fourier)) + 2 s_transitions
            self.diff_noise_norm.forward(eng, &enc, sc.fourier, sc.fourier, 1, fourier_dim);
            eng.linear(&enc, sc.fourier, self.diff_noise_proj, sc.noise_s, 1);
            eng.copyCols(&enc, prep.s_base, sc.s, T, d_token, d_token, 0, d_token, 0);
            eng.addBroadcastRows(&enc, sc.s, sc.noise_s, T, d_token, 1);
            for (self.diff_s_trans) |st_l| {
                st_l.forwardAdd(eng, &enc, sc.s, T, sc.s_h, sc.s_a, sc.s_b);
            }

            // Atom encoder: q = c0 + coords_linear(r6) -> 3 SWA blocks -> pool to tokens
            eng.copyCols(&enc, prep.c0_diff, sc.q, A, d_atom, d_atom, 0, d_atom, 0);
            eng.gemmNT(&enc, sc.r6, self.diff_enc_coords_lin.w, null, sc.q, A, d_atom, 6, true);
            runSwaStack(eng, &enc, &self.diff_enc_blocks, sc.q, prep.c0_diff, inp.cos_t, inp.sin_t, inp.atom_mask_buf, inp.atom_rank_buf, A, &sc.swa);
            eng.copyCols(&enc, sc.q, sc.q_skip, A, d_atom, d_atom, 0, d_atom, 0);
            eng.linear(&enc, sc.q, self.diff_enc_to_token, sc.q_tok, A);
            eng.reluInplace(&enc, sc.q_tok, A * d_token);
            eng.poolTokens(&enc, sc.q_tok, inp.pool_idx_buf, inp.pool_w_buf, sc.a, T, max_atoms_per_token, d_token);

            // a += s_to_token(s_step_norm(s))
            self.diff_s_step_norm.forward(eng, &enc, sc.s, sc.s_h, T, d_token);
            eng.gemmNT(&enc, sc.s_h, self.diff_s_to_token.w, null, sc.a, T, d_token, d_token, true);

            // 12 TokenTransformer blocks
            for (self.diff_token_blocks, 0..) |blk, b| {
                blk.attn_adaln.forward(eng, &enc, sc.a, sc.s, sc.t_x, T, sc.t_tmp_a, sc.t_tmp_s, sc.t_tmp_g, sc.t_tmp_sh);
                eng.linear(&enc, sc.t_x, blk.q_proj, sc.t_q, T);
                eng.linear(&enc, sc.t_x, blk.k_proj, sc.t_k, T);
                eng.linear(&enc, sc.t_x, blk.v_proj, sc.t_v, T);
                eng.linear(&enc, sc.t_x, blk.g_proj, sc.t_g, T);
                eng.sdpaPairBiasGated(&enc, sc.t_q, sc.t_k, sc.t_v, sc.t_g, prep.pair_biases[b], sc.t_ctx, T, token_n_heads, token_head_dim, token_n_heads, 0);
                eng.linear(&enc, sc.t_ctx, blk.out_proj, sc.t_out, T);
                eng.linear(&enc, sc.s, blk.attn_out_gate, sc.t_og, T);
                eng.sigmoidMulAdd(&enc, sc.a, sc.t_og, sc.t_out, T * d_token);

                blk.tr_adaln.forward(eng, &enc, sc.a, sc.s, sc.t_x, T, sc.t_tmp_a, sc.t_tmp_s, sc.t_tmp_g, sc.t_tmp_sh);
                eng.linear(&enc, sc.t_x, blk.lin_swish, sc.t_sw, T);
                eng.swigluSplit(&enc, sc.t_sw, sc.t_mid, T, token_ffn_dim);
                eng.linear(&enc, sc.t_mid, blk.lin_out, sc.t_out, T);
                eng.linear(&enc, sc.s, blk.tr_out_gate, sc.t_og, T);
                eng.sigmoidMulAdd(&enc, sc.a, sc.t_og, sc.t_out, T * d_token);
            }

            // Token norm + atom decoder
            self.diff_token_norm.forward(eng, &enc, sc.a, sc.a_norm, T, d_token);
            eng.linear(&enc, sc.a_norm, self.diff_dec_t2a, sc.t2a_tok, T);
            eng.gatherRows(&enc, sc.t2a_tok, inp.atom_to_token_buf, sc.t2a_atom, A, d_atom);
            eng.copyCols(&enc, sc.q_skip, sc.q, A, d_atom, d_atom, 0, d_atom, 0);
            eng.addScaled(&enc, sc.q, sc.t2a_atom, A * d_atom, 1.0);
            runSwaStack(eng, &enc, &self.diff_dec_blocks, sc.q, prep.c0_diff, inp.cos_t, inp.sin_t, inp.atom_mask_buf, inp.atom_rank_buf, A, &sc.swa);
            self.diff_dec_norm.forward(eng, &enc, sc.q, sc.q, A, d_atom);
            eng.linear(&enc, sc.q, self.diff_dec_out, sc.r_out, A);

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // EDM skip/out combine
        const c_skip: f32 = s2 / (s2 + t2);
        const c_out: f32 = (sigma_data * t_hat) / denom;
        const ro = sc.r_out.slice(f32);
        for (0..@as(usize, A) * 3) |i| {
            x_denoised[i] = c_skip * x_noisy[i] + c_out * ro[i];
        }
    }

    /// Run Karras EDM diffusion sampling (`steps` default 14, capped at `sigma <= 256` -> 10 steps).
    /// Returns owned `[A * 3]` coordinates.
    pub fn sample(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Ef2Input,
        prep: *const DiffusionPrep,
        steps: u32,
        seed: u64,
        step_scale: f32,
    ) ![]f32 {
        return self.sampleGuided(eng, inp, prep, steps, seed, step_scale, .{});
    }

    /// Guided ESMFold2 EDM diffusion sampling with optional RGI restraints and PATCHR++ inpainting.
    pub fn sampleGuided(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Ef2Input,
        prep: *const DiffusionPrep,
        steps: u32,
        seed: u64,
        step_scale: f32,
        guidance: inpaint_mod.DiffusionGuidance,
    ) ![]f32 {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const T = inp.n_tokens;
        const A = inp.n_atoms;
        const A3: usize = @as(usize, A) * 3;
        const sc = try DenoiseScratch.init(eng, T, A);
        defer sc.deinit();

        // Build Karras schedule capped at default_max_sigma (256.0)
        var sched_list: std.ArrayList(f32) = .empty;
        defer sched_list.deinit(self.allocator);
        try sched_list.append(self.allocator, default_max_sigma);
        if (steps <= 1) {
            try sched_list.append(self.allocator, 0.0);
        } else {
            const inv_p: f64 = 1.0 / @as(f64, default_rho);
            const hi: f64 = std.math.pow(f64, default_s_max, inv_p);
            const lo: f64 = std.math.pow(f64, default_s_min, inv_p);
            for (0..steps) |k| {
                const frac = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(steps - 1));
                const s: f32 = @floatCast(@as(f64, sigma_data) * std.math.pow(f64, hi + frac * (lo - hi), default_rho));
                if (s <= default_max_sigma) {
                    try sched_list.append(self.allocator, s);
                }
            }
            try sched_list.append(self.allocator, 0.0);
        }
        const sched = sched_list.items;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();

        const x = try self.allocator.alloc(f32, A3);
        errdefer self.allocator.free(x);
        const x_noisy = try self.allocator.alloc(f32, A3);
        defer self.allocator.free(x_noisy);
        const x_den = try self.allocator.alloc(f32, A3);
        defer self.allocator.free(x_den);

        var inp_state: ?inpaint_mod.InpaintState = if (guidance.inpaint) |plan|
            try inpaint_mod.InpaintState.initFromPlan(self.allocator, plan)
        else
            null;
        defer if (inp_state) |*s| s.deinit();

        for (x) |*v| v.* = sched[0] * rng.floatNorm(f32);

        const n_steps = sched.len - 1;
        for (0..n_steps) |si| {
            const sig_tm = sched[si];
            const sig_t = sched[si + 1];
            const gamma: f32 = if (sig_t > default_gamma_min) default_gamma_0 else 0.0;

            if (inp_state == null) {
                centerRandomAugment(x, inp.atom_mask_host, A, rng);
            }

            const t_hat = sig_tm * (1.0 + gamma);
            const eps_std = default_noise_scale * @sqrt(@max(t_hat * t_hat - sig_tm * sig_tm, 0.0));
            for (0..A3) |i| {
                x_noisy[i] = x[i] + eps_std * rng.floatNorm(f32);
            }
            if (inp_state) |*st_i| {
                st_i.injectNoise(x_noisy, t_hat, rng);
            }

            const real3 = @as(usize, inp.n_atoms_real) * 3;
            try self.denoiseStep(eng, inp, prep, x_noisy, t_hat, x_den, &sc);
            if (guidance.rgi) |re| {
                try re.minimize(x_den[0..real3], t_hat);
            }
            if (guidance.sym_glue) |sg| {
                try sg.project(x_den[0..real3], t_hat);
            }

            if (inp_state) |*st_i| {
                st_i.syncRigidAlign(x_noisy, x_den);
            } else {
                weightedRigidAlign(x_noisy, x_den, inp.atom_mask_host, A);
            }

            const f = step_scale * (sig_t - t_hat) / t_hat;
            for (0..A3) |i| {
                x[i] = x_noisy[i] + f * (x_noisy[i] - x_den[i]);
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
                    sigma_data * default_s_min,
                    default_rho,
                    plan.opts.lrd_steps,
                );
                defer self.allocator.free(lrd_sigmas);
                var lrd_state = try inpaint_mod.InpaintState.initForLrd(self.allocator, plan, x);
                defer lrd_state.deinit();

                for (0..A3) |i| x[i] += lrd_sigmas[0] * rng.floatNorm(f32);
                lrd_state.resetFixed(x);

                for (0..plan.opts.lrd_steps) |si| {
                    const sig_tm = lrd_sigmas[si];
                    const sig_t = lrd_sigmas[si + 1];
                    const gamma: f32 = if (sig_t > default_gamma_min) default_gamma_0 else 0.0;
                    const t_hat = sig_tm * (1.0 + gamma);
                    const eps_std = default_noise_scale * @sqrt(@max(t_hat * t_hat - sig_tm * sig_tm, 0.0));
                    for (0..A3) |i| x_noisy[i] = x[i] + eps_std * rng.floatNorm(f32);
                    lrd_state.injectNoise(x_noisy, t_hat, rng);

                    const real3 = @as(usize, inp.n_atoms_real) * 3;
                    try self.denoiseStep(eng, inp, prep, x_noisy, t_hat, x_den, &sc);
                    if (guidance.rgi) |re| {
                        try re.minimize(x_den[0..real3], t_hat);
                    }
                    if (guidance.sym_glue) |sg| {
                        try sg.project(x_den[0..real3], t_hat);
                    }
                    lrd_state.syncRigidAlign(x_noisy, x_den);

                    const f = step_scale * (sig_t - t_hat) / t_hat;
                    for (0..real3) |i| x[i] = x_noisy[i] + f * (x_noisy[i] - x_den[i]);
                    for (real3..A3) |i| x[i] = 0.0;
                    lrd_state.resetFixed(x);
                }
            }
            inpaint_mod.alignBackToOriginal(plan, x);
        }

        return x;
    }

    /// Run ESMFold2 ConfidenceHead on predicted coordinates -> per-atom pLDDT, PAE, pTM, ipTM.
    pub fn runConfidence(
        self: *const Model,
        eng: *gpu.Engine,
        inp: *const Ef2Input,
        trunk: *const TrunkOutput,
        coords: []const f32,
    ) !ConfidenceResult {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const T = inp.n_tokens;
        const TT = T * T;
        const A = inp.n_atoms;

        // Distance bins between representative atoms
        const dist_bins_buf = try eng.allocU32(TT);
        defer dist_bins_buf.deinit();
        const db = dist_bins_buf.slice(u32);
        for (0..T) |i| {
            const ai = inp.distogram_atom_idx[i];
            const xi = coords[ai * 3 + 0];
            const yi = coords[ai * 3 + 1];
            const zi = coords[ai * 3 + 2];
            for (0..T) |j| {
                const aj = inp.distogram_atom_idx[j];
                const dx = xi - coords[aj * 3 + 0];
                const dy = yi - coords[aj * 3 + 1];
                const dz = zi - coords[aj * 3 + 2];
                const d = @sqrt(dx * dx + dy * dy + dz * dz);
                var bin: u32 = 0;
                for (self.conf_boundaries) |bnd| {
                    if (d > bnd) bin += 1;
                }
                db[i * T + j] = bin;
            }
        }

        const s_n = try eng.allocF32(@as(usize, T) * d_inputs);
        defer s_n.deinit();
        const z_base = try eng.allocF32(@as(usize, TT) * d_pair);
        defer z_base.deinit();
        const z_stack = try eng.allocF32(@as(usize, TT) * d_pair);
        defer z_stack.deinit();
        const p1 = try eng.allocF32(@as(usize, T) * d_pair);
        defer p1.deinit();
        const p2 = try eng.allocF32(@as(usize, T) * d_pair);
        defer p2.deinit();
        const prod = try eng.allocF32(@as(usize, TT) * d_pair);
        defer prod.deinit();
        const tr_sc = try TrunkScratch.init(eng, T);
        defer tr_sc.deinit();

        const scores_buf = try eng.allocF32(TT);
        defer scores_buf.deinit();
        const pooled_buf = try eng.allocF32(@as(usize, T) * d_pair);
        defer pooled_buf.deinit();
        const single_buf = try eng.allocF32(@as(usize, T) * d_single);
        defer single_buf.deinit();
        const plddt_buf = try eng.allocF32(A);
        defer plddt_buf.deinit();
        const pae_logits_buf = try eng.allocF32(@as(usize, TT) * pae_bins);
        defer pae_logits_buf.deinit();

        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);

            self.conf_s_in_norm.forward(eng, &enc, trunk.s_inputs, s_n, T, d_inputs);
            self.conf_z_norm.forward(eng, &enc, trunk.z_trunk, z_base, TT, d_pair);
            eng.addScaled(&enc, z_base, trunk.rel_pos, TT * d_pair, 1.0);
            eng.gemmNT(&enc, inp.token_bonds_buf, self.token_bonds_lin.w, null, z_base, TT, d_pair, 1, true);

            eng.linear(&enc, s_n, self.conf_s_to_z, p1, T);
            eng.linear(&enc, s_n, self.conf_s_to_z_t, p2, T);
            eng.pairOuterAddPair(&enc, z_base, p1, p2, T, d_pair);

            eng.linear(&enc, s_n, self.conf_s_to_z_p1, p1, T);
            eng.linear(&enc, s_n, self.conf_s_to_z_p2, p2, T);
            eng.pairOuterProd(&enc, prod, p1, p2, T, d_pair);
            eng.gemmNT(&enc, prod, self.conf_s_to_z_pout.w, null, z_base, TT, d_pair, d_pair, true);

            eng.pairAddEmbed(&enc, z_base, self.conf_dist_embed, dist_bins_buf, T, d_pair);

            // z_base = z_base + folding_trunk_4(z_base)
            eng.copyCols(&enc, z_base, z_stack, TT, d_pair, d_pair, 0, d_pair, 0);
            for (self.conf_blocks) |blk| {
                runTrunkBlock(eng, &enc, blk, z_stack, T, &tr_sc);
            }
            eng.addScaled(&enc, z_base, z_stack, TT * d_pair, 1.0);

            // Row attention pooling
            eng.linear(&enc, z_base, self.conf_pool_attn, scores_buf, TT);
            eng.ef2RowAttnPool(&enc, scores_buf, z_base, pooled_buf, T, d_pair);
            eng.linear(&enc, pooled_buf, self.conf_pool_out, single_buf, T);

            // Per-atom pLDDT
            self.conf_plddt_ln.forward(eng, &enc, single_buf, single_buf, T, d_single);
            eng.ef2PlddtAtom(&enc, single_buf, inp.atom_to_token_buf, inp.atom_slot_buf, self.conf_plddt_w, plddt_buf, A, d_single, plddt_bins);

            // PAE logits
            eng.linear(&enc, z_base, self.conf_pae_head, pae_logits_buf, TT);

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // Host aggregation for pLDDT, PAE, pTM, ipTM
        const plddt_atom = try self.allocator.alloc(f32, inp.n_atoms_real);
        errdefer self.allocator.free(plddt_atom);
        const ps = plddt_buf.slice(f32);
        var psum: f64 = 0.0;
        for (0..inp.n_atoms_real) |ai| {
            plddt_atom[ai] = ps[ai] * 100.0;
            psum += ps[ai];
        }
        const mean_plddt: f32 = @floatCast((psum / (@as(f64, @floatFromInt(inp.n_atoms_real)) + 1e-5)) * 100.0);

        const pae = try self.allocator.alloc(f32, TT);
        errdefer self.allocator.free(pae);
        const pl = pae_logits_buf.slice(f32);
        const bw: f64 = 32.0 / @as(f64, pae_bins);
        const d0: f64 = 1.24 * std.math.cbrt(@as(f64, @floatFromInt(@max(T, 19))) - 15.0) - 1.8;

        var ptm_best: f64 = 0.0;
        var iptm_best: f64 = 0.0;
        var has_inter = false;
        for (0..T) |i| {
            var row_tm: f64 = 0.0;
            var row_itm: f64 = 0.0;
            var row_icnt: f64 = 0.0;
            for (0..T) |j| {
                const lg = pl[(i * T + j) * pae_bins ..][0..pae_bins];
                var mx: f32 = -std.math.inf(f32);
                for (lg) |v| mx = @max(mx, v);
                var tot: f64 = 0.0;
                var e_pae: f64 = 0.0;
                var e_tm: f64 = 0.0;
                for (0..pae_bins) |b| {
                    const w = @exp(@as(f64, lg[b] - mx));
                    const c = bw * (@as(f64, @floatFromInt(b)) + 0.5);
                    const r = c / d0;
                    tot += w;
                    e_pae += w * c;
                    e_tm += w / (1.0 + r * r);
                }
                pae[i * T + j] = @floatCast(e_pae / tot);
                const tm_ij = e_tm / tot;
                row_tm += tm_ij;
                if (inp.asym_id[i] != inp.asym_id[j]) {
                    row_itm += tm_ij;
                    row_icnt += 1.0;
                    has_inter = true;
                }
            }
            ptm_best = @max(ptm_best, row_tm / (@as(f64, @floatFromInt(T)) + 1e-5));
            if (row_icnt > 0.0) {
                iptm_best = @max(iptm_best, row_itm / (row_icnt + 1e-5));
            }
        }

        var ipsae_v: f32 = 0.0;
        var pdq_v: f32 = 0.0;
        var pdq2_v: f32 = 0.0;
        var lis_v: f32 = 0.0;
        if (has_inter) {
            var ir = try ipsae_mod.computeFromAtoms(self.allocator, pae, inp.atom_records, inp.distogram_atom_idx, coords, plddt_atom, 1.0, inp.asym_id);
            defer ir.deinit();
            ipsae_v = ir.ipsae;
            pdq_v = ir.pdockq;
            pdq2_v = ir.pdockq2;
            lis_v = ir.lis;
        }

        return .{
            .allocator = self.allocator,
            .plddt_atom = plddt_atom,
            .pae = pae,
            .mean_plddt = mean_plddt,
            .ptm = @floatCast(ptm_best),
            .iptm = if (has_inter) @floatCast(iptm_best) else 0.0,
            .ipsae = ipsae_v,
            .pdockq = pdq_v,
            .pdockq2 = pdq2_v,
            .lis = lis_v,
        };
    }

    /// Stage-by-stage FP32 parity verification against `/tmp/ef2_oracle_*` dumps from `scripts/verify_esmfold2_oracle.py`.
    pub fn verifyOracle(
        self: *const Model,
        eng: *gpu.Engine,
        esmc_model: *const esmc_mod.Model,
        inp: *const Ef2Input,
        oracle_dir: []const u8,
        io: std.Io,
    ) !void {
        const readF32 = struct {
            fn load(alloc: Allocator, io_h: std.Io, dir: []const u8, name: []const u8, count: usize) ![]f32 {
                const path = try std.fs.path.join(alloc, &.{ dir, name });
                defer alloc.free(path);
                const raw = try std.Io.Dir.cwd().readFileAlloc(io_h, path, alloc, .unlimited);
                defer alloc.free(raw);
                if (raw.len != count * 4) return error.UnexpectedEof;
                const out = try alloc.alloc(f32, count);
                for (out, 0..) |*dst, i| dst.* = @bitCast(std.mem.readInt(u32, raw[i * 4 ..][0..4], .little));
                return out;
            }
        }.load;

        const diffStats = struct {
            fn report(label: []const u8, got: []const f32, exp: []const f32) void {
                var max_abs: f32 = 0.0;
                var sum_sq: f64 = 0.0;
                for (got, exp) |g, e| {
                    const d = @abs(g - e);
                    if (d > max_abs) max_abs = d;
                    sum_sq += @as(f64, d) * @as(f64, d);
                }
                const rmse = @sqrt(sum_sq / @as(f64, @floatFromInt(got.len)));
                std.debug.print("  [oracle] {s:16}: max_abs={e:.3}  rmse={e:.3}\n", .{ label, max_abs, rmse });
            }
        }.report;

        const T = inp.n_tokens;
        const TT = T * T;
        const A = inp.n_atoms;

        var trunk = try self.runTrunk(eng, esmc_model, inp, default_recycles);
        defer trunk.deinit();

        const exp_lm_z = try readF32(self.allocator, io, oracle_dir, "lm_z.f32", @as(usize, TT) * d_pair);
        defer self.allocator.free(exp_lm_z);
        diffStats("lm_z", trunk.lm_z.slice(f32)[0 .. @as(usize, TT) * d_pair], exp_lm_z);

        const exp_s_in = try readF32(self.allocator, io, oracle_dir, "s_inputs.f32", @as(usize, T) * d_inputs);
        defer self.allocator.free(exp_s_in);
        diffStats("s_inputs", trunk.s_inputs.slice(f32)[0 .. @as(usize, T) * d_inputs], exp_s_in);

        const exp_z_init = try readF32(self.allocator, io, oracle_dir, "z_init.f32", @as(usize, TT) * d_pair);
        defer self.allocator.free(exp_z_init);
        diffStats("z_init", trunk.z_init.slice(f32)[0 .. @as(usize, TT) * d_pair], exp_z_init);

        const exp_z_trunk = try readF32(self.allocator, io, oracle_dir, "z_trunk.f32", @as(usize, TT) * d_pair);
        defer self.allocator.free(exp_z_trunk);
        diffStats("z_trunk", trunk.z_trunk.slice(f32)[0 .. @as(usize, TT) * d_pair], exp_z_trunk);

        var prep = try self.prepareDiffusion(eng, inp, &trunk);
        defer prep.deinit();

        const x_noisy_in = try readF32(self.allocator, io, oracle_dir, "x_noisy_in.f32", @as(usize, A) * 3);
        defer self.allocator.free(x_noisy_in);
        const exp_x_den = try readF32(self.allocator, io, oracle_dir, "x_denoised_out.f32", @as(usize, A) * 3);
        defer self.allocator.free(exp_x_den);
        const got_x_den = try self.allocator.alloc(f32, @as(usize, A) * 3);
        defer self.allocator.free(got_x_den);
        const sc = try DenoiseScratch.init(eng, T, A);
        defer sc.deinit();
        try self.denoiseStep(eng, inp, &prep, x_noisy_in, 20.0, got_x_den, &sc);
        diffStats("x_denoised", got_x_den, exp_x_den);

        const x_sample = try readF32(self.allocator, io, oracle_dir, "x_sample.f32", @as(usize, A) * 3);
        defer self.allocator.free(x_sample);
        var conf = try self.runConfidence(eng, inp, &trunk, x_sample);
        defer conf.deinit();

        const exp_plddt = try readF32(self.allocator, io, oracle_dir, "plddt_atom.f32", A);
        defer self.allocator.free(exp_plddt);
        const got_plddt01 = try self.allocator.alloc(f32, inp.n_atoms_real);
        defer self.allocator.free(got_plddt01);
        for (0..inp.n_atoms_real) |i| got_plddt01[i] = conf.plddt_atom[i] / 100.0;
        diffStats("plddt_atom", got_plddt01, exp_plddt[0..inp.n_atoms_real]);

        const exp_pae = try readF32(self.allocator, io, oracle_dir, "pae.f32", TT);
        defer self.allocator.free(exp_pae);
        diffStats("pae", conf.pae, exp_pae);

        std.debug.print("  [oracle] confidence      : pLDDT={d:.2}  pTM={d:.4}  ipTM={d:.4}\n", .{ conf.mean_plddt, conf.ptm, conf.iptm });
    }
};

// ============================================================================
// Rigid-body geometry helpers (SO(3) random augmentation & Kabsch alignment)
// ============================================================================

fn centerRandomAugment(x: []f32, mask: []const f32, A: u32, rng: std.Random) void {
    var tot: f64 = 0.0;
    var c = [3]f64{ 0, 0, 0 };
    for (0..A) |a| {
        const w: f64 = mask[a];
        tot += w;
        for (0..3) |k| c[k] += w * @as(f64, x[a * 3 + k]);
    }
    const inv = 1.0 / @max(tot, 1.0);
    for (0..3) |k| c[k] *= inv;

    // Uniform random SO(3) from Gaussian quaternion
    var q: [4]f64 = undefined;
    for (&q) |*v| v.* = rng.floatNorm(f64);
    const qn = @sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    const qr = q[0] / qn;
    const qi = q[1] / qn;
    const qj = q[2] / qn;
    const qk = q[3] / qn;
    const R = [9]f64{
        1.0 - 2.0 * (qj * qj + qk * qk), 2.0 * (qi * qj - qk * qr),       2.0 * (qi * qk + qj * qr),
        2.0 * (qi * qj + qk * qr),       1.0 - 2.0 * (qi * qi + qk * qk), 2.0 * (qj * qk - qi * qr),
        2.0 * (qi * qk - qj * qr),       2.0 * (qj * qk + qi * qr),       1.0 - 2.0 * (qi * qi + qj * qj),
    };
    const sh = [3]f64{ rng.floatNorm(f64), rng.floatNorm(f64), rng.floatNorm(f64) };
    for (0..A) |a| {
        const p = [3]f64{ x[a * 3 + 0] - c[0], x[a * 3 + 1] - c[1], x[a * 3 + 2] - c[2] };
        for (0..3) |e| {
            x[a * 3 + e] = @floatCast(p[0] * R[0 * 3 + e] + p[1] * R[1 * 3 + e] + p[2] * R[2 * 3 + e] + sh[e]);
        }
    }
}

fn weightedRigidAlign(x: []f32, target: []const f32, mask: []const f32, A: u32) void {
    var tot: f64 = 0.0;
    var cx = [3]f64{ 0, 0, 0 };
    var ct = [3]f64{ 0, 0, 0 };
    for (0..A) |a| {
        const w: f64 = mask[a];
        tot += w;
        for (0..3) |k| {
            cx[k] += w * @as(f64, x[a * 3 + k]);
            ct[k] += w * @as(f64, target[a * 3 + k]);
        }
    }
    tot = @max(tot, 1e-8);
    for (0..3) |k| {
        cx[k] /= tot;
        ct[k] /= tot;
    }

    // Cross-covariance H = sum_a w_a (t_a - ct)(x_a - cx)^T
    var h = [9]f64{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    for (0..A) |a| {
        const w: f64 = mask[a];
        if (w == 0.0) continue;
        for (0..3) |i| {
            for (0..3) |j| {
                h[i * 3 + j] += w * (@as(f64, target[a * 3 + i]) - ct[i]) * (@as(f64, x[a * 3 + j]) - cx[j]);
            }
        }
    }

    // Jacobi eigendecomposition of M = H^T H
    var m = [9]f64{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var v = [9]f64{ 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f64 = 0.0;
            for (0..3) |k| s += h[k * 3 + i] * h[k * 3 + j];
            m[i * 3 + j] = s;
        }
    }
    const pairs = [3][2]usize{ .{ 0, 1 }, .{ 0, 2 }, .{ 1, 2 } };
    for (0..32) |_| {
        const off = m[1] * m[1] + m[2] * m[2] + m[5] * m[5];
        if (off < 1e-30) break;
        for (pairs) |pq| {
            const p = pq[0];
            const q = pq[1];
            const apq = m[p * 3 + q];
            if (@abs(apq) < 1e-300) continue;
            const theta = (m[q * 3 + q] - m[p * 3 + p]) / (2.0 * apq);
            const t_val = (if (theta >= 0.0) @as(f64, 1.0) else -1.0) / (@abs(theta) + @sqrt(theta * theta + 1.0));
            const cs = 1.0 / @sqrt(t_val * t_val + 1.0);
            const sn = t_val * cs;
            for (0..3) |k| {
                const akp = m[k * 3 + p];
                const akq = m[k * 3 + q];
                m[k * 3 + p] = cs * akp - sn * akq;
                m[k * 3 + q] = sn * akp + cs * akq;
            }
            for (0..3) |k| {
                const apk = m[p * 3 + k];
                const aqk = m[q * 3 + k];
                m[p * 3 + k] = cs * apk - sn * aqk;
                m[q * 3 + k] = sn * apk + cs * aqk;
            }
            for (0..3) |k| {
                const vkp = v[k * 3 + p];
                const vkq = v[k * 3 + q];
                v[k * 3 + p] = cs * vkp - sn * vkq;
                v[k * 3 + q] = sn * vkp + cs * vkq;
            }
        }
    }

    const ev = [3]f64{ m[0], m[4], m[8] };
    var ord = [3]usize{ 0, 1, 2 };
    if (ev[ord[0]] < ev[ord[1]]) std.mem.swap(usize, &ord[0], &ord[1]);
    if (ev[ord[1]] < ev[ord[2]]) std.mem.swap(usize, &ord[1], &ord[2]);
    if (ev[ord[0]] < ev[ord[1]]) std.mem.swap(usize, &ord[0], &ord[1]);

    var vv: [9]f64 = undefined;
    var uu = [9]f64{ 0, 0, 0, 0, 0, 0, 0, 0, 0 };
    var good = [3]bool{ false, false, false };
    const floor = 1e-12 * @abs(if (ev[ord[0]] != 0.0) ev[ord[0]] else 1.0);
    for (0..3) |c| {
        for (0..3) |r| vv[r * 3 + c] = v[r * 3 + ord[c]];
        const sig = @sqrt(@max(ev[ord[c]], 0.0));
        if (ev[ord[c]] <= floor) continue;
        for (0..3) |r| {
            var s: f64 = 0.0;
            for (0..3) |k| s += h[r * 3 + k] * vv[k * 3 + c];
            uu[r * 3 + c] = s / sig;
        }
        const len = @sqrt(uu[c] * uu[c] + uu[3 + c] * uu[3 + c] + uu[6 + c] * uu[6 + c]);
        if (@abs(len - 1.0) > 1e-6) {
            uu[c] = 0;
            uu[3 + c] = 0;
            uu[6 + c] = 0;
        } else good[c] = true;
    }
    for (0..3) |c| {
        if (good[c]) continue;
        var best = [3]f64{ 0, 0, 0 };
        var best_len: f64 = -1.0;
        for (0..3) |sd| {
            var wv = [3]f64{ 0, 0, 0 };
            wv[sd] = 1.0;
            for (0..3) |k| {
                if (good[k]) {
                    const dot = wv[0] * uu[k] + wv[1] * uu[3 + k] + wv[2] * uu[6 + k];
                    for (0..3) |r| wv[r] -= dot * uu[r * 3 + k];
                }
            }
            const len = @sqrt(wv[0] * wv[0] + wv[1] * wv[1] + wv[2] * wv[2]);
            if (len > best_len) {
                best_len = len;
                best = wv;
            }
        }
        for (0..3) |r| uu[r * 3 + c] = best[r] / best_len;
        good[c] = true;
    }

    var uvt: [9]f64 = undefined;
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f64 = 0.0;
            for (0..3) |k| s += uu[i * 3 + k] * vv[j * 3 + k];
            uvt[i * 3 + j] = s;
        }
    }
    const det = uvt[0] * (uvt[4] * uvt[8] - uvt[5] * uvt[7]) -
        uvt[1] * (uvt[3] * uvt[8] - uvt[5] * uvt[6]) +
        uvt[2] * (uvt[3] * uvt[7] - uvt[4] * uvt[6]);
    const sign: f64 = if (det < 0.0) -1.0 else 1.0;

    var r_mat: [9]f64 = undefined;
    for (0..3) |i| {
        for (0..3) |j| {
            var s: f64 = 0.0;
            for (0..3) |k| s += uu[i * 3 + k] * (if (k == 2) sign else 1.0) * vv[j * 3 + k];
            r_mat[i * 3 + j] = s;
        }
    }
    for (0..A) |a| {
        const dd = [3]f64{ x[a * 3 + 0] - cx[0], x[a * 3 + 1] - cx[1], x[a * 3 + 2] - cx[2] };
        for (0..3) |i| {
            x[a * 3 + i] = @floatCast(dd[0] * r_mat[i * 3 + 0] + dd[1] * r_mat[i * 3 + 1] + dd[2] * r_mat[i * 3 + 2] + ct[i]);
        }
    }
}

test "ESMFold2 input featurization and Kabsch rigid alignment" {
    const allocator = std.testing.allocator;
    var eng = gpu.Engine.init() catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer eng.deinit();

    const chains = [_]boltz2.ChainInput{.{ .protein = "NLYIQWLKDGGPSSGRPPPS" }};
    var inp = try Ef2Input.build(allocator, &eng, &chains);
    defer inp.deinit();

    try std.testing.expectEqual(@as(u32, 20), inp.n_tokens);
    try std.testing.expectEqual(@as(u32, 153), inp.n_atoms_real);
    try std.testing.expectEqual(@as(u32, 160), inp.n_atoms);
    try std.testing.expectEqual(@as(usize, 1), inp.protein_chains.len);

    // Kabsch alignment recovers a pure rotation + translation to < 1e-5 A
    var src = [_]f32{ 1, 0, 0, 0, 2, 0, 0, 0, 3, -1, 1, 2 };
    const tgt = [_]f32{ 10, 21, 30, 8, 20, 30, 10, 20, 33, 9, 19, 32 }; // 90 deg around Z + (10,20,30)
    const msk = [_]f32{ 1, 1, 1, 1 };
    weightedRigidAlign(&src, &tgt, &msk, 4);
    for (src, tgt) |s, t| {
        try std.testing.expectApproxEqAbs(t, s, 1e-4);
    }
}
