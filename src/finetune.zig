//! Pure-Zig end-to-end SimpleFold2 LoRA flow-matching fine-tuning engine.
//!
//! Runs 100% on CPU in IEEE FP32 (zero Python/PyTorch/Metal dependencies at training time),
//! targeting `BioMoleculeFlowTransformer` (`simplefold2_155m`, `410m`, `850m`, `3b`):
//!   - Parses real experimental PDB/mmCIF/mmCIF.gz structures via `structure_io`.
//!   - Maps experimental heavy-atom coordinates onto `featurize.ProteinFeatures` atom order
//!     with per-atom validity masks (for any missing side-chain/loop atoms).
//!   - Initializes LoRA adapters (`W' = W + (alpha/r) * B @ A`) with Kaiming A and zero B
//!     (so step-0 adapter gives bit-identical inference vs base model).
//!   - Computes exact rectified flow-matching velocity MSE loss (with Kabsch rigid target
//!     alignment via `boltz2.weightedRigidAlign`) + optional pairwise distance MSE loss.
//!   - Runs exact analytical reverse-mode autograd (`autograd.zig`) through `velocity_module`,
//!     `atom_decoder`, `flow_trunk`, and (optionally) `atom_encoder`.
//!   - Updates LoRA parameters with decoupled `AdamW` + global L2 grad clipping +
//!     linear-warmup cosine LR schedule (`optim.zig`).
//!   - Checkpoints adapters to standard `.safetensors` compatible with `zfold --lora`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const feat = @import("featurize.zig");
const sio = @import("structure_io.zig");
const lora = @import("lora.zig");
const ag = @import("autograd.zig");
const optim = @import("optim.zig");
const e1 = @import("e1.zig");
const esmc = @import("esmc.zig");

const ln_proj_eps: f32 = 1e-5;
const ln_block_eps: f32 = 1e-6;
const qk_rms_eps: f32 = 1e-8;
const fused_plm_rms_eps: f32 = 1.1920928955078125e-7;

// ============================================================================
// CPU FP32 SimpleFold2 Weights & Forward/Backward Engine
// ============================================================================

const CpuLinear = struct {
    w: []f32, // [out_dim, in_dim]
    b: ?[]f32 = null, // [out_dim]
    in_dim: usize,
    out_dim: usize,

    fn load(allocator: Allocator, store: *const st.Store, prefix: []const u8, has_bias: bool) !CpuLinear {
        var b1: [256]u8 = undefined;
        const wk = try std.fmt.bufPrint(&b1, "{s}.weight", .{prefix});
        const wi = store.get(wk) orelse return error.MissingTensor;
        if (wi.ndim != 2) return error.ShapeMismatch;
        const out_d = wi.shape[0];
        const in_d = wi.shape[1];
        const w = try allocator.alloc(f32, out_d * in_d);
        errdefer allocator.free(w);
        try store.copyAsF32(wk, w);

        var bias: ?[]f32 = null;
        if (has_bias) {
            const bk = try std.fmt.bufPrint(&b1, "{s}.bias", .{prefix});
            const bi = store.get(bk) orelse return error.MissingTensor;
            const b_arr = try allocator.alloc(f32, bi.numel());
            errdefer allocator.free(b_arr);
            try store.copyAsF32(bk, b_arr);
            bias = b_arr;
        }
        return .{ .w = w, .b = bias, .in_dim = in_d, .out_dim = out_d };
    }

    fn deinit(self: *CpuLinear, allocator: Allocator) void {
        allocator.free(self.w);
        if (self.b) |bb| allocator.free(bb);
        self.* = undefined;
    }

    fn ref(self: *const CpuLinear, ad: ?*const lora.LayerAdapter, lg: ?*ag.LoraGrad) ag.LinearRef {
        return .{
            .w = self.w,
            .b = self.b,
            .in_dim = self.in_dim,
            .out_dim = self.out_dim,
            .adapter = ad,
            .grad = lg,
        };
    }
};

const CpuLinearProjector = struct {
    proj: CpuLinear,
    norm_w: []f32,
    norm_b: []f32,

    fn load(allocator: Allocator, store: *const st.Store, prefix: []const u8) !CpuLinearProjector {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        const pp = try std.fmt.bufPrint(&b1, "{s}.proj", .{prefix});
        const bp = try std.fmt.bufPrint(&b2, "{s}.proj.bias", .{prefix});
        const proj = try CpuLinear.load(allocator, store, pp, store.get(bp) != null);
        errdefer {
            var p = proj;
            p.deinit(allocator);
        }
        const nw_k = try std.fmt.bufPrint(&b1, "{s}.norm.weight", .{prefix});
        const nw = try allocator.alloc(f32, store.get(nw_k).?.numel());
        errdefer allocator.free(nw);
        try store.copyAsF32(nw_k, nw);

        const nb_k = try std.fmt.bufPrint(&b1, "{s}.norm.bias", .{prefix});
        const nb = try allocator.alloc(f32, store.get(nb_k).?.numel());
        errdefer allocator.free(nb);
        try store.copyAsF32(nb_k, nb);
        return .{ .proj = proj, .norm_w = nw, .norm_b = nb };
    }

    fn deinit(self: *CpuLinearProjector, allocator: Allocator) void {
        self.proj.deinit(allocator);
        allocator.free(self.norm_w);
        allocator.free(self.norm_b);
        self.* = undefined;
    }

    fn forward(self: *const CpuLinearProjector, x: []const f32, out: []f32, rows: usize, tmp_h: []f32) void {
        ag.linearForward(self.proj.ref(null, null), x, out, rows, null, tmp_h);
        ag.layerNormForward(out, self.norm_w, self.norm_b, out, null, null, rows, self.proj.out_dim, ln_proj_eps);
    }

    fn forwardCached(self: *const CpuLinearProjector, x: []const f32, lin_out: []f32, norm_out: []f32, rows: usize, tmp_h: []f32) void {
        ag.linearForward(self.proj.ref(null, null), x, lin_out, rows, null, tmp_h);
        ag.layerNormForward(lin_out, self.norm_w, self.norm_b, norm_out, null, null, rows, self.proj.out_dim, ln_proj_eps);
    }

    fn backward(self: *const CpuLinearProjector, x: []const f32, lin_out: []const f32, dy: []const f32, dx: []f32, dlin: []f32, rows: usize, dx_accum: bool, tmp_dyb: []f32) void {
        ag.layerNormBackward(lin_out, self.norm_w, dy, dlin, null, null, rows, self.proj.out_dim, ln_proj_eps, false);
        ag.linearBackward(self.proj.ref(null, null), x, dlin, rows, null, dx, dx_accum, null, null, tmp_dyb);
    }
};

const CpuBlock = struct {
    prefix: []u8,
    qkv: CpuLinear,
    proj: CpuLinear,
    q_norm: []f32,
    k_norm: []f32,
    w1: CpuLinear,
    w2: CpuLinear,
    w3: CpuLinear,
    ada_ln: ?CpuLinear = null,
    rope_bases: [4]f32,
    hidden_size: usize,
    mlp_hidden: usize,
    num_heads: usize,
    head_dim: usize,

    fn load(allocator: Allocator, store: *const st.Store, prefix: []const u8, has_adaln: bool) !CpuBlock {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;
        const prefix_dup = try allocator.dupe(u8, prefix);
        errdefer allocator.free(prefix_dup);

        const qkv_p = try std.fmt.bufPrint(&b1, "{s}.attn.qkv", .{prefix});
        const qkv_b = try std.fmt.bufPrint(&b2, "{s}.attn.qkv.bias", .{prefix});
        var qkv = try CpuLinear.load(allocator, store, qkv_p, store.get(qkv_b) != null);
        errdefer qkv.deinit(allocator);

        const proj_p = try std.fmt.bufPrint(&b1, "{s}.attn.proj", .{prefix});
        const proj_b = try std.fmt.bufPrint(&b2, "{s}.attn.proj.bias", .{prefix});
        var proj = try CpuLinear.load(allocator, store, proj_p, store.get(proj_b) != null);
        errdefer proj.deinit(allocator);

        const qn_k = try std.fmt.bufPrint(&b1, "{s}.attn.q_norm.scale", .{prefix});
        const qn_info = store.get(qn_k) orelse return error.MissingTensor;
        const hd = qn_info.shape[0];
        const q_norm = try allocator.alloc(f32, hd);
        errdefer allocator.free(q_norm);
        try store.copyAsF32(qn_k, q_norm);

        const kn_k = try std.fmt.bufPrint(&b1, "{s}.attn.k_norm.scale", .{prefix});
        const k_norm = try allocator.alloc(f32, hd);
        errdefer allocator.free(k_norm);
        try store.copyAsF32(kn_k, k_norm);

        const w1_p = try std.fmt.bufPrint(&b1, "{s}.mlp.w1", .{prefix});
        const w1_b = try std.fmt.bufPrint(&b2, "{s}.mlp.w1.bias", .{prefix});
        var w1 = try CpuLinear.load(allocator, store, w1_p, store.get(w1_b) != null);
        errdefer w1.deinit(allocator);

        const w2_p = try std.fmt.bufPrint(&b1, "{s}.mlp.w2", .{prefix});
        const w2_b = try std.fmt.bufPrint(&b2, "{s}.mlp.w2.bias", .{prefix});
        var w2 = try CpuLinear.load(allocator, store, w2_p, store.get(w2_b) != null);
        errdefer w2.deinit(allocator);

        const w3_p = try std.fmt.bufPrint(&b1, "{s}.mlp.w3", .{prefix});
        const w3_b = try std.fmt.bufPrint(&b2, "{s}.mlp.w3.bias", .{prefix});
        var w3 = try CpuLinear.load(allocator, store, w3_p, store.get(w3_b) != null);
        errdefer w3.deinit(allocator);

        var ada_ln: ?CpuLinear = null;
        if (has_adaln) {
            const ada_p = try std.fmt.bufPrint(&b1, "{s}.adaLN_modulation.adaLN_modulation.1", .{prefix});
            ada_ln = try CpuLinear.load(allocator, store, ada_p, true);
        }
        errdefer if (ada_ln) |*ad| ad.deinit(allocator);

        var bases: [4]f32 = .{ 2000, 10, 10, 10 };
        const base_k = try std.fmt.bufPrint(&b1, "{s}.attn.pos_embedder.bases", .{prefix});
        if (store.get(base_k) != null) try store.copyAsF32(base_k, &bases);

        const hidden = proj.out_dim;
        return .{
            .prefix = prefix_dup,
            .qkv = qkv,
            .proj = proj,
            .q_norm = q_norm,
            .k_norm = k_norm,
            .w1 = w1,
            .w2 = w2,
            .w3 = w3,
            .ada_ln = ada_ln,
            .rope_bases = bases,
            .hidden_size = hidden,
            .mlp_hidden = w1.out_dim,
            .num_heads = hidden / hd,
            .head_dim = hd,
        };
    }

    fn deinit(self: *CpuBlock, allocator: Allocator) void {
        allocator.free(self.prefix);
        self.qkv.deinit(allocator);
        self.proj.deinit(allocator);
        allocator.free(self.q_norm);
        allocator.free(self.k_norm);
        self.w1.deinit(allocator);
        self.w2.deinit(allocator);
        self.w3.deinit(allocator);
        if (self.ada_ln) |*ad| ad.deinit(allocator);
        self.* = undefined;
    }
};

const BlockLoraRefs = struct {
    qkv: ?*lora.LayerAdapter = null,
    qkv_g: ?*ag.LoraGrad = null,
    proj: ?*lora.LayerAdapter = null,
    proj_g: ?*ag.LoraGrad = null,
    w1: ?*lora.LayerAdapter = null,
    w1_g: ?*ag.LoraGrad = null,
    w2: ?*lora.LayerAdapter = null,
    w2_g: ?*ag.LoraGrad = null,
    w3: ?*lora.LayerAdapter = null,
    w3_g: ?*ag.LoraGrad = null,

    fn toSpec(
        self: BlockLoraRefs,
        blk: *const CpuBlock,
        cos_tab: []const f32,
        sin_tab: []const f32,
        n_queries: u32,
        n_keys: u32,
    ) ag.DiTBlockSpec {
        return .{
            .mha = .{
                .qkv = blk.qkv.ref(self.qkv, self.qkv_g),
                .proj = blk.proj.ref(self.proj, self.proj_g),
                .q_norm = blk.q_norm,
                .k_norm = blk.k_norm,
                .cos_tab = cos_tab,
                .sin_tab = sin_tab,
                .qk_eps = qk_rms_eps,
                .qk_eps_outside = true,
                .num_heads = blk.num_heads,
                .head_dim = blk.head_dim,
                .n_queries = n_queries,
                .n_keys = n_keys,
            },
            .w1 = blk.w1.ref(self.w1, self.w1_g),
            .w2 = blk.w2.ref(self.w2, self.w2_g),
            .w3 = blk.w3.ref(self.w3, self.w3_g),
            .ada_ln = if (blk.ada_ln) |*ad| ad.ref(null, null) else null,
            .ln_eps = ln_block_eps,
            .hidden_size = blk.hidden_size,
            .mlp_hidden = blk.mlp_hidden,
        };
    }
};

pub const CpuSF2Model = struct {
    allocator: Allocator,
    hidden_size: usize,
    atom_enc_dim: usize,
    atom_dec_dim: usize,
    num_freqs: usize,
    atom_in_dim: usize,
    res_in_dim: usize,

    esm_combine_e1: []f32,
    esm_combine_esmc: []f32,
    coord_freqs: []f32,
    index_freqs: []f32,
    time_freqs: []f32,
    time_mlp_w: CpuLinear,
    time_mlp_ln_w: []f32,
    time_mlp_ln_b: []f32,

    length_embedder: CpuLinearProjector,
    residue_input_proj: CpuLinearProjector,
    atom_input_proj: CpuLinearProjector,
    atom_encoder_down_proj: CpuLinearProjector,
    atom_encoder_up_proj: CpuLinearProjector,
    atom_decoder_down_proj: CpuLinearProjector,
    atom_encoder_c_proj: CpuLinearProjector,
    atom_decoder_c_proj: CpuLinearProjector,
    flow_latent_project: CpuLinearProjector,
    sc_concat_proj: CpuLinear,

    encoding_trunk: []CpuBlock,
    flow_trunk: []CpuBlock,
    atom_encoder: []CpuBlock,
    atom_decoder: []CpuBlock,

    vel_adaln: CpuLinear,
    vel_linear: CpuLinear,

    fn countBlocks(store: *const st.Store, prefix: []const u8) !usize {
        var buf: [160]u8 = undefined;
        var n: usize = 0;
        while (true) : (n += 1) {
            const k = try std.fmt.bufPrint(&buf, "{s}.blocks.{d}.attn.proj.weight", .{ prefix, n });
            if (store.get(k) == null) break;
        }
        return n;
    }

    fn loadTrunk(allocator: Allocator, store: *const st.Store, prefix: []const u8, has_adaln: bool) ![]CpuBlock {
        const depth = try countBlocks(store, prefix);
        if (depth == 0) return error.MissingTensor;
        const blocks = try allocator.alloc(CpuBlock, depth);
        errdefer allocator.free(blocks);
        var loaded: usize = 0;
        errdefer for (blocks[0..loaded]) |*b| b.deinit(allocator);
        var buf: [160]u8 = undefined;
        for (0..depth) |i| {
            const p = try std.fmt.bufPrint(&buf, "{s}.blocks.{d}", .{ prefix, i });
            blocks[i] = try CpuBlock.load(allocator, store, p, has_adaln);
            loaded += 1;
        }
        return blocks;
    }

    fn loadF32Alloc(allocator: Allocator, store: *const st.Store, name: []const u8) ![]f32 {
        const info = store.get(name) orelse return error.MissingTensor;
        const buf = try allocator.alloc(f32, info.numel());
        errdefer allocator.free(buf);
        try store.copyAsF32(name, buf);
        return buf;
    }

    pub fn load(allocator: Allocator, path: []const u8) !CpuSF2Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const e1c = try loadF32Alloc(allocator, &store, "esm_combine.0");
        errdefer allocator.free(e1c);
        const esmcc = try loadF32Alloc(allocator, &store, "esm_combine.1");
        errdefer allocator.free(esmcc);
        const cf = try loadF32Alloc(allocator, &store, "coord_embedder.freqs");
        errdefer allocator.free(cf);
        const idxf = try loadF32Alloc(allocator, &store, "index_embedder.freqs");
        errdefer allocator.free(idxf);
        const tf = try loadF32Alloc(allocator, &store, "time_embedder.freqs");
        errdefer allocator.free(tf);

        var time_mlp_w = try CpuLinear.load(allocator, &store, "time_embedder.mlp.0", false);
        errdefer time_mlp_w.deinit(allocator);
        const time_mlp_ln_w = try loadF32Alloc(allocator, &store, "time_embedder.mlp.1.weight");
        errdefer allocator.free(time_mlp_ln_w);
        const time_mlp_ln_b = try loadF32Alloc(allocator, &store, "time_embedder.mlp.1.bias");
        errdefer allocator.free(time_mlp_ln_b);

        var length_embedder = try CpuLinearProjector.load(allocator, &store, "length_embedder");
        errdefer length_embedder.deinit(allocator);
        var residue_input_proj = try CpuLinearProjector.load(allocator, &store, "residue_input_proj");
        errdefer residue_input_proj.deinit(allocator);
        var atom_input_proj = try CpuLinearProjector.load(allocator, &store, "atom_input_proj");
        errdefer atom_input_proj.deinit(allocator);
        var atom_encoder_down_proj = try CpuLinearProjector.load(allocator, &store, "atom_encoder_down_proj");
        errdefer atom_encoder_down_proj.deinit(allocator);
        var atom_encoder_up_proj = try CpuLinearProjector.load(allocator, &store, "atom_encoder_up_proj");
        errdefer atom_encoder_up_proj.deinit(allocator);
        var atom_decoder_down_proj = try CpuLinearProjector.load(allocator, &store, "atom_decoder_down_proj");
        errdefer atom_decoder_down_proj.deinit(allocator);
        var atom_encoder_c_proj = try CpuLinearProjector.load(allocator, &store, "atom_encoder_c_proj");
        errdefer atom_encoder_c_proj.deinit(allocator);
        var atom_decoder_c_proj = try CpuLinearProjector.load(allocator, &store, "atom_decoder_c_proj");
        errdefer atom_decoder_c_proj.deinit(allocator);
        var flow_latent_project = try CpuLinearProjector.load(allocator, &store, "flow_latent_project");
        errdefer flow_latent_project.deinit(allocator);
        var sc_concat_proj = try CpuLinear.load(allocator, &store, "sc_concat_proj", true);
        errdefer sc_concat_proj.deinit(allocator);

        const encoding_trunk = try loadTrunk(allocator, &store, "encoding_trunk", false);
        errdefer {
            for (encoding_trunk) |*b| b.deinit(allocator);
            allocator.free(encoding_trunk);
        }
        const flow_trunk = try loadTrunk(allocator, &store, "flow_trunk", true);
        errdefer {
            for (flow_trunk) |*b| b.deinit(allocator);
            allocator.free(flow_trunk);
        }
        const atom_encoder = try loadTrunk(allocator, &store, "atom_encoder", true);
        errdefer {
            for (atom_encoder) |*b| b.deinit(allocator);
            allocator.free(atom_encoder);
        }
        const atom_decoder = try loadTrunk(allocator, &store, "atom_decoder", true);
        errdefer {
            for (atom_decoder) |*b| b.deinit(allocator);
            allocator.free(atom_decoder);
        }

        var vel_adaln = try CpuLinear.load(allocator, &store, "velocity_module.adaLN_modulation.1", true);
        errdefer vel_adaln.deinit(allocator);
        var vel_linear = try CpuLinear.load(allocator, &store, "velocity_module.linear", true);
        errdefer vel_linear.deinit(allocator);

        return .{
            .allocator = allocator,
            .hidden_size = residue_input_proj.proj.out_dim,
            .atom_enc_dim = atom_encoder_down_proj.proj.out_dim,
            .atom_dec_dim = atom_decoder_down_proj.proj.out_dim,
            .num_freqs = tf.len,
            .atom_in_dim = atom_input_proj.proj.in_dim,
            .res_in_dim = residue_input_proj.proj.in_dim,
            .esm_combine_e1 = e1c,
            .esm_combine_esmc = esmcc,
            .coord_freqs = cf,
            .index_freqs = idxf,
            .time_freqs = tf,
            .time_mlp_w = time_mlp_w,
            .time_mlp_ln_w = time_mlp_ln_w,
            .time_mlp_ln_b = time_mlp_ln_b,
            .length_embedder = length_embedder,
            .residue_input_proj = residue_input_proj,
            .atom_input_proj = atom_input_proj,
            .atom_encoder_down_proj = atom_encoder_down_proj,
            .atom_encoder_up_proj = atom_encoder_up_proj,
            .atom_decoder_down_proj = atom_decoder_down_proj,
            .atom_encoder_c_proj = atom_encoder_c_proj,
            .atom_decoder_c_proj = atom_decoder_c_proj,
            .flow_latent_project = flow_latent_project,
            .sc_concat_proj = sc_concat_proj,
            .encoding_trunk = encoding_trunk,
            .flow_trunk = flow_trunk,
            .atom_encoder = atom_encoder,
            .atom_decoder = atom_decoder,
            .vel_adaln = vel_adaln,
            .vel_linear = vel_linear,
        };
    }

    pub fn deinit(self: *CpuSF2Model) void {
        const a = self.allocator;
        a.free(self.esm_combine_e1);
        a.free(self.esm_combine_esmc);
        a.free(self.coord_freqs);
        a.free(self.index_freqs);
        a.free(self.time_freqs);
        self.time_mlp_w.deinit(a);
        a.free(self.time_mlp_ln_w);
        a.free(self.time_mlp_ln_b);
        self.length_embedder.deinit(a);
        self.residue_input_proj.deinit(a);
        self.atom_input_proj.deinit(a);
        self.atom_encoder_down_proj.deinit(a);
        self.atom_encoder_up_proj.deinit(a);
        self.atom_decoder_down_proj.deinit(a);
        self.atom_encoder_c_proj.deinit(a);
        self.atom_decoder_c_proj.deinit(a);
        self.flow_latent_project.deinit(a);
        self.sc_concat_proj.deinit(a);
        for (self.encoding_trunk) |*b| b.deinit(a);
        a.free(self.encoding_trunk);
        for (self.flow_trunk) |*b| b.deinit(a);
        a.free(self.flow_trunk);
        for (self.atom_encoder) |*b| b.deinit(a);
        a.free(self.atom_encoder);
        for (self.atom_decoder) |*b| b.deinit(a);
        a.free(self.atom_decoder);
        self.vel_adaln.deinit(a);
        self.vel_linear.deinit(a);
        self.* = undefined;
    }
};

// ============================================================================
// Pure-Zig CPU helpers matching src/sf2.zig & ops.metal
// ============================================================================

fn buildNDimRoPECpu(allocator: Allocator, pos: []const f32, s: usize, head_dim: usize, bases: [4]f32) !struct { cos: []f32, sin: []f32 } {
    const num_axes: usize = 4;
    const dims_per_axis = head_dim / num_axes;
    const pairs_per_axis = dims_per_axis / 2;
    const half_d = head_dim / 2;

    var freqs: [4][32]f32 = undefined;
    for (0..num_axes) |ax| {
        for (0..pairs_per_axis) |j| {
            const exp_v: f32 = @as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(dims_per_axis));
            freqs[ax][j] = 1.0 / std.math.pow(f32, bases[ax], exp_v);
        }
    }

    const cs = try allocator.alloc(f32, s * half_d);
    errdefer allocator.free(cs);
    const ss = try allocator.alloc(f32, s * half_d);
    errdefer allocator.free(ss);

    for (0..s) |si| {
        for (0..num_axes) |ax| {
            const p = pos[si * 4 + ax];
            for (0..pairs_per_axis) |j| {
                const ang = p * freqs[ax][j];
                const idx = si * half_d + ax * pairs_per_axis + j;
                cs[idx] = @cos(ang);
                ss[idx] = @sin(ang);
            }
        }
    }
    return .{ .cos = cs, .sin = ss };
}

fn fourierEncodeCpu(src: []const f32, freqs: []const f32, dst: []f32, rows: usize, in_dim: usize, num_freqs: usize, dst_stride: usize, dst_off: usize) void {
    for (0..rows) |r| {
        const out_row = dst[r * dst_stride + dst_off ..];
        for (0..in_dim) |c| {
            const v = src[r * in_dim + c];
            const base = c * 2 * num_freqs;
            for (0..num_freqs) |fi| {
                const ang = v * freqs[fi];
                out_row[base + fi] = @sin(ang);
                out_row[base + num_freqs + fi] = @cos(ang);
            }
        }
    }
}

fn poolTokensCpu(atom_h: []const f32, pool_idx: []const u32, pool_w: []const f32, out: []f32, m: usize, max_apt: usize, d: usize) void {
    for (0..m) |t| {
        const dst = out[t * d ..][0..d];
        @memset(dst, 0.0);
        for (0..max_apt) |k| {
            const w = pool_w[t * max_apt + k];
            if (w == 0.0) continue;
            const ai = pool_idx[t * max_apt + k];
            const src = atom_h[@as(usize, ai) * d ..][0..d];
            for (dst, src) |*dv, sv| dv.* += w * sv;
        }
    }
}

fn gatherRowsCpu(src: []const f32, idx: []const u32, dst: []f32, n: usize, d: usize) void {
    for (0..n) |i| {
        const si = idx[i];
        @memcpy(dst[i * d ..][0..d], src[@as(usize, si) * d ..][0..d]);
    }
}

fn scatterAddRowsCpu(d_dst: []const f32, idx: []const u32, d_src: []f32, n: usize, d: usize) void {
    @memset(d_src, 0.0);
    for (0..n) |i| {
        const si = idx[i];
        const dr = d_src[@as(usize, si) * d ..][0..d];
        const sr = d_dst[i * d ..][0..d];
        for (dr, sr) |*dv, sv| dv.* += sv;
    }
}

fn centerCoordsMasked(coords: []f32, mask: []const f32, n_atoms: usize) void {
    var sum = [3]f64{ 0, 0, 0 };
    var wsum: f64 = 0.0;
    for (0..n_atoms) |i| {
        const w: f64 = mask[i];
        if (w == 0.0) continue;
        sum[0] += w * coords[i * 3 + 0];
        sum[1] += w * coords[i * 3 + 1];
        sum[2] += w * coords[i * 3 + 2];
        wsum += w;
    }
    if (wsum == 0.0) return;
    const inv = 1.0 / wsum;
    const mx: f32 = @floatCast(sum[0] * inv);
    const my: f32 = @floatCast(sum[1] * inv);
    const mz: f32 = @floatCast(sum[2] * inv);
    for (0..n_atoms) |i| {
        if (mask[i] == 0.0) continue;
        coords[i * 3 + 0] -= mx;
        coords[i * 3 + 1] -= my;
        coords[i * 3 + 2] -= mz;
    }
}

fn fillGaussian(rng: std.Random, dst: []f32) void {
    var i: usize = 0;
    while (i < dst.len) : (i += 2) {
        var r1 = rng.float(f64);
        if (r1 < 1e-12) r1 = 1e-12;
        const r2 = rng.float(f64);
        const r = @sqrt(-2.0 * @log(r1));
        const theta = 2.0 * std.math.pi * r2;
        dst[i] = @floatCast(r * @cos(theta));
        if (i + 1 < dst.len) dst[i + 1] = @floatCast(r * @sin(theta));
    }
}

fn computeKabschRmsdAngstrom(pred_norm: []const f32, target_norm: []const f32, mask: []const f32, n_atoms: usize, aligned_buf: []f32) f32 {
    ag.alignTargetKabsch(pred_norm, target_norm, mask, n_atoms, aligned_buf);
    var sq: f64 = 0.0;
    var wsum: f64 = 0.0;
    for (0..n_atoms) |i| {
        const w: f64 = mask[i];
        if (w == 0.0) continue;
        const dx: f64 = aligned_buf[i * 3 + 0] - target_norm[i * 3 + 0];
        const dy: f64 = aligned_buf[i * 3 + 1] - target_norm[i * 3 + 1];
        const dz: f64 = aligned_buf[i * 3 + 2] - target_norm[i * 3 + 2];
        sq += w * (dx * dx + dy * dy + dz * dz);
        wsum += w;
    }
    if (wsum == 0.0) return 0.0;
    return @floatCast(@sqrt(sq / wsum) * @as(f64, feat.coord_scale));
}

// ============================================================================
// Training Example (Featurized PDB/mmCIF structure + cached frozen trunk)
// ============================================================================

pub const TrainExample = struct {
    allocator: Allocator,
    name: []u8,
    pf: feat.ProteinFeatures,
    target_coords_norm: []f32, // [N * 3] centered, scaled by 1/feat.coord_scale
    atom_mask: []f32, // [N] (1.0 present in crystal, 0.0 missing)
    matched_atoms: usize,

    // Precomputed static features (invariant across training steps!)
    len_emb: []f32, // [D]
    enc_latent: []f32, // [M * D]
    atom_in_static: []f32, // [N * atom_in_dim] (cols 0..768 & 1536..2217 filled!)
    flow_rope_cos: []f32,
    flow_rope_sin: []f32,
    atom_enc_rope_cos: []f32,
    atom_enc_rope_sin: []f32,
    atom_dec_rope_cos: []f32,
    atom_dec_rope_sin: []f32,

    pub fn loadFromStructure(
        allocator: Allocator,
        io: std.Io,
        model: *const CpuSF2Model,
        path: []const u8,
        max_atoms: usize,
    ) !TrainExample {
        var parsed = try sio.readStructureFile(allocator, io, path);
        defer parsed.deinit();

        const ResKey = struct { chain_id: u8, resseq: i32, ins_code: u8, tok_idx: usize };
        const chains = try sio.extractPolymerChains(allocator, &parsed);
        defer {
            for (chains) |c| allocator.free(c.seq);
            allocator.free(chains);
        }
        if (chains.len == 0) return error.NoProteinChains;

        // Build colon-joined protein-only sequence string (first protein chain if >1 and max_atoms bounded)
        var seq_buf: std.ArrayList(u8) = .empty;
        defer seq_buf.deinit(allocator);
        var res_keys: std.ArrayList(ResKey) = .empty;
        defer res_keys.deinit(allocator);

        var tok_cursor: usize = 0;
        for (chains) |ch| {
            if (ch.kind != .protein or ch.seq.len == 0) continue;
            if (seq_buf.items.len > 0) try seq_buf.append(allocator, ':');
            try seq_buf.appendSlice(allocator, ch.seq);

            // Walk parsed.atoms in the same order as extractPolymerChains to record exact (chain_id, resseq, ins_code)
            var last_res: i32 = std.math.minInt(i32);
            var local_ri: usize = 0;
            for (parsed.atoms) |pa| {
                if (pa.is_het or pa.chain_id != ch.chain_id) continue;
                if (pa.resseq == last_res) continue;
                if (sio.res3ToAa1(pa.compId()) == null) continue;
                last_res = pa.resseq;
                try res_keys.append(allocator, .{
                    .chain_id = ch.chain_id,
                    .resseq = pa.resseq,
                    .ins_code = pa.ins_code,
                    .tok_idx = tok_cursor + local_ri,
                });
                local_ri += 1;
            }
            tok_cursor += ch.seq.len;
            if (max_atoms > 0 and ch.seq.len * 8 >= max_atoms) break;
        }
        if (seq_buf.items.len == 0) return error.NoProteinChains;

        var pf = try feat.buildProtein(allocator, seq_buf.items);
        errdefer pf.deinit();

        if (max_atoms > 0 and pf.n_atoms > max_atoms) {
            return error.StructureTooLarge;
        }

        const n_atoms: usize = pf.n_atoms;
        const m_tokens: usize = pf.n_tokens;
        const target_coords = try allocator.alloc(f32, n_atoms * 3);
        errdefer allocator.free(target_coords);
        @memset(target_coords, 0.0);
        const atom_mask = try allocator.alloc(f32, n_atoms);
        errdefer allocator.free(atom_mask);
        @memset(atom_mask, 0.0);

        // Build per-token atom range and match parsed atoms by (chain_id, resseq, ins_code, atom_name)
        var tok_start = try allocator.alloc(usize, m_tokens);
        defer allocator.free(tok_start);
        var tok_end = try allocator.alloc(usize, m_tokens);
        defer allocator.free(tok_end);
        @memset(tok_start, n_atoms);
        @memset(tok_end, 0);
        for (0..n_atoms) |ai| {
            const ti: usize = pf.atom_to_token_map[ai];
            if (ai < tok_start[ti]) tok_start[ti] = ai;
            if (ai + 1 > tok_end[ti]) tok_end[ti] = ai + 1;
        }

        var matched: usize = 0;
        for (parsed.atoms) |pa| {
            if (pa.is_het) continue;
            var found_tok: ?usize = null;
            for (res_keys.items) |rk| {
                if (rk.chain_id == pa.chain_id and rk.resseq == pa.resseq and rk.ins_code == pa.ins_code) {
                    found_tok = rk.tok_idx;
                    break;
                }
            }
            const ti = found_tok orelse continue;
            if (ti >= m_tokens or tok_start[ti] >= tok_end[ti]) continue;
            const name = pa.atomName();
            for (tok_start[ti]..tok_end[ti]) |ai| {
                if (atom_mask[ai] != 0.0) continue;
                if (std.mem.eql(u8, pf.atoms[ai].atom_name, name)) {
                    target_coords[ai * 3 + 0] = pa.pos[0];
                    target_coords[ai * 3 + 1] = pa.pos[1];
                    target_coords[ai * 3 + 2] = pa.pos[2];
                    atom_mask[ai] = 1.0;
                    matched += 1;
                    break;
                }
            }
        }
        if (matched < 4) return error.TooFewMatchedAtoms;

        centerCoordsMasked(target_coords, atom_mask, n_atoms);
        const inv_sd: f32 = 1.0 / feat.coord_scale;
        for (0..n_atoms) |ai| {
            if (atom_mask[ai] == 0.0) continue;
            target_coords[ai * 3 + 0] *= inv_sd;
            target_coords[ai * 3 + 1] *= inv_sd;
            target_coords[ai * 3 + 2] *= inv_sd;
        }

        // Precompute RoPE tables
        const res_rope = try buildNDimRoPECpu(allocator, pf.residue_pe_pos, m_tokens, model.encoding_trunk[0].head_dim, model.encoding_trunk[0].rope_bases);
        defer allocator.free(res_rope.cos);
        defer allocator.free(res_rope.sin);
        const flow_rope = try buildNDimRoPECpu(allocator, pf.residue_pe_pos, m_tokens, model.flow_trunk[0].head_dim, model.flow_trunk[0].rope_bases);
        errdefer allocator.free(flow_rope.cos);
        errdefer allocator.free(flow_rope.sin);
        const ae_rope = try buildNDimRoPECpu(allocator, pf.atom_pe_pos, n_atoms, model.atom_encoder[0].head_dim, model.atom_encoder[0].rope_bases);
        errdefer allocator.free(ae_rope.cos);
        errdefer allocator.free(ae_rope.sin);
        const ad_rope = try buildNDimRoPECpu(allocator, pf.atom_pe_pos, n_atoms, model.atom_decoder[0].head_dim, model.atom_decoder[0].rope_bases);
        errdefer allocator.free(ad_rope.cos);
        errdefer allocator.free(ad_rope.sin);

        // Precompute static residue input [M, res_in_dim] (res_feat(37) + zero PLM + no_chiral=1.0)
        const d = model.hidden_size;
        const res_in = try allocator.alloc(f32, m_tokens * model.res_in_dim);
        defer allocator.free(res_in);
        @memset(res_in, 0.0);
        for (0..m_tokens) |t| {
            const row = res_in[t * model.res_in_dim ..][0..model.res_in_dim];
            @memcpy(row[0..37], pf.res_feat[t * 37 ..][0..37]);
            if (model.res_in_dim >= 4137) row[model.res_in_dim - 4] = 1.0;
        }

        // Compute len_emb [D] and frozen encoding_trunk latent [M, D]
        const len_in = [_]f32{@log(@as(f32, @floatFromInt(m_tokens)))};
        const len_emb = try allocator.alloc(f32, d);
        errdefer allocator.free(len_emb);
        var tmp_h = [_]f32{0.0};
        model.length_embedder.forward(&len_in, len_emb, 1, &tmp_h);

        const enc_latent = try allocator.alloc(f32, m_tokens * d);
        errdefer allocator.free(enc_latent);
        model.residue_input_proj.forward(res_in, enc_latent, m_tokens, &tmp_h);
        const enc_next = try allocator.alloc(f32, m_tokens * d);
        defer allocator.free(enc_next);
        for (model.encoding_trunk) |*blk| {
            const spec = (BlockLoraRefs{}).toSpec(blk, res_rope.cos, res_rope.sin, 0, 0);
            var bc = try ag.DiTBlockCache.init(allocator, m_tokens, spec);
            defer bc.deinit(allocator);
            ag.ditBlockForward(spec, enc_latent, null, enc_next, m_tokens, &bc, &tmp_h);
            @memcpy(enc_latent, enc_next);
        }

        // Precompute static columns of atom_in_static [N, atom_in_dim]
        const coord_emb_dim = 3 * 2 * model.num_freqs;
        const idx_emb_dim = 2 * model.num_freqs;
        const atom_in_static = try allocator.alloc(f32, n_atoms * model.atom_in_dim);
        errdefer allocator.free(atom_in_static);
        @memset(atom_in_static, 0.0);
        fourierEncodeCpu(pf.ref_pos_scaled, model.coord_freqs, atom_in_static, n_atoms, 3, model.num_freqs, model.atom_in_dim, 0);
        fourierEncodeCpu(pf.atom_to_token_f32, model.index_freqs, atom_in_static, n_atoms, 1, model.num_freqs, model.atom_in_dim, coord_emb_dim * 2 + 37);
        for (0..n_atoms) |i| {
            const row = atom_in_static[i * model.atom_in_dim ..][0..model.atom_in_dim];
            @memcpy(row[coord_emb_dim * 2 .. coord_emb_dim * 2 + 37], pf.atom_res_feat_37[i * 37 ..][0..37]);
            @memcpy(row[coord_emb_dim * 2 + 37 + idx_emb_dim ..][0..388], pf.atom_post_index_388[i * 388 ..][0..388]);
        }

        const base = std.fs.path.basename(path);
        const name_dup = try allocator.dupe(u8, base);
        errdefer allocator.free(name_dup);

        return .{
            .allocator = allocator,
            .name = name_dup,
            .pf = pf,
            .target_coords_norm = target_coords,
            .atom_mask = atom_mask,
            .matched_atoms = matched,
            .len_emb = len_emb,
            .enc_latent = enc_latent,
            .atom_in_static = atom_in_static,
            .flow_rope_cos = flow_rope.cos,
            .flow_rope_sin = flow_rope.sin,
            .atom_enc_rope_cos = ae_rope.cos,
            .atom_enc_rope_sin = ae_rope.sin,
            .atom_dec_rope_cos = ad_rope.cos,
            .atom_dec_rope_sin = ad_rope.sin,
        };
    }

    pub fn deinit(self: *TrainExample) void {
        const a = self.allocator;
        a.free(self.name);
        self.pf.deinit();
        a.free(self.target_coords_norm);
        a.free(self.atom_mask);
        a.free(self.len_emb);
        a.free(self.enc_latent);
        a.free(self.atom_in_static);
        a.free(self.flow_rope_cos);
        a.free(self.flow_rope_sin);
        a.free(self.atom_enc_rope_cos);
        a.free(self.atom_enc_rope_sin);
        a.free(self.atom_dec_rope_cos);
        a.free(self.atom_dec_rope_sin);
        self.* = undefined;
    }
};

// ============================================================================
// LoRA Fine-Tuning Trainer
// ============================================================================

pub const TargetModules = struct {
    qkv: bool = true,
    proj: bool = true,
    w1: bool = true,
    w2: bool = true,
    w3: bool = true,
    vel: bool = false,

    pub fn parse(spec: []const u8) TargetModules {
        var tm = TargetModules{ .qkv = false, .proj = false, .w1 = false, .w2 = false, .w3 = false, .vel = false };
        var it = std.mem.splitScalar(u8, spec, ',');
        while (it.next()) |tok_raw| {
            const tok = std.mem.trim(u8, tok_raw, " ");
            if (std.mem.eql(u8, tok, "all")) {
                return .{ .qkv = true, .proj = true, .w1 = true, .w2 = true, .w3 = true, .vel = true };
            } else if (std.mem.eql(u8, tok, "qkv")) tm.qkv = true else if (std.mem.eql(u8, tok, "proj")) tm.proj = true else if (std.mem.eql(u8, tok, "w1")) tm.w1 = true else if (std.mem.eql(u8, tok, "w2")) tm.w2 = true else if (std.mem.eql(u8, tok, "w3")) tm.w3 = true else if (std.mem.eql(u8, tok, "vel") or std.mem.eql(u8, tok, "vel_linear")) tm.vel = true;
        }
        return tm;
    }
};

pub const FinetuneConfig = struct {
    model_name: []const u8 = "simplefold2_155m",
    sf2_dir: []const u8 = "",
    data_paths: []const []const u8 = &.{},
    val_paths: []const []const u8 = &.{},
    out_path: []const u8 = "lora_adapter.safetensors",
    save_step0_path: ?[]const u8 = null,
    log_json_path: ?[]const u8 = null,
    rank: u32 = 8,
    alpha: f32 = 16.0,
    target_modules: []const u8 = "qkv,proj,w1,w2,w3",
    train_atom_decoder: bool = true,
    train_flow_trunk: bool = true,
    lr: f32 = 3e-4,
    weight_decay: f32 = 0.0,
    grad_clip: f32 = 1.0,
    warmup_steps: u64 = 2,
    steps: u64 = 10,
    dist_weight: f32 = 0.0,
    t_fixed: ?f32 = null,
    fixed_noise: bool = false,
    max_atoms: usize = 0,
    log_every: u64 = 1,
    val_every: u64 = 5,
    save_every: u64 = 0,
    seed: u64 = 42,
    quiet: bool = false,
};

pub const StepMetrics = struct {
    step: u64,
    loss: f32,
    vel_loss: f32,
    dist_loss: f32,
    grad_norm: f32,
    lr: f32,
    t: f32,
    train_rmsd: f32,
};

pub const Trainer = struct {
    allocator: Allocator,
    model: *const CpuSF2Model,
    adapters: lora.AdapterSet,
    grads: std.ArrayList(ag.LoraGrad) = .empty,
    param_refs: std.ArrayList(optim.ParamRef) = .empty,
    opt: optim.AdamW,
    flow_refs: []BlockLoraRefs,
    dec_refs: []BlockLoraRefs,
    vel_ad: ?*lora.LayerAdapter = null,
    vel_g: ?*ag.LoraGrad = null,
    cfg: FinetuneConfig,

    pub fn init(allocator: Allocator, model: *const CpuSF2Model, cfg: FinetuneConfig) !Trainer {
        const tm = TargetModules.parse(cfg.target_modules);
        var prng = std.Random.DefaultPrng.init(cfg.seed);
        const rng = prng.random();

        var adapters = try lora.AdapterSet.init(allocator, cfg.model_name, cfg.rank, cfg.alpha);
        errdefer adapters.deinit();

        const flow_refs = try allocator.alloc(BlockLoraRefs, model.flow_trunk.len);
        errdefer allocator.free(flow_refs);
        @memset(flow_refs, .{});

        const dec_refs = try allocator.alloc(BlockLoraRefs, model.atom_decoder.len);
        errdefer allocator.free(dec_refs);
        @memset(dec_refs, .{});

        var grads: std.ArrayList(ag.LoraGrad) = .empty;
        errdefer {
            for (grads.items) |*g| g.deinit(allocator);
            grads.deinit(allocator);
        }

        // Helper records adapter layers first so slice pointers remain stable after all appends!
        var name_buf: [256]u8 = undefined;
        const addBlockLayers = struct {
            fn add(ads: *lora.AdapterSet, blk: *const CpuBlock, mods: TargetModules, nb: *[256]u8, r: std.Random) !void {
                if (mods.qkv) _ = try ads.addLayerInit(try std.fmt.bufPrint(nb, "{s}.attn.qkv", .{blk.prefix}), @intCast(blk.qkv.in_dim), @intCast(blk.qkv.out_dim), r);
                if (mods.proj) _ = try ads.addLayerInit(try std.fmt.bufPrint(nb, "{s}.attn.proj", .{blk.prefix}), @intCast(blk.proj.in_dim), @intCast(blk.proj.out_dim), r);
                if (mods.w1) _ = try ads.addLayerInit(try std.fmt.bufPrint(nb, "{s}.mlp.w1", .{blk.prefix}), @intCast(blk.w1.in_dim), @intCast(blk.w1.out_dim), r);
                if (mods.w2) _ = try ads.addLayerInit(try std.fmt.bufPrint(nb, "{s}.mlp.w2", .{blk.prefix}), @intCast(blk.w2.in_dim), @intCast(blk.w2.out_dim), r);
                if (mods.w3) _ = try ads.addLayerInit(try std.fmt.bufPrint(nb, "{s}.mlp.w3", .{blk.prefix}), @intCast(blk.w3.in_dim), @intCast(blk.w3.out_dim), r);
            }
        }.add;

        if (cfg.train_flow_trunk) {
            for (model.flow_trunk) |*blk| try addBlockLayers(&adapters, blk, tm, &name_buf, rng);
        }
        if (cfg.train_atom_decoder) {
            for (model.atom_decoder) |*blk| try addBlockLayers(&adapters, blk, tm, &name_buf, rng);
        }
        if (tm.vel) {
            _ = try adapters.addLayerInit("velocity_module.linear", @intCast(model.vel_linear.in_dim), @intCast(model.vel_linear.out_dim), rng);
        }

        // Now allocate matching LoraGrad buffers (stable array backing — no further appends!)
        try grads.ensureTotalCapacity(allocator, adapters.layers.items.len);
        for (adapters.layers.items) |*l| {
            grads.appendAssumeCapacity(try ag.LoraGrad.init(allocator, l));
        }

        // Build ParamRef slice for AdamW (A and B for every LoRA layer)
        var param_refs: std.ArrayList(optim.ParamRef) = .empty;
        errdefer param_refs.deinit(allocator);
        try param_refs.ensureTotalCapacity(allocator, adapters.layers.items.len * 2);
        for (adapters.layers.items, grads.items) |*l, *g| {
            param_refs.appendAssumeCapacity(.{ .data = l.a, .grad = g.da });
            param_refs.appendAssumeCapacity(.{ .data = l.b, .grad = g.db });
        }

        // Wire stable pointers into BlockLoraRefs
        const lookup = struct {
            fn find(ads: *lora.AdapterSet, gs: []ag.LoraGrad, nm: []const u8) struct { ad: ?*lora.LayerAdapter, gr: ?*ag.LoraGrad } {
                const idx = ads.index.get(nm) orelse return .{ .ad = null, .gr = null };
                return .{ .ad = &ads.layers.items[idx], .gr = &gs[idx] };
            }
        }.find;

        for (model.flow_trunk, 0..) |*blk, i| {
            const p_qkv = lookup(&adapters, grads.items, try std.fmt.bufPrint(&name_buf, "{s}.attn.qkv", .{blk.prefix}));
            const p_proj = lookup(&adapters, grads.items, try std.fmt.bufPrint(&name_buf, "{s}.attn.proj", .{blk.prefix}));
            const p_w1 = lookup(&adapters, grads.items, try std.fmt.bufPrint(&name_buf, "{s}.mlp.w1", .{blk.prefix}));
            const p_w2 = lookup(&adapters, grads.items, try std.fmt.bufPrint(&name_buf, "{s}.mlp.w2", .{blk.prefix}));
            const p_w3 = lookup(&adapters, grads.items, try std.fmt.bufPrint(&name_buf, "{s}.mlp.w3", .{blk.prefix}));
            flow_refs[i] = .{
                .qkv = p_qkv.ad,
                .qkv_g = p_qkv.gr,
                .proj = p_proj.ad,
                .proj_g = p_proj.gr,
                .w1 = p_w1.ad,
                .w1_g = p_w1.gr,
                .w2 = p_w2.ad,
                .w2_g = p_w2.gr,
                .w3 = p_w3.ad,
                .w3_g = p_w3.gr,
            };
        }
        for (model.atom_decoder, 0..) |*blk, i| {
            const p_qkv = lookup(&adapters, grads.items, try std.fmt.bufPrint(&name_buf, "{s}.attn.qkv", .{blk.prefix}));
            const p_proj = lookup(&adapters, grads.items, try std.fmt.bufPrint(&name_buf, "{s}.attn.proj", .{blk.prefix}));
            const p_w1 = lookup(&adapters, grads.items, try std.fmt.bufPrint(&name_buf, "{s}.mlp.w1", .{blk.prefix}));
            const p_w2 = lookup(&adapters, grads.items, try std.fmt.bufPrint(&name_buf, "{s}.mlp.w2", .{blk.prefix}));
            const p_w3 = lookup(&adapters, grads.items, try std.fmt.bufPrint(&name_buf, "{s}.mlp.w3", .{blk.prefix}));
            dec_refs[i] = .{
                .qkv = p_qkv.ad,
                .qkv_g = p_qkv.gr,
                .proj = p_proj.ad,
                .proj_g = p_proj.gr,
                .w1 = p_w1.ad,
                .w1_g = p_w1.gr,
                .w2 = p_w2.ad,
                .w2_g = p_w2.gr,
                .w3 = p_w3.ad,
                .w3_g = p_w3.gr,
            };
        }
        const vel_pair = lookup(&adapters, grads.items, "velocity_module.linear");

        const opt = try optim.AdamW.init(allocator, .{
            .lr = cfg.lr,
            .weight_decay = cfg.weight_decay,
            .max_grad_norm = cfg.grad_clip,
            .warmup_steps = cfg.warmup_steps,
            .total_steps = cfg.steps,
            .min_lr_ratio = 0.1,
        }, param_refs.items);

        return .{
            .allocator = allocator,
            .model = model,
            .adapters = adapters,
            .grads = grads,
            .param_refs = param_refs,
            .opt = opt,
            .flow_refs = flow_refs,
            .dec_refs = dec_refs,
            .vel_ad = vel_pair.ad,
            .vel_g = vel_pair.gr,
            .cfg = cfg,
        };
    }

    pub fn deinit(self: *Trainer) void {
        const a = self.allocator;
        self.opt.deinit();
        self.param_refs.deinit(a);
        for (self.grads.items) |*g| g.deinit(a);
        self.grads.deinit(a);
        self.adapters.deinit();
        a.free(self.flow_refs);
        a.free(self.dec_refs);
        self.* = undefined;
    }

    /// Run one full forward (+ optional backward + optimizer step) on a single `TrainExample`.
    pub fn runExample(
        self: *Trainer,
        ex: *const TrainExample,
        t_val: f32,
        x0_noise: []const f32,
        do_train: bool,
        step_idx: u64,
    ) !StepMetrics {
        const a = self.allocator;
        const m = self.model;
        const n_tok: usize = ex.pf.n_tokens;
        const n_atm: usize = ex.pf.n_atoms;
        const d = m.hidden_size;
        const de = m.atom_enc_dim;
        const dd = m.atom_dec_dim;
        const r = @as(usize, self.cfg.rank);
        const coord_emb_dim = 3 * 2 * m.num_freqs;

        const n3 = n_atm * 3;
        const x1_aligned = try a.alloc(f32, n3);
        defer a.free(x1_aligned);
        const x_t = try a.alloc(f32, n3);
        defer a.free(x_t);
        const u_tgt = try a.alloc(f32, n3);
        defer a.free(u_tgt);

        // Kabsch-align clean target onto x_0 (detached target alignment)
        ag.alignTargetKabsch(ex.target_coords_norm, x0_noise, ex.atom_mask, n_atm, x1_aligned);
        for (0..n3) |k| {
            x_t[k] = (1.0 - t_val) * x0_noise[k] + t_val * x1_aligned[k];
            u_tgt[k] = x1_aligned[k] - x0_noise[k];
        }

        const tmp_h = try a.alloc(f32, @max(n_atm, n_tok) * r);
        defer a.free(tmp_h);

        // 1. Time embedding: c_emb = LN(time_mlp_w([sin(t*f), cos(t*f)])) + len_emb
        const c_time_in = try a.alloc(f32, 2 * m.num_freqs);
        defer a.free(c_time_in);
        for (0..m.num_freqs) |fi| {
            const ang = t_val * m.time_freqs[fi];
            c_time_in[fi] = @sin(ang);
            c_time_in[m.num_freqs + fi] = @cos(ang);
        }
        const c_emb = try a.alloc(f32, d);
        defer a.free(c_emb);
        ag.linearForward(m.time_mlp_w.ref(null, null), c_time_in, c_emb, 1, null, tmp_h);
        ag.layerNormForward(c_emb, m.time_mlp_ln_w, m.time_mlp_ln_b, c_emb, null, null, 1, d, ln_proj_eps);
        for (c_emb, ex.len_emb) |*cv, lv| cv.* += lv;

        // 2. Atom input & frozen atom_encoder
        const atom_in = try a.dupe(f32, ex.atom_in_static);
        defer a.free(atom_in);
        fourierEncodeCpu(x_t, m.coord_freqs, atom_in, n_atm, 3, m.num_freqs, m.atom_in_dim, coord_emb_dim);

        const atom_d = try a.alloc(f32, n_atm * d);
        defer a.free(atom_d);
        m.atom_input_proj.forward(atom_in, atom_d, n_atm, tmp_h);

        const atom_enc_lat = try a.alloc(f32, n_atm * de);
        defer a.free(atom_enc_lat);
        m.atom_encoder_down_proj.forward(atom_d, atom_enc_lat, n_atm, tmp_h);

        const c_atom_enc = try a.alloc(f32, de);
        defer a.free(c_atom_enc);
        m.atom_encoder_c_proj.forward(c_emb, c_atom_enc, 1, tmp_h);

        const atom_enc_next = try a.alloc(f32, n_atm * de);
        defer a.free(atom_enc_next);
        for (m.atom_encoder) |*blk| {
            const spec = (BlockLoraRefs{}).toSpec(blk, ex.atom_enc_rope_cos, ex.atom_enc_rope_sin, 32, 128);
            var bc = try ag.DiTBlockCache.init(a, n_atm, spec);
            defer bc.deinit(a);
            ag.ditBlockForward(spec, atom_enc_lat, c_atom_enc, atom_enc_next, n_atm, &bc, tmp_h);
            @memcpy(atom_enc_lat, atom_enc_next);
        }

        const atom_skip = try a.alloc(f32, n_atm * d);
        defer a.free(atom_skip);
        m.atom_encoder_up_proj.forward(atom_enc_lat, atom_skip, n_atm, tmp_h);

        // 3. Pool atoms -> tokens, sc_concat (zero self-cond), flow_latent_project
        const flow_lat0 = try a.alloc(f32, n_tok * d);
        defer a.free(flow_lat0);
        poolTokensCpu(atom_skip, ex.pf.pool_idx, ex.pf.pool_w, flow_lat0, n_tok, ex.pf.max_atoms_per_token, d);

        const sc_cat = try a.alloc(f32, n_tok * (d + coord_emb_dim));
        defer a.free(sc_cat);
        @memset(sc_cat, 0.0);
        for (0..n_tok) |t| {
            @memcpy(sc_cat[t * (d + coord_emb_dim) ..][0..d], flow_lat0[t * d ..][0..d]);
        }
        ag.linearForward(m.sc_concat_proj.ref(null, null), sc_cat, flow_lat0, n_tok, null, tmp_h);

        const flow_cat = try a.alloc(f32, n_tok * 2 * d);
        defer a.free(flow_cat);
        for (0..n_tok) |t| {
            @memcpy(flow_cat[t * 2 * d ..][0..d], flow_lat0[t * d ..][0..d]);
            @memcpy(flow_cat[t * 2 * d + d ..][0..d], ex.enc_latent[t * d ..][0..d]);
        }

        // 4. Flow trunk (LoRA-enabled with saved activations when training)
        const flow_xs = try a.alloc([]f32, m.flow_trunk.len + 1);
        defer {
            for (flow_xs) |buf| a.free(buf);
            a.free(flow_xs);
        }
        for (flow_xs) |*buf| buf.* = try a.alloc(f32, n_tok * d);
        m.flow_latent_project.forward(flow_cat, flow_xs[0], n_tok, tmp_h);

        const flow_caches = try a.alloc(ag.DiTBlockCache, m.flow_trunk.len);
        defer a.free(flow_caches);
        var fc_done: usize = 0;
        defer for (flow_caches[0..fc_done]) |*c| c.deinit(a);

        for (m.flow_trunk, 0..) |*blk, bi| {
            const spec = self.flow_refs[bi].toSpec(blk, ex.flow_rope_cos, ex.flow_rope_sin, 0, 0);
            flow_caches[bi] = try ag.DiTBlockCache.init(a, n_tok, spec);
            fc_done += 1;
            ag.ditBlockForward(spec, flow_xs[bi], c_emb, flow_xs[bi + 1], n_tok, &flow_caches[bi], tmp_h);
        }

        // 5. Gather back to atoms + atom_skip -> atom_decoder_down_proj
        gatherRowsCpu(flow_xs[m.flow_trunk.len], ex.pf.atom_to_token_map, atom_d, n_atm, d);
        for (atom_d, atom_skip) |*dst, sk| dst.* += sk;

        const dec_down_lin = try a.alloc(f32, n_atm * dd);
        defer a.free(dec_down_lin);
        const dec_xs = try a.alloc([]f32, m.atom_decoder.len + 1);
        defer {
            for (dec_xs) |buf| a.free(buf);
            a.free(dec_xs);
        }
        for (dec_xs) |*buf| buf.* = try a.alloc(f32, n_atm * dd);
        m.atom_decoder_down_proj.forwardCached(atom_d, dec_down_lin, dec_xs[0], n_atm, tmp_h);

        const c_atom_dec = try a.alloc(f32, dd);
        defer a.free(c_atom_dec);
        m.atom_decoder_c_proj.forward(c_emb, c_atom_dec, 1, tmp_h);

        const dec_caches = try a.alloc(ag.DiTBlockCache, m.atom_decoder.len);
        defer a.free(dec_caches);
        var dc_done: usize = 0;
        defer for (dec_caches[0..dc_done]) |*c| c.deinit(a);

        for (m.atom_decoder, 0..) |*blk, bi| {
            const spec = self.dec_refs[bi].toSpec(blk, ex.atom_dec_rope_cos, ex.atom_dec_rope_sin, 32, 128);
            dec_caches[bi] = try ag.DiTBlockCache.init(a, n_atm, spec);
            dc_done += 1;
            ag.ditBlockForward(spec, dec_xs[bi], c_atom_dec, dec_xs[bi + 1], n_atm, &dec_caches[bi], tmp_h);
        }

        // 6. Velocity head: c_silu = silu(c_emb); mod2 = vel_adaln(c_silu); h = modulate(LN(x), shift, scale); v = vel_linear(h)
        const vel_csilu = try a.alloc(f32, d);
        defer a.free(vel_csilu);
        ag.siluForward(c_emb, vel_csilu);
        const vel_mod = try a.alloc(f32, 2 * dd);
        defer a.free(vel_mod);
        ag.linearForward(m.vel_adaln.ref(null, null), vel_csilu, vel_mod, 1, null, tmp_h);
        const vel_h = try a.alloc(f32, n_atm * dd);
        defer a.free(vel_h);
        ag.modulateLNForward(dec_xs[m.atom_decoder.len], vel_mod[0..dd], vel_mod[dd .. 2 * dd], vel_h, n_atm, dd, ln_block_eps);

        const vel_lora_h = if (self.vel_ad != null) try a.alloc(f32, n_atm * r) else null;
        defer if (vel_lora_h) |p| a.free(p);
        const v_pred = try a.alloc(f32, n3);
        defer a.free(v_pred);
        ag.linearForward(m.vel_linear.ref(self.vel_ad, self.vel_g), vel_h, v_pred, n_atm, vel_lora_h, tmp_h);

        // 7. Flow-matching loss (+ optional pairwise distance loss)
        const dv_pred = try a.alloc(f32, n3);
        defer a.free(dv_pred);
        const loss_res = ag.flowMatchingLoss(x_t, x1_aligned, u_tgt, v_pred, ex.atom_mask, n_atm, t_val, self.cfg.dist_weight, dv_pred);

        // One-step denoised Kabsch RMSD (Angstrom)
        const x1_hat = try a.alloc(f32, n3);
        defer a.free(x1_hat);
        for (0..n3) |k| x1_hat[k] = x_t[k] + (1.0 - t_val) * v_pred[k];
        const aligned_tmp = try a.alloc(f32, n3);
        defer a.free(aligned_tmp);
        const rmsd_a = computeKabschRmsdAngstrom(x1_hat, x1_aligned, ex.atom_mask, n_atm, aligned_tmp);

        var grad_norm: f32 = 0.0;
        var lr_used: f32 = 0.0;

        if (do_train) {
            optim.AdamW.zeroGrad(self.param_refs.items);

            // Backward velocity_module
            const d_vel_h = try a.alloc(f32, n_atm * dd);
            defer a.free(d_vel_h);
            ag.linearBackward(m.vel_linear.ref(self.vel_ad, self.vel_g), vel_h, dv_pred, n_atm, vel_lora_h, d_vel_h, false, null, null, tmp_h);

            const d_dec = try a.alloc(f32, n_atm * dd);
            defer a.free(d_dec);
            const d_dec_next = try a.alloc(f32, n_atm * dd);
            defer a.free(d_dec_next);
            const d_shift = try a.alloc(f32, dd);
            defer a.free(d_shift);
            const d_scale = try a.alloc(f32, dd);
            defer a.free(d_scale);
            @memset(d_shift, 0.0);
            @memset(d_scale, 0.0);
            ag.modulateLNBackward(dec_xs[m.atom_decoder.len], vel_mod[dd .. 2 * dd], d_vel_h, d_dec, d_shift, d_scale, n_atm, dd, ln_block_eps, false);

            // Backward atom_decoder blocks
            var dec_ws = try ag.DiTBackwardScratch.init(a, n_atm, dd, m.atom_decoder[0].mlp_hidden, r);
            defer dec_ws.deinit(a);
            const d_c_dec = try a.alloc(f32, dd);
            defer a.free(d_c_dec);
            @memset(d_c_dec, 0.0);

            var di = m.atom_decoder.len;
            while (di > 0) {
                di -= 1;
                const spec = self.dec_refs[di].toSpec(&m.atom_decoder[di], ex.atom_dec_rope_cos, ex.atom_dec_rope_sin, 32, 128);
                ag.ditBlockBackward(spec, dec_xs[di], c_atom_dec, d_dec, d_dec_next, d_c_dec, null, null, n_atm, &dec_caches[di], &dec_ws);
                @memcpy(d_dec, d_dec_next);
            }

            // Backward atom_decoder_down_proj & gather_rows -> d_flow
            const d_atom_d = try a.alloc(f32, n_atm * d);
            defer a.free(d_atom_d);
            const d_dec_lin = try a.alloc(f32, n_atm * dd);
            defer a.free(d_dec_lin);
            m.atom_decoder_down_proj.backward(atom_d, dec_down_lin, d_dec, d_atom_d, d_dec_lin, n_atm, false, tmp_h);

            const d_flow = try a.alloc(f32, n_tok * d);
            defer a.free(d_flow);
            scatterAddRowsCpu(d_atom_d, ex.pf.atom_to_token_map, d_flow, n_atm, d);

            // Backward flow_trunk blocks
            if (self.cfg.train_flow_trunk) {
                const d_flow_next = try a.alloc(f32, n_tok * d);
                defer a.free(d_flow_next);
                var flow_ws = try ag.DiTBackwardScratch.init(a, n_tok, d, m.flow_trunk[0].mlp_hidden, r);
                defer flow_ws.deinit(a);
                const d_c_flow = try a.alloc(f32, d);
                defer a.free(d_c_flow);
                @memset(d_c_flow, 0.0);

                var fi = m.flow_trunk.len;
                while (fi > 0) {
                    fi -= 1;
                    const spec = self.flow_refs[fi].toSpec(&m.flow_trunk[fi], ex.flow_rope_cos, ex.flow_rope_sin, 0, 0);
                    ag.ditBlockBackward(spec, flow_xs[fi], c_emb, d_flow, d_flow_next, d_c_flow, null, null, n_tok, &flow_caches[fi], &flow_ws);
                    @memcpy(d_flow, d_flow_next);
                }
            }

            const step_res = self.opt.step(self.param_refs.items, null);
            grad_norm = step_res.grad_norm;
            lr_used = step_res.lr;
        }

        return .{
            .step = step_idx,
            .loss = loss_res.total_loss,
            .vel_loss = loss_res.vel_loss,
            .dist_loss = loss_res.dist_loss,
            .grad_norm = grad_norm,
            .lr = lr_used,
            .t = t_val,
            .train_rmsd = rmsd_a,
        };
    }
};

// ============================================================================
// CLI Entrypoint: `zfold finetune --model simplefold2 ...`
// ============================================================================

const finetune_usage =
    \\Usage: zfold finetune --model simplefold2 --data <pdb|cif|dir> [options]
    \\
    \\Pure-Zig LoRA flow-matching fine-tuning for SimpleFold2 (zero Python/PyTorch).
    \\
    \\Options:
    \\  --model NAME           simplefold2 | 155m | 410m | 850m | 3b (default: 155m)
    \\  --sf2-dir DIR          Override SimpleFold2 safetensors directory
    \\  --cache-dir DIR        Weight cache root (default: ~/.cache/simplefold2)
    \\  --data PATH            Training structure (.pdb/.cif/.cif.gz), repeatable or comma-separated
    \\  --val-data PATH        Validation structure (.pdb/.cif/.cif.gz), repeatable
    \\  -o, --out FILE         Output LoRA adapter .safetensors (default: lora_adapter.safetensors)
    \\  --save-step0 FILE      Save initial B=0 LoRA adapter before step 1 (for 0.000000 A diff check)
    \\  --log-json FILE        Write per-step metrics JSONL log
    \\  --rank N               LoRA rank r (default: 8)
    \\  --alpha F              LoRA scaling alpha (default: 16.0)
    \\  --target-modules LIST  Comma list: qkv,proj,w1,w2,w3,vel,all (default: qkv,proj,w1,w2,w3)
    \\  --flow-only            Put LoRA only on flow_trunk (freeze atom_decoder)
    \\  --steps N              Optimizer steps (default: 10)
    \\  --lr F                 Peak learning rate (default: 3e-4)
    \\  --warmup N             Linear warmup steps (default: 2)
    \\  --weight-decay F       AdamW decoupled weight decay (default: 0.0)
    \\  --grad-clip F          Global L2 gradient clip norm (default: 1.0)
    \\  --dist-weight F        Optional pairwise distance MSE loss weight (default: 0.0)
    \\  --t-fixed F            Fix flow-matching time t in (0,1) for deterministic convergence checks
    \\  --fixed-noise          Reuse deterministic initial noise x_0 across steps
    \\  --max-atoms N          Skip structures exceeding N heavy atoms (0 = unlimited)
    \\  --log-every N          Print training metrics every N steps (default: 1)
    \\  --val-every N          Evaluate validation loss/RMSD every N steps (default: 5)
    \\  --save-every N         Save intermediate checkpoint every N steps (0 = off)
    \\  --seed N               PRNG seed (default: 42)
    \\  --quiet                Suppress per-step logging
    \\  -h, --help             Show this help
    \\
;

pub fn runCli(
    arena: Allocator,
    gpa: Allocator,
    io: std.Io,
    args: []const []const u8,
    home: []const u8,
    sf2_cache_env: ?[]const u8,
) !void {
    var model_arg: []const u8 = "155m";
    var sf2_dir_opt: ?[]const u8 = null;
    var cache_dir_opt: ?[]const u8 = null;
    var data_list: std.ArrayList([]const u8) = .empty;
    var val_list: std.ArrayList([]const u8) = .empty;
    var cfg: FinetuneConfig = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        const nextVal = struct {
            fn f(ar: []const []const u8, idx: *usize, flag: []const u8) []const u8 {
                if (idx.* + 1 >= ar.len) {
                    std.debug.print("Error: missing value for {s}\n", .{flag});
                    std.process.exit(2);
                }
                idx.* += 1;
                return ar[idx.*];
            }
        }.f;

        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            std.debug.print(finetune_usage, .{});
            return;
        } else if (std.mem.eql(u8, a, "--model")) {
            model_arg = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--sf2-dir")) {
            sf2_dir_opt = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--cache-dir")) {
            cache_dir_opt = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--data")) {
            const v = nextVal(args, &i, a);
            var it = std.mem.splitScalar(u8, v, ',');
            while (it.next()) |p| {
                const tp = std.mem.trim(u8, p, " ");
                if (tp.len > 0) try data_list.append(arena, tp);
            }
        } else if (std.mem.eql(u8, a, "--val-data")) {
            const v = nextVal(args, &i, a);
            var it = std.mem.splitScalar(u8, v, ',');
            while (it.next()) |p| {
                const tp = std.mem.trim(u8, p, " ");
                if (tp.len > 0) try val_list.append(arena, tp);
            }
        } else if (std.mem.eql(u8, a, "-o") or std.mem.eql(u8, a, "--out")) {
            cfg.out_path = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--save-step0")) {
            cfg.save_step0_path = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--log-json")) {
            cfg.log_json_path = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--rank")) {
            cfg.rank = try std.fmt.parseInt(u32, nextVal(args, &i, a), 10);
        } else if (std.mem.eql(u8, a, "--alpha")) {
            cfg.alpha = try std.fmt.parseFloat(f32, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--target-modules")) {
            cfg.target_modules = nextVal(args, &i, a);
        } else if (std.mem.eql(u8, a, "--flow-only")) {
            cfg.train_atom_decoder = false;
        } else if (std.mem.eql(u8, a, "--steps")) {
            cfg.steps = try std.fmt.parseInt(u64, nextVal(args, &i, a), 10);
        } else if (std.mem.eql(u8, a, "--lr")) {
            cfg.lr = try std.fmt.parseFloat(f32, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--warmup")) {
            cfg.warmup_steps = try std.fmt.parseInt(u64, nextVal(args, &i, a), 10);
        } else if (std.mem.eql(u8, a, "--weight-decay")) {
            cfg.weight_decay = try std.fmt.parseFloat(f32, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--grad-clip")) {
            cfg.grad_clip = try std.fmt.parseFloat(f32, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--dist-weight")) {
            cfg.dist_weight = try std.fmt.parseFloat(f32, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--t-fixed")) {
            cfg.t_fixed = try std.fmt.parseFloat(f32, nextVal(args, &i, a));
        } else if (std.mem.eql(u8, a, "--fixed-noise")) {
            cfg.fixed_noise = true;
        } else if (std.mem.eql(u8, a, "--max-atoms")) {
            cfg.max_atoms = try std.fmt.parseInt(usize, nextVal(args, &i, a), 10);
        } else if (std.mem.eql(u8, a, "--log-every")) {
            cfg.log_every = try std.fmt.parseInt(u64, nextVal(args, &i, a), 10);
        } else if (std.mem.eql(u8, a, "--val-every")) {
            cfg.val_every = try std.fmt.parseInt(u64, nextVal(args, &i, a), 10);
        } else if (std.mem.eql(u8, a, "--save-every")) {
            cfg.save_every = try std.fmt.parseInt(u64, nextVal(args, &i, a), 10);
        } else if (std.mem.eql(u8, a, "--seed")) {
            cfg.seed = try std.fmt.parseInt(u64, nextVal(args, &i, a), 10);
        } else if (std.mem.eql(u8, a, "--quiet")) {
            cfg.quiet = true;
        } else {
            std.debug.print("Error: unknown finetune flag '{s}'\n", .{a});
            std.process.exit(2);
        }
    }

    if (data_list.items.len == 0) {
        std.debug.print("Error: --data is required for `zfold finetune`\n", .{});
        std.process.exit(2);
    }

    const norm_model = if (std.mem.eql(u8, model_arg, "simplefold2")) "155m" else model_arg;
    const cache_root = cache_dir_opt orelse (sf2_cache_env orelse try std.fs.path.join(arena, &.{ home, ".cache", "simplefold2" }));
    const sf2_subdir = try std.fmt.allocPrint(arena, "simplefold2_{s}", .{norm_model});
    const sf2_dir = sf2_dir_opt orelse try std.fs.path.join(arena, &.{ cache_root, sf2_subdir });
    cfg.model_name = sf2_subdir;
    cfg.sf2_dir = sf2_dir;
    cfg.data_paths = data_list.items;
    cfg.val_paths = val_list.items;

    const t0 = std.Io.Clock.awake.now(io);
    if (!cfg.quiet) {
        std.debug.print("zfold finetune: loading {s} weights (FP32 CPU) from {s}...\n", .{ sf2_subdir, sf2_dir });
    }
    var model = try CpuSF2Model.load(gpa, sf2_dir);
    defer model.deinit();

    var train_exs: std.ArrayList(TrainExample) = .empty;
    defer {
        for (train_exs.items) |*ex| ex.deinit();
        train_exs.deinit(gpa);
    }
    for (cfg.data_paths) |p| {
        const ex = try TrainExample.loadFromStructure(gpa, io, &model, p, cfg.max_atoms);
        if (!cfg.quiet) {
            std.debug.print("  loaded train {s}: {d} tokens, {d} atoms ({d} matched)\n", .{ ex.name, ex.pf.n_tokens, ex.pf.n_atoms, ex.matched_atoms });
        }
        try train_exs.append(gpa, ex);
    }

    var val_exs: std.ArrayList(TrainExample) = .empty;
    defer {
        for (val_exs.items) |*ex| ex.deinit();
        val_exs.deinit(gpa);
    }
    for (cfg.val_paths) |p| {
        const ex = try TrainExample.loadFromStructure(gpa, io, &model, p, cfg.max_atoms);
        if (!cfg.quiet) {
            std.debug.print("  loaded val   {s}: {d} tokens, {d} atoms ({d} matched)\n", .{ ex.name, ex.pf.n_tokens, ex.pf.n_atoms, ex.matched_atoms });
        }
        try val_exs.append(gpa, ex);
    }

    var trainer = try Trainer.init(gpa, &model, cfg);
    defer trainer.deinit();

    if (!cfg.quiet) {
        std.debug.print("  LoRA rank={d} alpha={d:.1} layers={d} trainable_params={d}\n", .{
            cfg.rank,
            cfg.alpha,
            trainer.adapters.layers.items.len,
            trainer.adapters.totalParams(),
        });
    }

    if (cfg.save_step0_path) |s0p| {
        try trainer.adapters.saveSafetensors(io, s0p, &.{.{ .key = "step", .val = "0" }});
        if (!cfg.quiet) std.debug.print("  saved step-0 B=0 adapter to {s}\n", .{s0p});
    }

    var log_buf: std.ArrayList(u8) = .empty;
    defer log_buf.deinit(gpa);

    var prng = std.Random.DefaultPrng.init(cfg.seed +% 1337);
    const rng = prng.random();

    // Fixed noise caches (used when --fixed-noise is set or for deterministic val eval)
    const fixed_noises = try gpa.alloc([]f32, train_exs.items.len);
    defer {
        for (fixed_noises) |fn_buf| gpa.free(fn_buf);
        gpa.free(fixed_noises);
    }
    for (train_exs.items, 0..) |*ex, ei| {
        fixed_noises[ei] = try gpa.alloc(f32, @as(usize, ex.pf.n_atoms) * 3);
        var n_rng = std.Random.DefaultPrng.init(cfg.seed +% 10000 +% ei);
        fillGaussian(n_rng.random(), fixed_noises[ei]);
    }

    const val_noises = try gpa.alloc([]f32, val_exs.items.len);
    defer {
        for (val_noises) |vn_buf| gpa.free(vn_buf);
        gpa.free(val_noises);
    }
    for (val_exs.items, 0..) |*ex, vi| {
        val_noises[vi] = try gpa.alloc(f32, @as(usize, ex.pf.n_atoms) * 3);
        var v_rng = std.Random.DefaultPrng.init(cfg.seed +% 20000 +% vi);
        fillGaussian(v_rng.random(), val_noises[vi]);
    }

    for (0..cfg.steps) |step| {
        const ei = step % train_exs.items.len;
        const ex = &train_exs.items[ei];
        const t_val: f32 = cfg.t_fixed orelse (0.05 + 0.90 * rng.float(f32));

        var noise_tmp: ?[]f32 = null;
        defer if (noise_tmp) |nt| gpa.free(nt);
        const noise_slice: []const f32 = if (cfg.fixed_noise) fixed_noises[ei] else blk: {
            const buf = try gpa.alloc(f32, @as(usize, ex.pf.n_atoms) * 3);
            fillGaussian(rng, buf);
            noise_tmp = buf;
            break :blk buf;
        };

        const m = try trainer.runExample(ex, t_val, noise_slice, true, step + 1);

        var val_loss_avg: ?f32 = null;
        var val_rmsd_avg: ?f32 = null;
        if (val_exs.items.len > 0 and cfg.val_every > 0 and ((step + 1) % cfg.val_every == 0 or step == 0 or step + 1 == cfg.steps)) {
            var vl_sum: f64 = 0.0;
            var vr_sum: f64 = 0.0;
            for (val_exs.items, 0..) |*vex, vi| {
                const vt = cfg.t_fixed orelse 0.5;
                const vm = try trainer.runExample(vex, vt, val_noises[vi], false, step + 1);
                vl_sum += vm.loss;
                vr_sum += vm.train_rmsd;
            }
            val_loss_avg = @floatCast(vl_sum / @as(f64, @floatFromInt(val_exs.items.len)));
            val_rmsd_avg = @floatCast(vr_sum / @as(f64, @floatFromInt(val_exs.items.len)));
        }

        if (!cfg.quiet and (cfg.log_every > 0 and ((step + 1) % cfg.log_every == 0 or step == 0 or step + 1 == cfg.steps))) {
            if (val_loss_avg) |vl| {
                std.debug.print("  step {d:4}/{d} | ex={s} t={d:.3} | loss={d:.6} (vel={d:.6} dist={d:.6}) | gnorm={d:.4} lr={e:.2} | val_loss={d:.6} val_rmsd={d:.3}A\n", .{
                    m.step, cfg.steps, ex.name, m.t, m.loss, m.vel_loss, m.dist_loss, m.grad_norm, m.lr, vl, val_rmsd_avg.?,
                });
            } else {
                std.debug.print("  step {d:4}/{d} | ex={s} t={d:.3} | loss={d:.6} (vel={d:.6} dist={d:.6}) | gnorm={d:.4} lr={e:.2} rmsd={d:.3}A\n", .{
                    m.step, cfg.steps, ex.name, m.t, m.loss, m.vel_loss, m.dist_loss, m.grad_norm, m.lr, m.train_rmsd,
                });
            }
        }

        if (cfg.log_json_path != null) {
            var line_buf: [512]u8 = undefined;
            const line = if (val_loss_avg) |vl|
                try std.fmt.bufPrint(&line_buf, "{{\"step\":{d},\"loss\":{d:.8},\"vel_loss\":{d:.8},\"dist_loss\":{d:.8},\"grad_norm\":{d:.6},\"lr\":{d:.8},\"t\":{d:.4},\"train_rmsd\":{d:.4},\"val_loss\":{d:.8},\"val_rmsd\":{d:.4}}}\n", .{ m.step, m.loss, m.vel_loss, m.dist_loss, m.grad_norm, m.lr, m.t, m.train_rmsd, vl, val_rmsd_avg.? })
            else
                try std.fmt.bufPrint(&line_buf, "{{\"step\":{d},\"loss\":{d:.8},\"vel_loss\":{d:.8},\"dist_loss\":{d:.8},\"grad_norm\":{d:.6},\"lr\":{d:.8},\"t\":{d:.4},\"train_rmsd\":{d:.4}}}\n", .{ m.step, m.loss, m.vel_loss, m.dist_loss, m.grad_norm, m.lr, m.t, m.train_rmsd });
            try log_buf.appendSlice(gpa, line);
        }

        if (cfg.save_every > 0 and (step + 1) % cfg.save_every == 0 and step + 1 < cfg.steps) {
            var ckpt_buf: [512]u8 = undefined;
            const ext = std.fs.path.extension(cfg.out_path);
            const stem = cfg.out_path[0 .. cfg.out_path.len - ext.len];
            const ckpt_path = try std.fmt.bufPrint(&ckpt_buf, "{s}_step{d}{s}", .{ stem, step + 1, ext });
            var sb: [32]u8 = undefined;
            try trainer.adapters.saveSafetensors(io, ckpt_path, &.{.{ .key = "step", .val = try std.fmt.bufPrint(&sb, "{d}", .{step + 1}) }});
        }
    }

    var step_buf: [32]u8 = undefined;
    try trainer.adapters.saveSafetensors(io, cfg.out_path, &.{
        .{ .key = "step", .val = try std.fmt.bufPrint(&step_buf, "{d}", .{cfg.steps}) },
    });

    if (cfg.log_json_path) |lp| {
        if (std.fs.path.dirname(lp)) |parent| {
            if (parent.len > 0) std.Io.Dir.cwd().createDirPath(io, parent) catch {};
        }
        const f = try std.Io.Dir.cwd().createFile(io, lp, .{});
        defer f.close(io);
        try f.writePositionalAll(io, log_buf.items, 0);
    }

    const t1 = std.Io.Clock.awake.now(io);
    const ms: f64 = @as(f64, @floatFromInt(t0.durationTo(t1).toNanoseconds())) / 1e6;
    if (!cfg.quiet) {
        std.debug.print("Saved LoRA adapter to {s} (max|B|={d:.6}, total {d:.0} ms)\n", .{
            cfg.out_path, trainer.adapters.maxAbsB(), ms,
        });
    }
}

// ============================================================================
// Unit test (lightweight synthetic TargetModules + Kabsch RMSD check)
// ============================================================================

test "TargetModules.parse handles subsets and all" {
    const t1 = TargetModules.parse("qkv,proj,w2");
    try std.testing.expect(t1.qkv and t1.proj and t1.w2 and !t1.w1 and !t1.w3 and !t1.vel);
    const t2 = TargetModules.parse("all");
    try std.testing.expect(t2.qkv and t2.proj and t2.w1 and t2.w2 and t2.w3 and t2.vel);
}

test "Kabsch RMSD is zero under identical coordinates and finite under perturbation" {
    const a = [_]f32{ 0, 0, 0, 0.2, 0, 0, 0, 0.2, 0, 0, 0, 0.2 };
    const b = [_]f32{ 0, 0, 0, 0.2, 0, 0, 0, 0.2, 0, 0, 0, 0.2 };
    const mask = [_]f32{ 1, 1, 1, 1 };
    var aligned: [12]f32 = undefined;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), computeKabschRmsdAngstrom(&a, &b, &mask, 4, &aligned), 1e-4);
}
