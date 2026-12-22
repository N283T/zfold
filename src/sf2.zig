//! SimpleFold2 (`BioMoleculeFlowTransformer`) denoiser and AF3/EDM flow-matching
//! sampler on Apple Metal GPU.
//!
//! Architecture dimensions are inferred directly from the checkpoint safetensors
//! shapes, so SimpleFold2-155M, 410M, 850M, and 3B all run on the same code.

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = gpu.metal;
const st = @import("safetensors.zig");
const feat = @import("featurize.zig");
const e1 = @import("e1.zig");
const esmc = @import("esmc.zig");

const ln_proj_eps: f32 = 1e-5;
const ln_block_eps: f32 = 1e-6;
const qk_rms_eps: f32 = 1e-8;
const fused_plm_rms_eps: f32 = 1.1920928955078125e-7; // torch.finfo(float32).eps

pub const LinearProjector = struct {
    proj: gpu.Linear,
    norm_w: metal.Buffer,
    norm_b: metal.Buffer,

    fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !LinearProjector {
        var buf: [256]u8 = undefined;
        const proj_prefix = try std.fmt.bufPrint(&buf, "{s}.proj", .{prefix});
        var bias_buf: [256]u8 = undefined;
        const bias_name = try std.fmt.bufPrint(&bias_buf, "{s}.proj.bias", .{prefix});
        const has_bias = store.get(bias_name) != null;
        const proj = try eng.loadLinear(store, proj_prefix, has_bias, prefer_bf16);
        errdefer proj.deinit();

        const nw_name = try std.fmt.bufPrint(&buf, "{s}.norm.weight", .{prefix});
        const norm_w = try eng.loadF32(store, nw_name);
        errdefer norm_w.deinit();

        const nb_name = try std.fmt.bufPrint(&buf, "{s}.norm.bias", .{prefix});
        const norm_b = try eng.loadF32(store, nb_name);
        return .{ .proj = proj, .norm_w = norm_w, .norm_b = norm_b };
    }

    fn deinit(self: LinearProjector) void {
        self.proj.deinit();
        self.norm_w.deinit();
        self.norm_b.deinit();
    }

    fn forward(self: LinearProjector, eng: *const gpu.Engine, enc: *const metal.Encoder, x: metal.Buffer, out: metal.Buffer, rows: u32) void {
        eng.linear(enc, x, self.proj, out, rows);
        eng.layerNorm(enc, out, self.norm_w, self.norm_b, out, rows, self.proj.out_dim, ln_proj_eps);
    }
};

pub const Block = struct {
    qkv: gpu.Linear,
    proj: gpu.Linear,
    q_norm: metal.Buffer,
    k_norm: metal.Buffer,
    w1: gpu.Linear,
    w2: gpu.Linear,
    w3: gpu.Linear,
    ada_ln: ?gpu.Linear = null, // null for TransformerBlock (encoding_trunk), non-null for DiTBlock
    rope_bases: [4]f32,
    hidden_size: u32,
    mlp_hidden: u32,
    num_heads: u32,
    head_dim: u32,

    pub fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, has_adaln: bool, prefer_bf16: bool) !Block {
        var b1: [256]u8 = undefined;
        var b2: [256]u8 = undefined;

        const qkv_p = try std.fmt.bufPrint(&b1, "{s}.attn.qkv", .{prefix});
        const qkv_b = try std.fmt.bufPrint(&b2, "{s}.attn.qkv.bias", .{prefix});
        const qkv = try eng.loadLinear(store, qkv_p, store.get(qkv_b) != null, prefer_bf16);
        errdefer qkv.deinit();

        const proj_p = try std.fmt.bufPrint(&b1, "{s}.attn.proj", .{prefix});
        const proj_b = try std.fmt.bufPrint(&b2, "{s}.attn.proj.bias", .{prefix});
        const proj = try eng.loadLinear(store, proj_p, store.get(proj_b) != null, prefer_bf16);
        errdefer proj.deinit();

        const qn_k = try std.fmt.bufPrint(&b1, "{s}.attn.q_norm.scale", .{prefix});
        const qn_info = store.get(qn_k) orelse return error.MissingTensor;
        const hd: u32 = @intCast(qn_info.shape[0]);
        const q_norm = try eng.loadF32(store, qn_k);
        errdefer q_norm.deinit();

        const kn_k = try std.fmt.bufPrint(&b1, "{s}.attn.k_norm.scale", .{prefix});
        const k_norm = try eng.loadF32(store, kn_k);
        errdefer k_norm.deinit();

        const w1_p = try std.fmt.bufPrint(&b1, "{s}.mlp.w1", .{prefix});
        const w1_b = try std.fmt.bufPrint(&b2, "{s}.mlp.w1.bias", .{prefix});
        const w1 = try eng.loadLinear(store, w1_p, store.get(w1_b) != null, prefer_bf16);
        errdefer w1.deinit();

        const w2_p = try std.fmt.bufPrint(&b1, "{s}.mlp.w2", .{prefix});
        const w2_b = try std.fmt.bufPrint(&b2, "{s}.mlp.w2.bias", .{prefix});
        const w2 = try eng.loadLinear(store, w2_p, store.get(w2_b) != null, prefer_bf16);
        errdefer w2.deinit();

        const w3_p = try std.fmt.bufPrint(&b1, "{s}.mlp.w3", .{prefix});
        const w3_b = try std.fmt.bufPrint(&b2, "{s}.mlp.w3.bias", .{prefix});
        const w3 = try eng.loadLinear(store, w3_p, store.get(w3_b) != null, prefer_bf16);
        errdefer w3.deinit();

        var ada_ln: ?gpu.Linear = null;
        if (has_adaln) {
            const ada_p = try std.fmt.bufPrint(&b1, "{s}.adaLN_modulation.adaLN_modulation.1", .{prefix});
            ada_ln = try eng.loadLinear(store, ada_p, true, false); // keep adaLN modulation in F32
        }
        errdefer if (ada_ln) |a| a.deinit();

        var bases: [4]f32 = .{ 2000, 10, 10, 10 };
        const base_k = try std.fmt.bufPrint(&b1, "{s}.attn.pos_embedder.bases", .{prefix});
        if (store.get(base_k) != null) {
            try store.copyAsF32(base_k, &bases);
        }

        const hidden = proj.out_dim;
        std.debug.assert(hd > 0 and hidden % hd == 0);
        return .{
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

    pub fn deinit(self: Block) void {
        self.qkv.deinit();
        self.proj.deinit();
        self.q_norm.deinit();
        self.k_norm.deinit();
        self.w1.deinit();
        self.w2.deinit();
        self.w3.deinit();
        if (self.ada_ln) |a| a.deinit();
    }
};

pub const Model = struct {
    allocator: Allocator,

    hidden_size: u32,
    atom_enc_dim: u32,
    atom_dec_dim: u32,
    num_freqs: u32,

    esm_combine_e1: []f32, // [31]
    esm_combine_esmc: []f32, // [81]

    coord_freqs: metal.Buffer, // [128]
    index_freqs: metal.Buffer, // [128]
    time_freqs: []f32, // [128]

    time_mlp_w: gpu.Linear, // [D, 256], no bias
    time_mlp_ln_w: metal.Buffer,
    time_mlp_ln_b: metal.Buffer,

    length_embedder: LinearProjector,
    residue_input_proj: LinearProjector,
    atom_input_proj: LinearProjector,
    atom_encoder_down_proj: LinearProjector,
    atom_encoder_up_proj: LinearProjector,
    atom_decoder_down_proj: LinearProjector,
    atom_encoder_c_proj: LinearProjector,
    atom_decoder_c_proj: LinearProjector,
    flow_latent_project: LinearProjector,
    sc_concat_proj: gpu.Linear,

    encoding_trunk: []Block,
    flow_trunk: []Block,
    atom_encoder: []Block,
    atom_decoder: []Block,

    vel_adaln: gpu.Linear, // [2 * atom_dec_dim, hidden_size]
    vel_linear: gpu.Linear, // [3, atom_dec_dim]

    fn countBlocks(store: *const st.Store, prefix: []const u8) !usize {
        var buf: [160]u8 = undefined;
        var n: usize = 0;
        while (true) : (n += 1) {
            const k = try std.fmt.bufPrint(&buf, "{s}.blocks.{d}.attn.proj.weight", .{ prefix, n });
            if (store.get(k) == null) break;
        }
        return n;
    }

    fn loadTrunk(allocator: Allocator, eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, has_adaln: bool, prefer_bf16: bool) ![]Block {
        const depth = try countBlocks(store, prefix);
        if (depth == 0) return error.MissingTensor;
        const blocks = try allocator.alloc(Block, depth);
        errdefer allocator.free(blocks);
        var loaded: usize = 0;
        errdefer for (blocks[0..loaded]) |b| b.deinit();
        var buf: [160]u8 = undefined;
        for (0..depth) |i| {
            const p = try std.fmt.bufPrint(&buf, "{s}.blocks.{d}", .{ prefix, i });
            blocks[i] = try Block.load(eng, store, p, has_adaln, prefer_bf16);
            loaded += 1;
        }
        return blocks;
    }

    pub fn load(allocator: Allocator, eng: *gpu.Engine, path: []const u8, bf16_weights: bool) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const e1_info = store.get("esm_combine.0") orelse return error.MissingTensor;
        const esm_combine_e1 = try allocator.alloc(f32, e1_info.numel());
        errdefer allocator.free(esm_combine_e1);
        try store.copyAsF32("esm_combine.0", esm_combine_e1);

        const esmc_info = store.get("esm_combine.1") orelse return error.MissingTensor;
        const esm_combine_esmc = try allocator.alloc(f32, esmc_info.numel());
        errdefer allocator.free(esm_combine_esmc);
        try store.copyAsF32("esm_combine.1", esm_combine_esmc);

        const coord_freqs = try eng.loadF32(&store, "coord_embedder.freqs");
        errdefer coord_freqs.deinit();
        const index_freqs = try eng.loadF32(&store, "index_embedder.freqs");
        errdefer index_freqs.deinit();

        const tf_info = store.get("time_embedder.freqs") orelse return error.MissingTensor;
        const num_freqs: u32 = @intCast(tf_info.numel());
        const time_freqs = try allocator.alloc(f32, num_freqs);
        errdefer allocator.free(time_freqs);
        try store.copyAsF32("time_embedder.freqs", time_freqs);

        const time_mlp_w = try eng.loadLinear(&store, "time_embedder.mlp.0", false, false);
        errdefer time_mlp_w.deinit();
        const time_mlp_ln_w = try eng.loadF32(&store, "time_embedder.mlp.1.weight");
        errdefer time_mlp_ln_w.deinit();
        const time_mlp_ln_b = try eng.loadF32(&store, "time_embedder.mlp.1.bias");
        errdefer time_mlp_ln_b.deinit();

        const length_embedder = try LinearProjector.load(eng, &store, "length_embedder", false);
        errdefer length_embedder.deinit();
        const residue_input_proj = try LinearProjector.load(eng, &store, "residue_input_proj", bf16_weights);
        errdefer residue_input_proj.deinit();
        const atom_input_proj = try LinearProjector.load(eng, &store, "atom_input_proj", bf16_weights);
        errdefer atom_input_proj.deinit();
        const atom_encoder_down_proj = try LinearProjector.load(eng, &store, "atom_encoder_down_proj", bf16_weights);
        errdefer atom_encoder_down_proj.deinit();
        const atom_encoder_up_proj = try LinearProjector.load(eng, &store, "atom_encoder_up_proj", bf16_weights);
        errdefer atom_encoder_up_proj.deinit();
        const atom_decoder_down_proj = try LinearProjector.load(eng, &store, "atom_decoder_down_proj", bf16_weights);
        errdefer atom_decoder_down_proj.deinit();
        const atom_encoder_c_proj = try LinearProjector.load(eng, &store, "atom_encoder_c_proj", false);
        errdefer atom_encoder_c_proj.deinit();
        const atom_decoder_c_proj = try LinearProjector.load(eng, &store, "atom_decoder_c_proj", false);
        errdefer atom_decoder_c_proj.deinit();
        const flow_latent_project = try LinearProjector.load(eng, &store, "flow_latent_project", bf16_weights);
        errdefer flow_latent_project.deinit();
        const sc_concat_proj = try eng.loadLinear(&store, "sc_concat_proj", true, bf16_weights);
        errdefer sc_concat_proj.deinit();

        const encoding_trunk = try loadTrunk(allocator, eng, &store, "encoding_trunk", false, bf16_weights);
        errdefer {
            for (encoding_trunk) |b| b.deinit();
            allocator.free(encoding_trunk);
        }
        const flow_trunk = try loadTrunk(allocator, eng, &store, "flow_trunk", true, bf16_weights);
        errdefer {
            for (flow_trunk) |b| b.deinit();
            allocator.free(flow_trunk);
        }
        const atom_encoder = try loadTrunk(allocator, eng, &store, "atom_encoder", true, bf16_weights);
        errdefer {
            for (atom_encoder) |b| b.deinit();
            allocator.free(atom_encoder);
        }
        const atom_decoder = try loadTrunk(allocator, eng, &store, "atom_decoder", true, bf16_weights);
        errdefer {
            for (atom_decoder) |b| b.deinit();
            allocator.free(atom_decoder);
        }

        const vel_adaln = try eng.loadLinear(&store, "velocity_module.adaLN_modulation.1", true, false);
        errdefer vel_adaln.deinit();
        const vel_linear = try eng.loadLinear(&store, "velocity_module.linear", true, false);
        errdefer vel_linear.deinit();

        return .{
            .allocator = allocator,
            .hidden_size = residue_input_proj.proj.out_dim,
            .atom_enc_dim = atom_encoder_down_proj.proj.out_dim,
            .atom_dec_dim = atom_decoder_down_proj.proj.out_dim,
            .num_freqs = num_freqs,
            .esm_combine_e1 = esm_combine_e1,
            .esm_combine_esmc = esm_combine_esmc,
            .coord_freqs = coord_freqs,
            .index_freqs = index_freqs,
            .time_freqs = time_freqs,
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

    pub fn deinit(self: *Model) void {
        const a = self.allocator;
        a.free(self.esm_combine_e1);
        a.free(self.esm_combine_esmc);
        self.coord_freqs.deinit();
        self.index_freqs.deinit();
        a.free(self.time_freqs);
        self.time_mlp_w.deinit();
        self.time_mlp_ln_w.deinit();
        self.time_mlp_ln_b.deinit();
        self.length_embedder.deinit();
        self.residue_input_proj.deinit();
        self.atom_input_proj.deinit();
        self.atom_encoder_down_proj.deinit();
        self.atom_encoder_up_proj.deinit();
        self.atom_decoder_down_proj.deinit();
        self.atom_encoder_c_proj.deinit();
        self.atom_decoder_c_proj.deinit();
        self.flow_latent_project.deinit();
        self.sc_concat_proj.deinit();
        for (self.encoding_trunk) |b| b.deinit();
        a.free(self.encoding_trunk);
        for (self.flow_trunk) |b| b.deinit();
        a.free(self.flow_trunk);
        for (self.atom_encoder) |b| b.deinit();
        a.free(self.atom_encoder);
        for (self.atom_decoder) |b| b.deinit();
        a.free(self.atom_decoder);
        self.vel_adaln.deinit();
        self.vel_linear.deinit();
        self.* = undefined;
    }

    /// Mix raw per-layer PLM states `[M, N_layers, D]` with `softmax(logits)`,
    /// then apply fp32 RMSNorm (eps = 1.1920929e-7, no affine weight).
    fn mixAndNormPlm(
        allocator: Allocator,
        raw: []const f32,
        logits: []const f32,
        n_tokens: usize,
        n_layers: usize,
        dim: usize,
    ) ![]f32 {
        const w = try allocator.alloc(f32, n_layers);
        defer allocator.free(w);
        var max_l: f32 = -std.math.inf(f32);
        for (logits) |v| max_l = @max(max_l, v);
        var sum_e: f32 = 0.0;
        for (logits, w) |v, *o| {
            o.* = @exp(v - max_l);
            sum_e += o.*;
        }
        for (w) |*o| o.* /= sum_e;

        const out = try allocator.alloc(f32, n_tokens * dim);
        errdefer allocator.free(out);
        for (0..n_tokens) |t| {
            const dst = out[t * dim ..][0..dim];
            @memset(dst, 0.0);
            for (0..n_layers) |l| {
                const wl = w[l];
                const src = raw[(t * n_layers + l) * dim ..][0..dim];
                for (dst, src) |*d, s| d.* += wl * s;
            }
            // RMSNorm in fp32
            var sq: f64 = 0.0;
            for (dst) |d| sq += @as(f64, d) * @as(f64, d);
            const inv_rms: f32 = @floatCast(1.0 / @sqrt(sq / @as(f64, @floatFromInt(dim)) + @as(f64, fused_plm_rms_eps)));
            for (dst) |*d| d.* *= inv_rms;
        }
        return out;
    }

    /// Build 4D `NDimRoPE` cos/sin tables `[S, head_dim / 2]` matching `NDimRoPE.rotation`.
    pub fn buildNDimRoPE(eng: *gpu.Engine, pos: []const f32, S: u32, head_dim: u32, bases: [4]f32) !struct { cos: metal.Buffer, sin: metal.Buffer } {
        const num_axes: usize = 4;
        const dims_per_axis: usize = head_dim / num_axes;
        const pairs_per_axis: usize = dims_per_axis / 2;
        const half_d: usize = head_dim / 2;

        var freqs: [4][32]f32 = undefined;
        for (0..num_axes) |a| {
            for (0..pairs_per_axis) |j| {
                const exp_v: f32 = @as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(dims_per_axis));
                freqs[a][j] = 1.0 / std.math.pow(f32, bases[a], exp_v);
            }
        }

        const cos_b = try eng.allocF32(@as(usize, S) * half_d);
        errdefer cos_b.deinit();
        const sin_b = try eng.allocF32(@as(usize, S) * half_d);
        errdefer sin_b.deinit();
        const cs = cos_b.slice(f32);
        const ss = sin_b.slice(f32);

        for (0..S) |s| {
            for (0..num_axes) |a| {
                const p = pos[s * 4 + a];
                for (0..pairs_per_axis) |j| {
                    const ang = p * freqs[a][j];
                    const idx = s * half_d + a * pairs_per_axis + j;
                    cs[idx] = @cos(ang);
                    ss[idx] = @sin(ang);
                }
            }
        }
        return .{ .cos = cos_b, .sin = sin_b };
    }

    /// Encode one TransformerBlock or DiTBlock onto `enc` (with optional additive pair bias `[L, L, H]`).
    pub fn runBlockBiased(
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        blk: Block,
        x: metal.Buffer, // [L, D], updated in place
        c_emb: ?metal.Buffer, // [1, D] (for DiTBlock)
        cos_tab: metal.Buffer,
        sin_tab: metal.Buffer,
        attn_bias: ?metal.Buffer, // optional [L, L, H] additive float bias (ConfidenceHead)
        L: u32,
        n_queries: u32,
        n_keys: u32,
        // Scratch buffers
        c_silu: metal.Buffer, // [D]
        mod6: metal.Buffer, // [6 * D]
        h: metal.Buffer, // [L, D]
        qkv: metal.Buffer, // [L, 3 * D]
        q: metal.Buffer, // [L, D]
        k: metal.Buffer, // [L, D]
        v: metal.Buffer, // [L, D]
        attn_out: metal.Buffer, // [L, D]
        mlp1: metal.Buffer, // [L, mlp_hidden]
        mlp3: metal.Buffer, // [L, mlp_hidden]
    ) void {
        const D = blk.hidden_size;
        const H = blk.num_heads;
        const Dh = blk.head_dim;

        if (blk.ada_ln) |ada| {
            // mod6 = ada(silu(c_emb))
            eng.copyCols(enc, c_emb.?, c_silu, 1, D, D, 0, D, 0);
            eng.siluInplace(enc, c_silu, D);
            eng.linear(enc, c_silu, ada, mod6, 1);

            // h = modulate(norm1(x), shift_msa=0, scale_msa=D)
            eng.modulateLN(enc, x, mod6, h, L, D, ln_block_eps, 0, D);
        } else {
            eng.layerNorm(enc, x, null, null, h, L, D, ln_block_eps);
        }

        // Self-attention: qkv -> split -> NDimRoPE -> QK RMSNorm -> SDPA -> proj
        eng.linear(enc, h, blk.qkv, qkv, L);
        eng.splitQkv(enc, qkv, q, k, v, L, D);
        eng.ropeND(enc, q, cos_tab, sin_tab, L, H, Dh);
        eng.ropeND(enc, k, cos_tab, sin_tab, L, H, Dh);
        // SimpleFold2 QK-norm: per-head RMSNorm with eps=1e-8 OUTSIDE sqrt!
        eng.rmsNorm(enc, q, blk.q_norm, q, L * H, Dh, qk_rms_eps, true);
        eng.rmsNorm(enc, k, blk.k_norm, k, L * H, Dh, qk_rms_eps, true);
        if (attn_bias) |bias_buf| {
            eng.sdpaEx(enc, q, k, v, .f32_bias, bias_buf, attn_out, L, H, H, Dh, n_queries, n_keys);
        } else {
            eng.sdpa(enc, q, k, v, null, attn_out, L, H, H, Dh, n_queries, n_keys);
        }
        eng.linear(enc, attn_out, blk.proj, h, L);

        if (blk.ada_ln != null) {
            // x += gate_msa (offset 2*D) * h
            eng.gatedAdd(enc, x, h, mod6, L, D, 2 * D);
            // h = modulate(norm2(x), shift_mlp=3*D, scale_mlp=4*D)
            eng.modulateLN(enc, x, mod6, h, L, D, ln_block_eps, 3 * D, 4 * D);
        } else {
            eng.addScaled(enc, x, h, L * D, 1.0);
            eng.layerNorm(enc, x, null, null, h, L, D, ln_block_eps);
        }

        // SwiGLU MLP: w2(silu(w1(h)) * w3(h))
        eng.linear(enc, h, blk.w1, mlp1, L);
        eng.linear(enc, h, blk.w3, mlp3, L);
        eng.siluMul(enc, mlp1, mlp3, mlp1, L * blk.mlp_hidden);
        eng.linear(enc, mlp1, blk.w2, h, L);

        if (blk.ada_ln != null) {
            // x += gate_mlp (offset 5*D) * h
            eng.gatedAdd(enc, x, h, mod6, L, D, 5 * D);
        } else {
            eng.addScaled(enc, x, h, L * D, 1.0);
        }
    }

    fn runBlock(
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        blk: Block,
        x: metal.Buffer,
        c_emb: ?metal.Buffer,
        cos_tab: metal.Buffer,
        sin_tab: metal.Buffer,
        L: u32,
        n_queries: u32,
        n_keys: u32,
        c_silu: metal.Buffer,
        mod6: metal.Buffer,
        h: metal.Buffer,
        qkv: metal.Buffer,
        q: metal.Buffer,
        k: metal.Buffer,
        v: metal.Buffer,
        attn_out: metal.Buffer,
        mlp1: metal.Buffer,
        mlp3: metal.Buffer,
    ) void {
        runBlockBiased(eng, enc, blk, x, c_emb, cos_tab, sin_tab, null, L, n_queries, n_keys, c_silu, mod6, h, qkv, q, k, v, attn_out, mlp1, mlp3);
    }

    pub const SampleOptions = struct {
        num_steps: u32 = 200,
        seed: u64 = 42,
        gamma_0: f32 = 0.8,
        gamma_min: f32 = 1.0,
        noise_scale: f32 = 1.003,
        step_scale: f32 = 1.5,
        sigma_data: f32 = feat.coord_scale,
        s_max: f64 = 160.0,
        s_min: f64 = 4e-4,
        rho: f64 = 7.0,
        /// Optional external Gaussian noise stream `[num_steps + 1][n_atoms * 3]`
        /// (for bit-exact oracle verification against PyTorch/MLX RNG).
        external_noise: ?[]const f32 = null,
        /// Optional callback/dump for step 0 velocity (oracle parity check).
        dump_step0_vel: ?[]f32 = null,
        quiet: bool = false,
    };

    /// AF3 Karras sigma ladder computed in fp64 then cast to fp32 (matching `karras_sigmas`).
    pub fn karrasSigmas(allocator: Allocator, num_steps: u32, s_max: f64, s_min: f64, rho: f64) ![]f32 {
        const sigmas = try allocator.alloc(f32, num_steps + 1);
        const inv_rho = 1.0 / rho;
        const a = std.math.pow(f64, s_max, inv_rho);
        const b = std.math.pow(f64, s_min, inv_rho);
        for (0..num_steps) |i| {
            const frac = @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(num_steps));
            sigmas[i] = @floatCast(std.math.pow(f64, a + frac * (b - a), rho));
        }
        sigmas[num_steps] = 0.0;
        return sigmas;
    }

    fn centerCoords(coords: []f32) void {
        const n = coords.len / 3;
        if (n == 0) return;
        var mean = [3]f64{ 0, 0, 0 };
        for (0..n) |i| {
            mean[0] += coords[i * 3 + 0];
            mean[1] += coords[i * 3 + 1];
            mean[2] += coords[i * 3 + 2];
        }
        const inv: f64 = 1.0 / @as(f64, @floatFromInt(n));
        const mx: f32 = @floatCast(mean[0] * inv);
        const my: f32 = @floatCast(mean[1] * inv);
        const mz: f32 = @floatCast(mean[2] * inv);
        for (0..n) |i| {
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

    /// Run SimpleFold2 flow-matching sampling on Metal GPU and return owned
    /// all-atom coordinates `[pf.n_atoms * 3]` in Ångström.
    pub fn sample(
        self: *const Model,
        allocator: Allocator,
        eng: *gpu.Engine,
        pf: *const feat.ProteinFeatures,
        e1_raw: []const f32,
        esmc_raw: []const f32,
        opts: SampleOptions,
    ) ![]f32 {
        const list = try self.sampleMany(allocator, eng, pf, e1_raw, esmc_raw, 1, opts);
        defer allocator.free(list);
        return list[0];
    }

    /// Generate `num_samples` structures (with seeds `opts.seed + 0 .. opts.seed + num_samples - 1`),
    /// reusing the one-time `encoding_trunk` latent, RoPE tables, and GPU scratch across all samples.
    pub fn sampleMany(
        self: *const Model,
        allocator: Allocator,
        eng: *gpu.Engine,
        pf: *const feat.ProteinFeatures,
        e1_raw: []const f32, // [M, 31, 1280]
        esmc_raw: []const f32, // [M, 81, 2560]
        num_samples: usize,
        opts: SampleOptions,
    ) ![][]f32 {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const M = pf.n_tokens;
        const N = pf.n_atoms;
        const D = self.hidden_size;
        const De = self.atom_enc_dim;
        const Dd = self.atom_dec_dim;
        const coord_emb_dim: u32 = 3 * 2 * self.num_freqs; // 768
        const idx_emb_dim: u32 = 2 * self.num_freqs; // 256
        const atom_in_dim: u32 = self.atom_input_proj.proj.in_dim; // 2217
        const res_in_dim: u32 = self.residue_input_proj.proj.in_dim; // 4137

        // 1. Mix & RMS-normalize PLM layers into fused esm_s [M, 1280 + 2560]
        const e1_mix = try mixAndNormPlm(allocator, e1_raw, self.esm_combine_e1, M, e1.out_layers, e1.hidden_size);
        defer allocator.free(e1_mix);
        const esmc_mix = try mixAndNormPlm(allocator, esmc_raw, self.esm_combine_esmc, M, esmc.out_layers, esmc.d_model);
        defer allocator.free(esmc_mix);

        // Assemble residue_input [M, 4137] = [res_feat(37), e1_mix(1280), esmc_mix(2560), zeros(260)]
        const res_in_buf = try eng.allocF32(@as(usize, M) * res_in_dim);
        defer res_in_buf.deinit();
        {
            const dst = res_in_buf.slice(f32);
            for (0..M) |t| {
                const row = dst[t * res_in_dim ..][0..res_in_dim];
                @memcpy(row[0..37], pf.res_feat[t * 37 ..][0..37]);
                @memcpy(row[37 .. 37 + e1.hidden_size], e1_mix[t * e1.hidden_size ..][0..e1.hidden_size]);
                @memcpy(row[37 + e1.hidden_size .. 37 + e1.hidden_size + esmc.d_model], esmc_mix[t * esmc.d_model ..][0..esmc.d_model]);
                // tail 260 (token_bonds_laplacian 256 + token_chiral_feats 4) stay 0.0
            }
        }

        // Precompute RoPE tables for residue trunks and atom trunks (invariant across steps!)
        const res_rope = try buildNDimRoPE(eng, pf.residue_pe_pos, M, self.encoding_trunk[0].head_dim, self.encoding_trunk[0].rope_bases);
        defer res_rope.cos.deinit();
        defer res_rope.sin.deinit();
        const flow_rope = try buildNDimRoPE(eng, pf.residue_pe_pos, M, self.flow_trunk[0].head_dim, self.flow_trunk[0].rope_bases);
        defer flow_rope.cos.deinit();
        defer flow_rope.sin.deinit();
        const atom_enc_rope = try buildNDimRoPE(eng, pf.atom_pe_pos, N, self.atom_encoder[0].head_dim, self.atom_encoder[0].rope_bases);
        defer atom_enc_rope.cos.deinit();
        defer atom_enc_rope.sin.deinit();
        const atom_dec_rope = try buildNDimRoPE(eng, pf.atom_pe_pos, N, self.atom_decoder[0].head_dim, self.atom_decoder[0].rope_bases);
        defer atom_dec_rope.cos.deinit();
        defer atom_dec_rope.sin.deinit();

        // Upload static atom/token index maps and pre-fill static columns of atom_in_buf [N, 2217]!
        const a2t_u32 = try eng.allocU32(N);
        defer a2t_u32.deinit();
        @memcpy(a2t_u32.slice(u32)[0..N], pf.atom_to_token_map);

        const rep_u32 = try eng.allocU32(M);
        defer rep_u32.deinit();
        @memcpy(rep_u32.slice(u32)[0..M], pf.token_rep_atom_idxs);

        const pool_idx_buf = try eng.allocU32(@as(usize, M) * pf.max_atoms_per_token);
        defer pool_idx_buf.deinit();
        @memcpy(pool_idx_buf.slice(u32)[0 .. @as(usize, M) * pf.max_atoms_per_token], pf.pool_idx);

        const pool_w_buf = try eng.allocF32(@as(usize, M) * pf.max_atoms_per_token);
        defer pool_w_buf.deinit();
        @memcpy(pool_w_buf.slice(f32)[0 .. @as(usize, M) * pf.max_atoms_per_token], pf.pool_w);

        const ref_pos_buf = try eng.allocF32(@as(usize, N) * 3);
        defer ref_pos_buf.deinit();
        @memcpy(ref_pos_buf.slice(f32)[0 .. @as(usize, N) * 3], pf.ref_pos_scaled);

        const a2t_f32_buf = try eng.allocF32(N);
        defer a2t_f32_buf.deinit();
        @memcpy(a2t_f32_buf.slice(f32)[0..N], pf.atom_to_token_f32);

        const atom_in_buf = try eng.allocF32(@as(usize, N) * atom_in_dim);
        defer atom_in_buf.deinit();
        {
            const dst = atom_in_buf.slice(f32);
            for (0..N) |i| {
                const row = dst[i * atom_in_dim ..][0..atom_in_dim];
                // cols 1536..1573 = atom_feat_from_res (37)
                @memcpy(row[coord_emb_dim * 2 .. coord_emb_dim * 2 + 37], pf.atom_res_feat_37[i * 37 ..][0..37]);
                // cols 1829..2217 = post_index (388)
                @memcpy(row[coord_emb_dim * 2 + 37 + idx_emb_dim ..][0..388], pf.atom_post_index_388[i * 388 ..][0..388]);
            }
        }

        // Precompute length embedding [1, D], encoding_latent [M, D], and static Fourier columns of atom_in_buf
        const len_in = try eng.allocF32(1);
        defer len_in.deinit();
        len_in.slice(f32)[0] = @log(@as(f32, @floatFromInt(M)));
        const len_emb = try eng.allocF32(D);
        defer len_emb.deinit();

        const enc_latent = try eng.allocF32(@as(usize, M) * D);
        defer enc_latent.deinit();

        // Working buffers for blocks & sampler
        const max_tok_mlp = @max(self.encoding_trunk[0].mlp_hidden, self.flow_trunk[0].mlp_hidden);
        const max_atom_mlp = @max(self.atom_encoder[0].mlp_hidden, self.atom_decoder[0].mlp_hidden);
        const max_atom_d = @max(De, Dd);

        const c_time_in = try eng.allocF32(2 * self.num_freqs);
        defer c_time_in.deinit();
        const c_emb = try eng.allocF32(D);
        defer c_emb.deinit();
        const c_atom_enc = try eng.allocF32(De);
        defer c_atom_enc.deinit();
        const c_atom_dec = try eng.allocF32(Dd);
        defer c_atom_dec.deinit();

        const c_silu_buf = try eng.allocF32(@max(D, max_atom_d));
        defer c_silu_buf.deinit();
        const mod6_buf = try eng.allocF32(6 * @max(D, max_atom_d));
        defer mod6_buf.deinit();

        // Token-level scratch
        const tok_h = try eng.allocF32(@as(usize, M) * D);
        defer tok_h.deinit();
        const tok_qkv = try eng.allocF32(@as(usize, M) * 3 * D);
        defer tok_qkv.deinit();
        const tok_q = try eng.allocF32(@as(usize, M) * D);
        defer tok_q.deinit();
        const tok_k = try eng.allocF32(@as(usize, M) * D);
        defer tok_k.deinit();
        const tok_v = try eng.allocF32(@as(usize, M) * D);
        defer tok_v.deinit();
        const tok_attn = try eng.allocF32(@as(usize, M) * D);
        defer tok_attn.deinit();
        const tok_mlp1 = try eng.allocF32(@as(usize, M) * max_tok_mlp);
        defer tok_mlp1.deinit();
        const tok_mlp3 = try eng.allocF32(@as(usize, M) * max_tok_mlp);
        defer tok_mlp3.deinit();

        // Flow / self-conditioning buffers
        const flow_lat = try eng.allocF32(@as(usize, M) * D);
        defer flow_lat.deinit();
        const flow_cat = try eng.allocF32(@as(usize, M) * 2 * D);
        defer flow_cat.deinit();
        const sc_cat = try eng.allocF32(@as(usize, M) * (D + coord_emb_dim));
        defer sc_cat.deinit();
        const sc_pos_buf = try eng.allocF32(@as(usize, N) * 3);
        defer sc_pos_buf.deinit();
        const sc_rep_pos = try eng.allocF32(@as(usize, M) * 3);
        defer sc_rep_pos.deinit();

        // Atom-level scratch
        const y_pos_buf = try eng.allocF32(@as(usize, N) * 3);
        defer y_pos_buf.deinit();
        const atom_d_buf = try eng.allocF32(@as(usize, N) * D);
        defer atom_d_buf.deinit();
        const atom_skip_buf = try eng.allocF32(@as(usize, N) * D);
        defer atom_skip_buf.deinit();
        const atom_lat = try eng.allocF32(@as(usize, N) * max_atom_d);
        defer atom_lat.deinit();
        const atom_h = try eng.allocF32(@as(usize, N) * max_atom_d);
        defer atom_h.deinit();
        const atom_qkv = try eng.allocF32(@as(usize, N) * 3 * max_atom_d);
        defer atom_qkv.deinit();
        const atom_q = try eng.allocF32(@as(usize, N) * max_atom_d);
        defer atom_q.deinit();
        const atom_k = try eng.allocF32(@as(usize, N) * max_atom_d);
        defer atom_k.deinit();
        const atom_v = try eng.allocF32(@as(usize, N) * max_atom_d);
        defer atom_v.deinit();
        const atom_attn = try eng.allocF32(@as(usize, N) * max_atom_d);
        defer atom_attn.deinit();
        const atom_mlp1 = try eng.allocF32(@as(usize, N) * max_atom_mlp);
        defer atom_mlp1.deinit();
        const atom_mlp3 = try eng.allocF32(@as(usize, N) * max_atom_mlp);
        defer atom_mlp3.deinit();
        const vel_out = try eng.allocF32(@as(usize, N) * 3);
        defer vel_out.deinit();

        // One-time GPU setup pass: length_embedder, ref_pos_emb, atom_index_from_res, encoding_trunk!
        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            self.length_embedder.forward(eng, &enc, len_in, len_emb, 1);
            eng.fourierEncode(&enc, ref_pos_buf, self.coord_freqs, atom_in_buf, N, 3, self.num_freqs, atom_in_dim, 0);
            eng.fourierEncode(&enc, a2t_f32_buf, self.index_freqs, atom_in_buf, N, 1, self.num_freqs, atom_in_dim, coord_emb_dim * 2 + 37);
            self.residue_input_proj.forward(eng, &enc, res_in_buf, enc_latent, M);
            for (self.encoding_trunk) |blk| {
                runBlock(eng, &enc, blk, enc_latent, null, res_rope.cos, res_rope.sin, M, 0, 0, c_silu_buf, mod6_buf, tok_h, tok_qkv, tok_q, tok_k, tok_v, tok_attn, tok_mlp1, tok_mlp3);
            }
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        // 2. AF3 / EDM Karras Sampling Loop (repeated for `num_samples` reusing `enc_latent`!)
        const sigmas = try karrasSigmas(allocator, opts.num_steps, opts.s_max, opts.s_min, opts.rho);
        defer allocator.free(sigmas);
        const gamma_min_r: f32 = opts.gamma_min / opts.sigma_data;

        const n3 = @as(usize, N) * 3;
        const x_noisy = try allocator.alloc(f32, n3);
        defer allocator.free(x_noisy);
        const x_denoised = try allocator.alloc(f32, n3);
        defer allocator.free(x_denoised);
        const eps_buf = try allocator.alloc(f32, n3);
        defer allocator.free(eps_buf);

        const results = try allocator.alloc([]f32, num_samples);
        var done_samples: usize = 0;
        errdefer {
            for (results[0..done_samples]) |r| allocator.free(r);
            allocator.free(results);
        }

        for (0..num_samples) |sample_idx| {
            const x = try allocator.alloc(f32, n3);
            errdefer allocator.free(x);

            // Reset self-conditioning buffer for each sample so step 0 sees zeros in sc_emb!
            @memset(sc_cat.slice(f32), 0.0);

            const sample_seed = opts.seed +% sample_idx;
            var prng = std.Random.DefaultPrng.init(sample_seed);
            const rng = prng.random();
            const ext_for_sample: ?[]const f32 = if (sample_idx == 0) opts.external_noise else null;
            if (ext_for_sample) |ext| {
                @memcpy(eps_buf, ext[0..n3]);
            } else {
                fillGaussian(rng, eps_buf);
            }
            for (x, eps_buf) |*dst, e| dst.* = sigmas[0] * e;

            var has_self_cond = false;

            for (0..opts.num_steps) |step_i| {
                const step_pool = metal.AutoreleasePool.push();
                defer step_pool.pop();

                const s_last = sigmas[step_i];
                const s_next = sigmas[step_i + 1];

                centerCoords(x);

                const gamma: f32 = if (s_next > gamma_min_r) opts.gamma_0 else 0.0;
                const s_hat: f32 = s_last * (1.0 + gamma);
                const dvar: f32 = @max(s_hat * s_hat - s_last * s_last, 0.0);
                const churn_std: f32 = opts.noise_scale * @sqrt(dvar);

                if (ext_for_sample) |ext| {
                    const off = (step_i + 1) * n3;
                    @memcpy(eps_buf, ext[off .. off + n3]);
                } else {
                    fillGaussian(rng, eps_buf);
                }
                for (x_noisy, x, eps_buf) |*xn, xi, ei| xn.* = xi + churn_std * ei;

                // Exact EDM-to-flow change of variables: t = 1/(1 + s_hat), y = t * x_noisy
                const t_val: f32 = 1.0 / (1.0 + s_hat);
                const y_dst = y_pos_buf.slice(f32);
                for (y_dst[0..n3], x_noisy) |*yd, xn| yd.* = t_val * xn;

                // Fourier-encode scalar t on CPU [2 * num_freqs]
                const c_in_s = c_time_in.slice(f32);
                for (0..self.num_freqs) |fi| {
                    const ang = t_val * self.time_freqs[fi];
                    c_in_s[fi] = @sin(ang);
                    c_in_s[self.num_freqs + fi] = @cos(ang);
                }

                // Submit the entire denoiser forward pass for this step in ONE single Metal command buffer!
                const cb = try eng.dev.commandBuffer(&eng.diag);
                const enc = try cb.encoder(&eng.diag);

                // c_emb = time_embedder(t) + length_embedder(log(M))
                eng.linear(&enc, c_time_in, self.time_mlp_w, c_emb, 1);
                eng.layerNorm(&enc, c_emb, self.time_mlp_ln_w, self.time_mlp_ln_b, c_emb, 1, D, ln_proj_eps);
                eng.addScaled(&enc, c_emb, len_emb, D, 1.0);

                // Atom encoder input: fill noised_pos_emb (cols 768..1536) -> atom_input_proj -> down_proj
                eng.fourierEncode(&enc, y_pos_buf, self.coord_freqs, atom_in_buf, N, 3, self.num_freqs, atom_in_dim, coord_emb_dim);
                self.atom_input_proj.forward(eng, &enc, atom_in_buf, atom_d_buf, N);
                self.atom_encoder_down_proj.forward(eng, &enc, atom_d_buf, atom_lat, N);
                self.atom_encoder_c_proj.forward(eng, &enc, c_emb, c_atom_enc, 1);

                for (self.atom_encoder) |blk| {
                    runBlock(eng, &enc, blk, atom_lat, c_atom_enc, atom_enc_rope.cos, atom_enc_rope.sin, N, 32, 128, c_silu_buf, mod6_buf, atom_h, atom_qkv, atom_q, atom_k, atom_v, atom_attn, atom_mlp1, atom_mlp3);
                }
                self.atom_encoder_up_proj.forward(eng, &enc, atom_lat, atom_skip_buf, N);

                // Pool atoms -> tokens: flow_lat [M, D]
                eng.poolTokens(&enc, atom_skip_buf, pool_idx_buf, pool_w_buf, flow_lat, M, pf.max_atoms_per_token, D);

                // Self-conditioning concat [flow_lat (D), sc_emb (768)] -> sc_concat_proj -> flow_lat
                eng.copyCols(&enc, flow_lat, sc_cat, M, D, D, 0, D + coord_emb_dim, 0);
                if (has_self_cond) {
                    eng.gatherRows(&enc, sc_pos_buf, rep_u32, sc_rep_pos, M, 3);
                    eng.fourierEncode(&enc, sc_rep_pos, self.coord_freqs, sc_cat, M, 3, self.num_freqs, D + coord_emb_dim, D);
                }
                eng.linear(&enc, sc_cat, self.sc_concat_proj, flow_lat, M);

                // Residue flow trunk: concat [flow_lat, enc_latent] -> flow_latent_project -> flow_trunk
                eng.copyCols(&enc, flow_lat, flow_cat, M, D, D, 0, 2 * D, 0);
                eng.copyCols(&enc, enc_latent, flow_cat, M, D, D, 0, 2 * D, D);
                self.flow_latent_project.forward(eng, &enc, flow_cat, flow_lat, M);
                for (self.flow_trunk) |blk| {
                    runBlock(eng, &enc, blk, flow_lat, c_emb, flow_rope.cos, flow_rope.sin, M, 0, 0, c_silu_buf, mod6_buf, tok_h, tok_qkv, tok_q, tok_k, tok_v, tok_attn, tok_mlp1, tok_mlp3);
                }

                // Ungroup tokens -> atoms + long skip connection -> atom_decoder_down_proj -> atom_decoder
                eng.gatherRows(&enc, flow_lat, a2t_u32, atom_d_buf, N, D);
                eng.addScaled(&enc, atom_d_buf, atom_skip_buf, N * D, 1.0);
                self.atom_decoder_down_proj.forward(eng, &enc, atom_d_buf, atom_lat, N);
                self.atom_decoder_c_proj.forward(eng, &enc, c_emb, c_atom_dec, 1);

                for (self.atom_decoder) |blk| {
                    runBlock(eng, &enc, blk, atom_lat, c_atom_dec, atom_dec_rope.cos, atom_dec_rope.sin, N, 32, 128, c_silu_buf, mod6_buf, atom_h, atom_qkv, atom_q, atom_k, atom_v, atom_attn, atom_mlp1, atom_mlp3);
                }

                // Velocity output module: AdaLNOutputModule(atom_lat, c_emb)
                eng.copyCols(&enc, c_emb, c_silu_buf, 1, D, D, 0, D, 0);
                eng.siluInplace(&enc, c_silu_buf, D);
                eng.linear(&enc, c_silu_buf, self.vel_adaln, mod6_buf, 1);
                eng.modulateLN(&enc, atom_lat, mod6_buf, atom_h, N, Dd, ln_block_eps, 0, Dd);
                eng.linear(&enc, atom_h, self.vel_linear, vel_out, N);

                enc.end();
                cb.commit();
                try cb.wait(&eng.diag);

                // EDM denoiser update + eta-scaled Euler step on CPU
                const v_s = vel_out.slice(f32);
                if (sample_idx == 0 and step_i == 0) {
                    if (opts.dump_step0_vel) |dump| {
                        @memcpy(dump[0..n3], v_s[0..n3]);
                    }
                }
                const one_minus_t: f32 = 1.0 - t_val;
                const step_mult: f32 = opts.step_scale * (s_next - s_hat) / s_hat;
                for (0..n3) |k| {
                    const xd = y_dst[k] + one_minus_t * v_s[k];
                    x_denoised[k] = xd;
                    x[k] = x_noisy[k] + step_mult * (x_noisy[k] - xd);
                }

                // Self-conditioning: center x_denoised and feed into next step!
                centerCoords(x_denoised);
                @memcpy(sc_pos_buf.slice(f32)[0..n3], x_denoised);
                has_self_cond = true;

                if (!opts.quiet and num_samples == 1 and ((step_i + 1) % 50 == 0 or step_i + 1 == opts.num_steps)) {
                    std.debug.print("  sampling step {d}/{d}\n", .{ step_i + 1, opts.num_steps });
                }
            }

            // Postprocess: center and scale by sigma_data (16.0 Angstrom)
            centerCoords(x);
            for (x) |*v| v.* *= opts.sigma_data;
            results[sample_idx] = x;
            done_samples += 1;
            if (!opts.quiet and num_samples > 1) {
                std.debug.print("      sample {d}/{d} (seed={d}) done\n", .{ sample_idx + 1, num_samples, sample_seed });
            }
        }
        return results;
    }

    pub const ConfidenceLatents = struct {
        allocator: Allocator,
        s_trunk: []f32, // [M * D]
        flow_latents: [][]f32, // [K][M * D]

        pub fn deinit(self: *ConfidenceLatents) void {
            self.allocator.free(self.s_trunk);
            for (self.flow_latents) |fl| self.allocator.free(fl);
            self.allocator.free(self.flow_latents);
            self.* = undefined;
        }
    };

    /// Run this SimpleFold2 trunk (typically `simplefold2_confidence`'s 3B trunk) at `t = 1.0`
    /// with `self_cond_pos = null` on one or more predicted structures (in Angstrom), skipping
    /// `atom_decoder` and `velocity_module`. Reuses `encoding_latent` (`s_trunk`) across all samples.
    pub fn forwardConfidenceLatents(
        self: *const Model,
        allocator: Allocator,
        eng: *gpu.Engine,
        pf: *const feat.ProteinFeatures,
        e1_raw: []const f32,
        esmc_raw: []const f32,
        coords_list: []const []const f32,
    ) !ConfidenceLatents {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const M = pf.n_tokens;
        const N = pf.n_atoms;
        const D = self.hidden_size;
        const De = self.atom_enc_dim;
        const coord_emb_dim: u32 = 3 * 2 * self.num_freqs;
        const idx_emb_dim: u32 = 2 * self.num_freqs;
        const atom_in_dim: u32 = self.atom_input_proj.proj.in_dim;
        const res_in_dim: u32 = self.residue_input_proj.proj.in_dim;

        const e1_mix = try mixAndNormPlm(allocator, e1_raw, self.esm_combine_e1, M, e1.out_layers, e1.hidden_size);
        defer allocator.free(e1_mix);
        const esmc_mix = try mixAndNormPlm(allocator, esmc_raw, self.esm_combine_esmc, M, esmc.out_layers, esmc.d_model);
        defer allocator.free(esmc_mix);

        const res_in_buf = try eng.allocF32(@as(usize, M) * res_in_dim);
        defer res_in_buf.deinit();
        {
            const dst = res_in_buf.slice(f32);
            for (0..M) |t| {
                const row = dst[t * res_in_dim ..][0..res_in_dim];
                @memcpy(row[0..37], pf.res_feat[t * 37 ..][0..37]);
                @memcpy(row[37 .. 37 + e1.hidden_size], e1_mix[t * e1.hidden_size ..][0..e1.hidden_size]);
                @memcpy(row[37 + e1.hidden_size .. 37 + e1.hidden_size + esmc.d_model], esmc_mix[t * esmc.d_model ..][0..esmc.d_model]);
            }
        }

        const res_rope = try buildNDimRoPE(eng, pf.residue_pe_pos, M, self.encoding_trunk[0].head_dim, self.encoding_trunk[0].rope_bases);
        defer res_rope.cos.deinit();
        defer res_rope.sin.deinit();
        const flow_rope = try buildNDimRoPE(eng, pf.residue_pe_pos, M, self.flow_trunk[0].head_dim, self.flow_trunk[0].rope_bases);
        defer flow_rope.cos.deinit();
        defer flow_rope.sin.deinit();
        const atom_enc_rope = try buildNDimRoPE(eng, pf.atom_pe_pos, N, self.atom_encoder[0].head_dim, self.atom_encoder[0].rope_bases);
        defer atom_enc_rope.cos.deinit();
        defer atom_enc_rope.sin.deinit();

        const pool_idx_buf = try eng.allocU32(@as(usize, M) * pf.max_atoms_per_token);
        defer pool_idx_buf.deinit();
        @memcpy(pool_idx_buf.slice(u32)[0 .. @as(usize, M) * pf.max_atoms_per_token], pf.pool_idx);
        const pool_w_buf = try eng.allocF32(@as(usize, M) * pf.max_atoms_per_token);
        defer pool_w_buf.deinit();
        @memcpy(pool_w_buf.slice(f32)[0 .. @as(usize, M) * pf.max_atoms_per_token], pf.pool_w);
        const ref_pos_buf = try eng.allocF32(@as(usize, N) * 3);
        defer ref_pos_buf.deinit();
        @memcpy(ref_pos_buf.slice(f32)[0 .. @as(usize, N) * 3], pf.ref_pos_scaled);
        const a2t_f32_buf = try eng.allocF32(N);
        defer a2t_f32_buf.deinit();
        @memcpy(a2t_f32_buf.slice(f32)[0..N], pf.atom_to_token_f32);

        const atom_in_buf = try eng.allocF32(@as(usize, N) * atom_in_dim);
        defer atom_in_buf.deinit();
        {
            const dst = atom_in_buf.slice(f32);
            for (0..N) |i| {
                const row = dst[i * atom_in_dim ..][0..atom_in_dim];
                @memcpy(row[coord_emb_dim * 2 .. coord_emb_dim * 2 + 37], pf.atom_res_feat_37[i * 37 ..][0..37]);
                @memcpy(row[coord_emb_dim * 2 + 37 + idx_emb_dim ..][0..388], pf.atom_post_index_388[i * 388 ..][0..388]);
            }
        }

        const len_in = try eng.allocF32(1);
        defer len_in.deinit();
        len_in.slice(f32)[0] = @log(@as(f32, @floatFromInt(M)));
        const len_emb = try eng.allocF32(D);
        defer len_emb.deinit();
        const enc_latent = try eng.allocF32(@as(usize, M) * D);
        defer enc_latent.deinit();

        const max_tok_mlp = @max(self.encoding_trunk[0].mlp_hidden, self.flow_trunk[0].mlp_hidden);
        const atom_mlp_h = self.atom_encoder[0].mlp_hidden;

        const c_time_in = try eng.allocF32(2 * self.num_freqs);
        defer c_time_in.deinit();
        // t = 1.0 Fourier encoding
        {
            const c_in_s = c_time_in.slice(f32);
            for (0..self.num_freqs) |fi| {
                const ang = self.time_freqs[fi];
                c_in_s[fi] = @sin(ang);
                c_in_s[self.num_freqs + fi] = @cos(ang);
            }
        }
        const c_emb = try eng.allocF32(D);
        defer c_emb.deinit();
        const c_atom_enc = try eng.allocF32(De);
        defer c_atom_enc.deinit();
        const c_silu_buf = try eng.allocF32(@max(D, De));
        defer c_silu_buf.deinit();
        const mod6_buf = try eng.allocF32(6 * @max(D, De));
        defer mod6_buf.deinit();

        const tok_h = try eng.allocF32(@as(usize, M) * D);
        defer tok_h.deinit();
        const tok_qkv = try eng.allocF32(@as(usize, M) * 3 * D);
        defer tok_qkv.deinit();
        const tok_q = try eng.allocF32(@as(usize, M) * D);
        defer tok_q.deinit();
        const tok_k = try eng.allocF32(@as(usize, M) * D);
        defer tok_k.deinit();
        const tok_v = try eng.allocF32(@as(usize, M) * D);
        defer tok_v.deinit();
        const tok_attn = try eng.allocF32(@as(usize, M) * D);
        defer tok_attn.deinit();
        const tok_mlp1 = try eng.allocF32(@as(usize, M) * max_tok_mlp);
        defer tok_mlp1.deinit();
        const tok_mlp3 = try eng.allocF32(@as(usize, M) * max_tok_mlp);
        defer tok_mlp3.deinit();

        const flow_lat = try eng.allocF32(@as(usize, M) * D);
        defer flow_lat.deinit();
        const flow_cat = try eng.allocF32(@as(usize, M) * 2 * D);
        defer flow_cat.deinit();
        const sc_cat = try eng.allocF32(@as(usize, M) * (D + coord_emb_dim)); // zero-initialized!
        defer sc_cat.deinit();

        const y_pos_buf = try eng.allocF32(@as(usize, N) * 3);
        defer y_pos_buf.deinit();
        const atom_d_buf = try eng.allocF32(@as(usize, N) * D);
        defer atom_d_buf.deinit();
        const atom_skip_buf = try eng.allocF32(@as(usize, N) * D);
        defer atom_skip_buf.deinit();
        const atom_lat = try eng.allocF32(@as(usize, N) * De);
        defer atom_lat.deinit();
        const atom_h = try eng.allocF32(@as(usize, N) * De);
        defer atom_h.deinit();
        const atom_qkv = try eng.allocF32(@as(usize, N) * 3 * De);
        defer atom_qkv.deinit();
        const atom_q = try eng.allocF32(@as(usize, N) * De);
        defer atom_q.deinit();
        const atom_k = try eng.allocF32(@as(usize, N) * De);
        defer atom_k.deinit();
        const atom_v = try eng.allocF32(@as(usize, N) * De);
        defer atom_v.deinit();
        const atom_attn = try eng.allocF32(@as(usize, N) * De);
        defer atom_attn.deinit();
        const atom_mlp1 = try eng.allocF32(@as(usize, N) * atom_mlp_h);
        defer atom_mlp1.deinit();
        const atom_mlp3 = try eng.allocF32(@as(usize, N) * atom_mlp_h);
        defer atom_mlp3.deinit();

        // One-time setup: c_emb(t=1), static atom_in_buf columns, encoding_trunk -> s_trunk!
        {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            self.length_embedder.forward(eng, &enc, len_in, len_emb, 1);
            eng.linear(&enc, c_time_in, self.time_mlp_w, c_emb, 1);
            eng.layerNorm(&enc, c_emb, self.time_mlp_ln_w, self.time_mlp_ln_b, c_emb, 1, D, ln_proj_eps);
            eng.addScaled(&enc, c_emb, len_emb, D, 1.0);
            self.atom_encoder_c_proj.forward(eng, &enc, c_emb, c_atom_enc, 1);

            eng.fourierEncode(&enc, ref_pos_buf, self.coord_freqs, atom_in_buf, N, 3, self.num_freqs, atom_in_dim, 0);
            eng.fourierEncode(&enc, a2t_f32_buf, self.index_freqs, atom_in_buf, N, 1, self.num_freqs, atom_in_dim, coord_emb_dim * 2 + 37);
            self.residue_input_proj.forward(eng, &enc, res_in_buf, enc_latent, M);
            for (self.encoding_trunk) |blk| {
                runBlock(eng, &enc, blk, enc_latent, null, res_rope.cos, res_rope.sin, M, 0, 0, c_silu_buf, mod6_buf, tok_h, tok_qkv, tok_q, tok_k, tok_v, tok_attn, tok_mlp1, tok_mlp3);
            }
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);
        }

        const s_trunk = try allocator.alloc(f32, @as(usize, M) * D);
        errdefer allocator.free(s_trunk);
        @memcpy(s_trunk, enc_latent.slice(f32)[0 .. @as(usize, M) * D]);

        const flow_latents = try allocator.alloc([]f32, coords_list.len);
        errdefer allocator.free(flow_latents);
        var done: usize = 0;
        errdefer for (flow_latents[0..done]) |fl| allocator.free(fl);

        const n3 = @as(usize, N) * 3;
        for (coords_list, 0..) |coords, si| {
            const y_dst = y_pos_buf.slice(f32);
            for (0..n3) |k| y_dst[k] = coords[k] / feat.coord_scale;

            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);
            eng.fourierEncode(&enc, y_pos_buf, self.coord_freqs, atom_in_buf, N, 3, self.num_freqs, atom_in_dim, coord_emb_dim);
            self.atom_input_proj.forward(eng, &enc, atom_in_buf, atom_d_buf, N);
            self.atom_encoder_down_proj.forward(eng, &enc, atom_d_buf, atom_lat, N);
            for (self.atom_encoder) |blk| {
                runBlock(eng, &enc, blk, atom_lat, c_atom_enc, atom_enc_rope.cos, atom_enc_rope.sin, N, 32, 128, c_silu_buf, mod6_buf, atom_h, atom_qkv, atom_q, atom_k, atom_v, atom_attn, atom_mlp1, atom_mlp3);
            }
            self.atom_encoder_up_proj.forward(eng, &enc, atom_lat, atom_skip_buf, N);
            eng.poolTokens(&enc, atom_skip_buf, pool_idx_buf, pool_w_buf, flow_lat, M, pf.max_atoms_per_token, D);

            // self_cond_pos = null -> sc_cat[:, D:] remains all zeros!
            eng.copyCols(&enc, flow_lat, sc_cat, M, D, D, 0, D + coord_emb_dim, 0);
            eng.linear(&enc, sc_cat, self.sc_concat_proj, flow_lat, M);

            eng.copyCols(&enc, flow_lat, flow_cat, M, D, D, 0, 2 * D, 0);
            eng.copyCols(&enc, enc_latent, flow_cat, M, D, D, 0, 2 * D, D);
            self.flow_latent_project.forward(eng, &enc, flow_cat, flow_lat, M);
            for (self.flow_trunk) |blk| {
                runBlock(eng, &enc, blk, flow_lat, c_emb, flow_rope.cos, flow_rope.sin, M, 0, 0, c_silu_buf, mod6_buf, tok_h, tok_qkv, tok_q, tok_k, tok_v, tok_attn, tok_mlp1, tok_mlp3);
            }
            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);

            const fl = try allocator.alloc(f32, @as(usize, M) * D);
            @memcpy(fl, flow_lat.slice(f32)[0 .. @as(usize, M) * D]);
            flow_latents[si] = fl;
            done += 1;
        }

        return .{
            .allocator = allocator,
            .s_trunk = s_trunk,
            .flow_latents = flow_latents,
        };
    }
};
