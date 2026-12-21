//! Profluent-Bio E1-600M protein language model on Apple Metal GPU.
//!
//! Architecture (matches `Profluent-Bio/E1-600m` & `simplefold2/model/mlx/plm/e1.py`):
//!   - hidden_size = 1280, intermediate_size = 3840, num_layers = 30
//!   - num_heads = 20, head_dim = 64, clip_qkv = 8.0, rms_norm_eps = 1e-5
//!   - RoPE: theta = 10000 (within-seq) or 500000 (global, every 3rd layer: i = 2, 5, ..., 29)
//!   - Output: 31 layer states per query residue (input embedding + 29 intermediate + final RMSNorm).

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = gpu.metal;
const st = @import("safetensors.zig");
const feat = @import("featurize.zig");

pub const hidden_size: u32 = 1280;
pub const intermediate_size: u32 = 3840;
pub const num_layers: u32 = 30;
pub const num_heads: u32 = 20;
pub const head_dim: u32 = 64;
pub const rms_eps: f32 = 1e-5;
pub const clip_qkv: f32 = 8.0;
pub const rope_theta_within: f32 = 10000.0;
pub const rope_theta_global: f32 = 500000.0;
pub const out_layers: u32 = num_layers + 1; // 31

const LayerWeights = struct {
    in_norm: metal.Buffer,
    q_proj: gpu.Linear,
    k_proj: gpu.Linear,
    v_proj: gpu.Linear,
    o_proj: gpu.Linear,
    post_norm: metal.Buffer,
    w1: gpu.Linear,
    w2: gpu.Linear,
    w3: gpu.Linear,
    is_global: bool,

    fn deinit(self: LayerWeights) void {
        self.in_norm.deinit();
        self.q_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.o_proj.deinit();
        self.post_norm.deinit();
        self.w1.deinit();
        self.w2.deinit();
        self.w3.deinit();
    }
};

pub const Model = struct {
    allocator: Allocator,
    embed_tokens: []f32, // [34, 1280]
    embed_seq_id: []f32, // [512, 1280]
    layers: [num_layers]LayerWeights,
    final_norm: metal.Buffer,

    pub fn load(allocator: Allocator, eng: *gpu.Engine, path: []const u8) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const tok_info = store.get("model.embed_tokens.weight") orelse return error.MissingTensor;
        const embed_tokens = try allocator.alloc(f32, tok_info.numel());
        errdefer allocator.free(embed_tokens);
        try store.copyAsF32("model.embed_tokens.weight", embed_tokens);

        const seq_info = store.get("model.embed_seq_id.weight") orelse return error.MissingTensor;
        const embed_seq_id = try allocator.alloc(f32, seq_info.numel());
        errdefer allocator.free(embed_seq_id);
        try store.copyAsF32("model.embed_seq_id.weight", embed_seq_id);

        const final_norm = try eng.loadF32(&store, "model.norm.weight");
        errdefer final_norm.deinit();

        var layers: [num_layers]LayerWeights = undefined;
        var loaded: usize = 0;
        errdefer for (layers[0..loaded]) |l| l.deinit();

        var buf: [160]u8 = undefined;
        for (0..num_layers) |i| {
            const p_in = try std.fmt.bufPrint(&buf, "model.layers.{d}.norm_attn_norm.input_layernorm.weight", .{i});
            const in_norm = try eng.loadF32(&store, p_in);
            errdefer in_norm.deinit();

            const p_q = try std.fmt.bufPrint(&buf, "model.layers.{d}.norm_attn_norm.self_attn.q_proj", .{i});
            const q_proj = try eng.loadLinear(&store, p_q, false, true);
            errdefer q_proj.deinit();

            const p_k = try std.fmt.bufPrint(&buf, "model.layers.{d}.norm_attn_norm.self_attn.k_proj", .{i});
            const k_proj = try eng.loadLinear(&store, p_k, false, true);
            errdefer k_proj.deinit();

            const p_v = try std.fmt.bufPrint(&buf, "model.layers.{d}.norm_attn_norm.self_attn.v_proj", .{i});
            const v_proj = try eng.loadLinear(&store, p_v, false, true);
            errdefer v_proj.deinit();

            const p_o = try std.fmt.bufPrint(&buf, "model.layers.{d}.norm_attn_norm.self_attn.o_proj", .{i});
            const o_proj = try eng.loadLinear(&store, p_o, false, true);
            errdefer o_proj.deinit();

            const p_post = try std.fmt.bufPrint(&buf, "model.layers.{d}.norm_attn_norm.post_attention_layernorm.weight", .{i});
            const post_norm = try eng.loadF32(&store, p_post);
            errdefer post_norm.deinit();

            const p_w1 = try std.fmt.bufPrint(&buf, "model.layers.{d}.ffn.mlp.w1", .{i});
            const w1 = try eng.loadLinear(&store, p_w1, false, true);
            errdefer w1.deinit();

            const p_w2 = try std.fmt.bufPrint(&buf, "model.layers.{d}.ffn.mlp.w2", .{i});
            const w2 = try eng.loadLinear(&store, p_w2, false, true);
            errdefer w2.deinit();

            const p_w3 = try std.fmt.bufPrint(&buf, "model.layers.{d}.ffn.mlp.w3", .{i});
            const w3 = try eng.loadLinear(&store, p_w3, false, true);
            errdefer w3.deinit();

            layers[i] = .{
                .in_norm = in_norm,
                .q_proj = q_proj,
                .k_proj = k_proj,
                .v_proj = v_proj,
                .o_proj = o_proj,
                .post_norm = post_norm,
                .w1 = w1,
                .w2 = w2,
                .w3 = w3,
                .is_global = ((i + 1) % 3) == 0,
            };
            loaded += 1;
        }

        return .{
            .allocator = allocator,
            .embed_tokens = embed_tokens,
            .embed_seq_id = embed_seq_id,
            .layers = layers,
            .final_norm = final_norm,
        };
    }

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.embed_tokens);
        self.allocator.free(self.embed_seq_id);
        for (self.layers) |l| l.deinit();
        self.final_norm.deinit();
        self.* = undefined;
    }

    fn buildRotary(eng: *gpu.Engine, L: u32, base: f32) !struct { cos: metal.Buffer, sin: metal.Buffer } {
        const cos_b = try eng.allocF32(@as(usize, L) * head_dim);
        errdefer cos_b.deinit();
        const sin_b = try eng.allocF32(@as(usize, L) * head_dim);
        errdefer sin_b.deinit();

        const cs = cos_b.slice(f32);
        const ss = sin_b.slice(f32);
        const half: usize = head_dim / 2;
        var inv_freq: [half]f32 = undefined;
        for (0..half) |j| {
            const exp_v: f32 = -@as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(head_dim));
            inv_freq[j] = std.math.pow(f32, base, exp_v);
        }
        for (0..L) |pos| {
            const pf: f32 = @floatFromInt(pos);
            for (0..half) |j| {
                const ang = pf * inv_freq[j];
                const c = @cos(ang);
                const s = @sin(ang);
                cs[pos * head_dim + j] = c;
                cs[pos * head_dim + half + j] = c;
                ss[pos * head_dim + j] = s;
                ss[pos * head_dim + half + j] = s;
            }
        }
        return .{ .cos = cos_b, .sin = sin_b };
    }

    /// Run E1-600M on a single protein sequence (single-sequence mode, no MSA).
    /// Returns owned float32 slice of shape `[seq.len, 31, 1280]` (matching SimpleFold2's E1 raw states).
    pub fn embedSequence(self: *const Model, allocator: Allocator, eng: *gpu.Engine, sequence: []const u8) ![]f32 {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        // E1 single-sequence tokenization: [1 (<bos>), 6 ('1'), ...aa_ids..., 7 ('2'), 2 (<eos>)]
        const seq_len: usize = sequence.len;
        const L: u32 = @intCast(seq_len + 4);
        const x_buf = try eng.allocF32(@as(usize, L) * hidden_size);
        defer x_buf.deinit();

        const xs = x_buf.slice(f32);
        const seq0 = self.embed_seq_id[0..hidden_size];
        const special_ids = [_]u32{ 1, 6, 7, 2 };
        // Position 0: <bos> (1), Position 1: '1' (6)
        for (0..2) |p| {
            const tok_row = self.embed_tokens[@as(usize, special_ids[p]) * hidden_size ..][0..hidden_size];
            const dst = xs[p * hidden_size ..][0..hidden_size];
            for (dst, tok_row, seq0) |*d, t, s| d.* = t + s;
        }
        // Positions 2 .. 2 + seq_len - 1: query amino acids
        for (sequence, 0..) |c, i| {
            const tpl = feat.aa.lookup(c) orelse return error.UnsupportedAminoAcid;
            const tok_row = self.embed_tokens[@as(usize, tpl.e1_id) * hidden_size ..][0..hidden_size];
            const dst = xs[(2 + i) * hidden_size ..][0..hidden_size];
            for (dst, tok_row, seq0) |*d, t, s| d.* = t + s;
        }
        // Last 2 positions: '2' (7), <eos> (2)
        for (0..2) |p| {
            const tok_row = self.embed_tokens[@as(usize, special_ids[2 + p]) * hidden_size ..][0..hidden_size];
            const dst = xs[(2 + seq_len + p) * hidden_size ..][0..hidden_size];
            for (dst, tok_row, seq0) |*d, t, s| d.* = t + s;
        }

        const rot_within = try buildRotary(eng, L, rope_theta_within);
        defer rot_within.cos.deinit();
        defer rot_within.sin.deinit();
        const rot_global = try buildRotary(eng, L, rope_theta_global);
        defer rot_global.cos.deinit();
        defer rot_global.sin.deinit();

        // Scratch buffers on GPU
        const h_buf = try eng.allocF32(@as(usize, L) * hidden_size);
        defer h_buf.deinit();
        const q_buf = try eng.allocF32(@as(usize, L) * hidden_size);
        defer q_buf.deinit();
        const k_buf = try eng.allocF32(@as(usize, L) * hidden_size);
        defer k_buf.deinit();
        const v_buf = try eng.allocF32(@as(usize, L) * hidden_size);
        defer v_buf.deinit();
        const attn_out = try eng.allocF32(@as(usize, L) * hidden_size);
        defer attn_out.deinit();
        const ffn1 = try eng.allocF32(@as(usize, L) * intermediate_size);
        defer ffn1.deinit();
        const ffn3 = try eng.allocF32(@as(usize, L) * intermediate_size);
        defer ffn3.deinit();

        // Output host buffer: [seq_len, 31, 1280]
        const out = try allocator.alloc(f32, seq_len * out_layers * hidden_size);
        errdefer allocator.free(out);

        const copyQuerySlice = struct {
            fn store(dst: []f32, src_x: []const f32, layer_idx: usize, slen: usize) void {
                for (0..slen) |pos| {
                    const s_row = src_x[(2 + pos) * hidden_size ..][0..hidden_size];
                    const d_row = dst[(pos * out_layers + layer_idx) * hidden_size ..][0..hidden_size];
                    @memcpy(d_row, s_row);
                }
            }
        }.store;

        // Layer 0 state = input embedding before layer 0
        copyQuerySlice(out, xs, 0, seq_len);

        // Run each layer (commit per layer so we can snapshot hidden_states[layer_idx+1] from unified memory)
        for (self.layers, 0..) |layer, li| {
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);

            // 1. RMSNorm -> Q, K, V -> clip [-8, 8] -> RoPE -> SDPA -> O -> residual add
            eng.rmsNorm(&enc, x_buf, layer.in_norm, h_buf, L, hidden_size, rms_eps, false);
            eng.linear(&enc, h_buf, layer.q_proj, q_buf, L);
            eng.linear(&enc, h_buf, layer.k_proj, k_buf, L);
            eng.linear(&enc, h_buf, layer.v_proj, v_buf, L);

            eng.clipInplace(&enc, q_buf, L * hidden_size, clip_qkv);
            eng.clipInplace(&enc, k_buf, L * hidden_size, clip_qkv);
            eng.clipInplace(&enc, v_buf, L * hidden_size, clip_qkv);

            const rot = if (layer.is_global) rot_global else rot_within;
            eng.rope1D(&enc, q_buf, rot.cos, rot.sin, L, num_heads, head_dim);
            eng.rope1D(&enc, k_buf, rot.cos, rot.sin, L, num_heads, head_dim);

            // Single sequence has no padding: all positions attend to all positions!
            eng.sdpa(&enc, q_buf, k_buf, v_buf, null, attn_out, L, num_heads, num_heads, head_dim, 0, 0);
            eng.linear(&enc, attn_out, layer.o_proj, h_buf, L);
            eng.addScaled(&enc, x_buf, h_buf, L * hidden_size, 1.0);

            // 2. Post-attention RMSNorm -> SwiGLU FFN -> residual add
            eng.rmsNorm(&enc, x_buf, layer.post_norm, h_buf, L, hidden_size, rms_eps, false);
            eng.linear(&enc, h_buf, layer.w1, ffn1, L);
            eng.linear(&enc, h_buf, layer.w3, ffn3, L);
            eng.siluMul(&enc, ffn1, ffn3, ffn1, L * intermediate_size);
            eng.linear(&enc, ffn1, layer.w2, h_buf, L);
            eng.addScaled(&enc, x_buf, h_buf, L * hidden_size, 1.0);

            // On the final layer, also apply final RMSNorm into h_buf!
            if (li + 1 == num_layers) {
                eng.rmsNorm(&enc, x_buf, self.final_norm, h_buf, L, hidden_size, rms_eps, false);
            }

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);

            if (li + 1 < num_layers) {
                copyQuerySlice(out, xs, li + 1, seq_len);
            } else {
                copyQuerySlice(out, h_buf.slice(f32), num_layers, seq_len);
            }
        }

        return out;
    }

    /// Embed every chain in `pf` (deduplicating identical chains for homomers)
    /// and return `[pf.n_tokens, 31, 1280]`.
    pub fn embedProtein(self: *const Model, allocator: Allocator, eng: *gpu.Engine, pf: *const feat.ProteinFeatures) ![]f32 {
        const out = try allocator.alloc(f32, @as(usize, pf.n_tokens) * out_layers * hidden_size);
        errdefer allocator.free(out);
        var tok_off: usize = 0;
        for (pf.chains, 0..) |ch, ci| {
            var reused = false;
            var prev_off: usize = 0;
            for (pf.chains[0..ci]) |prev| {
                if (std.mem.eql(u8, prev.sequence, ch.sequence)) {
                    const count = ch.sequence.len * out_layers * hidden_size;
                    @memcpy(
                        out[tok_off * out_layers * hidden_size ..][0..count],
                        out[prev_off * out_layers * hidden_size ..][0..count],
                    );
                    reused = true;
                    break;
                }
                prev_off += prev.sequence.len;
            }
            if (!reused) {
                const c_emb = try self.embedSequence(allocator, eng, ch.sequence);
                defer allocator.free(c_emb);
                const count = ch.sequence.len * out_layers * hidden_size;
                @memcpy(out[tok_off * out_layers * hidden_size ..][0..count], c_emb);
            }
            tok_off += ch.sequence.len;
        }
        return out;
    }
};
