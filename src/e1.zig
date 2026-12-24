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

/// Map any ASCII amino acid character (including ambiguous codes X/B/Z/U/O/J in MSAs)
/// to its exact Profluent-Bio E1 vocabulary token ID.
pub fn tokenId(ch: u8) u32 {
    const up = std.ascii.toUpper(ch);
    if (feat.aa.lookup(up)) |tpl| return tpl.e1_id;
    return switch (up) {
        'B' => 9,
        'J' => 17,
        'O' => 22,
        'U' => 28,
        'Z' => 33,
        else => 31, // 'X'
    };
}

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
        eng.beginWeightCacheStore(&store, true);
        errdefer eng.abortWeightCache();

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

        eng.endWeightCache();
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

    fn buildRotaryForPositions(eng: *gpu.Engine, pos_ids: []const u32, base: f32) !struct { cos: metal.Buffer, sin: metal.Buffer } {
        const L: usize = pos_ids.len;
        const cos_b = try eng.allocF32(L * head_dim);
        errdefer cos_b.deinit();
        const sin_b = try eng.allocF32(L * head_dim);
        errdefer sin_b.deinit();

        const cs = cos_b.slice(f32);
        const ss = sin_b.slice(f32);
        const half: usize = head_dim / 2;
        var inv_freq: [half]f32 = undefined;
        for (0..half) |j| {
            const exp_v: f32 = -@as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(head_dim));
            inv_freq[j] = std.math.pow(f32, base, exp_v);
        }
        for (pos_ids, 0..) |pos, idx| {
            const pf: f32 = @floatFromInt(pos);
            for (0..half) |j| {
                const ang = pf * inv_freq[j];
                const c = @cos(ang);
                const s = @sin(ang);
                cs[idx * head_dim + j] = c;
                cs[idx * head_dim + half + j] = c;
                ss[idx * head_dim + j] = s;
                ss[idx * head_dim + half + j] = s;
            }
        }
        return .{ .cos = cos_b, .sin = sin_b };
    }

    /// Run E1-600M on a single protein sequence (single-sequence mode, no MSA).
    pub fn embedSequence(self: *const Model, allocator: Allocator, eng: *gpu.Engine, sequence: []const u8) ![]f32 {
        return self.embedSequenceWithContext(allocator, eng, sequence, &.{});
    }

    /// Run E1-600M on `context_seqs` (homologous MSA rows) followed by `sequence` (query).
    /// Matches `E1BatchPreparer.prepare_multiseq` and `simplefold2/model/mlx/plm/e1.py`.
    /// Returns owned float32 slice of shape `[sequence.len, 31, 1280]`.
    pub fn embedSequenceWithContext(
        self: *const Model,
        allocator: Allocator,
        eng: *gpu.Engine,
        sequence: []const u8,
        context_seqs: []const []const u8,
    ) ![]f32 {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const seq_len: usize = sequence.len;
        const n_ctx: usize = context_seqs.len;
        const max_seqs: usize = self.embed_seq_id.len / hidden_size;
        if (n_ctx + 1 > max_seqs) return error.TooManyMsaSequences;

        var total_tokens: usize = seq_len + 4;
        for (context_seqs) |cs| total_tokens += cs.len + 4;
        const L: u32 = @intCast(total_tokens);

        const within_pos = try allocator.alloc(u32, total_tokens);
        defer allocator.free(within_pos);
        const global_pos = try allocator.alloc(u32, total_tokens);
        defer allocator.free(global_pos);

        const seq_ids_buf = try eng.allocU32(total_tokens);
        defer seq_ids_buf.deinit();
        const seq_ids = seq_ids_buf.slice(u32);

        const x_buf = try eng.allocF32(total_tokens * hidden_size);
        defer x_buf.deinit();
        const xs = x_buf.slice(f32);

        const appendSeq = struct {
            fn write(
                model: *const Model,
                dst_x: []f32,
                dst_wpos: []u32,
                dst_gpos: []u32,
                dst_sids: []u32,
                cursor: *usize,
                sid: u32,
                seq: []const u8,
            ) void {
                const s_emb = model.embed_seq_id[@as(usize, sid) * hidden_size ..][0..hidden_size];
                const writeTok = struct {
                    fn one(m: *const Model, x_all: []f32, wp: []u32, gp: []u32, si: []u32, cur: *usize, local_p: u32, s_id: u32, s_vec: []const f32, tid: u32) void {
                        const pos = cur.*;
                        const tok_row = m.embed_tokens[@as(usize, tid) * hidden_size ..][0..hidden_size];
                        const dst = x_all[pos * hidden_size ..][0..hidden_size];
                        for (dst, tok_row, s_vec) |*d, t, s| d.* = t + s;
                        wp[pos] = local_p;
                        gp[pos] = @intCast(pos);
                        si[pos] = s_id;
                        cur.* = pos + 1;
                    }
                }.one;
                var lp: u32 = 0;
                writeTok(model, dst_x, dst_wpos, dst_gpos, dst_sids, cursor, lp, sid, s_emb, 1); // <bos>
                lp += 1;
                writeTok(model, dst_x, dst_wpos, dst_gpos, dst_sids, cursor, lp, sid, s_emb, 6); // '1'
                lp += 1;
                for (seq) |ch| {
                    writeTok(model, dst_x, dst_wpos, dst_gpos, dst_sids, cursor, lp, sid, s_emb, tokenId(ch));
                    lp += 1;
                }
                writeTok(model, dst_x, dst_wpos, dst_gpos, dst_sids, cursor, lp, sid, s_emb, 7); // '2'
                lp += 1;
                writeTok(model, dst_x, dst_wpos, dst_gpos, dst_sids, cursor, lp, sid, s_emb, 2); // <eos>
            }
        }.write;

        var cursor: usize = 0;
        for (context_seqs, 0..) |cseq, ci| {
            appendSeq(self, xs, within_pos, global_pos, seq_ids, &cursor, @intCast(ci), cseq);
        }
        const query_start = cursor;
        appendSeq(self, xs, within_pos, global_pos, seq_ids, &cursor, @intCast(n_ctx), sequence);
        std.debug.assert(cursor == total_tokens);

        const rot_within = try buildRotaryForPositions(eng, within_pos, rope_theta_within);
        defer rot_within.cos.deinit();
        defer rot_within.sin.deinit();
        const rot_global = try buildRotaryForPositions(eng, global_pos, rope_theta_global);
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
            fn store(dst: []f32, src_x: []const f32, layer_idx: usize, q_start: usize, slen: usize) void {
                for (0..slen) |pos| {
                    const s_row = src_x[(q_start + 2 + pos) * hidden_size ..][0..hidden_size];
                    const d_row = dst[(pos * out_layers + layer_idx) * hidden_size ..][0..hidden_size];
                    @memcpy(d_row, s_row);
                }
            }
        }.store;

        // Layer 0 state = input embedding before layer 0
        copyQuerySlice(out, xs, 0, query_start, seq_len);

        const has_msa = n_ctx > 0;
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

            const mask_mode: gpu.SdpaMaskMode = if (!has_msa)
                .none
            else if (layer.is_global)
                .seq_causal
            else
                .seq_within;
            eng.sdpaEx(&enc, q_buf, k_buf, v_buf, mask_mode, if (has_msa) seq_ids_buf else null, attn_out, L, num_heads, num_heads, head_dim, 0, 0);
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
                // Call `x_buf.slice(f32)` fresh each iteration so discrete-VRAM backends (CUDA) sync after cb.wait().
                copyQuerySlice(out, x_buf.slice(f32), li + 1, query_start, seq_len);
            } else {
                copyQuerySlice(out, h_buf.slice(f32), num_layers, query_start, seq_len);
            }
        }

        return out;
    }

    /// Embed every chain in `pf` (with optional per-chain MSA context slices, deduplicating identical
    /// single-sequence chains for homomers) and return `[pf.n_tokens, 31, 1280]`.
    pub fn embedProtein(
        self: *const Model,
        allocator: Allocator,
        eng: *gpu.Engine,
        pf: *const feat.ProteinFeatures,
        chain_contexts: ?[]const []const []const u8,
    ) ![]f32 {
        const out = try allocator.alloc(f32, @as(usize, pf.n_tokens) * out_layers * hidden_size);
        errdefer allocator.free(out);
        var tok_off: usize = 0;
        for (pf.chains, 0..) |ch, ci| {
            const ctx: []const []const u8 = if (chain_contexts) |cc|
                (if (ci < cc.len) cc[ci] else &.{})
            else
                &.{};

            var reused = false;
            if (ctx.len == 0) {
                var prev_off: usize = 0;
                for (pf.chains[0..ci], 0..) |prev, pi| {
                    const prev_has_ctx = if (chain_contexts) |cc| (pi < cc.len and cc[pi].len > 0) else false;
                    if (!prev_has_ctx and std.mem.eql(u8, prev.sequence, ch.sequence)) {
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
            }
            if (!reused) {
                const c_emb = try self.embedSequenceWithContext(allocator, eng, ch.sequence, ctx);
                defer allocator.free(c_emb);
                const count = ch.sequence.len * out_layers * hidden_size;
                @memcpy(out[tok_off * out_layers * hidden_size ..][0..count], c_emb);
            }
            tok_off += ch.sequence.len;
        }
        return out;
    }
};
