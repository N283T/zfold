//! Biohub ESMC-6B protein language model on Apple Metal GPU.
//!
//! Architecture (matches `biohub/ESMC-6B` & `simplefold2/model/mlx/plm/esmc.py`):
//!   - d_model = 2560, n_heads = 40, head_dim = 64, n_layers = 80, ffn_dim = 6912
//!   - residue_scaling_factor = sqrt(80 / 36)
//!   - Q/K LayerNorm across full d_model before head reshape, 1D RoPE (base = 10000)
//!   - Split-half SwiGLU FFN: `w_down(silu(h[:6912]) * h[6912:])`
//!   - Output: 81 layer states per residue (80 block outputs + 1 post-final-norm output).

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = gpu.metal;
const st = @import("safetensors.zig");
const feat = @import("featurize.zig");

pub const d_model: u32 = 2560;
pub const n_heads: u32 = 40;
pub const head_dim: u32 = 64;
pub const n_layers: u32 = 80;
pub const ffn_dim: u32 = 6912; // ((8/3 * 2560) + 255) // 256 * 256
pub const ln_eps: f32 = 1e-5;
pub const rope_base: f32 = 10000.0;
pub const out_layers: u32 = n_layers + 1; // 81
pub const inv_res_scale: f32 = 1.0 / @sqrt(@as(f32, n_layers) / 36.0);

const BlockWeights = struct {
    qkv_ln_w: metal.Buffer,
    qkv_ln_b: metal.Buffer,
    qkv_w: gpu.WeightBuf, // [3 * d_model, d_model]
    q_ln_w: metal.Buffer, // [d_model]
    k_ln_w: metal.Buffer, // [d_model]
    out_proj_w: gpu.WeightBuf, // [d_model, d_model]
    ffn_ln_w: metal.Buffer,
    ffn_ln_b: metal.Buffer,
    ffn_fc1_w: gpu.WeightBuf, // [2 * ffn_dim, d_model]
    ffn_fc2_w: gpu.WeightBuf, // [d_model, ffn_dim]

    fn deinit(self: BlockWeights) void {
        self.qkv_ln_w.deinit();
        self.qkv_ln_b.deinit();
        self.qkv_w.deinit();
        self.q_ln_w.deinit();
        self.k_ln_w.deinit();
        self.out_proj_w.deinit();
        self.ffn_ln_w.deinit();
        self.ffn_ln_b.deinit();
        self.ffn_fc1_w.deinit();
        self.ffn_fc2_w.deinit();
    }
};

pub const Model = struct {
    allocator: Allocator,
    embed: []f32, // [64, 2560]
    blocks: [n_layers]BlockWeights,
    final_norm_w: metal.Buffer, // [2560]

    fn findKey(store: *const st.Store, primary: []const u8, fallback: []const u8) ![]const u8 {
        if (store.get(primary) != null) return primary;
        if (store.get(fallback) != null) return fallback;
        std.debug.print("Missing ESMC tensor: {s} (or {s})\n", .{ primary, fallback });
        return error.MissingTensor;
    }

    pub fn load(allocator: Allocator, eng: *gpu.Engine, path: []const u8, bf16_weights: bool) !Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();
        eng.beginWeightCacheStore(&store, bf16_weights);
        errdefer eng.abortWeightCache();

        const embed_k = try findKey(&store, "esmc.embed.weight", "embed.weight");
        const embed_info = store.get(embed_k).?;
        const embed = try allocator.alloc(f32, embed_info.numel());
        errdefer allocator.free(embed);
        try store.copyAsF32(embed_k, embed);

        const norm_k = try findKey(&store, "esmc.transformer.norm.weight", "transformer.norm.weight");
        const final_norm_w = try eng.loadF32(&store, norm_k);
        errdefer final_norm_w.deinit();

        var blocks: [n_layers]BlockWeights = undefined;
        var loaded: usize = 0;
        errdefer for (blocks[0..loaded]) |b| b.deinit();

        var b1: [192]u8 = undefined;
        var b2: [192]u8 = undefined;
        for (0..n_layers) |i| {
            const qkv_ln_w = try eng.loadF32(&store, try findKey(
                &store,
                try std.fmt.bufPrint(&b1, "esmc.transformer.blocks.{d}.attn.layernorm_qkv.layer_norm_weight", .{i}),
                try std.fmt.bufPrint(&b2, "transformer.blocks.{d}.attn.layernorm_qkv.0.weight", .{i}),
            ));
            errdefer qkv_ln_w.deinit();

            const qkv_ln_b = try eng.loadF32(&store, try findKey(
                &store,
                try std.fmt.bufPrint(&b1, "esmc.transformer.blocks.{d}.attn.layernorm_qkv.layer_norm_bias", .{i}),
                try std.fmt.bufPrint(&b2, "transformer.blocks.{d}.attn.layernorm_qkv.0.bias", .{i}),
            ));
            errdefer qkv_ln_b.deinit();

            const qkv_w = try eng.loadWeight(&store, try findKey(
                &store,
                try std.fmt.bufPrint(&b1, "esmc.transformer.blocks.{d}.attn.layernorm_qkv.weight", .{i}),
                try std.fmt.bufPrint(&b2, "transformer.blocks.{d}.attn.layernorm_qkv.1.weight", .{i}),
            ), bf16_weights);
            errdefer qkv_w.deinit();

            const q_ln_w = try eng.loadF32(&store, try findKey(
                &store,
                try std.fmt.bufPrint(&b1, "esmc.transformer.blocks.{d}.attn.q_ln.weight", .{i}),
                try std.fmt.bufPrint(&b2, "transformer.blocks.{d}.attn.q_ln.weight", .{i}),
            ));
            errdefer q_ln_w.deinit();

            const k_ln_w = try eng.loadF32(&store, try findKey(
                &store,
                try std.fmt.bufPrint(&b1, "esmc.transformer.blocks.{d}.attn.k_ln.weight", .{i}),
                try std.fmt.bufPrint(&b2, "transformer.blocks.{d}.attn.k_ln.weight", .{i}),
            ));
            errdefer k_ln_w.deinit();

            const out_proj_w = try eng.loadWeight(&store, try findKey(
                &store,
                try std.fmt.bufPrint(&b1, "esmc.transformer.blocks.{d}.attn.out_proj.weight", .{i}),
                try std.fmt.bufPrint(&b2, "transformer.blocks.{d}.attn.out_proj.weight", .{i}),
            ), bf16_weights);
            errdefer out_proj_w.deinit();

            const ffn_ln_w = try eng.loadF32(&store, try findKey(
                &store,
                try std.fmt.bufPrint(&b1, "esmc.transformer.blocks.{d}.ffn.layer_norm_weight", .{i}),
                try std.fmt.bufPrint(&b2, "transformer.blocks.{d}.ffn.0.weight", .{i}),
            ));
            errdefer ffn_ln_w.deinit();

            const ffn_ln_b = try eng.loadF32(&store, try findKey(
                &store,
                try std.fmt.bufPrint(&b1, "esmc.transformer.blocks.{d}.ffn.layer_norm_bias", .{i}),
                try std.fmt.bufPrint(&b2, "transformer.blocks.{d}.ffn.0.bias", .{i}),
            ));
            errdefer ffn_ln_b.deinit();

            const ffn_fc1_w = try eng.loadWeight(&store, try findKey(
                &store,
                try std.fmt.bufPrint(&b1, "esmc.transformer.blocks.{d}.ffn.fc1_weight", .{i}),
                try std.fmt.bufPrint(&b2, "transformer.blocks.{d}.ffn.1.weight", .{i}),
            ), bf16_weights);
            errdefer ffn_fc1_w.deinit();

            const ffn_fc2_w = try eng.loadWeight(&store, try findKey(
                &store,
                try std.fmt.bufPrint(&b1, "esmc.transformer.blocks.{d}.ffn.fc2_weight", .{i}),
                try std.fmt.bufPrint(&b2, "transformer.blocks.{d}.ffn.3.weight", .{i}),
            ), bf16_weights);
            errdefer ffn_fc2_w.deinit();

            blocks[i] = .{
                .qkv_ln_w = qkv_ln_w,
                .qkv_ln_b = qkv_ln_b,
                .qkv_w = qkv_w,
                .q_ln_w = q_ln_w,
                .k_ln_w = k_ln_w,
                .out_proj_w = out_proj_w,
                .ffn_ln_w = ffn_ln_w,
                .ffn_ln_b = ffn_ln_b,
                .ffn_fc1_w = ffn_fc1_w,
                .ffn_fc2_w = ffn_fc2_w,
            };
            loaded += 1;
        }

        eng.endWeightCache();
        return .{
            .allocator = allocator,
            .embed = embed,
            .blocks = blocks,
            .final_norm_w = final_norm_w,
        };
    }

    pub fn deinit(self: *Model) void {
        self.allocator.free(self.embed);
        for (self.blocks) |b| b.deinit();
        self.final_norm_w.deinit();
        self.* = undefined;
    }

    fn buildRotary(eng: *gpu.Engine, L: u32) !struct { cos: metal.Buffer, sin: metal.Buffer } {
        const cos_b = try eng.allocF32(@as(usize, L) * head_dim);
        errdefer cos_b.deinit();
        const sin_b = try eng.allocF32(@as(usize, L) * head_dim);
        errdefer sin_b.deinit();
        const cs = cos_b.slice(f32);
        const ss = sin_b.slice(f32);
        const half: usize = head_dim / 2;
        var inv_freq: [half]f32 = undefined;
        for (0..half) |j| {
            const exp_v: f32 = @as(f32, @floatFromInt(2 * j)) / @as(f32, @floatFromInt(head_dim));
            inv_freq[j] = 1.0 / std.math.pow(f32, rope_base, exp_v);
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

    /// Run ESMC-6B on a single protein sequence (`[cls=0, aa_ids..., eos=2]`).
    /// Returns owned float32 slice of shape `[seq.len, 81, 2560]` (matching SimpleFold2's ESMC raw states:
    /// slots `0..79` = post-block outputs, slot `80` = post-final-norm output).
    pub fn embedSequence(self: *const Model, allocator: Allocator, eng: *gpu.Engine, sequence: []const u8) ![]f32 {
        return self.embedSequenceEx(allocator, eng, sequence, false);
    }

    /// Run ESMC-6B returning official HuggingFace / Biohub ESMFold2 `hidden_states` layout `[seq.len, 81, 2560]`:
    /// slot `0` = raw token embedding before block 0, slots `1..79` = outputs after blocks `0..78`,
    /// slot `80` = `final_norm(output after block 79)`.
    pub fn embedSequenceWithEmbed(self: *const Model, allocator: Allocator, eng: *gpu.Engine, sequence: []const u8) ![]f32 {
        return self.embedSequenceEx(allocator, eng, sequence, true);
    }

    fn embedSequenceEx(self: *const Model, allocator: Allocator, eng: *gpu.Engine, sequence: []const u8, include_embed_slot0: bool) ![]f32 {
        const pool = metal.AutoreleasePool.push();
        defer pool.pop();

        const seq_len: usize = sequence.len;
        const L: u32 = @intCast(seq_len + 2);
        const x_buf = try eng.allocF32(@as(usize, L) * d_model);
        defer x_buf.deinit();

        const xs = x_buf.slice(f32);
        // Position 0: <cls> (0), last position: <eos> (2)
        @memcpy(xs[0..d_model], self.embed[0..d_model]);
        for (sequence, 0..) |c, i| {
            const esmc_id: u32 = if (feat.aa.lookup(c)) |tpl| tpl.esmc_id else blk: {
                const up = std.ascii.toUpper(c);
                // ESMC <unk> token ID is 24 for unknown/ambiguous amino acids ('X', 'B', 'Z', 'U', 'O', 'J')
                if (up == 'X' or up == 'B' or up == 'Z' or up == 'U' or up == 'O' or up == 'J') break :blk 24;
                return error.UnsupportedAminoAcid;
            };
            @memcpy(xs[(1 + i) * d_model ..][0..d_model], self.embed[@as(usize, esmc_id) * d_model ..][0..d_model]);
        }
        @memcpy(xs[(1 + seq_len) * d_model ..][0..d_model], self.embed[2 * d_model ..][0..d_model]);

        const rot = try buildRotary(eng, L);
        defer rot.cos.deinit();
        defer rot.sin.deinit();

        // Scratch buffers on GPU
        const h_buf = try eng.allocF32(@as(usize, L) * d_model);
        defer h_buf.deinit();
        const qkv_buf = try eng.allocF32(@as(usize, L) * 3 * d_model);
        defer qkv_buf.deinit();
        const q_buf = try eng.allocF32(@as(usize, L) * d_model);
        defer q_buf.deinit();
        const k_buf = try eng.allocF32(@as(usize, L) * d_model);
        defer k_buf.deinit();
        const v_buf = try eng.allocF32(@as(usize, L) * d_model);
        defer v_buf.deinit();
        const attn_out = try eng.allocF32(@as(usize, L) * d_model);
        defer attn_out.deinit();
        const ffn_up = try eng.allocF32(@as(usize, L) * 2 * ffn_dim);
        defer ffn_up.deinit();
        const ffn_mid = try eng.allocF32(@as(usize, L) * ffn_dim);
        defer ffn_mid.deinit();

        const out = try allocator.alloc(f32, seq_len * out_layers * d_model);
        errdefer allocator.free(out);

        const copyQuerySlice = struct {
            fn store(dst: []f32, src_x: []const f32, layer_idx: usize, slen: usize) void {
                for (0..slen) |pos| {
                    const s_row = src_x[(1 + pos) * d_model ..][0..d_model];
                    const d_row = dst[(pos * out_layers + layer_idx) * d_model ..][0..d_model];
                    @memcpy(d_row, s_row);
                }
            }
        }.store;

        for (self.blocks, 0..) |blk, bi| {
            if (include_embed_slot0) {
                // Save input to block `bi` at slot `bi` (bi = 0 -> raw embed, bi = 1..79 -> after block bi-1)
                // Call `x_buf.slice(f32)` fresh each iteration so discrete-VRAM backends (CUDA) sync after cb.wait().
                copyQuerySlice(out, x_buf.slice(f32), bi, seq_len);
            }
            const cb = try eng.dev.commandBuffer(&eng.diag);
            const enc = try cb.encoder(&eng.diag);

            // 1. Attention: LN -> QKV -> split -> q_ln / k_ln (over full d_model!) -> RoPE -> SDPA -> out_proj -> x += out / scaling
            eng.layerNorm(&enc, x_buf, blk.qkv_ln_w, blk.qkv_ln_b, h_buf, L, d_model, ln_eps);
            eng.gemmNT(&enc, h_buf, blk.qkv_w, null, qkv_buf, L, 3 * d_model, d_model, false);
            eng.splitQkv(&enc, qkv_buf, q_buf, k_buf, v_buf, L, d_model);
            eng.layerNorm(&enc, q_buf, blk.q_ln_w, null, q_buf, L, d_model, ln_eps);
            eng.layerNorm(&enc, k_buf, blk.k_ln_w, null, k_buf, L, d_model, ln_eps);
            eng.rope1D(&enc, q_buf, rot.cos, rot.sin, L, n_heads, head_dim);
            eng.rope1D(&enc, k_buf, rot.cos, rot.sin, L, n_heads, head_dim);
            eng.sdpa(&enc, q_buf, k_buf, v_buf, null, attn_out, L, n_heads, n_heads, head_dim, 0, 0);
            eng.gemmNT(&enc, attn_out, blk.out_proj_w, null, h_buf, L, d_model, d_model, false);
            eng.addScaled(&enc, x_buf, h_buf, L * d_model, inv_res_scale);

            // 2. FFN: LN -> fc1 -> SwiGLU split -> fc2 -> x += h / scaling
            eng.layerNorm(&enc, x_buf, blk.ffn_ln_w, blk.ffn_ln_b, h_buf, L, d_model, ln_eps);
            eng.gemmNT(&enc, h_buf, blk.ffn_fc1_w, null, ffn_up, L, 2 * ffn_dim, d_model, false);
            eng.swigluSplit(&enc, ffn_up, ffn_mid, L, ffn_dim);
            eng.gemmNT(&enc, ffn_mid, blk.ffn_fc2_w, null, h_buf, L, d_model, ffn_dim, false);
            eng.addScaled(&enc, x_buf, h_buf, L * d_model, inv_res_scale);

            // On the final block, also compute post-final-norm output into h_buf!
            if (bi + 1 == n_layers) {
                eng.layerNorm(&enc, x_buf, self.final_norm_w, null, h_buf, L, d_model, ln_eps);
            }

            enc.end();
            cb.commit();
            try cb.wait(&eng.diag);

            if (!include_embed_slot0) {
                // Store block output `bi` (0..79)
                copyQuerySlice(out, x_buf.slice(f32), bi, seq_len);
            }
            if (bi + 1 == n_layers) {
                // Store final normalized state at slot 80
                copyQuerySlice(out, h_buf.slice(f32), n_layers, seq_len);
            }
        }

        return out;
    }

    /// Embed every chain in `pf` (deduplicating identical sequences like SimpleFold2)
    /// and return `[pf.n_tokens, 81, 2560]`.
    pub fn embedProtein(self: *const Model, allocator: Allocator, eng: *gpu.Engine, pf: *const feat.ProteinFeatures) ![]f32 {
        const out = try allocator.alloc(f32, @as(usize, pf.n_tokens) * out_layers * d_model);
        errdefer allocator.free(out);
        var tok_off: usize = 0;
        for (pf.chains, 0..) |ch, ci| {
            // Reuse earlier identical chain embedding if present (homomers).
            var reused = false;
            var prev_off: usize = 0;
            for (pf.chains[0..ci]) |prev| {
                if (std.mem.eql(u8, prev.sequence, ch.sequence)) {
                    const count = ch.sequence.len * out_layers * d_model;
                    @memcpy(
                        out[tok_off * out_layers * d_model ..][0..count],
                        out[prev_off * out_layers * d_model ..][0..count],
                    );
                    reused = true;
                    break;
                }
                prev_off += prev.sequence.len;
            }
            if (!reused) {
                const c_emb = try self.embedSequence(allocator, eng, ch.sequence);
                defer allocator.free(c_emb);
                const count = ch.sequence.len * out_layers * d_model;
                @memcpy(out[tok_off * out_layers * d_model ..][0..count], c_emb);
            }
            tok_off += ch.sequence.len;
        }
        return out;
    }
};
