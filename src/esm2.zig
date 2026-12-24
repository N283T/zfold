//! ESM2-3B (`esm2_t36_3B_UR50D`) Protein Language Model Encoder on Apple Metal.
//!
//! Architecture:
//!   - 36 Transformer layers, hidden dim C = 2560, H = 40 heads, D = 64, FFN = 10240 (exact GELU).
//!   - Pre-LayerNorm (`eps = 1e-5`) with split-half RoPE on Q and K (`inv_freq` from checkpoint).
//!   - Chai-1 inference token dropout scale `1 - 0.15 * 0.8 = 0.88` applied to token embeddings.
//!   - Each protein chain is encoded as `[<cls>, aa_0..aa_{L-1}, <eos>]`, then sliced to `[1..L+1]`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const gpu = @import("gpu.zig");
const metal = @import("metal.zig");
const st = @import("safetensors.zig");

pub const NUM_LAYERS: usize = 36;
pub const HIDDEN_DIM: usize = 2560;
pub const NUM_HEADS: usize = 40;
pub const HEAD_DIM: usize = 64;
pub const FFN_DIM: usize = 10240;
pub const VOCAB_SIZE: usize = 33;

pub const CLS_TOKEN: u8 = 0;
pub const PAD_TOKEN: u8 = 1;
pub const EOS_TOKEN: u8 = 2;
pub const UNK_TOKEN: u8 = 3;

/// Map 1-letter amino acid code to ESM2 token ID.
pub fn aaToTokenId(c: u8) u8 {
    return switch (std.ascii.toUpper(c)) {
        'L' => 4,
        'A' => 5,
        'G' => 6,
        'V' => 7,
        'S' => 8,
        'E' => 9,
        'R' => 10,
        'T' => 11,
        'I' => 12,
        'D' => 13,
        'P' => 14,
        'K' => 15,
        'Q' => 16,
        'N' => 17,
        'F' => 18,
        'Y' => 19,
        'M' => 20,
        'H' => 21,
        'W' => 22,
        'C' => 23,
        'X' => 24,
        'B' => 25,
        'U' => 26,
        'Z' => 27,
        'O' => 28,
        else => 24, // X
    };
}

const Layer = struct {
    attn_ln_w: metal.Buffer,
    attn_ln_b: metal.Buffer,
    q_proj: gpu.Linear,
    k_proj: gpu.Linear,
    v_proj: gpu.Linear,
    out_proj: gpu.Linear,
    ffn_ln_w: metal.Buffer,
    ffn_ln_b: metal.Buffer,
    fc1: gpu.Linear,
    fc2: gpu.Linear,

    fn deinit(self: *Layer) void {
        self.attn_ln_w.deinit();
        self.attn_ln_b.deinit();
        self.q_proj.deinit();
        self.k_proj.deinit();
        self.v_proj.deinit();
        self.out_proj.deinit();
        self.ffn_ln_w.deinit();
        self.ffn_ln_b.deinit();
        self.fc1.deinit();
        self.fc2.deinit();
    }
};

pub const Esm2Model = struct {
    allocator: Allocator,
    embed_tokens: []f32, // [VOCAB_SIZE * HIDDEN_DIM] on CPU for fast gather
    inv_freq: [HEAD_DIM / 2]f32,
    layers: [NUM_LAYERS]Layer,
    final_ln_w: metal.Buffer,
    final_ln_b: metal.Buffer,

    pub fn load(allocator: Allocator, eng: *gpu.Engine, path: []const u8, prefer_bf16: bool) !Esm2Model {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();
        eng.beginWeightCacheStore(&store, prefer_bf16);
        errdefer eng.abortWeightCache();

        const embed_tokens = try allocator.alloc(f32, VOCAB_SIZE * HIDDEN_DIM);
        errdefer allocator.free(embed_tokens);
        try store.copyAsF32("embed_tokens.weight", embed_tokens);

        var inv_freq: [HEAD_DIM / 2]f32 = undefined;
        try store.copyAsF32("layers.0.self_attn.rot_emb.inv_freq", &inv_freq);

        var layers: [NUM_LAYERS]Layer = undefined;
        var loaded: usize = 0;
        errdefer {
            for (0..loaded) |i| layers[i].deinit();
        }
        var buf: [128]u8 = undefined;
        for (0..NUM_LAYERS) |i| {
            layers[i] = .{
                .attn_ln_w = try eng.loadF32(&store, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn_layer_norm.weight", .{i})),
                .attn_ln_b = try eng.loadF32(&store, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn_layer_norm.bias", .{i})),
                .q_proj = try eng.loadLinear(&store, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.q_proj", .{i}), true, prefer_bf16),
                .k_proj = try eng.loadLinear(&store, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.k_proj", .{i}), true, prefer_bf16),
                .v_proj = try eng.loadLinear(&store, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.v_proj", .{i}), true, prefer_bf16),
                .out_proj = try eng.loadLinear(&store, try std.fmt.bufPrint(&buf, "layers.{d}.self_attn.out_proj", .{i}), true, prefer_bf16),
                .ffn_ln_w = try eng.loadF32(&store, try std.fmt.bufPrint(&buf, "layers.{d}.final_layer_norm.weight", .{i})),
                .ffn_ln_b = try eng.loadF32(&store, try std.fmt.bufPrint(&buf, "layers.{d}.final_layer_norm.bias", .{i})),
                .fc1 = try eng.loadLinear(&store, try std.fmt.bufPrint(&buf, "layers.{d}.fc1", .{i}), true, prefer_bf16),
                .fc2 = try eng.loadLinear(&store, try std.fmt.bufPrint(&buf, "layers.{d}.fc2", .{i}), true, prefer_bf16),
            };
            loaded = i + 1;
        }

        const final_ln_w = try eng.loadF32(&store, "emb_layer_norm_after.weight");
        errdefer final_ln_w.deinit();
        const final_ln_b = try eng.loadF32(&store, "emb_layer_norm_after.bias");
        errdefer final_ln_b.deinit();

        eng.endWeightCache();
        return .{
            .allocator = allocator,
            .embed_tokens = embed_tokens,
            .inv_freq = inv_freq,
            .layers = layers,
            .final_ln_w = final_ln_w,
            .final_ln_b = final_ln_b,
        };
    }

    pub fn deinit(self: *Esm2Model) void {
        self.allocator.free(self.embed_tokens);
        for (&self.layers) |*l| l.deinit();
        self.final_ln_w.deinit();
        self.final_ln_b.deinit();
        self.* = undefined;
    }

    /// Encode a single protein sequence `[L]` -> newly allocated F32 slice `[L * 2560]`.
    pub fn encodeSequence(self: *const Esm2Model, eng: *gpu.Engine, seq: []const u8) ![]f32 {
        const L = seq.len;
        const N: usize = L + 2;
        const N_u32: u32 = @intCast(N);
        const C_u32: u32 = HIDDEN_DIM;
        const H_u32: u32 = NUM_HEADS;
        const D_u32: u32 = HEAD_DIM;

        var x = try eng.allocF32(N * HIDDEN_DIM);
        defer x.deinit();
        var h = try eng.allocF32(N * HIDDEN_DIM);
        defer h.deinit();
        var q = try eng.allocF32(N * HIDDEN_DIM);
        defer q.deinit();
        var k = try eng.allocF32(N * HIDDEN_DIM);
        defer k.deinit();
        var v = try eng.allocF32(N * HIDDEN_DIM);
        defer v.deinit();
        var attn_o = try eng.allocF32(N * HIDDEN_DIM);
        defer attn_o.deinit();
        var ffn_h = try eng.allocF32(N * FFN_DIM);
        defer ffn_h.deinit();
        var cos_tab = try eng.allocF32(N * HEAD_DIM);
        defer cos_tab.deinit();
        var sin_tab = try eng.allocF32(N * HEAD_DIM);
        defer sin_tab.deinit();

        // Populate initial token embeddings with Chai-1 inference dropout scale 0.88.
        const x_slice = x.slice(f32);
        const drop_scale: f32 = 0.88;
        for (0..N) |pos| {
            const tid: usize = if (pos == 0) CLS_TOKEN else if (pos == N - 1) EOS_TOKEN else aaToTokenId(seq[pos - 1]);
            const src = self.embed_tokens[tid * HIDDEN_DIM ..][0..HIDDEN_DIM];
            const dst = x_slice[pos * HIDDEN_DIM ..][0..HIDDEN_DIM];
            for (0..HIDDEN_DIM) |c| dst[c] = src[c] * drop_scale;
        }

        // Precompute split-half RoPE tables [N, 64] where [0..32] and [32..64] hold identical cos/sin.
        const cos_s = cos_tab.slice(f32);
        const sin_s = sin_tab.slice(f32);
        const half_d = HEAD_DIM / 2;
        for (0..N) |pos| {
            const p_f: f32 = @floatFromInt(pos);
            for (0..half_d) |d| {
                const ang = p_f * self.inv_freq[d];
                const cv = @cos(ang);
                const sv = @sin(ang);
                cos_s[pos * HEAD_DIM + d] = cv;
                cos_s[pos * HEAD_DIM + half_d + d] = cv;
                sin_s[pos * HEAD_DIM + d] = sv;
                sin_s[pos * HEAD_DIM + half_d + d] = sv;
            }
        }

        // Run 36 Transformer layers (commit every 6 layers to avoid Metal command buffer timeouts on long sequences).
        var layer_idx: usize = 0;
        while (layer_idx < NUM_LAYERS) {
            const batch_end = @min(layer_idx + 6, NUM_LAYERS);
            var cb = try eng.dev.commandBuffer(&eng.diag);
            {
                var enc = try cb.encoder(&eng.diag);
                for (layer_idx..batch_end) |li| {
                    const lay = &self.layers[li];
                    eng.layerNorm(&enc, x, lay.attn_ln_w, lay.attn_ln_b, h, N_u32, C_u32, 1e-5);
                    eng.linear(&enc, h, lay.q_proj, q, N_u32);
                    eng.linear(&enc, h, lay.k_proj, k, N_u32);
                    eng.linear(&enc, h, lay.v_proj, v, N_u32);
                    eng.rope1D(&enc, q, cos_tab, sin_tab, N_u32, H_u32, D_u32);
                    eng.rope1D(&enc, k, cos_tab, sin_tab, N_u32, H_u32, D_u32);
                    eng.sdpa(&enc, q, k, v, null, attn_o, N_u32, H_u32, H_u32, D_u32, N_u32, N_u32);
                    eng.linear(&enc, attn_o, lay.out_proj, h, N_u32);
                    eng.addScaled(&enc, x, h, N_u32 * C_u32, 1.0);

                    eng.layerNorm(&enc, x, lay.ffn_ln_w, lay.ffn_ln_b, h, N_u32, C_u32, 1e-5);
                    eng.linear(&enc, h, lay.fc1, ffn_h, N_u32);
                    eng.geluInplace(&enc, ffn_h, N_u32 * @as(u32, FFN_DIM));
                    eng.linear(&enc, ffn_h, lay.fc2, h, N_u32);
                    eng.addScaled(&enc, x, h, N_u32 * C_u32, 1.0);
                }
                if (batch_end == NUM_LAYERS) {
                    eng.layerNorm(&enc, x, self.final_ln_w, self.final_ln_b, h, N_u32, C_u32, 1e-5);
                }
                enc.end();
            }
            cb.commit();
            try cb.wait(&eng.diag);
            layer_idx = batch_end;
        }

        // Slice [1..L+1] into host output buffer [L * 2560].
        const out = try self.allocator.alloc(f32, L * HIDDEN_DIM);
        @memcpy(out, h.slice(f32)[HIDDEN_DIM .. (L + 1) * HIDDEN_DIM]);
        return out;
    }
};

test "esm2 vocabulary mapping" {
    try std.testing.expectEqual(@as(u8, 4), aaToTokenId('L'));
    try std.testing.expectEqual(@as(u8, 5), aaToTokenId('A'));
    try std.testing.expectEqual(@as(u8, 17), aaToTokenId('n'));
    try std.testing.expectEqual(@as(u8, 22), aaToTokenId('W'));
    try std.testing.expectEqual(@as(u8, 24), aaToTokenId('?'));
}
