//! Embedding Extraction, Serialization (`.safetensors`), and Trunk Cache Reuse for `zfold`.
//!
//! Powers:
//!   - `--save-emb <path.safetensors>` & `--embed-only` across all 9 folding models + 3 standalone PLMs
//!     (`esmc`, `esm2`, `e1`).
//!   - `--emb-dtype f32|bf16|f16` & `--no-pair-emb` for compact ML-ready feature files.
//!   - `--load-emb <path.safetensors>` to skip Pairformer trunks and re-run Diffusion with new seeds,
//!     restraints, or inpainting in < 1 second.
//!   - `--embed-batch <seqs.fasta>` for 1x-weight-load high-throughput sequence embedding extraction.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");
const gpu = @import("gpu.zig");
const metal = gpu.metal;

pub const EmbDType = enum {
    f32,
    bf16,
    f16,

    pub fn parse(s: []const u8) ?EmbDType {
        if (std.ascii.eqlIgnoreCase(s, "f32") or std.ascii.eqlIgnoreCase(s, "fp32") or std.ascii.eqlIgnoreCase(s, "float32")) return .f32;
        if (std.ascii.eqlIgnoreCase(s, "bf16") or std.ascii.eqlIgnoreCase(s, "bfloat16")) return .bf16;
        if (std.ascii.eqlIgnoreCase(s, "f16") or std.ascii.eqlIgnoreCase(s, "fp16") or std.ascii.eqlIgnoreCase(s, "float16")) return .f16;
        return null;
    }

    pub fn toStDType(self: EmbDType) st.DType {
        return switch (self) {
            .f32 => .f32,
            .bf16 => .bf16,
            .f16 => .f16,
        };
    }
};

/// Compute mean-pooled `[dim]` vector across `n_rows` token embeddings `[n_rows, dim]`.
pub fn meanPool(allocator: Allocator, data: []const f32, n_rows: usize, dim: usize) ![]f32 {
    const out = try allocator.alloc(f32, dim);
    @memset(out, 0.0);
    if (n_rows == 0 or dim == 0) return out;
    const inv: f64 = 1.0 / @as(f64, @floatFromInt(n_rows));
    const acc = try allocator.alloc(f64, dim);
    defer allocator.free(acc);
    @memset(acc, 0.0);
    for (0..n_rows) |r| {
        const row = data[r * dim ..][0..dim];
        for (0..dim) |c| acc[c] += @as(f64, row[c]);
    }
    for (0..dim) |c| out[c] = @floatCast(acc[c] * inv);
    return out;
}

/// Save folding trunk embeddings (`s_inputs`, `s_trunk`, `s_pooled`, optional `z_trunk`, optional `msa_first_row`)
/// to a single `.safetensors` file readable by PyTorch/NumPy/HuggingFace `safetensors` and `--load-emb`.
pub fn saveTrunkFile(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    model_name: []const u8,
    n_tokens: u32,
    n_chains: usize,
    dtype: EmbDType,
    include_pair: bool,
    s_inputs: ?struct { data: []const f32, dim: u32 },
    s_trunk: ?struct { data: []const f32, dim: u32 },
    z_trunk: ?struct { data: []const f32, dim: u32 },
    extra_1d: ?struct { name: []const u8, data: []const f32, dim: u32 },
) !void {
    const st_dt = dtype.toStDType();
    const T: usize = n_tokens;

    var entries: std.ArrayList(st.WriteEntry) = .empty;
    defer entries.deinit(allocator);

    var s_in_shape: [2]usize = undefined;
    var s_tr_shape: [2]usize = undefined;
    var s_pool_shape: [1]usize = undefined;
    var z_tr_shape: [3]usize = undefined;
    var ex_shape: [2]usize = undefined;

    var pooled_buf: ?[]f32 = null;
    defer if (pooled_buf) |p| allocator.free(p);

    if (s_inputs) |si| {
        s_in_shape = .{ T, si.dim };
        try entries.append(allocator, .{
            .name = "s_inputs",
            .dtype = st_dt,
            .shape = &s_in_shape,
            .f32_data = si.data[0 .. T * si.dim],
        });
    }
    if (s_trunk) |str| {
        s_tr_shape = .{ T, str.dim };
        try entries.append(allocator, .{
            .name = "s_trunk",
            .dtype = st_dt,
            .shape = &s_tr_shape,
            .f32_data = str.data[0 .. T * str.dim],
        });
        pooled_buf = try meanPool(allocator, str.data[0 .. T * str.dim], T, str.dim);
        s_pool_shape = .{str.dim};
        try entries.append(allocator, .{
            .name = "s_pooled",
            .dtype = .f32, // always keep pooled vector in full FP32 (tiny!)
            .shape = &s_pool_shape,
            .f32_data = pooled_buf.?,
        });
    }
    if (include_pair) {
        if (z_trunk) |zt| {
            z_tr_shape = .{ T, T, zt.dim };
            try entries.append(allocator, .{
                .name = "z_trunk",
                .dtype = st_dt,
                .shape = &z_tr_shape,
                .f32_data = zt.data[0 .. T * T * zt.dim],
            });
        }
    }
    if (extra_1d) |ex| {
        ex_shape = .{ T, ex.dim };
        try entries.append(allocator, .{
            .name = ex.name,
            .dtype = st_dt,
            .shape = &ex_shape,
            .f32_data = ex.data[0 .. T * ex.dim],
        });
    }

    var t_buf: [32]u8 = undefined;
    var c_buf: [32]u8 = undefined;
    const t_str = try std.fmt.bufPrint(&t_buf, "{d}", .{n_tokens});
    const c_str = try std.fmt.bufPrint(&c_buf, "{d}", .{n_chains});
    const meta = [_]st.MetaKV{
        .{ .key = "format", .val = "zfold_embeddings_v1" },
        .{ .key = "model", .val = model_name },
        .{ .key = "n_tokens", .val = t_str },
        .{ .key = "n_chains", .val = c_str },
    };
    try st.writeFile(allocator, io, path, entries.items, &meta);
}

/// Load a tensor from a `.safetensors` file directly into a freshly allocated Metal `f32` buffer,
/// verifying exact element count.
pub fn loadTensorToGpu(
    store: *const st.Store,
    eng: *gpu.Engine,
    name: []const u8,
    expected_numel: usize,
) !metal.Buffer {
    const info = store.get(name) orelse return error.MissingEmbeddingTensor;
    if (info.numel() != expected_numel) return error.EmbeddingShapeMismatch;
    const buf = try eng.allocF32(expected_numel);
    errdefer buf.deinit();
    try store.copyAsF32(name, buf.slice(f32)[0..expected_numel]);
    return buf;
}

pub const FastaRecord = struct {
    id: []u8,
    seq: []u8,
};

/// Parse a multi-record FASTA file into `(id, clean_sequence)` records for `--embed-batch`.
pub fn readFastaRecords(allocator: Allocator, io: std.Io, path: []const u8) ![]FastaRecord {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, path, allocator, .unlimited);
    defer allocator.free(raw);

    var recs: std.ArrayList(FastaRecord) = .empty;
    errdefer {
        for (recs.items) |r| {
            allocator.free(r.id);
            allocator.free(r.seq);
        }
        recs.deinit(allocator);
    }

    var cur_id: ?[]u8 = null;
    errdefer if (cur_id) |ci| allocator.free(ci);
    var cur_seq: std.ArrayList(u8) = .empty;
    defer cur_seq.deinit(allocator);

    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0) continue;
        if (line[0] == '>') {
            if (cur_id) |id| {
                if (cur_seq.items.len > 0) {
                    try recs.append(allocator, .{ .id = id, .seq = try cur_seq.toOwnedSlice(allocator) });
                } else {
                    allocator.free(id);
                }
                cur_id = null;
            }
            const hdr = std.mem.trim(u8, line[1..], " \t");
            // Take first whitespace-separated token as record ID
            var end: usize = 0;
            while (end < hdr.len and !std.ascii.isWhitespace(hdr[end])) : (end += 1) {}
            const id_slice = if (end > 0) hdr[0..end] else "seq";
            cur_id = try allocator.dupe(u8, id_slice);
        } else {
            if (cur_id == null) {
                cur_id = try std.fmt.allocPrint(allocator, "seq_{d}", .{recs.items.len + 1});
            }
            for (line) |ch| {
                if (!std.ascii.isWhitespace(ch)) try cur_seq.append(allocator, std.ascii.toUpper(ch));
            }
        }
    }
    if (cur_id) |id| {
        if (cur_seq.items.len > 0) {
            try recs.append(allocator, .{ .id = id, .seq = try cur_seq.toOwnedSlice(allocator) });
        } else {
            allocator.free(id);
        }
    }
    return recs.toOwnedSlice(allocator);
}

test "meanPool computes exact average" {
    const data = [_]f32{ 1.0, 2.0, 3.0, 5.0, 6.0, 7.0 };
    const p = try meanPool(std.testing.allocator, &data, 2, 3);
    defer std.testing.allocator.free(p);
    try std.testing.expectApproxEqAbs(@as(f32, 3.0), p[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), p[1], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), p[2], 1e-6);
}
