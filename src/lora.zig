//! Pure-Zig LoRA (Low-Rank Adaptation) adapter representation, initialization,
//! weight merging, and `.safetensors` serialization/deserialization.
//!
//! Computes `W' = W + (alpha / rank) * (B @ A)` where:
//!   - `W`: `[out_dim, in_dim]` row-major frozen base weight
//!   - `A`: `[rank, in_dim]` row-major (Kaiming uniform init matching PyTorch)
//!   - `B`: `[out_dim, rank]` row-major (exact zero init -> bit-identical step-0)
//!
//! SafeTensors keys follow the standard `<module_prefix>.lora_A` and
//! `<module_prefix>.lora_B` naming convention with `__metadata__` recording
//! `format = "zfold_lora_v1"`, `rank`, `alpha`, and `model`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const st = @import("safetensors.zig");

pub const format_tag = "zfold_lora_v1";

pub const LayerAdapter = struct {
    name: []u8,
    in_dim: u32,
    out_dim: u32,
    rank: u32,
    alpha: f32,
    a: []f32, // [rank, in_dim]
    b: []f32, // [out_dim, rank]

    pub fn initKaimingZero(
        allocator: Allocator,
        name: []const u8,
        in_dim: u32,
        out_dim: u32,
        rank: u32,
        alpha: f32,
        rng: std.Random,
    ) !LayerAdapter {
        if (rank == 0 or in_dim == 0 or out_dim == 0) return error.InvalidShape;
        const name_dup = try allocator.dupe(u8, name);
        errdefer allocator.free(name_dup);

        const a_len = @as(usize, rank) * @as(usize, in_dim);
        const b_len = @as(usize, out_dim) * @as(usize, rank);
        const a = try allocator.alloc(f32, a_len);
        errdefer allocator.free(a);
        const b = try allocator.alloc(f32, b_len);
        errdefer allocator.free(b);

        // PyTorch nn.init.kaiming_uniform_(A, a=sqrt(5)):
        // bound = 1 / sqrt(fan_in)
        const bound: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(in_dim)));
        for (a) |*v| {
            v.* = (rng.float(f32) * 2.0 - 1.0) * bound;
        }
        // Exact zero init on B so step-0 W' is bit-identical to W.
        @memset(b, 0.0);

        return .{
            .name = name_dup,
            .in_dim = in_dim,
            .out_dim = out_dim,
            .rank = rank,
            .alpha = alpha,
            .a = a,
            .b = b,
        };
    }

    pub fn deinit(self: *LayerAdapter, allocator: Allocator) void {
        allocator.free(self.name);
        allocator.free(self.a);
        allocator.free(self.b);
        self.* = undefined;
    }

    pub fn scale(self: *const LayerAdapter) f32 {
        return self.alpha / @as(f32, @floatFromInt(self.rank));
    }

    pub fn numParams(self: *const LayerAdapter) usize {
        return self.a.len + self.b.len;
    }

    /// Returns true iff every element of `B` is bit-exact zero (`0.0`).
    pub fn isZeroB(self: *const LayerAdapter) bool {
        for (self.b) |v| {
            if (@as(u32, @bitCast(v)) != 0) return false;
        }
        return true;
    }

    /// Compute `w_out = w_base + (alpha / rank) * (B @ A)` in FP32.
    /// Guarantees bit-exact copy of `w_base` when `B == 0` (including preserving `-0.0`).
    pub fn mergeIntoF32(self: *const LayerAdapter, w_base: []const f32, w_out: []f32) void {
        const out_d: usize = self.out_dim;
        const in_d: usize = self.in_dim;
        const r: usize = self.rank;
        std.debug.assert(w_base.len == out_d * in_d);
        std.debug.assert(w_out.len == out_d * in_d);

        if (w_out.ptr != w_base.ptr) {
            @memcpy(w_out, w_base);
        }
        if (self.isZeroB()) return;

        const sc = self.scale();
        for (0..out_d) |o| {
            const b_row = self.b[o * r ..][0..r];
            const dst = w_out[o * in_d ..][0..in_d];
            for (0..r) |k| {
                const sb = sc * b_row[k];
                if (sb == 0.0) continue;
                const a_row = self.a[k * in_d ..][0..in_d];
                var i: usize = 0;
                const v_sb: @Vector(8, f32) = @splat(sb);
                while (i + 8 <= in_d) : (i += 8) {
                    const vd: @Vector(8, f32) = dst[i..][0..8].*;
                    const va: @Vector(8, f32) = a_row[i..][0..8].*;
                    dst[i..][0..8].* = @mulAdd(@Vector(8, f32), v_sb, va, vd);
                }
                while (i < in_d) : (i += 1) {
                    dst[i] += sb * a_row[i];
                }
            }
        }
    }

    /// Accumulate LoRA delta directly into `y`: `y += scale * ((x @ A^T) @ B^T)`.
    /// `x`: `[rows, in_dim]`, `y`: `[rows, out_dim]`, `tmp`: scratch `[rows * rank]`.
    pub fn forwardAdd(
        self: *const LayerAdapter,
        x: []const f32,
        y: []f32,
        rows: usize,
        tmp: []f32,
    ) void {
        const in_d: usize = self.in_dim;
        const out_d: usize = self.out_dim;
        const r: usize = self.rank;
        std.debug.assert(x.len == rows * in_d);
        std.debug.assert(y.len == rows * out_d);
        std.debug.assert(tmp.len >= rows * r);
        if (self.isZeroB()) return;

        const sc = self.scale();
        for (0..rows) |m| {
            const x_row = x[m * in_d ..][0..in_d];
            const h_row = tmp[m * r ..][0..r];
            for (0..r) |k| {
                const a_row = self.a[k * in_d ..][0..in_d];
                var sum: f32 = 0.0;
                for (x_row, a_row) |xv, av| sum += xv * av;
                h_row[k] = sum;
            }
            const y_row = y[m * out_d ..][0..out_d];
            for (0..out_d) |o| {
                const b_row = self.b[o * r ..][0..r];
                var sum: f32 = 0.0;
                for (h_row, b_row) |hv, bv| sum += hv * bv;
                y_row[o] += sc * sum;
            }
        }
    }
};

pub const AdapterSet = struct {
    allocator: Allocator,
    rank: u32,
    alpha: f32,
    model_name: []u8,
    layers: std.ArrayList(LayerAdapter) = .empty,
    index: std.StringHashMapUnmanaged(usize) = .empty,

    pub fn init(allocator: Allocator, model_name: []const u8, rank: u32, alpha: f32) !AdapterSet {
        return .{
            .allocator = allocator,
            .rank = rank,
            .alpha = alpha,
            .model_name = try allocator.dupe(u8, model_name),
        };
    }

    pub fn deinit(self: *AdapterSet) void {
        for (self.layers.items) |*l| l.deinit(self.allocator);
        self.layers.deinit(self.allocator);
        self.index.deinit(self.allocator);
        self.allocator.free(self.model_name);
        self.* = undefined;
    }

    pub fn addLayerInit(
        self: *AdapterSet,
        name: []const u8,
        in_dim: u32,
        out_dim: u32,
        rng: std.Random,
    ) !*LayerAdapter {
        const layer = try LayerAdapter.initKaimingZero(
            self.allocator,
            name,
            in_dim,
            out_dim,
            self.rank,
            self.alpha,
            rng,
        );
        return self.appendOwned(layer);
    }

    pub fn appendOwned(self: *AdapterSet, layer: LayerAdapter) !*LayerAdapter {
        var owned = layer;
        errdefer owned.deinit(self.allocator);
        if (self.index.contains(owned.name)) return error.DuplicateLayer;
        const idx = self.layers.items.len;
        try self.layers.append(self.allocator, owned);
        errdefer _ = self.layers.pop();
        try self.index.put(self.allocator, self.layers.items[idx].name, idx);
        return &self.layers.items[idx];
    }

    pub fn get(self: *AdapterSet, name: []const u8) ?*LayerAdapter {
        const idx = self.index.get(name) orelse return null;
        return &self.layers.items[idx];
    }

    pub fn getConst(self: *const AdapterSet, name: []const u8) ?*const LayerAdapter {
        const idx = self.index.get(name) orelse return null;
        return &self.layers.items[idx];
    }

    pub fn totalParams(self: *const AdapterSet) usize {
        var total: usize = 0;
        for (self.layers.items) |*l| total += l.numParams();
        return total;
    }

    pub fn maxAbsB(self: *const AdapterSet) f32 {
        var m: f32 = 0.0;
        for (self.layers.items) |*l| {
            for (l.b) |v| m = @max(m, @abs(v));
        }
        return m;
    }

    pub fn saveSafetensors(
        self: *const AdapterSet,
        io: std.Io,
        path: []const u8,
        extra_meta: []const st.MetaKV,
    ) !void {
        const a = self.allocator;
        const n_entries = self.layers.items.len * 2;
        const entries = try a.alloc(st.WriteEntry, n_entries);
        defer a.free(entries);

        const names = try a.alloc([]u8, n_entries);
        defer {
            for (names) |nm| a.free(nm);
            a.free(names);
        }
        const shapes = try a.alloc([2]usize, n_entries);
        defer a.free(shapes);

        for (self.layers.items, 0..) |*l, i| {
            const idx_a = i * 2;
            const idx_b = i * 2 + 1;
            names[idx_a] = try std.fmt.allocPrint(a, "{s}.lora_A", .{l.name});
            names[idx_b] = try std.fmt.allocPrint(a, "{s}.lora_B", .{l.name});
            shapes[idx_a] = .{ l.rank, l.in_dim };
            shapes[idx_b] = .{ l.out_dim, l.rank };
            entries[idx_a] = .{
                .name = names[idx_a],
                .dtype = .f32,
                .shape = &shapes[idx_a],
                .f32_data = l.a,
            };
            entries[idx_b] = .{
                .name = names[idx_b],
                .dtype = .f32,
                .shape = &shapes[idx_b],
                .f32_data = l.b,
            };
        }

        var rank_buf: [32]u8 = undefined;
        var alpha_buf: [64]u8 = undefined;
        var layers_buf: [32]u8 = undefined;
        const rank_s = try std.fmt.bufPrint(&rank_buf, "{d}", .{self.rank});
        const alpha_s = try std.fmt.bufPrint(&alpha_buf, "{d}", .{self.alpha});
        const layers_s = try std.fmt.bufPrint(&layers_buf, "{d}", .{self.layers.items.len});

        var meta = try a.alloc(st.MetaKV, 5 + extra_meta.len);
        defer a.free(meta);
        meta[0] = .{ .key = "format", .val = format_tag };
        meta[1] = .{ .key = "model", .val = self.model_name };
        meta[2] = .{ .key = "rank", .val = rank_s };
        meta[3] = .{ .key = "alpha", .val = alpha_s };
        meta[4] = .{ .key = "num_layers", .val = layers_s };
        for (extra_meta, 0..) |kv, mi| meta[5 + mi] = kv;

        try st.writeFile(a, io, path, entries, meta);
    }

    /// Load a LoRA adapter saved by `saveSafetensors` (or a compatible Python/PyTorch script
    /// emitting `<prefix>.lora_A` `[r, in_dim]` and `<prefix>.lora_B` `[out_dim, r]` tensors).
    pub fn loadSafetensors(allocator: Allocator, path: []const u8) !AdapterSet {
        var store = try st.Store.open(allocator, path);
        defer store.deinit();

        const meta_alpha = parseMetaFloat(allocator, path, "alpha");
        const meta_model = parseMetaString(allocator, path, "model") catch null;
        defer if (meta_model) |mm| allocator.free(mm);

        // Collect sorted `.lora_A` keys for deterministic layer ordering.
        var a_keys: std.ArrayList([]const u8) = .empty;
        defer a_keys.deinit(allocator);
        var it = store.tensors.keyIterator();
        while (it.next()) |kp| {
            if (std.mem.endsWith(u8, kp.*, ".lora_A")) {
                try a_keys.append(allocator, kp.*);
            }
        }
        if (a_keys.items.len == 0) return error.NoLoraTensors;
        std.mem.sort([]const u8, a_keys.items, {}, struct {
            fn lt(_: void, lhs: []const u8, rhs: []const u8) bool {
                return std.mem.lessThan(u8, lhs, rhs);
            }
        }.lt);

        const first_info = store.get(a_keys.items[0]) orelse return error.MissingTensor;
        if (first_info.ndim != 2) return error.ShapeMismatch;
        const rank: u32 = @intCast(first_info.shape[0]);
        const alpha: f32 = meta_alpha orelse @floatFromInt(rank);

        var set = try AdapterSet.init(allocator, meta_model orelse "simplefold2", rank, alpha);
        errdefer set.deinit();

        var b_name_buf: [512]u8 = undefined;
        for (a_keys.items) |ak| {
            const prefix = ak[0 .. ak.len - ".lora_A".len];
            const bk = try std.fmt.bufPrint(&b_name_buf, "{s}.lora_B", .{prefix});
            const a_info = store.get(ak) orelse return error.MissingTensor;
            const b_info = store.get(bk) orelse return error.MissingTensor;
            if (a_info.ndim != 2 or b_info.ndim != 2) return error.ShapeMismatch;
            if (a_info.shape[0] != b_info.shape[1]) return error.ShapeMismatch;

            const r: u32 = @intCast(a_info.shape[0]);
            const in_d: u32 = @intCast(a_info.shape[1]);
            const out_d: u32 = @intCast(b_info.shape[0]);

            const name_dup = try allocator.dupe(u8, prefix);
            errdefer allocator.free(name_dup);
            const a_data = try allocator.alloc(f32, a_info.numel());
            errdefer allocator.free(a_data);
            const b_data = try allocator.alloc(f32, b_info.numel());
            errdefer allocator.free(b_data);

            try store.copyAsF32(ak, a_data);
            try store.copyAsF32(bk, b_data);

            _ = try set.appendOwned(.{
                .name = name_dup,
                .in_dim = in_d,
                .out_dim = out_d,
                .rank = r,
                .alpha = alpha,
                .a = a_data,
                .b = b_data,
            });
        }

        return set;
    }
};

fn readHeaderMetadataJson(allocator: Allocator, path: []const u8) ?[]u8 {
    var threaded: std.Io.Threaded = .init_single_threaded;
    const io = threaded.io();
    const file = std.Io.Dir.cwd().openFile(io, path, .{}) catch return null;
    defer file.close(io);
    var len_bytes: [8]u8 = undefined;
    const n_hdr = file.readPositionalAll(io, &len_bytes, 0) catch return null;
    if (n_hdr != 8) return null;
    const hdr_len = std.mem.readInt(u64, &len_bytes, .little);
    if (hdr_len == 0 or hdr_len > 64 * 1024 * 1024) return null;
    const buf = allocator.alloc(u8, @intCast(hdr_len)) catch return null;
    const n_read = file.readPositionalAll(io, buf, 8) catch {
        allocator.free(buf);
        return null;
    };
    if (n_read != hdr_len) {
        allocator.free(buf);
        return null;
    }
    return buf;
}

fn parseMetaString(allocator: Allocator, path: []const u8, key: []const u8) ![]u8 {
    const hdr = readHeaderMetadataJson(allocator, path) orelse return error.InvalidSafetensors;
    defer allocator.free(hdr);
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, hdr, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.InvalidSafetensors;
    const meta_val = parsed.value.object.get("__metadata__") orelse return error.MissingMetadata;
    if (meta_val != .object) return error.MissingMetadata;
    const v = meta_val.object.get(key) orelse return error.MissingMetadata;
    if (v != .string) return error.InvalidMetadata;
    return allocator.dupe(u8, v.string);
}

fn parseMetaFloat(allocator: Allocator, path: []const u8, key: []const u8) ?f32 {
    const s = parseMetaString(allocator, path, key) catch return null;
    defer allocator.free(s);
    return std.fmt.parseFloat(f32, s) catch null;
}

// ============================================================================
// Unit tests (pure CPU, fast, GPU-independent)
// ============================================================================

test "LoRA zero-init B gives bit-identical merge (including -0.0)" {
    const allocator = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(1234);
    var layer = try LayerAdapter.initKaimingZero(allocator, "flow_trunk.blocks.0.attn.qkv", 6, 4, 2, 4.0, prng.random());
    defer layer.deinit(allocator);

    try std.testing.expect(layer.isZeroB());
    var w_base: [24]f32 = undefined;
    for (&w_base, 0..) |*v, i| {
        v.* = if (i == 3) -0.0 else @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 12)) * 0.125;
    }
    var w_out: [24]f32 = undefined;
    layer.mergeIntoF32(&w_base, &w_out);
    for (w_base, w_out) |a, b| {
        try std.testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
    }
}

test "LoRA merge matches W + (alpha/r) * B @ A and safetensors round-trips" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);
    const out_path = try std.fs.path.join(allocator, &.{ dir_path, "adapter.safetensors" });
    defer allocator.free(out_path);

    var prng = std.Random.DefaultPrng.init(7);
    var set = try AdapterSet.init(allocator, "simplefold2_155m", 3, 6.0);
    defer set.deinit();

    const l0 = try set.addLayerInit("flow_trunk.blocks.0.attn.proj", 5, 4, prng.random());
    for (l0.b, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i)) - 6)) * 0.05;

    var w_base: [20]f32 = undefined;
    for (&w_base, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i)) * 0.1 - 1.0;
    var w_merged: [20]f32 = undefined;
    l0.mergeIntoF32(&w_base, &w_merged);

    // Check against scalar reference
    const sc = l0.alpha / @as(f32, @floatFromInt(l0.rank));
    for (0..4) |o| {
        for (0..5) |i| {
            var ref = w_base[o * 5 + i];
            for (0..3) |k| ref += sc * l0.b[o * 3 + k] * l0.a[k * 5 + i];
            try std.testing.expectApproxEqAbs(ref, w_merged[o * 5 + i], 1e-6);
        }
    }

    // Save & reload
    try set.saveSafetensors(std.testing.io, out_path, &.{.{ .key = "step", .val = "10" }});
    var reloaded = try AdapterSet.loadSafetensors(allocator, out_path);
    defer reloaded.deinit();

    try std.testing.expectEqual(@as(u32, 3), reloaded.rank);
    try std.testing.expectApproxEqAbs(@as(f32, 6.0), reloaded.alpha, 1e-6);
    try std.testing.expectEqual(@as(usize, 1), reloaded.layers.items.len);
    const rl0 = reloaded.getConst("flow_trunk.blocks.0.attn.proj").?;
    for (l0.a, rl0.a) |x, y| try std.testing.expectEqual(x, y);
    for (l0.b, rl0.b) |x, y| try std.testing.expectEqual(x, y);
}
