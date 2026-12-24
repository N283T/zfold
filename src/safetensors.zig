//! Zero-copy mmap safetensors loader (single-file and multi-shard directories).
//!
//! Format specification:
//!   - bytes [0..8]: u64 little-endian header length `N`
//!   - bytes [8..8+N]: UTF-8 JSON mapping tensor names to `{dtype, shape, data_offsets: [start, end]}`
//!   - bytes [8+N..]: raw little-endian tensor data; `data_offsets` are relative to `8 + N`.

const std = @import("std");
const posix = std.posix;
const Allocator = std.mem.Allocator;

pub const DType = enum {
    f32,
    bf16,
    f16,
    i32,
    i64,
    i8,
    u8,
    bool_,

    pub fn parse(s: []const u8) ?DType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "I8")) return .i8;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_;
        return null;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f32, .i32 => 4,
            .bf16, .f16 => 2,
            .i64 => 8,
            .i8, .u8, .bool_ => 1,
        };
    }
};

pub const TensorInfo = struct {
    dtype: DType,
    ndim: u8,
    shape: [6]usize,
    shard_idx: u16,
    offset: usize, // absolute byte offset within the shard mapping
    len: usize,

    pub fn numel(self: TensorInfo) usize {
        var n: usize = 1;
        for (self.shape[0..self.ndim]) |d| n *= d;
        return n;
    }
};

const MappedShard = struct {
    data: []align(std.heap.page_size_min) const u8,
    file_size: u64,
    mtime_lo: u64,
    mtime_hi: u64,

    fn open(path: []const u8) !MappedShard {
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size < 8) return error.InvalidSafetensors;
        const size: usize = @intCast(stat.size);
        const mt_u128: u128 = @bitCast(@as(i128, stat.mtime.nanoseconds));
        const mapped = try posix.mmap(
            null,
            size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        return .{
            .data = mapped,
            .file_size = @intCast(stat.size),
            .mtime_lo = @truncate(mt_u128),
            .mtime_hi = @truncate(mt_u128 >> 64),
        };
    }

    fn deinit(self: MappedShard) void {
        posix.munmap(self.data);
    }
};

fn hashMixU64(h: *u64, v: u64) void {
    for (std.mem.asBytes(&v)) |c| {
        h.* ^= c;
        h.* *%= 1099511628211;
    }
}

pub const Fingerprint = struct {
    size: u64,
    lo: u64,
    hi: u64,
};

const ShardStat = struct {
    file_size: u64,
    mtime_lo: u64,
    mtime_hi: u64,
};

fn computeFingerprint(shards: []const ShardStat) Fingerprint {
    if (shards.len == 1) {
        return .{ .size = shards[0].file_size, .lo = shards[0].mtime_lo, .hi = shards[0].mtime_hi };
    }
    var total_size: u64 = 0;
    var h_lo: u64 = 14695981039346656037;
    var h_hi: u64 = 0x9e3779b97f4a7c15;
    for (shards, 0..) |s, idx| {
        total_size +%= s.file_size;
        const i64_idx: u64 = @intCast(idx);
        hashMixU64(&h_lo, i64_idx);
        hashMixU64(&h_lo, s.file_size);
        hashMixU64(&h_lo, s.mtime_lo);
        hashMixU64(&h_lo, s.mtime_hi);
        hashMixU64(&h_hi, s.mtime_hi);
        hashMixU64(&h_hi, s.file_size);
        hashMixU64(&h_hi, i64_idx);
        hashMixU64(&h_hi, s.mtime_lo);
    }
    return .{ .size = total_size, .lo = h_lo, .hi = h_hi };
}

/// Lightweight stat-only fingerprint matching `Store.open` (zero mmap, zero JSON parse).
/// Handles both single `.safetensors` files and sharded directories referenced via `<dir>/model.safetensors`.
pub fn statFingerprint(allocator: Allocator, io: std.Io, path: []const u8) ?Fingerprint {
    const StatRec = ShardStat;
    if (std.Io.Dir.cwd().openFile(io, path, .{})) |f| {
        defer f.close(io);
        const stat = f.stat(io) catch return null;
        if (stat.kind != .file) return null;
        const mt_u128: u128 = @bitCast(@as(i128, stat.mtime.nanoseconds));
        return .{
            .size = @intCast(stat.size),
            .lo = @truncate(mt_u128),
            .hi = @truncate(mt_u128 >> 64),
        };
    } else |_| {}

    if (!std.mem.eql(u8, std.fs.path.basename(path), "model.safetensors")) return null;
    const dir_path = std.fs.path.dirname(path) orelse return null;
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch return null;
    defer dir.close(io);

    var shard_names: std.ArrayList([]u8) = .empty;
    defer {
        for (shard_names.items) |n| allocator.free(n);
        shard_names.deinit(allocator);
    }
    var it = dir.iterate();
    while (it.next(io) catch return null) |entry| {
        if ((entry.kind == .file or entry.kind == .sym_link) and std.mem.endsWith(u8, entry.name, ".safetensors")) {
            if (std.mem.eql(u8, entry.name, "confidence.safetensors")) continue;
            const dup = allocator.dupe(u8, entry.name) catch return null;
            shard_names.append(allocator, dup) catch {
                allocator.free(dup);
                return null;
            };
        }
    }
    if (shard_names.items.len == 0) return null;
    std.mem.sort([]u8, shard_names.items, {}, struct {
        fn lt(_: void, a: []u8, b: []u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);

    var recs: std.ArrayList(StatRec) = .empty;
    defer recs.deinit(allocator);
    for (shard_names.items) |name| {
        const full = std.fs.path.join(allocator, &.{ dir_path, name }) catch return null;
        defer allocator.free(full);
        const f = std.Io.Dir.cwd().openFile(io, full, .{}) catch return null;
        defer f.close(io);
        const stat = f.stat(io) catch return null;
        if (stat.kind != .file) return null;
        const mt_u128: u128 = @bitCast(@as(i128, stat.mtime.nanoseconds));
        recs.append(allocator, .{
            .file_size = @intCast(stat.size),
            .mtime_lo = @truncate(mt_u128),
            .mtime_hi = @truncate(mt_u128 >> 64),
        }) catch return null;
    }
    return computeFingerprint(recs.items);
}

pub const Store = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    shards: std.ArrayList(MappedShard) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,
    cache_base_path: []const u8 = "",
    fingerprint_size: u64 = 0,
    fingerprint_lo: u64 = 0,
    fingerprint_hi: u64 = 0,

    fn finalizeFingerprint(self: *Store) void {
        if (self.shards.items.len == 0) return;
        if (self.shards.items.len == 1) {
            const s = self.shards.items[0];
            self.fingerprint_size = s.file_size;
            self.fingerprint_lo = s.mtime_lo;
            self.fingerprint_hi = s.mtime_hi;
            return;
        }
        var total_size: u64 = 0;
        var h_lo: u64 = 14695981039346656037;
        var h_hi: u64 = 0x9e3779b97f4a7c15;
        for (self.shards.items, 0..) |s, idx| {
            total_size +%= s.file_size;
            const i64_idx: u64 = @intCast(idx);
            hashMixU64(&h_lo, i64_idx);
            hashMixU64(&h_lo, s.file_size);
            hashMixU64(&h_lo, s.mtime_lo);
            hashMixU64(&h_lo, s.mtime_hi);
            hashMixU64(&h_hi, s.mtime_hi);
            hashMixU64(&h_hi, s.file_size);
            hashMixU64(&h_hi, i64_idx);
            hashMixU64(&h_hi, s.mtime_lo);
        }
        self.fingerprint_size = total_size;
        self.fingerprint_lo = h_lo;
        self.fingerprint_hi = h_hi;
    }

    /// Open a single `.safetensors` file or a directory containing either
    /// `model.safetensors` or `model.safetensors.index.json` + shards.
    pub fn open(allocator: Allocator, path: []const u8) !Store {
        var store: Store = .{
            .allocator = allocator,
            .arena = std.heap.ArenaAllocator.init(allocator),
        };
        errdefer store.deinit();

        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();

        if (std.mem.endsWith(u8, path, ".safetensors")) {
            try store.addShard(path);
            store.cache_base_path = try store.arena.allocator().dupe(u8, path);
            store.finalizeFingerprint();
            return store;
        }

        // Directory: check for single `model.safetensors` or sharded `model-*-of-*.safetensors`.
        const single = try std.fs.path.join(allocator, &.{ path, "model.safetensors" });
        defer allocator.free(single);
        if (std.Io.Dir.cwd().access(io, single, .{})) |_| {
            try store.addShard(single);
            store.cache_base_path = try store.arena.allocator().dupe(u8, single);
            store.finalizeFingerprint();
            return store;
        } else |_| {}

        var dir = try std.Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
        defer dir.close(io);
        var shard_names: std.ArrayList([]u8) = .empty;
        defer {
            for (shard_names.items) |n| allocator.free(n);
            shard_names.deinit(allocator);
        }
        var it = dir.iterate();
        while (try it.next(io)) |entry| {
            if ((entry.kind == .file or entry.kind == .sym_link) and std.mem.endsWith(u8, entry.name, ".safetensors")) {
                if (std.mem.eql(u8, entry.name, "confidence.safetensors")) continue;
                try shard_names.append(allocator, try allocator.dupe(u8, entry.name));
            }
        }
        if (shard_names.items.len == 0) return error.NoSafetensorsFound;
        std.mem.sort([]u8, shard_names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        for (shard_names.items) |name| {
            const full = try std.fs.path.join(allocator, &.{ path, name });
            defer allocator.free(full);
            try store.addShard(full);
        }
        store.cache_base_path = try std.fs.path.join(store.arena.allocator(), &.{ path, "model.safetensors" });
        store.finalizeFingerprint();
        return store;
    }

    pub fn deinit(self: *Store) void {
        for (self.shards.items) |s| s.deinit();
        self.shards.deinit(self.allocator);
        self.tensors.deinit(self.allocator);
        self.arena.deinit();
        self.* = undefined;
    }

    fn addShard(self: *Store, path: []const u8) !void {
        const shard = try MappedShard.open(path);
        errdefer shard.deinit();
        const shard_idx: u16 = @intCast(self.shards.items.len);

        const header_len = std.mem.readInt(u64, shard.data[0..8], .little);
        if (header_len == 0 or header_len > 128 * 1024 * 1024 or 8 + header_len > shard.data.len) {
            return error.InvalidSafetensors;
        }
        const data_base: usize = @intCast(8 + header_len);
        const header_json = shard.data[8..data_base];

        var parsed = try std.json.parseFromSlice(std.json.Value, self.allocator, header_json, .{});
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidSafetensors;

        var obj_it = parsed.value.object.iterator();
        while (obj_it.next()) |kv| {
            const name = kv.key_ptr.*;
            if (std.mem.eql(u8, name, "__metadata__")) continue;
            if (kv.value_ptr.* != .object) return error.InvalidSafetensors;
            const meta = kv.value_ptr.object;

            const dtype_val = meta.get("dtype") orelse return error.InvalidSafetensors;
            if (dtype_val != .string) return error.InvalidSafetensors;
            const dtype = DType.parse(dtype_val.string) orelse return error.UnsupportedDType;

            const shape_val = meta.get("shape") orelse return error.InvalidSafetensors;
            if (shape_val != .array or shape_val.array.items.len > 6) return error.InvalidSafetensors;
            var shape: [6]usize = .{ 1, 1, 1, 1, 1, 1 };
            for (shape_val.array.items, 0..) |dim_v, d| {
                if (dim_v != .integer or dim_v.integer < 0) return error.InvalidSafetensors;
                shape[d] = @intCast(dim_v.integer);
            }

            const off_val = meta.get("data_offsets") orelse return error.InvalidSafetensors;
            if (off_val != .array or off_val.array.items.len != 2) return error.InvalidSafetensors;
            if (off_val.array.items[0] != .integer or off_val.array.items[1] != .integer) return error.InvalidSafetensors;
            if (off_val.array.items[0].integer < 0 or off_val.array.items[1].integer < 0) return error.InvalidSafetensors;
            const s_off: usize = @intCast(off_val.array.items[0].integer);
            const e_off: usize = @intCast(off_val.array.items[1].integer);
            if (e_off < s_off or e_off > shard.data.len - data_base) return error.InvalidSafetensors;

            const key_copy = try self.arena.allocator().dupe(u8, name);
            try self.tensors.put(self.allocator, key_copy, .{
                .dtype = dtype,
                .ndim = @intCast(shape_val.array.items.len),
                .shape = shape,
                .shard_idx = shard_idx,
                .offset = data_base + s_off,
                .len = e_off - s_off,
            });
        }
        // Only append shard after JSON loop succeeds so errdefer shard.deinit() never double-munmaps!
        try self.shards.append(self.allocator, shard);
    }

    pub fn get(self: *const Store, name: []const u8) ?TensorInfo {
        return self.tensors.get(name);
    }

    pub fn rawBytes(self: *const Store, info: TensorInfo) []const u8 {
        const data = self.shards.items[info.shard_idx].data;
        return data[info.offset .. info.offset + info.len];
    }

    fn runParallel(n: usize, comptime Ctx: type, ctx: Ctx, comptime worker: fn (Ctx, usize, usize) void) void {
        const min_chunk: usize = 262_144;
        if (n < min_chunk * 2) {
            worker(ctx, 0, n);
            return;
        }
        const max_threads: usize = 8;
        const n_threads = @min(max_threads, n / min_chunk);
        const chunk = ((n + n_threads - 1) / n_threads + 7) & ~@as(usize, 7);
        var threads: [max_threads - 1]std.Thread = undefined;
        var spawned: usize = 0;
        for (1..n_threads) |t| {
            const start = t * chunk;
            if (start >= n) break;
            const end = @min(start + chunk, n);
            if (std.Thread.spawn(.{}, worker, .{ ctx, start, end })) |th| {
                threads[spawned] = th;
                spawned += 1;
            } else |_| {
                worker(ctx, start, end);
            }
        }
        worker(ctx, 0, @min(chunk, n));
        for (threads[0..spawned]) |th| {
            th.join();
        }
    }

    /// Copy tensor into `dst` as f32 (converting from BF16 or F16 if needed, SIMD + multi-threaded).
    pub fn copyAsF32(self: *const Store, name: []const u8, dst: []f32) !void {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        const n = info.numel();
        if (dst.len != n) return error.ShapeMismatch;
        const raw = self.rawBytes(info);
        const Ctx = struct { raw: []const u8, dst: []f32 };
        const ctx: Ctx = .{ .raw = raw, .dst = dst };
        switch (info.dtype) {
            .f32 => {
                runParallel(n, Ctx, ctx, struct {
                    fn work(c: Ctx, s: usize, e: usize) void {
                        @memcpy(std.mem.sliceAsBytes(c.dst[s..e]), c.raw[s * 4 .. e * 4]);
                    }
                }.work);
            },
            .bf16 => {
                runParallel(n, Ctx, ctx, struct {
                    fn work(c: Ctx, s: usize, e: usize) void {
                        var i = s;
                        while (i + 8 <= e) : (i += 8) {
                            var v16: @Vector(8, u16) = undefined;
                            @memcpy(std.mem.asBytes(&v16), c.raw[i * 2 ..][0..16]);
                            const v32: @Vector(8, u32) = @as(@Vector(8, u32), v16) << @splat(16);
                            const vf: @Vector(8, f32) = @bitCast(v32);
                            c.dst[i..][0..8].* = vf;
                        }
                        while (i < e) : (i += 1) {
                            const bits: u32 = @as(u32, std.mem.readInt(u16, c.raw[i * 2 ..][0..2], .little)) << 16;
                            c.dst[i] = @bitCast(bits);
                        }
                    }
                }.work);
            },
            .f16 => {
                runParallel(n, Ctx, ctx, struct {
                    fn work(c: Ctx, s: usize, e: usize) void {
                        var i = s;
                        while (i + 8 <= e) : (i += 8) {
                            var vh: @Vector(8, f16) = undefined;
                            @memcpy(std.mem.asBytes(&vh), c.raw[i * 2 ..][0..16]);
                            const vf: @Vector(8, f32) = @floatCast(vh);
                            c.dst[i..][0..8].* = vf;
                        }
                        while (i < e) : (i += 1) {
                            const h: f16 = @bitCast(std.mem.readInt(u16, c.raw[i * 2 ..][0..2], .little));
                            c.dst[i] = @floatCast(h);
                        }
                    }
                }.work);
            },
            else => return error.UnsupportedDType,
        }
    }

    /// Copy tensor into `dst` as raw BF16 u16 words (converting from F32/F16 with round-to-nearest-even, SIMD + multi-threaded).
    pub fn copyAsBf16(self: *const Store, name: []const u8, dst: []u16) !void {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        const n = info.numel();
        if (dst.len != n) return error.ShapeMismatch;
        const raw = self.rawBytes(info);
        const Ctx = struct { raw: []const u8, dst: []u16 };
        const ctx: Ctx = .{ .raw = raw, .dst = dst };
        switch (info.dtype) {
            .bf16 => {
                runParallel(n, Ctx, ctx, struct {
                    fn work(c: Ctx, s: usize, e: usize) void {
                        @memcpy(std.mem.sliceAsBytes(c.dst[s..e]), c.raw[s * 2 .. e * 2]);
                    }
                }.work);
            },
            .f32 => {
                runParallel(n, Ctx, ctx, struct {
                    fn work(c: Ctx, s: usize, e: usize) void {
                        var i = s;
                        while (i + 8 <= e) : (i += 8) {
                            var v: @Vector(8, u32) = undefined;
                            @memcpy(std.mem.asBytes(&v), c.raw[i * 4 ..][0..32]);
                            const lsb = (v >> @splat(16)) & @as(@Vector(8, u32), @splat(1));
                            const rounded = v +% @as(@Vector(8, u32), @splat(0x7FFF)) +% lsb;
                            const out_v: @Vector(8, u16) = @intCast(rounded >> @splat(16));
                            c.dst[i..][0..8].* = out_v;
                        }
                        while (i < e) : (i += 1) {
                            const bits = std.mem.readInt(u32, c.raw[i * 4 ..][0..4], .little);
                            const lsb = (bits >> 16) & 1;
                            const rounded = bits +% 0x7FFF +% lsb;
                            c.dst[i] = @intCast(rounded >> 16);
                        }
                    }
                }.work);
            },
            .f16 => {
                runParallel(n, Ctx, ctx, struct {
                    fn work(c: Ctx, s: usize, e: usize) void {
                        var i = s;
                        while (i + 8 <= e) : (i += 8) {
                            var vh: @Vector(8, f16) = undefined;
                            @memcpy(std.mem.asBytes(&vh), c.raw[i * 2 ..][0..16]);
                            const vf: @Vector(8, f32) = @floatCast(vh);
                            const v: @Vector(8, u32) = @bitCast(vf);
                            const lsb = (v >> @splat(16)) & @as(@Vector(8, u32), @splat(1));
                            const rounded = v +% @as(@Vector(8, u32), @splat(0x7FFF)) +% lsb;
                            const out_v: @Vector(8, u16) = @intCast(rounded >> @splat(16));
                            c.dst[i..][0..8].* = out_v;
                        }
                        while (i < e) : (i += 1) {
                            const h: f16 = @bitCast(std.mem.readInt(u16, c.raw[i * 2 ..][0..2], .little));
                            const f: f32 = @floatCast(h);
                            const bits: u32 = @bitCast(f);
                            const lsb = (bits >> 16) & 1;
                            const rounded = bits +% 0x7FFF +% lsb;
                            c.dst[i] = @intCast(rounded >> 16);
                        }
                    }
                }.work);
            },
            else => return error.UnsupportedDType,
        }
    }

    /// Zero-conversion direct byte copy (used for pre-quantized I8 / U8 / F16 scale tensors).
    pub fn copyRawBytes(self: *const Store, name: []const u8, dst: []u8) !void {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        const raw = self.rawBytes(info);
        if (dst.len != raw.len) return error.ShapeMismatch;
        const Ctx = struct { raw: []const u8, dst: []u8 };
        runParallel(raw.len, Ctx, .{ .raw = raw, .dst = dst }, struct {
            fn work(c: Ctx, s: usize, e: usize) void {
                @memcpy(c.dst[s..e], c.raw[s..e]);
            }
        }.work);
    }

    fn readElemAsF32(dtype: DType, raw: []const u8, idx: usize) f32 {
        return switch (dtype) {
            .f32 => @bitCast(std.mem.readInt(u32, raw[idx * 4 ..][0..4], .little)),
            .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)) << 16),
            .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little)))),
            else => 0.0,
        };
    }

    fn runParallelRows(rows: usize, cols: usize, comptime Ctx: type, ctx: Ctx, comptime worker: fn (Ctx, usize, usize) void) void {
        const min_elems: usize = 262_144;
        if (rows < 8 or rows * cols < min_elems * 2) {
            worker(ctx, 0, rows);
            return;
        }
        const max_threads: usize = 8;
        const n_threads = @min(max_threads, @min(rows / 4, (rows * cols) / min_elems));
        if (n_threads <= 1) {
            worker(ctx, 0, rows);
            return;
        }
        const chunk = (rows + n_threads - 1) / n_threads;
        var threads: [max_threads - 1]std.Thread = undefined;
        var spawned: usize = 0;
        for (1..n_threads) |t| {
            const start = t * chunk;
            if (start >= rows) break;
            const end = @min(start + chunk, rows);
            if (std.Thread.spawn(.{}, worker, .{ ctx, start, end })) |th| {
                threads[spawned] = th;
                spawned += 1;
            } else |_| {
                worker(ctx, start, end);
            }
        }
        worker(ctx, 0, @min(chunk, rows));
        for (threads[0..spawned]) |th| th.join();
    }

    /// Quantize an F32 slice `[rows, cols]` into group-wise (G=32) symmetric INT8 (`dst_q [rows, cols]`, `dst_scales [rows, (cols+31)/32]`).
    pub fn quantizeF32ToQ8(src: []const f32, rows: usize, cols: usize, dst_q: []i8, dst_scales: []f32) void {
        const n_groups = (cols + 31) / 32;
        const Ctx = struct { src: []const f32, cols: usize, n_groups: usize, dst_q: []i8, dst_scales: []f32 };
        runParallelRows(rows, cols, Ctx, .{ .src = src, .cols = cols, .n_groups = n_groups, .dst_q = dst_q, .dst_scales = dst_scales }, struct {
            fn work(c: Ctx, r0: usize, r1: usize) void {
                for (r0..r1) |r| {
                    const rbase = r * c.cols;
                    for (0..c.n_groups) |g| {
                        const k0 = g * 32;
                        const glen = @min(@as(usize, 32), c.cols - k0);
                        var amax: f32 = 0.0;
                        for (0..glen) |i| {
                            const av = @abs(c.src[rbase + k0 + i]);
                            if (av > amax) amax = av;
                        }
                        const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                        const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                        c.dst_scales[r * c.n_groups + g] = sc;
                        for (0..glen) |i| {
                            const qf = std.math.clamp(@round(c.src[rbase + k0 + i] * inv), -127.0, 127.0);
                            c.dst_q[rbase + k0 + i] = @intFromFloat(qf);
                        }
                    }
                }
            }
        }.work);
    }

    /// Quantize an F32 slice `[rows, cols]` (`cols % 32 == 0`) into group-wise (G=32) affine INT4
    /// (`dst_q [rows, cols/2]`, `dst_scales_f16 [rows, cols/32, 2]` as `(scale, bias)` f16 pairs).
    pub fn quantizeF32ToQ4(src: []const f32, rows: usize, cols: usize, dst_q: []u8, dst_scales_f16: []f16) void {
        const n_groups = cols / 32;
        const half_cols = cols / 2;
        const Ctx = struct { src: []const f32, cols: usize, half_cols: usize, n_groups: usize, dst_q: []u8, dst_sc: []f16 };
        runParallelRows(rows, cols, Ctx, .{ .src = src, .cols = cols, .half_cols = half_cols, .n_groups = n_groups, .dst_q = dst_q, .dst_sc = dst_scales_f16 }, struct {
            fn work(c: Ctx, r0: usize, r1: usize) void {
                for (r0..r1) |r| {
                    const rbase = r * c.cols;
                    const qbase = r * c.half_cols;
                    for (0..c.n_groups) |g| {
                        const k0 = g * 32;
                        var vmin: f32 = std.math.inf(f32);
                        var vmax: f32 = -std.math.inf(f32);
                        for (0..32) |i| {
                            const v = c.src[rbase + k0 + i];
                            if (v < vmin) vmin = v;
                            if (v > vmax) vmax = v;
                        }
                        const bias_h: f16 = @floatCast(vmin);
                        const bias_f: f32 = @floatCast(bias_h);
                        const rng = vmax - bias_f;
                        const scale_h: f16 = if (rng > 0.0) @floatCast(rng / 15.0) else @as(f16, 0.0);
                        const scale_f: f32 = @floatCast(scale_h);
                        const inv: f32 = if (scale_f > 0.0) 1.0 / scale_f else 0.0;
                        c.dst_sc[(r * c.n_groups + g) * 2 + 0] = scale_h;
                        c.dst_sc[(r * c.n_groups + g) * 2 + 1] = bias_h;
                        for (0..16) |p| {
                            const v0 = c.src[rbase + k0 + 2 * p];
                            const v1 = c.src[rbase + k0 + 2 * p + 1];
                            const n0: u8 = @intFromFloat(std.math.clamp(@round((v0 - bias_f) * inv), 0.0, 15.0));
                            const n1: u8 = @intFromFloat(std.math.clamp(@round((v1 - bias_f) * inv), 0.0, 15.0));
                            c.dst_q[qbase + g * 16 + p] = n0 | (n1 << 4);
                        }
                    }
                }
            }
        }.work);
    }

    /// Quantize a 2D tensor directly from mmap'd safetensors into group-wise (G=32) symmetric INT8.
    pub fn copyAsQ8(self: *const Store, name: []const u8, rows: usize, cols: usize, dst_q: []i8, dst_scales: []f32) !void {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        if (info.numel() != rows * cols) return error.ShapeMismatch;
        if (info.dtype != .f32 and info.dtype != .bf16 and info.dtype != .f16) return error.UnsupportedDType;
        const n_groups = (cols + 31) / 32;
        if (dst_q.len != rows * cols or dst_scales.len != rows * n_groups) return error.ShapeMismatch;
        const raw = self.rawBytes(info);
        const Ctx = struct { raw: []const u8, dtype: DType, cols: usize, n_groups: usize, dst_q: []i8, dst_scales: []f32 };
        runParallelRows(rows, cols, Ctx, .{ .raw = raw, .dtype = info.dtype, .cols = cols, .n_groups = n_groups, .dst_q = dst_q, .dst_scales = dst_scales }, struct {
            fn work(c: Ctx, r0: usize, r1: usize) void {
                var vals: [32]f32 = undefined;
                for (r0..r1) |r| {
                    const rbase = r * c.cols;
                    for (0..c.n_groups) |g| {
                        const k0 = g * 32;
                        const glen = @min(@as(usize, 32), c.cols - k0);
                        var amax: f32 = 0.0;
                        for (0..glen) |i| {
                            const v = readElemAsF32(c.dtype, c.raw, rbase + k0 + i);
                            vals[i] = v;
                            const av = @abs(v);
                            if (av > amax) amax = av;
                        }
                        const sc: f32 = if (amax > 0.0) amax / 127.0 else 0.0;
                        const inv: f32 = if (amax > 0.0) 127.0 / amax else 0.0;
                        c.dst_scales[r * c.n_groups + g] = sc;
                        for (0..glen) |i| {
                            const qf = std.math.clamp(@round(vals[i] * inv), -127.0, 127.0);
                            c.dst_q[rbase + k0 + i] = @intFromFloat(qf);
                        }
                    }
                }
            }
        }.work);
    }

    /// Quantize a 2D tensor (`cols % 32 == 0`) directly from mmap'd safetensors into group-wise (G=32) affine INT4.
    pub fn copyAsQ4(self: *const Store, name: []const u8, rows: usize, cols: usize, dst_q: []u8, dst_scales_f16: []f16) !void {
        const info = self.tensors.get(name) orelse return error.MissingTensor;
        if (cols % 32 != 0 or info.numel() != rows * cols) return error.ShapeMismatch;
        if (info.dtype != .f32 and info.dtype != .bf16 and info.dtype != .f16) return error.UnsupportedDType;
        const n_groups = cols / 32;
        const half_cols = cols / 2;
        if (dst_q.len != rows * half_cols or dst_scales_f16.len != rows * n_groups * 2) return error.ShapeMismatch;
        const raw = self.rawBytes(info);
        const Ctx = struct { raw: []const u8, dtype: DType, cols: usize, half_cols: usize, n_groups: usize, dst_q: []u8, dst_sc: []f16 };
        runParallelRows(rows, cols, Ctx, .{ .raw = raw, .dtype = info.dtype, .cols = cols, .half_cols = half_cols, .n_groups = n_groups, .dst_q = dst_q, .dst_sc = dst_scales_f16 }, struct {
            fn work(c: Ctx, r0: usize, r1: usize) void {
                var vals: [32]f32 = undefined;
                for (r0..r1) |r| {
                    const rbase = r * c.cols;
                    const qbase = r * c.half_cols;
                    for (0..c.n_groups) |g| {
                        const k0 = g * 32;
                        var vmin: f32 = std.math.inf(f32);
                        var vmax: f32 = -std.math.inf(f32);
                        for (0..32) |i| {
                            const v = readElemAsF32(c.dtype, c.raw, rbase + k0 + i);
                            vals[i] = v;
                            if (v < vmin) vmin = v;
                            if (v > vmax) vmax = v;
                        }
                        const bias_h: f16 = @floatCast(vmin);
                        const bias_f: f32 = @floatCast(bias_h);
                        const rng = vmax - bias_f;
                        const scale_h: f16 = if (rng > 0.0) @floatCast(rng / 15.0) else @as(f16, 0.0);
                        const scale_f: f32 = @floatCast(scale_h);
                        const inv: f32 = if (scale_f > 0.0) 1.0 / scale_f else 0.0;
                        c.dst_sc[(r * c.n_groups + g) * 2 + 0] = scale_h;
                        c.dst_sc[(r * c.n_groups + g) * 2 + 1] = bias_h;
                        for (0..16) |p| {
                            const n0: u8 = @intFromFloat(std.math.clamp(@round((vals[2 * p] - bias_f) * inv), 0.0, 15.0));
                            const n1: u8 = @intFromFloat(std.math.clamp(@round((vals[2 * p + 1] - bias_f) * inv), 0.0, 15.0));
                            c.dst_q[qbase + g * 16 + p] = n0 | (n1 << 4);
                        }
                    }
                }
            }
        }.work);
    }
};

pub const WriteEntry = struct {
    name: []const u8,
    dtype: DType = .f32,
    shape: []const usize,
    f32_data: []const f32,
};

pub const MetaKV = struct {
    key: []const u8,
    val: []const u8,
};

fn f32ToBf16Bits(v: f32) u16 {
    const bits: u32 = @bitCast(v);
    // Round-to-nearest-even (preserving NaN)
    if ((bits & 0x7fffffff) > 0x7f800000) return @truncate((bits >> 16) | 0x0040);
    const lsb: u32 = (bits >> 16) & 1;
    const rounded = bits +% (0x7fff + lsb);
    return @truncate(rounded >> 16);
}

fn dtypeTag(dt: DType) []const u8 {
    return switch (dt) {
        .f32 => "F32",
        .bf16 => "BF16",
        .f16 => "F16",
        .i32 => "I32",
        .i64 => "I64",
        .i8 => "I8",
        .u8 => "U8",
        .bool_ => "BOOL",
    };
}

fn appendJsonEscaped(allocator: Allocator, list: *std.ArrayList(u8), s: []const u8) !void {
    try list.append(allocator, '"');
    for (s) |c| {
        switch (c) {
            '"' => try list.appendSlice(allocator, "\\\""),
            '\\' => try list.appendSlice(allocator, "\\\\"),
            '\n' => try list.appendSlice(allocator, "\\n"),
            '\r' => try list.appendSlice(allocator, "\\r"),
            '\t' => try list.appendSlice(allocator, "\\t"),
            else => try list.append(allocator, c),
        }
    }
    try list.append(allocator, '"');
}

/// Write a standard SafeTensors file (`.safetensors`) readable by Python `safetensors`, PyTorch,
/// NumPy, and `zfold.safetensors.Store.open`. Supports `F32`, `BF16`, and `F16` output dtypes.
pub fn writeFile(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    entries: []const WriteEntry,
    metadata: []const MetaKV,
) !void {
    // Build UTF-8 JSON header
    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(allocator);
    try hdr.append(allocator, '{');

    var need_comma = false;
    if (metadata.len > 0) {
        try hdr.appendSlice(allocator, "\"__metadata__\":{");
        for (metadata, 0..) |kv, mi| {
            if (mi > 0) try hdr.append(allocator, ',');
            try appendJsonEscaped(allocator, &hdr, kv.key);
            try hdr.append(allocator, ':');
            try appendJsonEscaped(allocator, &hdr, kv.val);
        }
        try hdr.append(allocator, '}');
        need_comma = true;
    }

    var cursor: usize = 0;
    for (entries) |e| {
        var numel: usize = 1;
        for (e.shape) |d| numel *= d;
        if (numel != e.f32_data.len) return error.ShapeMismatch;
        const elem_bytes = e.dtype.byteSize();
        const byte_len = numel * elem_bytes;
        const start_off = cursor;
        const end_off = cursor + byte_len;
        cursor = end_off;

        if (need_comma) try hdr.append(allocator, ',');
        need_comma = true;
        try appendJsonEscaped(allocator, &hdr, e.name);
        try hdr.appendSlice(allocator, ":{\"dtype\":\"");
        try hdr.appendSlice(allocator, dtypeTag(e.dtype));
        try hdr.appendSlice(allocator, "\",\"shape\":[");
        var num_buf: [32]u8 = undefined;
        for (e.shape, 0..) |d, si| {
            if (si > 0) try hdr.append(allocator, ',');
            const ds = try std.fmt.bufPrint(&num_buf, "{d}", .{d});
            try hdr.appendSlice(allocator, ds);
        }
        try hdr.appendSlice(allocator, "],\"data_offsets\":[");
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{start_off}));
        try hdr.append(allocator, ',');
        try hdr.appendSlice(allocator, try std.fmt.bufPrint(&num_buf, "{d}", .{end_off}));
        try hdr.appendSlice(allocator, "]}");
    }
    try hdr.append(allocator, '}');

    // Pad header with trailing spaces to 8-byte alignment (matches official HuggingFace writer)
    while (hdr.items.len % 8 != 0) try hdr.append(allocator, ' ');

    if (std.fs.path.dirname(path)) |parent| {
        if (parent.len > 0) std.Io.Dir.cwd().createDirPath(io, parent) catch {};
    }
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer file.close(io);

    var file_off: u64 = 0;
    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, hdr.items.len, .little);
    try file.writePositionalAll(io, &hdr_len_bytes, file_off);
    file_off += 8;
    try file.writePositionalAll(io, hdr.items, file_off);
    file_off += hdr.items.len;

    // Stream tensor payloads in chunks using explicit positional offsets
    var chunk_buf: [64 * 1024]u8 = undefined;
    for (entries) |e| {
        switch (e.dtype) {
            .f32 => {
                const bytes = std.mem.sliceAsBytes(e.f32_data);
                try file.writePositionalAll(io, bytes, file_off);
                file_off += bytes.len;
            },
            .bf16 => {
                var idx: usize = 0;
                const max_chunk: usize = chunk_buf.len / 2;
                while (idx < e.f32_data.len) {
                    const n: usize = @min(e.f32_data.len - idx, max_chunk);
                    for (0..n) |k| {
                        std.mem.writeInt(u16, chunk_buf[k * 2 ..][0..2], f32ToBf16Bits(e.f32_data[idx + k]), .little);
                    }
                    const slice = chunk_buf[0 .. n * 2];
                    try file.writePositionalAll(io, slice, file_off);
                    file_off += slice.len;
                    idx += n;
                }
            },
            .f16 => {
                var idx: usize = 0;
                const max_chunk: usize = chunk_buf.len / 2;
                while (idx < e.f32_data.len) {
                    const n: usize = @min(e.f32_data.len - idx, max_chunk);
                    for (0..n) |k| {
                        const h: f16 = @floatCast(e.f32_data[idx + k]);
                        std.mem.writeInt(u16, chunk_buf[k * 2 ..][0..2], @bitCast(h), .little);
                    }
                    const slice = chunk_buf[0 .. n * 2];
                    try file.writePositionalAll(io, slice, file_off);
                    file_off += slice.len;
                    idx += n;
                }
            },
            else => return error.UnsupportedWriteDType,
        }
    }
}

test "safetensors writeFile + Store.open round-trip F32, BF16, F16 (multi-chunk)" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const dir_path = try tmp.dir.realPathFileAlloc(std.testing.io, ".", allocator);
    defer allocator.free(dir_path);
    const out_path = try std.fs.path.join(allocator, &.{ dir_path, "emb_out.safetensors" });
    defer allocator.free(out_path);

    // 70,000 BF16 elements (> 128 KiB, spans multiple 64 KiB chunks!)
    const big = try allocator.alloc(f32, 70_000);
    defer allocator.free(big);
    for (big, 0..) |*v, i| v.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 100)) - 50)) * 0.25;

    const s_data = [_]f32{ 1.25, -0.5, 3.0, 4.5, -2.0, 0.75 };
    const h_data = [_]f32{ 0.25, -3.5 };
    const s_shape = [_]usize{ 2, 3 };
    const big_shape = [_]usize{ 700, 100 };
    const h_shape = [_]usize{2};

    try writeFile(
        allocator,
        std.testing.io,
        out_path,
        &.{
            .{ .name = "s_trunk", .dtype = .f32, .shape = &s_shape, .f32_data = &s_data },
            .{ .name = "z_trunk", .dtype = .bf16, .shape = &big_shape, .f32_data = big },
            .{ .name = "s_pooled", .dtype = .f16, .shape = &h_shape, .f32_data = &h_data },
        },
        &.{
            .{ .key = "model", .val = "af3" },
            .{ .key = "n_tokens", .val = "2" },
        },
    );

    var store = try Store.open(allocator, out_path);
    defer store.deinit();

    var s_out: [6]f32 = undefined;
    const big_out = try allocator.alloc(f32, 70_000);
    defer allocator.free(big_out);
    var h_out: [2]f32 = undefined;
    try store.copyAsF32("s_trunk", &s_out);
    try store.copyAsF32("z_trunk", big_out);
    try store.copyAsF32("s_pooled", &h_out);

    for (s_data, s_out) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-6);
    for (big, big_out) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-2);
    for (h_data, h_out) |a, b| try std.testing.expectApproxEqAbs(a, b, 1e-3);
}

test "safetensors round-trip F32 and BF16" {
    const allocator = std.testing.allocator;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    const header = "{\"a\":{\"dtype\":\"F32\",\"shape\":[2],\"data_offsets\":[0,8]},\"b\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[8,12]}}";
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(allocator);
    var hdr_len_bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &hdr_len_bytes, header.len, .little);
    try buf.appendSlice(allocator, &hdr_len_bytes);
    try buf.appendSlice(allocator, header);
    // a = [1.5, -2.25] as F32
    var f_bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &f_bytes, @bitCast(@as(f32, 1.5)), .little);
    try buf.appendSlice(allocator, &f_bytes);
    std.mem.writeInt(u32, &f_bytes, @bitCast(@as(f32, -2.25)), .little);
    try buf.appendSlice(allocator, &f_bytes);
    // b = [2.0 (0x4000), -0.5 (0xBF00)] as BF16
    var b_bytes: [2]u8 = undefined;
    std.mem.writeInt(u16, &b_bytes, 0x4000, .little);
    try buf.appendSlice(allocator, &b_bytes);
    std.mem.writeInt(u16, &b_bytes, 0xBF00, .little);
    try buf.appendSlice(allocator, &b_bytes);

    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "test.safetensors", .data = buf.items });
    const full_path = try tmp.dir.realPathFileAlloc(std.testing.io, "test.safetensors", allocator);
    defer allocator.free(full_path);

    var store = try Store.open(allocator, full_path);
    defer store.deinit();

    var a_out: [2]f32 = undefined;
    var b_out: [2]f32 = undefined;
    try store.copyAsF32("a", &a_out);
    try store.copyAsF32("b", &b_out);
    try std.testing.expectEqual(@as(f32, 1.5), a_out[0]);
    try std.testing.expectEqual(@as(f32, -2.25), a_out[1]);
    try std.testing.expectEqual(@as(f32, 2.0), b_out[0]);
    try std.testing.expectEqual(@as(f32, -0.5), b_out[1]);
}
