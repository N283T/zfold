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
    u8,
    bool_,

    pub fn parse(s: []const u8) ?DType {
        if (std.mem.eql(u8, s, "F32")) return .f32;
        if (std.mem.eql(u8, s, "BF16")) return .bf16;
        if (std.mem.eql(u8, s, "F16")) return .f16;
        if (std.mem.eql(u8, s, "I32")) return .i32;
        if (std.mem.eql(u8, s, "I64")) return .i64;
        if (std.mem.eql(u8, s, "U8")) return .u8;
        if (std.mem.eql(u8, s, "BOOL")) return .bool_;
        return null;
    }

    pub fn byteSize(self: DType) usize {
        return switch (self) {
            .f32, .i32 => 4,
            .bf16, .f16 => 2,
            .i64 => 8,
            .u8, .bool_ => 1,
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

    fn open(path: []const u8) !MappedShard {
        var threaded: std.Io.Threaded = .init_single_threaded;
        const io = threaded.io();
        const file = try std.Io.Dir.cwd().openFile(io, path, .{});
        defer file.close(io);
        const stat = try file.stat(io);
        if (stat.size < 8) return error.InvalidSafetensors;
        const size: usize = @intCast(stat.size);
        const mapped = try posix.mmap(
            null,
            size,
            .{ .READ = true },
            .{ .TYPE = .PRIVATE },
            file.handle,
            0,
        );
        return .{ .data = mapped };
    }

    fn deinit(self: MappedShard) void {
        posix.munmap(self.data);
    }
};

pub const Store = struct {
    allocator: Allocator,
    arena: std.heap.ArenaAllocator,
    shards: std.ArrayList(MappedShard) = .empty,
    tensors: std.StringHashMapUnmanaged(TensorInfo) = .empty,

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
            return store;
        }

        // Directory: check for single `model.safetensors` or sharded `model-*-of-*.safetensors`.
        const single = try std.fs.path.join(allocator, &.{ path, "model.safetensors" });
        defer allocator.free(single);
        if (std.Io.Dir.cwd().access(io, single, .{})) |_| {
            try store.addShard(single);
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

        try self.shards.append(self.allocator, shard);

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
            const s_off: usize = @intCast(off_val.array.items[0].integer);
            const e_off: usize = @intCast(off_val.array.items[1].integer);
            if (e_off < s_off or data_base + e_off > shard.data.len) return error.InvalidSafetensors;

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
};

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
