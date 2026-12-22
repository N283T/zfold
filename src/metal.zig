// Adapted from zprop/src/metal.zig (N283T/zprop).
//! Self-contained Apple Metal compute layer via Objective-C runtime (`dlopen` +
//! `objc_msgSend`). Requires no Xcode SDK, no `metal` CLI tool, and no extra
//! link flags beyond libSystem: MSL shaders are compiled from source at runtime
//! via `newLibraryWithSource:options:error:`.

const std = @import("std");
const builtin = @import("builtin");

pub const enabled = builtin.os.tag == .macos and builtin.cpu.arch == .aarch64;

pub const Error = error{
    MetalUnavailable,
    ShaderCompileFailed,
    PipelineFailed,
    GpuOutOfMemory,
    GpuCommandFailed,
};

pub const Diag = struct {
    buf: [2048]u8 = undefined,
    len: usize = 0,

    pub fn message(self: *const Diag) []const u8 {
        return self.buf[0..self.len];
    }

    pub fn set(self: *Diag, comptime fmt: []const u8, args: anytype) void {
        const s = std.fmt.bufPrint(&self.buf, fmt, args) catch self.buf[0..];
        self.len = s.len;
    }
};

pub const Size = extern struct {
    width: usize,
    height: usize = 1,
    depth: usize = 1,
};

pub const Id = *anyopaque;
pub const Sel = *anyopaque;

const Runtime = struct {
    msg_send: *const anyopaque,
    sel_register: *const fn ([*:0]const u8) callconv(.c) ?Sel,
    get_class: *const fn ([*:0]const u8) callconv(.c) ?Id,
    pool_push: *const fn () callconv(.c) ?*anyopaque,
    pool_pop: *const fn (?*anyopaque) callconv(.c) void,
    create_device: *const fn () callconv(.c) ?Id,
};

var runtime: ?Runtime = null;
var runtime_once: std.atomic.Value(u8) = .init(0);

fn load() ?*const Runtime {
    if (comptime !enabled) return null;
    switch (runtime_once.load(.acquire)) {
        1 => return null,
        2 => return &runtime.?,
        else => {},
    }
    runtime = loadNow();
    runtime_once.store(if (runtime == null) 1 else 2, .release);
    return if (runtime) |*r| r else null;
}

fn loadNow() ?Runtime {
    if (comptime !enabled) return null;
    const objc = std.c.dlopen("/usr/lib/libobjc.A.dylib", .{ .LAZY = true }) orelse return null;
    _ = std.c.dlopen("/System/Library/Frameworks/Foundation.framework/Foundation", .{ .LAZY = true }) orelse return null;
    const mtl = std.c.dlopen("/System/Library/Frameworks/Metal.framework/Metal", .{ .LAZY = true }) orelse return null;
    return .{
        .msg_send = std.c.dlsym(objc, "objc_msgSend") orelse return null,
        .sel_register = @ptrCast(@alignCast(std.c.dlsym(objc, "sel_registerName") orelse return null)),
        .get_class = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_getClass") orelse return null)),
        .pool_push = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPush") orelse return null)),
        .pool_pop = @ptrCast(@alignCast(std.c.dlsym(objc, "objc_autoreleasePoolPop") orelse return null)),
        .create_device = @ptrCast(@alignCast(std.c.dlsym(mtl, "MTLCreateSystemDefaultDevice") orelse return null)),
    };
}

fn rt() *const Runtime {
    return &runtime.?;
}

pub inline fn send(comptime F: type) *const F {
    return @ptrCast(@alignCast(rt().msg_send));
}

pub fn sel(comptime name: [:0]const u8) Sel {
    const S = struct {
        const key = name;
        var cached: std.atomic.Value(?Sel) = .init(null);
    };
    comptime std.debug.assert(S.key.ptr == name.ptr);
    if (S.cached.load(.monotonic)) |s| return s;
    const s = rt().sel_register(name.ptr).?;
    S.cached.store(s, .monotonic);
    return s;
}

pub fn class(comptime name: [:0]const u8) ?Id {
    return rt().get_class(name.ptr);
}

pub fn release(obj: Id) void {
    if (comptime !enabled) return;
    send(fn (Id, Sel) callconv(.c) void)(obj, sel("release"));
}

fn nsText(s: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const obj = s orelse return "";
    const p = send(fn (Id, Sel) callconv(.c) ?[*:0]const u8)(obj, sel("UTF8String")) orelse return "";
    return std.mem.span(p);
}

fn nsString(text: [*:0]const u8) ?Id {
    if (comptime !enabled) return null;
    const cls = class("NSString") orelse return null;
    return send(fn (Id, Sel, [*:0]const u8) callconv(.c) ?Id)(cls, sel("stringWithUTF8String:"), text);
}

fn errorText(err: ?Id) []const u8 {
    if (comptime !enabled) return "";
    const e = err orelse return "no error object";
    return nsText(send(fn (Id, Sel) callconv(.c) ?Id)(e, sel("localizedDescription")));
}

pub const AutoreleasePool = struct {
    token: ?*anyopaque,

    pub fn push() AutoreleasePool {
        if (comptime !enabled) return .{ .token = null };
        if (runtime_once.load(.acquire) != 2) return .{ .token = null };
        return .{ .token = rt().pool_push() };
    }

    pub fn pop(self: AutoreleasePool) void {
        if (comptime !enabled) return;
        if (self.token) |tok| rt().pool_pop(tok);
    }
};

pub const Buffer = struct {
    obj: ?Id = null,
    ptr: [*]u8,
    len: usize,
    base_off: usize = 0,
    cpu_alloc_len: usize = 0,
    is_sub: bool = false,

    pub fn deinit(self: Buffer) void {
        if (self.is_sub) return;
        if (self.obj) |o| {
            if (comptime enabled) release(o);
        } else if (self.cpu_alloc_len > 0) {
            const aligned_ptr: [*]align(64) u8 = @alignCast(self.ptr);
            std.heap.smp_allocator.free(aligned_ptr[0..self.cpu_alloc_len]);
        }
    }

    pub fn sub(self: Buffer, byte_off: usize, len: usize) Buffer {
        std.debug.assert(byte_off + len <= self.len);
        return .{
            .obj = self.obj,
            .ptr = self.ptr + byte_off,
            .len = len,
            .base_off = self.base_off + byte_off,
            .cpu_alloc_len = 0,
            .is_sub = true,
        };
    }

    pub fn slice(self: Buffer, comptime T: type) []T {
        const p: [*]T = @ptrCast(@alignCast(self.ptr));
        return p[0 .. self.len / @sizeOf(T)];
    }

    pub fn bytes(self: Buffer) []u8 {
        return self.ptr[0..self.len];
    }
};

pub const Pipeline = struct {
    obj: ?Id = null,
    max_threads: usize = 0,
    simd_width: usize = 0,

    pub fn deinit(self: Pipeline) void {
        if (self.obj) |o| {
            if (comptime enabled) release(o);
        }
    }
};

pub const Device = struct {
    obj: ?Id = null,
    queue: ?Id = null,
    library: ?Id = null,
    is_cpu: bool = false,
    cpu_threads: usize = 1,
    name_buf: [128]u8 = undefined,
    name_len: usize = 0,
    max_buffer: usize,
    working_set: usize,

    pub fn openCpu(requested_threads: usize) Device {
        const hw = std.Thread.getCpuCount() catch 1;
        const n_threads: usize = if (requested_threads > 0)
            @max(@as(usize, 1), @min(requested_threads, @as(usize, 64)))
        else
            @max(@as(usize, 1), @min(hw, @as(usize, 32)));
        var self: Device = .{
            .obj = null,
            .queue = null,
            .library = null,
            .is_cpu = true,
            .cpu_threads = n_threads,
            .max_buffer = std.math.maxInt(usize) / 2,
            .working_set = 0,
        };
        const arch_label: []const u8 = switch (builtin.cpu.arch) {
            .aarch64 => "aarch64 NEON",
            .x86_64 => "x86_64 SIMD",
            else => @tagName(builtin.cpu.arch),
        };
        const s = std.fmt.bufPrint(&self.name_buf, "CPU ({s}, {d} threads)", .{ arch_label, n_threads }) catch self.name_buf[0..];
        self.name_len = s.len;
        return self;
    }

    pub fn open(source: [:0]const u8, diag: *Diag) Error!Device {
        if (comptime !enabled) {
            diag.set("Metal requires Apple silicon macOS (aarch64-macos)", .{});
            return error.MetalUnavailable;
        }
        if (load() == null) {
            diag.set("cannot load Metal.framework or libobjc", .{});
            return error.MetalUnavailable;
        }
        const pool = AutoreleasePool.push();
        defer pool.pop();

        const dev = rt().create_device() orelse {
            diag.set("MTLCreateSystemDefaultDevice returned nil", .{});
            return error.MetalUnavailable;
        };
        errdefer release(dev);

        // MTLGPUFamilyApple7 = 1007 (M1 and later; required for simdgroup_float8x8).
        const family_ok = send(fn (Id, Sel, isize) callconv(.c) bool)(dev, sel("supportsFamily:"), 1007);
        var self: Device = .{
            .obj = dev,
            .queue = null,
            .library = null,
            .is_cpu = false,
            .max_buffer = send(fn (Id, Sel) callconv(.c) usize)(dev, sel("maxBufferLength")),
            .working_set = @intCast(send(fn (Id, Sel) callconv(.c) u64)(dev, sel("recommendedMaxWorkingSetSize"))),
        };
        const dev_name = nsText(send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("name")));
        self.name_len = @min(dev_name.len, self.name_buf.len);
        @memcpy(self.name_buf[0..self.name_len], dev_name[0..self.name_len]);
        if (!family_ok) {
            diag.set("GPU '{s}' does not support Apple7 family", .{self.name()});
            return error.MetalUnavailable;
        }

        const queue = send(fn (Id, Sel) callconv(.c) ?Id)(dev, sel("newCommandQueue")) orelse {
            diag.set("cannot create Metal command queue", .{});
            return error.MetalUnavailable;
        };
        self.queue = queue;
        errdefer release(queue);

        const opts_cls = class("MTLCompileOptions") orelse return error.MetalUnavailable;
        const opts = send(fn (Id, Sel) callconv(.c) ?Id)(send(fn (Id, Sel) callconv(.c) ?Id)(opts_cls, sel("alloc")).?, sel("init")) orelse return error.MetalUnavailable;
        defer release(opts);
        // Disable fast-math so exp/sqrt/div/reductions match fp32 references closely.
        send(fn (Id, Sel, bool) callconv(.c) void)(opts, sel("setFastMathEnabled:"), false);
        // Metal 3.1+ supports native `bfloat` in MSL.
        // MTLLanguageVersion3_1 = (3 << 16) | 1 = 0x30001
        send(fn (Id, Sel, usize) callconv(.c) void)(opts, sel("setLanguageVersion:"), 0x30001);

        const src = nsString(source.ptr) orelse {
            diag.set("cannot construct NSString for shader source", .{});
            return error.ShaderCompileFailed;
        };
        var err: ?Id = null;
        self.library = send(fn (Id, Sel, Id, Id, *?Id) callconv(.c) ?Id)(dev, sel("newLibraryWithSource:options:error:"), src, opts, &err) orelse {
            diag.set("Metal shader compile failed: {s}", .{errorText(err)});
            return error.ShaderCompileFailed;
        };
        return self;
    }

    pub fn deinit(self: *Device) void {
        if (self.is_cpu) {
            self.* = undefined;
            return;
        }
        if (comptime !enabled) return;
        if (self.library) |lib| release(lib);
        if (self.queue) |q| release(q);
        if (self.obj) |o| release(o);
        self.* = undefined;
    }

    pub fn name(self: *const Device) []const u8 {
        return self.name_buf[0..self.name_len];
    }

    pub fn allocatedBytes(self: *const Device) usize {
        if (self.is_cpu) return 0;
        if (comptime !enabled) return 0;
        return send(fn (Id, Sel) callconv(.c) usize)(self.obj.?, sel("currentAllocatedSize"));
    }

    pub fn pipeline(self: *Device, comptime kernel: [:0]const u8, diag: *Diag) Error!Pipeline {
        if (self.is_cpu) return .{};
        if (comptime !enabled) return error.MetalUnavailable;
        const pool = AutoreleasePool.push();
        defer pool.pop();
        const fname = nsString(kernel.ptr) orelse return error.PipelineFailed;
        const func = send(fn (Id, Sel, Id) callconv(.c) ?Id)(self.library.?, sel("newFunctionWithName:"), fname) orelse {
            diag.set("Metal kernel '{s}' not found", .{kernel});
            return error.PipelineFailed;
        };
        defer release(func);
        var err: ?Id = null;
        const p = send(fn (Id, Sel, Id, *?Id) callconv(.c) ?Id)(self.obj.?, sel("newComputePipelineStateWithFunction:error:"), func, &err) orelse {
            diag.set("cannot create pipeline '{s}': {s}", .{ kernel, errorText(err) });
            return error.PipelineFailed;
        };
        return .{
            .obj = p,
            .max_threads = send(fn (Id, Sel) callconv(.c) usize)(p, sel("maxTotalThreadsPerThreadgroup")),
            .simd_width = send(fn (Id, Sel) callconv(.c) usize)(p, sel("threadExecutionWidth")),
        };
    }

    /// Allocate a shared (CPU+GPU unified memory) or 64-byte aligned CPU buffer of `len` bytes
    /// without zero-initializing (for weight tensors overwritten immediately after allocation).
    pub fn bufferUninit(self: *Device, len: usize, diag: *Diag) Error!Buffer {
        if (self.is_cpu) {
            const n = @max(len, 64);
            const mem = std.heap.smp_allocator.alignedAlloc(u8, .@"64", n) catch {
                diag.set("cannot allocate CPU buffer of {d} bytes", .{n});
                return error.GpuOutOfMemory;
            };
            return .{ .obj = null, .ptr = mem.ptr, .len = n, .base_off = 0, .cpu_alloc_len = n };
        }
        if (comptime !enabled) return error.MetalUnavailable;
        const n = @max(len, 16);
        if (n > self.max_buffer) {
            diag.set("buffer of {d} bytes exceeds maxBufferLength ({d})", .{ n, self.max_buffer });
            return error.GpuOutOfMemory;
        }
        const obj = send(fn (Id, Sel, usize, usize) callconv(.c) ?Id)(self.obj.?, sel("newBufferWithLength:options:"), n, 0) orelse {
            diag.set("cannot allocate Metal buffer of {d} bytes", .{n});
            return error.GpuOutOfMemory;
        };
        const p = send(fn (Id, Sel) callconv(.c) ?[*]u8)(obj, sel("contents")) orelse {
            release(obj);
            return error.GpuOutOfMemory;
        };
        return .{ .obj = obj, .ptr = p, .len = n };
    }

    /// Allocate a shared or CPU buffer of `len` bytes, zero-initialized.
    pub fn buffer(self: *Device, len: usize, diag: *Diag) Error!Buffer {
        const b = try self.bufferUninit(len, diag);
        @memset(b.ptr[0..b.len], 0);
        return b;
    }

    /// Allocate a shared or CPU buffer initialized from `src` bytes.
    pub fn bufferWithBytes(self: *Device, src: []const u8, diag: *Diag) Error!Buffer {
        const b = try self.buffer(src.len, diag);
        if (src.len > 0) @memcpy(b.ptr[0..src.len], src);
        return b;
    }

    pub fn commandBuffer(self: *Device, diag: *Diag) Error!CommandBuffer {
        if (self.is_cpu) return .{ .obj = null };
        if (comptime !enabled) return error.MetalUnavailable;
        const cb = send(fn (Id, Sel) callconv(.c) ?Id)(self.queue.?, sel("commandBufferWithUnretainedReferences")) orelse {
            diag.set("cannot create Metal command buffer", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = cb };
    }
};

pub const CommandBuffer = struct {
    obj: ?Id = null,

    pub const Status = enum(usize) { not_enqueued = 0, enqueued = 1, committed = 2, scheduled = 3, completed = 4, @"error" = 5, _ };

    pub fn encoder(self: CommandBuffer, diag: *Diag) Error!Encoder {
        const o = self.obj orelse return .{ .obj = null };
        if (comptime !enabled) return .{ .obj = null };
        const e = send(fn (Id, Sel) callconv(.c) ?Id)(o, sel("computeCommandEncoder")) orelse {
            diag.set("cannot create Metal compute encoder", .{});
            return error.GpuCommandFailed;
        };
        return .{ .obj = e };
    }

    pub fn commit(self: CommandBuffer) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("commit"));
    }

    pub fn status(self: CommandBuffer) Status {
        const o = self.obj orelse return .completed;
        if (comptime !enabled) return .completed;
        return @fromBackingInt(@intCast(send(fn (Id, Sel) callconv(.c) usize)(o, sel("status"))));
    }

    pub fn wait(self: CommandBuffer, diag: *Diag) Error!void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("waitUntilCompleted"));
        const st = self.status();
        if (st == .completed) return;
        const err = send(fn (Id, Sel) callconv(.c) ?Id)(o, sel("error"));
        const code: isize = if (err) |e| send(fn (Id, Sel) callconv(.c) isize)(e, sel("code")) else 0;
        diag.set("Metal command buffer failed (status {d}, code {d}: {s})", .{ @backingInt(st), code, errorText(err) });
        return error.GpuCommandFailed;
    }
};

pub const Encoder = struct {
    obj: ?Id = null,

    pub fn setPipeline(self: *const Encoder, p: Pipeline) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Id) callconv(.c) void)(o, sel("setComputePipelineState:"), p.obj.?);
    }

    pub fn setBuffer(self: *const Encoder, b: Buffer, offset: usize, index: usize) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        std.debug.assert(offset <= b.len);
        send(fn (Id, Sel, Id, usize, usize) callconv(.c) void)(o, sel("setBuffer:offset:atIndex:"), b.obj.?, b.base_off + offset, index);
    }

    pub fn setBytes(self: *const Encoder, raw: []const u8, index: usize) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        std.debug.assert(raw.len <= 4096);
        send(fn (Id, Sel, *const anyopaque, usize, usize) callconv(.c) void)(o, sel("setBytes:length:atIndex:"), raw.ptr, raw.len, index);
    }

    pub fn setValue(self: *const Encoder, val: anytype, index: usize) void {
        self.setBytes(std.mem.asBytes(&val), index);
    }

    pub fn dispatchGroups(self: *const Encoder, groups: Size, threads: Size) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(o, sel("dispatchThreadgroups:threadsPerThreadgroup:"), groups, threads);
    }

    pub fn dispatchThreads(self: *const Encoder, n: Size, threads: Size) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel, Size, Size) callconv(.c) void)(o, sel("dispatchThreads:threadsPerThreadgroup:"), n, threads);
    }

    pub fn end(self: *const Encoder) void {
        const o = self.obj orelse return;
        if (comptime !enabled) return;
        send(fn (Id, Sel) callconv(.c) void)(o, sel("endEncoding"));
    }
};

test "Metal opens and executes a simple kernel" {
    var diag: Diag = .{};
    var dev = Device.open("kernel void double_add(device float *x [[buffer(0)]], uint i [[thread_position_in_grid]]) { x[i] = x[i] * 2.0f + 1.0f; }", &diag) catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer dev.deinit();

    const pool = AutoreleasePool.push();
    defer pool.pop();

    const p = try dev.pipeline("double_add", &diag);
    defer p.deinit();
    const b = try dev.buffer(64 * @sizeOf(f32), &diag);
    defer b.deinit();
    for (b.slice(f32)[0..64], 0..) |*x, i| x.* = @floatFromInt(i);

    const cb = try dev.commandBuffer(&diag);
    const enc = try cb.encoder(&diag);
    enc.setPipeline(p);
    enc.setBuffer(b, 0, 0);
    enc.dispatchThreads(.{ .width = 64 }, .{ .width = 32 });
    enc.end();
    cb.commit();
    try cb.wait(&diag);

    for (b.slice(f32)[0..64], 0..) |x, i| {
        try std.testing.expectEqual(@as(f32, @floatFromInt(2 * i + 1)), x);
    }
}
