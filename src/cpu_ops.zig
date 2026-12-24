//! Cross-platform multi-threaded SIMD CPU compute engine for zfold.
//!
//! Provides exact FP32/BF16/Q8/Q4 implementations of every `gpu.Engine` kernel
//! so all folding models, PLMs, inpainting, affinity, and embedding workflows
//! run natively on CPU across macOS (`aarch64`/`x86_64`) and Linux (`x86_64`/`aarch64`).
//!
//! Architecture:
//! - Zero-overhead persistent spin-then-futex thread pool (main thread joins as worker 0).
//! - Register-blocked SIMD GEMM micro-kernels (`F32`, `BF16`, `Q8` G=32/per-row, `Q4` G=32 affine)
//!   plus automatic macOS Accelerate `cblas_sgemm` (AMX) acceleration on Apple Silicon.
//! - Online-softmax SIMD attention for SDPA, TriAttn, PairBiased SDPA, AtomWindow SDPA,
//!   AF2 MSA Row/Col/Global Attention, Chai-1 AtomWindow SDPA, ESMFold2 SWA, and AF3 AtomWindow SDPA.

const std = @import("std");
const builtin = @import("builtin");
const metal = @import("metal.zig");
const gpu = @import("gpu.zig");

const Vec8 = @Vector(8, f32);
const Vec4 = @Vector(4, f32);

// ============================================================================
// Optional macOS Accelerate AMX (`cblas_sgemm`) dynamic loader
// ============================================================================

const CblasSgemmFn = *const fn (
    order: c_int,
    trans_a: c_int,
    trans_b: c_int,
    m: c_int,
    n: c_int,
    k: c_int,
    alpha: f32,
    a: [*]const f32,
    lda: c_int,
    b: [*]const f32,
    ldb: c_int,
    beta: f32,
    c: [*]f32,
    ldc: c_int,
) callconv(.c) void;

const CBLAS_ROW_MAJOR: c_int = 101;
const CBLAS_NO_TRANS: c_int = 111;
const CBLAS_TRANS: c_int = 112;

var accel_sgemm: ?CblasSgemmFn = null;
var accel_once: std.atomic.Value(u8) = .init(0);

fn getAccelerateSgemm() ?CblasSgemmFn {
    if (comptime builtin.os.tag != .macos) return null;
    switch (accel_once.load(.acquire)) {
        1 => return null,
        2 => return accel_sgemm,
        else => {},
    }
    const handle = std.c.dlopen("/System/Library/Frameworks/Accelerate.framework/Accelerate", .{ .LAZY = true });
    const sym = if (handle) |h| std.c.dlsym(h, "cblas_sgemm") else null;
    if (sym) |s| {
        accel_sgemm = @ptrCast(@alignCast(s));
        accel_once.store(2, .release);
        return accel_sgemm;
    }
    accel_once.store(1, .release);
    return null;
}

// ============================================================================
// Persistent Spin-Then-Futex Thread Pool
// ============================================================================

pub const Pool = struct {
    const max_workers = 63;

    n_threads: usize,
    n_workers: usize,
    workers: [max_workers]std.Thread = undefined,
    threaded_io: std.Io.Threaded = .init_single_threaded,

    job_fn: ?*const fn (ctx: *const anyopaque, start: usize, end: usize) void = null,
    job_ctx: *const anyopaque = undefined,
    job_total: usize = 0,
    job_chunk: usize = 1,
    next_item: std.atomic.Value(usize) = .init(0),

    epoch: std.atomic.Value(u32) = .init(0),
    done_count: std.atomic.Value(u32) = .init(0),
    shutdown: std.atomic.Value(u32) = .init(0),

    // Reusable F32 staging buffer for tiled BF16/Q8/Q4 -> AMX GEMM on macOS.
    dequant_buf: []f32 = &.{},
    // Reusable F32 scratch buffer for channel-first blocked TriMul (`3 * C * T * T`).
    tri_buf: []f32 = &.{},
    use_accelerate: bool = false,

    pub fn create(n_threads_req: usize) !*Pool {
        const n_threads: usize = @max(@as(usize, 1), @min(n_threads_req, @as(usize, max_workers + 1)));
        const self = try std.heap.smp_allocator.create(Pool);
        errdefer std.heap.smp_allocator.destroy(self);

        self.* = .{
            .n_threads = n_threads,
            .n_workers = 0,
            .use_accelerate = (builtin.os.tag == .macos and n_threads > 1 and getAccelerateSgemm() != null),
        };

        var spawned: usize = 0;
        errdefer {
            self.n_workers = spawned;
            self.stopWorkers();
        }
        while (spawned < n_threads - 1) : (spawned += 1) {
            self.workers[spawned] = std.Thread.spawn(.{}, workerMain, .{self}) catch break;
        }
        self.n_workers = spawned;
        self.n_threads = spawned + 1;
        return self;
    }

    fn stopWorkers(self: *Pool) void {
        if (self.n_workers == 0) return;
        self.shutdown.store(1, .release);
        _ = self.epoch.fetchAdd(1, .release);
        self.threaded_io.io().futexWake(u32, &self.epoch.raw, @intCast(self.n_workers));
        for (self.workers[0..self.n_workers]) |th| th.join();
        self.n_workers = 0;
    }

    pub fn destroy(self: *Pool) void {
        self.stopWorkers();
        if (self.dequant_buf.len > 0) {
            std.heap.smp_allocator.free(self.dequant_buf);
            self.dequant_buf = &.{};
        }
        if (self.tri_buf.len > 0) {
            std.heap.smp_allocator.free(self.tri_buf);
            self.tri_buf = &.{};
        }
        std.heap.smp_allocator.destroy(self);
    }

    fn ensureDequantBuf(self: *Pool, needed: usize) ?[]f32 {
        if (self.dequant_buf.len >= needed) return self.dequant_buf[0..needed];
        if (self.dequant_buf.len > 0) {
            std.heap.smp_allocator.free(self.dequant_buf);
            self.dequant_buf = &.{};
        }
        const buf = std.heap.smp_allocator.alloc(f32, needed) catch return null;
        self.dequant_buf = buf;
        return buf;
    }

    fn ensureTriBuf(self: *Pool, needed: usize) ?[]f32 {
        if (self.tri_buf.len >= needed) return self.tri_buf[0..needed];
        if (self.tri_buf.len > 0) {
            std.heap.smp_allocator.free(self.tri_buf);
            self.tri_buf = &.{};
        }
        const buf = std.heap.smp_allocator.alloc(f32, needed) catch return null;
        self.tri_buf = buf;
        return buf;
    }

    fn workerMain(self: *Pool) void {
        var my_epoch: u32 = 0;
        const io = self.threaded_io.io();
        while (true) {
            var cur = self.epoch.load(.acquire);
            if (cur == my_epoch) {
                var spin: u32 = 0;
                while (spin < 4000) : (spin += 1) {
                    std.atomic.spinLoopHint();
                    cur = self.epoch.load(.acquire);
                    if (cur != my_epoch) break;
                }
                while (cur == my_epoch) {
                    io.futexWaitUncancelable(u32, &self.epoch.raw, my_epoch);
                    cur = self.epoch.load(.acquire);
                }
            }
            if (self.shutdown.load(.acquire) != 0) return;
            my_epoch = cur;

            const f = self.job_fn.?;
            const ctx = self.job_ctx;
            const total = self.job_total;
            const chunk = self.job_chunk;
            while (true) {
                const s = self.next_item.fetchAdd(chunk, .monotonic);
                if (s >= total) break;
                const e: usize = @min(s + chunk, total);
                f(ctx, s, e);
            }

            const prev = self.done_count.fetchAdd(1, .release);
            if (prev + 1 == self.n_workers) {
                io.futexWake(u32, &self.done_count.raw, 1);
            }
        }
    }

    pub fn parallelFor(
        self: *Pool,
        total: usize,
        grain: usize,
        ctx_ptr: anytype,
        comptime func: fn (@TypeOf(ctx_ptr), usize, usize) void,
    ) void {
        if (total == 0) return;
        const g: usize = @max(@as(usize, 1), grain);
        if (self.n_workers == 0 or total <= g) {
            func(ctx_ptr, 0, total);
            return;
        }
        const CtxPtr = @TypeOf(ctx_ptr);
        const Wrapper = struct {
            fn call(raw: *const anyopaque, s: usize, e: usize) void {
                const typed: CtxPtr = @ptrCast(@alignCast(raw));
                func(typed, s, e);
            }
        };

        const target_chunks: usize = self.n_threads * 4;
        const chunk: usize = @max(g, (total + target_chunks - 1) / target_chunks);

        self.job_fn = &Wrapper.call;
        self.job_ctx = @ptrCast(ctx_ptr);
        self.job_total = total;
        self.job_chunk = chunk;
        self.next_item.store(0, .monotonic);
        self.done_count.store(0, .monotonic);

        const io = self.threaded_io.io();
        _ = self.epoch.fetchAdd(1, .release);
        io.futexWake(u32, &self.epoch.raw, @intCast(self.n_workers));

        // Main thread participates as worker 0
        while (true) {
            const s = self.next_item.fetchAdd(chunk, .monotonic);
            if (s >= total) break;
            const e: usize = @min(s + chunk, total);
            func(ctx_ptr, s, e);
        }

        const expected_done: u32 = @intCast(self.n_workers);
        var done = self.done_count.load(.acquire);
        if (done < expected_done) {
            var spin: u32 = 0;
            while (spin < 4000) : (spin += 1) {
                std.atomic.spinLoopHint();
                done = self.done_count.load(.acquire);
                if (done >= expected_done) break;
            }
            while (done < expected_done) {
                io.futexWaitUncancelable(u32, &self.done_count.raw, done);
                done = self.done_count.load(.acquire);
            }
        }
    }
};

// ============================================================================
// Common Math & SIMD Helpers
// ============================================================================

/// Range-reduced degree-5 minimax SIMD `exp(x)` on `Vec8` (`< 2e-6` relative error,
/// clamped to `[-88, 88]` so output never overflows to Inf or emits NaN).
inline fn fastExp8(x: Vec8) Vec8 {
    const lo: Vec8 = @splat(-88.0);
    const hi: Vec8 = @splat(88.0);
    const xc = @min(hi, @max(lo, x));
    const log2e: Vec8 = @splat(1.4426950408889634);
    const ln2_hi: Vec8 = @splat(0.693145751953125);
    const ln2_lo: Vec8 = @splat(1.428606765330187e-6);

    const n_f = @round(xc * log2e);
    const r = @mulAdd(Vec8, n_f, -ln2_lo, @mulAdd(Vec8, n_f, -ln2_hi, xc));

    // Degree-5 Taylor/minimax polynomial for exp(r) on [-ln2/2, ln2/2]
    const c5: Vec8 = @splat(1.0 / 120.0);
    const c4: Vec8 = @splat(1.0 / 24.0);
    const c3: Vec8 = @splat(1.0 / 6.0);
    const c2: Vec8 = @splat(0.5);
    const c1: Vec8 = @splat(1.0);
    var p = @mulAdd(Vec8, c5, r, c4);
    p = @mulAdd(Vec8, p, r, c3);
    p = @mulAdd(Vec8, p, r, c2);
    p = @mulAdd(Vec8, p, r, c1);
    p = @mulAdd(Vec8, p, r, c1);

    const n_i: @Vector(8, i32) = @intFromFloat(n_f);
    const exp_bits: @Vector(8, u32) = @bitCast((n_i +% @as(@Vector(8, i32), @splat(127))) << @splat(23));
    const scale: Vec8 = @bitCast(exp_bits);
    return p * scale;
}

inline fn sigmoid8(x: Vec8) Vec8 {
    const ones: Vec8 = @splat(1.0);
    return ones / (ones + fastExp8(-x));
}

inline fn silu8(x: Vec8) Vec8 {
    return x * sigmoid8(x);
}

inline fn silu(x: f32) f32 {
    return x / (1.0 + @exp(-x));
}

inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + @exp(-x));
}

inline fn bf16ToF32(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

inline fn bf16Vec4ToF32(v: @Vector(4, u16)) Vec4 {
    const u: @Vector(4, u32) = @as(@Vector(4, u32), v) << @splat(16);
    return @bitCast(u);
}

inline fn bf16Vec8ToF32(v: @Vector(8, u16)) Vec8 {
    const u: @Vector(8, u32) = @as(@Vector(8, u32), v) << @splat(16);
    return @bitCast(u);
}

inline fn dotSimd(a: [*]const f32, b: [*]const f32, n: usize) f32 {
    var acc0: Vec8 = @splat(0.0);
    var acc1: Vec8 = @splat(0.0);
    var i: usize = 0;
    while (i + 16 <= n) : (i += 16) {
        const a0: Vec8 = a[i..][0..8].*;
        const b0: Vec8 = b[i..][0..8].*;
        const a1: Vec8 = a[i + 8 ..][0..8].*;
        const b1: Vec8 = b[i + 8 ..][0..8].*;
        acc0 = @mulAdd(Vec8, a0, b0, acc0);
        acc1 = @mulAdd(Vec8, a1, b1, acc1);
    }
    var sum: f32 = @reduce(.Add, acc0 + acc1);
    while (i + 4 <= n) : (i += 4) {
        const a4: Vec4 = a[i..][0..4].*;
        const b4: Vec4 = b[i..][0..4].*;
        sum += @reduce(.Add, a4 * b4);
    }
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

inline fn axpySimd(dst: [*]f32, alpha: f32, src: [*]const f32, n: usize) void {
    const va: Vec8 = @splat(alpha);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const d: Vec8 = dst[i..][0..8].*;
        const s: Vec8 = src[i..][0..8].*;
        dst[i..][0..8].* = @mulAdd(Vec8, va, s, d);
    }
    while (i < n) : (i += 1) {
        dst[i] = @mulAdd(f32, alpha, src[i], dst[i]);
    }
}

inline fn scaleAddSimd(dst: [*]f32, alpha: f32, src: [*]const f32, n: usize) void {
    const va: Vec8 = @splat(alpha);
    var i: usize = 0;
    while (i + 8 <= n) : (i += 8) {
        const d: Vec8 = dst[i..][0..8].*;
        const s: Vec8 = src[i..][0..8].*;
        dst[i..][0..8].* = @mulAdd(Vec8, d, va, s);
    }
    while (i < n) : (i += 1) {
        dst[i] = @mulAdd(f32, dst[i], alpha, src[i]);
    }
}

inline fn ef2Erf(x: f32) f32 {
    const s: f32 = if (x < 0.0) -1.0 else 1.0;
    const a: f32 = @abs(x);
    const t: f32 = 1.0 / (1.0 + 0.3275911 * a);
    const poly = (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t);
    return s * (1.0 - poly * @exp(-a * a));
}

inline fn ef2Bf16Round(v: f32) f32 {
    const bits: u32 = @bitCast(v);
    const rounding: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @bitCast((bits +% rounding) & 0xFFFF0000);
}

// ============================================================================
// 1. High-Performance GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N]) (+ Y)
//    Supports F32, BF16, Q8 (G=32 / per-row), Q4 (G=32 affine)
// ============================================================================

fn applyBiasAccum(
    pool: *Pool,
    y: [*]f32,
    bias_opt: ?[*]const f32,
    m: usize,
    n: usize,
) void {
    const bias = bias_opt orelse return;
    if (m * n <= 32768) {
        for (0..m) |row| {
            const yr = y + row * n;
            var j: usize = 0;
            while (j + 8 <= n) : (j += 8) {
                const yv: Vec8 = yr[j..][0..8].*;
                const bv: Vec8 = bias[j..][0..8].*;
                yr[j..][0..8].* = yv + bv;
            }
            while (j < n) : (j += 1) yr[j] += bias[j];
        }
        return;
    }
    const Ctx = struct { y: [*]f32, bias: [*]const f32, n: usize };
    const ctx: Ctx = .{ .y = y, .bias = bias, .n = n };
    pool.parallelFor(m, @max(@as(usize, 1), 16384 / @max(@as(usize, 1), n)), &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |row| {
                const yr = c.y + row * c.n;
                var j: usize = 0;
                while (j + 8 <= c.n) : (j += 8) {
                    const yv: Vec8 = yr[j..][0..8].*;
                    const bv: Vec8 = c.bias[j..][0..8].*;
                    yr[j..][0..8].* = yv + bv;
                }
                while (j < c.n) : (j += 1) yr[j] += c.bias[j];
            }
        }
    }.run);
}

fn dequantRowsToF32(
    pool: *Pool,
    w: gpu.WeightBuf,
    n0: usize,
    bn: usize,
    k: usize,
    dst: [*]f32,
) void {
    const Ctx = struct { w: gpu.WeightBuf, n0: usize, k: usize, dst: [*]f32 };
    const ctx: Ctx = .{ .w = w, .n0 = n0, .k = k, .dst = dst };
    const Worker = struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const K = c.k;
            switch (c.w.kind) {
                .bf16 => {
                    const wb: [*]const u16 = @ptrCast(@alignCast(c.w.buf.ptr));
                    for (s..e) |rn| {
                        const gn = c.n0 + rn;
                        const src = wb + gn * K;
                        const out = c.dst + rn * K;
                        var kk: usize = 0;
                        while (kk + 8 <= K) : (kk += 8) {
                            const bv: @Vector(8, u16) = src[kk..][0..8].*;
                            out[kk..][0..8].* = bf16Vec8ToF32(bv);
                        }
                        while (kk < K) : (kk += 1) out[kk] = bf16ToF32(src[kk]);
                    }
                },
                .q8 => {
                    const wq: [*]const i8 = @ptrCast(c.w.buf.ptr);
                    const sc: [*]const f32 = @ptrCast(@alignCast(c.w.scales.?.ptr));
                    const ng: usize = c.w.n_groups;
                    for (s..e) |rn| {
                        const gn = c.n0 + rn;
                        const src = wq + gn * K;
                        const out = c.dst + rn * K;
                        if (ng == 1) {
                            const scale_v: Vec8 = @splat(sc[gn]);
                            var kk: usize = 0;
                            while (kk + 8 <= K) : (kk += 8) {
                                const qv: @Vector(8, i8) = src[kk..][0..8].*;
                                const fv: Vec8 = @floatFromInt(qv);
                                out[kk..][0..8].* = fv * scale_v;
                            }
                            while (kk < K) : (kk += 1) out[kk] = @as(f32, @floatFromInt(src[kk])) * sc[gn];
                        } else {
                            var g: usize = 0;
                            var kk: usize = 0;
                            while (kk < K) : ({
                                kk += 32;
                                g += 1;
                            }) {
                                const s_val = sc[gn * ng + g];
                                const scale_v: Vec8 = @splat(s_val);
                                const k_end: usize = @min(kk + 32, K);
                                var j = kk;
                                while (j + 8 <= k_end) : (j += 8) {
                                    const qv: @Vector(8, i8) = src[j..][0..8].*;
                                    const fv: Vec8 = @floatFromInt(qv);
                                    out[j..][0..8].* = fv * scale_v;
                                }
                                while (j < k_end) : (j += 1) out[j] = @as(f32, @floatFromInt(src[j])) * s_val;
                            }
                        }
                    }
                },
                .q4 => {
                    const wq: [*]const u8 = c.w.buf.ptr;
                    const sc: [*]const f16 = @ptrCast(@alignCast(c.w.scales.?.ptr));
                    const ng: usize = c.w.n_groups;
                    const mask_lo: @Vector(8, u8) = @splat(0x0F);
                    for (s..e) |rn| {
                        const gn = c.n0 + rn;
                        const src = wq + (gn * K) / 2;
                        const out = c.dst + rn * K;
                        var g: usize = 0;
                        var kk: usize = 0;
                        while (kk < K) : ({
                            kk += 32;
                            g += 1;
                        }) {
                            const s_val: f32 = @floatCast(sc[(gn * ng + g) * 2 + 0]);
                            const b_val: f32 = @floatCast(sc[(gn * ng + g) * 2 + 1]);
                            const sv: Vec8 = @splat(s_val);
                            const bv: Vec8 = @splat(b_val);
                            const k_end: usize = @min(kk + 32, K);
                            var j = kk;
                            while (j + 16 <= k_end) : (j += 16) {
                                const raw: @Vector(8, u8) = src[j >> 1 ..][0..8].*;
                                const lo: Vec8 = @floatFromInt(raw & mask_lo);
                                const hi: Vec8 = @floatFromInt(raw >> @splat(4));
                                const vlo = @mulAdd(Vec8, lo, sv, bv);
                                const vhi = @mulAdd(Vec8, hi, sv, bv);
                                const inter0 = @shuffle(f32, vlo, vhi, @Vector(8, i32){ 0, -1, 1, -2, 2, -3, 3, -4 });
                                const inter1 = @shuffle(f32, vlo, vhi, @Vector(8, i32){ 4, -5, 5, -6, 6, -7, 7, -8 });
                                out[j..][0..8].* = inter0;
                                out[j + 8 ..][0..8].* = inter1;
                            }
                            while (j + 2 <= k_end) : (j += 2) {
                                const byte = src[j >> 1];
                                out[j] = @as(f32, @floatFromInt(byte & 0x0F)) * s_val + b_val;
                                out[j + 1] = @as(f32, @floatFromInt(byte >> 4)) * s_val + b_val;
                            }
                            if (j < k_end) {
                                const byte = src[j >> 1];
                                out[j] = @as(f32, @floatFromInt(byte & 0x0F)) * s_val + b_val;
                            }
                        }
                    }
                },
                .f32 => unreachable,
            }
        }
    };
    if (bn * k <= 32768) {
        Worker.run(&ctx, 0, bn);
    } else {
        pool.parallelFor(bn, 4, &ctx, Worker.run);
    }
}

// Register-blocked 4x4 SIMD micro-kernel for F32: computes Y[m0..m0+mr, n0..n0+nr]
fn gemmTileF32(
    x: [*]const f32,
    w: [*]const f32,
    bias: ?[*]const f32,
    y: [*]f32,
    m0: usize,
    mr: usize,
    n0: usize,
    nr: usize,
    n_total: usize,
    k_total: usize,
    accumulate: bool,
) void {
    if (mr == 4 and nr == 4) {
        const x0 = x + (m0 + 0) * k_total;
        const x1 = x + (m0 + 1) * k_total;
        const x2 = x + (m0 + 2) * k_total;
        const x3 = x + (m0 + 3) * k_total;
        const w0 = w + (n0 + 0) * k_total;
        const w1 = w + (n0 + 1) * k_total;
        const w2 = w + (n0 + 2) * k_total;
        const w3 = w + (n0 + 3) * k_total;

        var c00: Vec4 = @splat(0.0);
        var c01: Vec4 = @splat(0.0);
        var c02: Vec4 = @splat(0.0);
        var c03: Vec4 = @splat(0.0);
        var c10: Vec4 = @splat(0.0);
        var c11: Vec4 = @splat(0.0);
        var c12: Vec4 = @splat(0.0);
        var c13: Vec4 = @splat(0.0);
        var c20: Vec4 = @splat(0.0);
        var c21: Vec4 = @splat(0.0);
        var c22: Vec4 = @splat(0.0);
        var c23: Vec4 = @splat(0.0);
        var c30: Vec4 = @splat(0.0);
        var c31: Vec4 = @splat(0.0);
        var c32: Vec4 = @splat(0.0);
        var c33: Vec4 = @splat(0.0);

        var k: usize = 0;
        while (k + 4 <= k_total) : (k += 4) {
            const vx0: Vec4 = x0[k..][0..4].*;
            const vx1: Vec4 = x1[k..][0..4].*;
            const vx2: Vec4 = x2[k..][0..4].*;
            const vx3: Vec4 = x3[k..][0..4].*;
            const vw0: Vec4 = w0[k..][0..4].*;
            c00 = @mulAdd(Vec4, vx0, vw0, c00);
            c10 = @mulAdd(Vec4, vx1, vw0, c10);
            c20 = @mulAdd(Vec4, vx2, vw0, c20);
            c30 = @mulAdd(Vec4, vx3, vw0, c30);
            const vw1: Vec4 = w1[k..][0..4].*;
            c01 = @mulAdd(Vec4, vx0, vw1, c01);
            c11 = @mulAdd(Vec4, vx1, vw1, c11);
            c21 = @mulAdd(Vec4, vx2, vw1, c21);
            c31 = @mulAdd(Vec4, vx3, vw1, c31);
            const vw2: Vec4 = w2[k..][0..4].*;
            c02 = @mulAdd(Vec4, vx0, vw2, c02);
            c12 = @mulAdd(Vec4, vx1, vw2, c12);
            c22 = @mulAdd(Vec4, vx2, vw2, c22);
            c32 = @mulAdd(Vec4, vx3, vw2, c32);
            const vw3: Vec4 = w3[k..][0..4].*;
            c03 = @mulAdd(Vec4, vx0, vw3, c03);
            c13 = @mulAdd(Vec4, vx1, vw3, c13);
            c23 = @mulAdd(Vec4, vx2, vw3, c23);
            c33 = @mulAdd(Vec4, vx3, vw3, c33);
        }
        var res = [4][4]f32{
            .{ @reduce(.Add, c00), @reduce(.Add, c01), @reduce(.Add, c02), @reduce(.Add, c03) },
            .{ @reduce(.Add, c10), @reduce(.Add, c11), @reduce(.Add, c12), @reduce(.Add, c13) },
            .{ @reduce(.Add, c20), @reduce(.Add, c21), @reduce(.Add, c22), @reduce(.Add, c23) },
            .{ @reduce(.Add, c30), @reduce(.Add, c31), @reduce(.Add, c32), @reduce(.Add, c33) },
        };
        while (k < k_total) : (k += 1) {
            const sx = [4]f32{ x0[k], x1[k], x2[k], x3[k] };
            const sw = [4]f32{ w0[k], w1[k], w2[k], w3[k] };
            inline for (0..4) |ri| {
                inline for (0..4) |rj| {
                    res[ri][rj] = @mulAdd(f32, sx[ri], sw[rj], res[ri][rj]);
                }
            }
        }
        inline for (0..4) |ri| {
            const yr = y + (m0 + ri) * n_total + n0;
            inline for (0..4) |rj| {
                var v = res[ri][rj];
                if (bias) |b| v += b[n0 + rj];
                if (accumulate) yr[rj] += v else yr[rj] = v;
            }
        }
        return;
    }

    for (0..mr) |ri| {
        const xr = x + (m0 + ri) * k_total;
        const yr = y + (m0 + ri) * n_total + n0;
        for (0..nr) |rj| {
            var v = dotSimd(xr, w + (n0 + rj) * k_total, k_total);
            if (bias) |b| v += b[n0 + rj];
            if (accumulate) yr[rj] += v else yr[rj] = v;
        }
    }
}

fn gemmTileBf16(
    x: [*]const f32,
    w: [*]const u16,
    bias: ?[*]const f32,
    y: [*]f32,
    m0: usize,
    mr: usize,
    n0: usize,
    nr: usize,
    n_total: usize,
    k_total: usize,
    accumulate: bool,
) void {
    if (mr == 4 and nr == 4) {
        const x0 = x + (m0 + 0) * k_total;
        const x1 = x + (m0 + 1) * k_total;
        const x2 = x + (m0 + 2) * k_total;
        const x3 = x + (m0 + 3) * k_total;
        const w0 = w + (n0 + 0) * k_total;
        const w1 = w + (n0 + 1) * k_total;
        const w2 = w + (n0 + 2) * k_total;
        const w3 = w + (n0 + 3) * k_total;

        var c00: Vec4 = @splat(0.0);
        var c01: Vec4 = @splat(0.0);
        var c02: Vec4 = @splat(0.0);
        var c03: Vec4 = @splat(0.0);
        var c10: Vec4 = @splat(0.0);
        var c11: Vec4 = @splat(0.0);
        var c12: Vec4 = @splat(0.0);
        var c13: Vec4 = @splat(0.0);
        var c20: Vec4 = @splat(0.0);
        var c21: Vec4 = @splat(0.0);
        var c22: Vec4 = @splat(0.0);
        var c23: Vec4 = @splat(0.0);
        var c30: Vec4 = @splat(0.0);
        var c31: Vec4 = @splat(0.0);
        var c32: Vec4 = @splat(0.0);
        var c33: Vec4 = @splat(0.0);

        var k: usize = 0;
        while (k + 4 <= k_total) : (k += 4) {
            const vx0: Vec4 = x0[k..][0..4].*;
            const vx1: Vec4 = x1[k..][0..4].*;
            const vx2: Vec4 = x2[k..][0..4].*;
            const vx3: Vec4 = x3[k..][0..4].*;
            const vw0 = bf16Vec4ToF32(w0[k..][0..4].*);
            c00 = @mulAdd(Vec4, vx0, vw0, c00);
            c10 = @mulAdd(Vec4, vx1, vw0, c10);
            c20 = @mulAdd(Vec4, vx2, vw0, c20);
            c30 = @mulAdd(Vec4, vx3, vw0, c30);
            const vw1 = bf16Vec4ToF32(w1[k..][0..4].*);
            c01 = @mulAdd(Vec4, vx0, vw1, c01);
            c11 = @mulAdd(Vec4, vx1, vw1, c11);
            c21 = @mulAdd(Vec4, vx2, vw1, c21);
            c31 = @mulAdd(Vec4, vx3, vw1, c31);
            const vw2 = bf16Vec4ToF32(w2[k..][0..4].*);
            c02 = @mulAdd(Vec4, vx0, vw2, c02);
            c12 = @mulAdd(Vec4, vx1, vw2, c12);
            c22 = @mulAdd(Vec4, vx2, vw2, c22);
            c32 = @mulAdd(Vec4, vx3, vw2, c32);
            const vw3 = bf16Vec4ToF32(w3[k..][0..4].*);
            c03 = @mulAdd(Vec4, vx0, vw3, c03);
            c13 = @mulAdd(Vec4, vx1, vw3, c13);
            c23 = @mulAdd(Vec4, vx2, vw3, c23);
            c33 = @mulAdd(Vec4, vx3, vw3, c33);
        }
        var res = [4][4]f32{
            .{ @reduce(.Add, c00), @reduce(.Add, c01), @reduce(.Add, c02), @reduce(.Add, c03) },
            .{ @reduce(.Add, c10), @reduce(.Add, c11), @reduce(.Add, c12), @reduce(.Add, c13) },
            .{ @reduce(.Add, c20), @reduce(.Add, c21), @reduce(.Add, c22), @reduce(.Add, c23) },
            .{ @reduce(.Add, c30), @reduce(.Add, c31), @reduce(.Add, c32), @reduce(.Add, c33) },
        };
        while (k < k_total) : (k += 1) {
            const sx = [4]f32{ x0[k], x1[k], x2[k], x3[k] };
            const sw = [4]f32{ bf16ToF32(w0[k]), bf16ToF32(w1[k]), bf16ToF32(w2[k]), bf16ToF32(w3[k]) };
            inline for (0..4) |ri| {
                inline for (0..4) |rj| {
                    res[ri][rj] = @mulAdd(f32, sx[ri], sw[rj], res[ri][rj]);
                }
            }
        }
        inline for (0..4) |ri| {
            const yr = y + (m0 + ri) * n_total + n0;
            inline for (0..4) |rj| {
                var v = res[ri][rj];
                if (bias) |b| v += b[n0 + rj];
                if (accumulate) yr[rj] += v else yr[rj] = v;
            }
        }
        return;
    }

    for (0..mr) |ri| {
        const xr = x + (m0 + ri) * k_total;
        const yr = y + (m0 + ri) * n_total + n0;
        for (0..nr) |rj| {
            const wr = w + (n0 + rj) * k_total;
            var acc: Vec8 = @splat(0.0);
            var k: usize = 0;
            while (k + 8 <= k_total) : (k += 8) {
                const vx: Vec8 = xr[k..][0..8].*;
                const vw = bf16Vec8ToF32(wr[k..][0..8].*);
                acc = @mulAdd(Vec8, vx, vw, acc);
            }
            var v: f32 = @reduce(.Add, acc);
            while (k < k_total) : (k += 1) v = @mulAdd(f32, xr[k], bf16ToF32(wr[k]), v);
            if (bias) |b| v += b[n0 + rj];
            if (accumulate) yr[rj] += v else yr[rj] = v;
        }
    }
}

fn gemmTileQ8(
    x: [*]const f32,
    w: [*]const i8,
    scales: [*]const f32,
    n_groups: usize,
    bias: ?[*]const f32,
    y: [*]f32,
    m0: usize,
    mr: usize,
    n0: usize,
    nr: usize,
    n_total: usize,
    k_total: usize,
    accumulate: bool,
) void {
    var acc: [4][4]f32 = std.mem.zeroes([4][4]f32);
    if (n_groups == 1) {
        // Per-row INT8: scale once at the end!
        var k: usize = 0;
        while (k + 8 <= k_total) : (k += 8) {
            for (0..mr) |ri| {
                const vx: Vec8 = (x + (m0 + ri) * k_total + k)[0..8].*;
                for (0..nr) |rj| {
                    const qv: @Vector(8, i8) = (w + (n0 + rj) * k_total + k)[0..8].*;
                    const vw: Vec8 = @floatFromInt(qv);
                    acc[ri][rj] += @reduce(.Add, vx * vw);
                }
            }
        }
        while (k < k_total) : (k += 1) {
            for (0..mr) |ri| {
                const xv = x[(m0 + ri) * k_total + k];
                for (0..nr) |rj| {
                    acc[ri][rj] = @mulAdd(f32, xv, @floatFromInt(w[(n0 + rj) * k_total + k]), acc[ri][rj]);
                }
            }
        }
        for (0..mr) |ri| {
            const yr = y + (m0 + ri) * n_total + n0;
            for (0..nr) |rj| {
                var v = acc[ri][rj] * scales[n0 + rj];
                if (bias) |b| v += b[n0 + rj];
                if (accumulate) yr[rj] += v else yr[rj] = v;
            }
        }
        return;
    }

    // Group-wise G=32 symmetric Q8: multiply by group scale ONCE per 32 elements!
    var g: usize = 0;
    var k0: usize = 0;
    while (k0 < k_total) : ({
        k0 += 32;
        g += 1;
    }) {
        const k_end: usize = @min(k0 + 32, k_total);
        if (k_end - k0 == 32 and mr == 4 and nr == 4) {
            const x0 = x + (m0 + 0) * k_total + k0;
            const x1 = x + (m0 + 1) * k_total + k0;
            const x2 = x + (m0 + 2) * k_total + k0;
            const x3 = x + (m0 + 3) * k_total + k0;
            inline for (0..4) |rj| {
                const wr = w + (n0 + rj) * k_total + k0;
                const sc = scales[(n0 + rj) * n_groups + g];
                var d0: Vec8 = @splat(0.0);
                var d1: Vec8 = @splat(0.0);
                var d2: Vec8 = @splat(0.0);
                var d3: Vec8 = @splat(0.0);
                inline for (0..4) |s| {
                    const off = s * 8;
                    const qv: @Vector(8, i8) = wr[off..][0..8].*;
                    const vw: Vec8 = @floatFromInt(qv);
                    d0 = @mulAdd(Vec8, x0[off..][0..8].*, vw, d0);
                    d1 = @mulAdd(Vec8, x1[off..][0..8].*, vw, d1);
                    d2 = @mulAdd(Vec8, x2[off..][0..8].*, vw, d2);
                    d3 = @mulAdd(Vec8, x3[off..][0..8].*, vw, d3);
                }
                acc[0][rj] = @mulAdd(f32, @reduce(.Add, d0), sc, acc[0][rj]);
                acc[1][rj] = @mulAdd(f32, @reduce(.Add, d1), sc, acc[1][rj]);
                acc[2][rj] = @mulAdd(f32, @reduce(.Add, d2), sc, acc[2][rj]);
                acc[3][rj] = @mulAdd(f32, @reduce(.Add, d3), sc, acc[3][rj]);
            }
        } else {
            for (0..mr) |ri| {
                const xr = x + (m0 + ri) * k_total;
                for (0..nr) |rj| {
                    const wr = w + (n0 + rj) * k_total;
                    var dot_v: Vec8 = @splat(0.0);
                    var k = k0;
                    while (k + 8 <= k_end) : (k += 8) {
                        const vx: Vec8 = xr[k..][0..8].*;
                        const qv: @Vector(8, i8) = wr[k..][0..8].*;
                        const vw: Vec8 = @floatFromInt(qv);
                        dot_v = @mulAdd(Vec8, vx, vw, dot_v);
                    }
                    var dot: f32 = @reduce(.Add, dot_v);
                    while (k < k_end) : (k += 1) dot = @mulAdd(f32, xr[k], @floatFromInt(wr[k]), dot);
                    acc[ri][rj] = @mulAdd(f32, dot, scales[(n0 + rj) * n_groups + g], acc[ri][rj]);
                }
            }
        }
    }
    for (0..mr) |ri| {
        const yr = y + (m0 + ri) * n_total + n0;
        for (0..nr) |rj| {
            var v = acc[ri][rj];
            if (bias) |b| v += b[n0 + rj];
            if (accumulate) yr[rj] += v else yr[rj] = v;
        }
    }
}

fn gemmTileQ4(
    x: [*]const f32,
    w: [*]const u8,
    scales: [*]const f16,
    n_groups: usize,
    bias: ?[*]const f32,
    y: [*]f32,
    m0: usize,
    mr: usize,
    n0: usize,
    nr: usize,
    n_total: usize,
    k_total: usize,
    accumulate: bool,
) void {
    // Algebraic identity per 32-element group:
    //   sum_k x[k] * (nib[k] * sc + bz) = sc * sum_k (x[k] * nib[k]) + bz * sum_k x[k]
    var acc: [4][4]f32 = std.mem.zeroes([4][4]f32);
    const half_k = k_total / 2;

    var g: usize = 0;
    var k0: usize = 0;
    while (k0 < k_total) : ({
        k0 += 32;
        g += 1;
    }) {
        const k_end: usize = @min(k0 + 32, k_total);
        var x_sum = [_]f32{ 0, 0, 0, 0 };
        for (0..mr) |ri| {
            const xr = x + (m0 + ri) * k_total;
            var sv: Vec8 = @splat(0.0);
            var k = k0;
            while (k + 8 <= k_end) : (k += 8) {
                sv += xr[k..][0..8].*;
            }
            var s: f32 = @reduce(.Add, sv);
            while (k < k_end) : (k += 1) s += xr[k];
            x_sum[ri] = s;
        }

        if (k_end - k0 == 32) {
            const b0 = k0 >> 1;
            for (0..nr) |rj| {
                const gn = n0 + rj;
                const wr = w + gn * half_k + b0;
                const sc: f32 = @floatCast(scales[(gn * n_groups + g) * 2 + 0]);
                const bz: f32 = @floatCast(scales[(gn * n_groups + g) * 2 + 1]);

                // Unpack 16 bytes -> 32 f32 nibbles in registers
                var nibs: [32]f32 = undefined;
                inline for (0..16) |bi| {
                    const byte = wr[bi];
                    nibs[bi * 2 + 0] = @floatFromInt(byte & 0x0F);
                    nibs[bi * 2 + 1] = @floatFromInt(byte >> 4);
                }
                const nw0: Vec8 = nibs[0..8].*;
                const nw1: Vec8 = nibs[8..16].*;
                const nw2: Vec8 = nibs[16..24].*;
                const nw3: Vec8 = nibs[24..32].*;
                for (0..mr) |ri| {
                    const xr = x + (m0 + ri) * k_total + k0;
                    var dv = @as(Vec8, xr[0..8].*) * nw0;
                    dv = @mulAdd(Vec8, xr[8..16].*, nw1, dv);
                    dv = @mulAdd(Vec8, xr[16..24].*, nw2, dv);
                    dv = @mulAdd(Vec8, xr[24..32].*, nw3, dv);
                    acc[ri][rj] += @reduce(.Add, dv) * sc + x_sum[ri] * bz;
                }
            }
        } else {
            for (0..nr) |rj| {
                const gn = n0 + rj;
                const wr = w + gn * half_k;
                const sc: f32 = @floatCast(scales[(gn * n_groups + g) * 2 + 0]);
                const bz: f32 = @floatCast(scales[(gn * n_groups + g) * 2 + 1]);
                for (0..mr) |ri| {
                    const xr = x + (m0 + ri) * k_total;
                    var dot: f32 = 0.0;
                    var k = k0;
                    while (k < k_end) : (k += 1) {
                        const byte = wr[k >> 1];
                        const nib: u8 = if ((k & 1) != 0) (byte >> 4) else (byte & 0x0F);
                        dot = @mulAdd(f32, xr[k], @floatFromInt(nib), dot);
                    }
                    acc[ri][rj] += dot * sc + x_sum[ri] * bz;
                }
            }
        }
    }

    for (0..mr) |ri| {
        const yr = y + (m0 + ri) * n_total + n0;
        for (0..nr) |rj| {
            var v = acc[ri][rj];
            if (bias) |b| v += b[n0 + rj];
            if (accumulate) yr[rj] += v else yr[rj] = v;
        }
    }
}

pub fn gemmNT(
    pool: *Pool,
    x_buf: metal.Buffer,
    w: gpu.WeightBuf,
    bias_buf: ?metal.Buffer,
    y_buf: metal.Buffer,
    m_u32: u32,
    n_u32: u32,
    k_u32: u32,
    accumulate: bool,
) void {
    const M: usize = m_u32;
    const N: usize = n_u32;
    const K: usize = k_u32;
    if (M == 0 or N == 0) return;

    const x: [*]const f32 = @ptrCast(@alignCast(x_buf.ptr));
    const y: [*]f32 = @ptrCast(@alignCast(y_buf.ptr));
    const bias_ptr: ?[*]const f32 = if (bias_buf) |b| @ptrCast(@alignCast(b.ptr)) else null;

    if (K == 0) {
        for (0..M) |mi| {
            const yr = y + mi * N;
            for (0..N) |ni| {
                const bv: f32 = if (bias_ptr) |bp| bp[ni] else 0.0;
                if (accumulate) yr[ni] += bv else yr[ni] = bv;
            }
        }
        return;
    }

    // Fast path on macOS Apple Silicon: Accelerate AMX (`cblas_sgemm`)
    if (comptime builtin.os.tag == .macos) {
        if (pool.use_accelerate) {
            if (getAccelerateSgemm()) |sgemm| {
                const ops = M * N * K;
                if (w.kind == .f32 and ops >= 32768) {
                    const wf: [*]const f32 = @ptrCast(@alignCast(w.buf.ptr));
                    sgemm(
                        CBLAS_ROW_MAJOR,
                        CBLAS_NO_TRANS,
                        CBLAS_TRANS,
                        @intCast(M),
                        @intCast(N),
                        @intCast(K),
                        1.0,
                        x,
                        @intCast(K),
                        wf,
                        @intCast(K),
                        if (accumulate) 1.0 else 0.0,
                        y,
                        @intCast(N),
                    );
                    applyBiasAccum(pool, y, bias_ptr, M, N);
                    return;
                } else if (w.kind != .f32 and M >= 16 and ops >= 131072) {
                    // Strip-dequantize BN rows of BF16/Q8/Q4 weights in parallel -> AMX sgemm!
                    // 8 MiB staging buffer allows most matrices to execute in a single sgemm call.
                    const bn_max: usize = @min(N, @max(@as(usize, 256), (2 * 1024 * 1024) / @max(@as(usize, 1), K)));
                    if (pool.ensureDequantBuf(bn_max * K)) |w_tmp| {
                        var n0: usize = 0;
                        while (n0 < N) : (n0 += bn_max) {
                            const bn: usize = @min(bn_max, N - n0);
                            dequantRowsToF32(pool, w, n0, bn, K, w_tmp.ptr);
                            sgemm(
                                CBLAS_ROW_MAJOR,
                                CBLAS_NO_TRANS,
                                CBLAS_TRANS,
                                @intCast(M),
                                @intCast(bn),
                                @intCast(K),
                                1.0,
                                x,
                                @intCast(K),
                                w_tmp.ptr,
                                @intCast(K),
                                if (accumulate) 1.0 else 0.0,
                                y + n0,
                                @intCast(N),
                            );
                        }
                        applyBiasAccum(pool, y, bias_ptr, M, N);
                        return;
                    }
                }
            }
        }
    }

    // Pure-Zig multi-threaded register-blocked SIMD GEMM (macOS + Linux x86_64/aarch64)
    const n_tiles_m = (M + 3) / 4;
    const n_tiles_n = (N + 3) / 4;
    const total_tiles = n_tiles_m * n_tiles_n;

    // Choose whether to split over (m_tile, n_tile) grid or rows/cols for best cache locality
    const Ctx = struct {
        x: [*]const f32,
        w: gpu.WeightBuf,
        bias: ?[*]const f32,
        y: [*]f32,
        M: usize,
        N: usize,
        K: usize,
        n_tiles_n: usize,
        accumulate: bool,
    };
    const ctx: Ctx = .{
        .x = x,
        .w = w,
        .bias = bias_ptr,
        .y = y,
        .M = M,
        .N = N,
        .K = K,
        .n_tiles_n = n_tiles_n,
        .accumulate = accumulate,
    };

    // Group 4x4 micro-tiles into coarse work units so each thread gets ~32k+ FMAs
    const tile_ops = 16 * K;
    const grain: usize = @max(@as(usize, 1), 32768 / @max(@as(usize, 1), tile_ops));
    pool.parallelFor(total_tiles, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |tidx| {
                const tm = tidx / c.n_tiles_n;
                const tn = tidx % c.n_tiles_n;
                const m0 = tm * 4;
                const n0 = tn * 4;
                const mr: usize = @min(@as(usize, 4), c.M - m0);
                const nr: usize = @min(@as(usize, 4), c.N - n0);
                switch (c.w.kind) {
                    .f32 => gemmTileF32(c.x, @ptrCast(@alignCast(c.w.buf.ptr)), c.bias, c.y, m0, mr, n0, nr, c.N, c.K, c.accumulate),
                    .bf16 => gemmTileBf16(c.x, @ptrCast(@alignCast(c.w.buf.ptr)), c.bias, c.y, m0, mr, n0, nr, c.N, c.K, c.accumulate),
                    .q8 => gemmTileQ8(c.x, @ptrCast(c.w.buf.ptr), @ptrCast(@alignCast(c.w.scales.?.ptr)), c.w.n_groups, c.bias, c.y, m0, mr, n0, nr, c.N, c.K, c.accumulate),
                    .q4 => gemmTileQ4(c.x, c.w.buf.ptr, @ptrCast(@alignCast(c.w.scales.?.ptr)), c.w.n_groups, c.bias, c.y, m0, mr, n0, nr, c.N, c.K, c.accumulate),
                }
            }
        }
    }.run);
}

// ============================================================================
// 2. Normalization: LayerNorm, RMSNorm, ModulateLN
// ============================================================================

pub fn layerNorm(
    pool: *Pool,
    x_buf: metal.Buffer,
    w_buf: ?metal.Buffer,
    b_buf: ?metal.Buffer,
    y_buf: metal.Buffer,
    rows: u32,
    dim: u32,
    eps: f32,
) void {
    const Ctx = struct {
        x: [*]const f32,
        w: ?[*]const f32,
        b: ?[*]const f32,
        y: [*]f32,
        dim: usize,
        eps: f32,
    };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .w = if (w_buf) |wb| @ptrCast(@alignCast(wb.ptr)) else null,
        .b = if (b_buf) |bb| @ptrCast(@alignCast(bb.ptr)) else null,
        .y = @ptrCast(@alignCast(y_buf.ptr)),
        .dim = dim,
        .eps = eps,
    };
    const grain: usize = @max(@as(usize, 1), 8192 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(d));
            for (s..e) |r| {
                const xr = c.x + r * d;
                const yr = c.y + r * d;
                var sv: Vec8 = @splat(0.0);
                var i: usize = 0;
                while (i + 8 <= d) : (i += 8) sv += xr[i..][0..8].*;
                var sum: f32 = @reduce(.Add, sv);
                while (i < d) : (i += 1) sum += xr[i];
                const mean = sum * inv_d;

                const vm: Vec8 = @splat(mean);
                var vv: Vec8 = @splat(0.0);
                i = 0;
                while (i + 8 <= d) : (i += 8) {
                    const diff = @as(Vec8, xr[i..][0..8].*) - vm;
                    vv = @mulAdd(Vec8, diff, diff, vv);
                }
                var vsum: f32 = @reduce(.Add, vv);
                while (i < d) : (i += 1) {
                    const diff = xr[i] - mean;
                    vsum += diff * diff;
                }
                const inv_std: f32 = 1.0 / @sqrt(vsum * inv_d + c.eps);
                const vi: Vec8 = @splat(inv_std);
                i = 0;
                while (i + 8 <= d) : (i += 8) {
                    var out = (@as(Vec8, xr[i..][0..8].*) - vm) * vi;
                    if (c.w) |wp| out *= wp[i..][0..8].*;
                    if (c.b) |bp| out += bp[i..][0..8].*;
                    yr[i..][0..8].* = out;
                }
                while (i < d) : (i += 1) {
                    var v = (xr[i] - mean) * inv_std;
                    if (c.w) |wp| v *= wp[i];
                    if (c.b) |bp| v += bp[i];
                    yr[i] = v;
                }
            }
        }
    }.run);
}

pub fn rmsNorm(
    pool: *Pool,
    x_buf: metal.Buffer,
    w_buf: ?metal.Buffer,
    y_buf: metal.Buffer,
    rows: u32,
    dim: u32,
    eps: f32,
    eps_outside_sqrt: bool,
) void {
    const Ctx = struct {
        x: [*]const f32,
        w: ?[*]const f32,
        y: [*]f32,
        dim: usize,
        eps: f32,
        eps_out: bool,
    };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .w = if (w_buf) |wb| @ptrCast(@alignCast(wb.ptr)) else null,
        .y = @ptrCast(@alignCast(y_buf.ptr)),
        .dim = dim,
        .eps = eps,
        .eps_out = eps_outside_sqrt,
    };
    const grain: usize = @max(@as(usize, 1), 8192 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            const fd: f32 = @floatFromInt(d);
            const inv_sqrt_d: f32 = 1.0 / @sqrt(fd);
            for (s..e) |r| {
                const xr = c.x + r * d;
                const yr = c.y + r * d;
                var sqv: Vec8 = @splat(0.0);
                var i: usize = 0;
                while (i + 8 <= d) : (i += 8) {
                    const xv: Vec8 = xr[i..][0..8].*;
                    sqv = @mulAdd(Vec8, xv, xv, sqv);
                }
                var sq: f32 = @reduce(.Add, sqv);
                while (i < d) : (i += 1) sq += xr[i] * xr[i];
                const inv_rms: f32 = if (c.eps_out)
                    1.0 / (@sqrt(sq) * inv_sqrt_d + c.eps)
                else
                    1.0 / @sqrt(sq / fd + c.eps);
                const vi: Vec8 = @splat(inv_rms);
                i = 0;
                while (i + 8 <= d) : (i += 8) {
                    var out = @as(Vec8, xr[i..][0..8].*) * vi;
                    if (c.w) |wp| out *= wp[i..][0..8].*;
                    yr[i..][0..8].* = out;
                }
                while (i < d) : (i += 1) {
                    var v = xr[i] * inv_rms;
                    if (c.w) |wp| v *= wp[i];
                    yr[i] = v;
                }
            }
        }
    }.run);
}

pub fn modulateLN(
    pool: *Pool,
    x_buf: metal.Buffer,
    mod_buf: metal.Buffer,
    y_buf: metal.Buffer,
    rows: u32,
    dim: u32,
    eps: f32,
    shift_off: u32,
    scale_off: u32,
) void {
    const mod_p: [*]const f32 = @ptrCast(@alignCast(mod_buf.ptr));
    const Ctx = struct {
        x: [*]const f32,
        shift: [*]const f32,
        scale: [*]const f32,
        y: [*]f32,
        dim: usize,
        eps: f32,
    };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .shift = mod_p + shift_off,
        .scale = mod_p + scale_off,
        .y = @ptrCast(@alignCast(y_buf.ptr)),
        .dim = dim,
        .eps = eps,
    };
    const grain: usize = @max(@as(usize, 1), 8192 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(d));
            const ones: Vec8 = @splat(1.0);
            for (s..e) |r| {
                const xr = c.x + r * d;
                const yr = c.y + r * d;
                var sv: Vec8 = @splat(0.0);
                var i: usize = 0;
                while (i + 8 <= d) : (i += 8) sv += xr[i..][0..8].*;
                var sum: f32 = @reduce(.Add, sv);
                while (i < d) : (i += 1) sum += xr[i];
                const mean = sum * inv_d;

                const vm: Vec8 = @splat(mean);
                var vv: Vec8 = @splat(0.0);
                i = 0;
                while (i + 8 <= d) : (i += 8) {
                    const diff = @as(Vec8, xr[i..][0..8].*) - vm;
                    vv = @mulAdd(Vec8, diff, diff, vv);
                }
                var vsum: f32 = @reduce(.Add, vv);
                while (i < d) : (i += 1) {
                    const diff = xr[i] - mean;
                    vsum += diff * diff;
                }
                const inv_std: f32 = 1.0 / @sqrt(vsum * inv_d + c.eps);
                const vi: Vec8 = @splat(inv_std);
                i = 0;
                while (i + 8 <= d) : (i += 8) {
                    const norm = (@as(Vec8, xr[i..][0..8].*) - vm) * vi;
                    const sc: Vec8 = c.scale[i..][0..8].*;
                    const sh: Vec8 = c.shift[i..][0..8].*;
                    yr[i..][0..8].* = @mulAdd(Vec8, norm, ones + sc, sh);
                }
                while (i < d) : (i += 1) {
                    const norm = (xr[i] - mean) * inv_std;
                    yr[i] = norm * (1.0 + c.scale[i]) + c.shift[i];
                }
            }
        }
    }.run);
}

// ============================================================================
// 3. Elementwise Activations & Residual Ops
// ============================================================================

pub fn siluInplace(pool: *Pool, x_buf: metal.Buffer, n: u32) void {
    const Ctx = struct { x: [*]f32 };
    const ctx: Ctx = .{ .x = @ptrCast(@alignCast(x_buf.ptr)) };
    pool.parallelFor(n, 16384, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            var i = s;
            while (i + 8 <= e) : (i += 8) {
                const v: Vec8 = c.x[i..][0..8].*;
                c.x[i..][0..8].* = silu8(v);
            }
            while (i < e) : (i += 1) c.x[i] = silu(c.x[i]);
        }
    }.run);
}

pub fn siluMul(pool: *Pool, a_buf: metal.Buffer, b_buf: metal.Buffer, o_buf: metal.Buffer, n: u32) void {
    const Ctx = struct { a: [*]const f32, b: [*]const f32, o: [*]f32 };
    const ctx: Ctx = .{
        .a = @ptrCast(@alignCast(a_buf.ptr)),
        .b = @ptrCast(@alignCast(b_buf.ptr)),
        .o = @ptrCast(@alignCast(o_buf.ptr)),
    };
    pool.parallelFor(n, 16384, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            var i = s;
            while (i + 8 <= e) : (i += 8) {
                const av: Vec8 = c.a[i..][0..8].*;
                const bv: Vec8 = c.b[i..][0..8].*;
                c.o[i..][0..8].* = silu8(av) * bv;
            }
            while (i < e) : (i += 1) c.o[i] = silu(c.a[i]) * c.b[i];
        }
    }.run);
}

pub fn swigluSplit(pool: *Pool, x_buf: metal.Buffer, o_buf: metal.Buffer, rows: u32, half_dim: u32) void {
    const Ctx = struct { x: [*]const f32, o: [*]f32, h: usize };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .o = @ptrCast(@alignCast(o_buf.ptr)),
        .h = half_dim,
    };
    const grain: usize = @max(@as(usize, 1), 16384 / @max(@as(usize, 1), @as(usize, half_dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const h = c.h;
            for (s..e) |r| {
                const xr = c.x + r * (2 * h);
                const orow = c.o + r * h;
                var j: usize = 0;
                while (j + 8 <= h) : (j += 8) {
                    const av: Vec8 = xr[j..][0..8].*;
                    const bv: Vec8 = xr[h + j ..][0..8].*;
                    orow[j..][0..8].* = silu8(av) * bv;
                }
                while (j < h) : (j += 1) orow[j] = silu(xr[j]) * xr[h + j];
            }
        }
    }.run);
}

pub fn gatedAdd(pool: *Pool, x_buf: metal.Buffer, y_buf: metal.Buffer, mod_buf: metal.Buffer, rows: u32, dim: u32, gate_off: u32) void {
    const mod_p: [*]const f32 = @ptrCast(@alignCast(mod_buf.ptr));
    const Ctx = struct { x: [*]f32, y: [*]const f32, gate: [*]const f32, dim: usize };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .y = @ptrCast(@alignCast(y_buf.ptr)),
        .gate = mod_p + gate_off,
        .dim = dim,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            for (s..e) |r| {
                const xr = c.x + r * d;
                const yr = c.y + r * d;
                var i: usize = 0;
                while (i + 8 <= d) : (i += 8) {
                    const xv: Vec8 = xr[i..][0..8].*;
                    const yv: Vec8 = yr[i..][0..8].*;
                    const gv: Vec8 = c.gate[i..][0..8].*;
                    xr[i..][0..8].* = @mulAdd(Vec8, gv, yv, xv);
                }
                while (i < d) : (i += 1) xr[i] += c.gate[i] * yr[i];
            }
        }
    }.run);
}

pub fn addScaled(pool: *Pool, x_buf: metal.Buffer, y_buf: metal.Buffer, n: u32, alpha: f32) void {
    const Ctx = struct { x: [*]f32, y: [*]const f32, alpha: f32 };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .y = @ptrCast(@alignCast(y_buf.ptr)),
        .alpha = alpha,
    };
    pool.parallelFor(n, 8192, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            axpySimd(c.x + s, c.alpha, c.y + s, e - s);
        }
    }.run);
}

pub fn clipInplace(pool: *Pool, x_buf: metal.Buffer, n: u32, limit: f32) void {
    const Ctx = struct { x: [*]f32, limit: f32 };
    const ctx: Ctx = .{ .x = @ptrCast(@alignCast(x_buf.ptr)), .limit = limit };
    pool.parallelFor(n, 8192, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const lo: Vec8 = @splat(-c.limit);
            const hi: Vec8 = @splat(c.limit);
            var i = s;
            while (i + 8 <= e) : (i += 8) {
                const v: Vec8 = c.x[i..][0..8].*;
                c.x[i..][0..8].* = @min(hi, @max(lo, v));
            }
            while (i < e) : (i += 1) c.x[i] = std.math.clamp(c.x[i], -c.limit, c.limit);
        }
    }.run);
}

pub fn sigmoidMul(pool: *Pool, gate_buf: metal.Buffer, val_buf: metal.Buffer, out_buf: metal.Buffer, n: u32) void {
    const Ctx = struct { g: [*]const f32, v: [*]const f32, o: [*]f32 };
    const ctx: Ctx = .{
        .g = @ptrCast(@alignCast(gate_buf.ptr)),
        .v = @ptrCast(@alignCast(val_buf.ptr)),
        .o = @ptrCast(@alignCast(out_buf.ptr)),
    };
    pool.parallelFor(n, 16384, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            var i = s;
            while (i + 8 <= e) : (i += 8) {
                const gv: Vec8 = c.g[i..][0..8].*;
                const vv: Vec8 = c.v[i..][0..8].*;
                c.o[i..][0..8].* = sigmoid8(gv) * vv;
            }
            while (i < e) : (i += 1) c.o[i] = sigmoid(c.g[i]) * c.v[i];
        }
    }.run);
}

pub fn sigmoidMulAdd(pool: *Pool, dst_buf: metal.Buffer, gate_buf: metal.Buffer, val_buf: metal.Buffer, n: u32) void {
    const Ctx = struct { d: [*]f32, g: [*]const f32, v: [*]const f32 };
    const ctx: Ctx = .{
        .d = @ptrCast(@alignCast(dst_buf.ptr)),
        .g = @ptrCast(@alignCast(gate_buf.ptr)),
        .v = @ptrCast(@alignCast(val_buf.ptr)),
    };
    pool.parallelFor(n, 16384, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            var i = s;
            while (i + 8 <= e) : (i += 8) {
                const dv: Vec8 = c.d[i..][0..8].*;
                const gv: Vec8 = c.g[i..][0..8].*;
                const vv: Vec8 = c.v[i..][0..8].*;
                c.d[i..][0..8].* = @mulAdd(Vec8, sigmoid8(gv), vv, dv);
            }
            while (i < e) : (i += 1) c.d[i] += sigmoid(c.g[i]) * c.v[i];
        }
    }.run);
}

pub fn sigmoidFma(pool: *Pool, scale_buf: metal.Buffer, a_norm_buf: metal.Buffer, bias_buf: metal.Buffer, out_buf: metal.Buffer, n: u32) void {
    const Ctx = struct { sc: [*]const f32, an: [*]const f32, b: [*]const f32, o: [*]f32 };
    const ctx: Ctx = .{
        .sc = @ptrCast(@alignCast(scale_buf.ptr)),
        .an = @ptrCast(@alignCast(a_norm_buf.ptr)),
        .b = @ptrCast(@alignCast(bias_buf.ptr)),
        .o = @ptrCast(@alignCast(out_buf.ptr)),
    };
    pool.parallelFor(n, 16384, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            var i = s;
            while (i + 8 <= e) : (i += 8) {
                const scv: Vec8 = c.sc[i..][0..8].*;
                const anv: Vec8 = c.an[i..][0..8].*;
                const bv: Vec8 = c.b[i..][0..8].*;
                c.o[i..][0..8].* = @mulAdd(Vec8, sigmoid8(scv), anv, bv);
            }
            while (i < e) : (i += 1) c.o[i] = sigmoid(c.sc[i]) * c.an[i] + c.b[i];
        }
    }.run);
}

pub fn swigluBoltzMul(pool: *Pool, swish_in_buf: metal.Buffer, ab_buf: metal.Buffer, out_buf: metal.Buffer, rows: u32, half_dim: u32) void {
    const Ctx = struct { sw: [*]const f32, ab: [*]const f32, o: [*]f32, h: usize };
    const ctx: Ctx = .{
        .sw = @ptrCast(@alignCast(swish_in_buf.ptr)),
        .ab = @ptrCast(@alignCast(ab_buf.ptr)),
        .o = @ptrCast(@alignCast(out_buf.ptr)),
        .h = half_dim,
    };
    const grain: usize = @max(@as(usize, 1), 16384 / @max(@as(usize, 1), @as(usize, half_dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const h = c.h;
            for (s..e) |r| {
                const sr = c.sw + r * (2 * h);
                const abr = c.ab + r * h;
                const orow = c.o + r * h;
                var j: usize = 0;
                while (j + 8 <= h) : (j += 8) {
                    const s1: Vec8 = sr[h + j ..][0..8].*;
                    const s0: Vec8 = sr[j..][0..8].*;
                    const av: Vec8 = abr[j..][0..8].*;
                    orow[j..][0..8].* = silu8(s1) * s0 * av;
                }
                while (j < h) : (j += 1) orow[j] = silu(sr[h + j]) * sr[j] * abr[j];
            }
        }
    }.run);
}

pub fn reluInplace(pool: *Pool, x_buf: metal.Buffer, n: u32) void {
    const Ctx = struct { x: [*]f32 };
    const ctx: Ctx = .{ .x = @ptrCast(@alignCast(x_buf.ptr)) };
    pool.parallelFor(n, 8192, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const z: Vec8 = @splat(0.0);
            var i = s;
            while (i + 8 <= e) : (i += 8) {
                const v: Vec8 = c.x[i..][0..8].*;
                c.x[i..][0..8].* = @max(z, v);
            }
            while (i < e) : (i += 1) c.x[i] = @max(0.0, c.x[i]);
        }
    }.run);
}

pub fn geluInplace(pool: *Pool, x_buf: metal.Buffer, n: u32) void {
    const Ctx = struct { x: [*]f32 };
    const ctx: Ctx = .{ .x = @ptrCast(@alignCast(x_buf.ptr)) };
    pool.parallelFor(n, 4096, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |i| {
                const v = c.x[i];
                c.x[i] = 0.5 * v * (1.0 + ef2Erf(v * 0.7071067811865475));
            }
        }
    }.run);
}

// ============================================================================
// 4. Rotary Position Embeddings & QKV Split
// ============================================================================

pub fn rope1D(pool: *Pool, x_buf: metal.Buffer, cos_buf: metal.Buffer, sin_buf: metal.Buffer, L: u32, H: u32, D: u32) void {
    const Ctx = struct { x: [*]f32, cos: [*]const f32, sin: [*]const f32, H: usize, D: usize };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .cos = @ptrCast(@alignCast(cos_buf.ptr)),
        .sin = @ptrCast(@alignCast(sin_buf.ptr)),
        .H = H,
        .D = D,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, H) * D));
    pool.parallelFor(L, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const half_d = c.D / 2;
            for (s..e) |l| {
                const cos_r = c.cos + l * c.D;
                const sin_r = c.sin + l * c.D;
                for (0..c.H) |h| {
                    const base = c.x + (l * c.H + h) * c.D;
                    var j: usize = 0;
                    while (j + 8 <= half_d) : (j += 8) {
                        const x1: Vec8 = base[j..][0..8].*;
                        const x2: Vec8 = base[half_d + j ..][0..8].*;
                        const c1: Vec8 = cos_r[j..][0..8].*;
                        const s1: Vec8 = sin_r[j..][0..8].*;
                        const c2: Vec8 = cos_r[half_d + j ..][0..8].*;
                        const s2: Vec8 = sin_r[half_d + j ..][0..8].*;
                        base[j..][0..8].* = x1 * c1 - x2 * s1;
                        base[half_d + j ..][0..8].* = x2 * c2 + x1 * s2;
                    }
                    while (j < half_d) : (j += 1) {
                        const x1 = base[j];
                        const x2 = base[half_d + j];
                        base[j] = x1 * cos_r[j] - x2 * sin_r[j];
                        base[half_d + j] = x2 * cos_r[half_d + j] + x1 * sin_r[half_d + j];
                    }
                }
            }
        }
    }.run);
}

pub fn ropeND(pool: *Pool, x_buf: metal.Buffer, cos_buf: metal.Buffer, sin_buf: metal.Buffer, L: u32, H: u32, D: u32) void {
    const Ctx = struct { x: [*]f32, cos: [*]const f32, sin: [*]const f32, H: usize, D: usize };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .cos = @ptrCast(@alignCast(cos_buf.ptr)),
        .sin = @ptrCast(@alignCast(sin_buf.ptr)),
        .H = H,
        .D = D,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, H) * D));
    pool.parallelFor(L, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const half_d = c.D / 2;
            const stride = c.H * c.D;
            for (s..e) |l| {
                const cos_r = c.cos + l * half_d;
                const sin_r = c.sin + l * half_d;
                for (0..c.H) |h| {
                    const base = c.x + l * stride + h * c.D;
                    for (0..half_d) |p| {
                        const even = base[p * 2];
                        const odd = base[p * 2 + 1];
                        const cv = cos_r[p];
                        const sv = sin_r[p];
                        base[p * 2] = even * cv - odd * sv;
                        base[p * 2 + 1] = even * sv + odd * cv;
                    }
                }
            }
        }
    }.run);
}

pub fn splitQkv(pool: *Pool, qkv_buf: metal.Buffer, q_buf: metal.Buffer, k_buf: metal.Buffer, v_buf: metal.Buffer, L: u32, C: u32) void {
    const Ctx = struct { qkv: [*]const f32, q: [*]f32, k: [*]f32, v: [*]f32, C: usize };
    const ctx: Ctx = .{
        .qkv = @ptrCast(@alignCast(qkv_buf.ptr)),
        .q = @ptrCast(@alignCast(q_buf.ptr)),
        .k = @ptrCast(@alignCast(k_buf.ptr)),
        .v = @ptrCast(@alignCast(v_buf.ptr)),
        .C = C,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, C)));
    pool.parallelFor(L, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const cc = c.C;
            for (s..e) |l| {
                const src = c.qkv + l * (3 * cc);
                @memcpy((c.q + l * cc)[0..cc], src[0..cc]);
                @memcpy((c.k + l * cc)[0..cc], src[cc .. 2 * cc]);
                @memcpy((c.v + l * cc)[0..cc], src[2 * cc .. 3 * cc]);
            }
        }
    }.run);
}

// ============================================================================
// 5. Online-Softmax SDPA (Global + Block-Local + Mask Modes + GQA)
// ============================================================================

pub fn sdpaEx(
    pool: *Pool,
    q_buf: metal.Buffer,
    k_buf: metal.Buffer,
    v_buf: metal.Buffer,
    mask_mode: gpu.SdpaMaskMode,
    mask_buf: ?metal.Buffer,
    o_buf: metal.Buffer,
    L: u32,
    H_q: u32,
    H_kv: u32,
    D: u32,
    n_queries: u32,
    n_keys: u32,
) void {
    const Ctx = struct {
        q: [*]const f32,
        k: [*]const f32,
        v: [*]const f32,
        mask: ?[*]const u8,
        o: [*]f32,
        L: usize,
        H_q: usize,
        H_kv: usize,
        D: usize,
        scale: f32,
        mask_mode: gpu.SdpaMaskMode,
        n_queries: u32,
        n_keys: u32,
    };
    const ctx: Ctx = .{
        .q = @ptrCast(@alignCast(q_buf.ptr)),
        .k = @ptrCast(@alignCast(k_buf.ptr)),
        .v = @ptrCast(@alignCast(v_buf.ptr)),
        .mask = if (mask_buf) |m| m.ptr else null,
        .o = @ptrCast(@alignCast(o_buf.ptr)),
        .L = L,
        .H_q = H_q,
        .H_kv = H_kv,
        .D = D,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
        .mask_mode = mask_mode,
        .n_queries = n_queries,
        .n_keys = n_keys,
    };
    const total = @as(usize, L) * H_q;
    pool.parallelFor(total, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const L_u = c.L;
            const Hq = c.H_q;
            const Hkv = c.H_kv;
            const D_u = c.D;
            const ratio = Hq / Hkv;
            const seq_ids: ?[*]const u32 = if (c.mask) |m| @ptrCast(@alignCast(m)) else null;
            const attn_bias: ?[*]const f32 = if (c.mask) |m| @ptrCast(@alignCast(m)) else null;

            var acc_buf: [256]f32 = undefined;
            if (D_u > acc_buf.len) return;
            const acc = acc_buf[0..D_u];

            for (s..e) |idx| {
                const l = idx / Hq;
                const h = idx % Hq;
                const h_kv = h / ratio;
                const q_ptr = c.q + (l * Hq + h) * D_u;
                const o_ptr = c.o + (l * Hq + h) * D_u;

                var k_lo: usize = 0;
                var k_hi: usize = L_u;
                if (c.n_queries > 0 and c.n_keys >= c.n_queries) {
                    const block_start: i64 = @intCast((l / c.n_queries) * c.n_queries);
                    const off_lo: i64 = @intCast((c.n_keys - c.n_queries) / 2);
                    const off_hi: i64 = @intCast((c.n_queries + c.n_keys) / 2);
                    k_lo = @intCast(@max(@as(i64, 0), block_start - off_lo));
                    k_hi = @intCast(@min(@as(i64, @intCast(L_u)), block_start + off_hi));
                }

                const q_sid: u32 = if (c.mask_mode == .seq_within or c.mask_mode == .seq_causal) seq_ids.?[l] else 0;
                @memset(acc, 0.0);
                var m_i: f32 = -std.math.inf(f32);
                var l_i: f32 = 0.0;

                for (k_lo..k_hi) |k| {
                    switch (c.mask_mode) {
                        .none, .f32_bias => {},
                        .u8_matrix => if (c.mask.?[l * L_u + k] == 0) continue,
                        .seq_within => if (seq_ids.?[k] != q_sid) continue,
                        .seq_causal => if (seq_ids.?[k] > q_sid) continue,
                    }
                    const kv_off = (k * Hkv + h_kv) * D_u;
                    var score = dotSimd(q_ptr, c.k + kv_off, D_u) * c.scale;
                    if (c.mask_mode == .f32_bias) {
                        score += attn_bias.?[(l * L_u + k) * Hq + h];
                    }
                    const v_ptr = c.v + kv_off;
                    if (score > m_i) {
                        const alpha: f32 = if (m_i == -std.math.inf(f32)) 0.0 else @exp(m_i - score);
                        l_i = l_i * alpha + 1.0;
                        scaleAddSimd(acc.ptr, alpha, v_ptr, D_u);
                        m_i = score;
                    } else if (score > -std.math.inf(f32)) {
                        const prob = @exp(score - m_i);
                        l_i += prob;
                        axpySimd(acc.ptr, prob, v_ptr, D_u);
                    }
                }
                const inv_l: f32 = if (l_i > 0.0) (1.0 / l_i) else 0.0;
                const vi: Vec8 = @splat(inv_l);
                var d: usize = 0;
                while (d + 8 <= D_u) : (d += 8) {
                    o_ptr[d..][0..8].* = @as(Vec8, acc[d..][0..8].*) * vi;
                }
                while (d < D_u) : (d += 1) o_ptr[d] = acc[d] * inv_l;
            }
        }
    }.run);
}

// ============================================================================
// 6. Gather, Pool, Fourier, CopyCols, Broadcast, Masked Gather
// ============================================================================

pub fn gatherRows(pool: *Pool, src_buf: metal.Buffer, idx_buf: metal.Buffer, out_buf: metal.Buffer, n_out: u32, dim: u32) void {
    const Ctx = struct { src: [*]const f32, idx: [*]const u32, out: [*]f32, dim: usize };
    const ctx: Ctx = .{
        .src = @ptrCast(@alignCast(src_buf.ptr)),
        .idx = @ptrCast(@alignCast(idx_buf.ptr)),
        .out = @ptrCast(@alignCast(out_buf.ptr)),
        .dim = dim,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(n_out, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            for (s..e) |i| {
                const si: usize = c.idx[i];
                @memcpy((c.out + i * d)[0..d], (c.src + si * d)[0..d]);
            }
        }
    }.run);
}

pub fn poolTokens(pool: *Pool, src_buf: metal.Buffer, idx_buf: metal.Buffer, w_buf: metal.Buffer, out_buf: metal.Buffer, n_tokens: u32, max_atoms: u32, dim: u32) void {
    const Ctx = struct { src: [*]const f32, idx: [*]const u32, w: [*]const f32, out: [*]f32, max_a: usize, dim: usize };
    const ctx: Ctx = .{
        .src = @ptrCast(@alignCast(src_buf.ptr)),
        .idx = @ptrCast(@alignCast(idx_buf.ptr)),
        .w = @ptrCast(@alignCast(w_buf.ptr)),
        .out = @ptrCast(@alignCast(out_buf.ptr)),
        .max_a = max_atoms,
        .dim = dim,
    };
    const grain: usize = @max(@as(usize, 1), 2048 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(n_tokens, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            for (s..e) |t| {
                const orow = c.out + t * d;
                @memset(orow[0..d], 0.0);
                const r = t * c.max_a;
                for (0..c.max_a) |a| {
                    const wt = c.w[r + a];
                    if (wt != 0.0) {
                        const sr = c.src + @as(usize, c.idx[r + a]) * d;
                        axpySimd(orow, wt, sr, d);
                    }
                }
            }
        }
    }.run);
}

pub fn fourierEncode(pool: *Pool, pos_buf: metal.Buffer, freqs_buf: metal.Buffer, out_buf: metal.Buffer, N: u32, in_dim: u32, num_freqs: u32, out_stride: u32, out_off: u32) void {
    const Ctx = struct { pos: [*]const f32, freqs: [*]const f32, out: [*]f32, in_dim: usize, nf: usize, stride: usize, off: usize };
    const ctx: Ctx = .{
        .pos = @ptrCast(@alignCast(pos_buf.ptr)),
        .freqs = @ptrCast(@alignCast(freqs_buf.ptr)),
        .out = @ptrCast(@alignCast(out_buf.ptr)),
        .in_dim = in_dim,
        .nf = num_freqs,
        .stride = out_stride,
        .off = out_off,
    };
    pool.parallelFor(N, 16, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |n| {
                for (0..c.in_dim) |a| {
                    const p = c.pos[n * c.in_dim + a];
                    const base = c.out + n * c.stride + c.off + a * (2 * c.nf);
                    for (0..c.nf) |f| {
                        const angle = p * c.freqs[f];
                        base[f] = @sin(angle);
                        base[c.nf + f] = @cos(angle);
                    }
                }
            }
        }
    }.run);
}

pub fn copyCols(pool: *Pool, src_buf: metal.Buffer, dst_buf: metal.Buffer, rows: u32, cols: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32) void {
    const Ctx = struct { src: [*]const f32, dst: [*]f32, cols: usize, ss: usize, so: usize, ds: usize, doff: usize };
    const ctx: Ctx = .{
        .src = @ptrCast(@alignCast(src_buf.ptr)),
        .dst = @ptrCast(@alignCast(dst_buf.ptr)),
        .cols = cols,
        .ss = src_stride,
        .so = src_off,
        .ds = dst_stride,
        .doff = dst_off,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, cols)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |r| {
                @memcpy((c.dst + r * c.ds + c.doff)[0..c.cols], (c.src + r * c.ss + c.so)[0..c.cols]);
            }
        }
    }.run);
}

pub fn addBroadcastRows(pool: *Pool, x_buf: metal.Buffer, v_buf: metal.Buffer, rows: u32, dim: u32, period: u32) void {
    const Ctx = struct { x: [*]f32, v: [*]const f32, dim: usize, period: usize };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .v = @ptrCast(@alignCast(v_buf.ptr)),
        .dim = dim,
        .period = period,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            for (s..e) |r| {
                const xr = c.x + r * d;
                const vr = c.v + (r % c.period) * d;
                var i: usize = 0;
                while (i + 8 <= d) : (i += 8) {
                    xr[i..][0..8].* = @as(Vec8, xr[i..][0..8].*) + @as(Vec8, vr[i..][0..8].*);
                }
                while (i < d) : (i += 1) xr[i] += vr[i];
            }
        }
    }.run);
}

pub fn gatherAddMasked(pool: *Pool, dst_buf: metal.Buffer, src_buf: metal.Buffer, idx_buf: metal.Buffer, mask_buf: metal.Buffer, n_out: u32, dim: u32) void {
    const Ctx = struct { dst: [*]f32, src: [*]const f32, idx: [*]const u32, mask: [*]const f32, dim: usize };
    const ctx: Ctx = .{
        .dst = @ptrCast(@alignCast(dst_buf.ptr)),
        .src = @ptrCast(@alignCast(src_buf.ptr)),
        .idx = @ptrCast(@alignCast(idx_buf.ptr)),
        .mask = @ptrCast(@alignCast(mask_buf.ptr)),
        .dim = dim,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(n_out, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            for (s..e) |i| {
                if (c.mask[i] <= 0.5) continue;
                const dr = c.dst + i * d;
                const sr = c.src + @as(usize, c.idx[i]) * d;
                var j: usize = 0;
                while (j + 8 <= d) : (j += 8) {
                    dr[j..][0..8].* = @as(Vec8, dr[j..][0..8].*) + @as(Vec8, sr[j..][0..8].*);
                }
                while (j < d) : (j += 1) dr[j] += sr[j];
            }
        }
    }.run);
}

// ============================================================================
// 7. Pair & Confidence Head Kernels
// ============================================================================

pub fn pairInit(pool: *Pool, z_buf: metal.Buffer, a_buf: metal.Buffer, b_buf: metal.Buffer, dist_bin_buf: metal.Buffer, dist_w_buf: metal.Buffer, T: u32, C: u32, n_bins: u32) void {
    const Ctx = struct { z: [*]f32, a: [*]const f32, b: [*]const f32, db: [*]const u32, dw: [*]const f32, T: usize, C: usize, nb: usize };
    const ctx: Ctx = .{
        .z = @ptrCast(@alignCast(z_buf.ptr)),
        .a = @ptrCast(@alignCast(a_buf.ptr)),
        .b = @ptrCast(@alignCast(b_buf.ptr)),
        .db = @ptrCast(@alignCast(dist_bin_buf.ptr)),
        .dw = @ptrCast(@alignCast(dist_w_buf.ptr)),
        .T = T,
        .C = C,
        .nb = n_bins,
    };
    pool.parallelFor(T, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |i| {
                const ar = c.a + i * c.C;
                for (0..c.T) |j| {
                    const br = c.b + j * c.C;
                    const bin: usize = c.db[i * c.T + j];
                    const zr = c.z + (i * c.T + j) * c.C;
                    for (0..c.C) |ch| {
                        zr[ch] = ar[ch] + br[ch] + c.dw[ch * c.nb + bin];
                    }
                }
            }
        }
    }.run);
}

pub fn pairOuterAdd(pool: *Pool, z_buf: metal.Buffer, p12_buf: metal.Buffer, T: u32, C: u32) void {
    const Ctx = struct { z: [*]f32, p: [*]const f32, T: usize, C: usize };
    const ctx: Ctx = .{
        .z = @ptrCast(@alignCast(z_buf.ptr)),
        .p = @ptrCast(@alignCast(p12_buf.ptr)),
        .T = T,
        .C = C,
    };
    pool.parallelFor(T, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const C_u = c.C;
            for (s..e) |i| {
                const pi = c.p + i * (2 * C_u);
                for (0..c.T) |j| {
                    const pj = c.p + j * (2 * C_u) + C_u;
                    const zr = c.z + (i * c.T + j) * C_u;
                    var ch: usize = 0;
                    while (ch + 8 <= C_u) : (ch += 8) {
                        zr[ch..][0..8].* = @as(Vec8, zr[ch..][0..8].*) + @as(Vec8, pi[ch..][0..8].*) + @as(Vec8, pj[ch..][0..8].*);
                    }
                    while (ch < C_u) : (ch += 1) zr[ch] += pi[ch] + pj[ch];
                }
            }
        }
    }.run);
}

pub fn pairOuterOps(pool: *Pool, z_buf: metal.Buffer, a_buf: metal.Buffer, b_buf: ?metal.Buffer, bins_buf: ?metal.Buffer, T: u32, C: u32, mode: u32) void {
    const Ctx = struct { z: [*]f32, a: [*]const f32, b: ?[*]const f32, bins: ?[*]const u32, T: usize, C: usize, mode: u32 };
    const ctx: Ctx = .{
        .z = @ptrCast(@alignCast(z_buf.ptr)),
        .a = @ptrCast(@alignCast(a_buf.ptr)),
        .b = if (b_buf) |bb| @ptrCast(@alignCast(bb.ptr)) else null,
        .bins = if (bins_buf) |bn| @ptrCast(@alignCast(bn.ptr)) else null,
        .T = T,
        .C = C,
        .mode = mode,
    };
    pool.parallelFor(T, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const C_u = c.C;
            for (s..e) |i| {
                for (0..c.T) |j| {
                    const zr = c.z + (i * c.T + j) * C_u;
                    switch (c.mode) {
                        0 => {
                            const ar = c.a + i * C_u;
                            const br = c.b.? + j * C_u;
                            var ch: usize = 0;
                            while (ch + 8 <= C_u) : (ch += 8) {
                                zr[ch..][0..8].* = @as(Vec8, zr[ch..][0..8].*) + @as(Vec8, ar[ch..][0..8].*) + @as(Vec8, br[ch..][0..8].*);
                            }
                            while (ch < C_u) : (ch += 1) zr[ch] += ar[ch] + br[ch];
                        },
                        1 => {
                            const ar = c.a + i * C_u;
                            const br = c.b.? + j * C_u;
                            var ch: usize = 0;
                            while (ch + 8 <= C_u) : (ch += 8) {
                                zr[ch..][0..8].* = @as(Vec8, ar[ch..][0..8].*) * @as(Vec8, br[ch..][0..8].*);
                            }
                            while (ch < C_u) : (ch += 1) zr[ch] = ar[ch] * br[ch];
                        },
                        2 => {
                            const bin: usize = c.bins.?[i * c.T + j];
                            const ar = c.a + bin * C_u;
                            var ch: usize = 0;
                            while (ch + 8 <= C_u) : (ch += 8) {
                                zr[ch..][0..8].* = @as(Vec8, zr[ch..][0..8].*) + @as(Vec8, ar[ch..][0..8].*);
                            }
                            while (ch < C_u) : (ch += 1) zr[ch] += ar[ch];
                        },
                        else => {
                            var ch: usize = 0;
                            while (ch + 8 <= C_u) : (ch += 8) {
                                zr[ch..][0..8].* = @as(Vec8, zr[ch..][0..8].*) + @as(Vec8, c.a[ch..][0..8].*);
                            }
                            while (ch < C_u) : (ch += 1) zr[ch] += c.a[ch];
                        },
                    }
                }
            }
        }
    }.run);
}

inline fn softmaxRowFast(scores: []f32, m_i: f32) f32 {
    const n = scores.len;
    const vm: Vec8 = @splat(m_i);
    var lsum_v: Vec8 = @splat(0.0);
    var k: usize = 0;
    while (k + 8 <= n) : (k += 8) {
        const sv: Vec8 = scores[k..][0..8].*;
        const diff = sv - vm;
        const valid = diff > @as(Vec8, @splat(-88.0));
        const ev = @select(f32, valid, fastExp8(diff), @as(Vec8, @splat(0.0)));
        scores[k..][0..8].* = ev;
        lsum_v += ev;
    }
    var l_i: f32 = @reduce(.Add, lsum_v);
    while (k < n) : (k += 1) {
        const d = scores[k] - m_i;
        const e: f32 = if (d > -88.0) @exp(d) else 0.0;
        scores[k] = e;
        l_i += e;
    }
    return l_i;
}

inline fn applyGateVec(o_ptr: [*]f32, g_ptr: [*]const f32, acc: [*]const f32, inv_l: f32, d_len: usize) void {
    const vi: Vec8 = @splat(inv_l);
    var d: usize = 0;
    while (d + 8 <= d_len) : (d += 8) {
        const gv: Vec8 = g_ptr[d..][0..8].*;
        const av: Vec8 = acc[d..][0..8].*;
        o_ptr[d..][0..8].* = sigmoid8(gv) * (av * vi);
    }
    while (d < d_len) : (d += 1) o_ptr[d] = sigmoid(g_ptr[d]) * (acc[d] * inv_l);
}

fn triMulChannelFirst(
    pool: *Pool,
    a_ptr: [*]const f32,
    b_ptr: [*]const f32,
    o_ptr: [*]f32,
    T: usize,
    C: usize,
    stride: usize,
    b_off: usize,
    outgoing: bool,
) bool {
    if (T < 24 or C < 16) return false;
    const plane = T * T;
    const total = 3 * C * plane;
    if (total > 64 * 1024 * 1024) return false;
    const scratch = pool.ensureTriBuf(total) orelse return false;
    const a_ch = scratch.ptr;
    const b_ch = scratch.ptr + C * plane;
    const o_ch = scratch.ptr + 2 * C * plane;

    // Pass 1: transpose [T, T, stride] -> channel-first [C, T, T] so both outgoing & incoming become O = A @ B^T
    const P1Ctx = struct { a: [*]const f32, b: [*]const f32, ac: [*]f32, bc: [*]f32, T: usize, C: usize, stride: usize, b_off: usize, outgoing: bool };
    const p1: P1Ctx = .{ .a = a_ptr, .b = b_ptr, .ac = a_ch, .bc = b_ch, .T = T, .C = C, .stride = stride, .b_off = b_off, .outgoing = outgoing };
    pool.parallelFor(T, 1, &p1, struct {
        fn run(c: *const P1Ctx, s: usize, e: usize) void {
            const Tu = c.T;
            const Cu = c.C;
            const pl = Tu * Tu;
            for (s..e) |i| {
                for (0..Tu) |k| {
                    const src_idx = if (c.outgoing) (i * Tu + k) else (k * Tu + i);
                    const ar = c.a + src_idx * c.stride;
                    const br = c.b + src_idx * c.stride + c.b_off;
                    const dst_off = i * Tu + k;
                    for (0..Cu) |ch| {
                        c.ac[ch * pl + dst_off] = ar[ch];
                        c.bc[ch * pl + dst_off] = br[ch];
                    }
                }
            }
        }
    }.run);

    // Pass 2: per-channel blocked 4x4 SIMD GEMM (O_ch[c] = A_ch[c] @ B_ch[c]^T)
    const P2Ctx = struct { ac: [*]const f32, bc: [*]const f32, oc: [*]f32, T: usize };
    const p2: P2Ctx = .{ .ac = a_ch, .bc = b_ch, .oc = o_ch, .T = T };
    pool.parallelFor(C, 1, &p2, struct {
        fn run(c: *const P2Ctx, s: usize, e: usize) void {
            const Tu = c.T;
            const pl = Tu * Tu;
            for (s..e) |ch| {
                const A = c.ac + ch * pl;
                const B = c.bc + ch * pl;
                const O = c.oc + ch * pl;
                var m0: usize = 0;
                while (m0 < Tu) : (m0 += 4) {
                    const mr: usize = @min(@as(usize, 4), Tu - m0);
                    var n0: usize = 0;
                    while (n0 < Tu) : (n0 += 4) {
                        const nr: usize = @min(@as(usize, 4), Tu - n0);
                        gemmTileF32(A, B, null, O, m0, mr, n0, nr, Tu, Tu, false);
                    }
                }
            }
        }
    }.run);

    // Pass 3: transpose O_ch [C, T, T] -> out [T, T, C]
    const P3Ctx = struct { oc: [*]const f32, o: [*]f32, T: usize, C: usize };
    const p3: P3Ctx = .{ .oc = o_ch, .o = o_ptr, .T = T, .C = C };
    pool.parallelFor(T, 1, &p3, struct {
        fn run(c: *const P3Ctx, s: usize, e: usize) void {
            const Tu = c.T;
            const Cu = c.C;
            const pl = Tu * Tu;
            for (s..e) |i| {
                for (0..Tu) |j| {
                    const src_off = i * Tu + j;
                    const orow = c.o + src_off * Cu;
                    for (0..Cu) |ch| orow[ch] = c.oc[ch * pl + src_off];
                }
            }
        }
    }.run);
    return true;
}

pub fn triMulContract(pool: *Pool, a_buf: metal.Buffer, b_buf: metal.Buffer, out_buf: metal.Buffer, T: u32, C: u32, outgoing: bool) void {
    const a_p: [*]const f32 = @ptrCast(@alignCast(a_buf.ptr));
    const b_p: [*]const f32 = @ptrCast(@alignCast(b_buf.ptr));
    const o_p: [*]f32 = @ptrCast(@alignCast(out_buf.ptr));
    if (triMulChannelFirst(pool, a_p, b_p, o_p, T, C, C, 0, outgoing)) return;
    const Ctx = struct { a: [*]const f32, b: [*]const f32, o: [*]f32, T: usize, C: usize, outgoing: bool };
    const ctx: Ctx = .{
        .a = a_p,
        .b = b_p,
        .o = o_p,
        .T = T,
        .C = C,
        .outgoing = outgoing,
    };
    pool.parallelFor(T, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const T_u = c.T;
            const C_u = c.C;
            if (c.outgoing) {
                // out[i, j, ch] = sum_k a[i, k, ch] * b[j, k, ch]
                for (s..e) |i| {
                    for (0..T_u) |j| {
                        const orow = c.o + (i * T_u + j) * C_u;
                        @memset(orow[0..C_u], 0.0);
                        for (0..T_u) |k| {
                            const ar = c.a + (i * T_u + k) * C_u;
                            const br = c.b + (j * T_u + k) * C_u;
                            var ch: usize = 0;
                            while (ch + 8 <= C_u) : (ch += 8) {
                                orow[ch..][0..8].* = @mulAdd(Vec8, ar[ch..][0..8].*, br[ch..][0..8].*, orow[ch..][0..8].*);
                            }
                            while (ch < C_u) : (ch += 1) orow[ch] = @mulAdd(f32, ar[ch], br[ch], orow[ch]);
                        }
                    }
                }
            } else {
                // out[i, j, ch] = sum_k a[k, i, ch] * b[k, j, ch]
                for (s..e) |i| {
                    for (0..T_u) |j| {
                        @memset((c.o + (i * T_u + j) * C_u)[0..C_u], 0.0);
                    }
                    for (0..T_u) |k| {
                        const ar = c.a + (k * T_u + i) * C_u;
                        for (0..T_u) |j| {
                            const br = c.b + (k * T_u + j) * C_u;
                            const orow = c.o + (i * T_u + j) * C_u;
                            var ch: usize = 0;
                            while (ch + 8 <= C_u) : (ch += 8) {
                                orow[ch..][0..8].* = @mulAdd(Vec8, ar[ch..][0..8].*, br[ch..][0..8].*, orow[ch..][0..8].*);
                            }
                            while (ch < C_u) : (ch += 1) orow[ch] = @mulAdd(f32, ar[ch], br[ch], orow[ch]);
                        }
                    }
                }
            }
        }
    }.run);
}

pub fn triMulPacked(pool: *Pool, ab_buf: metal.Buffer, out_buf: metal.Buffer, T: u32, C: u32, outgoing: bool) void {
    const ab_p: [*]const f32 = @ptrCast(@alignCast(ab_buf.ptr));
    const o_p: [*]f32 = @ptrCast(@alignCast(out_buf.ptr));
    if (triMulChannelFirst(pool, ab_p, ab_p, o_p, T, C, 2 * @as(usize, C), C, outgoing)) return;
    const Ctx = struct { ab: [*]const f32, o: [*]f32, T: usize, C: usize, outgoing: bool };
    const ctx: Ctx = .{
        .ab = ab_p,
        .o = o_p,
        .T = T,
        .C = C,
        .outgoing = outgoing,
    };
    pool.parallelFor(T, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const T_u = c.T;
            const C_u = c.C;
            const C2 = 2 * C_u;
            if (c.outgoing) {
                for (s..e) |i| {
                    for (0..T_u) |j| {
                        const orow = c.o + (i * T_u + j) * C_u;
                        @memset(orow[0..C_u], 0.0);
                        for (0..T_u) |k| {
                            const ar = c.ab + (i * T_u + k) * C2;
                            const br = c.ab + (j * T_u + k) * C2 + C_u;
                            var ch: usize = 0;
                            while (ch + 8 <= C_u) : (ch += 8) {
                                orow[ch..][0..8].* = @mulAdd(Vec8, ar[ch..][0..8].*, br[ch..][0..8].*, orow[ch..][0..8].*);
                            }
                            while (ch < C_u) : (ch += 1) orow[ch] = @mulAdd(f32, ar[ch], br[ch], orow[ch]);
                        }
                    }
                }
            } else {
                for (s..e) |i| {
                    for (0..T_u) |j| {
                        @memset((c.o + (i * T_u + j) * C_u)[0..C_u], 0.0);
                    }
                    for (0..T_u) |k| {
                        const ar = c.ab + (k * T_u + i) * C2;
                        for (0..T_u) |j| {
                            const br = c.ab + (k * T_u + j) * C2 + C_u;
                            const orow = c.o + (i * T_u + j) * C_u;
                            var ch: usize = 0;
                            while (ch + 8 <= C_u) : (ch += 8) {
                                orow[ch..][0..8].* = @mulAdd(Vec8, ar[ch..][0..8].*, br[ch..][0..8].*, orow[ch..][0..8].*);
                            }
                            while (ch < C_u) : (ch += 1) orow[ch] = @mulAdd(f32, ar[ch], br[ch], orow[ch]);
                        }
                    }
                }
            }
        }
    }.run);
}

pub fn pairSymAdd(pool: *Pool, src_buf: metal.Buffer, out_buf: metal.Buffer, T: u32, C: u32) void {
    const Ctx = struct { src: [*]const f32, out: [*]f32, T: usize, C: usize };
    const ctx: Ctx = .{
        .src = @ptrCast(@alignCast(src_buf.ptr)),
        .out = @ptrCast(@alignCast(out_buf.ptr)),
        .T = T,
        .C = C,
    };
    pool.parallelFor(T, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const C_u = c.C;
            for (s..e) |i| {
                for (0..c.T) |j| {
                    const a = c.src + (i * c.T + j) * C_u;
                    const b = c.src + (j * c.T + i) * C_u;
                    const o = c.out + (i * c.T + j) * C_u;
                    var ch: usize = 0;
                    while (ch + 8 <= C_u) : (ch += 8) {
                        o[ch..][0..8].* = @as(Vec8, a[ch..][0..8].*) + @as(Vec8, b[ch..][0..8].*);
                    }
                    while (ch < C_u) : (ch += 1) o[ch] = a[ch] + b[ch];
                }
            }
        }
    }.run);
}

pub fn plddtProject(pool: *Pool, a_buf: metal.Buffer, w_buf: metal.Buffer, slot_buf: metal.Buffer, out_buf: metal.Buffer, N: u32, D: u32, n_bins: u32, max_slots: u32) void {
    const Ctx = struct { a: [*]const f32, w: [*]const f32, slot: [*]const u32, o: [*]f32, D: usize, nb: usize, ms: usize };
    const ctx: Ctx = .{
        .a = @ptrCast(@alignCast(a_buf.ptr)),
        .w = @ptrCast(@alignCast(w_buf.ptr)),
        .slot = @ptrCast(@alignCast(slot_buf.ptr)),
        .o = @ptrCast(@alignCast(out_buf.ptr)),
        .D = D,
        .nb = n_bins,
        .ms = max_slots,
    };
    pool.parallelFor(N, 4, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |n| {
                const sl: usize = @min(@as(usize, c.slot[n]), c.ms - 1);
                const ar = c.a + n * c.D;
                const wr = c.w + sl * c.D * c.nb;
                const orow = c.o + n * c.nb;
                @memset(orow[0..c.nb], 0.0);
                for (0..c.D) |d| {
                    axpySimd(orow, ar[d], wr + d * c.nb, c.nb);
                }
            }
        }
    }.run);
}

// ============================================================================
// 8. AF3 / Boltz-2 Kernels: TriAttn, PairSoftmaxJ, MsaPairAvg, OPM, PairBiasSDPA, AtomWindow
// ============================================================================

pub fn triAttnMasked(
    pool: *Pool,
    q_buf: metal.Buffer,
    k_buf: metal.Buffer,
    v_buf: metal.Buffer,
    g_buf: metal.Buffer,
    b_buf: metal.Buffer,
    pair_mask_buf: ?metal.Buffer,
    out_buf: metal.Buffer,
    T: u32,
    H: u32,
    D: u32,
    starting: bool,
) void {
    const Ctx = struct {
        q: [*]const f32,
        k: [*]const f32,
        v: [*]const f32,
        g: [*]const f32,
        b: [*]const f32,
        pm: ?[*]const f32,
        o: [*]f32,
        T: usize,
        H: usize,
        D: usize,
        scale: f32,
        starting: bool,
    };
    const ctx: Ctx = .{
        .q = @ptrCast(@alignCast(q_buf.ptr)),
        .k = @ptrCast(@alignCast(k_buf.ptr)),
        .v = @ptrCast(@alignCast(v_buf.ptr)),
        .g = @ptrCast(@alignCast(g_buf.ptr)),
        .b = @ptrCast(@alignCast(b_buf.ptr)),
        .pm = if (pair_mask_buf) |pm| @ptrCast(@alignCast(pm.ptr)) else null,
        .o = @ptrCast(@alignCast(out_buf.ptr)),
        .T = T,
        .H = H,
        .D = D,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
        .starting = starting,
    };
    const total = @as(usize, T) * H;
    pool.parallelFor(total, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const T_u = c.T;
            const H_u = c.H;
            const D_u = c.D;
            const hd = H_u * D_u;
            var acc_buf: [256]f32 = undefined;
            if (D_u > acc_buf.len) return;
            const acc = acc_buf[0..D_u];
            var score_buf: [1024]f32 = undefined;

            for (s..e) |idx| {
                const fixed_pos = idx / H_u;
                const h = idx % H_u;
                if (T_u <= score_buf.len) {
                    const scores = score_buf[0..T_u];
                    for (0..T_u) |qp| {
                        const qi = if (c.starting) fixed_pos else qp;
                        const qj = if (c.starting) qp else fixed_pos;
                        const q_off = (qi * T_u + qj) * hd + h * D_u;
                        const q_ptr = c.q + q_off;

                        var m_i: f32 = -std.math.inf(f32);
                        for (0..T_u) |k| {
                            const kv_off = if (c.starting)
                                ((qi * T_u + k) * hd + h * D_u)
                            else
                                ((k * T_u + qj) * hd + h * D_u);
                            const b_idx = if (c.starting)
                                ((qj * T_u + k) * H_u + h)
                            else
                                ((k * T_u + qi) * H_u + h);
                            const m_bias: f32 = if (c.pm) |pm|
                                (pm[if (c.starting) (qi * T_u + k) else (k * T_u + qj)] - 1.0) * 1e9
                            else
                                0.0;
                            const sc = dotSimd(q_ptr, c.k + kv_off, D_u) * c.scale + c.b[b_idx] + m_bias;
                            scores[k] = sc;
                            if (sc > m_i) m_i = sc;
                        }
                        const l_i = softmaxRowFast(scores, m_i);
                        @memset(acc, 0.0);
                        for (0..T_u) |k| {
                            const p = scores[k];
                            if (p == 0.0) continue;
                            const kv_off = if (c.starting)
                                ((qi * T_u + k) * hd + h * D_u)
                            else
                                ((k * T_u + qj) * hd + h * D_u);
                            axpySimd(acc.ptr, p, c.v + kv_off, D_u);
                        }
                        const inv_l: f32 = if (l_i > 0.0) (1.0 / l_i) else 0.0;
                        applyGateVec(c.o + q_off, c.g + q_off, acc.ptr, inv_l, D_u);
                    }
                    continue;
                }
                for (0..T_u) |qp| {
                    const qi = if (c.starting) fixed_pos else qp;
                    const qj = if (c.starting) qp else fixed_pos;
                    const q_off = (qi * T_u + qj) * hd + h * D_u;
                    const q_ptr = c.q + q_off;

                    @memset(acc, 0.0);
                    var m_i: f32 = -std.math.inf(f32);
                    var l_i: f32 = 0.0;

                    for (0..T_u) |k| {
                        const kv_off = if (c.starting)
                            ((qi * T_u + k) * hd + h * D_u)
                        else
                            ((k * T_u + qj) * hd + h * D_u);
                        const b_idx = if (c.starting)
                            ((qj * T_u + k) * H_u + h)
                        else
                            ((k * T_u + qi) * H_u + h);
                        const m_bias: f32 = if (c.pm) |pm|
                            (pm[if (c.starting) (qi * T_u + k) else (k * T_u + qj)] - 1.0) * 1e9
                        else
                            0.0;
                        const score = dotSimd(q_ptr, c.k + kv_off, D_u) * c.scale + c.b[b_idx] + m_bias;
                        const v_ptr = c.v + kv_off;
                        if (score > m_i) {
                            const alpha: f32 = if (m_i == -std.math.inf(f32)) 0.0 else @exp(m_i - score);
                            l_i = l_i * alpha + 1.0;
                            scaleAddSimd(acc.ptr, alpha, v_ptr, D_u);
                            m_i = score;
                        } else if (score > -std.math.inf(f32)) {
                            const prob = @exp(score - m_i);
                            l_i += prob;
                            axpySimd(acc.ptr, prob, v_ptr, D_u);
                        }
                    }

                    const inv_l: f32 = if (l_i > 0.0) (1.0 / l_i) else 0.0;
                    applyGateVec(c.o + q_off, c.g + q_off, acc.ptr, inv_l, D_u);
                }
            }
        }
    }.run);
}

pub fn pairSoftmaxJ(pool: *Pool, b_buf: metal.Buffer, T: u32, H: u32) void {
    const Ctx = struct { b: [*]f32, T: usize, H: usize };
    const ctx: Ctx = .{ .b = @ptrCast(@alignCast(b_buf.ptr)), .T = T, .H = H };
    pool.parallelFor(@as(usize, T) * H, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |idx| {
                const i = idx / c.H;
                const h = idx % c.H;
                const row = i * c.T * c.H + h;
                var mx: f32 = -std.math.inf(f32);
                for (0..c.T) |j| mx = @max(mx, c.b[row + j * c.H]);
                var sum: f32 = 0.0;
                for (0..c.T) |j| {
                    const ev = @exp(c.b[row + j * c.H] - mx);
                    c.b[row + j * c.H] = ev;
                    sum += ev;
                }
                const inv: f32 = if (sum > 0.0) (1.0 / sum) else 0.0;
                for (0..c.T) |j| c.b[row + j * c.H] *= inv;
            }
        }
    }.run);
}

pub fn msaPairAvg(pool: *Pool, v_buf: metal.Buffer, g_buf: metal.Buffer, w_buf: metal.Buffer, out_buf: metal.Buffer, S: u32, T: u32, H: u32, D: u32) void {
    const Ctx = struct { v: [*]const f32, g: [*]const f32, w: [*]const f32, o: [*]f32, S: usize, T: usize, H: usize, D: usize };
    const ctx: Ctx = .{
        .v = @ptrCast(@alignCast(v_buf.ptr)),
        .g = @ptrCast(@alignCast(g_buf.ptr)),
        .w = @ptrCast(@alignCast(w_buf.ptr)),
        .o = @ptrCast(@alignCast(out_buf.ptr)),
        .S = S,
        .T = T,
        .H = H,
        .D = D,
    };
    pool.parallelFor(@as(usize, S) * H, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const hd = c.H * c.D;
            var acc_buf: [256]f32 = undefined;
            if (c.D > acc_buf.len) return;
            const acc = acc_buf[0..c.D];

            for (s..e) |idx| {
                const seq = idx / c.H;
                const h = idx % c.H;
                const sbase = seq * c.T * hd + h * c.D;
                for (0..c.T) |i| {
                    @memset(acc, 0.0);
                    const w_row = i * c.T * c.H + h;
                    for (0..c.T) |j| {
                        axpySimd(acc.ptr, c.w[w_row + j * c.H], c.v + sbase + j * hd, c.D);
                    }
                    const out_off = sbase + i * hd;
                    for (0..c.D) |d| {
                        c.o[out_off + d] = sigmoid(c.g[out_off + d]) * acc[d];
                    }
                }
            }
        }
    }.run);
}

pub fn outerProductMean(pool: *Pool, a_buf: metal.Buffer, b_buf: metal.Buffer, mask_buf: metal.Buffer, out_buf: metal.Buffer, S: u32, T: u32, C: u32) void {
    const Ctx = struct { a: [*]const f32, b: [*]const f32, m: [*]const f32, o: [*]f32, S: usize, T: usize, C: usize };
    const ctx: Ctx = .{
        .a = @ptrCast(@alignCast(a_buf.ptr)),
        .b = @ptrCast(@alignCast(b_buf.ptr)),
        .m = @ptrCast(@alignCast(mask_buf.ptr)),
        .o = @ptrCast(@alignCast(out_buf.ptr)),
        .S = S,
        .T = T,
        .C = C,
    };
    pool.parallelFor(@as(usize, T) * T, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const C_u = c.C;
            const CC = C_u * C_u;
            for (s..e) |ij| {
                const i = ij / c.T;
                const j = ij % c.T;
                const dst = c.o + ij * CC;
                @memset(dst[0..CC], 0.0);
                var den: f32 = 0.0;
                for (0..c.S) |seq| {
                    const mi = c.m[seq * c.T + i];
                    const mj = c.m[seq * c.T + j];
                    const mij = mi * mj;
                    if (mij == 0.0) continue;
                    den += mij;
                    const ar = c.a + (seq * c.T + i) * C_u;
                    const br = c.b + (seq * c.T + j) * C_u;
                    for (0..C_u) |cc| {
                        axpySimd(dst + cc * C_u, ar[cc] * mij, br, C_u);
                    }
                }
                const inv_den: f32 = 1.0 / @max(den, 1.0);
                const vi: Vec8 = @splat(inv_den);
                var k: usize = 0;
                while (k + 8 <= CC) : (k += 8) {
                    dst[k..][0..8].* = @as(Vec8, dst[k..][0..8].*) * vi;
                }
                while (k < CC) : (k += 1) dst[k] *= inv_den;
            }
        }
    }.run);
}

pub fn sdpaPairBiasGated(
    pool: *Pool,
    q_buf: metal.Buffer,
    k_buf: metal.Buffer,
    v_buf: metal.Buffer,
    g_buf: metal.Buffer,
    bias_buf: metal.Buffer,
    out_buf: metal.Buffer,
    T: u32,
    H: u32,
    D: u32,
    bias_stride: u32,
    bias_off: u32,
) void {
    const Ctx = struct {
        q: [*]const f32,
        k: [*]const f32,
        v: [*]const f32,
        g: [*]const f32,
        bias: [*]const f32,
        o: [*]f32,
        T: usize,
        H: usize,
        D: usize,
        scale: f32,
        bs: usize,
        bo: usize,
    };
    const ctx: Ctx = .{
        .q = @ptrCast(@alignCast(q_buf.ptr)),
        .k = @ptrCast(@alignCast(k_buf.ptr)),
        .v = @ptrCast(@alignCast(v_buf.ptr)),
        .g = @ptrCast(@alignCast(g_buf.ptr)),
        .bias = @ptrCast(@alignCast(bias_buf.ptr)),
        .o = @ptrCast(@alignCast(out_buf.ptr)),
        .T = T,
        .H = H,
        .D = D,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
        .bs = bias_stride,
        .bo = bias_off,
    };
    pool.parallelFor(@as(usize, T) * H, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const T_u = c.T;
            const H_u = c.H;
            const D_u = c.D;
            const hd = H_u * D_u;
            var acc_buf: [256]f32 = undefined;
            if (D_u > acc_buf.len) return;
            const acc = acc_buf[0..D_u];
            var score_buf: [1024]f32 = undefined;

            for (s..e) |idx| {
                const i = idx / H_u;
                const h = idx % H_u;
                const q_off = i * hd + h * D_u;
                const q_ptr = c.q + q_off;

                if (T_u <= score_buf.len) {
                    const scores = score_buf[0..T_u];
                    var m_i: f32 = -std.math.inf(f32);
                    for (0..T_u) |k| {
                        const kv_off = k * hd + h * D_u;
                        const sc = dotSimd(q_ptr, c.k + kv_off, D_u) * c.scale + c.bias[(i * T_u + k) * c.bs + c.bo + h];
                        scores[k] = sc;
                        if (sc > m_i) m_i = sc;
                    }
                    const l_i = softmaxRowFast(scores, m_i);
                    @memset(acc, 0.0);
                    for (0..T_u) |k| {
                        const p = scores[k];
                        if (p == 0.0) continue;
                        axpySimd(acc.ptr, p, c.v + k * hd + h * D_u, D_u);
                    }
                    const inv_l: f32 = if (l_i > 0.0) (1.0 / l_i) else 0.0;
                    applyGateVec(c.o + q_off, c.g + q_off, acc.ptr, inv_l, D_u);
                    continue;
                }

                @memset(acc, 0.0);
                var m_i: f32 = -std.math.inf(f32);
                var l_i: f32 = 0.0;
                for (0..T_u) |k| {
                    const kv_off = k * hd + h * D_u;
                    const score = dotSimd(q_ptr, c.k + kv_off, D_u) * c.scale + c.bias[(i * T_u + k) * c.bs + c.bo + h];
                    const v_ptr = c.v + kv_off;
                    if (score > m_i) {
                        const alpha: f32 = if (m_i == -std.math.inf(f32)) 0.0 else @exp(m_i - score);
                        l_i = l_i * alpha + 1.0;
                        scaleAddSimd(acc.ptr, alpha, v_ptr, D_u);
                        m_i = score;
                    } else if (score > -std.math.inf(f32)) {
                        const prob = @exp(score - m_i);
                        l_i += prob;
                        axpySimd(acc.ptr, prob, v_ptr, D_u);
                    }
                }
                const inv_l: f32 = if (l_i > 0.0) (1.0 / l_i) else 0.0;
                applyGateVec(c.o + q_off, c.g + q_off, acc.ptr, inv_l, D_u);
            }
        }
    }.run);
}

fn atomPairInitCommon(
    pool: *Pool,
    ref_pos_buf: metal.Buffer,
    atom_mask_buf: metal.Buffer,
    atom_uid_buf: metal.Buffer,
    w_pos_buf: metal.Buffer,
    w_dist_buf: metal.Buffer,
    w_mask_buf: metal.Buffer,
    out_p_buf: metal.Buffer,
    N_pad: u32,
    N_real: u32,
    atom_z: u32,
    sign_q_minus_k: bool,
    clamped_af3: bool,
) void {
    const Ctx = struct {
        rp: [*]const f32,
        am: [*]const f32,
        uid: [*]const u32,
        wp: [*]const f32,
        wd: [*]const f32,
        wm: [*]const f32,
        p: [*]f32,
        N_pad: usize,
        N_real: i64,
        az: usize,
        q_minus_k: bool,
        clamped: bool,
    };
    const ctx: Ctx = .{
        .rp = @ptrCast(@alignCast(ref_pos_buf.ptr)),
        .am = @ptrCast(@alignCast(atom_mask_buf.ptr)),
        .uid = @ptrCast(@alignCast(atom_uid_buf.ptr)),
        .wp = @ptrCast(@alignCast(w_pos_buf.ptr)),
        .wd = @ptrCast(@alignCast(w_dist_buf.ptr)),
        .wm = @ptrCast(@alignCast(w_mask_buf.ptr)),
        .p = @ptrCast(@alignCast(out_p_buf.ptr)),
        .N_pad = N_pad,
        .N_real = N_real,
        .az = atom_z,
        .q_minus_k = sign_q_minus_k,
        .clamped = clamped_af3,
    };
    pool.parallelFor(N_pad, 4, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const np_i: i64 = @intCast(c.N_pad);
            const max_k0: i64 = @max(@as(i64, 0), c.N_real - 128);
            for (s..e) |q| {
                const k_w: i64 = @intCast(q / 32);
                const k_base: i64 = if (c.clamped) std.math.clamp(k_w * 32 - 48, 0, max_k0) else (k_w * 32 - 48);
                const q_ok = c.am[q] > 0.5;
                const q_uid = c.uid[q];
                const qx = c.rp[q * 3 + 0];
                const qy = c.rp[q * 3 + 1];
                const qz = c.rp[q * 3 + 2];
                for (0..128) |t| {
                    const k_i = k_base + @as(i64, @intCast(t));
                    const dst = c.p + (q * 128 + t) * c.az;
                    if (q_ok and k_i >= 0 and k_i < np_i) {
                        const k: usize = @intCast(k_i);
                        if (c.am[k] > 0.5 and q_uid == c.uid[k]) {
                            const dx = if (c.q_minus_k) (qx - c.rp[k * 3 + 0]) else (c.rp[k * 3 + 0] - qx);
                            const dy = if (c.q_minus_k) (qy - c.rp[k * 3 + 1]) else (c.rp[k * 3 + 1] - qy);
                            const dz = if (c.q_minus_k) (qz - c.rp[k * 3 + 2]) else (c.rp[k * 3 + 2] - qz);
                            const dn = 1.0 / (1.0 + dx * dx + dy * dy + dz * dz);
                            for (0..c.az) |ch| {
                                const wp = ch * 3;
                                dst[ch] = c.wp[wp + 0] * dx + c.wp[wp + 1] * dy + c.wp[wp + 2] * dz + c.wd[ch] * dn + c.wm[ch];
                            }
                            continue;
                        }
                    }
                    @memset(dst[0..c.az], 0.0);
                }
            }
        }
    }.run);
}

pub fn atomPairInit(pool: *Pool, ref_pos: metal.Buffer, atom_mask: metal.Buffer, atom_uid: metal.Buffer, w_pos: metal.Buffer, w_dist: metal.Buffer, w_mask: metal.Buffer, out_p: metal.Buffer, N_pad: u32, atom_z: u32) void {
    atomPairInitCommon(pool, ref_pos, atom_mask, atom_uid, w_pos, w_dist, w_mask, out_p, N_pad, N_pad, atom_z, false, false);
}

pub fn px2AtomPairInit(pool: *Pool, ref_pos: metal.Buffer, atom_mask: metal.Buffer, atom_uid: metal.Buffer, w_pos: metal.Buffer, w_dist: metal.Buffer, w_mask: metal.Buffer, out_p: metal.Buffer, N_pad: u32, atom_z: u32) void {
    atomPairInitCommon(pool, ref_pos, atom_mask, atom_uid, w_pos, w_dist, w_mask, out_p, N_pad, N_pad, atom_z, true, false);
}

pub fn af3AtomPairInit(pool: *Pool, ref_pos: metal.Buffer, atom_mask: metal.Buffer, atom_uid: metal.Buffer, w_pos: metal.Buffer, w_dist: metal.Buffer, w_mask: metal.Buffer, out_p: metal.Buffer, N_pad: u32, N_real: u32, atom_z: u32) void {
    atomPairInitCommon(pool, ref_pos, atom_mask, atom_uid, w_pos, w_dist, w_mask, out_p, N_pad, N_real, atom_z, true, true);
}

fn atomPairAddCommon(
    pool: *Pool,
    p_buf: metal.Buffer,
    c_q_buf: metal.Buffer,
    c_k_buf: metal.Buffer,
    z_p_buf: ?metal.Buffer,
    atom_tok_buf: metal.Buffer,
    atom_mask_buf: metal.Buffer,
    N_pad: u32,
    N_real: u32,
    T: u32,
    atom_z: u32,
    clamped_af3: bool,
) void {
    const Ctx = struct {
        p: [*]f32,
        cq: [*]const f32,
        ck: [*]const f32,
        zp: ?[*]const f32,
        atok: [*]const u32,
        am: [*]const f32,
        N_pad: usize,
        N_real: i64,
        T: usize,
        az: usize,
        clamped: bool,
    };
    const ctx: Ctx = .{
        .p = @ptrCast(@alignCast(p_buf.ptr)),
        .cq = @ptrCast(@alignCast(c_q_buf.ptr)),
        .ck = @ptrCast(@alignCast(c_k_buf.ptr)),
        .zp = if (z_p_buf) |z| @ptrCast(@alignCast(z.ptr)) else null,
        .atok = @ptrCast(@alignCast(atom_tok_buf.ptr)),
        .am = @ptrCast(@alignCast(atom_mask_buf.ptr)),
        .N_pad = N_pad,
        .N_real = N_real,
        .T = T,
        .az = atom_z,
        .clamped = clamped_af3,
    };
    pool.parallelFor(N_pad, 4, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const np_i: i64 = @intCast(c.N_pad);
            const max_k0: i64 = @max(@as(i64, 0), c.N_real - 128);
            for (s..e) |q| {
                const k_w: i64 = @intCast(q / 32);
                const k_base: i64 = if (c.clamped) std.math.clamp(k_w * 32 - 48, 0, max_k0) else (k_w * 32 - 48);
                const cqr = c.cq + q * c.az;
                const q_ok = c.am[q] > 0.5;
                const tq: usize = c.atok[q];
                for (0..128) |t| {
                    const k_i = k_base + @as(i64, @intCast(t));
                    const dst = c.p + (q * 128 + t) * c.az;
                    if (k_i >= 0 and k_i < np_i) {
                        const k: usize = @intCast(k_i);
                        const ckr = c.ck + k * c.az;
                        if (c.zp != null and q_ok and c.am[k] > 0.5) {
                            const tk: usize = c.atok[k];
                            const zpr = c.zp.? + (tq * c.T + tk) * c.az;
                            for (0..c.az) |ch| dst[ch] += cqr[ch] + ckr[ch] + zpr[ch];
                        } else {
                            for (0..c.az) |ch| dst[ch] += cqr[ch] + ckr[ch];
                        }
                    } else {
                        for (0..c.az) |ch| dst[ch] += cqr[ch];
                    }
                }
            }
        }
    }.run);
}

pub fn atomPairAdd(pool: *Pool, p_buf: metal.Buffer, c_q: metal.Buffer, c_k: metal.Buffer, z_p: ?metal.Buffer, atom_tok: metal.Buffer, atom_mask: metal.Buffer, N_pad: u32, T: u32, atom_z: u32) void {
    atomPairAddCommon(pool, p_buf, c_q, c_k, z_p, atom_tok, atom_mask, N_pad, N_pad, T, atom_z, false);
}

pub fn af3AtomPairAdd(pool: *Pool, p_buf: metal.Buffer, c_q: metal.Buffer, c_k: metal.Buffer, z_p: ?metal.Buffer, atom_tok: metal.Buffer, atom_mask: metal.Buffer, N_pad: u32, N_real: u32, T: u32, atom_z: u32) void {
    atomPairAddCommon(pool, p_buf, c_q, c_k, z_p, atom_tok, atom_mask, N_pad, N_real, T, atom_z, true);
}

fn atomWindowSdpaCommon(
    pool: *Pool,
    q_buf: metal.Buffer,
    k_buf: metal.Buffer,
    v_buf: metal.Buffer,
    g_buf: metal.Buffer,
    bias_buf: metal.Buffer,
    atom_mask_buf: metal.Buffer,
    atom_uid_buf: ?metal.Buffer,
    out_buf: metal.Buffer,
    N_pad: u32,
    N_real: u32,
    H: u32,
    D: u32,
    bias_stride: u32,
    bias_off: u32,
    clamped_af3: bool,
) void {
    const Ctx = struct {
        q: [*]const f32,
        k: [*]const f32,
        v: [*]const f32,
        g: [*]const f32,
        bias: [*]const f32,
        am: [*]const f32,
        uid: ?[*]const u32,
        o: [*]f32,
        N_pad: usize,
        N_real: i64,
        H: usize,
        D: usize,
        scale: f32,
        bs: usize,
        bo: usize,
        clamped: bool,
    };
    const ctx: Ctx = .{
        .q = @ptrCast(@alignCast(q_buf.ptr)),
        .k = @ptrCast(@alignCast(k_buf.ptr)),
        .v = @ptrCast(@alignCast(v_buf.ptr)),
        .g = @ptrCast(@alignCast(g_buf.ptr)),
        .bias = @ptrCast(@alignCast(bias_buf.ptr)),
        .am = @ptrCast(@alignCast(atom_mask_buf.ptr)),
        .uid = if (atom_uid_buf) |u| @ptrCast(@alignCast(u.ptr)) else null,
        .o = @ptrCast(@alignCast(out_buf.ptr)),
        .N_pad = N_pad,
        .N_real = N_real,
        .H = H,
        .D = D,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
        .bs = bias_stride,
        .bo = bias_off,
        .clamped = clamped_af3,
    };
    pool.parallelFor(@as(usize, N_pad) * H, 4, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const np_i: i64 = @intCast(c.N_pad);
            const max_k0: i64 = @max(@as(i64, 0), c.N_real - 128);
            const hd = c.H * c.D;
            var acc_buf: [256]f32 = undefined;
            if (c.D > acc_buf.len) return;
            const acc = acc_buf[0..c.D];

            for (s..e) |idx| {
                const q = idx / c.H;
                const h = idx % c.H;
                const q_off = q * hd + h * c.D;
                const q_ptr = c.q + q_off;
                const o_ptr = c.o + q_off;
                const g_ptr = c.g + q_off;

                if (c.uid != null and c.am[q] <= 0.5) {
                    @memset(o_ptr[0..c.D], 0.0);
                    continue;
                }
                const q_u: u32 = if (c.uid) |u| u[q] else 0;
                const k_w: i64 = @intCast(q / 32);
                const k_base: i64 = if (c.clamped) std.math.clamp(k_w * 32 - 48, 0, max_k0) else (k_w * 32 - 48);

                @memset(acc, 0.0);
                var score_buf: [128]f32 = undefined;
                var m_i: f32 = -std.math.inf(f32);

                for (0..128) |t| {
                    const k_i = k_base + @as(i64, @intCast(t));
                    if (k_i < 0 or k_i >= np_i) {
                        score_buf[t] = -std.math.inf(f32);
                        continue;
                    }
                    const k: usize = @intCast(k_i);
                    if (c.am[k] <= 0.5 or (c.uid != null and c.uid.?[k] != q_u)) {
                        score_buf[t] = -std.math.inf(f32);
                        continue;
                    }
                    const kv_off = k * hd + h * c.D;
                    const sc = dotSimd(q_ptr, c.k + kv_off, c.D) * c.scale + c.bias[(q * 128 + t) * c.bs + c.bo + h];
                    score_buf[t] = sc;
                    if (sc > m_i) m_i = sc;
                }

                const l_i: f32 = if (m_i == -std.math.inf(f32)) 0.0 else softmaxRowFast(&score_buf, m_i);
                if (l_i > 0.0) {
                    for (0..128) |t| {
                        const p = score_buf[t];
                        if (p == 0.0) continue;
                        const k: usize = @intCast(k_base + @as(i64, @intCast(t)));
                        axpySimd(acc.ptr, p, c.v + k * hd + h * c.D, c.D);
                    }
                }

                const inv_l: f32 = if (l_i > 0.0) (1.0 / l_i) else 0.0;
                applyGateVec(o_ptr, g_ptr, acc.ptr, inv_l, c.D);
            }
        }
    }.run);
}

pub fn atomWindowSdpa(pool: *Pool, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, bias: metal.Buffer, atom_mask: metal.Buffer, out: metal.Buffer, N_pad: u32, H: u32, D: u32, bias_stride: u32, bias_off: u32) void {
    atomWindowSdpaCommon(pool, q, k, v, g, bias, atom_mask, null, out, N_pad, N_pad, H, D, bias_stride, bias_off, false);
}

pub fn chaiAtomWindowSdpa(pool: *Pool, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, bias: metal.Buffer, atom_mask: metal.Buffer, atom_uid: metal.Buffer, out: metal.Buffer, N_pad: u32, H: u32, D: u32, bias_stride: u32, bias_off: u32) void {
    atomWindowSdpaCommon(pool, q, k, v, g, bias, atom_mask, atom_uid, out, N_pad, N_pad, H, D, bias_stride, bias_off, false);
}

pub fn af3AtomWindowSdpa(pool: *Pool, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, g: metal.Buffer, bias: metal.Buffer, atom_mask: metal.Buffer, out: metal.Buffer, N_pad: u32, N_real: u32, H: u32, D: u32, bias_stride: u32, bias_off: u32) void {
    atomWindowSdpaCommon(pool, q, k, v, g, bias, atom_mask, null, out, N_pad, N_real, H, D, bias_stride, bias_off, true);
}

// ============================================================================
// 9. BioEmu2 Kernels
// ============================================================================

pub fn adalnZeroMapped(pool: *Pool, x_buf: metal.Buffer, cond_buf: metal.Buffer, map_buf: ?metal.Buffer, y_buf: metal.Buffer, rows: u32, dim: u32, cond_stride: u32, alpha_off: u32, beta_off: u32, eps: f32) void {
    const Ctx = struct { x: [*]const f32, cond: [*]const f32, map: ?[*]const u32, y: [*]f32, dim: usize, cs: usize, ao: usize, bo: usize, eps: f32 };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .cond = @ptrCast(@alignCast(cond_buf.ptr)),
        .map = if (map_buf) |m| @ptrCast(@alignCast(m.ptr)) else null,
        .y = @ptrCast(@alignCast(y_buf.ptr)),
        .dim = dim,
        .cs = cond_stride,
        .ao = alpha_off,
        .bo = beta_off,
        .eps = eps,
    };
    const grain: usize = @max(@as(usize, 1), 8192 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(d));
            const ones: Vec8 = @splat(1.0);
            for (s..e) |r| {
                const xr = c.x + r * d;
                const yr = c.y + r * d;
                var sv: Vec8 = @splat(0.0);
                var i: usize = 0;
                while (i + 8 <= d) : (i += 8) sv += xr[i..][0..8].*;
                var sum: f32 = @reduce(.Add, sv);
                while (i < d) : (i += 1) sum += xr[i];
                const mean = sum * inv_d;
                const vm: Vec8 = @splat(mean);
                var vv: Vec8 = @splat(0.0);
                i = 0;
                while (i + 8 <= d) : (i += 8) {
                    const diff = @as(Vec8, xr[i..][0..8].*) - vm;
                    vv = @mulAdd(Vec8, diff, diff, vv);
                }
                var vsum: f32 = @reduce(.Add, vv);
                while (i < d) : (i += 1) {
                    const diff = xr[i] - mean;
                    vsum += diff * diff;
                }
                const inv_std = 1.0 / @sqrt(vsum * inv_d + c.eps);
                const vi: Vec8 = @splat(inv_std);
                const m: usize = if (c.map) |mp| mp[r] else r;
                const cr = c.cond + m * c.cs;
                i = 0;
                while (i + 8 <= d) : (i += 8) {
                    const norm = (@as(Vec8, xr[i..][0..8].*) - vm) * vi;
                    const ao: Vec8 = cr[c.ao + i ..][0..8].*;
                    const bo: Vec8 = cr[c.bo + i ..][0..8].*;
                    yr[i..][0..8].* = @mulAdd(Vec8, norm, ones + ao, bo);
                }
                while (i < d) : (i += 1) {
                    const norm = (xr[i] - mean) * inv_std;
                    yr[i] = norm * (1.0 + cr[c.ao + i]) + cr[c.bo + i];
                }
            }
        }
    }.run);
}

pub fn gatedAddMapped(pool: *Pool, dst_buf: metal.Buffer, src_buf: metal.Buffer, cond_buf: metal.Buffer, map_buf: ?metal.Buffer, rows: u32, dim: u32, cond_stride: u32, gamma_off: u32) void {
    const Ctx = struct { dst: [*]f32, src: [*]const f32, cond: [*]const f32, map: ?[*]const u32, dim: usize, cs: usize, go: usize };
    const ctx: Ctx = .{
        .dst = @ptrCast(@alignCast(dst_buf.ptr)),
        .src = @ptrCast(@alignCast(src_buf.ptr)),
        .cond = @ptrCast(@alignCast(cond_buf.ptr)),
        .map = if (map_buf) |m| @ptrCast(@alignCast(m.ptr)) else null,
        .dim = dim,
        .cs = cond_stride,
        .go = gamma_off,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            for (s..e) |r| {
                const m: usize = if (c.map) |mp| mp[r] else r;
                const gr = c.cond + m * c.cs + c.go;
                const dr = c.dst + r * d;
                const sr = c.src + r * d;
                var i: usize = 0;
                while (i + 8 <= d) : (i += 8) {
                    dr[i..][0..8].* = @mulAdd(Vec8, gr[i..][0..8].*, sr[i..][0..8].*, dr[i..][0..8].*);
                }
                while (i < d) : (i += 1) dr[i] += gr[i] * sr[i];
            }
        }
    }.run);
}

pub fn gatherColsMasked(pool: *Pool, src_buf: metal.Buffer, idx_buf: metal.Buffer, mask_buf: ?metal.Buffer, dst_buf: metal.Buffer, rows: u32, cols: u32, dst_stride: u32, dst_off: u32) void {
    const Ctx = struct { src: [*]const f32, idx: [*]const u32, mask: ?[*]const f32, dst: [*]f32, cols: usize, ds: usize, doff: usize };
    const ctx: Ctx = .{
        .src = @ptrCast(@alignCast(src_buf.ptr)),
        .idx = @ptrCast(@alignCast(idx_buf.ptr)),
        .mask = if (mask_buf) |m| @ptrCast(@alignCast(m.ptr)) else null,
        .dst = @ptrCast(@alignCast(dst_buf.ptr)),
        .cols = cols,
        .ds = dst_stride,
        .doff = dst_off,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, cols)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |r| {
                const dr = c.dst + r * c.ds + c.doff;
                if (c.mask != null and c.mask.?[r] <= 0.5) {
                    @memset(dr[0..c.cols], 0.0);
                } else {
                    const sr = c.src + @as(usize, c.idx[r]) * c.cols;
                    @memcpy(dr[0..c.cols], sr[0..c.cols]);
                }
            }
        }
    }.run);
}

// ============================================================================
// 10. AlphaFold 2 / OpenFold Kernels
// ============================================================================

pub fn af2MsaRowAttn(pool: *Pool, q_buf: metal.Buffer, k_buf: metal.Buffer, v_buf: metal.Buffer, g_buf: metal.Buffer, b_buf: metal.Buffer, mask_buf: metal.Buffer, o_buf: metal.Buffer, S: u32, L: u32, H: u32, D: u32) void {
    const Ctx = struct { q: [*]const f32, k: [*]const f32, v: [*]const f32, g: [*]const f32, b: [*]const f32, m: [*]const f32, o: [*]f32, S: usize, L: usize, H: usize, D: usize, scale: f32 };
    const ctx: Ctx = .{
        .q = @ptrCast(@alignCast(q_buf.ptr)),
        .k = @ptrCast(@alignCast(k_buf.ptr)),
        .v = @ptrCast(@alignCast(v_buf.ptr)),
        .g = @ptrCast(@alignCast(g_buf.ptr)),
        .b = @ptrCast(@alignCast(b_buf.ptr)),
        .m = @ptrCast(@alignCast(mask_buf.ptr)),
        .o = @ptrCast(@alignCast(o_buf.ptr)),
        .S = S,
        .L = L,
        .H = H,
        .D = D,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
    };
    pool.parallelFor(@as(usize, S) * H, 1, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            const hd = c.H * c.D;
            var acc_buf: [256]f32 = undefined;
            if (c.D > acc_buf.len) return;
            const acc = acc_buf[0..c.D];
            var score_buf: [1024]f32 = undefined;

            for (s_idx..e_idx) |idx| {
                const seq = idx / c.H;
                const h = idx % c.H;
                const s_row = seq * c.L;
                for (0..c.L) |i| {
                    const q_off = (s_row + i) * hd + h * c.D;
                    const q_ptr = c.q + q_off;
                    if (c.L <= score_buf.len) {
                        const scores = score_buf[0..c.L];
                        var m_i: f32 = -std.math.inf(f32);
                        for (0..c.L) |k| {
                            const kv_off = (s_row + k) * hd + h * c.D;
                            const m_bias = (1.0 - c.m[s_row + k]) * (-1e9);
                            const sc = dotSimd(q_ptr, c.k + kv_off, c.D) * c.scale + c.b[(i * c.L + k) * c.H + h] + m_bias;
                            scores[k] = sc;
                            if (sc > m_i) m_i = sc;
                        }
                        const l_i = softmaxRowFast(scores, m_i);
                        @memset(acc, 0.0);
                        for (0..c.L) |k| {
                            const p = scores[k];
                            if (p == 0.0) continue;
                            axpySimd(acc.ptr, p, c.v + (s_row + k) * hd + h * c.D, c.D);
                        }
                        const inv_l: f32 = if (l_i > 0.0) (1.0 / l_i) else 0.0;
                        applyGateVec(c.o + q_off, c.g + q_off, acc.ptr, inv_l, c.D);
                        continue;
                    }
                    @memset(acc, 0.0);
                    var m_i: f32 = -std.math.inf(f32);
                    var l_i: f32 = 0.0;
                    for (0..c.L) |k| {
                        const kv_off = (s_row + k) * hd + h * c.D;
                        const m_bias = (1.0 - c.m[s_row + k]) * (-1e9);
                        const score = dotSimd(q_ptr, c.k + kv_off, c.D) * c.scale + c.b[(i * c.L + k) * c.H + h] + m_bias;
                        const v_ptr = c.v + kv_off;
                        if (score > m_i) {
                            const alpha: f32 = if (m_i == -std.math.inf(f32)) 0.0 else @exp(m_i - score);
                            l_i = l_i * alpha + 1.0;
                            scaleAddSimd(acc.ptr, alpha, v_ptr, c.D);
                            m_i = score;
                        } else if (score > -std.math.inf(f32)) {
                            const prob = @exp(score - m_i);
                            l_i += prob;
                            axpySimd(acc.ptr, prob, v_ptr, c.D);
                        }
                    }
                    const inv_l: f32 = if (l_i > 0.0) (1.0 / l_i) else 0.0;
                    applyGateVec(c.o + q_off, c.g + q_off, acc.ptr, inv_l, c.D);
                }
            }
        }
    }.run);
}

pub fn af2MsaColAttn(pool: *Pool, q_buf: metal.Buffer, k_buf: metal.Buffer, v_buf: metal.Buffer, g_buf: metal.Buffer, mask_buf: metal.Buffer, o_buf: metal.Buffer, S: u32, L: u32, H: u32, D: u32) void {
    const Ctx = struct { q: [*]const f32, k: [*]const f32, v: [*]const f32, g: [*]const f32, m: [*]const f32, o: [*]f32, S: usize, L: usize, H: usize, D: usize, scale: f32 };
    const ctx: Ctx = .{
        .q = @ptrCast(@alignCast(q_buf.ptr)),
        .k = @ptrCast(@alignCast(k_buf.ptr)),
        .v = @ptrCast(@alignCast(v_buf.ptr)),
        .g = @ptrCast(@alignCast(g_buf.ptr)),
        .m = @ptrCast(@alignCast(mask_buf.ptr)),
        .o = @ptrCast(@alignCast(o_buf.ptr)),
        .S = S,
        .L = L,
        .H = H,
        .D = D,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
    };
    pool.parallelFor(@as(usize, L) * H, 1, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            const hd = c.H * c.D;
            var acc_buf: [256]f32 = undefined;
            if (c.D > acc_buf.len) return;
            const acc = acc_buf[0..c.D];

            for (s_idx..e_idx) |idx| {
                const i = idx / c.H;
                const h = idx % c.H;
                for (0..c.S) |seq| {
                    const q_off = (seq * c.L + i) * hd + h * c.D;
                    const q_ptr = c.q + q_off;
                    @memset(acc, 0.0);
                    var m_i: f32 = -std.math.inf(f32);
                    var l_i: f32 = 0.0;
                    for (0..c.S) |k| {
                        const kv_off = (k * c.L + i) * hd + h * c.D;
                        const m_bias = (1.0 - c.m[k * c.L + i]) * (-1e9);
                        const score = dotSimd(q_ptr, c.k + kv_off, c.D) * c.scale + m_bias;
                        const v_ptr = c.v + kv_off;
                        if (score > m_i) {
                            const alpha: f32 = if (m_i == -std.math.inf(f32)) 0.0 else @exp(m_i - score);
                            l_i = l_i * alpha + 1.0;
                            scaleAddSimd(acc.ptr, alpha, v_ptr, c.D);
                            m_i = score;
                        } else if (score > -std.math.inf(f32)) {
                            const prob = @exp(score - m_i);
                            l_i += prob;
                            axpySimd(acc.ptr, prob, v_ptr, c.D);
                        }
                    }
                    const inv_l: f32 = if (l_i > 0.0) (1.0 / l_i) else 0.0;
                    for (0..c.D) |d| c.o[q_off + d] = sigmoid(c.g[q_off + d]) * (acc[d] * inv_l);
                }
            }
        }
    }.run);
}

pub fn af2MaskedColMean(pool: *Pool, x_buf: metal.Buffer, mask_buf: metal.Buffer, y_buf: metal.Buffer, S: u32, L: u32, C: u32) void {
    const Ctx = struct { x: [*]const f32, m: [*]const f32, y: [*]f32, S: usize, L: usize, C: usize };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .m = @ptrCast(@alignCast(mask_buf.ptr)),
        .y = @ptrCast(@alignCast(y_buf.ptr)),
        .S = S,
        .L = L,
        .C = C,
    };
    pool.parallelFor(L, 1, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            for (s_idx..e_idx) |i| {
                const yr = c.y + i * c.C;
                @memset(yr[0..c.C], 0.0);
                var msum: f32 = 0.0;
                for (0..c.S) |seq| {
                    const mv = c.m[seq * c.L + i];
                    msum += mv;
                    if (mv != 0.0) axpySimd(yr, mv, c.x + (seq * c.L + i) * c.C, c.C);
                }
                const inv = 1.0 / (msum + 1e-10);
                for (0..c.C) |ch| yr[ch] *= inv;
            }
        }
    }.run);
}

pub fn af2GlobalColSdpa(pool: *Pool, q_buf: metal.Buffer, k_buf: metal.Buffer, v_buf: metal.Buffer, g_buf: metal.Buffer, mask_buf: metal.Buffer, o_buf: metal.Buffer, S: u32, L: u32, H: u32, D: u32) void {
    const Ctx = struct { q: [*]const f32, k: [*]const f32, v: [*]const f32, g: [*]const f32, m: [*]const f32, o: [*]f32, S: usize, L: usize, H: usize, D: usize, scale: f32 };
    const ctx: Ctx = .{
        .q = @ptrCast(@alignCast(q_buf.ptr)),
        .k = @ptrCast(@alignCast(k_buf.ptr)),
        .v = @ptrCast(@alignCast(v_buf.ptr)),
        .g = @ptrCast(@alignCast(g_buf.ptr)),
        .m = @ptrCast(@alignCast(mask_buf.ptr)),
        .o = @ptrCast(@alignCast(o_buf.ptr)),
        .S = S,
        .L = L,
        .H = H,
        .D = D,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
    };
    pool.parallelFor(@as(usize, L) * H, 1, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            const hd = c.H * c.D;
            var acc_buf: [256]f32 = undefined;
            if (c.D > acc_buf.len) return;
            const acc = acc_buf[0..c.D];

            for (s_idx..e_idx) |idx| {
                const i = idx / c.H;
                const h = idx % c.H;
                const q_ptr = c.q + i * hd + h * c.D;
                @memset(acc, 0.0);
                var m_i: f32 = -std.math.inf(f32);
                var l_i: f32 = 0.0;
                for (0..c.S) |seq| {
                    const kv_off = (seq * c.L + i) * c.D;
                    const m_bias = (1.0 - c.m[seq * c.L + i]) * (-1e9);
                    const score = dotSimd(q_ptr, c.k + kv_off, c.D) * c.scale + m_bias;
                    const v_ptr = c.v + kv_off;
                    if (score > m_i) {
                        const alpha: f32 = if (m_i == -std.math.inf(f32)) 0.0 else @exp(m_i - score);
                        l_i = l_i * alpha + 1.0;
                        scaleAddSimd(acc.ptr, alpha, v_ptr, c.D);
                        m_i = score;
                    } else if (score > -std.math.inf(f32)) {
                        const prob = @exp(score - m_i);
                        l_i += prob;
                        axpySimd(acc.ptr, prob, v_ptr, c.D);
                    }
                }
                const inv_l: f32 = if (l_i > 0.0) (1.0 / l_i) else 0.0;
                for (0..c.D) |d| acc[d] *= inv_l;
                for (0..c.S) |seq| {
                    const out_off = (seq * c.L + i) * hd + h * c.D;
                    for (0..c.D) |d| c.o[out_off + d] = sigmoid(c.g[out_off + d]) * acc[d];
                }
            }
        }
    }.run);
}

pub fn af2OpmRaw(pool: *Pool, a_buf: metal.Buffer, b_buf: metal.Buffer, mask_buf: metal.Buffer, o_buf: metal.Buffer, norm_buf: metal.Buffer, S: u32, L: u32, C: u32) void {
    const Ctx = struct { a: [*]const f32, b: [*]const f32, m: [*]const f32, o: [*]f32, norm: [*]f32, S: usize, L: usize, C: usize };
    const ctx: Ctx = .{
        .a = @ptrCast(@alignCast(a_buf.ptr)),
        .b = @ptrCast(@alignCast(b_buf.ptr)),
        .m = @ptrCast(@alignCast(mask_buf.ptr)),
        .o = @ptrCast(@alignCast(o_buf.ptr)),
        .norm = @ptrCast(@alignCast(norm_buf.ptr)),
        .S = S,
        .L = L,
        .C = C,
    };
    pool.parallelFor(@as(usize, L) * L, 1, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            const CC = c.C * c.C;
            for (s_idx..e_idx) |ij| {
                const i = ij / c.L;
                const j = ij % c.L;
                const dst = c.o + ij * CC;
                @memset(dst[0..CC], 0.0);
                var den: f32 = 0.0;
                for (0..c.S) |seq| {
                    const mi = c.m[seq * c.L + i];
                    const mj = c.m[seq * c.L + j];
                    const mij = mi * mj;
                    if (mij == 0.0) continue;
                    den += mij;
                    const ar = c.a + (seq * c.L + i) * c.C;
                    const br = c.b + (seq * c.L + j) * c.C;
                    for (0..c.C) |cc| axpySimd(dst + cc * c.C, ar[cc] * mij, br, c.C);
                }
                c.norm[ij] = den + 1e-3;
            }
        }
    }.run);
}

pub fn af2DivAddPair(pool: *Pool, z_buf: metal.Buffer, y_buf: metal.Buffer, norm_buf: metal.Buffer, L: u32, C: u32) void {
    const Ctx = struct { z: [*]f32, y: [*]const f32, norm: [*]const f32, C: usize };
    const ctx: Ctx = .{
        .z = @ptrCast(@alignCast(z_buf.ptr)),
        .y = @ptrCast(@alignCast(y_buf.ptr)),
        .norm = @ptrCast(@alignCast(norm_buf.ptr)),
        .C = C,
    };
    const pairs = @as(usize, L) * L;
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, C)));
    pool.parallelFor(pairs, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |ij| {
                axpySimd(c.z + ij * c.C, 1.0 / c.norm[ij], c.y + ij * c.C, c.C);
            }
        }
    }.run);
}

pub fn af2PtsGlobal(pool: *Pool, proj_buf: metal.Buffer, rig_buf: metal.Buffer, out_buf: metal.Buffer, L: u32, H: u32, P: u32, stride: u32, off: u32, is_multimer: bool) void {
    const Ctx = struct { proj: [*]const f32, rig: [*]const f32, out: [*]f32, H: usize, P: usize, stride: usize, off: usize, is_m: bool };
    const ctx: Ctx = .{
        .proj = @ptrCast(@alignCast(proj_buf.ptr)),
        .rig = @ptrCast(@alignCast(rig_buf.ptr)),
        .out = @ptrCast(@alignCast(out_buf.ptr)),
        .H = H,
        .P = P,
        .stride = stride,
        .off = off,
        .is_m = is_multimer,
    };
    pool.parallelFor(L, 4, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const hp = c.H * c.P;
            for (s..e) |i| {
                const src = c.proj + i * c.stride + c.off;
                const r = c.rig + i * 12;
                for (0..c.H) |h| {
                    for (0..c.P) |pt| {
                        var lx: f32 = undefined;
                        var ly: f32 = undefined;
                        var lz: f32 = undefined;
                        if (!c.is_m) {
                            const idx = h * c.P + pt;
                            lx = src[idx];
                            ly = src[hp + idx];
                            lz = src[2 * hp + idx];
                        } else {
                            const base = h * 3 * c.P;
                            lx = src[base + pt];
                            ly = src[base + c.P + pt];
                            lz = src[base + 2 * c.P + pt];
                        }
                        const dst = c.out + ((i * c.H + h) * c.P + pt) * 3;
                        dst[0] = r[0] * lx + r[1] * ly + r[2] * lz + r[9];
                        dst[1] = r[3] * lx + r[4] * ly + r[5] * lz + r[10];
                        dst[2] = r[6] * lx + r[7] * ly + r[8] * lz + r[11];
                    }
                }
            }
        }
    }.run);
}

pub fn af2IpaAttn(pool: *Pool, q_sc_buf: metal.Buffer, k_sc_buf: metal.Buffer, q_pt_buf: metal.Buffer, k_pt_buf: metal.Buffer, b2d_buf: metal.Buffer, pw_buf: metal.Buffer, seq_mask_buf: metal.Buffer, attn_buf: metal.Buffer, params: gpu.Af2IpaAttnParams) void {
    const Ctx = struct {
        q_sc: [*]const f32,
        k_sc: [*]const f32,
        q_pt: [*]const f32,
        k_pt: [*]const f32,
        b2d: [*]const f32,
        pw: [*]const f32,
        sm: [*]const f32,
        attn: [*]f32,
        p: gpu.Af2IpaAttnParams,
    };
    const ctx: Ctx = .{
        .q_sc = @ptrCast(@alignCast(q_sc_buf.ptr)),
        .k_sc = @ptrCast(@alignCast(k_sc_buf.ptr)),
        .q_pt = @ptrCast(@alignCast(q_pt_buf.ptr)),
        .k_pt = @ptrCast(@alignCast(k_pt_buf.ptr)),
        .b2d = @ptrCast(@alignCast(b2d_buf.ptr)),
        .pw = @ptrCast(@alignCast(pw_buf.ptr)),
        .sm = @ptrCast(@alignCast(seq_mask_buf.ptr)),
        .attn = @ptrCast(@alignCast(attn_buf.ptr)),
        .p = params,
    };
    pool.parallelFor(@as(usize, params.L) * params.H, 1, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            const L: usize = c.p.L;
            const H: usize = c.p.H;
            const Cs: usize = c.p.Cs;
            const Pq3: usize = @as(usize, c.p.Pq) * 3;
            const inv_sqrt3: f32 = 0.5773502691896258;
            for (s_idx..e_idx) |idx| {
                const q = idx / H;
                const h = idx % H;
                const q_s = c.q_sc + q * c.p.q_stride + h * c.p.q_head_stride;
                const q_p = c.q_pt + (q * H + h) * Pq3;
                const w_h = c.pw[h];
                const mq = c.sm[q];

                var mx: f32 = -std.math.inf(f32);
                for (0..L) |k| {
                    const k_s = c.k_sc + k * c.p.k_stride + c.p.k_off + h * c.p.k_head_stride;
                    var sc: f32 = 0.0;
                    for (0..Cs) |cc| sc += (q_s[cc] * c.p.q_scale) * k_s[cc];
                    const k_p = c.k_pt + (k * H + h) * Pq3;
                    var d2: f32 = 0.0;
                    for (0..Pq3) |j| {
                        const diff = q_p[j] - k_p[j];
                        d2 += diff * diff;
                    }
                    const s_val = (sc + c.b2d[(q * L + k) * H + h] - 0.5 * w_h * d2 - 1e5 * (1.0 - mq * c.sm[k])) * inv_sqrt3;
                    c.attn[(q * L + k) * H + h] = s_val;
                    mx = @max(mx, s_val);
                }
                var sum: f32 = 0.0;
                for (0..L) |k| {
                    const ev = @exp(c.attn[(q * L + k) * H + h] - mx);
                    c.attn[(q * L + k) * H + h] = ev;
                    sum += ev;
                }
                const inv: f32 = if (sum > 0.0) (1.0 / sum) else 0.0;
                for (0..L) |k| c.attn[(q * L + k) * H + h] *= inv;
            }
        }
    }.run);
}

pub fn af2IpaOut(pool: *Pool, attn_buf: metal.Buffer, v_sc_buf: metal.Buffer, v_pt_buf: metal.Buffer, z_buf: metal.Buffer, rig_buf: metal.Buffer, fin_buf: metal.Buffer, params: gpu.Af2IpaOutParams) void {
    const Ctx = struct {
        attn: [*]const f32,
        v_sc: [*]const f32,
        v_pt: [*]const f32,
        z: [*]const f32,
        rig: [*]const f32,
        fin: [*]f32,
        p: gpu.Af2IpaOutParams,
    };
    const ctx: Ctx = .{
        .attn = @ptrCast(@alignCast(attn_buf.ptr)),
        .v_sc = @ptrCast(@alignCast(v_sc_buf.ptr)),
        .v_pt = @ptrCast(@alignCast(v_pt_buf.ptr)),
        .z = @ptrCast(@alignCast(z_buf.ptr)),
        .rig = @ptrCast(@alignCast(rig_buf.ptr)),
        .fin = @ptrCast(@alignCast(fin_buf.ptr)),
        .p = params,
    };
    pool.parallelFor(params.L, 1, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            const L: usize = c.p.L;
            const H: usize = c.p.H;
            const Cs: usize = c.p.Cs;
            const Pv: usize = c.p.Pv;
            const Cz: usize = c.p.Cz;
            const n_sc = H * Cs;
            const n_pt = H * Pv;
            const n_pair = H * Cz;
            const fw = n_sc + 4 * n_pt + n_pair;

            for (s_idx..e_idx) |q| {
                const out = c.fin + q * fw;
                @memset(out[0..fw], 0.0);
                // Scalar outputs
                for (0..H) |h| {
                    const out_h = out + h * Cs;
                    for (0..L) |k| {
                        const a = c.attn[(q * L + k) * H + h];
                        const vs = c.v_sc + k * c.p.v_stride + c.p.v_off + h * c.p.v_head_stride;
                        axpySimd(out_h, a, vs, Cs);
                    }
                }
                // Point outputs
                const r = c.rig + q * 12;
                for (0..H) |h| {
                    for (0..Pv) |pt| {
                        var gx: f32 = 0.0;
                        var gy: f32 = 0.0;
                        var gz: f32 = 0.0;
                        for (0..L) |k| {
                            const a = c.attn[(q * L + k) * H + h];
                            const vp = c.v_pt + ((k * H + h) * Pv + pt) * 3;
                            gx += a * vp[0];
                            gy += a * vp[1];
                            gz += a * vp[2];
                        }
                        const dx = gx - r[9];
                        const dy = gy - r[10];
                        const dz = gz - r[11];
                        const lx = r[0] * dx + r[3] * dy + r[6] * dz;
                        const ly = r[1] * dx + r[4] * dy + r[7] * dz;
                        const lz = r[2] * dx + r[5] * dy + r[8] * dz;
                        const hp = h * Pv + pt;
                        out[n_sc + hp] = lx;
                        out[n_sc + n_pt + hp] = ly;
                        out[n_sc + 2 * n_pt + hp] = lz;
                        out[n_sc + 3 * n_pt + hp] = @sqrt(@max(lx * lx + ly * ly + lz * lz, 1e-8));
                    }
                }
                // Pair outputs
                const pair_out = out + n_sc + 4 * n_pt;
                for (0..H) |h| {
                    const oh = pair_out + h * Cz;
                    for (0..L) |k| {
                        const a = c.attn[(q * L + k) * H + h];
                        axpySimd(oh, a, c.z + (q * L + k) * Cz, Cz);
                    }
                }
            }
        }
    }.run);
}

pub fn af2RigidUpdate(pool: *Pool, rig_buf: metal.Buffer, upd_buf: metal.Buffer, L: u32) void {
    const Ctx = struct { rig: [*]f32, upd: [*]const f32 };
    const ctx: Ctx = .{
        .rig = @ptrCast(@alignCast(rig_buf.ptr)),
        .upd = @ptrCast(@alignCast(upd_buf.ptr)),
    };
    pool.parallelFor(L, 64, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |i| {
                const u = c.upd + i * 6;
                var w: f32 = 1.0;
                var x = u[0];
                var y = u[1];
                var z = u[2];
                const inv = 1.0 / @sqrt(@max(@as(f32, 1e-12), w * w + x * x + y * y + z * z));
                w *= inv;
                x *= inv;
                y *= inv;
                z *= inv;
                const U = [9]f32{
                    1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
                    2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
                    2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y),
                };
                const r = c.rig + i * 12;
                var R: [9]f32 = undefined;
                @memcpy(&R, r[0..9]);
                const t_old = [3]f32{ r[9], r[10], r[11] };
                for (0..3) |row| {
                    for (0..3) |col| {
                        r[row * 3 + col] = R[row * 3 + 0] * U[col] + R[row * 3 + 1] * U[3 + col] + R[row * 3 + 2] * U[6 + col];
                    }
                }
                r[9] = R[0] * u[3] + R[1] * u[4] + R[2] * u[5] + t_old[0];
                r[10] = R[3] * u[3] + R[4] * u[4] + R[5] * u[5] + t_old[1];
                r[11] = R[6] * u[3] + R[7] * u[4] + R[8] * u[5] + t_old[2];
            }
        }
    }.run);
}

// ============================================================================
// 11. ESMFold2 Kernels
// ============================================================================

pub fn ef2PairJoin(pool: *Pool, s_buf: metal.Buffer, out_buf: metal.Buffer, T: u32, C: u32) void {
    const Ctx = struct { s: [*]const f32, out: [*]f32, T: usize, C: usize };
    const ctx: Ctx = .{
        .s = @ptrCast(@alignCast(s_buf.ptr)),
        .out = @ptrCast(@alignCast(out_buf.ptr)),
        .T = T,
        .C = C,
    };
    pool.parallelFor(T, 1, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            const C_u = c.C;
            for (s_idx..e_idx) |i| {
                const si = c.s + i * C_u;
                for (0..c.T) |j| {
                    const sj = c.s + j * C_u;
                    const o = c.out + (i * c.T + j) * (2 * C_u);
                    var ch: usize = 0;
                    while (ch + 8 <= C_u) : (ch += 8) {
                        const va: Vec8 = si[ch..][0..8].*;
                        const vb: Vec8 = sj[ch..][0..8].*;
                        o[ch..][0..8].* = va * vb;
                        o[C_u + ch ..][0..8].* = va - vb;
                    }
                    while (ch < C_u) : (ch += 1) {
                        o[ch] = si[ch] * sj[ch];
                        o[C_u + ch] = si[ch] - sj[ch];
                    }
                }
            }
        }
    }.run);
}

pub fn ef2RmsModulate(pool: *Pool, x_buf: metal.Buffer, mod_buf: metal.Buffer, y_buf: metal.Buffer, rows: u32, dim: u32, mod_stride: u32, shift_off: u32, scale_off: u32, eps: f32) void {
    const Ctx = struct { x: [*]const f32, mod: [*]const f32, y: [*]f32, dim: usize, ms: usize, sh: usize, sc: usize, eps: f32 };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .mod = @ptrCast(@alignCast(mod_buf.ptr)),
        .y = @ptrCast(@alignCast(y_buf.ptr)),
        .dim = dim,
        .ms = mod_stride,
        .sh = shift_off,
        .sc = scale_off,
        .eps = eps,
    };
    const grain: usize = @max(@as(usize, 1), 8192 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            const d = c.dim;
            const fd: f32 = @floatFromInt(d);
            for (s_idx..e_idx) |r| {
                const xr = c.x + r * d;
                const mr = c.mod + r * c.ms;
                const yr = c.y + r * d;
                var sq: f32 = 0.0;
                for (0..d) |i| sq += xr[i] * xr[i];
                const inv = 1.0 / @sqrt(sq / fd + c.eps);
                for (0..d) |i| yr[i] = xr[i] * inv * (1.0 + mr[c.sc + i]) + mr[c.sh + i];
            }
        }
    }.run);
}

pub fn ef2SwaQkNormRope(pool: *Pool, qkv_buf: metal.Buffer, cos_buf: metal.Buffer, sin_buf: metal.Buffer, A: u32, H: u32, D: u32, eps: f32, round_bf16: bool) void {
    const Ctx = struct { qkv: [*]f32, cos: [*]const f32, sin: [*]const f32, H: usize, D: usize, eps: f32, rbf16: bool };
    const ctx: Ctx = .{
        .qkv = @ptrCast(@alignCast(qkv_buf.ptr)),
        .cos = @ptrCast(@alignCast(cos_buf.ptr)),
        .sin = @ptrCast(@alignCast(sin_buf.ptr)),
        .H = H,
        .D = D,
        .eps = eps,
        .rbf16 = round_bf16,
    };
    pool.parallelFor(A, 4, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            const C_u = c.H * c.D;
            const half_d = c.D / 2;
            const fd: f32 = @floatFromInt(c.D);
            var q_tmp: [256]f32 = undefined;
            var k_tmp: [256]f32 = undefined;
            if (c.D > q_tmp.len) return;

            for (s_idx..e_idx) |a| {
                const cos_r = c.cos + a * half_d;
                const sin_r = c.sin + a * half_d;
                for (0..c.H) |h| {
                    const base = c.qkv + a * (3 * C_u) + h * c.D;
                    var sq_q: f32 = 0.0;
                    var sq_k: f32 = 0.0;
                    for (0..c.D) |d| {
                        sq_q += base[d] * base[d];
                        sq_k += base[C_u + d] * base[C_u + d];
                    }
                    const inv_q = 1.0 / @sqrt(sq_q / fd + c.eps);
                    const inv_k = 1.0 / @sqrt(sq_k / fd + c.eps);
                    for (0..c.D) |d| {
                        q_tmp[d] = base[d] * inv_q;
                        k_tmp[d] = base[C_u + d] * inv_k;
                    }
                    for (0..half_d) |d| {
                        const cs = cos_r[d];
                        const sn = sin_r[d];
                        var q0 = q_tmp[d] * cs - q_tmp[d + half_d] * sn;
                        var q1 = q_tmp[d + half_d] * cs + q_tmp[d] * sn;
                        var k0 = k_tmp[d] * cs - k_tmp[d + half_d] * sn;
                        var k1 = k_tmp[d + half_d] * cs + k_tmp[d] * sn;
                        if (c.rbf16) {
                            q0 = ef2Bf16Round(q0);
                            q1 = ef2Bf16Round(q1);
                            k0 = ef2Bf16Round(k0);
                            k1 = ef2Bf16Round(k1);
                        }
                        base[d] = q0;
                        base[d + half_d] = q1;
                        base[C_u + d] = k0;
                        base[C_u + d + half_d] = k1;
                    }
                    if (c.rbf16) {
                        for (0..c.D) |d| base[2 * C_u + d] = ef2Bf16Round(base[2 * C_u + d]);
                    }
                }
            }
        }
    }.run);
}

pub fn ef2SwaAttn(pool: *Pool, qkv_buf: metal.Buffer, atom_mask_buf: metal.Buffer, atom_rank_buf: metal.Buffer, out_buf: metal.Buffer, A: u32, H: u32, D: u32, hw: u32) void {
    const Ctx = struct { qkv: [*]const f32, am: [*]const f32, rank: [*]const u32, o: [*]f32, A: usize, H: usize, D: usize, hw: usize, scale: f32 };
    const ctx: Ctx = .{
        .qkv = @ptrCast(@alignCast(qkv_buf.ptr)),
        .am = @ptrCast(@alignCast(atom_mask_buf.ptr)),
        .rank = @ptrCast(@alignCast(atom_rank_buf.ptr)),
        .o = @ptrCast(@alignCast(out_buf.ptr)),
        .A = A,
        .H = H,
        .D = D,
        .hw = hw,
        .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
    };
    pool.parallelFor(@as(usize, A) * H, 4, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            const C_u = c.H * c.D;
            const hw_i: i64 = @intCast(c.hw);
            var acc_buf: [256]f32 = undefined;
            if (c.D > acc_buf.len) return;
            const acc = acc_buf[0..c.D];

            for (s_idx..e_idx) |idx| {
                const a = idx / c.H;
                const h = idx % c.H;
                const o_row = c.o + a * C_u + h * c.D;
                if (c.am[a] == 0.0) {
                    @memset(o_row[0..c.D], 0.0);
                    continue;
                }
                const q_ptr = c.qkv + a * (3 * C_u) + h * c.D;
                const rq: i64 = c.rank[a];
                const j_lo: usize = if (a > c.hw) a - c.hw else 0;
                const j_hi: usize = @min(c.A, a + c.hw + 1);
                @memset(acc, 0.0);
                var m: f32 = -std.math.inf(f32);
                var l: f32 = 0.0;
                for (j_lo..j_hi) |j| {
                    if (c.am[j] == 0.0) continue;
                    const rk: i64 = c.rank[j];
                    if (@abs(rk - rq) > hw_i) continue;
                    const kb = c.qkv + j * (3 * C_u) + h * c.D;
                    const dot = dotSimd(q_ptr, kb + C_u, c.D) * c.scale;
                    if (dot > m) {
                        const corr: f32 = if (m == -std.math.inf(f32)) 0.0 else @exp(m - dot);
                        l = l * corr + 1.0;
                        scaleAddSimd(acc.ptr, corr, kb + 2 * C_u, c.D);
                        m = dot;
                    } else if (dot > -std.math.inf(f32)) {
                        const w = @exp(dot - m);
                        l += w;
                        axpySimd(acc.ptr, w, kb + 2 * C_u, c.D);
                    }
                }
                const inv: f32 = if (l > 0.0) (1.0 / l) else 0.0;
                for (0..c.D) |d| o_row[d] = acc[d] * inv;
            }
        }
    }.run);
}

pub fn ef2RowAttnPool(pool: *Pool, scores_buf: metal.Buffer, z_buf: metal.Buffer, pooled_buf: metal.Buffer, T: u32, C: u32) void {
    const Ctx = struct { sc: [*]const f32, z: [*]const f32, out: [*]f32, T: usize, C: usize };
    const ctx: Ctx = .{
        .sc = @ptrCast(@alignCast(scores_buf.ptr)),
        .z = @ptrCast(@alignCast(z_buf.ptr)),
        .out = @ptrCast(@alignCast(pooled_buf.ptr)),
        .T = T,
        .C = C,
    };
    pool.parallelFor(T, 1, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            for (s_idx..e_idx) |i| {
                const scr = c.sc + i * c.T;
                var mx: f32 = -std.math.inf(f32);
                for (0..c.T) |j| mx = @max(mx, scr[j]);
                var sum: f32 = 0.0;
                for (0..c.T) |j| sum += @exp(scr[j] - mx);
                const inv = 1.0 / @max(sum, 1e-30);
                const orow = c.out + i * c.C;
                @memset(orow[0..c.C], 0.0);
                for (0..c.T) |j| {
                    axpySimd(orow, @exp(scr[j] - mx) * inv, c.z + (i * c.T + j) * c.C, c.C);
                }
            }
        }
    }.run);
}

pub fn ef2PlddtAtom(pool: *Pool, single_ln_buf: metal.Buffer, atom_to_tok_buf: metal.Buffer, atom_slot_buf: metal.Buffer, plddt_w_buf: metal.Buffer, out_plddt_buf: metal.Buffer, A: u32, D: u32, n_bins: u32) void {
    const Ctx = struct { s: [*]const f32, a2t: [*]const u32, slot: [*]const u32, w: [*]const f32, o: [*]f32, D: usize, nb: usize };
    const ctx: Ctx = .{
        .s = @ptrCast(@alignCast(single_ln_buf.ptr)),
        .a2t = @ptrCast(@alignCast(atom_to_tok_buf.ptr)),
        .slot = @ptrCast(@alignCast(atom_slot_buf.ptr)),
        .w = @ptrCast(@alignCast(plddt_w_buf.ptr)),
        .o = @ptrCast(@alignCast(out_plddt_buf.ptr)),
        .D = D,
        .nb = n_bins,
    };
    pool.parallelFor(A, 8, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            var logits: [64]f32 = undefined;
            if (c.nb > logits.len) return;
            for (s_idx..e_idx) |a| {
                const tok: usize = c.a2t[a];
                const sl: usize = c.slot[a];
                const sr = c.s + tok * c.D;
                const wb = c.w + sl * c.D * c.nb;
                @memset(logits[0..c.nb], 0.0);
                for (0..c.D) |d| axpySimd(&logits, sr[d], wb + d * c.nb, c.nb);
                var mx: f32 = -std.math.inf(f32);
                for (0..c.nb) |b| mx = @max(mx, logits[b]);
                var tot: f32 = 0.0;
                var exp_val: f32 = 0.0;
                const fnb: f32 = @floatFromInt(c.nb);
                for (0..c.nb) |b| {
                    const wt = @exp(logits[b] - mx);
                    tot += wt;
                    exp_val += wt * ((@as(f32, @floatFromInt(b)) + 0.5) / fnb);
                }
                c.o[a] = exp_val / @max(tot, 1e-30);
            }
        }
    }.run);
}

// ============================================================================
// 12. Chai-1 Specialized Kernels
// ============================================================================

pub fn chaiAtomPairInit(
    pool: *Pool,
    ref_pos_buf: metal.Buffer,
    atom_mask_buf: metal.Buffer,
    atom_uid_buf: metal.Buffer,
    w_ap_buf: metal.Buffer,
    b_ap_buf: metal.Buffer,
    c_q_buf: metal.Buffer,
    c_k_buf: metal.Buffer,
    z_p_buf: ?metal.Buffer,
    atom_tok_buf: metal.Buffer,
    out_p_buf: metal.Buffer,
    N_pad: u32,
    T: u32,
    atom_z: u32,
) void {
    const Ctx = struct {
        rp: [*]const f32,
        am: [*]const f32,
        uid: [*]const u32,
        wap: [*]const f32,
        bap: [*]const f32,
        cq: [*]const f32,
        ck: [*]const f32,
        zp: ?[*]const f32,
        atok: [*]const u32,
        p: [*]f32,
        N_pad: usize,
        T: usize,
        az: usize,
    };
    const ctx: Ctx = .{
        .rp = @ptrCast(@alignCast(ref_pos_buf.ptr)),
        .am = @ptrCast(@alignCast(atom_mask_buf.ptr)),
        .uid = @ptrCast(@alignCast(atom_uid_buf.ptr)),
        .wap = @ptrCast(@alignCast(w_ap_buf.ptr)),
        .bap = @ptrCast(@alignCast(b_ap_buf.ptr)),
        .cq = @ptrCast(@alignCast(c_q_buf.ptr)),
        .ck = @ptrCast(@alignCast(c_k_buf.ptr)),
        .zp = if (z_p_buf) |z| @ptrCast(@alignCast(z.ptr)) else null,
        .atok = @ptrCast(@alignCast(atom_tok_buf.ptr)),
        .p = @ptrCast(@alignCast(out_p_buf.ptr)),
        .N_pad = N_pad,
        .T = T,
        .az = atom_z,
    };
    pool.parallelFor(N_pad, 4, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const n_i: i64 = @intCast(c.N_pad);
            const edges = [10]f32{ 0.0, 1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 64.0, 144.0, 256.0 };
            for (s..e) |q| {
                const k_base: i64 = @as(i64, @intCast(q / 32)) * 32 - 48;
                const qx = c.rp[q * 3 + 0];
                const qy = c.rp[q * 3 + 1];
                const qz = c.rp[q * 3 + 2];
                const q_ok = c.am[q] > 0.5;
                const q_uid = c.uid[q];
                const tq: usize = c.atok[q];
                const cqr = c.cq + q * c.az;
                for (0..128) |t| {
                    const k_raw = k_base + @as(i64, @intCast(t));
                    const in_bounds = (k_raw >= 0 and k_raw < n_i);
                    const kw: usize = @intCast(@mod(k_raw, n_i));
                    const dx = qx - c.rp[kw * 3 + 0];
                    const dy = qy - c.rp[kw * 3 + 1];
                    const dz = qz - c.rp[kw * 3 + 2];
                    const sq = dx * dx + dy * dy + dz * dz;
                    const valid = in_bounds and q_ok and (c.am[kw] > 0.5) and (q_uid == c.uid[kw]);
                    var bin: usize = 0;
                    for (edges) |ed| {
                        if (sq > ed) bin += 1;
                    }
                    if (!valid) bin = 11;
                    const inv_sq = 1.0 / (1.0 + sq);
                    const ckr = c.ck + kw * c.az;
                    const dst = c.p + (q * 128 + t) * c.az;
                    const zpr_opt: ?[*]const f32 = if (c.zp) |zp| (zp + (tq * c.T + @as(usize, c.atok[kw])) * c.az) else null;
                    for (0..c.az) |ch| {
                        const wc = c.wap + ch * 14;
                        var val = c.bap[ch] + wc[bin] + wc[12] * inv_sq + (if (valid) wc[13] else 0.0);
                        val += cqr[ch] + ckr[ch];
                        if (zpr_opt) |zpr| val += zpr[ch];
                        dst[ch] = val;
                    }
                }
            }
        }
    }.run);
}

pub fn chaiAdalnRaw(pool: *Pool, x_buf: metal.Buffer, ss_buf: metal.Buffer, y_buf: metal.Buffer, rows: u32, dim: u32, eps: f32) void {
    const Ctx = struct { x: [*]const f32, ss: [*]const f32, y: [*]f32, dim: usize, eps: f32 };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .ss = @ptrCast(@alignCast(ss_buf.ptr)),
        .y = @ptrCast(@alignCast(y_buf.ptr)),
        .dim = dim,
        .eps = eps,
    };
    const grain: usize = @max(@as(usize, 1), 8192 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const d = c.dim;
            const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(d));
            for (s..e) |r| {
                const xr = c.x + r * d;
                const ssr = c.ss + r * (2 * d);
                const yr = c.y + r * d;
                var sum: f32 = 0.0;
                for (0..d) |i| sum += xr[i];
                const mean = sum * inv_d;
                var vsum: f32 = 0.0;
                for (0..d) |i| {
                    const diff = xr[i] - mean;
                    vsum += diff * diff;
                }
                const inv_std = 1.0 / @sqrt(vsum * inv_d + c.eps);
                for (0..d) |i| yr[i] = (xr[i] - mean) * inv_std * (ssr[i] + 1.0) + ssr[d + i];
            }
        }
    }.run);
}

pub fn chaiOpm8Head(pool: *Pool, a_buf: metal.Buffer, b_buf: metal.Buffer, out_buf: metal.Buffer, S: u32, T: u32) void {
    const Ctx = struct { a: [*]const f32, b: [*]const f32, o: [*]f32, S: usize, T: usize };
    const ctx: Ctx = .{
        .a = @ptrCast(@alignCast(a_buf.ptr)),
        .b = @ptrCast(@alignCast(b_buf.ptr)),
        .o = @ptrCast(@alignCast(out_buf.ptr)),
        .S = S,
        .T = T,
    };
    pool.parallelFor(@as(usize, T) * T, 1, &ctx, struct {
        fn run(c: *const Ctx, s_idx: usize, e_idx: usize) void {
            for (s_idx..e_idx) |ij| {
                const i = ij / c.T;
                const j = ij % c.T;
                const dst = c.o + ij * 512;
                @memset(dst[0..512], 0.0);
                for (0..c.S) |seq| {
                    const ar = c.a + (seq * c.T + i) * 64;
                    const br = c.b + (seq * c.T + j) * 64;
                    for (0..8) |h| {
                        const bv: Vec8 = br[h * 8 ..][0..8].*;
                        for (0..8) |aa| {
                            const av: Vec8 = @splat(ar[h * 8 + aa]);
                            const out_h = dst + h * 64 + aa * 8;
                            out_h[0..8].* = @mulAdd(Vec8, av, bv, out_h[0..8].*);
                        }
                    }
                }
            }
        }
    }.run);
}

pub fn chaiPairTranspose(pool: *Pool, src_buf: metal.Buffer, dst_buf: metal.Buffer, T: u32, C: u32) void {
    const Ctx = struct { src: [*]const f32, dst: [*]f32, T: usize, C: usize };
    const ctx: Ctx = .{
        .src = @ptrCast(@alignCast(src_buf.ptr)),
        .dst = @ptrCast(@alignCast(dst_buf.ptr)),
        .T = T,
        .C = C,
    };
    pool.parallelFor(T, 1, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |i| {
                for (0..c.T) |j| {
                    @memcpy((c.dst + (j * c.T + i) * c.C)[0..c.C], (c.src + (i * c.T + j) * c.C)[0..c.C]);
                }
            }
        }
    }.run);
}

pub fn chaiAddConst(pool: *Pool, x_buf: metal.Buffer, n: u32, val: f32) void {
    const Ctx = struct { x: [*]f32, val: f32 };
    const ctx: Ctx = .{ .x = @ptrCast(@alignCast(x_buf.ptr)), .val = val };
    pool.parallelFor(n, 8192, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            const vv: Vec8 = @splat(c.val);
            var i = s;
            while (i + 8 <= e) : (i += 8) c.x[i..][0..8].* = @as(Vec8, c.x[i..][0..8].*) + vv;
            while (i < e) : (i += 1) c.x[i] += c.val;
        }
    }.run);
}

pub fn chaiMaskRows(pool: *Pool, x_buf: metal.Buffer, mask_buf: metal.Buffer, rows: u32, dim: u32) void {
    const Ctx = struct { x: [*]f32, m: [*]const f32, dim: usize };
    const ctx: Ctx = .{
        .x = @ptrCast(@alignCast(x_buf.ptr)),
        .m = @ptrCast(@alignCast(mask_buf.ptr)),
        .dim = dim,
    };
    const grain: usize = @max(@as(usize, 1), 4096 / @max(@as(usize, 1), @as(usize, dim)));
    pool.parallelFor(rows, grain, &ctx, struct {
        fn run(c: *const Ctx, s: usize, e: usize) void {
            for (s..e) |r| {
                if (c.m[r] <= 0.5) @memset((c.x + r * c.dim)[0..c.dim], 0.0);
            }
        }
    }.run);
}

// ============================================================================
// Unit Tests (Pure-Zig CPU Backend Verification)
// ============================================================================

test "CPU backend GEMM (F32, BF16, Q8, Q4), norms, RoPE, SDPA, TriMul, TriAttn parity" {
    const st = @import("safetensors.zig");
    var eng = try gpu.Engine.initWithOptions(.cpu, 4);
    defer eng.deinit();

    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    // 1. GEMM F32, BF16, Q8 (G=32), Q4 (G=32) on M=37, K=96, N=71 (exercises both SIMD & AMX/SIMD paths)
    const M: u32 = 37;
    const K: u32 = 96;
    const N: u32 = 71;
    const x_buf = try eng.allocF32(M * K);
    defer x_buf.deinit();
    const w_f32 = try eng.allocF32(N * K);
    defer w_f32.deinit();
    const w_bf16 = try eng.dev.buffer(N * K * 2, &eng.diag);
    defer w_bf16.deinit();
    const w_q8 = try eng.dev.buffer(N * K, &eng.diag);
    defer w_q8.deinit();
    const sc_q8 = try eng.allocF32(N * (K / 32));
    defer sc_q8.deinit();
    const w_q4 = try eng.dev.buffer(N * (K / 2), &eng.diag);
    defer w_q4.deinit();
    const sc_q4 = try eng.dev.buffer(N * (K / 32) * 2 * @sizeOf(f16), &eng.diag);
    defer sc_q4.deinit();
    const b_buf = try eng.allocF32(N);
    defer b_buf.deinit();

    const y_f32 = try eng.allocF32(M * N);
    defer y_f32.deinit();
    const y_bf16 = try eng.allocF32(M * N);
    defer y_bf16.deinit();
    const y_q8 = try eng.allocF32(M * N);
    defer y_q8.deinit();
    const y_q4 = try eng.allocF32(M * N);
    defer y_q4.deinit();

    for (x_buf.slice(f32)[0 .. M * K]) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (w_f32.slice(f32)[0 .. N * K], w_bf16.slice(u16)[0 .. N * K]) |*wf, *wb| {
        const raw: f32 = (rng.float(f32) - 0.5) * 2.0;
        const bits: u32 = @bitCast(raw);
        const bf: u16 = @intCast(bits >> 16);
        wb.* = bf;
        wf.* = @bitCast(@as(u32, bf) << 16);
    }
    for (b_buf.slice(f32)[0..N]) |*v| v.* = (rng.float(f32) - 0.5);
    st.Store.quantizeF32ToQ8(w_f32.slice(f32)[0 .. N * K], N, K, w_q8.slice(i8)[0 .. N * K], sc_q8.slice(f32)[0 .. N * (K / 32)]);
    st.Store.quantizeF32ToQ4(w_f32.slice(f32)[0 .. N * K], N, K, w_q4.slice(u8)[0 .. N * (K / 2)], sc_q4.slice(f16)[0 .. N * (K / 32) * 2]);

    const cb = try eng.dev.commandBuffer(&eng.diag);
    const enc = try cb.encoder(&eng.diag);
    eng.gemmNT(&enc, x_buf, .{ .buf = w_f32, .kind = .f32 }, b_buf, y_f32, M, N, K, false);
    eng.gemmNT(&enc, x_buf, .{ .buf = w_bf16, .kind = .bf16 }, b_buf, y_bf16, M, N, K, false);
    eng.gemmNT(&enc, x_buf, .{ .buf = w_q8, .scales = sc_q8, .kind = .q8, .n_groups = K / 32 }, b_buf, y_q8, M, N, K, false);
    eng.gemmNT(&enc, x_buf, .{ .buf = w_q4, .scales = sc_q4, .kind = .q4, .n_groups = K / 32 }, b_buf, y_q4, M, N, K, false);
    enc.end();
    cb.commit();
    try cb.wait(&eng.diag);

    const xs = x_buf.slice(f32);
    const ws = w_f32.slice(f32);
    const bs = b_buf.slice(f32);
    const wq8s = w_q8.slice(i8);
    const sq8s = sc_q8.slice(f32);
    const wq4s = w_q4.slice(u8);
    const sq4s = sc_q4.slice(f16);
    const ng: usize = K / 32;
    for (0..M) |m| {
        for (0..N) |n| {
            var ref: f32 = bs[n];
            var ref_q8: f32 = bs[n];
            var ref_q4: f32 = bs[n];
            for (0..K) |k| {
                const xv = xs[m * K + k];
                ref += xv * ws[n * K + k];
                const g = k / 32;
                ref_q8 += xv * (@as(f32, @floatFromInt(wq8s[n * K + k])) * sq8s[n * ng + g]);
                const byte = wq4s[(n * K + k) >> 1];
                const nib: u8 = if ((k & 1) == 0) (byte & 0x0F) else (byte >> 4);
                const s4: f32 = @floatCast(sq4s[(n * ng + g) * 2 + 0]);
                const b4: f32 = @floatCast(sq4s[(n * ng + g) * 2 + 1]);
                ref_q4 += xv * (@as(f32, @floatFromInt(nib)) * s4 + b4);
            }
            try std.testing.expectApproxEqAbs(ref, y_f32.slice(f32)[m * N + n], 1e-4);
            try std.testing.expectApproxEqAbs(ref, y_bf16.slice(f32)[m * N + n], 1e-4);
            try std.testing.expectApproxEqAbs(ref_q8, y_q8.slice(f32)[m * N + n], 1e-4);
            try std.testing.expectApproxEqAbs(ref_q4, y_q4.slice(f32)[m * N + n], 1e-4);
        }
    }

    // 2. Also test Pure-Zig 1-thread SIMD path (bypasses Accelerate) on F32/BF16/Q8/Q4
    var eng1 = try gpu.Engine.initWithOptions(.cpu, 1);
    defer eng1.deinit();
    const y_q4_1t = try eng1.allocF32(M * N);
    defer y_q4_1t.deinit();
    const y_q8_1t = try eng1.allocF32(M * N);
    defer y_q8_1t.deinit();
    const cb1 = try eng1.dev.commandBuffer(&eng1.diag);
    const enc1 = try cb1.encoder(&eng1.diag);
    eng1.gemmNT(&enc1, x_buf, .{ .buf = w_q8, .scales = sc_q8, .kind = .q8, .n_groups = K / 32 }, b_buf, y_q8_1t, M, N, K, false);
    eng1.gemmNT(&enc1, x_buf, .{ .buf = w_q4, .scales = sc_q4, .kind = .q4, .n_groups = K / 32 }, b_buf, y_q4_1t, M, N, K, false);
    enc1.end();
    cb1.commit();
    try cb1.wait(&eng1.diag);
    for (0..M * N) |i| {
        try std.testing.expectApproxEqAbs(y_q8.slice(f32)[i], y_q8_1t.slice(f32)[i], 1e-4);
        try std.testing.expectApproxEqAbs(y_q4.slice(f32)[i], y_q4_1t.slice(f32)[i], 1e-4);
    }
}

test "cpu_ops fastExp8, sigmoid8, silu8 accuracy" {
    var i: i32 = -200;
    while (i <= 200) : (i += 8) {
        var xs: [8]f32 = undefined;
        for (0..8) |j| xs[j] = @as(f32, @floatFromInt(i + @as(i32, @intCast(j)))) * 0.1;
        const v: Vec8 = xs;
        const ev: [8]f32 = fastExp8(v);
        const sv: [8]f32 = sigmoid8(v);
        const slv: [8]f32 = silu8(v);
        for (0..8) |j| {
            const x = xs[j];
            const ref_e = @exp(x);
            const rel_e = @abs(ev[j] - ref_e) / @max(ref_e, 1e-30);
            try std.testing.expect(rel_e < 1e-5);
            try std.testing.expectApproxEqAbs(sigmoid(x), sv[j], 1e-5);
            try std.testing.expectApproxEqAbs(silu(x), slv[j], 1e-5);
        }
    }
}

test "cpu_ops channel-first TriMul and 2-pass attention parity" {
    const alloc = std.testing.allocator;
    var eng = try gpu.Engine.initWithOptions(.cpu, 4);
    defer eng.deinit();
    const pool = eng.cpu_pool.?;

    var rng = std.Random.DefaultPrng.init(0x5eed1234);
    const r = rng.random();

    // 1. Channel-first TriMul (T=37 non-multiple of 4, C=32)
    const T: u32 = 37;
    const C: u32 = 32;
    const TT = @as(usize, T) * T;
    const a_buf = try eng.allocF32(TT * C);
    defer a_buf.deinit();
    const b_buf = try eng.allocF32(TT * C);
    defer b_buf.deinit();
    const ab_buf = try eng.allocF32(TT * 2 * C);
    defer ab_buf.deinit();
    const o_buf = try eng.allocF32(TT * C);
    defer o_buf.deinit();
    for (a_buf.slice(f32)) |*v| v.* = (r.float(f32) - 0.5) * 0.5;
    for (b_buf.slice(f32)) |*v| v.* = (r.float(f32) - 0.5) * 0.5;
    for (0..TT) |ij| {
        @memcpy(ab_buf.slice(f32)[ij * 2 * C ..][0..C], a_buf.slice(f32)[ij * C ..][0..C]);
        @memcpy(ab_buf.slice(f32)[ij * 2 * C + C ..][0..C], b_buf.slice(f32)[ij * C ..][0..C]);
    }
    const ref_out = try alloc.alloc(f32, TT * C);
    defer alloc.free(ref_out);

    for ([_]bool{ true, false }) |outgoing| {
        @memset(ref_out, 0.0);
        for (0..T) |i| {
            for (0..T) |j| {
                for (0..T) |k| {
                    const ai = if (outgoing) (i * T + k) else (k * T + i);
                    const bi = if (outgoing) (j * T + k) else (k * T + j);
                    for (0..C) |ch| {
                        ref_out[(i * T + j) * C + ch] += a_buf.slice(f32)[ai * C + ch] * b_buf.slice(f32)[bi * C + ch];
                    }
                }
            }
        }
        triMulContract(pool, a_buf, b_buf, o_buf, T, C, outgoing);
        for (ref_out, o_buf.slice(f32)) |rv, gv| try std.testing.expectApproxEqAbs(rv, gv, 1e-4);
        triMulPacked(pool, ab_buf, o_buf, T, C, outgoing);
        for (ref_out, o_buf.slice(f32)) |rv, gv| try std.testing.expectApproxEqAbs(rv, gv, 1e-4);
    }

    // 2. 2-pass TriAttn, sdpaPairBiasGated, and atomWindowSdpa
    const Ta: u32 = 19;
    const H: u32 = 4;
    const D: u32 = 16;
    const HD: usize = H * D;
    const q = try eng.allocF32(@as(usize, Ta) * Ta * HD);
    defer q.deinit();
    const k = try eng.allocF32(@as(usize, Ta) * Ta * HD);
    defer k.deinit();
    const v = try eng.allocF32(@as(usize, Ta) * Ta * HD);
    defer v.deinit();
    const g = try eng.allocF32(@as(usize, Ta) * Ta * HD);
    defer g.deinit();
    const b = try eng.allocF32(@as(usize, Ta) * Ta * H);
    defer b.deinit();
    const o = try eng.allocF32(@as(usize, Ta) * Ta * HD);
    defer o.deinit();
    for (q.slice(f32)) |*x| x.* = (r.float(f32) - 0.5) * 0.8;
    for (k.slice(f32)) |*x| x.* = (r.float(f32) - 0.5) * 0.8;
    for (v.slice(f32)) |*x| x.* = (r.float(f32) - 0.5) * 0.8;
    for (g.slice(f32)) |*x| x.* = (r.float(f32) - 0.5) * 1.2;
    for (b.slice(f32)) |*x| x.* = (r.float(f32) - 0.5) * 0.5;

    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D)));
    var sc_ref: [Ta]f32 = undefined;
    for ([_]bool{ true, false }) |starting| {
        triAttnMasked(pool, q, k, v, g, b, null, o, Ta, H, D, starting);
        for (0..Ta) |qi| {
            for (0..Ta) |qj| {
                for (0..H) |h| {
                    var mx: f32 = -std.math.inf(f32);
                    for (0..Ta) |kk| {
                        const q_off = (qi * Ta + qj) * HD + h * D;
                        const kv_off = if (starting) ((qi * Ta + kk) * HD + h * D) else ((kk * Ta + qj) * HD + h * D);
                        const bi = if (starting) ((qj * Ta + kk) * H + h) else ((kk * Ta + qi) * H + h);
                        var dot: f32 = 0.0;
                        for (0..D) |d| dot += q.slice(f32)[q_off + d] * k.slice(f32)[kv_off + d];
                        sc_ref[kk] = dot * scale + b.slice(f32)[bi];
                        if (sc_ref[kk] > mx) mx = sc_ref[kk];
                    }
                    var sm: f32 = 0.0;
                    for (0..Ta) |kk| {
                        sc_ref[kk] = @exp(sc_ref[kk] - mx);
                        sm += sc_ref[kk];
                    }
                    const q_off = (qi * Ta + qj) * HD + h * D;
                    for (0..D) |d| {
                        var acc: f32 = 0.0;
                        for (0..Ta) |kk| {
                            const kv_off = if (starting) ((qi * Ta + kk) * HD + h * D) else ((kk * Ta + qj) * HD + h * D);
                            acc += (sc_ref[kk] / sm) * v.slice(f32)[kv_off + d];
                        }
                        const ref = sigmoid(g.slice(f32)[q_off + d]) * acc;
                        try std.testing.expectApproxEqAbs(ref, o.slice(f32)[q_off + d], 1e-4);
                    }
                }
            }
        }
    }

    // sdpaPairBiasGated
    sdpaPairBiasGated(pool, q, k, v, g, b, o, Ta, H, D, H, 0);
    for (0..Ta) |i| {
        for (0..H) |h| {
            var mx: f32 = -std.math.inf(f32);
            for (0..Ta) |kk| {
                var dot: f32 = 0.0;
                for (0..D) |d| dot += q.slice(f32)[i * HD + h * D + d] * k.slice(f32)[kk * HD + h * D + d];
                sc_ref[kk] = dot * scale + b.slice(f32)[(i * Ta + kk) * H + h];
                if (sc_ref[kk] > mx) mx = sc_ref[kk];
            }
            var sm: f32 = 0.0;
            for (0..Ta) |kk| {
                sc_ref[kk] = @exp(sc_ref[kk] - mx);
                sm += sc_ref[kk];
            }
            for (0..D) |d| {
                var acc: f32 = 0.0;
                for (0..Ta) |kk| acc += (sc_ref[kk] / sm) * v.slice(f32)[kk * HD + h * D + d];
                const ref = sigmoid(g.slice(f32)[i * HD + h * D + d]) * acc;
                try std.testing.expectApproxEqAbs(ref, o.slice(f32)[i * HD + h * D + d], 1e-4);
            }
        }
    }
}
