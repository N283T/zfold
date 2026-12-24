//! Pure-Zig exact analytical reverse-mode autograd engine (FP32) for
//! SimpleFold2 LoRA fine-tuning and verification against PyTorch `torch.autograd`.
//!
//! Primitives (forward + exact reverse-mode backward):
//!   - Linear + optional LoRA (`W' = W + (alpha/r) * B @ A`)
//!   - LayerNorm (with optional affine `weight`/`bias`, matching SF2 eps=1e-5/1e-6)
//!   - RMSNorm (`eps_outside=true` for SF2 QK-norm, `eps_outside=false` standard)
//!   - SiLU, GELU (exact erf and tanh approximation)
//!   - SwiGLU (`w2(silu(w1(x)) * w3(x))`, optional LoRA on w1, w2, w3)
//!   - ND-RoPE (matching `src/shaders/ops.metal` `rope_nd` interleaved pair convention)
//!   - Multi-Head Attention (SDPA, QK RMSNorm, ND-RoPE, optional window/pair bias, LoRA)
//!   - AdaLN / DiT block & Transformer block (matching `src/sf2.zig` `runBlockBiased`)
//!   - Rectified Flow-Matching Velocity MSE Loss + Kabsch align + optional pairwise dist loss
//!
//! Automatically dispatches matmuls to macOS Accelerate `cblas_sgemm` (AMX) when
//! available, with a portable pure-Zig FP32 fallback for Linux and headless CI.

const std = @import("std");
const builtin = @import("builtin");
const Allocator = std.mem.Allocator;
const lora = @import("lora.zig");
const boltz2 = @import("boltz2.zig");
const gpu = @import("gpu.zig");

extern "c" fn erf(x: f64) f64;

// ============================================================================
// Optional GPU Acceleration Context (Metal unified memory / CUDA cuBLAS)
// ============================================================================

pub const GpuContext = struct {
    eng: *gpu.Engine,
    scratch_x: ?gpu.metal.Buffer = null,
    scratch_x_cap: usize = 0,
    scratch_y: ?gpu.metal.Buffer = null,
    scratch_y_cap: usize = 0,
    scratch_a: ?gpu.metal.Buffer = null,
    scratch_a_cap: usize = 0,
    scratch_b: ?gpu.metal.Buffer = null,
    scratch_b_cap: usize = 0,
    /// Minimum MAC count (`M * N * K`) before dispatching FP32 GEMM to GPU.
    min_macs: u64 = 1 << 18,
    gemm_calls: u64 = 0,
    gpu_gemm_calls: u64 = 0,

    pub fn init(eng: *gpu.Engine) GpuContext {
        return .{ .eng = eng };
    }

    pub fn deinit(self: *GpuContext) void {
        if (self.scratch_x) |b| b.deinit();
        if (self.scratch_y) |b| b.deinit();
        if (self.scratch_a) |b| b.deinit();
        if (self.scratch_b) |b| b.deinit();
        self.* = undefined;
    }

    fn ensureBuf(self: *GpuContext, slot: *?gpu.metal.Buffer, cap: *usize, n_f32: usize) !gpu.metal.Buffer {
        const bytes = @max(n_f32, 16) * @sizeOf(f32);
        if (slot.*) |b| {
            if (cap.* >= bytes) return b;
            b.deinit();
            slot.* = null;
            cap.* = 0;
        }
        const grown = @max(bytes, cap.* * 2);
        const nb = try self.eng.dev.bufferUninit(grown, &self.eng.diag);
        slot.* = nb;
        cap.* = grown;
        return nb;
    }

    fn uploadSlice(self: *GpuContext, slot: *?gpu.metal.Buffer, cap: *usize, src: []const f32) !gpu.metal.Buffer {
        const b = try self.ensureBuf(slot, cap, src.len);
        @memcpy(b.slice(f32)[0..src.len], src);
        return b;
    }

    /// `C[M, N] = beta * C + alpha * A[M, K] @ B[N, K]^T (+ bias[N])` using persistent `w_buf` if provided.
    pub fn gemmNT(
        self: *GpuContext,
        a: []const f32,
        w_buf: gpu.metal.Buffer,
        bias_buf: ?gpu.metal.Buffer,
        c: []f32,
        m: usize,
        n: usize,
        k: usize,
        accumulate: bool,
    ) !void {
        const ab = try self.uploadSlice(&self.scratch_x, &self.scratch_x_cap, a[0 .. m * k]);
        const cb = if (accumulate)
            try self.uploadSlice(&self.scratch_y, &self.scratch_y_cap, c[0 .. m * n])
        else
            try self.ensureBuf(&self.scratch_y, &self.scratch_y_cap, m * n);

        const cmd = try self.eng.dev.commandBuffer(&self.eng.diag);
        const enc = try cmd.encoder(&self.eng.diag);
        self.eng.gemmNT(
            &enc,
            ab,
            .{ .buf = w_buf, .kind = .f32 },
            bias_buf,
            cb,
            @intCast(m),
            @intCast(n),
            @intCast(k),
            accumulate,
        );
        enc.end();
        cmd.commit();
        try cmd.wait(&self.eng.diag);

        @memcpy(c[0 .. m * n], cb.slice(f32)[0 .. m * n]);
        self.gpu_gemm_calls += 1;
    }

    /// `C[M, N] = beta * C + alpha * A[M, K] @ B[K, N]` using persistent `b_buf`.
    pub fn gemmNN(
        self: *GpuContext,
        a: []const f32,
        b_buf: gpu.metal.Buffer,
        c: []f32,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) !void {
        const ab = try self.uploadSlice(&self.scratch_x, &self.scratch_x_cap, a[0 .. m * k]);
        const cb = if (beta != 0.0)
            try self.uploadSlice(&self.scratch_y, &self.scratch_y_cap, c[0 .. m * n])
        else
            try self.ensureBuf(&self.scratch_y, &self.scratch_y_cap, m * n);

        const cmd = try self.eng.dev.commandBuffer(&self.eng.diag);
        const enc = try cmd.encoder(&self.eng.diag);
        self.eng.gemmNN(&enc, ab, b_buf, null, cb, @intCast(m), @intCast(n), @intCast(k), alpha, beta);
        enc.end();
        cmd.commit();
        try cmd.wait(&self.eng.diag);

        @memcpy(c[0 .. m * n], cb.slice(f32)[0 .. m * n]);
        self.gpu_gemm_calls += 1;
    }

    /// `C[M, N] = beta * C + alpha * A[K, M]^T @ B[K, N]`.
    pub fn gemmTN(
        self: *GpuContext,
        a: []const f32,
        b: []const f32,
        c: []f32,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) !void {
        const ab = try self.uploadSlice(&self.scratch_a, &self.scratch_a_cap, a[0 .. k * m]);
        const bb = try self.uploadSlice(&self.scratch_b, &self.scratch_b_cap, b[0 .. k * n]);
        const cb = if (beta != 0.0)
            try self.uploadSlice(&self.scratch_y, &self.scratch_y_cap, c[0 .. m * n])
        else
            try self.ensureBuf(&self.scratch_y, &self.scratch_y_cap, m * n);

        const cmd = try self.eng.dev.commandBuffer(&self.eng.diag);
        const enc = try cmd.encoder(&self.eng.diag);
        self.eng.gemmTN(&enc, ab, bb, cb, @intCast(m), @intCast(n), @intCast(k), alpha, beta);
        enc.end();
        cmd.commit();
        try cmd.wait(&self.eng.diag);

        @memcpy(c[0 .. m * n], cb.slice(f32)[0 .. m * n]);
        self.gpu_gemm_calls += 1;
    }
};

pub var active_gpu: ?*GpuContext = null;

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

fn getSgemm() ?CblasSgemmFn {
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

/// `C[M, N] = beta * C[M, N] + alpha * A[M, K] @ B[N, K]^T`
pub fn matmulNT(a: []const f32, b: []const f32, c: []f32, m: usize, n: usize, k: usize, alpha: f32, beta: f32) void {
    if (m == 0 or n == 0) return;
    if (k == 0) {
        if (beta == 0.0) @memset(c[0 .. m * n], 0.0) else for (c[0 .. m * n]) |*v| v.* *= beta;
        return;
    }
    if (getSgemm()) |sg| {
        sg(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, @intCast(m), @intCast(n), @intCast(k), alpha, a.ptr, @intCast(k), b.ptr, @intCast(k), beta, c.ptr, @intCast(n));
        return;
    }
    for (0..m) |i| {
        const a_row = a[i * k ..][0..k];
        const c_row = c[i * n ..][0..n];
        for (0..n) |j| {
            const b_row = b[j * k ..][0..k];
            var acc: f32 = 0.0;
            var p: usize = 0;
            while (p + 8 <= k) : (p += 8) {
                const va: @Vector(8, f32) = a_row[p..][0..8].*;
                const vb: @Vector(8, f32) = b_row[p..][0..8].*;
                acc += @reduce(.Add, va * vb);
            }
            while (p < k) : (p += 1) acc += a_row[p] * b_row[p];
            c_row[j] = if (beta == 0.0) alpha * acc else beta * c_row[j] + alpha * acc;
        }
    }
}

/// `C[M, N] = beta * C[M, N] + alpha * A[M, K] @ B[K, N]`
pub fn matmulNN(a: []const f32, b: []const f32, c: []f32, m: usize, n: usize, k: usize, alpha: f32, beta: f32) void {
    if (m == 0 or n == 0) return;
    if (k == 0) {
        if (beta == 0.0) @memset(c[0 .. m * n], 0.0) else for (c[0 .. m * n]) |*v| v.* *= beta;
        return;
    }
    if (getSgemm()) |sg| {
        sg(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_NO_TRANS, @intCast(m), @intCast(n), @intCast(k), alpha, a.ptr, @intCast(k), b.ptr, @intCast(n), beta, c.ptr, @intCast(n));
        return;
    }
    for (0..m) |i| {
        const c_row = c[i * n ..][0..n];
        if (beta == 0.0) {
            @memset(c_row, 0.0);
        } else if (beta != 1.0) {
            for (c_row) |*v| v.* *= beta;
        }
        const a_row = a[i * k ..][0..k];
        for (0..k) |p| {
            const sa = alpha * a_row[p];
            const b_row = b[p * n ..][0..n];
            var j: usize = 0;
            const vsa: @Vector(8, f32) = @splat(sa);
            while (j + 8 <= n) : (j += 8) {
                const vc: @Vector(8, f32) = c_row[j..][0..8].*;
                const vb: @Vector(8, f32) = b_row[j..][0..8].*;
                c_row[j..][0..8].* = @mulAdd(@Vector(8, f32), vsa, vb, vc);
            }
            while (j < n) : (j += 1) c_row[j] += sa * b_row[j];
        }
    }
}

/// `C[M, N] = beta * C[M, N] + alpha * A[K, M]^T @ B[K, N]`
pub fn matmulTN(a: []const f32, b: []const f32, c: []f32, m: usize, n: usize, k: usize, alpha: f32, beta: f32) void {
    if (m == 0 or n == 0) return;
    if (k == 0) {
        if (beta == 0.0) @memset(c[0 .. m * n], 0.0) else for (c[0 .. m * n]) |*v| v.* *= beta;
        return;
    }
    if (getSgemm()) |sg| {
        sg(CBLAS_ROW_MAJOR, CBLAS_TRANS, CBLAS_NO_TRANS, @intCast(m), @intCast(n), @intCast(k), alpha, a.ptr, @intCast(m), b.ptr, @intCast(n), beta, c.ptr, @intCast(n));
        return;
    }
    if (beta == 0.0) {
        @memset(c[0 .. m * n], 0.0);
    } else if (beta != 1.0) {
        for (c[0 .. m * n]) |*v| v.* *= beta;
    }
    for (0..k) |p| {
        const a_row = a[p * m ..][0..m];
        const b_row = b[p * n ..][0..n];
        for (0..m) |i| {
            const sa = alpha * a_row[i];
            const c_row = c[i * n ..][0..n];
            var j: usize = 0;
            const vsa: @Vector(8, f32) = @splat(sa);
            while (j + 8 <= n) : (j += 8) {
                const vc: @Vector(8, f32) = c_row[j..][0..8].*;
                const vb: @Vector(8, f32) = b_row[j..][0..8].*;
                c_row[j..][0..8].* = @mulAdd(@Vector(8, f32), vsa, vb, vc);
            }
            while (j < n) : (j += 1) c_row[j] += sa * b_row[j];
        }
    }
}

// ============================================================================
// LoRA Parameter Gradient Bundle
// ============================================================================

pub const LoraGrad = struct {
    da: []f32, // [rank, in_dim]
    db: []f32, // [out_dim, rank]

    pub fn init(allocator: Allocator, adapter: *const lora.LayerAdapter) !LoraGrad {
        const da = try allocator.alloc(f32, adapter.a.len);
        errdefer allocator.free(da);
        const db = try allocator.alloc(f32, adapter.b.len);
        @memset(da, 0.0);
        @memset(db, 0.0);
        return .{ .da = da, .db = db };
    }

    pub fn deinit(self: *LoraGrad, allocator: Allocator) void {
        allocator.free(self.da);
        allocator.free(self.db);
        self.* = undefined;
    }

    pub fn zero(self: *LoraGrad) void {
        @memset(self.da, 0.0);
        @memset(self.db, 0.0);
    }
};

pub const LinearRef = struct {
    w: []const f32, // [out_dim, in_dim]
    b: ?[]const f32 = null, // [out_dim]
    w_buf: ?gpu.metal.Buffer = null, // optional persistent GPU buffer for W
    b_buf: ?gpu.metal.Buffer = null, // optional persistent GPU buffer for b
    in_dim: usize,
    out_dim: usize,
    adapter: ?*const lora.LayerAdapter = null,
    grad: ?*LoraGrad = null,
};

// ============================================================================
// 1. Linear + LoRA
// ============================================================================

/// Forward: `y[M, out] = x[M, in] @ W^T + b + scale * (x @ A^T) @ B^T`.
/// If `lora_h_out` is non-null (and `lin.adapter != null`), saves `h = x @ A^T` `[M, r]` for backward.
pub fn linearForward(
    lin: LinearRef,
    x: []const f32,
    y: []f32,
    m: usize,
    lora_h_out: ?[]f32,
    tmp_h: []f32,
) void {
    const in_d = lin.in_dim;
    const out_d = lin.out_dim;
    var used_gpu = false;
    var bias_fused = false;

    if (active_gpu) |gctx| {
        gctx.gemm_calls += 1;
        const macs: u64 = @as(u64, m) * out_d * in_d;
        if (!gctx.eng.use_cpu and macs >= gctx.min_macs) {
            if (lin.w_buf) |wb| {
                if (gctx.gemmNT(x, wb, lin.b_buf, y, m, out_d, in_d, false)) {
                    used_gpu = true;
                    bias_fused = (lin.b_buf != null);
                } else |_| {}
            }
        }
    }
    if (!used_gpu) {
        matmulNT(x, lin.w, y, m, out_d, in_d, 1.0, 0.0);
    }

    if (lin.adapter) |ad| {
        const r: usize = ad.rank;
        const h = lora_h_out orelse tmp_h[0 .. m * r];
        matmulNT(x, ad.a, h, m, r, in_d, 1.0, 0.0);
        matmulNT(h, ad.b, y, m, out_d, r, ad.scale(), 1.0);
    }

    if (!bias_fused) {
        if (lin.b) |bias| {
            for (0..m) |row| {
                const yr = y[row * out_d ..][0..out_d];
                for (yr, bias) |*yv, bv| yv.* += bv;
            }
        }
    }
}

/// Backward for `Linear + LoRA`.
/// Accumulates `dx[M, in]` (unless `dx_accum == false`, which overwrites `dx`),
/// accumulates `dA`, `dB` into `lin.grad`, and optionally accumulates `dw[out, in]` and `db[out]`.
pub fn linearBackward(
    lin: LinearRef,
    x: []const f32,
    dy: []const f32,
    m: usize,
    lora_h: ?[]const f32,
    dx: []f32,
    dx_accum: bool,
    dw: ?[]f32,
    db: ?[]f32,
    tmp_dyb: []f32,
) void {
    const in_d = lin.in_dim;
    const out_d = lin.out_dim;
    const beta: f32 = if (dx_accum) 1.0 else 0.0;

    // dx = beta*dx + dy @ W
    var used_gpu = false;
    if (active_gpu) |gctx| {
        gctx.gemm_calls += 1;
        const macs: u64 = @as(u64, m) * in_d * out_d;
        if (!gctx.eng.use_cpu and macs >= gctx.min_macs) {
            if (lin.w_buf) |wb| {
                if (gctx.gemmNN(dy, wb, dx, m, in_d, out_d, 1.0, beta)) {
                    used_gpu = true;
                } else |_| {}
            }
        }
    }
    if (!used_gpu) {
        matmulNN(dy, lin.w, dx, m, in_d, out_d, 1.0, beta);
    }

    if (lin.adapter) |ad| {
        const r: usize = ad.rank;
        const sc = ad.scale();
        const dyb = tmp_dyb[0 .. m * r];
        // dyb[M, r] = dy[M, out] @ B[out, r]
        matmulNN(dy, ad.b, dyb, m, r, out_d, 1.0, 0.0);
        // dx += scale * dyb @ A
        matmulNN(dyb, ad.a, dx, m, in_d, r, sc, 1.0);

        if (lin.grad) |lg| {
            const h = lora_h orelse unreachable;
            // dB[out, r] += scale * dy[M, out]^T @ h[M, r]
            matmulTN(dy, h, lg.db, out_d, r, m, sc, 1.0);
            // dA[r, in] += scale * dyb[M, r]^T @ x[M, in]
            matmulTN(dyb, x, lg.da, r, in_d, m, sc, 1.0);
        }
    }

    if (dw) |dw_buf| {
        var dw_gpu = false;
        if (active_gpu) |gctx| {
            const macs: u64 = @as(u64, out_d) * in_d * m;
            if (!gctx.eng.use_cpu and macs >= gctx.min_macs) {
                if (gctx.gemmTN(dy, x, dw_buf, out_d, in_d, m, 1.0, 1.0)) {
                    dw_gpu = true;
                } else |_| {}
            }
        }
        if (!dw_gpu) {
            // dW[out, in] += dy[M, out]^T @ x[M, in]
            matmulTN(dy, x, dw_buf, out_d, in_d, m, 1.0, 1.0);
        }
    }
    if (db) |db_buf| {
        for (0..m) |row| {
            const dyr = dy[row * out_d ..][0..out_d];
            for (db_buf, dyr) |*dv, g| dv.* += g;
        }
    }
}

// ============================================================================
// 2. LayerNorm
// ============================================================================

pub fn layerNormForward(
    x: []const f32,
    gamma: ?[]const f32,
    beta: ?[]const f32,
    y: []f32,
    mean_out: ?[]f32,
    inv_std_out: ?[]f32,
    rows: usize,
    dim: usize,
    eps: f32,
) void {
    const inv_d: f32 = 1.0 / @as(f32, @floatFromInt(dim));
    for (0..rows) |r| {
        const xr = x[r * dim ..][0..dim];
        const yr = y[r * dim ..][0..dim];
        var sum: f64 = 0.0;
        for (xr) |v| sum += v;
        const mean: f32 = @floatCast(sum * inv_d);
        var vsum: f64 = 0.0;
        for (xr) |v| {
            const d: f64 = v - mean;
            vsum += d * d;
        }
        const inv_std: f32 = @floatCast(1.0 / @sqrt(vsum * inv_d + eps));
        if (mean_out) |mo| mo[r] = mean;
        if (inv_std_out) |io| io[r] = inv_std;
        for (0..dim) |j| {
            const xh = (xr[j] - mean) * inv_std;
            const g = if (gamma) |ga| ga[j] else 1.0;
            const b = if (beta) |be| be[j] else 0.0;
            yr[j] = xh * g + b;
        }
    }
}

pub fn layerNormBackward(
    x: []const f32,
    gamma: ?[]const f32,
    dy: []const f32,
    dx: []f32,
    dgamma: ?[]f32,
    dbeta: ?[]f32,
    rows: usize,
    dim: usize,
    eps: f32,
    dx_accum: bool,
) void {
    const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
    for (0..rows) |r| {
        const xr = x[r * dim ..][0..dim];
        const dyr = dy[r * dim ..][0..dim];
        const dxr = dx[r * dim ..][0..dim];

        var sum: f64 = 0.0;
        for (xr) |v| sum += v;
        const mean: f64 = sum * inv_d;
        var vsum: f64 = 0.0;
        for (xr) |v| {
            const d: f64 = v - mean;
            vsum += d * d;
        }
        const inv_std: f64 = 1.0 / @sqrt(vsum * inv_d + eps);

        var c1: f64 = 0.0;
        var c2: f64 = 0.0;
        for (0..dim) |j| {
            const xh: f64 = (xr[j] - mean) * inv_std;
            const dyj: f64 = dyr[j];
            if (dgamma) |dg| dg[j] += @floatCast(dyj * xh);
            if (dbeta) |db| db[j] += dyr[j];
            const g: f64 = if (gamma) |ga| ga[j] else 1.0;
            const dxh = dyj * g;
            c1 += dxh;
            c2 += dxh * xh;
        }
        const m1 = c1 * inv_d;
        const m2 = c2 * inv_d;
        for (0..dim) |j| {
            const xh: f64 = (xr[j] - mean) * inv_std;
            const g: f64 = if (gamma) |ga| ga[j] else 1.0;
            const dxh: f64 = @as(f64, dyr[j]) * g;
            const gv: f32 = @floatCast(inv_std * (dxh - m1 - xh * m2));
            if (dx_accum) dxr[j] += gv else dxr[j] = gv;
        }
    }
}

// ============================================================================
// 3. RMSNorm (both eps_outside=true [SF2 QK-norm] and eps_outside=false)
// ============================================================================

pub fn rmsNormForward(
    x: []const f32,
    weight: ?[]const f32,
    y: []f32,
    rows: usize,
    dim: usize,
    eps: f32,
    eps_outside: bool,
) void {
    const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
    for (0..rows) |r| {
        const xr = x[r * dim ..][0..dim];
        const yr = y[r * dim ..][0..dim];
        var sq: f64 = 0.0;
        for (xr) |v| sq += @as(f64, v) * @as(f64, v);
        const denom: f64 = if (eps_outside) @sqrt(sq * inv_d) + eps else @sqrt(sq * inv_d + eps);
        const inv_r: f32 = @floatCast(1.0 / denom);
        for (0..dim) |j| {
            const w = if (weight) |wt| wt[j] else 1.0;
            yr[j] = xr[j] * inv_r * w;
        }
    }
}

pub fn rmsNormBackward(
    x: []const f32,
    weight: ?[]const f32,
    dy: []const f32,
    dx: []f32,
    dweight: ?[]f32,
    rows: usize,
    dim: usize,
    eps: f32,
    eps_outside: bool,
    dx_accum: bool,
) void {
    const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
    for (0..rows) |r| {
        const xr = x[r * dim ..][0..dim];
        const dyr = dy[r * dim ..][0..dim];
        const dxr = dx[r * dim ..][0..dim];

        var sq: f64 = 0.0;
        for (xr) |v| sq += @as(f64, v) * @as(f64, v);
        const ms = sq * inv_d;
        const rms_raw = @sqrt(ms);
        const denom: f64 = if (eps_outside) rms_raw + eps else @sqrt(ms + eps);
        const inv_r: f64 = 1.0 / denom;

        var dot: f64 = 0.0;
        for (0..dim) |j| {
            const w: f64 = if (weight) |wt| wt[j] else 1.0;
            const dyj: f64 = dyr[j];
            if (dweight) |dw| dw[j] += @floatCast(dyj * @as(f64, xr[j]) * inv_r);
            dot += dyj * w * @as(f64, xr[j]);
        }

        // For eps_outside:  d(1/denom)/dx_j = -x_j / (D * denom^2 * rms_raw)
        // For eps_inside:   d(1/denom)/dx_j = -x_j / (D * denom^3)
        const coef: f64 = if (eps_outside)
            (if (rms_raw > 0.0) dot * inv_d * inv_r / (denom * rms_raw) else 0.0)
        else
            dot * inv_d * inv_r * inv_r * inv_r;

        for (0..dim) |j| {
            const w: f64 = if (weight) |wt| wt[j] else 1.0;
            const gv: f32 = @floatCast(@as(f64, dyr[j]) * w * inv_r - @as(f64, xr[j]) * coef);
            if (dx_accum) dxr[j] += gv else dxr[j] = gv;
        }
    }
}

// ============================================================================
// 4. AdaLN Modulate (y = LayerNorm(x, eps) * (1 + scale) + shift)
// ============================================================================

pub fn modulateLNForward(
    x: []const f32,
    shift: []const f32,
    scale: []const f32,
    y: []f32,
    rows: usize,
    dim: usize,
    eps: f32,
) void {
    const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
    for (0..rows) |r| {
        const xr = x[r * dim ..][0..dim];
        const yr = y[r * dim ..][0..dim];
        var sum: f64 = 0.0;
        for (xr) |v| sum += v;
        const mean: f64 = sum * inv_d;
        var vsum: f64 = 0.0;
        for (xr) |v| {
            const d: f64 = v - mean;
            vsum += d * d;
        }
        const inv_std: f64 = 1.0 / @sqrt(vsum * inv_d + eps);
        for (0..dim) |j| {
            const xh: f64 = (xr[j] - mean) * inv_std;
            yr[j] = @floatCast(xh * (1.0 + @as(f64, scale[j])) + @as(f64, shift[j]));
        }
    }
}

pub fn modulateLNBackward(
    x: []const f32,
    scale: []const f32,
    dy: []const f32,
    dx: []f32,
    dshift: []f32,
    dscale: []f32,
    rows: usize,
    dim: usize,
    eps: f32,
    dx_accum: bool,
) void {
    const inv_d: f64 = 1.0 / @as(f64, @floatFromInt(dim));
    for (0..rows) |r| {
        const xr = x[r * dim ..][0..dim];
        const dyr = dy[r * dim ..][0..dim];
        const dxr = dx[r * dim ..][0..dim];
        var sum: f64 = 0.0;
        for (xr) |v| sum += v;
        const mean: f64 = sum * inv_d;
        var vsum: f64 = 0.0;
        for (xr) |v| {
            const d: f64 = v - mean;
            vsum += d * d;
        }
        const inv_std: f64 = 1.0 / @sqrt(vsum * inv_d + eps);

        var c1: f64 = 0.0;
        var c2: f64 = 0.0;
        for (0..dim) |j| {
            const xh: f64 = (xr[j] - mean) * inv_std;
            const dyj: f64 = dyr[j];
            dshift[j] += dyr[j];
            dscale[j] += @floatCast(dyj * xh);
            const dxh = dyj * (1.0 + @as(f64, scale[j]));
            c1 += dxh;
            c2 += dxh * xh;
        }
        const m1 = c1 * inv_d;
        const m2 = c2 * inv_d;
        for (0..dim) |j| {
            const xh: f64 = (xr[j] - mean) * inv_std;
            const dxh = @as(f64, dyr[j]) * (1.0 + @as(f64, scale[j]));
            const gv: f32 = @floatCast(inv_std * (dxh - m1 - xh * m2));
            if (dx_accum) dxr[j] += gv else dxr[j] = gv;
        }
    }
}

// ============================================================================
// 5. Activations: SiLU & GELU
// ============================================================================

pub fn siluForward(x: []const f32, y: []f32) void {
    for (x, y) |xv, *yv| {
        const s: f64 = 1.0 / (1.0 + @exp(-@as(f64, xv)));
        yv.* = @floatCast(@as(f64, xv) * s);
    }
}

pub fn siluBackward(x: []const f32, dy: []const f32, dx: []f32, accum: bool) void {
    for (x, dy, dx) |xv, dyv, *dxv| {
        const xd: f64 = xv;
        const s: f64 = 1.0 / (1.0 + @exp(-xd));
        const grad: f32 = @floatCast(@as(f64, dyv) * s * (1.0 + xd * (1.0 - s)));
        if (accum) dxv.* += grad else dxv.* = grad;
    }
}

pub fn geluForward(x: []const f32, y: []f32, tanh_approx: bool) void {
    const inv_sqrt2: f64 = 1.0 / @sqrt(2.0);
    const sqrt_2_pi: f64 = @sqrt(2.0 / std.math.pi);
    for (x, y) |xv, *yv| {
        const xd: f64 = xv;
        if (tanh_approx) {
            const inner = sqrt_2_pi * (xd + 0.044715 * xd * xd * xd);
            yv.* = @floatCast(0.5 * xd * (1.0 + std.math.tanh(inner)));
        } else {
            yv.* = @floatCast(0.5 * xd * (1.0 + erf(xd * inv_sqrt2)));
        }
    }
}

pub fn geluBackward(x: []const f32, dy: []const f32, dx: []f32, tanh_approx: bool, accum: bool) void {
    const inv_sqrt2: f64 = 1.0 / @sqrt(2.0);
    const inv_sqrt_2pi: f64 = 1.0 / @sqrt(2.0 * std.math.pi);
    const sqrt_2_pi: f64 = @sqrt(2.0 / std.math.pi);
    for (x, dy, dx) |xv, dyv, *dxv| {
        const xd: f64 = xv;
        const d: f64 = if (tanh_approx) blk: {
            const u = sqrt_2_pi * (xd + 0.044715 * xd * xd * xd);
            const t = std.math.tanh(u);
            const du = sqrt_2_pi * (1.0 + 3.0 * 0.044715 * xd * xd);
            break :blk 0.5 * (1.0 + t) + 0.5 * xd * (1.0 - t * t) * du;
        } else blk: {
            const cdf = 0.5 * (1.0 + erf(xd * inv_sqrt2));
            const pdf = inv_sqrt_2pi * @exp(-0.5 * xd * xd);
            break :blk cdf + xd * pdf;
        };
        const gv: f32 = @floatCast(@as(f64, dyv) * d);
        if (accum) dxv.* += gv else dxv.* = gv;
    }
}

// ============================================================================
// 6. SwiGLU: w2(silu(w1(x)) * w3(x))
// ============================================================================

pub const SwiGLUCache = struct {
    u: []f32, // [L, mlp_hidden]
    g: []f32, // [L, mlp_hidden] = silu(u)
    v: []f32, // [L, mlp_hidden]
    z: []f32, // [L, mlp_hidden] = g * v
    h1: ?[]f32 = null,
    h2: ?[]f32 = null,
    h3: ?[]f32 = null,

    pub fn init(allocator: Allocator, l: usize, mlp_h: usize, r1: usize, r2: usize, r3: usize) !SwiGLUCache {
        const n = l * mlp_h;
        const u = try allocator.alloc(f32, n);
        errdefer allocator.free(u);
        const g = try allocator.alloc(f32, n);
        errdefer allocator.free(g);
        const v = try allocator.alloc(f32, n);
        errdefer allocator.free(v);
        const z = try allocator.alloc(f32, n);
        errdefer allocator.free(z);
        const h1 = if (r1 > 0) try allocator.alloc(f32, l * r1) else null;
        errdefer if (h1) |p| allocator.free(p);
        const h2 = if (r2 > 0) try allocator.alloc(f32, l * r2) else null;
        errdefer if (h2) |p| allocator.free(p);
        const h3 = if (r3 > 0) try allocator.alloc(f32, l * r3) else null;
        return .{ .u = u, .g = g, .v = v, .z = z, .h1 = h1, .h2 = h2, .h3 = h3 };
    }

    pub fn deinit(self: *SwiGLUCache, allocator: Allocator) void {
        allocator.free(self.u);
        allocator.free(self.g);
        allocator.free(self.v);
        allocator.free(self.z);
        if (self.h1) |p| allocator.free(p);
        if (self.h2) |p| allocator.free(p);
        if (self.h3) |p| allocator.free(p);
        self.* = undefined;
    }
};

pub fn swigluForward(
    w1: LinearRef,
    w2: LinearRef,
    w3: LinearRef,
    x: []const f32,
    y: []f32,
    l: usize,
    cache: *SwiGLUCache,
    tmp_h: []f32,
) void {
    linearForward(w1, x, cache.u, l, cache.h1, tmp_h);
    siluForward(cache.u, cache.g);
    linearForward(w3, x, cache.v, l, cache.h3, tmp_h);
    for (cache.g, cache.v, cache.z) |gv, vv, *zv| zv.* = gv * vv;
    linearForward(w2, cache.z, y, l, cache.h2, tmp_h);
}

pub fn swigluBackward(
    w1: LinearRef,
    w2: LinearRef,
    w3: LinearRef,
    x: []const f32,
    dy: []const f32,
    dx: []f32,
    dx_accum: bool,
    cache: *const SwiGLUCache,
    dz: []f32, // [L, mlp_hidden] scratch
    du: []f32, // [L, mlp_hidden] scratch
    dv: []f32, // [L, mlp_hidden] scratch
    tmp_dyb: []f32,
) void {
    const l = x.len / w1.in_dim;
    // dz = w2^T @ dy
    linearBackward(w2, cache.z, dy, l, cache.h2, dz, false, null, null, tmp_dyb);
    // z = silu(u) * v  =>  dv = dz * g,  dg = dz * v,  du = silu'(u) * dg
    for (cache.g, cache.v, dz, dv, du) |gv, vv, dzv, *dvv, *dgv| {
        dvv.* = dzv * gv;
        dgv.* = dzv * vv;
    }
    siluBackward(cache.u, du, du, false);
    // dx += w1^T @ du + w3^T @ dv
    linearBackward(w1, x, du, l, cache.h1, dx, dx_accum, null, null, tmp_dyb);
    linearBackward(w3, x, dv, l, cache.h3, dx, true, null, null, tmp_dyb);
}

// ============================================================================
// 7. ND-RoPE (exact match to src/shaders/ops.metal rope_nd)
// ============================================================================

pub fn ropeNDForward(x: []f32, cos_tab: []const f32, sin_tab: []const f32, l: usize, h: usize, d: usize) void {
    const half_d = d / 2;
    for (0..l) |li| {
        const cr = cos_tab[li * half_d ..][0..half_d];
        const sr = sin_tab[li * half_d ..][0..half_d];
        for (0..h) |hi| {
            const xr = x[(li * h + hi) * d ..][0..d];
            for (0..half_d) |p| {
                const even = xr[p * 2];
                const odd = xr[p * 2 + 1];
                const c = cr[p];
                const s = sr[p];
                xr[p * 2] = even * c - odd * s;
                xr[p * 2 + 1] = even * s + odd * c;
            }
        }
    }
}

pub fn ropeNDBackward(dx: []f32, cos_tab: []const f32, sin_tab: []const f32, l: usize, h: usize, d: usize) void {
    const half_d = d / 2;
    for (0..l) |li| {
        const cr = cos_tab[li * half_d ..][0..half_d];
        const sr = sin_tab[li * half_d ..][0..half_d];
        for (0..h) |hi| {
            const dr = dx[(li * h + hi) * d ..][0..d];
            for (0..half_d) |p| {
                const dy0 = dr[p * 2];
                const dy1 = dr[p * 2 + 1];
                const c = cr[p];
                const s = sr[p];
                dr[p * 2] = dy0 * c + dy1 * s;
                dr[p * 2 + 1] = -dy0 * s + dy1 * c;
            }
        }
    }
}

// ============================================================================
// 8. Multi-Head Attention (SDPA + optional QK RMSNorm + ND-RoPE + window + bias)
// ============================================================================

pub const MHACache = struct {
    qkv: []f32, // [L, 3*D]
    q_raw: []f32, // [L, D] after split_qkv
    k_raw: []f32, // [L, D]
    q_rope: []f32, // [L, D] after rope (input to QK RMSNorm)
    k_rope: []f32, // [L, D]
    q: []f32, // [L, D] after QK RMSNorm
    k: []f32, // [L, D]
    v: []f32, // [L, D]
    attn_out: []f32, // [L, D]
    probs: []f32, // [H, L, L] softmax weights
    h_qkv: ?[]f32 = null,
    h_proj: ?[]f32 = null,

    pub fn init(allocator: Allocator, l: usize, d: usize, h: usize, r_qkv: usize, r_proj: usize) !MHACache {
        const ld = l * d;
        const qkv = try allocator.alloc(f32, ld * 3);
        errdefer allocator.free(qkv);
        const q_raw = try allocator.alloc(f32, ld);
        errdefer allocator.free(q_raw);
        const k_raw = try allocator.alloc(f32, ld);
        errdefer allocator.free(k_raw);
        const q_rope = try allocator.alloc(f32, ld);
        errdefer allocator.free(q_rope);
        const k_rope = try allocator.alloc(f32, ld);
        errdefer allocator.free(k_rope);
        const q = try allocator.alloc(f32, ld);
        errdefer allocator.free(q);
        const k = try allocator.alloc(f32, ld);
        errdefer allocator.free(k);
        const v = try allocator.alloc(f32, ld);
        errdefer allocator.free(v);
        const attn_out = try allocator.alloc(f32, ld);
        errdefer allocator.free(attn_out);
        const probs = try allocator.alloc(f32, h * l * l);
        errdefer allocator.free(probs);
        const h_qkv = if (r_qkv > 0) try allocator.alloc(f32, l * r_qkv) else null;
        errdefer if (h_qkv) |p| allocator.free(p);
        const h_proj = if (r_proj > 0) try allocator.alloc(f32, l * r_proj) else null;
        return .{
            .qkv = qkv,
            .q_raw = q_raw,
            .k_raw = k_raw,
            .q_rope = q_rope,
            .k_rope = k_rope,
            .q = q,
            .k = k,
            .v = v,
            .attn_out = attn_out,
            .probs = probs,
            .h_qkv = h_qkv,
            .h_proj = h_proj,
        };
    }

    pub fn deinit(self: *MHACache, allocator: Allocator) void {
        allocator.free(self.qkv);
        allocator.free(self.q_raw);
        allocator.free(self.k_raw);
        allocator.free(self.q_rope);
        allocator.free(self.k_rope);
        allocator.free(self.q);
        allocator.free(self.k);
        allocator.free(self.v);
        allocator.free(self.attn_out);
        allocator.free(self.probs);
        if (self.h_qkv) |p| allocator.free(p);
        if (self.h_proj) |p| allocator.free(p);
        self.* = undefined;
    }
};

fn windowBounds(li: usize, l: usize, n_queries: u32, n_keys: u32) struct { lo: usize, hi: usize } {
    if (n_queries == 0) return .{ .lo = 0, .hi = l };
    const nq: isize = @intCast(n_queries);
    const nk: isize = @intCast(n_keys);
    const block_start: isize = @divTrunc(@as(isize, @intCast(li)), nq) * nq;
    const off_lo: isize = @divTrunc(nk - nq, 2);
    const off_hi: isize = @divTrunc(nq + nk, 2);
    const lo: usize = @intCast(@max(0, block_start - off_lo));
    const hi: usize = @intCast(@min(@as(isize, @intCast(l)), block_start + off_hi));
    return .{ .lo = lo, .hi = hi };
}

pub const MHASpec = struct {
    qkv: LinearRef,
    proj: LinearRef,
    q_norm: ?[]const f32 = null, // [head_dim]
    k_norm: ?[]const f32 = null, // [head_dim]
    dq_norm: ?[]f32 = null,
    dk_norm: ?[]f32 = null,
    cos_tab: ?[]const f32 = null, // [L, head_dim/2]
    sin_tab: ?[]const f32 = null,
    attn_bias: ?[]const f32 = null, // [L, L, H]
    qk_eps: f32 = 1e-8,
    qk_eps_outside: bool = true,
    num_heads: usize,
    head_dim: usize,
    n_queries: u32 = 0,
    n_keys: u32 = 0,
};

pub fn mhaForward(
    spec: MHASpec,
    x: []const f32,
    y: []f32,
    l: usize,
    cache: *MHACache,
    tmp_h: []f32,
) void {
    const h = spec.num_heads;
    const hd = spec.head_dim;
    const d = h * hd;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // 1. qkv projection
    linearForward(spec.qkv, x, cache.qkv, l, cache.h_qkv, tmp_h);

    // 2. Split packed QKV [L, 3*D] -> q, k, v [L, D]
    for (0..l) |li| {
        const src = cache.qkv[li * 3 * d ..][0 .. 3 * d];
        @memcpy(cache.q_raw[li * d ..][0..d], src[0..d]);
        @memcpy(cache.k_raw[li * d ..][0..d], src[d .. 2 * d]);
        @memcpy(cache.v[li * d ..][0..d], src[2 * d .. 3 * d]);
    }

    // 3. Optional ND-RoPE
    @memcpy(cache.q_rope, cache.q_raw);
    @memcpy(cache.k_rope, cache.k_raw);
    if (spec.cos_tab) |cs| {
        const sn = spec.sin_tab.?;
        ropeNDForward(cache.q_rope, cs, sn, l, h, hd);
        ropeNDForward(cache.k_rope, cs, sn, l, h, hd);
    }

    // 4. Optional QK RMSNorm (SF2 uses eps=1e-8 outside sqrt)
    if (spec.q_norm) |qn| {
        rmsNormForward(cache.q_rope, qn, cache.q, l * h, hd, spec.qk_eps, spec.qk_eps_outside);
    } else {
        @memcpy(cache.q, cache.q_rope);
    }
    if (spec.k_norm) |kn| {
        rmsNormForward(cache.k_rope, kn, cache.k, l * h, hd, spec.qk_eps, spec.qk_eps_outside);
    } else {
        @memcpy(cache.k, cache.k_rope);
    }

    // 5. SDPA (exact softmax, optional window & additive pair bias)
    @memset(cache.probs, 0.0);
    @memset(cache.attn_out, 0.0);
    for (0..h) |hi| {
        for (0..l) |li| {
            const win = windowBounds(li, l, spec.n_queries, spec.n_keys);
            const q_vec = cache.q[(li * h + hi) * hd ..][0..hd];
            const p_row = cache.probs[(hi * l + li) * l ..][0..l];

            var max_s: f32 = -std.math.inf(f32);
            for (win.lo..win.hi) |kj| {
                const k_vec = cache.k[(kj * h + hi) * hd ..][0..hd];
                var dot: f32 = 0.0;
                for (q_vec, k_vec) |qv, kv| dot += qv * kv;
                var s = dot * scale;
                if (spec.attn_bias) |bias| s += bias[(li * l + kj) * h + hi];
                p_row[kj] = s;
                if (s > max_s) max_s = s;
            }
            var sum_e: f64 = 0.0;
            for (win.lo..win.hi) |kj| {
                const e = @exp(@as(f64, p_row[kj] - max_s));
                p_row[kj] = @floatCast(e);
                sum_e += e;
            }
            const inv_sum: f32 = if (sum_e > 0.0) @floatCast(1.0 / sum_e) else 0.0;
            const o_vec = cache.attn_out[(li * h + hi) * hd ..][0..hd];
            for (win.lo..win.hi) |kj| {
                const p = p_row[kj] * inv_sum;
                p_row[kj] = p;
                const v_vec = cache.v[(kj * h + hi) * hd ..][0..hd];
                for (o_vec, v_vec) |*ov, vv| ov.* += p * vv;
            }
        }
    }

    // 6. Output projection
    linearForward(spec.proj, cache.attn_out, y, l, cache.h_proj, tmp_h);
}

pub const MHABackwardScratch = struct {
    d_attn_out: []f32, // [L, D]
    dq: []f32, // [L, D]
    dk: []f32, // [L, D]
    dv: []f32, // [L, D]
    dq_rope: []f32, // [L, D]
    dk_rope: []f32, // [L, D]
    dqkv: []f32, // [L, 3*D]
    ds_row: []f32, // [L]

    pub fn init(allocator: Allocator, l: usize, d: usize) !MHABackwardScratch {
        const ld = l * d;
        const d_attn_out = try allocator.alloc(f32, ld);
        errdefer allocator.free(d_attn_out);
        const dq = try allocator.alloc(f32, ld);
        errdefer allocator.free(dq);
        const dk = try allocator.alloc(f32, ld);
        errdefer allocator.free(dk);
        const dv = try allocator.alloc(f32, ld);
        errdefer allocator.free(dv);
        const dq_rope = try allocator.alloc(f32, ld);
        errdefer allocator.free(dq_rope);
        const dk_rope = try allocator.alloc(f32, ld);
        errdefer allocator.free(dk_rope);
        const dqkv = try allocator.alloc(f32, ld * 3);
        errdefer allocator.free(dqkv);
        const ds_row = try allocator.alloc(f32, l);
        return .{
            .d_attn_out = d_attn_out,
            .dq = dq,
            .dk = dk,
            .dv = dv,
            .dq_rope = dq_rope,
            .dk_rope = dk_rope,
            .dqkv = dqkv,
            .ds_row = ds_row,
        };
    }

    pub fn deinit(self: *MHABackwardScratch, allocator: Allocator) void {
        allocator.free(self.d_attn_out);
        allocator.free(self.dq);
        allocator.free(self.dk);
        allocator.free(self.dv);
        allocator.free(self.dq_rope);
        allocator.free(self.dk_rope);
        allocator.free(self.dqkv);
        allocator.free(self.ds_row);
        self.* = undefined;
    }
};

pub fn mhaBackward(
    spec: MHASpec,
    x: []const f32,
    dy: []const f32,
    dx: []f32,
    dx_accum: bool,
    l: usize,
    cache: *const MHACache,
    ws: *MHABackwardScratch,
    tmp_dyb: []f32,
) void {
    const h = spec.num_heads;
    const hd = spec.head_dim;
    const d = h * hd;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    // 1. Backprop output projection
    linearBackward(spec.proj, cache.attn_out, dy, l, cache.h_proj, ws.d_attn_out, false, null, null, tmp_dyb);

    // 2. Backprop SDPA
    @memset(ws.dq, 0.0);
    @memset(ws.dk, 0.0);
    @memset(ws.dv, 0.0);
    for (0..h) |hi| {
        for (0..l) |li| {
            const win = windowBounds(li, l, spec.n_queries, spec.n_keys);
            const do_vec = ws.d_attn_out[(li * h + hi) * hd ..][0..hd];
            const p_row = cache.probs[(hi * l + li) * l ..][0..l];
            const dq_vec = ws.dq[(li * h + hi) * hd ..][0..hd];

            // dp[kj] = dot(do, v[kj]), and dv[kj] += p[kj] * do
            var sum_p_dp: f64 = 0.0;
            for (win.lo..win.hi) |kj| {
                const p = p_row[kj];
                const v_vec = cache.v[(kj * h + hi) * hd ..][0..hd];
                const dv_vec = ws.dv[(kj * h + hi) * hd ..][0..hd];
                var dp: f32 = 0.0;
                for (do_vec, v_vec, dv_vec) |dov, vv, *dvv| {
                    dp += dov * vv;
                    dvv.* += p * dov;
                }
                ws.ds_row[kj] = dp;
                sum_p_dp += @as(f64, p) * @as(f64, dp);
            }
            const dot_s: f32 = @floatCast(sum_p_dp);
            // ds[kj] = p[kj] * (dp[kj] - sum_p_dp)
            const q_vec = cache.q[(li * h + hi) * hd ..][0..hd];
            for (win.lo..win.hi) |kj| {
                const ds_scaled = scale * p_row[kj] * (ws.ds_row[kj] - dot_s);
                const k_vec = cache.k[(kj * h + hi) * hd ..][0..hd];
                const dk_vec = ws.dk[(kj * h + hi) * hd ..][0..hd];
                for (dq_vec, dk_vec, k_vec, q_vec) |*dqv, *dkv, kv, qv| {
                    dqv.* += ds_scaled * kv;
                    dkv.* += ds_scaled * qv;
                }
            }
        }
    }

    // 3. Backprop QK RMSNorm
    if (spec.q_norm) |qn| {
        rmsNormBackward(cache.q_rope, qn, ws.dq, ws.dq_rope, spec.dq_norm, l * h, hd, spec.qk_eps, spec.qk_eps_outside, false);
    } else {
        @memcpy(ws.dq_rope, ws.dq);
    }
    if (spec.k_norm) |kn| {
        rmsNormBackward(cache.k_rope, kn, ws.dk, ws.dk_rope, spec.dk_norm, l * h, hd, spec.qk_eps, spec.qk_eps_outside, false);
    } else {
        @memcpy(ws.dk_rope, ws.dk);
    }

    // 4. Backprop ND-RoPE
    if (spec.cos_tab) |cs| {
        const sn = spec.sin_tab.?;
        ropeNDBackward(ws.dq_rope, cs, sn, l, h, hd);
        ropeNDBackward(ws.dk_rope, cs, sn, l, h, hd);
    }

    // 5. Pack dqkv [L, 3*D]
    for (0..l) |li| {
        const dst = ws.dqkv[li * 3 * d ..][0 .. 3 * d];
        @memcpy(dst[0..d], ws.dq_rope[li * d ..][0..d]);
        @memcpy(dst[d .. 2 * d], ws.dk_rope[li * d ..][0..d]);
        @memcpy(dst[2 * d .. 3 * d], ws.dv[li * d ..][0..d]);
    }

    // 6. Backprop qkv projection
    linearBackward(spec.qkv, x, ws.dqkv, l, cache.h_qkv, dx, dx_accum, null, null, tmp_dyb);
}

// ============================================================================
// 9. DiTBlock / TransformerBlock (exact match to src/sf2.zig runBlockBiased)
// ============================================================================

pub const DiTBlockSpec = struct {
    mha: MHASpec,
    w1: LinearRef,
    w2: LinearRef,
    w3: LinearRef,
    ada_ln: ?LinearRef = null, // [6*D, D] with bias
    ln_eps: f32 = 1e-6,
    hidden_size: usize,
    mlp_hidden: usize,
};

pub const DiTBlockCache = struct {
    c_silu: []f32, // [D]
    mod6: []f32, // [6*D]
    h1: []f32, // [L, D]
    attn_proj: []f32, // [L, D]
    x1: []f32, // [L, D] = x + gate_msa * attn_proj
    h2: []f32, // [L, D]
    mlp_proj: []f32, // [L, D]
    mha: MHACache,
    swiglu: SwiGLUCache,

    pub fn init(allocator: Allocator, l: usize, spec: DiTBlockSpec) !DiTBlockCache {
        const d = spec.hidden_size;
        const ld = l * d;
        const c_silu = try allocator.alloc(f32, d);
        errdefer allocator.free(c_silu);
        const mod6 = try allocator.alloc(f32, 6 * d);
        errdefer allocator.free(mod6);
        const h1 = try allocator.alloc(f32, ld);
        errdefer allocator.free(h1);
        const attn_proj = try allocator.alloc(f32, ld);
        errdefer allocator.free(attn_proj);
        const x1 = try allocator.alloc(f32, ld);
        errdefer allocator.free(x1);
        const h2 = try allocator.alloc(f32, ld);
        errdefer allocator.free(h2);
        const mlp_proj = try allocator.alloc(f32, ld);
        errdefer allocator.free(mlp_proj);
        var mha_c = try MHACache.init(
            allocator,
            l,
            d,
            spec.mha.num_heads,
            if (spec.mha.qkv.adapter) |a| a.rank else 0,
            if (spec.mha.proj.adapter) |a| a.rank else 0,
        );
        errdefer mha_c.deinit(allocator);
        const swi_c = try SwiGLUCache.init(
            allocator,
            l,
            spec.mlp_hidden,
            if (spec.w1.adapter) |a| a.rank else 0,
            if (spec.w2.adapter) |a| a.rank else 0,
            if (spec.w3.adapter) |a| a.rank else 0,
        );
        return .{
            .c_silu = c_silu,
            .mod6 = mod6,
            .h1 = h1,
            .attn_proj = attn_proj,
            .x1 = x1,
            .h2 = h2,
            .mlp_proj = mlp_proj,
            .mha = mha_c,
            .swiglu = swi_c,
        };
    }

    pub fn deinit(self: *DiTBlockCache, allocator: Allocator) void {
        allocator.free(self.c_silu);
        allocator.free(self.mod6);
        allocator.free(self.h1);
        allocator.free(self.attn_proj);
        allocator.free(self.x1);
        allocator.free(self.h2);
        allocator.free(self.mlp_proj);
        self.mha.deinit(allocator);
        self.swiglu.deinit(allocator);
        self.* = undefined;
    }
};

pub const DiTBackwardScratch = struct {
    dmod6: []f32, // [6*D]
    dcs: []f32, // [D]
    dmlp_proj: []f32, // [L, D]
    dh2: []f32, // [L, D]
    dx1: []f32, // [L, D]
    dattn_proj: []f32, // [L, D]
    dh1: []f32, // [L, D]
    dz: []f32, // [L, mlp_hidden]
    du: []f32, // [L, mlp_hidden]
    dv: []f32, // [L, mlp_hidden]
    mha_ws: MHABackwardScratch,
    tmp_dyb: []f32,

    pub fn init(allocator: Allocator, l: usize, d: usize, mlp_h: usize, max_r: usize) !DiTBackwardScratch {
        const ld = l * d;
        const lm = l * mlp_h;
        const dmod6 = try allocator.alloc(f32, 6 * d);
        errdefer allocator.free(dmod6);
        const dcs = try allocator.alloc(f32, d);
        errdefer allocator.free(dcs);
        const dmlp_proj = try allocator.alloc(f32, ld);
        errdefer allocator.free(dmlp_proj);
        const dh2 = try allocator.alloc(f32, ld);
        errdefer allocator.free(dh2);
        const dx1 = try allocator.alloc(f32, ld);
        errdefer allocator.free(dx1);
        const dattn_proj = try allocator.alloc(f32, ld);
        errdefer allocator.free(dattn_proj);
        const dh1 = try allocator.alloc(f32, ld);
        errdefer allocator.free(dh1);
        const dz = try allocator.alloc(f32, lm);
        errdefer allocator.free(dz);
        const du = try allocator.alloc(f32, lm);
        errdefer allocator.free(du);
        const dv = try allocator.alloc(f32, lm);
        errdefer allocator.free(dv);
        var mha_ws = try MHABackwardScratch.init(allocator, l, d);
        errdefer mha_ws.deinit(allocator);
        const tmp_dyb = try allocator.alloc(f32, @max(l * max_r, 1));
        return .{
            .dmod6 = dmod6,
            .dcs = dcs,
            .dmlp_proj = dmlp_proj,
            .dh2 = dh2,
            .dx1 = dx1,
            .dattn_proj = dattn_proj,
            .dh1 = dh1,
            .dz = dz,
            .du = du,
            .dv = dv,
            .mha_ws = mha_ws,
            .tmp_dyb = tmp_dyb,
        };
    }

    pub fn deinit(self: *DiTBackwardScratch, allocator: Allocator) void {
        allocator.free(self.dmod6);
        allocator.free(self.dcs);
        allocator.free(self.dmlp_proj);
        allocator.free(self.dh2);
        allocator.free(self.dx1);
        allocator.free(self.dattn_proj);
        allocator.free(self.dh1);
        allocator.free(self.dz);
        allocator.free(self.du);
        allocator.free(self.dv);
        self.mha_ws.deinit(allocator);
        allocator.free(self.tmp_dyb);
        self.* = undefined;
    }
};

pub fn ditBlockForward(
    spec: DiTBlockSpec,
    x: []const f32,
    c: ?[]const f32,
    y: []f32,
    l: usize,
    cache: *DiTBlockCache,
    tmp_h: []f32,
) void {
    const d = spec.hidden_size;
    if (spec.ada_ln) |ada| {
        siluForward(c.?, cache.c_silu);
        linearForward(ada, cache.c_silu, cache.mod6, 1, null, tmp_h);
        modulateLNForward(x, cache.mod6[0..d], cache.mod6[d .. 2 * d], cache.h1, l, d, spec.ln_eps);
    } else {
        layerNormForward(x, null, null, cache.h1, null, null, l, d, spec.ln_eps);
    }

    mhaForward(spec.mha, cache.h1, cache.attn_proj, l, &cache.mha, tmp_h);

    if (spec.ada_ln != null) {
        const gate_msa = cache.mod6[2 * d .. 3 * d];
        for (0..l) |r| {
            for (0..d) |j| {
                cache.x1[r * d + j] = x[r * d + j] + gate_msa[j] * cache.attn_proj[r * d + j];
            }
        }
        modulateLNForward(cache.x1, cache.mod6[3 * d .. 4 * d], cache.mod6[4 * d .. 5 * d], cache.h2, l, d, spec.ln_eps);
    } else {
        for (x, cache.attn_proj, cache.x1) |xv, av, *o| o.* = xv + av;
        layerNormForward(cache.x1, null, null, cache.h2, null, null, l, d, spec.ln_eps);
    }

    swigluForward(spec.w1, spec.w2, spec.w3, cache.h2, cache.mlp_proj, l, &cache.swiglu, tmp_h);

    if (spec.ada_ln != null) {
        const gate_mlp = cache.mod6[5 * d .. 6 * d];
        for (0..l) |r| {
            for (0..d) |j| {
                y[r * d + j] = cache.x1[r * d + j] + gate_mlp[j] * cache.mlp_proj[r * d + j];
            }
        }
    } else {
        for (cache.x1, cache.mlp_proj, y) |xv, mv, *o| o.* = xv + mv;
    }
}

pub fn ditBlockBackward(
    spec: DiTBlockSpec,
    x: []const f32,
    c: ?[]const f32,
    dy: []const f32,
    dx: []f32,
    dc: ?[]f32,
    d_ada_w: ?[]f32,
    d_ada_b: ?[]f32,
    l: usize,
    cache: *const DiTBlockCache,
    ws: *DiTBackwardScratch,
) void {
    const d = spec.hidden_size;
    @memset(ws.dmod6, 0.0);

    // 1. y = x1 + gate_mlp * mlp_proj
    if (spec.ada_ln != null) {
        const gate_mlp = cache.mod6[5 * d .. 6 * d];
        const dgate_mlp = ws.dmod6[5 * d .. 6 * d];
        for (0..l) |r| {
            for (0..d) |j| {
                const dyv = dy[r * d + j];
                ws.dx1[r * d + j] = dyv;
                ws.dmlp_proj[r * d + j] = dyv * gate_mlp[j];
                dgate_mlp[j] += dyv * cache.mlp_proj[r * d + j];
            }
        }
    } else {
        @memcpy(ws.dx1, dy);
        @memcpy(ws.dmlp_proj, dy);
    }

    // 2. MLP backward
    swigluBackward(spec.w1, spec.w2, spec.w3, cache.h2, ws.dmlp_proj, ws.dh2, false, &cache.swiglu, ws.dz, ws.du, ws.dv, ws.tmp_dyb);

    // 3. norm2 / modulate2 backward -> dx1 += ...
    if (spec.ada_ln != null) {
        modulateLNBackward(cache.x1, cache.mod6[4 * d .. 5 * d], ws.dh2, ws.dx1, ws.dmod6[3 * d .. 4 * d], ws.dmod6[4 * d .. 5 * d], l, d, spec.ln_eps, true);
    } else {
        layerNormBackward(cache.x1, null, ws.dh2, ws.dx1, null, null, l, d, spec.ln_eps, true);
    }

    // 4. x1 = x + gate_msa * attn_proj
    if (spec.ada_ln != null) {
        const gate_msa = cache.mod6[2 * d .. 3 * d];
        const dgate_msa = ws.dmod6[2 * d .. 3 * d];
        for (0..l) |r| {
            for (0..d) |j| {
                const dx1v = ws.dx1[r * d + j];
                dx[r * d + j] = dx1v;
                ws.dattn_proj[r * d + j] = dx1v * gate_msa[j];
                dgate_msa[j] += dx1v * cache.attn_proj[r * d + j];
            }
        }
    } else {
        @memcpy(dx, ws.dx1);
        @memcpy(ws.dattn_proj, ws.dx1);
    }

    // 5. MHA backward
    mhaBackward(spec.mha, cache.h1, ws.dattn_proj, ws.dh1, false, l, &cache.mha, &ws.mha_ws, ws.tmp_dyb);

    // 6. norm1 / modulate1 backward -> dx += ...
    if (spec.ada_ln) |ada| {
        modulateLNBackward(x, cache.mod6[d .. 2 * d], ws.dh1, dx, ws.dmod6[0..d], ws.dmod6[d .. 2 * d], l, d, spec.ln_eps, true);
        // 7. mod6 = ada(silu(c))
        linearBackward(ada, cache.c_silu, ws.dmod6, 1, null, ws.dcs, false, d_ada_w, d_ada_b, ws.tmp_dyb);
        if (dc) |dc_buf| {
            siluBackward(c.?, ws.dcs, dc_buf, true);
        }
    } else {
        layerNormBackward(x, null, ws.dh1, dx, null, null, l, d, spec.ln_eps, true);
    }
}

// ============================================================================
// 10. Rectified Flow-Matching Velocity MSE Loss + Pairwise Distance Loss
// ============================================================================

pub const FlowLossResult = struct {
    total_loss: f32,
    vel_loss: f32,
    dist_loss: f32,
};

/// Exact rectified flow-matching loss and gradient w.r.t. `v_pred`.
///
/// - `x_t`: `[n_atoms * 3]` noisy interpolated coords `x_t = (1 - t) * x_0 + t * x_1_aligned`
/// - `x_1_aligned`: `[n_atoms * 3]` clean target coords (already Kabsch-aligned to `x_0`)
/// - `u_target`: `[n_atoms * 3]` target velocity `x_1_aligned - x_0`
/// - `v_pred`: `[n_atoms * 3]` predicted velocity
/// - `mask`: optional `[n_atoms]` (1.0 valid atom, 0.0 masked)
/// - `t`: flow time in `[0, 1]`
/// - `dist_weight`: optional weight on pairwise distance MSE loss on `x1_hat = x_t + (1 - t) * v_pred`
/// - `dv_pred`: output gradient `[n_atoms * 3]` (overwritten)
pub fn flowMatchingLoss(
    x_t: []const f32,
    x_1_aligned: []const f32,
    u_target: []const f32,
    v_pred: []const f32,
    mask: ?[]const f32,
    n_atoms: usize,
    t: f32,
    dist_weight: f32,
    dv_pred: []f32,
) FlowLossResult {
    const n3 = n_atoms * 3;
    std.debug.assert(v_pred.len == n3 and u_target.len == n3 and dv_pred.len == n3);
    @memset(dv_pred, 0.0);

    var valid_atoms: f64 = 0.0;
    for (0..n_atoms) |i| {
        const w: f64 = if (mask) |mk| mk[i] else 1.0;
        valid_atoms += w;
    }
    if (valid_atoms == 0.0) return .{ .total_loss = 0.0, .vel_loss = 0.0, .dist_loss = 0.0 };

    // Velocity MSE loss
    const inv_vel_denom: f64 = 1.0 / (valid_atoms * 3.0);
    var vel_sum: f64 = 0.0;
    for (0..n_atoms) |i| {
        const w: f64 = if (mask) |mk| mk[i] else 1.0;
        if (w == 0.0) continue;
        for (0..3) |c| {
            const idx = i * 3 + c;
            const diff: f64 = @as(f64, v_pred[idx]) - @as(f64, u_target[idx]);
            vel_sum += w * diff * diff;
            dv_pred[idx] = @floatCast(2.0 * w * diff * inv_vel_denom);
        }
    }
    const vel_loss: f32 = @floatCast(vel_sum * inv_vel_denom);

    var dist_loss: f32 = 0.0;
    if (dist_weight > 0.0 and n_atoms >= 2) {
        const dist_eps: f64 = 1e-8;
        const one_minus_t: f64 = 1.0 - @as(f64, t);
        var pair_count: f64 = 0.0;
        for (0..n_atoms) |i| {
            const wi: f64 = if (mask) |mk| mk[i] else 1.0;
            if (wi == 0.0) continue;
            for (i + 1..n_atoms) |j| {
                const wj: f64 = if (mask) |mk| mk[j] else 1.0;
                pair_count += wi * wj;
            }
        }
        if (pair_count > 0.0) {
            const inv_pairs: f64 = 1.0 / pair_count;
            var dist_sum: f64 = 0.0;
            const scale_grad = 2.0 * @as(f64, dist_weight) * inv_pairs * one_minus_t;
            for (0..n_atoms) |i| {
                const wi: f64 = if (mask) |mk| mk[i] else 1.0;
                if (wi == 0.0) continue;
                const pxi = @as(f64, x_t[i * 3 + 0]) + one_minus_t * @as(f64, v_pred[i * 3 + 0]);
                const pyi = @as(f64, x_t[i * 3 + 1]) + one_minus_t * @as(f64, v_pred[i * 3 + 1]);
                const pzi = @as(f64, x_t[i * 3 + 2]) + one_minus_t * @as(f64, v_pred[i * 3 + 2]);
                const txi: f64 = x_1_aligned[i * 3 + 0];
                const tyi: f64 = x_1_aligned[i * 3 + 1];
                const tzi: f64 = x_1_aligned[i * 3 + 2];

                for (i + 1..n_atoms) |j| {
                    const wj: f64 = if (mask) |mk| mk[j] else 1.0;
                    const wp = wi * wj;
                    if (wp == 0.0) continue;
                    const pxj = @as(f64, x_t[j * 3 + 0]) + one_minus_t * @as(f64, v_pred[j * 3 + 0]);
                    const pyj = @as(f64, x_t[j * 3 + 1]) + one_minus_t * @as(f64, v_pred[j * 3 + 1]);
                    const pzj = @as(f64, x_t[j * 3 + 2]) + one_minus_t * @as(f64, v_pred[j * 3 + 2]);
                    const txj: f64 = x_1_aligned[j * 3 + 0];
                    const tyj: f64 = x_1_aligned[j * 3 + 1];
                    const tzj: f64 = x_1_aligned[j * 3 + 2];

                    const dxp = pxi - pxj;
                    const dyp = pyi - pyj;
                    const dzp = pzi - pzj;
                    const d_pred = @sqrt(dxp * dxp + dyp * dyp + dzp * dzp + dist_eps);

                    const dxt = txi - txj;
                    const dyt = tyi - tyj;
                    const dzt = tzi - tzj;
                    const d_tgt = @sqrt(dxt * dxt + dyt * dyt + dzt * dzt + dist_eps);

                    const err = d_pred - d_tgt;
                    dist_sum += wp * err * err;

                    const coef = scale_grad * wp * err / d_pred;
                    const gx: f32 = @floatCast(coef * dxp);
                    const gy: f32 = @floatCast(coef * dyp);
                    const gz: f32 = @floatCast(coef * dzp);
                    dv_pred[i * 3 + 0] += gx;
                    dv_pred[i * 3 + 1] += gy;
                    dv_pred[i * 3 + 2] += gz;
                    dv_pred[j * 3 + 0] -= gx;
                    dv_pred[j * 3 + 1] -= gy;
                    dv_pred[j * 3 + 2] -= gz;
                }
            }
            dist_loss = @floatCast(dist_sum * inv_pairs);
        }
    }

    return .{
        .total_loss = vel_loss + dist_weight * dist_loss,
        .vel_loss = vel_loss,
        .dist_loss = dist_loss,
    };
}

/// Align clean target `x_1` rigidly onto `ref` using the repo's exact 3x3 Jacobi SVD Kabsch routine.
pub fn alignTargetKabsch(x_1: []const f32, ref: []const f32, mask: []const f32, n_atoms: usize, x_1_out: []f32) void {
    boltz2.weightedRigidAlign(x_1, ref, mask, @intCast(n_atoms), x_1_out);
}

// ============================================================================
// Unit tests (finite-difference gradient checks — fast, pure CPU)
// ============================================================================

fn fdCheck(
    comptime ctx_type: type,
    ctx: ctx_type,
    loss_fn: *const fn (ctx_type) f64,
    param: []f32,
    grad: []const f32,
    eps: f64,
    tol: f64,
) !void {
    for (param, grad) |*pv, gv| {
        const orig = pv.*;
        pv.* = @floatCast(@as(f64, orig) + eps);
        const lp = loss_fn(ctx);
        pv.* = @floatCast(@as(f64, orig) - eps);
        const lm = loss_fn(ctx);
        pv.* = orig;
        const fd = (lp - lm) / (2.0 * eps);
        const err = @abs(fd - @as(f64, gv));
        if (err > tol) {
            std.debug.print("FD mismatch: analytic={d:.8} fd={d:.8} err={d:.8}\n", .{ gv, fd, err });
            return error.GradientCheckFailed;
        }
    }
}

test "autograd Linear+LoRA matches finite differences" {
    const a = std.testing.allocator;
    const m = 3;
    const in_d = 5;
    const out_d = 4;
    const r = 2;

    var prng = std.Random.DefaultPrng.init(11);
    var adapter = try lora.LayerAdapter.initKaimingZero(a, "t.qkv", in_d, out_d, r, 4.0, prng.random());
    defer adapter.deinit(a);
    for (adapter.b) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.4;
    var lg = try LoraGrad.init(a, &adapter);
    defer lg.deinit(a);

    var w: [out_d * in_d]f32 = undefined;
    var b: [out_d]f32 = undefined;
    var x: [m * in_d]f32 = undefined;
    var dy: [m * out_d]f32 = undefined;
    for (&w) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.5;
    for (&b) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.2;
    for (&x) |*v| v.* = (prng.random().float(f32) - 0.5) * 1.0;
    for (&dy) |*v| v.* = (prng.random().float(f32) - 0.5) * 1.0;

    const lin = LinearRef{ .w = &w, .b = &b, .in_dim = in_d, .out_dim = out_d, .adapter = &adapter, .grad = &lg };
    var y: [m * out_d]f32 = undefined;
    var h: [m * r]f32 = undefined;
    var tmp: [m * r]f32 = undefined;
    var dx: [m * in_d]f32 = undefined;
    var db: [out_d]f32 = @splat(0.0);

    linearForward(lin, &x, &y, m, &h, &tmp);
    linearBackward(lin, &x, &dy, m, &h, &dx, false, null, &db, &tmp);

    const Ctx = struct {
        lin: LinearRef,
        x: []const f32,
        dy: []const f32,
        fn eval(c: @This()) f64 {
            var yy: [m * out_d]f32 = undefined;
            var tt: [m * r]f32 = undefined;
            linearForward(c.lin, c.x, &yy, m, null, &tt);
            var s: f64 = 0.0;
            for (yy, c.dy) |yv, dv| s += @as(f64, yv) * @as(f64, dv);
            return s;
        }
    };
    const ctx = Ctx{ .lin = lin, .x = &x, .dy = &dy };
    try fdCheck(Ctx, ctx, Ctx.eval, adapter.a, lg.da, 1e-3, 1e-3);
    try fdCheck(Ctx, ctx, Ctx.eval, adapter.b, lg.db, 1e-3, 1e-3);
    try fdCheck(Ctx, ctx, Ctx.eval, &x, &dx, 1e-3, 1e-3);
}

test "autograd LayerNorm, RMSNorm (in/out), SiLU, GELU match finite differences" {
    var prng = std.Random.DefaultPrng.init(23);
    const rows = 2;
    const dim = 6;
    var x: [rows * dim]f32 = undefined;
    var w: [dim]f32 = undefined;
    var b: [dim]f32 = undefined;
    var dy: [rows * dim]f32 = undefined;
    for (&x) |*v| v.* = (prng.random().float(f32) - 0.5) * 2.0;
    for (&w) |*v| v.* = 0.5 + prng.random().float(f32);
    for (&b) |*v| v.* = (prng.random().float(f32) - 0.5) * 0.3;
    for (&dy) |*v| v.* = (prng.random().float(f32) - 0.5) * 1.0;

    var dx: [rows * dim]f32 = undefined;
    var dw: [dim]f32 = @splat(0.0);
    var db: [dim]f32 = @splat(0.0);

    // LayerNorm
    layerNormBackward(&x, &w, &dy, &dx, &dw, &db, rows, dim, 1e-6, false);
    const LnCtx = struct {
        x: []const f32,
        w: []const f32,
        b: []const f32,
        dy: []const f32,
        fn eval(c: @This()) f64 {
            var y: [rows * dim]f32 = undefined;
            layerNormForward(c.x, c.w, c.b, &y, null, null, rows, dim, 1e-6);
            var s: f64 = 0.0;
            for (y, c.dy) |yv, dv| s += @as(f64, yv) * @as(f64, dv);
            return s;
        }
    };
    const lctx = LnCtx{ .x = &x, .w = &w, .b = &b, .dy = &dy };
    try fdCheck(LnCtx, lctx, LnCtx.eval, &x, &dx, 1e-3, 1e-2);
    try fdCheck(LnCtx, lctx, LnCtx.eval, &w, &dw, 1e-3, 1e-2);
    try fdCheck(LnCtx, lctx, LnCtx.eval, &b, &db, 1e-3, 1e-2);

    // RMSNorm (eps_outside = true, SF2 QK-norm)
    inline for (.{ true, false }) |eps_out| {
        @memset(&dw, 0.0);
        rmsNormBackward(&x, &w, &dy, &dx, &dw, rows, dim, 1e-4, eps_out, false);
        const RmsCtx = struct {
            x: []const f32,
            w: []const f32,
            dy: []const f32,
            eo: bool,
            fn eval(c: @This()) f64 {
                var y: [rows * dim]f32 = undefined;
                rmsNormForward(c.x, c.w, &y, rows, dim, 1e-4, c.eo);
                var s: f64 = 0.0;
                for (y, c.dy) |yv, dv| s += @as(f64, yv) * @as(f64, dv);
                return s;
            }
        };
        const rctx = RmsCtx{ .x = &x, .w = &w, .dy = &dy, .eo = eps_out };
        try fdCheck(RmsCtx, rctx, RmsCtx.eval, &x, &dx, 1e-3, 1e-2);
        try fdCheck(RmsCtx, rctx, RmsCtx.eval, &w, &dw, 1e-3, 1e-2);
    }

    // SiLU & GELU
    siluBackward(&x, &dy, &dx, false);
    const ActCtx = struct {
        x: []const f32,
        dy: []const f32,
        mode: u8,
        fn eval(c: @This()) f64 {
            var y: [rows * dim]f32 = undefined;
            switch (c.mode) {
                0 => siluForward(c.x, &y),
                1 => geluForward(c.x, &y, false),
                else => geluForward(c.x, &y, true),
            }
            var s: f64 = 0.0;
            for (y, c.dy) |yv, dv| s += @as(f64, yv) * @as(f64, dv);
            return s;
        }
    };
    try fdCheck(ActCtx, .{ .x = &x, .dy = &dy, .mode = 0 }, ActCtx.eval, &x, &dx, 1e-3, 1e-2);
    geluBackward(&x, &dy, &dx, false, false);
    try fdCheck(ActCtx, .{ .x = &x, .dy = &dy, .mode = 1 }, ActCtx.eval, &x, &dx, 1e-3, 1e-2);
    geluBackward(&x, &dy, &dx, true, false);
    try fdCheck(ActCtx, .{ .x = &x, .dy = &dy, .mode = 2 }, ActCtx.eval, &x, &dx, 1e-3, 1e-2);
}

test "autograd FlowMatchingLoss + pairwise distance loss matches finite differences" {
    const n_atoms = 4;
    const x_t = [_]f32{ 0.1, -0.2, 0.3, 1.2, 0.4, -0.5, -0.8, 1.1, 0.2, 0.5, -0.9, 1.3 };
    const x_1 = [_]f32{ 0.3, 0.1, 0.4, 1.0, 0.7, -0.2, -0.6, 0.9, 0.5, 0.8, -0.4, 1.0 };
    const u_t = [_]f32{ 0.2, 0.3, 0.1, -0.2, 0.3, 0.3, 0.2, -0.2, 0.3, 0.3, 0.5, -0.3 };
    var v_pred = [_]f32{ 0.15, 0.35, -0.05, -0.1, 0.2, 0.4, 0.25, -0.3, 0.1, 0.4, 0.4, -0.1 };
    var dv: [n_atoms * 3]f32 = undefined;

    _ = flowMatchingLoss(&x_t, &x_1, &u_t, &v_pred, null, n_atoms, 0.4, 0.5, &dv);

    const LossCtx = struct {
        x_t: []const f32,
        x_1: []const f32,
        u_t: []const f32,
        v_pred: []const f32,
        fn eval(c: @This()) f64 {
            var tmp_dv: [n_atoms * 3]f32 = undefined;
            const res = flowMatchingLoss(c.x_t, c.x_1, c.u_t, c.v_pred, null, n_atoms, 0.4, 0.5, &tmp_dv);
            return res.total_loss;
        }
    };
    const ctx = LossCtx{ .x_t = &x_t, .x_1 = &x_1, .u_t = &u_t, .v_pred = &v_pred };
    try fdCheck(LossCtx, ctx, LossCtx.eval, &v_pred, &dv, 1e-3, 1e-2);
}

test "autograd DiTBlock forward + backward matches finite differences" {
    const a = std.testing.allocator;
    const l = 3;
    const d = 8;
    const h = 2;
    const hd = 4;
    const mlp_h = 6;
    const r = 2;

    var prng = std.Random.DefaultPrng.init(99);
    const rng = prng.random();

    const makeW = struct {
        fn alloc(al: Allocator, n: usize, rr: std.Random) ![]f32 {
            const buf = try al.alloc(f32, n);
            for (buf) |*v| v.* = (rr.float(f32) - 0.5) * 0.4;
            return buf;
        }
    }.alloc;

    const w_qkv = try makeW(a, 3 * d * d, rng);
    defer a.free(w_qkv);
    const w_proj = try makeW(a, d * d, rng);
    defer a.free(w_proj);
    const w1 = try makeW(a, mlp_h * d, rng);
    defer a.free(w1);
    const w2 = try makeW(a, d * mlp_h, rng);
    defer a.free(w2);
    const w3 = try makeW(a, mlp_h * d, rng);
    defer a.free(w3);
    const w_ada = try makeW(a, 6 * d * d, rng);
    defer a.free(w_ada);
    const b_ada = try makeW(a, 6 * d, rng);
    defer a.free(b_ada);
    const qn = try makeW(a, hd, rng);
    defer a.free(qn);
    const kn = try makeW(a, hd, rng);
    defer a.free(kn);
    for (qn) |*v| v.* = 0.8 + @abs(v.*);
    for (kn) |*v| v.* = 0.8 + @abs(v.*);

    var ad_qkv = try lora.LayerAdapter.initKaimingZero(a, "b0.qkv", d, 3 * d, r, 4.0, rng);
    defer ad_qkv.deinit(a);
    for (ad_qkv.b) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
    var lg_qkv = try LoraGrad.init(a, &ad_qkv);
    defer lg_qkv.deinit(a);

    var ad_w2 = try lora.LayerAdapter.initKaimingZero(a, "b0.w2", mlp_h, d, r, 4.0, rng);
    defer ad_w2.deinit(a);
    for (ad_w2.b) |*v| v.* = (rng.float(f32) - 0.5) * 0.3;
    var lg_w2 = try LoraGrad.init(a, &ad_w2);
    defer lg_w2.deinit(a);

    const cos_tab = try a.alloc(f32, l * hd / 2);
    defer a.free(cos_tab);
    const sin_tab = try a.alloc(f32, l * hd / 2);
    defer a.free(sin_tab);
    for (0..l * hd / 2) |i| {
        const ang: f32 = @as(f32, @floatFromInt(i)) * 0.37;
        cos_tab[i] = @cos(ang);
        sin_tab[i] = @sin(ang);
    }

    const dqn = try a.alloc(f32, hd);
    defer a.free(dqn);
    const dkn = try a.alloc(f32, hd);
    defer a.free(dkn);
    @memset(dqn, 0.0);
    @memset(dkn, 0.0);

    const spec = DiTBlockSpec{
        .mha = .{
            .qkv = .{ .w = w_qkv, .in_dim = d, .out_dim = 3 * d, .adapter = &ad_qkv, .grad = &lg_qkv },
            .proj = .{ .w = w_proj, .in_dim = d, .out_dim = d },
            .q_norm = qn,
            .k_norm = kn,
            .dq_norm = dqn,
            .dk_norm = dkn,
            .cos_tab = cos_tab,
            .sin_tab = sin_tab,
            .num_heads = h,
            .head_dim = hd,
        },
        .w1 = .{ .w = w1, .in_dim = d, .out_dim = mlp_h },
        .w2 = .{ .w = w2, .in_dim = mlp_h, .out_dim = d, .adapter = &ad_w2, .grad = &lg_w2 },
        .w3 = .{ .w = w3, .in_dim = d, .out_dim = mlp_h },
        .ada_ln = .{ .w = w_ada, .b = b_ada, .in_dim = d, .out_dim = 6 * d },
        .hidden_size = d,
        .mlp_hidden = mlp_h,
    };

    const x = try makeW(a, l * d, rng);
    defer a.free(x);
    const c = try makeW(a, d, rng);
    defer a.free(c);
    const dy = try makeW(a, l * d, rng);
    defer a.free(dy);
    const y = try a.alloc(f32, l * d);
    defer a.free(y);
    const dx = try a.alloc(f32, l * d);
    defer a.free(dx);
    const dc = try a.alloc(f32, d);
    defer a.free(dc);
    @memset(dc, 0.0);

    var cache = try DiTBlockCache.init(a, l, spec);
    defer cache.deinit(a);
    var ws = try DiTBackwardScratch.init(a, l, d, mlp_h, r);
    defer ws.deinit(a);
    const tmp_h = try a.alloc(f32, l * r);
    defer a.free(tmp_h);

    ditBlockForward(spec, x, c, y, l, &cache, tmp_h);
    ditBlockBackward(spec, x, c, dy, dx, dc, null, null, l, &cache, &ws);

    const EvalCtx = struct {
        spec: DiTBlockSpec,
        x: []const f32,
        c: []const f32,
        dy: []const f32,
        cache: *DiTBlockCache,
        y: []f32,
        tmp_h: []f32,
        fn eval(ec: @This()) f64 {
            ditBlockForward(ec.spec, ec.x, ec.c, ec.y, l, ec.cache, ec.tmp_h);
            var s: f64 = 0.0;
            for (ec.y, ec.dy) |yv, dv| s += @as(f64, yv) * @as(f64, dv);
            return s;
        }
    };
    const ectx = EvalCtx{ .spec = spec, .x = x, .c = c, .dy = dy, .cache = &cache, .y = y, .tmp_h = tmp_h };
    try fdCheck(EvalCtx, ectx, EvalCtx.eval, ad_qkv.a, lg_qkv.da, 1e-3, 1e-2);
    try fdCheck(EvalCtx, ectx, EvalCtx.eval, ad_qkv.b, lg_qkv.db, 1e-3, 1e-2);
    try fdCheck(EvalCtx, ectx, EvalCtx.eval, ad_w2.a, lg_w2.da, 1e-3, 1e-2);
    try fdCheck(EvalCtx, ectx, EvalCtx.eval, ad_w2.b, lg_w2.db, 1e-3, 1e-2);
    try fdCheck(EvalCtx, ectx, EvalCtx.eval, c, dc, 1e-3, 1e-2);
}
