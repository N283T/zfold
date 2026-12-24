//! Pure-Zig AdamW optimizer with decoupled weight decay, bias correction,
//! global L2 gradient clipping, and linear-warmup + cosine-decay LR schedule.
//!
//! Matches PyTorch `torch.optim.AdamW(foreach=False)` and
//! `torch.nn.utils.clip_grad_norm_` to FP32 machine precision.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const AdamWConfig = struct {
    lr: f32 = 1e-4,
    beta1: f32 = 0.9,
    beta2: f32 = 0.999,
    eps: f32 = 1e-8,
    weight_decay: f32 = 0.0,
    max_grad_norm: f32 = 1.0,
    warmup_steps: u64 = 0,
    total_steps: u64 = 100,
    min_lr_ratio: f32 = 0.1,
};

pub const ParamRef = struct {
    data: []f32,
    grad: []f32,
};

/// Compute learning rate at 0-based `step` using linear warmup followed by cosine decay.
pub fn lrAtStep(cfg: AdamWConfig, step: u64) f32 {
    if (cfg.warmup_steps > 0 and step < cfg.warmup_steps) {
        const frac = @as(f32, @floatFromInt(step + 1)) / @as(f32, @floatFromInt(cfg.warmup_steps));
        return cfg.lr * frac;
    }
    if (cfg.total_steps <= cfg.warmup_steps) return cfg.lr;
    const progress_u = @min(step - cfg.warmup_steps, cfg.total_steps - cfg.warmup_steps);
    const denom = @as(f64, @floatFromInt(cfg.total_steps - cfg.warmup_steps));
    const progress: f64 = @as(f64, @floatFromInt(progress_u)) / denom;
    const cosine: f64 = 0.5 * (1.0 + @cos(std.math.pi * progress));
    const min_lr = cfg.lr * cfg.min_lr_ratio;
    return min_lr + (cfg.lr - min_lr) * @as(f32, @floatCast(cosine));
}

/// Global L2 gradient norm clipping matching `torch.nn.utils.clip_grad_norm_`.
/// Returns the pre-clip global L2 norm.
pub fn clipGradNorm(params: []const ParamRef, max_norm: f32) f32 {
    var sum_sq: f64 = 0.0;
    for (params) |p| {
        for (p.grad) |g| {
            const gf: f64 = g;
            sum_sq += gf * gf;
        }
    }
    const total_norm: f32 = @floatCast(@sqrt(sum_sq));
    if (max_norm > 0.0 and total_norm > max_norm) {
        const clip_coef: f32 = max_norm / (total_norm + 1e-6);
        for (params) |p| {
            for (p.grad) |*g| g.* *= clip_coef;
        }
    }
    return total_norm;
}

pub const AdamW = struct {
    allocator: Allocator,
    cfg: AdamWConfig,
    step_count: u64 = 0,
    m_bufs: [][]f32,
    v_bufs: [][]f32,

    pub fn init(allocator: Allocator, cfg: AdamWConfig, params: []const ParamRef) !AdamW {
        const m_bufs = try allocator.alloc([]f32, params.len);
        errdefer allocator.free(m_bufs);
        const v_bufs = try allocator.alloc([]f32, params.len);
        errdefer allocator.free(v_bufs);

        var done: usize = 0;
        errdefer {
            for (0..done) |i| {
                allocator.free(m_bufs[i]);
                allocator.free(v_bufs[i]);
            }
        }
        for (params, 0..) |p, i| {
            std.debug.assert(p.data.len == p.grad.len);
            m_bufs[i] = try allocator.alloc(f32, p.data.len);
            errdefer allocator.free(m_bufs[i]);
            v_bufs[i] = try allocator.alloc(f32, p.data.len);
            @memset(m_bufs[i], 0.0);
            @memset(v_bufs[i], 0.0);
            done += 1;
        }

        return .{
            .allocator = allocator,
            .cfg = cfg,
            .step_count = 0,
            .m_bufs = m_bufs,
            .v_bufs = v_bufs,
        };
    }

    pub fn deinit(self: *AdamW) void {
        for (self.m_bufs) |m| self.allocator.free(m);
        for (self.v_bufs) |v| self.allocator.free(v);
        self.allocator.free(self.m_bufs);
        self.allocator.free(self.v_bufs);
        self.* = undefined;
    }

    /// Perform one decoupled AdamW step with optional gradient clipping.
    /// Returns `{ .grad_norm, .lr }`.
    pub fn step(self: *AdamW, params: []const ParamRef, lr_override: ?f32) struct { grad_norm: f32, lr: f32 } {
        std.debug.assert(params.len == self.m_bufs.len);
        const grad_norm = clipGradNorm(params, self.cfg.max_grad_norm);
        const lr = lr_override orelse lrAtStep(self.cfg, self.step_count);

        self.step_count += 1;
        const t_f: f64 = @floatFromInt(self.step_count);
        const b1 = self.cfg.beta1;
        const b2 = self.cfg.beta2;
        const one_minus_b1 = 1.0 - b1;
        const one_minus_b2 = 1.0 - b2;
        const eps = self.cfg.eps;
        const wd = self.cfg.weight_decay;

        const bc1: f32 = @floatCast(1.0 - std.math.pow(f64, b1, t_f));
        const bc2: f32 = @floatCast(1.0 - std.math.pow(f64, b2, t_f));
        const sqrt_bc2: f32 = @sqrt(bc2);
        const step_size: f32 = lr / bc1;
        const wd_factor: f32 = 1.0 - lr * wd;

        for (params, self.m_bufs, self.v_bufs) |p, m_arr, v_arr| {
            for (p.data, p.grad, m_arr, v_arr) |*param, g, *m, *v| {
                // Decoupled weight decay (matches torch.optim.AdamW)
                if (wd != 0.0) param.* *= wd_factor;
                const mi = b1 * m.* + one_minus_b1 * g;
                const vi = b2 * v.* + one_minus_b2 * (g * g);
                m.* = mi;
                v.* = vi;
                const denom = @sqrt(vi) / sqrt_bc2 + eps;
                param.* -= step_size * (mi / denom);
            }
        }
        return .{ .grad_norm = grad_norm, .lr = lr };
    }

    pub fn zeroGrad(params: []const ParamRef) void {
        for (params) |p| @memset(p.grad, 0.0);
    }
};

// ============================================================================
// Unit tests
// ============================================================================

test "AdamW warmup+cosine schedule and grad clipping" {
    const cfg = AdamWConfig{
        .lr = 1e-3,
        .warmup_steps = 4,
        .total_steps = 20,
        .min_lr_ratio = 0.1,
    };
    try std.testing.expectApproxEqAbs(@as(f32, 2.5e-4), lrAtStep(cfg, 0), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-3), lrAtStep(cfg, 3), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-3), lrAtStep(cfg, 4), 1e-7);
    try std.testing.expectApproxEqAbs(@as(f32, 5.5e-4), lrAtStep(cfg, 12), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 1e-4), lrAtStep(cfg, 20), 1e-7);

    var p_data = [_]f32{ 1.0, 2.0 };
    var p_grad = [_]f32{ 3.0, 4.0 };
    const refs = [_]ParamRef{.{ .data = &p_data, .grad = &p_grad }};
    const norm = clipGradNorm(&refs, 2.5);
    try std.testing.expectApproxEqAbs(@as(f32, 5.0), norm, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.5), p_grad[0], 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 2.0), p_grad[1], 1e-5);
}

test "AdamW decoupled weight decay reduces quadratic loss monotonically" {
    const allocator = std.testing.allocator;
    var w = [_]f32{ 3.0, -2.0, 1.5 };
    var g = [_]f32{ 0.0, 0.0, 0.0 };
    const refs = [_]ParamRef{.{ .data = &w, .grad = &g }};
    var opt = try AdamW.init(allocator, .{
        .lr = 0.2,
        .weight_decay = 0.01,
        .max_grad_norm = 0.0,
        .warmup_steps = 0,
        .total_steps = 20,
    }, &refs);
    defer opt.deinit();

    var prev_loss: f32 = std.math.inf(f32);
    for (0..10) |_| {
        var loss: f32 = 0.0;
        for (w, &g) |wi, *gi| {
            loss += wi * wi;
            gi.* = 2.0 * wi;
        }
        try std.testing.expect(loss < prev_loss);
        prev_loss = loss;
        _ = opt.step(&refs, 0.2);
    }
}
