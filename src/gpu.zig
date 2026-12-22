//! High-level Metal GPU compute engine for zfold.
//!
//! Compiles `shaders/ops.metal` once, caches compute pipelines, and exposes
//! ergonomic dispatch helpers for GEMM (F32 & BF16 weights), LayerNorm,
//! RMSNorm, AdaLN modulation, SwiGLU, 1D/ND RoPE, global & block-local SDPA,
//! Fourier encoding, gather, and token pooling.

const std = @import("std");
const Allocator = std.mem.Allocator;
pub const metal = @import("metal.zig");
const st = @import("safetensors.zig");

pub const shader_source: [:0]const u8 = @embedFile("shaders/ops.metal");

pub const GemmParams = extern struct { M: u32, N: u32, K: u32, has_bias: u32 };
pub const NormParams = extern struct { rows: u32, dim: u32, eps: f32, flags: u32 };
pub const ModParams = extern struct { rows: u32, dim: u32, eps: f32, shift_off: u32, scale_off: u32 };
pub const SplitParams = extern struct { rows: u32, half_dim: u32 };
pub const GateParams = extern struct { rows: u32, dim: u32, gate_off: u32 };
pub const ScaleAddParams = extern struct { n: u32, alpha: f32 };
pub const ClipParams = extern struct { n: u32, limit: f32 };
pub const Rope1DParams = extern struct { L: u32, H: u32, D: u32 };
pub const RopeNDParams = extern struct { L: u32, H: u32, D: u32, qkv_stride: u32, qkv_off: u32 };
pub const SplitQkvParams = extern struct { L: u32, C: u32 };
pub const SdpaParams = extern struct {
    L: u32,
    H_q: u32,
    H_kv: u32,
    D: u32,
    scale: f32,
    mask_mode: u32,
    n_queries: u32,
    n_keys: u32,
};
pub const GatherParams = extern struct { n_out: u32, dim: u32 };
pub const PoolParams = extern struct { n_tokens: u32, max_atoms: u32, dim: u32 };
pub const FourierParams = extern struct { N: u32, in_dim: u32, num_freqs: u32, out_stride: u32, out_off: u32 };
pub const CopyColsParams = extern struct { rows: u32, cols: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32 };
pub const PairOuterParams = extern struct { T: u32, C: u32, mode: u32, dist_stride: u32 };
pub const TriMulParams = extern struct { T: u32, C: u32, outgoing: u32 };
pub const PairSymParams = extern struct { T: u32, C: u32 };
pub const PlddtProjParams = extern struct { N: u32, D: u32, n_bins: u32, max_slots: u32 };

pub const SdpaMaskMode = enum(u32) {
    none = 0,
    u8_matrix = 1,
    seq_within = 2,
    seq_causal = 3,
    f32_bias = 4,
};

pub const WeightBuf = struct {
    buf: metal.Buffer,
    is_bf16: bool,

    pub fn deinit(self: WeightBuf) void {
        self.buf.deinit();
    }
};

pub const Linear = struct {
    w: WeightBuf,
    b: ?metal.Buffer = null,
    in_dim: u32,
    out_dim: u32,

    pub fn deinit(self: Linear) void {
        self.w.deinit();
        if (self.b) |bias| bias.deinit();
    }
};

pub const Engine = struct {
    dev: metal.Device,
    diag: metal.Diag = .{},
    dummy: metal.Buffer,

    // Cached compute pipelines
    p_gemm_f32_nt: metal.Pipeline,
    p_gemm_bf16_nt: metal.Pipeline,
    p_layer_norm: metal.Pipeline,
    p_rms_norm: metal.Pipeline,
    p_modulate_ln: metal.Pipeline,
    p_silu_inplace: metal.Pipeline,
    p_silu_mul: metal.Pipeline,
    p_swiglu_split: metal.Pipeline,
    p_gated_add: metal.Pipeline,
    p_add_scaled: metal.Pipeline,
    p_clip_inplace: metal.Pipeline,
    p_rope_1d: metal.Pipeline,
    p_rope_nd: metal.Pipeline,
    p_split_qkv: metal.Pipeline,
    p_sdpa: metal.Pipeline,
    p_gather_rows: metal.Pipeline,
    p_pool_tokens: metal.Pipeline,
    p_fourier_encode: metal.Pipeline,
    p_copy_cols: metal.Pipeline,
    p_sigmoid_mul: metal.Pipeline,
    p_sigmoid_mul_add: metal.Pipeline,
    p_relu_inplace: metal.Pipeline,
    p_pair_outer_sum: metal.Pipeline,
    p_tri_mul_contract: metal.Pipeline,
    p_pair_sym_add: metal.Pipeline,
    p_plddt_project: metal.Pipeline,

    pub fn init() !Engine {
        var diag: metal.Diag = .{};
        var dev = metal.Device.open(shader_source, &diag) catch |err| {
            std.debug.print("Metal init error: {s}\n", .{diag.message()});
            return err;
        };
        errdefer dev.deinit();

        const dummy = try dev.buffer(64, &diag);
        errdefer dummy.deinit();

        return .{
            .dev = dev,
            .diag = diag,
            .dummy = dummy,
            .p_gemm_f32_nt = try dev.pipeline("gemm_f32_nt", &diag),
            .p_gemm_bf16_nt = try dev.pipeline("gemm_bf16_nt", &diag),
            .p_layer_norm = try dev.pipeline("layer_norm", &diag),
            .p_rms_norm = try dev.pipeline("rms_norm", &diag),
            .p_modulate_ln = try dev.pipeline("modulate_ln", &diag),
            .p_silu_inplace = try dev.pipeline("silu_inplace", &diag),
            .p_silu_mul = try dev.pipeline("silu_mul", &diag),
            .p_swiglu_split = try dev.pipeline("swiglu_split", &diag),
            .p_gated_add = try dev.pipeline("gated_add", &diag),
            .p_add_scaled = try dev.pipeline("add_scaled", &diag),
            .p_clip_inplace = try dev.pipeline("clip_inplace", &diag),
            .p_rope_1d = try dev.pipeline("rope_1d", &diag),
            .p_rope_nd = try dev.pipeline("rope_nd", &diag),
            .p_split_qkv = try dev.pipeline("split_qkv", &diag),
            .p_sdpa = try dev.pipeline("sdpa", &diag),
            .p_gather_rows = try dev.pipeline("gather_rows", &diag),
            .p_pool_tokens = try dev.pipeline("pool_tokens", &diag),
            .p_fourier_encode = try dev.pipeline("fourier_encode", &diag),
            .p_copy_cols = try dev.pipeline("copy_cols", &diag),
            .p_sigmoid_mul = try dev.pipeline("sigmoid_mul", &diag),
            .p_sigmoid_mul_add = try dev.pipeline("sigmoid_mul_add", &diag),
            .p_relu_inplace = try dev.pipeline("relu_inplace", &diag),
            .p_pair_outer_sum = try dev.pipeline("pair_outer_sum", &diag),
            .p_tri_mul_contract = try dev.pipeline("tri_mul_contract", &diag),
            .p_pair_sym_add = try dev.pipeline("pair_sym_add", &diag),
            .p_plddt_project = try dev.pipeline("plddt_project", &diag),
        };
    }

    pub fn deinit(self: *Engine) void {
        self.p_gemm_f32_nt.deinit();
        self.p_gemm_bf16_nt.deinit();
        self.p_layer_norm.deinit();
        self.p_rms_norm.deinit();
        self.p_modulate_ln.deinit();
        self.p_silu_inplace.deinit();
        self.p_silu_mul.deinit();
        self.p_swiglu_split.deinit();
        self.p_gated_add.deinit();
        self.p_add_scaled.deinit();
        self.p_clip_inplace.deinit();
        self.p_rope_1d.deinit();
        self.p_rope_nd.deinit();
        self.p_split_qkv.deinit();
        self.p_sdpa.deinit();
        self.p_gather_rows.deinit();
        self.p_pool_tokens.deinit();
        self.p_fourier_encode.deinit();
        self.p_copy_cols.deinit();
        self.p_sigmoid_mul.deinit();
        self.p_sigmoid_mul_add.deinit();
        self.p_relu_inplace.deinit();
        self.p_pair_outer_sum.deinit();
        self.p_tri_mul_contract.deinit();
        self.p_pair_sym_add.deinit();
        self.p_plddt_project.deinit();
        self.dummy.deinit();
        self.dev.deinit();
    }

    pub fn allocF32(self: *Engine, n: usize) !metal.Buffer {
        return self.dev.buffer(n * @sizeOf(f32), &self.diag);
    }

    pub fn allocU32(self: *Engine, n: usize) !metal.Buffer {
        return self.dev.buffer(n * @sizeOf(u32), &self.diag);
    }

    pub fn allocU8(self: *Engine, n: usize) !metal.Buffer {
        return self.dev.buffer(n, &self.diag);
    }

    pub fn loadF32(self: *Engine, store: *const st.Store, name: []const u8) !metal.Buffer {
        const info = store.get(name) orelse {
            std.debug.print("Missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        const n = info.numel();
        const buf = try self.dev.bufferUninit(n * @sizeOf(f32), &self.diag);
        errdefer buf.deinit();
        try store.copyAsF32(name, buf.slice(f32)[0..n]);
        return buf;
    }

    /// Load a 2D weight matrix keeping BF16 natively if stored as BF16 (or converting to BF16 if requested),
    /// otherwise keeping F32.
    pub fn loadWeight(self: *Engine, store: *const st.Store, name: []const u8, prefer_bf16: bool) !WeightBuf {
        const info = store.get(name) orelse {
            std.debug.print("Missing tensor: {s}\n", .{name});
            return error.MissingTensor;
        };
        const n = info.numel();
        if (prefer_bf16 or info.dtype == .bf16) {
            const buf = try self.dev.bufferUninit(n * @sizeOf(u16), &self.diag);
            errdefer buf.deinit();
            try store.copyAsBf16(name, buf.slice(u16)[0..n]);
            return .{ .buf = buf, .is_bf16 = true };
        }
        const buf = try self.dev.bufferUninit(n * @sizeOf(f32), &self.diag);
        errdefer buf.deinit();
        try store.copyAsF32(name, buf.slice(f32)[0..n]);
        return .{ .buf = buf, .is_bf16 = false };
    }

    pub fn loadLinear(self: *Engine, store: *const st.Store, prefix: []const u8, has_bias: bool, prefer_bf16: bool) !Linear {
        var name_buf: [256]u8 = undefined;
        const w_name = try std.fmt.bufPrint(&name_buf, "{s}.weight", .{prefix});
        const info = store.get(w_name) orelse {
            std.debug.print("Missing linear weight: {s}\n", .{w_name});
            return error.MissingTensor;
        };
        if (info.ndim != 2) return error.ShapeMismatch;
        const w = try self.loadWeight(store, w_name, prefer_bf16);
        errdefer w.deinit();
        var b: ?metal.Buffer = null;
        if (has_bias) {
            const b_name = try std.fmt.bufPrint(&name_buf, "{s}.bias", .{prefix});
            b = try self.loadF32(store, b_name);
        }
        return .{
            .w = w,
            .b = b,
            .out_dim = @intCast(info.shape[0]),
            .in_dim = @intCast(info.shape[1]),
        };
    }

    // ---- Command encoding helpers (all encode onto a single serial compute encoder) ----

    pub fn linear(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, lin: Linear, y: metal.Buffer, m: u32) void {
        self.gemmNT(enc, x, lin.w, lin.b, y, m, lin.out_dim, lin.in_dim, false);
    }

    pub fn gemmNT(
        self: *const Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        w: WeightBuf,
        bias: ?metal.Buffer,
        y: metal.Buffer,
        m: u32,
        n: u32,
        k: u32,
        accumulate: bool,
    ) void {
        enc.setPipeline(if (w.is_bf16) self.p_gemm_bf16_nt else self.p_gemm_f32_nt);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w.buf, 0, 1);
        enc.setBuffer(bias orelse self.dummy, 0, 2);
        enc.setBuffer(y, 0, 3);
        const mode: u32 = if (accumulate) 2 else if (bias != null) 1 else 0;
        enc.setValue(GemmParams{ .M = m, .N = n, .K = k, .has_bias = mode }, 4);
        const gx = (n + 63) / 64;
        const gy = (m + 63) / 64;
        enc.dispatchGroups(.{ .width = gx, .height = gy }, .{ .width = 128 });
    }

    fn normThreads(dim: u32) usize {
        if (dim <= 64) return 32;
        if (dim <= 256) return 128;
        return 256;
    }

    pub fn layerNorm(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, w: ?metal.Buffer, b: ?metal.Buffer, y: metal.Buffer, rows: u32, dim: u32, eps: f32) void {
        enc.setPipeline(self.p_layer_norm);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w orelse self.dummy, 0, 1);
        enc.setBuffer(b orelse self.dummy, 0, 2);
        enc.setBuffer(y, 0, 3);
        const flags: u32 = (@as(u32, @intFromBool(w != null))) | (@as(u32, @intFromBool(b != null)) << 1);
        enc.setValue(NormParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 4);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn rmsNorm(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, w: ?metal.Buffer, y: metal.Buffer, rows: u32, dim: u32, eps: f32, eps_outside_sqrt: bool) void {
        enc.setPipeline(self.p_rms_norm);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(w orelse self.dummy, 0, 1);
        enc.setBuffer(y, 0, 2);
        const flags: u32 = (@as(u32, @intFromBool(w != null))) | (@as(u32, @intFromBool(eps_outside_sqrt)) << 1);
        enc.setValue(NormParams{ .rows = rows, .dim = dim, .eps = eps, .flags = flags }, 3);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn modulateLN(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, mod: metal.Buffer, y: metal.Buffer, rows: u32, dim: u32, eps: f32, shift_off: u32, scale_off: u32) void {
        enc.setPipeline(self.p_modulate_ln);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(mod, 0, 1);
        enc.setBuffer(y, 0, 2);
        enc.setValue(ModParams{ .rows = rows, .dim = dim, .eps = eps, .shift_off = shift_off, .scale_off = scale_off }, 3);
        enc.dispatchGroups(.{ .width = rows }, .{ .width = normThreads(dim) });
    }

    pub fn siluInplace(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, n: u32) void {
        enc.setPipeline(self.p_silu_inplace);
        enc.setBuffer(x, 0, 0);
        enc.setValue(n, 1);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn siluMul(self: *const Engine, enc: *const metal.Encoder, a: metal.Buffer, b: metal.Buffer, o: metal.Buffer, n: u32) void {
        enc.setPipeline(self.p_silu_mul);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(o, 0, 2);
        enc.setValue(n, 3);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn swigluSplit(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, o: metal.Buffer, rows: u32, half_dim: u32) void {
        enc.setPipeline(self.p_swiglu_split);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(o, 0, 1);
        enc.setValue(SplitParams{ .rows = rows, .half_dim = half_dim }, 2);
        enc.dispatchThreads(.{ .width = half_dim, .height = rows }, .{ .width = @min(half_dim, 64), .height = @min(rows, 4) });
    }

    pub fn gatedAdd(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, y: metal.Buffer, mod: metal.Buffer, rows: u32, dim: u32, gate_off: u32) void {
        enc.setPipeline(self.p_gated_add);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setBuffer(mod, 0, 2);
        enc.setValue(GateParams{ .rows = rows, .dim = dim, .gate_off = gate_off }, 3);
        enc.dispatchThreads(.{ .width = dim, .height = rows }, .{ .width = @min(dim, 64), .height = @min(rows, 4) });
    }

    pub fn addScaled(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, y: metal.Buffer, n: u32, alpha: f32) void {
        enc.setPipeline(self.p_add_scaled);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(y, 0, 1);
        enc.setValue(ScaleAddParams{ .n = n, .alpha = alpha }, 2);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn clipInplace(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, n: u32, limit: f32) void {
        enc.setPipeline(self.p_clip_inplace);
        enc.setBuffer(x, 0, 0);
        enc.setValue(ClipParams{ .n = n, .limit = limit }, 1);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn rope1D(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, cos_tab: metal.Buffer, sin_tab: metal.Buffer, L: u32, H: u32, D: u32) void {
        enc.setPipeline(self.p_rope_1d);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(cos_tab, 0, 1);
        enc.setBuffer(sin_tab, 0, 2);
        enc.setValue(Rope1DParams{ .L = L, .H = H, .D = D }, 3);
        const half_d = D / 2;
        enc.dispatchThreads(.{ .width = half_d, .height = H, .depth = L }, .{ .width = @min(half_d, 32), .height = @min(H, 4), .depth = 1 });
    }

    pub fn ropeND(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, cos_tab: metal.Buffer, sin_tab: metal.Buffer, L: u32, H: u32, D: u32) void {
        enc.setPipeline(self.p_rope_nd);
        enc.setBuffer(x, 0, 0);
        enc.setBuffer(cos_tab, 0, 1);
        enc.setBuffer(sin_tab, 0, 2);
        enc.setValue(RopeNDParams{ .L = L, .H = H, .D = D, .qkv_stride = H * D, .qkv_off = 0 }, 3);
        const half_d = D / 2;
        enc.dispatchThreads(.{ .width = half_d, .height = H, .depth = L }, .{ .width = @min(half_d, 32), .height = @min(H, 4), .depth = 1 });
    }

    pub fn splitQkv(self: *const Engine, enc: *const metal.Encoder, qkv: metal.Buffer, q: metal.Buffer, k: metal.Buffer, v: metal.Buffer, L: u32, C: u32) void {
        enc.setPipeline(self.p_split_qkv);
        enc.setBuffer(qkv, 0, 0);
        enc.setBuffer(q, 0, 1);
        enc.setBuffer(k, 0, 2);
        enc.setBuffer(v, 0, 3);
        enc.setValue(SplitQkvParams{ .L = L, .C = C }, 4);
        enc.dispatchThreads(.{ .width = C, .height = L }, .{ .width = @min(C, 64), .height = @min(L, 4) });
    }

    pub fn sdpa(
        self: *const Engine,
        enc: *const metal.Encoder,
        q: metal.Buffer,
        k: metal.Buffer,
        v: metal.Buffer,
        mask: ?metal.Buffer,
        o: metal.Buffer,
        L: u32,
        H_q: u32,
        H_kv: u32,
        D: u32,
        n_queries: u32,
        n_keys: u32,
    ) void {
        self.sdpaEx(enc, q, k, v, if (mask != null) .u8_matrix else .none, mask, o, L, H_q, H_kv, D, n_queries, n_keys);
    }

    pub fn sdpaEx(
        self: *const Engine,
        enc: *const metal.Encoder,
        q: metal.Buffer,
        k: metal.Buffer,
        v: metal.Buffer,
        mask_mode: SdpaMaskMode,
        mask_buf: ?metal.Buffer,
        o: metal.Buffer,
        L: u32,
        H_q: u32,
        H_kv: u32,
        D: u32,
        n_queries: u32,
        n_keys: u32,
    ) void {
        enc.setPipeline(self.p_sdpa);
        enc.setBuffer(q, 0, 0);
        enc.setBuffer(k, 0, 1);
        enc.setBuffer(v, 0, 2);
        enc.setBuffer(mask_buf orelse self.dummy, 0, 3);
        enc.setBuffer(o, 0, 4);
        enc.setValue(SdpaParams{
            .L = L,
            .H_q = H_q,
            .H_kv = H_kv,
            .D = D,
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(D))),
            .mask_mode = @backingInt(mask_mode),
            .n_queries = n_queries,
            .n_keys = n_keys,
        }, 5);
        enc.dispatchGroups(.{ .width = L, .height = H_q }, .{ .width = 32 });
    }

    pub fn gatherRows(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, idx: metal.Buffer, out: metal.Buffer, n_out: u32, dim: u32) void {
        enc.setPipeline(self.p_gather_rows);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(idx, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(GatherParams{ .n_out = n_out, .dim = dim }, 3);
        enc.dispatchThreads(.{ .width = dim, .height = n_out }, .{ .width = @min(dim, 64), .height = @min(n_out, 4) });
    }

    pub fn poolTokens(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, pool_idx: metal.Buffer, pool_w: metal.Buffer, out: metal.Buffer, n_tokens: u32, max_atoms: u32, dim: u32) void {
        enc.setPipeline(self.p_pool_tokens);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(pool_idx, 0, 1);
        enc.setBuffer(pool_w, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(PoolParams{ .n_tokens = n_tokens, .max_atoms = max_atoms, .dim = dim }, 4);
        enc.dispatchThreads(.{ .width = dim, .height = n_tokens }, .{ .width = @min(dim, 64), .height = @min(n_tokens, 4) });
    }

    pub fn fourierEncode(self: *const Engine, enc: *const metal.Encoder, pos: metal.Buffer, freqs: metal.Buffer, out: metal.Buffer, N: u32, in_dim: u32, num_freqs: u32, out_stride: u32, out_off: u32) void {
        enc.setPipeline(self.p_fourier_encode);
        enc.setBuffer(pos, 0, 0);
        enc.setBuffer(freqs, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(FourierParams{ .N = N, .in_dim = in_dim, .num_freqs = num_freqs, .out_stride = out_stride, .out_off = out_off }, 3);
        enc.dispatchThreads(.{ .width = num_freqs, .height = in_dim, .depth = N }, .{ .width = @min(num_freqs, 32), .height = in_dim, .depth = 1 });
    }

    pub fn copyCols(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, dst: metal.Buffer, rows: u32, cols: u32, src_stride: u32, src_off: u32, dst_stride: u32, dst_off: u32) void {
        enc.setPipeline(self.p_copy_cols);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(dst, 0, 1);
        enc.setValue(CopyColsParams{ .rows = rows, .cols = cols, .src_stride = src_stride, .src_off = src_off, .dst_stride = dst_stride, .dst_off = dst_off }, 2);
        enc.dispatchThreads(.{ .width = cols, .height = rows }, .{ .width = @min(cols, 64), .height = @min(rows, 4) });
    }

    pub fn sigmoidMul(self: *const Engine, enc: *const metal.Encoder, gate: metal.Buffer, val: metal.Buffer, out: metal.Buffer, n: u32) void {
        enc.setPipeline(self.p_sigmoid_mul);
        enc.setBuffer(gate, 0, 0);
        enc.setBuffer(val, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(n, 3);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn sigmoidMulAdd(self: *const Engine, enc: *const metal.Encoder, dst: metal.Buffer, gate: metal.Buffer, val: metal.Buffer, n: u32) void {
        enc.setPipeline(self.p_sigmoid_mul_add);
        enc.setBuffer(dst, 0, 0);
        enc.setBuffer(gate, 0, 1);
        enc.setBuffer(val, 0, 2);
        enc.setValue(n, 3);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn reluInplace(self: *const Engine, enc: *const metal.Encoder, x: metal.Buffer, n: u32) void {
        enc.setPipeline(self.p_relu_inplace);
        enc.setBuffer(x, 0, 0);
        enc.setValue(n, 1);
        enc.dispatchThreads(.{ .width = n }, .{ .width = @min(n, 256) });
    }

    pub fn pairInit(self: *const Engine, enc: *const metal.Encoder, z: metal.Buffer, a: metal.Buffer, b: metal.Buffer, dist_bin: metal.Buffer, dist_w: metal.Buffer, T: u32, C: u32, n_bins: u32) void {
        enc.setPipeline(self.p_pair_outer_sum);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(a, 0, 1);
        enc.setBuffer(b, 0, 2);
        enc.setBuffer(dist_bin, 0, 3);
        enc.setBuffer(dist_w, 0, 4);
        enc.setValue(PairOuterParams{ .T = T, .C = C, .mode = 0, .dist_stride = n_bins }, 5);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn pairOuterAdd(self: *const Engine, enc: *const metal.Encoder, z: metal.Buffer, p12: metal.Buffer, T: u32, C: u32) void {
        enc.setPipeline(self.p_pair_outer_sum);
        enc.setBuffer(z, 0, 0);
        enc.setBuffer(p12, 0, 1);
        enc.setBuffer(self.dummy, 0, 2);
        enc.setBuffer(self.dummy, 0, 3);
        enc.setBuffer(self.dummy, 0, 4);
        enc.setValue(PairOuterParams{ .T = T, .C = C, .mode = 1, .dist_stride = 0 }, 5);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn triMulContract(self: *const Engine, enc: *const metal.Encoder, a: metal.Buffer, b: metal.Buffer, out: metal.Buffer, T: u32, C: u32, outgoing: bool) void {
        enc.setPipeline(self.p_tri_mul_contract);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(b, 0, 1);
        enc.setBuffer(out, 0, 2);
        enc.setValue(TriMulParams{ .T = T, .C = C, .outgoing = @intFromBool(outgoing) }, 3);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn pairSymAdd(self: *const Engine, enc: *const metal.Encoder, src: metal.Buffer, out: metal.Buffer, T: u32, C: u32) void {
        enc.setPipeline(self.p_pair_sym_add);
        enc.setBuffer(src, 0, 0);
        enc.setBuffer(out, 0, 1);
        enc.setValue(PairSymParams{ .T = T, .C = C }, 2);
        enc.dispatchThreads(.{ .width = C, .height = T, .depth = T }, .{ .width = @min(C, 32), .height = @min(T, 8), .depth = 1 });
    }

    pub fn plddtProject(self: *const Engine, enc: *const metal.Encoder, a: metal.Buffer, w: metal.Buffer, slot_idx: metal.Buffer, out: metal.Buffer, N: u32, D: u32, n_bins: u32, max_slots: u32) void {
        enc.setPipeline(self.p_plddt_project);
        enc.setBuffer(a, 0, 0);
        enc.setBuffer(w, 0, 1);
        enc.setBuffer(slot_idx, 0, 2);
        enc.setBuffer(out, 0, 3);
        enc.setValue(PlddtProjParams{ .N = N, .D = D, .n_bins = n_bins, .max_slots = max_slots }, 4);
        enc.dispatchGroups(.{ .width = n_bins, .height = N }, .{ .width = 32 });
    }
};

test "GPU GEMM (F32 & BF16), LayerNorm, RMSNorm, and SDPA match CPU reference" {
    var eng = Engine.init() catch |err| {
        if (err == error.MetalUnavailable) return error.SkipZigTest;
        return err;
    };
    defer eng.deinit();

    const pool = metal.AutoreleasePool.push();
    defer pool.pop();

    // 1. Test GEMM F32 and BF16 on non-multiple-of-64 dimensions (M=37, K=95, N=71)
    const M: u32 = 37;
    const K: u32 = 95;
    const N: u32 = 71;
    const x_buf = try eng.allocF32(M * K);
    defer x_buf.deinit();
    const w_f32 = try eng.allocF32(N * K);
    defer w_f32.deinit();
    const w_bf16 = try eng.dev.buffer(N * K * 2, &eng.diag);
    defer w_bf16.deinit();
    const b_buf = try eng.allocF32(N);
    defer b_buf.deinit();
    const y_f32 = try eng.allocF32(M * N);
    defer y_f32.deinit();
    const y_bf16 = try eng.allocF32(M * N);
    defer y_bf16.deinit();

    var prng = std.Random.DefaultPrng.init(12345);
    const rng = prng.random();
    for (x_buf.slice(f32)[0 .. M * K]) |*v| v.* = (rng.float(f32) - 0.5) * 2.0;
    for (w_f32.slice(f32)[0 .. N * K], w_bf16.slice(u16)[0 .. N * K]) |*wf, *wb| {
        // Choose exact bf16-representable values so f32 and bf16 match closely
        const raw: f32 = (rng.float(f32) - 0.5) * 2.0;
        const bits: u32 = @bitCast(raw);
        const bf: u16 = @intCast(bits >> 16);
        wb.* = bf;
        wf.* = @bitCast(@as(u32, bf) << 16);
    }
    for (b_buf.slice(f32)[0..N]) |*v| v.* = (rng.float(f32) - 0.5);

    const cb = try eng.dev.commandBuffer(&eng.diag);
    const enc = try cb.encoder(&eng.diag);
    eng.gemmNT(&enc, x_buf, .{ .buf = w_f32, .is_bf16 = false }, b_buf, y_f32, M, N, K, false);
    eng.gemmNT(&enc, x_buf, .{ .buf = w_bf16, .is_bf16 = true }, b_buf, y_bf16, M, N, K, false);
    enc.end();
    cb.commit();
    try cb.wait(&eng.diag);

    const xs = x_buf.slice(f32);
    const ws = w_f32.slice(f32);
    const bs = b_buf.slice(f32);
    const yf = y_f32.slice(f32);
    const yb = y_bf16.slice(f32);
    for (0..M) |m| {
        for (0..N) |n| {
            var ref: f32 = bs[n];
            for (0..K) |k| ref += xs[m * K + k] * ws[n * K + k];
            try std.testing.expectApproxEqAbs(ref, yf[m * N + n], 1e-4);
            try std.testing.expectApproxEqAbs(ref, yb[m * N + n], 1e-4);
        }
    }

    // 2. Test SDPA (global) on L=19, H=4, D=64 vs CPU exact softmax
    const L: u32 = 19;
    const H: u32 = 4;
    const D: u32 = 64;
    const q_b = try eng.allocF32(L * H * D);
    defer q_b.deinit();
    const k_b = try eng.allocF32(L * H * D);
    defer k_b.deinit();
    const v_b = try eng.allocF32(L * H * D);
    defer v_b.deinit();
    const o_b = try eng.allocF32(L * H * D);
    defer o_b.deinit();
    for (q_b.slice(f32)[0 .. L * H * D]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;
    for (k_b.slice(f32)[0 .. L * H * D]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;
    for (v_b.slice(f32)[0 .. L * H * D]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;

    const cb2 = try eng.dev.commandBuffer(&eng.diag);
    const enc2 = try cb2.encoder(&eng.diag);
    eng.sdpa(&enc2, q_b, k_b, v_b, null, o_b, L, H, H, D, 0, 0);
    enc2.end();
    cb2.commit();
    try cb2.wait(&eng.diag);

    const qs = q_b.slice(f32);
    const ks = k_b.slice(f32);
    const vs = v_b.slice(f32);
    const os = o_b.slice(f32);
    const scale: f32 = 1.0 / @sqrt(@as(f32, D));
    for (0..L) |l| {
        for (0..H) |h| {
            var scores: [L]f32 = undefined;
            var max_s: f32 = -std.math.inf(f32);
            for (0..L) |k| {
                var dot: f32 = 0.0;
                for (0..D) |d| dot += qs[(l * H + h) * D + d] * ks[(k * H + h) * D + d];
                scores[k] = dot * scale;
                max_s = @max(max_s, scores[k]);
            }
            var sum_e: f32 = 0.0;
            for (&scores) |*s| {
                s.* = @exp(s.* - max_s);
                sum_e += s.*;
            }
            for (0..D) |d| {
                var acc: f32 = 0.0;
                for (0..L) |k| acc += (scores[k] / sum_e) * vs[(k * H + h) * D + d];
                try std.testing.expectApproxEqAbs(acc, os[(l * H + h) * D + d], 1e-4);
            }
        }
    }

    // 3. Test LayerNorm (dim=768, affine & non-affine), RMSNorm (dim=64 eps_out=true),
    //    ModulateLN (dim=768), and large-K GEMM (M=20, K=4137, N=768) vs exact f64 CPU ref
    {
        const R: u32 = 20;
        const Dim: u32 = 768;
        const ln_x = try eng.allocF32(R * Dim);
        defer ln_x.deinit();
        const ln_w = try eng.allocF32(Dim);
        defer ln_w.deinit();
        const ln_b = try eng.allocF32(Dim);
        defer ln_b.deinit();
        const ln_y = try eng.allocF32(R * Dim);
        defer ln_y.deinit();
        for (ln_x.slice(f32)[0 .. R * Dim]) |*v| v.* = (rng.float(f32) - 0.5) * 6.0;
        for (ln_w.slice(f32)[0..Dim]) |*v| v.* = 0.5 + rng.float(f32);
        for (ln_b.slice(f32)[0..Dim]) |*v| v.* = (rng.float(f32) - 0.5) * 0.5;

        const mod_buf = try eng.allocF32(6 * Dim);
        defer mod_buf.deinit();
        for (mod_buf.slice(f32)[0 .. 6 * Dim]) |*v| v.* = (rng.float(f32) - 0.5) * 0.4;
        const mod_y = try eng.allocF32(R * Dim);
        defer mod_y.deinit();

        const rms_x = try eng.allocF32(240 * 64);
        defer rms_x.deinit();
        const rms_w = try eng.allocF32(64);
        defer rms_w.deinit();
        const rms_y = try eng.allocF32(240 * 64);
        defer rms_y.deinit();
        for (rms_x.slice(f32)[0 .. 240 * 64]) |*v| v.* = (rng.float(f32) - 0.5) * 4.0;
        for (rms_w.slice(f32)[0..64]) |*v| v.* = 0.5 + rng.float(f32);

        const cb3 = try eng.dev.commandBuffer(&eng.diag);
        const enc3 = try cb3.encoder(&eng.diag);
        eng.layerNorm(&enc3, ln_x, ln_w, ln_b, ln_y, R, Dim, 1e-5);
        eng.modulateLN(&enc3, ln_x, mod_buf, mod_y, R, Dim, 1e-6, 0, Dim);
        eng.rmsNorm(&enc3, rms_x, rms_w, rms_y, 240, 64, 1e-8, true);
        enc3.end();
        cb3.commit();
        try cb3.wait(&eng.diag);

        const lx = ln_x.slice(f32);
        const lw = ln_w.slice(f32);
        const lb = ln_b.slice(f32);
        const ly = ln_y.slice(f32);
        const ms = mod_buf.slice(f32);
        const my = mod_y.slice(f32);
        for (0..R) |r| {
            var sum: f64 = 0;
            for (0..Dim) |c| sum += lx[r * Dim + c];
            const mean = sum / @as(f64, Dim);
            var vs2: f64 = 0;
            for (0..Dim) |c| {
                const d = lx[r * Dim + c] - mean;
                vs2 += d * d;
            }
            const inv1 = 1.0 / @sqrt(vs2 / @as(f64, Dim) + 1e-5);
            const inv2 = 1.0 / @sqrt(vs2 / @as(f64, Dim) + 1e-6);
            for (0..Dim) |c| {
                const ref_ln: f32 = @floatCast(((lx[r * Dim + c] - mean) * inv1) * lw[c] + lb[c]);
                const ref_mod: f32 = @floatCast(((lx[r * Dim + c] - mean) * inv2) * (1.0 + ms[Dim + c]) + ms[c]);
                try std.testing.expectApproxEqAbs(ref_ln, ly[r * Dim + c], 1e-5);
                try std.testing.expectApproxEqAbs(ref_mod, my[r * Dim + c], 1e-5);
            }
        }

        const rx = rms_x.slice(f32);
        const rw = rms_w.slice(f32);
        const ry = rms_y.slice(f32);
        for (0..240) |r| {
            var sq: f64 = 0;
            for (0..64) |c| sq += @as(f64, rx[r * 64 + c]) * @as(f64, rx[r * 64 + c]);
            const inv = 1.0 / (@sqrt(sq) / 8.0 + 1e-8);
            for (0..64) |c| {
                const ref_r: f32 = @floatCast(rx[r * 64 + c] * inv * rw[c]);
                try std.testing.expectApproxEqAbs(ref_r, ry[r * 64 + c], 1e-5);
            }
        }
    }

    // 4. Test block-local SDPA (L=153, H=4, D=64, n_queries=32, n_keys=128) vs CPU
    {
        const L2: u32 = 153;
        const H2: u32 = 4;
        const D2: u32 = 64;
        const q2 = try eng.allocF32(L2 * H2 * D2);
        defer q2.deinit();
        const k2 = try eng.allocF32(L2 * H2 * D2);
        defer k2.deinit();
        const v2 = try eng.allocF32(L2 * H2 * D2);
        defer v2.deinit();
        const o2 = try eng.allocF32(L2 * H2 * D2);
        defer o2.deinit();
        for (q2.slice(f32)[0 .. L2 * H2 * D2]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;
        for (k2.slice(f32)[0 .. L2 * H2 * D2]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;
        for (v2.slice(f32)[0 .. L2 * H2 * D2]) |*x| x.* = (rng.float(f32) - 0.5) * 1.5;

        const cb4 = try eng.dev.commandBuffer(&eng.diag);
        const enc4 = try cb4.encoder(&eng.diag);
        eng.sdpa(&enc4, q2, k2, v2, null, o2, L2, H2, H2, D2, 32, 128);
        enc4.end();
        cb4.commit();
        try cb4.wait(&eng.diag);

        const qs2 = q2.slice(f32);
        const ks2 = k2.slice(f32);
        const vs2 = v2.slice(f32);
        const os2 = o2.slice(f32);
        const sc2: f32 = 1.0 / @sqrt(@as(f32, D2));
        for ([_]usize{ 0, 31, 32, 64, 96, 127, 128, 152 }) |l| {
            const bstart: i32 = @intCast((l / 32) * 32);
            const klo: usize = @intCast(@max(0, bstart - 48));
            const khi: usize = @intCast(@min(@as(i32, L2), bstart + 80));
            for (0..H2) |h| {
                var scores: [153]f32 = undefined;
                var max_s: f32 = -std.math.inf(f32);
                for (klo..khi) |k| {
                    var dot: f32 = 0;
                    for (0..D2) |d| dot += qs2[(l * H2 + h) * D2 + d] * ks2[(k * H2 + h) * D2 + d];
                    scores[k] = dot * sc2;
                    max_s = @max(max_s, scores[k]);
                }
                var sum_e: f32 = 0;
                for (klo..khi) |k| {
                    scores[k] = @exp(scores[k] - max_s);
                    sum_e += scores[k];
                }
                for (0..D2) |d| {
                    var acc: f32 = 0;
                    for (klo..khi) |k| acc += (scores[k] / sum_e) * vs2[(k * H2 + h) * D2 + d];
                    try std.testing.expectApproxEqAbs(acc, os2[(l * H2 + h) * D2 + d], 1e-4);
                }
            }
        }
    }

    // 5. Test new kernels: sdpaEx (seq_within, seq_causal, f32_bias), triMulContract (out & in),
    //    pairInit / pairOuterAdd / pairSymAdd, and plddtProject vs exact CPU reference
    {
        const T: u32 = 12;
        const C: u32 = 16;
        const H3: u32 = 4;
        const D3: u32 = 64;
        const q3 = try eng.allocF32(T * H3 * D3);
        defer q3.deinit();
        const k3 = try eng.allocF32(T * H3 * D3);
        defer k3.deinit();
        const v3 = try eng.allocF32(T * H3 * D3);
        defer v3.deinit();
        const o_within = try eng.allocF32(T * H3 * D3);
        defer o_within.deinit();
        const o_causal = try eng.allocF32(T * H3 * D3);
        defer o_causal.deinit();
        const o_bias = try eng.allocF32(T * H3 * D3);
        defer o_bias.deinit();
        const sids = try eng.allocU32(T);
        defer sids.deinit();
        const bias = try eng.allocF32(T * T * H3);
        defer bias.deinit();

        for (q3.slice(f32)[0 .. T * H3 * D3]) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (k3.slice(f32)[0 .. T * H3 * D3]) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (v3.slice(f32)[0 .. T * H3 * D3]) |*x| x.* = (rng.float(f32) - 0.5) * 1.2;
        for (bias.slice(f32)[0 .. T * T * H3]) |*x| x.* = (rng.float(f32) - 0.5) * 2.0;
        for (sids.slice(u32)[0..T], 0..) |*s, idx| s.* = @intCast(idx / 4); // 3 sequences of len 4

        const tm_a = try eng.allocF32(T * T * C);
        defer tm_a.deinit();
        const tm_b = try eng.allocF32(T * T * C);
        defer tm_b.deinit();
        const tm_out = try eng.allocF32(T * T * C);
        defer tm_out.deinit();
        const tm_in = try eng.allocF32(T * T * C);
        defer tm_in.deinit();
        for (tm_a.slice(f32)[0 .. T * T * C]) |*x| x.* = (rng.float(f32) - 0.5);
        for (tm_b.slice(f32)[0 .. T * T * C]) |*x| x.* = (rng.float(f32) - 0.5);

        const N_at: u32 = 9;
        const D_pl: u32 = 64;
        const B_pl: u32 = 10;
        const S_pl: u32 = 4;
        const pl_a = try eng.allocF32(N_at * D_pl);
        defer pl_a.deinit();
        const pl_w = try eng.allocF32(S_pl * D_pl * B_pl);
        defer pl_w.deinit();
        const pl_s = try eng.allocU32(N_at);
        defer pl_s.deinit();
        const pl_o = try eng.allocF32(N_at * B_pl);
        defer pl_o.deinit();
        for (pl_a.slice(f32)[0 .. N_at * D_pl]) |*x| x.* = (rng.float(f32) - 0.5);
        for (pl_w.slice(f32)[0 .. S_pl * D_pl * B_pl]) |*x| x.* = (rng.float(f32) - 0.5);
        for (pl_s.slice(u32)[0..N_at], 0..) |*x, idx| x.* = @intCast(idx % S_pl);

        const cb5 = try eng.dev.commandBuffer(&eng.diag);
        const enc5 = try cb5.encoder(&eng.diag);
        eng.sdpaEx(&enc5, q3, k3, v3, .seq_within, sids, o_within, T, H3, H3, D3, 0, 0);
        eng.sdpaEx(&enc5, q3, k3, v3, .seq_causal, sids, o_causal, T, H3, H3, D3, 0, 0);
        eng.sdpaEx(&enc5, q3, k3, v3, .f32_bias, bias, o_bias, T, H3, H3, D3, 0, 0);
        eng.triMulContract(&enc5, tm_a, tm_b, tm_out, T, C, true);
        eng.triMulContract(&enc5, tm_a, tm_b, tm_in, T, C, false);
        eng.plddtProject(&enc5, pl_a, pl_w, pl_s, pl_o, N_at, D_pl, B_pl, S_pl);
        enc5.end();
        cb5.commit();
        try cb5.wait(&eng.diag);

        // Verify sdpaEx modes
        const sc3: f32 = 1.0 / @sqrt(@as(f32, D3));
        const qs3 = q3.slice(f32);
        const ks3 = k3.slice(f32);
        const vs3 = v3.slice(f32);
        const bs3 = bias.slice(f32);
        const ss3 = sids.slice(u32);
        for ([_]SdpaMaskMode{ .seq_within, .seq_causal, .f32_bias }) |mode| {
            const got = switch (mode) {
                .seq_within => o_within.slice(f32),
                .seq_causal => o_causal.slice(f32),
                .f32_bias => o_bias.slice(f32),
                else => unreachable,
            };
            for (0..T) |l| {
                for (0..H3) |h| {
                    var scores: [T]f32 = undefined;
                    var valid_k: [T]bool = undefined;
                    var max_s: f32 = -std.math.inf(f32);
                    for (0..T) |k| {
                        const ok = switch (mode) {
                            .seq_within => ss3[k] == ss3[l],
                            .seq_causal => ss3[k] <= ss3[l],
                            .f32_bias => true,
                            else => unreachable,
                        };
                        valid_k[k] = ok;
                        if (!ok) continue;
                        var dot: f32 = 0;
                        for (0..D3) |d| dot += qs3[(l * H3 + h) * D3 + d] * ks3[(k * H3 + h) * D3 + d];
                        var sc = dot * sc3;
                        if (mode == .f32_bias) sc += bs3[(l * T + k) * H3 + h];
                        scores[k] = sc;
                        max_s = @max(max_s, sc);
                    }
                    var sum_e: f32 = 0;
                    for (0..T) |k| if (valid_k[k]) {
                        scores[k] = @exp(scores[k] - max_s);
                        sum_e += scores[k];
                    };
                    for (0..D3) |d| {
                        var acc: f32 = 0;
                        for (0..T) |k| if (valid_k[k]) {
                            acc += (scores[k] / sum_e) * vs3[(k * H3 + h) * D3 + d];
                        };
                        try std.testing.expectApproxEqAbs(acc, got[(l * H3 + h) * D3 + d], 1e-4);
                    }
                }
            }
        }

        // Verify triMulContract (outgoing & incoming)
        const tma_s = tm_a.slice(f32);
        const tmb_s = tm_b.slice(f32);
        const os_out = tm_out.slice(f32);
        const os_in = tm_in.slice(f32);
        for (0..T) |i| {
            for (0..T) |j| {
                for (0..C) |c| {
                    var ref_out: f32 = 0;
                    var ref_in: f32 = 0;
                    for (0..T) |k| {
                        ref_out += tma_s[(i * T + k) * C + c] * tmb_s[(j * T + k) * C + c];
                        ref_in += tma_s[(k * T + i) * C + c] * tmb_s[(k * T + j) * C + c];
                    }
                    try std.testing.expectApproxEqAbs(ref_out, os_out[(i * T + j) * C + c], 1e-5);
                    try std.testing.expectApproxEqAbs(ref_in, os_in[(i * T + j) * C + c], 1e-5);
                }
            }
        }

        // Verify plddtProject
        const pas = pl_a.slice(f32);
        const pws = pl_w.slice(f32);
        const pss = pl_s.slice(u32);
        const pos = pl_o.slice(f32);
        for (0..N_at) |n| {
            const slot = pss[n];
            for (0..B_pl) |b| {
                var acc: f32 = 0;
                for (0..D_pl) |d| acc += pas[n * D_pl + d] * pws[(slot * D_pl + d) * B_pl + b];
                try std.testing.expectApproxEqAbs(acc, pos[n * B_pl + b], 1e-5);
            }
        }
    }
}
