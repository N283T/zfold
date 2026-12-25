//! Reusable AlphaFold3 / Boltz-2 Pairformer building blocks on Apple Metal GPU.
//!
//! Shared across AF3-lineage structure prediction models (Boltz-2, Protenix-2,
//! Chai-1, OpenFold3):
//! - `LayerNorm` (optional weight & bias)
//! - `Transition` (LayerNorm -> SwiGLU `silu(fc1) * fc2` -> `fc3`)
//! - `TriMul` (Triangle Multiplication Outgoing / Incoming)
//! - `TriAttn` (Triangle Attention Starting / Ending Node with fused gating)
//! - `AttentionPairBias` (Pair-biased gated self-attention, v2)
//! - `PairformerNoSeqLayer` & `PairformerLayer` with reusable `Scratch` buffers.

const std = @import("std");
const gpu = @import("gpu.zig");
const metal = gpu.metal;
const st = @import("safetensors.zig");

pub const ln_eps: f32 = 1e-5;

pub const NextLn = struct {
    out: metal.Buffer,
    w: ?metal.Buffer,
    b: ?metal.Buffer,
};

pub const LayerNorm = struct {
    w: ?metal.Buffer = null,
    b: ?metal.Buffer = null,

    pub fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, has_weight: bool, has_bias: bool) !LayerNorm {
        var buf: [256]u8 = undefined;
        var w: ?metal.Buffer = null;
        if (has_weight) {
            const k = try std.fmt.bufPrint(&buf, "{s}.weight", .{prefix});
            w = try eng.loadF32(store, k);
        }
        errdefer if (w) |wb| wb.deinit();
        var b: ?metal.Buffer = null;
        if (has_bias) {
            const k = try std.fmt.bufPrint(&buf, "{s}.bias", .{prefix});
            b = try eng.loadF32(store, k);
        }
        return .{ .w = w, .b = b };
    }

    pub fn deinit(self: LayerNorm) void {
        if (self.w) |wb| wb.deinit();
        if (self.b) |bb| bb.deinit();
    }

    pub fn forward(self: LayerNorm, eng: *const gpu.Engine, enc: *const metal.Encoder, x: metal.Buffer, y: metal.Buffer, rows: u32, dim: u32) void {
        eng.layerNorm(enc, x, self.w, self.b, y, rows, dim, ln_eps);
    }
};

pub const Transition = struct {
    norm: LayerNorm,
    fc1: gpu.Linear,
    fc2: gpu.Linear,
    fc3: gpu.Linear,
    fc12_bf16: ?gpu.WeightBuf = null,
    fc12_swiglu_bf16: ?gpu.WeightBuf = null,
    fc1_fp8: ?gpu.Fp8Weight = null,
    fc2_fp8: ?gpu.Fp8Weight = null,

    pub fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !Transition {
        var b: [256]u8 = undefined;
        const norm = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.norm", .{prefix}), true, true);
        errdefer norm.deinit();
        const fc1 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.fc1", .{prefix}), false, prefer_bf16);
        errdefer fc1.deinit();
        const fc2 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.fc2", .{prefix}), false, prefer_bf16);
        errdefer fc2.deinit();
        const fc3 = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.fc3", .{prefix}), false, prefer_bf16);
        errdefer fc3.deinit();
        const fc12_swiglu_bf16: ?gpu.WeightBuf = if (fc1.out_dim == fc2.out_dim and fc1.in_dim == fc2.in_dim)
            try eng.packSwigluBf16Weights(fc1.w, fc2.w, fc1.out_dim, fc1.in_dim)
        else
            null;
        errdefer if (fc12_swiglu_bf16) |w| w.deinit();
        const fc12_bf16: ?gpu.WeightBuf = if (fc12_swiglu_bf16 == null and fc1.out_dim == fc2.out_dim and fc1.in_dim == fc2.in_dim)
            try eng.concatBf16Weights(&.{ fc1.w, fc2.w })
        else
            null;
        errdefer if (fc12_bf16) |w| w.deinit();
        const fc1_fp8: ?gpu.Fp8Weight = if (fc1.in_dim == 128 and fc3.out_dim == 128 and (fc1.out_dim & 15) == 0)
            try eng.quantizeBf16ToFp8(fc1.w)
        else
            null;
        errdefer if (fc1_fp8) |w| w.deinit();
        const fc2_fp8: ?gpu.Fp8Weight = if (fc1_fp8 != null)
            try eng.quantizeBf16ToFp8(fc2.w)
        else
            null;
        return .{
            .norm = norm,
            .fc1 = fc1,
            .fc2 = fc2,
            .fc3 = fc3,
            .fc12_bf16 = fc12_bf16,
            .fc12_swiglu_bf16 = fc12_swiglu_bf16,
            .fc1_fp8 = fc1_fp8,
            .fc2_fp8 = fc2_fp8,
        };
    }

    pub fn deinit(self: Transition) void {
        self.norm.deinit();
        self.fc1.deinit();
        self.fc2.deinit();
        self.fc3.deinit();
        if (self.fc12_bf16) |w| w.deinit();
        if (self.fc12_swiglu_bf16) |w| w.deinit();
        if (self.fc1_fp8) |w| w.deinit();
        if (self.fc2_fp8) |w| w.deinit();
    }

    /// Residual update: `x += fc3(silu(fc1(LN(x))) * fc2(LN(x)))`
    /// Scratch requirements: `x_norm [rows, dim]`, `h1 [rows, hidden]`, `h2 [rows, hidden]`.
    pub fn forwardAdd(
        self: Transition,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        rows: u32,
        x_norm: metal.Buffer,
        h1: metal.Buffer,
        h2: metal.Buffer,
    ) void {
        _ = self.forwardAddEx(eng, enc, x, rows, x_norm, h1, h2, false, null, null);
    }

    pub fn forwardAddEx(
        self: Transition,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        rows: u32,
        x_norm: metal.Buffer,
        h1: metal.Buffer,
        h2: metal.Buffer,
        x_norm_ready: bool,
        next1: ?NextLn,
        next2: ?NextLn,
    ) bool {
        return self.forwardAddExMode(eng, enc, x, rows, x_norm, h1, h2, x_norm_ready, next1, next2, false);
    }

    pub fn forwardAddExMode(
        self: Transition,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        x: metal.Buffer,
        rows: u32,
        x_norm: metal.Buffer,
        h1: metal.Buffer,
        h2: metal.Buffer,
        x_norm_ready: bool,
        next1: ?NextLn,
        next2: ?NextLn,
        x_is_half: bool,
    ) bool {
        const dim = self.fc1.in_dim;
        const hidden = self.fc1.out_dim;
        if (eng.isCudaFp8() and !x_is_half and
            dim == 128 and self.fc3.out_dim == 128 and
            hidden >= 16 and (hidden & 15) == 0 and
            self.fc1_fp8 != null and self.fc2_fp8 != null and self.fc3.w.kind == .bf16)
        {
            eng.fusedPairTransitionFp8HybridCuda(enc, x, self.norm.w, self.norm.b, self.fc1_fp8.?, self.fc2_fp8.?, self.fc3.w, rows, hidden, ln_eps, x_is_half);
            return false;
        }
        if (eng.isCudaAmperePlusBf16() and
            dim == 128 and self.fc3.out_dim == 128 and
            hidden >= 16 and (hidden & 15) == 0 and
            self.fc1.w.kind == .bf16 and self.fc2.w.kind == .bf16 and self.fc3.w.kind == .bf16)
        {
            eng.fusedPairTransitionCuda(enc, x, self.norm.w, self.norm.b, self.fc1.w, self.fc2.w, self.fc3.w, rows, hidden, ln_eps, x_is_half);
            return false;
        }
        if (eng.isMetalMppBf16() and self.fc12_swiglu_bf16 != null and self.fc3.w.kind == .bf16 and
            rows >= 64 and dim >= 64 and hidden >= 64 and (hidden & 7) == 0 and
            x_norm.len >= @as(usize, rows) * dim * 2 and
            h2.len >= @as(usize, rows) * hidden * 2)
        {
            if (!x_norm_ready) {
                if (x_is_half)
                    eng.layerNormF16ToBf16(enc, x, self.norm.w, self.norm.b, x_norm, rows, dim, ln_eps)
                else
                    eng.layerNormToBf16(enc, x, self.norm.w, self.norm.b, x_norm, rows, dim, ln_eps);
            }
            eng.gemmSwigluBf16(enc, x_norm, self.fc12_swiglu_bf16.?, h2, rows, hidden, dim);
            if (x_is_half) {
                if (self.fc3.out_dim == 128 and eng.p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt.obj != null) {
                    eng.gemmAccumLnBf16HalfZ(
                        enc,
                        h2,
                        self.fc3.w,
                        x,
                        rows,
                        128,
                        hidden,
                        if (next1) |n1| n1.out else null,
                        if (next1) |n1| n1.w else null,
                        if (next1) |n1| n1.b else null,
                        if (next2) |n2| n2.out else null,
                        if (next2) |n2| n2.w else null,
                        if (next2) |n2| n2.b else null,
                        ln_eps,
                    );
                    return next1 != null;
                }
            }
            if (next1) |n1| {
                if (self.fc3.out_dim == 128 and eng.p_mpp_gemm_bf16_64x128_x16_accum_ln_nt.obj != null) {
                    eng.gemmAccumLnBf16(
                        enc,
                        h2,
                        self.fc3.w,
                        x,
                        rows,
                        128,
                        hidden,
                        n1.out,
                        n1.w,
                        n1.b,
                        if (next2) |n2| n2.out else null,
                        if (next2) |n2| n2.w else null,
                        if (next2) |n2| n2.b else null,
                        ln_eps,
                    );
                    return true;
                }
            }
            eng.gemmBf16X16(enc, h2, self.fc3.w, null, x, rows, self.fc3.out_dim, hidden, false, true);
            return false;
        }
        if (eng.isMetalMppBf16() and self.fc12_bf16 != null and self.fc3.w.kind == .bf16 and
            rows >= 64 and dim >= 64 and hidden >= 64 and
            x_norm.len >= @as(usize, rows) * dim * 2 and
            h1.len >= @as(usize, rows) * 2 * hidden * 2 and
            h2.len >= @as(usize, rows) * hidden * 2)
        {
            if (!x_norm_ready) {
                eng.layerNormToBf16(enc, x, self.norm.w, self.norm.b, x_norm, rows, dim, ln_eps);
            }
            eng.gemmBf16X16(enc, x_norm, self.fc12_bf16.?, null, h1, rows, 2 * hidden, dim, true, false);
            eng.swigluSplitBf16(enc, h1, h2, rows, hidden);
            eng.gemmBf16X16(enc, h2, self.fc3.w, null, x, rows, self.fc3.out_dim, hidden, false, true);
            return false;
        }
        self.norm.forward(eng, enc, x, x_norm, rows, dim);
        eng.linear(enc, x_norm, self.fc1, h1, rows);
        eng.linear(enc, x_norm, self.fc2, h2, rows);
        eng.siluMul(enc, h1, h2, h1, rows * hidden);
        eng.gemmNT(enc, h1, self.fc3.w, null, x, rows, self.fc3.out_dim, hidden, true);
        return false;
    }
};

pub const TriMul = struct {
    norm_in: LayerNorm,
    p_in: gpu.Linear,
    g_in: gpu.Linear,
    norm_out: LayerNorm,
    p_out: gpu.Linear,
    g_out: gpu.Linear,
    outgoing: bool,
    pg_in_bf16: ?gpu.WeightBuf = null,
    pg_gate_q_bf16: ?gpu.WeightBuf = null,
    p_in_fp8: ?gpu.Fp8Weight = null,
    g_in_fp8: ?gpu.Fp8Weight = null,
    g_out_fp8: ?gpu.Fp8Weight = null,

    pub fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, outgoing: bool, prefer_bf16: bool) !TriMul {
        var b: [256]u8 = undefined;
        const norm_in = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.norm_in", .{prefix}), true, true);
        errdefer norm_in.deinit();
        const p_in = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.p_in", .{prefix}), false, prefer_bf16);
        errdefer p_in.deinit();
        const g_in = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.g_in", .{prefix}), false, prefer_bf16);
        errdefer g_in.deinit();
        const norm_out = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.norm_out", .{prefix}), true, true);
        errdefer norm_out.deinit();
        const p_out = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.p_out", .{prefix}), false, prefer_bf16);
        errdefer p_out.deinit();
        const g_out = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.g_out", .{prefix}), false, prefer_bf16);
        errdefer g_out.deinit();
        const pg_gate_q_bf16: ?gpu.WeightBuf = if (p_in.out_dim == g_in.out_dim and p_in.in_dim == g_in.in_dim and p_in.out_dim == 2 * p_in.in_dim)
            try eng.packTriGateBf16Weights(p_in.w, g_in.w, p_in.in_dim)
        else
            null;
        errdefer if (pg_gate_q_bf16) |w| w.deinit();
        const pg_in_bf16: ?gpu.WeightBuf = if (pg_gate_q_bf16 == null and p_in.out_dim == g_in.out_dim and p_in.in_dim == g_in.in_dim and p_in.out_dim == 2 * p_in.in_dim)
            try eng.concatBf16Weights(&.{ p_in.w, g_in.w })
        else
            null;
        errdefer if (pg_in_bf16) |w| w.deinit();
        const p_in_fp8: ?gpu.Fp8Weight = if (p_in.in_dim == 128 and p_in.out_dim == 256 and g_in.out_dim == 256 and g_out.out_dim == 128)
            try eng.quantizeBf16ToFp8(p_in.w)
        else
            null;
        errdefer if (p_in_fp8) |w| w.deinit();
        const g_in_fp8: ?gpu.Fp8Weight = if (p_in_fp8 != null) try eng.quantizeBf16ToFp8(g_in.w) else null;
        errdefer if (g_in_fp8) |w| w.deinit();
        const g_out_fp8: ?gpu.Fp8Weight = if (g_in_fp8 != null) try eng.quantizeBf16ToFp8(g_out.w) else null;
        return .{
            .norm_in = norm_in,
            .p_in = p_in,
            .g_in = g_in,
            .norm_out = norm_out,
            .p_out = p_out,
            .g_out = g_out,
            .outgoing = outgoing,
            .pg_in_bf16 = pg_in_bf16,
            .pg_gate_q_bf16 = pg_gate_q_bf16,
            .p_in_fp8 = p_in_fp8,
            .g_in_fp8 = g_in_fp8,
            .g_out_fp8 = g_out_fp8,
        };
    }

    pub fn deinit(self: TriMul) void {
        self.norm_in.deinit();
        self.p_in.deinit();
        self.g_in.deinit();
        self.norm_out.deinit();
        self.p_out.deinit();
        self.g_out.deinit();
        if (self.pg_in_bf16) |w| w.deinit();
        if (self.pg_gate_q_bf16) |w| w.deinit();
        if (self.p_in_fp8) |w| w.deinit();
        if (self.g_in_fp8) |w| w.deinit();
        if (self.g_out_fp8) |w| w.deinit();
    }

    /// Residual update: `z += p_out(norm_out(contract(p_in(x) * sigmoid(g_in(x))))) * sigmoid(g_out(x))`
    pub fn forwardAdd(
        self: TriMul,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        T: u32,
        sc: *const Scratch,
    ) void {
        self.forwardAddMasked(eng, enc, z, T, null, sc);
    }

    /// Masked residual update (multiplies `p_in(x) * sigmoid(g_in(x))` by binary `pair_mask [T*T]`).
    pub fn forwardAddMasked(
        self: TriMul,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        T: u32,
        pair_mask: ?metal.Buffer,
        sc: *const Scratch,
    ) void {
        _ = self.forwardAddMaskedEx(eng, enc, z, T, pair_mask, sc, sc.z_norm, false, null);
    }

    pub fn forwardAddMaskedEx(
        self: TriMul,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        T: u32,
        pair_mask: ?metal.Buffer,
        sc: *const Scratch,
        z_norm_buf: metal.Buffer,
        z_norm_ready: bool,
        next_ln: ?NextLn,
    ) bool {
        return self.forwardAddMaskedExMode(eng, enc, z, T, pair_mask, sc, z_norm_buf, z_norm_ready, next_ln, false);
    }

    pub fn forwardAddMaskedExMode(
        self: TriMul,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        T: u32,
        pair_mask: ?metal.Buffer,
        sc: *const Scratch,
        z_norm_buf: metal.Buffer,
        z_norm_ready: bool,
        next_ln: ?NextLn,
        z_is_half: bool,
    ) bool {
        const C = self.p_in.in_dim;
        const TT = T * T;
        if (eng.isCudaFp8() and !z_is_half and C == 128 and
            self.p_in_fp8 != null and self.g_in_fp8 != null and self.g_out_fp8 != null and
            self.p_out.w.kind == .bf16 and sc.z_tmp1.len >= @as(usize, TT) * C)
        {
            if (eng.fusedTriMulFp8Cuda(
                enc,
                z,
                pair_mask,
                self.norm_in.w,
                self.norm_in.b,
                self.p_in_fp8.?,
                self.g_in_fp8.?,
                self.g_out_fp8.?,
                self.norm_out.w,
                self.norm_out.b,
                self.p_out.w,
                sc.z_tmp1,
                T,
                self.outgoing,
                ln_eps,
                z_is_half,
            )) {
                return false;
            }
        }
        if (eng.isCudaAmperePlusBf16() and C == 128 and
            self.p_in.w.kind == .bf16 and self.g_in.w.kind == .bf16 and
            self.p_out.w.kind == .bf16 and self.g_out.w.kind == .bf16 and
            sc.z_tmp1.len >= @as(usize, TT) * C * 2)
        {
            if (eng.fusedTriMulCuda(
                enc,
                z,
                pair_mask,
                self.norm_in.w,
                self.norm_in.b,
                self.p_in.w,
                self.g_in.w,
                self.g_out.w,
                self.norm_out.w,
                self.norm_out.b,
                self.p_out.w,
                sc.z_tmp1,
                T,
                self.outgoing,
                ln_eps,
                z_is_half,
            )) {
                return false;
            }
        }
        if (eng.isMetalMppBf16() and self.pg_gate_q_bf16 != null and
            self.p_out.w.kind == .bf16 and self.g_out.w.kind == .bf16 and
            eng.canTriMulFusedV4Bf16(T, C) and
            z_norm_buf.len >= @as(usize, TT) * C * 2 and
            sc.z_tmp1.len >= @as(usize, TT) * C * 2 and
            sc.z_tmp2.len >= @as(usize, TT) * C * 2)
        {
            if (!z_norm_ready) {
                if (z_is_half)
                    eng.layerNormF16ToBf16(enc, z, self.norm_in.w, self.norm_in.b, z_norm_buf, TT, C, ln_eps)
                else
                    eng.layerNormToBf16(enc, z, self.norm_in.w, self.norm_in.b, z_norm_buf, TT, C, ln_eps);
            }
            if (eng.triMulFusedV4Bf16(enc, z_norm_buf, self.pg_gate_q_bf16.?, pair_mask, self.norm_out.w, self.norm_out.b, sc.z_tmp1, T, C, self.outgoing, ln_eps)) {
                if (z_is_half) {
                    if (C == 128 and eng.p_mpp_gemm_tri_dual_add_bf16_halfz_64x128.obj != null) {
                        eng.gemmTriDualAddBf16HalfZ(
                            enc,
                            z_norm_buf,
                            self.g_out.w,
                            sc.z_tmp1,
                            self.p_out.w,
                            z,
                            TT,
                            128,
                            if (next_ln) |nl| nl.out else null,
                            if (next_ln) |nl| nl.w else null,
                            if (next_ln) |nl| nl.b else null,
                            ln_eps,
                        );
                        return next_ln != null;
                    }
                }
                if (C == 128 and eng.p_mpp_gemm_tri_dual_add_bf16_64x128.obj != null) {
                    eng.gemmTriDualAddBf16(
                        enc,
                        z_norm_buf,
                        self.g_out.w,
                        sc.z_tmp1,
                        self.p_out.w,
                        z,
                        TT,
                        128,
                        if (next_ln) |nl| nl.out else null,
                        if (next_ln) |nl| nl.w else null,
                        if (next_ln) |nl| nl.b else null,
                        ln_eps,
                    );
                    return next_ln != null;
                }
                eng.gemmBf16X16(enc, sc.z_tmp1, self.p_out.w, null, sc.z_tmp2, TT, C, C, true, false);
                eng.gemmBf16X16(enc, z_norm_buf, self.g_out.w, null, sc.z_tmp1, TT, C, C, true, false);
                eng.sigmoidMulAddBf16(enc, z, sc.z_tmp1, sc.z_tmp2, TT * C);
                return false;
            }
        }
        if (eng.isMetalMppBf16() and self.pg_in_bf16 != null and
            self.p_out.w.kind == .bf16 and self.g_out.w.kind == .bf16 and
            eng.canTriMulFusedBf16(T, C) and
            sc.z_norm.len >= @as(usize, TT) * C * 2 and
            sc.z_2c_a.len >= @as(usize, TT) * 4 * C * 2 and
            sc.z_tmp1.len >= @as(usize, TT) * C * 2 and
            sc.z_tmp2.len >= @as(usize, TT) * C * 2)
        {
            if (!z_norm_ready or z_norm_buf.obj != sc.z_norm.obj) {
                eng.layerNormToBf16(enc, z, self.norm_in.w, self.norm_in.b, sc.z_norm, TT, C, ln_eps);
            }
            eng.gemmBf16X16(enc, sc.z_norm, self.pg_in_bf16.?, null, sc.z_2c_a, TT, 4 * C, C, true, false);
            if (eng.triMulFusedBf16(enc, sc.z_2c_a, pair_mask, self.norm_out.w, self.norm_out.b, sc.z_tmp1, T, C, self.outgoing, ln_eps)) {
                eng.gemmBf16X16(enc, sc.z_tmp1, self.p_out.w, null, sc.z_tmp2, TT, C, C, true, false);
                eng.gemmBf16X16(enc, sc.z_norm, self.g_out.w, null, sc.z_tmp1, TT, C, C, true, false);
                eng.sigmoidMulAddBf16(enc, z, sc.z_tmp1, sc.z_tmp2, TT * C);
                return false;
            }
        }
        self.norm_in.forward(eng, enc, z, sc.z_norm, TT, C);
        eng.linear(enc, sc.z_norm, self.p_in, sc.z_2c_a, TT);
        eng.linear(enc, sc.z_norm, self.g_in, sc.z_2c_b, TT);
        eng.sigmoidMul(enc, sc.z_2c_b, sc.z_2c_a, sc.z_2c_a, TT * 2 * C);
        if (pair_mask) |pm| {
            eng.chaiMaskRows(enc, sc.z_2c_a, pm, TT, 2 * C);
        }
        eng.triMulPacked(enc, sc.z_2c_a, sc.z_tmp1, T, C, self.outgoing);
        self.norm_out.forward(eng, enc, sc.z_tmp1, sc.z_tmp2, TT, C);
        eng.linear(enc, sc.z_tmp2, self.p_out, sc.z_tmp1, TT);
        eng.linear(enc, sc.z_norm, self.g_out, sc.z_tmp2, TT);
        eng.sigmoidMulAdd(enc, z, sc.z_tmp2, sc.z_tmp1, TT * C);
        return false;
    }
};

pub const TriAttn = struct {
    norm: LayerNorm,
    linear_b: gpu.Linear, // [H, C]
    q: gpu.Linear,
    k: gpu.Linear,
    v: gpu.Linear,
    g: gpu.Linear,
    o: gpu.Linear,
    num_heads: u32,
    head_dim: u32,
    starting: bool,
    qkvg_bf16: ?gpu.WeightBuf = null,

    pub fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, starting: bool, prefer_bf16: bool) !TriAttn {
        var b: [256]u8 = undefined;
        const norm = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.layer_norm", .{prefix}), true, true);
        errdefer norm.deinit();
        const linear_b = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.linear", .{prefix}), false, prefer_bf16);
        errdefer linear_b.deinit();
        const q = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.mha.linear_q", .{prefix}), false, prefer_bf16);
        errdefer q.deinit();
        const k = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.mha.linear_k", .{prefix}), false, prefer_bf16);
        errdefer k.deinit();
        const v = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.mha.linear_v", .{prefix}), false, prefer_bf16);
        errdefer v.deinit();
        const g = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.mha.linear_g", .{prefix}), false, prefer_bf16);
        errdefer g.deinit();
        const o = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.mha.linear_o", .{prefix}), false, prefer_bf16);
        errdefer o.deinit();
        const num_heads = linear_b.out_dim;
        const qkvg_bf16: ?gpu.WeightBuf = if (q.out_dim == k.out_dim and q.out_dim == v.out_dim and q.out_dim == g.out_dim and
            q.in_dim == k.in_dim and q.in_dim == v.in_dim and q.in_dim == g.in_dim)
            try eng.concatBf16Weights(&.{ q.w, k.w, v.w, g.w })
        else
            null;
        return .{
            .norm = norm,
            .linear_b = linear_b,
            .q = q,
            .k = k,
            .v = v,
            .g = g,
            .o = o,
            .num_heads = num_heads,
            .head_dim = q.out_dim / num_heads,
            .starting = starting,
            .qkvg_bf16 = qkvg_bf16,
        };
    }

    pub fn deinit(self: TriAttn) void {
        self.norm.deinit();
        self.linear_b.deinit();
        self.q.deinit();
        self.k.deinit();
        self.v.deinit();
        self.g.deinit();
        self.o.deinit();
        if (self.qkvg_bf16) |w| w.deinit();
    }

    pub fn forwardAdd(
        self: TriAttn,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        T: u32,
        sc: *const Scratch,
    ) void {
        self.forwardAddMasked(eng, enc, z, T, null, sc);
    }

    pub fn forwardAddMasked(
        self: TriAttn,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        T: u32,
        pair_mask: ?metal.Buffer,
        sc: *const Scratch,
    ) void {
        _ = self.forwardAddMaskedEx(eng, enc, z, T, pair_mask, sc, sc.z_norm, false, null);
    }

    pub fn forwardAddMaskedEx(
        self: TriAttn,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        T: u32,
        pair_mask: ?metal.Buffer,
        sc: *const Scratch,
        z_norm_buf: metal.Buffer,
        z_norm_ready: bool,
        next_ln: ?NextLn,
    ) bool {
        return self.forwardAddMaskedExMode(eng, enc, z, T, pair_mask, sc, z_norm_buf, z_norm_ready, next_ln, false);
    }

    pub fn forwardAddMaskedExMode(
        self: TriAttn,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        T: u32,
        pair_mask: ?metal.Buffer,
        sc: *const Scratch,
        z_norm_buf: metal.Buffer,
        z_norm_ready: bool,
        next_ln: ?NextLn,
        z_is_half: bool,
    ) bool {
        const C = self.q.in_dim;
        const TT = T * T;
        const HD = self.num_heads * self.head_dim;
        const stride = std.mem.alignForward(u32, T, 64);
        if (eng.isCudaAmperePlusBf16() and self.qkvg_bf16 != null and
            self.linear_b.w.kind == .bf16 and self.o.w.kind == .bf16 and
            self.head_dim <= 64 and
            sc.z_norm.len >= @as(usize, TT) * C * 2 and
            sc.tri_bias.len >= @as(usize, self.num_heads) * T * stride * 2 and
            sc.z_trans_h1.len >= @as(usize, TT) * 4 * HD * 2 and
            sc.tri_o.len >= @as(usize, TT) * HD * 2)
        {
            if (C == 128 and self.num_heads == 4 and self.head_dim == 32) {
                eng.fusedGridInCudaH4D32(enc, z, self.norm.w, self.norm.b, self.qkvg_bf16.?, self.linear_b.w, sc.z_trans_h1, sc.tri_bias, T, stride, self.starting, ln_eps, z_is_half);
                eng.triAttnHeadBf16D32Cuda(enc, sc.z_trans_h1, sc.tri_bias, pair_mask, sc.tri_o, T, 4, stride, self.starting);
                if (z_is_half and self.o.out_dim == 128 and self.o.in_dim == 128) {
                    eng.gemmBf16AccumF16C128Cuda(enc, sc.tri_o, self.o.w, z, TT);
                    return false;
                }
                if (eng.gemmBf16InCuda(sc.tri_o, self.o.w, z, TT, self.o.out_dim, self.o.in_dim, z_is_half, true)) {
                    return false;
                }
            }
            if (!z_is_half) {
                eng.layerNormToBf16Cuda(enc, z, self.norm.w, self.norm.b, sc.z_norm, TT, C, ln_eps);
                eng.pairBiasBf16Cuda(enc, sc.z_norm, self.linear_b.w, sc.tri_bias, T, C, self.num_heads, stride, !self.starting);
                if (eng.gemmBf16InCuda(sc.z_norm, self.qkvg_bf16.?, sc.z_trans_h1, TT, 4 * HD, C, true, false) and
                    eng.triAttnQkvgBf16Cuda(enc, sc.z_trans_h1, sc.tri_bias, pair_mask, sc.tri_o, T, self.num_heads, self.head_dim, stride, self.starting) and
                    eng.gemmBf16InCuda(sc.tri_o, self.o.w, z, TT, self.o.out_dim, self.o.in_dim, false, true))
                {
                    return false;
                }
            }
        }
        if (eng.isMetalMppBf16() and self.qkvg_bf16 != null and
            self.linear_b.w.kind == .bf16 and self.o.w.kind == .bf16 and
            T >= 48 and (self.head_dim == 32 or self.head_dim == 64) and
            C >= 32 and C <= 256 and (C & 31) == 0 and self.num_heads <= 16 and
            eng.p_metal_pair_bias_bf16.obj != null and eng.p_mpp_tri_attn_v3_bf16_d32_16x64_nt.obj != null and
            z_norm_buf.len >= @as(usize, TT) * C * 2 and
            sc.tri_bias.len >= @as(usize, self.num_heads) * T * stride * 2 and
            sc.z_trans_h1.len >= @as(usize, TT) * 4 * HD * 2 and
            sc.tri_o.len >= @as(usize, TT) * HD * 2)
        {
            if (!z_norm_ready) {
                if (z_is_half)
                    eng.layerNormF16ToBf16(enc, z, self.norm.w, self.norm.b, z_norm_buf, TT, C, ln_eps)
                else
                    eng.layerNormToBf16(enc, z, self.norm.w, self.norm.b, z_norm_buf, TT, C, ln_eps);
            }
            eng.pairBiasBf16(enc, z_norm_buf, self.linear_b.w, sc.tri_bias, T, C, self.num_heads, stride, !self.starting);
            eng.gemmBf16X16(enc, z_norm_buf, self.qkvg_bf16.?, null, sc.z_trans_h1, TT, 4 * HD, C, true, false);
            _ = eng.triAttnV3Bf16(enc, sc.z_trans_h1, sc.tri_bias, pair_mask, sc.tri_o, T, self.num_heads, self.head_dim, stride, self.starting);
            if (z_is_half) {
                if (self.o.out_dim == 128 and eng.p_mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt.obj != null) {
                    eng.gemmAccumLnBf16HalfZ(
                        enc,
                        sc.tri_o,
                        self.o.w,
                        z,
                        TT,
                        128,
                        self.o.in_dim,
                        if (next_ln) |nl| nl.out else null,
                        if (next_ln) |nl| nl.w else null,
                        if (next_ln) |nl| nl.b else null,
                        null,
                        null,
                        null,
                        ln_eps,
                    );
                    return next_ln != null;
                }
            }
            if (next_ln) |nl| {
                if (self.o.out_dim == 128 and eng.p_mpp_gemm_bf16_64x128_x16_accum_ln_nt.obj != null) {
                    eng.gemmAccumLnBf16(enc, sc.tri_o, self.o.w, z, TT, 128, self.o.in_dim, nl.out, nl.w, nl.b, null, null, null, ln_eps);
                    return true;
                }
            }
            eng.gemmBf16X16(enc, sc.tri_o, self.o.w, null, z, TT, self.o.out_dim, self.o.in_dim, false, true);
            return false;
        }
        if (eng.isMetalMppBf16() and self.qkvg_bf16 != null and
            self.linear_b.w.kind == .bf16 and self.o.w.kind == .bf16 and
            T >= 32 and (self.head_dim == 32 or self.head_dim == 64) and C >= 32 and
            sc.z_norm.len >= @as(usize, TT) * C * 2 and
            sc.z_trans_h1.len >= @as(usize, TT) * 4 * HD * 2 and
            sc.tri_o.len >= @as(usize, TT) * HD * 2)
        {
            if (!z_norm_ready or z_norm_buf.obj != sc.z_norm.obj) {
                eng.layerNormToBf16(enc, z, self.norm.w, self.norm.b, sc.z_norm, TT, C, ln_eps);
            }
            eng.gemmBf16X16(enc, sc.z_norm, self.linear_b.w, null, sc.tri_bias, TT, self.num_heads, C, false, false);
            eng.gemmBf16X16(enc, sc.z_norm, self.qkvg_bf16.?, null, sc.z_trans_h1, TT, 4 * HD, C, true, false);
            _ = eng.triAttnQkvgBf16(enc, sc.z_trans_h1, sc.tri_bias, pair_mask, sc.tri_o, T, self.num_heads, self.head_dim, self.starting);
            eng.gemmBf16X16(enc, sc.tri_o, self.o.w, null, z, TT, self.o.out_dim, self.o.in_dim, false, true);
            return false;
        }
        self.norm.forward(eng, enc, z, sc.z_norm, TT, C);
        eng.linear(enc, sc.z_norm, self.linear_b, sc.tri_bias, TT);
        eng.linear(enc, sc.z_norm, self.q, sc.tri_q, TT);
        eng.linear(enc, sc.z_norm, self.k, sc.tri_k, TT);
        eng.linear(enc, sc.z_norm, self.v, sc.tri_v, TT);
        eng.linear(enc, sc.z_norm, self.g, sc.tri_g, TT);
        eng.triAttnMasked(enc, sc.tri_q, sc.tri_k, sc.tri_v, sc.tri_g, sc.tri_bias, pair_mask, sc.tri_o, T, self.num_heads, self.head_dim, self.starting);
        eng.gemmNT(enc, sc.tri_o, self.o.w, null, z, TT, self.o.out_dim, self.o.in_dim, true);
        return false;
    }
};

pub const AttentionPairBias = struct {
    proj_q: gpu.Linear, // with bias
    proj_k: gpu.Linear,
    proj_v: gpu.Linear,
    proj_g: gpu.Linear,
    proj_o: gpu.Linear,
    proj_z_norm: ?LayerNorm = null,
    proj_z_lin: ?gpu.Linear = null,
    num_heads: u32,
    head_dim: u32,

    pub fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, num_heads: u32, compute_pair_bias: bool, prefer_bf16: bool) !AttentionPairBias {
        var b: [256]u8 = undefined;
        const proj_q = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_q", .{prefix}), true, prefer_bf16);
        errdefer proj_q.deinit();
        const proj_k = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_k", .{prefix}), false, prefer_bf16);
        errdefer proj_k.deinit();
        const proj_v = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_v", .{prefix}), false, prefer_bf16);
        errdefer proj_v.deinit();
        const proj_g = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_g", .{prefix}), false, prefer_bf16);
        errdefer proj_g.deinit();
        const proj_o = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_o", .{prefix}), false, prefer_bf16);
        errdefer proj_o.deinit();
        var pz_n: ?LayerNorm = null;
        var pz_l: ?gpu.Linear = null;
        if (compute_pair_bias) {
            pz_n = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.proj_z.0", .{prefix}), true, true);
            errdefer if (pz_n) |n| n.deinit();
            pz_l = try eng.loadLinear(store, try std.fmt.bufPrint(&b, "{s}.proj_z.1", .{prefix}), false, prefer_bf16);
        }
        return .{
            .proj_q = proj_q,
            .proj_k = proj_k,
            .proj_v = proj_v,
            .proj_g = proj_g,
            .proj_o = proj_o,
            .proj_z_norm = pz_n,
            .proj_z_lin = pz_l,
            .num_heads = num_heads,
            .head_dim = proj_q.out_dim / num_heads,
        };
    }

    pub fn deinit(self: AttentionPairBias) void {
        self.proj_q.deinit();
        self.proj_k.deinit();
        self.proj_v.deinit();
        self.proj_g.deinit();
        self.proj_o.deinit();
        if (self.proj_z_norm) |n| n.deinit();
        if (self.proj_z_lin) |l| l.deinit();
    }

    /// Pairformer single-track self-attention with pair bias computed from `z`:
    /// Adds result directly into `s_dst`.
    pub fn forwardFromZAdd(
        self: AttentionPairBias,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        s_normed: metal.Buffer,
        z: metal.Buffer,
        s_dst: metal.Buffer,
        T: u32,
        sc: *const Scratch,
    ) void {
        self.forwardFromZAddEx(eng, enc, s_normed, z, s_dst, T, sc, null);
    }

    pub fn forwardFromZAddEx(
        self: AttentionPairBias,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        s_normed: metal.Buffer,
        z: metal.Buffer,
        s_dst: metal.Buffer,
        T: u32,
        sc: *const Scratch,
        z_norm_bf16: ?metal.Buffer,
    ) void {
        self.forwardFromZAddExMode(eng, enc, s_normed, z, s_dst, T, sc, z_norm_bf16, false);
    }

    pub fn forwardFromZAddExMode(
        self: AttentionPairBias,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        s_normed: metal.Buffer,
        z: metal.Buffer,
        s_dst: metal.Buffer,
        T: u32,
        sc: *const Scratch,
        z_norm_bf16: ?metal.Buffer,
        z_is_bf16: bool,
    ) void {
        const TT = T * T;
        const pzl = self.proj_z_lin.?;
        if (eng.isCudaAmperePlusBf16() and pzl.in_dim == 128 and pzl.out_dim == 16 and pzl.w.kind == .bf16) {
            const pzn = self.proj_z_norm.?;
            eng.fusedPairBiasCudaH16(enc, z, pzn.w, pzn.b, pzl.w, pzl.b, sc.s_bias, TT, ln_eps, z_is_bf16);
        } else if (z_norm_bf16 != null and eng.isMetalMppBf16() and pzl.w.kind == .bf16 and pzl.in_dim >= 32) {
            eng.gemmBf16X16(enc, z_norm_bf16.?, pzl.w, null, sc.s_bias, TT, pzl.out_dim, pzl.in_dim, false, false);
        } else {
            self.proj_z_norm.?.forward(eng, enc, z, sc.z_norm, TT, pzl.in_dim);
            eng.linear(enc, sc.z_norm, pzl, sc.s_bias, TT);
        }

        eng.linear(enc, s_normed, self.proj_q, sc.s_q, T);
        eng.linear(enc, s_normed, self.proj_k, sc.s_k, T);
        eng.linear(enc, s_normed, self.proj_v, sc.s_v, T);
        eng.linear(enc, s_normed, self.proj_g, sc.s_g, T);
        eng.sdpaPairBiasGated(enc, sc.s_q, sc.s_k, sc.s_v, sc.s_g, sc.s_bias, sc.s_o, T, self.num_heads, self.head_dim, self.num_heads, 0);
        eng.gemmNT(enc, sc.s_o, self.proj_o.w, null, s_dst, T, self.proj_o.out_dim, self.proj_o.in_dim, true);
    }
};

pub const PairformerNoSeqLayer = struct {
    tri_mul_out: TriMul,
    tri_mul_in: TriMul,
    tri_att_start: TriAttn,
    tri_att_end: TriAttn,
    transition_z: Transition,

    pub fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, prefer_bf16: bool) !PairformerNoSeqLayer {
        var b: [256]u8 = undefined;
        const tmo = try TriMul.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_mul_out", .{prefix}), true, prefer_bf16);
        errdefer tmo.deinit();
        const tmi = try TriMul.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_mul_in", .{prefix}), false, prefer_bf16);
        errdefer tmi.deinit();
        const tas = try TriAttn.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_att_start", .{prefix}), true, prefer_bf16);
        errdefer tas.deinit();
        const tae = try TriAttn.load(eng, store, try std.fmt.bufPrint(&b, "{s}.tri_att_end", .{prefix}), false, prefer_bf16);
        errdefer tae.deinit();
        const tz = try Transition.load(eng, store, try std.fmt.bufPrint(&b, "{s}.transition_z", .{prefix}), prefer_bf16);
        return .{
            .tri_mul_out = tmo,
            .tri_mul_in = tmi,
            .tri_att_start = tas,
            .tri_att_end = tae,
            .transition_z = tz,
        };
    }

    pub fn deinit(self: PairformerNoSeqLayer) void {
        self.tri_mul_out.deinit();
        self.tri_mul_in.deinit();
        self.tri_att_start.deinit();
        self.tri_att_end.deinit();
        self.transition_z.deinit();
    }

    pub fn forward(self: PairformerNoSeqLayer, eng: *const gpu.Engine, enc: *const metal.Encoder, z: metal.Buffer, T: u32, sc: *const Scratch) void {
        self.forwardMasked(eng, enc, z, T, null, sc);
    }

    pub fn forwardMasked(self: PairformerNoSeqLayer, eng: *const gpu.Engine, enc: *const metal.Encoder, z: metal.Buffer, T: u32, pair_mask: ?metal.Buffer, sc: *const Scratch) void {
        _ = self.forwardMaskedChained(eng, enc, z, T, pair_mask, sc, false, null, null);
    }

    /// Runs the 5 pair updates with ping-pong emitted LayerNorm chaining (`sc.z_norm` / `sc.z_2c_b`).
    /// Returns true if `next_block_ln` was emitted into `sc.z_norm`.
    pub fn forwardMaskedChained(
        self: PairformerNoSeqLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        T: u32,
        pair_mask: ?metal.Buffer,
        sc: *const Scratch,
        z_norm_ready_in: bool,
        single_z_ln: ?LayerNorm,
        next_block_ln: ?LayerNorm,
    ) bool {
        return self.forwardMaskedChainedMode(eng, enc, z, T, pair_mask, sc, z_norm_ready_in, single_z_ln, next_block_ln, false);
    }

    pub fn forwardMaskedChainedHalfZ(
        self: PairformerNoSeqLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z_half: metal.Buffer,
        T: u32,
        pair_mask: ?metal.Buffer,
        sc: *const Scratch,
        z_norm_ready_in: bool,
        single_z_ln: ?LayerNorm,
        next_block_ln: ?LayerNorm,
    ) bool {
        return self.forwardMaskedChainedMode(eng, enc, z_half, T, pair_mask, sc, z_norm_ready_in, single_z_ln, next_block_ln, true);
    }

    fn forwardMaskedChainedMode(
        self: PairformerNoSeqLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        z: metal.Buffer,
        T: u32,
        pair_mask: ?metal.Buffer,
        sc: *const Scratch,
        z_norm_ready_in: bool,
        single_z_ln: ?LayerNorm,
        next_block_ln: ?LayerNorm,
        z_is_half: bool,
    ) bool {
        const use_chain = eng.isMetalMppBf16() and sc.z_2c_b.len >= @as(usize, T) * T * self.tri_mul_out.p_in.in_dim * 2;
        if (!use_chain) {
            _ = self.tri_mul_out.forwardAddMaskedExMode(eng, enc, z, T, pair_mask, sc, sc.z_norm, false, null, z_is_half);
            _ = self.tri_mul_in.forwardAddMaskedExMode(eng, enc, z, T, pair_mask, sc, sc.z_norm, false, null, z_is_half);
            _ = self.tri_att_start.forwardAddMaskedExMode(eng, enc, z, T, pair_mask, sc, sc.z_norm, false, null, z_is_half);
            _ = self.tri_att_end.forwardAddMaskedExMode(eng, enc, z, T, pair_mask, sc, sc.z_norm, false, null, z_is_half);
            _ = self.transition_z.forwardAddExMode(eng, enc, z, T * T, sc.z_norm, sc.z_trans_h1, sc.z_trans_h2, false, null, null, z_is_half);
            return false;
        }
        const buf_a = sc.z_norm;
        const buf_b = sc.z_2c_b;
        const r1 = self.tri_mul_out.forwardAddMaskedExMode(eng, enc, z, T, pair_mask, sc, buf_a, z_norm_ready_in, .{
            .out = buf_b,
            .w = self.tri_mul_in.norm_in.w,
            .b = self.tri_mul_in.norm_in.b,
        }, z_is_half);
        const r2 = self.tri_mul_in.forwardAddMaskedExMode(eng, enc, z, T, pair_mask, sc, buf_b, r1, .{
            .out = buf_a,
            .w = self.tri_att_start.norm.w,
            .b = self.tri_att_start.norm.b,
        }, z_is_half);
        const r3 = self.tri_att_start.forwardAddMaskedExMode(eng, enc, z, T, pair_mask, sc, buf_a, r2, .{
            .out = buf_b,
            .w = self.tri_att_end.norm.w,
            .b = self.tri_att_end.norm.b,
        }, z_is_half);
        const r4 = self.tri_att_end.forwardAddMaskedExMode(eng, enc, z, T, pair_mask, sc, buf_b, r3, .{
            .out = buf_a,
            .w = self.transition_z.norm.w,
            .b = self.transition_z.norm.b,
        }, z_is_half);
        const n1: ?NextLn = if (single_z_ln) |sl| .{ .out = buf_b, .w = sl.w, .b = sl.b } else if (next_block_ln) |nb| .{ .out = buf_a, .w = nb.w, .b = nb.b } else null;
        const n2: ?NextLn = if (single_z_ln != null and next_block_ln != null) .{ .out = buf_a, .w = next_block_ln.?.w, .b = next_block_ln.?.b } else null;
        return self.transition_z.forwardAddExMode(eng, enc, z, T * T, buf_a, sc.z_trans_h1, sc.z_trans_h2, r4, n1, n2, z_is_half);
    }
};

pub const PairformerLayer = struct {
    pair: PairformerNoSeqLayer,
    pre_norm_s: LayerNorm,
    attention: AttentionPairBias,
    transition_s: Transition,

    pub fn load(eng: *gpu.Engine, store: *const st.Store, prefix: []const u8, num_heads: u32, prefer_bf16: bool) !PairformerLayer {
        var b: [256]u8 = undefined;
        const pair = try PairformerNoSeqLayer.load(eng, store, prefix, prefer_bf16);
        errdefer pair.deinit();
        const pns = try LayerNorm.load(eng, store, try std.fmt.bufPrint(&b, "{s}.pre_norm_s", .{prefix}), true, true);
        errdefer pns.deinit();
        const attn = try AttentionPairBias.load(eng, store, try std.fmt.bufPrint(&b, "{s}.attention", .{prefix}), num_heads, true, prefer_bf16);
        errdefer attn.deinit();
        const ts = try Transition.load(eng, store, try std.fmt.bufPrint(&b, "{s}.transition_s", .{prefix}), prefer_bf16);
        return .{
            .pair = pair,
            .pre_norm_s = pns,
            .attention = attn,
            .transition_s = ts,
        };
    }

    pub fn deinit(self: PairformerLayer) void {
        self.pair.deinit();
        self.pre_norm_s.deinit();
        self.attention.deinit();
        self.transition_s.deinit();
    }

    pub fn forward(
        self: PairformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        s: metal.Buffer,
        z: metal.Buffer,
        T: u32,
        sc: *const Scratch,
    ) void {
        _ = self.forwardChained(eng, enc, s, z, T, sc, false, null);
    }

    pub fn forwardChained(
        self: PairformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        s: metal.Buffer,
        z: metal.Buffer,
        T: u32,
        sc: *const Scratch,
        z_norm_ready_in: bool,
        next_block_ln: ?LayerNorm,
    ) bool {
        const emitted = self.pair.forwardMaskedChained(
            eng,
            enc,
            z,
            T,
            null,
            sc,
            z_norm_ready_in,
            self.attention.proj_z_norm,
            next_block_ln,
        );
        const token_s = self.attention.proj_q.in_dim;
        self.pre_norm_s.forward(eng, enc, s, sc.s_norm, T, token_s);
        const pzl = self.attention.proj_z_lin.?;
        const can_reuse_z = emitted and eng.isMetalMppBf16() and pzl.w.kind == .bf16 and pzl.in_dim >= 32;
        self.attention.forwardFromZAddEx(eng, enc, sc.s_norm, z, s, T, sc, if (can_reuse_z) sc.z_2c_b else null);
        self.transition_s.forwardAdd(eng, enc, s, T, sc.s_norm, sc.s_trans_h1, sc.s_trans_h2);
        return can_reuse_z and next_block_ln != null;
    }

    pub fn forwardChainedHalfZ(
        self: PairformerLayer,
        eng: *const gpu.Engine,
        enc: *const metal.Encoder,
        s: metal.Buffer,
        z_half: metal.Buffer,
        T: u32,
        sc: *const Scratch,
        z_norm_ready_in: bool,
        next_block_ln: ?LayerNorm,
    ) bool {
        const emitted = self.pair.forwardMaskedChainedHalfZ(
            eng,
            enc,
            z_half,
            T,
            null,
            sc,
            z_norm_ready_in,
            self.attention.proj_z_norm,
            next_block_ln,
        );
        const token_s = self.attention.proj_q.in_dim;
        self.pre_norm_s.forward(eng, enc, s, sc.s_norm, T, token_s);
        const pzl = self.attention.proj_z_lin.?;
        const can_reuse_z = emitted and eng.isMetalMppBf16() and pzl.w.kind == .bf16 and pzl.in_dim >= 32;
        if (eng.isCudaAmperePlusBf16()) {
            self.attention.forwardFromZAddExMode(eng, enc, sc.s_norm, z_half, s, T, sc, null, true);
        } else if (can_reuse_z) {
            self.attention.forwardFromZAddEx(eng, enc, sc.s_norm, z_half, s, T, sc, sc.z_2c_b);
        } else {
            // Safe fallback if v4/v5 chained path did not emit BF16 norm
            const ln = self.attention.proj_z_norm.?;
            eng.layerNormF16ToBf16(enc, z_half, ln.w, ln.b, sc.z_2c_b, T * T, pzl.in_dim, ln_eps);
            self.attention.forwardFromZAddEx(eng, enc, sc.s_norm, z_half, s, T, sc, sc.z_2c_b);
        }
        self.transition_s.forwardAdd(eng, enc, s, T, sc.s_norm, sc.s_trans_h1, sc.s_trans_h2);
        return can_reuse_z and next_block_ln != null;
    }
};

/// Reusable GPU workspace for Pairformer / MSA / Confidence pairformer passes.
pub const Scratch = struct {
    z_norm: metal.Buffer, // [T*T, token_z]
    z_2c_a: metal.Buffer, // [T*T, 2*token_z]
    z_2c_b: metal.Buffer, // [T*T, 2*token_z]
    z_tmp1: metal.Buffer, // [T*T, token_z]
    z_tmp2: metal.Buffer, // [T*T, token_z]
    tri_bias: metal.Buffer, // [T*T, tri_heads]
    tri_q: metal.Buffer, // [T*T, tri_hd]
    tri_k: metal.Buffer, // [T*T, tri_hd]
    tri_v: metal.Buffer, // [T*T, tri_hd]
    tri_g: metal.Buffer, // [T*T, tri_hd]
    tri_o: metal.Buffer, // [T*T, tri_hd]
    z_trans_h1: metal.Buffer, // [T*T, 4*token_z]
    z_trans_h2: metal.Buffer, // [T*T, 4*token_z]
    s_norm: metal.Buffer, // [T, token_s]
    s_bias: metal.Buffer, // [T*T, s_heads]
    s_q: metal.Buffer, // [T, token_s]
    s_k: metal.Buffer, // [T, token_s]
    s_v: metal.Buffer, // [T, token_s]
    s_g: metal.Buffer, // [T, token_s]
    s_o: metal.Buffer, // [T, token_s]
    s_trans_h1: metal.Buffer, // [T, 4*token_s]
    s_trans_h2: metal.Buffer, // [T, 4*token_s]

    pub fn init(eng: *gpu.Engine, T: u32, token_s: u32, token_z: u32, s_heads: u32, tri_heads: u32, tri_head_dim: u32) !Scratch {
        const TT: usize = @as(usize, T) * T;
        const tri_hd: usize = @as(usize, tri_heads) * tri_head_dim;
        return .{
            .z_norm = try eng.allocF32(TT * token_z),
            .z_2c_a = try eng.allocF32(TT * 2 * token_z),
            .z_2c_b = try eng.allocF32(TT * 2 * token_z),
            .z_tmp1 = try eng.allocF32(TT * token_z),
            .z_tmp2 = try eng.allocF32(TT * token_z),
            .tri_bias = try eng.allocF32(TT * tri_heads),
            .tri_q = try eng.allocF32(TT * tri_hd),
            .tri_k = try eng.allocF32(TT * tri_hd),
            .tri_v = try eng.allocF32(TT * tri_hd),
            .tri_g = try eng.allocF32(TT * tri_hd),
            .tri_o = try eng.allocF32(TT * tri_hd),
            .z_trans_h1 = try eng.allocF32(TT * 4 * token_z),
            .z_trans_h2 = try eng.allocF32(TT * 4 * token_z),
            .s_norm = try eng.allocF32(@as(usize, T) * token_s),
            .s_bias = try eng.allocF32(TT * s_heads),
            .s_q = try eng.allocF32(@as(usize, T) * token_s),
            .s_k = try eng.allocF32(@as(usize, T) * token_s),
            .s_v = try eng.allocF32(@as(usize, T) * token_s),
            .s_g = try eng.allocF32(@as(usize, T) * token_s),
            .s_o = try eng.allocF32(@as(usize, T) * token_s),
            .s_trans_h1 = try eng.allocF32(@as(usize, T) * 4 * token_s),
            .s_trans_h2 = try eng.allocF32(@as(usize, T) * 4 * token_s),
        };
    }

    pub fn deinit(self: *Scratch) void {
        self.z_norm.deinit();
        self.z_2c_a.deinit();
        self.z_2c_b.deinit();
        self.z_tmp1.deinit();
        self.z_tmp2.deinit();
        self.tri_bias.deinit();
        self.tri_q.deinit();
        self.tri_k.deinit();
        self.tri_v.deinit();
        self.tri_g.deinit();
        self.tri_o.deinit();
        self.z_trans_h1.deinit();
        self.z_trans_h2.deinit();
        self.s_norm.deinit();
        self.s_bias.deinit();
        self.s_q.deinit();
        self.s_k.deinit();
        self.s_v.deinit();
        self.s_g.deinit();
        self.s_o.deinit();
        self.s_trans_h1.deinit();
        self.s_trans_h2.deinit();
    }
};
