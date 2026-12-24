// Metal 4 TensorOps (mpp::tensor_ops::matmul2d) Neural Accelerator GEMMs,
// Batched TriMul, and FlashAttention-2 for zfold.
// Dynamically compiled at runtime with MTLLanguageVersion4_0 (0x40000); automatically
// falls back to MSL 3.1 simdgroup_8x8 kernels in ops.metal on older macOS/GPUs.

#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct GemmParams {
    uint M, N, K;
    uint has_bias; // bit0=bias, bit1=accumulate
};

template <typename InT, typename OutT, typename WT, int BM, int BN>
inline void mpp_gemm_nt_impl(
    device InT *X,
    device WT *W,
    device const float *bias,
    device OutT *Y,
    constant GemmParams &p,
    uint2 tg
) {
    constexpr auto desc = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false, // X is [M, K] row-major
        true,  // W is [N, K] row-major -> W^T is [K, N]
        false, // relaxed_precision = false
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tg.y) * BM;
    const int n0 = int(tg.x) * BN;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);

    // Metal tensor extents list inner (contiguous, stride-1) dimension first.
    auto tA = tensor<device InT, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device WT, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    const bool add_bias = (p.has_bias & 1u) != 0u;
    const bool accum = (p.has_bias & 2u) != 0u;
    const bool full_m = (m0 + BM <= M);
    const bool full_n = (n0 + BN <= N);

    if constexpr (sizeof(OutT) == 4) {
        if (!add_bias && !accum && full_m && full_n) {
            auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(N, M));
            auto mC = tC.slice(n0, m0);
            op.run(mA, mB, mC);
            return;
        }
    }

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto ids = cT.get_multidimensional_index(i);
            const int gn = n0 + int(ids[0]);
            const int gm = m0 + int(ids[1]);
            if (gm < M && gn < N) {
                float v = cT[i];
                if (add_bias) v += bias[gn];
                const ulong idx = (ulong)gm * (ulong)N + (ulong)gn;
                Y[idx] = OutT(accum ? (float(Y[idx]) + v) : v);
            }
        }
    }
}

kernel void mpp_gemm_f32_nt(
    device float *X [[buffer(0)]],
    device float *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<float, float, float, 64, 32>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_f32_64x64_nt(
    device float *X [[buffer(0)]],
    device float *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<float, float, float, 64, 64>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_bf16_nt(
    device float *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<float, float, bfloat, 64, 32>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_bf16_64x64_nt(
    device float *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<float, float, bfloat, 64, 64>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_bf16_x16_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<bfloat, float, bfloat, 64, 32>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_bf16_64x64_x16_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<bfloat, float, bfloat, 64, 64>(X, W, bias, Y, p, tg);
}

// ============================================================================
// Batched TriMul via Metal 4 TensorOps matmul2d
//   A, B: [chunk, T, T] planes (bfloat or float), O: [chunk, T, T] float
//   outgoing = 1 -> O_c = A_c @ B_c^T
//   outgoing = 0 -> O_c = A_c^T @ B_c
// ============================================================================

struct TriMulBatchedParams {
    uint T;
    uint outgoing;
};

template <typename T_IN, int BM, int BN, bool OUTGOING>
inline void mpp_tri_mul_batched_impl(
    device T_IN *A,
    device T_IN *B,
    device float *O,
    constant TriMulBatchedParams &p,
    uint3 tg
) {
    constexpr auto desc = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        !OUTGOING, // outgoing: A (false), incoming: A^T (true)
        OUTGOING,  // outgoing: B^T (true), incoming: B (false)
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int T = int(p.T);
    const ulong plane = (ulong)T * (ulong)T;
    device T_IN *Ac = A + (ulong)tg.z * plane;
    device T_IN *Bc = B + (ulong)tg.z * plane;
    device float *Oc = O + (ulong)tg.z * plane;

    const int m0 = int(tg.y) * BM;
    const int n0 = int(tg.x) * BN;

    auto tA = tensor<device T_IN, dextents<int32_t, 2>, tensor_inline>(Ac, dextents<int32_t, 2>(T, T));
    auto tB = tensor<device T_IN, dextents<int32_t, 2>, tensor_inline>(Bc, dextents<int32_t, 2>(T, T));
    // For transposed operand, slice origin matches logical (k=0, m0/n0) -> physical (m0/n0, 0).
    auto mA = OUTGOING ? tA.slice(0, m0) : tA.slice(m0, 0);
    auto mB = OUTGOING ? tB.slice(0, n0) : tB.slice(n0, 0);

    if (m0 + BM <= T && n0 + BN <= T) {
        auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(Oc, dextents<int32_t, 2>(T, T));
        auto mC = tC.slice(n0, m0);
        op.run(mA, mB, mC);
        return;
    }

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto ids = cT.get_multidimensional_index(i);
            const int gn = n0 + int(ids[0]);
            const int gm = m0 + int(ids[1]);
            if (gm < T && gn < T) Oc[(ulong)gm * (ulong)T + (ulong)gn] = cT[i];
        }
    }
}

kernel void mpp_tri_mul_batched_bf16_64x64(
    device bfloat *A [[buffer(0)]],
    device bfloat *B [[buffer(1)]],
    device float *O [[buffer(2)]],
    constant TriMulBatchedParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    if (p.outgoing != 0u)
        mpp_tri_mul_batched_impl<bfloat, 64, 64, true>(A, B, O, p, tg);
    else
        mpp_tri_mul_batched_impl<bfloat, 64, 64, false>(A, B, O, p, tg);
}

kernel void mpp_tri_mul_batched_bf16_64x32(
    device bfloat *A [[buffer(0)]],
    device bfloat *B [[buffer(1)]],
    device float *O [[buffer(2)]],
    constant TriMulBatchedParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    if (p.outgoing != 0u)
        mpp_tri_mul_batched_impl<bfloat, 64, 32, true>(A, B, O, p, tg);
    else
        mpp_tri_mul_batched_impl<bfloat, 64, 32, false>(A, B, O, p, tg);
}

kernel void mpp_tri_mul_batched_f32_64x32(
    device float *A [[buffer(0)]],
    device float *B [[buffer(1)]],
    device float *O [[buffer(2)]],
    constant TriMulBatchedParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    if (p.outgoing != 0u)
        mpp_tri_mul_batched_impl<float, 64, 32, true>(A, B, O, p, tg);
    else
        mpp_tri_mul_batched_impl<float, 64, 32, false>(A, B, O, p, tg);
}

// ============================================================================
// Metal 4 TensorOps FlashAttention-2 (BF16 TensorOps, FP32 accum, zfold layout)
//   Q, K, V, O: [L, H, D] float; mask_mode == 0 (global or block-local window).
// ============================================================================

struct SdpaParams {
    uint L;
    uint H_q;
    uint H_kv;
    uint D;
    float scale;
    uint mask_mode;
    uint n_queries;
    uint n_keys;
};

template <int D, int BN>
inline void mpp_sdpa_flash_bf16_impl(
    device const float *Q,
    device const float *K,
    device const float *V,
    device float *O,
    constant SdpaParams &p,
    threadgroup bfloat *Q_tg,
    threadgroup bfloat *KV_tg,
    threadgroup float *Ss,
    threadgroup float *row_m,
    threadgroup float *row_l,
    threadgroup float *row_alpha,
    uint2 tg,
    uint tid,
    uint sg,
    uint lane
) {
    constexpr int BM = 32;
    constexpr uint D4 = uint(D) / 4u;
    threadgroup bfloat *Ps = reinterpret_cast<threadgroup bfloat *>(Ss);

    const uint q0 = tg.x * uint(BM);
    const uint hq = tg.y;
    if (q0 >= p.L || hq >= p.H_q) return;

    const uint hkv = hq / (p.H_q / p.H_kv);
    const ulong q_stride = (ulong)p.H_q * uint(D);
    const ulong kv_stride = (ulong)p.H_kv * uint(D);
    const ulong q_head_off = (ulong)hq * uint(D);
    const ulong kv_head_off = (ulong)hkv * uint(D);

    uint k_lo = 0u;
    uint k_hi = p.L;
    if (p.n_queries > 0u) {
        // Common block-local key range covering all queries [q0, min(q0+BM, L)).
        const uint q_last = min(p.L - 1u, q0 + uint(BM) - 1u);
        const int bs_lo = int((q0 / p.n_queries) * p.n_queries);
        const int bs_hi = int((q_last / p.n_queries) * p.n_queries);
        const int off_lo = int((p.n_keys - p.n_queries) / 2u);
        const int off_hi = int((p.n_queries + p.n_keys) / 2u);
        k_lo = uint(max(0, bs_lo - off_lo));
        k_hi = uint(min(int(p.L), bs_hi + off_hi));
    }

    for (uint idx = tid; idx < uint(BM) * D4; idx += 128u) {
        const uint r = idx / D4;
        const uint d4 = idx % D4;
        const uint gq = q0 + r;
        threadgroup bfloat *dst = Q_tg + r * uint(D) + d4 * 4u;
        if (gq < p.L) {
            const float4 qv = *((device const float4 *)(Q + (ulong)gq * q_stride + q_head_off + d4 * 4u));
            dst[0] = bfloat(qv.x * p.scale);
            dst[1] = bfloat(qv.y * p.scale);
            dst[2] = bfloat(qv.z * p.scale);
            dst[3] = bfloat(qv.w * p.scale);
        } else {
            dst[0] = bfloat(0.0f);
            dst[1] = bfloat(0.0f);
            dst[2] = bfloat(0.0f);
            dst[3] = bfloat(0.0f);
        }
    }
    if (tid < uint(BM)) {
        row_m[tid] = -INFINITY;
        row_l[tid] = 0.0f;
        row_alpha[tid] = 0.0f;
    }

    constexpr auto qk_desc = matmul2d_descriptor(BM, BN, D, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto pv_desc = matmul2d_descriptor(BM, D, BN, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    auto tQ = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(Q_tg, dextents<int32_t, 2>(D, BM));
    auto tK = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(KV_tg, dextents<int32_t, 2>(D, BN));
    auto tS = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(Ss, dextents<int32_t, 2>(BN, BM));
    auto tP = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(Ps, dextents<int32_t, 2>(BN, BM));
    auto tV = tensor<threadgroup bfloat, dextents<int32_t, 2>, tensor_inline>(KV_tg, dextents<int32_t, 2>(D, BN));

    auto oT = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) oT[i] = 0.0f;
    }

    for (uint k0 = k_lo; k0 < k_hi; k0 += uint(BN)) {
        for (uint idx = tid; idx < uint(BN) * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup bfloat *dst = KV_tg + r * uint(D) + d4 * 4u;
            if (gk < k_hi) {
                const float4 kv = *((device const float4 *)(K + (ulong)gk * kv_stride + kv_head_off + d4 * 4u));
                dst[0] = bfloat(kv.x);
                dst[1] = bfloat(kv.y);
                dst[2] = bfloat(kv.z);
                dst[3] = bfloat(kv.w);
            } else {
                dst[0] = bfloat(0.0f);
                dst[1] = bfloat(0.0f);
                dst[2] = bfloat(0.0f);
                dst[3] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        qk_op.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if constexpr (BN == 64) {
            const uint gk0 = k0 + lane;
            const uint gk1 = k0 + 32u + lane;
            float p0_buf[8];
            float p1_buf[8];
            #pragma clang loop unroll(full)
            for (uint r_loc = 0; r_loc < 8u; ++r_loc) {
                const uint r = sg * 8u + r_loc;
                const uint gq = q0 + r;
                uint rk_lo = k_lo;
                uint rk_hi = k_hi;
                if (p.n_queries > 0u && gq < p.L) {
                    const int bs = int((gq / p.n_queries) * p.n_queries);
                    const int off_lo = int((p.n_keys - p.n_queries) / 2u);
                    const int off_hi = int((p.n_queries + p.n_keys) / 2u);
                    rk_lo = uint(max(0, bs - off_lo));
                    rk_hi = uint(min(int(p.L), bs + off_hi));
                }
                const bool v0 = (gk0 >= rk_lo && gk0 < rk_hi);
                const bool v1 = (gk1 >= rk_lo && gk1 < rk_hi);
                const float s0 = v0 ? Ss[r * 64u + lane] : -INFINITY;
                const float s1 = v1 ? Ss[r * 64u + 32u + lane] : -INFINITY;
                const float m_blk = simd_max(max(s0, s1));
                const float m_cur = row_m[r];
                const float m_new = max(m_cur, m_blk);
                const bool valid = (m_new > -INFINITY);
                const float alpha = (valid && m_cur > -INFINITY) ? exp(m_cur - m_new) : 0.0f;
                const float p0 = (valid && v0) ? exp(s0 - m_new) : 0.0f;
                const float p1 = (valid && v1) ? exp(s1 - m_new) : 0.0f;
                const float l_blk = simd_sum(p0 + p1);
                p0_buf[r_loc] = p0;
                p1_buf[r_loc] = p1;
                if (lane == 0u) {
                    row_m[r] = m_new;
                    row_l[r] = row_l[r] * alpha + l_blk;
                    row_alpha[r] = alpha;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r_loc = 0; r_loc < 8u; ++r_loc) {
                const uint r = sg * 8u + r_loc;
                Ps[r * 64u + lane] = bfloat(p0_buf[r_loc]);
                Ps[r * 64u + 32u + lane] = bfloat(p1_buf[r_loc]);
            }
        } else {
            const uint gk = k0 + lane;
            float p_buf[8];
            #pragma clang loop unroll(full)
            for (uint r_loc = 0; r_loc < 8u; ++r_loc) {
                const uint r = sg * 8u + r_loc;
                const uint gq = q0 + r;
                uint rk_lo = k_lo;
                uint rk_hi = k_hi;
                if (p.n_queries > 0u && gq < p.L) {
                    const int bs = int((gq / p.n_queries) * p.n_queries);
                    const int off_lo = int((p.n_keys - p.n_queries) / 2u);
                    const int off_hi = int((p.n_queries + p.n_keys) / 2u);
                    rk_lo = uint(max(0, bs - off_lo));
                    rk_hi = uint(min(int(p.L), bs + off_hi));
                }
                const bool kv_ok = (gk >= rk_lo && gk < rk_hi);
                const float s = kv_ok ? Ss[r * uint(BN) + lane] : -INFINITY;
                const float m_blk = simd_max(s);
                const float m_cur = row_m[r];
                const float m_new = max(m_cur, m_blk);
                const bool valid = (m_new > -INFINITY);
                const float alpha = (valid && m_cur > -INFINITY) ? exp(m_cur - m_new) : 0.0f;
                const float pv = (valid && kv_ok) ? exp(s - m_new) : 0.0f;
                const float l_blk = simd_sum(pv);
                p_buf[r_loc] = pv;
                if (lane == 0u) {
                    row_m[r] = m_new;
                    row_l[r] = row_l[r] * alpha + l_blk;
                    row_alpha[r] = alpha;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint r_loc = 0; r_loc < 8u; ++r_loc) {
                const uint r = sg * 8u + r_loc;
                Ps[r * uint(BN) + lane] = bfloat(p_buf[r_loc]);
            }
        }

        for (uint idx = tid; idx < uint(BN) * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup bfloat *dst = KV_tg + r * uint(D) + d4 * 4u;
            if (gk < k_hi) {
                const float4 vv = *((device const float4 *)(V + (ulong)gk * kv_stride + kv_head_off + d4 * 4u));
                dst[0] = bfloat(vv.x);
                dst[1] = bfloat(vv.y);
                dst[2] = bfloat(vv.z);
                dst[3] = bfloat(vv.w);
            } else {
                dst[0] = bfloat(0.0f);
                dst[1] = bfloat(0.0f);
                dst[2] = bfloat(0.0f);
                dst[3] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > k_lo) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
                if (oT.is_valid_element(i)) {
                    auto ids = oT.get_multidimensional_index(i);
                    oT[i] *= row_alpha[int(ids[1])];
                }
            }
        }
        pv_op.run(tP, tV, oT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto ids = oT.get_multidimensional_index(i);
            const uint r = uint(ids[1]);
            const uint d = uint(ids[0]);
            const uint gq = q0 + r;
            if (gq < p.L) {
                const float l = row_l[r];
                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                O[(ulong)gq * q_stride + q_head_off + d] = oT[i] * inv_l;
            }
        }
    }
}

#define DEFINE_MPP_SDPA(NAME, DIM, BN_VAL) \
kernel void NAME( \
    device const float *Q [[buffer(0)]], \
    device const float *K [[buffer(1)]], \
    device const float *V [[buffer(2)]], \
    device float *O [[buffer(3)]], \
    constant SdpaParams &p [[buffer(4)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup bfloat Q_tg[32 * (DIM)]; \
    threadgroup bfloat KV_tg[(BN_VAL) * (DIM)]; \
    threadgroup float Ss[32 * (BN_VAL)]; \
    threadgroup float rm[32], rl[32], ra[32]; \
    mpp_sdpa_flash_bf16_impl<DIM, BN_VAL>(Q, K, V, O, p, Q_tg, KV_tg, Ss, rm, rl, ra, tg, tid, sg, lane); \
}

DEFINE_MPP_SDPA(mpp_sdpa_flash_bf16_d64, 64, 64)
DEFINE_MPP_SDPA(mpp_sdpa_flash_bf16_d128, 128, 32)
