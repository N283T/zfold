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

    if constexpr (sizeof(OutT) == 2) {
        if (!add_bias && !accum) {
            auto cb = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
                if (cT.is_valid_element(i)) cb[i] = bfloat(cT[i]);
            }
            auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Y, dextents<int32_t, 2>(N, M));
            auto mC = tC.slice(n0, m0);
            cb.store(mC);
            return;
        }
    }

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

// ============================================================================
// 64x128 MPP GEMMs (halve X traffic for tall-skinny Pairformer layers)
// ============================================================================

kernel void mpp_gemm_bf16_64x128_x16_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<bfloat, float, bfloat, 64, 128>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_f32_64x128_nt(
    device float *X [[buffer(0)]],
    device float *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<float, float, float, 64, 128>(X, W, bias, Y, p, tg);
}

// ============================================================================
// Metal 4 TensorOps MPP BF16 TriAttn (BM=32, BN=64, D=32 / D=64)
//   Exact same buffers/params as ops.metal:tri_attn.
//   Fuses bias B, optional pair_mask, online softmax, and sigmoid(G) gate!
// ============================================================================

struct TriAttnParams {
    uint T;
    uint H;
    uint D;
    float scale;
    uint starting;
    uint has_mask;
};

inline float mpp_sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

template <int D, int BN>
inline void mpp_tri_attn_bf16_impl(
    device const float *Q,
    device const float *K,
    device const float *V,
    device const float *G,
    device const float *B,
    device float *O,
    constant TriAttnParams &p,
    device const float *pair_mask,
    threadgroup bfloat *Q_tg,
    threadgroup bfloat *KV_tg,
    threadgroup float *Ss,
    threadgroup float *row_m,
    threadgroup float *row_l,
    threadgroup float *row_alpha,
    uint3 tg,
    uint tid,
    uint sg,
    uint lane
) {
    constexpr int BM = 32;
    constexpr uint D4 = uint(D) / 4u;
    threadgroup bfloat *Ps = reinterpret_cast<threadgroup bfloat *>(Ss);

    const uint q0 = tg.x * uint(BM);
    const uint fixed_pos = tg.y;
    const uint h = tg.z;
    if (q0 >= p.T || fixed_pos >= p.T || h >= p.H) return;

    const ulong hd = (ulong)p.H * uint(D);
    const ulong h_off = (ulong)h * uint(D);
    const bool starting = (p.starting != 0u);

    // Stage Q[BM, D] (pre-scaled by p.scale) -> Q_tg
    for (uint idx = tid; idx < uint(BM) * D4; idx += 128u) {
        const uint r = idx / D4;
        const uint d4 = idx % D4;
        const uint qp = q0 + r;
        threadgroup bfloat *dst = Q_tg + r * uint(D) + d4 * 4u;
        if (qp < p.T) {
            const uint qi = starting ? fixed_pos : qp;
            const uint qj = starting ? qp : fixed_pos;
            const float4 qv = *((device const float4 *)(Q + ((ulong)qi * p.T + qj) * hd + h_off + d4 * 4u));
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

    for (uint k0 = 0u; k0 < p.T; k0 += uint(BN)) {
        // 1. Load K[BN, D] -> KV_tg
        for (uint idx = tid; idx < uint(BN) * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup bfloat *dst = KV_tg + r * uint(D) + d4 * 4u;
            if (gk < p.T) {
                const ulong kv_base = starting
                    ? (((ulong)fixed_pos * p.T + gk) * hd + h_off)
                    : (((ulong)gk * p.T + fixed_pos) * hd + h_off);
                const float4 kv = *((device const float4 *)(K + kv_base + d4 * 4u));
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

        // 2. S = Q @ K^T -> Ss
        qk_op.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax with B bias & optional pair_mask
        const uint gk0 = k0 + lane;
        const uint gk1 = k0 + 32u + lane;
        const bool v0 = (gk0 < p.T);
        const bool v1 = (gk1 < p.T);
        const float m_bias0 = (p.has_mask != 0u && v0)
            ? ((pair_mask[starting ? ((ulong)fixed_pos * p.T + gk0) : ((ulong)gk0 * p.T + fixed_pos)] - 1.0f) * 1e9f)
            : 0.0f;
        const float m_bias1 = (p.has_mask != 0u && v1)
            ? ((pair_mask[starting ? ((ulong)fixed_pos * p.T + gk1) : ((ulong)gk1 * p.T + fixed_pos)] - 1.0f) * 1e9f)
            : 0.0f;

        float p0_buf[8];
        float p1_buf[8];
        #pragma clang loop unroll(full)
        for (uint r_loc = 0u; r_loc < 8u; ++r_loc) {
            const uint r = sg * 8u + r_loc;
            const uint qp = q0 + r;
            float s0 = -INFINITY;
            float s1 = -INFINITY;
            if (qp < p.T) {
                if (v0) {
                    const ulong b0 = starting ? (((ulong)qp * p.T + gk0) * p.H + h) : (((ulong)gk0 * p.T + qp) * p.H + h);
                    s0 = Ss[r * 64u + lane] + B[b0] + m_bias0;
                }
                if (v1) {
                    const ulong b1 = starting ? (((ulong)qp * p.T + gk1) * p.H + h) : (((ulong)gk1 * p.T + qp) * p.H + h);
                    s1 = Ss[r * 64u + 32u + lane] + B[b1] + m_bias1;
                }
            }
            const float m_blk = simd_max(max(s0, s1));
            const float m_cur = row_m[r];
            const float m_new = max(m_cur, m_blk);
            const bool valid = (m_new > -INFINITY);
            const float alpha = (valid && m_cur > -INFINITY) ? exp(m_cur - m_new) : 0.0f;
            const float p0 = (valid && v0 && s0 > -INFINITY) ? exp(s0 - m_new) : 0.0f;
            const float p1 = (valid && v1 && s1 > -INFINITY) ? exp(s1 - m_new) : 0.0f;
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
        for (uint r_loc = 0u; r_loc < 8u; ++r_loc) {
            const uint r = sg * 8u + r_loc;
            Ps[r * 64u + lane] = bfloat(p0_buf[r_loc]);
            Ps[r * 64u + 32u + lane] = bfloat(p1_buf[r_loc]);
        }

        // 4. Load V[BN, D] -> KV_tg
        for (uint idx = tid; idx < uint(BN) * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup bfloat *dst = KV_tg + r * uint(D) + d4 * 4u;
            if (gk < p.T) {
                const ulong kv_base = starting
                    ? (((ulong)fixed_pos * p.T + gk) * hd + h_off)
                    : (((ulong)gk * p.T + fixed_pos) * hd + h_off);
                const float4 vv = *((device const float4 *)(V + kv_base + d4 * 4u));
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

        // 5. Register-only rescale + O += P @ V
        if (k0 > 0u) {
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

    // 6. Store O = sigmoid(G) * (oT / l)
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto ids = oT.get_multidimensional_index(i);
            const uint r = uint(ids[1]);
            const uint d = uint(ids[0]);
            const uint qp = q0 + r;
            if (qp < p.T) {
                const uint qi = starting ? fixed_pos : qp;
                const uint qj = starting ? qp : fixed_pos;
                const ulong q_base = ((ulong)qi * p.T + qj) * hd + h_off + d;
                const float l = row_l[r];
                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                O[q_base] = mpp_sigmoid_f(G[q_base]) * (oT[i] * inv_l);
            }
        }
    }
}

#define DEFINE_MPP_TRI_ATTN(NAME, DIM) \
kernel void NAME( \
    device const float *Q [[buffer(0)]], \
    device const float *K [[buffer(1)]], \
    device const float *V [[buffer(2)]], \
    device const float *G [[buffer(3)]], \
    device const float *B [[buffer(4)]], \
    device float *O [[buffer(5)]], \
    constant TriAttnParams &p [[buffer(6)]], \
    device const float *pair_mask [[buffer(7)]], \
    uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup bfloat Q_tg[32 * (DIM)]; \
    threadgroup bfloat KV_tg[64 * (DIM)]; \
    threadgroup float Ss[32 * 64]; \
    threadgroup float rm[32], rl[32], ra[32]; \
    mpp_tri_attn_bf16_impl<DIM, 64>(Q, K, V, G, B, O, p, pair_mask, Q_tg, KV_tg, Ss, rm, rl, ra, tg, tid, sg, lane); \
}

DEFINE_MPP_TRI_ATTN(mpp_tri_attn_bf16_d32, 32)
DEFINE_MPP_TRI_ATTN(mpp_tri_attn_bf16_d64, 64)

// ============================================================================
// Metal 4 TensorOps MPP BF16 sdpa_pair_bias_gated (BM=32, BN=64, D=32 / D=64)
//   Exact same buffers/params as ops.metal:sdpa_pair_bias_gated.
// ============================================================================

struct SdpaBiasGatedParams {
    uint T;
    uint H;
    uint D;
    float scale;
    uint bias_stride;
    uint bias_off;
};

template <int D, int BN>
inline void mpp_sdpa_pair_bias_gated_bf16_impl(
    device const float *Q,
    device const float *K,
    device const float *V,
    device const float *G,
    device const float *bias,
    device float *O,
    constant SdpaBiasGatedParams &p,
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
    const uint h = tg.y;
    if (q0 >= p.T || h >= p.H) return;

    const ulong hd = (ulong)p.H * uint(D);
    const ulong h_off = (ulong)h * uint(D);

    for (uint idx = tid; idx < uint(BM) * D4; idx += 128u) {
        const uint r = idx / D4;
        const uint d4 = idx % D4;
        const uint qi = q0 + r;
        threadgroup bfloat *dst = Q_tg + r * uint(D) + d4 * 4u;
        if (qi < p.T) {
            const float4 qv = *((device const float4 *)(Q + (ulong)qi * hd + h_off + d4 * 4u));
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

    for (uint k0 = 0u; k0 < p.T; k0 += uint(BN)) {
        for (uint idx = tid; idx < uint(BN) * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup bfloat *dst = KV_tg + r * uint(D) + d4 * 4u;
            if (gk < p.T) {
                const float4 kv = *((device const float4 *)(K + (ulong)gk * hd + h_off + d4 * 4u));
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

        const uint gk0 = k0 + lane;
        const uint gk1 = k0 + 32u + lane;
        const bool v0 = (gk0 < p.T);
        const bool v1 = (gk1 < p.T);
        float p0_buf[8];
        float p1_buf[8];
        #pragma clang loop unroll(full)
        for (uint r_loc = 0u; r_loc < 8u; ++r_loc) {
            const uint r = sg * 8u + r_loc;
            const uint qi = q0 + r;
            float s0 = -INFINITY;
            float s1 = -INFINITY;
            if (qi < p.T) {
                if (v0) s0 = Ss[r * 64u + lane] + bias[((ulong)qi * p.T + gk0) * p.bias_stride + p.bias_off + h];
                if (v1) s1 = Ss[r * 64u + 32u + lane] + bias[((ulong)qi * p.T + gk1) * p.bias_stride + p.bias_off + h];
            }
            const float m_blk = simd_max(max(s0, s1));
            const float m_cur = row_m[r];
            const float m_new = max(m_cur, m_blk);
            const bool valid = (m_new > -INFINITY);
            const float alpha = (valid && m_cur > -INFINITY) ? exp(m_cur - m_new) : 0.0f;
            const float p0 = (valid && v0 && s0 > -INFINITY) ? exp(s0 - m_new) : 0.0f;
            const float p1 = (valid && v1 && s1 > -INFINITY) ? exp(s1 - m_new) : 0.0f;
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
        for (uint r_loc = 0u; r_loc < 8u; ++r_loc) {
            const uint r = sg * 8u + r_loc;
            Ps[r * 64u + lane] = bfloat(p0_buf[r_loc]);
            Ps[r * 64u + 32u + lane] = bfloat(p1_buf[r_loc]);
        }

        for (uint idx = tid; idx < uint(BN) * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup bfloat *dst = KV_tg + r * uint(D) + d4 * 4u;
            if (gk < p.T) {
                const float4 vv = *((device const float4 *)(V + (ulong)gk * hd + h_off + d4 * 4u));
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

        if (k0 > 0u) {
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
            const uint qi = q0 + r;
            if (qi < p.T) {
                const ulong q_base = (ulong)qi * hd + h_off + d;
                const float l = row_l[r];
                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                O[q_base] = mpp_sigmoid_f(G[q_base]) * (oT[i] * inv_l);
            }
        }
    }
}

#define DEFINE_MPP_SDPA_PBG(NAME, DIM) \
kernel void NAME( \
    device const float *Q [[buffer(0)]], \
    device const float *K [[buffer(1)]], \
    device const float *V [[buffer(2)]], \
    device const float *G [[buffer(3)]], \
    device const float *bias [[buffer(4)]], \
    device float *O [[buffer(5)]], \
    constant SdpaBiasGatedParams &p [[buffer(6)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup bfloat Q_tg[32 * (DIM)]; \
    threadgroup bfloat KV_tg[64 * (DIM)]; \
    threadgroup float Ss[32 * 64]; \
    threadgroup float rm[32], rl[32], ra[32]; \
    mpp_sdpa_pair_bias_gated_bf16_impl<DIM, 64>(Q, K, V, G, bias, O, p, Q_tg, KV_tg, Ss, rm, rl, ra, tg, tid, sg, lane); \
}

DEFINE_MPP_SDPA_PBG(mpp_sdpa_pair_bias_gated_bf16_d32, 32)
DEFINE_MPP_SDPA_PBG(mpp_sdpa_pair_bias_gated_bf16_d64, 64)

// ============================================================================
// BF16-Output MPP GEMMs (bfloat x bfloat -> bfloat) for end-to-end BF16 Pairformer
// ============================================================================

kernel void mpp_gemm_bf16_x16_y16_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device bfloat *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<bfloat, bfloat, bfloat, 64, 32>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_bf16_64x64_x16_y16_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device bfloat *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<bfloat, bfloat, bfloat, 64, 64>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_bf16_64x128_x16_y16_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device bfloat *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<bfloat, bfloat, bfloat, 64, 128>(X, W, bias, Y, p, tg);
}

// ============================================================================
// Fused BF16-in / BF16-out QKVG TriAttn (BM=32/64, BN=64, D=32/64)
//   qkvg: [T, T, 4*H*D] bfloat (Q=0, K=H*D, V=2*H*D, G=3*H*D)
//   B:    [T, T, H] float
//   O:    [T, T, H*D] bfloat
// ============================================================================

template <int BM, int D, int BN>
inline void mpp_tri_attn_qkvg_bf16_impl(
    device const bfloat *qkvg,
    device const float *B,
    device bfloat *O,
    constant TriAttnParams &p,
    device const float *pair_mask,
    threadgroup bfloat *Q_tg,
    threadgroup bfloat *KV_tg,
    threadgroup float *Ss,
    threadgroup float *row_m,
    threadgroup float *row_l,
    threadgroup float *row_alpha,
    uint3 tg,
    uint tid,
    uint sg,
    uint lane
) {
    constexpr uint D4 = uint(D) / 4u;
    constexpr uint ROWS_PER_SG = uint(BM) / 4u;
    threadgroup bfloat *Ps = reinterpret_cast<threadgroup bfloat *>(Ss);

    const uint q0 = tg.x * uint(BM);
    const uint fixed_pos = tg.y;
    const uint h = tg.z;
    if (q0 >= p.T || fixed_pos >= p.T || h >= p.H) return;

    const ulong hd = (ulong)p.H * uint(D);
    const ulong qkvg_stride = 4ul * hd;
    const ulong h_off = (ulong)h * uint(D);
    const ulong k_off = hd + h_off;
    const ulong v_off = 2ul * hd + h_off;
    const ulong g_off = 3ul * hd + h_off;
    const bool starting = (p.starting != 0u);

    // Stage Q[BM, D] (pre-scaled by p.scale) -> Q_tg using direct bfloat4 loads
    for (uint idx = tid; idx < uint(BM) * D4; idx += 128u) {
        const uint r = idx / D4;
        const uint d4 = idx % D4;
        const uint qp = q0 + r;
        threadgroup bfloat *dst = Q_tg + r * uint(D) + d4 * 4u;
        if (qp < p.T) {
            const uint qi = starting ? fixed_pos : qp;
            const uint qj = starting ? qp : fixed_pos;
            const bfloat4 qv = *((device const bfloat4 *)(qkvg + ((ulong)qi * p.T + qj) * qkvg_stride + h_off + d4 * 4u));
            dst[0] = bfloat(float(qv.x) * p.scale);
            dst[1] = bfloat(float(qv.y) * p.scale);
            dst[2] = bfloat(float(qv.z) * p.scale);
            dst[3] = bfloat(float(qv.w) * p.scale);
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

    for (uint k0 = 0u; k0 < p.T; k0 += uint(BN)) {
        // 1. Load K[BN, D] -> KV_tg (direct bfloat4)
        for (uint idx = tid; idx < uint(BN) * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup bfloat *dst = KV_tg + r * uint(D) + d4 * 4u;
            if (gk < p.T) {
                const ulong kv_base = starting
                    ? (((ulong)fixed_pos * p.T + gk) * qkvg_stride + k_off)
                    : (((ulong)gk * p.T + fixed_pos) * qkvg_stride + k_off);
                const bfloat4 kv = *((device const bfloat4 *)(qkvg + kv_base + d4 * 4u));
                dst[0] = kv.x;
                dst[1] = kv.y;
                dst[2] = kv.z;
                dst[3] = kv.w;
            } else {
                dst[0] = bfloat(0.0f);
                dst[1] = bfloat(0.0f);
                dst[2] = bfloat(0.0f);
                dst[3] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. S = Q @ K^T -> Ss
        qk_op.run(tQ, tK, tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax with B bias & optional pair_mask
        const uint gk0 = k0 + lane;
        const uint gk1 = k0 + 32u + lane;
        const bool v0 = (gk0 < p.T);
        const bool v1 = (gk1 < p.T);
        const float m_bias0 = (p.has_mask != 0u && v0)
            ? ((pair_mask[starting ? ((ulong)fixed_pos * p.T + gk0) : ((ulong)gk0 * p.T + fixed_pos)] - 1.0f) * 1e9f)
            : 0.0f;
        const float m_bias1 = (p.has_mask != 0u && v1)
            ? ((pair_mask[starting ? ((ulong)fixed_pos * p.T + gk1) : ((ulong)gk1 * p.T + fixed_pos)] - 1.0f) * 1e9f)
            : 0.0f;

        float p0_buf[ROWS_PER_SG];
        float p1_buf[ROWS_PER_SG];
        #pragma clang loop unroll(full)
        for (uint r_loc = 0u; r_loc < ROWS_PER_SG; ++r_loc) {
            const uint r = sg * ROWS_PER_SG + r_loc;
            const uint qp = q0 + r;
            float s0 = -INFINITY;
            float s1 = -INFINITY;
            if (qp < p.T) {
                if (v0) {
                    const ulong b0 = starting ? (((ulong)qp * p.T + gk0) * p.H + h) : (((ulong)gk0 * p.T + qp) * p.H + h);
                    s0 = Ss[r * 64u + lane] + B[b0] + m_bias0;
                }
                if (v1) {
                    const ulong b1 = starting ? (((ulong)qp * p.T + gk1) * p.H + h) : (((ulong)gk1 * p.T + qp) * p.H + h);
                    s1 = Ss[r * 64u + 32u + lane] + B[b1] + m_bias1;
                }
            }
            const float m_blk = simd_max(max(s0, s1));
            const float m_cur = row_m[r];
            const float m_new = max(m_cur, m_blk);
            const bool valid = (m_new > -INFINITY);
            const float alpha = (valid && m_cur > -INFINITY) ? exp(m_cur - m_new) : 0.0f;
            const float p0 = (valid && v0 && s0 > -INFINITY) ? exp(s0 - m_new) : 0.0f;
            const float p1 = (valid && v1 && s1 > -INFINITY) ? exp(s1 - m_new) : 0.0f;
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
        for (uint r_loc = 0u; r_loc < ROWS_PER_SG; ++r_loc) {
            const uint r = sg * ROWS_PER_SG + r_loc;
            Ps[r * 64u + lane] = bfloat(p0_buf[r_loc]);
            Ps[r * 64u + 32u + lane] = bfloat(p1_buf[r_loc]);
        }

        // 4. Load V[BN, D] -> KV_tg (direct bfloat4)
        for (uint idx = tid; idx < uint(BN) * D4; idx += 128u) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup bfloat *dst = KV_tg + r * uint(D) + d4 * 4u;
            if (gk < p.T) {
                const ulong kv_base = starting
                    ? (((ulong)fixed_pos * p.T + gk) * qkvg_stride + v_off)
                    : (((ulong)gk * p.T + fixed_pos) * qkvg_stride + v_off);
                const bfloat4 vv = *((device const bfloat4 *)(qkvg + kv_base + d4 * 4u));
                dst[0] = vv.x;
                dst[1] = vv.y;
                dst[2] = vv.z;
                dst[3] = vv.w;
            } else {
                dst[0] = bfloat(0.0f);
                dst[1] = bfloat(0.0f);
                dst[2] = bfloat(0.0f);
                dst[3] = bfloat(0.0f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Register-only rescale + O += P @ V
        if (k0 > 0u) {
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

    // 6. Store O = bfloat(sigmoid(G) * (oT / l))
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < oT.get_capacity(); ++i) {
        if (oT.is_valid_element(i)) {
            auto ids = oT.get_multidimensional_index(i);
            const uint r = uint(ids[1]);
            const uint d = uint(ids[0]);
            const uint qp = q0 + r;
            if (qp < p.T) {
                const uint qi = starting ? fixed_pos : qp;
                const uint qj = starting ? qp : fixed_pos;
                const ulong q_pair = (ulong)qi * p.T + qj;
                const float l = row_l[r];
                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                const float gval = float(qkvg[q_pair * qkvg_stride + g_off + d]);
                O[q_pair * hd + h_off + d] = bfloat(mpp_sigmoid_f(gval) * (oT[i] * inv_l));
            }
        }
    }
}

#define DEFINE_MPP_TRI_ATTN_QKVG(NAME, BM_VAL, DIM) \
kernel void NAME( \
    device const bfloat *qkvg [[buffer(0)]], \
    device const float *B [[buffer(1)]], \
    device bfloat *O [[buffer(2)]], \
    constant TriAttnParams &p [[buffer(3)]], \
    device const float *pair_mask [[buffer(4)]], \
    uint3 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup bfloat Q_tg[(BM_VAL) * (DIM)]; \
    threadgroup bfloat KV_tg[64 * (DIM)]; \
    threadgroup float Ss[(BM_VAL) * 64]; \
    threadgroup float rm[(BM_VAL)], rl[(BM_VAL)], ra[(BM_VAL)]; \
    mpp_tri_attn_qkvg_bf16_impl<BM_VAL, DIM, 64>(qkvg, B, O, p, pair_mask, Q_tg, KV_tg, Ss, rm, rl, ra, tg, tid, sg, lane); \
}

DEFINE_MPP_TRI_ATTN_QKVG(mpp_tri_attn_qkvg_bf16_d32, 32, 32)
DEFINE_MPP_TRI_ATTN_QKVG(mpp_tri_attn_qkvg_bf16_d32_bm64, 64, 32)
DEFINE_MPP_TRI_ATTN_QKVG(mpp_tri_attn_qkvg_bf16_d64, 32, 64)

// ============================================================================
// Metal 4 TensorOps v4:
//   - 32x256 BF16->BF16 GEMM
//   - Zero-SMEM Register-Only FlashAttention TriAttn (execution_simdgroup)
//   - BF16-Output Batched TriMul (64x128 / 64x64 with hardware tensor store)
//   - Fused Register SwiGLU GEMM (32x256 / 64x128)
//   - Fused Register TriMul Gate GEMM (64x128, quartered weight -> [C, M])
//   - Fused Dual-GEMM TriMul Out + Residual Add + Emitted Next LN (128ch)
//   - Fused Residual-Accum GEMM + 1 or 2 Emitted Next LNs (128ch)
// ============================================================================

kernel void mpp_gemm_bf16_32x256_x16_y16_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device bfloat *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<bfloat, bfloat, bfloat, 32, 256>(X, W, bias, Y, p, tg);
}

// ---- Zero-SMEM Register-Only TriAttn (v3) ----

struct TriAttnV3Params {
    uint T;
    uint H;
    uint D;
    uint bias_stride;
    float scale_log2e;
    uint starting;
    uint has_mask;
};

template <int D, int QS, int KT, bool NT>
inline void mpp_tri_attn_v3_bf16_impl(
    device const bfloat *qkvg,
    device const bfloat *B,
    device bfloat *O_dev,
    constant TriAttnV3Params &p,
    device const float *pair_mask,
    uint3 tg,
    uint sg
) {
    const int b = int(tg.y);
    const int h = int(tg.z);
    const int n = int(p.T);
    const int qa = int(tg.x) * 4 * QS + int(sg) * QS;
    if (qa >= n || b >= n || h >= int(p.H)) return;

    const ulong hd = (ulong)p.H * uint(D);
    const ulong qkvg_stride = 4ul * hd;
    const bool starting = (p.starting != 0u);
    const int32_t pos_stride = starting ? int32_t(qkvg_stride) : int32_t((ulong)n * qkvg_stride);
    const ulong row_base_elem = starting ? ((ulong)b * (ulong)n * qkvg_stride) : ((ulong)b * qkvg_stride);
    device bfloat *base = const_cast<device bfloat *>(qkvg) + row_base_elem + (ulong)h * uint(D);

    typedef dextents<int32_t, 2> E2;
    tensor<device bfloat, E2, tensor_inline> tQ(base, E2(D, n), array<int32_t, 2>{1, pos_stride});
    tensor<device bfloat, E2, tensor_inline> tK(base + hd, E2(D, n), array<int32_t, 2>{1, pos_stride});
    tensor<device bfloat, E2, tensor_inline> tV(base + 2ul * hd, E2(D, n), array<int32_t, 2>{1, pos_stride});
    tensor<device bfloat, E2, tensor_inline> tB(
        const_cast<device bfloat *>(B) + (ulong)h * (ulong)n * (ulong)p.bias_stride,
        E2(NT ? int(p.bias_stride) : n, n),
        array<int32_t, 2>{1, int32_t(p.bias_stride)}
    );

    constexpr auto dS = matmul2d_descriptor(QS, KT, D, false, true, false);
    constexpr auto dO = matmul2d_descriptor(QS, D, KT, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    auto mQ = tQ.slice(0, qa);
    auto mK0 = tK.slice(0, 0);
    auto mV0 = tV.slice(0, 0);
    auto S = opS.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto Sb = opS.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), bfloat>();
    auto Bb = opS.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), bfloat>();
    auto M = opS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto L = opS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto C = opS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto R = opS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto P0 = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(Sb);
    auto O = opO.template get_destination_cooperative_tensor<decltype(P0), decltype(mV0), float>();

    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < O.get_capacity(); ++e) {
        if (O.is_valid_element(e)) O[e] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < M.get_capacity(); ++e) {
        if (M.is_valid_element(e)) { M[e] = -1e30f; L[e] = 0.0f; }
    }

    auto Q = opS.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    Q.load(mQ);

    for (int k0 = 0; k0 < n; k0 += KT) {
        auto mK = tK.slice(0, k0);
        auto mV = tV.slice(0, k0);
        opS.run(Q, mK, S);
        Bb.load(tB.slice(k0, qa));

        if constexpr (NT) {
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < S.get_capacity(); ++e) {
                if (S.is_valid_element(e)) S[e] = S[e] * p.scale_log2e + float(Bb[e]);
            }
        } else {
            const bool tail = (k0 + KT > n);
            #pragma clang loop unroll(full)
            for (uint16_t e = 0; e < S.get_capacity(); ++e) {
                if (S.is_valid_element(e)) {
                    float v = S[e] * p.scale_log2e + float(Bb[e]);
                    if (tail || p.has_mask != 0u) {
                        const int k = k0 + int(S.get_multidimensional_index(e)[0]);
                        if (k >= n) {
                            v = -INFINITY;
                        } else if (p.has_mask != 0u) {
                            const ulong midx = starting
                                ? ((ulong)b * (ulong)n + (ulong)k)
                                : ((ulong)k * (ulong)n + (ulong)b);
                            if (!(pair_mask[midx] > 0.0f)) v += -1e9f;
                        }
                    }
                    S[e] = v;
                }
            }
        }

        reduce_rows(S, R, reduction_operation::max, -INFINITY);
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < M.get_capacity(); ++e) {
            if (M.is_valid_element(e)) {
                const float mn = max(M[e], R[e]);
                C[e] = (mn > -INFINITY && M[e] > -1e29f) ? fast::exp2(M[e] - mn) : 0.0f;
                M[e] = mn;
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < S.get_capacity(); ++e) {
            if (S.is_valid_element(e)) {
                const float mv = *M.map_iterator(S.get_iterator(e));
                const float pv = (mv > -INFINITY && S[e] > -INFINITY) ? fast::exp2(S[e] - mv) : 0.0f;
                S[e] = pv;
                Sb[e] = bfloat(pv);
            }
        }
        reduce_rows(S, R, reduction_operation::sum, 0.0f);
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < L.get_capacity(); ++e) {
            if (L.is_valid_element(e)) L[e] = L[e] * C[e] + R[e];
        }
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < O.get_capacity(); ++e) {
            if (O.is_valid_element(e)) O[e] *= *C.map_iterator(O.get_iterator(e));
        }
        auto P = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(Sb);
        opO.run(P, mV, O);
    }

    device bfloat *out_base = O_dev + (starting ? ((ulong)b * (ulong)n * hd) : ((ulong)b * hd)) + (ulong)h * uint(D);
    const ulong out_pos_stride = starting ? hd : ((ulong)n * hd);

    if (((hd | out_pos_stride) & 3ul) == 0ul) {
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < O.get_capacity(); e += 4) {
            if (O.is_valid_element(e)) {
                auto ix = O.get_multidimensional_index(e);
                const int d = int(ix[0]);
                const int q = qa + int(ix[1]);
                if (q >= n) continue;
                const float4 g = float4(*(device const bfloat4 *)(base + (ulong)q * (ulong)pos_stride + 3ul * hd + d));
                const float l = *L.map_iterator(O.get_iterator(e));
                const float il = (l > 0.0f) ? (1.0f / l) : 0.0f;
                const float4 ov = float4(O[e], O[e + 1], O[e + 2], O[e + 3]) * il * fast::divide(1.0f, 1.0f + fast::exp(-g));
                *(device bfloat4 *)(out_base + (ulong)q * out_pos_stride + d) = bfloat4(ov);
            }
        }
        return;
    }

    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < O.get_capacity(); ++e) {
        if (O.is_valid_element(e)) {
            auto ix = O.get_multidimensional_index(e);
            const int d = int(ix[0]);
            const int q = qa + int(ix[1]);
            if (q >= n) continue;
            const float g = float(base[(ulong)q * (ulong)pos_stride + 3ul * hd + d]);
            const float l = *L.map_iterator(O.get_iterator(e));
            const float il = (l > 0.0f) ? (1.0f / l) : 0.0f;
            out_base[(ulong)q * out_pos_stride + d] = bfloat(O[e] * il * fast::divide(1.0f, 1.0f + fast::exp(-g)));
        }
    }
}

#define DEFINE_MPP_TRI_ATTN_V3(NAME, DIM, QS_VAL, KT_VAL, NT_VAL) \
kernel void NAME( \
    device const bfloat *qkvg [[buffer(0)]], \
    device const bfloat *B [[buffer(1)]], \
    device bfloat *O [[buffer(2)]], \
    constant TriAttnV3Params &p [[buffer(3)]], \
    device const float *pair_mask [[buffer(4)]], \
    uint3 tg [[threadgroup_position_in_grid]], \
    uint sg [[simdgroup_index_in_threadgroup]] \
) { \
    mpp_tri_attn_v3_bf16_impl<DIM, QS_VAL, KT_VAL, NT_VAL>(qkvg, B, O, p, pair_mask, tg, sg); \
}

DEFINE_MPP_TRI_ATTN_V3(mpp_tri_attn_v3_bf16_d32_16x64_nt, 32, 16, 64, true)
DEFINE_MPP_TRI_ATTN_V3(mpp_tri_attn_v3_bf16_d32_16x64_m,  32, 16, 64, false)
DEFINE_MPP_TRI_ATTN_V3(mpp_tri_attn_v3_bf16_d32_32x32_nt, 32, 32, 32, true)
DEFINE_MPP_TRI_ATTN_V3(mpp_tri_attn_v3_bf16_d32_32x32_m,  32, 32, 32, false)
DEFINE_MPP_TRI_ATTN_V3(mpp_tri_attn_v3_bf16_d64_16x64_nt, 64, 16, 64, true)
DEFINE_MPP_TRI_ATTN_V3(mpp_tri_attn_v3_bf16_d64_16x64_m,  64, 16, 64, false)

// ---- BF16-Output Batched TriMul (hardware tensor store) ----

template <int BM, int BN, bool OUTGOING>
inline void mpp_tri_mul_batched_y16_impl(
    device bfloat *A,
    device bfloat *B,
    device bfloat *O,
    constant TriMulBatchedParams &p,
    uint3 tg
) {
    constexpr auto desc = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        !OUTGOING,
        OUTGOING,
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int T = int(p.T);
    const ulong plane = (ulong)T * (ulong)T;
    device bfloat *Ac = A + (ulong)tg.z * plane;
    device bfloat *Bc = B + (ulong)tg.z * plane;
    device bfloat *Oc = O + (ulong)tg.z * plane;

    const int m0 = int(tg.y) * BM;
    const int n0 = int(tg.x) * BN;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Ac, dextents<int32_t, 2>(T, T));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Bc, dextents<int32_t, 2>(T, T));
    auto mA = OUTGOING ? tA.slice(0, m0) : tA.slice(m0, 0);
    auto mB = OUTGOING ? tB.slice(0, n0) : tB.slice(n0, 0);

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }
    op.run(mA, mB, cT);

    auto cb = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), bfloat>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cb[i] = bfloat(cT[i]);
    }
    auto tC = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Oc, dextents<int32_t, 2>(T, T));
    auto mC = tC.slice(n0, m0);
    cb.store(mC);
}

kernel void mpp_tri_mul_batched_bf16_y16_64x128(
    device bfloat *A [[buffer(0)]],
    device bfloat *B [[buffer(1)]],
    device bfloat *O [[buffer(2)]],
    constant TriMulBatchedParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    if (p.outgoing != 0u)
        mpp_tri_mul_batched_y16_impl<64, 128, true>(A, B, O, p, tg);
    else
        mpp_tri_mul_batched_y16_impl<64, 128, false>(A, B, O, p, tg);
}

kernel void mpp_tri_mul_batched_bf16_y16_64x64(
    device bfloat *A [[buffer(0)]],
    device bfloat *B [[buffer(1)]],
    device bfloat *O [[buffer(2)]],
    constant TriMulBatchedParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]]
) {
    if (p.outgoing != 0u)
        mpp_tri_mul_batched_y16_impl<64, 64, true>(A, B, O, p, tg);
    else
        mpp_tri_mul_batched_y16_impl<64, 64, false>(A, B, O, p, tg);
}

// ---- Fused Register SwiGLU GEMM ----
// W_interleaved: [2*hidden, K] packed in blocks of 8 rows: [fc1[8g..+8], fc2[8g..+8]]
// p.N is 2 * hidden.

template <int BM, int BN>
inline void mpp_gemm_swiglu_bf16_impl(
    device bfloat *X,
    device bfloat *W,
    device bfloat *Y,
    constant GemmParams &p,
    uint2 tg
) {
    constexpr auto desc = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tg.y) * BM;
    const int n0 = int(tg.x) * BN;
    const int M = int(p.M);
    const int N2 = int(p.N);
    const int H = N2 >> 1;
    const int K = int(p.K);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N2));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto c = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < c.get_capacity(); ++e) {
        if (c.is_valid_element(e)) c[e] = 0.0f;
    }
    op.run(mA, mB, c);

    const bool odd = (c.get_multidimensional_index((uint16_t)0)[0] & 8) != 0;
    const bool full_tile = (m0 + BM <= M && n0 + BN <= N2);
    if (full_tile) {
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < c.get_capacity(); e += 8) {
            if (!c.is_valid_element(e)) continue;
            const auto ix = c.get_multidimensional_index(odd ? uint16_t(e + 4) : e);
            const float4 v0(c[e], c[e + 1], c[e + 2], c[e + 3]);
            const float4 v1(c[e + 4], c[e + 5], c[e + 6], c[e + 7]);
            const float4 partner = simd_shuffle_xor(odd ? v0 : v1, 8);
            const float4 va = odd ? partner : v0;
            const float4 vb = odd ? v1 : partner;
            const int i = n0 + (int(ix[0]) & ~8);
            const int out_col = (i >> 4) * 8 + (i & 7);
            const float4 res = fast::divide(va, 1.0f + fast::exp(-va)) * vb;
            *(device bfloat4 *)(Y + (ulong)(m0 + int(ix[1])) * (ulong)H + out_col) = bfloat4(res);
        }
        return;
    }

    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < c.get_capacity(); e += 8) {
        if (!c.is_valid_element(e)) continue;
        const auto ix = c.get_multidimensional_index(odd ? uint16_t(e + 4) : e);
        const float4 v0(c[e], c[e + 1], c[e + 2], c[e + 3]);
        const float4 v1(c[e + 4], c[e + 5], c[e + 6], c[e + 7]);
        const float4 partner = simd_shuffle_xor(odd ? v0 : v1, 8);
        const float4 va = odd ? partner : v0;
        const float4 vb = odd ? v1 : partner;
        const int gm = m0 + int(ix[1]);
        const int i = n0 + (int(ix[0]) & ~8);
        if (gm < M && i + 8 < N2) {
            const int out_col = (i >> 4) * 8 + (i & 7);
            const float4 res = fast::divide(va, 1.0f + fast::exp(-va)) * vb;
            *(device bfloat4 *)(Y + (ulong)gm * (ulong)H + out_col) = bfloat4(res);
        }
    }
}

kernel void mpp_gemm_swiglu_bf16_32x256(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device bfloat *Y [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_swiglu_bf16_impl<32, 256>(X, W, Y, p, tg);
}

kernel void mpp_gemm_swiglu_bf16_64x128(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device bfloat *Y [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_swiglu_bf16_impl<64, 128>(X, W, Y, p, tg);
}

// ---- Fused Register TriMul Gate GEMM (64x128, quartered weight -> [C, M]) ----

struct TriGateGemmParams {
    uint M;
    uint C;
    uint K;
    uint has_mask;
};

kernel void mpp_gemm_tri_gate_bf16_64x128(
    device bfloat *X [[buffer(0)]],
    device bfloat *W_q [[buffer(1)]],
    device const float *pair_mask [[buffer(2)]],
    device bfloat *a_ch [[buffer(3)]],
    device bfloat *b_ch [[buffer(4)]],
    constant TriGateGemmParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64,
        128,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tg.y) * 64;
    const int n0 = int(tg.x) * 128;
    const int M = int(p.M);
    const int C = int(p.C);
    const int K = int(p.K);
    const int N4 = C * 4;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W_q, dextents<int32_t, 2>(K, N4));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto c = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < c.get_capacity(); ++e) {
        if (c.is_valid_element(e)) c[e] = 0.0f;
    }
    op.run(mA, mB, c);

    const int col = int(c.get_multidimensional_index((uint16_t)0)[0]);
    const int ch0 = (n0 >> 2) + col;
    if (ch0 >= C) return;

    const bool has_mask = (p.has_mask != 0u);
    const ulong plane = (ulong)M;
    const ushort4 bs(0, 4, 32, 36);
    #pragma clang loop unroll(full)
    for (int r_idx = 0; r_idx < 4; ++r_idx) {
        const uint16_t e = bs[r_idx];
        const int jg = m0 + int(c.get_multidimensional_index(e)[1]);
        if (jg >= M) continue;
        const float4 vpa(c[e], c[e + 1], c[e + 2], c[e + 3]);
        const float4 vga(c[e + 8], c[e + 9], c[e + 10], c[e + 11]);
        const float4 vpb(c[e + 16], c[e + 17], c[e + 18], c[e + 19]);
        const float4 vgb(c[e + 24], c[e + 25], c[e + 26], c[e + 27]);
        const float m = has_mask ? pair_mask[jg] : 1.0f;
        const bfloat4 ba = bfloat4(fast::divide(vpa * m, 1.0f + fast::exp(-vga)));
        const bfloat4 bb = bfloat4(fast::divide(vpb * m, 1.0f + fast::exp(-vgb)));
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const ulong off = (ulong)(ch0 + k) * plane + (ulong)jg;
            a_ch[off] = ba[k];
            b_ch[off] = bb[k];
        }
    }
}

// ---- Shared Register-Only 64x128 Next-LN Emitter (1 or 2 bfloat outputs) ----

template <typename CT>
inline void mpp_emit_ln_128_bf16(
    thread CT &c,
    threadgroup float *part,
    uint tid,
    int m0,
    int M,
    float eps,
    device bfloat *out1,
    device const float *sc1,
    device const float *of1,
    device bfloat *out2,
    device const float *sc2,
    device const float *of2
) {
    const uint sg = tid >> 5;
    const uint first = sg & ~1u;
    const uint lane = tid & 31u;
    const ushort4 row_e(0, 4, 32, 36);

    float s4[4];
    int row_of[4];
    #pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
        const uint16_t e0 = row_e[q];
        row_of[q] = int(c.get_multidimensional_index(e0)[1]);
        float s = 0.0f;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const uint16_t e = uint16_t(e0 + k * 8);
            s += c[e] + c[e + 1] + c[e + 2] + c[e + 3];
        }
        s += simd_shuffle_xor(s, 1);
        s += simd_shuffle_xor(s, 8);
        s4[q] = s;
        if ((lane & 9u) == 0u) part[sg * 64u + row_of[q]] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float mean[4];
    #pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
        mean[q] = (part[first * 64u + row_of[q]] + part[(first + 1u) * 64u + row_of[q]]) * (1.0f / 128.0f);
        float v = 0.0f;
        const uint16_t e0 = row_e[q];
        const float mq = mean[q];
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const uint16_t e = uint16_t(e0 + k * 8);
            const float4 d = float4(c[e], c[e + 1], c[e + 2], c[e + 3]) - mq;
            v += dot(d, d);
        }
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 8);
        if ((lane & 9u) == 0u) part[256u + sg * 64u + row_of[q]] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int col0 = int(c.get_multidimensional_index((uint16_t)0)[0]);
    float4 sc1_4[4], of1_4[4], sc2_4[4], of2_4[4];
    #pragma clang loop unroll(full)
    for (int k = 0; k < 4; ++k) {
        const int col = col0 + k * 32;
        sc1_4[k] = sc1 ? *(device const float4 *)(sc1 + col) : float4(1.0f);
        of1_4[k] = of1 ? *(device const float4 *)(of1 + col) : float4(0.0f);
        if (out2) {
            sc2_4[k] = sc2 ? *(device const float4 *)(sc2 + col) : float4(1.0f);
            of2_4[k] = of2 ? *(device const float4 *)(of2 + col) : float4(0.0f);
        }
    }

    #pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
        const int gm = m0 + row_of[q];
        if (gm >= M) continue;
        const uint16_t e0 = row_e[q];
        const float mq = mean[q];
        const float var = (part[256u + first * 64u + row_of[q]] + part[256u + (first + 1u) * 64u + row_of[q]]) * (1.0f / 128.0f);
        const float inv = rsqrt(var + eps);
        const ulong row_off = (ulong)gm * 128ul + (ulong)col0;
        #pragma clang loop unroll(full)
        for (int k = 0; k < 4; ++k) {
            const uint16_t e = uint16_t(e0 + k * 8);
            const float4 xn = (float4(c[e], c[e + 1], c[e + 2], c[e + 3]) - mq) * inv;
            float4 y1 = xn;
            if (sc1) y1 *= sc1_4[k];
            if (of1) y1 += of1_4[k];
            *(device bfloat4 *)(out1 + row_off + k * 32) = bfloat4(y1);
            if (out2) {
                float4 y2 = xn;
                if (sc2) y2 *= sc2_4[k];
                if (of2) y2 += of2_4[k];
                *(device bfloat4 *)(out2 + row_off + k * 32) = bfloat4(y2);
            }
        }
    }
}

// ---- Fused Dual-GEMM TriMul Out + Residual Add + Emitted Next LN (C=128) ----

struct DualAccumLnParams {
    uint M;
    uint K;
    float eps;
    uint flags; // bit0=emit_ln, bit1=has_w1, bit2=has_b1
};

kernel void mpp_gemm_tri_dual_add_bf16_64x128(
    device bfloat *Xg [[buffer(0)]],
    device bfloat *Wg [[buffer(1)]],
    device bfloat *Xv [[buffer(2)]],
    device bfloat *Wv [[buffer(3)]],
    device float *Z [[buffer(4)]],
    device bfloat *ln_out [[buffer(5)]],
    device const float *sc1 [[buffer(6)]],
    device const float *of1 [[buffer(7)]],
    constant DualAccumLnParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64,
        128,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tg.y) * 64;
    const int M = int(p.M);
    const int K = int(p.K);

    auto tXg = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Xg, dextents<int32_t, 2>(K, M));
    auto tWg = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Wg, dextents<int32_t, 2>(K, 128));
    auto tXv = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Xv, dextents<int32_t, 2>(K, M));
    auto tWv = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Wv, dextents<int32_t, 2>(K, 128));
    auto mXg = tXg.slice(0, m0);
    auto mWg = tWg.slice(0, 0);
    auto mXv = tXv.slice(0, m0);
    auto mWv = tWv.slice(0, 0);

    auto cg = op.template get_destination_cooperative_tensor<decltype(mXg), decltype(mWg), float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < cg.get_capacity(); ++e) {
        if (cg.is_valid_element(e)) cg[e] = 0.0f;
    }
    op.run(mXg, mWg, cg);

    auto cv = op.template get_destination_cooperative_tensor<decltype(mXv), decltype(mWv), float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < cv.get_capacity(); ++e) {
        if (cv.is_valid_element(e)) cv[e] = 0.0f;
    }
    op.run(mXv, mWv, cv);

    const bool emit_ln = (p.flags & 1u) != 0u;
    const int col0 = int(cv.get_multidimensional_index((uint16_t)0)[0]);
    const ushort4 row_e(0, 4, 32, 36);
    #pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
        const uint16_t e0 = row_e[q];
        const int gm = m0 + int(cv.get_multidimensional_index(e0)[1]);
        if (gm < M) {
            device float *zp = Z + (ulong)gm * 128ul + (ulong)col0;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint16_t e = uint16_t(e0 + k * 8);
                const float4 gv(cg[e], cg[e + 1], cg[e + 2], cg[e + 3]);
                const float4 vv(cv[e], cv[e + 1], cv[e + 2], cv[e + 3]);
                device float4 *dp = (device float4 *)(zp + k * 32);
                const float4 upd = *dp + vv * fast::divide(1.0f, 1.0f + fast::exp(-gv));
                *dp = upd;
                if (emit_ln) {
                    cv[e] = upd.x; cv[e + 1] = upd.y; cv[e + 2] = upd.z; cv[e + 3] = upd.w;
                }
            }
        } else if (emit_ln) {
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint16_t e = uint16_t(e0 + k * 8);
                cv[e] = 0.0f; cv[e + 1] = 0.0f; cv[e + 2] = 0.0f; cv[e + 3] = 0.0f;
            }
        }
    }

    if (emit_ln) {
        threadgroup float part[512];
        mpp_emit_ln_128_bf16(
            cv, part, tid, m0, M, p.eps,
            ln_out, (p.flags & 2u) ? sc1 : nullptr, (p.flags & 4u) ? of1 : nullptr,
            nullptr, nullptr, nullptr
        );
    }
}

// ---- Fused Residual-Accum GEMM + 1 or 2 Emitted Next LNs (C=128) ----

struct AccumLnParams {
    uint M;
    uint K;
    float eps;
    uint flags; // bit0=emit1, bit1=emit2, bit2=has_w1, bit3=has_b1, bit4=has_w2, bit5=has_b2
};

kernel void mpp_gemm_bf16_64x128_x16_accum_ln_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device float *Z [[buffer(2)]],
    device bfloat *ln_out1 [[buffer(3)]],
    device const float *sc1 [[buffer(4)]],
    device const float *of1 [[buffer(5)]],
    device bfloat *ln_out2 [[buffer(6)]],
    device const float *sc2 [[buffer(7)]],
    device const float *of2 [[buffer(8)]],
    constant AccumLnParams &p [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64,
        128,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tg.y) * 64;
    const int M = int(p.M);
    const int K = int(p.K);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, 128));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, 0);

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mA, mB, cT);

    const bool emit1 = (p.flags & 1u) != 0u;
    const bool emit2 = (p.flags & 2u) != 0u;
    const int col0 = int(cT.get_multidimensional_index((uint16_t)0)[0]);
    const ushort4 row_e(0, 4, 32, 36);
    #pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
        const uint16_t e0 = row_e[q];
        const int gm = m0 + int(cT.get_multidimensional_index(e0)[1]);
        if (gm < M) {
            device float *zp = Z + (ulong)gm * 128ul + (ulong)col0;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint16_t e = uint16_t(e0 + k * 8);
                device float4 *dp = (device float4 *)(zp + k * 32);
                const float4 upd = *dp + float4(cT[e], cT[e + 1], cT[e + 2], cT[e + 3]);
                *dp = upd;
                if (emit1) {
                    cT[e] = upd.x; cT[e + 1] = upd.y; cT[e + 2] = upd.z; cT[e + 3] = upd.w;
                }
            }
        } else if (emit1) {
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint16_t e = uint16_t(e0 + k * 8);
                cT[e] = 0.0f; cT[e + 1] = 0.0f; cT[e + 2] = 0.0f; cT[e + 3] = 0.0f;
            }
        }
    }

    if (emit1) {
        threadgroup float part[512];
        mpp_emit_ln_128_bf16(
            cT, part, tid, m0, M, p.eps,
            ln_out1, (p.flags & 4u) ? sc1 : nullptr, (p.flags & 8u) ? of1 : nullptr,
            emit2 ? ln_out2 : nullptr, (p.flags & 16u) ? sc2 : nullptr, (p.flags & 32u) ? of2 : nullptr
        );
    }
}

// ============================================================================
// Metal 4 TensorOps v5:
//   - Half-precision (FP16) Pairformer residual stream kernels (halfz)
//   - Zero-SMEM Register-Only Diffusion SDPA (D=48, QS=16, KT=64)
//   - Small-M BF16->BF16 GEMMs (32x64, 32x128)
//   - Fused Multiply-Inplace GEMM (32x128, 64x128)
//   - Fused Gated-Add GEMM (32x64, 64x128)
// ============================================================================

inline float4 mpp_clamp_half4(float4 v) {
    return clamp(v, float4(-65504.0f), float4(65504.0f));
}

kernel void mpp_gemm_tri_dual_add_bf16_halfz_64x128(
    device bfloat *Xg [[buffer(0)]],
    device bfloat *Wg [[buffer(1)]],
    device bfloat *Xv [[buffer(2)]],
    device bfloat *Wv [[buffer(3)]],
    device half *Z [[buffer(4)]],
    device bfloat *ln_out [[buffer(5)]],
    device const float *sc1 [[buffer(6)]],
    device const float *of1 [[buffer(7)]],
    constant DualAccumLnParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64,
        128,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tg.y) * 64;
    const int M = int(p.M);
    const int K = int(p.K);

    auto tXg = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Xg, dextents<int32_t, 2>(K, M));
    auto tWg = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Wg, dextents<int32_t, 2>(K, 128));
    auto tXv = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Xv, dextents<int32_t, 2>(K, M));
    auto tWv = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Wv, dextents<int32_t, 2>(K, 128));
    auto mXg = tXg.slice(0, m0);
    auto mWg = tWg.slice(0, 0);
    auto mXv = tXv.slice(0, m0);
    auto mWv = tWv.slice(0, 0);

    auto cg = op.template get_destination_cooperative_tensor<decltype(mXg), decltype(mWg), float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < cg.get_capacity(); ++e) {
        if (cg.is_valid_element(e)) cg[e] = 0.0f;
    }
    op.run(mXg, mWg, cg);

    auto cv = op.template get_destination_cooperative_tensor<decltype(mXv), decltype(mWv), float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < cv.get_capacity(); ++e) {
        if (cv.is_valid_element(e)) cv[e] = 0.0f;
    }
    op.run(mXv, mWv, cv);

    const bool emit_ln = (p.flags & 1u) != 0u;
    const int col0 = int(cv.get_multidimensional_index((uint16_t)0)[0]);
    const ushort4 row_e(0, 4, 32, 36);
    #pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
        const uint16_t e0 = row_e[q];
        const int gm = m0 + int(cv.get_multidimensional_index(e0)[1]);
        if (gm < M) {
            device half *zp = Z + (ulong)gm * 128ul + (ulong)col0;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint16_t e = uint16_t(e0 + k * 8);
                const float4 gv(cg[e], cg[e + 1], cg[e + 2], cg[e + 3]);
                const float4 vv(cv[e], cv[e + 1], cv[e + 2], cv[e + 3]);
                device half4 *dp = (device half4 *)(zp + k * 32);
                const float4 upd = float4(*dp) + vv * fast::divide(1.0f, 1.0f + fast::exp(-gv));
                const half4 st = half4(mpp_clamp_half4(upd));
                *dp = st;
                if (emit_ln) {
                    const float4 sf = float4(st);
                    cv[e] = sf.x; cv[e + 1] = sf.y; cv[e + 2] = sf.z; cv[e + 3] = sf.w;
                }
            }
        } else if (emit_ln) {
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint16_t e = uint16_t(e0 + k * 8);
                cv[e] = 0.0f; cv[e + 1] = 0.0f; cv[e + 2] = 0.0f; cv[e + 3] = 0.0f;
            }
        }
    }

    if (emit_ln) {
        threadgroup float part[512];
        mpp_emit_ln_128_bf16(
            cv, part, tid, m0, M, p.eps,
            ln_out, (p.flags & 2u) ? sc1 : nullptr, (p.flags & 4u) ? of1 : nullptr,
            nullptr, nullptr, nullptr
        );
    }
}

kernel void mpp_gemm_bf16_64x128_x16_accum_ln_halfz_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device half *Z [[buffer(2)]],
    device bfloat *ln_out1 [[buffer(3)]],
    device const float *sc1 [[buffer(4)]],
    device const float *of1 [[buffer(5)]],
    device bfloat *ln_out2 [[buffer(6)]],
    device const float *sc2 [[buffer(7)]],
    device const float *of2 [[buffer(8)]],
    constant AccumLnParams &p [[buffer(9)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    constexpr auto desc = matmul2d_descriptor(
        64,
        128,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tg.y) * 64;
    const int M = int(p.M);
    const int K = int(p.K);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, 128));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, 0);

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mA, mB, cT);

    const bool emit1 = (p.flags & 1u) != 0u;
    const bool emit2 = (p.flags & 2u) != 0u;
    const int col0 = int(cT.get_multidimensional_index((uint16_t)0)[0]);
    const ushort4 row_e(0, 4, 32, 36);
    #pragma clang loop unroll(full)
    for (int q = 0; q < 4; ++q) {
        const uint16_t e0 = row_e[q];
        const int gm = m0 + int(cT.get_multidimensional_index(e0)[1]);
        if (gm < M) {
            device half *zp = Z + (ulong)gm * 128ul + (ulong)col0;
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint16_t e = uint16_t(e0 + k * 8);
                device half4 *dp = (device half4 *)(zp + k * 32);
                const float4 upd = float4(*dp) + float4(cT[e], cT[e + 1], cT[e + 2], cT[e + 3]);
                const half4 st = half4(mpp_clamp_half4(upd));
                *dp = st;
                if (emit1) {
                    const float4 sf = float4(st);
                    cT[e] = sf.x; cT[e + 1] = sf.y; cT[e + 2] = sf.z; cT[e + 3] = sf.w;
                }
            }
        } else if (emit1) {
            #pragma clang loop unroll(full)
            for (int k = 0; k < 4; ++k) {
                const uint16_t e = uint16_t(e0 + k * 8);
                cT[e] = 0.0f; cT[e + 1] = 0.0f; cT[e + 2] = 0.0f; cT[e + 3] = 0.0f;
            }
        }
    }

    if (emit1) {
        threadgroup float part[512];
        mpp_emit_ln_128_bf16(
            cT, part, tid, m0, M, p.eps,
            ln_out1, (p.flags & 4u) ? sc1 : nullptr, (p.flags & 8u) ? of1 : nullptr,
            emit2 ? ln_out2 : nullptr, (p.flags & 16u) ? sc2 : nullptr, (p.flags & 32u) ? of2 : nullptr
        );
    }
}

// ---- Zero-SMEM Register-Only Diffusion SDPA (D=48, QS=16, KT=64) ----
// qkvg: [T, 4*H*D] bfloat (Q=0, K=H*D, V=2*H*D, G=3*H*D)
// q_bias: [H*D] float (optional, added to Q before matmul)
// B: [H, T, bias_stride] bfloat (pre-scaled by M_LOG2E_F, -inf padded in [T..bias_stride))
// O: [T, H*D] bfloat

struct SdpaPbgV3Params {
    uint T;
    uint H;
    uint D;
    uint bias_stride;
    float scale_log2e;
    uint has_q_bias;
};

kernel void mpp_sdpa_pbg_v3_bf16_d48(
    device const bfloat *qkvg [[buffer(0)]],
    device const float *q_bias [[buffer(1)]],
    device const bfloat *B [[buffer(2)]],
    device bfloat *O_dev [[buffer(3)]],
    constant SdpaPbgV3Params &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    constexpr int D = 48;
    constexpr int QS = 16;
    constexpr int KT = 64;
    const int h = int(tg.y);
    const int n = int(p.T);
    const int qa = int(tg.x) * 4 * QS + int(sg) * QS;
    threadgroup bfloat Q_tg_all[4 * QS * D];
    if (qa >= n || h >= int(p.H)) return;

    const ulong hd = (ulong)p.H * uint(D);
    const ulong qkvg_stride = 4ul * hd;
    const ulong h_off = (ulong)h * uint(D);
    device bfloat *base = const_cast<device bfloat *>(qkvg) + h_off;

    typedef dextents<int32_t, 2> E2;
    tensor<device bfloat, E2, tensor_inline> tQ(base, E2(D, n), array<int32_t, 2>{1, int32_t(qkvg_stride)});
    tensor<device bfloat, E2, tensor_inline> tK(base + hd, E2(D, n), array<int32_t, 2>{1, int32_t(qkvg_stride)});
    tensor<device bfloat, E2, tensor_inline> tV(base + 2ul * hd, E2(D, n), array<int32_t, 2>{1, int32_t(qkvg_stride)});
    tensor<device bfloat, E2, tensor_inline> tB(
        const_cast<device bfloat *>(B) + (ulong)h * (ulong)n * (ulong)p.bias_stride,
        E2(int(p.bias_stride), n),
        array<int32_t, 2>{1, int32_t(p.bias_stride)}
    );

    constexpr auto dS = matmul2d_descriptor(QS, KT, D, false, true, false);
    constexpr auto dO = matmul2d_descriptor(QS, D, KT, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<dS, execution_simdgroup> opS;
    matmul2d<dO, execution_simdgroup> opO;

    auto mQ = tQ.slice(0, qa);
    auto mK0 = tK.slice(0, 0);
    auto mV0 = tV.slice(0, 0);

    // Avoid Apple Metal 4 bug where get_left_input_cooperative_tensor + Q.load corrupts D=48 Q@K^T.
    // Stage q+q_bias in per-simdgroup threadgroup memory (1.5 KB/sg) and pass tensor_inline to opS.run.
    threadgroup bfloat *q_sg = Q_tg_all + sg * uint(QS * D);
    if (p.has_q_bias != 0u) {
        for (uint idx = lane; idx < uint(QS * D); idx += 32u) {
            const uint r = idx / uint(D);
            const uint d = idx - r * uint(D);
            const int qr = qa + int(r);
            q_sg[idx] = (qr < n)
                ? bfloat(float(base[(ulong)qr * qkvg_stride + d]) + q_bias[h_off + d])
                : bfloat(0.0f);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    tensor<threadgroup bfloat, E2, tensor_inline> mQ_tg(q_sg, E2(D, QS));

    auto S = opS.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto Sb = opS.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), bfloat>();
    auto Bb = opS.template get_destination_cooperative_tensor<decltype(mQ), decltype(mK0), bfloat>();
    auto M = opS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto L = opS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto C = opS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto R = opS.template get_row_reduction_destination_cooperative_tensor<decltype(mQ), decltype(mK0), float>();
    auto P0 = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(Sb);
    auto O = opO.template get_destination_cooperative_tensor<decltype(P0), decltype(mV0), float>();

    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < O.get_capacity(); ++e) {
        if (O.is_valid_element(e)) O[e] = 0.0f;
    }
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < M.get_capacity(); ++e) {
        if (M.is_valid_element(e)) { M[e] = -1e30f; L[e] = 0.0f; }
    }

    for (int k0 = 0; k0 < n; k0 += KT) {
        auto mK = tK.slice(0, k0);
        auto mV = tV.slice(0, k0);
        if (p.has_q_bias != 0u) opS.run(mQ_tg, mK, S); else opS.run(mQ, mK, S);
        Bb.load(tB.slice(k0, qa));

        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < S.get_capacity(); ++e) {
            if (S.is_valid_element(e)) S[e] = S[e] * p.scale_log2e + float(Bb[e]);
        }

        reduce_rows(S, R, reduction_operation::max, -INFINITY);
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < M.get_capacity(); ++e) {
            if (M.is_valid_element(e)) {
                const float mn = max(M[e], R[e]);
                C[e] = (mn > -INFINITY && M[e] > -1e29f) ? fast::exp2(M[e] - mn) : 0.0f;
                M[e] = mn;
            }
        }
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < S.get_capacity(); ++e) {
            if (S.is_valid_element(e)) {
                const float mv = *M.map_iterator(S.get_iterator(e));
                const float pv = (mv > -INFINITY && S[e] > -INFINITY) ? fast::exp2(S[e] - mv) : 0.0f;
                S[e] = pv;
                Sb[e] = bfloat(pv);
            }
        }
        reduce_rows(S, R, reduction_operation::sum, 0.0f);
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < L.get_capacity(); ++e) {
            if (L.is_valid_element(e)) L[e] = L[e] * C[e] + R[e];
        }
        #pragma clang loop unroll(full)
        for (uint16_t e = 0; e < O.get_capacity(); ++e) {
            if (O.is_valid_element(e)) O[e] *= *C.map_iterator(O.get_iterator(e));
        }
        auto P = opO.template get_left_input_cooperative_tensor<bfloat, bfloat, float>(Sb);
        opO.run(P, mV, O);
    }

    device bfloat *out_base = O_dev + h_off;
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < O.get_capacity(); ++e) {
        if (O.is_valid_element(e)) {
            auto ix = O.get_multidimensional_index(e);
            const int d = int(ix[0]);
            const int q = qa + int(ix[1]);
            if (q >= n) continue;
            const float g = float(base[(ulong)q * qkvg_stride + 3ul * hd + uint(d)]);
            const float l = *L.map_iterator(O.get_iterator(e));
            const float il = (l > 0.0f) ? (1.0f / l) : 0.0f;
            out_base[(ulong)q * hd + uint(d)] = bfloat(O[e] * il * fast::divide(1.0f, 1.0f + fast::exp(-g)));
        }
    }
}

// ---- Small-M BF16->BF16 GEMMs (Diffusion) ----

kernel void mpp_gemm_bf16_32x64_x16_y16_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device bfloat *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<bfloat, bfloat, bfloat, 32, 64>(X, W, bias, Y, p, tg);
}

kernel void mpp_gemm_bf16_32x128_x16_y16_nt(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device bfloat *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_nt_impl<bfloat, bfloat, bfloat, 32, 128>(X, W, bias, Y, p, tg);
}

// ---- Fused Multiply-Inplace GEMM: Y[M, N] *= (X[M, K] @ W[N, K]^T) (all bfloat) ----

template <int BM, int BN>
inline void mpp_gemm_bf16_mul_inplace_impl(
    device bfloat *X,
    device bfloat *W,
    device bfloat *Y,
    constant GemmParams &p,
    uint2 tg
) {
    constexpr auto desc = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tg.y) * BM;
    const int n0 = int(tg.x) * BN;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) {
            auto ids = cT.get_multidimensional_index(e);
            const int gn = n0 + int(ids[0]);
            const int gm = m0 + int(ids[1]);
            if (gm < M && gn < N) {
                const ulong idx = (ulong)gm * (ulong)N + (ulong)gn;
                Y[idx] = bfloat(float(Y[idx]) * cT[e]);
            }
        }
    }
}

kernel void mpp_gemm_bf16_mul_inplace_y16_32x128(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device bfloat *Y [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_bf16_mul_inplace_impl<32, 128>(X, W, Y, p, tg);
}

kernel void mpp_gemm_bf16_mul_inplace_y16_64x128(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device bfloat *Y [[buffer(2)]],
    constant GemmParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_bf16_mul_inplace_impl<64, 128>(X, W, Y, p, tg);
}

// ---- Fused Gated-Add GEMM: A[M, N] += (X[M, K] @ W[N, K]^T) * gate_sig[M, N] ----

template <int BM, int BN>
inline void mpp_gemm_bf16_gated_add_impl(
    device bfloat *X,
    device bfloat *W,
    device const float *gate_sig,
    device float *A,
    constant GemmParams &p,
    uint2 tg
) {
    constexpr auto desc = matmul2d_descriptor(
        BM,
        BN,
        static_cast<int>(dynamic_extent),
        false,
        true,
        false,
        matmul2d_descriptor::mode::multiply
    );
    matmul2d<desc, execution_simdgroups<4>> op;

    const int m0 = int(tg.y) * BM;
    const int n0 = int(tg.x) * BN;
    const int M = int(p.M);
    const int N = int(p.N);
    const int K = int(p.K);

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(X, dextents<int32_t, 2>(K, M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(W, dextents<int32_t, 2>(K, N));
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);

    auto cT = op.template get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) cT[e] = 0.0f;
    }
    op.run(mA, mB, cT);

    #pragma clang loop unroll(full)
    for (uint16_t e = 0; e < cT.get_capacity(); ++e) {
        if (cT.is_valid_element(e)) {
            auto ids = cT.get_multidimensional_index(e);
            const int gn = n0 + int(ids[0]);
            const int gm = m0 + int(ids[1]);
            if (gm < M && gn < N) {
                const ulong idx = (ulong)gm * (ulong)N + (ulong)gn;
                A[idx] += cT[e] * gate_sig[idx];
            }
        }
    }
}

kernel void mpp_gemm_bf16_gated_add_32x64(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *gate_sig [[buffer(2)]],
    device float *A [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_bf16_gated_add_impl<32, 64>(X, W, gate_sig, A, p, tg);
}

kernel void mpp_gemm_bf16_gated_add_64x128(
    device bfloat *X [[buffer(0)]],
    device bfloat *W [[buffer(1)]],
    device const float *gate_sig [[buffer(2)]],
    device float *A [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]]
) {
    mpp_gemm_bf16_gated_add_impl<64, 128>(X, W, gate_sig, A, p, tg);
}
