// Metal compute kernels for zfold (SimpleFold2, E1-600M, ESMC-6B).
// Precise fp32 arithmetic (compiled with fastMathEnabled = false).

#include <metal_stdlib>
using namespace metal;

#define UNROLL _Pragma("clang loop unroll(full)")

// ============================================================================
// 1. Tiled simdgroup_8x8 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
//    - FP32 path: simdgroup_float8x8 MMA (100% IEEE FP32 accuracy for oracles).
//    - BF16 path: native simdgroup_bfloat8x8 MMA -> FP32 accumulators (2x+ M5 throughput).
//    - Vectorized float4/bfloat4 loads, hardware-transposed simdgroup_load, BK=32,
//      direct simdgroup_store fast path, and specialized BM=16xBN=32 small-M tile.
// ============================================================================

struct GemmParams {
    uint M, N, K;
    uint has_bias; // 0 = none, 1 = add bias[n], 2 = add to existing Y
};

template <typename AT, typename WT, typename MMA_T>
inline void gemm_nt_64x64_impl(
    device const float *X,
    device const WT *W,
    device const float *bias,
    device float *Y,
    constant GemmParams &p,
    threadgroup AT *As,
    threadgroup AT *Bs,
    uint3 tg,
    uint tid,
    uint sg
) {
    // 64x64 output tile, BK = 32, LD = 36 (bank-conflict-free), 4 simdgroups (2x2), each 32x32.
    constexpr uint BM = 64, BN = 64, BK = 32, LD = 36;
    constexpr uint TM = 4, TN = 4;

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sm = (sg >> 1) * 32;
    const uint sn = (sg & 1) * 32;
    const uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const bool full_m = (m0 + BM <= p.M);
    const bool full_n = (n0 + BN <= p.N);
    const bool k_vec4 = ((p.K & 3u) == 0u);

    // 128 threads load 64x32 = 512 vec4s -> 4 vec4s/thread (row = idx>>3, col4 = (idx&7)*4)
    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);
        if (full_m && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const float4 xv = *((device const float4 *)(X + (ulong)(m0 + rm) * p.K + (k0 + rk)));
                threadgroup AT *dst = As + rm * LD + rk;
                dst[0] = AT(xv.x);
                dst[1] = AT(xv.y);
                dst[2] = AT(xv.z);
                dst[3] = AT(xv.w);
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gm = m0 + rm;
                threadgroup AT *dst = As + rm * LD + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gm < p.M && gk < p.K) ? AT(X[(ulong)gm * p.K + gk]) : AT(0.0f);
                }
            }
        }

        // Load W[n0..n0+64, k0..k0+32] linearly (NO transpose in SMEM — hardware transpose on simdgroup_load!)
        if (full_n && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rn = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                device const WT *src = W + (ulong)(n0 + rn) * p.K + (k0 + rk);
                threadgroup AT *dst = Bs + rn * LD + rk;
                dst[0] = AT(src[0]);
                dst[1] = AT(src[1]);
                dst[2] = AT(src[2]);
                dst[3] = AT(src[3]);
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rn = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gn = n0 + rn;
                threadgroup AT *dst = Bs + rn * LD + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gn < p.N && gk < p.K) ? AT(W[(ulong)gn * p.K + gk]) : AT(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            MMA_T a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + (sm + i * 8) * LD + kk, LD);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + (sn + j * 8) * LD + kk, LD, ulong2(0, 0), true);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Direct hardware store when aligned & no bias/accumulate!
    if (full_m && full_n && p.has_bias == 0u) {
        UNROLL for (uint i = 0; i < TM; i++) {
            UNROLL for (uint j = 0; j < TN; j++) {
                simdgroup_store(acc[i][j], Y + (ulong)(m0 + sm + i * 8) * p.N + (n0 + sn + j * 8), p.N);
            }
        }
        return;
    }

    // Staging store for bias / accumulate / partial boundary tiles (reuse As memory as float staging).
    threadgroup float *st = ((threadgroup float *)As) + sg * 64;
    UNROLL for (uint i = 0; i < TM; i++) {
        UNROLL for (uint j = 0; j < TN; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                const uint m = m0 + sm + i * 8 + (q >> 3);
                const uint n = n0 + sn + j * 8 + (q & 7u);
                if (m < p.M && n < p.N) {
                    float v = st[q];
                    if (p.has_bias & 1u) v += bias[n];
                    if (p.has_bias & 2u) v += Y[(ulong)m * p.N + n];
                    Y[(ulong)m * p.N + n] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <typename AT, typename WT, typename MMA_T>
inline void gemm_nt_16x32_impl(
    device const float *X,
    device const WT *W,
    device const float *bias,
    device float *Y,
    constant GemmParams &p,
    threadgroup AT *As,
    threadgroup AT *Bs,
    uint3 tg,
    uint tid,
    uint sg
) {
    // Small-M/skinny tile: BM=16, BN=32, BK=32, LD=36, 2 simdgroups (64 threads), each 16x16 (2x2 of 8x8).
    constexpr uint BM = 16, BN = 32, BK = 32, LD = 36;
    constexpr uint TM = 2, TN = 2;

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sn = sg * 16;
    const uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const bool full_m = (m0 + BM <= p.M);
    const bool full_n = (n0 + BN <= p.N);
    const bool k_vec4 = ((p.K & 3u) == 0u);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);
        // Load As (16x32 = 128 vec4s, 64 threads -> 2 vec4s/thread)
        if (full_m && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 2; s++) {
                const uint vidx = tid + s * 64;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const float4 xv = *((device const float4 *)(X + (ulong)(m0 + rm) * p.K + (k0 + rk)));
                threadgroup AT *dst = As + rm * LD + rk;
                dst[0] = AT(xv.x);
                dst[1] = AT(xv.y);
                dst[2] = AT(xv.z);
                dst[3] = AT(xv.w);
            }
        } else {
            UNROLL for (uint s = 0; s < 2; s++) {
                const uint vidx = tid + s * 64;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gm = m0 + rm;
                threadgroup AT *dst = As + rm * LD + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gm < p.M && gk < p.K) ? AT(X[(ulong)gm * p.K + gk]) : AT(0.0f);
                }
            }
        }
        // Load Bs (32x32 = 256 vec4s, 64 threads -> 4 vec4s/thread)
        if (full_n && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 64;
                const uint rn = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                device const WT *src = W + (ulong)(n0 + rn) * p.K + (k0 + rk);
                threadgroup AT *dst = Bs + rn * LD + rk;
                dst[0] = AT(src[0]);
                dst[1] = AT(src[1]);
                dst[2] = AT(src[2]);
                dst[3] = AT(src[3]);
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 64;
                const uint rn = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gn = n0 + rn;
                threadgroup AT *dst = Bs + rn * LD + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gn < p.N && gk < p.K) ? AT(W[(ulong)gn * p.K + gk]) : AT(0.0f);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            MMA_T a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + (i * 8) * LD + kk, LD);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + (sn + j * 8) * LD + kk, LD, ulong2(0, 0), true);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_m && full_n && p.has_bias == 0u) {
        UNROLL for (uint i = 0; i < TM; i++) {
            UNROLL for (uint j = 0; j < TN; j++) {
                simdgroup_store(acc[i][j], Y + (ulong)(m0 + i * 8) * p.N + (n0 + sn + j * 8), p.N);
            }
        }
        return;
    }

    threadgroup float *st = ((threadgroup float *)As) + sg * 64;
    UNROLL for (uint i = 0; i < TM; i++) {
        UNROLL for (uint j = 0; j < TN; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                const uint m = m0 + i * 8 + (q >> 3);
                const uint n = n0 + sn + j * 8 + (q & 7u);
                if (m < p.M && n < p.N) {
                    float v = st[q];
                    if (p.has_bias & 1u) v += bias[n];
                    if (p.has_bias & 2u) v += Y[(ulong)m * p.N + n];
                    Y[(ulong)m * p.N + n] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void gemm_f32_nt(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[64 * 36];
    threadgroup float Bs[64 * 36];
    gemm_nt_64x64_impl<float, float, simdgroup_float8x8>(X, W, bias, Y, p, As, Bs, tg, tid, sg);
}

kernel void gemm_bf16_nt(
    device const float *X [[buffer(0)]],
    device const bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[64 * 36];
    threadgroup bfloat Bs[64 * 36];
    gemm_nt_64x64_impl<bfloat, bfloat, simdgroup_bfloat8x8>(X, W, bias, Y, p, As, Bs, tg, tid, sg);
}

kernel void gemm_f32_nt_small(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float As[16 * 36];
    threadgroup float Bs[32 * 36];
    gemm_nt_16x32_impl<float, float, simdgroup_float8x8>(X, W, bias, Y, p, As, Bs, tg, tid, sg);
}

kernel void gemm_bf16_nt_small(
    device const float *X [[buffer(0)]],
    device const bfloat *W [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant GemmParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[16 * 36];
    threadgroup bfloat Bs[32 * 36];
    gemm_nt_16x32_impl<bfloat, bfloat, simdgroup_bfloat8x8>(X, W, bias, Y, p, As, Bs, tg, tid, sg);
}

// ============================================================================
// 1a. FP32 Transpose GEMMs for autograd / LoRA backward:
//     - gemm_f32_nn: C[M, N] = beta * C[M, N] + alpha * A[M, K] @ B[K, N] (+ bias[N])
//     - gemm_f32_tn: C[M, N] = beta * C[M, N] + alpha * A[K, M]^T @ B[K, N]
// ============================================================================

struct GemmAlphaParams {
    uint M, N, K;
    uint flags; // bit 0: add bias[n] (NN only)
    float alpha;
    float beta;
};

kernel void gemm_f32_nn(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant GemmAlphaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 64, BN = 64, BK = 32, LD_A = 36, LD_B = 68;
    constexpr uint TM = 4, TN = 4;
    threadgroup float As[BM * LD_A];
    threadgroup float Bs[BK * LD_B];

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sm = (sg >> 1) * 32;
    const uint sn = (sg & 1) * 32;
    const uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const bool full_m = (m0 + BM <= p.M);
    const bool full_n = (n0 + BN <= p.N);
    const bool k_vec4 = ((p.K & 3u) == 0u);
    const bool n_vec4 = ((p.N & 3u) == 0u);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);
        // Load A[m0..m0+64, k0..k0+32] -> As[rm, rk]
        if (full_m && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const float4 av = *((device const float4 *)(A + (ulong)(m0 + rm) * p.K + (k0 + rk)));
                threadgroup float *dst = As + rm * LD_A + rk;
                dst[0] = av.x; dst[1] = av.y; dst[2] = av.z; dst[3] = av.w;
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gm = m0 + rm;
                threadgroup float *dst = As + rm * LD_A + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gm < p.M && gk < p.K) ? A[(ulong)gm * p.K + gk] : 0.0f;
                }
            }
        }
        // Load B[k0..k0+32, n0..n0+64] -> Bs[rk, rn] (coalesced along N)
        if (full_k && full_n && n_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rk = vidx >> 4;
                const uint rn = (vidx & 15u) << 2;
                const float4 bv = *((device const float4 *)(B + (ulong)(k0 + rk) * p.N + (n0 + rn)));
                threadgroup float *dst = Bs + rk * LD_B + rn;
                dst[0] = bv.x; dst[1] = bv.y; dst[2] = bv.z; dst[3] = bv.w;
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rk = vidx >> 4;
                const uint rn = (vidx & 15u) << 2;
                const uint gk = k0 + rk;
                threadgroup float *dst = Bs + rk * LD_B + rn;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gn = n0 + rn + c;
                    dst[c] = (gk < p.K && gn < p.N) ? B[(ulong)gk * p.N + gn] : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + (sm + i * 8) * LD_A + kk, LD_A);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + kk * LD_B + (sn + j * 8), LD_B);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_m && full_n && p.flags == 0u && p.alpha == 1.0f && p.beta == 0.0f) {
        UNROLL for (uint i = 0; i < TM; i++)
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_store(acc[i][j], C + (ulong)(m0 + sm + i * 8) * p.N + (n0 + sn + j * 8), p.N);
        return;
    }

    threadgroup float *st = As + sg * 64;
    UNROLL for (uint i = 0; i < TM; i++) {
        UNROLL for (uint j = 0; j < TN; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                const uint m = m0 + sm + i * 8 + (q >> 3);
                const uint n = n0 + sn + j * 8 + (q & 7u);
                if (m < p.M && n < p.N) {
                    float v = p.alpha * st[q];
                    if (p.flags & 1u) v += bias[n];
                    const ulong idx = (ulong)m * p.N + n;
                    C[idx] = (p.beta == 0.0f) ? v : (p.beta * C[idx] + v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void gemm_f32_nn_small(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *C [[buffer(3)]],
    constant GemmAlphaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16, BN = 32, BK = 32, LD_A = 36, LD_B = 36;
    constexpr uint TM = 2, TN = 2;
    threadgroup float As[BM * LD_A];
    threadgroup float Bs[BK * LD_B];

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sn = sg * 16;
    const uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const bool full_m = (m0 + BM <= p.M);
    const bool full_n = (n0 + BN <= p.N);
    const bool k_vec4 = ((p.K & 3u) == 0u);
    const bool n_vec4 = ((p.N & 3u) == 0u);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);
        if (full_m && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 2; s++) {
                const uint vidx = tid + s * 64;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const float4 av = *((device const float4 *)(A + (ulong)(m0 + rm) * p.K + (k0 + rk)));
                threadgroup float *dst = As + rm * LD_A + rk;
                dst[0] = av.x; dst[1] = av.y; dst[2] = av.z; dst[3] = av.w;
            }
        } else {
            UNROLL for (uint s = 0; s < 2; s++) {
                const uint vidx = tid + s * 64;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gm = m0 + rm;
                threadgroup float *dst = As + rm * LD_A + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gm < p.M && gk < p.K) ? A[(ulong)gm * p.K + gk] : 0.0f;
                }
            }
        }
        if (full_k && full_n && n_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 64;
                const uint rk = vidx >> 3;
                const uint rn = (vidx & 7u) << 2;
                const float4 bv = *((device const float4 *)(B + (ulong)(k0 + rk) * p.N + (n0 + rn)));
                threadgroup float *dst = Bs + rk * LD_B + rn;
                dst[0] = bv.x; dst[1] = bv.y; dst[2] = bv.z; dst[3] = bv.w;
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 64;
                const uint rk = vidx >> 3;
                const uint rn = (vidx & 7u) << 2;
                const uint gk = k0 + rk;
                threadgroup float *dst = Bs + rk * LD_B + rn;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gn = n0 + rn + c;
                    dst[c] = (gk < p.K && gn < p.N) ? B[(ulong)gk * p.N + gn] : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + (i * 8) * LD_A + kk, LD_A);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + kk * LD_B + (sn + j * 8), LD_B);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_m && full_n && p.flags == 0u && p.alpha == 1.0f && p.beta == 0.0f) {
        UNROLL for (uint i = 0; i < TM; i++)
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_store(acc[i][j], C + (ulong)(m0 + i * 8) * p.N + (n0 + sn + j * 8), p.N);
        return;
    }

    threadgroup float *st = As + sg * 64;
    UNROLL for (uint i = 0; i < TM; i++) {
        UNROLL for (uint j = 0; j < TN; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                const uint m = m0 + i * 8 + (q >> 3);
                const uint n = n0 + sn + j * 8 + (q & 7u);
                if (m < p.M && n < p.N) {
                    float v = p.alpha * st[q];
                    if (p.flags & 1u) v += bias[n];
                    const ulong idx = (ulong)m * p.N + n;
                    C[idx] = (p.beta == 0.0f) ? v : (p.beta * C[idx] + v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void gemm_f32_tn(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GemmAlphaParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 64, BN = 64, BK = 32, LD_A = 68, LD_B = 68;
    constexpr uint TM = 4, TN = 4;
    threadgroup float As[BK * LD_A];
    threadgroup float Bs[BK * LD_B];

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sm = (sg >> 1) * 32;
    const uint sn = (sg & 1) * 32;
    const uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const bool full_m = (m0 + BM <= p.M);
    const bool full_n = (n0 + BN <= p.N);
    const bool m_vec4 = ((p.M & 3u) == 0u);
    const bool n_vec4 = ((p.N & 3u) == 0u);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);
        // Load A[k0..k0+32, m0..m0+64] -> As[rk, rm] (coalesced along M)
        if (full_k && full_m && m_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rk = vidx >> 4;
                const uint rm = (vidx & 15u) << 2;
                const float4 av = *((device const float4 *)(A + (ulong)(k0 + rk) * p.M + (m0 + rm)));
                threadgroup float *dst = As + rk * LD_A + rm;
                dst[0] = av.x; dst[1] = av.y; dst[2] = av.z; dst[3] = av.w;
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rk = vidx >> 4;
                const uint rm = (vidx & 15u) << 2;
                const uint gk = k0 + rk;
                threadgroup float *dst = As + rk * LD_A + rm;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gm = m0 + rm + c;
                    dst[c] = (gk < p.K && gm < p.M) ? A[(ulong)gk * p.M + gm] : 0.0f;
                }
            }
        }
        // Load B[k0..k0+32, n0..n0+64] -> Bs[rk, rn] (coalesced along N)
        if (full_k && full_n && n_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rk = vidx >> 4;
                const uint rn = (vidx & 15u) << 2;
                const float4 bv = *((device const float4 *)(B + (ulong)(k0 + rk) * p.N + (n0 + rn)));
                threadgroup float *dst = Bs + rk * LD_B + rn;
                dst[0] = bv.x; dst[1] = bv.y; dst[2] = bv.z; dst[3] = bv.w;
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rk = vidx >> 4;
                const uint rn = (vidx & 15u) << 2;
                const uint gk = k0 + rk;
                threadgroup float *dst = Bs + rk * LD_B + rn;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gn = n0 + rn + c;
                    dst[c] = (gk < p.K && gn < p.N) ? B[(ulong)gk * p.N + gn] : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + kk * LD_A + (sm + i * 8), LD_A, ulong2(0, 0), true);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + kk * LD_B + (sn + j * 8), LD_B);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_m && full_n && p.alpha == 1.0f && p.beta == 0.0f) {
        UNROLL for (uint i = 0; i < TM; i++)
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_store(acc[i][j], C + (ulong)(m0 + sm + i * 8) * p.N + (n0 + sn + j * 8), p.N);
        return;
    }

    threadgroup float *st = As + sg * 64;
    UNROLL for (uint i = 0; i < TM; i++) {
        UNROLL for (uint j = 0; j < TN; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                const uint m = m0 + sm + i * 8 + (q >> 3);
                const uint n = n0 + sn + j * 8 + (q & 7u);
                if (m < p.M && n < p.N) {
                    const float v = p.alpha * st[q];
                    const ulong idx = (ulong)m * p.N + n;
                    C[idx] = (p.beta == 0.0f) ? v : (p.beta * C[idx] + v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void gemm_f32_tn_small(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *C [[buffer(2)]],
    constant GemmAlphaParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint BM = 16, BN = 32, BK = 32, LD_A = 20, LD_B = 36;
    constexpr uint TM = 2, TN = 2;
    threadgroup float As[BK * LD_A];
    threadgroup float Bs[BK * LD_B];

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sn = sg * 16;
    const uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const bool full_m = (m0 + BM <= p.M);
    const bool full_n = (n0 + BN <= p.N);
    const bool m_vec4 = ((p.M & 3u) == 0u);
    const bool n_vec4 = ((p.N & 3u) == 0u);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);
        // Load A[k0..k0+32, m0..m0+16] -> 128 vec4s, 64 threads -> 2 vec4s/thread
        if (full_k && full_m && m_vec4) {
            UNROLL for (uint s = 0; s < 2; s++) {
                const uint vidx = tid + s * 64;
                const uint rk = vidx >> 2;
                const uint rm = (vidx & 3u) << 2;
                const float4 av = *((device const float4 *)(A + (ulong)(k0 + rk) * p.M + (m0 + rm)));
                threadgroup float *dst = As + rk * LD_A + rm;
                dst[0] = av.x; dst[1] = av.y; dst[2] = av.z; dst[3] = av.w;
            }
        } else {
            UNROLL for (uint s = 0; s < 2; s++) {
                const uint vidx = tid + s * 64;
                const uint rk = vidx >> 2;
                const uint rm = (vidx & 3u) << 2;
                const uint gk = k0 + rk;
                threadgroup float *dst = As + rk * LD_A + rm;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gm = m0 + rm + c;
                    dst[c] = (gk < p.K && gm < p.M) ? A[(ulong)gk * p.M + gm] : 0.0f;
                }
            }
        }
        // Load B[k0..k0+32, n0..n0+32] -> 256 vec4s, 64 threads -> 4 vec4s/thread
        if (full_k && full_n && n_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 64;
                const uint rk = vidx >> 3;
                const uint rn = (vidx & 7u) << 2;
                const float4 bv = *((device const float4 *)(B + (ulong)(k0 + rk) * p.N + (n0 + rn)));
                threadgroup float *dst = Bs + rk * LD_B + rn;
                dst[0] = bv.x; dst[1] = bv.y; dst[2] = bv.z; dst[3] = bv.w;
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 64;
                const uint rk = vidx >> 3;
                const uint rn = (vidx & 7u) << 2;
                const uint gk = k0 + rk;
                threadgroup float *dst = Bs + rk * LD_B + rn;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gn = n0 + rn + c;
                    dst[c] = (gk < p.K && gn < p.N) ? B[(ulong)gk * p.N + gn] : 0.0f;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + kk * LD_A + (i * 8), LD_A, ulong2(0, 0), true);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + kk * LD_B + (sn + j * 8), LD_B);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_m && full_n && p.alpha == 1.0f && p.beta == 0.0f) {
        UNROLL for (uint i = 0; i < TM; i++)
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_store(acc[i][j], C + (ulong)(m0 + i * 8) * p.N + (n0 + sn + j * 8), p.N);
        return;
    }

    threadgroup float *st = As + sg * 64;
    UNROLL for (uint i = 0; i < TM; i++) {
        UNROLL for (uint j = 0; j < TN; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                const uint m = m0 + i * 8 + (q >> 3);
                const uint n = n0 + sn + j * 8 + (q & 7u);
                if (m < p.M && n < p.N) {
                    const float v = p.alpha * st[q];
                    const ulong idx = (ulong)m * p.N + n;
                    C[idx] = (p.beta == 0.0f) ? v : (p.beta * C[idx] + v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 1b. Fused On-the-Fly Dequantizing GEMM (Q8 symmetric & Q4 affine, G=32 or per-row)
//     Stages weights directly from 1 byte (Q8) / 0.5 byte (Q4) into bfloat SMEM
//     and executes native hardware simdgroup_bfloat8x8 MMA -> FP32 accumulators.
// ============================================================================

struct GemmQParams {
    uint M, N, K;
    uint has_bias; // bit 0: add bias[n], bit 1: accumulate into Y
    uint n_groups; // 1 for per-row (colabfold-metal INT8), or (K+31)/32 for G=32
};

template <bool IS_Q4>
inline void gemm_q_nt_64x64_impl(
    device const float *X,
    device const uchar *W,
    device const void *scales_raw,
    device const float *bias,
    device float *Y,
    constant GemmQParams &p,
    threadgroup bfloat *As,
    threadgroup bfloat *Bs,
    uint3 tg,
    uint tid,
    uint sg
) {
    constexpr uint BM = 64, BN = 64, BK = 32, LD = 36;
    constexpr uint TM = 4, TN = 4;

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sm = (sg >> 1) * 32;
    const uint sn = (sg & 1) * 32;
    const uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const bool full_m = (m0 + BM <= p.M);
    const bool full_n = (n0 + BN <= p.N);
    const bool k_vec4 = ((p.K & 3u) == 0u);
    const bool k_vec8 = ((p.K & 7u) == 0u);

    device const char *Wq8 = (device const char *)W;
    device const float *sc_f32 = (device const float *)scales_raw;
    device const half2 *sc_h2 = (device const half2 *)scales_raw;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);
        const uint grp = (p.n_groups > 1u) ? (k0 >> 5) : 0u;

        // Load X[m0..m0+64, k0..k0+32] -> As as bfloat
        if (full_m && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const float4 xv = *((device const float4 *)(X + (ulong)(m0 + rm) * p.K + (k0 + rk)));
                threadgroup bfloat *dst = As + rm * LD + rk;
                dst[0] = bfloat(xv.x);
                dst[1] = bfloat(xv.y);
                dst[2] = bfloat(xv.z);
                dst[3] = bfloat(xv.w);
            }
        } else {
            UNROLL for (uint s = 0; s < 4; s++) {
                const uint vidx = tid + s * 128;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gm = m0 + rm;
                threadgroup bfloat *dst = As + rm * LD + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gm < p.M && gk < p.K) ? bfloat(X[(ulong)gm * p.K + gk]) : bfloat(0.0f);
                }
            }
        }

        // Fused on-the-fly dequantize W[n0..n0+64, k0..k0+32] -> Bs as bfloat
        if (!IS_Q4) {
            if (full_n && full_k && k_vec4) {
                UNROLL for (uint s = 0; s < 4; s++) {
                    const uint vidx = tid + s * 128;
                    const uint rn = vidx >> 3;
                    const uint rk = (vidx & 7u) << 2;
                    const uint gn = n0 + rn;
                    const char4 q = *((device const char4 *)(Wq8 + (ulong)gn * p.K + (k0 + rk)));
                    const float sc = sc_f32[(ulong)gn * p.n_groups + grp];
                    threadgroup bfloat *dst = Bs + rn * LD + rk;
                    dst[0] = bfloat(float(q.x) * sc);
                    dst[1] = bfloat(float(q.y) * sc);
                    dst[2] = bfloat(float(q.z) * sc);
                    dst[3] = bfloat(float(q.w) * sc);
                }
            } else {
                UNROLL for (uint s = 0; s < 4; s++) {
                    const uint vidx = tid + s * 128;
                    const uint rn = vidx >> 3;
                    const uint rk = (vidx & 7u) << 2;
                    const uint gn = n0 + rn;
                    const float sc = (gn < p.N) ? sc_f32[(ulong)gn * p.n_groups + grp] : 0.0f;
                    threadgroup bfloat *dst = Bs + rn * LD + rk;
                    UNROLL for (uint c = 0; c < 4; c++) {
                        const uint gk = k0 + rk + c;
                        dst[c] = (gn < p.N && gk < p.K) ? bfloat(float(Wq8[(ulong)gn * p.K + gk]) * sc) : bfloat(0.0f);
                    }
                }
            }
        } else {
            // Q4 affine: 2 nibbles/byte, half2(scale, bias) per group of 32 weights
            if (full_n && full_k && k_vec8) {
                UNROLL for (uint s = 0; s < 2; s++) {
                    const uint vidx = tid + s * 128;
                    const uint rn = vidx >> 2;
                    const uint rk = (vidx & 3u) << 3;
                    const uint gn = n0 + rn;
                    const uchar4 pk = *((device const uchar4 *)(W + (((ulong)gn * p.K + (k0 + rk)) >> 1)));
                    const half2 sb = sc_h2[(ulong)gn * p.n_groups + grp];
                    const float sc = float(sb.x);
                    const float bz = float(sb.y);
                    threadgroup bfloat *dst = Bs + rn * LD + rk;
                    dst[0] = bfloat(float(pk.x & 0x0Fu) * sc + bz);
                    dst[1] = bfloat(float(pk.x >> 4) * sc + bz);
                    dst[2] = bfloat(float(pk.y & 0x0Fu) * sc + bz);
                    dst[3] = bfloat(float(pk.y >> 4) * sc + bz);
                    dst[4] = bfloat(float(pk.z & 0x0Fu) * sc + bz);
                    dst[5] = bfloat(float(pk.z >> 4) * sc + bz);
                    dst[6] = bfloat(float(pk.w & 0x0Fu) * sc + bz);
                    dst[7] = bfloat(float(pk.w >> 4) * sc + bz);
                }
            } else {
                UNROLL for (uint s = 0; s < 2; s++) {
                    const uint vidx = tid + s * 128;
                    const uint rn = vidx >> 2;
                    const uint rk = (vidx & 3u) << 3;
                    const uint gn = n0 + rn;
                    const half2 sb = (gn < p.N) ? sc_h2[(ulong)gn * p.n_groups + grp] : half2(0.0h, 0.0h);
                    const float sc = float(sb.x);
                    const float bz = float(sb.y);
                    threadgroup bfloat *dst = Bs + rn * LD + rk;
                    UNROLL for (uint c = 0; c < 8; c++) {
                        const uint gk = k0 + rk + c;
                        if (gn < p.N && gk < p.K) {
                            const uchar byte = W[((ulong)gn * p.K + gk) >> 1];
                            const uint nib = (gk & 1u) ? (byte >> 4) : (byte & 0x0Fu);
                            dst[c] = bfloat(float(nib) * sc + bz);
                        } else {
                            dst[c] = bfloat(0.0f);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_bfloat8x8 a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + (sm + i * 8) * LD + kk, LD);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + (sn + j * 8) * LD + kk, LD, ulong2(0, 0), true);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_m && full_n && p.has_bias == 0u) {
        UNROLL for (uint i = 0; i < TM; i++) {
            UNROLL for (uint j = 0; j < TN; j++) {
                simdgroup_store(acc[i][j], Y + (ulong)(m0 + sm + i * 8) * p.N + (n0 + sn + j * 8), p.N);
            }
        }
        return;
    }

    threadgroup float *st = ((threadgroup float *)As) + sg * 64;
    UNROLL for (uint i = 0; i < TM; i++) {
        UNROLL for (uint j = 0; j < TN; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                const uint m = m0 + sm + i * 8 + (q >> 3);
                const uint n = n0 + sn + j * 8 + (q & 7u);
                if (m < p.M && n < p.N) {
                    float v = st[q];
                    if (p.has_bias & 1u) v += bias[n];
                    if (p.has_bias & 2u) v += Y[(ulong)m * p.N + n];
                    Y[(ulong)m * p.N + n] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

template <bool IS_Q4>
inline void gemm_q_nt_16x32_impl(
    device const float *X,
    device const uchar *W,
    device const void *scales_raw,
    device const float *bias,
    device float *Y,
    constant GemmQParams &p,
    threadgroup bfloat *As,
    threadgroup bfloat *Bs,
    uint3 tg,
    uint tid,
    uint sg
) {
    constexpr uint BM = 16, BN = 32, BK = 32, LD = 36;
    constexpr uint TM = 2, TN = 2;

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sn = sg * 16;
    const uint lane = tid & 31;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    const bool full_m = (m0 + BM <= p.M);
    const bool full_n = (n0 + BN <= p.N);
    const bool k_vec4 = ((p.K & 3u) == 0u);
    const bool k_vec8 = ((p.K & 7u) == 0u);

    device const char *Wq8 = (device const char *)W;
    device const float *sc_f32 = (device const float *)scales_raw;
    device const half2 *sc_h2 = (device const half2 *)scales_raw;

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        const bool full_k = (k0 + BK <= p.K);
        const uint grp = (p.n_groups > 1u) ? (k0 >> 5) : 0u;

        // Load X[m0..m0+16, k0..k0+32] (64 threads -> 2 vec4s/thread)
        if (full_m && full_k && k_vec4) {
            UNROLL for (uint s = 0; s < 2; s++) {
                const uint vidx = tid + s * 64;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const float4 xv = *((device const float4 *)(X + (ulong)(m0 + rm) * p.K + (k0 + rk)));
                threadgroup bfloat *dst = As + rm * LD + rk;
                dst[0] = bfloat(xv.x);
                dst[1] = bfloat(xv.y);
                dst[2] = bfloat(xv.z);
                dst[3] = bfloat(xv.w);
            }
        } else {
            UNROLL for (uint s = 0; s < 2; s++) {
                const uint vidx = tid + s * 64;
                const uint rm = vidx >> 3;
                const uint rk = (vidx & 7u) << 2;
                const uint gm = m0 + rm;
                threadgroup bfloat *dst = As + rm * LD + rk;
                UNROLL for (uint c = 0; c < 4; c++) {
                    const uint gk = k0 + rk + c;
                    dst[c] = (gm < p.M && gk < p.K) ? bfloat(X[(ulong)gm * p.K + gk]) : bfloat(0.0f);
                }
            }
        }

        // Fused on-the-fly dequantize W[n0..n0+32, k0..k0+32] -> Bs
        if (!IS_Q4) {
            if (full_n && full_k && k_vec4) {
                UNROLL for (uint s = 0; s < 4; s++) {
                    const uint vidx = tid + s * 64;
                    const uint rn = vidx >> 3;
                    const uint rk = (vidx & 7u) << 2;
                    const uint gn = n0 + rn;
                    const char4 q = *((device const char4 *)(Wq8 + (ulong)gn * p.K + (k0 + rk)));
                    const float sc = sc_f32[(ulong)gn * p.n_groups + grp];
                    threadgroup bfloat *dst = Bs + rn * LD + rk;
                    dst[0] = bfloat(float(q.x) * sc);
                    dst[1] = bfloat(float(q.y) * sc);
                    dst[2] = bfloat(float(q.z) * sc);
                    dst[3] = bfloat(float(q.w) * sc);
                }
            } else {
                UNROLL for (uint s = 0; s < 4; s++) {
                    const uint vidx = tid + s * 64;
                    const uint rn = vidx >> 3;
                    const uint rk = (vidx & 7u) << 2;
                    const uint gn = n0 + rn;
                    const float sc = (gn < p.N) ? sc_f32[(ulong)gn * p.n_groups + grp] : 0.0f;
                    threadgroup bfloat *dst = Bs + rn * LD + rk;
                    UNROLL for (uint c = 0; c < 4; c++) {
                        const uint gk = k0 + rk + c;
                        dst[c] = (gn < p.N && gk < p.K) ? bfloat(float(Wq8[(ulong)gn * p.K + gk]) * sc) : bfloat(0.0f);
                    }
                }
            }
        } else {
            if (full_n && full_k && k_vec8) {
                UNROLL for (uint s = 0; s < 2; s++) {
                    const uint vidx = tid + s * 64;
                    const uint rn = vidx >> 2;
                    const uint rk = (vidx & 3u) << 3;
                    const uint gn = n0 + rn;
                    const uchar4 pk = *((device const uchar4 *)(W + (((ulong)gn * p.K + (k0 + rk)) >> 1)));
                    const half2 sb = sc_h2[(ulong)gn * p.n_groups + grp];
                    const float sc = float(sb.x);
                    const float bz = float(sb.y);
                    threadgroup bfloat *dst = Bs + rn * LD + rk;
                    dst[0] = bfloat(float(pk.x & 0x0Fu) * sc + bz);
                    dst[1] = bfloat(float(pk.x >> 4) * sc + bz);
                    dst[2] = bfloat(float(pk.y & 0x0Fu) * sc + bz);
                    dst[3] = bfloat(float(pk.y >> 4) * sc + bz);
                    dst[4] = bfloat(float(pk.z & 0x0Fu) * sc + bz);
                    dst[5] = bfloat(float(pk.z >> 4) * sc + bz);
                    dst[6] = bfloat(float(pk.w & 0x0Fu) * sc + bz);
                    dst[7] = bfloat(float(pk.w >> 4) * sc + bz);
                }
            } else {
                UNROLL for (uint s = 0; s < 2; s++) {
                    const uint vidx = tid + s * 64;
                    const uint rn = vidx >> 2;
                    const uint rk = (vidx & 3u) << 3;
                    const uint gn = n0 + rn;
                    const half2 sb = (gn < p.N) ? sc_h2[(ulong)gn * p.n_groups + grp] : half2(0.0h, 0.0h);
                    const float sc = float(sb.x);
                    const float bz = float(sb.y);
                    threadgroup bfloat *dst = Bs + rn * LD + rk;
                    UNROLL for (uint c = 0; c < 8; c++) {
                        const uint gk = k0 + rk + c;
                        if (gn < p.N && gk < p.K) {
                            const uchar byte = W[((ulong)gn * p.K + gk) >> 1];
                            const uint nib = (gk & 1u) ? (byte >> 4) : (byte & 0x0Fu);
                            dst[c] = bfloat(float(nib) * sc + bz);
                        } else {
                            dst[c] = bfloat(0.0f);
                        }
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_bfloat8x8 a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + (i * 8) * LD + kk, LD);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + (sn + j * 8) * LD + kk, LD, ulong2(0, 0), true);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_m && full_n && p.has_bias == 0u) {
        UNROLL for (uint i = 0; i < TM; i++) {
            UNROLL for (uint j = 0; j < TN; j++) {
                simdgroup_store(acc[i][j], Y + (ulong)(m0 + i * 8) * p.N + (n0 + sn + j * 8), p.N);
            }
        }
        return;
    }

    threadgroup float *st = ((threadgroup float *)As) + sg * 64;
    UNROLL for (uint i = 0; i < TM; i++) {
        UNROLL for (uint j = 0; j < TN; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                const uint m = m0 + i * 8 + (q >> 3);
                const uint n = n0 + sn + j * 8 + (q & 7u);
                if (m < p.M && n < p.N) {
                    float v = st[q];
                    if (p.has_bias & 1u) v += bias[n];
                    if (p.has_bias & 2u) v += Y[(ulong)m * p.N + n];
                    Y[(ulong)m * p.N + n] = v;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void gemm_q8_nt(
    device const float *X [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *Y [[buffer(4)]],
    constant GemmQParams &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[64 * 36];
    threadgroup bfloat Bs[64 * 36];
    gemm_q_nt_64x64_impl<false>(X, W, scales, bias, Y, p, As, Bs, tg, tid, sg);
}

kernel void gemm_q8_nt_small(
    device const float *X [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *Y [[buffer(4)]],
    constant GemmQParams &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[16 * 36];
    threadgroup bfloat Bs[32 * 36];
    gemm_q_nt_16x32_impl<false>(X, W, scales, bias, Y, p, As, Bs, tg, tid, sg);
}

kernel void gemm_q4_nt(
    device const float *X [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const half2 *scales [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *Y [[buffer(4)]],
    constant GemmQParams &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[64 * 36];
    threadgroup bfloat Bs[64 * 36];
    gemm_q_nt_64x64_impl<true>(X, W, scales, bias, Y, p, As, Bs, tg, tid, sg);
}

kernel void gemm_q4_nt_small(
    device const float *X [[buffer(0)]],
    device const uchar *W [[buffer(1)]],
    device const half2 *scales [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device float *Y [[buffer(4)]],
    constant GemmQParams &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    threadgroup bfloat As[16 * 36];
    threadgroup bfloat Bs[32 * 36];
    gemm_q_nt_16x32_impl<true>(X, W, scales, bias, Y, p, As, Bs, tg, tid, sg);
}

// ============================================================================
// 2. Normalization: LayerNorm, RMSNorm (standard & SimpleFold2 QK-norm), ModulateLN
// ============================================================================

struct NormParams {
    uint rows;
    uint dim;
    float eps;
    uint flags; // LayerNorm: bit0=has_weight, bit1=has_bias; RMSNorm: bit0=has_weight, bit1=eps_outside_sqrt
};

kernel void layer_norm(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant NormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float *xr = X + (ulong)row * p.dim;
    device float *yr = Y + (ulong)row * p.dim;
    const bool has_w = (p.flags & 1) != 0;
    const bool has_b = (p.flags & 2) != 0;

    // Single-pass register-cached fast path (1 simdgroup, zero barriers, 3x fewer global reads)
    if (tg_size == 32 && p.dim <= 256) {
        float reg[8];
        const uint chunks = (p.dim + 31) >> 5;
        float sum = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            const float v = (i < p.dim) ? xr[i] : 0.0f;
            reg[c] = v;
            sum += v;
        }
        const float mean = simd_sum(sum) / float(p.dim);
        float vsum = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            if (i < p.dim) {
                const float d = reg[c] - mean;
                vsum += d * d;
            }
        }
        const float inv_std = rsqrt(simd_sum(vsum) / float(p.dim) + p.eps);
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            if (i < p.dim) {
                float v = (reg[c] - mean) * inv_std;
                if (has_w) v *= W[i];
                if (has_b) v += B[i];
                yr[i] = v;
            }
        }
        return;
    }

    threadgroup float sbuf_m[32];
    threadgroup float sbuf_v[32];
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) sum += xr[i];
    sum = simd_sum(sum);
    if (tid % 32 == 0) sbuf_m[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float v = (tid < (tg_size + 31) / 32) ? sbuf_m[tid] : 0.0f;
        float tot = simd_sum(v);
        if (tid == 0) sbuf_m[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sbuf_m[0] / float(p.dim);

    float vsum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (tid % 32 == 0) sbuf_v[tid / 32] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float v = (tid < (tg_size + 31) / 32) ? sbuf_v[tid] : 0.0f;
        float tot = simd_sum(v);
        if (tid == 0) sbuf_v[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt(sbuf_v[0] / float(p.dim) + p.eps);

    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = (xr[i] - mean) * inv_std;
        if (has_w) v *= W[i];
        if (has_b) v += B[i];
        yr[i] = v;
    }
}

kernel void rms_norm(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant NormParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float *xr = X + (ulong)row * p.dim;
    device float *yr = Y + (ulong)row * p.dim;
    const bool has_w = (p.flags & 1) != 0;
    const bool eps_out = (p.flags & 2) != 0;

    if (tg_size == 32 && p.dim <= 256) {
        float reg[8];
        const uint chunks = (p.dim + 31) >> 5;
        float sq = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            const float v = (i < p.dim) ? xr[i] : 0.0f;
            reg[c] = v;
            sq += v * v;
        }
        const float tot = simd_sum(sq);
        const float inv_rms = eps_out
            ? (1.0f / (sqrt(tot) * rsqrt(float(p.dim)) + p.eps))
            : rsqrt(tot / float(p.dim) + p.eps);
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            if (i < p.dim) {
                float v = reg[c] * inv_rms;
                if (has_w) v *= W[i];
                yr[i] = v;
            }
        }
        return;
    }

    threadgroup float sbuf[32];
    float sq = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = xr[i];
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (tid % 32 == 0) sbuf[tid / 32] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float v = (tid < (tg_size + 31) / 32) ? sbuf[tid] : 0.0f;
        float tot = simd_sum(v);
        if (tid == 0) sbuf[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = eps_out
        ? (1.0f / (sqrt(sbuf[0]) * rsqrt(float(p.dim)) + p.eps))
        : rsqrt(sbuf[0] / float(p.dim) + p.eps);

    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = xr[i] * inv_rms;
        if (has_w) v *= W[i];
        yr[i] = v;
    }
}

// Fused non-affine LayerNorm + AdaLN modulation: Y[r, c] = LN(X[r, c]) * (1 + scale[c]) + shift[c]
struct ModParams {
    uint rows;
    uint dim;
    float eps;
    uint shift_off;
    uint scale_off;
};

kernel void modulate_ln(
    device const float *X [[buffer(0)]],
    device const float *mod [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant ModParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float *xr = X + (ulong)row * p.dim;
    device float *yr = Y + (ulong)row * p.dim;
    device const float *shift = mod + p.shift_off;
    device const float *scale = mod + p.scale_off;

    if (tg_size == 32 && p.dim <= 256) {
        float reg[8];
        const uint chunks = (p.dim + 31) >> 5;
        float sum = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            const float v = (i < p.dim) ? xr[i] : 0.0f;
            reg[c] = v;
            sum += v;
        }
        const float mean = simd_sum(sum) / float(p.dim);
        float vsum = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            if (i < p.dim) {
                const float d = reg[c] - mean;
                vsum += d * d;
            }
        }
        const float inv_std = rsqrt(simd_sum(vsum) / float(p.dim) + p.eps);
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            if (i < p.dim) {
                const float n = (reg[c] - mean) * inv_std;
                yr[i] = n * (1.0f + scale[i]) + shift[i];
            }
        }
        return;
    }

    threadgroup float sbuf_m[32];
    threadgroup float sbuf_v[32];
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) sum += xr[i];
    sum = simd_sum(sum);
    if (tid % 32 == 0) sbuf_m[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float v = (tid < (tg_size + 31) / 32) ? sbuf_m[tid] : 0.0f;
        float tot = simd_sum(v);
        if (tid == 0) sbuf_m[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sbuf_m[0] / float(p.dim);

    float vsum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (tid % 32 == 0) sbuf_v[tid / 32] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float v = (tid < (tg_size + 31) / 32) ? sbuf_v[tid] : 0.0f;
        float tot = simd_sum(v);
        if (tid == 0) sbuf_v[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt(sbuf_v[0] / float(p.dim) + p.eps);

    for (uint i = tid; i < p.dim; i += tg_size) {
        float n = (xr[i] - mean) * inv_std;
        yr[i] = n * (1.0f + scale[i]) + shift[i];
    }
}

// ============================================================================
// 3. Elementwise activations & residual ops
// ============================================================================

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

kernel void silu_inplace(
    device float *X [[buffer(0)]],
    constant uint &n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) X[i] = silu_f(X[i]);
}

// out[i] = silu(a[i]) * b[i]
kernel void silu_mul(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *O [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) O[i] = silu_f(A[i]) * B[i];
}

// ESMC split-half SwiGLU: X is [rows, 2*H], O is [rows, H], O[r, j] = silu(X[r, j]) * X[r, j + H]
struct SplitParams { uint rows; uint half_dim; };
kernel void swiglu_split(
    device const float *X [[buffer(0)]],
    device float *O [[buffer(1)]],
    constant SplitParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint j = gid.x, r = gid.y;
    if (r >= p.rows || j >= p.half_dim) return;
    const ulong base = (ulong)r * (2 * p.half_dim);
    O[(ulong)r * p.half_dim + j] = silu_f(X[base + j]) * X[base + p.half_dim + j];
}

// X[r, c] += gate[c] * Y[r, c]
struct GateParams { uint rows; uint dim; uint gate_off; };
kernel void gated_add(
    device float *X [[buffer(0)]],
    device const float *Y [[buffer(1)]],
    device const float *mod [[buffer(2)]],
    constant GateParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x, r = gid.y;
    if (r >= p.rows || c >= p.dim) return;
    const ulong idx = (ulong)r * p.dim + c;
    X[idx] += mod[p.gate_off + c] * Y[idx];
}

// X[i] += alpha * Y[i]
struct ScaleAddParams { uint n; float alpha; };
kernel void add_scaled(
    device float *X [[buffer(0)]],
    device const float *Y [[buffer(1)]],
    constant ScaleAddParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < p.n) X[i] += p.alpha * Y[i];
}

// Clip in-place to [-limit, +limit]
struct ClipParams { uint n; float limit; };
kernel void clip_inplace(
    device float *X [[buffer(0)]],
    constant ClipParams &p [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < p.n) X[i] = clamp(X[i], -p.limit, p.limit);
}

// ============================================================================
// 4. Rotary Position Embeddings (1D half-split for ESMC/E1 & N-dim interleaved for SimpleFold2)
// ============================================================================

// ESMC / E1 1D RoPE on X[L, H, D] in-place.
// cos_tab, sin_tab are [L, D] (pre-indexed by position_ids).
// rotate_half: first half uses -second half, second half uses +first half.
struct Rope1DParams { uint L; uint H; uint D; };
kernel void rope_1d(
    device float *X [[buffer(0)]],
    device const float *cos_tab [[buffer(1)]],
    device const float *sin_tab [[buffer(2)]],
    constant Rope1DParams &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint j = gid.x; // 0 .. D/2 - 1
    const uint h = gid.y;
    const uint l = gid.z;
    const uint half_d = p.D / 2;
    if (j >= half_d || h >= p.H || l >= p.L) return;
    const ulong base = ((ulong)l * p.H + h) * p.D;
    const float x1 = X[base + j];
    const float x2 = X[base + j + half_d];
    const float c1 = cos_tab[(ulong)l * p.D + j];
    const float s1 = sin_tab[(ulong)l * p.D + j];
    const float c2 = cos_tab[(ulong)l * p.D + j + half_d];
    const float s2 = sin_tab[(ulong)l * p.D + j + half_d];
    X[base + j]          = x1 * c1 - x2 * s1;
    X[base + j + half_d] = x2 * c2 + x1 * s2;
}

// SimpleFold2 NDimRoPE on packed QKV[L, 3, H, D] (or separate Q/K[L, H, D]):
// Interleaved even/odd pairs: (even*c - odd*s, even*s + odd*c).
// cos_tab, sin_tab are [L, D/2].
struct RopeNDParams { uint L; uint H; uint D; uint qkv_stride; uint qkv_off; };
kernel void rope_nd(
    device float *X [[buffer(0)]],
    device const float *cos_tab [[buffer(1)]],
    device const float *sin_tab [[buffer(2)]],
    constant RopeNDParams &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint pair = gid.x; // 0 .. D/2 - 1
    const uint h = gid.y;
    const uint l = gid.z;
    const uint half_d = p.D / 2;
    if (pair >= half_d || h >= p.H || l >= p.L) return;
    const ulong base = (ulong)l * p.qkv_stride + p.qkv_off + (ulong)h * p.D + pair * 2;
    const float even = X[base];
    const float odd  = X[base + 1];
    const float c = cos_tab[(ulong)l * half_d + pair];
    const float s = sin_tab[(ulong)l * half_d + pair];
    X[base]     = even * c - odd * s;
    X[base + 1] = even * s + odd * c;
}

// Split packed QKV[L, 3 * C] into separate Q[L, C], K[L, C], V[L, C].
struct SplitQkvParams { uint L; uint C; };
kernel void split_qkv(
    device const float *QKV [[buffer(0)]],
    device float *Q [[buffer(1)]],
    device float *K [[buffer(2)]],
    device float *V [[buffer(3)]],
    constant SplitQkvParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x, l = gid.y;
    if (l >= p.L || c >= p.C) return;
    const ulong src = (ulong)l * (3 * p.C);
    const ulong dst = (ulong)l * p.C + c;
    Q[dst] = QKV[src + c];
    K[dst] = QKV[src + p.C + c];
    V[dst] = QKV[src + 2 * p.C + c];
}

// ============================================================================
// 5. Online-softmax Scaled Dot-Product Attention (Global + Block-Local Window)
//    Layout: Q[L, H_q, D], K[L, H_kv, D], V[L, H_kv, D], O[L, H_q, D].
//    1 SIMD group (32 threads) per (query row l, head h). O(1) extra memory!
// ============================================================================

struct SdpaParams {
    uint L;
    uint H_q;
    uint H_kv;
    uint D;
    float scale;
    uint mask_mode;  // 0=none, 1=u8 mask[L*L], 2=u32 seq_ids within (==), 3=u32 seq_ids causal (>=), 4=f32 bias[L, L, H_q]
    uint n_queries;  // >0 enables SimpleFold2 block-local windowing
    uint n_keys;
};

kernel void sdpa(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const uchar *mask_buf [[buffer(3)]],
    device float *O [[buffer(4)]],
    constant SdpaParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint l = tg.x;
    const uint h = tg.y;
    if (l >= p.L || h >= p.H_q) return;

    const uint h_kv = h / (p.H_q / p.H_kv);
    const ulong q_base = ((ulong)l * p.H_q + h) * p.D;

    // Supports head_dim up to 256 (8 registers/lane * 32 lanes).
    float q_reg[8];
    float acc[8];
    const uint chunks = (p.D + 31) / 32;
    for (uint c = 0; c < chunks; c++) {
        const uint d = lane + c * 32;
        q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    uint k_lo = 0;
    uint k_hi = p.L;
    if (p.n_queries > 0) {
        const int block_start = int((l / p.n_queries) * p.n_queries);
        const int off_lo = int((p.n_keys - p.n_queries) / 2);
        const int off_hi = int((p.n_queries + p.n_keys) / 2);
        k_lo = uint(max(0, block_start - off_lo));
        k_hi = uint(min(int(p.L), block_start + off_hi));
    }

    device const uint *seq_ids = (device const uint *)mask_buf;
    device const float *attn_bias = (device const float *)mask_buf;
    const uint q_sid = (p.mask_mode == 2 || p.mask_mode == 3) ? seq_ids[l] : 0;

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint k = k_lo; k < k_hi; k++) {
        if (p.mask_mode == 1 && mask_buf[(ulong)l * p.L + k] == 0) continue;
        if (p.mask_mode == 2 && seq_ids[k] != q_sid) continue;
        if (p.mask_mode == 3 && seq_ids[k] > q_sid) continue;
        const ulong kv_base = ((ulong)k * p.H_kv + h_kv) * p.D;
        float partial = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) partial += q_reg[c] * K[kv_base + d];
        }
        float score = simd_sum(partial) * p.scale;
        if (p.mask_mode == 4) {
            score += attn_bias[((ulong)l * p.L + k) * p.H_q + h];
        }
        if (score > m_i) {
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - score);
            l_i = l_i * alpha + 1.0f;
            for (uint c = 0; c < chunks; c++) {
                const uint d = lane + c * 32;
                if (d < p.D) acc[c] = acc[c] * alpha + V[kv_base + d];
            }
            m_i = score;
        } else if (score > -INFINITY) {
            const float prob = exp(score - m_i);
            l_i += prob;
            for (uint c = 0; c < chunks; c++) {
                const uint d = lane + c * 32;
                if (d < p.D) acc[c] += prob * V[kv_base + d];
            }
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < chunks; c++) {
        const uint d = lane + c * 32;
        if (d < p.D) O[q_base + d] = acc[c] * inv_l;
    }
}

// ============================================================================
// 6. SimpleFold2 / PLM helper kernels: Embed, Gather, Pool, Fourier, Concat
// ============================================================================

struct GatherParams { uint n_out; uint dim; };

// out[i, d] = src[idx[i], d]
kernel void gather_rows(
    device const float *src [[buffer(0)]],
    device const uint *idx [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant GatherParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x, i = gid.y;
    if (i >= p.n_out || d >= p.dim) return;
    out[(ulong)i * p.dim + d] = src[(ulong)idx[i] * p.dim + d];
}

// Atom-to-token weighted mean pooling: out[t, d] = sum_a src[pool_idx[t, a], d] * pool_w[t, a]
struct PoolParams { uint n_tokens; uint max_atoms; uint dim; };
kernel void pool_tokens(
    device const float *src [[buffer(0)]],
    device const uint *pool_idx [[buffer(1)]],
    device const float *pool_w [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant PoolParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x, t = gid.y;
    if (t >= p.n_tokens || d >= p.dim) return;
    float acc = 0.0f;
    const ulong row = (ulong)t * p.max_atoms;
    for (uint a = 0; a < p.max_atoms; a++) {
        const float w = pool_w[row + a];
        if (w != 0.0f) acc += src[(ulong)pool_idx[row + a] * p.dim + d] * w;
    }
    out[(ulong)t * p.dim + d] = acc;
}

// FourierEncoding: pos[N, in_dim], freqs[num_freqs] -> out[N, in_dim * 2 * num_freqs]
// Layout per axis a: [sin(pos*f_0)..sin(pos*f_{F-1}), cos(pos*f_0)..cos(pos*f_{F-1})]
struct FourierParams { uint N; uint in_dim; uint num_freqs; uint out_stride; uint out_off; };
kernel void fourier_encode(
    device const float *pos [[buffer(0)]],
    device const float *freqs [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant FourierParams &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint f = gid.x;
    const uint a = gid.y;
    const uint n = gid.z;
    if (f >= p.num_freqs || a >= p.in_dim || n >= p.N) return;
    const float angle = pos[(ulong)n * p.in_dim + a] * freqs[f];
    const ulong base = (ulong)n * p.out_stride + p.out_off + (ulong)a * (2 * p.num_freqs);
    out[base + f]               = sin(angle);
    out[base + p.num_freqs + f] = cos(angle);
}

// Copy rows with column offset: dst[r, dst_off + c] = src[r, src_off + c]
struct CopyColsParams { uint rows; uint cols; uint src_stride; uint src_off; uint dst_stride; uint dst_off; };
kernel void copy_cols(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant CopyColsParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x, r = gid.y;
    if (r >= p.rows || c >= p.cols) return;
    dst[(ulong)r * p.dst_stride + p.dst_off + c] = src[(ulong)r * p.src_stride + p.src_off + c];
}

// ============================================================================
// 7. Confidence Head kernels: Pair outer sum, Triangle Mul, Sigmoid/ReLU, Sym, pLDDT
// ============================================================================

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// out[i] = sigmoid(gate[i]) * val[i]
kernel void sigmoid_mul(
    device const float *gate [[buffer(0)]],
    device const float *val [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) out[i] = sigmoid_f(gate[i]) * val[i];
}

// dst[i] += sigmoid(gate[i]) * val[i]
kernel void sigmoid_mul_add(
    device float *dst [[buffer(0)]],
    device const float *gate [[buffer(1)]],
    device const float *val [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) dst[i] += sigmoid_f(gate[i]) * val[i];
}

kernel void relu_inplace(
    device float *X [[buffer(0)]],
    constant uint &n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) X[i] = max(X[i], 0.0f);
}

// Pair outer sum:
//   mode 0 (init): z[i, j, c]  = a[i, c] + b[j, c] + dist_w[dist_bin[i, j], c]
//   mode 1 (add):  z[i, j, c] += p[i, c] + p[j, C + c]  (where p is [T, 2*C])
struct PairOuterParams { uint T; uint C; uint mode; uint dist_stride; };
kernel void pair_outer_sum(
    device float *Z [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device const uint *dist_bin [[buffer(3)]],
    device const float *dist_w [[buffer(4)]], // [C, n_bins] (linear weight layout: weight[c, bin])
    constant PairOuterParams &p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint j = gid.y;
    const uint i = gid.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    const ulong z_idx = ((ulong)i * p.T + j) * p.C + c;
    if (p.mode == 0) {
        const uint bin = dist_bin[(ulong)i * p.T + j];
        Z[z_idx] = A[(ulong)i * p.C + c] + B[(ulong)j * p.C + c] + dist_w[(ulong)c * p.dist_stride + bin];
    } else {
        Z[z_idx] += A[(ulong)i * (2 * p.C) + c] + A[(ulong)j * (2 * p.C) + p.C + c];
    }
}

// Triangle multiplicative contraction per channel (tiled SMEM + 4x4 register blocking):
//   outgoing (outgoing == 1): out[i, j, c] = sum_k A[i, k, c] * B[j, k, c]
//   incoming (outgoing == 0): out[i, j, c] = sum_k A[k, i, c] * B[k, j, c]
// 256 threads per threadgroup: 16 channels x 4 i-groups x 4 j-groups -> 16x16x16 output tile.
// Cuts global memory traffic by 16x with exact FP32 accumulation order.
struct TriMulParams { uint T; uint C; uint outgoing; };
kernel void tri_mul_contract(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *O [[buffer(2)]],
    constant TriMulParams &p [[buffer(3)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c0 = tg.x * 16;
    const uint j0 = tg.y * 16;
    const uint i0 = tg.z * 16;

    const uint lt_c = tid & 15;
    const uint lt_row = tid >> 4;
    const uint c_load = c0 + lt_c;
    const uint ri_load = i0 + lt_row;
    const uint rj_load = j0 + lt_row;

    const uint tc = tid & 15;
    const uint tj_sub = (tid >> 4) & 3;
    const uint ti_sub = (tid >> 6) & 3;
    const uint c_out = c0 + tc;

    threadgroup float As[4][16][16];
    threadgroup float Bs[4][16][16];

    float acc[4][4];
    for (uint r = 0; r < 4; r++)
        for (uint col = 0; col < 4; col++)
            acc[r][col] = 0.0f;

    const ulong stride_t = (ulong)p.T * p.C;
    for (uint k0 = 0; k0 < p.T; k0 += 4) {
        if (p.outgoing != 0) {
            const bool ok_a = (ri_load < p.T && c_load < p.C);
            const bool ok_b = (rj_load < p.T && c_load < p.C);
            const ulong base_a = (ulong)ri_load * stride_t + c_load;
            const ulong base_b = (ulong)rj_load * stride_t + c_load;
            for (uint kk = 0; kk < 4; kk++) {
                const uint k = k0 + kk;
                As[kk][lt_row][lt_c] = (ok_a && k < p.T) ? A[base_a + (ulong)k * p.C] : 0.0f;
                Bs[kk][lt_row][lt_c] = (ok_b && k < p.T) ? B[base_b + (ulong)k * p.C] : 0.0f;
            }
        } else {
            const bool ok_a = (ri_load < p.T && c_load < p.C);
            const bool ok_b = (rj_load < p.T && c_load < p.C);
            const ulong col_a = (ulong)ri_load * p.C + c_load;
            const ulong col_b = (ulong)rj_load * p.C + c_load;
            for (uint kk = 0; kk < 4; kk++) {
                const uint k = k0 + kk;
                As[kk][lt_row][lt_c] = (ok_a && k < p.T) ? A[(ulong)k * stride_t + col_a] : 0.0f;
                Bs[kk][lt_row][lt_c] = (ok_b && k < p.T) ? B[(ulong)k * stride_t + col_b] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 4; kk++) {
            const float a0 = As[kk][ti_sub * 4 + 0][tc];
            const float a1 = As[kk][ti_sub * 4 + 1][tc];
            const float a2 = As[kk][ti_sub * 4 + 2][tc];
            const float a3 = As[kk][ti_sub * 4 + 3][tc];
            const float b0 = Bs[kk][tj_sub * 4 + 0][tc];
            const float b1 = Bs[kk][tj_sub * 4 + 1][tc];
            const float b2 = Bs[kk][tj_sub * 4 + 2][tc];
            const float b3 = Bs[kk][tj_sub * 4 + 3][tc];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c_out < p.C) {
        for (uint r = 0; r < 4; r++) {
            const uint i = i0 + ti_sub * 4 + r;
            if (i >= p.T) continue;
            for (uint col = 0; col < 4; col++) {
                const uint j = j0 + tj_sub * 4 + col;
                if (j < p.T) {
                    O[((ulong)i * p.T + j) * p.C + c_out] = acc[r][col];
                }
            }
        }
    }
}

// Pair symmetrize: out[i, j, c] = src[i, j, c] + src[j, i, c]
struct PairSymParams { uint T; uint C; };
kernel void pair_sym_add(
    device const float *src [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant PairSymParams &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint j = gid.y;
    const uint i = gid.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    out[((ulong)i * p.T + j) * p.C + c] =
        src[((ulong)i * p.T + j) * p.C + c] + src[((ulong)j * p.T + i) * p.C + c];
}

// Per-atom pLDDT projection:
//   A: [N, D], W: [max_slots, D, n_bins], slot_idx: [N] -> out[n, b] = sum_d A[n, d] * W[slot, d, b]
//   1 simdgroup (32 threads) per (atom n, bin b).
struct PlddtProjParams { uint N; uint D; uint n_bins; uint max_slots; };
kernel void plddt_project(
    device const float *A [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const uint *slot_idx [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant PlddtProjParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint b = tg.x;
    const uint n = tg.y;
    if (b >= p.n_bins || n >= p.N) return;
    const uint slot = min(slot_idx[n], p.max_slots - 1);
    device const float *ar = A + (ulong)n * p.D;
    device const float *wr = W + ((ulong)slot * p.D) * p.n_bins + b;
    float sum = 0.0f;
    for (uint d = lane; d < p.D; d += 32) {
        sum += ar[d] * wr[(ulong)d * p.n_bins];
    }
    sum = simd_sum(sum);
    if (lane == 0) out[(ulong)n * p.n_bins + b] = sum;
}

// ============================================================================
// 8. AF3 / Boltz-2 kernels: Triangle Attention, Packed TriMul, MSA PairWeightedAvg,
//    OuterProductMean, AdaLN FMA, Boltz SwiGLU, Windowed Atom Pair & SDPA
// ============================================================================

// Packed Triangle Multiplicative contraction (tiled SMEM + 4x4 register blocking):
// AB is [T, T, 2*C] where first C = a, second C = b.
//   outgoing == 1: out[i, j, c] = sum_k a[i, k, c] * b[j, k, c]
//   outgoing == 0: out[i, j, c] = sum_k a[k, i, c] * b[k, j, c]
kernel void tri_mul_packed(
    device const float *AB [[buffer(0)]],
    device float *O [[buffer(1)]],
    constant TriMulParams &p [[buffer(2)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint c0 = tg.x * 16;
    const uint j0 = tg.y * 16;
    const uint i0 = tg.z * 16;

    const uint lt_c = tid & 15;
    const uint lt_row = tid >> 4;
    const uint c_load = c0 + lt_c;
    const uint ri_load = i0 + lt_row;
    const uint rj_load = j0 + lt_row;

    const uint tc = tid & 15;
    const uint tj_sub = (tid >> 4) & 3;
    const uint ti_sub = (tid >> 6) & 3;
    const uint c_out = c0 + tc;

    threadgroup float As[4][16][16];
    threadgroup float Bs[4][16][16];

    float acc[4][4];
    for (uint r = 0; r < 4; r++)
        for (uint col = 0; col < 4; col++)
            acc[r][col] = 0.0f;

    const ulong c2 = (ulong)p.C * 2;
    const ulong stride_t = (ulong)p.T * c2;
    for (uint k0 = 0; k0 < p.T; k0 += 4) {
        if (p.outgoing != 0) {
            const bool ok_a = (ri_load < p.T && c_load < p.C);
            const bool ok_b = (rj_load < p.T && c_load < p.C);
            const ulong base_a = (ulong)ri_load * stride_t + c_load;
            const ulong base_b = (ulong)rj_load * stride_t + p.C + c_load;
            for (uint kk = 0; kk < 4; kk++) {
                const uint k = k0 + kk;
                As[kk][lt_row][lt_c] = (ok_a && k < p.T) ? AB[base_a + (ulong)k * c2] : 0.0f;
                Bs[kk][lt_row][lt_c] = (ok_b && k < p.T) ? AB[base_b + (ulong)k * c2] : 0.0f;
            }
        } else {
            const bool ok_a = (ri_load < p.T && c_load < p.C);
            const bool ok_b = (rj_load < p.T && c_load < p.C);
            const ulong col_a = (ulong)ri_load * c2 + c_load;
            const ulong col_b = (ulong)rj_load * c2 + p.C + c_load;
            for (uint kk = 0; kk < 4; kk++) {
                const uint k = k0 + kk;
                As[kk][lt_row][lt_c] = (ok_a && k < p.T) ? AB[(ulong)k * stride_t + col_a] : 0.0f;
                Bs[kk][lt_row][lt_c] = (ok_b && k < p.T) ? AB[(ulong)k * stride_t + col_b] : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 4; kk++) {
            const float a0 = As[kk][ti_sub * 4 + 0][tc];
            const float a1 = As[kk][ti_sub * 4 + 1][tc];
            const float a2 = As[kk][ti_sub * 4 + 2][tc];
            const float a3 = As[kk][ti_sub * 4 + 3][tc];
            const float b0 = Bs[kk][tj_sub * 4 + 0][tc];
            const float b1 = Bs[kk][tj_sub * 4 + 1][tc];
            const float b2 = Bs[kk][tj_sub * 4 + 2][tc];
            const float b3 = Bs[kk][tj_sub * 4 + 3][tc];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (c_out < p.C) {
        for (uint r = 0; r < 4; r++) {
            const uint i = i0 + ti_sub * 4 + r;
            if (i >= p.T) continue;
            for (uint col = 0; col < 4; col++) {
                const uint j = j0 + tj_sub * 4 + col;
                if (j < p.T) {
                    O[((ulong)i * p.T + j) * p.C + c_out] = acc[r][col];
                }
            }
        }
    }
}

// Triangle Attention (StartingNode / EndingNode) with fused sigmoid gate G.
// Q, K, V, G, O: [T, T, H, D] (flattened [T*T, H*D]), B: [T, T, H].
//   starting == 1: row i, query (i,j), key/val (i,k), bias B[j, k, h]
//   starting == 0: col j, query (i,j), key/val (k,j), bias B[k, i, h]
// FlashAttention-2 simdgroup_float8x8 MMA: 4 simdgroups (128 threads) = BQ=32 queries x BK=32 keys
// for D <= 32 (32x fewer global K/V reads, hardware MMA QK^T & PV, 32-lane parallel online softmax!).
struct TriAttnParams { uint T; uint H; uint D; float scale; uint starting; uint has_mask; };
kernel void tri_attn(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *G [[buffer(3)]],
    device const float *B [[buffer(4)]],
    device float *O [[buffer(5)]],
    constant TriAttnParams &p [[buffer(6)]],
    device const float *pair_mask [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint sg_q0 = tg.x * 32 + sg * 8;
    const uint fixed_pos = tg.y;
    const uint h = tg.z;
    if (fixed_pos >= p.T || h >= p.H) return;

    const ulong hd = (ulong)p.H * p.D;
    threadgroup float smem[32 * 68 * 2 + 32 * 36]; // 21.5 KB shared across D<=32 and D<=64 paths

    if (p.D <= 32) {
        constexpr uint LD = 36;
        threadgroup float *Ks = smem;
        threadgroup float *Vs = smem + 32 * LD;
        threadgroup float *Ss = smem + 64 * LD;
        threadgroup float *S_sg = Ss + sg * 8 * LD;
        const uint d_tiles = (p.D + 7) >> 3;

        // Load this simdgroup's 8xD Q tile into S_sg -> q_m[0..d_tiles-1]
        for (uint r = 0; r < 8; r++) {
            const uint qp = sg_q0 + r;
            float qv = 0.0f;
            if (qp < p.T && lane < p.D) {
                const uint qi = (p.starting != 0) ? fixed_pos : qp;
                const uint qj = (p.starting != 0) ? qp : fixed_pos;
                qv = Q[((ulong)qi * p.T + qj) * hd + (ulong)h * p.D + lane];
            }
            S_sg[r * LD + lane] = qv;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_m[4];
        for (uint t = 0; t < d_tiles; t++) {
            simdgroup_load(q_m[t], S_sg + t * 8, LD);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float m_i[8];
        float l_i[8];
        float o_acc[8];
        UNROLL for (uint r = 0; r < 8; r++) {
            m_i[r] = -INFINITY;
            l_i[r] = 0.0f;
            o_acc[r] = 0.0f;
        }

        for (uint k0 = 0; k0 < p.T; k0 += 32) {
            // Cooperative load 32xD K & V tiles (each simdgroup loads 8 rows)
            for (uint r = 0; r < 8; r++) {
                const uint kk = sg * 8 + r;
                const uint k = k0 + kk;
                if (k < p.T && lane < p.D) {
                    const ulong kv_base = (p.starting != 0)
                        ? (((ulong)fixed_pos * p.T + k) * hd + (ulong)h * p.D)
                        : (((ulong)k * p.T + fixed_pos) * hd + (ulong)h * p.D);
                    Ks[kk * LD + lane] = K[kv_base + lane];
                    Vs[kk * LD + lane] = V[kv_base + lane];
                } else {
                    Ks[kk * LD + lane] = 0.0f;
                    Vs[kk * LD + lane] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Q_sg[8, D] @ K_tile[32, D]^T -> s_m[4] ([8, 32])
            simdgroup_float8x8 s_m[4];
            UNROLL for (uint b = 0; b < 4; b++) s_m[b] = simdgroup_float8x8(0.0f);
            for (uint t = 0; t < d_tiles; t++) {
                UNROLL for (uint b = 0; b < 4; b++) {
                    simdgroup_float8x8 k_m;
                    simdgroup_load(k_m, Ks + (b * 8) * LD + t * 8, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_m[b], q_m[t], k_m, s_m[b]);
                }
            }
            UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(s_m[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // 32-lane parallel online softmax over 32 keys for each of the 8 rows
            float alpha[8];
            const uint k_lane = k0 + lane;
            const bool k_ok = (k_lane < p.T);
            const float m_bias = (p.has_mask != 0 && k_ok)
                ? ((pair_mask[(p.starting != 0) ? ((ulong)fixed_pos * p.T + k_lane) : ((ulong)k_lane * p.T + fixed_pos)] - 1.0f) * 1e9f)
                : 0.0f;
            for (uint r = 0; r < 8; r++) {
                const uint qp = sg_q0 + r;
                if (qp < p.T) {
                    float s_val = -INFINITY;
                    if (k_ok) {
                        const ulong b_idx = (p.starting != 0)
                            ? (((ulong)qp * p.T + k_lane) * p.H + h)
                            : (((ulong)k_lane * p.T + qp) * p.H + h);
                        s_val = S_sg[r * LD + lane] * p.scale + B[b_idx] + m_bias;
                    }
                    const float row_max = simd_max(s_val);
                    const float m_new = max(m_i[r], row_max);
                    const float a = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                    const float p_val = (k_ok && s_val > -INFINITY) ? exp(s_val - m_new) : 0.0f;
                    l_i[r] = l_i[r] * a + simd_sum(p_val);
                    m_i[r] = m_new;
                    alpha[r] = a;
                    S_sg[r * LD + lane] = p_val;
                } else {
                    alpha[r] = 0.0f;
                    S_sg[r * LD + lane] = 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // P_sg[8, 32] @ V_tile[32, D] -> pv[0..d_tiles-1]
            simdgroup_float8x8 pv[4];
            for (uint b = 0; b < d_tiles; b++) pv[b] = simdgroup_float8x8(0.0f);
            UNROLL for (uint t = 0; t < 4; t++) {
                simdgroup_float8x8 p_m;
                simdgroup_load(p_m, S_sg + t * 8, LD);
                for (uint b = 0; b < d_tiles; b++) {
                    simdgroup_float8x8 v_m;
                    simdgroup_load(v_m, Vs + (t * 8) * LD + b * 8, LD);
                    simdgroup_multiply_accumulate(pv[b], p_m, v_m, pv[b]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = 0; b < d_tiles; b++) simdgroup_store(pv[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            UNROLL for (uint r = 0; r < 8; r++) {
                o_acc[r] = o_acc[r] * alpha[r] + S_sg[r * LD + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < p.D) {
            for (uint r = 0; r < 8; r++) {
                const uint qp = sg_q0 + r;
                if (qp < p.T) {
                    const uint qi = (p.starting != 0) ? fixed_pos : qp;
                    const uint qj = (p.starting != 0) ? qp : fixed_pos;
                    const ulong q_base = ((ulong)qi * p.T + qj) * hd + (ulong)h * p.D;
                    const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                    O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
                }
            }
        }
        return;
    }

    if (p.D <= 64) {
        constexpr uint LDD = 68;
        constexpr uint LDK = 36;
        threadgroup float *Ks = smem;
        threadgroup float *Vs = smem + 32 * LDD;
        threadgroup float *Ss = smem + 64 * LDD;
        threadgroup float *S_sg = Ss + sg * 8 * LDK;
        const uint d_tiles = (p.D + 7) >> 3;
        const uint hi_tiles = d_tiles - 4;

        // Stage Q (32 x D) into Ks before the k0 loop -> load q_m[0..d_tiles-1]
        for (uint r = 0; r < 8; r++) {
            const uint qp = sg_q0 + r;
            const uint kk = sg * 8 + r;
            if (qp < p.T) {
                const uint qi = (p.starting != 0) ? fixed_pos : qp;
                const uint qj = (p.starting != 0) ? qp : fixed_pos;
                const ulong qb = ((ulong)qi * p.T + qj) * hd + (ulong)h * p.D;
                Ks[kk * LDD + lane] = Q[qb + lane];
                Ks[kk * LDD + lane + 32] = (lane + 32 < p.D) ? Q[qb + lane + 32] : 0.0f;
            } else {
                Ks[kk * LDD + lane] = 0.0f;
                Ks[kk * LDD + lane + 32] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_m[8];
        for (uint t = 0; t < d_tiles; t++) {
            simdgroup_load(q_m[t], Ks + (sg * 8) * LDD + t * 8, LDD);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_i[8];
        float l_i[8];
        float o_acc0[8];
        float o_acc1[8];
        UNROLL for (uint r = 0; r < 8; r++) {
            m_i[r] = -INFINITY;
            l_i[r] = 0.0f;
            o_acc0[r] = 0.0f;
            o_acc1[r] = 0.0f;
        }

        for (uint k0 = 0; k0 < p.T; k0 += 32) {
            for (uint r = 0; r < 8; r++) {
                const uint kk = sg * 8 + r;
                const uint k = k0 + kk;
                if (k < p.T) {
                    const ulong kv_base = (p.starting != 0)
                        ? (((ulong)fixed_pos * p.T + k) * hd + (ulong)h * p.D)
                        : (((ulong)k * p.T + fixed_pos) * hd + (ulong)h * p.D);
                    Ks[kk * LDD + lane] = K[kv_base + lane];
                    Vs[kk * LDD + lane] = V[kv_base + lane];
                    const bool hi_ok = (lane + 32 < p.D);
                    Ks[kk * LDD + lane + 32] = hi_ok ? K[kv_base + lane + 32] : 0.0f;
                    Vs[kk * LDD + lane + 32] = hi_ok ? V[kv_base + lane + 32] : 0.0f;
                } else {
                    Ks[kk * LDD + lane] = 0.0f;
                    Vs[kk * LDD + lane] = 0.0f;
                    Ks[kk * LDD + lane + 32] = 0.0f;
                    Vs[kk * LDD + lane + 32] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_m[4];
            UNROLL for (uint b = 0; b < 4; b++) s_m[b] = simdgroup_float8x8(0.0f);
            for (uint t = 0; t < d_tiles; t++) {
                UNROLL for (uint b = 0; b < 4; b++) {
                    simdgroup_float8x8 k_m;
                    simdgroup_load(k_m, Ks + (b * 8) * LDD + t * 8, LDD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_m[b], q_m[t], k_m, s_m[b]);
                }
            }
            UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(s_m[b], S_sg + b * 8, LDK);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha[8];
            const uint k_lane = k0 + lane;
            const bool k_ok = (k_lane < p.T);
            const float m_bias = (p.has_mask != 0 && k_ok)
                ? ((pair_mask[(p.starting != 0) ? ((ulong)fixed_pos * p.T + k_lane) : ((ulong)k_lane * p.T + fixed_pos)] - 1.0f) * 1e9f)
                : 0.0f;
            for (uint r = 0; r < 8; r++) {
                const uint qp = sg_q0 + r;
                if (qp < p.T) {
                    float s_val = -INFINITY;
                    if (k_ok) {
                        const ulong b_idx = (p.starting != 0)
                            ? (((ulong)qp * p.T + k_lane) * p.H + h)
                            : (((ulong)k_lane * p.T + qp) * p.H + h);
                        s_val = S_sg[r * LDK + lane] * p.scale + B[b_idx] + m_bias;
                    }
                    const float row_max = simd_max(s_val);
                    const float m_new = max(m_i[r], row_max);
                    const float a = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                    const float p_val = (k_ok && s_val > -INFINITY) ? exp(s_val - m_new) : 0.0f;
                    l_i[r] = l_i[r] * a + simd_sum(p_val);
                    m_i[r] = m_new;
                    alpha[r] = a;
                    S_sg[r * LDK + lane] = p_val;
                } else {
                    alpha[r] = 0.0f;
                    S_sg[r * LDK + lane] = 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 p_m[4];
            UNROLL for (uint t = 0; t < 4; t++) simdgroup_load(p_m[t], S_sg + t * 8, LDK);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // PV lo half (cols 0..31)
            simdgroup_float8x8 pv[4];
            UNROLL for (uint b = 0; b < 4; b++) pv[b] = simdgroup_float8x8(0.0f);
            UNROLL for (uint t = 0; t < 4; t++) {
                UNROLL for (uint b = 0; b < 4; b++) {
                    simdgroup_float8x8 v_m;
                    simdgroup_load(v_m, Vs + (t * 8) * LDD + b * 8, LDD);
                    simdgroup_multiply_accumulate(pv[b], p_m[t], v_m, pv[b]);
                }
            }
            UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(pv[b], S_sg + b * 8, LDK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint r = 0; r < 8; r++) o_acc0[r] = o_acc0[r] * alpha[r] + S_sg[r * LDK + lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // PV hi half (cols 32..D-1)
            for (uint b = 0; b < hi_tiles; b++) pv[b] = simdgroup_float8x8(0.0f);
            UNROLL for (uint t = 0; t < 4; t++) {
                for (uint b = 0; b < hi_tiles; b++) {
                    simdgroup_float8x8 v_m;
                    simdgroup_load(v_m, Vs + (t * 8) * LDD + (4 + b) * 8, LDD);
                    simdgroup_multiply_accumulate(pv[b], p_m[t], v_m, pv[b]);
                }
            }
            for (uint b = 0; b < hi_tiles; b++) simdgroup_store(pv[b], S_sg + b * 8, LDK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint r = 0; r < 8; r++) o_acc1[r] = o_acc1[r] * alpha[r] + S_sg[r * LDK + lane];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const bool hi_ok = (lane + 32 < p.D);
        for (uint r = 0; r < 8; r++) {
            const uint qp = sg_q0 + r;
            if (qp < p.T) {
                const uint qi = (p.starting != 0) ? fixed_pos : qp;
                const uint qj = (p.starting != 0) ? qp : fixed_pos;
                const ulong q_base = ((ulong)qi * p.T + qj) * hd + (ulong)h * p.D;
                const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc0[r] * inv_l);
                if (hi_ok) O[q_base + lane + 32] = sigmoid_f(G[q_base + lane + 32]) * (o_acc1[r] * inv_l);
            }
        }
        return;
    }

    // Fallback for D > 64 (supports D <= 256)
    const uint chunks = (p.D + 31) / 32;
    for (uint r = 0; r < 8; r++) {
        const uint qp = sg_q0 + r;
        if (qp >= p.T) break;
        const uint qi = (p.starting != 0) ? fixed_pos : qp;
        const uint qj = (p.starting != 0) ? qp : fixed_pos;
        const ulong q_base = ((ulong)qi * p.T + qj) * hd + (ulong)h * p.D;
        float q_reg[8];
        float acc[8];
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m_i = -INFINITY;
        float l_i = 0.0f;
        for (uint k = 0; k < p.T; k++) {
            const ulong kv_base = (p.starting != 0)
                ? (((ulong)qi * p.T + k) * hd + (ulong)h * p.D)
                : (((ulong)k * p.T + qj) * hd + (ulong)h * p.D);
            const ulong b_idx = (p.starting != 0)
                ? (((ulong)qj * p.T + k) * p.H + h)
                : (((ulong)k * p.T + qi) * p.H + h);
            float partial = 0.0f;
            for (uint c = 0; c < chunks; c++) {
                const uint d = lane + c * 32;
                if (d < p.D) partial += q_reg[c] * K[kv_base + d];
            }
            const float m_bias = (p.has_mask != 0)
                ? ((pair_mask[(p.starting != 0) ? ((ulong)qi * p.T + k) : ((ulong)k * p.T + qj)] - 1.0f) * 1e9f)
                : 0.0f;
            const float score = simd_sum(partial) * p.scale + B[b_idx] + m_bias;
            if (score > m_i) {
                const float a = (m_i == -INFINITY) ? 0.0f : exp(m_i - score);
                l_i = l_i * a + 1.0f;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) acc[c] = acc[c] * a + V[kv_base + d];
                }
                m_i = score;
            } else if (score > -INFINITY) {
                const float prob = exp(score - m_i);
                l_i += prob;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) acc[c] += prob * V[kv_base + d];
                }
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
        }
    }
}

// Softmax along j in B[T, T, H] in-place: W[i, j, h] = softmax_j(B[i, j, h]).
// 1 simdgroup per (i, h).
struct PairSoftmaxParams { uint T; uint H; };
kernel void pair_softmax_j(
    device float *B [[buffer(0)]],
    constant PairSoftmaxParams &p [[buffer(1)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint i = tg.x;
    const uint h = tg.y;
    if (i >= p.T || h >= p.H) return;
    const ulong row = (ulong)i * p.T * p.H + h;
    float mx = -INFINITY;
    for (uint j = lane; j < p.T; j += 32) {
        mx = max(mx, B[row + (ulong)j * p.H]);
    }
    mx = simd_max(mx);
    float sum = 0.0f;
    for (uint j = lane; j < p.T; j += 32) {
        float e = exp(B[row + (ulong)j * p.H] - mx);
        B[row + (ulong)j * p.H] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint j = lane; j < p.T; j += 32) {
        B[row + (ulong)j * p.H] *= inv;
    }
}

// MSA PairWeightedAveraging contraction + fused sigmoid gate (tiled SMEM):
// V, G, O: [S, T, H, D], W: [T, T, H] (softmaxed over j).
// O[s, i, h, d] = sigmoid(G[s, i, h, d]) * sum_j W[i, j, h] * V[s, j, h, d].
// 256 threads = 8 i-rows x 32 channels sharing 16 j-rows of V in SMEM (8x fewer V reads).
struct MsaPwaParams { uint S; uint T; uint H; uint D; };
kernel void msa_pair_avg(
    device const float *V [[buffer(0)]],
    device const float *G [[buffer(1)]],
    device const float *W [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant MsaPwaParams &p [[buffer(4)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint h = tg.z % p.H;
    const uint s = tg.z / p.H;
    if (s >= p.S || h >= p.H) return;

    const uint ti = tid >> 5;
    const uint td = tid & 31;
    const uint d = tg.x * 32 + td;
    const uint i = tg.y * 8 + ti;
    const ulong hd = (ulong)p.H * p.D;
    const ulong v_sbase = (ulong)s * p.T * hd + (ulong)h * p.D;

    threadgroup float Vs[16][32];
    threadgroup float Ws[8][16];

    float sum = 0.0f;
    for (uint j0 = 0; j0 < p.T; j0 += 16) {
        for (uint r = 0; r < 2; r++) {
            const uint jj = ti * 2 + r;
            const uint j = j0 + jj;
            Vs[jj][td] = (j < p.T && d < p.D) ? V[v_sbase + (ulong)j * hd + d] : 0.0f;
        }
        if (td < 16) {
            const uint jw = j0 + td;
            Ws[ti][td] = (i < p.T && jw < p.T) ? W[((ulong)i * p.T + jw) * p.H + h] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint jj = 0; jj < 16; jj++) {
            sum += Ws[ti][jj] * Vs[jj][td];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (i < p.T && d < p.D) {
        const ulong out_idx = v_sbase + (ulong)i * hd + d;
        O[out_idx] = sigmoid_f(G[out_idx]) * sum;
    }
}

// OuterProductMean: A, B: [S, T, C], mask: [S, T].
// O[i, j, c * C + d] = (sum_s (mask[s,i]*A[s,i,c]) * (mask[s,j]*B[s,j,d])) / max(sum_s mask[s,i]*mask[s,j], 1.0)
// 1 threadgroup (128 threads = 4 simdgroups) per (j, i). Uses simdgroup_float8x8 MMA when C == 32 (32x fewer reads).
struct OpmParams { uint S; uint T; uint C; };
kernel void outer_product_mean(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device const float *mask [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant OpmParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint j = tg.x;
    const uint i = tg.y;
    if (j >= p.T || i >= p.T) return;

    if (p.C == 32) {
        const uint sg = tid >> 5;
        const uint lane = tid & 31;
        const uint sg_r = sg >> 1;
        const uint sg_c = sg & 1;
        const uint c0 = sg_r * 16;
        const uint d0 = sg_c * 16;

        threadgroup float As[16 * 36];
        threadgroup float Bs[16 * 36];
        threadgroup float stage[1024];
        threadgroup float den_s[4];

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        float den_acc = 0.0f;
        for (uint s0 = 0; s0 < p.S; s0 += 16) {
            for (uint r = 0; r < 4; r++) {
                const uint ss = sg * 4 + r;
                const uint s = s0 + ss;
                if (s < p.S) {
                    const float mi = mask[(ulong)s * p.T + i];
                    const float mj = mask[(ulong)s * p.T + j];
                    As[ss * 36 + lane] = A[((ulong)s * p.T + i) * 32 + lane] * mi;
                    Bs[ss * 36 + lane] = B[((ulong)s * p.T + j) * 32 + lane] * mj;
                    if (lane == 0) den_acc += mi * mj;
                } else {
                    As[ss * 36 + lane] = 0.0f;
                    Bs[ss * 36 + lane] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < 16; ks += 8) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, As + ks * 36 + c0, 36, ulong2(0, 0), true);
                simdgroup_load(a1, As + ks * 36 + c0 + 8, 36, ulong2(0, 0), true);
                simdgroup_load(b0, Bs + ks * 36 + d0, 36);
                simdgroup_load(b1, Bs + ks * 36 + d0 + 8, 36);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane == 0) den_s[sg] = den_acc;
        simdgroup_store(acc00, stage + (c0 + 0) * 32 + (d0 + 0), 32);
        simdgroup_store(acc01, stage + (c0 + 0) * 32 + (d0 + 8), 32);
        simdgroup_store(acc10, stage + (c0 + 8) * 32 + (d0 + 0), 32);
        simdgroup_store(acc11, stage + (c0 + 8) * 32 + (d0 + 8), 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_den = 1.0f / max(den_s[0] + den_s[1] + den_s[2] + den_s[3], 1.0f);
        device float *dst = O + ((ulong)i * p.T + j) * 1024;
        for (uint idx = tid; idx < 1024; idx += 128) {
            dst[idx] = stage[idx] * inv_den;
        }
        return;
    }

    const uint CC = p.C * p.C;
    device float *dst = O + ((ulong)i * p.T + j) * CC;
    for (uint cd = tid; cd < CC; cd += 128) {
        const uint c = cd / p.C;
        const uint d = cd % p.C;
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < p.S; s++) {
            const float mi = mask[(ulong)s * p.T + i];
            const float mj = mask[(ulong)s * p.T + j];
            num += (A[((ulong)s * p.T + i) * p.C + c] * mi) * (B[((ulong)s * p.T + j) * p.C + d] * mj);
            den += mi * mj;
        }
        dst[cd] = num / max(den, 1.0f);
    }
}

// Boltz-2 AdaLN combine: out[i] = sigmoid(scale[i]) * a_norm[i] + bias[i]
kernel void sigmoid_fma(
    device const float *scale [[buffer(0)]],
    device const float *a_norm [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant uint &n [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) out[i] = sigmoid_f(scale[i]) * a_norm[i] + bias[i];
}

// Boltz-2 ConditionedTransitionBlock SwiGLU * a_to_b:
// swish_in is [rows, 2*H] -> SwiGLU(x) = silu(second_half) * first_half;
// out[r, j] = silu(swish_in[r, H + j]) * swish_in[r, j] * ab[r, j].
kernel void swiglu_boltz_mul(
    device const float *swish_in [[buffer(0)]],
    device const float *ab [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant SplitParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint j = gid.x, r = gid.y;
    if (r >= p.rows || j >= p.half_dim) return;
    const ulong sbase = (ulong)r * (2 * p.half_dim);
    const ulong obase = (ulong)r * p.half_dim + j;
    out[obase] = silu_f(swish_in[sbase + p.half_dim + j]) * swish_in[sbase + j] * ab[obase];
}

// Pair-biased SDPA with strided bias slice & fused sigmoid gate G.
// Q, K, V, G, O: [T, H, D]. Bias: [T, T, bias_stride], reads bias[(i*T + k)*bias_stride + bias_off + h].
// FlashAttention-2 simdgroup_float8x8 MMA: 4 simdgroups (128 threads) = BQ=32 x BK=32 for D <= 64.
struct SdpaBiasGatedParams {
    uint T;
    uint H;
    uint D;
    float scale;
    uint bias_stride;
    uint bias_off;
};
kernel void sdpa_pair_bias_gated(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *G [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device float *O [[buffer(5)]],
    constant SdpaBiasGatedParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint sg_i0 = tg.x * 32 + sg * 8;
    const uint h = tg.y;
    if (h >= p.H) return;

    const ulong hd = (ulong)p.H * p.D;
    threadgroup float smem[32 * 68 * 2 + 32 * 36]; // 21.5 KB shared across D<=32 and D<=64 paths

    if (p.D <= 32) {
        constexpr uint LD = 36;
        threadgroup float *Ks = smem;
        threadgroup float *Vs = smem + 32 * LD;
        threadgroup float *Ss = smem + 64 * LD;
        threadgroup float *S_sg = Ss + sg * 8 * LD;
        const uint d_tiles = (p.D + 7) >> 3;

        for (uint r = 0; r < 8; r++) {
            const uint i = sg_i0 + r;
            S_sg[r * LD + lane] = (i < p.T && lane < p.D) ? Q[(ulong)i * hd + (ulong)h * p.D + lane] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_m[4];
        for (uint t = 0; t < d_tiles; t++) simdgroup_load(q_m[t], S_sg + t * 8, LD);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float m_i[8];
        float l_i[8];
        float o_acc[8];
        UNROLL for (uint r = 0; r < 8; r++) {
            m_i[r] = -INFINITY;
            l_i[r] = 0.0f;
            o_acc[r] = 0.0f;
        }

        for (uint k0 = 0; k0 < p.T; k0 += 32) {
            for (uint r = 0; r < 8; r++) {
                const uint kk = sg * 8 + r;
                const uint k = k0 + kk;
                if (k < p.T && lane < p.D) {
                    const ulong kv_base = (ulong)k * hd + (ulong)h * p.D;
                    Ks[kk * LD + lane] = K[kv_base + lane];
                    Vs[kk * LD + lane] = V[kv_base + lane];
                } else {
                    Ks[kk * LD + lane] = 0.0f;
                    Vs[kk * LD + lane] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_m[4];
            UNROLL for (uint b = 0; b < 4; b++) s_m[b] = simdgroup_float8x8(0.0f);
            for (uint t = 0; t < d_tiles; t++) {
                UNROLL for (uint b = 0; b < 4; b++) {
                    simdgroup_float8x8 k_m;
                    simdgroup_load(k_m, Ks + (b * 8) * LD + t * 8, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_m[b], q_m[t], k_m, s_m[b]);
                }
            }
            UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(s_m[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha[8];
            const uint k_lane = k0 + lane;
            const bool k_ok = (k_lane < p.T);
            for (uint r = 0; r < 8; r++) {
                const uint i = sg_i0 + r;
                if (i < p.T) {
                    const float s_val = k_ok
                        ? (S_sg[r * LD + lane] * p.scale + bias[((ulong)i * p.T + k_lane) * p.bias_stride + p.bias_off + h])
                        : -INFINITY;
                    const float row_max = simd_max(s_val);
                    const float m_new = max(m_i[r], row_max);
                    const float a = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                    const float p_val = (k_ok && s_val > -INFINITY) ? exp(s_val - m_new) : 0.0f;
                    l_i[r] = l_i[r] * a + simd_sum(p_val);
                    m_i[r] = m_new;
                    alpha[r] = a;
                    S_sg[r * LD + lane] = p_val;
                } else {
                    alpha[r] = 0.0f;
                    S_sg[r * LD + lane] = 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 pv[4];
            for (uint b = 0; b < d_tiles; b++) pv[b] = simdgroup_float8x8(0.0f);
            UNROLL for (uint t = 0; t < 4; t++) {
                simdgroup_float8x8 p_m;
                simdgroup_load(p_m, S_sg + t * 8, LD);
                for (uint b = 0; b < d_tiles; b++) {
                    simdgroup_float8x8 v_m;
                    simdgroup_load(v_m, Vs + (t * 8) * LD + b * 8, LD);
                    simdgroup_multiply_accumulate(pv[b], p_m, v_m, pv[b]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = 0; b < d_tiles; b++) simdgroup_store(pv[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            UNROLL for (uint r = 0; r < 8; r++) o_acc[r] = o_acc[r] * alpha[r] + S_sg[r * LD + lane];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < p.D) {
            for (uint r = 0; r < 8; r++) {
                const uint i = sg_i0 + r;
                if (i < p.T) {
                    const ulong q_base = (ulong)i * hd + (ulong)h * p.D;
                    const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                    O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
                }
            }
        }
        return;
    }

    if (p.D <= 64) {
        constexpr uint LDD = 68;
        constexpr uint LDK = 36;
        threadgroup float *Ks = smem;
        threadgroup float *Vs = smem + 32 * LDD;
        threadgroup float *Ss = smem + 64 * LDD;
        threadgroup float *S_sg = Ss + sg * 8 * LDK;
        const uint d_tiles = (p.D + 7) >> 3;
        const uint hi_tiles = d_tiles - 4;

        for (uint r = 0; r < 8; r++) {
            const uint i = sg_i0 + r;
            const uint kk = sg * 8 + r;
            if (i < p.T) {
                const ulong qb = (ulong)i * hd + (ulong)h * p.D;
                Ks[kk * LDD + lane] = Q[qb + lane];
                Ks[kk * LDD + lane + 32] = (lane + 32 < p.D) ? Q[qb + lane + 32] : 0.0f;
            } else {
                Ks[kk * LDD + lane] = 0.0f;
                Ks[kk * LDD + lane + 32] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_m[8];
        for (uint t = 0; t < d_tiles; t++) simdgroup_load(q_m[t], Ks + (sg * 8) * LDD + t * 8, LDD);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float m_i[8];
        float l_i[8];
        float o_acc0[8];
        float o_acc1[8];
        UNROLL for (uint r = 0; r < 8; r++) {
            m_i[r] = -INFINITY;
            l_i[r] = 0.0f;
            o_acc0[r] = 0.0f;
            o_acc1[r] = 0.0f;
        }

        for (uint k0 = 0; k0 < p.T; k0 += 32) {
            for (uint r = 0; r < 8; r++) {
                const uint kk = sg * 8 + r;
                const uint k = k0 + kk;
                if (k < p.T) {
                    const ulong kv_base = (ulong)k * hd + (ulong)h * p.D;
                    Ks[kk * LDD + lane] = K[kv_base + lane];
                    Vs[kk * LDD + lane] = V[kv_base + lane];
                    const bool hi_ok = (lane + 32 < p.D);
                    Ks[kk * LDD + lane + 32] = hi_ok ? K[kv_base + lane + 32] : 0.0f;
                    Vs[kk * LDD + lane + 32] = hi_ok ? V[kv_base + lane + 32] : 0.0f;
                } else {
                    Ks[kk * LDD + lane] = 0.0f;
                    Vs[kk * LDD + lane] = 0.0f;
                    Ks[kk * LDD + lane + 32] = 0.0f;
                    Vs[kk * LDD + lane + 32] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_m[4];
            UNROLL for (uint b = 0; b < 4; b++) s_m[b] = simdgroup_float8x8(0.0f);
            for (uint t = 0; t < d_tiles; t++) {
                UNROLL for (uint b = 0; b < 4; b++) {
                    simdgroup_float8x8 k_m;
                    simdgroup_load(k_m, Ks + (b * 8) * LDD + t * 8, LDD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_m[b], q_m[t], k_m, s_m[b]);
                }
            }
            UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(s_m[b], S_sg + b * 8, LDK);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha[8];
            const uint k_lane = k0 + lane;
            const bool k_ok = (k_lane < p.T);
            for (uint r = 0; r < 8; r++) {
                const uint i = sg_i0 + r;
                if (i < p.T) {
                    const float s_val = k_ok
                        ? (S_sg[r * LDK + lane] * p.scale + bias[((ulong)i * p.T + k_lane) * p.bias_stride + p.bias_off + h])
                        : -INFINITY;
                    const float row_max = simd_max(s_val);
                    const float m_new = max(m_i[r], row_max);
                    const float a = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                    const float p_val = (k_ok && s_val > -INFINITY) ? exp(s_val - m_new) : 0.0f;
                    l_i[r] = l_i[r] * a + simd_sum(p_val);
                    m_i[r] = m_new;
                    alpha[r] = a;
                    S_sg[r * LDK + lane] = p_val;
                } else {
                    alpha[r] = 0.0f;
                    S_sg[r * LDK + lane] = 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 p_m[4];
            UNROLL for (uint t = 0; t < 4; t++) simdgroup_load(p_m[t], S_sg + t * 8, LDK);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 pv[4];
            UNROLL for (uint b = 0; b < 4; b++) pv[b] = simdgroup_float8x8(0.0f);
            UNROLL for (uint t = 0; t < 4; t++) {
                UNROLL for (uint b = 0; b < 4; b++) {
                    simdgroup_float8x8 v_m;
                    simdgroup_load(v_m, Vs + (t * 8) * LDD + b * 8, LDD);
                    simdgroup_multiply_accumulate(pv[b], p_m[t], v_m, pv[b]);
                }
            }
            UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(pv[b], S_sg + b * 8, LDK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint r = 0; r < 8; r++) o_acc0[r] = o_acc0[r] * alpha[r] + S_sg[r * LDK + lane];
            simdgroup_barrier(mem_flags::mem_threadgroup);

            for (uint b = 0; b < hi_tiles; b++) pv[b] = simdgroup_float8x8(0.0f);
            UNROLL for (uint t = 0; t < 4; t++) {
                for (uint b = 0; b < hi_tiles; b++) {
                    simdgroup_float8x8 v_m;
                    simdgroup_load(v_m, Vs + (t * 8) * LDD + (4 + b) * 8, LDD);
                    simdgroup_multiply_accumulate(pv[b], p_m[t], v_m, pv[b]);
                }
            }
            for (uint b = 0; b < hi_tiles; b++) simdgroup_store(pv[b], S_sg + b * 8, LDK);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            UNROLL for (uint r = 0; r < 8; r++) o_acc1[r] = o_acc1[r] * alpha[r] + S_sg[r * LDK + lane];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const bool hi_ok = (lane + 32 < p.D);
        for (uint r = 0; r < 8; r++) {
            const uint i = sg_i0 + r;
            if (i < p.T) {
                const ulong q_base = (ulong)i * hd + (ulong)h * p.D;
                const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc0[r] * inv_l);
                if (hi_ok) O[q_base + lane + 32] = sigmoid_f(G[q_base + lane + 32]) * (o_acc1[r] * inv_l);
            }
        }
        return;
    }

    const uint chunks = (p.D + 31) / 32;
    for (uint r = 0; r < 8; r++) {
        const uint i = sg_i0 + r;
        if (i >= p.T) break;
        const ulong q_base = (ulong)i * hd + (ulong)h * p.D;
        float q_reg[8];
        float acc[8];
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m_i = -INFINITY;
        float l_i = 0.0f;
        for (uint k = 0; k < p.T; k++) {
            const ulong kv_base = (ulong)k * hd + (ulong)h * p.D;
            float partial = 0.0f;
            for (uint c = 0; c < chunks; c++) {
                const uint d = lane + c * 32;
                if (d < p.D) partial += q_reg[c] * K[kv_base + d];
            }
            const float score = simd_sum(partial) * p.scale
                + bias[((ulong)i * p.T + k) * p.bias_stride + p.bias_off + h];
            if (score > m_i) {
                const float a = (m_i == -INFINITY) ? 0.0f : exp(m_i - score);
                l_i = l_i * a + 1.0f;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) acc[c] = acc[c] * a + V[kv_base + d];
                }
                m_i = score;
            } else if (score > -INFINITY) {
                const float prob = exp(score - m_i);
                l_i += prob;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) acc[c] += prob * V[kv_base + d];
                }
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
        }
    }
}

// Boltz-2 / AF3 windowed atom-pair geometry + initial linear embedding:
// For q in 0..N_pad-1 (window k_w = q / 32), key slot t in 0..127:
//   k = int(k_w) * 32 - 48 + int(t)
//   v = (0 <= k < N_pad && mask[q] > 0.5 && mask[k] > 0.5 && uid[q] == uid[k]) ? 1 : 0
//   d = ref_pos[k] - ref_pos[q]
//   d_norm = 1 / (1 + dot(d, d))
//   P[q, t, c] = v * (w_pos[c,0..2]·d + w_dist[c]*d_norm + w_mask[c])
struct AtomPairInitParams { uint N_pad; uint atom_z; };
kernel void atom_pair_init(
    device const float *ref_pos [[buffer(0)]],
    device const float *atom_mask [[buffer(1)]],
    device const uint *atom_uid [[buffer(2)]],
    device const float *w_pos [[buffer(3)]],
    device const float *w_dist [[buffer(4)]],
    device const float *w_mask [[buffer(5)]],
    device float *P [[buffer(6)]],
    constant AtomPairInitParams &p [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint q = gid.z;
    if (c >= p.atom_z || t >= 128 || q >= p.N_pad) return;

    const int k_w = int(q / 32);
    const int k = k_w * 32 - 48 + int(t);
    float val = 0.0f;
    if (k >= 0 && k < int(p.N_pad) && atom_mask[q] > 0.5f && atom_mask[k] > 0.5f && atom_uid[q] == atom_uid[k]) {
        const float dx = ref_pos[(ulong)k * 3 + 0] - ref_pos[(ulong)q * 3 + 0];
        const float dy = ref_pos[(ulong)k * 3 + 1] - ref_pos[(ulong)q * 3 + 1];
        const float dz = ref_pos[(ulong)k * 3 + 2] - ref_pos[(ulong)q * 3 + 2];
        const float dn = 1.0f / (1.0f + dx * dx + dy * dy + dz * dz);
        const ulong wp = (ulong)c * 3;
        val = w_pos[wp + 0] * dx + w_pos[wp + 1] * dy + w_pos[wp + 2] * dz + w_dist[c] * dn + w_mask[c];
    }
    P[((ulong)q * 128 + t) * p.atom_z + c] = val;
}

// Add c_q[q, c] + c_k[k, c] (+ optional z_p[tok[q], tok[k], c]) into P[N_pad, 128, atom_z].
struct AtomPairAddParams { uint N_pad; uint T; uint atom_z; uint has_z; };
kernel void atom_pair_add(
    device float *P [[buffer(0)]],
    device const float *c_q [[buffer(1)]],
    device const float *c_k [[buffer(2)]],
    device const float *z_p [[buffer(3)]],
    device const uint *atom_tok [[buffer(4)]],
    device const float *atom_mask [[buffer(5)]],
    constant AtomPairAddParams &p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint q = gid.z;
    if (c >= p.atom_z || t >= 128 || q >= p.N_pad) return;

    const int k_w = int(q / 32);
    const int k = k_w * 32 - 48 + int(t);
    float acc = c_q[(ulong)q * p.atom_z + c];
    if (k >= 0 && k < int(p.N_pad)) {
        acc += c_k[(ulong)k * p.atom_z + c];
        if (p.has_z != 0 && atom_mask[q] > 0.5f && atom_mask[k] > 0.5f) {
            const uint tq = atom_tok[q];
            const uint tk = atom_tok[k];
            acc += z_p[((ulong)tq * p.T + tk) * p.atom_z + c];
        }
    }
    P[((ulong)q * 128 + t) * p.atom_z + c] += acc;
}

// Windowed Atom Pair-Biased SDPA (W=32 queries, H=128 centered keys) with fused sigmoid gate G.
// Q, K, V, G, O: [N_pad, H, D]. bias: [N_pad * 128, bias_stride]. atom_mask: [N_pad].
// FlashAttention-2 simdgroup_float8x8 MMA: 1 threadgroup (128 threads = 4 simdgroups) per entire 32-atom window!
// 32x fewer global K/V reads and 4 hardware MMA tiles for D <= 32.
struct AtomWindowSdpaParams {
    uint N_pad;
    uint H;
    uint D;
    float scale;
    uint bias_stride;
    uint bias_off;
};
kernel void atom_window_sdpa(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *G [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device const float *atom_mask [[buffer(5)]],
    device float *O [[buffer(6)]],
    constant AtomWindowSdpaParams &p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint sg_q0 = tg.x * 32 + sg * 8;
    const uint h = tg.y;
    if (h >= p.H || p.D == 0 || p.D > 32) return;

    const ulong hd = (ulong)p.H * p.D;
    const int k_base_idx = int(tg.x) * 32 - 48;

    if (p.D <= 32) {
        constexpr uint LD = 36;
        threadgroup float Ks[32 * LD];
        threadgroup float Vs[32 * LD];
        threadgroup float Ss[32 * LD];
        threadgroup float *S_sg = Ss + sg * 8 * LD;
        const uint d_tiles = (p.D + 7) >> 3;

        for (uint r = 0; r < 8; r++) {
            const uint q = sg_q0 + r;
            S_sg[r * LD + lane] = (q < p.N_pad && lane < p.D) ? Q[(ulong)q * hd + (ulong)h * p.D + lane] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_m[4];
        for (uint t = 0; t < d_tiles; t++) simdgroup_load(q_m[t], S_sg + t * 8, LD);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float m_i[8];
        float l_i[8];
        float o_acc[8];
        UNROLL for (uint r = 0; r < 8; r++) {
            m_i[r] = -INFINITY;
            l_i[r] = 0.0f;
            o_acc[r] = 0.0f;
        }

        for (uint t0 = 0; t0 < 128; t0 += 32) {
            for (uint r = 0; r < 8; r++) {
                const uint kk = sg * 8 + r;
                const int k = k_base_idx + int(t0 + kk);
                const bool ok = (k >= 0 && k < int(p.N_pad) && atom_mask[k] > 0.5f);
                if (ok && lane < p.D) {
                    const ulong kv_base = (ulong)k * hd + (ulong)h * p.D;
                    Ks[kk * LD + lane] = K[kv_base + lane];
                    Vs[kk * LD + lane] = V[kv_base + lane];
                } else {
                    Ks[kk * LD + lane] = 0.0f;
                    Vs[kk * LD + lane] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_m[4];
            UNROLL for (uint b = 0; b < 4; b++) s_m[b] = simdgroup_float8x8(0.0f);
            for (uint t = 0; t < d_tiles; t++) {
                UNROLL for (uint b = 0; b < 4; b++) {
                    simdgroup_float8x8 k_m;
                    simdgroup_load(k_m, Ks + (b * 8) * LD + t * 8, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_m[b], q_m[t], k_m, s_m[b]);
                }
            }
            UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(s_m[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha[8];
            const int k_lane = k_base_idx + int(t0 + lane);
            const bool k_ok = (k_lane >= 0 && k_lane < int(p.N_pad) && atom_mask[k_lane] > 0.5f);
            for (uint r = 0; r < 8; r++) {
                const uint q = sg_q0 + r;
                if (q < p.N_pad) {
                    float s_val = -INFINITY;
                    if (k_ok) {
                        s_val = S_sg[r * LD + lane] * p.scale
                            + bias[((ulong)q * 128 + (t0 + lane)) * p.bias_stride + p.bias_off + h];
                    }
                    const float row_max = simd_max(s_val);
                    const float m_new = max(m_i[r], row_max);
                    const float a = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                    const float p_val = (k_ok && s_val > -INFINITY) ? exp(s_val - m_new) : 0.0f;
                    l_i[r] = l_i[r] * a + simd_sum(p_val);
                    m_i[r] = m_new;
                    alpha[r] = a;
                    S_sg[r * LD + lane] = p_val;
                } else {
                    alpha[r] = 0.0f;
                    S_sg[r * LD + lane] = 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 pv[4];
            for (uint b = 0; b < d_tiles; b++) pv[b] = simdgroup_float8x8(0.0f);
            UNROLL for (uint t = 0; t < 4; t++) {
                simdgroup_float8x8 p_m;
                simdgroup_load(p_m, S_sg + t * 8, LD);
                for (uint b = 0; b < d_tiles; b++) {
                    simdgroup_float8x8 v_m;
                    simdgroup_load(v_m, Vs + (t * 8) * LD + b * 8, LD);
                    simdgroup_multiply_accumulate(pv[b], p_m, v_m, pv[b]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = 0; b < d_tiles; b++) simdgroup_store(pv[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            UNROLL for (uint r = 0; r < 8; r++) {
                o_acc[r] = o_acc[r] * alpha[r] + S_sg[r * LD + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < p.D) {
            for (uint r = 0; r < 8; r++) {
                const uint q = sg_q0 + r;
                if (q < p.N_pad) {
                    const ulong q_base = (ulong)q * hd + (ulong)h * p.D;
                    const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                    O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
                }
            }
        }
        return;
    }

    const uint chunks = (p.D + 31) / 32;
    for (uint r = 0; r < 8; r++) {
        const uint q = sg_q0 + r;
        if (q >= p.N_pad) break;
        const ulong q_base = (ulong)q * hd + (ulong)h * p.D;
        float q_reg[8];
        float acc[8];
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m_i = -INFINITY;
        float l_i = 0.0f;
        for (uint t = 0; t < 128; t++) {
            const int k = k_base_idx + int(t);
            if (k < 0 || k >= int(p.N_pad) || atom_mask[k] <= 0.5f) continue;
            const ulong kv_base = (ulong)k * hd + (ulong)h * p.D;
            float partial = 0.0f;
            for (uint c = 0; c < chunks; c++) {
                const uint d = lane + c * 32;
                if (d < p.D) partial += q_reg[c] * K[kv_base + d];
            }
            const float score = simd_sum(partial) * p.scale
                + bias[((ulong)q * 128 + t) * p.bias_stride + p.bias_off + h];
            if (score > m_i) {
                const float a = (m_i == -INFINITY) ? 0.0f : exp(m_i - score);
                l_i = l_i * a + 1.0f;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) acc[c] = acc[c] * a + V[kv_base + d];
                }
                m_i = score;
            } else if (score > -INFINITY) {
                const float prob = exp(score - m_i);
                l_i += prob;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) acc[c] += prob * V[kv_base + d];
                }
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
        }
    }
}

// Generic pair outer ops for AF3 / Boltz-2:
//   mode 0: Z[i, j, c] += A[i, c] + B[j, c]
//   mode 1: Z[i, j, c]  = A[i, c] * B[j, c]
//   mode 2: Z[i, j, c] += A[bin[i, j], c]     (Embedding layout [num_bins, C])
//   mode 3: Z[i, j, c] += A[c]                (broadcast constant vector [C])
kernel void pair_outer_ops(
    device float *Z [[buffer(0)]],
    device const float *A [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device const uint *bins [[buffer(3)]],
    constant PairOuterParams &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint j = gid.y;
    const uint i = gid.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    const ulong z_idx = ((ulong)i * p.T + j) * p.C + c;
    if (p.mode == 0) {
        Z[z_idx] += A[(ulong)i * p.C + c] + B[(ulong)j * p.C + c];
    } else if (p.mode == 1) {
        Z[z_idx] = A[(ulong)i * p.C + c] * B[(ulong)j * p.C + c];
    } else if (p.mode == 2) {
        const uint bin = bins[(ulong)i * p.T + j];
        Z[z_idx] += A[(ulong)bin * p.C + c];
    } else {
        Z[z_idx] += A[c];
    }
}

// Broadcast-add rows: X[r, c] += V[(r % period) * dim + c]
struct BroadcastAddParams { uint rows; uint dim; uint period; };
kernel void add_broadcast_rows(
    device float *X [[buffer(0)]],
    device const float *V [[buffer(1)]],
    constant BroadcastAddParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x, r = gid.y;
    if (r >= p.rows || c >= p.dim) return;
    X[(ulong)r * p.dim + c] += V[(ulong)(r % p.period) * p.dim + c];
}

// Masked gather-add: dst[i, d] += (mask[i] > 0.5) ? src[idx[i], d] : 0.0
kernel void gather_add_masked(
    device float *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device const uint *idx [[buffer(2)]],
    device const float *mask [[buffer(3)]],
    constant GatherParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint d = gid.x, i = gid.y;
    if (i >= p.n_out || d >= p.dim) return;
    if (mask[i] > 0.5f) {
        dst[(ulong)i * p.dim + d] += src[(ulong)idx[i] * p.dim + d];
    }
}

// ============================================================================
// 9. BioEmu2 kernels: Mapped AdaLN-Zero, Mapped Gated-Add, Masked Column Gather
// ============================================================================

// Mapped AdaLN-Zero (no affine on LN):
//   m = use_map ? map[r] : r
//   out[r, c] = LN(x[r])[c] * (1 + cond[m, alpha_off + c]) + cond[m, beta_off + c]
struct AdaLnMappedParams {
    uint rows;
    uint dim;
    uint cond_stride;
    uint alpha_off;
    uint beta_off;
    uint use_map;
    float eps;
};
kernel void adaln_zero_mapped(
    device const float *X [[buffer(0)]],
    device const float *cond [[buffer(1)]],
    device const uint *map [[buffer(2)]],
    device float *Y [[buffer(3)]],
    constant AdaLnMappedParams &p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg_id [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (tg_id >= p.rows) return;
    device const float *xr = X + (ulong)tg_id * p.dim;
    device float *yr = Y + (ulong)tg_id * p.dim;
    const uint n_sg = (tg_size + 31) / 32;

    threadgroup float sbuf_m[32];
    threadgroup float sbuf_v[32];

    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) sum += xr[i];
    sum = simd_sum(sum);
    if (lane == 0) sbuf_m[sg_id] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < n_sg; s++) tot += sbuf_m[s];
        sbuf_m[0] = tot / float(p.dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sbuf_m[0];

    float vsum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (lane == 0) sbuf_v[sg_id] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint s = 0; s < n_sg; s++) tot += sbuf_v[s];
        sbuf_v[0] = rsqrt(tot / float(p.dim) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = sbuf_v[0];

    const uint m = (p.use_map != 0) ? map[tg_id] : tg_id;
    device const float *cr = cond + (ulong)m * p.cond_stride;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float n = (xr[i] - mean) * inv_std;
        yr[i] = n * (1.0f + cr[p.alpha_off + i]) + cr[p.beta_off + i];
    }
}

// Mapped Gated Add:
//   m = use_map ? map[r] : r
//   dst[r, c] += cond[m, gamma_off + c] * src[r, c]
struct GatedAddMappedParams {
    uint rows;
    uint dim;
    uint cond_stride;
    uint gamma_off;
    uint use_map;
};
kernel void gated_add_mapped(
    device float *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    device const float *cond [[buffer(2)]],
    device const uint *map [[buffer(3)]],
    constant GatedAddMappedParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x, r = gid.y;
    if (r >= p.rows || c >= p.dim) return;
    const uint m = (p.use_map != 0) ? map[r] : r;
    const ulong idx = (ulong)r * p.dim + c;
    dst[idx] += cond[(ulong)m * p.cond_stride + p.gamma_off + c] * src[idx];
}

// Gather rows into a strided column slice with optional row mask:
//   dst[r, dst_off + c] = (use_mask && mask[r] <= 0.5) ? 0.0 : src[idx[r], c]
struct GatherColsParams {
    uint rows;
    uint cols;
    uint dst_stride;
    uint dst_off;
    uint use_mask;
};
kernel void gather_cols_masked(
    device const float *src [[buffer(0)]],
    device const uint *idx [[buffer(1)]],
    device const float *mask [[buffer(2)]],
    device float *dst [[buffer(3)]],
    constant GatherColsParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x, r = gid.y;
    if (r >= p.rows || c >= p.cols) return;
    float v = 0.0f;
    if (p.use_mask == 0 || mask[r] > 0.5f) {
        v = src[(ulong)idx[r] * p.cols + c];
    }
    dst[(ulong)r * p.dst_stride + p.dst_off + c] = v;
}

// ============================================================================
// 10. AlphaFold 2 kernels: MSA Row/Col/Global Attention, OPM, IPA, Rigid Update
// ============================================================================

struct Af2MsaAttnParams {
    uint S;
    uint L;
    uint H;
    uint D;
    float scale;
};

// MSA Row Attention with Pair Bias + fused sigmoid gate:
// Q, K, V, G, O: [S, L, H*D], B: [L, L, H], mask: [S, L].
// FlashAttention-2 simdgroup_float8x8 MMA: 4 simdgroups (128 threads) = BQ=32 queries x BK=32 keys for D <= 32.
kernel void af2_msa_row_attn(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *G [[buffer(3)]],
    device const float *B [[buffer(4)]],
    device const float *mask [[buffer(5)]],
    device float *O [[buffer(6)]],
    constant Af2MsaAttnParams &p [[buffer(7)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint sg_i0 = tg.x * 32 + sg * 8;
    const uint s = tg.y;
    const uint h = tg.z;
    if (s >= p.S || h >= p.H) return;

    const ulong hd = (ulong)p.H * p.D;
    const ulong s_row = (ulong)s * p.L;

    if (p.D <= 32) {
        constexpr uint LD = 36;
        threadgroup float Ks[32 * LD];
        threadgroup float Vs[32 * LD];
        threadgroup float Ss[32 * LD];
        threadgroup float *S_sg = Ss + sg * 8 * LD;
        const uint d_tiles = (p.D + 7) >> 3;

        for (uint r = 0; r < 8; r++) {
            const uint i = sg_i0 + r;
            S_sg[r * LD + lane] = (i < p.L && lane < p.D) ? Q[(s_row + i) * hd + (ulong)h * p.D + lane] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_m[4];
        for (uint t = 0; t < d_tiles; t++) simdgroup_load(q_m[t], S_sg + t * 8, LD);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float m_i[8];
        float l_i[8];
        float o_acc[8];
        UNROLL for (uint r = 0; r < 8; r++) {
            m_i[r] = -INFINITY;
            l_i[r] = 0.0f;
            o_acc[r] = 0.0f;
        }

        for (uint k0 = 0; k0 < p.L; k0 += 32) {
            for (uint r = 0; r < 8; r++) {
                const uint kk = sg * 8 + r;
                const uint k = k0 + kk;
                if (k < p.L && lane < p.D) {
                    const ulong kv_base = (s_row + k) * hd + (ulong)h * p.D;
                    Ks[kk * LD + lane] = K[kv_base + lane];
                    Vs[kk * LD + lane] = V[kv_base + lane];
                } else {
                    Ks[kk * LD + lane] = 0.0f;
                    Vs[kk * LD + lane] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_m[4];
            UNROLL for (uint b = 0; b < 4; b++) s_m[b] = simdgroup_float8x8(0.0f);
            for (uint t = 0; t < d_tiles; t++) {
                UNROLL for (uint b = 0; b < 4; b++) {
                    simdgroup_float8x8 k_m;
                    simdgroup_load(k_m, Ks + (b * 8) * LD + t * 8, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_m[b], q_m[t], k_m, s_m[b]);
                }
            }
            UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(s_m[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha[8];
            const uint k_lane = k0 + lane;
            const bool k_ok = (k_lane < p.L);
            const float m_bias = k_ok ? ((1.0f - mask[s_row + k_lane]) * (-1e9f)) : -INFINITY;
            for (uint r = 0; r < 8; r++) {
                const uint i = sg_i0 + r;
                if (i < p.L) {
                    const float s_val = k_ok
                        ? (S_sg[r * LD + lane] * p.scale + B[((ulong)i * p.L + k_lane) * p.H + h] + m_bias)
                        : -INFINITY;
                    const float row_max = simd_max(s_val);
                    const float m_new = max(m_i[r], row_max);
                    const float a = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                    const float p_val = (k_ok && s_val > -INFINITY) ? exp(s_val - m_new) : 0.0f;
                    l_i[r] = l_i[r] * a + simd_sum(p_val);
                    m_i[r] = m_new;
                    alpha[r] = a;
                    S_sg[r * LD + lane] = p_val;
                } else {
                    alpha[r] = 0.0f;
                    S_sg[r * LD + lane] = 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 pv[4];
            for (uint b = 0; b < d_tiles; b++) pv[b] = simdgroup_float8x8(0.0f);
            UNROLL for (uint t = 0; t < 4; t++) {
                simdgroup_float8x8 p_m;
                simdgroup_load(p_m, S_sg + t * 8, LD);
                for (uint b = 0; b < d_tiles; b++) {
                    simdgroup_float8x8 v_m;
                    simdgroup_load(v_m, Vs + (t * 8) * LD + b * 8, LD);
                    simdgroup_multiply_accumulate(pv[b], p_m, v_m, pv[b]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = 0; b < d_tiles; b++) simdgroup_store(pv[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            UNROLL for (uint r = 0; r < 8; r++) {
                o_acc[r] = o_acc[r] * alpha[r] + S_sg[r * LD + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < p.D) {
            for (uint r = 0; r < 8; r++) {
                const uint i = sg_i0 + r;
                if (i < p.L) {
                    const ulong q_base = (s_row + i) * hd + (ulong)h * p.D;
                    const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                    O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
                }
            }
        }
        return;
    }

    const uint chunks = (p.D + 31) / 32;
    for (uint r = 0; r < 8; r++) {
        const uint i = sg_i0 + r;
        if (i >= p.L) break;
        const ulong q_base = (s_row + i) * hd + (ulong)h * p.D;
        float q_reg[8];
        float acc[8];
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m_i = -INFINITY;
        float l_i = 0.0f;
        for (uint k = 0; k < p.L; k++) {
            const ulong kv_base = (s_row + k) * hd + (ulong)h * p.D;
            float partial = 0.0f;
            for (uint c = 0; c < chunks; c++) {
                const uint d = lane + c * 32;
                if (d < p.D) partial += q_reg[c] * K[kv_base + d];
            }
            const float m_bias = (1.0f - mask[s_row + k]) * (-1e9f);
            const float score = simd_sum(partial) * p.scale + B[((ulong)i * p.L + k) * p.H + h] + m_bias;
            if (score > m_i) {
                const float a = (m_i == -INFINITY) ? 0.0f : exp(m_i - score);
                l_i = l_i * a + 1.0f;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) acc[c] = acc[c] * a + V[kv_base + d];
                }
                m_i = score;
            } else if (score > -INFINITY) {
                const float prob = exp(score - m_i);
                l_i += prob;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) acc[c] += prob * V[kv_base + d];
                }
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
        }
    }
}

// MSA Column Attention + fused sigmoid gate:
// Q, K, V, G, O: [S, L, H*D], mask: [S, L]. Attends over k in 0..S-1 for fixed column i.
// FlashAttention-2 simdgroup_float8x8 MMA: 4 simdgroups (128 threads) = BQ=32 queries x BK=32 keys for D <= 32.
kernel void af2_msa_col_attn(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *G [[buffer(3)]],
    device const float *mask [[buffer(4)]],
    device float *O [[buffer(5)]],
    constant Af2MsaAttnParams &p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint sg_s0 = tg.x * 32 + sg * 8;
    const uint i = tg.y;
    const uint h = tg.z;
    if (i >= p.L || h >= p.H) return;

    const ulong hd = (ulong)p.H * p.D;

    if (p.D <= 32) {
        constexpr uint LD = 36;
        threadgroup float Ks[32 * LD];
        threadgroup float Vs[32 * LD];
        threadgroup float Ss[32 * LD];
        threadgroup float *S_sg = Ss + sg * 8 * LD;
        const uint d_tiles = (p.D + 7) >> 3;

        for (uint r = 0; r < 8; r++) {
            const uint s = sg_s0 + r;
            S_sg[r * LD + lane] = (s < p.S && lane < p.D) ? Q[((ulong)s * p.L + i) * hd + (ulong)h * p.D + lane] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_m[4];
        for (uint t = 0; t < d_tiles; t++) simdgroup_load(q_m[t], S_sg + t * 8, LD);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float m_i[8];
        float l_i[8];
        float o_acc[8];
        UNROLL for (uint r = 0; r < 8; r++) {
            m_i[r] = -INFINITY;
            l_i[r] = 0.0f;
            o_acc[r] = 0.0f;
        }

        for (uint k0 = 0; k0 < p.S; k0 += 32) {
            for (uint r = 0; r < 8; r++) {
                const uint kk = sg * 8 + r;
                const uint k = k0 + kk;
                if (k < p.S && lane < p.D) {
                    const ulong kv_base = ((ulong)k * p.L + i) * hd + (ulong)h * p.D;
                    Ks[kk * LD + lane] = K[kv_base + lane];
                    Vs[kk * LD + lane] = V[kv_base + lane];
                } else {
                    Ks[kk * LD + lane] = 0.0f;
                    Vs[kk * LD + lane] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_m[4];
            UNROLL for (uint b = 0; b < 4; b++) s_m[b] = simdgroup_float8x8(0.0f);
            for (uint t = 0; t < d_tiles; t++) {
                UNROLL for (uint b = 0; b < 4; b++) {
                    simdgroup_float8x8 k_m;
                    simdgroup_load(k_m, Ks + (b * 8) * LD + t * 8, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_m[b], q_m[t], k_m, s_m[b]);
                }
            }
            UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(s_m[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha[8];
            const uint k_lane = k0 + lane;
            const bool k_ok = (k_lane < p.S);
            const float m_bias = k_ok ? ((1.0f - mask[(ulong)k_lane * p.L + i]) * (-1e9f)) : -INFINITY;
            for (uint r = 0; r < 8; r++) {
                const uint s = sg_s0 + r;
                if (s < p.S) {
                    const float s_val = k_ok ? (S_sg[r * LD + lane] * p.scale + m_bias) : -INFINITY;
                    const float row_max = simd_max(s_val);
                    const float m_new = max(m_i[r], row_max);
                    const float a = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                    const float p_val = (k_ok && s_val > -INFINITY) ? exp(s_val - m_new) : 0.0f;
                    l_i[r] = l_i[r] * a + simd_sum(p_val);
                    m_i[r] = m_new;
                    alpha[r] = a;
                    S_sg[r * LD + lane] = p_val;
                } else {
                    alpha[r] = 0.0f;
                    S_sg[r * LD + lane] = 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 pv[4];
            for (uint b = 0; b < d_tiles; b++) pv[b] = simdgroup_float8x8(0.0f);
            UNROLL for (uint t = 0; t < 4; t++) {
                simdgroup_float8x8 p_m;
                simdgroup_load(p_m, S_sg + t * 8, LD);
                for (uint b = 0; b < d_tiles; b++) {
                    simdgroup_float8x8 v_m;
                    simdgroup_load(v_m, Vs + (t * 8) * LD + b * 8, LD);
                    simdgroup_multiply_accumulate(pv[b], p_m, v_m, pv[b]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = 0; b < d_tiles; b++) simdgroup_store(pv[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            UNROLL for (uint r = 0; r < 8; r++) {
                o_acc[r] = o_acc[r] * alpha[r] + S_sg[r * LD + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < p.D) {
            for (uint r = 0; r < 8; r++) {
                const uint s = sg_s0 + r;
                if (s < p.S) {
                    const ulong q_base = ((ulong)s * p.L + i) * hd + (ulong)h * p.D;
                    const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                    O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
                }
            }
        }
        return;
    }

    const uint chunks = (p.D + 31) / 32;
    for (uint r = 0; r < 8; r++) {
        const uint s = sg_s0 + r;
        if (s >= p.S) break;
        const ulong q_base = ((ulong)s * p.L + i) * hd + (ulong)h * p.D;
        float q_reg[8];
        float acc[8];
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m_i = -INFINITY;
        float l_i = 0.0f;
        for (uint k = 0; k < p.S; k++) {
            const ulong kv_base = ((ulong)k * p.L + i) * hd + (ulong)h * p.D;
            float partial = 0.0f;
            for (uint c = 0; c < chunks; c++) {
                const uint d = lane + c * 32;
                if (d < p.D) partial += q_reg[c] * K[kv_base + d];
            }
            const float m_bias = (1.0f - mask[(ulong)k * p.L + i]) * (-1e9f);
            const float score = simd_sum(partial) * p.scale + m_bias;
            if (score > m_i) {
                const float a = (m_i == -INFINITY) ? 0.0f : exp(m_i - score);
                l_i = l_i * a + 1.0f;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) acc[c] = acc[c] * a + V[kv_base + d];
                }
                m_i = score;
            } else if (score > -INFINITY) {
                const float prob = exp(score - m_i);
                l_i += prob;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) acc[c] += prob * V[kv_base + d];
                }
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
        }
    }
}

// Masked column mean: Y[i, c] = (sum_s mask[s, i] * X[s, i, c]) / (sum_s mask[s, i] + 1e-10)
struct Af2ColMeanParams { uint S; uint L; uint C; };
kernel void af2_masked_col_mean(
    device const float *X [[buffer(0)]],
    device const float *mask [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant Af2ColMeanParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint i = gid.y;
    if (c >= p.C || i >= p.L) return;
    float acc = 0.0f;
    float msum = 0.0f;
    for (uint s = 0; s < p.S; s++) {
        const float m = mask[(ulong)s * p.L + i];
        acc += m * X[((ulong)s * p.L + i) * p.C + c];
        msum += m;
    }
    Y[(ulong)i * p.C + c] = acc / (msum + 1e-10f);
}

// ExtraMSA Global Column Attention:
// Q: [L, H*D], K: [S, L, D] (shared across heads), V: [S, L, D], G: [S, L, H*D], mask: [S, L], O: [S, L, H*D].
// 1 simdgroup (32 threads) per (i, h).
kernel void af2_global_col_sdpa(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *G [[buffer(3)]],
    device const float *mask [[buffer(4)]],
    device float *O [[buffer(5)]],
    constant Af2MsaAttnParams &p [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint i = tg.x;
    const uint h = tg.y;
    if (i >= p.L || h >= p.H) return;

    const ulong hd = (ulong)p.H * p.D;
    const ulong q_base = (ulong)i * hd + (ulong)h * p.D;
    float q_reg[4];
    float acc[4];
    const uint chunks = (p.D + 31) / 32;
    for (uint c = 0; c < chunks; c++) {
        const uint d = lane + c * 32;
        q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    for (uint s = 0; s < p.S; s++) {
        const ulong kv_base = ((ulong)s * p.L + i) * p.D;
        float partial = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) partial += q_reg[c] * K[kv_base + d];
        }
        const float m_bias = (1.0f - mask[(ulong)s * p.L + i]) * (-1e9f);
        const float score = simd_sum(partial) * p.scale + m_bias;
        if (score > m_i) {
            const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - score);
            l_i = l_i * alpha + 1.0f;
            for (uint c = 0; c < chunks; c++) {
                const uint d = lane + c * 32;
                if (d < p.D) acc[c] = acc[c] * alpha + V[kv_base + d];
            }
            m_i = score;
        } else if (score > -INFINITY) {
            const float prob = exp(score - m_i);
            l_i += prob;
            for (uint c = 0; c < chunks; c++) {
                const uint d = lane + c * 32;
                if (d < p.D) acc[c] += prob * V[kv_base + d];
            }
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < chunks; c++) acc[c] *= inv_l;

    for (uint s = 0; s < p.S; s++) {
        const ulong out_base = ((ulong)s * p.L + i) * hd + (ulong)h * p.D;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) {
                O[out_base + d] = sigmoid_f(G[out_base + d]) * acc[c];
            }
        }
    }
}

// AF2 OuterProductMean raw sum + norm:
// A, B: [S, L, C], mask: [S, L] -> O: [L, L, C*C], norm: [L, L] (1e-3 + sum_s mask[s,i]*mask[s,j]).
// 1 threadgroup (128 threads = 4 simdgroups) per (j, i). Uses simdgroup_float8x8 MMA when C == 32 (32x fewer reads).
struct Af2OpmParams { uint S; uint L; uint C; };
kernel void af2_opm_raw(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device const float *mask [[buffer(2)]],
    device float *O [[buffer(3)]],
    device float *norm [[buffer(4)]],
    constant Af2OpmParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint j = tg.x;
    const uint i = tg.y;
    if (j >= p.L || i >= p.L) return;
    const ulong ij = (ulong)i * p.L + j;

    if (p.C == 32) {
        const uint sg = tid >> 5;
        const uint lane = tid & 31;
        const uint sg_r = sg >> 1;
        const uint sg_c = sg & 1;
        const uint c0 = sg_r * 16;
        const uint d0 = sg_c * 16;

        threadgroup float As[16 * 36];
        threadgroup float Bs[16 * 36];
        threadgroup float den_s[4];

        simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        float den_acc = 0.0f;
        for (uint s0 = 0; s0 < p.S; s0 += 16) {
            for (uint r = 0; r < 4; r++) {
                const uint ss = sg * 4 + r;
                const uint s = s0 + ss;
                if (s < p.S) {
                    const float mi = mask[(ulong)s * p.L + i];
                    const float mj = mask[(ulong)s * p.L + j];
                    As[ss * 36 + lane] = A[((ulong)s * p.L + i) * 32 + lane] * mi;
                    Bs[ss * 36 + lane] = B[((ulong)s * p.L + j) * 32 + lane] * mj;
                    if (lane == 0) den_acc += mi * mj;
                } else {
                    As[ss * 36 + lane] = 0.0f;
                    Bs[ss * 36 + lane] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint ks = 0; ks < 16; ks += 8) {
                simdgroup_float8x8 a0, a1, b0, b1;
                simdgroup_load(a0, As + ks * 36 + c0, 36, ulong2(0, 0), true);
                simdgroup_load(a1, As + ks * 36 + c0 + 8, 36, ulong2(0, 0), true);
                simdgroup_load(b0, Bs + ks * 36 + d0, 36);
                simdgroup_load(b1, Bs + ks * 36 + d0 + 8, 36);
                simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device float *dst = O + ij * 1024;
        simdgroup_store(acc00, dst + (c0 + 0) * 32 + (d0 + 0), 32);
        simdgroup_store(acc01, dst + (c0 + 0) * 32 + (d0 + 8), 32);
        simdgroup_store(acc10, dst + (c0 + 8) * 32 + (d0 + 0), 32);
        simdgroup_store(acc11, dst + (c0 + 8) * 32 + (d0 + 8), 32);

        if (lane == 0) den_s[sg] = den_acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) norm[ij] = den_s[0] + den_s[1] + den_s[2] + den_s[3] + 1e-3f;
        return;
    }

    const uint CC = p.C * p.C;
    device float *dst = O + ij * CC;
    for (uint cd = tid; cd < CC; cd += 128) {
        const uint c = cd / p.C;
        const uint d = cd % p.C;
        float num = 0.0f;
        float den = 0.0f;
        for (uint s = 0; s < p.S; s++) {
            const float mi = mask[(ulong)s * p.L + i];
            const float mj = mask[(ulong)s * p.L + j];
            num += (A[((ulong)s * p.L + i) * p.C + c] * mi) * (B[((ulong)s * p.L + j) * p.C + d] * mj);
            den += mi * mj;
        }
        dst[cd] = num;
        if (cd == 0) norm[ij] = den + 1e-3f;
    }
}

// Z[i, j, c] += Y[i, j, c] / norm[i, j]
struct Af2DivAddParams { uint L; uint C; };
kernel void af2_div_add_pair(
    device float *Z [[buffer(0)]],
    device const float *Y [[buffer(1)]],
    device const float *norm [[buffer(2)]],
    constant Af2DivAddParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint ij = gid.y;
    if (c >= p.C || ij >= p.L * p.L) return;
    const ulong idx = (ulong)ij * p.C + c;
    Z[idx] += Y[idx] / norm[ij];
}

// AF2 Structure Module: local points -> global points via rigid [L, 12]
// is_multimer == 0: proj[i, off + xyz * (H*P) + h * P + p]
// is_multimer == 1: proj[i, off + (h * 3 + xyz) * P + p]
// out: [L, H, P, 3]
struct Af2PtsGlobalParams { uint L; uint H; uint P; uint stride; uint off; uint is_multimer; };
kernel void af2_pts_global(
    device const float *proj [[buffer(0)]],
    device const float *rig [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant Af2PtsGlobalParams &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint pt = gid.x;
    const uint h = gid.y;
    const uint i = gid.z;
    if (pt >= p.P || h >= p.H || i >= p.L) return;

    device const float *src = proj + (ulong)i * p.stride + p.off;
    float lx, ly, lz;
    if (p.is_multimer == 0) {
        const uint hp = p.H * p.P;
        const uint idx = h * p.P + pt;
        lx = src[idx];
        ly = src[hp + idx];
        lz = src[2 * hp + idx];
    } else {
        const uint base = h * 3 * p.P;
        lx = src[base + pt];
        ly = src[base + p.P + pt];
        lz = src[base + 2 * p.P + pt];
    }
    device const float *r = rig + (ulong)i * 12;
    device float *dst = out + (((ulong)i * p.H + h) * p.P + pt) * 3;
    dst[0] = r[0] * lx + r[1] * ly + r[2] * lz + r[9];
    dst[1] = r[3] * lx + r[4] * ly + r[5] * lz + r[10];
    dst[2] = r[6] * lx + r[7] * ly + r[8] * lz + r[11];
}

// AF2 IPA Attention Weights: attn[q, k, h] = softmax_k(logits)
// 1 simdgroup (32 threads) per (q, h).
struct Af2IpaAttnParams {
    uint L;
    uint H;
    uint Cs;
    uint Pq;
    uint q_stride;
    uint q_head_stride;
    uint k_stride;
    uint k_off;
    uint k_head_stride;
    float q_scale;
};
kernel void af2_ipa_attn(
    device const float *Q_sc [[buffer(0)]],
    device const float *K_sc [[buffer(1)]],
    device const float *Q_pt [[buffer(2)]],
    device const float *K_pt [[buffer(3)]],
    device const float *B2d [[buffer(4)]],
    device const float *pw [[buffer(5)]],
    device const float *seq_mask [[buffer(6)]],
    device float *attn [[buffer(7)]],
    constant Af2IpaAttnParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint q = tg.x;
    const uint h = tg.y;
    if (q >= p.L || h >= p.H) return;

    device const float *q_s = Q_sc + (ulong)q * p.q_stride + (ulong)h * p.q_head_stride;
    device const float *q_p = Q_pt + ((ulong)q * p.H + h) * p.Pq * 3;
    const float w_h = pw[h];
    const float mq = seq_mask[q];
    const float inv_sqrt3 = 0.5773502691896258f;

    float mx = -INFINITY;
    for (uint k = lane; k < p.L; k += 32) {
        device const float *k_s = K_sc + (ulong)k * p.k_stride + p.k_off + (ulong)h * p.k_head_stride;
        float sc = 0.0f;
        for (uint c = 0; c < p.Cs; c++) sc += (q_s[c] * p.q_scale) * k_s[c];
        device const float *k_p = K_pt + ((ulong)k * p.H + h) * p.Pq * 3;
        float d2 = 0.0f;
        for (uint j = 0; j < p.Pq * 3; j++) {
            float d = q_p[j] - k_p[j];
            d2 += d * d;
        }
        float s = (sc + B2d[((ulong)q * p.L + k) * p.H + h] - 0.5f * w_h * d2 - 1e5f * (1.0f - mq * seq_mask[k])) * inv_sqrt3;
        attn[((ulong)q * p.L + k) * p.H + h] = s;
        mx = max(mx, s);
    }
    mx = simd_max(mx);
    float sum = 0.0f;
    for (uint k = lane; k < p.L; k += 32) {
        float e = exp(attn[((ulong)q * p.L + k) * p.H + h] - mx);
        attn[((ulong)q * p.L + k) * p.H + h] = e;
        sum += e;
    }
    sum = simd_sum(sum);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (uint k = lane; k < p.L; k += 32) {
        attn[((ulong)q * p.L + k) * p.H + h] *= inv;
    }
}

// AF2 IPA Output concat: fin[q, H*Cs | H*Pv (x) | H*Pv (y) | H*Pv (z) | H*Pv (norm) | H*Cz]
struct Af2IpaOutParams {
    uint L;
    uint H;
    uint Cs;
    uint Pv;
    uint Cz;
    uint v_stride;
    uint v_off;
    uint v_head_stride;
};
kernel void af2_ipa_out(
    device const float *attn [[buffer(0)]],
    device const float *V_sc [[buffer(1)]],
    device const float *V_pt [[buffer(2)]],
    device const float *Z [[buffer(3)]],
    device const float *rig [[buffer(4)]],
    device float *fin [[buffer(5)]],
    constant Af2IpaOutParams &p [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint col = gid.x;
    const uint q = gid.y;
    const uint n_sc = p.H * p.Cs;
    const uint n_pt = p.H * p.Pv;
    const uint n_pair = p.H * p.Cz;
    const uint fw = n_sc + 4 * n_pt + n_pair;
    if (q >= p.L || col >= fw) return;

    device float *out = fin + (ulong)q * fw;
    if (col < n_sc) {
        const uint h = col / p.Cs;
        const uint c = col % p.Cs;
        float acc = 0.0f;
        for (uint k = 0; k < p.L; k++) {
            acc += attn[((ulong)q * p.L + k) * p.H + h] * V_sc[(ulong)k * p.v_stride + p.v_off + (ulong)h * p.v_head_stride + c];
        }
        out[col] = acc;
    } else if (col < n_sc + n_pt) {
        // Compute all 4 point components (x, y, z, norm) once per (h, pt)
        const uint hp = col - n_sc;
        const uint h = hp / p.Pv;
        const uint pt = hp % p.Pv;
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        for (uint k = 0; k < p.L; k++) {
            const float a = attn[((ulong)q * p.L + k) * p.H + h];
            device const float *vp = V_pt + (((ulong)k * p.H + h) * p.Pv + pt) * 3;
            gx += a * vp[0];
            gy += a * vp[1];
            gz += a * vp[2];
        }
        device const float *r = rig + (ulong)q * 12;
        const float dx = gx - r[9];
        const float dy = gy - r[10];
        const float dz = gz - r[11];
        const float lx = r[0] * dx + r[3] * dy + r[6] * dz;
        const float ly = r[1] * dx + r[4] * dy + r[7] * dz;
        const float lz = r[2] * dx + r[5] * dy + r[8] * dz;
        out[n_sc + hp] = lx;
        out[n_sc + n_pt + hp] = ly;
        out[n_sc + 2 * n_pt + hp] = lz;
        out[n_sc + 3 * n_pt + hp] = sqrt(max(lx * lx + ly * ly + lz * lz, 1e-8f));
    } else if (col >= n_sc + 4 * n_pt) {
        const uint hc = col - (n_sc + 4 * n_pt);
        const uint h = hc / p.Cz;
        const uint c = hc % p.Cz;
        float acc = 0.0f;
        for (uint k = 0; k < p.L; k++) {
            acc += attn[((ulong)q * p.L + k) * p.H + h] * Z[((ulong)q * p.L + k) * p.Cz + c];
        }
        out[col] = acc;
    }
}

// AF2 QuatRigid update: rig[i] = rig[i] @ quat_rigid(upd[i])
struct Af2RigidUpdateParams { uint L; };
kernel void af2_rigid_update(
    device float *rig [[buffer(0)]],
    device const float *upd [[buffer(1)]],
    constant Af2RigidUpdateParams &p [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= p.L) return;
    device const float *u = upd + (ulong)i * 6;
    float w = 1.0f, x = u[0], y = u[1], z = u[2];
    float inv = rsqrt(max(1e-12f, w * w + x * x + y * y + z * z));
    w *= inv; x *= inv; y *= inv; z *= inv;
    float U[9] = {
        1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - w * z),        2.0f * (x * z + w * y),
        2.0f * (x * y + w * z),        1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - w * x),
        2.0f * (x * z - w * y),        2.0f * (y * z + w * x),        1.0f - 2.0f * (x * x + y * y)
    };
    device float *r = rig + (ulong)i * 12;
    float R[9];
    for (int k = 0; k < 9; k++) R[k] = r[k];
    float t_old[3] = { r[9], r[10], r[11] };
    float C[9];
    for (int row = 0; row < 3; row++) {
        for (int col = 0; col < 3; col++) {
            C[row * 3 + col] = R[row * 3 + 0] * U[0 * 3 + col]
                             + R[row * 3 + 1] * U[1 * 3 + col]
                             + R[row * 3 + 2] * U[2 * 3 + col];
        }
    }
    for (int k = 0; k < 9; k++) r[k] = C[k];
    r[9]  = R[0] * u[3] + R[1] * u[4] + R[2] * u[5] + t_old[0];
    r[10] = R[3] * u[3] + R[4] * u[4] + R[5] * u[5] + t_old[1];
    r[11] = R[6] * u[3] + R[7] * u[4] + R[8] * u[5] + t_old[2];
}

// ============================================================================
// ESMFold2 (Biohub) kernels
// ============================================================================

inline float ef2_erf(float x) {
    // Abramowitz & Stegun 7.1.26 (max |err| < 1.5e-7)
    const float s = x < 0.0f ? -1.0f : 1.0f;
    const float a = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                         - 0.284496736f) * t + 0.254829592f) * t);
    return s * (1.0f - poly * exp(-a * a));
}

inline float ef2_bf16_round(float v) {
    uint bits = as_type<uint>(v);
    uint rounding = 0x7FFFu + ((bits >> 16) & 1u);
    return as_type<float>((bits + rounding) & 0xFFFF0000u);
}

kernel void gelu_inplace(
    device float *x [[buffer(0)]],
    constant uint &n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + ef2_erf(v * 0.7071067811865475f));
}

// Pair join for ESMFold2 SingleToPair: out[i, j] = [s[i]*s[j] | s[i]-s[j]] ([T*T, 2*C])
struct Ef2PairJoinParams { uint T; uint C; };
kernel void ef2_pair_join(
    device const float *s [[buffer(0)]],
    device float *out [[buffer(1)]],
    constant Ef2PairJoinParams &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint j = gid.y;
    const uint i = gid.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    const float a = s[(ulong)i * p.C + c];
    const float b = s[(ulong)j * p.C + c];
    const ulong base = ((ulong)i * p.T + j) * (2 * p.C);
    out[base + c] = a * b;
    out[base + p.C + c] = a - b;
}

// RMSNorm + adaLN modulation: y[r, c] = rms_norm(x[r], eps) * (1 + mod[r, scale_off + c]) + mod[r, shift_off + c]
struct Ef2RmsModParams { uint rows; uint dim; uint mod_stride; uint shift_off; uint scale_off; float eps; };
kernel void ef2_rms_modulate(
    device const float *x [[buffer(0)]],
    device const float *mod [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant Ef2RmsModParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float scratch[256];
    device const float *xr = x + (ulong)row * p.dim;
    float s = 0.0f;
    for (uint c = tid; c < p.dim; c += tpg) {
        const float v = xr[c];
        s += v * v;
    }
    scratch[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint stride = tpg >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv = rsqrt(scratch[0] / float(p.dim) + p.eps);
    device const float *mr = mod + (ulong)row * p.mod_stride;
    device float *yr = y + (ulong)row * p.dim;
    for (uint c = tid; c < p.dim; c += tpg) {
        yr[c] = xr[c] * inv * (1.0f + mr[p.scale_off + c]) + mr[p.shift_off + c];
    }
}

// Per-head Q/K RMSNorm + 3D+UID RoPE (split-half D=32) + BF16 rounding of Q, K, V in packed [A, 3*C]
struct Ef2SwaPrepParams { uint A; uint H; uint D; float eps; uint round_bf16; };
kernel void ef2_swa_qk_norm_rope(
    device float *qkv [[buffer(0)]],
    device const float *cos_t [[buffer(1)]],
    device const float *sin_t [[buffer(2)]],
    constant Ef2SwaPrepParams &p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint a = tgid.x;
    const uint h = tgid.y;
    if (a >= p.A || h >= p.H || lane >= p.D) return;
    const uint C = p.H * p.D;
    device float *base = qkv + (ulong)a * (3 * C) + h * p.D;
    float qv = base[lane];
    float kv = base[C + lane];
    float vv = base[2 * C + lane];
    const float inv_q = rsqrt(simd_sum(qv * qv) / float(p.D) + p.eps);
    const float inv_k = rsqrt(simd_sum(kv * kv) / float(p.D) + p.eps);
    qv *= inv_q;
    kv *= inv_k;
    const uint half_d = p.D >> 1;
    const float q_pair = simd_shuffle_xor(qv, (ushort)half_d);
    const float k_pair = simd_shuffle_xor(kv, (ushort)half_d);
    const uint d_idx = lane & (half_d - 1);
    const float cs = cos_t[(ulong)a * half_d + d_idx];
    const float sn = sin_t[(ulong)a * half_d + d_idx];
    float q_out = (lane < half_d) ? (qv * cs - q_pair * sn) : (qv * cs + q_pair * sn);
    float k_out = (lane < half_d) ? (kv * cs - k_pair * sn) : (kv * cs + k_pair * sn);
    if (p.round_bf16 != 0) {
        q_out = ef2_bf16_round(q_out);
        k_out = ef2_bf16_round(k_out);
        vv = ef2_bf16_round(vv);
    }
    base[lane] = q_out;
    base[C + lane] = k_out;
    base[2 * C + lane] = vv;
}

// Sliding-window attention over packed [A, 3*C] QKV with valid-atom mask (half-window hw)
struct Ef2SwaAttnParams { uint A; uint H; uint D; uint hw; float scale; };
kernel void ef2_swa_attn(
    device const float *qkv [[buffer(0)]],
    device const float *atom_mask [[buffer(1)]],
    device const uint *atom_rank [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant Ef2SwaAttnParams &p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint a = tgid.x;
    const uint h = tgid.y;
    if (a >= p.A || h >= p.H || lane >= p.D) return;
    const uint C = p.H * p.D;
    device float *o_row = out + (ulong)a * C + h * p.D;
    if (atom_mask[a] == 0.0f) {
        o_row[lane] = 0.0f;
        return;
    }
    const float qv = qkv[(ulong)a * (3 * C) + h * p.D + lane] * p.scale;
    const int rq = (int)atom_rank[a];
    const uint j_lo = a > p.hw ? a - p.hw : 0;
    const uint j_hi = min(p.A, a + p.hw + 1);
    float m = -INFINITY;
    float l = 0.0f;
    float acc = 0.0f;
    for (uint j = j_lo; j < j_hi; j++) {
        if (atom_mask[j] == 0.0f) continue;
        const int rk = (int)atom_rank[j];
        if (abs(rk - rq) > (int)p.hw) continue;
        device const float *kb = qkv + (ulong)j * (3 * C) + h * p.D;
        const float dot = simd_sum(qv * kb[C + lane]);
        if (dot > m) {
            const float corr = (m == -INFINITY) ? 0.0f : exp(m - dot);
            l = l * corr + 1.0f;
            acc = acc * corr + kb[2 * C + lane];
            m = dot;
        } else if (dot > -INFINITY) {
            const float w = exp(dot - m);
            l += w;
            acc += w * kb[2 * C + lane];
        }
    }
    o_row[lane] = l > 0.0f ? acc / l : 0.0f;
}

// Row attention pooling: pooled[i, c] = sum_j softmax_j(scores[i, j]) * z[i, j, c]
struct Ef2RowPoolParams { uint T; uint C; };
kernel void ef2_row_attn_pool(
    device const float *scores [[buffer(0)]],
    device const float *z [[buffer(1)]],
    device float *pooled [[buffer(2)]],
    constant Ef2RowPoolParams &p [[buffer(3)]],
    uint i [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    if (i >= p.T) return;
    threadgroup float red[256];
    device const float *sc = scores + (ulong)i * p.T;
    float mx = -INFINITY;
    for (uint j = tid; j < p.T; j += tpg) mx = max(mx, sc[j]);
    red[tid] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] = max(red[tid], red[tid + s]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    mx = red[0];
    float sum = 0.0f;
    for (uint j = tid; j < p.T; j += tpg) sum += exp(sc[j] - mx);
    red[tid] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_sum = 1.0f / max(red[0], 1e-30f);
    for (uint c = tid; c < p.C; c += tpg) {
        float acc = 0.0f;
        for (uint j = 0; j < p.T; j++) {
            const float w = exp(sc[j] - mx) * inv_sum;
            acc += w * z[((ulong)i * p.T + j) * p.C + c];
        }
        pooled[(ulong)i * p.C + c] = acc;
    }
}

// Per-atom pLDDT projection & expectation over [0, 1] for ESMFold2
struct Ef2PlddtAtomParams { uint A; uint D; uint n_bins; };
kernel void ef2_plddt_atom(
    device const float *single_ln [[buffer(0)]],
    device const uint *atom_to_token [[buffer(1)]],
    device const uint *atom_slot [[buffer(2)]],
    device const float *plddt_w [[buffer(3)]],
    device float *out_plddt [[buffer(4)]],
    constant Ef2PlddtAtomParams &p [[buffer(5)]],
    uint a [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (a >= p.A) return;
    threadgroup float logits[64];
    const uint tok = atom_to_token[a];
    const uint slot = atom_slot[a];
    device const float *sr = single_ln + (ulong)tok * p.D;
    device const float *wb = plddt_w + (ulong)slot * p.D * p.n_bins;
    if (tid < p.n_bins) {
        float acc = 0.0f;
        for (uint c = 0; c < p.D; c++) {
            acc += sr[c] * wb[(ulong)c * p.n_bins + tid];
        }
        logits[tid] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float mx = -INFINITY;
        for (uint b = 0; b < p.n_bins; b++) mx = max(mx, logits[b]);
        float tot = 0.0f;
        float exp_val = 0.0f;
        for (uint b = 0; b < p.n_bins; b++) {
            const float w = exp(logits[b] - mx);
            tot += w;
            exp_val += w * ((float(b) + 0.5f) / float(p.n_bins));
        }
        out_plddt[a] = exp_val / max(tot, 1e-30f);
    }
}

// Protenix-2 / AF3 windowed atom-pair geometry + initial linear embedding:
// Same as atom_pair_init except d = ref_pos[q] - ref_pos[k] (AF3 / Protenix-2 sign convention).
kernel void px2_atom_pair_init(
    device const float *ref_pos [[buffer(0)]],
    device const float *atom_mask [[buffer(1)]],
    device const uint *atom_uid [[buffer(2)]],
    device const float *w_pos [[buffer(3)]],
    device const float *w_dist [[buffer(4)]],
    device const float *w_mask [[buffer(5)]],
    device float *P [[buffer(6)]],
    constant AtomPairInitParams &p [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint q = gid.z;
    if (c >= p.atom_z || t >= 128 || q >= p.N_pad) return;

    const int k_w = int(q / 32);
    const int k = k_w * 32 - 48 + int(t);
    float val = 0.0f;
    if (k >= 0 && k < int(p.N_pad) && atom_mask[q] > 0.5f && atom_mask[k] > 0.5f && atom_uid[q] == atom_uid[k]) {
        const float dx = ref_pos[(ulong)q * 3 + 0] - ref_pos[(ulong)k * 3 + 0];
        const float dy = ref_pos[(ulong)q * 3 + 1] - ref_pos[(ulong)k * 3 + 1];
        const float dz = ref_pos[(ulong)q * 3 + 2] - ref_pos[(ulong)k * 3 + 2];
        const float dn = 1.0f / (1.0f + dx * dx + dy * dy + dz * dz);
        const ulong wp = (ulong)c * 3;
        val = w_pos[wp + 0] * dx + w_pos[wp + 1] * dy + w_pos[wp + 2] * dz + w_dist[c] * dn + w_mask[c];
    }
    P[((ulong)q * 128 + t) * p.atom_z + c] = val;
}

// ============================================================================
// Chai-1 Specialized Kernels
// ============================================================================

// Chai-1 fused atom pair init + pair_update_block outer sum:
// P[q, t, c] = b_ap[c] + W_ap[c, dist_bin] + W_ap[c, 12]/(1+sq) + (valid ? W_ap[c, 13] : 0)
//            + c_q[q, c] + c_k[k_wrap, c] + (has_z ? z_p[tok[q], tok[k_wrap], c] : 0)
struct ChaiAtomPairInitParams { uint N_pad; uint T; uint atom_z; uint has_z; };
kernel void chai_atom_pair_init(
    device const float *ref_pos [[buffer(0)]],
    device const float *atom_mask [[buffer(1)]],
    device const uint *atom_uid [[buffer(2)]],
    device const float *w_ap [[buffer(3)]],
    device const float *b_ap [[buffer(4)]],
    device const float *c_q [[buffer(5)]],
    device const float *c_k [[buffer(6)]],
    device const float *z_p [[buffer(7)]],
    device const uint *atom_tok [[buffer(8)]],
    device float *P [[buffer(9)]],
    constant ChaiAtomPairInitParams &p [[buffer(10)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint q = gid.z;
    if (c >= p.atom_z || t >= 128 || q >= p.N_pad) return;

    const int n_i = int(p.N_pad);
    const int k_raw = int(q / 32) * 32 - 48 + int(t);
    const bool in_bounds = (k_raw >= 0 && k_raw < n_i);
    const uint kw = uint(((k_raw % n_i) + n_i) % n_i);

    const float dx = ref_pos[(ulong)q * 3 + 0] - ref_pos[(ulong)kw * 3 + 0];
    const float dy = ref_pos[(ulong)q * 3 + 1] - ref_pos[(ulong)kw * 3 + 1];
    const float dz = ref_pos[(ulong)q * 3 + 2] - ref_pos[(ulong)kw * 3 + 2];
    const float sq = dx * dx + dy * dy + dz * dz;

    const bool valid = in_bounds && (atom_mask[q] > 0.5f) && (atom_mask[kw] > 0.5f) && (atom_uid[q] == atom_uid[kw]);
    const float edges[10] = { 0.0f, 1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f, 64.0f, 144.0f, 256.0f };
    uint idx = 0;
    for (uint e = 0; e < 10; e++) {
        if (sq > edges[e]) idx += 1;
    }
    if (!valid) idx = 11;

    device const float *wc = w_ap + (ulong)c * 14;
    float val = b_ap[c] + wc[idx] + wc[12] / (1.0f + sq) + (valid ? wc[13] : 0.0f);
    val += c_q[(ulong)q * p.atom_z + c] + c_k[(ulong)kw * p.atom_z + c];
    if (p.has_z != 0) {
        val += z_p[((ulong)atom_tok[q] * p.T + atom_tok[kw]) * p.atom_z + c];
    }
    P[((ulong)q * 128 + t) * p.atom_z + c] = val;
}

// Chai-1 AdaLN (no affine LN with eps=0.1, raw scale+1 and shift from ss[rows, 2*dim]):
// Y[r, c] = ((X[r, c] - mean) * inv_std) * (SS[r, c] + 1.0f) + SS[r, dim + c]
struct ChaiAdalnParams { uint rows; uint dim; float eps; };
kernel void chai_adaln_raw(
    device const float *X [[buffer(0)]],
    device const float *SS [[buffer(1)]],
    device float *Y [[buffer(2)]],
    constant ChaiAdalnParams &p [[buffer(3)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tpg [[threads_per_threadgroup]]
) {
    if (r >= p.rows) return;
    threadgroup float red[256];
    device const float *xr = X + (ulong)r * p.dim;
    device const float *ssr = SS + (ulong)r * (2 * p.dim);
    device float *yr = Y + (ulong)r * p.dim;

    float s = 0.0f;
    for (uint c = tid; c < p.dim; c += tpg) s += xr[c];
    red[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = tpg >> 1; step > 0; step >>= 1) {
        if (tid < step) red[tid] += red[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float mean = red[0] / float(p.dim);

    float v = 0.0f;
    for (uint c = tid; c < p.dim; c += tpg) {
        const float d = xr[c] - mean;
        v += d * d;
    }
    red[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint step = tpg >> 1; step > 0; step >>= 1) {
        if (tid < step) red[tid] += red[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float inv_std = rsqrt(red[0] / float(p.dim) + p.eps);

    for (uint c = tid; c < p.dim; c += tpg) {
        yr[c] = (xr[c] - mean) * inv_std * (ssr[c] + 1.0f) + ssr[p.dim + c];
    }
}

// Chai-1 Windowed Atom Pair-Biased SDPA with same-ref-space mask (q_uid == k_uid) and fused sigmoid gate G.
// FlashAttention-2 simdgroup_float8x8 MMA: 1 threadgroup (128 threads = 4 simdgroups) per entire 32-atom window!
kernel void chai_atom_window_sdpa(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *G [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device const float *atom_mask [[buffer(5)]],
    device const uint *atom_uid [[buffer(6)]],
    device float *O [[buffer(7)]],
    constant AtomWindowSdpaParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint sg_q0 = tg.x * 32 + sg * 8;
    const uint h = tg.y;
    if (h >= p.H || p.D == 0 || p.D > 32) return;

    const ulong hd = (ulong)p.H * p.D;
    const int k_base_idx = int(tg.x) * 32 - 48;

    if (p.D <= 32) {
        constexpr uint LD = 36;
        threadgroup float Ks[32 * LD];
        threadgroup float Vs[32 * LD];
        threadgroup float Ss[32 * LD];
        threadgroup float *S_sg = Ss + sg * 8 * LD;
        const uint d_tiles = (p.D + 7) >> 3;

        bool q_ok_arr[8];
        uint q_uid_arr[8];
        for (uint r = 0; r < 8; r++) {
            const uint q = sg_q0 + r;
            const bool ok = (q < p.N_pad && atom_mask[q] > 0.5f);
            q_ok_arr[r] = ok;
            q_uid_arr[r] = ok ? atom_uid[q] : 0;
            S_sg[r * LD + lane] = (ok && lane < p.D) ? Q[(ulong)q * hd + (ulong)h * p.D + lane] : 0.0f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_m[4];
        for (uint t = 0; t < d_tiles; t++) simdgroup_load(q_m[t], S_sg + t * 8, LD);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float m_i[8];
        float l_i[8];
        float o_acc[8];
        UNROLL for (uint r = 0; r < 8; r++) {
            m_i[r] = -INFINITY;
            l_i[r] = 0.0f;
            o_acc[r] = 0.0f;
        }

        for (uint t0 = 0; t0 < 128; t0 += 32) {
            for (uint r = 0; r < 8; r++) {
                const uint kk = sg * 8 + r;
                const int k = k_base_idx + int(t0 + kk);
                const bool ok = (k >= 0 && k < int(p.N_pad) && atom_mask[k] > 0.5f);
                if (ok && lane < p.D) {
                    const ulong kv_base = (ulong)k * hd + (ulong)h * p.D;
                    Ks[kk * LD + lane] = K[kv_base + lane];
                    Vs[kk * LD + lane] = V[kv_base + lane];
                } else {
                    Ks[kk * LD + lane] = 0.0f;
                    Vs[kk * LD + lane] = 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_m[4];
            UNROLL for (uint b = 0; b < 4; b++) s_m[b] = simdgroup_float8x8(0.0f);
            for (uint t = 0; t < d_tiles; t++) {
                UNROLL for (uint b = 0; b < 4; b++) {
                    simdgroup_float8x8 k_m;
                    simdgroup_load(k_m, Ks + (b * 8) * LD + t * 8, LD, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(s_m[b], q_m[t], k_m, s_m[b]);
                }
            }
            UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(s_m[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            float alpha[8];
            const int k_lane = k_base_idx + int(t0 + lane);
            const bool k_ok = (k_lane >= 0 && k_lane < int(p.N_pad) && atom_mask[k_lane] > 0.5f);
            const uint k_u = k_ok ? atom_uid[k_lane] : 0;
            for (uint r = 0; r < 8; r++) {
                const uint q = sg_q0 + r;
                if (q_ok_arr[r]) {
                    const bool pair_ok = (k_ok && k_u == q_uid_arr[r]);
                    float s_val = -INFINITY;
                    if (pair_ok) {
                        s_val = S_sg[r * LD + lane] * p.scale
                            + bias[((ulong)q * 128 + (t0 + lane)) * p.bias_stride + p.bias_off + h];
                    }
                    const float row_max = simd_max(s_val);
                    const float m_new = max(m_i[r], row_max);
                    const float a = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                    const float p_val = (pair_ok && s_val > -INFINITY) ? exp(s_val - m_new) : 0.0f;
                    l_i[r] = l_i[r] * a + simd_sum(p_val);
                    m_i[r] = m_new;
                    alpha[r] = a;
                    S_sg[r * LD + lane] = p_val;
                } else {
                    alpha[r] = 0.0f;
                    S_sg[r * LD + lane] = 0.0f;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 pv[4];
            for (uint b = 0; b < d_tiles; b++) pv[b] = simdgroup_float8x8(0.0f);
            UNROLL for (uint t = 0; t < 4; t++) {
                simdgroup_float8x8 p_m;
                simdgroup_load(p_m, S_sg + t * 8, LD);
                for (uint b = 0; b < d_tiles; b++) {
                    simdgroup_float8x8 v_m;
                    simdgroup_load(v_m, Vs + (t * 8) * LD + b * 8, LD);
                    simdgroup_multiply_accumulate(pv[b], p_m, v_m, pv[b]);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint b = 0; b < d_tiles; b++) simdgroup_store(pv[b], S_sg + b * 8, LD);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            UNROLL for (uint r = 0; r < 8; r++) {
                o_acc[r] = o_acc[r] * alpha[r] + S_sg[r * LD + lane];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (lane < p.D) {
            for (uint r = 0; r < 8; r++) {
                const uint q = sg_q0 + r;
                if (q < p.N_pad) {
                    const ulong q_base = (ulong)q * hd + (ulong)h * p.D;
                    const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                    O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
                }
            }
        }
        return;
    }

    const uint chunks = (p.D + 31) / 32;
    for (uint r = 0; r < 8; r++) {
        const uint q = sg_q0 + r;
        if (q >= p.N_pad) break;
        const ulong q_base = (ulong)q * hd + (ulong)h * p.D;
        const bool q_ok = (atom_mask[q] > 0.5f);
        const uint q_u = atom_uid[q];
        float q_reg[8];
        float acc[8];
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m_i = -INFINITY;
        float l_i = 0.0f;
        if (q_ok) {
            for (uint t = 0; t < 128; t++) {
                const int k = k_base_idx + int(t);
                if (k < 0 || k >= int(p.N_pad) || atom_mask[k] <= 0.5f || atom_uid[k] != q_u) continue;
                const ulong kv_base = (ulong)k * hd + (ulong)h * p.D;
                float partial = 0.0f;
                for (uint c = 0; c < chunks; c++) {
                    const uint d = lane + c * 32;
                    if (d < p.D) partial += q_reg[c] * K[kv_base + d];
                }
                const float score = simd_sum(partial) * p.scale
                    + bias[((ulong)q * 128 + t) * p.bias_stride + p.bias_off + h];
                if (score > m_i) {
                    const float a = (m_i == -INFINITY) ? 0.0f : exp(m_i - score);
                    l_i = l_i * a + 1.0f;
                    for (uint c = 0; c < chunks; c++) {
                        const uint d = lane + c * 32;
                        if (d < p.D) acc[c] = acc[c] * a + V[kv_base + d];
                    }
                    m_i = score;
                } else if (score > -INFINITY) {
                    const float prob = exp(score - m_i);
                    l_i += prob;
                    for (uint c = 0; c < chunks; c++) {
                        const uint d = lane + c * 32;
                        if (d < p.D) acc[c] += prob * V[kv_base + d];
                    }
                }
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
        }
    }
}

// Chai-1 8-head 8x8 Outer Product Mean: A, B [S, T, 64] -> O [T, T, 512]
// O[(i*T + j)*512 + h*64 + a*8 + b] = sum_s A[(s*T + i)*64 + h*8 + a] * B[(s*T + j)*64 + h*8 + b]
// 1 threadgroup (256 threads = 8 simdgroups, 1 per head) per (j, i) using simdgroup_float8x8 MMA.
struct ChaiOpmParams { uint S; uint T; };
kernel void chai_opm_8head(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *O [[buffer(2)]],
    constant ChaiOpmParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint j = tg.x;
    const uint i = tg.y;
    if (j >= p.T || i >= p.T) return;

    const uint h = tid >> 5;
    const uint lr = tid >> 4;
    const uint lc = tid & 15;

    threadgroup float As[16 * 68];
    threadgroup float Bs[16 * 68];

    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint s0 = 0; s0 < p.S; s0 += 16) {
        const uint s = s0 + lr;
        if (s < p.S) {
            const float4 av = *(device const float4 *)(A + ((ulong)s * p.T + i) * 64 + lc * 4);
            const float4 bv = *(device const float4 *)(B + ((ulong)s * p.T + j) * 64 + lc * 4);
            *(threadgroup float4 *)(As + lr * 68 + lc * 4) = av;
            *(threadgroup float4 *)(Bs + lr * 68 + lc * 4) = bv;
        } else {
            *(threadgroup float4 *)(As + lr * 68 + lc * 4) = float4(0.0f);
            *(threadgroup float4 *)(Bs + lr * 68 + lc * 4) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint ks = 0; ks < 16; ks += 8) {
            simdgroup_float8x8 a_m, b_m;
            simdgroup_load(a_m, As + ks * 68 + h * 8, 68, ulong2(0, 0), true);
            simdgroup_load(b_m, Bs + ks * 68 + h * 8, 68);
            simdgroup_multiply_accumulate(acc, a_m, b_m, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc, O + ((ulong)i * p.T + j) * 512 + h * 64, 8);
}

// Pair transpose: dst[j, i, c] = src[i, j, c]
struct ChaiPairTransParams { uint T; uint C; };
kernel void chai_pair_transpose(
    device const float *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant ChaiPairTransParams &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint j = gid.y;
    const uint i = gid.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    dst[((ulong)j * p.T + i) * p.C + c] = src[((ulong)i * p.T + j) * p.C + c];
}

// Add scalar constant in-place: X[i] += val
struct ChaiAddConstParams { uint n; float val; };
kernel void chai_add_const(
    device float *X [[buffer(0)]],
    constant ChaiAddConstParams &p [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < p.n) X[i] += p.val;
}

// Zero rows where mask[r] <= 0.5
struct ChaiMaskRowsParams { uint rows; uint dim; };
kernel void chai_mask_rows(
    device float *X [[buffer(0)]],
    device const float *mask [[buffer(1)]],
    constant ChaiMaskRowsParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.dim || r >= p.rows) return;
    if (mask[r] <= 0.5f) X[(ulong)r * p.dim + c] = 0.0f;
}

// ============================================================================
// AlphaFold 3 Clamped-Window Atom Cross-Attention Kernels
// ============================================================================
// In official AF3 (`features.py:1950-1967`), each 32-atom query subset w attends
// to 128 keys starting at k_base = clamp(w * 32 - 48, 0, max(0, N_real - 128)).

struct Af3AtomPairInitParams { uint N_pad; uint N_real; uint atom_z; };
kernel void af3_atom_pair_init(
    device const float *ref_pos [[buffer(0)]],
    device const float *atom_mask [[buffer(1)]],
    device const uint *atom_uid [[buffer(2)]],
    device const float *w_pos [[buffer(3)]],
    device const float *w_dist [[buffer(4)]],
    device const float *w_mask [[buffer(5)]],
    device float *P [[buffer(6)]],
    constant Af3AtomPairInitParams &p [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint q = gid.z;
    if (c >= p.atom_z || t >= 128 || q >= p.N_pad) return;

    const int k_w = int(q / 32);
    const int max_k0 = max(0, int(p.N_real) - 128);
    const int k_base = clamp(k_w * 32 - 48, 0, max_k0);
    const int k = k_base + int(t);
    float val = 0.0f;
    if (k >= 0 && k < int(p.N_pad) && atom_mask[q] > 0.5f && atom_mask[k] > 0.5f && atom_uid[q] == atom_uid[k]) {
        const float dx = ref_pos[(ulong)q * 3 + 0] - ref_pos[(ulong)k * 3 + 0];
        const float dy = ref_pos[(ulong)q * 3 + 1] - ref_pos[(ulong)k * 3 + 1];
        const float dz = ref_pos[(ulong)q * 3 + 2] - ref_pos[(ulong)k * 3 + 2];
        const float dn = 1.0f / (1.0f + dx * dx + dy * dy + dz * dz);
        const ulong wp = (ulong)c * 3;
        val = w_pos[wp + 0] * dx + w_pos[wp + 1] * dy + w_pos[wp + 2] * dz + w_dist[c] * dn + w_mask[c];
    }
    P[((ulong)q * 128 + t) * p.atom_z + c] = val;
}

struct Af3AtomPairAddParams { uint N_pad; uint N_real; uint T; uint atom_z; uint has_z; };
kernel void af3_atom_pair_add(
    device float *P [[buffer(0)]],
    device const float *c_q [[buffer(1)]],
    device const float *c_k [[buffer(2)]],
    device const float *z_p [[buffer(3)]],
    device const uint *atom_tok [[buffer(4)]],
    device const float *atom_mask [[buffer(5)]],
    constant Af3AtomPairAddParams &p [[buffer(6)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint q = gid.z;
    if (c >= p.atom_z || t >= 128 || q >= p.N_pad) return;

    const int k_w = int(q / 32);
    const int max_k0 = max(0, int(p.N_real) - 128);
    const int k_base = clamp(k_w * 32 - 48, 0, max_k0);
    const int k = k_base + int(t);
    float acc = c_q[(ulong)q * p.atom_z + c];
    if (k >= 0 && k < int(p.N_pad)) {
        acc += c_k[(ulong)k * p.atom_z + c];
        if (p.has_z != 0 && atom_mask[q] > 0.5f && atom_mask[k] > 0.5f) {
            const uint tq = atom_tok[q];
            const uint tk = atom_tok[k];
            acc += z_p[((ulong)tq * p.T + tk) * p.atom_z + c];
        }
    }
    P[((ulong)q * 128 + t) * p.atom_z + c] += acc;
}

struct Af3AtomWindowSdpaParams {
    uint N_pad;
    uint N_real;
    uint H;
    uint D;
    float scale;
    uint bias_stride;
    uint bias_off;
};
kernel void af3_atom_window_sdpa(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *G [[buffer(3)]],
    device const float *bias [[buffer(4)]],
    device const float *atom_mask [[buffer(5)]],
    device float *O [[buffer(6)]],
    constant Af3AtomWindowSdpaParams &p [[buffer(7)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint sg = tid >> 5;
    const uint lane = tid & 31;
    const uint sg_q0 = tg.x * 32 + sg * 8;
    const uint h = tg.y;
    if (h >= p.H || p.D == 0 || p.D > 32) return;

    const ulong hd = (ulong)p.H * p.D;
    const int max_k0 = max(0, int(p.N_real) - 128);
    const int k_base_idx = clamp(int(tg.x) * 32 - 48, 0, max_k0);

    constexpr uint LD = 36;
    threadgroup float Ks[32 * LD];
    threadgroup float Vs[32 * LD];
    threadgroup float Ss[32 * LD];
    threadgroup float *S_sg = Ss + sg * 8 * LD;
    const uint d_tiles = (p.D + 7) >> 3;

    for (uint r = 0; r < 8; r++) {
        const uint q = sg_q0 + r;
        S_sg[r * LD + lane] = (q < p.N_pad && lane < p.D) ? Q[(ulong)q * hd + (ulong)h * p.D + lane] : 0.0f;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 q_m[4];
    for (uint t = 0; t < d_tiles; t++) simdgroup_load(q_m[t], S_sg + t * 8, LD);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    float m_i[8];
    float l_i[8];
    float o_acc[8];
    UNROLL for (uint r = 0; r < 8; r++) {
        m_i[r] = -INFINITY;
        l_i[r] = 0.0f;
        o_acc[r] = 0.0f;
    }

    for (uint t0 = 0; t0 < 128; t0 += 32) {
        for (uint r = 0; r < 8; r++) {
            const uint kk = sg * 8 + r;
            const int k = k_base_idx + int(t0 + kk);
            const bool ok = (k >= 0 && k < int(p.N_pad) && atom_mask[k] > 0.5f);
            if (ok && lane < p.D) {
                const ulong kv_base = (ulong)k * hd + (ulong)h * p.D;
                Ks[kk * LD + lane] = K[kv_base + lane];
                Vs[kk * LD + lane] = V[kv_base + lane];
            } else {
                Ks[kk * LD + lane] = 0.0f;
                Vs[kk * LD + lane] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_m[4];
        UNROLL for (uint b = 0; b < 4; b++) s_m[b] = simdgroup_float8x8(0.0f);
        for (uint t = 0; t < d_tiles; t++) {
            UNROLL for (uint b = 0; b < 4; b++) {
                simdgroup_float8x8 k_m;
                simdgroup_load(k_m, Ks + (b * 8) * LD + t * 8, LD, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_m[b], q_m[t], k_m, s_m[b]);
            }
        }
        UNROLL for (uint b = 0; b < 4; b++) simdgroup_store(s_m[b], S_sg + b * 8, LD);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float alpha[8];
        const int k_lane = k_base_idx + int(t0 + lane);
        const bool k_ok = (k_lane >= 0 && k_lane < int(p.N_pad) && atom_mask[k_lane] > 0.5f);
        for (uint r = 0; r < 8; r++) {
            const uint q = sg_q0 + r;
            if (q < p.N_pad) {
                float s_val = -INFINITY;
                if (k_ok) {
                    s_val = S_sg[r * LD + lane] * p.scale
                        + bias[((ulong)q * 128 + (t0 + lane)) * p.bias_stride + p.bias_off + h];
                }
                const float row_max = simd_max(s_val);
                const float m_new = max(m_i[r], row_max);
                const float a = (m_i[r] == -INFINITY || m_new == -INFINITY) ? 0.0f : exp(m_i[r] - m_new);
                const float p_val = (k_ok && s_val > -INFINITY) ? exp(s_val - m_new) : 0.0f;
                l_i[r] = l_i[r] * a + simd_sum(p_val);
                m_i[r] = m_new;
                alpha[r] = a;
                S_sg[r * LD + lane] = p_val;
            } else {
                alpha[r] = 0.0f;
                S_sg[r * LD + lane] = 0.0f;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 pv[4];
        for (uint b = 0; b < d_tiles; b++) pv[b] = simdgroup_float8x8(0.0f);
        UNROLL for (uint t = 0; t < 4; t++) {
            simdgroup_float8x8 p_m;
            simdgroup_load(p_m, S_sg + t * 8, LD);
            for (uint b = 0; b < d_tiles; b++) {
                simdgroup_float8x8 v_m;
                simdgroup_load(v_m, Vs + (t * 8) * LD + b * 8, LD);
                simdgroup_multiply_accumulate(pv[b], p_m, v_m, pv[b]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint b = 0; b < d_tiles; b++) simdgroup_store(pv[b], S_sg + b * 8, LD);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint r = 0; r < 8; r++) {
            o_acc[r] = o_acc[r] * alpha[r] + S_sg[r * LD + lane];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane < p.D) {
        for (uint r = 0; r < 8; r++) {
            const uint q = sg_q0 + r;
            if (q < p.N_pad) {
                const ulong q_base = (ulong)q * hd + (ulong)h * p.D;
                const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
            }
        }
    }
}

// ============================================================================
// Ported from ztab: Tiled Metal FlashAttention-2 (BM=32, BN=32, 4 simdgroups)
//   - Hardware simdgroup_float8x8 QK^T & PV
//   - Register-only diag(alpha) O rescaling via simdgroup_multiply
//   - Full support for all 5 mask_mode values (0..4), GQA, and block-local windows
//   - Zero-NaN guard for completely masked tiles/rows
// ============================================================================

template <uint D, uint BN>
inline void sdpa_flash_zfold_impl(
    device const float *Q,
    device const float *K,
    device const float *V,
    device const uchar *mask_buf,
    device float *O,
    constant SdpaParams &p,
    threadgroup float *KV,
    threadgroup float *Ss,
    threadgroup float *alpha_mat,
    threadgroup float *O_tile,
    threadgroup float *row_m,
    threadgroup float *row_l,
    uint2 tg,
    uint tid,
    uint sg,
    uint lane
) {
    constexpr uint BM = 32;
    constexpr uint LD_KV = D + 4;
    constexpr uint D4 = D / 4;
    constexpr uint NT = D / 8;
    constexpr uint NJ = BN / 8;
    constexpr uint COLS_PER_LANE_S = BN / 4;

    const uint q0 = tg.x * BM;
    const uint hq = tg.y;
    if (q0 >= p.L || hq >= p.H_q) return;

    const uint hkv = hq / (p.H_q / p.H_kv);
    const ulong q_stride = (ulong)p.H_q * D;
    const ulong kv_stride = (ulong)p.H_kv * D;
    const ulong q_head_off = (ulong)hq * D;
    const ulong kv_head_off = (ulong)hkv * D;

    device const uint *seq_ids = (device const uint *)mask_buf;
    device const float *attn_bias = (device const float *)mask_buf;

    uint k_lo = 0u;
    uint k_hi = p.L;
    if (p.n_queries > 0u) {
        const uint q_last = min(p.L - 1u, q0 + BM - 1u);
        const int bs_lo = int((q0 / p.n_queries) * p.n_queries);
        const int bs_hi = int((q_last / p.n_queries) * p.n_queries);
        const int off_lo = int((p.n_keys - p.n_queries) / 2u);
        const int off_hi = int((p.n_queries + p.n_keys) / 2u);
        k_lo = uint(max(0, bs_lo - off_lo));
        k_hi = uint(min(int(p.L), bs_hi + off_hi));
    }

    threadgroup float *Ss_sg = Ss + sg * (8 * BN);
    threadgroup float *alpha_sg = alpha_mat + sg * 64;
    threadgroup float *Ot_sg = O_tile + sg * 64;

    for (uint idx = tid; idx < 4 * 64; idx += 128) {
        alpha_mat[idx] = 0.0f;
    }

    for (uint idx = tid; idx < BM * D4; idx += 128) {
        const uint r = idx / D4;
        const uint d4 = idx % D4;
        const uint gq = q0 + r;
        threadgroup float *dst = KV + r * LD_KV + d4 * 4;
        if (gq < p.L) {
            const float4 qv = *((device const float4 *)(Q + (ulong)gq * q_stride + q_head_off + d4 * 4));
            dst[0] = qv.x * p.scale;
            dst[1] = qv.y * p.scale;
            dst[2] = qv.z * p.scale;
            dst[3] = qv.w * p.scale;
        } else {
            dst[0] = 0.0f;
            dst[1] = 0.0f;
            dst[2] = 0.0f;
            dst[3] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 q_frag[NT];
    UNROLL for (uint kk = 0; kk < NT; kk++) {
        simdgroup_load(q_frag[kk], KV + (sg * 8) * LD_KV + kk * 8, LD_KV);
    }

    simdgroup_float8x8 o_frag[NT];
    UNROLL for (uint d = 0; d < NT; d++) {
        o_frag[d] = simdgroup_float8x8(0.0f);
    }

    if (lane < 8) {
        row_m[sg * 8 + lane] = -INFINITY;
        row_l[sg * 8 + lane] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint lr = lane >> 2;
    const uint lc = lane & 3u;
    const uint gq = q0 + sg * 8 + lr;
    const bool q_ok = (gq < p.L);
    const uint q_sid = (q_ok && (p.mask_mode == 2u || p.mask_mode == 3u)) ? seq_ids[gq] : 0u;
    uint rk_lo = k_lo;
    uint rk_hi = k_hi;
    if (p.n_queries > 0u && q_ok) {
        const int bs = int((gq / p.n_queries) * p.n_queries);
        const int off_lo = int((p.n_keys - p.n_queries) / 2u);
        const int off_hi = int((p.n_queries + p.n_keys) / 2u);
        rk_lo = uint(max(0, bs - off_lo));
        rk_hi = uint(min(int(p.L), bs + off_hi));
    }

    for (uint k0 = k_lo; k0 < k_hi; k0 += BN) {
        for (uint idx = tid; idx < BN * D4; idx += 128) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup float *dst = KV + r * LD_KV + d4 * 4;
            if (gk < k_hi) {
                const float4 kv = *((device const float4 *)(K + (ulong)gk * kv_stride + kv_head_off + d4 * 4));
                dst[0] = kv.x;
                dst[1] = kv.y;
                dst[2] = kv.z;
                dst[3] = kv.w;
            } else {
                dst[0] = 0.0f;
                dst[1] = 0.0f;
                dst[2] = 0.0f;
                dst[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint j = 0; j < NJ; j++) {
            simdgroup_float8x8 s_frag = simdgroup_float8x8(0.0f);
            UNROLL for (uint kk = 0; kk < NT; kk++) {
                simdgroup_float8x8 k_frag;
                simdgroup_load(k_frag, KV + (j * 8) * LD_KV + kk * 8, LD_KV, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_frag, q_frag[kk], k_frag, s_frag);
            }
            simdgroup_store(s_frag, Ss_sg + j * 8, BN);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float lmax = -INFINITY;
        float vals[COLS_PER_LANE_S];
        UNROLL for (uint t = 0; t < COLS_PER_LANE_S; t++) {
            const uint c = lc * COLS_PER_LANE_S + t;
            const uint gk = k0 + c;
            bool ok = q_ok && (gk >= rk_lo && gk < rk_hi);
            if (ok && p.mask_mode == 1u) ok = (mask_buf[(ulong)gq * p.L + gk] != 0);
            else if (ok && p.mask_mode == 2u) ok = (seq_ids[gk] == q_sid);
            else if (ok && p.mask_mode == 3u) ok = (seq_ids[gk] <= q_sid);
            float s = ok ? Ss_sg[lr * BN + c] : -INFINITY;
            if (ok && p.mask_mode == 4u) {
                s += attn_bias[((ulong)gq * p.L + gk) * p.H_q + hq];
            }
            vals[t] = s;
            lmax = max(lmax, s);
        }
        lmax = max(lmax, simd_shuffle_xor(lmax, 1));
        lmax = max(lmax, simd_shuffle_xor(lmax, 2));

        const float m_old = row_m[sg * 8 + lr];
        const float m_new = max(m_old, lmax);
        const bool valid = (m_new > -INFINITY);
        const float alpha = (valid && m_old > -INFINITY) ? exp(m_old - m_new) : 0.0f;

        simdgroup_barrier(mem_flags::mem_threadgroup);
        float lsum = 0.0f;
        UNROLL for (uint t = 0; t < COLS_PER_LANE_S; t++) {
            const uint c = lc * COLS_PER_LANE_S + t;
            const float w = (valid && vals[t] > -INFINITY) ? exp(vals[t] - m_new) : 0.0f;
            Ss_sg[lr * BN + c] = w;
            lsum += w;
        }
        lsum += simd_shuffle_xor(lsum, 1);
        lsum += simd_shuffle_xor(lsum, 2);

        if (lc == 0) {
            row_m[sg * 8 + lr] = m_new;
            row_l[sg * 8 + lr] = row_l[sg * 8 + lr] * alpha + lsum;
            if (k0 > k_lo) alpha_sg[lr * 8 + lr] = alpha;
        }

        if (k0 > k_lo) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 a_frag;
            simdgroup_load(a_frag, alpha_sg, 8);
            UNROLL for (uint d = 0; d < NT; d++) {
                simdgroup_float8x8 tmp;
                simdgroup_multiply(tmp, a_frag, o_frag[d]);
                o_frag[d] = tmp;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < BN * D4; idx += 128) {
            const uint r = idx / D4;
            const uint d4 = idx % D4;
            const uint gk = k0 + r;
            threadgroup float *dst = KV + r * LD_KV + d4 * 4;
            if (gk < k_hi) {
                const float4 vv = *((device const float4 *)(V + (ulong)gk * kv_stride + kv_head_off + d4 * 4));
                dst[0] = vv.x;
                dst[1] = vv.y;
                dst[2] = vv.z;
                dst[3] = vv.w;
            } else {
                dst[0] = 0.0f;
                dst[1] = 0.0f;
                dst[2] = 0.0f;
                dst[3] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint j = 0; j < NJ; j++) {
            simdgroup_float8x8 p_frag;
            simdgroup_load(p_frag, Ss_sg + j * 8, BN);
            UNROLL for (uint d = 0; d < NT; d++) {
                simdgroup_float8x8 v_frag;
                simdgroup_load(v_frag, KV + (j * 8) * LD_KV + d * 8, LD_KV);
                simdgroup_multiply_accumulate(o_frag[d], p_frag, v_frag, o_frag[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float inv_l = (q_ok && row_l[sg * 8 + lr] > 0.0f) ? (1.0f / row_l[sg * 8 + lr]) : 0.0f;
    device float *o_ptr = O + (ulong)gq * q_stride + q_head_off;
    UNROLL for (uint d = 0; d < NT; d++) {
        simdgroup_store(o_frag[d], Ot_sg, 8);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (q_ok) {
            const uint c0 = d * 8 + lc * 2;
            o_ptr[c0] = Ot_sg[lr * 8 + lc * 2] * inv_l;
            o_ptr[c0 + 1] = Ot_sg[lr * 8 + lc * 2 + 1] * inv_l;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#define DEFINE_SDPA_FLASH(NAME, DIM) \
kernel void NAME( \
    device const float *Q [[buffer(0)]], \
    device const float *K [[buffer(1)]], \
    device const float *V [[buffer(2)]], \
    device const uchar *mask_buf [[buffer(3)]], \
    device float *O [[buffer(4)]], \
    constant SdpaParams &p [[buffer(5)]], \
    uint2 tg [[threadgroup_position_in_grid]], \
    uint tid [[thread_index_in_threadgroup]], \
    uint sg [[simdgroup_index_in_threadgroup]], \
    uint lane [[thread_index_in_simdgroup]] \
) { \
    threadgroup float KV[32 * ((DIM) + 4)]; \
    threadgroup float Ss[4 * 8 * 32]; \
    threadgroup float alpha_mat[4 * 64], O_tile[4 * 64]; \
    threadgroup float rm[32], rl[32]; \
    sdpa_flash_zfold_impl<(DIM), 32>(Q, K, V, mask_buf, O, p, KV, Ss, alpha_mat, O_tile, rm, rl, tg, tid, sg, lane); \
}

DEFINE_SDPA_FLASH(sdpa_flash_d32, 32)
DEFINE_SDPA_FLASH(sdpa_flash_d64, 64)
DEFINE_SDPA_FLASH(sdpa_flash_d128, 128)

// ============================================================================
// Metal Conversion & Batched TriMul Layout Helpers (for Metal 4 MPP paths)
// ============================================================================

struct ConvNParams { uint n; };
struct DequantParams { uint N; uint K; uint n_groups; };
struct TriLayoutParams { uint T; uint C; uint c_off; uint c_chunk; };

kernel void metal_f32_to_bf16(
    device const float *X [[buffer(0)]],
    device bfloat *out [[buffer(1)]],
    constant ConvNParams &p [[buffer(2)]],
    uint tid [[thread_position_in_grid]]
) {
    if ((p.n & 3u) == 0u) {
        const uint n4 = p.n >> 2;
        if (tid < n4) {
            const float4 v = *((device const float4 *)X + tid);
            const uint base = tid << 2;
            out[base + 0] = bfloat(v.x);
            out[base + 1] = bfloat(v.y);
            out[base + 2] = bfloat(v.z);
            out[base + 3] = bfloat(v.w);
        }
        return;
    }
    if (tid < p.n) out[tid] = bfloat(X[tid]);
}

kernel void metal_dequant_q8_to_bf16(
    device const char *W [[buffer(0)]],
    device const float *scales [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant DequantParams &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if ((p.K & 3u) == 0u) {
        const uint k4 = p.K >> 2;
        const ulong total4 = (ulong)p.N * k4;
        if ((ulong)tid >= total4) return;
        const uint row = tid / k4;
        const uint ck4 = tid - row * k4;
        const uint grp = (p.n_groups > 1u) ? (ck4 >> 3) : 0u;
        const float sc = scales[(ulong)row * p.n_groups + grp];
        const char4 q = *((device const char4 *)(W + (ulong)tid * 4u));
        const ulong ob = (ulong)tid * 4u;
        out[ob + 0] = bfloat(float(q.x) * sc);
        out[ob + 1] = bfloat(float(q.y) * sc);
        out[ob + 2] = bfloat(float(q.z) * sc);
        out[ob + 3] = bfloat(float(q.w) * sc);
        return;
    }
    const ulong total = (ulong)p.N * p.K;
    if ((ulong)tid >= total) return;
    const uint row = tid / p.K;
    const uint col = tid - row * p.K;
    const uint grp = (p.n_groups > 1u) ? (col >> 5) : 0u;
    out[tid] = bfloat(float(W[tid]) * scales[(ulong)row * p.n_groups + grp]);
}

kernel void metal_dequant_q4_to_bf16(
    device const uchar *W [[buffer(0)]],
    device const half2 *scales [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant DequantParams &p [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if ((p.K & 7u) == 0u) {
        const uint k8 = p.K >> 3;
        const ulong total8 = (ulong)p.N * k8;
        if ((ulong)tid >= total8) return;
        const uint row = tid / k8;
        const uint ck8 = tid - row * k8;
        const uint grp = (p.n_groups > 1u) ? (ck8 >> 2) : 0u;
        const half2 sb = scales[(ulong)row * p.n_groups + grp];
        const float sc = float(sb.x);
        const float bz = float(sb.y);
        const uchar4 pk = *((device const uchar4 *)(W + (ulong)tid * 4u));
        const ulong ob = (ulong)tid * 8u;
        out[ob + 0] = bfloat(float(pk.x & 0x0Fu) * sc + bz);
        out[ob + 1] = bfloat(float(pk.x >> 4) * sc + bz);
        out[ob + 2] = bfloat(float(pk.y & 0x0Fu) * sc + bz);
        out[ob + 3] = bfloat(float(pk.y >> 4) * sc + bz);
        out[ob + 4] = bfloat(float(pk.z & 0x0Fu) * sc + bz);
        out[ob + 5] = bfloat(float(pk.z >> 4) * sc + bz);
        out[ob + 6] = bfloat(float(pk.w & 0x0Fu) * sc + bz);
        out[ob + 7] = bfloat(float(pk.w >> 4) * sc + bz);
        return;
    }
    const ulong total = (ulong)p.N * p.K;
    if ((ulong)tid >= total) return;
    const uint row = tid / p.K;
    const uint col = tid - row * p.K;
    const uint grp = (p.n_groups > 1u) ? (col >> 5) : 0u;
    const half2 sb = scales[(ulong)row * p.n_groups + grp];
    const uchar byte = W[tid >> 1];
    const uint nib = (tid & 1u) ? (byte >> 4) : (byte & 0x0Fu);
    out[tid] = bfloat(float(nib) * float(sb.x) + float(sb.y));
}

template <typename DST_T, bool PACKED>
inline void metal_tri_to_ch_impl(
    device const float *A,
    device const float *B,
    device DST_T *a_ch,
    device DST_T *b_ch,
    constant TriLayoutParams &p,
    threadgroup DST_T *tileA,
    threadgroup DST_T *tileB,
    uint2 tg,
    uint2 ltid
) {
    const uint tx = ltid.x;
    const uint ty = ltid.y;
    const uint r0 = tg.x * 32u;
    const uint c0 = tg.y * 32u;
    const uint total_p = p.T * p.T;
    const ulong plane = (ulong)total_p;
    const ulong stride = PACKED ? ((ulong)p.C * 2u) : (ulong)p.C;

    for (uint ky = 0u; ky < 32u; ky += 8u) {
        const uint p_idx = r0 + ty + ky;
        const uint lc = c0 + tx;
        DST_T va = DST_T(0.0f);
        DST_T vb = DST_T(0.0f);
        if (p_idx < total_p && lc < p.c_chunk) {
            const ulong base = (ulong)p_idx * stride + (p.c_off + lc);
            va = DST_T(A[base]);
            vb = PACKED ? DST_T(A[base + p.C]) : DST_T(B[base]);
        }
        tileA[(ty + ky) * 33u + tx] = va;
        tileB[(ty + ky) * 33u + tx] = vb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ky = 0u; ky < 32u; ky += 8u) {
        const uint lc = c0 + ty + ky;
        const uint p_idx = r0 + tx;
        if (p_idx < total_p && lc < p.c_chunk) {
            const ulong dst = (ulong)lc * plane + p_idx;
            a_ch[dst] = tileA[tx * 33u + (ty + ky)];
            b_ch[dst] = tileB[tx * 33u + (ty + ky)];
        }
    }
}

kernel void metal_tri_split_to_ch_bf16(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device bfloat *a_ch [[buffer(2)]],
    device bfloat *b_ch [[buffer(3)]],
    constant TriLayoutParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tileA[32 * 33];
    threadgroup bfloat tileB[32 * 33];
    metal_tri_to_ch_impl<bfloat, false>(A, B, a_ch, b_ch, p, tileA, tileB, tg, ltid);
}

kernel void metal_tri_packed_to_ch_bf16(
    device const float *AB [[buffer(0)]],
    device bfloat *a_ch [[buffer(1)]],
    device bfloat *b_ch [[buffer(2)]],
    constant TriLayoutParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tileA[32 * 33];
    threadgroup bfloat tileB[32 * 33];
    metal_tri_to_ch_impl<bfloat, true>(AB, AB, a_ch, b_ch, p, tileA, tileB, tg, ltid);
}

kernel void metal_tri_split_to_ch_f32(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *a_ch [[buffer(2)]],
    device float *b_ch [[buffer(3)]],
    constant TriLayoutParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    threadgroup float tileA[32 * 33];
    threadgroup float tileB[32 * 33];
    metal_tri_to_ch_impl<float, false>(A, B, a_ch, b_ch, p, tileA, tileB, tg, ltid);
}

kernel void metal_tri_packed_to_ch_f32(
    device const float *AB [[buffer(0)]],
    device float *a_ch [[buffer(1)]],
    device float *b_ch [[buffer(2)]],
    constant TriLayoutParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    threadgroup float tileA[32 * 33];
    threadgroup float tileB[32 * 33];
    metal_tri_to_ch_impl<float, true>(AB, AB, a_ch, b_ch, p, tileA, tileB, tg, ltid);
}

kernel void metal_tri_ch_f32_to_row(
    device const float *o_ch [[buffer(0)]],
    device float *O [[buffer(1)]],
    constant TriLayoutParams &p [[buffer(2)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    threadgroup float tile[32][33];
    const uint tx = ltid.x;
    const uint ty = ltid.y;
    const uint r0 = tg.x * 32u;
    const uint c0 = tg.y * 32u;
    const uint total_p = p.T * p.T;
    const ulong plane = (ulong)total_p;

    for (uint ky = 0u; ky < 32u; ky += 8u) {
        const uint lc = c0 + ty + ky;
        const uint p_idx = r0 + tx;
        tile[ty + ky][tx] = (p_idx < total_p && lc < p.c_chunk) ? o_ch[(ulong)lc * plane + p_idx] : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ky = 0u; ky < 32u; ky += 8u) {
        const uint p_idx = r0 + ty + ky;
        const uint lc = c0 + tx;
        if (p_idx < total_p && lc < p.c_chunk) {
            O[(ulong)p_idx * (ulong)p.C + (p.c_off + lc)] = tile[tx][ty + ky];
        }
    }
}

// ============================================================================
// End-to-End BF16 Pairformer Fused Kernels (Metal)
// ============================================================================

kernel void layer_norm_f32_to_bf16(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device bfloat *Y [[buffer(3)]],
    constant NormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float *xr = X + (ulong)row * p.dim;
    device bfloat *yr = Y + (ulong)row * p.dim;
    const bool has_w = (p.flags & 1) != 0;
    const bool has_b = (p.flags & 2) != 0;

    if (tg_size == 32 && p.dim <= 256) {
        float reg[8];
        const uint chunks = (p.dim + 31) >> 5;
        float sum = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            const float v = (i < p.dim) ? xr[i] : 0.0f;
            reg[c] = v;
            sum += v;
        }
        const float mean = simd_sum(sum) / float(p.dim);
        float vsum = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            if (i < p.dim) {
                const float d = reg[c] - mean;
                vsum += d * d;
            }
        }
        const float inv_std = rsqrt(simd_sum(vsum) / float(p.dim) + p.eps);
        for (uint c = 0; c < chunks; c++) {
            const uint i = tid + c * 32;
            if (i < p.dim) {
                float v = (reg[c] - mean) * inv_std;
                if (has_w) v *= W[i];
                if (has_b) v += B[i];
                yr[i] = bfloat(v);
            }
        }
        return;
    }

    threadgroup float sbuf_m[32];
    threadgroup float sbuf_v[32];
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) sum += xr[i];
    sum = simd_sum(sum);
    if (tid % 32 == 0) sbuf_m[tid / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float v = (tid < (tg_size + 31) / 32) ? sbuf_m[tid] : 0.0f;
        float tot = simd_sum(v);
        if (tid == 0) sbuf_m[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sbuf_m[0] / float(p.dim);

    float vsum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        float d = xr[i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (tid % 32 == 0) sbuf_v[tid / 32] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float v = (tid < (tg_size + 31) / 32) ? sbuf_v[tid] : 0.0f;
        float tot = simd_sum(v);
        if (tid == 0) sbuf_v[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt(sbuf_v[0] / float(p.dim) + p.eps);

    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = (xr[i] - mean) * inv_std;
        if (has_w) v *= W[i];
        if (has_b) v += B[i];
        yr[i] = bfloat(v);
    }
}

kernel void swiglu_split_bf16(
    device const bfloat *X [[buffer(0)]],
    device bfloat *O [[buffer(1)]],
    constant SplitParams &p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint j = gid.x, r = gid.y;
    if (r >= p.rows || j >= p.half_dim) return;
    const ulong base = (ulong)r * (2u * p.half_dim);
    O[(ulong)r * p.half_dim + j] = bfloat(silu_f(float(X[base + j])) * float(X[base + p.half_dim + j]));
}

struct TriPgParams {
    uint T;
    uint C;
    uint c_off;
    uint c_chunk;
    uint has_mask;
};

// Reads fused pg_bf16 [T*T, 4*C] (p=[0..2C], g=[2C..4C]) + optional pair_mask [T*T] f32,
// applies p * sigmoid(g) * mask, and writes transposed a_ch, b_ch [c_chunk, T*T] bfloat.
kernel void metal_tri_pg_sigmoid_to_ch_bf16(
    device const bfloat *PG [[buffer(0)]],
    device const float *pair_mask [[buffer(1)]],
    device bfloat *a_ch [[buffer(2)]],
    device bfloat *b_ch [[buffer(3)]],
    constant TriPgParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]]
) {
    threadgroup bfloat tileA[32 * 33];
    threadgroup bfloat tileB[32 * 33];
    const uint tx = ltid.x;
    const uint ty = ltid.y;
    const uint r0 = tg.x * 32u;
    const uint c0 = tg.y * 32u;
    const uint total_p = p.T * p.T;
    const ulong plane = (ulong)total_p;
    const ulong stride = (ulong)p.C * 4ul;

    for (uint ky = 0u; ky < 32u; ky += 8u) {
        const uint p_idx = r0 + ty + ky;
        const uint lc = c0 + tx;
        bfloat va = bfloat(0.0f);
        bfloat vb = bfloat(0.0f);
        if (p_idx < total_p && lc < p.c_chunk) {
            const float m = (p.has_mask != 0u) ? pair_mask[p_idx] : 1.0f;
            const ulong gc = (ulong)(p.c_off + lc);
            const ulong base = (ulong)p_idx * stride + gc;
            const float pa = float(PG[base]);
            const float pb = float(PG[base + p.C]);
            const float ga = float(PG[base + 2ul * p.C]);
            const float gb = float(PG[base + 3ul * p.C]);
            const float sa = 1.0f / (1.0f + exp(-ga));
            const float sb = 1.0f / (1.0f + exp(-gb));
            va = bfloat(pa * sa * m);
            vb = bfloat(pb * sb * m);
        }
        tileA[(ty + ky) * 33u + tx] = va;
        tileB[(ty + ky) * 33u + tx] = vb;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ky = 0u; ky < 32u; ky += 8u) {
        const uint lc = c0 + ty + ky;
        const uint p_idx = r0 + tx;
        if (p_idx < total_p && lc < p.c_chunk) {
            const ulong dst = (ulong)lc * plane + p_idx;
            a_ch[dst] = tileA[tx * 33u + (ty + ky)];
            b_ch[dst] = tileB[tx * 33u + (ty + ky)];
        }
    }
}

struct TriLnParams {
    uint T;
    uint C;
    float eps;
    uint flags;
};

// Transposes o_ch [C, T*T] float -> [T*T, C], applies LayerNorm(W, B, eps), writes bfloat.
// Requires C <= 128; processes 32 pair rows per 256-thread (8 simdgroup) threadgroup.
kernel void metal_tri_ch_ln_to_bf16(
    device const float *o_ch [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant TriLnParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[32 * 129];
    const uint total_p = p.T * p.T;
    const ulong plane = (ulong)total_p;
    const uint p0 = tg.x * 32u;
    const uint tx = ltid.x; // 0..31 -> pair row within block
    const uint ty = ltid.y; // 0..7  -> channel stride
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;

    // Coalesced read across tx (consecutive p_idx in o_ch)
    for (uint c = ty; c < p.C; c += 8u) {
        const uint p_idx = p0 + tx;
        const float v = (p_idx < total_p) ? o_ch[(ulong)c * plane + p_idx] : 0.0f;
        smem[tx * 129u + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 simdgroups x 4 rows = 32 rows; coalesced write across lane
    for (uint r = sg; r < 32u; r += 8u) {
        const uint p_idx = p0 + r;
        if (p_idx >= total_p) continue;
        float reg[4];
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint c = lane + k * 32u;
            const float v = (c < p.C) ? smem[r * 129u + c] : 0.0f;
            reg[k] = v;
            sum += v;
        }
        const float mean = simd_sum(sum) / float(p.C);
        float vsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint c = lane + k * 32u;
            if (c < p.C) {
                const float d = reg[k] - mean;
                vsum += d * d;
            }
        }
        const float inv_std = rsqrt(simd_sum(vsum) / float(p.C) + p.eps);
        device bfloat *dst = out + (ulong)p_idx * p.C;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint c = lane + k * 32u;
            if (c < p.C) {
                float v = (reg[k] - mean) * inv_std;
                if (has_w) v *= W[c];
                if (has_b) v += B[c];
                dst[c] = bfloat(v);
            }
        }
    }
}

// ============================================================================
kernel void sigmoid_mul_add_bf16(
    device float *dst [[buffer(0)]],
    device const bfloat *gate [[buffer(1)]],
    device const bfloat *val [[buffer(2)]],
    constant uint &n [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        const float g = float(gate[i]);
        const float s = 1.0f / (1.0f + exp(-g));
        dst[i] += s * float(val[i]);
    }
}

// ============================================================================
// Metal 4 v4 Fused Pair Bias & BF16-in TriMul Center LayerNorm
// ============================================================================

struct PairBiasBf16Params {
    uint T;
    uint C;
    uint H;
    uint stride;
    uint swap;
};

// Projects X_bf16[T, T, C] @ W_bf16[H, C]^T -> out_bf16[H, T, stride],
// pre-scaled by M_LOG2E_F, optionally transposed (swap=1), padded with -INFINITY in [T..stride).
// Supports H <= 16, C <= 256, C % 32 == 0.
// Grid: ((stride + 7) / 8, (T + 7) / 8, 1), TG: 256 threads.
kernel void metal_pair_bias_bf16(
    device const bfloat *X [[buffer(0)]],
    device const bfloat *W [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant PairBiasBf16Params &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]
) {
    const uint j0 = tg.x * 8u;
    const uint i0 = tg.y * 8u;
    if (i0 >= p.T || j0 >= p.stride) return;

    // Fast path for pure padding tiles (all j >= T)
    if (j0 >= p.T) {
        for (uint h = 0u; h < p.H; ++h) {
            const uint row = tid >> 3;
            const uint col = tid & 7u;
            if (row < 8u && i0 + row < p.T && j0 + col < p.stride) {
                out[((ulong)h * p.T + (i0 + row)) * p.stride + (j0 + col)] = bfloat(-INFINITY);
            }
        }
        return;
    }

    threadgroup bfloat Ws[16 * 256];
    const uint w_tot = p.H * p.C;
    for (uint idx = tid; idx < w_tot; idx += 256u) Ws[idx] = W[idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup bfloat tile[4 * 8 * 16]; // [4][8][16] bfloat
    const uint tx = tid & 7u;
    const uint g = tid >> 3; // 0..31
    const uint r0 = g >> 3;  // 0..3
    const uint r1 = r0 + 4u; // 4..7
    const uint m = g & 7u;   // 0..7
    const uint sr_base = (p.swap != 0u) ? j0 : i0;
    const uint sc_base = (p.swap != 0u) ? i0 : j0;
    const uint sr0 = sr_base + r0;
    const uint sr1 = sr_base + r1;
    const uint sc0 = sc_base + m;
    const uint sc1 = sc_base + m;
    const bool v0 = (sr0 < p.T && sc0 < p.T);
    const bool v1 = (sr1 < p.T && sc1 < p.T);
    const uint c4_per_lane = p.C >> 5; // C / 32 (4 when C=128)
    const uint c4_base = tx * c4_per_lane;
    device const bfloat4 *p0 = (device const bfloat4 *)(X + ((ulong)sr0 * p.T + sc0) * p.C) + c4_base;
    device const bfloat4 *p1 = (device const bfloat4 *)(X + ((ulong)sr1 * p.T + sc1) * p.C) + c4_base;

    for (uint hb = 0u; hb < p.H; hb += 4u) {
        const uint h_cnt = min(4u, p.H - hb);
        float4 acc0(0.0f);
        float4 acc1(0.0f);
        for (uint u = 0u; u < c4_per_lane; ++u) {
            const float4 x0 = v0 ? float4(p0[u]) : float4(0.0f);
            const float4 x1 = v1 ? float4(p1[u]) : float4(0.0f);
            const uint c0 = (c4_base + u) * 4u;
            #pragma clang loop unroll(full)
            for (uint lh = 0u; lh < 4u; ++lh) {
                if (lh < h_cnt) {
                    const uint woff = (hb + lh) * p.C + c0;
                    const float4 wv = float4(float(Ws[woff]), float(Ws[woff + 1u]), float(Ws[woff + 2u]), float(Ws[woff + 3u]));
                    acc0[lh] += dot(x0, wv);
                    acc1[lh] += dot(x1, wv);
                }
            }
        }
        acc0 += simd_shuffle_xor(acc0, (ushort)4);
        acc0 += simd_shuffle_xor(acc0, (ushort)2);
        acc0 += simd_shuffle_xor(acc0, (ushort)1);
        acc1 += simd_shuffle_xor(acc1, (ushort)4);
        acc1 += simd_shuffle_xor(acc1, (ushort)2);
        acc1 += simd_shuffle_xor(acc1, (ushort)1);
        if (tx == 0u || tx == 4u) {
            const uint r = (tx == 0u) ? r0 : r1;
            const float4 v = (tx == 0u) ? acc0 : acc1;
            const uint row_i = (p.swap != 0u) ? m : r;
            const uint col_j = (p.swap != 0u) ? r : m;
            const bool vj = (j0 + col_j) < p.T;
            #pragma clang loop unroll(full)
            for (uint lh = 0u; lh < 4u; ++lh) {
                if (lh < h_cnt) {
                    tile[(lh * 8u + row_i) * 16u + col_j] = vj ? bfloat(v[lh] * M_LOG2E_F) : bfloat(-INFINITY);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < h_cnt * 8u) {
            const uint lh = tid >> 3;
            const uint row_i = tid & 7u;
            const uint gi = i0 + row_i;
            if (gi < p.T) {
                device bfloat *dst = out + ((ulong)(hb + lh) * p.T + gi) * p.stride + j0;
                threadgroup const bfloat *src = tile + (lh * 8u + row_i) * 16u;
                *(device bfloat4 *)(dst + 0u) = *(threadgroup const bfloat4 *)(src + 0u);
                *(device bfloat4 *)(dst + 4u) = *(threadgroup const bfloat4 *)(src + 4u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Same as metal_tri_ch_ln_to_bf16, but reads bfloat o_ch [C, T*T] (halves DRAM read bandwidth).
kernel void metal_tri_ch_bf16_ln_to_bf16(
    device const bfloat *o_ch [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant TriLnParams &p [[buffer(4)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float smem[32 * 129];
    const uint total_p = p.T * p.T;
    const ulong plane = (ulong)total_p;
    const uint p0 = tg.x * 32u;
    const uint tx = ltid.x;
    const uint ty = ltid.y;
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;

    for (uint c = ty; c < p.C; c += 8u) {
        const uint p_idx = p0 + tx;
        const float v = (p_idx < total_p) ? float(o_ch[(ulong)c * plane + p_idx]) : 0.0f;
        smem[tx * 129u + c] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg; r < 32u; r += 8u) {
        const uint p_idx = p0 + r;
        if (p_idx >= total_p) continue;
        float reg[4];
        float sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint c = lane + k * 32u;
            const float v = (c < p.C) ? smem[r * 129u + c] : 0.0f;
            reg[k] = v;
            sum += v;
        }
        const float mean = simd_sum(sum) / float(p.C);
        float vsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint c = lane + k * 32u;
            if (c < p.C) {
                const float d = reg[k] - mean;
                vsum += d * d;
            }
        }
        const float inv_std = rsqrt(simd_sum(vsum) / float(p.C) + p.eps);
        device bfloat *dst = out + (ulong)p_idx * p.C;
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 4u; ++k) {
            const uint c = lane + k * 32u;
            if (c < p.C) {
                float v = (reg[k] - mean) * inv_std;
                if (has_w) v *= W[c];
                if (has_b) v += B[c];
                dst[c] = bfloat(v);
            }
        }
    }
}

// ============================================================================
// Metal 4 v5: FP16 residual conversion, LayerNorm f16->bf16,
//             Fused Diffusion AdaLN / Gate Split, and GPU Confidence Reduction
// ============================================================================

kernel void metal_f32_to_f16(
    device const float *src [[buffer(0)]],
    device half *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint base = i * 4u;
    if (base + 3u < n) {
        const float4 v = *(device const float4 *)(src + base);
        *(device half4 *)(dst + base) = half4(clamp(v, float4(-65504.0f), float4(65504.0f)));
    } else {
        for (uint k = 0u; k < 4u && base + k < n; ++k) {
            dst[base + k] = half(clamp(src[base + k], -65504.0f, 65504.0f));
        }
    }
}

kernel void metal_f16_to_f32(
    device const half *src [[buffer(0)]],
    device float *dst [[buffer(1)]],
    constant uint &n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    const uint base = i * 4u;
    if (base + 3u < n) {
        *(device float4 *)(dst + base) = float4(*(device const half4 *)(src + base));
    } else {
        for (uint k = 0u; k < 4u && base + k < n; ++k) {
            dst[base + k] = float(src[base + k]);
        }
    }
}

kernel void layer_norm_f16_to_bf16(
    device const half *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *B [[buffer(2)]],
    device bfloat *Y [[buffer(3)]],
    constant NormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const half *xr = X + (ulong)row * p.dim;
    device bfloat *yr = Y + (ulong)row * p.dim;
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;

    if (tg_size == 32u && p.dim <= 256u) {
        float reg[8];
        const uint chunks = (p.dim + 31u) >> 5;
        float sum = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            const uint i = tid + c * 32u;
            const float v = (i < p.dim) ? float(xr[i]) : 0.0f;
            reg[c] = v;
            sum += v;
        }
        const float mean = simd_sum(sum) / float(p.dim);
        float vsum = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            const uint i = tid + c * 32u;
            if (i < p.dim) {
                const float d = reg[c] - mean;
                vsum += d * d;
            }
        }
        const float inv_std = rsqrt(simd_sum(vsum) / float(p.dim) + p.eps);
        for (uint c = 0u; c < chunks; ++c) {
            const uint i = tid + c * 32u;
            if (i < p.dim) {
                float v = (reg[c] - mean) * inv_std;
                if (has_w) v *= W[i];
                if (has_b) v += B[i];
                yr[i] = bfloat(v);
            }
        }
        return;
    }

    threadgroup float sbuf_m[32];
    threadgroup float sbuf_v[32];
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) sum += float(xr[i]);
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) sbuf_m[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float v = (tid < (tg_size + 31u) / 32u) ? sbuf_m[tid] : 0.0f;
        const float tot = simd_sum(v);
        if (tid == 0u) sbuf_m[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sbuf_m[0] / float(p.dim);

    float vsum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        const float d = float(xr[i]) - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if ((tid & 31u) == 0u) sbuf_v[tid >> 5] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float v = (tid < (tg_size + 31u) / 32u) ? sbuf_v[tid] : 0.0f;
        const float tot = simd_sum(v);
        if (tid == 0u) sbuf_v[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt(sbuf_v[0] / float(p.dim) + p.eps);

    for (uint i = tid; i < p.dim; i += tg_size) {
        float v = (float(xr[i]) - mean) * inv_std;
        if (has_w) v *= W[i];
        if (has_b) v += B[i];
        yr[i] = bfloat(v);
    }
}

struct AdalnApplyParams {
    uint rows;
    uint dim;
    float eps;
};

// out[r, c] = bfloat(LN(A[r, :])[c] * sigmoid(SB[r, c]) + SB[r, dim + c])
kernel void metal_adaln_apply_bf16(
    device const float *A [[buffer(0)]],
    device const float *SB [[buffer(1)]],
    device bfloat *out [[buffer(2)]],
    constant AdalnApplyParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float *ar = A + (ulong)row * p.dim;
    device const float *sr = SB + (ulong)row * (2ul * p.dim);
    device const float *br = sr + p.dim;
    device bfloat *yr = out + (ulong)row * p.dim;

    if (tg_size == 32u && p.dim <= 256u) {
        float reg[8];
        const uint chunks = (p.dim + 31u) >> 5;
        float sum = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            const uint i = tid + c * 32u;
            const float v = (i < p.dim) ? ar[i] : 0.0f;
            reg[c] = v;
            sum += v;
        }
        const float mean = simd_sum(sum) / float(p.dim);
        float vsum = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            const uint i = tid + c * 32u;
            if (i < p.dim) {
                const float d = reg[c] - mean;
                vsum += d * d;
            }
        }
        const float inv_std = rsqrt(simd_sum(vsum) / float(p.dim) + p.eps);
        for (uint c = 0u; c < chunks; ++c) {
            const uint i = tid + c * 32u;
            if (i < p.dim) {
                const float xn = (reg[c] - mean) * inv_std;
                const float sc = 1.0f / (1.0f + exp(-sr[i]));
                yr[i] = bfloat(xn * sc + br[i]);
            }
        }
        return;
    }

    threadgroup float sbuf_m[32];
    threadgroup float sbuf_v[32];
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) sum += ar[i];
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) sbuf_m[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float v = (tid < (tg_size + 31u) / 32u) ? sbuf_m[tid] : 0.0f;
        const float tot = simd_sum(v);
        if (tid == 0u) sbuf_m[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sbuf_m[0] / float(p.dim);

    float vsum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        const float d = ar[i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if ((tid & 31u) == 0u) sbuf_v[tid >> 5] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float v = (tid < (tg_size + 31u) / 32u) ? sbuf_v[tid] : 0.0f;
        const float tot = simd_sum(v);
        if (tid == 0u) sbuf_v[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt(sbuf_v[0] / float(p.dim) + p.eps);

    for (uint i = tid; i < p.dim; i += tg_size) {
        const float xn = (ar[i] - mean) * inv_std;
        const float sc = 1.0f / (1.0f + exp(-sr[i]));
        yr[i] = bfloat(xn * sc + br[i]);
    }
}

// out[r, c] = bfloat(LN(A[r, :])[c] * scale_sig[r, c] + bias[r, c])
kernel void metal_adaln_presig_bf16(
    device const float *A [[buffer(0)]],
    device const float *scale_sig [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device bfloat *out [[buffer(3)]],
    constant AdalnApplyParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    device const float *ar = A + (ulong)row * p.dim;
    device const float *sr = scale_sig + (ulong)row * p.dim;
    device const float *br = bias + (ulong)row * p.dim;
    device bfloat *yr = out + (ulong)row * p.dim;

    if (tg_size == 32u && p.dim <= 256u) {
        float reg[8];
        const uint chunks = (p.dim + 31u) >> 5;
        float sum = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            const uint i = tid + c * 32u;
            const float v = (i < p.dim) ? ar[i] : 0.0f;
            reg[c] = v;
            sum += v;
        }
        const float mean = simd_sum(sum) / float(p.dim);
        float vsum = 0.0f;
        for (uint c = 0u; c < chunks; ++c) {
            const uint i = tid + c * 32u;
            if (i < p.dim) {
                const float d = reg[c] - mean;
                vsum += d * d;
            }
        }
        const float inv_std = rsqrt(simd_sum(vsum) / float(p.dim) + p.eps);
        for (uint c = 0u; c < chunks; ++c) {
            const uint i = tid + c * 32u;
            if (i < p.dim) {
                const float xn = (reg[c] - mean) * inv_std;
                yr[i] = bfloat(xn * sr[i] + br[i]);
            }
        }
        return;
    }

    threadgroup float sbuf_m[32];
    threadgroup float sbuf_v[32];
    float sum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) sum += ar[i];
    sum = simd_sum(sum);
    if ((tid & 31u) == 0u) sbuf_m[tid >> 5] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float v = (tid < (tg_size + 31u) / 32u) ? sbuf_m[tid] : 0.0f;
        const float tot = simd_sum(v);
        if (tid == 0u) sbuf_m[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sbuf_m[0] / float(p.dim);

    float vsum = 0.0f;
    for (uint i = tid; i < p.dim; i += tg_size) {
        const float d = ar[i] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if ((tid & 31u) == 0u) sbuf_v[tid >> 5] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32u) {
        const float v = (tid < (tg_size + 31u) / 32u) ? sbuf_v[tid] : 0.0f;
        const float tot = simd_sum(v);
        if (tid == 0u) sbuf_v[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = rsqrt(sbuf_v[0] / float(p.dim) + p.eps);

    for (uint i = tid; i < p.dim; i += tg_size) {
        const float xn = (ar[i] - mean) * inv_std;
        yr[i] = bfloat(xn * sr[i] + br[i]);
    }
}

struct BiasSigSplitParams {
    uint T;
    uint n_blocks;
    uint dim;
};

// Reads in[T, n_blocks * dim] bfloat, adds bias[n_blocks * dim] float, applies sigmoid,
// writes out[n_blocks, T, dim] float.
kernel void metal_bias_sigmoid_split(
    device const bfloat *in [[buffer(0)]],
    device const float *bias [[buffer(1)]],
    device float *out [[buffer(2)]],
    constant BiasSigSplitParams &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    const uint b = gid.z;
    if (c >= p.dim || t >= p.T || b >= p.n_blocks) return;
    const ulong col = (ulong)b * p.dim + c;
    const float v = float(in[(ulong)t * ((ulong)p.n_blocks * p.dim) + col]) + bias[col];
    out[((ulong)b * p.T + t) * p.dim + c] = 1.0f / (1.0f + exp(-v));
}

struct ConfPairReduceParams {
    uint T;
    float d0;
};

// 1 simdgroup (32 threads) per pair p in 0..T*T-1.
// Computes exact softmax expectations for pTM/ipTM (pae), gPDE (pde), and contact prob (pdist[0..20]).
kernel void boltz2_conf_pair_reduce(
    device const float *pae_in [[buffer(0)]],
    device const float *pae_ex [[buffer(1)]],
    device const float *pde_in [[buffer(2)]],
    device const float *pde_ex [[buffer(3)]],
    device const float *pdist [[buffer(4)]],
    device const uint *asym_id [[buffer(5)]],
    device float *tm_out [[buffer(6)]],
    device float *pde_out [[buffer(7)]],
    device float *probc_out [[buffer(8)]],
    constant ConfPairReduceParams &p [[buffer(9)]],
    uint p_idx [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint TT = p.T * p.T;
    if (p_idx >= TT) return;
    const uint i = p_idx / p.T;
    const uint j = p_idx - i * p.T;
    const bool same = (asym_id[i] == asym_id[j]);
    const ulong off = (ulong)p_idx * 64ul;
    const uint b0 = lane;
    const uint b1 = lane + 32u;

    // 1. PAE -> tm_out[p_idx]
    {
        device const float *row = (same ? pae_in : pae_ex) + off;
        const float x0 = row[b0];
        const float x1 = row[b1];
        const float mx = simd_max(max(x0, x1));
        const float e0 = exp(x0 - mx);
        const float e1 = exp(x1 - mx);
        const float sum_e = simd_sum(e0 + e1);
        const float e_val0 = (0.5f + float(b0)) * 0.5f;
        const float e_val1 = (0.5f + float(b1)) * 0.5f;
        const float w0 = 1.0f / (1.0f + (e_val0 / p.d0) * (e_val0 / p.d0));
        const float w1 = 1.0f / (1.0f + (e_val1 / p.d0) * (e_val1 / p.d0));
        const float num = simd_sum(e0 * w0 + e1 * w1);
        if (lane == 0u) tm_out[p_idx] = (sum_e > 0.0f) ? (num / sum_e) : 0.0f;
    }

    // 2. PDE -> pde_out[p_idx] (expected value in [0, 32])
    {
        device const float *row = (same ? pde_in : pde_ex) + off;
        const float x0 = row[b0];
        const float x1 = row[b1];
        const float mx = simd_max(max(x0, x1));
        const float e0 = exp(x0 - mx);
        const float e1 = exp(x1 - mx);
        const float sum_e = simd_sum(e0 + e1);
        const float w0 = (0.5f + float(b0)) * (32.0f / 64.0f);
        const float w1 = (0.5f + float(b1)) * (32.0f / 64.0f);
        const float num = simd_sum(e0 * w0 + e1 * w1);
        if (lane == 0u) pde_out[p_idx] = (sum_e > 0.0f) ? (num / sum_e) : 0.0f;
    }

    // 3. Distogram contact prob (first 20 bins) -> probc_out[p_idx]
    {
        device const float *row = pdist + off;
        const float x0 = row[b0];
        const float x1 = row[b1];
        const float mx = simd_max(max(x0, x1));
        const float e0 = exp(x0 - mx);
        const float e1 = exp(x1 - mx);
        const float sum_e = simd_sum(e0 + e1);
        const float num = simd_sum((b0 < 20u) ? e0 : 0.0f);
        if (lane == 0u) probc_out[p_idx] = (sum_e > 0.0f) ? (num / sum_e) : 0.0f;
    }
}

// ============================================================================
// LoRA Fine-Tuning FP32 Forward/Backward Kernels (O(H*L) LSE attention,
// zero-atomics deterministic backward, IEEE FP32).
// ============================================================================

struct SdpaTrainParams {
    uint L, H, D;
    uint n_queries, n_keys;
    float scale;
};

struct RmsNormBwdParams {
    uint rows, dim;
    float eps;
    uint flags; // bit 0: eps_outside_sqrt, bit 1: dx_accum
};

struct ModBwdParams {
    uint rows, dim;
    float eps;
    uint scale_off;
    uint dx_accum;
};

struct ScatterRangeParams {
    uint n_tokens, dim;
};

inline void train_win_bounds(uint li, uint L, uint n_queries, uint n_keys, thread uint &lo, thread uint &hi) {
    if (n_queries == 0u) {
        lo = 0u;
        hi = L;
        return;
    }
    const int nq = int(n_queries);
    const int nk = int(n_keys);
    const int block_start = (int(li) / nq) * nq;
    const int off_lo = (nk - nq) / 2;
    const int off_hi = (nq + nk) / 2;
    lo = uint(max(0, block_start - off_lo));
    hi = uint(min(int(L), block_start + off_hi));
}

kernel void sdpa_train_fwd(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device float *O [[buffer(3)]],
    device float *lse [[buffer(4)]],
    constant SdpaTrainParams &p [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint qi = tg.x;
    const uint hi = tg.y;
    if (qi >= p.L || hi >= p.H) return;
    uint lo, hi_b;
    train_win_bounds(qi, p.L, p.n_queries, p.n_keys, lo, hi_b);

    const ulong q_off = ((ulong)qi * p.H + hi) * p.D;
    device const float *q_ptr = Q + q_off;

    // 1-pass online softmax (supports D <= 256 in registers, 8 floats/lane max)
    float q_reg[8];
    float o_acc[8];
    uint c = 0u;
    for (uint d = lane; d < p.D; d += 32u, c++) {
        q_reg[c] = q_ptr[d];
        o_acc[c] = 0.0f;
    }

    float m_max = -INFINITY;
    float s_sum = 0.0f;
    for (uint kj = lo; kj < hi_b; kj++) {
        const ulong kv_off = ((ulong)kj * p.H + hi) * p.D;
        float dot = 0.0f;
        uint ci = 0u;
        for (uint d = lane; d < p.D; d += 32u, ci++) {
            dot += q_reg[ci] * K[kv_off + d];
        }
        const float score = simd_sum(dot) * p.scale;
        const float m_new = max(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : exp(m_max - m_new);
        const float p_v = exp(score - m_new);
        s_sum = s_sum * alpha + p_v;
        m_max = m_new;
        ci = 0u;
        for (uint d = lane; d < p.D; d += 32u, ci++) {
            o_acc[ci] = o_acc[ci] * alpha + p_v * V[kv_off + d];
        }
    }
    const float inv_s = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
    device float *o_ptr = O + q_off;
    uint ci = 0u;
    for (uint d = lane; d < p.D; d += 32u, ci++) {
        o_ptr[d] = o_acc[ci] * inv_s;
    }
    if (lane == 0u) {
        lse[(ulong)hi * p.L + qi] = (s_sum > 0.0f) ? (m_max + log(s_sum)) : -INFINITY;
    }
}

kernel void sdpa_train_bwd_q(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *O [[buffer(3)]],
    device const float *dO [[buffer(4)]],
    device const float *lse [[buffer(5)]],
    device float *dQ [[buffer(6)]],
    device float *delta [[buffer(7)]],
    constant SdpaTrainParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint qi = tg.x;
    const uint hi = tg.y;
    if (qi >= p.L || hi >= p.H) return;
    uint lo, hi_b;
    train_win_bounds(qi, p.L, p.n_queries, p.n_keys, lo, hi_b);

    const ulong q_off = ((ulong)qi * p.H + hi) * p.D;
    float q_reg[8], do_reg[8], dq_acc[8];
    float d_dot = 0.0f;
    uint c = 0u;
    for (uint d = lane; d < p.D; d += 32u, c++) {
        q_reg[c] = Q[q_off + d];
        const float dov = dO[q_off + d];
        do_reg[c] = dov;
        dq_acc[c] = 0.0f;
        d_dot += dov * O[q_off + d];
    }
    const float del = simd_sum(d_dot);
    if (lane == 0u) delta[(ulong)hi * p.L + qi] = del;
    const float lse_q = lse[(ulong)hi * p.L + qi];

    for (uint kj = lo; kj < hi_b; kj++) {
        const ulong kv_off = ((ulong)kj * p.H + hi) * p.D;
        float qk = 0.0f;
        float dp = 0.0f;
        uint ci = 0u;
        for (uint d = lane; d < p.D; d += 32u, ci++) {
            qk += q_reg[ci] * K[kv_off + d];
            dp += do_reg[ci] * V[kv_off + d];
        }
        const float score = simd_sum(qk) * p.scale;
        const float dp_s = simd_sum(dp);
        const float p_ij = exp(score - lse_q);
        const float ds = p.scale * p_ij * (dp_s - del);
        ci = 0u;
        for (uint d = lane; d < p.D; d += 32u, ci++) {
            dq_acc[ci] += ds * K[kv_off + d];
        }
    }
    uint ci = 0u;
    for (uint d = lane; d < p.D; d += 32u, ci++) {
        dQ[q_off + d] = dq_acc[ci];
    }
}

kernel void sdpa_train_bwd_kv(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *dO [[buffer(3)]],
    device const float *lse [[buffer(4)]],
    device const float *delta [[buffer(5)]],
    device float *dK [[buffer(6)]],
    device float *dV [[buffer(7)]],
    constant SdpaTrainParams &p [[buffer(8)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint kj = tg.x;
    const uint hi = tg.y;
    if (kj >= p.L || hi >= p.H) return;

    uint q_lo = 0u;
    uint q_hi = p.L;
    if (p.n_queries > 0u) {
        const int nq = int(p.n_queries);
        const int nk = int(p.n_keys);
        const int off_lo = (nk - nq) / 2;
        const int off_hi = (nq + nk) / 2;
        q_lo = uint(max(0, int(kj) - off_hi));
        q_hi = uint(min(int(p.L), int(kj) + off_lo + nq));
    }

    const ulong kv_off = ((ulong)kj * p.H + hi) * p.D;
    float k_reg[8], v_reg[8], dk_acc[8], dv_acc[8];
    uint c = 0u;
    for (uint d = lane; d < p.D; d += 32u, c++) {
        k_reg[c] = K[kv_off + d];
        v_reg[c] = V[kv_off + d];
        dk_acc[c] = 0.0f;
        dv_acc[c] = 0.0f;
    }

    for (uint qi = q_lo; qi < q_hi; qi++) {
        if (p.n_queries > 0u) {
            uint wlo, whi;
            train_win_bounds(qi, p.L, p.n_queries, p.n_keys, wlo, whi);
            if (kj < wlo || kj >= whi) continue;
        }
        const ulong q_off = ((ulong)qi * p.H + hi) * p.D;
        float qk = 0.0f;
        float dp = 0.0f;
        uint ci = 0u;
        for (uint d = lane; d < p.D; d += 32u, ci++) {
            qk += Q[q_off + d] * k_reg[ci];
            dp += dO[q_off + d] * v_reg[ci];
        }
        const float score = simd_sum(qk) * p.scale;
        const float dp_s = simd_sum(dp);
        const float lse_q = lse[(ulong)hi * p.L + qi];
        const float del_q = delta[(ulong)hi * p.L + qi];
        const float p_ij = exp(score - lse_q);
        const float ds = p.scale * p_ij * (dp_s - del_q);
        ci = 0u;
        for (uint d = lane; d < p.D; d += 32u, ci++) {
            dk_acc[ci] += ds * Q[q_off + d];
            dv_acc[ci] += p_ij * dO[q_off + d];
        }
    }
    uint ci = 0u;
    for (uint d = lane; d < p.D; d += 32u, ci++) {
        dK[kv_off + d] = dk_acc[ci];
        dV[kv_off + d] = dv_acc[ci];
    }
}

kernel void rms_norm_bwd_dx(
    device const float *X [[buffer(0)]],
    device const float *W [[buffer(1)]],
    device const float *dY [[buffer(2)]],
    device float *dX [[buffer(3)]],
    constant RmsNormBwdParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    if (row >= p.rows) return;
    const ulong off = (ulong)row * p.dim;
    const bool eps_out = (p.flags & 1u) != 0u;
    const bool accum = (p.flags & 2u) != 0u;
    float sq = 0.0f;
    float dot = 0.0f;
    for (uint j = lane; j < p.dim; j += 32u) {
        const float xv = X[off + j];
        sq += xv * xv;
        dot += dY[off + j] * W[j] * xv;
    }
    sq = simd_sum(sq);
    dot = simd_sum(dot);
    const float inv_d = 1.0f / float(p.dim);
    const float ms = sq * inv_d;
    const float rms_raw = sqrt(ms);
    const float denom = eps_out ? (rms_raw + p.eps) : sqrt(ms + p.eps);
    const float inv_r = 1.0f / denom;
    const float coef = eps_out
        ? ((rms_raw > 0.0f) ? (dot * inv_d * inv_r / (denom * rms_raw)) : 0.0f)
        : (dot * inv_d * inv_r * inv_r * inv_r);
    for (uint j = lane; j < p.dim; j += 32u) {
        const float gv = dY[off + j] * W[j] * inv_r - X[off + j] * coef;
        dX[off + j] = accum ? (dX[off + j] + gv) : gv;
    }
}

kernel void rope_nd_bwd(
    device float *dX [[buffer(0)]],
    device const float *cos_tab [[buffer(1)]],
    device const float *sin_tab [[buffer(2)]],
    constant RopeNDParams &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint half_d = p.D >> 1;
    const uint pair = gid.x;
    const uint hi = gid.y;
    const uint li = gid.z;
    if (pair >= half_d || hi >= p.H || li >= p.L) return;
    const ulong off = ((ulong)li * p.H + hi) * p.D + pair * 2u;
    const float dy0 = dX[off];
    const float dy1 = dX[off + 1u];
    const float c = cos_tab[(ulong)li * half_d + pair];
    const float s = sin_tab[(ulong)li * half_d + pair];
    dX[off] = dy0 * c + dy1 * s;
    dX[off + 1u] = -dy0 * s + dy1 * c;
}

kernel void pack_dqkv(
    device const float *dQ [[buffer(0)]],
    device const float *dK [[buffer(1)]],
    device const float *dV [[buffer(2)]],
    device float *dQKV [[buffer(3)]],
    constant SplitQkvParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint li = gid.y;
    if (c >= p.C || li >= p.L) return;
    const ulong src = (ulong)li * p.C + c;
    const ulong dst = (ulong)li * (3u * p.C) + c;
    dQKV[dst] = dQ[src];
    dQKV[dst + p.C] = dK[src];
    dQKV[dst + 2u * p.C] = dV[src];
}

kernel void silu_mul_bwd(
    device const float *u [[buffer(0)]],
    device const float *v [[buffer(1)]],
    device const float *dz [[buffer(2)]],
    device float *du [[buffer(3)]],
    device float *dv [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    const float xv = u[i];
    const float s = 1.0f / (1.0f + exp(-xv));
    const float dzv = dz[i];
    dv[i] = dzv * (xv * s);
    du[i] = dzv * v[i] * s * (1.0f + xv * (1.0f - s));
}

kernel void gated_add_bwd_mul(
    device const float *dy [[buffer(0)]],
    device const float *mod6 [[buffer(1)]],
    device float *dproj [[buffer(2)]],
    constant GateParams &p [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.dim || r >= p.rows) return;
    const ulong idx = (ulong)r * p.dim + c;
    dproj[idx] = dy[idx] * mod6[p.gate_off + c];
}

kernel void modulate_ln_bwd_dx(
    device const float *X [[buffer(0)]],
    device const float *mod6 [[buffer(1)]],
    device const float *dY [[buffer(2)]],
    device float *dX [[buffer(3)]],
    constant ModBwdParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float red[32];
    const ulong off = (ulong)row * p.dim;
    const float inv_d = 1.0f / float(p.dim);
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint n_sg = (tg_size + 31u) >> 5;

    float sum = 0.0f;
    for (uint j = tid; j < p.dim; j += tg_size) sum += X[off + j];
    sum = simd_sum(sum);
    if (lane == 0u) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float w = (lane < n_sg) ? red[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0u) red[0] = w * inv_d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = red[0];

    float vsum = 0.0f;
    for (uint j = tid; j < p.dim; j += tg_size) {
        const float d = X[off + j] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (lane == 0u) red[sg] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float w = (lane < n_sg) ? red[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0u) red[0] = rsqrt(w * inv_d + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = red[0];

    float c1 = 0.0f;
    float c2 = 0.0f;
    for (uint j = tid; j < p.dim; j += tg_size) {
        const float xh = (X[off + j] - mean) * inv_std;
        const float g = 1.0f + mod6[p.scale_off + j];
        const float dxh = dY[off + j] * g;
        c1 += dxh;
        c2 += dxh * xh;
    }
    c1 = simd_sum(c1);
    c2 = simd_sum(c2);
    if (lane == 0u) { red[sg] = c1; red[sg + 16u] = c2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float w1 = (lane < n_sg) ? red[lane] : 0.0f;
        float w2 = (lane < n_sg) ? red[lane + 16u] : 0.0f;
        w1 = simd_sum(w1);
        w2 = simd_sum(w2);
        if (lane == 0u) { red[0] = w1 * inv_d; red[1] = w2 * inv_d; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m1 = red[0];
    const float m2 = red[1];
    const bool accum = (p.dx_accum != 0u);
    for (uint j = tid; j < p.dim; j += tg_size) {
        const float xh = (X[off + j] - mean) * inv_std;
        const float g = 1.0f + mod6[p.scale_off + j];
        const float dxh = dY[off + j] * g;
        const float gv = inv_std * (dxh - m1 - xh * m2);
        dX[off + j] = accum ? (dX[off + j] + gv) : gv;
    }
}

kernel void layer_norm_bwd_dx(
    device const float *X [[buffer(0)]],
    device const float *gamma [[buffer(1)]],
    device const float *dY [[buffer(2)]],
    device float *dX [[buffer(3)]],
    constant NormParams &p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= p.rows) return;
    threadgroup float red[32];
    const ulong off = (ulong)row * p.dim;
    const float inv_d = 1.0f / float(p.dim);
    const uint lane = tid & 31u;
    const uint sg = tid >> 5;
    const uint n_sg = (tg_size + 31u) >> 5;
    const bool has_gamma = (p.flags & 1u) != 0u;
    const bool accum = (p.flags & 2u) != 0u;

    float sum = 0.0f;
    for (uint j = tid; j < p.dim; j += tg_size) sum += X[off + j];
    sum = simd_sum(sum);
    if (lane == 0u) red[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float w = (lane < n_sg) ? red[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0u) red[0] = w * inv_d;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = red[0];

    float vsum = 0.0f;
    for (uint j = tid; j < p.dim; j += tg_size) {
        const float d = X[off + j] - mean;
        vsum += d * d;
    }
    vsum = simd_sum(vsum);
    if (lane == 0u) red[sg] = vsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float w = (lane < n_sg) ? red[lane] : 0.0f;
        w = simd_sum(w);
        if (lane == 0u) red[0] = rsqrt(w * inv_d + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_std = red[0];

    float c1 = 0.0f;
    float c2 = 0.0f;
    for (uint j = tid; j < p.dim; j += tg_size) {
        const float xh = (X[off + j] - mean) * inv_std;
        const float g = has_gamma ? gamma[j] : 1.0f;
        const float dxh = dY[off + j] * g;
        c1 += dxh;
        c2 += dxh * xh;
    }
    c1 = simd_sum(c1);
    c2 = simd_sum(c2);
    if (lane == 0u) { red[sg] = c1; red[sg + 16u] = c2; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float w1 = (lane < n_sg) ? red[lane] : 0.0f;
        float w2 = (lane < n_sg) ? red[lane + 16u] : 0.0f;
        w1 = simd_sum(w1);
        w2 = simd_sum(w2);
        if (lane == 0u) { red[0] = w1 * inv_d; red[1] = w2 * inv_d; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float m1 = red[0];
    const float m2 = red[1];
    for (uint j = tid; j < p.dim; j += tg_size) {
        const float xh = (X[off + j] - mean) * inv_std;
        const float g = has_gamma ? gamma[j] : 1.0f;
        const float dxh = dY[off + j] * g;
        const float gv = inv_std * (dxh - m1 - xh * m2);
        dX[off + j] = accum ? (dX[off + j] + gv) : gv;
    }
}

kernel void scatter_add_by_range(
    device const float *d_atom [[buffer(0)]],
    device const uint *tok_start [[buffer(1)]],
    device const uint *tok_end [[buffer(2)]],
    device float *d_tok [[buffer(3)]],
    constant ScatterRangeParams &p [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.dim || t >= p.n_tokens) return;
    const uint s = tok_start[t];
    const uint e = tok_end[t];
    float acc = 0.0f;
    for (uint ai = s; ai < e; ai++) acc += d_atom[(ulong)ai * p.dim + c];
    d_tok[(ulong)t * p.dim + c] = acc;
}
