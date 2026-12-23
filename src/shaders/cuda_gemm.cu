// CUDA GEMM kernels: helper kernels for cuBLAS + register-tiled F32/BF16/Q8/Q4 GEMMs.
// Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N]) (+ existing Y[M, N])

extern "C" __global__ void add_bias_rows(
    float * __restrict__ Y,
    const float * __restrict__ bias,
    u32 M,
    u32 N
) {
    const u32 n = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 m = blockIdx.y * blockDim.y + threadIdx.y;
    if (m < M && n < N) {
        Y[(u64)m * N + n] += bias[n];
    }
}

extern "C" __global__ void f32_to_bf16_vec(
    const float * __restrict__ X,
    u16 * __restrict__ out,
    u32 n
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f32_to_bf16_rne(X[i]);
}

// 64x64 tile, BK=16, 128 threads (8x16), each thread computes an 8x4 sub-tile.
template <bool IS_BF16>
__device__ __forceinline__ void gemm_nt_64x64_cu(
    const float * __restrict__ X,
    const void * __restrict__ W_raw,
    const float * __restrict__ bias,
    float * __restrict__ Y,
    GemmParams p
) {
    constexpr u32 BM = 64u, BN = 64u, BK = 16u;
    constexpr u32 PAD = 4u;
    __shared__ float As[BK][BM + PAD];
    __shared__ float Bs[BK][BN + PAD];

    const u32 tid = threadIdx.x;
    const u32 n0 = blockIdx.x * BN;
    const u32 m0 = blockIdx.y * BM;

    // 128 threads = 8 m-groups (x8 rows = 64) x 16 n-groups (x4 cols = 64)
    const u32 tm = (tid >> 4) * 8u;
    const u32 tn = (tid & 15u) * 4u;

    float acc[8][4];
    #pragma unroll
    for (u32 i = 0; i < 8; i++)
        #pragma unroll
        for (u32 j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    const float *W_f32 = (const float *)W_raw;
    const u16 *W_bf16 = (const u16 *)W_raw;

    for (u32 k0 = 0; k0 < p.K; k0 += BK) {
        // Load As[BK][BM]: 64*16 = 1024 elems -> 8 elems/thread
        #pragma unroll
        for (u32 s = 0; s < 8; s++) {
            const u32 idx = tid + s * 128u;
            const u32 rm = idx >> 4;
            const u32 rk = idx & 15u;
            const u32 gm = m0 + rm;
            const u32 gk = k0 + rk;
            float xv = (gm < p.M && gk < p.K) ? X[(u64)gm * p.K + gk] : 0.0f;
            if (IS_BF16) xv = f32_round_bf16(xv);
            As[rk][rm] = xv;
        }
        // Load Bs[BK][BN]: 64*16 = 1024 elems -> 8 elems/thread
        #pragma unroll
        for (u32 s = 0; s < 8; s++) {
            const u32 idx = tid + s * 128u;
            const u32 rn = idx >> 4;
            const u32 rk = idx & 15u;
            const u32 gn = n0 + rn;
            const u32 gk = k0 + rk;
            float wv = 0.0f;
            if (gn < p.N && gk < p.K) {
                wv = IS_BF16 ? bf16_to_f32(W_bf16[(u64)gn * p.K + gk]) : W_f32[(u64)gn * p.K + gk];
            }
            Bs[rk][rn] = wv;
        }
        __syncthreads();

        #pragma unroll
        for (u32 kk = 0; kk < BK; kk++) {
            float bv[4];
            #pragma unroll
            for (u32 j = 0; j < 4; j++) bv[j] = Bs[kk][tn + j];
            #pragma unroll
            for (u32 i = 0; i < 8; i++) {
                const float av = As[kk][tm + i];
                #pragma unroll
                for (u32 j = 0; j < 4; j++) {
                    acc[i][j] = fmaf(av, bv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    const bool add_bias = (p.has_bias & 1u) != 0u;
    const bool accum = (p.has_bias & 2u) != 0u;
    #pragma unroll
    for (u32 i = 0; i < 8; i++) {
        const u32 gm = m0 + tm + i;
        if (gm >= p.M) continue;
        #pragma unroll
        for (u32 j = 0; j < 4; j++) {
            const u32 gn = n0 + tn + j;
            if (gn >= p.N) continue;
            float v = acc[i][j];
            if (add_bias) v += bias[gn];
            if (accum) v += Y[(u64)gm * p.N + gn];
            Y[(u64)gm * p.N + gn] = v;
        }
    }
}

// 16x32 small tile, BK=16, 64 threads (4x16), each thread computes a 4x2 sub-tile.
template <bool IS_BF16>
__device__ __forceinline__ void gemm_nt_16x32_cu(
    const float * __restrict__ X,
    const void * __restrict__ W_raw,
    const float * __restrict__ bias,
    float * __restrict__ Y,
    GemmParams p
) {
    constexpr u32 BM = 16u, BN = 32u, BK = 16u;
    constexpr u32 PAD = 4u;
    __shared__ float As[BK][BM + PAD];
    __shared__ float Bs[BK][BN + PAD];

    const u32 tid = threadIdx.x;
    const u32 n0 = blockIdx.x * BN;
    const u32 m0 = blockIdx.y * BM;

    // 64 threads = 4 m-groups (x4 rows = 16) x 16 n-groups (x2 cols = 32)
    const u32 tm = (tid >> 4) * 4u;
    const u32 tn = (tid & 15u) * 2u;

    float acc[4][2];
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
        acc[i][0] = 0.0f;
        acc[i][1] = 0.0f;
    }

    const float *W_f32 = (const float *)W_raw;
    const u16 *W_bf16 = (const u16 *)W_raw;

    for (u32 k0 = 0; k0 < p.K; k0 += BK) {
        // As: 16*16 = 256 elems -> 4 elems/thread
        #pragma unroll
        for (u32 s = 0; s < 4; s++) {
            const u32 idx = tid + s * 64u;
            const u32 rm = idx >> 4;
            const u32 rk = idx & 15u;
            const u32 gm = m0 + rm;
            const u32 gk = k0 + rk;
            float xv = (gm < p.M && gk < p.K) ? X[(u64)gm * p.K + gk] : 0.0f;
            if (IS_BF16) xv = f32_round_bf16(xv);
            As[rk][rm] = xv;
        }
        // Bs: 32*16 = 512 elems -> 8 elems/thread
        #pragma unroll
        for (u32 s = 0; s < 8; s++) {
            const u32 idx = tid + s * 64u;
            const u32 rn = idx >> 4;
            const u32 rk = idx & 15u;
            const u32 gn = n0 + rn;
            const u32 gk = k0 + rk;
            float wv = 0.0f;
            if (gn < p.N && gk < p.K) {
                wv = IS_BF16 ? bf16_to_f32(W_bf16[(u64)gn * p.K + gk]) : W_f32[(u64)gn * p.K + gk];
            }
            Bs[rk][rn] = wv;
        }
        __syncthreads();

        #pragma unroll
        for (u32 kk = 0; kk < BK; kk++) {
            const float b0 = Bs[kk][tn + 0];
            const float b1 = Bs[kk][tn + 1];
            #pragma unroll
            for (u32 i = 0; i < 4; i++) {
                const float av = As[kk][tm + i];
                acc[i][0] = fmaf(av, b0, acc[i][0]);
                acc[i][1] = fmaf(av, b1, acc[i][1]);
            }
        }
        __syncthreads();
    }

    const bool add_bias = (p.has_bias & 1u) != 0u;
    const bool accum = (p.has_bias & 2u) != 0u;
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
        const u32 gm = m0 + tm + i;
        if (gm >= p.M) continue;
        #pragma unroll
        for (u32 j = 0; j < 2; j++) {
            const u32 gn = n0 + tn + j;
            if (gn >= p.N) continue;
            float v = acc[i][j];
            if (add_bias) v += bias[gn];
            if (accum) v += Y[(u64)gm * p.N + gn];
            Y[(u64)gm * p.N + gn] = v;
        }
    }
}

extern "C" __global__ void gemm_f32_nt(const float *X, const float *W, const float *bias, float *Y, GemmParams p) {
    gemm_nt_64x64_cu<false>(X, W, bias, Y, p);
}

extern "C" __global__ void gemm_bf16_nt(const float *X, const u16 *W, const float *bias, float *Y, GemmParams p) {
    gemm_nt_64x64_cu<true>(X, W, bias, Y, p);
}

extern "C" __global__ void gemm_f32_nt_small(const float *X, const float *W, const float *bias, float *Y, GemmParams p) {
    gemm_nt_16x32_cu<false>(X, W, bias, Y, p);
}

extern "C" __global__ void gemm_bf16_nt_small(const float *X, const u16 *W, const float *bias, float *Y, GemmParams p) {
    gemm_nt_16x32_cu<true>(X, W, bias, Y, p);
}

// ============================================================================
// Quantized GEMM (Q8 symmetric & Q4 affine, G=32 or per-row)
// ============================================================================

template <bool IS_Q4>
__device__ __forceinline__ float dequant_w(const u8 *W, const void *scales_raw, GemmQParams p, u32 gn, u32 gk) {
    const u32 grp = (p.n_groups > 1u) ? (gk >> 5) : 0u;
    if (!IS_Q4) {
        const i8 q = ((const i8 *)W)[(u64)gn * p.K + gk];
        const float sc = ((const float *)scales_raw)[(u64)gn * p.n_groups + grp];
        return (float)q * sc;
    } else {
        const u8 byte = W[((u64)gn * p.K + gk) >> 1];
        const u32 nib = (gk & 1u) ? (byte >> 4) : (byte & 0x0fu);
        const u16 *sc_h = (const u16 *)scales_raw;
        const u64 sidx = ((u64)gn * p.n_groups + grp) * 2u;
        const float sc = f16_to_f32(sc_h[sidx]);
        const float bz = f16_to_f32(sc_h[sidx + 1u]);
        return (float)nib * sc + bz;
    }
}

template <bool IS_Q4>
__device__ __forceinline__ void gemm_q_nt_64x64_cu(
    const float * __restrict__ X,
    const u8 * __restrict__ W,
    const void * __restrict__ scales_raw,
    const float * __restrict__ bias,
    float * __restrict__ Y,
    GemmQParams p
) {
    constexpr u32 BM = 64u, BN = 64u, BK = 32u;
    constexpr u32 PAD = 4u;
    __shared__ float As[BK][BM + PAD];
    __shared__ float Bs[BK][BN + PAD];

    const u32 tid = threadIdx.x;
    const u32 n0 = blockIdx.x * BN;
    const u32 m0 = blockIdx.y * BM;
    const u32 tm = (tid >> 4) * 8u;
    const u32 tn = (tid & 15u) * 4u;

    float acc[8][4];
    #pragma unroll
    for (u32 i = 0; i < 8; i++)
        #pragma unroll
        for (u32 j = 0; j < 4; j++)
            acc[i][j] = 0.0f;

    for (u32 k0 = 0; k0 < p.K; k0 += BK) {
        // 64*32 = 2048 elems -> 16 elems/thread
        #pragma unroll
        for (u32 s = 0; s < 16; s++) {
            const u32 idx = tid + s * 128u;
            const u32 rm = idx >> 5;
            const u32 rk = idx & 31u;
            const u32 gm = m0 + rm;
            const u32 gk = k0 + rk;
            As[rk][rm] = (gm < p.M && gk < p.K) ? X[(u64)gm * p.K + gk] : 0.0f;
        }
        #pragma unroll
        for (u32 s = 0; s < 16; s++) {
            const u32 idx = tid + s * 128u;
            const u32 rn = idx >> 5;
            const u32 rk = idx & 31u;
            const u32 gn = n0 + rn;
            const u32 gk = k0 + rk;
            Bs[rk][rn] = (gn < p.N && gk < p.K) ? dequant_w<IS_Q4>(W, scales_raw, p, gn, gk) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (u32 kk = 0; kk < BK; kk++) {
            float bv[4];
            #pragma unroll
            for (u32 j = 0; j < 4; j++) bv[j] = Bs[kk][tn + j];
            #pragma unroll
            for (u32 i = 0; i < 8; i++) {
                const float av = As[kk][tm + i];
                #pragma unroll
                for (u32 j = 0; j < 4; j++) {
                    acc[i][j] = fmaf(av, bv[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    const bool add_bias = (p.has_bias & 1u) != 0u;
    const bool accum = (p.has_bias & 2u) != 0u;
    #pragma unroll
    for (u32 i = 0; i < 8; i++) {
        const u32 gm = m0 + tm + i;
        if (gm >= p.M) continue;
        #pragma unroll
        for (u32 j = 0; j < 4; j++) {
            const u32 gn = n0 + tn + j;
            if (gn >= p.N) continue;
            float v = acc[i][j];
            if (add_bias) v += bias[gn];
            if (accum) v += Y[(u64)gm * p.N + gn];
            Y[(u64)gm * p.N + gn] = v;
        }
    }
}

template <bool IS_Q4>
__device__ __forceinline__ void gemm_q_nt_16x32_cu(
    const float * __restrict__ X,
    const u8 * __restrict__ W,
    const void * __restrict__ scales_raw,
    const float * __restrict__ bias,
    float * __restrict__ Y,
    GemmQParams p
) {
    constexpr u32 BM = 16u, BN = 32u, BK = 32u;
    constexpr u32 PAD = 4u;
    __shared__ float As[BK][BM + PAD];
    __shared__ float Bs[BK][BN + PAD];

    const u32 tid = threadIdx.x;
    const u32 n0 = blockIdx.x * BN;
    const u32 m0 = blockIdx.y * BM;
    const u32 tm = (tid >> 4) * 4u;
    const u32 tn = (tid & 15u) * 2u;

    float acc[4][2];
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
        acc[i][0] = 0.0f;
        acc[i][1] = 0.0f;
    }

    for (u32 k0 = 0; k0 < p.K; k0 += BK) {
        // As: 16*32 = 512 elems -> 8 elems/thread
        #pragma unroll
        for (u32 s = 0; s < 8; s++) {
            const u32 idx = tid + s * 64u;
            const u32 rm = idx >> 5;
            const u32 rk = idx & 31u;
            const u32 gm = m0 + rm;
            const u32 gk = k0 + rk;
            As[rk][rm] = (gm < p.M && gk < p.K) ? X[(u64)gm * p.K + gk] : 0.0f;
        }
        // Bs: 32*32 = 1024 elems -> 16 elems/thread
        #pragma unroll
        for (u32 s = 0; s < 16; s++) {
            const u32 idx = tid + s * 64u;
            const u32 rn = idx >> 5;
            const u32 rk = idx & 31u;
            const u32 gn = n0 + rn;
            const u32 gk = k0 + rk;
            Bs[rk][rn] = (gn < p.N && gk < p.K) ? dequant_w<IS_Q4>(W, scales_raw, p, gn, gk) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (u32 kk = 0; kk < BK; kk++) {
            const float b0 = Bs[kk][tn + 0];
            const float b1 = Bs[kk][tn + 1];
            #pragma unroll
            for (u32 i = 0; i < 4; i++) {
                const float av = As[kk][tm + i];
                acc[i][0] = fmaf(av, b0, acc[i][0]);
                acc[i][1] = fmaf(av, b1, acc[i][1]);
            }
        }
        __syncthreads();
    }

    const bool add_bias = (p.has_bias & 1u) != 0u;
    const bool accum = (p.has_bias & 2u) != 0u;
    #pragma unroll
    for (u32 i = 0; i < 4; i++) {
        const u32 gm = m0 + tm + i;
        if (gm >= p.M) continue;
        #pragma unroll
        for (u32 j = 0; j < 2; j++) {
            const u32 gn = n0 + tn + j;
            if (gn >= p.N) continue;
            float v = acc[i][j];
            if (add_bias) v += bias[gn];
            if (accum) v += Y[(u64)gm * p.N + gn];
            Y[(u64)gm * p.N + gn] = v;
        }
    }
}

extern "C" __global__ void gemm_q8_nt(const float *X, const u8 *W, const float *scales, const float *bias, float *Y, GemmQParams p) {
    gemm_q_nt_64x64_cu<false>(X, W, scales, bias, Y, p);
}

extern "C" __global__ void gemm_q8_nt_small(const float *X, const u8 *W, const float *scales, const float *bias, float *Y, GemmQParams p) {
    gemm_q_nt_16x32_cu<false>(X, W, scales, bias, Y, p);
}

extern "C" __global__ void gemm_q4_nt(const float *X, const u8 *W, const u16 *scales, const float *bias, float *Y, GemmQParams p) {
    gemm_q_nt_64x64_cu<true>(X, W, scales, bias, Y, p);
}

extern "C" __global__ void gemm_q4_nt_small(const float *X, const u8 *W, const u16 *scales, const float *bias, float *Y, GemmQParams p) {
    gemm_q_nt_16x32_cu<true>(X, W, scales, bias, Y, p);
}
