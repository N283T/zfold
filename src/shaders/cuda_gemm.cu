// CUDA GEMM kernels: helper kernels for cuBLAS + register-tiled F32/BF16/Q8/Q4 GEMMs.
// Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N]) (+ existing Y[M, N])

extern "C" __global__ void add_bias_rows(
    float * __restrict__ Y,
    const float * __restrict__ bias,
    u32 M,
    u32 N
) {
    if ((N & 3u) == 0u && ((((u64)Y | (u64)bias) & 15u) == 0u)) {
        const u32 n4 = N >> 2;
        const u32 total4 = M * n4;
        const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < total4) {
            const u32 c4 = idx % n4;
            float4 yv = reinterpret_cast<const float4 *>(Y)[idx];
            const float4 bv = __ldg(reinterpret_cast<const float4 *>(bias) + c4);
            yv.x += bv.x; yv.y += bv.y; yv.z += bv.z; yv.w += bv.w;
            reinterpret_cast<float4 *>(Y)[idx] = yv;
        }
        return;
    }
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    const u64 total = (u64)M * N;
    if ((u64)idx < total) {
        Y[idx] += __ldg(bias + (idx % N));
    }
}

extern "C" __global__ void f32_to_bf16_vec(
    const float * __restrict__ X,
    u16 * __restrict__ out,
    u32 n
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && ((((u64)X | (u64)out) & 15u) == 0u)) {
        const u32 n4 = n >> 2;
        if (i < n4) {
            const float4 v = __ldg(reinterpret_cast<const float4 *>(X) + i);
            uint2 r;
            r.x = pack_bf16x2(v.x, v.y);
            r.y = pack_bf16x2(v.z, v.w);
            reinterpret_cast<uint2 *>(out)[i] = r;
        }
        return;
    }
    if (i < n) out[i] = f32_to_bf16_rne(X[i]);
}

// ============================================================================
// GPU-side Q8/Q4 dequantization to BF16 (for cuBLAS Tensor Core GemmEx)
// ============================================================================

extern "C" __global__ void dequant_q8_to_bf16(
    const u8 * __restrict__ W,
    const float * __restrict__ scales,
    u16 * __restrict__ out,
    u32 N,
    u32 K,
    u32 n_groups
) {
    if ((K & 3u) == 0u && (((u64)out & 7u) == 0u) && (((u64)W & 3u) == 0u)) {
        const u32 k4 = K >> 2;
        const u64 total4 = (u64)N * k4;
        const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total4) return;
        const u32 row = (u32)(idx / k4);
        const u32 ck4 = (u32)(idx - (u64)row * k4);
        const u32 grp = (n_groups > 1u) ? (ck4 >> 3) : 0u; // 4 elements/word -> 32 elements = 8 words
        const float sc = __ldg(scales + (u64)row * n_groups + grp);
        const u32 packed = __ldg(reinterpret_cast<const u32 *>(W) + idx);
        const float v0 = (float)(i8)(packed & 0xffu) * sc;
        const float v1 = (float)(i8)((packed >> 8) & 0xffu) * sc;
        const float v2 = (float)(i8)((packed >> 16) & 0xffu) * sc;
        const float v3 = (float)(i8)((packed >> 24) & 0xffu) * sc;
        uint2 r;
        r.x = pack_bf16x2(v0, v1);
        r.y = pack_bf16x2(v2, v3);
        reinterpret_cast<uint2 *>(out)[idx] = r;
        return;
    }
    const u64 total = (u64)N * K;
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const u32 row = (u32)(idx / K);
    const u32 col = (u32)(idx - (u64)row * K);
    const u32 grp = (n_groups > 1u) ? (col >> 5) : 0u;
    const float sc = __ldg(scales + (u64)row * n_groups + grp);
    const i8 q = ((const i8 *)W)[idx];
    out[idx] = f32_to_bf16_rne((float)q * sc);
}

extern "C" __global__ void dequant_q4_to_bf16(
    const u8 * __restrict__ W,
    const u16 * __restrict__ scales_f16,
    u16 * __restrict__ out,
    u32 N,
    u32 K,
    u32 n_groups
) {
    if ((K & 7u) == 0u && (((u64)out & 15u) == 0u) && (((u64)W & 3u) == 0u)) {
        const u32 k8 = K >> 3;
        const u64 total8 = (u64)N * k8;
        const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= total8) return;
        const u32 row = (u32)(idx / k8);
        const u32 ck8 = (u32)(idx - (u64)row * k8);
        const u32 grp = (n_groups > 1u) ? (ck8 >> 2) : 0u; // 8 nibbles/word -> 32 elements = 4 words
        const u64 sidx = ((u64)row * n_groups + grp) * 2u;
        const float sc = f16_to_f32(__ldg(scales_f16 + sidx));
        const float bz = f16_to_f32(__ldg(scales_f16 + sidx + 1u));
        const u32 packed = __ldg(reinterpret_cast<const u32 *>(W) + idx);
        uint4 r;
        r.x = pack_bf16x2((float)((packed >> 0) & 0xfu) * sc + bz, (float)((packed >> 4) & 0xfu) * sc + bz);
        r.y = pack_bf16x2((float)((packed >> 8) & 0xfu) * sc + bz, (float)((packed >> 12) & 0xfu) * sc + bz);
        r.z = pack_bf16x2((float)((packed >> 16) & 0xfu) * sc + bz, (float)((packed >> 20) & 0xfu) * sc + bz);
        r.w = pack_bf16x2((float)((packed >> 24) & 0xfu) * sc + bz, (float)((packed >> 28) & 0xfu) * sc + bz);
        reinterpret_cast<uint4 *>(out)[idx] = r;
        return;
    }
    const u64 total = (u64)N * K;
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const u32 row = (u32)(idx / K);
    const u32 col = (u32)(idx - (u64)row * K);
    const u32 grp = (n_groups > 1u) ? (col >> 5) : 0u;
    const u8 byte = W[idx >> 1];
    const u32 nib = (col & 1u) ? (byte >> 4) : (byte & 0x0fu);
    const u64 sidx = ((u64)row * n_groups + grp) * 2u;
    const float sc = f16_to_f32(__ldg(scales_f16 + sidx));
    const float bz = f16_to_f32(__ldg(scales_f16 + sidx + 1u));
    out[idx] = f32_to_bf16_rne((float)nib * sc + bz);
}

// ============================================================================
// Coalesced channel-major <-> row-major transforms for batched cuBLAS TriMul
// ============================================================================

extern "C" __global__ void tri_packed_to_ch_bf16(
    const float * __restrict__ AB,
    u16 * __restrict__ a_ch,
    u16 * __restrict__ b_ch,
    u32 T,
    u32 Tp,
    u32 C,
    u32 c_off,
    u32 c_chunk
) {
    // Grid: ((Tp*Tp + 31)/32, (c_chunk + 31)/32), Block: (32, 8)
    __shared__ u16 tileA[32][33];
    __shared__ u16 tileB[32][33];
    const u32 tx = threadIdx.x;
    const u32 ty = threadIdx.y;
    const u32 r0 = blockIdx.x * 32u;
    const u32 c0 = blockIdx.y * 32u;
    const u32 total_p = Tp * Tp;
    const u64 plane = (u64)Tp * Tp;
    const u64 c2 = (u64)C * 2u;

    #pragma unroll
    for (u32 ky = 0; ky < 32u; ky += 8u) {
        const u32 p_idx = r0 + ty + ky;
        const u32 lc = c0 + tx;
        u16 va = 0u, vb = 0u;
        if (p_idx < total_p && lc < c_chunk) {
            const u32 i = p_idx / Tp;
            const u32 j = p_idx - i * Tp;
            if (i < T && j < T) {
                const u64 base = ((u64)i * T + j) * c2 + (c_off + lc);
                va = f32_to_bf16_rne(__ldg(AB + base));
                vb = f32_to_bf16_rne(__ldg(AB + base + C));
            }
        }
        tileA[ty + ky][tx] = va;
        tileB[ty + ky][tx] = vb;
    }
    __syncthreads();

    #pragma unroll
    for (u32 ky = 0; ky < 32u; ky += 8u) {
        const u32 lc = c0 + ty + ky;
        const u32 p_idx = r0 + tx;
        if (lc < c_chunk && p_idx < total_p) {
            const u64 dst = (u64)lc * plane + p_idx;
            a_ch[dst] = tileA[tx][ty + ky];
            b_ch[dst] = tileB[tx][ty + ky];
        }
    }
}

extern "C" __global__ void tri_split_to_ch_bf16(
    const float * __restrict__ A,
    const float * __restrict__ B,
    u16 * __restrict__ a_ch,
    u16 * __restrict__ b_ch,
    u32 T,
    u32 Tp,
    u32 C,
    u32 c_off,
    u32 c_chunk
) {
    __shared__ u16 tileA[32][33];
    __shared__ u16 tileB[32][33];
    const u32 tx = threadIdx.x;
    const u32 ty = threadIdx.y;
    const u32 r0 = blockIdx.x * 32u;
    const u32 c0 = blockIdx.y * 32u;
    const u32 total_p = Tp * Tp;
    const u64 plane = (u64)Tp * Tp;

    #pragma unroll
    for (u32 ky = 0; ky < 32u; ky += 8u) {
        const u32 p_idx = r0 + ty + ky;
        const u32 lc = c0 + tx;
        u16 va = 0u, vb = 0u;
        if (p_idx < total_p && lc < c_chunk) {
            const u32 i = p_idx / Tp;
            const u32 j = p_idx - i * Tp;
            if (i < T && j < T) {
                const u64 base = ((u64)i * T + j) * C + (c_off + lc);
                va = f32_to_bf16_rne(__ldg(A + base));
                vb = f32_to_bf16_rne(__ldg(B + base));
            }
        }
        tileA[ty + ky][tx] = va;
        tileB[ty + ky][tx] = vb;
    }
    __syncthreads();

    #pragma unroll
    for (u32 ky = 0; ky < 32u; ky += 8u) {
        const u32 lc = c0 + ty + ky;
        const u32 p_idx = r0 + tx;
        if (lc < c_chunk && p_idx < total_p) {
            const u64 dst = (u64)lc * plane + p_idx;
            a_ch[dst] = tileA[tx][ty + ky];
            b_ch[dst] = tileB[tx][ty + ky];
        }
    }
}

extern "C" __global__ void tri_ch_f32_to_row(
    const float * __restrict__ o_ch,
    float * __restrict__ O,
    u32 T,
    u32 Tp,
    u32 C,
    u32 c_off,
    u32 c_chunk
) {
    // Grid: ((T*T + 31)/32, (c_chunk + 31)/32), Block: (32, 8)
    __shared__ float tile[32][33];
    const u32 tx = threadIdx.x;
    const u32 ty = threadIdx.y;
    const u32 r0 = blockIdx.x * 32u;
    const u32 c0 = blockIdx.y * 32u;
    const u32 total_t = T * T;
    const u64 plane = (u64)Tp * Tp;

    #pragma unroll
    for (u32 ky = 0; ky < 32u; ky += 8u) {
        const u32 lc = c0 + ty + ky;
        const u32 r_idx = r0 + tx;
        float v = 0.0f;
        if (lc < c_chunk && r_idx < total_t) {
            const u32 i = r_idx / T;
            const u32 j = r_idx - i * T;
            v = __ldg(o_ch + (u64)lc * plane + (u64)i * Tp + j);
        }
        tile[ty + ky][tx] = v;
    }
    __syncthreads();

    #pragma unroll
    for (u32 ky = 0; ky < 32u; ky += 8u) {
        const u32 r_idx = r0 + ty + ky;
        const u32 lc = c0 + tx;
        if (r_idx < total_t && lc < c_chunk) {
            O[(u64)r_idx * C + (c_off + lc)] = tile[tx][ty + ky];
        }
    }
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

// ============================================================================
// FP32 Transpose GEMMs for autograd / LoRA backward (non-cuBLAS fallback)
//   - gemm_f32_nn: C[M, N] = beta * C[M, N] + alpha * A[M, K] @ B[K, N] (+ bias[N])
//   - gemm_f32_tn: C[M, N] = beta * C[M, N] + alpha * A[K, M]^T @ B[K, N]
// ============================================================================

extern "C" __global__ void gemm_f32_nn(
    const float * __restrict__ A,
    const float * __restrict__ B,
    const float * __restrict__ bias,
    float * __restrict__ C,
    GemmAlphaParams p
) {
    constexpr u32 BM = 64u, BN = 64u, BK = 16u, PAD = 4u;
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
        #pragma unroll
        for (u32 s = 0; s < 8; s++) {
            const u32 idx = tid + s * 128u;
            const u32 rm = idx >> 4;
            const u32 rk = idx & 15u;
            const u32 gm = m0 + rm;
            const u32 gk = k0 + rk;
            As[rk][rm] = (gm < p.M && gk < p.K) ? A[(u64)gm * p.K + gk] : 0.0f;
        }
        #pragma unroll
        for (u32 s = 0; s < 8; s++) {
            const u32 idx = tid + s * 128u;
            const u32 rk = idx >> 6;
            const u32 rn = idx & 63u;
            const u32 gk = k0 + rk;
            const u32 gn = n0 + rn;
            Bs[rk][rn] = (gk < p.K && gn < p.N) ? B[(u64)gk * p.N + gn] : 0.0f;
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
                for (u32 j = 0; j < 4; j++) acc[i][j] = fmaf(av, bv[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

    const bool add_bias = (p.flags & 1u) != 0u;
    #pragma unroll
    for (u32 i = 0; i < 8; i++) {
        const u32 gm = m0 + tm + i;
        if (gm >= p.M) continue;
        #pragma unroll
        for (u32 j = 0; j < 4; j++) {
            const u32 gn = n0 + tn + j;
            if (gn >= p.N) continue;
            float v = p.alpha * acc[i][j];
            if (add_bias) v += bias[gn];
            const u64 out_i = (u64)gm * p.N + gn;
            C[out_i] = (p.beta == 0.0f) ? v : (p.beta * C[out_i] + v);
        }
    }
}

extern "C" __global__ void gemm_f32_nn_small(
    const float * __restrict__ A,
    const float * __restrict__ B,
    const float * __restrict__ bias,
    float * __restrict__ C,
    GemmAlphaParams p
) {
    gemm_f32_nn(A, B, bias, C, p);
}

extern "C" __global__ void gemm_f32_tn(
    const float * __restrict__ A,
    const float * __restrict__ B,
    float * __restrict__ C,
    GemmAlphaParams p
) {
    constexpr u32 BM = 64u, BN = 64u, BK = 16u, PAD = 4u;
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
        #pragma unroll
        for (u32 s = 0; s < 8; s++) {
            const u32 idx = tid + s * 128u;
            const u32 rk = idx >> 6;
            const u32 rm = idx & 63u;
            const u32 gk = k0 + rk;
            const u32 gm = m0 + rm;
            As[rk][rm] = (gk < p.K && gm < p.M) ? A[(u64)gk * p.M + gm] : 0.0f;
        }
        #pragma unroll
        for (u32 s = 0; s < 8; s++) {
            const u32 idx = tid + s * 128u;
            const u32 rk = idx >> 6;
            const u32 rn = idx & 63u;
            const u32 gk = k0 + rk;
            const u32 gn = n0 + rn;
            Bs[rk][rn] = (gk < p.K && gn < p.N) ? B[(u64)gk * p.N + gn] : 0.0f;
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
                for (u32 j = 0; j < 4; j++) acc[i][j] = fmaf(av, bv[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (u32 i = 0; i < 8; i++) {
        const u32 gm = m0 + tm + i;
        if (gm >= p.M) continue;
        #pragma unroll
        for (u32 j = 0; j < 4; j++) {
            const u32 gn = n0 + tn + j;
            if (gn >= p.N) continue;
            const float v = p.alpha * acc[i][j];
            const u64 out_i = (u64)gm * p.N + gn;
            C[out_i] = (p.beta == 0.0f) ? v : (p.beta * C[out_i] + v);
        }
    }
}

extern "C" __global__ void gemm_f32_tn_small(
    const float * __restrict__ A,
    const float * __restrict__ B,
    float * __restrict__ C,
    GemmAlphaParams p
) {
    gemm_f32_tn(A, B, C, p);
}
