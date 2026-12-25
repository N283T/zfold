// Fused BF16 Tensor Core Pairformer kernels + cp.async double-buffered FA-2
// for NVIDIA sm_80+ (Ampere/Ada/Hopper/Blackwell), zero-header NVRTC.
//
// Inspired by colabfold-cuda/af3/src/{fusedtransition.cuh,fusedtriangle.cuh,flash.cuh},
// adapted for zfold's [N, K] row-major BF16 weight layout (zero weight pre-tiling!).

// ============================================================================
// 1. Fused LayerNorm F32 -> BF16 & Pair Bias BF16 [H, T, stride]
// ============================================================================

extern "C" __global__ void layer_norm_f32_to_bf16_cuda(
    const float * __restrict__ x,
    const float * __restrict__ w,
    const float * __restrict__ b,
    u16 * __restrict__ y,
    NormParams p
) {
    const u32 row = blockIdx.x;
    if (row >= p.rows) return;
    const u32 tid = threadIdx.x;
    const u32 nt = blockDim.x;
    const u64 base = (u64)row * p.dim;
    __shared__ float s_buf[32];

    float sum = 0.0f;
    for (u32 c = tid; c < p.dim; c += nt) sum += x[base + c];
    sum = block_sum(sum, s_buf, tid, nt);
    const float mean = sum / (float)p.dim;

    float var = 0.0f;
    for (u32 c = tid; c < p.dim; c += nt) {
        const float d = x[base + c] - mean;
        var += d * d;
    }
    var = block_sum(var, s_buf, tid, nt);
    const float inv_std = rsqrtf(var / (float)p.dim + p.eps);

    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;
    for (u32 c = tid; c < p.dim; c += nt) {
        float v = (x[base + c] - mean) * inv_std;
        if (has_w) v *= w[c];
        if (has_b) v += b[c];
        y[base + c] = f32_to_bf16_rne(v);
    }
}

extern "C" __global__ void pair_bias_bf16_cuda(
    const u16 * __restrict__ x_bf16, // [T*T, C]
    const u16 * __restrict__ w_bf16, // [H, C]
    u16 * __restrict__ out_bf16,     // [H, T, stride]
    u32 T,
    u32 C,
    u32 H,
    u32 stride,
    u32 swap
) {
    // 1 warp per (i, j) pair, 4 warps (128 threads) per block
    const u32 warp = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 pair_idx = blockIdx.x * 4u + warp;
    const u32 TT = T * T;
    if (pair_idx >= TT) return;

    const u32 i = pair_idx / T;
    const u32 j = pair_idx - i * T;
    const u32 out_r = (swap != 0u) ? j : i;
    const u32 out_c = (swap != 0u) ? i : j;
    const u16 *xp = x_bf16 + (u64)pair_idx * C;

    for (u32 h = 0; h < H; ++h) {
        const u16 *wp = w_bf16 + (u64)h * C;
        float acc = 0.0f;
        for (u32 c = lane; c < C; c += 32u) {
            acc = fmaf(bf16_to_f32(__ldg(xp + c)), bf16_to_f32(__ldg(wp + c)), acc);
        }
        acc = warp_sum(acc);
        if (lane == 0u) {
            out_bf16[((u64)h * T + out_r) * stride + out_c] = f32_to_bf16_rne(acc);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Bank-conflict-free XOR swizzles for BF16 SMEM tiles:
// sw128: [R][128] BF16 (256B rows = 16 chunks of 16B)
__device__ __forceinline__ int sw128(int r, int c) {
    return r * 128 + (c ^ ((r & 7) << 3));
}
// sw16: [R][16] BF16 (32B rows = 2 chunks of 16B)
__device__ __forceinline__ int sw16(int r, int c) {
    return r * 16 + (c ^ (((r >> 2) & 1) << 3));
}

// Warp-level LayerNorm of 64 F32 rows [64, 128] into swizzled BF16 SMEM Xs[64][128].
// 4 warps (128 threads), each warp normalizes 16 rows (4 channels/lane via float4).
template <typename RowOf>
__device__ __forceinline__ void ln_f32_to_smem_c128(
    const float * __restrict__ x,
    RowOf row_of,
    const float * __restrict__ ln_w,
    const float * __restrict__ ln_b,
    bool has_w,
    bool has_b,
    float eps,
    u16 *Xs,
    int warp,
    int lane
) {
    const int c4 = lane * 4;
    const float4 wv = has_w ? __ldg(reinterpret_cast<const float4 *>(ln_w + c4)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 bv = has_b ? __ldg(reinterpret_cast<const float4 *>(ln_b + c4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    #pragma unroll
    for (int b = 0; b < 16; ++b) {
        const int r = warp + b * 4;
        const u64 row = row_of(r);
        float4 v = (row != ~0ull)
            ? __ldg(reinterpret_cast<const float4 *>(x + row * 128ull + (u64)c4))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float s = (v.x + v.y) + (v.z + v.w);
        s = warp_sum(s);
        const float mean = s * (1.0f / 128.0f);
        const float d0 = v.x - mean;
        const float d1 = v.y - mean;
        const float d2 = v.z - mean;
        const float d3 = v.w - mean;
        float q = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        q = warp_sum(q);
        const float inv = rsqrtf(q * (1.0f / 128.0f) + eps);
        const float y0 = d0 * inv * wv.x + bv.x;
        const float y1 = d1 * inv * wv.y + bv.y;
        const float y2 = d2 * inv * wv.z + bv.z;
        const float y3 = d3 * inv * wv.w + bv.w;
        uint2 pk;
        pk.x = pack_bf16x2(y0, y1);
        pk.y = pack_bf16x2(y2, y3);
        *reinterpret_cast<uint2 *>(Xs + sw128(r, c4)) = pk;
    }
}

// ============================================================================
// 2. Fused Pair Transition (C=128, BF16 Tensor Cores, zero intermediate HBM)
//    x += (silu(LN(x) @ W1^T) * (LN(x) @ W2^T)) @ W3^T
// ============================================================================

extern "C" __global__ void __launch_bounds__(128, 2) fused_pair_transition_bf16_c128(
    float * __restrict__ x,          // [rows, 128] in-place residual
    const float * __restrict__ ln_w, // [128]
    const float * __restrict__ ln_b, // [128]
    const u16 * __restrict__ W1,     // [I, 128] BF16
    const u16 * __restrict__ W2,     // [I, 128] BF16
    const u16 * __restrict__ W3,     // [128, I] BF16
    u32 rows,
    u32 I,
    float eps,
    u32 ln_flags
) {
    // SMEM: Xs[64*128] (16KB) + 2 stages * (W1[16*128] + W2[16*128] + W3[128*16]) (24KB) = 40KB
    __shared__ __align__(16) u16 Xs[64 * 128];
    __shared__ __align__(16) u16 W1s[2][16 * 128];
    __shared__ __align__(16) u16 W2s[2][16 * 128];
    __shared__ __align__(16) u16 W3s[2][128 * 16];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const u64 row0 = (u64)blockIdx.x * 64ull;
    const int chunks = (int)(I >> 4);

    auto issue = [&](int j, int st) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int t = it * 128 + tid;
            const int nn = t >> 4;
            const int ck = (t & 15) << 3;
            const u64 g_off = ((u64)(j * 16 + nn) * 128ull) + (u64)ck;
            cp_async_cg_16(W1s[st] + sw128(nn, ck), W1 + g_off, true);
            cp_async_cg_16(W2s[st] + sw128(nn, ck), W2 + g_off, true);
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int t = it * 128 + tid;
            const int nn = t >> 1;
            const int ck = (t & 1) << 3;
            cp_async_cg_16(W3s[st] + sw16(nn, ck), W3 + (u64)nn * (u64)I + (u64)(j * 16 + ck), true);
        }
        cp_async_commit();
    };

    issue(0, 0);
    ln_f32_to_smem_c128(
        x,
        [&](int r) -> u64 { const u64 gr = row0 + (u64)r; return (gr < (u64)rows) ? gr : ~0ull; },
        ln_w, ln_b, (ln_flags & 1u) != 0u, (ln_flags & 2u) != 0u, eps, Xs, warp, lane
    );
    cp_async_wait<0>();
    __syncthreads();
    if (1 < chunks) issue(1, 1);

    u32 xa[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldsm4(xa[ks], Xs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
    }

    float acc[16][4];
    #pragma unroll
    for (int et = 0; et < 16; ++et) {
        acc[et][0] = 0.0f; acc[et][1] = 0.0f; acc[et][2] = 0.0f; acc[et][3] = 0.0f;
    }

    const int b_n = (lane & 7) + ((lane >> 4) << 3);
    const int b_k = ((lane >> 3) & 1) * 8;

    for (int j = 0; j < chunks; ++j) {
        const int st = j & 1;
        if (j > 0) {
            cp_async_wait<0>();
            __syncthreads();
            if (j + 1 < chunks) issue(j + 1, st ^ 1);
        }

        float ha[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float hb[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            u32 f1[4], f2[4];
            ldsm4(f1, W1s[st] + sw128(b_n, ks * 16 + b_k));
            mma_m16n8k16_bf16(ha[0], xa[ks], f1[0], f1[1]);
            mma_m16n8k16_bf16(ha[1], xa[ks], f1[2], f1[3]);
            ldsm4(f2, W2s[st] + sw128(b_n, ks * 16 + b_k));
            mma_m16n8k16_bf16(hb[0], xa[ks], f2[0], f2[1]);
            mma_m16n8k16_bf16(hb[1], xa[ks], f2[2], f2[3]);
        }

        // SwiGLU in FP32 -> pack straight into m16n8k16 A-fragment
        u32 pa[4];
        pa[0] = pack_bf16x2(ha[0][0] * sigm_fast_f(ha[0][0]) * hb[0][0], ha[0][1] * sigm_fast_f(ha[0][1]) * hb[0][1]);
        pa[1] = pack_bf16x2(ha[0][2] * sigm_fast_f(ha[0][2]) * hb[0][2], ha[0][3] * sigm_fast_f(ha[0][3]) * hb[0][3]);
        pa[2] = pack_bf16x2(ha[1][0] * sigm_fast_f(ha[1][0]) * hb[1][0], ha[1][1] * sigm_fast_f(ha[1][1]) * hb[1][1]);
        pa[3] = pack_bf16x2(ha[1][2] * sigm_fast_f(ha[1][2]) * hb[1][2], ha[1][3] * sigm_fast_f(ha[1][3]) * hb[1][3]);

        #pragma unroll
        for (int et = 0; et < 16; et += 2) {
            u32 f3[4];
            ldsm4(f3, W3s[st] + sw16(et * 8 + b_n, b_k));
            mma_m16n8k16_bf16(acc[et], pa, f3[0], f3[1]);
            mma_m16n8k16_bf16(acc[et + 1], pa, f3[2], f3[3]);
        }
    }

    const u64 r0 = row0 + (u64)(warp * 16 + (lane >> 2));
    const u64 r1 = r0 + 8ull;
    const int tig = lane & 3;
    #pragma unroll
    for (int et = 0; et < 16; ++et) {
        const u64 c = (u64)(et * 8 + tig * 2);
        if (r0 < (u64)rows) {
            float2 cur = *reinterpret_cast<const float2 *>(x + r0 * 128ull + c);
            cur.x += acc[et][0];
            cur.y += acc[et][1];
            *reinterpret_cast<float2 *>(x + r0 * 128ull + c) = cur;
        }
        if (r1 < (u64)rows) {
            float2 cur = *reinterpret_cast<const float2 *>(x + r1 * 128ull + c);
            cur.x += acc[et][2];
            cur.y += acc[et][3];
            *reinterpret_cast<float2 *>(x + r1 * 128ull + c) = cur;
        }
    }
}

// ============================================================================
// 3. Fused TriMul Input (C=128, BF16 Tensor Cores)
//    LN(z) -> a_ch[128, Tp*Tp], b_ch[128, Tp*Tp] (BF16 channel-major), t2[T*T, 128] (BF16)
// ============================================================================

extern "C" __global__ void __launch_bounds__(128, 2) fused_tri_mul_in_bf16_c128(
    const float * __restrict__ z,          // [T*T, 128]
    const float * __restrict__ pair_mask,  // [T*T] or dummy
    const float * __restrict__ ln_w,       // [128]
    const float * __restrict__ ln_b,       // [128]
    const u16 * __restrict__ W_pin,        // [256, 128] BF16
    const u16 * __restrict__ W_gin,        // [256, 128] BF16
    const u16 * __restrict__ W_gout,       // [128, 128] BF16
    u16 * __restrict__ a_ch,               // [128, Tp*Tp] BF16
    u16 * __restrict__ b_ch,               // [128, Tp*Tp] BF16
    u16 * __restrict__ t2,                 // [T*T, 128] BF16
    u32 T,
    u32 Tp,
    float eps,
    u32 flags                              // bit0=has_w, bit1=has_b, bit2=has_mask
) {
    // SMEM: Xs[64*128] (16KB, reused as Ta[16*(64+8)]) + 2 stages * (W0[16*128] + W1[16*128]) (16KB) = 32KB
    __shared__ __align__(16) u16 Xs[64 * 128];
    __shared__ __align__(16) u16 W0s[2][16 * 128];
    __shared__ __align__(16) u16 W1s[2][16 * 128];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const u64 plane = (u64)Tp * (u64)Tp;
    const u64 row0 = (u64)blockIdx.x * 64ull;
    const bool has_mask = (flags & 4u) != 0u;

    auto pair_of = [&](u64 q) -> u64 {
        if (q >= plane) return ~0ull;
        const u32 u = (u32)q;
        const u32 i = u / Tp;
        const u32 j = u - i * Tp;
        return (i < T && j < T) ? ((u64)i * T + j) : ~0ull;
    };

    auto issue = [&](int step, int st) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int t = it * 128 + tid;
            const int nn = t >> 4;
            const int ck = (t & 15) << 3;
            if (step < 16) {
                const u64 g_off = ((u64)(step * 16 + nn) * 128ull) + (u64)ck;
                cp_async_cg_16(W0s[st] + sw128(nn, ck), W_pin + g_off, true);
                cp_async_cg_16(W1s[st] + sw128(nn, ck), W_gin + g_off, true);
            } else {
                const int j2 = step - 16; // 0..3, each loads 32 rows of W_gout (16 in W0, 16 in W1)
                cp_async_cg_16(W0s[st] + sw128(nn, ck), W_gout + ((u64)(j2 * 32 + nn) * 128ull) + (u64)ck, true);
                cp_async_cg_16(W1s[st] + sw128(nn, ck), W_gout + ((u64)(j2 * 32 + 16 + nn) * 128ull) + (u64)ck, true);
            }
        }
        cp_async_commit();
    };

    issue(0, 0);
    ln_f32_to_smem_c128(
        z,
        [&](int r) -> u64 { return pair_of(row0 + (u64)r); },
        ln_w, ln_b, (flags & 1u) != 0u, (flags & 2u) != 0u, eps, Xs, warp, lane
    );
    cp_async_wait<0>();
    __syncthreads();
    issue(1, 1);

    u32 xa[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldsm4(xa[ks], Xs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
    }
    __syncthreads(); // Xs is now free to reuse as Ta[16][72]

    const int lr0 = warp * 16 + g;
    const int lr1 = lr0 + 8;
    const u64 pr0 = pair_of(row0 + (u64)lr0);
    const u64 pr1 = pair_of(row0 + (u64)lr1);
    const float m0 = (pr0 != ~0ull) ? (has_mask ? __ldg(pair_mask + pr0) : 1.0f) : 0.0f;
    const float m1 = (pr1 != ~0ull) ? (has_mask ? __ldg(pair_mask + pr1) : 1.0f) : 0.0f;

    constexpr int LDT = 72; // 64 + 8 padding for bank-free transpose
    u16 *Ta = Xs;
    const int b_n = (lane & 7) + ((lane >> 4) << 3);
    const int b_k = ((lane >> 3) & 1) * 8;

    // Steps 0..7: a_ch[0..127], Steps 8..15: b_ch[0..127], Steps 16..19: t2[0..127] (32 cols/step)
    for (int step = 0; step < 20; ++step) {
        const int st = step & 1;
        if (step > 0) {
            cp_async_wait<0>();
            __syncthreads();
            if (step + 1 < 20) issue(step + 1, st ^ 1);
        }

        float p[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float q[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            u32 f0[4], f1[4];
            ldsm4(f0, W0s[st] + sw128(b_n, ks * 16 + b_k));
            mma_m16n8k16_bf16(p[0], xa[ks], f0[0], f0[1]);
            mma_m16n8k16_bf16(p[1], xa[ks], f0[2], f0[3]);
            ldsm4(f1, W1s[st] + sw128(b_n, ks * 16 + b_k));
            mma_m16n8k16_bf16(q[0], xa[ks], f1[0], f1[1]);
            mma_m16n8k16_bf16(q[1], xa[ks], f1[2], f1[3]);
        }

        if (step < 16) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int ch0 = nt * 8 + tig * 2;
                Ta[(ch0 + 0) * LDT + lr0] = f32_to_bf16_rne(p[nt][0] * sigm_fast_f(q[nt][0]) * m0);
                Ta[(ch0 + 1) * LDT + lr0] = f32_to_bf16_rne(p[nt][1] * sigm_fast_f(q[nt][1]) * m0);
                Ta[(ch0 + 0) * LDT + lr1] = f32_to_bf16_rne(p[nt][2] * sigm_fast_f(q[nt][2]) * m1);
                Ta[(ch0 + 1) * LDT + lr1] = f32_to_bf16_rne(p[nt][3] * sigm_fast_f(q[nt][3]) * m1);
            }
            __syncthreads();
            u16 *dst_base = (step < 8) ? a_ch : b_ch;
            const int ch_base = (step & 7) * 16;
            // 16 channels x 8 uint4 (8 BF16 each) = 128 threads -> 1 uint4 per thread!
            const int ch = tid >> 3;
            const int r8 = (tid & 7) * 8;
            if (row0 + (u64)r8 + 8ull <= plane) {
                *reinterpret_cast<uint4 *>(dst_base + (u64)(ch_base + ch) * plane + row0 + (u64)r8) =
                    *reinterpret_cast<const uint4 *>(Ta + ch * LDT + r8);
            } else {
                for (int e = 0; e < 8; ++e) {
                    if (row0 + (u64)(r8 + e) < plane) {
                        dst_base[(u64)(ch_base + ch) * plane + row0 + (u64)(r8 + e)] = Ta[ch * LDT + r8 + e];
                    }
                }
            }
        } else {
            const int c_base = (step - 16) * 32;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const u64 c0 = (u64)(c_base + nt * 8 + tig * 2);
                const u64 c1 = (u64)(c_base + 16 + nt * 8 + tig * 2);
                if (pr0 != ~0ull) {
                    *reinterpret_cast<u32 *>(t2 + pr0 * 128ull + c0) = pack_bf16x2(p[nt][0], p[nt][1]);
                    *reinterpret_cast<u32 *>(t2 + pr0 * 128ull + c1) = pack_bf16x2(q[nt][0], q[nt][1]);
                }
                if (pr1 != ~0ull) {
                    *reinterpret_cast<u32 *>(t2 + pr1 * 128ull + c0) = pack_bf16x2(p[nt][2], p[nt][3]);
                    *reinterpret_cast<u32 *>(t2 + pr1 * 128ull + c1) = pack_bf16x2(q[nt][2], q[nt][3]);
                }
            }
        }
    }
}

// ============================================================================
// 4. Fused TriMul Output (C=128, BF16 Tensor Cores)
//    z += (LN_out(o_ch_T) @ W_pout^T) * sigmoid(t2)
// ============================================================================

extern "C" __global__ void __launch_bounds__(128, 2) fused_tri_mul_out_bf16_c128(
    const float * __restrict__ o_ch,  // [128, Tp*Tp] F32 channel-major
    const float * __restrict__ cn_w,  // [128]
    const float * __restrict__ cn_b,  // [128]
    const u16 * __restrict__ W_pout,  // [128, 128] BF16
    const u16 * __restrict__ t2,      // [T*T, 128] BF16
    float * __restrict__ z,           // [T*T, 128] F32 in-place residual
    u32 T,
    u32 Tp,
    float eps,
    u32 ln_flags
) {
    // Phase 1 SMEM: Ps[128*36] f32 (18.4KB) + Xs[64*128] bf16 (16.4KB) = 34.8KB
    // Phase 2 SMEM: Ws[2][16*128] bf16 (8.2KB) aliases Ps!
    __shared__ __align__(16) u16 Xs[64 * 128];
    __shared__ __align__(16) float Ps[128 * 36];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const u64 TT = (u64)T * (u64)T;
    const u64 plane = (u64)Tp * (u64)Tp;
    const u64 row0 = (u64)blockIdx.x * 64ull;
    const bool has_w = (ln_flags & 1u) != 0u;
    const bool has_b = (ln_flags & 2u) != 0u;

    const int c4 = lane * 4;
    const float4 wv = has_w ? __ldg(reinterpret_cast<const float4 *>(cn_w + c4)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 bv = has_b ? __ldg(reinterpret_cast<const float4 *>(cn_b + c4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    // Phase 1: Transpose & center-LayerNorm 64 rows in two 32-row halves
    for (int half = 0; half < 2; ++half) {
        const u64 r_base = row0 + (u64)(half * 32);
        // Load 128 channels x 32 rows = 4096 floats -> 32 floats/thread
        const int r_loc = tid & 31;
        const u64 g_row = r_base + (u64)r_loc;
        u64 p_off = 0ull;
        const bool r_ok = (g_row < TT);
        if (r_ok) {
            const u32 ri = (u32)g_row / T;
            const u32 rj = (u32)g_row - ri * T;
            p_off = (u64)ri * Tp + rj;
        }
        #pragma unroll
        for (int c_it = 0; c_it < 32; ++c_it) {
            const int ch = (tid >> 5) + c_it * 4;
            Ps[ch * 36 + r_loc] = r_ok ? __ldg(o_ch + (u64)ch * plane + p_off) : 0.0f;
        }
        __syncthreads();

        // Each warp normalizes 8 rows
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int r_loc2 = warp + b * 4;
            const int r_xs = half * 32 + r_loc2;
            const float v0 = Ps[(c4 + 0) * 36 + r_loc2];
            const float v1 = Ps[(c4 + 1) * 36 + r_loc2];
            const float v2 = Ps[(c4 + 2) * 36 + r_loc2];
            const float v3 = Ps[(c4 + 3) * 36 + r_loc2];
            float s = (v0 + v1) + (v2 + v3);
            s = warp_sum(s);
            const float mean = s * (1.0f / 128.0f);
            const float d0 = v0 - mean;
            const float d1 = v1 - mean;
            const float d2 = v2 - mean;
            const float d3 = v3 - mean;
            float q = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
            q = warp_sum(q);
            const float inv = rsqrtf(q * (1.0f / 128.0f) + eps);
            uint2 pk;
            pk.x = pack_bf16x2(d0 * inv * wv.x + bv.x, d1 * inv * wv.y + bv.y);
            pk.y = pack_bf16x2(d2 * inv * wv.z + bv.z, d3 * inv * wv.w + bv.w);
            *reinterpret_cast<uint2 *>(Xs + sw128(r_xs, c4)) = pk;
        }
        __syncthreads();
    }

    u32 xa[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldsm4(xa[ks], Xs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
    }

    // Phase 2: Stream W_pout[128, 128] in 8 chunks of 16 rows into Ws[2][16*128] (reusing Ps)
    u16 *Ws0 = reinterpret_cast<u16 *>(Ps);
    u16 *Ws1 = Ws0 + 16 * 128;

    auto issue_w = [&](int j, int st) {
        u16 *dst = (st == 0) ? Ws0 : Ws1;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int t = it * 128 + tid;
            const int nn = t >> 4;
            const int ck = (t & 15) << 3;
            cp_async_cg_16(dst + sw128(nn, ck), W_pout + ((u64)(j * 16 + nn) * 128ull) + (u64)ck, true);
        }
        cp_async_commit();
    };

    issue_w(0, 0);
    cp_async_wait<0>();
    __syncthreads();
    issue_w(1, 1);

    const int b_n = (lane & 7) + ((lane >> 4) << 3);
    const int b_k = ((lane >> 3) & 1) * 8;
    const u64 r0 = row0 + (u64)(warp * 16 + (lane >> 2));
    const u64 r1 = r0 + 8ull;
    const int tig = lane & 3;

    for (int j = 0; j < 8; ++j) {
        const int st = j & 1;
        if (j > 0) {
            cp_async_wait<0>();
            __syncthreads();
            if (j + 1 < 8) issue_w(j + 1, st ^ 1);
        }
        const u16 *Wcur = (st == 0) ? Ws0 : Ws1;
        float out[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            u32 fw[4];
            ldsm4(fw, Wcur + sw128(b_n, ks * 16 + b_k));
            mma_m16n8k16_bf16(out[0], xa[ks], fw[0], fw[1]);
            mma_m16n8k16_bf16(out[1], xa[ks], fw[2], fw[3]);
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const u64 c = (u64)(j * 16 + nt * 8 + tig * 2);
            if (r0 < TT) {
                const u32 g_pk = *reinterpret_cast<const u32 *>(t2 + r0 * 128ull + c);
                const float g0 = sigm_fast_f(bf16_to_f32((u16)(g_pk & 0xffffu)));
                const float g1 = sigm_fast_f(bf16_to_f32((u16)(g_pk >> 16)));
                float2 zv = *reinterpret_cast<const float2 *>(z + r0 * 128ull + c);
                zv.x += out[nt][0] * g0;
                zv.y += out[nt][1] * g1;
                *reinterpret_cast<float2 *>(z + r0 * 128ull + c) = zv;
            }
            if (r1 < TT) {
                const u32 g_pk = *reinterpret_cast<const u32 *>(t2 + r1 * 128ull + c);
                const float g0 = sigm_fast_f(bf16_to_f32((u16)(g_pk & 0xffffu)));
                const float g1 = sigm_fast_f(bf16_to_f32((u16)(g_pk >> 16)));
                float2 zv = *reinterpret_cast<const float2 *>(z + r1 * 128ull + c);
                zv.x += out[nt][2] * g0;
                zv.y += out[nt][3] * g1;
                *reinterpret_cast<float2 *>(z + r1 * 128ull + c) = zv;
            }
        }
    }
}

// ============================================================================
// 5. Double-Buffered cp.async BF16 Triangle Attention (QKVG packed, [H,T,stride] bias)
// ============================================================================

template <int DP>
__device__ __forceinline__ void tri_attn_qkvg_bf16_run(
    const u16 * __restrict__ QKVG, // [T*T, 4*HD] BF16
    const u16 * __restrict__ B,    // [H, T, stride] BF16
    const float * __restrict__ pair_mask,
    u16 * __restrict__ O,          // [T*T, HD] BF16
    u32 T,
    u32 H,
    u32 D,
    u32 stride,
    u32 starting,
    u32 has_mask,
    float scale
) {
    constexpr int LDD = DP + 8;
    constexpr int LDB = 36;
    __shared__ __align__(16) u16 Ks[2][32 * LDD];
    __shared__ __align__(16) u16 Vs[2][32 * LDD];
    __shared__ __align__(16) float Bs[2][64 * LDB];

    const u32 tid = threadIdx.x;
    const u32 sg = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 fixed_pos = blockIdx.y;
    const u32 h = blockIdx.z;
    if (fixed_pos >= T || h >= H) return;

    const u64 hd = (u64)H * D;
    const u64 row4 = hd * 4ull;
    const int q_block = (int)blockIdx.x * 64;
    const int warp_row0 = (int)(sg * 16u);
    const int qp0 = q_block + warp_row0 + (int)(lane >> 2);
    const int qp1 = qp0 + 8;
    const float scale_log2e = scale * LOG2E_F;

    const u64 q_stride = (starting != 0u) ? row4 : ((u64)T * row4);
    const u64 q_row0_off = (starting != 0u)
        ? (((u64)fixed_pos * T + (u64)min(qp0, (int)T - 1)) * row4 + (u64)h * D)
        : (((u64)min(qp0, (int)T - 1) * T + fixed_pos) * row4 + (u64)h * D);

    // Load Q (BF16) -> scaled BF16x2 A-fragments
    u32 qa[DP / 16][4];
    {
        const int tig = (int)(lane & 3u);
        const bool ok0 = (qp0 < (int)T);
        const bool ok1 = (qp1 < (int)T);
        const u16 *p0 = QKVG + q_row0_off;
        const u16 *p1 = p0 + 8ull * q_stride;
        #pragma unroll
        for (int ks = 0; ks < DP / 16; ++ks) {
            const int e = ks * 16 + tig * 2;
            const float q0a = (ok0 && e + 0 < (int)D) ? bf16_to_f32(__ldg(p0 + e + 0)) * scale_log2e : 0.0f;
            const float q0b = (ok0 && e + 1 < (int)D) ? bf16_to_f32(__ldg(p0 + e + 1)) * scale_log2e : 0.0f;
            const float q1a = (ok1 && e + 0 < (int)D) ? bf16_to_f32(__ldg(p1 + e + 0)) * scale_log2e : 0.0f;
            const float q1b = (ok1 && e + 1 < (int)D) ? bf16_to_f32(__ldg(p1 + e + 1)) * scale_log2e : 0.0f;
            const float q0c = (ok0 && e + 8 < (int)D) ? bf16_to_f32(__ldg(p0 + e + 8)) * scale_log2e : 0.0f;
            const float q0d = (ok0 && e + 9 < (int)D) ? bf16_to_f32(__ldg(p0 + e + 9)) * scale_log2e : 0.0f;
            const float q1c = (ok1 && e + 8 < (int)D) ? bf16_to_f32(__ldg(p1 + e + 8)) * scale_log2e : 0.0f;
            const float q1d = (ok1 && e + 9 < (int)D) ? bf16_to_f32(__ldg(p1 + e + 9)) * scale_log2e : 0.0f;
            qa[ks][0] = pack_bf16x2(q0a, q0b);
            qa[ks][1] = pack_bf16x2(q1a, q1b);
            qa[ks][2] = pack_bf16x2(q0c, q0d);
            qa[ks][3] = pack_bf16x2(q1c, q1d);
        }
    }

    const u16 *B_h = B + (u64)h * T * stride;
    const bool use_cp_kv = (D == (u32)DP) && ((D & 7u) == 0u);

    auto load_tile = [&](u32 k0, int st) {
        if (use_cp_kv) {
            // 32 keys x (DP/8) chunks of 8 BF16 (16B) via cp.async!
            constexpr u32 C_PER_ROW = (u32)(DP / 8);
            constexpr u32 TOTAL_C = 32u * C_PER_ROW;
            for (u32 u = tid; u < TOTAL_C; u += 128u) {
                const u32 kk = u / C_PER_ROW;
                const u32 d = (u - kk * C_PER_ROW) * 8u;
                const u32 k = k0 + kk;
                const bool ok = (k < T);
                const u64 base = ok
                    ? ((starting != 0u)
                        ? (((u64)fixed_pos * T + k) * row4 + (u64)h * D + d)
                        : (((u64)k * T + fixed_pos) * row4 + (u64)h * D + d))
                    : 0ull;
                cp_async_cg_16(Ks[st] + kk * LDD + d, QKVG + base + hd, ok);
                cp_async_cg_16(Vs[st] + kk * LDD + d, QKVG + base + 2ull * hd, ok);
            }
            cp_async_commit();
        } else {
            for (u32 u = tid; u < 32u * (u32)DP; u += 128u) {
                const u32 kk = u / (u32)DP;
                const u32 d = u - kk * (u32)DP;
                const u32 k = k0 + kk;
                u16 kv = 0u, vv = 0u;
                if (k < T && d < D) {
                    const u64 base = (starting != 0u)
                        ? (((u64)fixed_pos * T + k) * row4 + (u64)h * D + d)
                        : (((u64)k * T + fixed_pos) * row4 + (u64)h * D + d);
                    kv = __ldg(QKVG + base + hd);
                    vv = __ldg(QKVG + base + 2ull * hd);
                }
                Ks[st][kk * LDD + d] = kv;
                Vs[st][kk * LDD + d] = vv;
            }
        }
        // Coalesced bias load from [H, T, stride] BF16 (always contiguous along k!)
        for (u32 u = tid; u < 64u * 32u; u += 128u) {
            const u32 rq = u >> 5;
            const u32 kk = u & 31u;
            const int qp = q_block + (int)rq;
            const u32 k = k0 + kk;
            float bv = -INFINITY_F;
            if (qp < (int)T && k < T) {
                const float m_val = (has_mask != 0u)
                    ? __ldg(pair_mask + ((starting != 0u) ? ((u64)fixed_pos * T + k) : ((u64)k * T + fixed_pos)))
                    : 1.0f;
                bv = (m_val > 0.0f) ? (bf16_to_f32(__ldg(B_h + (u64)qp * stride + k)) * LOG2E_F) : -INFINITY_F;
            }
            Bs[st][rq * LDB + kk] = bv;
        }
    };

    float o[DP / 8][4];
    #pragma unroll
    for (int et = 0; et < DP / 8; ++et) {
        o[et][0] = 0.0f; o[et][1] = 0.0f; o[et][2] = 0.0f; o[et][3] = 0.0f;
    }
    float m0 = -INFINITY_F, m1 = -INFINITY_F, l0 = 0.0f, l1 = 0.0f;

    const u32 n_tiles = (T + 31u) >> 5;
    load_tile(0u, 0);
    if (use_cp_kv) cp_async_wait<0>();
    __syncthreads();

    for (u32 ti = 0; ti < n_tiles; ++ti) {
        const int st = (int)(ti & 1u);
        if (ti + 1u < n_tiles) {
            load_tile((ti + 1u) * 32u, st ^ 1);
        }
        fa2_tile_step_bf16<DP, LDD, LDB>(qa, Ks[st], Vs[st], Bs[st], warp_row0, o, m0, m1, l0, l1, (int)lane);
        if (ti + 1u < n_tiles) {
            if (use_cp_kv) cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Store gated BF16 output
    const int tig = (int)(lane & 3u);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const bool ok0 = (qp0 < (int)T);
    const bool ok1 = (qp1 < (int)T);
    const u16 *g0 = QKVG + q_row0_off + 3ull * hd;
    const u16 *g1 = g0 + 8ull * q_stride;
    const u64 o_stride = (starting != 0u) ? hd : ((u64)T * hd);
    const u64 o_row0_off = (starting != 0u)
        ? (((u64)fixed_pos * T + (u64)min(qp0, (int)T - 1)) * hd + (u64)h * D)
        : (((u64)min(qp0, (int)T - 1) * T + fixed_pos) * hd + (u64)h * D);
    u16 *o0 = O + o_row0_off;
    u16 *o1 = o0 + 8ull * o_stride;

    #pragma unroll
    for (int et = 0; et < DP / 8; ++et) {
        const int e = et * 8 + tig * 2;
        if (ok0 && e + 0 < (int)D) o0[e + 0] = f32_to_bf16_rne(sigm_fast_f(bf16_to_f32(__ldg(g0 + e + 0))) * (o[et][0] * inv0));
        if (ok0 && e + 1 < (int)D) o0[e + 1] = f32_to_bf16_rne(sigm_fast_f(bf16_to_f32(__ldg(g0 + e + 1))) * (o[et][1] * inv0));
        if (ok1 && e + 0 < (int)D) o1[e + 0] = f32_to_bf16_rne(sigm_fast_f(bf16_to_f32(__ldg(g1 + e + 0))) * (o[et][2] * inv1));
        if (ok1 && e + 1 < (int)D) o1[e + 1] = f32_to_bf16_rne(sigm_fast_f(bf16_to_f32(__ldg(g1 + e + 1))) * (o[et][3] * inv1));
    }
}

extern "C" __global__ void __launch_bounds__(128, 2) tri_attn_qkvg_bf16_d32(
    const u16 * __restrict__ QKVG,
    const u16 * __restrict__ B,
    const float * __restrict__ pair_mask,
    u16 * __restrict__ O,
    u32 T, u32 H, u32 D, u32 stride, u32 starting, u32 has_mask, float scale
) {
    tri_attn_qkvg_bf16_run<32>(QKVG, B, pair_mask, O, T, H, D, stride, starting, has_mask, scale);
}

extern "C" __global__ void __launch_bounds__(128, 2) tri_attn_qkvg_bf16_d64(
    const u16 * __restrict__ QKVG,
    const u16 * __restrict__ B,
    const float * __restrict__ pair_mask,
    u16 * __restrict__ O,
    u32 T, u32 H, u32 D, u32 stride, u32 starting, u32 has_mask, float scale
) {
    tri_attn_qkvg_bf16_run<64>(QKVG, B, pair_mask, O, T, H, D, stride, starting, has_mask, scale);
}

#else

// Fallback stubs for sm < 80 (never dispatched on sm < 80; guarded by cc_major >= 8 on host)
extern "C" __global__ void fused_pair_transition_bf16_c128(
    float *x, const float *ln_w, const float *ln_b, const u16 *W1, const u16 *W2, const u16 *W3,
    u32 rows, u32 I, float eps, u32 ln_flags
) { (void)x; (void)ln_w; (void)ln_b; (void)W1; (void)W2; (void)W3; (void)rows; (void)I; (void)eps; (void)ln_flags; }

extern "C" __global__ void fused_tri_mul_in_bf16_c128(
    const float *z, const float *pair_mask, const float *ln_w, const float *ln_b,
    const u16 *W_pin, const u16 *W_gin, const u16 *W_gout,
    u16 *a_ch, u16 *b_ch, u16 *t2, u32 T, u32 Tp, float eps, u32 flags
) { (void)z; (void)pair_mask; (void)ln_w; (void)ln_b; (void)W_pin; (void)W_gin; (void)W_gout; (void)a_ch; (void)b_ch; (void)t2; (void)T; (void)Tp; (void)eps; (void)flags; }

extern "C" __global__ void fused_tri_mul_out_bf16_c128(
    const float *o_ch, const float *cn_w, const float *cn_b, const u16 *W_pout, const u16 *t2,
    float *z, u32 T, u32 Tp, float eps, u32 ln_flags
) { (void)o_ch; (void)cn_w; (void)cn_b; (void)W_pout; (void)t2; (void)z; (void)T; (void)Tp; (void)eps; (void)ln_flags; }

extern "C" __global__ void tri_attn_qkvg_bf16_d32(
    const u16 *QKVG, const u16 *B, const float *pair_mask, u16 *O,
    u32 T, u32 H, u32 D, u32 stride, u32 starting, u32 has_mask, float scale
) { (void)QKVG; (void)B; (void)pair_mask; (void)O; (void)T; (void)H; (void)D; (void)stride; (void)starting; (void)has_mask; (void)scale; }

extern "C" __global__ void tri_attn_qkvg_bf16_d64(
    const u16 *QKVG, const u16 *B, const float *pair_mask, u16 *O,
    u32 T, u32 H, u32 D, u32 stride, u32 starting, u32 has_mask, float scale
) { (void)QKVG; (void)B; (void)pair_mask; (void)O; (void)T; (void)H; (void)D; (void)stride; (void)starting; (void)has_mask; (void)scale; }

#endif

// ============================================================================
// 6. Ada / Hopper / Blackwell (sm_89+) FP8 e4m3 m16n8k32 Tensor Core Kernels
//    Zero-header NVRTC inline PTX (following colabfold-cuda/af3/src/fp8kern.cuh
//    and dev/af3.md accuracy lessons):
//    - Hybrid SwiGLU Transition (W1/W2 in e4m3, SwiGLU + W3 in BF16)
//    - TriMul Input in e4m3 + e4m3 output gate t2 inside t2's own buffer
//    - TriMul Output decoding e4m3 t2 (skipping gridIn8 FP8 per dev/af3.md)
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890

#define FP8_XN_SCALE 16.0f

__device__ __forceinline__ u16 cvt_f32x2_to_e4m3x2(float lo, float hi) {
    u16 r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ float2 cvt_e4m3x2_to_f32x2(u16 x) {
    u32 h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(x));
    return make_float2(f16_to_f32((u16)(h2 & 0xffffu)), f16_to_f32((u16)(h2 >> 16)));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(float d[4], const u32 a[4], u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
}

// Bank-conflict-free XOR swizzle for [R][128] u8 (e4m3) SMEM (128B/row = 8 chunks of 16B)
__device__ __forceinline__ int swx8(int r, int c) {
    return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15);
}

__device__ __forceinline__ void ldA8(u32 xa[4], const u8 *Xs, int r0, int ks, int lane) {
    ldsm4(xa, Xs + swx8(r0 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}

__device__ __forceinline__ void ldB8(u32 fb[4], const u8 *Ws, int n0, int ks, int lane) {
    const int n = n0 + (lane & 7) + ((lane >> 4) << 3);
    ldsm4(fb, Ws + swx8(n, ks * 32 + ((lane >> 3) & 1) * 16));
}

// Single-block GPU quantizer: BF16 [N, K] -> e4m3 [N, K] with power-of-two per-tensor scale.
// Writes *alpha_out = 1.0f / (FP8_XN_SCALE * w_scale). Zero host sync required.
extern "C" __global__ void bf16_to_e4m3_tensor(
    const u16 * __restrict__ W,
    u8 * __restrict__ W8,
    float * __restrict__ alpha_out,
    u32 n_elems
) {
    __shared__ float smax[8];
    const u32 tid = threadIdx.x;
    const u32 nt = blockDim.x;
    float mx = 0.0f;
    for (u32 i = tid; i < n_elems; i += nt) {
        mx = fmaxf(mx, fabsf(bf16_to_f32(__ldg(W + i))));
    }
    mx = warp_max(mx);
    if ((tid & 31u) == 0u) smax[tid >> 5] = mx;
    __syncthreads();
    if (tid < 32u) {
        float wv = (tid < ((nt + 31u) >> 5)) ? smax[tid] : 0.0f;
        wv = warp_max(wv);
        if (tid == 0u) smax[0] = wv;
    }
    __syncthreads();

    const float max_abs = fmaxf(smax[0], 1.0e-12f);
    const float w_scale = exp2f(floorf(log2f(448.0f / max_abs)));
    if (tid == 0u) {
        *alpha_out = 1.0f / (FP8_XN_SCALE * w_scale);
    }

    const u32 n2 = n_elems >> 1;
    for (u32 i = tid; i < n2; i += nt) {
        const float v0 = bf16_to_f32(__ldg(W + 2u * i + 0u)) * w_scale;
        const float v1 = bf16_to_f32(__ldg(W + 2u * i + 1u)) * w_scale;
        reinterpret_cast<u16 *>(W8)[i] = cvt_f32x2_to_e4m3x2(v0, v1);
    }
    if ((n_elems & 1u) != 0u && tid == 0u) {
        const float v0 = bf16_to_f32(__ldg(W + n_elems - 1u)) * w_scale;
        const u16 pk = cvt_f32x2_to_e4m3x2(v0, 0.0f);
        W8[n_elems - 1u] = (u8)(pk & 0xffu);
    }
}

template <typename RowOf>
__device__ __forceinline__ void ln_f32_to_smem_e4m3_c128(
    const float * __restrict__ x,
    RowOf row_of,
    const float * __restrict__ ln_w,
    const float * __restrict__ ln_b,
    bool has_w,
    bool has_b,
    float eps,
    u8 *Xs,
    int warp,
    int lane
) {
    const int c4 = lane * 4;
    const float4 wv = has_w ? __ldg(reinterpret_cast<const float4 *>(ln_w + c4)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 bv = has_b ? __ldg(reinterpret_cast<const float4 *>(ln_b + c4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    #pragma unroll
    for (int b = 0; b < 16; ++b) {
        const int r = warp + b * 4;
        const u64 row = row_of(r);
        float4 v = (row != ~0ull)
            ? __ldg(reinterpret_cast<const float4 *>(x + row * 128ull + (u64)c4))
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float s = (v.x + v.y) + (v.z + v.w);
        s = warp_sum(s);
        const float mean = s * (1.0f / 128.0f);
        const float d0 = v.x - mean;
        const float d1 = v.y - mean;
        const float d2 = v.z - mean;
        const float d3 = v.w - mean;
        float q = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
        q = warp_sum(q);
        const float inv = rsqrtf(q * (1.0f / 128.0f) + eps);
        const float y0 = (d0 * inv * wv.x + bv.x) * FP8_XN_SCALE;
        const float y1 = (d1 * inv * wv.y + bv.y) * FP8_XN_SCALE;
        const float y2 = (d2 * inv * wv.z + bv.z) * FP8_XN_SCALE;
        const float y3 = (d3 * inv * wv.w + bv.w) * FP8_XN_SCALE;
        const u16 e01 = cvt_f32x2_to_e4m3x2(y0, y1);
        const u16 e23 = cvt_f32x2_to_e4m3x2(y2, y3);
        *reinterpret_cast<u32 *>(Xs + swx8(r, c4)) = (u32)e01 | ((u32)e23 << 16);
    }
}

// Hybrid FP8 SwiGLU Transition (C=128):
//   W1, W2 in e4m3 (m16n8k32), SwiGLU in FP32 -> BF16, W3 in BF16 (m16n8k16).
extern "C" __global__ void __launch_bounds__(128, 2) fused_pair_transition_fp8_hybrid_c128(
    float * __restrict__ x,          // [rows, 128]
    const float * __restrict__ ln_w, // [128]
    const float * __restrict__ ln_b, // [128]
    const u8 * __restrict__ W1_8,    // [I, 128] e4m3
    const float * __restrict__ alpha1_ptr,
    const u8 * __restrict__ W2_8,    // [I, 128] e4m3
    const float * __restrict__ alpha2_ptr,
    const u16 * __restrict__ W3,     // [128, I] BF16
    u32 rows,
    u32 I,
    float eps,
    u32 ln_flags
) {
    // SMEM: Xs[64*128] u8 (8KB) + 2 stages * (W1[16*128] u8 2KB + W2[16*128] u8 2KB + W3[128*16] u16 4KB) (16KB) = 24KB!
    __shared__ __align__(16) u8 Xs[64 * 128];
    __shared__ __align__(16) u8 W1s[2][16 * 128];
    __shared__ __align__(16) u8 W2s[2][16 * 128];
    __shared__ __align__(16) u16 W3s[2][128 * 16];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const u64 row0 = (u64)blockIdx.x * 64ull;
    const int chunks = (int)(I >> 4);
    const float alpha1 = __ldg(alpha1_ptr);
    const float alpha2 = __ldg(alpha2_ptr);

    auto issue = [&](int j, int st) {
        // 16 rows x 8 chunks of 16B = 128 chunks -> 1 chunk/thread!
        const int nn8 = tid >> 3;
        const int ck8 = (tid & 7) << 4;
        const u64 g_off8 = ((u64)(j * 16 + nn8) * 128ull) + (u64)ck8;
        cp_async_cg_16(W1s[st] + swx8(nn8, ck8), W1_8 + g_off8, true);
        cp_async_cg_16(W2s[st] + swx8(nn8, ck8), W2_8 + g_off8, true);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int t = it * 128 + tid;
            const int nn = t >> 1;
            const int ck = (t & 1) << 3;
            cp_async_cg_16(W3s[st] + sw16(nn, ck), W3 + (u64)nn * (u64)I + (u64)(j * 16 + ck), true);
        }
        cp_async_commit();
    };

    issue(0, 0);
    ln_f32_to_smem_e4m3_c128(
        x,
        [&](int r) -> u64 { const u64 gr = row0 + (u64)r; return (gr < (u64)rows) ? gr : ~0ull; },
        ln_w, ln_b, (ln_flags & 1u) != 0u, (ln_flags & 2u) != 0u, eps, Xs, warp, lane
    );
    cp_async_wait<0>();
    __syncthreads();
    if (1 < chunks) issue(1, 1);

    u32 xa[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        ldA8(xa[ks], Xs, warp * 16, ks, lane);
    }

    float acc[16][4];
    #pragma unroll
    for (int et = 0; et < 16; ++et) {
        acc[et][0] = 0.0f; acc[et][1] = 0.0f; acc[et][2] = 0.0f; acc[et][3] = 0.0f;
    }

    const int b_n = (lane & 7) + ((lane >> 4) << 3);
    const int b_k = ((lane >> 3) & 1) * 8;

    for (int j = 0; j < chunks; ++j) {
        const int st = j & 1;
        if (j > 0) {
            cp_async_wait<0>();
            __syncthreads();
            if (j + 1 < chunks) issue(j + 1, st ^ 1);
        }

        float ha[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float hb[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            u32 f1[4], f2[4];
            ldB8(f1, W1s[st], 0, ks, lane);
            mma_m16n8k32_e4m3(ha[0], xa[ks], f1[0], f1[1]);
            mma_m16n8k32_e4m3(ha[1], xa[ks], f1[2], f1[3]);
            ldB8(f2, W2s[st], 0, ks, lane);
            mma_m16n8k32_e4m3(hb[0], xa[ks], f2[0], f2[1]);
            mma_m16n8k32_e4m3(hb[1], xa[ks], f2[2], f2[3]);
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            ha[nt][0] *= alpha1; ha[nt][1] *= alpha1; ha[nt][2] *= alpha1; ha[nt][3] *= alpha1;
            hb[nt][0] *= alpha2; hb[nt][1] *= alpha2; hb[nt][2] *= alpha2; hb[nt][3] *= alpha2;
        }

        // SwiGLU in FP32 -> BF16 A-fragment -> BF16 W3 MMA
        u32 pa[4];
        pa[0] = pack_bf16x2(ha[0][0] * sigm_fast_f(ha[0][0]) * hb[0][0], ha[0][1] * sigm_fast_f(ha[0][1]) * hb[0][1]);
        pa[1] = pack_bf16x2(ha[0][2] * sigm_fast_f(ha[0][2]) * hb[0][2], ha[0][3] * sigm_fast_f(ha[0][3]) * hb[0][3]);
        pa[2] = pack_bf16x2(ha[1][0] * sigm_fast_f(ha[1][0]) * hb[1][0], ha[1][1] * sigm_fast_f(ha[1][1]) * hb[1][1]);
        pa[3] = pack_bf16x2(ha[1][2] * sigm_fast_f(ha[1][2]) * hb[1][2], ha[1][3] * sigm_fast_f(ha[1][3]) * hb[1][3]);

        #pragma unroll
        for (int et = 0; et < 16; et += 2) {
            u32 f3[4];
            ldsm4(f3, W3s[st] + sw16(et * 8 + b_n, b_k));
            mma_m16n8k16_bf16(acc[et], pa, f3[0], f3[1]);
            mma_m16n8k16_bf16(acc[et + 1], pa, f3[2], f3[3]);
        }
    }

    const u64 r0 = row0 + (u64)(warp * 16 + (lane >> 2));
    const u64 r1 = r0 + 8ull;
    const int tig = lane & 3;
    #pragma unroll
    for (int et = 0; et < 16; ++et) {
        const u64 c = (u64)(et * 8 + tig * 2);
        if (r0 < (u64)rows) {
            float2 cur = *reinterpret_cast<const float2 *>(x + r0 * 128ull + c);
            cur.x += acc[et][0];
            cur.y += acc[et][1];
            *reinterpret_cast<float2 *>(x + r0 * 128ull + c) = cur;
        }
        if (r1 < (u64)rows) {
            float2 cur = *reinterpret_cast<const float2 *>(x + r1 * 128ull + c);
            cur.x += acc[et][2];
            cur.y += acc[et][3];
            *reinterpret_cast<float2 *>(x + r1 * 128ull + c) = cur;
        }
    }
}

// FP8 e4m3 TriMul Input (C=128):
//   LN(z) -> e4m3, p_in/g_in/g_out on m16n8k32 e4m3, t2 stored as e4m3 inside t2's own buffer!
extern "C" __global__ void __launch_bounds__(128, 2) fused_tri_mul_in_fp8_c128(
    const float * __restrict__ z,          // [T*T, 128]
    const float * __restrict__ pair_mask,  // [T*T] or dummy
    const float * __restrict__ ln_w,       // [128]
    const float * __restrict__ ln_b,       // [128]
    const u8 * __restrict__ W_pin8,        // [256, 128] e4m3
    const float * __restrict__ alpha_pin_ptr,
    const u8 * __restrict__ W_gin8,        // [256, 128] e4m3
    const float * __restrict__ alpha_gin_ptr,
    const u8 * __restrict__ W_gout8,       // [128, 128] e4m3
    const float * __restrict__ alpha_gout_ptr,
    u16 * __restrict__ a_ch,               // [128, Tp*Tp] BF16
    u16 * __restrict__ b_ch,               // [128, Tp*Tp] BF16
    u8 * __restrict__ t2_e4m3,             // [T*T, 128] e4m3 (stored in t2's own buffer!)
    u32 T,
    u32 Tp,
    float eps,
    u32 flags
) {
    // SMEM: Xs[64*128] u8 (8KB, reused as Ta[16*72] u16 = 2.3KB) + 2 stages * (W0[16*128] + W1[16*128]) u8 (8KB) = 16KB!
    __shared__ __align__(16) u8 Xs[64 * 128];
    __shared__ __align__(16) u8 W0s[2][16 * 128];
    __shared__ __align__(16) u8 W1s[2][16 * 128];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const u64 plane = (u64)Tp * (u64)Tp;
    const u64 row0 = (u64)blockIdx.x * 64ull;
    const bool has_mask = (flags & 4u) != 0u;
    const float alpha_pin = __ldg(alpha_pin_ptr);
    const float alpha_gin = __ldg(alpha_gin_ptr);
    const float alpha_gout = __ldg(alpha_gout_ptr);

    auto pair_of = [&](u64 q) -> u64 {
        if (q >= plane) return ~0ull;
        const u32 u = (u32)q;
        const u32 i = u / Tp;
        const u32 j = u - i * Tp;
        return (i < T && j < T) ? ((u64)i * T + j) : ~0ull;
    };

    auto issue = [&](int step, int st) {
        const int nn = tid >> 3;
        const int ck = (tid & 7) << 4;
        if (step < 16) {
            const u64 g_off = ((u64)(step * 16 + nn) * 128ull) + (u64)ck;
            cp_async_cg_16(W0s[st] + swx8(nn, ck), W_pin8 + g_off, true);
            cp_async_cg_16(W1s[st] + swx8(nn, ck), W_gin8 + g_off, true);
        } else {
            const int j2 = step - 16;
            cp_async_cg_16(W0s[st] + swx8(nn, ck), W_gout8 + ((u64)(j2 * 32 + nn) * 128ull) + (u64)ck, true);
            cp_async_cg_16(W1s[st] + swx8(nn, ck), W_gout8 + ((u64)(j2 * 32 + 16 + nn) * 128ull) + (u64)ck, true);
        }
        cp_async_commit();
    };

    issue(0, 0);
    ln_f32_to_smem_e4m3_c128(
        z,
        [&](int r) -> u64 { return pair_of(row0 + (u64)r); },
        ln_w, ln_b, (flags & 1u) != 0u, (flags & 2u) != 0u, eps, Xs, warp, lane
    );
    cp_async_wait<0>();
    __syncthreads();
    issue(1, 1);

    u32 xa[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        ldA8(xa[ks], Xs, warp * 16, ks, lane);
    }
    __syncthreads();

    const int lr0 = warp * 16 + g;
    const int lr1 = lr0 + 8;
    const u64 pr0 = pair_of(row0 + (u64)lr0);
    const u64 pr1 = pair_of(row0 + (u64)lr1);
    const float m0 = (pr0 != ~0ull) ? (has_mask ? __ldg(pair_mask + pr0) : 1.0f) : 0.0f;
    const float m1 = (pr1 != ~0ull) ? (has_mask ? __ldg(pair_mask + pr1) : 1.0f) : 0.0f;

    constexpr int LDT = 72;
    u16 *Ta = reinterpret_cast<u16 *>(Xs);

    for (int step = 0; step < 20; ++step) {
        const int st = step & 1;
        if (step > 0) {
            cp_async_wait<0>();
            __syncthreads();
            if (step + 1 < 20) issue(step + 1, st ^ 1);
        }

        float p[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        float q[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            u32 f0[4], f1[4];
            ldB8(f0, W0s[st], 0, ks, lane);
            mma_m16n8k32_e4m3(p[0], xa[ks], f0[0], f0[1]);
            mma_m16n8k32_e4m3(p[1], xa[ks], f0[2], f0[3]);
            ldB8(f1, W1s[st], 0, ks, lane);
            mma_m16n8k32_e4m3(q[0], xa[ks], f1[0], f1[1]);
            mma_m16n8k32_e4m3(q[1], xa[ks], f1[2], f1[3]);
        }

        if (step < 16) {
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int ch0 = nt * 8 + tig * 2;
                Ta[(ch0 + 0) * LDT + lr0] = f32_to_bf16_rne((p[nt][0] * alpha_pin) * sigm_fast_f(q[nt][0] * alpha_gin) * m0);
                Ta[(ch0 + 1) * LDT + lr0] = f32_to_bf16_rne((p[nt][1] * alpha_pin) * sigm_fast_f(q[nt][1] * alpha_gin) * m0);
                Ta[(ch0 + 0) * LDT + lr1] = f32_to_bf16_rne((p[nt][2] * alpha_pin) * sigm_fast_f(q[nt][2] * alpha_gin) * m1);
                Ta[(ch0 + 1) * LDT + lr1] = f32_to_bf16_rne((p[nt][3] * alpha_pin) * sigm_fast_f(q[nt][3] * alpha_gin) * m1);
            }
            __syncthreads();
            u16 *dst_base = (step < 8) ? a_ch : b_ch;
            const int ch_base = (step & 7) * 16;
            const int ch = tid >> 3;
            const int r8 = (tid & 7) * 8;
            if (row0 + (u64)r8 + 8ull <= plane) {
                *reinterpret_cast<uint4 *>(dst_base + (u64)(ch_base + ch) * plane + row0 + (u64)r8) =
                    *reinterpret_cast<const uint4 *>(Ta + ch * LDT + r8);
            } else {
                for (int e = 0; e < 8; ++e) {
                    if (row0 + (u64)(r8 + e) < plane) {
                        dst_base[(u64)(ch_base + ch) * plane + row0 + (u64)(r8 + e)] = Ta[ch * LDT + r8 + e];
                    }
                }
            }
        } else {
            const int c_base = (step - 16) * 32;
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const u64 c0 = (u64)(c_base + nt * 8 + tig * 2);
                const u64 c1 = (u64)(c_base + 16 + nt * 8 + tig * 2);
                if (pr0 != ~0ull) {
                    *reinterpret_cast<u16 *>(t2_e4m3 + pr0 * 128ull + c0) = cvt_f32x2_to_e4m3x2(p[nt][0] * alpha_gout, p[nt][1] * alpha_gout);
                    *reinterpret_cast<u16 *>(t2_e4m3 + pr0 * 128ull + c1) = cvt_f32x2_to_e4m3x2(q[nt][0] * alpha_gout, q[nt][1] * alpha_gout);
                }
                if (pr1 != ~0ull) {
                    *reinterpret_cast<u16 *>(t2_e4m3 + pr1 * 128ull + c0) = cvt_f32x2_to_e4m3x2(p[nt][2] * alpha_gout, p[nt][3] * alpha_gout);
                    *reinterpret_cast<u16 *>(t2_e4m3 + pr1 * 128ull + c1) = cvt_f32x2_to_e4m3x2(q[nt][2] * alpha_gout, q[nt][3] * alpha_gout);
                }
            }
        }
    }
}

// Fused TriMul Output reading e4m3 t2 (half HBM reads for gate!)
extern "C" __global__ void __launch_bounds__(128, 2) fused_tri_mul_out_e4m3t2_bf16_c128(
    const float * __restrict__ o_ch,  // [128, Tp*Tp] F32 channel-major
    const float * __restrict__ cn_w,  // [128]
    const float * __restrict__ cn_b,  // [128]
    const u16 * __restrict__ W_pout,  // [128, 128] BF16
    const u8 * __restrict__ t2_e4m3,  // [T*T, 128] e4m3
    float * __restrict__ z,           // [T*T, 128] F32 in-place residual
    u32 T,
    u32 Tp,
    float eps,
    u32 ln_flags
) {
    __shared__ __align__(16) u16 Xs[64 * 128];
    __shared__ __align__(16) float Ps[128 * 36];

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const u64 TT = (u64)T * (u64)T;
    const u64 plane = (u64)Tp * (u64)Tp;
    const u64 row0 = (u64)blockIdx.x * 64ull;
    const bool has_w = (ln_flags & 1u) != 0u;
    const bool has_b = (ln_flags & 2u) != 0u;

    const int c4 = lane * 4;
    const float4 wv = has_w ? __ldg(reinterpret_cast<const float4 *>(cn_w + c4)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const float4 bv = has_b ? __ldg(reinterpret_cast<const float4 *>(cn_b + c4)) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    for (int half = 0; half < 2; ++half) {
        const u64 r_base = row0 + (u64)(half * 32);
        const int r_loc = tid & 31;
        const u64 g_row = r_base + (u64)r_loc;
        u64 p_off = 0ull;
        const bool r_ok = (g_row < TT);
        if (r_ok) {
            const u32 ri = (u32)g_row / T;
            const u32 rj = (u32)g_row - ri * T;
            p_off = (u64)ri * Tp + rj;
        }
        #pragma unroll
        for (int c_it = 0; c_it < 32; ++c_it) {
            const int ch = (tid >> 5) + c_it * 4;
            Ps[ch * 36 + r_loc] = r_ok ? __ldg(o_ch + (u64)ch * plane + p_off) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            const int r_loc2 = warp + b * 4;
            const int r_xs = half * 32 + r_loc2;
            const float v0 = Ps[(c4 + 0) * 36 + r_loc2];
            const float v1 = Ps[(c4 + 1) * 36 + r_loc2];
            const float v2 = Ps[(c4 + 2) * 36 + r_loc2];
            const float v3 = Ps[(c4 + 3) * 36 + r_loc2];
            float s = (v0 + v1) + (v2 + v3);
            s = warp_sum(s);
            const float mean = s * (1.0f / 128.0f);
            const float d0 = v0 - mean;
            const float d1 = v1 - mean;
            const float d2 = v2 - mean;
            const float d3 = v3 - mean;
            float q = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
            q = warp_sum(q);
            const float inv = rsqrtf(q * (1.0f / 128.0f) + eps);
            uint2 pk;
            pk.x = pack_bf16x2(d0 * inv * wv.x + bv.x, d1 * inv * wv.y + bv.y);
            pk.y = pack_bf16x2(d2 * inv * wv.z + bv.z, d3 * inv * wv.w + bv.w);
            *reinterpret_cast<uint2 *>(Xs + sw128(r_xs, c4)) = pk;
        }
        __syncthreads();
    }

    u32 xa[8][4];
    #pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        ldsm4(xa[ks], Xs + sw128(warp * 16 + (lane & 15), ks * 16 + (lane >> 4) * 8));
    }

    u16 *Ws0 = reinterpret_cast<u16 *>(Ps);
    u16 *Ws1 = Ws0 + 16 * 128;

    auto issue_w = [&](int j, int st) {
        u16 *dst = (st == 0) ? Ws0 : Ws1;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int t = it * 128 + tid;
            const int nn = t >> 4;
            const int ck = (t & 15) << 3;
            cp_async_cg_16(dst + sw128(nn, ck), W_pout + ((u64)(j * 16 + nn) * 128ull) + (u64)ck, true);
        }
        cp_async_commit();
    };

    issue_w(0, 0);
    cp_async_wait<0>();
    __syncthreads();
    issue_w(1, 1);

    const int b_n = (lane & 7) + ((lane >> 4) << 3);
    const int b_k = ((lane >> 3) & 1) * 8;
    const u64 r0 = row0 + (u64)(warp * 16 + (lane >> 2));
    const u64 r1 = r0 + 8ull;
    const int tig = lane & 3;

    for (int j = 0; j < 8; ++j) {
        const int st = j & 1;
        if (j > 0) {
            cp_async_wait<0>();
            __syncthreads();
            if (j + 1 < 8) issue_w(j + 1, st ^ 1);
        }
        const u16 *Wcur = (st == 0) ? Ws0 : Ws1;
        float out[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            u32 fw[4];
            ldsm4(fw, Wcur + sw128(b_n, ks * 16 + b_k));
            mma_m16n8k16_bf16(out[0], xa[ks], fw[0], fw[1]);
            mma_m16n8k16_bf16(out[1], xa[ks], fw[2], fw[3]);
        }

        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const u64 c = (u64)(j * 16 + nt * 8 + tig * 2);
            if (r0 < TT) {
                const u16 g_pk = *reinterpret_cast<const u16 *>(t2_e4m3 + r0 * 128ull + c);
                const float2 gf = cvt_e4m3x2_to_f32x2(g_pk);
                float2 zv = *reinterpret_cast<const float2 *>(z + r0 * 128ull + c);
                zv.x += out[nt][0] * sigm_fast_f(gf.x);
                zv.y += out[nt][1] * sigm_fast_f(gf.y);
                *reinterpret_cast<float2 *>(z + r0 * 128ull + c) = zv;
            }
            if (r1 < TT) {
                const u16 g_pk = *reinterpret_cast<const u16 *>(t2_e4m3 + r1 * 128ull + c);
                const float2 gf = cvt_e4m3x2_to_f32x2(g_pk);
                float2 zv = *reinterpret_cast<const float2 *>(z + r1 * 128ull + c);
                zv.x += out[nt][2] * sigm_fast_f(gf.x);
                zv.y += out[nt][3] * sigm_fast_f(gf.y);
                *reinterpret_cast<float2 *>(z + r1 * 128ull + c) = zv;
            }
        }
    }
}

#else

extern "C" __global__ void bf16_to_e4m3_tensor(
    const u16 *W, u8 *W8, float *alpha_out, u32 n_elems
) { (void)W; (void)W8; (void)alpha_out; (void)n_elems; }

extern "C" __global__ void fused_pair_transition_fp8_hybrid_c128(
    float *x, const float *ln_w, const float *ln_b,
    const u8 *W1_8, const float *alpha1_ptr, const u8 *W2_8, const float *alpha2_ptr,
    const u16 *W3, u32 rows, u32 I, float eps, u32 ln_flags
) {
    (void)x; (void)ln_w; (void)ln_b; (void)W1_8; (void)alpha1_ptr;
    (void)W2_8; (void)alpha2_ptr; (void)W3; (void)rows; (void)I; (void)eps; (void)ln_flags;
}

extern "C" __global__ void fused_tri_mul_in_fp8_c128(
    const float *z, const float *pair_mask, const float *ln_w, const float *ln_b,
    const u8 *W_pin8, const float *alpha_pin_ptr, const u8 *W_gin8, const float *alpha_gin_ptr,
    const u8 *W_gout8, const float *alpha_gout_ptr, u16 *a_ch, u16 *b_ch, u8 *t2_e4m3,
    u32 T, u32 Tp, float eps, u32 flags
) {
    (void)z; (void)pair_mask; (void)ln_w; (void)ln_b; (void)W_pin8; (void)alpha_pin_ptr;
    (void)W_gin8; (void)alpha_gin_ptr; (void)W_gout8; (void)alpha_gout_ptr;
    (void)a_ch; (void)b_ch; (void)t2_e4m3; (void)T; (void)Tp; (void)eps; (void)flags;
}

extern "C" __global__ void fused_tri_mul_out_e4m3t2_bf16_c128(
    const float *o_ch, const float *cn_w, const float *cn_b, const u16 *W_pout, const u8 *t2_e4m3,
    float *z, u32 T, u32 Tp, float eps, u32 ln_flags
) { (void)o_ch; (void)cn_w; (void)cn_b; (void)W_pout; (void)t2_e4m3; (void)z; (void)T; (void)Tp; (void)eps; (void)ln_flags; }

#endif
