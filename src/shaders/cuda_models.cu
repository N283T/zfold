// Model-specific CUDA kernels matching ops.metal sections 9-end:
// BioEmu2, AlphaFold 2, ESMFold2, Protenix-2, Chai-1, and AlphaFold 3.

// ============================================================================
// 9. BioEmu2 kernels
// ============================================================================

extern "C" __global__ void adaln_zero_mapped(
    const float * __restrict__ X,
    const float * __restrict__ cond,
    const u32 * __restrict__ map,
    float * __restrict__ Y,
    AdaLnMappedParams p
) {
    const u32 row = blockIdx.x;
    if (row >= p.rows) return;
    const u32 tid = threadIdx.x;
    const u32 tg_size = blockDim.x;
    const float *xr = X + (u64)row * p.dim;
    float *yr = Y + (u64)row * p.dim;

    __shared__ float sbuf[32];
    float sum = 0.0f;
    for (u32 i = tid; i < p.dim; i += tg_size) sum += xr[i];
    const float mean = block_sum(sum, sbuf, tid, tg_size) / (float)p.dim;
    if (tg_size > 32u) __syncthreads();

    float vsum = 0.0f;
    for (u32 i = tid; i < p.dim; i += tg_size) {
        const float d = xr[i] - mean;
        vsum += d * d;
    }
    const float inv_std = rsqrtf(block_sum(vsum, sbuf, tid, tg_size) / (float)p.dim + p.eps);

    const u32 m = (p.use_map != 0u) ? map[row] : row;
    const float *cr = cond + (u64)m * p.cond_stride;
    for (u32 i = tid; i < p.dim; i += tg_size) {
        yr[i] = (xr[i] - mean) * inv_std * (1.0f + cr[p.alpha_off + i]) + cr[p.beta_off + i];
    }
}

extern "C" __global__ void gated_add_mapped(
    float *dst,
    const float *src,
    const float *cond,
    const u32 *map,
    GatedAddMappedParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= p.rows || c >= p.dim) return;
    const u32 m = (p.use_map != 0u) ? map[r] : r;
    const u64 idx = (u64)r * p.dim + c;
    dst[idx] += cond[(u64)m * p.cond_stride + p.gamma_off + c] * src[idx];
}

extern "C" __global__ void gather_cols_masked(
    const float *src,
    const u32 *idx,
    const float *mask,
    float *dst,
    GatherColsParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= p.rows || c >= p.cols) return;
    float v = 0.0f;
    if (p.use_mask == 0u || mask[r] > 0.5f) {
        v = src[(u64)idx[r] * p.cols + c];
    }
    dst[(u64)r * p.dst_stride + p.dst_off + c] = v;
}

// ============================================================================
// 10. AlphaFold 2 kernels
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int DP>
__device__ __forceinline__ void af2_row_fa2_run(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ B,
    const float * __restrict__ mask,
    float * __restrict__ O,
    Af2MsaAttnParams p,
    u16 *Ks,
    u16 *Vs,
    float *Bs,
    u32 tid,
    u32 lane,
    u32 h,
    u64 hd,
    u64 s_row,
    int q_block,
    int warp_row0,
    int i0,
    int i1,
    float scale_log2e,
    u64 q_row0_off
) {
    constexpr int LDB = 36;
    constexpr int LDD = DP + 8;
    u32 qa[DP / 16][4];
    fa2_load_q_strided<DP>(Q, q_row0_off, hd, i0, i1, (int)p.L, (int)p.D, scale_log2e, (int)lane, qa);
    float o[DP / 8][4];
    #pragma unroll
    for (int et = 0; et < DP / 8; ++et) {
        o[et][0] = 0.0f; o[et][1] = 0.0f; o[et][2] = 0.0f; o[et][3] = 0.0f;
    }
    float m0 = -INFINITY_F, m1 = -INFINITY_F, l0 = 0.0f, l1 = 0.0f;

    for (u32 k0 = 0; k0 < p.L; k0 += 32u) {
        for (u32 u = tid; u < 32u * (u32)DP; u += 128u) {
            const u32 kk = u / (u32)DP;
            const u32 d = u - kk * (u32)DP;
            const u32 k = k0 + kk;
            u16 kv = 0u, vv = 0u;
            if (k < p.L && d < p.D) {
                const u64 kvb = (s_row + k) * hd + (u64)h * p.D + d;
                kv = f32_to_bf16_rne(__ldg(K + kvb));
                vv = f32_to_bf16_rne(__ldg(V + kvb));
            }
            Ks[kk * LDD + d] = kv;
            Vs[kk * LDD + d] = vv;
        }
        for (u32 u = tid; u < 64u * 32u; u += 128u) {
            const u32 rq = u >> 5;
            const u32 kk = u & 31u;
            const int i = q_block + (int)rq;
            const u32 k = k0 + kk;
            float bv = -INFINITY_F;
            if (i < (int)p.L && k < p.L) {
                const float m_val = __ldg(mask + s_row + k);
                bv = (m_val > 0.0f) ? (__ldg(B + ((u64)i * p.L + k) * p.H + h) * LOG2E_F) : -INFINITY_F;
            }
            Bs[rq * LDB + kk] = bv;
        }
        __syncthreads();
        fa2_tile_step_bf16<DP, LDD, LDB>(qa, Ks, Vs, Bs, warp_row0, o, m0, m1, l0, l1, (int)lane);
        __syncthreads();
    }

    fa2_store_o_gated_strided<DP>(o, l0, l1, G, O, q_row0_off, hd, i0, i1, (int)p.L, (int)p.D, (int)lane);
}
#endif

extern "C" __global__ void af2_msa_row_attn(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ B,
    const float * __restrict__ mask,
    float * __restrict__ O,
    Af2MsaAttnParams p
) {
    const u32 tid = threadIdx.x;
    const u32 sg = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 s = blockIdx.y;
    const u32 h = blockIdx.z;
    if (s >= p.S || h >= p.H) return;

    const u64 hd = (u64)p.H * p.D;
    const u64 s_row = (u64)s * p.L;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (p.D <= 64u) {
        __shared__ u16 Ks[32 * 72];
        __shared__ u16 Vs[32 * 72];
        __shared__ float Bs[64 * 36];

        const int q_block = (int)blockIdx.x * 64;
        const int warp_row0 = (int)(sg * 16u);
        const int i0 = q_block + warp_row0 + (int)(lane >> 2);
        const int i1 = i0 + 8;
        const float scale_log2e = p.scale * LOG2E_F;
        const u64 q_row0_off = (s_row + (u64)min(i0, (int)p.L - 1)) * hd + (u64)h * p.D;

        if (p.D <= 16u) {
            af2_row_fa2_run<16>(Q, K, V, G, B, mask, O, p, Ks, Vs, Bs, tid, lane, h, hd, s_row, q_block, warp_row0, i0, i1, scale_log2e, q_row0_off);
        } else if (p.D <= 32u) {
            af2_row_fa2_run<32>(Q, K, V, G, B, mask, O, p, Ks, Vs, Bs, tid, lane, h, hd, s_row, q_block, warp_row0, i0, i1, scale_log2e, q_row0_off);
        } else {
            af2_row_fa2_run<64>(Q, K, V, G, B, mask, O, p, Ks, Vs, Bs, tid, lane, h, hd, s_row, q_block, warp_row0, i0, i1, scale_log2e, q_row0_off);
        }
        return;
    }
#endif
    const u32 sg_i0 = blockIdx.x * 32u + sg * 8u;
    if (p.D <= 32u) {
        constexpr u32 LD = 36u;
        __shared__ float Ks[32 * LD];
        __shared__ float Vs[32 * LD];

        float q_reg[8];
        float o_acc[8];
        float m_i[8];
        float l_i[8];
        #pragma unroll
        for (u32 r = 0; r < 8; r++) {
            const u32 i = sg_i0 + r;
            q_reg[r] = (i < p.L && lane < p.D) ? Q[(s_row + i) * hd + (u64)h * p.D + lane] : 0.0f;
            o_acc[r] = 0.0f;
            m_i[r] = -INFINITY_F;
            l_i[r] = 0.0f;
        }

        for (u32 k0 = 0; k0 < p.L; k0 += 32u) {
            for (u32 r = 0; r < 8; r++) {
                const u32 kk = sg * 8u + r;
                const u32 k = k0 + kk;
                if (k < p.L && lane < p.D) {
                    const u64 kv_base = (s_row + k) * hd + (u64)h * p.D;
                    Ks[kk * LD + lane] = K[kv_base + lane];
                    Vs[kk * LD + lane] = V[kv_base + lane];
                } else {
                    Ks[kk * LD + lane] = 0.0f;
                    Vs[kk * LD + lane] = 0.0f;
                }
            }
            __syncthreads();

            const u32 k_end = min(32u, p.L - k0);
            for (u32 kk = 0; kk < k_end; kk++) {
                const u32 k = k0 + kk;
                const float kv = Ks[kk * LD + lane];
                const float vv = Vs[kk * LD + lane];
                const float m_bias = (1.0f - mask[s_row + k]) * (-1.0e9f);
                #pragma unroll
                for (u32 r = 0; r < 8; r++) {
                    const u32 i = sg_i0 + r;
                    const float dot = warp_sum(q_reg[r] * kv);
                    if (i < p.L) {
                        const float score = dot * p.scale + B[((u64)i * p.L + k) * p.H + h] + m_bias;
                        if (score > m_i[r]) {
                            const float a = (m_i[r] == -INFINITY_F) ? 0.0f : expf(m_i[r] - score);
                            l_i[r] = l_i[r] * a + 1.0f;
                            o_acc[r] = o_acc[r] * a + vv;
                            m_i[r] = score;
                        } else if (score > -INFINITY_F) {
                            const float prob = expf(score - m_i[r]);
                            l_i[r] += prob;
                            o_acc[r] += prob * vv;
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (lane < p.D) {
            #pragma unroll
            for (u32 r = 0; r < 8; r++) {
                const u32 i = sg_i0 + r;
                if (i < p.L) {
                    const u64 q_base = (s_row + i) * hd + (u64)h * p.D;
                    const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                    O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
                }
            }
        }
        return;
    }

    const u32 chunks = (p.D + 31u) >> 5;
    for (u32 r = 0; r < 8; r++) {
        const u32 i = sg_i0 + r;
        if (i >= p.L) break;
        const u64 q_base = (s_row + i) * hd + (u64)h * p.D;
        float q_reg[8];
        float acc[8];
        for (u32 c = 0; c < chunks; c++) {
            const u32 d = lane + c * 32u;
            q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m_i = -INFINITY_F;
        float l_i = 0.0f;
        for (u32 k = 0; k < p.L; k++) {
            const u64 kv_base = (s_row + k) * hd + (u64)h * p.D;
            float partial = 0.0f;
            for (u32 c = 0; c < chunks; c++) {
                const u32 d = lane + c * 32u;
                if (d < p.D) partial += q_reg[c] * K[kv_base + d];
            }
            const float m_bias = (1.0f - mask[s_row + k]) * (-1.0e9f);
            const float score = warp_sum(partial) * p.scale + B[((u64)i * p.L + k) * p.H + h] + m_bias;
            if (score > m_i) {
                const float a = (m_i == -INFINITY_F) ? 0.0f : expf(m_i - score);
                l_i = l_i * a + 1.0f;
                for (u32 c = 0; c < chunks; c++) {
                    const u32 d = lane + c * 32u;
                    if (d < p.D) acc[c] = acc[c] * a + V[kv_base + d];
                }
                m_i = score;
            } else if (score > -INFINITY_F) {
                const float prob = expf(score - m_i);
                l_i += prob;
                for (u32 c = 0; c < chunks; c++) {
                    const u32 d = lane + c * 32u;
                    if (d < p.D) acc[c] += prob * V[kv_base + d];
                }
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (u32 c = 0; c < chunks; c++) {
            const u32 d = lane + c * 32u;
            if (d < p.D) O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int DP>
__device__ __forceinline__ void af2_col_fa2_run(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ mask,
    float * __restrict__ O,
    Af2MsaAttnParams p,
    u16 *Ks,
    u16 *Vs,
    float *Bs,
    u32 tid,
    u32 lane,
    u32 i,
    u32 h,
    u64 hd,
    int q_block,
    int warp_row0,
    int s0,
    int s1,
    float scale_log2e,
    u64 q_stride,
    u64 q_row0_off
) {
    constexpr int LDB = 36;
    constexpr int LDD = DP + 8;
    u32 qa[DP / 16][4];
    fa2_load_q_strided<DP>(Q, q_row0_off, q_stride, s0, s1, (int)p.S, (int)p.D, scale_log2e, (int)lane, qa);
    float o[DP / 8][4];
    #pragma unroll
    for (int et = 0; et < DP / 8; ++et) {
        o[et][0] = 0.0f; o[et][1] = 0.0f; o[et][2] = 0.0f; o[et][3] = 0.0f;
    }
    float m0 = -INFINITY_F, m1 = -INFINITY_F, l0 = 0.0f, l1 = 0.0f;

    for (u32 k0 = 0; k0 < p.S; k0 += 32u) {
        for (u32 u = tid; u < 32u * (u32)DP; u += 128u) {
            const u32 kk = u / (u32)DP;
            const u32 d = u - kk * (u32)DP;
            const u32 k = k0 + kk;
            u16 kv = 0u, vv = 0u;
            if (k < p.S && d < p.D) {
                const u64 kvb = ((u64)k * p.L + i) * hd + (u64)h * p.D + d;
                kv = f32_to_bf16_rne(__ldg(K + kvb));
                vv = f32_to_bf16_rne(__ldg(V + kvb));
            }
            Ks[kk * LDD + d] = kv;
            Vs[kk * LDD + d] = vv;
        }
        for (u32 u = tid; u < 64u * 32u; u += 128u) {
            const u32 rq = u >> 5;
            const u32 kk = u & 31u;
            const int s_idx = q_block + (int)rq;
            const u32 k = k0 + kk;
            float bv = -INFINITY_F;
            if (s_idx < (int)p.S && k < p.S) {
                bv = (__ldg(mask + (u64)k * p.L + i) > 0.0f) ? 0.0f : -INFINITY_F;
            }
            Bs[rq * LDB + kk] = bv;
        }
        __syncthreads();
        fa2_tile_step_bf16<DP, LDD, LDB>(qa, Ks, Vs, Bs, warp_row0, o, m0, m1, l0, l1, (int)lane);
        __syncthreads();
    }

    fa2_store_o_gated_strided<DP>(o, l0, l1, G, O, q_row0_off, q_stride, s0, s1, (int)p.S, (int)p.D, (int)lane);
}
#endif

extern "C" __global__ void af2_msa_col_attn(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ mask,
    float * __restrict__ O,
    Af2MsaAttnParams p
) {
    const u32 tid = threadIdx.x;
    const u32 sg = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 i = blockIdx.y;
    const u32 h = blockIdx.z;
    if (i >= p.L || h >= p.H) return;

    const u64 hd = (u64)p.H * p.D;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (p.D <= 64u) {
        __shared__ u16 Ks[32 * 72];
        __shared__ u16 Vs[32 * 72];
        __shared__ float Bs[64 * 36];

        const int q_block = (int)blockIdx.x * 64;
        const int warp_row0 = (int)(sg * 16u);
        const int s0 = q_block + warp_row0 + (int)(lane >> 2);
        const int s1 = s0 + 8;
        const float scale_log2e = p.scale * LOG2E_F;
        const u64 q_stride = (u64)p.L * hd;
        const u64 q_row0_off = ((u64)min(s0, (int)p.S - 1) * p.L + i) * hd + (u64)h * p.D;

        if (p.D <= 16u) {
            af2_col_fa2_run<16>(Q, K, V, G, mask, O, p, Ks, Vs, Bs, tid, lane, i, h, hd, q_block, warp_row0, s0, s1, scale_log2e, q_stride, q_row0_off);
        } else if (p.D <= 32u) {
            af2_col_fa2_run<32>(Q, K, V, G, mask, O, p, Ks, Vs, Bs, tid, lane, i, h, hd, q_block, warp_row0, s0, s1, scale_log2e, q_stride, q_row0_off);
        } else {
            af2_col_fa2_run<64>(Q, K, V, G, mask, O, p, Ks, Vs, Bs, tid, lane, i, h, hd, q_block, warp_row0, s0, s1, scale_log2e, q_stride, q_row0_off);
        }
        return;
    }
#endif
    const u32 sg_s0 = blockIdx.x * 32u + sg * 8u;
    if (p.D <= 32u) {
        constexpr u32 LD = 36u;
        __shared__ float Ks[32 * LD];
        __shared__ float Vs[32 * LD];

        float q_reg[8];
        float o_acc[8];
        float m_i[8];
        float l_i[8];
        #pragma unroll
        for (u32 r = 0; r < 8; r++) {
            const u32 s = sg_s0 + r;
            q_reg[r] = (s < p.S && lane < p.D) ? Q[((u64)s * p.L + i) * hd + (u64)h * p.D + lane] : 0.0f;
            o_acc[r] = 0.0f;
            m_i[r] = -INFINITY_F;
            l_i[r] = 0.0f;
        }

        for (u32 k0 = 0; k0 < p.S; k0 += 32u) {
            for (u32 r = 0; r < 8; r++) {
                const u32 kk = sg * 8u + r;
                const u32 k = k0 + kk;
                if (k < p.S && lane < p.D) {
                    const u64 kv_base = ((u64)k * p.L + i) * hd + (u64)h * p.D;
                    Ks[kk * LD + lane] = K[kv_base + lane];
                    Vs[kk * LD + lane] = V[kv_base + lane];
                } else {
                    Ks[kk * LD + lane] = 0.0f;
                    Vs[kk * LD + lane] = 0.0f;
                }
            }
            __syncthreads();

            const u32 k_end = min(32u, p.S - k0);
            for (u32 kk = 0; kk < k_end; kk++) {
                const u32 k = k0 + kk;
                const float kv = Ks[kk * LD + lane];
                const float vv = Vs[kk * LD + lane];
                const float m_bias = (1.0f - mask[(u64)k * p.L + i]) * (-1.0e9f);
                #pragma unroll
                for (u32 r = 0; r < 8; r++) {
                    const u32 s = sg_s0 + r;
                    const float dot = warp_sum(q_reg[r] * kv);
                    if (s < p.S) {
                        const float score = dot * p.scale + m_bias;
                        if (score > m_i[r]) {
                            const float a = (m_i[r] == -INFINITY_F) ? 0.0f : expf(m_i[r] - score);
                            l_i[r] = l_i[r] * a + 1.0f;
                            o_acc[r] = o_acc[r] * a + vv;
                            m_i[r] = score;
                        } else if (score > -INFINITY_F) {
                            const float prob = expf(score - m_i[r]);
                            l_i[r] += prob;
                            o_acc[r] += prob * vv;
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (lane < p.D) {
            #pragma unroll
            for (u32 r = 0; r < 8; r++) {
                const u32 s = sg_s0 + r;
                if (s < p.S) {
                    const u64 q_base = ((u64)s * p.L + i) * hd + (u64)h * p.D;
                    const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                    O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
                }
            }
        }
        return;
    }

    const u32 chunks = (p.D + 31u) >> 5;
    for (u32 r = 0; r < 8; r++) {
        const u32 s = sg_s0 + r;
        if (s >= p.S) break;
        const u64 q_base = ((u64)s * p.L + i) * hd + (u64)h * p.D;
        float q_reg[8];
        float acc[8];
        for (u32 c = 0; c < chunks; c++) {
            const u32 d = lane + c * 32u;
            q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m_i = -INFINITY_F;
        float l_i = 0.0f;
        for (u32 k = 0; k < p.S; k++) {
            const u64 kv_base = ((u64)k * p.L + i) * hd + (u64)h * p.D;
            float partial = 0.0f;
            for (u32 c = 0; c < chunks; c++) {
                const u32 d = lane + c * 32u;
                if (d < p.D) partial += q_reg[c] * K[kv_base + d];
            }
            const float m_bias = (1.0f - mask[(u64)k * p.L + i]) * (-1.0e9f);
            const float score = warp_sum(partial) * p.scale + m_bias;
            if (score > m_i) {
                const float a = (m_i == -INFINITY_F) ? 0.0f : expf(m_i - score);
                l_i = l_i * a + 1.0f;
                for (u32 c = 0; c < chunks; c++) {
                    const u32 d = lane + c * 32u;
                    if (d < p.D) acc[c] = acc[c] * a + V[kv_base + d];
                }
                m_i = score;
            } else if (score > -INFINITY_F) {
                const float prob = expf(score - m_i);
                l_i += prob;
                for (u32 c = 0; c < chunks; c++) {
                    const u32 d = lane + c * 32u;
                    if (d < p.D) acc[c] += prob * V[kv_base + d];
                }
            }
        }
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        for (u32 c = 0; c < chunks; c++) {
            const u32 d = lane + c * 32u;
            if (d < p.D) O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
        }
    }
}

extern "C" __global__ void af2_masked_col_mean(const float *X, const float *mask, float *Y, Af2ColMeanParams p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= p.C || i >= p.L) return;
    float acc = 0.0f;
    float msum = 0.0f;
    for (u32 s = 0; s < p.S; s++) {
        const float m = mask[(u64)s * p.L + i];
        acc += m * X[((u64)s * p.L + i) * p.C + c];
        msum += m;
    }
    Y[(u64)i * p.C + c] = acc / (msum + 1.0e-10f);
}

extern "C" __global__ void af2_global_col_sdpa(
    const float *Q,
    const float *K,
    const float *V,
    const float *G,
    const float *mask,
    float *O,
    Af2MsaAttnParams p
) {
    const u32 i = blockIdx.x;
    const u32 h = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (i >= p.L || h >= p.H) return;

    const u64 hd = (u64)p.H * p.D;
    const u64 q_base = (u64)i * hd + (u64)h * p.D;
    float q_reg[4];
    float acc[4];
    const u32 chunks = (p.D + 31u) >> 5;
    for (u32 c = 0; c < chunks; c++) {
        const u32 d = lane + c * 32u;
        q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m_i = -INFINITY_F;
    float l_i = 0.0f;
    for (u32 s = 0; s < p.S; s++) {
        const u64 kv_base = ((u64)s * p.L + i) * p.D;
        float partial = 0.0f;
        for (u32 c = 0; c < chunks; c++) {
            const u32 d = lane + c * 32u;
            if (d < p.D) partial += q_reg[c] * K[kv_base + d];
        }
        const float m_bias = (1.0f - mask[(u64)s * p.L + i]) * (-1.0e9f);
        const float score = warp_sum(partial) * p.scale + m_bias;
        if (score > m_i) {
            const float a = (m_i == -INFINITY_F) ? 0.0f : expf(m_i - score);
            l_i = l_i * a + 1.0f;
            for (u32 c = 0; c < chunks; c++) {
                const u32 d = lane + c * 32u;
                if (d < p.D) acc[c] = acc[c] * a + V[kv_base + d];
            }
            m_i = score;
        } else if (score > -INFINITY_F) {
            const float prob = expf(score - m_i);
            l_i += prob;
            for (u32 c = 0; c < chunks; c++) {
                const u32 d = lane + c * 32u;
                if (d < p.D) acc[c] += prob * V[kv_base + d];
            }
        }
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (u32 c = 0; c < chunks; c++) acc[c] *= inv_l;

    for (u32 s = 0; s < p.S; s++) {
        const u64 out_base = ((u64)s * p.L + i) * hd + (u64)h * p.D;
        for (u32 c = 0; c < chunks; c++) {
            const u32 d = lane + c * 32u;
            if (d < p.D) O[out_base + d] = sigmoid_f(G[out_base + d]) * acc[c];
        }
    }
}

extern "C" __global__ void af2_opm_raw(
    const float * __restrict__ A,
    const float * __restrict__ B,
    const float * __restrict__ mask,
    float * __restrict__ O,
    float * __restrict__ norm,
    Af2OpmParams p
) {
    const u32 j = blockIdx.x;
    const u32 i = blockIdx.y;
    const u32 tid = threadIdx.x;
    if (j >= p.L || i >= p.L) return;
    const u64 ij = (u64)i * p.L + j;

    if (p.C == 32u) {
        const u32 sg = tid >> 5;
        const u32 lane = tid & 31u;
        __shared__ float As[16][36];
        __shared__ float Bs[16][36];
        __shared__ float den_s[4];

        float acc[8];
        #pragma unroll
        for (u32 r = 0; r < 8; r++) acc[r] = 0.0f;
        float den_acc = 0.0f;

        for (u32 s0 = 0; s0 < p.S; s0 += 16u) {
            for (u32 r = 0; r < 4; r++) {
                const u32 ss = sg * 4u + r;
                const u32 s = s0 + ss;
                if (s < p.S) {
                    const float mi = mask[(u64)s * p.L + i];
                    const float mj = mask[(u64)s * p.L + j];
                    As[ss][lane] = A[((u64)s * p.L + i) * 32u + lane] * mi;
                    Bs[ss][lane] = B[((u64)s * p.L + j) * 32u + lane] * mj;
                    if (lane == 0u) den_acc += mi * mj;
                } else {
                    As[ss][lane] = 0.0f;
                    Bs[ss][lane] = 0.0f;
                }
            }
            __syncthreads();
            #pragma unroll
            for (u32 ss = 0; ss < 16; ss++) {
                const float bv = Bs[ss][lane];
                #pragma unroll
                for (u32 r = 0; r < 8; r++) acc[r] = fmaf(As[ss][sg * 8u + r], bv, acc[r]);
            }
            __syncthreads();
        }
        float *dst = O + ij * 1024u;
        #pragma unroll
        for (u32 r = 0; r < 8; r++) dst[(sg * 8u + r) * 32u + lane] = acc[r];
        if (lane == 0u) den_s[sg] = den_acc;
        __syncthreads();
        if (tid == 0u) norm[ij] = den_s[0] + den_s[1] + den_s[2] + den_s[3] + 1.0e-3f;
        return;
    }

    const u32 CC = p.C * p.C;
    float *dst = O + ij * CC;
    for (u32 cd = tid; cd < CC; cd += 128u) {
        const u32 c = cd / p.C;
        const u32 d = cd % p.C;
        float num = 0.0f;
        float den = 0.0f;
        for (u32 s = 0; s < p.S; s++) {
            const float mi = mask[(u64)s * p.L + i];
            const float mj = mask[(u64)s * p.L + j];
            num += (A[((u64)s * p.L + i) * p.C + c] * mi) * (B[((u64)s * p.L + j) * p.C + d] * mj);
            den += mi * mj;
        }
        dst[cd] = num;
        if (cd == 0u) norm[ij] = den + 1.0e-3f;
    }
}

// Grid-stride loop on ij so L >= 512 (L*L > 65535 gridDim.y limit) works seamlessly.
extern "C" __global__ void af2_div_add_pair(float *Z, const float *Y, const float *norm, Af2DivAddParams p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= p.C) return;
    const u32 pairs = p.L * p.L;
    const u32 stride = blockDim.y * gridDim.y;
    for (u32 ij = blockIdx.y * blockDim.y + threadIdx.y; ij < pairs; ij += stride) {
        const u64 idx = (u64)ij * p.C + c;
        Z[idx] += Y[idx] / norm[ij];
    }
}

extern "C" __global__ void af2_pts_global(const float *proj, const float *rig, float *out, Af2PtsGlobalParams p) {
    const u32 pt = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 h = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 i = blockIdx.z * blockDim.z + threadIdx.z;
    if (pt >= p.P || h >= p.H || i >= p.L) return;

    const float *src = proj + (u64)i * p.stride + p.off;
    float lx, ly, lz;
    if (p.is_multimer == 0u) {
        const u32 hp = p.H * p.P;
        const u32 idx = h * p.P + pt;
        lx = src[idx];
        ly = src[hp + idx];
        lz = src[2u * hp + idx];
    } else {
        const u32 base = h * 3u * p.P;
        lx = src[base + pt];
        ly = src[base + p.P + pt];
        lz = src[base + 2u * p.P + pt];
    }
    const float *r = rig + (u64)i * 12u;
    float *dst = out + (((u64)i * p.H + h) * p.P + pt) * 3u;
    dst[0] = r[0] * lx + r[1] * ly + r[2] * lz + r[9];
    dst[1] = r[3] * lx + r[4] * ly + r[5] * lz + r[10];
    dst[2] = r[6] * lx + r[7] * ly + r[8] * lz + r[11];
}

extern "C" __global__ void af2_ipa_attn(
    const float *Q_sc,
    const float *K_sc,
    const float *Q_pt,
    const float *K_pt,
    const float *B2d,
    const float *pw,
    const float *seq_mask,
    float *attn,
    Af2IpaAttnParams p
) {
    const u32 q = blockIdx.x;
    const u32 h = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (q >= p.L || h >= p.H) return;

    const float *q_s = Q_sc + (u64)q * p.q_stride + (u64)h * p.q_head_stride;
    const float *q_p = Q_pt + ((u64)q * p.H + h) * p.Pq * 3u;
    const float w_h = pw[h];
    const float mq = seq_mask[q];
    const float inv_sqrt3 = 0.5773502691896258f;

    float mx = -INFINITY_F;
    for (u32 k = lane; k < p.L; k += 32u) {
        const float *k_s = K_sc + (u64)k * p.k_stride + p.k_off + (u64)h * p.k_head_stride;
        float sc = 0.0f;
        for (u32 c = 0; c < p.Cs; c++) sc += (q_s[c] * p.q_scale) * k_s[c];
        const float *k_p = K_pt + ((u64)k * p.H + h) * p.Pq * 3u;
        float d2 = 0.0f;
        for (u32 j = 0; j < p.Pq * 3u; j++) {
            const float d = q_p[j] - k_p[j];
            d2 += d * d;
        }
        const float s = (sc + B2d[((u64)q * p.L + k) * p.H + h] - 0.5f * w_h * d2 - 1.0e5f * (1.0f - mq * seq_mask[k])) * inv_sqrt3;
        attn[((u64)q * p.L + k) * p.H + h] = s;
        mx = fmaxf(mx, s);
    }
    mx = warp_max(mx);
    float sum = 0.0f;
    for (u32 k = lane; k < p.L; k += 32u) {
        const float e = expf(attn[((u64)q * p.L + k) * p.H + h] - mx);
        attn[((u64)q * p.L + k) * p.H + h] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (u32 k = lane; k < p.L; k += 32u) attn[((u64)q * p.L + k) * p.H + h] *= inv;
}

extern "C" __global__ void af2_ipa_out(
    const float *attn,
    const float *V_sc,
    const float *V_pt,
    const float *Z,
    const float *rig,
    float *fin,
    Af2IpaOutParams p
) {
    const u32 col = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 q = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 n_sc = p.H * p.Cs;
    const u32 n_pt = p.H * p.Pv;
    const u32 n_pair = p.H * p.Cz;
    const u32 fw = n_sc + 4u * n_pt + n_pair;
    if (q >= p.L || col >= fw) return;

    float *out = fin + (u64)q * fw;
    if (col < n_sc) {
        const u32 h = col / p.Cs;
        const u32 c = col % p.Cs;
        float acc = 0.0f;
        for (u32 k = 0; k < p.L; k++) {
            acc += attn[((u64)q * p.L + k) * p.H + h] * V_sc[(u64)k * p.v_stride + p.v_off + (u64)h * p.v_head_stride + c];
        }
        out[col] = acc;
    } else if (col < n_sc + n_pt) {
        const u32 hp = col - n_sc;
        const u32 h = hp / p.Pv;
        const u32 pt = hp % p.Pv;
        float gx = 0.0f, gy = 0.0f, gz = 0.0f;
        for (u32 k = 0; k < p.L; k++) {
            const float a = attn[((u64)q * p.L + k) * p.H + h];
            const float *vp = V_pt + (((u64)k * p.H + h) * p.Pv + pt) * 3u;
            gx += a * vp[0];
            gy += a * vp[1];
            gz += a * vp[2];
        }
        const float *r = rig + (u64)q * 12u;
        const float dx = gx - r[9];
        const float dy = gy - r[10];
        const float dz = gz - r[11];
        const float lx = r[0] * dx + r[3] * dy + r[6] * dz;
        const float ly = r[1] * dx + r[4] * dy + r[7] * dz;
        const float lz = r[2] * dx + r[5] * dy + r[8] * dz;
        out[n_sc + hp] = lx;
        out[n_sc + n_pt + hp] = ly;
        out[n_sc + 2u * n_pt + hp] = lz;
        out[n_sc + 3u * n_pt + hp] = sqrtf(fmaxf(lx * lx + ly * ly + lz * lz, 1.0e-8f));
    } else if (col >= n_sc + 4u * n_pt) {
        const u32 hc = col - (n_sc + 4u * n_pt);
        const u32 h = hc / p.Cz;
        const u32 c = hc % p.Cz;
        float acc = 0.0f;
        for (u32 k = 0; k < p.L; k++) {
            acc += attn[((u64)q * p.L + k) * p.H + h] * Z[((u64)q * p.L + k) * p.Cz + c];
        }
        out[col] = acc;
    }
}

extern "C" __global__ void af2_rigid_update(float *rig, const float *upd, Af2RigidUpdateParams p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.L) return;
    const float *u = upd + (u64)i * 6u;
    float w = 1.0f, x = u[0], y = u[1], z = u[2];
    const float inv = rsqrtf(fmaxf(1.0e-12f, w * w + x * x + y * y + z * z));
    w *= inv; x *= inv; y *= inv; z *= inv;
    const float U[9] = {
        1.0f - 2.0f * (y * y + z * z), 2.0f * (x * y - w * z),        2.0f * (x * z + w * y),
        2.0f * (x * y + w * z),        1.0f - 2.0f * (x * x + z * z), 2.0f * (y * z - w * x),
        2.0f * (x * z - w * y),        2.0f * (y * z + w * x),        1.0f - 2.0f * (x * x + y * y)
    };
    float *r = rig + (u64)i * 12u;
    float R[9];
    for (int k = 0; k < 9; k++) R[k] = r[k];
    const float t_old[3] = { r[9], r[10], r[11] };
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
// ESMFold2 kernels
// ============================================================================

__device__ __forceinline__ float ef2_erf(float x) {
    const float s = x < 0.0f ? -1.0f : 1.0f;
    const float a = fabsf(x);
    const float t = 1.0f / (1.0f + 0.3275911f * a);
    const float poly = (((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                         - 0.284496736f) * t + 0.254829592f) * t);
    return s * (1.0f - poly * expf(-a * a));
}

extern "C" __global__ void gelu_inplace(float *x, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = x[i];
    x[i] = 0.5f * v * (1.0f + ef2_erf(v * 0.7071067811865475f));
}

extern "C" __global__ void ef2_pair_join(const float *s, float *out, Ef2PairJoinParams p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 j = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 i = blockIdx.z * blockDim.z + threadIdx.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    const float a = s[(u64)i * p.C + c];
    const float b = s[(u64)j * p.C + c];
    const u64 base = ((u64)i * p.T + j) * (2u * p.C);
    out[base + c] = a * b;
    out[base + p.C + c] = a - b;
}

extern "C" __global__ void ef2_rms_modulate(const float *x, const float *mod, float *y, Ef2RmsModParams p) {
    const u32 row = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 tpg = blockDim.x;
    if (row >= p.rows) return;
    __shared__ float scratch[256];
    const float *xr = x + (u64)row * p.dim;
    float s = 0.0f;
    for (u32 c = tid; c < p.dim; c += tpg) {
        const float v = xr[c];
        s += v * v;
    }
    scratch[tid] = s;
    __syncthreads();
    for (u32 stride = tpg >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) scratch[tid] += scratch[tid + stride];
        __syncthreads();
    }
    const float inv = rsqrtf(scratch[0] / (float)p.dim + p.eps);
    const float *mr = mod + (u64)row * p.mod_stride;
    float *yr = y + (u64)row * p.dim;
    for (u32 c = tid; c < p.dim; c += tpg) {
        yr[c] = xr[c] * inv * (1.0f + mr[p.scale_off + c]) + mr[p.shift_off + c];
    }
}

extern "C" __global__ void ef2_swa_qk_norm_rope(
    float *qkv,
    const float *cos_t,
    const float *sin_t,
    Ef2SwaPrepParams p
) {
    const u32 a = blockIdx.x;
    const u32 h = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (a >= p.A || h >= p.H || lane >= p.D) return;
    const u32 C = p.H * p.D;
    float *base = qkv + (u64)a * (3u * C) + h * p.D;
    float qv = base[lane];
    float kv = base[C + lane];
    float vv = base[2u * C + lane];
    const u32 half_d = p.D >> 1;
    const u32 d_idx = lane & (half_d - 1u);
    const float cs = cos_t[(u64)a * half_d + d_idx];
    const float sn = sin_t[(u64)a * half_d + d_idx];
    float inv_q, inv_k, q_pair, k_pair;
    if (p.D == 32u) {
        inv_q = rsqrtf(warp_sum(qv * qv) / (float)p.D + p.eps);
        inv_k = rsqrtf(warp_sum(kv * kv) / (float)p.D + p.eps);
        qv *= inv_q;
        kv *= inv_k;
        q_pair = __shfl_xor_sync(0xffffffffu, qv, half_d);
        k_pair = __shfl_xor_sync(0xffffffffu, kv, half_d);
    } else {
        __shared__ float sq[128];
        __shared__ float sk[128];
        sq[lane] = qv;
        sk[lane] = kv;
        __syncthreads();
        float q_ss = 0.0f, k_ss = 0.0f;
        for (u32 i = 0; i < p.D; i++) {
            q_ss += sq[i] * sq[i];
            k_ss += sk[i] * sk[i];
        }
        inv_q = rsqrtf(q_ss / (float)p.D + p.eps);
        inv_k = rsqrtf(k_ss / (float)p.D + p.eps);
        qv *= inv_q;
        kv *= inv_k;
        q_pair = sq[lane ^ half_d] * inv_q;
        k_pair = sk[lane ^ half_d] * inv_k;
    }
    float q_out = (lane < half_d) ? (qv * cs - q_pair * sn) : (qv * cs + q_pair * sn);
    float k_out = (lane < half_d) ? (kv * cs - k_pair * sn) : (kv * cs + k_pair * sn);
    if (p.round_bf16 != 0u) {
        q_out = f32_round_bf16(q_out);
        k_out = f32_round_bf16(k_out);
        vv = f32_round_bf16(vv);
    }
    base[lane] = q_out;
    base[C + lane] = k_out;
    base[2u * C + lane] = vv;
}

extern "C" __global__ void ef2_swa_attn(
    const float *qkv,
    const float *atom_mask,
    const u32 *atom_rank,
    float *out,
    Ef2SwaAttnParams p
) {
    const u32 a = blockIdx.x;
    const u32 h = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (a >= p.A || h >= p.H || lane >= p.D) return;
    const u32 C = p.H * p.D;
    float *o_row = out + (u64)a * C + h * p.D;
    if (atom_mask[a] == 0.0f) {
        o_row[lane] = 0.0f;
        return;
    }
    const float qv = qkv[(u64)a * (3u * C) + h * p.D + lane] * p.scale;
    const int rq = (int)atom_rank[a];
    const u32 j_lo = (a > p.hw) ? (a - p.hw) : 0u;
    const u32 j_hi = min(p.A, a + p.hw + 1u);
    float m = -INFINITY_F;
    float l = 0.0f;
    float acc = 0.0f;
    __shared__ float dot_smem[128];
    for (u32 j = j_lo; j < j_hi; j++) {
        if (atom_mask[j] == 0.0f) continue;
        const int rk = (int)atom_rank[j];
        if (abs(rk - rq) > (int)p.hw) continue;
        const float *kb = qkv + (u64)j * (3u * C) + h * p.D;
        float dot;
        if (p.D == 32u) {
            dot = warp_sum(qv * kb[C + lane]);
        } else {
            dot_smem[lane] = qv * kb[C + lane];
            __syncthreads();
            dot = 0.0f;
            for (u32 d = 0; d < p.D; d++) dot += dot_smem[d];
            __syncthreads();
        }
        if (dot > m) {
            const float corr = (m == -INFINITY_F) ? 0.0f : expf(m - dot);
            l = l * corr + 1.0f;
            acc = acc * corr + kb[2u * C + lane];
            m = dot;
        } else if (dot > -INFINITY_F) {
            const float w = expf(dot - m);
            l += w;
            acc += w * kb[2u * C + lane];
        }
    }
    o_row[lane] = (l > 0.0f) ? (acc / l) : 0.0f;
}

extern "C" __global__ void ef2_row_attn_pool(const float *scores, const float *z, float *pooled, Ef2RowPoolParams p) {
    const u32 i = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 tpg = blockDim.x;
    if (i >= p.T) return;
    __shared__ float red[256];
    const float *sc = scores + (u64)i * p.T;
    float mx = -INFINITY_F;
    for (u32 j = tid; j < p.T; j += tpg) mx = fmaxf(mx, sc[j]);
    red[tid] = mx;
    __syncthreads();
    for (u32 s = tpg >> 1; s > 0u; s >>= 1) {
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
        __syncthreads();
    }
    mx = red[0];
    float sum = 0.0f;
    for (u32 j = tid; j < p.T; j += tpg) sum += expf(sc[j] - mx);
    red[tid] = sum;
    __syncthreads();
    for (u32 s = tpg >> 1; s > 0u; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    const float inv_sum = 1.0f / fmaxf(red[0], 1.0e-30f);
    for (u32 c = tid; c < p.C; c += tpg) {
        float acc = 0.0f;
        for (u32 j = 0; j < p.T; j++) {
            const float w = expf(sc[j] - mx) * inv_sum;
            acc += w * z[((u64)i * p.T + j) * p.C + c];
        }
        pooled[(u64)i * p.C + c] = acc;
    }
}

extern "C" __global__ void ef2_plddt_atom(
    const float *single_ln,
    const u32 *atom_to_token,
    const u32 *atom_slot,
    const float *plddt_w,
    float *out_plddt,
    Ef2PlddtAtomParams p
) {
    const u32 a = blockIdx.x;
    const u32 tid = threadIdx.x;
    if (a >= p.A) return;
    __shared__ float logits[64];
    const u32 tok = atom_to_token[a];
    const u32 slot = atom_slot[a];
    const float *sr = single_ln + (u64)tok * p.D;
    const float *wb = plddt_w + (u64)slot * p.D * p.n_bins;
    if (tid < p.n_bins) {
        float acc = 0.0f;
        for (u32 c = 0; c < p.D; c++) acc += sr[c] * wb[(u64)c * p.n_bins + tid];
        logits[tid] = acc;
    }
    __syncthreads();
    if (tid == 0u) {
        float mx = -INFINITY_F;
        for (u32 b = 0; b < p.n_bins; b++) mx = fmaxf(mx, logits[b]);
        float tot = 0.0f;
        float exp_val = 0.0f;
        for (u32 b = 0; b < p.n_bins; b++) {
            const float w = expf(logits[b] - mx);
            tot += w;
            exp_val += w * (((float)b + 0.5f) / (float)p.n_bins);
        }
        out_plddt[a] = exp_val / fmaxf(tot, 1.0e-30f);
    }
}

// ============================================================================
// Protenix-2
// ============================================================================

extern "C" __global__ void px2_atom_pair_init(
    const float *ref_pos,
    const float *atom_mask,
    const u32 *atom_uid,
    const float *w_pos,
    const float *w_dist,
    const float *w_mask,
    float *P,
    AtomPairInitParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 t = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 q = blockIdx.z * blockDim.z + threadIdx.z;
    if (c >= p.atom_z || t >= 128u || q >= p.N_pad) return;

    const int k_w = (int)(q / 32u);
    const int k = k_w * 32 - 48 + (int)t;
    float val = 0.0f;
    if (k >= 0 && k < (int)p.N_pad && atom_mask[q] > 0.5f && atom_mask[k] > 0.5f && atom_uid[q] == atom_uid[k]) {
        const float dx = ref_pos[(u64)q * 3u + 0u] - ref_pos[(u64)k * 3u + 0u];
        const float dy = ref_pos[(u64)q * 3u + 1u] - ref_pos[(u64)k * 3u + 1u];
        const float dz = ref_pos[(u64)q * 3u + 2u] - ref_pos[(u64)k * 3u + 2u];
        const float dn = 1.0f / (1.0f + dx * dx + dy * dy + dz * dz);
        const u64 wp = (u64)c * 3u;
        val = w_pos[wp + 0u] * dx + w_pos[wp + 1u] * dy + w_pos[wp + 2u] * dz + w_dist[c] * dn + w_mask[c];
    }
    P[((u64)q * 128u + t) * p.atom_z + c] = val;
}

// ============================================================================
// Chai-1 kernels
// ============================================================================

extern "C" __global__ void chai_atom_pair_init(
    const float *ref_pos,
    const float *atom_mask,
    const u32 *atom_uid,
    const float *w_ap,
    const float *b_ap,
    const float *c_q,
    const float *c_k,
    const float *z_p,
    const u32 *atom_tok,
    float *P,
    ChaiAtomPairInitParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 t = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 q = blockIdx.z * blockDim.z + threadIdx.z;
    if (c >= p.atom_z || t >= 128u || q >= p.N_pad) return;

    const int n_i = (int)p.N_pad;
    const int k_raw = (int)(q / 32u) * 32 - 48 + (int)t;
    const bool in_bounds = (k_raw >= 0 && k_raw < n_i);
    const u32 kw = (u32)(((k_raw % n_i) + n_i) % n_i);

    const float dx = ref_pos[(u64)q * 3u + 0u] - ref_pos[(u64)kw * 3u + 0u];
    const float dy = ref_pos[(u64)q * 3u + 1u] - ref_pos[(u64)kw * 3u + 1u];
    const float dz = ref_pos[(u64)q * 3u + 2u] - ref_pos[(u64)kw * 3u + 2u];
    const float sq = dx * dx + dy * dy + dz * dz;

    const bool valid = in_bounds && (atom_mask[q] > 0.5f) && (atom_mask[kw] > 0.5f) && (atom_uid[q] == atom_uid[kw]);
    const float edges[10] = { 0.0f, 1.0f, 4.0f, 9.0f, 16.0f, 25.0f, 36.0f, 64.0f, 144.0f, 256.0f };
    u32 idx = 0u;
    for (u32 e = 0; e < 10; e++) {
        if (sq > edges[e]) idx += 1u;
    }
    if (!valid) idx = 11u;

    const float *wc = w_ap + (u64)c * 14u;
    float val = b_ap[c] + wc[idx] + wc[12] / (1.0f + sq) + (valid ? wc[13] : 0.0f);
    val += c_q[(u64)q * p.atom_z + c] + c_k[(u64)kw * p.atom_z + c];
    if (p.has_z != 0u) {
        val += z_p[((u64)atom_tok[q] * p.T + atom_tok[kw]) * p.atom_z + c];
    }
    P[((u64)q * 128u + t) * p.atom_z + c] = val;
}

extern "C" __global__ void chai_adaln_raw(const float *X, const float *SS, float *Y, ChaiAdalnParams p) {
    const u32 r = blockIdx.x;
    const u32 tid = threadIdx.x;
    const u32 tpg = blockDim.x;
    if (r >= p.rows) return;
    __shared__ float red[256];
    const float *xr = X + (u64)r * p.dim;
    const float *ssr = SS + (u64)r * (2u * p.dim);
    float *yr = Y + (u64)r * p.dim;

    float s = 0.0f;
    for (u32 c = tid; c < p.dim; c += tpg) s += xr[c];
    red[tid] = s;
    __syncthreads();
    for (u32 step = tpg >> 1; step > 0u; step >>= 1) {
        if (tid < step) red[tid] += red[tid + step];
        __syncthreads();
    }
    const float mean = red[0] / (float)p.dim;

    float v = 0.0f;
    for (u32 c = tid; c < p.dim; c += tpg) {
        const float d = xr[c] - mean;
        v += d * d;
    }
    red[tid] = v;
    __syncthreads();
    for (u32 step = tpg >> 1; step > 0u; step >>= 1) {
        if (tid < step) red[tid] += red[tid + step];
        __syncthreads();
    }
    const float inv_std = rsqrtf(red[0] / (float)p.dim + p.eps);

    for (u32 c = tid; c < p.dim; c += tpg) {
        yr[c] = (xr[c] - mean) * inv_std * (ssr[c] + 1.0f) + ssr[p.dim + c];
    }
}

extern "C" __global__ void chai_atom_window_sdpa(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ bias,
    const float * __restrict__ atom_mask,
    const u32 * __restrict__ atom_uid,
    float * __restrict__ O,
    AtomWindowSdpaParams p
) {
    const u32 tid = threadIdx.x;
    const u32 sg = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 h = blockIdx.y;
    if (h >= p.H || p.D == 0u || p.D > 32u) return;

    const u64 hd = (u64)p.H * p.D;
    const int k_base_idx = (int)blockIdx.x * 32 - 48;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    {
        constexpr int DP = 32;
        constexpr int LDD = 40;
        constexpr int LDB = 36;
        __shared__ u16 Ks[32 * LDD];
        __shared__ u16 Vs[32 * LDD];
        __shared__ float Bs[32 * LDB];

        const int q_block = (int)blockIdx.x * 32;
        const int warp_row0 = (int)(sg * 16u);
        const int q0 = q_block + warp_row0 + (int)(lane >> 2);
        const int q1 = q0 + 8;
        const float scale_log2e = p.scale * LOG2E_F;
        const u64 q_row0_off = (u64)min(q0, (int)p.N_pad - 1) * hd + (u64)h * p.D;

        u32 qa[DP / 16][4];
        fa2_load_q_strided<DP>(Q, q_row0_off, hd, q0, q1, (int)p.N_pad, (int)p.D, scale_log2e, (int)lane, qa);
        float o[DP / 8][4];
        #pragma unroll
        for (int et = 0; et < DP / 8; ++et) {
            o[et][0] = 0.0f; o[et][1] = 0.0f; o[et][2] = 0.0f; o[et][3] = 0.0f;
        }
        float m0 = -INFINITY_F, m1 = -INFINITY_F, l0 = 0.0f, l1 = 0.0f;

        for (u32 t0 = 0; t0 < 128u; t0 += 32u) {
            for (u32 u = tid; u < 32u * 32u; u += 64u) {
                const u32 kk = u >> 5;
                const u32 d = u & 31u;
                const int k = k_base_idx + (int)(t0 + kk);
                u16 kv = 0u, vv = 0u;
                if (k >= 0 && k < (int)p.N_pad && d < p.D && __ldg(atom_mask + k) > 0.5f) {
                    const u64 kvb = (u64)k * hd + (u64)h * p.D + d;
                    kv = f32_to_bf16_rne(__ldg(K + kvb));
                    vv = f32_to_bf16_rne(__ldg(V + kvb));
                }
                Ks[kk * LDD + d] = kv;
                Vs[kk * LDD + d] = vv;
            }
            for (u32 u = tid; u < 32u * 32u; u += 64u) {
                const u32 rq = u >> 5;
                const u32 kk = u & 31u;
                const u32 t = t0 + kk;
                const int q = q_block + (int)rq;
                const int k = k_base_idx + (int)t;
                float bv = -INFINITY_F;
                if (q < (int)p.N_pad && k >= 0 && k < (int)p.N_pad &&
                    __ldg(atom_mask + q) > 0.5f && __ldg(atom_mask + k) > 0.5f &&
                    __ldg(atom_uid + q) == __ldg(atom_uid + k)) {
                    bv = __ldg(bias + ((u64)q * 128u + t) * p.bias_stride + p.bias_off + h) * LOG2E_F;
                }
                Bs[rq * LDB + kk] = bv;
            }
            __syncthreads();
            fa2_tile_step_bf16<DP, LDD, LDB>(qa, Ks, Vs, Bs, warp_row0, o, m0, m1, l0, l1, (int)lane);
            __syncthreads();
        }
        fa2_store_o_gated_strided<DP>(o, l0, l1, G, O, q_row0_off, hd, q0, q1, (int)p.N_pad, (int)p.D, (int)lane);
        return;
    }
#endif
    const u32 sg_q0 = blockIdx.x * 32u + sg * 8u;

    constexpr u32 LD = 36u;
    __shared__ float Ks[32 * LD];
    __shared__ float Vs[32 * LD];

    float q_reg[8];
    float o_acc[8];
    float m_i[8];
    float l_i[8];
    bool q_ok_arr[8];
    u32 q_uid_arr[8];
    #pragma unroll
    for (u32 r = 0; r < 8; r++) {
        const u32 q = sg_q0 + r;
        const bool ok = (q < p.N_pad && atom_mask[q] > 0.5f);
        q_ok_arr[r] = ok;
        q_uid_arr[r] = ok ? atom_uid[q] : 0u;
        q_reg[r] = (ok && lane < p.D) ? Q[(u64)q * hd + (u64)h * p.D + lane] : 0.0f;
        o_acc[r] = 0.0f;
        m_i[r] = -INFINITY_F;
        l_i[r] = 0.0f;
    }

    for (u32 t0 = 0; t0 < 128u; t0 += 32u) {
        for (u32 r = 0; r < 8; r++) {
            const u32 kk = sg * 8u + r;
            const int k = k_base_idx + (int)(t0 + kk);
            const bool ok = (k >= 0 && k < (int)p.N_pad && atom_mask[k] > 0.5f);
            if (ok && lane < p.D) {
                const u64 kv_base = (u64)k * hd + (u64)h * p.D;
                Ks[kk * LD + lane] = K[kv_base + lane];
                Vs[kk * LD + lane] = V[kv_base + lane];
            } else {
                Ks[kk * LD + lane] = 0.0f;
                Vs[kk * LD + lane] = 0.0f;
            }
        }
        __syncthreads();

        for (u32 kk = 0; kk < 32u; kk++) {
            const u32 t = t0 + kk;
            const int k = k_base_idx + (int)t;
            const bool k_ok = (k >= 0 && k < (int)p.N_pad && atom_mask[k] > 0.5f);
            if (!k_ok) continue;
            const u32 k_u = atom_uid[k];
            const float kv = Ks[kk * LD + lane];
            const float vv = Vs[kk * LD + lane];
            #pragma unroll
            for (u32 r = 0; r < 8; r++) {
                const u32 q = sg_q0 + r;
                const float dot = warp_sum(q_reg[r] * kv);
                if (q_ok_arr[r] && k_u == q_uid_arr[r]) {
                    const float score = dot * p.scale
                        + bias[((u64)q * 128u + t) * p.bias_stride + p.bias_off + h];
                    if (score > m_i[r]) {
                        const float a = (m_i[r] == -INFINITY_F) ? 0.0f : expf(m_i[r] - score);
                        l_i[r] = l_i[r] * a + 1.0f;
                        o_acc[r] = o_acc[r] * a + vv;
                        m_i[r] = score;
                    } else if (score > -INFINITY_F) {
                        const float prob = expf(score - m_i[r]);
                        l_i[r] += prob;
                        o_acc[r] += prob * vv;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (lane < p.D) {
        #pragma unroll
        for (u32 r = 0; r < 8; r++) {
            const u32 q = sg_q0 + r;
            if (q < p.N_pad) {
                const u64 q_base = (u64)q * hd + (u64)h * p.D;
                const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
            }
        }
    }
}

extern "C" __global__ void chai_opm_8head(const float *A, const float *B, float *O, ChaiOpmParams p) {
    const u32 j = blockIdx.x;
    const u32 i = blockIdx.y;
    const u32 tid = threadIdx.x;
    if (j >= p.T || i >= p.T) return;

    const u32 h = tid >> 5;   // 0..7
    const u32 lane = tid & 31u;
    const u32 a0 = lane >> 3; // 0..3 (2 rows per lane -> 8 rows)
    const u32 b_col = lane & 7u;

    __shared__ float As[16][68];
    __shared__ float Bs[16][68];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const u32 lr = tid >> 4;  // 0..15
    const u32 lc = tid & 15u; // 0..15

    for (u32 s0 = 0; s0 < p.S; s0 += 16u) {
        const u32 s = s0 + lr;
        if (s < p.S) {
            const u64 a_off = ((u64)s * p.T + i) * 64u + lc * 4u;
            const u64 b_off = ((u64)s * p.T + j) * 64u + lc * 4u;
            #pragma unroll
            for (u32 k = 0; k < 4; k++) {
                As[lr][lc * 4u + k] = A[a_off + k];
                Bs[lr][lc * 4u + k] = B[b_off + k];
            }
        } else {
            #pragma unroll
            for (u32 k = 0; k < 4; k++) {
                As[lr][lc * 4u + k] = 0.0f;
                Bs[lr][lc * 4u + k] = 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (u32 ss = 0; ss < 16; ss++) {
            const float bv = Bs[ss][h * 8u + b_col];
            acc0 = fmaf(As[ss][h * 8u + a0], bv, acc0);
            acc1 = fmaf(As[ss][h * 8u + a0 + 4u], bv, acc1);
        }
        __syncthreads();
    }

    float *dst = O + ((u64)i * p.T + j) * 512u + h * 64u;
    dst[a0 * 8u + b_col] = acc0;
    dst[(a0 + 4u) * 8u + b_col] = acc1;
}

extern "C" __global__ void chai_pair_transpose(const float *src, float *dst, ChaiPairTransParams p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 j = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 i = blockIdx.z * blockDim.z + threadIdx.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    dst[((u64)j * p.T + i) * p.C + c] = src[((u64)i * p.T + j) * p.C + c];
}

extern "C" __global__ void chai_add_const(float *X, ChaiAddConstParams p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) X[i] += p.val;
}

extern "C" __global__ void chai_mask_rows(float *X, const float *mask, ChaiMaskRowsParams p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 r = blockIdx.y * blockDim.y + threadIdx.y;
    if (c >= p.dim || r >= p.rows) return;
    if (mask[r] <= 0.5f) X[(u64)r * p.dim + c] = 0.0f;
}

// ============================================================================
// AlphaFold 3 clamped-window atom cross-attention kernels
// ============================================================================

extern "C" __global__ void af3_atom_pair_init(
    const float *ref_pos,
    const float *atom_mask,
    const u32 *atom_uid,
    const float *w_pos,
    const float *w_dist,
    const float *w_mask,
    float *P,
    Af3AtomPairInitParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 t = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 q = blockIdx.z * blockDim.z + threadIdx.z;
    if (c >= p.atom_z || t >= 128u || q >= p.N_pad) return;

    const int k_w = (int)(q / 32u);
    const int max_k0 = max(0, (int)p.N_real - 128);
    const int k_base = clamp_i(k_w * 32 - 48, 0, max_k0);
    const int k = k_base + (int)t;
    float val = 0.0f;
    if (k >= 0 && k < (int)p.N_pad && atom_mask[q] > 0.5f && atom_mask[k] > 0.5f && atom_uid[q] == atom_uid[k]) {
        const float dx = ref_pos[(u64)q * 3u + 0u] - ref_pos[(u64)k * 3u + 0u];
        const float dy = ref_pos[(u64)q * 3u + 1u] - ref_pos[(u64)k * 3u + 1u];
        const float dz = ref_pos[(u64)q * 3u + 2u] - ref_pos[(u64)k * 3u + 2u];
        const float dn = 1.0f / (1.0f + dx * dx + dy * dy + dz * dz);
        const u64 wp = (u64)c * 3u;
        val = w_pos[wp + 0u] * dx + w_pos[wp + 1u] * dy + w_pos[wp + 2u] * dz + w_dist[c] * dn + w_mask[c];
    }
    P[((u64)q * 128u + t) * p.atom_z + c] = val;
}

extern "C" __global__ void af3_atom_pair_add(
    float *P,
    const float *c_q,
    const float *c_k,
    const float *z_p,
    const u32 *atom_tok,
    const float *atom_mask,
    Af3AtomPairAddParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 t = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 q = blockIdx.z * blockDim.z + threadIdx.z;
    if (c >= p.atom_z || t >= 128u || q >= p.N_pad) return;

    const int k_w = (int)(q / 32u);
    const int max_k0 = max(0, (int)p.N_real - 128);
    const int k_base = clamp_i(k_w * 32 - 48, 0, max_k0);
    const int k = k_base + (int)t;
    float acc = c_q[(u64)q * p.atom_z + c];
    if (k >= 0 && k < (int)p.N_pad) {
        acc += c_k[(u64)k * p.atom_z + c];
        if (p.has_z != 0u && atom_mask[q] > 0.5f && atom_mask[k] > 0.5f) {
            const u32 tq = atom_tok[q];
            const u32 tk = atom_tok[k];
            acc += z_p[((u64)tq * p.T + tk) * p.atom_z + c];
        }
    }
    P[((u64)q * 128u + t) * p.atom_z + c] += acc;
}

extern "C" __global__ void af3_atom_window_sdpa(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ bias,
    const float * __restrict__ atom_mask,
    float * __restrict__ O,
    Af3AtomWindowSdpaParams p
) {
    const u32 tid = threadIdx.x;
    const u32 sg = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 h = blockIdx.y;
    if (h >= p.H || p.D == 0u || p.D > 32u) return;

    const u64 hd = (u64)p.H * p.D;
    const int max_k0 = max(0, (int)p.N_real - 128);
    const int k_base_idx = clamp_i((int)blockIdx.x * 32 - 48, 0, max_k0);

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    {
        constexpr int DP = 32;
        constexpr int LDD = 40;
        constexpr int LDB = 36;
        __shared__ u16 Ks[32 * LDD];
        __shared__ u16 Vs[32 * LDD];
        __shared__ float Bs[32 * LDB];

        const int q_block = (int)blockIdx.x * 32;
        const int warp_row0 = (int)(sg * 16u);
        const int q0 = q_block + warp_row0 + (int)(lane >> 2);
        const int q1 = q0 + 8;
        const float scale_log2e = p.scale * LOG2E_F;
        const u64 q_row0_off = (u64)min(q0, (int)p.N_pad - 1) * hd + (u64)h * p.D;

        u32 qa[DP / 16][4];
        fa2_load_q_strided<DP>(Q, q_row0_off, hd, q0, q1, (int)p.N_pad, (int)p.D, scale_log2e, (int)lane, qa);
        float o[DP / 8][4];
        #pragma unroll
        for (int et = 0; et < DP / 8; ++et) {
            o[et][0] = 0.0f; o[et][1] = 0.0f; o[et][2] = 0.0f; o[et][3] = 0.0f;
        }
        float m0 = -INFINITY_F, m1 = -INFINITY_F, l0 = 0.0f, l1 = 0.0f;

        for (u32 t0 = 0; t0 < 128u; t0 += 32u) {
            for (u32 u = tid; u < 32u * 32u; u += 64u) {
                const u32 kk = u >> 5;
                const u32 d = u & 31u;
                const int k = k_base_idx + (int)(t0 + kk);
                u16 kv = 0u, vv = 0u;
                if (k >= 0 && k < (int)p.N_pad && d < p.D && __ldg(atom_mask + k) > 0.5f) {
                    const u64 kvb = (u64)k * hd + (u64)h * p.D + d;
                    kv = f32_to_bf16_rne(__ldg(K + kvb));
                    vv = f32_to_bf16_rne(__ldg(V + kvb));
                }
                Ks[kk * LDD + d] = kv;
                Vs[kk * LDD + d] = vv;
            }
            for (u32 u = tid; u < 32u * 32u; u += 64u) {
                const u32 rq = u >> 5;
                const u32 kk = u & 31u;
                const u32 t = t0 + kk;
                const int q = q_block + (int)rq;
                const int k = k_base_idx + (int)t;
                float bv = -INFINITY_F;
                if (q < (int)p.N_pad && k >= 0 && k < (int)p.N_pad && __ldg(atom_mask + k) > 0.5f) {
                    bv = __ldg(bias + ((u64)q * 128u + t) * p.bias_stride + p.bias_off + h) * LOG2E_F;
                }
                Bs[rq * LDB + kk] = bv;
            }
            __syncthreads();
            fa2_tile_step_bf16<DP, LDD, LDB>(qa, Ks, Vs, Bs, warp_row0, o, m0, m1, l0, l1, (int)lane);
            __syncthreads();
        }
        fa2_store_o_gated_strided<DP>(o, l0, l1, G, O, q_row0_off, hd, q0, q1, (int)p.N_pad, (int)p.D, (int)lane);
        return;
    }
#endif
    const u32 sg_q0 = blockIdx.x * 32u + sg * 8u;

    constexpr u32 LD = 36u;
    __shared__ float Ks[32 * LD];
    __shared__ float Vs[32 * LD];

    float q_reg[8];
    float o_acc[8];
    float m_i[8];
    float l_i[8];
    #pragma unroll
    for (u32 r = 0; r < 8; r++) {
        const u32 q = sg_q0 + r;
        q_reg[r] = (q < p.N_pad && lane < p.D) ? Q[(u64)q * hd + (u64)h * p.D + lane] : 0.0f;
        o_acc[r] = 0.0f;
        m_i[r] = -INFINITY_F;
        l_i[r] = 0.0f;
    }

    for (u32 t0 = 0; t0 < 128u; t0 += 32u) {
        for (u32 r = 0; r < 8; r++) {
            const u32 kk = sg * 8u + r;
            const int k = k_base_idx + (int)(t0 + kk);
            const bool ok = (k >= 0 && k < (int)p.N_pad && atom_mask[k] > 0.5f);
            if (ok && lane < p.D) {
                const u64 kv_base = (u64)k * hd + (u64)h * p.D;
                Ks[kk * LD + lane] = K[kv_base + lane];
                Vs[kk * LD + lane] = V[kv_base + lane];
            } else {
                Ks[kk * LD + lane] = 0.0f;
                Vs[kk * LD + lane] = 0.0f;
            }
        }
        __syncthreads();

        for (u32 kk = 0; kk < 32u; kk++) {
            const u32 t = t0 + kk;
            const int k = k_base_idx + (int)t;
            const bool k_ok = (k >= 0 && k < (int)p.N_pad && atom_mask[k] > 0.5f);
            if (!k_ok) continue;
            const float kv = Ks[kk * LD + lane];
            const float vv = Vs[kk * LD + lane];
            #pragma unroll
            for (u32 r = 0; r < 8; r++) {
                const u32 q = sg_q0 + r;
                const float dot = warp_sum(q_reg[r] * kv);
                if (q < p.N_pad) {
                    const float score = dot * p.scale
                        + bias[((u64)q * 128u + t) * p.bias_stride + p.bias_off + h];
                    if (score > m_i[r]) {
                        const float a = (m_i[r] == -INFINITY_F) ? 0.0f : expf(m_i[r] - score);
                        l_i[r] = l_i[r] * a + 1.0f;
                        o_acc[r] = o_acc[r] * a + vv;
                        m_i[r] = score;
                    } else if (score > -INFINITY_F) {
                        const float prob = expf(score - m_i[r]);
                        l_i[r] += prob;
                        o_acc[r] += prob * vv;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (lane < p.D) {
        #pragma unroll
        for (u32 r = 0; r < 8; r++) {
            const u32 q = sg_q0 + r;
            if (q < p.N_pad) {
                const u64 q_base = (u64)q * hd + (u64)h * p.D;
                const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r] * inv_l);
            }
        }
    }
}

// ============================================================================
// CUDA Diffusion v5 fused kernels: preconditioned AdaLN, fused AdaLN,
// pre-sigmoided gated residual add, and batched gate bias+sigmoid+split.
// ============================================================================

extern "C" __global__ void adaln_presig_f32(
    const float * __restrict__ a,
    const float * __restrict__ scale_sig,
    const float * __restrict__ bias,
    float * __restrict__ out,
    u32 rows,
    u32 dim,
    float eps
) {
    const u32 row = blockIdx.x;
    if (row >= rows) return;
    const u32 tid = threadIdx.x;
    const u32 nt = blockDim.x;
    const u64 base = (u64)row * dim;
    __shared__ float s_buf[32];

    float sum = 0.0f;
    for (u32 c = tid; c < dim; c += nt) sum += a[base + c];
    sum = block_sum(sum, s_buf, tid, nt);
    const float mean = sum / (float)dim;

    float var = 0.0f;
    for (u32 c = tid; c < dim; c += nt) {
        const float d = a[base + c] - mean;
        var += d * d;
    }
    var = block_sum(var, s_buf, tid, nt);
    const float inv_std = rsqrtf(var / (float)dim + eps);

    for (u32 c = tid; c < dim; c += nt) {
        const float xn = (a[base + c] - mean) * inv_std;
        out[base + c] = scale_sig[base + c] * xn + bias[base + c];
    }
}

extern "C" __global__ void adaln_apply_f32(
    const float * __restrict__ a,
    const float * __restrict__ sb,
    float * __restrict__ out,
    u32 rows,
    u32 dim,
    float eps
) {
    const u32 row = blockIdx.x;
    if (row >= rows) return;
    const u32 tid = threadIdx.x;
    const u32 nt = blockDim.x;
    const u64 base = (u64)row * dim;
    const u64 sb_base = (u64)row * (2u * dim);
    __shared__ float s_buf[32];

    float sum = 0.0f;
    for (u32 c = tid; c < dim; c += nt) sum += a[base + c];
    sum = block_sum(sum, s_buf, tid, nt);
    const float mean = sum / (float)dim;

    float var = 0.0f;
    for (u32 c = tid; c < dim; c += nt) {
        const float d = a[base + c] - mean;
        var += d * d;
    }
    var = block_sum(var, s_buf, tid, nt);
    const float inv_std = rsqrtf(var / (float)dim + eps);

    for (u32 c = tid; c < dim; c += nt) {
        const float xn = (a[base + c] - mean) * inv_std;
        const float sc = sigmoid_f(sb[sb_base + c]);
        const float bi = sb[sb_base + dim + c];
        out[base + c] = sc * xn + bi;
    }
}

extern "C" __global__ void gated_add_f32(
    float * __restrict__ dst,
    const float * __restrict__ gate_sig,
    const float * __restrict__ delta,
    u32 n
) {
    const u32 idx = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && ((((u64)dst | (u64)gate_sig | (u64)delta) & 15u) == 0u)) {
        const u32 n4 = n >> 2;
        if (idx < n4) {
            float4 d = reinterpret_cast<const float4 *>(dst)[idx];
            const float4 g = __ldg(reinterpret_cast<const float4 *>(gate_sig) + idx);
            const float4 x = __ldg(reinterpret_cast<const float4 *>(delta) + idx);
            d.x += g.x * x.x;
            d.y += g.y * x.y;
            d.z += g.z * x.z;
            d.w += g.w * x.w;
            reinterpret_cast<float4 *>(dst)[idx] = d;
        }
        return;
    }
    if (idx < n) dst[idx] += gate_sig[idx] * delta[idx];
}

extern "C" __global__ void bias_sigmoid_split_f32(
    const float * __restrict__ raw,
    const float * __restrict__ bias,
    float * __restrict__ out_sig,
    u32 T,
    u32 n_blocks,
    u32 dim
) {
    const u64 idx = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    const u64 row_stride = (u64)n_blocks * dim;
    const u64 total = (u64)T * row_stride;
    if (idx >= total) return;
    const u32 t = (u32)(idx / row_stride);
    const u32 rem = (u32)(idx - (u64)t * row_stride);
    const u32 b = rem / dim;
    const u32 d = rem - b * dim;
    const float v = __ldg(raw + idx) + __ldg(bias + rem);
    out_sig[((u64)b * T + t) * dim + d] = sigmoid_f(v);
}
