// Core CUDA kernels matching ops.metal sections 2-8 (norms, activations, RoPE,
// SDPA, pooling, Fourier, pair ops, triangle mul/attn, MSA, OPM, atom attention).

// ============================================================================
// 2. Normalization
// ============================================================================

extern "C" __global__ void layer_norm(
    const float * __restrict__ X,
    const float * __restrict__ W,
    const float * __restrict__ B,
    float * __restrict__ Y,
    NormParams p
) {
    const u32 row = blockIdx.x;
    if (row >= p.rows) return;
    const u32 tid = threadIdx.x;
    const u32 tg_size = blockDim.x;
    const float *xr = X + (u64)row * p.dim;
    float *yr = Y + (u64)row * p.dim;
    const bool has_w = (p.flags & 1u) != 0u;
    const bool has_b = (p.flags & 2u) != 0u;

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

    for (u32 i = tid; i < p.dim; i += tg_size) {
        float v = (xr[i] - mean) * inv_std;
        if (has_w) v *= W[i];
        if (has_b) v += B[i];
        yr[i] = v;
    }
}

extern "C" __global__ void rms_norm(
    const float * __restrict__ X,
    const float * __restrict__ W,
    float * __restrict__ Y,
    NormParams p
) {
    const u32 row = blockIdx.x;
    if (row >= p.rows) return;
    const u32 tid = threadIdx.x;
    const u32 tg_size = blockDim.x;
    const float *xr = X + (u64)row * p.dim;
    float *yr = Y + (u64)row * p.dim;
    const bool has_w = (p.flags & 1u) != 0u;
    const bool eps_out = (p.flags & 2u) != 0u;

    __shared__ float sbuf[32];
    float sq = 0.0f;
    for (u32 i = tid; i < p.dim; i += tg_size) {
        const float v = xr[i];
        sq += v * v;
    }
    const float tot = block_sum(sq, sbuf, tid, tg_size);
    const float inv_rms = eps_out
        ? (1.0f / (sqrtf(tot) * rsqrtf((float)p.dim) + p.eps))
        : rsqrtf(tot / (float)p.dim + p.eps);

    for (u32 i = tid; i < p.dim; i += tg_size) {
        float v = xr[i] * inv_rms;
        if (has_w) v *= W[i];
        yr[i] = v;
    }
}

extern "C" __global__ void modulate_ln(
    const float * __restrict__ X,
    const float * __restrict__ mod,
    float * __restrict__ Y,
    ModParams p
) {
    const u32 row = blockIdx.x;
    if (row >= p.rows) return;
    const u32 tid = threadIdx.x;
    const u32 tg_size = blockDim.x;
    const float *xr = X + (u64)row * p.dim;
    float *yr = Y + (u64)row * p.dim;
    const float *shift = mod + p.shift_off;
    const float *scale = mod + p.scale_off;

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

    for (u32 i = tid; i < p.dim; i += tg_size) {
        yr[i] = (xr[i] - mean) * inv_std * (1.0f + scale[i]) + shift[i];
    }
}

// Fast 8-warp/block (1 warp/row), float4 single-pass register-cached norms for 4 | dim <= 512.
template <bool IS_RMS, bool IS_MOD>
__device__ __forceinline__ void norm_vec_8w(
    const float * __restrict__ X,
    const float * __restrict__ W,
    const float * __restrict__ B,
    float * __restrict__ Y,
    u32 rows,
    u32 dim,
    float eps,
    u32 flags
) {
    const u32 warp = threadIdx.x >> 5;
    const u32 lane = threadIdx.x & 31u;
    const u32 row = blockIdx.x * 8u + warp;
    if (row >= rows) return;

    const u32 d4 = dim >> 2; // <= 128 -> at most 4 float4s per lane
    const float4 *xr = reinterpret_cast<const float4 *>(X + (u64)row * dim);
    float4 *yr = reinterpret_cast<float4 *>(Y + (u64)row * dim);

    float4 v[4];
    u32 n_it = 0;
    float s = 0.0f;
    float sq = 0.0f;
    for (u32 i = lane; i < d4; i += 32u) {
        const float4 val = __ldg(xr + i);
        v[n_it++] = val;
        if (!IS_RMS) {
            s += (val.x + val.y) + (val.z + val.w);
        } else {
            sq += (val.x * val.x + val.y * val.y) + (val.z * val.z + val.w * val.w);
        }
    }

    if (!IS_RMS) {
        const float mean = warp_sum(s) / (float)dim;
        float vsum = 0.0f;
        for (u32 k = 0; k < n_it; ++k) {
            const float dx = v[k].x - mean;
            const float dy = v[k].y - mean;
            const float dz = v[k].z - mean;
            const float dw = v[k].w - mean;
            vsum += (dx * dx + dy * dy) + (dz * dz + dw * dw);
        }
        const float inv_std = rsqrtf(warp_sum(vsum) / (float)dim + eps);
        const bool has_w = IS_MOD || ((flags & 1u) != 0u);
        const bool has_b = IS_MOD || ((flags & 2u) != 0u);
        const float4 *wr = has_w ? reinterpret_cast<const float4 *>(W) : nullptr;
        const float4 *br = has_b ? reinterpret_cast<const float4 *>(B) : nullptr;
        for (u32 k = 0; k < n_it; ++k) {
            const u32 i = lane + k * 32u;
            float4 o;
            o.x = (v[k].x - mean) * inv_std;
            o.y = (v[k].y - mean) * inv_std;
            o.z = (v[k].z - mean) * inv_std;
            o.w = (v[k].w - mean) * inv_std;
            if (IS_MOD) {
                const float4 sc = __ldg(wr + i);
                const float4 sh = __ldg(br + i);
                o.x = o.x * (1.0f + sc.x) + sh.x;
                o.y = o.y * (1.0f + sc.y) + sh.y;
                o.z = o.z * (1.0f + sc.z) + sh.z;
                o.w = o.w * (1.0f + sc.w) + sh.w;
            } else {
                if (has_w) {
                    const float4 wv = __ldg(wr + i);
                    o.x *= wv.x; o.y *= wv.y; o.z *= wv.z; o.w *= wv.w;
                }
                if (has_b) {
                    const float4 bv = __ldg(br + i);
                    o.x += bv.x; o.y += bv.y; o.z += bv.z; o.w += bv.w;
                }
            }
            yr[i] = o;
        }
    } else {
        const float tot = warp_sum(sq);
        const bool has_w = (flags & 1u) != 0u;
        const bool eps_out = (flags & 2u) != 0u;
        const float inv_rms = eps_out
            ? (1.0f / (sqrtf(tot) * rsqrtf((float)dim) + eps))
            : rsqrtf(tot / (float)dim + eps);
        const float4 *wr = has_w ? reinterpret_cast<const float4 *>(W) : nullptr;
        for (u32 k = 0; k < n_it; ++k) {
            const u32 i = lane + k * 32u;
            float4 o;
            o.x = v[k].x * inv_rms;
            o.y = v[k].y * inv_rms;
            o.z = v[k].z * inv_rms;
            o.w = v[k].w * inv_rms;
            if (has_w) {
                const float4 wv = __ldg(wr + i);
                o.x *= wv.x; o.y *= wv.y; o.z *= wv.z; o.w *= wv.w;
            }
            yr[i] = o;
        }
    }
}

extern "C" __global__ void layer_norm_vec(
    const float * __restrict__ X,
    const float * __restrict__ W,
    const float * __restrict__ B,
    float * __restrict__ Y,
    NormParams p
) {
    norm_vec_8w<false, false>(X, W, B, Y, p.rows, p.dim, p.eps, p.flags);
}

extern "C" __global__ void rms_norm_vec(
    const float * __restrict__ X,
    const float * __restrict__ W,
    float * __restrict__ Y,
    NormParams p
) {
    norm_vec_8w<true, false>(X, W, nullptr, Y, p.rows, p.dim, p.eps, p.flags);
}

extern "C" __global__ void modulate_ln_vec(
    const float * __restrict__ X,
    const float * __restrict__ mod,
    float * __restrict__ Y,
    ModParams p
) {
    norm_vec_8w<false, true>(X, mod + p.scale_off, mod + p.shift_off, Y, p.rows, p.dim, p.eps, 3u);
}

// ============================================================================
// 3. Elementwise activations & residual ops
// ============================================================================

extern "C" __global__ void silu_inplace(float *X, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && (((u64)X & 15u) == 0u)) {
        const u32 n4 = n >> 2;
        if (i < n4) {
            float4 v = reinterpret_cast<const float4 *>(X)[i];
            v.x = silu_f(v.x); v.y = silu_f(v.y); v.z = silu_f(v.z); v.w = silu_f(v.w);
            reinterpret_cast<float4 *>(X)[i] = v;
        }
        return;
    }
    if (i < n) X[i] = silu_f(X[i]);
}

extern "C" __global__ void silu_mul(const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ O, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && ((((u64)A | (u64)B | (u64)O) & 15u) == 0u)) {
        const u32 n4 = n >> 2;
        if (i < n4) {
            const float4 a = __ldg(reinterpret_cast<const float4 *>(A) + i);
            const float4 b = __ldg(reinterpret_cast<const float4 *>(B) + i);
            reinterpret_cast<float4 *>(O)[i] = make_float4(
                silu_f(a.x) * b.x, silu_f(a.y) * b.y, silu_f(a.z) * b.z, silu_f(a.w) * b.w
            );
        }
        return;
    }
    if (i < n) O[i] = silu_f(A[i]) * B[i];
}

extern "C" __global__ void swiglu_split(const float *X, float *O, SplitParams p) {
    const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= p.rows || j >= p.half_dim) return;
    const u64 base = (u64)r * (2u * p.half_dim);
    O[(u64)r * p.half_dim + j] = silu_f(X[base + j]) * X[base + p.half_dim + j];
}

extern "C" __global__ void gated_add(float *X, const float *Y, const float *mod, GateParams p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= p.rows || c >= p.dim) return;
    const u64 idx = (u64)r * p.dim + c;
    X[idx] += mod[p.gate_off + c] * Y[idx];
}

extern "C" __global__ void add_scaled(float * __restrict__ X, const float * __restrict__ Y, ScaleAddParams p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((p.n & 3u) == 0u && ((((u64)X | (u64)Y) & 15u) == 0u)) {
        const u32 n4 = p.n >> 2;
        if (i < n4) {
            float4 x = reinterpret_cast<const float4 *>(X)[i];
            const float4 y = __ldg(reinterpret_cast<const float4 *>(Y) + i);
            x.x = fmaf(p.alpha, y.x, x.x);
            x.y = fmaf(p.alpha, y.y, x.y);
            x.z = fmaf(p.alpha, y.z, x.z);
            x.w = fmaf(p.alpha, y.w, x.w);
            reinterpret_cast<float4 *>(X)[i] = x;
        }
        return;
    }
    if (i < p.n) X[i] += p.alpha * Y[i];
}

extern "C" __global__ void clip_inplace(float *X, ClipParams p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.n) X[i] = clamp_f(X[i], -p.limit, p.limit);
}

// ============================================================================
// 4. Rotary Position Embeddings & QKV split
// ============================================================================

extern "C" __global__ void rope_1d(float *X, const float *cos_tab, const float *sin_tab, Rope1DParams p) {
    const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 h = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 l = blockIdx.z * blockDim.z + threadIdx.z;
    const u32 half_d = p.D >> 1;
    if (j >= half_d || h >= p.H || l >= p.L) return;
    const u64 base = ((u64)l * p.H + h) * p.D;
    const float x1 = X[base + j];
    const float x2 = X[base + j + half_d];
    const float c1 = cos_tab[(u64)l * p.D + j];
    const float s1 = sin_tab[(u64)l * p.D + j];
    const float c2 = cos_tab[(u64)l * p.D + j + half_d];
    const float s2 = sin_tab[(u64)l * p.D + j + half_d];
    X[base + j]          = x1 * c1 - x2 * s1;
    X[base + j + half_d] = x2 * c2 + x1 * s2;
}

extern "C" __global__ void rope_nd(float *X, const float *cos_tab, const float *sin_tab, RopeNDParams p) {
    const u32 pair = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 h = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 l = blockIdx.z * blockDim.z + threadIdx.z;
    const u32 half_d = p.D >> 1;
    if (pair >= half_d || h >= p.H || l >= p.L) return;
    const u64 base = (u64)l * p.qkv_stride + p.qkv_off + (u64)h * p.D + pair * 2u;
    const float even = X[base];
    const float odd  = X[base + 1u];
    const float c = cos_tab[(u64)l * half_d + pair];
    const float s = sin_tab[(u64)l * half_d + pair];
    X[base]      = even * c - odd * s;
    X[base + 1u] = even * s + odd * c;
}

extern "C" __global__ void split_qkv(const float *QKV, float *Q, float *K, float *V, SplitQkvParams p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 l = blockIdx.y * blockDim.y + threadIdx.y;
    if (l >= p.L || c >= p.C) return;
    const u64 src = (u64)l * (3u * p.C);
    const u64 dst = (u64)l * p.C + c;
    Q[dst] = QKV[src + c];
    K[dst] = QKV[src + p.C + c];
    V[dst] = QKV[src + 2u * p.C + c];
}

// ============================================================================
// 5. Online-softmax SDPA (global + block-local window)
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int DP>
__device__ __forceinline__ void sdpa_fa2_run(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const u8 * __restrict__ mask_buf,
    float * __restrict__ O,
    SdpaParams p,
    u16 *Ks,
    u16 *Vs,
    float *Bs,
    u32 tid,
    u32 warp,
    u32 lane,
    int q_block,
    u32 h,
    u32 h_kv,
    u64 hd_q,
    u64 hd_kv,
    int warp_row0,
    int i0,
    int i1,
    float scale_log2e,
    u32 k_lo,
    u32 k_hi
) {
    constexpr int LDB = 36;
    constexpr int LDD = DP + 8;
    const u32 *seq_ids = (const u32 *)mask_buf;
    const float *attn_bias = (const float *)mask_buf;
    u32 qa[DP / 16][4];
    fa2_load_q_strided<DP>(Q, (u64)min(i0, (int)p.L - 1) * hd_q + (u64)h * p.D, hd_q, i0, i1, (int)p.L, (int)p.D, scale_log2e, (int)lane, qa);
    float o[DP / 8][4];
    #pragma unroll
    for (int et = 0; et < DP / 8; ++et) {
        o[et][0] = 0.0f; o[et][1] = 0.0f; o[et][2] = 0.0f; o[et][3] = 0.0f;
    }
    float m0 = -INFINITY_F, m1 = -INFINITY_F, l0 = 0.0f, l1 = 0.0f;

    for (u32 k0 = k_lo; k0 < k_hi; k0 += 32u) {
        for (u32 u = tid; u < 32u * (u32)DP; u += 128u) {
            const u32 kk = u / (u32)DP;
            const u32 d = u - kk * (u32)DP;
            const u32 k = k0 + kk;
            u16 kv = 0u, vv = 0u;
            if (k < k_hi && d < p.D) {
                const u64 kvb = (u64)k * hd_kv + (u64)h_kv * p.D + d;
                kv = f32_to_bf16_rne(__ldg(K + kvb));
                vv = f32_to_bf16_rne(__ldg(V + kvb));
            }
            Ks[kk * LDD + d] = kv;
            Vs[kk * LDD + d] = vv;
        }
        for (u32 u = tid; u < 64u * 32u; u += 128u) {
            const u32 rq = u >> 5;
            const u32 kk = u & 31u;
            const int l = q_block + (int)rq;
            const u32 k = k0 + kk;
            float bv = -INFINITY_F;
            if (l < (int)p.L && k < k_hi) {
                bool ok = true;
                if (p.n_queries > 0u) {
                    const int bs = (l / (int)p.n_queries) * (int)p.n_queries;
                    const int off_lo = (int)((p.n_keys - p.n_queries) / 2u);
                    const int off_hi = (int)((p.n_queries + p.n_keys) / 2u);
                    ok = ((int)k >= max(0, bs - off_lo)) && ((int)k < min((int)p.L, bs + off_hi));
                }
                if (ok && p.mask_mode == 1u) ok = (mask_buf[(u64)l * p.L + k] != 0u);
                if (ok && p.mask_mode == 2u) ok = (seq_ids[k] == seq_ids[l]);
                if (ok && p.mask_mode == 3u) ok = (seq_ids[k] <= seq_ids[l]);
                if (ok) {
                    bv = (p.mask_mode == 4u)
                        ? (__ldg(attn_bias + ((u64)l * p.L + k) * p.H_q + h) * LOG2E_F)
                        : 0.0f;
                }
            }
            Bs[rq * LDB + kk] = bv;
        }
        __syncthreads();
        fa2_tile_step_bf16<DP, LDD, LDB>(qa, Ks, Vs, Bs, warp_row0, o, m0, m1, l0, l1, (int)lane);
        __syncthreads();
    }

    fa2_store_o_strided<DP>(o, l0, l1, O, (u64)min(i0, (int)p.L - 1) * hd_q + (u64)h * p.D, hd_q, i0, i1, (int)p.L, (int)p.D, (int)lane);
}
#endif

extern "C" __global__ void sdpa(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const u8 * __restrict__ mask_buf,
    float * __restrict__ O,
    SdpaParams p
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (p.D <= 128u) {
        constexpr int LDB = 36;
        __shared__ u16 Ks[32 * 136];
        __shared__ u16 Vs[32 * 136];
        __shared__ float Bs[64 * LDB];

        const u32 tid = threadIdx.x;
        const u32 warp = tid >> 5;
        const u32 lane = tid & 31u;
        const int q_block = (int)blockIdx.x * 64;
        const u32 h = blockIdx.y;
        if (h >= p.H_q) return;

        const u32 h_kv = h / (p.H_q / p.H_kv);
        const u64 hd_q = (u64)p.H_q * p.D;
        const u64 hd_kv = (u64)p.H_kv * p.D;
        const int warp_row0 = (int)(warp * 16u);
        const int i0 = q_block + warp_row0 + (int)(lane >> 2);
        const int i1 = i0 + 8;
        const float scale_log2e = p.scale * LOG2E_F;

        u32 k_lo = 0u;
        u32 k_hi = p.L;
        if (p.n_queries > 0u) {
            const int l_min = q_block;
            const int l_max = min((int)p.L - 1, q_block + 63);
            const int b_min = (l_min / (int)p.n_queries) * (int)p.n_queries;
            const int b_max = (l_max / (int)p.n_queries) * (int)p.n_queries;
            const int off_lo = (int)((p.n_keys - p.n_queries) / 2u);
            const int off_hi = (int)((p.n_queries + p.n_keys) / 2u);
            k_lo = (u32)max(0, b_min - off_lo);
            k_hi = (u32)min((int)p.L, b_max + off_hi);
        }

        if (p.D <= 32u) {
            sdpa_fa2_run<32>(Q, K, V, mask_buf, O, p, Ks, Vs, Bs, tid, warp, lane, q_block, h, h_kv, hd_q, hd_kv, warp_row0, i0, i1, scale_log2e, k_lo, k_hi);
        } else if (p.D <= 64u) {
            sdpa_fa2_run<64>(Q, K, V, mask_buf, O, p, Ks, Vs, Bs, tid, warp, lane, q_block, h, h_kv, hd_q, hd_kv, warp_row0, i0, i1, scale_log2e, k_lo, k_hi);
        } else {
            sdpa_fa2_run<128>(Q, K, V, mask_buf, O, p, Ks, Vs, Bs, tid, warp, lane, q_block, h, h_kv, hd_q, hd_kv, warp_row0, i0, i1, scale_log2e, k_lo, k_hi);
        }
        return;
    }
#endif
    const u32 l = blockIdx.x;
    const u32 h = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (l >= p.L || h >= p.H_q) return;

    const u32 h_kv = h / (p.H_q / p.H_kv);
    const u64 q_base = ((u64)l * p.H_q + h) * p.D;

    float q_reg[8];
    float acc[8];
    const u32 chunks = (p.D + 31u) >> 5;
    for (u32 c = 0; c < chunks; c++) {
        const u32 d = lane + c * 32u;
        q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    u32 k_lo = 0u;
    u32 k_hi = p.L;
    if (p.n_queries > 0u) {
        const int block_start = (int)((l / p.n_queries) * p.n_queries);
        const int off_lo = (int)((p.n_keys - p.n_queries) / 2u);
        const int off_hi = (int)((p.n_queries + p.n_keys) / 2u);
        k_lo = (u32)max(0, block_start - off_lo);
        k_hi = (u32)min((int)p.L, block_start + off_hi);
    }

    const u32 *seq_ids = (const u32 *)mask_buf;
    const float *attn_bias = (const float *)mask_buf;
    const u32 q_sid = (p.mask_mode == 2u || p.mask_mode == 3u) ? seq_ids[l] : 0u;

    float m_i = -INFINITY_F;
    float l_i = 0.0f;

    for (u32 k = k_lo; k < k_hi; k++) {
        if (p.mask_mode == 1u && mask_buf[(u64)l * p.L + k] == 0u) continue;
        if (p.mask_mode == 2u && seq_ids[k] != q_sid) continue;
        if (p.mask_mode == 3u && seq_ids[k] > q_sid) continue;
        const u64 kv_base = ((u64)k * p.H_kv + h_kv) * p.D;
        float partial = 0.0f;
        for (u32 c = 0; c < chunks; c++) {
            const u32 d = lane + c * 32u;
            if (d < p.D) partial += q_reg[c] * K[kv_base + d];
        }
        float score = warp_sum(partial) * p.scale;
        if (p.mask_mode == 4u) {
            score += attn_bias[((u64)l * p.L + k) * p.H_q + h];
        }
        if (score > m_i) {
            const float alpha = (m_i == -INFINITY_F) ? 0.0f : expf(m_i - score);
            l_i = l_i * alpha + 1.0f;
            for (u32 c = 0; c < chunks; c++) {
                const u32 d = lane + c * 32u;
                if (d < p.D) acc[c] = acc[c] * alpha + V[kv_base + d];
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
        if (d < p.D) O[q_base + d] = acc[c] * inv_l;
    }
}

// ============================================================================
// 6. Gather, Pool, Fourier, CopyCols
// ============================================================================

extern "C" __global__ void gather_rows(const float *src, const u32 *idx, float *out, GatherParams p) {
    const u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= p.n_out || d >= p.dim) return;
    out[(u64)i * p.dim + d] = src[(u64)idx[i] * p.dim + d];
}

extern "C" __global__ void pool_tokens(const float *src, const u32 *pool_idx, const float *pool_w, float *out, PoolParams p) {
    const u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 t = blockIdx.y * blockDim.y + threadIdx.y;
    if (t >= p.n_tokens || d >= p.dim) return;
    float acc = 0.0f;
    const u64 row = (u64)t * p.max_atoms;
    for (u32 a = 0; a < p.max_atoms; a++) {
        const float w = pool_w[row + a];
        if (w != 0.0f) acc += src[(u64)pool_idx[row + a] * p.dim + d] * w;
    }
    out[(u64)t * p.dim + d] = acc;
}

extern "C" __global__ void fourier_encode(const float *pos, const float *freqs, float *out, FourierParams p) {
    const u32 f = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 a = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 n = blockIdx.z * blockDim.z + threadIdx.z;
    if (f >= p.num_freqs || a >= p.in_dim || n >= p.N) return;
    const float angle = pos[(u64)n * p.in_dim + a] * freqs[f];
    const u64 base = (u64)n * p.out_stride + p.out_off + (u64)a * (2u * p.num_freqs);
    out[base + f]               = sinf(angle);
    out[base + p.num_freqs + f] = cosf(angle);
}

extern "C" __global__ void copy_cols(const float *src, float *dst, CopyColsParams p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= p.rows || c >= p.cols) return;
    dst[(u64)r * p.dst_stride + p.dst_off + c] = src[(u64)r * p.src_stride + p.src_off + c];
}

// ============================================================================
// 7. Confidence Head kernels
// ============================================================================

extern "C" __global__ void sigmoid_mul(const float * __restrict__ gate, const float * __restrict__ val, float * __restrict__ out, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && ((((u64)gate | (u64)val | (u64)out) & 15u) == 0u)) {
        const u32 n4 = n >> 2;
        if (i < n4) {
            const float4 g = __ldg(reinterpret_cast<const float4 *>(gate) + i);
            const float4 v = __ldg(reinterpret_cast<const float4 *>(val) + i);
            reinterpret_cast<float4 *>(out)[i] = make_float4(
                sigmoid_f(g.x) * v.x, sigmoid_f(g.y) * v.y, sigmoid_f(g.z) * v.z, sigmoid_f(g.w) * v.w
            );
        }
        return;
    }
    if (i < n) out[i] = sigmoid_f(gate[i]) * val[i];
}

extern "C" __global__ void sigmoid_mul_add(float * __restrict__ dst, const float * __restrict__ gate, const float * __restrict__ val, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && ((((u64)dst | (u64)gate | (u64)val) & 15u) == 0u)) {
        const u32 n4 = n >> 2;
        if (i < n4) {
            float4 d = reinterpret_cast<const float4 *>(dst)[i];
            const float4 g = __ldg(reinterpret_cast<const float4 *>(gate) + i);
            const float4 v = __ldg(reinterpret_cast<const float4 *>(val) + i);
            d.x = fmaf(sigmoid_f(g.x), v.x, d.x);
            d.y = fmaf(sigmoid_f(g.y), v.y, d.y);
            d.z = fmaf(sigmoid_f(g.z), v.z, d.z);
            d.w = fmaf(sigmoid_f(g.w), v.w, d.w);
            reinterpret_cast<float4 *>(dst)[i] = d;
        }
        return;
    }
    if (i < n) dst[i] += sigmoid_f(gate[i]) * val[i];
}

extern "C" __global__ void relu_inplace(float *X, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && (((u64)X & 15u) == 0u)) {
        const u32 n4 = n >> 2;
        if (i < n4) {
            float4 v = reinterpret_cast<const float4 *>(X)[i];
            v.x = fmaxf(v.x, 0.0f); v.y = fmaxf(v.y, 0.0f);
            v.z = fmaxf(v.z, 0.0f); v.w = fmaxf(v.w, 0.0f);
            reinterpret_cast<float4 *>(X)[i] = v;
        }
        return;
    }
    if (i < n) X[i] = fmaxf(X[i], 0.0f);
}

extern "C" __global__ void pair_outer_sum(
    float *Z,
    const float *A,
    const float *B,
    const u32 *dist_bin,
    const float *dist_w,
    PairOuterParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 j = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 i = blockIdx.z * blockDim.z + threadIdx.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    const u64 z_idx = ((u64)i * p.T + j) * p.C + c;
    if (p.mode == 0u) {
        const u32 bin = dist_bin[(u64)i * p.T + j];
        Z[z_idx] = A[(u64)i * p.C + c] + B[(u64)j * p.C + c] + dist_w[(u64)c * p.dist_stride + bin];
    } else {
        Z[z_idx] += A[(u64)i * (2u * p.C) + c] + A[(u64)j * (2u * p.C) + p.C + c];
    }
}

extern "C" __global__ void tri_mul_contract(const float * __restrict__ A, const float * __restrict__ B, float * __restrict__ O, TriMulParams p) {
    const u32 tid = threadIdx.x;
    const u32 c0 = blockIdx.x * 16u;
    const u32 j0 = blockIdx.y * 16u;
    const u32 i0 = blockIdx.z * 16u;

    const u32 lt_c = tid & 15u;
    const u32 lt_row = tid >> 4;
    const u32 c_load = c0 + lt_c;
    const u32 ri_load = i0 + lt_row;
    const u32 rj_load = j0 + lt_row;

    const u32 tc = tid & 15u;
    const u32 tj_sub = (tid >> 4) & 3u;
    const u32 ti_sub = (tid >> 6) & 3u;
    const u32 c_out = c0 + tc;

    __shared__ float As[4][16][16];
    __shared__ float Bs[4][16][16];

    float acc[4][4];
    #pragma unroll
    for (u32 r = 0; r < 4; r++)
        #pragma unroll
        for (u32 col = 0; col < 4; col++)
            acc[r][col] = 0.0f;

    const u64 stride_t = (u64)p.T * p.C;
    for (u32 k0 = 0; k0 < p.T; k0 += 4u) {
        if (p.outgoing != 0u) {
            const bool ok_a = (ri_load < p.T && c_load < p.C);
            const bool ok_b = (rj_load < p.T && c_load < p.C);
            const u64 base_a = (u64)ri_load * stride_t + c_load;
            const u64 base_b = (u64)rj_load * stride_t + c_load;
            #pragma unroll
            for (u32 kk = 0; kk < 4; kk++) {
                const u32 k = k0 + kk;
                As[kk][lt_row][lt_c] = (ok_a && k < p.T) ? A[base_a + (u64)k * p.C] : 0.0f;
                Bs[kk][lt_row][lt_c] = (ok_b && k < p.T) ? B[base_b + (u64)k * p.C] : 0.0f;
            }
        } else {
            const bool ok_a = (ri_load < p.T && c_load < p.C);
            const bool ok_b = (rj_load < p.T && c_load < p.C);
            const u64 col_a = (u64)ri_load * p.C + c_load;
            const u64 col_b = (u64)rj_load * p.C + c_load;
            #pragma unroll
            for (u32 kk = 0; kk < 4; kk++) {
                const u32 k = k0 + kk;
                As[kk][lt_row][lt_c] = (ok_a && k < p.T) ? A[(u64)k * stride_t + col_a] : 0.0f;
                Bs[kk][lt_row][lt_c] = (ok_b && k < p.T) ? B[(u64)k * stride_t + col_b] : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (u32 kk = 0; kk < 4; kk++) {
            const float a0 = As[kk][ti_sub * 4u + 0u][tc];
            const float a1 = As[kk][ti_sub * 4u + 1u][tc];
            const float a2 = As[kk][ti_sub * 4u + 2u][tc];
            const float a3 = As[kk][ti_sub * 4u + 3u][tc];
            const float b0 = Bs[kk][tj_sub * 4u + 0u][tc];
            const float b1 = Bs[kk][tj_sub * 4u + 1u][tc];
            const float b2 = Bs[kk][tj_sub * 4u + 2u][tc];
            const float b3 = Bs[kk][tj_sub * 4u + 3u][tc];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        __syncthreads();
    }

    if (c_out < p.C) {
        #pragma unroll
        for (u32 r = 0; r < 4; r++) {
            const u32 i = i0 + ti_sub * 4u + r;
            if (i >= p.T) continue;
            #pragma unroll
            for (u32 col = 0; col < 4; col++) {
                const u32 j = j0 + tj_sub * 4u + col;
                if (j < p.T) O[((u64)i * p.T + j) * p.C + c_out] = acc[r][col];
            }
        }
    }
}

extern "C" __global__ void pair_sym_add(const float *src, float *out, PairSymParams p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 j = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 i = blockIdx.z * blockDim.z + threadIdx.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    out[((u64)i * p.T + j) * p.C + c] = src[((u64)i * p.T + j) * p.C + c] + src[((u64)j * p.T + i) * p.C + c];
}

extern "C" __global__ void plddt_project(const float *A, const float *W, const u32 *slot_idx, float *out, PlddtProjParams p) {
    const u32 b = blockIdx.x;
    const u32 n = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (b >= p.n_bins || n >= p.N) return;
    const u32 slot = min(slot_idx[n], p.max_slots - 1u);
    const float *ar = A + (u64)n * p.D;
    const float *wr = W + ((u64)slot * p.D) * p.n_bins + b;
    float sum = 0.0f;
    for (u32 d = lane; d < p.D; d += 32u) {
        sum += ar[d] * wr[(u64)d * p.n_bins];
    }
    sum = warp_sum(sum);
    if (lane == 0u) out[(u64)n * p.n_bins + b] = sum;
}

// ============================================================================
// 8. AF3 / Boltz-2 kernels
// ============================================================================

extern "C" __global__ void tri_mul_packed(const float * __restrict__ AB, float * __restrict__ O, TriMulParams p) {
    const u32 tid = threadIdx.x;
    const u32 c0 = blockIdx.x * 16u;
    const u32 j0 = blockIdx.y * 16u;
    const u32 i0 = blockIdx.z * 16u;

    const u32 lt_c = tid & 15u;
    const u32 lt_row = tid >> 4;
    const u32 c_load = c0 + lt_c;
    const u32 ri_load = i0 + lt_row;
    const u32 rj_load = j0 + lt_row;

    const u32 tc = tid & 15u;
    const u32 tj_sub = (tid >> 4) & 3u;
    const u32 ti_sub = (tid >> 6) & 3u;
    const u32 c_out = c0 + tc;

    __shared__ float As[4][16][16];
    __shared__ float Bs[4][16][16];

    float acc[4][4];
    #pragma unroll
    for (u32 r = 0; r < 4; r++)
        #pragma unroll
        for (u32 col = 0; col < 4; col++)
            acc[r][col] = 0.0f;

    const u64 c2 = (u64)p.C * 2u;
    const u64 stride_t = (u64)p.T * c2;
    for (u32 k0 = 0; k0 < p.T; k0 += 4u) {
        if (p.outgoing != 0u) {
            const bool ok_a = (ri_load < p.T && c_load < p.C);
            const bool ok_b = (rj_load < p.T && c_load < p.C);
            const u64 base_a = (u64)ri_load * stride_t + c_load;
            const u64 base_b = (u64)rj_load * stride_t + p.C + c_load;
            #pragma unroll
            for (u32 kk = 0; kk < 4; kk++) {
                const u32 k = k0 + kk;
                As[kk][lt_row][lt_c] = (ok_a && k < p.T) ? AB[base_a + (u64)k * c2] : 0.0f;
                Bs[kk][lt_row][lt_c] = (ok_b && k < p.T) ? AB[base_b + (u64)k * c2] : 0.0f;
            }
        } else {
            const bool ok_a = (ri_load < p.T && c_load < p.C);
            const bool ok_b = (rj_load < p.T && c_load < p.C);
            const u64 col_a = (u64)ri_load * c2 + c_load;
            const u64 col_b = (u64)rj_load * c2 + p.C + c_load;
            #pragma unroll
            for (u32 kk = 0; kk < 4; kk++) {
                const u32 k = k0 + kk;
                As[kk][lt_row][lt_c] = (ok_a && k < p.T) ? AB[(u64)k * stride_t + col_a] : 0.0f;
                Bs[kk][lt_row][lt_c] = (ok_b && k < p.T) ? AB[(u64)k * stride_t + col_b] : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (u32 kk = 0; kk < 4; kk++) {
            const float a0 = As[kk][ti_sub * 4u + 0u][tc];
            const float a1 = As[kk][ti_sub * 4u + 1u][tc];
            const float a2 = As[kk][ti_sub * 4u + 2u][tc];
            const float a3 = As[kk][ti_sub * 4u + 3u][tc];
            const float b0 = Bs[kk][tj_sub * 4u + 0u][tc];
            const float b1 = Bs[kk][tj_sub * 4u + 1u][tc];
            const float b2 = Bs[kk][tj_sub * 4u + 2u][tc];
            const float b3 = Bs[kk][tj_sub * 4u + 3u][tc];
            acc[0][0] += a0 * b0; acc[0][1] += a0 * b1; acc[0][2] += a0 * b2; acc[0][3] += a0 * b3;
            acc[1][0] += a1 * b0; acc[1][1] += a1 * b1; acc[1][2] += a1 * b2; acc[1][3] += a1 * b3;
            acc[2][0] += a2 * b0; acc[2][1] += a2 * b1; acc[2][2] += a2 * b2; acc[2][3] += a2 * b3;
            acc[3][0] += a3 * b0; acc[3][1] += a3 * b1; acc[3][2] += a3 * b2; acc[3][3] += a3 * b3;
        }
        __syncthreads();
    }

    if (c_out < p.C) {
        #pragma unroll
        for (u32 r = 0; r < 4; r++) {
            const u32 i = i0 + ti_sub * 4u + r;
            if (i >= p.T) continue;
            #pragma unroll
            for (u32 col = 0; col < 4; col++) {
                const u32 j = j0 + tj_sub * 4u + col;
                if (j < p.T) O[((u64)i * p.T + j) * p.C + c_out] = acc[r][col];
            }
        }
    }
}

// Triangle Attention: 128 threads (4 warps), 32 queries/block, BK=32 tile in SMEM for D <= 64,
// clean warp-online fallback for D > 64. NOTE: arg 6 = TriAttnParams, arg 7 = pair_mask!
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int DP>
__device__ __forceinline__ void tri_attn_fa2_run(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ B,
    float * __restrict__ O,
    TriAttnParams p,
    const float * __restrict__ pair_mask,
    u16 *Ks,
    u16 *Vs,
    float *Bs,
    u32 tid,
    u32 lane,
    u32 fixed_pos,
    u32 h,
    u64 hd,
    int q_block,
    int warp_row0,
    int qp0,
    int qp1,
    float scale_log2e,
    u64 q_stride,
    u64 q_row0_off
) {
    constexpr int LDB = 36;
    constexpr int LDD = DP + 8;
    u32 qa[DP / 16][4];
    fa2_load_q_strided<DP>(Q, q_row0_off, q_stride, qp0, qp1, (int)p.T, (int)p.D, scale_log2e, (int)lane, qa);
    float o[DP / 8][4];
    #pragma unroll
    for (int et = 0; et < DP / 8; ++et) {
        o[et][0] = 0.0f; o[et][1] = 0.0f; o[et][2] = 0.0f; o[et][3] = 0.0f;
    }
    float m0 = -INFINITY_F, m1 = -INFINITY_F, l0 = 0.0f, l1 = 0.0f;

    for (u32 k0 = 0; k0 < p.T; k0 += 32u) {
        for (u32 u = tid; u < 32u * (u32)DP; u += 128u) {
            const u32 kk = u / (u32)DP;
            const u32 d = u - kk * (u32)DP;
            const u32 k = k0 + kk;
            u16 kv = 0u, vv = 0u;
            if (k < p.T && d < p.D) {
                const u64 kvb = (p.starting != 0u)
                    ? (((u64)fixed_pos * p.T + k) * hd + (u64)h * p.D + d)
                    : (((u64)k * p.T + fixed_pos) * hd + (u64)h * p.D + d);
                kv = f32_to_bf16_rne(__ldg(K + kvb));
                vv = f32_to_bf16_rne(__ldg(V + kvb));
            }
            Ks[kk * LDD + d] = kv;
            Vs[kk * LDD + d] = vv;
        }
        for (u32 u = tid; u < 64u * 32u; u += 128u) {
            const u32 rq = (p.starting != 0u) ? (u >> 5) : (u & 63u);
            const u32 kk = (p.starting != 0u) ? (u & 31u) : (u >> 6);
            const int qp = q_block + (int)rq;
            const u32 k = k0 + kk;
            float bv = -INFINITY_F;
            if (qp < (int)p.T && k < p.T) {
                const u64 b_idx = (p.starting != 0u)
                    ? (((u64)qp * p.T + k) * p.H + h)
                    : (((u64)k * p.T + qp) * p.H + h);
                const float m_val = (p.has_mask != 0u)
                    ? __ldg(pair_mask + ((p.starting != 0u) ? ((u64)fixed_pos * p.T + k) : ((u64)k * p.T + fixed_pos)))
                    : 1.0f;
                bv = (m_val > 0.0f) ? (__ldg(B + b_idx) * LOG2E_F) : -INFINITY_F;
            }
            Bs[rq * LDB + kk] = bv;
        }
        __syncthreads();
        fa2_tile_step_bf16<DP, LDD, LDB>(qa, Ks, Vs, Bs, warp_row0, o, m0, m1, l0, l1, (int)lane);
        __syncthreads();
    }

    fa2_store_o_gated_strided<DP>(o, l0, l1, G, O, q_row0_off, q_stride, qp0, qp1, (int)p.T, (int)p.D, (int)lane);
}
#endif

extern "C" __global__ void tri_attn(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ B,
    float * __restrict__ O,
    TriAttnParams p,
    const float * __restrict__ pair_mask
) {
    const u32 tid = threadIdx.x;
    const u32 sg = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 fixed_pos = blockIdx.y;
    const u32 h = blockIdx.z;
    if (fixed_pos >= p.T || h >= p.H) return;

    const u64 hd = (u64)p.H * p.D;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (p.D <= 64u) {
        __shared__ u16 Ks[32 * 72];
        __shared__ u16 Vs[32 * 72];
        __shared__ float Bs[64 * 36];

        const int q_block = (int)blockIdx.x * 64;
        const int warp_row0 = (int)(sg * 16u);
        const int qp0 = q_block + warp_row0 + (int)(lane >> 2);
        const int qp1 = qp0 + 8;
        const float scale_log2e = p.scale * LOG2E_F;
        const u64 q_stride = (p.starting != 0u) ? hd : ((u64)p.T * hd);
        const u64 q_row0_off = (p.starting != 0u)
            ? (((u64)fixed_pos * p.T + (u64)min(qp0, (int)p.T - 1)) * hd + (u64)h * p.D)
            : (((u64)min(qp0, (int)p.T - 1) * p.T + fixed_pos) * hd + (u64)h * p.D);

        if (p.D <= 16u) {
            tri_attn_fa2_run<16>(Q, K, V, G, B, O, p, pair_mask, Ks, Vs, Bs, tid, lane, fixed_pos, h, hd, q_block, warp_row0, qp0, qp1, scale_log2e, q_stride, q_row0_off);
        } else if (p.D <= 32u) {
            tri_attn_fa2_run<32>(Q, K, V, G, B, O, p, pair_mask, Ks, Vs, Bs, tid, lane, fixed_pos, h, hd, q_block, warp_row0, qp0, qp1, scale_log2e, q_stride, q_row0_off);
        } else if (p.D <= 48u) {
            tri_attn_fa2_run<48>(Q, K, V, G, B, O, p, pair_mask, Ks, Vs, Bs, tid, lane, fixed_pos, h, hd, q_block, warp_row0, qp0, qp1, scale_log2e, q_stride, q_row0_off);
        } else {
            tri_attn_fa2_run<64>(Q, K, V, G, B, O, p, pair_mask, Ks, Vs, Bs, tid, lane, fixed_pos, h, hd, q_block, warp_row0, qp0, qp1, scale_log2e, q_stride, q_row0_off);
        }
        return;
    }
#endif
    const u32 sg_q0 = blockIdx.x * 32u + sg * 8u;
    if (p.D <= 64u) {
        constexpr u32 LDD = 68u;
        __shared__ float Ks[32 * LDD];
        __shared__ float Vs[32 * LDD];
        const u32 d_tiles = (p.D + 31u) >> 5; // 1 or 2

        // Cooperative SMEM-tiled online attention across all 8 queries per warp
        float q_reg[8][2];
        float o_acc[8][2];
        float m_i[8];
        float l_i[8];
        #pragma unroll
        for (u32 r = 0; r < 8; r++) {
            const u32 qp = sg_q0 + r;
            m_i[r] = -INFINITY_F;
            l_i[r] = 0.0f;
            const u32 qi = (p.starting != 0u) ? fixed_pos : qp;
            const u32 qj = (p.starting != 0u) ? qp : fixed_pos;
            const u64 q_base = ((u64)qi * p.T + qj) * hd + (u64)h * p.D;
            for (u32 c = 0; c < 2; c++) {
                const u32 d = lane + c * 32u;
                q_reg[r][c] = (qp < p.T && d < p.D) ? Q[q_base + d] : 0.0f;
                o_acc[r][c] = 0.0f;
            }
        }

        for (u32 k0 = 0; k0 < p.T; k0 += 32u) {
            for (u32 r = 0; r < 8; r++) {
                const u32 kk = sg * 8u + r;
                const u32 k = k0 + kk;
                if (k < p.T) {
                    const u64 kv_base = (p.starting != 0u)
                        ? (((u64)fixed_pos * p.T + k) * hd + (u64)h * p.D)
                        : (((u64)k * p.T + fixed_pos) * hd + (u64)h * p.D);
                    Ks[kk * LDD + lane] = (lane < p.D) ? K[kv_base + lane] : 0.0f;
                    Vs[kk * LDD + lane] = (lane < p.D) ? V[kv_base + lane] : 0.0f;
                    if (d_tiles > 1u) {
                        const u32 d1 = lane + 32u;
                        Ks[kk * LDD + d1] = (d1 < p.D) ? K[kv_base + d1] : 0.0f;
                        Vs[kk * LDD + d1] = (d1 < p.D) ? V[kv_base + d1] : 0.0f;
                    }
                } else {
                    Ks[kk * LDD + lane] = 0.0f;
                    Vs[kk * LDD + lane] = 0.0f;
                    if (d_tiles > 1u) {
                        Ks[kk * LDD + lane + 32u] = 0.0f;
                        Vs[kk * LDD + lane + 32u] = 0.0f;
                    }
                }
            }
            __syncthreads();

            const u32 k_end = min(32u, p.T - k0);
            for (u32 kk = 0; kk < k_end; kk++) {
                const u32 k = k0 + kk;
                const float k0v = Ks[kk * LDD + lane];
                const float k1v = (d_tiles > 1u) ? Ks[kk * LDD + lane + 32u] : 0.0f;
                const float v0v = Vs[kk * LDD + lane];
                const float v1v = (d_tiles > 1u) ? Vs[kk * LDD + lane + 32u] : 0.0f;
                const float m_bias = (p.has_mask != 0u)
                    ? ((pair_mask[(p.starting != 0u) ? ((u64)fixed_pos * p.T + k) : ((u64)k * p.T + fixed_pos)] - 1.0f) * 1.0e9f)
                    : 0.0f;
                #pragma unroll
                for (u32 r = 0; r < 8; r++) {
                    const u32 qp = sg_q0 + r;
                    float dot = q_reg[r][0] * k0v;
                    if (d_tiles > 1u) dot += q_reg[r][1] * k1v;
                    dot = warp_sum(dot);
                    if (qp < p.T) {
                        const u64 b_idx = (p.starting != 0u)
                            ? (((u64)qp * p.T + k) * p.H + h)
                            : (((u64)k * p.T + qp) * p.H + h);
                        const float score = dot * p.scale + B[b_idx] + m_bias;
                        if (score > m_i[r]) {
                            const float a = (m_i[r] == -INFINITY_F) ? 0.0f : expf(m_i[r] - score);
                            l_i[r] = l_i[r] * a + 1.0f;
                            o_acc[r][0] = o_acc[r][0] * a + v0v;
                            if (d_tiles > 1u) o_acc[r][1] = o_acc[r][1] * a + v1v;
                            m_i[r] = score;
                        } else if (score > -INFINITY_F) {
                            const float prob = expf(score - m_i[r]);
                            l_i[r] += prob;
                            o_acc[r][0] += prob * v0v;
                            if (d_tiles > 1u) o_acc[r][1] += prob * v1v;
                        }
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (u32 r = 0; r < 8; r++) {
            const u32 qp = sg_q0 + r;
            if (qp < p.T) {
                const u32 qi = (p.starting != 0u) ? fixed_pos : qp;
                const u32 qj = (p.starting != 0u) ? qp : fixed_pos;
                const u64 q_base = ((u64)qi * p.T + qj) * hd + (u64)h * p.D;
                const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                if (lane < p.D) O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r][0] * inv_l);
                if (d_tiles > 1u && lane + 32u < p.D) O[q_base + lane + 32u] = sigmoid_f(G[q_base + lane + 32u]) * (o_acc[r][1] * inv_l);
            }
        }
        return;
    }

    const u32 chunks = (p.D + 31u) >> 5;
    for (u32 r = 0; r < 8; r++) {
        const u32 qp = sg_q0 + r;
        if (qp >= p.T) break;
        const u32 qi = (p.starting != 0u) ? fixed_pos : qp;
        const u32 qj = (p.starting != 0u) ? qp : fixed_pos;
        const u64 q_base = ((u64)qi * p.T + qj) * hd + (u64)h * p.D;
        float q_reg[8];
        float acc[8];
        for (u32 c = 0; c < chunks; c++) {
            const u32 d = lane + c * 32u;
            q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m_i = -INFINITY_F;
        float l_i = 0.0f;
        for (u32 k = 0; k < p.T; k++) {
            const u64 kv_base = (p.starting != 0u)
                ? (((u64)qi * p.T + k) * hd + (u64)h * p.D)
                : (((u64)k * p.T + qj) * hd + (u64)h * p.D);
            const u64 b_idx = (p.starting != 0u)
                ? (((u64)qj * p.T + k) * p.H + h)
                : (((u64)k * p.T + qi) * p.H + h);
            float partial = 0.0f;
            for (u32 c = 0; c < chunks; c++) {
                const u32 d = lane + c * 32u;
                if (d < p.D) partial += q_reg[c] * K[kv_base + d];
            }
            const float m_bias = (p.has_mask != 0u)
                ? ((pair_mask[(p.starting != 0u) ? ((u64)qi * p.T + k) : ((u64)k * p.T + qj)] - 1.0f) * 1.0e9f)
                : 0.0f;
            const float score = warp_sum(partial) * p.scale + B[b_idx] + m_bias;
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

extern "C" __global__ void pair_softmax_j(float *B, PairSoftmaxParams p) {
    const u32 i = blockIdx.x;
    const u32 h = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (i >= p.T || h >= p.H) return;
    const u64 row = (u64)i * p.T * p.H + h;
    float mx = -INFINITY_F;
    for (u32 j = lane; j < p.T; j += 32u) mx = fmaxf(mx, B[row + (u64)j * p.H]);
    mx = warp_max(mx);
    float sum = 0.0f;
    for (u32 j = lane; j < p.T; j += 32u) {
        const float e = expf(B[row + (u64)j * p.H] - mx);
        B[row + (u64)j * p.H] = e;
        sum += e;
    }
    sum = warp_sum(sum);
    const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
    for (u32 j = lane; j < p.T; j += 32u) B[row + (u64)j * p.H] *= inv;
}

extern "C" __global__ void msa_pair_avg(
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ W,
    float * __restrict__ O,
    MsaPwaParams p
) {
    const u32 h = blockIdx.z % p.H;
    const u32 s = blockIdx.z / p.H;
    if (s >= p.S || h >= p.H) return;

    const u32 tid = threadIdx.x;
    const u32 ti = tid >> 5;
    const u32 td = tid & 31u;
    const u32 d = blockIdx.x * 32u + td;
    const u32 i = blockIdx.y * 8u + ti;
    const u64 hd = (u64)p.H * p.D;
    const u64 v_sbase = (u64)s * p.T * hd + (u64)h * p.D;

    __shared__ float Vs[16][32];
    __shared__ float Ws[8][16];

    float sum = 0.0f;
    for (u32 j0 = 0; j0 < p.T; j0 += 16u) {
        for (u32 r = 0; r < 2; r++) {
            const u32 jj = ti * 2u + r;
            const u32 j = j0 + jj;
            Vs[jj][td] = (j < p.T && d < p.D) ? V[v_sbase + (u64)j * hd + d] : 0.0f;
        }
        if (td < 16u) {
            const u32 jw = j0 + td;
            Ws[ti][td] = (i < p.T && jw < p.T) ? W[((u64)i * p.T + jw) * p.H + h] : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (u32 jj = 0; jj < 16; jj++) sum += Ws[ti][jj] * Vs[jj][td];
        __syncthreads();
    }

    if (i < p.T && d < p.D) {
        const u64 out_idx = v_sbase + (u64)i * hd + d;
        O[out_idx] = sigmoid_f(G[out_idx]) * sum;
    }
}

extern "C" __global__ void outer_product_mean(
    const float * __restrict__ A,
    const float * __restrict__ B,
    const float * __restrict__ mask,
    float * __restrict__ O,
    OpmParams p
) {
    const u32 j = blockIdx.x;
    const u32 i = blockIdx.y;
    const u32 tid = threadIdx.x;
    if (j >= p.T || i >= p.T) return;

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
                    const float mi = mask[(u64)s * p.T + i];
                    const float mj = mask[(u64)s * p.T + j];
                    As[ss][lane] = A[((u64)s * p.T + i) * 32u + lane] * mi;
                    Bs[ss][lane] = B[((u64)s * p.T + j) * 32u + lane] * mj;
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
                for (u32 r = 0; r < 8; r++) {
                    acc[r] = fmaf(As[ss][sg * 8u + r], bv, acc[r]);
                }
            }
            __syncthreads();
        }
        if (lane == 0u) den_s[sg] = den_acc;
        __syncthreads();
        const float inv_den = 1.0f / fmaxf(den_s[0] + den_s[1] + den_s[2] + den_s[3], 1.0f);
        float *dst = O + ((u64)i * p.T + j) * 1024u;
        #pragma unroll
        for (u32 r = 0; r < 8; r++) {
            dst[(sg * 8u + r) * 32u + lane] = acc[r] * inv_den;
        }
        return;
    }

    const u32 CC = p.C * p.C;
    float *dst = O + ((u64)i * p.T + j) * CC;
    for (u32 cd = tid; cd < CC; cd += 128u) {
        const u32 c = cd / p.C;
        const u32 d = cd % p.C;
        float num = 0.0f;
        float den = 0.0f;
        for (u32 s = 0; s < p.S; s++) {
            const float mi = mask[(u64)s * p.T + i];
            const float mj = mask[(u64)s * p.T + j];
            num += (A[((u64)s * p.T + i) * p.C + c] * mi) * (B[((u64)s * p.T + j) * p.C + d] * mj);
            den += mi * mj;
        }
        dst[cd] = num / fmaxf(den, 1.0f);
    }
}

extern "C" __global__ void sigmoid_fma(const float * __restrict__ scale, const float * __restrict__ a_norm, const float * __restrict__ bias, float * __restrict__ out, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if ((n & 3u) == 0u && ((((u64)scale | (u64)a_norm | (u64)bias | (u64)out) & 15u) == 0u)) {
        const u32 n4 = n >> 2;
        if (i < n4) {
            const float4 s = __ldg(reinterpret_cast<const float4 *>(scale) + i);
            const float4 a = __ldg(reinterpret_cast<const float4 *>(a_norm) + i);
            const float4 b = __ldg(reinterpret_cast<const float4 *>(bias) + i);
            reinterpret_cast<float4 *>(out)[i] = make_float4(
                fmaf(sigmoid_f(s.x), a.x, b.x),
                fmaf(sigmoid_f(s.y), a.y, b.y),
                fmaf(sigmoid_f(s.z), a.z, b.z),
                fmaf(sigmoid_f(s.w), a.w, b.w)
            );
        }
        return;
    }
    if (i < n) out[i] = sigmoid_f(scale[i]) * a_norm[i] + bias[i];
}

extern "C" __global__ void swiglu_boltz_mul(const float *swish_in, const float *ab, float *out, SplitParams p) {
    const u32 j = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= p.rows || j >= p.half_dim) return;
    const u64 sbase = (u64)r * (2u * p.half_dim);
    const u64 obase = (u64)r * p.half_dim + j;
    out[obase] = silu_f(swish_in[sbase + p.half_dim + j]) * swish_in[sbase + j] * ab[obase];
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int DP>
__device__ __forceinline__ void sdpa_pbg_fa2_run(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ bias,
    float * __restrict__ O,
    SdpaBiasGatedParams p,
    u16 *Ks,
    u16 *Vs,
    float *Bs,
    u32 tid,
    u32 lane,
    u32 h,
    u64 hd,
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
    fa2_load_q_strided<DP>(Q, q_row0_off, hd, i0, i1, (int)p.T, (int)p.D, scale_log2e, (int)lane, qa);
    float o[DP / 8][4];
    #pragma unroll
    for (int et = 0; et < DP / 8; ++et) {
        o[et][0] = 0.0f; o[et][1] = 0.0f; o[et][2] = 0.0f; o[et][3] = 0.0f;
    }
    float m0 = -INFINITY_F, m1 = -INFINITY_F, l0 = 0.0f, l1 = 0.0f;

    for (u32 k0 = 0; k0 < p.T; k0 += 32u) {
        for (u32 u = tid; u < 32u * (u32)DP; u += 64u) {
            const u32 kk = u / (u32)DP;
            const u32 d = u - kk * (u32)DP;
            const u32 k = k0 + kk;
            u16 kv = 0u, vv = 0u;
            if (k < p.T && d < p.D) {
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
            const int i = q_block + (int)rq;
            const u32 k = k0 + kk;
            float bv = -INFINITY_F;
            if (i < (int)p.T && k < p.T) {
                bv = __ldg(bias + ((u64)i * p.T + k) * p.bias_stride + p.bias_off + h) * LOG2E_F;
            }
            Bs[rq * LDB + kk] = bv;
        }
        __syncthreads();
        fa2_tile_step_bf16<DP, LDD, LDB>(qa, Ks, Vs, Bs, warp_row0, o, m0, m1, l0, l1, (int)lane);
        __syncthreads();
    }

    fa2_store_o_gated_strided<DP>(o, l0, l1, G, O, q_row0_off, hd, i0, i1, (int)p.T, (int)p.D, (int)lane);
}
#endif

extern "C" __global__ void sdpa_pair_bias_gated(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ bias,
    float * __restrict__ O,
    SdpaBiasGatedParams p
) {
    const u32 tid = threadIdx.x;
    const u32 sg = tid >> 5;
    const u32 lane = tid & 31u;
    const u32 h = blockIdx.y;
    if (h >= p.H) return;

    const u64 hd = (u64)p.H * p.D;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if (p.D <= 64u) {
        __shared__ u16 Ks[32 * 72];
        __shared__ u16 Vs[32 * 72];
        __shared__ float Bs[32 * 36];

        const int q_block = (int)blockIdx.x * 32;
        const int warp_row0 = (int)(sg * 16u);
        const int i0 = q_block + warp_row0 + (int)(lane >> 2);
        const int i1 = i0 + 8;
        const float scale_log2e = p.scale * LOG2E_F;
        const u64 q_row0_off = (u64)min(i0, (int)p.T - 1) * hd + (u64)h * p.D;

        if (p.D <= 16u) {
            sdpa_pbg_fa2_run<16>(Q, K, V, G, bias, O, p, Ks, Vs, Bs, tid, lane, h, hd, q_block, warp_row0, i0, i1, scale_log2e, q_row0_off);
        } else if (p.D <= 32u) {
            sdpa_pbg_fa2_run<32>(Q, K, V, G, bias, O, p, Ks, Vs, Bs, tid, lane, h, hd, q_block, warp_row0, i0, i1, scale_log2e, q_row0_off);
        } else if (p.D <= 48u) {
            sdpa_pbg_fa2_run<48>(Q, K, V, G, bias, O, p, Ks, Vs, Bs, tid, lane, h, hd, q_block, warp_row0, i0, i1, scale_log2e, q_row0_off);
        } else {
            sdpa_pbg_fa2_run<64>(Q, K, V, G, bias, O, p, Ks, Vs, Bs, tid, lane, h, hd, q_block, warp_row0, i0, i1, scale_log2e, q_row0_off);
        }
        return;
    }
#endif
    const u32 sg_i0 = blockIdx.x * 32u + sg * 8u;
    if (p.D <= 64u) {
        constexpr u32 LDD = 68u;
        __shared__ float Ks[32 * LDD];
        __shared__ float Vs[32 * LDD];
        const u32 d_tiles = (p.D + 31u) >> 5;

        float q_reg[8][2];
        float o_acc[8][2];
        float m_i[8];
        float l_i[8];
        #pragma unroll
        for (u32 r = 0; r < 8; r++) {
            const u32 i = sg_i0 + r;
            m_i[r] = -INFINITY_F;
            l_i[r] = 0.0f;
            const u64 qb = (u64)i * hd + (u64)h * p.D;
            for (u32 c = 0; c < 2; c++) {
                const u32 d = lane + c * 32u;
                q_reg[r][c] = (i < p.T && d < p.D) ? Q[qb + d] : 0.0f;
                o_acc[r][c] = 0.0f;
            }
        }

        for (u32 k0 = 0; k0 < p.T; k0 += 32u) {
            for (u32 r = 0; r < 8; r++) {
                const u32 kk = sg * 8u + r;
                const u32 k = k0 + kk;
                if (k < p.T) {
                    const u64 kv_base = (u64)k * hd + (u64)h * p.D;
                    Ks[kk * LDD + lane] = (lane < p.D) ? K[kv_base + lane] : 0.0f;
                    Vs[kk * LDD + lane] = (lane < p.D) ? V[kv_base + lane] : 0.0f;
                    if (d_tiles > 1u) {
                        const u32 d1 = lane + 32u;
                        Ks[kk * LDD + d1] = (d1 < p.D) ? K[kv_base + d1] : 0.0f;
                        Vs[kk * LDD + d1] = (d1 < p.D) ? V[kv_base + d1] : 0.0f;
                    }
                } else {
                    Ks[kk * LDD + lane] = 0.0f;
                    Vs[kk * LDD + lane] = 0.0f;
                    if (d_tiles > 1u) {
                        Ks[kk * LDD + lane + 32u] = 0.0f;
                        Vs[kk * LDD + lane + 32u] = 0.0f;
                    }
                }
            }
            __syncthreads();

            const u32 k_end = min(32u, p.T - k0);
            for (u32 kk = 0; kk < k_end; kk++) {
                const u32 k = k0 + kk;
                const float k0v = Ks[kk * LDD + lane];
                const float k1v = (d_tiles > 1u) ? Ks[kk * LDD + lane + 32u] : 0.0f;
                const float v0v = Vs[kk * LDD + lane];
                const float v1v = (d_tiles > 1u) ? Vs[kk * LDD + lane + 32u] : 0.0f;
                #pragma unroll
                for (u32 r = 0; r < 8; r++) {
                    const u32 i = sg_i0 + r;
                    float dot = q_reg[r][0] * k0v;
                    if (d_tiles > 1u) dot += q_reg[r][1] * k1v;
                    dot = warp_sum(dot);
                    if (i < p.T) {
                        const float score = dot * p.scale
                            + bias[((u64)i * p.T + k) * p.bias_stride + p.bias_off + h];
                        if (score > m_i[r]) {
                            const float a = (m_i[r] == -INFINITY_F) ? 0.0f : expf(m_i[r] - score);
                            l_i[r] = l_i[r] * a + 1.0f;
                            o_acc[r][0] = o_acc[r][0] * a + v0v;
                            if (d_tiles > 1u) o_acc[r][1] = o_acc[r][1] * a + v1v;
                            m_i[r] = score;
                        } else if (score > -INFINITY_F) {
                            const float prob = expf(score - m_i[r]);
                            l_i[r] += prob;
                            o_acc[r][0] += prob * v0v;
                            if (d_tiles > 1u) o_acc[r][1] += prob * v1v;
                        }
                    }
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (u32 r = 0; r < 8; r++) {
            const u32 i = sg_i0 + r;
            if (i < p.T) {
                const u64 q_base = (u64)i * hd + (u64)h * p.D;
                const float inv_l = (l_i[r] > 0.0f) ? (1.0f / l_i[r]) : 0.0f;
                if (lane < p.D) O[q_base + lane] = sigmoid_f(G[q_base + lane]) * (o_acc[r][0] * inv_l);
                if (d_tiles > 1u && lane + 32u < p.D) O[q_base + lane + 32u] = sigmoid_f(G[q_base + lane + 32u]) * (o_acc[r][1] * inv_l);
            }
        }
        return;
    }

    const u32 chunks = (p.D + 31u) >> 5;
    for (u32 r = 0; r < 8; r++) {
        const u32 i = sg_i0 + r;
        if (i >= p.T) break;
        const u64 q_base = (u64)i * hd + (u64)h * p.D;
        float q_reg[8];
        float acc[8];
        for (u32 c = 0; c < chunks; c++) {
            const u32 d = lane + c * 32u;
            q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
            acc[c] = 0.0f;
        }
        float m_i = -INFINITY_F;
        float l_i = 0.0f;
        for (u32 k = 0; k < p.T; k++) {
            const u64 kv_base = (u64)k * hd + (u64)h * p.D;
            float partial = 0.0f;
            for (u32 c = 0; c < chunks; c++) {
                const u32 d = lane + c * 32u;
                if (d < p.D) partial += q_reg[c] * K[kv_base + d];
            }
            const float score = warp_sum(partial) * p.scale
                + bias[((u64)i * p.T + k) * p.bias_stride + p.bias_off + h];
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

extern "C" __global__ void atom_pair_init(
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
        const float dx = ref_pos[(u64)k * 3u + 0u] - ref_pos[(u64)q * 3u + 0u];
        const float dy = ref_pos[(u64)k * 3u + 1u] - ref_pos[(u64)q * 3u + 1u];
        const float dz = ref_pos[(u64)k * 3u + 2u] - ref_pos[(u64)q * 3u + 2u];
        const float dn = 1.0f / (1.0f + dx * dx + dy * dy + dz * dz);
        const u64 wp = (u64)c * 3u;
        val = w_pos[wp + 0u] * dx + w_pos[wp + 1u] * dy + w_pos[wp + 2u] * dz + w_dist[c] * dn + w_mask[c];
    }
    P[((u64)q * 128u + t) * p.atom_z + c] = val;
}

extern "C" __global__ void atom_pair_add(
    float *P,
    const float *c_q,
    const float *c_k,
    const float *z_p,
    const u32 *atom_tok,
    const float *atom_mask,
    AtomPairAddParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 t = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 q = blockIdx.z * blockDim.z + threadIdx.z;
    if (c >= p.atom_z || t >= 128u || q >= p.N_pad) return;

    const int k_w = (int)(q / 32u);
    const int k = k_w * 32 - 48 + (int)t;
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

extern "C" __global__ void atom_window_sdpa(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ G,
    const float * __restrict__ bias,
    const float * __restrict__ atom_mask,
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
        // 2 warps (64 threads), BQ=32 (1 atom window), DP=32, 4 tiles of BK=32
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

extern "C" __global__ void pair_outer_ops(
    float *Z,
    const float *A,
    const float *B,
    const u32 *bins,
    PairOuterParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 j = blockIdx.y * blockDim.y + threadIdx.y;
    const u32 i = blockIdx.z * blockDim.z + threadIdx.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    const u64 z_idx = ((u64)i * p.T + j) * p.C + c;
    if (p.mode == 0u) {
        Z[z_idx] += A[(u64)i * p.C + c] + B[(u64)j * p.C + c];
    } else if (p.mode == 1u) {
        Z[z_idx] = A[(u64)i * p.C + c] * B[(u64)j * p.C + c];
    } else if (p.mode == 2u) {
        const u32 bin = bins[(u64)i * p.T + j];
        Z[z_idx] += A[(u64)bin * p.C + c];
    } else {
        Z[z_idx] += A[c];
    }
}

extern "C" __global__ void add_broadcast_rows(float *X, const float *V, BroadcastAddParams p) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= p.rows || c >= p.dim) return;
    X[(u64)r * p.dim + c] += V[(u64)(r % p.period) * p.dim + c];
}

extern "C" __global__ void gather_add_masked(
    float *dst,
    const float *src,
    const u32 *idx,
    const float *mask,
    GatherParams p
) {
    const u32 d = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 i = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= p.n_out || d >= p.dim) return;
    if (mask[i] > 0.5f) {
        dst[(u64)i * p.dim + d] += src[(u64)idx[i] * p.dim + d];
    }
}

// ============================================================================
// LoRA Fine-Tuning FP32 Forward/Backward Kernels (mirroring ops.metal)
// ============================================================================

__device__ __forceinline__ void train_win_bounds_cu(u32 li, u32 L, u32 n_queries, u32 n_keys, u32 &lo, u32 &hi) {
    if (n_queries == 0u) {
        lo = 0u;
        hi = L;
        return;
    }
    const int nq = (int)n_queries;
    const int nk = (int)n_keys;
    const int block_start = ((int)li / nq) * nq;
    const int off_lo = (nk - nq) / 2;
    const int off_hi = (nq + nk) / 2;
    lo = (u32)max(0, block_start - off_lo);
    hi = (u32)min((int)L, block_start + off_hi);
}

extern "C" __global__ void sdpa_train_fwd(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    float * __restrict__ O,
    float * __restrict__ lse,
    SdpaTrainParams p
) {
    const u32 qi = blockIdx.x;
    const u32 hi = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (qi >= p.L || hi >= p.H) return;
    u32 lo, hi_b;
    train_win_bounds_cu(qi, p.L, p.n_queries, p.n_keys, lo, hi_b);
    const u64 q_off = ((u64)qi * p.H + hi) * p.D;
    float q_reg[8], o_acc[8];
    u32 c = 0u;
    for (u32 d = lane; d < p.D; d += 32u, c++) { q_reg[c] = Q[q_off + d]; o_acc[c] = 0.0f; }
    float m_max = -INFINITY_F, s_sum = 0.0f;
    for (u32 kj = lo; kj < hi_b; kj++) {
        const u64 kv_off = ((u64)kj * p.H + hi) * p.D;
        float dot = 0.0f;
        u32 ci = 0u;
        for (u32 d = lane; d < p.D; d += 32u, ci++) dot += q_reg[ci] * K[kv_off + d];
        const float score = warp_sum(dot) * p.scale;
        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY_F) ? 0.0f : expf(m_max - m_new);
        const float p_v = expf(score - m_new);
        s_sum = s_sum * alpha + p_v;
        m_max = m_new;
        ci = 0u;
        for (u32 d = lane; d < p.D; d += 32u, ci++) o_acc[ci] = o_acc[ci] * alpha + p_v * V[kv_off + d];
    }
    const float inv_s = (s_sum > 0.0f) ? (1.0f / s_sum) : 0.0f;
    u32 ci = 0u;
    for (u32 d = lane; d < p.D; d += 32u, ci++) O[q_off + d] = o_acc[ci] * inv_s;
    if (lane == 0u) lse[(u64)hi * p.L + qi] = (s_sum > 0.0f) ? (m_max + logf(s_sum)) : -INFINITY_F;
}

extern "C" __global__ void sdpa_train_bwd_q(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ O,
    const float * __restrict__ dO,
    const float * __restrict__ lse,
    float * __restrict__ dQ,
    float * __restrict__ delta,
    SdpaTrainParams p
) {
    const u32 qi = blockIdx.x;
    const u32 hi = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (qi >= p.L || hi >= p.H) return;
    u32 lo, hi_b;
    train_win_bounds_cu(qi, p.L, p.n_queries, p.n_keys, lo, hi_b);
    const u64 q_off = ((u64)qi * p.H + hi) * p.D;
    float q_reg[8], do_reg[8], dq_acc[8];
    float d_dot = 0.0f;
    u32 c = 0u;
    for (u32 d = lane; d < p.D; d += 32u, c++) {
        q_reg[c] = Q[q_off + d];
        const float dov = dO[q_off + d];
        do_reg[c] = dov;
        dq_acc[c] = 0.0f;
        d_dot += dov * O[q_off + d];
    }
    const float del = warp_sum(d_dot);
    if (lane == 0u) delta[(u64)hi * p.L + qi] = del;
    const float lse_q = lse[(u64)hi * p.L + qi];
    for (u32 kj = lo; kj < hi_b; kj++) {
        const u64 kv_off = ((u64)kj * p.H + hi) * p.D;
        float qk = 0.0f, dp = 0.0f;
        u32 ci = 0u;
        for (u32 d = lane; d < p.D; d += 32u, ci++) { qk += q_reg[ci] * K[kv_off + d]; dp += do_reg[ci] * V[kv_off + d]; }
        const float score = warp_sum(qk) * p.scale;
        const float dp_s = warp_sum(dp);
        const float ds = p.scale * expf(score - lse_q) * (dp_s - del);
        ci = 0u;
        for (u32 d = lane; d < p.D; d += 32u, ci++) dq_acc[ci] += ds * K[kv_off + d];
    }
    u32 ci = 0u;
    for (u32 d = lane; d < p.D; d += 32u, ci++) dQ[q_off + d] = dq_acc[ci];
}

extern "C" __global__ void sdpa_train_bwd_kv(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const float * __restrict__ dO,
    const float * __restrict__ lse,
    const float * __restrict__ delta,
    float * __restrict__ dK,
    float * __restrict__ dV,
    SdpaTrainParams p
) {
    const u32 kj = blockIdx.x;
    const u32 hi = blockIdx.y;
    const u32 lane = threadIdx.x;
    if (kj >= p.L || hi >= p.H) return;
    u32 q_lo = 0u, q_hi = p.L;
    if (p.n_queries > 0u) {
        const int nq = (int)p.n_queries, nk = (int)p.n_keys;
        q_lo = (u32)max(0, (int)kj - (nq + nk) / 2);
        q_hi = (u32)min((int)p.L, (int)kj + (nk - nq) / 2 + nq);
    }
    const u64 kv_off = ((u64)kj * p.H + hi) * p.D;
    float k_reg[8], v_reg[8], dk_acc[8], dv_acc[8];
    u32 c = 0u;
    for (u32 d = lane; d < p.D; d += 32u, c++) { k_reg[c] = K[kv_off + d]; v_reg[c] = V[kv_off + d]; dk_acc[c] = 0.0f; dv_acc[c] = 0.0f; }
    for (u32 qi = q_lo; qi < q_hi; qi++) {
        if (p.n_queries > 0u) {
            u32 wlo, whi;
            train_win_bounds_cu(qi, p.L, p.n_queries, p.n_keys, wlo, whi);
            if (kj < wlo || kj >= whi) continue;
        }
        const u64 q_off = ((u64)qi * p.H + hi) * p.D;
        float qk = 0.0f, dp = 0.0f;
        u32 ci = 0u;
        for (u32 d = lane; d < p.D; d += 32u, ci++) { qk += Q[q_off + d] * k_reg[ci]; dp += dO[q_off + d] * v_reg[ci]; }
        const float score = warp_sum(qk) * p.scale;
        const float dp_s = warp_sum(dp);
        const float p_ij = expf(score - lse[(u64)hi * p.L + qi]);
        const float ds = p.scale * p_ij * (dp_s - delta[(u64)hi * p.L + qi]);
        ci = 0u;
        for (u32 d = lane; d < p.D; d += 32u, ci++) { dk_acc[ci] += ds * Q[q_off + d]; dv_acc[ci] += p_ij * dO[q_off + d]; }
    }
    u32 ci = 0u;
    for (u32 d = lane; d < p.D; d += 32u, ci++) { dK[kv_off + d] = dk_acc[ci]; dV[kv_off + d] = dv_acc[ci]; }
}

extern "C" __global__ void rms_norm_bwd_dx(
    const float * __restrict__ X,
    const float * __restrict__ W,
    const float * __restrict__ dY,
    float * __restrict__ dX,
    RmsNormBwdParams p
) {
    const u32 row = blockIdx.x, lane = threadIdx.x;
    if (row >= p.rows) return;
    const u64 off = (u64)row * p.dim;
    const bool eps_out = (p.flags & 1u) != 0u;
    const bool accum = (p.flags & 2u) != 0u;
    float sq = 0.0f, dot = 0.0f;
    for (u32 j = lane; j < p.dim; j += 32u) { const float xv = X[off + j]; sq += xv * xv; dot += dY[off + j] * W[j] * xv; }
    sq = warp_sum(sq); dot = warp_sum(dot);
    const float inv_d = 1.0f / (float)p.dim;
    const float ms = sq * inv_d, rms_raw = sqrtf(ms);
    const float denom = eps_out ? (rms_raw + p.eps) : sqrtf(ms + p.eps);
    const float inv_r = 1.0f / denom;
    const float coef = eps_out ? ((rms_raw > 0.0f) ? (dot * inv_d * inv_r / (denom * rms_raw)) : 0.0f) : (dot * inv_d * inv_r * inv_r * inv_r);
    for (u32 j = lane; j < p.dim; j += 32u) {
        const float gv = dY[off + j] * W[j] * inv_r - X[off + j] * coef;
        dX[off + j] = accum ? (dX[off + j] + gv) : gv;
    }
}

extern "C" __global__ void rope_nd_bwd(
    float * __restrict__ dX,
    const float * __restrict__ cos_tab,
    const float * __restrict__ sin_tab,
    RopeNDParams p
) {
    const u32 half_d = p.D >> 1;
    const u32 pair = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 hi = blockIdx.y;
    const u32 li = blockIdx.z;
    if (pair >= half_d || hi >= p.H || li >= p.L) return;
    const u64 off = ((u64)li * p.H + hi) * p.D + pair * 2u;
    const float dy0 = dX[off], dy1 = dX[off + 1u];
    const float c = cos_tab[(u64)li * half_d + pair], s = sin_tab[(u64)li * half_d + pair];
    dX[off] = dy0 * c + dy1 * s;
    dX[off + 1u] = -dy0 * s + dy1 * c;
}

extern "C" __global__ void pack_dqkv(
    const float * __restrict__ dQ,
    const float * __restrict__ dK,
    const float * __restrict__ dV,
    float * __restrict__ dQKV,
    SplitQkvParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 li = blockIdx.y;
    if (c >= p.C || li >= p.L) return;
    const u64 src = (u64)li * p.C + c;
    const u64 dst = (u64)li * (3u * p.C) + c;
    dQKV[dst] = dQ[src]; dQKV[dst + p.C] = dK[src]; dQKV[dst + 2u * p.C] = dV[src];
}

extern "C" __global__ void silu_mul_bwd(
    const float * __restrict__ u,
    const float * __restrict__ v,
    const float * __restrict__ dz,
    float * __restrict__ du,
    float * __restrict__ dv,
    u32 n
) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xv = u[i], s = 1.0f / (1.0f + expf(-xv)), dzv = dz[i];
    dv[i] = dzv * (xv * s);
    du[i] = dzv * v[i] * s * (1.0f + xv * (1.0f - s));
}

extern "C" __global__ void gated_add_bwd_mul(
    const float * __restrict__ dy,
    const float * __restrict__ mod6,
    float * __restrict__ dproj,
    GateParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 r = blockIdx.y;
    if (c >= p.dim || r >= p.rows) return;
    const u64 idx = (u64)r * p.dim + c;
    dproj[idx] = dy[idx] * mod6[p.gate_off + c];
}

extern "C" __global__ void modulate_ln_bwd_dx(
    const float * __restrict__ X,
    const float * __restrict__ mod6,
    const float * __restrict__ dY,
    float * __restrict__ dX,
    ModBwdParams p
) {
    const u32 row = blockIdx.x, tid = threadIdx.x, tg_size = blockDim.x;
    if (row >= p.rows) return;
    __shared__ float sbuf[32];
    const u64 off = (u64)row * p.dim;
    const float inv_d = 1.0f / (float)p.dim;
    float sum = 0.0f;
    for (u32 j = tid; j < p.dim; j += tg_size) sum += X[off + j];
    const float mean = block_sum(sum, sbuf, tid, tg_size) * inv_d;
    float vsum = 0.0f;
    for (u32 j = tid; j < p.dim; j += tg_size) { const float d = X[off + j] - mean; vsum += d * d; }
    const float inv_std = rsqrtf(block_sum(vsum, sbuf, tid, tg_size) * inv_d + p.eps);
    float c1 = 0.0f, c2 = 0.0f;
    for (u32 j = tid; j < p.dim; j += tg_size) {
        const float xh = (X[off + j] - mean) * inv_std;
        const float dxh = dY[off + j] * (1.0f + mod6[p.scale_off + j]);
        c1 += dxh; c2 += dxh * xh;
    }
    const float m1 = block_sum(c1, sbuf, tid, tg_size) * inv_d;
    const float m2 = block_sum(c2, sbuf, tid, tg_size) * inv_d;
    const bool accum = (p.dx_accum != 0u);
    for (u32 j = tid; j < p.dim; j += tg_size) {
        const float xh = (X[off + j] - mean) * inv_std;
        const float dxh = dY[off + j] * (1.0f + mod6[p.scale_off + j]);
        const float gv = inv_std * (dxh - m1 - xh * m2);
        dX[off + j] = accum ? (dX[off + j] + gv) : gv;
    }
}

extern "C" __global__ void layer_norm_bwd_dx(
    const float * __restrict__ X,
    const float * __restrict__ gamma,
    const float * __restrict__ dY,
    float * __restrict__ dX,
    NormParams p
) {
    const u32 row = blockIdx.x, tid = threadIdx.x, tg_size = blockDim.x;
    if (row >= p.rows) return;
    __shared__ float sbuf[32];
    const u64 off = (u64)row * p.dim;
    const float inv_d = 1.0f / (float)p.dim;
    const bool has_gamma = (p.flags & 1u) != 0u;
    const bool accum = (p.flags & 2u) != 0u;
    float sum = 0.0f;
    for (u32 j = tid; j < p.dim; j += tg_size) sum += X[off + j];
    const float mean = block_sum(sum, sbuf, tid, tg_size) * inv_d;
    float vsum = 0.0f;
    for (u32 j = tid; j < p.dim; j += tg_size) { const float d = X[off + j] - mean; vsum += d * d; }
    const float inv_std = rsqrtf(block_sum(vsum, sbuf, tid, tg_size) * inv_d + p.eps);
    float c1 = 0.0f, c2 = 0.0f;
    for (u32 j = tid; j < p.dim; j += tg_size) {
        const float xh = (X[off + j] - mean) * inv_std;
        const float g = has_gamma ? gamma[j] : 1.0f;
        const float dxh = dY[off + j] * g;
        c1 += dxh; c2 += dxh * xh;
    }
    const float m1 = block_sum(c1, sbuf, tid, tg_size) * inv_d;
    const float m2 = block_sum(c2, sbuf, tid, tg_size) * inv_d;
    for (u32 j = tid; j < p.dim; j += tg_size) {
        const float xh = (X[off + j] - mean) * inv_std;
        const float g = has_gamma ? gamma[j] : 1.0f;
        const float dxh = dY[off + j] * g;
        const float gv = inv_std * (dxh - m1 - xh * m2);
        dX[off + j] = accum ? (dX[off + j] + gv) : gv;
    }
}

extern "C" __global__ void scatter_add_by_range(
    const float * __restrict__ d_atom,
    const u32 * __restrict__ tok_start,
    const u32 * __restrict__ tok_end,
    float * __restrict__ d_tok,
    ScatterRangeParams p
) {
    const u32 c = blockIdx.x * blockDim.x + threadIdx.x;
    const u32 t = blockIdx.y;
    if (c >= p.dim || t >= p.n_tokens) return;
    const u32 s = tok_start[t], e = tok_end[t];
    float acc = 0.0f;
    for (u32 ai = s; ai < e; ai++) acc += d_atom[(u64)ai * p.dim + c];
    d_tok[(u64)t * p.dim + c] = acc;
}
