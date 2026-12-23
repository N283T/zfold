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

// ============================================================================
// 3. Elementwise activations & residual ops
// ============================================================================

extern "C" __global__ void silu_inplace(float *X, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) X[i] = silu_f(X[i]);
}

extern "C" __global__ void silu_mul(const float *A, const float *B, float *O, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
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

extern "C" __global__ void add_scaled(float *X, const float *Y, ScaleAddParams p) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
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

extern "C" __global__ void sdpa(
    const float * __restrict__ Q,
    const float * __restrict__ K,
    const float * __restrict__ V,
    const u8 * __restrict__ mask_buf,
    float * __restrict__ O,
    SdpaParams p
) {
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

extern "C" __global__ void sigmoid_mul(const float *gate, const float *val, float *out, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sigmoid_f(gate[i]) * val[i];
}

extern "C" __global__ void sigmoid_mul_add(float *dst, const float *gate, const float *val, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += sigmoid_f(gate[i]) * val[i];
}

extern "C" __global__ void relu_inplace(float *X, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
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
    const u32 sg_q0 = blockIdx.x * 32u + sg * 8u;
    const u32 fixed_pos = blockIdx.y;
    const u32 h = blockIdx.z;
    if (fixed_pos >= p.T || h >= p.H) return;

    const u64 hd = (u64)p.H * p.D;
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

extern "C" __global__ void sigmoid_fma(const float *scale, const float *a_norm, const float *bias, float *out, u32 n) {
    const u32 i = blockIdx.x * blockDim.x + threadIdx.x;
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
    const u32 sg_i0 = blockIdx.x * 32u + sg * 8u;
    const u32 h = blockIdx.y;
    if (h >= p.H) return;

    const u64 hd = (u64)p.H * p.D;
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
    const u32 sg_q0 = blockIdx.x * 32u + sg * 8u;
    const u32 h = blockIdx.y;
    if (h >= p.H || p.D == 0u || p.D > 32u) return;

    const u64 hd = (u64)p.H * p.D;
    const int k_base_idx = (int)blockIdx.x * 32 - 48;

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
