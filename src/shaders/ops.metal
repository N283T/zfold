// Metal compute kernels for zfold (SimpleFold2, E1-600M, ESMC-6B).
// Precise fp32 arithmetic (compiled with fastMathEnabled = false).

#include <metal_stdlib>
using namespace metal;

#define UNROLL _Pragma("clang loop unroll(full)")

// ============================================================================
// 1. Tiled simdgroup_float8x8 GEMM: Y[M, N] = X[M, K] @ W[N, K]^T (+ bias[N])
//    Supports both F32 and BF16 weights (dequantized on load into fp32 tiles).
// ============================================================================

struct GemmParams {
    uint M, N, K;
    uint has_bias; // 0 = none, 1 = add bias[n], 2 = add to existing Y
};

template <typename WT>
inline float load_w(device const WT *W, ulong idx);

template <>
inline float load_w<float>(device const float *W, ulong idx) {
    return W[idx];
}

template <>
inline float load_w<bfloat>(device const bfloat *W, ulong idx) {
    return float(W[idx]);
}

template <typename WT>
inline void gemm_nt_impl(
    device const float *X,
    device const WT *W,
    device const float *bias,
    device float *Y,
    constant GemmParams &p,
    threadgroup float *As,
    threadgroup float *Bs,
    uint3 tg,
    uint tid,
    uint sg
) {
    // 64x64 output tile, BK = 16, 4 simdgroups (2x2), each computes 32x32 (4x4 of 8x8).
    constexpr uint BM = 64, BN = 64, BK = 16;
    constexpr uint TM = 4, TN = 4;

    const uint m0 = tg.y * BM;
    const uint n0 = tg.x * BN;
    const uint sm = (sg / 2) * 32;
    const uint sn = (sg % 2) * 32;
    const uint lane = tid % 32;

    simdgroup_float8x8 acc[TM][TN];
    UNROLL for (uint i = 0; i < TM; i++)
        UNROLL for (uint j = 0; j < TN; j++)
            acc[i][j] = simdgroup_float8x8(0.0f);

    for (uint k0 = 0; k0 < p.K; k0 += BK) {
        // Load X tile (64 x 16 = 1024 floats, 128 threads -> 8 floats/thread)
        UNROLL for (uint s = 0; s < 8; s++) {
            const uint idx = tid + s * 128;
            const uint rm = idx / BK;
            const uint rk = idx % BK;
            const uint gm = m0 + rm;
            const uint gk = k0 + rk;
            As[rm * BK + rk] = (gm < p.M && gk < p.K) ? X[(ulong)gm * p.K + gk] : 0.0f;
        }
        // Load W^T tile: W is [N, K], Bs is [BK, BN] -> Bs[rk, rn] = W[n0 + rn, k0 + rk]
        UNROLL for (uint s = 0; s < 8; s++) {
            const uint idx = tid + s * 128;
            const uint rn = idx / BK;
            const uint rk = idx % BK;
            const uint gn = n0 + rn;
            const uint gk = k0 + rk;
            Bs[rk * BN + rn] = (gn < p.N && gk < p.K) ? load_w<WT>(W, (ulong)gn * p.K + gk) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        UNROLL for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_float8x8 a[TM], b[TN];
            UNROLL for (uint i = 0; i < TM; i++)
                simdgroup_load(a[i], As + (sm + i * 8) * BK + kk, BK);
            UNROLL for (uint j = 0; j < TN; j++)
                simdgroup_load(b[j], Bs + kk * BN + sn + j * 8, BN);
            UNROLL for (uint i = 0; i < TM; i++)
                UNROLL for (uint j = 0; j < TN; j++)
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store through a small 8x8 staging slot per simdgroup (reusing As) so
    // bias / accumulation / arbitrary M, N shapes all work cleanly without alignment constraints.
    threadgroup float *st = As + sg * 64;
    UNROLL for (uint i = 0; i < TM; i++) {
        UNROLL for (uint j = 0; j < TN; j++) {
            simdgroup_store(acc[i][j], st, 8);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint q = lane; q < 64; q += 32) {
                const uint m = m0 + sm + i * 8 + q / 8;
                const uint n = n0 + sn + j * 8 + q % 8;
                if (m < p.M && n < p.N) {
                    float v = st[q];
                    if (p.has_bias == 1) v += bias[n];
                    else if (p.has_bias == 2) v += Y[(ulong)m * p.N + n];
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
    threadgroup float As[64 * 16];
    threadgroup float Bs[16 * 64];
    gemm_nt_impl<float>(X, W, bias, Y, p, As, Bs, tg, tid, sg);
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
    threadgroup float As[64 * 16];
    threadgroup float Bs[16 * 64];
    gemm_nt_impl<bfloat>(X, W, bias, Y, p, As, Bs, tg, tid, sg);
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

    const bool has_w = (p.flags & 1) != 0;
    const bool has_b = (p.flags & 2) != 0;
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

    const bool has_w = (p.flags & 1) != 0;
    const bool eps_out = (p.flags & 2) != 0;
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

    device const float *shift = mod + p.shift_off;
    device const float *scale = mod + p.scale_off;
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
        const float m_new = max(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        const float prob = exp(score - m_new);
        l_i = l_i * alpha + prob;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) acc[c] = acc[c] * alpha + prob * V[kv_base + d];
        }
        m_i = m_new;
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

// Triangle multiplicative contraction per channel:
//   outgoing (outgoing == 1): out[i, j, c] = sum_k A[i, k, c] * B[j, k, c]
//   incoming (outgoing == 0): out[i, j, c] = sum_k A[k, i, c] * B[k, j, c]
struct TriMulParams { uint T; uint C; uint outgoing; };
kernel void tri_mul_contract(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *O [[buffer(2)]],
    constant TriMulParams &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint j = gid.y;
    const uint i = gid.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    float sum = 0.0f;
    if (p.outgoing != 0) {
        const ulong row_i = (ulong)i * p.T * p.C + c;
        const ulong row_j = (ulong)j * p.T * p.C + c;
        for (uint k = 0; k < p.T; k++) {
            sum += A[row_i + (ulong)k * p.C] * B[row_j + (ulong)k * p.C];
        }
    } else {
        const ulong col_i = (ulong)i * p.C + c;
        const ulong col_j = (ulong)j * p.C + c;
        const ulong stride = (ulong)p.T * p.C;
        for (uint k = 0; k < p.T; k++) {
            sum += A[(ulong)k * stride + col_i] * B[(ulong)k * stride + col_j];
        }
    }
    O[((ulong)i * p.T + j) * p.C + c] = sum;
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

// Packed Triangle Multiplicative contraction: AB is [T, T, 2*C] where first C = a, second C = b.
//   outgoing == 1: out[i, j, c] = sum_k a[i, k, c] * b[j, k, c]
//   outgoing == 0: out[i, j, c] = sum_k a[k, i, c] * b[k, j, c]
kernel void tri_mul_packed(
    device const float *AB [[buffer(0)]],
    device float *O [[buffer(1)]],
    constant TriMulParams &p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint j = gid.y;
    const uint i = gid.z;
    if (c >= p.C || j >= p.T || i >= p.T) return;
    const ulong c2 = (ulong)p.C * 2;
    float sum = 0.0f;
    if (p.outgoing != 0) {
        const ulong row_i = (ulong)i * p.T * c2 + c;
        const ulong row_j = (ulong)j * p.T * c2 + p.C + c;
        for (uint k = 0; k < p.T; k++) {
            sum += AB[row_i + (ulong)k * c2] * AB[row_j + (ulong)k * c2];
        }
    } else {
        const ulong col_i = (ulong)i * c2 + c;
        const ulong col_j = (ulong)j * c2 + p.C + c;
        const ulong stride = (ulong)p.T * c2;
        for (uint k = 0; k < p.T; k++) {
            sum += AB[(ulong)k * stride + col_i] * AB[(ulong)k * stride + col_j];
        }
    }
    O[((ulong)i * p.T + j) * p.C + c] = sum;
}

// Triangle Attention (StartingNode / EndingNode) with fused sigmoid gate G.
// Q, K, V, G, O: [T, T, H, D] (flattened [T*T, H*D]), B: [T, T, H].
//   starting == 1: row i, query (i,j), key/val (i,k), bias B[j, k, h]
//   starting == 0: col j, query (i,j), key/val (k,j), bias B[k, i, h]
// 1 simdgroup (32 threads) per (j, i, h). Supports D <= 256.
struct TriAttnParams { uint T; uint H; uint D; float scale; uint starting; };
kernel void tri_attn(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *G [[buffer(3)]],
    device const float *B [[buffer(4)]],
    device float *O [[buffer(5)]],
    constant TriAttnParams &p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint j = tg.x;
    const uint i = tg.y;
    const uint h = tg.z;
    if (i >= p.T || j >= p.T || h >= p.H) return;

    const ulong hd = (ulong)p.H * p.D;
    const ulong q_base = ((ulong)i * p.T + j) * hd + (ulong)h * p.D;

    float q_reg[8];
    float acc[8];
    const uint chunks = (p.D + 31) / 32;
    for (uint c = 0; c < chunks; c++) {
        const uint d = lane + c * 32;
        q_reg[c] = (d < p.D) ? Q[q_base + d] : 0.0f;
        acc[c] = 0.0f;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (uint k = 0; k < p.T; k++) {
        const ulong kv_base = (p.starting != 0)
            ? (((ulong)i * p.T + k) * hd + (ulong)h * p.D)
            : (((ulong)k * p.T + j) * hd + (ulong)h * p.D);
        const ulong b_idx = (p.starting != 0)
            ? (((ulong)j * p.T + k) * p.H + h)
            : (((ulong)k * p.T + i) * p.H + h);

        float partial = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) partial += q_reg[c] * K[kv_base + d];
        }
        const float score = simd_sum(partial) * p.scale + B[b_idx];
        const float m_new = max(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        const float prob = exp(score - m_new);
        l_i = l_i * alpha + prob;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) acc[c] = acc[c] * alpha + prob * V[kv_base + d];
        }
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < chunks; c++) {
        const uint d = lane + c * 32;
        if (d < p.D) {
            O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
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

// MSA PairWeightedAveraging contraction + fused sigmoid gate:
// V, G, O: [S, T, H, D], W: [T, T, H] (softmaxed over j).
// O[s, i, h, d] = sigmoid(G[s, i, h, d]) * sum_j W[i, j, h] * V[s, j, h, d].
struct MsaPwaParams { uint S; uint T; uint H; uint D; };
kernel void msa_pair_avg(
    device const float *V [[buffer(0)]],
    device const float *G [[buffer(1)]],
    device const float *W [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant MsaPwaParams &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint hd_idx = gid.x; // h * D + d
    const uint i = gid.y;
    const uint s = gid.z;
    const uint HD = p.H * p.D;
    if (hd_idx >= HD || i >= p.T || s >= p.S) return;
    const uint h = hd_idx / p.D;
    const ulong w_row = (ulong)i * p.T * p.H + h;
    const ulong v_base = (ulong)s * p.T * HD + hd_idx;
    float sum = 0.0f;
    for (uint j = 0; j < p.T; j++) {
        sum += W[w_row + (ulong)j * p.H] * V[v_base + (ulong)j * HD];
    }
    const ulong out_idx = ((ulong)s * p.T + i) * HD + hd_idx;
    O[out_idx] = sigmoid_f(G[out_idx]) * sum;
}

// OuterProductMean: A, B: [S, T, C], mask: [S, T].
// O[i, j, c * C + d] = (sum_s (mask[s,i]*A[s,i,c]) * (mask[s,j]*B[s,j,d])) / max(sum_s mask[s,i]*mask[s,j], 1.0)
struct OpmParams { uint S; uint T; uint C; };
kernel void outer_product_mean(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device const float *mask [[buffer(2)]],
    device float *O [[buffer(3)]],
    constant OpmParams &p [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint cd = gid.x;
    const uint j = gid.y;
    const uint i = gid.z;
    const uint CC = p.C * p.C;
    if (cd >= CC || j >= p.T || i >= p.T) return;
    const uint c = cd / p.C;
    const uint d = cd % p.C;
    float num = 0.0f;
    float den = 0.0f;
    for (uint s = 0; s < p.S; s++) {
        const float mi = mask[(ulong)s * p.T + i];
        const float mj = mask[(ulong)s * p.T + j];
        const float ai = A[((ulong)s * p.T + i) * p.C + c] * mi;
        const float bj = B[((ulong)s * p.T + j) * p.C + d] * mj;
        num += ai * bj;
        den += mi * mj;
    }
    O[((ulong)i * p.T + j) * CC + cd] = num / max(den, 1.0f);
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
// 1 simdgroup (32 threads) per (i, h). Supports D <= 256.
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
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint i = tg.x;
    const uint h = tg.y;
    if (i >= p.T || h >= p.H) return;
    const ulong hd = (ulong)p.H * p.D;
    const ulong q_base = (ulong)i * hd + (ulong)h * p.D;

    float q_reg[8];
    float acc[8];
    const uint chunks = (p.D + 31) / 32;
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
        const float m_new = max(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        const float prob = exp(score - m_new);
        l_i = l_i * alpha + prob;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) acc[c] = acc[c] * alpha + prob * V[kv_base + d];
        }
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < chunks; c++) {
        const uint d = lane + c * 32;
        if (d < p.D) {
            O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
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
// 1 simdgroup (32 threads) per (q, h).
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
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint q = tg.x;
    const uint h = tg.y;
    if (q >= p.N_pad || h >= p.H) return;

    const ulong hd = (ulong)p.H * p.D;
    const ulong q_base = (ulong)q * hd + (ulong)h * p.D;
    const int k_base_idx = int(q / 32) * 32 - 48;

    float q_reg[8];
    float acc[8];
    const uint chunks = (p.D + 31) / 32;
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
        const float m_new = max(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : exp(m_i - m_new);
        const float prob = exp(score - m_new);
        l_i = l_i * alpha + prob;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) acc[c] = acc[c] * alpha + prob * V[kv_base + d];
        }
        m_i = m_new;
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < chunks; c++) {
        const uint d = lane + c * 32;
        if (d < p.D) {
            O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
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
