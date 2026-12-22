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
// 1 simdgroup (32 threads) per (i, s, h).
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
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint i = tg.x;
    const uint s = tg.y;
    const uint h = tg.z;
    if (i >= p.L || s >= p.S || h >= p.H) return;

    const ulong hd = (ulong)p.H * p.D;
    const ulong q_base = ((ulong)s * p.L + i) * hd + (ulong)h * p.D;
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
    for (uint k = 0; k < p.L; k++) {
        const ulong kv_base = ((ulong)s * p.L + k) * hd + (ulong)h * p.D;
        float partial = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) partial += q_reg[c] * K[kv_base + d];
        }
        const float m_bias = (1.0f - mask[(ulong)s * p.L + k]) * (-1e9f);
        const float score = simd_sum(partial) * p.scale + B[((ulong)i * p.L + k) * p.H + h] + m_bias;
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

// MSA Column Attention + fused sigmoid gate:
// Q, K, V, G, O: [S, L, H*D], mask: [S, L]. Attends over k in 0..S-1 for fixed column i.
// 1 simdgroup (32 threads) per (s, i, h).
kernel void af2_msa_col_attn(
    device const float *Q [[buffer(0)]],
    device const float *K [[buffer(1)]],
    device const float *V [[buffer(2)]],
    device const float *G [[buffer(3)]],
    device const float *mask [[buffer(4)]],
    device float *O [[buffer(5)]],
    constant Af2MsaAttnParams &p [[buffer(6)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint s = tg.x;
    const uint i = tg.y;
    const uint h = tg.z;
    if (s >= p.S || i >= p.L || h >= p.H) return;

    const ulong hd = (ulong)p.H * p.D;
    const ulong q_base = ((ulong)s * p.L + i) * hd + (ulong)h * p.D;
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
    for (uint k = 0; k < p.S; k++) {
        const ulong kv_base = ((ulong)k * p.L + i) * hd + (ulong)h * p.D;
        float partial = 0.0f;
        for (uint c = 0; c < chunks; c++) {
            const uint d = lane + c * 32;
            if (d < p.D) partial += q_reg[c] * K[kv_base + d];
        }
        const float m_bias = (1.0f - mask[(ulong)k * p.L + i]) * (-1e9f);
        const float score = simd_sum(partial) * p.scale + m_bias;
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
struct Af2OpmParams { uint S; uint L; uint C; };
kernel void af2_opm_raw(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device const float *mask [[buffer(2)]],
    device float *O [[buffer(3)]],
    device float *norm [[buffer(4)]],
    constant Af2OpmParams &p [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint cd = gid.x;
    const uint j = gid.y;
    const uint i = gid.z;
    const uint CC = p.C * p.C;
    if (cd >= CC || j >= p.L || i >= p.L) return;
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
    const ulong ij = (ulong)i * p.L + j;
    O[ij * CC + cd] = num;
    if (cd == 0) norm[ij] = den + 1e-3f;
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
        const float m_new = max(m, dot);
        const float corr = (m == -INFINITY) ? 0.0f : exp(m - m_new);
        const float w = exp(dot - m_new);
        l = l * corr + w;
        acc = acc * corr + w * kb[2 * C + lane];
        m = m_new;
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
// 1 simdgroup (32 threads) per (q, h).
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
    uint lane [[thread_index_in_threadgroup]]
) {
    const uint q = tg.x;
    const uint h = tg.y;
    if (q >= p.N_pad || h >= p.H) return;

    const ulong hd = (ulong)p.H * p.D;
    const ulong q_base = (ulong)q * hd + (ulong)h * p.D;
    const int k_base_idx = int(q / 32) * 32 - 48;
    const bool q_ok = (atom_mask[q] > 0.5f);
    const uint q_u = atom_uid[q];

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
    }

    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    for (uint c = 0; c < chunks; c++) {
        const uint d = lane + c * 32;
        if (d < p.D) {
            O[q_base + d] = sigmoid_f(G[q_base + d]) * (acc[c] * inv_l);
        }
    }
}

// Chai-1 8-head 8x8 Outer Product Mean: A, B [S, T, 64] -> O [T, T, 512]
// O[(i*T + j)*512 + h*64 + a*8 + b] = sum_s A[(s*T + i)*64 + h*8 + a] * B[(s*T + j)*64 + h*8 + b]
struct ChaiOpmParams { uint S; uint T; };
kernel void chai_opm_8head(
    device const float *A [[buffer(0)]],
    device const float *B [[buffer(1)]],
    device float *O [[buffer(2)]],
    constant ChaiOpmParams &p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    const uint idx = gid.x;
    const uint j = gid.y;
    const uint i = gid.z;
    if (idx >= 512 || j >= p.T || i >= p.T) return;
    const uint h = idx >> 6;
    const uint ab = idx & 63;
    const uint a = ab >> 3;
    const uint b = ab & 7;
    const uint ca = h * 8 + a;
    const uint cb = h * 8 + b;
    float acc = 0.0f;
    for (uint s = 0; s < p.S; s++) {
        acc += A[((ulong)s * p.T + i) * 64 + ca] * B[((ulong)s * p.T + j) * 64 + cb];
    }
    O[((ulong)i * p.T + j) * 512 + idx] = acc;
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
