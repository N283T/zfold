// Zero-header common CUDA C++ definitions, bitwise FP16/BF16 converters,
// warp/block reductions, and parameter structs matching zfold/src/gpu.zig.

typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;
typedef unsigned char u8;
typedef signed char i8;

#define INFINITY_F (__int_as_float(0x7f800000))

__device__ __forceinline__ float bf16_to_f32(u16 h) {
    return __uint_as_float(((u32)h) << 16);
}

__device__ __forceinline__ u16 f32_to_bf16_rne(float v) {
    u32 bits = __float_as_uint(v);
    u32 lsb = (bits >> 16) & 1u;
    u32 rounded = bits + 0x7fffu + lsb;
    return (u16)(rounded >> 16);
}

__device__ __forceinline__ float f32_round_bf16(float v) {
    return bf16_to_f32(f32_to_bf16_rne(v));
}

__device__ __forceinline__ float f16_to_f32(u16 h) {
    u32 sign = (u32)(h & 0x8000u) << 16;
    u32 exp  = (h >> 10) & 0x1fu;
    u32 mant = h & 0x03ffu;
    u32 out;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03ffu;
            out = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7f800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return __uint_as_float(out);
}

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float *sbuf, u32 tid, u32 tg_size) {
    v = warp_sum(v);
    if (tg_size <= 32u) return v;
    if ((tid & 31u) == 0u) sbuf[tid >> 5] = v;
    __syncthreads();
    if (tid < 32u) {
        const u32 n_warps = (tg_size + 31u) >> 5;
        float wv = (tid < n_warps) ? sbuf[tid] : 0.0f;
        wv = warp_sum(wv);
        if (tid == 0u) sbuf[0] = wv;
    }
    __syncthreads();
    return sbuf[0];
}

__device__ __forceinline__ float clamp_f(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ int clamp_i(int x, int lo, int hi) {
    return max(min(x, hi), lo);
}

// ============================================================================
// Parameter structs matching zfold/src/gpu.zig extern structs byte-for-byte
// ============================================================================

struct GemmParams { u32 M, N, K, has_bias; };
struct GemmAlphaParams { u32 M, N, K, flags; float alpha, beta; };
struct SdpaTrainParams { u32 L, H, D, n_queries, n_keys; float scale; };
struct RmsNormBwdParams { u32 rows, dim; float eps; u32 flags; };
struct ModBwdParams { u32 rows, dim; float eps; u32 scale_off, dx_accum; };
struct ScatterRangeParams { u32 n_tokens, dim; };
struct GemmQParams { u32 M, N, K, has_bias, n_groups; };
struct NormParams { u32 rows, dim; float eps; u32 flags; };
struct ModParams { u32 rows, dim; float eps; u32 shift_off, scale_off; };
struct SplitParams { u32 rows, half_dim; };
struct GateParams { u32 rows, dim, gate_off; };
struct ScaleAddParams { u32 n; float alpha; };
struct ClipParams { u32 n; float limit; };
struct Rope1DParams { u32 L, H, D; };
struct RopeNDParams { u32 L, H, D, qkv_stride, qkv_off; };
struct SplitQkvParams { u32 L, C; };
struct SdpaParams { u32 L, H_q, H_kv, D; float scale; u32 mask_mode, n_queries, n_keys; };
struct GatherParams { u32 n_out, dim; };
struct PoolParams { u32 n_tokens, max_atoms, dim; };
struct FourierParams { u32 N, in_dim, num_freqs, out_stride, out_off; };
struct CopyColsParams { u32 rows, cols, src_stride, src_off, dst_stride, dst_off; };
struct PairOuterParams { u32 T, C, mode, dist_stride; };
struct TriMulParams { u32 T, C, outgoing; };
struct PairSymParams { u32 T, C; };
struct PlddtProjParams { u32 N, D, n_bins, max_slots; };
struct TriAttnParams { u32 T, H, D; float scale; u32 starting, has_mask; };
struct PairSoftmaxParams { u32 T, H; };
struct MsaPwaParams { u32 S, T, H, D; };
struct OpmParams { u32 S, T, C; };
struct SdpaBiasGatedParams { u32 T, H, D; float scale; u32 bias_stride, bias_off; };
struct AtomPairInitParams { u32 N_pad, atom_z; };
struct AtomPairAddParams { u32 N_pad, T, atom_z, has_z; };
struct AtomWindowSdpaParams { u32 N_pad, H, D; float scale; u32 bias_stride, bias_off; };
struct BroadcastAddParams { u32 rows, dim, period; };
struct AdaLnMappedParams { u32 rows, dim, cond_stride, alpha_off, beta_off, use_map; float eps; };
struct GatedAddMappedParams { u32 rows, dim, cond_stride, gamma_off, use_map; };
struct GatherColsParams { u32 rows, cols, dst_stride, dst_off, use_mask; };
struct Af2MsaAttnParams { u32 S, L, H, D; float scale; };
struct Af2ColMeanParams { u32 S, L, C; };
struct Af2OpmParams { u32 S, L, C; };
struct Af2DivAddParams { u32 L, C; };
struct Af2PtsGlobalParams { u32 L, H, P, stride, off, is_multimer; };
struct Af2IpaAttnParams {
    u32 L, H, Cs, Pq;
    u32 q_stride, q_head_stride, k_stride, k_off, k_head_stride;
    float q_scale;
};
struct Af2IpaOutParams {
    u32 L, H, Cs, Pv, Cz;
    u32 v_stride, v_off, v_head_stride;
};
struct Af2RigidUpdateParams { u32 L; };
struct Ef2PairJoinParams { u32 T, C; };
struct Ef2RmsModParams { u32 rows, dim, mod_stride, shift_off, scale_off; float eps; };
struct Ef2SwaPrepParams { u32 A, H, D; float eps; u32 round_bf16; };
struct Ef2SwaAttnParams { u32 A, H, D, hw; float scale; };
struct Ef2RowPoolParams { u32 T, C; };
struct Ef2PlddtAtomParams { u32 A, D, n_bins; };
struct ChaiAtomPairInitParams { u32 N_pad, T, atom_z, has_z; };
struct ChaiAdalnParams { u32 rows, dim; float eps; };
struct ChaiOpmParams { u32 S, T; };
struct ChaiPairTransParams { u32 T, C; };
struct ChaiAddConstParams { u32 n; float val; };
struct ChaiMaskRowsParams { u32 rows, dim; };
struct Af3AtomPairInitParams { u32 N_pad, N_real, atom_z; };
struct Af3AtomPairAddParams { u32 N_pad, N_real, T, atom_z, has_z; };
struct Af3AtomWindowSdpaParams { u32 N_pad, N_real, H, D; float scale; u32 bias_stride, bias_off; };
