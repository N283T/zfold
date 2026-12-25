// Zero-header PTX primitives and BF16 Tensor Core FlashAttention-2 helpers
// (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 + ldmatrix) for sm_80+.
// Inspired by colabfold-cuda/af3/src/flash.cuh, adapted for zfold's FP32
// activation buffers and zero-SDK NVRTC compilation.

#define LOG2E_F 1.4426950408889634f

__device__ __forceinline__ u32 pack_bf16x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 r;
    // PTX cvt.rn.bf16x2.f32 d, a, b -> d[31:16] = a (hi), d[15:0] = b (lo)
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return (u32)f32_to_bf16_rne(lo) | ((u32)f32_to_bf16_rne(hi) << 16);
#endif
}

__device__ __forceinline__ float ex2_approx_f(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float sigm_fast_f(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
#else
    return sigmoid_f(x);
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

__device__ __forceinline__ u32 smem_u32(const void *p) {
    u64 addr;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(addr) : "l"(p));
    return (u32)addr;
}

__device__ __forceinline__ void cp_async_cg_16(void *dst, const void *src, bool valid) {
    const u32 d = smem_u32(dst);
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;"
        :: "r"(d), "l"(src), "r"(valid ? 16 : 0)
        : "memory"
    );
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float d[4], const u32 a[4], u32 b0, u32 b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void ldsm2(u32 r[2], const void *p) {
    const u32 a = smem_u32(p);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(a)
        : "memory"
    );
}

__device__ __forceinline__ void ldsm4(u32 r[4], const void *p) {
    const u32 a = smem_u32(p);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(a)
        : "memory"
    );
}

__device__ __forceinline__ void ldsm2t(u32 r[2], const void *p) {
    const u32 a = smem_u32(p);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
        : "=r"(r[0]), "=r"(r[1])
        : "r"(a)
        : "memory"
    );
}

__device__ __forceinline__ void ldsm4t(u32 r[4], const void *p) {
    const u32 a = smem_u32(p);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(a)
        : "memory"
    );
}

// Compute one BK=32 tile of BF16 Tensor Core FlashAttention-2 for a warp holding 16 queries.
// Layout:
//   qa[KS][4]: pre-scaled Q * (scale * log2e) packed as BF16x2 m16n8k16 A-fragments
//   Ks[32 * LDD]: BF16 keys for this tile (row = key 0..31, col = d 0..Dp-1)
//   Vs[32 * LDD]: BF16 values for this tile (row = key 0..31, col = d 0..Dp-1)
//   Bs[BQ * LDB]: FP32 bias * log2e + mask * log2e (-INFINITY_F for invalid keys)
//   o[NT][4]: FP32 running accumulator (NT = Dp/8)
//   m0, m1, l0, l1: running online-softmax max & row-sum per thread's 2 rows (g, g+8)
template <int DP, int LDD, int LDB>
__device__ __forceinline__ void fa2_tile_step_bf16(
    const u32 qa[DP / 16][4],
    const u16 *Ks,
    const u16 *Vs,
    const float *Bs,
    int warp_row0,
    float o[DP / 8][4],
    float &m0,
    float &m1,
    float &l0,
    float &l1,
    int lane
) {
    constexpr int KS = DP / 16;
    constexpr int NT = DP / 8;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r0 = warp_row0 + g;
    const int r1 = r0 + 8;

    // 1. Seed S[16][32] from bias tile (4 n8 tiles = 32 keys)
    float sv[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c = nt * 8 + tig * 2;
        sv[nt][0] = Bs[r0 * LDB + c + 0];
        sv[nt][1] = Bs[r0 * LDB + c + 1];
        sv[nt][2] = Bs[r1 * LDB + c + 0];
        sv[nt][3] = Bs[r1 * LDB + c + 1];
    }

    // 2. S += Q @ K^T via mma.sync.m16n8k16 (BF16 inputs, FP32 accum)
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int k_row = nt * 8 + (lane & 7);
        #pragma unroll
        for (int k2 = 0; k2 < KS; k2 += 2) {
            if (k2 + 1 < KS) {
                u32 kb[4];
                ldsm4(kb, Ks + k_row * LDD + k2 * 16 + (lane >> 3) * 8);
                mma_m16n8k16_bf16(sv[nt], qa[k2], kb[0], kb[1]);
                mma_m16n8k16_bf16(sv[nt], qa[k2 + 1], kb[2], kb[3]);
            } else {
                u32 kb[2];
                ldsm2(kb, Ks + k_row * LDD + k2 * 16 + ((lane >> 3) & 1) * 8);
                mma_m16n8k16_bf16(sv[nt], qa[k2], kb[0], kb[1]);
            }
        }
    }

    // 3. Online softmax in log2 domain (guarded against all-masked -inf rows -> zero NaNs)
    float t0 = fmaxf(
        fmaxf(fmaxf(sv[0][0], sv[0][1]), fmaxf(sv[1][0], sv[1][1])),
        fmaxf(fmaxf(sv[2][0], sv[2][1]), fmaxf(sv[3][0], sv[3][1]))
    );
    float t1 = fmaxf(
        fmaxf(fmaxf(sv[0][2], sv[0][3]), fmaxf(sv[1][2], sv[1][3])),
        fmaxf(fmaxf(sv[2][2], sv[2][3]), fmaxf(sv[3][2], sv[3][3]))
    );
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 1));
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
    t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 1));
    t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));

    // Treat very negative masked scores (<= -1e20) as -inf
    const float n0 = fmaxf(m0, t0);
    const float n1 = fmaxf(m1, t1);
    const bool valid0 = (n0 > -1.0e30f);
    const bool valid1 = (n1 > -1.0e30f);
    const float c0 = (valid0 && m0 > -1.0e30f) ? ex2_approx_f(m0 - n0) : 0.0f;
    const float c1 = (valid1 && m1 > -1.0e30f) ? ex2_approx_f(m1 - n1) : 0.0f;
    m0 = n0;
    m1 = n1;

    #pragma unroll
    for (int et = 0; et < NT; ++et) {
        o[et][0] *= c0;
        o[et][1] *= c0;
        o[et][2] *= c1;
        o[et][3] *= c1;
    }
    l0 *= c0;
    l1 *= c1;

    // 4. P = 2^(S - max), pack into BF16x2 A-fragments, accumulate row sums & O += P @ V
    const int vk_off = ((lane >> 3) & 1) * 8 + (lane & 7);
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        float p00 = (valid0 && sv[2 * t + 0][0] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 0][0] - n0) : 0.0f;
        float p01 = (valid0 && sv[2 * t + 0][1] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 0][1] - n0) : 0.0f;
        float p10 = (valid1 && sv[2 * t + 0][2] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 0][2] - n1) : 0.0f;
        float p11 = (valid1 && sv[2 * t + 0][3] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 0][3] - n1) : 0.0f;
        float p02 = (valid0 && sv[2 * t + 1][0] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 1][0] - n0) : 0.0f;
        float p03 = (valid0 && sv[2 * t + 1][1] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 1][1] - n0) : 0.0f;
        float p12 = (valid1 && sv[2 * t + 1][2] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 1][2] - n1) : 0.0f;
        float p13 = (valid1 && sv[2 * t + 1][3] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 1][3] - n1) : 0.0f;

        l0 += (p00 + p01) + (p02 + p03);
        l1 += (p10 + p11) + (p12 + p13);

        u32 pa[4];
        pa[0] = pack_bf16x2(p00, p01);
        pa[1] = pack_bf16x2(p10, p11);
        pa[2] = pack_bf16x2(p02, p03);
        pa[3] = pack_bf16x2(p12, p13);

        const int v_row = t * 16 + vk_off;
        #pragma unroll
        for (int et = 0; et < NT; et += 2) {
            u32 vb[4];
            ldsm4t(vb, Vs + v_row * LDD + (et + (lane >> 4)) * 8);
            mma_m16n8k16_bf16(o[et], pa, vb[0], vb[1]);
            mma_m16n8k16_bf16(o[et + 1], pa, vb[2], vb[3]);
        }
    }
}

// Variant of fa2_tile_step_bf16 taking BF16 Bs[64 * LDB] (raw bias, scaled by LOG2E_F in regs)
// + explicit k_valid_count (<= 32) to mask tail keys cleanly without modifying Bs in SMEM.
template <int DP, int LDD, int LDB>
__device__ __forceinline__ void fa2_tile_step_bf16_b16(
    const u32 qa[DP / 16][4],
    const u16 *Ks,
    const u16 *Vs,
    const u16 *Bs,
    int warp_row0,
    int k_valid,
    float o[DP / 8][4],
    float &m0,
    float &m1,
    float &l0,
    float &l1,
    int lane
) {
    constexpr int KS = DP / 16;
    constexpr int NT = DP / 8;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r0 = warp_row0 + g;
    const int r1 = r0 + 8;

    float sv[4][4];
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int c = nt * 8 + tig * 2;
        const u32 b0 = *reinterpret_cast<const u32 *>(Bs + r0 * LDB + c);
        const u32 b1 = *reinterpret_cast<const u32 *>(Bs + r1 * LDB + c);
        const float b00 = (c + 0 < k_valid) ? (bf16_to_f32((u16)(b0 & 0xffffu)) * LOG2E_F) : -INFINITY_F;
        const float b01 = (c + 1 < k_valid) ? (bf16_to_f32((u16)(b0 >> 16)) * LOG2E_F) : -INFINITY_F;
        const float b10 = (c + 0 < k_valid) ? (bf16_to_f32((u16)(b1 & 0xffffu)) * LOG2E_F) : -INFINITY_F;
        const float b11 = (c + 1 < k_valid) ? (bf16_to_f32((u16)(b1 >> 16)) * LOG2E_F) : -INFINITY_F;
        sv[nt][0] = b00;
        sv[nt][1] = b01;
        sv[nt][2] = b10;
        sv[nt][3] = b11;
    }

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int k_row = nt * 8 + (lane & 7);
        #pragma unroll
        for (int k2 = 0; k2 < KS; k2 += 2) {
            if (k2 + 1 < KS) {
                u32 kb[4];
                ldsm4(kb, Ks + k_row * LDD + k2 * 16 + (lane >> 3) * 8);
                mma_m16n8k16_bf16(sv[nt], qa[k2], kb[0], kb[1]);
                mma_m16n8k16_bf16(sv[nt], qa[k2 + 1], kb[2], kb[3]);
            } else {
                u32 kb[2];
                ldsm2(kb, Ks + k_row * LDD + k2 * 16 + ((lane >> 3) & 1) * 8);
                mma_m16n8k16_bf16(sv[nt], qa[k2], kb[0], kb[1]);
            }
        }
    }

    float t0 = fmaxf(
        fmaxf(fmaxf(sv[0][0], sv[0][1]), fmaxf(sv[1][0], sv[1][1])),
        fmaxf(fmaxf(sv[2][0], sv[2][1]), fmaxf(sv[3][0], sv[3][1]))
    );
    float t1 = fmaxf(
        fmaxf(fmaxf(sv[0][2], sv[0][3]), fmaxf(sv[1][2], sv[1][3])),
        fmaxf(fmaxf(sv[2][2], sv[2][3]), fmaxf(sv[3][2], sv[3][3]))
    );
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 1));
    t0 = fmaxf(t0, __shfl_xor_sync(0xffffffffu, t0, 2));
    t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 1));
    t1 = fmaxf(t1, __shfl_xor_sync(0xffffffffu, t1, 2));

    const float n0 = fmaxf(m0, t0);
    const float n1 = fmaxf(m1, t1);
    const bool valid0 = (n0 > -1.0e30f);
    const bool valid1 = (n1 > -1.0e30f);
    const float c0 = (valid0 && m0 > -1.0e30f) ? ex2_approx_f(m0 - n0) : 0.0f;
    const float c1 = (valid1 && m1 > -1.0e30f) ? ex2_approx_f(m1 - n1) : 0.0f;
    m0 = n0;
    m1 = n1;

    #pragma unroll
    for (int et = 0; et < NT; ++et) {
        o[et][0] *= c0;
        o[et][1] *= c0;
        o[et][2] *= c1;
        o[et][3] *= c1;
    }
    l0 *= c0;
    l1 *= c1;

    const int vk_off = ((lane >> 3) & 1) * 8 + (lane & 7);
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        float p00 = (valid0 && sv[2 * t + 0][0] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 0][0] - n0) : 0.0f;
        float p01 = (valid0 && sv[2 * t + 0][1] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 0][1] - n0) : 0.0f;
        float p10 = (valid1 && sv[2 * t + 0][2] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 0][2] - n1) : 0.0f;
        float p11 = (valid1 && sv[2 * t + 0][3] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 0][3] - n1) : 0.0f;
        float p02 = (valid0 && sv[2 * t + 1][0] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 1][0] - n0) : 0.0f;
        float p03 = (valid0 && sv[2 * t + 1][1] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 1][1] - n0) : 0.0f;
        float p12 = (valid1 && sv[2 * t + 1][2] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 1][2] - n1) : 0.0f;
        float p13 = (valid1 && sv[2 * t + 1][3] > -1.0e30f) ? ex2_approx_f(sv[2 * t + 1][3] - n1) : 0.0f;

        l0 += (p00 + p01) + (p02 + p03);
        l1 += (p10 + p11) + (p12 + p13);

        u32 pa[4];
        pa[0] = pack_bf16x2(p00, p01);
        pa[1] = pack_bf16x2(p10, p11);
        pa[2] = pack_bf16x2(p02, p03);
        pa[3] = pack_bf16x2(p12, p13);

        const int v_row = t * 16 + vk_off;
        #pragma unroll
        for (int et = 0; et < NT; et += 2) {
            u32 vb[4];
            ldsm4t(vb, Vs + v_row * LDD + (et + (lane >> 4)) * 8);
            mma_m16n8k16_bf16(o[et], pa, vb[0], vb[1]);
            mma_m16n8k16_bf16(o[et + 1], pa, vb[2], vb[3]);
        }
    }
}

// Helper to pack Q tile [16, D] (pre-scaled by scale * LOG2E_F) into BF16x2 A-fragments.
// Uses a per-row base pointer lambda or strided row offset.
template <int DP>
__device__ __forceinline__ void fa2_load_q_strided(
    const float *Q,
    u64 q_row0_off,
    u64 q_row_stride,
    int i0,
    int i1,
    int Q_max,
    int D,
    float scale_log2e,
    int lane,
    u32 qa[DP / 16][4]
) {
    const int tig = lane & 3;
    const bool ok0 = (i0 < Q_max);
    const bool ok1 = (i1 < Q_max);
    const float *p0 = Q + q_row0_off;
    const float *p1 = p0 + (u64)8u * q_row_stride;
    #pragma unroll
    for (int ks = 0; ks < DP / 16; ++ks) {
        const int e = ks * 16 + tig * 2;
        const float q0a = (ok0 && e + 0 < D) ? p0[e + 0] * scale_log2e : 0.0f;
        const float q0b = (ok0 && e + 1 < D) ? p0[e + 1] * scale_log2e : 0.0f;
        const float q1a = (ok1 && e + 0 < D) ? p1[e + 0] * scale_log2e : 0.0f;
        const float q1b = (ok1 && e + 1 < D) ? p1[e + 1] * scale_log2e : 0.0f;
        const float q0c = (ok0 && e + 8 < D) ? p0[e + 8] * scale_log2e : 0.0f;
        const float q0d = (ok0 && e + 9 < D) ? p0[e + 9] * scale_log2e : 0.0f;
        const float q1c = (ok1 && e + 8 < D) ? p1[e + 8] * scale_log2e : 0.0f;
        const float q1d = (ok1 && e + 9 < D) ? p1[e + 9] * scale_log2e : 0.0f;
        qa[ks][0] = pack_bf16x2(q0a, q0b);
        qa[ks][1] = pack_bf16x2(q1a, q1b);
        qa[ks][2] = pack_bf16x2(q0c, q0d);
        qa[ks][3] = pack_bf16x2(q1c, q1d);
    }
}

template <int DP>
__device__ __forceinline__ void fa2_store_o_gated_strided(
    const float o[DP / 8][4],
    float l0,
    float l1,
    const float *G,
    float *O,
    u64 q_row0_off,
    u64 q_row_stride,
    int i0,
    int i1,
    int Q_max,
    int D,
    int lane
) {
    const int tig = lane & 3;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const bool ok0 = (i0 < Q_max);
    const bool ok1 = (i1 < Q_max);
    const float *g0 = G + q_row0_off;
    const float *g1 = g0 + (u64)8u * q_row_stride;
    float *o0 = O + q_row0_off;
    float *o1 = o0 + (u64)8u * q_row_stride;
    #pragma unroll
    for (int et = 0; et < DP / 8; ++et) {
        const int e = et * 8 + tig * 2;
        if (ok0 && e + 0 < D) o0[e + 0] = sigmoid_f(g0[e + 0]) * (o[et][0] * inv0);
        if (ok0 && e + 1 < D) o0[e + 1] = sigmoid_f(g0[e + 1]) * (o[et][1] * inv0);
        if (ok1 && e + 0 < D) o1[e + 0] = sigmoid_f(g1[e + 0]) * (o[et][2] * inv1);
        if (ok1 && e + 1 < D) o1[e + 1] = sigmoid_f(g1[e + 1]) * (o[et][3] * inv1);
    }
}

template <int DP>
__device__ __forceinline__ void fa2_store_o_strided(
    const float o[DP / 8][4],
    float l0,
    float l1,
    float *O,
    u64 q_row0_off,
    u64 q_row_stride,
    int i0,
    int i1,
    int Q_max,
    int D,
    int lane
) {
    const int tig = lane & 3;
    l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
    l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
    l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const bool ok0 = (i0 < Q_max);
    const bool ok1 = (i1 < Q_max);
    float *o0 = O + q_row0_off;
    float *o1 = o0 + (u64)8u * q_row_stride;
    #pragma unroll
    for (int et = 0; et < DP / 8; ++et) {
        const int e = et * 8 + tig * 2;
        if (ok0 && e + 0 < D) o0[e + 0] = o[et][0] * inv0;
        if (ok0 && e + 1 < D) o0[e + 1] = o[et][1] * inv0;
        if (ok1 && e + 0 < D) o1[e + 0] = o[et][2] * inv1;
        if (ok1 && e + 1 < D) o1[e + 1] = o[et][3] * inv1;
    }
}

#endif // __CUDA_ARCH__ >= 800
