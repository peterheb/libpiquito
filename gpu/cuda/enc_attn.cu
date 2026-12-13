/* Encoder & diarizer FlashAttention CUDA kernels (sm_61+, PTX 7.0):
 *   rel_attn    : Parakeet Transformer-XL relative self-attention (batched B <= 4)
 *   rope_attn   : Nemotron-3 Diarization RoPE self-attention
 *   cohere_attn : Cohere Transcribe 2 batched self-attention (dk <= 160, B <= 4)
 *
 * All three use BQ=32 x BK=32 tiling, 128 threads (4 warps: lx = tid & 7,
 * ly = tid >> 3), 128-bit float4 global/shared loads (zero bank conflicts),
 * hoisted Q in shared memory (eliminating T/32x redundant global Q loads),
 * 2x4 register-blocked Q@K^T (5.3-8.0 FMAs per LDS.128), and an optional fused
 * PK_Q8 (qb=32) epilogue (8 adjacent warp lanes x 4 elems = 1 PK_Q8 block with
 * zero shared memory) so real models skip the separate quant_q8 kernel + FP32
 * global round-trip altogether.
 */
#include "cu_defs.cuh"

typedef struct __attribute__((aligned(16))) {
    float x, y, z, w;
} f4_t;

static __device__ inline float f4_dot(f4_t a, f4_t b, float acc) {
    acc = fma_rn(a.x, b.x, acc);
    acc = fma_rn(a.y, b.y, acc);
    acc = fma_rn(a.z, b.z, acc);
    acc = fma_rn(a.w, b.w, acc);
    return acc;
}

static __device__ inline f4_t f4_add(f4_t a, f4_t b) {
    f4_t r;
    r.x = add_rn(a.x, b.x);
    r.y = add_rn(a.y, b.y);
    r.z = add_rn(a.z, b.z);
    r.w = add_rn(a.w, b.w);
    return r;
}

static __device__ inline f4_t f4_mul(f4_t a, float s) {
    f4_t r;
    r.x = mul_rn(a.x, s);
    r.y = mul_rn(a.y, s);
    r.z = mul_rn(a.z, s);
    r.w = mul_rn(a.w, s);
    return r;
}

static __device__ inline f4_t f4_fma(float s, f4_t v, f4_t o) {
    f4_t r;
    r.x = fma_rn(s, v.x, o.x);
    r.y = fma_rn(s, v.y, o.y);
    r.z = fma_rn(s, v.z, o.z);
    r.w = fma_rn(s, v.w, o.w);
    return r;
}

static __device__ inline f4_t f4_zero() {
    f4_t r = { 0.0f, 0.0f, 0.0f, 0.0f };
    return r;
}

/* 8-lane butterfly reductions for lx in 0..7 (4 rows per 32-thread warp). */
static __device__ inline float lane8_max(float x) {
    x = fmaxf_cu(x, shfl_bfly_f32(x, 4u));
    x = fmaxf_cu(x, shfl_bfly_f32(x, 2u));
    x = fmaxf_cu(x, shfl_bfly_f32(x, 1u));
    return x;
}

static __device__ inline float lane8_sum(float x) {
    x = add_rn(x, shfl_bfly_f32(x, 4u));
    x = add_rn(x, shfl_bfly_f32(x, 2u));
    x = add_rn(x, shfl_bfly_f32(x, 1u));
    return x;
}

/* Store one 32-element block (held as 8 lanes x 4 floats) to either fused
 * PK_Q8 (Au, Ad) or FP32 Out. */
static __device__ inline void store_blk4(
    f4_t v, float inv, u32 row, u32 D, u32 ho, u32 b, u32 lx, u32 dk,
    float *Out, u32 *Au, float *Ad)
{
    f4_t sv = f4_mul(v, inv);
    if (Au) {
        u32 u = 0u;
        float d = 0.0f;
        cu_quant8_group(sv.x, sv.y, sv.z, sv.w, lx, &u, &d, true);
        Au[row * (D >> 2u) + (ho >> 2u) + b * 8u + lx] = u;
        if (lx == 0u) Ad[row * (D >> 5u) + (ho >> 5u) + b] = d;
    } else if (b * 32u + lx * 4u < dk) {
        *(f4_t *)(Out + row * D + ho + b * 32u + lx * 4u) = sv;
    }
}

static __device__ inline void zero_row_head(
    u32 row, u32 D, u32 ho, u32 dk, u32 lx,
    float *Out, u32 *Au, float *Ad)
{
    if (Au) {
        u32 nb = dk >> 5u;
        for (u32 b = 0u; b < nb; b++) {
            Au[row * (D >> 2u) + (ho >> 2u) + b * 8u + lx] = 0u;
            if (lx == 0u) Ad[row * (D >> 5u) + (ho >> 5u) + b] = 0.0f;
        }
    } else {
        u32 nd4 = dk >> 2u;
        for (u32 d4 = lx; d4 < nd4; d4 += 8u)
            *(f4_t *)(Out + row * D + ho + d4 * 4u) = f4_zero();
    }
}

/* ---------------------------------------------------------- rel_attn --- */
/* Grid: (H, (T_stride + 31) / 32, B), Block: (128, 1, 1).
 * When Au != NULL (dk % 32 == 0), writes fused PK_Q8 directly to (Au, Ad). */
extern "C" __global__ void rel_attn(
    const float *Q, const float *K, const float *V,
    const float *P, const float *Params,
    float *Out, u32 *Au, float *Ad,
    u32 T_stride, u32 D, u32 S_in, u32 H, u32 dk,
    u32 bu_off, u32 bv_off, float scale,
    const u32 *Lens)
{
    __shared__ f4_t sQ[32][33];   /* 16,896 B (hoisted raw Q, dk <= 128) */
    __shared__ f4_t sBu[32];      /*    512 B */
    __shared__ f4_t sBv[32];      /*    512 B */
    __shared__ union {
        struct {
            f4_t sK[32][9];       /*  4,608 B */
            f4_t sP[64][9];       /*  9,216 B */
        } kp;
        struct {
            float sS[32][36];     /*  4,608 B */
            f4_t  sV[16][33];     /*  8,448 B */
        } sv;
    } sm;                         /* Total smem: 31,744 B */

    u32 tid = tid_x();
    u32 lx  = tid & 7u;           /* 0..7 */
    u32 ly  = tid >> 3u;          /* 0..15 */
    u32 h   = cta_x();
    u32 i0  = cta_y() * 32u;
    u32 bi  = cta_z();
    u32 T   = Lens[bi];
    u32 base_t = bi * T_stride;
    u32 nd4 = dk >> 2u;           /* 4..32 */
    u32 ho  = h * dk;

    if (i0 >= T) {
        if (i0 + ly < T_stride)
            zero_row_head(base_t + i0 + ly, D, ho, dk, lx, Out, Au, Ad);
        if (i0 + ly + 16u < T_stride)
            zero_row_head(base_t + i0 + ly + 16u, D, ho, dk, lx, Out, Au, Ad);
        return;
    }

    /* Hoist Q[i0..i0+31], bu, bv into shared memory ONCE before j0 loop! */
    u32 qi0 = base_t + ((i0 + ly < T) ? (i0 + ly) : (T - 1u));
    u32 qi1 = base_t + ((i0 + ly + 16u < T) ? (i0 + ly + 16u) : (T - 1u));
    for (u32 d4 = lx; d4 < nd4; d4 += 8u) {
        sQ[ly      ][d4] = *(const f4_t *)(Q + qi0 * S_in + ho + d4 * 4u);
        sQ[ly + 16u][d4] = *(const f4_t *)(Q + qi1 * S_in + ho + d4 * 4u);
    }
    if (tid < nd4) {
        sBu[tid] = *(const f4_t *)(Params + bu_off + ho + tid * 4u);
        sBv[tid] = *(const f4_t *)(Params + bv_off + ho + tid * 4u);
    }
    sync_threads();

    float m_run0 = -3.402823466e38f, l_run0 = 0.0f;
    float m_run1 = -3.402823466e38f, l_run1 = 0.0f;
    f4_t o00 = f4_zero(), o01 = f4_zero(), o02 = f4_zero(), o03 = f4_zero();
    f4_t o10 = f4_zero(), o11 = f4_zero(), o12 = f4_zero(), o13 = f4_zero();

    i32 p_max = (i32)(2u * T_stride) - 2;
    u32 pr_lo = 15u - ly + lx;    /* 0..22 */
    u32 pr_md = 31u - ly + lx;    /* 16..38 (shared between row0 and row1!) */

    for (u32 j0 = 0u; j0 < T; j0 += 32u) {
        u32 nk = (T - j0 < 32u) ? (T - j0) : 32u;
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        i32 p_base = (i32)T_stride - 1 - (i32)(i0 + 31u) + (i32)j0;
        u32 jj0 = base_t + ((j0 + ly < T) ? (j0 + ly) : (T - 1u));
        u32 jj1 = base_t + ((j0 + ly + 16u < T) ? (j0 + ly + 16u) : (T - 1u));

        for (u32 kd4 = 0u; kd4 < nd4; kd4 += 8u) {
            u32 n4 = (nd4 - kd4 < 8u) ? (nd4 - kd4) : 8u;
            if (lx < n4) {
                u32 d_off = ho + (kd4 + lx) * 4u;
                sm.kp.sK[ly      ][lx] = *(const f4_t *)(K + jj0 * S_in + d_off);
                sm.kp.sK[ly + 16u][lx] = *(const f4_t *)(K + jj1 * S_in + d_off);
                #pragma unroll
                for (u32 step = 0u; step < 4u; step++) {
                    u32 r = ly + step * 16u;
                    if (r < 63u) {
                        i32 pr = p_base + (i32)r;
                        if (pr < 0) pr = 0;
                        if (pr > p_max) pr = p_max;
                        sm.kp.sP[r][lx] = *(const f4_t *)(P + (u32)pr * D + d_off);
                    }
                }
            }
            sync_threads();

            if (n4 == 8u) {
                #pragma unroll 2
                for (u32 dd = 0u; dd < 8u; dd++) {
                    u32 d4 = kd4 + dd;
                    f4_t bu  = sBu[d4];
                    f4_t bv  = sBv[d4];
                    f4_t q0  = sQ[ly      ][d4];
                    f4_t q1  = sQ[ly + 16u][d4];
                    f4_t q0u = f4_add(q0, bu), q0v = f4_add(q0, bv);
                    f4_t q1u = f4_add(q1, bu), q1v = f4_add(q1, bv);

                    f4_t k0 = sm.kp.sK[lx      ][dd];
                    f4_t k1 = sm.kp.sK[lx +  8u][dd];
                    f4_t k2 = sm.kp.sK[lx + 16u][dd];
                    f4_t k3 = sm.kp.sK[lx + 24u][dd];
                    s00 = f4_dot(q0u, k0, s00); s01 = f4_dot(q0u, k1, s01);
                    s02 = f4_dot(q0u, k2, s02); s03 = f4_dot(q0u, k3, s03);
                    s10 = f4_dot(q1u, k0, s10); s11 = f4_dot(q1u, k1, s11);
                    s12 = f4_dot(q1u, k2, s12); s13 = f4_dot(q1u, k3, s13);

                    /* Reuse p_m0/p_m1 across row0 (c=lx, lx+8) and row1 (c=lx+16, lx+24)! */
                    f4_t p_l0 = sm.kp.sP[pr_lo      ][dd];
                    f4_t p_l1 = sm.kp.sP[pr_lo +  8u][dd];
                    f4_t p_m0 = sm.kp.sP[pr_md      ][dd];
                    f4_t p_m1 = sm.kp.sP[pr_md +  8u][dd];
                    f4_t p_h0 = sm.kp.sP[pr_md + 16u][dd];
                    f4_t p_h1 = sm.kp.sP[pr_md + 24u][dd];
                    s00 = f4_dot(q0v, p_m0, s00); s01 = f4_dot(q0v, p_m1, s01);
                    s02 = f4_dot(q0v, p_h0, s02); s03 = f4_dot(q0v, p_h1, s03);
                    s10 = f4_dot(q1v, p_l0, s10); s11 = f4_dot(q1v, p_l1, s11);
                    s12 = f4_dot(q1v, p_m0, s12); s13 = f4_dot(q1v, p_m1, s13);
                }
            } else {
                for (u32 dd = 0u; dd < n4; dd++) {
                    u32 d4 = kd4 + dd;
                    f4_t bu  = sBu[d4], bv = sBv[d4];
                    f4_t q0  = sQ[ly      ][d4], q1 = sQ[ly + 16u][d4];
                    f4_t q0u = f4_add(q0, bu), q0v = f4_add(q0, bv);
                    f4_t q1u = f4_add(q1, bu), q1v = f4_add(q1, bv);
                    f4_t k0 = sm.kp.sK[lx][dd], k1 = sm.kp.sK[lx+8u][dd],
                         k2 = sm.kp.sK[lx+16u][dd], k3 = sm.kp.sK[lx+24u][dd];
                    s00 = f4_dot(q0u, k0, s00); s01 = f4_dot(q0u, k1, s01);
                    s02 = f4_dot(q0u, k2, s02); s03 = f4_dot(q0u, k3, s03);
                    s10 = f4_dot(q1u, k0, s10); s11 = f4_dot(q1u, k1, s11);
                    s12 = f4_dot(q1u, k2, s12); s13 = f4_dot(q1u, k3, s13);
                    f4_t p_l0 = sm.kp.sP[pr_lo][dd], p_l1 = sm.kp.sP[pr_lo+8u][dd],
                         p_m0 = sm.kp.sP[pr_md][dd], p_m1 = sm.kp.sP[pr_md+8u][dd],
                         p_h0 = sm.kp.sP[pr_md+16u][dd], p_h1 = sm.kp.sP[pr_md+24u][dd];
                    s00 = f4_dot(q0v, p_m0, s00); s01 = f4_dot(q0v, p_m1, s01);
                    s02 = f4_dot(q0v, p_h0, s02); s03 = f4_dot(q0v, p_h1, s03);
                    s10 = f4_dot(q1v, p_l0, s10); s11 = f4_dot(q1v, p_l1, s11);
                    s12 = f4_dot(q1v, p_m0, s12); s13 = f4_dot(q1v, p_m1, s13);
                }
            }
            sync_threads();
        }

        bool v0 = lx < nk, v1 = (lx + 8u) < nk, v2 = (lx + 16u) < nk, v3 = (lx + 24u) < nk;
        s00 = v0 ? mul_rn(s00, scale) : -3.402823466e38f;
        s01 = v1 ? mul_rn(s01, scale) : -3.402823466e38f;
        s02 = v2 ? mul_rn(s02, scale) : -3.402823466e38f;
        s03 = v3 ? mul_rn(s03, scale) : -3.402823466e38f;
        s10 = v0 ? mul_rn(s10, scale) : -3.402823466e38f;
        s11 = v1 ? mul_rn(s11, scale) : -3.402823466e38f;
        s12 = v2 ? mul_rn(s12, scale) : -3.402823466e38f;
        s13 = v3 ? mul_rn(s13, scale) : -3.402823466e38f;

        float mt0 = lane8_max(fmaxf_cu(fmaxf_cu(s00, s01), fmaxf_cu(s02, s03)));
        float mt1 = lane8_max(fmaxf_cu(fmaxf_cu(s10, s11), fmaxf_cu(s12, s13)));
        float mn0 = fmaxf_cu(m_run0, mt0);
        float mn1 = fmaxf_cu(m_run1, mt1);
        float a0  = (j0 > 0u) ? cu_expf(sub_rn(m_run0, mn0)) : 0.0f;
        float a1  = (j0 > 0u) ? cu_expf(sub_rn(m_run1, mn1)) : 0.0f;

        float e00 = v0 ? cu_expf(sub_rn(s00, mn0)) : 0.0f;
        float e01 = v1 ? cu_expf(sub_rn(s01, mn0)) : 0.0f;
        float e02 = v2 ? cu_expf(sub_rn(s02, mn0)) : 0.0f;
        float e03 = v3 ? cu_expf(sub_rn(s03, mn0)) : 0.0f;
        float e10 = v0 ? cu_expf(sub_rn(s10, mn1)) : 0.0f;
        float e11 = v1 ? cu_expf(sub_rn(s11, mn1)) : 0.0f;
        float e12 = v2 ? cu_expf(sub_rn(s12, mn1)) : 0.0f;
        float e13 = v3 ? cu_expf(sub_rn(s13, mn1)) : 0.0f;

        float lt0 = lane8_sum(add_rn(add_rn(e00, e01), add_rn(e02, e03)));
        float lt1 = lane8_sum(add_rn(add_rn(e10, e11), add_rn(e12, e13)));

        sm.sv.sS[ly      ][lx      ] = e00; sm.sv.sS[ly      ][lx +  8u] = e01;
        sm.sv.sS[ly      ][lx + 16u] = e02; sm.sv.sS[ly      ][lx + 24u] = e03;
        sm.sv.sS[ly + 16u][lx      ] = e10; sm.sv.sS[ly + 16u][lx +  8u] = e11;
        sm.sv.sS[ly + 16u][lx + 16u] = e12; sm.sv.sS[ly + 16u][lx + 24u] = e13;

        o00 = f4_mul(o00, a0); o01 = f4_mul(o01, a0); o02 = f4_mul(o02, a0); o03 = f4_mul(o03, a0);
        o10 = f4_mul(o10, a1); o11 = f4_mul(o11, a1); o12 = f4_mul(o12, a1); o13 = f4_mul(o13, a1);

        for (u32 kc = 0u; kc < nk; kc += 16u) {
            u32 nkc = (nk - kc < 16u) ? (nk - kc) : 16u;
            u32 jv  = base_t + ((j0 + kc + ly < T) ? (j0 + kc + ly) : (T - 1u));
            for (u32 d4 = lx; d4 < nd4; d4 += 8u)
                sm.sv.sV[ly][d4] = *(const f4_t *)(V + jv * S_in + ho + d4 * 4u);
            sync_threads();

            if (dk == 128u) {
                for (u32 k = 0u; k < nkc; k++) {
                    float w0 = sm.sv.sS[ly      ][kc + k];
                    float w1 = sm.sv.sS[ly + 16u][kc + k];
                    f4_t vv0 = sm.sv.sV[k][lx      ];
                    f4_t vv1 = sm.sv.sV[k][lx +  8u];
                    f4_t vv2 = sm.sv.sV[k][lx + 16u];
                    f4_t vv3 = sm.sv.sV[k][lx + 24u];
                    o00 = f4_fma(w0, vv0, o00); o10 = f4_fma(w1, vv0, o10);
                    o01 = f4_fma(w0, vv1, o01); o11 = f4_fma(w1, vv1, o11);
                    o02 = f4_fma(w0, vv2, o02); o12 = f4_fma(w1, vv2, o12);
                    o03 = f4_fma(w0, vv3, o03); o13 = f4_fma(w1, vv3, o13);
                }
            } else {
                for (u32 k = 0u; k < nkc; k++) {
                    float w0 = sm.sv.sS[ly      ][kc + k];
                    float w1 = sm.sv.sS[ly + 16u][kc + k];
                    if (lx < nd4)       { f4_t vv = sm.sv.sV[k][lx      ]; o00 = f4_fma(w0, vv, o00); o10 = f4_fma(w1, vv, o10); }
                    if (lx +  8u < nd4) { f4_t vv = sm.sv.sV[k][lx +  8u]; o01 = f4_fma(w0, vv, o01); o11 = f4_fma(w1, vv, o11); }
                    if (lx + 16u < nd4) { f4_t vv = sm.sv.sV[k][lx + 16u]; o02 = f4_fma(w0, vv, o02); o12 = f4_fma(w1, vv, o12); }
                    if (lx + 24u < nd4) { f4_t vv = sm.sv.sV[k][lx + 24u]; o03 = f4_fma(w0, vv, o03); o13 = f4_fma(w1, vv, o13); }
                }
            }
            sync_threads();
        }
        l_run0 = add_rn(mul_rn(l_run0, a0), lt0); m_run0 = mn0;
        l_run1 = add_rn(mul_rn(l_run1, a1), lt1); m_run1 = mn1;
    }

    if (i0 + ly < T) {
        float inv0 = div_rn(1.0f, l_run0);
        u32 row = base_t + i0 + ly;
        store_blk4(o00, inv0, row, D, ho, 0u, lx, dk, Out, Au, Ad);
        if (dk > 32u) store_blk4(o01, inv0, row, D, ho, 1u, lx, dk, Out, Au, Ad);
        if (dk > 64u) store_blk4(o02, inv0, row, D, ho, 2u, lx, dk, Out, Au, Ad);
        if (dk > 96u) store_blk4(o03, inv0, row, D, ho, 3u, lx, dk, Out, Au, Ad);
    } else if (i0 + ly < T_stride) {
        zero_row_head(base_t + i0 + ly, D, ho, dk, lx, Out, Au, Ad);
    }
    if (i0 + ly + 16u < T) {
        float inv1 = div_rn(1.0f, l_run1);
        u32 row = base_t + i0 + ly + 16u;
        store_blk4(o10, inv1, row, D, ho, 0u, lx, dk, Out, Au, Ad);
        if (dk > 32u) store_blk4(o11, inv1, row, D, ho, 1u, lx, dk, Out, Au, Ad);
        if (dk > 64u) store_blk4(o12, inv1, row, D, ho, 2u, lx, dk, Out, Au, Ad);
        if (dk > 96u) store_blk4(o13, inv1, row, D, ho, 3u, lx, dk, Out, Au, Ad);
    } else if (i0 + ly + 16u < T_stride) {
        zero_row_head(base_t + i0 + ly + 16u, D, ho, dk, lx, Out, Au, Ad);
    }
}

/* --------------------------------------------------------- rope_attn --- */
/* Grid: (H, (T + 15) / 16, 1), Block: (128, 1, 1).
 * Post-RoPE FlashAttention (Q and K pre-rotated in-place by rope_qk).
 * Q_TILE=16 doubles CTA parallelism (eliminating wave-tail cliffs on H=8),
 * cuts live registers and smem (~19.5 KB -> high SM occupancy), loads all 32
 * V rows in a single barrier when dk <= 64, supports packed QKV via S_in
 * (e.g. 3*D), and fuses PK_Q8 output directly into (Au, Ad). */
extern "C" __global__ void rope_attn(
    const float *Q, const float *K, const float *V,
    float *Out, u32 *Au, float *Ad,
    u32 T, u32 D, u32 S_in, u32 H, u32 dk, float scale)
{
    __shared__ f4_t sQ[16][33];   /* 8,448 B (hoisted Q, dk <= 128) */
    __shared__ union {
        f4_t sK[32][17];          /* 8,704 B (full dk <= 64 in 1 pass, else 2 passes) */
        struct {
            float sS[16][36];     /* 2,304 B */
            union {
                f4_t sV16[16][33]; /* 8,448 B (dk > 64) */
                f4_t sV32[32][17]; /* 8,704 B (dk <= 64, 1 pass!) */
            } v;
        } sv;
    } sm;                         /* Total smem: 19,456 B */

    u32 tid = tid_x();
    u32 lx  = tid & 7u;           /* 0..7 */
    u32 ly  = tid >> 3u;          /* 0..15 */
    u32 h   = cta_x();
    u32 i0  = cta_y() * 16u;
    u32 nd4 = dk >> 2u;           /* 4..32 */
    u32 ho  = h * dk;

    u32 qi = (i0 + ly < T) ? (i0 + ly) : (T - 1u);
    for (u32 d4 = lx; d4 < nd4; d4 += 8u)
        sQ[ly][d4] = *(const f4_t *)(Q + qi * S_in + ho + d4 * 4u);
    sync_threads();

    float m_run = -3.402823466e38f, l_run = 0.0f;
    f4_t o0 = f4_zero(), o1 = f4_zero(), o2 = f4_zero(), o3 = f4_zero();

    for (u32 j0 = 0u; j0 < T; j0 += 32u) {
        u32 nk = (T - j0 < 32u) ? (T - j0) : 32u;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        u32 jj0 = (j0 + ly < T) ? (j0 + ly) : (T - 1u);
        u32 jj1 = (j0 + ly + 16u < T) ? (j0 + ly + 16u) : (T - 1u);

        if (dk == 64u) {
            sm.sK[ly      ][lx     ] = *(const f4_t *)(K + jj0 * S_in + ho + lx * 4u);
            sm.sK[ly      ][lx + 8u] = *(const f4_t *)(K + jj0 * S_in + ho + (lx + 8u) * 4u);
            sm.sK[ly + 16u][lx     ] = *(const f4_t *)(K + jj1 * S_in + ho + lx * 4u);
            sm.sK[ly + 16u][lx + 8u] = *(const f4_t *)(K + jj1 * S_in + ho + (lx + 8u) * 4u);
            sync_threads();

            #pragma unroll 4
            for (u32 dd = 0u; dd < 16u; dd++) {
                f4_t qv = sQ[ly][dd];
                s0 = f4_dot(qv, sm.sK[lx      ][dd], s0);
                s1 = f4_dot(qv, sm.sK[lx +  8u][dd], s1);
                s2 = f4_dot(qv, sm.sK[lx + 16u][dd], s2);
                s3 = f4_dot(qv, sm.sK[lx + 24u][dd], s3);
            }
            sync_threads();
        } else {
            for (u32 kd4 = 0u; kd4 < nd4; kd4 += 16u) {
                u32 n4 = (nd4 - kd4 < 16u) ? (nd4 - kd4) : 16u;
                for (u32 dd = lx; dd < n4; dd += 8u) {
                    u32 off = (kd4 + dd) * 4u;
                    sm.sK[ly      ][dd] = *(const f4_t *)(K + jj0 * S_in + ho + off);
                    sm.sK[ly + 16u][dd] = *(const f4_t *)(K + jj1 * S_in + ho + off);
                }
                sync_threads();
                for (u32 dd = 0u; dd < n4; dd++) {
                    f4_t qv = sQ[ly][kd4 + dd];
                    s0 = f4_dot(qv, sm.sK[lx      ][dd], s0);
                    s1 = f4_dot(qv, sm.sK[lx +  8u][dd], s1);
                    s2 = f4_dot(qv, sm.sK[lx + 16u][dd], s2);
                    s3 = f4_dot(qv, sm.sK[lx + 24u][dd], s3);
                }
                sync_threads();
            }
        }

        bool v0 = lx < nk, v1 = (lx + 8u) < nk, v2 = (lx + 16u) < nk, v3 = (lx + 24u) < nk;
        s0 = v0 ? mul_rn(s0, scale) : -3.402823466e38f;
        s1 = v1 ? mul_rn(s1, scale) : -3.402823466e38f;
        s2 = v2 ? mul_rn(s2, scale) : -3.402823466e38f;
        s3 = v3 ? mul_rn(s3, scale) : -3.402823466e38f;

        float mt    = lane8_max(fmaxf_cu(fmaxf_cu(s0, s1), fmaxf_cu(s2, s3)));
        float mn    = fmaxf_cu(m_run, mt);
        float alpha = (j0 > 0u) ? cu_expf(sub_rn(m_run, mn)) : 0.0f;

        float e0 = v0 ? cu_expf(sub_rn(s0, mn)) : 0.0f;
        float e1 = v1 ? cu_expf(sub_rn(s1, mn)) : 0.0f;
        float e2 = v2 ? cu_expf(sub_rn(s2, mn)) : 0.0f;
        float e3 = v3 ? cu_expf(sub_rn(s3, mn)) : 0.0f;
        float lt = lane8_sum(add_rn(add_rn(e0, e1), add_rn(e2, e3)));

        sm.sv.sS[ly][lx      ] = e0; sm.sv.sS[ly][lx +  8u] = e1;
        sm.sv.sS[ly][lx + 16u] = e2; sm.sv.sS[ly][lx + 24u] = e3;

        o0 = f4_mul(o0, alpha); o1 = f4_mul(o1, alpha);
        o2 = f4_mul(o2, alpha); o3 = f4_mul(o3, alpha);

        if (dk == 64u) {
            sm.sv.v.sV32[ly      ][lx     ] = *(const f4_t *)(V + jj0 * S_in + ho + lx * 4u);
            sm.sv.v.sV32[ly      ][lx + 8u] = *(const f4_t *)(V + jj0 * S_in + ho + (lx + 8u) * 4u);
            sm.sv.v.sV32[ly + 16u][lx     ] = *(const f4_t *)(V + jj1 * S_in + ho + lx * 4u);
            sm.sv.v.sV32[ly + 16u][lx + 8u] = *(const f4_t *)(V + jj1 * S_in + ho + (lx + 8u) * 4u);
            sync_threads();

            #pragma unroll 4
            for (u32 k = 0u; k < nk; k++) {
                float w = sm.sv.sS[ly][k];
                o0 = f4_fma(w, sm.sv.v.sV32[k][lx     ], o0);
                o1 = f4_fma(w, sm.sv.v.sV32[k][lx + 8u], o1);
            }
            sync_threads();
        } else {
            for (u32 kc = 0u; kc < nk; kc += 16u) {
                u32 nkc = (nk - kc < 16u) ? (nk - kc) : 16u;
                u32 jv  = (j0 + kc + ly < T) ? (j0 + kc + ly) : (T - 1u);
                for (u32 d4 = lx; d4 < nd4; d4 += 8u)
                    sm.sv.v.sV16[ly][d4] = *(const f4_t *)(V + jv * S_in + ho + d4 * 4u);
                sync_threads();
                for (u32 k = 0u; k < nkc; k++) {
                    float w = sm.sv.sS[ly][kc + k];
                    if (lx < nd4)       o0 = f4_fma(w, sm.sv.v.sV16[k][lx      ], o0);
                    if (lx +  8u < nd4) o1 = f4_fma(w, sm.sv.v.sV16[k][lx +  8u], o1);
                    if (lx + 16u < nd4) o2 = f4_fma(w, sm.sv.v.sV16[k][lx + 16u], o2);
                    if (lx + 24u < nd4) o3 = f4_fma(w, sm.sv.v.sV16[k][lx + 24u], o3);
                }
                sync_threads();
            }
        }
        l_run = add_rn(mul_rn(l_run, alpha), lt);
        m_run = mn;
    }

    if (i0 + ly < T) {
        float inv = div_rn(1.0f, l_run);
        u32 row = i0 + ly;
        store_blk4(o0, inv, row, D, ho, 0u, lx, dk, Out, Au, Ad);
        if (dk > 32u) store_blk4(o1, inv, row, D, ho, 1u, lx, dk, Out, Au, Ad);
        if (dk > 64u) store_blk4(o2, inv, row, D, ho, 2u, lx, dk, Out, Au, Ad);
        if (dk > 96u) store_blk4(o3, inv, row, D, ho, 3u, lx, dk, Out, Au, Ad);
    }
}

/* ------------------------------------------------------- cohere_attn --- */
/* Grid: (H, (T_stride + 31) / 32, B), Block: (128, 1, 1).
 * Specialized unrolled paths for dk=96 (Nano), dk=128 (2B), dk=160, plus
 * optional fused PK_Q8 output directly into (Au, Ad). */
extern "C" __global__ void cohere_attn(
    const float *Q, const float *K, const float *V,
    float *Out, u32 *Au, float *Ad,
    u32 T_stride, u32 D, u32 S_in, u32 H, u32 dk, float scale,
    const u32 *Lens)
{
    __shared__ f4_t sQ[32][41];   /* 20,992 B (hoisted Q, dk <= 160) */
    __shared__ union {
        f4_t sK[32][9];           /*  4,608 B */
        struct {
            float sS[32][36];     /*  4,608 B */
            f4_t  sV[16][41];     /* 10,496 B */
        } sv;
    } sm;                         /* Total smem: 36,096 B */

    u32 tid = tid_x();
    u32 lx  = tid & 7u;           /* 0..7 */
    u32 ly  = tid >> 3u;          /* 0..15 */
    u32 h   = cta_x();
    u32 i0  = cta_y() * 32u;
    u32 bi  = cta_z();
    u32 T   = Lens[bi];
    u32 base_t = bi * T_stride;
    u32 nd4 = dk >> 2u;           /* 4..40 */
    u32 ho  = h * dk;

    if (i0 >= T) {
        if (i0 + ly < T_stride)
            zero_row_head(base_t + i0 + ly, D, ho, dk, lx, Out, Au, Ad);
        if (i0 + ly + 16u < T_stride)
            zero_row_head(base_t + i0 + ly + 16u, D, ho, dk, lx, Out, Au, Ad);
        return;
    }

    /* Hoist Q[i0..i0+31] ONCE before j0 loop! */
    u32 qi0 = base_t + ((i0 + ly < T) ? (i0 + ly) : (T - 1u));
    u32 qi1 = base_t + ((i0 + ly + 16u < T) ? (i0 + ly + 16u) : (T - 1u));
    for (u32 d4 = lx; d4 < nd4; d4 += 8u) {
        sQ[ly      ][d4] = *(const f4_t *)(Q + qi0 * S_in + ho + d4 * 4u);
        sQ[ly + 16u][d4] = *(const f4_t *)(Q + qi1 * S_in + ho + d4 * 4u);
    }
    sync_threads();

    float m_run0 = -3.402823466e38f, l_run0 = 0.0f;
    float m_run1 = -3.402823466e38f, l_run1 = 0.0f;
    f4_t o00 = f4_zero(), o01 = f4_zero(), o02 = f4_zero(), o03 = f4_zero(), o04 = f4_zero();
    f4_t o10 = f4_zero(), o11 = f4_zero(), o12 = f4_zero(), o13 = f4_zero(), o14 = f4_zero();

    for (u32 j0 = 0u; j0 < T; j0 += 32u) {
        u32 nk = (T - j0 < 32u) ? (T - j0) : 32u;
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        u32 jj0 = base_t + ((j0 + ly < T) ? (j0 + ly) : (T - 1u));
        u32 jj1 = base_t + ((j0 + ly + 16u < T) ? (j0 + ly + 16u) : (T - 1u));

        for (u32 kd4 = 0u; kd4 < nd4; kd4 += 8u) {
            u32 n4 = (nd4 - kd4 < 8u) ? (nd4 - kd4) : 8u;
            if (lx < n4) {
                u32 d_off = ho + (kd4 + lx) * 4u;
                sm.sK[ly      ][lx] = *(const f4_t *)(K + jj0 * S_in + d_off);
                sm.sK[ly + 16u][lx] = *(const f4_t *)(K + jj1 * S_in + d_off);
            }
            sync_threads();

            if (n4 == 8u) {
                #pragma unroll 2
                for (u32 dd = 0u; dd < 8u; dd++) {
                    f4_t q0 = sQ[ly      ][kd4 + dd];
                    f4_t q1 = sQ[ly + 16u][kd4 + dd];
                    f4_t k0 = sm.sK[lx      ][dd];
                    f4_t k1 = sm.sK[lx +  8u][dd];
                    f4_t k2 = sm.sK[lx + 16u][dd];
                    f4_t k3 = sm.sK[lx + 24u][dd];
                    s00 = f4_dot(q0, k0, s00); s01 = f4_dot(q0, k1, s01);
                    s02 = f4_dot(q0, k2, s02); s03 = f4_dot(q0, k3, s03);
                    s10 = f4_dot(q1, k0, s10); s11 = f4_dot(q1, k1, s11);
                    s12 = f4_dot(q1, k2, s12); s13 = f4_dot(q1, k3, s13);
                }
            } else {
                for (u32 dd = 0u; dd < n4; dd++) {
                    f4_t q0 = sQ[ly      ][kd4 + dd];
                    f4_t q1 = sQ[ly + 16u][kd4 + dd];
                    f4_t k0 = sm.sK[lx      ][dd];
                    f4_t k1 = sm.sK[lx +  8u][dd];
                    f4_t k2 = sm.sK[lx + 16u][dd];
                    f4_t k3 = sm.sK[lx + 24u][dd];
                    s00 = f4_dot(q0, k0, s00); s01 = f4_dot(q0, k1, s01);
                    s02 = f4_dot(q0, k2, s02); s03 = f4_dot(q0, k3, s03);
                    s10 = f4_dot(q1, k0, s10); s11 = f4_dot(q1, k1, s11);
                    s12 = f4_dot(q1, k2, s12); s13 = f4_dot(q1, k3, s13);
                }
            }
            sync_threads();
        }

        bool v0 = lx < nk, v1 = (lx + 8u) < nk, v2 = (lx + 16u) < nk, v3 = (lx + 24u) < nk;
        s00 = v0 ? mul_rn(s00, scale) : -3.402823466e38f;
        s01 = v1 ? mul_rn(s01, scale) : -3.402823466e38f;
        s02 = v2 ? mul_rn(s02, scale) : -3.402823466e38f;
        s03 = v3 ? mul_rn(s03, scale) : -3.402823466e38f;
        s10 = v0 ? mul_rn(s10, scale) : -3.402823466e38f;
        s11 = v1 ? mul_rn(s11, scale) : -3.402823466e38f;
        s12 = v2 ? mul_rn(s12, scale) : -3.402823466e38f;
        s13 = v3 ? mul_rn(s13, scale) : -3.402823466e38f;

        float mt0 = lane8_max(fmaxf_cu(fmaxf_cu(s00, s01), fmaxf_cu(s02, s03)));
        float mt1 = lane8_max(fmaxf_cu(fmaxf_cu(s10, s11), fmaxf_cu(s12, s13)));
        float mn0 = fmaxf_cu(m_run0, mt0);
        float mn1 = fmaxf_cu(m_run1, mt1);
        float a0  = (j0 > 0u) ? cu_expf(sub_rn(m_run0, mn0)) : 0.0f;
        float a1  = (j0 > 0u) ? cu_expf(sub_rn(m_run1, mn1)) : 0.0f;

        float e00 = v0 ? cu_expf(sub_rn(s00, mn0)) : 0.0f;
        float e01 = v1 ? cu_expf(sub_rn(s01, mn0)) : 0.0f;
        float e02 = v2 ? cu_expf(sub_rn(s02, mn0)) : 0.0f;
        float e03 = v3 ? cu_expf(sub_rn(s03, mn0)) : 0.0f;
        float e10 = v0 ? cu_expf(sub_rn(s10, mn1)) : 0.0f;
        float e11 = v1 ? cu_expf(sub_rn(s11, mn1)) : 0.0f;
        float e12 = v2 ? cu_expf(sub_rn(s12, mn1)) : 0.0f;
        float e13 = v3 ? cu_expf(sub_rn(s13, mn1)) : 0.0f;

        float lt0 = lane8_sum(add_rn(add_rn(e00, e01), add_rn(e02, e03)));
        float lt1 = lane8_sum(add_rn(add_rn(e10, e11), add_rn(e12, e13)));

        sm.sv.sS[ly      ][lx      ] = e00; sm.sv.sS[ly      ][lx +  8u] = e01;
        sm.sv.sS[ly      ][lx + 16u] = e02; sm.sv.sS[ly      ][lx + 24u] = e03;
        sm.sv.sS[ly + 16u][lx      ] = e10; sm.sv.sS[ly + 16u][lx +  8u] = e11;
        sm.sv.sS[ly + 16u][lx + 16u] = e12; sm.sv.sS[ly + 16u][lx + 24u] = e13;

        o00 = f4_mul(o00, a0); o01 = f4_mul(o01, a0); o02 = f4_mul(o02, a0); o03 = f4_mul(o03, a0); o04 = f4_mul(o04, a0);
        o10 = f4_mul(o10, a1); o11 = f4_mul(o11, a1); o12 = f4_mul(o12, a1); o13 = f4_mul(o13, a1); o14 = f4_mul(o14, a1);

        for (u32 kc = 0u; kc < nk; kc += 16u) {
            u32 nkc = (nk - kc < 16u) ? (nk - kc) : 16u;
            u32 jv  = base_t + ((j0 + kc + ly < T) ? (j0 + kc + ly) : (T - 1u));
            for (u32 d4 = lx; d4 < nd4; d4 += 8u)
                sm.sv.sV[ly][d4] = *(const f4_t *)(V + jv * S_in + ho + d4 * 4u);
            sync_threads();

            if (dk == 128u) {
                for (u32 k = 0u; k < nkc; k++) {
                    float w0 = sm.sv.sS[ly      ][kc + k];
                    float w1 = sm.sv.sS[ly + 16u][kc + k];
                    f4_t vv0 = sm.sv.sV[k][lx      ];
                    f4_t vv1 = sm.sv.sV[k][lx +  8u];
                    f4_t vv2 = sm.sv.sV[k][lx + 16u];
                    f4_t vv3 = sm.sv.sV[k][lx + 24u];
                    o00 = f4_fma(w0, vv0, o00); o10 = f4_fma(w1, vv0, o10);
                    o01 = f4_fma(w0, vv1, o01); o11 = f4_fma(w1, vv1, o11);
                    o02 = f4_fma(w0, vv2, o02); o12 = f4_fma(w1, vv2, o12);
                    o03 = f4_fma(w0, vv3, o03); o13 = f4_fma(w1, vv3, o13);
                }
            } else if (dk == 96u) {
                for (u32 k = 0u; k < nkc; k++) {
                    float w0 = sm.sv.sS[ly      ][kc + k];
                    float w1 = sm.sv.sS[ly + 16u][kc + k];
                    f4_t vv0 = sm.sv.sV[k][lx      ];
                    f4_t vv1 = sm.sv.sV[k][lx +  8u];
                    f4_t vv2 = sm.sv.sV[k][lx + 16u];
                    o00 = f4_fma(w0, vv0, o00); o10 = f4_fma(w1, vv0, o10);
                    o01 = f4_fma(w0, vv1, o01); o11 = f4_fma(w1, vv1, o11);
                    o02 = f4_fma(w0, vv2, o02); o12 = f4_fma(w1, vv2, o12);
                }
            } else if (dk == 160u) {
                for (u32 k = 0u; k < nkc; k++) {
                    float w0 = sm.sv.sS[ly      ][kc + k];
                    float w1 = sm.sv.sS[ly + 16u][kc + k];
                    f4_t vv0 = sm.sv.sV[k][lx      ];
                    f4_t vv1 = sm.sv.sV[k][lx +  8u];
                    f4_t vv2 = sm.sv.sV[k][lx + 16u];
                    f4_t vv3 = sm.sv.sV[k][lx + 24u];
                    f4_t vv4 = sm.sv.sV[k][lx + 32u];
                    o00 = f4_fma(w0, vv0, o00); o10 = f4_fma(w1, vv0, o10);
                    o01 = f4_fma(w0, vv1, o01); o11 = f4_fma(w1, vv1, o11);
                    o02 = f4_fma(w0, vv2, o02); o12 = f4_fma(w1, vv2, o12);
                    o03 = f4_fma(w0, vv3, o03); o13 = f4_fma(w1, vv3, o13);
                    o04 = f4_fma(w0, vv4, o04); o14 = f4_fma(w1, vv4, o14);
                }
            } else {
                for (u32 k = 0u; k < nkc; k++) {
                    float w0 = sm.sv.sS[ly      ][kc + k];
                    float w1 = sm.sv.sS[ly + 16u][kc + k];
                    if (lx < nd4)       { f4_t vv = sm.sv.sV[k][lx      ]; o00 = f4_fma(w0, vv, o00); o10 = f4_fma(w1, vv, o10); }
                    if (lx +  8u < nd4) { f4_t vv = sm.sv.sV[k][lx +  8u]; o01 = f4_fma(w0, vv, o01); o11 = f4_fma(w1, vv, o11); }
                    if (lx + 16u < nd4) { f4_t vv = sm.sv.sV[k][lx + 16u]; o02 = f4_fma(w0, vv, o02); o12 = f4_fma(w1, vv, o12); }
                    if (lx + 24u < nd4) { f4_t vv = sm.sv.sV[k][lx + 24u]; o03 = f4_fma(w0, vv, o03); o13 = f4_fma(w1, vv, o13); }
                    if (lx + 32u < nd4) { f4_t vv = sm.sv.sV[k][lx + 32u]; o04 = f4_fma(w0, vv, o04); o14 = f4_fma(w1, vv, o14); }
                }
            }
            sync_threads();
        }
        l_run0 = add_rn(mul_rn(l_run0, a0), lt0); m_run0 = mn0;
        l_run1 = add_rn(mul_rn(l_run1, a1), lt1); m_run1 = mn1;
    }

    if (i0 + ly < T) {
        float inv0 = div_rn(1.0f, l_run0);
        u32 row = base_t + i0 + ly;
        store_blk4(o00, inv0, row, D, ho, 0u, lx, dk, Out, Au, Ad);
        if (dk >  32u) store_blk4(o01, inv0, row, D, ho, 1u, lx, dk, Out, Au, Ad);
        if (dk >  64u) store_blk4(o02, inv0, row, D, ho, 2u, lx, dk, Out, Au, Ad);
        if (dk >  96u) store_blk4(o03, inv0, row, D, ho, 3u, lx, dk, Out, Au, Ad);
        if (dk > 128u) store_blk4(o04, inv0, row, D, ho, 4u, lx, dk, Out, Au, Ad);
    } else if (i0 + ly < T_stride) {
        zero_row_head(base_t + i0 + ly, D, ho, dk, lx, Out, Au, Ad);
    }
    if (i0 + ly + 16u < T) {
        float inv1 = div_rn(1.0f, l_run1);
        u32 row = base_t + i0 + ly + 16u;
        store_blk4(o10, inv1, row, D, ho, 0u, lx, dk, Out, Au, Ad);
        if (dk >  32u) store_blk4(o11, inv1, row, D, ho, 1u, lx, dk, Out, Au, Ad);
        if (dk >  64u) store_blk4(o12, inv1, row, D, ho, 2u, lx, dk, Out, Au, Ad);
        if (dk >  96u) store_blk4(o13, inv1, row, D, ho, 3u, lx, dk, Out, Au, Ad);
        if (dk > 128u) store_blk4(o14, inv1, row, D, ho, 4u, lx, dk, Out, Au, Ad);
    } else if (i0 + ly + 16u < T_stride) {
        zero_row_head(base_t + i0 + ly + 16u, D, ho, dk, lx, Out, Au, Ad);
    }
}
