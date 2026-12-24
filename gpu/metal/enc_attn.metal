/* Encoder & diarizer FlashAttention Metal 4 kernels:
 *   rel_attn    : Parakeet Transformer-XL relative self-attention (B <= 4)
 *   rope_attn   : Nemotron-3 Diarization RoPE self-attention
 *   cohere_attn : Cohere Transcribe 2 batched self-attention (dk <= 160, B <= 4)
 *
 * All three compute exact FP32 Q@K^T, online softmax (core/vmath.h mtl_expf),
 * and P@V, and can write either FP32 OutF or bfloat OutBF directly (mode=1)
 * to feed gemm_w8_bf16 with zero extra cast dispatch.
 */
#include "mtl_defs.h"

inline float f4_dot(float4 a, float4 b, float acc) {
    acc = fma(a.x, b.x, acc);
    acc = fma(a.y, b.y, acc);
    acc = fma(a.z, b.z, acc);
    acc = fma(a.w, b.w, acc);
    return acc;
}

inline void store_attn_blk4(
    float4 v, float inv, ulong row, uint D, uint ho, uint b, uint lx, uint dk,
    uint out_bf, device float *OutF, device bfloat *OutBF)
{
    uint col = b * 32u + lx * 4u;
    if (col >= dk) return;
    float4 sv = v * inv;
    ulong base = row * (ulong)D + (ulong)(ho + col);
    if (out_bf) {
        OutBF[base + 0u] = (bfloat)sv.x;
        OutBF[base + 1u] = (bfloat)sv.y;
        OutBF[base + 2u] = (bfloat)sv.z;
        OutBF[base + 3u] = (bfloat)sv.w;
    } else {
        *(device float4 *)(OutF + base) = sv;
    }
}

inline void zero_attn_row(
    ulong row, uint D, uint ho, uint dk, uint lx,
    uint out_bf, device float *OutF, device bfloat *OutBF)
{
    uint nd4 = dk >> 2u;
    for (uint d4 = lx; d4 < nd4; d4 += 8u) {
        ulong base = row * (ulong)D + (ulong)(ho + d4 * 4u);
        if (out_bf) {
            OutBF[base + 0u] = (bfloat)0.0f;
            OutBF[base + 1u] = (bfloat)0.0f;
            OutBF[base + 2u] = (bfloat)0.0f;
            OutBF[base + 3u] = (bfloat)0.0f;
        } else {
            *(device float4 *)(OutF + base) = float4(0.0f);
        }
    }
}

/* ---------------------------------------------------------- rel_attn --- */
/* Grid: (H, (T_stride + 31) / 32, B), TG: (128, 1, 1).
 * Threadgroup memory: 31,232 B (< 32 KB limit). */
struct RelAttnArgs {
    uint  T_stride;
    uint  D;
    uint  S_in;
    uint  H;
    uint  dk;
    uint  bu_off;
    uint  bv_off;
    float scale;
    uint  out_bf;
};

kernel void rel_attn(
    device const float  *Q      [[buffer(0)]],
    device const float  *K      [[buffer(1)]],
    device const float  *V      [[buffer(2)]],
    device const float  *P      [[buffer(3)]],
    device const float  *Params [[buffer(4)]],
    device float        *OutF   [[buffer(5)]],
    device bfloat       *OutBF  [[buffer(6)]],
    device const uint   *Lens   [[buffer(7)]],
    constant RelAttnArgs &p     [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float4 sQ[32][32];  /* 16,384 B (dk <= 128) */
    threadgroup float4 sBu[32];     /*    512 B */
    threadgroup float4 sBv[32];     /*    512 B */
    /* Reuse 13,824 B scratch between (sK+sP) and (sS+sV) */
    threadgroup float4 sKP[96][9];  /* 13,824 B: [0..31]=sK, [32..95]=sP */
    /* Alias sS (32*36 floats = 288 float4s = 32*9 float4s) + sV (16*32 float4s = 512 float4s) -> 800 <= 864 float4s! */
    threadgroup float  *sS_raw = (threadgroup float *)&sKP[0][0];
    threadgroup float4 *sV_raw = &sKP[32][0];

    uint lx = tid & 7u;
    uint ly = tid >> 3u;
    uint h  = tgid.x;
    uint i0 = tgid.y * 32u;
    uint bi = tgid.z;
    uint T  = Lens[bi];
    uint base_t = bi * p.T_stride;
    uint nd4 = p.dk >> 2u;
    uint ho  = h * p.dk;

    if (i0 >= T) {
        if (i0 + ly < p.T_stride)
            zero_attn_row(base_t + i0 + ly, p.D, ho, p.dk, lx, p.out_bf, OutF, OutBF);
        if (i0 + ly + 16u < p.T_stride)
            zero_attn_row(base_t + i0 + ly + 16u, p.D, ho, p.dk, lx, p.out_bf, OutF, OutBF);
        return;
    }

    uint qi0 = base_t + ((i0 + ly < T) ? (i0 + ly) : (T - 1u));
    uint qi1 = base_t + ((i0 + ly + 16u < T) ? (i0 + ly + 16u) : (T - 1u));
    for (uint d4 = lx; d4 < nd4; d4 += 8u) {
        sQ[ly      ][d4] = *(device const float4 *)(Q + (ulong)qi0 * p.S_in + ho + d4 * 4u);
        sQ[ly + 16u][d4] = *(device const float4 *)(Q + (ulong)qi1 * p.S_in + ho + d4 * 4u);
    }
    if (tid < nd4) {
        sBu[tid] = *(device const float4 *)(Params + p.bu_off + ho + tid * 4u);
        sBv[tid] = *(device const float4 *)(Params + p.bv_off + ho + tid * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_run0 = -3.402823466e38f, l_run0 = 0.0f;
    float m_run1 = -3.402823466e38f, l_run1 = 0.0f;
    float4 o00 = float4(0.0f), o01 = float4(0.0f), o02 = float4(0.0f), o03 = float4(0.0f);
    float4 o10 = float4(0.0f), o11 = float4(0.0f), o12 = float4(0.0f), o13 = float4(0.0f);

    int  p_max = (int)(2u * p.T_stride) - 2;
    uint pr_lo = 15u - ly + lx;
    uint pr_md = 31u - ly + lx;

    for (uint j0 = 0u; j0 < T; j0 += 32u) {
        uint nk = min(T - j0, 32u);
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        int  p_base = (int)p.T_stride - 1 - (int)(i0 + 31u) + (int)j0;
        uint jj0 = base_t + ((j0 + ly < T) ? (j0 + ly) : (T - 1u));
        uint jj1 = base_t + ((j0 + ly + 16u < T) ? (j0 + ly + 16u) : (T - 1u));

        for (uint kd4 = 0u; kd4 < nd4; kd4 += 8u) {
            uint n4 = min(nd4 - kd4, 8u);
            if (lx < n4) {
                uint d_off = ho + (kd4 + lx) * 4u;
                sKP[ly      ][lx] = *(device const float4 *)(K + (ulong)jj0 * p.S_in + d_off);
                sKP[ly + 16u][lx] = *(device const float4 *)(K + (ulong)jj1 * p.S_in + d_off);
                #pragma clang loop unroll(full)
                for (uint step = 0u; step < 4u; step++) {
                    uint r = ly + step * 16u;
                    if (r < 63u) {
                        int pr = clamp(p_base + (int)r, 0, p_max);
                        sKP[32u + r][lx] = *(device const float4 *)(P + (ulong)(uint)pr * p.D + d_off);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint dd = 0u; dd < n4; dd++) {
                uint d4 = kd4 + dd;
                float4 bu = sBu[d4], bv = sBv[d4];
                float4 q0 = sQ[ly][d4], q1 = sQ[ly + 16u][d4];
                float4 q0u = q0 + bu, q0v = q0 + bv;
                float4 q1u = q1 + bu, q1v = q1 + bv;

                float4 k0 = sKP[lx      ][dd], k1 = sKP[lx +  8u][dd];
                float4 k2 = sKP[lx + 16u][dd], k3 = sKP[lx + 24u][dd];
                s00 = f4_dot(q0u, k0, s00); s01 = f4_dot(q0u, k1, s01);
                s02 = f4_dot(q0u, k2, s02); s03 = f4_dot(q0u, k3, s03);
                s10 = f4_dot(q1u, k0, s10); s11 = f4_dot(q1u, k1, s11);
                s12 = f4_dot(q1u, k2, s12); s13 = f4_dot(q1u, k3, s13);

                float4 p_l0 = sKP[32u + pr_lo      ][dd], p_l1 = sKP[32u + pr_lo +  8u][dd];
                float4 p_m0 = sKP[32u + pr_md      ][dd], p_m1 = sKP[32u + pr_md +  8u][dd];
                float4 p_h0 = sKP[32u + pr_md + 16u][dd], p_h1 = sKP[32u + pr_md + 24u][dd];
                s00 = f4_dot(q0v, p_m0, s00); s01 = f4_dot(q0v, p_m1, s01);
                s02 = f4_dot(q0v, p_h0, s02); s03 = f4_dot(q0v, p_h1, s03);
                s10 = f4_dot(q1v, p_l0, s10); s11 = f4_dot(q1v, p_l1, s11);
                s12 = f4_dot(q1v, p_m0, s12); s13 = f4_dot(q1v, p_m1, s13);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        bool v0 = lx < nk, v1 = (lx + 8u) < nk, v2 = (lx + 16u) < nk, v3 = (lx + 24u) < nk;
        s00 = v0 ? s00 * p.scale : -3.402823466e38f;
        s01 = v1 ? s01 * p.scale : -3.402823466e38f;
        s02 = v2 ? s02 * p.scale : -3.402823466e38f;
        s03 = v3 ? s03 * p.scale : -3.402823466e38f;
        s10 = v0 ? s10 * p.scale : -3.402823466e38f;
        s11 = v1 ? s11 * p.scale : -3.402823466e38f;
        s12 = v2 ? s12 * p.scale : -3.402823466e38f;
        s13 = v3 ? s13 * p.scale : -3.402823466e38f;

        float mt0 = lane8_max(fmax(fmax(s00, s01), fmax(s02, s03)));
        float mt1 = lane8_max(fmax(fmax(s10, s11), fmax(s12, s13)));
        float mn0 = fmax(m_run0, mt0);
        float mn1 = fmax(m_run1, mt1);
        float a0  = (j0 > 0u) ? mtl_expf(m_run0 - mn0) : 0.0f;
        float a1  = (j0 > 0u) ? mtl_expf(m_run1 - mn1) : 0.0f;

        float e00 = v0 ? mtl_expf(s00 - mn0) : 0.0f;
        float e01 = v1 ? mtl_expf(s01 - mn0) : 0.0f;
        float e02 = v2 ? mtl_expf(s02 - mn0) : 0.0f;
        float e03 = v3 ? mtl_expf(s03 - mn0) : 0.0f;
        float e10 = v0 ? mtl_expf(s10 - mn1) : 0.0f;
        float e11 = v1 ? mtl_expf(s11 - mn1) : 0.0f;
        float e12 = v2 ? mtl_expf(s12 - mn1) : 0.0f;
        float e13 = v3 ? mtl_expf(s13 - mn1) : 0.0f;

        float lt0 = lane8_sum((e00 + e01) + (e02 + e03));
        float lt1 = lane8_sum((e10 + e11) + (e12 + e13));

        sS_raw[ly * 36u + lx      ] = e00; sS_raw[ly * 36u + lx +  8u] = e01;
        sS_raw[ly * 36u + lx + 16u] = e02; sS_raw[ly * 36u + lx + 24u] = e03;
        sS_raw[(ly + 16u) * 36u + lx      ] = e10; sS_raw[(ly + 16u) * 36u + lx +  8u] = e11;
        sS_raw[(ly + 16u) * 36u + lx + 16u] = e12; sS_raw[(ly + 16u) * 36u + lx + 24u] = e13;

        o00 *= a0; o01 *= a0; o02 *= a0; o03 *= a0;
        o10 *= a1; o11 *= a1; o12 *= a1; o13 *= a1;

        for (uint kc = 0u; kc < nk; kc += 16u) {
            uint nkc = min(nk - kc, 16u);
            uint jv  = base_t + ((j0 + kc + ly < T) ? (j0 + kc + ly) : (T - 1u));
            for (uint d4 = lx; d4 < nd4; d4 += 8u)
                sV_raw[ly * 32u + d4] = *(device const float4 *)(V + (ulong)jv * p.S_in + ho + d4 * 4u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (p.dk == 128u) {
                for (uint k = 0u; k < nkc; k++) {
                    float w0 = sS_raw[ly * 36u + kc + k];
                    float w1 = sS_raw[(ly + 16u) * 36u + kc + k];
                    float4 vv0 = sV_raw[k * 32u + lx      ];
                    float4 vv1 = sV_raw[k * 32u + lx +  8u];
                    float4 vv2 = sV_raw[k * 32u + lx + 16u];
                    float4 vv3 = sV_raw[k * 32u + lx + 24u];
                    o00 = fma(w0, vv0, o00); o10 = fma(w1, vv0, o10);
                    o01 = fma(w0, vv1, o01); o11 = fma(w1, vv1, o11);
                    o02 = fma(w0, vv2, o02); o12 = fma(w1, vv2, o12);
                    o03 = fma(w0, vv3, o03); o13 = fma(w1, vv3, o13);
                }
            } else {
                for (uint k = 0u; k < nkc; k++) {
                    float w0 = sS_raw[ly * 36u + kc + k];
                    float w1 = sS_raw[(ly + 16u) * 36u + kc + k];
                    if (lx < nd4)       { float4 vv = sV_raw[k * 32u + lx      ]; o00 = fma(w0, vv, o00); o10 = fma(w1, vv, o10); }
                    if (lx +  8u < nd4) { float4 vv = sV_raw[k * 32u + lx +  8u]; o01 = fma(w0, vv, o01); o11 = fma(w1, vv, o11); }
                    if (lx + 16u < nd4) { float4 vv = sV_raw[k * 32u + lx + 16u]; o02 = fma(w0, vv, o02); o12 = fma(w1, vv, o12); }
                    if (lx + 24u < nd4) { float4 vv = sV_raw[k * 32u + lx + 24u]; o03 = fma(w0, vv, o03); o13 = fma(w1, vv, o13); }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        l_run0 = l_run0 * a0 + lt0; m_run0 = mn0;
        l_run1 = l_run1 * a1 + lt1; m_run1 = mn1;
    }

    if (i0 + ly < T) {
        float inv0 = 1.0f / l_run0;
        ulong row = base_t + i0 + ly;
        store_attn_blk4(o00, inv0, row, p.D, ho, 0u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 32u) store_attn_blk4(o01, inv0, row, p.D, ho, 1u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 64u) store_attn_blk4(o02, inv0, row, p.D, ho, 2u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 96u) store_attn_blk4(o03, inv0, row, p.D, ho, 3u, lx, p.dk, p.out_bf, OutF, OutBF);
    } else if (i0 + ly < p.T_stride) {
        zero_attn_row(base_t + i0 + ly, p.D, ho, p.dk, lx, p.out_bf, OutF, OutBF);
    }
    if (i0 + ly + 16u < T) {
        float inv1 = 1.0f / l_run1;
        ulong row = base_t + i0 + ly + 16u;
        store_attn_blk4(o10, inv1, row, p.D, ho, 0u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 32u) store_attn_blk4(o11, inv1, row, p.D, ho, 1u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 64u) store_attn_blk4(o12, inv1, row, p.D, ho, 2u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 96u) store_attn_blk4(o13, inv1, row, p.D, ho, 3u, lx, p.dk, p.out_bf, OutF, OutBF);
    } else if (i0 + ly + 16u < p.T_stride) {
        zero_attn_row(base_t + i0 + ly + 16u, p.D, ho, p.dk, lx, p.out_bf, OutF, OutBF);
    }
}

/* --------------------------------------------------------- rope_attn --- */
/* Grid: (H, (T + 15) / 16, 1), TG: (128, 1, 1).
 * Post-RoPE FlashAttention for Nemotron-3 Diarization (dk <= 128). */
struct RopeAttnArgs {
    uint  T;
    uint  D;
    uint  S_in;
    uint  H;
    uint  dk;
    float scale;
    uint  out_bf;
};

kernel void rope_attn(
    device const float   *Q     [[buffer(0)]],
    device const float   *K     [[buffer(1)]],
    device const float   *V     [[buffer(2)]],
    device float         *OutF  [[buffer(3)]],
    device bfloat        *OutBF [[buffer(4)]],
    constant RopeAttnArgs &p    [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float4 sQ[16][32];  /* 8,192 B */
    threadgroup float4 sK[32][16];  /* 8,192 B (also sV32[32][16] or sV16[16][32]) */
    threadgroup float  sS[16][36];  /* 2,304 B */

    uint lx  = tid & 7u;
    uint ly  = tid >> 3u;
    uint h   = tgid.x;
    uint i0  = tgid.y * 16u;
    uint nd4 = p.dk >> 2u;
    uint ho  = h * p.dk;

    uint qi = (i0 + ly < p.T) ? (i0 + ly) : (p.T - 1u);
    for (uint d4 = lx; d4 < nd4; d4 += 8u)
        sQ[ly][d4] = *(device const float4 *)(Q + (ulong)qi * p.S_in + ho + d4 * 4u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_run = -3.402823466e38f, l_run = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint j0 = 0u; j0 < p.T; j0 += 32u) {
        uint nk = min(p.T - j0, 32u);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        uint jj0 = (j0 + ly < p.T) ? (j0 + ly) : (p.T - 1u);
        uint jj1 = (j0 + ly + 16u < p.T) ? (j0 + ly + 16u) : (p.T - 1u);

        for (uint kd4 = 0u; kd4 < nd4; kd4 += 16u) {
            uint n4 = min(nd4 - kd4, 16u);
            for (uint dd = lx; dd < n4; dd += 8u) {
                uint off = (kd4 + dd) * 4u;
                sK[ly      ][dd] = *(device const float4 *)(K + (ulong)jj0 * p.S_in + ho + off);
                sK[ly + 16u][dd] = *(device const float4 *)(K + (ulong)jj1 * p.S_in + ho + off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint dd = 0u; dd < n4; dd++) {
                float4 qv = sQ[ly][kd4 + dd];
                s0 = f4_dot(qv, sK[lx      ][dd], s0);
                s1 = f4_dot(qv, sK[lx +  8u][dd], s1);
                s2 = f4_dot(qv, sK[lx + 16u][dd], s2);
                s3 = f4_dot(qv, sK[lx + 24u][dd], s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        bool v0 = lx < nk, v1 = (lx + 8u) < nk, v2 = (lx + 16u) < nk, v3 = (lx + 24u) < nk;
        s0 = v0 ? s0 * p.scale : -3.402823466e38f;
        s1 = v1 ? s1 * p.scale : -3.402823466e38f;
        s2 = v2 ? s2 * p.scale : -3.402823466e38f;
        s3 = v3 ? s3 * p.scale : -3.402823466e38f;

        float mt    = lane8_max(fmax(fmax(s0, s1), fmax(s2, s3)));
        float mn    = fmax(m_run, mt);
        float alpha = (j0 > 0u) ? mtl_expf(m_run - mn) : 0.0f;

        float e0 = v0 ? mtl_expf(s0 - mn) : 0.0f;
        float e1 = v1 ? mtl_expf(s1 - mn) : 0.0f;
        float e2 = v2 ? mtl_expf(s2 - mn) : 0.0f;
        float e3 = v3 ? mtl_expf(s3 - mn) : 0.0f;
        float lt = lane8_sum((e0 + e1) + (e2 + e3));

        sS[ly][lx      ] = e0; sS[ly][lx +  8u] = e1;
        sS[ly][lx + 16u] = e2; sS[ly][lx + 24u] = e3;

        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha;

        if (p.dk <= 64u) {
            for (uint d4 = lx; d4 < nd4; d4 += 8u) {
                sK[ly      ][d4] = *(device const float4 *)(V + (ulong)jj0 * p.S_in + ho + d4 * 4u);
                sK[ly + 16u][d4] = *(device const float4 *)(V + (ulong)jj1 * p.S_in + ho + d4 * 4u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0u; k < nk; k++) {
                float w = sS[ly][k];
                if (lx < nd4)      o0 = fma(w, sK[k][lx     ], o0);
                if (lx + 8u < nd4) o1 = fma(w, sK[k][lx + 8u], o1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup float4 *sV16 = &sK[0][0]; /* 512 float4s = 16 * 32 */
            for (uint kc = 0u; kc < nk; kc += 16u) {
                uint nkc = min(nk - kc, 16u);
                uint jv  = (j0 + kc + ly < p.T) ? (j0 + kc + ly) : (p.T - 1u);
                for (uint d4 = lx; d4 < nd4; d4 += 8u)
                    sV16[ly * 32u + d4] = *(device const float4 *)(V + (ulong)jv * p.S_in + ho + d4 * 4u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint k = 0u; k < nkc; k++) {
                    float w = sS[ly][kc + k];
                    if (lx < nd4)       o0 = fma(w, sV16[k * 32u + lx      ], o0);
                    if (lx +  8u < nd4) o1 = fma(w, sV16[k * 32u + lx +  8u], o1);
                    if (lx + 16u < nd4) o2 = fma(w, sV16[k * 32u + lx + 16u], o2);
                    if (lx + 24u < nd4) o3 = fma(w, sV16[k * 32u + lx + 24u], o3);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        l_run = l_run * alpha + lt;
        m_run = mn;
    }

    if (i0 + ly < p.T) {
        float inv = 1.0f / l_run;
        ulong row = i0 + ly;
        store_attn_blk4(o0, inv, row, p.D, ho, 0u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 32u) store_attn_blk4(o1, inv, row, p.D, ho, 1u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 64u) store_attn_blk4(o2, inv, row, p.D, ho, 2u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 96u) store_attn_blk4(o3, inv, row, p.D, ho, 3u, lx, p.dk, p.out_bf, OutF, OutBF);
    }
}

/* ------------------------------------------------------- cohere_attn --- */
/* Batched self-attention for Cohere Transcribe 2 (nano dk=96, 2B dk=128, up to dk=160).
 * Grid: (H, (T_stride + 15) / 16, B), TG: (128, 1, 1). */
struct CohereAttnArgs {
    uint  T_stride;
    uint  D;
    uint  S_in;
    uint  H;
    uint  dk;
    float scale;
    uint  out_bf;
};

kernel void cohere_attn(
    device const float     *Q     [[buffer(0)]],
    device const float     *K     [[buffer(1)]],
    device const float     *V     [[buffer(2)]],
    device float           *OutF  [[buffer(3)]],
    device bfloat          *OutBF [[buffer(4)]],
    device const uint      *Lens  [[buffer(5)]],
    constant CohereAttnArgs &p    [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float4 sQ[16][40];  /* 10,240 B (dk <= 160) */
    threadgroup float4 sKV[32][20]; /* 10,240 B (640 float4s: K as [32][20] or V as [16][40]) */
    threadgroup float  sS[16][36];  /*  2,304 B */

    uint lx = tid & 7u;
    uint ly = tid >> 3u;
    uint h  = tgid.x;
    uint i0 = tgid.y * 16u;
    uint bi = tgid.z;
    uint T  = Lens[bi];
    uint base_t = bi * p.T_stride;
    uint nd4 = p.dk >> 2u;
    uint ho  = h * p.dk;

    if (i0 >= T) {
        if (i0 + ly < p.T_stride)
            zero_attn_row(base_t + i0 + ly, p.D, ho, p.dk, lx, p.out_bf, OutF, OutBF);
        return;
    }

    uint qi = base_t + ((i0 + ly < T) ? (i0 + ly) : (T - 1u));
    for (uint d4 = lx; d4 < nd4; d4 += 8u)
        sQ[ly][d4] = *(device const float4 *)(Q + (ulong)qi * p.S_in + ho + d4 * 4u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_run = -3.402823466e38f, l_run = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f), o4 = float4(0.0f);

    for (uint j0 = 0u; j0 < T; j0 += 32u) {
        uint nk = min(T - j0, 32u);
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        uint jj0 = base_t + ((j0 + ly < T) ? (j0 + ly) : (T - 1u));
        uint jj1 = base_t + ((j0 + ly + 16u < T) ? (j0 + ly + 16u) : (T - 1u));

        for (uint kd4 = 0u; kd4 < nd4; kd4 += 20u) {
            uint n4 = min(nd4 - kd4, 20u);
            for (uint dd = lx; dd < n4; dd += 8u) {
                uint off = (kd4 + dd) * 4u;
                sKV[ly      ][dd] = *(device const float4 *)(K + (ulong)jj0 * p.S_in + ho + off);
                sKV[ly + 16u][dd] = *(device const float4 *)(K + (ulong)jj1 * p.S_in + ho + off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint dd = 0u; dd < n4; dd++) {
                float4 qv = sQ[ly][kd4 + dd];
                s0 = f4_dot(qv, sKV[lx      ][dd], s0);
                s1 = f4_dot(qv, sKV[lx +  8u][dd], s1);
                s2 = f4_dot(qv, sKV[lx + 16u][dd], s2);
                s3 = f4_dot(qv, sKV[lx + 24u][dd], s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        bool v0 = lx < nk, v1 = (lx + 8u) < nk, v2 = (lx + 16u) < nk, v3 = (lx + 24u) < nk;
        s0 = v0 ? s0 * p.scale : -3.402823466e38f;
        s1 = v1 ? s1 * p.scale : -3.402823466e38f;
        s2 = v2 ? s2 * p.scale : -3.402823466e38f;
        s3 = v3 ? s3 * p.scale : -3.402823466e38f;

        float mt    = lane8_max(fmax(fmax(s0, s1), fmax(s2, s3)));
        float mn    = fmax(m_run, mt);
        float alpha = (j0 > 0u) ? mtl_expf(m_run - mn) : 0.0f;

        float e0 = v0 ? mtl_expf(s0 - mn) : 0.0f;
        float e1 = v1 ? mtl_expf(s1 - mn) : 0.0f;
        float e2 = v2 ? mtl_expf(s2 - mn) : 0.0f;
        float e3 = v3 ? mtl_expf(s3 - mn) : 0.0f;
        float lt = lane8_sum((e0 + e1) + (e2 + e3));

        sS[ly][lx      ] = e0; sS[ly][lx +  8u] = e1;
        sS[ly][lx + 16u] = e2; sS[ly][lx + 24u] = e3;

        o0 *= alpha; o1 *= alpha; o2 *= alpha; o3 *= alpha; o4 *= alpha;

        threadgroup float4 *sV16 = &sKV[0][0]; /* 16 * 40 = 640 float4s */
        for (uint kc = 0u; kc < nk; kc += 16u) {
            uint nkc = min(nk - kc, 16u);
            uint jv  = base_t + ((j0 + kc + ly < T) ? (j0 + kc + ly) : (T - 1u));
            for (uint d4 = lx; d4 < nd4; d4 += 8u)
                sV16[ly * 40u + d4] = *(device const float4 *)(V + (ulong)jv * p.S_in + ho + d4 * 4u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0u; k < nkc; k++) {
                float w = sS[ly][kc + k];
                if (lx < nd4)       o0 = fma(w, sV16[k * 40u + lx      ], o0);
                if (lx +  8u < nd4) o1 = fma(w, sV16[k * 40u + lx +  8u], o1);
                if (lx + 16u < nd4) o2 = fma(w, sV16[k * 40u + lx + 16u], o2);
                if (lx + 24u < nd4) o3 = fma(w, sV16[k * 40u + lx + 24u], o3);
                if (lx + 32u < nd4) o4 = fma(w, sV16[k * 40u + lx + 32u], o4);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        l_run = l_run * alpha + lt;
        m_run = mn;
    }

    if (i0 + ly < T) {
        float inv = 1.0f / l_run;
        ulong row = base_t + i0 + ly;
        store_attn_blk4(o0, inv, row, p.D, ho, 0u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk >  32u) store_attn_blk4(o1, inv, row, p.D, ho, 1u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk >  64u) store_attn_blk4(o2, inv, row, p.D, ho, 2u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk >  96u) store_attn_blk4(o3, inv, row, p.D, ho, 3u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 128u) store_attn_blk4(o4, inv, row, p.D, ho, 4u, lx, p.dk, p.out_bf, OutF, OutBF);
    } else if (i0 + ly < p.T_stride) {
        zero_attn_row(base_t + i0 + ly, p.D, ho, p.dk, lx, p.out_bf, OutF, OutBF);
    }
}

/* =========================================================================
 * Direct device-bfloat NAX FlashAttention (Apple10/11 Neural Accelerators)
 * Reads Q/K/V directly from device bfloat tensors via mpp::tensor_ops::matmul2d
 * (zero sQ/sK/sV threadgroup copies; ~6 KB TG mem -> high wave occupancy;
 * 5.6x faster than scalar FP32 on Cohere 2B on M5 Ultra).
 * ========================================================================= */

template <int BQ, int BK, int DK, int NSG>
inline void nax_flash_dev_impl(
    device bfloat     *Q_base,
    device bfloat     *K_base,
    device bfloat     *V_base,
    device bfloat     *OutBF,
    uint               T,
    uint               T_stride,
    uint               D,
    uint               S_in,
    float              scale,
    uint               h,
    uint               i0,
    uint               bi,
    uint               tid,
    threadgroup float  *sS,
    threadgroup bfloat *sP,
    threadgroup float  *sM,
    threadgroup float  *sL,
    threadgroup float  *sAlpha)
{
    const uint base_t = bi * T_stride;
    const uint ho     = h * (uint)DK;
    const uint nthr   = (uint)(NSG * 32);

    if (i0 >= T) {
        uint rows = (i0 < T_stride) ? min((uint)BQ, T_stride - i0) : 0u;
        uint tot  = rows * (uint)DK;
        for (uint idx = tid; idx < tot; idx += nthr) {
            uint r = idx / (uint)DK, c = idx - r * (uint)DK;
            OutBF[(ulong)(base_t + i0 + r) * (ulong)D + (ulong)(ho + c)] = (bfloat)0.0f;
        }
        return;
    }

    if (tid < (uint)BQ) { sM[tid] = -3.402823466e38f; sL[tid] = 0.0f; }

    const ulong chunk_off = (ulong)base_t * (ulong)S_in;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        Q_base + chunk_off, dextents<int32_t, 2>((int)S_in, (int)T));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        K_base + chunk_off, dextents<int32_t, 2>((int)S_in, (int)T));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        V_base + chunk_off, dextents<int32_t, 2>((int)S_in, (int)T));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, BK, BQ>, tensor_inline>(
        sP, extents<int32_t, BK, BQ>());
    auto tS = tensor<threadgroup float, extents<int32_t, BK, BQ>, tensor_inline>(
        sS, extents<int32_t, BK, BQ>());

    constexpr auto qk_desc = matmul2d_descriptor(
        BQ, BK, DK, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<NSG>> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(
        BQ, DK, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<NSG>> pv_op;

    auto o_acc = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) o_acc[i] = 0.0f;

    const uint sg = tid >> 5u, lane = tid & 31u;
    const bool full_q = (i0 + (uint)BQ <= T);

    for (uint j0 = 0u; j0 < T; j0 += (uint)BK) {
        const uint nk = min(T - j0, (uint)BK);
        auto s_acc = qk_op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        if (full_q && j0 + (uint)BK <= T) {
            auto sQ = tQ.template slice<DK, BQ>((int)ho, (int)i0);
            auto sK = tK.template slice<DK, BK>((int)ho, (int)j0);
            qk_op.run(sQ, sK, s_acc);
        } else {
            auto sQ = tQ.slice((int)ho, (int)i0);
            auto sK = tK.slice((int)ho, (int)j0);
            qk_op.run(sQ, sK, s_acc);
        }
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < (uint)BQ; r += (uint)NSG) {
            float sc = (lane < nk) ? (sS[r * (uint)BK + lane] * scale) : -3.402823466e38f;
            float mt = simd_max(sc);
            float mp = sM[r];
            float mn = fmax(mp, mt);
            float al = (j0 > 0u) ? mtl_expf(mp - mn) : 0.0f;
            float ex = (lane < nk) ? mtl_expf(sc - mn) : 0.0f;
            float lt = simd_sum(ex);
            sP[r * (uint)BK + lane] = (bfloat)ex;
            if (lane == 0u) { sM[r] = mn; sL[r] = sL[r] * al + lt; sAlpha[r] = al; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (j0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
                if (o_acc.is_valid_element(i)) {
                    auto ix = o_acc.get_multidimensional_index(i);
                    o_acc[i] *= sAlpha[(uint)ix[1]];
                }
            }
        }

        if (j0 + (uint)BK <= T) {
            auto sV = tV.template slice<DK, BK>((int)ho, (int)j0);
            pv_op.run(tP, sV, o_acc);
        } else {
            auto sV = tV.slice((int)ho, (int)j0);
            pv_op.run(tP, sV, o_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto ix  = o_acc.get_multidimensional_index(i);
            uint col = (uint)ix[0], row = (uint)ix[1];
            uint gr  = i0 + row;
            if (gr < T) {
                float inv = 1.0f / sL[row];
                OutBF[(ulong)(base_t + gr) * (ulong)D + (ulong)(ho + col)] = (bfloat)(o_acc[i] * inv);
            } else if (gr < T_stride) {
                OutBF[(ulong)(base_t + gr) * (ulong)D + (ulong)(ho + col)] = (bfloat)0.0f;
            }
        }
    }
}

/* Cohere NAX FlashAttention: Grid (H, (T_stride + 31) / 32, B), TG (64, 1, 1). */
kernel void cohere_attn_nax_dk96(
    device bfloat          *Q     [[buffer(0)]],
    device bfloat          *K     [[buffer(1)]],
    device bfloat          *V     [[buffer(2)]],
    device bfloat          *OutBF [[buffer(3)]],
    device const uint      *Lens  [[buffer(4)]],
    constant CohereAttnArgs &p    [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float  sS[32 * 32];
    threadgroup bfloat sP[32 * 32];
    threadgroup float  sM[32], sL[32], sA[32];
    nax_flash_dev_impl<32, 32, 96, 2>(Q, K, V, OutBF, Lens[tgid.z], p.T_stride, p.D, p.S_in,
                                      p.scale, tgid.x, tgid.y * 32u, tgid.z, tid, sS, sP, sM, sL, sA);
}

kernel void cohere_attn_nax_dk128(
    device bfloat          *Q     [[buffer(0)]],
    device bfloat          *K     [[buffer(1)]],
    device bfloat          *V     [[buffer(2)]],
    device bfloat          *OutBF [[buffer(3)]],
    device const uint      *Lens  [[buffer(4)]],
    constant CohereAttnArgs &p    [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float  sS[32 * 32];
    threadgroup bfloat sP[32 * 32];
    threadgroup float  sM[32], sL[32], sA[32];
    nax_flash_dev_impl<32, 32, 128, 2>(Q, K, V, OutBF, Lens[tgid.z], p.T_stride, p.D, p.S_in,
                                       p.scale, tgid.x, tgid.y * 32u, tgid.z, tid, sS, sP, sM, sL, sA);
}

/* Cohere 2B (dk=160): splits PV output into power-of-2 tiles (128 + 32)
 * because Apple9 Metal 4 lowers N=160 non-power-of-2 matmul2d incorrectly. */
kernel void cohere_attn_nax_dk160(
    device bfloat          *Q_base [[buffer(0)]],
    device bfloat          *K_base [[buffer(1)]],
    device bfloat          *V_base [[buffer(2)]],
    device bfloat          *OutBF  [[buffer(3)]],
    device const uint      *Lens   [[buffer(4)]],
    constant CohereAttnArgs &p     [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float  sS[32 * 32];
    threadgroup bfloat sP[32 * 32];
    threadgroup float  sM[32], sL[32], sAlpha[32];

    const uint h      = tgid.x;
    const uint i0     = tgid.y * 32u;
    const uint bi     = tgid.z;
    const uint T      = Lens[bi];
    const uint base_t = bi * p.T_stride;
    const uint ho     = h * 160u;

    if (i0 >= T) {
        uint rows = (i0 < p.T_stride) ? min(32u, p.T_stride - i0) : 0u;
        uint tot  = rows * 160u;
        for (uint idx = tid; idx < tot; idx += 64u) {
            uint r = idx / 160u, c = idx - r * 160u;
            OutBF[(ulong)(base_t + i0 + r) * (ulong)p.D + (ulong)(ho + c)] = (bfloat)0.0f;
        }
        return;
    }

    if (tid < 32u) { sM[tid] = -3.402823466e38f; sL[tid] = 0.0f; }

    const ulong chunk_off = (ulong)base_t * (ulong)p.S_in;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Q_base + chunk_off, dextents<int32_t, 2>((int)p.S_in, (int)T));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(K_base + chunk_off, dextents<int32_t, 2>((int)p.S_in, (int)T));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(V_base + chunk_off, dextents<int32_t, 2>((int)p.S_in, (int)T));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tS = tensor<threadgroup float,  extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());

    constexpr auto qk0_desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    constexpr auto qk1_desc = matmul2d_descriptor(32, 32,  32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<qk0_desc, execution_simdgroups<2>> qk0_op;
    matmul2d<qk1_desc, execution_simdgroups<2>> qk1_op;

    constexpr auto pv0_desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto pv1_desc = matmul2d_descriptor(32,  32, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv0_desc, execution_simdgroups<2>> pv0_op;
    matmul2d<pv1_desc, execution_simdgroups<2>> pv1_op;

    auto o0_acc = pv0_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    auto o1_acc = pv1_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0_acc.get_capacity(); ++i) o0_acc[i] = 0.0f;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o1_acc.get_capacity(); ++i) o1_acc[i] = 0.0f;

    const uint sg = tid >> 5u, lane = tid & 31u;
    const bool full_q = (i0 + 32u <= T);

    for (uint j0 = 0u; j0 < T; j0 += 32u) {
        const uint nk = min(T - j0, 32u);
        auto s_acc = qk0_op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        if (full_q && j0 + 32u <= T) {
            auto sQ0 = tQ.template slice<128, 32>((int)ho, (int)i0);
            auto sK0 = tK.template slice<128, 32>((int)ho, (int)j0);
            auto sQ1 = tQ.template slice< 32, 32>((int)(ho + 128u), (int)i0);
            auto sK1 = tK.template slice< 32, 32>((int)(ho + 128u), (int)j0);
            qk0_op.run(sQ0, sK0, s_acc);
            qk1_op.run(sQ1, sK1, s_acc);
        } else {
            auto sQ0 = tQ.slice((int)ho, (int)i0);
            auto sK0 = tK.slice((int)ho, (int)j0);
            auto sQ1 = tQ.slice((int)(ho + 128u), (int)i0);
            auto sK1 = tK.slice((int)(ho + 128u), (int)j0);
            qk0_op.run(sQ0, sK0, s_acc);
            qk1_op.run(sQ1, sK1, s_acc);
        }
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < 32u; r += 2u) {
            float sc = (lane < nk) ? (sS[r * 32u + lane] * p.scale) : -3.402823466e38f;
            float mt = simd_max(sc);
            float mp = sM[r];
            float mn = fmax(mp, mt);
            float al = (j0 > 0u) ? mtl_expf(mp - mn) : 0.0f;
            float ex = (lane < nk) ? mtl_expf(sc - mn) : 0.0f;
            float lt = simd_sum(ex);
            sP[r * 32u + lane] = (bfloat)ex;
            if (lane == 0u) { sM[r] = mn; sL[r] = sL[r] * al + lt; sAlpha[r] = al; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (j0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o0_acc.get_capacity(); ++i) {
                if (o0_acc.is_valid_element(i)) {
                    auto ix = o0_acc.get_multidimensional_index(i);
                    o0_acc[i] *= sAlpha[(uint)ix[1]];
                }
            }
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o1_acc.get_capacity(); ++i) {
                if (o1_acc.is_valid_element(i)) {
                    auto ix = o1_acc.get_multidimensional_index(i);
                    o1_acc[i] *= sAlpha[(uint)ix[1]];
                }
            }
        }

        if (j0 + 32u <= T) {
            auto sV0 = tV.template slice<128, 32>((int)ho, (int)j0);
            auto sV1 = tV.template slice< 32, 32>((int)(ho + 128u), (int)j0);
            pv0_op.run(tP, sV0, o0_acc);
            pv1_op.run(tP, sV1, o1_acc);
        } else {
            auto sV0 = tV.slice((int)ho, (int)j0);
            auto sV1 = tV.slice((int)(ho + 128u), (int)j0);
            pv0_op.run(tP, sV0, o0_acc);
            pv1_op.run(tP, sV1, o1_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o0_acc.get_capacity(); ++i) {
        if (o0_acc.is_valid_element(i)) {
            auto ix  = o0_acc.get_multidimensional_index(i);
            uint col = (uint)ix[0], row = (uint)ix[1];
            uint gr  = i0 + row;
            if (gr < T) {
                OutBF[(ulong)(base_t + gr) * (ulong)p.D + (ulong)(ho + col)] = (bfloat)(o0_acc[i] / sL[row]);
            } else if (gr < p.T_stride) {
                OutBF[(ulong)(base_t + gr) * (ulong)p.D + (ulong)(ho + col)] = (bfloat)0.0f;
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o1_acc.get_capacity(); ++i) {
        if (o1_acc.is_valid_element(i)) {
            auto ix  = o1_acc.get_multidimensional_index(i);
            uint col = (uint)ix[0], row = (uint)ix[1];
            uint gr  = i0 + row;
            if (gr < T) {
                OutBF[(ulong)(base_t + gr) * (ulong)p.D + (ulong)(ho + 128u + col)] = (bfloat)(o1_acc[i] / sL[row]);
            } else if (gr < p.T_stride) {
                OutBF[(ulong)(base_t + gr) * (ulong)p.D + (ulong)(ho + 128u + col)] = (bfloat)0.0f;
            }
        }
    }
}

/* Nemotron-3 Diarization NAX FlashAttention (dk=64): Grid (H, (T + 31) / 32, 1), TG (128, 1, 1). */
kernel void rope_attn_nax_dk64(
    device bfloat         *Q     [[buffer(0)]],
    device bfloat         *K     [[buffer(1)]],
    device bfloat         *V     [[buffer(2)]],
    device bfloat         *OutBF [[buffer(3)]],
    constant RopeAttnArgs &p     [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float  sS[32 * 32];
    threadgroup bfloat sP[32 * 32];
    threadgroup float  sM[32], sL[32], sA[32];
    nax_flash_dev_impl<32, 32, 64, 4>(Q, K, V, OutBF, p.T, p.T, p.D, p.S_in,
                                      p.scale, tgid.x, tgid.y * 32u, 0u, tid, sS, sP, sM, sL, sA);
}

/* Parakeet Transformer-XL Relative NAX FlashAttention (dk=128):
 * Computes (Q+bu)@K^T + Toeplitz((Q+bv)@P^T) + online softmax + P@V via NAX matmul2d.
 * Caller pads T_stride to a multiple of 32 and allocates P with >= 2*T_stride + 31 rows
 * so every relative slice P[p_base .. p_base+63] is 100% in-bounds.
 * Grid: (H, (T_stride + 31) / 32, B), TG: (128, 1, 1). TG mem: 31,104 B (< 32 KB). */
kernel void rel_attn_nax_dk128(
    device bfloat        *Q_base [[buffer(0)]],
    device bfloat        *K_base [[buffer(1)]],
    device bfloat        *V_base [[buffer(2)]],
    device bfloat        *P_base [[buffer(3)]],
    device const float   *Params [[buffer(4)]],
    device bfloat        *OutBF  [[buffer(5)]],
    device const uint    *Lens   [[buffer(6)]],
    constant RelAttnArgs &p      [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup bfloat sQu[32 * 128];  /* 8,192 B */
    threadgroup bfloat sQv[32 * 128];  /* 8,192 B */
    threadgroup float  sS[32 * 32];    /* 4,096 B */
    threadgroup float  sPos0[32 * 32]; /* 4,096 B */
    threadgroup float  sPos1[32 * 32]; /* 4,096 B */
    threadgroup bfloat sP[32 * 32];    /* 2,048 B */
    threadgroup float  sM[32], sL[32], sAlpha[32]; /* 384 B -> total 31,104 B */

    const uint h      = tgid.x;
    const uint i0     = tgid.y * 32u;
    const uint bi     = tgid.z;
    const uint T      = Lens[bi];
    const uint base_t = bi * p.T_stride;
    const uint ho     = h * 128u;

    if (i0 >= T) {
        uint rows = (i0 < p.T_stride) ? min(32u, p.T_stride - i0) : 0u;
        uint tot  = rows * 128u;
        for (uint idx = tid; idx < tot; idx += 128u) {
            uint r = idx >> 7u, c = idx & 127u;
            OutBF[(ulong)(base_t + i0 + r) * (ulong)p.D + (ulong)(ho + c)] = (bfloat)0.0f;
        }
        return;
    }

    /* Pre-add bias_u and bias_v into sQu / sQv (128 threads x 8 float4s = 1024 float4s = 32*128) */
    for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
        uint r  = idx >> 5u;
        uint d4 = idx & 31u;
        uint qi = base_t + min(i0 + r, T - 1u);
        uint d  = d4 * 4u;
        float4 qv = float4(*(device const bfloat4 *)(Q_base + (ulong)qi * (ulong)p.S_in + ho + d));
        float4 bu = *(device const float4 *)(Params + p.bu_off + ho + d);
        float4 bv = *(device const float4 *)(Params + p.bv_off + ho + d);
        *(threadgroup bfloat4 *)(sQu + r * 128u + d) = bfloat4(qv + bu);
        *(threadgroup bfloat4 *)(sQv + r * 128u + d) = bfloat4(qv + bv);
    }
    if (tid < 32u) { sM[tid] = -3.402823466e38f; sL[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const ulong chunk_off = (ulong)base_t * (ulong)p.S_in;
    const int   Rpos_buf  = (int)(2u * p.T_stride + 31u);
    auto tQu   = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sQu, extents<int32_t, 128, 32>());
    auto tQv   = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(sQv, extents<int32_t, 128, 32>());
    auto tK    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(K_base + chunk_off, dextents<int32_t, 2>((int)p.S_in, (int)T));
    auto tV    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(V_base + chunk_off, dextents<int32_t, 2>((int)p.S_in, (int)T));
    auto tPos  = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(P_base, dextents<int32_t, 2>((int)p.D, Rpos_buf));
    auto tP    = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tS    = tensor<threadgroup float,  extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());
    auto tPos0 = tensor<threadgroup float,  extents<int32_t, 32, 32>, tensor_inline>(sPos0, extents<int32_t, 32, 32>());
    auto tPos1 = tensor<threadgroup float,  extents<int32_t, 32, 32>, tensor_inline>(sPos1, extents<int32_t, 32, 32>());

    constexpr auto qk_desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    auto o_acc = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) o_acc[i] = 0.0f;

    const uint sg = tid >> 5u, lane = tid & 31u;

    for (uint j0 = 0u; j0 < T; j0 += 32u) {
        const uint nk     = min(T - j0, 32u);
        const int  p_base = (int)p.T_stride - 1 - (int)(i0 + 31u) + (int)j0;

        auto s_acc = qk_op.template get_destination_cooperative_tensor<decltype(tQu), decltype(tK), float>();
        if (j0 + 32u <= T) {
            auto sK = tK.template slice<128, 32>((int)ho, (int)j0);
            qk_op.run(tQu, sK, s_acc);
        } else {
            auto sK = tK.slice((int)ho, (int)j0);
            qk_op.run(tQu, sK, s_acc);
        }
        s_acc.store(tS);

        /* Relative position scores (Q+bv) @ P[p_base .. p_base+63]^T in two 32x32 NAX tiles */
        auto p0_acc = qk_op.template get_destination_cooperative_tensor<decltype(tQv), decltype(tPos), float>();
        auto p1_acc = qk_op.template get_destination_cooperative_tensor<decltype(tQv), decltype(tPos), float>();
        auto sP0 = tPos.template slice<128, 32>((int)ho, p_base);
        auto sP1 = tPos.template slice<128, 32>((int)ho, p_base + 32);
        qk_op.run(tQv, sP0, p0_acc);
        qk_op.run(tQv, sP1, p1_acc);
        p0_acc.store(tPos0);
        p1_acc.store(tPos1);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < 32u; r += 4u) {
            uint u = (31u - r) + lane;
            float rel = (u < 32u) ? sPos0[r * 32u + u] : sPos1[r * 32u + (u - 32u)];
            float sc  = (lane < nk) ? ((sS[r * 32u + lane] + rel) * p.scale) : -3.402823466e38f;
            float mt  = simd_max(sc);
            float mp  = sM[r];
            float mn  = fmax(mp, mt);
            float al  = (j0 > 0u) ? mtl_expf(mp - mn) : 0.0f;
            float ex  = (lane < nk) ? mtl_expf(sc - mn) : 0.0f;
            float lt  = simd_sum(ex);
            sP[r * 32u + lane] = (bfloat)ex;
            if (lane == 0u) { sM[r] = mn; sL[r] = sL[r] * al + lt; sAlpha[r] = al; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (j0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
                if (o_acc.is_valid_element(i)) {
                    auto ix = o_acc.get_multidimensional_index(i);
                    o_acc[i] *= sAlpha[(uint)ix[1]];
                }
            }
        }

        if (j0 + 32u <= T) {
            auto sV = tV.template slice<128, 32>((int)ho, (int)j0);
            pv_op.run(tP, sV, o_acc);
        } else {
            auto sV = tV.slice((int)ho, (int)j0);
            pv_op.run(tP, sV, o_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto ix  = o_acc.get_multidimensional_index(i);
            uint col = (uint)ix[0], row = (uint)ix[1];
            uint gr  = i0 + row;
            if (gr < T) {
                float inv = 1.0f / sL[row];
                OutBF[(ulong)(base_t + gr) * (ulong)p.D + (ulong)(ho + col)] = (bfloat)(o_acc[i] * inv);
            } else if (gr < p.T_stride) {
                OutBF[(ulong)(base_t + gr) * (ulong)p.D + (ulong)(ho + col)] = (bfloat)0.0f;
            }
        }
    }
}
