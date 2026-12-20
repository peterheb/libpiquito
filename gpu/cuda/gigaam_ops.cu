/* GigaAM Multilingual v2 Zapformer CUDA kernels (sm_80+, PTX 7.0):
 *   ga_fe_conv    : Causal 3x3 conv1, strided 3x3 conv2/conv3, causal 3x3 dwconv
 *   ga_rope_table : Exact cu_sincosf RoPE table per stack
 *   ga_qkv_rope   : Interleaved-pair RoPE on Q/K (stride 2*D) + V * sigmoid(gate_in) (stride 3*D)
 *   ga_attn       : Batched FlashAttention (BQ=32 x BK=32, dk <= 128, specialized dk=64)
 *                   with fused * sigmoid(gate_out) and optional PK_Q8 epilogue
 *   ga_conv       : Batched global-mean + 1D dwconv (odd K <= 17) + gate + SwishR + PK_Q8
 *   ga_post       : Multi-mode stack init, layer 0.25 blend + RMSNorm + FiLM + bypass + lres + PK_Q8,
 *                   output scalar RmsNorm + PK_Q8, and tail-frame zeroing
 *
 * Included into the single sm_80 translation unit after enc_ops.cu and enc_attn.cu
 * (reusing cu_defs.cuh, block_sum_256, f4_t helpers, lane8_max/sum, zero_row_head).
 */
#include "cu_defs.cuh"

/* ----------------------------------------------------------- ga_fe_conv --- */
/* mode 0: causal 3x3 conv1 (Cin=1 -> Cout, pad_t=(2,0), pad_f=(1,1), stride=(1,1), +bias, SwishR)
 * mode 1: strided 3x3 conv2/conv3 (Cin -> Cout, pad_t=(1,1), pad_f=(0,0), stride=(2,2), +bias, SwishR)
 *         weights unpaneled flat [Cout][3][3][Cin] in Params[w_off..]
 * mode 2: causal 3x3 dwconv (Cin=Cout=C, pad_t=(2,0), pad_f=(1,1), stride=(1,1), +bias, linear)
 * Grid: ((Cout + 63) / 64, Fo, (To + 3) / 4), Block: (64, 1, 1). */
extern "C" __global__ void ga_fe_conv(
    const float *In, const float *Params, float *Out,
    u32 Ti, u32 Fi, u32 To, u32 Fo, u32 Cin, u32 Cout,
    u32 w_off, u32 b_off, u32 mode)
{
    u32 c = cta_x() * 64u + tid_x();
    u32 f = cta_y();
    u32 t = cta_z() * 4u;
    if (c >= Cout || f >= Fo || t >= To) return;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (mode == 1u) {
        u32 wbase = w_off + c * 9u * Cin;
        for (u32 dt = 0u; dt < 3u; dt++) {
            for (u32 df = 0u; df < 3u; df++) {
                u32 fi = 2u * f + df;
                u32 wf = wbase + (dt * 3u + df) * Cin;
                for (u32 ci = 0u; ci < Cin; ci++) {
                    float w = Params[wf + ci];
                    #pragma unroll
                    for (u32 u = 0u; u < 4u; u++) {
                        i32 ti = (i32)(2u * (t + u)) + (i32)dt - 1;
                        if (ti >= 0 && (u32)ti < Ti)
                            acc[u] = fma_rn(w, In[((u32)ti * Fi + fi) * Cin + ci], acc[u]);
                    }
                }
            }
        }
    } else {
        bool dw = (mode == 2u);
        u32 cin = dw ? Cout : 1u;
        u32 lane = dw ? c : 0u;
        u32 wbase = w_off + c * 9u;
        for (u32 dt = 0u; dt < 3u; dt++) {
            for (u32 df = 0u; df < 3u; df++) {
                i32 fi = (i32)f + (i32)df - 1;
                if (fi < 0 || (u32)fi >= Fi) continue;
                float w = Params[wbase + dt * 3u + df];
                #pragma unroll
                for (u32 u = 0u; u < 4u; u++) {
                    i32 ti = (i32)(t + u) + (i32)dt - 2;
                    if (ti >= 0 && (u32)ti < Ti)
                        acc[u] = fma_rn(w, In[((u32)ti * Fi + (u32)fi) * cin + lane], acc[u]);
                }
            }
        }
    }

    float bias = Params[b_off + c];
    #pragma unroll
    for (u32 u = 0u; u < 4u; u++) {
        if (t + u >= To) continue;
        float v = add_rn(acc[u], bias);
        if (mode != 2u) v = cu_swish_r(v);
        Out[((t + u) * Fo + f) * Cout + c] = v;
    }
}

/* -------------------------------------------------------- ga_rope_table --- */
/* Precompute RoPE cos/sin table for positions 0..T-1 using exact cu_sincosf.
 * Grid: ((T * hd + 255) / 256, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void ga_rope_table(
    const float *Params, float *CosR, float *SinR,
    u32 T, u32 hd, u32 rope_off)
{
    u32 idx = cta_x() * 256u + tid_x();
    if (idx >= T * hd) return;
    u32 t = idx / hd;
    u32 d = idx - t * hd;
    float s, c;
    cu_sincosf(mul_rn((float)t, Params[rope_off + d]), &s, &c);
    CosR[idx] = c;
    SinR[idx] = s;
}

/* --------------------------------------------------------- ga_qkv_rope --- */
/* In-place interleaved-pair RoPE on Q/K (QK[B][T_stride][2*D]) and
 * V *= sigmoid(gate_in) in VG[B][T_stride][3*D] (supports even dk <= 128).
 * Grid: (H, (T_stride + 3) / 4, B), Block: (256, 1, 1) (64 pairs x 4 frames). */
extern "C" __global__ void ga_qkv_rope(
    float *QK, float *VG, const float *CosR, const float *SinR,
    u32 T_stride, u32 D, u32 H, u32 dk, const u32 *Lens)
{
    u32 tid = tid_x();
    u32 d   = tid & 63u;          /* pair index 0..63 (dk <= 128) */
    u32 ft  = tid >> 6u;          /* frame offset 0..3 */
    u32 h   = cta_x();
    u32 t   = cta_y() * 4u + ft;
    u32 bi  = cta_z();
    u32 hd  = dk >> 1u;
    if (h >= H || t >= T_stride || d >= hd) return;

    u32 T   = Lens[bi];
    u32 row = bi * T_stride + t;
    u32 ho  = h * dk + 2u * d;
    u32 qo  = row * (2u * D) + ho;
    u32 ko  = qo + D;
    u32 vo  = row * (3u * D) + ho;

    if (t >= T) {
        QK[qo] = 0.0f; QK[qo + 1u] = 0.0f;
        QK[ko] = 0.0f; QK[ko + 1u] = 0.0f;
        VG[vo] = 0.0f; VG[vo + 1u] = 0.0f;
        return;
    }

    float c = CosR[t * hd + d];
    float s = SinR[t * hd + d];

    float q0 = QK[qo], q1 = QK[qo + 1u];
    QK[qo]      = sub_rn(mul_rn(q0, c), mul_rn(q1, s));
    QK[qo + 1u] = add_rn(mul_rn(q0, s), mul_rn(q1, c));

    float k0 = QK[ko], k1 = QK[ko + 1u];
    QK[ko]      = sub_rn(mul_rn(k0, c), mul_rn(k1, s));
    QK[ko + 1u] = add_rn(mul_rn(k0, s), mul_rn(k1, c));

    float v0 = VG[vo],      gi0 = VG[vo + D];
    float v1 = VG[vo + 1u], gi1 = VG[vo + D + 1u];
    VG[vo]      = mul_rn(v0, cu_sigmoidf(gi0));
    VG[vo + 1u] = mul_rn(v1, cu_sigmoidf(gi1));
}

/* ------------------------------------------------------------- ga_attn --- */
/* Batched Zapformer gated FlashAttention (BQ=32 x BK=32, dk <= 128, B <= 4).
 * Reads Q from QK (stride 2*D), K from QK + D (stride 2*D), V from VG (stride 3*D),
 * and gate_out from VG + 2*D (stride 3*D). Multiplies output by sigmoid(gate_out)
 * and optionally fuses PK_Q8 (qb=32) quantization into (Au, Ad) when Au != NULL.
 * Grid: (H, (T_stride + 31) / 32, B), Block: (128, 1, 1). */
static __device__ inline void ga_store_blk4(
    f4_t v, float inv, const float *GO, u32 row, u32 D, u32 ho, u32 b, u32 lx, u32 dk,
    bool valid_row, bool in_stride,
    float *Out, u32 *Au, float *Ad)
{
    f4_t sv = f4_zero();
    if (valid_row) {
        sv = f4_mul(v, inv);
        if (b * 32u + lx * 4u < dk) {
            f4_t go = *(const f4_t *)(GO + row * (3u * D) + ho + b * 32u + lx * 4u);
            sv.x = mul_rn(sv.x, cu_sigmoidf(go.x));
            sv.y = mul_rn(sv.y, cu_sigmoidf(go.y));
            sv.z = mul_rn(sv.z, cu_sigmoidf(go.z));
            sv.w = mul_rn(sv.w, cu_sigmoidf(go.w));
        }
    }
    if (Au) {
        u32 u = 0u;
        float d = 0.0f;
        cu_quant8_group(sv.x, sv.y, sv.z, sv.w, lx, &u, &d, in_stride);
        if (in_stride) {
            Au[row * (D >> 2u) + (ho >> 2u) + b * 8u + lx] = valid_row ? u : 0u;
            if (lx == 0u) Ad[row * (D >> 5u) + (ho >> 5u) + b] = valid_row ? d : 0.0f;
        }
    } else if (in_stride && b * 32u + lx * 4u < dk) {
        *(f4_t *)(Out + row * D + ho + b * 32u + lx * 4u) = sv;
    }
}

extern "C" __global__ void ga_attn(
    const float *QK, const float *VG,
    float *Out, u32 *Au, float *Ad,
    u32 T_stride, u32 D, u32 H, u32 dk, float scale,
    const u32 *Lens)
{
    __shared__ f4_t sQ[32][33];   /* 16,896 B (hoisted Q, dk <= 128) */
    __shared__ union {
        f4_t sK[32][9];           /*  4,608 B */
        struct {
            float sS[32][36];     /*  4,608 B */
            f4_t  sV[16][33];     /*  8,448 B */
        } sv;
    } sm;                         /* Total smem: 29,952 B */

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
    u32 S_qk = 2u * D;
    u32 S_vg = 3u * D;
    const float *Q  = QK;
    const float *K  = QK + D;
    const float *V  = VG;
    const float *GO = VG + 2u * D;

    if (i0 >= T) {
        if (i0 + ly < T_stride)
            zero_row_head(base_t + i0 + ly, D, ho, dk, lx, Out, Au, Ad);
        if (i0 + ly + 16u < T_stride)
            zero_row_head(base_t + i0 + ly + 16u, D, ho, dk, lx, Out, Au, Ad);
        return;
    }

    u32 qi0 = base_t + ((i0 + ly < T) ? (i0 + ly) : (T - 1u));
    u32 qi1 = base_t + ((i0 + ly + 16u < T) ? (i0 + ly + 16u) : (T - 1u));
    for (u32 d4 = lx; d4 < nd4; d4 += 8u) {
        sQ[ly      ][d4] = *(const f4_t *)(Q + qi0 * S_qk + ho + d4 * 4u);
        sQ[ly + 16u][d4] = *(const f4_t *)(Q + qi1 * S_qk + ho + d4 * 4u);
    }
    sync_threads();

    float m_run0 = -3.402823466e38f, l_run0 = 0.0f;
    float m_run1 = -3.402823466e38f, l_run1 = 0.0f;
    f4_t o00 = f4_zero(), o01 = f4_zero(), o02 = f4_zero(), o03 = f4_zero();
    f4_t o10 = f4_zero(), o11 = f4_zero(), o12 = f4_zero(), o13 = f4_zero();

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
                sm.sK[ly      ][lx] = *(const f4_t *)(K + jj0 * S_qk + d_off);
                sm.sK[ly + 16u][lx] = *(const f4_t *)(K + jj1 * S_qk + d_off);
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

        o00 = f4_mul(o00, a0); o01 = f4_mul(o01, a0); o02 = f4_mul(o02, a0); o03 = f4_mul(o03, a0);
        o10 = f4_mul(o10, a1); o11 = f4_mul(o11, a1); o12 = f4_mul(o12, a1); o13 = f4_mul(o13, a1);

        for (u32 kc = 0u; kc < nk; kc += 16u) {
            u32 nkc = (nk - kc < 16u) ? (nk - kc) : 16u;
            u32 jv  = base_t + ((j0 + kc + ly < T) ? (j0 + kc + ly) : (T - 1u));
            for (u32 d4 = lx; d4 < nd4; d4 += 8u)
                sm.sv.sV[ly][d4] = *(const f4_t *)(V + jv * S_vg + ho + d4 * 4u);
            sync_threads();

            if (dk == 64u) {
                for (u32 k = 0u; k < nkc; k++) {
                    float w0 = sm.sv.sS[ly      ][kc + k];
                    float w1 = sm.sv.sS[ly + 16u][kc + k];
                    f4_t vv0 = sm.sv.sV[k][lx      ];
                    f4_t vv1 = sm.sv.sV[k][lx +  8u];
                    o00 = f4_fma(w0, vv0, o00); o10 = f4_fma(w1, vv0, o10);
                    o01 = f4_fma(w0, vv1, o01); o11 = f4_fma(w1, vv1, o11);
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

    {
        bool vr0 = (i0 + ly < T), is0 = (i0 + ly < T_stride);
        float inv0 = vr0 ? div_rn(1.0f, l_run0) : 0.0f;
        u32 row0 = base_t + i0 + ly;
        ga_store_blk4(o00, inv0, GO, row0, D, ho, 0u, lx, dk, vr0, is0, Out, Au, Ad);
        if (dk > 32u) ga_store_blk4(o01, inv0, GO, row0, D, ho, 1u, lx, dk, vr0, is0, Out, Au, Ad);
        if (dk > 64u) ga_store_blk4(o02, inv0, GO, row0, D, ho, 2u, lx, dk, vr0, is0, Out, Au, Ad);
        if (dk > 96u) ga_store_blk4(o03, inv0, GO, row0, D, ho, 3u, lx, dk, vr0, is0, Out, Au, Ad);
    }
    {
        bool vr1 = (i0 + ly + 16u < T), is1 = (i0 + ly + 16u < T_stride);
        float inv1 = vr1 ? div_rn(1.0f, l_run1) : 0.0f;
        u32 row1 = base_t + i0 + ly + 16u;
        ga_store_blk4(o10, inv1, GO, row1, D, ho, 0u, lx, dk, vr1, is1, Out, Au, Ad);
        if (dk > 32u) ga_store_blk4(o11, inv1, GO, row1, D, ho, 1u, lx, dk, vr1, is1, Out, Au, Ad);
        if (dk > 64u) ga_store_blk4(o12, inv1, GO, row1, D, ho, 2u, lx, dk, vr1, is1, Out, Au, Ad);
        if (dk > 96u) ga_store_blk4(o13, inv1, GO, row1, D, ho, 3u, lx, dk, vr1, is1, Out, Au, Ad);
    }
}

/* ------------------------------------------------------------- ga_conv --- */
/* Batched GigaAM global-mean depthwise conv module:
 *   In[B][T_stride][2*D]: x_conv at [0..D), gate at [D..2*D).
 *   For each channel c and batch slot bi:
 *     wm = (sum_{t=0..Tv-1} x_conv[t, c] / Tv) * conv_wm[c]
 *     y[t, c] = SwishR((dwconv(x_conv, valid=Tv)[t, c] + db[c] + wm) * sigmoid(gate[t, c]))
 *   mode 0: FP32 OutF[B*T_stride][D]
 *   mode 1: fused PK_Q8 qb=32 (OutU, OutD)
 * Grid: (D / 32, B, 1), Block: (256, 1, 1) (32 ch x 8 time lanes). */
extern "C" __global__ void ga_conv(
    const float *In, const float *Params,
    float *OutF, u32 *OutU, float *OutD,
    u32 T_stride, u32 D, u32 K, u32 dw_off, u32 dwb_off, u32 wm_off, u32 mode,
    const u32 *Lens)
{
    __shared__ float s_sum[8][33];
    __shared__ float s_in[32][33];
    __shared__ float s_out[16][33];

    u32 tid = tid_x();
    u32 lx  = tid & 31u;          /* 0..31 channel within block */
    u32 ly  = tid >> 5u;          /* 0..7 */
    u32 blk = cta_x();
    u32 bi  = cta_y();
    u32 c   = blk * 32u + lx;
    u32 Tv  = Lens[bi];
    u32 base_t = bi * T_stride;
    u32 halfK  = K >> 1u;
    u32 n_in   = 16u + K - 1u;

    /* Pass 1: global mean over valid frames [0, Tv) */
    float psum = 0.0f;
    for (u32 t = ly; t < Tv; t += 8u)
        psum = add_rn(psum, In[(base_t + t) * (2u * D) + c]);
    s_sum[ly][lx] = psum;
    sync_threads();
    if (ly == 0u) {
        float tot = s_sum[0][lx];
        #pragma unroll
        for (u32 k = 1u; k < 8u; k++) tot = add_rn(tot, s_sum[k][lx]);
        float mean = Tv ? div_rn(tot, (float)Tv) : 0.0f;
        s_sum[0][lx] = mul_rn(mean, Params[wm_off + c]);
    }
    sync_threads();

    float wm    = s_sum[0][lx];
    float bias  = add_rn(Params[dwb_off + c], wm);
    u32   wbase = dw_off + c * K;
    u32   nb    = D >> 5u;
    u32   D4    = D >> 2u;

    /* Pass 2: tiled 1D dwconv + gate + SwishR + optional PK_Q8 */
    for (u32 t0 = 0u; t0 < T_stride; t0 += 16u) {
        for (u32 r = ly; r < n_in; r += 8u) {
            i32 tf = (i32)t0 + (i32)r - (i32)halfK;
            s_in[r][lx] = (tf >= 0 && (u32)tf < Tv)
                ? In[(base_t + (u32)tf) * (2u * D) + c]
                : 0.0f;
        }
        sync_threads();

        for (u32 f = ly; f < 16u; f += 8u) {
            u32 t = t0 + f;
            if (t < Tv) {
                float acc = 0.0f;
                for (u32 j = 0u; j < K; j++)
                    acc = fma_rn(Params[wbase + j], s_in[f + j][lx], acc);
                float gate = In[(base_t + t) * (2u * D) + D + c];
                float y = cu_swish_r(mul_rn(add_rn(acc, bias), cu_sigmoidf(gate)));
                if (mode == 0u) OutF[(base_t + t) * D + c] = y;
                else            s_out[f][lx] = y;
            } else if (t < T_stride) {
                if (mode == 0u) OutF[(base_t + t) * D + c] = 0.0f;
                else            s_out[f][lx] = 0.0f;
            }
        }
        if (mode == 0u) {
            sync_threads();
            continue;
        }
        sync_threads();

        if (tid < 128u) {
            u32 f     = tid >> 3u;
            u32 lane8 = tid & 7u;
            u32 t     = t0 + f;
            bool valid = t < T_stride;
            u32 gt    = base_t + t;
            u32 e     = lane8 * 4u;
            float v0 = valid ? s_out[f][e + 0u] : 0.0f;
            float v1 = valid ? s_out[f][e + 1u] : 0.0f;
            float v2 = valid ? s_out[f][e + 2u] : 0.0f;
            float v3 = valid ? s_out[f][e + 3u] : 0.0f;
            cu_quant8_group(v0, v1, v2, v3, lane8,
                            valid ? &OutU[gt * D4 + blk * 8u + lane8] : (u32 *)0,
                            valid ? &OutD[gt * nb + blk] : (float *)0,
                            valid);
        }
        sync_threads();
    }
}

/* ------------------------------------------------------------- ga_post --- */
/* Multi-mode Zapformer per-frame vector kernel:
 *   mode 0: Stack init: Bypass = p0 * X; nv = p1 * X; X = nv; Lres = nv; (+ PK_Q8 if q_out)
 *   mode 1: Layer post: v = Lres + 0.25*(X - Lres); v = RMSNorm(v, norm_off, p0=eps);
 *           if (film_off != 0xffffffff) v = v*(1 + gm) + be;
 *           X = Lres = v; Bypass += p1 * v; (+ PK_Q8 if q_out)
 *   mode 2: Output scalar RmsNorm: s = p0 / sqrt(mean(X^2) + p1); X *= s; (+ PK_Q8 if q_out)
 *   mode 3: Zero padded tail frames [Lens[bi] .. T_stride) in X (Grid: (T_stride, B, 1))
 * For modes 0..2: Grid: (T, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void ga_post(
    float *X, float *Bypass, float *Lres, const float *Params,
    u32 *OutU, float *OutD,
    u32 T, u32 D, u32 norm_off, u32 film_off,
    float p0, float p1, u32 mode, u32 q_out,
    const u32 *Lens)
{
    __shared__ float s_warp[8];

    u32 tid = tid_x();
    if (mode == 3u) {
        u32 t  = cta_x();
        u32 bi = cta_y();
        u32 Tv = Lens[bi];
        if (t < Tv || t >= T) return;
        u32 base = (bi * T + t) * D;
        for (u32 i = tid; i < D; i += 256u) X[base + i] = 0.0f;
        return;
    }

    u32 t = cta_x();
    if (t >= T) return;
    u32 base = t * D;
    u32 nb   = D >> 5u;
    u32 D4   = D >> 2u;

    if (mode == 0u) {
        for (u32 off = 0u; off < D; off += 1024u) {
            u32 e = off + tid * 4u;
            bool valid = e < D;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (valid) {
                float x0 = X[base + e + 0u], x1 = X[base + e + 1u];
                float x2 = X[base + e + 2u], x3 = X[base + e + 3u];
                Bypass[base + e + 0u] = mul_rn(p0, x0);
                Bypass[base + e + 1u] = mul_rn(p0, x1);
                Bypass[base + e + 2u] = mul_rn(p0, x2);
                Bypass[base + e + 3u] = mul_rn(p0, x3);
                v0 = mul_rn(p1, x0); v1 = mul_rn(p1, x1);
                v2 = mul_rn(p1, x2); v3 = mul_rn(p1, x3);
                X[base + e + 0u] = v0; Lres[base + e + 0u] = v0;
                X[base + e + 1u] = v1; Lres[base + e + 1u] = v1;
                X[base + e + 2u] = v2; Lres[base + e + 2u] = v2;
                X[base + e + 3u] = v3; Lres[base + e + 3u] = v3;
            }
            if (q_out) {
                u32 blk = e >> 5u, lane8 = tid & 7u;
                cu_quant8_group(v0, v1, v2, v3, lane8,
                                valid ? &OutU[t * D4 + (e >> 2u)] : (u32 *)0,
                                valid ? &OutD[t * nb + blk] : (float *)0,
                                valid);
            }
        }
        return;
    }

    if (mode == 2u) {
        float vsum = 0.0f;
        for (u32 i = tid; i < D; i += 256u) {
            float v = X[base + i];
            vsum = add_rn(vsum, mul_rn(v, v));
        }
        float s = div_rn(p0, sqrt_rn(add_rn(div_rn(block_sum_256(vsum, s_warp), (float)D), p1)));
        for (u32 off = 0u; off < D; off += 1024u) {
            u32 e = off + tid * 4u;
            bool valid = e < D;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (valid) {
                v0 = mul_rn(X[base + e + 0u], s);
                v1 = mul_rn(X[base + e + 1u], s);
                v2 = mul_rn(X[base + e + 2u], s);
                v3 = mul_rn(X[base + e + 3u], s);
                X[base + e + 0u] = v0; X[base + e + 1u] = v1;
                X[base + e + 2u] = v2; X[base + e + 3u] = v3;
            }
            if (q_out) {
                u32 blk = e >> 5u, lane8 = tid & 7u;
                cu_quant8_group(v0, v1, v2, v3, lane8,
                                valid ? &OutU[t * D4 + (e >> 2u)] : (u32 *)0,
                                valid ? &OutD[t * nb + blk] : (float *)0,
                                valid);
            }
        }
        return;
    }

    /* mode == 1: 0.25 blend + RMSNorm + optional FiLM + bypass accumulate + lres save + optional PK_Q8 */
    bool has_film = (film_off != 0xffffffffu);
    if (D <= 1024u) {
        u32 e = tid * 4u;
        bool valid = e < D;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid) {
            float l0 = Lres[base + e + 0u], l1 = Lres[base + e + 1u];
            float l2 = Lres[base + e + 2u], l3 = Lres[base + e + 3u];
            v0 = add_rn(l0, mul_rn(0.25f, sub_rn(X[base + e + 0u], l0)));
            v1 = add_rn(l1, mul_rn(0.25f, sub_rn(X[base + e + 1u], l1)));
            v2 = add_rn(l2, mul_rn(0.25f, sub_rn(X[base + e + 2u], l2)));
            v3 = add_rn(l3, mul_rn(0.25f, sub_rn(X[base + e + 3u], l3)));
        }
        float vsum = valid
            ? add_rn(add_rn(mul_rn(v0, v0), mul_rn(v1, v1)),
                     add_rn(mul_rn(v2, v2), mul_rn(v3, v3)))
            : 0.0f;
        float inv = div_rn(1.0f, sqrt_rn(add_rn(div_rn(block_sum_256(vsum, s_warp), (float)D), p0)));
        if (valid) {
            v0 = mul_rn(mul_rn(v0, inv), Params[norm_off + e + 0u]);
            v1 = mul_rn(mul_rn(v1, inv), Params[norm_off + e + 1u]);
            v2 = mul_rn(mul_rn(v2, inv), Params[norm_off + e + 2u]);
            v3 = mul_rn(mul_rn(v3, inv), Params[norm_off + e + 3u]);
            if (has_film) {
                v0 = add_rn(mul_rn(v0, add_rn(1.0f, Params[film_off + e + 0u])), Params[film_off + D + e + 0u]);
                v1 = add_rn(mul_rn(v1, add_rn(1.0f, Params[film_off + e + 1u])), Params[film_off + D + e + 1u]);
                v2 = add_rn(mul_rn(v2, add_rn(1.0f, Params[film_off + e + 2u])), Params[film_off + D + e + 2u]);
                v3 = add_rn(mul_rn(v3, add_rn(1.0f, Params[film_off + e + 3u])), Params[film_off + D + e + 3u]);
            }
            X[base + e + 0u] = v0; Lres[base + e + 0u] = v0;
            X[base + e + 1u] = v1; Lres[base + e + 1u] = v1;
            X[base + e + 2u] = v2; Lres[base + e + 2u] = v2;
            X[base + e + 3u] = v3; Lres[base + e + 3u] = v3;
            Bypass[base + e + 0u] = add_rn(Bypass[base + e + 0u], mul_rn(p1, v0));
            Bypass[base + e + 1u] = add_rn(Bypass[base + e + 1u], mul_rn(p1, v1));
            Bypass[base + e + 2u] = add_rn(Bypass[base + e + 2u], mul_rn(p1, v2));
            Bypass[base + e + 3u] = add_rn(Bypass[base + e + 3u], mul_rn(p1, v3));
        }
        if (q_out) {
            u32 blk = tid >> 3u, lane8 = tid & 7u;
            cu_quant8_group(v0, v1, v2, v3, lane8,
                            valid ? &OutU[t * D4 + tid] : (u32 *)0,
                            valid ? &OutD[t * nb + blk] : (float *)0,
                            valid);
        }
        return;
    }

    /* General path for D > 1024 (Stack 1 D = 1280) */
    float vsum = 0.0f;
    for (u32 i = tid; i < D; i += 256u) {
        float l = Lres[base + i];
        float v = add_rn(l, mul_rn(0.25f, sub_rn(X[base + i], l)));
        vsum = add_rn(vsum, mul_rn(v, v));
    }
    float inv = div_rn(1.0f, sqrt_rn(add_rn(div_rn(block_sum_256(vsum, s_warp), (float)D), p0)));
    for (u32 off = 0u; off < D; off += 1024u) {
        u32 e = off + tid * 4u;
        bool valid = e < D;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid) {
            float l0 = Lres[base + e + 0u], l1 = Lres[base + e + 1u];
            float l2 = Lres[base + e + 2u], l3 = Lres[base + e + 3u];
            v0 = add_rn(l0, mul_rn(0.25f, sub_rn(X[base + e + 0u], l0)));
            v1 = add_rn(l1, mul_rn(0.25f, sub_rn(X[base + e + 1u], l1)));
            v2 = add_rn(l2, mul_rn(0.25f, sub_rn(X[base + e + 2u], l2)));
            v3 = add_rn(l3, mul_rn(0.25f, sub_rn(X[base + e + 3u], l3)));
            v0 = mul_rn(mul_rn(v0, inv), Params[norm_off + e + 0u]);
            v1 = mul_rn(mul_rn(v1, inv), Params[norm_off + e + 1u]);
            v2 = mul_rn(mul_rn(v2, inv), Params[norm_off + e + 2u]);
            v3 = mul_rn(mul_rn(v3, inv), Params[norm_off + e + 3u]);
            if (has_film) {
                v0 = add_rn(mul_rn(v0, add_rn(1.0f, Params[film_off + e + 0u])), Params[film_off + D + e + 0u]);
                v1 = add_rn(mul_rn(v1, add_rn(1.0f, Params[film_off + e + 1u])), Params[film_off + D + e + 1u]);
                v2 = add_rn(mul_rn(v2, add_rn(1.0f, Params[film_off + e + 2u])), Params[film_off + D + e + 2u]);
                v3 = add_rn(mul_rn(v3, add_rn(1.0f, Params[film_off + e + 3u])), Params[film_off + D + e + 3u]);
            }
            X[base + e + 0u] = v0; Lres[base + e + 0u] = v0;
            X[base + e + 1u] = v1; Lres[base + e + 1u] = v1;
            X[base + e + 2u] = v2; Lres[base + e + 2u] = v2;
            X[base + e + 3u] = v3; Lres[base + e + 3u] = v3;
            Bypass[base + e + 0u] = add_rn(Bypass[base + e + 0u], mul_rn(p1, v0));
            Bypass[base + e + 1u] = add_rn(Bypass[base + e + 1u], mul_rn(p1, v1));
            Bypass[base + e + 2u] = add_rn(Bypass[base + e + 2u], mul_rn(p1, v2));
            Bypass[base + e + 3u] = add_rn(Bypass[base + e + 3u], mul_rn(p1, v3));
        }
        if (q_out) {
            u32 blk = e >> 5u, lane8 = tid & 7u;
            cu_quant8_group(v0, v1, v2, v3, lane8,
                            valid ? &OutU[t * D4 + (e >> 2u)] : (u32 *)0,
                            valid ? &OutD[t * nb + blk] : (float *)0,
                            valid);
        }
    }
}
