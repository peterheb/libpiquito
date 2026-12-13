/* Cohere Transcribe 2 autoregressive Transformer decoder CUDA kernels
 * (sm_61+, PTX 7.0). Designed for CUDA Graph capture across active batch
 * sizes n_run = 1..16: all per-step dynamic indices (slots, in_toks, pos,
 * slot_A) live in fixed GPU metadata buffers so every kernel launch inside
 * a decode step has 100% static arguments and grid dimensions.
 *
 * Kernels:
 *   dec_embed_step    : gather PK_Q8 (or F32) token embeddings + exact RoPE cos/sin
 *   dec_gemm_q8       : high-bandwidth small-T (1..16) batched PK_Q8 GEMM
 *   dec_gemm_q8_qkv   : fused 3-matrix (Q, K, V) small-T batched PK_Q8 GEMM
 *   dec_gemm_q8_pair  : fused 2-matrix (gate, up) small-T batched PK_Q8 GEMM
 *   dec_self_kv_store : per-head QK-RMSNorm + RoPE + append K/V to self-KV cache
 *   dec_self_attn     : batched GQA FlashDecoding over FP32 self-KV cache (HD=128)
 *   dec_cross_kv_pack : per-head K RMSNorm + Q8 (qb=128) pack of cross K and V
 *   dec_cross_attn_q8 : fused Q RMSNorm + Q8 quant + dp4a cross-attention (HD=128)
 *   dec_argmax        : exact first-maximum argmax over logits[n_run][V]
 */
#include "cu_defs.cuh"

/* Warp-wide 32-lane (128-element, 4 elems/lane) Q8 quantizer matching
 * core/cohere_decoder.c pk_k_quantize(&act, ..., HD=128, qb=128) bit for bit. */
static __device__ inline void cu_quant8_warp128(
    float v0, float v1, float v2, float v3,
    u32 lane, u32 *out_u, float *out_s)
{
    u32 bad = 0u;
    float m4 = 0.0f;
    if (is_nonfinite(v0) || is_nonfinite(v1) || is_nonfinite(v2) || is_nonfinite(v3)) {
        bad = 1u;
    } else {
        m4 = fmaxf_cu(fmaxf_cu(fabsf_cu(v0), fabsf_cu(v1)),
                      fmaxf_cu(fabsf_cu(v2), fabsf_cu(v3)));
    }
    m4 = fmaxf_cu(m4, shfl_bfly_f32(m4, 16u)); bad |= shfl_bfly_u32(bad, 16u);
    m4 = fmaxf_cu(m4, shfl_bfly_f32(m4,  8u)); bad |= shfl_bfly_u32(bad,  8u);
    m4 = fmaxf_cu(m4, shfl_bfly_f32(m4,  4u)); bad |= shfl_bfly_u32(bad,  4u);
    m4 = fmaxf_cu(m4, shfl_bfly_f32(m4,  2u)); bad |= shfl_bfly_u32(bad,  2u);
    m4 = fmaxf_cu(m4, shfl_bfly_f32(m4,  1u)); bad |= shfl_bfly_u32(bad,  1u);

    float min_amax = bits_to_f32(0x03000000u); /* 0x1p-121f */
    if (bad || m4 < min_amax) {
        if (lane == 0u) *out_s = 0.0f;
        *out_u = 0u;
        return;
    }
    float sc = div_rn(m4, 127.0f);
    if (lane == 0u) *out_s = sc;
    float id = div_rn(127.0f, m4);
    i32 q0 = clamp_i32(rni_s32(mul_rn(v0, id)), -127, 127);
    i32 q1 = clamp_i32(rni_s32(mul_rn(v1, id)), -127, 127);
    i32 q2 = clamp_i32(rni_s32(mul_rn(v2, id)), -127, 127);
    i32 q3 = clamp_i32(rni_s32(mul_rn(v3, id)), -127, 127);
    *out_u = ((u32)q0 & 0xFFu)
           | (((u32)q1 & 0xFFu) << 8u)
           | (((u32)q2 & 0xFFu) << 16u)
           | (((u32)q3 & 0xFFu) << 24u);
}

static __device__ inline i32 warp_sum_i32(i32 v) {
    v += (i32)shfl_bfly_u32((u32)v, 16u);
    v += (i32)shfl_bfly_u32((u32)v,  8u);
    v += (i32)shfl_bfly_u32((u32)v,  4u);
    v += (i32)shfl_bfly_u32((u32)v,  2u);
    v += (i32)shfl_bfly_u32((u32)v,  1u);
    return v;
}

static __device__ inline float warp_sum_f32(float v) {
    v = add_rn(v, shfl_bfly_f32(v, 16u));
    v = add_rn(v, shfl_bfly_f32(v,  8u));
    v = add_rn(v, shfl_bfly_f32(v,  4u));
    v = add_rn(v, shfl_bfly_f32(v,  2u));
    v = add_rn(v, shfl_bfly_f32(v,  1u));
    return v;
}

/* ----------------------------------------------------- dec_embed_step --- */
/* Gather embeddings for InToks[0..n_run-1] into OutH[n_run][H] and compute
 * exact RoPE cos/sin for Pos[0..n_run-1] into OutCos/OutSin[n_run][HD/2].
 * Grid: (n_run, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void dec_embed_step(
    const u32 *W, const float *F,
    const u32 *InToks, const u32 *Pos,
    float *OutH, float *OutCos, float *OutSin,
    u32 n_run, u32 H, u32 HD,
    u32 emb_w_off, u32 emb_ws_off, u32 rope_off, u32 is_f32)
{
    u32 t   = cta_x();
    u32 tid = tid_x();
    if (t >= n_run) return;

    u32 tok = InToks[t];
    u32 pos = Pos[t];
    u32 H4  = H >> 2u;
    u32 h2  = HD >> 1u;

    if (!is_f32) {
        u32 panel = tok >> 4u;
        u32 rloc  = tok & 15u;
        float sc  = F[emb_ws_off + tok];
        u32 pbase = emb_w_off + panel * H4 * 16u + rloc;
        for (u32 g = tid; g < H4; g += 256u) {
            u32 pk = W[pbase + g * 16u];
            i32 q0 = (i32)(pk << 24u) >> 24;
            i32 q1 = (i32)(pk << 16u) >> 24;
            i32 q2 = (i32)(pk <<  8u) >> 24;
            i32 q3 = (i32)pk >> 24;
            u32 ob = t * H + g * 4u;
            OutH[ob + 0u] = mul_rn((float)q0, sc);
            OutH[ob + 1u] = mul_rn((float)q1, sc);
            OutH[ob + 2u] = mul_rn((float)q2, sc);
            OutH[ob + 3u] = mul_rn((float)q3, sc);
        }
    } else {
        for (u32 i = tid; i < H; i += 256u)
            OutH[t * H + i] = F[emb_ws_off + tok * H + i];
    }

    if (tid < h2) {
        float ang = mul_rn((float)pos, F[rope_off + tid]);
        float s, c;
        cu_sincosf(ang, &s, &c);
        OutSin[t * h2 + tid] = s;
        OutCos[t * h2 + tid] = c;
    }
}

/* -------------------------------------------------------- dec_gemm_q8 --- */
/* High-bandwidth small-T PK_Q8 GEMM helper for one 16-row panel x up to 4
 * tokens (tiled over grid.y = (T + 3) / 4). Uses 4 explicit scalar registers
 * (0 bytes local stack frame, ~36 registers -> high SM occupancy) and 100%
 * coalesced 64-byte weight reads across r_loc = 0..15. */
static __device__ __attribute__((always_inline)) void dec_gemm_panel(
    const u32 *W, const float *F,
    const u32 *Au, const float *Ad, float *Out,
    u32 panel, u32 R, u32 K, u32 T, u32 os,
    u32 w_off, u32 ws_off, u32 flags,
    float s_red[16][65])
{
    u32 tid   = tid_x();
    u32 r_loc = tid & 15u;
    u32 k_grp = tid >> 4u; /* 0..15 */
    u32 r     = panel * 16u + r_loc;
    u32 t0    = cta_y() * 4u;
    u32 nt    = (T - t0 < 4u) ? (T - t0) : 4u;
    u32 K4    = K >> 2u;
    u32 nb    = K >> 5u;

    u32 b_start = (k_grp * nb) >> 4u;
    u32 b_end   = ((k_grp + 1u) * nb) >> 4u;
    u32 pbase   = w_off + panel * K4 * 16u + r_loc;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (nt == 1u) {
        u32 au0 = t0 * K4;
        u32 ad0 = t0 * nb;
        for (u32 b = b_start; b < b_end; b++) {
            i32 s0 = 0;
            u32 wb = pbase + b * 128u;
            u32 ab = b * 8u;
            #pragma unroll
            for (u32 g = 0u; g < 8u; g++) {
                u32 wv = W[wb + g * 16u];
                s0 = dp4a_s32(wv, Au[au0 + ab + g], s0);
            }
            a0 = fma_rn((float)s0, Ad[ad0 + b], a0);
        }
    } else if (nt == 2u) {
        u32 au0 = t0 * K4, au1 = (t0 + 1u) * K4;
        u32 ad0 = t0 * nb, ad1 = (t0 + 1u) * nb;
        for (u32 b = b_start; b < b_end; b++) {
            i32 s0 = 0, s1 = 0;
            u32 wb = pbase + b * 128u;
            u32 ab = b * 8u;
            #pragma unroll
            for (u32 g = 0u; g < 8u; g++) {
                u32 wv = W[wb + g * 16u];
                s0 = dp4a_s32(wv, Au[au0 + ab + g], s0);
                s1 = dp4a_s32(wv, Au[au1 + ab + g], s1);
            }
            a0 = fma_rn((float)s0, Ad[ad0 + b], a0);
            a1 = fma_rn((float)s1, Ad[ad1 + b], a1);
        }
    } else if (nt == 3u) {
        u32 au0 = t0 * K4, au1 = (t0 + 1u) * K4, au2 = (t0 + 2u) * K4;
        u32 ad0 = t0 * nb, ad1 = (t0 + 1u) * nb, ad2 = (t0 + 2u) * nb;
        for (u32 b = b_start; b < b_end; b++) {
            i32 s0 = 0, s1 = 0, s2 = 0;
            u32 wb = pbase + b * 128u;
            u32 ab = b * 8u;
            #pragma unroll
            for (u32 g = 0u; g < 8u; g++) {
                u32 wv = W[wb + g * 16u];
                s0 = dp4a_s32(wv, Au[au0 + ab + g], s0);
                s1 = dp4a_s32(wv, Au[au1 + ab + g], s1);
                s2 = dp4a_s32(wv, Au[au2 + ab + g], s2);
            }
            a0 = fma_rn((float)s0, Ad[ad0 + b], a0);
            a1 = fma_rn((float)s1, Ad[ad1 + b], a1);
            a2 = fma_rn((float)s2, Ad[ad2 + b], a2);
        }
    } else {
        u32 au0 = t0 * K4, au1 = (t0 + 1u) * K4, au2 = (t0 + 2u) * K4, au3 = (t0 + 3u) * K4;
        u32 ad0 = t0 * nb, ad1 = (t0 + 1u) * nb, ad2 = (t0 + 2u) * nb, ad3 = (t0 + 3u) * nb;
        for (u32 b = b_start; b < b_end; b++) {
            i32 s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            u32 wb = pbase + b * 128u;
            u32 ab = b * 8u;
            #pragma unroll
            for (u32 g = 0u; g < 8u; g++) {
                u32 wv = W[wb + g * 16u];
                s0 = dp4a_s32(wv, Au[au0 + ab + g], s0);
                s1 = dp4a_s32(wv, Au[au1 + ab + g], s1);
                s2 = dp4a_s32(wv, Au[au2 + ab + g], s2);
                s3 = dp4a_s32(wv, Au[au3 + ab + g], s3);
            }
            a0 = fma_rn((float)s0, Ad[ad0 + b], a0);
            a1 = fma_rn((float)s1, Ad[ad1 + b], a1);
            a2 = fma_rn((float)s2, Ad[ad2 + b], a2);
            a3 = fma_rn((float)s3, Ad[ad3 + b], a3);
        }
    }

    s_red[k_grp][0u * 16u + r_loc] = a0;
    if (nt > 1u) s_red[k_grp][1u * 16u + r_loc] = a1;
    if (nt > 2u) s_red[k_grp][2u * 16u + r_loc] = a2;
    if (nt > 3u) s_red[k_grp][3u * 16u + r_loc] = a3;
    sync_threads();

    if (k_grp < nt && r < R) {
        u32 col = k_grp * 16u + r_loc;
        float sum = 0.0f;
        #pragma unroll
        for (u32 kg = 0u; kg < 16u; kg++)
            sum = add_rn(sum, s_red[kg][col]);
        float v = mul_rn(sum, F[ws_off + r]);
        u32 oi = (t0 + k_grp) * os + r;
        if (flags & 2u) v = add_rn(Out[oi], v);
        Out[oi] = v;
    }
}

/* Grid: (R / 16, (T + 3) / 4, 1), Block: (256, 1, 1). */
extern "C" __global__ void dec_gemm_q8(
    const u32 *W, const float *F,
    const u32 *Au, const float *Ad, float *Out,
    u32 R, u32 K, u32 T, u32 os,
    u32 w_off, u32 ws_off, u32 flags)
{
    __shared__ float s_red[16][65];
    dec_gemm_panel(W, F, Au, Ad, Out, cta_x(), R, K, T, os, w_off, ws_off, flags, s_red);
}

/* Fused Q+K+V small-T PK_Q8 GEMM sharing (Au, Ad) hot in L1/L2.
 * Grid: ((Rq + Rk + Rv) / 16, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void dec_gemm_q8_qkv(
    const u32 *W, const float *F,
    const u32 *Au, const float *Ad,
    float *OutQ, float *OutK, float *OutV,
    u32 Rq, u32 Rk, u32 Rv, u32 K, u32 T,
    u32 wq_off, u32 wsq_off,
    u32 wk_off, u32 wsk_off,
    u32 wv_off, u32 wsv_off)
{
    __shared__ float s_red[16][65];
    u32 bx = cta_x();
    u32 pq = Rq >> 4u;
    u32 pk = Rk >> 4u;
    u32 panel, R, w_off, ws_off;
    float *Out;
    if (bx < pq) {
        panel = bx; R = Rq; Out = OutQ; w_off = wq_off; ws_off = wsq_off;
    } else if (bx < pq + pk) {
        panel = bx - pq; R = Rk; Out = OutK; w_off = wk_off; ws_off = wsk_off;
    } else {
        panel = bx - pq - pk; R = Rv; Out = OutV; w_off = wv_off; ws_off = wsv_off;
    }
    dec_gemm_panel(W, F, Au, Ad, Out, panel, R, K, T, R, w_off, ws_off, 0u, s_red);
}

/* Fused gate+up small-T PK_Q8 GEMM sharing (Au, Ad).
 * Grid: ((R0 + R1) / 16, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void dec_gemm_q8_pair(
    const u32 *W, const float *F,
    const u32 *Au, const float *Ad,
    float *Out0, float *Out1,
    u32 R0, u32 R1, u32 K, u32 T,
    u32 w0_off, u32 ws0_off,
    u32 w1_off, u32 ws1_off)
{
    __shared__ float s_red[16][65];
    u32 bx = cta_x();
    u32 p0 = R0 >> 4u;
    u32 panel, R, w_off, ws_off;
    float *Out;
    if (bx < p0) {
        panel = bx; R = R0; Out = Out0; w_off = w0_off; ws_off = ws0_off;
    } else {
        panel = bx - p0; R = R1; Out = Out1; w_off = w1_off; ws_off = ws1_off;
    }
    dec_gemm_panel(W, F, Au, Ad, Out, panel, R, K, T, R, w_off, ws_off, 0u, s_red);
}

/* -------------------------------------------------- dec_self_kv_store --- */
/* Per-head QK-RMSNorm + RoPE on Q[n_run][QH*HD] and K[n_run][KH*HD], then
 * write rotated K and raw V into self-KV cache at (Slots[t], layer, kh, Pos[t]).
 * Self-KV layout: [n_slots][dec_layers][KH][max_tokens][HD] (FP32).
 * Grid: (QH + KH, n_run, 1), Block: (128, 1, 1) (supports even HD <= 256). */
extern "C" __global__ void dec_self_kv_store(
    float *Q, const float *K, const float *V,
    float *SK, float *SV, const float *Params,
    const float *CosR, const float *SinR,
    const u32 *Slots, const u32 *Pos,
    u32 layer, u32 dec_layers, u32 QH, u32 KH, u32 HD, u32 max_tokens,
    u32 qn_off, u32 kn_off, float eps)
{
    __shared__ float s_warp[4];

    u32 wg_x = cta_x();
    u32 t    = cta_y();
    bool is_k = wg_x >= QH;
    u32 h    = is_k ? (wg_x - QH) : wg_x;
    u32 h2   = HD >> 1u;
    u32 tid  = tid_x();
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;

    u32 Qdim = QH * HD;
    u32 Kdim = KH * HD;
    u32 base = is_k ? (t * Kdim + h * HD) : (t * Qdim + h * HD);

    float a = 0.0f, b = 0.0f;
    if (tid < h2) {
        if (is_k) { a = K[base + tid]; b = K[base + tid + h2]; }
        else      { a = Q[base + tid]; b = Q[base + tid + h2]; }
    }
    float ss = (tid < h2) ? add_rn(mul_rn(a, a), mul_rn(b, b)) : 0.0f;
    ss = warp_sum_f32(ss);
    if (lane == 0u) s_warp[warp] = ss;
    sync_threads();
    if (warp == 0u) {
        float tot = (lane < 4u) ? s_warp[lane] : 0.0f;
        tot = add_rn(tot, shfl_bfly_f32(tot, 2u));
        tot = add_rn(tot, shfl_bfly_f32(tot, 1u));
        if (lane == 0u) s_warp[0] = tot;
    }
    sync_threads();
    float inv = div_rn(1.0f, sqrt_rn(add_rn(div_rn(s_warp[0], (float)HD), eps)));

    if (tid < h2) {
        u32 noff = is_k ? kn_off : qn_off;
        a = mul_rn(mul_rn(a, inv), Params[noff + tid]);
        b = mul_rn(mul_rn(b, inv), Params[noff + tid + h2]);
        float c = CosR[t * h2 + tid];
        float s = SinR[t * h2 + tid];
        float ra = sub_rn(mul_rn(a, c), mul_rn(b, s));
        float rb = add_rn(mul_rn(b, c), mul_rn(a, s));
        if (!is_k) {
            Q[base + tid]      = ra;
            Q[base + tid + h2] = rb;
        } else {
            u32 slot = Slots[t];
            u32 pos  = Pos[t];
            u64 cache_base = (((u64)slot * dec_layers + layer) * KH + h) * max_tokens * HD
                           + (u64)pos * HD;
            SK[cache_base + tid]      = ra;
            SK[cache_base + tid + h2] = rb;
            SV[cache_base + tid]      = V[base + tid];
            SV[cache_base + tid + h2] = V[base + tid + h2];
        }
    }
}

/* ------------------------------------------------------ dec_self_attn --- */
/* Batched GQA self-attention over FP32 self-KV cache (HD == 128) with FUSED
 * PK_Q8 qb=32 output quantization (eliminates separate quant_q8 launch!).
 * Grid: (QH, n_run, 1), Block: (128, 1, 1) (4 warps x 32 lanes, 4 dims/lane). */
extern "C" __global__ void dec_self_attn(
    const float *Q, const float *SK, const float *SV,
    u32 *OutU, float *OutD,
    const u32 *Slots, const u32 *Pos,
    u32 layer, u32 dec_layers, u32 QH, u32 KH, u32 max_tokens, float scale)
{
    __shared__ float s_m[4];
    __shared__ float s_l[4];
    __shared__ float s_o[4][128];

    u32 qh   = cta_x();
    u32 t    = cta_y();
    u32 tid  = tid_x();
    u32 warp = tid >> 5u; /* 0..3 */
    u32 lane = tid & 31u; /* 0..31 -> dims lane*4 .. lane*4+3 */

    u32 slot = Slots[t];
    u32 n_kv = Pos[t] + 1u;
    u32 kh   = qh / (QH / KH);
    u32 Qdim = QH * 128u;
    u32 qb   = t * Qdim + qh * 128u + lane * 4u;

    float q0 = Q[qb + 0u], q1 = Q[qb + 1u], q2 = Q[qb + 2u], q3 = Q[qb + 3u];
    u64 cbase = (((u64)slot * dec_layers + layer) * KH + kh) * max_tokens * 128ull;

    float m_w = -3.402823466e38f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (u32 j = warp; j < n_kv; j += 4u) {
        u64 kb = cbase + (u64)j * 128ull + lane * 4u;
        float k0 = SK[kb + 0u], k1 = SK[kb + 1u], k2 = SK[kb + 2u], k3 = SK[kb + 3u];
        float dot = fma_rn(q3, k3, fma_rn(q2, k2, fma_rn(q1, k1, mul_rn(q0, k0))));
        float s   = mul_rn(warp_sum_f32(dot), scale);

        float mn    = fmaxf_cu(m_w, s);
        float alpha = (j >= 4u) ? cu_expf(sub_rn(m_w, mn)) : 0.0f;
        float w     = cu_expf(sub_rn(s, mn));

        float v0 = SV[kb + 0u], v1 = SV[kb + 1u], v2 = SV[kb + 2u], v3 = SV[kb + 3u];
        o0 = fma_rn(w, v0, mul_rn(o0, alpha));
        o1 = fma_rn(w, v1, mul_rn(o1, alpha));
        o2 = fma_rn(w, v2, mul_rn(o2, alpha));
        o3 = fma_rn(w, v3, mul_rn(o3, alpha));
        l_w = fma_rn(l_w, alpha, w);
        m_w = mn;
    }

    if (lane == 0u) { s_m[warp] = m_w; s_l[warp] = l_w; }
    s_o[warp][lane * 4u + 0u] = o0;
    s_o[warp][lane * 4u + 1u] = o1;
    s_o[warp][lane * 4u + 2u] = o2;
    s_o[warp][lane * 4u + 3u] = o3;
    sync_threads();

    if (warp == 0u) {
        float m_all = fmaxf_cu(fmaxf_cu(s_m[0], s_m[1]), fmaxf_cu(s_m[2], s_m[3]));
        float l_all = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (u32 w = 0u; w < 4u; w++) {
            if (s_l[w] > 0.0f) {
                float sc = cu_expf(sub_rn(s_m[w], m_all));
                l_all = fma_rn(s_l[w], sc, l_all);
                r0 = fma_rn(sc, s_o[w][lane * 4u + 0u], r0);
                r1 = fma_rn(sc, s_o[w][lane * 4u + 1u], r1);
                r2 = fma_rn(sc, s_o[w][lane * 4u + 2u], r2);
                r3 = fma_rn(sc, s_o[w][lane * 4u + 3u], r3);
            }
        }
        float inv = div_rn(1.0f, l_all);
        float y0 = mul_rn(r0, inv), y1 = mul_rn(r1, inv);
        float y2 = mul_rn(r2, inv), y3 = mul_rn(r3, inv);
        u32 Q4 = QH * 32u, nb = QH * 4u;
        u32 blk = qh * 4u + (lane >> 3u);
        u32 lane8 = lane & 7u;
        cu_quant8_group(y0, y1, y2, y3, lane8,
                        &OutU[t * Q4 + qh * 32u + lane],
                        &OutD[t * nb + blk], true);
    }
}

/* -------------------------------------------------- dec_cross_kv_pack --- */
/* Once per admitted chunk/layer: apply per-head RMSNorm (kn) to XK[A][Q]
 * and quantize both XK and XV to per-head-per-frame Q8 (qb=128, HD=128):
 *   CK_q, CV_q: [n_slots][dec_layers][QH][max_A][32] (u32, int8x4)
 *   CK_s, CV_s: [n_slots][dec_layers][QH][max_A]     (float)
 * Grid: (QH, A, 1), Block: (32, 1, 1) (1 warp per (qh, a), zero shared mem!). */
extern "C" __global__ void dec_cross_kv_pack(
    const float *XK, const float *XV, const float *Params,
    u32 *CK_q, float *CK_s, u32 *CV_q, float *CV_s,
    u32 slot, u32 layer, u32 dec_layers, u32 QH, u32 max_A, u32 A,
    u32 kn_off, float eps)
{
    u32 qh   = cta_x();
    u32 a    = cta_y();
    u32 lane = tid_x(); /* 0..31 */
    if (a >= A) return;

    u32 Qdim = QH * 128u;
    u32 ib   = a * Qdim + qh * 128u + lane * 4u;
    u32 d    = lane * 4u;

    float k0 = XK[ib + 0u], k1 = XK[ib + 1u], k2 = XK[ib + 2u], k3 = XK[ib + 3u];
    float ss = add_rn(add_rn(mul_rn(k0, k0), mul_rn(k1, k1)),
                      add_rn(mul_rn(k2, k2), mul_rn(k3, k3)));
    float tot = warp_sum_f32(ss);
    float inv = div_rn(1.0f, sqrt_rn(add_rn(div_rn(tot, 128.0f), eps)));

    k0 = mul_rn(mul_rn(k0, inv), Params[kn_off + d + 0u]);
    k1 = mul_rn(mul_rn(k1, inv), Params[kn_off + d + 1u]);
    k2 = mul_rn(mul_rn(k2, inv), Params[kn_off + d + 2u]);
    k3 = mul_rn(mul_rn(k3, inv), Params[kn_off + d + 3u]);

    u64 sbase = (((u64)slot * dec_layers + layer) * QH + qh) * max_A + a;
    u64 qbase = sbase * 32ull + lane;

    cu_quant8_warp128(k0, k1, k2, k3, lane, &CK_q[qbase], &CK_s[sbase]);

    float v0 = XV[ib + 0u], v1 = XV[ib + 1u], v2 = XV[ib + 2u], v3 = XV[ib + 3u];
    cu_quant8_warp128(v0, v1, v2, v3, lane, &CV_q[qbase], &CV_s[sbase]);
}

/* -------------------------------------------------- dec_cross_attn_q8 --- */
/* Fused per-head Q RMSNorm + Q8 quantize (qb=128) + dp4a cross-attention over
 * Q8 cross-KV cache (HD == 128) + FUSED PK_Q8 qb=32 output quantization!
 * Grid: (QH, n_run, 1), Block: (256, 1, 1) (8 warps x 32 lanes). */
extern "C" __global__ void dec_cross_attn_q8(
    const float *Q, const float *Params,
    const u32 *CK_q, const float *CK_s,
    const u32 *CV_q, const float *CV_s,
    u32 *OutU, float *OutD, const u32 *Slots, const u32 *SlotA,
    u32 layer, u32 dec_layers, u32 QH, u32 max_A,
    u32 qn_off, float eps, float scale)
{
    __shared__ u32   s_qu[32];
    __shared__ float s_qd;
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_o[8][128];

    u32 qh   = cta_x();
    u32 t    = cta_y();
    u32 tid  = tid_x();
    u32 warp = tid >> 5u; /* 0..7 */
    u32 lane = tid & 31u; /* 0..31 */

    u32 Qdim = QH * 128u;
    u32 qb   = t * Qdim + qh * 128u + lane * 4u;

    /* Warp 0 computes Q RMSNorm + per-head Q8 quantize and broadcasts to all 8 warps */
    if (warp == 0u) {
        u32 d = lane * 4u;
        float q0 = Q[qb + 0u], q1 = Q[qb + 1u], q2 = Q[qb + 2u], q3 = Q[qb + 3u];
        float ss = add_rn(add_rn(mul_rn(q0, q0), mul_rn(q1, q1)),
                          add_rn(mul_rn(q2, q2), mul_rn(q3, q3)));
        float inv = div_rn(1.0f, sqrt_rn(add_rn(div_rn(warp_sum_f32(ss), 128.0f), eps)));
        q0 = mul_rn(mul_rn(q0, inv), Params[qn_off + d + 0u]);
        q1 = mul_rn(mul_rn(q1, inv), Params[qn_off + d + 1u]);
        q2 = mul_rn(mul_rn(q2, inv), Params[qn_off + d + 2u]);
        q3 = mul_rn(mul_rn(q3, inv), Params[qn_off + d + 3u]);
        cu_quant8_warp128(q0, q1, q2, q3, lane, &s_qu[lane], &s_qd);
    }
    sync_threads();

    u32   qu    = s_qu[lane];
    float qd_sc = mul_rn(s_qd, scale);
    u32   slot  = Slots[t];
    u32   A     = SlotA[slot];
    u64   sbase = (((u64)slot * dec_layers + layer) * QH + qh) * max_A;

    float m_w = -3.402823466e38f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (u32 a = warp; a < A; a += 8u) {
        u64 qoff = (sbase + a) * 32ull + lane;
        u32 ku   = CK_q[qoff];
        i32 dp   = warp_sum_i32(dp4a_s32(qu, ku, 0));
        float s  = mul_rn(mul_rn((float)dp, CK_s[sbase + a]), qd_sc);

        float mn    = fmaxf_cu(m_w, s);
        float alpha = (a >= 8u) ? cu_expf(sub_rn(m_w, mn)) : 0.0f;
        float w     = cu_expf(sub_rn(s, mn));

        u32   vu = CV_q[qoff];
        float ws = mul_rn(w, CV_s[sbase + a]);
        i32   v0 = (i32)(vu << 24u) >> 24;
        i32   v1 = (i32)(vu << 16u) >> 24;
        i32   v2 = (i32)(vu <<  8u) >> 24;
        i32   v3 = (i32)vu >> 24;
        o0 = fma_rn(ws, (float)v0, mul_rn(o0, alpha));
        o1 = fma_rn(ws, (float)v1, mul_rn(o1, alpha));
        o2 = fma_rn(ws, (float)v2, mul_rn(o2, alpha));
        o3 = fma_rn(ws, (float)v3, mul_rn(o3, alpha));
        l_w = fma_rn(l_w, alpha, w);
        m_w = mn;
    }

    if (lane == 0u) { s_m[warp] = m_w; s_l[warp] = l_w; }
    s_o[warp][lane * 4u + 0u] = o0;
    s_o[warp][lane * 4u + 1u] = o1;
    s_o[warp][lane * 4u + 2u] = o2;
    s_o[warp][lane * 4u + 3u] = o3;
    sync_threads();

    if (warp == 0u) {
        float m_all = s_m[0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; w++) m_all = fmaxf_cu(m_all, s_m[w]);

        float l_all = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (u32 w = 0u; w < 8u; w++) {
            if (s_l[w] > 0.0f) {
                float sc = cu_expf(sub_rn(s_m[w], m_all));
                l_all = fma_rn(s_l[w], sc, l_all);
                r0 = fma_rn(sc, s_o[w][lane * 4u + 0u], r0);
                r1 = fma_rn(sc, s_o[w][lane * 4u + 1u], r1);
                r2 = fma_rn(sc, s_o[w][lane * 4u + 2u], r2);
                r3 = fma_rn(sc, s_o[w][lane * 4u + 3u], r3);
            }
        }
        float inv = div_rn(1.0f, l_all);
        float y0 = mul_rn(r0, inv), y1 = mul_rn(r1, inv);
        float y2 = mul_rn(r2, inv), y3 = mul_rn(r3, inv);
        u32 Q4 = QH * 32u, nb = QH * 4u;
        u32 blk = qh * 4u + (lane >> 3u);
        u32 lane8 = lane & 7u;
        cu_quant8_group(y0, y1, y2, y3, lane8,
                        &OutU[t * Q4 + qh * 32u + lane],
                        &OutD[t * nb + blk], true);
    }
}

/* --------------------------------------------------------- dec_argmax --- */
/* Exact first-maximum argmax over Logits[n_run][V] -> OutToks[n_run].
 * Grid: (n_run, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void dec_argmax(
    const float *Logits, u32 *OutToks, u32 n_run, u32 V)
{
    __shared__ float s_v[8];
    __shared__ u32   s_i[8];

    u32 t    = cta_x();
    u32 tid  = tid_x();
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    if (t >= n_run) return;

    const float *row = Logits + (u64)t * V;
    float bv = -3.402823466e38f;
    u32   bi = 0u;
    bool  has = false;

    for (u32 i = tid; i < V; i += 256u) {
        float v = row[i];
        if (!has || v > bv) {
            bv = v; bi = i; has = true;
        }
    }

    #pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        float ov = shfl_bfly_f32(bv, off);
        u32   oi = shfl_bfly_u32(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov; bi = oi;
        }
    }
    if (lane == 0u) { s_v[warp] = bv; s_i[warp] = bi; }
    sync_threads();

    if (tid == 0u) {
        float fv = s_v[0];
        u32   fi = s_i[0];
        for (u32 w = 1u; w < 8u; w++) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
                fv = s_v[w]; fi = s_i[w];
            }
        }
        OutToks[t] = fi;
    }
}
