/* Qwen3-ASR and Qwen3-ForcedAligner decoder Metal 4 kernels:
 *   qw_embed_prompt        : gather row-major int8/F32 embeddings, splice audio frames
 *   qw_prefill_kv_store    : 1-simdgroup QK-RMSNorm + RoPE in-place on packed QKV + optional qb=32 INT8 KV store
 *   qw_prefill_attn        : causal GQA FlashAttention (HD=128) on packed QKV -> bfloat / FP32
 *   qw_dec_self_kv_store   : 1-simdgroup QK-RMSNorm + RoPE on packed QKV + qb=32 INT8 KV store
 *   qw_dec_self_attn       : GQA-grouped (G=2, HD=128) Split-K FlashDecoding over qb=32 INT8 KV -> bfloat / FP32
 *   qw_dec_self_attn_reduce: 1-simdgroup-per-head Split-K reduction -> bfloat / FP32
 *   qw_gather_rows         : gather timestamp hidden rows for ForcedAligner head
 *   qw_argmax_strided      : exact first-maximum argmax over strided Logits[n_run][n_classes]
 */
#include "mtl_defs.h"

/* 1-simdgroup (zero threadgroup mem, zero barrier) per-block qb=32 INT8 quantization
 * of 64 contiguous head elements held as 2 floats/lane:
 *   lanes  0..15 -> block 0 (32 elems -> 8 char4s + 1 half scale)
 *   lanes 16..31 -> block 1 (32 elems -> 8 char4s + 1 half scale) */
inline void qw_quant_half64(
    float v0, float v1, uint lane,
    device char4 *dst_q16, device half *dst_s2)
{
    bool bad = !isfinite(v0) || !isfinite(v1);
    float m = bad ? 0.0f : fmax(fabs(v0), fabs(v1));
    uint any_bad = bad ? 1u : 0u;
    m = fmax(m, simd_shuffle_xor(m, 8u)); any_bad |= simd_shuffle_xor(any_bad, 8u);
    m = fmax(m, simd_shuffle_xor(m, 4u)); any_bad |= simd_shuffle_xor(any_bad, 4u);
    m = fmax(m, simd_shuffle_xor(m, 2u)); any_bad |= simd_shuffle_xor(any_bad, 2u);
    m = fmax(m, simd_shuffle_xor(m, 1u)); any_bad |= simd_shuffle_xor(any_bad, 1u);

    const float min_amax = as_type<float>(0x03000000u); /* 0x1p-121f */
    int q0 = 0, q1 = 0;
    float d = 0.0f;
    if (any_bad == 0u && m >= min_amax) {
        d = m / 127.0f;
        float id = 127.0f / m;
        q0 = clamp((int)rint(v0 * id), -127, 127);
        q1 = clamp((int)rint(v1 * id), -127, 127);
    }
    int nq0 = simd_shuffle_xor(q0, 1u);
    int nq1 = simd_shuffle_xor(q1, 1u);
    if ((lane & 1u) == 0u)
        dst_q16[lane >> 1u] = char4((int8_t)q0, (int8_t)q1, (int8_t)nq0, (int8_t)nq1);
    if ((lane & 15u) == 0u)
        dst_s2[lane >> 4u] = (half)d;
}

/* ----------------------------------------------------- qw_embed_prompt --- */
/* Embed P prompt tokens into OutH[P][H], splicing Audio[AudioIdx[t]] where
 * AudioIdx[t] != 0xFFFFFFFFu. Grid: (P, 1, 1), TG: (256, 1, 1). */
struct QwEmbedPromptArgs {
    uint P, H, emb_w_off, emb_w_off_hi, emb_ws_off, is_f32;
};

kernel void qw_embed_prompt(
    device const int8_t       *W        [[buffer(0)]],
    device const float        *F        [[buffer(1)]],
    device const uint         *Prompt   [[buffer(2)]],
    device const uint         *AudioIdx [[buffer(3)]],
    device const float        *Audio    [[buffer(4)]],
    device float              *OutH     [[buffer(5)]],
    constant QwEmbedPromptArgs &p       [[buffer(6)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (t >= p.P) return;
    uint  aidx = AudioIdx[t];
    ulong dst  = (ulong)t * p.H;

    if (aidx != 0xffffffffu) {
        ulong src = (ulong)aidx * p.H;
        for (uint i = tid; i < p.H; i += 256u)
            OutH[dst + i] = Audio[src + i];
    } else if (p.is_f32 == 0u) {
        uint  tok    = Prompt[t];
        ulong w_byte = ((ulong)p.emb_w_off_hi << 32) | (ulong)p.emb_w_off;
        ulong src    = w_byte + (ulong)tok * p.H;
        float sc     = F[p.emb_ws_off + tok];
        for (uint i = tid; i < p.H; i += 256u)
            OutH[dst + i] = (float)W[src + i] * sc;
    } else {
        uint  tok = Prompt[t];
        ulong src = (ulong)p.emb_ws_off + (ulong)tok * p.H;
        for (uint i = tid; i < p.H; i += 256u)
            OutH[dst + i] = F[src + i];
    }
}

/* ------------------------------------------------- qw_prefill_kv_store --- */
/* 1-simdgroup per-head QK-RMSNorm + exact RoPE IN-PLACE on packed QKV[P][Q+2*KV].
 * When store_kv != 0, also quantizes rotated K and raw V to per-block (qb=32) INT8
 * in (SK, SKs) / (SV, SVs) at (slot, layer, kh, pos0 + t).
 * Grid: (QH + KH, P, 1), TG: (32, 1, 1). */
struct QwPrefillKvArgs {
    uint  P, slot, layer, dec_layers, QH, KH, max_tokens, pos0;
    uint  qn_off, kn_off, store_kv;
    float eps;
};

kernel void qw_prefill_kv_store(
    device float             *QKV    [[buffer(0)]],
    device char4             *SK     [[buffer(1)]],
    device half              *SKs    [[buffer(2)]],
    device char4             *SV     [[buffer(3)]],
    device half              *SVs    [[buffer(4)]],
    device const float       *Params [[buffer(5)]],
    device const float       *CosTab [[buffer(6)]],
    device const float       *SinTab [[buffer(7)]],
    constant QwPrefillKvArgs &p      [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]])
{
    uint t = tgid.y;
    if (t >= p.P) return;

    bool is_k = tgid.x >= p.QH;
    uint h    = is_k ? (tgid.x - p.QH) : tgid.x;
    uint i0   = lane * 2u, i1 = i0 + 1u;
    uint j0   = i0 + 64u,  j1 = i1 + 64u;

    uint  Qdim = p.QH * 128u;
    uint  Kdim = p.KH * 128u;
    uint  S_in = Qdim + 2u * Kdim;
    ulong row  = (ulong)t * S_in;
    ulong base = is_k ? (row + Qdim + (ulong)h * 128u) : (row + (ulong)h * 128u);

    float a0 = QKV[base + i0], a1 = QKV[base + i1];
    float b0 = QKV[base + j0], b1 = QKV[base + j1];

    float ss  = (a0 * a0 + a1 * a1) + (b0 * b0 + b1 * b1);
    float inv = 1.0f / sqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    uint noff = is_k ? p.kn_off : p.qn_off;
    a0 = (a0 * inv) * Params[noff + i0];
    a1 = (a1 * inv) * Params[noff + i1];
    b0 = (b0 * inv) * Params[noff + j0];
    b1 = (b1 * inv) * Params[noff + j1];

    ulong rbo = (ulong)(p.pos0 + t) * 64ull;
    float c0 = CosTab[rbo + i0], s0 = SinTab[rbo + i0];
    float c1 = CosTab[rbo + i1], s1 = SinTab[rbo + i1];
    float ra0 = a0 * c0 - b0 * s0, rb0 = b0 * c0 + a0 * s0;
    float ra1 = a1 * c1 - b1 * s1, rb1 = b1 * c1 + a1 * s1;

    QKV[base + i0] = ra0; QKV[base + i1] = ra1;
    QKV[base + j0] = rb0; QKV[base + j1] = rb1;

    if (is_k && p.store_kv != 0u) {
        ulong vbase   = row + Qdim + Kdim + (ulong)h * 128u;
        ulong tok_idx = (((ulong)p.slot * p.dec_layers + p.layer) * p.KH + h) * p.max_tokens + (ulong)(p.pos0 + t);
        ulong cbase   = tok_idx * 32ull;
        ulong sbase   = tok_idx * 4ull;
        qw_quant_half64(ra0, ra1, lane, SK + cbase,       SKs + sbase);
        qw_quant_half64(rb0, rb1, lane, SK + cbase + 16u, SKs + sbase + 2u);
        qw_quant_half64(QKV[vbase + i0], QKV[vbase + i1], lane, SV + cbase,       SVs + sbase);
        qw_quant_half64(QKV[vbase + j0], QKV[vbase + j1], lane, SV + cbase + 16u, SVs + sbase + 2u);
    }
}

/* bfloat output variant of qw_prefill_kv_store: reads FP32 QKV, writes rotated Q,
 * rotated K, and raw V to QKV_bf (feeding qw_prefill_attn_nax_dk128) + optional INT8 KV cache.
 * Grid: (QH + KH, P, 1), TG: (32, 1, 1). */
kernel void qw_prefill_kv_store_bf(
    device const float       *QKV    [[buffer(0)]],
    device bfloat            *QKV_bf [[buffer(1)]],
    device char4             *SK     [[buffer(2)]],
    device half              *SKs    [[buffer(3)]],
    device char4             *SV     [[buffer(4)]],
    device half              *SVs    [[buffer(5)]],
    device const float       *Params [[buffer(6)]],
    device const float       *CosTab [[buffer(7)]],
    device const float       *SinTab [[buffer(8)]],
    constant QwPrefillKvArgs &p      [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]])
{
    uint t = tgid.y;
    if (t >= p.P) return;

    bool is_k = tgid.x >= p.QH;
    uint h    = is_k ? (tgid.x - p.QH) : tgid.x;
    uint i0   = lane * 2u, i1 = i0 + 1u;
    uint j0   = i0 + 64u,  j1 = i1 + 64u;

    uint  Qdim = p.QH * 128u;
    uint  Kdim = p.KH * 128u;
    uint  S_in = Qdim + 2u * Kdim;
    ulong row  = (ulong)t * S_in;
    ulong base = is_k ? (row + Qdim + (ulong)h * 128u) : (row + (ulong)h * 128u);

    float a0 = QKV[base + i0], a1 = QKV[base + i1];
    float b0 = QKV[base + j0], b1 = QKV[base + j1];

    float ss  = (a0 * a0 + a1 * a1) + (b0 * b0 + b1 * b1);
    float inv = 1.0f / sqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    uint noff = is_k ? p.kn_off : p.qn_off;
    a0 = (a0 * inv) * Params[noff + i0];
    a1 = (a1 * inv) * Params[noff + i1];
    b0 = (b0 * inv) * Params[noff + j0];
    b1 = (b1 * inv) * Params[noff + j1];

    ulong rbo = (ulong)(p.pos0 + t) * 64ull;
    float c0 = CosTab[rbo + i0], s0 = SinTab[rbo + i0];
    float c1 = CosTab[rbo + i1], s1 = SinTab[rbo + i1];
    float ra0 = a0 * c0 - b0 * s0, rb0 = b0 * c0 + a0 * s0;
    float ra1 = a1 * c1 - b1 * s1, rb1 = b1 * c1 + a1 * s1;

    QKV_bf[base + i0] = (bfloat)ra0; QKV_bf[base + i1] = (bfloat)ra1;
    QKV_bf[base + j0] = (bfloat)rb0; QKV_bf[base + j1] = (bfloat)rb1;

    if (is_k) {
        ulong vbase = row + Qdim + Kdim + (ulong)h * 128u;
        float vi0 = QKV[vbase + i0], vi1 = QKV[vbase + i1];
        float vj0 = QKV[vbase + j0], vj1 = QKV[vbase + j1];
        QKV_bf[vbase + i0] = (bfloat)vi0; QKV_bf[vbase + i1] = (bfloat)vi1;
        QKV_bf[vbase + j0] = (bfloat)vj0; QKV_bf[vbase + j1] = (bfloat)vj1;
        if (p.store_kv != 0u) {
            ulong tok_idx = (((ulong)p.slot * p.dec_layers + p.layer) * p.KH + h) * p.max_tokens + (ulong)(p.pos0 + t);
            ulong cbase   = tok_idx * 32ull;
            ulong sbase   = tok_idx * 4ull;
            qw_quant_half64(ra0, ra1, lane, SK + cbase,       SKs + sbase);
            qw_quant_half64(rb0, rb1, lane, SK + cbase + 16u, SKs + sbase + 2u);
            qw_quant_half64(vi0, vi1, lane, SV + cbase,       SVs + sbase);
            qw_quant_half64(vj0, vj1, lane, SV + cbase + 16u, SVs + sbase + 2u);
        }
    }
}

/* ----------------------------------------------------- qw_prefill_attn --- */
/* Causal GQA FlashAttention (HD == 128) reading packed QKV[T][Q + 2*KV],
 * writing bfloat OutBF[T][Q] (out_bf=1) or FP32 OutF[T][Q] (out_bf=0).
 * Grid: (QH, (T + 15) / 16, 1), TG: (128, 1, 1). */
struct QwPrefillAttnArgs {
    uint  T, QH, KH;
    float scale;
    uint  out_bf;
};

kernel void qw_prefill_attn(
    device const float        *QKV   [[buffer(0)]],
    device float              *OutF  [[buffer(1)]],
    device bfloat             *OutBF [[buffer(2)]],
    constant QwPrefillAttnArgs &p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float4 sQ[16][32];  /* 8,192 B (HD=128 -> 32 float4s) */
    threadgroup float4 sK[32][16];  /* 8,192 B (K [32][16] or V [16][32]) */
    threadgroup float  sS[16][36];  /* 2,304 B */

    uint lx = tid & 7u;
    uint ly = tid >> 3u;
    uint qh = tgid.x;
    uint i0 = tgid.y * 16u;
    if (i0 >= p.T) return;

    uint kh    = qh / (p.QH / p.KH);
    uint Qdim  = p.QH * 128u;
    uint Kdim  = p.KH * 128u;
    uint S_in  = Qdim + 2u * Kdim;
    uint q_ho  = qh * 128u;
    uint k_ho  = Qdim + kh * 128u;
    uint v_ho  = Qdim + Kdim + kh * 128u;
    uint j_end = min(i0 + 16u, p.T);
    uint row_q = i0 + ly;
    uint qi    = (row_q < p.T) ? row_q : (p.T - 1u);

    for (uint d4 = lx; d4 < 32u; d4 += 8u)
        sQ[ly][d4] = *(device const float4 *)(QKV + (ulong)qi * S_in + q_ho + d4 * 4u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_run = -3.402823466e38f, l_run = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint j0 = 0u; j0 < j_end; j0 += 32u) {
        uint nk  = min(j_end - j0, 32u);
        uint jj0 = (j0 + ly < j_end) ? (j0 + ly) : (j_end - 1u);
        uint jj1 = (j0 + ly + 16u < j_end) ? (j0 + ly + 16u) : (j_end - 1u);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint kd4 = 0u; kd4 < 32u; kd4 += 16u) {
            for (uint dd = lx; dd < 16u; dd += 8u) {
                uint off = (kd4 + dd) * 4u;
                sK[ly      ][dd] = *(device const float4 *)(QKV + (ulong)jj0 * S_in + k_ho + off);
                sK[ly + 16u][dd] = *(device const float4 *)(QKV + (ulong)jj1 * S_in + k_ho + off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint dd = 0u; dd < 16u; dd++) {
                float4 qv = sQ[ly][kd4 + dd];
                s0 = f4_dot(qv, sK[lx      ][dd], s0);
                s1 = f4_dot(qv, sK[lx +  8u][dd], s1);
                s2 = f4_dot(qv, sK[lx + 16u][dd], s2);
                s3 = f4_dot(qv, sK[lx + 24u][dd], s3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        uint rq = (row_q < p.T) ? row_q : (p.T - 1u);
        bool v0 = (lx < nk)       && (j0 + lx <= rq);
        bool v1 = (lx +  8u < nk) && (j0 + lx +  8u <= rq);
        bool v2 = (lx + 16u < nk) && (j0 + lx + 16u <= rq);
        bool v3 = (lx + 24u < nk) && (j0 + lx + 24u <= rq);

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

        threadgroup float4 *sV16 = &sK[0][0]; /* 16 * 32 float4s */
        for (uint kc = 0u; kc < nk; kc += 16u) {
            uint nkc = min(nk - kc, 16u);
            uint jv  = (j0 + kc + ly < j_end) ? (j0 + kc + ly) : (j_end - 1u);
            for (uint d4 = lx; d4 < 32u; d4 += 8u)
                sV16[ly * 32u + d4] = *(device const float4 *)(QKV + (ulong)jv * S_in + v_ho + d4 * 4u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint k = 0u; k < nkc; k++) {
                float w = sS[ly][kc + k];
                o0 = fma(w, sV16[k * 32u + lx      ], o0);
                o1 = fma(w, sV16[k * 32u + lx +  8u], o1);
                o2 = fma(w, sV16[k * 32u + lx + 16u], o2);
                o3 = fma(w, sV16[k * 32u + lx + 24u], o3);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        l_run = l_run * alpha + lt;
        m_run = mn;
    }

    if (row_q < p.T) {
        float inv = 1.0f / l_run;
        store_attn_blk4(o0, inv, row_q, Qdim, q_ho, 0u, lx, 128u, p.out_bf, OutF, OutBF);
        store_attn_blk4(o1, inv, row_q, Qdim, q_ho, 1u, lx, 128u, p.out_bf, OutF, OutBF);
        store_attn_blk4(o2, inv, row_q, Qdim, q_ho, 2u, lx, 128u, p.out_bf, OutF, OutBF);
        store_attn_blk4(o3, inv, row_q, Qdim, q_ho, 3u, lx, 128u, p.out_bf, OutF, OutBF);
    }
}

/* Causal GQA direct device-bfloat NAX FlashAttention (HD=128) for Qwen3 prefill & align.
 * Grid: (QH, (T + 31) / 32, 1), TG: (64, 1, 1) (2 simdgroups/TG). */
kernel void qw_prefill_attn_nax_dk128(
    device bfloat            *QKV_bf [[buffer(0)]],
    device bfloat            *OutBF  [[buffer(1)]],
    constant QwPrefillAttnArgs &p    [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float  sS[32 * 32];
    threadgroup bfloat sP[32 * 32];
    threadgroup float  sM[32], sL[32], sAlpha[32];

    const uint qh = tgid.x;
    const uint i0 = tgid.y * 32u;
    if (i0 >= p.T) return;

    const uint kh    = qh / (p.QH / p.KH);
    const uint Qdim  = p.QH * 128u;
    const uint Kdim  = p.KH * 128u;
    const uint S_in  = Qdim + 2u * Kdim;
    const uint q_ho  = qh * 128u;
    const uint k_ho  = Qdim + kh * 128u;
    const uint v_ho  = Qdim + Kdim + kh * 128u;
    const uint j_end = min(i0 + 32u, p.T);

    if (tid < 32u) { sM[tid] = -3.402823466e38f; sL[tid] = 0.0f; }

    auto tQKV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        QKV_bf, dextents<int32_t, 2>((int)S_in, (int)p.T));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tS = tensor<threadgroup float,  extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());

    constexpr auto qk_desc = matmul2d_descriptor(32, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<2>> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(32, 128, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<2>> pv_op;

    auto o_acc = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tQKV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) o_acc[i] = 0.0f;

    const uint sg = tid >> 5u, lane = tid & 31u;
    const bool full_q = (i0 + 32u <= p.T);

    for (uint j0 = 0u; j0 < j_end; j0 += 32u) {
        const uint nk = min(j_end - j0, 32u);
        auto s_acc = qk_op.template get_destination_cooperative_tensor<decltype(tQKV), decltype(tQKV), float>();
        if (full_q && j0 + 32u <= p.T) {
            auto sQ = tQKV.template slice<128, 32>((int)q_ho, (int)i0);
            auto sK = tQKV.template slice<128, 32>((int)k_ho, (int)j0);
            qk_op.run(sQ, sK, s_acc);
        } else {
            auto sQ = tQKV.slice((int)q_ho, (int)i0);
            auto sK = tQKV.slice((int)k_ho, (int)j0);
            qk_op.run(sQ, sK, s_acc);
        }
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < 32u; r += 2u) {
            uint rq  = min(i0 + r, p.T - 1u);
            bool ok  = (lane < nk) && (j0 + lane <= rq);
            float sc = ok ? (sS[r * 32u + lane] * p.scale) : -3.402823466e38f;
            float mt = simd_max(sc);
            float mp = sM[r];
            float mn = fmax(mp, mt);
            float al = (j0 > 0u) ? mtl_expf(mp - mn) : 0.0f;
            float ex = ok ? mtl_expf(sc - mn) : 0.0f;
            float lt = simd_sum(ex);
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

        if (j0 + 32u <= p.T) {
            auto sV = tQKV.template slice<128, 32>((int)v_ho, (int)j0);
            pv_op.run(tP, sV, o_acc);
        } else {
            auto sV = tQKV.slice((int)v_ho, (int)j0);
            pv_op.run(tP, sV, o_acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
        if (o_acc.is_valid_element(i)) {
            auto ix  = o_acc.get_multidimensional_index(i);
            uint col = (uint)ix[0], row = (uint)ix[1];
            if (i0 + row < p.T) {
                float inv = 1.0f / sL[row];
                OutBF[(ulong)(i0 + row) * (ulong)Qdim + (ulong)(q_ho + col)] = (bfloat)(o_acc[i] * inv);
            }
        }
    }
}

/* ----------------------------------------------- qw_dec_self_kv_store --- */
/* 1-simdgroup per-head QK-RMSNorm + exact RoPE on packed QKV[n_run][Q+2*KV]:
 * writes rotated Q -> OutQ[n_run][Q], quantizes rotated K and raw V to
 * per-block (qb=32) INT8 in (SK, SKs) / (SV, SVs) at (Slots[t], layer, kh, Pos[t]).
 * Grid: (QH + KH, n_run, 1), TG: (32, 1, 1). */
struct QwDecSelfKvArgs {
    uint  layer, dec_layers, QH, KH, max_tokens, qn_off, kn_off;
    float eps;
};

kernel void qw_dec_self_kv_store(
    device const float      *QKV    [[buffer(0)]],
    device float            *OutQ   [[buffer(1)]],
    device char4            *SK     [[buffer(2)]],
    device half             *SKs    [[buffer(3)]],
    device char4            *SV     [[buffer(4)]],
    device half             *SVs    [[buffer(5)]],
    device const float      *Params [[buffer(6)]],
    device const float      *CosTab [[buffer(7)]],
    device const float      *SinTab [[buffer(8)]],
    device const uint       *Slots  [[buffer(9)]],
    device const uint       *Pos    [[buffer(10)]],
    constant QwDecSelfKvArgs &p     [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]])
{
    uint t    = tgid.y;
    bool is_k = tgid.x >= p.QH;
    uint h    = is_k ? (tgid.x - p.QH) : tgid.x;
    uint i0   = lane * 2u, i1 = i0 + 1u;
    uint j0   = i0 + 64u,  j1 = i1 + 64u;

    uint  Qdim = p.QH * 128u;
    uint  Kdim = p.KH * 128u;
    uint  S_in = Qdim + 2u * Kdim;
    ulong row  = (ulong)t * S_in;
    ulong base = is_k ? (row + Qdim + (ulong)h * 128u) : (row + (ulong)h * 128u);

    float a0 = QKV[base + i0], a1 = QKV[base + i1];
    float b0 = QKV[base + j0], b1 = QKV[base + j1];

    float ss  = (a0 * a0 + a1 * a1) + (b0 * b0 + b1 * b1);
    float inv = 1.0f / sqrt(simd_sum(ss) * (1.0f / 128.0f) + p.eps);

    uint noff = is_k ? p.kn_off : p.qn_off;
    a0 = (a0 * inv) * Params[noff + i0];
    a1 = (a1 * inv) * Params[noff + i1];
    b0 = (b0 * inv) * Params[noff + j0];
    b1 = (b1 * inv) * Params[noff + j1];

    uint  pos = Pos[t];
    ulong rbo = (ulong)pos * 64ull;
    float c0 = CosTab[rbo + i0], s0 = SinTab[rbo + i0];
    float c1 = CosTab[rbo + i1], s1 = SinTab[rbo + i1];
    float ra0 = a0 * c0 - b0 * s0, rb0 = b0 * c0 + a0 * s0;
    float ra1 = a1 * c1 - b1 * s1, rb1 = b1 * c1 + a1 * s1;

    if (!is_k) {
        ulong ob = (ulong)t * Qdim + (ulong)h * 128u;
        OutQ[ob + i0] = ra0; OutQ[ob + i1] = ra1;
        OutQ[ob + j0] = rb0; OutQ[ob + j1] = rb1;
    } else {
        uint  slot    = Slots[t];
        ulong vbase   = row + Qdim + Kdim + (ulong)h * 128u;
        ulong tok_idx = (((ulong)slot * p.dec_layers + p.layer) * p.KH + h) * p.max_tokens + (ulong)pos;
        ulong cbase   = tok_idx * 32ull;
        ulong sbase   = tok_idx * 4ull;
        qw_quant_half64(ra0, ra1, lane, SK + cbase,       SKs + sbase);
        qw_quant_half64(rb0, rb1, lane, SK + cbase + 16u, SKs + sbase + 2u);
        qw_quant_half64(QKV[vbase + i0], QKV[vbase + i1], lane, SV + cbase,       SVs + sbase);
        qw_quant_half64(QKV[vbase + j0], QKV[vbase + j1], lane, SV + cbase + 16u, SVs + sbase + 2u);
    }
}

/* -------------------------------------------------- qw_dec_self_attn --- */
/* GQA-grouped (QH == 2 * KH, HD == 128) batched FlashDecoding over qb=32 INT8
 * self-KV cache with dynamic Split-K (n_splits = 1..8).
 *   n_splits == 1: writes OutBF (out_bf=1) or OutF (out_bf=0) directly
 *   n_splits >  1: writes partials (o[128], m, l) into Part for qw_dec_self_attn_reduce
 * Grid: (KH, n_run, n_splits), TG: (256, 1, 1). */
struct QwDecSelfAttnArgs {
    uint  layer, dec_layers, QH, KH, max_tokens, n_splits;
    float scale;
    uint  out_bf;
};

kernel void qw_dec_self_attn(
    device const float        *Q     [[buffer(0)]],
    device const char4        *SK    [[buffer(1)]],
    device const half         *SKs   [[buffer(2)]],
    device const char4        *SV    [[buffer(3)]],
    device const half         *SVs   [[buffer(4)]],
    device float              *OutF  [[buffer(5)]],
    device bfloat             *OutBF [[buffer(6)]],
    device float              *Part  [[buffer(7)]],
    device const uint         *Slots [[buffer(8)]],
    device const uint         *Pos   [[buffer(9)]],
    constant QwDecSelfAttnArgs &p    [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float  s_m[2][8];
    threadgroup float  s_l[2][8];
    threadgroup float4 s_o[2][8][32];

    uint kh   = tgid.x;
    uint t    = tgid.y;
    uint sp   = tgid.z;
    uint sg   = tid >> 5u;
    uint lane = tid & 31u;
    uint blk  = lane >> 3u; /* 0..3 */

    uint slot = Slots[t];
    uint n_kv = Pos[t] + 1u;
    uint qh0  = kh * 2u;
    uint qh1  = qh0 + 1u;

    uint j_beg = 0u, j_end = n_kv;
    if (p.n_splits > 1u) {
        uint chunk = (n_kv + p.n_splits - 1u) / p.n_splits;
        chunk = (chunk + 15u) & ~15u;
        j_beg = sp * chunk;
        j_end = min(j_beg + chunk, n_kv);
        if (j_beg >= j_end) {
            if (sg < 2u) {
                uint  qh    = qh0 + sg;
                ulong pbase = ((ulong)(t * p.QH + qh) * p.n_splits + sp) * 130ull;
                Part[pbase + lane * 4u + 0u] = 0.0f;
                Part[pbase + lane * 4u + 1u] = 0.0f;
                Part[pbase + lane * 4u + 2u] = 0.0f;
                Part[pbase + lane * 4u + 3u] = 0.0f;
                if (lane == 0u) {
                    Part[pbase + 128u] = -3.402823466e38f;
                    Part[pbase + 129u] = 0.0f;
                }
            }
            return;
        }
    }

    uint  Qdim = p.QH * 128u;
    ulong qb0  = (ulong)t * Qdim + (ulong)qh0 * 128u + lane * 4u;
    ulong qb1  = (ulong)t * Qdim + (ulong)qh1 * 128u + lane * 4u;
    float4 qa  = *(device const float4 *)(Q + qb0);
    float4 qb  = *(device const float4 *)(Q + qb1);

    ulong hbase = (((ulong)slot * p.dec_layers + p.layer) * p.KH + kh) * p.max_tokens;
    ulong cbase = hbase * 32ull;
    ulong sbase = hbase * 4ull;

    float ma = -3.402823466e38f, la = 0.0f;
    float mb = -3.402823466e38f, lb = 0.0f;
    float4 oa = float4(0.0f), ob = float4(0.0f);

    for (uint j = j_beg + sg; j < j_end; j += 8u) {
        char4 kq  = SK[cbase + (ulong)j * 32ull + lane];
        float ksc = (float)SKs[sbase + (ulong)j * 4ull + blk];
        float4 kf = float4(kq);

        float sa = simd_sum(dot(qa, kf) * ksc) * p.scale;
        float sb = simd_sum(dot(qb, kf) * ksc) * p.scale;

        float mna = fmax(ma, sa);
        float mnb = fmax(mb, sb);
        float aa  = (j >= j_beg + 8u) ? mtl_expf(ma - mna) : 0.0f;
        float ab  = (j >= j_beg + 8u) ? mtl_expf(mb - mnb) : 0.0f;
        float wa  = mtl_expf(sa - mna);
        float wb  = mtl_expf(sb - mnb);

        char4 vq  = SV[cbase + (ulong)j * 32ull + lane];
        float vsc = (float)SVs[sbase + (ulong)j * 4ull + blk];
        float4 vf = float4(vq);

        oa = fma(float4(wa * vsc), vf, oa * aa);
        la = fma(la, aa, wa);
        ma = mna;

        ob = fma(float4(wb * vsc), vf, ob * ab);
        lb = fma(lb, ab, wb);
        mb = mnb;
    }

    if (lane == 0u) {
        s_m[0][sg] = ma; s_l[0][sg] = la;
        s_m[1][sg] = mb; s_l[1][sg] = lb;
    }
    s_o[0][sg][lane] = oa;
    s_o[1][sg][lane] = ob;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        uint g  = sg;
        uint qh = qh0 + g;
        float m_all = s_m[g][0];
        #pragma clang loop unroll(full)
        for (uint w = 1u; w < 8u; w++) m_all = fmax(m_all, s_m[g][w]);
        float l_all = 0.0f;
        float4 rv   = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; w++) {
            if (s_l[g][w] > 0.0f) {
                float sc = mtl_expf(s_m[g][w] - m_all);
                l_all = fma(s_l[g][w], sc, l_all);
                rv    = fma(float4(sc), s_o[g][w][lane], rv);
            }
        }
        if (p.n_splits == 1u) {
            float4 y = rv * (1.0f / l_all);
            ulong obase = (ulong)t * Qdim + (ulong)qh * 128u + lane * 4u;
            if (p.out_bf) {
                OutBF[obase + 0u] = (bfloat)y.x; OutBF[obase + 1u] = (bfloat)y.y;
                OutBF[obase + 2u] = (bfloat)y.z; OutBF[obase + 3u] = (bfloat)y.w;
            } else {
                *(device float4 *)(OutF + obase) = y;
            }
        } else {
            ulong pbase = ((ulong)(t * p.QH + qh) * p.n_splits + sp) * 130ull;
            Part[pbase + lane * 4u + 0u] = rv.x;
            Part[pbase + lane * 4u + 1u] = rv.y;
            Part[pbase + lane * 4u + 2u] = rv.z;
            Part[pbase + lane * 4u + 3u] = rv.w;
            if (lane == 0u) {
                Part[pbase + 128u] = m_all;
                Part[pbase + 129u] = l_all;
            }
        }
    }
}

/* --------------------------------------------- qw_dec_self_attn_reduce --- */
/* 1-simdgroup-per-head Split-K reduction -> OutBF (out_bf=1) or OutF (0).
 * Grid: (QH, n_run, 1), TG: (32, 1, 1). */
struct QwDecReduceArgs {
    uint QH, n_splits, out_bf;
};

kernel void qw_dec_self_attn_reduce(
    device const float     *Part  [[buffer(0)]],
    device float           *OutF  [[buffer(1)]],
    device bfloat          *OutBF [[buffer(2)]],
    constant QwDecReduceArgs &p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]])
{
    uint  qh   = tgid.x;
    uint  t    = tgid.y;
    ulong base = (ulong)(t * p.QH + qh) * p.n_splits * 130ull;

    float m_all = -3.402823466e38f;
    for (uint sp = 0u; sp < p.n_splits; sp++)
        m_all = fmax(m_all, Part[base + (ulong)sp * 130ull + 128u]);

    float l_all = 0.0f;
    float4 rv   = float4(0.0f);
    for (uint sp = 0u; sp < p.n_splits; sp++) {
        ulong pb = base + (ulong)sp * 130ull;
        float lp = Part[pb + 129u];
        if (lp > 0.0f) {
            float sc = mtl_expf(Part[pb + 128u] - m_all);
            l_all = fma(lp, sc, l_all);
            float4 pv = float4(Part[pb + lane * 4u + 0u], Part[pb + lane * 4u + 1u],
                               Part[pb + lane * 4u + 2u], Part[pb + lane * 4u + 3u]);
            rv = fma(float4(sc), pv, rv);
        }
    }
    float4 y = rv * (1.0f / l_all);
    ulong obase = (ulong)t * (p.QH * 128u) + (ulong)qh * 128u + lane * 4u;
    if (p.out_bf) {
        OutBF[obase + 0u] = (bfloat)y.x; OutBF[obase + 1u] = (bfloat)y.y;
        OutBF[obase + 2u] = (bfloat)y.z; OutBF[obase + 3u] = (bfloat)y.w;
    } else {
        *(device float4 *)(OutF + obase) = y;
    }
}

/* ------------------------------------------------------ qw_gather_rows --- */
/* Gather N rows of width H from InH[Idx[i]] into OutH[i].
 * Grid: (N, 1, 1), TG: (256, 1, 1). */
struct QwGatherArgs {
    uint N, H;
};

kernel void qw_gather_rows(
    device const float   *InH  [[buffer(0)]],
    device const uint    *Idx  [[buffer(1)]],
    device float         *OutH [[buffer(2)]],
    constant QwGatherArgs &p   [[buffer(3)]],
    uint i   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (i >= p.N) return;
    ulong src = (ulong)Idx[i] * p.H;
    ulong dst = (ulong)i * p.H;
    for (uint d = tid; d < p.H; d += 256u)
        OutH[dst + d] = InH[src + d];
}

/* -------------------------------------------------- qw_argmax_strided --- */
/* Exact first-maximum argmax over Logits[n_run][n_classes] with row stride lstride.
 * Grid: (n_run, 1, 1), TG: (256, 1, 1). */
struct QwArgmaxArgs {
    uint n_run, lstride, n_classes;
};

kernel void qw_argmax_strided(
    device const float   *Logits  [[buffer(0)]],
    device uint          *OutToks [[buffer(1)]],
    constant QwArgmaxArgs &p      [[buffer(2)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    if (t >= p.n_run) return;

    uint sg   = tid >> 5u;
    uint lane = tid & 31u;
    device const float *row = Logits + (ulong)t * p.lstride;

    float bv = -3.402823466e38f;
    uint  bi = 0xffffffffu;
    bool has = false;

    if ((p.lstride & 3u) == 0u) {
        uint n4 = p.n_classes >> 2u;
        device const float4 *row4 = (device const float4 *)row;
        for (uint q = tid; q < n4; q += 256u) {
            float4 v = row4[q];
            uint base = q << 2u;
            if (!has || v.x > bv) { bv = v.x; bi = base + 0u; has = true; }
            if (v.y > bv)         { bv = v.y; bi = base + 1u; }
            if (v.z > bv)         { bv = v.z; bi = base + 2u; }
            if (v.w > bv)         { bv = v.w; bi = base + 3u; }
        }
        uint tail = n4 << 2u;
        for (uint i = tail + tid; i < p.n_classes; i += 256u) {
            float v = row[i];
            if (!has || v > bv) { bv = v; bi = i; has = true; }
        }
    } else {
        for (uint i = tid; i < p.n_classes; i += 256u) {
            float v = row[i];
            if (!has || v > bv) { bv = v; bi = i; has = true; }
        }
    }

    #pragma clang loop unroll(full)
    for (uint off = 16u; off > 0u; off >>= 1u) {
        float ov = simd_shuffle_xor(bv, off);
        uint  oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov; bi = oi;
        }
    }
    if (lane == 0u) { s_v[sg] = bv; s_i[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float fv = s_v[0];
        uint  fi = s_i[0];
        for (uint w = 1u; w < 8u; w++) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
                fv = s_v[w]; fi = s_i[w];
            }
        }
        OutToks[t] = fi;
    }
}
