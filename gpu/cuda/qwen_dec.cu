/* Qwen3-ASR and Qwen3-ForcedAligner decoder CUDA kernels (sm_80+, PTX 7.0).
 *
 * Reuses dec_embed_step, dec_gemm_q8*, dec_self_kv_store, dec_argmax,
 * layernorm (RMSNorm+Q8), cohere_swiglu, and gemm_q8_mma_* from the shared
 * bundle, and adds Qwen3's prompt splicing, causal GQA TF32 prefill attention,
 * GQA-grouped (G=2) batched decode attention, and aligner timestamp gather:
 *
 *   qw_embed_prompt            : gather Q8/F32 embeddings, splice audio frames, compute RoPE
 *   qw_prefill_kv_store        : per-head QK-RMSNorm + RoPE in-place + optional KV cache append
 *   qw_prefill_attn_tf32_dk128 : 1-warp sm_80+ TF32 causal GQA FlashAttention + fused Q8 epilogue
 *   qw_dec_self_attn_g2        : 8-warp GQA-grouped (G=2, HD=128) FlashDecoding + fused Q8 epilogue
 *   qw_gather_rows             : gather timestamp hidden rows for ForcedAligner head
 */
#include "cu_defs.cuh"

static __device__ inline float qw_warp_sum_f32(float v) {
    v = add_rn(v, shfl_bfly_f32(v, 16u));
    v = add_rn(v, shfl_bfly_f32(v,  8u));
    v = add_rn(v, shfl_bfly_f32(v,  4u));
    v = add_rn(v, shfl_bfly_f32(v,  2u));
    v = add_rn(v, shfl_bfly_f32(v,  1u));
    return v;
}

static __device__ inline float qw_lane4_max(float v) {
    v = fmaxf_cu(v, shfl_bfly_f32(v, 2u));
    v = fmaxf_cu(v, shfl_bfly_f32(v, 1u));
    return v;
}

static __device__ inline float qw_lane4_sum(float v) {
    v = add_rn(v, shfl_bfly_f32(v, 2u));
    v = add_rn(v, shfl_bfly_f32(v, 1u));
    return v;
}

static __device__ inline void qw_mma_tf32_acc(
    float &d0, float &d1, float &d2, float &d3,
    u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

/* ----------------------------------------------------- qw_embed_prompt --- */
/* Embed P prompt tokens into OutH[P][H], splicing Audio[AudioIdx[t]] where
 * AudioIdx[t] != 0xFFFFFFFFu, and compute exact RoPE cos/sin for pos0 + t.
 * Grid: (P, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void qw_embed_prompt(
    const u32 *W, const float *F,
    const u32 *Prompt, const u32 *AudioIdx, const float *Audio,
    float *OutH, float *OutCos, float *OutSin,
    u32 P, u32 H, u32 HD, u32 pos0,
    u32 emb_w_off, u32 emb_ws_off, u32 rope_off, u32 is_f32)
{
    u32 t   = cta_x();
    u32 tid = tid_x();
    if (t >= P) return;

    u32 aidx = AudioIdx[t];
    u32 h2   = HD >> 1u;

    if (aidx != 0xFFFFFFFFu) {
        u64 dst = (u64)t * H;
        u64 src = (u64)aidx * H;
        for (u32 i = tid; i < H; i += 256u)
            OutH[dst + i] = Audio[src + i];
    } else if (!is_f32) {
        u32 tok   = Prompt[t];
        u32 H4    = H >> 2u;
        u32 panel = tok >> 4u;
        u32 rloc  = tok & 15u;
        float sc  = F[emb_ws_off + tok];
        u64 pbase = (u64)emb_w_off + (u64)panel * H4 * 16u + rloc;
        u64 ob0   = (u64)t * H;
        for (u32 g = tid; g < H4; g += 256u) {
            u32 pk = W[pbase + (u64)g * 16u];
            i32 q0 = (i32)(pk << 24u) >> 24;
            i32 q1 = (i32)(pk << 16u) >> 24;
            i32 q2 = (i32)(pk <<  8u) >> 24;
            i32 q3 = (i32)pk >> 24;
            u64 ob = ob0 + (u64)g * 4u;
            OutH[ob + 0u] = mul_rn((float)q0, sc);
            OutH[ob + 1u] = mul_rn((float)q1, sc);
            OutH[ob + 2u] = mul_rn((float)q2, sc);
            OutH[ob + 3u] = mul_rn((float)q3, sc);
        }
    } else {
        u32 tok = Prompt[t];
        u64 dst = (u64)t * H;
        u64 src = (u64)emb_ws_off + (u64)tok * H;
        for (u32 i = tid; i < H; i += 256u)
            OutH[dst + i] = F[src + i];
    }

    if (tid < h2) {
        float ang = mul_rn((float)(pos0 + t), F[rope_off + tid]);
        float s, c;
        cu_sincosf(ang, &s, &c);
        OutSin[(u64)t * h2 + tid] = s;
        OutCos[(u64)t * h2 + tid] = c;
    }
}

/* 1-warp (zero smem, zero bar.sync) per-block qb=32 INT8 quantization of
 * 64 contiguous head elements held as 2 floats/lane (lanes 0..15 = blk 0,
 * lanes 16..31 = blk 1). Writes 16 u32s (64 int8) to dst_q16 and 1 u32
 * (2x f16 scales) to dst_s1. */
static __device__ inline void qw_quant_half64(
    float v0, float v1, u32 lane, u32 *dst_q16, u32 *dst_s1)
{
    u32 bad = (is_nonfinite(v0) || is_nonfinite(v1)) ? 1u : 0u;
    float m = bad ? 0.0f : fmaxf_cu(fabsf_cu(v0), fabsf_cu(v1));
    m = fmaxf_cu(m, shfl_bfly_f32(m, 8u)); bad |= shfl_bfly_u32(bad, 8u);
    m = fmaxf_cu(m, shfl_bfly_f32(m, 4u)); bad |= shfl_bfly_u32(bad, 4u);
    m = fmaxf_cu(m, shfl_bfly_f32(m, 2u)); bad |= shfl_bfly_u32(bad, 2u);
    m = fmaxf_cu(m, shfl_bfly_f32(m, 1u)); bad |= shfl_bfly_u32(bad, 1u);

    float min_amax = bits_to_f32(0x03000000u);
    u32 p2 = 0u;
    float d = 0.0f;
    if (!bad && m >= min_amax) {
        d = div_rn(m, 127.0f);
        float id = div_rn(127.0f, m);
        i32 q0 = clamp_i32(rni_s32(mul_rn(v0, id)), -127, 127);
        i32 q1 = clamp_i32(rni_s32(mul_rn(v1, id)), -127, 127);
        p2 = ((u32)q0 & 0xFFu) | (((u32)q1 & 0xFFu) << 8u);
    }
    u32 p4 = p2 | (shfl_bfly_u32(p2, 1u) << 16u);
    if ((lane & 1u) == 0u)
        dst_q16[lane >> 1u] = p4;
    float d_hi = shfl_bfly_f32(d, 16u);
    if (lane == 0u)
        *dst_s1 = pack_f16x2(d, d_hi);
}

/* ------------------------------------------------- qw_prefill_kv_store --- */
/* 1-warp (zero smem, zero bar.sync) per-head QK-RMSNorm + RoPE in-place on
 * Q[P][QH*128] and K[P][KH*128]; when SK != NULL, also append rotated K and
 * raw V as per-block (qb=32) INT8 (32 u32s = 128 B + 2 u32s = 4x f16 scales)
 * into (SK, SKs) / (SV, SVs) at (slot, layer, kh, pos0+t).
 * Grid: (QH + KH, P, 1), Block: (32, 1, 1). */
extern "C" __global__ void qw_prefill_kv_store(
    float *Q, float *K, const float *V,
    u32 *SK, u32 *SKs, u32 *SV, u32 *SVs, const float *Params,
    const float *CosR, const float *SinR,
    u32 P, u32 slot, u32 layer, u32 dec_layers,
    u32 QH, u32 KH, u32 HD, u32 max_tokens, u32 pos0,
    u32 qn_off, u32 kn_off, float eps)
{
    (void)HD;
    u32 wg_x = cta_x();
    u32 t    = cta_y();
    if (t >= P) return;

    bool is_k = wg_x >= QH;
    u32  h    = is_k ? (wg_x - QH) : wg_x;
    u32  lane = tid_x(); /* 0..31 -> dims i0=lane*2, i1=i0+1, j0=i0+64, j1=i1+64 */
    u32  i0   = lane * 2u, i1 = i0 + 1u;
    u32  j0   = i0 + 64u,  j1 = i1 + 64u;

    u64 Qdim = (u64)QH * 128ull;
    u64 Kdim = (u64)KH * 128ull;
    u64 base = is_k ? ((u64)t * Kdim + (u64)h * 128ull) : ((u64)t * Qdim + (u64)h * 128ull);

    const float *src = is_k ? K : Q;
    float a0 = src[base + i0], a1 = src[base + i1];
    float b0 = src[base + j0], b1 = src[base + j1];

    float ss = add_rn(add_rn(mul_rn(a0, a0), mul_rn(a1, a1)),
                      add_rn(mul_rn(b0, b0), mul_rn(b1, b1)));
    ss = qw_warp_sum_f32(ss);
    float inv = div_rn(1.0f, sqrt_rn(add_rn(div_rn(ss, 128.0f), eps)));

    u32 noff = is_k ? kn_off : qn_off;
    a0 = mul_rn(mul_rn(a0, inv), Params[noff + i0]);
    a1 = mul_rn(mul_rn(a1, inv), Params[noff + i1]);
    b0 = mul_rn(mul_rn(b0, inv), Params[noff + j0]);
    b1 = mul_rn(mul_rn(b1, inv), Params[noff + j1]);

    u64 rb_off = (u64)t * 64ull;
    float c0 = CosR[rb_off + i0], s0 = SinR[rb_off + i0];
    float c1 = CosR[rb_off + i1], s1 = SinR[rb_off + i1];
    float ra0 = sub_rn(mul_rn(a0, c0), mul_rn(b0, s0));
    float rb0 = add_rn(mul_rn(b0, c0), mul_rn(a0, s0));
    float ra1 = sub_rn(mul_rn(a1, c1), mul_rn(b1, s1));
    float rb1 = add_rn(mul_rn(b1, c1), mul_rn(a1, s1));

    if (!is_k) {
        Q[base + i0] = ra0; Q[base + i1] = ra1;
        Q[base + j0] = rb0; Q[base + j1] = rb1;
    } else {
        K[base + i0] = ra0; K[base + i1] = ra1;
        K[base + j0] = rb0; K[base + j1] = rb1;
        if (SK) {
            u64 tok_idx = (((u64)slot * dec_layers + layer) * KH + h) * max_tokens + (u64)(pos0 + t);
            u64 cbase = tok_idx * 32ull;
            u64 sbase = tok_idx * 2ull;
            qw_quant_half64(ra0, ra1, lane, SK + cbase,       SKs + sbase);
            qw_quant_half64(rb0, rb1, lane, SK + cbase + 16u, SKs + sbase + 1u);
            qw_quant_half64(V[base + i0], V[base + i1], lane, SV + cbase,       SVs + sbase);
            qw_quant_half64(V[base + j0], V[base + j1], lane, SV + cbase + 16u, SVs + sbase + 1u);
        }
    }
}

/* ----------------------------------------------- qw_dec_self_kv_store --- */
/* 1-warp (zero smem, zero bar.sync) per-head QK-RMSNorm + RoPE on Q[n_run][QH*128]
 * and K[n_run][KH*128], writing rotated K and raw V as per-block (qb=32) INT8
 * into (SK, SKs) / (SV, SVs) at (Slots[t], layer, kh, Pos[t]).
 * Grid: (QH + KH, n_run, 1), Block: (32, 1, 1). */
extern "C" __global__ void qw_dec_self_kv_store(
    float *Q, const float *K, const float *V,
    u32 *SK, u32 *SKs, u32 *SV, u32 *SVs, const float *Params,
    const float *CosR, const float *SinR,
    const u32 *Slots, const u32 *Pos,
    u32 layer, u32 dec_layers, u32 QH, u32 KH, u32 max_tokens,
    u32 qn_off, u32 kn_off, float eps)
{
    u32  wg_x = cta_x();
    u32  t    = cta_y();
    bool is_k = wg_x >= QH;
    u32  h    = is_k ? (wg_x - QH) : wg_x;
    u32  lane = tid_x();
    u32  i0   = lane * 2u, i1 = i0 + 1u;
    u32  j0   = i0 + 64u,  j1 = i1 + 64u;

    u64 Qdim = (u64)QH * 128ull;
    u64 Kdim = (u64)KH * 128ull;
    u64 base = is_k ? ((u64)t * Kdim + (u64)h * 128ull) : ((u64)t * Qdim + (u64)h * 128ull);

    const float *src = is_k ? K : Q;
    float a0 = src[base + i0], a1 = src[base + i1];
    float b0 = src[base + j0], b1 = src[base + j1];

    float ss = add_rn(add_rn(mul_rn(a0, a0), mul_rn(a1, a1)),
                      add_rn(mul_rn(b0, b0), mul_rn(b1, b1)));
    ss = qw_warp_sum_f32(ss);
    float inv = div_rn(1.0f, sqrt_rn(add_rn(div_rn(ss, 128.0f), eps)));

    u32 noff = is_k ? kn_off : qn_off;
    a0 = mul_rn(mul_rn(a0, inv), Params[noff + i0]);
    a1 = mul_rn(mul_rn(a1, inv), Params[noff + i1]);
    b0 = mul_rn(mul_rn(b0, inv), Params[noff + j0]);
    b1 = mul_rn(mul_rn(b1, inv), Params[noff + j1]);

    u64 rb_off = (u64)t * 64ull;
    float c0 = CosR[rb_off + i0], s0 = SinR[rb_off + i0];
    float c1 = CosR[rb_off + i1], s1 = SinR[rb_off + i1];
    float ra0 = sub_rn(mul_rn(a0, c0), mul_rn(b0, s0));
    float rb0 = add_rn(mul_rn(b0, c0), mul_rn(a0, s0));
    float ra1 = sub_rn(mul_rn(a1, c1), mul_rn(b1, s1));
    float rb1 = add_rn(mul_rn(b1, c1), mul_rn(a1, s1));

    if (!is_k) {
        Q[base + i0] = ra0; Q[base + i1] = ra1;
        Q[base + j0] = rb0; Q[base + j1] = rb1;
    } else {
        u32 slot = Slots[t];
        u32 pos  = Pos[t];
        u64 tok_idx = (((u64)slot * dec_layers + layer) * KH + h) * max_tokens + (u64)pos;
        u64 cbase = tok_idx * 32ull;
        u64 sbase = tok_idx * 2ull;
        qw_quant_half64(ra0, ra1, lane, SK + cbase,       SKs + sbase);
        qw_quant_half64(rb0, rb1, lane, SK + cbase + 16u, SKs + sbase + 1u);
        qw_quant_half64(V[base + i0], V[base + i1], lane, SV + cbase,       SVs + sbase);
        qw_quant_half64(V[base + j0], V[base + j1], lane, SV + cbase + 16u, SVs + sbase + 1u);
    }
}

/* ------------------------------------------- qw_prefill_attn_tf32_dk128 --- */
/* 1-warp sm_80+ TF32 Tensor Core causal GQA FlashAttention (HD == 128) with
 * cp.async16 double-buffered sK/sV (16 KB smem, zero bar.sync) and optional
 * fused PK_Q8 qb=32 epilogue directly into (Au, Ad).
 * Grid: (QH, (T + 15) / 16, 1), Block: (32, 1, 1). */
extern "C" __global__ void qw_prefill_attn_tf32_dk128(
    const float *Q, const float *K, const float *V,
    float *Out, u32 *Au, float *Ad,
    u32 T, u32 QH, u32 KH, float scale)
{
    __shared__ float sK[16][128];
    __shared__ float sV[16][128];

    u32 lane  = tid_x();        /* 0..31 */
    u32 gid   = lane >> 2u;     /* 0..7 */
    u32 tig   = lane & 3u;      /* 0..3 */
    u32 lane8 = lane & 7u;
    u32 grp   = lane >> 3u;     /* 0..3 */
    u32 qh    = cta_x();
    u32 i0    = cta_y() * 16u;
    if (i0 >= T) return;

    u32 kh    = qh / (QH / KH);
    u32 Qdim  = QH * 128u;
    u32 Kdim  = KH * 128u;
    u32 q_ho  = qh * 128u;
    u32 k_ho  = kh * 128u;
    u32 nb_q  = QH * 4u;
    u32 j_end = (i0 + 16u < T) ? (i0 + 16u) : T;

    u64 gK = cvta_global_u64(K);
    u64 gV = cvta_global_u64(V);
    u32 sk_base = cvta_shared_u32(&sK[0][0]);
    u32 sv_base = cvta_shared_u32(&sV[0][0]);

    auto load_tile16 = [&](u32 dst_base, u64 gSrc, u32 j0) {
        u32 c4 = lane;
        #pragma unroll 4
        for (u32 r = 0u; r < 16u; r++) {
            u32 rg  = (j0 + r < T) ? (j0 + r) : (T - 1u);
            u32 swc = c4 ^ ((r & 3u) << 1u);
            cp_async16(dst_base + (r * 128u + swc * 4u) * 4u,
                       gSrc + (((u64)rg * Kdim + k_ho + c4 * 4u) << 2u));
        }
        cp_async_commit();
    };

    /* Prefetch K[0..15] while Q loads into registers */
    load_tile16(sk_base, gK, 0u);

    float sc_log2 = mul_rn(scale, 1.4426950408889634f);
    u32 qr0 = (i0 + gid < T)      ? (i0 + gid)      : (T - 1u);
    u32 qr1 = (i0 + gid + 8u < T) ? (i0 + gid + 8u) : (T - 1u);
    u64 qb0 = (u64)qr0 * Qdim + q_ho;
    u64 qb1 = (u64)qr1 * Qdim + q_ho;

    u32 q[16][4];
    #pragma unroll
    for (u32 k = 0u; k < 16u; k++) {
        q[k][0] = cvt_tf32(mul_rn(Q[qb0 + k * 8u + tig],      sc_log2));
        q[k][1] = cvt_tf32(mul_rn(Q[qb1 + k * 8u + tig],      sc_log2));
        q[k][2] = cvt_tf32(mul_rn(Q[qb0 + k * 8u + tig + 4u], sc_log2));
        q[k][3] = cvt_tf32(mul_rn(Q[qb1 + k * 8u + tig + 4u], sc_log2));
    }

    float o[16][4];
    #pragma unroll
    for (u32 n = 0u; n < 16u; n++)
        o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;

    float m0 = -3.402823466e38f, m1 = -3.402823466e38f;
    float l0 = 0.0f, l1 = 0.0f;

    u32 b4      = gid * 4u;
    u32 s_lo    = b4 + (tig >> 1u);
    u32 s_hi    = b4 + 2u + (tig >> 1u);
    bool odd    = (tig & 1u) != 0u;
    u32 ldm_row = lane & 7u;
    u32 ldm_hlf = (lane >> 3u) & 1u;
    u32 vswz    = tig << 3u;
    u32 r0_q    = i0 + gid;
    u32 r1_q    = i0 + gid + 8u;

    for (u32 j0 = 0u; j0 < j_end; j0 += 16u) {
        cp_async_wait0();
        sync_warp();
        load_tile16(sv_base, gV, j0);

        float s[2][4];
        bool  v[2][4];
        #pragma unroll
        for (u32 nt = 0u; nt < 2u; nt++) {
            s[nt][0] = s[nt][1] = s[nt][2] = s[nt][3] = 0.0f;
            u32 r_ld = nt * 8u + ldm_row;
            u32 swz  = (r_ld & 3u) << 1u;
            #pragma unroll
            for (u32 k = 0u; k < 16u; k++) {
                u32 c4   = (k * 2u + ldm_hlf) ^ swz;
                u32 addr = sk_base + (r_ld * 128u + c4 * 4u) * 4u;
                float f0, f1;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                    : "=f"(f0), "=f"(f1) : "r"(addr)
                );
                qw_mma_tf32_acc(s[nt][0], s[nt][1], s[nt][2], s[nt][3],
                                q[k][0], q[k][1], q[k][2], q[k][3],
                                cvt_tf32(f0), cvt_tf32(f1));
            }
            u32 c0 = j0 + nt * 8u + tig * 2u;
            u32 c1 = c0 + 1u;
            v[nt][0] = (c0 < j_end) && (c0 <= r0_q);
            v[nt][1] = (c1 < j_end) && (c1 <= r0_q);
            v[nt][2] = (c0 < j_end) && (c0 <= r1_q);
            v[nt][3] = (c1 < j_end) && (c1 <= r1_q);
            if (!v[nt][0]) s[nt][0] = -3.402823466e38f;
            if (!v[nt][1]) s[nt][1] = -3.402823466e38f;
            if (!v[nt][2]) s[nt][2] = -3.402823466e38f;
            if (!v[nt][3]) s[nt][3] = -3.402823466e38f;
        }

        float rm0 = qw_lane4_max(fmaxf_cu(fmaxf_cu(s[0][0], s[0][1]), fmaxf_cu(s[1][0], s[1][1])));
        float rm1 = qw_lane4_max(fmaxf_cu(fmaxf_cu(s[0][2], s[0][3]), fmaxf_cu(s[1][2], s[1][3])));
        float mn0 = fmaxf_cu(m0, rm0);
        float mn1 = fmaxf_cu(m1, rm1);
        float a0  = (j0 > 0u) ? ex2_approx(sub_rn(m0, mn0)) : 0.0f;
        float a1  = (j0 > 0u) ? ex2_approx(sub_rn(m1, mn1)) : 0.0f;

        float rs0 = 0.0f, rs1 = 0.0f;
        #pragma unroll
        for (u32 nt = 0u; nt < 2u; nt++) {
            s[nt][0] = v[nt][0] ? ex2_approx(sub_rn(s[nt][0], mn0)) : 0.0f;
            s[nt][1] = v[nt][1] ? ex2_approx(sub_rn(s[nt][1], mn0)) : 0.0f;
            s[nt][2] = v[nt][2] ? ex2_approx(sub_rn(s[nt][2], mn1)) : 0.0f;
            s[nt][3] = v[nt][3] ? ex2_approx(sub_rn(s[nt][3], mn1)) : 0.0f;
            rs0 = add_rn(rs0, add_rn(s[nt][0], s[nt][1]));
            rs1 = add_rn(rs1, add_rn(s[nt][2], s[nt][3]));
        }
        rs0 = qw_lane4_sum(rs0);
        rs1 = qw_lane4_sum(rs1);

        #pragma unroll
        for (u32 n = 0u; n < 16u; n++) {
            o[n][0] = mul_rn(o[n][0], a0);
            o[n][1] = mul_rn(o[n][1], a0);
            o[n][2] = mul_rn(o[n][2], a1);
            o[n][3] = mul_rn(o[n][3], a1);
        }

        cp_async_wait0();
        sync_warp();
        if (j0 + 16u < j_end) load_tile16(sk_base, gK, j0 + 16u);

        #pragma unroll
        for (u32 kt = 0u; kt < 2u; kt++) {
            float p00 = shfl_idx_f32(s[kt][0], s_lo), p01 = shfl_idx_f32(s[kt][1], s_lo);
            float p10 = shfl_idx_f32(s[kt][2], s_lo), p11 = shfl_idx_f32(s[kt][3], s_lo);
            float p20 = shfl_idx_f32(s[kt][0], s_hi), p21 = shfl_idx_f32(s[kt][1], s_hi);
            float p30 = shfl_idx_f32(s[kt][2], s_hi), p31 = shfl_idx_f32(s[kt][3], s_hi);
            u32 pa0 = cvt_tf32(odd ? p01 : p00);
            u32 pa1 = cvt_tf32(odd ? p11 : p10);
            u32 pa2 = cvt_tf32(odd ? p21 : p20);
            u32 pa3 = cvt_tf32(odd ? p31 : p30);

            u32 vr0 = kt * 8u + tig;
            u32 vr1 = vr0 + 4u;
            #pragma unroll
            for (u32 n = 0u; n < 16u; n++) {
                u32 col = ((n * 8u) ^ vswz) + gid;
                qw_mma_tf32_acc(o[n][0], o[n][1], o[n][2], o[n][3],
                                pa0, pa1, pa2, pa3,
                                cvt_tf32(sV[vr0][col]), cvt_tf32(sV[vr1][col]));
            }
        }
        l0 = add_rn(mul_rn(l0, a0), rs0); m0 = mn0;
        l1 = add_rn(mul_rn(l1, a1), rs1); m1 = mn1;
    }

    sync_warp();
    float inv0 = div_rn(1.0f, l0);
    float inv1 = div_rn(1.0f, l1);
    #pragma unroll
    for (u32 n = 0u; n < 16u; n++) {
        u32 col = n * 8u + tig * 2u;
        sK[gid     ][col     ] = mul_rn(o[n][0], inv0);
        sK[gid     ][col + 1u] = mul_rn(o[n][1], inv0);
        sK[gid + 8u][col     ] = mul_rn(o[n][2], inv1);
        sK[gid + 8u][col + 1u] = mul_rn(o[n][3], inv1);
    }
    sync_warp();

    for (u32 r0 = 0u; r0 < 16u; r0 += 4u) {
        u32  rl    = r0 + grp;
        u32  rg    = i0 + rl;
        bool valid = rg < T;
        #pragma unroll
        for (u32 blk = 0u; blk < 4u; blk++) {
            u32 d_off = blk * 32u + lane8 * 4u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (valid) {
                v0 = sK[rl][d_off + 0u];
                v1 = sK[rl][d_off + 1u];
                v2 = sK[rl][d_off + 2u];
                v3 = sK[rl][d_off + 3u];
            }
            if (Au) {
                u64 g_blk = (u64)rg * nb_q + (u64)qh * 4u + blk;
                cu_quant8_group(v0, v1, v2, v3, lane8,
                                valid ? &Au[g_blk * 8u + lane8] : (u32 *)0,
                                valid ? &Ad[g_blk] : (float *)0,
                                valid);
            } else if (valid) {
                u64 base = (u64)rg * Qdim + q_ho + d_off;
                Out[base + 0u] = v0; Out[base + 1u] = v1;
                Out[base + 2u] = v2; Out[base + 3u] = v3;
            }
        }
    }
}

/* ------------------------------------------------- qw_dec_self_attn_g2 --- */
/* GQA-grouped (QH == 2 * KH, HD == 128) batched FlashDecoding over per-block
 * (qb=32) INT8 self-KV cache (128 B cache-line coalesced K/V + 8 B 4x f16
 * scales = 1.88x less KV bandwidth & VRAM than FP16). Supports dynamic
 * Split-K across grid.z = n_splits (1..8):
 *   n_splits == 1: single-kernel fused PK_Q8 output directly into (OutU, OutD)
 *   n_splits >  1: writes partial (o[128], m, l) into Part for qw_dec_self_attn_reduce
 * Grid: (KH, n_run, n_splits), Block: (256, 1, 1). */
extern "C" __global__ void qw_dec_self_attn_g2(
    const float *Q,
    const u32 *SK, const u32 *SKs, const u32 *SV, const u32 *SVs,
    u32 *OutU, float *OutD, float *Part,
    const u32 *Slots, const u32 *Pos,
    u32 layer, u32 dec_layers, u32 QH, u32 KH, u32 max_tokens,
    u32 n_splits, float scale)
{
    typedef struct __attribute__((aligned(16))) { float x, y, z, w; } f4_t;

    __shared__ float s_m[2][8];
    __shared__ float s_l[2][8];
    __shared__ float s_o[2][8][128];

    u32 kh   = cta_x();
    u32 t    = cta_y();
    u32 sp   = cta_z();
    u32 tid  = tid_x();
    u32 warp = tid >> 5u; /* 0..7 */
    u32 lane = tid & 31u; /* 0..31 -> 4 dims/lane */
    u32 blk  = lane >> 3u; /* 0..3 -> qb=32 block index */

    u32 slot = Slots[t];
    u32 n_kv = Pos[t] + 1u;
    u32 qh0  = kh * 2u;
    u32 qh1  = qh0 + 1u;

    u32 j_beg = 0u, j_end = n_kv;
    if (n_splits > 1u) {
        u32 chunk = (n_kv + n_splits - 1u) / n_splits;
        chunk = (chunk + 15u) & ~15u;
        j_beg = sp * chunk;
        j_end = j_beg + chunk;
        if (j_end > n_kv) j_end = n_kv;
        if (j_beg >= j_end) {
            if (warp < 2u) {
                u32 qh = qh0 + warp;
                u64 pbase = ((u64)(t * QH + qh) * n_splits + sp) * 130ull;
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

    u32 Qdim = QH * 128u;
    u64 qb0  = (u64)t * Qdim + (u64)qh0 * 128u + lane * 4u;
    u64 qb1  = (u64)t * Qdim + (u64)qh1 * 128u + lane * 4u;

    f4_t qa = *(const f4_t *)(Q + qb0);
    f4_t qb = *(const f4_t *)(Q + qb1);
    u64 hbase = (((u64)slot * dec_layers + layer) * KH + kh) * max_tokens;
    u64 cbase = hbase * 32ull;
    u64 sbase = hbase * 4ull;
    const u16 *SKs16 = (const u16 *)SKs;
    const u16 *SVs16 = (const u16 *)SVs;
    float scale_l2e = mul_rn(scale, 1.4426950408889634f);

    float ma = -3.402823466e38f, la = 0.0f;
    float mb = -3.402823466e38f, lb = 0.0f;
    float oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
    float ob0 = 0.0f, ob1 = 0.0f, ob2 = 0.0f, ob3 = 0.0f;

    /* 2-step software-pipelined INT8 K/V + f16 scale fetch + ex2.approx */
    u32 kq = 0u, vq = 0u;
    u16 ks = 0u, vs = 0u;
    u32 j0 = j_beg + warp;
    if (j0 < j_end) {
        kq = SK[cbase + (u64)j0 * 32ull + lane];
        vq = SV[cbase + (u64)j0 * 32ull + lane];
        ks = SKs16[sbase + (u64)j0 * 4ull + blk];
        vs = SVs16[sbase + (u64)j0 * 4ull + blk];
    }
    for (u32 j = j0; j < j_end; j += 8u) {
        u32 kq_cur = kq, vq_cur = vq;
        u16 ks_cur = ks, vs_cur = vs;
        if (j + 8u < j_end) {
            u64 jn = (u64)(j + 8u);
            kq = SK[cbase + jn * 32ull + lane];
            vq = SV[cbase + jn * 32ull + lane];
            ks = SKs16[sbase + jn * 4ull + blk];
            vs = SVs16[sbase + jn * 4ull + blk];
        }

        float k0 = (float)(i8)(kq_cur & 0xFFu);
        float k1 = (float)(i8)((kq_cur >> 8u) & 0xFFu);
        float k2 = (float)(i8)((kq_cur >> 16u) & 0xFFu);
        float k3 = (float)(i8)(kq_cur >> 24u);
        float ksc = f16_to_f32(ks_cur);

        float da = mul_rn(fma_rn(qa.w, k3, fma_rn(qa.z, k2, fma_rn(qa.y, k1, mul_rn(qa.x, k0)))), ksc);
        float db = mul_rn(fma_rn(qb.w, k3, fma_rn(qb.z, k2, fma_rn(qb.y, k1, mul_rn(qb.x, k0)))), ksc);
        float sa = mul_rn(qw_warp_sum_f32(da), scale_l2e);
        float sb = mul_rn(qw_warp_sum_f32(db), scale_l2e);

        float mna = fmaxf_cu(ma, sa);
        float mnb = fmaxf_cu(mb, sb);
        float aa  = (j >= j_beg + 8u) ? ex2_approx(sub_rn(ma, mna)) : 0.0f;
        float ab  = (j >= j_beg + 8u) ? ex2_approx(sub_rn(mb, mnb)) : 0.0f;
        float wa  = ex2_approx(sub_rn(sa, mna));
        float wb  = ex2_approx(sub_rn(sb, mnb));

        float vsc = f16_to_f32(vs_cur);
        float wav = mul_rn(wa, vsc);
        float wbv = mul_rn(wb, vsc);
        float v0  = (float)(i8)(vq_cur & 0xFFu);
        float v1  = (float)(i8)((vq_cur >> 8u) & 0xFFu);
        float v2  = (float)(i8)((vq_cur >> 16u) & 0xFFu);
        float v3  = (float)(i8)(vq_cur >> 24u);

        oa0 = fma_rn(wav, v0, mul_rn(oa0, aa));
        oa1 = fma_rn(wav, v1, mul_rn(oa1, aa));
        oa2 = fma_rn(wav, v2, mul_rn(oa2, aa));
        oa3 = fma_rn(wav, v3, mul_rn(oa3, aa));
        la  = fma_rn(la, aa, wa);
        ma  = mna;

        ob0 = fma_rn(wbv, v0, mul_rn(ob0, ab));
        ob1 = fma_rn(wbv, v1, mul_rn(ob1, ab));
        ob2 = fma_rn(wbv, v2, mul_rn(ob2, ab));
        ob3 = fma_rn(wbv, v3, mul_rn(ob3, ab));
        lb  = fma_rn(lb, ab, wb);
        mb  = mnb;
    }

    if (lane == 0u) {
        s_m[0][warp] = ma; s_l[0][warp] = la;
        s_m[1][warp] = mb; s_l[1][warp] = lb;
    }
    s_o[0][warp][lane * 4u + 0u] = oa0;
    s_o[0][warp][lane * 4u + 1u] = oa1;
    s_o[0][warp][lane * 4u + 2u] = oa2;
    s_o[0][warp][lane * 4u + 3u] = oa3;
    s_o[1][warp][lane * 4u + 0u] = ob0;
    s_o[1][warp][lane * 4u + 1u] = ob1;
    s_o[1][warp][lane * 4u + 2u] = ob2;
    s_o[1][warp][lane * 4u + 3u] = ob3;
    sync_threads();

    if (warp < 2u) {
        u32 g  = warp;
        u32 qh = qh0 + g;
        float m_all = s_m[g][0];
        #pragma unroll
        for (u32 w = 1u; w < 8u; w++)
            m_all = fmaxf_cu(m_all, s_m[g][w]);
        float l_all = 0.0f;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        #pragma unroll
        for (u32 w = 0u; w < 8u; w++) {
            if (s_l[g][w] > 0.0f) {
                float sc = ex2_approx(sub_rn(s_m[g][w], m_all));
                l_all = fma_rn(s_l[g][w], sc, l_all);
                r0 = fma_rn(sc, s_o[g][w][lane * 4u + 0u], r0);
                r1 = fma_rn(sc, s_o[g][w][lane * 4u + 1u], r1);
                r2 = fma_rn(sc, s_o[g][w][lane * 4u + 2u], r2);
                r3 = fma_rn(sc, s_o[g][w][lane * 4u + 3u], r3);
            }
        }
        if (n_splits == 1u) {
            float inv = div_rn(1.0f, l_all);
            float y0 = mul_rn(r0, inv), y1 = mul_rn(r1, inv);
            float y2 = mul_rn(r2, inv), y3 = mul_rn(r3, inv);
            u32 Q4 = QH * 32u, nb = QH * 4u;
            u32 qblk  = qh * 4u + blk;
            u32 lane8 = lane & 7u;
            cu_quant8_group(y0, y1, y2, y3, lane8,
                            &OutU[(u64)t * Q4 + qh * 32u + lane],
                            &OutD[(u64)t * nb + qblk], true);
        } else {
            u64 pbase = ((u64)(t * QH + qh) * n_splits + sp) * 130ull;
            Part[pbase + lane * 4u + 0u] = r0;
            Part[pbase + lane * 4u + 1u] = r1;
            Part[pbase + lane * 4u + 2u] = r2;
            Part[pbase + lane * 4u + 3u] = r3;
            if (lane == 0u) {
                Part[pbase + 128u] = m_all;
                Part[pbase + 129u] = l_all;
            }
        }
    }
}

/* --------------------------------------------- qw_dec_self_attn_reduce --- */
/* 1-warp-per-head Split-K reduction + fused PK_Q8 qb=32 output quantization.
 * Grid: (QH, n_run, 1), Block: (32, 1, 1). */
extern "C" __global__ void qw_dec_self_attn_reduce(
    const float *Part, u32 *OutU, float *OutD,
    u32 QH, u32 n_splits)
{
    u32 qh   = cta_x();
    u32 t    = cta_y();
    u32 lane = tid_x();
    u64 base = (u64)(t * QH + qh) * n_splits * 130ull;

    float m_all = -3.402823466e38f;
    for (u32 sp = 0u; sp < n_splits; sp++) {
        float mp = Part[base + (u64)sp * 130ull + 128u];
        m_all = fmaxf_cu(m_all, mp);
    }
    float l_all = 0.0f;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    for (u32 sp = 0u; sp < n_splits; sp++) {
        u64 p = base + (u64)sp * 130ull;
        float lp = Part[p + 129u];
        if (lp > 0.0f) {
            float sc = ex2_approx(sub_rn(Part[p + 128u], m_all));
            l_all = fma_rn(lp, sc, l_all);
            r0 = fma_rn(sc, Part[p + lane * 4u + 0u], r0);
            r1 = fma_rn(sc, Part[p + lane * 4u + 1u], r1);
            r2 = fma_rn(sc, Part[p + lane * 4u + 2u], r2);
            r3 = fma_rn(sc, Part[p + lane * 4u + 3u], r3);
        }
    }
    float inv = div_rn(1.0f, l_all);
    float y0 = mul_rn(r0, inv), y1 = mul_rn(r1, inv);
    float y2 = mul_rn(r2, inv), y3 = mul_rn(r3, inv);
    u32 Q4 = QH * 32u, nb = QH * 4u;
    u32 qblk  = qh * 4u + (lane >> 3u);
    u32 lane8 = lane & 7u;
    cu_quant8_group(y0, y1, y2, y3, lane8,
                    &OutU[(u64)t * Q4 + qh * 32u + lane],
                    &OutD[(u64)t * nb + qblk], true);
}

/* ------------------------------------------------------ qw_gather_rows --- */
/* Gather N rows of width H from InH[Idx[i]] into OutH[i] (for ForcedAligner).
 * Grid: (N, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void qw_gather_rows(
    const float *InH, const u32 *Idx, float *OutH, u32 N, u32 H)
{
    u32 i = cta_x();
    if (i >= N) return;
    u64 src = (u64)Idx[i] * H;
    u64 dst = (u64)i * H;
    for (u32 d = tid_x(); d < H; d += 256u)
        OutH[dst + d] = InH[src + d];
}

/* -------------------------------------------------- qw_argmax_strided --- */
/* Exact first-maximum argmax over Logits[n_run][n_classes] with row stride
 * lstride >= n_classes (e.g., ForcedAligner n_classes=5000, lstride=5008).
 * Grid: (n_run, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void qw_argmax_strided(
    const float *Logits, u32 *OutToks, u32 n_run, u32 lstride, u32 n_classes)
{
    __shared__ float s_v[8];
    __shared__ u32   s_i[8];

    u32 t    = cta_x();
    u32 tid  = tid_x();
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    if (t >= n_run) return;

    const float *row = Logits + (u64)t * lstride;
    float bv = -3.402823466e38f;
    u32   bi = 0xffffffffu;
    bool  has = false;

    if ((lstride & 3u) == 0u) {
        typedef struct __attribute__((aligned(16))) { float x, y, z, w; } f4_t;
        u32 n4 = n_classes >> 2u;
        const f4_t *row4 = (const f4_t *)row;
        for (u32 q = tid; q < n4; q += 256u) {
            f4_t v = row4[q];
            u32 base = q << 2u;
            if (!has || v.x > bv) { bv = v.x; bi = base + 0u; has = true; }
            if (v.y > bv)         { bv = v.y; bi = base + 1u; }
            if (v.z > bv)         { bv = v.z; bi = base + 2u; }
            if (v.w > bv)         { bv = v.w; bi = base + 3u; }
        }
        u32 tail = n4 << 2u;
        for (u32 i = tail + tid; i < n_classes; i += 256u) {
            float v = row[i];
            if (!has || v > bv) { bv = v; bi = i; has = true; }
        }
    } else {
        for (u32 i = tid; i < n_classes; i += 256u) {
            float v = row[i];
            if (!has || v > bv) {
                bv = v; bi = i; has = true;
            }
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
