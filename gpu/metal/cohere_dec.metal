/* Cohere Transcribe 2 autoregressive Transformer decoder Metal 4 kernels.
 *
 * Kernels:
 *   co_dec_embed      : gather row-major int8 (or F32) token embeddings into OutH[n_run][H]
 *   co_dec_swiglu     : silu(gate) * up on packed GU[n_run][2*P] -> OutBF[n_run][P] (or OutF)
 *   co_dec_self_kv    : per-head QK-RMSNorm + exact RoPE table + self-KV cache store (packed QKV)
 *   co_dec_self_attn  : batched GQA FlashDecoding over FP32 self-KV cache (HD=128) -> bfloat
 *   co_dec_cross_kv   : per-head K-RMSNorm + Q8 (qb=128) pack of packed cross K+V
 *   co_dec_cross_attn : fused Q-RMSNorm + Q8 quant + int8 dot cross-attention (HD=128) -> bfloat
 *   co_dec_argmax     : exact first-maximum argmax over Logits[n_run][V] -> OutToks[n_run]
 */
#include "mtl_defs.h"

/* 32-lane simdgroup (128-element, 4 elems/lane) Q8 quantizer matching
 * core/cohere_decoder.c pk_k_quantize(&act, ..., HD=128, qb=128). */
inline void mtl_quant8_sg128(
    float4 v, uint lane, thread char4 &out_q, thread float &out_s)
{
    bool bad = !isfinite(v.x) || !isfinite(v.y) || !isfinite(v.z) || !isfinite(v.w);
    float m4 = bad ? 0.0f : fmax(fmax(fabs(v.x), fabs(v.y)), fmax(fabs(v.z), fabs(v.w)));
    m4 = simd_max(m4);
    uint any_bad = simd_or(bad ? 1u : 0u);

    const float min_amax = as_type<float>(0x03000000u); /* 0x1p-121f */
    if (any_bad != 0u || m4 < min_amax) {
        if (lane == 0u) out_s = 0.0f;
        out_q = char4(0);
        return;
    }
    if (lane == 0u) out_s = m4 / 127.0f;
    float id = 127.0f / m4;
    int4 q = clamp(int4(rint(v * id)), int4(-127), int4(127));
    out_q = char4((int8_t)q.x, (int8_t)q.y, (int8_t)q.z, (int8_t)q.w);
}

/* ------------------------------------------------------- co_dec_embed --- */
/* Grid: (n_run, 1, 1), TG: (256, 1, 1). */
struct CoDecEmbedArgs {
    uint n_run;
    uint H;
    uint emb_w_off;
    uint emb_w_off_hi;
    uint emb_ws_off;
    uint is_f32;
};

kernel void co_dec_embed(
    device const int8_t   *W      [[buffer(0)]],
    device const float    *F      [[buffer(1)]],
    device const uint     *InToks [[buffer(2)]],
    device float          *OutH   [[buffer(3)]],
    constant CoDecEmbedArgs &p    [[buffer(4)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (t >= p.n_run) return;
    uint tok = InToks[t];
    ulong ob = (ulong)t * (ulong)p.H;
    if (p.is_f32 == 0u) {
        ulong w_byte = ((ulong)p.emb_w_off_hi << 32) | (ulong)p.emb_w_off;
        ulong wb = w_byte + (ulong)tok * (ulong)p.H;
        float sc = F[p.emb_ws_off + tok];
        for (uint i = tid; i < p.H; i += 256u)
            OutH[ob + i] = (float)W[wb + i] * sc;
    } else {
        ulong fb = (ulong)p.emb_ws_off + (ulong)tok * (ulong)p.H;
        for (uint i = tid; i < p.H; i += 256u)
            OutH[ob + i] = F[fb + i];
    }
}

/* ------------------------------------------------------ co_dec_swiglu --- */
/* Packed GU[T][2*P] (gate in [0..P), up in [P..2*P)) -> OutBF[T][P] (or OutF).
 * Grid: ((T * P + 255) / 256, 1, 1), TG: (256, 1, 1). */
struct CoDecSwigluArgs {
    uint T;
    uint P;
    uint mode; /* 0 = FP32 OutF, 1 = bfloat OutBF */
};

kernel void co_dec_swiglu(
    device const float      *GU    [[buffer(0)]],
    device float            *OutF  [[buffer(1)]],
    device bfloat           *OutBF [[buffer(2)]],
    constant CoDecSwigluArgs &p    [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.T * p.P) return;
    uint t = idx / p.P;
    uint j = idx - t * p.P;
    ulong base = (ulong)t * (ulong)(2u * p.P) + (ulong)j;
    float g = GU[base];
    float u = GU[base + p.P];
    float y = (g * mtl_sigmoidf(g)) * u;
    if (p.mode == 0u) OutF[idx]  = y;
    else              OutBF[idx] = (bfloat)y;
}

/* ----------------------------------------------------- co_dec_self_kv --- */
/* Reads packed QKV[n_run][Q + 2*KV], runs per-head QK-RMSNorm + RoPE from
 * exact CosTab/SinTab[MT][HD/2], writes rotated Q -> OutQ[n_run][Q] and stores
 * rotated K + raw V into SK/SV[n_slots][DL][KH][MT][HD].
 * Grid: (QH + KH, n_run, 1), TG: (128, 1, 1). */
struct CoDecSelfKvArgs {
    uint  layer;
    uint  dec_layers;
    uint  QH;
    uint  KH;
    uint  HD;
    uint  max_tokens;
    uint  qn_off;
    uint  kn_off;
    float eps;
};

kernel void co_dec_self_kv(
    device const float      *QKV    [[buffer(0)]],
    device float            *OutQ   [[buffer(1)]],
    device float            *SK     [[buffer(2)]],
    device float            *SV     [[buffer(3)]],
    device const float      *Params [[buffer(4)]],
    device const float      *CosTab [[buffer(5)]],
    device const float      *SinTab [[buffer(6)]],
    device const uint       *Slots  [[buffer(7)]],
    device const uint       *Pos    [[buffer(8)]],
    constant CoDecSelfKvArgs &p     [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float s_sg[4];

    uint wg_x = tgid.x;
    uint t    = tgid.y;
    bool is_k = wg_x >= p.QH;
    uint h    = is_k ? (wg_x - p.QH) : wg_x;
    uint h2   = p.HD >> 1u;
    uint sg   = tid >> 5u;
    uint lane = tid & 31u;

    uint Qdim = p.QH * p.HD;
    uint Kdim = p.KH * p.HD;
    uint S_in = Qdim + 2u * Kdim;
    ulong row = (ulong)t * (ulong)S_in;
    ulong qk_base = is_k ? (row + (ulong)Qdim + (ulong)(h * p.HD))
                         : (row + (ulong)(h * p.HD));

    float a = 0.0f, b = 0.0f;
    if (tid < h2) {
        a = QKV[qk_base + tid];
        b = QKV[qk_base + tid + h2];
    }
    float ss = (tid < h2) ? (a * a + b * b) : 0.0f;
    ss = simd_sum(ss);
    if (lane == 0u) s_sg[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 4u) ? s_sg[lane] : 0.0f;
    if (sg == 0u) {
        tot = simd_sum(tot);
        if (lane == 0u) s_sg[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = 1.0f / sqrt(s_sg[0] / (float)p.HD + p.eps);

    if (tid < h2) {
        uint pos  = Pos[t];
        uint noff = is_k ? p.kn_off : p.qn_off;
        a = (a * inv) * Params[noff + tid];
        b = (b * inv) * Params[noff + tid + h2];
        float c  = CosTab[(ulong)pos * h2 + tid];
        float s  = SinTab[(ulong)pos * h2 + tid];
        float ra = a * c - b * s;
        float rb = b * c + a * s;
        if (!is_k) {
            ulong ob = (ulong)t * (ulong)Qdim + (ulong)(h * p.HD);
            OutQ[ob + tid]      = ra;
            OutQ[ob + tid + h2] = rb;
        } else {
            uint slot = Slots[t];
            ulong cbase = ((((ulong)slot * p.dec_layers + p.layer) * p.KH + h) * p.max_tokens + pos) * p.HD;
            ulong vbase = row + (ulong)(Qdim + Kdim + h * p.HD);
            SK[cbase + tid]      = ra;
            SK[cbase + tid + h2] = rb;
            SV[cbase + tid]      = QKV[vbase + tid];
            SV[cbase + tid + h2] = QKV[vbase + tid + h2];
        }
    }
}

/* --------------------------------------------------- co_dec_self_attn --- */
/* Batched GQA self-attention over FP32 self-KV cache (HD == 128) -> bfloat (or FP32).
 * Grid: (QH, n_run, 1), TG: (128, 1, 1) (4 simdgroups x 32 lanes, float4/lane). */
struct CoDecSelfAttnArgs {
    uint  layer;
    uint  dec_layers;
    uint  QH;
    uint  KH;
    uint  max_tokens;
    float scale;
    uint  out_bf;
};

kernel void co_dec_self_attn(
    device const float        *Q     [[buffer(0)]],
    device const float        *SK    [[buffer(1)]],
    device const float        *SV    [[buffer(2)]],
    device float              *OutF  [[buffer(3)]],
    device bfloat             *OutBF [[buffer(4)]],
    device const uint         *Slots [[buffer(5)]],
    device const uint         *Pos   [[buffer(6)]],
    constant CoDecSelfAttnArgs &p    [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float  s_m[4];
    threadgroup float  s_l[4];
    threadgroup float4 s_o[4][32];

    uint qh   = tgid.x;
    uint t    = tgid.y;
    uint sg   = tid >> 5u;
    uint lane = tid & 31u;

    uint slot = Slots[t];
    uint n_kv = Pos[t] + 1u;
    uint kh   = qh / (p.QH / p.KH);
    uint Qdim = p.QH * 128u;
    ulong qb  = (ulong)t * Qdim + (ulong)qh * 128u + (ulong)lane * 4u;

    float4 qv = *(device const float4 *)(Q + qb);
    ulong cbase = (((ulong)slot * p.dec_layers + p.layer) * p.KH + kh) * p.max_tokens * 128ull;

    float m_w = -3.402823466e38f;
    float l_w = 0.0f;
    float4 ov = float4(0.0f);

    for (uint j = sg; j < n_kv; j += 4u) {
        ulong kb = cbase + (ulong)j * 128ull + (ulong)lane * 4u;
        float4 kv = *(device const float4 *)(SK + kb);
        float s   = simd_sum(dot(qv, kv)) * p.scale;

        float mn    = fmax(m_w, s);
        float alpha = (j >= 4u) ? mtl_expf(m_w - mn) : 0.0f;
        float w     = mtl_expf(s - mn);

        float4 vv = *(device const float4 *)(SV + kb);
        ov  = fma(float4(w), vv, ov * alpha);
        l_w = fma(l_w, alpha, w);
        m_w = mn;
    }

    if (lane == 0u) { s_m[sg] = m_w; s_l[sg] = l_w; }
    s_o[sg][lane] = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_all = fmax(fmax(s_m[0], s_m[1]), fmax(s_m[2], s_m[3]));
        float l_all = 0.0f;
        float4 rv   = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 4u; w++) {
            if (s_l[w] > 0.0f) {
                float sc = mtl_expf(s_m[w] - m_all);
                l_all = fma(s_l[w], sc, l_all);
                rv    = fma(float4(sc), s_o[w][lane], rv);
            }
        }
        float4 y = rv * (1.0f / l_all);
        if (p.out_bf) {
            OutBF[qb + 0u] = (bfloat)y.x; OutBF[qb + 1u] = (bfloat)y.y;
            OutBF[qb + 2u] = (bfloat)y.z; OutBF[qb + 3u] = (bfloat)y.w;
        } else {
            *(device float4 *)(OutF + qb) = y;
        }
    }
}

/* ---------------------------------------------------- co_dec_cross_kv --- */
/* Reads packed XKV[A][2*Q] (K in [0..Q), V in [Q..2*Q)), applies per-head
 * K-RMSNorm (kn) and quantizes both K and V to per-head-per-frame Q8 (qb=128).
 * Grid: (QH, A, 1), TG: (32, 1, 1). */
struct CoDecCrossKvArgs {
    uint  slot;
    uint  layer;
    uint  dec_layers;
    uint  QH;
    uint  max_A;
    uint  A;
    uint  kn_off;
    float eps;
};

kernel void co_dec_cross_kv(
    device const float      *XKV    [[buffer(0)]],
    device const float      *Params [[buffer(1)]],
    device char4            *CK_q   [[buffer(2)]],
    device float            *CK_s   [[buffer(3)]],
    device char4            *CV_q   [[buffer(4)]],
    device float            *CV_s   [[buffer(5)]],
    constant CoDecCrossKvArgs &p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_threadgroup]])
{
    uint qh = tgid.x;
    uint a  = tgid.y;
    if (a >= p.A) return;

    uint Qdim  = p.QH * 128u;
    uint d     = lane * 4u;
    ulong kb   = (ulong)a * (2u * Qdim) + (ulong)qh * 128u + d;
    ulong vb   = kb + Qdim;

    float4 kv  = *(device const float4 *)(XKV + kb);
    float tot  = simd_sum(dot(kv, kv));
    float inv  = 1.0f / sqrt(tot * (1.0f / 128.0f) + p.eps);
    float4 kn  = *(device const float4 *)(Params + p.kn_off + d);
    kv = (kv * inv) * kn;

    ulong sbase = (((ulong)p.slot * p.dec_layers + p.layer) * p.QH + qh) * p.max_A + a;
    ulong qbase = sbase * 32ull + lane;

    char4 kq; float ks = 0.0f;
    mtl_quant8_sg128(kv, lane, kq, ks);
    CK_q[qbase] = kq;
    if (lane == 0u) CK_s[sbase] = ks;

    float4 vv = *(device const float4 *)(XKV + vb);
    char4 vq; float vs = 0.0f;
    mtl_quant8_sg128(vv, lane, vq, vs);
    CV_q[qbase] = vq;
    if (lane == 0u) CV_s[sbase] = vs;
}

/* -------------------------------------------------- co_dec_cross_attn --- */
/* Fused per-head Q-RMSNorm + Q8 quant (qb=128) + int8 dot cross-attention
 * over Q8 cross-KV cache (HD == 128) -> bfloat (or FP32).
 * Grid: (QH, n_run, 1), TG: (256, 1, 1) (8 simdgroups x 32 lanes). */
struct CoDecCrossAttnArgs {
    uint  layer;
    uint  dec_layers;
    uint  QH;
    uint  max_A;
    uint  qn_off;
    float eps;
    float scale;
    uint  out_bf;
};

kernel void co_dec_cross_attn(
    device const float         *Q      [[buffer(0)]],
    device const float         *Params [[buffer(1)]],
    device const char4         *CK_q   [[buffer(2)]],
    device const float         *CK_s   [[buffer(3)]],
    device const char4         *CV_q   [[buffer(4)]],
    device const float         *CV_s   [[buffer(5)]],
    device float               *OutF   [[buffer(6)]],
    device bfloat              *OutBF  [[buffer(7)]],
    device const uint          *Slots  [[buffer(8)]],
    device const uint          *SlotA  [[buffer(9)]],
    constant CoDecCrossAttnArgs &p     [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup char4  s_qu[32];
    threadgroup float  s_qd;
    threadgroup float  s_m[8];
    threadgroup float  s_l[8];
    threadgroup float4 s_o[8][32];

    uint qh   = tgid.x;
    uint t    = tgid.y;
    uint sg   = tid >> 5u;
    uint lane = tid & 31u;

    uint Qdim = p.QH * 128u;
    ulong qb  = (ulong)t * Qdim + (ulong)qh * 128u + (ulong)lane * 4u;

    if (sg == 0u) {
        uint d    = lane * 4u;
        float4 qv = *(device const float4 *)(Q + qb);
        float inv = 1.0f / sqrt(simd_sum(dot(qv, qv)) * (1.0f / 128.0f) + p.eps);
        float4 qn = *(device const float4 *)(Params + p.qn_off + d);
        qv = (qv * inv) * qn;
        char4 qq; float qs = 0.0f;
        mtl_quant8_sg128(qv, lane, qq, qs);
        s_qu[lane] = qq;
        if (lane == 0u) s_qd = qs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    char4 qu    = s_qu[lane];
    float qd_sc = s_qd * p.scale;
    uint  slot  = Slots[t];
    uint  A     = SlotA[slot];
    ulong sbase = (((ulong)slot * p.dec_layers + p.layer) * p.QH + qh) * p.max_A;

    float m_w = -3.402823466e38f;
    float l_w = 0.0f;
    float4 ov = float4(0.0f);

    for (uint a = sg; a < A; a += 8u) {
        ulong qoff = (sbase + a) * 32ull + lane;
        char4 ku   = CK_q[qoff];
        int dp = (int)qu.x * (int)ku.x + (int)qu.y * (int)ku.y
               + (int)qu.z * (int)ku.z + (int)qu.w * (int)ku.w;
        float s = (float)simd_sum(dp) * CK_s[sbase + a] * qd_sc;

        float mn    = fmax(m_w, s);
        float alpha = (a >= 8u) ? mtl_expf(m_w - mn) : 0.0f;
        float w     = mtl_expf(s - mn);

        char4 vu = CV_q[qoff];
        float ws = w * CV_s[sbase + a];
        ov  = fma(float4(ws), float4(vu), ov * alpha);
        l_w = fma(l_w, alpha, w);
        m_w = mn;
    }

    if (lane == 0u) { s_m[sg] = m_w; s_l[sg] = l_w; }
    s_o[sg][lane] = ov;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float m_all = s_m[0];
        #pragma clang loop unroll(full)
        for (uint w = 1u; w < 8u; w++) m_all = fmax(m_all, s_m[w]);

        float l_all = 0.0f;
        float4 rv   = float4(0.0f);
        #pragma clang loop unroll(full)
        for (uint w = 0u; w < 8u; w++) {
            if (s_l[w] > 0.0f) {
                float sc = mtl_expf(s_m[w] - m_all);
                l_all = fma(s_l[w], sc, l_all);
                rv    = fma(float4(sc), s_o[w][lane], rv);
            }
        }
        float4 y = rv * (1.0f / l_all);
        if (p.out_bf) {
            OutBF[qb + 0u] = (bfloat)y.x; OutBF[qb + 1u] = (bfloat)y.y;
            OutBF[qb + 2u] = (bfloat)y.z; OutBF[qb + 3u] = (bfloat)y.w;
        } else {
            *(device float4 *)(OutF + qb) = y;
        }
    }
}

/* ------------------------------------------------------ co_dec_argmax --- */
/* Exact first-maximum argmax over Logits[n_run][V] -> OutToks[n_run].
 * Grid: (n_run, 1, 1), TG: (256, 1, 1). */
struct CoDecArgmaxArgs {
    uint n_run;
    uint V;
};

kernel void co_dec_argmax(
    device const float     *Logits  [[buffer(0)]],
    device uint            *OutToks [[buffer(1)]],
    constant CoDecArgmaxArgs &p     [[buffer(2)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_v[8];
    threadgroup uint  s_i[8];
    if (t >= p.n_run) return;

    uint sg   = tid >> 5u;
    uint lane = tid & 31u;
    device const float *row = Logits + (ulong)t * (ulong)p.V;

    float bv = -3.402823466e38f;
    uint  bi = 0u;
    bool has = false;
    for (uint i = tid; i < p.V; i += 256u) {
        float v = row[i];
        if (!has || v > bv) {
            bv = v; bi = i; has = true;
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
