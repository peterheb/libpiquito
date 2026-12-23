/* Qwen3-ASR and Qwen3-ForcedAligner audio encoder Metal 4 kernels:
 *   qw_conv0_gelu : batched 2D 3x3 stride-2 pad-1 conv + bias + GELU -> bfloat
 *   qw_im2col_copy: batched 2D 3x3 stride-2 pad-1 im2col over bfloat -> bfloat
 *   qw_enc_add_pos: in-place chunk-periodic sinusoidal positional embedding add
 *   qw_enc_attn   : windowed bidirectional FlashAttention (dk=64) -> bfloat / FP32
 */
#include "mtl_defs.h"

/* ------------------------------------------------------- qw_conv0_gelu --- */
/* Batched 2D 3x3 stride-2 pad-1 conv (Cin=1 -> C) + bias + GELU -> OutBF[B][To][Fo][C].
 * Grid: ((C + 63) / 64, Fo, B * ((To + 3) / 4)), TG: (64, 1, 1). */
struct QwConv0Args {
    uint B, Ti, Fi, C, w_off, b_off;
};

kernel void qw_conv0_gelu(
    device const float  *In     [[buffer(0)]],
    device const float  *Params [[buffer(1)]],
    device bfloat       *OutBF  [[buffer(2)]],
    constant QwConv0Args &p     [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint c = tgid.x * 64u + tid;
    uint f = tgid.y;
    uint To = (p.Ti + 1u) >> 1u;
    uint Fo = (p.Fi + 1u) >> 1u;
    uint ntb = (To + 3u) >> 2u;
    uint bi = tgid.z / ntb;
    uint t  = (tgid.z - bi * ntb) * 4u;
    if (c >= p.C || bi >= p.B || f >= Fo) return;

    device const float *in_b = In + (ulong)bi * (ulong)p.Ti * (ulong)p.Fi;
    uint wbase = p.w_off + c * 9u;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (t > 0u && f > 0u && t * 2u + 7u < p.Ti && f * 2u + 1u < p.Fi) {
        uint stride = 2u * p.Fi;
        for (uint di = 0u; di < 3u; di++) {
            for (uint dj = 0u; dj < 3u; dj++) {
                uint idx = (2u * t + di - 1u) * p.Fi + (2u * f + dj - 1u);
                float w = Params[wbase + 3u * di + dj];
                #pragma clang loop unroll(full)
                for (uint u = 0u; u < 4u; u++)
                    acc[u] = fma(w, in_b[idx + u * stride], acc[u]);
            }
        }
    } else {
        for (uint di = 0u; di < 3u; di++) {
            for (uint dj = 0u; dj < 3u; dj++) {
                uint fi = 2u * f + dj - 1u;
                if (fi >= p.Fi) continue;
                float w = Params[wbase + 3u * di + dj];
                #pragma clang loop unroll(full)
                for (uint u = 0u; u < 4u; u++) {
                    uint ti = 2u * (t + u) + di - 1u;
                    if (ti < p.Ti)
                        acc[u] = fma(w, in_b[ti * p.Fi + fi], acc[u]);
                }
            }
        }
    }

    float bias = Params[p.b_off + c];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 4u; u++) {
        if (t + u >= To) continue;
        float v = mtl_act_mode(acc[u] + bias, 3u);
        ulong oidx = (((ulong)bi * To + (t + u)) * Fo + f) * p.C + c;
        OutBF[oidx] = (bfloat)v;
    }
}

/* ------------------------------------------------------ qw_im2col_copy --- */
/* Batched 2D 3x3 stride-2 pad-1 im2col over bfloat:
 *   InBF[B][Ti][Fi][C] -> OutBF[B * To * Fo][9 * C]
 * Grid: (9 * ((C + 63) / 64), Fo, B * To), TG: (64, 1, 1). */
struct QwIm2colArgs {
    uint B, Ti, Fi, C;
};

kernel void qw_im2col_copy(
    device const bfloat  *InBF  [[buffer(0)]],
    device bfloat        *OutBF [[buffer(1)]],
    constant QwIm2colArgs &p    [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint cgx    = (p.C + 63u) >> 6u;
    uint tap    = tgid.x / cgx;
    uint c_tile = tgid.x - tap * cgx;
    uint c      = c_tile * 64u + tid;
    uint To     = (p.Ti + 1u) >> 1u;
    uint Fo     = (p.Fi + 1u) >> 1u;
    uint f      = tgid.y;
    uint bi     = tgid.z / To;
    uint t      = tgid.z - bi * To;
    if (c >= p.C || bi >= p.B || f >= Fo || tap >= 9u) return;

    ulong row  = (ulong)tgid.z * Fo + f;
    ulong doff = row * (9u * p.C) + (ulong)tap * p.C + c;

    uint dt = tap / 3u;
    uint df = tap - dt * 3u;
    uint ti = 2u * t + dt - 1u;
    uint fi = 2u * f + df - 1u;
    if (ti >= p.Ti || fi >= p.Fi) {
        OutBF[doff] = (bfloat)0.0f;
        return;
    }
    ulong soff = (((ulong)bi * p.Ti + ti) * p.Fi + fi) * p.C + c;
    OutBF[doff] = InBF[soff];
}

/* ------------------------------------------------------ qw_enc_add_pos --- */
/* In-place chunk-periodic sinusoidal positional embedding add:
 *   X[t * D + d] += Params[pos_off + (t % T3) * D + d]
 * Grid: (A, 1, 1), TG: (256, 1, 1). */
struct QwAddPosArgs {
    uint A, D, T3, pos_off;
};

kernel void qw_enc_add_pos(
    device float          *X      [[buffer(0)]],
    device const float    *Params [[buffer(1)]],
    constant QwAddPosArgs &p      [[buffer(2)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (t >= p.A) return;
    uint  p_base = p.pos_off + (t % p.T3) * p.D;
    ulong x_base = (ulong)t * p.D;
    for (uint d = tid; d < p.D; d += 256u)
        X[x_base + d] += Params[p_base + d];
}

/* --------------------------------------------------------- qw_enc_attn --- */
/* Windowed bidirectional FlashAttention (dk == 64) for Qwen3 ViT audio encoder.
 * Window w covers frames [w*W, min((w+1)*W, A)).
 * Reads Q/K/V with row stride S_in (3*D or D), writes OutBF (out_bf=1) or OutF (0).
 * Grid: (H, (W + 15) / 16, (A + W - 1) / W), TG: (128, 1, 1). */
struct QwEncAttnArgs {
    uint  A, D, S_in, W;
    float scale;
    uint  out_bf;
};

kernel void qw_enc_attn(
    device const float   *Q     [[buffer(0)]],
    device const float   *K     [[buffer(1)]],
    device const float   *V     [[buffer(2)]],
    device float         *OutF  [[buffer(3)]],
    device bfloat        *OutBF [[buffer(4)]],
    constant QwEncAttnArgs &p   [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float4 sQ[16][16];  /* 4,096 B (dk = 64 -> 16 float4s) */
    threadgroup float4 sK[32][16];  /* 8,192 B (also sV[32][16]) */
    threadgroup float  sS[16][36];  /* 2,304 B */

    uint lx      = tid & 7u;
    uint ly      = tid >> 3u;
    uint h       = tgid.x;
    uint i0      = tgid.y * 16u;
    uint w_start = tgid.z * p.W;
    if (w_start >= p.A) return;
    uint w_len   = min(p.A - w_start, p.W);
    if (i0 >= w_len) return;

    uint ho = h * 64u;
    uint qi = w_start + ((i0 + ly < w_len) ? (i0 + ly) : (w_len - 1u));
    sQ[ly][lx      ] = *(device const float4 *)(Q + (ulong)qi * p.S_in + ho + lx * 4u);
    sQ[ly][lx + 8u ] = *(device const float4 *)(Q + (ulong)qi * p.S_in + ho + (lx + 8u) * 4u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_run = -3.402823466e38f, l_run = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);

    for (uint j0 = 0u; j0 < w_len; j0 += 32u) {
        uint nk  = min(w_len - j0, 32u);
        uint jj0 = w_start + ((j0 + ly < w_len) ? (j0 + ly) : (w_len - 1u));
        uint jj1 = w_start + ((j0 + ly + 16u < w_len) ? (j0 + ly + 16u) : (w_len - 1u));

        sK[ly      ][lx      ] = *(device const float4 *)(K + (ulong)jj0 * p.S_in + ho + lx * 4u);
        sK[ly      ][lx + 8u ] = *(device const float4 *)(K + (ulong)jj0 * p.S_in + ho + (lx + 8u) * 4u);
        sK[ly + 16u][lx      ] = *(device const float4 *)(K + (ulong)jj1 * p.S_in + ho + lx * 4u);
        sK[ly + 16u][lx + 8u ] = *(device const float4 *)(K + (ulong)jj1 * p.S_in + ho + (lx + 8u) * 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (uint dd = 0u; dd < 16u; dd++) {
            float4 qv = sQ[ly][dd];
            s0 = f4_dot(qv, sK[lx      ][dd], s0);
            s1 = f4_dot(qv, sK[lx +  8u][dd], s1);
            s2 = f4_dot(qv, sK[lx + 16u][dd], s2);
            s3 = f4_dot(qv, sK[lx + 24u][dd], s3);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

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

        o0 *= alpha; o1 *= alpha;

        sK[ly      ][lx      ] = *(device const float4 *)(V + (ulong)jj0 * p.S_in + ho + lx * 4u);
        sK[ly      ][lx + 8u ] = *(device const float4 *)(V + (ulong)jj0 * p.S_in + ho + (lx + 8u) * 4u);
        sK[ly + 16u][lx      ] = *(device const float4 *)(V + (ulong)jj1 * p.S_in + ho + lx * 4u);
        sK[ly + 16u][lx + 8u ] = *(device const float4 *)(V + (ulong)jj1 * p.S_in + ho + (lx + 8u) * 4u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k = 0u; k < nk; k++) {
            float w = sS[ly][k];
            o0 = fma(w, sK[k][lx     ], o0);
            o1 = fma(w, sK[k][lx + 8u], o1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        l_run = l_run * alpha + lt;
        m_run = mn;
    }

    if (i0 + ly < w_len) {
        float inv = 1.0f / l_run;
        ulong row = w_start + i0 + ly;
        store_attn_blk4(o0, inv, row, p.D, ho, 0u, lx, 64u, p.out_bf, OutF, OutBF);
        store_attn_blk4(o1, inv, row, p.D, ho, 1u, lx, 64u, p.out_bf, OutF, OutBF);
    }
}

/* Qwen3 ViT encoder direct device-bfloat NAX windowed FlashAttention (dk=64).
 * Grid: (H, (W + 31) / 32, (A + W - 1) / W), TG: (128, 1, 1). */
kernel void qw_enc_attn_nax_dk64(
    device bfloat         *Q     [[buffer(0)]],
    device bfloat         *K     [[buffer(1)]],
    device bfloat         *V     [[buffer(2)]],
    device bfloat         *OutBF [[buffer(3)]],
    constant QwEncAttnArgs &p    [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float  sS[32 * 32];
    threadgroup bfloat sP[32 * 32];
    threadgroup float  sM[32], sL[32], sAlpha[32];

    const uint h       = tgid.x;
    const uint i0      = tgid.y * 32u;
    const uint w_start = tgid.z * p.W;
    if (w_start >= p.A) return;
    const uint w_len   = min(p.A - w_start, p.W);
    if (i0 >= w_len) return;

    const uint ho = h * 64u;
    if (tid < 32u) { sM[tid] = -3.402823466e38f; sL[tid] = 0.0f; }

    const ulong w_off = (ulong)w_start * (ulong)p.S_in;
    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Q + w_off, dextents<int32_t, 2>((int)p.S_in, (int)w_len));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(K + w_off, dextents<int32_t, 2>((int)p.S_in, (int)w_len));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(V + w_off, dextents<int32_t, 2>((int)p.S_in, (int)w_len));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(sP, extents<int32_t, 32, 32>());
    auto tS = tensor<threadgroup float,  extents<int32_t, 32, 32>, tensor_inline>(sS, extents<int32_t, 32, 32>());

    constexpr auto qk_desc = matmul2d_descriptor(32, 32, 64, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<qk_desc, execution_simdgroups<4>> qk_op;
    constexpr auto pv_desc = matmul2d_descriptor(32, 64, 32, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<pv_desc, execution_simdgroups<4>> pv_op;

    auto o_acc = pv_op.template get_destination_cooperative_tensor<decltype(tP), decltype(tV), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) o_acc[i] = 0.0f;

    const uint sg = tid >> 5u, lane = tid & 31u;
    const bool full_q = (i0 + 32u <= w_len);

    for (uint j0 = 0u; j0 < w_len; j0 += 32u) {
        const uint nk = min(w_len - j0, 32u);
        auto s_acc = qk_op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        if (full_q && j0 + 32u <= w_len) {
            auto sQ = tQ.template slice<64, 32>((int)ho, (int)i0);
            auto sK = tK.template slice<64, 32>((int)ho, (int)j0);
            qk_op.run(sQ, sK, s_acc);
        } else {
            auto sQ = tQ.slice((int)ho, (int)i0);
            auto sK = tK.slice((int)ho, (int)j0);
            qk_op.run(sQ, sK, s_acc);
        }
        s_acc.store(tS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < 32u; r += 4u) {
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
            for (uint16_t i = 0; i < o_acc.get_capacity(); ++i) {
                if (o_acc.is_valid_element(i)) {
                    auto ix = o_acc.get_multidimensional_index(i);
                    o_acc[i] *= sAlpha[(uint)ix[1]];
                }
            }
        }

        if (j0 + 32u <= w_len) {
            auto sV = tV.template slice<64, 32>((int)ho, (int)j0);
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
            if (i0 + row < w_len) {
                float inv = 1.0f / sL[row];
                OutBF[(ulong)(w_start + i0 + row) * (ulong)p.D + (ulong)(ho + col)] = (bfloat)(o_acc[i] * inv);
            }
        }
    }
}
