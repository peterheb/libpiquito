/* GigaAM Multilingual v2 Zapformer Metal 4 kernels:
 *   ga_fe_conv  : Causal 3x3 conv1, strided 3x3 conv2/conv3, causal 3x3 dwconv (+ optional bfloat out)
 *   ga_qkv_rope : Interleaved-pair RoPE on Q/K (stride 2*D) + V * sigmoid(gate_in) (stride 3*D)
 *   ga_attn     : Batched gated FlashAttention (BQ=32 x BK=32, dk <= 128, B <= 4) -> bfloat / FP32
 *   ga_conv     : Batched global-mean + 1D dwconv (odd K <= 17) + gate + SwishR -> bfloat / FP32
 *   ga_post     : Multi-mode stack init, layer 0.25 blend + RMSNorm + FiLM + bypass + lres -> bfloat,
 *                 output scalar RmsNorm, and tail-frame zeroing
 */
#include "mtl_defs.h"

/* ---------------------------------------------------------- ga_fe_conv --- */
/* mode 0: causal 3x3 conv1 (Cin=1 -> Cout, pad_t=(2,0), pad_f=(1,1), stride=(1,1), +bias, SwishR)
 * mode 1: strided 3x3 conv2/conv3 (Cin -> Cout, pad_t=(1,1), pad_f=(0,0), stride=(2,2), +bias, SwishR)
 * mode 2: causal 3x3 dwconv (Cin=Cout=C, pad_t=(2,0), pad_f=(1,1), stride=(1,1), +bias, linear)
 * mode bit 2 (4): write bfloat OutBF instead of float OutF.
 * Grid: ((Cout + 63) / 64, Fo, (To + 3) / 4), TG: (64, 1, 1). */
struct GaFeConvArgs {
    uint Ti, Fi, To, Fo, Cin, Cout;
    uint w_off, b_off, mode;
};

kernel void ga_fe_conv(
    device const float   *In     [[buffer(0)]],
    device const float   *Params [[buffer(1)]],
    device float         *OutF   [[buffer(2)]],
    device bfloat        *OutBF  [[buffer(3)]],
    constant GaFeConvArgs &p     [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint c = tgid.x * 64u + tid;
    uint f = tgid.y;
    uint t = tgid.z * 4u;
    if (c >= p.Cout || f >= p.Fo || t >= p.To) return;

    uint op     = p.mode & 3u;
    bool out_bf = (p.mode & 4u) != 0u;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (op == 1u) {
        uint wbase = p.w_off + c * 9u * p.Cin;
        for (uint dt = 0u; dt < 3u; dt++) {
            for (uint df = 0u; df < 3u; df++) {
                uint fi = 2u * f + df;
                uint wf = wbase + (dt * 3u + df) * p.Cin;
                for (uint ci = 0u; ci < p.Cin; ci++) {
                    float w = Params[wf + ci];
                    #pragma clang loop unroll(full)
                    for (uint u = 0u; u < 4u; u++) {
                        int ti = (int)(2u * (t + u)) + (int)dt - 1;
                        if (ti >= 0 && (uint)ti < p.Ti)
                            acc[u] = fma(w, In[(((uint)ti * p.Fi + fi) * p.Cin) + ci], acc[u]);
                    }
                }
            }
        }
    } else {
        bool dw   = (op == 2u);
        uint cin  = dw ? p.Cout : 1u;
        uint lane = dw ? c : 0u;
        uint wbase = p.w_off + c * 9u;
        for (uint dt = 0u; dt < 3u; dt++) {
            for (uint df = 0u; df < 3u; df++) {
                int fi = (int)f + (int)df - 1;
                if (fi < 0 || (uint)fi >= p.Fi) continue;
                float w = Params[wbase + dt * 3u + df];
                #pragma clang loop unroll(full)
                for (uint u = 0u; u < 4u; u++) {
                    int ti = (int)(t + u) + (int)dt - 2;
                    if (ti >= 0 && (uint)ti < p.Ti)
                        acc[u] = fma(w, In[(((uint)ti * p.Fi + (uint)fi) * cin) + lane], acc[u]);
                }
            }
        }
    }

    float bias = Params[p.b_off + c];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 4u; u++) {
        if (t + u >= p.To) continue;
        float v = acc[u] + bias;
        if (op != 2u) v = mtl_swish_r(v);
        ulong oidx = ((ulong)(t + u) * p.Fo + f) * p.Cout + c;
        if (out_bf) OutBF[oidx] = (bfloat)v;
        else        OutF[oidx]  = v;
    }
}

/* --------------------------------------------------------- ga_qkv_rope --- */
/* In-place interleaved-pair RoPE on Q/K (QK[B][T_stride][2*D]) and
 * V *= sigmoid(gate_in) in VG[B][T_stride][3*D] (even dk <= 128).
 * Grid: (H, (T_stride + 3) / 4, B), TG: (256, 1, 1). */
struct GaQkvRopeArgs {
    uint T_stride, D, H, dk;
};

kernel void ga_qkv_rope(
    device float         *QK   [[buffer(0)]],
    device float         *VG   [[buffer(1)]],
    device const float   *CosR [[buffer(2)]],
    device const float   *SinR [[buffer(3)]],
    device const uint    *Lens [[buffer(4)]],
    constant GaQkvRopeArgs &p  [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint d  = tid & 63u;
    uint ft = tid >> 6u;
    uint h  = tgid.x;
    uint t  = tgid.y * 4u + ft;
    uint bi = tgid.z;
    uint hd = p.dk >> 1u;
    if (h >= p.H || t >= p.T_stride || d >= hd) return;

    uint T   = Lens[bi];
    ulong row = (ulong)(bi * p.T_stride + t);
    ulong ho  = (ulong)(h * p.dk + 2u * d);
    ulong qo  = row * (ulong)(2u * p.D) + ho;
    ulong ko  = qo + p.D;
    ulong vo  = row * (ulong)(3u * p.D) + ho;

    if (t >= T) {
        QK[qo] = 0.0f; QK[qo + 1u] = 0.0f;
        QK[ko] = 0.0f; QK[ko + 1u] = 0.0f;
        VG[vo] = 0.0f; VG[vo + 1u] = 0.0f;
        return;
    }

    float c = CosR[t * hd + d];
    float s = SinR[t * hd + d];

    float q0 = QK[qo], q1 = QK[qo + 1u];
    QK[qo]      = q0 * c - q1 * s;
    QK[qo + 1u] = q0 * s + q1 * c;

    float k0 = QK[ko], k1 = QK[ko + 1u];
    QK[ko]      = k0 * c - k1 * s;
    QK[ko + 1u] = k0 * s + k1 * c;

    float v0 = VG[vo],      gi0 = VG[vo + p.D];
    float v1 = VG[vo + 1u], gi1 = VG[vo + p.D + 1u];
    VG[vo]      = v0 * mtl_sigmoidf(gi0);
    VG[vo + 1u] = v1 * mtl_sigmoidf(gi1);
}

/* bfloat in-place interleaved RoPE + V*sigmoid(gate_in) (feeds ga_attn_nax_dk64). */
kernel void ga_qkv_rope_bf(
    device bfloat        *QK   [[buffer(0)]],
    device bfloat        *VG   [[buffer(1)]],
    device const float   *CosR [[buffer(2)]],
    device const float   *SinR [[buffer(3)]],
    device const uint    *Lens [[buffer(4)]],
    constant GaQkvRopeArgs &p  [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint d  = tid & 63u;
    uint ft = tid >> 6u;
    uint h  = tgid.x;
    uint t  = tgid.y * 4u + ft;
    uint bi = tgid.z;
    uint hd = p.dk >> 1u;
    if (h >= p.H || t >= p.T_stride || d >= hd) return;

    uint T    = Lens[bi];
    ulong row = (ulong)(bi * p.T_stride + t);
    ulong ho  = (ulong)(h * p.dk + 2u * d);
    ulong qo  = row * (ulong)(2u * p.D) + ho;
    ulong ko  = qo + p.D;
    ulong vo  = row * (ulong)(3u * p.D) + ho;

    if (t >= T) {
        QK[qo] = (bfloat)0.0f; QK[qo + 1u] = (bfloat)0.0f;
        QK[ko] = (bfloat)0.0f; QK[ko + 1u] = (bfloat)0.0f;
        VG[vo] = (bfloat)0.0f; VG[vo + 1u] = (bfloat)0.0f;
        return;
    }

    float c = CosR[t * hd + d];
    float s = SinR[t * hd + d];

    float q0 = (float)QK[qo], q1 = (float)QK[qo + 1u];
    QK[qo]      = (bfloat)(q0 * c - q1 * s);
    QK[qo + 1u] = (bfloat)(q0 * s + q1 * c);

    float k0 = (float)QK[ko], k1 = (float)QK[ko + 1u];
    QK[ko]      = (bfloat)(k0 * c - k1 * s);
    QK[ko + 1u] = (bfloat)(k0 * s + k1 * c);

    float v0 = (float)VG[vo],      gi0 = (float)VG[vo + p.D];
    float v1 = (float)VG[vo + 1u], gi1 = (float)VG[vo + p.D + 1u];
    VG[vo]      = (bfloat)(v0 * mtl_sigmoidf(gi0));
    VG[vo + 1u] = (bfloat)(v1 * mtl_sigmoidf(gi1));
}

/* GigaAM Zapformer direct device-bfloat NAX gated FlashAttention (dk=64):
 * Grid: (H, (T_stride + 31) / 32, B), TG: (128, 1, 1). */
struct GaAttnArgs {
    uint  T_stride, D, H, dk;
    float scale;
    uint  out_bf;
};

kernel void ga_attn_nax_dk64(
    device bfloat       *QK    [[buffer(0)]],
    device bfloat       *VG    [[buffer(1)]],
    device bfloat       *OutBF [[buffer(2)]],
    device const uint   *Lens  [[buffer(3)]],
    constant GaAttnArgs &p     [[buffer(4)]],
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
    const uint ho     = h * 64u;
    const uint S_qk   = 2u * p.D;
    const uint S_vg   = 3u * p.D;

    if (i0 >= T) {
        uint rows = (i0 < p.T_stride) ? min(32u, p.T_stride - i0) : 0u;
        uint tot  = rows * 64u;
        for (uint idx = tid; idx < tot; idx += 128u) {
            uint r = idx >> 6u, c = idx & 63u;
            OutBF[(ulong)(base_t + i0 + r) * (ulong)p.D + (ulong)(ho + c)] = (bfloat)0.0f;
        }
        return;
    }

    if (tid < 32u) { sM[tid] = -3.402823466e38f; sL[tid] = 0.0f; }

    device bfloat *Q_ch  = QK + (ulong)base_t * (ulong)S_qk;
    device bfloat *K_ch  = Q_ch + p.D;
    device bfloat *V_ch  = VG + (ulong)base_t * (ulong)S_vg;
    device bfloat *GO_ch = V_ch + 2u * p.D;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(Q_ch, dextents<int32_t, 2>((int)S_qk, (int)T));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(K_ch, dextents<int32_t, 2>((int)S_qk, (int)T));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(V_ch, dextents<int32_t, 2>((int)S_vg, (int)T));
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
    const bool full_q = (i0 + 32u <= T);

    for (uint j0 = 0u; j0 < T; j0 += 32u) {
        const uint nk = min(T - j0, 32u);
        auto s_acc = qk_op.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        if (full_q && j0 + 32u <= T) {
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

        if (j0 + 32u <= T) {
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
            uint gr  = i0 + row;
            if (gr < T) {
                float inv = 1.0f / sL[row];
                float go  = (float)GO_ch[(ulong)gr * (ulong)S_vg + (ulong)(ho + col)];
                float y   = (o_acc[i] * inv) * mtl_sigmoidf(go);
                OutBF[(ulong)(base_t + gr) * (ulong)p.D + (ulong)(ho + col)] = (bfloat)y;
            } else if (gr < p.T_stride) {
                OutBF[(ulong)(base_t + gr) * (ulong)p.D + (ulong)(ho + col)] = (bfloat)0.0f;
            }
        }
    }
}

/* ------------------------------------------------------------- ga_attn --- */
/* Batched Zapformer gated FlashAttention (BQ=32 x BK=32, dk <= 128, B <= 4).
 * Reads Q=QK, K=QK+D (stride 2*D), V=VG, gate_out=VG+2*D (stride 3*D).
 * Multiplies output by sigmoid(gate_out) and writes OutBF (out_bf=1) or OutF (0).
 * Grid: (H, (T_stride + 31) / 32, B), TG: (128, 1, 1). */
inline void ga_store_blk4(
    float4 v, float inv, device const float *GO, ulong row, uint D, uint ho, uint b, uint lx, uint dk,
    uint out_bf, device float *OutF, device bfloat *OutBF)
{
    uint col = b * 32u + lx * 4u;
    if (col >= dk) return;
    float4 sv = v * inv;
    float4 go = *(device const float4 *)(GO + row * (ulong)(3u * D) + (ulong)(ho + col));
    sv.x *= mtl_sigmoidf(go.x);
    sv.y *= mtl_sigmoidf(go.y);
    sv.z *= mtl_sigmoidf(go.z);
    sv.w *= mtl_sigmoidf(go.w);
    ulong base = row * (ulong)D + (ulong)(ho + col);
    if (out_bf) {
        OutBF[base + 0u] = (bfloat)sv.x; OutBF[base + 1u] = (bfloat)sv.y;
        OutBF[base + 2u] = (bfloat)sv.z; OutBF[base + 3u] = (bfloat)sv.w;
    } else {
        *(device float4 *)(OutF + base) = sv;
    }
}

kernel void ga_attn(
    device const float  *QK    [[buffer(0)]],
    device const float  *VG    [[buffer(1)]],
    device float        *OutF  [[buffer(2)]],
    device bfloat       *OutBF [[buffer(3)]],
    device const uint   *Lens  [[buffer(4)]],
    constant GaAttnArgs &p     [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float4 sQ[32][32];  /* 16,384 B */
    threadgroup float4 sKV[96][9];  /* 13,824 B: K as [32][9], or sS[32][36] + sV[16][32] */
    threadgroup float  *sS_raw = (threadgroup float *)&sKV[0][0];
    threadgroup float4 *sV_raw = &sKV[32][0];

    uint lx = tid & 7u;
    uint ly = tid >> 3u;
    uint h  = tgid.x;
    uint i0 = tgid.y * 32u;
    uint bi = tgid.z;
    uint T  = Lens[bi];
    uint base_t = bi * p.T_stride;
    uint nd4 = p.dk >> 2u;
    uint ho  = h * p.dk;
    uint S_qk = 2u * p.D;
    uint S_vg = 3u * p.D;
    device const float *Q  = QK;
    device const float *K  = QK + p.D;
    device const float *V  = VG;
    device const float *GO = VG + 2u * p.D;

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
        sQ[ly      ][d4] = *(device const float4 *)(Q + (ulong)qi0 * S_qk + ho + d4 * 4u);
        sQ[ly + 16u][d4] = *(device const float4 *)(Q + (ulong)qi1 * S_qk + ho + d4 * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_run0 = -3.402823466e38f, l_run0 = 0.0f;
    float m_run1 = -3.402823466e38f, l_run1 = 0.0f;
    float4 o00 = float4(0.0f), o01 = float4(0.0f), o02 = float4(0.0f), o03 = float4(0.0f);
    float4 o10 = float4(0.0f), o11 = float4(0.0f), o12 = float4(0.0f), o13 = float4(0.0f);

    for (uint j0 = 0u; j0 < T; j0 += 32u) {
        uint nk = min(T - j0, 32u);
        float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
        uint jj0 = base_t + ((j0 + ly < T) ? (j0 + ly) : (T - 1u));
        uint jj1 = base_t + ((j0 + ly + 16u < T) ? (j0 + ly + 16u) : (T - 1u));

        for (uint kd4 = 0u; kd4 < nd4; kd4 += 8u) {
            uint n4 = min(nd4 - kd4, 8u);
            if (lx < n4) {
                uint d_off = ho + (kd4 + lx) * 4u;
                sKV[ly      ][lx] = *(device const float4 *)(K + (ulong)jj0 * S_qk + d_off);
                sKV[ly + 16u][lx] = *(device const float4 *)(K + (ulong)jj1 * S_qk + d_off);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint dd = 0u; dd < n4; dd++) {
                float4 q0 = sQ[ly      ][kd4 + dd];
                float4 q1 = sQ[ly + 16u][kd4 + dd];
                float4 k0 = sKV[lx      ][dd], k1 = sKV[lx +  8u][dd];
                float4 k2 = sKV[lx + 16u][dd], k3 = sKV[lx + 24u][dd];
                s00 = f4_dot(q0, k0, s00); s01 = f4_dot(q0, k1, s01);
                s02 = f4_dot(q0, k2, s02); s03 = f4_dot(q0, k3, s03);
                s10 = f4_dot(q1, k0, s10); s11 = f4_dot(q1, k1, s11);
                s12 = f4_dot(q1, k2, s12); s13 = f4_dot(q1, k3, s13);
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
                sV_raw[ly * 32u + d4] = *(device const float4 *)(V + (ulong)jv * S_vg + ho + d4 * 4u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (p.dk == 64u) {
                for (uint k = 0u; k < nkc; k++) {
                    float w0 = sS_raw[ly * 36u + kc + k];
                    float w1 = sS_raw[(ly + 16u) * 36u + kc + k];
                    float4 vv0 = sV_raw[k * 32u + lx      ];
                    float4 vv1 = sV_raw[k * 32u + lx +  8u];
                    o00 = fma(w0, vv0, o00); o10 = fma(w1, vv0, o10);
                    o01 = fma(w0, vv1, o01); o11 = fma(w1, vv1, o11);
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
        ulong row0 = base_t + i0 + ly;
        ga_store_blk4(o00, inv0, GO, row0, p.D, ho, 0u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 32u) ga_store_blk4(o01, inv0, GO, row0, p.D, ho, 1u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 64u) ga_store_blk4(o02, inv0, GO, row0, p.D, ho, 2u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 96u) ga_store_blk4(o03, inv0, GO, row0, p.D, ho, 3u, lx, p.dk, p.out_bf, OutF, OutBF);
    } else if (i0 + ly < p.T_stride) {
        zero_attn_row(base_t + i0 + ly, p.D, ho, p.dk, lx, p.out_bf, OutF, OutBF);
    }
    if (i0 + ly + 16u < T) {
        float inv1 = 1.0f / l_run1;
        ulong row1 = base_t + i0 + ly + 16u;
        ga_store_blk4(o10, inv1, GO, row1, p.D, ho, 0u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 32u) ga_store_blk4(o11, inv1, GO, row1, p.D, ho, 1u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 64u) ga_store_blk4(o12, inv1, GO, row1, p.D, ho, 2u, lx, p.dk, p.out_bf, OutF, OutBF);
        if (p.dk > 96u) ga_store_blk4(o13, inv1, GO, row1, p.D, ho, 3u, lx, p.dk, p.out_bf, OutF, OutBF);
    } else if (i0 + ly + 16u < p.T_stride) {
        zero_attn_row(base_t + i0 + ly + 16u, p.D, ho, p.dk, lx, p.out_bf, OutF, OutBF);
    }
}

/* ------------------------------------------------------------- ga_conv --- */
/* Batched GigaAM global-mean depthwise conv module:
 * mode 0 = FP32 OutF, mode 1 = bfloat OutBF directly.
 * Grid: (D / 32, B, 1), TG: (256, 1, 1). */
struct GaConvArgs {
    uint T_stride, D, K, dw_off, dwb_off, wm_off, mode;
};

kernel void ga_conv(
    device const float  *In     [[buffer(0)]],
    device const float  *Params [[buffer(1)]],
    device float        *OutF   [[buffer(2)]],
    device bfloat       *OutBF  [[buffer(3)]],
    device const uint   *Lens   [[buffer(4)]],
    constant GaConvArgs &p      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float s_sum[8][33];
    threadgroup float s_in[32][33];

    uint lx  = tid & 31u;
    uint ly  = tid >> 5u;
    uint blk = tgid.x;
    uint bi  = tgid.y;
    uint c   = blk * 32u + lx;
    uint Tv  = Lens[bi];
    uint base_t = bi * p.T_stride;
    uint halfK  = p.K >> 1u;
    uint n_in   = 16u + p.K - 1u;

    float psum = 0.0f;
    for (uint t = ly; t < Tv; t += 8u)
        psum += In[(ulong)(base_t + t) * (2u * p.D) + c];
    s_sum[ly][lx] = psum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ly == 0u) {
        float tot = s_sum[0][lx];
        #pragma clang loop unroll(full)
        for (uint k = 1u; k < 8u; k++) tot += s_sum[k][lx];
        float mean = Tv ? (tot / (float)Tv) : 0.0f;
        s_sum[0][lx] = mean * Params[p.wm_off + c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float bias  = Params[p.dwb_off + c] + s_sum[0][lx];
    uint  wbase = p.dw_off + c * p.K;

    for (uint t0 = 0u; t0 < p.T_stride; t0 += 16u) {
        for (uint r = ly; r < n_in; r += 8u) {
            int tf = (int)t0 + (int)r - (int)halfK;
            s_in[r][lx] = (tf >= 0 && (uint)tf < Tv)
                ? In[(ulong)(base_t + (uint)tf) * (2u * p.D) + c]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint f = ly; f < 16u; f += 8u) {
            uint t = t0 + f;
            if (t < Tv) {
                float acc = 0.0f;
                for (uint j = 0u; j < p.K; j++)
                    acc = fma(Params[wbase + j], s_in[f + j][lx], acc);
                float gate = In[(ulong)(base_t + t) * (2u * p.D) + p.D + c];
                float y = mtl_swish_r((acc + bias) * mtl_sigmoidf(gate));
                ulong oidx = (ulong)(base_t + t) * p.D + c;
                if (p.mode == 0u) OutF[oidx]  = y;
                else              OutBF[oidx] = (bfloat)y;
            } else if (t < p.T_stride) {
                ulong oidx = (ulong)(base_t + t) * p.D + c;
                if (p.mode == 0u) OutF[oidx]  = 0.0f;
                else              OutBF[oidx] = (bfloat)0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

/* ------------------------------------------------------------- ga_post --- */
/* Multi-mode Zapformer per-frame vector kernel:
 *   mode 0: Stack init: Bypass = p0*X; nv = p1*X; X = Lres = nv; (+ OutBF if bf_out)
 *   mode 1: Layer post: v = Lres + 0.25*(X - Lres); v = RMSNorm(v, norm_off, p0=eps);
 *           if (film_off != 0xffffffff) v = v*(1 + gm) + be;
 *           X = Lres = v; Bypass += p1*v; (+ OutBF if bf_out)
 *   mode 2: Output scalar RmsNorm: s = p0 / sqrt(mean(X^2) + p1); X *= s; (+ OutBF if bf_out)
 *   mode 3: Zero padded tail frames [Lens[bi] .. T_stride) in X (Grid: (T_stride, B, 1))
 * For modes 0..2: Grid: (T, 1, 1), TG: (256, 1, 1). */
struct GaPostArgs {
    uint  T, D, norm_off, film_off;
    float p0, p1;
    uint  mode, bf_out;
};

kernel void ga_post(
    device float        *X      [[buffer(0)]],
    device float        *Bypass [[buffer(1)]],
    device float        *Lres   [[buffer(2)]],
    device const float  *Params [[buffer(3)]],
    device bfloat       *OutBF  [[buffer(4)]],
    device const uint   *Lens   [[buffer(5)]],
    constant GaPostArgs &p      [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float s_sg[8];

    if (p.mode == 3u) {
        uint t  = tgid.x;
        uint bi = tgid.y;
        uint Tv = Lens[bi];
        if (t < Tv || t >= p.T) return;
        ulong base = (ulong)(bi * p.T + t) * p.D;
        for (uint i = tid; i < p.D; i += 256u) X[base + i] = 0.0f;
        return;
    }

    uint t = tgid.x;
    if (t >= p.T) return;
    ulong base = (ulong)t * p.D;

    if (p.mode == 0u) {
        for (uint i = tid; i < p.D; i += 256u) {
            float x  = X[base + i];
            float nv = p.p1 * x;
            Bypass[base + i] = p.p0 * x;
            X[base + i]      = nv;
            Lres[base + i]   = nv;
            if (p.bf_out) OutBF[base + i] = (bfloat)nv;
        }
        return;
    }

    if (p.mode == 2u) {
        float vsum = 0.0f;
        for (uint i = tid; i < p.D; i += 256u) {
            float v = X[base + i];
            vsum += v * v;
        }
        float s = p.p0 / sqrt(block_sum_256(vsum, tid, s_sg) / (float)p.D + p.p1);
        for (uint i = tid; i < p.D; i += 256u) {
            float v = X[base + i] * s;
            X[base + i] = v;
            if (p.bf_out) OutBF[base + i] = (bfloat)v;
        }
        return;
    }

    /* mode == 1 */
    bool has_film = (p.film_off != 0xffffffffu);
    float vsum = 0.0f;
    for (uint i = tid; i < p.D; i += 256u) {
        float l = Lres[base + i];
        float v = l + 0.25f * (X[base + i] - l);
        vsum += v * v;
    }
    float inv = 1.0f / sqrt(block_sum_256(vsum, tid, s_sg) / (float)p.D + p.p0);
    for (uint i = tid; i < p.D; i += 256u) {
        float l = Lres[base + i];
        float v = l + 0.25f * (X[base + i] - l);
        v = (v * inv) * Params[p.norm_off + i];
        if (has_film)
            v = v * (1.0f + Params[p.film_off + i]) + Params[p.film_off + p.D + i];
        X[base + i]      = v;
        Lres[base + i]   = v;
        Bypass[base + i] = Bypass[base + i] + p.p1 * v;
        if (p.bf_out) OutBF[base + i] = (bfloat)v;
    }
}
