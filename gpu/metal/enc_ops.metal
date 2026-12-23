/* Encoder & diarizer elementwise / norm / conv / RoPE Metal 4 kernels. */
#include "mtl_defs.h"

/* --------------------------------------------------------- layernorm --- */
/* LayerNorm (mode bit2=0) or RMSNorm (mode bit2=1):
 *   mode & 3 == 0: FP32 output (safe for in-place OutF == X)
 *   mode & 3 == 1: bfloat output directly to OutBF (feeds gemm_w8_bf16!)
 *   mode & 3 == 2: both FP32 (OutF) and bfloat (OutBF)
 * Grid: (T, 1, 1), TG: (256, 1, 1). */
struct LayerNormArgs {
    uint  T;
    uint  D;
    uint  w_off;
    uint  b_off;
    uint  mode;
    float eps;
};

kernel void layernorm(
    device const float    *X      [[buffer(0)]],
    device const float    *Params [[buffer(1)]],
    device float          *OutF   [[buffer(2)]],
    device bfloat         *OutBF  [[buffer(3)]],
    constant LayerNormArgs &p     [[buffer(4)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float s_sg[8];
    if (t >= p.T) return;

    const bool rms   = (p.mode & 4u) != 0u;
    const uint omode = p.mode & 3u;
    const uint D     = p.D;
    const ulong base = (ulong)t * (ulong)D;

    if (D <= 1024u) {
        uint e = tid * 4u;
        bool valid = e < D;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid) {
            v0 = X[base + e + 0u];
            v1 = X[base + e + 1u];
            v2 = X[base + e + 2u];
            v3 = X[base + e + 3u];
        }
        if (!rms) {
            float s = block_sum_256((v0 + v1) + (v2 + v3), tid, s_sg);
            float mean = s / (float)D;
            if (valid) { v0 -= mean; v1 -= mean; v2 -= mean; v3 -= mean; }
        }
        float vsum = valid ? ((v0 * v0 + v1 * v1) + (v2 * v2 + v3 * v3)) : 0.0f;
        float tot_v = block_sum_256(vsum, tid, s_sg);
        float inv_std = 1.0f / sqrt(tot_v / (float)D + p.eps);

        if (valid) {
            v0 = (v0 * inv_std) * Params[p.w_off + e + 0u];
            v1 = (v1 * inv_std) * Params[p.w_off + e + 1u];
            v2 = (v2 * inv_std) * Params[p.w_off + e + 2u];
            v3 = (v3 * inv_std) * Params[p.w_off + e + 3u];
            if (!rms) {
                v0 += Params[p.b_off + e + 0u];
                v1 += Params[p.b_off + e + 1u];
                v2 += Params[p.b_off + e + 2u];
                v3 += Params[p.b_off + e + 3u];
            }
            if (omode == 0u || omode == 2u) {
                OutF[base + e + 0u] = v0; OutF[base + e + 1u] = v1;
                OutF[base + e + 2u] = v2; OutF[base + e + 3u] = v3;
            }
            if (omode == 1u || omode == 2u) {
                OutBF[base + e + 0u] = (bfloat)v0; OutBF[base + e + 1u] = (bfloat)v1;
                OutBF[base + e + 2u] = (bfloat)v2; OutBF[base + e + 3u] = (bfloat)v3;
            }
        }
        return;
    }

    if (D <= 2048u) {
        uint e0 = tid * 4u, e1 = 1024u + tid * 4u;
        bool v_hi = e1 < D;
        float a0 = X[base + e0 + 0u], a1 = X[base + e0 + 1u];
        float a2 = X[base + e0 + 2u], a3 = X[base + e0 + 3u];
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (v_hi) {
            b0 = X[base + e1 + 0u]; b1 = X[base + e1 + 1u];
            b2 = X[base + e1 + 2u]; b3 = X[base + e1 + 3u];
        }
        if (!rms) {
            float sa = (a0 + a1) + (a2 + a3);
            float sb = v_hi ? ((b0 + b1) + (b2 + b3)) : 0.0f;
            float mean = block_sum_256(sa + sb, tid, s_sg) / (float)D;
            a0 -= mean; a1 -= mean; a2 -= mean; a3 -= mean;
            if (v_hi) { b0 -= mean; b1 -= mean; b2 -= mean; b3 -= mean; }
        }
        float va = (a0 * a0 + a1 * a1) + (a2 * a2 + a3 * a3);
        float vb = v_hi ? ((b0 * b0 + b1 * b1) + (b2 * b2 + b3 * b3)) : 0.0f;
        float inv_std = 1.0f / sqrt(block_sum_256(va + vb, tid, s_sg) / (float)D + p.eps);

        a0 = (a0 * inv_std) * Params[p.w_off + e0 + 0u];
        a1 = (a1 * inv_std) * Params[p.w_off + e0 + 1u];
        a2 = (a2 * inv_std) * Params[p.w_off + e0 + 2u];
        a3 = (a3 * inv_std) * Params[p.w_off + e0 + 3u];
        if (!rms) {
            a0 += Params[p.b_off + e0 + 0u]; a1 += Params[p.b_off + e0 + 1u];
            a2 += Params[p.b_off + e0 + 2u]; a3 += Params[p.b_off + e0 + 3u];
        }
        if (v_hi) {
            b0 = (b0 * inv_std) * Params[p.w_off + e1 + 0u];
            b1 = (b1 * inv_std) * Params[p.w_off + e1 + 1u];
            b2 = (b2 * inv_std) * Params[p.w_off + e1 + 2u];
            b3 = (b3 * inv_std) * Params[p.w_off + e1 + 3u];
            if (!rms) {
                b0 += Params[p.b_off + e1 + 0u]; b1 += Params[p.b_off + e1 + 1u];
                b2 += Params[p.b_off + e1 + 2u]; b3 += Params[p.b_off + e1 + 3u];
            }
        }
        if (omode == 0u || omode == 2u) {
            OutF[base + e0 + 0u] = a0; OutF[base + e0 + 1u] = a1;
            OutF[base + e0 + 2u] = a2; OutF[base + e0 + 3u] = a3;
            if (v_hi) {
                OutF[base + e1 + 0u] = b0; OutF[base + e1 + 1u] = b1;
                OutF[base + e1 + 2u] = b2; OutF[base + e1 + 3u] = b3;
            }
        }
        if (omode == 1u || omode == 2u) {
            OutBF[base + e0 + 0u] = (bfloat)a0; OutBF[base + e0 + 1u] = (bfloat)a1;
            OutBF[base + e0 + 2u] = (bfloat)a2; OutBF[base + e0 + 3u] = (bfloat)a3;
            if (v_hi) {
                OutBF[base + e1 + 0u] = (bfloat)b0; OutBF[base + e1 + 1u] = (bfloat)b1;
                OutBF[base + e1 + 2u] = (bfloat)b2; OutBF[base + e1 + 3u] = (bfloat)b3;
            }
        }
        return;
    }

    /* General path D > 2048 */
    float mean = 0.0f;
    if (!rms) {
        float sum = 0.0f;
        for (uint i = tid; i < D; i += 256u) sum += X[base + i];
        mean = block_sum_256(sum, tid, s_sg) / (float)D;
    }
    float vsum = 0.0f;
    for (uint i = tid; i < D; i += 256u) {
        float c = X[base + i] - mean;
        vsum += c * c;
    }
    float inv_std = 1.0f / sqrt(block_sum_256(vsum, tid, s_sg) / (float)D + p.eps);

    for (uint off = 0u; off < D; off += 256u) {
        uint e = off + tid;
        float v = 0.0f;
        if (e < D) {
            v = ((X[base + e] - mean) * inv_std) * Params[p.w_off + e];
            if (!rms) v += Params[p.b_off + e];
        }
        if (omode == 0u || omode == 2u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (e < D) OutF[base + e] = v;
        }
        if (omode == 1u || omode == 2u) {
            if (e < D) OutBF[base + e] = (bfloat)v;
        }
    }
}

/* --------------------------------------------------------- conv3x3s2 --- */
/* 2D 3x3 stride-2 conv (conv0: cin=1 -> C, or dw1/dw2: depthwise C -> C).
 * flags: bit0=dw, bit1=ReLU, bit2=SiLU, bit3=write bfloat OutBF instead of float OutF.
 * Grid: ((C + 63) / 64, Fo, (To + 3) / 4), TG: (64, 1, 1). */
struct Conv3x3Args {
    uint Ti;
    uint Fi;
    uint C;
    uint w_off;
    uint b_off;
    uint flags;
};

kernel void conv3x3s2(
    device const float    *In     [[buffer(0)]],
    device const float    *Params [[buffer(1)]],
    device float          *OutF   [[buffer(2)]],
    device bfloat         *OutBF  [[buffer(3)]],
    constant Conv3x3Args  &p      [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint c = tgid.x * 64u + tid;
    uint f = tgid.y;
    uint t = tgid.z * 4u;
    if (c >= p.C) return;

    uint Fo    = (p.Fi + 1u) >> 1u;
    uint To    = (p.Ti + 1u) >> 1u;
    bool dw    = (p.flags & 1u) != 0u;
    uint cin   = dw ? p.C : 1u;
    uint lane  = dw ? c : 0u;
    uint wbase = p.w_off + c * 9u;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (t > 0u && f > 0u && t * 2u + 7u < p.Ti && f * 2u + 1u < p.Fi) {
        uint stride = 2u * p.Fi * cin;
        for (uint i = 0u; i < 3u; i++) {
            for (uint j = 0u; j < 3u; j++) {
                uint idx = ((2u * t + i - 1u) * p.Fi + (2u * f + j - 1u)) * cin + lane;
                float w = Params[wbase + 3u * i + j];
                #pragma clang loop unroll(full)
                for (uint u = 0u; u < 4u; u++)
                    acc[u] = fma(w, In[idx + u * stride], acc[u]);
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
                    if (ti < p.Ti) {
                        uint ix = (ti * p.Fi + fi) * cin + lane;
                        acc[u] = fma(w, In[ix], acc[u]);
                    }
                }
            }
        }
    }
    float bias = Params[p.b_off + c];
    bool out_bf = (p.flags & 8u) != 0u;
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 4u; u++) {
        if (t + u >= To) continue;
        float v = acc[u] + bias;
        if ((p.flags & 2u) != 0u)      v = v > 0.0f ? v : 0.0f;
        else if ((p.flags & 4u) != 0u) v = v * mtl_sigmoidf(v);
        uint oidx = ((t + u) * Fo + f) * p.C + c;
        if (out_bf) OutBF[oidx] = (bfloat)v;
        else        OutF[oidx]  = v;
    }
}

/* ------------------------------------------------------- conv_glu_dw --- */
/* Fused GLU + 1D Depthwise Conv (odd K <= 17) + BN + SiLU, B <= 4 chunks.
 * mode 0 = FP32 OutF, mode 1 = bfloat OutBF directly.
 * Grid: (D / 32, (T_stride + 15) / 16, B), TG: (256, 1, 1). */
struct ConvGluArgs {
    uint T_stride;
    uint D;
    uint K;
    uint dw_off;
    uint dwb_off;
    uint mode;
};

kernel void conv_glu_dw(
    device const float   *In     [[buffer(0)]],
    device const float   *Params [[buffer(1)]],
    device float         *OutF   [[buffer(2)]],
    device bfloat        *OutBF  [[buffer(3)]],
    device const uint    *Lens   [[buffer(4)]],
    constant ConvGluArgs &p      [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float s_glu[32][33];

    uint lx = tid & 31u;
    uint ly = tid >> 5u; /* 0..7 */
    uint c0 = tgid.x * 32u;
    uint t0 = tgid.y * 16u;
    uint bi = tgid.z;
    uint T  = Lens[bi];
    uint base_t = bi * p.T_stride;
    uint c      = c0 + lx;
    uint halfK  = p.K >> 1u;
    uint n_in   = 16u + p.K - 1u;

    for (uint r = ly; r < n_in; r += 8u) {
        int tf = (int)t0 + (int)r - (int)halfK;
        if (tf >= 0 && tf < (int)T) {
            ulong base = (ulong)(base_t + (uint)tf) * (ulong)(2u * p.D) + (ulong)c;
            float a = In[base];
            float b = In[base + p.D];
            s_glu[r][lx] = a * mtl_sigmoidf(b);
        } else {
            s_glu[r][lx] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float bias = Params[p.dwb_off + c];
    uint wbase = p.dw_off + c * p.K;

    for (uint f = ly; f < 16u; f += 8u) {
        uint t = t0 + f;
        if (t < T) {
            float acc = 0.0f;
            for (uint j = 0u; j < p.K; j++)
                acc = fma(Params[wbase + j], s_glu[f + j][lx], acc);
            float v = acc + bias;
            float y = v * mtl_sigmoidf(v);
            ulong oidx = (ulong)(base_t + t) * (ulong)p.D + (ulong)c;
            if (p.mode == 0u) OutF[oidx]  = y;
            else              OutBF[oidx] = (bfloat)y;
        } else if (t < p.T_stride) {
            ulong oidx = (ulong)(base_t + t) * (ulong)p.D + (ulong)c;
            if (p.mode == 0u) OutF[oidx]  = 0.0f;
            else              OutBF[oidx] = (bfloat)0.0f;
        }
    }
}

/* ---------------------------------------------------------- diar_ops --- */
/* mode 0: 3-frame taps concat In[A][B] -> OutBF[A][3*B] (or OutF if mode==2)
 * mode 1: sigmoid + strip S16 padding In[A][C] -> OutF[A][B]
 * Grid: ((total + 255) / 256, 1, 1), TG: (256, 1, 1). */
struct DiarOpsArgs {
    uint A;
    uint B;
    uint C;
    uint mode;
};

kernel void diar_ops(
    device const float   *In    [[buffer(0)]],
    device float         *OutF  [[buffer(1)]],
    device bfloat        *OutBF [[buffer(2)]],
    constant DiarOpsArgs &p     [[buffer(3)]],
    uint idx [[thread_position_in_grid]])
{
    if (p.mode == 0u || p.mode == 2u) {
        uint P3 = 3u * p.B;
        if (idx >= p.A * P3) return;
        uint t   = idx / P3;
        uint rem = idx - t * P3;
        uint k   = rem / p.B;
        uint c   = rem - k * p.B;
        int src  = (int)t + (int)k - 1;
        float v  = (src >= 0 && src < (int)p.A) ? In[(uint)src * p.B + c] : 0.0f;
        if (p.mode == 0u) OutBF[idx] = (bfloat)v;
        else              OutF[idx]  = v;
    } else {
        if (idx >= p.A * p.B) return;
        uint r = idx / p.B;
        uint s = idx - r * p.B;
        OutF[idx] = mtl_sigmoidf(In[r * p.C + s]);
    }
}

/* ----------------------------------------------------- cohere_swiglu --- */
/* y = silu(G) * U; mode 0 = FP32 OutF, mode 1 = bfloat OutBF.
 * Grid: ((T * N + 255) / 256, 1, 1), TG: (256, 1, 1). */
struct SwigluArgs {
    uint T;
    uint N;
    uint mode;
};

kernel void cohere_swiglu(
    device const float  *G     [[buffer(0)]],
    device const float  *U     [[buffer(1)]],
    device float        *OutF  [[buffer(2)]],
    device bfloat       *OutBF [[buffer(3)]],
    constant SwigluArgs &p     [[buffer(4)]],
    uint idx [[thread_position_in_grid]])
{
    if (idx >= p.T * p.N) return;
    float g = G[idx];
    float y = (g * mtl_sigmoidf(g)) * U[idx];
    if (p.mode == 0u) OutF[idx]  = y;
    else              OutBF[idx] = (bfloat)y;
}

/* ------------------------------------------------ cohere_qknorm_rope --- */
/* Fused per-head QK-RMSNorm + RoPE rotation in-place across B <= 4 chunks.
 * Supports stride S_in (D or 3*D for fused QKV buffer!).
 * Grid: (2 * H, T_stride, B), TG: (128, 1, 1). */
struct QkNormRopeArgs {
    uint  T_stride;
    uint  S_in;
    uint  H;
    uint  dk;
    uint  qn_off;
    uint  kn_off;
    float eps;
};

kernel void cohere_qknorm_rope(
    device float            *Q      [[buffer(0)]],
    device float            *K      [[buffer(1)]],
    device const float      *Params [[buffer(2)]],
    device const float      *CosR   [[buffer(3)]],
    device const float      *SinR   [[buffer(4)]],
    device const uint       *Lens   [[buffer(5)]],
    constant QkNormRopeArgs &p      [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float s_sg[4];
    uint t  = tgid.y;
    uint bi = tgid.z;
    uint T  = Lens[bi];
    if (t >= T) return;

    bool is_k = tgid.x >= p.H;
    uint h    = is_k ? (tgid.x - p.H) : tgid.x;
    uint h2   = p.dk >> 1u;
    uint sg   = tid >> 5u;
    uint lane = tid & 31u;
    ulong base = (ulong)(bi * p.T_stride + t) * (ulong)p.S_in + (ulong)(h * p.dk);

    float a = 0.0f, b = 0.0f;
    if (tid < h2) {
        if (is_k) { a = K[base + tid]; b = K[base + tid + h2]; }
        else      { a = Q[base + tid]; b = Q[base + tid + h2]; }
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
    float inv = 1.0f / sqrt(s_sg[0] / (float)p.dk + p.eps);

    if (tid < h2) {
        uint noff = is_k ? p.kn_off : p.qn_off;
        a = (a * inv) * Params[noff + tid];
        b = (b * inv) * Params[noff + tid + h2];
        float c = CosR[t * h2 + tid];
        float s = SinR[t * h2 + tid];
        float ra = a * c - b * s;
        float rb = b * c + a * s;
        if (is_k) { K[base + tid] = ra; K[base + tid + h2] = rb; }
        else      { Q[base + tid] = ra; Q[base + tid + h2] = rb; }
    }
}

/* bfloat in-place QK-RMSNorm + RoPE (feeds direct device-bfloat NAX cohere_attn_nax). */
kernel void cohere_qknorm_rope_bf(
    device bfloat           *Q      [[buffer(0)]],
    device bfloat           *K      [[buffer(1)]],
    device const float      *Params [[buffer(2)]],
    device const float      *CosR   [[buffer(3)]],
    device const float      *SinR   [[buffer(4)]],
    device const uint       *Lens   [[buffer(5)]],
    constant QkNormRopeArgs &p      [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    threadgroup float s_sg[4];
    uint t  = tgid.y;
    uint bi = tgid.z;
    uint T  = Lens[bi];
    if (t >= T) return;

    bool is_k = tgid.x >= p.H;
    uint h    = is_k ? (tgid.x - p.H) : tgid.x;
    uint h2   = p.dk >> 1u;
    uint sg   = tid >> 5u;
    uint lane = tid & 31u;
    ulong base = (ulong)(bi * p.T_stride + t) * (ulong)p.S_in + (ulong)(h * p.dk);

    float a = 0.0f, b = 0.0f;
    if (tid < h2) {
        if (is_k) { a = (float)K[base + tid]; b = (float)K[base + tid + h2]; }
        else      { a = (float)Q[base + tid]; b = (float)Q[base + tid + h2]; }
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
    float inv = 1.0f / sqrt(s_sg[0] / (float)p.dk + p.eps);

    if (tid < h2) {
        uint noff = is_k ? p.kn_off : p.qn_off;
        a = (a * inv) * Params[noff + tid];
        b = (b * inv) * Params[noff + tid + h2];
        float c = CosR[t * h2 + tid];
        float s = SinR[t * h2 + tid];
        float ra = a * c - b * s;
        float rb = b * c + a * s;
        if (is_k) { K[base + tid] = (bfloat)ra; K[base + tid + h2] = (bfloat)rb; }
        else      { Q[base + tid] = (bfloat)ra; Q[base + tid + h2] = (bfloat)rb; }
    }
}

/* ------------------------------------------------------------ rope_qk --- */
/* In-place RoPE rotation on Q and K (row stride S_in = D or 3*D, dk <= 128).
 * Grid: (H, (T + 7) / 8, 1), TG: (128, 1, 1). */
struct RopeQkArgs {
    uint T;
    uint S_in;
    uint H;
    uint dk;
};

kernel void rope_qk(
    device float       *Q    [[buffer(0)]],
    device float       *K    [[buffer(1)]],
    device const float *CosR [[buffer(2)]],
    device const float *SinR [[buffer(3)]],
    constant RopeQkArgs &p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint p4   = tid & 15u;
    uint ft   = tid >> 4u;
    uint h    = tgid.x;
    uint t    = tgid.y * 8u + ft;
    uint h2   = p.dk >> 1u;
    uint h2_4 = h2 >> 2u;
    if (t >= p.T || p4 >= h2_4) return;

    uint off  = p4 * 4u;
    ulong ro  = (ulong)t * (ulong)p.S_in + (ulong)(h * p.dk + off);
    ulong co  = (ulong)t * (ulong)h2 + (ulong)off;

    float4 c  = *(device const float4 *)(CosR + co);
    float4 s  = *(device const float4 *)(SinR + co);

    float4 qa = *(device const float4 *)(Q + ro);
    float4 qb = *(device const float4 *)(Q + ro + h2);
    *(device float4 *)(Q + ro)      = qa * c - qb * s;
    *(device float4 *)(Q + ro + h2) = qb * c + qa * s;

    float4 ka = *(device const float4 *)(K + ro);
    float4 kb = *(device const float4 *)(K + ro + h2);
    *(device float4 *)(K + ro)      = ka * c - kb * s;
    *(device float4 *)(K + ro + h2) = kb * c + ka * s;
}

/* bfloat in-place RoPE rotation (feeds direct device-bfloat NAX rope_attn_nax). */
kernel void rope_qk_bf(
    device bfloat      *Q    [[buffer(0)]],
    device bfloat      *K    [[buffer(1)]],
    device const float *CosR [[buffer(2)]],
    device const float *SinR [[buffer(3)]],
    constant RopeQkArgs &p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    uint p4   = tid & 15u;
    uint ft   = tid >> 4u;
    uint h    = tgid.x;
    uint t    = tgid.y * 8u + ft;
    uint h2   = p.dk >> 1u;
    uint h2_4 = h2 >> 2u;
    if (t >= p.T || p4 >= h2_4) return;

    uint off  = p4 * 4u;
    ulong ro  = (ulong)t * (ulong)p.S_in + (ulong)(h * p.dk + off);
    ulong co  = (ulong)t * (ulong)h2 + (ulong)off;

    float4 c  = *(device const float4 *)(CosR + co);
    float4 s  = *(device const float4 *)(SinR + co);

    float4 qa = float4(*(device const bfloat4 *)(Q + ro));
    float4 qb = float4(*(device const bfloat4 *)(Q + ro + h2));
    *(device bfloat4 *)(Q + ro)      = bfloat4(qa * c - qb * s);
    *(device bfloat4 *)(Q + ro + h2) = bfloat4(qb * c + qa * s);

    float4 ka = float4(*(device const bfloat4 *)(K + ro));
    float4 kb = float4(*(device const bfloat4 *)(K + ro + h2));
    *(device bfloat4 *)(K + ro)      = bfloat4(ka * c - kb * s);
    *(device bfloat4 *)(K + ro + h2) = bfloat4(kb * c + ka * s);
}

/* Bounded synthetic stall for PIQUITO_GPU_STALL / tests/lostcheck:
 * runs N arithmetic iterations in one thread (~100-300 ms, safely under macOS
 * watchdog) so wait_bound times out via the real polling path. */
kernel void pk_stall(
    device volatile uint *sink [[buffer(0)]],
    constant uint        &iters [[buffer(1)]])
{
    uint x = 0x12345678u;
    for (uint i = 0u; i < iters; i++) {
        x = x * 1664525u + 1013904223u;
        x ^= (x >> 13u);
    }
    sink[0] = x;
}
