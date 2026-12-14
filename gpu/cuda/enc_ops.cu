/* Encoder & diarizer elementwise / norm / conv / quantize CUDA kernels
 * (sm_61+, PTX 7.0). All kernels use flat 1D blocks and exact IEEE rounding.
 */
#include "cu_defs.cuh"

/* ---------------------------------------------------------- quant_q8 --- */
/* Convert FP32 [T][N] (N % 32 == 0) to PK_Q8 qb=32 (OutU [T][N/4], OutD [T][N/32])
 * with optional pre-activation (act: 0=none, 1=relu, 2=silu, 3=gelu).
 * 8 threads per 32-element block, 32 blocks per 256-thread CTA (warp-shuffle reduction!).
 * Grid: ((T * (N/32) + 31) / 32, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void quant_q8(
    const float *X, u32 *OutU, float *OutD,
    u32 T, u32 N, u32 act)
{
    u32 tid        = tid_x();
    u32 g_blk      = cta_x() * 32u + (tid >> 3u);
    u32 lane8      = tid & 7u;
    u32 total_blks = T * (N >> 5u);
    bool valid     = g_blk < total_blks;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (valid) {
        u32 e = g_blk * 32u + lane8 * 4u;
        v0 = X[e + 0u];
        v1 = X[e + 1u];
        v2 = X[e + 2u];
        v3 = X[e + 3u];
        if (act != 0u) {
            v0 = cu_act_mode(v0, act);
            v1 = cu_act_mode(v1, act);
            v2 = cu_act_mode(v2, act);
            v3 = cu_act_mode(v3, act);
        }
    }
    cu_quant8_group(v0, v1, v2, v3, lane8,
                    valid ? &OutU[g_blk * 8u + lane8] : (u32 *)0,
                    valid ? &OutD[g_blk] : (float *)0,
                    valid);
}

/* --------------------------------------------------------- layernorm --- */
/* LayerNorm (mode bit2=0) or RMSNorm (mode bit2=1):
 *   mode & 3 == 0: FP32 output (safe for in-place OutF == X)
 *   mode & 3 == 1: fused norm + PK_Q8 qb=32 quantize (OutU, OutD)
 * Grid: (T, 1, 1), Block: (256, 1, 1). */
static __device__ inline float block_sum_256(float val, float *s_warp) {
    u32 tid  = tid_x();
    u32 warp = tid >> 5u;
    u32 lane = tid & 31u;
    val = add_rn(val, shfl_bfly_f32(val, 16u));
    val = add_rn(val, shfl_bfly_f32(val, 8u));
    val = add_rn(val, shfl_bfly_f32(val, 4u));
    val = add_rn(val, shfl_bfly_f32(val, 2u));
    val = add_rn(val, shfl_bfly_f32(val, 1u));
    if (lane == 0u) s_warp[warp] = val;
    sync_threads();
    float tot = (lane < 8u) ? s_warp[lane] : 0.0f;
    if (warp == 0u) {
        tot = add_rn(tot, shfl_bfly_f32(tot, 4u));
        tot = add_rn(tot, shfl_bfly_f32(tot, 2u));
        tot = add_rn(tot, shfl_bfly_f32(tot, 1u));
        if (lane == 0u) s_warp[0] = tot;
    }
    sync_threads();
    float res = s_warp[0];
    sync_threads();
    return res;
}

extern "C" __global__ void layernorm(
    const float *X, const float *Params,
    float *OutF, u32 *OutU, float *OutD,
    u32 T, u32 D, u32 w_off, u32 b_off, u32 mode, float eps)
{
    __shared__ float s_warp[8];

    u32 t     = cta_x();
    u32 tid   = tid_x();
    if (t >= T) return;

    bool rms   = (mode & 4u) != 0u;
    u32  omode = mode & 3u;
    u32  base  = t * D;
    u32  nb    = D >> 5u;
    u32  D4    = D >> 2u;

    if (D <= 1024u) {
        u32 e = tid * 4u;
        bool valid = e < D;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid) {
            v0 = X[base + e + 0u];
            v1 = X[base + e + 1u];
            v2 = X[base + e + 2u];
            v3 = X[base + e + 3u];
        }
        if (!rms) {
            float s = block_sum_256(add_rn(add_rn(v0, v1), add_rn(v2, v3)), s_warp);
            float mean = div_rn(s, (float)D);
            if (valid) {
                v0 = sub_rn(v0, mean);
                v1 = sub_rn(v1, mean);
                v2 = sub_rn(v2, mean);
                v3 = sub_rn(v3, mean);
            }
        }
        float vsum = valid
            ? add_rn(add_rn(mul_rn(v0, v0), mul_rn(v1, v1)),
                     add_rn(mul_rn(v2, v2), mul_rn(v3, v3)))
            : 0.0f;
        float tot_v = block_sum_256(vsum, s_warp);
        float inv_std = div_rn(1.0f, sqrt_rn(add_rn(div_rn(tot_v, (float)D), eps)));

        if (valid) {
            v0 = mul_rn(mul_rn(v0, inv_std), Params[w_off + e + 0u]);
            v1 = mul_rn(mul_rn(v1, inv_std), Params[w_off + e + 1u]);
            v2 = mul_rn(mul_rn(v2, inv_std), Params[w_off + e + 2u]);
            v3 = mul_rn(mul_rn(v3, inv_std), Params[w_off + e + 3u]);
            if (!rms) {
                v0 = add_rn(v0, Params[b_off + e + 0u]);
                v1 = add_rn(v1, Params[b_off + e + 1u]);
                v2 = add_rn(v2, Params[b_off + e + 2u]);
                v3 = add_rn(v3, Params[b_off + e + 3u]);
            }
        }
        if (omode == 0u) {
            if (valid) {
                OutF[base + e + 0u] = v0;
                OutF[base + e + 1u] = v1;
                OutF[base + e + 2u] = v2;
                OutF[base + e + 3u] = v3;
            }
            return;
        }
        u32 blk   = tid >> 3u;
        u32 lane8 = tid & 7u;
        cu_quant8_group(v0, v1, v2, v3, lane8,
                        valid ? &OutU[t * D4 + tid] : (u32 *)0,
                        valid ? &OutD[t * nb + blk] : (float *)0,
                        valid);
        return;
    }

    if (D <= 2048u) {
        /* 1-pass register path for 1024 < D <= 2048 (Cohere 2B D=1280, Qwen 1.7B D=2048) */
        u32 e0 = tid * 4u, e1 = 1024u + tid * 4u;
        bool v_hi = e1 < D;
        float a0 = X[base + e0 + 0u], a1 = X[base + e0 + 1u];
        float a2 = X[base + e0 + 2u], a3 = X[base + e0 + 3u];
        float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
        if (v_hi) {
            b0 = X[base + e1 + 0u]; b1 = X[base + e1 + 1u];
            b2 = X[base + e1 + 2u]; b3 = X[base + e1 + 3u];
        }
        if (!rms) {
            float sa = add_rn(add_rn(a0, a1), add_rn(a2, a3));
            float sb = v_hi ? add_rn(add_rn(b0, b1), add_rn(b2, b3)) : 0.0f;
            float mean = div_rn(block_sum_256(add_rn(sa, sb), s_warp), (float)D);
            a0 = sub_rn(a0, mean); a1 = sub_rn(a1, mean);
            a2 = sub_rn(a2, mean); a3 = sub_rn(a3, mean);
            if (v_hi) {
                b0 = sub_rn(b0, mean); b1 = sub_rn(b1, mean);
                b2 = sub_rn(b2, mean); b3 = sub_rn(b3, mean);
            }
        }
        float va = add_rn(add_rn(mul_rn(a0, a0), mul_rn(a1, a1)),
                          add_rn(mul_rn(a2, a2), mul_rn(a3, a3)));
        float vb = v_hi ? add_rn(add_rn(mul_rn(b0, b0), mul_rn(b1, b1)),
                                 add_rn(mul_rn(b2, b2), mul_rn(b3, b3))) : 0.0f;
        float tot_v = block_sum_256(add_rn(va, vb), s_warp);
        float inv_std = div_rn(1.0f, sqrt_rn(add_rn(div_rn(tot_v, (float)D), eps)));

        a0 = mul_rn(mul_rn(a0, inv_std), Params[w_off + e0 + 0u]);
        a1 = mul_rn(mul_rn(a1, inv_std), Params[w_off + e0 + 1u]);
        a2 = mul_rn(mul_rn(a2, inv_std), Params[w_off + e0 + 2u]);
        a3 = mul_rn(mul_rn(a3, inv_std), Params[w_off + e0 + 3u]);
        if (!rms) {
            a0 = add_rn(a0, Params[b_off + e0 + 0u]);
            a1 = add_rn(a1, Params[b_off + e0 + 1u]);
            a2 = add_rn(a2, Params[b_off + e0 + 2u]);
            a3 = add_rn(a3, Params[b_off + e0 + 3u]);
        }
        if (v_hi) {
            b0 = mul_rn(mul_rn(b0, inv_std), Params[w_off + e1 + 0u]);
            b1 = mul_rn(mul_rn(b1, inv_std), Params[w_off + e1 + 1u]);
            b2 = mul_rn(mul_rn(b2, inv_std), Params[w_off + e1 + 2u]);
            b3 = mul_rn(mul_rn(b3, inv_std), Params[w_off + e1 + 3u]);
            if (!rms) {
                b0 = add_rn(b0, Params[b_off + e1 + 0u]);
                b1 = add_rn(b1, Params[b_off + e1 + 1u]);
                b2 = add_rn(b2, Params[b_off + e1 + 2u]);
                b3 = add_rn(b3, Params[b_off + e1 + 3u]);
            }
        }
        if (omode == 0u) {
            OutF[base + e0 + 0u] = a0; OutF[base + e0 + 1u] = a1;
            OutF[base + e0 + 2u] = a2; OutF[base + e0 + 3u] = a3;
            if (v_hi) {
                OutF[base + e1 + 0u] = b0; OutF[base + e1 + 1u] = b1;
                OutF[base + e1 + 2u] = b2; OutF[base + e1 + 3u] = b3;
            }
            return;
        }
        u32 blk0  = tid >> 3u;
        u32 lane8 = tid & 7u;
        cu_quant8_group(a0, a1, a2, a3, lane8,
                        &OutU[t * D4 + tid],
                        &OutD[t * nb + blk0], true);
        cu_quant8_group(b0, b1, b2, b3, lane8,
                        v_hi ? &OutU[t * D4 + 256u + tid] : (u32 *)0,
                        v_hi ? &OutD[t * nb + 32u + blk0] : (float *)0,
                        v_hi);
        return;
    }

    /* General path for D > 2048 */
    float mean = 0.0f;
    if (!rms) {
        float sum = 0.0f;
        for (u32 i = tid; i < D; i += 256u) sum = add_rn(sum, X[base + i]);
        mean = div_rn(block_sum_256(sum, s_warp), (float)D);
    }
    float vsum = 0.0f;
    for (u32 i = tid; i < D; i += 256u) {
        float c = sub_rn(X[base + i], mean);
        vsum = add_rn(vsum, mul_rn(c, c));
    }
    float inv_std = div_rn(1.0f, sqrt_rn(add_rn(div_rn(block_sum_256(vsum, s_warp), (float)D), eps)));

    for (u32 off = 0u; off < D; off += 1024u) {
        u32 e = off + tid * 4u;
        bool valid = e < D;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (valid) {
            v0 = mul_rn(mul_rn(sub_rn(X[base + e + 0u], mean), inv_std), Params[w_off + e + 0u]);
            v1 = mul_rn(mul_rn(sub_rn(X[base + e + 1u], mean), inv_std), Params[w_off + e + 1u]);
            v2 = mul_rn(mul_rn(sub_rn(X[base + e + 2u], mean), inv_std), Params[w_off + e + 2u]);
            v3 = mul_rn(mul_rn(sub_rn(X[base + e + 3u], mean), inv_std), Params[w_off + e + 3u]);
            if (!rms) {
                v0 = add_rn(v0, Params[b_off + e + 0u]);
                v1 = add_rn(v1, Params[b_off + e + 1u]);
                v2 = add_rn(v2, Params[b_off + e + 2u]);
                v3 = add_rn(v3, Params[b_off + e + 3u]);
            }
        }
        if (omode == 0u) {
            sync_threads(); /* safe for in-place OutF == X */
            if (valid) {
                OutF[base + e + 0u] = v0;
                OutF[base + e + 1u] = v1;
                OutF[base + e + 2u] = v2;
                OutF[base + e + 3u] = v3;
            }
        } else {
            u32 blk   = e >> 5u;
            u32 lane8 = tid & 7u;
            cu_quant8_group(v0, v1, v2, v3, lane8,
                            valid ? &OutU[t * D4 + (e >> 2u)] : (u32 *)0,
                            valid ? &OutD[t * nb + blk] : (float *)0,
                            valid);
        }
    }
}

/* --------------------------------------------------------- conv3x3s2 --- */
/* 2D 3x3 stride-2 conv (conv0: cin=1 -> C, or dw1/dw2: depthwise C -> C).
 * Grid: ((C + 63) / 64, Fo, (To + 3) / 4), Block: (64, 1, 1). */
extern "C" __global__ void conv3x3s2(
    const float *In, const float *Params, float *Out,
    u32 Ti, u32 Fi, u32 C, u32 w_off, u32 b_off, u32 flags)
{
    u32 c = cta_x() * 64u + tid_x();
    u32 f = cta_y();
    u32 t = cta_z() * 4u;
    if (c >= C) return;

    u32 Fo   = (Fi + 1u) >> 1u;
    u32 To   = (Ti + 1u) >> 1u;
    bool dw  = (flags & 1u) != 0u;
    u32 cin  = dw ? C : 1u;
    u32 lane = dw ? c : 0u;
    u32 wbase = w_off + c * 9u;

    float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (t > 0u && f > 0u && t * 2u + 7u < Ti && f * 2u + 1u < Fi) {
        u32 stride = 2u * Fi * cin;
        for (u32 i = 0u; i < 3u; i++) {
            for (u32 j = 0u; j < 3u; j++) {
                u32 idx = ((2u * t + i - 1u) * Fi + (2u * f + j - 1u)) * cin + lane;
                float w = Params[wbase + 3u * i + j];
                #pragma unroll
                for (u32 u = 0u; u < 4u; u++)
                    acc[u] = fma_rn(w, In[idx + u * stride], acc[u]);
            }
        }
    } else {
        for (u32 di = 0u; di < 3u; di++) {
            for (u32 dj = 0u; dj < 3u; dj++) {
                u32 fi = 2u * f + dj - 1u;
                if (fi >= Fi) continue;
                float w = Params[wbase + 3u * di + dj];
                #pragma unroll
                for (u32 u = 0u; u < 4u; u++) {
                    u32 ti = 2u * (t + u) + di - 1u;
                    if (ti < Ti) {
                        u32 ix = (ti * Fi + fi) * cin + lane;
                        acc[u] = fma_rn(w, In[ix], acc[u]);
                    }
                }
            }
        }
    }
    float bias = Params[b_off + c];
    #pragma unroll
    for (u32 u = 0u; u < 4u; u++) {
        if (t + u >= To) continue;
        float v = add_rn(acc[u], bias);
        if ((flags & 2u) != 0u) v = v > 0.0f ? v : 0.0f;  /* NaN and -0 to +0, as ref */
        else if ((flags & 4u) != 0u) v = mul_rn(v, cu_sigmoidf(v));
        Out[((t + u) * Fo + f) * C + c] = v;
    }
}

/* ------------------------------------------------------- conv_glu_dw --- */
/* Fused GLU + 1D Depthwise Conv (odd K <= 17) + BN + SiLU + optional PK_Q8 quantize.
 * Supports multi-chunk batching B <= 4 via grid.z and per-slot lengths T0..T3.
 * Grid: (D / 32, (T_stride + 15) / 16, B), Block: (256, 1, 1) (32 ch x 8 rows). */
extern "C" __global__ void conv_glu_dw(
    const float *In, const float *Params,
    float *OutF, u32 *OutU, float *OutD,
    u32 T_stride, u32 D, u32 K, u32 dw_off, u32 dwb_off, u32 mode,
    const u32 *Lens)
{
    __shared__ float s_glu[32][33];
    __shared__ float s_out[16][33];

    u32 tid = tid_x();
    u32 lx  = tid & 31u;
    u32 ly  = tid >> 5u; /* 0..7 */
    u32 c0  = cta_x() * 32u;
    u32 t0  = cta_y() * 16u;
    u32 bi  = cta_z();
    u32 T   = Lens[bi];
    u32 base_t = bi * T_stride;
    u32 c      = c0 + lx;
    u32 halfK  = K >> 1u;
    u32 n_in   = 16u + K - 1u;

    for (u32 r = ly; r < n_in; r += 8u) {
        i32 tf = (i32)t0 + (i32)r - (i32)halfK;
        if (tf >= 0 && tf < (i32)T) {
            u32 base = (base_t + (u32)tf) * 2u * D + c;
            float a = In[base];
            float b = In[base + D];
            s_glu[r][lx] = mul_rn(a, cu_sigmoidf(b));
        } else {
            s_glu[r][lx] = 0.0f;
        }
    }
    sync_threads();

    float bias = Params[dwb_off + c];
    u32 wbase  = dw_off + c * K;

    for (u32 f = ly; f < 16u; f += 8u) {
        u32 t = t0 + f;
        if (t < T) {
            float acc = 0.0f;
            for (u32 j = 0u; j < K; j++)
                acc = fma_rn(Params[wbase + j], s_glu[f + j][lx], acc);
            float v = add_rn(acc, bias);
            float y = mul_rn(v, cu_sigmoidf(v));
            if (mode == 0u) OutF[(base_t + t) * D + c] = y;
            else            s_out[f][lx] = y;
        } else if (t < T_stride) {
            if (mode == 0u) OutF[(base_t + t) * D + c] = 0.0f;
            else            s_out[f][lx] = 0.0f;
        }
    }
    if (mode == 0u) return;
    sync_threads();

    /* mode == 1: PK_Q8 qb=32 — 128 threads (16 frames x 8 lanes of 4 channels) */
    if (tid >= 128u) return;
    u32 f     = tid >> 3u;
    u32 lane8 = tid & 7u;
    u32 t     = t0 + f;
    bool valid = t < T_stride;
    u32 nb    = D >> 5u;
    u32 D4    = D >> 2u;
    u32 blk   = cta_x();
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

/* ----------------------------------------------------------- pos_emb --- */
/* Parakeet sinusoidal relative position table:
 *   Out[r * D + 2*k]     = sin((T - 1 - r) * pos_freq[k])
 *   Out[r * D + 2*k + 1] = cos((T - 1 - r) * pos_freq[k])
 * Grid: (((2*T - 1) * (D/2) + 255) / 256, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void pos_emb(
    const float *Params, float *Out,
    u32 T, u32 D, u32 freq_off)
{
    u32 D2    = D >> 1u;
    u32 R     = 2u * T - 1u;
    u32 total = R * D2;
    u32 idx   = cta_x() * 256u + tid_x();
    if (idx >= total) return;

    u32 r = idx / D2;
    u32 k = idx - r * D2;
    float pos = (float)((i32)T - 1 - (i32)r);
    float ang = mul_rn(pos, Params[freq_off + k]);
    float s, c;
    cu_sincosf(ang, &s, &c);
    Out[r * D + 2u * k + 0u] = s;
    Out[r * D + 2u * k + 1u] = c;
}

/* ---------------------------------------------------------- diar_ops --- */
/* Nemotron-3 Diarization helper ops:
 *   mode 0: 3-frame taps concat: In[A][B] -> Out[A][3*B] (zero-padded ends)
 *   mode 1: sigmoid + strip S16 padding: In[A][C] -> Out[A][B]
 * Grid: ((total + 255) / 256, 1, 1), Block: (256, 1, 1). */
extern "C" __global__ void diar_ops(
    const float *In, float *Out,
    u32 A, u32 B, u32 C, u32 mode)
{
    u32 idx = cta_x() * 256u + tid_x();
    if (mode == 0u) {
        u32 P3 = 3u * B;
        if (idx >= A * P3) return;
        u32 t   = idx / P3;
        u32 rem = idx - t * P3;
        u32 k   = rem / B;
        u32 c   = rem - k * B;
        i32 src = (i32)t + (i32)k - 1;
        Out[idx] = (src >= 0 && src < (i32)A) ? In[(u32)src * B + c] : 0.0f;
    } else {
        if (idx >= A * B) return;
        u32 r = idx / B;
        u32 s = idx - r * B;
        Out[idx] = cu_sigmoidf(In[r * C + s]);
    }
}

/* ----------------------------------------------------- cohere_swiglu --- */
/* Cohere SwiGLU: y = silu(G) * U, mode 0 = FP32, mode 1 = PK_Q8 qb=32.
 * Grid:
 *   mode 0: ((T * N + 255) / 256, 1, 1)
 *   mode 1: ((T * (N/32) + 31) / 32, 1, 1)
 * Block: (256, 1, 1). */
extern "C" __global__ void cohere_swiglu(
    const float *G, const float *U,
    float *OutF, u32 *OutU, float *OutD,
    u32 T, u32 N, u32 mode)
{
    if (mode == 0u) {
        u32 idx = cta_x() * 256u + tid_x();
        if (idx >= T * N) return;
        float g = G[idx];
        OutF[idx] = mul_rn(mul_rn(g, cu_sigmoidf(g)), U[idx]);
        return;
    }

    u32 tid        = tid_x();
    u32 g_blk      = cta_x() * 32u + (tid >> 3u);
    u32 lane8      = tid & 7u;
    u32 total_blks = T * (N >> 5u);
    bool valid     = g_blk < total_blks;

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (valid) {
        u32 e = g_blk * 32u + lane8 * 4u;
        float g0 = G[e + 0u], g1 = G[e + 1u], g2 = G[e + 2u], g3 = G[e + 3u];
        v0 = mul_rn(mul_rn(g0, cu_sigmoidf(g0)), U[e + 0u]);
        v1 = mul_rn(mul_rn(g1, cu_sigmoidf(g1)), U[e + 1u]);
        v2 = mul_rn(mul_rn(g2, cu_sigmoidf(g2)), U[e + 2u]);
        v3 = mul_rn(mul_rn(g3, cu_sigmoidf(g3)), U[e + 3u]);
    }
    cu_quant8_group(v0, v1, v2, v3, lane8,
                    valid ? &OutU[g_blk * 8u + lane8] : (u32 *)0,
                    valid ? &OutD[g_blk] : (float *)0,
                    valid);
}

/* ------------------------------------------------ cohere_qknorm_rope --- */
/* Fused per-head QK-RMSNorm + RoPE rotation in-place across B <= 4 chunks.
 * Grid: (2 * H, T_stride, B), Block: (128, 1, 1) (supports even dk <= 256). */
extern "C" __global__ void cohere_qknorm_rope(
    float *Q, float *K, const float *Params,
    const float *CosR, const float *SinR,
    u32 T_stride, u32 D, u32 H, u32 dk,
    u32 qn_off, u32 kn_off, float eps,
    const u32 *Lens)
{
    __shared__ float s_warp[4];

    u32 wg_x = cta_x();
    u32 t    = cta_y();
    u32 bi   = cta_z();
    u32 T    = Lens[bi];
    if (t >= T) return;

    bool is_k = wg_x >= H;
    u32  h    = is_k ? (wg_x - H) : wg_x;
    u32  h2   = dk >> 1u;
    u32  tid  = tid_x();
    u32  warp = tid >> 5u;
    u32  lane = tid & 31u;
    u32  base = (bi * T_stride + t) * D + h * dk;

    float a = 0.0f, b = 0.0f;
    if (tid < h2) {
        if (is_k) { a = K[base + tid]; b = K[base + tid + h2]; }
        else      { a = Q[base + tid]; b = Q[base + tid + h2]; }
    }
    float ss = (tid < h2) ? add_rn(mul_rn(a, a), mul_rn(b, b)) : 0.0f;
    ss = add_rn(ss, shfl_bfly_f32(ss, 16u));
    ss = add_rn(ss, shfl_bfly_f32(ss, 8u));
    ss = add_rn(ss, shfl_bfly_f32(ss, 4u));
    ss = add_rn(ss, shfl_bfly_f32(ss, 2u));
    ss = add_rn(ss, shfl_bfly_f32(ss, 1u));
    if (lane == 0u) s_warp[warp] = ss;
    sync_threads();
    float tot = (lane < 4u) ? s_warp[lane] : 0.0f;
    if (warp == 0u) {
        tot = add_rn(tot, shfl_bfly_f32(tot, 2u));
        tot = add_rn(tot, shfl_bfly_f32(tot, 1u));
        if (lane == 0u) s_warp[0] = tot;
    }
    sync_threads();
    float inv = div_rn(1.0f, sqrt_rn(add_rn(div_rn(s_warp[0], (float)dk), eps)));

    if (tid < h2) {
        u32 noff = is_k ? kn_off : qn_off;
        a = mul_rn(mul_rn(a, inv), Params[noff + tid]);
        b = mul_rn(mul_rn(b, inv), Params[noff + tid + h2]);
        float c  = CosR[t * h2 + tid];
        float s  = SinR[t * h2 + tid];
        float ra = sub_rn(mul_rn(a, c), mul_rn(b, s));
        float rb = add_rn(mul_rn(b, c), mul_rn(a, s));
        if (is_k) { K[base + tid] = ra; K[base + tid + h2] = rb; }
        else      { Q[base + tid] = ra; Q[base + tid + h2] = rb; }
    }
}

/* ------------------------------------------------------------ rope_qk --- */
/* In-place RoPE rotation on Q and K (row stride S_in = D or 3*D, dk <= 128).
 * Loads CosR/SinR once per frame and rotates both Q and K in a single pass.
 * Grid: (H, (T + 7) / 8, 1), Block: (128, 1, 1) (8 frames x 16 f4_t pairs). */
extern "C" __global__ void rope_qk(
    float *Q, float *K, const float *CosR, const float *SinR,
    u32 T, u32 S_in, u32 H, u32 dk)
{
    typedef struct __attribute__((aligned(16))) { float x, y, z, w; } f4_t;
    u32 tid  = tid_x();
    u32 p4   = tid & 15u;         /* 0..15 -> up to 64 pairs (dk <= 128) */
    u32 ft   = tid >> 4u;         /* 0..7 frames */
    u32 h    = cta_x();
    u32 t    = cta_y() * 8u + ft;
    u32 h2   = dk >> 1u;
    u32 h2_4 = h2 >> 2u;
    if (t >= T || p4 >= h2_4) return;

    u32 off = p4 * 4u;
    u32 ro  = t * S_in + h * dk + off;
    u32 co  = t * h2 + off;

    f4_t c  = *(const f4_t *)(CosR + co);
    f4_t s  = *(const f4_t *)(SinR + co);

    f4_t qa = *(const f4_t *)(Q + ro);
    f4_t qb = *(const f4_t *)(Q + ro + h2);
    f4_t rq0, rq1;
    rq0.x = sub_rn(mul_rn(qa.x, c.x), mul_rn(qb.x, s.x));
    rq0.y = sub_rn(mul_rn(qa.y, c.y), mul_rn(qb.y, s.y));
    rq0.z = sub_rn(mul_rn(qa.z, c.z), mul_rn(qb.z, s.z));
    rq0.w = sub_rn(mul_rn(qa.w, c.w), mul_rn(qb.w, s.w));
    rq1.x = add_rn(mul_rn(qb.x, c.x), mul_rn(qa.x, s.x));
    rq1.y = add_rn(mul_rn(qb.y, c.y), mul_rn(qa.y, s.y));
    rq1.z = add_rn(mul_rn(qb.z, c.z), mul_rn(qa.z, s.z));
    rq1.w = add_rn(mul_rn(qb.w, c.w), mul_rn(qa.w, s.w));
    *(f4_t *)(Q + ro)      = rq0;
    *(f4_t *)(Q + ro + h2) = rq1;

    f4_t ka = *(const f4_t *)(K + ro);
    f4_t kb = *(const f4_t *)(K + ro + h2);
    f4_t rk0, rk1;
    rk0.x = sub_rn(mul_rn(ka.x, c.x), mul_rn(kb.x, s.x));
    rk0.y = sub_rn(mul_rn(ka.y, c.y), mul_rn(kb.y, s.y));
    rk0.z = sub_rn(mul_rn(ka.z, c.z), mul_rn(kb.z, s.z));
    rk0.w = sub_rn(mul_rn(ka.w, c.w), mul_rn(kb.w, s.w));
    rk1.x = add_rn(mul_rn(kb.x, c.x), mul_rn(ka.x, s.x));
    rk1.y = add_rn(mul_rn(kb.y, c.y), mul_rn(ka.y, s.y));
    rk1.z = add_rn(mul_rn(kb.z, c.z), mul_rn(ka.z, s.z));
    rk1.w = add_rn(mul_rn(kb.w, c.w), mul_rn(ka.w, s.w));
    *(f4_t *)(K + ro)      = rk0;
    *(f4_t *)(K + ro + h2) = rk1;
}

/* One thread holding its stream for ns nanoseconds of the GPU's clock: the
 * stall PIQUITO_GPU_STALL asks for (cu_device.c, wait_bound), a submission
 * that ends only after the wait for it has given up */
extern "C" __global__ void pk_stall(u64 ns) {
    u64 t0, t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do {
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    } while (t - t0 < ns);
}
