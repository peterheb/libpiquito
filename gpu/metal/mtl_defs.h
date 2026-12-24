/* Shared MSL 4.0 device helpers for libpiquito Metal kernels.
 * Exact core/vmath.h transcendental approximations and reduction helpers. */
#ifndef PK_MTL_DEFS_H
#define PK_MTL_DEFS_H

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

inline float mtl_expf(float x) {
    if (!(x >= -87.0f)) x = -87.0f;
    if (x > 88.0f) x = 88.0f;
    float n = rint(x * 0x1.715476p+0f);
    float r = fma(n, -0x1.62e430p-1f, x);
    r = fma(n, 0x1.05c610p-29f, r);
    float p = 0x1.6ab980p-10f;
    p = fma(p, r, 0x1.126d0cp-7f);
    p = fma(p, r, 0x1.55589ap-5f);
    p = fma(p, r, 0x1.55540ap-3f);
    p = fma(p, r, 0x1.fffffap-2f);
    p = fma(p, r, 1.0f);
    p = fma(p, r, 1.0f);
    int ni = (int)n;
    float s = as_type<float>((uint)(ni + 127) << 23u);
    return p * s;
}

inline float mtl_sigmoidf(float x) {
    return 1.0f / (1.0f + mtl_expf(-x));
}

inline float mtl_erff(float x) {
    float a = fabs(x);
    if (a < 1.0f) {
        float s = x * x;
        float q = 0x1.496a32p-14f;
        q = fma(q, s, -0x1.a3f700p-11f);
        q = fma(q, s,  0x1.5405b2p-8f);
        q = fma(q, s, -0x1.b7f90ep-6f);
        q = fma(q, s,  0x1.ce2cf8p-4f);
        q = fma(q, s, -0x1.81273ep-2f);
        q = fma(q, s,  0x1.06eba8p-3f);
        return fma(x, q, x);
    }
    if (!(a < 4.0f))
        return copysign(1.0f, x);
    float t = a - 1.0f;
    float g = 0x1.62f362p-27f;
    g = fma(g, t, -0x1.dda45cp-20f);
    g = fma(g, t,  0x1.1b40d4p-15f);
    g = fma(g, t, -0x1.525438p-12f);
    g = fma(g, t,  0x1.0dcc90p-9f);
    g = fma(g, t, -0x1.4a5b72p-7f);
    g = fma(g, t,  0x1.549a98p-5f);
    g = fma(g, t,  0x1.afab60p-1f);
    g = fma(g, t,  0x1.51c9b2p+1f);
    g = fma(g, t,  0x1.d97fc0p+0f);
    return copysign(1.0f - mtl_expf(-g), x);
}

inline float mtl_swish_r(float x) {
    float u = 0.683202862739563f * x - 0.31602001190185547f;
    return u * mtl_sigmoidf(u) - 0.012898006476461887f * x + 0.133248575988922f;
}

inline float mtl_swish_l(float x) {
    float u = 0.639521598815918f * x - 2.087040662765503f;
    return u * mtl_sigmoidf(u) - 0.021007252857089043f * x + 0.2303316444158554f;
}

/* Activation flags matching gpu/cuda/cu_defs.cuh:
 *   bit 2 (4):  ReLU (NaN -> 0, matching ref)
 *   bit 3 (8):  SiLU
 *   bit 4 (16): GELU
 *   bit 6 (64): SwishR (GigaAM)
 *   bit 7 (128): SwishL (GigaAM) */
inline float mtl_act_flags(float x, uint flags) {
    if (flags & 4u)   return x > 0.0f ? x : 0.0f;
    if (flags & 8u)   return x * mtl_sigmoidf(x);
    if (flags & 16u)  return x * 0.5f * (1.0f + mtl_erff(x * 0x1.6a09e6p-1f));
    if (flags & 64u)  return mtl_swish_r(x);
    if (flags & 128u) return mtl_swish_l(x);
    return x;
}

inline float mtl_act_mode(float x, uint act) {
    if (act == 1u) return x > 0.0f ? x : 0.0f;
    if (act == 2u) return x * mtl_sigmoidf(x);
    if (act == 3u) return x * 0.5f * (1.0f + mtl_erff(x * 0x1.6a09e6p-1f));
    if (act == 4u) return mtl_swish_r(x);
    if (act == 5u) return mtl_swish_l(x);
    return x;
}

/* 256-thread (8-simdgroup) sum reduction via threadgroup scratch s_sg[8]. */
inline float block_sum_256(float val, uint tid, threadgroup float *s_sg) {
    uint sg   = tid >> 5u;
    uint lane = tid & 31u;
    val = simd_sum(val);
    if (lane == 0u) s_sg[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = (lane < 8u) ? s_sg[lane] : 0.0f;
    if (sg == 0u) {
        tot = simd_sum(tot);
        if (lane == 0u) s_sg[0] = tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float res = s_sg[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return res;
}

/* 8-lane butterfly reductions inside a 32-lane simdgroup (4 rows per simdgroup). */
inline float lane8_max(float x) {
    x = fmax(x, simd_shuffle_xor(x, 4u));
    x = fmax(x, simd_shuffle_xor(x, 2u));
    x = fmax(x, simd_shuffle_xor(x, 1u));
    return x;
}

inline float lane8_sum(float x) {
    x += simd_shuffle_xor(x, 4u);
    x += simd_shuffle_xor(x, 2u);
    x += simd_shuffle_xor(x, 1u);
    return x;
}

#endif /* PK_MTL_DEFS_H */
