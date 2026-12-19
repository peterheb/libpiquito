/* Self-contained, zero-CUDA-SDK PTX 7.0 device header for libpiquito CUDA kernels.
 *
 * Compiled offline by gpu/gen_ptx.py, as one translation unit of every
 * gpu/cuda/*.cu, via:
 *   clang -x cuda --cuda-device-only --cuda-gpu-arch=sm_80 -nocudainc -nocudalib
 *         -ffp-contract=off -emit-llvm -S -O3 ... | llc -march=nvptx64 -mcpu=sm_80 -mattr=+ptx70
 *
 * Every rounding-sensitive arithmetic op uses explicit PTX rounding modifiers
 * (fma.rn.f32, mul.rn.f32, add.rn.f32, div.rn.f32, sqrt.rn.f32, cvt.rni.s32.f32),
 * so that one kernel gives the same bits on every GPU it runs on.
 */
#ifndef PK_CU_DEFS_CUH
#define PK_CU_DEFS_CUH

#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __shared__ __attribute__((shared))

typedef unsigned short     u16;
typedef unsigned int       u32;
typedef int                i32;
typedef unsigned long long u64;
typedef long long          i64;
typedef signed char        i8;
typedef unsigned char      u8;

static __device__ inline u32 tid_x() { return (u32)__nvvm_read_ptx_sreg_tid_x(); }
static __device__ inline u32 tid_y() { return (u32)__nvvm_read_ptx_sreg_tid_y(); }
static __device__ inline u32 cta_x()  { return (u32)__nvvm_read_ptx_sreg_ctaid_x(); }
static __device__ inline u32 cta_y()  { return (u32)__nvvm_read_ptx_sreg_ctaid_y(); }
static __device__ inline u32 cta_z()  { return (u32)__nvvm_read_ptx_sreg_ctaid_z(); }
static __device__ inline u32 ncta_x() { return (u32)__nvvm_read_ptx_sreg_nctaid_x(); }
static __device__ inline u32 ncta_y() { return (u32)__nvvm_read_ptx_sreg_nctaid_y(); }
static __device__ inline u32 ntid_x() { return (u32)__nvvm_read_ptx_sreg_ntid_x(); }

static __device__ inline void sync_threads() {
    asm volatile("bar.sync 0;" ::: "memory");
}

static __device__ inline u32 f32_to_bits(float x) {
    u32 u;
    asm("mov.b32 %0, %1;" : "=r"(u) : "f"(x));
    return u;
}

static __device__ inline float bits_to_f32(u32 u) {
    float x;
    asm("mov.b32 %0, %1;" : "=f"(x) : "r"(u));
    return x;
}

static __device__ inline float fabsf_cu(float x) {
    float r;
    asm("abs.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ inline float fmaxf_cu(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ inline float fminf_cu(float a, float b) {
    float r;
    asm("min.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ inline float fma_rn(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

static __device__ inline float mul_rn(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ inline float add_rn(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ inline float sub_rn(float a, float b) {
    float r;
    asm("sub.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ inline float div_rn(float a, float b) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ inline float sqrt_rn(float a) {
    float r;
    asm("sqrt.rn.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

static __device__ inline float rintf_cu(float a) {
    float r;
    asm("cvt.rni.f32.f32 %0, %1;" : "=f"(r) : "f"(a));
    return r;
}

static __device__ inline i32 rni_s32(float a) {
    i32 r;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(a));
    return r;
}

static __device__ inline double rint_f64(double a) {
    double r;
    asm("cvt.rni.f64.f64 %0, %1;" : "=d"(r) : "d"(a));
    return r;
}

static __device__ inline u16 f32_to_f16(float x) {
    u16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

static __device__ inline float f16_to_f32(u16 h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

static __device__ inline u32 pack_f16x2(float lo, float hi) {
    return (u32)f32_to_f16(lo) | ((u32)f32_to_f16(hi) << 16u);
}

static __device__ inline void f16x2_to_f32x2(u32 p, float *lo, float *hi) {
    *lo = f16_to_f32((u16)(p & 0xFFFFu));
    *hi = f16_to_f32((u16)(p >> 16u));
}

static __device__ inline i32 dp4a_s32(u32 a, u32 b, i32 c) {
    i32 r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

static __device__ inline float shfl_bfly_f32(float val, u32 offset) {
    float r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=f"(r) : "f"(val), "r"(offset));
    return r;
}

static __device__ inline u32 shfl_bfly_u32(u32 val, u32 offset) {
    u32 r;
    asm volatile("shfl.sync.bfly.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=r"(r) : "r"(val), "r"(offset));
    return r;
}

static __device__ inline float shfl_idx_f32(float val, u32 src_lane) {
    float r;
    asm volatile("shfl.sync.idx.b32 %0, %1, %2, 0x1f, 0xffffffff;"
                 : "=f"(r) : "f"(val), "r"(src_lane));
    return r;
}

static __device__ inline bool is_nonfinite(float x) {
    return (f32_to_bits(x) & 0x7f800000u) == 0x7f800000u;
}

static __device__ inline float copysignf_cu(float mag, float sgn) {
    u32 m = f32_to_bits(mag) & 0x7fffffffu;
    u32 s = f32_to_bits(sgn) & 0x80000000u;
    return bits_to_f32(m | s);
}

static __device__ inline i32 clamp_i32(i32 x, i32 lo, i32 hi) {
    return x < lo ? lo : (x > hi ? hi : x);
}

/* Exact core/vmath.h transcendental definitions (bit-identical to CPU ref). */
static __device__ inline float cu_expf(float x) {
    if (!(x >= -87.0f)) x = -87.0f;
    if (x > 88.0f) x = 88.0f;
    float n = rintf_cu(mul_rn(x, 0x1.715476p+0f));
    float r = fma_rn(n, -0x1.62e430p-1f, x);
    r = fma_rn(n, 0x1.05c610p-29f, r);
    float p = 0x1.6ab980p-10f;
    p = fma_rn(p, r, 0x1.126d0cp-7f);
    p = fma_rn(p, r, 0x1.55589ap-5f);
    p = fma_rn(p, r, 0x1.55540ap-3f);
    p = fma_rn(p, r, 0x1.fffffap-2f);
    p = fma_rn(p, r, 1.0f);
    p = fma_rn(p, r, 1.0f);
    i32 ni = rni_s32(n);
    float s = bits_to_f32((u32)(ni + 127) << 23u);
    return mul_rn(p, s);
}

static __device__ inline float cu_sigmoidf(float x) {
    return div_rn(1.0f, add_rn(1.0f, cu_expf(-x)));
}

static __device__ inline float cu_erff(float x) {
    float a = fabsf_cu(x);
    if (a < 1.0f) {
        float s = mul_rn(x, x);
        float q = 0x1.496a32p-14f;
        q = fma_rn(q, s, -0x1.a3f700p-11f);
        q = fma_rn(q, s,  0x1.5405b2p-8f);
        q = fma_rn(q, s, -0x1.b7f90ep-6f);
        q = fma_rn(q, s,  0x1.ce2cf8p-4f);
        q = fma_rn(q, s, -0x1.81273ep-2f);
        q = fma_rn(q, s,  0x1.06eba8p-3f);
        return fma_rn(x, q, x);
    }
    if (!(a < 4.0f))
        return copysignf_cu(1.0f, x);
    float t = sub_rn(a, 1.0f);
    float g = 0x1.62f362p-27f;
    g = fma_rn(g, t, -0x1.dda45cp-20f);
    g = fma_rn(g, t,  0x1.1b40d4p-15f);
    g = fma_rn(g, t, -0x1.525438p-12f);
    g = fma_rn(g, t,  0x1.0dcc90p-9f);
    g = fma_rn(g, t, -0x1.4a5b72p-7f);
    g = fma_rn(g, t,  0x1.549a98p-5f);
    g = fma_rn(g, t,  0x1.afab60p-1f);
    g = fma_rn(g, t,  0x1.51c9b2p+1f);
    g = fma_rn(g, t,  0x1.d97fc0p+0f);
    return copysignf_cu(sub_rn(1.0f, cu_expf(-g)), x);
}

static __device__ __attribute__((noinline)) float cu_act_noinline(float x, u32 flags) {
    if (flags & 4u) return x > 0.0f ? x : 0.0f;  /* NaN to 0, as ref (backend/ref/kernels.c) */
    if (flags & 8u) return mul_rn(x, cu_sigmoidf(x));
    if (flags & 16u) {
        float e = cu_erff(mul_rn(x, 0x1.6a09e6p-1f));
        return mul_rn(mul_rn(x, 0.5f), add_rn(1.0f, e));
    }
    return x;
}

static __device__ inline float cu_act(float x, u32 flags) {
    return (flags & 28u) ? cu_act_noinline(x, flags) : x;
}

static __device__ inline float cu_swish_r(float x) {
    float u = sub_rn(mul_rn(0.683202862739563f, x), 0.31602001190185547f);
    return add_rn(sub_rn(mul_rn(u, cu_sigmoidf(u)), mul_rn(0.012898006476461887f, x)), 0.133248575988922f);
}

static __device__ inline float cu_swish_l(float x) {
    float u = sub_rn(mul_rn(0.639521598815918f, x), 2.087040662765503f);
    return add_rn(sub_rn(mul_rn(u, cu_sigmoidf(u)), mul_rn(0.021007252857089043f, x)), 0.2303316444158554f);
}

static __device__ inline float cu_act_mode(float x, u32 act) {
    if (act == 1u) return x > 0.0f ? x : 0.0f;
    if (act == 2u) return mul_rn(x, cu_sigmoidf(x));
    if (act == 3u) {
        float e = cu_erff(mul_rn(x, 0x1.6a09e6p-1f));
        return mul_rn(mul_rn(x, 0.5f), add_rn(1.0f, e));
    }
    if (act == 4u) return cu_swish_r(x);
    if (act == 5u) return cu_swish_l(x);
    return x;
}

/* core/vmath.h's pk_sincosf, its constants and its order of operations:
 * double Cody-Waite reduction and the Taylor series. */
static __device__ inline void cu_sincosf(float a, float *so, float *co) {
    double x = (double)a;
    double k = rint_f64(x * 0x1.45f306dc9c883p-1);
    double r = x - k * 0x1.921fb54400000p+0;
    r = r - k * 0x1.0b4611a600000p-34;
    r = r - k * 0x1.3198a2e037073p-69;
    double r2 = r * r;
    double ps =  0x1.952c77030ad4ap-49;
    ps = ps * r2 + -0x1.ae7f3e733b81fp-41;
    ps = ps * r2 +  0x1.6124613a86d09p-33;
    ps = ps * r2 + -0x1.ae64567f544e4p-26;
    ps = ps * r2 +  0x1.71de3a556c734p-19;
    ps = ps * r2 + -0x1.a01a01a01a01ap-13;
    ps = ps * r2 +  0x1.1111111111111p-7;
    ps = ps * r2 + -0x1.5555555555555p-3;
    double sn = r + r * r2 * ps;

    double pc = -0x1.6827863b97d97p-53;
    pc = pc * r2 +  0x1.ae7f3e733b81fp-45;
    pc = pc * r2 + -0x1.93974a8c07c9dp-37;
    pc = pc * r2 +  0x1.1eed8eff8d898p-29;
    pc = pc * r2 + -0x1.27e4fb7789f5cp-22;
    pc = pc * r2 +  0x1.a01a01a01a01ap-16;
    pc = pc * r2 + -0x1.6c16c16c16c17p-10;
    pc = pc * r2 +  0x1.5555555555555p-5;
    pc = pc * r2 + -0x1.0000000000000p-1;
    double cs = 1.0 + r2 * pc;

    i32 q = ((i32)(i64)k) & 3;
    if (q == 0)      { *so = (float)sn;  *co = (float)cs;  }
    else if (q == 1) { *so = (float)cs;  *co = (float)-sn; }
    else if (q == 2) { *so = (float)-sn; *co = (float)-cs; }
    else             { *so = (float)-cs; *co = (float)sn;  }
}

/* Warp-level 8-thread quantization helper for one qb=32 block (4 elems/thread).
 * 4 consecutive 8-thread groups fit inside one 32-thread warp with zero shared memory! */
static __device__ inline void cu_quant8_group(
    float v0, float v1, float v2, float v3,
    u32 lane8, u32 *out_u, float *out_d, bool valid)
{
    u32 bad = 0u;
    float m4 = 0.0f;
    if (valid) {
        if (is_nonfinite(v0) || is_nonfinite(v1) || is_nonfinite(v2) || is_nonfinite(v3)) {
            bad = 1u;
        } else {
            m4 = fmaxf_cu(fmaxf_cu(fabsf_cu(v0), fabsf_cu(v1)),
                          fmaxf_cu(fabsf_cu(v2), fabsf_cu(v3)));
        }
    }
    /* Reduce across the 8 lanes [0..7] inside the warp using butterfly shuffles. */
    m4 = fmaxf_cu(m4, shfl_bfly_f32(m4, 4u));
    bad |= shfl_bfly_u32(bad, 4u);
    m4 = fmaxf_cu(m4, shfl_bfly_f32(m4, 2u));
    bad |= shfl_bfly_u32(bad, 2u);
    m4 = fmaxf_cu(m4, shfl_bfly_f32(m4, 1u));
    bad |= shfl_bfly_u32(bad, 1u);

    if (!valid) return;

    float min_amax = bits_to_f32(0x03000000u); /* 0x1p-121f */
    if (bad || m4 < min_amax) {
        if (lane8 == 0u) *out_d = 0.0f;
        *out_u = 0u;
        return;
    }
    if (lane8 == 0u) *out_d = div_rn(m4, 127.0f);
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

static __device__ inline u32 cvta_shared_u32(const void *p) {
    u64 r;
    asm("cvta.to.shared.u64 %0, %1;" : "=l"(r) : "l"(p));
    return (u32)r;
}
static __device__ inline u64 cvta_global_u64(const void *p) {
    u64 r;
    asm("cvta.to.global.u64 %0, %1;" : "=l"(r) : "l"(p));
    return r;
}
static __device__ inline void cp_async4(u32 smem_dst, u64 gmem_src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;"
                 :: "r"(smem_dst), "l"(gmem_src) : "memory");
}
static __device__ inline void cp_async16(u32 smem_dst, u64 gmem_src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(smem_dst), "l"(gmem_src) : "memory");
}
static __device__ inline void cp_async_commit() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}
static __device__ inline void cp_async_wait0() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}
static __device__ inline void cp_async_wait1() {
    asm volatile("cp.async.wait_group 1;" ::: "memory");
}
static __device__ inline u32 cvt_tf32(float x) {
    u32 r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}
static __device__ inline void sync_warp() {
    asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");
}
static __device__ inline float ex2_approx(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

#endif /* PK_CU_DEFS_CUH */
