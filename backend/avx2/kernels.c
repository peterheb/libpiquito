/* The x86 backends: x86-64 with AVX2 and FMA, and with AVX-VNNI.
 *
 * This file is two backends. Built as backend/avx2 it asks for AVX2 and FMA
 * (Haswell, 2013, and every desktop and laptop core since, Atom-class
 * included from Gracemont); built as backend/avx2-vnni (that directory's
 * kernels.c includes this one with PK_AVX_VNNI) it multiplies int8 with
 * VPDPBUSD, which Alder Lake's P and E cores, later Intel cores and AMD's
 * Zen 5 have in the 256-bit AVX-VNNI encoding. Only the int8 product
 * differs between them.
 *
 * x86 has no instruction that multiplies signed bytes by signed bytes.
 * VPMADDUBSW multiplies unsigned by signed and adds pairs into 16 bits,
 * saturating; with the weight's sign moved onto the activation (VPSIGNB:
 * |w| times x * sign(w)) both factors are at most 127, a pair at most
 * 2 * 127^2, and nothing saturates - which is why pk_k_quantize never makes
 * -128. (A weight of -128, which no converted file has, would still be
 * right: VPABSB leaves it 0x80, which VPMADDUBSW reads as 128, and a pair
 * of 128 * 127 fits.) VPDPBUSD multiplies unsigned by signed into 32 bits with no
 * saturation, so one factor can be offset into unsigned instead - the
 * weight, w + 128 - and 128 times the block's sum of the other taken back
 * off: one instruction a group where the sign trick takes four.
 *
 * Every kernel computes backend/ref's bits (tests/kcheck): the int8 sums
 * are integers, and every float operation is ref's in each lane, VMAXPS and
 * VMINPS with their operands in the order that makes a NaN the bound, as
 * fmaxf and fminf do, VROUNDPS to nearest for rintf, VFMADD for fmaf.
 */
#include "kernels.h"
#include "pkf.h"
#include "vmath.h"

#include <immintrin.h>

#ifdef PK_AVX_VNNI
/* VPDPBUSD in whichever encoding the build has: AVX-VNNI's VEX form
 * (Alder Lake and later, Zen 5), or AVX512-VNNI's EVEX form (Ice Lake,
 * Tiger Lake, Sapphire Rapids, Zen 4 and 5), the same operation. At 256
 * bits the two ran level on a 9950X (CLIMB.md, 2026-10-20); the EVEX build
 * multiplies in zmm (below), where both CPUs that have the two run it
 * faster (CLIMB.md, 2026-10-24). The Makefile builds both, and the CPU runs
 * the first it can (backend/kernels.c). */
#if defined(__AVXVNNI__)
#define PK_DPBUSD(acc, u8, s8) _mm256_dpbusd_avx_epi32(acc, u8, s8)
#elif defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define PK_DPBUSD(acc, u8, s8) _mm256_dpbusd_epi32(acc, u8, s8)
#else
#error "backend/avx2-vnni wants AVX-VNNI or AVX512-VNNI with AVX512-VL"
#endif
#endif
/* The amx-int8 build. gcc and clang 21 name -mamx-int8 __AMX_INT8__, clang
 * 14 (Ubuntu 22.04's) __AMXINT8__: with the one name looked for, clang 14
 * made backend/amx-int8 a second avx512-vnni, and the link failed. */
#if defined(__AMX_INT8__) || defined(__AMXINT8__)
#define PK_AMX_INT8 1
#endif
#include <math.h>
#include <string.h>

/* ---------------------------------------------------------- vector math --- */

static inline __m256 v_exp(__m256 x) {
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(PK_EXP_LO)), _mm256_set1_ps(PK_EXP_HI));
    __m256 n = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(PK_LOG2E)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(-PK_LN2_HI), x);
    r = _mm256_fmadd_ps(n, _mm256_set1_ps(-PK_LN2_LO), r);
    __m256 p = _mm256_set1_ps(PK_EXP_C6);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(PK_EXP_C5));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(PK_EXP_C4));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(PK_EXP_C3));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(PK_EXP_C2));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(n), _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(p, _mm256_castsi256_ps(e));
}

static inline __m256 v_sigmoid(__m256 x) {
    const __m256 one = _mm256_set1_ps(1.0f);
    __m256 nx = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));
    return _mm256_div_ps(one, _mm256_add_ps(one, v_exp(nx)));
}

static inline __m256 v_tanh(__m256 x) {
    const __m256 sign = _mm256_set1_ps(-0.0f), one = _mm256_set1_ps(1.0f);
    __m256 a = _mm256_andnot_ps(sign, x);
    __m256 x2 = _mm256_mul_ps(x, x);
    __m256 p = _mm256_set1_ps(PK_TANH_T4);
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(PK_TANH_T3));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(PK_TANH_T2));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(PK_TANH_T1));
    p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(PK_TANH_T0));
    __m256 small = _mm256_fmadd_ps(_mm256_mul_ps(x, x2), p, x);
    __m256 e = v_exp(_mm256_mul_ps(a, _mm256_set1_ps(2.0f)));
    __m256 big = _mm256_sub_ps(one, _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, one)));
    big = _mm256_or_ps(big, _mm256_and_ps(x, sign));                    /* copysignf: big >= 0 */
    return _mm256_blendv_ps(big, small, _mm256_cmp_ps(a, _mm256_set1_ps(PK_TANH_X0), _CMP_LT_OQ));
}

static inline __m256 v_silu(__m256 x) { return _mm256_mul_ps(x, v_sigmoid(x)); }

/* pk_erff's three outcomes in every lane, and each lane takes the one the
 * scalar's branches would: below 1, from 1 to 4, and beyond, where a NaN
 * goes too (the compares are false for it). 1 - e^-g is above 0.8 in the
 * lanes that take it (g >= 1.8 from 1 to 4), so its copysignf is an or. */
static inline __m256 v_erf(__m256 x) {
    const __m256 sign = _mm256_set1_ps(-0.0f), one = _mm256_set1_ps(1.0f);
    __m256 a = _mm256_andnot_ps(sign, x), xs = _mm256_and_ps(x, sign);
    __m256 s = _mm256_mul_ps(x, x);
    __m256 q = _mm256_set1_ps(PK_ERF_Q6);
    q = _mm256_fmadd_ps(q, s, _mm256_set1_ps(PK_ERF_Q5));
    q = _mm256_fmadd_ps(q, s, _mm256_set1_ps(PK_ERF_Q4));
    q = _mm256_fmadd_ps(q, s, _mm256_set1_ps(PK_ERF_Q3));
    q = _mm256_fmadd_ps(q, s, _mm256_set1_ps(PK_ERF_Q2));
    q = _mm256_fmadd_ps(q, s, _mm256_set1_ps(PK_ERF_Q1));
    q = _mm256_fmadd_ps(q, s, _mm256_set1_ps(PK_ERF_Q0));
    __m256 below = _mm256_fmadd_ps(x, q, x);
    __m256 t = _mm256_sub_ps(a, one);
    __m256 g = _mm256_set1_ps(PK_ERF_G9);
    g = _mm256_fmadd_ps(g, t, _mm256_set1_ps(PK_ERF_G8));
    g = _mm256_fmadd_ps(g, t, _mm256_set1_ps(PK_ERF_G7));
    g = _mm256_fmadd_ps(g, t, _mm256_set1_ps(PK_ERF_G6));
    g = _mm256_fmadd_ps(g, t, _mm256_set1_ps(PK_ERF_G5));
    g = _mm256_fmadd_ps(g, t, _mm256_set1_ps(PK_ERF_G4));
    g = _mm256_fmadd_ps(g, t, _mm256_set1_ps(PK_ERF_G3));
    g = _mm256_fmadd_ps(g, t, _mm256_set1_ps(PK_ERF_G2));
    g = _mm256_fmadd_ps(g, t, _mm256_set1_ps(PK_ERF_G1));
    g = _mm256_fmadd_ps(g, t, _mm256_set1_ps(PK_ERF_G0));
    __m256 mid = _mm256_or_ps(_mm256_sub_ps(one, v_exp(_mm256_xor_ps(g, sign))), xs);
    __m256 r = _mm256_blendv_ps(_mm256_or_ps(one, xs), mid, _mm256_cmp_ps(a, _mm256_set1_ps(4.0f), _CMP_LT_OQ));
    return _mm256_blendv_ps(r, below, _mm256_cmp_ps(a, one, _CMP_LT_OQ));
}

/* x * 0.5 * (1 + erf(x * sqrt(1/2))), ref's k_gelu in its order */
static inline __m256 v_gelu(__m256 x) {
    __m256 e = v_erf(_mm256_mul_ps(x, _mm256_set1_ps(PK_SQRT1_2F)));
    return _mm256_mul_ps(_mm256_mul_ps(x, _mm256_set1_ps(0.5f)), _mm256_add_ps(_mm256_set1_ps(1.0f), e));
}

#ifdef __AVX512F__
/* The AVX-512 builds (avx512-vnni, amx-int8) take the float kernels - the
 * float product, the quantizer, the layer norm, SiLU - in zmm too, a zmm
 * doing what two ymm do lane for lane in the same order, so ref's bits
 * (tests/kcheck): +7 to 11% at one and two threads on a c7i and a c8i, +9%
 * at one on the 9950X, +2% at 16 (backend/avx2/CLIMB.md, the float kernels
 * in zmm). */
static inline __m256 z_lo(__m512 a) { return _mm512_castps512_ps256(a); }
static inline __m256 z_hi(__m512 a) { return _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1)); }

static inline __m512 z_exp(__m512 x) {
    x = _mm512_min_ps(_mm512_max_ps(x, _mm512_set1_ps(PK_EXP_LO)), _mm512_set1_ps(PK_EXP_HI));
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(PK_LOG2E)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fmadd_ps(n, _mm512_set1_ps(-PK_LN2_HI), x);
    r = _mm512_fmadd_ps(n, _mm512_set1_ps(-PK_LN2_LO), r);
    __m512 p = _mm512_set1_ps(PK_EXP_C6);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(PK_EXP_C5));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(PK_EXP_C4));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(PK_EXP_C3));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(PK_EXP_C2));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
    __m512i e = _mm512_slli_epi32(_mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(p, _mm512_castsi512_ps(e));
}

static inline __m512 z_sigmoid(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    __m512 nx = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(x), _mm512_set1_epi32((int)0x80000000)));
    return _mm512_div_ps(one, _mm512_add_ps(one, z_exp(nx)));
}

static inline __m512 z_silu(__m512 x) {
    return _mm512_mul_ps(x, z_sigmoid(x));
}

/* v_erf in zmm, the lanes chosen by mask registers. The sign's ands and
 * ors are integer ones: the float forms are AVX512DQ, which these builds
 * do not ask for. */
static inline __m512 z_erf(__m512 x) {
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512i sign = _mm512_set1_epi32((int)0x80000000);
    __m512 a = _mm512_abs_ps(x);
    __m512i xs = _mm512_and_si512(_mm512_castps_si512(x), sign);
    __m512 s = _mm512_mul_ps(x, x);
    __m512 q = _mm512_set1_ps(PK_ERF_Q6);
    q = _mm512_fmadd_ps(q, s, _mm512_set1_ps(PK_ERF_Q5));
    q = _mm512_fmadd_ps(q, s, _mm512_set1_ps(PK_ERF_Q4));
    q = _mm512_fmadd_ps(q, s, _mm512_set1_ps(PK_ERF_Q3));
    q = _mm512_fmadd_ps(q, s, _mm512_set1_ps(PK_ERF_Q2));
    q = _mm512_fmadd_ps(q, s, _mm512_set1_ps(PK_ERF_Q1));
    q = _mm512_fmadd_ps(q, s, _mm512_set1_ps(PK_ERF_Q0));
    __m512 below = _mm512_fmadd_ps(x, q, x);
    __m512 t = _mm512_sub_ps(a, one);
    __m512 g = _mm512_set1_ps(PK_ERF_G9);
    g = _mm512_fmadd_ps(g, t, _mm512_set1_ps(PK_ERF_G8));
    g = _mm512_fmadd_ps(g, t, _mm512_set1_ps(PK_ERF_G7));
    g = _mm512_fmadd_ps(g, t, _mm512_set1_ps(PK_ERF_G6));
    g = _mm512_fmadd_ps(g, t, _mm512_set1_ps(PK_ERF_G5));
    g = _mm512_fmadd_ps(g, t, _mm512_set1_ps(PK_ERF_G4));
    g = _mm512_fmadd_ps(g, t, _mm512_set1_ps(PK_ERF_G3));
    g = _mm512_fmadd_ps(g, t, _mm512_set1_ps(PK_ERF_G2));
    g = _mm512_fmadd_ps(g, t, _mm512_set1_ps(PK_ERF_G1));
    g = _mm512_fmadd_ps(g, t, _mm512_set1_ps(PK_ERF_G0));
    __m512 ng = _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(g), sign));
    __m512i mid = _mm512_or_si512(_mm512_castps_si512(_mm512_sub_ps(one, z_exp(ng))), xs);
    __m512i sat = _mm512_or_si512(_mm512_castps_si512(one), xs);
    __m512 r = _mm512_mask_blend_ps(_mm512_cmp_ps_mask(a, _mm512_set1_ps(4.0f), _CMP_LT_OQ),
                                    _mm512_castsi512_ps(sat), _mm512_castsi512_ps(mid));
    return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(a, one, _CMP_LT_OQ), r, below);
}

static inline __m512 z_gelu(__m512 x) {
    __m512 e = z_erf(_mm512_mul_ps(x, _mm512_set1_ps(PK_SQRT1_2F)));
    return _mm512_mul_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.5f)), _mm512_add_ps(_mm512_set1_ps(1.0f), e));
}
#endif

/* PK_LANES' reduction: sixteen lanes in two vectors, combined as ref's
 * acc[i] += acc[i + h] for h = 8, 4, 2, 1 */
static inline float lanes_sum(__m256 a0, __m256 a1) {
    __m256 s = _mm256_add_ps(a0, a1);                                   /* h = 8 */
    __m128 q = _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));  /* h = 4 */
    q = _mm_add_ps(q, _mm_movehl_ps(q, q));                             /* h = 2 */
    q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));                         /* h = 1 */
    return _mm_cvtss_f32(q);
}

static inline float hmax(__m256 v) {
    __m128 q = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    q = _mm_max_ps(q, _mm_movehl_ps(q, q));
    q = _mm_max_ss(q, _mm_shuffle_ps(q, q, 1));
    return _mm_cvtss_f32(q);
}

static inline int32_t load32(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return v;
}

/* ------------------------------------------------------- int8 products --- */

static void k_quantize(pk_act *a, const float *x, size_t xs) {
    const uint32_t nb = a->n / a->qb;
#ifdef __AVX512F__
    {   /* a block's 32 floats as two zmm, its bytes by VPMOVSDB */
        const __m512i absm = _mm512_set1_epi32(0x7fffffff);
        for (uint32_t t = 0; t < a->T; t++)
            for (uint32_t b = 0; b < nb; b++) {
                const float *v = x + t * xs + (size_t)b * a->qb;
                int8_t *q = a->q + (size_t)t * a->n + (size_t)b * a->qb;
                __m512 m = _mm512_setzero_ps();
                __mmask16 bad = 0;
                for (uint32_t i = 0; i < a->qb; i += 16) {
                    __m512 z = _mm512_loadu_ps(v + i);
                    bad |= _mm512_cmp_ps_mask(z, z, _CMP_UNORD_Q);
                    m = _mm512_max_ps(_mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(z), absm)), m);
                }
                float amax = hmax(_mm256_max_ps(z_lo(m), z_hi(m)));
                if (bad || !isfinite(amax) || amax < 0x1p-121f) {   /* ref's test */
                    a->d[(size_t)t * nb + b] = 0;
                    memset(q, 0, a->qb);
                    continue;
                }
                a->d[(size_t)t * nb + b] = amax / 127.0f;
                const __m512 id = _mm512_set1_ps(127.0f / amax);
                for (uint32_t i = 0; i < a->qb; i += 16) {
                    __m512i qi = _mm512_cvt_roundps_epi32(_mm512_mul_ps(_mm512_loadu_ps(v + i), id),
                                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                    _mm_storeu_si128((__m128i *)(void *)(q + i), _mm512_cvtsepi32_epi8(qi));
                }
            }
        return;
    }
#endif
    const __m256 sign = _mm256_set1_ps(-0.0f);
    for (uint32_t t = 0; t < a->T; t++)
        for (uint32_t b = 0; b < nb; b++) {
            const float *v = x + t * xs + (size_t)b * a->qb;
            int8_t *q = a->q + (size_t)t * a->n + (size_t)b * a->qb;
            __m256 m = _mm256_setzero_ps();
            __m256 bad = _mm256_setzero_ps();
            for (uint32_t i = 0; i < a->qb; i += 8) {
                __m256 z = _mm256_loadu_ps(v + i);
                bad = _mm256_or_ps(bad, _mm256_cmp_ps(z, z, _CMP_UNORD_Q));
                m = _mm256_max_ps(_mm256_andnot_ps(sign, z), m);
            }
            float amax = hmax(m);
            if (_mm256_movemask_ps(bad) || !isfinite(amax) || amax < 0x1p-121f) {   /* ref's test */
                a->d[(size_t)t * nb + b] = 0;
                memset(q, 0, a->qb);
                continue;
            }
            a->d[(size_t)t * nb + b] = amax / 127.0f;
            const __m256 id = _mm256_set1_ps(127.0f / amax);
            for (uint32_t i = 0; i < a->qb; i += 32) {
                __m256i q0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(v + i), id),
                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                __m256i q1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(v + i + 8), id),
                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                __m256i q2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(v + i + 16), id),
                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                __m256i q3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(_mm256_loadu_ps(v + i + 24), id),
                                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
                /* the packs work within 128-bit lanes; the permute puts the
                 * eight groups of four back in order */
                __m256i h = _mm256_packs_epi16(_mm256_packs_epi32(q0, q1), _mm256_packs_epi32(q2, q3));
                h = _mm256_permutevar8x32_epi32(h, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
                _mm256_storeu_si256((__m256i *)(void *)(q + i), h);
            }
        }
}

/* Activation bytes a column block may hold: the columns a call takes at a
 * time, across all of its panels, so that the block stays in L2 while every
 * panel's weights stream past it. */
#ifndef PK_Q8_BLOCK_BYTES
#define PK_Q8_BLOCK_BYTES (192 * 1024)
#endif

/* An output added to what is there keeps the add inside its branch: clang 18
 * otherwise adds -0.0f where the caller adds nothing, the same bits rounding
 * to nearest and a -0 for a zero sum rounding toward -infinity, where ref's
 * is +0 (tests/q8check; CLIMB.md, 2026-11-10). The empty asm is what the
 * compiler will not run ahead of the branch. */
#ifdef __AVX512F__
#define PK_HELD(v) __asm__("" : "+v"(v))
#else
#define PK_HELD(v) __asm__("" : "+x"(v))
#endif

/* 32 inputs from k on into a tile, g their weights: eight of the tile's
 * PK_Q8_GROUPs at constant offsets, which gcc keeps the accumulators in
 * place across (CLIMB.md, H2). The encoder's blocks are one of these, or
 * two in the fast mode's blocks of 64 (CLIMB.md, 2026-10-28). */
#define PK_Q8_BLOCK32(g, k)                    \
    do {                                       \
        PK_Q8_GROUP((g), (k));                 \
        PK_Q8_GROUP((g) + 64, (k) + 4);        \
        PK_Q8_GROUP((g) + 128, (k) + 8);       \
        PK_Q8_GROUP((g) + 192, (k) + 12);      \
        PK_Q8_GROUP((g) + 256, (k) + 16);      \
        PK_Q8_GROUP((g) + 320, (k) + 20);      \
        PK_Q8_GROUP((g) + 384, (k) + 24);      \
        PK_Q8_GROUP((g) + 448, (k) + 28);      \
    } while (0)

/* Block b of a tile, g its weights: the encoder's 32 inputs unrolled, and
 * with FAST the fast mode's 64 as two of them; any other size (the
 * decoder's, a row a block) as a loop. The fast mode's tiles are functions
 * of their own: with the 64 beside the 32 in one tile, gcc 15 merged the
 * two's last groups and the 32's loop jumped into the 64's for them, its
 * product at 32 up to 5% slower on a 12900HK's P-core. The ymm tiles take
 * the size as a constant, a function each for 32 and 64 (k_gemm_q8_32,
 * k_gemm_q8_64): a run on the 12900HK 1.9% faster under gcc 15 and 1.2%
 * under clang 21 than with the size chosen as the loop runs, and in the
 * fast mode 1.0 and 1.5 points. The zmm tile in C chooses as the loop
 * runs; the encoder's blocks are the assembly tile's (q8z_blocks), which
 * takes any multiple of 32. */
#define PK_Q8_BLOCK(FAST, g, b)                                                   \
    do {                                                                          \
        if (qb == 32) {                                                           \
            PK_Q8_BLOCK32((g) + (size_t)(b) * 32 * 16, (b) * 32);                 \
        } else if (FAST && qb == 64) {                                            \
            PK_Q8_BLOCK32((g) + (size_t)(b) * 64 * 16, (b) * 64);                 \
            PK_Q8_BLOCK32((g) + (size_t)(b) * 64 * 16 + 32 * 16, (b) * 64 + 32);  \
        } else {                                                                  \
            for (uint32_t k = (b) * qb; k < ((b) + 1) * qb; k += 4)               \
                PK_Q8_GROUP((g) + (size_t)k * 16, k);                             \
        }                                                                         \
    } while (0)

#ifdef PK_AVX_VNNI

/* VPDPBUSD takes one factor unsigned. Offsetting it by 128 (an XOR of its
 * sign bit) makes the product
 *
 *   sum (u + 128) v = sum u v + 128 sum v
 *
 * and the second term is taken back off. Which factor carries the offset is
 * a question of what the correction costs. At T >= PK_Q8_XOFF columns the
 * activations do: they are XORed once a column block into a thread-local
 * copy, so the inner loop does no XOR at all, and the correction is 128
 * times each block's sum of a panel's weights, taken a panel at a time: 1/cb
 * of the product. A narrower product (the decoder, one column) offsets the
 * weights instead - an XOR a weight vector, for every column of the tile -
 * and the correction is each column's block sum of activations, 1/rows of
 * the product, where the weights' sums would have cost as much as the
 * product itself (CLIMB.md, H1). */
/* On avx2-vnni, the wsum pass scans a panel's weights once per column block,
 * which costs more than the 2 XORs/group it saves until T >= 24 (at T=16,
 * Cohere's default batch size, wsum dropped Zen 5 avx2-vnni from 239 to 151
 * GMAC/s and Alder Lake from 195 to 188 GMAC/s). */
#define PK_Q8_XOFF 25

static void colsums(int32_t *cs, const pk_act *a) {
    const uint32_t n = a->n, qb = a->qb, nb = n / qb;
    const __m256i one = _mm256_set1_epi8(1);
    for (uint32_t t = 0; t < a->T; t++) {
        const int8_t *x = a->q + (size_t)t * n;
        for (uint32_t b = 0; b < nb; b++) {
            __m256i s = _mm256_setzero_si256();
            for (uint32_t k = b * qb; k < (b + 1) * qb; k += 32)
                s = PK_DPBUSD(s, one, _mm256_loadu_si256((const __m256i *)(const void *)(x + k)));
            __m128i q = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
            q = _mm_add_epi32(q, _mm_shuffle_epi32(q, 0x4E));
            q = _mm_add_epi32(q, _mm_shuffle_epi32(q, 0xB1));
            cs[(size_t)t * nb + b] = _mm_cvtsi128_si32(q) * 128;
        }
    }
}

#ifdef __AVX512F__
/* AVX-512 (the avx512-vnni build): a panel of 16 rows is one zmm of int32
 * sums, and a group of four inputs for them the 64 weight bytes one zmm
 * load takes, so a group is one load and one VPDPBUSD a column where the
 * ymm tile below takes two of each. Every lane does what the ymm tile's
 * does, so the bits are the same. There are two tiles: below PK_Q8_ZMM_XOFF
 * columns (the decoder, up to B=16) two panels at a time by up to 8 columns
 * with the weights offset (and a trailing single panel by PK_Q8_NC); from
 * PK_Q8_ZMM_XOFF up the assembly pair/lone tiles after it. */
#define PK_Q8_ZMM_XOFF 17
#ifndef PK_Q8_NC
#define PK_Q8_NC 8
#endif
#if PK_Q8_NC < 1 || PK_Q8_NC > 12
#error "PK_Q8_NC is 1 to 12: the tiles below are written for at most 12 columns"
#endif

#define PK_Q8_GROUP(g, k)                                                                \
    do {                                                                                 \
        const __m512i wv = _mm512_xor_si512(_mm512_loadu_si512((const void *)(g)), off); \
        for (int c = 0; c < NC; c++) {                                                   \
            int32_t v;                                                                   \
            memcpy(&v, x[c] + (k), 4);                                                   \
            s[c] = _mm512_dpbusd_epi32(s[c], wv, _mm512_set1_epi32(v));                  \
        }                                                                                \
    } while (0)

#define PK_Q8_GROUP2(g0, g1, k)                                                             \
    do {                                                                                    \
        const __m512i wv0 = _mm512_xor_si512(_mm512_loadu_si512((const void *)(g0)), off);  \
        const __m512i wv1 = _mm512_xor_si512(_mm512_loadu_si512((const void *)(g1)), off);  \
        for (int c = 0; c < NC; c++) {                                                      \
            int32_t v;                                                                      \
            memcpy(&v, x[c] + (k), 4);                                                      \
            const __m512i xb = _mm512_set1_epi32(v);                                        \
            s0[c] = _mm512_dpbusd_epi32(s0[c], wv0, xb);                                    \
            s1[c] = _mm512_dpbusd_epi32(s1[c], wv1, xb);                                    \
        }                                                                                   \
    } while (0)

#define PK_Q8_BLOCK32_2(g0, g1, k)                           \
    do {                                                     \
        PK_Q8_GROUP2((g0), (g1), (k));                       \
        PK_Q8_GROUP2((g0) + 64, (g1) + 64, (k) + 4);         \
        PK_Q8_GROUP2((g0) + 128, (g1) + 128, (k) + 8);       \
        PK_Q8_GROUP2((g0) + 192, (g1) + 192, (k) + 12);      \
        PK_Q8_GROUP2((g0) + 256, (g1) + 256, (k) + 16);      \
        PK_Q8_GROUP2((g0) + 320, (g1) + 320, (k) + 20);      \
        PK_Q8_GROUP2((g0) + 384, (g1) + 384, (k) + 24);      \
        PK_Q8_GROUP2((g0) + 448, (g1) + 448, (k) + 28);      \
    } while (0)

#define PK_Q8_BLOCK2(FAST, g0, g1, b)                                                             \
    do {                                                                                          \
        if (qb == 32) {                                                                           \
            const size_t bo = (size_t)(b) * 32 * 16;                                              \
            PK_Q8_BLOCK32_2((g0) + bo, (g1) + bo, (b) * 32);                                      \
        } else if (FAST && qb == 64) {                                                            \
            const size_t bo = (size_t)(b) * 64 * 16;                                              \
            PK_Q8_BLOCK32_2((g0) + bo, (g1) + bo, (b) * 64);                                      \
            PK_Q8_BLOCK32_2((g0) + bo + 32 * 16, (g1) + bo + 32 * 16, (b) * 64 + 32);             \
        } else {                                                                                  \
            for (uint32_t k = (b) * qb; k < ((b) + 1) * qb; k += 4)                               \
                PK_Q8_GROUP2((g0) + (size_t)k * 16, (g1) + (size_t)k * 16, k);                    \
        }                                                                                         \
    } while (0)

static inline __attribute__((always_inline))
void q8_tile2(float *out, size_t os, const int8_t *w0, const int8_t *w1, uint32_t n,
              const float *ws, const float *bias, const pk_act *a, uint32_t t0, int add,
              const int32_t *cs, const int NC, const int FAST) {
    const uint32_t qb = a->qb, nb = n / qb;
    const __m512i off = _mm512_set1_epi8((char)0x80);
    const uint8_t *x[8];
    for (int c = 0; c < NC; c++)
        x[c] = (const uint8_t *)(a->q + (size_t)(t0 + c) * n);
    if (NC <= 6) {
        __m512 f0[6], f1[6];
        for (int c = 0; c < NC; c++) f0[c] = f1[c] = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            __m512i s0[6], s1[6];
            for (int c = 0; c < NC; c++) s0[c] = s1[c] = _mm512_setzero_si512();
            PK_Q8_BLOCK2(FAST, w0, w1, b);
            for (int c = 0; c < NC; c++) {
                const __m512i cv = _mm512_set1_epi32(cs[(size_t)c * nb + b]);
                const __m512 d = _mm512_set1_ps(a->d[(size_t)(t0 + c) * nb + b]);
                f0[c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s0[c], cv)), d, f0[c]);
                f1[c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s1[c], cv)), d, f1[c]);
            }
        }
        const __m512 sc0 = _mm512_loadu_ps(ws), sc1 = _mm512_loadu_ps(ws + 16);
        for (int c = 0; c < NC; c++) {
            float *o = out + (size_t)(t0 + c) * os;
            __m512 v0 = _mm512_mul_ps(f0[c], sc0), v1 = _mm512_mul_ps(f1[c], sc1);
            if (bias) {
                v0 = _mm512_add_ps(v0, _mm512_loadu_ps(bias));
                v1 = _mm512_add_ps(v1, _mm512_loadu_ps(bias + 16));
            }
            if (add) {
                v0 = _mm512_add_ps(_mm512_loadu_ps(o), v0);
                v1 = _mm512_add_ps(_mm512_loadu_ps(o + 16), v1);
                PK_HELD(v0);
                PK_HELD(v1);
            }
            _mm512_storeu_ps(o, v0);
            _mm512_storeu_ps(o + 16, v1);
        }
        return;
    }
    _Alignas(64) float f0b[8 * 16], f1b[8 * 16];
    for (int c = 0; c < NC; c++) {
        _mm512_store_ps(f0b + c * 16, _mm512_setzero_ps());
        _mm512_store_ps(f1b + c * 16, _mm512_setzero_ps());
    }
    for (uint32_t b = 0; b < nb; b++) {
        __m512i s0[8], s1[8];
        for (int c = 0; c < NC; c++) s0[c] = s1[c] = _mm512_setzero_si512();
        PK_Q8_BLOCK2(FAST, w0, w1, b);
        for (int c = 0; c < NC; c++) {
            const __m512i cv = _mm512_set1_epi32(cs[(size_t)c * nb + b]);
            const __m512 d = _mm512_set1_ps(a->d[(size_t)(t0 + c) * nb + b]);
            _mm512_store_ps(f0b + c * 16,
                _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s0[c], cv)), d, _mm512_load_ps(f0b + c * 16)));
            _mm512_store_ps(f1b + c * 16,
                _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s1[c], cv)), d, _mm512_load_ps(f1b + c * 16)));
        }
    }
    const __m512 sc0 = _mm512_loadu_ps(ws), sc1 = _mm512_loadu_ps(ws + 16);
    for (int c = 0; c < NC; c++) {
        float *o = out + (size_t)(t0 + c) * os;
        __m512 v0 = _mm512_mul_ps(_mm512_load_ps(f0b + c * 16), sc0);
        __m512 v1 = _mm512_mul_ps(_mm512_load_ps(f1b + c * 16), sc1);
        if (bias) {
            v0 = _mm512_add_ps(v0, _mm512_loadu_ps(bias));
            v1 = _mm512_add_ps(v1, _mm512_loadu_ps(bias + 16));
        }
        if (add) {
            v0 = _mm512_add_ps(_mm512_loadu_ps(o), v0);
            v1 = _mm512_add_ps(_mm512_loadu_ps(o + 16), v1);
            PK_HELD(v0);
            PK_HELD(v1);
        }
        _mm512_storeu_ps(o, v0);
        _mm512_storeu_ps(o + 16, v1);
    }
}

static inline __attribute__((always_inline))
void q8_tile(float *out, size_t os, const int8_t *w, uint32_t n, const float *ws,
             const float *bias, const pk_act *a, uint32_t t0, int add, const int32_t *cs,
             const int NC, const int FAST) {
    const uint32_t qb = a->qb, nb = n / qb;
    const __m512i off = _mm512_set1_epi8((char)0x80);
    __m512 f[12];
    const uint8_t *x[12];
    for (int c = 0; c < NC; c++) {
        f[c] = _mm512_setzero_ps();
        x[c] = (const uint8_t *)(a->q + (size_t)(t0 + c) * n);
    }
    for (uint32_t b = 0; b < nb; b++) {
        __m512i s[12];
        for (int c = 0; c < NC; c++) s[c] = _mm512_setzero_si512();
        PK_Q8_BLOCK(FAST, w, b);
        for (int c = 0; c < NC; c++) {
            const __m512i cv = _mm512_set1_epi32(cs[(size_t)c * nb + b]);
            const __m512 d = _mm512_set1_ps(a->d[(size_t)(t0 + c) * nb + b]);
            f[c] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(s[c], cv)), d, f[c]);
        }
    }
    const __m512 sc = _mm512_loadu_ps(ws);
    for (int c = 0; c < NC; c++) {
        float *o = out + (size_t)(t0 + c) * os;
        __m512 v = _mm512_mul_ps(f[c], sc);
        if (bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias));
        if (add) { v = _mm512_add_ps(_mm512_loadu_ps(o), v); PK_HELD(v); }
        _mm512_storeu_ps(o, v);
    }
}

/* the tiles of two panels over columns [0, c1), 8 at a time */
#define PK_Q8_TILE2_N(N, FAST) \
    q8_tile2(o, os, wp, wp + (size_t)16 * n, n, ws + r, b, a, t, add, cs + (size_t)t * nb, N, FAST)
#define PK_Q8_TILES2(FAST)                               \
    do {                                                 \
        uint32_t t = 0;                                  \
        for (; t + 8 <= c1; t += 8)                      \
            PK_Q8_TILE2_N(8, FAST);                      \
        switch (c1 - t) {                                \
        case 7: PK_Q8_TILE2_N(7, FAST); break;           \
        case 6: PK_Q8_TILE2_N(6, FAST); break;           \
        case 5: PK_Q8_TILE2_N(5, FAST); break;           \
        case 4: PK_Q8_TILE2_N(4, FAST); break;           \
        case 3: PK_Q8_TILE2_N(3, FAST); break;           \
        case 2: PK_Q8_TILE2_N(2, FAST); break;           \
        case 1: PK_Q8_TILE2_N(1, FAST); break;           \
        default: break;                                  \
        }                                                \
    } while (0)

/* the tiles of one panel over columns [0, c1), PK_Q8_NC at a time */
#define PK_Q8_TILE_N(N, FAST) q8_tile(o, os, wp, n, ws + r, b, a, t, add, cs + (size_t)t * nb, N, FAST)
#define PK_Q8_TILES(FAST)                                \
    do {                                                 \
        uint32_t t = 0;                                  \
        for (; t + PK_Q8_NC <= c1; t += PK_Q8_NC)        \
            PK_Q8_TILE_N(PK_Q8_NC, FAST);                \
        switch (c1 - t) {                                \
        case 11: PK_Q8_TILE_N(11, FAST); break;          \
        case 10: PK_Q8_TILE_N(10, FAST); break;          \
        case 9: PK_Q8_TILE_N(9, FAST); break;            \
        case 8: PK_Q8_TILE_N(8, FAST); break;            \
        case 7: PK_Q8_TILE_N(7, FAST); break;            \
        case 6: PK_Q8_TILE_N(6, FAST); break;            \
        case 5: PK_Q8_TILE_N(5, FAST); break;            \
        case 4: PK_Q8_TILE_N(4, FAST); break;            \
        case 3: PK_Q8_TILE_N(3, FAST); break;            \
        case 2: PK_Q8_TILE_N(2, FAST); break;            \
        case 1: PK_Q8_TILE_N(1, FAST); break;            \
        default: break;                                  \
        }                                                \
    } while (0)

/* fewer than PK_Q8_ZMM_XOFF columns */
static inline __attribute__((always_inline))
void q8_zmm_few(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                uint32_t rows, const pk_act *a, int add, const int FAST) {
    const uint32_t n = a->n, nb = n / a->qb, c1 = a->T;
    int32_t cs[PK_Q8_ZMM_XOFF * PK_MAX_BLOCKS];
    colsums(cs, a);
    uint32_t r = 0;
    for (; r + 32 <= rows; r += 32) {
        const int8_t *wp = w + (size_t)r * n;
        float *o = out + r;
        const float *b = bias ? bias + r : NULL;
        PK_Q8_TILES2(FAST);
    }
    for (; r < rows; r += 16) {
        const int8_t *wp = w + (size_t)r * n;
        float *o = out + r;
        const float *b = bias ? bias + r : NULL;
        PK_Q8_TILES(FAST);
    }
}

/* the fast mode's blocks of 64 (PK_Q8_BLOCK) */
static __attribute__((noinline))
void q8_zmm_few64(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                  uint32_t rows, const pk_act *a, int add) {
    q8_zmm_few(out, os, w, ws, bias, rows, a, add, 1);
}

/* The tiles from PK_Q8_XOFF columns up, their block loops in assembly. A
 * Zen 5 takes two vector loads a cycle of any width, and a block of one
 * panel by eight columns is 81 of them for its 64 VPDPBUSD and 8 FMA: 40.5
 * cycles, where the two multiplier pipes would take 36. With two panels a
 * broadcast serves two VPDPBUSD: a group is 2 weight loads and 6
 * broadcasts for 12 VPDPBUSD, and the pipes are the bound again (CLIMB.md,
 * 2026-11-09). So the panels go two at a time by six columns, and a panel
 * left over, or a call of one (the attention's V, core/encoder.c's
 * panel_item), by twelve. Either way the 32 registers are
 *
 *   zmm0-11    a block's sums: a pair's panel 0 by column, then panel 1
 *   zmm12-23   the float chains, likewise
 *   zmm24-25   a group's weights, each panel's
 *   zmm26-29   broadcasts
 *   zmm30      a column's scale
 *
 * A block's sums start at minus 128 x its weights' sums, so the offset's
 * correction (PK_Q8_XOFF) is a register move. One chain a sum is enough:
 * twelve of a block's 8 VPDPBUSD at 4 cycles each fit the 54 cycles that
 * its 108 uops take on the two pipes. In assembly because the loop wants
 * every register, and gcc and clang each spill a different part of the C
 * (CLIMB.md, 2026-10-24, the x86 backends under two compilers). The loops
 * are strings of 8 KB, past the 4095 characters C11 requires a compiler to
 * take in a literal, which clang's -Wpedantic points out; gcc and clang
 * take them whole. */
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
#endif

#define Q8Z_ZERO(r) "vpxord %%xmm" r ", %%xmm" r ", %%xmm" r "\n\t"
#define Q8Z_MOVE(a, b) "vmovdqa64 %%zmm" a ", %%zmm" b "\n\t"
#define Q8Z_STORE(r, o) "vmovaps %%zmm" r ", " o "(%[i])\n\t"
#define Q8Z_X(m, r) "vpbroadcastd " m ", %%zmm" r "\n\t"
#define Q8Z_HEAD                                                                                  \
    Q8Z_ZERO("12") Q8Z_ZERO("13") Q8Z_ZERO("14") Q8Z_ZERO("15") Q8Z_ZERO("16") Q8Z_ZERO("17")   \
    Q8Z_ZERO("18") Q8Z_ZERO("19") Q8Z_ZERO("20") Q8Z_ZERO("21") Q8Z_ZERO("22") Q8Z_ZERO("23")   \
    ".p2align 6\n"                                                                                \
    "1:\n\t"
#define Q8Z_TAIL                                                                                  \
    "dec %[nb]\n\t"                                                                               \
    "jnz 1b\n\t"                                                                                  \
    "mov %[f], %[i]\n\t"                                                                          \
    Q8Z_STORE("12", "0") Q8Z_STORE("13", "64") Q8Z_STORE("14", "128") Q8Z_STORE("15", "192")     \
    Q8Z_STORE("16", "256") Q8Z_STORE("17", "320") Q8Z_STORE("18", "384") Q8Z_STORE("19", "448")  \
    Q8Z_STORE("20", "512") Q8Z_STORE("21", "576") Q8Z_STORE("22", "640") Q8Z_STORE("23", "704")
#define Q8Z_CLOBBERS                                                                              \
    "cc", "memory", "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8",      \
    "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18",     \
    "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28",    \
    "zmm29", "zmm30"

/* a pair's group of four inputs: W its offset from the block's weights, X from the columns */
#define Q8Z_DP2(x, s0, s1)                                \
    "vpdpbusd %%zmm24, %%zmm" x ", %%zmm" s0 "\n\t"       \
    "vpdpbusd %%zmm25, %%zmm" x ", %%zmm" s1 "\n\t"
#define Q8Z_GROUP2(W, X)                                  \
    "vmovdqu64 " W "(%[w0]), %%zmm24\n\t"                 \
    "vmovdqu64 " W "(%[w1]), %%zmm25\n\t"                 \
    Q8Z_X(X "(%[x])", "26")                               \
    Q8Z_X(X "(%[x],%[n])", "27")                          \
    Q8Z_X(X "(%[x],%[n],2)", "28")                        \
    Q8Z_X(X "(%[x3])", "29")                              \
    Q8Z_DP2("26", "0", "6") Q8Z_DP2("27", "1", "7")       \
    Q8Z_DP2("28", "2", "8") Q8Z_DP2("29", "3", "9")       \
    Q8Z_X(X "(%[x],%[n],4)", "26")                        \
    Q8Z_X(X "(%[x3],%[n],2)", "27")                       \
    Q8Z_DP2("26", "4", "10") Q8Z_DP2("27", "5", "11")

/* a column's finish in a pair: its scale at D, its two sums into its two chains */
#define Q8Z_FINISH2(D, S0, S1, F0, F1)                    \
    "vbroadcastss " D ", %%zmm30\n\t"                     \
    "vcvtdq2ps %%zmm" S0 ", %%zmm" S0 "\n\t"              \
    "vcvtdq2ps %%zmm" S1 ", %%zmm" S1 "\n\t"              \
    "vfmadd231ps %%zmm30, %%zmm" S0 ", %%zmm" F0 "\n\t"   \
    "vfmadd231ps %%zmm30, %%zmm" S1 ", %%zmm" F1 "\n\t"

/* nb blocks of h x 32 inputs of a pair's tile: w0 and w1 the two panels'
 * weights, x the first of its six columns, n apart, as offset bytes, d
 * that column's scales, the columns' ds bytes apart, s each block's two
 * starts. Into f: panel 0's six columns, 16 floats each, then panel 1's. */
static inline __attribute__((always_inline))
void q8z_pair(float *f, const int8_t *w0, const int8_t *w1, const uint8_t *x, size_t n,
              const float *d, size_t ds, const __m512i *s, size_t nb, size_t h) {
    const uint8_t *x3 = x + 3 * n;
    size_t i;
    __asm__ volatile(
        Q8Z_HEAD
        "vmovdqa64 (%[s]), %%zmm0\n\t"
        "vmovdqa64 64(%[s]), %%zmm6\n\t"
        Q8Z_MOVE("0", "1") Q8Z_MOVE("0", "2") Q8Z_MOVE("0", "3") Q8Z_MOVE("0", "4") Q8Z_MOVE("0", "5")
        Q8Z_MOVE("6", "7") Q8Z_MOVE("6", "8") Q8Z_MOVE("6", "9") Q8Z_MOVE("6", "10") Q8Z_MOVE("6", "11")
        "mov %[h], %[i]\n"
        "2:\n\t"
        Q8Z_GROUP2("0", "0") Q8Z_GROUP2("64", "4") Q8Z_GROUP2("128", "8") Q8Z_GROUP2("192", "12")
        Q8Z_GROUP2("256", "16") Q8Z_GROUP2("320", "20") Q8Z_GROUP2("384", "24") Q8Z_GROUP2("448", "28")
        "add $512, %[w0]\n\t"
        "add $512, %[w1]\n\t"
        "add $32, %[x]\n\t"
        "add $32, %[x3]\n\t"
        "dec %[i]\n\t"
        "jnz 2b\n\t"
        Q8Z_FINISH2("(%[d])", "0", "6", "12", "18")
        Q8Z_FINISH2("(%[d],%[ds])", "1", "7", "13", "19")
        Q8Z_FINISH2("(%[d],%[ds],2)", "2", "8", "14", "20")
        "lea (%[d],%[ds],2), %[i]\n\t"
        Q8Z_FINISH2("(%[i],%[ds])", "3", "9", "15", "21")
        Q8Z_FINISH2("(%[d],%[ds],4)", "4", "10", "16", "22")
        "lea (%[i],%[ds],2), %[i]\n\t"
        Q8Z_FINISH2("(%[i],%[ds])", "5", "11", "17", "23")
        "add $4, %[d]\n\t"
        "add $128, %[s]\n\t"
        Q8Z_TAIL
        : [w0] "+r"(w0), [w1] "+r"(w1), [x] "+r"(x), [x3] "+r"(x3), [d] "+r"(d), [s] "+r"(s),
          [nb] "+r"(nb), [i] "=&r"(i)
        : [n] "r"(n), [ds] "r"(ds), [h] "m"(h), [f] "m"(f)
        : Q8Z_CLOBBERS);
}

/* one panel's group, for twelve columns */
#define Q8Z_DP1(x, s) "vpdpbusd %%zmm24, %%zmm" x ", %%zmm" s "\n\t"
#define Q8Z_GROUP1(W, X)                                                              \
    "vmovdqu64 " W "(%[w0]), %%zmm24\n\t"                                             \
    Q8Z_X(X "(%[x])", "26") Q8Z_X(X "(%[x],%[n])", "27")                              \
    Q8Z_X(X "(%[x],%[n],2)", "28") Q8Z_X(X "(%[x3])", "29")                           \
    Q8Z_DP1("26", "0") Q8Z_DP1("27", "1") Q8Z_DP1("28", "2") Q8Z_DP1("29", "3")       \
    Q8Z_X(X "(%[x],%[n],4)", "26") Q8Z_X(X "(%[x3],%[n],2)", "27")                    \
    Q8Z_X(X "(%[x6])", "28") Q8Z_X(X "(%[x6],%[n])", "29")                            \
    Q8Z_DP1("26", "4") Q8Z_DP1("27", "5") Q8Z_DP1("28", "6") Q8Z_DP1("29", "7")       \
    Q8Z_X(X "(%[x6],%[n],2)", "26") Q8Z_X(X "(%[x9])", "27")                          \
    Q8Z_X(X "(%[x6],%[n],4)", "28") Q8Z_X(X "(%[x9],%[n],2)", "29")                   \
    Q8Z_DP1("26", "8") Q8Z_DP1("27", "9") Q8Z_DP1("28", "10") Q8Z_DP1("29", "11")

#define Q8Z_FINISH1(D, S, F)                              \
    "vbroadcastss " D ", %%zmm30\n\t"                     \
    "vcvtdq2ps %%zmm" S ", %%zmm" S "\n\t"                \
    "vfmadd231ps %%zmm30, %%zmm" S ", %%zmm" F "\n\t"
#define Q8Z_STEP2DS "lea (%[i],%[ds],2), %[i]\n\t"

/* The same for one panel's tile of twelve columns: s a start a block, f the
 * twelve columns. The broadcasts are its bound, 13 loads for a group's 12
 * VPDPBUSD: 577 GMAC/s on L1-resident data where the pair's tile ran 620
 * and eight columns 554 (CLIMB.md, 2026-11-09). */
static inline __attribute__((always_inline))
void q8z_lone(float *f, const int8_t *w0, const uint8_t *x, size_t n, const float *d, size_t ds,
              const __m512i *s, size_t nb, size_t h) {
    const uint8_t *x3 = x + 3 * n, *x6 = x + 6 * n, *x9 = x + 9 * n;
    size_t i;
    __asm__ volatile(
        Q8Z_HEAD
        "vmovdqa64 (%[s]), %%zmm0\n\t"
        Q8Z_MOVE("0", "1") Q8Z_MOVE("0", "2") Q8Z_MOVE("0", "3") Q8Z_MOVE("0", "4") Q8Z_MOVE("0", "5")
        Q8Z_MOVE("0", "6") Q8Z_MOVE("0", "7") Q8Z_MOVE("0", "8") Q8Z_MOVE("0", "9") Q8Z_MOVE("0", "10")
        Q8Z_MOVE("0", "11")
        "mov %[h], %[i]\n"
        "2:\n\t"
        Q8Z_GROUP1("0", "0") Q8Z_GROUP1("64", "4") Q8Z_GROUP1("128", "8") Q8Z_GROUP1("192", "12")
        Q8Z_GROUP1("256", "16") Q8Z_GROUP1("320", "20") Q8Z_GROUP1("384", "24") Q8Z_GROUP1("448", "28")
        "add $512, %[w0]\n\t"
        "add $32, %[x]\n\t"
        "add $32, %[x3]\n\t"
        "add $32, %[x6]\n\t"
        "add $32, %[x9]\n\t"
        "dec %[i]\n\t"
        "jnz 2b\n\t"
        Q8Z_FINISH1("(%[d])", "0", "12")
        Q8Z_FINISH1("(%[d],%[ds])", "1", "13")
        Q8Z_FINISH1("(%[d],%[ds],2)", "2", "14")
        "lea (%[d],%[ds],2), %[i]\n\t"
        Q8Z_FINISH1("(%[i],%[ds])", "3", "15")
        Q8Z_FINISH1("(%[i],%[ds],2)", "4", "16")
        Q8Z_STEP2DS
        Q8Z_FINISH1("(%[i],%[ds])", "5", "17")
        Q8Z_FINISH1("(%[i],%[ds],2)", "6", "18")
        Q8Z_STEP2DS
        Q8Z_FINISH1("(%[i],%[ds])", "7", "19")
        Q8Z_FINISH1("(%[i],%[ds],2)", "8", "20")
        Q8Z_STEP2DS
        Q8Z_FINISH1("(%[i],%[ds])", "9", "21")
        Q8Z_FINISH1("(%[i],%[ds],2)", "10", "22")
        Q8Z_STEP2DS
        Q8Z_FINISH1("(%[i],%[ds])", "11", "23")
        "add $4, %[d]\n\t"
        "add $64, %[s]\n\t"
        Q8Z_TAIL
        : [w0] "+r"(w0), [x] "+r"(x), [x3] "+r"(x3), [x6] "+r"(x6), [x9] "+r"(x9), [d] "+r"(d),
          [s] "+r"(s), [nb] "+r"(nb), [i] "=&r"(i)
        : [n] "r"(n), [ds] "r"(ds), [h] "m"(h), [f] "m"(f)
        : Q8Z_CLOBBERS);
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif

/* What the tiles keep a thread: each block's starts for a pair of panels,
 * and the offset copy of a column block, which is at least a tile's twelve
 * columns of the widest input. Its address is taken once a call from a
 * function gcc does not inline: in libpiquito.so a thread-local is reached
 * through a call to __tls_get_addr, which gcc would make at each use and
 * clang makes once (2% of a run on one thread and 6% on sixteen when the
 * copy was reached from the product itself, CLIMB.md, 2026-10-27). */
#if PK_Q8_BLOCK_BYTES < 12 * 32 * PK_MAX_BLOCKS
#error "PK_Q8_BLOCK_BYTES holds twelve columns of the widest input"
#endif
typedef struct {
    __m512i s[2 * PK_MAX_BLOCKS];
    uint8_t x[PK_Q8_BLOCK_BYTES];
} q8z_scratch;

static __attribute__((noinline)) q8z_scratch *zmm_scratch(void) {
    static _Thread_local _Alignas(64) q8z_scratch z;
    return &z;
}

/* a panel's blocks' starts, step vectors apart: minus 128 x the block's sums of its weights */
static inline void q8z_starts(__m512i *s, int step, const int8_t *wp, uint32_t nb, uint32_t qb) {
    const __m512i one = _mm512_set1_epi8(1);
    for (uint32_t b = 0; b < nb; b++, s += step) {
        __m512i v = _mm512_setzero_si512();
        for (uint32_t k = b * qb; k < (b + 1) * qb; k += 4)
            v = _mm512_dpbusd_epi32(v, one, _mm512_loadu_si512((const void *)(wp + (size_t)k * 16)));
        *s = _mm512_sub_epi32(_mm512_setzero_si512(), _mm512_slli_epi32(v, 7));
    }
}

/* nc columns of a panel out of a tile's floats: by the rows' scales, with the bias, onto o */
static inline __attribute__((always_inline))
void q8z_out(float *o, size_t os, const float *f, uint32_t nc, const float *ws, const float *bias,
             int add) {
    const __m512 sc = _mm512_loadu_ps(ws);
    for (uint32_t c = 0; c < nc; c++, o += os, f += 16) {
        __m512 v = _mm512_mul_ps(_mm512_load_ps(f), sc);
        if (bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias));
        if (add) { v = _mm512_add_ps(_mm512_loadu_ps(o), v); PK_HELD(v); }
        _mm512_storeu_ps(o, v);
    }
}

/* PK_Q8_XOFF columns or more. A last tile short of its six or twelve
 * columns is the tile that ends at the last column: the columns it makes a
 * second time are the same bits, and are not written. */
static void q8_zmm_wide(float *out, size_t os, const int8_t *w, const float *ws,
                        const float *bias, uint32_t rows, const pk_act *a, int add) {
    const uint32_t n = a->n, qb = a->qb, nb = n / qb, T = a->T;
    const size_t ds = (size_t)nb * sizeof(float), h = qb / 32;
    q8z_scratch *const z = zmm_scratch();
    const __m256i off = _mm256_set1_epi8((char)0x80);
    _Alignas(64) float f[12 * 16];
    uint32_t cb = PK_Q8_BLOCK_BYTES / n;
    cb = cb < 12 ? 12 : cb - cb % 12;
    for (uint32_t c0 = 0; c0 < T; c0 += cb) {
        const uint32_t c1 = T - c0 < cb ? T : c0 + cb;
        const uint32_t cs = c1 - c0 < 12 ? c1 - 12 : c0;        /* the first column copied */
        const int8_t *src = a->q + (size_t)cs * n;
        for (size_t i = 0; i < (size_t)(c1 - cs) * n; i += 32)
            _mm256_store_si256((__m256i *)(void *)(z->x + i),
                               _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(src + i)), off));
        uint32_t r = 0;
        for (; r + 32 <= rows; r += 32) {
            const int8_t *wp = w + (size_t)r * n;
            q8z_starts(z->s, 2, wp, nb, qb);
            q8z_starts(z->s + 1, 2, wp + (size_t)16 * n, nb, qb);
            for (uint32_t t = c0; t < c1; t += 6) {
                const uint32_t ts = t + 6 <= c1 ? t : c1 - 6, skip = t - ts;
                q8z_pair(f, wp, wp + (size_t)16 * n, z->x + (size_t)(ts - cs) * n, n,
                         a->d + (size_t)ts * nb, ds, z->s, nb, h);
                for (uint32_t p = 0; p < 2; p++)
                    q8z_out(out + (size_t)t * os + r + 16 * p, os, f + (6 * p + skip) * 16, 6 - skip,
                            ws + r + 16 * p, bias ? bias + r + 16 * p : NULL, add);
            }
        }
        if (r < rows) {
            const int8_t *wp = w + (size_t)r * n;
            q8z_starts(z->s, 1, wp, nb, qb);
            for (uint32_t t = c0; t < c1; t += 12) {
                const uint32_t ts = t + 12 <= c1 ? t : c1 - 12, skip = t - ts;
                q8z_lone(f, wp, z->x + (size_t)(ts - cs) * n, n, a->d + (size_t)ts * nb, ds, z->s, nb, h);
                q8z_out(out + (size_t)t * os + r, os, f + skip * 16, 12 - skip, ws + r,
                        bias ? bias + r : NULL, add);
            }
        }
    }
}

/* One column, which every product of the decoder is: its groups dealt in
 * turn to eight sums and added at the block's end, the same integer. One
 * sum a panel is one chain of VPDPBUSD, 4 cycles a group on a Zen 5, where
 * the group's two loads would allow one a cycle (CLIMB.md, 2026-11-09). */
static void q8_zmm_one(float *out, const int8_t *w, const float *ws, const float *bias,
                       uint32_t rows, const pk_act *a, int add) {
    const uint32_t n = a->n, qb = a->qb, nb = n / qb;
    const __m512i off = _mm512_set1_epi8((char)0x80);
    int32_t cs[PK_MAX_BLOCKS];
    colsums(cs, a);
    for (uint32_t r = 0; r < rows; r += 16) {
        const int8_t *g = w + (size_t)r * n;
        __m512 f = _mm512_setzero_ps();
        for (uint32_t b = 0; b < nb; b++) {
            __m512i s[8];
            for (int j = 0; j < 8; j++) s[j] = _mm512_setzero_si512();
            for (uint32_t k = b * qb; k < (b + 1) * qb; k += 32)
                for (uint32_t j = 0; j < 8; j++) {
                    const __m512i wv = _mm512_loadu_si512((const void *)(g + (size_t)(k + 4 * j) * 16));
                    s[j] = _mm512_dpbusd_epi32(s[j], _mm512_xor_si512(wv, off),
                                               _mm512_set1_epi32(load32(a->q + k + 4 * j)));
                }
            const __m512i t = _mm512_add_epi32(
                _mm512_add_epi32(_mm512_add_epi32(s[0], s[1]), _mm512_add_epi32(s[2], s[3])),
                _mm512_add_epi32(_mm512_add_epi32(s[4], s[5]), _mm512_add_epi32(s[6], s[7])));
            f = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(t, _mm512_set1_epi32(cs[b]))),
                                _mm512_set1_ps(a->d[b]), f);
        }
        __m512 v = _mm512_mul_ps(f, _mm512_loadu_ps(ws + r));
        if (bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias + r));
        if (add) { v = _mm512_add_ps(_mm512_loadu_ps(out + r), v); PK_HELD(v); }
        _mm512_storeu_ps(out + r, v);
    }
}

static void q8_zmm(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                   uint32_t rows, const pk_act *a, int add) {
    if (a->T >= PK_Q8_ZMM_XOFF)
        q8_zmm_wide(out, os, w, ws, bias, rows, a, add);
    else if (a->T == 1)
        q8_zmm_one(out, w, ws, bias, rows, a, add);
    else if (a->qb == 64)
        q8_zmm_few64(out, os, w, ws, bias, rows, a, add);
    else
        q8_zmm_few(out, os, w, ws, bias, rows, a, add, 0);
}


#ifdef PK_AMX_INT8
/* AMX (the amx-int8 build). TDPBSSD multiplies tile A, signed bytes, by
 * tile B, signed bytes, into tile C's exact int32 sums: C[m][r] += sum over
 * i of A[m][i] B[i/4][4r + i%4]. A block of one panel is a B tile as the
 * file holds it (8 rows of a group's 64 bytes: four inputs for each of the
 * 16 rows), A is 16 columns' 32 bytes of the block, n apart, and C the 16
 * columns by the panel's 16 rows. Signed by signed, so no offset. Each
 * block's C goes to L1 and comes back a column at a time into that
 * column's float chain, as the zmm tile's sums do. The fast mode's block
 * of 64 is a B tile of all 16 rows and an A of 64 bytes a column: the same
 * product, store and chains a block for twice the inputs.
 *
 * The blocks are a software pipeline. A TDPBSSD takes 16 cycles at K = 32
 * as at 64, a TILESTORED 17 and 19 uops on port 5, and beside them every
 * zmm convert and FMA goes to port 0: a block's 32 of them are its floor.
 * A store issued right after its own product waits that product out, and
 * the next block's tile loads wait behind the store; so step b loads and
 * multiplies block b (tiles 0 1 into 2 for b even, 4 5 into 3 for b odd),
 * stores block b-1's C, multiplied a step before, and runs the chains of
 * block b-3, from a ring of four buffers: 57.5 cycles a block became 45.7
 * in a loop of it alone, and a c7i.large's `piquito-c bench` 25.8x became
 * 28.9x (CLIMB.md, 2026-10-24, AMX's pipelined loop). A last group short
 * of 16 columns is padded to 16 (k_gemm_q8); blocks no multiple of 4 (none
 * of the model's) take the zmm tile.
 *
 * A thread's tiles are shaped for the blocks of its last call, 32 or 64,
 * and reshaped when a call's differ: once a thread a run, since a run's
 * products are all one or the other. */
static void amx_config(uint32_t qb) {
    static _Thread_local uint32_t shaped;
    if (shaped == qb)
        return;
    _Alignas(64) struct {
        uint8_t palette, start, reserved[14];
        uint16_t colsb[16];
        uint8_t rows[16];
    } cfg;
    memset(&cfg, 0, sizeof cfg);
    cfg.palette = 1;
    cfg.colsb[0] = (uint16_t)qb, cfg.rows[0] = 16;               /* A, even blocks */
    cfg.colsb[1] = 64, cfg.rows[1] = (uint8_t)(qb / 4);          /* B, even blocks */
    cfg.colsb[2] = 64, cfg.rows[2] = 16;                         /* C, even blocks */
    cfg.colsb[3] = 64, cfg.rows[3] = 16;                         /* C, odd blocks */
    cfg.colsb[4] = (uint16_t)qb, cfg.rows[4] = 16;               /* A, odd blocks */
    cfg.colsb[5] = 64, cfg.rows[5] = (uint8_t)(qb / 4);          /* B, odd blocks */
    _tile_loadconfig(&cfg);
    shaped = qb;
}

/* One panel by 16 columns, the blocks in the pipeline above: block b's
 * tiles go to 0 1 and 2 for b even, 4 5 and 3 for b odd, and its sums to
 * buffer b % 4, from which step b + 3 takes them. The steady state is four
 * steps a turn so that every tile and buffer is a constant; nb is a
 * multiple of 4, and a constant where the caller can make it one (the
 * encoder's 32 and 128, and 16 and 64 in the fast mode), so that the
 * scales' offsets m nb are too: with nb a variable the 16 offsets take as
 * many registers, and the c7i.large ran 26.8x against 28.6x (CLIMB.md, as
 * above). QB is the block, 32 or 64, a constant at every call. */
#define AMX_TILES(A, B, C, bl)                                                                 \
    do {                                                                                       \
        _tile_loadd(A, x + (size_t)(bl) * QB, n);                                              \
        _tile_loadd(B, wp + (size_t)(bl) * (16 * QB), 64);                                     \
        _tile_zero(C);                                                                         \
        _tile_dpbssd(C, A, B);                                                                 \
    } while (0)
/* the chains are 16 named variables, not an array: gcc 15 kept an array of
 * them on the stack, a load and a store more a column a block, 15 to 20%
 * slower on a c7i than gcc 13's registers (q8bench in slices) */
#define AMX_CHAIN(m)                                                                           \
    f##m = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512((const void *)(c + 16 * (m)))), \
                           _mm512_set1_ps(db[(size_t)(m) * nb]), f##m)
/* block bl's sums, in buffer k, into the 16 columns' chains */
#define AMX_CHAINS(k, bl)                                                                      \
    do {                                                                                       \
        const int32_t *c = cbuf[k];                                                            \
        const float *db = d + (bl);                                                            \
        AMX_CHAIN(0); AMX_CHAIN(1); AMX_CHAIN(2); AMX_CHAIN(3);                                \
        AMX_CHAIN(4); AMX_CHAIN(5); AMX_CHAIN(6); AMX_CHAIN(7);                                \
        AMX_CHAIN(8); AMX_CHAIN(9); AMX_CHAIN(10); AMX_CHAIN(11);                              \
        AMX_CHAIN(12); AMX_CHAIN(13); AMX_CHAIN(14); AMX_CHAIN(15);                            \
    } while (0)
#define AMX_OUT(m)                                                                             \
    do {                                                                                       \
        float *o = out + (size_t)(m) * os;                                                     \
        __m512 v = _mm512_mul_ps(f##m, sc);                                                    \
        if (bias) v = _mm512_add_ps(v, _mm512_loadu_ps(bias));                                 \
        if (add) { v = _mm512_add_ps(_mm512_loadu_ps(o), v); PK_HELD(v); }                     \
        _mm512_storeu_ps(o, v);                                                                \
    } while (0)

static inline __attribute__((always_inline))
void amx_panel(float *out, size_t os, const int8_t *x, uint32_t n, const int8_t *wp, const float *d,
               uint32_t nb, const float *ws, const float *bias, int add, int32_t cbuf[4][256],
               const uint32_t QB) {
    __m512 f0 = _mm512_setzero_ps(), f1 = f0, f2 = f0, f3 = f0, f4 = f0, f5 = f0, f6 = f0, f7 = f0;
    __m512 f8 = f0, f9 = f0, f10 = f0, f11 = f0, f12 = f0, f13 = f0, f14 = f0, f15 = f0;
    AMX_TILES(0, 1, 2, 0);
    AMX_TILES(4, 5, 3, 1); _tile_stored(2, cbuf[0], 64);
    AMX_TILES(0, 1, 2, 2); _tile_stored(3, cbuf[1], 64);
    AMX_TILES(4, 5, 3, 3); _tile_stored(2, cbuf[2], 64); AMX_CHAINS(0, 0);
    for (uint32_t b = 4; b < nb; b += 4) {
        AMX_TILES(0, 1, 2, b);     _tile_stored(3, cbuf[3], 64); AMX_CHAINS(1, b - 3);
        AMX_TILES(4, 5, 3, b + 1); _tile_stored(2, cbuf[0], 64); AMX_CHAINS(2, b - 2);
        AMX_TILES(0, 1, 2, b + 2); _tile_stored(3, cbuf[1], 64); AMX_CHAINS(3, b - 1);
        AMX_TILES(4, 5, 3, b + 3); _tile_stored(2, cbuf[2], 64); AMX_CHAINS(0, b);
    }
    _tile_stored(3, cbuf[3], 64); AMX_CHAINS(1, nb - 3);
    AMX_CHAINS(2, nb - 2);
    AMX_CHAINS(3, nb - 1);
    const __m512 sc = _mm512_loadu_ps(ws);
    AMX_OUT(0); AMX_OUT(1); AMX_OUT(2); AMX_OUT(3); AMX_OUT(4); AMX_OUT(5); AMX_OUT(6); AMX_OUT(7);
    AMX_OUT(8); AMX_OUT(9); AMX_OUT(10); AMX_OUT(11); AMX_OUT(12); AMX_OUT(13); AMX_OUT(14); AMX_OUT(15);
}
#undef AMX_TILES
#undef AMX_CHAIN
#undef AMX_CHAINS
#undef AMX_OUT

/* The last group, when it is short of 16 columns, goes through AMX as a
 * whole one: its columns copied into buffers 16 wide, the scales past them
 * zero (their chains stay 0, and no convert or FMA meets a denormal), and
 * only its own columns written out. The zmm tile took the 10 columns of a
 * 250-frame chunk near 15% of the product's time; padded, test.wav's
 * chunks ran 30.5x against 29.8x on a c7i.large (CLIMB.md, 2026-10-24, a
 * short group padded to 16). For n up to AMX_SHORT_N, the model's largest;
 * past it the zmm tile takes them. */
#define AMX_SHORT_N 4096

static void k_gemm_q8(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                      uint32_t rows, const pk_act *a, int add) {
    const uint32_t n = a->n, qb = a->qb, nb = n / qb, T = a->T;
    const uint32_t Tamx = n <= AMX_SHORT_N ? T : T & ~15u;      /* the columns AMX takes */
    if ((qb != 32 && qb != 64) || nb % 4 || Tamx == 0) {
        q8_zmm(out, os, w, ws, bias, rows, a, add);
        return;
    }
    amx_config(qb);
    _Alignas(64) int32_t cbuf[4][256];
    static _Thread_local _Alignas(64) int8_t xshort[16 * AMX_SHORT_N];
    static _Thread_local _Alignas(64) float dshort[16 * (AMX_SHORT_N / 32)];
    _Alignas(64) float oshort[16 * 16];
    for (uint32_t t = 0; t < Tamx; t += 16) {
        const uint32_t nt = T - t < 16 ? T - t : 16;
        const int8_t *x = a->q + (size_t)t * n;
        const float *d = a->d + (size_t)t * nb;
        if (nt < 16) {
            memcpy(xshort, x, (size_t)nt * n);
            memcpy(dshort, d, (size_t)nt * nb * sizeof *d);
            memset(dshort + (size_t)nt * nb, 0, (size_t)(16 - nt) * nb * sizeof *d);
            memset(oshort, 0, sizeof oshort);
            x = xshort;
            d = dshort;
        }
        for (uint32_t r = 0; r < rows; r += 16) {
            float *o = out + (size_t)t * os + r;
            const int8_t *wp = w + (size_t)r * n;
            const float *b = bias ? bias + r : NULL;
            float *po = o;
            size_t pos = os;
            if (nt < 16) {
                if (add)
                    for (uint32_t m = 0; m < nt; m++) memcpy(oshort + 16 * m, o + (size_t)m * os, 64);
                po = oshort;
                pos = 16;
            }
            if (qb == 32) {
                if (nb == 32)
                    amx_panel(po, pos, x, n, wp, d, 32, ws + r, b, add, cbuf, 32);
                else if (nb == 128)
                    amx_panel(po, pos, x, n, wp, d, 128, ws + r, b, add, cbuf, 32);
                else
                    amx_panel(po, pos, x, n, wp, d, nb, ws + r, b, add, cbuf, 32);
            } else if (nb == 16)
                amx_panel(po, pos, x, n, wp, d, 16, ws + r, b, add, cbuf, 64);
            else if (nb == 64)
                amx_panel(po, pos, x, n, wp, d, 64, ws + r, b, add, cbuf, 64);
            else
                amx_panel(po, pos, x, n, wp, d, nb, ws + r, b, add, cbuf, 64);
            if (nt < 16)
                for (uint32_t m = 0; m < nt; m++) memcpy(o + (size_t)m * os, oshort + 16 * m, 64);
        }
    }
    if (Tamx < T) {
        const pk_act rest = { a->q + (size_t)Tamx * n, a->d + (size_t)Tamx * nb, n, qb, T - Tamx };
        q8_zmm(out + (size_t)Tamx * os, os, w, ws, bias, rows, &rest, add);
    }
}
#else
static void k_gemm_q8(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                      uint32_t rows, const pk_act *a, int add) {
    q8_zmm(out, os, w, ws, bias, rows, a, add);
}
#endif /* PK_AMX_INT8 */

#else
/* One tile: a whole panel, 16 rows in two vectors, by NC columns (up to
 * three: 6 integer and 6 float accumulators, the two weight vectors and a
 * broadcast in 15 of the 16 ymm registers). Each block's exact integer sums
 * go into the float accumulators by one fused multiply-add, as ref's chain.
 *
 * XOFF: x is the column block's offset copy (row t0 - c0 of it at
 * x + (t0 - c0) n) and wsum the panel's weight sums, two vectors a block.
 * Otherwise x is the activations and cs the tile's columns' sums. */
/* one group of four inputs into the tile: g the group's 64 weight bytes,
 * k the group's first input */
#define PK_Q8_GROUP(g, k)                                                           \
    do {                                                                            \
        __m256i w0 = _mm256_loadu_si256((const __m256i *)(const void *)(g));        \
        __m256i w1 = _mm256_loadu_si256((const __m256i *)(const void *)((g) + 32)); \
        if (!XOFF) {                                                                \
            w0 = _mm256_xor_si256(w0, off);                                         \
            w1 = _mm256_xor_si256(w1, off);                                         \
        }                                                                           \
        for (int c = 0; c < NC; c++) {                                              \
            int32_t v;                                                              \
            memcpy(&v, x[c] + (k), 4);                                              \
            const __m256i xb = _mm256_set1_epi32(v);                                \
            if (XOFF) {                                                             \
                s0[c] = PK_DPBUSD(s0[c], xb, w0);                     \
                s1[c] = PK_DPBUSD(s1[c], xb, w1);                     \
            } else {                                                                \
                s0[c] = PK_DPBUSD(s0[c], w0, xb);                     \
                s1[c] = PK_DPBUSD(s1[c], w1, xb);                     \
            }                                                                       \
        }                                                                           \
    } while (0)

static inline __attribute__((always_inline))
void q8_tile(float *out, size_t os, const int8_t *w, uint32_t n, const float *ws,
             const float *bias, const pk_act *a, uint32_t t0, int add,
             const uint8_t *xo, const __m256i *wsum, const int32_t *cs, const int XOFF,
             const int NC, const uint32_t QB) {
    const uint32_t qb = QB ? QB : a->qb, nb = n / qb;
    const __m256i off = _mm256_set1_epi8((char)0x80);
    __m256 f0[3], f1[3];
    const uint8_t *x[3];
    for (int c = 0; c < NC; c++) {
        f0[c] = f1[c] = _mm256_setzero_ps();
        x[c] = XOFF ? xo + (size_t)c * n : (const uint8_t *)(a->q + (size_t)(t0 + c) * n);
    }
    for (uint32_t b = 0; b < nb; b++) {
        __m256i s0[3], s1[3];
        for (int c = 0; c < NC; c++) s0[c] = s1[c] = _mm256_setzero_si256();
        PK_Q8_BLOCK(QB == 64, w, b);
        for (int c = 0; c < NC; c++) {
            __m256i c0v, c1v;
            if (XOFF) {
                c0v = wsum[2 * b];
                c1v = wsum[2 * b + 1];
            } else {
                c0v = c1v = _mm256_set1_epi32(cs[(size_t)c * nb + b]);
            }
            const __m256 d = _mm256_set1_ps(a->d[(size_t)(t0 + c) * nb + b]);
            f0[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s0[c], c0v)), d, f0[c]);
            f1[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(s1[c], c1v)), d, f1[c]);
        }
    }
    const __m256 sc0 = _mm256_loadu_ps(ws), sc1 = _mm256_loadu_ps(ws + 8);
    for (int c = 0; c < NC; c++) {
        float *o = out + (size_t)(t0 + c) * os;
        __m256 v0 = _mm256_mul_ps(f0[c], sc0), v1 = _mm256_mul_ps(f1[c], sc1);
        if (bias) {
            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bias));
            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bias + 8));
        }
        if (add) {
            v0 = _mm256_add_ps(_mm256_loadu_ps(o), v0);
            v1 = _mm256_add_ps(_mm256_loadu_ps(o + 8), v1);
            PK_HELD(v0);
            PK_HELD(v1);
        }
        _mm256_storeu_ps(o, v0);
        _mm256_storeu_ps(o + 8, v1);
    }
}

/* the tiles of one panel over columns [c0, c1), three at a time */
#define PK_Q8_TILES(QB, XOFF, XO, WSUM, CS)                                         \
    do {                                                                            \
        uint32_t t = c0;                                                            \
        for (; t + 3 <= c1; t += 3)                                                 \
            q8_tile(o, os, wp, n, ws + r, b, a, t, add, XO, WSUM, CS, XOFF, 3, QB);   \
        if (c1 - t == 2)                                                            \
            q8_tile(o, os, wp, n, ws + r, b, a, t, add, XO, WSUM, CS, XOFF, 2, QB);   \
        else if (c1 - t == 1)                                                       \
            q8_tile(o, os, wp, n, ws + r, b, a, t, add, XO, WSUM, CS, XOFF, 1, QB);   \
    } while (0)


/* The offset copy, taken as q8_zmm's is and for its reason: gcc would make
 * 4 calls to __tls_get_addr here in libpiquito.so, and taken once, its
 * shared library's avx2-vnni runs 2.4% faster on one thread and 3.8% on
 * sixteen, level with ./piquito-c (the 9950X, CLIMB.md, 2026-10-27). */
static __attribute__((noinline)) uint8_t *ymm_xoff(void) {
    static _Thread_local _Alignas(64) uint8_t xoff[PK_Q8_BLOCK_BYTES + 3 * 32 * PK_MAX_BLOCKS];
    return xoff;
}

static inline __attribute__((always_inline))
void k_gemm_q8_with(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                    uint32_t rows, const pk_act *a, int add, const uint32_t QB) {
    const uint32_t n = a->n, nb = n / a->qb;
    if (a->T < PK_Q8_XOFF) {
        int32_t cs[PK_Q8_XOFF * PK_MAX_BLOCKS];
        colsums(cs, a);
        const uint32_t c0 = 0, c1 = a->T;
        for (uint32_t r = 0; r < rows; r += 16) {
            const int8_t *wp = w + (size_t)r * n;
            float *o = out + r;
            const float *b = bias ? bias + r : NULL;
            PK_Q8_TILES(QB, 0, NULL, NULL, cs + (size_t)(t - c0) * nb);
        }
        return;
    }
    uint8_t *const xoff = ymm_xoff();
    __m256i wsum[2 * PK_MAX_BLOCKS];
    const __m256i one = _mm256_set1_epi8(1), off = _mm256_set1_epi8((char)0x80);
    uint32_t cb = PK_Q8_BLOCK_BYTES / n;
    cb = cb < 3 ? 3 : cb - cb % 3;
    for (uint32_t c0 = 0; c0 < a->T; c0 += cb) {
        const uint32_t c1 = a->T - c0 < cb ? a->T : c0 + cb;
        const int8_t *src = a->q + (size_t)c0 * n;
        for (size_t i = 0; i < (size_t)(c1 - c0) * n; i += 32)
            _mm256_store_si256((__m256i *)(void *)(xoff + i),
                               _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)(const void *)(src + i)), off));
        for (uint32_t r = 0; r < rows; r += 16) {
            const int8_t *wp = w + (size_t)r * n;
            float *o = out + r;
            const float *b = bias ? bias + r : NULL;
            for (uint32_t blk = 0; blk < nb; blk++) {
                __m256i s0 = _mm256_setzero_si256(), s1 = s0;
                for (uint32_t k = blk * a->qb; k < (blk + 1) * a->qb; k += 4) {
                    const int8_t *g = wp + (size_t)k * 16;
                    s0 = PK_DPBUSD(s0, one, _mm256_loadu_si256((const __m256i *)(const void *)g));
                    s1 = PK_DPBUSD(s1, one, _mm256_loadu_si256((const __m256i *)(const void *)(g + 32)));
                }
                wsum[2 * blk] = _mm256_slli_epi32(s0, 7);
                wsum[2 * blk + 1] = _mm256_slli_epi32(s1, 7);
            }
            PK_Q8_TILES(QB, 1, xoff + (size_t)(t - c0) * n, wsum, NULL);
        }
    }
}

/* the encoder's blocks of 32, and the fast mode's of 64 (PK_Q8_BLOCK) */
static __attribute__((noinline))
void k_gemm_q8_32(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                  uint32_t rows, const pk_act *a, int add) {
    k_gemm_q8_with(out, os, w, ws, bias, rows, a, add, 32);
}

static __attribute__((noinline))
void k_gemm_q8_64(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                  uint32_t rows, const pk_act *a, int add) {
    k_gemm_q8_with(out, os, w, ws, bias, rows, a, add, 64);
}

/* One column, as q8_zmm_one and for its reason: the panel's two halves,
 * four sums each. */
static void q8_ymm_one(float *out, const int8_t *w, const float *ws, const float *bias,
                       uint32_t rows, const pk_act *a, int add) {
    const uint32_t n = a->n, qb = a->qb, nb = n / qb;
    const __m256i off = _mm256_set1_epi8((char)0x80);
    int32_t cs[PK_MAX_BLOCKS];
    colsums(cs, a);
    for (uint32_t r = 0; r < rows; r += 16) {
        const int8_t *g = w + (size_t)r * n;
        __m256 f0 = _mm256_setzero_ps(), f1 = f0;
        for (uint32_t b = 0; b < nb; b++) {
            __m256i s0[4], s1[4];
            for (int j = 0; j < 4; j++) s0[j] = s1[j] = _mm256_setzero_si256();
            for (uint32_t k = b * qb; k < (b + 1) * qb; k += 16)
                for (uint32_t j = 0; j < 4; j++) {
                    const int8_t *gw = g + (size_t)(k + 4 * j) * 16;
                    const __m256i w0 = _mm256_loadu_si256((const __m256i *)(const void *)gw);
                    const __m256i w1 = _mm256_loadu_si256((const __m256i *)(const void *)(gw + 32));
                    const __m256i xb = _mm256_set1_epi32(load32(a->q + k + 4 * j));
                    s0[j] = PK_DPBUSD(s0[j], _mm256_xor_si256(w0, off), xb);
                    s1[j] = PK_DPBUSD(s1[j], _mm256_xor_si256(w1, off), xb);
                }
            const __m256i t0 = _mm256_add_epi32(_mm256_add_epi32(s0[0], s0[1]), _mm256_add_epi32(s0[2], s0[3]));
            const __m256i t1 = _mm256_add_epi32(_mm256_add_epi32(s1[0], s1[1]), _mm256_add_epi32(s1[2], s1[3]));
            const __m256i cv = _mm256_set1_epi32(cs[b]);
            const __m256 d = _mm256_set1_ps(a->d[b]);
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(t0, cv)), d, f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(t1, cv)), d, f1);
        }
        __m256 v0 = _mm256_mul_ps(f0, _mm256_loadu_ps(ws + r)), v1 = _mm256_mul_ps(f1, _mm256_loadu_ps(ws + r + 8));
        if (bias) {
            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bias + r));
            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bias + r + 8));
        }
        if (add) {
            v0 = _mm256_add_ps(_mm256_loadu_ps(out + r), v0);
            v1 = _mm256_add_ps(_mm256_loadu_ps(out + r + 8), v1);
            PK_HELD(v0);
            PK_HELD(v1);
        }
        _mm256_storeu_ps(out + r, v0);
        _mm256_storeu_ps(out + r + 8, v1);
    }
}

static void k_gemm_q8(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                      uint32_t rows, const pk_act *a, int add) {
    if (a->T == 1)
        q8_ymm_one(out, w, ws, bias, rows, a, add);
    else if (a->qb == 32)
        k_gemm_q8_32(out, os, w, ws, bias, rows, a, add);
    else if (a->qb == 64)
        k_gemm_q8_64(out, os, w, ws, bias, rows, a, add);
    else
        k_gemm_q8_with(out, os, w, ws, bias, rows, a, add, 0);
}

#endif /* __AVX512F__ */

#else /* VPMADDUBSW */

/* One column, all 16 rows at once in two halves with two accumulators per half
 * (4 chains total) and sequential 64-byte weight loads. */
static void q8_avx2_one(float *out, const int8_t *w, const float *ws, const float *bias,
                        uint32_t rows, const pk_act *a, int add) {
    const uint32_t n = a->n, qb = a->qb, nb = n / qb;
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t r = 0; r < rows; r += 16) {
        const int8_t *wp = w + (size_t)r * n;
        __m256 f0 = _mm256_setzero_ps(), f1 = f0;
        for (uint32_t b = 0; b < nb; b++) {
            __m256i s0a = _mm256_setzero_si256(), s0b = s0a;
            __m256i s1a = s0a, s1b = s0a;
            for (uint32_t k = b * qb; k < (b + 1) * qb; k += 8) {
                const int8_t *g0 = wp + (size_t)k * 16;
                const int8_t *g1 = g0 + 64;
                const __m256i xb0 = _mm256_set1_epi32(load32(a->q + k));
                const __m256i w00 = _mm256_loadu_si256((const __m256i *)(const void *)g0);
                const __m256i w01 = _mm256_loadu_si256((const __m256i *)(const void *)(g0 + 32));
                s0a = _mm256_add_epi32(s0a, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w00), _mm256_sign_epi8(xb0, w00)), ones));
                s1a = _mm256_add_epi32(s1a, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w01), _mm256_sign_epi8(xb0, w01)), ones));
                const __m256i xb1 = _mm256_set1_epi32(load32(a->q + k + 4));
                const __m256i w10 = _mm256_loadu_si256((const __m256i *)(const void *)g1);
                const __m256i w11 = _mm256_loadu_si256((const __m256i *)(const void *)(g1 + 32));
                s0b = _mm256_add_epi32(s0b, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w10), _mm256_sign_epi8(xb1, w10)), ones));
                s1b = _mm256_add_epi32(s1b, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w11), _mm256_sign_epi8(xb1, w11)), ones));
            }
            const __m256 d = _mm256_set1_ps(a->d[b]);
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(s0a, s0b)), d, f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_add_epi32(s1a, s1b)), d, f1);
        }
        __m256 v0 = _mm256_mul_ps(f0, _mm256_loadu_ps(ws + r));
        __m256 v1 = _mm256_mul_ps(f1, _mm256_loadu_ps(ws + r + 8));
        if (bias) {
            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bias + r));
            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bias + r + 8));
        }
        if (add) {
            v0 = _mm256_add_ps(_mm256_loadu_ps(out + r), v0);
            v1 = _mm256_add_ps(_mm256_loadu_ps(out + r + 8), v1);
            PK_HELD(v0);
            PK_HELD(v1);
        }
        _mm256_storeu_ps(out + r, v0);
        _mm256_storeu_ps(out + r + 8, v1);
    }
}

/* Full panel (all 16 rows in two halves) by NC columns (2..4): broadcasts each
 * column's 4 bytes once for both halves and reads each 64-byte weight group
 * sequentially once. Float chains live on the 32-byte-aligned stack so all 2*NC
 * int32 sums and NC broadcasts stay in YMM registers across the block. */
#define PK_Q8_FGROUP(g, k)                                                                   \
    do {                                                                                     \
        __m256i xb[4];                                                                       \
        for (int c = 0; c < NC; c++) xb[c] = _mm256_set1_epi32(load32(x[c] + (k)));          \
        const __m256i w0 = _mm256_loadu_si256((const __m256i *)(const void *)(g));           \
        const __m256i a0 = _mm256_abs_epi8(w0);                                              \
        for (int c = 0; c < NC; c++) {                                                       \
            const __m256i p = _mm256_maddubs_epi16(a0, _mm256_sign_epi8(xb[c], w0));         \
            s0[c] = _mm256_add_epi32(s0[c], _mm256_madd_epi16(p, ones));                     \
            __asm__("" : "+x"(s0[c]));                                                       \
        }                                                                                    \
        const __m256i w1 = _mm256_loadu_si256((const __m256i *)(const void *)((g) + 32));    \
        const __m256i a1 = _mm256_abs_epi8(w1);                                              \
        for (int c = 0; c < NC; c++) {                                                       \
            const __m256i p = _mm256_maddubs_epi16(a1, _mm256_sign_epi8(xb[c], w1));         \
            s1[c] = _mm256_add_epi32(s1[c], _mm256_madd_epi16(p, ones));                     \
            __asm__("" : "+x"(s1[c]));                                                       \
        }                                                                                    \
    } while (0)

#define PK_Q8_FBLOCK32(g, k)               \
    do {                                   \
        PK_Q8_FGROUP((g), (k));            \
        PK_Q8_FGROUP((g) + 64, (k) + 4);   \
        PK_Q8_FGROUP((g) + 128, (k) + 8);  \
        PK_Q8_FGROUP((g) + 192, (k) + 12); \
        PK_Q8_FGROUP((g) + 256, (k) + 16); \
        PK_Q8_FGROUP((g) + 320, (k) + 20); \
        PK_Q8_FGROUP((g) + 384, (k) + 24); \
        PK_Q8_FGROUP((g) + 448, (k) + 28); \
    } while (0)

static inline __attribute__((always_inline))
void q8_tile_full(float *out, size_t os, const int8_t *w, uint32_t n, const float *ws,
                  const float *bias, const pk_act *a, uint32_t t0, int add, const int NC,
                  const uint32_t QB) {
    const uint32_t qb = QB ? QB : a->qb, nb = n / qb;
    _Alignas(32) float fb0[4 * 8], fb1[4 * 8];
    for (int c = 0; c < NC; c++) {
        _mm256_store_ps(fb0 + c * 8, _mm256_setzero_ps());
        _mm256_store_ps(fb1 + c * 8, _mm256_setzero_ps());
    }
    const int8_t *x[4];
    for (int c = 0; c < NC; c++) x[c] = a->q + (size_t)(t0 + c) * n;
    const __m256i ones = _mm256_set1_epi16(1);
    for (uint32_t b = 0; b < nb; b++) {
        __m256i s0[4], s1[4];
        for (int c = 0; c < NC; c++) s0[c] = s1[c] = _mm256_setzero_si256();
        if (qb == 32) {
            PK_Q8_FBLOCK32(w + (size_t)b * 32 * 16, b * 32);
        } else if (QB == 64 && qb == 64) {
            PK_Q8_FBLOCK32(w + (size_t)b * 64 * 16, b * 64);
            PK_Q8_FBLOCK32(w + (size_t)b * 64 * 16 + 32 * 16, b * 64 + 32);
        } else {
            for (uint32_t k = b * qb; k < (b + 1) * qb; k += 4)
                PK_Q8_FGROUP(w + (size_t)k * 16, k);
        }
        for (int c = 0; c < NC; c++) {
            const __m256 d = _mm256_set1_ps(a->d[(size_t)(t0 + c) * nb + b]);
            _mm256_store_ps(fb0 + c * 8,
                            _mm256_fmadd_ps(_mm256_cvtepi32_ps(s0[c]), d, _mm256_load_ps(fb0 + c * 8)));
            _mm256_store_ps(fb1 + c * 8,
                            _mm256_fmadd_ps(_mm256_cvtepi32_ps(s1[c]), d, _mm256_load_ps(fb1 + c * 8)));
        }
    }
    const __m256 sc0 = _mm256_loadu_ps(ws), sc1 = _mm256_loadu_ps(ws + 8);
    for (int c = 0; c < NC; c++) {
        float *o = out + (size_t)(t0 + c) * os;
        __m256 v0 = _mm256_mul_ps(_mm256_load_ps(fb0 + c * 8), sc0);
        __m256 v1 = _mm256_mul_ps(_mm256_load_ps(fb1 + c * 8), sc1);
        if (bias) {
            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bias));
            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bias + 8));
        }
        if (add) {
            v0 = _mm256_add_ps(_mm256_loadu_ps(o), v0);
            v1 = _mm256_add_ps(_mm256_loadu_ps(o + 8), v1);
            PK_HELD(v0);
            PK_HELD(v1);
        }
        _mm256_storeu_ps(o, v0);
        _mm256_storeu_ps(o + 8, v1);
    }
}

#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
#endif

/* Full panel (16 rows in two halves) by 4 columns, block loop in assembly so
 * all 16 ymm registers stay live without spills under both gcc and clang:
 *   ymm0-3    half 0's int32 sums (cols 0-3)
 *   ymm4-7    half 1's int32 sums (cols 0-3)
 *   ymm8      16x int16(1)
 *   ymm9-12   four column broadcasts, reused across both halves
 *   ymm13     weight vector (32 bytes)
 *   ymm14     |w| (or block scale during finish)
 *   ymm15     signed product / float accumulator reload */
#define Q8A_STEP(X, S)                               \
    "vpsignb %%ymm13, %%ymm" X ", %%ymm15\n\t"       \
    "vpmaddubsw %%ymm15, %%ymm14, %%ymm15\n\t"       \
    "vpmaddwd %%ymm8, %%ymm15, %%ymm15\n\t"          \
    "vpaddd %%ymm15, %%ymm" S ", %%ymm" S "\n\t"

#define Q8A_GROUP(W0, W1, X)                         \
    "vpbroadcastd " X "(%[x0]), %%ymm9\n\t"          \
    "vpbroadcastd " X "(%[x1]), %%ymm10\n\t"         \
    "vpbroadcastd " X "(%[x2]), %%ymm11\n\t"         \
    "vpbroadcastd " X "(%[x3]), %%ymm12\n\t"         \
    "vmovdqu " W0 "(%[w]), %%ymm13\n\t"              \
    "vpabsb %%ymm13, %%ymm14\n\t"                    \
    Q8A_STEP("9", "0") Q8A_STEP("10", "1")           \
    Q8A_STEP("11", "2") Q8A_STEP("12", "3")          \
    "vmovdqu " W1 "(%[w]), %%ymm13\n\t"              \
    "vpabsb %%ymm13, %%ymm14\n\t"                    \
    Q8A_STEP("9", "4") Q8A_STEP("10", "5")           \
    Q8A_STEP("11", "6") Q8A_STEP("12", "7")

#define Q8A_FIN(D, S0, S1, O0, O1)                   \
    "vbroadcastss " D ", %%ymm14\n\t"                \
    "vcvtdq2ps %%ymm" S0 ", %%ymm" S0 "\n\t"         \
    "vcvtdq2ps %%ymm" S1 ", %%ymm" S1 "\n\t"         \
    "vfmadd213ps " O0 "(%[i]), %%ymm14, %%ymm" S0 "\n\t" \
    "vmovaps %%ymm" S0 ", " O0 "(%[i])\n\t"          \
    "vfmadd213ps " O1 "(%[i]), %%ymm14, %%ymm" S1 "\n\t" \
    "vmovaps %%ymm" S1 ", " O1 "(%[i])\n\t"

static inline __attribute__((always_inline))
void q8a_full4(float *fb, const int8_t *w, const int8_t *x0, size_t n, const float *d,
               size_t ds, size_t nb, size_t h) {
    const int8_t *x1 = x0 + n, *x2 = x0 + 2 * n, *x3 = x0 + 3 * n;
    static const _Alignas(32) int16_t ones_v[16] = {
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
    };
    const int16_t *ones_p = ones_v;
    size_t i;
    __asm__ volatile(
        "vmovdqa (%[ones]), %%ymm8\n\t"
        "vxorps %%xmm15, %%xmm15, %%xmm15\n\t"
        "mov %[fb], %[i]\n\t"
        "vmovaps %%ymm15, 0(%[i])\n\t"   "vmovaps %%ymm15, 32(%[i])\n\t"
        "vmovaps %%ymm15, 64(%[i])\n\t"  "vmovaps %%ymm15, 96(%[i])\n\t"
        "vmovaps %%ymm15, 128(%[i])\n\t" "vmovaps %%ymm15, 160(%[i])\n\t"
        "vmovaps %%ymm15, 192(%[i])\n\t" "vmovaps %%ymm15, 224(%[i])\n\t"
        ".p2align 5\n"
        "1:\n\t"
        "vpxor %%xmm0, %%xmm0, %%xmm0\n\t" "vpxor %%xmm1, %%xmm1, %%xmm1\n\t"
        "vpxor %%xmm2, %%xmm2, %%xmm2\n\t" "vpxor %%xmm3, %%xmm3, %%xmm3\n\t"
        "vpxor %%xmm4, %%xmm4, %%xmm4\n\t" "vpxor %%xmm5, %%xmm5, %%xmm5\n\t"
        "vpxor %%xmm6, %%xmm6, %%xmm6\n\t" "vpxor %%xmm7, %%xmm7, %%xmm7\n\t"
        "mov %[h], %[i]\n"
        "2:\n\t"
        Q8A_GROUP("0", "32", "0")     Q8A_GROUP("64", "96", "4")
        Q8A_GROUP("128", "160", "8")  Q8A_GROUP("192", "224", "12")
        Q8A_GROUP("256", "288", "16") Q8A_GROUP("320", "352", "20")
        Q8A_GROUP("384", "416", "24") Q8A_GROUP("448", "480", "28")
        "add $512, %[w]\n\t"
        "add $32, %[x0]\n\t"
        "add $32, %[x1]\n\t"
        "add $32, %[x2]\n\t"
        "add $32, %[x3]\n\t"
        "dec %[i]\n\t"
        "jnz 2b\n\t"
        "mov %[fb], %[i]\n\t"
        Q8A_FIN("(%[d])", "0", "4", "0", "128")
        Q8A_FIN("(%[d],%[ds])", "1", "5", "32", "160")
        Q8A_FIN("(%[d],%[ds],2)", "2", "6", "64", "192")
        "lea (%[d],%[ds],2), %[d]\n\t"
        "vbroadcastss (%[d],%[ds]), %%ymm14\n\t"
        "vcvtdq2ps %%ymm3, %%ymm3\n\t"
        "vcvtdq2ps %%ymm7, %%ymm7\n\t"
        "vfmadd213ps 96(%[i]), %%ymm14, %%ymm3\n\t"
        "vmovaps %%ymm3, 96(%[i])\n\t"
        "vfmadd213ps 224(%[i]), %%ymm14, %%ymm7\n\t"
        "vmovaps %%ymm7, 224(%[i])\n\t"
        "sub %[ds], %[d]\n\t"
        "sub %[ds], %[d]\n\t"
        "add $4, %[d]\n\t"
        "dec %[nb]\n\t"
        "jnz 1b\n\t"
        : [w] "+r"(w), [x0] "+r"(x0), [x1] "+r"(x1), [x2] "+r"(x2), [x3] "+r"(x3),
          [d] "+r"(d), [nb] "+r"(nb), [i] "=&r"(i)
        : [ds] "r"(ds), [h] "m"(h), [fb] "m"(fb), [ones] "r"(ones_p)
        : "cc", "memory", "ymm0", "ymm1", "ymm2", "ymm3", "ymm4", "ymm5", "ymm6", "ymm7",
          "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13", "ymm14", "ymm15");
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif

static inline __attribute__((always_inline))
void q8_tile_full4_asm(float *out, size_t os, const int8_t *w, uint32_t n, const float *ws,
                       const float *bias, const pk_act *a, uint32_t t0, int add, uint32_t qb) {
    const uint32_t nb = n / qb;
    _Alignas(32) float fb[8 * 8];
    q8a_full4(fb, w, a->q + (size_t)t0 * n, n, a->d + (size_t)t0 * nb,
              (size_t)nb * sizeof(float), nb, qb / 32);
    const __m256 sc0 = _mm256_loadu_ps(ws), sc1 = _mm256_loadu_ps(ws + 8);
    for (int c = 0; c < 4; c++) {
        float *o = out + (size_t)(t0 + c) * os;
        __m256 v0 = _mm256_mul_ps(_mm256_load_ps(fb + c * 8), sc0);
        __m256 v1 = _mm256_mul_ps(_mm256_load_ps(fb + (4 + c) * 8), sc1);
        if (bias) {
            v0 = _mm256_add_ps(v0, _mm256_loadu_ps(bias));
            v1 = _mm256_add_ps(v1, _mm256_loadu_ps(bias + 8));
        }
        if (add) {
            v0 = _mm256_add_ps(_mm256_loadu_ps(o), v0);
            v1 = _mm256_add_ps(_mm256_loadu_ps(o + 8), v1);
            PK_HELD(v0);
            PK_HELD(v1);
        }
        _mm256_storeu_ps(o, v0);
        _mm256_storeu_ps(o + 8, v1);
    }
}

/* Column blocks; in each, panel by panel, full-panel 16x4 assembly tiles for
 * blocks of 32/64 and C tiles for remainders and other block sizes. */
static inline __attribute__((always_inline))
void k_gemm_q8_with(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                    uint32_t rows, const pk_act *a, int add, const uint32_t QB) {
    const uint32_t n = a->n;
    const uint32_t qb = QB ? QB : a->qb;
    uint32_t cb = PK_Q8_BLOCK_BYTES / n;
    cb = cb < 4 ? 4 : cb & ~3u;
    for (uint32_t c0 = 0; c0 < a->T; c0 += cb) {
        const uint32_t c1 = a->T - c0 < cb ? a->T : c0 + cb;
        for (uint32_t r = 0; r < rows; r += 16) {
            const int8_t *wp = w + (size_t)r * n;
            float *o = out + r;
            const float *b = bias ? bias + r : NULL;
            uint32_t t = c0;
            if (QB == 32 || QB == 64) {
                for (; t + 4 <= c1; t += 4)
                    q8_tile_full4_asm(o, os, wp, n, ws + r, b, a, t, add, qb);
            } else {
                for (; t + 3 <= c1; t += 3)
                    q8_tile_full(o, os, wp, n, ws + r, b, a, t, add, 3, QB);
            }
            switch (c1 - t) {
            case 3: q8_tile_full(o, os, wp, n, ws + r, b, a, t, add, 3, QB); break;
            case 2: q8_tile_full(o, os, wp, n, ws + r, b, a, t, add, 2, QB); break;
            case 1:
                if (qb % 8 == 0) {
                    const pk_act one = { a->q + (size_t)t * n, a->d + (size_t)t * (n / qb), n, qb, 1 };
                    q8_avx2_one(o + (size_t)t * os, wp, ws + r, b, 16, &one, add);
                } else {
                    q8_tile_full(o, os, wp, n, ws + r, b, a, t, add, 1, QB);
                }
                break;
            default: break;
            }
        }
    }
}

/* the encoder's blocks of 32, and the fast mode's of 64 (PK_Q8_BLOCK) */
static __attribute__((noinline))
void k_gemm_q8_32(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                  uint32_t rows, const pk_act *a, int add) {
    k_gemm_q8_with(out, os, w, ws, bias, rows, a, add, 32);
}

static __attribute__((noinline))
void k_gemm_q8_64(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                  uint32_t rows, const pk_act *a, int add) {
    k_gemm_q8_with(out, os, w, ws, bias, rows, a, add, 64);
}

static void k_gemm_q8(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                      uint32_t rows, const pk_act *a, int add) {
    if (a->T == 1 && a->qb % 8 == 0)
        q8_avx2_one(out, w, ws, bias, rows, a, add);
    else if (a->qb == 32)
        k_gemm_q8_32(out, os, w, ws, bias, rows, a, add);
    else if (a->qb == 64)
        k_gemm_q8_64(out, os, w, ws, bias, rows, a, add);
    else
        k_gemm_q8_with(out, os, w, ws, bias, rows, a, add, 0);
}

#endif

/* ------------------------------------------------------ float products --- */

/* MR vectors of 8 rows by NC columns, accumulated in registers. Vector m is
 * lanes 8(m%2) .. 8(m%2)+7 of panel m/2, so a tile of 16 rows is one panel,
 * read as one stream. vadito's kernel, with its bias optional. */
static inline __attribute__((always_inline))
void f32_tile(float *out, size_t os, const float *w, uint32_t ld, uint32_t n,
              const float *x, size_t xs, const float *bias, size_t bs, int relu,
              const int MR, const int NC) {
    __m256 acc[8][4];
    for (int c = 0; c < NC; c++)
        for (int m = 0; m < MR; m++) acc[m][c] = _mm256_setzero_ps();
    for (uint32_t k = 0; k < n; k++) {
        __m256 wv[8];
        for (int m = 0; m < MR; m++)
            wv[m] = _mm256_loadu_ps(w + (size_t)(m / 2) * ld * 16 + 16 * (size_t)k + 8 * (m % 2));
        for (int c = 0; c < NC; c++) {
            __m256 xv = _mm256_broadcast_ss(x + c * xs + k);
            for (int m = 0; m < MR; m++) acc[m][c] = _mm256_fmadd_ps(wv[m], xv, acc[m][c]);
        }
    }
    /* the bias, then ref's v > 0 ? v : 0: VMAXPS gives its second operand,
     * 0, for a NaN and for -0 */
    const __m256 zero = _mm256_setzero_ps();
    for (int c = 0; c < NC; c++)
        for (int m = 0; m < MR; m++) {
            __m256 v = _mm256_add_ps(acc[m][c], bias ? _mm256_loadu_ps(bias + c * bs + 8 * m) : zero);
            _mm256_storeu_ps(out + c * os + 8 * m, relu ? _mm256_max_ps(v, zero) : v);
        }
}

#ifdef __AVX512F__
/* MP panels of 16 rows, one zmm a panel a k, by NC columns: two by eight,
 * 16 chains in the 32 registers, where the ymm tile below is one by four.
 * Two by four and one by eight, 8 chains as the ymm tile has, ran the
 * c7i.large's attention stage in 280-284 ms against 237-259 (CLIMB.md). */
static inline __attribute__((always_inline))
void f32_tile_z(float *out, size_t os, const float *w, uint32_t ld, uint32_t n,
                const float *x, size_t xs, const float *bias, size_t bs, int relu,
                const int MP, const int NC) {
    __m512 acc[2][8];
    for (int c = 0; c < NC; c++)
        for (int m = 0; m < MP; m++) acc[m][c] = _mm512_setzero_ps();
    for (uint32_t k = 0; k < n; k++) {
        __m512 wv[2];
        for (int m = 0; m < MP; m++)
            wv[m] = _mm512_loadu_ps(w + (size_t)m * ld * 16 + 16 * (size_t)k);
        for (int c = 0; c < NC; c++) {
            __m512 xv = _mm512_set1_ps(x[c * xs + k]);
            for (int m = 0; m < MP; m++) acc[m][c] = _mm512_fmadd_ps(wv[m], xv, acc[m][c]);
        }
    }
    const __m512 zero = _mm512_setzero_ps();
    for (int c = 0; c < NC; c++)
        for (int m = 0; m < MP; m++) {
            __m512 v = _mm512_add_ps(acc[m][c], bias ? _mm512_loadu_ps(bias + c * bs + 16 * m) : zero);
            _mm512_storeu_ps(out + c * os + 16 * m, relu ? _mm512_max_ps(v, zero) : v);
        }
}

#define F32Z_COLS(MP)                                                                         \
    for (uint32_t t = 0; t < T; t += 8) {                                              \
        float *o = out + t * os + r;                                                           \
        const float *xt = x + t * xs, *bt = bias ? bias + t * bs + r : NULL;                   \
        switch (T - t < 8 ? T - t : 8) {                                       \
        case 8: f32_tile_z(o, os, wp, ld, n, xt, xs, bt, bs, relu, MP, 8); break;              \
        case 7: f32_tile_z(o, os, wp, ld, n, xt, xs, bt, bs, relu, MP, 7); break;              \
        case 6: f32_tile_z(o, os, wp, ld, n, xt, xs, bt, bs, relu, MP, 6); break;              \
        case 5: f32_tile_z(o, os, wp, ld, n, xt, xs, bt, bs, relu, MP, 5); break;              \
        case 4: f32_tile_z(o, os, wp, ld, n, xt, xs, bt, bs, relu, MP, 4); break;              \
        case 3: f32_tile_z(o, os, wp, ld, n, xt, xs, bt, bs, relu, MP, 3); break;              \
        case 2: f32_tile_z(o, os, wp, ld, n, xt, xs, bt, bs, relu, MP, 2); break;              \
        default: f32_tile_z(o, os, wp, ld, n, xt, xs, bt, bs, relu, MP, 1); break;             \
        }                                                                                      \
    }
#endif

static void k_gemm_f32(float *out, size_t os, const float *w, uint32_t ld, uint32_t rows, uint32_t n,
                       const float *x, size_t xs, uint32_t T,
                       const float *bias, size_t bs, int relu) {
    if (T == 1 && rows % 64 == 0) {
        for (uint32_t r = 0; r < rows; r += 64)
            f32_tile(out + r, os, w + (size_t)r * ld, ld, n, x, xs, bias ? bias + r : NULL, bs,
                     relu, 8, 1);
        return;
    }
#ifdef __AVX512F__
    {
        uint32_t r = 0;
        for (; r + 32 <= rows; r += 32) {
            const float *wp = w + (size_t)r * ld;
            F32Z_COLS(2)
        }
        for (; r < rows; r += 16) {
            const float *wp = w + (size_t)r * ld;
            F32Z_COLS(1)
        }
        return;
    }
#endif
    for (uint32_t r = 0; r < rows; r += 16) {
        const float *wp = w + (size_t)r * ld;
        for (uint32_t t = 0; t < T; t += 4) {
            float *o = out + t * os + r;
            const float *xt = x + t * xs, *bt = bias ? bias + t * bs + r : NULL;
            switch (T - t < 4 ? T - t : 4) {
            case 4: f32_tile(o, os, wp, ld, n, xt, xs, bt, bs, relu, 2, 4); break;
            case 3: f32_tile(o, os, wp, ld, n, xt, xs, bt, bs, relu, 2, 3); break;
            case 2: f32_tile(o, os, wp, ld, n, xt, xs, bt, bs, relu, 2, 2); break;
            default: f32_tile(o, os, wp, ld, n, xt, xs, bt, bs, relu, 2, 1); break;
            }
        }
    }
}

/* ------------------------------------------------- reductions and rows --- */

static void k_layernorm(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                        const float *w, const float *b, float eps) {
#ifdef __AVX512F__
    if (n % 16 == 0) {
        for (uint32_t t = 0; t < T; t++) {
            const float *v = x + t * xs;
            float *o = out + t * os;
            __m512 a = _mm512_setzero_ps();
            for (uint32_t i = 0; i < n; i += 16) a = _mm512_add_ps(a, _mm512_loadu_ps(v + i));
            float mean = lanes_sum(z_lo(a), z_hi(a)) / (float)n;
            __m512 mv = _mm512_set1_ps(mean);
            a = _mm512_setzero_ps();
            for (uint32_t i = 0; i < n; i += 16) {
                __m512 c = _mm512_sub_ps(_mm512_loadu_ps(v + i), mv);
                a = _mm512_add_ps(a, _mm512_mul_ps(c, c));
            }
            float var = lanes_sum(z_lo(a), z_hi(a)) / (float)n;
            __m512 rv = _mm512_set1_ps(1.0f / sqrtf(var + eps));
            for (uint32_t i = 0; i < n; i += 16) {
                __m512 y = _mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v + i), mv), rv),
                                         _mm512_loadu_ps(w + i));
                _mm512_storeu_ps(o + i, _mm512_add_ps(y, _mm512_loadu_ps(b + i)));
            }
        }
        return;
    }
#endif
    for (uint32_t t = 0; t < T; t++) {
        const float *v = x + t * xs;
        float *o = out + t * os;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        for (uint32_t i = 0; i < n; i += 16) {
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(v + i));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(v + i + 8));
        }
        float mean = lanes_sum(a0, a1) / (float)n;
        __m256 mv = _mm256_set1_ps(mean);
        a0 = a1 = _mm256_setzero_ps();
        for (uint32_t i = 0; i < n; i += 16) {
            __m256 c0 = _mm256_sub_ps(_mm256_loadu_ps(v + i), mv);
            __m256 c1 = _mm256_sub_ps(_mm256_loadu_ps(v + i + 8), mv);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(c0, c0));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(c1, c1));
        }
        float var = lanes_sum(a0, a1) / (float)n;
        __m256 rv = _mm256_set1_ps(1.0f / sqrtf(var + eps));
        for (uint32_t i = 0; i < n; i += 8) {
            __m256 y = _mm256_mul_ps(_mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + i), mv), rv),
                                     _mm256_loadu_ps(w + i));
            _mm256_storeu_ps(o + i, _mm256_add_ps(y, _mm256_loadu_ps(b + i)));
        }
    }
}

static void k_rmsnorm(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                      const float *w, float eps) {
#ifdef __AVX512F__
    for (uint32_t t = 0; t < T; t++) {
        const float *v = x + t * xs;
        float *o = out + t * os;
        __m512 a = _mm512_setzero_ps();
        for (uint32_t i = 0; i < n; i += 16) {
            __m512 c = _mm512_loadu_ps(v + i);
            a = _mm512_add_ps(a, _mm512_mul_ps(c, c));
        }
        float ms = lanes_sum(z_lo(a), z_hi(a)) / (float)n;
        __m512 rv = _mm512_set1_ps(1.0f / sqrtf(ms + eps));
        for (uint32_t i = 0; i < n; i += 16)
            _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(v + i), rv),
                                                  _mm512_loadu_ps(w + i)));
    }
    return;
#endif
    for (uint32_t t = 0; t < T; t++) {
        const float *v = x + t * xs;
        float *o = out + t * os;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        for (uint32_t i = 0; i < n; i += 16) {
            __m256 c0 = _mm256_loadu_ps(v + i), c1 = _mm256_loadu_ps(v + i + 8);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(c0, c0));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(c1, c1));
        }
        float ms = lanes_sum(a0, a1) / (float)n;
        __m256 rv = _mm256_set1_ps(1.0f / sqrtf(ms + eps));
        for (uint32_t i = 0; i < n; i += 16) {
            _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(v + i), rv),
                                                  _mm256_loadu_ps(w + i)));
            _mm256_storeu_ps(o + i + 8, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(v + i + 8), rv),
                                                      _mm256_loadu_ps(w + i + 8)));
        }
    }
}

static void k_softmax(float *x, uint32_t n, float scale) {
    const __m256 sv = _mm256_set1_ps(scale);
    __m256 mv = _mm256_set1_ps(-INFINITY);
    uint32_t i = 0;
#ifdef __AVX512F__
    /* in zmm: lane for lane what the ymm loops below do, the sums' lane l
     * element i % 16 == l's, as the ymm pair's is (CLIMB.md, the softmax in
     * zmm) */
    {
        const __m512 zs = _mm512_set1_ps(scale);
        __m512 zm = _mm512_set1_ps(-INFINITY);
        for (; i + 16 <= n; i += 16) {
            __m512 y = _mm512_mul_ps(_mm512_loadu_ps(x + i), zs);
            _mm512_storeu_ps(x + i, y);
            zm = _mm512_max_ps(y, zm);
        }
        mv = _mm256_max_ps(z_lo(zm), z_hi(zm));
    }
#endif
    for (; i + 8 <= n; i += 8) {
        __m256 y = _mm256_mul_ps(_mm256_loadu_ps(x + i), sv);
        _mm256_storeu_ps(x + i, y);
        mv = _mm256_max_ps(y, mv);
    }
    float m = hmax(mv);
    for (; i < n; i++) {
        x[i] = x[i] * scale;
        m = fmaxf(m, x[i]);
    }
    /* lane i % 16 takes element i: vector j of two holds lanes 8j .. 8j+7 */
    const __m256 mm = _mm256_set1_ps(m);
    __m256 a[2] = { _mm256_setzero_ps(), _mm256_setzero_ps() };
    i = 0;
#ifdef __AVX512F__
    {
        const __m512 zmm_ = _mm512_set1_ps(m);
        __m512 za = _mm512_setzero_ps();
        for (; i + 16 <= n; i += 16) {
            __m512 e = z_exp(_mm512_sub_ps(_mm512_loadu_ps(x + i), zmm_));
            _mm512_storeu_ps(x + i, e);
            za = _mm512_add_ps(za, e);
        }
        a[0] = z_lo(za);
        a[1] = z_hi(za);
    }
#endif
    for (; i + 8 <= n; i += 8) {
        __m256 e = v_exp(_mm256_sub_ps(_mm256_loadu_ps(x + i), mm));
        _mm256_storeu_ps(x + i, e);
        a[(i / 8) % 2] = _mm256_add_ps(a[(i / 8) % 2], e);
    }
    float tail[16];
    _mm256_storeu_ps(tail, a[0]);
    _mm256_storeu_ps(tail + 8, a[1]);
    for (; i < n; i++) {
        x[i] = pk_expf(x[i] - m);
        tail[i % 16] += x[i];
    }
    float inv = 1.0f / lanes_sum(_mm256_loadu_ps(tail), _mm256_loadu_ps(tail + 8));
    const __m256 iv = _mm256_set1_ps(inv);
    i = 0;
#ifdef __AVX512F__
    {
        const __m512 zi = _mm512_set1_ps(inv);
        for (; i + 16 <= n; i += 16) _mm512_storeu_ps(x + i, _mm512_mul_ps(_mm512_loadu_ps(x + i), zi));
    }
#endif
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), iv));
    for (; i < n; i++) x[i] = x[i] * inv;
}

static void k_silu(float *x, size_t n) {
    size_t i = 0;
#ifdef __AVX512F__
    for (; i + 16 <= n; i += 16) _mm512_storeu_ps(x + i, z_silu(_mm512_loadu_ps(x + i)));
#endif
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, v_silu(_mm256_loadu_ps(x + i)));
    for (; i < n; i++) x[i] = x[i] * pk_sigmoidf(x[i]);
}

static void k_gelu(float *x, size_t n) {
    size_t i = 0;
#ifdef __AVX512F__
    for (; i + 16 <= n; i += 16) _mm512_storeu_ps(x + i, z_gelu(_mm512_loadu_ps(x + i)));
#endif
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, v_gelu(_mm256_loadu_ps(x + i)));
    for (; i < n; i++) x[i] = x[i] * 0.5f * (1.0f + pk_erff(x[i] * PK_SQRT1_2F));
}

static void k_glu(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n) {
    for (uint32_t t = 0; t < T; t++) {
        const float *a = x + t * xs;
        float *o = out + t * os;
        uint32_t i = 0;
#ifdef __AVX512F__
        for (; i + 16 <= n; i += 16)
            _mm512_storeu_ps(o + i, _mm512_mul_ps(_mm512_loadu_ps(a + i), z_sigmoid(_mm512_loadu_ps(a + n + i))));
#endif
        for (; i < n; i += 8)
            _mm256_storeu_ps(o + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), v_sigmoid(_mm256_loadu_ps(a + n + i))));
    }
}

/* The convolution module's depthwise convolution 64 channels and 64 frames
 * at a time and, in that, eight channels by eight frames at once: eight
 * chains of FMAs in flight, where a frame at a time was two. The taps are
 * turned tap-major on the stack first. The frames whose taps would read
 * past either end are taken one at a time, those taps skipped, as ref. */
#define PK_DW_KMAX 63          /* the model file's bound (core/model.c) */
#define DW_TB 64

static __m256 dw_one(const float *x, size_t xs, uint32_t T, const float *wg, uint32_t K,
                     uint32_t t) {
    __m256 acc = _mm256_setzero_ps();
    for (uint32_t j = 0; j < K; j++) {
        int64_t s = (int64_t)t + j - K / 2;
        if (s >= 0 && s < T)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wg + 8 * j), _mm256_loadu_ps(x + (size_t)s * xs), acc);
    }
    return acc;
}

static void k_dwconv(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t C,
                     const float *w, const float *b, uint32_t K) {
    const uint32_t h = K / 2, end = T > h ? T - h : 0;     /* [h, end): every tap inside */
    float wt[64 * PK_DW_KMAX];
    for (uint32_t c0 = 0; c0 < C; c0 += 64) {
        const uint32_t cn = C - c0 < 64 ? C - c0 : 64;
        for (uint32_t c = 0; c < cn; c++)
            for (uint32_t j = 0; j < K; j++)
                wt[(c / 8) * K * 8 + j * 8 + c % 8] = w[(size_t)(c0 + c) * K + j];
        for (uint32_t t0 = 0; t0 < T; t0 += DW_TB) {
            const uint32_t t1 = T - t0 < DW_TB ? T : t0 + DW_TB;
            const uint32_t lo = t0 > h ? t0 : h, hi = t1 < end ? t1 : end;
            for (uint32_t c = 0; c < cn; c += 8) {
                const float *wg = wt + (size_t)(c / 8) * K * 8, *xc = x + c0 + c;
                const __m256 bv = _mm256_loadu_ps(b + c0 + c);
                float *oc = out + c0 + c;
                uint32_t t = t0;
                if (hi >= lo + 8) {
                    for (; t < lo; t++)
                        _mm256_storeu_ps(oc + (size_t)t * os,
                                         v_silu(_mm256_add_ps(dw_one(xc, xs, T, wg, K, t), bv)));
                    /* the last eight overlap the eight before when hi - lo is not a multiple */
                    for (; t < hi; t += 8) {
                        const uint32_t g = t + 8 <= hi ? t : hi - 8;
                        __m256 acc[8];
                        for (int q = 0; q < 8; q++)
                            acc[q] = _mm256_setzero_ps();
                        for (uint32_t j = 0; j < K; j++) {
                            const __m256 wj = _mm256_loadu_ps(wg + 8 * j);
                            const float *p = xc + (size_t)(g + j - h) * xs;
                            for (int q = 0; q < 8; q++)
                                acc[q] = _mm256_fmadd_ps(wj, _mm256_loadu_ps(p + (size_t)q * xs), acc[q]);
                        }
                        for (int q = 0; q < 8; q++)
                            _mm256_storeu_ps(oc + (size_t)(g + q) * os, v_silu(_mm256_add_ps(acc[q], bv)));
                    }
                    t = hi;
                }
                for (; t < t1; t++)
                    _mm256_storeu_ps(oc + (size_t)t * os,
                                     v_silu(_mm256_add_ps(dw_one(xc, xs, T, wg, K, t), bv)));
            }
        }
    }
}

/* The subsampling's 3x3 convolutions a row of output at a time and, in it,
 * eight channels by eight columns at once: eight chains of FMAs in flight,
 * where a column at a time was one, and the whole block a channel group at
 * a time read every row of a 2 MB input once a group. A row's three input
 * rows stay in L2. Each column's taps are ref's, in ref's order: the rows
 * outside the image are left out of every column, and the columns a tap
 * would read past an edge (the first, and the last of an odd width) are
 * taken one at a time. The weights are put tap-major first, CONV_CW
 * channels at a time, a group's nine taps one run. */
#define CONV_CW 256

typedef struct {
    const float *row[3];     /* the input rows inside the image, column 0 */
    int di[3], n;            /* each one's tap row */
    uint32_t cin;
} conv_rows;

/* column f alone, the taps past either edge skipped */
static __m256 conv_col(const conv_rows *r, const float *wg, uint32_t f, uint32_t Fi, uint32_t c,
                       int depthwise) {
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < r->n; i++)
        for (int dj = 0; dj < 3; dj++) {
            int64_t fi = 2 * (int64_t)f + dj - 1;
            if (fi < 0 || fi >= Fi)
                continue;
            const float *p = r->row[i] + (size_t)fi * r->cin;
            __m256 v = depthwise ? _mm256_loadu_ps(p + c) : _mm256_broadcast_ss(p);
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(wg + (3 * r->di[i] + dj) * 8), v, acc);
        }
    return acc;
}

/* columns f .. f+7, every tap inside the image */
static inline __attribute__((always_inline))
void conv_8(__m256 acc[8], const conv_rows *r, const float *wg, uint32_t f, uint32_t c,
            int depthwise) {
    const size_t s = r->cin;
    for (int q = 0; q < 8; q++)
        acc[q] = _mm256_setzero_ps();
    for (int i = 0; i < r->n; i++) {
        const float *p = r->row[i] + (size_t)(2 * f - 1) * s + (depthwise ? c : 0);
        const float *wk = wg + 3 * r->di[i] * 8;
        const __m256 w0 = _mm256_loadu_ps(wk), w1 = _mm256_loadu_ps(wk + 8);
        const __m256 w2 = _mm256_loadu_ps(wk + 16);
        for (int q = 0; q < 8; q++) {
            const float *x = p + (size_t)(2 * q) * s;
            __m256 x0 = depthwise ? _mm256_loadu_ps(x) : _mm256_broadcast_ss(x);
            __m256 x1 = depthwise ? _mm256_loadu_ps(x + s) : _mm256_broadcast_ss(x + s);
            __m256 x2 = depthwise ? _mm256_loadu_ps(x + 2 * s) : _mm256_broadcast_ss(x + 2 * s);
            acc[q] = _mm256_fmadd_ps(w2, x2, _mm256_fmadd_ps(w1, x1, _mm256_fmadd_ps(w0, x0, acc[q])));
        }
    }
}

static inline __m256 conv_out(__m256 acc, __m256 bv, int relu) {
    __m256 v = _mm256_add_ps(acc, bv);
    return relu ? _mm256_max_ps(v, _mm256_setzero_ps()) : v;   /* 0 for a NaN and for -0, as ref */
}

static void conv_row(float *o, const conv_rows *r, const float *wt, const float *b, uint32_t cn,
                     uint32_t C, uint32_t Fi, int depthwise, int relu) {
    const uint32_t Fo = (Fi + 1) / 2, fe = Fi % 2 ? Fo - 1 : Fo;   /* [1, fe): no edge */
    for (uint32_t c = 0; c < cn; c += 8) {
        const float *wg = wt + (size_t)(c / 8) * 72;
        const __m256 bv = _mm256_loadu_ps(b + c);
        uint32_t f = 0;
        if (fe > 8) {
            _mm256_storeu_ps(o + c, conv_out(conv_col(r, wg, 0, Fi, c, depthwise), bv, relu));
            /* the last eight overlap the eight before when fe - 1 is not a multiple */
            for (f = 1; f < fe; f += 8) {
                const uint32_t g = f + 8 <= fe ? f : fe - 8;
                __m256 acc[8];
                if (depthwise)
                    conv_8(acc, r, wg, g, c, 1);
                else
                    conv_8(acc, r, wg, g, c, 0);
                for (int q = 0; q < 8; q++)
                    _mm256_storeu_ps(o + (size_t)(g + q) * C + c, conv_out(acc[q], bv, relu));
            }
            f = fe;
        }
        for (; f < Fo; f++)
            _mm256_storeu_ps(o + (size_t)f * C + c,
                             conv_out(conv_col(r, wg, f, Fi, c, depthwise), bv, relu));
    }
}

static void k_conv3x3s2(float *out, const float *in, uint32_t r0, uint32_t Ti, uint32_t Fi,
                        uint32_t C, int depthwise, const float *w, const float *b, int relu,
                        uint32_t t0, uint32_t t1) {
    const uint32_t Fo = (Fi + 1) / 2, cin = depthwise ? C : 1;
    float wt[9 * CONV_CW];
    for (uint32_t c0 = 0; c0 < C; c0 += CONV_CW) {
        const uint32_t cn = C - c0 < CONV_CW ? C - c0 : CONV_CW;
        for (uint32_t c = 0; c < cn; c++)
            for (int k = 0; k < 9; k++)
                wt[(c / 8) * 72 + k * 8 + c % 8] = w[(size_t)(c0 + c) * 9 + k];
        for (uint32_t t = t0; t < t1; t++) {
            conv_rows r = { .n = 0, .cin = cin };
            for (int di = 0; di < 3; di++) {
                int64_t ti = 2 * (int64_t)t + di - 1;
                if (ti < 0 || ti >= Ti)
                    continue;
                r.row[r.n] = in + (size_t)(ti - r0) * Fi * cin + (depthwise ? c0 : 0);
                r.di[r.n++] = di;
            }
            conv_row(out + (size_t)(t - t0) * Fo * C + c0, &r, wt, b + c0, cn, C, Fi, depthwise, relu);
        }
    }
}

static void k_lstm(float *h, float *c, const float *g, uint32_t H) {
    for (uint32_t j = 0; j < H; j += 8) {
        __m256 i = v_sigmoid(_mm256_loadu_ps(g + j));
        __m256 f = v_sigmoid(_mm256_loadu_ps(g + H + j));
        __m256 u = v_tanh(_mm256_loadu_ps(g + 2 * H + j));
        __m256 o = v_sigmoid(_mm256_loadu_ps(g + 3 * H + j));
        __m256 cj = _mm256_add_ps(_mm256_mul_ps(f, _mm256_loadu_ps(c + j)), _mm256_mul_ps(i, u));
        _mm256_storeu_ps(c + j, cj);
        _mm256_storeu_ps(h + j, _mm256_mul_ps(o, v_tanh(cj)));
    }
}

/* --------------------------------------------------------------- STFT --- */

/* the 8x8 transpose: r[i] lane j becomes r[j] lane i */
static inline void transpose8(__m256 r[8]) {
    __m256 t[8], s[8];
    for (int i = 0; i < 4; i++) {
        t[2 * i] = _mm256_unpacklo_ps(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm256_unpackhi_ps(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 2; i++) {
        s[4 * i] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], _MM_SHUFFLE(1, 0, 1, 0));
        s[4 * i + 1] = _mm256_shuffle_ps(t[4 * i], t[4 * i + 2], _MM_SHUFFLE(3, 2, 3, 2));
        s[4 * i + 2] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], _MM_SHUFFLE(1, 0, 1, 0));
        s[4 * i + 3] = _mm256_shuffle_ps(t[4 * i + 1], t[4 * i + 3], _MM_SHUFFLE(3, 2, 3, 2));
    }
    for (int i = 0; i < 4; i++) {
        r[i] = _mm256_permute2f128_ps(s[i], s[i + 4], 0x20);
        r[i + 4] = _mm256_permute2f128_ps(s[i], s[i + 4], 0x31);
    }
}

/* backend/ref's real FFT with eight windows in eight lanes, every line
 * ref's line on vectors (vadito's, its magnitudes left squared). */
static void k_stft(float *out, size_t os, const float *const *x, uint32_t count,
                   const pk_fft *f, float *scratch) {
    const uint32_t n = f->n, m = n / 2;
    const float *w = f->window, *fc = f->fcos, *fs = f->fsin;
    __m256 *zr = (__m256 *)(void *)scratch, *zi = zr + m;
    for (uint32_t w0 = 0; w0 < count; w0 += 8) {
        const float *xs[8];
        for (int i = 0; i < 8; i++) xs[i] = x[w0 + i < count ? w0 + i : count - 1];
        for (uint32_t s = 0; s < n; s += 8) {
            __m256 r[8];
            for (int i = 0; i < 8; i++) r[i] = _mm256_loadu_ps(xs[i] + s);
            transpose8(r);                        /* r[i] is sample s + i of each window */
            for (int i = 0; i < 4; i++) {
                zr[f->rev[s / 2 + i]] = _mm256_mul_ps(r[2 * i], _mm256_set1_ps(w[s + 2 * i]));
                zi[f->rev[s / 2 + i]] = _mm256_mul_ps(r[2 * i + 1], _mm256_set1_ps(w[s + 2 * i + 1]));
            }
        }
        for (uint32_t len = 2; len <= m; len *= 2) {
            uint32_t half = len / 2, step = n / len;
            for (uint32_t s = 0; s < m; s += len)
                for (uint32_t j = 0; j < half; j++) {
                    __m256 cs = _mm256_set1_ps(fc[j * step]), sn = _mm256_set1_ps(fs[j * step]);
                    uint32_t p = s + j, q = p + half;
                    __m256 tr = _mm256_add_ps(_mm256_mul_ps(cs, zr[q]), _mm256_mul_ps(sn, zi[q]));
                    __m256 ti = _mm256_sub_ps(_mm256_mul_ps(cs, zi[q]), _mm256_mul_ps(sn, zr[q]));
                    zr[q] = _mm256_sub_ps(zr[p], tr);
                    zi[q] = _mm256_sub_ps(zi[p], ti);
                    zr[p] = _mm256_add_ps(zr[p], tr);
                    zi[p] = _mm256_add_ps(zi[p], ti);
                }
        }
        const __m256 half = _mm256_set1_ps(0.5f), nhalf = _mm256_set1_ps(-0.5f);
        __m256 o[8], em = _mm256_sub_ps(zr[0], zi[0]), top = _mm256_mul_ps(em, em);
        for (uint32_t k0 = 0; k0 < m; k0 += 8) {
            for (uint32_t i = 0; i < 8; i++) {
                uint32_t k = k0 + i;
                if (k == 0) {
                    __m256 e0 = _mm256_add_ps(zr[0], zi[0]);
                    o[i] = _mm256_mul_ps(e0, e0);
                    continue;
                }
                __m256 ar = zr[k], ai = zi[k], br = zr[m - k], bi = zi[m - k];
                __m256 er = _mm256_mul_ps(half, _mm256_add_ps(ar, br));
                __m256 ei = _mm256_mul_ps(half, _mm256_sub_ps(ai, bi));
                __m256 odr = _mm256_mul_ps(half, _mm256_add_ps(ai, bi));
                __m256 odi = _mm256_mul_ps(nhalf, _mm256_sub_ps(ar, br));
                __m256 cs = _mm256_set1_ps(fc[k]), sn = _mm256_set1_ps(fs[k]);
                __m256 re = _mm256_add_ps(er, _mm256_add_ps(_mm256_mul_ps(cs, odr), _mm256_mul_ps(sn, odi)));
                __m256 im = _mm256_add_ps(ei, _mm256_sub_ps(_mm256_mul_ps(cs, odi), _mm256_mul_ps(sn, odr)));
                o[i] = _mm256_add_ps(_mm256_mul_ps(re, re), _mm256_mul_ps(im, im));
            }
            transpose8(o);                        /* o[i] is window i's bins k0 .. k0+7 */
            for (uint32_t i = 0; i < 8 && w0 + i < count; i++) _mm256_storeu_ps(out + (w0 + i) * os + k0, o[i]);
        }
        float t[8];
        _mm256_storeu_ps(t, top);
        for (uint32_t i = 0; i < 8 && w0 + i < count; i++) out[(w0 + i) * os + m] = t[i];
    }
}

/* The resampler's chains, eight blocks at a time at each phase: a lane a
 * block, the tap broadcast and the eight inputs, orig floats apart, one
 * VGATHERDPS, each lane ref's chain. Two phases at once keep two chains in
 * flight against the FMA's latency. The blocks that make no eight go one
 * at a time, on the FMA instruction (fmaf, with -mfma). */
static void k_resample(float *y, const float *x, uint32_t nb, uint32_t orig, uint32_t nw, const float *k,
                       const size_t *at, const uint32_t *first, const uint32_t *len) {
    const __m256i lane = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32((int)orig));
    uint32_t b = 0;
    for (; b + 8 <= nb; b += 8) {
        const float *xb = x + (size_t)b * orig;
        float *yb = y + (size_t)b * nw;
        uint32_t j = 0;
        for (; j + 2 <= nw; j += 2) {
            const float *k0 = k + at[j], *k1 = k + at[j + 1], *x0 = xb + first[j], *x1 = xb + first[j + 1];
            const uint32_t n0 = len[j], n1 = len[j + 1], n = n0 < n1 ? n0 : n1;
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            uint32_t m = 0;
            for (; m < n; m++) {
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(k0[m]), _mm256_i32gather_ps(x0 + m, lane, 4), a0);
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(k1[m]), _mm256_i32gather_ps(x1 + m, lane, 4), a1);
            }
            for (uint32_t r = m; r < n0; r++)
                a0 = _mm256_fmadd_ps(_mm256_set1_ps(k0[r]), _mm256_i32gather_ps(x0 + r, lane, 4), a0);
            for (uint32_t r = m; r < n1; r++)
                a1 = _mm256_fmadd_ps(_mm256_set1_ps(k1[r]), _mm256_i32gather_ps(x1 + r, lane, 4), a1);
            float t0[8], t1[8];
            _mm256_storeu_ps(t0, a0);
            _mm256_storeu_ps(t1, a1);
            for (int l = 0; l < 8; l++) {
                yb[(size_t)l * nw + j] = t0[l];
                yb[(size_t)l * nw + j + 1] = t1[l];
            }
        }
        for (; j < nw; j++) {
            const float *kj = k + at[j], *xj = xb + first[j];
            __m256 a = _mm256_setzero_ps();
            for (uint32_t m = 0; m < len[j]; m++)
                a = _mm256_fmadd_ps(_mm256_set1_ps(kj[m]), _mm256_i32gather_ps(xj + m, lane, 4), a);
            float t[8];
            _mm256_storeu_ps(t, a);
            for (int l = 0; l < 8; l++)
                yb[(size_t)l * nw + j] = t[l];
        }
    }
    for (; b < nb; b++)
        for (uint32_t j = 0; j < nw; j++) {
            const float *kj = k + at[j], *xj = x + (size_t)b * orig + first[j];
            float acc = 0.0f;
            for (uint32_t m = 0; m < len[j]; m++)
                acc = fmaf(kj[m], xj[m], acc);
            y[(size_t)b * nw + j] = acc;
        }
}

/* ------------------------------------------------- the speaker embedder --
 *
 * ReDimNet2's kernels (backend/kernels.h): the same arithmetic in every
 * channel, so eight channels to a ymm do ref's operations in ref's order,
 * each product rounded and then added as ref writes it (no FMA), and give
 * its bits. Channels past the last eight are a masked block. */

/* the taps turned tap-major on the stack, channels padded to an eight:
 * 144 channels of 59 taps is ReDimNet2 B2's most (9,216 floats, 36 KB) */
#define EM_TAPS_MAX (144 * 64)

/* the channels a turned tap holds: a whole number of the widest vector */
#define EM_CP(C) (((C) + 7) & ~7u)

static inline __m256i em_mask(uint32_t n) {    /* the first n of eight lanes */
    return _mm256_cmpgt_epi32(_mm256_set1_epi32((int)n), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

/* the taps a convolution's output reads, turned: wt[k * Cp + c] = w[c * K + k] */
static void em_turn(float *wt, const float *w, uint32_t C, uint32_t Cp, uint32_t K) {
    for (uint32_t k = 0; k < K; k++) {
        for (uint32_t c = 0; c < C; c++) wt[(size_t)k * Cp + c] = w[(size_t)c * K + k];
        for (uint32_t c = C; c < Cp; c++) wt[(size_t)k * Cp + c] = 0;
    }
}

/* NB blocks of eight channels from c of NP output positions side by side
 * (along f: the next one's input and output a position on), over the
 * taps [i0, i1) x [j0, j1); x + at0 would be the first position's input at
 * tap (0, 0), channel 0, an offset that may be outside x (only the taps
 * inside are read). dw 0: the one channel every output reads. m: a masked
 * block's lanes. */
static inline __attribute__((always_inline)) void em_dw_block(
    float *o, size_t os, const float *x, ptrdiff_t at0, const float *wt, const float *b, uint32_t c, uint32_t Cp,
    size_t rs, size_t cs, uint32_t kt, uint32_t i0, uint32_t i1, uint32_t j0, uint32_t j1, const int dw,
    const int NB, const int NP, const int masked, __m256i m) {
    __m256 a[2][4];
    for (int p = 0; p < NP; p++)
        for (int q = 0; q < NB; q++) a[p][q] = _mm256_setzero_ps();
    for (uint32_t i = i0; i < i1; i++)
        for (uint32_t j = j0; j < j1; j++) {
            const float *in = x + (at0 + (ptrdiff_t)(j * rs + i * cs));
            const float *wk = wt + ((size_t)i * kt + j) * Cp + c;
            for (int q = 0; q < NB; q++) {
                const __m256 wv = _mm256_loadu_ps(wk + 8 * q);
                for (int p = 0; p < NP; p++) {
                    const float *ip = in + (size_t)p * cs;
                    __m256 v = !dw    ? _mm256_set1_ps(*ip)
                               : masked ? _mm256_maskload_ps(ip + c + 8 * q, m)
                                        : _mm256_loadu_ps(ip + c + 8 * q);
                    a[p][q] = _mm256_add_ps(a[p][q], _mm256_mul_ps(wv, v));
                }
            }
        }
    for (int p = 0; p < NP; p++)
        for (int q = 0; q < NB; q++) {
            __m256 v = a[p][q];
            if (b)
                v = _mm256_add_ps(v, masked ? _mm256_maskload_ps(b + c + 8 * q, m) : _mm256_loadu_ps(b + c + 8 * q));
            if (masked)
                _mm256_maskstore_ps(o + p * os + c + 8 * q, m, v);
            else
                _mm256_storeu_ps(o + p * os + c + 8 * q, v);
        }
}

static inline __attribute__((always_inline)) void em_dw_rows(
    float *out, const float *x, uint32_t T, uint32_t F, uint32_t C, const float *wt, const float *b,
    uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1, const int dw) {
    const uint32_t Cp = EM_CP(C), ht = kt / 2, hf = kf / 2;
    const size_t cs = dw ? C : 1, rs = (size_t)F * cs;
    const __m256i m = em_mask(C % 8);
    for (uint32_t t = t0; t < t1; t++) {
        const uint32_t j0 = t < ht ? ht - t : 0, j1 = T + ht - t < kt ? T + ht - t : kt;
        for (uint32_t f = 0; f < F;) {
            const uint32_t i0 = f < hf ? hf - f : 0, i1 = F + hf - f < kf ? F + hf - f : kf;
            /* two positions where both have every tap along f */
            const int np = i0 == 0 && i1 == kf && f + 1 + hf < F ? 2 : 1;
            float *o = out + ((size_t)t * F + f) * C;
            /* tap (0, 0)'s input: (t - ht, f - hf), outside x where that tap is */
            const ptrdiff_t at0 = ((ptrdiff_t)t - ht) * (ptrdiff_t)rs + ((ptrdiff_t)f - hf) * (ptrdiff_t)cs;
            uint32_t c = 0;
            if (np == 2) {
                for (; c + 32 <= C; c += 32) em_dw_block(o, C, x, at0, wt, b, c, Cp, rs, cs, kt, i0, i1, j0, j1, dw, 4, 2, 0, m);
                for (; c + 8 <= C; c += 8) em_dw_block(o, C, x, at0, wt, b, c, Cp, rs, cs, kt, i0, i1, j0, j1, dw, 1, 2, 0, m);
                if (c < C)
                    em_dw_block(o, C, x, at0, wt, b, c, Cp, rs, cs, kt, i0, i1, j0, j1, dw, 1, 2, 1, m);
            } else {
                for (; c + 32 <= C; c += 32) em_dw_block(o, C, x, at0, wt, b, c, Cp, rs, cs, kt, i0, i1, j0, j1, dw, 4, 1, 0, m);
                for (; c + 8 <= C; c += 8) em_dw_block(o, C, x, at0, wt, b, c, Cp, rs, cs, kt, i0, i1, j0, j1, dw, 1, 1, 0, m);
                if (c < C)
                    em_dw_block(o, C, x, at0, wt, b, c, Cp, rs, cs, kt, i0, i1, j0, j1, dw, 1, 1, 1, m);
            }
            f += (uint32_t)np;
        }
    }
}

static void k_dwconv2d(float *out, const float *x, uint32_t T, uint32_t F, uint32_t C, int depthwise,
                       const float *w, const float *b, uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1) {
    const uint32_t Cp = EM_CP(C);
    if ((size_t)Cp * kf * kt > EM_TAPS_MAX) {
        pk_kernels_ref.dwconv2d(out, x, T, F, C, depthwise, w, b, kt, kf, t0, t1);
        return;
    }
    float wt[EM_TAPS_MAX];
    em_turn(wt, w, C, Cp, kf * kt);
    if (depthwise)
        em_dw_rows(out, x, T, F, C, wt, b, kt, kf, t0, t1, 1);
    else
        em_dw_rows(out, x, T, F, C, wt, b, kt, kf, t0, t1, 0);
}

/* patchconv's output o reads input channel o / g: eight outputs' inputs are
 * within eight of (o / g), loaded masked to the row's end and spread by a
 * permute */
static void k_patchconv(float *out, const float *x, uint32_t F, uint32_t Ci, uint32_t Co, const float *w,
                        const float *b, uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1) {
    const uint32_t g = Co / Ci, Fi = F * kf, K = kf * kt, Cp = (Co + 7) & ~7u, nb = Cp / 8;
    if ((size_t)Cp * K > EM_TAPS_MAX || nb > 64) {
        pk_kernels_ref.patchconv(out, x, F, Ci, Co, w, b, kt, kf, t0, t1);
        return;
    }
    float wt[EM_TAPS_MAX];
    em_turn(wt, w, Co, Cp, K);
    uint32_t base[64];
    __m256i idx[64], lm[64];
    for (uint32_t q = 0; q < nb; q++) {
        const uint32_t o = 8 * q, first = o / g;
        int ix[8];
        for (int l = 0; l < 8; l++) {
            const uint32_t ol = o + l < Co ? o + l : Co - 1;
            ix[l] = (int)(ol / g - first);
        }
        base[q] = first;
        idx[q] = _mm256_loadu_si256((const __m256i *)ix);
        lm[q] = em_mask(Ci - first < 8 ? Ci - first : 8);
    }
    const __m256i sm = em_mask(Co % 8 ? Co % 8 : 8);
    for (uint32_t t = t0; t < t1; t++)
        for (uint32_t f = 0; f < F; f++) {
            float *o = out + ((size_t)t * F + f) * Co;
            for (uint32_t q = 0; q < nb; q++) {
                __m256 a = _mm256_setzero_ps();
                for (uint32_t i = 0; i < kf; i++)
                    for (uint32_t j = 0; j < kt; j++) {
                        const float *in = x + (((size_t)t * kt + j) * Fi + (size_t)f * kf + i) * Ci + base[q];
                        __m256 v = _mm256_permutevar8x32_ps(_mm256_maskload_ps(in, lm[q]), idx[q]);
                        a = _mm256_add_ps(a, _mm256_mul_ps(_mm256_loadu_ps(wt + ((size_t)i * kt + j) * Cp + 8 * q), v));
                    }
                if (q + 1 < nb || Co % 8 == 0)
                    _mm256_storeu_ps(o + 8 * q, _mm256_add_ps(a, _mm256_loadu_ps(b + 8 * q)));
                else
                    _mm256_maskstore_ps(o + 8 * q, sm, _mm256_add_ps(a, _mm256_maskload_ps(b + 8 * q, sm)));
            }
        }
}

static inline __attribute__((always_inline)) void em_scale(float *out, const float *x, size_t P, uint32_t C,
                                                          const float *a, const float *b, const int add) {
    const __m256i m = em_mask(C % 8);
    for (size_t p = 0; p < P; p++) {
        const float *xp = x + p * C;
        float *op = out + p * C;
        uint32_t c = 0;
        for (; c + 8 <= C; c += 8) {
            __m256 v = _mm256_mul_ps(_mm256_loadu_ps(xp + c), _mm256_loadu_ps(a + c));
            if (b)
                v = _mm256_add_ps(v, _mm256_loadu_ps(b + c));
            if (add)
                v = _mm256_add_ps(_mm256_loadu_ps(op + c), v);
            _mm256_storeu_ps(op + c, v);
        }
        if (c < C) {
            __m256 v = _mm256_mul_ps(_mm256_maskload_ps(xp + c, m), _mm256_maskload_ps(a + c, m));
            if (b)
                v = _mm256_add_ps(v, _mm256_maskload_ps(b + c, m));
            if (add)
                v = _mm256_add_ps(_mm256_maskload_ps(op + c, m), v);
            _mm256_maskstore_ps(op + c, m, v);
        }
    }
}

static void k_chanscale(float *out, const float *x, size_t P, uint32_t C, const float *a, const float *b,
                        int add) {
    if (add)
        em_scale(out, x, P, C, a, b, 1);
    else
        em_scale(out, x, P, C, a, b, 0);
}

/* both sums in sixteen lanes as ref's: a0 lanes 0-7, a1 8-15, the elements
 * past the last sixteen masked into the lanes they fall in (a lane's sum
 * is never -0, so the zeros the mask adds leave it as it was) */
static void k_layernorm_div(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                            const float *w, const float *b, float eps) {
    const uint32_t n16 = n & ~15u, r = n - n16;
    const __m256i m0 = em_mask(r < 8 ? r : 8), m1 = em_mask(r > 8 ? r - 8 : 0), me = em_mask(n % 8);
    for (uint32_t t = 0; t < T; t++) {
        const float *v = x + t * xs;
        float *o = out + t * os;
        __m256 a0 = _mm256_setzero_ps(), a1 = a0;
        for (uint32_t i = 0; i < n16; i += 16) {
            a0 = _mm256_add_ps(a0, _mm256_loadu_ps(v + i));
            a1 = _mm256_add_ps(a1, _mm256_loadu_ps(v + i + 8));
        }
        if (r) {
            a0 = _mm256_add_ps(a0, _mm256_maskload_ps(v + n16, m0));
            a1 = _mm256_add_ps(a1, _mm256_maskload_ps(v + n16 + 8, m1));
        }
        const float mean = lanes_sum(a0, a1) / (float)n;
        const __m256 mv = _mm256_set1_ps(mean);
        a0 = a1 = _mm256_setzero_ps();
        for (uint32_t i = 0; i < n16; i += 16) {
            __m256 c0 = _mm256_sub_ps(_mm256_loadu_ps(v + i), mv);
            __m256 c1 = _mm256_sub_ps(_mm256_loadu_ps(v + i + 8), mv);
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(c0, c0));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(c1, c1));
        }
        if (r) {
            __m256 c0 = _mm256_and_ps(_mm256_sub_ps(_mm256_maskload_ps(v + n16, m0), mv), _mm256_castsi256_ps(m0));
            __m256 c1 = _mm256_and_ps(_mm256_sub_ps(_mm256_maskload_ps(v + n16 + 8, m1), mv), _mm256_castsi256_ps(m1));
            a0 = _mm256_add_ps(a0, _mm256_mul_ps(c0, c0));
            a1 = _mm256_add_ps(a1, _mm256_mul_ps(c1, c1));
        }
        const __m256 sd = _mm256_set1_ps(sqrtf(lanes_sum(a0, a1) / (float)n + eps));
        uint32_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 y = _mm256_mul_ps(_mm256_div_ps(_mm256_sub_ps(_mm256_loadu_ps(v + i), mv), sd),
                                     _mm256_loadu_ps(w + i));
            _mm256_storeu_ps(o + i, _mm256_add_ps(y, _mm256_loadu_ps(b + i)));
        }
        if (i < n) {
            __m256 y = _mm256_mul_ps(_mm256_div_ps(_mm256_sub_ps(_mm256_maskload_ps(v + i, me), mv), sd),
                                     _mm256_maskload_ps(w + i, me));
            _mm256_maskstore_ps(o + i, me, _mm256_add_ps(y, _mm256_maskload_ps(b + i, me)));
        }
    }
}

/* sqrt(2 / pi) as ref rounds it (backend/ref/kernels.c) */
#define EM_GELU_TANH_S 0.7978845608028654f

static void k_gelu_tanh(float *x, size_t n) {
    const __m256 s = _mm256_set1_ps(EM_GELU_TANH_S), k = _mm256_set1_ps(0.044715f), h = _mm256_set1_ps(0.5f),
                 one = _mm256_set1_ps(1.0f);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i);
        const __m256 c = _mm256_mul_ps(_mm256_mul_ps(v, v), v);
        const __m256 u = _mm256_mul_ps(s, _mm256_add_ps(v, _mm256_mul_ps(k, c)));
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_mul_ps(h, v), _mm256_add_ps(one, v_tanh(u))));
    }
    for (; i < n; i++) {
        const float v = x[i];
        x[i] = (0.5f * v) * (1.0f + pk_tanhf(EM_GELU_TANH_S * (v + 0.044715f * (v * v * v))));
    }
}

static void k_tanh(float *x, size_t n) {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(x + i, v_tanh(_mm256_loadu_ps(x + i)));
    for (; i < n; i++) x[i] = pk_tanhf(x[i]);
}

/* GigaAM's swish and gate (backend/kernels.h), ref's operations lane for
 * lane: the sigmoid's FMAs are the instruction here, where core/ on x86
 * has only pk_fmaf_soft. */
static void k_swish(float *x, size_t n, const float *p) {
    size_t i = 0;
#ifdef __AVX512F__
    {
        const __m512 a = _mm512_set1_ps(p[0]), b = _mm512_set1_ps(p[1]), c = _mm512_set1_ps(p[2]),
                     d = _mm512_set1_ps(p[3]);
        for (; i + 16 <= n; i += 16) {
            const __m512 v = _mm512_loadu_ps(x + i), u = _mm512_add_ps(_mm512_mul_ps(a, v), b);
            const __m512 s = _mm512_mul_ps(u, z_sigmoid(u));
            _mm512_storeu_ps(x + i, _mm512_add_ps(_mm512_add_ps(s, _mm512_mul_ps(c, v)), d));
        }
    }
#endif
    const __m256 a = _mm256_set1_ps(p[0]), b = _mm256_set1_ps(p[1]), c = _mm256_set1_ps(p[2]),
                 d = _mm256_set1_ps(p[3]);
    for (; i + 8 <= n; i += 8) {
        const __m256 v = _mm256_loadu_ps(x + i), u = _mm256_add_ps(_mm256_mul_ps(a, v), b);
        const __m256 s = _mm256_mul_ps(u, v_sigmoid(u));
        _mm256_storeu_ps(x + i, _mm256_add_ps(_mm256_add_ps(s, _mm256_mul_ps(c, v)), d));
    }
    for (; i < n; i++) {
        const float v = x[i], u = p[0] * v + p[1];
        x[i] = u * pk_sigmoidf(u) + p[2] * v + p[3];
    }
}

static void k_gate(float *out, const float *a, const float *g, size_t n) {
    size_t i = 0;
#ifdef __AVX512F__
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(out + i, _mm512_mul_ps(_mm512_loadu_ps(a + i), z_sigmoid(_mm512_loadu_ps(g + i))));
#endif
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(a + i), v_sigmoid(_mm256_loadu_ps(g + i))));
    for (; i < n; i++) out[i] = a[i] * pk_sigmoidf(g[i]);
}

/* 16-lane unfused sum of squares over v[0..n), n a multiple of 16 */
static inline float sq_sum16(const float *v, uint32_t n) {
#ifdef __AVX512F__
    __m512 a = _mm512_setzero_ps();
    for (uint32_t i = 0; i < n; i += 16) {
        const __m512 x = _mm512_loadu_ps(v + i);
        a = _mm512_add_ps(a, _mm512_mul_ps(x, x));
    }
    return lanes_sum(z_lo(a), z_hi(a));
#else
    __m256 a0 = _mm256_setzero_ps(), a1 = a0;
    for (uint32_t i = 0; i < n; i += 16) {
        const __m256 x0 = _mm256_loadu_ps(v + i), x1 = _mm256_loadu_ps(v + i + 8);
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(x0, x0));
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(x1, x1));
    }
    return lanes_sum(a0, a1);
#endif
}

static void k_kda_step(float *out, float *conv_state, float *S, float *qkv,
                       const float *qkv_in, const float *g_raw, const float *gate, const float *b_raw,
                       const float *conv_w, const float *a, const float *dt_bias, const float *o_norm,
                       uint32_t H, uint32_t kh, uint32_t vh, uint32_t W) {
    const uint32_t K = H * kh, C = 2 * K + H * vh;
    if (W == 4) {
        for (uint32_t c = 0; c < C; c++) {
            float *cs = conv_state + (size_t)c * 4;
            const float *cw = conv_w + (size_t)c * 4;
            const float s0 = cs[1], s1 = cs[2], s2 = cs[3], s3 = qkv_in[c];
            cs[0] = s0;
            cs[1] = s1;
            cs[2] = s2;
            cs[3] = s3;
            float acc = 0.0f;
            acc = pk_fmaf(s0, cw[0], acc);
            acc = pk_fmaf(s1, cw[1], acc);
            acc = pk_fmaf(s2, cw[2], acc);
            acc = pk_fmaf(s3, cw[3], acc);
            qkv[c] = acc;
        }
    } else {
        for (uint32_t c = 0; c < C; c++) {
            float *cs = conv_state + (size_t)c * W;
            const float *cw = conv_w + (size_t)c * W;
            for (uint32_t w = 0; w + 1 < W; w++)
                cs[w] = cs[w + 1];
            cs[W - 1] = qkv_in[c];
            float acc = 0.0f;
            for (uint32_t w = 0; w < W; w++)
                acc = pk_fmaf(cs[w], cw[w], acc);
            qkv[c] = acc;
        }
    }
    k_silu(qkv, C);

    const float q_scale = 1.0f / sqrtf((float)kh);
    float dec[256];
    for (uint32_t h = 0; h < H; h++) {
        float *q = qkv + (size_t)h * kh;
        float *k = qkv + (size_t)(H + h) * kh;
        const float *v = qkv + (size_t)(2 * K) + (size_t)h * vh;
        float *Sh = S + (size_t)h * kh * vh;
        float *oh = out + (size_t)h * vh;
        const float *gh = g_raw + (size_t)h * kh;
        const float *dth = dt_bias + (size_t)h * kh;
        const float *gate_h = gate + (size_t)h * vh;

        const float rq = 1.0f / sqrtf(sq_sum16(q, kh) + 1e-6f);
        const float rk = 1.0f / sqrtf(sq_sum16(k, kh) + 1e-6f);
        {
            const __m256 rqv = _mm256_set1_ps(rq), qsv = _mm256_set1_ps(q_scale), rkv = _mm256_set1_ps(rk);
            for (uint32_t i = 0; i < kh; i += 8) {
                _mm256_storeu_ps(q + i, _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(q + i), rqv), qsv));
                _mm256_storeu_ps(k + i, _mm256_mul_ps(_mm256_loadu_ps(k + i), rkv));
            }
        }

        const float ah = a[h];
        const float beta = pk_sigmoidf(b_raw[h]);
        for (uint32_t i = 0; i < kh; i++)
            dec[i] = pk_expf(-ah * pk_softplusf(gh[i] + dth[i]));

#ifdef __AVX512F__
        if (vh == 64) {
            const __m512 betav = _mm512_set1_ps(beta);
            __m512 ks0 = _mm512_setzero_ps(), ks1 = ks0, ks2 = ks0, ks3 = ks0;
            for (uint32_t i = 0; i < kh; i++) {
                const __m512 dv = _mm512_set1_ps(dec[i]), kv = _mm512_set1_ps(k[i]);
                float *r = Sh + (size_t)i * 64;
                __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(r + 0), dv);
                __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(r + 16), dv);
                __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(r + 32), dv);
                __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(r + 48), dv);
                _mm512_storeu_ps(r + 0, s0);  ks0 = _mm512_fmadd_ps(kv, s0, ks0);
                _mm512_storeu_ps(r + 16, s1); ks1 = _mm512_fmadd_ps(kv, s1, ks1);
                _mm512_storeu_ps(r + 32, s2); ks2 = _mm512_fmadd_ps(kv, s2, ks2);
                _mm512_storeu_ps(r + 48, s3); ks3 = _mm512_fmadd_ps(kv, s3, ks3);
            }
            const __m512 d0 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v + 0), ks0), betav);
            const __m512 d1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v + 16), ks1), betav);
            const __m512 d2 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v + 32), ks2), betav);
            const __m512 d3 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v + 48), ks3), betav);
            __m512 o0 = _mm512_setzero_ps(), o1 = o0, o2 = o0, o3 = o0;
            for (uint32_t i = 0; i < kh; i++) {
                const __m512 kv = _mm512_set1_ps(k[i]), qv = _mm512_set1_ps(q[i]);
                float *r = Sh + (size_t)i * 64;
                __m512 s0 = _mm512_fmadd_ps(kv, d0, _mm512_loadu_ps(r + 0));
                __m512 s1 = _mm512_fmadd_ps(kv, d1, _mm512_loadu_ps(r + 16));
                __m512 s2 = _mm512_fmadd_ps(kv, d2, _mm512_loadu_ps(r + 32));
                __m512 s3 = _mm512_fmadd_ps(kv, d3, _mm512_loadu_ps(r + 48));
                _mm512_storeu_ps(r + 0, s0);  o0 = _mm512_fmadd_ps(qv, s0, o0);
                _mm512_storeu_ps(r + 16, s1); o1 = _mm512_fmadd_ps(qv, s1, o1);
                _mm512_storeu_ps(r + 32, s2); o2 = _mm512_fmadd_ps(qv, s2, o2);
                _mm512_storeu_ps(r + 48, s3); o3 = _mm512_fmadd_ps(qv, s3, o3);
            }
            _mm512_storeu_ps(oh + 0, o0);
            _mm512_storeu_ps(oh + 16, o1);
            _mm512_storeu_ps(oh + 32, o2);
            _mm512_storeu_ps(oh + 48, o3);
        } else {
            const __m512 betav = _mm512_set1_ps(beta);
            for (uint32_t j0 = 0; j0 < vh; j0 += 32) {
                __m512 ks0 = _mm512_setzero_ps(), ks1 = ks0;
                for (uint32_t i = 0; i < kh; i++) {
                    const __m512 dv = _mm512_set1_ps(dec[i]), kv = _mm512_set1_ps(k[i]);
                    float *r = Sh + (size_t)i * vh + j0;
                    __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(r + 0), dv);
                    __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(r + 16), dv);
                    _mm512_storeu_ps(r + 0, s0);  ks0 = _mm512_fmadd_ps(kv, s0, ks0);
                    _mm512_storeu_ps(r + 16, s1); ks1 = _mm512_fmadd_ps(kv, s1, ks1);
                }
                const __m512 d0 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v + j0 + 0), ks0), betav);
                const __m512 d1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v + j0 + 16), ks1), betav);
                __m512 o0 = _mm512_setzero_ps(), o1 = o0;
                for (uint32_t i = 0; i < kh; i++) {
                    const __m512 kv = _mm512_set1_ps(k[i]), qv = _mm512_set1_ps(q[i]);
                    float *r = Sh + (size_t)i * vh + j0;
                    __m512 s0 = _mm512_fmadd_ps(kv, d0, _mm512_loadu_ps(r + 0));
                    __m512 s1 = _mm512_fmadd_ps(kv, d1, _mm512_loadu_ps(r + 16));
                    _mm512_storeu_ps(r + 0, s0);  o0 = _mm512_fmadd_ps(qv, s0, o0);
                    _mm512_storeu_ps(r + 16, s1); o1 = _mm512_fmadd_ps(qv, s1, o1);
                }
                _mm512_storeu_ps(oh + j0 + 0, o0);
                _mm512_storeu_ps(oh + j0 + 16, o1);
            }
        }
        {
            const __m512 rov = _mm512_set1_ps(1.0f / sqrtf(sq_sum16(oh, vh) / (float)vh + 1e-5f));
            for (uint32_t j = 0; j < vh; j += 16) {
                __m512 y = _mm512_mul_ps(_mm512_loadu_ps(oh + j), rov);
                y = _mm512_mul_ps(y, _mm512_loadu_ps(o_norm + j));
                _mm512_storeu_ps(oh + j, _mm512_mul_ps(y, z_sigmoid(_mm512_loadu_ps(gate_h + j))));
            }
        }
#else
        {
            const __m256 betav = _mm256_set1_ps(beta);
            for (uint32_t j0 = 0; j0 < vh; j0 += 32) {
                __m256 ks0 = _mm256_setzero_ps(), ks1 = ks0, ks2 = ks0, ks3 = ks0;
                for (uint32_t i = 0; i < kh; i++) {
                    const __m256 dv = _mm256_set1_ps(dec[i]), kv = _mm256_set1_ps(k[i]);
                    float *r = Sh + (size_t)i * vh + j0;
                    __m256 s0 = _mm256_mul_ps(_mm256_loadu_ps(r + 0), dv);
                    __m256 s1 = _mm256_mul_ps(_mm256_loadu_ps(r + 8), dv);
                    __m256 s2 = _mm256_mul_ps(_mm256_loadu_ps(r + 16), dv);
                    __m256 s3 = _mm256_mul_ps(_mm256_loadu_ps(r + 24), dv);
                    _mm256_storeu_ps(r + 0, s0);  ks0 = _mm256_fmadd_ps(kv, s0, ks0);
                    _mm256_storeu_ps(r + 8, s1);  ks1 = _mm256_fmadd_ps(kv, s1, ks1);
                    _mm256_storeu_ps(r + 16, s2); ks2 = _mm256_fmadd_ps(kv, s2, ks2);
                    _mm256_storeu_ps(r + 24, s3); ks3 = _mm256_fmadd_ps(kv, s3, ks3);
                }
                const __m256 d0 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + j0 + 0), ks0), betav);
                const __m256 d1 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + j0 + 8), ks1), betav);
                const __m256 d2 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + j0 + 16), ks2), betav);
                const __m256 d3 = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(v + j0 + 24), ks3), betav);
                __m256 o0 = _mm256_setzero_ps(), o1 = o0, o2 = o0, o3 = o0;
                for (uint32_t i = 0; i < kh; i++) {
                    const __m256 kv = _mm256_set1_ps(k[i]), qv = _mm256_set1_ps(q[i]);
                    float *r = Sh + (size_t)i * vh + j0;
                    __m256 s0 = _mm256_fmadd_ps(kv, d0, _mm256_loadu_ps(r + 0));
                    __m256 s1 = _mm256_fmadd_ps(kv, d1, _mm256_loadu_ps(r + 8));
                    __m256 s2 = _mm256_fmadd_ps(kv, d2, _mm256_loadu_ps(r + 16));
                    __m256 s3 = _mm256_fmadd_ps(kv, d3, _mm256_loadu_ps(r + 24));
                    _mm256_storeu_ps(r + 0, s0);  o0 = _mm256_fmadd_ps(qv, s0, o0);
                    _mm256_storeu_ps(r + 8, s1);  o1 = _mm256_fmadd_ps(qv, s1, o1);
                    _mm256_storeu_ps(r + 16, s2); o2 = _mm256_fmadd_ps(qv, s2, o2);
                    _mm256_storeu_ps(r + 24, s3); o3 = _mm256_fmadd_ps(qv, s3, o3);
                }
                _mm256_storeu_ps(oh + j0 + 0, o0);
                _mm256_storeu_ps(oh + j0 + 8, o1);
                _mm256_storeu_ps(oh + j0 + 16, o2);
                _mm256_storeu_ps(oh + j0 + 24, o3);
            }
            const __m256 rov = _mm256_set1_ps(1.0f / sqrtf(sq_sum16(oh, vh) / (float)vh + 1e-5f));
            for (uint32_t j = 0; j < vh; j += 8) {
                __m256 y = _mm256_mul_ps(_mm256_loadu_ps(oh + j), rov);
                y = _mm256_mul_ps(y, _mm256_loadu_ps(o_norm + j));
                _mm256_storeu_ps(oh + j, _mm256_mul_ps(y, v_sigmoid(_mm256_loadu_ps(gate_h + j))));
            }
        }
#endif
    }
}

#ifdef PK_AVX_VNNI
#if defined(__AVXVNNI__)
static const char *const needs[] = { "avx2", "fma", "avxvnni", NULL };
const pk_kernels pk_kernels_avx2_vnni = {
    .id = "avx2-vnni",
    .name = "avx2-vnni (x86-64 AVX2 + FMA: AVX-VNNI's VPDPBUSD int8, fp32)",
#elif defined(PK_AMX_INT8)
static const char *const needs[] = { "avx2", "fma", "avx512f", "avx512vnni", "avx512vl", "amx_tile",
                                     "amx_int8", NULL };
const pk_kernels pk_kernels_amx_int8 = {
    .id = "amx-int8",
    .name = "amx-int8 (x86-64 AVX-512 + FMA: AMX's TDPBSSD int8, fp32)",
#else
static const char *const needs[] = { "avx2", "fma", "avx512f", "avx512vnni", "avx512vl", NULL };
const pk_kernels pk_kernels_avx512_vnni = {
    .id = "avx512-vnni",
    .name = "avx512-vnni (x86-64 AVX2 + FMA: AVX512-VNNI's VPDPBUSD at 512 bits int8, fp32)",
#endif
#else
static const char *const needs[] = { "avx2", "fma", NULL };
const pk_kernels pk_kernels_avx2 = {
    .id = "avx2",
    .name = "avx2 (x86-64 AVX2 + FMA: VPMADDUBSW int8, fp32)",
#endif
    .needs = needs,
    .quantize = k_quantize,
    .gemm_q8 = k_gemm_q8,
    .gemm_f32 = k_gemm_f32,
    .layernorm = k_layernorm,
    .softmax = k_softmax,
    .silu = k_silu,
    .gelu = k_gelu,
    .glu = k_glu,
    .dwconv = k_dwconv,
    .conv3x3s2 = k_conv3x3s2,
    .lstm = k_lstm,
    .stft = k_stft,
    .resample = k_resample,
    .dwconv2d = k_dwconv2d,
    .patchconv = k_patchconv,
    .chanscale = k_chanscale,
    .layernorm_div = k_layernorm_div,
    .gelu_tanh = k_gelu_tanh,
    .tanh = k_tanh,
    .rmsnorm = k_rmsnorm,
    .swish = k_swish,
    .gate = k_gate,
    .kda_step = k_kda_step,
};
