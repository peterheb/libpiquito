/* The NEON backends: AArch64's SIMD, for every ARMv8 core from the A53 up.
 *
 * This file is six backends. Built as backend/neon it asks for ARMv8.0
 * and nothing more, which is what the A53 (Pi 3, Zero 2 W) and the A72 (Pi
 * 4) have; built as backend/neon-dp (that directory's kernels.c includes
 * this one with PK_NEON_DOTPROD) it multiplies int8 with SDOT, ARMv8.2's
 * dot product, which the A76 (Pi 5), the A78, the X cores and Apple's M
 * cores have; built as backend/neon-dp-a76 (PK_NEON_A76 as well) the same
 * in a tile of a whole panel by 2 columns, written for the A76, for the
 * cores where it measures the faster; built as backend/neon-sve
 * (PK_NEON_SVE as well) its 4-column
 * tiles multiply with I8MM's SMMLA on weights put in SMMLA's order, for the
 * cores with SVE and I8MM (measured on the GB10's X925 and A725; Neoverse
 * V1 to V3 have both as well); and built as backend/neon-i8mm
 * (PK_NEON_I8MM) the same, without SVE, for the cores with I8MM alone
 * where its tile is the faster (the Galaxy S24's big cores and S25's, the
 * first Snapdragon X's); and built as backend/neon-sme (PK_NEON_SME) a
 * product of 16 columns or more is SME2's SMOPA's, a panel by 16 columns
 * an instruction, where a cluster's SME unit gives its cores more than
 * their own SDOT (the M4 Pro), and the float product of two columns or
 * more its FMOPA's.
 * The int8 product is the kernel where they differ, and in neon-sme the
 * float product: the rest is fp32, the same instructions on every core.
 *
 * Every kernel computes backend/ref's bits (tests/kcheck). The int8
 * products' inner sums are integers, exact in any order; their few float
 * operations a block, and every float kernel, put outputs in a vector's
 * lanes and run ref's scalar chain in each, down to the exp polynomial.
 */
#include "kernels.h"
#include "os.h"
#include "pkf.h"
#include "vmath.h"

#include <arm_neon.h>
#include <math.h>
#include <string.h>
#ifdef PK_NEON_SME
#include <arm_sme.h>
#include <stdatomic.h>
#endif

/* neon-sve and neon-i8mm: the 4-column tiles on SMMLA (q8_mm4) */
#if defined(PK_NEON_SVE) || defined(PK_NEON_I8MM)
#define PK_NEON_MM 1
#endif

/* ---------------------------------------------------------- vector math --- */

/* core/vmath.h's functions, four lanes at a time, each operation the scalar
 * one: FMINNM and FMAXNM are fminf and fmaxf (a NaN becomes the bound),
 * FRINTN is rintf in the default rounding mode, FMLA is fmaf, FDIV is the
 * division. (vadito's backend/neon, unchanged.) */
static inline float32x4_t v_exp(float32x4_t x) {
    x = vminnmq_f32(vmaxnmq_f32(x, vdupq_n_f32(PK_EXP_LO)), vdupq_n_f32(PK_EXP_HI));
    float32x4_t n = vrndnq_f32(vmulq_f32(x, vdupq_n_f32(PK_LOG2E)));
    float32x4_t r = vfmaq_f32(x, n, vdupq_n_f32(-PK_LN2_HI));
    r = vfmaq_f32(r, n, vdupq_n_f32(-PK_LN2_LO));
    float32x4_t p = vdupq_n_f32(PK_EXP_C6);
    p = vfmaq_f32(vdupq_n_f32(PK_EXP_C5), p, r);
    p = vfmaq_f32(vdupq_n_f32(PK_EXP_C4), p, r);
    p = vfmaq_f32(vdupq_n_f32(PK_EXP_C3), p, r);
    p = vfmaq_f32(vdupq_n_f32(PK_EXP_C2), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
    int32x4_t e = vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(n), vdupq_n_s32(127)), 23);
    return vmulq_f32(p, vreinterpretq_f32_s32(e));
}

static inline float32x4_t v_sigmoid(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    return vdivq_f32(one, vaddq_f32(one, v_exp(vnegq_f32(x))));
}

/* both of pk_tanhf's branches, and the lanes take the one the scalar would */
static inline float32x4_t v_tanh(float32x4_t x) {
    float32x4_t a = vabsq_f32(x);
    float32x4_t x2 = vmulq_f32(x, x);
    float32x4_t p = vdupq_n_f32(PK_TANH_T4);
    p = vfmaq_f32(vdupq_n_f32(PK_TANH_T3), p, x2);
    p = vfmaq_f32(vdupq_n_f32(PK_TANH_T2), p, x2);
    p = vfmaq_f32(vdupq_n_f32(PK_TANH_T1), p, x2);
    p = vfmaq_f32(vdupq_n_f32(PK_TANH_T0), p, x2);
    float32x4_t small = vfmaq_f32(x, vmulq_f32(x, x2), p);
    float32x4_t e = v_exp(vmulq_f32(a, vdupq_n_f32(2.0f)));
    float32x4_t one = vdupq_n_f32(1.0f);
    float32x4_t big = vsubq_f32(one, vdivq_f32(vdupq_n_f32(2.0f), vaddq_f32(e, one)));
    big = vbslq_f32(vdupq_n_u32(0x80000000u), x, big);               /* copysignf */
    return vbslq_f32(vcltq_f32(a, vdupq_n_f32(PK_TANH_X0)), small, big);
}

/* x * sigmoid(x), as ref's pk_k_silu */
static inline float32x4_t v_silu(float32x4_t x) { return vmulq_f32(x, v_sigmoid(x)); }

/* pk_erff's three outcomes in every lane, and each lane takes the one the
 * scalar's branches would: below 1, from 1 to 4, and beyond, where a NaN
 * goes too (FCMGT is false for it). VBSL on the sign bit is copysignf. */
static inline float32x4_t v_erf(float32x4_t x) {
    const float32x4_t one = vdupq_n_f32(1.0f);
    const uint32x4_t sign = vdupq_n_u32(0x80000000u);
    float32x4_t a = vabsq_f32(x);
    float32x4_t s = vmulq_f32(x, x);
    float32x4_t q = vdupq_n_f32(PK_ERF_Q6);
    q = vfmaq_f32(vdupq_n_f32(PK_ERF_Q5), q, s);
    q = vfmaq_f32(vdupq_n_f32(PK_ERF_Q4), q, s);
    q = vfmaq_f32(vdupq_n_f32(PK_ERF_Q3), q, s);
    q = vfmaq_f32(vdupq_n_f32(PK_ERF_Q2), q, s);
    q = vfmaq_f32(vdupq_n_f32(PK_ERF_Q1), q, s);
    q = vfmaq_f32(vdupq_n_f32(PK_ERF_Q0), q, s);
    float32x4_t below = vfmaq_f32(x, x, q);
    float32x4_t t = vsubq_f32(a, one);
    float32x4_t g = vdupq_n_f32(PK_ERF_G9);
    g = vfmaq_f32(vdupq_n_f32(PK_ERF_G8), g, t);
    g = vfmaq_f32(vdupq_n_f32(PK_ERF_G7), g, t);
    g = vfmaq_f32(vdupq_n_f32(PK_ERF_G6), g, t);
    g = vfmaq_f32(vdupq_n_f32(PK_ERF_G5), g, t);
    g = vfmaq_f32(vdupq_n_f32(PK_ERF_G4), g, t);
    g = vfmaq_f32(vdupq_n_f32(PK_ERF_G3), g, t);
    g = vfmaq_f32(vdupq_n_f32(PK_ERF_G2), g, t);
    g = vfmaq_f32(vdupq_n_f32(PK_ERF_G1), g, t);
    g = vfmaq_f32(vdupq_n_f32(PK_ERF_G0), g, t);
    float32x4_t mid = vbslq_f32(sign, x, vsubq_f32(one, v_exp(vnegq_f32(g))));
    float32x4_t r = vbslq_f32(vcltq_f32(a, vdupq_n_f32(4.0f)), mid, vbslq_f32(sign, x, one));
    return vbslq_f32(vcltq_f32(a, one), below, r);
}

/* x * 0.5 * (1 + erf(x * sqrt(1/2))), ref's k_gelu in its order */
static inline float32x4_t v_gelu(float32x4_t x) {
    float32x4_t e = v_erf(vmulq_f32(x, vdupq_n_f32(PK_SQRT1_2F)));
    return vmulq_f32(vmulq_f32(x, vdupq_n_f32(0.5f)), vaddq_f32(vdupq_n_f32(1.0f), e));
}

/* PK_LANES' reduction: sixteen lanes in four vectors, combined as ref's
 * acc[i] += acc[i + h] for h = 8, 4, 2, 1 */
static inline float lanes_sum(float32x4_t a0, float32x4_t a1, float32x4_t a2, float32x4_t a3) {
    a0 = vaddq_f32(a0, a2);                          /* h = 8 */
    a1 = vaddq_f32(a1, a3);
    a0 = vaddq_f32(a0, a1);                          /* h = 4 */
    float32x2_t s = vadd_f32(vget_low_f32(a0), vget_high_f32(a0));   /* h = 2 */
    return vget_lane_f32(s, 0) + vget_lane_f32(s, 1);                /* h = 1 */
}

/* ------------------------------------------------------- int8 products --- */

static void k_quantize(pk_act *a, const float *x, size_t xs) {
    const uint32_t nb = a->n / a->qb;
    for (uint32_t t = 0; t < a->T; t++)
        for (uint32_t b = 0; b < nb; b++) {
            const float *v = x + t * xs + (size_t)b * a->qb;
            int8_t *q = a->q + (size_t)t * a->n + (size_t)b * a->qb;
            float32x4_t m = vdupq_n_f32(0.0f);
            uint32x4_t bad = vdupq_n_u32(0);
            for (uint32_t i = 0; i < a->qb; i += 4) {
                float32x4_t z = vld1q_f32(v + i);
                bad = vorrq_u32(bad, vmvnq_u32(vceqq_f32(z, z)));
                m = vmaxnmq_f32(m, vabsq_f32(z));
            }
            float amax = vmaxnmvq_f32(m);
            if (vmaxvq_u32(bad) || !isfinite(amax) || amax < 0x1p-121f) {   /* ref's test */
                a->d[(size_t)t * nb + b] = 0;
                memset(q, 0, a->qb);
                continue;
            }
            a->d[(size_t)t * nb + b] = amax / 127.0f;
            float32x4_t id = vdupq_n_f32(127.0f / amax);
            for (uint32_t i = 0; i < a->qb; i += 16) {
                int32x4_t q0 = vcvtq_s32_f32(vrndnq_f32(vmulq_f32(vld1q_f32(v + i), id)));
                int32x4_t q1 = vcvtq_s32_f32(vrndnq_f32(vmulq_f32(vld1q_f32(v + i + 4), id)));
                int32x4_t q2 = vcvtq_s32_f32(vrndnq_f32(vmulq_f32(vld1q_f32(v + i + 8), id)));
                int32x4_t q3 = vcvtq_s32_f32(vrndnq_f32(vmulq_f32(vld1q_f32(v + i + 12), id)));
                int16x8_t h0 = vcombine_s16(vmovn_s32(q0), vmovn_s32(q1));
                int16x8_t h1 = vcombine_s16(vmovn_s32(q2), vmovn_s32(q3));
                vst1q_s8(q + i, vcombine_s8(vmovn_s16(h0), vmovn_s16(h1)));
            }
        }
}

/* One tile of the int8 product: 8 rows (half a panel: vectors h and h+1 of
 * each group's four) by NC columns, every block of qb inputs taken in
 * chunks of 16 (four groups), its integer sums turned into the float
 * accumulators by one fused multiply-add per block, as ref's chain.
 *
 * With SDOT a chunk is, per column, one 16-byte load of the activations and
 * eight SDOTs by lane against the eight weight vectors. Without it, a pair
 * of groups is SMULL/SMLAL into 16 bits (two products, at most 2 * 127^2,
 * which fits) and SADALP into 32, leaving each row's sum in two lanes that
 * a pairwise add joins at the block's end. The activation's four bytes are
 * replicated across all sixteen (rep4), so the high half of a weight vector
 * goes to SMULL2/SMLAL2 as it stands rather than being moved down first. */

/* Columns a tile takes. Four with SDOT, which needs 8 int and 8 float
 * accumulators for them; three on ARMv8.0, whose four vectors of pairwise
 * sums a column take 12 int accumulators at three columns, where four
 * columns' 16 spill (CLIMB.md, 2026-10-20, H1). */
#ifdef PK_NEON_DOTPROD
#define PK_Q8_NC 4
#else
#ifndef PK_Q8_NC_V80
#define PK_Q8_NC_V80 3
#endif
#define PK_Q8_NC PK_Q8_NC_V80
#endif

/* four activation bytes, replicated across a vector: gcc 14 makes this
 * `ldr s` + `dup`, which the A53 runs 11% faster than one LD1R (CLIMB.md,
 * 2026-10-20, H2) */
static inline int8x16_t rep4(const int8_t *p) {
    int32_t v;
    memcpy(&v, p, 4);
    return vreinterpretq_s8_s32(vdupq_n_s32(v));
}

#ifndef PK_NEON_DOTPROD
/* One step of the ARMv8.0 tile: a pair of groups, 8 inputs, for NC columns
 * at g (group k/4 of the half panel) and x[c] + k. A block's first step
 * writes the accumulators with SADDLP; the others add to them with SADALP.
 * Zeroing twelve accumulators and adding was twelve moves a block, and
 * this way the same sums cost none (CLIMB.md, 2026-10-20, H8). */
static inline __attribute__((always_inline))
void q8_step_v80(const int8_t *g, const int8_t *const *x, uint32_t k, int32x4_t s[4][4],
                 const int NC, const int first) {
    int8x16_t wa = vld1q_s8(g), wb = vld1q_s8(g + 16);          /* group k/4 */
    int8x16_t wc = vld1q_s8(g + 64), wd = vld1q_s8(g + 80);     /* group k/4 + 1 */
    for (int c = 0; c < NC; c++) {
        int8x16_t x0 = rep4(x[c] + k), x1 = rep4(x[c] + k + 4);
        int16x8_t p0 = vmull_s8(vget_low_s8(wa), vget_low_s8(x0));
        int16x8_t p1 = vmull_high_s8(wa, x0);
        int16x8_t p2 = vmull_s8(vget_low_s8(wb), vget_low_s8(x0));
        int16x8_t p3 = vmull_high_s8(wb, x0);
        p0 = vmlal_s8(p0, vget_low_s8(wc), vget_low_s8(x1));
        p1 = vmlal_high_s8(p1, wc, x1);
        p2 = vmlal_s8(p2, vget_low_s8(wd), vget_low_s8(x1));
        p3 = vmlal_high_s8(p3, wd, x1);
        if (first) {
            s[c][0] = vpaddlq_s16(p0);
            s[c][1] = vpaddlq_s16(p1);
            s[c][2] = vpaddlq_s16(p2);
            s[c][3] = vpaddlq_s16(p3);
        } else {
            s[c][0] = vpadalq_s16(s[c][0], p0);
            s[c][1] = vpadalq_s16(s[c][1], p1);
            s[c][2] = vpadalq_s16(s[c][2], p2);
            s[c][3] = vpadalq_s16(s[c][3], p3);
        }
    }
}

/* The 3-column tile's blocks at 32 inputs, which is every product in the
 * encoder, as one loop of assembly: in C the step's order is the
 * compiler's, and gcc's generic order (the release build's) is its A53
 * order, which takes the A72 44.0 cycles a step against its own 36.5; the
 * A53 takes 3% longer in the A72's. The order below came from probes on
 * both cores (backend/neon/CLIMB.md, 2026-10-28): 148 cycles a block on
 * the A72 and 273 on the A53, each within 0.4% of the best order measured
 * on that core. Against the C step it takes 19% off a Pi 4's run under
 * gcc 12 and 25% under clang 21, and 4.7% off a Pi 3's at its full clock
 * (the same file, the results of 2026-10-28).
 *
 * A block is twelve units, unit u column u % 3 of step u / 3 (8 inputs):
 * its 8 multiplies of the step's weights v0-v3 (rows 0-3 and 4-7 of
 * groups k/4 and k/4 + 1) by its activation pair a, b (the column's first
 * 4 inputs across a, the next 4 across b) into int16 sums t0-t3, two
 * products each. The unit before's four pairwise adds into its column's
 * int32 sums (SADDLP in a block's first step, SADALP after) sit among the
 * multiplies, and the unit loads the next unit's 8 bytes of activations
 * into the b register of the other pair and DUPs them across it. A step's
 * third unit loads the next step's weights after its 4th and 8th
 * multiplies. Each block's finish - each column's int32 pairs added
 * (ADDP), made floats and added to its floats times the block's scale
 * (FMLA by element: fused, as the C tile's vfmaq_f32), the C tile's
 * operations in its order - is spread over the next block's first three
 * units, whose activations and weights the block's last unit loads: so
 * the loop is block 0's first three units, nb - 1 rounds of units 3-11
 * and the next block's 0-2, and the last block's 3-11 and finish, and no
 * load reaches past the tile's last block.
 *
 * Registers: v0-v3 the weights; v4/v5 and v6/v7 the activation pairs,
 * unit u's pair u % 2; v8-v13 the int16 sums, unit u's j-th in
 * v8 + (j - u) mod 6, which comes back every 12 units and which the order
 * allows, each unit's j-th SMULL coming after its (j - 1)-th add of the
 * unit before; v14-v25 the int32 sums, column c's j-th in v14 + 4c + j;
 * v26-v31 the floats, column c's two in v26 + 2c and v27 + 2c. The finish
 * works in place: sums 0 and 2 take the ADDPs and become floats, sum 1
 * the block's scale. */

/* one unit, in the order L S M M S S M S M M M A M M B: l loads the next
 * unit's activations, s0-s3 are the unit before's adds, da and db the next
 * unit's DUPs, and e1-e8 follow the multiplies */
#define Q8V_UNIT(t0, t1, t2, t3, a, b, s0, s1, s2, s3, l, da, db,            \
                 e1, e2, e3, e4, e5, e6, e7, e8)                             \
    l s0                                                                     \
    "smull v" t0 ".8h, v0.8b, v" a ".8b\n\t" e1                              \
    "smull2 v" t1 ".8h, v0.16b, v" a ".16b\n\t" e2                           \
    s1 s2                                                                    \
    "smull v" t2 ".8h, v1.8b, v" a ".8b\n\t" e3                              \
    s3                                                                       \
    "smull2 v" t3 ".8h, v1.16b, v" a ".16b\n\t" e4                           \
    "smlal v" t0 ".8h, v2.8b, v" b ".8b\n\t" e5                              \
    "smlal2 v" t1 ".8h, v2.16b, v" b ".16b\n\t" e6                           \
    da                                                                       \
    "smlal v" t2 ".8h, v3.8b, v" b ".8b\n\t" e7                              \
    "smlal2 v" t3 ".8h, v3.16b, v" b ".16b\n\t" e8                           \
    db

/* int16 sum t's pairs added into int32 sum s: op saddlp or sadalp */
#define Q8V_ADD(op, s, t) op " v" s ".4s, v" t ".8h\n\t"
/* 8 bytes of a column's activations at x + o into b, and lane l of b
 * across v */
#define Q8V_LDD(b, x, o) "ldr d" b ", [%[" x "], #" o "]\n\t"
#define Q8V_DUP(v, b, l) "dup v" v ".4s, v" b ".s[" l "]\n\t"
/* two weight vectors at g + o */
#define Q8V_LDW(v, w, o) "ldp q" v ", q" w ", [%[g], #" o "]\n\t"
/* the finish of a column: its int32 sums s and t's pairs added into s; s
 * made floats; the block's scale from d into s1; float f plus s times it */
#define Q8V_ADDP(s, t) "addp v" s ".4s, v" s ".4s, v" t ".4s\n\t"
#define Q8V_SCVTF(s) "scvtf v" s ".4s, v" s ".4s\n\t"
#define Q8V_SCALE(s1, d) "ldr s" s1 ", [%[" d "]], #4\n\t"
#define Q8V_FMLA(f, s, s1) "fmla v" f ".4s, v" s ".4s, v" s1 ".s[0]\n\t"

/* The loops are asm strings of about 11 and 19 KB, past the 4095
 * characters C11 requires a compiler to take in a literal, which clang's
 * -Wpedantic points out; gcc and clang take them whole. */
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
#endif

/* The loops' parts. The tile's floats loaded, then its first block's first
 * weights and words, and its units 0-2: a block's first step's adds are
 * SADDLP, and unit 0 has no unit before it. */
#define Q8V_HEAD                                                                         \
    "ld1 {v26.4s, v27.4s, v28.4s, v29.4s}, [%[f]]\n\t"                                   \
    "ldp q30, q31, [%[f], #64]\n\t"                                                      \
    Q8V_LDW("0", "1", "0") Q8V_LDW("2", "3", "64")                                       \
    Q8V_LDD("5", "x0", "0") Q8V_DUP("4", "5", "0") Q8V_DUP("5", "5", "1")                \
    /* unit 0: column 0 of step 0 */                                                     \
    Q8V_UNIT("8", "9", "10", "11", "4", "5",                                             \
             "", "",                                                                     \
             "", "",                                                                     \
             Q8V_LDD("7", "x1", "0"), Q8V_DUP("6", "7", "0"), Q8V_DUP("7", "7", "1"),    \
             "", "", "", "", "", "", "", "")                                             \
    /* unit 1: column 1 of step 0 */                                                     \
    Q8V_UNIT("13", "8", "9", "10", "6", "7",                                             \
             Q8V_ADD("saddlp", "14", "8"), Q8V_ADD("saddlp", "15", "9"),                 \
             Q8V_ADD("saddlp", "16", "10"), Q8V_ADD("saddlp", "17", "11"),               \
             Q8V_LDD("5", "x2", "0"), Q8V_DUP("4", "5", "0"), Q8V_DUP("5", "5", "1"),    \
             "", "", "", "", "", "", "", "")                                             \
    /* unit 2: column 2 of step 0 */                                                     \
    Q8V_UNIT("12", "13", "8", "9", "4", "5",                                             \
             Q8V_ADD("saddlp", "18", "13"), Q8V_ADD("saddlp", "19", "8"),                \
             Q8V_ADD("saddlp", "20", "9"), Q8V_ADD("saddlp", "21", "10"),                \
             Q8V_LDD("7", "x0", "8"), Q8V_DUP("6", "7", "0"), Q8V_DUP("7", "7", "1"),    \
             "", "", "", Q8V_LDW("0", "1", "128"), "", "", "", Q8V_LDW("2", "3", "192"))

/* Units 3-11 of 32 inputs: unit 3's adds (unit 2's) are op3, SADDLP in a
 * block's first 32 and SADALP after; unit 11 loads the next 32's first
 * words (l11, its DUPs da11 and db11) and weights (w11a, w11b), or, in the
 * tile's last, nothing. */
#define Q8V_UNITS3_11(op3, l11, da11, db11, w11a, w11b)                                  \
    /* unit 3: column 0 of step 1 */                                                     \
    Q8V_UNIT("11", "12", "13", "8", "6", "7",                                            \
             Q8V_ADD(op3, "22", "12"), Q8V_ADD(op3, "23", "13"),                         \
             Q8V_ADD(op3, "24", "8"), Q8V_ADD(op3, "25", "9"),                           \
             Q8V_LDD("5", "x1", "8"), Q8V_DUP("4", "5", "0"), Q8V_DUP("5", "5", "1"),    \
             "", "", "", "", "", "", "", "")                                             \
    /* unit 4: column 1 of step 1 */                                                     \
    Q8V_UNIT("10", "11", "12", "13", "4", "5",                                           \
             Q8V_ADD("sadalp", "14", "11"), Q8V_ADD("sadalp", "15", "12"),               \
             Q8V_ADD("sadalp", "16", "13"), Q8V_ADD("sadalp", "17", "8"),                \
             Q8V_LDD("7", "x2", "8"), Q8V_DUP("6", "7", "0"), Q8V_DUP("7", "7", "1"),    \
             "", "", "", "", "", "", "", "")                                             \
    /* unit 5: column 2 of step 1 */                                                     \
    Q8V_UNIT("9", "10", "11", "12", "6", "7",                                            \
             Q8V_ADD("sadalp", "18", "10"), Q8V_ADD("sadalp", "19", "11"),               \
             Q8V_ADD("sadalp", "20", "12"), Q8V_ADD("sadalp", "21", "13"),               \
             Q8V_LDD("5", "x0", "16"), Q8V_DUP("4", "5", "0"), Q8V_DUP("5", "5", "1"),   \
             "", "", "", Q8V_LDW("0", "1", "256"), "", "", "", Q8V_LDW("2", "3", "320")) \
    /* unit 6: column 0 of step 2 */                                                     \
    Q8V_UNIT("8", "9", "10", "11", "4", "5",                                             \
             Q8V_ADD("sadalp", "22", "9"), Q8V_ADD("sadalp", "23", "10"),                \
             Q8V_ADD("sadalp", "24", "11"), Q8V_ADD("sadalp", "25", "12"),               \
             Q8V_LDD("7", "x1", "16"), Q8V_DUP("6", "7", "0"), Q8V_DUP("7", "7", "1"),   \
             "", "", "", "", "", "", "", "")                                             \
    /* unit 7: column 1 of step 2 */                                                     \
    Q8V_UNIT("13", "8", "9", "10", "6", "7",                                             \
             Q8V_ADD("sadalp", "14", "8"), Q8V_ADD("sadalp", "15", "9"),                 \
             Q8V_ADD("sadalp", "16", "10"), Q8V_ADD("sadalp", "17", "11"),               \
             Q8V_LDD("5", "x2", "16"), Q8V_DUP("4", "5", "0"), Q8V_DUP("5", "5", "1"),   \
             "", "", "", "", "", "", "", "")                                             \
    /* unit 8: column 2 of step 2 */                                                     \
    Q8V_UNIT("12", "13", "8", "9", "4", "5",                                             \
             Q8V_ADD("sadalp", "18", "13"), Q8V_ADD("sadalp", "19", "8"),                \
             Q8V_ADD("sadalp", "20", "9"), Q8V_ADD("sadalp", "21", "10"),                \
             Q8V_LDD("7", "x0", "24"), Q8V_DUP("6", "7", "0"), Q8V_DUP("7", "7", "1"),   \
             "", "", "", Q8V_LDW("0", "1", "384"), "", "", "", Q8V_LDW("2", "3", "448")) \
    /* unit 9: column 0 of step 3 */                                                     \
    Q8V_UNIT("11", "12", "13", "8", "6", "7",                                            \
             Q8V_ADD("sadalp", "22", "12"), Q8V_ADD("sadalp", "23", "13"),               \
             Q8V_ADD("sadalp", "24", "8"), Q8V_ADD("sadalp", "25", "9"),                 \
             Q8V_LDD("5", "x1", "24"), Q8V_DUP("4", "5", "0"), Q8V_DUP("5", "5", "1"),   \
             "", "", "", "", "", "", "", "")                                             \
    /* unit 10: column 1 of step 3 */                                                    \
    Q8V_UNIT("10", "11", "12", "13", "4", "5",                                           \
             Q8V_ADD("sadalp", "14", "11"), Q8V_ADD("sadalp", "15", "12"),               \
             Q8V_ADD("sadalp", "16", "13"), Q8V_ADD("sadalp", "17", "8"),                \
             Q8V_LDD("7", "x2", "24"), Q8V_DUP("6", "7", "0"), Q8V_DUP("7", "7", "1"),   \
             "", "", "", "", "", "", "", "")                                             \
    /* unit 11: column 2 of step 3 */                                                    \
    Q8V_UNIT("9", "10", "11", "12", "6", "7",                                            \
             Q8V_ADD("sadalp", "18", "10"), Q8V_ADD("sadalp", "19", "11"),               \
             Q8V_ADD("sadalp", "20", "12"), Q8V_ADD("sadalp", "21", "13"),               \
             l11, da11, db11,                                                            \
             "", "", "", w11a, "", "", "", w11b)

/* units 3-11 with unit 11 loading the next 32 inputs' first words and
 * weights, or nothing; and the pointers stepped to the next 32 */
#define Q8V_UNITS3_11_NEXT(op3)                                                          \
    Q8V_UNITS3_11(op3, Q8V_LDD("5", "x0", "32"), Q8V_DUP("4", "5", "0"),                 \
                  Q8V_DUP("5", "5", "1"), Q8V_LDW("0", "1", "512"), Q8V_LDW("2", "3", "576"))
#define Q8V_UNITS3_11_LAST(op3) Q8V_UNITS3_11(op3, "", "", "", "", "")
#define Q8V_STEP32                                                                       \
    "add %[g], %[g], #512\n\t" "add %[x0], %[x0], #32\n\t"                               \
    "add %[x1], %[x1], #32\n\t" "add %[x2], %[x2], #32\n\t"

/* Units 0-2 of a block's second 32 inputs (blocks of 64): unit 0 takes unit
 * 11's adds, and every add is SADALP, into the sums the first 32 left. */
#define Q8V_HALF                                                                         \
    /* unit 0: column 0 of step 0 */                                                     \
    Q8V_UNIT("8", "9", "10", "11", "4", "5",                                             \
             Q8V_ADD("sadalp", "22", "9"), Q8V_ADD("sadalp", "23", "10"),                \
             Q8V_ADD("sadalp", "24", "11"), Q8V_ADD("sadalp", "25", "12"),               \
             Q8V_LDD("7", "x1", "0"), Q8V_DUP("6", "7", "0"), Q8V_DUP("7", "7", "1"),    \
             "", "", "", "", "", "", "", "")                                             \
    /* unit 1: column 1 of step 0 */                                                     \
    Q8V_UNIT("13", "8", "9", "10", "6", "7",                                             \
             Q8V_ADD("sadalp", "14", "8"), Q8V_ADD("sadalp", "15", "9"),                 \
             Q8V_ADD("sadalp", "16", "10"), Q8V_ADD("sadalp", "17", "11"),               \
             Q8V_LDD("5", "x2", "0"), Q8V_DUP("4", "5", "0"), Q8V_DUP("5", "5", "1"),    \
             "", "", "", "", "", "", "", "")                                             \
    /* unit 2: column 2 of step 0 */                                                     \
    Q8V_UNIT("12", "13", "8", "9", "4", "5",                                             \
             Q8V_ADD("sadalp", "18", "13"), Q8V_ADD("sadalp", "19", "8"),                \
             Q8V_ADD("sadalp", "20", "9"), Q8V_ADD("sadalp", "21", "10"),                \
             Q8V_LDD("7", "x0", "8"), Q8V_DUP("6", "7", "0"), Q8V_DUP("7", "7", "1"),    \
             "", "", "", Q8V_LDW("0", "1", "128"), "", "", "", Q8V_LDW("2", "3", "192"))

/* Units 0-2 of the next block, with the block's finish: column 0's before
 * unit 1's SADDLPs reuse its sums, column 1's before unit 2's, column 2's
 * after unit 0's SADALPs complete it and before unit 3's */
#define Q8V_NEXT_FINISH                                                                  \
    /* unit 0: column 0 of step 0 */                                                     \
    Q8V_UNIT("8", "9", "10", "11", "4", "5",                                             \
             Q8V_ADD("sadalp", "22", "9"), Q8V_ADD("sadalp", "23", "10"),                \
             Q8V_ADD("sadalp", "24", "11"), Q8V_ADD("sadalp", "25", "12"),               \
             Q8V_LDD("7", "x1", "0"), Q8V_DUP("6", "7", "0"), Q8V_DUP("7", "7", "1"),    \
             Q8V_ADDP("14", "15"), Q8V_ADDP("16", "17"), Q8V_SCVTF("14"), Q8V_SCVTF("16"), Q8V_SCALE("15", "d0"), Q8V_FMLA("26", "14", "15"), Q8V_FMLA("27", "16", "15"), Q8V_ADDP("18", "19")) \
    /* unit 1: column 1 of step 0 */                                                     \
    Q8V_UNIT("13", "8", "9", "10", "6", "7",                                             \
             Q8V_ADD("saddlp", "14", "8"), Q8V_ADD("saddlp", "15", "9"),                 \
             Q8V_ADD("saddlp", "16", "10"), Q8V_ADD("saddlp", "17", "11"),               \
             Q8V_LDD("5", "x2", "0"), Q8V_DUP("4", "5", "0"), Q8V_DUP("5", "5", "1"),    \
             Q8V_ADDP("20", "21"), Q8V_SCVTF("18"), Q8V_SCVTF("20"), Q8V_SCALE("19", "d1"), Q8V_FMLA("28", "18", "19"), Q8V_FMLA("29", "20", "19"), Q8V_ADDP("22", "23"), Q8V_ADDP("24", "25")) \
    /* unit 2: column 2 of step 0 */                                                     \
    Q8V_UNIT("12", "13", "8", "9", "4", "5",                                             \
             Q8V_ADD("saddlp", "18", "13"), Q8V_ADD("saddlp", "19", "8"),                \
             Q8V_ADD("saddlp", "20", "9"), Q8V_ADD("saddlp", "21", "10"),                \
             Q8V_LDD("7", "x0", "8"), Q8V_DUP("6", "7", "0"), Q8V_DUP("7", "7", "1"),    \
             Q8V_SCVTF("22"), Q8V_SCVTF("24"), Q8V_SCALE("23", "d2"), Q8V_LDW("0", "1", "128") Q8V_FMLA("30", "22", "23"), Q8V_FMLA("31", "24", "23"), "", "", Q8V_LDW("2", "3", "192"))

/* The last unit's adds and the tile's last finish, and its floats stored */
#define Q8V_TAIL                                                                         \
    Q8V_ADD("sadalp", "22", "9") Q8V_ADDP("14", "15") Q8V_ADD("sadalp", "23", "10")      \
    Q8V_ADDP("16", "17") Q8V_SCVTF("14") Q8V_ADD("sadalp", "24", "11")                   \
    Q8V_ADDP("18", "19") Q8V_ADD("sadalp", "25", "12") Q8V_ADDP("20", "21")              \
    Q8V_SCVTF("16") Q8V_SCVTF("18") Q8V_SCALE("15", "d0")                                \
    Q8V_SCVTF("20") Q8V_FMLA("26", "14", "15") Q8V_FMLA("27", "16", "15")                \
    Q8V_SCALE("19", "d1") Q8V_ADDP("22", "23") Q8V_ADDP("24", "25")                      \
    Q8V_FMLA("28", "18", "19") Q8V_FMLA("29", "20", "19") Q8V_SCVTF("22")                \
    Q8V_SCVTF("24") Q8V_SCALE("23", "d2") Q8V_FMLA("30", "22", "23")                     \
    Q8V_FMLA("31", "24", "23")                                                           \
    "st1 {v26.4s, v27.4s, v28.4s, v29.4s}, [%[f]]\n\t"                                   \
    "stp q30, q31, [%[f], #64]\n\t"

/* the loop's head on a 64-byte line, but on Windows (the neon-dp loop's
 * comment says why) */
#ifndef _WIN32
#define Q8V_ALIGN ".p2align 6\n"
#else
#define Q8V_ALIGN
#endif

/* nb blocks from g (the half panel's weights), x[c] (each column's int8
 * activations) and d[c] (its scales), into f (each column's 8 floats) */
static inline __attribute__((always_inline))
void q8_blocks3_qb32(float f[24], const int8_t *g, const int8_t *const *x,
                     const float *const *d, uint32_t nb) {
    const int8_t *x0 = x[0], *x1 = x[1], *x2 = x[2];
    const float *d0 = d[0], *d1 = d[1], *d2 = d[2];
    __asm__ volatile(
        Q8V_HEAD
        "subs %w[nb], %w[nb], #1\n\t"
        "b.eq 2f\n"
        Q8V_ALIGN
        "1:\n\t"
        /* units 3-11 of block b; unit 11 loads block b + 1's first weights and words */
        Q8V_UNITS3_11_NEXT("saddlp")
        Q8V_STEP32
        /* units 0-2 of block b + 1, with block b's finish */
        Q8V_NEXT_FINISH
        "subs %w[nb], %w[nb], #1\n\t"
        "b.ne 1b\n"
        "2:\n\t"
        /* units 3-11 of the last block, and its finish */
        Q8V_UNITS3_11_LAST("saddlp")
        Q8V_TAIL
        : [g] "+r"(g), [x0] "+r"(x0), [x1] "+r"(x1), [x2] "+r"(x2),
          [d0] "+r"(d0), [d1] "+r"(d1), [d2] "+r"(d2), [nb] "+r"(nb)
        : [f] "r"(f)
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
          "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

/* The same tile's blocks at 64 inputs, the fast mode's
 * (pk_asr_set_fast_mode), as the loop above with two of its blocks' units
 * to a block and the finish after the second: the first 32 inputs' units
 * 3-11 as a block of 32's, then the second 32's units 0-2 with no finish to
 * carry and their adds into the sums the first left (Q8V_HALF), and its
 * units 3-11 with unit 3's adds SADALP too. The pointers step 32 inputs at
 * a time, 512 bytes of weights, so that each 32's offsets are a block of
 * 32's: the next block's weights would be 1024 bytes on, past the 1008 an
 * LDP's offset reaches. A row's sum at the finish is 64 products of at most
 * 127 x 127, under the 2^24 that SCVTF takes exactly, as the C tile's. */
static inline __attribute__((always_inline))
void q8_blocks3_qb64(float f[24], const int8_t *g, const int8_t *const *x,
                     const float *const *d, uint32_t nb) {
    const int8_t *x0 = x[0], *x1 = x[1], *x2 = x[2];
    const float *d0 = d[0], *d1 = d[1], *d2 = d[2];
    __asm__ volatile(
        Q8V_HEAD
        "subs %w[nb], %w[nb], #1\n\t"
        "b.eq 2f\n"
        Q8V_ALIGN
        "1:\n\t"
        /* block b's first 32: units 3-11; unit 11 loads the second 32's first */
        Q8V_UNITS3_11_NEXT("saddlp")
        Q8V_STEP32
        /* its second 32, unit 11 loading block b + 1's first */
        Q8V_HALF
        Q8V_UNITS3_11_NEXT("sadalp")
        Q8V_STEP32
        /* units 0-2 of block b + 1, with block b's finish */
        Q8V_NEXT_FINISH
        "subs %w[nb], %w[nb], #1\n\t"
        "b.ne 1b\n"
        "2:\n\t"
        /* the last block's first 32, then its second 32, and its finish */
        Q8V_UNITS3_11_NEXT("saddlp")
        Q8V_STEP32
        Q8V_HALF
        Q8V_UNITS3_11_LAST("sadalp")
        Q8V_TAIL
        : [g] "+r"(g), [x0] "+r"(x0), [x1] "+r"(x1), [x2] "+r"(x2),
          [d0] "+r"(d0), [d1] "+r"(d1), [d2] "+r"(d2), [nb] "+r"(nb)
        : [f] "r"(f)
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
          "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#undef Q8V_HEAD
#undef Q8V_UNITS3_11
#undef Q8V_UNITS3_11_NEXT
#undef Q8V_UNITS3_11_LAST
#undef Q8V_STEP32
#undef Q8V_HALF
#undef Q8V_NEXT_FINISH
#undef Q8V_TAIL
#undef Q8V_ALIGN
#undef Q8V_UNIT
#undef Q8V_ADD
#undef Q8V_LDD
#undef Q8V_DUP
#undef Q8V_LDW
#undef Q8V_ADDP
#undef Q8V_SCVTF
#undef Q8V_SCALE
#undef Q8V_FMLA
#endif

#ifdef PK_NEON_DOTPROD
/* The 4-column tile's blocks at 32 inputs, which is every product in the
 * encoder, as one loop of assembly. A block is two chunks of 16 inputs, each
 * eight weight vectors (two LDPs a group of 4 inputs, 64 bytes apart) and
 * one activation vector a column, and 32 SDOTs by lane: each weight vector
 * against the four columns in turn, rows 0-3 of the half panel into v16,
 * v18, v20, v22 and rows 4-7 into v17, v19, v21, v23. Then the sums are
 * floats (SCVTF, exact: 32 products of at most 128 * 127) and each column's
 * two take one FMLA by element with its block's scale, v12 + c: the
 * fused multiply-add vfmaq_f32 is, so f's chain is the C tile's and ref's.
 * f[c][0] and f[c][1] are v24 + 2c and v25 + 2c, zero at the start.
 *
 * Each scale has a register of its own. Gathered into one register's lanes,
 * each lane's load waited on the one before, and the loop ran 1.1% slower
 * than clang 21's C and 4.5% slower than gcc 15's.
 *
 * Written out so that where the loop sits is not a compiler's to choose: a
 * build that put the C tile's loops 32 bytes along modulo 64 ran a Pi 5
 * 6 to 8% slower under clang 21 and gcc 15. A64's instructions are 4 bytes
 * whatever the registers, so the loop below is the same bytes under every
 * compiler, and its head is on a 64-byte line everywhere but Windows.
 * Against the C tile it ran a Pi 5's minute 4.8% faster under clang 21 and
 * 1.5% under gcc 15, its two builds within 0.4% of each other; a GB10's
 * X925s 2.3% faster under gcc 13 and level under clang 18; an M4 Pro 2.2%
 * faster (backend/neon-dp/CLIMB.md, 2026-10-27). */

/* weight vectors a (rows 0-3) and b (rows 4-7) against lane L of v8-v11 */
#define Q8_SDOT8(a, b, L)                                                  \
    "sdot v16.4s, v" a ".16b, v8.4b[" L "]\n\t"                           \
    "sdot v18.4s, v" a ".16b, v9.4b[" L "]\n\t"                           \
    "sdot v20.4s, v" a ".16b, v10.4b[" L "]\n\t"                          \
    "sdot v22.4s, v" a ".16b, v11.4b[" L "]\n\t"                          \
    "sdot v17.4s, v" b ".16b, v8.4b[" L "]\n\t"                           \
    "sdot v19.4s, v" b ".16b, v9.4b[" L "]\n\t"                           \
    "sdot v21.4s, v" b ".16b, v10.4b[" L "]\n\t"                          \
    "sdot v23.4s, v" b ".16b, v11.4b[" L "]\n\t"

/* 16 inputs: the four columns' activations, and the four groups' weights at
 * g + o0 .. g + o3 */
#define Q8_CHUNK(o0, o1, o2, o3)                                           \
    "ldr q8, [%[x0]], #16\n\t"                                             \
    "ldr q9, [%[x1]], #16\n\t"                                             \
    "ldr q10, [%[x2]], #16\n\t"                                            \
    "ldr q11, [%[x3]], #16\n\t"                                            \
    "ldp q0, q1, [%[g], #" o0 "]\n\t"                                      \
    "ldp q2, q3, [%[g], #" o1 "]\n\t"                                      \
    "ldp q4, q5, [%[g], #" o2 "]\n\t"                                      \
    "ldp q6, q7, [%[g], #" o3 "]\n\t"                                      \
    Q8_SDOT8("0", "1", "0") Q8_SDOT8("2", "3", "1")                        \
    Q8_SDOT8("4", "5", "2") Q8_SDOT8("6", "7", "3")

/* nb blocks from g (the half panel's weights), x[c] (each column's int8
 * activations) and d[c] (its scales), into f */
static inline __attribute__((always_inline))
void q8_blocks4_qb32(float32x4_t f[4][2], const int8_t *g, const int8_t *const *x,
                     const float *const *d, uint32_t nb) {
    const int8_t *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    const float *d0 = d[0], *d1 = d[1], *d2 = d[2], *d3 = d[3];
    float out[32], *o = out;
    __asm__ volatile(
        "movi v24.4s, #0\n\t" "movi v25.4s, #0\n\t" "movi v26.4s, #0\n\t" "movi v27.4s, #0\n\t"
        "movi v28.4s, #0\n\t" "movi v29.4s, #0\n\t" "movi v30.4s, #0\n\t" "movi v31.4s, #0\n\t"
        /* Not on Windows. Its Arm64 unwind records hold each function's
         * length, and llvm-mingw's clang 23.1 cannot work one out past an
         * alignment inside a function that saves registers: "Failed to
         * evaluate function length in SEH unwind info", from this or from
         * its own -falign-loops=16. There the loop lands where the linker
         * puts it: 16 bytes into a line in piquito-c.exe, on one in
         * tests/kcheck.exe. */
#ifndef _WIN32
        ".p2align 6\n"
#endif
        "1:\n\t"
        "movi v16.4s, #0\n\t" "movi v17.4s, #0\n\t" "movi v18.4s, #0\n\t" "movi v19.4s, #0\n\t"
        "movi v20.4s, #0\n\t" "movi v21.4s, #0\n\t" "movi v22.4s, #0\n\t" "movi v23.4s, #0\n\t"
        Q8_CHUNK("0", "64", "128", "192")
        Q8_CHUNK("256", "320", "384", "448")
        "add %[g], %[g], #512\n\t"
        "ldr s12, [%[d0]], #4\n\t"
        "ldr s13, [%[d1]], #4\n\t"
        "ldr s14, [%[d2]], #4\n\t"
        "ldr s15, [%[d3]], #4\n\t"
        "scvtf v16.4s, v16.4s\n\t" "scvtf v17.4s, v17.4s\n\t"
        "scvtf v18.4s, v18.4s\n\t" "scvtf v19.4s, v19.4s\n\t"
        "scvtf v20.4s, v20.4s\n\t" "scvtf v21.4s, v21.4s\n\t"
        "scvtf v22.4s, v22.4s\n\t" "scvtf v23.4s, v23.4s\n\t"
        "fmla v24.4s, v16.4s, v12.s[0]\n\t" "fmla v25.4s, v17.4s, v12.s[0]\n\t"
        "fmla v26.4s, v18.4s, v13.s[0]\n\t" "fmla v27.4s, v19.4s, v13.s[0]\n\t"
        "fmla v28.4s, v20.4s, v14.s[0]\n\t" "fmla v29.4s, v21.4s, v14.s[0]\n\t"
        "fmla v30.4s, v22.4s, v15.s[0]\n\t" "fmla v31.4s, v23.4s, v15.s[0]\n\t"
        "subs %w[nb], %w[nb], #1\n\t"
        "b.ne 1b\n\t"
        "st1 {v24.4s, v25.4s, v26.4s, v27.4s}, [%[o]], #64\n\t"
        "st1 {v28.4s, v29.4s, v30.4s, v31.4s}, [%[o]]\n\t"
        : [g] "+r"(g), [x0] "+r"(x0), [x1] "+r"(x1), [x2] "+r"(x2), [x3] "+r"(x3),
          [d0] "+r"(d0), [d1] "+r"(d1), [d2] "+r"(d2), [d3] "+r"(d3), [nb] "+r"(nb),
          [o] "+r"(o)
        :
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
          "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",
          "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
    for (int c = 0; c < 4; c++) {
        f[c][0] = vld1q_f32(out + 8 * c);
        f[c][1] = vld1q_f32(out + 8 * c + 4);
    }
}
#undef Q8_CHUNK
#undef Q8_SDOT8
#endif

#ifdef PK_NEON_A76
/* neon-dp-a76's tile: 16 rows by 2 columns, the whole panel, at 32 or 64
 * inputs a block. On the A76 it is faster than the 4-column tile in two
 * ways. That tile reads a half panel, 32 of each group's 64 bytes, so a
 * product too wide for L1 brings each line of its weights in twice; this
 * one uses the whole line the one time. And its sums become floats without
 * SCVTF, which the A76 issues on one of its two vector pipes, a Q form
 * every other cycle (Arm's Cortex-A76 Software Optimization Guide): each
 * sum starts at the bits of 12582912.0f, 0x4b400000, SDOT adds its
 * products to it as an integer, and FSUB, on either pipe, takes 12582912
 * off. A block's sum s is at most 64 products of 128 * 127, |s| <= 1040384
 * < 2^22, so 12582912 + s lies where floats are 1 apart: the bits are that
 * float's, and the difference is s exactly, SCVTF's float. The FMLA chain
 * after it, and the finish, are the C tile's, in its order. q8_cols takes
 * it rounding to nearest only (round_nearest says why).
 *
 * v0-v7 hold two groups of weights (a group is 4 inputs of the 16 rows, 64
 * bytes), v8 and v9 the columns' 16 inputs, v12 and v13 their blocks'
 * scales, v15 the constant; v16-v19 and v20-v23 are column 0's and 1's
 * integer sums (rows 0-3, 4-7, 8-11, 12-15), v24-v27 and v28-v31 their
 * floats. */

/* weight vectors a-d, a group's rows, against lane L of v8 and of v9 */
#define A76_SDOT8(a, b, c, d, L)                                           \
    "sdot v16.4s, v" a ".16b, v8.4b[" L "]\n\t"                           \
    "sdot v20.4s, v" a ".16b, v9.4b[" L "]\n\t"                           \
    "sdot v17.4s, v" b ".16b, v8.4b[" L "]\n\t"                           \
    "sdot v21.4s, v" b ".16b, v9.4b[" L "]\n\t"                           \
    "sdot v18.4s, v" c ".16b, v8.4b[" L "]\n\t"                           \
    "sdot v22.4s, v" c ".16b, v9.4b[" L "]\n\t"                           \
    "sdot v19.4s, v" d ".16b, v8.4b[" L "]\n\t"                           \
    "sdot v23.4s, v" d ".16b, v9.4b[" L "]\n\t"

/* 16 inputs: both columns' activations, and the four groups at g + o, the
 * second two loading as the first two multiply */
#define A76_CHUNK(o)                                                       \
    "ldr q8, [%[x0]], #16\n\t"                                             \
    "ldr q9, [%[x1]], #16\n\t"                                             \
    "ldp q0, q1, [%[g], #(" o ")]\n\t"                                     \
    "ldp q2, q3, [%[g], #(" o " + 32)]\n\t"                                \
    "ldp q4, q5, [%[g], #(" o " + 64)]\n\t"                                \
    "ldp q6, q7, [%[g], #(" o " + 96)]\n\t"                                \
    A76_SDOT8("0", "1", "2", "3", "0")                                     \
    "ldp q0, q1, [%[g], #(" o " + 128)]\n\t"                               \
    "ldp q2, q3, [%[g], #(" o " + 160)]\n\t"                               \
    A76_SDOT8("4", "5", "6", "7", "1")                                     \
    "ldp q4, q5, [%[g], #(" o " + 192)]\n\t"                               \
    "ldp q6, q7, [%[g], #(" o " + 224)]\n\t"                               \
    A76_SDOT8("0", "1", "2", "3", "2")                                     \
    A76_SDOT8("4", "5", "6", "7", "3")

/* the loop's head on a 64-byte line, but on Windows (q8_blocks4_qb32's
 * comment says why) */
#ifndef _WIN32
#define A76_ALIGN ".p2align 6\n"
#else
#define A76_ALIGN
#endif

/* the constant, the floats at zero, and each block's sums at the constant */
#define A76_HEAD                                                           \
    "movi v15.4s, #0x4b, lsl #24\n\t"                                      \
    "orr v15.4s, #0x40, lsl #16\n\t"                                       \
    "movi v24.4s, #0\n\t" "movi v25.4s, #0\n\t" "movi v26.4s, #0\n\t"     \
    "movi v27.4s, #0\n\t" "movi v28.4s, #0\n\t" "movi v29.4s, #0\n\t"     \
    "movi v30.4s, #0\n\t" "movi v31.4s, #0\n"                             \
    A76_ALIGN                                                              \
    "1:\n\t"                                                               \
    "mov v16.16b, v15.16b\n\t" "mov v17.16b, v15.16b\n\t"                 \
    "mov v18.16b, v15.16b\n\t" "mov v19.16b, v15.16b\n\t"                 \
    "mov v20.16b, v15.16b\n\t" "mov v21.16b, v15.16b\n\t"                 \
    "mov v22.16b, v15.16b\n\t" "mov v23.16b, v15.16b\n\t"

/* the block's scales, loaded between its first two chunks */
#define A76_SCALES                                                         \
    "ldr s12, [%[d0]], #4\n\t"                                             \
    "ldr s13, [%[d1]], #4\n\t"

/* the block's end: its sums as floats, each into its row's chain by the
 * column's scale, and the next block's weights `step` bytes on */
#define A76_BLOCK_END(step)                                                \
    "fsub v16.4s, v16.4s, v15.4s\n\t" "fsub v17.4s, v17.4s, v15.4s\n\t"   \
    "fsub v18.4s, v18.4s, v15.4s\n\t" "fsub v19.4s, v19.4s, v15.4s\n\t"   \
    "fsub v20.4s, v20.4s, v15.4s\n\t" "fsub v21.4s, v21.4s, v15.4s\n\t"   \
    "fsub v22.4s, v22.4s, v15.4s\n\t" "fsub v23.4s, v23.4s, v15.4s\n\t"   \
    "fmla v24.4s, v16.4s, v12.s[0]\n\t" "fmla v25.4s, v17.4s, v12.s[0]\n\t" \
    "fmla v26.4s, v18.4s, v12.s[0]\n\t" "fmla v27.4s, v19.4s, v12.s[0]\n\t" \
    "fmla v28.4s, v20.4s, v13.s[0]\n\t" "fmla v29.4s, v21.4s, v13.s[0]\n\t" \
    "fmla v30.4s, v22.4s, v13.s[0]\n\t" "fmla v31.4s, v23.4s, v13.s[0]\n\t" \
    "add %[g], %[g], #" step "\n\t"                                        \
    "subs %w[nb], %w[nb], #1\n\t"                                          \
    "b.ne 1b\n\t"

/* the C tile's finish: times the rows' weight scales, plus the bias if
 * there is one, added to the outputs if add, and stored */
#define A76_FINISH                                                         \
    "ldp q0, q1, [%[ws]]\n\t"                                              \
    "ldp q2, q3, [%[ws], #32]\n\t"                                         \
    "fmul v24.4s, v24.4s, v0.4s\n\t" "fmul v25.4s, v25.4s, v1.4s\n\t"     \
    "fmul v26.4s, v26.4s, v2.4s\n\t" "fmul v27.4s, v27.4s, v3.4s\n\t"     \
    "fmul v28.4s, v28.4s, v0.4s\n\t" "fmul v29.4s, v29.4s, v1.4s\n\t"     \
    "fmul v30.4s, v30.4s, v2.4s\n\t" "fmul v31.4s, v31.4s, v3.4s\n\t"     \
    "cbz %[b], 2f\n\t"                                                     \
    "ldp q4, q5, [%[b]]\n\t"                                               \
    "ldp q6, q7, [%[b], #32]\n\t"                                          \
    "fadd v24.4s, v24.4s, v4.4s\n\t" "fadd v25.4s, v25.4s, v5.4s\n\t"     \
    "fadd v26.4s, v26.4s, v6.4s\n\t" "fadd v27.4s, v27.4s, v7.4s\n\t"     \
    "fadd v28.4s, v28.4s, v4.4s\n\t" "fadd v29.4s, v29.4s, v5.4s\n\t"     \
    "fadd v30.4s, v30.4s, v6.4s\n\t" "fadd v31.4s, v31.4s, v7.4s\n"       \
    "2:\n\t"                                                               \
    "cbz %w[add], 3f\n\t"                                                  \
    "ldp q0, q1, [%[o0]]\n\t"                                              \
    "ldp q2, q3, [%[o0], #32]\n\t"                                         \
    "ldp q4, q5, [%[o1]]\n\t"                                              \
    "ldp q6, q7, [%[o1], #32]\n\t"                                         \
    "fadd v24.4s, v0.4s, v24.4s\n\t" "fadd v25.4s, v1.4s, v25.4s\n\t"     \
    "fadd v26.4s, v2.4s, v26.4s\n\t" "fadd v27.4s, v3.4s, v27.4s\n\t"     \
    "fadd v28.4s, v4.4s, v28.4s\n\t" "fadd v29.4s, v5.4s, v29.4s\n\t"     \
    "fadd v30.4s, v6.4s, v30.4s\n\t" "fadd v31.4s, v7.4s, v31.4s\n"       \
    "3:\n\t"                                                               \
    "stp q24, q25, [%[o0]]\n\t"                                            \
    "stp q26, q27, [%[o0], #32]\n\t"                                       \
    "stp q28, q29, [%[o1]]\n\t"                                            \
    "stp q30, q31, [%[o1], #32]\n\t"

#define A76_OUT [g] "+r"(g), [x0] "+r"(x0), [x1] "+r"(x1), [d0] "+r"(d0), [d1] "+r"(d1), \
                [nb] "+r"(nb)
#define A76_IN [ws] "r"(ws), [b] "r"(bias), [add] "r"(add), [o0] "r"(o0), [o1] "r"(o1)
#define A76_CLOBBER "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", \
                    "v12", "v13", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22",      \
                    "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

/* A pair of columns, activations x0 and x1 with block scales d0 and d1,
 * over nb (at least 1) blocks of qb from the panel's weights g, finished
 * into o0 and o1, 16 floats each. Its strings are 5 and 7 KB, past C11's
 * 4095 characters, as the ARMv8.0 loops' are. */
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
#endif
static inline __attribute__((always_inline))
void q8_a76_pair(float *o0, float *o1, const int8_t *g, const int8_t *x0, const int8_t *x1,
                 const float *d0, const float *d1, uint32_t nb, uint32_t qb, const float *ws,
                 const float *bias, int add) {
    if (qb == 32)
        __asm__ volatile(A76_HEAD A76_CHUNK("0") A76_SCALES A76_CHUNK("256")
                         A76_BLOCK_END("512") A76_FINISH
                         : A76_OUT
                         : A76_IN
                         : A76_CLOBBER);
    else
        __asm__ volatile(A76_HEAD A76_CHUNK("0") A76_SCALES A76_CHUNK("256") A76_CHUNK("512")
                         A76_CHUNK("768") A76_BLOCK_END("1024") A76_FINISH
                         : A76_OUT
                         : A76_IN
                         : A76_CLOBBER);
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#undef A76_OUT
#undef A76_IN
#undef A76_CLOBBER
#undef A76_FINISH
#undef A76_BLOCK_END
#undef A76_SCALES
#undef A76_HEAD
#undef A76_ALIGN
#undef A76_CHUNK
#undef A76_SDOT8
#endif

#if defined(PK_NEON_A76) || defined(PK_NEON_MM)
/* The FPCR's rounding mode (bits 23-22) is the default, to nearest: the
 * A76's tile and the SMMLA tiles make their sums floats with an FSUB,
 * which gives a zero sum -0 rounding toward -infinity, where ref's
 * conversion gives +0 (tests/q8check), so another rounding takes the
 * 4-column SDOT tile */
static inline int round_nearest(void) {
    uint64_t fpcr;
    __asm__ volatile("mrs %0, fpcr" : "=r"(fpcr));
    return (fpcr & (3u << 22)) == 0;
}
#endif

#ifdef PK_NEON_MM
/* The 4-column tile's blocks of 32 or 64 inputs on SMMLA, I8MM's product of
 * a 2x8 int8 matrix by another's transpose: 32 multiply-adds an
 * instruction where SDOT by lane does 16, and issued as often as SDOT on
 * the GB10's X925 and A725 (backend/neon-dp/CLIMB.md, 2026-11-02). Its
 * weight operand is two rows of 8 inputs, where the file holds a row's
 * inputs four at a time, 64 bytes apart: a call's first 4-column tile of
 * each half panel puts its weights in SMMLA's order as it multiplies and
 * stores them, a copy that the call's other 4-column tiles read. Against
 * a pass of its own to make the copy before the tiles, a ten-thread run is
 * 1.5 to 2.5% faster, and on q8bench a call of 8 to 12 columns 13 to 25%
 * (CLIMB.md, 2026-11-02).
 *
 * A k-step is 8 inputs: B_j for row pair j (rows 2j, 2j+1 of the half
 * panel), two LDPs of the copy (in the first tile, of the file's order,
 * then ZIPs and two STPs into the copy); A_p for column pair p (columns
 * 2p, 2p+1), from the two columns' 16 bytes ZIPped at 64 bits, which make
 * A for two k-steps; and an SMMLA of each A_p by each B_j into m[p][j],
 * v16 + 4p + j, whose lanes are [c r, c r+1, c+1 r, c+1 r+1] for c = 2p,
 * r = 2j. Even k-steps take B in v0-v3 and A in v8, v9, odd ones v4-v7 and
 * v10, v11.
 *
 * A block's sums start at M = 0x4B400000 (v12), copied into each
 * accumulator by a MOVPRFX that the X925 fuses into the SMMLA after it,
 * where a MOVI and an SMMLA take two issues. A sum s is then M + s, which
 * read as a float is 12582912 + s exactly while |s| < 2^22 (a block of 64
 * is at most 64 x 127 x 128 = 1,040,384), so an FSUB of 12582912.0f leaves
 * s exactly, the float SCVTF makes of it, +0.0 for 0: one issue slot,
 * where an SCVTF among dot products costs the X925 2.7. Then one FMLA by
 * the block's scales, [d_c d_c d_c+1 d_c+1] (two LD1Rs and a ZIP1 a pair,
 * v13 and v14), the fused multiply-add vfmaq_f32 is, into v24 + 4p + j:
 * each lane is one output's chain, ref's, and the floats go apart into
 * columns once, at the tile's end. In L1 the loop takes the X925 12.5
 * cycles a block of 32 inputs and the A725 30.1, against the SDOT loop's
 * 19.3 and 41.8 (the same entry).
 *
 * The first SMMLA into each accumulator is SVE's (MOVPRFX prefixes only
 * SVE's instructions), the rest NEON's. NEON's writes zero a Z register
 * above its 128 bits, so at any vector length the low 128 are the sums;
 * the loop was measured at 128 bits, the GB10's. It asks for SVE and I8MM
 * itself (.arch_extension), and the file is compiled with neon-dp's flags,
 * so that no compiler puts SVE in the other kernels' C: neon-sve is
 * neon-dp but for this loop.
 *
 * neon-i8mm's first SMMLA is NEON's, after a MOV of M into the
 * accumulator: two issues where MOVPRFX's pair is one on the X925, 12.88
 * cycles a block of 32 to 12.15, and 31.88 to 30.06 on the A725 (the
 * 2026-11-02 probe without MOVPRFX). The same sums in the same lanes. */

/* B for a k-step, from the copy: two LDPs into v b0 - b3 */
#define MM_LDB(b0, b1, b2, b3)                                                \
    "ldp q" b0 ", q" b1 ", [%[g]], #32\n\t"                                   \
    "ldp q" b2 ", q" b3 ", [%[g]], #32\n\t"

/* B for a k-step from the file's order, and into the copy at c: the half
 * panel's group of 4 inputs (its rows 0-3, then 4-7, 16 bytes apart) and
 * the next group, 64 bytes on; ZIP1 and ZIP2 at 32 bits of a vector of the
 * one with the same of the other make two rows of 8 inputs each */
#define MM_LDBF(b0, b1, b2, b3)                                               \
    "ldp q" b0 ", q" b2 ", [%[g]], #64\n\t"                                   \
    "ldp q13, q14, [%[g]], #64\n\t"                                           \
    "zip2 v" b1 ".4s, v" b0 ".4s, v13.4s\n\t"                                 \
    "zip1 v" b0 ".4s, v" b0 ".4s, v13.4s\n\t"                                 \
    "zip2 v" b3 ".4s, v" b2 ".4s, v14.4s\n\t"                                 \
    "zip1 v" b2 ".4s, v" b2 ".4s, v14.4s\n\t"                                 \
    "stp q" b0 ", q" b1 ", [%[c]], #32\n\t"                                   \
    "stp q" b2 ", q" b3 ", [%[c]], #32\n\t"

/* 16 bytes of columns xa and xb, ZIPped at 64 bits into A for an even
 * k-step (ae) and the odd one after it (ao) */
#define MM_LDA(xa, xb, ae, ao)                                                \
    "ldr q" ae ", [%[" xa "]], #16\n\t"                                       \
    "ldr q15, [%[" xb "]], #16\n\t"                                           \
    "zip2 v" ao ".2d, v" ae ".2d, v15.2d\n\t"                                 \
    "zip1 v" ae ".2d, v" ae ".2d, v15.2d\n\t"

/* m += A x B; a block's first, its sum started at M */
#define MM_MLA(m, a, b) "smmla v" m ".4s, v" a ".16b, v" b ".16b\n\t"
#ifdef PK_NEON_SVE
#define MM_MLA0(m, a, b) "movprfx z" m ", z12\n\t" "smmla z" m ".s, z" a ".b, z" b ".b\n\t"
#define MM_ARCH ".arch_extension sve\n\t" ".arch_extension i8mm\n\t"
#else
#define MM_MLA0(m, a, b) "mov v" m ".16b, v12.16b\n\t" MM_MLA(m, a, b)
#define MM_ARCH ".arch_extension i8mm\n\t"
#endif

/* a k-step's eight SMMLAs: A_0 and A_1 in a0, a1, B_0 - B_3 in b0 - b3 */
#define MM_STEP(MLA, a0, a1, b0, b1, b2, b3)                                  \
    MLA("16", a0, b0) MLA("17", a0, b1) MLA("18", a0, b2) MLA("19", a0, b3)   \
    MLA("20", a1, b0) MLA("21", a1, b1) MLA("22", a1, b2) MLA("23", a1, b3)

/* 16 inputs, two k-steps; FIRST is the even one's SMMLA, MM_MLA0 in a
 * block's first 16, and LDB the k-steps' loads of B */
#define MM_16(FIRST, LDB)                                                     \
    MM_LDA("x0", "x1", "8", "10") MM_LDA("x2", "x3", "9", "11")               \
    LDB("0", "1", "2", "3") MM_STEP(FIRST, "8", "9", "0", "1", "2", "3")      \
    LDB("4", "5", "6", "7") MM_STEP(MM_MLA, "10", "11", "4", "5", "6", "7")

/* a block's finish: its scales into v13 (columns 0, 1) and v14 (2, 3),
 * which MM_LDBF borrowed, its sums made floats, and each added to its
 * floats times its scale */
#define MM_SUB(m) "fsub v" m ".4s, v" m ".4s, v12.4s\n\t"
#define MM_FMA(f, m, d) "fmla v" f ".4s, v" m ".4s, v" d ".4s\n\t"
#define MM_FINISH                                                             \
    "ld1r {v13.4s}, [%[d0]], #4\n\t" "ld1r {v15.4s}, [%[d1]], #4\n\t"         \
    "zip1 v13.2d, v13.2d, v15.2d\n\t"                                         \
    "ld1r {v14.4s}, [%[d2]], #4\n\t" "ld1r {v15.4s}, [%[d3]], #4\n\t"         \
    "zip1 v14.2d, v14.2d, v15.2d\n\t"                                         \
    MM_SUB("16") MM_SUB("17") MM_SUB("18") MM_SUB("19")                       \
    MM_SUB("20") MM_SUB("21") MM_SUB("22") MM_SUB("23")                       \
    MM_FMA("24", "16", "13") MM_FMA("25", "17", "13")                         \
    MM_FMA("26", "18", "13") MM_FMA("27", "19", "13")                         \
    MM_FMA("28", "20", "14") MM_FMA("29", "21", "14")                         \
    MM_FMA("30", "22", "14") MM_FMA("31", "23", "14")

/* the loop's head on a 64-byte line, but on Windows (the SDOT loop's
 * comment says why) */
#ifndef _WIN32
#define MM_ALIGN ".p2align 6\n"
#else
#define MM_ALIGN
#endif

/* nb blocks, each BLOCK and its finish, from g (the copy, or the file's
 * order with the copy written at c), x[c] and d[c], into out (the floats
 * in SMMLA's order) */
#define MM_LOOP(BLOCK)                                                                   \
    __asm__ volatile(                                                                    \
        MM_ARCH                                                                          \
        "mov %w[m], #0x4b400000\n\t"                                                     \
        "dup v12.4s, %w[m]\n\t"                                                          \
        "movi v24.4s, #0\n\t" "movi v25.4s, #0\n\t" "movi v26.4s, #0\n\t"                \
        "movi v27.4s, #0\n\t" "movi v28.4s, #0\n\t" "movi v29.4s, #0\n\t"                \
        "movi v30.4s, #0\n\t" "movi v31.4s, #0\n\t"                                      \
        MM_ALIGN                                                                         \
        "1:\n\t"                                                                         \
        BLOCK                                                                            \
        MM_FINISH                                                                        \
        "subs %w[nb], %w[nb], #1\n\t"                                                    \
        "b.ne 1b\n\t"                                                                    \
        "st1 {v24.4s, v25.4s, v26.4s, v27.4s}, [%[o]], #64\n\t"                          \
        "st1 {v28.4s, v29.4s, v30.4s, v31.4s}, [%[o]]\n\t"                               \
        : [g] "+r"(g), [c] "+r"(c), [x0] "+r"(x0), [x1] "+r"(x1), [x2] "+r"(x2),          \
          [x3] "+r"(x3), [d0] "+r"(d0), [d1] "+r"(d1), [d2] "+r"(d2), [d3] "+r"(d3),     \
          [nb] "+r"(nb), [o] "+r"(o), [m] "=&r"(m)                                       \
        :                                                                                \
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",    \
          "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20",   \
          "v21", "v22", "v23", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31")

/* nb blocks of qb (32 or 64) from g, x[c] (each column's int8
 * activations) and d[c] (its scales), into f: g the half panel's copy, or
 * with c its weights in the file's order (block 0's first group), the
 * copy made at c as they are read. The loops at 64 are strings of 4.3 and
 * 6 KB, past the 4095 characters C11 requires a compiler to take, as the
 * ARMv8.0 loops' are. */
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Woverlength-strings"
#endif
static inline __attribute__((always_inline))
void q8_mm4(float32x4_t f[4][2], const int8_t *g, int8_t *c, const int8_t *const *x,
            const float *const *d, uint32_t nb, uint32_t qb) {
    const int8_t *x0 = x[0], *x1 = x[1], *x2 = x[2], *x3 = x[3];
    const float *d0 = d[0], *d1 = d[1], *d2 = d[2], *d3 = d[3];
    float out[32], *o = out;
    uint32_t m;
    if (c && qb == 32)
        MM_LOOP(MM_16(MM_MLA0, MM_LDBF) MM_16(MM_MLA, MM_LDBF));
    else if (c)
        MM_LOOP(MM_16(MM_MLA0, MM_LDBF) MM_16(MM_MLA, MM_LDBF) MM_16(MM_MLA, MM_LDBF)
                MM_16(MM_MLA, MM_LDBF));
    else if (qb == 32)
        MM_LOOP(MM_16(MM_MLA0, MM_LDB) MM_16(MM_MLA, MM_LDB));
    else
        MM_LOOP(MM_16(MM_MLA0, MM_LDB) MM_16(MM_MLA, MM_LDB) MM_16(MM_MLA, MM_LDB)
                MM_16(MM_MLA, MM_LDB));
    /* m[p][2e] holds rows 4e, 4e+1 of columns 2p and 2p+1, m[p][2e+1] rows
     * 4e+2, 4e+3: their low halves are column 2p's, their high 2p+1's */
    for (int p = 0; p < 2; p++)
        for (int e = 0; e < 2; e++) {
            float64x2_t lo = vreinterpretq_f64_f32(vld1q_f32(out + 4 * (4 * p + 2 * e)));
            float64x2_t hi = vreinterpretq_f64_f32(vld1q_f32(out + 4 * (4 * p + 2 * e + 1)));
            f[2 * p][e] = vreinterpretq_f32_f64(vzip1q_f64(lo, hi));
            f[2 * p + 1][e] = vreinterpretq_f32_f64(vzip2q_f64(lo, hi));
        }
}
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#undef MM_LOOP
#undef MM_ALIGN
#undef MM_FINISH
#undef MM_FMA
#undef MM_SUB
#undef MM_16
#undef MM_STEP
#undef MM_ARCH
#undef MM_MLA0
#undef MM_MLA
#undef MM_LDA
#undef MM_LDBF
#undef MM_LDB

/* A thread's copy, 8 rows of the widest input (core/model.c holds every
 * matrix to PK_MAX_BLOCKS of 32), its address taken once a call from a
 * function the compiler does not inline, as backend/avx2's zmm_scratch: in a
 * shared library gcc reaches a thread-local through a call it may repeat
 * at each use. */
static __attribute__((noinline)) int8_t *mm_buf(void) {
    static _Thread_local _Alignas(64) int8_t buf[8 * 32 * PK_MAX_BLOCKS];
    return buf;
}

/* Columns a call's block must have for its 4-column tiles to run SMMLA:
 * the first of each half panel, from the file's order, takes the X925
 * 15.4 cycles a block of 32 in L1 to SDOT's 19.3, the A725 37.1 to 41.8,
 * so one tile is enough: at 4 columns q8bench on one X925 has it 9 to 16%
 * over SDOT on the ff up and attention q products, and -1 and +4% on ff
 * down at blocks of 32 and 64 (CLIMB.md, 2026-11-02). */
#define PK_Q8_MM_COLS 4
#endif

/* Blocks [b0, b1) of the product, for NC columns from t0. A tile that
 * takes all the blocks starts its float accumulators at zero and finishes
 * the outputs; one that takes a chunk of them (pk_k_gemm_q8 below) starts
 * from part, where the chunk before left them, unless it is the first, and
 * leaves them there unless it is the last - the same chain of fused
 * multiply-adds, in the same order, stored and reloaded exactly. part is
 * NC columns of 8 floats. mm, on neon-sve and neon-i8mm, is the half panel's copy in
 * SMMLA's order (q8_cols), for a 4-column tile that takes every block: the
 * tile makes it if make is set, and reads it if not. */
static inline __attribute__((always_inline))
void q8_tile(float *out, size_t os, const int8_t *w, uint32_t n, uint32_t h,
             const float *ws, const float *bias, const pk_act *a, uint32_t t0, int add,
             uint32_t b0, uint32_t b1, float *part, int first, int last, int8_t *mm, int make,
             const int NC) {
    const uint32_t qb = a->qb, nb = n / qb;
    float32x4_t f[4][2];
    for (int c = 0; c < NC; c++) {
        if (first) {
            f[c][0] = f[c][1] = vdupq_n_f32(0.0f);
        } else {
            f[c][0] = vld1q_f32(part + 8 * c);
            f[c][1] = vld1q_f32(part + 8 * c + 4);
        }
    }
    const int8_t *x[4];
    for (int c = 0; c < NC; c++) x[c] = a->q + (size_t)(t0 + c) * n;
#ifdef PK_NEON_MM
    if (NC == 4 && mm) {
        const float *d[4];
        for (int c = 0; c < 4; c++) d[c] = a->d + (size_t)(t0 + c) * nb;
        if (make)
            q8_mm4(f, w + 16 * h, mm, x, d, nb, qb);
        else
            q8_mm4(f, mm, NULL, x, d, nb, qb);
        b0 = b1;
    }
#else
    (void)mm;
    (void)make;
#endif
#ifdef PK_NEON_DOTPROD
    if (NC == 4 && qb == 32 && first && b1 > b0) {
        const int8_t *xb[4];
        const float *d[4];
        for (int c = 0; c < 4; c++) {
            xb[c] = x[c] + (size_t)b0 * 32;
            d[c] = a->d + (size_t)(t0 + c) * nb + b0;
        }
        q8_blocks4_qb32(f, w + (size_t)b0 * 8 * 64 + 16 * h, xb, d, b1 - b0);
        b0 = b1;
    }
#else
    if (NC == 3 && (qb == 32 || qb == 64) && b1 > b0) {
        const int8_t *xb[3];
        const float *d[3];
        float fb[24];
        for (int c = 0; c < 3; c++) {
            xb[c] = x[c] + (size_t)b0 * qb;
            d[c] = a->d + (size_t)(t0 + c) * nb + b0;
            vst1q_f32(fb + 8 * c, f[c][0]);
            vst1q_f32(fb + 8 * c + 4, f[c][1]);
        }
        const int8_t *g = w + (size_t)b0 * qb * 16 + 16 * h;     /* block b0's first group */
        if (qb == 32)
            q8_blocks3_qb32(fb, g, xb, d, b1 - b0);
        else
            q8_blocks3_qb64(fb, g, xb, d, b1 - b0);
        for (int c = 0; c < 3; c++) {
            f[c][0] = vld1q_f32(fb + 8 * c);
            f[c][1] = vld1q_f32(fb + 8 * c + 4);
        }
        b0 = b1;
    }
#endif
    for (uint32_t b = b0; b < b1; b++) {
#ifdef PK_NEON_DOTPROD
        int32x4_t s[4][2];
        for (int c = 0; c < NC; c++) s[c][0] = s[c][1] = vdupq_n_s32(0);
        for (uint32_t k = b * qb; k < (b + 1) * qb; k += 16) {
            const int8_t *g = w + (size_t)(k / 4) * 64 + 16 * h;
            int8x16_t w0 = vld1q_s8(g), w1 = vld1q_s8(g + 16);
            int8x16_t w2 = vld1q_s8(g + 64), w3 = vld1q_s8(g + 80);
            int8x16_t w4 = vld1q_s8(g + 128), w5 = vld1q_s8(g + 144);
            int8x16_t w6 = vld1q_s8(g + 192), w7 = vld1q_s8(g + 208);
            for (int c = 0; c < NC; c++) {
                int8x16_t xv = vld1q_s8(x[c] + k);
                s[c][0] = vdotq_laneq_s32(s[c][0], w0, xv, 0);
                s[c][1] = vdotq_laneq_s32(s[c][1], w1, xv, 0);
                s[c][0] = vdotq_laneq_s32(s[c][0], w2, xv, 1);
                s[c][1] = vdotq_laneq_s32(s[c][1], w3, xv, 1);
                s[c][0] = vdotq_laneq_s32(s[c][0], w4, xv, 2);
                s[c][1] = vdotq_laneq_s32(s[c][1], w5, xv, 2);
                s[c][0] = vdotq_laneq_s32(s[c][0], w6, xv, 3);
                s[c][1] = vdotq_laneq_s32(s[c][1], w7, xv, 3);
            }
        }
        for (int c = 0; c < NC; c++) {
            float32x4_t d = vdupq_n_f32(a->d[(size_t)(t0 + c) * nb + b]);
            f[c][0] = vfmaq_f32(f[c][0], vcvtq_f32_s32(s[c][0]), d);
            f[c][1] = vfmaq_f32(f[c][1], vcvtq_f32_s32(s[c][1]), d);
        }
#else
        /* rows 4h..4h+1 and 4h+2..4h+3 of vector h, and the same of h+1:
         * each row's sum in two lanes until the block ends */
        int32x4_t s[4][4];
        uint32_t k = b * qb;
        q8_step_v80(w + (size_t)(k / 4) * 64 + 16 * h, x, k, s, NC, 1);
        for (k += 8; k < (b + 1) * qb; k += 8)
            q8_step_v80(w + (size_t)(k / 4) * 64 + 16 * h, x, k, s, NC, 0);
        for (int c = 0; c < NC; c++) {
            float32x4_t d = vdupq_n_f32(a->d[(size_t)(t0 + c) * nb + b]);
            int32x4_t r0 = vpaddq_s32(s[c][0], s[c][1]), r1 = vpaddq_s32(s[c][2], s[c][3]);
            f[c][0] = vfmaq_f32(f[c][0], vcvtq_f32_s32(r0), d);
            f[c][1] = vfmaq_f32(f[c][1], vcvtq_f32_s32(r1), d);
        }
#endif
    }
    if (!last) {
        for (int c = 0; c < NC; c++) {
            vst1q_f32(part + 8 * c, f[c][0]);
            vst1q_f32(part + 8 * c + 4, f[c][1]);
        }
        return;
    }
    const float32x4_t s0 = vld1q_f32(ws + 4 * h), s1 = vld1q_f32(ws + 4 * h + 4);
    for (int c = 0; c < NC; c++) {
        float *o = out + (size_t)(t0 + c) * os + 4 * h;
        float32x4_t v0 = vmulq_f32(f[c][0], s0), v1 = vmulq_f32(f[c][1], s1);
        if (bias) {
            v0 = vaddq_f32(v0, vld1q_f32(bias + 4 * h));
            v1 = vaddq_f32(v1, vld1q_f32(bias + 4 * h + 4));
        }
        if (add) {
            v0 = vaddq_f32(vld1q_f32(o), v0);
            v1 = vaddq_f32(vld1q_f32(o + 4), v1);
        }
        vst1q_f32(o, v0);
        vst1q_f32(o + 4, v1);
    }
}

/* Activation bytes a column block may hold: the columns a call takes at a
 * time, across all of its panels, so that the block stays in cache while
 * every half panel's weights stream past it. Without the blocking, a
 * 750-column product re-read all its activations (3 MB at 4096 inputs) from
 * L3 for every half panel. On ARMv8.0 the block is a quarter of that: four
 * A53s share 512 KB of L2, and at 48 KB (12 columns of 4096) the ff down
 * product ran 8% faster at four threads than at 192 KB, and no slower alone
 * (CLIMB.md, 2026-10-20, H3). neon-sve copies each half panel once a
 * column block, so its block (and neon-i8mm's) is a call's columns at any
 * thread count:
 * 1 MB, 256 columns of 4096 inputs, where pk_gemm's calls on test.wav
 * are of 48 to 60 columns at ten threads (whole twelves, a product's last
 * call fewer) and about 250 at one; its cores have 512 KB (the A725) to
 * 2 MB (the X925) of L2 a core. */
#ifndef PK_Q8_BLOCK_BYTES
#if defined(PK_NEON_MM)
#define PK_Q8_BLOCK_BYTES (1024 * 1024)
#elif defined(PK_NEON_DOTPROD)
#define PK_Q8_BLOCK_BYTES (192 * 1024)
#else
#define PK_Q8_BLOCK_BYTES (48 * 1024)
#endif
#endif

#ifdef PK_NEON_DOTPROD
/* One column, all 16 rows at once with two SDOT accumulators per 4 rows
 * (8 chains total) and sequential 64-byte weight loads: eliminates the
 * half-panel double scan and hides SDOT latency on T=1 (and odd trailing
 * columns). */
static void q8_dp_one(float *out, const int8_t *w, const float *ws, const float *bias,
                      uint32_t rows, const pk_act *a, int add) {
    const uint32_t n = a->n, qb = a->qb, nb = n / qb;
    const int8_t *x = a->q;
    for (uint32_t r = 0; r < rows; r += 16) {
        const int8_t *wp = w + (size_t)r * n;
        float32x4_t f0 = vdupq_n_f32(0.0f), f1 = f0, f2 = f0, f3 = f0;
        for (uint32_t b = 0; b < nb; b++) {
            int32x4_t s0a = vdupq_n_s32(0), s1a = s0a, s2a = s0a, s3a = s0a;
            int32x4_t s0b = s0a, s1b = s0a, s2b = s0a, s3b = s0a;
            for (uint32_t k = b * qb; k < (b + 1) * qb; k += 16) {
                const int8_t *g = wp + (size_t)(k / 4) * 64;
                const int8x16_t xv = vld1q_s8(x + k);
                s0a = vdotq_laneq_s32(s0a, vld1q_s8(g), xv, 0);
                s1a = vdotq_laneq_s32(s1a, vld1q_s8(g + 16), xv, 0);
                s2a = vdotq_laneq_s32(s2a, vld1q_s8(g + 32), xv, 0);
                s3a = vdotq_laneq_s32(s3a, vld1q_s8(g + 48), xv, 0);
                s0b = vdotq_laneq_s32(s0b, vld1q_s8(g + 64), xv, 1);
                s1b = vdotq_laneq_s32(s1b, vld1q_s8(g + 80), xv, 1);
                s2b = vdotq_laneq_s32(s2b, vld1q_s8(g + 96), xv, 1);
                s3b = vdotq_laneq_s32(s3b, vld1q_s8(g + 112), xv, 1);
                s0a = vdotq_laneq_s32(s0a, vld1q_s8(g + 128), xv, 2);
                s1a = vdotq_laneq_s32(s1a, vld1q_s8(g + 144), xv, 2);
                s2a = vdotq_laneq_s32(s2a, vld1q_s8(g + 160), xv, 2);
                s3a = vdotq_laneq_s32(s3a, vld1q_s8(g + 176), xv, 2);
                s0b = vdotq_laneq_s32(s0b, vld1q_s8(g + 192), xv, 3);
                s1b = vdotq_laneq_s32(s1b, vld1q_s8(g + 208), xv, 3);
                s2b = vdotq_laneq_s32(s2b, vld1q_s8(g + 224), xv, 3);
                s3b = vdotq_laneq_s32(s3b, vld1q_s8(g + 240), xv, 3);
            }
            const float32x4_t d = vdupq_n_f32(a->d[b]);
            f0 = vfmaq_f32(f0, vcvtq_f32_s32(vaddq_s32(s0a, s0b)), d);
            f1 = vfmaq_f32(f1, vcvtq_f32_s32(vaddq_s32(s1a, s1b)), d);
            f2 = vfmaq_f32(f2, vcvtq_f32_s32(vaddq_s32(s2a, s2b)), d);
            f3 = vfmaq_f32(f3, vcvtq_f32_s32(vaddq_s32(s3a, s3b)), d);
        }
        float32x4_t v0 = vmulq_f32(f0, vld1q_f32(ws + r));
        float32x4_t v1 = vmulq_f32(f1, vld1q_f32(ws + r + 4));
        float32x4_t v2 = vmulq_f32(f2, vld1q_f32(ws + r + 8));
        float32x4_t v3 = vmulq_f32(f3, vld1q_f32(ws + r + 12));
        if (bias) {
            v0 = vaddq_f32(v0, vld1q_f32(bias + r));
            v1 = vaddq_f32(v1, vld1q_f32(bias + r + 4));
            v2 = vaddq_f32(v2, vld1q_f32(bias + r + 8));
            v3 = vaddq_f32(v3, vld1q_f32(bias + r + 12));
        }
        if (add) {
            v0 = vaddq_f32(vld1q_f32(out + r), v0);
            v1 = vaddq_f32(vld1q_f32(out + r + 4), v1);
            v2 = vaddq_f32(vld1q_f32(out + r + 8), v2);
            v3 = vaddq_f32(vld1q_f32(out + r + 12), v3);
        }
        vst1q_f32(out + r, v0);
        vst1q_f32(out + r + 4, v1);
        vst1q_f32(out + r + 8, v2);
        vst1q_f32(out + r + 12, v3);
    }
}

/* 2 or 3 columns across all 16 rows of a panel in one sequential pass. */
static inline __attribute__((always_inline))
void q8_dp_few(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
               uint32_t rows, const pk_act *a, uint32_t t0, int add, const int NC) {
    const uint32_t n = a->n, qb = a->qb, nb = n / qb;
    const int8_t *x[3];
    for (int c = 0; c < NC; c++) x[c] = a->q + (size_t)(t0 + c) * n;
    for (uint32_t r = 0; r < rows; r += 16) {
        const int8_t *wp = w + (size_t)r * n;
        float32x4_t f[3][4];
        for (int c = 0; c < NC; c++)
            f[c][0] = f[c][1] = f[c][2] = f[c][3] = vdupq_n_f32(0.0f);
        for (uint32_t b = 0; b < nb; b++) {
            int32x4_t s[3][4];
            for (int c = 0; c < NC; c++)
                s[c][0] = s[c][1] = s[c][2] = s[c][3] = vdupq_n_s32(0);
            for (uint32_t k = b * qb; k < (b + 1) * qb; k += 16) {
                const int8_t *g = wp + (size_t)(k / 4) * 64;
                int8x16_t xv[3];
                for (int c = 0; c < NC; c++) xv[c] = vld1q_s8(x[c] + k);
                for (int j = 0; j < 4; j++) {
                    const int8x16_t w0 = vld1q_s8(g + j * 64);
                    const int8x16_t w1 = vld1q_s8(g + j * 64 + 16);
                    const int8x16_t w2 = vld1q_s8(g + j * 64 + 32);
                    const int8x16_t w3 = vld1q_s8(g + j * 64 + 48);
                    for (int c = 0; c < NC; c++) {
                        switch (j) {
                        case 0:
                            s[c][0] = vdotq_laneq_s32(s[c][0], w0, xv[c], 0);
                            s[c][1] = vdotq_laneq_s32(s[c][1], w1, xv[c], 0);
                            s[c][2] = vdotq_laneq_s32(s[c][2], w2, xv[c], 0);
                            s[c][3] = vdotq_laneq_s32(s[c][3], w3, xv[c], 0);
                            break;
                        case 1:
                            s[c][0] = vdotq_laneq_s32(s[c][0], w0, xv[c], 1);
                            s[c][1] = vdotq_laneq_s32(s[c][1], w1, xv[c], 1);
                            s[c][2] = vdotq_laneq_s32(s[c][2], w2, xv[c], 1);
                            s[c][3] = vdotq_laneq_s32(s[c][3], w3, xv[c], 1);
                            break;
                        case 2:
                            s[c][0] = vdotq_laneq_s32(s[c][0], w0, xv[c], 2);
                            s[c][1] = vdotq_laneq_s32(s[c][1], w1, xv[c], 2);
                            s[c][2] = vdotq_laneq_s32(s[c][2], w2, xv[c], 2);
                            s[c][3] = vdotq_laneq_s32(s[c][3], w3, xv[c], 2);
                            break;
                        default:
                            s[c][0] = vdotq_laneq_s32(s[c][0], w0, xv[c], 3);
                            s[c][1] = vdotq_laneq_s32(s[c][1], w1, xv[c], 3);
                            s[c][2] = vdotq_laneq_s32(s[c][2], w2, xv[c], 3);
                            s[c][3] = vdotq_laneq_s32(s[c][3], w3, xv[c], 3);
                            break;
                        }
                    }
                }
            }
            for (int c = 0; c < NC; c++) {
                const float32x4_t d = vdupq_n_f32(a->d[(size_t)(t0 + c) * nb + b]);
                for (int m = 0; m < 4; m++)
                    f[c][m] = vfmaq_f32(f[c][m], vcvtq_f32_s32(s[c][m]), d);
            }
        }
        const float32x4_t sc0 = vld1q_f32(ws + r), sc1 = vld1q_f32(ws + r + 4);
        const float32x4_t sc2 = vld1q_f32(ws + r + 8), sc3 = vld1q_f32(ws + r + 12);
        for (int c = 0; c < NC; c++) {
            float *o = out + (size_t)(t0 + c) * os + r;
            float32x4_t v0 = vmulq_f32(f[c][0], sc0), v1 = vmulq_f32(f[c][1], sc1);
            float32x4_t v2 = vmulq_f32(f[c][2], sc2), v3 = vmulq_f32(f[c][3], sc3);
            if (bias) {
                v0 = vaddq_f32(v0, vld1q_f32(bias + r));
                v1 = vaddq_f32(v1, vld1q_f32(bias + r + 4));
                v2 = vaddq_f32(v2, vld1q_f32(bias + r + 8));
                v3 = vaddq_f32(v3, vld1q_f32(bias + r + 12));
            }
            if (add) {
                v0 = vaddq_f32(vld1q_f32(o), v0);
                v1 = vaddq_f32(vld1q_f32(o + 4), v1);
                v2 = vaddq_f32(vld1q_f32(o + 8), v2);
                v3 = vaddq_f32(vld1q_f32(o + 12), v3);
            }
            vst1q_f32(o, v0);
            vst1q_f32(o + 4, v1);
            vst1q_f32(o + 8, v2);
            vst1q_f32(o + 12, v3);
        }
    }
}
#endif

/* One column block's tiles over every panel, blocks [b0, b1) of each */
static void q8_cols(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                    uint32_t rows, const pk_act *a, int add, uint32_t c0, uint32_t c1,
                    uint32_t b0, uint32_t b1, float *part, uint32_t cb) {
    const uint32_t n = a->n, nb = n / a->qb;
    const int first = b0 == 0, last = b1 == nb;
    /* a whole product's tiles neither read nor write their partial sums;
     * they get somewhere real to not touch, which keeps gcc's
     * -Warray-bounds from reasoning about a null one */
    float none[4 * 8];
#ifdef PK_NEON_MM
    /* a half panel's copy in SMMLA's order for a block of enough columns,
     * its 4-column tiles on it */
    int8_t *mm = NULL;
    if (c1 - c0 >= PK_Q8_MM_COLS && (a->qb == 32 || a->qb == 64) && first && last &&
        round_nearest())
        mm = mm_buf();
#endif
#ifdef PK_NEON_A76
    /* the A76's tile takes the block's pairs of columns, of a whole product
     * at 32 or 64 inputs a block, rounding to nearest; the odd column is
     * q8_dp_one's */
    const uint32_t pairs =
        first && last && nb && (a->qb == 32 || a->qb == 64) && round_nearest() ? (c1 - c0) / 2 : 0;
#endif
    for (uint32_t r = 0; r < rows; r += 16) {
        const int8_t *wp = w + (size_t)r * n;
        float *o = out + r;
        const float *b = bias ? bias + r : NULL;
        uint32_t t0 = c0;
#ifdef PK_NEON_A76
        for (uint32_t p = 0; p < pairs; p++, t0 += 2) {
            const int8_t *x = a->q + (size_t)t0 * n;
            const float *d = a->d + (size_t)t0 * nb;
            q8_a76_pair(o + (size_t)t0 * os, o + (size_t)(t0 + 1) * os, wp, x, x + n, d, d + nb,
                        nb, a->qb, ws + r, b, add);
        }
        if (t0 == c1)
            continue;
        if (first && last && c1 - t0 == 1) {
            const pk_act one = { a->q + (size_t)t0 * n, a->d + (size_t)t0 * nb, n, a->qb, 1 };
            q8_dp_one(o + (size_t)t0 * os, wp, ws + r, b, 16, &one, add);
            continue;
        }
#endif
        for (uint32_t h = 0; h < 4; h += 2) {
            /* this half panel's partial sums: 8 floats a column of the block */
            float *ph = part ? part + ((size_t)(r / 8 + h / 2) * cb) * 8 : NULL;
            uint32_t t = t0;
#define Q8_TILE(NC, MM, MAKE)                                                           \
    q8_tile(o, os, wp, n, h, ws + r, b, a, t, add, b0, b1,                              \
            ph ? ph + (size_t)(t - c0) * 8 : none, first, last, MM, MAKE, NC)
#ifdef PK_NEON_MM
            /* the first tile makes the copy, the rest read it */
            if (mm)
                for (int make = 1; t + 4 <= c1; t += 4, make = 0) Q8_TILE(4, mm, make);
#endif
            for (; t + PK_Q8_NC <= c1; t += PK_Q8_NC) Q8_TILE(PK_Q8_NC, NULL, 0);
            switch (c1 - t) {
            case 3: Q8_TILE(3, NULL, 0); break;
            case 2: Q8_TILE(2, NULL, 0); break;
            case 1: Q8_TILE(1, NULL, 0); break;
            default: break;
            }
#undef Q8_TILE
        }
    }
}

/* Inputs a chunk takes, on ARMv8.0: a product wider than this is taken a
 * chunk at a time within each column block, so that a panel's weights for
 * the chunk - 16 KB of cache lines at 1024 - stay in the A53's 32 KB L1D
 * for both its halves and every tile of the block. Whole, a 4096-input half
 * panel's weights span 64 KB of lines, and every tile streamed them again
 * from the L2 the four cores share (CLIMB.md, 2026-10-20, H6). The partial
 * sums between chunks live in part: at most 64 rows (pk_gemm's slices) by
 * one block's columns. */
#ifndef PK_NEON_DOTPROD
#define PK_Q8_KCHUNK 1024
#define PK_Q8_KCHUNK_ROWS 64
#define PK_Q8_KCHUNK_COLS (PK_Q8_BLOCK_BYTES / PK_Q8_KCHUNK)
#endif

/* Column blocks; in each, panel by panel, each in its two halves of 8 rows,
 * PK_Q8_NC columns at a time across the half. */
static void q8_neon(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                    uint32_t rows, const pk_act *a, int add) {
    const uint32_t n = a->n, nb = n / a->qb;
#ifdef PK_NEON_DOTPROD
    if (a->T == 1) {
        q8_dp_one(out, w, ws, bias, rows, a, add);
        return;
    }
#ifndef PK_NEON_A76
    if (a->T == 2) {
        q8_dp_few(out, os, w, ws, bias, rows, a, 0, add, 2);
        return;
    }
    if (a->T == 3) {
        q8_dp_few(out, os, w, ws, bias, rows, a, 0, add, 3);
        return;
    }
#endif
#endif
#ifdef PK_Q8_KCHUNK
    if (n > PK_Q8_KCHUNK && PK_Q8_KCHUNK % a->qb == 0 && rows <= PK_Q8_KCHUNK_ROWS && a->T > 1) {
        static _Thread_local float part[PK_Q8_KCHUNK_ROWS / 8 * PK_Q8_KCHUNK_COLS * 8];
        const uint32_t kb = PK_Q8_KCHUNK / a->qb, cb = PK_Q8_KCHUNK_COLS;
        for (uint32_t c0 = 0; c0 < a->T; c0 += cb) {
            const uint32_t c1 = a->T - c0 < cb ? a->T : c0 + cb;
            for (uint32_t b0 = 0; b0 < nb; b0 += kb)
                q8_cols(out, os, w, ws, bias, rows, a, add, c0, c1, b0,
                        nb - b0 < kb ? nb : b0 + kb, part, cb);
        }
        return;
    }
#endif
    uint32_t cb = PK_Q8_BLOCK_BYTES / n;
    cb = cb < 4 ? 4 : cb & ~3u;
    for (uint32_t c0 = 0; c0 < a->T; c0 += cb)
        q8_cols(out, os, w, ws, bias, rows, a, add, c0, a->T - c0 < cb ? a->T : c0 + cb, 0, nb,
                NULL, cb);
}

#ifdef PK_NEON_SME
/* SME2 (the neon-sme build). SMOPA multiplies one vector of signed bytes
 * by another into a tile of exact int32 sums: ZA[i][j] += the sum over k <
 * 4 of zn[4i + k] zm[4j + k]. At a streaming vector of 512 bits, the one
 * this is written for (core/os.c's "sme2" asks for it), a vector is 64
 * bytes and a tile 16 by 16: zn is a panel's group as the file holds it,
 * 4 inputs of each of 16 rows (core/pkf.h), zm the same 4 inputs of each
 * of 16 columns, and the tile the panel by those columns - 1024
 * multiply-adds an instruction where SDOT's is 16. The activations are a
 * column after another, so sme_pack lays 16 columns out as zm first.
 *
 * A block's qb / 4 SMOPAs leave its sums in a tile, and the drain takes
 * them to float as ref does: SCVTF, then one fused multiply-add by the
 * block's 16 scales into a float tile, each output's chain in ref's order.
 * The drain is most of the work at blocks of 32 (8 SMOPAs to 16 rows
 * read, converted and accumulated), so block b's SMOPAs go to int tile b %
 * 2 while block b - 1's tile drains, the two overlapping in the unit: one
 * thread ran 0.73 T multiply-adds a second so on registers against 0.62
 * to 0.63 T with one tile (CLIMB.md, 2026-10-24), and 0.78 to 0.80 T here
 * with its loads and its packing, where SDOT's tile above does 0.19
 * (2026-11-23).
 *
 * The SME unit is not a core's: a cluster's cores share one, and a
 * thread in streaming mode waits its turn at it. An M4 Pro's gives one
 * thread 0.79 T, two 1.07 T together, three 1.18 and four 1.22, where a
 * core's own SDOT is 0.18: a unit's third thread adds less there than it
 * would on its NEON, and a cluster of six with every thread on its unit
 * is slower than its six cores' SDOT (an M5 Ultra's 36 threads, 10%
 * behind neon-dp end to end). So a unit is two threads' at a time and a
 * call that finds it taken is SDOT's (sme_enter below; CLIMB.md,
 * 2026-11-23). backend/kernels.c's probe on macOS is one thread's, which
 * has a unit to itself. */

/* The most inputs of a product that packs its own columns (k_gemm_q8), the
 * model's widest (the feed-forward's down product and the subsampling's
 * projection): 16 columns of them are 64 KB of the thread's own. */
#define PK_SME_N 4096

/* pk_k_act_pack (kernels.h): columns [t0, t0 + 16) of a, those past its
 * last as zeros, as SMOPA's second operand: group g's 64 bytes are its 4
 * inputs of column t0, then of t0 + 1, and so on; and beside them each
 * block's 16 scales. Four columns' 16 inputs are a 4 by 4 transpose of
 * 32-bit words. NEON, on the thread's own core, before it enters streaming
 * mode: 28 to 32 GB/s (CLIMB.md, 2026-11-23). */
static void k_act_pack(int8_t *xp, float *dp, const pk_act *a, uint32_t t0) {
    static const int8_t zero[16] = { 0 };
    const uint32_t n = a->n, nb = n / a->qb;
    const int8_t *col[16];
    size_t at[16];                   /* all ones, or 0 for a column of zeros: its 16 bytes again */
    for (uint32_t j = 0; j < 16; j++) {
        col[j] = t0 + j < a->T ? a->q + (size_t)(t0 + j) * n : zero;
        at[j] = t0 + j < a->T ? ~(size_t)0 : 0;
    }
    for (uint32_t k = 0; k < n; k += 16) {
        int8_t *o = xp + (size_t)(k / 4) * 64;
        for (uint32_t j = 0; j < 16; j += 4) {
            const int32x4_t r0 = vreinterpretq_s32_s8(vld1q_s8(col[j] + (k & at[j])));
            const int32x4_t r1 = vreinterpretq_s32_s8(vld1q_s8(col[j + 1] + (k & at[j + 1])));
            const int32x4_t r2 = vreinterpretq_s32_s8(vld1q_s8(col[j + 2] + (k & at[j + 2])));
            const int32x4_t r3 = vreinterpretq_s32_s8(vld1q_s8(col[j + 3] + (k & at[j + 3])));
            /* words 0 and 2 of each column, then 1 and 3, a pair of columns apart */
            const int64x2_t e01 = vreinterpretq_s64_s32(vtrn1q_s32(r0, r1));
            const int64x2_t o01 = vreinterpretq_s64_s32(vtrn2q_s32(r0, r1));
            const int64x2_t e23 = vreinterpretq_s64_s32(vtrn1q_s32(r2, r3));
            const int64x2_t o23 = vreinterpretq_s64_s32(vtrn2q_s32(r2, r3));
            vst1q_s8(o + 4 * j, vreinterpretq_s8_s64(vtrn1q_s64(e01, e23)));
            vst1q_s8(o + 64 + 4 * j, vreinterpretq_s8_s64(vtrn1q_s64(o01, o23)));
            vst1q_s8(o + 128 + 4 * j, vreinterpretq_s8_s64(vtrn2q_s64(e01, e23)));
            vst1q_s8(o + 192 + 4 * j, vreinterpretq_s8_s64(vtrn2q_s64(o01, o23)));
        }
    }
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t j = 0; j < 16; j++)
            dp[(size_t)b * 16 + j] = t0 + j < a->T ? a->d[(size_t)(t0 + j) * nb + b] : 0.0f;
}

/* block bl's SMOPAs into int tile t: the panel's groups by the columns' */
#define SME_BLOCK(t, bl)                                                                \
    for (uint32_t g = (bl) * gb; g < ((bl) + 1) * gb; g++)                              \
        svmopa_za32_s8_m(t, p8, p8, svld1_s8(p8, wp + (size_t)g * 64),                  \
                         svld1_s8(p8, x + (size_t)g * 64))
/* int tile t, block bl's sums, into float tile 2 by the block's scales, and
 * the tile zeroed for the block after next: four rows a step (i, i + 4, i
 * + 8 and i + 12 are ZA's vectors 4i + t and every sixteenth after it) */
#define SME_DRAIN(t, bl)                                                                \
    do {                                                                                \
        const svfloat32_t db = svld1_f32(p32, d + (size_t)(bl) * 16);                   \
        for (uint32_t i = 0; i < 4; i++)                                                \
            svmla_single_za32_f32_vg1x4(4 * i + 2,                                      \
                svcvt_f32_s32_x4(svread_za32_s32_vg1x4(4 * i + (t))), db);              \
        svzero_mask_za((t) ? 0x22 : 0x11);                                              \
    } while (0)

/* nc packed columns (whole sixteens but perhaps the last) by every panel
 * of the call: xp and dp are sme_pack's, a column block after another. */
__arm_new("za") __arm_locally_streaming
static void sme_cols(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                     uint32_t rows, uint32_t n, uint32_t qb, uint32_t nc, int add,
                     const int8_t *xp, const float *dp) {
    const svbool_t p8 = svptrue_b8(), p32 = svptrue_b32();
    const uint32_t nb = n / qb, gb = qb / 4;
    for (uint32_t c = 0; c < nc; c += 16) {
        const int8_t *x = xp + (size_t)c * n;
        const float *d = dp + (size_t)c * nb;
        const uint32_t nt = nc - c < 16 ? nc - c : 16;
        for (uint32_t r = 0; r < rows; r += 16) {
            const int8_t *wp = w + (size_t)r * n;
            uint32_t b = 1;
            svzero_za();
            SME_BLOCK(0, 0);
            for (; b + 1 < nb; b += 2) {
                SME_BLOCK(1, b);
                SME_DRAIN(0, b - 1);
                SME_BLOCK(0, b + 1);
                SME_DRAIN(1, b);
            }
            if (b < nb) {                           /* an even count's last, in tile 1 */
                SME_BLOCK(1, b);
                SME_DRAIN(0, b - 1);
                SME_DRAIN(1, b);
            } else
                SME_DRAIN(0, b - 1);
            /* the float tile's column j is column c + j's 16 rows */
            const svfloat32_t sc = svld1_f32(p32, ws + r);
            for (uint32_t j = 0; j < nt; j++) {
                float *o = out + (size_t)(c + j) * os + r;
                svfloat32_t v = svread_ver_za32_f32_m(sc, p32, 2, j);   /* every lane read */
                v = svmul_f32_x(p32, v, sc);
                if (bias)
                    v = svadd_f32_x(p32, v, svld1_f32(p32, bias + r));
                if (add)
                    v = svadd_f32_x(p32, svld1_f32(p32, o), v);
                svst1_f32(p32, o, v);
            }
        }
    }
}
#undef SME_BLOCK
#undef SME_DRAIN

/* A call's last columns, when they are fewer than this, are SDOT's: SMOPA
 * multiplies 16 whatever it is given, and 16 columns at the 0.30 T a
 * thread gets of a shared unit cost what 9.7 do at SDOT's 0.18 T
 * (CLIMB.md, 2026-11-23). */
#define PK_SME_SHORT 10

/* The columns of a call that SMOPA takes, in sixteens: a last group of
 * PK_SME_SHORT or more is padded with zeros to 16, whose scales of 0 keep
 * their chains at 0 and which are not written out. The rest are the NEON
 * tiles': a short last group, and the decoder's one column a call. */
static uint32_t sme_takes(uint32_t T) { return T % 16 >= PK_SME_SHORT ? T : T & ~15u; }

/* a's columns from Ts on, by SDOT's tiles */
static void sme_rest(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                     uint32_t rows, const pk_act *a, int add, uint32_t Ts) {
    const uint32_t n = a->n, nb = n / a->qb;
    const pk_act rest = { a->q + (size_t)Ts * n, a->d + (size_t)Ts * nb, n, a->qb, a->T - Ts };
    if (Ts < a->T)
        q8_neon(out + (size_t)Ts * os, os, w, ws, bias, rows, &rest, add);
}

/* A unit's threads at a time, a cluster's others on SDOT: 2 is the
 * fastest of 1, 2, 3 and 4 on an M5 Ultra's clusters of six (ten minutes
 * of speech at 36 threads in 0.94 s, 0.97, 1.01 and 1.09, where neon-dp
 * takes 1.20 and every thread on its unit 1.27) and on a base M4's four P
 * and six E (3.77 s against 3.84 with 3 and 4.22 with all), and inside
 * the rounds' spread of 3 and of all on an M4 Pro's clusters of four
 * (CLIMB.md, 2026-11-23). */
#define PK_SME_THREADS 2

/* The columns a call that found its unit taken gives SDOT before it asks
 * again, so that it is on SMOPA from the moment a place is free and a
 * product does not wait on a thread at a third of the speed. A call that
 * has a place keeps it to its last column: each sme_cols is a start and
 * stop of streaming mode, which in pieces of 48 cost 2 to 5% at an M5
 * Ultra's 12 threads. 16 against 48: 0.938 and 0.943 s there at 36
 * threads, 3.77 and 3.81 on a base M4 (CLIMB.md, 2026-11-23). A multiple
 * of 16, as the packed columns are laid. */
#define PK_SME_PIECE 16

/* the threads in SMOPA on a cluster's unit, a cache line a cluster */
static struct {
    _Alignas(64) atomic_int in;
} sme_unit[32];

/* A place at the unit of the cluster the thread is on, which sme_leave
 * gives back, or -1 where PK_SME_THREADS have it. A thread the system
 * moves keeps the place it took: the count is of calls and at times a
 * little off, which costs time and never a bit. */
static int sme_enter(void) {
    const int u = pk_os_cluster() % 32;
    if (atomic_fetch_add(&sme_unit[u].in, 1) < PK_SME_THREADS)
        return u;
    atomic_fetch_sub(&sme_unit[u].in, 1);
    return -1;
}

static void sme_leave(int u) { atomic_fetch_sub(&sme_unit[u].in, 1); }

/* pk_k_gemm_q8_packed: the columns as k_act_pack left them, a product's
 * packed once for all its calls (core/passes.c). SMOPA's from the first
 * column at which the unit has a place, SDOT's in pieces until then. */
static void k_gemm_q8_packed(float *out, size_t os, const int8_t *w, const float *ws,
                             const float *bias, uint32_t rows, const pk_act *a, int add,
                             const int8_t *xp, const float *dp) {
    const uint32_t n = a->n, nb = n / a->qb, Ts = sme_takes(a->T);
    for (uint32_t t = 0; t < Ts;) {
        const int u = sme_enter();
        if (u >= 0) {
            sme_cols(out + (size_t)t * os, os, w, ws, bias, rows, n, a->qb, Ts - t, add,
                     xp + (size_t)t * n, dp + (size_t)t * nb);
            sme_leave(u);
            break;
        }
        const uint32_t nc = Ts - t < PK_SME_PIECE ? Ts - t : PK_SME_PIECE;
        const pk_act piece = { a->q + (size_t)t * n, a->d + (size_t)t * nb, n, a->qb, nc };
        q8_neon(out + (size_t)t * os, os, w, ws, bias, rows, &piece, add);
        t += nc;
    }
    sme_rest(out, os, w, ws, bias, rows, a, add, Ts);
}

/* pk_k_gemm_q8: a call that packs its own columns, as many sixteens at a
 * time as the thread's 64 KB holds (4 at 1024 inputs), each of those
 * SMOPA's where the unit has a place as it comes to them and SDOT's where
 * not: the diarizer's products, and any caller with no packed columns to
 * give. One thread loses a third of SMOPA's rate to the packing in slices
 * of 64 rows (511 to 578 G against 786 to 804, CLIMB.md, 2026-11-23). An
 * input wider than PK_SME_N and blocks no multiple of 32 (none of the
 * model's) are the NEON tiles'. */
static void k_gemm_q8(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                      uint32_t rows, const pk_act *a, int add) {
    const uint32_t n = a->n, nb = n / a->qb;
    static _Thread_local _Alignas(64) int8_t xp[16 * PK_SME_N];
    static _Thread_local _Alignas(64) float dp[16 * (PK_SME_N / 32)];
    const uint32_t Ts = n > PK_SME_N || a->qb % 32 ? 0 : sme_takes(a->T);
    const uint32_t step = 16 * (PK_SME_N / (n < PK_SME_N ? n : PK_SME_N));
    for (uint32_t t = 0; t < Ts; t += step) {
        const uint32_t nc = Ts - t < step ? Ts - t : step;
        const int u = sme_enter();
        if (u >= 0) {
            for (uint32_t c = 0; c < nc; c += 16)
                k_act_pack(xp + (size_t)c * n, dp + (size_t)c * nb, a, t + c);
            sme_cols(out + (size_t)t * os, os, w, ws, bias, rows, n, a->qb, nc, add, xp, dp);
            sme_leave(u);
        } else {
            const pk_act piece = { a->q + (size_t)t * n, a->d + (size_t)t * nb, n, a->qb, nc };
            q8_neon(out + (size_t)t * os, os, w, ws, bias, rows, &piece, add);
        }
    }
    sme_rest(out, os, w, ws, bias, rows, a, add, Ts);
}
#else
static void k_gemm_q8(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                      uint32_t rows, const pk_act *a, int add) {
    q8_neon(out, os, w, ws, bias, rows, a, add);
}
#endif /* PK_NEON_SME */

/* ------------------------------------------------------ float products --- */

/* gcc's scheduling before register allocation hoists a tile's sixteen
 * weight loads ahead of its sixteen accumulators and spills them: on a Pi
 * 5 (gcc 14.2) the attention's products ran at 71% of FMLA's peak with it
 * and 86% without, 870 ms of the minute against 727, while the int8 tile
 * above needs it (1977 ms without it against 1976 with). Taking the inputs
 * two at a time to make room spilled nothing and ran slower still, 920 ms
 * (backend/neon-dp/CLIMB.md). The A53, in order, is the other way round:
 * the scheduled code with its spills is the faster there, 2035 ms of
 * attention a minute against 2312 (backend/neon/CLIMB.md), so the pass is
 * turned off for neon-dp only. Clang does not have the pass. */
#if defined(__GNUC__) && !defined(__clang__) && defined(PK_NEON_DOTPROD)
#pragma GCC push_options
#pragma GCC optimize("no-schedule-insns")
#endif

/* MR vectors of 4 rows by NC columns of out, accumulated in registers.
 * Vector m is lanes 4(m%4) .. 4(m%4)+3 of panel m/4, so a tile of 16 rows
 * is one panel and reads its weights as one stream. The inputs are taken
 * four k at a time, one vector per column, each broadcast from its lane by
 * the multiply (FMLA by element). vadito's kernel, with its bias optional. */
static inline __attribute__((always_inline))
void f32_tile(float *out, size_t os, const float *w, uint32_t ld, uint32_t n,
              const float *x, size_t xs, const float *bias, size_t bs, int relu,
              const int MR, const int NC) {
    float32x4_t acc[16][4];
    for (int c = 0; c < NC; c++)
        for (int m = 0; m < MR; m++)
            acc[m][c] = vdupq_n_f32(0.0f);
    uint32_t k = 0;
    for (; k + 4 <= n; k += 4) {
        float32x4_t xv[4];
        for (int c = 0; c < NC; c++) xv[c] = vld1q_f32(x + c * xs + k);
        for (int m = 0; m < MR; m++) {
            const float *wm = w + (size_t)(m / 4) * ld * 16 + 16 * (size_t)k + 4 * (m % 4);
            float32x4_t a = vld1q_f32(wm), b = vld1q_f32(wm + 16);
            float32x4_t d = vld1q_f32(wm + 32), e = vld1q_f32(wm + 48);
            for (int c = 0; c < NC; c++) {
                acc[m][c] = vfmaq_laneq_f32(acc[m][c], a, xv[c], 0);
                acc[m][c] = vfmaq_laneq_f32(acc[m][c], b, xv[c], 1);
                acc[m][c] = vfmaq_laneq_f32(acc[m][c], d, xv[c], 2);
                acc[m][c] = vfmaq_laneq_f32(acc[m][c], e, xv[c], 3);
            }
        }
    }
    for (; k < n; k++)
        for (int m = 0; m < MR; m++) {
            float32x4_t a = vld1q_f32(w + (size_t)(m / 4) * ld * 16 + 16 * (size_t)k + 4 * (m % 4));
            for (int c = 0; c < NC; c++) acc[m][c] = vfmaq_n_f32(acc[m][c], a, x[c * xs + k]);
        }
    /* the bias, then ref's v > 0 ? v : 0: FMAXNM is 0 for a NaN too */
    const float32x4_t zero = vdupq_n_f32(0.0f);
    for (int c = 0; c < NC; c++)
        for (int m = 0; m < MR; m++) {
            float32x4_t v = vaddq_f32(acc[m][c], bias ? vld1q_f32(bias + c * bs + 4 * m) : zero);
            if (relu) v = vmaxnmq_f32(v, zero);
            vst1q_f32(out + c * os + 4 * m, v);
        }
}

static void k_gemm_f32(float *out, size_t os, const float *w, uint32_t ld, uint32_t rows, uint32_t n,
                       const float *x, size_t xs, uint32_t T,
                       const float *bias, size_t bs, int relu) {
    if (T == 1 && rows % 64 == 0) {
        for (uint32_t r = 0; r < rows; r += 64)
            f32_tile(out + r, os, w + (size_t)r * ld, ld, n, x, xs, bias ? bias + r : NULL, bs,
                     relu, 16, 1);
        return;
    }
    for (uint32_t r = 0; r < rows; r += 16) {
        const float *wp = w + (size_t)r * ld;
        for (uint32_t t = 0; t < T; t += 4) {
            float *o = out + t * os + r;
            const float *xt = x + t * xs, *bt = bias ? bias + t * bs + r : NULL;
            switch (T - t < 4 ? T - t : 4) {
            case 4: f32_tile(o, os, wp, ld, n, xt, xs, bt, bs, relu, 4, 4); break;
            case 3: f32_tile(o, os, wp, ld, n, xt, xs, bt, bs, relu, 4, 3); break;
            case 2: f32_tile(o, os, wp, ld, n, xt, xs, bt, bs, relu, 4, 2); break;
            default: f32_tile(o, os, wp, ld, n, xt, xs, bt, bs, relu, 4, 1); break;
            }
        }
    }
}

#ifdef PK_NEON_SME
/* The float products on SME's FMOPA (the neon-sme build), which adds the
 * outer product of two vectors of 16 floats to a tile: ZA[i][j] += zn[i]
 * zm[j], each element one fused multiply-add - 256 an instruction where
 * FMLA's is 4. A panel's 16 rows at one k are 16 floats in a row, so zm is
 * the matrix as it lies; zn is 16 columns' x at that k, and a tile's row j
 * is then column j's 16 outputs with their chains in ref's order. Up to
 * four panels take a k's FMOPAs at once, a tile each, which is what keeps
 * four chains between an element's own two. One thread with a unit to
 * itself does 470 to 750 G multiply-adds a second at the attention's
 * shapes where the FMLA tile above does 56 to 65, and an M4 Pro's 12
 * threads 1600 to 1730 G with four of them here and eight at FMLA,
 * against 450 to 470 with all at FMLA (CLIMB.md, 2026-11-23).
 *
 * Its bits are fmaf's but for a NaN: an instruction that writes ZA honours
 * FPCR's rounding and its subnormals as FMLA does and generates the default
 * NaN where FMLA keeps an operand's sign and payload (the Arm ARM, D22.6;
 * CLIMB.md's probe). A NaN stays one down its chain, so an output is one
 * here exactly where ref's is, and every other output is ref's bits: the
 * tiles are folded by FMAX on their way out, which keeps a NaN, and a
 * block of columns that held one is done again by FMLA. */

/* The longest product FMOPA takes: 16 columns of it turned are 64 KB of
 * the thread's own. The attention's longest is a chunk's frames, 1024 of
 * them 82 s; a longer one is FMLA's. */
#define PK_SME_FN 1024

/* A call's last column, when it is one alone, is FMLA's: FMOPA multiplies
 * 16 whatever it is given, and a block of the attention's of four columns
 * or fewer costs it 1660 to 1850 ns on a unit shared with one other thread
 * and 915 to 1140 ns on its own, where one column costs FMLA 1510 to 2000
 * ns and two 2180 to 2870 (CLIMB.md, 2026-11-23, by columns). */
#define PK_SME_FSHORT 2

/* one k of tile p: x's 16 columns by the 16 rows of the panel at wq */
#define SME_F32_K(p, wq) svmopa_za32_f32_m(p, pg, pg, xv, svld1_f32(pg, (wq) + 16 * (size_t)k))
/* row j + i of tile p, column c + j + i's outputs of panel r / 16 + p, as
 * ref ends them: the bias or ref's 0.0f added (a chain can end at -0, which
 * the sum makes +0), then v > 0 ? v : 0, which FMAXNM is for a NaN too */
#define SME_F32_ROW(p, i)                                                               \
    if (j + (i) < nt) {                                                                 \
        const size_t at = (size_t)(c + j + (i));                                        \
        svfloat32_t y = svget4_f32(v, i);                                               \
        y = svadd_f32_x(pg, y, bias ? svld1_f32(pg, bias + at * bs + r + 16 * (p)) : zero); \
        if (relu)                                                                       \
            y = svmaxnm_f32_x(pg, y, zero);                                             \
        svst1_f32(pg, out + at * os + r + 16 * (p), y);                                 \
    }
/* tile p out, four rows a read, folded into nan on the way */
#define SME_F32_OUT(p)                                                                  \
    for (uint32_t j = 0; j < nt; j += 4) {                                              \
        const svfloat32x4_t v = svread_hor_za32_f32_vg4(p, j);                          \
        nan = svmax_f32_x4(nan, v);                                                     \
        SME_F32_ROW(p, 0) SME_F32_ROW(p, 1) SME_F32_ROW(p, 2) SME_F32_ROW(p, 3)         \
    }

/* Columns [0, nc) of x by every panel of the call, 16 columns a block, on
 * FMOPA: the columns it finished, which are nc, or fewer where a block's
 * tiles held a NaN - that block, the first not counted, is written and is
 * to be done again. xp is 16 * n floats of the thread's own.
 *
 * A block's x is turned first, in ZA itself: 16 k of each column are
 * loaded across a tile's rows and stored down its columns, 32 instructions
 * for 256 floats where NEON's 4 by 4 transposes are 256. The values'
 * product, one group of panels to a turn of a chunk's frames, runs half as
 * fast with NEON's (300 G against 470 to 600, CLIMB.md, 2026-11-23). The
 * rows of columns past nc stay the zeros svzero_za left, whose chains stay
 * 0, and a load past n is masked. */
__arm_new("za") __arm_locally_streaming
static uint32_t sme_f32_cols(float *out, size_t os, const float *w, uint32_t ld, uint32_t rows,
                             uint32_t n, const float *x, size_t xs, uint32_t nc,
                             const float *bias, size_t bs, int relu, float *xp) {
    const svbool_t pg = svptrue_b32();
    const svfloat32_t zero = svdup_f32(0.0f);
    for (uint32_t c = 0; c < nc; c += 16) {
        const uint32_t nt = nc - c < 16 ? nc - c : 16;
        svfloat32x4_t nan = svcreate4_f32(zero, zero, zero, zero);
        svzero_za();
        for (uint32_t k = 0; k < n; k += 16) {
            const svbool_t pk = svwhilelt_b32_u32(k, n);
            for (uint32_t j = 0; j < nt; j++)
                svld1_hor_za32(0, j, pk, x + (size_t)(c + j) * xs + k);
            for (uint32_t i = 0; i < 16 && k + i < n; i++)
                svst1_ver_za32(0, i, pg, xp + 16 * (size_t)(k + i));
        }
        for (uint32_t r = 0; r < rows; r += 64) {
            const uint32_t np = rows - r < 64 ? (rows - r) / 16 : 4;
            const float *w0 = w + (size_t)r * ld, *w1 = w0 + (size_t)16 * ld;
            const float *w2 = w1 + (size_t)16 * ld, *w3 = w2 + (size_t)16 * ld;
            svzero_za();
            for (uint32_t k = 0; k < n; k++) {
                const svfloat32_t xv = svld1_f32(pg, xp + 16 * (size_t)k);
                SME_F32_K(0, w0);
                if (np > 1) SME_F32_K(1, w1);
                if (np > 2) SME_F32_K(2, w2);
                if (np > 3) SME_F32_K(3, w3);
            }
            SME_F32_OUT(0)
            if (np > 1) SME_F32_OUT(1)
            if (np > 2) SME_F32_OUT(2)
            if (np > 3) SME_F32_OUT(3)
        }
        const svfloat32_t m = svmax_f32_x(pg, svmax_f32_x(pg, svget4_f32(nan, 0), svget4_f32(nan, 1)),
                                          svmax_f32_x(pg, svget4_f32(nan, 2), svget4_f32(nan, 3)));
        if (svptest_any(pg, svcmpuo_f32(pg, m, m)))
            return c;
    }
    return nc;
}
#undef SME_F32_K
#undef SME_F32_ROW
#undef SME_F32_OUT

/* pk_k_gemm_f32 in the neon-sme build: a call's columns on FMOPA from the
 * first sixteen at which the unit has a place (sme_enter, the place
 * SMOPA's threads take), by FMLA (k_gemm_f32, above) in sixteens until
 * then, and a last one alone by FMLA (PK_SME_FSHORT): the VAD's one column
 * a call as it streams never leaves NEON. A call whose bias is its out is
 * FMLA's whole, since a block done again would read the bias it had
 * written over. */
static void k_gemm_f32_sme(float *out, size_t os, const float *w, uint32_t ld, uint32_t rows,
                           uint32_t n, const float *x, size_t xs, uint32_t T,
                           const float *bias, size_t bs, int relu) {
    static _Thread_local _Alignas(64) float xp[16 * PK_SME_FN];
    const uint32_t Ts = n > PK_SME_FN || bias == out ? 0 : T % 16 >= PK_SME_FSHORT ? T : T & ~15u;
    for (uint32_t t = 0; t < Ts;) {
        const int u = sme_enter();
        if (u >= 0) {
            t += sme_f32_cols(out + (size_t)t * os, os, w, ld, rows, n, x + (size_t)t * xs, xs, Ts - t,
                              bias ? bias + (size_t)t * bs : NULL, bs, relu, xp);
            sme_leave(u);
            if (t == Ts)
                break;
        }
        /* no place at the unit, or a block that held a NaN: FMLA's sixteen */
        const uint32_t nc = Ts - t < 16 ? Ts - t : 16;
        k_gemm_f32(out + (size_t)t * os, os, w, ld, rows, n, x + (size_t)t * xs, xs, nc,
                   bias ? bias + (size_t)t * bs : NULL, bs, relu);
        t += nc;
    }
    if (Ts < T)
        k_gemm_f32(out + (size_t)Ts * os, os, w, ld, rows, n, x + (size_t)Ts * xs, xs, T - Ts,
                   bias ? bias + (size_t)Ts * bs : NULL, bs, relu);
}
#endif /* PK_NEON_SME */

/* down to here: a caller of the tiles that took them inline outside it
 * would compile them with the pass on */
#if defined(__GNUC__) && !defined(__clang__) && defined(PK_NEON_DOTPROD)
#pragma GCC pop_options
#endif

/* ------------------------------------------------- reductions and rows --- */

static void k_layernorm(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                        const float *w, const float *b, float eps) {
    for (uint32_t t = 0; t < T; t++) {
        const float *v = x + t * xs;
        float *o = out + t * os;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (uint32_t i = 0; i < n; i += 16) {
            a0 = vaddq_f32(a0, vld1q_f32(v + i));
            a1 = vaddq_f32(a1, vld1q_f32(v + i + 4));
            a2 = vaddq_f32(a2, vld1q_f32(v + i + 8));
            a3 = vaddq_f32(a3, vld1q_f32(v + i + 12));
        }
        float mean = lanes_sum(a0, a1, a2, a3) / (float)n;
        float32x4_t mv = vdupq_n_f32(mean);
        a0 = a1 = a2 = a3 = vdupq_n_f32(0);
        for (uint32_t i = 0; i < n; i += 16) {
            float32x4_t c0 = vsubq_f32(vld1q_f32(v + i), mv), c1 = vsubq_f32(vld1q_f32(v + i + 4), mv);
            float32x4_t c2 = vsubq_f32(vld1q_f32(v + i + 8), mv), c3 = vsubq_f32(vld1q_f32(v + i + 12), mv);
            a0 = vaddq_f32(a0, vmulq_f32(c0, c0));
            a1 = vaddq_f32(a1, vmulq_f32(c1, c1));
            a2 = vaddq_f32(a2, vmulq_f32(c2, c2));
            a3 = vaddq_f32(a3, vmulq_f32(c3, c3));
        }
        float var = lanes_sum(a0, a1, a2, a3) / (float)n;
        float32x4_t rv = vdupq_n_f32(1.0f / sqrtf(var + eps));
        for (uint32_t i = 0; i < n; i += 4) {
            float32x4_t y = vmulq_f32(vmulq_f32(vsubq_f32(vld1q_f32(v + i), mv), rv), vld1q_f32(w + i));
            vst1q_f32(o + i, vaddq_f32(y, vld1q_f32(b + i)));
        }
    }
}

static void k_rmsnorm(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                      const float *w, float eps) {
    for (uint32_t t = 0; t < T; t++) {
        const float *v = x + t * xs;
        float *o = out + t * os;
        float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
        for (uint32_t i = 0; i < n; i += 16) {
            float32x4_t c0 = vld1q_f32(v + i), c1 = vld1q_f32(v + i + 4);
            float32x4_t c2 = vld1q_f32(v + i + 8), c3 = vld1q_f32(v + i + 12);
            a0 = vaddq_f32(a0, vmulq_f32(c0, c0));
            a1 = vaddq_f32(a1, vmulq_f32(c1, c1));
            a2 = vaddq_f32(a2, vmulq_f32(c2, c2));
            a3 = vaddq_f32(a3, vmulq_f32(c3, c3));
        }
        float ms = lanes_sum(a0, a1, a2, a3) / (float)n;
        float32x4_t rv = vdupq_n_f32(1.0f / sqrtf(ms + eps));
        for (uint32_t i = 0; i < n; i += 16) {
            vst1q_f32(o + i, vmulq_f32(vmulq_f32(vld1q_f32(v + i), rv), vld1q_f32(w + i)));
            vst1q_f32(o + i + 4, vmulq_f32(vmulq_f32(vld1q_f32(v + i + 4), rv), vld1q_f32(w + i + 4)));
            vst1q_f32(o + i + 8, vmulq_f32(vmulq_f32(vld1q_f32(v + i + 8), rv), vld1q_f32(w + i + 8)));
            vst1q_f32(o + i + 12, vmulq_f32(vmulq_f32(vld1q_f32(v + i + 12), rv), vld1q_f32(w + i + 12)));
        }
    }
}

static void k_softmax(float *x, uint32_t n, float scale) {
    const float32x4_t sv = vdupq_n_f32(scale);
    float32x4_t mv = vdupq_n_f32(-INFINITY);
    uint32_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t y = vmulq_f32(vld1q_f32(x + i), sv);
        vst1q_f32(x + i, y);
        mv = vmaxnmq_f32(mv, y);
    }
    float m = vmaxnmvq_f32(mv);
    for (; i < n; i++) {
        x[i] = x[i] * scale;
        m = fmaxf(m, x[i]);
    }
    /* lane i % 16 takes element i: vector j of four holds lanes 4j .. 4j+3 */
    const float32x4_t mm = vdupq_n_f32(m);
    float32x4_t a[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    for (i = 0; i + 4 <= n; i += 4) {
        float32x4_t e = v_exp(vsubq_f32(vld1q_f32(x + i), mm));
        vst1q_f32(x + i, e);
        a[(i / 4) % 4] = vaddq_f32(a[(i / 4) % 4], e);
    }
    float tail[16] = { 0 };
    vst1q_f32(tail, a[0]);
    vst1q_f32(tail + 4, a[1]);
    vst1q_f32(tail + 8, a[2]);
    vst1q_f32(tail + 12, a[3]);
    for (; i < n; i++) {
        x[i] = pk_expf(x[i] - m);
        tail[i % 16] += x[i];
    }
    float inv = 1.0f / lanes_sum(vld1q_f32(tail), vld1q_f32(tail + 4), vld1q_f32(tail + 8),
                                 vld1q_f32(tail + 12));
    const float32x4_t iv = vdupq_n_f32(inv);
    for (i = 0; i + 4 <= n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), iv));
    for (; i < n; i++) x[i] = x[i] * inv;
}

static void k_silu(float *x, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, v_silu(vld1q_f32(x + i)));
    for (; i < n; i++) x[i] = x[i] * pk_sigmoidf(x[i]);
}

/* GigaAM's swish and gate (backend/kernels.h), ref's operations lane for
 * lane, four floats at a time where core/ ran one */
static void k_swish(float *x, size_t n, const float *p) {
    const float32x4_t a = vdupq_n_f32(p[0]), b = vdupq_n_f32(p[1]), c = vdupq_n_f32(p[2]),
                      d = vdupq_n_f32(p[3]);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const float32x4_t v = vld1q_f32(x + i), u = vaddq_f32(vmulq_f32(a, v), b);
        const float32x4_t s = vmulq_f32(u, v_sigmoid(u));
        vst1q_f32(x + i, vaddq_f32(vaddq_f32(s, vmulq_f32(c, v)), d));
    }
    for (; i < n; i++) {
        const float v = x[i], u = p[0] * v + p[1];
        x[i] = u * pk_sigmoidf(u) + p[2] * v + p[3];
    }
}

static void k_gate(float *out, const float *a, const float *g, size_t n) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(out + i, vmulq_f32(vld1q_f32(a + i), v_sigmoid(vld1q_f32(g + i))));
    for (; i < n; i++) out[i] = a[i] * pk_sigmoidf(g[i]);
}

/* Four vectors a step. One vector's chain, the polynomial in t and then
 * exp's, is about 100 cycles of dependent instructions, which the A76's
 * window cannot overlap with the next step's; four chains interleave.
 * 4.00 and 4.45 ns a value on the A76 under gcc and clang against one
 * vector's 6.54 and 6.37, and 25.5 and 19.8 on the A53 against 40.0 and
 * 37.1 (CLIMB.md, 2026-11-09). */
static void k_gelu(float *x, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t a = v_gelu(vld1q_f32(x + i)), b = v_gelu(vld1q_f32(x + i + 4));
        float32x4_t c = v_gelu(vld1q_f32(x + i + 8)), d = v_gelu(vld1q_f32(x + i + 12));
        vst1q_f32(x + i, a), vst1q_f32(x + i + 4, b), vst1q_f32(x + i + 8, c), vst1q_f32(x + i + 12, d);
    }
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, v_gelu(vld1q_f32(x + i)));
    for (; i < n; i++) x[i] = x[i] * 0.5f * (1.0f + pk_erff(x[i] * PK_SQRT1_2F));
}

static void k_glu(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n) {
    for (uint32_t t = 0; t < T; t++) {
        const float *a = x + t * xs;
        float *o = out + t * os;
        for (uint32_t i = 0; i < n; i += 4)
            vst1q_f32(o + i, vmulq_f32(vld1q_f32(a + i), v_sigmoid(vld1q_f32(a + n + i))));
    }
}

/* The convolution module's depthwise convolution 64 channels and 64 frames
 * at a time and, in that, four channels by eight frames at once: eight
 * chains of FMAs in flight, where a frame at a time was one chain. The taps
 * are turned tap-major on the stack first. The frames whose taps would read
 * past either end are taken one at a time, those taps skipped, as ref. */
#define PK_DW_KMAX 63          /* the model file's bound (core/model.c) */
#define DW_TB 64

static float32x4_t dw_one(const float *x, size_t xs, uint32_t T, const float *wg, uint32_t K,
                          uint32_t t) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (uint32_t j = 0; j < K; j++) {
        int64_t s = (int64_t)t + j - K / 2;
        if (s >= 0 && s < T)
            acc = vfmaq_f32(acc, vld1q_f32(wg + 4 * j), vld1q_f32(x + (size_t)s * xs));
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
                wt[(c / 4) * K * 4 + j * 4 + c % 4] = w[(size_t)(c0 + c) * K + j];
        for (uint32_t t0 = 0; t0 < T; t0 += DW_TB) {
            const uint32_t t1 = T - t0 < DW_TB ? T : t0 + DW_TB;
            const uint32_t lo = t0 > h ? t0 : h, hi = t1 < end ? t1 : end;
            for (uint32_t c = 0; c < cn; c += 4) {
                const float *wg = wt + (size_t)(c / 4) * K * 4, *xc = x + c0 + c;
                const float32x4_t bv = vld1q_f32(b + c0 + c);
                float *oc = out + c0 + c;
                uint32_t t = t0;
                if (hi >= lo + 8) {
                    for (; t < lo; t++)
                        vst1q_f32(oc + (size_t)t * os, v_silu(vaddq_f32(dw_one(xc, xs, T, wg, K, t), bv)));
                    /* the last eight overlap the eight before when hi - lo is not a multiple */
                    for (; t < hi; t += 8) {
                        const uint32_t g = t + 8 <= hi ? t : hi - 8;
                        float32x4_t acc[8];
                        for (int q = 0; q < 8; q++)
                            acc[q] = vdupq_n_f32(0.0f);
                        for (uint32_t j = 0; j < K; j++) {
                            const float32x4_t wj = vld1q_f32(wg + 4 * j);
                            const float *p = xc + (size_t)(g + j - h) * xs;
                            for (int q = 0; q < 8; q++)
                                acc[q] = vfmaq_f32(acc[q], wj, vld1q_f32(p + (size_t)q * xs));
                        }
                        for (int q = 0; q < 8; q++)
                            vst1q_f32(oc + (size_t)(g + q) * os, v_silu(vaddq_f32(acc[q], bv)));
                    }
                    t = hi;
                }
                for (; t < t1; t++)
                    vst1q_f32(oc + (size_t)t * os, v_silu(vaddq_f32(dw_one(xc, xs, T, wg, K, t), bv)));
            }
        }
    }
}

/* The subsampling's 3x3 convolutions a row of output at a time and, in it,
 * four channels by eight columns at once: eight chains of FMAs in flight,
 * where a column at a time was one chain, four cycles a link, and the whole
 * block a channel group at a time read every row of a 2 MB input once a
 * group. A row's three input rows stay in L2. Each column's taps are ref's,
 * in ref's order: the rows outside the image are left out of every column,
 * and the columns a tap would read past an edge (the first, and the last of
 * an odd width) are taken one at a time. The weights are put tap-major
 * first, CONV_CW channels at a time, a group's nine taps one run. */
#define CONV_CW 256

typedef struct {
    const float *row[3];     /* the input rows inside the image, column 0 */
    int di[3], n;            /* each one's tap row */
    uint32_t cin;
} conv_rows;

/* column f alone, the taps past either edge skipped */
static float32x4_t conv_col(const conv_rows *r, const float *wg, uint32_t f, uint32_t Fi,
                            uint32_t c, int depthwise) {
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int i = 0; i < r->n; i++)
        for (int dj = 0; dj < 3; dj++) {
            int64_t fi = 2 * (int64_t)f + dj - 1;
            if (fi < 0 || fi >= Fi)
                continue;
            const float *p = r->row[i] + (size_t)fi * r->cin;
            float32x4_t v = depthwise ? vld1q_f32(p + c) : vld1q_dup_f32(p);
            acc = vfmaq_f32(acc, vld1q_f32(wg + (3 * r->di[i] + dj) * 4), v);
        }
    return acc;
}

/* columns f .. f+7, every tap inside the image */
static inline __attribute__((always_inline))
void conv_8(float32x4_t acc[8], const conv_rows *r, const float *wg, uint32_t f, uint32_t c,
            int depthwise) {
    const size_t s = r->cin;
    for (int q = 0; q < 8; q++)
        acc[q] = vdupq_n_f32(0.0f);
    for (int i = 0; i < r->n; i++) {
        const float *p = r->row[i] + (size_t)(2 * f - 1) * s + (depthwise ? c : 0);
        const float *wk = wg + 3 * r->di[i] * 4;
        const float32x4_t w0 = vld1q_f32(wk), w1 = vld1q_f32(wk + 4), w2 = vld1q_f32(wk + 8);
        for (int q = 0; q < 8; q++) {
            const float *x = p + (size_t)(2 * q) * s;
            float32x4_t x0 = depthwise ? vld1q_f32(x) : vld1q_dup_f32(x);
            float32x4_t x1 = depthwise ? vld1q_f32(x + s) : vld1q_dup_f32(x + s);
            float32x4_t x2 = depthwise ? vld1q_f32(x + 2 * s) : vld1q_dup_f32(x + 2 * s);
            acc[q] = vfmaq_f32(vfmaq_f32(vfmaq_f32(acc[q], w0, x0), w1, x1), w2, x2);
        }
    }
}

static inline float32x4_t conv_out(float32x4_t acc, float32x4_t bv, int relu) {
    float32x4_t v = vaddq_f32(acc, bv);
    const float32x4_t zero = vdupq_n_f32(0.0f);
    return relu ? vbslq_f32(vcgtq_f32(v, zero), v, zero) : v;
}

static void conv_row(float *o, const conv_rows *r, const float *wt, const float *b, uint32_t cn,
                     uint32_t C, uint32_t Fi, int depthwise, int relu) {
    const uint32_t Fo = (Fi + 1) / 2, fe = Fi % 2 ? Fo - 1 : Fo;   /* [1, fe): no edge */
    for (uint32_t c = 0; c < cn; c += 4) {
        const float *wg = wt + (size_t)(c / 4) * 36;
        const float32x4_t bv = vld1q_f32(b + c);
        uint32_t f = 0;
        if (fe > 8) {
            vst1q_f32(o + c, conv_out(conv_col(r, wg, 0, Fi, c, depthwise), bv, relu));
            /* the last eight overlap the eight before when fe - 1 is not a multiple */
            for (f = 1; f < fe; f += 8) {
                const uint32_t g = f + 8 <= fe ? f : fe - 8;
                float32x4_t acc[8];
                if (depthwise)
                    conv_8(acc, r, wg, g, c, 1);
                else
                    conv_8(acc, r, wg, g, c, 0);
                for (int q = 0; q < 8; q++)
                    vst1q_f32(o + (size_t)(g + q) * C + c, conv_out(acc[q], bv, relu));
            }
            f = fe;
        }
        for (; f < Fo; f++)
            vst1q_f32(o + (size_t)f * C + c, conv_out(conv_col(r, wg, f, Fi, c, depthwise), bv, relu));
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
                wt[(c / 4) * 36 + k * 4 + c % 4] = w[(size_t)(c0 + c) * 9 + k];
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
    for (uint32_t j = 0; j < H; j += 4) {
        float32x4_t i = v_sigmoid(vld1q_f32(g + j));
        float32x4_t f = v_sigmoid(vld1q_f32(g + H + j));
        float32x4_t u = v_tanh(vld1q_f32(g + 2 * H + j));
        float32x4_t o = v_sigmoid(vld1q_f32(g + 3 * H + j));
        float32x4_t cj = vaddq_f32(vmulq_f32(f, vld1q_f32(c + j)), vmulq_f32(i, u));
        vst1q_f32(c + j, cj);
        vst1q_f32(h + j, vmulq_f32(o, v_tanh(cj)));
    }
}

/* --------------------------------------------------------------- STFT --- */

/* the 4x4 transpose: r[i] lane j becomes r[j] lane i */
static inline void transpose4(float32x4_t r[4]) {
    float32x4_t t0 = vtrn1q_f32(r[0], r[1]), t1 = vtrn2q_f32(r[0], r[1]);
    float32x4_t t2 = vtrn1q_f32(r[2], r[3]), t3 = vtrn2q_f32(r[2], r[3]);
    r[0] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    r[1] = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
    r[2] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
    r[3] = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

/* backend/ref's real FFT with four windows in four lanes. Every line is
 * ref's line on vectors, so a lane's power spectrum is ref's bits. The
 * windows come in four samples at a time, transposed so that a vector is
 * one sample of each window, and the spectra go out the same way. */
static void k_stft(float *out, size_t os, const float *const *x, uint32_t count,
                   const pk_fft *f, float *scratch) {
    const uint32_t n = f->n, m = n / 2;
    const float *w = f->window, *fc = f->fcos, *fs = f->fsin;
    float32x4_t *zr = (float32x4_t *)(void *)scratch, *zi = zr + m;
    for (uint32_t w0 = 0; w0 < count; w0 += 4) {
        const float *xs[4];
        for (int i = 0; i < 4; i++) xs[i] = x[w0 + i < count ? w0 + i : count - 1];
        for (uint32_t s = 0; s < n; s += 4) {
            float32x4_t r[4] = { vld1q_f32(xs[0] + s), vld1q_f32(xs[1] + s),
                                 vld1q_f32(xs[2] + s), vld1q_f32(xs[3] + s) };
            transpose4(r);                        /* r[i] is sample s + i of each window */
            zr[f->rev[s / 2]] = vmulq_n_f32(r[0], w[s]);
            zi[f->rev[s / 2]] = vmulq_n_f32(r[1], w[s + 1]);
            zr[f->rev[s / 2 + 1]] = vmulq_n_f32(r[2], w[s + 2]);
            zi[f->rev[s / 2 + 1]] = vmulq_n_f32(r[3], w[s + 3]);
        }
        for (uint32_t len = 2; len <= m; len *= 2) {
            uint32_t half = len / 2, step = n / len;
            for (uint32_t s = 0; s < m; s += len)
                for (uint32_t j = 0; j < half; j++) {
                    float cs = fc[j * step], sn = fs[j * step];
                    uint32_t p = s + j, q = p + half;
                    float32x4_t tr = vaddq_f32(vmulq_n_f32(zr[q], cs), vmulq_n_f32(zi[q], sn));
                    float32x4_t ti = vsubq_f32(vmulq_n_f32(zi[q], cs), vmulq_n_f32(zr[q], sn));
                    zr[q] = vsubq_f32(zr[p], tr);
                    zi[q] = vsubq_f32(zi[p], ti);
                    zr[p] = vaddq_f32(zr[p], tr);
                    zi[p] = vaddq_f32(zi[p], ti);
                }
        }
        /* bins 0 .. m, four at a time; bin m has a block of its own */
        float32x4_t o[4], em = vsubq_f32(zr[0], zi[0]), top = vmulq_f32(em, em);
        for (uint32_t k0 = 0; k0 < m; k0 += 4) {
            for (uint32_t i = 0; i < 4; i++) {
                uint32_t k = k0 + i;
                if (k == 0) {
                    float32x4_t e0 = vaddq_f32(zr[0], zi[0]);
                    o[i] = vmulq_f32(e0, e0);
                    continue;
                }
                float32x4_t ar = zr[k], ai = zi[k], br = zr[m - k], bi = zi[m - k];
                float32x4_t er = vmulq_n_f32(vaddq_f32(ar, br), 0.5f);
                float32x4_t ei = vmulq_n_f32(vsubq_f32(ai, bi), 0.5f);
                float32x4_t odr = vmulq_n_f32(vaddq_f32(ai, bi), 0.5f);
                float32x4_t odi = vmulq_n_f32(vsubq_f32(ar, br), -0.5f);
                float32x4_t re = vaddq_f32(er, vaddq_f32(vmulq_n_f32(odr, fc[k]), vmulq_n_f32(odi, fs[k])));
                float32x4_t im = vaddq_f32(ei, vsubq_f32(vmulq_n_f32(odi, fc[k]), vmulq_n_f32(odr, fs[k])));
                o[i] = vaddq_f32(vmulq_f32(re, re), vmulq_f32(im, im));
            }
            transpose4(o);                        /* o[i] is window i's bins k0 .. k0+3 */
            for (uint32_t i = 0; i < 4 && w0 + i < count; i++) vst1q_f32(out + (w0 + i) * os + k0, o[i]);
        }
        float t[4];
        vst1q_f32(t, top);
        for (uint32_t i = 0; i < 4 && w0 + i < count; i++) out[(w0 + i) * os + m] = t[i];
    }
}

/* four floats o apart, a lane each */
static inline float32x4_t rs_lanes(const float *p, size_t o) {
    float32x4_t v = vld1q_dup_f32(p);
    v = vld1q_lane_f32(p + o, v, 1);
    v = vld1q_lane_f32(p + 2 * o, v, 2);
    return vld1q_lane_f32(p + 3 * o, v, 3);
}

/* The resampler's chains, four blocks at a time at each phase: a lane a
 * block, the tap broadcast and the four inputs, orig floats apart, loaded
 * to their lanes, each lane ref's chain (FMLA is fmaf). Two phases at once
 * keep two chains in flight. The blocks that make no four go one at a
 * time. */
static void k_resample(float *y, const float *x, uint32_t nb, uint32_t orig, uint32_t nw, const float *k,
                       const size_t *at, const uint32_t *first, const uint32_t *len) {
    uint32_t b = 0;
    for (; b + 4 <= nb; b += 4) {
        const float *xb = x + (size_t)b * orig;
        float *yb = y + (size_t)b * nw;
        uint32_t j = 0;
        for (; j + 2 <= nw; j += 2) {
            const float *k0 = k + at[j], *k1 = k + at[j + 1], *x0 = xb + first[j], *x1 = xb + first[j + 1];
            const uint32_t n0 = len[j], n1 = len[j + 1], n = n0 < n1 ? n0 : n1;
            float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0);
            uint32_t m = 0;
            for (; m < n; m++) {
                a0 = vfmaq_n_f32(a0, rs_lanes(x0 + m, orig), k0[m]);
                a1 = vfmaq_n_f32(a1, rs_lanes(x1 + m, orig), k1[m]);
            }
            for (uint32_t r = m; r < n0; r++)
                a0 = vfmaq_n_f32(a0, rs_lanes(x0 + r, orig), k0[r]);
            for (uint32_t r = m; r < n1; r++)
                a1 = vfmaq_n_f32(a1, rs_lanes(x1 + r, orig), k1[r]);
            float t0[4], t1[4];
            vst1q_f32(t0, a0);
            vst1q_f32(t1, a1);
            for (int l = 0; l < 4; l++) {
                yb[(size_t)l * nw + j] = t0[l];
                yb[(size_t)l * nw + j + 1] = t1[l];
            }
        }
        for (; j < nw; j++) {
            const float *kj = k + at[j], *xj = xb + first[j];
            float32x4_t a = vdupq_n_f32(0);
            for (uint32_t m = 0; m < len[j]; m++)
                a = vfmaq_n_f32(a, rs_lanes(xj + m, orig), kj[m]);
            float t[4];
            vst1q_f32(t, a);
            for (int l = 0; l < 4; l++)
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

/* ------------------------------------------------- the speaker embedder --- */

/* The embedder's convolutions put four channels of one position in a
 * vector's lanes, and each lane runs ref's chain for its channel: the sum
 * from 0, a product rounded (FMUL) and then added (FADD) for each tap in
 * ref's order, the bias last. Ref does not fuse these, so no FMLA. A width
 * that is not a multiple of four (B2's are 20, 36, 40) ends with a vector
 * over its last four channels, which computes again what the vector before
 * it wrote.
 *
 * The weights are [channels][taps], and a vector wants one tap of four
 * channels: a call turns them onto its stack first, a vector's taps in a
 * row, E_WT floats at a time. A kernel of more than E_TAPS taps, or an
 * image of fewer than four channels, is ref's. */
#define E_WT 4096               /* 16 KB of a call's stack */
#define E_TAPS 192              /* 3 x 63, and what tests/kcheck's 3 x 59 asks */

/* where vector i of a width C begins */
static inline uint32_t e_vec(uint32_t i, uint32_t C) { return 4 * i + 4 <= C ? 4 * i : C - 4; }

/* w, [C][K], turned for vectors [i0, i0 + nv): wt[(i K + k) 4 + l] is tap
 * k of channel e_vec(i0 + i) + l, and ch[i] that vector's first channel */
static void e_turn(float *wt, uint32_t *ch, const float *w, uint32_t C, uint32_t K, uint32_t i0, uint32_t nv) {
    for (uint32_t i = 0; i < nv; i++) {
        const float *wc = w + (size_t)(ch[i] = e_vec(i0 + i, C)) * K;
        float *o = wt + (size_t)i * K * 4;
        uint32_t k = 0;
        for (; k + 4 <= K; k += 4) {
            float32x4_t r[4] = { vld1q_f32(wc + k), vld1q_f32(wc + K + k), vld1q_f32(wc + 2 * (size_t)K + k),
                                 vld1q_f32(wc + 3 * (size_t)K + k) };
            transpose4(r);
            for (int q = 0; q < 4; q++) vst1q_f32(o + 4 * (k + q), r[q]);
        }
        for (; k < K; k++)
            for (int l = 0; l < 4; l++) o[4 * k + l] = wc[(size_t)l * K + k];
    }
}

/* Two positions a tile, side by side along f, share each weight vector's
 * load: twelve loads for eight multiply-adds of vectors where one position
 * has sixteen. Taken where it measured faster under each compiler its
 * board has: -9% of an embedding at one thread on the M4 Pro (neon-sme),
 * -4 to -6% on GB10 (neon-sve). Not in the A76's build: pi5a's four
 * threads are 2.8% slower with it under clang 19, though one thread is
 * 2.4% faster under gcc 14. The other builds' cores are not measured
 * (CLIMB.md, 2026-12-03). */
#if defined(PK_NEON_SME) || defined(PK_NEON_SVE)
#define E_PAIR 1
#else
#define E_PAIR 0
#endif

/* NV vectors of NP positions of a depthwise convolution, side by side
 * along f, their sums in registers (NV NP of them, eight at most: eight
 * of one position measured no faster, CLIMB.md, 2026-12-03): the
 * positions' nk taps inside the image, tap[n] at off[n] floats from the
 * position in x, in ref's order. xin is the first position's first
 * channel, or with depthwise 0 the image's one for it; a position is cs
 * floats of x. */
static inline __attribute__((always_inline))
void dw2_tile(float *o, const float *xin, const float *wt, const float *b, const uint32_t *ch,
              const ptrdiff_t *off, const uint16_t *tap, uint32_t nk, uint32_t K, size_t cs, uint32_t C,
              const int depthwise, const int NV, const int NP) {
    float32x4_t acc[8], xv[2];
    for (int m = 0; m < NV * NP; m++) acc[m] = vdupq_n_f32(0.0f);
    for (uint32_t n = 0; n < nk; n++) {
        const float *xn = xin + off[n], *wn = wt + 4 * (size_t)tap[n];
        for (int p = 0; p < NP; p++) xv[p] = vld1q_dup_f32(xn + p);
        for (int m = 0; m < NV; m++) {
            const float32x4_t wv = vld1q_f32(wn + (size_t)m * 4 * K);
            for (int p = 0; p < NP; p++) {
                const float32x4_t v = depthwise ? vld1q_f32(xn + p * cs + ch[m]) : xv[p];
                acc[p * NV + m] = vaddq_f32(acc[p * NV + m], vmulq_f32(wv, v));
            }
        }
    }
    for (int p = 0; p < NP; p++)
        for (int m = 0; m < NV; m++) {
            const float32x4_t a = acc[p * NV + m];
            vst1q_f32(o + (size_t)p * C + ch[m], b ? vaddq_f32(a, vld1q_f32(b + ch[m])) : a);
        }
}

/* the nv vectors of NP positions, in tiles */
static inline __attribute__((always_inline))
void dw2_at(float *o, const float *xin, const float *wt, const float *b, const uint32_t *ch, uint32_t nv,
            const ptrdiff_t *off, const uint16_t *tap, uint32_t nk, uint32_t K, size_t cs, uint32_t C,
            const int depthwise, const int NP) {
    uint32_t i = 0;
    for (; i + 4 <= nv; i += 4)
        dw2_tile(o, xin, wt + (size_t)i * 4 * K, b, ch + i, off, tap, nk, K, cs, C, depthwise, 4, NP);
    if (i + 2 <= nv) {
        dw2_tile(o, xin, wt + (size_t)i * 4 * K, b, ch + i, off, tap, nk, K, cs, C, depthwise, 2, NP);
        i += 2;
    }
    if (i < nv) dw2_tile(o, xin, wt + (size_t)i * 4 * K, b, ch + i, off, tap, nk, K, cs, C, depthwise, 1, NP);
}

/* rows [t0, t1) of one block of nv vectors, whose weights wt holds */
static inline __attribute__((always_inline))
void dw2_rows(float *out, const float *x, uint32_t T, uint32_t F, uint32_t C, const float *wt,
              const uint32_t *ch, uint32_t nv, const float *b, uint32_t kt, uint32_t kf, uint32_t t0,
              uint32_t t1, const int depthwise) {
    const uint32_t K = kt * kf, ht = kt / 2, hf = kf / 2;
    const size_t cs = depthwise ? C : 1;
    /* every tap; the taps of a row's positions away from the image's two
     * sides, which are every tap but in the first and last rows; and the
     * taps of a position at a side */
    ptrdiff_t off_in[E_TAPS], off_row[E_TAPS], off_at[E_TAPS];
    uint16_t tap_in[E_TAPS], tap_row[E_TAPS], tap_at[E_TAPS];
    for (uint32_t i = 0; i < kf; i++)
        for (uint32_t j = 0; j < kt; j++) {
            off_in[i * kt + j] = (((ptrdiff_t)j - ht) * F + ((ptrdiff_t)i - hf)) * (ptrdiff_t)cs;
            tap_in[i * kt + j] = (uint16_t)(i * kt + j);
        }
    for (uint32_t t = t0; t < t1; t++) {
        const uint32_t jlo = t < ht ? ht - t : 0, jhi = T - t + ht < kt ? T - t + ht : kt;
        const ptrdiff_t *off_t = off_in;
        const uint16_t *tap_t = tap_in;
        uint32_t nk_t = K;
        if (jlo || jhi < kt) {
            nk_t = 0;
            for (uint32_t i = 0; i < kf; i++)
                for (uint32_t j = jlo; j < jhi; j++) {
                    tap_row[nk_t] = tap_in[i * kt + j];
                    off_row[nk_t++] = off_in[i * kt + j];
                }
            off_t = off_row;
            tap_t = tap_row;
        }
        for (uint32_t f = 0; f < F; f++) {
            const uint32_t ilo = f < hf ? hf - f : 0, ihi = F - f + hf < kf ? F - f + hf : kf;
            const float *xin = x + ((size_t)t * F + f) * cs;
            float *o = out + ((size_t)t * F + f) * C;
            if (ilo || ihi < kf) {
                uint32_t nk = 0;
                for (uint32_t i = ilo; i < ihi; i++)
                    for (uint32_t j = jlo; j < jhi; j++) {
                        tap_at[nk] = tap_in[i * kt + j];
                        off_at[nk++] = off_in[i * kt + j];
                    }
                dw2_at(o, xin, wt, b, ch, nv, off_at, tap_at, nk, K, cs, C, depthwise, 1);
            } else if (E_PAIR && F - (f + 1) + hf >= kf) { /* the next is away from the sides too */
                dw2_at(o, xin, wt, b, ch, nv, off_t, tap_t, nk_t, K, cs, C, depthwise, 2);
                f++;
            } else {
                dw2_at(o, xin, wt, b, ch, nv, off_t, tap_t, nk_t, K, cs, C, depthwise, 1);
            }
        }
    }
}

static void k_dwconv2d(float *out, const float *x, uint32_t T, uint32_t F, uint32_t C, int depthwise,
                       const float *w, const float *b, uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1) {
    const uint32_t K = kt * kf;
    if (C < 4 || K > E_TAPS) {
        pk_kernels_ref.dwconv2d(out, x, T, F, C, depthwise, w, b, kt, kf, t0, t1);
        return;
    }
    /* the vectors, and those a block of turned weights holds */
    const uint32_t nv = (C + 3) / 4, vb = E_WT / (4 * K);
    float wt[E_WT];
    uint32_t ch[E_WT / 4];
    for (uint32_t i0 = 0; i0 < nv; i0 += vb) {
        const uint32_t n = nv - i0 < vb ? nv - i0 : vb;
        e_turn(wt, ch, w, C, K, i0, n);
        if (depthwise)
            dw2_rows(out, x, T, F, C, wt, ch, n, b, kt, kf, t0, t1, 1);
        else
            dw2_rows(out, x, T, F, C, wt, ch, n, b, kt, kf, t0, t1, 0);
    }
}

/* The strided convolution, the same chains over a patch's K taps, none of
 * them outside the image. Output o reads input channel o / (Co / Ci): a
 * vector loads the four inputs from ci[m] on and, where Co is not Ci
 * (`same` 0), TBL puts in each lane the one its output reads. */
#define E_PV 256                /* the vectors a block has a lane table for */

static inline __attribute__((always_inline))
void pc_tile(float *o, const float *xin, const float *wt, const float *b, const uint32_t *ch,
             const uint32_t *ci, const uint8x16_t *lane, const ptrdiff_t *off, uint32_t K,
             const int same, const int NV) {
    float32x4_t acc[4];
    uint8x16_t ln[4];
    for (int m = 0; m < NV; m++) {
        acc[m] = vdupq_n_f32(0.0f);
        ln[m] = lane[m];
    }
    for (uint32_t n = 0; n < K; n++) {
        const float *xn = xin + off[n], *wn = wt + 4 * (size_t)n;
        for (int m = 0; m < NV; m++) {
            float32x4_t v = vld1q_f32(xn + ci[m]);
            if (!same)
                v = vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(v), ln[m]));
            acc[m] = vaddq_f32(acc[m], vmulq_f32(vld1q_f32(wn + (size_t)m * 4 * K), v));
        }
    }
    for (int m = 0; m < NV; m++)
        vst1q_f32(o + ch[m], vaddq_f32(acc[m], vld1q_f32(b + ch[m])));
}

static inline __attribute__((always_inline))
void pc_rows(float *out, const float *x, uint32_t F, uint32_t Ci, uint32_t Co, const float *wt,
             const uint32_t *ch, const uint32_t *ci, const uint8x16_t *lane, uint32_t nv, const float *b,
             uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1, const int same) {
    const uint32_t K = kt * kf, Fi = F * kf;
    ptrdiff_t off[E_TAPS];
    for (uint32_t i = 0; i < kf; i++)
        for (uint32_t j = 0; j < kt; j++) off[i * kt + j] = (ptrdiff_t)(((size_t)j * Fi + i) * Ci);
    for (uint32_t t = t0; t < t1; t++)
        for (uint32_t f = 0; f < F; f++) {
            const float *xin = x + ((size_t)t * kt * Fi + (size_t)f * kf) * Ci;
            float *o = out + ((size_t)t * F + f) * Co;
            uint32_t i = 0;
            for (; i + 4 <= nv; i += 4)
                pc_tile(o, xin, wt + (size_t)i * 4 * K, b, ch + i, ci + i, lane + i, off, K, same, 4);
            if (i + 2 <= nv) {
                pc_tile(o, xin, wt + (size_t)i * 4 * K, b, ch + i, ci + i, lane + i, off, K, same, 2);
                i += 2;
            }
            if (i < nv)
                pc_tile(o, xin, wt + (size_t)i * 4 * K, b, ch + i, ci + i, lane + i, off, K, same, 1);
        }
}

static void k_patchconv(float *out, const float *x, uint32_t F, uint32_t Ci, uint32_t Co, const float *w,
                        const float *b, uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1) {
    const uint32_t K = kt * kf, g = Co / Ci;
    /* ref's for an input of fewer than four channels, a long kernel, and
     * widths ref's own index (c / g) would read past the position with */
    if (Ci < 4 || Co % Ci || K > E_TAPS) {
        pk_kernels_ref.patchconv(out, x, F, Ci, Co, w, b, kt, kf, t0, t1);
        return;
    }
    const uint32_t nv = (Co + 3) / 4, vb = E_WT / (4 * K) < E_PV ? E_WT / (4 * K) : E_PV;
    float wt[E_WT];
    uint32_t ch[E_PV], ci[E_PV];
    uint8x16_t lane[E_PV];
    for (uint32_t i0 = 0; i0 < nv; i0 += vb) {
        const uint32_t n = nv - i0 < vb ? nv - i0 : vb;
        e_turn(wt, ch, w, Co, K, i0, n);
        /* a vector's four inputs begin at the first it reads, or are the
         * position's last four; lane l's is (c + l) / g, that many floats
         * into them */
        for (uint32_t i = 0; i < n; i++) {
            const uint32_t c = ch[i];
            uint8_t idx[16];
            ci[i] = c / g + 4 <= Ci ? c / g : Ci - 4;
            for (uint32_t l = 0; l < 4; l++)
                for (uint32_t q = 0; q < 4; q++) idx[4 * l + q] = (uint8_t)(4 * ((c + l) / g - ci[i]) + q);
            lane[i] = vld1q_u8(idx);
        }
        if (g == 1)
            pc_rows(out, x, F, Ci, Co, wt, ch, ci, lane, n, b, kt, kf, t0, t1, 1);
        else
            pc_rows(out, x, F, Ci, Co, wt, ch, ci, lane, n, b, kt, kf, t0, t1, 0);
    }
}

/* ref's line on four channels: the product rounded, then the shift, then
 * the output it is added to */
static inline __attribute__((always_inline))
float32x4_t cs_vec(const float *o, const float *x, const float *a, const float *b, const int shift,
                   const int add) {
    float32x4_t v = vmulq_f32(vld1q_f32(x), vld1q_f32(a));
    if (shift) v = vaddq_f32(v, vld1q_f32(b));
    if (add) v = vaddq_f32(vld1q_f32(o), v);
    return v;
}

/* The scale and shift, four channels a vector. It works in place, so the
 * channels past a position's last four are taken one at a time, as ref. */
static inline __attribute__((always_inline))
void cs_rows(float *out, const float *x, size_t P, uint32_t C, const float *a, const float *b,
             const int shift, const int add) {
    for (size_t p = 0; p < P; p++) {
        const float *xp = x + p * C;
        float *o = out + p * C;
        uint32_t c = 0;
        for (; c + 4 <= C; c += 4) vst1q_f32(o + c, cs_vec(o + c, xp + c, a + c, b + c, shift, add));
        for (; c < C; c++) {
            float v = xp[c] * a[c];
            if (shift) v = v + b[c];
            if (add) v = o[c] + v;
            o[c] = v;
        }
    }
}

/* Sixteen lanes' sums of a row of any width, as ref's acc[i % PK_LANES]:
 * the sixteens in four vectors, the fours past them into the vectors they
 * fall in, and the last elements, fewer than four, into their lanes one at
 * a time. sq: of (v - mean)^2, the product rounded and then added. */
static inline __attribute__((always_inline))
float ln_sum(const float *v, uint32_t n, float mean, const int sq) {
    const float32x4_t mv = vdupq_n_f32(mean);
    float32x4_t a[4] = { vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0), vdupq_n_f32(0) };
    uint32_t i = 0;
    for (; i + 16 <= n; i += 16)
        for (int q = 0; q < 4; q++) {
            float32x4_t c = vld1q_f32(v + i + 4 * q);
            if (sq) {
                c = vsubq_f32(c, mv);
                c = vmulq_f32(c, c);
            }
            a[q] = vaddq_f32(a[q], c);
        }
    for (int q = 0; i + 4 <= n; i += 4, q++) {
        float32x4_t c = vld1q_f32(v + i);
        if (sq) {
            c = vsubq_f32(c, mv);
            c = vmulq_f32(c, c);
        }
        a[q] = vaddq_f32(a[q], c);
    }
    if (i < n) {
        float lane[16];
        for (int q = 0; q < 4; q++) vst1q_f32(lane + 4 * q, a[q]);
        for (; i < n; i++) {
            float c = v[i];
            if (sq) {
                c = c - mean;
                c = c * c;
            }
            lane[i % 16] += c;
        }
        for (int q = 0; q < 4; q++) a[q] = vld1q_f32(lane + 4 * q);
    }
    return lanes_sum(a[0], a[1], a[2], a[3]);
}

/* ReDimNet2's layer norm: k_layernorm's sums at any width, and each
 * element divided by the deviation (FDIV, as ref divides), where
 * pk_k_layernorm multiplies by its reciprocal. In place, so the elements
 * past the last four are ref's line. */
static void k_layernorm_div(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                            const float *w, const float *b, float eps) {
    for (uint32_t t = 0; t < T; t++) {
        const float *v = x + t * xs;
        float *o = out + t * os;
        const float mean = ln_sum(v, n, 0.0f, 0) / (float)n;
        const float sd = sqrtf(ln_sum(v, n, mean, 1) / (float)n + eps);
        const float32x4_t mv = vdupq_n_f32(mean), sv = vdupq_n_f32(sd);
        uint32_t i = 0;
        for (; i + 4 <= n; i += 4) {
            const float32x4_t y = vdivq_f32(vsubq_f32(vld1q_f32(v + i), mv), sv);
            vst1q_f32(o + i, vaddq_f32(vmulq_f32(y, vld1q_f32(w + i)), vld1q_f32(b + i)));
        }
        for (; i < n; i++) o[i] = (v[i] - mean) / sd * w[i] + b[i];
    }
}

/* sqrt(2 / pi) as ref has it (backend/ref/kernels.c, PK_GELU_TANH_S) */
#define E_GELU_S 0.7978845608028654f

/* ref's k_gelu_tanh in its order: (0.5 v) (1 + tanh(s (v + 0.044715 ((v v) v)))) */
static inline float32x4_t v_gelu_tanh(float32x4_t v) {
    const float32x4_t v3 = vmulq_f32(vmulq_f32(v, v), v);
    const float32x4_t u = vmulq_f32(vdupq_n_f32(E_GELU_S), vaddq_f32(v, vmulq_f32(vdupq_n_f32(0.044715f), v3)));
    return vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), v), vaddq_f32(vdupq_n_f32(1.0f), v_tanh(u)));
}

/* Four vectors a step, as k_gelu: four chains of the polynomial and its
 * exp in flight */
static void k_gelu_tanh(float *x, size_t n) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t a = v_gelu_tanh(vld1q_f32(x + i)), b = v_gelu_tanh(vld1q_f32(x + i + 4));
        float32x4_t c = v_gelu_tanh(vld1q_f32(x + i + 8)), d = v_gelu_tanh(vld1q_f32(x + i + 12));
        vst1q_f32(x + i, a), vst1q_f32(x + i + 4, b), vst1q_f32(x + i + 8, c), vst1q_f32(x + i + 12, d);
    }
    for (; i + 4 <= n; i += 4) vst1q_f32(x + i, v_gelu_tanh(vld1q_f32(x + i)));
    for (; i < n; i++) {
        const float v = x[i];
        x[i] = (0.5f * v) * (1.0f + pk_tanhf(E_GELU_S * (v + 0.044715f * (v * v * v))));
    }
}

static void k_chanscale(float *out, const float *x, size_t P, uint32_t C, const float *a, const float *b,
                        int add) {
    if (b && add) cs_rows(out, x, P, C, a, b, 1, 1);
    else if (b) cs_rows(out, x, P, C, a, b, 1, 0);
    else if (add) cs_rows(out, x, P, C, a, a, 0, 1);
    else cs_rows(out, x, P, C, a, a, 0, 0);
}

/* 16-lane unfused sum of squares over v[0..n), n a multiple of 16 */
static inline float sq_sum16(const float *v, uint32_t n) {
    float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
    for (uint32_t i = 0; i < n; i += 16) {
        float32x4_t v0 = vld1q_f32(v + i), v1 = vld1q_f32(v + i + 4);
        float32x4_t v2 = vld1q_f32(v + i + 8), v3 = vld1q_f32(v + i + 12);
        a0 = vaddq_f32(a0, vmulq_f32(v0, v0));
        a1 = vaddq_f32(a1, vmulq_f32(v1, v1));
        a2 = vaddq_f32(a2, vmulq_f32(v2, v2));
        a3 = vaddq_f32(a3, vmulq_f32(v3, v3));
    }
    return lanes_sum(a0, a1, a2, a3);
}

static void k_kda_step(float *out, float *conv_state, float *S, float *qkv,
                       const float *qkv_in, const float *g_raw, const float *gate, const float *b_raw,
                       const float *conv_w, const float *a, const float *dt_bias, const float *o_norm,
                       uint32_t H, uint32_t kh, uint32_t vh, uint32_t W) {
    const uint32_t K = H * kh, C = 2 * K + H * vh;
    if (W == 4) {
        uint32_t c = 0;
        for (; c + 4 <= C; c += 4) {
            float32x4x4_t cs = vld4q_f32(conv_state + (size_t)c * 4);
            const float32x4x4_t cw = vld4q_f32(conv_w + (size_t)c * 4);
            cs.val[0] = cs.val[1];
            cs.val[1] = cs.val[2];
            cs.val[2] = cs.val[3];
            cs.val[3] = vld1q_f32(qkv_in + c);
            vst4q_f32(conv_state + (size_t)c * 4, cs);
            float32x4_t acc = vdupq_n_f32(0.0f);
            acc = vfmaq_f32(acc, cs.val[0], cw.val[0]);
            acc = vfmaq_f32(acc, cs.val[1], cw.val[1]);
            acc = vfmaq_f32(acc, cs.val[2], cw.val[2]);
            acc = vfmaq_f32(acc, cs.val[3], cw.val[3]);
            vst1q_f32(qkv + c, v_silu(acc));
        }
        for (; c < C; c++) {
            float *cs = conv_state + (size_t)c * 4;
            const float *cw = conv_w + (size_t)c * 4;
            cs[0] = cs[1];
            cs[1] = cs[2];
            cs[2] = cs[3];
            cs[3] = qkv_in[c];
            float acc = 0.0f;
            for (uint32_t w = 0; w < 4; w++)
                acc = pk_fmaf(cs[w], cw[w], acc);
            qkv[c] = acc * pk_sigmoidf(acc);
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
        k_silu(qkv, C);
    }

    const float32x4_t qsv = vdupq_n_f32(1.0f / sqrtf((float)kh));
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

        const float32x4_t rqv = vdupq_n_f32(1.0f / sqrtf(sq_sum16(q, kh) + 1e-6f));
        for (uint32_t i = 0; i < kh; i += 4)
            vst1q_f32(q + i, vmulq_f32(vmulq_f32(vld1q_f32(q + i), rqv), qsv));

        const float32x4_t rkv = vdupq_n_f32(1.0f / sqrtf(sq_sum16(k, kh) + 1e-6f));
        for (uint32_t i = 0; i < kh; i += 4)
            vst1q_f32(k + i, vmulq_f32(vld1q_f32(k + i), rkv));

        const float ah = a[h];
        const float32x4_t betav = vdupq_n_f32(pk_sigmoidf(b_raw[h]));
        for (uint32_t i = 0; i < kh; i++)
            dec[i] = pk_expf(-ah * pk_softplusf(gh[i] + dth[i]));

        for (uint32_t j0 = 0; j0 < vh; j0 += 32) {
            float32x4_t ks0 = vdupq_n_f32(0.0f), ks1 = ks0, ks2 = ks0, ks3 = ks0;
            float32x4_t ks4 = ks0, ks5 = ks0, ks6 = ks0, ks7 = ks0;
            for (uint32_t i = 0; i < kh; i++) {
                const float32x4_t dv = vdupq_n_f32(dec[i]), kv = vdupq_n_f32(k[i]);
                float *r = Sh + (size_t)i * vh + j0;
                float32x4_t s0 = vmulq_f32(vld1q_f32(r + 0), dv);
                float32x4_t s1 = vmulq_f32(vld1q_f32(r + 4), dv);
                float32x4_t s2 = vmulq_f32(vld1q_f32(r + 8), dv);
                float32x4_t s3 = vmulq_f32(vld1q_f32(r + 12), dv);
                float32x4_t s4 = vmulq_f32(vld1q_f32(r + 16), dv);
                float32x4_t s5 = vmulq_f32(vld1q_f32(r + 20), dv);
                float32x4_t s6 = vmulq_f32(vld1q_f32(r + 24), dv);
                float32x4_t s7 = vmulq_f32(vld1q_f32(r + 28), dv);
                vst1q_f32(r + 0, s0);  ks0 = vfmaq_f32(ks0, kv, s0);
                vst1q_f32(r + 4, s1);  ks1 = vfmaq_f32(ks1, kv, s1);
                vst1q_f32(r + 8, s2);  ks2 = vfmaq_f32(ks2, kv, s2);
                vst1q_f32(r + 12, s3); ks3 = vfmaq_f32(ks3, kv, s3);
                vst1q_f32(r + 16, s4); ks4 = vfmaq_f32(ks4, kv, s4);
                vst1q_f32(r + 20, s5); ks5 = vfmaq_f32(ks5, kv, s5);
                vst1q_f32(r + 24, s6); ks6 = vfmaq_f32(ks6, kv, s6);
                vst1q_f32(r + 28, s7); ks7 = vfmaq_f32(ks7, kv, s7);
            }
            const float32x4_t d0 = vmulq_f32(vsubq_f32(vld1q_f32(v + j0 + 0), ks0), betav);
            const float32x4_t d1 = vmulq_f32(vsubq_f32(vld1q_f32(v + j0 + 4), ks1), betav);
            const float32x4_t d2 = vmulq_f32(vsubq_f32(vld1q_f32(v + j0 + 8), ks2), betav);
            const float32x4_t d3 = vmulq_f32(vsubq_f32(vld1q_f32(v + j0 + 12), ks3), betav);
            const float32x4_t d4 = vmulq_f32(vsubq_f32(vld1q_f32(v + j0 + 16), ks4), betav);
            const float32x4_t d5 = vmulq_f32(vsubq_f32(vld1q_f32(v + j0 + 20), ks5), betav);
            const float32x4_t d6 = vmulq_f32(vsubq_f32(vld1q_f32(v + j0 + 24), ks6), betav);
            const float32x4_t d7 = vmulq_f32(vsubq_f32(vld1q_f32(v + j0 + 28), ks7), betav);
            float32x4_t o0 = vdupq_n_f32(0.0f), o1 = o0, o2 = o0, o3 = o0;
            float32x4_t o4 = o0, o5 = o0, o6 = o0, o7 = o0;
            for (uint32_t i = 0; i < kh; i++) {
                const float32x4_t kv = vdupq_n_f32(k[i]), qv = vdupq_n_f32(q[i]);
                float *r = Sh + (size_t)i * vh + j0;
                float32x4_t s0 = vfmaq_f32(vld1q_f32(r + 0), kv, d0);
                float32x4_t s1 = vfmaq_f32(vld1q_f32(r + 4), kv, d1);
                float32x4_t s2 = vfmaq_f32(vld1q_f32(r + 8), kv, d2);
                float32x4_t s3 = vfmaq_f32(vld1q_f32(r + 12), kv, d3);
                float32x4_t s4 = vfmaq_f32(vld1q_f32(r + 16), kv, d4);
                float32x4_t s5 = vfmaq_f32(vld1q_f32(r + 20), kv, d5);
                float32x4_t s6 = vfmaq_f32(vld1q_f32(r + 24), kv, d6);
                float32x4_t s7 = vfmaq_f32(vld1q_f32(r + 28), kv, d7);
                vst1q_f32(r + 0, s0);  o0 = vfmaq_f32(o0, qv, s0);
                vst1q_f32(r + 4, s1);  o1 = vfmaq_f32(o1, qv, s1);
                vst1q_f32(r + 8, s2);  o2 = vfmaq_f32(o2, qv, s2);
                vst1q_f32(r + 12, s3); o3 = vfmaq_f32(o3, qv, s3);
                vst1q_f32(r + 16, s4); o4 = vfmaq_f32(o4, qv, s4);
                vst1q_f32(r + 20, s5); o5 = vfmaq_f32(o5, qv, s5);
                vst1q_f32(r + 24, s6); o6 = vfmaq_f32(o6, qv, s6);
                vst1q_f32(r + 28, s7); o7 = vfmaq_f32(o7, qv, s7);
            }
            vst1q_f32(oh + j0 + 0, o0);
            vst1q_f32(oh + j0 + 4, o1);
            vst1q_f32(oh + j0 + 8, o2);
            vst1q_f32(oh + j0 + 12, o3);
            vst1q_f32(oh + j0 + 16, o4);
            vst1q_f32(oh + j0 + 20, o5);
            vst1q_f32(oh + j0 + 24, o6);
            vst1q_f32(oh + j0 + 28, o7);
        }

        const float32x4_t rov = vdupq_n_f32(1.0f / sqrtf(sq_sum16(oh, vh) / (float)vh + 1e-5f));
        for (uint32_t j = 0; j < vh; j += 4) {
            float32x4_t y = vmulq_f32(vld1q_f32(oh + j), rov);
            y = vmulq_f32(y, vld1q_f32(o_norm + j));
            vst1q_f32(oh + j, vmulq_f32(y, v_sigmoid(vld1q_f32(gate_h + j))));
        }
    }
}

#if defined(PK_NEON_SME)
/* SME2 at a streaming vector of 512 bits (core/os.c), where its product
 * measures the faster with every one of the fastest cores on it at once
 * (backend/kernels.c): a cluster shares its unit */
static const char *const needs[] = { "asimddp", "sme2", NULL };
const pk_kernels pk_kernels_neon_sme = {
    .id = "neon-sme",
    .name = "neon-sme (NEON and SME2: SMOPA int8, FMOPA fp32 products)",
    .competes = 1,
#elif defined(PK_NEON_SVE)
/* SVE for the loop's MOVPRFX. A core with I8MM and no SVE has neon-i8mm's
 * loop, where it measures the faster; SVE is named first, so that such a
 * core is told the SVE it lacks */
static const char *const needs[] = { "asimddp", "sve", "i8mm", "svei8mm", NULL };
const pk_kernels pk_kernels_neon_sve = {
    .id = "neon-sve",
    .name = "neon-sve (NEON, SVE and I8MM: SMMLA int8, fp32)",
    /* timed against neon-dp, as neon-i8mm is: its SMMLA loop lost to SDOT
     * on the S24's A520, and Android's SVE cores are unmeasured
     * (backend/neon-dp/CLIMB.md, 2026-12-16) */
    .competes = 1,
#elif defined(PK_NEON_I8MM)
/* I8MM without SVE, where its product measures the faster on the fastest
 * cores (backend/kernels.c): the S24's big cores, the S25's and the first
 * Snapdragon X's, not the M4's or the S24's A520s. A core with SVE takes
 * neon-sve, before it. */
static const char *const needs[] = { "asimddp", "i8mm", NULL };
const pk_kernels pk_kernels_neon_i8mm = {
    .id = "neon-i8mm",
    .name = "neon-i8mm (NEON and I8MM: SMMLA int8, fp32)",
    .competes = 1,
#elif defined(PK_NEON_A76)
/* SDOT in the A76's tile, where its product measures the faster than
 * neon-dp's 4-column tile's on the fastest cores (backend/kernels.c) */
static const char *const needs[] = { "asimddp", NULL };
const pk_kernels pk_kernels_neon_dp_a76 = {
    .id = "neon-dp-a76",
    .name = "neon-dp-a76 (ARMv8.2 NEON: SDOT int8 in the A76's tile, fp32)",
    .competes = 1,
#elif defined(PK_NEON_DOTPROD)
static const char *const needs[] = { "asimddp", NULL };
const pk_kernels pk_kernels_neon_dp = {
    .id = "neon-dp",
    .name = "neon-dp (ARMv8.2 NEON: SDOT int8, fp32)",
#else
static const char *const needs[] = { NULL };      /* NEON is part of AArch64 */
const pk_kernels pk_kernels_neon = {
    .id = "neon",
    .name = "neon (ARMv8.0 NEON: SMULL/SADALP int8, fp32)",
#endif
    .needs = needs,
    .quantize = k_quantize,
    .gemm_q8 = k_gemm_q8,
#ifdef PK_NEON_SME
    .act_pack = k_act_pack,
    .gemm_q8_packed = k_gemm_q8_packed,
    .gemm_f32 = k_gemm_f32_sme,
#else
    .gemm_f32 = k_gemm_f32,
#endif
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
    .rmsnorm = k_rmsnorm,
    .swish = k_swish,
    .gate = k_gate,
    .kda_step = k_kda_step,
    /* .tanh is ref's: the embedder's 51 k values a 4 s clip in NEON were
     * inside pi5a's spread (CLIMB.md, 2026-12-03) */
};
