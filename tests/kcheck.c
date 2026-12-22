/* Every kernel of every backend in the build that this CPU can run, against
 * backend/ref, bit for bit.
 *
 * The backends promise ref's bits, not ref's answer to within a tolerance
 * (backend/kernels.h), so this is an equality test: every case runs
 * through the backend's table and ref's, and the outputs are compared with
 * memcmp. The cases cover the shapes the model
 * calls each kernel with and the ones a split over threads makes - a run of
 * panels, a block of channels, a window of rows, every column count a tile
 * can leave over - on values the arithmetic finds awkward: zeros of both
 * signs, subnormals, saturation, the exp clamp, a block of zeros (whose
 * scale is 0), a block too small for a finite 127/amax, values on a rounding
 * tie, and non-finite quantizer inputs from an earlier operation's overflow.
 *
 * ref is in turn held to the same products in float64 where that is a
 * statement about the definition rather than about float: the int8 product
 * exactly (its sums are integers), the float product to fp32 rounding.
 *
 *     ./tests/kcheck [MODEL.pkf]
 *
 * With a model it also runs the real matrices against real activations.
 */
#include "kernels.h"
#include "model.h"
#include "os.h"
#include "pkf.h"
#include "pool.h"
#include "vmath.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* the kernels under test, and ref's */
static const pk_kernels *kt, *kr;

static const double PI = 3.14159265358979323846;
static int g_bad, g_cases;
static uint64_t g_rng = 0x9E3779B97F4A7C15ull;

static uint32_t rnd(void) {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (uint32_t)((g_rng * 0x2545F4914F6CDD1Dull) >> 32);
}
static float frand(void) { return (float)(rnd() >> 8) / 8388608.0f - 1.0f; }   /* [-1, 1) */

/* a value the arithmetic finds awkward, now and then */
static float awkward(float scale) {
    switch (rnd() % 24) {
    case 0: return 0.0f;
    case 1: return -0.0f;
    case 2: return 1e-40f;                    /* subnormal */
    case 3: return -scale * 30.0f;
    case 4: return scale * 0.5f;              /* ties, once scaled to 127 */
    default: return scale * frand();
    }
}

/* zeroed and 64-byte aligned, as the engine's buffers are: aligned by hand,
 * since Windows' C runtime has no aligned_alloc that free() releases */
static void *xmalloc(size_t n) {
    unsigned char *raw = calloc(1, n + 64), *p;
    if (!raw) { fprintf(stderr, "kcheck: out of memory\n"); exit(2); }
    p = raw + 64 - ((uintptr_t)raw & 63);
    p[-1] = (unsigned char)(p - raw);
    return p;
}

static void xfree(void *p) {
    if (p)
        free((unsigned char *)p - ((unsigned char *)p)[-1]);
}

static int same(const char *what, const void *a, const void *b, size_t n, size_t esz) {
    g_cases++;
    if (!memcmp(a, b, n * esz))
        return 1;
    for (size_t i = 0; i < n; i++)
        if (memcmp((const char *)a + i * esz, (const char *)b + i * esz, esz)) {
            if (g_bad++ < 30) {
                if (esz == 4)
                    printf("FAIL %s: element %zu: %a, ref %a\n", what, i, ((const float *)a)[i],
                           ((const float *)b)[i]);
                else
                    printf("FAIL %s: element %zu: %d, ref %d\n", what, i, ((const int8_t *)a)[i],
                           ((const int8_t *)b)[i]);
            }
            return 0;
        }
    return 1;
}

/* ------------------------------------------------------- int8 products --- */

static void quant_case(uint32_t T, uint32_t n, uint32_t qb, size_t xs, float scale) {
    float *x = xmalloc(((size_t)T * xs + n) * sizeof *x);
    for (size_t i = 0; i < (size_t)T * xs + n; i++) x[i] = awkward(scale);
    if (rnd() % 3 == 0)                       /* a block of zeros: scale 0 */
        memset(x, 0, qb * sizeof *x);
    pk_act a1 = { xmalloc((size_t)T * n), xmalloc((size_t)T * n / qb * 4), n, qb, T };
    pk_act a2 = { xmalloc((size_t)T * n), xmalloc((size_t)T * n / qb * 4), n, qb, T };
    kt->quantize(&a1, x, xs);
    kr->quantize(&a2, x, xs);
    char what[96];
    snprintf(what, sizeof what, "quantize T %u n %u qb %u: q", T, n, qb);
    same(what, a1.q, a2.q, (size_t)T * n, 1);
    snprintf(what, sizeof what, "quantize T %u n %u qb %u: d", T, n, qb);
    same(what, a1.d, a2.d, (size_t)T * n / qb, 4);
    for (size_t i = 0; i < (size_t)T * n; i++)
        if (a2.q[i] < -127) {
            if (g_bad++ < 30) printf("FAIL ref quantize: -128 at %zu\n", i);
            break;
        }
    xfree(x); xfree(a1.q); xfree(a1.d); xfree(a2.q); xfree(a2.d);
}

static void quant_nonfinite_case(void) {
    const uint32_t T = 2, n = 64, qb = 32;
    float *x = xmalloc((size_t)T * n * sizeof *x);
    for (size_t i = 0; i < (size_t)T * n; i++) x[i] = frand();
    x[3] = NAN;
    x[40] = INFINITY;
    x[n + 5] = -INFINITY;
    x[n + 45] = NAN;
    pk_act a1 = { xmalloc((size_t)T * n), xmalloc((size_t)T * n / qb * sizeof(float)), n, qb, T };
    pk_act a2 = { xmalloc((size_t)T * n), xmalloc((size_t)T * n / qb * sizeof(float)), n, qb, T };
    kt->quantize(&a1, x, n);
    kr->quantize(&a2, x, n);
    same("quantize non-finite: q", a1.q, a2.q, (size_t)T * n, 1);
    same("quantize non-finite: d", a1.d, a2.d, (size_t)T * n / qb, sizeof(float));
    for (size_t i = 0; i < (size_t)T * n; i++)
        if (a1.q[i] != 0) {
            if (g_bad++ < 30) printf("FAIL non-finite quantize: q[%zu] is %d\n", i, a1.q[i]);
            break;
        }
    for (size_t i = 0; i < (size_t)T * n / qb; i++)
        if (a1.d[i] != 0) {
            if (g_bad++ < 30) printf("FAIL non-finite quantize: d[%zu] is %a\n", i, a1.d[i]);
            break;
        }
    xfree(x); xfree(a1.q); xfree(a1.d); xfree(a2.q); xfree(a2.d);
}

/* Blocks whose largest value sits either side of 127/FLT_MAX, the smallest
 * amax with a finite 127/amax: under it ref quantizes the block as zero,
 * over it as any other block. Every backend has to agree on both sides. */
static void quant_tiny_case(void) {
    static const float top[] = { 0x1p-140f, 0x1p-130f, 0x1p-122f, 0x1.fffffep-122f, 0x1p-121f, 0x1p-120f, 0x1p-100f };
    const uint32_t nt = sizeof top / sizeof top[0], qb = 32, n = qb * nt, T = 2;
    float *x = xmalloc((size_t)T * n * sizeof *x);
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t b = 0; b < nt; b++) {
            float *v = x + (size_t)t * n + (size_t)b * qb;
            for (uint32_t i = 0; i < qb; i++) v[i] = top[b] * frand();
            const uint32_t pk = rnd() % qb;
            v[(rnd() % (qb / 2)) * 2] = 0.0f;
            v[(rnd() % (qb / 2)) * 2 + 1] = -0.0f;
            v[pk] = t ? -top[b] : top[b];
        }
    pk_act a1 = { xmalloc((size_t)T * n), xmalloc((size_t)T * n / qb * sizeof(float)), n, qb, T };
    pk_act a2 = { xmalloc((size_t)T * n), xmalloc((size_t)T * n / qb * sizeof(float)), n, qb, T };
    kt->quantize(&a1, x, n);
    kr->quantize(&a2, x, n);
    same("quantize tiny: q", a1.q, a2.q, (size_t)T * n, 1);
    same("quantize tiny: d", a1.d, a2.d, (size_t)T * n / qb, sizeof(float));
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t b = 0; b < nt; b++) {
            int zero = top[b] < 0x1p-121f;
            if ((a2.d[t * nt + b] == 0) != zero && g_bad++ < 30)
                printf("FAIL tiny quantize: block of %a has d %a\n", top[b], a2.d[t * nt + b]);
        }
    xfree(x); xfree(a1.q); xfree(a1.d); xfree(a2.q); xfree(a2.d);
}

/* q8 matrix element (r, k) in the panel layout */
static int8_t *wq_at(int8_t *w, uint32_t n, uint32_t r, uint32_t k) {
    return &w[((size_t)(r / PK_QR) * (n / PK_QG) + k / PK_QG) * (PK_QR * PK_QG)
              + (r % PK_QR) * PK_QG + k % PK_QG];
}

static void gemm_q8_case(const char *what, uint32_t rows, uint32_t n, uint32_t T, uint32_t qb,
                         int add, int bias, const int8_t *wreal, const float *sreal, const float *xreal) {
    int8_t *w = xmalloc((size_t)rows * n);
    float *ws = xmalloc(rows * sizeof *ws), *b = xmalloc(rows * sizeof *b);
    float *x = xmalloc((size_t)T * n * sizeof *x);
    for (uint32_t r = 0; r < rows; r++) {
        if (sreal)
            ws[r] = sreal[r];
        else if (rnd() % 8)
            ws[r] = 0.01f * (frand() + 1.5f);
        else
            ws[r] = 0.0f;
        b[r] = awkward(1.0f);
        for (uint32_t k = 0; k < n; k++)
            *wq_at(w, n, r, k) = wreal ? *wq_at((int8_t *)wreal, n, r, k)
                                       : (int8_t)(rnd() % 3 ? (int)(rnd() % 255) - 127 : 127);
    }
    for (size_t i = 0; i < (size_t)T * n; i++) x[i] = xreal ? xreal[i] : awkward(2.0f);
    pk_act a = { xmalloc((size_t)T * n), xmalloc((size_t)T * n / qb * 4), n, qb, T };
    kr->quantize(&a, x, n);
    size_t os = rows + 16 * (rnd() % 2);
    float *o1 = xmalloc((size_t)T * os * sizeof *o1), *o2 = xmalloc((size_t)T * os * sizeof *o2);
    float *o0 = xmalloc((size_t)T * os * sizeof *o0);       /* what the outputs held before */
    for (size_t i = 0; i < (size_t)T * os; i++) o0[i] = o1[i] = o2[i] = awkward(1.0f);
    /* a run of panels from the middle, as the pool splits rows */
    uint32_t r0 = 0;
    if (rows > 16 && rnd() % 2)
        r0 = 16 * (rnd() % (rows / 16));
    uint32_t nr = rows - r0;
    kt->gemm_q8(o1 + r0, os, w + (size_t)r0 * n, ws + r0, bias ? b + r0 : NULL, nr, &a, add);
    kr->gemm_q8(o2 + r0, os, w + (size_t)r0 * n, ws + r0, bias ? b + r0 : NULL, nr, &a, add);
    char msg[160];
    snprintf(msg, sizeof msg, "gemm_q8 %s rows %u+%u n %u T %u qb %u add %d bias %d", what, r0, nr,
             n, T, qb, add, bias);
    same(msg, o1, o2, (size_t)T * os, 4);
    /* the same given its columns packed (kernels.h), by a backend that
     * packs: every column, and as core/passes.c's items take them, columns
     * [c0, c1) from a sixteen's first, the rest left as they were */
    if (kt->act_pack && qb % 32 == 0) {
        const uint32_t nb = n / qb, Tp = (T + 15) & ~15u;
        int8_t *xp = xmalloc((size_t)Tp * n);
        float *dp = xmalloc((size_t)Tp * nb * sizeof *dp);
        for (uint32_t t0 = 0; t0 < T; t0 += 16)
            kt->act_pack(xp + (size_t)t0 * n, dp + (size_t)t0 * nb, &a, t0);
        memcpy(o1, o0, (size_t)T * os * sizeof *o1);
        kt->gemm_q8_packed(o1 + r0, os, w + (size_t)r0 * n, ws + r0, bias ? b + r0 : NULL, nr, &a,
                           add, xp, dp);
        snprintf(msg, sizeof msg, "gemm_q8_packed %s rows %u+%u n %u T %u qb %u add %d bias %d",
                 what, r0, nr, n, T, qb, add, bias);
        same(msg, o1, o2, (size_t)T * os, 4);
        if (T > 16) {
            const uint32_t c0 = 16 * (1 + rnd() % ((T - 1) / 16)), c1 = c0 + 1 + rnd() % (T - c0);
            const pk_act sub = { a.q + (size_t)c0 * n, a.d + (size_t)c0 * nb, n, qb, c1 - c0 };
            float *o3 = xmalloc((size_t)T * os * sizeof *o3);
            memcpy(o1, o0, (size_t)T * os * sizeof *o1);
            memcpy(o3, o0, (size_t)T * os * sizeof *o3);
            memcpy(o3 + (size_t)c0 * os, o2 + (size_t)c0 * os, (size_t)(c1 - c0) * os * sizeof *o3);
            kt->gemm_q8_packed(o1 + (size_t)c0 * os + r0, os, w + (size_t)r0 * n, ws + r0,
                               bias ? b + r0 : NULL, nr, &sub, add, xp + (size_t)c0 * n,
                               dp + (size_t)c0 * nb);
            snprintf(msg, sizeof msg, "gemm_q8_packed %s rows %u+%u n %u columns %u to %u of %u qb %u",
                     what, r0, nr, n, c0, c1, T, qb);
            same(msg, o1, o3, (size_t)T * os, 4);
            xfree(o3);
        }
        xfree(xp); xfree(dp);
    }
    /* ref against the definition: the integer sums exact (in int64), each
     * block's product and add one fused multiply-add, rounded once
     * (pk_fmaf: a libm's fmaf need not be) */
    if (!add && T <= 4)
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t r = r0; r < rows; r++) {
                float acc = 0;
                for (uint32_t blk = 0; blk < n / qb; blk++) {
                    int64_t s = 0;
                    for (uint32_t k = blk * qb; k < (blk + 1) * qb; k++)
                        s += (int64_t)*wq_at(w, n, r, k) * a.q[(size_t)t * n + k];
                    acc = pk_fmaf((float)s, a.d[(size_t)t * (n / qb) + blk], acc);
                }
                float v = acc * ws[r];
                if (bias) v = v + b[r];
                if (memcmp(&v, &o2[t * os + r], 4)) {
                    if (g_bad++ < 30)
                        printf("FAIL ref gemm_q8 %s: column %u row %u: %a, definition %a\n", what,
                               t, r, o2[t * os + r], v);
                    t = T;
                    break;
                }
            }
    xfree(w); xfree(ws); xfree(b); xfree(x); xfree(a.q); xfree(a.d); xfree(o0); xfree(o1); xfree(o2);
}

/* ------------------------------------------------------ float products --- */

static void gemm_f32_case(uint32_t rows, uint32_t ld, uint32_t k0, uint32_t n, uint32_t T,
                          size_t xs, int bias_kind, int relu) {
    size_t os = rows + 16 * (rnd() % 2);
    size_t bs = bias_kind == 2 ? os : 0;
    float *wfull = xmalloc((size_t)ld * rows * sizeof *wfull), *w = wfull + 16 * (size_t)k0;
    float *x = xmalloc(((size_t)T * xs + n) * sizeof *x);
    /* each out with 16 columns past the call's, which a backend that takes
     * columns sixteen at a time would write and no call may; they draw
     * nothing from rnd(), so every case is the one it was */
    const size_t no = (size_t)(T + 16) * os;
    float *b = xmalloc(((size_t)T * os + rows) * sizeof *b);
    float *o1 = xmalloc(no * sizeof *o1);
    float *o2 = xmalloc(no * sizeof *o2);
    for (size_t i = 0; i < (size_t)ld * rows; i++) wfull[i] = awkward(1.0f);
    for (size_t i = 0; i < (size_t)T * xs + n; i++) x[i] = awkward(1.0f);
    for (size_t i = 0; i < (size_t)T * os + rows; i++) b[i] = o1[i] = o2[i] = awkward(2.0f);
    for (size_t i = (size_t)T * os + rows; i < no; i++) o1[i] = o2[i] = -1.0f;
    const float *bb = bias_kind ? b : NULL;
    kt->gemm_f32(o1, os, w, ld, rows, n, x, xs, T, bb, bs, relu);
    kr->gemm_f32(o2, os, w, ld, rows, n, x, xs, T, bb, bs, relu);
    char msg[128];
    snprintf(msg, sizeof msg, "gemm_f32 rows %u ld %u k0 %u n %u T %u bias %d relu %d", rows, ld, k0,
             n, T, bias_kind, relu);
    same(msg, o1, o2, no, 4);
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t r = 0; r < rows; r++) {
            double acc = bias_kind ? b[t * bs + r] : 0, mag = fabs(acc);
            for (uint32_t k = 0; k < n; k++) {
                double p = (double)w[((size_t)(r / 16) * ld + k) * 16 + r % 16] * x[t * xs + k];
                acc += p;
                mag += fabs(p);
            }
            if (relu && acc < 0) acc = 0;
            double tol = mag * (n + 2) * 0x1p-24 + (n + 2) * 0x1p-149;
            if (fabs(o2[t * os + r] - acc) > tol) {
                if (g_bad++ < 30)
                    printf("FAIL ref gemm_f32: column %u row %u: %.9g, exact %.9g\n", t, r,
                           o2[t * os + r], acc);
                t = T;
                break;
            }
        }
    xfree(wfull); xfree(x); xfree(b); xfree(o1); xfree(o2);
}

/* -------------------------------------------------- rows and reductions --- */

static void rows_cases(void) {
    for (int rep = 0; rep < 40; rep++) {
        uint32_t T = 1 + rnd() % 21;
        uint32_t n = 16 * (1 + rnd() % 80);
        size_t xs = n + 16 * (rnd() % 3);
        float *x = xmalloc((size_t)T * xs * sizeof *x), *w = xmalloc(n * sizeof *w);
        float *b = xmalloc(n * sizeof *b);
        float *o1 = xmalloc((size_t)T * xs * sizeof *o1), *o2 = xmalloc((size_t)T * xs * sizeof *o2);
        float off = rep % 4 == 0 ? 1000.0f : 0.0f;          /* a large mean: the cancellation */
        for (size_t i = 0; i < (size_t)T * xs; i++) x[i] = off + awkward(3.0f);
        for (uint32_t i = 0; i < n; i++) { w[i] = awkward(2.0f); b[i] = awkward(1.0f); }
        kt->layernorm(o1, xs, x, xs, T, n, w, b, 1e-5f);
        kr->layernorm(o2, xs, x, xs, T, n, w, b, 1e-5f);
        for (uint32_t t = 0; t < T; t++)
            same("layernorm", o1 + t * xs, o2 + t * xs, n, 4);
        memcpy(o1, x, (size_t)T * xs * sizeof *x);           /* in place, as the out norm runs */
        memcpy(o2, x, (size_t)T * xs * sizeof *x);
        kt->layernorm(o1, xs, o1, xs, T, n, w, b, 1e-5f);
        kr->layernorm(o2, xs, o2, xs, T, n, w, b, 1e-5f);
        for (uint32_t t = 0; t < T; t++)
            same("layernorm in place", o1 + t * xs, o2 + t * xs, n, 4);
        (kt->rmsnorm ? kt->rmsnorm : kr->rmsnorm)(o1, xs, x, xs, T, n, w, 2.4414e-10f);
        kr->rmsnorm(o2, xs, x, xs, T, n, w, 2.4414e-10f);
        for (uint32_t t = 0; t < T; t++)
            same("rmsnorm", o1 + t * xs, o2 + t * xs, n, 4);
        memcpy(o1, x, (size_t)T * xs * sizeof *x);
        memcpy(o2, x, (size_t)T * xs * sizeof *x);
        (kt->rmsnorm ? kt->rmsnorm : kr->rmsnorm)(o1, xs, o1, xs, T, n, w, 2.4414e-10f);
        kr->rmsnorm(o2, xs, o2, xs, T, n, w, 2.4414e-10f);
        for (uint32_t t = 0; t < T; t++)
            same("rmsnorm in place", o1 + t * xs, o2 + t * xs, n, 4);

        uint32_t m = 1 + rnd() % 700;                        /* any length, tails and all */
        float *s1 = xmalloc(m * sizeof *s1), *s2 = xmalloc(m * sizeof *s2);
        for (uint32_t i = 0; i < m; i++) s1[i] = s2[i] = awkward(rep % 3 ? 20.0f : 400.0f);
        kt->softmax(s1, m, 0.0883883476f);
        kr->softmax(s2, m, 0.0883883476f);
        same("softmax", s1, s2, m, 4);

        size_t ns = 1 + rnd() % 3000;
        float *u1 = xmalloc(ns * sizeof *u1), *u2 = xmalloc(ns * sizeof *u2);
        for (size_t i = 0; i < ns; i++) u1[i] = u2[i] = awkward(rep % 2 ? 10.0f : 120.0f);
        kt->silu(u1, ns);
        kr->silu(u2, ns);
        same("silu", u1, u2, ns, 4);
        for (size_t i = 0; i < ns; i++) u1[i] = u2[i] = awkward(rep % 2 ? 6.0f : 80.0f);
        kt->gelu(u1, ns);
        kr->gelu(u2, ns);
        same("gelu", u1, u2, ns, 4);
        /* GigaAM's swish, SwishL's constants and SwishR's (core/gigaam.c), and
         * its gate out of place and in place: any length, tails and all */
        static const float swl[4] = { 0.639521598815918f, -2.087040662765503f, -0.021007252857089043f,
                                      0.2303316444158554f };
        static const float swr[4] = { 0.683202862739563f, -0.31602001190185547f, -0.012898006476461887f,
                                      0.133248575988922f };
        const float *sw = rep % 2 ? swl : swr;
        for (size_t i = 0; i < ns; i++) u1[i] = u2[i] = awkward(rep % 4 < 2 ? 12.0f : 150.0f);
        float *u3 = xmalloc(ns * sizeof *u3);
        for (size_t i = 0; i < ns; i++) {     /* as core/gigaam.c wrote them, b and c subtracted */
            const float v = u1[i], u = rep % 2 ? 0.639521598815918f * v - 2.087040662765503f
                                                : 0.683202862739563f * v - 0.31602001190185547f;
            u3[i] = rep % 2 ? u * pk_sigmoidf(u) - 0.021007252857089043f * v + 0.2303316444158554f
                            : u * pk_sigmoidf(u) - 0.012898006476461887f * v + 0.133248575988922f;
        }
        (kt->swish ? kt->swish : kr->swish)(u1, ns, sw);
        kr->swish(u2, ns, sw);
        same("swish", u1, u2, ns, 4);
        same("swish as written", u2, u3, ns, 4);
        xfree(u3);
        float *ga = xmalloc(ns * sizeof *ga), *gg = xmalloc(ns * sizeof *gg);
        for (size_t i = 0; i < ns; i++) { ga[i] = awkward(6.0f); gg[i] = awkward(rep % 2 ? 8.0f : 100.0f); }
        (kt->gate ? kt->gate : kr->gate)(u1, ga, gg, ns);
        kr->gate(u2, ga, gg, ns);
        same("gate", u1, u2, ns, 4);
        memcpy(u1, ga, ns * sizeof *ga);
        memcpy(u2, ga, ns * sizeof *ga);
        (kt->gate ? kt->gate : kr->gate)(u1, u1, gg, ns);
        kr->gate(u2, u2, gg, ns);
        same("gate in place", u1, u2, ns, 4);
        xfree(ga); xfree(gg);

        uint32_t gn = 16 * (1 + rnd() % 40);
        float *g = xmalloc((size_t)T * 2 * gn * sizeof *g);
        float *g1 = xmalloc((size_t)T * gn * sizeof *g1), *g2 = xmalloc((size_t)T * gn * sizeof *g2);
        for (size_t i = 0; i < (size_t)T * 2 * gn; i++) g[i] = awkward(rep % 2 ? 8.0f : 100.0f);
        kt->glu(g1, gn, g, 2 * gn, T, gn);
        kr->glu(g2, gn, g, 2 * gn, T, gn);
        same("glu", g1, g2, (size_t)T * gn, 4);

        uint32_t H = 16 * (1 + rnd() % 40);
        float *gt = xmalloc(4 * H * sizeof *gt), *h1 = xmalloc(H * 4), *h2 = xmalloc(H * 4);
        float *c1 = xmalloc(H * 4), *c2 = xmalloc(H * 4);
        for (uint32_t i = 0; i < 4 * H; i++) gt[i] = awkward(rep % 2 ? 4.0f : 60.0f);
        for (uint32_t i = 0; i < H; i++) c1[i] = c2[i] = awkward(3.0f);
        kt->lstm(h1, c1, gt, H);
        kr->lstm(h2, c2, gt, H);
        same("lstm h", h1, h2, H, 4);
        same("lstm c", c1, c2, H, 4);
        xfree(x); xfree(w); xfree(b); xfree(o1); xfree(o2); xfree(s1); xfree(s2); xfree(u1); xfree(u2);
        xfree(g); xfree(g1); xfree(g2); xfree(gt); xfree(h1); xfree(h2); xfree(c1); xfree(c2);
    }
}

static void conv_cases(void) {
    for (int rep = 0; rep < 30; rep++) {
        /* the convolution module's depthwise one, a block of channels; a
         * third of the time past the 64 frames a backend may take at once,
         * a fifth of the time a kernel up to the file's bound */
        uint32_t T = 1 + rnd() % (rep % 3 == 2 ? 200 : 40);
        uint32_t C = 16 * (1 + rnd() % 20);
        uint32_t K = 1 + 2 * (rnd() % (rep % 5 == 4 ? 32 : 6));
        uint32_t c0 = 16 * (rnd() % (C / 16));
        uint32_t nc = 16 * (1 + rnd() % ((C - c0) / 16));
        float *x = xmalloc((size_t)T * C * 4), *w = xmalloc((size_t)C * K * 4), *b = xmalloc(C * 4);
        float *o1 = xmalloc((size_t)T * C * 4), *o2 = xmalloc((size_t)T * C * 4);
        for (size_t i = 0; i < (size_t)T * C; i++) x[i] = awkward(2.0f);
        for (size_t i = 0; i < (size_t)C * K; i++) w[i] = awkward(1.0f);
        for (uint32_t i = 0; i < C; i++) b[i] = awkward(1.0f);
        kt->dwconv(o1 + c0, C, x + c0, C, T, nc, w + (size_t)c0 * K, b + c0, K);
        kr->dwconv(o2 + c0, C, x + c0, C, T, nc, w + (size_t)c0 * K, b + c0, K);
        same("dwconv", o1, o2, (size_t)T * C, 4);
        xfree(x); xfree(w); xfree(b); xfree(o1); xfree(o2);

        /* the subsampling's, from one channel and depthwise, a window of rows */
        uint32_t Ti = 1 + rnd() % 30;
        uint32_t Fi = 1 + rnd() % 70;
        /* one in six past 256 channels, which a backend may take in parts */
        uint32_t Cc = 16 * (1 + rnd() % 4) + (rep % 6 == 5 ? 256 : 0);
        uint32_t To = (Ti + 1) / 2, Fo = (Fi + 1) / 2;
        uint32_t t0 = rnd() % To;
        uint32_t t1 = t0 + 1 + rnd() % (To - t0);
        uint32_t r0 = t0 ? 2 * t0 - 1 : 0;
        for (int dw = 0; dw < 2; dw++) {
            uint32_t cin = dw ? Cc : 1;
            float *in = xmalloc((size_t)Ti * Fi * cin * 4), *wc = xmalloc((size_t)Cc * 9 * 4);
            float *bc = xmalloc(Cc * 4);
            float *p1 = xmalloc((size_t)To * Fo * Cc * 4), *p2 = xmalloc((size_t)To * Fo * Cc * 4);
            for (size_t i = 0; i < (size_t)Ti * Fi * cin; i++) in[i] = awkward(2.0f);
            for (uint32_t i = 0; i < Cc * 9; i++) wc[i] = awkward(1.0f);
            for (uint32_t i = 0; i < Cc; i++) bc[i] = awkward(1.0f);
            int relu = rnd() % 2;
            const float *inw = in + (size_t)r0 * Fi * cin;
            kt->conv3x3s2(p1, inw, r0, Ti, Fi, Cc, dw, wc, bc, relu, t0, t1);
            kr->conv3x3s2(p2, inw, r0, Ti, Fi, Cc, dw, wc, bc, relu, t0, t1);
            same(dw ? "conv3x3s2 depthwise" : "conv3x3s2 one channel", p1, p2,
                 (size_t)(t1 - t0) * Fo * Cc, 4);
            xfree(in); xfree(wc); xfree(bc); xfree(p1); xfree(p2);
        }
    }
}

static void stft_cases(void) {
    for (uint32_t n = 256; n <= 512; n *= 2) {
        uint32_t m = n / 2, bits = 0;
        while ((1u << bits) < m) bits++;
        uint16_t *rev = xmalloc(m * 2);
        float *win = xmalloc(n * 4), *fc = xmalloc(m * 4), *fs = xmalloc(m * 4);
        for (uint32_t j = 0; j < m; j++) {
            uint32_t r = 0;
            for (uint32_t k = 0; k < bits; k++) r |= ((j >> k) & 1u) << (bits - 1 - k);
            rev[j] = (uint16_t)r;
            fc[j] = (float)cos(2 * PI * j / n);
            fs[j] = (float)sin(2 * PI * j / n);
        }
        for (uint32_t i = 0; i < n; i++) win[i] = (float)(0.5 - 0.5 * cos(2 * PI * i / n));
        pk_fft f = { n, win, fc, fs, rev };
        uint32_t count = 1 + rnd() % 37;
        float *sig = xmalloc(((size_t)count * 160 + n) * 4);
        for (size_t i = 0; i < (size_t)count * 160 + n; i++) sig[i] = awkward(1.0f);
        const float **xs = xmalloc(count * sizeof *xs);
        for (uint32_t w = 0; w < count; w++) xs[w] = sig + (size_t)w * 160;
        float *o1 = xmalloc((size_t)count * (m + 1) * 4), *o2 = xmalloc((size_t)count * (m + 1) * 4);
        float *s1 = xmalloc(PK_K_STFT_SCRATCH(n) * 4), *s2 = xmalloc(PK_K_STFT_SCRATCH(n) * 4);
        kt->stft(o1, m + 1, xs, count, &f, s1);
        kr->stft(o2, m + 1, xs, count, &f, s2);
        same("stft", o1, o2, (size_t)count * (m + 1), 4);
        xfree(rev); xfree(win); xfree(fc); xfree(fs); xfree(sig); xfree(xs); xfree(o1); xfree(o2);
        xfree(s1); xfree(s2);
    }
}

/* ---------------------------------------------------------- resampling --- */

/* nb blocks of a resampler with orig inputs and nw outputs a block: random
 * taps, up to maxlen a phase (none, sometimes), at random places in a
 * window of orig + 2 width inputs, as core/resample.c's are */
static void resample_case(uint32_t orig, uint32_t nw, uint32_t maxlen, uint32_t nb) {
    const uint32_t width = 1 + maxlen / 2, win = orig + 2 * width;
    uint32_t *first = xmalloc(nw * 4), *len = xmalloc(nw * 4);
    size_t *at = xmalloc(nw * sizeof *at), used = 0;
    for (uint32_t j = 0; j < nw; j++) {
        uint32_t l = rnd() % 11 ? rnd() % (maxlen + 1) : 0;
        if (l > win) l = win;
        uint32_t f = rnd() % (win - l + 1);
        first[j] = f;
        len[j] = l;
        at[j] = used;
        used += l;
    }
    float *k = xmalloc((used + 1) * 4), *x = xmalloc(((size_t)nb * orig + win) * 4);
    for (size_t i = 0; i < used; i++) k[i] = frand() * 0.3f;
    for (size_t i = 0; i < (size_t)nb * orig + win; i++) x[i] = awkward(1.0f);
    float *y1 = xmalloc(((size_t)nb * nw + 1) * 4), *y2 = xmalloc(((size_t)nb * nw + 1) * 4);
    kt->resample(y1, x, nb, orig, nw, k, at, first, len);
    kr->resample(y2, x, nb, orig, nw, k, at, first, len);
    same("resample", y1, y2, (size_t)nb * nw, 4);
    xfree(first); xfree(len); xfree(at); xfree(k); xfree(x); xfree(y1); xfree(y2);
}

static void resample_cases(void) {
    /* the rates the engine meets, reduced by their gcd: 44.1 and 22.05 kHz
     * (441 in, 160 or 320 out), 48 and 32 kHz (3 and 2 to 1), 8 kHz (1 to
     * 2), 11.025 kHz (441 to 640); then any */
    static const uint32_t pairs[][3] = { { 441, 160, 36 }, { 441, 320, 36 }, { 3, 1, 40 }, { 2, 1, 26 },
                                         { 1, 2, 26 }, { 441, 640, 26 } };
    for (size_t p = 0; p < sizeof pairs / sizeof pairs[0]; p++)
        for (uint32_t nb = 0; nb <= 19; nb += 1 + p % 3)
            resample_case(pairs[p][0], pairs[p][1], pairs[p][2], nb);
    for (int rep = 0; rep < 40; rep++) {
        uint32_t orig = 1 + rnd() % 60;
        uint32_t nw = 1 + rnd() % 9;
        uint32_t maxlen = rnd() % 48;
        uint32_t nb = rnd() % 26;
        resample_case(orig, nw, maxlen, nb);
    }
}

/* ----------------------------------------------------------- the model --- */

static void model_cases(const char *path, uint32_t qb) {
    char err[256];
    pk_model *m = pk_model_load(path, err, sizeof err);
    if (!m) {
        printf("kcheck: %s\n", err);
        g_bad++;
        return;
    }
    /* the cases below read a Parakeet's or Haas's Conformer and prediction layers */
    pk_model_caps caps;
    pk_model_caps_get(m, &caps);
    if (strcmp(caps.family, "parakeet-tdt") && strcmp(caps.family, "haas-tdt")) {
        printf("kcheck: %s is a %s model: its matrices are taken from a Parakeet's or Haas's\n", path, caps.family);
        g_bad++;
        pk_model_free(m);
        return;
    }
    const pk_layer *L = &m->layers[m->n_layers / 2];
    const pk_q8 *mats[8];
    size_t nmats = 0;
    mats[nmats++] = &L->ff1_up;
    mats[nmats++] = &L->ff1_down;
    mats[nmats++] = &L->q;
    mats[nmats++] = &L->o;
    mats[nmats++] = &L->pw1;
    if (m->jout.q)
        mats[nmats++] = &m->jout;
    if (m->lstm)
        mats[nmats++] = &m->lstm[0].wx;
    else if (m->kda && m->kda->layers[0].in_proj.q)
        mats[nmats++] = &m->kda->layers[0].in_proj;
    for (size_t i = 0; i < nmats; i++) {
        const pk_q8 *q = mats[i];
        uint32_t T = i < 5 ? 1 + rnd() % 13 : 1;
        float *x = xmalloc((size_t)T * q->cols * 4);
        for (size_t k = 0; k < (size_t)T * q->cols; k++) x[k] = awkward(3.0f);
        gemm_q8_case("real", q->rows, q->cols, T, i < 5 ? qb : q->cols, i % 2, i % 3 == 0, q->q, q->s, x);
        xfree(x);
    }
    pk_model_free(m);
}

static void model_kda_cases(const char *path) {
    char err[256];
    pk_model *m = pk_model_load(path, err, sizeof err);
    if (!m)
        return;
    if (m->kda) {
        const pk_kda_layer *kl = &m->kda->layers[0];
        const uint32_t H = m->kda->heads, kh = m->kda->head_dim, vh = m->kda->v_dim, W = m->kda->conv_size;
        const uint32_t K = H * kh, Vd = H * vh, C = 2 * K + Vd;
        float *o1 = xmalloc(Vd * 4), *o2 = xmalloc(Vd * 4);
        float *cs1 = xmalloc((size_t)C * W * 4), *cs2 = xmalloc((size_t)C * W * 4);
        float *S1 = xmalloc((size_t)H * kh * vh * 4), *S2 = xmalloc((size_t)H * kh * vh * 4);
        float *q1 = xmalloc(C * 4), *q2 = xmalloc(C * 4);
        float *qin = xmalloc(C * 4), *gr = xmalloc(K * 4), *gt = xmalloc(Vd * 4), *br = xmalloc(H * 4);
        for (int step = 0; step < 6; step++) {
            for (uint32_t i = 0; i < C; i++) qin[i] = awkward(2.0f);
            for (uint32_t i = 0; i < K; i++) gr[i] = awkward(6.0f);
            for (uint32_t i = 0; i < Vd; i++) gt[i] = awkward(6.0f);
            for (uint32_t i = 0; i < H; i++) br[i] = awkward(4.0f);
            (kt->kda_step ? kt->kda_step : kr->kda_step)(o1, cs1, S1, q1, qin, gr, gt, br,
                                                         kl->conv_w, kl->a, kl->dt_bias, kl->o_norm,
                                                         H, kh, vh, W);
            kr->kda_step(o2, cs2, S2, q2, qin, gr, gt, br,
                         kl->conv_w, kl->a, kl->dt_bias, kl->o_norm, H, kh, vh, W);
            same("kda_step real: out", o1, o2, Vd, 4);
            same("kda_step real: conv_state", cs1, cs2, (size_t)C * W, 4);
            same("kda_step real: S", S1, S2, (size_t)H * kh * vh, 4);
        }
        xfree(o1); xfree(o2); xfree(cs1); xfree(cs2); xfree(S1); xfree(S2);
        xfree(q1); xfree(q2); xfree(qin); xfree(gr); xfree(gt); xfree(br);
    }
    pk_model_free(m);
}

/* The fast mode's blocks of 64 (pk_asr_set_fast_mode), the shapes of the
 * cases of 32 above, after all of them, so that adding these moved none */
static void fast_cases(const char *model) {
    for (int rep = 0; rep < 30; rep++) {
        uint32_t n = 64 * (1 + rnd() % 20);
        uint32_t T = 1 + rnd() % 20;
        size_t xs = n + 32 * (rnd() % 2);
        quant_case(T, n, 64, xs, rep % 3 ? 1.0f : 1e4f);
    }
    static const uint32_t ns[] = { 64, 128, 256, 640, 1024, 4096 };
    for (int rep = 0; rep < 60; rep++) {
        uint32_t n = ns[rnd() % 6];
        uint32_t rows = 16 * (1 + rnd() % 24);
        uint32_t T = rep % 4 == 0 ? 1 : 1 + rnd() % 37;
        if (n == 4096 && rows > 64) rows = 64;
        int add = rnd() % 2;
        int bias = rnd() % 2;
        gemm_q8_case("random", rows, n, T, 64, add, bias, NULL, NULL, NULL);
    }
    if (model)
        model_cases(model, 64);
}

/* The diarizer's scores (core/diar.c, keys_item): a head's 64 dimensions
 * in two blocks against a full step's keys as weights, 688 rows, for an
 * item's 16 queries and for a step's last 12; and the operands as they are
 * quantized from a stream 512 wide, a key one block of 64, a query two. */
static void scores_cases(void) {
    gemm_q8_case("scores", 688, 64, 16, 32, 0, 0, NULL, NULL, NULL);
    gemm_q8_case("scores", 688, 64, 12, 32, 0, 0, NULL, NULL, NULL);
    quant_case(16, 64, 64, 512, 1.0f);
    quant_case(12, 64, 32, 512, 1.0f);
}

/* Products of more columns than a backend takes at a time. x86's copy
 * 192 KB of activations, 48 columns of 4096 inputs and 192 of 1024, and
 * tile them by 4, 6 or 12: these end a block on its edge, one column
 * over, and short of a tile, for one panel, a pair, three and four. */
static void blocks_cases(void) {
    static const uint32_t shape[][2] = { { 4096, 47 }, { 4096, 48 }, { 4096, 49 }, { 4096, 53 },
                                         { 4096, 59 }, { 4096, 61 }, { 4096, 97 }, { 4096, 101 },
                                         { 1024, 193 }, { 1024, 199 }, { 1024, 204 }, { 1024, 385 } };
    for (uint32_t i = 0; i < sizeof shape / sizeof shape[0]; i++) {
        uint32_t n = shape[i][0];
        uint32_t qb = i % 3 == 0 ? 32 : i % 3 == 1 ? 64 : n;
        gemm_q8_case("blocks", 16 * (1 + i % 4), n, shape[i][1], qb, (int)(i % 2), (int)(i / 2 % 2), NULL, NULL, NULL);
    }
}

/* The int8 product from several threads at once. A backend's calls may
 * share what one thread never contends for: neon-sme's share a cluster's
 * SME unit, which two threads have at a time while the others' calls are
 * SDOT's in pieces until it has a place (backend/neon/kernels.c). So a
 * pool of 8 runs the same product 48 times, each into an output of its
 * own, whole and from packed columns turn about, and each is held to
 * ref's: a last group SMOPA pads, one it leaves to SDOT, and whole
 * sixteens. */
typedef struct {
    const int8_t *w, *xp;
    const float *ws, *dp;
    const pk_act *a;
    uint32_t rows;
    float *out;                             /* [items][a->T * rows] */
} shared_job;

static void shared_item(void *arg, int i, int th) {
    shared_job *j = arg;
    float *o = j->out + (size_t)i * j->a->T * j->rows;
    (void)th;
    if (j->xp && i % 2)
        kt->gemm_q8_packed(o, j->rows, j->w, j->ws, NULL, j->rows, j->a, 0, j->xp, j->dp);
    else
        kt->gemm_q8(o, j->rows, j->w, j->ws, NULL, j->rows, j->a, 0);
}

static void shared_cases(void) {
    enum { ITEMS = 48 };
    static const uint32_t shape[][3] = { { 64, 1024, 203 }, { 64, 4096, 53 }, { 128, 1024, 96 } };
    pk_pool *pool = pk_pool_new(8);
    if (!pool) {
        fprintf(stderr, "kcheck: no pool\n");
        exit(1);
    }
    for (uint32_t s = 0; s < sizeof shape / sizeof shape[0]; s++) {
        const uint32_t rows = shape[s][0], n = shape[s][1], T = shape[s][2], qb = 32, nb = n / qb;
        const uint32_t Tp = (T + 15) & ~15u;
        int8_t *w = xmalloc((size_t)rows * n);
        float *ws = xmalloc(rows * sizeof *ws), *x = xmalloc((size_t)T * n * sizeof *x);
        for (uint32_t r = 0; r < rows; r++) {
            ws[r] = 0.01f * (frand() + 1.5f);
            for (uint32_t k = 0; k < n; k++)
                *wq_at(w, n, r, k) = (int8_t)((int)(rnd() % 255) - 127);
        }
        for (size_t i = 0; i < (size_t)T * n; i++) x[i] = awkward(2.0f);
        pk_act a = { xmalloc((size_t)T * n), xmalloc((size_t)T * nb * 4), n, qb, T };
        kr->quantize(&a, x, n);
        int8_t *xp = kt->act_pack ? xmalloc((size_t)Tp * n) : NULL;
        float *dp = kt->act_pack ? xmalloc((size_t)Tp * nb * sizeof *dp) : NULL;
        for (uint32_t t0 = 0; xp && t0 < T; t0 += 16)
            kt->act_pack(xp + (size_t)t0 * n, dp + (size_t)t0 * nb, &a, t0);
        float *want = xmalloc((size_t)T * rows * sizeof *want);
        float *out = xmalloc((size_t)ITEMS * T * rows * sizeof *out);
        kr->gemm_q8(want, rows, w, ws, NULL, rows, &a, 0);
        shared_job j = { w, xp, ws, dp, &a, rows, out };
        pk_pool_run(pool, shared_item, &j, ITEMS);
        for (int i = 0; i < ITEMS; i++) {
            char msg[160];
            snprintf(msg, sizeof msg, "gemm_q8%s on 8 threads, call %d: rows %u n %u T %u",
                     xp && i % 2 ? "_packed" : "", i, rows, n, T);
            same(msg, out + (size_t)i * T * rows, want, (size_t)T * rows, 4);
        }
        xfree(w); xfree(ws); xfree(x); xfree(a.q); xfree(a.d);
        xfree(xp); xfree(dp); xfree(want); xfree(out);
    }
    pk_pool_free(pool);
}

/* The float product where a backend's columns go sixteen at a time and
 * its panels four (neon-sme's FMOPA): every count of columns and panels a
 * call can leave over, and the values at which such a path could part
 * from ref. A NaN with a sign and a payload, in x, in the matrix and in
 * the bias, which fmaf carries to the output and an instruction that
 * writes ZA does not; an infinity by a zero; chains that end at -0, which
 * ref's sum with the bias or with 0.0f makes +0; and the bias as out, with
 * a NaN and without. One NaN to a call: where two meet, which survives is
 * the instruction set's own choice. Each out has 16 columns more than the
 * call's, which a block of 16 would write and no call may. */
static void gemm_f32_odd_case(int kind, uint32_t rows, uint32_t n, uint32_t T, int bias_kind,
                              int relu) {
    const size_t os = rows + 16, xs = n + 3, bs = bias_kind == 2 ? os : 0;
    float *w = xmalloc((size_t)n * rows * sizeof *w);
    float *x = xmalloc(((size_t)T * xs + n) * sizeof *x);
    const size_t no = (size_t)(T + 16) * os;
    float *b = xmalloc(no * sizeof *b);
    float *o1 = xmalloc(no * sizeof *o1);
    float *o2 = xmalloc(no * sizeof *o2);
    const uint32_t nanbits = 0xffc01234u;
    float nan;
    memcpy(&nan, &nanbits, sizeof nan);
    for (size_t i = 0; i < (size_t)n * rows; i++) w[i] = kind == 4 ? 1e-30f : awkward(1.0f);
    for (size_t i = 0; i < (size_t)T * xs + n; i++) x[i] = kind == 4 ? -1e-30f : awkward(1.0f);
    for (size_t i = 0; i < no; i++) b[i] = o1[i] = o2[i] = awkward(2.0f);
    const uint32_t t = rnd() % T;
    const uint32_t k = rnd() % n;
    const uint32_t r = rnd() % rows;
    switch (kind) {
    case 0: case 6: x[t * xs + k] = nan; break;
    case 1: w[((size_t)(r / 16) * n + k) * 16 + r % 16] = nan; break;
    case 2:
        x[t * xs + k] = INFINITY;
        w[((size_t)(r / 16) * n + k) * 16 + r % 16] = 0.0f;
        break;
    case 3: b[bs ? t * bs + r : r] = nan; break;
    default: break;
    }
    const float *bb1 = bias_kind ? b : NULL, *bb2 = bias_kind ? b : NULL;
    const int alias = kind >= 5;            /* the bias is out: each run adds to its own copy */
    if (alias) {
        memcpy(o1, b, no * sizeof *b);
        memcpy(o2, b, no * sizeof *b);
        bb1 = o1;
        bb2 = o2;
    }
    kt->gemm_f32(o1, os, w, n, rows, n, x, xs, T, bb1, alias ? os : bs, relu);
    kr->gemm_f32(o2, os, w, n, rows, n, x, xs, T, bb2, alias ? os : bs, relu);
    char msg[128];
    snprintf(msg, sizeof msg, "gemm_f32 odd %d: rows %u n %u T %u bias %d relu %d", kind, rows, n, T,
             bias_kind, relu);
    same(msg, o1, o2, no, 4);
    xfree(w); xfree(x); xfree(b); xfree(o1); xfree(o2);
}

typedef struct {
    const float *w, *x;
    uint32_t rows, n, T;
    size_t xs;
    float *out;                             /* [items][T * rows] */
} shared_f32_job;

static void shared_f32_item(void *arg, int i, int th) {
    shared_f32_job *j = arg;
    (void)th;
    kt->gemm_f32(j->out + (size_t)i * j->T * j->rows, j->rows, j->w, j->n, j->rows, j->n, j->x, j->xs,
                 j->T, NULL, 0, 0);
}

static void f32_wide_cases(void) {
    static const uint32_t Ts[] = { 2, 3, 15, 16, 17, 35 }, Rs[] = { 16, 48, 64, 80, 176 };
    static const uint32_t Ns[] = { 1, 17, 64, 130 };
    int i = 0;
    for (uint32_t a = 0; a < 6; a++)
        for (uint32_t b = 0; b < 5; b++)
            for (uint32_t c = 0; c < 4; c++, i++)
                gemm_f32_case(Rs[b], Ns[c] + 3, 1, Ns[c], Ts[a], Ns[c] + 5, i % 3, i / 3 % 2);
    for (int kind = 0; kind < 7; kind++)
        for (uint32_t a = 0; a < 6; a++)
            for (uint32_t b = 1; b < 4; b += 2, i++)
                gemm_f32_odd_case(kind, Rs[b], kind == 4 ? 3 : 40, Ts[a],
                                  kind == 3 ? 1 + i % 2 : kind >= 5 ? 2 : kind == 4 ? 0 : i % 3,
                                  kind == 4 ? i % 2 : i / 2 % 2);

    /* and from several threads at once, as the int8 product's above: the
     * attention's two shapes and one that leaves columns and panels over */
    enum { ITEMS = 48 };
    static const uint32_t shape[][3] = { { 688, 64, 16 }, { 64, 684, 16 }, { 80, 100, 37 } };
    pk_pool *pool = pk_pool_new(8);
    if (!pool) {
        fprintf(stderr, "kcheck: no pool\n");
        exit(1);
    }
    for (uint32_t s = 0; s < sizeof shape / sizeof shape[0]; s++) {
        const uint32_t rows = shape[s][0], n = shape[s][1], T = shape[s][2];
        float *w = xmalloc((size_t)rows * n * sizeof *w), *x = xmalloc((size_t)T * n * sizeof *x);
        float *want = xmalloc((size_t)T * rows * sizeof *want);
        float *out = xmalloc((size_t)ITEMS * T * rows * sizeof *out);
        for (size_t k = 0; k < (size_t)rows * n; k++) w[k] = awkward(1.0f);
        for (size_t k = 0; k < (size_t)T * n; k++) x[k] = awkward(1.0f);
        kr->gemm_f32(want, rows, w, n, rows, n, x, n, T, NULL, 0, 0);
        shared_f32_job j = { w, x, rows, n, T, n, out };
        pk_pool_run(pool, shared_f32_item, &j, ITEMS);
        for (int c = 0; c < ITEMS; c++) {
            char msg[160];
            snprintf(msg, sizeof msg, "gemm_f32 on 8 threads, call %d: rows %u n %u T %u", c, rows, n, T);
            same(msg, out + (size_t)c * T * rows, want, (size_t)T * rows, 4);
        }
        xfree(w); xfree(x); xfree(want); xfree(out);
    }
    pk_pool_free(pool);
}

/* The speaker embedder's kernels (backend/kernels.h), at widths that are
 * multiples of nothing. A backend that leaves one NULL runs ref's, so its
 * case passes by construction until a backend gives it one of its own. */
#define EK(fn) (kt->fn ? kt->fn : kr->fn)
static void embed_cases(void) {
    for (int rep = 0; rep < 40; rep++) {
        uint32_t T = 1 + rnd() % 30;
        uint32_t F = 1 + rnd() % 20;
        uint32_t C = 1 + rnd() % 50;
        uint32_t kt_ = 1 + 2 * (rnd() % (rep % 4 == 3 ? 30 : 3));
        uint32_t kf = rep % 3 ? 3 : 1;
        int dw = rnd() % 4 != 0;
        int bias = rnd() % 2;
        uint32_t t0 = rnd() % T;
        uint32_t t1 = t0 + 1 + rnd() % (T - t0);
        const size_t img = (size_t)T * F * C;
        float *x = xmalloc(img * 4), *w = xmalloc((size_t)C * kt_ * kf * 4), *b = xmalloc(C * 4);
        float *o1 = xmalloc(img * 4), *o2 = xmalloc(img * 4);
        for (size_t i = 0; i < img; i++) x[i] = awkward(2.0f);
        for (size_t i = 0; i < (size_t)C * kt_ * kf; i++) w[i] = awkward(1.0f);
        for (uint32_t i = 0; i < C; i++) b[i] = awkward(1.0f);
        memset(o1, 0, img * 4);
        memset(o2, 0, img * 4);
        EK(dwconv2d)(o1, x, T, F, C, dw, w, bias ? b : NULL, kt_, kf, t0, t1);
        kr->dwconv2d(o2, x, T, F, C, dw, w, bias ? b : NULL, kt_, kf, t0, t1);
        same("dwconv2d", o1, o2, img, 4);

        /* the patch convolution: To x Fo from (To kt) x (Fo kf), Co a multiple of Ci */
        uint32_t pt = 1 + rnd() % 4, pf = 1 + rnd() % 3;
        uint32_t To = 1 + rnd() % 8, Fo = 1 + rnd() % 8;
        uint32_t Ci = 1 + rnd() % 12, Co = Ci * (1 + rnd() % 4);
        const size_t ni = (size_t)To * pt * Fo * pf * Ci, no = (size_t)To * Fo * Co;
        float *px = xmalloc(ni * 4), *pw = xmalloc((size_t)Co * pt * pf * 4), *pb = xmalloc(Co * 4);
        float *q1 = xmalloc(no * 4), *q2 = xmalloc(no * 4);
        for (size_t i = 0; i < ni; i++) px[i] = awkward(2.0f);
        for (size_t i = 0; i < (size_t)Co * pt * pf; i++) pw[i] = awkward(1.0f);
        for (uint32_t i = 0; i < Co; i++) pb[i] = awkward(1.0f);
        EK(patchconv)(q1, px, Fo, Ci, Co, pw, pb, pt, pf, 0, To);
        kr->patchconv(q2, px, Fo, Ci, Co, pw, pb, pt, pf, 0, To);
        same("patchconv", q1, q2, no, 4);

        /* the scale and shift, alone, without its shift and added; the
         * layer norm of any width, in place */
        const size_t P = (size_t)T * F;
        int add = rnd() % 2;
        memcpy(o1, x, img * 4);
        memcpy(o2, x, img * 4);
        EK(chanscale)(o1, x, P, C, w, add ? NULL : b, add);
        kr->chanscale(o2, x, P, C, w, add ? NULL : b, add);
        same("chanscale", o1, o2, img, 4);
        EK(layernorm_div)(o1, C, x, C, (uint32_t)P, C, w, b, 1e-6f);
        kr->layernorm_div(o2, C, x, C, (uint32_t)P, C, w, b, 1e-6f);
        same("layernorm_div", o1, o2, img, 4);
        EK(layernorm_div)(o1, C, o1, C, (uint32_t)P, C, w, b, 1e-6f);
        kr->layernorm_div(o2, C, o2, C, (uint32_t)P, C, w, b, 1e-6f);
        same("layernorm_div in place", o1, o2, img, 4);
        memcpy(o1, x, img * 4);
        memcpy(o2, x, img * 4);
        EK(gelu_tanh)(o1, img);
        kr->gelu_tanh(o2, img);
        same("gelu_tanh", o1, o2, img, 4);
        memcpy(o1, x, img * 4);
        memcpy(o2, x, img * 4);
        EK(tanh)(o1, img);
        kr->tanh(o2, img);
        same("tanh", o1, o2, img, 4);
        xfree(x); xfree(w); xfree(b); xfree(o1); xfree(o2);
        xfree(px); xfree(pw); xfree(pb); xfree(q1); xfree(q2);
    }
}
#undef EK

static void kda_cases(void) {
    static const uint32_t shapes[][4] = {
        { 5, 64, 64, 4 },   /* Haas-ja-v1.5 */
        { 2, 32, 32, 4 },   /* tiny-haas */
        { 3, 16, 96, 4 },   /* kh=16, 3 strips of 32 */
        { 2, 48, 128, 1 },  /* W=1, 4 strips of 32 */
        { 2, 32, 64, 7 },   /* general W */
        { 1, 64, 256, 3 },  /* max vh=256 */
    };
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; s++) {
        const uint32_t H = shapes[s][0], kh = shapes[s][1], vh = shapes[s][2], W = shapes[s][3];
        const uint32_t K = H * kh, Vd = H * vh, C = 2 * K + Vd;
        float *o1 = xmalloc(Vd * 4), *o2 = xmalloc(Vd * 4);
        float *cs1 = xmalloc((size_t)C * W * 4), *cs2 = xmalloc((size_t)C * W * 4);
        float *S1 = xmalloc((size_t)H * kh * vh * 4), *S2 = xmalloc((size_t)H * kh * vh * 4);
        float *q1 = xmalloc(C * 4), *q2 = xmalloc(C * 4);
        float *qin = xmalloc(C * 4), *gr = xmalloc(K * 4), *gt = xmalloc(Vd * 4), *br = xmalloc(H * 4);
        float *cw = xmalloc((size_t)C * W * 4), *a = xmalloc(H * 4);
        float *dtb = xmalloc(K * 4), *on = xmalloc(vh * 4);
        for (size_t i = 0; i < (size_t)C * W; i++) cw[i] = awkward(1.0f);
        for (uint32_t i = 0; i < H; i++) a[i] = 0.05f + 2.0f * (float)(rnd() % 1000) / 1000.0f;
        for (uint32_t i = 0; i < K; i++) dtb[i] = awkward(8.0f);
        for (uint32_t i = 0; i < vh; i++) on[i] = awkward(2.0f);
        for (int step = 0; step < 5; step++) {
            float sc = step == 4 ? 0.0f : step == 3 ? 40.0f : 3.0f;
            for (uint32_t i = 0; i < C; i++) qin[i] = sc == 0.0f ? 0.0f : awkward(sc);
            for (uint32_t i = 0; i < K; i++) gr[i] = awkward(step == 3 ? 35.0f : 5.0f);
            for (uint32_t i = 0; i < Vd; i++) gt[i] = awkward(step == 3 ? 40.0f : 5.0f);
            for (uint32_t i = 0; i < H; i++) br[i] = awkward(6.0f);
            (kt->kda_step ? kt->kda_step : kr->kda_step)(o1, cs1, S1, q1, qin, gr, gt, br,
                                                         cw, a, dtb, on, H, kh, vh, W);
            kr->kda_step(o2, cs2, S2, q2, qin, gr, gt, br,
                         cw, a, dtb, on, H, kh, vh, W);
            same("kda_step out", o1, o2, Vd, 4);
            same("kda_step conv_state", cs1, cs2, (size_t)C * W, 4);
            same("kda_step S", S1, S2, (size_t)H * kh * vh, 4);
        }
        xfree(o1); xfree(o2); xfree(cs1); xfree(cs2); xfree(S1); xfree(S2);
        xfree(q1); xfree(q2); xfree(qin); xfree(gr); xfree(gt); xfree(br);
        xfree(cw); xfree(a); xfree(dtb); xfree(on);
    }
}

static void run(const char *model) {
    /* each rnd() in a statement of its own: the order a compiler evaluates
     * a call's arguments in is its own, and the cases should be the same
     * on every compiler */
    quant_nonfinite_case();
    for (int rep = 0; rep < 60; rep++) {
        uint32_t n = 32 * (1 + rnd() % 40);
        uint32_t T = 1 + rnd() % 20;
        uint32_t qb = rnd() % 2 ? 32 : n;
        size_t xs = n + 32 * (rnd() % 2);
        quant_case(T, n, qb, xs, rep % 3 ? 1.0f : 1e4f);
    }
    static const uint32_t ns[] = { 32, 64, 96, 256, 640, 1024, 4096 };
    for (int rep = 0; rep < 120; rep++) {
        uint32_t n = ns[rnd() % 7];
        uint32_t rows = 16 * (1 + rnd() % 24);
        uint32_t T = rep % 4 == 0 ? 1 : 1 + rnd() % 37;
        if (n == 4096 && rows > 64) rows = 64;
        uint32_t qb = rnd() % 3 ? 32 : n;
        int add = rnd() % 2;
        int bias = rnd() % 2;
        gemm_q8_case("random", rows, n, T, qb, add, bias, NULL, NULL, NULL);
    }
    for (int rep = 0; rep < 80; rep++) {
        uint32_t rows = 16 * (1 + rnd() % 12);
        uint32_t ld = 1 + rnd() % 200;
        uint32_t k0 = rnd() % ld;
        uint32_t n = 1 + rnd() % (ld - k0);
        uint32_t T = 1 + rnd() % 23;
        size_t xs = n + rnd() % 9;
        int bias = rnd() % 3;
        int relu = rnd() % 2;
        gemm_f32_case(rows, ld, k0, n, T, xs, bias, relu);
    }
    rows_cases();
    conv_cases();
    stft_cases();
    resample_cases();
    if (model)
        model_cases(model, 32);
    quant_tiny_case();      /* it draws from rnd() and moves no case before it */
    fast_cases(model);
    blocks_cases();         /* likewise */
    shared_cases();
    f32_wide_cases();       /* likewise */
    scores_cases();         /* likewise */
    embed_cases();          /* likewise */
    kda_cases();            /* likewise */
    if (model)
        model_kda_cases(model);
}

/* Each backend sees the same cases: the generator starts again for each.
 * A build of ref alone holds ref to its float64 definitions, which every
 * run does on the way. */
int main(int argc, char **argv) {
    kr = &pk_kernels_ref;
    int bad = 0, ran = 0;
    for (const pk_kernels *const *k = pk_kernels_built; *k; k++) {
        if (*k == kr && ran)
            break;
        const char *lack = pk_os_cpu_lacks((*k)->needs);
        if (lack) {
            printf("kcheck: %s: this CPU has no %s - skipped\n", (*k)->name, lack);
            continue;
        }
        kt = *k;
        g_rng = 0x9E3779B97F4A7C15ull;
        g_bad = g_cases = 0;
        run(argc > 1 ? argv[1] : NULL);
        printf("kcheck: %s, %d cases: %s\n", kt->name, g_cases, g_bad ? "FAIL" : "every one ref's bits");
        bad += g_bad;
        ran++;
    }
    return bad != 0;
}
