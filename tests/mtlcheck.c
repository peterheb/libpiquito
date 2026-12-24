/* Metal 4 compute kernel unit test suite: verifies every MSL 4.0 kernel in
 * gpu/metal/ directly against backend/ref and exact FP32/BF16 reference math
 * on normal and edge shapes.
 *
 * Skips cleanly when built without PK_METAL or on a host without Metal 4.
 * Exits non-zero if any kernel check fails.
 */
#include "kernels.h"
#include "pkf.h"
#include "vmath.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PK_METAL
int main(void) {
    printf("mtlcheck: built without Metal support - skipped\n");
    return 0;
}
#else

#include "mtl_internal.h"

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static uint32_t rnd32(void) {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (uint32_t)((g_rng * 0x2545f4914f6cdd1dull) >> 32);
}

static float frand(float scale) {
    return ((float)(rnd32() & 0x00ffffffu) / (float)0x00800000u - 1.0f) * scale;
}

static void *xmalloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) { fprintf(stderr, "mtlcheck: OOM (%zu)\n", n); exit(2); }
    return p;
}

static int g_fail  = 0;
static int g_cases = 0;

static float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16u;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static uint16_t f32_to_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16u) | 0x0040u);
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16u);
}

static void check_close(const char *what, const float *got, const float *ref, size_t n,
                        float abs_tol, float rel_tol) {
    g_cases++;
    float max_abs = 0.0f, max_rel = 0.0f;
    size_t worst = 0, bad_nan = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) { bad_nan++; continue; }
        float d = fabsf(got[i] - ref[i]);
        float r = d / (fabsf(ref[i]) + 1e-6f);
        if (d > max_abs) { max_abs = d; worst = i; }
        if (r > max_rel) max_rel = r;
    }
    int ok = (bad_nan == 0);
    if (ok) {
        for (size_t i = 0; i < n; i++) {
            float d = fabsf(got[i] - ref[i]);
            float lim = abs_tol + rel_tol * fabsf(ref[i]);
            if (d > lim) { ok = 0; worst = i; break; }
        }
    }
    if (!ok) {
        g_fail++;
        printf("FAIL %s: worst[%zu] got=%.7g ref=%.7g max_abs=%.4g max_rel=%.4g nan=%zu\n",
               what, worst, got[worst], ref[worst], max_abs, max_rel, bad_nan);
    }
}

static void check_bf16_close(const char *what, const uint16_t *got_bf, const float *ref, size_t n,
                             float abs_tol, float rel_tol) {
    float *got = xmalloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) got[i] = bf16_to_f32(got_bf[i]);
    check_close(what, got, ref, n, abs_tol, rel_tol);
    free(got);
}

static float ref_act(float x, uint32_t act) {
    if (act == 1u) return x > 0.0f ? x : 0.0f;
    if (act == 2u) return x * pk_sigmoidf(x);
    if (act == 3u) return x * 0.5f * (1.0f + pk_erff(x * PK_SQRT1_2F));
    if (act == 4u) {
        float u = 0.683202862739563f * x - 0.31602001190185547f;
        return u * pk_sigmoidf(u) - 0.012898006476461887f * x + 0.133248575988922f;
    }
    if (act == 5u) {
        float u = 0.639521598815918f * x - 2.087040662765503f;
        return u * pk_sigmoidf(u) - 0.021007252857089043f * x + 0.2303316444158554f;
    }
    return x;
}

static uint32_t flags_to_act(uint32_t flags) {
    if (flags & 4u)   return 1u;
    if (flags & 8u)   return 2u;
    if (flags & 16u)  return 3u;
    if (flags & 64u)  return 4u;
    if (flags & 128u) return 5u;
    return 0u;
}

/* ------------------------------------------------ pk_mtl_unpack_q8 --- */

static void test_unpack_q8(void) {
    const uint32_t R = 48, K = 64;
    int8_t *rm_ref = xmalloc((size_t)R * K);
    int8_t *pk     = xmalloc((size_t)R * K);
    int8_t *rm_got = xmalloc((size_t)R * K);
    for (size_t i = 0; i < (size_t)R * K; i++)
        rm_ref[i] = (int8_t)((int)(rnd32() % 255u) - 127);
    /* Pack into PK_Q8 16x4 panels */
    for (uint32_t p = 0; p < R / 16u; p++) {
        for (uint32_t k4 = 0; k4 < K / 4u; k4++) {
            for (uint32_t l = 0; l < 16u; l++) {
                memcpy(pk + ((size_t)p * (K / 4u) + k4) * 64u + l * 4u,
                       rm_ref + (size_t)(p * 16u + l) * K + k4 * 4u, 4u);
            }
        }
    }
    pk_mtl_unpack_q8(rm_got, pk, R, K);
    g_cases++;
    if (memcmp(rm_got, rm_ref, (size_t)R * K) != 0) {
        g_fail++;
        printf("FAIL pk_mtl_unpack_q8: mismatch\n");
    }
    free(rm_ref); free(pk); free(rm_got);
}

/* ------------------------------------------------ cast_f32_bf16 --- */

static void test_cast(pk_mtl_ctx *c) {
    const uint32_t N = 1029;
    float *x   = xmalloc(N * sizeof(float));
    float *ref = xmalloc(N * sizeof(float));
    for (uint32_t i = 0; i < N; i++) x[i] = frand(6.0f);

    pk_mtl_buf bx, bbf;
    pk_mtl_buf_alloc(c, &bx,  N * sizeof(float));
    pk_mtl_buf_alloc(c, &bbf, N * 2u);
    memcpy(bx.ptr, x, N * sizeof(float));

    for (uint32_t act = 0; act <= 5u; act++) {
        for (uint32_t i = 0; i < N; i++) ref[i] = ref_act(x[i], act);
        struct { uint32_t N, act; } args = { N, act };
        const pk_mtl_buf *bufs[2] = { &bx, &bbf };
        if (pk_mtl_run_kernel(c, c->pso.cast_f32_bf16, bufs, NULL, 2, &args, sizeof args,
                              (N + 255u) / 256u, 1, 1, 256, 1, 1) != 0) {
            g_fail++; printf("FAIL cast_f32_bf16 act=%u: launch failed\n", act); continue;
        }
        char lbl[64];
        snprintf(lbl, sizeof lbl, "cast_f32_bf16 act=%u", act);
        check_bf16_close(lbl, (const uint16_t *)bbf.ptr, ref, N, 1e-4f, 8e-3f);
    }

    pk_mtl_buf_free(c, &bx);
    pk_mtl_buf_free(c, &bbf);
    free(x); free(ref);
}

/* ------------------------------------------- gemm_w8_bf16 & gemv_t1 --- */

static void test_gemm(pk_mtl_ctx *c) {
    const struct { uint32_t R, K, T, os_extra, flags; } cases[] = {
        {  16,   32,  1,  0, 0 },
        {  48,   64,  1,  0, 1 | 4 },
        {  80,  576,  1,  0, 1 | 8 },
        { 128,  256,  1,  0, 1 | 16 | 32 },
        {  48,   64, 17,  0, 1 },
        {  64,   64, 64, 16, 3 },
        {  80,  128, 65,  0, 1 | 4 },
        { 192,  576, 33,  0, 1 | 8 | 32 },
        { 128,  256, 19,  0, 1 | 16 },
        { 512, 1024, 37,  0, 2 },
        { 144,   32, 41, 16, 3 },
        { 256,  128, 73,  0, 1 | 64 },
        {  96,  128, 12,  0, 1 | 128 | 32 },
        {  64, 1024,  4,  0, 1 | 32 },
    };
    const size_t nc = sizeof cases / sizeof cases[0];

    for (size_t ci = 0; ci < nc; ci++) {
        uint32_t R = cases[ci].R, K = cases[ci].K, T = cases[ci].T;
        uint32_t os = R + cases[ci].os_extra, flags = cases[ci].flags;
        int out_bf = (flags & 32u) != 0u;

        int8_t   *wq   = xmalloc((size_t)R * K);
        float    *ws   = xmalloc(R * sizeof(float));
        float    *bias = xmalloc(R * sizeof(float));
        float    *F    = xmalloc((size_t)R * 2u * sizeof(float));
        uint16_t *abf  = xmalloc((size_t)T * K * sizeof(uint16_t));
        float    *init = xmalloc((size_t)T * os * sizeof(float));
        float    *ref  = xmalloc((size_t)T * os * sizeof(float));

        for (size_t i = 0; i < (size_t)R * K; i++) wq[i] = (int8_t)((int)(rnd32() % 255u) - 127);
        for (uint32_t i = 0; i < R; i++) { ws[i] = frand(0.05f); bias[i] = frand(0.5f); }
        memcpy(F, ws, R * sizeof(float));
        memcpy(F + R, bias, R * sizeof(float));
        for (size_t i = 0; i < (size_t)T * K; i++) abf[i] = f32_to_bf16(frand(2.0f));
        for (size_t i = 0; i < (size_t)T * os; i++) init[i] = frand(1.0f);

        memcpy(ref, init, (size_t)T * os * sizeof(float));
        uint32_t amode = flags_to_act(flags);
        for (uint32_t t = 0; t < T; t++) {
            for (uint32_t r = 0; r < R; r++) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; k++)
                    acc += (float)wq[(size_t)r * K + k] * bf16_to_f32(abf[(size_t)t * K + k]);
                float v = acc * ws[r];
                if (flags & 1u) v += bias[r];
                if (amode) v = ref_act(v, amode);
                if (!out_bf && (flags & 2u)) v += init[(size_t)t * os + r];
                ref[(size_t)t * os + r] = v;
            }
        }

        pk_mtl_buf bw, bf, ba, bof, bobf;
        pk_mtl_buf_alloc(c, &bw,   (size_t)R * K);
        pk_mtl_buf_alloc(c, &bf,   (size_t)R * 2u * sizeof(float));
        pk_mtl_buf_alloc(c, &ba,   (size_t)T * K * 2u);
        pk_mtl_buf_alloc(c, &bof,  (size_t)T * os * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf, (size_t)T * os * 2u);
        memcpy(bw.ptr, wq,  (size_t)R * K);
        memcpy(bf.ptr, F,   (size_t)R * 2u * sizeof(float));
        memcpy(ba.ptr, abf, (size_t)T * K * 2u);

        const struct { const char *name; void *pso; uint32_t sm, sn, tg; int t1_only; } variants[] = {
            { "gemm_128x64", c->pso.gemm_w8_bf16_128x64, 128, 64, 128, 0 },
            { "gemm_64x64",  c->pso.gemm_w8_bf16_64x64,   64, 64, 128, 0 },
            { "gemm_64x32",  c->pso.gemm_w8_bf16_64x32,   64, 32, 128, 0 },
            { "gemm_64x16",  c->pso.gemm_w8_bf16_64x16,   64, 16, 128, 0 },
            { "gemm_32x16",  c->pso.gemm_w8_bf16_32x16,   32, 16,  64, 0 },
            { "gemm_16x16",  c->pso.gemm_w8_bf16_16x16,   16, 16,  32, 0 },
            { "gemv_t1",     c->pso.gemv_w8_bf16_t1,       4,  1, 128, 1 },
        };

        for (size_t vi = 0; vi < sizeof variants / sizeof variants[0]; vi++) {
            if (variants[vi].t1_only && T != 1u) continue;
            memcpy(bof.ptr, init, (size_t)T * os * sizeof(float));
            for (size_t i = 0; i < (size_t)T * os; i++)
                ((uint16_t *)bobf.ptr)[i] = f32_to_bf16(init[i]);
            struct {
                uint32_t R, K, T, os, w_off, w_off_hi, ws_off, bias_off, flags;
            } args = { R, K, T, os, 0u, 0u, 0u, R, flags };
            const pk_mtl_buf *bufs[5] = { &bw, &bf, &ba, &bof, &bobf };
            uint32_t gx = (R + variants[vi].sm - 1u) / variants[vi].sm;
            uint32_t gy = variants[vi].t1_only ? 1u : (T + variants[vi].sn - 1u) / variants[vi].sn;
            if (pk_mtl_run_kernel(c, variants[vi].pso, bufs, NULL, 5, &args, sizeof args,
                                  gx, gy, 1, variants[vi].tg, 1, 1) != 0) {
                g_fail++; printf("FAIL %s[%zu]: launch failed\n", variants[vi].name, ci); continue;
            }
            char lbl[96];
            snprintf(lbl, sizeof lbl, "%s[%zu] %ux%ux%u f=%u", variants[vi].name, ci, R, K, T, flags);
            if (out_bf)
                check_bf16_close(lbl, (const uint16_t *)bobf.ptr, ref, (size_t)T * os, 5e-4f, 8e-3f);
            else
                check_close(lbl, (const float *)bof.ptr, ref, (size_t)T * os, 5e-4f, 5e-4f);
        }

        pk_mtl_buf_free(c, &bw); pk_mtl_buf_free(c, &bf); pk_mtl_buf_free(c, &ba);
        pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
        free(wq); free(ws); free(bias); free(F); free(abf); free(init); free(ref);
    }
}

/* ----------------------------------------------------- layernorm --- */

static void test_layernorm(pk_mtl_ctx *c) {
    const uint32_t Ds[] = { 64, 512, 1024, 1536, 2048, 3072 };
    const uint32_t T = 17;
    const float eps = 1e-5f;

    for (size_t di = 0; di < sizeof Ds / sizeof Ds[0]; di++) {
        uint32_t D = Ds[di];
        float *x   = xmalloc((size_t)T * D * sizeof(float));
        float *par = xmalloc((size_t)2u * D * sizeof(float));
        float *ref = xmalloc((size_t)T * D * sizeof(float));
        for (size_t i = 0; i < (size_t)T * D; i++) x[i] = frand(3.0f);
        for (uint32_t i = 0; i < 2u * D; i++) par[i] = frand(1.5f);

        pk_mtl_buf bx, bpar, bof, bobf;
        pk_mtl_buf_alloc(c, &bx,   (size_t)T * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bpar, (size_t)2u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bof,  (size_t)T * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf, (size_t)T * D * 2u);
        memcpy(bpar.ptr, par, (size_t)2u * D * sizeof(float));

        for (uint32_t rms = 0; rms <= 1u; rms++) {
            for (uint32_t t = 0; t < T; t++) {
                const float *xr = x + (size_t)t * D;
                float *rr = ref + (size_t)t * D;
                double mean = 0.0;
                if (!rms) {
                    for (uint32_t j = 0; j < D; j++) mean += xr[j];
                    mean /= (double)D;
                }
                double var = 0.0;
                for (uint32_t j = 0; j < D; j++) {
                    double d = xr[j] - mean;
                    var += d * d;
                }
                float inv = (float)(1.0 / sqrt(var / (double)D + eps));
                for (uint32_t j = 0; j < D; j++)
                    rr[j] = ((xr[j] - (float)mean) * inv) * par[j] + (rms ? 0.0f : par[D + j]);
            }

            for (uint32_t om = 0; om <= 2u; om++) {
                memcpy(bx.ptr, x, (size_t)T * D * sizeof(float));
                /* mode 0 tests in-place OutF == X */
                const pk_mtl_buf *outf = (om == 0u) ? &bx : &bof;
                struct { uint32_t T, D, w_off, b_off, mode; float eps; } args = {
                    T, D, 0u, D, om | (rms ? 4u : 0u), eps
                };
                const pk_mtl_buf *bufs[4] = { &bx, &bpar, outf, &bobf };
                if (pk_mtl_run_kernel(c, c->pso.layernorm, bufs, NULL, 4, &args, sizeof args,
                                      T, 1, 1, 256, 1, 1) != 0) {
                    g_fail++; printf("FAIL layernorm D=%u rms=%u om=%u\n", D, rms, om); continue;
                }
                char lbl[64];
                if (om == 0u || om == 2u) {
                    snprintf(lbl, sizeof lbl, "layernorm D=%u rms=%u om=%u f32", D, rms, om);
                    check_close(lbl, (const float *)outf->ptr, ref, (size_t)T * D, 2e-5f, 1e-4f);
                }
                if (om == 1u || om == 2u) {
                    snprintf(lbl, sizeof lbl, "layernorm D=%u rms=%u om=%u bf16", D, rms, om);
                    check_bf16_close(lbl, (const uint16_t *)bobf.ptr, ref, (size_t)T * D, 5e-4f, 8e-3f);
                }
            }
        }

        pk_mtl_buf_free(c, &bx); pk_mtl_buf_free(c, &bpar);
        pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
        free(x); free(par); free(ref);
    }
}

/* ----------------------------------------------------- conv3x3s2 --- */

static void test_conv3x3s2(pk_mtl_ctx *c) {
    const struct { uint32_t Ti, Fi, C, flags; } cases[] = {
        { 35, 80,  64, 2u },          /* conv0 + ReLU -> FP32 */
        { 18, 40,  64, 1u | 8u },     /* dw + linear -> BF16 */
        { 19, 33, 128, 1u | 4u },     /* dw + SiLU -> FP32 */
        { 17, 16, 128, 1u | 2u | 8u },/* dw + ReLU -> BF16 */
    };
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        uint32_t Ti = cases[ci].Ti, Fi = cases[ci].Fi, C = cases[ci].C, fl = cases[ci].flags;
        uint32_t To = (Ti + 1u) / 2u, Fo = (Fi + 1u) / 2u;
        uint32_t cin = (fl & 1u) ? C : 1u;
        float *in  = xmalloc((size_t)Ti * Fi * cin * sizeof(float));
        float *par = xmalloc((size_t)(C * 9u + C) * sizeof(float));
        float *ref = xmalloc((size_t)To * Fo * C * sizeof(float));
        for (size_t i = 0; i < (size_t)Ti * Fi * cin; i++) in[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)(C * 9u + C); i++) par[i] = frand(0.5f);

        for (uint32_t t = 0; t < To; t++) {
            for (uint32_t f = 0; f < Fo; f++) {
                for (uint32_t ch = 0; ch < C; ch++) {
                    float acc = 0.0f;
                    uint32_t lane = (fl & 1u) ? ch : 0u;
                    for (int di = 0; di < 3; di++) {
                        int ti = (int)(2u * t) + di - 1;
                        if (ti < 0 || ti >= (int)Ti) continue;
                        for (int dj = 0; dj < 3; dj++) {
                            int fi = (int)(2u * f) + dj - 1;
                            if (fi < 0 || fi >= (int)Fi) continue;
                            acc += par[ch * 9u + di * 3 + dj] * in[((size_t)ti * Fi + (size_t)fi) * cin + lane];
                        }
                    }
                    float v = acc + par[C * 9u + ch];
                    if (fl & 2u) v = v > 0.0f ? v : 0.0f;
                    else if (fl & 4u) v = v * pk_sigmoidf(v);
                    ref[((size_t)t * Fo + f) * C + ch] = v;
                }
            }
        }

        pk_mtl_buf bin, bpar, bof, bobf;
        pk_mtl_buf_alloc(c, &bin,  (size_t)Ti * Fi * cin * sizeof(float));
        pk_mtl_buf_alloc(c, &bpar, (size_t)(C * 9u + C) * sizeof(float));
        pk_mtl_buf_alloc(c, &bof,  (size_t)To * Fo * C * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf, (size_t)To * Fo * C * 2u);
        memcpy(bin.ptr,  in,  (size_t)Ti * Fi * cin * sizeof(float));
        memcpy(bpar.ptr, par, (size_t)(C * 9u + C) * sizeof(float));

        struct { uint32_t Ti, Fi, C, w_off, b_off, flags; } args = { Ti, Fi, C, 0u, C * 9u, fl };
        const pk_mtl_buf *bufs[4] = { &bin, &bpar, &bof, &bobf };
        if (pk_mtl_run_kernel(c, c->pso.conv3x3s2, bufs, NULL, 4, &args, sizeof args,
                              (C + 63u) / 64u, Fo, (To + 3u) / 4u, 64, 1, 1) != 0) {
            g_fail++; printf("FAIL conv3x3s2[%zu]: launch failed\n", ci);
        } else {
            char lbl[64];
            snprintf(lbl, sizeof lbl, "conv3x3s2[%zu] fl=%u", ci, fl);
            if (fl & 8u)
                check_bf16_close(lbl, (const uint16_t *)bobf.ptr, ref, (size_t)To * Fo * C, 5e-4f, 8e-3f);
            else
                check_close(lbl, (const float *)bof.ptr, ref, (size_t)To * Fo * C, 1e-5f, 1e-5f);
        }
        pk_mtl_buf_free(c, &bin); pk_mtl_buf_free(c, &bpar);
        pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
        free(in); free(par); free(ref);
    }
}

/* ----------------------------------------------------- conv_glu_dw --- */

static void test_conv_glu_dw(pk_mtl_ctx *c) {
    const uint32_t B = 3, T_stride = 48, D = 96;
    const uint32_t lens[4] = { 43, 19, 48, 0 };
    const uint32_t Ks[] = { 9, 17 };

    for (size_t ki = 0; ki < 2; ki++) {
        uint32_t K = Ks[ki], halfK = K / 2u;
        float *in  = xmalloc((size_t)B * T_stride * 2u * D * sizeof(float));
        float *par = xmalloc((size_t)(D * K + D) * sizeof(float));
        float *glu = xmalloc((size_t)T_stride * D * sizeof(float));
        float *ref = xmalloc((size_t)B * T_stride * D * sizeof(float));
        for (size_t i = 0; i < (size_t)B * T_stride * 2u * D; i++) in[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)(D * K + D); i++) par[i] = frand(0.5f);

        for (uint32_t bi = 0; bi < B; bi++) {
            uint32_t T = lens[bi];
            for (uint32_t t = 0; t < T; t++) {
                const float *row = in + (size_t)(bi * T_stride + t) * 2u * D;
                for (uint32_t ch = 0; ch < D; ch++)
                    glu[(size_t)t * D + ch] = row[ch] * pk_sigmoidf(row[D + ch]);
            }
            for (uint32_t t = 0; t < T; t++) {
                for (uint32_t ch = 0; ch < D; ch++) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < K; j++) {
                        int tf = (int)t + (int)j - (int)halfK;
                        if (tf >= 0 && tf < (int)T)
                            acc += par[ch * K + j] * glu[(size_t)tf * D + ch];
                    }
                    float v = acc + par[D * K + ch];
                    ref[(size_t)(bi * T_stride + t) * D + ch] = v * pk_sigmoidf(v);
                }
            }
        }

        pk_mtl_buf bin, bpar, bof, bobf, blens;
        pk_mtl_buf_alloc(c, &bin,   (size_t)B * T_stride * 2u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bpar,  (size_t)(D * K + D) * sizeof(float));
        pk_mtl_buf_alloc(c, &bof,   (size_t)B * T_stride * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf,  (size_t)B * T_stride * D * 2u);
        pk_mtl_buf_alloc(c, &blens, 4u * sizeof(uint32_t));
        memcpy(bin.ptr,   in,   (size_t)B * T_stride * 2u * D * sizeof(float));
        memcpy(bpar.ptr,  par,  (size_t)(D * K + D) * sizeof(float));
        memcpy(blens.ptr, lens, 4u * sizeof(uint32_t));

        for (uint32_t mode = 0; mode <= 1u; mode++) {
            struct { uint32_t T_stride, D, K, dw_off, dwb_off, mode; } args = {
                T_stride, D, K, 0u, D * K, mode
            };
            const pk_mtl_buf *bufs[5] = { &bin, &bpar, &bof, &bobf, &blens };
            if (pk_mtl_run_kernel(c, c->pso.conv_glu_dw, bufs, NULL, 5, &args, sizeof args,
                                  D / 32u, (T_stride + 15u) / 16u, B, 256, 1, 1) != 0) {
                g_fail++; printf("FAIL conv_glu_dw K=%u mode=%u\n", K, mode); continue;
            }
            char lbl[64];
            snprintf(lbl, sizeof lbl, "conv_glu_dw K=%u mode=%u", K, mode);
            if (mode == 0u)
                check_close(lbl, (const float *)bof.ptr, ref, (size_t)B * T_stride * D, 1e-5f, 1e-5f);
            else
                check_bf16_close(lbl, (const uint16_t *)bobf.ptr, ref, (size_t)B * T_stride * D, 5e-4f, 8e-3f);
        }

        pk_mtl_buf_free(c, &bin); pk_mtl_buf_free(c, &bpar);
        pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf); pk_mtl_buf_free(c, &blens);
        free(in); free(par); free(glu); free(ref);
    }
}

/* ------------------------------------------- diar_ops & cohere_swiglu --- */

static void test_diar_and_swiglu(pk_mtl_ctx *c) {
    /* diar_ops mode 0 (3-frame concat -> bf16) & mode 1 (sigmoid + strip) */
    const uint32_t T = 23, P = 64, S = 4, S16 = 16;
    float *in  = xmalloc((size_t)T * P * sizeof(float));
    float *ref = xmalloc((size_t)T * 3u * P * sizeof(float));
    for (size_t i = 0; i < (size_t)T * P; i++) in[i] = frand(3.0f);
    for (uint32_t t = 0; t < T; t++)
        for (int k = 0; k < 3; k++) {
            int s = (int)t + k - 1;
            for (uint32_t p = 0; p < P; p++)
                ref[(size_t)t * 3u * P + (size_t)k * P + p] = (s >= 0 && s < (int)T) ? in[(size_t)s * P + p] : 0.0f;
        }
    pk_mtl_buf bin, bof, bobf;
    pk_mtl_buf_alloc(c, &bin,  (size_t)T * P * sizeof(float));
    pk_mtl_buf_alloc(c, &bof,  (size_t)T * 3u * P * sizeof(float));
    pk_mtl_buf_alloc(c, &bobf, (size_t)T * 3u * P * 2u);
    memcpy(bin.ptr, in, (size_t)T * P * sizeof(float));
    {
        struct { uint32_t A, B, C, mode; } args = { T, P, 0u, 0u };
        const pk_mtl_buf *bufs[3] = { &bin, &bof, &bobf };
        pk_mtl_run_kernel(c, c->pso.diar_ops, bufs, NULL, 3, &args, sizeof args,
                          (T * 3u * P + 255u) / 256u, 1, 1, 256, 1, 1);
        check_bf16_close("diar_ops mode=0", (const uint16_t *)bobf.ptr, ref, (size_t)T * 3u * P, 5e-4f, 8e-3f);
    }
    {
        float *logits = xmalloc((size_t)T * S16 * sizeof(float));
        float *prob_r = xmalloc((size_t)T * S * sizeof(float));
        for (size_t i = 0; i < (size_t)T * S16; i++) logits[i] = frand(4.0f);
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t s = 0; s < S; s++)
                prob_r[(size_t)t * S + s] = pk_sigmoidf(logits[(size_t)t * S16 + s]);
        memcpy(bin.ptr, logits, (size_t)T * S16 * sizeof(float));
        struct { uint32_t A, B, C, mode; } args = { T, S, S16, 1u };
        const pk_mtl_buf *bufs[3] = { &bin, &bof, &bobf };
        pk_mtl_run_kernel(c, c->pso.diar_ops, bufs, NULL, 3, &args, sizeof args,
                          (T * S + 255u) / 256u, 1, 1, 256, 1, 1);
        check_close("diar_ops mode=1", (const float *)bof.ptr, prob_r, (size_t)T * S, 1e-6f, 1e-6f);
        free(logits); free(prob_r);
    }
    pk_mtl_buf_free(c, &bin); pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
    free(in); free(ref);

    /* cohere_swiglu */
    const uint32_t N = 512;
    float *g = xmalloc((size_t)T * N * sizeof(float));
    float *u = xmalloc((size_t)T * N * sizeof(float));
    float *r = xmalloc((size_t)T * N * sizeof(float));
    for (size_t i = 0; i < (size_t)T * N; i++) {
        g[i] = frand(4.0f); u[i] = frand(2.0f);
        r[i] = (g[i] * pk_sigmoidf(g[i])) * u[i];
    }
    pk_mtl_buf bg, bu;
    pk_mtl_buf_alloc(c, &bg,   (size_t)T * N * sizeof(float));
    pk_mtl_buf_alloc(c, &bu,   (size_t)T * N * sizeof(float));
    pk_mtl_buf_alloc(c, &bof,  (size_t)T * N * sizeof(float));
    pk_mtl_buf_alloc(c, &bobf, (size_t)T * N * 2u);
    memcpy(bg.ptr, g, (size_t)T * N * sizeof(float));
    memcpy(bu.ptr, u, (size_t)T * N * sizeof(float));
    for (uint32_t mode = 0; mode <= 1u; mode++) {
        struct { uint32_t T, N, mode; } args = { T, N, mode };
        const pk_mtl_buf *bufs[4] = { &bg, &bu, &bof, &bobf };
        pk_mtl_run_kernel(c, c->pso.cohere_swiglu, bufs, NULL, 4, &args, sizeof args,
                          (T * N + 255u) / 256u, 1, 1, 256, 1, 1);
        if (mode == 0u) check_close("cohere_swiglu f32", (const float *)bof.ptr, r, (size_t)T * N, 1e-5f, 1e-5f);
        else            check_bf16_close("cohere_swiglu bf16", (const uint16_t *)bobf.ptr, r, (size_t)T * N, 5e-4f, 8e-3f);
    }
    pk_mtl_buf_free(c, &bg); pk_mtl_buf_free(c, &bu); pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
    free(g); free(u); free(r);
}

/* ----------------------------------------- rope_qk & cohere_qknorm_rope --- */

static void test_rope_and_qknorm(pk_mtl_ctx *c) {
    const uint32_t B = 2, T_stride = 24, H = 4, dk = 96, D = H * dk, h2 = dk / 2u;
    const uint32_t lens[4] = { 21, 17, 0, 0 };
    const float eps = 1e-5f;

    float *qkv  = xmalloc((size_t)B * T_stride * 3u * D * sizeof(float));
    float *ref  = xmalloc((size_t)B * T_stride * 3u * D * sizeof(float));
    float *par  = xmalloc((size_t)2u * dk * sizeof(float));
    float *cosr = xmalloc((size_t)T_stride * h2 * sizeof(float));
    float *sinr = xmalloc((size_t)T_stride * h2 * sizeof(float));
    for (size_t i = 0; i < (size_t)B * T_stride * 3u * D; i++) qkv[i] = frand(2.0f);
    for (size_t i = 0; i < (size_t)2u * dk; i++) par[i] = frand(1.5f);
    for (uint32_t t = 0; t < T_stride; t++)
        for (uint32_t i = 0; i < h2; i++)
            pk_sincosf((float)t * powf(10000.0f, -2.0f * (float)i / (float)dk),
                       &sinr[(size_t)t * h2 + i], &cosr[(size_t)t * h2 + i]);

    /* 1. cohere_qknorm_rope (batched, stride 3*D) */
    memcpy(ref, qkv, (size_t)B * T_stride * 3u * D * sizeof(float));
    for (uint32_t bi = 0; bi < B; bi++) {
        for (uint32_t t = 0; t < lens[bi]; t++) {
            for (int is_k = 0; is_k < 2; is_k++) {
                const float *nw = par + (size_t)is_k * dk;
                for (uint32_t h = 0; h < H; h++) {
                    float *v = ref + (size_t)(bi * T_stride + t) * 3u * D + (size_t)is_k * D + h * dk;
                    double ss = 0.0;
                    for (uint32_t d = 0; d < dk; d++) ss += (double)v[d] * v[d];
                    float inv = (float)(1.0 / sqrt(ss / (double)dk + eps));
                    for (uint32_t i = 0; i < h2; i++) {
                        float a = (v[i] * inv) * nw[i];
                        float b = (v[i + h2] * inv) * nw[i + h2];
                        float co = cosr[(size_t)t * h2 + i], si = sinr[(size_t)t * h2 + i];
                        v[i]      = a * co - b * si;
                        v[i + h2] = b * co + a * si;
                    }
                }
            }
        }
    }

    pk_mtl_buf bqkv, bpar, bcos, bsin, blens;
    pk_mtl_buf_alloc(c, &bqkv,  (size_t)B * T_stride * 3u * D * sizeof(float));
    pk_mtl_buf_alloc(c, &bpar,  (size_t)2u * dk * sizeof(float));
    pk_mtl_buf_alloc(c, &bcos,  (size_t)T_stride * h2 * sizeof(float));
    pk_mtl_buf_alloc(c, &bsin,  (size_t)T_stride * h2 * sizeof(float));
    pk_mtl_buf_alloc(c, &blens, 4u * sizeof(uint32_t));
    memcpy(bqkv.ptr,  qkv,  (size_t)B * T_stride * 3u * D * sizeof(float));
    memcpy(bpar.ptr,  par,  (size_t)2u * dk * sizeof(float));
    memcpy(bcos.ptr,  cosr, (size_t)T_stride * h2 * sizeof(float));
    memcpy(bsin.ptr,  sinr, (size_t)T_stride * h2 * sizeof(float));
    memcpy(blens.ptr, lens, 4u * sizeof(uint32_t));

    {
        struct { uint32_t T_stride, S_in, H, dk, qn_off, kn_off; float eps; } args = {
            T_stride, 3u * D, H, dk, 0u, dk, eps
        };
        const pk_mtl_buf *bufs[6] = { &bqkv, &bqkv, &bpar, &bcos, &bsin, &blens };
        size_t offs[6] = { 0u, (size_t)D * sizeof(float), 0u, 0u, 0u, 0u };
        pk_mtl_run_kernel(c, c->pso.cohere_qknorm_rope, bufs, offs, 6, &args, sizeof args,
                          2u * H, T_stride, B, 128, 1, 1);
        check_close("cohere_qknorm_rope", (const float *)bqkv.ptr, ref,
                    (size_t)B * T_stride * 3u * D, 2e-5f, 1e-4f);
    }

    /* 2. rope_qk (single chunk, stride 3*D, dk=64) */
    {
        const uint32_t T = 21, rdk = 64, rD = H * rdk, rh2 = rdk / 2u;
        memcpy(ref, qkv, (size_t)T * 3u * rD * sizeof(float));
        memcpy(bqkv.ptr, qkv, (size_t)T * 3u * rD * sizeof(float));
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t i = 0; i < rh2; i++)
                pk_sincosf((float)t * powf(10000.0f, -2.0f * (float)i / (float)rdk),
                           &sinr[(size_t)t * rh2 + i], &cosr[(size_t)t * rh2 + i]);
        memcpy(bcos.ptr, cosr, (size_t)T * rh2 * sizeof(float));
        memcpy(bsin.ptr, sinr, (size_t)T * rh2 * sizeof(float));
        for (uint32_t t = 0; t < T; t++) {
            for (int is_k = 0; is_k < 2; is_k++) {
                for (uint32_t h = 0; h < H; h++) {
                    float *v = ref + (size_t)t * 3u * rD + (size_t)is_k * rD + h * rdk;
                    for (uint32_t i = 0; i < rh2; i++) {
                        float a = v[i], b = v[i + rh2];
                        float co = cosr[(size_t)t * rh2 + i], si = sinr[(size_t)t * rh2 + i];
                        v[i]       = a * co - b * si;
                        v[i + rh2] = b * co + a * si;
                    }
                }
            }
        }
        struct { uint32_t T, S_in, H, dk; } args = { T, 3u * rD, H, rdk };
        const pk_mtl_buf *bufs[4] = { &bqkv, &bqkv, &bcos, &bsin };
        size_t offs[4] = { 0u, (size_t)rD * sizeof(float), 0u, 0u };
        pk_mtl_run_kernel(c, c->pso.rope_qk, bufs, offs, 4, &args, sizeof args,
                          H, (T + 7u) / 8u, 1, 128, 1, 1);
        check_close("rope_qk", (const float *)bqkv.ptr, ref, (size_t)T * 3u * rD, 1e-5f, 1e-5f);
    }

    pk_mtl_buf_free(c, &bqkv); pk_mtl_buf_free(c, &bpar);
    pk_mtl_buf_free(c, &bcos); pk_mtl_buf_free(c, &bsin); pk_mtl_buf_free(c, &blens);
    free(qkv); free(ref); free(par); free(cosr); free(sinr);
}

/* ------------------------------------------- rel_attn / rope_attn / cohere_attn --- */

static void test_attention(pk_mtl_ctx *c) {
    /* 1. rel_attn (B=2, dk=64 and dk=128) */
    const uint32_t rel_dks[] = { 64, 128 };
    for (size_t di = 0; di < 2; di++) {
        const uint32_t B = 2, T_stride = 48, H = 2, dk = rel_dks[di], D = H * dk;
        const uint32_t Rpos = 2u * T_stride - 1u;
        const uint32_t lens[4] = { 41, 27, 0, 0 };
        const float scale = 1.0f / sqrtf((float)dk);

        float *qkv = xmalloc((size_t)B * T_stride * 3u * D * sizeof(float));
        float *P   = xmalloc((size_t)Rpos * D * sizeof(float));
        float *par = xmalloc((size_t)2u * D * sizeof(float));
        float *ref = xmalloc((size_t)B * T_stride * D * sizeof(float));
        float *sc  = xmalloc(T_stride * sizeof(float));
        for (size_t i = 0; i < (size_t)B * T_stride * 3u * D; i++) qkv[i] = frand(1.0f);
        for (size_t i = 0; i < (size_t)Rpos * D; i++) P[i] = frand(0.5f);
        for (size_t i = 0; i < (size_t)2u * D; i++) par[i] = frand(0.5f);

        for (uint32_t bi = 0; bi < B; bi++) {
            uint32_t T = lens[bi];
            for (uint32_t h = 0; h < H; h++) {
                uint32_t ho = h * dk;
                for (uint32_t i = 0; i < T; i++) {
                    const float *qi = qkv + (size_t)(bi * T_stride + i) * 3u * D + ho;
                    float mx = -1e30f;
                    for (uint32_t j = 0; j < T; j++) {
                        const float *kj = qkv + (size_t)(bi * T_stride + j) * 3u * D + D + ho;
                        uint32_t pr = (uint32_t)((int)T_stride - 1 - (int)i + (int)j);
                        const float *pj = P + (size_t)pr * D + ho;
                        float s = 0.0f;
                        for (uint32_t d = 0; d < dk; d++)
                            s += (qi[d] + par[ho + d]) * kj[d] + (qi[d] + par[D + ho + d]) * pj[d];
                        s *= scale;
                        sc[j] = s;
                        if (s > mx) mx = s;
                    }
                    float sum = 0.0f;
                    for (uint32_t j = 0; j < T; j++) { sc[j] = pk_expf(sc[j] - mx); sum += sc[j]; }
                    float inv = 1.0f / sum;
                    float *out = ref + (size_t)(bi * T_stride + i) * D + ho;
                    for (uint32_t d = 0; d < dk; d++) {
                        float acc = 0.0f;
                        for (uint32_t j = 0; j < T; j++)
                            acc += sc[j] * qkv[(size_t)(bi * T_stride + j) * 3u * D + 2u * D + ho + d];
                        out[d] = acc * inv;
                    }
                }
            }
        }

        pk_mtl_buf bqkv, bp, bpar, bof, bobf, blens;
        pk_mtl_buf_alloc(c, &bqkv,  (size_t)B * T_stride * 3u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bp,    (size_t)Rpos * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bpar,  (size_t)2u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bof,   (size_t)B * T_stride * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf,  (size_t)B * T_stride * D * 2u);
        pk_mtl_buf_alloc(c, &blens, 4u * sizeof(uint32_t));
        memcpy(bqkv.ptr,  qkv,  (size_t)B * T_stride * 3u * D * sizeof(float));
        memcpy(bp.ptr,    P,    (size_t)Rpos * D * sizeof(float));
        memcpy(bpar.ptr,  par,  (size_t)2u * D * sizeof(float));
        memcpy(blens.ptr, lens, 4u * sizeof(uint32_t));

        for (uint32_t out_bf = 0; out_bf <= 1u; out_bf++) {
            struct { uint32_t T_stride, D, S_in, H, dk, bu_off, bv_off; float scale; uint32_t out_bf; } args = {
                T_stride, D, 3u * D, H, dk, 0u, D, scale, out_bf
            };
            const pk_mtl_buf *bufs[8] = { &bqkv, &bqkv, &bqkv, &bp, &bpar, &bof, &bobf, &blens };
            size_t offs[8] = { 0u, (size_t)D * 4u, (size_t)(2u * D) * 4u, 0u, 0u, 0u, 0u, 0u };
            pk_mtl_run_kernel(c, c->pso.rel_attn, bufs, offs, 8, &args, sizeof args,
                              H, (T_stride + 31u) / 32u, B, 128, 1, 1);
            char lbl[64];
            snprintf(lbl, sizeof lbl, "rel_attn dk=%u bf=%u", dk, out_bf);
            if (!out_bf) check_close(lbl, (const float *)bof.ptr, ref, (size_t)B * T_stride * D, 2e-5f, 1e-4f);
            else         check_bf16_close(lbl, (const uint16_t *)bobf.ptr, ref, (size_t)B * T_stride * D, 5e-4f, 8e-3f);
        }

        pk_mtl_buf_free(c, &bqkv); pk_mtl_buf_free(c, &bp); pk_mtl_buf_free(c, &bpar);
        pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf); pk_mtl_buf_free(c, &blens);
        free(qkv); free(P); free(par); free(ref); free(sc);
    }

    /* 2. rope_attn (dk=64 and dk=128) & 3. cohere_attn (dk=96 and dk=160, B=2) */
    const uint32_t dks[] = { 64, 96, 128, 160 };
    for (size_t di = 0; di < 4; di++) {
        const uint32_t B = 2, T_stride = 48, H = 2, dk = dks[di], D = H * dk;
        const uint32_t lens[4] = { 41, 29, 0, 0 };
        const float scale = 1.0f / sqrtf((float)dk);

        float *qkv = xmalloc((size_t)B * T_stride * 3u * D * sizeof(float));
        float *ref = xmalloc((size_t)B * T_stride * D * sizeof(float));
        float *sc  = xmalloc(T_stride * sizeof(float));
        for (size_t i = 0; i < (size_t)B * T_stride * 3u * D; i++) qkv[i] = frand(1.0f);

        for (uint32_t bi = 0; bi < B; bi++) {
            uint32_t T = lens[bi];
            for (uint32_t h = 0; h < H; h++) {
                uint32_t ho = h * dk;
                for (uint32_t i = 0; i < T; i++) {
                    const float *qi = qkv + (size_t)(bi * T_stride + i) * 3u * D + ho;
                    float mx = -1e30f;
                    for (uint32_t j = 0; j < T; j++) {
                        const float *kj = qkv + (size_t)(bi * T_stride + j) * 3u * D + D + ho;
                        float s = 0.0f;
                        for (uint32_t d = 0; d < dk; d++) s += qi[d] * kj[d];
                        s *= scale;
                        sc[j] = s;
                        if (s > mx) mx = s;
                    }
                    float sum = 0.0f;
                    for (uint32_t j = 0; j < T; j++) { sc[j] = pk_expf(sc[j] - mx); sum += sc[j]; }
                    float inv = 1.0f / sum;
                    float *out = ref + (size_t)(bi * T_stride + i) * D + ho;
                    for (uint32_t d = 0; d < dk; d++) {
                        float acc = 0.0f;
                        for (uint32_t j = 0; j < T; j++)
                            acc += sc[j] * qkv[(size_t)(bi * T_stride + j) * 3u * D + 2u * D + ho + d];
                        out[d] = acc * inv;
                    }
                }
            }
        }

        pk_mtl_buf bqkv, bof, bobf, blens;
        pk_mtl_buf_alloc(c, &bqkv,  (size_t)B * T_stride * 3u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bof,   (size_t)B * T_stride * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf,  (size_t)B * T_stride * D * 2u);
        pk_mtl_buf_alloc(c, &blens, 4u * sizeof(uint32_t));
        memcpy(bqkv.ptr,  qkv,  (size_t)B * T_stride * 3u * D * sizeof(float));
        memcpy(blens.ptr, lens, 4u * sizeof(uint32_t));

        if (dk <= 128u) {
            /* rope_attn on chunk 0 (T = lens[0]) */
            struct { uint32_t T, D, S_in, H, dk; float scale; uint32_t out_bf; } args = {
                lens[0], D, 3u * D, H, dk, scale, 0u
            };
            const pk_mtl_buf *bufs[5] = { &bqkv, &bqkv, &bqkv, &bof, &bobf };
            size_t offs[5] = { 0u, (size_t)D * 4u, (size_t)(2u * D) * 4u, 0u, 0u };
            pk_mtl_run_kernel(c, c->pso.rope_attn, bufs, offs, 5, &args, sizeof args,
                              H, (lens[0] + 15u) / 16u, 1, 128, 1, 1);
            char lbl[64];
            snprintf(lbl, sizeof lbl, "rope_attn dk=%u", dk);
            check_close(lbl, (const float *)bof.ptr, ref, (size_t)lens[0] * D, 2e-5f, 1e-4f);
        }

        /* cohere_attn on full batch B=2 */
        for (uint32_t out_bf = 0; out_bf <= 1u; out_bf++) {
            struct { uint32_t T_stride, D, S_in, H, dk; float scale; uint32_t out_bf; } args = {
                T_stride, D, 3u * D, H, dk, scale, out_bf
            };
            const pk_mtl_buf *bufs[6] = { &bqkv, &bqkv, &bqkv, &bof, &bobf, &blens };
            size_t offs[6] = { 0u, (size_t)D * 4u, (size_t)(2u * D) * 4u, 0u, 0u, 0u };
            pk_mtl_run_kernel(c, c->pso.cohere_attn, bufs, offs, 6, &args, sizeof args,
                              H, (T_stride + 15u) / 16u, B, 128, 1, 1);
            char lbl[64];
            snprintf(lbl, sizeof lbl, "cohere_attn dk=%u bf=%u", dk, out_bf);
            if (!out_bf) check_close(lbl, (const float *)bof.ptr, ref, (size_t)B * T_stride * D, 2e-5f, 1e-4f);
            else         check_bf16_close(lbl, (const uint16_t *)bobf.ptr, ref, (size_t)B * T_stride * D, 5e-4f, 8e-3f);
        }

        pk_mtl_buf_free(c, &bqkv); pk_mtl_buf_free(c, &bof);
        pk_mtl_buf_free(c, &bobf); pk_mtl_buf_free(c, &blens);
        free(qkv); free(ref); free(sc);
    }
}

/* ------------------------------------------- Cohere decoder kernels --- */

static void test_cohere_dec(pk_mtl_ctx *c) {
    /* 1. co_dec_embed (Q8 + F32) */
    {
        const uint32_t V = 64, H = 128, n_run = 4;
        const uint32_t toks[4] = { 0, 17, 63, 5 };
        int8_t *w    = xmalloc((size_t)V * H);
        float  *ws   = xmalloc(V * sizeof(float));
        float  *embf = xmalloc((size_t)V * H * sizeof(float));
        float  *refq = xmalloc((size_t)n_run * H * sizeof(float));
        float  *reff = xmalloc((size_t)n_run * H * sizeof(float));
        for (size_t i = 0; i < (size_t)V * H; i++) { w[i] = (int8_t)((int)(rnd32() % 255u) - 127); embf[i] = frand(2.0f); }
        for (uint32_t i = 0; i < V; i++) ws[i] = frand(0.05f);
        for (uint32_t t = 0; t < n_run; t++)
            for (uint32_t j = 0; j < H; j++) {
                refq[(size_t)t * H + j] = (float)w[(size_t)toks[t] * H + j] * ws[toks[t]];
                reff[(size_t)t * H + j] = embf[(size_t)toks[t] * H + j];
            }
        pk_mtl_buf bw, bf, btok, bh;
        pk_mtl_buf_alloc(c, &bw,   (size_t)V * H);
        pk_mtl_buf_alloc(c, &bf,   (size_t)(V + V * H) * sizeof(float));
        pk_mtl_buf_alloc(c, &btok, n_run * sizeof(uint32_t));
        pk_mtl_buf_alloc(c, &bh,   (size_t)n_run * H * sizeof(float));
        memcpy(bw.ptr, w, (size_t)V * H);
        memcpy(bf.ptr, ws, V * sizeof(float));
        memcpy((float *)bf.ptr + V, embf, (size_t)V * H * sizeof(float));
        memcpy(btok.ptr, toks, n_run * sizeof(uint32_t));
        const pk_mtl_buf *bufs[4] = { &bw, &bf, &btok, &bh };
        struct { uint32_t n_run, H, w_lo, w_hi, ws_off, is_f32; } a0 = { n_run, H, 0u, 0u, 0u, 0u };
        pk_mtl_run_kernel(c, c->pso.co_dec_embed, bufs, NULL, 4, &a0, sizeof a0, n_run, 1, 1, 256, 1, 1);
        check_close("co_dec_embed q8", (const float *)bh.ptr, refq, (size_t)n_run * H, 1e-6f, 1e-6f);
        struct { uint32_t n_run, H, w_lo, w_hi, ws_off, is_f32; } a1 = { n_run, H, 0u, 0u, V, 1u };
        pk_mtl_run_kernel(c, c->pso.co_dec_embed, bufs, NULL, 4, &a1, sizeof a1, n_run, 1, 1, 256, 1, 1);
        check_close("co_dec_embed f32", (const float *)bh.ptr, reff, (size_t)n_run * H, 1e-6f, 1e-6f);
        pk_mtl_buf_free(c, &bw); pk_mtl_buf_free(c, &bf); pk_mtl_buf_free(c, &btok); pk_mtl_buf_free(c, &bh);
        free(w); free(ws); free(embf); free(refq); free(reff);
    }

    /* 2. co_dec_swiglu (packed GU[T][2*P] -> bf16 & f32) */
    {
        const uint32_t T = 5, P = 128;
        float *gu  = xmalloc((size_t)T * 2u * P * sizeof(float));
        float *ref = xmalloc((size_t)T * P * sizeof(float));
        for (size_t i = 0; i < (size_t)T * 2u * P; i++) gu[i] = frand(3.0f);
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t j = 0; j < P; j++) {
                float g = gu[(size_t)t * 2u * P + j], u = gu[(size_t)t * 2u * P + P + j];
                ref[(size_t)t * P + j] = (g * pk_sigmoidf(g)) * u;
            }
        pk_mtl_buf bgu, bof, bobf;
        pk_mtl_buf_alloc(c, &bgu,  (size_t)T * 2u * P * sizeof(float));
        pk_mtl_buf_alloc(c, &bof,  (size_t)T * P * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf, (size_t)T * P * 2u);
        memcpy(bgu.ptr, gu, (size_t)T * 2u * P * sizeof(float));
        const pk_mtl_buf *bufs[3] = { &bgu, &bof, &bobf };
        struct { uint32_t T, P, mode; } a0 = { T, P, 0u }, a1 = { T, P, 1u };
        pk_mtl_run_kernel(c, c->pso.co_dec_swiglu, bufs, NULL, 3, &a0, sizeof a0, (T * P + 255u) / 256u, 1, 1, 256, 1, 1);
        check_close("co_dec_swiglu f32", (const float *)bof.ptr, ref, (size_t)T * P, 1e-5f, 1e-5f);
        pk_mtl_run_kernel(c, c->pso.co_dec_swiglu, bufs, NULL, 3, &a1, sizeof a1, (T * P + 255u) / 256u, 1, 1, 256, 1, 1);
        check_bf16_close("co_dec_swiglu bf16", (const uint16_t *)bobf.ptr, ref, (size_t)T * P, 5e-4f, 8e-3f);
        pk_mtl_buf_free(c, &bgu); pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
        free(gu); free(ref);
    }

    /* 3. co_dec_self_kv + co_dec_self_attn (prompt prefill of 5 tokens, GQA QH=4, KH=2, HD=128) */
    {
        const uint32_t n_slots = 2, DL = 2, layer = 1, QH = 4, KH = 2, HD = 128, h2 = 64, MT = 16;
        const uint32_t Q = QH * HD, KV = KH * HD, S_in = Q + 2u * KV, n_run = 5;
        const uint32_t slots[5] = { 1, 1, 1, 1, 1 };
        const uint32_t pos[5]   = { 0, 1, 2, 3, 4 };
        const float eps = 1e-5f, scale = 1.0f / sqrtf((float)HD);

        float *qkv  = xmalloc((size_t)n_run * S_in * sizeof(float));
        float *par  = xmalloc((size_t)2u * HD * sizeof(float));
        float *cosT = xmalloc((size_t)MT * h2 * sizeof(float));
        float *sinT = xmalloc((size_t)MT * h2 * sizeof(float));
        float *refQ = xmalloc((size_t)n_run * Q * sizeof(float));
        float *refK = xmalloc((size_t)n_run * KV * sizeof(float));
        float *refV = xmalloc((size_t)n_run * KV * sizeof(float));
        float *refO = xmalloc((size_t)n_run * Q * sizeof(float));
        for (size_t i = 0; i < (size_t)n_run * S_in; i++) qkv[i] = frand(1.5f);
        for (uint32_t i = 0; i < 2u * HD; i++) par[i] = frand(1.2f);
        for (uint32_t p = 0; p < MT; p++)
            for (uint32_t i = 0; i < h2; i++)
                pk_sincosf((float)p * powf(10000.0f, -2.0f * (float)i / (float)HD),
                           &sinT[(size_t)p * h2 + i], &cosT[(size_t)p * h2 + i]);

        for (uint32_t t = 0; t < n_run; t++) {
            for (uint32_t h = 0; h < QH; h++) {
                const float *src = qkv + (size_t)t * S_in + h * HD;
                float *dst = refQ + (size_t)t * Q + h * HD;
                double ss = 0.0;
                for (uint32_t d = 0; d < HD; d++) ss += (double)src[d] * src[d];
                float inv = (float)(1.0 / sqrt(ss / (double)HD + eps));
                for (uint32_t i = 0; i < h2; i++) {
                    float a = (src[i] * inv) * par[i], b = (src[i + h2] * inv) * par[i + h2];
                    float co = cosT[pos[t] * h2 + i], si = sinT[pos[t] * h2 + i];
                    dst[i] = a * co - b * si; dst[i + h2] = b * co + a * si;
                }
            }
            for (uint32_t h = 0; h < KH; h++) {
                const float *src = qkv + (size_t)t * S_in + Q + h * HD;
                float *dst = refK + (size_t)t * KV + h * HD;
                double ss = 0.0;
                for (uint32_t d = 0; d < HD; d++) ss += (double)src[d] * src[d];
                float inv = (float)(1.0 / sqrt(ss / (double)HD + eps));
                for (uint32_t i = 0; i < h2; i++) {
                    float a = (src[i] * inv) * par[HD + i], b = (src[i + h2] * inv) * par[HD + i + h2];
                    float co = cosT[pos[t] * h2 + i], si = sinT[pos[t] * h2 + i];
                    dst[i] = a * co - b * si; dst[i + h2] = b * co + a * si;
                }
                memcpy(refV + (size_t)t * KV + h * HD, qkv + (size_t)t * S_in + Q + KV + h * HD, HD * sizeof(float));
            }
        }
        for (uint32_t t = 0; t < n_run; t++) {
            uint32_t n_kv = pos[t] + 1u;
            for (uint32_t qh = 0; qh < QH; qh++) {
                uint32_t kh = qh / (QH / KH);
                const float *qv = refQ + (size_t)t * Q + qh * HD;
                float sc[16], mx = -1e30f;
                for (uint32_t j = 0; j < n_kv; j++) {
                    const float *kv = refK + (size_t)j * KV + kh * HD;
                    float s = 0.0f;
                    for (uint32_t d = 0; d < HD; d++) s += qv[d] * kv[d];
                    s *= scale; sc[j] = s; if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (uint32_t j = 0; j < n_kv; j++) { sc[j] = pk_expf(sc[j] - mx); sum += sc[j]; }
                float inv = 1.0f / sum;
                float *ov = refO + (size_t)t * Q + qh * HD;
                for (uint32_t d = 0; d < HD; d++) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < n_kv; j++) acc += sc[j] * refV[(size_t)j * KV + kh * HD + d];
                    ov[d] = acc * inv;
                }
            }
        }

        pk_mtl_buf bqkv, bq, bsk, bsv, bpar, bcos, bsin, bsl, bpos, bof, bobf;
        size_t sk_sz = (size_t)n_slots * DL * KH * MT * HD * sizeof(float);
        pk_mtl_buf_alloc(c, &bqkv, (size_t)n_run * S_in * sizeof(float));
        pk_mtl_buf_alloc(c, &bq,   (size_t)n_run * Q * sizeof(float));
        pk_mtl_buf_alloc(c, &bsk,  sk_sz); pk_mtl_buf_alloc(c, &bsv, sk_sz);
        pk_mtl_buf_alloc(c, &bpar, (size_t)2u * HD * sizeof(float));
        pk_mtl_buf_alloc(c, &bcos, (size_t)MT * h2 * sizeof(float));
        pk_mtl_buf_alloc(c, &bsin, (size_t)MT * h2 * sizeof(float));
        pk_mtl_buf_alloc(c, &bsl,  n_run * sizeof(uint32_t));
        pk_mtl_buf_alloc(c, &bpos, n_run * sizeof(uint32_t));
        pk_mtl_buf_alloc(c, &bof,  (size_t)n_run * Q * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf, (size_t)n_run * Q * 2u);
        memcpy(bqkv.ptr, qkv, (size_t)n_run * S_in * sizeof(float));
        memcpy(bpar.ptr, par, (size_t)2u * HD * sizeof(float));
        memcpy(bcos.ptr, cosT, (size_t)MT * h2 * sizeof(float));
        memcpy(bsin.ptr, sinT, (size_t)MT * h2 * sizeof(float));
        memcpy(bsl.ptr,  slots, n_run * sizeof(uint32_t));
        memcpy(bpos.ptr, pos,   n_run * sizeof(uint32_t));

        struct { uint32_t layer, DL, QH, KH, HD, MT, qn_off, kn_off; float eps; } ka = {
            layer, DL, QH, KH, HD, MT, 0u, HD, eps
        };
        const pk_mtl_buf *kbufs[9] = { &bqkv, &bq, &bsk, &bsv, &bpar, &bcos, &bsin, &bsl, &bpos };
        pk_mtl_run_kernel(c, c->pso.co_dec_self_kv, kbufs, NULL, 9, &ka, sizeof ka, QH + KH, n_run, 1, 128, 1, 1);
        check_close("co_dec_self_kv Q", (const float *)bq.ptr, refQ, (size_t)n_run * Q, 2e-5f, 1e-4f);

        struct { uint32_t layer, DL, QH, KH, MT; float scale; uint32_t out_bf; } sa0 = {
            layer, DL, QH, KH, MT, scale, 0u
        };
        const pk_mtl_buf *sbufs[7] = { &bq, &bsk, &bsv, &bof, &bobf, &bsl, &bpos };
        pk_mtl_run_kernel(c, c->pso.co_dec_self_attn, sbufs, NULL, 7, &sa0, sizeof sa0, QH, n_run, 1, 128, 1, 1);
        check_close("co_dec_self_attn f32", (const float *)bof.ptr, refO, (size_t)n_run * Q, 2e-5f, 1e-4f);
        sa0.out_bf = 1u;
        pk_mtl_run_kernel(c, c->pso.co_dec_self_attn, sbufs, NULL, 7, &sa0, sizeof sa0, QH, n_run, 1, 128, 1, 1);
        check_bf16_close("co_dec_self_attn bf16", (const uint16_t *)bobf.ptr, refO, (size_t)n_run * Q, 5e-4f, 8e-3f);

        pk_mtl_buf_free(c, &bqkv); pk_mtl_buf_free(c, &bq); pk_mtl_buf_free(c, &bsk); pk_mtl_buf_free(c, &bsv);
        pk_mtl_buf_free(c, &bpar); pk_mtl_buf_free(c, &bcos); pk_mtl_buf_free(c, &bsin);
        pk_mtl_buf_free(c, &bsl); pk_mtl_buf_free(c, &bpos); pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
        free(qkv); free(par); free(cosT); free(sinT); free(refQ); free(refK); free(refV); free(refO);
    }

    /* 4. co_dec_cross_kv + co_dec_cross_attn (A=27 audio frames, n_run=3, QH=4, HD=128) */
    {
        const uint32_t n_slots = 2, slot = 1, DL = 2, layer = 1, QH = 4, HD = 128, Q = QH * HD;
        const uint32_t max_A = 32, A = 27, n_run = 3;
        const uint32_t slots[3] = { 1, 1, 1 }, slotA[2] = { 0, A };
        const float eps = 1e-5f, scale = 1.0f / sqrtf((float)HD);

        float *xkv  = xmalloc((size_t)A * 2u * Q * sizeof(float));
        float *q    = xmalloc((size_t)n_run * Q * sizeof(float));
        float *par  = xmalloc((size_t)2u * HD * sizeof(float));
        float *refK = xmalloc((size_t)QH * A * HD * sizeof(float));
        float *refV = xmalloc((size_t)QH * A * HD * sizeof(float));
        float *refO = xmalloc((size_t)n_run * Q * sizeof(float));
        for (size_t i = 0; i < (size_t)A * 2u * Q; i++) xkv[i] = frand(1.5f);
        for (size_t i = 0; i < (size_t)n_run * Q; i++) q[i] = frand(1.5f);
        for (uint32_t i = 0; i < 2u * HD; i++) par[i] = frand(1.2f);

        for (uint32_t qh = 0; qh < QH; qh++) {
            for (uint32_t a = 0; a < A; a++) {
                const float *ks = xkv + (size_t)a * 2u * Q + qh * HD;
                const float *vs = xkv + (size_t)a * 2u * Q + Q + qh * HD;
                double ss = 0.0;
                for (uint32_t d = 0; d < HD; d++) ss += (double)ks[d] * ks[d];
                float inv = (float)(1.0 / sqrt(ss / (double)HD + eps));
                for (uint32_t d = 0; d < HD; d++) {
                    refK[((size_t)qh * A + a) * HD + d] = (ks[d] * inv) * par[HD + d];
                    refV[((size_t)qh * A + a) * HD + d] = vs[d];
                }
            }
        }
        for (uint32_t t = 0; t < n_run; t++) {
            for (uint32_t qh = 0; qh < QH; qh++) {
                const float *qs = q + (size_t)t * Q + qh * HD;
                double ss = 0.0;
                for (uint32_t d = 0; d < HD; d++) ss += (double)qs[d] * qs[d];
                float inv = (float)(1.0 / sqrt(ss / (double)HD + eps));
                float qn[128], sc[32], mx = -1e30f;
                for (uint32_t d = 0; d < HD; d++) qn[d] = (qs[d] * inv) * par[d];
                for (uint32_t a = 0; a < A; a++) {
                    float s = 0.0f;
                    for (uint32_t d = 0; d < HD; d++) s += qn[d] * refK[((size_t)qh * A + a) * HD + d];
                    s *= scale; sc[a] = s; if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (uint32_t a = 0; a < A; a++) { sc[a] = pk_expf(sc[a] - mx); sum += sc[a]; }
                float sinv = 1.0f / sum;
                float *ov = refO + (size_t)t * Q + qh * HD;
                for (uint32_t d = 0; d < HD; d++) {
                    float acc = 0.0f;
                    for (uint32_t a = 0; a < A; a++) acc += sc[a] * refV[((size_t)qh * A + a) * HD + d];
                    ov[d] = acc * sinv;
                }
            }
        }

        pk_mtl_buf bxkv, bq, bpar, bckq, bcks, bcvq, bcvs, bof, bobf, bsl, bsa;
        size_t cq_sz = (size_t)n_slots * DL * QH * max_A * HD;
        size_t cs_sz = (size_t)n_slots * DL * QH * max_A * sizeof(float);
        pk_mtl_buf_alloc(c, &bxkv, (size_t)A * 2u * Q * sizeof(float));
        pk_mtl_buf_alloc(c, &bq,   (size_t)n_run * Q * sizeof(float));
        pk_mtl_buf_alloc(c, &bpar, (size_t)2u * HD * sizeof(float));
        pk_mtl_buf_alloc(c, &bckq, cq_sz); pk_mtl_buf_alloc(c, &bcks, cs_sz);
        pk_mtl_buf_alloc(c, &bcvq, cq_sz); pk_mtl_buf_alloc(c, &bcvs, cs_sz);
        pk_mtl_buf_alloc(c, &bof,  (size_t)n_run * Q * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf, (size_t)n_run * Q * 2u);
        pk_mtl_buf_alloc(c, &bsl,  n_run * sizeof(uint32_t));
        pk_mtl_buf_alloc(c, &bsa,  n_slots * sizeof(uint32_t));
        memcpy(bxkv.ptr, xkv, (size_t)A * 2u * Q * sizeof(float));
        memcpy(bq.ptr,   q,   (size_t)n_run * Q * sizeof(float));
        memcpy(bpar.ptr, par, (size_t)2u * HD * sizeof(float));
        memcpy(bsl.ptr,  slots, n_run * sizeof(uint32_t));
        memcpy(bsa.ptr,  slotA, n_slots * sizeof(uint32_t));

        struct { uint32_t slot, layer, DL, QH, max_A, A, kn_off; float eps; } ka = {
            slot, layer, DL, QH, max_A, A, HD, eps
        };
        const pk_mtl_buf *kbufs[6] = { &bxkv, &bpar, &bckq, &bcks, &bcvq, &bcvs };
        pk_mtl_run_kernel(c, c->pso.co_dec_cross_kv, kbufs, NULL, 6, &ka, sizeof ka, QH, A, 1, 32, 1, 1);

        struct { uint32_t layer, DL, QH, max_A, qn_off; float eps, scale; uint32_t out_bf; } ca = {
            layer, DL, QH, max_A, 0u, eps, scale, 0u
        };
        const pk_mtl_buf *cbufs[10] = { &bq, &bpar, &bckq, &bcks, &bcvq, &bcvs, &bof, &bobf, &bsl, &bsa };
        pk_mtl_run_kernel(c, c->pso.co_dec_cross_attn, cbufs, NULL, 10, &ca, sizeof ca, QH, n_run, 1, 256, 1, 1);
        check_close("co_dec_cross_attn q8 vs f32", (const float *)bof.ptr, refO, (size_t)n_run * Q, 2e-2f, 3e-2f);
        ca.out_bf = 1u;
        pk_mtl_run_kernel(c, c->pso.co_dec_cross_attn, cbufs, NULL, 10, &ca, sizeof ca, QH, n_run, 1, 256, 1, 1);
        check_bf16_close("co_dec_cross_attn bf16", (const uint16_t *)bobf.ptr, refO, (size_t)n_run * Q, 2.5e-2f, 4e-2f);

        pk_mtl_buf_free(c, &bxkv); pk_mtl_buf_free(c, &bq); pk_mtl_buf_free(c, &bpar);
        pk_mtl_buf_free(c, &bckq); pk_mtl_buf_free(c, &bcks); pk_mtl_buf_free(c, &bcvq); pk_mtl_buf_free(c, &bcvs);
        pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf); pk_mtl_buf_free(c, &bsl); pk_mtl_buf_free(c, &bsa);
        free(xkv); free(q); free(par); free(refK); free(refV); free(refO);
    }

    /* 5. co_dec_argmax (including exact tie-breaking for first max!) */
    {
        const uint32_t n_run = 4, V = 4096;
        float *lg = xmalloc((size_t)n_run * V * sizeof(float));
        uint32_t want[4] = { 0, 1234, 4095, 512 };
        for (size_t i = 0; i < (size_t)n_run * V; i++) lg[i] = frand(5.0f) - 10.0f;
        lg[0 * V + 0]    = 7.5f; lg[0 * V + 999] = 7.5f; /* tie: first wins */
        lg[1 * V + 1234] = 9.0f;
        lg[2 * V + 4095] = 8.0f;
        lg[3 * V + 512]  = 6.0f; lg[3 * V + 513] = 6.0f; /* tie: first wins */
        pk_mtl_buf blg, bout;
        pk_mtl_buf_alloc(c, &blg,  (size_t)n_run * V * sizeof(float));
        pk_mtl_buf_alloc(c, &bout, n_run * sizeof(uint32_t));
        memcpy(blg.ptr, lg, (size_t)n_run * V * sizeof(float));
        struct { uint32_t n_run, V; } aa = { n_run, V };
        const pk_mtl_buf *bufs[2] = { &blg, &bout };
        pk_mtl_run_kernel(c, c->pso.co_dec_argmax, bufs, NULL, 2, &aa, sizeof aa, n_run, 1, 1, 256, 1, 1);
        g_cases++;
        const uint32_t *got = (const uint32_t *)bout.ptr;
        if (memcmp(got, want, sizeof want) != 0) {
            g_fail++;
            printf("FAIL co_dec_argmax: got [%u %u %u %u] want [%u %u %u %u]\n",
                   got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
        }
        pk_mtl_buf_free(c, &blg); pk_mtl_buf_free(c, &bout);
        free(lg);
    }
}

/* ------------------------------------------- GigaAM Zapformer kernels --- */

static void test_gigaam(pk_mtl_ctx *c) {
    /* 1. ga_fe_conv: mode 0 (causal conv1), mode 1 (strided conv2), mode 2|4 (dw -> bf16) */
    {
        const uint32_t Ti = 15, Fi = 19, C1 = 16, C2 = 32;
        const uint32_t T1 = (Ti + 1u) / 2u, F2 = (Fi - 3u) / 2u + 1u;
        float *in0 = xmalloc((size_t)Ti * Fi * sizeof(float));
        float *p0  = xmalloc((size_t)(C1 * 9u + C1) * sizeof(float));
        float *r0  = xmalloc((size_t)Ti * Fi * C1 * sizeof(float));
        for (size_t i = 0; i < (size_t)Ti * Fi; i++) in0[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)(C1 * 9u + C1); i++) p0[i] = frand(0.5f);
        for (uint32_t t = 0; t < Ti; t++)
            for (uint32_t f = 0; f < Fi; f++)
                for (uint32_t ch = 0; ch < C1; ch++) {
                    float acc = 0.0f;
                    for (int dt = 0; dt < 3; dt++)
                        for (int df = 0; df < 3; df++) {
                            int ti = (int)t + dt - 2, fi = (int)f + df - 1;
                            if (ti >= 0 && ti < (int)Ti && fi >= 0 && fi < (int)Fi)
                                acc += p0[ch * 9u + dt * 3 + df] * in0[(size_t)ti * Fi + fi];
                        }
                    r0[((size_t)t * Fi + f) * C1 + ch] = ref_act(acc + p0[C1 * 9u + ch], 4u);
                }
        pk_mtl_buf bin, bpar, bof, bobf;
        pk_mtl_buf_alloc(c, &bin,  (size_t)Ti * Fi * C2 * sizeof(float));
        pk_mtl_buf_alloc(c, &bpar, (size_t)(C2 * 9u * C1 + C2) * sizeof(float));
        pk_mtl_buf_alloc(c, &bof,  (size_t)Ti * Fi * C2 * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf, (size_t)Ti * Fi * C2 * 2u);
        memcpy(bin.ptr, in0, (size_t)Ti * Fi * sizeof(float));
        memcpy(bpar.ptr, p0, (size_t)(C1 * 9u + C1) * sizeof(float));
        struct { uint32_t Ti, Fi, To, Fo, Cin, Cout, w_off, b_off, mode; } a0 = {
            Ti, Fi, Ti, Fi, 1u, C1, 0u, C1 * 9u, 0u
        };
        const pk_mtl_buf *bufs[4] = { &bin, &bpar, &bof, &bobf };
        pk_mtl_run_kernel(c, c->pso.ga_fe_conv, bufs, NULL, 4, &a0, sizeof a0,
                          (C1 + 63u) / 64u, Fi, (Ti + 3u) / 4u, 64, 1, 1);
        check_close("ga_fe_conv mode=0", (const float *)bof.ptr, r0, (size_t)Ti * Fi * C1, 1e-5f, 1e-5f);

        /* mode 1: strided conv2 */
        float *p1 = xmalloc((size_t)(C2 * 9u * C1 + C2) * sizeof(float));
        float *r1 = xmalloc((size_t)T1 * F2 * C2 * sizeof(float));
        for (size_t i = 0; i < (size_t)(C2 * 9u * C1 + C2); i++) p1[i] = frand(0.3f);
        for (uint32_t t = 0; t < T1; t++)
            for (uint32_t f = 0; f < F2; f++)
                for (uint32_t co = 0; co < C2; co++) {
                    float acc = 0.0f;
                    for (int dt = 0; dt < 3; dt++)
                        for (int df = 0; df < 3; df++) {
                            int ti = (int)(2u * t) + dt - 1;
                            uint32_t fi = 2u * f + (uint32_t)df;
                            if (ti >= 0 && ti < (int)Ti)
                                for (uint32_t ci = 0; ci < C1; ci++)
                                    acc += p1[(co * 9u + dt * 3 + df) * C1 + ci] * r0[((size_t)ti * Fi + fi) * C1 + ci];
                        }
                    r1[((size_t)t * F2 + f) * C2 + co] = ref_act(acc + p1[C2 * 9u * C1 + co], 4u);
                }
        memcpy(bin.ptr,  r0, (size_t)Ti * Fi * C1 * sizeof(float));
        memcpy(bpar.ptr, p1, (size_t)(C2 * 9u * C1 + C2) * sizeof(float));
        struct { uint32_t Ti, Fi, To, Fo, Cin, Cout, w_off, b_off, mode; } a1 = {
            Ti, Fi, T1, F2, C1, C2, 0u, C2 * 9u * C1, 1u
        };
        pk_mtl_run_kernel(c, c->pso.ga_fe_conv, bufs, NULL, 4, &a1, sizeof a1,
                          (C2 + 63u) / 64u, F2, (T1 + 3u) / 4u, 64, 1, 1);
        check_close("ga_fe_conv mode=1", (const float *)bof.ptr, r1, (size_t)T1 * F2 * C2, 2e-5f, 1e-4f);

        pk_mtl_buf_free(c, &bin); pk_mtl_buf_free(c, &bpar); pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
        free(in0); free(p0); free(r0); free(p1); free(r1);
    }

    /* 2. ga_qkv_rope + ga_attn (B=2, H=2, dk=64) */
    {
        const uint32_t B = 2, Ts = 32, H = 2, dk = 64, D = H * dk, hd = dk / 2u;
        const uint32_t lens[4] = { 27, 19, 0, 0 };
        const float scale = 1.0f / sqrtf((float)dk);
        float *qk = xmalloc((size_t)B * Ts * 2u * D * sizeof(float));
        float *vg = xmalloc((size_t)B * Ts * 3u * D * sizeof(float));
        float *co = xmalloc((size_t)Ts * hd * sizeof(float));
        float *si = xmalloc((size_t)Ts * hd * sizeof(float));
        float *r_qk = xmalloc((size_t)B * Ts * 2u * D * sizeof(float));
        float *r_vg = xmalloc((size_t)B * Ts * 3u * D * sizeof(float));
        float *r_ao = xmalloc((size_t)B * Ts * D * sizeof(float));
        for (size_t i = 0; i < (size_t)B * Ts * 2u * D; i++) qk[i] = frand(1.0f);
        for (size_t i = 0; i < (size_t)B * Ts * 3u * D; i++) vg[i] = frand(1.0f);
        for (uint32_t t = 0; t < Ts; t++)
            for (uint32_t d = 0; d < hd; d++)
                pk_sincosf((float)t * powf(10000.0f, -2.0f * (float)d / (float)dk),
                           &si[(size_t)t * hd + d], &co[(size_t)t * hd + d]);
        memcpy(r_qk, qk, (size_t)B * Ts * 2u * D * sizeof(float));
        memcpy(r_vg, vg, (size_t)B * Ts * 3u * D * sizeof(float));
        for (uint32_t bi = 0; bi < B; bi++) {
            uint32_t T = lens[bi];
            for (uint32_t t = 0; t < Ts; t++) {
                uint32_t row = bi * Ts + t;
                for (uint32_t h = 0; h < H; h++) {
                    for (uint32_t d = 0; d < hd; d++) {
                        uint32_t ho = h * dk + 2u * d;
                        uint32_t qo = row * 2u * D + ho, ko = qo + D, vo = row * 3u * D + ho;
                        if (t >= T) {
                            r_qk[qo] = r_qk[qo + 1] = r_qk[ko] = r_qk[ko + 1] = r_vg[vo] = r_vg[vo + 1] = 0.0f;
                        } else {
                            float c0 = co[t * hd + d], s0 = si[t * hd + d];
                            float q0 = r_qk[qo], q1 = r_qk[qo + 1];
                            r_qk[qo] = q0 * c0 - q1 * s0; r_qk[qo + 1] = q0 * s0 + q1 * c0;
                            float k0 = r_qk[ko], k1 = r_qk[ko + 1];
                            r_qk[ko] = k0 * c0 - k1 * s0; r_qk[ko + 1] = k0 * s0 + k1 * c0;
                            r_vg[vo]     *= pk_sigmoidf(r_vg[vo + D]);
                            r_vg[vo + 1] *= pk_sigmoidf(r_vg[vo + D + 1]);
                        }
                    }
                }
            }
            for (uint32_t h = 0; h < H; h++) {
                uint32_t ho = h * dk;
                for (uint32_t i = 0; i < T; i++) {
                    const float *qi = r_qk + (size_t)(bi * Ts + i) * 2u * D + ho;
                    float sc[32], mx = -1e30f;
                    for (uint32_t j = 0; j < T; j++) {
                        const float *kj = r_qk + (size_t)(bi * Ts + j) * 2u * D + D + ho;
                        float s = 0.0f;
                        for (uint32_t d = 0; d < dk; d++) s += qi[d] * kj[d];
                        s *= scale; sc[j] = s; if (s > mx) mx = s;
                    }
                    float sum = 0.0f;
                    for (uint32_t j = 0; j < T; j++) { sc[j] = pk_expf(sc[j] - mx); sum += sc[j]; }
                    float inv = 1.0f / sum;
                    const float *go = r_vg + (size_t)(bi * Ts + i) * 3u * D + 2u * D + ho;
                    float *out = r_ao + (size_t)(bi * Ts + i) * D + ho;
                    for (uint32_t d = 0; d < dk; d++) {
                        float acc = 0.0f;
                        for (uint32_t j = 0; j < T; j++) acc += sc[j] * r_vg[(size_t)(bi * Ts + j) * 3u * D + ho + d];
                        out[d] = (acc * inv) * pk_sigmoidf(go[d]);
                    }
                }
            }
        }
        pk_mtl_buf bqk, bvg, bco, bsi, bl, bof, bobf;
        pk_mtl_buf_alloc(c, &bqk,  (size_t)B * Ts * 2u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bvg,  (size_t)B * Ts * 3u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bco,  (size_t)Ts * hd * sizeof(float));
        pk_mtl_buf_alloc(c, &bsi,  (size_t)Ts * hd * sizeof(float));
        pk_mtl_buf_alloc(c, &bl,   4u * sizeof(uint32_t));
        pk_mtl_buf_alloc(c, &bof,  (size_t)B * Ts * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf, (size_t)B * Ts * D * 2u);
        memcpy(bqk.ptr, qk, (size_t)B * Ts * 2u * D * sizeof(float));
        memcpy(bvg.ptr, vg, (size_t)B * Ts * 3u * D * sizeof(float));
        memcpy(bco.ptr, co, (size_t)Ts * hd * sizeof(float));
        memcpy(bsi.ptr, si, (size_t)Ts * hd * sizeof(float));
        memcpy(bl.ptr,  lens, 4u * sizeof(uint32_t));

        struct { uint32_t Ts, D, H, dk; } ra = { Ts, D, H, dk };
        const pk_mtl_buf *rbufs[5] = { &bqk, &bvg, &bco, &bsi, &bl };
        pk_mtl_run_kernel(c, c->pso.ga_qkv_rope, rbufs, NULL, 5, &ra, sizeof ra, H, (Ts + 3u) / 4u, B, 256, 1, 1);
        check_close("ga_qkv_rope QK", (const float *)bqk.ptr, r_qk, (size_t)B * Ts * 2u * D, 1e-5f, 1e-5f);

        struct { uint32_t Ts, D, H, dk; float scale; uint32_t out_bf; } aa = { Ts, D, H, dk, scale, 0u };
        const pk_mtl_buf *abufs[5] = { &bqk, &bvg, &bof, &bobf, &bl };
        pk_mtl_run_kernel(c, c->pso.ga_attn, abufs, NULL, 5, &aa, sizeof aa, H, (Ts + 31u) / 32u, B, 128, 1, 1);
        check_close("ga_attn f32", (const float *)bof.ptr, r_ao, (size_t)B * Ts * D, 2e-5f, 1e-4f);
        aa.out_bf = 1u;
        pk_mtl_run_kernel(c, c->pso.ga_attn, abufs, NULL, 5, &aa, sizeof aa, H, (Ts + 31u) / 32u, B, 128, 1, 1);
        check_bf16_close("ga_attn bf16", (const uint16_t *)bobf.ptr, r_ao, (size_t)B * Ts * D, 5e-4f, 8e-3f);

        pk_mtl_buf_free(c, &bqk); pk_mtl_buf_free(c, &bvg); pk_mtl_buf_free(c, &bco); pk_mtl_buf_free(c, &bsi);
        pk_mtl_buf_free(c, &bl); pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
        free(qk); free(vg); free(co); free(si); free(r_qk); free(r_vg); free(r_ao);
    }

    /* 3. ga_conv + ga_post (mode 0, 1 w/ FiLM, 2) */
    {
        const uint32_t B = 2, Ts = 32, D = 64, K = 9, halfK = 4;
        const uint32_t lens[4] = { 23, 17, 0, 0 };
        float *in  = xmalloc((size_t)B * Ts * 2u * D * sizeof(float));
        float *par = xmalloc((size_t)(D * K + 2u * D) * sizeof(float));
        float *ref = xmalloc((size_t)B * Ts * D * sizeof(float));
        for (size_t i = 0; i < (size_t)B * Ts * 2u * D; i++) in[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)(D * K + 2u * D); i++) par[i] = frand(0.5f);
        for (uint32_t bi = 0; bi < B; bi++) {
            uint32_t Tv = lens[bi];
            for (uint32_t ch = 0; ch < D; ch++) {
                float sum = 0.0f;
                for (uint32_t t = 0; t < Tv; t++) sum += in[(size_t)(bi * Ts + t) * 2u * D + ch];
                float wm = (sum / (float)Tv) * par[D * K + D + ch];
                for (uint32_t t = 0; t < Tv; t++) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < K; j++) {
                        int tf = (int)t + (int)j - (int)halfK;
                        if (tf >= 0 && tf < (int)Tv)
                            acc += par[ch * K + j] * in[(size_t)(bi * Ts + (uint32_t)tf) * 2u * D + ch];
                    }
                    float gate = in[(size_t)(bi * Ts + t) * 2u * D + D + ch];
                    ref[(size_t)(bi * Ts + t) * D + ch] = ref_act((acc + par[D * K + ch] + wm) * pk_sigmoidf(gate), 4u);
                }
            }
        }
        pk_mtl_buf bin, bpar, bof, bobf, bl;
        pk_mtl_buf_alloc(c, &bin,  (size_t)B * Ts * 2u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bpar, (size_t)(D * K + 2u * D) * sizeof(float));
        pk_mtl_buf_alloc(c, &bof,  (size_t)B * Ts * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf, (size_t)B * Ts * D * 2u);
        pk_mtl_buf_alloc(c, &bl,   4u * sizeof(uint32_t));
        memcpy(bin.ptr,  in,   (size_t)B * Ts * 2u * D * sizeof(float));
        memcpy(bpar.ptr, par,  (size_t)(D * K + 2u * D) * sizeof(float));
        memcpy(bl.ptr,   lens, 4u * sizeof(uint32_t));
        struct { uint32_t Ts, D, K, dwo, dwbo, wmo, mode; } ca = { Ts, D, K, 0u, D * K, D * K + D, 0u };
        const pk_mtl_buf *bufs[5] = { &bin, &bpar, &bof, &bobf, &bl };
        pk_mtl_run_kernel(c, c->pso.ga_conv, bufs, NULL, 5, &ca, sizeof ca, D / 32u, B, 1, 256, 1, 1);
        check_close("ga_conv f32", (const float *)bof.ptr, ref, (size_t)B * Ts * D, 1e-5f, 1e-5f);
        ca.mode = 1u;
        pk_mtl_run_kernel(c, c->pso.ga_conv, bufs, NULL, 5, &ca, sizeof ca, D / 32u, B, 1, 256, 1, 1);
        check_bf16_close("ga_conv bf16", (const uint16_t *)bobf.ptr, ref, (size_t)B * Ts * D, 5e-4f, 8e-3f);
        pk_mtl_buf_free(c, &bin); pk_mtl_buf_free(c, &bpar); pk_mtl_buf_free(c, &bof);
        pk_mtl_buf_free(c, &bobf); pk_mtl_buf_free(c, &bl);
        free(in); free(par); free(ref);
    }

    /* 4. ga_post mode 1 (0.25 blend + RMSNorm + FiLM + bypass) */
    {
        const uint32_t T = 9, D = 1280;
        const float eps = 1e-5f, rsc = 0.35f;
        float *x = xmalloc((size_t)T * D * sizeof(float));
        float *b = xmalloc((size_t)T * D * sizeof(float));
        float *l = xmalloc((size_t)T * D * sizeof(float));
        float *p = xmalloc((size_t)3u * D * sizeof(float));
        float *rx = xmalloc((size_t)T * D * sizeof(float));
        float *rb = xmalloc((size_t)T * D * sizeof(float));
        for (size_t i = 0; i < (size_t)T * D; i++) { x[i] = frand(2.0f); b[i] = frand(1.0f); l[i] = frand(2.0f); }
        for (uint32_t i = 0; i < 3u * D; i++) p[i] = frand(0.8f);
        for (uint32_t t = 0; t < T; t++) {
            double vs = 0.0;
            for (uint32_t i = 0; i < D; i++) {
                float v = l[t * D + i] + 0.25f * (x[t * D + i] - l[t * D + i]);
                vs += (double)v * v;
            }
            float inv = (float)(1.0 / sqrt(vs / (double)D + eps));
            for (uint32_t i = 0; i < D; i++) {
                float v = l[t * D + i] + 0.25f * (x[t * D + i] - l[t * D + i]);
                v = (v * inv) * p[i];
                v = v * (1.0f + p[D + i]) + p[2u * D + i];
                rx[t * D + i] = v;
                rb[t * D + i] = b[t * D + i] + rsc * v;
            }
        }
        pk_mtl_buf bx, bb, bl, bp, bbf, bln;
        pk_mtl_buf_alloc(c, &bx,  (size_t)T * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bb,  (size_t)T * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bl,  (size_t)T * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bp,  (size_t)3u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bbf, (size_t)T * D * 2u);
        pk_mtl_buf_alloc(c, &bln, 4u * sizeof(uint32_t));
        memcpy(bx.ptr, x, (size_t)T * D * sizeof(float));
        memcpy(bb.ptr, b, (size_t)T * D * sizeof(float));
        memcpy(bl.ptr, l, (size_t)T * D * sizeof(float));
        memcpy(bp.ptr, p, (size_t)3u * D * sizeof(float));
        struct { uint32_t T, D, no, fo; float p0, p1; uint32_t mode, bf; } pa = { T, D, 0u, D, eps, rsc, 1u, 1u };
        const pk_mtl_buf *bufs[6] = { &bx, &bb, &bl, &bp, &bbf, &bln };
        pk_mtl_run_kernel(c, c->pso.ga_post, bufs, NULL, 6, &pa, sizeof pa, T, 1, 1, 256, 1, 1);
        check_close("ga_post mode=1 X", (const float *)bx.ptr, rx, (size_t)T * D, 2e-5f, 1e-4f);
        check_close("ga_post mode=1 Bypass", (const float *)bb.ptr, rb, (size_t)T * D, 2e-5f, 1e-4f);
        check_bf16_close("ga_post mode=1 bf16", (const uint16_t *)bbf.ptr, rx, (size_t)T * D, 5e-4f, 8e-3f);
        pk_mtl_buf_free(c, &bx); pk_mtl_buf_free(c, &bb); pk_mtl_buf_free(c, &bl);
        pk_mtl_buf_free(c, &bp); pk_mtl_buf_free(c, &bbf); pk_mtl_buf_free(c, &bln);
        free(x); free(b); free(l); free(p); free(rx); free(rb);
    }
}

/* ------------------------------------------- Qwen3 encoder & decoder --- */

static void test_qwen(pk_mtl_ctx *c) {
    /* 1. qw_conv0_gelu + qw_im2col_copy + qw_enc_add_pos + qw_enc_attn */
    {
        const uint32_t B = 2, Ti = 20, Fi = 16, C = 32;
        const uint32_t T1 = (Ti + 1u) / 2u, F1 = (Fi + 1u) / 2u;
        const uint32_t T2 = (T1 + 1u) / 2u, F2 = (F1 + 1u) / 2u;
        float *in  = xmalloc((size_t)B * Ti * Fi * sizeof(float));
        float *par = xmalloc((size_t)(C * 9u + C) * sizeof(float));
        float *r1  = xmalloc((size_t)B * T1 * F1 * C * sizeof(float));
        float *r2  = xmalloc((size_t)B * T2 * F2 * 9u * C * sizeof(float));
        for (size_t i = 0; i < (size_t)B * Ti * Fi; i++) in[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)(C * 9u + C); i++) par[i] = frand(0.4f);

        for (uint32_t bi = 0; bi < B; bi++)
            for (uint32_t t = 0; t < T1; t++)
                for (uint32_t f = 0; f < F1; f++)
                    for (uint32_t ch = 0; ch < C; ch++) {
                        float acc = 0.0f;
                        for (int di = 0; di < 3; di++)
                            for (int dj = 0; dj < 3; dj++) {
                                int ti = (int)(2u * t) + di - 1, fi = (int)(2u * f) + dj - 1;
                                if (ti >= 0 && ti < (int)Ti && fi >= 0 && fi < (int)Fi)
                                    acc += par[ch * 9u + di * 3 + dj] * in[(size_t)(bi * Ti + (uint32_t)ti) * Fi + (uint32_t)fi];
                            }
                        r1[(((size_t)bi * T1 + t) * F1 + f) * C + ch] = ref_act(acc + par[C * 9u + ch], 3u);
                    }
        for (uint32_t bi = 0; bi < B; bi++)
            for (uint32_t t = 0; t < T2; t++)
                for (uint32_t f = 0; f < F2; f++)
                    for (uint32_t tap = 0; tap < 9u; tap++) {
                        int ti = (int)(2u * t) + (int)(tap / 3u) - 1;
                        int fi = (int)(2u * f) + (int)(tap % 3u) - 1;
                        size_t row = (size_t)(bi * T2 + t) * F2 + f;
                        for (uint32_t ch = 0; ch < C; ch++) {
                            float v = (ti >= 0 && ti < (int)T1 && fi >= 0 && fi < (int)F1)
                                    ? r1[(((size_t)bi * T1 + (uint32_t)ti) * F1 + (uint32_t)fi) * C + ch] : 0.0f;
                            r2[(row * 9u + tap) * C + ch] = v;
                        }
                    }

        pk_mtl_buf bin, bpar, bs1, bim;
        pk_mtl_buf_alloc(c, &bin,  (size_t)B * Ti * Fi * sizeof(float));
        pk_mtl_buf_alloc(c, &bpar, (size_t)(C * 9u + C) * sizeof(float));
        pk_mtl_buf_alloc(c, &bs1,  (size_t)B * T1 * F1 * C * 2u);
        pk_mtl_buf_alloc(c, &bim,  (size_t)B * T2 * F2 * 9u * C * 2u);
        memcpy(bin.ptr,  in,  (size_t)B * Ti * Fi * sizeof(float));
        memcpy(bpar.ptr, par, (size_t)(C * 9u + C) * sizeof(float));

        struct { uint32_t B, Ti, Fi, C, wo, bo; } c0a = { B, Ti, Fi, C, 0u, C * 9u };
        const pk_mtl_buf *c0b[3] = { &bin, &bpar, &bs1 };
        pk_mtl_run_kernel(c, c->pso.qw_conv0_gelu, c0b, NULL, 3, &c0a, sizeof c0a,
                          (C + 63u) / 64u, F1, B * ((T1 + 3u) / 4u), 64, 1, 1);
        check_bf16_close("qw_conv0_gelu", (const uint16_t *)bs1.ptr, r1, (size_t)B * T1 * F1 * C, 5e-4f, 8e-3f);

        struct { uint32_t B, Ti, Fi, C; } ima = { B, T1, F1, C };
        const pk_mtl_buf *imb[2] = { &bs1, &bim };
        pk_mtl_run_kernel(c, c->pso.qw_im2col_copy, imb, NULL, 2, &ima, sizeof ima,
                          9u * ((C + 63u) / 64u), F2, B * T2, 64, 1, 1);
        check_bf16_close("qw_im2col_copy", (const uint16_t *)bim.ptr, r2, (size_t)B * T2 * F2 * 9u * C, 5e-4f, 8e-3f);

        pk_mtl_buf_free(c, &bin); pk_mtl_buf_free(c, &bpar); pk_mtl_buf_free(c, &bs1); pk_mtl_buf_free(c, &bim);
        free(in); free(par); free(r1); free(r2);
    }

    /* 2. qw_enc_add_pos + qw_enc_attn (windowed bidirectional dk=64) */
    {
        const uint32_t A = 31, H = 2, D = H * 64u, W = 13, T3 = 13;
        const float scale = 1.0f / sqrtf(64.0f);
        float *x   = xmalloc((size_t)A * D * sizeof(float));
        float *pos = xmalloc((size_t)T3 * D * sizeof(float));
        float *rx  = xmalloc((size_t)A * D * sizeof(float));
        float *qkv = xmalloc((size_t)A * 3u * D * sizeof(float));
        float *ro  = xmalloc((size_t)A * D * sizeof(float));
        for (size_t i = 0; i < (size_t)A * D; i++) x[i] = frand(1.0f);
        for (size_t i = 0; i < (size_t)T3 * D; i++) pos[i] = frand(0.5f);
        for (uint32_t t = 0; t < A; t++)
            for (uint32_t d = 0; d < D; d++) rx[t * D + d] = x[t * D + d] + pos[(t % T3) * D + d];
        for (size_t i = 0; i < (size_t)A * 3u * D; i++) qkv[i] = frand(1.0f);

        for (uint32_t ws = 0; ws < A; ws += W) {
            uint32_t wl = A - ws < W ? A - ws : W;
            for (uint32_t h = 0; h < H; h++) {
                uint32_t ho = h * 64u;
                for (uint32_t i = 0; i < wl; i++) {
                    const float *qi = qkv + (size_t)(ws + i) * 3u * D + ho;
                    float sc[32], mx = -1e30f;
                    for (uint32_t j = 0; j < wl; j++) {
                        const float *kj = qkv + (size_t)(ws + j) * 3u * D + D + ho;
                        float s = 0.0f;
                        for (uint32_t d = 0; d < 64u; d++) s += qi[d] * kj[d];
                        s *= scale; sc[j] = s; if (s > mx) mx = s;
                    }
                    float sum = 0.0f;
                    for (uint32_t j = 0; j < wl; j++) { sc[j] = pk_expf(sc[j] - mx); sum += sc[j]; }
                    float inv = 1.0f / sum;
                    for (uint32_t d = 0; d < 64u; d++) {
                        float acc = 0.0f;
                        for (uint32_t j = 0; j < wl; j++) acc += sc[j] * qkv[(size_t)(ws + j) * 3u * D + 2u * D + ho + d];
                        ro[(size_t)(ws + i) * D + ho + d] = acc * inv;
                    }
                }
            }
        }
        pk_mtl_buf bx, bp, bqkv, bof, bobf;
        pk_mtl_buf_alloc(c, &bx,   (size_t)A * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bp,   (size_t)T3 * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bqkv, (size_t)A * 3u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bof,  (size_t)A * D * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf, (size_t)A * D * 2u);
        memcpy(bx.ptr, x, (size_t)A * D * sizeof(float));
        memcpy(bp.ptr, pos, (size_t)T3 * D * sizeof(float));
        memcpy(bqkv.ptr, qkv, (size_t)A * 3u * D * sizeof(float));

        struct { uint32_t A, D, T3, po; } pa = { A, D, T3, 0u };
        const pk_mtl_buf *pb[2] = { &bx, &bp };
        pk_mtl_run_kernel(c, c->pso.qw_enc_add_pos, pb, NULL, 2, &pa, sizeof pa, A, 1, 1, 256, 1, 1);
        check_close("qw_enc_add_pos", (const float *)bx.ptr, rx, (size_t)A * D, 1e-6f, 1e-6f);

        struct { uint32_t A, D, S_in, W; float scale; uint32_t out_bf; } aa = { A, D, 3u * D, W, scale, 0u };
        const pk_mtl_buf *ab[5] = { &bqkv, &bqkv, &bqkv, &bof, &bobf };
        size_t aoff[5] = { 0u, (size_t)D * 4u, (size_t)(2u * D) * 4u, 0u, 0u };
        pk_mtl_run_kernel(c, c->pso.qw_enc_attn, ab, aoff, 5, &aa, sizeof aa,
                          H, (W + 15u) / 16u, (A + W - 1u) / W, 128, 1, 1);
        check_close("qw_enc_attn f32", (const float *)bof.ptr, ro, (size_t)A * D, 2e-5f, 1e-4f);
        aa.out_bf = 1u;
        pk_mtl_run_kernel(c, c->pso.qw_enc_attn, ab, aoff, 5, &aa, sizeof aa,
                          H, (W + 15u) / 16u, (A + W - 1u) / W, 128, 1, 1);
        check_bf16_close("qw_enc_attn bf16", (const uint16_t *)bobf.ptr, ro, (size_t)A * D, 5e-4f, 8e-3f);

        pk_mtl_buf_free(c, &bx); pk_mtl_buf_free(c, &bp); pk_mtl_buf_free(c, &bqkv);
        pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
        free(x); free(pos); free(rx); free(qkv); free(ro);
    }

    /* 3. qw_prefill_kv_store + qw_prefill_attn + qw_dec_self_kv_store + qw_dec_self_attn (Split-K 1 & 4) */
    {
        const uint32_t n_slots = 2, slot = 1, DL = 2, layer = 1, QH = 4, KH = 2, HD = 128, h2 = 64, MT = 64;
        const uint32_t Q = QH * HD, KV = KH * HD, S_in = Q + 2u * KV, P = 25;
        const float eps = 1e-5f, scale = 1.0f / sqrtf((float)HD);

        float *qkv  = xmalloc((size_t)(P + 1u) * S_in * sizeof(float));
        float *par  = xmalloc((size_t)2u * HD * sizeof(float));
        float *cosT = xmalloc((size_t)MT * h2 * sizeof(float));
        float *sinT = xmalloc((size_t)MT * h2 * sizeof(float));
        float *refQ = xmalloc((size_t)(P + 1u) * Q * sizeof(float));
        float *refK = xmalloc((size_t)(P + 1u) * KV * sizeof(float));
        float *refV = xmalloc((size_t)(P + 1u) * KV * sizeof(float));
        float *refP = xmalloc((size_t)P * Q * sizeof(float));
        float *refD = xmalloc((size_t)Q * sizeof(float));
        for (size_t i = 0; i < (size_t)(P + 1u) * S_in; i++) qkv[i] = frand(1.5f);
        for (uint32_t i = 0; i < 2u * HD; i++) par[i] = frand(1.2f);
        for (uint32_t pos = 0; pos < MT; pos++)
            for (uint32_t d = 0; d < h2; d++)
                pk_sincosf((float)pos * powf(10000.0f, -2.0f * (float)d / (float)HD),
                           &sinT[(size_t)pos * h2 + d], &cosT[(size_t)pos * h2 + d]);

        for (uint32_t t = 0; t <= P; t++) {
            for (uint32_t h = 0; h < QH; h++) {
                const float *src = qkv + (size_t)t * S_in + h * HD;
                float *dst = refQ + (size_t)t * Q + h * HD;
                double ss = 0.0;
                for (uint32_t d = 0; d < HD; d++) ss += (double)src[d] * src[d];
                float inv = (float)(1.0 / sqrt(ss / (double)HD + eps));
                for (uint32_t i = 0; i < h2; i++) {
                    float a = (src[i] * inv) * par[i], b = (src[i + h2] * inv) * par[i + h2];
                    float co = cosT[t * h2 + i], si = sinT[t * h2 + i];
                    dst[i] = a * co - b * si; dst[i + h2] = b * co + a * si;
                }
            }
            for (uint32_t h = 0; h < KH; h++) {
                const float *src = qkv + (size_t)t * S_in + Q + h * HD;
                float *dst = refK + (size_t)t * KV + h * HD;
                double ss = 0.0;
                for (uint32_t d = 0; d < HD; d++) ss += (double)src[d] * src[d];
                float inv = (float)(1.0 / sqrt(ss / (double)HD + eps));
                for (uint32_t i = 0; i < h2; i++) {
                    float a = (src[i] * inv) * par[HD + i], b = (src[i + h2] * inv) * par[HD + i + h2];
                    float co = cosT[t * h2 + i], si = sinT[t * h2 + i];
                    dst[i] = a * co - b * si; dst[i + h2] = b * co + a * si;
                }
                memcpy(refV + (size_t)t * KV + h * HD, qkv + (size_t)t * S_in + Q + KV + h * HD, HD * sizeof(float));
            }
        }
        /* Causal GQA attention for prefill 0..P-1 and decode token t=P */
        for (uint32_t t = 0; t <= P; t++) {
            float *out_row = (t < P) ? (refP + (size_t)t * Q) : refD;
            for (uint32_t qh = 0; qh < QH; qh++) {
                uint32_t kh = qh / (QH / KH);
                const float *qv = refQ + (size_t)t * Q + qh * HD;
                float sc[64], mx = -1e30f;
                for (uint32_t j = 0; j <= t; j++) {
                    const float *kv = refK + (size_t)j * KV + kh * HD;
                    float s = 0.0f;
                    for (uint32_t d = 0; d < HD; d++) s += qv[d] * kv[d];
                    s *= scale; sc[j] = s; if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (uint32_t j = 0; j <= t; j++) { sc[j] = pk_expf(sc[j] - mx); sum += sc[j]; }
                float inv = 1.0f / sum;
                for (uint32_t d = 0; d < HD; d++) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j <= t; j++) acc += sc[j] * refV[(size_t)j * KV + kh * HD + d];
                    out_row[qh * HD + d] = acc * inv;
                }
            }
        }

        pk_mtl_buf bqkv, bsk, bsks, bsv, bsvs, bpar, bcos, bsin, bof, bobf, bdqkv, bdq, bpart, bsl, bpos;
        size_t q_sz = (size_t)n_slots * DL * KH * MT * HD;
        size_t s_sz = (size_t)n_slots * DL * KH * MT * 4u * sizeof(uint16_t);
        pk_mtl_buf_alloc(c, &bqkv,  (size_t)P * S_in * sizeof(float));
        pk_mtl_buf_alloc(c, &bsk,   q_sz); pk_mtl_buf_alloc(c, &bsks, s_sz);
        pk_mtl_buf_alloc(c, &bsv,   q_sz); pk_mtl_buf_alloc(c, &bsvs, s_sz);
        pk_mtl_buf_alloc(c, &bpar,  (size_t)2u * HD * sizeof(float));
        pk_mtl_buf_alloc(c, &bcos,  (size_t)MT * h2 * sizeof(float));
        pk_mtl_buf_alloc(c, &bsin,  (size_t)MT * h2 * sizeof(float));
        pk_mtl_buf_alloc(c, &bof,   (size_t)P * Q * sizeof(float));
        pk_mtl_buf_alloc(c, &bobf,  (size_t)P * Q * 2u);
        pk_mtl_buf_alloc(c, &bdqkv, (size_t)S_in * sizeof(float));
        pk_mtl_buf_alloc(c, &bdq,   (size_t)Q * sizeof(float));
        pk_mtl_buf_alloc(c, &bpart, (size_t)QH * 4u * 130u * sizeof(float));
        pk_mtl_buf_alloc(c, &bsl,   sizeof(uint32_t));
        pk_mtl_buf_alloc(c, &bpos,  sizeof(uint32_t));
        memcpy(bqkv.ptr,  qkv, (size_t)P * S_in * sizeof(float));
        memcpy(bdqkv.ptr, qkv + (size_t)P * S_in, (size_t)S_in * sizeof(float));
        memcpy(bpar.ptr,  par, (size_t)2u * HD * sizeof(float));
        memcpy(bcos.ptr,  cosT, (size_t)MT * h2 * sizeof(float));
        memcpy(bsin.ptr,  sinT, (size_t)MT * h2 * sizeof(float));
        ((uint32_t *)bsl.ptr)[0]  = slot;
        ((uint32_t *)bpos.ptr)[0] = P;

        struct { uint32_t P, slot, layer, DL, QH, KH, MT, pos0, qn, kn, store; float eps; } pka = {
            P, slot, layer, DL, QH, KH, MT, 0u, 0u, HD, 1u, eps
        };
        const pk_mtl_buf *pkb[8] = { &bqkv, &bsk, &bsks, &bsv, &bsvs, &bpar, &bcos, &bsin };
        pk_mtl_run_kernel(c, c->pso.qw_prefill_kv_store, pkb, NULL, 8, &pka, sizeof pka, QH + KH, P, 1, 32, 1, 1);

        struct { uint32_t T, QH, KH; float scale; uint32_t out_bf; } paa = { P, QH, KH, scale, 0u };
        const pk_mtl_buf *pab[3] = { &bqkv, &bof, &bobf };
        pk_mtl_run_kernel(c, c->pso.qw_prefill_attn, pab, NULL, 3, &paa, sizeof paa, QH, (P + 15u) / 16u, 1, 128, 1, 1);
        check_close("qw_prefill_attn f32", (const float *)bof.ptr, refP, (size_t)P * Q, 2e-5f, 1e-4f);

        /* Decode step for token P */
        struct { uint32_t layer, DL, QH, KH, MT, qn, kn; float eps; } dka = {
            layer, DL, QH, KH, MT, 0u, HD, eps
        };
        const pk_mtl_buf *dkb[11] = { &bdqkv, &bdq, &bsk, &bsks, &bsv, &bsvs, &bpar, &bcos, &bsin, &bsl, &bpos };
        pk_mtl_run_kernel(c, c->pso.qw_dec_self_kv_store, dkb, NULL, 11, &dka, sizeof dka, QH + KH, 1, 1, 32, 1, 1);

        /* n_splits = 1 */
        struct { uint32_t layer, DL, QH, KH, MT, ns; float scale; uint32_t out_bf; } da1 = {
            layer, DL, QH, KH, MT, 1u, scale, 0u
        };
        const pk_mtl_buf *dab[10] = { &bdq, &bsk, &bsks, &bsv, &bsvs, &bof, &bobf, &bpart, &bsl, &bpos };
        pk_mtl_run_kernel(c, c->pso.qw_dec_self_attn, dab, NULL, 10, &da1, sizeof da1, KH, 1, 1, 256, 1, 1);
        check_close("qw_dec_self_attn ns=1", (const float *)bof.ptr, refD, Q, 2e-2f, 3e-2f);

        /* n_splits = 4 + reduce */
        da1.ns = 4u;
        pk_mtl_run_kernel(c, c->pso.qw_dec_self_attn, dab, NULL, 10, &da1, sizeof da1, KH, 1, 4, 256, 1, 1);
        struct { uint32_t QH, ns, out_bf; } dra = { QH, 4u, 0u };
        const pk_mtl_buf *drb[3] = { &bpart, &bof, &bobf };
        pk_mtl_run_kernel(c, c->pso.qw_dec_self_attn_reduce, drb, NULL, 3, &dra, sizeof dra, QH, 1, 1, 32, 1, 1);
        check_close("qw_dec_self_attn ns=4+reduce", (const float *)bof.ptr, refD, Q, 2e-2f, 3e-2f);

        pk_mtl_buf_free(c, &bqkv); pk_mtl_buf_free(c, &bsk); pk_mtl_buf_free(c, &bsks);
        pk_mtl_buf_free(c, &bsv); pk_mtl_buf_free(c, &bsvs); pk_mtl_buf_free(c, &bpar);
        pk_mtl_buf_free(c, &bcos); pk_mtl_buf_free(c, &bsin); pk_mtl_buf_free(c, &bof);
        pk_mtl_buf_free(c, &bobf); pk_mtl_buf_free(c, &bdqkv); pk_mtl_buf_free(c, &bdq);
        pk_mtl_buf_free(c, &bpart); pk_mtl_buf_free(c, &bsl); pk_mtl_buf_free(c, &bpos);
        free(qkv); free(par); free(cosT); free(sinT); free(refQ); free(refK); free(refV); free(refP); free(refD);
    }

    /* 4. qw_gather_rows + qw_argmax_strided */
    {
        const uint32_t P = 16, N = 3, H = 64, lstride = 5008, n_classes = 5000;
        const uint32_t idx[3] = { 15, 2, 9 };
        float *in  = xmalloc((size_t)P * H * sizeof(float));
        float *ref = xmalloc((size_t)N * H * sizeof(float));
        for (size_t i = 0; i < (size_t)P * H; i++) in[i] = frand(3.0f);
        for (uint32_t i = 0; i < N; i++) memcpy(ref + i * H, in + idx[i] * H, H * sizeof(float));
        pk_mtl_buf bin, bidx, bout;
        pk_mtl_buf_alloc(c, &bin,  (size_t)P * H * sizeof(float));
        pk_mtl_buf_alloc(c, &bidx, N * sizeof(uint32_t));
        pk_mtl_buf_alloc(c, &bout, (size_t)N * H * sizeof(float));
        memcpy(bin.ptr,  in,  (size_t)P * H * sizeof(float));
        memcpy(bidx.ptr, idx, N * sizeof(uint32_t));
        struct { uint32_t N, H; } ga = { N, H };
        const pk_mtl_buf *gb[3] = { &bin, &bidx, &bout };
        pk_mtl_run_kernel(c, c->pso.qw_gather_rows, gb, NULL, 3, &ga, sizeof ga, N, 1, 1, 256, 1, 1);
        check_close("qw_gather_rows", (const float *)bout.ptr, ref, (size_t)N * H, 1e-6f, 1e-6f);
        pk_mtl_buf_free(c, &bin); pk_mtl_buf_free(c, &bidx); pk_mtl_buf_free(c, &bout);
        free(in); free(ref);

        float *lg = xmalloc((size_t)N * lstride * sizeof(float));
        uint32_t want[3] = { 4999, 100, 0 };
        for (size_t i = 0; i < (size_t)N * lstride; i++) lg[i] = frand(5.0f) - 10.0f;
        lg[0 * lstride + 4999] = 9.0f; lg[0 * lstride + 5003] = 999.0f; /* beyond n_classes must be ignored */
        lg[1 * lstride + 100]  = 8.0f; lg[1 * lstride + 200]  = 8.0f;   /* tie -> first wins */
        lg[2 * lstride + 0]    = 7.0f;
        pk_mtl_buf blg, bpr;
        pk_mtl_buf_alloc(c, &blg, (size_t)N * lstride * sizeof(float));
        pk_mtl_buf_alloc(c, &bpr, N * sizeof(uint32_t));
        memcpy(blg.ptr, lg, (size_t)N * lstride * sizeof(float));
        struct { uint32_t nr, ls, nc; } ama = { N, lstride, n_classes };
        const pk_mtl_buf *amb[2] = { &blg, &bpr };
        pk_mtl_run_kernel(c, c->pso.qw_argmax_strided, amb, NULL, 2, &ama, sizeof ama, N, 1, 1, 256, 1, 1);
        g_cases++;
        if (memcmp(bpr.ptr, want, sizeof want) != 0) {
            g_fail++; printf("FAIL qw_argmax_strided\n");
        }
        pk_mtl_buf_free(c, &blg); pk_mtl_buf_free(c, &bpr);
        free(lg);
    }
}

static void test_nax_flash(pk_mtl_ctx *c) {
    /* 1. cohere_attn_nax_dk96, dk128, dk160 + cohere_qknorm_rope_bf (batched B=2, uneven lengths) */
    const uint32_t co_dks[3] = { 96u, 128u, 160u };
    for (int ci = 0; ci < 3; ci++) {
        const uint32_t B = 2, Ts = 96, H = 2, dk = co_dks[ci], D = H * dk, S = 3u * D;
        const uint32_t lens[4] = { 45u, 73u, 0u, 0u };
        const float scale = 1.0f / sqrtf((float)dk), eps = 1e-6f;
        float *qkv = xmalloc((size_t)B * Ts * S * sizeof(float));
        uint16_t *qkv_bf = xmalloc((size_t)B * Ts * S * 2u);
        float *par = xmalloc((size_t)2u * dk * sizeof(float));
        float *cosr = xmalloc((size_t)Ts * (dk / 2u) * sizeof(float));
        float *sinr = xmalloc((size_t)Ts * (dk / 2u) * sizeof(float));
        float *ref_o = xmalloc((size_t)B * Ts * D * sizeof(float));

        for (size_t i = 0; i < (size_t)B * Ts * S; i++) {
            float v = frand(1.2f);
            qkv_bf[i] = f32_to_bf16(v);
            qkv[i] = bf16_to_f32(qkv_bf[i]);
        }
        for (uint32_t i = 0; i < 2u * dk; i++) par[i] = 0.8f + frand(0.3f);
        for (uint32_t t = 0; t < Ts; t++)
            for (uint32_t i = 0; i < dk / 2u; i++)
                pk_sincosf((float)t * (0.01f * (float)(i + 1u)), &sinr[t * (dk / 2u) + i], &cosr[t * (dk / 2u) + i]);

        /* CPU ref: QK-RMSNorm + RoPE + exact attention */
        for (uint32_t b = 0; b < B; b++) {
            uint32_t T = lens[b];
            for (uint32_t t = 0; t < T; t++) {
                for (uint32_t h = 0; h < H; h++) {
                    for (int is_k = 0; is_k < 2; is_k++) {
                        float *v = qkv + (size_t)(b * Ts + t) * S + (size_t)is_k * D + h * dk;
                        double ss = 0.0;
                        for (uint32_t d = 0; d < dk; d++) ss += (double)v[d] * v[d];
                        float inv = 1.0f / sqrtf((float)(ss / (double)dk) + eps);
                        const float *nw = par + (size_t)is_k * dk;
                        for (uint32_t d = 0; d < dk / 2u; d++) {
                            float a = v[d] * inv * nw[d];
                            float bb = v[d + dk / 2u] * inv * nw[d + dk / 2u];
                            float cc = cosr[t * (dk / 2u) + d], sn = sinr[t * (dk / 2u) + d];
                            v[d] = a * cc - bb * sn;
                            v[d + dk / 2u] = bb * cc + a * sn;
                        }
                    }
                }
            }
            for (uint32_t h = 0; h < H; h++) {
                for (uint32_t i = 0; i < T; i++) {
                    float *sc = xmalloc(T * sizeof(float));
                    float mx = -1e30f;
                    for (uint32_t j = 0; j < T; j++) {
                        float s = 0.0f;
                        const float *qi = qkv + (size_t)(b * Ts + i) * S + h * dk;
                        const float *kj = qkv + (size_t)(b * Ts + j) * S + D + h * dk;
                        for (uint32_t d = 0; d < dk; d++) s += qi[d] * kj[d];
                        sc[j] = s * scale;
                        if (sc[j] > mx) mx = sc[j];
                    }
                    float sm = 0.0f;
                    for (uint32_t j = 0; j < T; j++) { sc[j] = expf(sc[j] - mx); sm += sc[j]; }
                    float *oo = ref_o + (size_t)(b * Ts + i) * D + h * dk;
                    for (uint32_t d = 0; d < dk; d++) {
                        float acc = 0.0f;
                        for (uint32_t j = 0; j < T; j++)
                            acc += sc[j] * qkv[(size_t)(b * Ts + j) * S + 2u * D + h * dk + d];
                        oo[d] = acc / sm;
                    }
                    free(sc);
                }
            }
        }

        pk_mtl_buf bq, bpar, bcos, bsin, blen, bo;
        pk_mtl_buf_alloc(c, &bq,   (size_t)B * Ts * S * 2u);
        pk_mtl_buf_alloc(c, &bpar, (size_t)2u * dk * sizeof(float));
        pk_mtl_buf_alloc(c, &bcos, (size_t)Ts * (dk / 2u) * sizeof(float));
        pk_mtl_buf_alloc(c, &bsin, (size_t)Ts * (dk / 2u) * sizeof(float));
        pk_mtl_buf_alloc(c, &blen, sizeof lens);
        pk_mtl_buf_alloc(c, &bo,   (size_t)B * Ts * D * 2u);
        memcpy(bq.ptr, qkv_bf, (size_t)B * Ts * S * 2u);
        memcpy(bpar.ptr, par, (size_t)2u * dk * sizeof(float));
        memcpy(bcos.ptr, cosr, (size_t)Ts * (dk / 2u) * sizeof(float));
        memcpy(bsin.ptr, sinr, (size_t)Ts * (dk / 2u) * sizeof(float));
        memcpy(blen.ptr, lens, sizeof lens);
        memset(bo.ptr, 0x55, (size_t)B * Ts * D * 2u);

        struct { uint32_t Ts, S, H, dk, qn, kn; float eps; } qa = { Ts, S, H, dk, 0u, dk, eps };
        const pk_mtl_buf *qb[6] = { &bq, &bq, &bpar, &bcos, &bsin, &blen };
        const size_t qoff[6] = { 0u, (size_t)D * 2u, 0u, 0u, 0u, 0u };
        pk_mtl_run_kernel(c, c->pso.cohere_qknorm_rope_bf, qb, qoff, 6, &qa, sizeof qa, 2u * H, Ts, B, 128, 1, 1);

        struct { uint32_t Ts, D, S, H, dk; float sc; uint32_t obf; } aa = { Ts, D, S, H, dk, scale, 1u };
        const pk_mtl_buf *ab[5] = { &bq, &bq, &bq, &bo, &blen };
        const size_t aoff[5] = { 0u, (size_t)D * 2u, (size_t)(2u * D) * 2u, 0u, 0u };
        void *pso = dk == 96u ? c->pso.cohere_attn_nax_dk96
                  : (dk == 128u ? c->pso.cohere_attn_nax_dk128 : c->pso.cohere_attn_nax_dk160);
        pk_mtl_run_kernel(c, pso, ab, aoff, 5, &aa, sizeof aa, H, (Ts + 31u) / 32u, B, 64, 1, 1);

        char lbl[64];
        snprintf(lbl, sizeof lbl, "cohere_attn_nax_dk%u", dk);
        check_bf16_close(lbl, (const uint16_t *)bo.ptr, ref_o, (size_t)B * Ts * D, 1.5e-2f, 2.5e-2f);

        pk_mtl_buf_free(c, &bq); pk_mtl_buf_free(c, &bpar); pk_mtl_buf_free(c, &bcos);
        pk_mtl_buf_free(c, &bsin); pk_mtl_buf_free(c, &blen); pk_mtl_buf_free(c, &bo);
        free(qkv); free(qkv_bf); free(par); free(cosr); free(sinr); free(ref_o);
    }

    /* 2. rope_qk_bf + rope_attn_nax_dk64 (T=71) */
    {
        const uint32_t T = 71, H = 2, dk = 64, D = H * dk, S = 3u * D;
        const float scale = 1.0f / sqrtf((float)dk);
        float *qkv = xmalloc((size_t)T * S * sizeof(float));
        uint16_t *qkv_bf = xmalloc((size_t)T * S * 2u);
        float *cosr = xmalloc((size_t)T * 32u * sizeof(float));
        float *sinr = xmalloc((size_t)T * 32u * sizeof(float));
        float *ref_o = xmalloc((size_t)T * D * sizeof(float));
        for (size_t i = 0; i < (size_t)T * S; i++) { qkv_bf[i] = f32_to_bf16(frand(1.2f)); qkv[i] = bf16_to_f32(qkv_bf[i]); }
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t i = 0; i < 32u; i++)
                pk_sincosf((float)t * (0.01f * (float)(i + 1u)), &sinr[t * 32u + i], &cosr[t * 32u + i]);
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t h = 0; h < H; h++)
                for (int is_k = 0; is_k < 2; is_k++) {
                    float *v = qkv + (size_t)t * S + (size_t)is_k * D + h * dk;
                    for (uint32_t d = 0; d < 32u; d++) {
                        float a = v[d], b = v[d + 32u], cc = cosr[t * 32u + d], sn = sinr[t * 32u + d];
                        v[d] = a * cc - b * sn; v[d + 32u] = b * cc + a * sn;
                    }
                }
        for (uint32_t h = 0; h < H; h++)
            for (uint32_t i = 0; i < T; i++) {
                float sc[71], mx = -1e30f;
                for (uint32_t j = 0; j < T; j++) {
                    float s = 0.0f;
                    for (uint32_t d = 0; d < dk; d++) s += qkv[i * S + h * dk + d] * qkv[j * S + D + h * dk + d];
                    sc[j] = s * scale; if (sc[j] > mx) mx = sc[j];
                }
                float sm = 0.0f;
                for (uint32_t j = 0; j < T; j++) { sc[j] = expf(sc[j] - mx); sm += sc[j]; }
                for (uint32_t d = 0; d < dk; d++) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < T; j++) acc += sc[j] * qkv[j * S + 2u * D + h * dk + d];
                    ref_o[i * D + h * dk + d] = acc / sm;
                }
            }
        pk_mtl_buf bq, bcos, bsin, bo;
        pk_mtl_buf_alloc(c, &bq, (size_t)T * S * 2u);
        pk_mtl_buf_alloc(c, &bcos, (size_t)T * 32u * sizeof(float));
        pk_mtl_buf_alloc(c, &bsin, (size_t)T * 32u * sizeof(float));
        pk_mtl_buf_alloc(c, &bo, (size_t)T * D * 2u);
        memcpy(bq.ptr, qkv_bf, (size_t)T * S * 2u);
        memcpy(bcos.ptr, cosr, (size_t)T * 32u * sizeof(float));
        memcpy(bsin.ptr, sinr, (size_t)T * 32u * sizeof(float));
        struct { uint32_t T, S, H, dk; } rq = { T, S, H, dk };
        const pk_mtl_buf *rb[4] = { &bq, &bq, &bcos, &bsin };
        const size_t roff[4] = { 0u, (size_t)D * 2u, 0u, 0u };
        pk_mtl_run_kernel(c, c->pso.rope_qk_bf, rb, roff, 4, &rq, sizeof rq, H, (T + 7u) / 8u, 1, 128, 1, 1);
        struct { uint32_t T, D, S, H, dk; float sc; uint32_t obf; } ra = { T, D, S, H, dk, scale, 1u };
        const pk_mtl_buf *ab[4] = { &bq, &bq, &bq, &bo };
        const size_t aoff[4] = { 0u, (size_t)D * 2u, (size_t)(2u * D) * 2u, 0u };
        pk_mtl_run_kernel(c, c->pso.rope_attn_nax_dk64, ab, aoff, 4, &ra, sizeof ra, H, (T + 31u) / 32u, 1, 128, 1, 1);
        check_bf16_close("rope_attn_nax_dk64", (const uint16_t *)bo.ptr, ref_o, (size_t)T * D, 1.5e-2f, 2.5e-2f);
        pk_mtl_buf_free(c, &bq); pk_mtl_buf_free(c, &bcos); pk_mtl_buf_free(c, &bsin); pk_mtl_buf_free(c, &bo);
        free(qkv); free(qkv_bf); free(cosr); free(sinr); free(ref_o);
    }

    /* 3. rel_attn_nax_dk128 (B=2, T_stride=96, Lens={41, 89}) */
    {
        const uint32_t B = 2, Ts = 96, H = 2, dk = 128, D = H * dk, S = 3u * D, Rpos = 2u * Ts - 1u;
        const uint32_t lens[4] = { 41u, 89u, 0u, 0u };
        const float scale = 1.0f / sqrtf((float)dk);
        float *qkv = xmalloc((size_t)B * Ts * S * sizeof(float));
        uint16_t *qkv_bf = xmalloc((size_t)B * Ts * S * 2u);
        float *P = xmalloc((size_t)(Rpos + 32u) * D * sizeof(float));
        uint16_t *P_bf = xmalloc((size_t)(Rpos + 32u) * D * 2u);
        float *par = xmalloc((size_t)2u * D * sizeof(float));
        float *ref_o = xmalloc((size_t)B * Ts * D * sizeof(float));
        for (size_t i = 0; i < (size_t)B * Ts * S; i++) { qkv_bf[i] = f32_to_bf16(frand(1.0f)); qkv[i] = bf16_to_f32(qkv_bf[i]); }
        for (size_t i = 0; i < (size_t)Rpos * D; i++) { P_bf[i] = f32_to_bf16(frand(0.6f)); P[i] = bf16_to_f32(P_bf[i]); }
        for (uint32_t i = 0; i < 2u * D; i++) par[i] = frand(0.4f);

        for (uint32_t b = 0; b < B; b++) {
            uint32_t T = lens[b];
            for (uint32_t h = 0; h < H; h++) {
                for (uint32_t i = 0; i < T; i++) {
                    float sc[96], mx = -1e30f;
                    const float *qi = qkv + (size_t)(b * Ts + i) * S + h * dk;
                    const float *bu = par + h * dk, *bv = par + D + h * dk;
                    for (uint32_t j = 0; j < T; j++) {
                        const float *kj = qkv + (size_t)(b * Ts + j) * S + D + h * dk;
                        uint32_t pr = Ts - 1u - i + j;
                        const float *pj = P + (size_t)pr * D + h * dk;
                        float s = 0.0f;
                        for (uint32_t d = 0; d < dk; d++) s += (qi[d] + bu[d]) * kj[d] + (qi[d] + bv[d]) * pj[d];
                        sc[j] = s * scale; if (sc[j] > mx) mx = sc[j];
                    }
                    float sm = 0.0f;
                    for (uint32_t j = 0; j < T; j++) { sc[j] = expf(sc[j] - mx); sm += sc[j]; }
                    for (uint32_t d = 0; d < dk; d++) {
                        float acc = 0.0f;
                        for (uint32_t j = 0; j < T; j++) acc += sc[j] * qkv[(size_t)(b * Ts + j) * S + 2u * D + h * dk + d];
                        ref_o[(size_t)(b * Ts + i) * D + h * dk + d] = acc / sm;
                    }
                }
            }
        }
        pk_mtl_buf bq, bp, bpar, blen, bo;
        pk_mtl_buf_alloc(c, &bq, (size_t)B * Ts * S * 2u);
        pk_mtl_buf_alloc(c, &bp, (size_t)(Rpos + 32u) * D * 2u);
        pk_mtl_buf_alloc(c, &bpar, (size_t)2u * D * sizeof(float));
        pk_mtl_buf_alloc(c, &blen, sizeof lens);
        pk_mtl_buf_alloc(c, &bo, (size_t)B * Ts * D * 2u);
        memcpy(bq.ptr, qkv_bf, (size_t)B * Ts * S * 2u);
        memcpy(bp.ptr, P_bf, (size_t)(Rpos + 32u) * D * 2u);
        memcpy(bpar.ptr, par, (size_t)2u * D * sizeof(float));
        memcpy(blen.ptr, lens, sizeof lens);
        memset(bo.ptr, 0x55, (size_t)B * Ts * D * 2u);
        struct { uint32_t Ts, D, S, H, dk, bu, bv; float sc; uint32_t obf; } ra = { Ts, D, S, H, dk, 0u, D, scale, 1u };
        const pk_mtl_buf *ab[7] = { &bq, &bq, &bq, &bp, &bpar, &bo, &blen };
        const size_t aoff[7] = { 0u, (size_t)D * 2u, (size_t)(2u * D) * 2u, 0u, 0u, 0u, 0u };
        pk_mtl_run_kernel(c, c->pso.rel_attn_nax_dk128, ab, aoff, 7, &ra, sizeof ra, H, Ts / 32u, B, 128, 1, 1);
        check_bf16_close("rel_attn_nax_dk128", (const uint16_t *)bo.ptr, ref_o, (size_t)B * Ts * D, 1.5e-2f, 2.5e-2f);
        pk_mtl_buf_free(c, &bq); pk_mtl_buf_free(c, &bp); pk_mtl_buf_free(c, &bpar);
        pk_mtl_buf_free(c, &blen); pk_mtl_buf_free(c, &bo);
        free(qkv); free(qkv_bf); free(P); free(P_bf); free(par); free(ref_o);
    }

    /* 4. ga_qkv_rope_bf + ga_attn_nax_dk64 (B=2, T_stride=96, Lens={53, 81}) */
    {
        const uint32_t B = 2, Ts = 96, H = 2, dk = 64, D = H * dk;
        const uint32_t lens[4] = { 53u, 81u, 0u, 0u };
        const float scale = 1.0f / sqrtf((float)dk);
        float *qk = xmalloc((size_t)B * Ts * 2u * D * sizeof(float));
        float *vg = xmalloc((size_t)B * Ts * 3u * D * sizeof(float));
        uint16_t *qk_bf = xmalloc((size_t)B * Ts * 2u * D * 2u);
        uint16_t *vg_bf = xmalloc((size_t)B * Ts * 3u * D * 2u);
        float *cosr = xmalloc((size_t)Ts * 32u * sizeof(float));
        float *sinr = xmalloc((size_t)Ts * 32u * sizeof(float));
        float *ref_o = xmalloc((size_t)B * Ts * D * sizeof(float));
        for (size_t i = 0; i < (size_t)B * Ts * 2u * D; i++) { qk_bf[i] = f32_to_bf16(frand(1.2f)); qk[i] = bf16_to_f32(qk_bf[i]); }
        for (size_t i = 0; i < (size_t)B * Ts * 3u * D; i++) { vg_bf[i] = f32_to_bf16(frand(1.2f)); vg[i] = bf16_to_f32(vg_bf[i]); }
        for (uint32_t t = 0; t < Ts; t++)
            for (uint32_t d = 0; d < 32u; d++)
                pk_sincosf((float)t * (0.01f * (float)(d + 1u)), &sinr[t * 32u + d], &cosr[t * 32u + d]);
        for (uint32_t b = 0; b < B; b++) {
            uint32_t T = lens[b];
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t h = 0; h < H; h++)
                    for (uint32_t d = 0; d < 32u; d++) {
                        float cc = cosr[t * 32u + d], sn = sinr[t * 32u + d];
                        size_t qoff = (size_t)(b * Ts + t) * 2u * D + h * dk + 2u * d;
                        float q0 = qk[qoff], q1 = qk[qoff + 1u];
                        qk[qoff] = q0 * cc - q1 * sn; qk[qoff + 1u] = q0 * sn + q1 * cc;
                        float k0 = qk[qoff + D], k1 = qk[qoff + D + 1u];
                        qk[qoff + D] = k0 * cc - k1 * sn; qk[qoff + D + 1u] = k0 * sn + k1 * cc;
                        size_t voff = (size_t)(b * Ts + t) * 3u * D + h * dk + 2u * d;
                        vg[voff]      *= pk_sigmoidf(vg[voff + D]);
                        vg[voff + 1u] *= pk_sigmoidf(vg[voff + D + 1u]);
                    }
            for (uint32_t h = 0; h < H; h++)
                for (uint32_t i = 0; i < T; i++) {
                    float sc[96], mx = -1e30f;
                    for (uint32_t j = 0; j < T; j++) {
                        float s = 0.0f;
                        for (uint32_t d = 0; d < dk; d++)
                            s += qk[(size_t)(b * Ts + i) * 2u * D + h * dk + d]
                               * qk[(size_t)(b * Ts + j) * 2u * D + D + h * dk + d];
                        sc[j] = s * scale; if (sc[j] > mx) mx = sc[j];
                    }
                    float sm = 0.0f;
                    for (uint32_t j = 0; j < T; j++) { sc[j] = expf(sc[j] - mx); sm += sc[j]; }
                    for (uint32_t d = 0; d < dk; d++) {
                        float acc = 0.0f;
                        for (uint32_t j = 0; j < T; j++)
                            acc += sc[j] * vg[(size_t)(b * Ts + j) * 3u * D + h * dk + d];
                        float go = vg[(size_t)(b * Ts + i) * 3u * D + 2u * D + h * dk + d];
                        ref_o[(size_t)(b * Ts + i) * D + h * dk + d] = (acc / sm) * pk_sigmoidf(go);
                    }
                }
        }
        pk_mtl_buf bqk, bvg, bcos, bsin, blen, bo;
        pk_mtl_buf_alloc(c, &bqk, (size_t)B * Ts * 2u * D * 2u);
        pk_mtl_buf_alloc(c, &bvg, (size_t)B * Ts * 3u * D * 2u);
        pk_mtl_buf_alloc(c, &bcos, (size_t)Ts * 32u * sizeof(float));
        pk_mtl_buf_alloc(c, &bsin, (size_t)Ts * 32u * sizeof(float));
        pk_mtl_buf_alloc(c, &blen, sizeof lens);
        pk_mtl_buf_alloc(c, &bo, (size_t)B * Ts * D * 2u);
        memcpy(bqk.ptr, qk_bf, (size_t)B * Ts * 2u * D * 2u);
        memcpy(bvg.ptr, vg_bf, (size_t)B * Ts * 3u * D * 2u);
        memcpy(bcos.ptr, cosr, (size_t)Ts * 32u * sizeof(float));
        memcpy(bsin.ptr, sinr, (size_t)Ts * 32u * sizeof(float));
        memcpy(blen.ptr, lens, sizeof lens);
        memset(bo.ptr, 0x55, (size_t)B * Ts * D * 2u);
        struct { uint32_t Ts, D, H, dk; } qa = { Ts, D, H, dk };
        const pk_mtl_buf *qb[5] = { &bqk, &bvg, &bcos, &bsin, &blen };
        pk_mtl_run_kernel(c, c->pso.ga_qkv_rope_bf, qb, NULL, 5, &qa, sizeof qa, H, Ts / 4u, B, 256, 1, 1);
        struct { uint32_t Ts, D, H, dk; float sc; uint32_t obf; } aa = { Ts, D, H, dk, scale, 1u };
        const pk_mtl_buf *ab[4] = { &bqk, &bvg, &bo, &blen };
        pk_mtl_run_kernel(c, c->pso.ga_attn_nax_dk64, ab, NULL, 4, &aa, sizeof aa, H, Ts / 32u, B, 128, 1, 1);
        check_bf16_close("ga_attn_nax_dk64", (const uint16_t *)bo.ptr, ref_o, (size_t)B * Ts * D, 1.5e-2f, 2.5e-2f);
        pk_mtl_buf_free(c, &bqk); pk_mtl_buf_free(c, &bvg); pk_mtl_buf_free(c, &bcos);
        pk_mtl_buf_free(c, &bsin); pk_mtl_buf_free(c, &blen); pk_mtl_buf_free(c, &bo);
        free(qk); free(vg); free(qk_bf); free(vg_bf); free(cosr); free(sinr); free(ref_o);
    }

    /* 5. qw_enc_attn_nax_dk64 (A=95, W=39) + qw_prefill_kv_store_bf & qw_prefill_attn_nax_dk128 (P=71, QH=4, KH=2) */
    {
        const uint32_t A = 95, W = 39, H = 2, dk = 64, D = H * dk, S = 3u * D;
        const float scale = 1.0f / sqrtf(64.0f);
        float *qkv = xmalloc((size_t)A * S * sizeof(float));
        uint16_t *qkv_bf = xmalloc((size_t)A * S * 2u);
        float *ref_o = xmalloc((size_t)A * D * sizeof(float));
        for (size_t i = 0; i < (size_t)A * S; i++) { qkv_bf[i] = f32_to_bf16(frand(1.2f)); qkv[i] = bf16_to_f32(qkv_bf[i]); }
        for (uint32_t ws = 0; ws < A; ws += W) {
            uint32_t wl = (A - ws < W) ? (A - ws) : W;
            for (uint32_t h = 0; h < H; h++)
                for (uint32_t i = 0; i < wl; i++) {
                    float sc[39], mx = -1e30f;
                    for (uint32_t j = 0; j < wl; j++) {
                        float s = 0.0f;
                        for (uint32_t d = 0; d < dk; d++) s += qkv[(ws + i) * S + h * dk + d] * qkv[(ws + j) * S + D + h * dk + d];
                        sc[j] = s * scale; if (sc[j] > mx) mx = sc[j];
                    }
                    float sm = 0.0f;
                    for (uint32_t j = 0; j < wl; j++) { sc[j] = expf(sc[j] - mx); sm += sc[j]; }
                    for (uint32_t d = 0; d < dk; d++) {
                        float acc = 0.0f;
                        for (uint32_t j = 0; j < wl; j++) acc += sc[j] * qkv[(ws + j) * S + 2u * D + h * dk + d];
                        ref_o[(ws + i) * D + h * dk + d] = acc / sm;
                    }
                }
        }
        pk_mtl_buf bq, bo;
        pk_mtl_buf_alloc(c, &bq, (size_t)A * S * 2u);
        pk_mtl_buf_alloc(c, &bo, (size_t)A * D * 2u);
        memcpy(bq.ptr, qkv_bf, (size_t)A * S * 2u);
        struct { uint32_t A, D, S, W; float sc; uint32_t obf; } aa = { A, D, S, W, scale, 1u };
        const pk_mtl_buf *ab[4] = { &bq, &bq, &bq, &bo };
        const size_t aoff[4] = { 0u, (size_t)D * 2u, (size_t)(2u * D) * 2u, 0u };
        pk_mtl_run_kernel(c, c->pso.qw_enc_attn_nax_dk64, ab, aoff, 4, &aa, sizeof aa, H, (W + 31u) / 32u, (A + W - 1u) / W, 128, 1, 1);
        check_bf16_close("qw_enc_attn_nax_dk64", (const uint16_t *)bo.ptr, ref_o, (size_t)A * D, 1.5e-2f, 2.5e-2f);
        pk_mtl_buf_free(c, &bq); pk_mtl_buf_free(c, &bo);
        free(qkv); free(qkv_bf); free(ref_o);
    }

    {
        const uint32_t P = 71, QH = 4, KH = 2, HD = 128, Q = QH * HD, KV = KH * HD, S = Q + 2u * KV;
        const float scale = 1.0f / sqrtf(128.0f), eps = 1e-6f;
        float *qkv = xmalloc((size_t)P * S * sizeof(float));
        float *par = xmalloc(2u * HD * sizeof(float));
        float *cosr = xmalloc((size_t)P * 64u * sizeof(float));
        float *sinr = xmalloc((size_t)P * 64u * sizeof(float));
        float *ref_o = xmalloc((size_t)P * Q * sizeof(float));
        for (size_t i = 0; i < (size_t)P * S; i++) qkv[i] = frand(1.2f);
        for (uint32_t i = 0; i < 2u * HD; i++) par[i] = 0.8f + frand(0.3f);
        for (uint32_t t = 0; t < P; t++)
            for (uint32_t d = 0; d < 64u; d++)
                pk_sincosf((float)t * (0.01f * (float)(d + 1u)), &sinr[t * 64u + d], &cosr[t * 64u + d]);

        float *rot = xmalloc((size_t)P * S * sizeof(float));
        memcpy(rot, qkv, (size_t)P * S * sizeof(float));
        for (uint32_t t = 0; t < P; t++) {
            for (uint32_t h = 0; h < QH + KH; h++) {
                int is_k = h >= QH;
                uint32_t hh = is_k ? (h - QH) : h;
                float *v = rot + (size_t)t * S + (is_k ? Q : 0u) + hh * HD;
                double ss = 0.0;
                for (uint32_t d = 0; d < HD; d++) ss += (double)v[d] * v[d];
                float inv = 1.0f / sqrtf((float)(ss / 128.0) + eps);
                const float *nw = par + (is_k ? HD : 0u);
                for (uint32_t d = 0; d < 64u; d++) {
                    float a = v[d] * inv * nw[d], b = v[d + 64u] * inv * nw[d + 64u];
                    float cc = cosr[t * 64u + d], sn = sinr[t * 64u + d];
                    v[d] = a * cc - b * sn; v[d + 64u] = b * cc + a * sn;
                }
            }
        }
        for (uint32_t qh = 0; qh < QH; qh++) {
            uint32_t kh = qh / (QH / KH);
            for (uint32_t i = 0; i < P; i++) {
                float sc[71], mx = -1e30f;
                for (uint32_t j = 0; j <= i; j++) {
                    float s = 0.0f;
                    for (uint32_t d = 0; d < HD; d++)
                        s += rot[i * S + qh * HD + d] * rot[j * S + Q + kh * HD + d];
                    sc[j] = s * scale; if (sc[j] > mx) mx = sc[j];
                }
                float sm = 0.0f;
                for (uint32_t j = 0; j <= i; j++) { sc[j] = expf(sc[j] - mx); sm += sc[j]; }
                for (uint32_t d = 0; d < HD; d++) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j <= i; j++) acc += sc[j] * rot[j * S + Q + KV + kh * HD + d];
                    ref_o[i * Q + qh * HD + d] = acc / sm;
                }
            }
        }
        pk_mtl_buf bq, bqbf, bsk, bsks, bsv, bsvs, bpar, bcos, bsin, bo;
        pk_mtl_buf_alloc(c, &bq, (size_t)P * S * sizeof(float));
        pk_mtl_buf_alloc(c, &bqbf, (size_t)P * S * 2u);
        pk_mtl_buf_alloc(c, &bsk, 64); pk_mtl_buf_alloc(c, &bsks, 64);
        pk_mtl_buf_alloc(c, &bsv, 64); pk_mtl_buf_alloc(c, &bsvs, 64);
        pk_mtl_buf_alloc(c, &bpar, 2u * HD * sizeof(float));
        pk_mtl_buf_alloc(c, &bcos, (size_t)P * 64u * sizeof(float));
        pk_mtl_buf_alloc(c, &bsin, (size_t)P * 64u * sizeof(float));
        pk_mtl_buf_alloc(c, &bo, (size_t)P * Q * 2u);
        memcpy(bq.ptr, qkv, (size_t)P * S * sizeof(float));
        memcpy(bpar.ptr, par, 2u * HD * sizeof(float));
        memcpy(bcos.ptr, cosr, (size_t)P * 64u * sizeof(float));
        memcpy(bsin.ptr, sinr, (size_t)P * 64u * sizeof(float));
        struct { uint32_t P, slot, l, dl, QH, KH, mt, p0, qn, kn, skv; float eps; } ka = {
            P, 0u, 0u, 1u, QH, KH, P, 0u, 0u, HD, 0u, eps
        };
        const pk_mtl_buf *kb[9] = { &bq, &bqbf, &bsk, &bsks, &bsv, &bsvs, &bpar, &bcos, &bsin };
        pk_mtl_run_kernel(c, c->pso.qw_prefill_kv_store_bf, kb, NULL, 9, &ka, sizeof ka, QH + KH, P, 1, 32, 1, 1);
        struct { uint32_t T, QH, KH; float sc; uint32_t obf; } aa = { P, QH, KH, scale, 1u };
        const pk_mtl_buf *ab[2] = { &bqbf, &bo };
        pk_mtl_run_kernel(c, c->pso.qw_prefill_attn_nax_dk128, ab, NULL, 2, &aa, sizeof aa, QH, (P + 31u) / 32u, 1, 64, 1, 1);
        check_bf16_close("qw_prefill_attn_nax_dk128", (const uint16_t *)bo.ptr, ref_o, (size_t)P * Q, 1.5e-2f, 2.5e-2f);
        pk_mtl_buf_free(c, &bq); pk_mtl_buf_free(c, &bqbf); pk_mtl_buf_free(c, &bsk); pk_mtl_buf_free(c, &bsks);
        pk_mtl_buf_free(c, &bsv); pk_mtl_buf_free(c, &bsvs); pk_mtl_buf_free(c, &bpar);
        pk_mtl_buf_free(c, &bcos); pk_mtl_buf_free(c, &bsin); pk_mtl_buf_free(c, &bo);
        free(qkv); free(rot); free(par); free(cosr); free(sinr); free(ref_o);
    }
}

int main(void) {
    pk_gpu_info info;
    pk_mtl_ctx *c = pk_mtl_acquire(1, &info);
    if (!c) {
        /* a device that is there and gave no context: its kernels did not
         * compile, or its arithmetic is wrong */
        if (info.device[0]) {
            printf("mtlcheck: FAILED on %s: %s\n", info.device, info.reason);
            return 1;
        }
        printf("mtlcheck: no Metal 4 device (%s) - skipped\n", info.reason);
        return 0;
    }

    test_unpack_q8();
    test_cast(c);
    test_gemm(c);
    /* Split-K NAX GEMM (16x16 + deterministic reduce) */
    {
        const struct { uint32_t R, K, T, sk, flags; } sc[] = {
            {  64, 1024,  2, 4, 0 },
            { 128, 1024,  7, 4, 1 | 2 },
            {  96, 1536, 15, 6, 1 | 8 },
            {  64, 2048, 16, 8, 2 },
            { 128, 1024, 16, 2, 1 | 16 | 32 },
        };
        for (size_t ci = 0; ci < sizeof sc / sizeof sc[0]; ci++) {
            uint32_t R = sc[ci].R, K = sc[ci].K, T = sc[ci].T, sk = sc[ci].sk, fl = sc[ci].flags;
            int out_bf = (fl & 32u) != 0u;
            int8_t   *wq   = xmalloc((size_t)R * K);
            float    *F    = xmalloc((size_t)R * 2u * sizeof(float));
            uint16_t *abf  = xmalloc((size_t)T * K * 2u);
            float    *init = xmalloc((size_t)T * R * sizeof(float));
            float    *ref  = xmalloc((size_t)T * R * sizeof(float));
            for (size_t i = 0; i < (size_t)R * K; i++) wq[i] = (int8_t)((int)(rnd32() % 255u) - 127);
            for (uint32_t i = 0; i < R; i++) { F[i] = frand(0.05f); F[R + i] = frand(0.5f); }
            for (size_t i = 0; i < (size_t)T * K; i++) abf[i] = f32_to_bf16(frand(2.0f));
            for (size_t i = 0; i < (size_t)T * R; i++) init[i] = frand(1.0f);
            uint32_t amode = flags_to_act(fl);
            for (uint32_t t = 0; t < T; t++) {
                for (uint32_t r = 0; r < R; r++) {
                    float acc = 0.0f;
                    for (uint32_t k = 0; k < K; k++)
                        acc += (float)wq[(size_t)r * K + k] * bf16_to_f32(abf[(size_t)t * K + k]);
                    float v = acc * F[r];
                    if (fl & 1u) v += F[R + r];
                    if (amode)   v = ref_act(v, amode);
                    if (!out_bf && (fl & 2u)) v += init[(size_t)t * R + r];
                    ref[(size_t)t * R + r] = v;
                }
            }
            pk_mtl_buf bw, bf, ba, bp, bof, bobf;
            pk_mtl_buf_alloc(c, &bw,   (size_t)R * K);
            pk_mtl_buf_alloc(c, &bf,   (size_t)R * 2u * sizeof(float));
            pk_mtl_buf_alloc(c, &ba,   (size_t)T * K * 2u);
            pk_mtl_buf_alloc(c, &bp,   (size_t)sk * T * R * sizeof(float));
            pk_mtl_buf_alloc(c, &bof,  (size_t)T * R * sizeof(float));
            pk_mtl_buf_alloc(c, &bobf, (size_t)T * R * 2u);
            memcpy(bw.ptr,  wq,   (size_t)R * K);
            memcpy(bf.ptr,  F,    (size_t)R * 2u * sizeof(float));
            memcpy(ba.ptr,  abf,  (size_t)T * K * 2u);
            memcpy(bof.ptr, init, (size_t)T * R * sizeof(float));
            struct {
                uint32_t R, K, T, os, w_off, w_off_hi, ws_off, bias_off, flags, sk, k_chunk;
            } sa = { R, K, T, R, 0u, 0u, 0u, R, fl, sk, K / sk };
            const pk_mtl_buf *b1[3] = { &bw, &ba, &bp };
            const pk_mtl_buf *b2[4] = { &bp, &bf, &bof, &bobf };
            pk_mtl_run_kernel(c, c->pso.gemm_w8_bf16_splitk_16x16, b1, NULL, 3, &sa, sizeof sa,
                              R / 16u, 1, sk, 32, 1, 1);
            pk_mtl_run_kernel(c, c->pso.gemm_w8_bf16_splitk_reduce, b2, NULL, 4, &sa, sizeof sa,
                              (T * R + 255u) / 256u, 1, 1, 256, 1, 1);
            char lbl[96];
            snprintf(lbl, sizeof lbl, "gemm_splitk[%zu] %ux%ux%u sk=%u f=%u", ci, R, K, T, sk, fl);
            if (out_bf) check_bf16_close(lbl, (const uint16_t *)bobf.ptr, ref, (size_t)T * R, 5e-4f, 8e-3f);
            else        check_close(lbl, (const float *)bof.ptr, ref, (size_t)T * R, 5e-4f, 5e-4f);
            pk_mtl_buf_free(c, &bw); pk_mtl_buf_free(c, &bf); pk_mtl_buf_free(c, &ba);
            pk_mtl_buf_free(c, &bp); pk_mtl_buf_free(c, &bof); pk_mtl_buf_free(c, &bobf);
            free(wq); free(F); free(abf); free(init); free(ref);
        }
    }
    test_layernorm(c);
    test_conv3x3s2(c);
    test_conv_glu_dw(c);
    test_diar_and_swiglu(c);
    test_rope_and_qknorm(c);
    test_attention(c);
    test_cohere_dec(c);
    test_gigaam(c);
    test_qwen(c);
    test_nax_flash(c);

    if (g_fail) {
        printf("mtlcheck: FAILED (%d/%d checks failed on %s)\n", g_fail, g_cases, info.device);
        return 1;
    }
    printf("mtlcheck: %d kernel checks match ref on %s (%s)\n", g_cases, info.device, info.driver);
    return 0;
}
#endif
