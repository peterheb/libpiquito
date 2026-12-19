/* CUDA compute kernel unit test suite: verifies every PTX 7.0 kernel in
 * gpu/cuda/ directly against backend/ref on normal and edge shapes.
 *
 * Skips cleanly when built without PK_CUDA or on a host without a compatible
 * NVIDIA CUDA driver. Exits non-zero if any kernel check fails.
 */
#include "kernels.h"
#include "pkf.h"
#include "vmath.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PK_CUDA
int main(void) {
    printf("cucheck: built without CUDA support - skipped\n");
    return 0;
}
#else

#include "cu_internal.h"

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
    if (!p) { fprintf(stderr, "cucheck: OOM (%zu)\n", n); exit(2); }
    return p;
}

static int g_fail  = 0;
static int g_cases = 0;
static const pk_kernels *kr;

static void check_exact(const char *what, const void *got, const void *ref, size_t bytes) {
    g_cases++;
    if (memcmp(got, ref, bytes) != 0) {
        g_fail++;
        const unsigned char *a = got, *b = ref;
        size_t pos = 0;
        while (pos < bytes && a[pos] == b[pos]) pos++;
        printf("FAIL %s: first byte diff at %zu (got 0x%02x ref 0x%02x)\n", what, pos, a[pos], b[pos]);
    }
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

static float ref_act(float x, uint32_t act) {
    if (act == 1u) return x > 0.0f ? x : 0.0f;
    if (act == 2u) return x * pk_sigmoidf(x);
    if (act == 3u) return x * 0.5f * (1.0f + pk_erff(x * PK_SQRT1_2F));
    return x;
}

/* ----------------------------------------------------- GEMM (T1 & T2) --- */

static void test_gemm(pk_cu_ctx *c) {
    const struct { uint32_t R, K, T, os_extra, flags; } cases[] = {
        { 16,   32,   1,  0, 0 },
        { 48,   64,  17,  0, 1 },
        { 64,   64,  64, 16, 3 },
        { 80,  128,  65,  0, 1 | 4 },
        { 192, 576,  33,  0, 1 | 8 },
        { 128, 256,  19,  0, 1 | 16 },
        { 512, 1024, 37,  0, 2 },
        { 144,  32,  41, 16, 3 },
        { 256, 128,  73,  0, 1 },
        { 64,  4096, 17,  0, 1 },
    };
    const size_t nc = sizeof cases / sizeof cases[0];

    for (size_t ci = 0; ci < nc; ci++) {
        uint32_t R = cases[ci].R, K = cases[ci].K, T = cases[ci].T;
        uint32_t os = R + cases[ci].os_extra, flags = cases[ci].flags;
        uint32_t nb = K / 32u;

        int8_t *wq   = xmalloc((size_t)R * K);
        float  *ws   = xmalloc(R * sizeof(float));
        float  *bias = xmalloc(R * sizeof(float));
        float  *F    = xmalloc((size_t)R * 2u * sizeof(float));
        float  *x    = xmalloc((size_t)T * K * sizeof(float));
        int8_t *aq   = xmalloc((size_t)T * K);
        float  *ad   = xmalloc((size_t)T * nb * sizeof(float));
        float  *init = xmalloc((size_t)T * os * sizeof(float));
        float  *ref  = xmalloc((size_t)T * os * sizeof(float));
        float  *got  = xmalloc((size_t)T * os * sizeof(float));

        for (size_t i = 0; i < (size_t)R * K; i++) wq[i] = (int8_t)((int)(rnd32() % 255u) - 127);
        for (uint32_t i = 0; i < R; i++) { ws[i] = frand(0.05f); bias[i] = frand(0.5f); }
        if (flags & 4u)  /* ReLU: NaN to 0, as ref */
            bias[3] = NAN;
        memcpy(F, ws, R * sizeof(float));
        memcpy(F + R, bias, R * sizeof(float));
        for (size_t i = 0; i < (size_t)T * K; i++) x[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)T * os; i++) init[i] = frand(1.0f);

        pk_act act = { aq, ad, K, 32u, T };
        kr->quantize(&act, x, K);

        memcpy(ref, init, (size_t)T * os * sizeof(float));
        kr->gemm_q8(ref, os, wq, ws, (flags & 1u) ? bias : NULL, R, &act, (flags & 2u) != 0);
        uint32_t amode = (flags & 4u) ? 1u : (flags & 8u) ? 2u : (flags & 16u) ? 3u : 0u;
        if (amode) {
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t r = 0; r < R; r++)
                    ref[t * os + r] = ref_act(ref[t * os + r], amode);
        }

        pk_cu_buf bw, bf, baq, bad, bout;
        pk_cu_buf_alloc(c, &bw,   (size_t)R * K);
        pk_cu_buf_alloc(c, &bf,   (size_t)R * 2u * sizeof(float));
        pk_cu_buf_alloc(c, &baq,  (size_t)T * K);
        pk_cu_buf_alloc(c, &bad,  (size_t)T * nb * sizeof(float));
        pk_cu_buf_alloc(c, &bout, (size_t)T * os * sizeof(float));
        pk_cu_upload(c, bw.ptr,  wq, (size_t)R * K);
        pk_cu_upload(c, bf.ptr,  F,  (size_t)R * 2u * sizeof(float));
        pk_cu_upload(c, baq.ptr, aq, (size_t)T * K);
        pk_cu_upload(c, bad.ptr, ad, (size_t)T * nb * sizeof(float));

        const struct { const char *name; CUfunction fn; uint32_t gx, gy, bs; } variants[] = {
            { "gemm_mma_64x32", c->fn.gemm_q8_mma_64x32,  (R + 63u) / 64u,  (T + 31u) / 32u, 128u },
            { "gemm_mma_128x64",c->fn.gemm_q8_mma_128x64, (R + 127u) / 128u,(T + 63u) / 64u, 128u },
        };
        for (size_t vi = 0; vi < sizeof variants / sizeof variants[0]; vi++) {
            pk_cu_upload(c, bout.ptr, init, (size_t)T * os * sizeof(float));
            uint32_t w_off = 0, ws_off = 0, b_off = R;
            void *params[13] = {
                &bw.ptr, &bf.ptr, &baq.ptr, &bad.ptr, &bout.ptr,
                &R, &K, &T, &os, &w_off, &ws_off, &b_off, &flags
            };
            CUresult cr = c->cuLaunchKernel(variants[vi].fn,
                                            variants[vi].gx, variants[vi].gy, 1,
                                            variants[vi].bs, 1, 1, 0, c->xfer_stream, params, NULL);
            if (cr != CUDA_SUCCESS || pk_cu_stream_sync(c, c->xfer_stream) != 0) {
                printf("FAIL %s[%zu]: launch/sync failed (%d)\n", variants[vi].name, ci, (int)cr);
                g_fail++;
                continue;
            }
            pk_cu_download(c, got, bout.ptr, (size_t)T * os * sizeof(float));
            char lbl[96];
            snprintf(lbl, sizeof lbl, "%s[%zu] %ux%ux%u f=%u", variants[vi].name, ci, R, K, T, flags);
            check_exact(lbl, got, ref, (size_t)T * os * sizeof(float));
        }
        if (c->fn.gemm_q8_mma_16x16_sk4 && K >= 128u && (R & 15u) == 0u) {
            pk_cu_upload(c, bout.ptr, init, (size_t)T * os * sizeof(float));
            uint32_t w_off = 0, ws_off = 0, b_off = R;
            void *params[13] = {
                &bw.ptr, &bf.ptr, &baq.ptr, &bad.ptr, &bout.ptr,
                &R, &K, &T, &os, &w_off, &ws_off, &b_off, &flags
            };
            CUresult cr = c->cuLaunchKernel(c->fn.gemm_q8_mma_16x16_sk4,
                                            R / 16u, (T + 15u) / 16u, 1,
                                            128, 1, 1, 0, c->xfer_stream, params, NULL);
            if (cr != CUDA_SUCCESS || pk_cu_stream_sync(c, c->xfer_stream) != 0) {
                printf("FAIL gemm_mma_16x16_sk4[%zu]: launch/sync failed (%d)\n", ci, (int)cr);
                g_fail++;
            } else {
                pk_cu_download(c, got, bout.ptr, (size_t)T * os * sizeof(float));
                char lbl[96];
                snprintf(lbl, sizeof lbl, "gemm_mma_16x16_sk4[%zu] %ux%ux%u f=%u", ci, R, K, T, flags);
                check_close(lbl, got, ref, (size_t)T * os, 5e-4f, 2e-3f);
            }
        }

        pk_cu_buf_free(c, &bw); pk_cu_buf_free(c, &bf);
        pk_cu_buf_free(c, &baq); pk_cu_buf_free(c, &bad); pk_cu_buf_free(c, &bout);
        free(wq); free(ws); free(bias); free(F); free(x);
        free(aq); free(ad); free(init); free(ref); free(got);
    }
}

/* ----------------------------------------------------- quant_q8 --- */

static void test_quant(pk_cu_ctx *c) {
    const uint32_t T = 37, N = 512, nb = N / 32u;
    float  *x    = xmalloc((size_t)T * N * sizeof(float));
    float  *xa   = xmalloc((size_t)T * N * sizeof(float));
    int8_t *refq = xmalloc((size_t)T * N);
    float  *refd = xmalloc((size_t)T * nb * sizeof(float));
    int8_t *gotq = xmalloc((size_t)T * N);
    float  *gotd = xmalloc((size_t)T * nb * sizeof(float));

    for (size_t i = 0; i < (size_t)T * N; i++) x[i] = frand(5.0f);
    /* Edge blocks: all-zero, subnormal < 2^-121, NaN, +Inf */
    memset(x + 0, 0, 32 * sizeof(float));
    for (int i = 0; i < 32; i++) x[32 + i] = 0x1p-125f;
    x[64 + 7] = NAN;
    x[96 + 3] = INFINITY;

    pk_cu_buf bx, bq, bd;
    pk_cu_buf_alloc(c, &bx, (size_t)T * N * sizeof(float));
    pk_cu_buf_alloc(c, &bq, (size_t)T * N);
    pk_cu_buf_alloc(c, &bd, (size_t)T * nb * sizeof(float));
    pk_cu_upload(c, bx.ptr, x, (size_t)T * N * sizeof(float));

    for (uint32_t act = 0; act <= 3; act++) {
        /* the activation first, then the quantizer, as core/ runs them: ReLU
         * takes the NaN block's NaN to 0, the others keep it non-finite */
        for (size_t i = 0; i < (size_t)T * N; i++)
            xa[i] = ref_act(x[i], act);
        pk_act a = { refq, refd, N, 32u, T };
        kr->quantize(&a, xa, N);

        uint32_t gx = (T * nb + 31u) / 32u;
        uint32_t t_ = T, n_ = N, ac_ = act;
        void *params[6] = { &bx.ptr, &bq.ptr, &bd.ptr, &t_, &n_, &ac_ };
        c->cuLaunchKernel(c->fn.quant_q8, gx, 1, 1, 256, 1, 1, 0, c->xfer_stream, params, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, gotq, bq.ptr, (size_t)T * N);
        pk_cu_download(c, gotd, bd.ptr, (size_t)T * nb * sizeof(float));

        char lbl[64];
        snprintf(lbl, sizeof lbl, "quant_q8 act=%u q", act);
        check_exact(lbl, gotq, refq, (size_t)T * N);
        snprintf(lbl, sizeof lbl, "quant_q8 act=%u d", act);
        check_exact(lbl, gotd, refd, (size_t)T * nb * sizeof(float));
    }

    pk_cu_buf_free(c, &bx); pk_cu_buf_free(c, &bq); pk_cu_buf_free(c, &bd);
    free(x); free(xa); free(refq); free(refd); free(gotq); free(gotd);
}

/* ----------------------------------------------------- layernorm / rms --- */

static void test_layernorm(pk_cu_ctx *c) {
    const struct { uint32_t T, D, mode; } cases[] = {
        { 19,  512, 0 },
        { 19,  512, 1 },
        { 17, 1024, 0 },
        { 17, 1024, 1 },
        { 13,  768, 4 }, /* RMSNorm FP32 */
        { 13,  768, 5 }, /* RMSNorm Q8 */
        { 11, 1280, 4 }, /* Cohere 2B D=1280 RMSNorm FP32 */
        { 11, 1280, 5 }, /* Cohere 2B D=1280 RMSNorm Q8 */
    };
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        uint32_t T = cases[ci].T, D = cases[ci].D, mode = cases[ci].mode;
        uint32_t nb = D / 32u;
        float eps = 1e-5f;
        float *x  = xmalloc((size_t)T * D * sizeof(float));
        float *p  = xmalloc((size_t)D * 2u * sizeof(float));
        float *rf = xmalloc((size_t)T * D * sizeof(float));
        float *gf = xmalloc((size_t)T * D * sizeof(float));
        int8_t *rq = xmalloc((size_t)T * D), *gq = xmalloc((size_t)T * D);
        float  *rd = xmalloc((size_t)T * nb * sizeof(float)), *gd = xmalloc((size_t)T * nb * sizeof(float));

        for (size_t i = 0; i < (size_t)T * D; i++) x[i] = frand(3.0f);
        for (uint32_t i = 0; i < D * 2u; i++) p[i] = frand(1.0f);

        if (mode & 4u) kr->rmsnorm(rf, D, x, D, T, D, p, eps);
        else           kr->layernorm(rf, D, x, D, T, D, p, p + D, eps);
        if (mode & 1u) {
            pk_act a = { rq, rd, D, 32u, T };
            kr->quantize(&a, rf, D);
        }

        pk_cu_buf bx, bp, bof, bou, bod;
        pk_cu_buf_alloc(c, &bx,  (size_t)T * D * sizeof(float));
        pk_cu_buf_alloc(c, &bp,  (size_t)D * 2u * sizeof(float));
        pk_cu_buf_alloc(c, &bof, (size_t)T * D * sizeof(float));
        pk_cu_buf_alloc(c, &bou, (size_t)T * D);
        pk_cu_buf_alloc(c, &bod, (size_t)T * nb * sizeof(float));
        pk_cu_upload(c, bx.ptr, x, (size_t)T * D * sizeof(float));
        pk_cu_upload(c, bp.ptr, p, (size_t)D * 2u * sizeof(float));

        uint32_t w_off = 0, b_off = D;
        void *params[11] = { &bx.ptr, &bp.ptr, &bof.ptr, &bou.ptr, &bod.ptr,
                             &T, &D, &w_off, &b_off, &mode, &eps };
        c->cuLaunchKernel(c->fn.layernorm, T, 1, 1, 256, 1, 1, 0, c->xfer_stream, params, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);

        char lbl[64];
        if ((mode & 3u) == 0u) {
            pk_cu_download(c, gf, bof.ptr, (size_t)T * D * sizeof(float));
            snprintf(lbl, sizeof lbl, "layernorm D=%u mode=%u", D, mode);
            check_close(lbl, gf, rf, (size_t)T * D, 1e-5f, 1e-5f);
        } else {
            pk_cu_download(c, gq, bou.ptr, (size_t)T * D);
            pk_cu_download(c, gd, bod.ptr, (size_t)T * nb * sizeof(float));
            /* Reconstruct dequantized floats to compare (reduction order can differ by 1 ULP) */
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t b = 0; b < nb; b++)
                    for (uint32_t k = 0; k < 32u; k++) {
                        gf[t * D + b * 32u + k] = (float)gq[t * D + b * 32u + k] * gd[t * nb + b];
                        rf[t * D + b * 32u + k] = (float)rq[t * D + b * 32u + k] * rd[t * nb + b];
                    }
            snprintf(lbl, sizeof lbl, "layernorm_q8 D=%u mode=%u", D, mode);
            check_close(lbl, gf, rf, (size_t)T * D, 1e-3f, 2e-2f);
        }

        pk_cu_buf_free(c, &bx); pk_cu_buf_free(c, &bp);
        pk_cu_buf_free(c, &bof); pk_cu_buf_free(c, &bou); pk_cu_buf_free(c, &bod);
        free(x); free(p); free(rf); free(gf); free(rq); free(gq); free(rd); free(gd);
    }
}

/* ------------------------------------------- conv3x3s2, pos_emb, diar --- */

/* An attention kernel's fused PK_Q8 epilogue, the path the encoders take:
 * the launch just made, with Au and Ad set (params[iau], params[iau + 1]),
 * writes ref's quantization of the floats it wrote without them (got, rows
 * by D), bit for bit */
static void check_q8_epilogue(pk_cu_ctx *c, const char *what, CUfunction f, uint32_t gx, uint32_t gy,
                              uint32_t gz, uint32_t bs, void **params, int iau, const float *got,
                              uint32_t rows, uint32_t D) {
    const uint32_t nb = D / 32u;
    int8_t *gq = xmalloc((size_t)rows * D), *rq = xmalloc((size_t)rows * D);
    float *gd = xmalloc((size_t)rows * nb * sizeof(float)), *rd = xmalloc((size_t)rows * nb * sizeof(float));
    pk_cu_buf bau, bad;
    pk_cu_buf_alloc(c, &bau, (size_t)rows * D);
    pk_cu_buf_alloc(c, &bad, (size_t)rows * nb * sizeof(float));
    pk_cu_upload(c, bau.ptr, gq, (size_t)rows * D);
    pk_cu_upload(c, bad.ptr, gd, (size_t)rows * nb * sizeof(float));
    void *was_u = params[iau], *was_d = params[iau + 1];
    params[iau] = &bau.ptr;
    params[iau + 1] = &bad.ptr;
    c->cuLaunchKernel(f, gx, gy, gz, bs, 1, 1, 0, c->xfer_stream, params, NULL);
    pk_cu_stream_sync(c, c->xfer_stream);
    params[iau] = was_u;
    params[iau + 1] = was_d;
    pk_cu_download(c, gq, bau.ptr, (size_t)rows * D);
    pk_cu_download(c, gd, bad.ptr, (size_t)rows * nb * sizeof(float));
    pk_act a = { rq, rd, D, 32u, rows };
    kr->quantize(&a, got, D);
    char lbl[64];
    snprintf(lbl, sizeof lbl, "%s Q8 out q", what);
    check_exact(lbl, gq, rq, (size_t)rows * D);
    snprintf(lbl, sizeof lbl, "%s Q8 out d", what);
    check_exact(lbl, gd, rd, (size_t)rows * nb * sizeof(float));
    pk_cu_buf_free(c, &bau); pk_cu_buf_free(c, &bad);
    free(gq); free(rq); free(gd); free(rd);
}

static void test_conv_pos_diar(pk_cu_ctx *c) {
    /* conv3x3s2: conv0 (ReLU + SiLU) and depthwise */
    const uint32_t Ti = 23, Fi = 16, C = 64;
    const uint32_t To = (Ti + 1u) / 2u, Fo = (Fi + 1u) / 2u;
    for (uint32_t fl = 0; fl < 3; fl++) {
        uint32_t flags = (fl == 0) ? 2u : (fl == 1) ? 4u : 1u; /* conv0+relu, conv0+silu, dw */
        uint32_t cin = (flags & 1u) ? C : 1u;
        float *in  = xmalloc((size_t)Ti * Fi * cin * sizeof(float));
        float *par = xmalloc((size_t)(C * 9u + C) * sizeof(float));
        float *ref = xmalloc((size_t)To * Fo * C * sizeof(float));
        float *got = xmalloc((size_t)To * Fo * C * sizeof(float));
        for (size_t i = 0; i < (size_t)Ti * Fi * cin; i++) in[i] = frand(2.0f);
        if (flags & 2u)  /* ReLU: NaN to 0, as ref */
            in[5 * Fi + 7] = NAN;
        for (size_t i = 0; i < C * 10u; i++) par[i] = frand(0.5f);

        for (uint32_t t = 0; t < To; t++)
            for (uint32_t f = 0; f < Fo; f++)
                for (uint32_t ch = 0; ch < C; ch++) {
                    float acc = 0.0f;
                    uint32_t lane = (flags & 1u) ? ch : 0u;
                    for (int di = 0; di < 3; di++)
                        for (int dj = 0; dj < 3; dj++) {
                            int ti = (int)(2 * t) + di - 1, fi = (int)(2 * f) + dj - 1;
                            if (ti >= 0 && ti < (int)Ti && fi >= 0 && fi < (int)Fi)
                                acc = pk_fmaf(par[ch * 9u + (uint32_t)(di * 3 + dj)],
                                              in[((uint32_t)ti * Fi + (uint32_t)fi) * cin + lane], acc);
                        }
                    float v = acc + par[C * 9u + ch];
                    if (flags & 2u) v = v > 0.0f ? v : 0.0f;
                    else if (flags & 4u) v = v * pk_sigmoidf(v);
                    ref[(t * Fo + f) * C + ch] = v;
                }

        pk_cu_buf bin, bpar, bout;
        pk_cu_buf_alloc(c, &bin,  (size_t)Ti * Fi * cin * sizeof(float));
        pk_cu_buf_alloc(c, &bpar, (size_t)C * 10u * sizeof(float));
        pk_cu_buf_alloc(c, &bout, (size_t)To * Fo * C * sizeof(float));
        pk_cu_upload(c, bin.ptr,  in,  (size_t)Ti * Fi * cin * sizeof(float));
        pk_cu_upload(c, bpar.ptr, par, (size_t)C * 10u * sizeof(float));

        uint32_t ti_ = Ti, fi_ = Fi, c_ = C, wo = 0, bo = C * 9u, fl_ = flags;
        void *params[9] = { &bin.ptr, &bpar.ptr, &bout.ptr, &ti_, &fi_, &c_, &wo, &bo, &fl_ };
        c->cuLaunchKernel(c->fn.conv3x3s2, (C + 63u) / 64u, Fo, (To + 3u) / 4u,
                          64, 1, 1, 0, c->xfer_stream, params, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bout.ptr, (size_t)To * Fo * C * sizeof(float));
        char lbl[48];
        snprintf(lbl, sizeof lbl, "conv3x3s2 flags=%u", flags);
        check_exact(lbl, got, ref, (size_t)To * Fo * C * sizeof(float));
        pk_cu_buf_free(c, &bin); pk_cu_buf_free(c, &bpar); pk_cu_buf_free(c, &bout);
        free(in); free(par); free(ref); free(got);
    }

    /* pos_emb: exact 0 bit-diff vs pk_sincosf! */
    {
        uint32_t T = 71, D = 128, R = 2u * T - 1u, foff = 0;
        float *freq = xmalloc((D / 2u) * sizeof(float));
        float *ref  = xmalloc((size_t)R * D * sizeof(float));
        float *got  = xmalloc((size_t)R * D * sizeof(float));
        for (uint32_t k = 0; k < D / 2u; k++) freq[k] = powf(10000.0f, -2.0f * (float)k / (float)D);
        for (uint32_t r = 0; r < R; r++) {
            float pos = (float)((int32_t)T - 1 - (int32_t)r);
            for (uint32_t k = 0; k < D / 2u; k++)
                pk_sincosf(pos * freq[k], &ref[r * D + 2u * k], &ref[r * D + 2u * k + 1u]);
        }
        pk_cu_buf bp, bo;
        pk_cu_buf_alloc(c, &bp, (D / 2u) * sizeof(float));
        pk_cu_buf_alloc(c, &bo, (size_t)R * D * sizeof(float));
        pk_cu_upload(c, bp.ptr, freq, (D / 2u) * sizeof(float));
        void *params[5] = { &bp.ptr, &bo.ptr, &T, &D, &foff };
        c->cuLaunchKernel(c->fn.pos_emb, (R * (D / 2u) + 255u) / 256u, 1, 1,
                          256, 1, 1, 0, c->xfer_stream, params, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bo.ptr, (size_t)R * D * sizeof(float));
        check_exact("pos_emb", got, ref, (size_t)R * D * sizeof(float));
        pk_cu_buf_free(c, &bp); pk_cu_buf_free(c, &bo);
        free(freq); free(ref); free(got);
    }

    /* diar_ops (mode 0 taps3, mode 1 sigmoid+strip) */
    {
        uint32_t A = 37, B = 16, C = 16;
        float *in  = xmalloc((size_t)A * B * sizeof(float));
        float *ref = xmalloc((size_t)A * 3u * B * sizeof(float));
        float *got = xmalloc((size_t)A * 3u * B * sizeof(float));
        for (size_t i = 0; i < (size_t)A * B; i++) in[i] = frand(2.0f);
        for (uint32_t t = 0; t < A; t++)
            for (int k = 0; k < 3; k++) {
                int src = (int)t + k - 1;
                for (uint32_t ch = 0; ch < B; ch++)
                    ref[(t * 3u + (uint32_t)k) * B + ch] = (src >= 0 && src < (int)A) ? in[(uint32_t)src * B + ch] : 0.0f;
            }
        pk_cu_buf bi, bo;
        pk_cu_buf_alloc(c, &bi, (size_t)A * B * sizeof(float));
        pk_cu_buf_alloc(c, &bo, (size_t)A * 3u * B * sizeof(float));
        pk_cu_upload(c, bi.ptr, in, (size_t)A * B * sizeof(float));
        uint32_t md = 0u;
        void *p0[6] = { &bi.ptr, &bo.ptr, &A, &B, &C, &md };
        c->cuLaunchKernel(c->fn.diar_ops, (A * 3u * B + 255u) / 256u, 1, 1, 256, 1, 1, 0, c->xfer_stream, p0, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bo.ptr, (size_t)A * 3u * B * sizeof(float));
        check_exact("diar_ops taps3", got, ref, (size_t)A * 3u * B * sizeof(float));

        uint32_t S = 4, S16 = 16;
        for (uint32_t r = 0; r < A; r++)
            for (uint32_t s = 0; s < S; s++)
                ref[r * S + s] = pk_sigmoidf(in[r * S16 + s]);
        md = 1u;
        void *p1[6] = { &bi.ptr, &bo.ptr, &A, &S, &S16, &md };
        c->cuLaunchKernel(c->fn.diar_ops, (A * S + 255u) / 256u, 1, 1, 256, 1, 1, 0, c->xfer_stream, p1, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bo.ptr, (size_t)A * S * sizeof(float));
        check_exact("diar_ops sigmoid", got, ref, (size_t)A * S * sizeof(float));
        pk_cu_buf_free(c, &bi); pk_cu_buf_free(c, &bo);
        free(in); free(ref); free(got);
    }

    /* cohere_swiglu (mode 0 FP32 and mode 1 PK_Q8) */
    {
        uint32_t T = 29, N = 256, nb = N / 32u;
        float *g = xmalloc((size_t)T * N * sizeof(float));
        float *u = xmalloc((size_t)T * N * sizeof(float));
        float *ref = xmalloc((size_t)T * N * sizeof(float));
        float *got = xmalloc((size_t)T * N * sizeof(float));
        int8_t *rq = xmalloc((size_t)T * N), *gq = xmalloc((size_t)T * N);
        float *rd = xmalloc((size_t)T * nb * sizeof(float)), *gd = xmalloc((size_t)T * nb * sizeof(float));
        for (size_t i = 0; i < (size_t)T * N; i++) {
            g[i] = frand(3.0f); u[i] = frand(2.0f);
            ref[i] = (g[i] * pk_sigmoidf(g[i])) * u[i];
        }
        pk_act a = { rq, rd, N, 32u, T };
        kr->quantize(&a, ref, N);

        pk_cu_buf bg, bu, bof, bou, bod;
        pk_cu_buf_alloc(c, &bg, (size_t)T * N * sizeof(float));
        pk_cu_buf_alloc(c, &bu, (size_t)T * N * sizeof(float));
        pk_cu_buf_alloc(c, &bof, (size_t)T * N * sizeof(float));
        pk_cu_buf_alloc(c, &bou, (size_t)T * N);
        pk_cu_buf_alloc(c, &bod, (size_t)T * nb * sizeof(float));
        pk_cu_upload(c, bg.ptr, g, (size_t)T * N * sizeof(float));
        pk_cu_upload(c, bu.ptr, u, (size_t)T * N * sizeof(float));

        uint32_t md = 0u;
        void *p0[8] = { &bg.ptr, &bu.ptr, &bof.ptr, &bou.ptr, &bod.ptr, &T, &N, &md };
        c->cuLaunchKernel(c->fn.cohere_swiglu, (T * N + 255u) / 256u, 1, 1, 256, 1, 1, 0, c->xfer_stream, p0, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bof.ptr, (size_t)T * N * sizeof(float));
        check_exact("cohere_swiglu f32", got, ref, (size_t)T * N * sizeof(float));

        md = 1u;
        c->cuLaunchKernel(c->fn.cohere_swiglu, (T * nb + 31u) / 32u, 1, 1, 256, 1, 1, 0, c->xfer_stream, p0, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, gq, bou.ptr, (size_t)T * N);
        pk_cu_download(c, gd, bod.ptr, (size_t)T * nb * sizeof(float));
        check_exact("cohere_swiglu q8_q", gq, rq, (size_t)T * N);
        check_exact("cohere_swiglu q8_d", gd, rd, (size_t)T * nb * sizeof(float));
        pk_cu_buf_free(c, &bg); pk_cu_buf_free(c, &bu);
        pk_cu_buf_free(c, &bof); pk_cu_buf_free(c, &bou); pk_cu_buf_free(c, &bod);
        free(g); free(u); free(ref); free(got); free(rq); free(gq); free(rd); free(gd);
    }

    /* conv_glu_dw (mode 0 FP32 and mode 1 PK_Q8, batched B=3 with varying lengths) */
    {
        uint32_t B = 3, Ts = 43, D = 128, K = 9, nb = D / 32u;
        uint32_t lens[4] = { 43, 27, 13, 0 };
        float *in  = xmalloc((size_t)B * Ts * 2u * D * sizeof(float));
        float *par = xmalloc((size_t)(D * K + D) * sizeof(float));
        float *ref = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *got = xmalloc((size_t)B * Ts * D * sizeof(float));
        int8_t *rq = xmalloc((size_t)B * Ts * D), *gq = xmalloc((size_t)B * Ts * D);
        float *rd = xmalloc((size_t)B * Ts * nb * sizeof(float)), *gd = xmalloc((size_t)B * Ts * nb * sizeof(float));
        for (size_t i = 0; i < (size_t)B * Ts * 2u * D; i++) in[i] = frand(2.0f);
        for (size_t i = 0; i < D * K + D; i++) par[i] = frand(0.5f);

        memset(ref, 0, (size_t)B * Ts * D * sizeof(float));
        float *glu_tmp = xmalloc((size_t)Ts * D * sizeof(float));
        for (uint32_t b = 0; b < B; b++) {
            uint32_t T = lens[b];
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t ch = 0; ch < D; ch++) {
                    float a = in[(b * Ts + t) * 2u * D + ch];
                    float g = in[(b * Ts + t) * 2u * D + D + ch];
                    glu_tmp[t * D + ch] = a * pk_sigmoidf(g);
                }
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t ch = 0; ch < D; ch++) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < K; j++) {
                        int tf = (int)t + (int)j - (int)(K / 2u);
                        if (tf >= 0 && tf < (int)T)
                            acc = pk_fmaf(par[ch * K + j], glu_tmp[(uint32_t)tf * D + ch], acc);
                    }
                    float v = acc + par[D * K + ch];
                    ref[(b * Ts + t) * D + ch] = v * pk_sigmoidf(v);
                }
        }
        free(glu_tmp);
        pk_act a = { rq, rd, D, 32u, B * Ts };
        kr->quantize(&a, ref, D);

        pk_cu_buf bi, bp, bof, bou, bod, bl;
        pk_cu_buf_alloc(c, &bi,  (size_t)B * Ts * 2u * D * sizeof(float));
        pk_cu_buf_alloc(c, &bp,  (size_t)(D * K + D) * sizeof(float));
        pk_cu_buf_alloc(c, &bof, (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bou, (size_t)B * Ts * D);
        pk_cu_buf_alloc(c, &bod, (size_t)B * Ts * nb * sizeof(float));
        pk_cu_buf_alloc(c, &bl,  sizeof lens);
        pk_cu_upload(c, bi.ptr, in,   (size_t)B * Ts * 2u * D * sizeof(float));
        pk_cu_upload(c, bp.ptr, par,  (size_t)(D * K + D) * sizeof(float));
        pk_cu_upload(c, bl.ptr, lens, sizeof lens);

        uint32_t dwo = 0, dwbo = D * K, md = 0u;
        void *p0[12] = { &bi.ptr, &bp.ptr, &bof.ptr, &bou.ptr, &bod.ptr,
                         &Ts, &D, &K, &dwo, &dwbo, &md, &bl.ptr };
        c->cuLaunchKernel(c->fn.conv_glu_dw, D / 32u, (Ts + 15u) / 16u, B, 256, 1, 1, 0, c->xfer_stream, p0, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bof.ptr, (size_t)B * Ts * D * sizeof(float));
        check_exact("conv_glu_dw f32", got, ref, (size_t)B * Ts * D * sizeof(float));

        md = 1u;
        c->cuLaunchKernel(c->fn.conv_glu_dw, D / 32u, (Ts + 15u) / 16u, B, 256, 1, 1, 0, c->xfer_stream, p0, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, gq, bou.ptr, (size_t)B * Ts * D);
        pk_cu_download(c, gd, bod.ptr, (size_t)B * Ts * nb * sizeof(float));
        check_exact("conv_glu_dw q8_q", gq, rq, (size_t)B * Ts * D);
        check_exact("conv_glu_dw q8_d", gd, rd, (size_t)B * Ts * nb * sizeof(float));

        pk_cu_buf_free(c, &bi); pk_cu_buf_free(c, &bp); pk_cu_buf_free(c, &bl);
        pk_cu_buf_free(c, &bof); pk_cu_buf_free(c, &bou); pk_cu_buf_free(c, &bod);
        free(in); free(par); free(ref); free(got); free(rq); free(gq); free(rd); free(gd);
    }

    /* cohere_qknorm_rope (dk=96 and dk=160, batched B=2) */
    for (int ci = 0; ci < 2; ci++) {
        uint32_t B = 2, Ts = 41, H = 2, dk = ci == 0 ? 96u : 160u, D = H * dk, h2 = dk / 2u;
        uint32_t lens[4] = { 41, 25, 0, 0 };
        float eps = 1e-5f;
        float *q = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *k = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *rq = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *rk = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *par = xmalloc((size_t)2u * dk * sizeof(float));
        float *cr = xmalloc((size_t)Ts * h2 * sizeof(float));
        float *sr = xmalloc((size_t)Ts * h2 * sizeof(float));
        for (size_t i = 0; i < (size_t)B * Ts * D; i++) { q[i] = frand(2.0f); k[i] = frand(2.0f); }
        for (size_t i = 0; i < 2u * dk; i++) par[i] = frand(1.0f);
        for (uint32_t t = 0; t < Ts; t++)
            for (uint32_t i = 0; i < h2; i++)
                pk_sincosf((float)t * powf(10000.0f, -2.0f * (float)i / (float)dk), &sr[t * h2 + i], &cr[t * h2 + i]);
        memcpy(rq, q, (size_t)B * Ts * D * sizeof(float));
        memcpy(rk, k, (size_t)B * Ts * D * sizeof(float));
        for (uint32_t b = 0; b < B; b++)
            for (uint32_t t = 0; t < lens[b]; t++)
                for (uint32_t h = 0; h < H; h++) {
                    float *qp = rq + (b * Ts + t) * D + h * dk;
                    float *kp = rk + (b * Ts + t) * D + h * dk;
                    kr->rmsnorm(qp, dk, qp, dk, 1, dk, par, eps);
                    kr->rmsnorm(kp, dk, kp, dk, 1, dk, par + dk, eps);
                    for (uint32_t i = 0; i < h2; i++) {
                        float cv = cr[t * h2 + i], sv = sr[t * h2 + i];
                        float a = qp[i], bb = qp[i + h2];
                        qp[i] = a * cv - bb * sv; qp[i + h2] = bb * cv + a * sv;
                        a = kp[i]; bb = kp[i + h2];
                        kp[i] = a * cv - bb * sv; kp[i + h2] = bb * cv + a * sv;
                    }
                }
        pk_cu_buf bq, bk, bp, bc, bs, bl;
        pk_cu_buf_alloc(c, &bq, (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bk, (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bp, (size_t)2u * dk * sizeof(float));
        pk_cu_buf_alloc(c, &bc, (size_t)Ts * h2 * sizeof(float));
        pk_cu_buf_alloc(c, &bs, (size_t)Ts * h2 * sizeof(float));
        pk_cu_buf_alloc(c, &bl, sizeof lens);
        pk_cu_upload(c, bq.ptr, q,    (size_t)B * Ts * D * sizeof(float));
        pk_cu_upload(c, bk.ptr, k,    (size_t)B * Ts * D * sizeof(float));
        pk_cu_upload(c, bp.ptr, par,  (size_t)2u * dk * sizeof(float));
        pk_cu_upload(c, bc.ptr, cr,   (size_t)Ts * h2 * sizeof(float));
        pk_cu_upload(c, bs.ptr, sr,   (size_t)Ts * h2 * sizeof(float));
        pk_cu_upload(c, bl.ptr, lens, sizeof lens);
        uint32_t qno = 0, kno = dk;
        void *p[13] = { &bq.ptr, &bk.ptr, &bp.ptr, &bc.ptr, &bs.ptr,
                        &Ts, &D, &H, &dk, &qno, &kno, &eps, &bl.ptr };
        c->cuLaunchKernel(c->fn.cohere_qknorm_rope, 2u * H, Ts, B, 128, 1, 1, 0, c->xfer_stream, p, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, q, bq.ptr, (size_t)B * Ts * D * sizeof(float));
        pk_cu_download(c, k, bk.ptr, (size_t)B * Ts * D * sizeof(float));
        char lbl[48];
        snprintf(lbl, sizeof lbl, "cohere_qknorm_rope Q dk=%u", dk);
        check_close(lbl, q, rq, (size_t)B * Ts * D, 1e-5f, 1e-5f);
        snprintf(lbl, sizeof lbl, "cohere_qknorm_rope K dk=%u", dk);
        check_close(lbl, k, rk, (size_t)B * Ts * D, 1e-5f, 1e-5f);
        pk_cu_buf_free(c, &bq); pk_cu_buf_free(c, &bk); pk_cu_buf_free(c, &bp);
        pk_cu_buf_free(c, &bc); pk_cu_buf_free(c, &bs); pk_cu_buf_free(c, &bl);
        free(q); free(k); free(rq); free(rk); free(par); free(cr); free(sr);
    }

    /* cohere_attn (dk=96, 128, 160, multi-tile T=105, batched B=2) */
    for (int ci = 0; ci < 3; ci++) {
        static const uint32_t dks[3] = { 96u, 128u, 160u };
        uint32_t B = 2, Ts = 105, H = 2, dk = dks[ci], D = H * dk;
        uint32_t lens[4] = { 105, 67, 0, 0 };
        float *q = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *k = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *v = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *ref = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *got = xmalloc((size_t)B * Ts * D * sizeof(float));
        for (size_t i = 0; i < (size_t)B * Ts * D; i++) { q[i] = frand(1.0f); k[i] = frand(1.0f); v[i] = frand(1.0f); }
        memset(ref, 0, (size_t)B * Ts * D * sizeof(float));
        float scale = 1.0f / sqrtf((float)dk);
        for (uint32_t b = 0; b < B; b++) {
            uint32_t T = lens[b];
            for (uint32_t h = 0; h < H; h++) {
                float sc[128];
                for (uint32_t i = 0; i < T; i++) {
                    float mx = -1e30f;
                    for (uint32_t j = 0; j < T; j++) {
                        float s = 0.0f;
                        for (uint32_t d = 0; d < dk; d++)
                            s = pk_fmaf(q[(b * Ts + i) * D + h * dk + d], k[(b * Ts + j) * D + h * dk + d], s);
                        sc[j] = s * scale;
                        if (sc[j] > mx) mx = sc[j];
                    }
                    float lsum = 0.0f;
                    for (uint32_t j = 0; j < T; j++) { sc[j] = pk_expf(sc[j] - mx); lsum += sc[j]; }
                    for (uint32_t d = 0; d < dk; d++) {
                        float o = 0.0f;
                        for (uint32_t j = 0; j < T; j++) o = pk_fmaf(sc[j], v[(b * Ts + j) * D + h * dk + d], o);
                        ref[(b * Ts + i) * D + h * dk + d] = o / lsum;
                    }
                }
            }
        }
        pk_cu_buf bq, bk, bv, bo, bl;
        pk_cu_buf_alloc(c, &bq, (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bk, (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bv, (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bo, (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bl, sizeof lens);
        pk_cu_upload(c, bq.ptr, q,    (size_t)B * Ts * D * sizeof(float));
        pk_cu_upload(c, bk.ptr, k,    (size_t)B * Ts * D * sizeof(float));
        pk_cu_upload(c, bv.ptr, v,    (size_t)B * Ts * D * sizeof(float));
        pk_cu_upload(c, bl.ptr, lens, sizeof lens);
        CUdeviceptr null_p = 0;
        uint32_t s_in = D;
        void *params[13] = { &bq.ptr, &bk.ptr, &bv.ptr, &bo.ptr, &null_p, &null_p,
                             &Ts, &D, &s_in, &H, &dk, &scale, &bl.ptr };
        c->cuLaunchKernel(c->fn.cohere_attn, H, (Ts + 31u) / 32u, B,
                          128, 1, 1, 0, c->xfer_stream, params, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bo.ptr, (size_t)B * Ts * D * sizeof(float));
        char lbl[48];
        snprintf(lbl, sizeof lbl, "cohere_attn dk=%u B=2", dk);
        check_close(lbl, got, ref, (size_t)B * Ts * D, 1e-5f, 1e-5f);
        check_q8_epilogue(c, lbl, c->fn.cohere_attn, H, (Ts + 31u) / 32u, B, 128, params, 4, got, B * Ts, D);
        CUfunction tf32_fn = dk == 96u ? c->fn.cohere_attn_tf32_dk96
                           : (dk == 128u ? c->fn.cohere_attn_tf32_dk128 : NULL);
        if (tf32_fn) {
            void *pt[12] = { &bq.ptr, &bk.ptr, &bv.ptr, &bo.ptr, &null_p, &null_p,
                             &Ts, &D, &s_in, &H, &scale, &bl.ptr };
            c->cuLaunchKernel(tf32_fn, H, (Ts + 15u) / 16u, B,
                              32, 1, 1, 0, c->xfer_stream, pt, NULL);
            pk_cu_stream_sync(c, c->xfer_stream);
            pk_cu_download(c, got, bo.ptr, (size_t)B * Ts * D * sizeof(float));
            snprintf(lbl, sizeof lbl, "cohere_attn_tf32 dk=%u B=2", dk);
            check_close(lbl, got, ref, (size_t)B * Ts * D, 5e-4f, 5e-4f);
            check_q8_epilogue(c, lbl, tf32_fn, H, (Ts + 15u) / 16u, B, 32, pt, 4, got, B * Ts, D);
        }
        pk_cu_buf_free(c, &bq); pk_cu_buf_free(c, &bk); pk_cu_buf_free(c, &bv);
        pk_cu_buf_free(c, &bo); pk_cu_buf_free(c, &bl);
        free(q); free(k); free(v); free(ref); free(got);
    }

    /* rel_attn (dk=128, multi-tile T=105, batched B=2) */
    {
        uint32_t B = 2, Ts = 105, H = 2, dk = 128, D = H * dk, Rpos = 2u * Ts - 1u;
        uint32_t lens[4] = { 105, 67, 0, 0 };
        float *q = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *k = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *v = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *pos = xmalloc((size_t)Rpos * D * sizeof(float));
        float *par = xmalloc((size_t)2u * D * sizeof(float));
        float *ref = xmalloc((size_t)B * Ts * D * sizeof(float));
        float *got = xmalloc((size_t)B * Ts * D * sizeof(float));
        for (size_t i = 0; i < (size_t)B * Ts * D; i++) { q[i] = frand(0.5f); k[i] = frand(0.5f); v[i] = frand(0.5f); }
        for (size_t i = 0; i < (size_t)Rpos * D; i++) pos[i] = frand(0.5f);
        for (size_t i = 0; i < 2u * D; i++) par[i] = frand(0.5f);
        memset(ref, 0, (size_t)B * Ts * D * sizeof(float));
        float scale = 1.0f / sqrtf((float)dk);
        for (uint32_t b = 0; b < B; b++) {
            uint32_t T = lens[b];
            for (uint32_t h = 0; h < H; h++) {
                float sc[128];
                for (uint32_t i = 0; i < T; i++) {
                    float mx = -1e30f;
                    for (uint32_t j = 0; j < T; j++) {
                        uint32_t pr = (uint32_t)((int32_t)Ts - 1 - (int32_t)i + (int32_t)j);
                        float s = 0.0f;
                        for (uint32_t d = 0; d < dk; d++) {
                            float qv = q[(b * Ts + i) * D + h * dk + d];
                            s = pk_fmaf(qv + par[h * dk + d], k[(b * Ts + j) * D + h * dk + d], s);
                            s = pk_fmaf(qv + par[D + h * dk + d], pos[pr * D + h * dk + d], s);
                        }
                        sc[j] = s * scale;
                        if (sc[j] > mx) mx = sc[j];
                    }
                    float lsum = 0.0f;
                    for (uint32_t j = 0; j < T; j++) { sc[j] = pk_expf(sc[j] - mx); lsum += sc[j]; }
                    for (uint32_t d = 0; d < dk; d++) {
                        float o = 0.0f;
                        for (uint32_t j = 0; j < T; j++) o = pk_fmaf(sc[j], v[(b * Ts + j) * D + h * dk + d], o);
                        ref[(b * Ts + i) * D + h * dk + d] = o / lsum;
                    }
                }
            }
        }
        pk_cu_buf bq, bk, bv, bp, bpar, bo, bl;
        pk_cu_buf_alloc(c, &bq,   (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bk,   (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bv,   (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bp,   (size_t)Rpos * D * sizeof(float));
        pk_cu_buf_alloc(c, &bpar, (size_t)2u * D * sizeof(float));
        pk_cu_buf_alloc(c, &bo,   (size_t)B * Ts * D * sizeof(float));
        pk_cu_buf_alloc(c, &bl,   sizeof lens);
        pk_cu_upload(c, bq.ptr,   q,    (size_t)B * Ts * D * sizeof(float));
        pk_cu_upload(c, bk.ptr,   k,    (size_t)B * Ts * D * sizeof(float));
        pk_cu_upload(c, bv.ptr,   v,    (size_t)B * Ts * D * sizeof(float));
        pk_cu_upload(c, bp.ptr,   pos,  (size_t)Rpos * D * sizeof(float));
        pk_cu_upload(c, bpar.ptr, par,  (size_t)2u * D * sizeof(float));
        pk_cu_upload(c, bl.ptr,   lens, sizeof lens);
        uint32_t buo = 0, bvo = D, s_in = D;
        CUdeviceptr null_p = 0;
        void *params[17] = { &bq.ptr, &bk.ptr, &bv.ptr, &bp.ptr, &bpar.ptr, &bo.ptr, &null_p, &null_p,
                             &Ts, &D, &s_in, &H, &dk, &buo, &bvo, &scale, &bl.ptr };
        c->cuLaunchKernel(c->fn.rel_attn, H, (Ts + 31u) / 32u, B,
                          128, 1, 1, 0, c->xfer_stream, params, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bo.ptr, (size_t)B * Ts * D * sizeof(float));
        check_close("rel_attn dk=128 B=2", got, ref, (size_t)B * Ts * D, 1e-5f, 1e-5f);
        check_q8_epilogue(c, "rel_attn dk=128 B=2", c->fn.rel_attn, H, (Ts + 31u) / 32u, B, 128, params, 6, got,
                          B * Ts, D);
        pk_cu_buf_free(c, &bq); pk_cu_buf_free(c, &bk); pk_cu_buf_free(c, &bv);
        pk_cu_buf_free(c, &bp); pk_cu_buf_free(c, &bpar); pk_cu_buf_free(c, &bo);
        pk_cu_buf_free(c, &bl);
        free(q); free(k); free(v); free(pos); free(par); free(ref); free(got);
    }

    /* rope_attn (dk=64, multi-tile T=105) */
    {
        uint32_t T = 105, H = 2, dk = 64, D = H * dk, h2 = dk / 2u;
        float *q = xmalloc((size_t)T * D * sizeof(float));
        float *k = xmalloc((size_t)T * D * sizeof(float));
        float *v = xmalloc((size_t)T * D * sizeof(float));
        float *cr = xmalloc((size_t)T * h2 * sizeof(float));
        float *sr = xmalloc((size_t)T * h2 * sizeof(float));
        float *ref = xmalloc((size_t)T * D * sizeof(float));
        float *got = xmalloc((size_t)T * D * sizeof(float));
        for (size_t i = 0; i < (size_t)T * D; i++) { q[i] = frand(0.5f); k[i] = frand(0.5f); v[i] = frand(0.5f); }
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t i = 0; i < h2; i++)
                pk_sincosf((float)t * powf(10000.0f, -2.0f * (float)i / (float)dk), &sr[t * h2 + i], &cr[t * h2 + i]);
        float scale = 1.0f / sqrtf((float)dk);
        for (uint32_t h = 0; h < H; h++) {
            float sc[128];
            for (uint32_t i = 0; i < T; i++) {
                float mx = -1e30f;
                for (uint32_t j = 0; j < T; j++) {
                    float s = 0.0f;
                    for (uint32_t d = 0; d < h2; d++) {
                        float qa = q[i * D + h * dk + d], qb = q[i * D + h * dk + d + h2];
                        float ci_ = cr[i * h2 + d], si_ = sr[i * h2 + d];
                        float rq0 = qa * ci_ - qb * si_, rq1 = qb * ci_ + qa * si_;
                        float ka = k[j * D + h * dk + d], kb = k[j * D + h * dk + d + h2];
                        float cj = cr[j * h2 + d], sj = sr[j * h2 + d];
                        float rk0 = ka * cj - kb * sj, rk1 = kb * cj + ka * sj;
                        s = pk_fmaf(rq1, rk1, pk_fmaf(rq0, rk0, s));
                    }
                    sc[j] = s * scale;
                    if (sc[j] > mx) mx = sc[j];
                }
                float lsum = 0.0f;
                for (uint32_t j = 0; j < T; j++) { sc[j] = pk_expf(sc[j] - mx); lsum += sc[j]; }
                for (uint32_t d = 0; d < dk; d++) {
                    float o = 0.0f;
                    for (uint32_t j = 0; j < T; j++) o = pk_fmaf(sc[j], v[j * D + h * dk + d], o);
                    ref[i * D + h * dk + d] = o / lsum;
                }
            }
        }
        pk_cu_buf bq, bk, bv, bc, bs, bo;
        pk_cu_buf_alloc(c, &bq, (size_t)T * D * sizeof(float));
        pk_cu_buf_alloc(c, &bk, (size_t)T * D * sizeof(float));
        pk_cu_buf_alloc(c, &bv, (size_t)T * D * sizeof(float));
        pk_cu_buf_alloc(c, &bc, (size_t)T * h2 * sizeof(float));
        pk_cu_buf_alloc(c, &bs, (size_t)T * h2 * sizeof(float));
        pk_cu_buf_alloc(c, &bo, (size_t)T * D * sizeof(float));
        pk_cu_upload(c, bq.ptr, q, (size_t)T * D * sizeof(float));
        pk_cu_upload(c, bk.ptr, k, (size_t)T * D * sizeof(float));
        pk_cu_upload(c, bv.ptr, v, (size_t)T * D * sizeof(float));
        pk_cu_upload(c, bc.ptr, cr, (size_t)T * h2 * sizeof(float));
        pk_cu_upload(c, bs.ptr, sr, (size_t)T * h2 * sizeof(float));
        CUdeviceptr null_p = 0;
        uint32_t s_in = D;
        void *pr[8] = { &bq.ptr, &bk.ptr, &bc.ptr, &bs.ptr, &T, &s_in, &H, &dk };
        c->cuLaunchKernel(c->fn.rope_qk, H, (T + 7u) / 8u, 1,
                          128, 1, 1, 0, c->xfer_stream, pr, NULL);
        void *params[12] = { &bq.ptr, &bk.ptr, &bv.ptr, &bo.ptr, &null_p, &null_p,
                             &T, &D, &s_in, &H, &dk, &scale };
        c->cuLaunchKernel(c->fn.rope_attn, H, (T + 15u) / 16u, 1,
                          128, 1, 1, 0, c->xfer_stream, params, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bo.ptr, (size_t)T * D * sizeof(float));
        check_close("rope_attn dk=64", got, ref, (size_t)T * D, 1e-5f, 1e-5f);
        check_q8_epilogue(c, "rope_attn dk=64", c->fn.rope_attn, H, (T + 15u) / 16u, 1, 128, params, 4, got, T, D);
        if (c->fn.rope_attn_tf32_dk64) {
            void *pt[11] = { &bq.ptr, &bk.ptr, &bv.ptr, &bo.ptr, &null_p, &null_p,
                             &T, &D, &s_in, &H, &scale };
            c->cuLaunchKernel(c->fn.rope_attn_tf32_dk64, H, (T + 15u) / 16u, 1,
                              32, 1, 1, 0, c->xfer_stream, pt, NULL);
            pk_cu_stream_sync(c, c->xfer_stream);
            pk_cu_download(c, got, bo.ptr, (size_t)T * D * sizeof(float));
            check_close("rope_attn_tf32 dk=64", got, ref, (size_t)T * D, 5e-4f, 5e-4f);
            check_q8_epilogue(c, "rope_attn_tf32 dk=64", c->fn.rope_attn_tf32_dk64, H, (T + 15u) / 16u, 1, 32, pt, 4,
                              got, T, D);
        }
        pk_cu_buf_free(c, &bq); pk_cu_buf_free(c, &bk); pk_cu_buf_free(c, &bv);
        pk_cu_buf_free(c, &bc); pk_cu_buf_free(c, &bs); pk_cu_buf_free(c, &bo);
        free(q); free(k); free(v); free(cr); free(sr); free(ref); free(got);
    }
}

/* ----------------------------------------------- Cohere decoder kernels --- */

static void test_cohere_dec(pk_cu_ctx *c) {
    if (!c->fn.dec_embed_step) return;

    /* 1. dec_embed_step (PK_Q8 + exact RoPE) */
    {
        uint32_t V = 64, H = 1024, HD = 128, n_run = 4, h2 = HD / 2u;
        int8_t *ew = xmalloc((size_t)V * H);
        float  *es = xmalloc(V * sizeof(float));
        float  *rp = xmalloc(h2 * sizeof(float));
        float  *fbuf = xmalloc((size_t)(V + h2) * sizeof(float));
        for (size_t i = 0; i < (size_t)V * H; i++) ew[i] = (int8_t)((int)(rnd32() % 255u) - 127);
        for (uint32_t r = 0; r < V; r++) es[r] = 0.01f * frand(1.0f);
        for (uint32_t i = 0; i < h2; i++) rp[i] = powf(10000.0f, -2.0f * (float)i / (float)HD);
        memcpy(fbuf, es, V * sizeof(float));
        memcpy(fbuf + V, rp, h2 * sizeof(float));

        uint32_t toks[4] = { 0, 15, 16, 63 };
        uint32_t pos[4]  = { 0, 7, 42, 511 };
        float *ref_h = xmalloc((size_t)n_run * H * sizeof(float));
        float *got_h = xmalloc((size_t)n_run * H * sizeof(float));
        float *ref_c = xmalloc((size_t)n_run * h2 * sizeof(float));
        float *ref_s = xmalloc((size_t)n_run * h2 * sizeof(float));
        float *got_c = xmalloc((size_t)n_run * h2 * sizeof(float));
        float *got_s = xmalloc((size_t)n_run * h2 * sizeof(float));
        for (uint32_t t = 0; t < n_run; t++) {
            uint32_t r = toks[t];
            const int8_t *panel = ew + (size_t)(r / 16u) * H * 16u;
            for (uint32_t k = 0; k < H; k++)
                ref_h[t * H + k] = (float)panel[((size_t)(k / 4u) * 64u) + (r % 16u) * 4u + (k % 4u)] * es[r];
            for (uint32_t i = 0; i < h2; i++)
                pk_sincosf((float)pos[t] * rp[i], &ref_s[t * h2 + i], &ref_c[t * h2 + i]);
        }

        pk_cu_buf bw, bf, bt, bp, bh, bc, bs;
        pk_cu_buf_alloc(c, &bw, (size_t)V * H);
        pk_cu_buf_alloc(c, &bf, (size_t)(V + h2) * sizeof(float));
        pk_cu_buf_alloc(c, &bt, n_run * sizeof(uint32_t));
        pk_cu_buf_alloc(c, &bp, n_run * sizeof(uint32_t));
        pk_cu_buf_alloc(c, &bh, (size_t)n_run * H * sizeof(float));
        pk_cu_buf_alloc(c, &bc, (size_t)n_run * h2 * sizeof(float));
        pk_cu_buf_alloc(c, &bs, (size_t)n_run * h2 * sizeof(float));
        pk_cu_upload(c, bw.ptr, ew, (size_t)V * H);
        pk_cu_upload(c, bf.ptr, fbuf, (size_t)(V + h2) * sizeof(float));
        pk_cu_upload(c, bt.ptr, toks, n_run * sizeof(uint32_t));
        pk_cu_upload(c, bp.ptr, pos,  n_run * sizeof(uint32_t));

        uint32_t ewo = 0, ewso = 0, ro = V, isf = 0;
        void *p[14] = { &bw.ptr, &bf.ptr, &bt.ptr, &bp.ptr, &bh.ptr, &bc.ptr, &bs.ptr,
                        &n_run, &H, &HD, &ewo, &ewso, &ro, &isf };
        c->cuLaunchKernel(c->fn.dec_embed_step, n_run, 1, 1, 256, 1, 1, 0, c->xfer_stream, p, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got_h, bh.ptr, (size_t)n_run * H * sizeof(float));
        pk_cu_download(c, got_c, bc.ptr, (size_t)n_run * h2 * sizeof(float));
        pk_cu_download(c, got_s, bs.ptr, (size_t)n_run * h2 * sizeof(float));
        check_exact("dec_embed_step h",   got_h, ref_h, (size_t)n_run * H * sizeof(float));
        check_exact("dec_embed_step cos", got_c, ref_c, (size_t)n_run * h2 * sizeof(float));
        check_exact("dec_embed_step sin", got_s, ref_s, (size_t)n_run * h2 * sizeof(float));
        pk_cu_buf_free(c, &bw); pk_cu_buf_free(c, &bf); pk_cu_buf_free(c, &bt);
        pk_cu_buf_free(c, &bp); pk_cu_buf_free(c, &bh); pk_cu_buf_free(c, &bc); pk_cu_buf_free(c, &bs);
        free(ew); free(es); free(rp); free(fbuf);
        free(ref_h); free(got_h); free(ref_c); free(ref_s); free(got_c); free(got_s);
    }

    /* 2. dec_gemm_q8 (T=1, 2, 3, 4, 7, 16; non-residual and residual) + qkv + pair */
    {
        uint32_t Ts[6] = { 1, 2, 3, 4, 7, 16 };
        uint32_t R = 256, K = 1024, nb = K / 32u;
        int8_t *w  = xmalloc((size_t)R * K);
        float  *ws = xmalloc(R * sizeof(float));
        int8_t *aq = xmalloc((size_t)16u * K);
        float  *ad = xmalloc((size_t)16u * nb * sizeof(float));
        float  *res = xmalloc((size_t)16u * R * sizeof(float));
        float  *ref = xmalloc((size_t)16u * R * sizeof(float));
        float  *got = xmalloc((size_t)16u * R * sizeof(float));
        for (size_t i = 0; i < (size_t)R * K; i++) w[i] = (int8_t)((int)(rnd32() % 255u) - 127);
        for (uint32_t i = 0; i < R; i++) ws[i] = 0.01f * frand(1.0f);
        for (size_t i = 0; i < (size_t)16u * K; i++) aq[i] = (int8_t)((int)(rnd32() % 255u) - 127);
        for (size_t i = 0; i < (size_t)16u * nb; i++) ad[i] = 0.01f * fabsf(frand(1.0f)) + 1e-4f;
        for (size_t i = 0; i < (size_t)16u * R; i++) res[i] = frand(2.0f);

        pk_cu_buf bw, bf, bau, bad, bo;
        pk_cu_buf_alloc(c, &bw,  (size_t)R * K);
        pk_cu_buf_alloc(c, &bf,  R * sizeof(float));
        pk_cu_buf_alloc(c, &bau, (size_t)16u * K);
        pk_cu_buf_alloc(c, &bad, (size_t)16u * nb * sizeof(float));
        pk_cu_buf_alloc(c, &bo,  (size_t)16u * R * sizeof(float));
        pk_cu_upload(c, bw.ptr,  w,  (size_t)R * K);
        pk_cu_upload(c, bf.ptr,  ws, R * sizeof(float));
        pk_cu_upload(c, bau.ptr, aq, (size_t)16u * K);
        pk_cu_upload(c, bad.ptr, ad, (size_t)16u * nb * sizeof(float));

        for (int ti = 0; ti < 6; ti++) {
            uint32_t T = Ts[ti], flags = (ti & 1) ? 2u : 0u, wo = 0, wso = 0;
            memcpy(ref, res, (size_t)T * R * sizeof(float));
            pk_act a = { aq, ad, K, 32u, T };
            kr->gemm_q8(ref, R, w, ws, NULL, R, &a, (flags & 2u) != 0);
            if (flags & 2u) pk_cu_upload(c, bo.ptr, res, (size_t)T * R * sizeof(float));
            void *p[12] = { &bw.ptr, &bf.ptr, &bau.ptr, &bad.ptr, &bo.ptr,
                            &R, &K, &T, &R, &wo, &wso, &flags };
            c->cuLaunchKernel(c->fn.dec_gemm_q8, R / 16u, (T + 3u) / 4u, 1,
                              256, 1, 1, 0, c->xfer_stream, p, NULL);
            pk_cu_stream_sync(c, c->xfer_stream);
            pk_cu_download(c, got, bo.ptr, (size_t)T * R * sizeof(float));
            char lbl[48];
            snprintf(lbl, sizeof lbl, "dec_gemm_q8 T=%u fl=%u", T, flags);
            check_close(lbl, got, ref, (size_t)T * R, 1e-5f, 1e-5f);
            if (c->fn.dec_gemm_q8_mma) {
                if (flags & 2u) pk_cu_upload(c, bo.ptr, res, (size_t)T * R * sizeof(float));
                c->cuLaunchKernel(c->fn.dec_gemm_q8_mma, R / 16u, 1, 1,
                                  256, 1, 1, 0, c->xfer_stream, p, NULL);
                pk_cu_stream_sync(c, c->xfer_stream);
                pk_cu_download(c, got, bo.ptr, (size_t)T * R * sizeof(float));
                snprintf(lbl, sizeof lbl, "dec_gemm_q8_mma T=%u fl=%u", T, flags);
                check_close(lbl, got, ref, (size_t)T * R, 1e-5f, 1e-5f);
            }
        }

        /* the fused launches the decoder makes (cu_cohere.c, dec_launch_qkv and
         * dec_launch_pair): the same 256 rows as Q, K and V (128, 64, 64) and as
         * a gate and up pair (128, 128), each against ref's product of its rows */
        {
            const uint32_t r0[3] = { 0, 128, 192 }, rn[3] = { 128, 64, 64 };
            pk_cu_buf bx[3];
            for (int j = 0; j < 3; j++) pk_cu_buf_alloc(c, &bx[j], (size_t)16u * R * sizeof(float));
            for (int ti = 0; ti < 6; ti++) {
                uint32_t T = Ts[ti];
                pk_act a = { aq, ad, K, 32u, T };
                for (int pair = 0; pair < 2; pair++) {
                    const int nm = pair ? 2 : 3;
                    uint32_t ro[3], rr[3], wo3[3], wso3[3];
                    for (int j = 0; j < nm; j++) {
                        ro[j] = pair ? 128u * (uint32_t)j : r0[j];
                        rr[j] = pair ? 128u : rn[j];
                        wo3[j] = ro[j] * (K / 4u);
                        wso3[j] = ro[j];
                    }
                    void *pq[18] = { &bw.ptr, &bf.ptr, &bau.ptr, &bad.ptr, &bx[0].ptr, &bx[1].ptr, &bx[2].ptr,
                                     &rr[0], &rr[1], &rr[2], &K, &T, &wo3[0], &wso3[0], &wo3[1], &wso3[1],
                                     &wo3[2], &wso3[2] };
                    void *pp[14] = { &bw.ptr, &bf.ptr, &bau.ptr, &bad.ptr, &bx[0].ptr, &bx[1].ptr,
                                     &rr[0], &rr[1], &K, &T, &wo3[0], &wso3[0], &wo3[1], &wso3[1] };
                    for (int mma = 0; mma < 2; mma++) {
                        if (mma && T < 2u)
                            continue;  /* the decoder launches the mma forms for T 2 to 16 */
                        CUfunction f = pair ? (mma ? c->fn.dec_gemm_q8_pair_mma : c->fn.dec_gemm_q8_pair)
                                            : (mma ? c->fn.dec_gemm_q8_qkv_mma : c->fn.dec_gemm_q8_qkv);
                        c->cuLaunchKernel(f, (rr[0] + rr[1] + (pair ? 0u : rr[2])) / 16u, mma ? 1u : (T + 3u) / 4u, 1,
                                          256, 1, 1, 0, c->xfer_stream, pair ? pp : pq, NULL);
                        pk_cu_stream_sync(c, c->xfer_stream);
                        for (int j = 0; j < nm; j++) {
                            kr->gemm_q8(ref, rr[j], w + (size_t)ro[j] * K, ws + ro[j], NULL, rr[j], &a, 0);
                            pk_cu_download(c, got, bx[j].ptr, (size_t)T * rr[j] * sizeof(float));
                            char lbl[64];
                            snprintf(lbl, sizeof lbl, "dec_gemm_q8_%s%s T=%u out %d", pair ? "pair" : "qkv",
                                     mma ? "_mma" : "", T, j);
                            check_close(lbl, got, ref, (size_t)T * rr[j], 1e-5f, 1e-5f);
                        }
                    }
                }
            }
            for (int j = 0; j < 3; j++) pk_cu_buf_free(c, &bx[j]);
        }
        pk_cu_buf_free(c, &bw); pk_cu_buf_free(c, &bf);
        pk_cu_buf_free(c, &bau); pk_cu_buf_free(c, &bad); pk_cu_buf_free(c, &bo);
        free(w); free(ws); free(aq); free(ad); free(res); free(ref); free(got);
    }

    /* 3. dec_self_kv_store + dec_self_attn (GQA QH=8, KH=4, HD=128, fused Q8 out) */
    {
        uint32_t n_slots = 3, DL = 2, layer = 1, QH = 8, KH = 4, HD = 128, MT = 16;
        uint32_t Q = QH * HD, KV = KH * HD, h2 = HD / 2u, nb = Q / 32u;
        uint32_t n_run = 3, step_slots[3] = { 0, 2, 1 }, step_pos[3] = { 0, 3, 7 };
        float eps = 1e-5f, scale = 1.0f / sqrtf((float)HD);

        float *sk = calloc((size_t)n_slots * DL * KH * MT * HD, sizeof(float));
        float *sv = calloc((size_t)n_slots * DL * KH * MT * HD, sizeof(float));
        float *q  = xmalloc((size_t)n_run * Q * sizeof(float));
        float *k  = xmalloc((size_t)n_run * KV * sizeof(float));
        float *v  = xmalloc((size_t)n_run * KV * sizeof(float));
        float *par = xmalloc((size_t)2u * HD * sizeof(float));
        float *cr = xmalloc((size_t)n_run * h2 * sizeof(float));
        float *sr = xmalloc((size_t)n_run * h2 * sizeof(float));
        for (size_t i = 0; i < (size_t)n_slots * DL * KH * MT * HD; i++) { sk[i] = frand(0.5f); sv[i] = frand(0.5f); }
        for (size_t i = 0; i < (size_t)n_run * Q; i++)  q[i] = frand(1.0f);
        for (size_t i = 0; i < (size_t)n_run * KV; i++) { k[i] = frand(1.0f); v[i] = frand(1.0f); }
        for (size_t i = 0; i < 2u * HD; i++) par[i] = frand(1.0f);
        for (uint32_t t = 0; t < n_run; t++)
            for (uint32_t i = 0; i < h2; i++)
                pk_sincosf((float)step_pos[t] * powf(10000.0f, -2.0f * (float)i / (float)HD),
                           &sr[t * h2 + i], &cr[t * h2 + i]);

        /* CPU reference */
        float *ref_q = xmalloc((size_t)n_run * Q * sizeof(float));
        float *ref_o = xmalloc((size_t)n_run * Q * sizeof(float));
        float *ref_sk = xmalloc((size_t)n_slots * DL * KH * MT * HD * sizeof(float));
        float *ref_sv = xmalloc((size_t)n_slots * DL * KH * MT * HD * sizeof(float));
        memcpy(ref_q, q, (size_t)n_run * Q * sizeof(float));
        memcpy(ref_sk, sk, (size_t)n_slots * DL * KH * MT * HD * sizeof(float));
        memcpy(ref_sv, sv, (size_t)n_slots * DL * KH * MT * HD * sizeof(float));
        for (uint32_t t = 0; t < n_run; t++) {
            uint32_t sl = step_slots[t], pos = step_pos[t];
            for (uint32_t h = 0; h < QH; h++) {
                float *qp = ref_q + t * Q + h * HD;
                kr->rmsnorm(qp, HD, qp, HD, 1, HD, par, eps);
                for (uint32_t i = 0; i < h2; i++) {
                    float a = qp[i], b = qp[i + h2], cv = cr[t * h2 + i], sv_ = sr[t * h2 + i];
                    qp[i] = a * cv - b * sv_; qp[i + h2] = b * cv + a * sv_;
                }
            }
            for (uint32_t h = 0; h < KH; h++) {
                float kt[128];
                kr->rmsnorm(kt, HD, k + t * KV + h * HD, HD, 1, HD, par + HD, eps);
                size_t cb = (((size_t)sl * DL + layer) * KH + h) * MT * HD + (size_t)pos * HD;
                for (uint32_t i = 0; i < h2; i++) {
                    float a = kt[i], b = kt[i + h2], cv = cr[t * h2 + i], sv_ = sr[t * h2 + i];
                    ref_sk[cb + i] = a * cv - b * sv_; ref_sk[cb + i + h2] = b * cv + a * sv_;
                }
                memcpy(ref_sv + cb, v + t * KV + h * HD, HD * sizeof(float));
            }
            for (uint32_t h = 0; h < QH; h++) {
                uint32_t kh = h / (QH / KH);
                size_t cb = (((size_t)sl * DL + layer) * KH + kh) * MT * HD;
                float sc[32], mx = -1e30f;
                for (uint32_t j = 0; j <= pos; j++) {
                    float d = 0.0f;
                    for (uint32_t i = 0; i < HD; i++) d = pk_fmaf(ref_q[t * Q + h * HD + i], ref_sk[cb + j * HD + i], d);
                    sc[j] = d * scale; if (sc[j] > mx) mx = sc[j];
                }
                float lsum = 0.0f;
                for (uint32_t j = 0; j <= pos; j++) { sc[j] = pk_expf(sc[j] - mx); lsum += sc[j]; }
                for (uint32_t i = 0; i < HD; i++) {
                    float o = 0.0f;
                    for (uint32_t j = 0; j <= pos; j++) o = pk_fmaf(sc[j], ref_sv[cb + j * HD + i], o);
                    ref_o[t * Q + h * HD + i] = o / lsum;
                }
            }
        }

        pk_cu_buf bq, bk, bv, bsk, bsv, bpar, bc, bs, bsl, bpo, bou, bod;
        size_t kvsz = (size_t)n_slots * DL * KH * MT * HD * sizeof(float);
        pk_cu_buf_alloc(c, &bq, (size_t)n_run * Q * sizeof(float));
        pk_cu_buf_alloc(c, &bk, (size_t)n_run * KV * sizeof(float));
        pk_cu_buf_alloc(c, &bv, (size_t)n_run * KV * sizeof(float));
        pk_cu_buf_alloc(c, &bsk, kvsz); pk_cu_buf_alloc(c, &bsv, kvsz);
        pk_cu_buf_alloc(c, &bpar, 2u * HD * sizeof(float));
        pk_cu_buf_alloc(c, &bc, (size_t)n_run * h2 * sizeof(float));
        pk_cu_buf_alloc(c, &bs, (size_t)n_run * h2 * sizeof(float));
        pk_cu_buf_alloc(c, &bsl, n_run * sizeof(uint32_t));
        pk_cu_buf_alloc(c, &bpo, n_run * sizeof(uint32_t));
        pk_cu_buf_alloc(c, &bou, (size_t)n_run * Q);
        pk_cu_buf_alloc(c, &bod, (size_t)n_run * nb * sizeof(float));
        pk_cu_upload(c, bq.ptr, q, (size_t)n_run * Q * sizeof(float));
        pk_cu_upload(c, bk.ptr, k, (size_t)n_run * KV * sizeof(float));
        pk_cu_upload(c, bv.ptr, v, (size_t)n_run * KV * sizeof(float));
        pk_cu_upload(c, bsk.ptr, sk, kvsz); pk_cu_upload(c, bsv.ptr, sv, kvsz);
        pk_cu_upload(c, bpar.ptr, par, 2u * HD * sizeof(float));
        pk_cu_upload(c, bc.ptr, cr, (size_t)n_run * h2 * sizeof(float));
        pk_cu_upload(c, bs.ptr, sr, (size_t)n_run * h2 * sizeof(float));
        pk_cu_upload(c, bsl.ptr, step_slots, n_run * sizeof(uint32_t));
        pk_cu_upload(c, bpo.ptr, step_pos,   n_run * sizeof(uint32_t));

        uint32_t qno = 0, kno = HD;
        void *p1[19] = { &bq.ptr, &bk.ptr, &bv.ptr, &bsk.ptr, &bsv.ptr, &bpar.ptr,
                         &bc.ptr, &bs.ptr, &bsl.ptr, &bpo.ptr,
                         &layer, &DL, &QH, &KH, &HD, &MT, &qno, &kno, &eps };
        c->cuLaunchKernel(c->fn.dec_self_kv_store, QH + KH, n_run, 1, 128, 1, 1, 0, c->xfer_stream, p1, NULL);
        void *p2[13] = { &bq.ptr, &bsk.ptr, &bsv.ptr, &bou.ptr, &bod.ptr, &bsl.ptr, &bpo.ptr,
                         &layer, &DL, &QH, &KH, &MT, &scale };
        c->cuLaunchKernel(c->fn.dec_self_attn, QH, n_run, 1, 128, 1, 1, 0, c->xfer_stream, p2, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);

        int8_t *gq = xmalloc((size_t)n_run * Q);
        float  *gd = xmalloc((size_t)n_run * nb * sizeof(float));
        float  *got_o = xmalloc((size_t)n_run * Q * sizeof(float));
        pk_cu_download(c, gq, bou.ptr, (size_t)n_run * Q);
        pk_cu_download(c, gd, bod.ptr, (size_t)n_run * nb * sizeof(float));
        for (uint32_t t = 0; t < n_run; t++)
            for (uint32_t b = 0; b < nb; b++)
                for (uint32_t i = 0; i < 32u; i++)
                    got_o[t * Q + b * 32u + i] = (float)gq[t * Q + b * 32u + i] * gd[t * nb + b];
        check_close("dec_self_kv+attn_q8", got_o, ref_o, (size_t)n_run * Q, 2e-2f, 2e-2f);
        pk_cu_buf_free(c, &bq); pk_cu_buf_free(c, &bk); pk_cu_buf_free(c, &bv);
        pk_cu_buf_free(c, &bsk); pk_cu_buf_free(c, &bsv); pk_cu_buf_free(c, &bpar);
        pk_cu_buf_free(c, &bc); pk_cu_buf_free(c, &bs); pk_cu_buf_free(c, &bsl);
        pk_cu_buf_free(c, &bpo); pk_cu_buf_free(c, &bou); pk_cu_buf_free(c, &bod);
        free(sk); free(sv); free(q); free(k); free(v); free(par); free(cr); free(sr);
        free(ref_q); free(ref_o); free(ref_sk); free(ref_sv); free(gq); free(gd); free(got_o);
    }

    /* 4. dec_cross_kv_pack + dec_cross_attn_q8 (QH=8, HD=128, A=73) */
    {
        uint32_t n_slots = 2, DL = 1, layer = 0, QH = 8, HD = 128, Q = QH * HD, max_A = 96, A = 73;
        uint32_t slot = 1, n_run = 2, nb = Q / 32u;
        float eps = 1e-5f, scale = 1.0f / sqrtf((float)HD);
        float *xk  = xmalloc((size_t)A * Q * sizeof(float));
        float *xv  = xmalloc((size_t)A * Q * sizeof(float));
        float *q   = xmalloc((size_t)n_run * Q * sizeof(float));
        float *par = xmalloc((size_t)2u * HD * sizeof(float));
        for (size_t i = 0; i < (size_t)A * Q; i++) { xk[i] = frand(1.0f); xv[i] = frand(1.0f); }
        for (size_t i = 0; i < (size_t)n_run * Q; i++) q[i] = frand(1.0f);
        for (size_t i = 0; i < 2u * HD; i++) par[i] = frand(1.0f);

        /* CPU FP32 reference */
        float *ref_o = xmalloc((size_t)n_run * Q * sizeof(float));
        float *kn_xk = xmalloc((size_t)A * Q * sizeof(float));
        for (uint32_t a = 0; a < A; a++)
            for (uint32_t h = 0; h < QH; h++)
                kr->rmsnorm(kn_xk + a * Q + h * HD, HD, xk + a * Q + h * HD, HD, 1, HD, par + HD, eps);
        for (uint32_t t = 0; t < n_run; t++) {
            for (uint32_t h = 0; h < QH; h++) {
                float qn[128], sc[96], mx = -1e30f;
                kr->rmsnorm(qn, HD, q + t * Q + h * HD, HD, 1, HD, par, eps);
                for (uint32_t a = 0; a < A; a++) {
                    float d = 0.0f;
                    for (uint32_t i = 0; i < HD; i++) d = pk_fmaf(qn[i], kn_xk[a * Q + h * HD + i], d);
                    sc[a] = d * scale; if (sc[a] > mx) mx = sc[a];
                }
                float lsum = 0.0f;
                for (uint32_t a = 0; a < A; a++) { sc[a] = pk_expf(sc[a] - mx); lsum += sc[a]; }
                for (uint32_t i = 0; i < HD; i++) {
                    float o = 0.0f;
                    for (uint32_t a = 0; a < A; a++) o = pk_fmaf(sc[a], xv[a * Q + h * HD + i], o);
                    ref_o[t * Q + h * HD + i] = o / lsum;
                }
            }
        }

        pk_cu_buf bxk, bxv, bq, bpar, bckq, bcks, bcvq, bcvs, bsl, bsa, bou, bod;
        size_t cqsz = (size_t)n_slots * DL * QH * max_A * HD;
        size_t cssz = (size_t)n_slots * DL * QH * max_A * sizeof(float);
        pk_cu_buf_alloc(c, &bxk, (size_t)A * Q * sizeof(float));
        pk_cu_buf_alloc(c, &bxv, (size_t)A * Q * sizeof(float));
        pk_cu_buf_alloc(c, &bq,  (size_t)n_run * Q * sizeof(float));
        pk_cu_buf_alloc(c, &bpar, 2u * HD * sizeof(float));
        pk_cu_buf_alloc(c, &bckq, cqsz); pk_cu_buf_alloc(c, &bcks, cssz);
        pk_cu_buf_alloc(c, &bcvq, cqsz); pk_cu_buf_alloc(c, &bcvs, cssz);
        pk_cu_buf_alloc(c, &bsl, 2u * sizeof(uint32_t));
        pk_cu_buf_alloc(c, &bsa, 2u * sizeof(uint32_t));
        pk_cu_buf_alloc(c, &bou, (size_t)n_run * Q);
        pk_cu_buf_alloc(c, &bod, (size_t)n_run * nb * sizeof(float));
        pk_cu_upload(c, bxk.ptr, xk, (size_t)A * Q * sizeof(float));
        pk_cu_upload(c, bxv.ptr, xv, (size_t)A * Q * sizeof(float));
        pk_cu_upload(c, bq.ptr,  q,  (size_t)n_run * Q * sizeof(float));
        pk_cu_upload(c, bpar.ptr, par, 2u * HD * sizeof(float));
        uint32_t sls[2] = { slot, slot }, sas[2] = { 0, A };
        pk_cu_upload(c, bsl.ptr, sls, sizeof sls);
        pk_cu_upload(c, bsa.ptr, sas, sizeof sas);

        uint32_t qno = 0, kno = HD;
        void *p1[15] = { &bxk.ptr, &bxv.ptr, &bpar.ptr, &bckq.ptr, &bcks.ptr, &bcvq.ptr, &bcvs.ptr,
                         &slot, &layer, &DL, &QH, &max_A, &A, &kno, &eps };
        c->cuLaunchKernel(c->fn.dec_cross_kv_pack, QH, A, 1, 32, 1, 1, 0, c->xfer_stream, p1, NULL);
        void *p2[17] = { &bq.ptr, &bpar.ptr, &bckq.ptr, &bcks.ptr, &bcvq.ptr, &bcvs.ptr,
                         &bou.ptr, &bod.ptr, &bsl.ptr, &bsa.ptr,
                         &layer, &DL, &QH, &max_A, &qno, &eps, &scale };
        c->cuLaunchKernel(c->fn.dec_cross_attn_q8, QH, n_run, 1, 256, 1, 1, 0, c->xfer_stream, p2, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);

        int8_t *gq = xmalloc((size_t)n_run * Q);
        float  *gd = xmalloc((size_t)n_run * nb * sizeof(float));
        float  *got_o = xmalloc((size_t)n_run * Q * sizeof(float));
        pk_cu_download(c, gq, bou.ptr, (size_t)n_run * Q);
        pk_cu_download(c, gd, bod.ptr, (size_t)n_run * nb * sizeof(float));
        for (uint32_t t = 0; t < n_run; t++)
            for (uint32_t b = 0; b < nb; b++)
                for (uint32_t i = 0; i < 32u; i++)
                    got_o[t * Q + b * 32u + i] = (float)gq[t * Q + b * 32u + i] * gd[t * nb + b];
        check_close("dec_cross_kv+attn_q8", got_o, ref_o, (size_t)n_run * Q, 2e-2f, 3e-2f);
        pk_cu_buf_free(c, &bxk); pk_cu_buf_free(c, &bxv); pk_cu_buf_free(c, &bq);
        pk_cu_buf_free(c, &bpar); pk_cu_buf_free(c, &bckq); pk_cu_buf_free(c, &bcks);
        pk_cu_buf_free(c, &bcvq); pk_cu_buf_free(c, &bcvs); pk_cu_buf_free(c, &bsl);
        pk_cu_buf_free(c, &bsa); pk_cu_buf_free(c, &bou); pk_cu_buf_free(c, &bod);
        free(xk); free(xv); free(q); free(par); free(kn_xk); free(ref_o); free(gq); free(gd); free(got_o);
    }

    /* 5. dec_argmax (V=16384, n_run=4, exact first-maximum including ties & negatives) */
    {
        uint32_t V = 16384, n_run = 4;
        float *logits = xmalloc((size_t)n_run * V * sizeof(float));
        uint32_t ref[4], got[4];
        for (size_t i = 0; i < (size_t)n_run * V; i++) logits[i] = frand(10.0f) - 20.0f;
        /* Inject exact tie in row 1 and all-negative max in row 2 */
        logits[1 * V + 1234] = 9.5f; logits[1 * V + 9876] = 9.5f;
        logits[2 * V + 16383] = -0.01f;
        for (uint32_t t = 0; t < n_run; t++) {
            uint32_t best = 0; float bv = logits[t * V];
            for (uint32_t i = 1; i < V; i++)
                if (logits[t * V + i] > bv) { bv = logits[t * V + i]; best = i; }
            ref[t] = best;
        }
        pk_cu_buf bl, bo;
        pk_cu_buf_alloc(c, &bl, (size_t)n_run * V * sizeof(float));
        pk_cu_buf_alloc(c, &bo, n_run * sizeof(uint32_t));
        pk_cu_upload(c, bl.ptr, logits, (size_t)n_run * V * sizeof(float));
        void *p[4] = { &bl.ptr, &bo.ptr, &n_run, &V };
        c->cuLaunchKernel(c->fn.dec_argmax, n_run, 1, 1, 256, 1, 1, 0, c->xfer_stream, p, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bo.ptr, sizeof got);
        check_exact("dec_argmax V=16384", got, ref, sizeof ref);
        pk_cu_buf_free(c, &bl); pk_cu_buf_free(c, &bo);
        free(logits);
    }
}

/* --------------------------------------------------- Qwen3 decoder --- */

static void test_qwen_dec(pk_cu_ctx *c) {
    /* 1. qw_embed_prompt (Q8 embedding + spliced audio frames + RoPE, bit-exact) */
    {
        uint32_t V = 128, H = 128, HD = 128, P = 19, A = 7, pos0 = 5;
        int8_t *wq = xmalloc((size_t)V * H);
        float  *ws = xmalloc(V * sizeof(float));
        float  *rope = xmalloc((HD / 2u) * sizeof(float));
        float  *F = xmalloc((V + HD / 2u) * sizeof(float));
        float  *audio = xmalloc((size_t)A * H * sizeof(float));
        uint32_t prompt[19], aidx[19];
        for (size_t i = 0; i < (size_t)V * H; i++) wq[i] = (int8_t)((int)(rnd32() % 255u) - 127);
        for (uint32_t i = 0; i < V; i++) ws[i] = frand(0.05f);
        for (uint32_t i = 0; i < HD / 2u; i++) rope[i] = powf(1e6f, -2.0f * (float)i / (float)HD);
        memcpy(F, ws, V * sizeof(float));
        memcpy(F + V, rope, (HD / 2u) * sizeof(float));
        for (size_t i = 0; i < (size_t)A * H; i++) audio[i] = frand(2.0f);
        uint32_t an = 0;
        for (uint32_t t = 0; t < P; t++) {
            prompt[t] = rnd32() % V;
            if (t >= 4 && t < 4 + A) aidx[t] = an++;
            else                     aidx[t] = UINT32_MAX;
        }
        float *ref_h = xmalloc((size_t)P * H * sizeof(float));
        float *ref_c = xmalloc((size_t)P * (HD / 2u) * sizeof(float));
        float *ref_s = xmalloc((size_t)P * (HD / 2u) * sizeof(float));
        for (uint32_t t = 0; t < P; t++) {
            if (aidx[t] != UINT32_MAX) {
                memcpy(ref_h + (size_t)t * H, audio + (size_t)aidx[t] * H, H * sizeof(float));
            } else {
                uint32_t r = prompt[t], pan = r / 16u, loc = r % 16u;
                const int8_t *pp = wq + (size_t)pan * H * 16u;
                for (uint32_t k = 0; k < H; k++)
                    ref_h[(size_t)t * H + k] = (float)pp[(k / 4u) * 64u + loc * 4u + (k % 4u)] * ws[r];
            }
            for (uint32_t i = 0; i < HD / 2u; i++)
                pk_sincosf((float)(pos0 + t) * rope[i], &ref_s[(size_t)t * (HD / 2u) + i],
                           &ref_c[(size_t)t * (HD / 2u) + i]);
        }
        pk_cu_buf bw, bf, bp, ba, bau, bh, bc, bs;
        pk_cu_buf_alloc(c, &bw,  (size_t)V * H);
        pk_cu_buf_alloc(c, &bf,  (V + HD / 2u) * sizeof(float));
        pk_cu_buf_alloc(c, &bp,  sizeof prompt);
        pk_cu_buf_alloc(c, &ba,  sizeof aidx);
        pk_cu_buf_alloc(c, &bau, (size_t)A * H * sizeof(float));
        pk_cu_buf_alloc(c, &bh,  (size_t)P * H * sizeof(float));
        pk_cu_buf_alloc(c, &bc,  (size_t)P * (HD / 2u) * sizeof(float));
        pk_cu_buf_alloc(c, &bs,  (size_t)P * (HD / 2u) * sizeof(float));
        pk_cu_upload(c, bw.ptr,  wq, (size_t)V * H);
        pk_cu_upload(c, bf.ptr,  F,  (V + HD / 2u) * sizeof(float));
        pk_cu_upload(c, bp.ptr,  prompt, sizeof prompt);
        pk_cu_upload(c, ba.ptr,  aidx,   sizeof aidx);
        pk_cu_upload(c, bau.ptr, audio,  (size_t)A * H * sizeof(float));
        uint32_t ew = 0, ews = 0, ro = V, isf = 0;
        void *p[16] = { &bw.ptr, &bf.ptr, &bp.ptr, &ba.ptr, &bau.ptr,
                        &bh.ptr, &bc.ptr, &bs.ptr,
                        &P, &H, &HD, &pos0, &ew, &ews, &ro, &isf };
        c->cuLaunchKernel(c->fn.qw_embed_prompt, P, 1, 1, 256, 1, 1, 0, c->xfer_stream, p, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        float *gh = xmalloc((size_t)P * H * sizeof(float));
        float *gc = xmalloc((size_t)P * (HD / 2u) * sizeof(float));
        float *gs = xmalloc((size_t)P * (HD / 2u) * sizeof(float));
        pk_cu_download(c, gh, bh.ptr, (size_t)P * H * sizeof(float));
        pk_cu_download(c, gc, bc.ptr, (size_t)P * (HD / 2u) * sizeof(float));
        pk_cu_download(c, gs, bs.ptr, (size_t)P * (HD / 2u) * sizeof(float));
        check_exact("qw_embed_prompt h",   gh, ref_h, (size_t)P * H * sizeof(float));
        check_exact("qw_embed_prompt cos", gc, ref_c, (size_t)P * (HD / 2u) * sizeof(float));
        check_exact("qw_embed_prompt sin", gs, ref_s, (size_t)P * (HD / 2u) * sizeof(float));
        pk_cu_buf_free(c, &bw); pk_cu_buf_free(c, &bf); pk_cu_buf_free(c, &bp);
        pk_cu_buf_free(c, &ba); pk_cu_buf_free(c, &bau); pk_cu_buf_free(c, &bh);
        pk_cu_buf_free(c, &bc); pk_cu_buf_free(c, &bs);
        free(wq); free(ws); free(rope); free(F); free(audio);
        free(ref_h); free(ref_c); free(ref_s); free(gh); free(gc); free(gs);
    }

    /* 2. qw_prefill_kv_store + qw_prefill_attn_tf32_dk128 (causal GQA, multiple T) */
    const uint32_t ts_cases[] = { 1, 15, 16, 17, 37, 100 };
    for (size_t ci = 0; ci < sizeof ts_cases / sizeof ts_cases[0]; ci++) {
        uint32_t T = ts_cases[ci], QH = 4, KH = 2, HD = 128, DL = 2, MT = 128;
        uint32_t Qdim = QH * HD, Kdim = KH * HD, nb = Qdim / 32u;
        uint32_t slot = 1, layer = 1, pos0 = 0;
        float eps = 1e-6f, scale = 1.0f / sqrtf((float)HD);

        float *Q    = xmalloc((size_t)T * Qdim * sizeof(float));
        float *K    = xmalloc((size_t)T * Kdim * sizeof(float));
        float *V    = xmalloc((size_t)T * Kdim * sizeof(float));
        float *par  = xmalloc(2u * HD * sizeof(float));
        float *cosr = xmalloc((size_t)T * (HD / 2u) * sizeof(float));
        float *sinr = xmalloc((size_t)T * (HD / 2u) * sizeof(float));
        for (size_t i = 0; i < (size_t)T * Qdim; i++) Q[i] = frand(1.2f);
        for (size_t i = 0; i < (size_t)T * Kdim; i++) { K[i] = frand(1.2f); V[i] = frand(1.2f); }
        for (uint32_t i = 0; i < 2u * HD; i++) par[i] = frand(1.0f) + 1.0f;
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t i = 0; i < HD / 2u; i++) {
                float f = powf(1e6f, -2.0f * (float)i / (float)HD);
                pk_sincosf((float)t * f, &sinr[t * (HD / 2u) + i], &cosr[t * (HD / 2u) + i]);
            }

        /* CPU reference: QK RMSNorm + RoPE + causal GQA attention */
        float *Qr = xmalloc((size_t)T * Qdim * sizeof(float));
        float *Kr = xmalloc((size_t)T * Kdim * sizeof(float));
        memcpy(Qr, Q, (size_t)T * Qdim * sizeof(float));
        memcpy(Kr, K, (size_t)T * Kdim * sizeof(float));
        for (uint32_t t = 0; t < T; t++) {
            const float *cc = cosr + t * (HD / 2u), *ss = sinr + t * (HD / 2u);
            for (uint32_t h = 0; h < QH; h++) {
                float *x = Qr + (size_t)t * Qdim + h * HD;
                kr->rmsnorm(x, HD, x, HD, 1, HD, par, eps);
                for (uint32_t i = 0; i < HD / 2u; i++) {
                    float a = x[i], b = x[i + HD / 2u];
                    x[i] = a * cc[i] - b * ss[i];
                    x[i + HD / 2u] = b * cc[i] + a * ss[i];
                }
            }
            for (uint32_t h = 0; h < KH; h++) {
                float *x = Kr + (size_t)t * Kdim + h * HD;
                kr->rmsnorm(x, HD, x, HD, 1, HD, par + HD, eps);
                for (uint32_t i = 0; i < HD / 2u; i++) {
                    float a = x[i], b = x[i + HD / 2u];
                    x[i] = a * cc[i] - b * ss[i];
                    x[i + HD / 2u] = b * cc[i] + a * ss[i];
                }
            }
        }
        float *ref_o = xmalloc((size_t)T * Qdim * sizeof(float));
        float *sc = xmalloc(T * sizeof(float));
        for (uint32_t qh = 0; qh < QH; qh++) {
            uint32_t kh = qh / (QH / KH);
            for (uint32_t i = 0; i < T; i++) {
                const float *qi = Qr + (size_t)i * Qdim + qh * HD;
                for (uint32_t j = 0; j <= i; j++) {
                    const float *kj = Kr + (size_t)j * Kdim + kh * HD;
                    float dot = 0.0f;
                    for (uint32_t d = 0; d < HD; d++) dot = pk_fmaf(qi[d], kj[d], dot);
                    sc[j] = dot;
                }
                kr->softmax(sc, i + 1u, scale);
                float *oi = ref_o + (size_t)i * Qdim + qh * HD;
                for (uint32_t d = 0; d < HD; d++) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j <= i; j++)
                        acc = pk_fmaf(sc[j], V[(size_t)j * Kdim + kh * HD + d], acc);
                    oi[d] = acc;
                }
            }
        }
        free(sc);

        size_t kv_q_bytes = (size_t)2u * DL * KH * MT * HD;
        size_t kv_s_bytes = (size_t)2u * DL * KH * MT * 4u * sizeof(uint16_t);
        pk_cu_buf bq, bk, bv, bpar, bc, bs, bsk, bsks, bsv, bsvs, bo, bau, bad;
        pk_cu_buf_alloc(c, &bq,   (size_t)T * Qdim * sizeof(float));
        pk_cu_buf_alloc(c, &bk,   (size_t)T * Kdim * sizeof(float));
        pk_cu_buf_alloc(c, &bv,   (size_t)T * Kdim * sizeof(float));
        pk_cu_buf_alloc(c, &bpar, 2u * HD * sizeof(float));
        pk_cu_buf_alloc(c, &bc,   (size_t)T * (HD / 2u) * sizeof(float));
        pk_cu_buf_alloc(c, &bs,   (size_t)T * (HD / 2u) * sizeof(float));
        pk_cu_buf_alloc(c, &bsk,  kv_q_bytes);
        pk_cu_buf_alloc(c, &bsks, kv_s_bytes);
        pk_cu_buf_alloc(c, &bsv,  kv_q_bytes);
        pk_cu_buf_alloc(c, &bsvs, kv_s_bytes);
        pk_cu_buf_alloc(c, &bo,   (size_t)T * Qdim * sizeof(float));
        pk_cu_buf_alloc(c, &bau,  (size_t)T * Qdim);
        pk_cu_buf_alloc(c, &bad,  (size_t)T * nb * sizeof(float));
        pk_cu_upload(c, bq.ptr,   Q,    (size_t)T * Qdim * sizeof(float));
        pk_cu_upload(c, bk.ptr,   K,    (size_t)T * Kdim * sizeof(float));
        pk_cu_upload(c, bv.ptr,   V,    (size_t)T * Kdim * sizeof(float));
        pk_cu_upload(c, bpar.ptr, par,  2u * HD * sizeof(float));
        pk_cu_upload(c, bc.ptr,   cosr, (size_t)T * (HD / 2u) * sizeof(float));
        pk_cu_upload(c, bs.ptr,   sinr, (size_t)T * (HD / 2u) * sizeof(float));

        uint32_t qno = 0, kno = HD;
        void *pkv[22] = { &bq.ptr, &bk.ptr, &bv.ptr, &bsk.ptr, &bsks.ptr, &bsv.ptr, &bsvs.ptr, &bpar.ptr,
                          &bc.ptr, &bs.ptr, &T, &slot, &layer, &DL, &QH, &KH, &HD, &MT,
                          &pos0, &qno, &kno, &eps };
        c->cuLaunchKernel(c->fn.qw_prefill_kv_store, QH + KH, T, 1, 32, 1, 1, 0, c->xfer_stream, pkv, NULL);

        CUdeviceptr zptr = 0;
        void *paf[10] = { &bq.ptr, &bk.ptr, &bv.ptr, &bo.ptr, &zptr, &zptr, &T, &QH, &KH, &scale };
        c->cuLaunchKernel(c->fn.qw_prefill_attn_tf32_dk128, QH, (T + 15u) / 16u, 1,
                          32, 1, 1, 0, c->xfer_stream, paf, NULL);
        void *paq[10] = { &bq.ptr, &bk.ptr, &bv.ptr, &bo.ptr, &bau.ptr, &bad.ptr, &T, &QH, &KH, &scale };
        c->cuLaunchKernel(c->fn.qw_prefill_attn_tf32_dk128, QH, (T + 15u) / 16u, 1,
                          32, 1, 1, 0, c->xfer_stream, paq, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);

        float  *got_o = xmalloc((size_t)T * Qdim * sizeof(float));
        int8_t *gq    = xmalloc((size_t)T * Qdim);
        float  *gd    = xmalloc((size_t)T * nb * sizeof(float));
        float  *got_q = xmalloc((size_t)T * Qdim * sizeof(float));
        pk_cu_download(c, got_o, bo.ptr,  (size_t)T * Qdim * sizeof(float));
        pk_cu_download(c, gq,    bau.ptr, (size_t)T * Qdim);
        pk_cu_download(c, gd,    bad.ptr, (size_t)T * nb * sizeof(float));
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t b = 0; b < nb; b++)
                for (uint32_t i = 0; i < 32u; i++)
                    got_q[(size_t)t * Qdim + b * 32u + i] = (float)gq[(size_t)t * Qdim + b * 32u + i] * gd[(size_t)t * nb + b];

        char lbl[96];
        snprintf(lbl, sizeof lbl, "qw_prefill_attn_tf32 T=%u f32", T);
        check_close(lbl, got_o, ref_o, (size_t)T * Qdim, 2e-3f, 5e-3f);
        snprintf(lbl, sizeof lbl, "qw_prefill_attn_tf32 T=%u q8", T);
        check_close(lbl, got_q, ref_o, (size_t)T * Qdim, 2e-2f, 3e-2f);

        /* Also test SK == NULL mode (ForcedAligner) + qw_dec_self_attn_g2 against stored INT8 KV! */
        if (T == 37) {
            void *pkv0[22] = { &bq.ptr, &bk.ptr, &bv.ptr, &zptr, &zptr, &zptr, &zptr, &bpar.ptr,
                               &bc.ptr, &bs.ptr, &T, &slot, &layer, &DL, &QH, &KH, &HD, &MT,
                               &pos0, &qno, &kno, &eps };
            c->cuLaunchKernel(c->fn.qw_prefill_kv_store, QH + KH, T, 1, 32, 1, 1, 0, c->xfer_stream, pkv0, NULL);

            /* Also overwrite position 36 via qw_dec_self_kv_store to verify the decode INT8 KV writer */
            {
                uint32_t one_sl = slot, one_pos = 36u;
                pk_cu_buf b1q, b1k, b1v, b1c, b1s, b1sl, b1p;
                pk_cu_buf_alloc(c, &b1q,  Qdim * sizeof(float));
                pk_cu_buf_alloc(c, &b1k,  Kdim * sizeof(float));
                pk_cu_buf_alloc(c, &b1v,  Kdim * sizeof(float));
                pk_cu_buf_alloc(c, &b1c,  (HD / 2u) * sizeof(float));
                pk_cu_buf_alloc(c, &b1s,  (HD / 2u) * sizeof(float));
                pk_cu_buf_alloc(c, &b1sl, sizeof one_sl);
                pk_cu_buf_alloc(c, &b1p,  sizeof one_pos);
                pk_cu_upload(c, b1q.ptr,  Q + (size_t)36 * Qdim, Qdim * sizeof(float));
                pk_cu_upload(c, b1k.ptr,  K + (size_t)36 * Kdim, Kdim * sizeof(float));
                pk_cu_upload(c, b1v.ptr,  V + (size_t)36 * Kdim, Kdim * sizeof(float));
                pk_cu_upload(c, b1c.ptr,  cosr + (size_t)36 * (HD / 2u), (HD / 2u) * sizeof(float));
                pk_cu_upload(c, b1s.ptr,  sinr + (size_t)36 * (HD / 2u), (HD / 2u) * sizeof(float));
                pk_cu_upload(c, b1sl.ptr, &one_sl, sizeof one_sl);
                pk_cu_upload(c, b1p.ptr,  &one_pos, sizeof one_pos);
                void *pdv[20] = { &b1q.ptr, &b1k.ptr, &b1v.ptr,
                                  &bsk.ptr, &bsks.ptr, &bsv.ptr, &bsvs.ptr, &bpar.ptr,
                                  &b1c.ptr, &b1s.ptr, &b1sl.ptr, &b1p.ptr,
                                  &layer, &DL, &QH, &KH, &MT, &qno, &kno, &eps };
                c->cuLaunchKernel(c->fn.qw_dec_self_kv_store, QH + KH, 1, 1, 32, 1, 1, 0, c->xfer_stream, pdv, NULL);
                pk_cu_stream_sync(c, c->xfer_stream);
                float *got_q36 = xmalloc(Qdim * sizeof(float));
                pk_cu_download(c, got_q36, b1q.ptr, Qdim * sizeof(float));
                check_close("qw_dec_self_kv_store Q", got_q36, Qr + (size_t)36 * Qdim, Qdim, 1e-5f, 1e-5f);
                free(got_q36);
                pk_cu_buf_free(c, &b1q); pk_cu_buf_free(c, &b1k); pk_cu_buf_free(c, &b1v);
                pk_cu_buf_free(c, &b1c); pk_cu_buf_free(c, &b1s); pk_cu_buf_free(c, &b1sl); pk_cu_buf_free(c, &b1p);
            }

            /* Test qw_dec_self_attn_g2 (n_splits=1 AND Split-K n_splits=4 + reduce) on pos 0, 6, 36 */
            uint32_t n_run = 3;
            uint32_t sls[3] = { slot, slot, slot }, poss[3] = { 0, 6, 36 };
            float *Qd = xmalloc((size_t)n_run * Qdim * sizeof(float));
            float *rd = xmalloc((size_t)n_run * Qdim * sizeof(float));
            for (uint32_t r = 0; r < n_run; r++) {
                memcpy(Qd + (size_t)r * Qdim, Qr + (size_t)poss[r] * Qdim, Qdim * sizeof(float));
                memcpy(rd + (size_t)r * Qdim, ref_o + (size_t)poss[r] * Qdim, Qdim * sizeof(float));
            }
            pk_cu_buf bqd, bsl, bpos, bdu, bdd, bpart;
            pk_cu_buf_alloc(c, &bqd,   (size_t)n_run * Qdim * sizeof(float));
            pk_cu_buf_alloc(c, &bsl,   sizeof sls);
            pk_cu_buf_alloc(c, &bpos,  sizeof poss);
            pk_cu_buf_alloc(c, &bdu,   (size_t)n_run * Qdim);
            pk_cu_buf_alloc(c, &bdd,   (size_t)n_run * nb * sizeof(float));
            pk_cu_buf_alloc(c, &bpart, (size_t)n_run * QH * 4u * 130u * sizeof(float));
            pk_cu_upload(c, bqd.ptr,  Qd,   (size_t)n_run * Qdim * sizeof(float));
            pk_cu_upload(c, bsl.ptr,  sls,  sizeof sls);
            pk_cu_upload(c, bpos.ptr, poss, sizeof poss);
            int8_t *dq  = xmalloc((size_t)n_run * Qdim);
            float  *dd  = xmalloc((size_t)n_run * nb * sizeof(float));
            float  *do_ = xmalloc((size_t)n_run * Qdim * sizeof(float));
            const uint32_t splits[2] = { 1u, 4u };
            for (int si = 0; si < 2; si++) {
                uint32_t ns = splits[si];
                void *pda[17] = { &bqd.ptr, &bsk.ptr, &bsks.ptr, &bsv.ptr, &bsvs.ptr,
                                  &bdu.ptr, &bdd.ptr, &bpart.ptr,
                                  &bsl.ptr, &bpos.ptr, &layer, &DL, &QH, &KH, &MT, &ns, &scale };
                c->cuLaunchKernel(c->fn.qw_dec_self_attn_g2, KH, n_run, ns,
                                  256, 1, 1, 0, c->xfer_stream, pda, NULL);
                if (ns > 1u) {
                    void *pdr[5] = { &bpart.ptr, &bdu.ptr, &bdd.ptr, &QH, &ns };
                    c->cuLaunchKernel(c->fn.qw_dec_self_attn_reduce, QH, n_run, 1,
                                      32, 1, 1, 0, c->xfer_stream, pdr, NULL);
                }
                pk_cu_stream_sync(c, c->xfer_stream);
                pk_cu_download(c, dq, bdu.ptr, (size_t)n_run * Qdim);
                pk_cu_download(c, dd, bdd.ptr, (size_t)n_run * nb * sizeof(float));
                for (uint32_t r = 0; r < n_run; r++)
                    for (uint32_t b = 0; b < nb; b++)
                        for (uint32_t i = 0; i < 32u; i++)
                            do_[(size_t)r * Qdim + b * 32u + i] = (float)dq[(size_t)r * Qdim + b * 32u + i] * dd[(size_t)r * nb + b];
                check_close(ns == 1u ? "qw_dec_self_attn_g2(sp=1)" : "qw_dec_self_attn_g2(sp=4)",
                            do_, rd, (size_t)n_run * Qdim, 2.5e-2f, 4e-2f);
            }
            pk_cu_buf_free(c, &bqd); pk_cu_buf_free(c, &bsl); pk_cu_buf_free(c, &bpos);
            pk_cu_buf_free(c, &bdu); pk_cu_buf_free(c, &bdd); pk_cu_buf_free(c, &bpart);
            free(Qd); free(rd); free(dq); free(dd); free(do_);
        }

        pk_cu_buf_free(c, &bq); pk_cu_buf_free(c, &bk); pk_cu_buf_free(c, &bv);
        pk_cu_buf_free(c, &bpar); pk_cu_buf_free(c, &bc); pk_cu_buf_free(c, &bs);
        pk_cu_buf_free(c, &bsk); pk_cu_buf_free(c, &bsks);
        pk_cu_buf_free(c, &bsv); pk_cu_buf_free(c, &bsvs);
        pk_cu_buf_free(c, &bo); pk_cu_buf_free(c, &bau); pk_cu_buf_free(c, &bad);
        free(Q); free(K); free(V); free(par); free(cosr); free(sinr);
        free(Qr); free(Kr); free(ref_o); free(got_o); free(gq); free(gd); free(got_q);
    }

    /* 3. qw_gather_rows (exact) */
    {
        uint32_t P = 41, N = 11, H = 1024;
        float *in  = xmalloc((size_t)P * H * sizeof(float));
        float *ref = xmalloc((size_t)N * H * sizeof(float));
        float *got = xmalloc((size_t)N * H * sizeof(float));
        uint32_t idx[11] = { 0, 3, 7, 12, 13, 19, 25, 30, 31, 39, 40 };
        for (size_t i = 0; i < (size_t)P * H; i++) in[i] = frand(3.0f);
        for (uint32_t i = 0; i < N; i++) memcpy(ref + (size_t)i * H, in + (size_t)idx[i] * H, H * sizeof(float));
        pk_cu_buf bi, bx, bo;
        pk_cu_buf_alloc(c, &bi, (size_t)P * H * sizeof(float));
        pk_cu_buf_alloc(c, &bx, sizeof idx);
        pk_cu_buf_alloc(c, &bo, (size_t)N * H * sizeof(float));
        pk_cu_upload(c, bi.ptr, in, (size_t)P * H * sizeof(float));
        pk_cu_upload(c, bx.ptr, idx, sizeof idx);
        void *p[5] = { &bi.ptr, &bx.ptr, &bo.ptr, &N, &H };
        c->cuLaunchKernel(c->fn.qw_gather_rows, N, 1, 1, 256, 1, 1, 0, c->xfer_stream, p, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bo.ptr, (size_t)N * H * sizeof(float));
        check_exact("qw_gather_rows", got, ref, (size_t)N * H * sizeof(float));
        pk_cu_buf_free(c, &bi); pk_cu_buf_free(c, &bx); pk_cu_buf_free(c, &bo);
        free(in); free(ref); free(got);
    }

    /* 4. qw_argmax_strided (exact, including padded tail > all real values & ties) */
    {
        uint32_t N = 5, lstride = 5008, nc = 5000;
        float *logits = xmalloc((size_t)N * lstride * sizeof(float));
        uint32_t ref[5], got[5];
        for (uint32_t r = 0; r < N; r++) {
            float *row = logits + (size_t)r * lstride;
            for (uint32_t j = 0; j < nc; j++) row[j] = (r == 1) ? (-10.0f - frand(5.0f)) : frand(5.0f);
            /* Zero-padded tail is strictly greater than all real values on row 1 */
            for (uint32_t j = nc; j < lstride; j++) row[j] = 0.0f;
            if (r == 2) { row[1234] = 99.0f; row[4321] = 99.0f; } /* first-max tiebreak */
            if (r == 3) { row[nc - 1] = 100.0f; }                 /* last valid col */
            if (r == 4) { row[0] = 100.0f; }                      /* first valid col */
            uint32_t best = 0;
            for (uint32_t j = 1; j < nc; j++) if (row[j] > row[best]) best = j;
            ref[r] = best;
        }
        pk_cu_buf bl, bo;
        pk_cu_buf_alloc(c, &bl, (size_t)N * lstride * sizeof(float));
        pk_cu_buf_alloc(c, &bo, sizeof got);
        pk_cu_upload(c, bl.ptr, logits, (size_t)N * lstride * sizeof(float));
        void *p[5] = { &bl.ptr, &bo.ptr, &N, &lstride, &nc };
        c->cuLaunchKernel(c->fn.qw_argmax_strided, N, 1, 1, 256, 1, 1, 0, c->xfer_stream, p, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bo.ptr, sizeof got);
        check_exact("qw_argmax_strided", got, ref, sizeof got);
        pk_cu_buf_free(c, &bl); pk_cu_buf_free(c, &bo);
        free(logits);
    }
}

/* --------------------------------------------------- Qwen3 encoder --- */

static void test_qwen_enc(pk_cu_ctx *c) {
    /* 1. qw_conv0_gelu_q8 + qw_im2col_copy_q8 (bit-exact vs ref conv3x3s2 + gelu + quantize + im2col) */
    {
        const uint32_t cases[][4] = {
            { 3, 17, 19, 96 },
            { 2, 100, 128, 96 },
        };
        for (size_t ci = 0; ci < 2; ci++) {
            uint32_t B = cases[ci][0], Ti = cases[ci][1], Fi = cases[ci][2], C = cases[ci][3];
            uint32_t To = (Ti + 1) / 2, Fo = (Fi + 1) / 2, nb_c = C / 32;
            uint32_t T2 = (To + 1) / 2, F2 = (Fo + 1) / 2, rows2 = B * T2 * F2, K2 = 9 * C, nb2 = K2 / 32;
            size_t in_n = (size_t)B * Ti * Fi;
            size_t out_n = (size_t)B * To * Fo * C;
            float  *in    = xmalloc(in_n * sizeof(float));
            float  *par   = xmalloc((size_t)C * 10 * sizeof(float));
            float  *ref_f = xmalloc(out_n * sizeof(float));
            int8_t *ref_q = xmalloc(out_n);
            float  *ref_d = xmalloc((out_n / 32) * sizeof(float));
            int8_t *got_q = xmalloc(out_n);
            float  *got_d = xmalloc((out_n / 32) * sizeof(float));
            for (size_t i = 0; i < in_n; i++) in[i] = frand(2.0f);
            for (size_t i = 0; i < (size_t)C * 10; i++) par[i] = frand(0.5f);
            for (uint32_t b = 0; b < B; b++) {
                float *ob = ref_f + (size_t)b * To * Fo * C;
                kr->conv3x3s2(ob, in + (size_t)b * Ti * Fi, 0, Ti, Fi, C, 0,
                              par, par + (size_t)C * 9, 0, 0, To);
                kr->gelu(ob, (size_t)To * Fo * C);
            }
            pk_act act1 = { ref_q, ref_d, C, 32, B * To * Fo };
            kr->quantize(&act1, ref_f, C);

            pk_cu_buf bi, bp, bu, bd, b2u, b2d;
            pk_cu_buf_alloc(c, &bi,  in_n * sizeof(float));
            pk_cu_buf_alloc(c, &bp,  (size_t)C * 10 * sizeof(float));
            pk_cu_buf_alloc(c, &bu,  out_n);
            pk_cu_buf_alloc(c, &bd,  (out_n / 32) * sizeof(float));
            pk_cu_buf_alloc(c, &b2u, (size_t)rows2 * K2);
            pk_cu_buf_alloc(c, &b2d, (size_t)rows2 * nb2 * sizeof(float));
            pk_cu_upload(c, bi.ptr, in, in_n * sizeof(float));
            pk_cu_upload(c, bp.ptr, par, (size_t)C * 10 * sizeof(float));
            uint32_t wo = 0, boff = C * 9;
            void *p[10] = { &bi.ptr, &bp.ptr, &bu.ptr, &bd.ptr, &B, &Ti, &Fi, &C, &wo, &boff };
            c->cuLaunchKernel(c->fn.qw_conv0_gelu_q8, (C + 63) / 64, Fo, B * ((To + 3) / 4),
                              64, 1, 1, 0, c->xfer_stream, p, NULL);
            void *p2[8] = { &bu.ptr, &bd.ptr, &b2u.ptr, &b2d.ptr, &B, &To, &Fo, &C };
            c->cuLaunchKernel(c->fn.qw_im2col_copy_q8, 9 * ((nb_c + 15) / 16), F2, B * T2,
                              128, 1, 1, 0, c->xfer_stream, p2, NULL);
            pk_cu_stream_sync(c, c->xfer_stream);
            pk_cu_download(c, got_q, bu.ptr, out_n);
            pk_cu_download(c, got_d, bd.ptr, (out_n / 32) * sizeof(float));
            check_exact(ci == 0 ? "qw_conv0_gelu_q8.q(odd)" : "qw_conv0_gelu_q8.q(100x128)",
                        got_q, ref_q, out_n);
            check_exact(ci == 0 ? "qw_conv0_gelu_q8.d(odd)" : "qw_conv0_gelu_q8.d(100x128)",
                        got_d, ref_d, (out_n / 32) * sizeof(float));

            /* Verify qw_im2col_copy_q8 matches ref im2col + quantize bit-for-bit */
            float  *patch  = xmalloc((size_t)K2 * sizeof(float));
            int8_t *ref2_q = xmalloc((size_t)rows2 * K2);
            float  *ref2_d = xmalloc((size_t)rows2 * nb2 * sizeof(float));
            int8_t *got2_q = xmalloc((size_t)rows2 * K2);
            float  *got2_d = xmalloc((size_t)rows2 * nb2 * sizeof(float));
            for (uint32_t b = 0; b < B; b++) {
                const float *inb = ref_f + (size_t)b * To * Fo * C;
                for (uint32_t t = 0; t < T2; t++) {
                    for (uint32_t f = 0; f < F2; f++) {
                        for (int dt = 0; dt < 3; dt++) {
                            for (int df = 0; df < 3; df++) {
                                int ti = 2 * (int)t + dt - 1, fi = 2 * (int)f + df - 1;
                                float *dst = patch + (size_t)(3 * dt + df) * C;
                                if (ti < 0 || ti >= (int)To || fi < 0 || fi >= (int)Fo)
                                    memset(dst, 0, C * sizeof(float));
                                else
                                    memcpy(dst, inb + ((size_t)ti * Fo + (size_t)fi) * C, C * sizeof(float));
                            }
                        }
                        uint32_t row = (b * T2 + t) * F2 + f;
                        pk_act sub = { ref2_q + (size_t)row * K2, ref2_d + (size_t)row * nb2, K2, 32, 1 };
                        kr->quantize(&sub, patch, K2);
                    }
                }
            }
            pk_cu_download(c, got2_q, b2u.ptr, (size_t)rows2 * K2);
            pk_cu_download(c, got2_d, b2d.ptr, (size_t)rows2 * nb2 * sizeof(float));
            check_exact(ci == 0 ? "qw_im2col_copy_q8.q(odd)" : "qw_im2col_copy_q8.q(100x128)",
                        got2_q, ref2_q, (size_t)rows2 * K2);
            check_exact(ci == 0 ? "qw_im2col_copy_q8.d(odd)" : "qw_im2col_copy_q8.d(100x128)",
                        got2_d, ref2_d, (size_t)rows2 * nb2 * sizeof(float));

            pk_cu_buf_free(c, &bi); pk_cu_buf_free(c, &bp);
            pk_cu_buf_free(c, &bu); pk_cu_buf_free(c, &bd);
            pk_cu_buf_free(c, &b2u); pk_cu_buf_free(c, &b2d);
            free(in); free(par); free(ref_f); free(ref_q); free(ref_d); free(got_q); free(got_d);
            free(patch); free(ref2_q); free(ref2_d); free(got2_q); free(got2_d);
        }
    }

    /* 2. qw_im2col_q8 (bit-exact vs ref im2col + quantize, C=96 and C=480) */
    {
        const uint32_t cases[][4] = {
            { 3, 13, 16, 96 },
            { 2, 25, 32, 480 },
        };
        for (size_t ci = 0; ci < 2; ci++) {
            uint32_t B = cases[ci][0], Ti = cases[ci][1], Fi = cases[ci][2], C = cases[ci][3];
            uint32_t To = (Ti + 1) / 2, Fo = (Fi + 1) / 2, rows = B * To * Fo, K = 9 * C, nb = K / 32;
            size_t in_n = (size_t)B * Ti * Fi * C;
            float  *in    = xmalloc(in_n * sizeof(float));
            float  *patch = xmalloc((size_t)K * sizeof(float));
            int8_t *ref_q = xmalloc((size_t)rows * K);
            float  *ref_d = xmalloc((size_t)rows * nb * sizeof(float));
            int8_t *got_q = xmalloc((size_t)rows * K);
            float  *got_d = xmalloc((size_t)rows * nb * sizeof(float));
            for (size_t i = 0; i < in_n; i++) in[i] = frand(3.0f);
            for (uint32_t b = 0; b < B; b++) {
                const float *inb = in + (size_t)b * Ti * Fi * C;
                for (uint32_t t = 0; t < To; t++) {
                    for (uint32_t f = 0; f < Fo; f++) {
                        for (int dt = 0; dt < 3; dt++) {
                            for (int df = 0; df < 3; df++) {
                                int ti = 2 * (int)t + dt - 1, fi = 2 * (int)f + df - 1;
                                float *dst = patch + (size_t)(3 * dt + df) * C;
                                if (ti < 0 || ti >= (int)Ti || fi < 0 || fi >= (int)Fi)
                                    memset(dst, 0, C * sizeof(float));
                                else
                                    memcpy(dst, inb + ((size_t)ti * Fi + (size_t)fi) * C, C * sizeof(float));
                            }
                        }
                        uint32_t row = (b * To + t) * Fo + f;
                        pk_act sub = { ref_q + (size_t)row * K, ref_d + (size_t)row * nb, K, 32, 1 };
                        kr->quantize(&sub, patch, K);
                    }
                }
            }
            pk_cu_buf bi, bu, bd;
            pk_cu_buf_alloc(c, &bi, in_n * sizeof(float));
            pk_cu_buf_alloc(c, &bu, (size_t)rows * K);
            pk_cu_buf_alloc(c, &bd, (size_t)rows * nb * sizeof(float));
            pk_cu_upload(c, bi.ptr, in, in_n * sizeof(float));
            void *p[7] = { &bi.ptr, &bu.ptr, &bd.ptr, &B, &Ti, &Fi, &C };
            uint32_t nb_c = C / 32;
            c->cuLaunchKernel(c->fn.qw_im2col_q8, 9 * ((nb_c + 15) / 16), Fo, B * To,
                              128, 1, 1, 0, c->xfer_stream, p, NULL);
            pk_cu_stream_sync(c, c->xfer_stream);
            pk_cu_download(c, got_q, bu.ptr, (size_t)rows * K);
            pk_cu_download(c, got_d, bd.ptr, (size_t)rows * nb * sizeof(float));
            check_exact(ci == 0 ? "qw_im2col_q8.q(96)" : "qw_im2col_q8.q(480)",
                        got_q, ref_q, (size_t)rows * K);
            check_exact(ci == 0 ? "qw_im2col_q8.d(96)" : "qw_im2col_q8.d(480)",
                        got_d, ref_d, (size_t)rows * nb * sizeof(float));
            pk_cu_buf_free(c, &bi); pk_cu_buf_free(c, &bu); pk_cu_buf_free(c, &bd);
            free(in); free(patch); free(ref_q); free(ref_d); free(got_q); free(got_d);
        }
    }

    /* 3. qw_enc_add_pos (bit-exact across multiple 13-frame chunks + tail) */
    {
        uint32_t A = 35, D = 896, T3 = 13, po = 17;
        float *x   = xmalloc((size_t)A * D * sizeof(float));
        float *par = xmalloc(((size_t)po + (size_t)T3 * D) * sizeof(float));
        float *ref = xmalloc((size_t)A * D * sizeof(float));
        float *got = xmalloc((size_t)A * D * sizeof(float));
        for (size_t i = 0; i < (size_t)A * D; i++) x[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)po + (size_t)T3 * D; i++) par[i] = frand(1.0f);
        for (uint32_t t = 0; t < A; t++)
            for (uint32_t d = 0; d < D; d++)
                ref[(size_t)t * D + d] = x[(size_t)t * D + d] + par[po + (size_t)(t % T3) * D + d];
        pk_cu_buf bx, bp;
        pk_cu_buf_alloc(c, &bx, (size_t)A * D * sizeof(float));
        pk_cu_buf_alloc(c, &bp, ((size_t)po + (size_t)T3 * D) * sizeof(float));
        pk_cu_upload(c, bx.ptr, x, (size_t)A * D * sizeof(float));
        pk_cu_upload(c, bp.ptr, par, ((size_t)po + (size_t)T3 * D) * sizeof(float));
        void *p[6] = { &bx.ptr, &bp.ptr, &A, &D, &T3, &po };
        c->cuLaunchKernel(c->fn.qw_enc_add_pos, A, 1, 1, 256, 1, 1, 0, c->xfer_stream, p, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bx.ptr, (size_t)A * D * sizeof(float));
        check_exact("qw_enc_add_pos", got, ref, (size_t)A * D * sizeof(float));
        pk_cu_buf_free(c, &bx); pk_cu_buf_free(c, &bp);
        free(x); free(par); free(ref); free(got);
    }

    /* 4. qw_enc_attn_tf32_dk64 (packed QKV, multi-window + 1-frame tail, FP32 + fused Q8) */
    {
        const uint32_t cases[][3] = {
            { 215, 4, 104 },  /* 2 full windows + 7-frame tail */
            { 105, 4, 104 },  /* 1 full window + 1-frame tail */
        };
        for (size_t ci = 0; ci < 2; ci++) {
            uint32_t A = cases[ci][0], H = cases[ci][1], W = cases[ci][2];
            uint32_t dk = 64, D = H * dk, S_in = 3 * D;
            float scale = 1.0f / sqrtf((float)dk);
            float *qkv = xmalloc((size_t)A * S_in * sizeof(float));
            float *ref = xmalloc((size_t)A * D * sizeof(float));
            float *got = xmalloc((size_t)A * D * sizeof(float));
            for (size_t i = 0; i < (size_t)A * S_in; i++) qkv[i] = frand(0.5f);

            float *sc = xmalloc((size_t)W * sizeof(float));
            for (uint32_t ws = 0; ws < A; ws += W) {
                uint32_t wl = A - ws < W ? A - ws : W;
                for (uint32_t h = 0; h < H; h++) {
                    uint32_t ho = h * dk;
                    for (uint32_t i = 0; i < wl; i++) {
                        const float *qi = qkv + (size_t)(ws + i) * S_in + ho;
                        for (uint32_t j = 0; j < wl; j++) {
                            const float *kj = qkv + (size_t)(ws + j) * S_in + D + ho;
                            float dot = 0.0f;
                            for (uint32_t d = 0; d < dk; d++) dot += qi[d] * kj[d];
                            sc[j] = dot;
                        }
                        kr->softmax(sc, wl, scale);
                        float *oi = ref + (size_t)(ws + i) * D + ho;
                        for (uint32_t d = 0; d < dk; d++) {
                            float acc = 0.0f;
                            for (uint32_t j = 0; j < wl; j++)
                                acc += sc[j] * qkv[(size_t)(ws + j) * S_in + 2u * D + ho + d];
                            oi[d] = acc;
                        }
                    }
                }
            }
            free(sc);

            pk_cu_buf bqkv, bo, bau, bad;
            pk_cu_buf_alloc(c, &bqkv, (size_t)A * S_in * sizeof(float));
            pk_cu_buf_alloc(c, &bo,   (size_t)A * D * sizeof(float));
            pk_cu_buf_alloc(c, &bau,  (size_t)A * D);
            pk_cu_buf_alloc(c, &bad,  (size_t)A * (D / 32) * sizeof(float));
            pk_cu_upload(c, bqkv.ptr, qkv, (size_t)A * S_in * sizeof(float));

            CUdeviceptr pq = bqkv.ptr;
            CUdeviceptr pk = bqkv.ptr + (size_t)D * sizeof(float);
            CUdeviceptr pv = bqkv.ptr + (size_t)(2u * D) * sizeof(float);
            CUdeviceptr z0 = 0;
            uint32_t nw = (A + W - 1) / W;

            void *pf[11] = { &pq, &pk, &pv, &bo.ptr, &z0, &z0, &A, &D, &S_in, &W, &scale };
            c->cuLaunchKernel(c->fn.qw_enc_attn_tf32_dk64, H, (W + 15) / 16, nw,
                              32, 1, 1, 0, c->xfer_stream, pf, NULL);
            pk_cu_stream_sync(c, c->xfer_stream);
            pk_cu_download(c, got, bo.ptr, (size_t)A * D * sizeof(float));
            check_close(ci == 0 ? "qw_enc_attn_tf32_dk64(215)" : "qw_enc_attn_tf32_dk64(105)",
                        got, ref, (size_t)A * D, 2e-3f, 2e-3f);

            /* Fused Q8 epilogue must be bit-exact to ref quantize of GPU FP32 output */
            int8_t *ref_q = xmalloc((size_t)A * D);
            float  *ref_d = xmalloc((size_t)A * (D / 32) * sizeof(float));
            int8_t *got_q = xmalloc((size_t)A * D);
            float  *got_d = xmalloc((size_t)A * (D / 32) * sizeof(float));
            pk_act act = { ref_q, ref_d, D, 32, A };
            kr->quantize(&act, got, D);

            void *pq8[11] = { &pq, &pk, &pv, &z0, &bau.ptr, &bad.ptr, &A, &D, &S_in, &W, &scale };
            c->cuLaunchKernel(c->fn.qw_enc_attn_tf32_dk64, H, (W + 15) / 16, nw,
                              32, 1, 1, 0, c->xfer_stream, pq8, NULL);
            pk_cu_stream_sync(c, c->xfer_stream);
            pk_cu_download(c, got_q, bau.ptr, (size_t)A * D);
            pk_cu_download(c, got_d, bad.ptr, (size_t)A * (D / 32) * sizeof(float));
            check_exact(ci == 0 ? "qw_enc_attn_tf32_dk64.q(215)" : "qw_enc_attn_tf32_dk64.q(105)",
                        got_q, ref_q, (size_t)A * D);
            check_exact(ci == 0 ? "qw_enc_attn_tf32_dk64.d(215)" : "qw_enc_attn_tf32_dk64.d(105)",
                        got_d, ref_d, (size_t)A * (D / 32) * sizeof(float));

            pk_cu_buf_free(c, &bqkv); pk_cu_buf_free(c, &bo);
            pk_cu_buf_free(c, &bau); pk_cu_buf_free(c, &bad);
            free(qkv); free(ref); free(got);
            free(ref_q); free(ref_d); free(got_q); free(got_d);
        }
    }
}

/* ---------------------------------------------------------- GigaAM ops --- */

static float ga_swish_r(float x) {
    float u = 0.683202862739563f * x - 0.31602001190185547f;
    return u * pk_sigmoidf(u) - 0.012898006476461887f * x + 0.133248575988922f;
}

static float ga_swish_l(float x) {
    float u = 0.639521598815918f * x - 2.087040662765503f;
    return u * pk_sigmoidf(u) - 0.021007252857089043f * x + 0.2303316444158554f;
}

static void test_gigaam_ops(pk_cu_ctx *c) {
    /* 1. quant_q8 with act=4 (SwishR) and act=5 (SwishL) */
    for (uint32_t act = 4u; act <= 5u; act++) {
        uint32_t T = 17, N = 128, nb = N / 32u;
        float  *in   = xmalloc((size_t)T * N * sizeof(float));
        float  *tmp  = xmalloc((size_t)T * N * sizeof(float));
        int8_t *qref = xmalloc((size_t)T * N);
        float  *dref = xmalloc((size_t)T * nb * sizeof(float));
        int8_t *qgot = xmalloc((size_t)T * N);
        float  *dgot = xmalloc((size_t)T * nb * sizeof(float));
        for (size_t i = 0; i < (size_t)T * N; i++) {
            in[i] = frand(4.0f);
            tmp[i] = (act == 4u) ? ga_swish_r(in[i]) : ga_swish_l(in[i]);
        }
        pk_act a = { qref, dref, N, 32u, T };
        kr->quantize(&a, tmp, N);

        pk_cu_buf bx, bu, bd;
        pk_cu_buf_alloc(c, &bx, (size_t)T * N * sizeof(float));
        pk_cu_buf_alloc(c, &bu, (size_t)T * N);
        pk_cu_buf_alloc(c, &bd, (size_t)T * nb * sizeof(float));
        pk_cu_upload(c, bx.ptr, in, (size_t)T * N * sizeof(float));
        void *p[6] = { &bx.ptr, &bu.ptr, &bd.ptr, &T, &N, &act };
        c->cuLaunchKernel(c->fn.quant_q8, (T * nb + 31u) / 32u, 1, 1, 256, 1, 1, 0, c->xfer_stream, p, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, qgot, bu.ptr, (size_t)T * N);
        pk_cu_download(c, dgot, bd.ptr, (size_t)T * nb * sizeof(float));
        char lbl[48];
        snprintf(lbl, sizeof lbl, "quant_q8 act=%u q", act);
        check_exact(lbl, qgot, qref, (size_t)T * N);
        snprintf(lbl, sizeof lbl, "quant_q8 act=%u d", act);
        check_exact(lbl, dgot, dref, (size_t)T * nb * sizeof(float));
        pk_cu_buf_free(c, &bx); pk_cu_buf_free(c, &bu); pk_cu_buf_free(c, &bd);
        free(in); free(tmp); free(qref); free(dref); free(qgot); free(dgot);
    }

    /* 2. ga_fe_conv modes 0, 1, 2 */
    for (uint32_t mode = 0u; mode <= 2u; mode++) {
        uint32_t Ti = 11, Fi = 16;
        uint32_t To = (mode == 1u) ? (Ti + 1u) / 2u : Ti;
        uint32_t Fo = (mode == 1u) ? (Fi - 3u) / 2u + 1u : Fi;
        uint32_t Cin = (mode == 0u) ? 1u : (mode == 1u ? 16u : 32u);
        uint32_t Cout = (mode == 0u) ? 16u : 32u;
        uint32_t w_sz = (mode == 1u) ? Cout * 9u * Cin : Cout * 9u;
        float *in  = xmalloc((size_t)Ti * Fi * Cin * sizeof(float));
        float *par = xmalloc((size_t)(w_sz + Cout) * sizeof(float));
        float *ref = xmalloc((size_t)To * Fo * Cout * sizeof(float));
        float *got = xmalloc((size_t)To * Fo * Cout * sizeof(float));
        for (size_t i = 0; i < (size_t)Ti * Fi * Cin; i++) in[i] = frand(1.5f);
        for (size_t i = 0; i < (size_t)(w_sz + Cout); i++) par[i] = frand(0.5f);
        for (uint32_t t = 0; t < To; t++) {
            for (uint32_t f = 0; f < Fo; f++) {
                for (uint32_t ch = 0; ch < Cout; ch++) {
                    float acc = 0.0f;
                    if (mode == 1u) {
                        for (uint32_t dt = 0; dt < 3; dt++) {
                            int ti = (int)(2 * t) + (int)dt - 1;
                            if (ti < 0 || (uint32_t)ti >= Ti) continue;
                            for (uint32_t df = 0; df < 3; df++) {
                                uint32_t fi = 2 * f + df;
                                for (uint32_t ci = 0; ci < Cin; ci++)
                                    acc = pk_fmaf(par[(ch * 9u + dt * 3u + df) * Cin + ci],
                                                  in[((size_t)ti * Fi + fi) * Cin + ci], acc);
                            }
                        }
                    } else {
                        uint32_t lane = (mode == 2u) ? ch : 0u;
                        for (uint32_t dt = 0; dt < 3; dt++) {
                            int ti = (int)t + (int)dt - 2;
                            if (ti < 0 || (uint32_t)ti >= Ti) continue;
                            for (uint32_t df = 0; df < 3; df++) {
                                int fi = (int)f + (int)df - 1;
                                if (fi < 0 || (uint32_t)fi >= Fi) continue;
                                acc = pk_fmaf(par[ch * 9u + dt * 3u + df],
                                              in[((size_t)ti * Fi + (uint32_t)fi) * Cin + lane], acc);
                            }
                        }
                    }
                    float v = acc + par[w_sz + ch];
                    ref[((size_t)t * Fo + f) * Cout + ch] = (mode == 2u) ? v : ga_swish_r(v);
                }
            }
        }
        pk_cu_buf bi, bp, bo;
        pk_cu_buf_alloc(c, &bi, (size_t)Ti * Fi * Cin * sizeof(float));
        pk_cu_buf_alloc(c, &bp, (size_t)(w_sz + Cout) * sizeof(float));
        pk_cu_buf_alloc(c, &bo, (size_t)To * Fo * Cout * sizeof(float));
        pk_cu_upload(c, bi.ptr, in, (size_t)Ti * Fi * Cin * sizeof(float));
        pk_cu_upload(c, bp.ptr, par, (size_t)(w_sz + Cout) * sizeof(float));
        uint32_t wo = 0u, bo_ = w_sz;
        void *p[12] = { &bi.ptr, &bp.ptr, &bo.ptr, &Ti, &Fi, &To, &Fo, &Cin, &Cout, &wo, &bo_, &mode };
        c->cuLaunchKernel(c->fn.ga_fe_conv, (Cout + 63u) / 64u, Fo, (To + 3u) / 4u,
                          64, 1, 1, 0, c->xfer_stream, p, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, got, bo.ptr, (size_t)To * Fo * Cout * sizeof(float));
        char lbl[48];
        snprintf(lbl, sizeof lbl, "ga_fe_conv mode=%u", mode);
        check_close(lbl, got, ref, (size_t)To * Fo * Cout, 2e-6f, 2e-6f);
        pk_cu_buf_free(c, &bi); pk_cu_buf_free(c, &bp); pk_cu_buf_free(c, &bo);
        free(in); free(par); free(ref); free(got);
    }

    /* 3. ga_rope_table + ga_qkv_rope + ga_attn (dk=16 FP32 and dk=64 B=3 FP32 + fused Q8) */
    {
        const struct { uint32_t B, Ts[4], stride, H, dk; } cases[2] = {
            { 1, { 19, 0, 0, 0 }, 32, 4, 16 },
            { 3, { 37, 19, 7, 0 }, 40, 4, 64 }
        };
        for (int ci = 0; ci < 2; ci++) {
            uint32_t B = cases[ci].B, stride = cases[ci].stride, H = cases[ci].H, dk = cases[ci].dk;
            uint32_t D = H * dk, hd = dk / 2u, nb = D / 32u;
            size_t tot = (size_t)B * stride;
            float scale = 1.0f / sqrtf((float)dk);
            float *rope = xmalloc(hd * sizeof(float));
            float *cr   = xmalloc((size_t)stride * hd * sizeof(float));
            float *sr   = xmalloc((size_t)stride * hd * sizeof(float));
            float *qk   = xmalloc(tot * 2u * D * sizeof(float));
            float *vg   = xmalloc(tot * 3u * D * sizeof(float));
            float *qkr  = xmalloc(tot * 2u * D * sizeof(float));
            float *vgr  = xmalloc(tot * 3u * D * sizeof(float));
            float *oref = calloc(tot * D, sizeof(float));
            float *ogot = xmalloc(tot * D * sizeof(float));
            float *sc   = xmalloc(stride * sizeof(float));
            for (uint32_t d = 0; d < hd; d++) rope[d] = powf(10000.0f, -2.0f * (float)d / (float)dk);
            for (uint32_t t = 0; t < stride; t++)
                for (uint32_t d = 0; d < hd; d++)
                    pk_sincosf((float)t * rope[d], &sr[t * hd + d], &cr[t * hd + d]);
            for (size_t i = 0; i < tot * 2u * D; i++) qk[i] = frand(1.0f);
            for (size_t i = 0; i < tot * 3u * D; i++) vg[i] = frand(1.0f);
            memcpy(qkr, qk, tot * 2u * D * sizeof(float));
            memcpy(vgr, vg, tot * 3u * D * sizeof(float));

            for (uint32_t b = 0; b < B; b++) {
                uint32_t T = cases[ci].Ts[b];
                for (uint32_t t = 0; t < stride; t++) {
                    size_t row = (size_t)b * stride + t;
                    if (t >= T) {
                        memset(qkr + row * 2u * D, 0, 2u * D * sizeof(float));
                        memset(vgr + row * 3u * D, 0, D * sizeof(float));
                        continue;
                    }
                    for (uint32_t h = 0; h < H; h++) {
                        for (uint32_t d = 0; d < hd; d++) {
                            float cv = cr[t * hd + d], sv = sr[t * hd + d];
                            size_t qo = row * 2u * D + h * dk + 2u * d, ko = qo + D;
                            float q0 = qkr[qo], q1 = qkr[qo + 1];
                            qkr[qo] = q0 * cv - q1 * sv; qkr[qo + 1] = q0 * sv + q1 * cv;
                            float k0 = qkr[ko], k1 = qkr[ko + 1];
                            qkr[ko] = k0 * cv - k1 * sv; qkr[ko + 1] = k0 * sv + k1 * cv;
                        }
                        for (uint32_t d = 0; d < dk; d++) {
                            size_t vo = row * 3u * D + h * dk + d;
                            vgr[vo] *= pk_sigmoidf(vgr[vo + D]);
                        }
                    }
                }
                for (uint32_t h = 0; h < H; h++) {
                    uint32_t ho = h * dk;
                    for (uint32_t i = 0; i < T; i++) {
                        size_t ri = (size_t)b * stride + i;
                        for (uint32_t j = 0; j < T; j++) {
                            size_t rj = (size_t)b * stride + j;
                            double acc = 0.0;
                            for (uint32_t d = 0; d < dk; d++)
                                acc += (double)qkr[ri * 2u * D + ho + d] * qkr[rj * 2u * D + D + ho + d];
                            sc[j] = (float)acc;
                        }
                        kr->softmax(sc, T, scale);
                        for (uint32_t d = 0; d < dk; d++) {
                            double acc = 0.0;
                            for (uint32_t j = 0; j < T; j++)
                                acc += (double)sc[j] * vgr[((size_t)b * stride + j) * 3u * D + ho + d];
                            oref[ri * D + ho + d] = (float)acc * pk_sigmoidf(vgr[ri * 3u * D + 2u * D + ho + d]);
                        }
                    }
                }
            }

            pk_cu_buf br, bc, bs, bqk, bvg, bo, bau, bad, bl;
            pk_cu_buf_alloc(c, &br,  hd * sizeof(float));
            pk_cu_buf_alloc(c, &bc,  (size_t)stride * hd * sizeof(float));
            pk_cu_buf_alloc(c, &bs,  (size_t)stride * hd * sizeof(float));
            pk_cu_buf_alloc(c, &bqk, tot * 2u * D * sizeof(float));
            pk_cu_buf_alloc(c, &bvg, tot * 3u * D * sizeof(float));
            pk_cu_buf_alloc(c, &bo,  tot * D * sizeof(float));
            pk_cu_buf_alloc(c, &bau, tot * D);
            pk_cu_buf_alloc(c, &bad, tot * nb * sizeof(float));
            pk_cu_buf_alloc(c, &bl,  4u * sizeof(uint32_t));
            pk_cu_upload(c, br.ptr,  rope, hd * sizeof(float));
            pk_cu_upload(c, bqk.ptr, qk, tot * 2u * D * sizeof(float));
            pk_cu_upload(c, bvg.ptr, vg, tot * 3u * D * sizeof(float));
            pk_cu_upload(c, bl.ptr,  cases[ci].Ts, 4u * sizeof(uint32_t));

            uint32_t ro = 0;
            void *p0[6] = { &br.ptr, &bc.ptr, &bs.ptr, &stride, &hd, &ro };
            c->cuLaunchKernel(c->fn.ga_rope_table, (stride * hd + 255u) / 256u, 1, 1, 256, 1, 1, 0, c->xfer_stream, p0, NULL);
            void *p1[9] = { &bqk.ptr, &bvg.ptr, &bc.ptr, &bs.ptr, &stride, &D, &H, &dk, &bl.ptr };
            c->cuLaunchKernel(c->fn.ga_qkv_rope, H, (stride + 3u) / 4u, B, 256, 1, 1, 0, c->xfer_stream, p1, NULL);
            CUdeviceptr z0 = 0;
            void *p2[11] = { &bqk.ptr, &bvg.ptr, &bo.ptr, &z0, &z0, &stride, &D, &H, &dk, &scale, &bl.ptr };
            c->cuLaunchKernel(c->fn.ga_attn, H, (stride + 31u) / 32u, B, 128, 1, 1, 0, c->xfer_stream, p2, NULL);
            pk_cu_stream_sync(c, c->xfer_stream);
            pk_cu_download(c, ogot, bo.ptr, tot * D * sizeof(float));
            char lbl[64];
            snprintf(lbl, sizeof lbl, "ga_qkv_rope+ga_attn f32 B=%u dk=%u", B, dk);
            check_close(lbl, ogot, oref, tot * D, 2e-5f, 2e-5f);

            if ((dk & 31u) == 0u) {
                void *p3[11] = { &bqk.ptr, &bvg.ptr, &bo.ptr, &bau.ptr, &bad.ptr, &stride, &D, &H, &dk, &scale, &bl.ptr };
                c->cuLaunchKernel(c->fn.ga_attn, H, (stride + 31u) / 32u, B, 128, 1, 1, 0, c->xfer_stream, p3, NULL);
                pk_cu_stream_sync(c, c->xfer_stream);
                int8_t *gq = xmalloc(tot * D);
                float  *gd = xmalloc(tot * nb * sizeof(float));
                pk_cu_download(c, gq, bau.ptr, tot * D);
                pk_cu_download(c, gd, bad.ptr, tot * nb * sizeof(float));
                for (size_t t = 0; t < tot; t++)
                    for (uint32_t d = 0; d < D; d++)
                        ogot[t * D + d] = (float)gq[t * D + d] * gd[t * nb + d / 32u];
                snprintf(lbl, sizeof lbl, "ga_attn fused q8 B=%u dk=%u", B, dk);
                check_close(lbl, ogot, oref, tot * D, 2e-2f, 2e-2f);
                free(gq); free(gd);
            }
            pk_cu_buf_free(c, &br); pk_cu_buf_free(c, &bc); pk_cu_buf_free(c, &bs);
            pk_cu_buf_free(c, &bqk); pk_cu_buf_free(c, &bvg); pk_cu_buf_free(c, &bo);
            pk_cu_buf_free(c, &bau); pk_cu_buf_free(c, &bad); pk_cu_buf_free(c, &bl);
            free(rope); free(cr); free(sr); free(qk); free(vg); free(qkr); free(vgr);
            free(oref); free(ogot); free(sc);
        }
    }

    /* 4. ga_conv (B=3 uneven, K=3 and K=5, FP32 + fused Q8) */
    for (uint32_t K = 3u; K <= 5u; K += 2u) {
        uint32_t B = 3, Ts[4] = { 37, 19, 7, 0 }, stride = 40, D = 64, nb = D / 32u, rad = K / 2u;
        size_t tot = (size_t)B * stride;
        float *in   = xmalloc(tot * 2u * D * sizeof(float));
        float *par  = xmalloc((size_t)D * (K + 2u) * sizeof(float));
        float *oref = calloc(tot * D, sizeof(float));
        float *ogot = xmalloc(tot * D * sizeof(float));
        for (size_t i = 0; i < tot * 2u * D; i++) in[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)D * (K + 2u); i++) par[i] = frand(0.5f);
        for (uint32_t b = 0; b < B; b++) {
            uint32_t Tv = Ts[b];
            for (uint32_t ch = 0; ch < D; ch++) {
                float sum = 0.0f;
                for (uint32_t t = 0; t < Tv; t++) sum += in[((size_t)b * stride + t) * 2u * D + ch];
                float wm = (sum / (float)Tv) * par[D * (K + 1u) + ch];
                float db = par[D * K + ch];
                for (uint32_t t = 0; t < Tv; t++) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < K; j++) {
                        int tf = (int)t + (int)j - (int)rad;
                        if (tf >= 0 && (uint32_t)tf < Tv)
                            acc = pk_fmaf(par[ch * K + j], in[((size_t)b * stride + (uint32_t)tf) * 2u * D + ch], acc);
                    }
                    float gate = in[((size_t)b * stride + t) * 2u * D + D + ch];
                    oref[((size_t)b * stride + t) * D + ch] = ga_swish_r((acc + db + wm) * pk_sigmoidf(gate));
                }
            }
        }
        pk_cu_buf bi, bp, bof, bou, bod, bl;
        pk_cu_buf_alloc(c, &bi,  tot * 2u * D * sizeof(float));
        pk_cu_buf_alloc(c, &bp,  (size_t)D * (K + 2u) * sizeof(float));
        pk_cu_buf_alloc(c, &bof, tot * D * sizeof(float));
        pk_cu_buf_alloc(c, &bou, tot * D);
        pk_cu_buf_alloc(c, &bod, tot * nb * sizeof(float));
        pk_cu_buf_alloc(c, &bl,  4u * sizeof(uint32_t));
        pk_cu_upload(c, bi.ptr, in, tot * 2u * D * sizeof(float));
        pk_cu_upload(c, bp.ptr, par, (size_t)D * (K + 2u) * sizeof(float));
        pk_cu_upload(c, bl.ptr, Ts, 4u * sizeof(uint32_t));
        uint32_t dwo = 0, dwbo = D * K, wmo = D * (K + 1u), md0 = 0, md1 = 1;
        void *p0[13] = { &bi.ptr, &bp.ptr, &bof.ptr, &bou.ptr, &bod.ptr,
                         &stride, &D, &K, &dwo, &dwbo, &wmo, &md0, &bl.ptr };
        c->cuLaunchKernel(c->fn.ga_conv, D / 32u, B, 1, 256, 1, 1, 0, c->xfer_stream, p0, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, ogot, bof.ptr, tot * D * sizeof(float));
        char lbl[48];
        snprintf(lbl, sizeof lbl, "ga_conv f32 B=3 K=%u", K);
        check_close(lbl, ogot, oref, tot * D, 1e-5f, 1e-5f);

        void *p1[13] = { &bi.ptr, &bp.ptr, &bof.ptr, &bou.ptr, &bod.ptr,
                         &stride, &D, &K, &dwo, &dwbo, &wmo, &md1, &bl.ptr };
        c->cuLaunchKernel(c->fn.ga_conv, D / 32u, B, 1, 256, 1, 1, 0, c->xfer_stream, p1, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        int8_t *gq = xmalloc(tot * D);
        float  *gd = xmalloc(tot * nb * sizeof(float));
        pk_cu_download(c, gq, bou.ptr, tot * D);
        pk_cu_download(c, gd, bod.ptr, tot * nb * sizeof(float));
        for (size_t t = 0; t < tot; t++)
            for (uint32_t d = 0; d < D; d++)
                ogot[t * D + d] = (float)gq[t * D + d] * gd[t * nb + d / 32u];
        snprintf(lbl, sizeof lbl, "ga_conv q8 B=3 K=%u", K);
        check_close(lbl, ogot, oref, tot * D, 2e-2f, 2e-2f);
        free(gq); free(gd);
        pk_cu_buf_free(c, &bi); pk_cu_buf_free(c, &bp); pk_cu_buf_free(c, &bof);
        pk_cu_buf_free(c, &bou); pk_cu_buf_free(c, &bod); pk_cu_buf_free(c, &bl);
        free(in); free(par); free(oref); free(ogot);
    }

    /* 5. ga_post modes 0, 1 (D=64, 1024, 1280 with FiLM + fused Q8), 2 (out norm), 3 (tail zero) */
    {
        const uint32_t Ds[3] = { 64, 1024, 1280 };
        for (int di = 0; di < 3; di++) {
            uint32_t T = 9, D = Ds[di], nb = D / 32u;
            float *x = xmalloc((size_t)T * D * sizeof(float));
            float *b = xmalloc((size_t)T * D * sizeof(float));
            float *l = xmalloc((size_t)T * D * sizeof(float));
            float *par = xmalloc((size_t)3u * D * sizeof(float));
            float *xr = xmalloc((size_t)T * D * sizeof(float));
            float *br = xmalloc((size_t)T * D * sizeof(float));
            float *xg = xmalloc((size_t)T * D * sizeof(float));
            float *bg = xmalloc((size_t)T * D * sizeof(float));
            for (size_t i = 0; i < (size_t)T * D; i++) { x[i] = frand(2.0f); b[i] = frand(2.0f); l[i] = frand(2.0f); }
            for (size_t i = 0; i < (size_t)3u * D; i++) par[i] = frand(0.5f) + (i < D ? 1.0f : 0.0f);

            pk_cu_buf bx, bb, bl, bp, bu, bd, blen;
            pk_cu_buf_alloc(c, &bx, (size_t)T * D * sizeof(float));
            pk_cu_buf_alloc(c, &bb, (size_t)T * D * sizeof(float));
            pk_cu_buf_alloc(c, &bl, (size_t)T * D * sizeof(float));
            pk_cu_buf_alloc(c, &bp, (size_t)3u * D * sizeof(float));
            pk_cu_buf_alloc(c, &bu, (size_t)T * D);
            pk_cu_buf_alloc(c, &bd, (size_t)T * nb * sizeof(float));
            pk_cu_buf_alloc(c, &blen, 4u * sizeof(uint32_t));
            pk_cu_upload(c, bp.ptr, par, (size_t)3u * D * sizeof(float));

            float eps = 1e-5f, rs = 0.35f;
            for (uint32_t t = 0; t < T; t++) {
                float ss = 0.0f;
                for (uint32_t d = 0; d < D; d++) {
                    float v = l[t * D + d] + 0.25f * (x[t * D + d] - l[t * D + d]);
                    xr[t * D + d] = v;
                    ss += v * v;
                }
                float inv = 1.0f / sqrtf(ss / (float)D + eps);
                for (uint32_t d = 0; d < D; d++) {
                    float v = xr[t * D + d] * inv * par[d];
                    v = v * (1.0f + par[D + d]) + par[2u * D + d];
                    xr[t * D + d] = v;
                    br[t * D + d] = b[t * D + d] + rs * v;
                }
            }
            pk_cu_upload(c, bx.ptr, x, (size_t)T * D * sizeof(float));
            pk_cu_upload(c, bb.ptr, b, (size_t)T * D * sizeof(float));
            pk_cu_upload(c, bl.ptr, l, (size_t)T * D * sizeof(float));
            uint32_t no = 0, fo = D, md = 1u, qo = 1u;
            void *p[15] = { &bx.ptr, &bb.ptr, &bl.ptr, &bp.ptr, &bu.ptr, &bd.ptr,
                            &T, &D, &no, &fo, &eps, &rs, &md, &qo, &blen.ptr };
            c->cuLaunchKernel(c->fn.ga_post, T, 1, 1, 256, 1, 1, 0, c->xfer_stream, p, NULL);
            pk_cu_stream_sync(c, c->xfer_stream);
            pk_cu_download(c, xg, bx.ptr, (size_t)T * D * sizeof(float));
            pk_cu_download(c, bg, bb.ptr, (size_t)T * D * sizeof(float));
            char lbl[48];
            snprintf(lbl, sizeof lbl, "ga_post mode=1 film X D=%u", D);
            check_close(lbl, xg, xr, (size_t)T * D, 1e-5f, 1e-5f);
            snprintf(lbl, sizeof lbl, "ga_post mode=1 film B D=%u", D);
            check_close(lbl, bg, br, (size_t)T * D, 1e-5f, 1e-5f);
            int8_t *gq = xmalloc((size_t)T * D);
            float  *gd = xmalloc((size_t)T * nb * sizeof(float));
            pk_cu_download(c, gq, bu.ptr, (size_t)T * D);
            pk_cu_download(c, gd, bd.ptr, (size_t)T * nb * sizeof(float));
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t d = 0; d < D; d++)
                    xg[t * D + d] = (float)gq[t * D + d] * gd[t * nb + d / 32u];
            snprintf(lbl, sizeof lbl, "ga_post mode=1 q8 D=%u", D);
            check_close(lbl, xg, xr, (size_t)T * D, 2e-2f, 2e-2f);
            free(gq); free(gd);

            if (D == 1024u) {
                float sc0 = 1.7f, eps2 = 1e-10f;
                for (uint32_t t = 0; t < T; t++) {
                    float ss = 0.0f;
                    for (uint32_t d = 0; d < D; d++) ss += x[t * D + d] * x[t * D + d];
                    float s = sc0 / sqrtf(ss / (float)D + eps2);
                    for (uint32_t d = 0; d < D; d++) xr[t * D + d] = x[t * D + d] * s;
                }
                pk_cu_upload(c, bx.ptr, x, (size_t)T * D * sizeof(float));
                uint32_t no2 = 0, fo2 = 0xffffffffu, md2 = 2u, qo2 = 0u;
                void *p2[15] = { &bx.ptr, &bb.ptr, &bl.ptr, &bp.ptr, &bu.ptr, &bd.ptr,
                                 &T, &D, &no2, &fo2, &sc0, &eps2, &md2, &qo2, &blen.ptr };
                c->cuLaunchKernel(c->fn.ga_post, T, 1, 1, 256, 1, 1, 0, c->xfer_stream, p2, NULL);
                pk_cu_stream_sync(c, c->xfer_stream);
                pk_cu_download(c, xg, bx.ptr, (size_t)T * D * sizeof(float));
                check_close("ga_post mode=2 outnorm D=1024", xg, xr, (size_t)T * D, 1e-5f, 1e-5f);
            }

            pk_cu_buf_free(c, &bx); pk_cu_buf_free(c, &bb); pk_cu_buf_free(c, &bl);
            pk_cu_buf_free(c, &bp); pk_cu_buf_free(c, &bu); pk_cu_buf_free(c, &bd); pk_cu_buf_free(c, &blen);
            free(x); free(b); free(l); free(par); free(xr); free(br); free(xg); free(bg);
        }

        uint32_t B = 3, stride = 32, D = 64, Ts[4] = { 17, 9, 3, 0 };
        size_t tot = (size_t)B * stride;
        float *x = xmalloc(tot * D * sizeof(float)), *xr = xmalloc(tot * D * sizeof(float)), *xg = xmalloc(tot * D * sizeof(float));
        for (size_t i = 0; i < tot * D; i++) x[i] = xr[i] = frand(2.0f) + 1.0f;
        for (uint32_t b = 0; b < B; b++)
            memset(xr + ((size_t)b * stride + Ts[b]) * D, 0, (size_t)(stride - Ts[b]) * D * sizeof(float));
        pk_cu_buf bx, blen;
        pk_cu_buf_alloc(c, &bx, tot * D * sizeof(float));
        pk_cu_buf_alloc(c, &blen, 4u * sizeof(uint32_t));
        pk_cu_upload(c, bx.ptr, x, tot * D * sizeof(float));
        pk_cu_upload(c, blen.ptr, Ts, 4u * sizeof(uint32_t));
        uint32_t z = 0, nf = 0xffffffffu, md = 3u;
        float zf = 0.0f;
        CUdeviceptr zp = 0;
        void *p[15] = { &bx.ptr, &zp, &zp, &zp, &zp, &zp, &stride, &D, &z, &nf, &zf, &zf, &md, &z, &blen.ptr };
        c->cuLaunchKernel(c->fn.ga_post, stride, B, 1, 256, 1, 1, 0, c->xfer_stream, p, NULL);
        pk_cu_stream_sync(c, c->xfer_stream);
        pk_cu_download(c, xg, bx.ptr, tot * D * sizeof(float));
        check_exact("ga_post mode=3 tail zero", xg, xr, tot * D * sizeof(float));
        pk_cu_buf_free(c, &bx); pk_cu_buf_free(c, &blen);
        free(x); free(xr); free(xg);
    }
}

static void check_that(const char *what, int ok) {
    g_cases++;
    if (!ok) {
        g_fail++;
        printf("FAIL %s\n", what);
    }
}

/* A host program's own context, current on the thread (as PyTorch's would
 * be), is current again after each call into the backend, and the thread's
 * stack as deep (gpu/cu_device.c, pk_cu_bind's note): a call that binds,
 * uploads and waits; the same with no context on the thread; and one that
 * opens a context of its own, a reopening after a loss. Last, as it loses
 * c. */
static void test_caller_context(pk_cu_ctx *c) {
    CUcontext before = NULL, host = NULL, cur = NULL, popped = NULL;
    float x[64] = {0};
    pk_cu_buf b;
    c->cuCtxGetCurrent(&before);
    if (c->cuCtxCreate(&host, CU_CTX_SCHED_AUTO, c->dev) != CUDA_SUCCESS) {
        check_that("a host context to hold", 0);
        return;
    }
    pk_cu_enter();
    int ok = pk_cu_buf_alloc(c, &b, sizeof x) == 0 && pk_cu_upload(c, b.ptr, x, sizeof x) == 0;
    pk_cu_buf_free(c, &b);
    pk_cu_leave();
    check_that("a call that binds, uploads and waits", ok);
    c->cuCtxGetCurrent(&cur);
    check_that("after it, the host's context current", cur == host);

    pk_cu_enter();
    pk_gpu_info info;
    pk_cu_mark_lost(c, "cucheck's loss");
    pk_cu_ctx *nc = pk_cu_acquire(1, &info);
    ok = nc && nc != c && pk_cu_buf_alloc(nc, &b, sizeof x) == 0 && pk_cu_upload(nc, b.ptr, x, sizeof x) == 0;
    if (nc) pk_cu_buf_free(nc, &b);
    pk_cu_leave();
    check_that("a call that reopens after a loss, and uploads", ok);
    c->cuCtxGetCurrent(&cur);
    check_that("after it, the host's context current", cur == host);

    c->cuCtxPopCurrent(&popped);
    c->cuCtxGetCurrent(&cur);
    check_that("the stack as deep: the host's popped, what was under it current", popped == host && cur == before);
    c->cuCtxDestroy(host);

    /* nothing current on the thread */
    while (c->cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur)
        c->cuCtxPopCurrent(&popped);
    if (nc) {
        pk_cu_enter();
        ok = pk_cu_buf_alloc(nc, &b, sizeof x) == 0 && pk_cu_upload(nc, b.ptr, x, sizeof x) == 0;
        pk_cu_buf_free(nc, &b);
        pk_cu_leave();
        c->cuCtxGetCurrent(&cur);
        check_that("with no context on the thread, none after a call", ok && cur == NULL);
    }
}

int main(void) {
    pk_kernels_pick(NULL, 0);
    kr = &pk_kernels_ref;

    pk_gpu_info info;
    pk_cu_ctx *c = pk_cu_acquire(1, &info);
    if (!c) {
        printf("cucheck: no CUDA GPU (%s) - skipped\n", info.reason);
        return 0;
    }
    printf("cucheck: %s | %s | %s | %s\n", info.device, info.driver, info.tier, info.reason);

    test_gemm(c);
    test_quant(c);
    test_layernorm(c);
    test_conv_pos_diar(c);
    test_cohere_dec(c);
    test_gigaam_ops(c);
    test_qwen_dec(c);
    test_qwen_enc(c);
    test_caller_context(c);

    if (g_fail) {
        printf("cucheck: FAILED (%d/%d)\n", g_fail, g_cases);
        return 1;
    }
    printf("cucheck: %d/%d ok (ref's bits: the tiled GEMMs, quant, attention's Q8 out, conv3x3s2, pos_emb, dec_embed, dec_argmax;"
           " to a tolerance: the split-K GEMMs and the attention; the caller's context kept)\n",
           g_cases, g_cases);
    return 0;
}
#endif /* PK_CUDA */
