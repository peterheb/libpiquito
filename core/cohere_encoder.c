/* Cohere Transcribe 2's encoder: log-mel features in, one d_model-wide
 * vector each 80 ms out.
 *
 * transformers' CohereAsrV2Encoder in eval mode. It is Parakeet's
 * FastConformer (core/encoder.c) with four parts changed, each in its
 * place:
 *
 *   subsampling   the same three 3x3 stride-2 stages and projection, SiLU
 *                 after each where Parakeet has ReLU
 *   positions     none added and no table: the attention's queries and
 *                 keys are rotated by their frame (RoPE)
 *   24 blocks     x += ff1(rms x) / 2       down (silu(gate x) * up x)
 *                 x += attention(rms x)     q, k normed a head, then rotated
 *                 x += convolution(rms x)   GLU, depthwise 9, BatchNorm, SiLU
 *                 x += ff2(rms x) / 2
 *   after them    x = rms x                 one norm, not one a block
 *
 * So: RMS norms for layer norms, a gated feed-forward of three matrices for
 * Parakeet's two, and an attention with no position matrix or position
 * product.
 *
 * transformers runs a batch padded to its longest member and masks the
 * padding as NeMo does; at batch size one every real frame is what the same
 * computation over the real frames alone makes, which is what this does
 * (core/encoder.c has the argument, and core/mel.c the feature frame that
 * is counted out).
 *
 * This is the experiment's encoder, written to be checked against
 * transformers, not yet to be fast: its passes are whole and one after
 * another where core/encoder.c fuses a norm into the quantize after it
 * and an activation into its product's tiles (docs/COHERE.md, "What a
 * climb would start from").
 */
#include "cohere.h"
#include "env.h"
#include "gpu.h"
#include "kernels.h"
#include "mel.h"
#include "os.h"
#include "passes.h"
#include "vmath.h"
#ifdef PK_ANE
#include "ane.h"
#endif
#ifdef PK_QNN
#include "qnn.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint32_t min32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t up16(uint32_t x) { return (x + 15) & ~15u; }

/* ------------------------------------------------------------ features --- */

typedef struct { pk_cohere *c; const float *y; size_t T; } mel_job;

static void frames_item(void *arg, int i, int th) {
    mel_job *j = arg;
    const pk_model *m = j->c->m;
    const size_t t0 = (size_t)i * PK_MEL_BLOCK, nt = j->T - t0 < PK_MEL_BLOCK ? j->T - t0 : PK_MEL_BLOCK;
    const float **win = j->c->win + t0;
    for (size_t t = 0; t < nt; t++)
        win[t] = j->y + (t0 + t) * m->hop;
    pk_mel_block(m, win, nt, j->c->feat + t0 * m->n_mels, j->c->tws[th].mel);
}

/* bands [i * 8, ...): each normalized over the chunk, as core/mel.c's */
static void bands_item(void *arg, int i, int th) {
    (void)th;
    mel_job *j = arg;
    const size_t M = j->c->m->n_mels, T = j->T;
    float *feat = j->c->feat;
    for (size_t b = (size_t)i * 8; b < M && b < (size_t)i * 8 + 8; b++) {
        double sum = 0;
        for (size_t t = 0; t < T; t++)
            sum += feat[t * M + b];
        double mean = sum / (double)T, ss = 0;
        for (size_t t = 0; t < T; t++) {
            double d = feat[t * M + b] - mean;
            ss += d * d;
        }
        float sd = (T > 1 ? (float)sqrt(ss / (double)(T - 1)) : 0.0f) + j->c->m->norm_eps;
        float mf = (float)mean;
        for (size_t t = 0; t < T; t++)
            feat[t * M + b] = (feat[t * M + b] - mf) / sd;
    }
}

/* CohereAsrFeatureExtractor is NeMo's features, core/mel.c's to the letter
 * (the same filterbank, window, guard and normalization), with one thing
 * before them: 1e-5 of Gaussian noise added to the samples, from torch's
 * generator seeded with the chunk's length. That noise is not made here,
 * as no C library has torch's generator; docs/COHERE.md has what leaving
 * it out changes. */
long co_mel(pk_cohere *c, const float *x, size_t n) {
    const pk_model *m = c->m;
    const size_t T = pk_mel_frames(m, n), N = m->n_fft;
    if (!T)
        return 0;
    const size_t len = T * m->hop + N;
    if (co_grow((void **)&c->y, &c->y_cap, len * sizeof(float))
        || co_grow((void **)&c->feat, &c->feat_cap, T * m->n_mels * sizeof(float))
        || co_grow((void **)&c->win, &c->win_cap, T * sizeof *c->win))
        return -1;
    float *y = c->y;
    memset(y, 0, len * sizeof *y);
    size_t used = n < len - N / 2 ? n : len - N / 2;
    for (size_t i = 0; i < used; i++) {
        float v = isfinite(x[i]) ? x[i] : 0.0f;
        float p = i ? (isfinite(x[i - 1]) ? x[i - 1] : 0.0f) : 0.0f;
        y[N / 2 + i] = i ? v - m->preemph * p : v;
    }
    mel_job j = { c, y, T };
    pk_pool_run(c->pool, frames_item, &j, (int)((T + PK_MEL_BLOCK - 1) / PK_MEL_BLOCK));
    pk_pool_run(c->pool, bands_item, &j, (int)((m->n_mels + 7) / 8));
    return (long)T;
}

/* -------------------------------------------------------- subsampling --- */

typedef struct { pk_cohere *c; uint32_t T0, T1, T2, T3; } sub_job;

/* Encoder frames [b0, b1) through the three stages, on one thread. A
 * stride-2 3x3 reads rows 2t-1 .. 2t+1 of the stage before, so the block
 * needs rows [2 b0 - 1, 2 b1) of the second stage and, for those, rows
 * [2 lo - 1, 2 hi) of the first: 33 and 67 rows at most, 4.4 MB of the
 * first stage at 256 channels. Rows at a block's edge are computed by its
 * neighbour too, the same bits whichever computes them. (core/encoder.c
 * keeps three rows of each stage instead, which stay in L2.) */
static void sub_item(void *arg, int item, int th) {
    sub_job *j = arg;
    pk_cohere *c = j->c;
    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    co_thread *t = &c->tws[th];
    const uint32_t C = m->sub_channels, F0 = m->n_mels, F1 = F0 / 2, F2 = F0 / 4, F3 = F0 / 8;
    const uint32_t b0 = (uint32_t)item * CO_SUB_BLOCK, b1 = min32(b0 + CO_SUB_BLOCK, j->T3);
    const uint32_t lo3 = b0 ? 2 * b0 - 1 : 0, hi3 = min32(2 * b1, j->T2);
    const uint32_t lo1 = lo3 ? 2 * lo3 - 1 : 0, hi1 = min32(2 * hi3, j->T1);

    pk_k_conv3x3s2(t->s1, c->feat, 0, j->T0, F0, C, 0, w->conv0_w, w->conv0_b, 0, lo1, hi1);
    pk_k_silu(t->s1, (size_t)(hi1 - lo1) * F1 * C);
    pk_k_conv3x3s2(t->s2, t->s1, lo1, j->T1, F1, C, 1, w->dw1_w, w->dw1_b, 0, lo3, hi3);
    co_product_here(t->s3, C, &w->sub_pw1, w->pw1_b, t->s2, C, (hi3 - lo3) * F2, t->aq, t->ad);
    pk_k_silu(t->s3, (size_t)(hi3 - lo3) * F2 * C);
    pk_k_conv3x3s2(t->s4, t->s3, lo3, j->T2, F2, C, 1, w->dw2_w, w->dw2_b, 0, b0, b1);
    /* row t of s5 is frame t's [F3][C], which is sub.out's input order */
    float *out = c->s5 + (size_t)b0 * F3 * C;
    co_product_here(out, C, &w->sub_pw2, w->pw2_b, t->s4, C, (b1 - b0) * F3, t->aq, t->ad);
    pk_k_silu(out, (size_t)(b1 - b0) * F3 * C);
}

/* -------------------------------------------------------- feed-forward --- */

typedef struct { float *g; const float *u; uint32_t n; const pk_act *act; } gate_job;

/* g = silu(g) * u, and g as int8 for the product after it: 16 frames an
 * item */
static void gate_item(void *arg, int i, int th) {
    (void)th;
    gate_job *j = arg;
    const uint32_t t0 = (uint32_t)i * 16, nt = min32(16, j->act->T - t0);
    float *g = j->g + (size_t)t0 * j->n;
    const float *u = j->u + (size_t)t0 * j->n;
    pk_k_silu(g, (size_t)nt * j->n);
    for (size_t k = 0; k < (size_t)nt * j->n; k++)
        g[k] = g[k] * u[k];
    co_quantize_rows(j->act, j->g, j->n, t0, nt);
}

static int ff(pk_cohere *c, const pk_co_ff *f, uint32_t T) {
    const uint32_t D = c->m->d_model, F = c->m->ff_dim;
    pk_act a;
    if (co_rms_quantize(c, &a, c->n, c->x, T, D, f->norm, c->w->rms_eps))
        return -1;
    if (!f->gate.f && !f->gate.lo.q && !f->up.f && !f->up.lo.q) {
        pk_gemm_job j[2];
        const pk_part p[2] = {
            pk_gemm_part(&j[0], c->pool, &c->packed, c->g, F, &f->gate.q, f->gate_b, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[1], c->pool, &c->packed, c->u, F, &f->up.q, f->up_b, &a, 0, 0, 0, NULL, NULL),
        };
        pk_parts_on(c->pool, p, 2);
    } else {
        co_product(c, c->g, F, &f->gate, f->gate_b, &a, c->n, D, T);
        co_product(c, c->u, F, &f->up, f->up_b, &a, c->n, D, T);
    }
    if (co_act(c, &a, T, F))                /* after the products: it is their input's room too */
        return -1;
    gate_job gj = { c->g, c->u, F, &a };
    pk_pool_run(c->pool, gate_item, &gj, (int)((T + 15) / 16));
    co_product_add(c, c->x, c->r, D, &f->down, f->down_b, &a, c->g, F, T);    /* the 0.5 is in down */
    return 0;
}

/* ----------------------------------------------------------- attention --- */

typedef struct { pk_cohere *c; const pk_co_enc *L; uint32_t T, Tp; int direct_v; } att_job;

/* Frame t's queries and keys, a head at a time: normed over the head's
 * dimensions, then rotated by t; and its keys and values into the panels
 * pk_k_gemm_f32 reads, for head h:
 *
 *   key (frame j, dim d)    kp + h Tp dk + ((j / 16) dk + d) 16 + j % 16
 *   value (frame j, dim d)  vp + h T dk  + ((d / 16) T + j) 16 + d % 16
 */
static void qkv_frame(att_job *j, uint32_t t) {
    pk_cohere *c = j->c;
    const uint32_t D = c->m->d_model, H = c->m->n_heads, dk = D / H, T = j->T;
    const float *rc = c->rc + (size_t)t * (dk / 2), *rs = c->rs + (size_t)t * (dk / 2);
    const float eps = c->w->rms_eps;
    for (uint32_t h = 0; h < H; h++) {
        float *q = c->q + (size_t)t * D + h * dk, *k = c->k + (size_t)t * D + h * dk;
        co_rms(q, q, dk, j->L->qn, eps);
        co_rotate(q, rc, rs, dk);
        co_rms(k, k, dk, j->L->kn, eps);
        co_rotate(k, rc, rs, dk);
        float *kp = c->kp + (size_t)h * j->Tp * dk;
        if (j->direct_v) {
            for (uint32_t d = 0; d < dk; d++)
                kp[((size_t)(t / 16) * dk + d) * 16 + t % 16] = k[d];
        } else {
            const float *v = c->v + (size_t)t * D + h * dk;
            float *vp = c->vp + (size_t)h * T * dk;
            for (uint32_t d = 0; d < dk; d++) {
                kp[((size_t)(t / 16) * dk + d) * 16 + t % 16] = k[d];
                vp[((size_t)(d / 16) * T + t) * 16 + d % 16] = v[d];
            }
        }
    }
}

/* 16 frames an item: the 16 whose keys share a panel's lines, which a
 * frame an item had sixteen threads writing at once (the pass 0.032 s of
 * test.wav at 16 threads, 0.020 at 1: backend/avx2/CLIMB.md, 2026-12-07) */
static void qkv_item(void *arg, int it, int th) {
    (void)th;
    att_job *j = arg;
    for (uint32_t t = (uint32_t)it * 16; t < min32(((uint32_t)it + 1) * 16, j->T); t++)
        qkv_frame(j, t);
}

/* One head over CO_ATT_BLOCK queries: score(i, j) = q_i . k_j / sqrt(dk),
 * a softmax over the T keys, and the weighted sum of the values */
static void att_item(void *arg, int item, int th) {
    att_job *j = arg;
    pk_cohere *c = j->c;
    const uint32_t D = c->m->d_model, H = c->m->n_heads, dk = D / H, T = j->T;
    const uint32_t nb = (T + CO_ATT_BLOCK - 1) / CO_ATT_BLOCK;
    const uint32_t h = (uint32_t)item / nb, i0 = ((uint32_t)item % nb) * CO_ATT_BLOCK;
    const uint32_t nq = min32(CO_ATT_BLOCK, T - i0);
    float *sc = c->tws[th].sc;
    pk_k_gemm_f32(sc, j->Tp, c->kp + (size_t)h * j->Tp * dk, dk, j->Tp, dk,
                  c->q + (size_t)i0 * D + h * dk, D, nq, NULL, 0, 0);
    const float scale = 1.0f / sqrtf((float)dk);
    for (uint32_t i = 0; i < nq; i++)
        pk_k_softmax(sc + (size_t)i * j->Tp, T, scale);
    pk_k_gemm_f32(c->o + (size_t)i0 * D + h * dk, D, c->vp + (size_t)h * T * dk, T, dk, T, sc,
                  j->Tp, nq, NULL, 0, 0);
}

static int attention(pk_cohere *c, const pk_co_enc *L, uint32_t T) {
    const uint32_t D = c->m->d_model, H = c->m->n_heads, dk = D / H;
    pk_act a;
    if (co_rms_quantize(c, &a, c->n, c->x, T, D, L->att_n, c->w->rms_eps))
        return -1;
    const int direct_v = (dk % 16 == 0) && !L->q.f && !L->q.lo.q && !L->k.f && !L->k.lo.q && !L->v.f && !L->v.lo.q;
    if (direct_v) {
        pk_gemm_job jq, jk;
        pk_panel_job jv;
        const pk_part p[3] = {
            pk_gemm_part(&jq, c->pool, &c->packed, c->q, D, &L->q.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&jk, c->pool, &c->packed, c->k, D, &L->k.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_panels_part(&jv, c->pool, &c->packed, c->vp, (size_t)T * 16, &L->v.q, &a),
        };
        pk_parts_on(c->pool, p, 3);
    } else {
        co_product(c, c->q, D, &L->q, NULL, &a, c->n, D, T);
        co_product(c, c->k, D, &L->k, NULL, &a, c->n, D, T);
        co_product(c, c->v, D, &L->v, NULL, &a, c->n, D, T);
    }
    att_job aj = { c, L, T, up16(T), direct_v };
    pk_pool_run(c->pool, qkv_item, &aj, (int)((T + 15) / 16));
    pk_pool_run(c->pool, att_item, &aj, (int)(H * ((T + CO_ATT_BLOCK - 1) / CO_ATT_BLOCK)));
    if (co_quantize(c, &a, c->o, D, T, D))
        return -1;
    co_product_add(c, c->x, c->r, D, &L->o, L->o_b, &a, c->o, D, T);
    return 0;
}

/* ---------------------------------------------------------- convolution --- */

typedef struct { float *out; const float *x; uint32_t T, D; } glu_job;

static void glu_item(void *arg, int i, int th) {
    (void)th;
    glu_job *j = arg;
    uint32_t t0 = (uint32_t)i * 16, nt = min32(16, j->T - t0);
    pk_k_glu(j->out + (size_t)t0 * j->D, j->D, j->x + (size_t)t0 * 2 * j->D, 2 * j->D, nt, j->D);
}

typedef struct { float *out; const float *x; const pk_co_enc *L; uint32_t T, D, K; } dw_job;

/* 64 channels over every frame: the depthwise convolution, its folded
 * BatchNorm and SiLU (pk_k_dwconv) */
static void dw_item(void *arg, int i, int th) {
    (void)th;
    dw_job *j = arg;
    const uint32_t c0 = (uint32_t)i * 64, nc = min32(64, j->D - c0);
    pk_k_dwconv(j->out + c0, j->D, j->x + c0, j->D, j->T, nc, j->L->dw + (size_t)c0 * j->K,
                j->L->dw_b + c0, j->K);
}

static int convolution(pk_cohere *c, const pk_co_enc *L, uint32_t T) {
    const uint32_t D = c->m->d_model;
    pk_act a;
    if (co_rms_quantize(c, &a, c->n, c->x, T, D, L->conv_n, c->w->rms_eps))
        return -1;
    co_product(c, c->u, 2 * D, &L->pw1, L->pw1_b, &a, c->n, D, T);
    glu_job gj = { c->n, c->u, T, D };
    dw_job dj = { c->o, c->n, L, T, D, c->m->conv_kernel };
    pk_pool_run(c->pool, glu_item, &gj, (int)((T + 15) / 16));
    pk_pool_run(c->pool, dw_item, &dj, (int)((D + 63) / 64));
    if (co_quantize(c, &a, c->o, D, T, D))
        return -1;
    co_product_add(c, c->x, c->r, D, &L->pw2, L->pw2_b, &a, c->o, D, T);
    return 0;
}

/* --------------------------------------------------------------- encode --- */

/* Room for T frames, and each thread's for a subsampling item and a block
 * of scores */
static int room(pk_cohere *c, uint32_t T) {
    const pk_model *m = c->m;
    const uint32_t D = m->d_model, F = m->ff_dim, C = m->sub_channels, H = m->n_heads, dk = D / H;
    const uint32_t F1 = m->n_mels / 2, F2 = m->n_mels / 4, F3 = m->n_mels / 8, Tp = up16(T);
    const size_t U = F > 2 * D ? F : 2 * D;
    const size_t per = (size_t)F3 * C + 8 * (size_t)D + F + U + dk;
    const size_t total = per * T + (size_t)H * Tp * dk;
    if (co_grow((void **)&c->ebuf, &c->ebuf_cap, total * sizeof(float)))
        return -1;
    float *p = c->ebuf;
    c->s5 = p, p += (size_t)T * F3 * C;
    c->x = p, p += (size_t)T * D;
    c->n = p, p += (size_t)T * D;
    c->r = p, p += (size_t)T * D;
    c->q = p, p += (size_t)T * D;
    c->k = p, p += (size_t)T * D;
    c->v = p, p += (size_t)T * D;
    c->o = p, p += (size_t)T * D;
    c->vp = p, p += (size_t)T * D;
    c->g = p, p += (size_t)T * F;
    c->u = p, p += (size_t)T * U;
    c->rc = p, p += (size_t)T * (dk / 2);
    c->rs = p, p += (size_t)T * (dk / 2);
    c->kp = p;
    /* the last panel's rows past T are never written and are read by the
     * scores' product, whose rows past T nothing reads: zeros, not what
     * the buffer held */
    memset(c->kp, 0, (size_t)H * Tp * dk * sizeof(float));
    const size_t r3 = 2 * CO_SUB_BLOCK + 1, r1 = 2 * r3 + 1;
    for (int i = 0; i < c->nth; i++) {
        co_thread *t = &c->tws[i];
        if (!t->s1) {
            t->s1 = co_alloc(r1 * F1 * C * sizeof(float));
            t->s2 = co_alloc(r3 * F2 * C * sizeof(float));
            t->s3 = co_alloc(r3 * F2 * C * sizeof(float));
            t->s4 = co_alloc((size_t)CO_SUB_BLOCK * F3 * C * sizeof(float));
            t->aq = co_alloc(r3 * F2 * C);
            t->ad = co_alloc(r3 * F2 * (C / CO_QB) * sizeof(float));
            if (!t->s1 || !t->s2 || !t->s3 || !t->s4 || !t->aq || !t->ad)
                return -1;
        }
        if (co_grow((void **)&t->sc, &t->sc_cap, (size_t)CO_ATT_BLOCK * Tp * sizeof(float)))
            return -1;
    }
    return 0;
}

int co_encode(pk_cohere *c, uint32_t T0) {
    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    const uint32_t T1 = (T0 + 1) / 2, T2 = (T1 + 1) / 2, T3 = (T2 + 1) / 2;
    const uint32_t C = m->sub_channels, F3 = m->n_mels / 8, D = m->d_model, dk = D / m->n_heads;
    pk_act a;
    c->A = 0;
    if (!T0)
        return 0;
    if (w->has_align && (co_grow((void **)&c->hc, &c->hc_cap, (size_t)T3 * D * sizeof(float))
                         || co_grow((void **)&c->hb, &c->hb_cap, (size_t)T3 * D * sizeof(float))))
        return -1;
#ifdef PK_ANE
    if (c->ane && T0 <= pk_ane_frames(c->ane)) {
        if (co_grow((void **)&c->ane_x, &c->ane_x_cap, (size_t)T3 * D * sizeof(float)))
            return -1;
        c->x = c->ane_x;
        const uint32_t Te = pk_ane_encode_taps(c->ane, PK_ANE_SLOTS - 1, c->feat, T0, c->x,
                                               w->has_align ? c->hc : NULL, w->has_align ? c->hb : NULL);
        if (Te) {
            c->A = Te;
            return 0;
        }
        if (m->encoder_coreml)
            return -1;
    }
#endif
#ifdef PK_QNN
    int qnn_ran = 0;
    float *qnn_hc = NULL, *qnn_hb = NULL;
    if (c->qnn && T0 <= pk_qnn_frames(c->qnn)) {
        if (co_grow((void **)&c->qnn_x, &c->qnn_x_cap, (size_t)T3 * D * sizeof(float)))
            return -1;
        const int check = pk_env_on("PIQUITO_QNN_CHECK");
        if (check && w->has_align) {
            qnn_hc = co_alloc((size_t)T3 * D * sizeof(float));
            qnn_hb = co_alloc((size_t)T3 * D * sizeof(float));
            if (!qnn_hc || !qnn_hb) {
                co_free(qnn_hc), co_free(qnn_hb);
                return -1;
            }
        }
        const uint32_t Te = pk_qnn_encode_taps(c->qnn, c->feat, T0, c->qnn_x,
                                               w->has_align ? (check ? qnn_hc : c->hc) : NULL,
                                               w->has_align ? (check ? qnn_hb : c->hb) : NULL);
        if (Te) {
            if (!check) {
                c->x = c->qnn_x;
                c->A = Te;
                return 0;
            }
            qnn_ran = 1;
        } else {
            co_free(qnn_hc), co_free(qnn_hb);
            qnn_hc = qnn_hb = NULL;
            if (m->encoder_coreml)
                return -1;
        }
    }
#endif
    if (m->encoder_coreml)
        return -1;
    int gpu_check = 0;
    if (pk_cohere_ensure_gpu(c)) {
        if (co_grow((void **)&c->gpu_x, &c->gpu_x_cap, (size_t)T3 * D * sizeof(float)))
            return -1;
        const uint32_t Te = pk_gpu_cohere_encode(c->gpu, c->feat, T0, c->gpu_x,
                                                 w->has_align ? c->hc : NULL,
                                                 w->has_align ? c->hb : NULL);
        if (Te) {
            if (!pk_env_on("PIQUITO_GPU_CHECK")) {
                c->x = c->gpu_x;
                c->A = Te;
                return 0;
            }
            gpu_check = 1;  /* also run the CPU encoder below and print cosine */
        } else {
            pk_cohere_drop_gpu(c, "GPU encode failed");
        }
    }
    if (room(c, T3))
        return -1;
    sub_job sj = { c, T0, T1, T2, T3 };
    pk_pool_run(c->pool, sub_item, &sj, (int)((T3 + CO_SUB_BLOCK - 1) / CO_SUB_BLOCK));
    if (co_quantize(c, &a, c->s5, (size_t)F3 * C, T3, F3 * C))
        return -1;
    co_product(c, c->x, D, &w->sub_out, w->out_b, &a, c->s5, (size_t)F3 * C, T3);

    /* each frame's rotation: the cosine and sine of its index times each
     * frequency, the product a float32 multiply as torch forms it */
    for (uint32_t t = 0; t < T3; t++)
        for (uint32_t i = 0; i < dk / 2; i++)
            pk_sincosf((float)t * w->rope[i], &c->rs[(size_t)t * (dk / 2) + i],
                       &c->rc[(size_t)t * (dk / 2) + i]);

    uint32_t n_run = m->n_layers;
#ifdef PK_QNN
    if (qnn_ran && pk_qnn_layers(c->qnn) < m->n_layers)
        n_run = pk_qnn_layers(c->qnn);
#endif
    const int do_race = c->tune_hybrid && n_run >= 10 && c->fast_nth < c->nth;
    double took[2][4];
    int n_took[2] = { 0, 0 };
    for (uint32_t i = 0; i < n_run; i++) {
        double rt0 = 0.0;
        int side = 0;
        if (do_race && i < 10) {
            /* Warm all cores on layer 0 and fast cores on layer 1, then race
             * alternating pairs across layers 2..9 (4 samples per side). */
            side = i < 2 ? (int)i : (int)((i - 2) / 2) % 2;
            pk_pool_set_active(c->pool, side ? c->fast_nth : c->nth);
            if (i >= 2)
                rt0 = pk_os_now();
        }
        const pk_co_enc *L = &w->el[i];
        if (ff(c, &L->ff1, T3) || attention(c, L, T3) || convolution(c, L, T3) || ff(c, &L->ff2, T3)) {
            if (do_race)
                pk_pool_set_active(c->pool, c->wide);
#ifdef PK_QNN
            co_free(qnn_hc), co_free(qnn_hb);
#endif
            return -1;
        }
        if (do_race && i >= 2 && i < 10) {
            took[side][n_took[side]++] = pk_os_now() - rt0;
            if (i == 9) {
                for (int s = 0; s < 2; s++) {
                    for (int a = 1; a < 4; a++) {
                        const double v = took[s][a];
                        int b = a;
                        while (b > 0 && took[s][b - 1] > v) {
                            took[s][b] = took[s][b - 1];
                            b--;
                        }
                        took[s][b] = v;
                    }
                }
                const double med_all = 0.5 * (took[0][1] + took[0][2]);
                const double med_fast = 0.5 * (took[1][1] + took[1][2]);
                c->wide = med_all * 1.02 < med_fast ? c->nth : c->fast_nth;
                c->tune_hybrid = 0;
                pk_pool_set_active(c->pool, c->wide);
            }
        }
        /* The two blocks for word times (core/cohere_align.c).
         * In a GPU check these already hold the GPU's outputs.
         * Overwriting them moved four word times on test.wav
         * with 2B (gpu/CLIMB.md, 2026-12-11). */
        if (w->has_align && !gpu_check) {
            if (i == w->al.ctc_layer)
                memcpy(c->hc, c->x, (size_t)T3 * D * sizeof(float));
            if (i == w->al.boundary_layer)
                memcpy(c->hb, c->x, (size_t)T3 * D * sizeof(float));
        }
    }
    if (n_run == m->n_layers)
        co_rms_rows(c, c->x, c->x, T3, D, w->enc_norm, w->rms_eps);
#ifdef PK_QNN
    if (qnn_ran) {
        const size_t cnt = (size_t)T3 * D;
        const float *qs[3] = { c->qnn_x, qnn_hc, qnn_hb };
        const float *cs[3] = { c->x, c->hc, c->hb };
        const char *tag[3] = { "x", "hc", "hb" };
        const int nchk = (n_run == m->n_layers && w->has_align && qnn_hc && qnn_hb) ? 3 : 1;
        for (int which = 0; which < nchk; which++) {
            double mean_c = 0.0, worst_c = 1.0, maxd = 0.0, w_qn = 0.0, w_cn = 0.0;
            uint32_t worst_t = 0, max_t = 0;
            size_t nans = 0;
            for (uint32_t t = 0; t < T3; t++) {
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (uint32_t d = 0; d < D; d++) {
                    double qv = qs[which][(size_t)t * D + d], cv = cs[which][(size_t)t * D + d];
                    if (!isfinite(qv)) { nans++; continue; }
                    dot += qv * cv;
                    na += qv * qv;
                    nb += cv * cv;
                    double diff = fabs(qv - cv);
                    if (diff > maxd) { maxd = diff; max_t = t; }
                }
                double cs_t = (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
                mean_c += cs_t;
                if (cs_t < worst_c) { worst_c = cs_t; worst_t = t; w_qn = sqrt(na); w_cn = sqrt(nb); }
            }
            fprintf(stderr, "cohere qnn check[%s] L=%u T3=%u: mean_cos=%.6f worst=%.6f@t=%u(|q|=%.3g,|c|=%.3g) max_abs=%.4g@t=%u nans=%zu\n",
                    tag[which], n_run, T3, mean_c / (double)T3, worst_c, worst_t, w_qn, w_cn, maxd, max_t, nans);
        }
        if (n_run == m->n_layers) {
            memcpy(c->x, c->qnn_x, cnt * sizeof(float));
            if (w->has_align && qnn_hc && qnn_hb) {
                memcpy(c->hc, qnn_hc, cnt * sizeof(float));
                memcpy(c->hb, qnn_hb, cnt * sizeof(float));
            }
        } else {
            /* finish remaining CPU layers so transcription remains valid */
            for (uint32_t i = n_run; i < m->n_layers; i++) {
                const pk_co_enc *L = &w->el[i];
                if (ff(c, &L->ff1, T3) || attention(c, L, T3) || convolution(c, L, T3) || ff(c, &L->ff2, T3)) {
                    co_free(qnn_hc), co_free(qnn_hb);
                    return -1;
                }
                if (w->has_align && i == w->al.ctc_layer)
                    memcpy(c->hc, c->x, cnt * sizeof(float));
                if (w->has_align && i == w->al.boundary_layer)
                    memcpy(c->hb, c->x, cnt * sizeof(float));
            }
            co_rms_rows(c, c->x, c->x, T3, D, w->enc_norm, w->rms_eps);
        }
        co_free(qnn_hc), co_free(qnn_hb);
    }
#endif
    if (gpu_check) {
        double dot = 0.0, na = 0.0, nb = 0.0, maxd = 0.0;
        const size_t cnt = (size_t)T3 * D;
        for (size_t k = 0; k < cnt; k++) {
            double g = c->gpu_x[k], r = c->x[k];
            dot += g * r;
            na += g * g;
            nb += r * r;
            double d = fabs(g - r);
            if (d > maxd) maxd = d;
        }
        double cosv = (na > 0.0 && nb > 0.0) ? dot / (sqrt(na) * sqrt(nb)) : 0.0;
        fprintf(stderr, "cohere gpu check: T3=%u cos=%.7f max_abs=%.4g\n", T3, cosv, maxd);
        memcpy(c->x, c->gpu_x, cnt * sizeof(float));
    }
    c->A = T3;
    return 0;
}
