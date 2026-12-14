/* Qwen3-ASR's features and encoder.
 *
 * The features are Whisper's (transformers' Qwen3ASRFeatureExtractor):
 *
 *   T frames       n / hop: torch.stft makes one more, which it drops
 *   STFT           centred with torch's reflection, n_fft 400 with a periodic Hann
 *   power          re^2 + im^2
 *   mel            the filterbank's bands, floored at 1e-10
 *   log10          then floored at the recording's largest less 8, and (x + 4) / 4
 *
 * That largest is over the whole of what is heard, so a chunk's features
 * depend on how long the chunk is, unlike NeMo's per-band normalization only
 * in form. 400 is not a power of two, so there is no FFT here: the windowed
 * DFT is one matrix (mel.dft) and a frame's spectrum a product with it.
 *
 * The encoder (Qwen3ASREncoder and its projector) cuts the T frames into
 * chunks of 100 mels, zeros filling the last, and hears each alone:
 *
 *   three 3x3 convolutions, stride 2, GELU after each: 13 frames of 16 x 480
 *   a matrix to the d_model, and the sinusoids from frame 0 of the chunk
 *
 * then the T's frames, the padding's left out, through pre-norm Transformer
 * layers whose attention stays inside windows of 8 chunks, 104 frames. So
 * its cost is linear in the audio. The last layer norm and a GELU's two
 * matrices make a token's embedding.
 *
 * The first convolution is the Parakeet kernel's "one input channel" case. The
 * other two are full, 480 x 480 x 9 weights: each output position is a matrix
 * product over its nine taps' channels, the same pk_k_gemm_q8 as everything
 * else, at 2.1 G multiply-adds a second of audio.
 */
#include "qwen.h"
#include "kernels.h"
#include "os.h"
#include "vmath.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint32_t min32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t up16(uint32_t x) { return (x + 15) & ~15u; }

int qw_grow(void **p, size_t *cap, size_t bytes) {
    if (bytes <= *cap && *p)
        return 0;
    const size_t want = ((bytes + (bytes >> 2)) + 63) & ~(size_t)63;
    void *n = aligned_alloc(64, want);
    if (!n)
        return -1;
    memset(n, 0, want);
    free(*p);
    *p = n;
    *cap = want;
    return 0;
}

/* --------------------------------------------------------- split passes --- */

typedef struct {
    float *out;
    size_t os;
    const pk_mat *m;
    const float *bias;
    const pk_act *act;
    const float *x;
    size_t xs;
    uint32_t T, step;
} prod_job;

static void prod_item(void *arg, int i, int th) {
    (void)th;
    prod_job *j = arg;
    const pk_mat *m = j->m;
    const uint32_t r0 = (uint32_t)i * j->step, nr = min32(j->step, m->rows - r0);
    if (m->f)
        pk_k_gemm_f32(j->out + r0, j->os, m->f + (size_t)(r0 / 16) * m->cols * 16, m->cols, nr,
                      m->cols, j->x, j->xs, j->T, j->bias ? j->bias + r0 : NULL, 0, 0);
    else
        pk_k_gemm_q8(j->out + r0, j->os, m->q.q + (size_t)r0 * m->cols, m->q.s + r0,
                     j->bias ? j->bias + r0 : NULL, nr, j->act, 0);
    if (!m->f && m->lo.q)
        pk_k_gemm_q8(j->out + r0, j->os, m->lo.q + (size_t)r0 * m->cols, m->lo.s + r0, NULL, nr,
                     j->act, 1);
}

void qw_product(pk_qwen *q, float *out, size_t os, const pk_mat *m, const float *bias,
                const pk_act *act, const float *x, size_t xs, uint32_t T) {
    /* slices of 64 rows, or 256 where those still make two rounds of the
     * pool (core/encoder.c, gemm_then, has the measurements behind both) */
    const uint32_t step = m->rows / 256 >= 2 * (uint32_t)q->nth ? 256 : 64;
    prod_job j = { out, os, m, bias, act, x, xs, T, step };
    pk_pool_run(q->pool, prod_item, &j, (int)((m->rows + step - 1) / step));
}

typedef struct { pk_act *act; const float *x; size_t xs; } quant_job;

static void quant_item(void *arg, int i, int th) {
    (void)th;
    quant_job *j = arg;
    pk_act sub = *j->act;
    const uint32_t t0 = (uint32_t)i * 16;
    sub.q += (size_t)t0 * sub.n;
    sub.d += (size_t)t0 * (sub.n / sub.qb);
    sub.T = min32(16, j->act->T - t0);
    pk_k_quantize(&sub, j->x + t0 * j->xs, j->xs);
}

int qw_quantize(pk_qwen *q, pk_act *act, const float *x, size_t xs, uint32_t T, uint32_t n) {
    if (qw_grow((void **)&q->aq, &q->aq_cap, (size_t)T * n)
        || qw_grow((void **)&q->ad, &q->ad_cap, (size_t)T * (n / QW_QB) * sizeof(float)))
        return -1;
    act->q = q->aq;
    act->d = q->ad;
    act->n = n;
    act->qb = QW_QB;
    act->T = T;
    quant_job j = { act, x, xs };
    if (T <= 16)
        pk_k_quantize(act, x, xs);
    else
        pk_pool_run(q->pool, quant_item, &j, (int)((T + 15) / 16));
    return 0;
}

/* ------------------------------------------------------------- features --- */

typedef struct { pk_qwen *q; const float *y; float *fmax; } mel_job;

#define QW_MEL_BLOCK 32

static void mel_item(void *arg, int i, int th) {
    mel_job *j = arg;
    pk_qwen *q = j->q;
    const pk_model *m = q->m;
    const pk_qwenw *w = q->w;
    const uint32_t bins = w->bins, M = m->n_mels, t0 = (uint32_t)i * QW_MEL_BLOCK;
    const uint32_t nt = min32(QW_MEL_BLOCK, q->T - t0);
    float *spec = q->tws[th].spec;
    /* re and im of every bin of each frame, the frames a hop apart in y */
    pk_k_gemm_f32(spec, w->dft_rows, w->dft, m->n_fft, w->dft_rows, m->n_fft,
                  j->y + (size_t)t0 * m->hop, m->hop, nt, NULL, 0, 0);
    float top = -INFINITY;
    for (uint32_t t = 0; t < nt; t++) {
        float *s = spec + (size_t)t * w->dft_rows;
        for (uint32_t b = 0; b < bins; b++)
            s[b] = s[b] * s[b] + s[bins + b] * s[bins + b];
        float *o = q->mel + (size_t)(t0 + t) * M;
        for (uint32_t b = 0; b < M; b++) {
            const float *fb = m->mel_fb + (size_t)b * bins + m->mel_lo[b];
            const float *pb = s + m->mel_lo[b];
            float acc = 0;
            for (uint32_t k = 0; k < m->mel_n[b]; k++)
                acc = pk_fmaf(fb[k], pb[k], acc);
            acc = acc > 1e-10f ? acc : 1e-10f;
            const float v = pk_logf(acc) * 0.43429448190325182765f;     /* 1 / ln 10 */
            o[b] = v;
            top = v > top ? v : top;
        }
    }
    j->fmax[th] = top > j->fmax[th] ? top : j->fmax[th];
}

uint32_t qw_audio_tokens(uint32_t T) {
    uint32_t r = (T % 100 + 1) / 2;   /* (x - 1) // 2 + 1, for x >= 0 */
    r = (r + 1) / 2;
    r = (r + 1) / 2;
    return r + T / 100 * 13;
}

int qw_mel(pk_qwen *q, const float *x, size_t n0) {
    const pk_model *m = q->m;
    const pk_qwenw *w = q->w;
    const uint32_t N = m->n_fft, hop = m->hop, M = m->n_mels, P = w->chunk_mels;
    /* a clip under half a second hears zeros after it (Qwen's MIN_ASR_INPUT_SECONDS) */
    const size_t n = n0 < w->n_samples_min ? w->n_samples_min : n0;
    const uint32_t T = (uint32_t)(n / hop);
    const size_t len = n + N;
    if (qw_grow((void **)&q->y, &q->y_cap, len * sizeof(float)))
        return -1;
    /* torch.stft's centre, by reflection: y[N/2 + i] = x[i], x[-i] = x[i], x[n-1+i] = x[n-1-i] */
    float *y = q->y;
#define XS(i) ((size_t)(i) < n0 && isfinite(x[i]) ? x[i] : 0.0f)
    for (size_t i = 0; i < n; i++)
        y[N / 2 + i] = XS(i);
    for (uint32_t i = 1; i <= N / 2; i++) {
        y[N / 2 - i] = i < n ? XS(i) : 0.0f;
        y[N / 2 + n - 1 + i] = n > i ? XS(n - 1 - i) : 0.0f;
    }
#undef XS
    q->T = T;
    q->C = (T + P - 1) / P;
    if (qw_grow((void **)&q->mel, &q->mel_cap, (size_t)q->C * P * M * sizeof(float)))
        return -1;
    memset(q->mel, 0, (size_t)q->C * P * M * sizeof(float));
    float fmax[256];
    for (int i = 0; i < q->nth && i < 256; i++)
        fmax[i] = -INFINITY;
    mel_job j = { q, y, fmax };
    pk_pool_run(q->pool, mel_item, &j, (int)((T + QW_MEL_BLOCK - 1) / QW_MEL_BLOCK));
    float top = -INFINITY;
    for (int i = 0; i < q->nth && i < 256; i++)
        top = fmax[i] > top ? fmax[i] : top;
    const float floor_ = top - 8.0f;
    for (size_t i = 0; i < (size_t)T * M; i++) {
        const float v = q->mel[i] > floor_ ? q->mel[i] : floor_;
        q->mel[i] = (v + 4.0f) / 4.0f;
    }
    return 0;
}

/* ---------------------------------------------------------- subsampling --- */

typedef struct {
    pk_qwen *q;
    const float *mel;     /* this chunk's image, [100][M] */
} c0_job;

static void c0_item(void *arg, int i, int th) {
    (void)th;
    c0_job *j = arg;
    const pk_qwenw *w = j->q->w;
    const uint32_t C = w->sub_channels, Ti = w->chunk_mels, Fi = j->q->m->n_mels;
    const uint32_t Fo = (Fi + 1) / 2, To = (Ti + 1) / 2;
    const uint32_t t0 = (uint32_t)i * 8, t1 = min32(t0 + 8, To);
    float *out = j->q->s1 + (size_t)t0 * Fo * C;
    pk_k_conv3x3s2(out, j->mel, 0, Ti, Fi, C, 0, w->conv0_w, w->conv0_b, 0, t0, t1);
    pk_k_gelu(out, (size_t)(t1 - t0) * Fo * C);
}

typedef struct {
    pk_qwen *q;
    const float *in;
    float *out;
    uint32_t Ti, Fi;
    const pk_mat *m;
    const float *b;
} cn_job;

/* One output row's block of 8 frequencies: their nine taps' channels end to
 * end, the padding zeros, through the matrix. */
static void cn_item(void *arg, int i, int th) {
    cn_job *j = arg;
    qw_thread *w = &j->q->tws[th];
    const uint32_t C = j->m->rows, To = (j->Ti + 1) / 2, Fo = (j->Fi + 1) / 2;
    const uint32_t per = (Fo + 7) / 8, t = (uint32_t)i / per, f0 = ((uint32_t)i % per) * 8;
    const uint32_t nf = min32(8, Fo - f0), n = 9 * C;
    (void)To;
    for (uint32_t f = 0; f < nf; f++) {
        float *p = w->patch + (size_t)f * n;
        for (int dt = 0; dt < 3; dt++)
            for (int df = 0; df < 3; df++) {
                const int64_t ti = 2 * (int64_t)t + dt - 1, fi = 2 * (int64_t)(f0 + f) + df - 1;
                float *o = p + (size_t)(3 * dt + df) * C;
                if (ti < 0 || ti >= j->Ti || fi < 0 || fi >= j->Fi)
                    memset(o, 0, C * sizeof *o);
                else
                    memcpy(o, j->in + ((size_t)ti * j->Fi + (size_t)fi) * C, C * sizeof *o);
            }
    }
    float *out = j->out + ((size_t)t * Fo + f0) * C;
    if (j->m->f) {
        pk_k_gemm_f32(out, C, j->m->f, n, C, n, w->patch, n, nf, j->b, 0, 0);
    } else {
        pk_act a = { w->aq, w->ad, n, QW_QB, nf };
        pk_k_quantize(&a, w->patch, n);
        pk_k_gemm_q8(out, C, j->m->q.q, j->m->q.s, j->b, C, &a, 0);
    }
    pk_k_gelu(out, (size_t)nf * C);
}

/* --------------------------------------------------- transformer layers --- */

typedef struct {
    const float *x;
    float *out;
    uint32_t T, n;
    const float *w, *b;
    float eps;
} norm_job;

static void norm_item(void *arg, int i, int th) {
    (void)th;
    norm_job *j = arg;
    const uint32_t t0 = (uint32_t)i * 16;
    pk_k_layernorm(j->out + (size_t)t0 * j->n, j->n, j->x + (size_t)t0 * j->n, j->n,
                   min32(16, j->T - t0), j->n, j->w, j->b, j->eps);
}

static void layernorm(pk_qwen *q, float *out, const float *x, uint32_t T, uint32_t n,
                      const float *w, const float *b) {
    norm_job j = { x, out, T, n, w, b, q->w->ln_eps };
    pk_pool_run(q->pool, norm_item, &j, (int)((T + 15) / 16));
}

typedef struct { float *x; size_t n; } gelu_job;

static void gelu_item(void *arg, int i, int th) {
    (void)th;
    gelu_job *j = arg;
    const size_t at = (size_t)i * 4096;
    pk_k_gelu(j->x + at, j->n - at < 4096 ? j->n - at : 4096);
}

static void gelu_par(pk_qwen *q, float *x, size_t n) {
    gelu_job j = { x, n };
    pk_pool_run(q->pool, gelu_item, &j, (int)((n + 4095) / 4096));
}

typedef struct { pk_qwen *q; uint32_t A, nw; } att_job;

/* One head over one window: keys and values as panels, the scores, softmax
 * over the window's frames, the weighted values. */
static void att_item(void *arg, int i, int th) {
    att_job *j = arg;
    pk_qwen *q = j->q;
    const pk_qwenw *w = q->w;
    qw_thread *ws = &q->tws[th];
    const uint32_t D = w->enc_d, H = w->enc_heads, dk = D / H, W = w->window;
    const uint32_t h = (uint32_t)i % H, win = (uint32_t)i / H;
    const uint32_t at = win * W, Tw = min32(W, j->A - at), Tp = up16(Tw);
    for (uint32_t t = 0; t < Tw; t++) {
        const float *k = q->ek + (size_t)(at + t) * D + h * dk;
        const float *v = q->ev + (size_t)(at + t) * D + h * dk;
        for (uint32_t d = 0; d < dk; d++) {
            ws->kp[((size_t)(t / 16) * dk + d) * 16 + t % 16] = k[d];
            ws->vp[((size_t)(d / 16) * Tw + t) * 16 + d % 16] = v[d];
        }
    }
    for (uint32_t t = Tw; t < Tp; t++)
        for (uint32_t d = 0; d < dk; d++)
            ws->kp[((size_t)(t / 16) * dk + d) * 16 + t % 16] = 0;
    pk_k_gemm_f32(ws->sc, Tp, ws->kp, dk, Tp, dk, q->eq + (size_t)at * D + h * dk, D, Tw, NULL, 0, 0);
    const float scale = 1.0f / sqrtf((float)dk);
    for (uint32_t t = 0; t < Tw; t++)
        pk_k_softmax(ws->sc + (size_t)t * Tp, Tw, scale);
    pk_k_gemm_f32(q->ea + (size_t)at * D + h * dk, D, ws->vp, Tw, dk, Tw, ws->sc, Tp, Tw, NULL, 0, 0);
}

static void add_rows(float *x, const float *y, size_t n) {
    for (size_t i = 0; i < n; i++)
        x[i] = x[i] + y[i];
}

static int encoder_layers(pk_qwen *q) {
    const pk_qwenw *w = q->w;
    const uint32_t D = w->enc_d, F = w->enc_ff, A = q->A;
    pk_act a;
    float *x = q->ex, *n = q->en;
    for (uint32_t l = 0; l < w->enc_layers; l++) {
        const pk_qw_enc *L = &w->el[l];
        layernorm(q, n, x, A, D, L->n1w, L->n1b);
        if ((!L->q.f || !L->k.f || !L->v.f) && qw_quantize(q, &a, n, D, A, D))
            return -1;
        qw_product(q, q->eq, D, &L->q, L->qb, &a, n, D, A);
        qw_product(q, q->ek, D, &L->k, L->kb, &a, n, D, A);
        qw_product(q, q->ev, D, &L->v, L->vb, &a, n, D, A);
        att_job aj = { q, A, (A + w->window - 1) / w->window };
        pk_pool_run(q->pool, att_item, &aj, (int)(aj.nw * w->enc_heads));
        if (!L->o.f && qw_quantize(q, &a, q->ea, D, A, D))
            return -1;
        qw_product(q, n, D, &L->o, L->ob, &a, q->ea, D, A);
        add_rows(x, n, (size_t)A * D);

        layernorm(q, n, x, A, D, L->n2w, L->n2b);
        if (!L->fc1.f && qw_quantize(q, &a, n, D, A, D))
            return -1;
        qw_product(q, q->eq, F, &L->fc1, L->fc1b, &a, n, D, A);
        gelu_par(q, q->eq, (size_t)A * F);
        if (!L->fc2.f && qw_quantize(q, &a, q->eq, F, A, F))
            return -1;
        qw_product(q, n, D, &L->fc2, L->fc2b, &a, q->eq, F, A);
        add_rows(x, n, (size_t)A * D);
    }
    layernorm(q, n, x, A, D, w->post_w, w->post_b);
    if (!w->proj1.f && qw_quantize(q, &a, n, D, A, D))
        return -1;
    qw_product(q, x, D, &w->proj1, w->proj1_b, &a, n, D, A);
    gelu_par(q, x, (size_t)A * D);
    if (!w->proj2.f && qw_quantize(q, &a, x, D, A, D))
        return -1;
    qw_product(q, q->audio, w->enc_out, &w->proj2, w->proj2_b, &a, x, D, A);
    return 0;
}

int qw_encode(pk_qwen *q) {
    const pk_qwenw *w = q->w;
    const uint32_t C = w->sub_channels, M = q->m->n_mels, D = w->enc_d, P = w->chunk_mels;
    const uint32_t F1 = (M + 1) / 2, F2 = (F1 + 1) / 2, F3 = (F2 + 1) / 2;
    const uint32_t T1 = (P + 1) / 2, T2 = (T1 + 1) / 2, T3 = (T2 + 1) / 2;
    const uint32_t A = qw_audio_tokens(q->T);
    size_t cap = (size_t)A * (D > w->enc_ff ? D : w->enc_ff) * sizeof(float);
    q->A = A;
    /* eq also holds the feed-forward's middle, so every one of them is F wide */
    if (qw_grow((void **)&q->ex, &q->ex_cap, 6 * cap + (size_t)A * w->enc_out * sizeof(float)))
        return -1;
    q->en = q->ex + cap / sizeof(float);
    q->eq = q->en + cap / sizeof(float);
    q->ek = q->eq + cap / sizeof(float);
    q->ev = q->ek + cap / sizeof(float);
    q->ea = q->ev + cap / sizeof(float);
    q->audio = q->ea + cap / sizeof(float);

    /* a chunk at a time, so the stages' buffers are one chunk's whatever the
     * audio's length, and each stage over the pool */
    pk_act a;
    uint32_t at = 0;
    for (uint32_t c = 0; c < q->C; c++) {
        const uint32_t left = q->T - c * P, valid = qw_audio_tokens(left < P ? left : P);
        c0_job c0 = { q, q->mel + (size_t)c * P * M };
        pk_pool_run(q->pool, c0_item, &c0, (int)((T1 + 7) / 8));
        cn_job c1 = { q, q->s1, q->s2, T1, F1, &w->conv1, w->conv1_b };
        pk_pool_run(q->pool, cn_item, &c1, (int)(T2 * ((F2 + 7) / 8)));
        cn_job c2 = { q, q->s2, q->s3, T2, F2, &w->conv2, w->conv2_b };
        pk_pool_run(q->pool, cn_item, &c2, (int)(T3 * ((F3 + 7) / 8)));
        const float *s3 = q->s3;
        if (!w->out.f && qw_quantize(q, &a, s3, (size_t)F3 * C, valid, F3 * C))
            return -1;
        qw_product(q, q->ex + (size_t)at * D, D, &w->out, NULL, &a, s3, (size_t)F3 * C, valid);
        add_rows(q->ex + (size_t)at * D, w->pos, (size_t)valid * D);
        at += valid;
    }
    return encoder_layers(q);
}
