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
    void *n = qw_alloc(want);
    if (!n)
        return -1;
    memset(n, 0, want);
    qw_free(*p);
    *p = n;
    *cap = want;
    return 0;
}

static void qw_pack_ensure(pk_qwen *q, uint32_t T, uint32_t n) {
    if (!pk_k_packs() || T < 16)
        return;
    const size_t cap = PK_PACKED_CAP(T, n);
    if (cap <= q->packed.cap)
        return;
    int8_t *x = qw_alloc(cap);
    float *d = qw_alloc((cap / 32) * sizeof(float));
    _Atomic unsigned char *st = qw_alloc(cap / 512);
    if (!x || !d || !st) {
        qw_free(x), qw_free(d), qw_free(st);
        return;
    }
    qw_free(q->packed.x), qw_free(q->packed.d), qw_free(q->packed.st);
    q->packed.x = x;
    q->packed.d = d;
    q->packed.st = st;
    q->packed.cap = cap;
}

/* --------------------------------------------------------- split passes --- */

typedef struct {
    float *out;
    size_t os;
    const pk_mat *m;
    const float *bias;
    const float *x;
    size_t xs;
    uint32_t T;
} f32_job;

static void f32_item(void *arg, int i, int th) {
    (void)th;
    f32_job *j = arg;
    const pk_mat *m = j->m;
    const uint32_t r0 = (uint32_t)i * 64, nr = min32(64, m->rows - r0);
    pk_k_gemm_f32(j->out + r0, j->os, m->f + (size_t)(r0 / 16) * m->cols * 16, m->cols, nr,
                  m->cols, j->x, j->xs, j->T, j->bias ? j->bias + r0 : NULL, 0, 0);
}

void qw_product(pk_qwen *q, float *out, size_t os, const pk_mat *m, const float *bias,
                const pk_act *act, const float *x, size_t xs, uint32_t T) {
    if (m->f) {
        f32_job j = { out, os, m, bias, x, xs, T };
        pk_pool_run(q->pool, f32_item, &j, (int)((m->rows + 63) / 64));
        return;
    }
    pk_gemm_on(q->pool, &q->packed, out, os, &m->q, bias, act, 0, NULL, NULL);
    if (m->lo.q)
        pk_gemm_on(q->pool, &q->packed, out, os, &m->lo, NULL, act, 1, NULL, NULL);
}

void qw_product_add(pk_qwen *q, float *x, float *tmp, size_t os, const pk_mat *m, const float *bias,
                    const pk_act *act, const float *in, size_t xs, uint32_t T) {
    if (!m->f && !m->lo.q) {
        pk_gemm_on(q->pool, &q->packed, x, os, &m->q, bias, act, 1, NULL, NULL);
        return;
    }
    qw_product(q, tmp, os, m, bias, act, in, xs, T);
    for (uint32_t t = 0; t < T; t++) {
        float *dst = x + (size_t)t * os;
        const float *src = tmp + (size_t)t * os;
        for (uint32_t i = 0; i < m->rows; i++)
            dst[i] = dst[i] + src[i];
    }
}

int qw_act(pk_qwen *q, pk_act *act, uint32_t T, uint32_t n) {
    if (qw_grow((void **)&q->aq, &q->aq_cap, (size_t)T * n)
        || qw_grow((void **)&q->ad, &q->ad_cap, (size_t)T * (n / QW_QB) * sizeof(float)))
        return -1;
    qw_pack_ensure(q, T, n);
    act->q = q->aq;
    act->d = q->ad;
    act->n = n;
    act->qb = QW_QB;
    act->T = T;
    return 0;
}

void qw_quantize_rows(const pk_act *act, const float *x, size_t xs, uint32_t t0, uint32_t nt) {
    pk_act sub = *act;
    sub.q += (size_t)t0 * sub.n;
    sub.d += (size_t)t0 * (sub.n / sub.qb);
    sub.T = nt;
    pk_k_quantize(&sub, x + (size_t)t0 * xs, xs);
}

typedef struct { const pk_act *act; const float *x; size_t xs; uint32_t T; } qrow_job;

static void qrow_item(void *arg, int i, int th) {
    (void)th;
    qrow_job *j = arg;
    qw_quantize_rows(j->act, j->x, j->xs, (uint32_t)i, 1);
}

int qw_quantize(pk_qwen *q, pk_act *act, const float *x, size_t xs, uint32_t T, uint32_t n) {
    if (qw_act(q, act, T, n))
        return -1;
    if (T < 4) {
        pk_k_quantize(act, x, xs);
    } else if (T <= 16) {
        qrow_job j = { act, x, xs, T };
        pk_pool_run(q->pool, qrow_item, &j, (int)T);
    } else {
        pk_quantize_on(q->pool, act, x, xs, T, n, QW_QB);
    }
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
    if ((size_t)q->C * P > T)
        memset(q->mel + (size_t)T * M, 0, ((size_t)q->C * P - T) * M * sizeof(float));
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
    const pk_act *act;
} cn_job;

/* One output row's block of 8 frequencies: build their nine taps' channels
 * end to end, zero-padded. For int8 weights (j->act != NULL), quantize the
 * patches straight into j->act so one batched GEMM covers the whole chunk;
 * for float32 weights, compute the block in place. */
static void cn_item(void *arg, int i, int th) {
    cn_job *j = arg;
    qw_thread *w = &j->q->tws[th];
    const uint32_t C = j->m->rows, Fo = (j->Fi + 1) / 2;
    const uint32_t per = (Fo + 7) / 8, t = (uint32_t)i / per, f0 = ((uint32_t)i % per) * 8;
    const uint32_t nf = min32(8, Fo - f0), n = 9 * C;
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
    if (j->act) {
        const size_t row0 = (size_t)t * Fo + f0;
        pk_act sub = *j->act;
        sub.q += row0 * n;
        sub.d += row0 * (n / QW_QB);
        sub.T = nf;
        pk_k_quantize(&sub, w->patch, n);
        return;
    }
    float *out = j->out + ((size_t)t * Fo + f0) * C;
    pk_k_gemm_f32(out, C, j->m->f, n, C, n, w->patch, n, nf, j->b, 0, 0);
    pk_k_gelu(out, (size_t)nf * C);
}

/* --------------------------------------------------- transformer layers --- */

typedef struct {
    const float *x;
    float *out;
    uint32_t T, n;
    const float *w, *b;
    float eps;
    const pk_act *act;
} norm_job;

static void norm_item(void *arg, int i, int th) {
    (void)th;
    norm_job *j = arg;
    const uint32_t t0 = (uint32_t)i * 16, nt = min32(16, j->T - t0);
    pk_k_layernorm(j->out + (size_t)t0 * j->n, j->n, j->x + (size_t)t0 * j->n, j->n,
                   nt, j->n, j->w, j->b, j->eps);
    if (j->act)
        qw_quantize_rows(j->act, j->out, j->n, t0, nt);
}

static int layernorm_q(pk_qwen *q, pk_act *act, float *out, const float *x, uint32_t T, uint32_t n,
                       const float *w, const float *b, int need_q) {
    if (need_q && qw_act(q, act, T, n))
        return -1;
    norm_job j = { x, out, T, n, w, b, q->w->ln_eps, need_q ? act : NULL };
    if (T <= 16)
        norm_item(&j, 0, 0);
    else
        pk_pool_run(q->pool, norm_item, &j, (int)((T + 15) / 16));
    return 0;
}

typedef struct { float *x; uint32_t T, n, step; const pk_act *act; } gelu_q_job;

static void gelu_q_item(void *arg, int i, int th) {
    (void)th;
    gelu_q_job *j = arg;
    const uint32_t t0 = (uint32_t)i * j->step, nt = min32(j->step, j->T - t0);
    pk_k_gelu(j->x + (size_t)t0 * j->n, (size_t)nt * j->n);
    if (j->act)
        qw_quantize_rows(j->act, j->x, j->n, t0, nt);
}

static int gelu_quant_into(pk_qwen *q, const pk_act *act, float *x, uint32_t T, uint32_t n) {
    if (!T)
        return 0;
    const uint32_t step = T > 16 ? 16 : 1;
    gelu_q_job j = { x, T, n, step, act };
    if (T <= 1)
        gelu_q_item(&j, 0, 0);
    else
        pk_pool_run(q->pool, gelu_q_item, &j, (int)((T + step - 1) / step));
    return 0;
}

static int gelu_quant(pk_qwen *q, pk_act *act, float *x, uint32_t T, uint32_t n, int need_q) {
    if (need_q && qw_act(q, act, T, n))
        return -1;
    return gelu_quant_into(q, need_q ? act : NULL, x, T, n);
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
        if (layernorm_q(q, &a, n, x, A, D, L->n1w, L->n1b, !L->q.f || !L->k.f || !L->v.f))
            return -1;
        if (!L->q.f && !L->q.lo.q && !L->k.f && !L->k.lo.q && !L->v.f && !L->v.lo.q) {
            pk_gemm_job j[3];
            const pk_part p[3] = {
                pk_gemm_part(&j[0], q->pool, &q->packed, q->eq, D, &L->q.q, L->qb, &a, 0, 0, 0, NULL, NULL),
                pk_gemm_part(&j[1], q->pool, &q->packed, q->ek, D, &L->k.q, L->kb, &a, 0, 0, 0, NULL, NULL),
                pk_gemm_part(&j[2], q->pool, &q->packed, q->ev, D, &L->v.q, L->vb, &a, 0, 0, 0, NULL, NULL),
            };
            pk_parts_on(q->pool, p, 3);
        } else {
            qw_product(q, q->eq, D, &L->q, L->qb, &a, n, D, A);
            qw_product(q, q->ek, D, &L->k, L->kb, &a, n, D, A);
            qw_product(q, q->ev, D, &L->v, L->vb, &a, n, D, A);
        }
        att_job aj = { q, A, (A + w->window - 1) / w->window };
        pk_pool_run(q->pool, att_item, &aj, (int)(aj.nw * w->enc_heads));
        if (!L->o.f && qw_quantize(q, &a, q->ea, D, A, D))
            return -1;
        qw_product_add(q, x, n, D, &L->o, L->ob, &a, q->ea, D, A);

        if (layernorm_q(q, &a, n, x, A, D, L->n2w, L->n2b, !L->fc1.f))
            return -1;
        qw_product(q, q->eq, F, &L->fc1, L->fc1b, &a, n, D, A);
        if (gelu_quant(q, &a, q->eq, A, F, !L->fc2.f))
            return -1;
        qw_product_add(q, x, n, D, &L->fc2, L->fc2b, &a, q->eq, F, A);
    }
    if (layernorm_q(q, &a, n, x, A, D, w->post_w, w->post_b, !w->proj1.f))
        return -1;
    qw_product(q, x, D, &w->proj1, w->proj1_b, &a, n, D, A);
    if (gelu_quant(q, &a, x, A, D, !w->proj2.f))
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
     * audio's length, and each stage over the pool. For int8 weights, conv1
     * and conv2 run one batched GEMM per 1s chunk (T=800 and T=208) and the
     * linear projector w->out runs once over all A frames, so weights are read
     * once and packed/SME2 GEMM engages. */
    const uint32_t out_n = F3 * C;
    pk_act a, s3_act = { 0 };
    if (!w->out.f && A > 0) {
        if (qw_grow((void **)&q->s3q, &q->s3q_cap, (size_t)A * out_n)
            || qw_grow((void **)&q->s3d, &q->s3d_cap, (size_t)A * (out_n / QW_QB) * sizeof(float)))
            return -1;
        s3_act = (pk_act){ q->s3q, q->s3d, out_n, QW_QB, A };
    }
    uint32_t at = 0;
    for (uint32_t c = 0; c < q->C; c++) {
        const uint32_t left = q->T - c * P, valid = qw_audio_tokens(left < P ? left : P);
        c0_job c0 = { q, q->mel + (size_t)c * P * M };
        pk_pool_run(q->pool, c0_item, &c0, (int)((T1 + 7) / 8));
        if (!w->conv1.f) {
            if (qw_act(q, &a, T2 * F2, 9 * C))
                return -1;
            cn_job c1 = { q, q->s1, q->s2, T1, F1, &w->conv1, w->conv1_b, &a };
            pk_pool_run(q->pool, cn_item, &c1, (int)(T2 * ((F2 + 7) / 8)));
            qw_product(q, q->s2, C, &w->conv1, w->conv1_b, &a, NULL, 9 * C, T2 * F2);
            gelu_quant_into(q, NULL, q->s2, T2 * F2, C);
        } else {
            cn_job c1 = { q, q->s1, q->s2, T1, F1, &w->conv1, w->conv1_b, NULL };
            pk_pool_run(q->pool, cn_item, &c1, (int)(T2 * ((F2 + 7) / 8)));
        }
        if (!w->conv2.f) {
            if (qw_act(q, &a, T3 * F3, 9 * C))
                return -1;
            cn_job c2 = { q, q->s2, q->s3, T2, F2, &w->conv2, w->conv2_b, &a };
            pk_pool_run(q->pool, cn_item, &c2, (int)(T3 * ((F3 + 7) / 8)));
            qw_product(q, q->s3, C, &w->conv2, w->conv2_b, &a, NULL, 9 * C, T3 * F3);
            if (!w->out.f) {
                pk_act sub = s3_act;
                sub.q += (size_t)at * out_n;
                sub.d += (size_t)at * (out_n / QW_QB);
                sub.T = valid;
                gelu_quant_into(q, &sub, q->s3, valid, out_n);
            } else {
                gelu_quant_into(q, NULL, q->s3, valid, out_n);
            }
        } else {
            cn_job c2 = { q, q->s2, q->s3, T2, F2, &w->conv2, w->conv2_b, NULL };
            pk_pool_run(q->pool, cn_item, &c2, (int)(T3 * ((F3 + 7) / 8)));
            if (!w->out.f && valid) {
                pk_act sub = s3_act;
                sub.q += (size_t)at * out_n;
                sub.d += (size_t)at * (out_n / QW_QB);
                sub.T = valid;
                pk_k_quantize(&sub, q->s3, out_n);
            }
        }
        if (w->out.f) {
            qw_product(q, q->ex + (size_t)at * D, D, &w->out, NULL, NULL, q->s3, out_n, valid);
            add_rows(q->ex + (size_t)at * D, w->pos, (size_t)valid * D);
        }
        at += valid;
    }
    if (!w->out.f && A > 0) {
        qw_pack_ensure(q, A, out_n);
        qw_product(q, q->ex, D, &w->out, NULL, &s3_act, NULL, out_n, A);
        at = 0;
        for (uint32_t c = 0; c < q->C; c++) {
            const uint32_t left = q->T - c * P, valid = qw_audio_tokens(left < P ? left : P);
            add_rows(q->ex + (size_t)at * D, w->pos, (size_t)valid * D);
            at += valid;
        }
    }
    return encoder_layers(q);
}
