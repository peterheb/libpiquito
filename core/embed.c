/* The speaker embedder: a clip of speech to 192 numbers that say whose
 * voice it is, two clips' cosine how alike their voices are.
 *
 * PalabraAI's ReDimNet2 (github.com/PalabraAI/redimnet2, v1.0.0, MIT), as
 * its ReDimNet2Wrap runs in eval mode at batch size one, for the
 * configurations its seven VoxCeleb2 checkpoints have (B0 to B6: 'tf'
 * features, basic_resnet blocks, 'conv+att' time context, attentive
 * statistics pooling; tools/piquito_tools/redimnet2.py refuses others). The
 * file's params give the sizes (core/model.c), so one code runs them all.
 * Read beside upstream's redimnet2.py and layers/:
 *
 *   features   the waveform normalized to mean 0 and deviation 1, then
 *              pre-emphasized (0.97); a 512-point DFT of each 25 ms frame
 *              every 10 ms (Hamming-windowed, the frames padded by 5 ms at
 *              each end), as torch's conv1d with the file's cos and sin
 *              kernels; the power through 72 mel bands, its log, and each
 *              band less its mean over the clip. 399 frames from 4 s, of
 *              which the network takes the first multiple of 4 (396)
 *   stem       a 3x3 convolution to C channels (20 in B2) and a layer norm:
 *              a T x 72 image of 20 channels, which is also a sequence of
 *              T frames of 20 x 72 = 1440, the "1-D" view every stage
 *              leaves its output in
 *   a stage    (six) a learned mix of every output before it, at the
 *              frame rate of the first; a strided convolution that divides
 *              the bands and the frames by the stage's strides and widens
 *              the channels; residual blocks of 3x3 depthwise and 1x1
 *              convolutions; a 1x1 back to the stage's channels; then a
 *              time context block over the 1-D view: down to a few dozen
 *              channels, four ConvNeXt-like convolutions over time of 7,
 *              19, 31 and 59 frames, a Transformer layer of four heads,
 *              and back up, added to its input
 *   the head   a last mix of all seven outputs; attentive statistics
 *              pooling, each channel's mean and deviation over the clip
 *              weighted by an attention over its frames; a BatchNorm; a
 *              linear layer to 192; and the result scaled to length 1
 *
 * The arithmetic is float32 throughout, every weight float32 as the load
 * made it (a q8 kernel expanded to int8 x scale), and it is torch's to
 * fp32 rounding rather than to the bit: the research that chose the model
 * measured exactly that (int8 weights, float arithmetic; ~/voiceprints/
 * EMBEDDING_BENCHMARK.md), and tests/embedcheck.py holds this to the
 * official PyTorch model on the same weights. Every product is
 * pk_k_gemm_f32 and every other operation on a weight a kernel
 * (backend/kernels.h, the speaker embedder's), so a backend computes
 * ref's bits and an embedding is the same on any machine and any number
 * of threads; the rest - the residual sums, the attention's layout, the
 * statistics - are plain loops here, the same bits everywhere under
 * -ffp-contract=off.
 *
 * Activations are channel-last, [frames][bands][channels]: the 1-D view's
 * channel f c_n + c is band f's channel c (upstream's to1d), so the 2-D
 * and 1-D views of a stage's output are the same bytes and neither is
 * copied to become the other.
 */
#include "kernels.h"
#include "model.h"
#include "os.h"
#include "passes.h"
#include "pool.h"
#include "vmath.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The longest clip: ten minutes. An embedding is of an excerpt, and the
 * workspace grows with the clip (pk_embed_run), 19 MB a second for B4. */
#define EMB_MAX_SECONDS 600
#define LIN_P 64                 /* positions a product takes at once through scratch */
#define ATT_Q 16                 /* queries an attention item takes */
#define EMB_THREADS 8            /* the most threads a default takes (pk_embed_new) */

static uint32_t up16(uint32_t x) { return (x + 15) & ~15u; }

struct pk_embed {
    const pk_model *m;
    const pk_embw *w;
    pk_pool *pool;
    int nth;
    size_t cap;                  /* the samples the workspace is carved for */
    void *mem;
    uint32_t frames, T;          /* the clip's feature frames, and the network's */
    uint32_t rmax, hmax;         /* the widest product's rows16, time context's channels */
    size_t scr_n;                /* floats of scratch a thread */
    float *sig;                  /* the normalized samples, framed: [hop/2 + n + hop/2] */
    float *spec;                 /* [frames][2 bins], each frame's cos and sin sums */
    float *pw;                   /* [frames][bins], the power */
    float *feat;                 /* [frames][n_mels] */
    float *outs[PK_EMB_STAGES + 1];  /* the stem's and each stage's 1-D output, [T / stt][CF] */
    float *x1, *x2, *ep;         /* [T][CF]: a mix, the pooling's input, its attention */
    float *a, *b, *c;            /* a stage's 2-D activations */
    float *h, *u, *g, *q, *k, *v, *o;  /* a time context block's, [T][hC] */
    float *kp, *vp;              /* the attention's keys and values as pk_k_gemm_f32 panels */
    float *z;                    /* [T][bottleneck] */
    float *pooled;               /* [2 CF]: the clip's mean and deviation, then the pooling's */
    float *cvec;                 /* [bottleneck rounded up to 16]: linear1 of the first */
    float *emb;                  /* [embed_dim rounded up to 16] */
    float *scr;                  /* [nth][scr_n] */
};

/* ------------------------------------------------------------ threads --- */

/* fn over [0, n) in items of grain on the pool, each item's result its own:
 * no output depends on how the range was split */
typedef void (*rows_fn)(const void *arg, size_t r0, size_t r1, int th);
typedef struct { rows_fn fn; const void *arg; size_t n, grain; } rows_job;

static void rows_item(void *arg, int item, int th) {
    const rows_job *j = arg;
    const size_t r0 = (size_t)item * j->grain, r1 = r0 + j->grain < j->n ? r0 + j->grain : j->n;
    j->fn(j->arg, r0, r1, th);
}

static void on_rows(pk_embed *e, size_t n, size_t grain, rows_fn fn, const void *arg) {
    if (grain < 1)
        grain = 1;
    const size_t items = (n + grain - 1) / grain;
    if (items <= 1 || e->nth == 1) {
        fn(arg, 0, n, 0);
        return;
    }
    rows_job j = { fn, arg, n, grain };
    pk_pool_run(e->pool, rows_item, &j, (int)items);
}

/* A grain that gives each thread about eight items, at least `least` */
static size_t grain(const pk_embed *e, size_t n, size_t least) {
    size_t g = (n + 8 * (size_t)e->nth - 1) / (8 * (size_t)e->nth);
    return g < least ? least : g;
}

static float *scratch(const pk_embed *e, int th) { return e->scr + (size_t)th * e->scr_n; }

/* ----------------------------------------------------------- products --- */

/* out[p][r] = W x[p] + bias[r] (ReLU'd with relu) for P positions, a row
 * of out os floats apart and one of x xs: a 1x1 convolution over an image
 * or a linear layer over frames. pk_k_gemm_f32 writes whole panels of 16
 * outputs, so a layer whose rows are not a multiple of 16 (B2's 20, 36,
 * 40, 72 and 120) goes through a thread's scratch and its rows are copied
 * out. */
typedef struct {
    const pk_embed *e;
    float *out;
    size_t os, xs;
    const pk_lin *l;
    const float *bias, *x;
    int relu;
} lin_job;

static void lin_rows(const void *arg, size_t p0, size_t p1, int th) {
    const lin_job *j = arg;
    const pk_lin *l = j->l;
    if (l->rows16 <= j->os) {
        pk_k_gemm_f32(j->out + p0 * j->os, j->os, l->w, l->n, l->rows16, l->n, j->x + p0 * j->xs, j->xs,
                      (uint32_t)(p1 - p0), j->bias, 0, j->relu);
        return;
    }
    float *s = scratch(j->e, th);
    for (size_t p = p0; p < p1; p += LIN_P) {
        const uint32_t np = (uint32_t)(p1 - p < LIN_P ? p1 - p : LIN_P);
        pk_k_gemm_f32(s, l->rows16, l->w, l->n, l->rows16, l->n, j->x + p * j->xs, j->xs, np, j->bias, 0,
                      j->relu);
        for (uint32_t i = 0; i < np; i++)
            memcpy(j->out + (p + i) * j->os, s + (size_t)i * l->rows16, l->rows * sizeof(float));
    }
}

static void linear_on(pk_embed *e, float *out, size_t os, const pk_lin *l, const float *bias, const float *x,
                      size_t xs, size_t P, int relu) {
    lin_job j = { e, out, os, xs, l, bias, x, relu };
    on_rows(e, P, (grain(e, P, 16) + 15) & ~(size_t)15, lin_rows, &j);
}

/* the network's products, a stage of the profile; the features' are
 * linear_on's, in theirs */
static void linear(pk_embed *e, float *out, size_t os, const pk_lin *l, const float *bias, const float *x,
                   size_t xs, size_t P, int relu) {
    PROF(PK_P_LIN, linear_on(e, out, os, l, bias, x, xs, P, relu));
}

/* ------------------------------------------------- the other operations --- */

typedef struct {
    float *out;
    const float *x, *w, *b;
    uint32_t T, F, C, kt, kf;
    int depthwise;
} dw_job;

static void dw_rows(const void *arg, size_t t0, size_t t1, int th) {
    const dw_job *j = arg;
    (void)th;
    pk_k_dwconv2d(j->out, j->x, j->T, j->F, j->C, j->depthwise, j->w, j->b, j->kt, j->kf, (uint32_t)t0,
                  (uint32_t)t1);
}

/* a depthwise convolution over T rows of F x C, same-padded */
static void dwconv(pk_embed *e, float *out, const float *x, uint32_t T, uint32_t F, uint32_t C, int depthwise,
                   const float *w, const float *b, uint32_t kt, uint32_t kf) {
    dw_job j = { out, x, w, b, T, F, C, kt, kf, depthwise };
    /* the profile's two: the images' 3x3, and the time context's 7 to 59 frames long */
    PROF(F > 1 ? PK_P_DW : PK_P_CONV, on_rows(e, T, grain(e, T, 1), dw_rows, &j));
}

typedef struct {
    float *out;
    const float *x, *a, *b;
    uint32_t C;
    int add;
} cs_job;

static void cs_rows(const void *arg, size_t p0, size_t p1, int th) {
    const cs_job *j = arg;
    (void)th;
    pk_k_chanscale(j->out + p0 * j->C, j->x + p0 * j->C, p1 - p0, j->C, j->a, j->b, j->add);
}

/* x = x a + b, channel by channel, over P positions of C */
static void chanscale(pk_embed *e, float *x, size_t P, uint32_t C, const float *a, const float *b) {
    cs_job j = { x, x, a, b, C, 0 };
    PROF(PK_P_SCALE, on_rows(e, P, grain(e, P, 64), cs_rows, &j));
}

typedef struct {
    float *out;
    const float *x, *w, *b;
    uint32_t n;
    float eps;
} ln_job;

static void ln_rows(const void *arg, size_t p0, size_t p1, int th) {
    const ln_job *j = arg;
    (void)th;
    pk_k_layernorm_div(j->out + p0 * j->n, j->n, j->x + p0 * j->n, j->n, (uint32_t)(p1 - p0), j->n, j->w, j->b,
                       j->eps);
}

/* a layer norm of each of P positions' n channels, in place */
static void layernorm(pk_embed *e, float *x, size_t P, uint32_t n, const float *w, const float *b, float eps) {
    ln_job j = { x, x, w, b, n, eps };
    PROF(PK_P_NORM, on_rows(e, P, grain(e, P, 16), ln_rows, &j));
}

typedef struct { float *x; const float *y; int relu; } add_job;

static void add_rows(const void *arg, size_t i0, size_t i1, int th) {
    const add_job *j = arg;
    (void)th;
    for (size_t i = i0; i < i1; i++) {
        const float v = j->x[i] + j->y[i];
        j->x[i] = j->relu && !(v > 0) ? 0.0f : v;
    }
}

/* x = x + y over n, then ReLU'd with relu: a residual's sum */
static void add(pk_embed *e, float *x, const float *y, size_t n, int relu) {
    add_job j = { x, y, relu };
    PROF(PK_P_ADD, on_rows(e, n, grain(e, n, 4096), add_rows, &j));
}

/* ---------------------------------------------------------- the stages --- */

/* The mix of outputs [0, k] into out, [T][CF], upstream's weigth1d: out =
 * sum over n of mix[n] outs[n], each output at its own frame rate read at
 * t / its stride (upstream upsamples each to the first's by repeating its
 * frames, nearest), in order of n. */
typedef struct {
    const pk_embed *e;
    float *out;
    const float *mix;
    uint32_t k;
} mix_job;

static uint32_t out_stride(const pk_embw *w, uint32_t n) { return n ? w->st[n - 1].stt : 1; }

static void mix_rows(const void *arg, size_t t0, size_t t1, int th) {
    const mix_job *j = arg;
    const pk_embw *w = j->e->w;
    const uint32_t CF = w->CF;
    (void)th;
    for (size_t t = t0; t < t1; t++)
        for (uint32_t n = 0; n <= j->k; n++)
            pk_k_chanscale(j->out + t * CF, j->e->outs[n] + (t / out_stride(w, n)) * CF, 1, CF,
                           j->mix + (size_t)n * CF, NULL, n > 0);
}

static void mix(pk_embed *e, float *out, const float *m, uint32_t k) {
    mix_job j = { e, out, m, k };
    PROF(PK_P_MIX, on_rows(e, e->T, grain(e, e->T, 4), mix_rows, &j));
}

typedef struct {
    float *out;
    const float *x;
    const pk_estage *S;
} down_job;

static void down_rows(const void *arg, size_t t0, size_t t1, int th) {
    const down_job *j = arg;
    const pk_estage *S = j->S;
    (void)th;
    pk_k_patchconv(j->out, j->x, S->f, S->c_in, S->cexp, S->down_w, S->down_b, S->stt, S->sf, (uint32_t)t0,
                   (uint32_t)t1);
}

/* A residual block over the image x, T x F of C (upstream's ResBasicBlock
 * without its squeeze-excitation): x = ReLU(x + bn2(pw2(dw2(bn1(ReLU(pw1(
 * dw1(x)))))))), with t1 and t2 to work in */
static void block2d(pk_embed *e, const pk_eblock *B, float *x, float *t1, float *t2, uint32_t T, uint32_t F,
                    uint32_t C) {
    const size_t P = (size_t)T * F;
    dwconv(e, t1, x, T, F, C, 1, B->dw1, NULL, 3, 3);
    linear(e, t2, C, &B->pw1, B->pw1.b, t1, C, P, 1);
    chanscale(e, t2, P, C, B->bn1_a, B->bn1_b);
    dwconv(e, t1, t2, T, F, C, 1, B->dw2, NULL, 3, 3);
    linear(e, t2, C, &B->pw2, B->pw2.b, t1, C, P, 0);
    add(e, x, t2, P * C, 1);
}

/* The attention's items: a head's queries [i0, i0 + ATT_Q), each a row of
 * scores against every key (pk_k_gemm_f32 over the keys' panels), softmax,
 * and the sum of the values it weights (over the values' panels) */
typedef struct {
    const pk_embed *e;
    uint32_t T, hC, dk;
} att_job;

static void att_item(void *arg, int item, int th) {
    const att_job *j = arg;
    const pk_embed *e = j->e;
    const uint32_t T = j->T, T16 = up16(T), dk = j->dk, dk16 = up16(dk), hC = j->hC;
    const uint32_t nq = (T + ATT_Q - 1) / ATT_Q, h = (uint32_t)item / nq, i0 = (uint32_t)item % nq * ATT_Q;
    const uint32_t n = T - i0 < ATT_Q ? T - i0 : ATT_Q;
    float *s = scratch(e, th), *o = s + (size_t)ATT_Q * T16;
    pk_k_gemm_f32(s, T16, e->kp + (size_t)h * T16 * dk, dk, T16, dk, e->q + (size_t)i0 * hC + h * dk, hC, n, NULL,
                  0, 0);
    for (uint32_t i = 0; i < n; i++) pk_k_softmax(s + (size_t)i * T16, T, 1.0f);
    pk_k_gemm_f32(o, dk16, e->vp + (size_t)h * dk16 * T, T, dk16, T, s, T16, n, NULL, 0, 0);
    for (uint32_t i = 0; i < n; i++)
        memcpy(e->o + (size_t)(i0 + i) * hC + h * dk, o + (size_t)i * dk16, dk * sizeof(float));
}

/* q scaled, K's and V's panels, and the items: the attention's own part,
 * between q's, k's and v's products and the out projection's */
static void attend(pk_embed *e, uint32_t hC, uint32_t T) {
    const uint32_t dk = hC / PK_EMB_HEADS, T16 = up16(T), dk16 = up16(dk);
    const size_t P = T;
    const float scale = (float)(1.0 / sqrt((double)dk));     /* head_dim ** -0.5 */
    for (size_t i = 0; i < P * hC; i++) e->q[i] = e->q[i] * scale;
    /* K as panels of 16 keys a head, ld dk; V as panels of 16 of a head's
     * dimensions, ld T; the padding zero */
    for (uint32_t h = 0; h < PK_EMB_HEADS; h++) {
        float *kp = e->kp + (size_t)h * T16 * dk, *vp = e->vp + (size_t)h * dk16 * T;
        for (uint32_t i = 0; i < T16; i++)
            for (uint32_t d = 0; d < dk; d++)
                kp[((size_t)(i / 16) * dk + d) * 16 + i % 16] = i < T ? e->k[(size_t)i * hC + h * dk + d] : 0.0f;
        for (uint32_t d = 0; d < dk16; d++)
            for (uint32_t i = 0; i < T; i++)
                vp[((size_t)(d / 16) * T + i) * 16 + d % 16] = d < dk ? e->v[(size_t)i * hC + h * dk + d] : 0.0f;
    }
    att_job j = { e, T, hC, dk };
    const int items = (int)(PK_EMB_HEADS * ((T + ATT_Q - 1) / ATT_Q));
    if (e->nth == 1)
        for (int i = 0; i < items; i++) att_item(&j, i, 0);
    else
        pk_pool_run(e->pool, att_item, &j, items);
}

/* Self-attention over h's T frames, PK_EMB_HEADS heads (Transformers'
 * wav2vec2 attention, upstream's MultiHeadAttention): q = q_proj(h) times
 * dk^-1/2, softmax(q k^T) v, then out_proj, into e->g */
static void attention(pk_embed *e, const pk_etcm *t, uint32_t T) {
    const uint32_t hC = t->hC;
    const size_t P = T;
    linear(e, e->q, hC, &t->q, t->q.b, e->h, hC, P, 0);
    linear(e, e->k, hC, &t->k, t->k.b, e->h, hC, P, 0);
    linear(e, e->v, hC, &t->v, t->v.b, e->h, hC, P, 0);
    PROF(PK_P_ATT, attend(e, hC, T));
    linear(e, e->g, hC, &t->o, t->o.b, e->o, hC, P, 0);
}

/* A time context block over y, T frames of CF, in place (upstream's
 * TimeContextBlock1d, 'conv+att'): y += exp(tcm(red(y))) */
static void tcm(pk_embed *e, const pk_etcm *t, float *y, uint32_t T) {
    const uint32_t hC = t->hC, CF = e->w->CF;
    const size_t P = T;
    linear(e, e->h, hC, &t->red, t->red.b, y, CF, P, 0);
    layernorm(e, e->h, P, hC, t->red_lnw, t->red_lnb, 1e-6f);
    /* ConvNeXt-like: h += pw(GELU(bn(dwconv(h)))), the BatchNorm in the convolution */
    for (int c = 0; c < PK_EMB_CNX; c++) {
        const pk_ecnx *x = &t->cnx[c];
        dwconv(e, e->u, e->h, T, 1, hC, 1, x->dw, x->dw_b, x->k, 1);
        PROF(PK_P_ACT, pk_k_gelu(e->u, P * hC));
        linear(e, e->g, hC, &x->pw, x->pw.b, e->u, hC, P, 0);
        add(e, e->h, e->g, P * hC, 0);
    }
    /* the Transformer layer, post-LN: h = LN1(h + att(h)); h = LN2(h + ff(h)) */
    attention(e, t, T);
    add(e, e->h, e->g, P * hC, 0);
    layernorm(e, e->h, P, hC, t->ln1w, t->ln1b, 1e-6f);
    linear(e, e->u, hC, &t->up, t->up.b, e->h, hC, P, 0);
    PROF(PK_P_ACT, pk_k_gelu_tanh(e->u, P * hC));
    linear(e, e->g, hC, &t->down, t->down.b, e->u, hC, P, 0);
    add(e, e->h, e->g, P * hC, 0);
    layernorm(e, e->h, P, hC, t->ln2w, t->ln2b, 1e-6f);
    /* back to CF, added to the block's input: e->x1 is free while a stage
     * runs its time context, the mix it began with long read */
    linear(e, e->x1, CF, &t->exp, t->exp.b, e->h, hC, P, 0);
    add(e, y, e->x1, P * CF, 0);
}

static void stage(pk_embed *e, uint32_t i) {
    const pk_embw *w = e->w;
    const pk_estage *S = &w->st[i];
    const uint32_t To = e->T / S->stt, CF = w->CF;
    float *y = e->outs[i + 1];
    mix(e, e->x1, S->mix, i);
    down_job dj = { e->a, e->x1, S };
    PROF(PK_P_PATCH, on_rows(e, To, grain(e, To, 1), down_rows, &dj));
    for (uint32_t j = 0; j < S->blocks; j++) block2d(e, &S->b[j], e->a, e->b, e->c, To, S->f, S->cexp);
    if (S->exp != 1)
        linear(e, y, S->c, &S->proj, S->proj.b, e->a, S->cexp, (size_t)To * S->f, 0);
    else
        memcpy(y, e->a, (size_t)To * CF * sizeof(float));
    if (S->t)
        tcm(e, S->t, y, To);
}

/* ---------------------------------------------------------- features --- */

/* The log-mel features of n samples into e->feat, [frames][n_mels]
 * (upstream's TFMelBanks: NormalizeAudio, PreEmphasis, SpectralFeaturesTF
 * in 'melbanks' mode, then the log and each band less its mean). The sums
 * of the clip's statistics are taken in double and rounded once, as
 * torch's float reductions come out within an ulp of the exact ones. */
static void features(pk_embed *e, const float *x, size_t n) {
    const pk_model *m = e->m;
    const pk_embw *w = e->w;
    const uint32_t hop = m->hop, pad = hop / 2, bins = w->bins, M = m->n_mels, frames = e->frames;
    const float eps = w->eps, hi = 1.0f / eps;
    float *y = e->sig + pad;
    for (size_t i = 0; i < n; i++) y[i] = isfinite(x[i]) ? x[i] : 0.0f;
    if (w->norm_signal) {                 /* (x - mean) / (std + eps), std over n */
        double s = 0, v = 0;
        for (size_t i = 0; i < n; i++) s += y[i];
        const double mean = s / (double)n;
        for (size_t i = 0; i < n; i++) v += (y[i] - mean) * (y[i] - mean);
        const float mf = (float)mean, sd = (float)sqrt(v / (double)n) + eps;
        for (size_t i = 0; i < n; i++) y[i] = (y[i] - mf) / sd;
    }
    if (w->preemph) {                     /* reflect-padded by one: y[-1] is y[1] */
        float prev = y[1];
        for (size_t i = 0; i < n; i++) {
            const float cur = y[i];
            y[i] = w->pre[0] * prev + w->pre[1] * cur;
            prev = cur;
        }
    }
    memset(e->sig, 0, pad * sizeof(float));
    memset(y + n, 0, (hop - pad) * sizeof(float) + sizeof(float));
    /* frame t is the win samples from t hop of the padded signal: the
     * product reads them in place, a frame hop floats after the last */
    linear_on(e, e->spec, 2 * bins, &w->dft, w->dft.b, e->sig, hop, frames, 0);
    for (size_t t = 0; t < frames; t++)
        for (uint32_t b = 0; b < bins; b++) {
            const float re = e->spec[t * 2 * bins + b], im = e->spec[t * 2 * bins + bins + b];
            const float p = re * re + im * im;
            e->pw[t * bins + b] = p < eps ? eps : p > hi ? hi : p;
        }
    linear_on(e, e->feat, M, &w->mel, w->mel.b, e->pw, bins, frames, 0);
    for (uint32_t b = 0; b < M; b++) {
        double s = 0;
        for (size_t t = 0; t < frames; t++) {
            float v = e->feat[t * M + b];
            v = (v < eps ? eps : v > hi ? hi : v) + eps;
            s += e->feat[t * M + b] = pk_logf(v);
        }
        const float mean = (float)(s / frames);
        for (size_t t = 0; t < frames; t++) e->feat[t * M + b] = e->feat[t * M + b] - mean;
    }
}

/* ----------------------------------------------------------- the head --- */

typedef struct {
    const pk_embed *e;
    const float *x;              /* [T][CF], the pooling's input */
} pool_job;

/* Channels [c0, c1) of the attentive pooling: the softmax over the clip's
 * frames of each channel's attention, and the mean and deviation it
 * weights (upstream's ASTP: sum(a x), sqrt(sum(a x^2) - mean^2), the
 * variance held to 1e-7) */
static void pool_rows(const void *arg, size_t c0, size_t c1, int th) {
    const pool_job *j = arg;
    const pk_embed *e = j->e;
    const uint32_t T = e->T, CF = e->w->CF;
    float *a = scratch(e, th);
    for (size_t c = c0; c < c1; c++) {
        for (uint32_t t = 0; t < T; t++) a[t] = e->ep[(size_t)t * CF + c];
        pk_k_softmax(a, T, 1.0f);
        double s = 0, s2 = 0;
        for (uint32_t t = 0; t < T; t++) {
            const float v = j->x[(size_t)t * CF + c];
            s += a[t] * v;
            s2 += a[t] * (v * v);
        }
        const float mean = (float)s, var = (float)s2 - mean * mean;
        e->pooled[c] = mean;
        e->pooled[CF + c] = sqrtf(var > 1e-7f ? var : 1e-7f);
    }
}

/* The clip's statistics, every frame's context: each channel's mean and
 * deviation (torch.var's, unbiased, plus 1e-7) over x's T frames, into ctx */
static void clip_stats(const float *x, uint32_t T, uint32_t CF, float *ctx) {
    for (uint32_t c = 0; c < CF; c++) {
        double sum = 0, v = 0;
        for (uint32_t t = 0; t < T; t++) sum += x[(size_t)t * CF + c];
        const double mean = sum / T;
        for (uint32_t t = 0; t < T; t++) v += (x[(size_t)t * CF + c] - mean) * (x[(size_t)t * CF + c] - mean);
        ctx[c] = (float)mean;
        ctx[CF + c] = sqrtf((float)(v / (T - 1)) + 1e-7f);
    }
}

/* x [T][CF] to the embedding, scaled to length 1, in out */
static void head(pk_embed *e, const float *x, float *out) {
    const pk_embw *w = e->w;
    const uint32_t T = e->T, CF = w->CF, E = w->embed_dim;
    float *ctx = e->pooled;
    PROF(PK_P_HEAD, clip_stats(x, T, CF, ctx));
    /* linear1 over [x; mean; std]: the statistics' columns once, as the bias
     * of the frames' */
    linear(e, e->cvec, w->l1s.rows16, &w->l1s, w->l1s.b, ctx, 2 * CF, 1, 0);
    linear(e, e->z, w->bottleneck, &w->l1x, e->cvec, x, CF, T, 0);
    PROF(PK_P_ACT, pk_k_tanh(e->z, (size_t)T * w->bottleneck));
    linear(e, e->ep, CF, &w->l2, w->l2.b, e->z, w->bottleneck, T, 0);
    pool_job j = { e, x };
    PROF(PK_P_HEAD, on_rows(e, CF, grain(e, CF, 16), pool_rows, &j));
    pk_k_chanscale(e->pooled, e->pooled, 1, 2 * CF, w->hbn_a, w->hbn_b, 0);
    linear(e, e->emb, w->head.rows16, &w->head, w->head.b, e->pooled, 2 * CF, 1, 0);
    double n2 = 0;
    for (uint32_t i = 0; i < E; i++) n2 += (double)e->emb[i] * e->emb[i];
    const float norm = (float)sqrt(n2);
    for (uint32_t i = 0; i < E; i++) out[i] = norm > 0 ? e->emb[i] / norm : 0.0f;
}

/* -------------------------------------------------------------- the API --- */

int pk_embed_dim(const pk_model *m) { return m && m->embedder ? (int)m->ew.embed_dim : 0; }

pk_embed *pk_embed_new(const pk_model *m, int threads) {
    if (!m || !m->embedder)
        return NULL;
    pk_embed *e = calloc(1, sizeof *e);
    if (!e)
        return NULL;
    e->m = m;
    e->w = &m->ew;
    /* A thread a core of every kind but the slowest (pk_os_cores_but_slowest),
     * eight at most. Of two kinds that is the fast one. Of a phone's three it
     * is the prime and the big, where the fastest kind can be one core: a
     * Galaxy S24's B4 clip of 4 s took 310.5 ms on its X4 alone, 106.3 on the
     * six and 122.2 on all eight (backend/neon/CLIMB.md, 2026-12-06, the
     * embedder's threads on a phone). Eight at most: a 4 s clip
     * (core/voices.c's) has no work for a ninth on any machine measured, and
     * two of six lose with more - a 9950X's sixteen cross its two L3s
     * (10.2 ms against 6.0 at eight), an N1X's ten under Windows take 17.1
     * to 18.3 ms against 13.9 to 14.6. An i9-12900HK's fourteen are level
     * with eight at 4 s and 4% ahead at 16 s (the same file, 2026-12-03, the
     * embedder's default threads). */
    int most = pk_os_cores_but_slowest();
    e->pool = pk_pool_new(threads > 0 ? threads : most < EMB_THREADS ? most : EMB_THREADS);
    if (!e->pool) {
        free(e);
        return NULL;
    }
    e->nth = pk_pool_threads(e->pool);
    /* the widest product that goes through scratch, and the time context's */
    const pk_embw *w = e->w;
    uint32_t r = up16(2 * w->bins);
    if (up16(m->n_mels) > r) r = up16(m->n_mels);
    if (up16(w->embed_dim) > r) r = up16(w->embed_dim);
    if (up16(w->bottleneck) > r) r = up16(w->bottleneck);
    for (uint32_t i = 0; i < w->n_stages; i++) {
        const pk_estage *S = &w->st[i];
        if (up16(S->cexp) > r) r = up16(S->cexp);
        if (S->t && S->t->hC > e->hmax) e->hmax = S->t->hC;
    }
    if (up16(e->hmax) > r) r = up16(e->hmax);
    e->rmax = r;
    return e;
}

void pk_embed_free(pk_embed *e) {
    if (!e)
        return;
    pk_pool_free(e->pool);
    free(e->mem);
    free(e);
}

int pk_embed_threads(const pk_embed *e) { return e->nth; }

/* The workspace for n samples (e->frames and e->T already set), carved
 * from one block as core/diar.c carves a diarizer's: a first pass counts
 * from 0, a second assigns from the block's aligned start */
#define CARVE(dst, n, sz) do {                                         \
        uint64_t at_ = (p + 63) & ~(uint64_t)63;                       \
        p = at_ + (uint64_t)(n) * (sz);                                \
        if (pass) (dst) = (void *)(uintptr_t)at_;                      \
    } while (0)

static int carve(pk_embed *e, size_t n) {
    const pk_embw *w = e->w;
    const uint64_t T = e->T, F = e->frames, CF = w->CF, T16 = up16(e->T), H = e->hmax;
    uint64_t img = 0;
    for (uint32_t i = 0; i < w->n_stages; i++) {
        const uint64_t s = T / w->st[i].stt * w->st[i].f * w->st[i].cexp;
        if (s > img) img = s;
    }
    /* a thread's scratch: a product's LIN_P positions, an attention item's
     * scores and values, or a pooling channel's frames */
    uint64_t scr = (uint64_t)LIN_P * e->rmax;
    if (H && (uint64_t)ATT_Q * (T16 + up16(H / PK_EMB_HEADS)) > scr) scr = (uint64_t)ATT_Q * (T16 + up16(H / PK_EMB_HEADS));
    if (T16 > scr) scr = T16;
    if (up16(w->bottleneck) > scr) scr = up16(w->bottleneck);
    scr = (scr + 15) & ~(uint64_t)15;
    void *mem = NULL;
    for (int pass = 0; pass < 2; pass++) {
        uint64_t p = pass ? ((uintptr_t)mem + 63) & ~(uintptr_t)63 : 0;
        CARVE(e->sig, (uint64_t)n + e->m->hop + 1, sizeof(float));
        CARVE(e->spec, F * 2 * w->bins, sizeof(float));
        CARVE(e->pw, F * w->bins, sizeof(float));
        CARVE(e->feat, F * e->m->n_mels, sizeof(float));
        CARVE(e->outs[0], T * CF, sizeof(float));
        for (uint32_t i = 0; i < w->n_stages; i++) CARVE(e->outs[i + 1], T / w->st[i].stt * CF, sizeof(float));
        CARVE(e->x1, T * CF, sizeof(float));
        CARVE(e->x2, T * CF, sizeof(float));
        CARVE(e->ep, T * CF, sizeof(float));
        CARVE(e->a, img, sizeof(float));
        CARVE(e->b, img, sizeof(float));
        CARVE(e->c, img, sizeof(float));
        CARVE(e->h, T * H, sizeof(float));
        CARVE(e->u, T * H, sizeof(float));
        CARVE(e->g, T * H, sizeof(float));
        CARVE(e->q, T * H, sizeof(float));
        CARVE(e->k, T * H, sizeof(float));
        CARVE(e->v, T * H, sizeof(float));
        CARVE(e->o, T * H, sizeof(float));
        CARVE(e->kp, T16 * H, sizeof(float));
        CARVE(e->vp, (uint64_t)PK_EMB_HEADS * up16(H / PK_EMB_HEADS) * T, sizeof(float));
        CARVE(e->z, T * up16(w->bottleneck), sizeof(float));
        CARVE(e->pooled, 2 * CF, sizeof(float));
        CARVE(e->cvec, up16(w->bottleneck), sizeof(float));
        CARVE(e->emb, up16(w->embed_dim), sizeof(float));
        CARVE(e->scr, (uint64_t)e->nth * scr, sizeof(float));
        if (!pass) {
            if (p + 64 > SIZE_MAX || !(mem = malloc((size_t)p + 64)))
                return -1;
        }
    }
    free(e->mem);
    e->mem = mem;
    e->scr_n = (size_t)scr;
    e->cap = n;
    return 0;
}

int pk_embed_run(pk_embed *e, const float *x, size_t n, float *out) {
    const pk_model *m = e->m;
    const pk_embw *w = e->w;
    const uint32_t hop = m->hop, pad = hop / 2, ts = w->time_stride;
    if (n < 2 || n > (size_t)EMB_MAX_SECONDS * m->sample_rate)
        return -1;
    /* torch's conv1d over the padded signal: a frame for every hop that
     * leaves a whole window inside it; the network takes a multiple of its
     * time stride, and at least two of its last stage's frames */
    const size_t L = n + 2 * (size_t)pad;
    const uint32_t frames = L < w->win ? 0 : (uint32_t)((L - w->win) / hop + 1);
    const uint32_t T = frames - frames % ts;
    if (T < 2 * ts)
        return -1;
    pk_os_throttle was = pk_os_unthrottle();
    e->frames = frames;
    e->T = T;
    /* a workspace carved for a longer clip holds this one: every size
     * grows with n */
    const int rc = n > e->cap || !e->mem ? carve(e, n) : 0;
    if (rc == 0) {
        PROF(PK_P_MEL, features(e, x, n));
        dwconv(e, e->outs[0], e->feat, T, m->n_mels, w->C, 0, w->stem_w, w->stem_b, 3, 3);
        layernorm(e, e->outs[0], (size_t)T * m->n_mels, w->C, w->stem_lnw, w->stem_lnb, 1e-6f);
        for (uint32_t i = 0; i < w->n_stages; i++) stage(e, i);
        mix(e, e->x1, w->fin_mix, w->n_stages);
        const float *px = e->x1;
        if (w->pool_2d) {                 /* channel c f_last + f, upstream's [c][f] reshape */
            const uint32_t cl = w->c_last, fl = w->f_last, CF = w->CF;
            for (size_t t = 0; t < T; t++)
                for (uint32_t f = 0; f < fl; f++)
                    for (uint32_t c = 0; c < cl; c++)
                        e->x2[t * CF + (size_t)c * fl + f] = e->x1[t * CF + (size_t)f * cl + c];
            px = e->x2;
        }
        head(e, px, out);
    }
    pk_os_rethrottle(was);
    return rc;
}
