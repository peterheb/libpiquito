/* The diarizer: who speaks when, each of up to eight speakers' probability
 * every 10 ms.
 *
 * NVIDIA's Nemotron 3 Diarization (huggingface.co/nvidia/Nemotron-3-
 * Diarization), a Streaming Sortformer, as NeMo runs it at commit cd61689
 * (SortformerEncLabelModel.forward_streaming, and SortformerModules'
 * streaming_update and _compress_spkcache) at batch size one, in the 30.4 s
 * configuration the file carries. tools/piquito_tools/nemotron3.py (the
 * network) and sortformer.py (the cache) are the float64 reference this is
 * read beside:
 *
 *   features    core/mel.c's log-mel, not normalized, with the model's own
 *               tables (Parakeet's rounded to bfloat16), each frame from the
 *               recording's samples: a chunk's frames are the whole
 *               recording's, zeros past its ends
 *   stacking    8 feature frames side by side, 1024 wide, through a matrix
 *               to 512: an 80 ms frame. The features are [T][128], so eight
 *               of them are already one row of 1024, and nothing is copied
 *   a step      [the speaker cache; the FIFO; a chunk and its right context]
 *               through a layer norm, then 31 layers of
 *                 x += attention(LN x)   8 heads of 64, the queries and keys
 *                                        turned by rotary positions counted
 *                                        from the step's first frame
 *                 x += ff(LN x)          512 to 2048, GELU, to 512
 *               then a layer norm, a projection to 192, the upsampler (a
 *               convolution over 3 frames to 8 x 192: eight 10 ms frames for
 *               each 80 ms one) and the head (ReLU, 192 x 192, ReLU, a row a
 *               speaker, sigmoid)
 *   the cache   the chunk's 80 ms frames join the FIFO; those that overflow
 *               it join the speaker cache, which is then cut back to 264:
 *               for each speaker the frames most clearly that speaker
 *               alone, and a learned silence frame after them (cut, below)
 *
 * The speakers come out in the order they first spoke, column 0 whoever
 * spoke first, and the cache keeps that order over a recording of any
 * length: each step hears frames of every speaker heard so far. The cache
 * and the FIFO hold stacked frames, the network's input, not its output.
 *
 * Every matrix product is pk_k_gemm_q8, int8 weights against activations
 * quantized in blocks of 32, the recognizer's rule (AGENT_NOTES.md, "Why int8";
 * docs/DIARIZATION.md, "Why int8", measures it for this model), and so
 * are the attention's scores, a head's keys the weights its queries meet
 * (keys_tile). The attention's weighted sum is float, on pk_k_gemm_f32.
 * Each pass is split over the pool, and no output element depends on how,
 * so a run is the same bits on any number of threads and every backend
 * gives ref's. The rotation, the means and the cache's cut are plain loops
 * here, the same bits on every machine under -ffp-contract=off.
 */
#include "env.h"
#include "gpu.h"
#include "kernels.h"
#include "mel.h"
#include "model.h"
#include "os.h"
#include "passes.h"
#include "pkf.h"
#include "pool.h"
#include "vmath.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define QB 32                    /* the activations' blocks, the rule above */
#define ATT_BLOCK 16             /* queries an attention item takes */
#define LN_HALF -0.69314718055994530942     /* log(0.5), as NeMo's Python float */

static uint32_t min32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t up16(uint32_t x) { return (x + 15) & ~15u; }

/* The race of every core against all but the slowest kind (layers): the
 * steps raced, two a side, and the most of a step's layers timed; the
 * narrow side's early way out of its first turn, the layers it is given
 * and how many of every core's median the best of them may take (behind);
 * and the part of every core's median it has to win its second turn by */
#define TUNE_STEPS  4
#define TUNE_LAYERS 32
#define TUNE_OUT    4
#define TUNE_FAR    2
#define TUNE_BY     16

typedef struct {
    float *sc;                   /* a block of attention scores: ATT_BLOCK x a step's keys */
    float *row;                  /* a frame of a layer norm's output, or a tile's hidden */
    int8_t *kq;                  /* sixteen keys in int8, on their way into a panel */
    float *mel;                  /* pk_mel_block's scratch */
    const float **win;           /* a block of feature frames' windows */
} diar_ws;

struct pk_diar {
    const pk_model *m;
    const pk_diarw *w;
    pk_pool *pool;
    int nth;
    /* Every core, or every kind's but the slowest's (pk_os_cores_but_slowest,
     * `fast` of them, the narrow side) where the cores are of more kinds
     * than one and the threads are libpiquito's choice: `tune` the steps still
     * to race (layers), their layers' times in took, every core's and the
     * narrow side's; `wide` the threads the passes run on; `ran` once a
     * step has. */
    int fast, wide, tune, ran;
    int                 gpu_mode;
    int                 gpu_tried;
    struct pk_gpu_diar *gpu;
    pk_gpu_info         gpu_info;
    double took[2][TUNE_STEPS / 2 * TUNE_LAYERS];
    uint32_t ntook[2];
    uint32_t S, S16, D, F, H, dk, P, U, f;
    uint32_t tmax;               /* a step's most frames: cache, FIFO, chunk and context */
    uint32_t emax;               /* a chunk's most 80 ms frames, its context included */
    uint32_t cmax;               /* the cache's most frames, before a cut */

    /* the recording */
    int64_t got;                 /* samples fed */
    int64_t stt;                 /* the next chunk's first feature frame */
    float  *buf;                 /* samples [buf_at, buf_at + buf_n) of the recording */
    int64_t buf_at;
    size_t  buf_n, buf_cap;

    /* a chunk's features */
    float *y;                    /* its frames' samples, preemphasized */
    float *feat;                 /* [f (emax + 1)][n_mels] */

    /* a step */
    float *in;                   /* [tmax][D]: the cache, the FIFO and the chunk, stacked */
    float *x, *q, *k, *o;        /* [tmax][D]: the stream; the queries, keys, attention */
    float *u;                    /* [tmax][F]: the feed-forward's hidden */
    int8_t *q8, *k8;             /* the scores' operands (keys_tile): the queries, [H][tmax][dk],
                                  * and each head's keys, a PK_Q8 matrix of a step's frames by dk */
    float *qd, *ks;              /* their scales: a query's blocks', a key's */
    float *vp;                   /* V as pk_k_gemm_f32 panels */
    float *cosr, *sinr;          /* [tmax][dk/2]: the rotary positions' */
    float *pj;                   /* [tmax][P]: the projection */
    float *ups;                  /* [U tmax][P]: the upsampled frames */
    float *hh;                   /* [U tmax][P]: the head's hidden */
    float *logit;                /* [U tmax][S16] */
    float *prob;                 /* [U tmax][S]: each 10 ms frame's probabilities */
    float *p80;                  /* [tmax][S]: each 80 ms frame's, their mean */
    pk_act act, hid, a1;         /* int8: a product's input; the hidden; the projection's */
    pk_packed packed;            /* a product's input in the backend's order (passes.h) */
    diar_ws *tws;
    void *mem;                   /* the block every array here is carved from */

    /* the cache */
    float   *cache, *cache_p;    /* [cmax][D], [cmax][S] */
    uint32_t nc;
    int      has_p;              /* cache_p kept: from the first cut on */
    float   *fifo;               /* [fifo_len + chunk_len][D] */
    uint32_t nf;
    float   *sc;                 /* the cut's scores, [cmax][S] */
    float   *flat;               /* [S][cmax + sil_frames]: them speaker by speaker */
    uint32_t *ord, *tmp;         /* indices, and the merge sort's scratch */
    float   *cut_e, *cut_p;      /* the cache after a cut, before it replaces the old */
};

/* ---------------------------------------------------------------- passes --- */

typedef struct { pk_diar *d; float *out; const float *x, *w, *b; uint32_t T; } norm_job;

static void norm_item(void *arg, int i, int th) {
    (void)th;
    norm_job *j = arg;
    const uint32_t D = j->d->D, t0 = (uint32_t)i * 16, nt = min32(16, j->T - t0);
    pk_k_layernorm(j->out + (size_t)t0 * D, D, j->x + (size_t)t0 * D, D, nt, D, j->w, j->b, j->d->m->ln_eps);
}

/* out = LN(x) over T frames of D */
static void norm(pk_diar *d, float *out, const float *x, uint32_t T, const float *w, const float *b) {
    norm_job j = { d, out, x, w, b, T };
    pk_pool_run(d->pool, norm_item, &j, (int)((T + 15) / 16));
}

/* A layer norm straight into the int8 activations, a frame at a time
 * through a row of thread scratch, as core/encoder.c's normq */
static void normq_item(void *arg, int i, int th) {
    norm_job *j = arg;
    pk_diar *d = j->d;
    float *row = d->tws[th].row;
    for (uint32_t t = (uint32_t)i * 16; t < min32((uint32_t)i * 16 + 16, j->T); t++) {
        pk_k_layernorm(row, d->D, j->x + (size_t)t * d->D, d->D, 1, d->D, j->w, j->b, d->m->ln_eps);
        pk_quant_part(&d->act, t, 0, d->D, row);
    }
}

/* d->act for T frames of LN(x) */
static void normq(pk_diar *d, const float *x, uint32_t T, const float *w, const float *b) {
    norm_job j = { d, NULL, x, w, b, T };
    d->act.n = d->D;
    d->act.qb = QB;
    d->act.T = T;
    pk_pool_run(d->pool, normq_item, &j, (int)((T + 15) / 16));
}

/* The feed-forward's hidden, GELU'd and quantized by the items of its up
 * product, each over its own tile while it is in its core's cache, as the
 * recognizer's SiLU is (core/encoder.c, siluq_tile) */
static void geluq_tile(void *arg, uint32_t r0, uint32_t nr, uint32_t c0, uint32_t nc, int th) {
    pk_diar *d = arg;
    float *row = d->tws[th].row;
    for (uint32_t t = c0; t < c0 + nc; t++) {
        memcpy(row, d->u + (size_t)t * d->F + r0, nr * sizeof *row);
        pk_k_gelu(row, nr);
        pk_quant_part(&d->hid, t, r0, nr, row);
    }
}

typedef struct { pk_diar *d; uint32_t T; } frames_job;

/* Head h's queries [t0, t0 + nt) of a step, a product's activations: a
 * head's dk dimensions in blocks of QB */
static pk_act queries(const pk_diar *d, uint32_t h, uint32_t t0, uint32_t nt) {
    const size_t at = (size_t)h * d->tmax + t0;
    return (pk_act){ d->q8 + at * d->dk, d->qd + at * (d->dk / QB), d->dk, QB, nt };
}

/* Frames [t0, t0 + nt) of head h's dimensions in x ([T][D]: the queries or
 * the keys) turned by their rotary angles: dimensions i and i + dk/2 as a
 * pair (torch's "rotate half"),
 *
 *   (a, b) -> (a cos - b sin, b cos + a sin)
 *
 * which is NeMo's x cos + rotate_half(x) sin, operation for operation. */
static void rotate(const pk_diar *d, float *x, uint32_t h, uint32_t t0, uint32_t nt) {
    const uint32_t h2 = d->dk / 2;
    for (uint32_t t = t0; t < t0 + nt; t++) {
        const float *c = d->cosr + (size_t)t * h2, *s = d->sinr + (size_t)t * h2;
        float *z = x + (size_t)t * d->D + (size_t)h * d->dk;
        for (uint32_t k = 0; k < h2; k++) {
            const float a = z[k], b = z[k + h2];
            z[k] = a * c[k] - b * s[k];
            z[k + h2] = b * c[k] + a * s[k];
        }
    }
}

/* The tile of Q's product rows [r0, r0 + nr), whole heads, by frames [c0,
 * c0 + nc): turned, and quantized as the scores' activations (keys_tile) */
static void queries_tile(void *arg, uint32_t r0, uint32_t nr, uint32_t c0, uint32_t nc, int th) {
    (void)th;
    pk_diar *d = ((frames_job *)arg)->d;
    for (uint32_t h = r0 / d->dk; h < (r0 + nr) / d->dk; h++) {
        rotate(d, d->q, h, c0, nc);
        pk_act a = queries(d, h, c0, nc);
        pk_k_quantize(&a, d->q + (size_t)c0 * d->D + h * d->dk, d->D);
    }
}

/* The scores are an int8 product, Q the activations and a head's keys the
 * weights, rounded as every matrix here is: a query's dk dimensions in
 * blocks of QB, a key with a scale of its own, PK_Q8's row. First the
 * head's mean key over the step's frames comes off its keys,
 *
 *   mean[c] = (k[0][c] + k[1][c] + ... + k[T-1][c]) / T      in that order
 *   k[t][c] = k[t][c] - mean[c]
 *
 * which moves all of a query's scores by one amount, q . mean, that its
 * softmax undoes, and leaves a key's scale to cover what tells it from
 * the others instead of the offset they share. Then each key is
 * pk_k_quantize's block, its bytes laid into PK_Q8's panels (core/pkf.h:
 * 16 keys a panel, a group the same 4 dimensions of each), the keys past
 * the step's last zeros. All of it in the tile of K's product that is the
 * head's every key (layer), while that is in the core's cache.
 *
 * docs/DIARIZATION.md, "The attention in int8", measures the rounding
 * against float32: AMI's DER 0.006 points more with the mean key off (t
 * 0.2), 0.048 without, in numpy; and this C's rows 0.061 more where they
 * were 0.064 with the scores float (t 1.6 both). And the time: the product is SDOT's or VNNI's where the
 * float one was FMLA's or FMA's, the ten minutes 6% less on a GB10 and an
 * i9-12900HK and 8% on a Pi 5; an SME unit's SMOPA is level with its
 * FMOPA at 64 inputs, so a Mac gains on its threads off the unit (a base
 * M4 5%), and one thread alone loses 1 to 2% (backend/neon-dp/CLIMB.md,
 * 2026-11-24). */
static void keys_tile(void *arg, uint32_t r0, uint32_t nr, uint32_t c0, uint32_t nc, int th) {
    (void)c0;
    frames_job *j = arg;
    pk_diar *d = j->d;
    const uint32_t D = d->D, dk = d->dk, T = nc, Tp = up16(T);
    float *mean = d->tws[th].row;
    int8_t *kq = d->tws[th].kq;
    for (uint32_t h = r0 / dk; h < (r0 + nr) / dk; h++) {
        float *k = d->k + (size_t)h * dk;
        memset(mean, 0, dk * sizeof *mean);
        /* each frame turned, then into the sums: one pass where two were,
         * the ten minutes 1.2% faster on a Strix Halo (backend/avx2/CLIMB.md,
         * 2026-11-24) */
        for (uint32_t t = 0; t < T; t++) {
            rotate(d, d->k, h, t, 1);
            for (uint32_t c = 0; c < dk; c++)
                mean[c] += k[(size_t)t * D + c];
        }
        for (uint32_t c = 0; c < dk; c++)
            mean[c] = mean[c] / (float)T;
        int8_t *w = d->k8 + (size_t)h * Tp * dk;
        float *ws = d->ks + (size_t)h * Tp;
        for (uint32_t t0 = 0; t0 < T; t0 += 16, w += (size_t)16 * dk) {
            const uint32_t nt = min32(16, T - t0);
            for (uint32_t t = t0; t < t0 + nt; t++)
                for (uint32_t c = 0; c < dk; c++)
                    k[(size_t)t * D + c] -= mean[c];
            pk_act a = { kq, ws + t0, dk, dk, nt };
            pk_k_quantize(&a, k + (size_t)t0 * D, D);
            if (nt < 16) {
                memset(w, 0, (size_t)16 * dk);
                memset(ws + t0 + nt, 0, (16 - nt) * sizeof *ws);
            }
            for (uint32_t r = 0; r < nt; r++)
                for (uint32_t g = 0; g < dk / PK_QG; g++)
                    memcpy(w + (size_t)g * PK_QR * PK_QG + r * PK_QG, kq + (size_t)r * dk + g * PK_QG, PK_QG);
        }
    }
}

typedef struct { pk_diar *d; uint32_t T, Tp; } att_job;

/* One head over ATT_BLOCK queries: their scores against every key, the
 * int8 product (keys_tile), divided by sqrt(dk) and softmaxed, and the
 * weighted sum of the values, a float one, then quantized for the output
 * projection while it is in this core's cache, where a job of its own
 * after this one made the ten minutes 1.3 to 1.6% slower on the 9950X
 * (backend/avx2/CLIMB.md, 2026-11-24). No positions here: the rotation put
 * them in the queries and keys. */
static void att_item(void *arg, int item, int th) {
    att_job *j = arg;
    pk_diar *d = j->d;
    const uint32_t D = d->D, dk = d->dk, T = j->T, nb = (T + ATT_BLOCK - 1) / ATT_BLOCK;
    const uint32_t h = (uint32_t)item / nb, i0 = ((uint32_t)item % nb) * ATT_BLOCK;
    const uint32_t nq = min32(ATT_BLOCK, T - i0);
    float *sc = d->tws[th].sc;
    const pk_act a = queries(d, h, i0, nq);
    pk_k_gemm_q8(sc, j->Tp, d->k8 + (size_t)h * j->Tp * dk, d->ks + (size_t)h * j->Tp, NULL, j->Tp, &a, 0);
    const float scale = 1.0f / sqrtf((float)dk);
    for (uint32_t i = 0; i < nq; i++)
        pk_k_softmax(sc + (size_t)i * j->Tp, T, scale);
    pk_k_gemm_f32(d->o + (size_t)i0 * D + h * dk, D, d->vp + (size_t)h * (dk / 16) * T * 16, T, dk, T, sc,
                  j->Tp, nq, NULL, 0, 0);
    /* a head's dk inputs are whole blocks of the projection's */
    for (uint32_t i = i0; i < i0 + nq; i++)
        pk_quant_part(&d->act, i, h * dk, dk, d->o + (size_t)i * D + h * dk);
}

typedef struct { float *x; size_t n; } relu_job;

static void relu_item(void *arg, int i, int th) {
    (void)th;
    relu_job *j = arg;
    const size_t a = (size_t)i * 4096, b = a + 4096 < j->n ? a + 4096 : j->n;
    for (size_t k = a; k < b; k++)
        j->x[k] = j->x[k] > 0 ? j->x[k] : 0;
}

static void relu(pk_diar *d, float *x, size_t n) {
    relu_job j = { x, n };
    pk_pool_run(d->pool, relu_item, &j, (int)((n + 4095) / 4096));
}

/* The upsampler's input: each frame with the one before and the one after
 * it, side by side, zeros past the step's ends. Its projection is quantized
 * a frame at a time (a1), and a frame of 192 is six whole blocks, so the
 * 576-wide columns are the three frames' int8 rows laid side by side: the
 * bytes and scales that quantizing the 576 numbers would give. */
static void taps_item(void *arg, int i, int th) {
    (void)th;
    frames_job *j = arg;
    pk_diar *d = j->d;
    const uint32_t P = d->P, nb = P / QB;
    for (uint32_t t = (uint32_t)i * 16; t < min32((uint32_t)i * 16 + 16, j->T); t++)
        for (uint32_t k = 0; k < 3; k++) {
            int8_t *q = d->act.q + (size_t)t * 3 * P + (size_t)k * P;
            float *s = d->act.d + (size_t)t * 3 * nb + (size_t)k * nb;
            const int64_t src = (int64_t)t + k - 1;
            if (src < 0 || src >= (int64_t)j->T) {
                memset(q, 0, P);
                memset(s, 0, nb * sizeof *s);
            } else {
                memcpy(q, d->a1.q + (size_t)src * P, P);
                memcpy(s, d->a1.d + (size_t)src * nb, nb * sizeof *s);
            }
        }
}

/* --------------------------------------------------------------- network --- */

static void layer(pk_diar *d, const pk_tlayer *L, uint32_t T) {
    const uint32_t D = d->D, F = d->F, Tp = up16(T);
    PROF(PK_P_QUANT, normq(d, d->x, T, L->att_nw, L->att_nb));
    /* one job: K a whole head an item, the largest, first; then Q and V */
    frames_job fj = { d, T };
    pk_gemm_job kj, qj;
    pk_panel_job vj;
    const pk_part qkv[3] = {
        pk_gemm_part(&kj, d->pool, &d->packed, d->k, D, &L->k, NULL, &d->act, 0, d->dk, 1, keys_tile, &fj),
        pk_gemm_part(&qj, d->pool, &d->packed, d->q, D, &L->q, NULL, &d->act, 0, d->dk, 0, queries_tile, &fj),
        pk_panels_part(&vj, d->pool, &d->packed, d->vp, (size_t)T * 16, &L->v, &d->act),
    };
    PROF(PK_P_QKV, pk_parts_on(d->pool, qkv, 3));
    att_job aj = { d, T, Tp };
    PROF(PK_P_ATT, pk_pool_run(d->pool, att_item, &aj, (int)(d->H * ((T + ATT_BLOCK - 1) / ATT_BLOCK))));
    PROF(PK_P_ATTO, pk_gemm_on(d->pool, &d->packed, d->x, D, &L->o, L->o_b, &d->act, 1, NULL, NULL));

    PROF(PK_P_QUANT, normq(d, d->x, T, L->ff_nw, L->ff_nb));
    d->hid.n = F;
    d->hid.qb = QB;
    d->hid.T = T;
    PROF(PK_P_FF, pk_gemm_on(d->pool, &d->packed, d->u, F, &L->up, L->up_b, &d->act, 0, geluq_tile, d));
    PROF(PK_P_FF, pk_gemm_on(d->pool, &d->packed, d->x, D, &L->down, L->down_b, &d->hid, 1, NULL, NULL));
}

/* The final layer norm's T frames, quantized in d->act, to each 10 ms
 * frame's speaker probabilities, d->prob[U T][S]: the projection, the
 * upsampler and the head */
static void head(pk_diar *d, uint32_t T) {
    const pk_diarw *w = d->w;
    const uint32_t P = d->P, U = d->U;
    pk_gemm_on(d->pool, &d->packed, d->pj, P, &w->proj, w->proj_b, &d->act, 0, NULL, NULL);

    pk_quantize_on(d->pool, &d->a1, d->pj, P, T, P, QB);
    d->act.n = 3 * P;
    d->act.qb = QB;
    d->act.T = T;
    frames_job fj = { d, T };
    pk_pool_run(d->pool, taps_item, &fj, (int)((T + 15) / 16));
    pk_gemm_on(d->pool, &d->packed, d->ups, (size_t)U * P, &w->up, w->up_b, &d->act, 0, NULL, NULL);

    /* the head, on U T frames of P: row t U + j of ups is 10 ms frame j of
     * 80 ms frame t */
    relu(d, d->ups, (size_t)U * T * P);
    pk_quantize_on(d->pool, &d->act, d->ups, P, U * T, P, QB);
    pk_gemm_on(d->pool, &d->packed, d->hh, P, &w->head_hidden, w->head_hidden_b, &d->act, 0, NULL, NULL);
    relu(d, d->hh, (size_t)U * T * P);
    pk_quantize_on(d->pool, &d->act, d->hh, P, U * T, P, QB);
    pk_gemm_on(d->pool, &d->packed, d->logit, d->S16, &w->head_out, w->head_out_b, &d->act, 0, NULL, NULL);
    for (size_t r = 0; r < (size_t)U * T; r++)
        for (uint32_t s = 0; s < d->S; s++)
            d->prob[r * d->S + s] = pk_sigmoidf(d->logit[r * d->S16 + s]);
}

/* The median of t[0..n), n > 0, which it sorts */
static double median(double *t, uint32_t n) {
    for (uint32_t i = 1; i < n; i++)
        for (uint32_t j = i; j > 0 && t[j - 1] > t[j]; j--) {
            double x = t[j];
            t[j] = t[j - 1];
            t[j - 1] = x;
        }
    return (t[(n - 1) / 2] + t[n / 2]) / 2;
}

/* The narrow side's best layer so far over every core's median layer of
 * the turn before: what its first turn's two ways out go by (layers). The
 * best, because one layer at speed is enough to say what the side can do,
 * and its first are slow while Linux moves its threads. The GB10's ten
 * X925s, the side that wins there, against its twenty cores: 0.94 to 1.45
 * at four layers in 60 races, and 0.68 to 0.84 at their turn's end in 50
 * (backend/neon-dp/CLIMB.md, 2026-11-24). */
static double behind(pk_diar *d) {
    double best = d->took[1][0];
    for (uint32_t i = 1; i < d->ntook[1]; i++)
        best = d->took[1][i] < best ? d->took[1][i] : best;
    return best / median(d->took[0], d->ntook[0]);
}

/* Every core, or all but the slowest kind? The encoder's question
 * (encoder.c, layers), and its rule but for the narrow side, the length of
 * a turn and what wins: the first TUNE_STEPS full steps after the
 * diarizer's first run their layers on each by turns, a step a turn:
 * every core, the narrow side twice, every core. The diarizer keeps the
 * narrow side if it wins twice, its first turn by the ways out below and
 * its second by its layers' median under every core's of the turn after
 * it, less a TUNE_BY-th; else every core. A full step is tmax frames,
 * every one of them the same shapes; the first step is the first pass
 * over the weights' pages. A recording too short for the turns leaves the
 * rest to the next.
 *
 * A step is one stream, each pass waiting for its slowest item, and the
 * slow kind's are the last in: the ten minutes took an M5 Ultra's twelve
 * fast cores 1.26 s and its 36 cores 1.89, a GB10's ten X925s 1.88 s and
 * its twenty 2.50, while an M4 Pro's twelve and a base M4's ten were their
 * fastest. The encoder's turns of two layers kept the GB10's ten in 8
 * races of 14 here: when ten of twenty threads go to sleep, Linux takes
 * some ten layers, 40 ms, to move the other ten onto the X925s, and a turn
 * of two never saw them there; a step's 31 layers do, and their median
 * leaves the move out. Turns of a step kept the ten in 12 runs of 12, the
 * M5 Ultra's twelve and each M4's every core in 6 of 6
 * (backend/neon-dp/CLIMB.md, 2026-11-23 and 24).
 *
 * The narrow side is every kind's cores but the slowest's
 * (pk_os_cores_but_slowest): of two kinds the fast one, and of a phone's
 * three its prime and big cores, a Galaxy S24's six of eight, where the
 * ten minutes took 7.55 to 7.60 s on six threads and 8.76 to 8.78 on
 * eight in three cooled rounds, and the race kept the six in 3 of 3.
 *
 * The order and the TUNE_BY-th are for clocks that move while the turns
 * run. A Snapdragon X Elite laptop under Windows, twelve cores alike of
 * which Windows calls eight the faster, kept the eight in one process of
 * two when the turns were every core, narrow, every core, narrow and a
 * side's two were one median; eight are 40% slower than twelve there, and
 * a process's first run is 1.0 to 1.6 s over its later ones at any count,
 * the clocks still rising. Every turn of the narrow side was a step later
 * than every core's. With its two between every core's, clocks that rise
 * help it in its first and hinder it in its second, clocks that fall the
 * other way about, and it has to win both: the laptop kept its twelve in
 * 7 processes of 7 so. The pool stays narrow between the two, so the
 * second starts with its threads where the first put them and its median
 * is of layers at speed: a GB10's ten took 0.69 to 0.87 of its twenty's
 * in 60 races, where the first turn's median took 0.73 to 1.07; an M4
 * Pro's eight 1.02 to 1.11 of its twelve's in 13. A sixteenth is between
 * them, and a side kept wrongly costs more than a win of under a
 * sixteenth missed.
 *
 * A turn is a whole step on its side's threads, and where the narrow side
 * loses, its turns are the race's cost, once a diarizer and in no bench's
 * best of five. So a side that cannot win is not run to the end:
 *
 * - A lone core is not raced. Held to one X925 and five A725s, a GB10's
 *   three minutes took 4.96 s with two steps on the one, 1.65 s without.
 * - TUNE_OUT layers into its first turn, a side whose best layer took over
 *   TUNE_FAR times every core's median leaves the step's other layers and
 *   the recording to every core. Twice is clear of the side that wins,
 *   1.45 at most at four layers (behind).
 * - At the end of that turn, a side with not one layer under every core's
 *   median has lost too; the side that wins had 0.87 at most. Two X925s
 *   are 1.9 times slower than they and ten A725s together, under twice:
 *   the three minutes took 1.38 s with both their turns, 1.24 s with the
 *   one, 1.09 s with no race.
 *
 * What is left is the turns of the side that loses: 0.03 s of a base M4's
 * recording, one turn of its four of ten, 1.3 times slower, and 0.08 to
 * 0.09 s of an M5 Ultra's, every core's two where its twelve win.
 * pk_diar_settled is for a program that would not pay it twice (CLIMB.md,
 * 2026-11-24). */
static void layers(pk_diar *d, uint32_t T) {
    const pk_diarw *w = d->w;
    const uint32_t L = d->m->n_layers;
    if (!d->tune || !d->ran || T < d->tmax) {
        for (uint32_t i = 0; i < L; i++)
            layer(d, &w->layers[i], T);
        d->ran = 1;
        return;
    }
    const int side = d->tune > 1 && d->tune < TUNE_STEPS;        /* every core, narrow, narrow, every core */
    pk_pool_set_active(d->pool, side ? d->fast : d->nth);
    for (uint32_t i = 0; i < L; i++) {
        double t0 = pk_os_now();
        layer(d, &w->layers[i], T);
        if (d->tune && i < TUNE_LAYERS)
            d->took[side][d->ntook[side]++] = pk_os_now() - t0;
        /* the narrow side's first turn, TUNE_OUT layers in and at its end */
        if (d->tune == TUNE_STEPS - 1
            && ((i + 1 == TUNE_OUT && behind(d) > TUNE_FAR) || (i + 1 == L && behind(d) >= 1))) {
            d->tune = 0;                 /* the way out: every core from here on */
            d->wide = d->nth;
            pk_pool_set_active(d->pool, d->wide);
        }
    }
    if (d->tune && --d->tune == 0) {     /* each side's second turn, the later half of its times */
        const uint32_t h = d->ntook[0] / 2;
        const double narrow = median(d->took[1] + h, d->ntook[1] - h);
        const double all = median(d->took[0] + h, d->ntook[0] - h);
        d->wide = narrow * TUNE_BY < all * (TUNE_BY - 1) ? d->fast : d->nth;
    }
    /* narrow still between the narrow side's two turns: its threads stay where the first put them */
    pk_pool_set_active(d->pool, d->tune == TUNE_STEPS - 2 ? d->fast : d->wide);
}

static int diar_ensure_gpu(pk_diar *d) {
    if (!d || d->gpu_mode == PK_GPU_MODE_OFF)
        return 0;
    if (!d->gpu_tried) {
        d->gpu_tried = 1;
        d->gpu = pk_gpu_diar_open(d->m, d->gpu_mode, &d->gpu_info);
    }
    return d->gpu != NULL;
}

static void diar_drop_gpu(pk_diar *d, const char *reason) {
    if (!d) return;
    if (d->gpu) {
        pk_gpu_diar_info(d->gpu, &d->gpu_info);
        pk_gpu_diar_free(d->gpu);
        d->gpu = NULL;
    }
    d->gpu_tried = 1;
    d->gpu_info.status = PK_GPU_REJECTED;
    snprintf(d->gpu_info.reason, sizeof d->gpu_info.reason, "%s",
             reason ? reason : "GPU diarizer failed");
}

/* The step's T stacked frames in d->in to each 10 ms frame's speaker
 * probabilities, d->prob[U T][S] */
static void forward(pk_diar *d, uint32_t T) {
    float *gpu_p = NULL;
    if (diar_ensure_gpu(d)) {
        if (pk_gpu_diar_step(d->gpu, d->in, T, d->prob) == 0) {
            if (!pk_env_on("PIQUITO_GPU_CHECK"))
                return;
            const size_t n = (size_t)d->U * T * d->S;
            if ((gpu_p = malloc(n * sizeof *gpu_p)))
                memcpy(gpu_p, d->prob, n * sizeof *gpu_p);
        } else {
            diar_drop_gpu(d, "GPU diarizer step failed");
        }
    }
    const pk_diarw *w = d->w;
    PROF(PK_P_NORM, norm(d, d->x, d->in, T, w->embed_nw, w->embed_nb));
    layers(d, T);
    PROF(PK_P_QUANT, normq(d, d->x, T, w->final_nw, w->final_nb));
    PROF(PK_P_HEAD, head(d, T));
    if (gpu_p) {
        const size_t n = (size_t)d->U * T * d->S;
        double mae = 0.0, maxd = 0.0;
        size_t flips = 0, bad = 0;
        for (size_t i = 0; i < n; i++) {
            const double u = gpu_p[i], v = d->prob[i];
            if (!isfinite(u)) bad++;
            const double diff = fabs(u - v);
            mae += diff;
            if (diff > maxd) maxd = diff;
            if ((u > 0.5) != (v > 0.5)) flips++;
        }
        fprintf(stderr, "vk diar check: T=%u (%zu probs), MAE %.5f, max |diff| %.4f, flips %zu/%zu (%.2f%%), %zu not finite\n",
                T, n, mae / (double)n, maxd, flips, n, 100.0 * (double)flips / (double)n, bad);
        memcpy(d->prob, gpu_p, n * sizeof *gpu_p);
        free(gpu_p);
    }
}

/* -------------------------------------------------------------- the cut --- */

/* idx[0..n) sorted by v[idx] from the largest down, equals in the order
 * they came (a merge sort, stable): numpy's argsort(-v, kind="stable"),
 * the reference's, which puts a tie's lower index first */
static void sort_desc(uint32_t *idx, uint32_t *tmp, uint32_t n, const float *v) {
    for (uint32_t w = 1; w < n; w *= 2) {
        for (uint32_t lo = 0; lo < n; lo += 2 * w) {
            const uint32_t mid = min32(lo + w, n), hi = min32(lo + 2 * w, n);
            uint32_t a = lo, b = mid, k = lo;
            while (a < mid && b < hi)
                tmp[k++] = v[idx[b]] > v[idx[a]] ? idx[b++] : idx[a++];
            while (a < mid) tmp[k++] = idx[a++];
            while (b < hi) tmp[k++] = idx[b++];
        }
        memcpy(idx, tmp, n * sizeof *idx);
    }
}

/* Raise each speaker's k highest scores by -scale log 0.5: sc is [n][S] */
static void boost(pk_diar *d, float *sc, uint32_t n, uint32_t k, double scale) {
    const uint32_t S = d->S;
    const float by = (float)(scale * LN_HALF);
    float *col = d->flat;
    for (uint32_t s = 0; s < S; s++) {
        for (uint32_t t = 0; t < n; t++) {
            col[t] = sc[(size_t)t * S + s];
            d->ord[t] = t;
        }
        sort_desc(d->ord, d->tmp, n, col);
        for (uint32_t i = 0; i < k && i < n; i++)
            sc[(size_t)d->ord[i] * S + s] -= by;
    }
}

/* The cache cut back to cache_len frames (SortformerModules.
 * _compress_spkcache). A frame's score for a speaker is how much likelier
 * it is that speaker alone than not,
 *
 *   log max(p, thr) - log max(1 - p, thr) + sum over speakers of log max(1 - p, thr) - log 0.5
 *
 * thr the file's score_threshold; a frame that is not the speaker's speech
 * (p <= 0.5) never qualifies, nor, once a speaker has enough frames of its
 * own, one it shares (score <= 0). The newest frames, those past cache_len,
 * get boost_latest; each speaker's best few a lot more (strong_boost, so
 * that every speaker keeps frames), its next best some (weak_boost, so that
 * none takes over). Then the cache_len best of every speaker's scores
 * together, each speaker's run followed by its silence frames, which always
 * qualify: kept in order of speaker, then frame. A pick of a frame that did
 * not qualify takes a silence frame, at the end. */
static void cut(pk_diar *d) {
    const pk_diarw *w = d->w;
    const uint32_t S = d->S, n = d->nc, L = w->cache_len, ns = w->sil_frames, nn = n + ns;
    const uint32_t per = L / S - ns;
    const float thr = w->score_threshold;
    float *sc = d->sc;
    for (uint32_t t = 0; t < n; t++) {
        const float *p = d->cache_p + (size_t)t * S;
        float lp[PK_MAX_SPK], l1p[PK_MAX_SPK], sum = 0;
        for (uint32_t s = 0; s < S; s++) {
            lp[s] = pk_logf(fmaxf(p[s], thr));
            l1p[s] = pk_logf(fmaxf(1.0f - p[s], thr));
            sum += l1p[s];
        }
        for (uint32_t s = 0; s < S; s++)
            sc[(size_t)t * S + s] = p[s] > 0.5f ? lp[s] - l1p[s] + sum - (float)LN_HALF : -INFINITY;
    }
    const uint32_t enough = (uint32_t)floor((double)per * w->min_pos_scores);
    for (uint32_t s = 0; s < S; s++) {
        uint32_t pos = 0;
        for (uint32_t t = 0; t < n; t++)
            pos += sc[(size_t)t * S + s] > 0;
        if (pos >= enough)
            for (uint32_t t = 0; t < n; t++) {
                float *v = &sc[(size_t)t * S + s];
                if (!(*v > 0) && d->cache_p[(size_t)t * S + s] > 0.5f)
                    *v = -INFINITY;
            }
    }
    if (w->boost_latest > 0)
        for (uint32_t t = L; t < n; t++)
            for (uint32_t s = 0; s < S; s++)
                sc[(size_t)t * S + s] += w->boost_latest;
    boost(d, sc, n, (uint32_t)floor((double)per * w->strong_boost), 2);
    boost(d, sc, n, (uint32_t)floor((double)per * w->weak_boost), 1);

    /* every speaker's scores, speaker by speaker, its silence frames after */
    float *flat = d->flat;
    for (uint32_t s = 0; s < S; s++)
        for (uint32_t t = 0; t < nn; t++)
            flat[(size_t)s * nn + t] = t < n ? sc[(size_t)t * S + s] : INFINITY;
    const uint32_t all = S * nn;
    for (uint32_t i = 0; i < all; i++)
        d->ord[i] = i;
    sort_desc(d->ord, d->tmp, all, flat);
    /* the picks that qualify, in order of speaker then frame */
    uint32_t kept = 0;
    for (uint32_t i = 0; i < L; i++)
        if (flat[d->ord[i]] != -INFINITY)
            d->tmp[kept++] = d->ord[i];
    for (uint32_t i = 1; i < kept; i++)
        for (uint32_t j = i; j > 0 && d->tmp[j - 1] > d->tmp[j]; j--) {
            const uint32_t x = d->tmp[j];
            d->tmp[j] = d->tmp[j - 1];
            d->tmp[j - 1] = x;
        }
    for (uint32_t r = 0; r < L; r++) {
        const uint32_t t = r < kept ? d->tmp[r] % nn : n;
        float *e = d->cut_e + (size_t)r * d->D, *p = d->cut_p + (size_t)r * S;
        if (t < n) {
            memcpy(e, d->cache + (size_t)t * d->D, d->D * sizeof *e);
            memcpy(p, d->cache_p + (size_t)t * S, S * sizeof *p);
        } else {
            memcpy(e, w->sil, d->D * sizeof *e);
            memset(p, 0, S * sizeof *p);
        }
    }
    memcpy(d->cache, d->cut_e, (size_t)L * d->D * sizeof *d->cache);
    memcpy(d->cache_p, d->cut_p, (size_t)L * S * sizeof *d->cache_p);
    d->nc = L;
}

/* After a step of nc cache frames, nf FIFO frames and the chunk's ne, its
 * n own frames from lc on (SortformerModules.streaming_update): they join
 * the FIFO, and when it overflows, its oldest update_period or more join
 * the cache, which is cut when it outgrows cache_len. The FIFO's and the
 * popped frames' probabilities are this step's. */
static void update(pk_diar *d, uint32_t nc, uint32_t nf, uint32_t lc, uint32_t n) {
    const pk_diarw *w = d->w;
    const uint32_t D = d->D, S = d->S, total = nf + n;
    const float *chunk = d->in + (size_t)(nc + nf + lc) * D;
    const float *chunk_p = d->p80 + (size_t)(nc + nf + lc) * S, *fifo_p = d->p80 + (size_t)nc * S;
    if (total <= w->fifo_len) {
        memcpy(d->fifo + (size_t)nf * D, chunk, (size_t)n * D * sizeof *d->fifo);
        d->nf = total;
        return;
    }
    uint32_t k = w->update_period > n + nf - w->fifo_len ? w->update_period : n + nf - w->fifo_len;
    k = min32(k, total);
    /* the popped frames: the FIFO's first, then the chunk's */
    const int keep_p = d->has_p || d->nc + k > w->cache_len;
    if (keep_p && !d->has_p) {
        /* the first cut scores the cache as this step heard it */
        memcpy(d->cache_p, d->p80, (size_t)nc * S * sizeof *d->cache_p);
        d->has_p = 1;
    }
    for (uint32_t i = 0; i < k; i++) {
        const float *e = i < nf ? d->fifo + (size_t)i * D : chunk + (size_t)(i - nf) * D;
        const float *p = i < nf ? fifo_p + (size_t)i * S : chunk_p + (size_t)(i - nf) * S;
        memcpy(d->cache + (size_t)(d->nc + i) * D, e, D * sizeof *d->cache);
        if (keep_p)
            memcpy(d->cache_p + (size_t)(d->nc + i) * S, p, S * sizeof *d->cache_p);
    }
    d->nc += k;
    /* what is left of the FIFO and the chunk, to the FIFO's front */
    if (k < nf) {
        memmove(d->fifo, d->fifo + (size_t)k * D, (size_t)(nf - k) * D * sizeof *d->fifo);
        memcpy(d->fifo + (size_t)(nf - k) * D, chunk, (size_t)n * D * sizeof *d->fifo);
    } else
        memcpy(d->fifo, chunk + (size_t)(k - nf) * D, (size_t)(total - k) * D * sizeof *d->fifo);
    d->nf = total - k;
    if (d->nc > w->cache_len)
        cut(d);
}

/* ------------------------------------------------------------ the chunks --- */

/* Sample s of the recording, 0 past its ends or not finite */
static float sample(const pk_diar *d, int64_t s) {
    if (s < 0 || s >= d->got || s < d->buf_at)
        return 0.0f;
    const float v = d->buf[s - d->buf_at];
    return isfinite(v) ? v : 0.0f;
}

typedef struct { pk_diar *d; uint32_t T; } mel_job;

static void mel_item(void *arg, int i, int th) {
    mel_job *j = arg;
    pk_diar *d = j->d;
    const pk_model *m = d->m;
    const size_t t0 = (size_t)i * PK_MEL_BLOCK, nt = j->T - t0 < PK_MEL_BLOCK ? j->T - t0 : PK_MEL_BLOCK;
    const float **win = d->tws[th].win;
    for (size_t t = 0; t < nt; t++)
        win[t] = d->y + (t0 + t) * m->hop;
    pk_mel_block(m, win, nt, d->feat + t0 * m->n_mels, d->tws[th].mel);
}

/* Feature frames [f0, f0 + T) of the recording into d->feat, and zeros to
 * a whole stack of frames after them: frame t is the n_fft samples centred
 * on sample t hop, preemphasized (y[s] = x[s] - 0.97 x[s - 1], y[0] = x[0]),
 * zeros outside the recording, as core/mel.c makes a recording's */
static void features(pk_diar *d, int64_t f0, uint32_t T) {
    const pk_model *m = d->m;
    const int64_t s0 = f0 * m->hop - m->n_fft / 2;
    const size_t len = (size_t)(T - 1) * m->hop + m->n_fft;
    for (size_t i = 0; i < len; i++) {
        const int64_t s = s0 + (int64_t)i;
        if (s < 0 || s >= d->got)
            d->y[i] = 0.0f;
        else
            d->y[i] = s ? sample(d, s) - m->preemph * sample(d, s - 1) : sample(d, 0);
    }
    mel_job j = { d, T };
    pk_pool_run(d->pool, mel_item, &j, (int)((T + PK_MEL_BLOCK - 1) / PK_MEL_BLOCK));
    const uint32_t T8 = (T + d->f - 1) / d->f * d->f;
    memset(d->feat + (size_t)T * m->n_mels, 0, (size_t)(T8 - T) * m->n_mels * sizeof *d->feat);
}

/* The chunk of feature frames [stt, end), heard with `left` frames before
 * it and `right` after (multiples of the stacking but the recording's
 * last): its rows to fn, rows_total the recording's rows when its end is
 * known (-1 before). 1 when fn stopped the run. */
static int chunk(pk_diar *d, int64_t stt, int64_t end, int64_t left, int64_t right, int64_t rows_total,
                 pk_diar_fn fn, void *arg) {
    const pk_model *m = d->m;
    const uint32_t f = d->f, D = d->D, S = d->S, U = d->U, M = m->n_mels;
    const uint32_t nfeat = (uint32_t)(left + (end - stt) + right), ne = (nfeat + f - 1) / f;
    const uint32_t lc = (uint32_t)(left / f), rc = (uint32_t)((right + f - 1) / f), n = ne - lc - rc;
    const uint32_t nc = d->nc, nf = d->nf, T = nc + nf + ne;
    PROF(PK_P_MEL, features(d, stt - left, nfeat));
    memcpy(d->in, d->cache, (size_t)nc * D * sizeof *d->in);
    memcpy(d->in + (size_t)nc * D, d->fifo, (size_t)nf * D * sizeof *d->in);
    float *in = d->in + (size_t)(nc + nf) * D;
    PROF(PK_P_SUB, pk_quantize_on(d->pool, &d->act, d->feat, (size_t)f * M, ne, f * M, QB));
    PROF(PK_P_SUB, pk_gemm_on(d->pool, &d->packed, in, D, &d->w->stack_w, NULL, &d->act, 0, NULL, NULL));
    forward(d, T);
    /* each 80 ms frame's probabilities, the mean of its U, which the cache
     * scores (SortformerModules.downsample_preds) */
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t s = 0; s < S; s++) {
            float sum = 0;
            for (uint32_t k = 0; k < U; k++)
                sum += d->prob[((size_t)t * U + k) * S + s];
            d->p80[(size_t)t * S + s] = sum / (float)U;
        }
    const int64_t r0 = stt * U / f;
    int64_t rows = (int64_t)n * U;
    if (rows_total >= 0 && rows > rows_total - r0)
        rows = rows_total - r0;
    PROF(PK_P_CACHE, update(d, nc, nf, lc, n));
    if (rows > 0 && fn(arg, r0, (size_t)rows, d->prob + (size_t)(nc + nf + lc) * U * S))
        return 1;
    return 0;
}

/* Every chunk the samples so far allow, or with final every chunk left:
 * 0, or 1 when fn stopped the run. A chunk runs once the samples its right
 * context needs are in, so that where the recording ends cannot change it:
 * its frames to the end of that context, each frame's window centred on
 * it. */
static int drain(pk_diar *d, int final, pk_diar_fn fn, void *arg) {
    const pk_model *m = d->m;
    const pk_diarw *w = d->w;
    const int64_t f = d->f, hop = m->hop, half = m->n_fft / 2;
    const int64_t CL = (int64_t)w->chunk_len * f, LC = (int64_t)w->chunk_left * f, RC = (int64_t)w->chunk_right * f;
    for (;;) {
        int64_t T0, rows_total = -1;
        if (final) {
            T0 = d->got / hop;
            rows_total = (T0 * d->U + f - 1) / f;
        } else {
            const int64_t last = d->stt + CL + RC;          /* frames the chunk reads, to here */
            const int64_t need = (last - 1) * hop + half > last * hop ? (last - 1) * hop + half : last * hop;
            if (d->got < need)
                return 0;
            T0 = last;
        }
        if (d->stt >= T0)
            return 0;
        const int64_t stt = d->stt, end = stt + CL < T0 ? stt + CL : T0;
        const int64_t left = LC < stt ? LC : stt, right = RC < T0 - end ? RC : T0 - end;
        const int rc = chunk(d, stt, end, left, right, rows_total, fn, arg);
        d->stt = end;
        /* the samples the next chunk reads start one before its first frame's window */
        int64_t keep = (end - LC) * hop - half - 1;
        if (keep > d->buf_at) {
            const int64_t drop = keep - d->buf_at < (int64_t)d->buf_n ? keep - d->buf_at : (int64_t)d->buf_n;
            memmove(d->buf, d->buf + drop, (d->buf_n - (size_t)drop) * sizeof *d->buf);
            d->buf_n -= (size_t)drop;
            d->buf_at += drop;
        }
        if (rc)
            return rc;
    }
}

/* ---------------------------------------------------------------- public --- */

int pk_model_speakers(const pk_model *m) { return m && m->diar ? (int)m->dw.n_spk : 0; }

void pk_diar_free(pk_diar *d) {
    if (!d)
        return;
    pk_pool_free(d->pool);
    pk_gpu_diar_free(d->gpu);
    free(d->tws);
    free(d->mem);
    free(d);
}

/* The arrays, each 64-byte aligned (the STFT's scratch must be: backend/
 * kernels.h, PK_K_STFT_SCRATCH), carved from one block as core/asr.c
 * carves a transcriber's: a first pass counts from 0, a second assigns
 * them from the block's aligned start, the same offsets. The sizes are
 * counted in 64 bits, so that a model too big for a 32-bit system's memory
 * is refused rather than wrapping. */
#define CARVE(dst, n, sz) do {                                         \
        uint64_t at_ = (p + 63) & ~(uint64_t)63;                       \
        p = at_ + (uint64_t)(n) * (sz);                                \
        if (pass) (dst) = (void *)(uintptr_t)at_;                      \
    } while (0)

pk_diar *pk_diar_new(const pk_model *m, int threads) {
    if (!m || !m->diar)
        return NULL;
    pk_diar *d = calloc(1, sizeof *d);
    if (!d)
        return NULL;
    const pk_diarw *w = &m->dw;
    d->m = m;
    d->w = w;
    d->S = w->n_spk;
    d->S16 = (w->n_spk + 15) & ~15u;
    d->D = m->d_model;
    d->F = m->ff_dim;
    d->H = m->n_heads;
    d->dk = m->d_model / m->n_heads;
    d->P = w->proj_dim;
    d->U = w->upsample;
    d->f = w->stack;
    d->emax = w->chunk_left + w->chunk_len + w->chunk_right;
    d->tmax = w->cache_len + w->fifo_len + d->emax;
    d->cmax = w->cache_len + w->fifo_len + w->chunk_len;
    d->pool = pk_pool_new(threads > 0 ? threads : pk_os_cores());
    if (!d->pool) {
        free(d);
        return NULL;
    }
    d->nth = pk_pool_threads(d->pool);
    d->wide = d->nth;
    d->fast = threads > 0 ? d->nth : pk_os_cores_but_slowest();
    d->tune = d->fast > 1 && d->fast < d->nth ? TUNE_STEPS : 0;     /* a lone core is not raced (layers) */
    d->gpu_mode = PK_GPU_MODE_AUTO;
    d->tws = calloc((size_t)d->nth, sizeof *d->tws);
    if (!d->tws) {
        pk_diar_free(d);
        return NULL;
    }
    const uint64_t D = d->D, F = d->F, T = d->tmax, Tp = up16(d->tmax), P = d->P, U = d->U, S = d->S;
    const uint64_t M = m->n_mels, E8 = (uint64_t)d->emax * d->f, C = d->cmax, NN = C + w->sil_frames;
    uint64_t wide = E8 * M;                           /* a product's int8 input, the widest */
    if (T * D > wide) wide = T * D;
    if (T * 3 * P > wide) wide = T * 3 * P;
    if (U * T * P > wide) wide = U * T * P;
    const uint64_t cap = (E8 + 2) * m->hop + m->n_fft + 1 + 65536;
    /* the largest of d->act and d->hid in sixteens of columns, where the
     * backend packs a product's (passes.h) */
    uint64_t packed = 0;
    if (pk_k_packs()) {
        const uint64_t in[][2] = { { T, F }, { T, D }, { T, 3 * P }, { U * T, P }, { d->emax, d->f * M } };
        for (size_t i = 0; i < sizeof in / sizeof in[0]; i++)
            if (PK_PACKED_CAP(in[i][0], in[i][1]) > packed)
                packed = PK_PACKED_CAP(in[i][0], in[i][1]);
    }
    for (int pass = 0; pass < 2; pass++) {
        uint64_t p = pass ? ((uintptr_t)d->mem + 63) & ~(uintptr_t)63 : 0;
        CARVE(d->buf, cap, sizeof(float));
        CARVE(d->y, (E8 + 1) * m->hop + m->n_fft, sizeof(float));
        CARVE(d->feat, (E8 + d->f) * M, sizeof(float));
        CARVE(d->in, T * D, sizeof(float));
        CARVE(d->x, T * D, sizeof(float));
        CARVE(d->q, T * D, sizeof(float));
        CARVE(d->k, T * D, sizeof(float));
        CARVE(d->o, T * D, sizeof(float));
        CARVE(d->u, T * F, sizeof(float));
        CARVE(d->q8, T * D, 1);
        CARVE(d->qd, T * D / QB, sizeof(float));
        CARVE(d->k8, Tp * D, 1);
        CARVE(d->ks, Tp * d->H, sizeof(float));
        CARVE(d->vp, T * D, sizeof(float));
        CARVE(d->cosr, T * (d->dk / 2), sizeof(float));
        CARVE(d->sinr, T * (d->dk / 2), sizeof(float));
        CARVE(d->pj, T * P, sizeof(float));
        CARVE(d->ups, U * T * P, sizeof(float));
        CARVE(d->hh, U * T * P, sizeof(float));
        CARVE(d->logit, U * T * d->S16, sizeof(float));
        CARVE(d->prob, U * T * S, sizeof(float));
        CARVE(d->p80, T * S, sizeof(float));
        CARVE(d->act.q, wide, 1);
        CARVE(d->act.d, wide / QB, sizeof(float));
        CARVE(d->hid.q, T * F, 1);
        CARVE(d->hid.d, T * F / QB, sizeof(float));
        CARVE(d->a1.q, T * P, 1);
        CARVE(d->a1.d, T * P / QB, sizeof(float));
        CARVE(d->packed.x, packed, 1);
        CARVE(d->packed.d, packed / 32, sizeof(float));
        CARVE(d->packed.st, packed / 512, 1);
        CARVE(d->cache, C * D, sizeof(float));
        CARVE(d->cache_p, C * S, sizeof(float));
        CARVE(d->fifo, ((size_t)w->fifo_len + w->chunk_len) * D, sizeof(float));
        CARVE(d->sc, C * S, sizeof(float));
        CARVE(d->flat, NN * S, sizeof(float));
        CARVE(d->ord, NN * S, sizeof(uint32_t));
        CARVE(d->tmp, NN * S, sizeof(uint32_t));
        CARVE(d->cut_e, (size_t)w->cache_len * D, sizeof(float));
        CARVE(d->cut_p, (size_t)w->cache_len * S, sizeof(float));
        for (int i = 0; i < d->nth; i++) {
            diar_ws *ws = &d->tws[i];
            CARVE(ws->sc, (size_t)ATT_BLOCK * Tp, sizeof(float));
            CARVE(ws->row, D > 256 ? D : 256, sizeof(float));   /* a frame, or a product's slice */
            CARVE(ws->kq, (size_t)16 * d->dk, 1);
            CARVE(ws->mel, pk_mel_thread_scratch(m), sizeof(float));
            CARVE(ws->win, PK_MEL_BLOCK, sizeof(float *));
        }
        if (!pass && (p > SIZE_MAX - 64 || !(d->mem = malloc((size_t)p + 64)))) {
            pk_diar_free(d);
            return NULL;
        }
    }
    d->buf_cap = (size_t)cap;
    d->packed.cap = (size_t)packed;
    /* the rotary positions' sines and cosines, position t of a step times
     * each frequency, the product a float32 multiply as NeMo forms it */
    const uint32_t h2 = d->dk / 2;
    for (uint32_t t = 0; t < d->tmax; t++)
        for (uint32_t i = 0; i < h2; i++)
            pk_sincosf((float)t * w->rope_freq[i], &d->sinr[(size_t)t * h2 + i], &d->cosr[(size_t)t * h2 + i]);
    return d;
}

int pk_diar_threads(const pk_diar *d) { return d->wide; }
int pk_diar_settled(const pk_diar *d) { return d->tune == 0 || d->gpu != NULL; }

int pk_diar_set_gpu(pk_diar *d, int mode) {
    if (!d || mode < 0 || mode > 2) return -1;
    if (d->gpu_mode != mode) {
        pk_gpu_diar_free(d->gpu);
        d->gpu = NULL;
        d->gpu_tried = 0;
        memset(&d->gpu_info, 0, sizeof d->gpu_info);
        d->gpu_mode = mode;
    }
    return 0;
}

int pk_diar_gpu(const pk_diar *d, pk_gpu_info *out) {
    if (!d) {
        if (out) pk_gpu_probe(out);
        return 0;
    }
    if (d->gpu_mode == PK_GPU_MODE_OFF) {
        if (out) {
            memset(out, 0, sizeof *out);
            out->status = PK_GPU_OFF;
            snprintf(out->reason, sizeof out->reason, "off: the caller's mode");
        }
        return 0;
    }
    if (d->gpu)
        return pk_gpu_diar_info(d->gpu, out);
    if (d->gpu_tried) {
        if (out) *out = d->gpu_info;
        return 0;
    }
    if (out)
        pk_gpu_probe(out);
    return 0;
}

int pk_diar_gpu_open(pk_diar *d, pk_gpu_info *out) {
    if (d)
        diar_ensure_gpu(d);
    return pk_diar_gpu(d, out);
}

void pk_diar_reset(pk_diar *d) {
    d->got = 0;
    d->stt = 0;
    d->buf_at = 0;
    d->buf_n = 0;
    d->nc = 0;
    d->nf = 0;
    d->has_p = 0;
}

/* What a diarizer carries from one chunk to the next: the model it is of,
 * where the next chunk starts, and the speaker cache and the FIFO as the
 * chunks before left them. The samples are not in it: pk_diar_load says
 * which one it reads from next. */
typedef struct {
    char     id[64];            /* the model's (pk_model_caps' id), no NUL: another's state is refused by it */
    int64_t  stt;
    uint32_t nc, nf;
    int32_t  has_p;
} diar_state;

size_t pk_diar_state_size(const pk_diar *d) {
    return sizeof(diar_state)
         + ((size_t)d->cmax * (d->D + d->S) + ((size_t)d->w->fifo_len + d->w->chunk_len) * d->D) * sizeof(float);
}

size_t pk_diar_save(const pk_diar *d, void *state) {
    diar_state h = { .stt = d->stt, .nc = d->nc, .nf = d->nf, .has_p = d->has_p };
    memcpy(h.id, d->m->id, sizeof h.id);
    const size_t nc = (size_t)d->nc * d->D * sizeof(float), nf = (size_t)d->nf * d->D * sizeof(float);
    const size_t np = d->has_p ? (size_t)d->nc * d->S * sizeof(float) : 0;
    char *o = state;
    memcpy(o, &h, sizeof h);
    memcpy(o + sizeof h, d->cache, nc);
    memcpy(o + sizeof h + nc, d->fifo, nf);
    memcpy(o + sizeof h + nc + nf, d->cache_p, np);
    return sizeof h + nc + nf + np;
}

int64_t pk_diar_load(pk_diar *d, const void *state) {
    diar_state h;
    const char *o = state;
    memcpy(&h, o, sizeof h);
    /* a state from another model's diarizer, or none: its id says so, and
     * more cache or FIFO than this one has room for would be written past
     * it */
    if (memcmp(h.id, d->m->id, sizeof h.id) || h.nc > d->cmax || h.nf > (uint32_t)(d->w->fifo_len + d->w->chunk_len) || h.stt < 0
        || (h.has_p != 0 && h.has_p != 1))
        return -1;
    const size_t nc = (size_t)h.nc * d->D * sizeof(float), nf = (size_t)h.nf * d->D * sizeof(float);
    const size_t np = h.has_p ? (size_t)h.nc * d->S * sizeof(float) : 0;
    memcpy(d->cache, o + sizeof h, nc);
    memcpy(d->fifo, o + sizeof h + nc, nf);
    memcpy(d->cache_p, o + sizeof h + nc + nf, np);
    d->stt = h.stt;
    d->nc = h.nc;
    d->nf = h.nf;
    d->has_p = h.has_p;
    /* the samples the next chunk reads start one before its left context's
     * first window, as drain keeps them */
    const int64_t from = (h.stt - (int64_t)d->w->chunk_left * d->f) * d->m->hop - d->m->n_fft / 2 - 1;
    d->got = d->buf_at = from > 0 ? from : 0;
    d->buf_n = 0;
    return d->got;
}

int pk_diar_feed(pk_diar *d, const float *x, size_t n, pk_diar_fn fn, void *arg) {
    pk_os_throttle was = pk_os_unthrottle();
    int rc = 0;
    while (n && !rc) {
        const size_t room = d->buf_cap - d->buf_n, take = n < room ? n : room;
        if (!take) {                       /* a buffer that holds a chunk's span always drains */
            rc = -1;
            break;
        }
        memcpy(d->buf + d->buf_n, x, take * sizeof *x);
        d->buf_n += take;
        d->got += (int64_t)take;
        x += take;
        n -= take;
        rc = drain(d, 0, fn, arg);
    }
    pk_os_rethrottle(was);
    return rc;
}

int pk_diar_finish(pk_diar *d, pk_diar_fn fn, void *arg) {
    pk_os_throttle was = pk_os_unthrottle();
    const int rc = drain(d, 1, fn, arg);
    pk_diar_reset(d);
    pk_os_rethrottle(was);
    return rc;
}

int pk_diar_run(pk_diar *d, const float *x, size_t n, pk_diar_fn fn, void *arg) {
    pk_diar_reset(d);
    const int rc = pk_diar_feed(d, x, n, fn, arg);
    if (rc) {
        pk_diar_reset(d);
        return rc;
    }
    return pk_diar_finish(d, fn, arg);
}
