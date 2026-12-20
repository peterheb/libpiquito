/* Cohere Transcribe 2 on libpiquito's engine: a chunk of audio to its tokens,
 * the tokens to text, and a recording as Silero's chunks. The encoder is
 * core/cohere_encoder.c, the decoder core/cohere_decoder.c; docs/COHERE.md
 * says what was measured against transformers' run of the checkpoint.
 */
#include "cohere.h"
#include "asr.h"
#include "env.h"
#include "kernels.h"
#include "mel.h"
#include "os.h"
#include "passes.h"
#include "pkf.h"
#ifdef PK_ANE
#include "ane.h"
#include <dispatch/dispatch.h>
#endif
#ifdef PK_QNN
#include "qnn.h"
#endif

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* -------------------------------------------------------------- helpers --- */

#ifdef _WIN32
#include <malloc.h>
void *co_alloc(size_t bytes) { return _aligned_malloc(bytes ? ((bytes + 63) & ~(size_t)63) : 64, 64); }
void  co_free(void *p) { _aligned_free(p); }
#else
/* posix_memalign, not C11's aligned_alloc: Android's C library has
 * aligned_alloc only from API 28, and tests/adb.sh builds for API 24 */
void *co_alloc(size_t bytes) {
    void *p = NULL;
    return posix_memalign(&p, 64, bytes ? bytes : 64) ? NULL : p;
}
void  co_free(void *p) { free(p); }
#endif

int co_grow(void **p, size_t *cap, size_t bytes) {
    if (bytes <= *cap && *p)
        return 0;
    void *q = co_alloc(bytes);
    if (!q)
        return -1;
    co_free(*p);
    *p = q;
    *cap = bytes;
    return 0;
}

static void co_pack_ensure(pk_cohere *c, uint32_t T, uint32_t n) {
    if (!pk_k_packs() || T < 16)
        return;
    const size_t cap = PK_PACKED_CAP(T, n);
    if (cap <= c->packed.cap)
        return;
    int8_t *x = co_alloc(cap);
    float *d = co_alloc((cap / 32) * sizeof(float));
    _Atomic unsigned char *st = co_alloc(cap / 512);
    if (!x || !d || !st) {
        co_free(x), co_free(d), co_free(st);
        return;
    }
    co_free(c->packed.x), co_free(c->packed.d), co_free(c->packed.st);
    c->packed.x = x;
    c->packed.d = d;
    c->packed.st = st;
    c->packed.cap = cap;
}

int co_quantize(pk_cohere *c, pk_act *act, const float *x, size_t xs, uint32_t T, uint32_t n) {
    if (co_grow((void **)&c->aq, &c->aq_cap, (size_t)T * n)
        || co_grow((void **)&c->ad, &c->ad_cap, (size_t)T * (n / CO_QB) * sizeof(float)))
        return -1;
    co_pack_ensure(c, T, n);
    act->q = c->aq;
    act->d = c->ad;
    pk_quantize_on(c->pool, act, x, xs, T, n, CO_QB);
    return 0;
}

int co_act(pk_cohere *c, pk_act *act, uint32_t T, uint32_t n) {
    if (co_grow((void **)&c->aq, &c->aq_cap, (size_t)T * n)
        || co_grow((void **)&c->ad, &c->ad_cap, (size_t)T * (n / CO_QB) * sizeof(float)))
        return -1;
    co_pack_ensure(c, T, n);
    act->q = c->aq;
    act->d = c->ad;
    act->n = n;
    act->qb = CO_QB;
    act->T = T;
    return 0;
}

void co_quantize_rows(const pk_act *act, const float *x, size_t xs, uint32_t t0, uint32_t nt) {
    pk_act sub = *act;
    sub.q += (size_t)t0 * sub.n;
    sub.d += (size_t)t0 * (sub.n / sub.qb);
    sub.T = nt;
    pk_k_quantize(&sub, x + t0 * xs, xs);
}

/* A float32 matrix's product: 64 of its rows over every column an item */
typedef struct {
    float *out;
    size_t os, xs;
    const pk_mat *m;
    const float *bias, *x;
    uint32_t T;
} f32_job;

static void f32_item(void *arg, int i, int th) {
    (void)th;
    f32_job *j = arg;
    const uint32_t r0 = (uint32_t)i * 64, nr = j->m->rows - r0 < 64 ? j->m->rows - r0 : 64;
    pk_k_gemm_f32(j->out + r0, j->os, j->m->f + (size_t)(r0 / 16) * j->m->cols * 16, j->m->cols, nr,
                  j->m->cols, j->x, j->xs, j->T, j->bias ? j->bias + r0 : NULL, 0, 0);
}

void co_product(pk_cohere *c, float *out, size_t os, const pk_mat *m, const float *bias,
                const pk_act *act, const float *x, size_t xs, uint32_t T) {
    if (m->f) {
        f32_job j = { out, os, xs, m, bias, x, T };
        pk_pool_run(c->pool, f32_item, &j, (int)((m->rows + 63) / 64));
        return;
    }
    pk_gemm_on(c->pool, &c->packed, out, os, &m->q, bias, act, 0, NULL, NULL);
    if (m->lo.q)                        /* the second plane, added to the first's */
        pk_gemm_on(c->pool, &c->packed, out, os, &m->lo, NULL, act, 1, NULL, NULL);
}

void co_product_add(pk_cohere *c, float *x, float *tmp, size_t os, const pk_mat *m, const float *bias,
                    const pk_act *act, const float *in, size_t xs, uint32_t T) {
    if (!m->f && !m->lo.q) {
        pk_gemm_on(c->pool, &c->packed, x, os, &m->q, bias, act, 1, NULL, NULL);
        return;
    }
    co_product(c, tmp, os, m, bias, act, in, xs, T);
    for (uint32_t t = 0; t < T; t++)
        co_add(x + (size_t)t * os, tmp + (size_t)t * os, m->rows);
}

void co_product_here(float *out, size_t os, const pk_mat *m, const float *bias, const float *x,
                     size_t xs, uint32_t T, int8_t *aq, float *ad) {
    if (m->f) {
        pk_k_gemm_f32(out, os, m->f, m->cols, m->rows, m->cols, x, xs, T, bias, 0, 0);
        return;
    }
    pk_act a = { aq, ad, m->cols, CO_QB, T };
    pk_k_quantize(&a, x, xs);
    pk_k_gemm_q8(out, os, m->q.q, m->q.s, bias, m->rows, &a, 0);
    if (m->lo.q)
        pk_k_gemm_q8(out, os, m->lo.q, m->lo.s, NULL, m->rows, &a, 1);
}

/* transformers' CohereAsrV2RMSNorm, T5's layer norm: no mean taken out and
 * no bias. n is a multiple of 16. */
void co_rms(float *out, const float *x, uint32_t n, const float *w, float eps) {
    pk_k_rmsnorm(out, n, x, n, 1, n, w, eps);
}

typedef struct { const float *x; float *out; uint32_t n; const float *w; float eps; } rms_job;

static void rms_item(void *arg, int i, int th) {
    (void)th;
    rms_job *j = arg;
    pk_k_rmsnorm(j->out + (size_t)i * j->n, j->n, j->x + (size_t)i * j->n, j->n, 1, j->n, j->w, j->eps);
}

typedef struct { rms_job r; const pk_act *act; } rmsq_job;

static void rmsq_item(void *arg, int i, int th) {
    (void)th;
    rmsq_job *j = arg;
    const uint32_t t0 = (uint32_t)i * 16, nt = j->act->T - t0 < 16 ? j->act->T - t0 : 16;
    pk_k_rmsnorm(j->r.out + (size_t)t0 * j->r.n, j->r.n, j->r.x + (size_t)t0 * j->r.n, j->r.n, nt,
                 j->r.n, j->r.w, j->r.eps);
    co_quantize_rows(j->act, j->r.out, j->r.n, t0, nt);
}

/* A norm's floats are quantized while they are in the cache of the core
 * that wrote them, and a module's norm and quantize are one pool run:
 * backend/avx2/CLIMB.md, 2026-12-07, C */
int co_rms_quantize(pk_cohere *c, pk_act *act, float *out, const float *x, uint32_t T, uint32_t n,
                    const float *w, float eps) {
    if (co_act(c, act, T, n))
        return -1;
    rmsq_job j = { { x, out, n, w, eps }, act };
    if (T <= 16)
        rmsq_item(&j, 0, 0);
    else
        pk_pool_run(c->pool, rmsq_item, &j, (int)((T + 15) / 16));
    return 0;
}

void co_rms_rows(pk_cohere *c, float *out, const float *x, uint32_t T, uint32_t n, const float *w,
                 float eps) {
    rms_job j = { x, out, n, w, eps };
    if (T == 1)
        co_rms(out, x, n, w, eps);
    else
        pk_pool_run(c->pool, rms_item, &j, (int)T);
}

/* transformers' apply_rotary_pos_emb: x cos + rotate_half(x) sin, with
 * rotate_half(x) = (-x2, x1) over x's two halves */
void co_rotate(float *x, const float *c, const float *s, uint32_t HD) {
    const uint32_t half = HD / 2;
    for (uint32_t i = 0; i < half; i++) {
        const float a = x[i], b = x[half + i];
        x[i] = a * c[i] - b * s[i];
        x[half + i] = b * c[i] + a * s[i];
    }
}

void co_add(float *dst, const float *src, size_t n) {
    for (size_t i = 0; i < n; i++)
        dst[i] = dst[i] + src[i];
}

/* -------------------------------------------------------- a transcriber --- */

int pk_model_cohere(const pk_model *m) { return m && m->co; }

void pk_cohere_describe(const pk_model *m, pk_cohere_info *out) {
    const pk_coherew *w = m ? m->co : NULL;
    if (!w) {                       /* another family's model: nothing to say */
        *out = (pk_cohere_info){ 0 };
        return;
    }
    *out = (pk_cohere_info){ w->dec_layers, w->H, w->QH, w->KH, w->P, w->max_tokens };
}

pk_cohere *pk_cohere_new(const pk_model *m, int threads) {
    if (!m || !m->co)
        return NULL;
    pk_cohere *c = calloc(1, sizeof *c);
    if (!c)
        return NULL;
    c->m = m;
    c->w = m->co;
    /* Allocate pool for all physical cores when threads == 0. On hybrid chips
     * with >1 non-slowest core, co_encode races all vs fast cores for the
     * encoder (c->wide) and co_slots_step independently races them for batched
     * decoding (c->dec_wide): work-stealing encoders often gain 7-25% from
     * compact/E cores while small per-token decoder barriers stall on them. */
    const int all = pk_os_cores(), fast = pk_os_cores_but_slowest();
    const int want = threads > 0 ? threads : all;
    c->pool = pk_pool_new(want);
    if (!c->pool) {
        free(c);
        return NULL;
    }
    c->nth = pk_pool_threads(c->pool);
    c->fast_nth = threads > 0 ? c->nth : (fast <= 1 || fast >= c->nth ? c->nth : fast);
    c->tune_hybrid = (threads <= 0 && c->fast_nth < c->nth);
    c->wide = c->nth;
    c->dec_wide = c->tune_hybrid ? 0 : c->nth;
    c->tws = calloc((size_t)c->nth, sizeof *c->tws);
    if (!c->tws) {
        pk_cohere_free(c);
        return NULL;
    }
    for (int i = 0; i < c->nth; i++)
        if (!(c->tws[i].mel = co_alloc(pk_mel_thread_scratch(m) * sizeof(float)))) {
            pk_cohere_free(c);
            return NULL;
        }
    c->gpu_mode = PK_GPU_MODE_AUTO;
    return c;
}

static void co_gpu_gb_free(void *p);
#ifdef PK_QNN
static void co_qnn_slots_free(void *p);
#endif

void pk_cohere_free(pk_cohere *c) {
    if (!c)
        return;
    pk_gpu_cohere_free(c->gpu);
    pk_pool_free(c->gpu_pool);
    co_gpu_gb_free(c->gpu_gb);
    co_free(c->gpu_x);
#ifdef PK_QNN
    co_qnn_slots_free(c->qnn_slots);
    co_free(c->qnn_x);
#endif
    if (c->enc_bg)
        pk_pool_free(c->enc_bg);
    if (c->lane_drive)
        pk_pool_free(c->lane_drive);
    for (int j = 1; j <= CO_LANES_MAX; j++)
        pk_cohere_free(c->lanes[j]);
    if (c->pool)
        pk_pool_free(c->pool);
    for (int i = 0; c->tws && i < c->nth; i++) {
        co_thread *t = &c->tws[i];
        co_free(t->mel), co_free(t->s1), co_free(t->s2), co_free(t->s3), co_free(t->s4);
        co_free(t->aq), co_free(t->ad), co_free(t->sc), co_free(t->gather);
    }
    free(c->tws);
#ifdef PK_ANE
    co_free(c->ane_x);
#endif
    co_free(c->y), co_free(c->feat), co_free(c->win), co_free(c->ebuf), co_free(c->aq), co_free(c->ad), co_free(c->dbuf);
    co_free(c->packed.x), co_free(c->packed.d), co_free(c->packed.st);
    co_free(c->kc), co_free(c->vc), co_free(c->xb), co_free(c->logits), co_free(c->ids);
    co_cross_kv_free(&c->cross);
    co_free(c->text);
    co_free(c->hc), co_free(c->hb), co_free(c->words), co_free(c->labels), co_free(c->ctc), co_free(c->ctcw), co_free(c->em), co_free(c->alpha);
    co_free(c->bbuf), co_free(c->bp), co_free(c->span), co_free(c->score), co_free(c->dp), co_free(c->toks), co_free(c->wout), co_free(c->panel);
    co_align_free(c->bh_q8);
    for (int i = 0; c->slots && i < c->n_slots; i++)
        co_slot_free(&c->slots[i]);
    free(c->slots);
    free(c);
}

int pk_cohere_threads(const pk_cohere *c) { return c->wide ? c->wide : c->nth; }

void pk_cohere_times_get(const pk_cohere *c, pk_cohere_times *out) { *out = c->times; }

#ifdef PK_ANE
void pk_cohere_set_ane(pk_cohere *c, struct pk_ane *e) { c->ane = e; }
#endif
#ifdef PK_QNN
void pk_cohere_set_qnn(pk_cohere *c, struct pk_qnn *e) { c->qnn = e; }
#endif

int pk_cohere_ensure_gpu(pk_cohere *c) {
    if (!c || c->gpu_mode == PK_GPU_MODE_OFF)
        return 0;
#ifdef PK_ANE
    if (c->ane)
        return 0;
#endif
    if (!c->gpu_tried) {
        c->gpu_tried = 1;
        c->gpu = pk_gpu_cohere_open(c->m, c->gpu_mode, &c->gpu_info);
    }
    return c->gpu != NULL;
}

void pk_cohere_drop_gpu(pk_cohere *c, const char *reason) {
    if (!c)
        return;
    if (c->gpu) {
        pk_gpu_cohere_info(c->gpu, &c->gpu_info);
        pk_gpu_cohere_free(c->gpu);
        c->gpu = NULL;
    }
    c->gpu_tried = 1;
    c->gpu_info.status = PK_GPU_REJECTED;
    snprintf(c->gpu_info.reason, sizeof c->gpu_info.reason, "%s",
             reason ? reason : "GPU encode failed");
}

int pk_cohere_set_gpu(pk_cohere *c, int mode) {
    if (!c || mode < 0 || mode > 2)
        return -1;
    if (c->gpu_mode != mode) {
        pk_gpu_cohere_free(c->gpu);
        c->gpu = NULL;
        c->gpu_tried = 0;
        memset(&c->gpu_info, 0, sizeof c->gpu_info);
        c->gpu_mode = mode;
    }
    return 0;
}

int pk_cohere_gpu(const pk_cohere *c, pk_gpu_info *out) {
    if (!c) {
        if (out)
            pk_gpu_probe(out);
        return 0;
    }
#ifdef PK_ANE
    if (c->ane) {
        if (out) {
            memset(out, 0, sizeof *out);
            out->status = PK_GPU_OFF;
            snprintf(out->reason, sizeof out->reason, "using explicit NPU encoder");
        }
        return 0;
    }
#endif
    if (c->gpu_mode == PK_GPU_MODE_OFF) {
        if (out) {
            memset(out, 0, sizeof *out);
            out->status = PK_GPU_OFF;
            snprintf(out->reason, sizeof out->reason, "off: the caller's mode");
        }
        return 0;
    }
    if (c->gpu)
        return pk_gpu_cohere_info(c->gpu, out);
    if (c->gpu_tried) {
        if (out)
            *out = c->gpu_info;
        return 0;
    }
    if (out)
        pk_gpu_probe(out);
    return 0;
}

int pk_cohere_gpu_open(pk_cohere *c, pk_gpu_info *out) {
    if (c)
        pk_cohere_ensure_gpu(c);
    return pk_cohere_gpu(c, out);
}

void pk_cohere_defaults(pk_cohere_opts *o) {
    o->language = NULL;
    o->clean = 0;
    o->max_chunk_s = 30;
}

/* The id of the control piece spelled s, or -1 */
static long piece_id(const pk_model *m, const char *s) {
    const size_t n = strlen(s);
    for (uint32_t i = 0; i < m->n_pieces; i++)
        if (m->piece_type[i] == PK_PIECE_CONTROL && m->piece_off[i + 1] - m->piece_off[i] == n
            && !memcmp(m->piece_text + m->piece_off[i], s, n))
            return (long)i;
    return -1;
}

/* Whether the model was trained to be told `language`: one of the codes its
 * file lists (the metadata's "languages", the checkpoint's prompt slots)
 * with a token of its own.
 * The vocabulary has a token for many more, which the model never saw. */
int pk_cohere_language(const pk_model *m, const char *language) {
    const char *list = m && m->co ? pk_model_meta(m, "languages") : NULL;
    const size_t n = language ? strlen(language) : 0;
    if (!list || !n || strchr(language, ','))
        return 0;
    for (const char *p = list; *p;) {
        const char *e = strchr(p, ',');
        const size_t len = e ? (size_t)(e - p) : strlen(p);
        if (len == n && !memcmp(p, language, n)) {
            /* and its token is in the vocabulary, as the prompt needs it:
             * a file that lists a code it has no piece for cannot be told
             * it, and says so here instead of failing the run */
            char tok[24];
            return n <= 16 && snprintf(tok, sizeof tok, "<|%s|>", language) > 0 && piece_id(m, tok) >= 0;
        }
        p += len + (e != NULL);
    }
    return 0;
}

/* The decoder's prompt, as the checkpoint's chat template writes it:
 *
 *   "▁" <|startofcontext|> <|startoftranscript|> <|pnc|> <|verbatim|> <|en|>
 *
 * the fifth <|clean|> for a transcript without fillers and repeats, the
 * sixth <|unklang|> for the model to tell the language itself. 6, or -1
 * for a language the model was not trained to be told. */
static long make_prompt(const pk_model *m, const pk_cohere_opts *o, uint32_t *p) {
    const pk_coherew *w = m->co;
    long lang = w->tok_unklang;
    if (o->language) {
        char tok[32];
        if (!pk_cohere_language(m, o->language) || strlen(o->language) > 16)
            return -1;
        snprintf(tok, sizeof tok, "<|%s|>", o->language);
        if ((lang = piece_id(m, tok)) < 0)
            return -1;
    }
    p[0] = w->tok_start;
    p[1] = w->tok_context;
    p[2] = w->tok_transcript;
    p[3] = w->tok_pnc;
    p[4] = o->clean ? w->tok_clean : w->tok_verbatim;
    p[5] = (uint32_t)lang;
    return 6;
}

#define CO_PROMPT 6

/* One lane borrows a worker for one chunk. Only that lane gets
 * the owner and can touch its read state. All lanes share the
 * mapping. Join before taking any queued chunk. */
static int co_encode_chunk(pk_cohere *c, uint32_t T, pk_cohere *owner, int single) {
#ifdef PK_WIN_PAGES
    const int retry = single && c->retry_width;
    if (!owner || !T || (owner->pages.map && !retry))
        return co_encode(c, T);
#ifdef PK_ANE
    if (owner->ane)
        return co_encode(c, T);
#endif
#ifdef PK_QNN
    if (owner->qnn)
        return co_encode(c, T);
#endif
    if (!pk_cohere_ensure_gpu(c)) {
        /* A borrowed worker can change the encoder's first race.
         * Repeat it once on reuse, never inside a team. Ten workers
         * against four gave 1.39x on 12 s of warm nano on a Ryzen
         * AI 9 365 (backend/avx2/CLIMB.md, 2026-12-12). */
        if (retry) {
            c->retry_width = 0;
            c->tune_hybrid = 1;
            return co_encode(c, T);
        }
        const int reading = pk_pages_begin(&owner->pages, c->pool, c->m);
        if (reading && single && c->tune_hybrid)
            c->retry_width = 1;
        const int rc = co_encode(c, T);
        pk_pages_end(&owner->pages, c->pool, reading);
        return rc;
    }
#else
    (void)owner;
    (void)single;
#endif
    return co_encode(c, T);
}

/* x through the features and the encoder: the frames, or -1 */
static long hear_encode(pk_cohere *c, const float *x, size_t n) {
    if (n > (size_t)CO_MAX_CHUNK_S * c->m->sample_rate)
        return -1;
    double t0 = pk_os_now();
    const long T = co_mel(c, x, n);
    if (T < 0)
        return -1;
    c->times.mel += pk_os_now() - t0;
    c->T = (uint32_t)T;
    if (getenv("PK_CO_FEAT")) { FILE *df = fopen(getenv("PK_CO_FEAT"), "wb"); fwrite(c->feat, sizeof(float), (size_t)T * c->m->n_mels, df); fclose(df); }
    t0 = pk_os_now();
    if (co_encode_chunk(c, (uint32_t)T, c, 1))
        return -1;
    c->times.encoder += pk_os_now() - t0;
    return (long)c->A;
}

/* x through the features, the encoder and the cross-attention's keys and
 * values: the frames, or -1 */
static long hear(pk_cohere *c, const float *x, size_t n) {
    const long A = hear_encode(c, x, n);
    if (A <= 0)
        return A;
    const double t0 = pk_os_now();
    if (co_cross(c))
        return -1;
    c->times.cross += pk_os_now() - t0;
    return A;
}

long pk_cohere_run(pk_cohere *c, const float *x, size_t n, const pk_cohere_opts *o, const uint32_t **ids) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    const long A = hear_encode(c, x, n);
    if (A < 0)
        return -1;
    *ids = c->ids;
    if (!A)
        return 0;
    const size_t max_new = c->w->max_tokens - CO_PROMPT;
    if (c->gpu && pk_gpu_cohere_has_decoder(c->gpu) && !pk_env_on("PIQUITO_GPU_CHECK")) {
        if (co_grow((void **)&c->ids, &c->ids_cap, (max_new + 1) * sizeof *c->ids))
            return -1;
        if (pk_gpu_cohere_decode_setup(c->gpu, 1u, (uint32_t)A) == 0) {
            double t0 = pk_os_now();
            uint32_t tok = 0;
            int ok = pk_gpu_cohere_decode_admit(c->gpu, 0u, c->x, (uint32_t)A, prompt, CO_PROMPT, &tok) == 0;
            c->times.prefill += pk_os_now() - t0;
            if (ok) {
                t0 = pk_os_now();
                size_t n_out = 0;
                uint32_t pos = CO_PROMPT, slot0 = 0;
                while (tok != c->w->tok_eos && n_out < max_new) {
                    c->ids[n_out++] = tok;
                    uint32_t next_tok = 0;
                    if (pk_gpu_cohere_decode_step(c->gpu, 1u, &slot0, &tok, &pos, &next_tok) != 0) {
                        ok = 0;
                        break;
                    }
                    pos++;
                    tok = next_tok;
                }
                if (ok) {
                    c->times.generate += pk_os_now() - t0;
                    c->times.tokens += n_out;
                    *ids = c->ids;
                    return (long)n_out;
                }
            }
            pk_cohere_drop_gpu(c, "GPU decode failed");
        }
    }
    const double ct0 = pk_os_now();
    if (co_cross(c))
        return -1;
    c->times.cross += pk_os_now() - ct0;
    const long got = co_generate(c, prompt, CO_PROMPT, max_new);
    *ids = c->ids;
    return got;
}

int pk_model_cohere_times(const pk_model *m) { return m->co && m->co->has_align; }

long pk_cohere_align(pk_cohere *c, const pk_cohere_opts *o, const uint32_t *ids, size_t n, const pk_ftok **toks,
                     const pk_cohere_word **words) {
    const double t0 = pk_os_now();
    const int save = pk_pool_active(c->pool);
    const int want = c->wide ? c->wide : save;
    if (want != save)
        pk_pool_set_active(c->pool, want);
    const int rc = co_align(c, o->language, ids, n, c->T)
        || co_grow((void **)&c->wout, &c->wout_cap, (c->n_words + 1) * sizeof *c->wout);
    if (want != save)
        pk_pool_set_active(c->pool, save);
    if (rc)
        return -1;
    for (size_t i = 0; i < c->n_words; i++)
        c->wout[i] = (pk_cohere_word){ c->words[i].first, c->words[i].count, c->words[i].start, c->words[i].end };
    c->times.align += pk_os_now() - t0;
    if (toks)
        *toks = c->toks;
    if (words)
        *words = c->wout;
    return (long)c->n_words;
}

long pk_cohere_score(pk_cohere *c, const float *x, size_t n, const pk_cohere_opts *o, const uint32_t *ids,
                     size_t nids, double *sum, size_t *flips) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    if (hear(c, x, n) <= 0)
        return -1;
    /* the tokens and the end token after them, which the model is to write too */
    uint32_t *all = malloc((nids + 1) * sizeof *all);
    if (!all)
        return -1;
    memcpy(all, ids, nids * sizeof *all);
    all[nids] = c->w->tok_eos;
    const long got = co_score(c, prompt, CO_PROMPT, all, nids + 1, sum, flips);
    free(all);
    return got;
}

/* ----------------------------------------------------------------- text --- */

static const char SPACE[3] = { (char)0xE2, (char)0x96, (char)0x81 };   /* U+2581 */
static const char BAD[3] = { (char)0xEF, (char)0xBF, (char)0xBD };     /* U+FFFD */

/* The text as it is written: the white space at its start is left out as
 * it comes, and the run of it at the end is counted, to be taken off */
typedef struct { char *out; size_t cap, len, trail; } writer;

static void put(writer *w, const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const int space = s[i] == ' ' || (s[i] >= '\t' && s[i] <= '\r');
        if (space && !w->len)
            continue;
        if (w->len < w->cap)
            w->out[w->len] = s[i];
        w->len++;
        w->trail = space ? w->trail + 1 : 0;
    }
}

/* The bytes a character of n bytes starting with c has, 0 if c starts none */
static size_t utf8_want(unsigned char c) {
    return c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
}

/* A run of byte pieces as tokenizers' ByteFallback decoder writes it: the
 * text they spell if they are UTF-8 (Rust's from_utf8: no overlong form,
 * no surrogate, nothing past U+10FFFF), else U+FFFD for each byte. A NUL,
 * which is UTF-8 and would end the text for a C caller, writes nothing. */
static void put_bytes(writer *w, const unsigned char *b, size_t n) {
    int ok = 1;
    for (size_t i = 0; i < n && ok;) {
        const size_t k = utf8_want(b[i]);
        ok = k && i + k <= n;
        uint32_t cp = k == 1 ? b[i] : k == 2 ? b[i] & 0x1Fu : k == 3 ? b[i] & 0x0Fu : b[i] & 0x07u;
        for (size_t j = 1; ok && j < k; j++) {
            ok = (b[i + j] & 0xC0) == 0x80;
            cp = cp << 6 | (b[i + j] & 0x3Fu);
        }
        ok = ok && cp >= (k == 1 ? 0u : k == 2 ? 0x80u : k == 3 ? 0x800u : 0x10000u) && cp <= 0x10FFFF
          && !(cp >= 0xD800 && cp <= 0xDFFF);
        i += k;
    }
    for (size_t i = 0; i < n; i++)
        if (!ok)
            put(w, BAD, 3);
        else if (b[i])
            put(w, (const char *)b + i, 1);
}


/* The checkpoint's tokenizer's decoder (tokenizer.json: Replace, ByteFallback,
 * Fuse, Strip), with skip_special_tokens, and the processor's strip() after
 * it: a control piece and the unknown piece write nothing, a byte piece its
 * byte, any other its text with U+2581 a space; and the white space at
 * both ends is left out. Returns the text's length whatever cap is; out
 * holds what fits of it, whole characters, and a NUL. */
size_t co_text(const pk_model *m, const void *ids, size_t stride, size_t n, char *out, size_t cap) {
#define ID(i) (*(const uint32_t *)(const void *)((const char *)ids + (i) * stride))
    writer w = { out, cap ? cap - 1 : 0, 0, 0 };
    unsigned char run[64];
    size_t nrun = 0;
    for (size_t i = 0; i <= n; i++) {
        const int type = i < n && ID(i) < m->n_pieces ? m->piece_type[ID(i)] : PK_PIECE_CONTROL;
        const char *s = i < n && ID(i) < m->n_pieces ? m->piece_text + m->piece_off[ID(i)] : NULL;
        if (type == PK_PIECE_BYTE) {
            if (nrun == sizeof run) {
                /* a full run is written up to its last character's start,
                 * which may have bytes still to come */
                size_t j = nrun - 1;
                while (j && (run[j] & 0xC0) == 0x80 && nrun - j < 4)
                    j--;
                if (!j || j + utf8_want(run[j]) <= nrun)
                    j = nrun;
                put_bytes(&w, run, j);
                memmove(run, run + j, nrun - j);
                nrun -= j;
            }
            run[nrun++] = (unsigned char)s[0];
            continue;
        }
        if (nrun)
            put_bytes(&w, run, nrun);
        nrun = 0;
        if (type != PK_PIECE_NORMAL && type != PK_PIECE_USER)
            continue;
        const size_t len = m->piece_off[ID(i) + 1] - m->piece_off[ID(i)];
        for (size_t k = 0; k < len;) {
            if (len - k >= 3 && !memcmp(s + k, SPACE, 3)) {
                put(&w, " ", 1);
                k += 3;
            } else
                put(&w, s + k++, 1);
        }
    }
    w.len -= w.trail;
    if (cap) {
        /* what fits, and of a character cut by the end of out, none */
        size_t end = w.len < w.cap ? w.len : w.cap, j = end;
        while (j && ((unsigned char)out[j - 1] & 0xC0) == 0x80)
            j--;
        if (end < w.len && j && j - 1 + utf8_want((unsigned char)out[j - 1]) > end)
            end = j - 1;
        out[end] = 0;
    }
    return w.len;
#undef ID
}

size_t pk_cohere_text(const pk_model *m, const uint32_t *ids, size_t n, char *out, size_t cap) {
    return co_text(m, ids, sizeof *ids, n, out, cap);
}

/* ---------------------------------------------------------- a recording --- */

/* Samples the VAD takes in one call: 16 s */
#define CO_VAD_RUN (512 * PK_VAD_SAMPLES)

/* Run pk_cohere_align on a saved co_slot without copying feat/hc/hb. */
static long co_align_slot(pk_cohere *c, const co_slot *s, const pk_cohere_opts *o,
                          const pk_ftok **toks, const pk_cohere_word **words) {
    float *save_feat = c->feat, *save_hc = c->hc, *save_hb = c->hb;
    const uint32_t save_T = c->T, save_A = c->A;
    c->feat = s->feat;
    c->hc = s->hc;
    c->hb = s->hb;
    c->T = s->T0;
    c->A = s->A;
    const long nw = pk_cohere_align(c, o, s->ids, s->n_ids, toks, words);
    c->feat = save_feat;
    c->hc = save_hc;
    c->hb = save_hb;
    c->T = save_T;
    c->A = save_A;
    return nw;
}

static int co_slot_save_feat(co_slot *ds, const float *feat, uint32_t T0, uint32_t M) {
    ds->T0 = T0;
    if (!T0)
        return 0;
    const size_t fbytes = (size_t)T0 * M * sizeof(float);
    if (co_grow((void **)&ds->feat, &ds->feat_cap, fbytes))
        return -1;
    memcpy(ds->feat, feat, fbytes);
    return 0;
}

static int co_slot_save_taps(co_slot *ds, const float *hc, const float *hb, uint32_t A, uint32_t D) {
    if (!A)
        return 0;
    const size_t xbytes = (size_t)A * D * sizeof(float);
    if (xbytes > ds->tap_cap) {
        co_free(ds->hc), co_free(ds->hb);
        ds->hc = co_alloc(xbytes);
        ds->hb = co_alloc(xbytes);
        ds->tap_cap = ds->hc && ds->hb ? xbytes : 0;
        if (!ds->tap_cap)
            return -1;
    }
    memcpy(ds->hc, hc, xbytes);
    memcpy(ds->hb, hb, xbytes);
    return 0;
}

static co_slot *co_ensure_slots(pk_cohere *c, int B) {
    if (B > c->n_slots) {
        co_slot *s = realloc(c->slots, (size_t)B * sizeof *s);
        if (!s)
            return NULL;
        memset(s + c->n_slots, 0, (size_t)(B - c->n_slots) * sizeof *s);
        c->slots = s;
        c->n_slots = B;
    }
    for (int k = 0; k < B; k++) {
        c->slots[k].active = 0;
        c->slots[k].state = 0;
        c->slots[k].n_ids = 0;
        c->slots[k].A = 0;
        c->slots[k].T0 = 0;
    }
    return c->slots;
}

static int co_batch_size(const pk_cohere *c, size_t n) {
    const int def = c->w->dec_layers <= 4 ? 16 : 8;
    int b = pk_env_int("PIQUITO_COHERE_BATCH", def);
    if (b < 1)
        b = 1;
    if (b > CO_BATCH_MAX)
        b = CO_BATCH_MAX;
    if ((size_t)b > n)
        b = (int)n;
    return b;
}

static int co_next_seg(const pk_seg *segs, size_t n, const co_seg_src *src, pk_pool *vad_pool,
                       size_t idx, pk_seg *out) {
    if (src)
        return src->get(src->arg, idx, vad_pool, out);
    if (idx >= n)
        return 0;
    *out = segs[idx];
    return 1;
}

#ifdef PK_ANE
/* One chunk's asynchronous Neural Engine encode in co_run_chunks_ane. */
typedef struct {
    pk_cohere *c;
    int slot, cpu, failed;
    uint32_t T0, Te;
    float *feat, *x, *hc, *hb;
    size_t feat_cap, x_cap;
    pk_seg seg;
    dispatch_semaphore_t done;
} co_ane_slot;

static void co_ane_run_fn(void *arg) {
    co_ane_slot *s = arg;
    const int has_align = s->c->w->has_align;
    s->Te = pk_ane_encode_taps(s->c->ane, s->slot, s->feat, s->T0, s->x,
                               has_align ? s->hc : NULL, has_align ? s->hb : NULL);
    if (!s->Te)
        s->failed = 1;
    dispatch_semaphore_signal(s->done);
}

static int co_ane_send(pk_cohere *c, const pk_audio *x, pk_seg seg, float *pcm, size_t pcm_cap,
                       co_ane_slot *s) {
    const pk_model *m = c->m;
    const size_t cn = (size_t)(seg.end - seg.start);
    s->seg = seg;
    s->cpu = 0;
    s->failed = 0;
    s->T0 = 0;
    s->Te = 0;
    if (cn > (size_t)CO_MAX_CHUNK_S * m->sample_rate || cn > pcm_cap || pk_audio_read(x, seg.start, pcm, cn)) {
        s->failed = 1;
        dispatch_semaphore_signal(s->done);
        return -1;
    }
    const double t0 = pk_os_now();
    const long T = co_mel(c, pcm, cn);
    c->times.mel += pk_os_now() - t0;
    if (T < 0) {
        s->failed = 1;
        dispatch_semaphore_signal(s->done);
        return -1;
    }
    s->T0 = (uint32_t)T;
    if (T == 0) {
        dispatch_semaphore_signal(s->done);
        return 0;
    }
    const uint32_t T3 = pk_enc_frames((uint32_t)T);
    const size_t fbytes = (size_t)T * m->n_mels * sizeof(float);
    const size_t xbytes = (size_t)T3 * m->d_model * sizeof(float);
    if (co_grow((void **)&s->feat, &s->feat_cap, fbytes)) {
        s->failed = 1;
        dispatch_semaphore_signal(s->done);
        return -1;
    }
    memcpy(s->feat, c->feat, fbytes);
    if ((uint32_t)T > pk_ane_frames(c->ane)) {
        s->cpu = 1;
        dispatch_semaphore_signal(s->done);
        return 0;
    }
    if (xbytes > s->x_cap) {
        co_free(s->x), co_free(s->hc), co_free(s->hb);
        s->x = co_alloc(xbytes);
        s->hc = c->w->has_align ? co_alloc(xbytes) : NULL;
        s->hb = c->w->has_align ? co_alloc(xbytes) : NULL;
        s->x_cap = s->x && (!c->w->has_align || (s->hc && s->hb)) ? xbytes : 0;
        if (!s->x_cap) {
            s->failed = 1;
            dispatch_semaphore_signal(s->done);
            return -1;
        }
    }
    dispatch_async_f(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), s, co_ane_run_fn);
    return 0;
}

/* Continuous batching over ANE: up to depth Neural Engine predictions stay in
 * flight while up to B ready chunks decode together in lockstep on the CPU
 * pool. Chunks join the active batch as soon as ANE finishes them and retire
 * (align + emit in order) as soon as they hit EOS. Supports both a fixed chunk
 * list (segs, n) and a streaming source (src != NULL) without pipeline drains. */
static int co_run_chunks_ane(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                             const co_seg_src *src, pk_pool *vad_pool, size_t max_pcm,
                             const pk_cohere_opts *o, int depth, int B, co_chunk_done_fn fn, void *arg) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    /* depth in-flight ANE slots plus 1 spare slot so we dispatch the next ANE
     * prediction BEFORE running co_slot_cross/prefill on the chunk just taken. */
    if (depth > PK_ANE_SLOTS - 2)
        depth = PK_ANE_SLOTS - 2;
    const int n_ane = depth + 1;
    size_t longest = src && max_pcm ? max_pcm : 1;
    if (!src) {
        for (size_t i = 0; i < n; i++) {
            const size_t cn = (size_t)(segs[i].end - segs[i].start);
            if (cn > longest)
                longest = cn;
        }
    }
    float *pcm = malloc(longest * sizeof *pcm);
    if (!pcm)
        return -1;
    co_slot *dec_slots = co_ensure_slots(c, B);
    if (!dec_slots) {
        free(pcm);
        return -1;
    }
    co_ane_slot ane_slots[PK_ANE_SLOTS - 1];
    memset(ane_slots, 0, sizeof ane_slots);
    for (int k = 0; k < n_ane; k++) {
        ane_slots[k].c = c;
        ane_slots[k].slot = k;
        ane_slots[k].done = dispatch_semaphore_create(0);
    }

    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    size_t total_n = src ? SIZE_MAX : n;
    int eof = src ? 0 : (n == 0);
    const int min_batch = (!src && B >= 2 && n >= 4) ? 2 : 1;
    size_t ane_sent = 0, ane_taken = 0, next_emit = 0;
    int n_used = 0, rc = 0;

    while ((!eof || next_emit < total_n) && !rc) {
        /* 1. Keep ANE pipeline filled up to depth. */
        while (!eof && (ane_sent - ane_taken) < (size_t)depth) {
            pk_seg seg;
            const int got = co_next_seg(segs, n, src, vad_pool, ane_sent, &seg);
            if (got < 0) {
                rc = got;
                break;
            }
            if (got == 0) {
                eof = 1;
                total_n = ane_sent;
                break;
            }
            if (co_ane_send(c, x, seg, pcm, longest, &ane_slots[ane_sent % (size_t)n_ane]))
                rc = -1;
            ane_sent++;
            if (rc)
                break;
        }
        if (rc)
            break;

        /* 2. Admit finished ANE chunks into free decoder slots (blocking when
         *    nothing is decoding, or on multi-chunk runs until at least 2
         *    chunks are ready so the decoder batches instead of chasing ANE
         *    at T=1). */
        while (ane_taken < ane_sent && n_used < B) {
            int nact = 0;
            for (int k = 0; k < B; k++)
                nact += dec_slots[k].state == 1;
            co_ane_slot *as = &ane_slots[ane_taken % (size_t)n_ane];
            if (nact == 0 || (nact < min_batch && (!eof || ane_taken < total_n))) {
                const double t0 = pk_os_now();
                dispatch_semaphore_wait(as->done, DISPATCH_TIME_FOREVER);
                c->times.encoder += pk_os_now() - t0;
            } else {
                if (dispatch_semaphore_wait(as->done, DISPATCH_TIME_NOW) != 0)
                    break;
            }
            const size_t chunk_i = ane_taken++;
            if (as->failed) {
                rc = -1;
                break;
            }
            /* Immediately fire the next ANE prediction into the spare slot so
             * the Neural Engine never waits on CPU cross-projection/prefill. */
            if (!eof && (ane_sent - ane_taken) < (size_t)depth) {
                pk_seg seg;
                const int got = co_next_seg(segs, n, src, vad_pool, ane_sent, &seg);
                if (got < 0) {
                    rc = got;
                    break;
                }
                if (got == 0) {
                    eof = 1;
                    total_n = ane_sent;
                } else {
                    if (co_ane_send(c, x, seg, pcm, longest, &ane_slots[ane_sent % (size_t)n_ane]))
                        rc = -1;
                    ane_sent++;
                    if (rc)
                        break;
                }
            }
            int di = -1;
            for (int k = 0; k < B; k++)
                if (dec_slots[k].state == 0) {
                    di = k;
                    break;
                }
            co_slot *ds = &dec_slots[di];
            ds->chunk_idx = chunk_i;
            ds->seg = as->seg;
            ds->A = 0;
            ds->n_ids = 0;
            ds->active = 0;
            if (co_slot_save_feat(ds, as->feat, as->T0, m->n_mels)) {
                rc = -1;
                break;
            }
            if (as->T0 > 0) {
                const float *enc_x = as->x;
                uint32_t enc_A = as->Te;
                const float *enc_hc = as->hc, *enc_hb = as->hb;
                if (as->cpu) {
                    const size_t fbytes = (size_t)as->T0 * m->n_mels * sizeof(float);
                    if (co_grow((void **)&c->feat, &c->feat_cap, fbytes)) {
                        rc = -1;
                        break;
                    }
                    memcpy(c->feat, as->feat, fbytes);
                    const double t0 = pk_os_now();
                    if (co_encode(c, as->T0)) {
                        rc = -1;
                        break;
                    }
                    c->times.encoder += pk_os_now() - t0;
                    enc_x = c->x;
                    enc_A = c->A;
                    enc_hc = c->hc;
                    enc_hb = c->hb;
                }
                if (enc_A > 0) {
                    if (w->has_align && co_slot_save_taps(ds, enc_hc, enc_hb, enc_A, m->d_model)) {
                        rc = -1;
                        break;
                    }
                    const double t0 = pk_os_now();
                    if (co_slot_cross(c, ds, enc_x, enc_A)) {
                        rc = -1;
                        break;
                    }
                    c->times.cross += pk_os_now() - t0;
                    if (co_slot_prefill(c, ds, prompt, CO_PROMPT)) {
                        rc = -1;
                        break;
                    }
                    ds->state = 1;
                } else {
                    ds->state = 2;
                }
            } else {
                ds->state = 2;
            }
            n_used++;
        }
        if (rc)
            break;

        /* 3. Step all active decoder slots together in one batched pass. */
        co_slot *act[CO_BATCH_MAX];
        uint32_t nact = 0;
        for (int k = 0; k < B; k++)
            if (dec_slots[k].state == 1)
                act[nact++] = &dec_slots[k];
        if (nact > 0) {
            if (co_slots_step(c, act, nact, w->max_tokens - CO_PROMPT)) {
                rc = -1;
                break;
            }
            for (uint32_t k = 0; k < nact; k++)
                if (!act[k]->active)
                    act[k]->state = 2;
        }

        /* 4. Align and deliver consecutive completed chunks in order. */
        while ((!eof || next_emit < total_n) && !rc) {
            int found = -1;
            for (int k = 0; k < B; k++)
                if (dec_slots[k].state == 2 && dec_slots[k].chunk_idx == next_emit) {
                    found = k;
                    break;
                }
            if (found < 0)
                break;
            co_slot *ds = &dec_slots[found];
            const pk_ftok *toks;
            const pk_cohere_word *words;
            const long nw = co_align_slot(c, ds, o, &toks, &words);
            if (nw < 0) {
                rc = -1;
                break;
            }
            rc = fn(arg, next_emit, ds->seg, ds->ids, (long)ds->n_ids, toks, words, nw);
            ds->state = 0;
            n_used--;
            next_emit++;
        }
    }

    for (size_t j = ane_taken; j < ane_sent; j++)
        dispatch_semaphore_wait(ane_slots[j % (size_t)n_ane].done, DISPATCH_TIME_FOREVER);
    for (int k = 0; k < n_ane; k++) {
        co_free(ane_slots[k].feat), co_free(ane_slots[k].x), co_free(ane_slots[k].hc), co_free(ane_slots[k].hb);
        dispatch_release(ane_slots[k].done);
    }
    free(pcm);
    return rc;
}
#endif

/* Batched GPU encoder overlapped with continuous-batching CPU decoder:
 * a single background thread (c->gpu_pool) encodes up to max_gb (<= 4) chunks
 * per Vulkan submit while all c->nth CPU cores decode up to B (<= 16 nano /
 * 8 2B) active chunks in lockstep. Chunks join the decoder batch as soon as
 * their GPU batch completes and emit in order upon EOS. */
typedef struct {
    pk_gpu_cohere *gpu;
    int has_align;
    uint32_t B;
    size_t chunk_idx[PK_GPU_ASR_MAX_BATCH];
    pk_seg seg[PK_GPU_ASR_MAX_BATCH];
    uint32_t T0[PK_GPU_ASR_MAX_BATCH];
    uint32_t Te[PK_GPU_ASR_MAX_BATCH];
    float *feat[PK_GPU_ASR_MAX_BATCH];
    float *x[PK_GPU_ASR_MAX_BATCH];
    float *hc[PK_GPU_ASR_MAX_BATCH];
    float *hb[PK_GPU_ASR_MAX_BATCH];
    size_t feat_cap[PK_GPU_ASR_MAX_BATCH];
    size_t x_cap[PK_GPU_ASR_MAX_BATCH];
    size_t tap_cap[PK_GPU_ASR_MAX_BATCH];
    int failed;
    _Atomic int done;
} co_gpu_batch;

static void co_gpu_batch_free(co_gpu_batch *b) {
    for (int k = 0; k < PK_GPU_ASR_MAX_BATCH; k++) {
        co_free(b->feat[k]);
        co_free(b->x[k]);
        co_free(b->hc[k]);
        co_free(b->hb[k]);
    }
}

static void co_gpu_gb_free(void *p) {
    if (!p)
        return;
    co_gpu_batch *gb = p;
    co_gpu_batch_free(&gb[0]);
    co_gpu_batch_free(&gb[1]);
    free(gb);
}

static void co_gpu_batch_run(void *arg) {
    co_gpu_batch *b = arg;
    if (b->B == 1u && b->T0[0] == 0u) {
        b->Te[0] = 0u;
        b->failed = 0;
    } else {
        const float *feats[PK_GPU_ASR_MAX_BATCH] = { 0 };
        for (uint32_t k = 0; k < b->B; k++)
            feats[k] = b->feat[k];
        if (pk_gpu_cohere_encode_batch(b->gpu, b->B, feats, b->T0, b->x,
                                       b->has_align ? b->hc : NULL,
                                       b->has_align ? b->hb : NULL, b->Te) != 0)
            b->failed = 1;
    }
    atomic_store_explicit(&b->done, 1, memory_order_release);
}

static int co_gpu_batch_max(const pk_cohere *c, int B) {
    int gb = pk_env_int("PIQUITO_GPU_BATCH", 0);
    if (!gb) {
        pk_gpu_info gi;
        pk_cohere_gpu(c, &gi);
        /* as asr.c's gpu_batch_max, for a compact unified GPU */
        gb = (strstr(gi.driver, "unified)") != NULL && gi.gpu_gmac < 4000.0) ? 1 : PK_GPU_ASR_MAX_BATCH;
    }
    if (gb < 1)
        gb = 1;
    if (gb > PK_GPU_ASR_MAX_BATCH)
        gb = PK_GPU_ASR_MAX_BATCH;
    if (gb > B)
        gb = B;
    return gb;
}

static uint32_t co_gpu_pick_batch(const pk_model *m, const pk_seg *segs, size_t n, size_t at,
                                  int max_gb, uint32_t *T0s) {
    const uint32_t t0 = (uint32_t)pk_mel_frames(m, (size_t)(segs[at].end - segs[at].start));
    T0s[0] = t0;
    if (t0 == 0)
        return 1;
    uint32_t tmin = t0, tmax = t0, nb = 1;
    while ((int)nb < max_gb && at + nb < n) {
        const uint32_t tk = (uint32_t)pk_mel_frames(m, (size_t)(segs[at + nb].end - segs[at + nb].start));
        if (tk == 0)
            break;
        const uint32_t nmin = tk < tmin ? tk : tmin;
        const uint32_t nmax = tk > tmax ? tk : tmax;
        if (nmin * 3u < nmax)
            break;
        T0s[nb++] = tk;
        tmin = nmin;
        tmax = nmax;
    }
    return nb;
}

static int co_gpu_launch(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                         size_t *gpu_sent, int max_gb, float *pcm, size_t longest,
                         co_gpu_batch *b) {
    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    const size_t at = *gpu_sent;
    b->B = co_gpu_pick_batch(m, segs, n, at, max_gb, b->T0);
    b->gpu = c->gpu;
    b->has_align = w->has_align;
    b->failed = 0;
    atomic_store_explicit(&b->done, 0, memory_order_relaxed);
    for (uint32_t k = 0; k < b->B; k++) {
        const pk_seg seg = segs[at + k];
        const size_t cn = (size_t)(seg.end - seg.start);
        b->chunk_idx[k] = at + k;
        b->seg[k] = seg;
        b->Te[k] = 0;
        if (cn > (size_t)CO_MAX_CHUNK_S * m->sample_rate || cn > longest || pk_audio_read(x, seg.start, pcm, cn))
            return -1;
        const double t0 = pk_os_now();
        const long T = co_mel(c, pcm, cn);
        c->times.mel += pk_os_now() - t0;
        if (T < 0)
            return -1;
        b->T0[k] = (uint32_t)T;
        if (T == 0)
            continue;
        const uint32_t T3 = pk_enc_frames((uint32_t)T);
        const size_t fbytes = (size_t)T * m->n_mels * sizeof(float);
        const size_t xbytes = (size_t)T3 * m->d_model * sizeof(float);
        if (co_grow((void **)&b->feat[k], &b->feat_cap[k], fbytes))
            return -1;
        memcpy(b->feat[k], c->feat, fbytes);
        if (xbytes > b->x_cap[k]) {
            float *nx = co_alloc(xbytes);
            if (!nx)
                return -1;
            co_free(b->x[k]);
            b->x[k] = nx;
            b->x_cap[k] = xbytes;
        }
        if (w->has_align && xbytes > b->tap_cap[k]) {
            float *nhc = co_alloc(xbytes);
            float *nhb = co_alloc(xbytes);
            if (!nhc || !nhb) {
                co_free(nhc), co_free(nhb);
                return -1;
            }
            co_free(b->hc[k]), co_free(b->hb[k]);
            b->hc[k] = nhc;
            b->hb[k] = nhb;
            b->tap_cap[k] = xbytes;
        }
    }
    *gpu_sent += b->B;
    pk_pool_aside(c->gpu_pool, co_gpu_batch_run, b);
    return 0;
}

static int co_gpu_recover_slots_cpu(pk_cohere *c, co_slot *dec_slots, int B, const uint32_t *prompt) {
    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    for (int k = 0; k < B; k++) {
        co_slot *ds = &dec_slots[k];
        if (ds->state != 1)
            continue;
        if (ds->T0 == 0) {
            ds->state = 2;
            ds->active = 0;
            continue;
        }
        const size_t fbytes = (size_t)ds->T0 * m->n_mels * sizeof(float);
        if (co_grow((void **)&c->feat, &c->feat_cap, fbytes))
            return -1;
        memcpy(c->feat, ds->feat, fbytes);
        const double et0 = pk_os_now();
        if (co_encode(c, ds->T0))
            return -1;
        c->times.encoder += pk_os_now() - et0;
        if (w->has_align && co_slot_save_taps(ds, c->hc, c->hb, c->A, m->d_model))
            return -1;
        const double ct0 = pk_os_now();
        if (co_slot_cross(c, ds, c->x, c->A))
            return -1;
        c->times.cross += pk_os_now() - ct0;
        if (co_slot_prefill(c, ds, prompt, CO_PROMPT))
            return -1;
        ds->state = 1;
    }
    return 0;
}

static int co_gpu_admit_swap(pk_cohere *c, co_slot *ds, uint32_t slot_id, int *gpu_dec,
                             co_gpu_batch *ready, uint32_t j,
                             const float *enc_x, uint32_t enc_A,
                             const float *enc_hc, const float *enc_hb, int can_swap,
                             const uint32_t *prompt) {
    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    const uint32_t T0 = ready->T0[j];
    ds->chunk_idx = ready->chunk_idx[j];
    ds->seg = ready->seg[j];
    ds->A = 0;
    ds->n_ids = 0;
    ds->active = 0;
    ds->T0 = T0;
    if (T0 > 0) {
        if (can_swap) {
            float *tf = ds->feat; size_t tc = ds->feat_cap;
            ds->feat = ready->feat[j]; ds->feat_cap = ready->feat_cap[j];
            ready->feat[j] = tf; ready->feat_cap[j] = tc;
        } else if (co_slot_save_feat(ds, ready->feat[j], T0, m->n_mels)) {
            return -1;
        }
    }
    if (T0 > 0 && enc_A > 0) {
        if (w->has_align) {
            if (can_swap) {
                float *thc = ds->hc, *thb = ds->hb; size_t tc = ds->tap_cap;
                ds->hc = ready->hc[j]; ds->hb = ready->hb[j]; ds->tap_cap = ready->tap_cap[j];
                ready->hc[j] = thc; ready->hb[j] = thb; ready->tap_cap[j] = tc;
            } else if (co_slot_save_taps(ds, enc_hc, enc_hb, enc_A, m->d_model)) {
                return -1;
            }
        }
        if (*gpu_dec && c->gpu) {
            if (co_grow((void **)&ds->ids, &ds->ids_cap, (w->max_tokens + 1) * sizeof *ds->ids))
                return -1;
            const double t0 = pk_os_now();
            uint32_t first_tok = 0;
            if (pk_gpu_cohere_decode_admit(c->gpu, slot_id, enc_x, enc_A, prompt, CO_PROMPT, &first_tok) == 0) {
                c->times.prefill += pk_os_now() - t0;
                ds->A = enc_A;
                ds->next_tok = first_tok;
                ds->pos = CO_PROMPT;
                ds->n_ids = 0;
                ds->active = 1;
                ds->state = 1;
                return 0;
            }
            /* GPU admit failed: signal caller to tear down GPU decode & recover */
            *gpu_dec = -1;
        }
        const double t0 = pk_os_now();
        if (co_slot_cross(c, ds, enc_x, enc_A))
            return -1;
        c->times.cross += pk_os_now() - t0;
        if (co_slot_prefill(c, ds, prompt, CO_PROMPT))
            return -1;
        ds->state = 1;
    } else {
        ds->state = 2;
    }
    return 0;
}

static int co_gpu_admit_chunk(pk_cohere *c, co_slot *ds, size_t chunk_i, pk_seg seg,
                              const float *feat, uint32_t T0, const float *enc_x, uint32_t enc_A,
                              const float *enc_hc, const float *enc_hb, const uint32_t *prompt) {
    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    ds->chunk_idx = chunk_i;
    ds->seg = seg;
    ds->A = 0;
    ds->n_ids = 0;
    ds->active = 0;
    if (co_slot_save_feat(ds, feat, T0, m->n_mels))
        return -1;
    if (T0 > 0 && enc_A > 0) {
        if (w->has_align && co_slot_save_taps(ds, enc_hc, enc_hb, enc_A, m->d_model))
            return -1;
        const double t0 = pk_os_now();
        if (co_slot_cross(c, ds, enc_x, enc_A))
            return -1;
        c->times.cross += pk_os_now() - t0;
        if (co_slot_prefill(c, ds, prompt, CO_PROMPT))
            return -1;
        ds->state = 1;
    } else {
        ds->state = 2;
    }
    return 0;
}

static int co_run_chunks_gpu(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                             const pk_cohere_opts *o, int B, co_chunk_done_fn fn, void *arg) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    /* Continuous batching on GPU benefits from a larger decoder slot pool on 2B
     * so incoming GPU batches don't wait for older slots to retire. With a GPU
     * decoder, up to 16 slots fit easily in VRAM and amortize decoder weights.
     * On unified Vulkan APUs (e.g. Strix Halo 2B), short clips (< 4 chunks)
     * cannot fill a large decode batch and run faster overlapping GPU encode
     * with CPU decode (gpu/CLIMB.md, 2026-12-16). */
    int is_vk_unified = 0;
    if (c->gpu) {
        pk_gpu_info gi;
        pk_cohere_gpu(c, &gi);
        is_vk_unified = (!strcmp(gi.api, "vulkan") && strstr(gi.driver, "unified)") != NULL);
    }
    const int has_gpu_dec = c->gpu && pk_gpu_cohere_has_decoder(c->gpu)
                            && (!is_vk_unified || n >= 4);
    if (!pk_env_int("PIQUITO_COHERE_BATCH", 0)) {
        int want_b = has_gpu_dec ? (n < CO_BATCH_MAX ? (int)n : CO_BATCH_MAX)
                                 : (c->w->dec_layers > 4 ? (n < 12 ? (int)n : 12) : B);
        if (want_b > B)
            B = want_b;
    }
    if (!c->gpu_pool && !(c->gpu_pool = pk_pool_new(2)))
        return -1;
    if (!c->gpu_gb && !(c->gpu_gb = calloc(2, sizeof(co_gpu_batch))))
        return -1;
    co_gpu_batch *gb = c->gpu_gb;
    const int has_bg = pk_pool_threads(c->gpu_pool) >= 2;
    const int max_gb = co_gpu_batch_max(c, B);
    /* First GPU batch uses <= 2 chunks to halve cold-start pipeline fill latency
     * when overlapping with CPU decode; with a GPU decoder, use full max_gb and
     * fill the decoder batch before stepping so decode runs at peak B=16 without
     * thrashing SMs against concurrent encoder batches. */
    const int first_gb = (has_gpu_dec || max_gb <= 2) ? max_gb : 2;
    size_t longest = 1;
    uint32_t max_A = 0;
    for (size_t i = 0; i < n; i++) {
        const size_t cn = (size_t)(segs[i].end - segs[i].start);
        if (cn > longest)
            longest = cn;
        const uint32_t a = pk_enc_frames((uint32_t)pk_mel_frames(c->m, cn));
        if (a > max_A)
            max_A = a;
    }
    int gpu_dec = 0;
    if (has_gpu_dec && max_A > 0 && pk_gpu_cohere_decode_setup(c->gpu, (uint32_t)B, max_A) == 0)
        gpu_dec = 1;
    /* With a GPU decoder, fill the decoder batch before stepping so decode runs
     * at peak B=16 without thrashing SMs against concurrent encoder batches. */
    const int min_batch = gpu_dec ? B
                        : ((B >= 2 && n >= 4) ? (max_gb < 2 ? (B < 4 ? B : 4) : 2) : 1);
    float *pcm = malloc(longest * sizeof *pcm);
    if (!pcm)
        return -1;
    co_slot *dec_slots = co_ensure_slots(c, B);
    if (!dec_slots) {
        free(pcm);
        return -1;
    }

    /* Cross projections on the CPU can favor a different width
     * from decoding alongside the GPU. Where measured, use the
     * fast cores for both. Preserve the CPU path's tuning for a
     * later run, including after a device failure or cancellation. */
    const int fast = max_gb == 1 && pk_gpu_cohere_fast_cpu(c->gpu, c->fast_nth, c->nth);
    const int save_wide = c->wide, save_dec = c->dec_wide, save_tune = c->tune_hybrid;
    if (fast) {
        c->wide = c->dec_wide = c->fast_nth;
        c->tune_hybrid = 0;
        pk_pool_set_active(c->pool, c->wide);
    }

    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    size_t gpu_sent = 0, next_emit = 0;
    int in_slot = 0, gpu_inflight = 0, n_used = 0, rc = 0;

    while (next_emit < n && !rc) {
        /* 1. Keep GPU batch in flight while chunks remain and GPU is active. */
        if (!gpu_inflight && gpu_sent < n && c->gpu) {
            const int want_gb = gpu_sent == 0 ? first_gb : max_gb;
            if (co_gpu_launch(c, x, segs, n, &gpu_sent, want_gb, pcm, longest, &gb[in_slot])) {
                rc = -1;
                break;
            }
            gpu_inflight = 1;
        }

        /* 2. Admit finished GPU batches into free decoder slots (blocking when
         *    nothing is decoding, or until min_batch chunks are ready). */
        while (gpu_inflight && !rc) {
            int nact = 0;
            for (int k = 0; k < B; k++)
                nact += dec_slots[k].state == 1;
            if (n_used + (int)gb[in_slot].B > B)
                break;
            const int need_wait = (nact == 0 && n_used == 0) || (nact < min_batch);
            const int ready_now = has_bg
                                  && atomic_load_explicit(&gb[in_slot].done, memory_order_acquire);
            if (!need_wait && !ready_now)
                break;

            const double t0 = pk_os_now();
            pk_pool_join(c->gpu_pool);
            c->times.encoder += pk_os_now() - t0;
            gpu_inflight = 0;
            co_gpu_batch *ready = &gb[in_slot];
            in_slot ^= 1;

            if (ready->failed) {
                pk_cohere_drop_gpu(c, "GPU encode failed");
                if (gpu_dec) {
                    gpu_dec = 0;
                    if (co_gpu_recover_slots_cpu(c, dec_slots, B, prompt)) {
                        rc = -1;
                        break;
                    }
                }
            } else if (gpu_sent < n && c->gpu) {
                if (co_gpu_launch(c, x, segs, n, &gpu_sent, max_gb, pcm, longest, &gb[in_slot])) {
                    rc = -1;
                    break;
                }
                gpu_inflight = 1;
            }

            for (uint32_t j = 0; j < ready->B && !rc; j++) {
                int di = -1;
                for (int k = 0; k < B; k++)
                    if (dec_slots[k].state == 0) {
                        di = k;
                        break;
                    }
                const float *ex = ready->x[j], *ehc = ready->hc[j], *ehb = ready->hb[j];
                uint32_t eA = ready->Te[j];
                int can_swap = !ready->failed;
                if (ready->failed && ready->T0[j] > 0) {
                    const size_t fbytes = (size_t)ready->T0[j] * m->n_mels * sizeof(float);
                    if (co_grow((void **)&c->feat, &c->feat_cap, fbytes)) {
                        rc = -1;
                        break;
                    }
                    memcpy(c->feat, ready->feat[j], fbytes);
                    const double et0 = pk_os_now();
                    if (co_encode(c, ready->T0[j])) {
                        rc = -1;
                        break;
                    }
                    c->times.encoder += pk_os_now() - et0;
                    ex = c->x;
                    eA = c->A;
                    ehc = c->hc;
                    ehb = c->hb;
                    can_swap = 0;
                }
                if (co_gpu_admit_swap(c, &dec_slots[di], (uint32_t)di, &gpu_dec, ready, j,
                                      ex, eA, ehc, ehb, can_swap, prompt)) {
                    rc = -1;
                    break;
                }
                if (gpu_dec < 0) {
                    if (gpu_inflight) {
                        pk_pool_join(c->gpu_pool);
                        gpu_inflight = 0;
                        gpu_sent -= gb[in_slot].B;
                    }
                    pk_cohere_drop_gpu(c, "GPU decode failed");
                    gpu_dec = 0;
                    /* Recover any earlier GPU-admitted active slots (skip di, already admitted on CPU). */
                    dec_slots[di].state = 0;
                    if (co_gpu_recover_slots_cpu(c, dec_slots, B, prompt)) {
                        rc = -1;
                        break;
                    }
                    dec_slots[di].state = 1;
                }
                n_used++;
            }
        }
        if (rc)
            break;

        if (!gpu_inflight && !c->gpu && gpu_sent < n && n_used < B) {
            /* CPU fallback path if GPU failed mid-recording. */
            const size_t chunk_i = gpu_sent++;
            const pk_seg seg = segs[chunk_i];
            const size_t cn = (size_t)(seg.end - seg.start);
            if (cn > (size_t)CO_MAX_CHUNK_S * m->sample_rate || pk_audio_read(x, seg.start, pcm, cn)) {
                rc = -1;
                break;
            }
            double t0 = pk_os_now();
            const long T = co_mel(c, pcm, cn);
            c->times.mel += pk_os_now() - t0;
            if (T < 0) {
                rc = -1;
                break;
            }
            c->A = 0;
            if (T > 0) {
                t0 = pk_os_now();
                if (co_encode(c, (uint32_t)T)) {
                    rc = -1;
                    break;
                }
                c->times.encoder += pk_os_now() - t0;
            }
            int di = -1;
            for (int k = 0; k < B; k++)
                if (dec_slots[k].state == 0) {
                    di = k;
                    break;
                }
            if (co_gpu_admit_chunk(c, &dec_slots[di], chunk_i, seg, c->feat, (uint32_t)T,
                                   c->x, c->A, c->hc, c->hb, prompt)) {
                rc = -1;
                break;
            }
            n_used++;
        }

        /* 3. Step all active decoder slots together in lockstep. */
        co_slot *act[CO_BATCH_MAX];
        uint32_t act_ids[CO_BATCH_MAX];
        uint32_t nact_now = 0;
        for (int k = 0; k < B; k++)
            if (dec_slots[k].state == 1) {
                act[nact_now] = &dec_slots[k];
                act_ids[nact_now] = (uint32_t)k;
                nact_now++;
            }
        if (nact_now > 0) {
            if (gpu_dec && c->gpu) {
                const size_t max_new = w->max_tokens - CO_PROMPT;
                uint32_t run_slots[CO_BATCH_MAX], run_in[CO_BATCH_MAX], run_pos[CO_BATCH_MAX], run_out[CO_BATCH_MAX];
                co_slot *run_ptr[CO_BATCH_MAX];
                uint32_t nrun = 0;
                for (uint32_t k = 0; k < nact_now; k++) {
                    co_slot *s = act[k];
                    if (!s->active) continue;
                    if (s->next_tok == w->tok_eos || s->n_ids == max_new) {
                        s->active = 0;
                        s->state = 2;
                        continue;
                    }
                    s->ids[s->n_ids++] = s->next_tok;
                    run_ptr[nrun] = s;
                    run_slots[nrun] = act_ids[k];
                    run_in[nrun] = s->next_tok;
                    run_pos[nrun] = (uint32_t)s->pos;
                    nrun++;
                }
                if (nrun > 0) {
                    const double dt0 = pk_os_now();
                    if (pk_gpu_cohere_decode_step(c->gpu, nrun, run_slots, run_in, run_pos, run_out) == 0) {
                        c->times.generate += pk_os_now() - dt0;
                        c->times.tokens += nrun;
                        for (uint32_t k = 0; k < nrun; k++) {
                            run_ptr[k]->pos++;
                            run_ptr[k]->next_tok = run_out[k];
                        }
                    } else {
                        if (gpu_inflight) {
                            pk_pool_join(c->gpu_pool);
                            gpu_inflight = 0;
                            gpu_sent -= gb[in_slot].B;
                        }
                        pk_cohere_drop_gpu(c, "GPU decode failed");
                        gpu_dec = 0;
                        if (co_gpu_recover_slots_cpu(c, dec_slots, B, prompt)) {
                            rc = -1;
                            break;
                        }
                    }
                }
            } else {
                if (co_slots_step(c, act, nact_now, w->max_tokens - CO_PROMPT)) {
                    rc = -1;
                    break;
                }
                for (uint32_t k = 0; k < nact_now; k++)
                    if (!act[k]->active)
                        act[k]->state = 2;
            }
        }

        /* 4. Align and emit consecutive completed chunks in order. */
        while (next_emit < n && !rc) {
            int found = -1;
            for (int k = 0; k < B; k++)
                if (dec_slots[k].state == 2 && dec_slots[k].chunk_idx == next_emit) {
                    found = k;
                    break;
                }
            if (found < 0)
                break;
            co_slot *ds = &dec_slots[found];
            const pk_ftok *toks;
            const pk_cohere_word *words;
            const long nw = co_align_slot(c, ds, o, &toks, &words);
            if (nw < 0) {
                rc = -1;
                break;
            }
            rc = fn(arg, next_emit, ds->seg, ds->ids, (long)ds->n_ids, toks, words, nw);
            ds->state = 0;
            n_used--;
            next_emit++;
        }
    }

    if (gpu_inflight)
        pk_pool_join(c->gpu_pool);
    if (fast) {
        c->wide = save_wide;
        c->dec_wide = save_dec;
        c->tune_hybrid = save_tune;
        pk_pool_set_active(c->pool, c->wide);
    }
    free(pcm);
    return rc;
}

/* When the queue holds just one chunk per lane, extras should go
 * to the lanes with most audio per worker. Two workers per lane
 * are guaranteed by co_lanes_pick and half the pool fits in each
 * helper (co_lanes_ready). For more chunks, let the queue balance
 * the work. On a 12900HK, test.wav's 28.6, 28.8 and 2.3 s chunks
 * get 6, 6 and 2 workers (backend/avx2/CLIMB.md, 2026-12-11). */
static void co_lane_shares(int *share, int total, int L, const pk_seg *segs, size_t nb) {
    if (nb != (size_t)L || L == 2) {
        for (int j = 0; j < L; j++)
            share[j] = total / L + (j < total % L);
        return;
    }
    for (int j = 0; j < L; j++)
        share[j] = 2;
    const int cap = (total + 1) / 2;
    for (int t = 2 * L; t < total; t++) {
        int next = 0;
        double longest = -1.0;
        for (int j = 0; j < L; j++) {
            const double load = (double)(segs[j].end - segs[j].start) / share[j];
            if (share[j] < cap && load > longest) {
                longest = load;
                next = j;
            }
        }
        share[next]++;
    }
}

#ifdef PK_WIN_PAGES
/* With one chunk per team the slowest sets the finish. Lending
 * from the first of 28 and 11 s cost 4% on a Ryzen AI 9 365
 * (Cohere 2B, backend/avx2/CLIMB.md, 2026-12-12). Pick the
 * least audio per remaining worker. With a queue keep the first
 * team. pk_pages_begin also skips a team too small to lend. */
static size_t co_lender(const int *share, int L, const pk_seg *segs, size_t nb) {
    if (nb != (size_t)L)
        return 0;
    size_t lane = 0;
    double least = 0.0;
    for (int j = 0; j < L; j++) {
        if (share[j] <= 2)
            continue;
        const double load = (double)(segs[j].end - segs[j].start) / (share[j] - 1);
        if (!least || load < least) {
            least = load;
            lane = (size_t)j;
        }
    }
    return lane;
}
#endif

static int co_lanes_pick(const pk_cohere *c, size_t nb) {
    /* Only the main lane can compare a GPU encode with the CPU.
     * Helpers run on CPU alone and would skip their chunks' checks.
     * A normal GPU run takes co_run_chunks_gpu instead. */
    if (c->gpu && pk_env_on("PIQUITO_GPU_CHECK"))
        return 1;
    int L = pk_env_int("PIQUITO_COHERE_LANES", 0);
    if (L <= 0) {
        if (c->nth >= 12)
            L = CO_LANES_MAX;
        else if (c->fast_nth < c->nth && c->nth >= 10)
            L = 2;
        else
            L = 1;
    }
    if (L > CO_LANES_MAX)
        L = CO_LANES_MAX;
    if ((size_t)L > nb)
        L = (int)nb;
    if (L > c->nth / 2)
        L = c->nth / 2;
    return L < 1 ? 1 : L;
}

/* A group of chunks for the encoder lanes: chunk first + k is segs[k],
 * into slot dst[k] */
typedef struct {
    pk_cohere *c;
    const pk_audio *x;
    const pk_seg *segs;
    co_slot **dst;
    const uint32_t *prompt;
    float *pcm_all;
    size_t longest, first, nb;
#ifdef PK_WIN_PAGES
    size_t lender;
#endif
    pk_lock *io_lock;
    _Atomic size_t next;
    _Atomic int failed;
    double mel_t[CO_LANES_MAX], enc_t[CO_LANES_MAX], cross_t[CO_LANES_MAX], pre_t[CO_LANES_MAX];
} co_lane_enc_job;

static int co_encode_one_slot(pk_cohere *lane, const pk_audio *x, pk_lock *io_lock, pk_seg seg,
                              size_t chunk_idx, co_slot *s, const uint32_t *prompt, float *pcm,
                              double *t_mel, double *t_enc, double *t_cross, double *t_pre,
                              pk_cohere *owner) {
    const pk_model *m = lane->m;
    const pk_coherew *w = lane->w;
    const size_t cn = (size_t)(seg.end - seg.start);
    s->chunk_idx = chunk_idx;
    s->seg = seg;
    s->A = 0;
    s->n_ids = 0;
    s->active = 0;
    if (cn > (size_t)CO_MAX_CHUNK_S * m->sample_rate)
        return -1;
    if (io_lock)
        pk_lock_take(io_lock);
    const int rrc = pk_audio_read(x, seg.start, pcm, cn);
    if (io_lock)
        pk_lock_give(io_lock);
    if (rrc)
        return -1;
    double t0 = pk_os_now();
    const long T = co_mel(lane, pcm, cn);
    *t_mel += pk_os_now() - t0;
    if (T < 0 || co_slot_save_feat(s, lane->feat, (uint32_t)T, m->n_mels))
        return -1;
    lane->T = (uint32_t)T;
    if (T == 0)
        return 0;
    t0 = pk_os_now();
    if (co_encode_chunk(lane, (uint32_t)T, owner, 0))
        return -1;
    *t_enc += pk_os_now() - t0;
    if (!lane->A)
        return 0;
    if (w->has_align && co_slot_save_taps(s, lane->hc, lane->hb, lane->A, m->d_model))
        return -1;
    t0 = pk_os_now();
    if (co_slot_cross(lane, s, lane->x, lane->A))
        return -1;
    *t_cross += pk_os_now() - t0;
    const double pre_before = lane->times.prefill;
    if (co_slot_prefill(lane, s, prompt, CO_PROMPT))
        return -1;
    *t_pre += lane->times.prefill - pre_before;
    return 0;
}

static void co_enc_lane_item(void *arg, int it, int th) {
    (void)th;
    co_lane_enc_job *j = arg;
    pk_cohere *lane = it == 0 ? j->c : j->c->lanes[it];
    float *pcm = j->pcm_all + (size_t)it * j->longest;
    /* The first L chunks go to the lanes sized for them. */
    for (size_t k = (size_t)it; k < j->nb;
         k = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) {
        if (atomic_load_explicit(&j->failed, memory_order_relaxed))
            break;
        pk_cohere *owner = NULL;
#ifdef PK_WIN_PAGES
        if (j->first + k == j->lender)
            owner = j->c;
#endif
        if (co_encode_one_slot(lane, j->x, j->io_lock, j->segs[k], j->first + k,
                               j->dst[k], j->prompt, pcm,
                               &j->mel_t[it], &j->enc_t[it], &j->cross_t[it], &j->pre_t[it], owner)) {
            atomic_store_explicit(&j->failed, 1, memory_order_relaxed);
            break;
        }
    }
}

static int co_lanes_ready(pk_cohere *c, int L) {
    if (!c->lane_drive && !(c->lane_drive = pk_pool_new(CO_LANES_MAX)))
        return 1;
    const int cap = (c->nth + 1) / 2;
    for (int j = 1; j < L; j++) {
        if (!c->lanes[j]) {
            c->lanes[j] = pk_cohere_new(c->m, cap > 0 ? cap : 1);
            if (!c->lanes[j])
                return j;
            c->lanes[j]->gpu_mode = PK_GPU_MODE_OFF;
            c->lanes[j]->gpu_tried = 1;
        }
    }
    return L;
}

/* A small batch can be over before a long trial pays for itself.
 * Time real decoder steps. After one warmup on the fast cores,
 * keep the quicker of two more as the time to beat. All cores
 * must beat that by 10% twice. Stop at the first miss and on a
 * change of stream count. On the 12900HK an early average
 * chose 14 workers even when six finished decoding 18% sooner
 * (backend/avx2/CLIMB.md, 2026-12-12). */
typedef struct {
    int step;
    size_t streams;
    double fast;
} co_trial;

static void co_try_width(pk_cohere *c, co_trial *t, size_t streams, double dt) {
    /* Leave the large comparison alone once it has timed even
     * one side of a pair. Its warmups can still be the last
     * steps with enough streams to start it. */
    if (c->dec_pairs || c->dec_race_nrun) {
        t->step = 0;
        return;
    }
    if (streams >= CO_DEC_RACE_MIN)
        return;
    const int i = t->step++;
    if (streams <= 1 || (i > 1 && streams != t->streams) || !(dt > 0.0)) {
        c->wide = c->fast_nth;
        t->step = 0;
    } else if (i == 1) {
        t->streams = streams;
    } else if (i == 2) {
        t->fast = dt;
    } else if (i == 3) {
        if (dt < t->fast)
            t->fast = dt;
        c->wide = c->nth;
    } else if (dt >= 0.90 * t->fast) {
        c->wide = c->fast_nth;
        t->step = 0;
    } else if (i == 5) {
        t->step = 0;    /* both steps won, stay wide for this recording */
    }
}

/* Encode a group of ng chunks (chunk first + k is grp[k]) into the slots
 * dst[k]: their features, encoder, cross keys and prompt. With G >= 2 lanes
 * and two or more chunks, all c->nth threads are shared among independent
 * lanes that pull chunks from an atomic queue: no cross-CCD or hybrid-core
 * barrier stalls (GB10's 20 threads encoded in 2.910 s on one lane and
 * 1.658 s on four, backend/neon-dp/CLIMB.md, 2026-12-09). Alone, a chunk
 * is encoded on the encoder's own width, c->wide, whatever width the
 * decoder's last step left the pool at. Sets *lanes when the lanes ran. */
static int co_admit(pk_cohere *c, const pk_audio *x, const pk_seg *grp, int ng, size_t first,
                    co_slot **dst, const uint32_t *prompt, float *pcm_all, size_t longest, int G,
                    pk_lock *io_lock, int *lanes) {
    int L = ng >= 2 && G >= 2 ? co_lanes_pick(c, (size_t)ng) : 1;
    if (L > G)
        L = G;
    if (L > 1) {
        const int save_wide = c->wide, save_dec = c->dec_wide;
        const double pre0 = c->times.prefill;
        c->tune_hybrid = 0;
        int share[CO_LANES_MAX];
        co_lane_shares(share, c->nth, L, grp, (size_t)ng);
        for (int j = 0; j < L; j++) {
            pk_cohere *ln = j == 0 ? c : c->lanes[j];
            ln->wide = share[j];
            ln->dec_wide = share[j];
            pk_pool_set_active(ln->pool, share[j]);
        }
        co_lane_enc_job ej = {
            .c = c, .x = x, .segs = grp, .dst = dst, .prompt = prompt,
            .pcm_all = pcm_all, .longest = longest, .first = first, .nb = (size_t)ng,
            .io_lock = io_lock,
        };
#ifdef PK_WIN_PAGES
        ej.lender = SIZE_MAX;
        if (!first && !c->pages.map)
            ej.lender = co_lender(share, L, grp, (size_t)ng);
#endif
        atomic_init(&ej.next, (size_t)L);
        atomic_init(&ej.failed, 0);
        const double wt0 = pk_os_now();
        pk_pool_set_active(c->lane_drive, L);
        pk_pool_run(c->lane_drive, co_enc_lane_item, &ej, L);
        const double wall = pk_os_now() - wt0;
        c->wide = save_wide;
        c->dec_wide = save_dec;
        c->tune_hybrid = 0; /* multi-lane CPU encoder uses all c->nth cores */
        pk_pool_set_active(c->pool, save_wide);
        *lanes = 1;
        if (atomic_load(&ej.failed))
            return -1;
        /* the lanes' stage times, scaled to the wall time they shared */
        double sm = 0, se = 0, sc = 0, sp = 0;
        for (int j = 0; j < L; j++) {
            sm += ej.mel_t[j];
            se += ej.enc_t[j];
            sc += ej.cross_t[j];
            sp += ej.pre_t[j];
        }
        const double tot = sm + se + sc + sp;
        const double scale = tot > 0.0 ? wall / tot : 0.0;
        c->times.mel += sm * scale;
        c->times.encoder += se * scale;
        c->times.cross += sc * scale;
        c->times.prefill = pre0 + sp * scale;
        return 0;
    }
    for (int k = 0; k < ng; k++) {
        const int wide = c->wide ? c->wide : c->nth;
        if (pk_pool_active(c->pool) != wide)
            pk_pool_set_active(c->pool, wide);
        double tm = 0, te = 0, tc = 0, tp = 0;
        if (co_encode_one_slot(c, x, NULL, grp[k], first + (size_t)k, dst[k], prompt, pcm_all,
                               &tm, &te, &tc, &tp, first + (size_t)k == 0 ? c : NULL))
            return -1;
        c->times.mel += tm;
        c->times.encoder += te;
        c->times.cross += tc;
    }
    return 0;
}

/* The CPU's batch, continuous as the Neural Engine's and the GPU's are: up
 * to B chunks decode in lockstep, a chunk takes a slot as soon as one is
 * free, and chunks are aligned and handed over in order, each as soon as it
 * and every chunk before it have ended. Waves of B, encoded together and
 * handed over when the longest had ended, kept the S24's live list still
 * for 11 s at a time (backend/neon-dp/CLIMB.md, 2026-12-16).
 *
 * The chunks are segs[0..n), or src's when src is given: a recording still
 * being read, its longest chunk max_pcm samples. A recording still being
 * read starts with one chunk in flight and adds one with each chunk handed
 * over, up to B, so its first chunk comes out alone and early, as the
 * groups of 1, 2, 4 and 8 chunks before it did. */
static int co_run_chunks_cpu(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                             const co_seg_src *src, pk_pool *vad_pool, size_t max_pcm, size_t first,
                             const pk_cohere_opts *o, int B, co_chunk_done_fn fn, void *arg) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    size_t longest = src && max_pcm ? max_pcm : 1;
    for (size_t i = 0; !src && i < n; i++) {
        const size_t cn = (size_t)(segs[i].end - segs[i].start);
        if (cn > longest)
            longest = cn;
    }
    co_slot *slots = co_ensure_slots(c, B);
    if (!slots)
        return -1;
    int G = B >= 2 ? co_lanes_pick(c, (size_t)B) : 1;
    if (G > 1)
        G = co_lanes_ready(c, G);
    pk_lock *io_lock = G > 1 ? pk_lock_new() : NULL;
    if (!io_lock)
        G = 1;
    float *pcm_all = malloc((size_t)G * longest * sizeof *pcm_all);
    if (!pcm_all && G > 1) {
        G = 1;
        pcm_all = malloc(longest * sizeof *pcm_all);
    }
    if (!pcm_all) {
        if (io_lock)
            pk_lock_free(io_lock);
        return -1;
    }
    /* Without lanes a chunk joins at each step. With lanes a group waits for
     * twice as many free slots as lanes and takes them all: with a chunk a
     * lane, the slowest lane held the others up. GB10's nano took 2.498 s
     * four at a time, 2.464 s eight or more at a time and 2.462 s in waves
     * (backend/neon-dp/CLIMB.md, 2026-12-16). */
    const int least = G > 1 ? 2 * G : 1;
    const pk_coherew *w = c->w;
    /* On single-lane CPUs (1-4 cores, where splitting a dedicated decoder core
     * loses both encoder throughput and batched decode DRAM reuse), stagger
     * admissions across the oldest decoding chunk's remaining tokens for long
     * or streaming runs so chunks arrive steadily instead of in waves. */
    const int stagger = (G == 1 && (src || n > 4));
    const int cap_b = stagger && B > 8 ? 8 : B;
    size_t taken = first, handed = first;   /* chunks admitted, and handed over */
    size_t tok_sum = 0, tok_cnt = 0;
    int gap_steps = 0;
    int eof = !src && first >= n, target = (stagger || src) ? 1 : B, lanes = 0, rc = 0;
    /* A small batch can be over before the decoder's own race of its two
     * widths (CO_DEC_RACE_MIN streams). After the lanes, try the fast cores
     * first. On a GB10 a 2B batch fell from eight streams to five after one
     * step, and ten workers decoded it in 0.25 s against 1.80 s on twenty
     * (backend/neon-dp/CLIMB.md, 2026-12-12). */
    co_trial trial = { 0 };
    int tried = 0, enc_wide = c->wide;
    while (!rc) {
        int busy = 0, decoding = 0;
        for (int k = 0; k < B; k++) {
            busy += slots[k].state != 0;
            decoding += slots[k].state == 1;
        }
        if (eof && !busy)
            break;
        /* 1. Take the next chunks into free slots. */
        const int room = (target < cap_b ? target : cap_b) - busy;
        int can_admit = !eof && room > 0 && (room >= least || !decoding);
        if (can_admit && stagger && decoding > 0) {
            const size_t est = tok_cnt ? (tok_sum / tok_cnt) : 128;
            size_t oldest_idx = SIZE_MAX, oldest_pos = 0;
            for (int k = 0; k < B; k++)
                if (slots[k].state == 1 && slots[k].chunk_idx < oldest_idx) {
                    oldest_idx = slots[k].chunk_idx;
                    oldest_pos = slots[k].n_ids;
                }
            const int rem = oldest_idx != SIZE_MAX && est > oldest_pos ? (int)(est - oldest_pos) : 16;
            int stride = rem / (room + 1);
            if (stride < 8)
                stride = 8;
            if (gap_steps < stride)
                can_admit = 0;
        }
        if (can_admit) {
            const int want = G > 1 ? room : 1;
            pk_seg grp[CO_BATCH_MAX];
            co_slot *dst[CO_BATCH_MAX];
            int ng = 0;
            while (ng < want) {
                const size_t i = taken + (size_t)ng;
                const int got = src ? src->get(src->arg, i, vad_pool, &grp[ng]) : i < n;
                if (got < 0) {
                    rc = got;
                    break;
                }
                if (!got) {
                    eof = 1;
                    break;
                }
                if (!src)
                    grp[ng] = segs[i];
                ng++;
            }
            if (rc)
                break;
            for (int k = 0, j = 0; k < B && j < ng; k++)
                if (slots[k].state == 0)
                    dst[j++] = &slots[k];
            if (ng) {
                /* the encoder's width, not the one a trial gave the decoder */
                const int dec_w = c->wide;
                if (lanes)
                    c->wide = enc_wide;
                if (co_admit(c, x, grp, ng, taken, dst, prompt, pcm_all, longest, G, io_lock, &lanes)) {
                    rc = -1;
                    break;
                }
                enc_wide = c->wide;
                if (tried)
                    c->wide = dec_w;
                for (int j = 0; j < ng; j++)
                    dst[j]->state = dst[j]->active ? 1 : 2;
                taken += (size_t)ng;
                gap_steps = 0;
            }
            if (!src && taken == n)
                eof = 1;
        }
        /* 2. One step of every chunk decoding. */
        co_slot *act[CO_BATCH_MAX];
        uint32_t nact = 0;
        for (int k = 0; k < B; k++)
            if (slots[k].state == 1)
                act[nact++] = &slots[k];
        if (nact) {
            if (lanes && !tried && !c->dec_wide && !c->dec_pairs && !c->dec_race_nrun) {
                c->wide = c->fast_nth;
                trial.step = 1;
            }
            tried |= lanes;
            if (lanes && c->dec_wide)
                c->wide = c->dec_wide;
            const size_t tokens = c->times.tokens;
            const double start = c->times.generate;
            if (co_slots_step(c, act, nact, w->max_tokens - CO_PROMPT)) {
                rc = -1;
                break;
            }
            if (trial.step)
                co_try_width(c, &trial, c->times.tokens - tokens, c->times.generate - start);
            gap_steps++;
            for (uint32_t k = 0; k < nact; k++)
                if (!act[k]->active) {
                    act[k]->state = 2;
                    tok_sum += act[k]->n_ids;
                    tok_cnt++;
                }
        }
        /* 3. Align and hand over the chunks that have ended, in order. */
        for (;;) {
            int f = -1;
            for (int k = 0; k < B; k++)
                if (slots[k].state == 2 && slots[k].chunk_idx == handed) {
                    f = k;
                    break;
                }
            if (f < 0)
                break;
            co_slot *s = &slots[f];
            const pk_ftok *toks;
            const pk_cohere_word *words;
            const int dec_w = c->wide;
            if (tried)
                c->wide = enc_wide;
            const long nw = co_align_slot(c, s, o, &toks, &words);
            c->wide = dec_w;
            if (nw < 0) {
                rc = -1;
                break;
            }
            rc = fn(arg, handed, s->seg, s->ids, (long)s->n_ids, toks, words, nw);
            s->state = 0;
            handed++;
            if (target < cap_b)
                target++;
            if (rc)
                break;
        }
    }
    /* A trial can have picked a width for a step the batch never took. */
    if (tried) {
        c->wide = enc_wide;
        if (pk_pool_active(c->pool) != enc_wide)
            pk_pool_set_active(c->pool, enc_wide);
    }
    if (io_lock)
        pk_lock_free(io_lock);
    free(pcm_all);
    return rc;
}

/* Overlapped CPU pipeline: enc_L background encoder lanes (using c->lanes[1..enc_L])
 * continuously encode chunks into a shared S_total = B + enc_L slot pool while the
 * calling thread runs continuous batched decoding + alignment on dec_th threads
 * (c->pool). Chunks enter decode individually as soon as each encoder finishes and
 * emit immediately in order upon EOS, eliminating multi-chunk encode stalls and
 * hybrid-lane straggler barriers. Bit-exact to ref and B=1. */
typedef struct {
    pk_cohere *c;
    const pk_audio *x;
    const pk_seg *segs;
    size_t n;
    const co_seg_src *src;
    co_slot *slots;
    int S_total, enc_L;
    const uint32_t *prompt;
    size_t longest;
    pk_lock *lock;       /* protects slot states, stop, failed, enc_eof, enc_done */
    pk_lock *seg_lock;   /* serializes co_next_seg and taken */
    pk_lock *io_lock;    /* serializes pk_audio_read across encoder lanes */
    size_t taken;
    int stop, failed, enc_eof, enc_done;
    double enc_wall;
    double mel_t[CO_LANES_MAX], enc_t[CO_LANES_MAX], cross_t[CO_LANES_MAX], pre_t[CO_LANES_MAX];
} co_cpu_pipe;

static void co_pipe_enc_item(void *arg, int it, int th) {
    (void)th;
    co_cpu_pipe *p = arg;
    pk_cohere *lane = p->c->lanes[it + 1];
    size_t pcm_cap = p->longest ? p->longest : 1;
    float *pcm = malloc(pcm_cap * sizeof *pcm);
    if (!pcm) {
        pk_lock_take(p->lock);
        p->failed = 1;
        pk_lock_wake(p->lock);
        pk_lock_give(p->lock);
        return;
    }
    for (;;) {
        /* 1. Claim a FREE slot (state == 0). */
        pk_lock_take(p->lock);
        int si = -1;
        for (;;) {
            if (p->stop || p->failed || p->enc_eof) {
                si = -1;
                break;
            }
            for (int k = 0; k < p->S_total; k++)
                if (p->slots[k].state == 0) {
                    si = k;
                    break;
                }
            if (si >= 0) {
                p->slots[si].state = 3; /* ENCODING */
                break;
            }
            pk_lock_wait(p->lock);
        }
        pk_lock_give(p->lock);
        if (si < 0)
            break;

        /* 2. Fetch the next segment in chunk order. */
        pk_seg seg = { 0, 0 };
        size_t idx = 0;
        int got = 0;
        pk_lock_take(p->seg_lock);
        pk_lock_take(p->lock);
        const int bail = p->stop || p->failed || p->enc_eof;
        pk_lock_give(p->lock);
        if (!bail) {
            idx = p->taken;
            got = co_next_seg(p->segs, p->n, p->src, lane->pool, idx, &seg);
            if (got > 0)
                p->taken++;
        }
        pk_lock_give(p->seg_lock);

        if (bail || got <= 0) {
            pk_lock_take(p->lock);
            p->slots[si].state = 0;
            if (got < 0)
                p->failed = 1;
            else if (!bail && got == 0)
                p->enc_eof = 1;
            pk_lock_wake(p->lock);
            pk_lock_give(p->lock);
            break;
        }
        if (!p->src && idx + 1 == p->n) {
            pk_lock_take(p->lock);
            p->enc_eof = 1;
            pk_lock_wake(p->lock);
            pk_lock_give(p->lock);
        }

        /* 3. Encode, cross-project, and prefill into p->slots[si]. */
        const size_t cn = (size_t)(seg.end - seg.start);
        if (cn > pcm_cap) {
            float *np = malloc(cn * sizeof *np);
            if (!np) {
                pk_lock_take(p->lock);
                p->slots[si].state = 0;
                p->failed = 1;
                pk_lock_wake(p->lock);
                pk_lock_give(p->lock);
                break;
            }
            free(pcm);
            pcm = np;
            pcm_cap = cn;
        }
        const int erc = co_encode_one_slot(lane, p->x, p->io_lock, seg, idx, &p->slots[si],
                                           p->prompt, pcm, &p->mel_t[it], &p->enc_t[it],
                                           &p->cross_t[it], &p->pre_t[it], NULL);
        pk_lock_take(p->lock);
        if (erc) {
            p->slots[si].state = 0;
            p->failed = 1;
        } else {
            p->slots[si].state = 4; /* READY for decoder */
        }
        pk_lock_wake(p->lock);
        pk_lock_give(p->lock);
        if (erc)
            break;
    }
    free(pcm);
}

static void co_pipe_enc_master(void *arg) {
    co_cpu_pipe *p = arg;
    const double t0 = pk_os_now();
    pk_pool_set_active(p->c->lane_drive, p->enc_L);
    pk_pool_run(p->c->lane_drive, co_pipe_enc_item, p, p->enc_L);
    p->enc_wall = pk_os_now() - t0;
    pk_lock_take(p->lock);
    p->enc_done = 1;
    pk_lock_wake(p->lock);
    pk_lock_give(p->lock);
}

static int co_pipe_lanes_ready(pk_cohere *c, int enc_L, const int *share) {
    if (!c->enc_bg && !(c->enc_bg = pk_pool_new(2)))
        return 0;
    if (pk_pool_threads(c->enc_bg) < 2)
        return 0;
    if (!c->lane_drive && !(c->lane_drive = pk_pool_new(CO_LANES_MAX)))
        return 0;
    const int min_cap = (c->nth + 1) / 2;
    for (int j = 1; j <= enc_L; j++) {
        const int want = share[j - 1] > 0 ? share[j - 1] : 1;
        const int alloc = want > min_cap ? want : min_cap;
        if (!c->lanes[j] || c->lanes[j]->nth < alloc) {
            pk_cohere *nl = pk_cohere_new(c->m, alloc);
            if (!nl)
                return 0;
            nl->gpu_mode = PK_GPU_MODE_OFF;
            nl->gpu_tried = 1;
            pk_cohere_free(c->lanes[j]);
            c->lanes[j] = nl;
        }
        pk_cohere *ln = c->lanes[j];
        ln->wide = want;
        ln->dec_wide = want;
        ln->tune_hybrid = 0;
        pk_pool_set_active(ln->pool, want);
    }
    return 1;
}

/* The widths a run of lanes narrows for its decoder, as they were before it */
typedef struct {
    int wide, dec_wide, fast_nth, tok_wide, tune_hybrid;
} co_widths;

static co_widths co_widths_of(const pk_cohere *c) {
    return (co_widths){ c->wide, c->dec_wide, c->fast_nth, c->tok_wide, c->tune_hybrid };
}

static void co_widths_back(pk_cohere *c, const co_widths *k) {
    c->wide = k->wide;
    c->dec_wide = k->dec_wide;
    c->fast_nth = k->fast_nth;
    c->tok_wide = k->tok_wide;
    c->tune_hybrid = k->tune_hybrid;
    pk_pool_set_active(c->pool, k->wide ? k->wide : c->nth);
}

int pk_cohere_dec_threads(int nth, size_t enc_work) {
    if (nth < 5)
        return nth > 0 ? nth : 1;
    int dec_th;
    if (enc_work < 40000000u)
        dec_th = nth >= 30 ? 4 : (nth >= 20 ? 3 : (nth >= 12 ? 2 : 1));
    else
        dec_th = nth >= 32 ? 4 : (nth >= 20 ? 2 : 1);
    if (dec_th >= nth)
        dec_th = nth - 1;
    if (dec_th < 1)
        dec_th = 1;
    return dec_th;
}

static int co_run_chunks_cpu_pipe(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                                  const co_seg_src *src, pk_pool *vad_pool, size_t max_pcm,
                                  const pk_cohere_opts *o, int B, co_chunk_done_fn fn, void *arg) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    /* Split c->nth into dec_th threads for continuous decoding + alignment and
     * enc_th = c->nth - dec_th threads across enc_L persistent encoder lanes.
     * Smaller encoders (nano-class: decoder + align ~20-25% of compute) need a
     * wider decoder slice once total cores reach 12+ so decode never falls
     * behind the encoder; larger encoders (2B-class: ~10% decode) saturate on
     * 1 decoder thread up to 19 cores. */
    const size_t enc_work = (size_t)c->m->n_layers * c->m->d_model * c->m->d_model;
    const int dec_th = pk_cohere_dec_threads(c->nth, enc_work);
    const int enc_th = c->nth - dec_th;
    /* Few lanes, since the chunk the reader waits for can be no sooner than
     * its own lane: at 20 threads four lanes left pauses twice as long as two
     * on a GB10 (Cohere 2B, 1.5 and 0.7 s) and ended no more than 7% sooner.
     * At 8 threads one lane is as fast as two on a Ryzen 7 7735HS and 9%
     * faster on two A76 and six A55, and its pauses are shorter on both
     * (backend/neon-dp/CLIMB.md, 2026-12-17). */
    int enc_L = pk_env_int("PIQUITO_COHERE_LANES", 0);
    if (enc_L <= 0) {
        if (enc_th >= 24)
            enc_L = CO_LANES_MAX;
        else if (enc_th >= 8)
            enc_L = 2;
        else
            enc_L = 1;
    }
    if (enc_L > CO_LANES_MAX)
        enc_L = CO_LANES_MAX;
    if (enc_L > enc_th)
        enc_L = enc_th;
    if (!src && n > 1 && (size_t)enc_L > n - 1)
        enc_L = (int)(n - 1);
    if (enc_L < 1)
        enc_L = 1;

    size_t longest = src && max_pcm ? max_pcm : 1;
    for (size_t i = 0; !src && i < n; i++) {
        const size_t cn = (size_t)(segs[i].end - segs[i].start);
        if (cn > longest)
            longest = cn;
    }
    const int S_total = B + enc_L;
    co_slot *slots = co_ensure_slots(c, S_total);
    if (!slots)
        return -1;

    const co_widths was = co_widths_of(c);
    const pk_coherew *w = c->w;
    size_t taken0 = 0, handed = 0;
    int enc_eof0 = 0, enc_done0 = 0, rc = 0;

    /* Prime chunk 0 on c's full width before allocating or launching the
     * background encoder lanes: keeps Windows PK_WIN_PAGES warming on the
     * calling thread, cuts file-mode TTFC 3-4x, and in growing mode (src !=
     * NULL) decodes and emits chunk 0 immediately at full width so first text
     * arrives as early as single-chunk execution without background contention. */
    pk_seg seg0 = { 0, 0 };
    const int got0 = co_next_seg(segs, n, src, vad_pool ? vad_pool : c->pool, 0, &seg0);
    if (got0 < 0) {
        rc = got0;
    } else if (got0 == 0) {
        enc_eof0 = 1;
        enc_done0 = 1;
    } else {
        const size_t cn0 = (size_t)(seg0.end - seg0.start);
        float *pcm0 = malloc((cn0 ? cn0 : 1) * sizeof *pcm0);
        if (!pcm0) {
            rc = -1;
        } else {
            const int prime_w = was.wide ? was.wide : c->nth;
            c->tune_hybrid = 0;
            c->wide = prime_w;
            pk_pool_set_active(c->pool, prime_w);
            double tm0 = 0, te0 = 0, tc0 = 0, tp0 = 0;
            if (co_encode_one_slot(c, x, NULL, seg0, 0, &slots[0], prompt, pcm0,
                                   &tm0, &te0, &tc0, &tp0, c)) {
                rc = -1;
            } else {
                c->times.mel += tm0;
                c->times.encoder += te0;
                c->times.cross += tc0;
                slots[0].state = slots[0].active ? 1 : 2;
                taken0 = 1;
                if (!src && n == 1) {
                    enc_eof0 = 1;
                    enc_done0 = 1;
                }
            }
            free(pcm0);
        }
    }

    if (!rc && src && taken0 == 1) {
        co_slot *s0 = &slots[0];
        while (s0->state == 1 && !rc) {
            if (co_slots_step(c, &s0, 1, w->max_tokens - CO_PROMPT))
                rc = -1;
            else if (!s0->active)
                s0->state = 2;
        }
        if (!rc && s0->state == 2) {
            const int align_w = was.wide ? was.wide : c->nth;
            c->wide = align_w;
            pk_pool_set_active(c->pool, align_w);
            const pk_ftok *toks;
            const pk_cohere_word *words;
            const long nw = co_align_slot(c, s0, o, &toks, &words);
            if (nw < 0)
                rc = -1;
            else
                rc = fn(arg, 0, s0->seg, s0->ids, (long)s0->n_ids, toks, words, nw);
            s0->state = 0;
            handed = 1;
        }
    }

    if (rc || (enc_done0 && handed == taken0)) {
        co_widths_back(c, &was);
        return rc;
    }

    int share[CO_LANES_MAX];
    for (int j = 0; j < enc_L; j++)
        share[j] = enc_th / enc_L + (j < enc_th % enc_L);
    pk_lock *lock = pk_lock_new();
    pk_lock *seg_lock = pk_lock_new();
    pk_lock *io_lock = enc_L > 1 ? pk_lock_new() : NULL;
    /* No memory for the lanes: the rest as co_run_chunks_cpu does it, with
     * the lanes it can have or none, from the first chunk fn has not had */
    if (!lock || !seg_lock || (enc_L > 1 && !io_lock)
        || (!enc_done0 && !co_pipe_lanes_ready(c, enc_L, share))) {
        pk_lock_free(lock), pk_lock_free(seg_lock), pk_lock_free(io_lock);
        co_widths_back(c, &was);
        return co_run_chunks_cpu(c, x, segs, n, src, vad_pool, max_pcm, handed, o, B, fn, arg);
    }

    co_cpu_pipe p = {
        .c = c, .x = x, .segs = segs, .n = n, .src = src,
        .slots = slots, .S_total = S_total, .enc_L = enc_L,
        .prompt = prompt, .longest = longest,
        .lock = lock, .seg_lock = seg_lock, .io_lock = io_lock,
        .taken = taken0, .enc_eof = enc_eof0, .enc_done = enc_done0,
    };

    int spawned = 0;
    if (!rc && !p.enc_done) {
        c->tune_hybrid = 0;
        c->wide = dec_th;
        c->dec_wide = dec_th;
        c->fast_nth = dec_th;
        c->tok_wide = dec_th;
        pk_pool_set_active(c->pool, dec_th);
        pk_pool_aside(c->enc_bg, co_pipe_enc_master, &p);
        spawned = 1;
    }

    int enc_finished = p.enc_done;

    while (!rc) {
        co_slot *act[CO_BATCH_MAX];
        uint32_t nact = 0;
        int can_emit = 0;

        /* All reads and writes of slots[k].state happen under p.lock so
         * encoder lanes and the decoder thread never race on slot state. */
        pk_lock_take(p.lock);
        for (;;) {
            int n_dec = 0;
            can_emit = 0;
            for (int k = 0; k < S_total; k++) {
                if (slots[k].state == 4)
                    slots[k].state = slots[k].active ? 1 : 2;
                if (slots[k].state == 1)
                    n_dec++;
                if (slots[k].state == 2 && slots[k].chunk_idx == handed)
                    can_emit = 1;
            }
            if (p.failed) {
                rc = -1;
                break;
            }
            if (n_dec > 0 || can_emit || p.enc_done) {
                if (n_dec <= B) {
                    for (int k = 0; k < S_total; k++)
                        if (slots[k].state == 1)
                            act[nact++] = &slots[k];
                } else {
                    int picked[CO_BATCH_MAX + CO_LANES_MAX] = { 0 };
                    for (int t = 0; t < B; t++) {
                        int best = -1;
                        for (int k = 0; k < S_total; k++)
                            if (slots[k].state == 1 && !picked[k]
                                && (best < 0 || slots[k].chunk_idx < slots[best].chunk_idx))
                                best = k;
                        if (best < 0)
                            break;
                        picked[best] = 1;
                        act[nact++] = &slots[best];
                    }
                }
                break;
            }
            pk_lock_wait(p.lock);
        }
        enc_finished = p.enc_done;
        pk_lock_give(p.lock);
        if (rc)
            break;

        if (!nact && !can_emit && enc_finished)
            break;

        if (enc_finished) {
            const int tail_w = was.dec_wide ? was.dec_wide : (was.fast_nth ? was.fast_nth : was.wide);
            if (c->wide != tail_w) {
                c->wide = tail_w;
                c->dec_wide = tail_w;
                c->fast_nth = tail_w;
                c->tok_wide = tail_w;
                pk_pool_set_active(c->pool, tail_w);
            }
        }

        if (nact > 0) {
            if (co_slots_step(c, act, nact, w->max_tokens - CO_PROMPT)) {
                rc = -1;
                break;
            }
            int any_done = 0;
            for (uint32_t k = 0; k < nact; k++)
                if (!act[k]->active)
                    any_done = 1;
            if (any_done) {
                pk_lock_take(p.lock);
                for (uint32_t k = 0; k < nact; k++)
                    if (!act[k]->active)
                        act[k]->state = 2;
                pk_lock_give(p.lock);
            }
        }

        for (;;) {
            int f = -1;
            pk_lock_take(p.lock);
            for (int k = 0; k < S_total; k++)
                if (slots[k].state == 2 && slots[k].chunk_idx == handed) {
                    f = k;
                    break;
                }
            pk_lock_give(p.lock);
            if (f < 0)
                break;
            co_slot *s = &slots[f];
            const pk_ftok *toks;
            const pk_cohere_word *words;
            const long nw = co_align_slot(c, s, o, &toks, &words);
            if (nw < 0) {
                rc = -1;
                break;
            }
            rc = fn(arg, handed, s->seg, s->ids, (long)s->n_ids, toks, words, nw);
            handed++;
            pk_lock_take(p.lock);
            s->state = 0;
            pk_lock_wake(p.lock);
            pk_lock_give(p.lock);
            if (rc)
                break;
        }
    }

    if (spawned) {
        pk_lock_take(p.lock);
        p.stop = 1;
        pk_lock_wake(p.lock);
        pk_lock_give(p.lock);
        pk_pool_join(c->enc_bg);
    }

    double sm = 0, se = 0, sc = 0, sp = 0;
    for (int j = 0; j < enc_L; j++) {
        sm += p.mel_t[j];
        se += p.enc_t[j];
        sc += p.cross_t[j];
        sp += p.pre_t[j];
    }
    const double tot = sm + se + sc + sp;
    const double scale = tot > 0.0 ? p.enc_wall / tot : 0.0;
    c->times.mel += sm * scale;
    c->times.encoder += se * scale;
    c->times.cross += sc * scale;
    c->times.prefill += sp * scale;

    co_widths_back(c, &was);

    pk_lock_free(io_lock);
    pk_lock_free(seg_lock);
    pk_lock_free(lock);
    return rc;
}

#ifdef PK_QNN
typedef struct {
    pk_qnn *qnn;
    int has_align;
    int slim;
    size_t chunk_idx;
    pk_seg seg;
    uint32_t T0, Te;
    float *feat, *x, *hc, *hb;
    size_t feat_cap, x_cap, tap_cap;
    int cpu, failed;
    _Atomic int done;
} co_qnn_slot;

static void co_qnn_slots_free(void *p) {
    if (!p)
        return;
    co_qnn_slot *s = p;
    for (int k = 0; k < 2; k++) {
        co_free(s[k].feat);
        co_free(s[k].x);
        co_free(s[k].hc);
        co_free(s[k].hb);
    }
    free(s);
}

static void co_qnn_run_fn(void *arg) {
    co_qnn_slot *s = arg;
    if (s->T0 == 0u || s->cpu) {
        s->Te = 0u;
    } else {
        s->Te = pk_qnn_encode_taps(s->qnn, s->feat, s->T0, s->x,
                                   s->has_align ? s->hc : NULL, s->has_align ? s->hb : NULL);
        if (!s->Te) {
            if (s->slim)
                s->failed = 1;
            else
                s->cpu = 1;
        }
    }
    atomic_store_explicit(&s->done, 1, memory_order_release);
}

static int co_qnn_launch(pk_cohere *c, const pk_audio *x, pk_seg seg, size_t chunk_idx,
                         float *pcm, size_t longest, co_qnn_slot *s) {
    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    const size_t cn = (size_t)(seg.end - seg.start);
    s->qnn = c->qnn;
    s->has_align = w->has_align;
    s->slim = m->encoder_coreml;
    s->chunk_idx = chunk_idx;
    s->seg = seg;
    s->Te = 0;
    s->cpu = 0;
    s->failed = 0;
    atomic_store_explicit(&s->done, 0, memory_order_relaxed);
    if (cn > (size_t)CO_MAX_CHUNK_S * m->sample_rate || cn > longest || pk_audio_read(x, seg.start, pcm, cn))
        return -1;
    const double t0 = pk_os_now();
    const long T = co_mel(c, pcm, cn);
    c->times.mel += pk_os_now() - t0;
    if (T < 0)
        return -1;
    s->T0 = (uint32_t)T;
    if (T > 0) {
        const size_t fbytes = (size_t)T * m->n_mels * sizeof(float);
        if (co_grow((void **)&s->feat, &s->feat_cap, fbytes))
            return -1;
        memcpy(s->feat, c->feat, fbytes);
        if ((uint32_t)T > pk_qnn_frames(c->qnn)) {
            if (m->encoder_coreml)
                return -1;
            s->cpu = 1;
        } else {
            const uint32_t T3 = pk_enc_frames((uint32_t)T);
            const size_t xbytes = (size_t)T3 * m->d_model * sizeof(float);
            if (xbytes > s->x_cap) {
                float *nx = co_alloc(xbytes);
                if (!nx)
                    return -1;
                co_free(s->x);
                s->x = nx;
                s->x_cap = xbytes;
            }
            if (w->has_align && xbytes > s->tap_cap) {
                float *nhc = co_alloc(xbytes), *nhb = co_alloc(xbytes);
                if (!nhc || !nhb) {
                    co_free(nhc), co_free(nhb);
                    return -1;
                }
                co_free(s->hc), co_free(s->hb);
                s->hc = nhc;
                s->hb = nhb;
                s->tap_cap = xbytes;
            }
        }
    }
    pk_pool_aside(c->gpu_pool, co_qnn_run_fn, s);
    return 0;
}

static int co_run_chunks_qnn(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                             const co_seg_src *src, pk_pool *vad_pool, size_t max_pcm,
                             const pk_cohere_opts *o, int B, co_chunk_done_fn fn, void *arg) {
    uint32_t prompt[CO_PROMPT];
    if (make_prompt(c->m, o, prompt) < 0)
        return -2;
    if (!c->gpu_pool && !(c->gpu_pool = pk_pool_new(2)))
        return -1;
    if (!c->qnn_slots && !(c->qnn_slots = calloc(2, sizeof(co_qnn_slot))))
        return -1;
    co_qnn_slot *qs = c->qnn_slots;
    const int has_bg = pk_pool_threads(c->gpu_pool) >= 2;
    const int min_batch = (!src && B >= 2 && n >= 4) ? 2 : 1;
    size_t longest = src && max_pcm ? max_pcm : 1;
    if (!src) {
        for (size_t i = 0; i < n; i++) {
            const size_t cn = (size_t)(segs[i].end - segs[i].start);
            if (cn > longest)
                longest = cn;
        }
    }
    float *pcm = malloc(longest * sizeof *pcm);
    if (!pcm)
        return -1;
    co_slot *dec_slots = co_ensure_slots(c, B);
    if (!dec_slots) {
        free(pcm);
        return -1;
    }
    const pk_model *m = c->m;
    const pk_coherew *w = c->w;
    size_t total_n = src ? SIZE_MAX : n;
    int eof = src ? 0 : (n == 0);
    size_t sent = 0, next_emit = 0;
    int in_slot = 0, inflight = 0, n_used = 0, rc = 0;

    while ((!eof || next_emit < total_n) && !rc) {
        if (!inflight && !eof) {
            pk_seg seg;
            const int got = co_next_seg(segs, n, src, vad_pool, sent, &seg);
            if (got < 0) {
                rc = got;
                break;
            }
            if (got == 0) {
                eof = 1;
                total_n = sent;
            } else {
                if (co_qnn_launch(c, x, seg, sent, pcm, longest, &qs[in_slot])) {
                    rc = -1;
                    break;
                }
                sent++;
                inflight = 1;
            }
        }
        while (inflight && !rc) {
            int nact = 0;
            for (int k = 0; k < B; k++)
                nact += dec_slots[k].state == 1;
            if (n_used >= B)
                break;
            const int need_wait = (nact == 0 && n_used == 0) || (nact < min_batch);
            const int ready_now = has_bg && atomic_load_explicit(&qs[in_slot].done, memory_order_acquire);
            if (!need_wait && !ready_now)
                break;
            const double t0 = pk_os_now();
            pk_pool_join(c->gpu_pool);
            c->times.encoder += pk_os_now() - t0;
            inflight = 0;
            co_qnn_slot *ready = &qs[in_slot];
            in_slot ^= 1;
            if (ready->failed) {
                rc = -1;
                break;
            }
            if (!eof) {
                pk_seg seg;
                const int got = co_next_seg(segs, n, src, vad_pool, sent, &seg);
                if (got < 0) {
                    rc = got;
                    break;
                }
                if (got == 0) {
                    eof = 1;
                    total_n = sent;
                } else {
                    if (co_qnn_launch(c, x, seg, sent, pcm, longest, &qs[in_slot])) {
                        rc = -1;
                        break;
                    }
                    sent++;
                    inflight = 1;
                }
            }
            int di = -1;
            for (int k = 0; k < B; k++)
                if (dec_slots[k].state == 0) {
                    di = k;
                    break;
                }
            co_slot *ds = &dec_slots[di];
            const float *ex = ready->x, *ehc = ready->hc, *ehb = ready->hb;
            uint32_t eA = ready->Te;
            int can_swap = !ready->cpu;
            if (ready->cpu && ready->T0 > 0) {
                const size_t fbytes = (size_t)ready->T0 * m->n_mels * sizeof(float);
                if (co_grow((void **)&c->feat, &c->feat_cap, fbytes)) {
                    rc = -1;
                    break;
                }
                memcpy(c->feat, ready->feat, fbytes);
                const double et0 = pk_os_now();
                if (co_encode(c, ready->T0)) {
                    rc = -1;
                    break;
                }
                c->times.encoder += pk_os_now() - et0;
                ex = c->x;
                eA = c->A;
                ehc = c->hc;
                ehb = c->hb;
                can_swap = 0;
            }
            ds->chunk_idx = ready->chunk_idx;
            ds->seg = ready->seg;
            ds->A = 0;
            ds->n_ids = 0;
            ds->active = 0;
            ds->T0 = ready->T0;
            if (ready->T0 > 0) {
                if (can_swap) {
                    float *tf = ds->feat; size_t tc = ds->feat_cap;
                    ds->feat = ready->feat; ds->feat_cap = ready->feat_cap;
                    ready->feat = tf; ready->feat_cap = tc;
                } else if (co_slot_save_feat(ds, ready->feat, ready->T0, m->n_mels)) {
                    rc = -1;
                    break;
                }
            }
            if (ready->T0 > 0 && eA > 0) {
                if (w->has_align) {
                    if (can_swap) {
                        float *thc = ds->hc, *thb = ds->hb; size_t tc = ds->tap_cap;
                        ds->hc = ready->hc; ds->hb = ready->hb; ds->tap_cap = ready->tap_cap;
                        ready->hc = thc; ready->hb = thb; ready->tap_cap = tc;
                    } else if (co_slot_save_taps(ds, ehc, ehb, eA, m->d_model)) {
                        rc = -1;
                        break;
                    }
                }
                const double ct0 = pk_os_now();
                if (co_slot_cross(c, ds, ex, eA)) {
                    rc = -1;
                    break;
                }
                c->times.cross += pk_os_now() - ct0;
                if (co_slot_prefill(c, ds, prompt, CO_PROMPT)) {
                    rc = -1;
                    break;
                }
                ds->state = 1;
            } else {
                ds->state = 2;
            }
            n_used++;
        }
        if (rc)
            break;

        co_slot *act[CO_BATCH_MAX];
        uint32_t nact_now = 0;
        for (int k = 0; k < B; k++)
            if (dec_slots[k].state == 1)
                act[nact_now++] = &dec_slots[k];
        if (nact_now > 0) {
            if (co_slots_step(c, act, nact_now, w->max_tokens - CO_PROMPT)) {
                rc = -1;
                break;
            }
            for (uint32_t k = 0; k < nact_now; k++)
                if (!act[k]->active)
                    act[k]->state = 2;
        }
        while ((!eof || next_emit < total_n) && !rc) {
            int found = -1;
            for (int k = 0; k < B; k++)
                if (dec_slots[k].state == 2 && dec_slots[k].chunk_idx == next_emit) {
                    found = k;
                    break;
                }
            if (found < 0)
                break;
            co_slot *ds = &dec_slots[found];
            const pk_ftok *toks;
            const pk_cohere_word *words;
            const long nw = co_align_slot(c, ds, o, &toks, &words);
            if (nw < 0) {
                rc = -1;
                break;
            }
            rc = fn(arg, next_emit, ds->seg, ds->ids, (long)ds->n_ids, toks, words, nw);
            ds->state = 0;
            n_used--;
            next_emit++;
        }
    }
    if (inflight)
        pk_pool_join(c->gpu_pool);
    free(pcm);
    return rc;
}
#endif

int co_run_chunks(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                  const pk_cohere_opts *o, co_chunk_done_fn fn, void *arg) {
    if (n == 0)
        return 0;
    const int B = co_batch_size(c, n);
#ifdef PK_ANE
    const int depth = pk_env_int("PIQUITO_ANE_INFLIGHT", pk_os_cores() >= 20 ? 2 : 1);
    if (c->ane && n > 1 && depth >= 1)
        return co_run_chunks_ane(c, x, segs, n, NULL, NULL, 0, o, depth, B, fn, arg);
#endif
#ifdef PK_QNN
    if (c->qnn && n > 1 && !pk_env_on("PIQUITO_QNN_CHECK"))
        return co_run_chunks_qnn(c, x, segs, n, NULL, NULL, 0, o, B, fn, arg);
#endif
    if (n > 1 && pk_cohere_ensure_gpu(c) && !pk_env_on("PIQUITO_GPU_CHECK"))
        return co_run_chunks_gpu(c, x, segs, n, o, B, fn, arg);
    if (n > 1 && B > 1) {
        if (c->nth >= 5 && n > 4 && !(c->gpu && pk_env_on("PIQUITO_GPU_CHECK")))
            return co_run_chunks_cpu_pipe(c, x, segs, n, NULL, NULL, 0, o, B, fn, arg);
        return co_run_chunks_cpu(c, x, segs, n, NULL, NULL, 0, 0, o, B, fn, arg);
    }
    size_t longest = 1;
    for (size_t i = 0; i < n; i++) {
        const size_t cn = (size_t)(segs[i].end - segs[i].start);
        if (cn > longest)
            longest = cn;
    }
    float *cx = malloc(longest * sizeof *cx);
    if (!cx)
        return -1;
    int rc = 0;
    for (size_t i = 0; i < n && !rc; i++) {
        const size_t cn = (size_t)(segs[i].end - segs[i].start);
        const uint32_t *ids;
        if (pk_audio_read(x, segs[i].start, cx, cn)) {
            rc = -1;
            break;
        }
        const long got = pk_cohere_run(c, cx, cn, o, &ids);
        if (got < 0) {
            rc = (int)got;
            break;
        }
        const pk_ftok *toks;
        const pk_cohere_word *words;
        const long nw = pk_cohere_align(c, o, ids, (size_t)got, &toks, &words);
        if (nw < 0) {
            rc = -1;
            break;
        }
        rc = fn(arg, i, segs[i], ids, got, toks, words, nw);
    }
    free(cx);
    return rc;
}

typedef struct {
    co_chunk_done_fn fn;
    void *arg;
    size_t base;
} co_src_cb_ctx;

static int co_src_cb(void *arg, size_t i, pk_seg seg, const uint32_t *ids, long n_ids,
                     const pk_ftok *toks, const pk_cohere_word *words, long n_words) {
    co_src_cb_ctx *ctx = arg;
    return ctx->fn(ctx->arg, ctx->base + i, seg, ids, n_ids, toks, words, n_words);
}

int co_run_source(pk_cohere *c, const pk_audio *x, const co_seg_src *src, pk_pool *vad_pool,
                  size_t longest, const pk_cohere_opts *o, co_chunk_done_fn fn, void *arg) {
    const int B = co_batch_size(c, CO_BATCH_MAX);
#ifdef PK_ANE
    const int depth = pk_env_int("PIQUITO_ANE_INFLIGHT", pk_os_cores() >= 20 ? 2 : 1);
    if (c->ane && depth >= 1)
        return co_run_chunks_ane(c, x, NULL, 0, src, vad_pool, longest, o, depth, B, fn, arg);
#endif
#ifdef PK_QNN
    if (c->qnn && !pk_env_on("PIQUITO_QNN_CHECK"))
        return co_run_chunks_qnn(c, x, NULL, 0, src, vad_pool, longest, o, B, fn, arg);
#endif
    /* The CPU's continuous batch (co_run_chunks_cpu). The GPU, and one chunk
     * at a time, take growing groups of 1, 2, 4, 8, ..., B chunks, so the
     * first chunk comes out at once while later chunks decode in batches. */
    if (B > 1 && !(pk_cohere_ensure_gpu(c) && !pk_env_on("PIQUITO_GPU_CHECK"))) {
        if (c->nth >= 5 && !(c->gpu && pk_env_on("PIQUITO_GPU_CHECK")))
            return co_run_chunks_cpu_pipe(c, x, NULL, 0, src, vad_pool, longest, o, B, fn, arg);
        return co_run_chunks_cpu(c, x, NULL, 0, src, vad_pool, longest, 0, o, B, fn, arg);
    }
    pk_seg group[CO_BATCH_MAX];
    co_src_cb_ctx ctx = { fn, arg, 0 };
    for (size_t want = 1;; want = want < (size_t)B ? 2 * want : (size_t)B) {
        if (want > (size_t)B)
            want = (size_t)B;
        size_t k = 0;
        int got = 1;
        while (k < want && (got = src->get(src->arg, ctx.base + k, vad_pool, &group[k])) > 0)
            k++;
        if (got < 0)
            return got;
        if (k) {
            const int rc = co_run_chunks(c, x, group, k, o, co_src_cb, &ctx);
            if (rc)
                return rc;
            ctx.base += k;
        }
        if (got == 0)
            return 0;
    }
}

typedef struct {
    pk_cohere *c;
    size_t nc;
    pk_cohere_fn fn;
    void *arg;
} co_trans_ctx;

static int co_trans_cb(void *arg, size_t i, pk_seg seg, const uint32_t *ids, long n_ids,
                       const pk_ftok *toks, const pk_cohere_word *words, long n_words) {
    co_trans_ctx *t = arg;
    const size_t need = pk_cohere_text(t->c->m, ids, (size_t)n_ids, NULL, 0) + 1;
    if (co_grow((void **)&t->c->text, &t->c->text_cap, need))
        return -1;
    pk_cohere_text(t->c->m, ids, (size_t)n_ids, t->c->text, need);
    pk_cohere_chunk out = { i, t->nc, seg, ids, (size_t)n_ids, t->c->text, toks, words, (size_t)n_words };
    return t->fn(t->arg, &out);
}

/* A recording as Parakeet's is cut (pk_asr_transcribe): Silero's speech,
 * pk_chunks' chunks of at most max_chunk_s, each read into one buffer and
 * run alone (or pipelined when using ANE). */
int pk_cohere_transcribe(pk_cohere *c, const pk_audio *x, const pk_cohere_opts *o, pk_cohere_fn fn,
                         void *arg) {
    const pk_model *m = c->m;
    const int rate = (int)m->sample_rate;
    if (x->n < 0 || !(o->max_chunk_s >= 1 && o->max_chunk_s <= CO_MAX_CHUNK_S))
        return -1;
    const size_t n = (size_t)x->n;
    const int64_t max_len = (int64_t)(o->max_chunk_s * rate);
    const size_t frames = (n + PK_VAD_SAMPLES - 1) / PK_VAD_SAMPLES;
    float *probs = malloc((frames + 1) * sizeof *probs);
    float *buf = malloc(CO_VAD_RUN * sizeof *buf);
    pk_seg *sp = malloc((2 * frames + 1) * sizeof *sp), *ch = NULL;
    pk_vad *v = pk_vad_new(m);
    int rc = -1;
    if (!probs || !buf || !sp || !v)
        goto done;
    for (size_t at = 0; at < n; at += CO_VAD_RUN) {
        const size_t got = n - at < CO_VAD_RUN ? n - at : CO_VAD_RUN;
        const size_t nf = (got + PK_VAD_SAMPLES - 1) / PK_VAD_SAMPLES;
        memset(buf, 0, CO_VAD_RUN * sizeof *buf);           /* the last frame's silence */
        if (pk_audio_read(x, (int64_t)at, buf, got))
            goto done;
        pk_vad_probs(v, buf, nf, probs + at / PK_VAD_SAMPLES);
    }
    pk_seg_params p;
    pk_seg_defaults(&p);
    p.max_speech_s = o->max_chunk_s - 2 * p.speech_pad_ms / 1000 - 0.1;
    const size_t ns = pk_segments(probs, frames, rate, (int64_t)n, &p, sp, 2 * frames + 1);
    if (!(ch = malloc((2 * ns + 2 + n / (size_t)max_len + 1) * sizeof *ch)))
        goto done;
    const long nc = pk_chunks(x, sp, ns, max_len, ch);
    if (nc < 0)
        goto done;
    co_trans_ctx ctx = { c, (size_t)nc, fn, arg };
    rc = co_run_chunks(c, x, ch, (size_t)nc, o, co_trans_cb, &ctx);
done:
    if (v)
        pk_vad_free(v);
    free(probs);
    free(buf);
    free(sp);
    free(ch);
    return rc;
}
