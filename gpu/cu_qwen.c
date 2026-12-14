/* Qwen3-ASR (0.6B & 1.7B) and Qwen3-ForcedAligner (0.6B) CUDA decoder
 * (Driver API + PTX 7.0).
 *
 * Uses native .pkf PK_Q8 decoder weights directly (~596 MB VRAM for 0.6B with
 * tied embed/lm_head, ~1.72 GB for 1.7B, ~601 MB for ForcedAligner 0.6B),
 * sm_80+ int8 MMA + TF32 causal GQA FlashAttention for prompt prefill and
 * ForcedAligner passes, and one captured CUgraphExec per active batch size
 * n_run = 1..16 so each autoregressive decode step runs all 28 layers +
 * final RMSNorm + 151,936-way lm_head + argmax in a single cuGraphLaunch.
 */
#include "cu_internal.h"
#include "env.h"
#include "model.h"
#include "os.h"
#include "pkf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static INIT_ONCE        g_cu_qw_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_cu_qw_cs;
static BOOL CALLBACK    cu_qw_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_cu_qw_cs);
    return TRUE;
}
static void cache_lock(void)   { InitOnceExecuteOnce(&g_cu_qw_once, cu_qw_cs_init, NULL, NULL); EnterCriticalSection(&g_cu_qw_cs); }
static void cache_unlock(void) { LeaveCriticalSection(&g_cu_qw_cs); }
#else
#include <pthread.h>
static pthread_mutex_t g_cu_qw_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_cu_qw_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_cu_qw_mu); }
#endif

#define QW_DEC_MAX_BATCH 16u

typedef struct {
    uint32_t w_off;
    uint32_t ws_off;
    uint32_t R, K;
} cu_mat;

typedef struct {
    uint32_t in_n, post_n, qn, kn;
    cu_mat   q, k, v, o;
    cu_mat   gate, up, down;
} cu_qw_dec_layer;

typedef struct cu_qw_model {
    const pk_model     *m;
    pk_cu_ctx          *c;
    int                 tier;
    int                 refs;
    int                 released;
    struct cu_qw_model *next;

    pk_cu_buf        w_buf;
    pk_cu_buf        f_buf;

    int              embed_f32;
    uint32_t         embed_w_off;
    uint32_t         embed_ws_off;
    uint32_t         rope_off;
    uint32_t         norm_off;
    cu_mat           lm;
    cu_qw_dec_layer *layers;
    uint32_t         n_layers;
} cu_qw_model;

typedef struct { float *data; uint32_t len, cap; } fvec;

static int fvec_push(fvec *v, const float *src, uint32_t n, uint32_t *off_out) {
    if (v->len + n > v->cap) {
        uint32_t ncap = v->cap ? v->cap * 2u : 65536u;
        while (ncap < v->len + n) ncap *= 2u;
        float *nd = realloc(v->data, (size_t)ncap * sizeof(float));
        if (!nd) return -1;
        v->data = nd;
        v->cap = ncap;
    }
    *off_out = v->len;
    memcpy(v->data + v->len, src, (size_t)n * sizeof(float));
    v->len += n;
    return 0;
}

typedef struct { const pk_q8 *src; cu_mat *dst; uint64_t byte_off; } mat_plan;

static int mat_q8_ok(const pk_mat *mat) {
    return mat && !mat->f && !mat->lo.q && mat->q.q && mat->q.s
        && mat->q.rows >= 16 && (mat->q.rows & 15u) == 0
        && mat->q.cols >= 32 && (mat->q.cols & 31u) == 0;
}

static int qwen_dec_supported(const pk_model *m) {
    if (!m || !m->qwen) return 0;
    const pk_qwenw *w = m->qwen;
    if (w->dec_layers == 0 || !w->dl || !w->rope || !w->norm) return 0;
    if (w->HD != 128u || w->QH == 0 || w->KH == 0 || (w->QH % w->KH) != 0) return 0;
    if (w->H < 32 || w->H > 4096 || (w->H & 31u) != 0 || w->enc_out != w->H) return 0;
    if (w->P < 32 || (w->P & 31u) != 0) return 0;
    if (w->V < 16 || (w->V & 15u) != 0 || w->n_classes == 0) return 0;
    if (!mat_q8_ok(&w->lm) || w->lm.q.cols != w->H || w->lm.q.rows < w->n_classes) return 0;
    if (!w->embedf && (!w->embed.q || !w->embed.s || w->embed.rows != w->V || w->embed.cols != w->H))
        return 0;
    for (uint32_t l = 0; l < w->dec_layers; l++) {
        const pk_qw_dec *L = &w->dl[l];
        if (!L->in || !L->post || !L->qn || !L->kn)
            return 0;
        if (!mat_q8_ok(&L->q) || !mat_q8_ok(&L->k) || !mat_q8_ok(&L->v) || !mat_q8_ok(&L->o)
            || !mat_q8_ok(&L->gate) || !mat_q8_ok(&L->up) || !mat_q8_ok(&L->down))
            return 0;
    }
    return 1;
}

static uint64_t estimate_weight_bytes(const pk_model *m) {
    const pk_qwenw *w = m->qwen;
    const int tied = !w->embedf && w->embed.q == w->lm.q.q && w->embed.s == w->lm.q.s;
    uint64_t n = (uint64_t)w->lm.q.rows * w->lm.q.cols;
    if (w->embedf)
        n += (uint64_t)w->V * w->H * sizeof(float);
    else if (!tied)
        n += (uint64_t)w->embed.rows * w->embed.cols;
    for (uint32_t l = 0; l < w->dec_layers; l++) {
        const pk_qw_dec *L = &w->dl[l];
        n += (uint64_t)L->q.q.rows * L->q.q.cols
           + (uint64_t)L->k.q.rows * L->k.q.cols
           + (uint64_t)L->v.q.rows * L->v.q.cols
           + (uint64_t)L->o.q.rows * L->o.q.cols
           + (uint64_t)L->gate.q.rows * L->gate.q.cols
           + (uint64_t)L->up.q.rows   * L->up.q.cols
           + (uint64_t)L->down.q.rows * L->down.q.cols;
    }
    return n;
}

static void free_qw_model(cu_qw_model *qm) {
    if (!qm) return;
    pk_cu_buf_free(qm->c, &qm->w_buf);
    pk_cu_buf_free(qm->c, &qm->f_buf);
    free(qm->layers);
    free(qm);
}

static cu_qw_model *upload_qw_model(pk_cu_ctx *c, const pk_model *m, int tier) {
    const pk_qwenw *w = m->qwen;
    const uint32_t DL = w->dec_layers, H = w->H, HD = w->HD;
    const int tied_embed = !w->embedf && w->embed.q == w->lm.q.q && w->embed.s == w->lm.q.s;
    const uint32_t n_mats = 1u + DL * 7u + (!w->embedf && !tied_embed ? 1u : 0u);

    cu_qw_model *qm   = calloc(1, sizeof *qm);
    mat_plan    *plan = calloc(n_mats, sizeof *plan);
    if (!qm || !plan) { free(qm); free(plan); return NULL; }

    qm->m = m;
    qm->c = c;
    qm->tier = tier;
    qm->n_layers = DL;
    qm->layers = calloc(DL, sizeof *qm->layers);
    if (!qm->layers) { free(qm); free(plan); return NULL; }

    fvec fv = {0};
    int ok = 1;
    ok &= fvec_push(&fv, w->rope, HD / 2u, &qm->rope_off) == 0;
    ok &= fvec_push(&fv, w->norm, H,       &qm->norm_off) == 0;

    uint32_t mi = 0;
    uint64_t w_total = 0;
#define ADD_Q8(Q8PTR, DST) do { \
        plan[mi].src = (Q8PTR); \
        plan[mi].dst = &(DST); \
        plan[mi].byte_off = w_total; \
        (DST).w_off = (uint32_t)(w_total >> 2u); \
        (DST).R = (Q8PTR)->rows; \
        (DST).K = (Q8PTR)->cols; \
        ok &= fvec_push(&fv, (Q8PTR)->s, (Q8PTR)->rows, &(DST).ws_off) == 0; \
        w_total += ((uint64_t)(Q8PTR)->rows * (Q8PTR)->cols + 255ull) & ~255ull; \
        mi++; \
    } while (0)
#define ADD_MAT(SRC, DST) ADD_Q8(&((SRC).q), DST)

    ADD_MAT(w->lm, qm->lm);
    if (w->embedf) {
        qm->embed_f32    = 1;
        qm->embed_w_off  = 0;
        ok &= fvec_push(&fv, w->embedf, w->V * H, &qm->embed_ws_off) == 0;
    } else if (tied_embed) {
        qm->embed_f32    = 0;
        qm->embed_w_off  = qm->lm.w_off;
        qm->embed_ws_off = qm->lm.ws_off;
    } else {
        cu_mat em = {0};
        ADD_Q8(&w->embed, em);
        qm->embed_f32    = 0;
        qm->embed_w_off  = em.w_off;
        qm->embed_ws_off = em.ws_off;
    }

    for (uint32_t l = 0; l < DL && ok; l++) {
        const pk_qw_dec *sl = &w->dl[l];
        cu_qw_dec_layer *dl = &qm->layers[l];
        ok &= fvec_push(&fv, sl->in,   H,  &dl->in_n)   == 0;
        ok &= fvec_push(&fv, sl->post, H,  &dl->post_n) == 0;
        ok &= fvec_push(&fv, sl->qn,   HD, &dl->qn)     == 0;
        ok &= fvec_push(&fv, sl->kn,   HD, &dl->kn)     == 0;

        ADD_MAT(sl->q,    dl->q);
        ADD_MAT(sl->k,    dl->k);
        ADD_MAT(sl->v,    dl->v);
        ADD_MAT(sl->o,    dl->o);
        ADD_MAT(sl->gate, dl->gate);
        ADD_MAT(sl->up,   dl->up);
        ADD_MAT(sl->down, dl->down);
    }
#undef ADD_MAT
#undef ADD_Q8

    if (!ok || w_total >= (1ull << 34)) {
        free(fv.data); free(plan); free_qw_model(qm);
        return NULL;
    }

    if (pk_cu_buf_alloc(c, &qm->f_buf, (size_t)fv.len * sizeof(float)) != 0
        || pk_cu_upload(c, qm->f_buf.ptr, fv.data, (size_t)fv.len * sizeof(float)) != 0
        || pk_cu_buf_alloc(c, &qm->w_buf, (size_t)w_total) != 0)
        ok = 0;
    free(fv.data);

    if (ok && pk_cu_bind(c) == 0) {
        pk_cu_stager st;
        pk_cu_stager_init(c, &st, 16u * 1024u * 1024u);
        for (uint32_t i = 0; i < mi && ok; i++) {
            size_t sz = (size_t)plan[i].src->rows * plan[i].src->cols;
            if (pk_cu_stager_put(c, &st, qm->w_buf.ptr + plan[i].byte_off, plan[i].src->q, sz) != 0)
                ok = 0;
        }
        pk_cu_stager_free(c, &st);
    } else {
        ok = 0;
    }

    free(plan);
    if (!ok) { free_qw_model(qm); return NULL; }
    return qm;
}

static cu_qw_model *g_qw_cache = NULL;

static cu_qw_model *get_qw_model(pk_cu_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (cu_qw_model *p = g_qw_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            return p;
        }
    }
    cache_unlock();

    cu_qw_model *qm = upload_qw_model(c, m, tier);
    if (!qm) return NULL;

    cache_lock();
    for (cu_qw_model *p = g_qw_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            free_qw_model(qm);
            return p;
        }
    }
    qm->refs = 1;
    qm->next = g_qw_cache;
    g_qw_cache = qm;
    cache_unlock();
    return qm;
}

static void put_qw_model(cu_qw_model *qm) {
    if (!qm) return;
    int do_free = 0;
    cache_lock();
    if (--qm->refs == 0 && qm->released) {
        cu_qw_model **pp = &g_qw_cache;
        while (*pp && *pp != qm) pp = &(*pp)->next;
        if (*pp == qm) *pp = qm->next;
        do_free = 1;
    }
    cache_unlock();
    if (do_free) free_qw_model(qm);
}

void pk_cu_qwen_release(const pk_model *m) {
    cu_qw_model *dead = NULL;
    cache_lock();
    cu_qw_model **pp = &g_qw_cache;
    while (*pp) {
        cu_qw_model *p = *pp;
        if (p->m == m) {
            p->released = 1;
            if (p->refs == 0) {
                *pp = p->next;
                p->next = dead;
                dead = p;
                continue;
            }
        }
        pp = &p->next;
    }
    cache_unlock();
    while (dead) {
        cu_qw_model *nx = dead->next;
        free_qw_model(dead);
        dead = nx;
    }
}

/* ------------------------------------------- per-transcriber workspace --- */

/* Layout of fixed GPU decoder metadata buffer (64 u32s = 256 bytes):
 *   [0..15]  slots
 *   [16..31] in_toks
 *   [32..47] pos
 *   [48..63] out_toks
 */
#define QW_META_SLOTS_OFF  (0u  * sizeof(uint32_t))
#define QW_META_IN_OFF     (16u * sizeof(uint32_t))
#define QW_META_POS_OFF    (32u * sizeof(uint32_t))
#define QW_META_OUT_OFF    (48u * sizeof(uint32_t))
#define QW_META_BYTES      (64u * sizeof(uint32_t))

struct pk_cu_qwen {
    pk_cu_ctx   *c;
    cu_qw_model *qm;
    pk_gpu_info  info;
    CUstream     stream;

    uint32_t    *h_meta;
    int          h_pinned;

    /* Prefill / ForcedAligner transient workspace */
    uint32_t     pf_max_P;
    uint32_t     pf_max_A;
    uint32_t     pf_max_ts;
    uint32_t    *h_aidx;
    uint32_t     h_aidx_cap;

    pk_cu_buf    b_pf_prompt, b_pf_aidx, b_pf_audio;
    pk_cu_buf    b_pf_h, b_pf_q, b_pf_k, b_pf_v, b_pf_g, b_pf_u;
    pk_cu_buf    b_pf_cos, b_pf_sin, b_pf_au, b_pf_ad;
    pk_cu_buf    b_pf_ts_idx, b_pf_gather, b_pf_logits, b_pf_pred;

    /* Persistent autoregressive decode KV cache & CUDA Graph cache */
    uint32_t     dec_slots;
    uint32_t     dec_max_tokens;
    pk_cu_buf    b_dec_meta;
    pk_cu_buf    b_dec_h, b_dec_q, b_dec_k, b_dec_v, b_dec_o, b_dec_g, b_dec_u;
    pk_cu_buf    b_dec_cos, b_dec_sin, b_dec_au, b_dec_ad, b_dec_logits;
    pk_cu_buf    b_dec_sk, b_dec_sv;
    CUgraphExec  dec_graphs[QW_DEC_MAX_BATCH + 1u];
};

static void destroy_dec_graphs(pk_cu_qwen *g) {
    pk_cu_ctx *c = g->c;
    int ok = c && !atomic_load(&c->lost) && c->cuGraphExecDestroy && pk_cu_bind(c) == 0;
    for (uint32_t i = 0; i <= QW_DEC_MAX_BATCH; i++) {
        if (g->dec_graphs[i]) {
            if (ok) c->cuGraphExecDestroy(g->dec_graphs[i]);
            g->dec_graphs[i] = NULL;
        }
    }
}

static void free_dec_ws(pk_cu_qwen *g) {
    pk_cu_ctx *c = g->c;
    destroy_dec_graphs(g);
    pk_cu_buf_free(c, &g->b_dec_meta);
    pk_cu_buf_free(c, &g->b_dec_h);
    pk_cu_buf_free(c, &g->b_dec_q);
    pk_cu_buf_free(c, &g->b_dec_k);
    pk_cu_buf_free(c, &g->b_dec_v);
    pk_cu_buf_free(c, &g->b_dec_o);
    pk_cu_buf_free(c, &g->b_dec_g);
    pk_cu_buf_free(c, &g->b_dec_u);
    pk_cu_buf_free(c, &g->b_dec_cos);
    pk_cu_buf_free(c, &g->b_dec_sin);
    pk_cu_buf_free(c, &g->b_dec_au);
    pk_cu_buf_free(c, &g->b_dec_ad);
    pk_cu_buf_free(c, &g->b_dec_logits);
    pk_cu_buf_free(c, &g->b_dec_sk);
    pk_cu_buf_free(c, &g->b_dec_sv);
    g->dec_slots = 0;
    g->dec_max_tokens = 0;
}

static void free_pf_ws(pk_cu_qwen *g) {
    pk_cu_ctx *c = g->c;
    pk_cu_buf_free(c, &g->b_pf_prompt);
    pk_cu_buf_free(c, &g->b_pf_aidx);
    pk_cu_buf_free(c, &g->b_pf_audio);
    pk_cu_buf_free(c, &g->b_pf_h);
    pk_cu_buf_free(c, &g->b_pf_q);
    pk_cu_buf_free(c, &g->b_pf_k);
    pk_cu_buf_free(c, &g->b_pf_v);
    pk_cu_buf_free(c, &g->b_pf_g);
    pk_cu_buf_free(c, &g->b_pf_u);
    pk_cu_buf_free(c, &g->b_pf_cos);
    pk_cu_buf_free(c, &g->b_pf_sin);
    pk_cu_buf_free(c, &g->b_pf_au);
    pk_cu_buf_free(c, &g->b_pf_ad);
    pk_cu_buf_free(c, &g->b_pf_ts_idx);
    pk_cu_buf_free(c, &g->b_pf_gather);
    pk_cu_buf_free(c, &g->b_pf_logits);
    pk_cu_buf_free(c, &g->b_pf_pred);
    g->pf_max_P = 0;
    g->pf_max_A = 0;
    g->pf_max_ts = 0;
}

static int ensure_pf_ws(pk_cu_qwen *g, uint32_t P, uint32_t A, uint32_t n_ts) {
    uint32_t Pc = P < 64u ? 64u : ((P + 63u) & ~63u);
    uint32_t Ac = A < 16u ? 16u : ((A + 31u) & ~31u);
    uint32_t tc = n_ts < 1u ? 1u : ((n_ts + 31u) & ~31u);
    if (Pc <= g->pf_max_P && Ac <= g->pf_max_A && tc <= g->pf_max_ts)
        return 0;

    if (Pc < g->pf_max_P)  Pc = g->pf_max_P;
    if (Ac < g->pf_max_A)  Ac = g->pf_max_A;
    if (tc < g->pf_max_ts) tc = g->pf_max_ts;
    free_pf_ws(g);

    pk_cu_ctx      *c = g->c;
    const pk_qwenw *w = g->qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t Q = QH * HD, KV = KH * HD, lmR = g->qm->lm.R;

    size_t max_w = H;
    if (Q > max_w)   max_w = Q;
    if (Pff > max_w) max_w = Pff;
    size_t au_el = (size_t)Pc * max_w;
    if ((size_t)tc * H > au_el) au_el = (size_t)tc * H;

    int ok = pk_cu_buf_alloc(c, &g->b_pf_prompt, (size_t)Pc * sizeof(uint32_t)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_aidx,   (size_t)Pc * sizeof(uint32_t)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_audio,  (size_t)Ac * H * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_h,      (size_t)Pc * H * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_q,      (size_t)Pc * Q * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_k,      (size_t)Pc * KV * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_v,      (size_t)Pc * KV * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_g,      (size_t)Pc * Pff * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_u,      (size_t)Pc * Pff * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_cos,    (size_t)Pc * (HD / 2u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_sin,    (size_t)Pc * (HD / 2u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_au,     au_el) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_ad,     (au_el / 32u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_ts_idx, (size_t)tc * sizeof(uint32_t)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_gather, (size_t)tc * H * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_logits, (size_t)tc * lmR * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pf_pred,   (size_t)tc * sizeof(uint32_t)) == 0;
    if (!ok) {
        free_pf_ws(g);
        return -1;
    }
    g->pf_max_P = Pc;
    g->pf_max_A = Ac;
    g->pf_max_ts = tc;
    return 0;
}

/* ----------------------------------------------------------- public API --- */

pk_cu_qwen *pk_cu_qwen_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!qwen_dec_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Qwen geometry not supported on CUDA");
        }
        return NULL;
    }
    if (mode == PK_GPU_MODE_AUTO && m->qwen->H < 256u) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "tiny model runs on CPU");
        }
        return NULL;
    }

    pk_gpu_info gi;
    pk_cu_ctx *c = pk_cu_acquire(mode == PK_GPU_MODE_FORCE, &gi);
    if (!c) {
        if (info_out) *info_out = gi;
        return NULL;
    }
    if (mode == PK_GPU_MODE_AUTO && !gi.asr) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "unified GPU not enabled for ASR");
        }
        return NULL;
    }
    if (!c->fn.qw_embed_prompt || !c->fn.qw_prefill_kv_store || !c->fn.qw_prefill_attn_tf32_dk128
        || !c->fn.qw_dec_self_attn_g2 || !c->fn.qw_gather_rows || !c->fn.qw_argmax_strided) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Qwen CUDA kernels missing");
        }
        return NULL;
    }

    uint64_t need = estimate_weight_bytes(m) + 256ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_cu_avail_bytes(c) / 100ull) * 85ull;
    if (need > cap) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "insufficient GPU memory");
        }
        return NULL;
    }

    cu_qw_model *qm = get_qw_model(c, m, c->tier);
    if (!qm) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "CUDA weight upload failed");
        }
        return NULL;
    }

    pk_cu_qwen *g = calloc(1, sizeof *g);
    if (!g) { put_qw_model(qm); return NULL; }
    g->c = c;
    g->qm = qm;
    g->info = gi;
    if (pk_cu_bind(c) != 0
        || c->cuStreamCreate(&g->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        pk_cu_qwen_free(g);
        return NULL;
    }
    if (c->cuMemAllocHost && c->cuMemAllocHost((void **)&g->h_meta, QW_META_BYTES) == CUDA_SUCCESS) {
        g->h_pinned = 1;
    } else {
        g->h_meta = calloc(1, QW_META_BYTES);
        g->h_pinned = 0;
    }
    if (!g->h_meta) {
        pk_cu_qwen_free(g);
        return NULL;
    }
    if (info_out) *info_out = g->info;
    return g;
}

void pk_cu_qwen_free(pk_cu_qwen *g) {
    if (!g) return;
    free_dec_ws(g);
    free_pf_ws(g);
    free(g->h_aidx);
    if (g->h_meta) {
        if (g->h_pinned) {
            if (g->c && !atomic_load(&g->c->lost) && g->c->cuMemFreeHost && pk_cu_bind(g->c) == 0)
                g->c->cuMemFreeHost(g->h_meta);
        } else {
            free(g->h_meta);
        }
        g->h_meta = NULL;
    }
    if (g->c && !atomic_load(&g->c->lost) && pk_cu_bind(g->c) == 0) {
        if (g->stream) g->c->cuStreamDestroy(g->stream);
    }
    put_qw_model(g->qm);
    free(g);
}

int pk_cu_qwen_info(const pk_cu_qwen *g, pk_gpu_info *out) {
    return g && pk_cu_context_info(g->c, &g->info, out);
}

/* ------------------------------------------- kernel launch helpers --- */

static inline CUresult launch_rms(pk_cu_qwen *g, CUdeviceptr x, CUdeviceptr au, CUdeviceptr ad,
                                  uint32_t T, uint32_t D, uint32_t w_off, float eps) {
    CUdeviceptr par = g->qm->f_buf.ptr, outf = x;
    uint32_t b_off = 0u, mode = 1u | 4u; /* RMSNorm + PK_Q8 */
    void *p[11] = { &x, &par, &outf, &au, &ad, &T, &D, &w_off, &b_off, &mode, &eps };
    return g->c->cuLaunchKernel(g->c->fn.layernorm, T, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_pf_gemm(pk_cu_qwen *g, const cu_mat *mat, CUdeviceptr out,
                                      uint32_t T, uint32_t flags) {
    return pk_cu_launch_gemm(g->c, g->stream, g->qm->tier,
                             g->qm->w_buf.ptr, g->qm->f_buf.ptr, g->b_pf_au.ptr, g->b_pf_ad.ptr,
                             out, mat->R, mat->K, T, mat->R, mat->w_off, mat->ws_off, 0u, flags);
}

static inline CUresult dec_launch_gemm(pk_cu_qwen *g, const cu_mat *mat, CUdeviceptr au, CUdeviceptr ad,
                                       CUdeviceptr out, uint32_t T, uint32_t flags) {
    CUdeviceptr wp = g->qm->w_buf.ptr, fp = g->qm->f_buf.ptr;
    uint32_t R = mat->R, K = mat->K, os = mat->R, wo = mat->w_off, wso = mat->ws_off;
    void *p[12] = { &wp, &fp, &au, &ad, &out, &R, &K, &T, &os, &wo, &wso, &flags };
    if (g->qm->tier == PK_CU_TIER_1_Q8_MMA && g->c->fn.dec_gemm_q8_mma && T >= 2u && T <= 16u)
        return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8_mma, R / 16u, 1u, 1u,
                                    256, 1, 1, 0, g->stream, p, NULL);
    return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8, R / 16u, (T + 3u) / 4u, 1,
                                256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult dec_launch_qkv(pk_cu_qwen *g, const cu_mat *mq, const cu_mat *mk,
                                      const cu_mat *mv, uint32_t T) {
    CUdeviceptr wp = g->qm->w_buf.ptr, fp = g->qm->f_buf.ptr;
    uint32_t Rq = mq->R, Rk = mk->R, Rv = mv->R, K = mq->K;
    uint32_t wq = mq->w_off, wsq = mq->ws_off;
    uint32_t wk = mk->w_off, wsk = mk->ws_off;
    uint32_t wv = mv->w_off, wsv = mv->ws_off;
    void *p[18] = { &wp, &fp, &g->b_dec_au.ptr, &g->b_dec_ad.ptr,
                    &g->b_dec_q.ptr, &g->b_dec_k.ptr, &g->b_dec_v.ptr,
                    &Rq, &Rk, &Rv, &K, &T, &wq, &wsq, &wk, &wsk, &wv, &wsv };
    if (g->qm->tier == PK_CU_TIER_1_Q8_MMA && g->c->fn.dec_gemm_q8_qkv_mma && T >= 2u && T <= 16u)
        return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8_qkv_mma, (Rq + Rk + Rv) / 16u, 1u, 1u,
                                    256, 1, 1, 0, g->stream, p, NULL);
    return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8_qkv, (Rq + Rk + Rv) / 16u, (T + 3u) / 4u, 1,
                                256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult dec_launch_pair(pk_cu_qwen *g, const cu_mat *m0, const cu_mat *m1,
                                       CUdeviceptr out0, CUdeviceptr out1, uint32_t T) {
    CUdeviceptr wp = g->qm->w_buf.ptr, fp = g->qm->f_buf.ptr;
    uint32_t R0 = m0->R, R1 = m1->R, K = m0->K;
    uint32_t w0 = m0->w_off, ws0 = m0->ws_off;
    uint32_t w1 = m1->w_off, ws1 = m1->ws_off;
    void *p[14] = { &wp, &fp, &g->b_dec_au.ptr, &g->b_dec_ad.ptr,
                    &out0, &out1, &R0, &R1, &K, &T, &w0, &ws0, &w1, &ws1 };
    if (g->qm->tier == PK_CU_TIER_1_Q8_MMA && g->c->fn.dec_gemm_q8_pair_mma && T >= 2u && T <= 16u)
        return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8_pair_mma, (R0 + R1) / 16u, 1u, 1u,
                                    256, 1, 1, 0, g->stream, p, NULL);
    return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8_pair, (R0 + R1) / 16u, (T + 3u) / 4u, 1,
                                256, 1, 1, 0, g->stream, p, NULL);
}

/* ------------------------------------------- decode KV setup & steps --- */

int pk_cu_qwen_decode_setup(pk_cu_qwen *g, uint32_t n_slots, uint32_t max_tokens) {
    if (!g || atomic_load(&g->c->lost) || n_slots == 0 || n_slots > QW_DEC_MAX_BATCH || max_tokens == 0)
        return -1;
    if (pk_cu_bind(g->c) != 0) return -1;

    uint32_t mt = (max_tokens + 31u) & ~31u;
    if (mt < 64u) mt = 64u;
    if (n_slots <= g->dec_slots && mt <= g->dec_max_tokens)
        return 0;

    uint32_t sc = n_slots > g->dec_slots ? n_slots : g->dec_slots;
    if (mt < g->dec_max_tokens) mt = g->dec_max_tokens;
    free_dec_ws(g);

    pk_cu_ctx      *c = g->c;
    const pk_qwenw *w = g->qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t Q = QH * HD, KV = KH * HD, DL = w->dec_layers, lmR = g->qm->lm.R;

    size_t sk_bytes = (size_t)sc * DL * KH * mt * HD * sizeof(float);
    size_t max_w = H;
    if (Q > max_w)   max_w = Q;
    if (Pff > max_w) max_w = Pff;
    size_t au_el = (size_t)QW_DEC_MAX_BATCH * max_w;

    uint64_t need = 2ull * sk_bytes
                  + (size_t)QW_DEC_MAX_BATCH * (H + 2u * Q + 2u * KV + 2u * Pff + lmR + HD) * sizeof(float)
                  + au_el + (au_el / 32u) * sizeof(float) + 64ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_cu_avail_bytes(c) / 100ull) * 85ull;
    if (need > cap)
        return -1;

    int ok = pk_cu_buf_alloc(c, &g->b_dec_meta,   QW_META_BYTES) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_h,      (size_t)QW_DEC_MAX_BATCH * H * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_q,      (size_t)QW_DEC_MAX_BATCH * Q * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_k,      (size_t)QW_DEC_MAX_BATCH * KV * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_v,      (size_t)QW_DEC_MAX_BATCH * KV * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_o,      (size_t)QW_DEC_MAX_BATCH * Q * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_g,      (size_t)QW_DEC_MAX_BATCH * Pff * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_u,      (size_t)QW_DEC_MAX_BATCH * Pff * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_cos,    (size_t)QW_DEC_MAX_BATCH * (HD / 2u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_sin,    (size_t)QW_DEC_MAX_BATCH * (HD / 2u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_au,     au_el) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_ad,     (au_el / 32u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_logits, (size_t)QW_DEC_MAX_BATCH * lmR * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_sk,     sk_bytes) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_sv,     sk_bytes) == 0;
    if (!ok) {
        free_dec_ws(g);
        return -1;
    }
    g->dec_slots = sc;
    g->dec_max_tokens = mt;
    return 0;
}

static CUresult run_prefill_layers(pk_cu_qwen *g, uint32_t slot,
                                   const uint32_t *prompt, uint32_t P,
                                   const float *audio, uint32_t A, int store_kv) {
    pk_cu_ctx         *c  = g->c;
    const cu_qw_model *qm = g->qm;
    const pk_qwenw    *w  = qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t DL = w->dec_layers, MT = store_kv ? g->dec_max_tokens : 0u;
    const float eps = w->rms_eps, scale = 1.0f / sqrtf((float)HD);

    if (P > g->h_aidx_cap) {
        uint32_t *na = malloc((size_t)P * sizeof *na);
        if (!na) return CUDA_ERROR_OUT_OF_MEMORY;
        free(g->h_aidx);
        g->h_aidx = na;
        g->h_aidx_cap = P;
    }
    uint32_t next_a = 0;
    for (uint32_t i = 0; i < P; i++) {
        if (prompt[i] == w->audio_pad && next_a < A)
            g->h_aidx[i] = next_a++;
        else
            g->h_aidx[i] = UINT32_MAX;
    }

    CUresult cr = c->cuMemcpyHtoDAsync(g->b_pf_prompt.ptr, prompt, (size_t)P * sizeof(uint32_t), g->stream);
    if (cr == CUDA_SUCCESS)
        cr = c->cuMemcpyHtoDAsync(g->b_pf_aidx.ptr, g->h_aidx, (size_t)P * sizeof(uint32_t), g->stream);
    if (cr == CUDA_SUCCESS && A > 0 && audio)
        cr = c->cuMemcpyHtoDAsync(g->b_pf_audio.ptr, audio, (size_t)A * H * sizeof(float), g->stream);

    if (cr == CUDA_SUCCESS) {
        CUdeviceptr wp = qm->w_buf.ptr, fp = qm->f_buf.ptr;
        uint32_t p_ = P, h_ = H, hd_ = HD, pos0 = 0u;
        uint32_t ew = qm->embed_w_off, ews = qm->embed_ws_off, ro = qm->rope_off;
        uint32_t isf = (uint32_t)qm->embed_f32;
        void *p[16] = { &wp, &fp, &g->b_pf_prompt.ptr, &g->b_pf_aidx.ptr, &g->b_pf_audio.ptr,
                        &g->b_pf_h.ptr, &g->b_pf_cos.ptr, &g->b_pf_sin.ptr,
                        &p_, &h_, &hd_, &pos0, &ew, &ews, &ro, &isf };
        cr = c->cuLaunchKernel(c->fn.qw_embed_prompt, P, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
    }

    CUdeviceptr sk = store_kv ? g->b_dec_sk.ptr : 0;
    CUdeviceptr sv = store_kv ? g->b_dec_sv.ptr : 0;
    CUdeviceptr fp = qm->f_buf.ptr;

    for (uint32_t l = 0; l < DL && cr == CUDA_SUCCESS; l++) {
        const cu_qw_dec_layer *L = &qm->layers[l];

        cr = launch_rms(g, g->b_pf_h.ptr, g->b_pf_au.ptr, g->b_pf_ad.ptr, P, H, L->in_n, eps);
        if (cr == CUDA_SUCCESS) cr = launch_pf_gemm(g, &L->q, g->b_pf_q.ptr, P, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_pf_gemm(g, &L->k, g->b_pf_k.ptr, P, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_pf_gemm(g, &L->v, g->b_pf_v.ptr, P, 0u);
        if (cr == CUDA_SUCCESS) {
            uint32_t p_ = P, sl_ = slot, l_ = l, dl_ = DL, qh_ = QH, kh_ = KH, hd_ = HD;
            uint32_t mt_ = MT, pos0 = 0u, qno = L->qn, kno = L->kn;
            float e_ = eps;
            void *p[20] = { &g->b_pf_q.ptr, &g->b_pf_k.ptr, &g->b_pf_v.ptr,
                            &sk, &sv, &fp, &g->b_pf_cos.ptr, &g->b_pf_sin.ptr,
                            &p_, &sl_, &l_, &dl_, &qh_, &kh_, &hd_, &mt_,
                            &pos0, &qno, &kno, &e_ };
            cr = c->cuLaunchKernel(c->fn.qw_prefill_kv_store, QH + KH, P, 1,
                                   128, 1, 1, 0, g->stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr out_unused = 0;
            uint32_t t_ = P, qh_ = QH, kh_ = KH;
            float sc = scale;
            void *p[10] = { &g->b_pf_q.ptr, &g->b_pf_k.ptr, &g->b_pf_v.ptr,
                            &out_unused, &g->b_pf_au.ptr, &g->b_pf_ad.ptr,
                            &t_, &qh_, &kh_, &sc };
            cr = c->cuLaunchKernel(c->fn.qw_prefill_attn_tf32_dk128, QH, (P + 15u) / 16u, 1,
                                   32, 1, 1, 0, g->stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS) cr = launch_pf_gemm(g, &L->o, g->b_pf_h.ptr, P, 2u);

        if (cr == CUDA_SUCCESS) cr = launch_rms(g, g->b_pf_h.ptr, g->b_pf_au.ptr, g->b_pf_ad.ptr, P, H, L->post_n, eps);
        if (cr == CUDA_SUCCESS) cr = launch_pf_gemm(g, &L->gate, g->b_pf_g.ptr, P, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_pf_gemm(g, &L->up,   g->b_pf_u.ptr, P, 0u);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr out_unused = 0;
            uint32_t t_ = P, pf_ = Pff, md = 1u;
            void *p[8] = { &g->b_pf_g.ptr, &g->b_pf_u.ptr, &out_unused,
                           &g->b_pf_au.ptr, &g->b_pf_ad.ptr, &t_, &pf_, &md };
            cr = c->cuLaunchKernel(c->fn.cohere_swiglu, (P * (Pff / 32u) + 31u) / 32u, 1, 1,
                                   256, 1, 1, 0, g->stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS) cr = launch_pf_gemm(g, &L->down, g->b_pf_h.ptr, P, 2u);
    }
    return cr;
}

int pk_cu_qwen_prefill(pk_cu_qwen *g, uint32_t slot,
                       const uint32_t *prompt, uint32_t P,
                       const float *audio, uint32_t A,
                       uint32_t *first_tok_out) {
    if (!g || atomic_load(&g->c->lost) || !prompt || !first_tok_out || P == 0)
        return -1;
    if (slot >= g->dec_slots || P > g->dec_max_tokens)
        return -1;
    if (pk_cu_bind(g->c) != 0 || ensure_pf_ws(g, P, A, 1u) != 0)
        return -1;

    pk_cu_ctx         *c  = g->c;
    const cu_qw_model *qm = g->qm;
    const pk_qwenw    *w  = qm->m->qwen;
    const uint32_t H = w->H;

    CUresult cr = run_prefill_layers(g, slot, prompt, P, audio, A, 1);
    if (cr == CUDA_SUCCESS) {
        CUdeviceptr h_last = g->b_pf_h.ptr + (size_t)(P - 1u) * H * sizeof(float);
        cr = launch_rms(g, h_last, g->b_pf_au.ptr, g->b_pf_ad.ptr, 1u, H, qm->norm_off, w->rms_eps);
    }
    if (cr == CUDA_SUCCESS)
        cr = dec_launch_gemm(g, &qm->lm, g->b_pf_au.ptr, g->b_pf_ad.ptr, g->b_pf_logits.ptr, 1u, 0u);
    if (cr == CUDA_SUCCESS) {
        uint32_t nr = 1u, ls = qm->lm.R, nc = w->n_classes;
        void *p[5] = { &g->b_pf_logits.ptr, &g->b_pf_pred.ptr, &nr, &ls, &nc };
        cr = c->cuLaunchKernel(c->fn.qw_argmax_strided, 1u, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
    }
    if (cr == CUDA_SUCCESS)
        cr = c->cuMemcpyDtoHAsync(&g->h_meta[48u], g->b_pf_pred.ptr, sizeof(uint32_t), g->stream);
    if (cr != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA Qwen prefill failed");
        return -1;
    }
    if (pk_cu_stream_sync(c, g->stream) != 0)
        return -1;
    *first_tok_out = g->h_meta[48u];
    return 0;
}

int pk_cu_qwen_align_pass(pk_cu_qwen *g,
                          const uint32_t *prompt, uint32_t P,
                          const float *audio, uint32_t A,
                          const uint32_t *ts_pos, uint32_t n_ts,
                          uint32_t *pred_out) {
    if (!g || atomic_load(&g->c->lost) || !prompt || P == 0)
        return -1;
    if (n_ts == 0)
        return 0;
    if (!ts_pos || !pred_out)
        return -1;
    if (pk_cu_bind(g->c) != 0 || ensure_pf_ws(g, P, A, n_ts) != 0)
        return -1;

    pk_cu_ctx         *c  = g->c;
    const cu_qw_model *qm = g->qm;
    const pk_qwenw    *w  = qm->m->qwen;
    const uint32_t H = w->H;

    CUresult cr = run_prefill_layers(g, 0u, prompt, P, audio, A, 0);
    if (cr == CUDA_SUCCESS)
        cr = c->cuMemcpyHtoDAsync(g->b_pf_ts_idx.ptr, ts_pos, (size_t)n_ts * sizeof(uint32_t), g->stream);
    if (cr == CUDA_SUCCESS) {
        uint32_t nt = n_ts, h_ = H;
        void *p[5] = { &g->b_pf_h.ptr, &g->b_pf_ts_idx.ptr, &g->b_pf_gather.ptr, &nt, &h_ };
        cr = c->cuLaunchKernel(c->fn.qw_gather_rows, n_ts, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
    }
    if (cr == CUDA_SUCCESS)
        cr = launch_rms(g, g->b_pf_gather.ptr, g->b_pf_au.ptr, g->b_pf_ad.ptr, n_ts, H, qm->norm_off, w->rms_eps);
    if (cr == CUDA_SUCCESS)
        cr = launch_pf_gemm(g, &qm->lm, g->b_pf_logits.ptr, n_ts, 0u);
    if (cr == CUDA_SUCCESS) {
        uint32_t nr = n_ts, ls = qm->lm.R, nc = w->n_classes;
        void *p[5] = { &g->b_pf_logits.ptr, &g->b_pf_pred.ptr, &nr, &ls, &nc };
        cr = c->cuLaunchKernel(c->fn.qw_argmax_strided, n_ts, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
    }
    if (cr == CUDA_SUCCESS)
        cr = c->cuMemcpyDtoHAsync(pred_out, g->b_pf_pred.ptr, (size_t)n_ts * sizeof(uint32_t), g->stream);
    if (cr != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA Qwen align pass failed");
        return -1;
    }
    if (pk_cu_stream_sync(c, g->stream) != 0)
        return -1;
    return 0;
}

static CUresult record_dec_step(pk_cu_qwen *g, uint32_t n_run) {
    pk_cu_ctx         *c  = g->c;
    const cu_qw_model *qm = g->qm;
    const pk_qwenw    *w  = qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t DL = w->dec_layers, MT = g->dec_max_tokens;
    const float eps = w->rms_eps, scale = 1.0f / sqrtf((float)HD);

    CUdeviceptr wp      = qm->w_buf.ptr;
    CUdeviceptr fp      = qm->f_buf.ptr;
    CUdeviceptr d_slots = g->b_dec_meta.ptr + QW_META_SLOTS_OFF;
    CUdeviceptr d_in    = g->b_dec_meta.ptr + QW_META_IN_OFF;
    CUdeviceptr d_pos   = g->b_dec_meta.ptr + QW_META_POS_OFF;
    CUdeviceptr d_out   = g->b_dec_meta.ptr + QW_META_OUT_OFF;

    CUresult cr;
    {
        uint32_t nr = n_run, h_ = H, hd_ = HD;
        uint32_t ew = qm->embed_w_off, ews = qm->embed_ws_off, ro = qm->rope_off;
        uint32_t isf = (uint32_t)qm->embed_f32;
        void *p[14] = { &wp, &fp, &d_in, &d_pos,
                        &g->b_dec_h.ptr, &g->b_dec_cos.ptr, &g->b_dec_sin.ptr,
                        &nr, &h_, &hd_, &ew, &ews, &ro, &isf };
        cr = c->cuLaunchKernel(c->fn.dec_embed_step, n_run, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
    }

    for (uint32_t l = 0; l < DL && cr == CUDA_SUCCESS; l++) {
        const cu_qw_dec_layer *L = &qm->layers[l];

        cr = launch_rms(g, g->b_dec_h.ptr, g->b_dec_au.ptr, g->b_dec_ad.ptr, n_run, H, L->in_n, eps);
        if (cr == CUDA_SUCCESS) cr = dec_launch_qkv(g, &L->q, &L->k, &L->v, n_run);
        if (cr == CUDA_SUCCESS) {
            uint32_t l_ = l, dl_ = DL, qh_ = QH, kh_ = KH, hd_ = HD, mt_ = MT;
            uint32_t qno = L->qn, kno = L->kn;
            float e_ = eps;
            void *p[19] = { &g->b_dec_q.ptr, &g->b_dec_k.ptr, &g->b_dec_v.ptr,
                            &g->b_dec_sk.ptr, &g->b_dec_sv.ptr, &fp,
                            &g->b_dec_cos.ptr, &g->b_dec_sin.ptr, &d_slots, &d_pos,
                            &l_, &dl_, &qh_, &kh_, &hd_, &mt_, &qno, &kno, &e_ };
            cr = c->cuLaunchKernel(c->fn.dec_self_kv_store, QH + KH, n_run, 1,
                                   128, 1, 1, 0, g->stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS) {
            uint32_t l_ = l, dl_ = DL, qh_ = QH, kh_ = KH, mt_ = MT;
            float sc = scale;
            void *p[13] = { &g->b_dec_q.ptr, &g->b_dec_sk.ptr, &g->b_dec_sv.ptr,
                            &g->b_dec_au.ptr, &g->b_dec_ad.ptr,
                            &d_slots, &d_pos, &l_, &dl_, &qh_, &kh_, &mt_, &sc };
            if (QH == 2u * KH)
                cr = c->cuLaunchKernel(c->fn.qw_dec_self_attn_g2, KH, n_run, 1,
                                       256, 1, 1, 0, g->stream, p, NULL);
            else
                cr = c->cuLaunchKernel(c->fn.dec_self_attn, QH, n_run, 1,
                                       128, 1, 1, 0, g->stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS)
            cr = dec_launch_gemm(g, &L->o, g->b_dec_au.ptr, g->b_dec_ad.ptr, g->b_dec_h.ptr, n_run, 2u);

        if (cr == CUDA_SUCCESS)
            cr = launch_rms(g, g->b_dec_h.ptr, g->b_dec_au.ptr, g->b_dec_ad.ptr, n_run, H, L->post_n, eps);
        if (cr == CUDA_SUCCESS)
            cr = dec_launch_pair(g, &L->gate, &L->up, g->b_dec_g.ptr, g->b_dec_u.ptr, n_run);
        if (cr == CUDA_SUCCESS) {
            uint32_t nr = n_run, pf_ = Pff, md = 1u;
            void *p[8] = { &g->b_dec_g.ptr, &g->b_dec_u.ptr, &g->b_dec_o.ptr,
                           &g->b_dec_au.ptr, &g->b_dec_ad.ptr, &nr, &pf_, &md };
            cr = c->cuLaunchKernel(c->fn.cohere_swiglu, (n_run * (Pff / 32u) + 31u) / 32u, 1, 1,
                                   256, 1, 1, 0, g->stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS)
            cr = dec_launch_gemm(g, &L->down, g->b_dec_au.ptr, g->b_dec_ad.ptr, g->b_dec_h.ptr, n_run, 2u);
    }

    if (cr == CUDA_SUCCESS)
        cr = launch_rms(g, g->b_dec_h.ptr, g->b_dec_au.ptr, g->b_dec_ad.ptr, n_run, H, qm->norm_off, eps);
    if (cr == CUDA_SUCCESS)
        cr = dec_launch_gemm(g, &qm->lm, g->b_dec_au.ptr, g->b_dec_ad.ptr, g->b_dec_logits.ptr, n_run, 0u);
    if (cr == CUDA_SUCCESS) {
        uint32_t nr = n_run, ls = qm->lm.R, nc = w->n_classes;
        void *p[5] = { &g->b_dec_logits.ptr, &d_out, &nr, &ls, &nc };
        cr = c->cuLaunchKernel(c->fn.qw_argmax_strided, n_run, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
    }
    return cr;
}

int pk_cu_qwen_decode_step(pk_cu_qwen *g, uint32_t n_run, const uint32_t *slots,
                           const uint32_t *in_toks, const uint32_t *pos, uint32_t *out_toks) {
    if (!g || atomic_load(&g->c->lost) || !slots || !in_toks || !pos || !out_toks)
        return -1;
    if (n_run == 0 || n_run > QW_DEC_MAX_BATCH || n_run > g->dec_slots)
        return -1;
    if (pk_cu_bind(g->c) != 0) return -1;

    pk_cu_ctx *c = g->c;
    for (uint32_t i = 0; i < n_run; i++) {
        if (slots[i] >= g->dec_slots || pos[i] >= g->dec_max_tokens)
            return -1;
        g->h_meta[0u  + i] = slots[i];
        g->h_meta[16u + i] = in_toks[i];
        g->h_meta[32u + i] = pos[i];
    }

    if (c->has_graphs && !g->dec_graphs[n_run]) {
        CUgraph graph = NULL;
        if (c->cuStreamBeginCapture(g->stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
            CUresult rcr = record_dec_step(g, n_run);
            CUresult ecr = c->cuStreamEndCapture(g->stream, &graph);
            if (rcr == CUDA_SUCCESS && ecr == CUDA_SUCCESS && graph) {
                CUgraphExec exec = NULL;
                CUresult icr = c->cuGraphInstantiateWithFlags
                    ? c->cuGraphInstantiateWithFlags(&exec, graph, 0)
                    : c->cuGraphInstantiate(&exec, graph, NULL, NULL, 0);
                c->cuGraphDestroy(graph);
                if (icr == CUDA_SUCCESS && exec)
                    g->dec_graphs[n_run] = exec;
            } else if (graph) {
                c->cuGraphDestroy(graph);
            }
        }
    }

    CUresult cr = c->cuMemcpyHtoDAsync(g->b_dec_meta.ptr, g->h_meta,
                                       48u * sizeof(uint32_t), g->stream);
    if (cr == CUDA_SUCCESS) {
        if (g->dec_graphs[n_run])
            cr = c->cuGraphLaunch(g->dec_graphs[n_run], g->stream);
        else
            cr = record_dec_step(g, n_run);
    }
    if (cr == CUDA_SUCCESS)
        cr = c->cuMemcpyDtoHAsync(&g->h_meta[48u], g->b_dec_meta.ptr + QW_META_OUT_OFF,
                                  (size_t)n_run * sizeof(uint32_t), g->stream);
    if (cr != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA Qwen decode step failed");
        return -1;
    }
    if (pk_cu_stream_sync(c, g->stream) != 0)
        return -1;

    memcpy(out_toks, &g->h_meta[48u], (size_t)n_run * sizeof(uint32_t));
    return 0;
}
