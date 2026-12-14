/* Cohere Transcribe 2 (nano 456M & 2B 2.15B) FastConformer encoder AND
 * CUDA-Graphed autoregressive Transformer decoder on CUDA (Driver API + PTX 7.0).
 *
 * Uses native .pkf PK_Q8 weights directly (~430 MB VRAM for nano enc+dec,
 * ~2.11 GB for 2B enc+dec — HALF the VRAM of Vulkan Tier 1 FP16!), Q8 cross-KV
 * cache matching core/cohere_decoder.c, and one captured CUgraphExec per active
 * batch size n_run in 1..16 so each autoregressive decode step runs all layers
 * + final norm + 16384-way head + argmax in a single cuGraphLaunch.
 */
#include "cu_internal.h"
#include "env.h"
#include "model.h"
#include "os.h"
#include "pkf.h"
#include "vmath.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static INIT_ONCE        g_cu_co_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_cu_co_cs;
static BOOL CALLBACK    cu_co_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_cu_co_cs);
    return TRUE;
}
static void cache_lock(void)   { InitOnceExecuteOnce(&g_cu_co_once, cu_co_cs_init, NULL, NULL); EnterCriticalSection(&g_cu_co_cs); }
static void cache_unlock(void) { LeaveCriticalSection(&g_cu_co_cs); }
#else
#include <pthread.h>
static pthread_mutex_t g_cu_co_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_cu_co_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_cu_co_mu); }
#endif

#define CO_NO_BIAS        UINT32_MAX
#define CO_DEC_MAX_BATCH  16u

typedef struct {
    uint32_t w_off;
    uint32_t ws_off;
    uint32_t R, K;
} cu_mat;

typedef struct {
    uint32_t ff1_n, ff1_gate_b, ff1_up_b, ff1_down_b;
    uint32_t att_n, qn, kn, o_b;
    uint32_t conv_n, pw1_b, dw, dw_b, pw2_b;
    uint32_t ff2_n, ff2_gate_b, ff2_up_b, ff2_down_b;
    cu_mat   ff1_gate, ff1_up, ff1_down;
    cu_mat   q, k, v, qkv, o;
    cu_mat   pw1, pw2;
    cu_mat   ff2_gate, ff2_up, ff2_down;
} cu_co_layer;

typedef struct {
    uint32_t self_n, self_qn, self_kn;
    uint32_t cross_n, cross_qn, cross_kn;
    uint32_t mlp_n;
    cu_mat   self_q, self_k, self_v, self_o;
    cu_mat   cross_q, cross_k, cross_v, cross_o;
    cu_mat   gate, up, down;
} cu_co_dec_layer;

typedef struct cu_co_model {
    const pk_model     *m;
    pk_cu_ctx          *c;
    int                 tier;
    int                 refs;
    int                 released;
    struct cu_co_model *next;

    pk_cu_buf w_buf;
    pk_cu_buf f_buf;

    /* Encoder weights */
    uint32_t     conv0_w, conv0_b, dw1_w, dw1_b, pw1_b, dw2_w, dw2_b, pw2_b, out_b, enc_norm;
    cu_mat       sub_pw1, sub_pw2, sub_out;
    cu_co_layer *layers;
    uint32_t     n_layers;

    /* Decoder weights (populated when cohere_dec_supported(m) is true) */
    int              has_dec;
    int              dec_embed_f32;
    uint32_t         dec_embed_w_off;
    uint32_t         dec_embed_ws_off;
    uint32_t         dec_rope_off;
    uint32_t         dec_norm_off;
    cu_mat           bridge;
    cu_mat           dec_head;
    cu_co_dec_layer *dec_layers;
    uint32_t         n_dec_layers;
} cu_co_model;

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

static int fvec_push_opt(fvec *v, const float *src, uint32_t n, uint32_t *off_out) {
    if (!src) { *off_out = CO_NO_BIAS; return 0; }
    return fvec_push(v, src, n, off_out);
}

typedef struct { const pk_q8 *src; cu_mat *dst; uint64_t byte_off; } mat_plan;

static int mat_q8_ok(const pk_mat *mat) {
    return mat && !mat->f && !mat->lo.q && mat->q.q && mat->q.s
        && mat->q.rows >= 16 && (mat->q.rows & 15u) == 0
        && mat->q.cols >= 32 && (mat->q.cols & 31u) == 0;
}

static int cohere_dec_supported(const pk_model *m) {
    if (!m || !m->co) return 0;
    const pk_coherew *w = m->co;
    if (w->dec_layers == 0 || !w->dl || !w->dec_rope || !w->dec_norm) return 0;
    if (w->HD != 128u || w->QH == 0 || w->KH == 0 || (w->QH % w->KH) != 0) return 0;
    if (w->H < 32 || w->H > 4096 || (w->H & 31u) != 0) return 0;
    if (w->P < 32 || (w->P & 31u) != 0) return 0;
    if (w->V < 16 || (w->V & 15u) != 0 || w->max_tokens == 0) return 0;
    if (!mat_q8_ok(&w->bridge) || !mat_q8_ok(&w->head)) return 0;
    if (!w->embedf && (!w->embed.q || !w->embed.s || w->embed.rows != w->V || w->embed.cols != w->H))
        return 0;
    for (uint32_t l = 0; l < w->dec_layers; l++) {
        const pk_co_dec *L = &w->dl[l];
        if (!L->self.norm || !L->self.qn || !L->self.kn
            || !L->cross.norm || !L->cross.qn || !L->cross.kn || !L->mlp_n)
            return 0;
        if (!mat_q8_ok(&L->self.q) || !mat_q8_ok(&L->self.k)
            || !mat_q8_ok(&L->self.v) || !mat_q8_ok(&L->self.o)
            || !mat_q8_ok(&L->cross.q) || !mat_q8_ok(&L->cross.k)
            || !mat_q8_ok(&L->cross.v) || !mat_q8_ok(&L->cross.o)
            || !mat_q8_ok(&L->gate) || !mat_q8_ok(&L->up) || !mat_q8_ok(&L->down))
            return 0;
    }
    return 1;
}

static void free_co_model(cu_co_model *cm) {
    if (!cm) return;
    pk_cu_buf_free(cm->c, &cm->w_buf);
    pk_cu_buf_free(cm->c, &cm->f_buf);
    free(cm->layers);
    free(cm->dec_layers);
    free(cm);
}

static cu_co_model *upload_co_model(pk_cu_ctx *c, const pk_model *m, int tier) {
    const pk_coherew *w = m->co;
    const uint32_t L = m->n_layers, C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = D / H, K_dw = m->conv_kernel;
    const int want_dec = cohere_dec_supported(m) && c->fn.dec_embed_step != NULL
                      && c->fn.dec_gemm_q8 != NULL && c->fn.dec_gemm_q8_qkv != NULL
                      && c->fn.dec_gemm_q8_pair != NULL && c->fn.dec_self_kv_store != NULL
                      && c->fn.dec_self_attn != NULL && c->fn.dec_cross_kv_pack != NULL
                      && c->fn.dec_cross_attn_q8 != NULL && c->fn.dec_argmax != NULL;
    const uint32_t DL = want_dec ? w->dec_layers : 0u;
    const int tied_embed = want_dec && !w->embedf
                        && w->embed.q == w->head.q.q && w->embed.s == w->head.q.s;
    const uint32_t n_mats = 3u + L * 12u + (want_dec ? (2u + DL * 11u + (!w->embedf && !tied_embed ? 1u : 0u)) : 0u);

    cu_co_model *cm   = calloc(1, sizeof *cm);
    mat_plan    *plan = calloc(n_mats, sizeof *plan);
    if (!cm || !plan) { free(cm); free(plan); return NULL; }

    cm->m = m;
    cm->c = c;
    cm->tier = tier;
    cm->n_layers = L;
    cm->layers = calloc(L, sizeof *cm->layers);
    if (!cm->layers) { free(cm); free(plan); return NULL; }
    if (want_dec) {
        cm->n_dec_layers = DL;
        cm->dec_layers = calloc(DL, sizeof *cm->dec_layers);
        if (!cm->dec_layers) { free_co_model(cm); free(plan); return NULL; }
    }

    fvec fv = {0};
    int ok = 1;
    ok &= fvec_push(&fv,     w->conv0_w,  C * 9u, &cm->conv0_w)  == 0;
    ok &= fvec_push(&fv,     w->conv0_b,  C,      &cm->conv0_b)  == 0;
    ok &= fvec_push(&fv,     w->dw1_w,    C * 9u, &cm->dw1_w)    == 0;
    ok &= fvec_push(&fv,     w->dw1_b,    C,      &cm->dw1_b)    == 0;
    ok &= fvec_push_opt(&fv, w->pw1_b,    C,      &cm->pw1_b)    == 0;
    ok &= fvec_push(&fv,     w->dw2_w,    C * 9u, &cm->dw2_w)    == 0;
    ok &= fvec_push(&fv,     w->dw2_b,    C,      &cm->dw2_b)    == 0;
    ok &= fvec_push_opt(&fv, w->pw2_b,    C,      &cm->pw2_b)    == 0;
    ok &= fvec_push_opt(&fv, w->out_b,    D,      &cm->out_b)    == 0;
    ok &= fvec_push(&fv,     w->enc_norm, D,      &cm->enc_norm) == 0;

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

    ADD_MAT(w->sub_pw1, cm->sub_pw1);
    ADD_MAT(w->sub_pw2, cm->sub_pw2);
    ADD_MAT(w->sub_out, cm->sub_out);
    for (uint32_t l = 0; l < L && ok; l++) {
        const pk_co_enc *sl = &w->el[l];
        cu_co_layer     *dl = &cm->layers[l];
        ok &= fvec_push(&fv,     sl->ff1.norm,   D,        &dl->ff1_n)      == 0;
        ok &= fvec_push_opt(&fv, sl->ff1.gate_b, F,        &dl->ff1_gate_b) == 0;
        ok &= fvec_push_opt(&fv, sl->ff1.up_b,   F,        &dl->ff1_up_b)   == 0;
        ok &= fvec_push_opt(&fv, sl->ff1.down_b, D,        &dl->ff1_down_b) == 0;
        ok &= fvec_push(&fv,     sl->att_n,      D,        &dl->att_n)      == 0;
        ok &= fvec_push(&fv,     sl->qn,         dk,       &dl->qn)         == 0;
        ok &= fvec_push(&fv,     sl->kn,         dk,       &dl->kn)         == 0;
        ok &= fvec_push_opt(&fv, sl->o_b,        D,        &dl->o_b)        == 0;
        ok &= fvec_push(&fv,     sl->conv_n,     D,        &dl->conv_n)     == 0;
        ok &= fvec_push_opt(&fv, sl->pw1_b,      2u * D,   &dl->pw1_b)      == 0;
        ok &= fvec_push(&fv,     sl->dw,         D * K_dw, &dl->dw)         == 0;
        ok &= fvec_push(&fv,     sl->dw_b,       D,        &dl->dw_b)       == 0;
        ok &= fvec_push_opt(&fv, sl->pw2_b,      D,        &dl->pw2_b)      == 0;
        ok &= fvec_push(&fv,     sl->ff2.norm,   D,        &dl->ff2_n)      == 0;
        ok &= fvec_push_opt(&fv, sl->ff2.gate_b, F,        &dl->ff2_gate_b) == 0;
        ok &= fvec_push_opt(&fv, sl->ff2.up_b,   F,        &dl->ff2_up_b)   == 0;
        ok &= fvec_push_opt(&fv, sl->ff2.down_b, D,        &dl->ff2_down_b) == 0;

        ADD_MAT(sl->ff1.gate, dl->ff1_gate);
        ADD_MAT(sl->ff1.up,   dl->ff1_up);
        ADD_MAT(sl->ff1.down, dl->ff1_down);
        ADD_MAT(sl->q,        dl->q);
        ADD_MAT(sl->k,        dl->k);
        ADD_MAT(sl->v,        dl->v);
        /* D % 32 == 0 guarantees D*D % 256 == 0, so q/k/v weights & scales are contiguous. */
        dl->qkv.w_off  = dl->q.w_off;
        dl->qkv.ws_off = dl->q.ws_off;
        dl->qkv.R      = 3u * D;
        dl->qkv.K      = D;
        ADD_MAT(sl->o,        dl->o);
        ADD_MAT(sl->pw1,      dl->pw1);
        ADD_MAT(sl->pw2,      dl->pw2);
        ADD_MAT(sl->ff2.gate, dl->ff2_gate);
        ADD_MAT(sl->ff2.up,   dl->ff2_up);
        ADD_MAT(sl->ff2.down, dl->ff2_down);
    }

    if (want_dec && ok) {
        const uint32_t dH = w->H, dHD = w->HD;
        ok &= fvec_push(&fv, w->dec_rope, dHD / 2u, &cm->dec_rope_off) == 0;
        ok &= fvec_push(&fv, w->dec_norm, dH,       &cm->dec_norm_off) == 0;
        ADD_MAT(w->bridge, cm->bridge);
        ADD_MAT(w->head,   cm->dec_head);
        if (w->embedf) {
            cm->dec_embed_f32 = 1;
            cm->dec_embed_w_off = 0;
            ok &= fvec_push(&fv, w->embedf, w->V * dH, &cm->dec_embed_ws_off) == 0;
        } else if (tied_embed) {
            cm->dec_embed_f32    = 0;
            cm->dec_embed_w_off  = cm->dec_head.w_off;
            cm->dec_embed_ws_off = cm->dec_head.ws_off;
        } else {
            cu_mat em = {0};
            ADD_Q8(&w->embed, em);
            cm->dec_embed_f32    = 0;
            cm->dec_embed_w_off  = em.w_off;
            cm->dec_embed_ws_off = em.ws_off;
        }
        for (uint32_t l = 0; l < DL && ok; l++) {
            const pk_co_dec *sl = &w->dl[l];
            cu_co_dec_layer *dl = &cm->dec_layers[l];
            ok &= fvec_push(&fv, sl->self.norm,  dH,  &dl->self_n)   == 0;
            ok &= fvec_push(&fv, sl->self.qn,    dHD, &dl->self_qn)  == 0;
            ok &= fvec_push(&fv, sl->self.kn,    dHD, &dl->self_kn)  == 0;
            ok &= fvec_push(&fv, sl->cross.norm, dH,  &dl->cross_n)  == 0;
            ok &= fvec_push(&fv, sl->cross.qn,   dHD, &dl->cross_qn) == 0;
            ok &= fvec_push(&fv, sl->cross.kn,   dHD, &dl->cross_kn) == 0;
            ok &= fvec_push(&fv, sl->mlp_n,      dH,  &dl->mlp_n)    == 0;

            ADD_MAT(sl->self.q,  dl->self_q);
            ADD_MAT(sl->self.k,  dl->self_k);
            ADD_MAT(sl->self.v,  dl->self_v);
            ADD_MAT(sl->self.o,  dl->self_o);
            ADD_MAT(sl->cross.q, dl->cross_q);
            ADD_MAT(sl->cross.k, dl->cross_k);
            ADD_MAT(sl->cross.v, dl->cross_v);
            ADD_MAT(sl->cross.o, dl->cross_o);
            ADD_MAT(sl->gate,    dl->gate);
            ADD_MAT(sl->up,      dl->up);
            ADD_MAT(sl->down,    dl->down);
        }
        cm->has_dec = ok;
    }
#undef ADD_MAT
#undef ADD_Q8

    if (!ok || w_total >= (1ull << 34)) {
        free(fv.data); free(plan); free_co_model(cm);
        return NULL;
    }

    if (pk_cu_buf_alloc(c, &cm->f_buf, (size_t)fv.len * sizeof(float)) != 0
        || pk_cu_upload(c, cm->f_buf.ptr, fv.data, (size_t)fv.len * sizeof(float)) != 0
        || pk_cu_buf_alloc(c, &cm->w_buf, (size_t)w_total) != 0)
        ok = 0;
    free(fv.data);

    if (ok && pk_cu_bind(c) == 0) {
        pk_cu_stager st;
        pk_cu_stager_init(c, &st, 16u * 1024u * 1024u);
        for (uint32_t i = 0; i < mi && ok; i++) {
            size_t sz = (size_t)plan[i].src->rows * plan[i].src->cols;
            if (pk_cu_stager_put(c, &st, cm->w_buf.ptr + plan[i].byte_off, plan[i].src->q, sz) != 0)
                ok = 0;
        }
        pk_cu_stager_free(c, &st);
    } else {
        ok = 0;
    }

    free(plan);
    if (!ok) { free_co_model(cm); return NULL; }
    return cm;
}

static cu_co_model *g_co_cache = NULL;

static cu_co_model *get_co_model(pk_cu_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (cu_co_model *p = g_co_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            return p;
        }
    }
    cache_unlock();

    cu_co_model *cm = upload_co_model(c, m, tier);
    if (!cm) return NULL;

    cache_lock();
    for (cu_co_model *p = g_co_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            free_co_model(cm);
            return p;
        }
    }
    cm->refs = 1;
    cm->next = g_co_cache;
    g_co_cache = cm;
    cache_unlock();
    return cm;
}

static void put_co_model(cu_co_model *cm) {
    if (!cm) return;
    int do_free = 0;
    cache_lock();
    if (--cm->refs == 0 && cm->released) {
        cu_co_model **pp = &g_co_cache;
        while (*pp && *pp != cm) pp = &(*pp)->next;
        if (*pp == cm) *pp = cm->next;
        do_free = 1;
    }
    cache_unlock();
    if (do_free) free_co_model(cm);
}

void pk_cu_cohere_release(const pk_model *m) {
    cu_co_model *dead = NULL;
    cache_lock();
    cu_co_model **pp = &g_co_cache;
    while (*pp) {
        cu_co_model *p = *pp;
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
        cu_co_model *nx = dead->next;
        free_co_model(dead);
        dead = nx;
    }
}

/* ------------------------------------------- per-transcriber workspace --- */

/* Layout of fixed GPU decoder metadata buffer (80 u32s = 320 bytes):
 *   [0..15]  slots
 *   [16..31] in_toks
 *   [32..47] pos
 *   [48..63] out_toks
 *   [64..79] slot_A
 */
#define DEC_META_SLOTS_OFF  (0u  * sizeof(uint32_t))
#define DEC_META_IN_OFF     (16u * sizeof(uint32_t))
#define DEC_META_POS_OFF    (32u * sizeof(uint32_t))
#define DEC_META_OUT_OFF    (48u * sizeof(uint32_t))
#define DEC_META_SLOTA_OFF  (64u * sizeof(uint32_t))
#define DEC_META_BYTES      (80u * sizeof(uint32_t))

#define PK_CU_CO_GRAPH_CAP 8

typedef struct {
    uint32_t    B;
    uint32_t    T3_stride;
    int         need_hc;
    int         need_hb;
    CUgraphExec exec;
} co_enc_graph_ent;

struct pk_cu_cohere {
    pk_cu_ctx   *c;
    cu_co_model *cm;
    pk_gpu_info  info;
    CUstream     stream;

    /* Encoder workspace */
    uint32_t max_T0;
    uint32_t max_T3;
    uint32_t max_B;

    pk_cu_buf b_feat, b_lens;
    pk_cu_buf b_s1, b_s2;
    pk_cu_buf b_x, b_q, b_o;
    pk_cu_buf b_hc, b_hb;
    pk_cu_buf b_act_u, b_act_d;
    pk_cu_buf b_cosr, b_sinr;

    co_enc_graph_ent enc_graphs[PK_CU_CO_GRAPH_CAP];
    uint32_t         enc_graph_next;

    /* Decoder workspace & CUDA Graph cache */
    CUstream    dec_stream;
    uint32_t    dec_slots;
    uint32_t    dec_max_A;
    uint32_t   *h_dec_meta;
    int         h_dec_pinned;

    pk_cu_buf   b_dec_meta;
    pk_cu_buf   b_dec_ex, b_dec_xb, b_dec_xk, b_dec_xv;
    pk_cu_buf   b_dec_h, b_dec_q, b_dec_k, b_dec_v, b_dec_o, b_dec_g, b_dec_u;
    pk_cu_buf   b_dec_cos, b_dec_sin, b_dec_au, b_dec_ad, b_dec_logits;
    pk_cu_buf   b_dec_sk, b_dec_sv;
    pk_cu_buf   b_dec_ck_q, b_dec_ck_s, b_dec_cv_q, b_dec_cv_s;

    CUgraphExec dec_graphs[CO_DEC_MAX_BATCH + 1u];
    CUgraphExec dec_prompt_graphs[CO_DEC_MAX_BATCH + 1u];
};

static void destroy_dec_graphs(pk_cu_cohere *g) {
    pk_cu_ctx *c = g->c;
    int ok = c && !atomic_load(&c->lost) && c->cuGraphExecDestroy && pk_cu_bind(c) == 0;
    for (uint32_t i = 0; i <= CO_DEC_MAX_BATCH; i++) {
        if (g->dec_graphs[i]) {
            if (ok) c->cuGraphExecDestroy(g->dec_graphs[i]);
            g->dec_graphs[i] = NULL;
        }
        if (g->dec_prompt_graphs[i]) {
            if (ok) c->cuGraphExecDestroy(g->dec_prompt_graphs[i]);
            g->dec_prompt_graphs[i] = NULL;
        }
    }
}

static void free_dec_ws(pk_cu_cohere *g) {
    pk_cu_ctx *c = g->c;
    destroy_dec_graphs(g);
    pk_cu_buf_free(c, &g->b_dec_meta);
    pk_cu_buf_free(c, &g->b_dec_ex);
    pk_cu_buf_free(c, &g->b_dec_xb);
    pk_cu_buf_free(c, &g->b_dec_xk);
    pk_cu_buf_free(c, &g->b_dec_xv);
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
    pk_cu_buf_free(c, &g->b_dec_ck_q);
    pk_cu_buf_free(c, &g->b_dec_ck_s);
    pk_cu_buf_free(c, &g->b_dec_cv_q);
    pk_cu_buf_free(c, &g->b_dec_cv_s);
    g->dec_slots = 0;
    g->dec_max_A = 0;
}

static void destroy_enc_graphs(pk_cu_cohere *g) {
    pk_cu_ctx *c = g->c;
    int ok = c && !atomic_load(&c->lost) && c->cuGraphExecDestroy && pk_cu_bind(c) == 0;
    for (int i = 0; i < PK_CU_CO_GRAPH_CAP; i++) {
        if (g->enc_graphs[i].exec) {
            if (ok) c->cuGraphExecDestroy(g->enc_graphs[i].exec);
            g->enc_graphs[i].exec = NULL;
        }
        g->enc_graphs[i].B = 0;
        g->enc_graphs[i].T3_stride = 0;
    }
    g->enc_graph_next = 0;
}

static void free_ws(pk_cu_cohere *g) {
    pk_cu_ctx *c = g->c;
    destroy_enc_graphs(g);
    pk_cu_buf_free(c, &g->b_feat);
    pk_cu_buf_free(c, &g->b_lens);
    pk_cu_buf_free(c, &g->b_s1);
    pk_cu_buf_free(c, &g->b_s2);
    pk_cu_buf_free(c, &g->b_x);
    pk_cu_buf_free(c, &g->b_q);
    pk_cu_buf_free(c, &g->b_o);
    pk_cu_buf_free(c, &g->b_hc);
    pk_cu_buf_free(c, &g->b_hb);
    pk_cu_buf_free(c, &g->b_act_u);
    pk_cu_buf_free(c, &g->b_act_d);
    pk_cu_buf_free(c, &g->b_cosr);
    pk_cu_buf_free(c, &g->b_sinr);
    g->max_T0 = 0;
    g->max_T3 = 0;
    g->max_B  = 0;
}

static int ensure_ws(pk_cu_cohere *g, uint32_t T0, uint32_t T3_stride, uint32_t B) {
    if (T0 <= g->max_T0 && T3_stride <= g->max_T3 && B <= g->max_B) return 0;
    uint32_t prev_T0 = g->max_T0, prev_T3 = g->max_T3, prev_B = g->max_B;
    free_ws(g);

    pk_cu_ctx        *c  = g->c;
    const pk_model   *m  = g->cm->m;
    const pk_coherew *w  = m->co;
    uint32_t T0c = T0 < 512u ? 512u : T0;
    if (T0c < T3_stride * 8u) T0c = T3_stride * 8u;
    if (T0c < prev_T0) T0c = prev_T0;
    uint32_t Bc  = B < prev_B ? prev_B : B;
    uint32_t T1  = (T0c + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    if (T3 < T3_stride) T3 = T3_stride;
    if (T3 < prev_T3)   T3 = prev_T3;
    uint32_t Ttot = Bc * T3;
    uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    uint32_t C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    uint32_t H = m->n_heads, dk = D / H, h2 = dk / 2u;

    size_t s1_el = (size_t)T1 * F1 * C;
    if ((size_t)Ttot * F > s1_el)       s1_el = (size_t)Ttot * F;
    if ((size_t)Ttot * 2u * D > s1_el)  s1_el = (size_t)Ttot * 2u * D;
    size_t s2_el = (size_t)T2 * F2 * C;
    if ((size_t)T3 * F3 * C > s2_el)    s2_el = (size_t)T3 * F3 * C;
    if ((size_t)Ttot * F > s2_el)       s2_el = (size_t)Ttot * F;

    size_t act_el = (size_t)Ttot * F;
    if ((size_t)Ttot * D > act_el)      act_el = (size_t)Ttot * D;
    if ((size_t)T2 * F2 * C > act_el)   act_el = (size_t)T2 * F2 * C;
    if ((size_t)T3 * F3 * C > act_el)   act_el = (size_t)T3 * F3 * C;

    int ok = pk_cu_buf_alloc(c, &g->b_feat,  (size_t)T0c * F0 * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_lens,  4u * sizeof(uint32_t)) == 0
          && pk_cu_buf_alloc(c, &g->b_s1,    s1_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_s2,    s2_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_x,     (size_t)Ttot * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_q,     (size_t)Ttot * 3u * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_o,     (size_t)Ttot * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_act_u, act_el) == 0
          && pk_cu_buf_alloc(c, &g->b_act_d, (act_el / 32u) * sizeof(float)) == 0;
    if (ok && w->has_align) {
        ok &= pk_cu_buf_alloc(c, &g->b_hc, (size_t)Ttot * D * sizeof(float)) == 0
           && pk_cu_buf_alloc(c, &g->b_hb, (size_t)Ttot * D * sizeof(float)) == 0;
    }

    if (ok) {
        size_t n_rope = (size_t)T3 * h2;
        float *cosr = malloc(n_rope * sizeof(float));
        float *sinr = malloc(n_rope * sizeof(float));
        if (!cosr || !sinr) {
            ok = 0;
        } else {
            for (uint32_t t = 0; t < T3; t++)
                for (uint32_t i = 0; i < h2; i++)
                    pk_sincosf((float)t * w->rope[i], &sinr[(size_t)t * h2 + i], &cosr[(size_t)t * h2 + i]);
            size_t rsz = n_rope * sizeof(float);
            if (pk_cu_buf_alloc(c, &g->b_cosr, rsz) != 0
                || pk_cu_buf_alloc(c, &g->b_sinr, rsz) != 0
                || pk_cu_upload(c, g->b_cosr.ptr, cosr, rsz) != 0
                || pk_cu_upload(c, g->b_sinr.ptr, sinr, rsz) != 0)
                ok = 0;
        }
        free(cosr); free(sinr);
    }

    if (!ok) { free_ws(g); return -1; }
    g->max_T0 = T0c;
    g->max_T3 = T3;
    g->max_B  = Bc;
    return 0;
}

/* --------------------------------------- encoder kernel launch helpers --- */

static inline CUresult launch_gemm(pk_cu_cohere *g, const cu_mat *mat, CUdeviceptr out,
                                   uint32_t T, uint32_t bias_off, uint32_t flags) {
    uint32_t bo = bias_off == CO_NO_BIAS ? 0u : bias_off;
    uint32_t fl = bias_off == CO_NO_BIAS ? (flags & ~1u) : (flags | 1u);
    return pk_cu_launch_gemm(g->c, g->stream, g->cm->tier,
                             g->cm->w_buf.ptr, g->cm->f_buf.ptr, g->b_act_u.ptr, g->b_act_d.ptr, out,
                             mat->R, mat->K, T, mat->R, mat->w_off, mat->ws_off, bo, fl);
}

static inline CUresult launch_q8(pk_cu_cohere *g, CUdeviceptr x, uint32_t T, uint32_t N) {
    uint32_t act = 0u;
    void *p[6] = { &x, &g->b_act_u.ptr, &g->b_act_d.ptr, &T, &N, &act };
    return g->c->cuLaunchKernel(g->c->fn.quant_q8, (T * (N / 32u) + 31u) / 32u, 1, 1,
                                256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_rms(pk_cu_cohere *g, CUdeviceptr x, CUdeviceptr outf,
                                  uint32_t T, uint32_t D, uint32_t w_off, uint32_t omode, float eps) {
    CUdeviceptr par = g->cm->f_buf.ptr;
    uint32_t b_off = 0u, mode = omode | 4u;
    void *p[11] = { &x, &par, &outf, &g->b_act_u.ptr, &g->b_act_d.ptr,
                    &T, &D, &w_off, &b_off, &mode, &eps };
    return g->c->cuLaunchKernel(g->c->fn.layernorm, T, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_conv2d(pk_cu_cohere *g, CUdeviceptr in, CUdeviceptr out,
                                     uint32_t Ti, uint32_t Fi, uint32_t C,
                                     uint32_t w_off, uint32_t b_off, uint32_t flags) {
    CUdeviceptr par = g->cm->f_buf.ptr;
    uint32_t Fo = (Fi + 1u) / 2u, To = (Ti + 1u) / 2u;
    void *p[9] = { &in, &par, &out, &Ti, &Fi, &C, &w_off, &b_off, &flags };
    return g->c->cuLaunchKernel(g->c->fn.conv3x3s2, (C + 63u) / 64u, Fo, (To + 3u) / 4u,
                                64, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_ff(pk_cu_cohere *g, uint32_t Ttot, uint32_t D, uint32_t F,
                                 uint32_t norm_off,
                                 const cu_mat *gate, uint32_t gate_b,
                                 const cu_mat *up,   uint32_t up_b,
                                 const cu_mat *down, uint32_t down_b, float eps) {
    CUresult cr = launch_rms(g, g->b_x.ptr, g->b_x.ptr, Ttot, D, norm_off, 1u, eps);
    if (cr == CUDA_SUCCESS) cr = launch_gemm(g, gate, g->b_s1.ptr, Ttot, gate_b, 0u);
    if (cr == CUDA_SUCCESS) cr = launch_gemm(g, up,   g->b_s2.ptr, Ttot, up_b,   0u);
    if (cr == CUDA_SUCCESS) {
        uint32_t md = 1u;
        void *p[8] = { &g->b_s1.ptr, &g->b_s2.ptr, &g->b_o.ptr, &g->b_act_u.ptr, &g->b_act_d.ptr,
                       &Ttot, &F, &md };
        cr = g->c->cuLaunchKernel(g->c->fn.cohere_swiglu, (Ttot * (F / 32u) + 31u) / 32u, 1, 1,
                                  256, 1, 1, 0, g->stream, p, NULL);
    }
    if (cr == CUDA_SUCCESS) cr = launch_gemm(g, down, g->b_x.ptr, Ttot, down_b, 2u);
    return cr;
}

/* ----------------------------------------------------------- public API --- */

static int cohere_model_supported(const pk_model *m) {
    if (!m || !m->co || m->encoder_coreml || m->n_layers == 0) return 0;
    const pk_coherew *w = m->co;
    const uint32_t F0 = m->n_mels, C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = H ? D / H : 0;
    if (F0 < 8 || (F0 & 7u) != 0) return 0;
    if (C < 32 || (C & 31u) != 0) return 0;
    if (D < 32 || D > 4096 || (D & 31u) != 0) return 0;
    if (F < 32 || (F & 31u) != 0) return 0;
    if (((F0 / 8u) * C) % 32u != 0) return 0;
    if (dk < 16 || dk > 160 || (dk & 15u) != 0 || H * dk != D) return 0;
    if (m->conv_kernel < 1 || m->conv_kernel > 17 || (m->conv_kernel & 1u) == 0) return 0;
    if (!w->rope || !w->enc_norm || !w->el
        || !w->conv0_w || !w->conv0_b || !w->dw1_w || !w->dw1_b || !w->dw2_w || !w->dw2_b)
        return 0;
    if (!mat_q8_ok(&w->sub_pw1) || !mat_q8_ok(&w->sub_pw2) || !mat_q8_ok(&w->sub_out))
        return 0;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pk_co_enc *L = &w->el[l];
        if (!L->ff1.norm || !L->att_n || !L->qn || !L->kn || !L->conv_n || !L->dw || !L->dw_b || !L->ff2.norm)
            return 0;
        if (!mat_q8_ok(&L->ff1.gate) || !mat_q8_ok(&L->ff1.up) || !mat_q8_ok(&L->ff1.down)
            || !mat_q8_ok(&L->q) || !mat_q8_ok(&L->k) || !mat_q8_ok(&L->v) || !mat_q8_ok(&L->o)
            || !mat_q8_ok(&L->pw1) || !mat_q8_ok(&L->pw2)
            || !mat_q8_ok(&L->ff2.gate) || !mat_q8_ok(&L->ff2.up) || !mat_q8_ok(&L->ff2.down))
            return 0;
    }
    return 1;
}

static uint64_t estimate_weight_bytes(const pk_model *m) {
    const pk_coherew *w = m->co;
    uint64_t n = (uint64_t)w->sub_pw1.q.rows * w->sub_pw1.q.cols
               + (uint64_t)w->sub_pw2.q.rows * w->sub_pw2.q.cols
               + (uint64_t)w->sub_out.q.rows * w->sub_out.q.cols;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pk_co_enc *L = &w->el[l];
        n += (uint64_t)L->ff1.gate.q.rows * L->ff1.gate.q.cols
           + (uint64_t)L->ff1.up.q.rows   * L->ff1.up.q.cols
           + (uint64_t)L->ff1.down.q.rows * L->ff1.down.q.cols
           + (uint64_t)L->q.q.rows * L->q.q.cols + (uint64_t)L->k.q.rows * L->k.q.cols
           + (uint64_t)L->v.q.rows * L->v.q.cols + (uint64_t)L->o.q.rows * L->o.q.cols
           + (uint64_t)L->pw1.q.rows * L->pw1.q.cols + (uint64_t)L->pw2.q.rows * L->pw2.q.cols
           + (uint64_t)L->ff2.gate.q.rows * L->ff2.gate.q.cols
           + (uint64_t)L->ff2.up.q.rows   * L->ff2.up.q.cols
           + (uint64_t)L->ff2.down.q.rows * L->ff2.down.q.cols;
    }
    if (cohere_dec_supported(m)) {
        n += (uint64_t)w->bridge.q.rows * w->bridge.q.cols
           + (uint64_t)w->head.q.rows   * w->head.q.cols;
        for (uint32_t l = 0; l < w->dec_layers; l++) {
            const pk_co_dec *L = &w->dl[l];
            n += (uint64_t)L->self.q.q.rows * L->self.q.q.cols
               + (uint64_t)L->self.k.q.rows * L->self.k.q.cols
               + (uint64_t)L->self.v.q.rows * L->self.v.q.cols
               + (uint64_t)L->self.o.q.rows * L->self.o.q.cols
               + (uint64_t)L->cross.q.q.rows * L->cross.q.q.cols
               + (uint64_t)L->cross.k.q.rows * L->cross.k.q.cols
               + (uint64_t)L->cross.v.q.rows * L->cross.v.q.cols
               + (uint64_t)L->cross.o.q.rows * L->cross.o.q.cols
               + (uint64_t)L->gate.q.rows * L->gate.q.cols
               + (uint64_t)L->up.q.rows   * L->up.q.cols
               + (uint64_t)L->down.q.rows * L->down.q.cols;
        }
    }
    return n;
}

pk_cu_cohere *pk_cu_cohere_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!cohere_model_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Cohere geometry not supported on CUDA");
        }
        return NULL;
    }
    if (mode == PK_GPU_MODE_AUTO && m->d_model < 256u) {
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

    cu_co_model *cm = get_co_model(c, m, c->tier);
    if (!cm) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "CUDA weight upload failed");
        }
        return NULL;
    }

    pk_cu_cohere *g = calloc(1, sizeof *g);
    if (!g) { put_co_model(cm); return NULL; }
    g->c = c;
    g->cm = cm;
    g->info = gi;
    if (pk_cu_bind(c) != 0
        || c->cuStreamCreate(&g->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS
        || c->cuStreamCreate(&g->dec_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        pk_cu_cohere_free(g);
        return NULL;
    }
    if (c->cuMemAllocHost && c->cuMemAllocHost((void **)&g->h_dec_meta, DEC_META_BYTES) == CUDA_SUCCESS) {
        g->h_dec_pinned = 1;
    } else {
        g->h_dec_meta = calloc(1, DEC_META_BYTES);
        g->h_dec_pinned = 0;
    }
    if (info_out) *info_out = g->info;
    return g;
}

void pk_cu_cohere_free(pk_cu_cohere *g) {
    if (!g) return;
    free_dec_ws(g);
    free_ws(g);
    if (g->h_dec_meta) {
        if (g->h_dec_pinned) {
            if (g->c && !atomic_load(&g->c->lost) && g->c->cuMemFreeHost && pk_cu_bind(g->c) == 0)
                g->c->cuMemFreeHost(g->h_dec_meta);
        } else {
            free(g->h_dec_meta);
        }
        g->h_dec_meta = NULL;
    }
    if (g->c && !atomic_load(&g->c->lost) && pk_cu_bind(g->c) == 0) {
        if (g->dec_stream) g->c->cuStreamDestroy(g->dec_stream);
        if (g->stream)     g->c->cuStreamDestroy(g->stream);
    }
    put_co_model(g->cm);
    free(g);
}

int pk_cu_cohere_info(const pk_cu_cohere *g, pk_gpu_info *out) {
    return g && pk_cu_context_info(g->c, &g->info, out);
}

int pk_cu_cohere_fast_cpu(const pk_cu_cohere *g, int fast, int total) {
    (void)g; (void)fast; (void)total;
    return 0;
}

/* ----------------------------------------------------------- encoder --- */

static CUresult record_co_layers(pk_cu_cohere *g, uint32_t B, uint32_t T3_stride,
                                 int need_hc, int need_hb) {
    pk_cu_ctx         *c  = g->c;
    const cu_co_model *cm = g->cm;
    const pk_model    *m  = cm->m;
    const pk_coherew  *w  = m->co;
    const uint32_t Ttot = B * T3_stride;
    const uint32_t D = m->d_model, F = m->ff_dim, H = m->n_heads, dk = D / H, K_dw = m->conv_kernel;
    const float    eps = w->rms_eps, scale = 1.0f / sqrtf((float)dk);
    const size_t   total_out_bytes = (size_t)Ttot * D * sizeof(float);
    CUresult cr = CUDA_SUCCESS;

    for (uint32_t l = 0; l < cm->n_layers && cr == CUDA_SUCCESS; l++) {
        const cu_co_layer *L = &cm->layers[l];

        cr = launch_ff(g, Ttot, D, F, L->ff1_n,
                       &L->ff1_gate, L->ff1_gate_b, &L->ff1_up, L->ff1_up_b, &L->ff1_down, L->ff1_down_b, eps);

        if (cr == CUDA_SUCCESS) cr = launch_rms(g, g->b_x.ptr, g->b_x.ptr, Ttot, D, L->att_n, 1u, eps);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->qkv, g->b_q.ptr, Ttot, CO_NO_BIAS, 0u);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr qp  = g->b_q.ptr;
            CUdeviceptr kp  = g->b_q.ptr + (size_t)D * sizeof(float);
            CUdeviceptr vp  = g->b_q.ptr + (size_t)2u * D * sizeof(float);
            CUdeviceptr par = cm->f_buf.ptr;
            uint32_t ts = T3_stride, d_ = D, s_in = 3u * D, h_ = H, dk_ = dk, qno = L->qn, kno = L->kn;
            float e_ = eps;
            void *p[13] = { &qp, &kp, &par, &g->b_cosr.ptr, &g->b_sinr.ptr,
                            &ts, &s_in, &h_, &dk_, &qno, &kno, &e_, &g->b_lens.ptr };
            cr = c->cuLaunchKernel(c->fn.cohere_qknorm_rope, 2u * H, T3_stride, B,
                                   128, 1, 1, 0, g->stream, p, NULL);
            if (cr == CUDA_SUCCESS) {
                float sc = scale;
                CUdeviceptr au = (dk & 31u) == 0u ? g->b_act_u.ptr : 0;
                CUdeviceptr ad = (dk & 31u) == 0u ? g->b_act_d.ptr : 0;
                CUfunction attn_tf32 = (cm->tier == PK_CU_TIER_1_Q8_MMA)
                    ? (dk == 96u ? c->fn.cohere_attn_tf32_dk96
                                 : (dk == 128u ? c->fn.cohere_attn_tf32_dk128 : NULL))
                    : NULL;
                if (attn_tf32) {
                    void *pa[12] = { &qp, &kp, &vp, &g->b_o.ptr, &au, &ad,
                                     &ts, &d_, &s_in, &h_, &sc, &g->b_lens.ptr };
                    cr = c->cuLaunchKernel(attn_tf32, H, (T3_stride + 15u) / 16u, B,
                                           32, 1, 1, 0, g->stream, pa, NULL);
                } else {
                    void *pa[13] = { &qp, &kp, &vp, &g->b_o.ptr, &au, &ad,
                                     &ts, &d_, &s_in, &h_, &dk_, &sc, &g->b_lens.ptr };
                    cr = c->cuLaunchKernel(c->fn.cohere_attn, H, (T3_stride + 31u) / 32u, B,
                                           128, 1, 1, 0, g->stream, pa, NULL);
                }
            }
        }
        if (cr == CUDA_SUCCESS && (dk & 31u) != 0u)
            cr = launch_q8(g, g->b_o.ptr, Ttot, D);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->o, g->b_x.ptr, Ttot, L->o_b, 2u);

        if (cr == CUDA_SUCCESS) cr = launch_rms(g, g->b_x.ptr, g->b_x.ptr, Ttot, D, L->conv_n, 1u, eps);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->pw1, g->b_s1.ptr, Ttot, L->pw1_b, 0u);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr par = cm->f_buf.ptr;
            uint32_t ts = T3_stride, d_ = D, kd = K_dw, dwo = L->dw, dwbo = L->dw_b, md = 1u;
            void *p[12] = { &g->b_s1.ptr, &par, &g->b_o.ptr, &g->b_act_u.ptr, &g->b_act_d.ptr,
                            &ts, &d_, &kd, &dwo, &dwbo, &md, &g->b_lens.ptr };
            cr = c->cuLaunchKernel(c->fn.conv_glu_dw, D / 32u, (T3_stride + 15u) / 16u, B,
                                   256, 1, 1, 0, g->stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->pw2, g->b_x.ptr, Ttot, L->pw2_b, 2u);

        if (cr == CUDA_SUCCESS)
            cr = launch_ff(g, Ttot, D, F, L->ff2_n,
                           &L->ff2_gate, L->ff2_gate_b, &L->ff2_up, L->ff2_up_b, &L->ff2_down, L->ff2_down_b, eps);

        if (cr == CUDA_SUCCESS && need_hc && l == w->al.ctc_layer)
            cr = c->cuMemcpyDtoDAsync(g->b_hc.ptr, g->b_x.ptr, total_out_bytes, g->stream);
        if (cr == CUDA_SUCCESS && need_hb && l == w->al.boundary_layer)
            cr = c->cuMemcpyDtoDAsync(g->b_hb.ptr, g->b_x.ptr, total_out_bytes, g->stream);
    }

    /* Final RMSNorm (in-place FP32) */
    if (cr == CUDA_SUCCESS)
        cr = launch_rms(g, g->b_x.ptr, g->b_x.ptr, Ttot, D, cm->enc_norm, 0u, eps);
    return cr;
}

int pk_cu_cohere_encode_batch(pk_cu_cohere *g, uint32_t B, const float *const *feats,
                              const uint32_t *T0s, float *const *x_outs,
                              float *const *hc_outs, float *const *hb_outs,
                              uint32_t *T3_outs) {
    if (!g || !feats || !T0s || !x_outs || B == 0 || B > PK_GPU_ASR_MAX_BATCH)
        return -1;
    if (atomic_load(&g->c->lost) || pk_cu_bind(g->c) != 0)
        return -1;

    uint32_t T0_max = 0, T3_lens[4] = {0, 0, 0, 0}, T3_max = 0;
    int need_hc = 0, need_hb = 0;
    for (uint32_t b = 0; b < B; b++) {
        if (!feats[b] || !x_outs[b] || T0s[b] == 0) return -1;
        if (T0s[b] > T0_max) T0_max = T0s[b];
        uint32_t t1 = (T0s[b] + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = (t2 + 1u) / 2u;
        T3_lens[b] = t3;
        if (t3 > T3_max) T3_max = t3;
        if (hc_outs && hc_outs[b]) need_hc = 1;
        if (hb_outs && hb_outs[b]) need_hb = 1;
    }
    uint32_t T3_stride = (T3_max + 15u) & ~15u;
    if (ensure_ws(g, T0_max, T3_stride, B) != 0) return -1;

    pk_cu_ctx         *c  = g->c;
    const cu_co_model *cm = g->cm;
    const pk_model    *m  = cm->m;
    const pk_coherew  *w  = m->co;
    if (!w->has_align) need_hc = need_hb = 0;

    const uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    const uint32_t C = m->sub_channels, D = m->d_model;
    const double   t_start = pk_env_on("PIQUITO_GPU_PROFILE") ? pk_os_now() : 0.0;

    CUresult cr = c->cuMemcpyHtoDAsync(g->b_lens.ptr, T3_lens, sizeof T3_lens, g->stream);

    /* 1. Subsampling per chunk (with SiLU) */
    for (uint32_t b = 0; b < B && cr == CUDA_SUCCESS; b++) {
        const uint32_t t0 = T0s[b], t1 = (t0 + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = T3_lens[b];
        cr = c->cuMemcpyHtoDAsync(g->b_feat.ptr, feats[b], (size_t)t0 * F0 * sizeof(float), g->stream);
        if (cr == CUDA_SUCCESS) cr = launch_conv2d(g, g->b_feat.ptr, g->b_s1.ptr, t0, F0, C, cm->conv0_w, cm->conv0_b, 4u);
        if (cr == CUDA_SUCCESS) cr = launch_conv2d(g, g->b_s1.ptr,   g->b_s2.ptr, t1, F1, C, cm->dw1_w,   cm->dw1_b,   1u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_s2.ptr, t2 * F2, C);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &cm->sub_pw1, g->b_s1.ptr, t2 * F2, cm->pw1_b, 8u);
        if (cr == CUDA_SUCCESS) cr = launch_conv2d(g, g->b_s1.ptr,   g->b_s2.ptr, t2, F2, C, cm->dw2_w,   cm->dw2_b,   1u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_s2.ptr, t3 * F3, C);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &cm->sub_pw2, g->b_s1.ptr, t3 * F3, cm->pw2_b, 8u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_s1.ptr, t3, F3 * C);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr dst = g->b_x.ptr + (size_t)b * T3_stride * D * sizeof(float);
            cr = launch_gemm(g, &cm->sub_out, dst, t3, cm->out_b, 0u);
            if (cr == CUDA_SUCCESS && t3 < T3_stride)
                cr = c->cuMemsetD8Async(dst + (size_t)t3 * D * sizeof(float), 0,
                                        (size_t)(T3_stride - t3) * D * sizeof(float), g->stream);
        }
    }

    /* 2. All FastConformer layers + final RMSNorm (CUDA-Graphed!) */
    if (cr == CUDA_SUCCESS) {
        CUgraphExec exec = NULL;
        for (int i = 0; i < PK_CU_CO_GRAPH_CAP; i++) {
            if (g->enc_graphs[i].exec
                && g->enc_graphs[i].B == B
                && g->enc_graphs[i].T3_stride == T3_stride
                && g->enc_graphs[i].need_hc == need_hc
                && g->enc_graphs[i].need_hb == need_hb) {
                exec = g->enc_graphs[i].exec;
                break;
            }
        }
        if (!exec && c->has_graphs) {
            CUgraph graph = NULL;
            if (c->cuStreamBeginCapture(g->stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
                CUresult rcr = record_co_layers(g, B, T3_stride, need_hc, need_hb);
                CUresult ecr = c->cuStreamEndCapture(g->stream, &graph);
                if (rcr == CUDA_SUCCESS && ecr == CUDA_SUCCESS && graph) {
                    CUresult icr = c->cuGraphInstantiateWithFlags
                        ? c->cuGraphInstantiateWithFlags(&exec, graph, 0)
                        : c->cuGraphInstantiate(&exec, graph, NULL, NULL, 0);
                    c->cuGraphDestroy(graph);
                    if (icr == CUDA_SUCCESS && exec) {
                        uint32_t slot = g->enc_graph_next++ % PK_CU_CO_GRAPH_CAP;
                        if (g->enc_graphs[slot].exec) c->cuGraphExecDestroy(g->enc_graphs[slot].exec);
                        g->enc_graphs[slot].B = B;
                        g->enc_graphs[slot].T3_stride = T3_stride;
                        g->enc_graphs[slot].need_hc = need_hc;
                        g->enc_graphs[slot].need_hb = need_hb;
                        g->enc_graphs[slot].exec = exec;
                    } else {
                        exec = NULL;
                    }
                } else if (graph) {
                    c->cuGraphDestroy(graph);
                }
            }
        }
        cr = exec ? c->cuGraphLaunch(exec, g->stream)
                  : record_co_layers(g, B, T3_stride, need_hc, need_hb);
    }

    for (uint32_t b = 0; b < B && cr == CUDA_SUCCESS; b++) {
        size_t off   = (size_t)b * T3_stride * D * sizeof(float);
        size_t bytes = (size_t)T3_lens[b] * D * sizeof(float);
        cr = c->cuMemcpyDtoHAsync(x_outs[b], g->b_x.ptr + off, bytes, g->stream);
        if (cr == CUDA_SUCCESS && need_hc && hc_outs && hc_outs[b])
            cr = c->cuMemcpyDtoHAsync(hc_outs[b], g->b_hc.ptr + off, bytes, g->stream);
        if (cr == CUDA_SUCCESS && need_hb && hb_outs && hb_outs[b])
            cr = c->cuMemcpyDtoHAsync(hb_outs[b], g->b_hb.ptr + off, bytes, g->stream);
    }
    if (cr != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA Cohere encode failed");
        return -1;
    }
    if (pk_cu_stream_sync(c, g->stream) != 0)
        return -1;

    if (t_start > 0.0) {
        double ms = (pk_os_now() - t_start) * 1000.0;
        fprintf(stderr, "cuda cohere batch B=%u T3_max=%u (tier %d): %.2f ms (%.2f ms/chunk)\n",
                B, T3_max, cm->tier, ms, ms / (double)B);
    }
    for (uint32_t b = 0; b < B; b++)
        if (T3_outs) T3_outs[b] = T3_lens[b];
    return 0;
}

uint32_t pk_cu_cohere_encode(pk_cu_cohere *g, const float *feat, uint32_t T0,
                             float *x_out, float *hc_out, float *hb_out) {
    uint32_t T3 = 0;
    float *hcs[1] = { hc_out }, *hbs[1] = { hb_out };
    if (pk_cu_cohere_encode_batch(g, 1u, &feat, &T0, &x_out,
                                  hc_out ? hcs : NULL, hb_out ? hbs : NULL, &T3) != 0)
        return 0;
    return T3;
}

/* ------------------------------------------- CUDA-Graphed GPU decoder --- */

int pk_cu_cohere_has_decoder(const pk_cu_cohere *g) {
    return g && g->cm && g->cm->has_dec && g->h_dec_meta && !atomic_load(&g->c->lost);
}

int pk_cu_cohere_decode_setup(pk_cu_cohere *g, uint32_t n_slots, uint32_t max_A) {
    if (!pk_cu_cohere_has_decoder(g) || n_slots == 0 || n_slots > CO_DEC_MAX_BATCH || max_A == 0)
        return -1;
    if (pk_cu_bind(g->c) != 0) return -1;

    uint32_t Ac = (max_A + 31u) & ~31u;
    if (Ac < 64u) Ac = 64u;
    if (n_slots <= g->dec_slots && Ac <= g->dec_max_A)
        return 0;

    uint32_t sc = n_slots > g->dec_slots ? n_slots : g->dec_slots;
    if (Ac < g->dec_max_A) Ac = g->dec_max_A;
    free_dec_ws(g);

    pk_cu_ctx        *c  = g->c;
    const pk_model   *m  = g->cm->m;
    const pk_coherew *w  = m->co;
    const uint32_t D = m->d_model, H = w->H, P = w->P, V = w->V;
    const uint32_t QH = w->QH, KH = w->KH, HD = w->HD, Q = QH * HD, KV = KH * HD;
    const uint32_t DL = w->dec_layers, MT = w->max_tokens;

    size_t sk_bytes   = (size_t)sc * DL * KH * MT * HD * sizeof(float);
    size_t ckq_bytes  = (size_t)sc * DL * QH * Ac * HD;
    size_t cks_bytes  = (size_t)sc * DL * QH * Ac * sizeof(float);
    size_t au_el      = (size_t)Ac * (D > H ? D : H);
    if ((size_t)CO_DEC_MAX_BATCH * P > au_el) au_el = (size_t)CO_DEC_MAX_BATCH * P;
    if ((size_t)CO_DEC_MAX_BATCH * H > au_el) au_el = (size_t)CO_DEC_MAX_BATCH * H;
    if ((size_t)CO_DEC_MAX_BATCH * Q > au_el) au_el = (size_t)CO_DEC_MAX_BATCH * Q;

    uint64_t need = 2ull * sk_bytes + 2ull * ckq_bytes + 2ull * cks_bytes
                  + (size_t)Ac * (D + H + 2u * Q) * sizeof(float)
                  + (size_t)CO_DEC_MAX_BATCH * (H + 2u * Q + 2u * KV + 2u * P + V + HD) * sizeof(float)
                  + au_el + (au_el / 32u) * sizeof(float) + 32ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_cu_avail_bytes(c) / 100ull) * 85ull;
    if (need > cap)
        return -1;

    int ok = pk_cu_buf_alloc(c, &g->b_dec_meta,   DEC_META_BYTES) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_ex,     (size_t)Ac * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_xb,     (size_t)Ac * H * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_xk,     (size_t)Ac * Q * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_xv,     (size_t)Ac * Q * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_h,      (size_t)CO_DEC_MAX_BATCH * H  * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_q,      (size_t)CO_DEC_MAX_BATCH * Q  * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_k,      (size_t)CO_DEC_MAX_BATCH * KV * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_v,      (size_t)CO_DEC_MAX_BATCH * KV * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_o,      (size_t)CO_DEC_MAX_BATCH * Q  * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_g,      (size_t)CO_DEC_MAX_BATCH * P  * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_u,      (size_t)CO_DEC_MAX_BATCH * P  * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_cos,    (size_t)CO_DEC_MAX_BATCH * (HD / 2u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_sin,    (size_t)CO_DEC_MAX_BATCH * (HD / 2u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_au,     au_el) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_ad,     (au_el / 32u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_logits, (size_t)CO_DEC_MAX_BATCH * V * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_sk,     sk_bytes) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_sv,     sk_bytes) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_ck_q,   ckq_bytes) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_ck_s,   cks_bytes) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_cv_q,   ckq_bytes) == 0
          && pk_cu_buf_alloc(c, &g->b_dec_cv_s,   cks_bytes) == 0;
    if (!ok) {
        free_dec_ws(g);
        return -1;
    }
    g->dec_slots = sc;
    g->dec_max_A = Ac;
    return 0;
}

/* Decoder launch helpers on g->dec_stream (safe during CUDA Graph capture!) */
static inline CUresult dec_launch_rms(pk_cu_cohere *g, CUdeviceptr x, uint32_t T,
                                      uint32_t D, uint32_t w_off, float eps) {
    CUdeviceptr par = g->cm->f_buf.ptr, outf = x;
    uint32_t b_off = 0u, mode = 1u | 4u; /* RMSNorm + PK_Q8 */
    void *p[11] = { &x, &par, &outf, &g->b_dec_au.ptr, &g->b_dec_ad.ptr,
                    &T, &D, &w_off, &b_off, &mode, &eps };
    return g->c->cuLaunchKernel(g->c->fn.layernorm, T, 1, 1, 256, 1, 1, 0, g->dec_stream, p, NULL);
}

static inline CUresult dec_launch_q8(pk_cu_cohere *g, CUdeviceptr x, uint32_t T, uint32_t N) {
    uint32_t act = 0u;
    void *p[6] = { &x, &g->b_dec_au.ptr, &g->b_dec_ad.ptr, &T, &N, &act };
    return g->c->cuLaunchKernel(g->c->fn.quant_q8, (T * (N / 32u) + 31u) / 32u, 1, 1,
                                256, 1, 1, 0, g->dec_stream, p, NULL);
}

static inline CUresult dec_launch_gemm(pk_cu_cohere *g, const cu_mat *mat, CUdeviceptr out,
                                       uint32_t T, uint32_t flags) {
    CUdeviceptr wp = g->cm->w_buf.ptr, fp = g->cm->f_buf.ptr;
    uint32_t R = mat->R, K = mat->K, os = mat->R, wo = mat->w_off, wso = mat->ws_off;
    void *p[12] = { &wp, &fp, &g->b_dec_au.ptr, &g->b_dec_ad.ptr,
                    &out, &R, &K, &T, &os, &wo, &wso, &flags };
    if (g->cm->tier == PK_CU_TIER_1_Q8_MMA && g->c->fn.dec_gemm_q8_mma && T >= 2u && T <= 16u)
        return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8_mma, R / 16u, 1u, 1u,
                                    256, 1, 1, 0, g->dec_stream, p, NULL);
    return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8, R / 16u, (T + 3u) / 4u, 1,
                                256, 1, 1, 0, g->dec_stream, p, NULL);
}

static inline CUresult dec_launch_qkv(pk_cu_cohere *g, const cu_mat *mq, const cu_mat *mk,
                                      const cu_mat *mv, uint32_t T) {
    CUdeviceptr wp = g->cm->w_buf.ptr, fp = g->cm->f_buf.ptr;
    uint32_t Rq = mq->R, Rk = mk->R, Rv = mv->R, K = mq->K;
    uint32_t wq = mq->w_off, wsq = mq->ws_off;
    uint32_t wk = mk->w_off, wsk = mk->ws_off;
    uint32_t wv = mv->w_off, wsv = mv->ws_off;
    void *p[18] = { &wp, &fp, &g->b_dec_au.ptr, &g->b_dec_ad.ptr,
                    &g->b_dec_q.ptr, &g->b_dec_k.ptr, &g->b_dec_v.ptr,
                    &Rq, &Rk, &Rv, &K, &T, &wq, &wsq, &wk, &wsk, &wv, &wsv };
    if (g->cm->tier == PK_CU_TIER_1_Q8_MMA && g->c->fn.dec_gemm_q8_qkv_mma && T >= 2u && T <= 16u)
        return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8_qkv_mma, (Rq + Rk + Rv) / 16u, 1u, 1u,
                                    256, 1, 1, 0, g->dec_stream, p, NULL);
    return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8_qkv, (Rq + Rk + Rv) / 16u, (T + 3u) / 4u, 1,
                                256, 1, 1, 0, g->dec_stream, p, NULL);
}

static inline CUresult dec_launch_pair(pk_cu_cohere *g, const cu_mat *m0, const cu_mat *m1,
                                       CUdeviceptr out0, CUdeviceptr out1, uint32_t T) {
    CUdeviceptr wp = g->cm->w_buf.ptr, fp = g->cm->f_buf.ptr;
    uint32_t R0 = m0->R, R1 = m1->R, K = m0->K;
    uint32_t w0 = m0->w_off, ws0 = m0->ws_off;
    uint32_t w1 = m1->w_off, ws1 = m1->ws_off;
    void *p[14] = { &wp, &fp, &g->b_dec_au.ptr, &g->b_dec_ad.ptr,
                    &out0, &out1, &R0, &R1, &K, &T, &w0, &ws0, &w1, &ws1 };
    if (g->cm->tier == PK_CU_TIER_1_Q8_MMA && g->c->fn.dec_gemm_q8_pair_mma && T >= 2u && T <= 16u)
        return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8_pair_mma, (R0 + R1) / 16u, 1u, 1u,
                                    256, 1, 1, 0, g->dec_stream, p, NULL);
    return g->c->cuLaunchKernel(g->c->fn.dec_gemm_q8_pair, (R0 + R1) / 16u, (T + 3u) / 4u, 1,
                                256, 1, 1, 0, g->dec_stream, p, NULL);
}

/* Record full decoder pass (embed -> all layers -> norm -> head -> argmax) on
 * g->dec_stream. When last_only != 0 (prompt prefill), head+argmax run only on
 * row (n_run - 1) of b_dec_h. */
static CUresult record_dec_pass(pk_cu_cohere *g, uint32_t n_run, int last_only) {
    pk_cu_ctx         *c  = g->c;
    const cu_co_model *cm = g->cm;
    const pk_coherew  *w  = cm->m->co;
    const uint32_t H = w->H, P = w->P, V = w->V, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t DL = w->dec_layers, MT = w->max_tokens, Ac = g->dec_max_A;
    const float eps = w->dec_rms_eps, scale = 1.0f / sqrtf((float)HD);

    CUdeviceptr wp      = cm->w_buf.ptr;
    CUdeviceptr fp      = cm->f_buf.ptr;
    CUdeviceptr d_slots = g->b_dec_meta.ptr + DEC_META_SLOTS_OFF;
    CUdeviceptr d_in    = g->b_dec_meta.ptr + DEC_META_IN_OFF;
    CUdeviceptr d_pos   = g->b_dec_meta.ptr + DEC_META_POS_OFF;
    CUdeviceptr d_out   = g->b_dec_meta.ptr + DEC_META_OUT_OFF;
    CUdeviceptr d_slotA = g->b_dec_meta.ptr + DEC_META_SLOTA_OFF;

    CUresult cr;
    {
        uint32_t nr = n_run, h_ = H, hd_ = HD;
        uint32_t ew = cm->dec_embed_w_off, ews = cm->dec_embed_ws_off, ro = cm->dec_rope_off;
        uint32_t isf = (uint32_t)cm->dec_embed_f32;
        void *p[14] = { &wp, &fp, &d_in, &d_pos,
                        &g->b_dec_h.ptr, &g->b_dec_cos.ptr, &g->b_dec_sin.ptr,
                        &nr, &h_, &hd_, &ew, &ews, &ro, &isf };
        cr = c->cuLaunchKernel(c->fn.dec_embed_step, n_run, 1, 1, 256, 1, 1, 0, g->dec_stream, p, NULL);
    }

    for (uint32_t l = 0; l < DL && cr == CUDA_SUCCESS; l++) {
        const cu_co_dec_layer *L = &cm->dec_layers[l];

        /* Self-attention (dec_self_attn writes PK_Q8 directly to b_dec_au/ad!) */
        cr = dec_launch_rms(g, g->b_dec_h.ptr, n_run, H, L->self_n, eps);
        if (cr == CUDA_SUCCESS) cr = dec_launch_qkv(g, &L->self_q, &L->self_k, &L->self_v, n_run);
        if (cr == CUDA_SUCCESS) {
            uint32_t l_ = l, dl_ = DL, qh_ = QH, kh_ = KH, hd_ = HD, mt_ = MT;
            uint32_t qno = L->self_qn, kno = L->self_kn;
            float e_ = eps;
            void *p[19] = { &g->b_dec_q.ptr, &g->b_dec_k.ptr, &g->b_dec_v.ptr,
                            &g->b_dec_sk.ptr, &g->b_dec_sv.ptr, &fp,
                            &g->b_dec_cos.ptr, &g->b_dec_sin.ptr, &d_slots, &d_pos,
                            &l_, &dl_, &qh_, &kh_, &hd_, &mt_, &qno, &kno, &e_ };
            cr = c->cuLaunchKernel(c->fn.dec_self_kv_store, QH + KH, n_run, 1,
                                   128, 1, 1, 0, g->dec_stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS) {
            uint32_t l_ = l, dl_ = DL, qh_ = QH, kh_ = KH, mt_ = MT;
            float sc = scale;
            void *p[13] = { &g->b_dec_q.ptr, &g->b_dec_sk.ptr, &g->b_dec_sv.ptr,
                            &g->b_dec_au.ptr, &g->b_dec_ad.ptr,
                            &d_slots, &d_pos, &l_, &dl_, &qh_, &kh_, &mt_, &sc };
            cr = c->cuLaunchKernel(c->fn.dec_self_attn, QH, n_run, 1,
                                   128, 1, 1, 0, g->dec_stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS) cr = dec_launch_gemm(g, &L->self_o, g->b_dec_h.ptr, n_run, 2u);

        /* Cross-attention (fused Q-RMSNorm + Q8 quant + dp4a + PK_Q8 output!) */
        if (cr == CUDA_SUCCESS) cr = dec_launch_rms(g, g->b_dec_h.ptr, n_run, H, L->cross_n, eps);
        if (cr == CUDA_SUCCESS) cr = dec_launch_gemm(g, &L->cross_q, g->b_dec_q.ptr, n_run, 0u);
        if (cr == CUDA_SUCCESS) {
            uint32_t l_ = l, dl_ = DL, qh_ = QH, ac_ = Ac, qno = L->cross_qn;
            float e_ = eps, sc = scale;
            void *p[17] = { &g->b_dec_q.ptr, &fp,
                            &g->b_dec_ck_q.ptr, &g->b_dec_ck_s.ptr,
                            &g->b_dec_cv_q.ptr, &g->b_dec_cv_s.ptr,
                            &g->b_dec_au.ptr, &g->b_dec_ad.ptr, &d_slots, &d_slotA,
                            &l_, &dl_, &qh_, &ac_, &qno, &e_, &sc };
            cr = c->cuLaunchKernel(c->fn.dec_cross_attn_q8, QH, n_run, 1,
                                   256, 1, 1, 0, g->dec_stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS) cr = dec_launch_gemm(g, &L->cross_o, g->b_dec_h.ptr, n_run, 2u);

        /* SwiGLU MLP */
        if (cr == CUDA_SUCCESS) cr = dec_launch_rms(g, g->b_dec_h.ptr, n_run, H, L->mlp_n, eps);
        if (cr == CUDA_SUCCESS) cr = dec_launch_pair(g, &L->gate, &L->up, g->b_dec_g.ptr, g->b_dec_u.ptr, n_run);
        if (cr == CUDA_SUCCESS) {
            uint32_t nr = n_run, p_ = P, md = 1u;
            void *p[8] = { &g->b_dec_g.ptr, &g->b_dec_u.ptr, &g->b_dec_o.ptr,
                           &g->b_dec_au.ptr, &g->b_dec_ad.ptr, &nr, &p_, &md };
            cr = c->cuLaunchKernel(c->fn.cohere_swiglu, (n_run * (P / 32u) + 31u) / 32u, 1, 1,
                                   256, 1, 1, 0, g->dec_stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS) cr = dec_launch_gemm(g, &L->down, g->b_dec_h.ptr, n_run, 2u);
    }

    /* Final RMSNorm + output head + argmax */
    uint32_t head_T = last_only ? 1u : n_run;
    CUdeviceptr h_src = g->b_dec_h.ptr + (last_only ? (size_t)(n_run - 1u) * H * sizeof(float) : 0u);
    if (cr == CUDA_SUCCESS) cr = dec_launch_rms(g, h_src, head_T, H, cm->dec_norm_off, eps);
    if (cr == CUDA_SUCCESS) cr = dec_launch_gemm(g, &cm->dec_head, g->b_dec_logits.ptr, head_T, 0u);
    if (cr == CUDA_SUCCESS) {
        uint32_t ht = head_T, v_ = V;
        void *p[4] = { &g->b_dec_logits.ptr, &d_out, &ht, &v_ };
        cr = c->cuLaunchKernel(c->fn.dec_argmax, head_T, 1, 1, 256, 1, 1, 0, g->dec_stream, p, NULL);
    }
    return cr;
}

int pk_cu_cohere_decode_admit(pk_cu_cohere *g, uint32_t slot, const float *enc_x, uint32_t A,
                              const uint32_t *prompt, uint32_t P, uint32_t *first_tok_out) {
    if (!pk_cu_cohere_has_decoder(g) || !enc_x || !prompt || !first_tok_out)
        return -1;
    if (slot >= g->dec_slots || A == 0 || A > g->dec_max_A || P == 0 || P > CO_DEC_MAX_BATCH)
        return -1;
    if (pk_cu_bind(g->c) != 0) return -1;

    pk_cu_ctx         *c  = g->c;
    const cu_co_model *cm = g->cm;
    const pk_model    *m  = cm->m;
    const pk_coherew  *w  = m->co;
    const uint32_t D = m->d_model, H = w->H, QH = w->QH, DL = w->dec_layers;
    const float eps = w->dec_rms_eps;

    /* 1. Upload enc_x[A][D] + update slot_A[slot] = A, run bridge + per-layer cross K/V pack */
    g->h_dec_meta[64u + slot] = A;
    CUresult cr = c->cuMemcpyHtoDAsync(g->b_dec_meta.ptr + DEC_META_SLOTA_OFF + slot * sizeof(uint32_t),
                                       &g->h_dec_meta[64u + slot], sizeof(uint32_t), g->dec_stream);
    if (cr == CUDA_SUCCESS)
        cr = c->cuMemcpyHtoDAsync(g->b_dec_ex.ptr, enc_x, (size_t)A * D * sizeof(float), g->dec_stream);
    if (cr == CUDA_SUCCESS)
        cr = dec_launch_q8(g, g->b_dec_ex.ptr, A, D);
    if (cr == CUDA_SUCCESS)
        cr = pk_cu_launch_gemm(c, g->dec_stream, cm->tier,
                               cm->w_buf.ptr, cm->f_buf.ptr, g->b_dec_au.ptr, g->b_dec_ad.ptr, g->b_dec_xb.ptr,
                               cm->bridge.R, cm->bridge.K, A, cm->bridge.R,
                               cm->bridge.w_off, cm->bridge.ws_off, 0u, 0u);
    if (cr == CUDA_SUCCESS)
        cr = dec_launch_q8(g, g->b_dec_xb.ptr, A, H);

    for (uint32_t l = 0; l < DL && cr == CUDA_SUCCESS; l++) {
        const cu_co_dec_layer *L = &cm->dec_layers[l];
        cr = pk_cu_launch_gemm(c, g->dec_stream, cm->tier,
                               cm->w_buf.ptr, cm->f_buf.ptr, g->b_dec_au.ptr, g->b_dec_ad.ptr, g->b_dec_xk.ptr,
                               L->cross_k.R, L->cross_k.K, A, L->cross_k.R,
                               L->cross_k.w_off, L->cross_k.ws_off, 0u, 0u);
        if (cr == CUDA_SUCCESS)
            cr = pk_cu_launch_gemm(c, g->dec_stream, cm->tier,
                                   cm->w_buf.ptr, cm->f_buf.ptr, g->b_dec_au.ptr, g->b_dec_ad.ptr, g->b_dec_xv.ptr,
                                   L->cross_v.R, L->cross_v.K, A, L->cross_v.R,
                                   L->cross_v.w_off, L->cross_v.ws_off, 0u, 0u);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr fp = cm->f_buf.ptr;
            uint32_t sl = slot, l_ = l, dl_ = DL, qh_ = QH, ac_ = g->dec_max_A, a_ = A, kno = L->cross_kn;
            float e_ = eps;
            void *p[15] = { &g->b_dec_xk.ptr, &g->b_dec_xv.ptr, &fp,
                            &g->b_dec_ck_q.ptr, &g->b_dec_ck_s.ptr,
                            &g->b_dec_cv_q.ptr, &g->b_dec_cv_s.ptr,
                            &sl, &l_, &dl_, &qh_, &ac_, &a_, &kno, &e_ };
            cr = c->cuLaunchKernel(c->fn.dec_cross_kv_pack, QH, A, 1,
                                   32, 1, 1, 0, g->dec_stream, p, NULL);
        }
    }

    /* 2. Prompt prefill (P tokens at pos = 0..P-1 for this slot; CUDA-Graphed) */
    for (uint32_t i = 0; i < P; i++) {
        g->h_dec_meta[0u  + i] = slot;
        g->h_dec_meta[16u + i] = prompt[i];
        g->h_dec_meta[32u + i] = i;
    }
    if (cr == CUDA_SUCCESS)
        cr = c->cuMemcpyHtoDAsync(g->b_dec_meta.ptr, g->h_dec_meta, 48u * sizeof(uint32_t), g->dec_stream);
    if (cr == CUDA_SUCCESS) {
        if (c->has_graphs && !g->dec_prompt_graphs[P]) {
            CUgraph graph = NULL;
            if (c->cuStreamBeginCapture(g->dec_stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
                CUresult rcr = record_dec_pass(g, P, 1);
                CUresult ecr = c->cuStreamEndCapture(g->dec_stream, &graph);
                if (rcr == CUDA_SUCCESS && ecr == CUDA_SUCCESS && graph) {
                    CUgraphExec exec = NULL;
                    CUresult icr = c->cuGraphInstantiateWithFlags
                        ? c->cuGraphInstantiateWithFlags(&exec, graph, 0)
                        : c->cuGraphInstantiate(&exec, graph, NULL, NULL, 0);
                    c->cuGraphDestroy(graph);
                    if (icr == CUDA_SUCCESS && exec)
                        g->dec_prompt_graphs[P] = exec;
                } else if (graph) {
                    c->cuGraphDestroy(graph);
                }
            }
        }
        if (g->dec_prompt_graphs[P])
            cr = c->cuGraphLaunch(g->dec_prompt_graphs[P], g->dec_stream);
        else
            cr = record_dec_pass(g, P, 1);
    }
    if (cr == CUDA_SUCCESS)
        cr = c->cuMemcpyDtoHAsync(&g->h_dec_meta[48u], g->b_dec_meta.ptr + DEC_META_OUT_OFF,
                                  sizeof(uint32_t), g->dec_stream);
    if (cr != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA Cohere decode admit failed");
        return -1;
    }
    if (pk_cu_stream_sync(c, g->dec_stream) != 0)
        return -1;
    *first_tok_out = g->h_dec_meta[48u];
    return 0;
}

int pk_cu_cohere_decode_step(pk_cu_cohere *g, uint32_t n_run, const uint32_t *slots,
                             const uint32_t *in_toks, const uint32_t *pos, uint32_t *out_toks) {
    if (!pk_cu_cohere_has_decoder(g) || !slots || !in_toks || !pos || !out_toks)
        return -1;
    if (n_run == 0 || n_run > CO_DEC_MAX_BATCH || n_run > g->dec_slots)
        return -1;
    if (pk_cu_bind(g->c) != 0) return -1;

    pk_cu_ctx *c = g->c;
    for (uint32_t i = 0; i < n_run; i++) {
        if (slots[i] >= g->dec_slots) return -1;
        g->h_dec_meta[0u  + i] = slots[i];
        g->h_dec_meta[16u + i] = in_toks[i];
        g->h_dec_meta[32u + i] = pos[i];
    }

    /* Capture CUDA Graph once per active batch size n_run in 1..16 */
    if (c->has_graphs && !g->dec_graphs[n_run]) {
        CUgraph graph = NULL;
        if (c->cuStreamBeginCapture(g->dec_stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
            CUresult rcr = record_dec_pass(g, n_run, 0);
            CUresult ecr = c->cuStreamEndCapture(g->dec_stream, &graph);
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

    CUresult cr = c->cuMemcpyHtoDAsync(g->b_dec_meta.ptr, g->h_dec_meta,
                                       48u * sizeof(uint32_t), g->dec_stream);
    if (cr == CUDA_SUCCESS) {
        if (g->dec_graphs[n_run])
            cr = c->cuGraphLaunch(g->dec_graphs[n_run], g->dec_stream);
        else
            cr = record_dec_pass(g, n_run, 0);
    }
    if (cr == CUDA_SUCCESS)
        cr = c->cuMemcpyDtoHAsync(&g->h_dec_meta[48u], g->b_dec_meta.ptr + DEC_META_OUT_OFF,
                                  (size_t)n_run * sizeof(uint32_t), g->dec_stream);
    if (cr != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA Cohere decode step failed");
        return -1;
    }
    if (pk_cu_stream_sync(c, g->dec_stream) != 0)
        return -1;

    memcpy(out_toks, &g->h_dec_meta[48u], (size_t)n_run * sizeof(uint32_t));
    return 0;
}
