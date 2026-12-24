/* Cohere Transcribe 2 (nano 456M & 2B 2.15B) FastConformer encoder AND
 * continuous-batched autoregressive Transformer decoder on Metal 4
 * (W8A16-BF16 mpp::tensor_ops::matmul2d on Apple10+ Neural Accelerators).
 *
 * All weights are unpacked once from .pkf PK_Q8 panels to row-major int8_t in
 * unified memory (~430 MB for nano enc+dec, ~2.11 GB for 2B enc+dec), shared
 * read-only across transcribers until pk_model_free() calls
 * pk_mtl_cohere_release().
 *
 * Decoder projections are packed contiguously for free fusion:
 *   self_q + self_k + self_v -> self_qkv (1 GEMM)
 *   cross_k + cross_v        -> cross_kv (1 GEMM on admit)
 *   gate + up                -> gate_up  (1 GEMM)
 * And every decode step runs in a single MTLCommandBuffer with zero host copies
 * (metadata & argmax tokens live directly in MTLResourceStorageModeShared).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mtl_internal.h"
#include "env.h"
#include "os.h"
#include "pkf.h"
#include "vmath.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t g_mtl_co_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_mtl_co_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_mtl_co_mu); }

#define CO_NO_BIAS       UINT32_MAX
#define CO_DEC_MAX_BATCH 16u

typedef struct {
    uint64_t w_byte_off;
    uint32_t ws_off;
    uint32_t R, K;
} mtl_mat;

typedef struct {
    uint32_t ff1_n, ff1_gate_b, ff1_up_b, ff1_down_b;
    uint32_t att_n, qn, kn, o_b;
    uint32_t conv_n, pw1_b, dw, dw_b, pw2_b;
    uint32_t ff2_n, ff2_gate_b, ff2_up_b, ff2_down_b;
    int      ff1_gu_fused, ff2_gu_fused;
    mtl_mat  ff1_gate, ff1_up, ff1_gate_up, ff1_down;
    mtl_mat  q, k, v, qkv, o;
    mtl_mat  pw1, pw2;
    mtl_mat  ff2_gate, ff2_up, ff2_gate_up, ff2_down;
} mtl_co_layer;

typedef struct {
    uint32_t self_n, self_qn, self_kn;
    uint32_t cross_n, cross_qn, cross_kn;
    uint32_t mlp_n;
    mtl_mat  self_q, self_k, self_v, self_qkv, self_o;
    mtl_mat  cross_q, cross_k, cross_v, cross_kv, cross_o;
    mtl_mat  gate, up, gate_up, down;
} mtl_co_dec_layer;

typedef struct mtl_co_model {
    const pk_model      *m;
    pk_mtl_ctx          *c;
    int                  tier;
    int                  refs;
    int                  released;
    struct mtl_co_model *next;

    pk_mtl_buf w_buf;
    pk_mtl_buf f_buf;
    pk_mtl_buf b_dec_cos_tab; /* exact pk_sincosf [MT][HD/2] */
    pk_mtl_buf b_dec_sin_tab;

    /* Encoder weights */
    uint32_t      conv0_w, conv0_b, dw1_w, dw1_b, pw1_b, dw2_w, dw2_b, pw2_b, out_b, enc_norm;
    mtl_mat       sub_pw1, sub_pw2, sub_out;
    mtl_co_layer *layers;
    uint32_t      n_layers;

    /* Decoder weights */
    int               has_dec;
    int               dec_embed_f32;
    uint64_t          dec_embed_w_byte;
    uint32_t          dec_embed_ws_off;
    uint32_t          dec_norm_off;
    mtl_mat           bridge;
    mtl_mat           dec_head;
    mtl_co_dec_layer *dec_layers;
    uint32_t          n_dec_layers;
} mtl_co_model;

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

typedef struct { const pk_q8 *src; uint64_t byte_off; } mat_plan;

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

static void free_co_model(mtl_co_model *cm) {
    if (!cm) return;
    pk_mtl_buf_free(cm->c, &cm->w_buf);
    pk_mtl_buf_free(cm->c, &cm->f_buf);
    pk_mtl_buf_free(cm->c, &cm->b_dec_cos_tab);
    pk_mtl_buf_free(cm->c, &cm->b_dec_sin_tab);
    free(cm->layers);
    free(cm->dec_layers);
    free(cm);
}

static mtl_co_model *upload_co_model(pk_mtl_ctx *c, const pk_model *m, int tier) {
    const pk_coherew *w = m->co;
    const uint32_t L = m->n_layers, C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = D / H, K_dw = m->conv_kernel;
    const int want_dec = cohere_dec_supported(m) && c->pso.co_dec_embed != NULL
                      && c->pso.co_dec_swiglu != NULL && c->pso.co_dec_self_kv != NULL
                      && c->pso.co_dec_self_attn != NULL && c->pso.co_dec_cross_kv != NULL
                      && c->pso.co_dec_cross_attn != NULL && c->pso.co_dec_argmax != NULL;
    const uint32_t DL = want_dec ? w->dec_layers : 0u;
    const int tied_embed = want_dec && !w->embedf
                        && w->embed.q == w->head.q.q && w->embed.s == w->head.q.s;
    const uint32_t n_mats = 3u + L * 12u
                          + (want_dec ? (2u + DL * 11u + (!w->embedf && !tied_embed ? 1u : 0u)) : 0u);

    mtl_co_model *cm   = calloc(1, sizeof *cm);
    mat_plan     *plan = calloc(n_mats, sizeof *plan);
    if (!cm || !plan) { free(cm); free(plan); return NULL; }

    cm->m = m; cm->c = c; cm->tier = tier; cm->n_layers = L;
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
        plan[mi].byte_off = w_total; \
        (DST).w_byte_off = w_total; \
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
        mtl_co_layer    *dl = &cm->layers[l];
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
        /* F%32==0 && D%32==0 => F*D%1024==0: gate & up are contiguous in w_buf, f_buf scales, and biases. */
        dl->ff1_gu_fused = ((dl->ff1_gate_b == CO_NO_BIAS) == (dl->ff1_up_b == CO_NO_BIAS))
                        && (dl->ff1_up.w_byte_off == dl->ff1_gate.w_byte_off + (uint64_t)F * D);
        if (dl->ff1_gu_fused) {
            dl->ff1_gate_up = (mtl_mat){ dl->ff1_gate.w_byte_off, dl->ff1_gate.ws_off, 2u * F, D };
        }
        ADD_MAT(sl->ff1.down, dl->ff1_down);
        ADD_MAT(sl->q,        dl->q);
        ADD_MAT(sl->k,        dl->k);
        ADD_MAT(sl->v,        dl->v);
        /* D % 32 == 0 guarantees D*D % 256 == 0, so q/k/v are contiguous in w_buf and f_buf. */
        dl->qkv.w_byte_off = dl->q.w_byte_off;
        dl->qkv.ws_off     = dl->q.ws_off;
        dl->qkv.R          = 3u * D;
        dl->qkv.K          = D;
        ADD_MAT(sl->o,        dl->o);
        ADD_MAT(sl->pw1,      dl->pw1);
        ADD_MAT(sl->pw2,      dl->pw2);
        ADD_MAT(sl->ff2.gate, dl->ff2_gate);
        ADD_MAT(sl->ff2.up,   dl->ff2_up);
        dl->ff2_gu_fused = ((dl->ff2_gate_b == CO_NO_BIAS) == (dl->ff2_up_b == CO_NO_BIAS))
                        && (dl->ff2_up.w_byte_off == dl->ff2_gate.w_byte_off + (uint64_t)F * D);
        if (dl->ff2_gu_fused) {
            dl->ff2_gate_up = (mtl_mat){ dl->ff2_gate.w_byte_off, dl->ff2_gate.ws_off, 2u * F, D };
        }
        ADD_MAT(sl->ff2.down, dl->ff2_down);
    }

    if (want_dec && ok) {
        const uint32_t dH = w->H, dHD = w->HD;
        ok &= fvec_push(&fv, w->dec_norm, dH, &cm->dec_norm_off) == 0;
        ADD_MAT(w->bridge, cm->bridge);
        ADD_MAT(w->head,   cm->dec_head);
        if (w->embedf) {
            cm->dec_embed_f32    = 1;
            cm->dec_embed_w_byte = 0;
            ok &= fvec_push(&fv, w->embedf, w->V * dH, &cm->dec_embed_ws_off) == 0;
        } else if (tied_embed) {
            cm->dec_embed_f32    = 0;
            cm->dec_embed_w_byte = cm->dec_head.w_byte_off;
            cm->dec_embed_ws_off = cm->dec_head.ws_off;
        } else {
            mtl_mat em = {0};
            ADD_Q8(&w->embed, em);
            cm->dec_embed_f32    = 0;
            cm->dec_embed_w_byte = em.w_byte_off;
            cm->dec_embed_ws_off = em.ws_off;
        }
        for (uint32_t l = 0; l < DL && ok; l++) {
            const pk_co_dec  *sl = &w->dl[l];
            mtl_co_dec_layer *dl = &cm->dec_layers[l];
            ok &= fvec_push(&fv, sl->self.norm,  dH,  &dl->self_n)   == 0;
            ok &= fvec_push(&fv, sl->self.qn,    dHD, &dl->self_qn)  == 0;
            ok &= fvec_push(&fv, sl->self.kn,    dHD, &dl->self_kn)  == 0;
            ok &= fvec_push(&fv, sl->cross.norm, dH,  &dl->cross_n)  == 0;
            ok &= fvec_push(&fv, sl->cross.qn,   dHD, &dl->cross_qn) == 0;
            ok &= fvec_push(&fv, sl->cross.kn,   dHD, &dl->cross_kn) == 0;
            ok &= fvec_push(&fv, sl->mlp_n,      dH,  &dl->mlp_n)    == 0;

            /* Pack self q/k/v contiguously (R*K % 256 == 0 since HD=128 and H%32==0) */
            ADD_MAT(sl->self.q,  dl->self_q);
            ADD_MAT(sl->self.k,  dl->self_k);
            ADD_MAT(sl->self.v,  dl->self_v);
            dl->self_qkv.w_byte_off = dl->self_q.w_byte_off;
            dl->self_qkv.ws_off     = dl->self_q.ws_off;
            dl->self_qkv.R          = dl->self_q.R + dl->self_k.R + dl->self_v.R;
            dl->self_qkv.K          = dl->self_q.K;
            ADD_MAT(sl->self.o,  dl->self_o);

            ADD_MAT(sl->cross.q, dl->cross_q);
            /* Pack cross k/v contiguously */
            ADD_MAT(sl->cross.k, dl->cross_k);
            ADD_MAT(sl->cross.v, dl->cross_v);
            dl->cross_kv.w_byte_off = dl->cross_k.w_byte_off;
            dl->cross_kv.ws_off     = dl->cross_k.ws_off;
            dl->cross_kv.R          = dl->cross_k.R + dl->cross_v.R;
            dl->cross_kv.K          = dl->cross_k.K;
            ADD_MAT(sl->cross.o, dl->cross_o);

            /* Pack gate/up contiguously (P%32==0 and H%32==0 => P*H % 1024 == 0) */
            ADD_MAT(sl->gate,    dl->gate);
            ADD_MAT(sl->up,      dl->up);
            dl->gate_up.w_byte_off = dl->gate.w_byte_off;
            dl->gate_up.ws_off     = dl->gate.ws_off;
            dl->gate_up.R          = dl->gate.R + dl->up.R;
            dl->gate_up.K          = dl->gate.K;
            ADD_MAT(sl->down,    dl->down);
        }
        cm->has_dec = ok;
    }
#undef ADD_MAT
#undef ADD_Q8

    if (!ok || pk_mtl_buf_alloc(c, &cm->f_buf, (size_t)fv.len * sizeof(float)) != 0
        || pk_mtl_buf_alloc(c, &cm->w_buf, (size_t)w_total) != 0) {
        free(fv.data); free(plan); free_co_model(cm);
        return NULL;
    }
    memcpy(cm->f_buf.ptr, fv.data, (size_t)fv.len * sizeof(float));
    free(fv.data);

    if (cm->has_dec) {
        const uint32_t MT = w->max_tokens, h2 = w->HD / 2u;
        size_t rsz = (size_t)MT * h2 * sizeof(float);
        if (pk_mtl_buf_alloc(c, &cm->b_dec_cos_tab, rsz) != 0
            || pk_mtl_buf_alloc(c, &cm->b_dec_sin_tab, rsz) != 0) {
            free(plan); free_co_model(cm);
            return NULL;
        }
        float *ct = (float *)cm->b_dec_cos_tab.ptr;
        float *st = (float *)cm->b_dec_sin_tab.ptr;
        for (uint32_t pos = 0; pos < MT; pos++)
            for (uint32_t i = 0; i < h2; i++)
                pk_sincosf((float)pos * w->dec_rope[i], &st[(size_t)pos * h2 + i], &ct[(size_t)pos * h2 + i]);
    }

    int8_t *wdst = (int8_t *)cm->w_buf.ptr;
    pk_mtl_unpack_item *uit = malloc(mi * sizeof *uit);
    if (uit) {
        for (uint32_t i = 0; i < mi; i++)
            uit[i] = (pk_mtl_unpack_item){ wdst + plan[i].byte_off, plan[i].src->q, plan[i].src->rows, plan[i].src->cols };
        pk_mtl_unpack_q8_many(uit, mi);
        free(uit);
    } else {
        for (uint32_t i = 0; i < mi; i++)
            pk_mtl_unpack_q8(wdst + plan[i].byte_off, plan[i].src->q, plan[i].src->rows, plan[i].src->cols);
    }

    free(plan);
    return cm;
}

static mtl_co_model *g_co_cache = NULL;

static mtl_co_model *get_co_model(pk_mtl_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (mtl_co_model *p = g_co_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++; cache_unlock(); return p;
        }
    }
    cache_unlock();

    mtl_co_model *cm = upload_co_model(c, m, tier);
    if (!cm) return NULL;

    cache_lock();
    for (mtl_co_model *p = g_co_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++; cache_unlock(); free_co_model(cm); return p;
        }
    }
    cm->refs = 1; cm->next = g_co_cache; g_co_cache = cm;
    cache_unlock();
    return cm;
}

static void put_co_model(mtl_co_model *cm) {
    if (!cm) return;
    int do_free = 0;
    cache_lock();
    /* nothing finds a lost context's copy again: a reopened GPU uploads its own */
    if (--cm->refs == 0 && (cm->released || atomic_load(&cm->c->lost))) {
        mtl_co_model **pp = &g_co_cache;
        while (*pp && *pp != cm) pp = &(*pp)->next;
        if (*pp == cm) *pp = cm->next;
        do_free = 1;
    }
    cache_unlock();
    if (do_free) free_co_model(cm);
}

void pk_mtl_cohere_release(const pk_model *m) {
    mtl_co_model *dead = NULL;
    cache_lock();
    mtl_co_model **pp = &g_co_cache;
    while (*pp) {
        mtl_co_model *p = *pp;
        if (p->m == m) {
            p->released = 1;
            if (p->refs == 0) {
                *pp = p->next; p->next = dead; dead = p; continue;
            }
        }
        pp = &p->next;
    }
    cache_unlock();
    while (dead) {
        mtl_co_model *nx = dead->next;
        free_co_model(dead);
        dead = nx;
    }
}

/* ------------------------------------------- per-transcriber workspace --- */

#define DEC_META_SLOTS_OFF (0u  * sizeof(uint32_t))
#define DEC_META_IN_OFF    (16u * sizeof(uint32_t))
#define DEC_META_POS_OFF   (32u * sizeof(uint32_t))
#define DEC_META_OUT_OFF   (48u * sizeof(uint32_t))
#define DEC_META_SLOTA_OFF (64u * sizeof(uint32_t))
#define DEC_META_BYTES     (80u * sizeof(uint32_t))

struct pk_mtl_cohere {
    pk_mtl_ctx   *c;
    mtl_co_model *cm;
    pk_gpu_info   info;

    /* Encoder workspace (isolated from decoder workspace for background overlap) */
    uint32_t max_T0, max_T3, max_B;
    pk_mtl_buf b_feat[PK_GPU_ASR_MAX_BATCH];
    pk_mtl_buf b_lens;
    pk_mtl_buf b_s1, b_s2;
    pk_mtl_buf b_x, b_q, b_o;
    pk_mtl_buf b_hc, b_hb;
    pk_mtl_buf b_act_bf, b_act_bf2;
    pk_mtl_buf b_cosr, b_sinr;

    /* Decoder workspace */
    uint32_t dec_slots, dec_max_A;
    pk_mtl_buf b_dec_meta;
    pk_mtl_buf b_dec_ex, b_dec_xb, b_dec_xkv;
    pk_mtl_buf b_dec_h, b_dec_qkv, b_dec_q, b_dec_o, b_dec_gu;
    pk_mtl_buf b_dec_act_bf, b_dec_act_bf2, b_dec_logits, b_dec_splitk;
    pk_mtl_buf b_dec_sk, b_dec_sv;
    pk_mtl_buf b_dec_ck_q, b_dec_ck_s, b_dec_cv_q, b_dec_cv_s;
};

static void free_dec_ws(pk_mtl_cohere *g) {
    pk_mtl_ctx *c = g->c;
    pk_mtl_buf_free(c, &g->b_dec_meta);
    pk_mtl_buf_free(c, &g->b_dec_ex);
    pk_mtl_buf_free(c, &g->b_dec_xb);
    pk_mtl_buf_free(c, &g->b_dec_xkv);
    pk_mtl_buf_free(c, &g->b_dec_h);
    pk_mtl_buf_free(c, &g->b_dec_qkv);
    pk_mtl_buf_free(c, &g->b_dec_q);
    pk_mtl_buf_free(c, &g->b_dec_o);
    pk_mtl_buf_free(c, &g->b_dec_gu);
    pk_mtl_buf_free(c, &g->b_dec_act_bf);
    pk_mtl_buf_free(c, &g->b_dec_act_bf2);
    pk_mtl_buf_free(c, &g->b_dec_logits);
    pk_mtl_buf_free(c, &g->b_dec_splitk);
    pk_mtl_buf_free(c, &g->b_dec_sk);
    pk_mtl_buf_free(c, &g->b_dec_sv);
    pk_mtl_buf_free(c, &g->b_dec_ck_q);
    pk_mtl_buf_free(c, &g->b_dec_ck_s);
    pk_mtl_buf_free(c, &g->b_dec_cv_q);
    pk_mtl_buf_free(c, &g->b_dec_cv_s);
    g->dec_slots = 0;
    g->dec_max_A = 0;
}

static void free_ws(pk_mtl_cohere *g) {
    pk_mtl_ctx *c = g->c;
    for (int i = 0; i < PK_GPU_ASR_MAX_BATCH; i++)
        pk_mtl_buf_free(c, &g->b_feat[i]);
    pk_mtl_buf_free(c, &g->b_lens);
    pk_mtl_buf_free(c, &g->b_s1);
    pk_mtl_buf_free(c, &g->b_s2);
    pk_mtl_buf_free(c, &g->b_x);
    pk_mtl_buf_free(c, &g->b_q);
    pk_mtl_buf_free(c, &g->b_o);
    pk_mtl_buf_free(c, &g->b_hc);
    pk_mtl_buf_free(c, &g->b_hb);
    pk_mtl_buf_free(c, &g->b_act_bf);
    pk_mtl_buf_free(c, &g->b_act_bf2);
    pk_mtl_buf_free(c, &g->b_cosr);
    pk_mtl_buf_free(c, &g->b_sinr);
    g->max_T0 = g->max_T3 = g->max_B = 0;
}

static int ensure_ws(pk_mtl_cohere *g, uint32_t T0, uint32_t T3_stride, uint32_t B) {
    if (T0 <= g->max_T0 && T3_stride <= g->max_T3 && B <= g->max_B) return 0;
    uint32_t prev_T0 = g->max_T0, prev_T3 = g->max_T3, prev_B = g->max_B;
    free_ws(g);

    pk_mtl_ctx       *c = g->c;
    const pk_model   *m = g->cm->m;
    const pk_coherew *w = m->co;
    uint32_t T0c = T0 < 512u ? 512u : T0;
    if (T0c < T3_stride * 8u) T0c = T3_stride * 8u;
    if (T0c < prev_T0) T0c = prev_T0;
    uint32_t Bc = B < prev_B ? prev_B : B;
    uint32_t T1 = (T0c + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    if (T3 < T3_stride) T3 = T3_stride;
    if (T3 < prev_T3)   T3 = prev_T3;
    uint32_t Ttot = Bc * T3;
    uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    uint32_t C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    uint32_t H = m->n_heads, dk = D / H, h2 = dk / 2u;

    size_t s1_el = (size_t)T1 * F1 * C;
    if ((size_t)Ttot * 2u * F > s1_el) s1_el = (size_t)Ttot * 2u * F;
    if ((size_t)Ttot * 2u * D > s1_el) s1_el = (size_t)Ttot * 2u * D;
    size_t s2_el = (size_t)T2 * F2 * C;
    if ((size_t)T3 * F3 * C > s2_el)   s2_el = (size_t)T3 * F3 * C;
    if ((size_t)Ttot * F > s2_el)      s2_el = (size_t)Ttot * F;

    size_t act_el = (size_t)Ttot * F;
    if ((size_t)Ttot * D > act_el)     act_el = (size_t)Ttot * D;
    if ((size_t)T2 * F2 * C > act_el)  act_el = (size_t)T2 * F2 * C;
    if ((size_t)T3 * F3 * C > act_el)  act_el = (size_t)T3 * F3 * C;

    int ok = 1;
    for (uint32_t b = 0; b < Bc && ok; b++)
        ok &= pk_mtl_buf_alloc(c, &g->b_feat[b], (size_t)T0c * F0 * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_lens,    4u * sizeof(uint32_t)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_s1,      s1_el * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_s2,      s2_el * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_x,       (size_t)Ttot * D * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_q,       (size_t)Ttot * 3u * D * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_o,       (size_t)Ttot * D * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_act_bf,  act_el * 2u) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_act_bf2, act_el * 2u) == 0;
    if (ok && w->has_align) {
        ok &= pk_mtl_buf_alloc(c, &g->b_hc, (size_t)Ttot * D * sizeof(float)) == 0;
        ok &= pk_mtl_buf_alloc(c, &g->b_hb, (size_t)Ttot * D * sizeof(float)) == 0;
    }

    size_t rsz = (size_t)T3 * h2 * sizeof(float);
    ok &= pk_mtl_buf_alloc(c, &g->b_cosr, rsz) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_sinr, rsz) == 0;
    if (!ok) { free_ws(g); return -1; }

    float *cosr = (float *)g->b_cosr.ptr, *sinr = (float *)g->b_sinr.ptr;
    for (uint32_t t = 0; t < T3; t++)
        for (uint32_t i = 0; i < h2; i++)
            pk_sincosf((float)t * w->rope[i], &sinr[(size_t)t * h2 + i], &cosr[(size_t)t * h2 + i]);

    g->max_T0 = T0c; g->max_T3 = T3; g->max_B = Bc;
    return 0;
}

/* ------------------------------------------- kernel arg structs --- */

typedef struct { uint32_t T, D, w_off, b_off, mode; float eps; } ln_args;
typedef struct { uint32_t Ti, Fi, C, w_off, b_off, flags; } conv3x3_args;
typedef struct { uint32_t T_stride, D, K, dw_off, dwb_off, mode; } conv_glu_args;
typedef struct { uint32_t T, N, mode; } swiglu_args;
typedef struct { uint32_t T_stride, S_in, H, dk, qn_off, kn_off; float eps; } qknorm_rope_args;
typedef struct { uint32_t T_stride, D, S_in, H, dk; float scale; uint32_t out_bf; } cohere_attn_args;

typedef struct { uint32_t n_run, H, emb_w_off, emb_w_off_hi, emb_ws_off, is_f32; } co_dec_embed_args;
typedef struct { uint32_t T, P, mode; } co_dec_swiglu_args;
typedef struct { uint32_t layer, dec_layers, QH, KH, HD, max_tokens, qn_off, kn_off; float eps; } co_dec_self_kv_args;
typedef struct { uint32_t layer, dec_layers, QH, KH, max_tokens; float scale; uint32_t out_bf; } co_dec_self_attn_args;
typedef struct { uint32_t slot, layer, dec_layers, QH, max_A, A, kn_off; float eps; } co_dec_cross_kv_args;
typedef struct { uint32_t layer, dec_layers, QH, max_A, qn_off; float eps, scale; uint32_t out_bf; } co_dec_cross_attn_args;
typedef struct { uint32_t n_run, V; } co_dec_argmax_args;

/* --------------------------------------- encoder dispatch helpers --- */

static void enc_rms(pk_mtl_cohere *g, id<MTLComputeCommandEncoder> enc,
                    const pk_mtl_buf *X, size_t x_byte_off,
                    const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                    uint32_t T, uint32_t D, uint32_t w_off, uint32_t omode, float eps) {
    ln_args a = { T, D, w_off, 0u, omode | 4u, eps };
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.layernorm];
    [enc setBuffer:(__bridge id<MTLBuffer>)X->buf           offset:(NSUInteger)x_byte_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)g->cm->f_buf.buf offset:0                      atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutF->buf        offset:0                      atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutBF->buf       offset:0                      atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_conv2d(pk_mtl_cohere *g, id<MTLComputeCommandEncoder> enc,
                       const pk_mtl_buf *In, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                       uint32_t Ti, uint32_t Fi, uint32_t C, uint32_t w_off, uint32_t b_off, uint32_t flags) {
    conv3x3_args a = { Ti, Fi, C, w_off, b_off, flags };
    uint32_t Fo = (Fi + 1u) / 2u, To = (Ti + 1u) / 2u;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.conv3x3s2];
    [enc setBuffer:(__bridge id<MTLBuffer>)In->buf          offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)g->cm->f_buf.buf offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutF->buf        offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutBF->buf       offset:0 atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((C + 63u) / 64u, Fo, (To + 3u) / 4u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
}

static void co_gemm(pk_mtl_cohere *g, id<MTLComputeCommandEncoder> enc, const mtl_mat *mat,
                    const pk_mtl_buf *A_bf, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                    uint32_t T, uint32_t bias_off, uint32_t flags) {
    uint32_t bo = bias_off == CO_NO_BIAS ? 0u : bias_off;
    uint32_t fl = bias_off == CO_NO_BIAS ? (flags & ~1u) : (flags | 1u);
    pk_mtl_encode_gemm(g->c, (__bridge void *)enc,
                       &g->cm->w_buf, &g->cm->f_buf, A_bf, OutF, OutBF,
                       mat->R, mat->K, T, mat->R, mat->w_byte_off, mat->ws_off, bo, fl);
}

static void co_dec_gemm(pk_mtl_cohere *g, id<MTLComputeCommandEncoder> enc, const mtl_mat *mat,
                        const pk_mtl_buf *A_bf, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                        uint32_t T, uint32_t bias_off, uint32_t flags) {
    uint32_t bo = bias_off == CO_NO_BIAS ? 0u : bias_off;
    uint32_t fl = bias_off == CO_NO_BIAS ? (flags & ~1u) : (flags | 1u);
    pk_mtl_encode_gemm_splitk(g->c, (__bridge void *)enc,
                              &g->cm->w_buf, &g->cm->f_buf, A_bf, OutF, OutBF, &g->b_dec_splitk,
                              mat->R, mat->K, T, mat->R, mat->w_byte_off, mat->ws_off, bo, fl);
}

static void enc_ff(pk_mtl_cohere *g, id<MTLComputeCommandEncoder> enc,
                   uint32_t Ttot, uint32_t D, uint32_t F, uint32_t norm_off,
                   int gu_fused, const mtl_mat *gate_up,
                   const mtl_mat *gate, uint32_t gate_b,
                   const mtl_mat *up,   uint32_t up_b,
                   const mtl_mat *down, uint32_t down_b, float eps) {
    enc_rms(g, enc, &g->b_x, 0u, &g->b_x, &g->b_act_bf, Ttot, D, norm_off, 1u, eps);
    if (gu_fused) {
        co_gemm(g, enc, gate_up, &g->b_act_bf, &g->b_s1, &g->b_act_bf2, Ttot, gate_b, 0u);
        co_dec_swiglu_args sw = { Ttot, F, 1u };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.co_dec_swiglu];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_s1.buf      offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_o.buf       offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf2.buf offset:0 atIndex:2];
        [enc setBytes:&sw length:sizeof sw atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((Ttot * F + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    } else {
        co_gemm(g, enc, gate, &g->b_act_bf, &g->b_s1, &g->b_act_bf2, Ttot, gate_b, 0u);
        co_gemm(g, enc, up,   &g->b_act_bf, &g->b_s2, &g->b_act_bf2, Ttot, up_b,   0u);
        swiglu_args sa = { Ttot, F, 1u }; /* mode 1: write bfloat directly to b_act_bf2 */
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.cohere_swiglu];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_s1.buf      offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_s2.buf      offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_o.buf       offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf2.buf offset:0 atIndex:3];
        [enc setBytes:&sa length:sizeof sa atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((Ttot * F + 255u) / 256u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
    co_gemm(g, enc, down, &g->b_act_bf2, &g->b_x, &g->b_act_bf, Ttot, down_b, 2u);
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

pk_mtl_cohere *pk_mtl_cohere_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!cohere_model_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Cohere geometry not supported on Metal");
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
    pk_mtl_ctx *c = pk_mtl_acquire(mode == PK_GPU_MODE_FORCE, &gi);
    if (!c) { if (info_out) *info_out = gi; return NULL; }
    if (mode == PK_GPU_MODE_AUTO && !gi.asr) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Metal GPU not enabled for ASR");
        }
        return NULL;
    }

    uint64_t need = estimate_weight_bytes(m) + 256ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_mtl_avail_bytes(c) / 100ull) * 85ull;
    if (need > cap) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "insufficient GPU memory");
        }
        return NULL;
    }

    mtl_co_model *cm = get_co_model(c, m, c->tier);
    if (!cm) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Metal weight unpack failed");
        }
        return NULL;
    }

    pk_mtl_cohere *g = calloc(1, sizeof *g);
    if (!g) { put_co_model(cm); return NULL; }
    g->c = c; g->cm = cm; g->info = gi;
    if (info_out) *info_out = g->info;
    return g;
}

void pk_mtl_cohere_free(pk_mtl_cohere *g) {
    if (!g) return;
    free_dec_ws(g);
    free_ws(g);
    put_co_model(g->cm);
    free(g);
}

int pk_mtl_cohere_info(const pk_mtl_cohere *g, pk_gpu_info *out) {
    return g && pk_mtl_context_info(g->c, &g->info, out);
}

int pk_mtl_cohere_fast_cpu(const pk_mtl_cohere *g, int fast, int total) {
    (void)g; (void)fast; (void)total;
    return 0;
}

/* ----------------------------------------------------------- encoder --- */

int pk_mtl_cohere_encode_batch(pk_mtl_cohere *g, uint32_t B, const float *const *feats,
                               const uint32_t *T0s, float *const *x_outs,
                               float *const *hc_outs, float *const *hb_outs,
                               uint32_t *T3_outs) {
    if (!g || !feats || !T0s || !x_outs || B == 0 || B > PK_GPU_ASR_MAX_BATCH)
        return -1;
    if (atomic_load(&g->c->lost))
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

    pk_mtl_ctx         *c  = g->c;
    const mtl_co_model *cm = g->cm;
    const pk_model     *m  = cm->m;
    const pk_coherew   *w  = m->co;
    if (!w->has_align) need_hc = need_hb = 0;

    const uint32_t Ttot = B * T3_stride;
    const uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    const uint32_t C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = D / H, K_dw = m->conv_kernel;
    const float eps = w->rms_eps, scale = 1.0f / sqrtf((float)dk);
    const size_t total_out_bytes = (size_t)Ttot * D * sizeof(float);
    const double t_start = pk_env_on("PIQUITO_GPU_PROFILE") ? pk_os_now() : 0.0;

    memcpy(g->b_lens.ptr, T3_lens, sizeof T3_lens);
    for (uint32_t b = 0; b < B; b++) {
        memcpy(g->b_feat[b].ptr, feats[b], (size_t)T0s[b] * F0 * sizeof(float));
        if (T3_lens[b] < T3_stride) {
            memset((float *)g->b_x.ptr + ((size_t)b * T3_stride + T3_lens[b]) * D,
                   0, (size_t)(T3_stride - T3_lens[b]) * D * sizeof(float));
        }
    }

    void *cb = pk_mtl_cb_begin(c);
    if (!cb) return -1;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];

        /* 1. Subsampling per chunk (with SiLU) */
        for (uint32_t b = 0; b < B; b++) {
            const uint32_t t0 = T0s[b], t1 = (t0 + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = T3_lens[b];
            enc_conv2d(g, enc, &g->b_feat[b], &g->b_s1, &g->b_act_bf, t0, F0, C, cm->conv0_w, cm->conv0_b, 4u);
            enc_conv2d(g, enc, &g->b_s1,      &g->b_s2, &g->b_act_bf, t1, F1, C, cm->dw1_w,   cm->dw1_b,   1u | 8u);
            co_gemm(g, enc, &cm->sub_pw1, &g->b_act_bf, &g->b_s1, &g->b_act_bf2, t2 * F2, cm->pw1_b, 8u);
            enc_conv2d(g, enc, &g->b_s1,      &g->b_s2, &g->b_act_bf, t2, F2, C, cm->dw2_w,   cm->dw2_b,   1u | 8u);
            co_gemm(g, enc, &cm->sub_pw2, &g->b_act_bf, &g->b_s1, &g->b_act_bf2, t3 * F3, cm->pw2_b, 8u | 32u);
            if (b == 0) {
                co_gemm(g, enc, &cm->sub_out, &g->b_act_bf2, &g->b_x, &g->b_act_bf, t3, cm->out_b, 0u);
            } else {
                co_gemm(g, enc, &cm->sub_out, &g->b_act_bf2, &g->b_o, &g->b_act_bf, t3, cm->out_b, 0u);
                [enc endEncoding];
                id<MTLBlitCommandEncoder> blit = [mcb blitCommandEncoder];
                [blit copyFromBuffer:(__bridge id<MTLBuffer>)g->b_o.buf sourceOffset:0
                            toBuffer:(__bridge id<MTLBuffer>)g->b_x.buf
                   destinationOffset:(NSUInteger)((size_t)b * T3_stride * D * sizeof(float))
                                size:(size_t)t3 * D * sizeof(float)];
                [blit endEncoding];
                enc = [mcb computeCommandEncoder];
            }
        }

        /* 2. All FastConformer layers + optional alignment taps */
        void *nax_attn_pso = NULL;
        if (c->has_apple10 && c->pso.cohere_qknorm_rope_bf) {
            if (dk == 96u)       nax_attn_pso = c->pso.cohere_attn_nax_dk96;
            else if (dk == 128u) nax_attn_pso = c->pso.cohere_attn_nax_dk128;
            else if (dk == 160u) nax_attn_pso = c->pso.cohere_attn_nax_dk160;
        }
        for (uint32_t l = 0; l < cm->n_layers; l++) {
            const mtl_co_layer *L = &cm->layers[l];

            enc_ff(g, enc, Ttot, D, F, L->ff1_n, L->ff1_gu_fused, &L->ff1_gate_up,
                   &L->ff1_gate, L->ff1_gate_b, &L->ff1_up, L->ff1_up_b, &L->ff1_down, L->ff1_down_b, eps);

            enc_rms(g, enc, &g->b_x, 0u, &g->b_x, &g->b_act_bf, Ttot, D, L->att_n, 1u, eps);
            if (nax_attn_pso) {
                co_gemm(g, enc, &L->qkv, &g->b_act_bf, &g->b_o, &g->b_q, Ttot, CO_NO_BIAS, 32u);
                id<MTLBuffer> bq = (__bridge id<MTLBuffer>)g->b_q.buf;
                qknorm_rope_args qa = { T3_stride, 3u * D, H, dk, L->qn, L->kn, eps };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.cohere_qknorm_rope_bf];
                [enc setBuffer:bq                                    offset:0                  atIndex:0];
                [enc setBuffer:bq                                    offset:(NSUInteger)D * 2u atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)cm->f_buf.buf offset:0                  atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_cosr.buf offset:0                  atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_sinr.buf offset:0                  atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_lens.buf offset:0                  atIndex:5];
                [enc setBytes:&qa length:sizeof qa atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(2u * H, T3_stride, B)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                cohere_attn_args aa = { T3_stride, D, 3u * D, H, dk, scale, 1u };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)nax_attn_pso];
                [enc setBuffer:bq                                      offset:0                         atIndex:0];
                [enc setBuffer:bq                                      offset:(NSUInteger)D * 2u        atIndex:1];
                [enc setBuffer:bq                                      offset:(NSUInteger)(2u * D) * 2u atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf offset:0                         atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_lens.buf   offset:0                         atIndex:4];
                [enc setBytes:&aa length:sizeof aa atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(H, (T3_stride + 31u) / 32u, B)
                    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            } else {
                co_gemm(g, enc, &L->qkv, &g->b_act_bf, &g->b_q, &g->b_act_bf2, Ttot, CO_NO_BIAS, 0u);
                id<MTLBuffer> bq = (__bridge id<MTLBuffer>)g->b_q.buf;
                qknorm_rope_args qa = { T3_stride, 3u * D, H, dk, L->qn, L->kn, eps };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.cohere_qknorm_rope];
                [enc setBuffer:bq                                    offset:0                  atIndex:0];
                [enc setBuffer:bq                                    offset:(NSUInteger)D * 4u atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)cm->f_buf.buf offset:0                  atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_cosr.buf offset:0                  atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_sinr.buf offset:0                  atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_lens.buf offset:0                  atIndex:5];
                [enc setBytes:&qa length:sizeof qa atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(2u * H, T3_stride, B)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                cohere_attn_args aa = { T3_stride, D, 3u * D, H, dk, scale, 1u };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.cohere_attn];
                [enc setBuffer:bq                                      offset:0                         atIndex:0];
                [enc setBuffer:bq                                      offset:(NSUInteger)D * 4u        atIndex:1];
                [enc setBuffer:bq                                      offset:(NSUInteger)(2u * D) * 4u atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_o.buf      offset:0                         atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf offset:0                         atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_lens.buf   offset:0                         atIndex:5];
                [enc setBytes:&aa length:sizeof aa atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(H, (T3_stride + 15u) / 16u, B)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
            co_gemm(g, enc, &L->o, &g->b_act_bf, &g->b_x, &g->b_act_bf2, Ttot, L->o_b, 2u);

            enc_rms(g, enc, &g->b_x, 0u, &g->b_x, &g->b_act_bf, Ttot, D, L->conv_n, 1u, eps);
            co_gemm(g, enc, &L->pw1, &g->b_act_bf, &g->b_s1, &g->b_act_bf2, Ttot, L->pw1_b, 0u);
            {
                conv_glu_args ca = { T3_stride, D, K_dw, L->dw, L->dw_b, 1u };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.conv_glu_dw];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_s1.buf     offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)cm->f_buf.buf   offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_o.buf      offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_lens.buf   offset:0 atIndex:4];
                [enc setBytes:&ca length:sizeof ca atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(D / 32u, (T3_stride + 15u) / 16u, B)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            co_gemm(g, enc, &L->pw2, &g->b_act_bf, &g->b_x, &g->b_act_bf2, Ttot, L->pw2_b, 2u);

            enc_ff(g, enc, Ttot, D, F, L->ff2_n, L->ff2_gu_fused, &L->ff2_gate_up,
                   &L->ff2_gate, L->ff2_gate_b, &L->ff2_up, L->ff2_up_b, &L->ff2_down, L->ff2_down_b, eps);

            if ((need_hc && l == w->al.ctc_layer) || (need_hb && l == w->al.boundary_layer)) {
                [enc endEncoding];
                id<MTLBlitCommandEncoder> blit = [mcb blitCommandEncoder];
                if (need_hc && l == w->al.ctc_layer) {
                    [blit copyFromBuffer:(__bridge id<MTLBuffer>)g->b_x.buf sourceOffset:0
                                toBuffer:(__bridge id<MTLBuffer>)g->b_hc.buf destinationOffset:0
                                    size:total_out_bytes];
                }
                if (need_hb && l == w->al.boundary_layer) {
                    [blit copyFromBuffer:(__bridge id<MTLBuffer>)g->b_x.buf sourceOffset:0
                                toBuffer:(__bridge id<MTLBuffer>)g->b_hb.buf destinationOffset:0
                                    size:total_out_bytes];
                }
                [blit endEncoding];
                enc = [mcb computeCommandEncoder];
            }
        }

        /* 3. Final RMSNorm (in-place FP32) */
        enc_rms(g, enc, &g->b_x, 0u, &g->b_x, &g->b_act_bf, Ttot, D, cm->enc_norm, 0u, eps);
        [enc endEncoding];
    }

    if (pk_mtl_cb_commit_wait(c, cb) != 0)
        return -1;

    for (uint32_t b = 0; b < B; b++) {
        size_t off   = (size_t)b * T3_stride * D;
        size_t bytes = (size_t)T3_lens[b] * D * sizeof(float);
        memcpy(x_outs[b], (const float *)g->b_x.ptr + off, bytes);
        if (need_hc && hc_outs && hc_outs[b])
            memcpy(hc_outs[b], (const float *)g->b_hc.ptr + off, bytes);
        if (need_hb && hb_outs && hb_outs[b])
            memcpy(hb_outs[b], (const float *)g->b_hb.ptr + off, bytes);
        if (T3_outs) T3_outs[b] = T3_lens[b];
    }

    if (t_start > 0.0) {
        double ms = (pk_os_now() - t_start) * 1000.0;
        fprintf(stderr, "metal cohere enc batch B=%u T3_max=%u: %.2f ms (%.2f ms/chunk)\n",
                B, T3_max, ms, ms / (double)B);
    }
    return 0;
}

uint32_t pk_mtl_cohere_encode(pk_mtl_cohere *g, const float *feat, uint32_t T0,
                              float *x_out, float *hc_out, float *hb_out) {
    uint32_t T3 = 0;
    float *hcs[1] = { hc_out }, *hbs[1] = { hb_out };
    if (pk_mtl_cohere_encode_batch(g, 1u, &feat, &T0, &x_out,
                                   hc_out ? hcs : NULL, hb_out ? hbs : NULL, &T3) != 0)
        return 0;
    return T3;
}

/* ------------------------------------------- Metal 4 GPU decoder --- */

int pk_mtl_cohere_has_decoder(const pk_mtl_cohere *g) {
    return g && g->cm && g->cm->has_dec && !atomic_load(&g->c->lost);
}

int pk_mtl_cohere_decode_setup(pk_mtl_cohere *g, uint32_t n_slots, uint32_t max_A) {
    if (!pk_mtl_cohere_has_decoder(g) || n_slots == 0 || n_slots > CO_DEC_MAX_BATCH || max_A == 0)
        return -1;

    uint32_t Ac = (max_A + 31u) & ~31u;
    if (Ac < 64u) Ac = 64u;
    if (n_slots <= g->dec_slots && Ac <= g->dec_max_A)
        return 0;

    uint32_t sc = n_slots > g->dec_slots ? n_slots : g->dec_slots;
    if (Ac < g->dec_max_A) Ac = g->dec_max_A;
    free_dec_ws(g);

    pk_mtl_ctx       *c = g->c;
    const pk_model   *m = g->cm->m;
    const pk_coherew *w = m->co;
    const uint32_t D = m->d_model, H = w->H, P = w->P, V = w->V;
    const uint32_t QH = w->QH, KH = w->KH, HD = w->HD, Q = QH * HD, KV = KH * HD;
    const uint32_t DL = w->dec_layers, MT = w->max_tokens;

    size_t sk_bytes  = (size_t)sc * DL * KH * MT * HD * sizeof(float);
    size_t ckq_bytes = (size_t)sc * DL * QH * Ac * HD;
    size_t cks_bytes = (size_t)sc * DL * QH * Ac * sizeof(float);
    size_t act_el    = (size_t)Ac * (D > H ? D : H);
    if ((size_t)CO_DEC_MAX_BATCH * P > act_el) act_el = (size_t)CO_DEC_MAX_BATCH * P;
    if ((size_t)CO_DEC_MAX_BATCH * H > act_el) act_el = (size_t)CO_DEC_MAX_BATCH * H;
    if ((size_t)CO_DEC_MAX_BATCH * Q > act_el) act_el = (size_t)CO_DEC_MAX_BATCH * Q;

    uint64_t need = 2ull * sk_bytes + 2ull * ckq_bytes + 2ull * cks_bytes
                  + (size_t)Ac * (D + H + 2u * Q) * sizeof(float)
                  + (size_t)CO_DEC_MAX_BATCH * (H + 2u * Q + 2u * KV + 2u * P + V) * sizeof(float)
                  + 4ull * act_el + 32ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_mtl_avail_bytes(c) / 100ull) * 85ull;
    if (need > cap)
        return -1;

    int ok = pk_mtl_buf_alloc(c, &g->b_dec_meta,    DEC_META_BYTES) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_ex,      (size_t)Ac * D * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_xb,      (size_t)Ac * H * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_xkv,     (size_t)Ac * 2u * Q * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_h,       (size_t)CO_DEC_MAX_BATCH * H * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_qkv,     (size_t)CO_DEC_MAX_BATCH * (Q + 2u * KV) * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_q,       (size_t)CO_DEC_MAX_BATCH * Q * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_o,       (size_t)CO_DEC_MAX_BATCH * Q * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_gu,      (size_t)CO_DEC_MAX_BATCH * 2u * P * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_act_bf,  act_el * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_act_bf2, act_el * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_logits,  (size_t)CO_DEC_MAX_BATCH * V * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_splitk,  4u * 1024u * 1024u) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_sk,      sk_bytes) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_sv,      sk_bytes) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_ck_q,    ckq_bytes) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_ck_s,    cks_bytes) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_cv_q,    ckq_bytes) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_cv_s,    cks_bytes) == 0;
    if (!ok) {
        free_dec_ws(g);
        return -1;
    }
    memset(g->b_dec_meta.ptr, 0, DEC_META_BYTES);
    g->dec_slots = sc;
    g->dec_max_A = Ac;
    return 0;
}

static void encode_dec_pass(pk_mtl_cohere *g, id<MTLComputeCommandEncoder> enc,
                            uint32_t n_run, int last_only) {
    pk_mtl_ctx         *c  = g->c;
    const mtl_co_model *cm = g->cm;
    const pk_coherew   *w  = cm->m->co;
    const uint32_t H = w->H, P = w->P, V = w->V, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t DL = w->dec_layers, MT = w->max_tokens, Ac = g->dec_max_A;
    const float eps = w->dec_rms_eps, scale = 1.0f / sqrtf((float)HD);

    id<MTLBuffer> b_meta = (__bridge id<MTLBuffer>)g->b_dec_meta.buf;
    id<MTLBuffer> b_f    = (__bridge id<MTLBuffer>)cm->f_buf.buf;

    /* 1. Embed InToks[0..n_run-1] -> b_dec_h */
    {
        co_dec_embed_args ea = {
            n_run, H,
            (uint32_t)(cm->dec_embed_w_byte & 0xffffffffull),
            (uint32_t)(cm->dec_embed_w_byte >> 32u),
            cm->dec_embed_ws_off, (uint32_t)cm->dec_embed_f32
        };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.co_dec_embed];
        [enc setBuffer:(__bridge id<MTLBuffer>)cm->w_buf.buf   offset:0               atIndex:0];
        [enc setBuffer:b_f                                     offset:0               atIndex:1];
        [enc setBuffer:b_meta                                  offset:DEC_META_IN_OFF atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_h.buf offset:0               atIndex:3];
        [enc setBytes:&ea length:sizeof ea atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(n_run, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    /* 2. All decoder layers */
    for (uint32_t l = 0; l < DL; l++) {
        const mtl_co_dec_layer *L = &cm->dec_layers[l];

        /* Self-attention */
        enc_rms(g, enc, &g->b_dec_h, 0u, &g->b_dec_h, &g->b_dec_act_bf, n_run, H, L->self_n, 1u, eps);
        co_dec_gemm(g, enc, &L->self_qkv, &g->b_dec_act_bf, &g->b_dec_qkv, &g->b_dec_act_bf2, n_run, CO_NO_BIAS, 0u);
        {
            co_dec_self_kv_args ka = { l, DL, QH, KH, HD, MT, L->self_qn, L->self_kn, eps };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.co_dec_self_kv];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_qkv.buf     offset:0                  atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_q.buf       offset:0                  atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_sk.buf      offset:0                  atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_sv.buf      offset:0                  atIndex:3];
            [enc setBuffer:b_f                                          offset:0                  atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)cm->b_dec_cos_tab.buf offset:0                 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)cm->b_dec_sin_tab.buf offset:0                 atIndex:6];
            [enc setBuffer:b_meta                                       offset:DEC_META_SLOTS_OFF atIndex:7];
            [enc setBuffer:b_meta                                       offset:DEC_META_POS_OFF   atIndex:8];
            [enc setBytes:&ka length:sizeof ka atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(QH + KH, n_run, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            co_dec_self_attn_args sa = { l, DL, QH, KH, MT, scale, 1u };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.co_dec_self_attn];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_q.buf      offset:0                  atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_sk.buf     offset:0                  atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_sv.buf     offset:0                  atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_o.buf      offset:0                  atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_act_bf.buf offset:0                  atIndex:4];
            [enc setBuffer:b_meta                                      offset:DEC_META_SLOTS_OFF atIndex:5];
            [enc setBuffer:b_meta                                      offset:DEC_META_POS_OFF   atIndex:6];
            [enc setBytes:&sa length:sizeof sa atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake(QH, n_run, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        co_dec_gemm(g, enc, &L->self_o, &g->b_dec_act_bf, &g->b_dec_h, &g->b_dec_act_bf2, n_run, CO_NO_BIAS, 2u);

        /* Cross-attention */
        enc_rms(g, enc, &g->b_dec_h, 0u, &g->b_dec_h, &g->b_dec_act_bf, n_run, H, L->cross_n, 1u, eps);
        co_dec_gemm(g, enc, &L->cross_q, &g->b_dec_act_bf, &g->b_dec_q, &g->b_dec_act_bf2, n_run, CO_NO_BIAS, 0u);
        {
            co_dec_cross_attn_args ca = { l, DL, QH, Ac, L->cross_qn, eps, scale, 1u };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.co_dec_cross_attn];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_q.buf      offset:0                  atIndex:0];
            [enc setBuffer:b_f                                         offset:0                  atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_ck_q.buf   offset:0                  atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_ck_s.buf   offset:0                  atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_cv_q.buf   offset:0                  atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_cv_s.buf   offset:0                  atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_o.buf      offset:0                  atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_act_bf.buf offset:0                  atIndex:7];
            [enc setBuffer:b_meta                                      offset:DEC_META_SLOTS_OFF atIndex:8];
            [enc setBuffer:b_meta                                      offset:DEC_META_SLOTA_OFF atIndex:9];
            [enc setBytes:&ca length:sizeof ca atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(QH, n_run, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        co_dec_gemm(g, enc, &L->cross_o, &g->b_dec_act_bf, &g->b_dec_h, &g->b_dec_act_bf2, n_run, CO_NO_BIAS, 2u);

        /* SwiGLU MLP (fused gate_up -> co_dec_swiglu -> down) */
        enc_rms(g, enc, &g->b_dec_h, 0u, &g->b_dec_h, &g->b_dec_act_bf, n_run, H, L->mlp_n, 1u, eps);
        co_dec_gemm(g, enc, &L->gate_up, &g->b_dec_act_bf, &g->b_dec_gu, &g->b_dec_act_bf2, n_run, CO_NO_BIAS, 0u);
        {
            co_dec_swiglu_args sw = { n_run, P, 1u };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.co_dec_swiglu];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_gu.buf      offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_o.buf       offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_act_bf2.buf offset:0 atIndex:2];
            [enc setBytes:&sw length:sizeof sw atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((n_run * P + 255u) / 256u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        co_dec_gemm(g, enc, &L->down, &g->b_dec_act_bf2, &g->b_dec_h, &g->b_dec_act_bf, n_run, CO_NO_BIAS, 2u);
    }

    /* 3. Final RMSNorm + 16384-way head + argmax */
    uint32_t head_T = last_only ? 1u : n_run;
    size_t h_off = last_only ? (size_t)(n_run - 1u) * H * sizeof(float) : 0u;
    enc_rms(g, enc, &g->b_dec_h, h_off, &g->b_dec_h, &g->b_dec_act_bf, head_T, H, cm->dec_norm_off, 1u, eps);
    co_gemm(g, enc, &cm->dec_head, &g->b_dec_act_bf, &g->b_dec_logits, &g->b_dec_act_bf2, head_T, CO_NO_BIAS, 0u);
    {
        co_dec_argmax_args am = { head_T, V };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.co_dec_argmax];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_logits.buf offset:0                atIndex:0];
        [enc setBuffer:b_meta                                      offset:DEC_META_OUT_OFF atIndex:1];
        [enc setBytes:&am length:sizeof am atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(head_T, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }
}

int pk_mtl_cohere_decode_admit(pk_mtl_cohere *g, uint32_t slot, const float *enc_x, uint32_t A,
                               const uint32_t *prompt, uint32_t P, uint32_t *first_tok_out) {
    if (!pk_mtl_cohere_has_decoder(g) || !enc_x || !prompt || !first_tok_out)
        return -1;
    if (slot >= g->dec_slots || A == 0 || A > g->dec_max_A || P == 0 || P > CO_DEC_MAX_BATCH)
        return -1;

    pk_mtl_ctx         *c  = g->c;
    const mtl_co_model *cm = g->cm;
    const pk_model     *m  = cm->m;
    const pk_coherew   *w  = m->co;
    const uint32_t D = m->d_model, QH = w->QH, DL = w->dec_layers;
    const float eps = w->dec_rms_eps;

    uint32_t *meta = (uint32_t *)g->b_dec_meta.ptr;
    meta[64u + slot] = A;
    for (uint32_t i = 0; i < P; i++) {
        meta[0u  + i] = slot;
        meta[16u + i] = prompt[i];
        meta[32u + i] = i;
    }
    memcpy(g->b_dec_ex.ptr, enc_x, (size_t)A * D * sizeof(float));

    void *cb = pk_mtl_cb_begin(c);
    if (!cb) return -1;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];

        /* Bridge: enc_x[A][D] -> b_dec_act_bf -> bridge -> b_dec_act_bf2[A][H] */
        pk_mtl_encode_cast_bf16(c, (__bridge void *)enc, &g->b_dec_ex, &g->b_dec_act_bf, A * D, 0u);
        co_gemm(g, enc, &cm->bridge, &g->b_dec_act_bf, &g->b_dec_xb, &g->b_dec_act_bf2, A, CO_NO_BIAS, 32u);

        /* Cross-KV projection + Q8 pack for all decoder layers */
        for (uint32_t l = 0; l < DL; l++) {
            const mtl_co_dec_layer *L = &cm->dec_layers[l];
            co_gemm(g, enc, &L->cross_kv, &g->b_dec_act_bf2, &g->b_dec_xkv, &g->b_dec_act_bf, A, CO_NO_BIAS, 0u);
            co_dec_cross_kv_args ka = { slot, l, DL, QH, g->dec_max_A, A, L->cross_kn, eps };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.co_dec_cross_kv];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_xkv.buf  offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)cm->f_buf.buf     offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_ck_q.buf offset:0 atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_ck_s.buf offset:0 atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_cv_q.buf offset:0 atIndex:4];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_cv_s.buf offset:0 atIndex:5];
            [enc setBytes:&ka length:sizeof ka atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(QH, A, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        }

        /* Prompt prefill (P tokens, last_only=1) */
        encode_dec_pass(g, enc, P, 1);
        [enc endEncoding];
    }

    if (pk_mtl_cb_commit_wait(c, cb) != 0)
        return -1;
    *first_tok_out = meta[48u];
    return 0;
}

int pk_mtl_cohere_decode_step(pk_mtl_cohere *g, uint32_t n_run, const uint32_t *slots,
                              const uint32_t *in_toks, const uint32_t *pos, uint32_t *out_toks) {
    if (!pk_mtl_cohere_has_decoder(g) || !slots || !in_toks || !pos || !out_toks)
        return -1;
    if (n_run == 0 || n_run > CO_DEC_MAX_BATCH || n_run > g->dec_slots)
        return -1;

    uint32_t *meta = (uint32_t *)g->b_dec_meta.ptr;
    for (uint32_t i = 0; i < n_run; i++) {
        if (slots[i] >= g->dec_slots) return -1;
        meta[0u  + i] = slots[i];
        meta[16u + i] = in_toks[i];
        meta[32u + i] = pos[i];
    }

    void *cb = pk_mtl_cb_begin(g->c);
    if (!cb) return -1;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        encode_dec_pass(g, enc, n_run, 0);
        [enc endEncoding];
    }

    if (pk_mtl_cb_commit_wait(g->c, cb) != 0)
        return -1;

    memcpy(out_toks, &meta[48u], (size_t)n_run * sizeof(uint32_t));
    return 0;
}
