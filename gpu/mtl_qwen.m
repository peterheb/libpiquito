/* Qwen3-ASR (0.6B & 1.7B) and Qwen3-ForcedAligner (0.6B) Metal 4 backend
 * (W8A16-BF16 mpp::tensor_ops::matmul2d on Apple10+ Neural Accelerators):
 *   - Audio encoder: batched 2D Conv stem (zero FP32 intermediates via bfloat
 *     im2col) + windowed bidirectional ViT FlashAttention (dk=64) + 2-layer
 *     GELU projector feeding prefill/aligner zero-copy on device.
 *   - Decoder & ForcedAligner: fused qkv and gate_up GEMMs (4 GEMMs/layer),
 *     exact CPU-precomputed pk_sincosf RoPE table, causal GQA FlashAttention
 *     for prefill/align, and Split-K GQA-grouped FlashDecoding over per-block
 *     qb=32 INT8 self-KV cache with half scales.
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

static pthread_mutex_t g_mtl_qw_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_mtl_qw_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_mtl_qw_mu); }

#define QW_DEC_MAX_BATCH 16u
#define QW_DEC_MAX_SPLITS 8u
#define QW_ENC_CG         8u

typedef struct {
    uint64_t w_byte_off;
    uint32_t ws_off;
    uint32_t R, K;
} mtl_mat;

typedef struct {
    uint32_t n1w, n1b, n2w, n2b;
    uint32_t qkv_b, ob, fc1b, fc2b;
    mtl_mat  qkv, o, fc1, fc2;
} mtl_qw_enc_layer;

typedef struct {
    uint32_t in_n, post_n, qn, kn;
    mtl_mat  q, k, v, qkv, o;
    mtl_mat  gate, up, gate_up, down;
} mtl_qw_dec_layer;

typedef struct mtl_qw_model {
    const pk_model      *m;
    pk_mtl_ctx          *c;
    int                  tier;
    int                  has_enc;
    int                  refs;
    int                  released;
    struct mtl_qw_model *next;

    pk_mtl_buf w_buf;
    pk_mtl_buf f_buf;

    int               embed_f32;
    uint64_t          embed_w_byte;
    uint32_t          embed_ws_off;
    uint32_t          norm_off;
    mtl_mat           lm;
    mtl_qw_dec_layer *layers;
    uint32_t          n_layers;

    uint32_t          enc_conv0_w, enc_conv0_b, enc_conv1_b, enc_conv2_b, enc_pos;
    uint32_t          enc_post_w, enc_post_b, enc_proj1_b, enc_proj2_b;
    mtl_mat           enc_conv1, enc_conv2, enc_out, enc_proj1, enc_proj2;
    mtl_qw_enc_layer *enc_layers;
    uint32_t          enc_n_layers;
} mtl_qw_model;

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

typedef struct { const pk_q8 *src; uint64_t byte_off; } mat_plan;

static int mat_q8_ok(const pk_mat *mat) {
    return mat && !mat->f && !mat->lo.q && mat->q.q && mat->q.s
        && mat->q.rows >= 16 && (mat->q.rows & 15u) == 0
        && mat->q.cols >= 32 && (mat->q.cols & 31u) == 0;
}

static int qwen_dec_supported(const pk_model *m) {
    if (!m || !m->qwen) return 0;
    const pk_qwenw *w = m->qwen;
    if (w->dec_layers == 0 || !w->dl || !w->rope || !w->norm) return 0;
    if (w->HD != 128u || w->QH == 0 || w->KH == 0 || w->QH != 2u * w->KH) return 0;
    if (w->H < 32 || w->H > 4096 || (w->H & 31u) != 0 || w->enc_out != w->H) return 0;
    if (w->P < 32 || (w->P & 31u) != 0) return 0;
    if (w->V < 16 || (w->V & 15u) != 0 || w->n_classes == 0) return 0;
    if (!mat_q8_ok(&w->lm) || w->lm.q.cols != w->H || w->lm.q.rows < w->n_classes) return 0;
    if (!w->embedf && (!w->embed.q || !w->embed.s || w->embed.rows != w->V || w->embed.cols != w->H))
        return 0;
    for (uint32_t l = 0; l < w->dec_layers; l++) {
        const pk_qw_dec *L = &w->dl[l];
        if (!L->in || !L->post || !L->qn || !L->kn) return 0;
        if (!mat_q8_ok(&L->q) || !mat_q8_ok(&L->k) || !mat_q8_ok(&L->v) || !mat_q8_ok(&L->o)
            || !mat_q8_ok(&L->gate) || !mat_q8_ok(&L->up) || !mat_q8_ok(&L->down))
            return 0;
    }
    return 1;
}

static int qwen_enc_supported(const pk_model *m) {
    if (!m || !m->qwen) return 0;
    const pk_qwenw *w = m->qwen;
    if (w->enc_layers == 0 || !w->el || w->chunk_mels != 100u || m->n_mels == 0) return 0;
    const uint32_t C = w->sub_channels, D = w->enc_d, F = w->enc_ff;
    const uint32_t F1 = (m->n_mels + 1u) / 2u, F2 = (F1 + 1u) / 2u, F3 = (F2 + 1u) / 2u;
    if (C < 32u || (C & 31u) != 0 || ((F3 * C) & 31u) != 0) return 0;
    if (D < 64u || D > 2048u || (D & 31u) != 0) return 0;
    if (w->enc_heads == 0 || D != w->enc_heads * 64u) return 0;
    if (F < 32u || (F & 31u) != 0 || w->window < 13u) return 0;
    if (!w->conv0_w || !w->conv0_b || !w->conv1_b || !w->conv2_b || !w->pos
        || !w->post_w || !w->post_b || !w->proj1_b || !w->proj2_b)
        return 0;
    if (!mat_q8_ok(&w->conv1) || w->conv1.q.rows != C || w->conv1.q.cols != 9u * C) return 0;
    if (!mat_q8_ok(&w->conv2) || w->conv2.q.rows != C || w->conv2.q.cols != 9u * C) return 0;
    if (!mat_q8_ok(&w->out)   || w->out.q.rows   != D || w->out.q.cols   != F3 * C) return 0;
    if (!mat_q8_ok(&w->proj1) || w->proj1.q.rows != D || w->proj1.q.cols != D) return 0;
    if (!mat_q8_ok(&w->proj2) || w->proj2.q.rows != w->enc_out || w->proj2.q.cols != D) return 0;
    for (uint32_t l = 0; l < w->enc_layers; l++) {
        const pk_qw_enc *L = &w->el[l];
        if (!L->n1w || !L->n1b || !L->n2w || !L->n2b
            || !L->qb || !L->kb || !L->vb || !L->ob || !L->fc1b || !L->fc2b)
            return 0;
        if (!mat_q8_ok(&L->q)   || L->q.q.rows   != D || L->q.q.cols   != D) return 0;
        if (!mat_q8_ok(&L->k)   || L->k.q.rows   != D || L->k.q.cols   != D) return 0;
        if (!mat_q8_ok(&L->v)   || L->v.q.rows   != D || L->v.q.cols   != D) return 0;
        if (!mat_q8_ok(&L->o)   || L->o.q.rows   != D || L->o.q.cols   != D) return 0;
        if (!mat_q8_ok(&L->fc1) || L->fc1.q.rows != F || L->fc1.q.cols != D) return 0;
        if (!mat_q8_ok(&L->fc2) || L->fc2.q.rows != D || L->fc2.q.cols != F) return 0;
    }
    return 1;
}

static uint64_t estimate_enc_weight_bytes(const pk_model *m) {
    const pk_qwenw *w = m->qwen;
    uint64_t n = (uint64_t)w->conv1.q.rows * w->conv1.q.cols
               + (uint64_t)w->conv2.q.rows * w->conv2.q.cols
               + (uint64_t)w->out.q.rows   * w->out.q.cols
               + (uint64_t)w->proj1.q.rows * w->proj1.q.cols
               + (uint64_t)w->proj2.q.rows * w->proj2.q.cols;
    for (uint32_t l = 0; l < w->enc_layers; l++) {
        const pk_qw_enc *L = &w->el[l];
        n += (uint64_t)L->q.q.rows * L->q.q.cols + (uint64_t)L->k.q.rows * L->k.q.cols
           + (uint64_t)L->v.q.rows * L->v.q.cols + (uint64_t)L->o.q.rows * L->o.q.cols
           + (uint64_t)L->fc1.q.rows * L->fc1.q.cols + (uint64_t)L->fc2.q.rows * L->fc2.q.cols;
    }
    return n;
}

static uint64_t estimate_weight_bytes(const pk_model *m) {
    const pk_qwenw *w = m->qwen;
    const int tied = !w->embedf && w->embed.q == w->lm.q.q && w->embed.s == w->lm.q.s;
    uint64_t n = (uint64_t)w->lm.q.rows * w->lm.q.cols;
    if (w->embedf) n += (uint64_t)w->V * w->H * sizeof(float);
    else if (!tied) n += (uint64_t)w->embed.rows * w->embed.cols;
    for (uint32_t l = 0; l < w->dec_layers; l++) {
        const pk_qw_dec *L = &w->dl[l];
        n += (uint64_t)L->q.q.rows * L->q.q.cols + (uint64_t)L->k.q.rows * L->k.q.cols
           + (uint64_t)L->v.q.rows * L->v.q.cols + (uint64_t)L->o.q.rows * L->o.q.cols
           + (uint64_t)L->gate.q.rows * L->gate.q.cols + (uint64_t)L->up.q.rows * L->up.q.cols
           + (uint64_t)L->down.q.rows * L->down.q.cols;
    }
    return n;
}

static void free_qw_model(mtl_qw_model *qm) {
    if (!qm) return;
    pk_mtl_buf_free(qm->c, &qm->w_buf);
    pk_mtl_buf_free(qm->c, &qm->f_buf);
    free(qm->layers);
    free(qm->enc_layers);
    free(qm);
}

static mtl_qw_model *upload_qw_model(pk_mtl_ctx *c, const pk_model *m, int tier, int want_enc) {
    const pk_qwenw *w = m->qwen;
    const uint32_t DL = w->dec_layers, H = w->H, HD = w->HD;
    const uint32_t EL = want_enc ? w->enc_layers : 0u;
    const int tied_embed = !w->embedf && w->embed.q == w->lm.q.q && w->embed.s == w->lm.q.s;
    const uint32_t n_mats = 1u + DL * 7u + (!w->embedf && !tied_embed ? 1u : 0u)
                          + (want_enc ? (5u + EL * 6u) : 0u);

    mtl_qw_model *qm   = calloc(1, sizeof *qm);
    mat_plan     *plan = calloc(n_mats, sizeof *plan);
    if (!qm || !plan) { free(qm); free(plan); return NULL; }

    qm->m = m; qm->c = c; qm->tier = tier; qm->has_enc = want_enc; qm->n_layers = DL;
    qm->layers = calloc(DL, sizeof *qm->layers);
    if (want_enc) {
        qm->enc_n_layers = EL;
        qm->enc_layers = calloc(EL, sizeof *qm->enc_layers);
    }
    if (!qm->layers || (want_enc && !qm->enc_layers)) { free_qw_model(qm); free(plan); return NULL; }

    fvec fv = {0};
    int ok = 1;
    ok &= fvec_push(&fv, w->norm, H, &qm->norm_off) == 0;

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

    ADD_MAT(w->lm, qm->lm);
    if (w->embedf) {
        qm->embed_f32    = 1;
        qm->embed_w_byte = 0;
        ok &= fvec_push(&fv, w->embedf, w->V * H, &qm->embed_ws_off) == 0;
    } else if (tied_embed) {
        qm->embed_f32    = 0;
        qm->embed_w_byte = qm->lm.w_byte_off;
        qm->embed_ws_off = qm->lm.ws_off;
    } else {
        mtl_mat em = {0};
        ADD_Q8(&w->embed, em);
        qm->embed_f32    = 0;
        qm->embed_w_byte = em.w_byte_off;
        qm->embed_ws_off = em.ws_off;
    }

    for (uint32_t l = 0; l < DL && ok; l++) {
        const pk_qw_dec  *sl = &w->dl[l];
        mtl_qw_dec_layer *dl = &qm->layers[l];
        ok &= fvec_push(&fv, sl->in,   H,  &dl->in_n)   == 0;
        ok &= fvec_push(&fv, sl->post, H,  &dl->post_n) == 0;
        ok &= fvec_push(&fv, sl->qn,   HD, &dl->qn)     == 0;
        ok &= fvec_push(&fv, sl->kn,   HD, &dl->kn)     == 0;

        /* Contiguous Q+K+V (HD=128, H%32==0 => R*K % 4096 == 0) */
        ADD_MAT(sl->q, dl->q);
        ADD_MAT(sl->k, dl->k);
        ADD_MAT(sl->v, dl->v);
        dl->qkv.w_byte_off = dl->q.w_byte_off;
        dl->qkv.ws_off     = dl->q.ws_off;
        dl->qkv.R          = dl->q.R + dl->k.R + dl->v.R;
        dl->qkv.K          = dl->q.K;
        ADD_MAT(sl->o, dl->o);

        /* Contiguous Gate+Up (P%32==0, H%32==0 => P*H % 1024 == 0) */
        ADD_MAT(sl->gate, dl->gate);
        ADD_MAT(sl->up,   dl->up);
        dl->gate_up.w_byte_off = dl->gate.w_byte_off;
        dl->gate_up.ws_off     = dl->gate.ws_off;
        dl->gate_up.R          = dl->gate.R + dl->up.R;
        dl->gate_up.K          = dl->gate.K;
        ADD_MAT(sl->down, dl->down);
    }

    if (want_enc && ok) {
        const uint32_t Csub = w->sub_channels, D = w->enc_d, FF = w->enc_ff;
        ok &= fvec_push(&fv, w->conv0_w, Csub * 9u,  &qm->enc_conv0_w) == 0;
        ok &= fvec_push(&fv, w->conv0_b, Csub,       &qm->enc_conv0_b) == 0;
        ok &= fvec_push(&fv, w->conv1_b, Csub,       &qm->enc_conv1_b) == 0;
        ok &= fvec_push(&fv, w->conv2_b, Csub,       &qm->enc_conv2_b) == 0;
        ok &= fvec_push(&fv, w->pos,     13u * D,    &qm->enc_pos)     == 0;
        ok &= fvec_push(&fv, w->post_w,  D,          &qm->enc_post_w)  == 0;
        ok &= fvec_push(&fv, w->post_b,  D,          &qm->enc_post_b)  == 0;
        ok &= fvec_push(&fv, w->proj1_b, D,          &qm->enc_proj1_b) == 0;
        ok &= fvec_push(&fv, w->proj2_b, w->enc_out, &qm->enc_proj2_b) == 0;

        ADD_MAT(w->conv1, qm->enc_conv1);
        ADD_MAT(w->conv2, qm->enc_conv2);
        ADD_MAT(w->out,   qm->enc_out);
        ADD_MAT(w->proj1, qm->enc_proj1);
        ADD_MAT(w->proj2, qm->enc_proj2);

        for (uint32_t l = 0; l < EL && ok; l++) {
            const pk_qw_enc  *sl = &w->el[l];
            mtl_qw_enc_layer *el = &qm->enc_layers[l];
            uint32_t dummy = 0u;
            ok &= fvec_push(&fv, sl->n1w,  D,  &el->n1w)   == 0;
            ok &= fvec_push(&fv, sl->n1b,  D,  &el->n1b)   == 0;
            ok &= fvec_push(&fv, sl->n2w,  D,  &el->n2w)   == 0;
            ok &= fvec_push(&fv, sl->n2b,  D,  &el->n2b)   == 0;
            ok &= fvec_push(&fv, sl->qb,   D,  &el->qkv_b) == 0;
            ok &= fvec_push(&fv, sl->kb,   D,  &dummy)     == 0;
            ok &= fvec_push(&fv, sl->vb,   D,  &dummy)     == 0;
            ok &= fvec_push(&fv, sl->ob,   D,  &el->ob)    == 0;
            ok &= fvec_push(&fv, sl->fc1b, FF, &el->fc1b)  == 0;
            ok &= fvec_push(&fv, sl->fc2b, D,  &el->fc2b)  == 0;

            const uint64_t qkv_off = w_total;
            uint32_t qkv_ws = 0u;
            ok &= fvec_push(&fv, sl->q.q.s, D, &qkv_ws) == 0;
            ok &= fvec_push(&fv, sl->k.q.s, D, &dummy)  == 0;
            ok &= fvec_push(&fv, sl->v.q.s, D, &dummy)  == 0;
            plan[mi++] = (mat_plan){ &sl->q.q, w_total }; w_total += (uint64_t)sl->q.q.rows * sl->q.q.cols;
            plan[mi++] = (mat_plan){ &sl->k.q, w_total }; w_total += (uint64_t)sl->k.q.rows * sl->k.q.cols;
            plan[mi++] = (mat_plan){ &sl->v.q, w_total }; w_total += (uint64_t)sl->v.q.rows * sl->v.q.cols;
            w_total = (w_total + 255ull) & ~255ull;
            el->qkv = (mtl_mat){ qkv_off, qkv_ws, 3u * D, D };

            ADD_MAT(sl->o,   el->o);
            ADD_MAT(sl->fc1, el->fc1);
            ADD_MAT(sl->fc2, el->fc2);
        }
    }
#undef ADD_MAT
#undef ADD_Q8

    if (!ok || pk_mtl_buf_alloc(c, &qm->f_buf, (size_t)fv.len * sizeof(float)) != 0
        || pk_mtl_buf_alloc(c, &qm->w_buf, (size_t)w_total) != 0) {
        free(fv.data); free(plan); free_qw_model(qm);
        return NULL;
    }
    memcpy(qm->f_buf.ptr, fv.data, (size_t)fv.len * sizeof(float));
    free(fv.data);

    int8_t *wdst = (int8_t *)qm->w_buf.ptr;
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
    return qm;
}

static mtl_qw_model *g_qw_cache = NULL;

static mtl_qw_model *get_qw_model(pk_mtl_ctx *c, const pk_model *m, int tier, int want_enc) {
    cache_lock();
    for (mtl_qw_model *p = g_qw_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && p->has_enc >= want_enc && !p->released) {
            p->refs++; cache_unlock(); return p;
        }
    }
    cache_unlock();

    mtl_qw_model *qm = upload_qw_model(c, m, tier, want_enc);
    if (!qm) return NULL;

    cache_lock();
    for (mtl_qw_model *p = g_qw_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && p->has_enc >= want_enc && !p->released) {
            p->refs++; cache_unlock(); free_qw_model(qm); return p;
        }
    }
    qm->refs = 1; qm->next = g_qw_cache; g_qw_cache = qm;
    cache_unlock();
    return qm;
}

static void put_qw_model(mtl_qw_model *qm) {
    if (!qm) return;
    int do_free = 0;
    cache_lock();
    /* nothing finds a lost context's copy again: a reopened GPU uploads its own */
    if (--qm->refs == 0 && (qm->released || atomic_load(&qm->c->lost))) {
        mtl_qw_model **pp = &g_qw_cache;
        while (*pp && *pp != qm) pp = &(*pp)->next;
        if (*pp == qm) *pp = qm->next;
        do_free = 1;
    }
    cache_unlock();
    if (do_free) free_qw_model(qm);
}

void pk_mtl_qwen_release(const pk_model *m) {
    mtl_qw_model *dead = NULL;
    cache_lock();
    mtl_qw_model **pp = &g_qw_cache;
    while (*pp) {
        mtl_qw_model *p = *pp;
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
        mtl_qw_model *nx = dead->next;
        free_qw_model(dead);
        dead = nx;
    }
}

/* ------------------------------------------- per-transcriber workspace --- */

#define QW_META_SLOTS_OFF (0u  * sizeof(uint32_t))
#define QW_META_IN_OFF    (16u * sizeof(uint32_t))
#define QW_META_POS_OFF   (32u * sizeof(uint32_t))
#define QW_META_OUT_OFF   (48u * sizeof(uint32_t))
#define QW_META_BYTES     (64u * sizeof(uint32_t))

struct pk_mtl_qwen {
    pk_mtl_ctx   *c;
    mtl_qw_model *qm;
    pk_gpu_info   info;

    /* Exact CPU-computed RoPE table [rope_max][HD/2] */
    uint32_t   rope_max;
    pk_mtl_buf b_rope_cos, b_rope_sin;

    /* Audio encoder workspace */
    uint32_t   enc_max_C, enc_max_A;
    pk_mtl_buf b_enc_mel;
    pk_mtl_buf b_enc_s1_bf, b_enc_s2_bf, b_enc_s3_bf, b_enc_s3_all_bf;
    pk_mtl_buf b_enc_act_bf, b_enc_act_bf2;
    pk_mtl_buf b_enc_ex, b_enc_qkv, b_enc_o;

    /* Prefill / ForcedAligner workspace */
    uint32_t   pf_max_P, pf_max_A, pf_max_ts;
    pk_mtl_buf b_pf_prompt, b_pf_aidx, b_pf_audio;
    pk_mtl_buf b_pf_h, b_pf_qkv, b_pf_gu, b_pf_o;
    pk_mtl_buf b_pf_act_bf, b_pf_act_bf2;
    pk_mtl_buf b_pf_ts_idx, b_pf_gather, b_pf_logits, b_pf_pred;

    /* Persistent decode KV cache */
    uint32_t   dec_slots, dec_max_tokens;
    pk_mtl_buf b_dec_meta;
    pk_mtl_buf b_dec_h, b_dec_qkv, b_dec_q, b_dec_o, b_dec_gu;
    pk_mtl_buf b_dec_act_bf, b_dec_act_bf2, b_dec_logits, b_dec_splitk;
    pk_mtl_buf b_dec_sk, b_dec_sks, b_dec_sv, b_dec_svs, b_dec_part;
};

static int ensure_rope_tab(pk_mtl_qwen *g, uint32_t max_pos) {
    if (max_pos <= g->rope_max) return 0;
    uint32_t cap = max_pos < 256u ? 256u : ((max_pos + 255u) & ~255u);
    pk_mtl_buf_free(g->c, &g->b_rope_cos);
    pk_mtl_buf_free(g->c, &g->b_rope_sin);
    g->rope_max = 0;

    const pk_qwenw *w = g->qm->m->qwen;
    const uint32_t h2 = w->HD / 2u;
    size_t sz = (size_t)cap * h2 * sizeof(float);
    if (pk_mtl_buf_alloc(g->c, &g->b_rope_cos, sz) != 0
        || pk_mtl_buf_alloc(g->c, &g->b_rope_sin, sz) != 0) {
        pk_mtl_buf_free(g->c, &g->b_rope_cos);
        pk_mtl_buf_free(g->c, &g->b_rope_sin);
        return -1;
    }
    float *ct = (float *)g->b_rope_cos.ptr, *st = (float *)g->b_rope_sin.ptr;
    for (uint32_t pos = 0; pos < cap; pos++)
        for (uint32_t d = 0; d < h2; d++)
            pk_sincosf((float)pos * w->rope[d], &st[(size_t)pos * h2 + d], &ct[(size_t)pos * h2 + d]);
    g->rope_max = cap;
    return 0;
}

static void free_dec_ws(pk_mtl_qwen *g) {
    pk_mtl_ctx *c = g->c;
    pk_mtl_buf_free(c, &g->b_dec_meta);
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
    pk_mtl_buf_free(c, &g->b_dec_sks);
    pk_mtl_buf_free(c, &g->b_dec_sv);
    pk_mtl_buf_free(c, &g->b_dec_svs);
    pk_mtl_buf_free(c, &g->b_dec_part);
    g->dec_slots = g->dec_max_tokens = 0;
}

static void free_enc_ws(pk_mtl_qwen *g) {
    pk_mtl_ctx *c = g->c;
    pk_mtl_buf_free(c, &g->b_enc_mel);
    pk_mtl_buf_free(c, &g->b_enc_s1_bf);
    pk_mtl_buf_free(c, &g->b_enc_s2_bf);
    pk_mtl_buf_free(c, &g->b_enc_s3_bf);
    pk_mtl_buf_free(c, &g->b_enc_s3_all_bf);
    pk_mtl_buf_free(c, &g->b_enc_act_bf);
    pk_mtl_buf_free(c, &g->b_enc_act_bf2);
    pk_mtl_buf_free(c, &g->b_enc_ex);
    pk_mtl_buf_free(c, &g->b_enc_qkv);
    pk_mtl_buf_free(c, &g->b_enc_o);
    g->enc_max_C = g->enc_max_A = 0;
}

static int ensure_enc_ws(pk_mtl_qwen *g, uint32_t C, uint32_t A) {
    uint32_t Cc = C < 8u ? 8u : ((C + 7u) & ~7u);
    uint32_t Ac = A < 32u ? 32u : ((A + 31u) & ~31u);
    if (Cc <= g->enc_max_C && Ac <= g->enc_max_A) return 0;
    if (Cc < g->enc_max_C) Cc = g->enc_max_C;
    if (Ac < g->enc_max_A) Ac = g->enc_max_A;
    free_enc_ws(g);

    pk_mtl_ctx     *c = g->c;
    const pk_model *m = g->qm->m;
    const pk_qwenw *w = m->qwen;
    const uint32_t Csub = w->sub_channels, M = m->n_mels, P = w->chunk_mels;
    const uint32_t D = w->enc_d, FF = w->enc_ff;
    const uint32_t F1 = (M + 1u) / 2u, F2 = (F1 + 1u) / 2u, F3 = (F2 + 1u) / 2u;
    const uint32_t T1 = (P + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    const uint32_t out_n = F3 * Csub, cg = QW_ENC_CG;
    const size_t qkv_w = 3u * D > FF ? 3u * D : FF;
    size_t act_el = (size_t)cg * T2 * F2 * 9u * Csub;
    if ((size_t)Ac * (D > FF ? D : FF) > act_el) act_el = (size_t)Ac * (D > FF ? D : FF);

    int ok = pk_mtl_buf_alloc(c, &g->b_enc_mel,       (size_t)Cc * P * M * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_enc_s1_bf,     (size_t)cg * T1 * F1 * Csub * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_enc_s2_bf,     (size_t)cg * T2 * F2 * Csub * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_enc_s3_bf,     (size_t)cg * T3 * F3 * Csub * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_enc_s3_all_bf, (size_t)Ac * out_n * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_enc_act_bf,    act_el * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_enc_act_bf2,   act_el * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_enc_ex,        (size_t)Ac * D * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_enc_qkv,       (size_t)Ac * qkv_w * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_enc_o,         (size_t)Ac * D * sizeof(float)) == 0;
    if (!ok) { free_enc_ws(g); return -1; }
    g->enc_max_C = Cc; g->enc_max_A = Ac;
    return 0;
}

static void free_pf_ws(pk_mtl_qwen *g) {
    pk_mtl_ctx *c = g->c;
    pk_mtl_buf_free(c, &g->b_pf_prompt);
    pk_mtl_buf_free(c, &g->b_pf_aidx);
    pk_mtl_buf_free(c, &g->b_pf_audio);
    pk_mtl_buf_free(c, &g->b_pf_h);
    pk_mtl_buf_free(c, &g->b_pf_qkv);
    pk_mtl_buf_free(c, &g->b_pf_gu);
    pk_mtl_buf_free(c, &g->b_pf_o);
    pk_mtl_buf_free(c, &g->b_pf_act_bf);
    pk_mtl_buf_free(c, &g->b_pf_act_bf2);
    pk_mtl_buf_free(c, &g->b_pf_ts_idx);
    pk_mtl_buf_free(c, &g->b_pf_gather);
    pk_mtl_buf_free(c, &g->b_pf_logits);
    pk_mtl_buf_free(c, &g->b_pf_pred);
    g->pf_max_P = g->pf_max_A = g->pf_max_ts = 0;
}

static int ensure_pf_ws(pk_mtl_qwen *g, uint32_t P, uint32_t A, uint32_t n_ts) {
    uint32_t Pc = P < 64u ? 64u : ((P + 63u) & ~63u);
    uint32_t Ac = A < 16u ? 16u : ((A + 31u) & ~31u);
    uint32_t tc = n_ts < 1u ? 1u : ((n_ts + 31u) & ~31u);
    if (Pc <= g->pf_max_P && Ac <= g->pf_max_A && tc <= g->pf_max_ts) return 0;
    if (Pc < g->pf_max_P)  Pc = g->pf_max_P;
    if (Ac < g->pf_max_A)  Ac = g->pf_max_A;
    if (tc < g->pf_max_ts) tc = g->pf_max_ts;
    free_pf_ws(g);

    pk_mtl_ctx     *c = g->c;
    const pk_qwenw *w = g->qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t Q = QH * HD, KV = KH * HD, lmR = g->qm->lm.R;
    size_t max_w = H;
    if (Q > max_w)   max_w = Q;
    if (Pff > max_w) max_w = Pff;
    size_t act_el = (size_t)Pc * max_w;
    if ((size_t)tc * H > act_el) act_el = (size_t)tc * H;

    int ok = pk_mtl_buf_alloc(c, &g->b_pf_prompt,  (size_t)Pc * sizeof(uint32_t)) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_aidx,    (size_t)Pc * sizeof(uint32_t)) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_audio,   (size_t)Ac * H * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_h,       (size_t)Pc * H * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_qkv,     (size_t)Pc * (Q + 2u * KV) * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_gu,      (size_t)Pc * 2u * Pff * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_o,       (size_t)Pc * Q * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_act_bf,  act_el * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_act_bf2, act_el * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_ts_idx,  (size_t)tc * sizeof(uint32_t)) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_gather,  (size_t)tc * H * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_logits,  (size_t)tc * lmR * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_pf_pred,    (size_t)tc * sizeof(uint32_t)) == 0;
    if (!ok) { free_pf_ws(g); return -1; }
    g->pf_max_P = Pc; g->pf_max_A = Ac; g->pf_max_ts = tc;
    return 0;
}

/* ------------------------------------------- kernel arg structs --- */

typedef struct { uint32_t T, D, w_off, b_off, mode; float eps; } ln_args;
typedef struct { uint32_t T, P, mode; } co_dec_swiglu_args;
typedef struct { uint32_t n_run, H, emb_w_off, emb_w_off_hi, emb_ws_off, is_f32; } co_dec_embed_args;

typedef struct { uint32_t B, Ti, Fi, C, w_off, b_off; } qw_conv0_args;
typedef struct { uint32_t B, Ti, Fi, C; } qw_im2col_args;
typedef struct { uint32_t A, D, T3, pos_off; } qw_add_pos_args;
typedef struct { uint32_t A, D, S_in, W; float scale; uint32_t out_bf; } qw_enc_attn_args;

typedef struct { uint32_t P, H, emb_w_off, emb_w_off_hi, emb_ws_off, is_f32; } qw_embed_prompt_args;
typedef struct { uint32_t P, slot, layer, dec_layers, QH, KH, max_tokens, pos0, qn_off, kn_off, store_kv; float eps; } qw_pf_kv_args;
typedef struct { uint32_t T, QH, KH; float scale; uint32_t out_bf; } qw_pf_attn_args;
typedef struct { uint32_t layer, dec_layers, QH, KH, max_tokens, qn_off, kn_off; float eps; } qw_dec_kv_args;
typedef struct { uint32_t layer, dec_layers, QH, KH, max_tokens, n_splits; float scale; uint32_t out_bf; } qw_dec_attn_args;
typedef struct { uint32_t QH, n_splits, out_bf; } qw_dec_reduce_args;
typedef struct { uint32_t N, H; } qw_gather_args;
typedef struct { uint32_t n_run, lstride, n_classes; } qw_argmax_args;

static void qw_ln(pk_mtl_qwen *g, id<MTLComputeCommandEncoder> enc,
                  const pk_mtl_buf *X, size_t x_byte_off, const pk_mtl_buf *OutBF,
                  uint32_t T, uint32_t D, uint32_t w_off, uint32_t b_off, uint32_t mode, float eps) {
    ln_args a = { T, D, w_off, b_off, mode, eps };
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.layernorm];
    [enc setBuffer:(__bridge id<MTLBuffer>)X->buf           offset:(NSUInteger)x_byte_off atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)g->qm->f_buf.buf offset:0                      atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)X->buf           offset:(NSUInteger)x_byte_off atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutBF->buf       offset:0                      atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void qw_gemm(pk_mtl_qwen *g, id<MTLComputeCommandEncoder> enc, const mtl_mat *mat,
                    const pk_mtl_buf *A_bf, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                    uint32_t T, uint32_t bias_off, uint32_t flags) {
    pk_mtl_encode_gemm(g->c, (__bridge void *)enc,
                       &g->qm->w_buf, &g->qm->f_buf, A_bf, OutF, OutBF,
                       mat->R, mat->K, T, mat->R, mat->w_byte_off, mat->ws_off, bias_off, flags);
}

static void qw_dec_gemm(pk_mtl_qwen *g, id<MTLComputeCommandEncoder> enc, const mtl_mat *mat,
                        const pk_mtl_buf *A_bf, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                        uint32_t T, uint32_t bias_off, uint32_t flags) {
    pk_mtl_encode_gemm_splitk(g->c, (__bridge void *)enc,
                              &g->qm->w_buf, &g->qm->f_buf, A_bf, OutF, OutBF, &g->b_dec_splitk,
                              mat->R, mat->K, T, mat->R, mat->w_byte_off, mat->ws_off, bias_off, flags);
}

/* ----------------------------------------------------------- public API --- */

pk_mtl_qwen *pk_mtl_qwen_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!qwen_dec_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Qwen geometry not supported on Metal");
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

    int want_enc = qwen_enc_supported(m) && c->pso.qw_conv0_gelu && c->pso.qw_im2col_copy
                && c->pso.qw_enc_add_pos && c->pso.qw_enc_attn;
    uint64_t dec_bytes = estimate_weight_bytes(m);
    uint64_t enc_bytes = want_enc ? (estimate_enc_weight_bytes(m) + 128ull * 1024ull * 1024ull) : 0ull;
    uint64_t need = dec_bytes + enc_bytes + 256ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_mtl_avail_bytes(c) / 100ull) * 85ull;
    if (want_enc && need > cap) {
        want_enc = 0;
        need = dec_bytes + 256ull * 1024ull * 1024ull;
    }
    if (need > cap) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "insufficient GPU memory");
        }
        return NULL;
    }

    mtl_qw_model *qm = get_qw_model(c, m, c->tier, want_enc);
    if (!qm) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Metal weight unpack failed");
        }
        return NULL;
    }

    pk_mtl_qwen *g = calloc(1, sizeof *g);
    if (!g) { put_qw_model(qm); return NULL; }
    g->c = c; g->qm = qm; g->info = gi;
    if (info_out) *info_out = g->info;
    return g;
}

void pk_mtl_qwen_free(pk_mtl_qwen *g) {
    if (!g) return;
    free_dec_ws(g);
    free_enc_ws(g);
    free_pf_ws(g);
    pk_mtl_buf_free(g->c, &g->b_rope_cos);
    pk_mtl_buf_free(g->c, &g->b_rope_sin);
    put_qw_model(g->qm);
    free(g);
}

int pk_mtl_qwen_info(const pk_mtl_qwen *g, pk_gpu_info *out) {
    return g && pk_mtl_context_info(g->c, &g->info, out);
}

int pk_mtl_qwen_has_encoder(const pk_mtl_qwen *g) {
    return g && g->qm && g->qm->has_enc && !atomic_load(&g->c->lost);
}

int pk_mtl_qwen_decode_setup(pk_mtl_qwen *g, uint32_t n_slots, uint32_t max_tokens) {
    if (!g || atomic_load(&g->c->lost) || n_slots == 0 || n_slots > QW_DEC_MAX_BATCH || max_tokens == 0)
        return -1;
    uint32_t mt = (max_tokens + 31u) & ~31u;
    if (mt < 64u) mt = 64u;
    if (ensure_rope_tab(g, mt) != 0) return -1;
    if (n_slots <= g->dec_slots && mt <= g->dec_max_tokens) return 0;

    uint32_t sc = n_slots > g->dec_slots ? n_slots : g->dec_slots;
    if (mt < g->dec_max_tokens) mt = g->dec_max_tokens;
    free_dec_ws(g);

    pk_mtl_ctx     *c = g->c;
    const pk_qwenw *w = g->qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t Q = QH * HD, KV = KH * HD, DL = w->dec_layers, lmR = g->qm->lm.R;

    size_t sk_q_bytes = (size_t)sc * DL * KH * mt * HD;
    size_t sk_s_bytes = (size_t)sc * DL * KH * mt * 4u * sizeof(uint16_t);
    size_t part_bytes = (size_t)QW_DEC_MAX_BATCH * QH * QW_DEC_MAX_SPLITS * 130u * sizeof(float);
    size_t max_w = H;
    if (Q > max_w)   max_w = Q;
    if (Pff > max_w) max_w = Pff;
    size_t act_el = (size_t)QW_DEC_MAX_BATCH * max_w;

    uint64_t need = 2ull * (sk_q_bytes + sk_s_bytes) + part_bytes
                  + (size_t)QW_DEC_MAX_BATCH * (H + 2u * Q + 2u * KV + 2u * Pff + lmR) * sizeof(float)
                  + 4ull * act_el + 64ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_mtl_avail_bytes(c) / 100ull) * 85ull;
    if (need > cap) return -1;

    int ok = pk_mtl_buf_alloc(c, &g->b_dec_meta,    QW_META_BYTES) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_h,       (size_t)QW_DEC_MAX_BATCH * H * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_qkv,     (size_t)QW_DEC_MAX_BATCH * (Q + 2u * KV) * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_q,       (size_t)QW_DEC_MAX_BATCH * Q * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_o,       (size_t)QW_DEC_MAX_BATCH * Q * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_gu,      (size_t)QW_DEC_MAX_BATCH * 2u * Pff * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_act_bf,  act_el * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_act_bf2, act_el * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_logits,  (size_t)QW_DEC_MAX_BATCH * lmR * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_splitk,  4u * 1024u * 1024u) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_sk,      sk_q_bytes) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_sks,     sk_s_bytes) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_sv,      sk_q_bytes) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_svs,     sk_s_bytes) == 0
          && pk_mtl_buf_alloc(c, &g->b_dec_part,    part_bytes) == 0;
    if (!ok) { free_dec_ws(g); return -1; }
    memset(g->b_dec_meta.ptr, 0, QW_META_BYTES);
    g->dec_slots = sc; g->dec_max_tokens = mt;
    return 0;
}

static inline uint32_t enc_audio_tokens(uint32_t T) {
    uint32_t r = (T % 100u + 1u) / 2u;
    r = (r + 1u) / 2u;
    r = (r + 1u) / 2u;
    return r + (T / 100u) * 13u;
}

/* ------------------------------------------- audio encoder pass --- */

static void encode_audio_on_cb(pk_mtl_qwen *g, id<MTLCommandBuffer> mcb,
                               const float *mel, uint32_t T, uint32_t C,
                               const pk_mtl_buf *dst_audio) {
    pk_mtl_ctx         *c  = g->c;
    const mtl_qw_model *qm = g->qm;
    const pk_model     *m  = qm->m;
    const pk_qwenw     *w  = m->qwen;
    const uint32_t Csub = w->sub_channels, M = m->n_mels, P = w->chunk_mels;
    const uint32_t D = w->enc_d, H = w->enc_heads, W = w->window;
    const uint32_t F1 = (M + 1u) / 2u, F2 = (F1 + 1u) / 2u, F3 = (F2 + 1u) / 2u;
    const uint32_t T1 = (P + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    const uint32_t out_n = F3 * Csub;
    const uint32_t A = enc_audio_tokens(T);
    const float eps = w->ln_eps, scale = 1.0f / sqrtf(64.0f);

    memcpy(g->b_enc_mel.ptr, mel, (size_t)C * P * M * sizeof(float));
    if (A == 0) return;

    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];

    uint32_t at = 0u;
    for (uint32_t c0 = 0u; c0 < C; c0 += QW_ENC_CG) {
        uint32_t cg = (C - c0 < QW_ENC_CG) ? (C - c0) : QW_ENC_CG;
        uint32_t n_frames = (c0 + cg < C) ? (cg * T3) : (A - at);

        /* conv0 + GELU -> b_enc_s1_bf */
        {
            qw_conv0_args ca = { cg, P, M, Csub, qm->enc_conv0_w, qm->enc_conv0_b };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_conv0_gelu];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_enc_mel.buf
                    offset:(NSUInteger)((size_t)c0 * P * M * sizeof(float)) atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)qm->f_buf.buf        offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_enc_s1_bf.buf   offset:0 atIndex:2];
            [enc setBytes:&ca length:sizeof ca atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((Csub + 63u) / 64u, F1, cg * ((T1 + 3u) / 4u))
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        }
        /* im2col(s1_bf -> act_bf) -> conv1(+bias +GELU -> s2_bf) */
        {
            qw_im2col_args ia = { cg, T1, F1, Csub };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_im2col_copy];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_enc_s1_bf.buf  offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_enc_act_bf.buf offset:0 atIndex:1];
            [enc setBytes:&ia length:sizeof ia atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(9u * ((Csub + 63u) / 64u), F2, cg * T2)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        }
        qw_gemm(g, enc, &qm->enc_conv1, &g->b_enc_act_bf, &g->b_enc_ex, &g->b_enc_s2_bf,
                cg * T2 * F2, qm->enc_conv1_b, 1u | 16u | 32u);

        /* im2col(s2_bf -> act_bf) -> conv2(+bias +GELU -> s3_bf) */
        {
            qw_im2col_args ia = { cg, T2, F2, Csub };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_im2col_copy];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_enc_s2_bf.buf  offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_enc_act_bf.buf offset:0 atIndex:1];
            [enc setBytes:&ia length:sizeof ia atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(9u * ((Csub + 63u) / 64u), F3, cg * T3)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        }
        qw_gemm(g, enc, &qm->enc_conv2, &g->b_enc_act_bf, &g->b_enc_ex, &g->b_enc_s3_bf,
                cg * T3 * F3, qm->enc_conv2_b, 1u | 16u | 32u);

        if (n_frames > 0u) {
            [enc endEncoding];
            id<MTLBlitCommandEncoder> blit = [mcb blitCommandEncoder];
            [blit copyFromBuffer:(__bridge id<MTLBuffer>)g->b_enc_s3_bf.buf sourceOffset:0
                        toBuffer:(__bridge id<MTLBuffer>)g->b_enc_s3_all_bf.buf
               destinationOffset:(NSUInteger)((size_t)at * out_n * 2u)
                            size:(size_t)n_frames * out_n * 2u];
            [blit endEncoding];
            enc = [mcb computeCommandEncoder];
        }
        at += n_frames;
    }

    /* out linear projection + chunk-periodic sinusoidal pos add */
    qw_gemm(g, enc, &qm->enc_out, &g->b_enc_s3_all_bf, &g->b_enc_ex, &g->b_enc_act_bf2, A, 0u, 0u);
    {
        qw_add_pos_args pa = { A, D, T3, qm->enc_pos };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_enc_add_pos];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_enc_ex.buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)qm->f_buf.buf   offset:0 atIndex:1];
        [enc setBytes:&pa length:sizeof pa atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(A, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    /* ViT layers */
    const int use_nax_enc = c->has_apple10 && c->pso.qw_enc_attn_nax_dk64 != NULL;
    for (uint32_t l = 0; l < qm->enc_n_layers; l++) {
        const mtl_qw_enc_layer *L = &qm->enc_layers[l];
        qw_ln(g, enc, &g->b_enc_ex, 0u, &g->b_enc_act_bf, A, D, L->n1w, L->n1b, 1u, eps);
        if (use_nax_enc) {
            qw_gemm(g, enc, &L->qkv, &g->b_enc_act_bf, &g->b_enc_o, &g->b_enc_qkv, A, L->qkv_b, 1u | 32u);
            id<MTLBuffer> bq = (__bridge id<MTLBuffer>)g->b_enc_qkv.buf;
            qw_enc_attn_args aa = { A, D, 3u * D, W, scale, 1u };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_enc_attn_nax_dk64];
            [enc setBuffer:bq                                         offset:0                         atIndex:0];
            [enc setBuffer:bq                                         offset:(NSUInteger)D * 2u        atIndex:1];
            [enc setBuffer:bq                                         offset:(NSUInteger)(2u * D) * 2u atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_enc_act_bf.buf offset:0                        atIndex:3];
            [enc setBytes:&aa length:sizeof aa atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(H, (W + 31u) / 32u, (A + W - 1u) / W)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            qw_gemm(g, enc, &L->qkv, &g->b_enc_act_bf, &g->b_enc_qkv, &g->b_enc_act_bf2, A, L->qkv_b, 1u);
            id<MTLBuffer> bq = (__bridge id<MTLBuffer>)g->b_enc_qkv.buf;
            qw_enc_attn_args aa = { A, D, 3u * D, W, scale, 1u };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_enc_attn];
            [enc setBuffer:bq                                         offset:0                         atIndex:0];
            [enc setBuffer:bq                                         offset:(NSUInteger)D * 4u        atIndex:1];
            [enc setBuffer:bq                                         offset:(NSUInteger)(2u * D) * 4u atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_enc_o.buf     offset:0                         atIndex:3];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_enc_act_bf.buf offset:0                        atIndex:4];
            [enc setBytes:&aa length:sizeof aa atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(H, (W + 15u) / 16u, (A + W - 1u) / W)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        qw_gemm(g, enc, &L->o, &g->b_enc_act_bf, &g->b_enc_ex, &g->b_enc_act_bf2, A, L->ob, 1u | 2u);

        qw_ln(g, enc, &g->b_enc_ex, 0u, &g->b_enc_act_bf, A, D, L->n2w, L->n2b, 1u, eps);
        qw_gemm(g, enc, &L->fc1, &g->b_enc_act_bf,  &g->b_enc_qkv, &g->b_enc_act_bf2, A, L->fc1b, 1u | 16u | 32u);
        qw_gemm(g, enc, &L->fc2, &g->b_enc_act_bf2, &g->b_enc_ex,  &g->b_enc_act_bf,  A, L->fc2b, 1u | 2u);
    }

    /* Post-LN + 2-layer GELU projector -> directly into dst_audio */
    qw_ln(g, enc, &g->b_enc_ex, 0u, &g->b_enc_act_bf, A, D, qm->enc_post_w, qm->enc_post_b, 1u, eps);
    qw_gemm(g, enc, &qm->enc_proj1, &g->b_enc_act_bf,  &g->b_enc_ex, &g->b_enc_act_bf2, A, qm->enc_proj1_b, 1u | 16u | 32u);
    qw_gemm(g, enc, &qm->enc_proj2, &g->b_enc_act_bf2, dst_audio,    &g->b_enc_act_bf,  A, qm->enc_proj2_b, 1u);
    [enc endEncoding];
}

/* ------------------------------------------- prefill / align layers --- */

static void encode_prefill_layers(pk_mtl_qwen *g, id<MTLComputeCommandEncoder> enc,
                                  uint32_t slot, uint32_t P, int store_kv) {
    pk_mtl_ctx         *c  = g->c;
    const mtl_qw_model *qm = g->qm;
    const pk_qwenw     *w  = qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t DL = w->dec_layers, MT = store_kv ? g->dec_max_tokens : 0u;
    const float eps = w->rms_eps, scale = 1.0f / sqrtf((float)HD);

    id<MTLBuffer> b_f  = (__bridge id<MTLBuffer>)qm->f_buf.buf;
    id<MTLBuffer> b_sk  = (__bridge id<MTLBuffer>)(store_kv ? g->b_dec_sk.buf  : g->b_pf_qkv.buf);
    id<MTLBuffer> b_sks = (__bridge id<MTLBuffer>)(store_kv ? g->b_dec_sks.buf : g->b_pf_qkv.buf);
    id<MTLBuffer> b_sv  = (__bridge id<MTLBuffer>)(store_kv ? g->b_dec_sv.buf  : g->b_pf_qkv.buf);
    id<MTLBuffer> b_svs = (__bridge id<MTLBuffer>)(store_kv ? g->b_dec_svs.buf : g->b_pf_qkv.buf);

    /* Embed prompt + splice audio frames */
    {
        qw_embed_prompt_args ea = {
            P, H,
            (uint32_t)(qm->embed_w_byte & 0xffffffffull),
            (uint32_t)(qm->embed_w_byte >> 32u),
            qm->embed_ws_off, (uint32_t)qm->embed_f32
        };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_embed_prompt];
        [enc setBuffer:(__bridge id<MTLBuffer>)qm->w_buf.buf      offset:0 atIndex:0];
        [enc setBuffer:b_f                                        offset:0 atIndex:1];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_prompt.buf offset:0 atIndex:2];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_aidx.buf   offset:0 atIndex:3];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_audio.buf  offset:0 atIndex:4];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_h.buf      offset:0 atIndex:5];
        [enc setBytes:&ea length:sizeof ea atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(P, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    const uint32_t Q = QH * HD, KV = KH * HD;
    const int use_nax_pf = c->has_apple10 && c->pso.qw_prefill_kv_store_bf != NULL
                        && c->pso.qw_prefill_attn_nax_dk128 != NULL
                        && g->b_pf_gu.size >= (size_t)P * (Q + 2u * KV) * 2u;

    for (uint32_t l = 0; l < DL; l++) {
        const mtl_qw_dec_layer *L = &qm->layers[l];

        qw_ln(g, enc, &g->b_pf_h, 0u, &g->b_pf_act_bf, P, H, L->in_n, 0u, 1u | 4u, eps);
        qw_gemm(g, enc, &L->qkv, &g->b_pf_act_bf, &g->b_pf_qkv, &g->b_pf_act_bf2, P, 0u, 0u);
        if (use_nax_pf) {
            qw_pf_kv_args ka = { P, slot, l, DL, QH, KH, MT, 0u, L->qn, L->kn, (uint32_t)store_kv, eps };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_prefill_kv_store_bf];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_qkv.buf   offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_gu.buf    offset:0 atIndex:1];
            [enc setBuffer:b_sk                                      offset:0 atIndex:2];
            [enc setBuffer:b_sks                                     offset:0 atIndex:3];
            [enc setBuffer:b_sv                                      offset:0 atIndex:4];
            [enc setBuffer:b_svs                                     offset:0 atIndex:5];
            [enc setBuffer:b_f                                       offset:0 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_rope_cos.buf offset:0 atIndex:7];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_rope_sin.buf offset:0 atIndex:8];
            [enc setBytes:&ka length:sizeof ka atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(QH + KH, P, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

            qw_pf_attn_args aa = { P, QH, KH, scale, 1u };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_prefill_attn_nax_dk128];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_gu.buf     offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_act_bf.buf offset:0 atIndex:1];
            [enc setBytes:&aa length:sizeof aa atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(QH, (P + 31u) / 32u, 1u) threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        } else {
            qw_pf_kv_args ka = { P, slot, l, DL, QH, KH, MT, 0u, L->qn, L->kn, (uint32_t)store_kv, eps };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_prefill_kv_store];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_qkv.buf   offset:0 atIndex:0];
            [enc setBuffer:b_sk                                      offset:0 atIndex:1];
            [enc setBuffer:b_sks                                     offset:0 atIndex:2];
            [enc setBuffer:b_sv                                      offset:0 atIndex:3];
            [enc setBuffer:b_svs                                     offset:0 atIndex:4];
            [enc setBuffer:b_f                                       offset:0 atIndex:5];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_rope_cos.buf offset:0 atIndex:6];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_rope_sin.buf offset:0 atIndex:7];
            [enc setBytes:&ka length:sizeof ka atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(QH + KH, P, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

            qw_pf_attn_args aa = { P, QH, KH, scale, 1u };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_prefill_attn];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_qkv.buf    offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_o.buf      offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_act_bf.buf offset:0 atIndex:2];
            [enc setBytes:&aa length:sizeof aa atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(QH, (P + 15u) / 16u, 1u) threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }
        qw_gemm(g, enc, &L->o, &g->b_pf_act_bf, &g->b_pf_h, &g->b_pf_act_bf2, P, 0u, 2u);

        qw_ln(g, enc, &g->b_pf_h, 0u, &g->b_pf_act_bf, P, H, L->post_n, 0u, 1u | 4u, eps);
        qw_gemm(g, enc, &L->gate_up, &g->b_pf_act_bf, &g->b_pf_gu, &g->b_pf_act_bf2, P, 0u, 0u);
        {
            co_dec_swiglu_args sw = { P, Pff, 1u };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.co_dec_swiglu];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_gu.buf      offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_o.buf       offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_act_bf2.buf offset:0 atIndex:2];
            [enc setBytes:&sw length:sizeof sw atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((P * Pff + 255u) / 256u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        qw_gemm(g, enc, &L->down, &g->b_pf_act_bf2, &g->b_pf_h, &g->b_pf_act_bf, P, 0u, 2u);
    }
}

static void fill_prompt_meta(pk_mtl_qwen *g, const uint32_t *prompt, uint32_t P,
                             const float *audio, uint32_t A) {
    const pk_qwenw *w = g->qm->m->qwen;
    memcpy(g->b_pf_prompt.ptr, prompt, (size_t)P * sizeof(uint32_t));
    uint32_t *aidx = (uint32_t *)g->b_pf_aidx.ptr;
    uint32_t next_a = 0;
    for (uint32_t i = 0; i < P; i++)
        aidx[i] = (prompt[i] == w->audio_pad && next_a < A) ? next_a++ : UINT32_MAX;
    if (A > 0 && audio)
        memcpy(g->b_pf_audio.ptr, audio, (size_t)A * w->H * sizeof(float));
}

static int run_prefill_finish(pk_mtl_qwen *g, uint32_t slot,
                              const uint32_t *prompt, uint32_t P,
                              const float *audio, uint32_t A,
                              uint32_t *first_tok_out) {
    const mtl_qw_model *qm = g->qm;
    const pk_qwenw     *w  = qm->m->qwen;
    const uint32_t H = w->H;

    fill_prompt_meta(g, prompt, P, audio, A);
    void *cb = pk_mtl_cb_begin(g->c);
    if (!cb) return -1;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        encode_prefill_layers(g, enc, slot, P, 1);

        size_t last_off = (size_t)(P - 1u) * H * sizeof(float);
        qw_ln(g, enc, &g->b_pf_h, last_off, &g->b_pf_act_bf, 1u, H, qm->norm_off, 0u, 1u | 4u, w->rms_eps);
        qw_gemm(g, enc, &qm->lm, &g->b_pf_act_bf, &g->b_pf_logits, &g->b_pf_act_bf2, 1u, 0u, 0u);
        {
            qw_argmax_args aa = { 1u, qm->lm.R, w->n_classes };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.qw_argmax_strided];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_logits.buf offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_pred.buf   offset:0 atIndex:1];
            [enc setBytes:&aa length:sizeof aa atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc endEncoding];
    }
    if (pk_mtl_cb_commit_wait(g->c, cb) != 0) return -1;
    *first_tok_out = ((const uint32_t *)g->b_pf_pred.ptr)[0];
    return 0;
}

int pk_mtl_qwen_prefill(pk_mtl_qwen *g, uint32_t slot,
                        const uint32_t *prompt, uint32_t P,
                        const float *audio, uint32_t A,
                        uint32_t *first_tok_out) {
    if (!g || atomic_load(&g->c->lost) || !prompt || !first_tok_out || P == 0) return -1;
    if (slot >= g->dec_slots || P > g->dec_max_tokens) return -1;
    if (ensure_rope_tab(g, P) != 0 || ensure_pf_ws(g, P, A, 1u) != 0) return -1;
    return run_prefill_finish(g, slot, prompt, P, audio, A, first_tok_out);
}

int pk_mtl_qwen_encode_prefill(pk_mtl_qwen *g, uint32_t slot,
                               const float *mel, uint32_t T, uint32_t C,
                               const uint32_t *prompt, uint32_t P,
                               uint32_t *first_tok_out, double *enc_sec_out) {
    if (!g || atomic_load(&g->c->lost) || !g->qm->has_enc
        || !mel || T == 0 || C == 0 || !prompt || !first_tok_out || P == 0)
        return -1;
    if (T > C * g->qm->m->qwen->chunk_mels || slot >= g->dec_slots || P > g->dec_max_tokens)
        return -1;
    const uint32_t A = enc_audio_tokens(T);
    if (ensure_rope_tab(g, P) != 0 || ensure_pf_ws(g, P, A, 1u) != 0 || ensure_enc_ws(g, C, A) != 0)
        return -1;

    if (enc_sec_out) {
        double t0 = pk_os_now();
        void *cb = pk_mtl_cb_begin(g->c);
        if (!cb) return -1;
        @autoreleasepool {
            encode_audio_on_cb(g, (__bridge id<MTLCommandBuffer>)cb, mel, T, C, &g->b_pf_audio);
        }
        if (pk_mtl_cb_commit_wait(g->c, cb) != 0) return -1;
        *enc_sec_out = pk_os_now() - t0;
        return run_prefill_finish(g, slot, prompt, P, NULL, A, first_tok_out);
    }

    /* Single fused command buffer for encoder + prefill when stage split timing isn't requested */
    const mtl_qw_model *qm = g->qm;
    const pk_qwenw     *w  = qm->m->qwen;
    const uint32_t H = w->H;
    fill_prompt_meta(g, prompt, P, NULL, A);

    void *cb = pk_mtl_cb_begin(g->c);
    if (!cb) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        encode_audio_on_cb(g, mcb, mel, T, C, &g->b_pf_audio);
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        encode_prefill_layers(g, enc, slot, P, 1);
        size_t last_off = (size_t)(P - 1u) * H * sizeof(float);
        qw_ln(g, enc, &g->b_pf_h, last_off, &g->b_pf_act_bf, 1u, H, qm->norm_off, 0u, 1u | 4u, w->rms_eps);
        qw_gemm(g, enc, &qm->lm, &g->b_pf_act_bf, &g->b_pf_logits, &g->b_pf_act_bf2, 1u, 0u, 0u);
        qw_argmax_args aa = { 1u, qm->lm.R, w->n_classes };
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.qw_argmax_strided];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_logits.buf offset:0 atIndex:0];
        [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_pred.buf   offset:0 atIndex:1];
        [enc setBytes:&aa length:sizeof aa atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc endEncoding];
    }
    if (pk_mtl_cb_commit_wait(g->c, cb) != 0) return -1;
    *first_tok_out = ((const uint32_t *)g->b_pf_pred.ptr)[0];
    return 0;
}

static int run_align_finish(pk_mtl_qwen *g, const uint32_t *prompt, uint32_t P,
                            const float *audio, uint32_t A,
                            const uint32_t *ts_pos, uint32_t n_ts, uint32_t *pred_out) {
    const mtl_qw_model *qm = g->qm;
    const pk_qwenw     *w  = qm->m->qwen;
    const uint32_t H = w->H;

    fill_prompt_meta(g, prompt, P, audio, A);
    memcpy(g->b_pf_ts_idx.ptr, ts_pos, (size_t)n_ts * sizeof(uint32_t));

    void *cb = pk_mtl_cb_begin(g->c);
    if (!cb) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        encode_prefill_layers(g, enc, 0u, P, 0);
        {
            qw_gather_args ga = { n_ts, H };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.qw_gather_rows];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_h.buf      offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_ts_idx.buf offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_gather.buf offset:0 atIndex:2];
            [enc setBytes:&ga length:sizeof ga atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_ts, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        qw_ln(g, enc, &g->b_pf_gather, 0u, &g->b_pf_act_bf, n_ts, H, qm->norm_off, 0u, 1u | 4u, w->rms_eps);
        qw_gemm(g, enc, &qm->lm, &g->b_pf_act_bf, &g->b_pf_logits, &g->b_pf_act_bf2, n_ts, 0u, 0u);
        {
            qw_argmax_args aa = { n_ts, qm->lm.R, w->n_classes };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.qw_argmax_strided];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_logits.buf offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_pf_pred.buf   offset:0 atIndex:1];
            [enc setBytes:&aa length:sizeof aa atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_ts, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc endEncoding];
    }
    if (pk_mtl_cb_commit_wait(g->c, cb) != 0) return -1;
    memcpy(pred_out, g->b_pf_pred.ptr, (size_t)n_ts * sizeof(uint32_t));
    return 0;
}

int pk_mtl_qwen_align_pass(pk_mtl_qwen *g,
                           const uint32_t *prompt, uint32_t P,
                           const float *audio, uint32_t A,
                           const uint32_t *ts_pos, uint32_t n_ts,
                           uint32_t *pred_out) {
    if (!g || atomic_load(&g->c->lost) || !prompt || P == 0) return -1;
    if (n_ts == 0) return 0;
    if (!ts_pos || !pred_out) return -1;
    if (ensure_rope_tab(g, P) != 0 || ensure_pf_ws(g, P, A, n_ts) != 0) return -1;
    return run_align_finish(g, prompt, P, audio, A, ts_pos, n_ts, pred_out);
}

int pk_mtl_qwen_encode_align(pk_mtl_qwen *g,
                             const float *mel, uint32_t T, uint32_t C,
                             const uint32_t *prompt, uint32_t P,
                             const uint32_t *ts_pos, uint32_t n_ts,
                             uint32_t *pred_out, double *enc_sec_out) {
    if (enc_sec_out) *enc_sec_out = 0.0;
    if (!g || atomic_load(&g->c->lost) || !g->qm->has_enc
        || !mel || T == 0 || C == 0 || !prompt || P == 0)
        return -1;
    if (n_ts == 0) return 0;
    if (!ts_pos || !pred_out || T > C * g->qm->m->qwen->chunk_mels) return -1;
    const uint32_t A = enc_audio_tokens(T);
    if (ensure_rope_tab(g, P) != 0 || ensure_pf_ws(g, P, A, n_ts) != 0 || ensure_enc_ws(g, C, A) != 0)
        return -1;

    double t0 = enc_sec_out ? pk_os_now() : 0.0;
    void *cb = pk_mtl_cb_begin(g->c);
    if (!cb) return -1;
    @autoreleasepool {
        encode_audio_on_cb(g, (__bridge id<MTLCommandBuffer>)cb, mel, T, C, &g->b_pf_audio);
    }
    if (pk_mtl_cb_commit_wait(g->c, cb) != 0) return -1;
    if (enc_sec_out) *enc_sec_out = pk_os_now() - t0;
    return run_align_finish(g, prompt, P, NULL, A, ts_pos, n_ts, pred_out);
}

/* ------------------------------------------- decode step --- */

int pk_mtl_qwen_decode_step(pk_mtl_qwen *g, uint32_t n_run,
                            const uint32_t *slots, const uint32_t *in_toks,
                            const uint32_t *pos, uint32_t *out_toks) {
    if (!g || atomic_load(&g->c->lost) || !slots || !in_toks || !pos || !out_toks) return -1;
    if (n_run == 0 || n_run > QW_DEC_MAX_BATCH || n_run > g->dec_slots) return -1;

    uint32_t *meta = (uint32_t *)g->b_dec_meta.ptr;
    for (uint32_t i = 0; i < n_run; i++) {
        if (slots[i] >= g->dec_slots || pos[i] >= g->dec_max_tokens) return -1;
        meta[0u  + i] = slots[i];
        meta[16u + i] = in_toks[i];
        meta[32u + i] = pos[i];
    }

    pk_mtl_ctx         *c  = g->c;
    const mtl_qw_model *qm = g->qm;
    const pk_qwenw     *w  = qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t DL = w->dec_layers, MT = g->dec_max_tokens;
    const float eps = w->rms_eps, scale = 1.0f / sqrtf((float)HD);

    const uint32_t base_tgs = KH * n_run;
    uint32_t n_splits = (base_tgs < 64u) ? ((64u + base_tgs - 1u) / base_tgs) : 1u;
    if (n_splits > QW_DEC_MAX_SPLITS) n_splits = QW_DEC_MAX_SPLITS;

    void *cb = pk_mtl_cb_begin(c);
    if (!cb) return -1;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        id<MTLBuffer> b_meta = (__bridge id<MTLBuffer>)g->b_dec_meta.buf;
        id<MTLBuffer> b_f    = (__bridge id<MTLBuffer>)qm->f_buf.buf;

        {
            co_dec_embed_args ea = {
                n_run, H,
                (uint32_t)(qm->embed_w_byte & 0xffffffffull),
                (uint32_t)(qm->embed_w_byte >> 32u),
                qm->embed_ws_off, (uint32_t)qm->embed_f32
            };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.co_dec_embed];
            [enc setBuffer:(__bridge id<MTLBuffer>)qm->w_buf.buf   offset:0             atIndex:0];
            [enc setBuffer:b_f                                     offset:0             atIndex:1];
            [enc setBuffer:b_meta                                  offset:QW_META_IN_OFF atIndex:2];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_h.buf offset:0             atIndex:3];
            [enc setBytes:&ea length:sizeof ea atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(n_run, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }

        for (uint32_t l = 0; l < DL; l++) {
            const mtl_qw_dec_layer *L = &qm->layers[l];

            qw_ln(g, enc, &g->b_dec_h, 0u, &g->b_dec_act_bf, n_run, H, L->in_n, 0u, 1u | 4u, eps);
            qw_dec_gemm(g, enc, &L->qkv, &g->b_dec_act_bf, &g->b_dec_qkv, &g->b_dec_act_bf2, n_run, 0u, 0u);
            {
                qw_dec_kv_args ka = { l, DL, QH, KH, MT, L->qn, L->kn, eps };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_dec_self_kv_store];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_qkv.buf  offset:0                 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_q.buf    offset:0                 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_sk.buf   offset:0                 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_sks.buf  offset:0                 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_sv.buf   offset:0                 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_svs.buf  offset:0                 atIndex:5];
                [enc setBuffer:b_f                                       offset:0                 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_rope_cos.buf offset:0                 atIndex:7];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_rope_sin.buf offset:0                 atIndex:8];
                [enc setBuffer:b_meta                                    offset:QW_META_SLOTS_OFF atIndex:9];
                [enc setBuffer:b_meta                                    offset:QW_META_POS_OFF   atIndex:10];
                [enc setBytes:&ka length:sizeof ka atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(QH + KH, n_run, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

                qw_dec_attn_args aa = { l, DL, QH, KH, MT, n_splits, scale, 1u };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_dec_self_attn];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_q.buf      offset:0                 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_sk.buf     offset:0                 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_sks.buf    offset:0                 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_sv.buf     offset:0                 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_svs.buf    offset:0                 atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_o.buf      offset:0                 atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_act_bf.buf offset:0                 atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_part.buf   offset:0                 atIndex:7];
                [enc setBuffer:b_meta                                      offset:QW_META_SLOTS_OFF atIndex:8];
                [enc setBuffer:b_meta                                      offset:QW_META_POS_OFF   atIndex:9];
                [enc setBytes:&aa length:sizeof aa atIndex:10];
                [enc dispatchThreadgroups:MTLSizeMake(KH, n_run, n_splits) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

                if (n_splits > 1u) {
                    qw_dec_reduce_args ra = { QH, n_splits, 1u };
                    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_dec_self_attn_reduce];
                    [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_part.buf   offset:0 atIndex:0];
                    [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_o.buf      offset:0 atIndex:1];
                    [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_act_bf.buf offset:0 atIndex:2];
                    [enc setBytes:&ra length:sizeof ra atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(QH, n_run, 1u) threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                }
            }
            qw_dec_gemm(g, enc, &L->o, &g->b_dec_act_bf, &g->b_dec_h, &g->b_dec_act_bf2, n_run, 0u, 2u);

            qw_ln(g, enc, &g->b_dec_h, 0u, &g->b_dec_act_bf, n_run, H, L->post_n, 0u, 1u | 4u, eps);
            qw_dec_gemm(g, enc, &L->gate_up, &g->b_dec_act_bf, &g->b_dec_gu, &g->b_dec_act_bf2, n_run, 0u, 0u);
            {
                co_dec_swiglu_args sw = { n_run, Pff, 1u };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.co_dec_swiglu];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_gu.buf      offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_o.buf       offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_act_bf2.buf offset:0 atIndex:2];
                [enc setBytes:&sw length:sizeof sw atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake((n_run * Pff + 255u) / 256u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            qw_dec_gemm(g, enc, &L->down, &g->b_dec_act_bf2, &g->b_dec_h, &g->b_dec_act_bf, n_run, 0u, 2u);
        }

        qw_ln(g, enc, &g->b_dec_h, 0u, &g->b_dec_act_bf, n_run, H, qm->norm_off, 0u, 1u | 4u, eps);
        qw_gemm(g, enc, &qm->lm, &g->b_dec_act_bf, &g->b_dec_logits, &g->b_dec_act_bf2, n_run, 0u, 0u);
        {
            qw_argmax_args aa = { n_run, qm->lm.R, w->n_classes };
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.qw_argmax_strided];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_dec_logits.buf offset:0               atIndex:0];
            [enc setBuffer:b_meta                                      offset:QW_META_OUT_OFF atIndex:1];
            [enc setBytes:&aa length:sizeof aa atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(n_run, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc endEncoding];
    }

    if (pk_mtl_cb_commit_wait(c, cb) != 0) return -1;
    memcpy(out_toks, &meta[48u], (size_t)n_run * sizeof(uint32_t));
    return 0;
}
