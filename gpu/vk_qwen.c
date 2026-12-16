/* Qwen3-ASR (0.6B & 1.7B) and Qwen3-ForcedAligner (0.6B) Vulkan audio encoder,
 * prefill, ForcedAligner pass, and pre-recorded batched decoder.
 *
 * Uses native .pkf PK_Q8 weights directly (~596 MB for 0.6B with tied embed/lm,
 * ~1.72 GB for 1.7B decoder, ~300 MB for audio encoder), bit-exact Tier 2 INT8
 * WMMA (gemm_q8_t2_wmma) for encoder/prefill/align GEMMs, LDS-cached batched
 * decode GEMMs (dec_q8_gemm/qkv/pair), qb=32 INT8 self-KV with dynamic Split-K
 * attention, and one pre-recorded reusable VkCommandBuffer per batch size
 * n_run = 1..16 so each decode step submits all 28 layers + lm_head + argmax
 * in a single vkQueueSubmit with zero per-step command recording.
 */
#include "env.h"
#include "model.h"
#include "os.h"
#include "pkf.h"
#include "vk_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static INIT_ONCE        g_qw_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_qw_cs;
static BOOL CALLBACK    qw_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_qw_cs);
    return TRUE;
}
static void cache_lock(void)   { InitOnceExecuteOnce(&g_qw_once, qw_cs_init, NULL, NULL); EnterCriticalSection(&g_qw_cs); }
static void cache_unlock(void) { LeaveCriticalSection(&g_qw_cs); }
#else
#include <pthread.h>
static pthread_mutex_t g_qw_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_qw_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_qw_mu); }
#endif

#define PK_VK_QW_MAX_WBUFS 32u
#define QW_DEC_MAX_BATCH   16u
#define QW_DEC_MAX_SPLITS   8u
#define QW_ENC_CG           8u
#define QW_META_UINTS      64u /* [0..15]=slots, [16..31]=in_toks, [32..47]=pos, [48..63]=out_toks */

typedef struct {
    uint32_t buf_idx;
    uint32_t w_off;  /* int32 offset into w_bufs[buf_idx] */
    uint32_t ws_off; /* float offset into f_buf */
    uint32_t R, K;
} vk_mat;

typedef struct {
    uint32_t n1w, n1b, n2w, n2b;
    uint32_t qkv_b, ob, fc1b, fc2b;
    vk_mat   qkv, o, fc1, fc2;
} vk_qw_enc_layer;

typedef struct {
    uint32_t in_n, post_n, qn, kn;
    vk_mat   q, k, v, o;
    vk_mat   gate, up, down;
} vk_qw_dec_layer;

typedef struct vk_qw_model {
    const pk_model     *m;
    pk_vk_ctx          *c;
    int                 has_enc;
    int                 refs;
    int                 released;
    struct vk_qw_model *next;

    pk_vk_buf w_bufs[PK_VK_QW_MAX_WBUFS];
    uint32_t  n_wbufs;
    pk_vk_buf f_buf;

    int              embed_f32;
    uint32_t         embed_buf_idx;
    uint32_t         embed_w_off;
    uint32_t         embed_ws_off;
    uint32_t         rope_off;
    uint32_t         norm_off;
    vk_mat           lm;
    vk_qw_dec_layer *layers;
    uint32_t         n_layers;

    /* Audio encoder weights (when has_enc != 0) */
    uint32_t         enc_conv0_w, enc_conv0_b, enc_conv1_b, enc_conv2_b, enc_pos;
    uint32_t         enc_post_w, enc_post_b, enc_proj1_b, enc_proj2_b;
    vk_mat           enc_conv1, enc_conv2, enc_out, enc_proj1, enc_proj2;
    vk_qw_enc_layer *enc_layers;
    uint32_t         enc_n_layers;
} vk_qw_model;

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

typedef struct {
    const pk_q8 *src;
    uint32_t     buf_idx;
    uint64_t     byte_off;
} qw_copy_item;

static int mat_q8_ok(const pk_mat *mat) {
    return mat && !mat->f && !mat->lo.q && mat->q.q && mat->q.s
        && mat->q.rows >= 16u && (mat->q.rows & 15u) == 0u
        && mat->q.cols >= 32u && (mat->q.cols & 31u) == 0u;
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
        n += (uint64_t)L->q.q.rows   * L->q.q.cols
           + (uint64_t)L->k.q.rows   * L->k.q.cols
           + (uint64_t)L->v.q.rows   * L->v.q.cols
           + (uint64_t)L->o.q.rows   * L->o.q.cols
           + (uint64_t)L->fc1.q.rows * L->fc1.q.cols
           + (uint64_t)L->fc2.q.rows * L->fc2.q.cols;
    }
    return n;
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

static void free_qw_model(vk_qw_model *qm) {
    if (!qm) return;
    pk_vk_ctx *c = qm->c;
    if (c && c->dev) {
        for (uint32_t i = 0; i < qm->n_wbufs; i++)
            pk_vk_buf_free(c, &qm->w_bufs[i]);
        pk_vk_buf_free(c, &qm->f_buf);
    }
    free(qm->layers);
    free(qm->enc_layers);
    free(qm);
}

typedef struct {
    uint64_t      chunk_cap;
    uint64_t      chunk_sz[PK_VK_QW_MAX_WBUFS];
    uint32_t      cur;
    qw_copy_item *items;
    uint32_t      n_items;
    uint32_t      cap_items;
    fvec         *fv;
    int           ok;
} qw_packer;

static void pack_reserve_group(qw_packer *pk, uint64_t group_bytes) {
    if (!pk->ok) return;
    if (group_bytes > pk->chunk_cap) { pk->ok = 0; return; }
    if (pk->chunk_sz[pk->cur] > 0 && pk->chunk_sz[pk->cur] + group_bytes > pk->chunk_cap) {
        pk->cur++;
        if (pk->cur >= PK_VK_QW_MAX_WBUFS) pk->ok = 0;
    }
}

static void pack_q8(qw_packer *pk, const pk_q8 *q, vk_mat *dst) {
    if (!pk->ok) return;
    uint64_t sz = ((uint64_t)q->rows * q->cols + 255ull) & ~255ull;
    pack_reserve_group(pk, sz);
    if (!pk->ok || pk->n_items >= pk->cap_items) { pk->ok = 0; return; }
    uint64_t off = pk->chunk_sz[pk->cur];
    pk->items[pk->n_items++] = (qw_copy_item){ q, pk->cur, off };
    dst->buf_idx = pk->cur;
    dst->w_off   = (uint32_t)(off >> 2u);
    dst->R       = q->rows;
    dst->K       = q->cols;
    if (fvec_push(pk->fv, q->s, q->rows, &dst->ws_off) != 0)
        pk->ok = 0;
    pk->chunk_sz[pk->cur] += sz;
}

static vk_qw_model *upload_qw_model(pk_vk_ctx *c, const pk_model *m, int want_enc) {
    const pk_qwenw *w = m->qwen;
    const uint32_t DL = w->dec_layers, H = w->H, HD = w->HD;
    const uint32_t EL = want_enc ? w->enc_layers : 0u;
    const int tied_embed = !w->embedf && w->embed.q == w->lm.q.q && w->embed.s == w->lm.q.s;
    const uint32_t max_items = 2u + DL * 7u + (want_enc ? (5u + EL * 6u) : 0u);

    uint64_t chunk_cap = 512ull * 1024ull * 1024ull;
    if (c->max_ssbo_range > 0 && (uint64_t)c->max_ssbo_range < chunk_cap)
        chunk_cap = (uint64_t)c->max_ssbo_range;
    chunk_cap &= ~255ull;

    vk_qw_model *qm = calloc(1, sizeof *qm);
    qw_copy_item *items = calloc(max_items, sizeof *items);
    if (!qm || !items) { free(qm); free(items); return NULL; }

    qm->m = m;
    qm->c = c;
    qm->has_enc = want_enc;
    qm->n_layers = DL;
    qm->layers = calloc(DL, sizeof *qm->layers);
    if (want_enc) {
        qm->enc_n_layers = EL;
        qm->enc_layers = calloc(EL, sizeof *qm->enc_layers);
    }
    if (!qm->layers || (want_enc && !qm->enc_layers)) {
        free(items);
        free_qw_model(qm);
        return NULL;
    }

    fvec fv = {0};
    qw_packer pk = {0};
    pk.chunk_cap = chunk_cap;
    pk.items     = items;
    pk.cap_items = max_items;
    pk.fv        = &fv;
    pk.ok        = 1;

    pk.ok &= fvec_push(&fv, w->rope, HD / 2u, &qm->rope_off) == 0;
    pk.ok &= fvec_push(&fv, w->norm, H,       &qm->norm_off) == 0;

    pack_q8(&pk, &w->lm.q, &qm->lm);
    if (w->embedf) {
        qm->embed_f32     = 1;
        qm->embed_buf_idx = 0;
        qm->embed_w_off   = 0;
        pk.ok &= fvec_push(&fv, w->embedf, w->V * H, &qm->embed_ws_off) == 0;
    } else if (tied_embed) {
        qm->embed_f32     = 0;
        qm->embed_buf_idx = qm->lm.buf_idx;
        qm->embed_w_off   = qm->lm.w_off;
        qm->embed_ws_off  = qm->lm.ws_off;
    } else {
        vk_mat em = {0};
        pack_q8(&pk, &w->embed, &em);
        qm->embed_f32     = 0;
        qm->embed_buf_idx = em.buf_idx;
        qm->embed_w_off   = em.w_off;
        qm->embed_ws_off  = em.ws_off;
    }

    for (uint32_t l = 0; l < DL && pk.ok; l++) {
        const pk_qw_dec *sl = &w->dl[l];
        vk_qw_dec_layer *dl = &qm->layers[l];
        pk.ok &= fvec_push(&fv, sl->in,   H,  &dl->in_n)   == 0;
        pk.ok &= fvec_push(&fv, sl->post, H,  &dl->post_n) == 0;
        pk.ok &= fvec_push(&fv, sl->qn,   HD, &dl->qn)     == 0;
        pk.ok &= fvec_push(&fv, sl->kn,   HD, &dl->kn)     == 0;

        /* Keep (q, k, v) together in the same w_buf for fused dec_q8_qkv */
        uint64_t qkv_sz = (((uint64_t)sl->q.q.rows * sl->q.q.cols + 255ull) & ~255ull)
                        + (((uint64_t)sl->k.q.rows * sl->k.q.cols + 255ull) & ~255ull)
                        + (((uint64_t)sl->v.q.rows * sl->v.q.cols + 255ull) & ~255ull);
        pack_reserve_group(&pk, qkv_sz);
        pack_q8(&pk, &sl->q.q, &dl->q);
        pack_q8(&pk, &sl->k.q, &dl->k);
        pack_q8(&pk, &sl->v.q, &dl->v);
        pack_q8(&pk, &sl->o.q, &dl->o);

        /* Keep (gate, up) together in the same w_buf for fused dec_q8_pair */
        uint64_t gu_sz = (((uint64_t)sl->gate.q.rows * sl->gate.q.cols + 255ull) & ~255ull)
                       + (((uint64_t)sl->up.q.rows   * sl->up.q.cols   + 255ull) & ~255ull);
        pack_reserve_group(&pk, gu_sz);
        pack_q8(&pk, &sl->gate.q, &dl->gate);
        pack_q8(&pk, &sl->up.q,   &dl->up);
        pack_q8(&pk, &sl->down.q, &dl->down);
    }

    if (want_enc && pk.ok) {
        const uint32_t Csub = w->sub_channels, D = w->enc_d, FF = w->enc_ff;
        pk.ok &= fvec_push(&fv, w->conv0_w, Csub * 9u, &qm->enc_conv0_w) == 0;
        pk.ok &= fvec_push(&fv, w->conv0_b, Csub,      &qm->enc_conv0_b) == 0;
        pk.ok &= fvec_push(&fv, w->conv1_b, Csub,      &qm->enc_conv1_b) == 0;
        pk.ok &= fvec_push(&fv, w->conv2_b, Csub,      &qm->enc_conv2_b) == 0;
        pk.ok &= fvec_push(&fv, w->pos,     13u * D,   &qm->enc_pos)     == 0;
        pk.ok &= fvec_push(&fv, w->post_w,  D,         &qm->enc_post_w)  == 0;
        pk.ok &= fvec_push(&fv, w->post_b,  D,         &qm->enc_post_b)  == 0;
        pk.ok &= fvec_push(&fv, w->proj1_b, D,         &qm->enc_proj1_b) == 0;
        pk.ok &= fvec_push(&fv, w->proj2_b, w->enc_out,&qm->enc_proj2_b) == 0;

        pack_q8(&pk, &w->conv1.q, &qm->enc_conv1);
        pack_q8(&pk, &w->conv2.q, &qm->enc_conv2);
        pack_q8(&pk, &w->out.q,   &qm->enc_out);
        pack_q8(&pk, &w->proj1.q, &qm->enc_proj1);
        pack_q8(&pk, &w->proj2.q, &qm->enc_proj2);

        for (uint32_t l = 0; l < EL && pk.ok; l++) {
            const pk_qw_enc *sl = &w->el[l];
            vk_qw_enc_layer *el = &qm->enc_layers[l];
            uint32_t dummy = 0u;
            pk.ok &= fvec_push(&fv, sl->n1w,  D,  &el->n1w)   == 0;
            pk.ok &= fvec_push(&fv, sl->n1b,  D,  &el->n1b)   == 0;
            pk.ok &= fvec_push(&fv, sl->n2w,  D,  &el->n2w)   == 0;
            pk.ok &= fvec_push(&fv, sl->n2b,  D,  &el->n2b)   == 0;
            pk.ok &= fvec_push(&fv, sl->qb,   D,  &el->qkv_b) == 0;
            pk.ok &= fvec_push(&fv, sl->kb,   D,  &dummy)     == 0;
            pk.ok &= fvec_push(&fv, sl->vb,   D,  &dummy)     == 0;
            pk.ok &= fvec_push(&fv, sl->ob,   D,  &el->ob)    == 0;
            pk.ok &= fvec_push(&fv, sl->fc1b, FF, &el->fc1b)  == 0;
            pk.ok &= fvec_push(&fv, sl->fc2b, D,  &el->fc2b)  == 0;

            /* Pack Q, K, V back-to-back into one contiguous 3*D x D PK_Q8 matrix. */
            uint64_t qkv_bytes = (uint64_t)3u * D * D;
            uint64_t qkv_pad   = (qkv_bytes + 255ull) & ~255ull;
            pack_reserve_group(&pk, qkv_pad);
            if (!pk.ok || pk.n_items + 3u > pk.cap_items) { pk.ok = 0; break; }
            uint64_t qoff = pk.chunk_sz[pk.cur];
            uint32_t qws = 0u;
            pk.ok &= fvec_push(&fv, sl->q.q.s, D, &qws)   == 0;
            pk.ok &= fvec_push(&fv, sl->k.q.s, D, &dummy) == 0;
            pk.ok &= fvec_push(&fv, sl->v.q.s, D, &dummy) == 0;
            pk.items[pk.n_items++] = (qw_copy_item){ &sl->q.q, pk.cur, qoff };
            pk.items[pk.n_items++] = (qw_copy_item){ &sl->k.q, pk.cur, qoff + (uint64_t)D * D };
            pk.items[pk.n_items++] = (qw_copy_item){ &sl->v.q, pk.cur, qoff + (uint64_t)2u * D * D };
            el->qkv = (vk_mat){ pk.cur, (uint32_t)(qoff >> 2u), qws, 3u * D, D };
            pk.chunk_sz[pk.cur] += qkv_pad;

            pack_q8(&pk, &sl->o.q,   &el->o);
            pack_q8(&pk, &sl->fc1.q, &el->fc1);
            pack_q8(&pk, &sl->fc2.q, &el->fc2);
        }
    }

    if (!pk.ok) {
        free(fv.data);
        free(items);
        free_qw_model(qm);
        return NULL;
    }

    qm->n_wbufs = pk.cur + 1u;
    VkDeviceSize fsz = (VkDeviceSize)fv.len * sizeof(float);
    int ok = pk_vk_buf_alloc(c, &qm->f_buf, fsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) == 0
          && pk_vk_buf_upload(c, &qm->f_buf, fv.data, fsz, 0) == 0;
    free(fv.data);

    for (uint32_t bi = 0; bi < qm->n_wbufs && ok; bi++) {
        VkDeviceSize bsz = (VkDeviceSize)pk.chunk_sz[bi];
        if (pk_vk_buf_alloc(c, &qm->w_bufs[bi], bsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) {
            ok = 0;
            break;
        }
        if (qm->w_bufs[bi].mapped) {
            unsigned char *base = (unsigned char *)qm->w_bufs[bi].mapped;
            for (uint32_t k = 0; k < pk.n_items; k++) {
                if (items[k].buf_idx != bi) continue;
                memcpy(base + items[k].byte_off, items[k].src->q,
                       (size_t)items[k].src->rows * items[k].src->cols);
            }
            if (!qm->w_bufs[bi].coherent && c->vkFlushMappedMemoryRanges) {
                VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, qm->w_bufs[bi].mem, 0, VK_WHOLE_SIZE };
                c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
            }
        } else {
            pk_vk_buf stg;
            if (pk_vk_buf_alloc(c, &stg, bsz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) != 0) {
                ok = 0;
                break;
            }
            unsigned char *base = (unsigned char *)stg.mapped;
            for (uint32_t k = 0; k < pk.n_items; k++) {
                if (items[k].buf_idx != bi) continue;
                memcpy(base + items[k].byte_off, items[k].src->q,
                       (size_t)items[k].src->rows * items[k].src->cols);
            }
            if (!stg.coherent && c->vkFlushMappedMemoryRanges) {
                VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, stg.mem, 0, VK_WHOLE_SIZE };
                c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
            }
            if (pk_vk_copy_weights(c, stg.buf, qm->w_bufs[bi].buf, bsz) != 0)
                ok = 0;
            pk_vk_buf_free(c, &stg);
        }
    }
    free(items);

    if (!ok) {
        free_qw_model(qm);
        return NULL;
    }
    return qm;
}

static vk_qw_model *g_qw_cache = NULL;

static vk_qw_model *get_qw_model(pk_vk_ctx *c, const pk_model *m, int want_enc) {
    cache_lock();
    for (vk_qw_model *p = g_qw_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->has_enc == want_enc && !p->released) {
            p->refs++;
            cache_unlock();
            return p;
        }
    }
    cache_unlock();

    vk_qw_model *qm = upload_qw_model(c, m, want_enc);
    if (!qm) return NULL;

    cache_lock();
    for (vk_qw_model *p = g_qw_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->has_enc == want_enc && !p->released) {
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

static void put_qw_model(vk_qw_model *qm) {
    if (!qm) return;
    int do_free = 0;
    cache_lock();
    if (--qm->refs == 0 && qm->released)
        do_free = 1;
    cache_unlock();
    if (do_free) free_qw_model(qm);
}

void pk_vk_qwen_release(const pk_model *m) {
    vk_qw_model *to_free = NULL;
    cache_lock();
    vk_qw_model **pp = &g_qw_cache;
    while (*pp) {
        vk_qw_model *p = *pp;
        if (p->m == m) {
            *pp = p->next;
            p->released = 1;
            if (p->refs == 0) {
                p->next = to_free;
                to_free = p;
            }
        } else {
            pp = &p->next;
        }
    }
    cache_unlock();
    while (to_free) {
        vk_qw_model *n = to_free->next;
        free_qw_model(to_free);
        to_free = n;
    }
}

/* ------------------------------------------- per-recognizer workspace --- */

struct pk_vk_qwen {
    pk_vk_ctx   *c;
    vk_qw_model *qm;
    pk_gpu_info  info;

    VkCommandPool    cp;
    VkCommandBuffer  cmd;        /* prefill / align / encoder one-time cmd */
    VkCommandBuffer  dec_cmds[QW_DEC_MAX_BATCH + 1u];
    int              dec_recorded[QW_DEC_MAX_BATCH + 1u];
    VkFence          fen;
    VkDescriptorPool dec_dp;
    VkDescriptorPool pf_dp;
    VkDescriptorPool enc_dp;

    /* Decode state & workspace */
    uint32_t dec_slots;
    uint32_t dec_max_tokens;
    uint32_t dec_gen;
    pk_vk_buf b_dec_meta;   /* host_visible=1 HOST_CACHED [64] uint */
    pk_vk_buf b_dec_h, b_dec_q, b_dec_k, b_dec_v, b_dec_o, b_dec_g, b_dec_u;
    pk_vk_buf b_dec_cos, b_dec_sin, b_dec_au, b_dec_ad, b_dec_logits;
    pk_vk_buf b_dec_sk, b_dec_sks, b_dec_sv, b_dec_svs, b_dec_part;

    VkDescriptorSet ds_dec_embed;
    VkDescriptorSet ds_dec_rms;
    VkDescriptorSet ds_dec_qkv[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_dec_kv_store;
    VkDescriptorSet ds_dec_attn;
    VkDescriptorSet ds_dec_reduce;
    VkDescriptorSet ds_dec_gemm_h[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_dec_pair[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_dec_swiglu;
    VkDescriptorSet ds_dec_lm;
    VkDescriptorSet ds_dec_argmax;

    /* Prefill / align workspace */
    uint32_t pf_max_P, pf_max_A, pf_max_ts, pf_kv_gen;
    uint32_t *h_aidx;
    uint32_t  h_aidx_cap;
    pk_vk_buf b_pf_prompt;  /* host_visible=1 */
    pk_vk_buf b_pf_aidx;    /* host_visible=1 */
    pk_vk_buf b_pf_audio;   /* device_local (also enc_proj2 destination!) */
    pk_vk_buf b_pf_h, b_pf_q, b_pf_k, b_pf_v, b_pf_g, b_pf_u;
    pk_vk_buf b_pf_cos, b_pf_sin, b_pf_au, b_pf_ad;
    pk_vk_buf b_pf_ts_idx;  /* host_visible=1 */
    pk_vk_buf b_pf_gather, b_pf_logits;
    pk_vk_buf b_pf_pred;    /* host_visible=1 HOST_CACHED */

    VkDescriptorSet ds_pf_embed;
    VkDescriptorSet ds_pf_rms_h;
    VkDescriptorSet ds_pf_rms_gather;
    VkDescriptorSet ds_pf_gemm_q[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_pf_gemm_k[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_pf_gemm_v[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_pf_gemm_h[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_pf_gemm_g[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_pf_gemm_u[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_pf_kv_store;
    VkDescriptorSet ds_pf_attn;
    VkDescriptorSet ds_pf_swiglu;
    VkDescriptorSet ds_pf_gather;
    VkDescriptorSet ds_pf_lm_big;
    VkDescriptorSet ds_pf_lm_dec;
    VkDescriptorSet ds_pf_argmax;

    /* Audio encoder workspace */
    uint32_t enc_max_C, enc_max_A;
    VkBuffer enc_audio_bound;
    pk_vk_buf b_enc_mel;    /* host_visible=1 */
    pk_vk_buf b_enc_s1u, b_enc_s1d, b_enc_s2, b_enc_s3;
    pk_vk_buf b_enc_s3u, b_enc_s3d, b_enc_au, b_enc_ad;
    pk_vk_buf b_enc_ex, b_enc_qkv;

    VkDescriptorSet ds_enc_conv0;
    VkDescriptorSet ds_enc_im2col1;
    VkDescriptorSet ds_enc_im2col2;
    VkDescriptorSet ds_enc_addpos;
    VkDescriptorSet ds_enc_ln;
    VkDescriptorSet ds_enc_qcast_s3;
    VkDescriptorSet ds_enc_qcast_qkv;
    VkDescriptorSet ds_enc_qcast_ex;
    VkDescriptorSet ds_enc_attn;
    VkDescriptorSet ds_enc_gemm_s2[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_enc_gemm_s3[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_enc_gemm_out_ex;
    VkDescriptorSet ds_enc_gemm_ex[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_enc_gemm_qkv[PK_VK_QW_MAX_WBUFS];
    VkDescriptorSet ds_enc_gemm_proj2;
};

static VkDescriptorSet alloc_ds(pk_vk_ctx *c, VkDescriptorPool dp, VkDescriptorSetLayout dsl) {
    VkDescriptorSetAllocateInfo ai = {0};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = dp;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &dsl;
    VkDescriptorSet ds = 0;
    if (c->vkAllocateDescriptorSets(c->dev, &ai, &ds) != VK_SUCCESS)
        return 0;
    return ds;
}

static void free_dec_ws(pk_vk_qwen *g) {
    pk_vk_ctx *c = g->c;
    pk_vk_buf_free(c, &g->b_dec_meta);
    pk_vk_buf_free(c, &g->b_dec_h);
    pk_vk_buf_free(c, &g->b_dec_q);
    pk_vk_buf_free(c, &g->b_dec_k);
    pk_vk_buf_free(c, &g->b_dec_v);
    pk_vk_buf_free(c, &g->b_dec_o);
    pk_vk_buf_free(c, &g->b_dec_g);
    pk_vk_buf_free(c, &g->b_dec_u);
    pk_vk_buf_free(c, &g->b_dec_cos);
    pk_vk_buf_free(c, &g->b_dec_sin);
    pk_vk_buf_free(c, &g->b_dec_au);
    pk_vk_buf_free(c, &g->b_dec_ad);
    pk_vk_buf_free(c, &g->b_dec_logits);
    pk_vk_buf_free(c, &g->b_dec_sk);
    pk_vk_buf_free(c, &g->b_dec_sks);
    pk_vk_buf_free(c, &g->b_dec_sv);
    pk_vk_buf_free(c, &g->b_dec_svs);
    pk_vk_buf_free(c, &g->b_dec_part);
    memset(g->dec_recorded, 0, sizeof g->dec_recorded);
    g->dec_slots = 0;
    g->dec_max_tokens = 0;
}

static void free_pf_ws(pk_vk_qwen *g) {
    pk_vk_ctx *c = g->c;
    pk_vk_buf_free(c, &g->b_pf_prompt);
    pk_vk_buf_free(c, &g->b_pf_aidx);
    pk_vk_buf_free(c, &g->b_pf_audio);
    pk_vk_buf_free(c, &g->b_pf_h);
    pk_vk_buf_free(c, &g->b_pf_q);
    pk_vk_buf_free(c, &g->b_pf_k);
    pk_vk_buf_free(c, &g->b_pf_v);
    pk_vk_buf_free(c, &g->b_pf_g);
    pk_vk_buf_free(c, &g->b_pf_u);
    pk_vk_buf_free(c, &g->b_pf_cos);
    pk_vk_buf_free(c, &g->b_pf_sin);
    pk_vk_buf_free(c, &g->b_pf_au);
    pk_vk_buf_free(c, &g->b_pf_ad);
    pk_vk_buf_free(c, &g->b_pf_ts_idx);
    pk_vk_buf_free(c, &g->b_pf_gather);
    pk_vk_buf_free(c, &g->b_pf_logits);
    pk_vk_buf_free(c, &g->b_pf_pred);
    g->pf_max_P = 0;
    g->pf_max_A = 0;
    g->pf_max_ts = 0;
    g->pf_kv_gen = 0;
    g->enc_audio_bound = 0;
}

static void free_enc_ws(pk_vk_qwen *g) {
    pk_vk_ctx *c = g->c;
    pk_vk_buf_free(c, &g->b_enc_mel);
    pk_vk_buf_free(c, &g->b_enc_s1u);
    pk_vk_buf_free(c, &g->b_enc_s1d);
    pk_vk_buf_free(c, &g->b_enc_s2);
    pk_vk_buf_free(c, &g->b_enc_s3);
    pk_vk_buf_free(c, &g->b_enc_s3u);
    pk_vk_buf_free(c, &g->b_enc_s3d);
    pk_vk_buf_free(c, &g->b_enc_au);
    pk_vk_buf_free(c, &g->b_enc_ad);
    pk_vk_buf_free(c, &g->b_enc_ex);
    pk_vk_buf_free(c, &g->b_enc_qkv);
    g->enc_max_C = 0;
    g->enc_max_A = 0;
    g->enc_audio_bound = 0;
}

static int ensure_enc_ws(pk_vk_qwen *g, uint32_t C, uint32_t A) {
    uint32_t Cc = C < 4u ? 4u : ((C + 7u) & ~7u);
    uint32_t Ac = A < 128u ? 128u : ((A + 127u) & ~127u);
    if (Cc <= g->enc_max_C && Ac <= g->enc_max_A) {
        if (g->enc_audio_bound != g->b_pf_audio.buf && g->ds_enc_gemm_proj2 && g->b_pf_audio.buf) {
            const vk_qw_model *qm = g->qm;
            VkBuffer b[5] = { qm->w_bufs[qm->enc_proj2.buf_idx].buf, qm->f_buf.buf,
                              g->b_enc_au.buf, g->b_enc_ad.buf, g->b_pf_audio.buf };
            pk_vk_write_ds(g->c, g->ds_enc_gemm_proj2, 5, b);
            g->enc_audio_bound = g->b_pf_audio.buf;
        }
        return 0;
    }

    if (Cc < g->enc_max_C) Cc = g->enc_max_C;
    if (Ac < g->enc_max_A) Ac = g->enc_max_A;
    free_enc_ws(g);

    pk_vk_ctx         *c  = g->c;
    const vk_qw_model *qm = g->qm;
    const pk_model    *m  = qm->m;
    const pk_qwenw    *w  = m->qwen;
    const uint32_t Csub = w->sub_channels, M = m->n_mels, P = w->chunk_mels;
    const uint32_t D = w->enc_d, FF = w->enc_ff;
    const uint32_t F1 = (M + 1u) / 2u, F2 = (F1 + 1u) / 2u, F3 = (F2 + 1u) / 2u;
    const uint32_t T1 = (P + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    const uint32_t cg = QW_ENC_CG, out_n = F3 * Csub;
    const size_t qkv_w = 3u * D > FF ? 3u * D : FF;
    const size_t vit_w = D > FF ? D : FF;
    size_t au_el = (size_t)((cg * T2 * F2 + 127u) & ~127u) * 9u * Csub;
    if ((size_t)Ac * vit_w > au_el) au_el = (size_t)Ac * vit_w;
    if ((size_t)Ac * out_n > au_el) au_el = (size_t)Ac * out_n;

    const VkFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    int ok = pk_vk_buf_alloc(c, &g->b_enc_mel, (VkDeviceSize)Cc * P * M * sizeof(float), ssbo, 1) == 0
          && pk_vk_buf_alloc(c, &g->b_enc_s1u, (VkDeviceSize)cg * T1 * F1 * Csub, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_enc_s1d, (VkDeviceSize)cg * T1 * F1 * (Csub / 32u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_enc_s2,  (VkDeviceSize)cg * T2 * F2 * Csub * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_enc_s3,  (VkDeviceSize)cg * T3 * F3 * Csub * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_enc_s3u, (VkDeviceSize)Ac * out_n, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_enc_s3d, (VkDeviceSize)Ac * (out_n / 32u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_enc_au,  (VkDeviceSize)au_el, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_enc_ad,  (VkDeviceSize)((au_el / 32u) + 16u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_enc_ex,  (VkDeviceSize)Ac * D * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_enc_qkv, (VkDeviceSize)Ac * qkv_w * sizeof(float), ssbo, 0) == 0;
    if (!ok) { free_enc_ws(g); return -1; }

    c->vkResetDescriptorPool(c->dev, g->enc_dp, 0);
    g->ds_enc_conv0     = alloc_ds(c, g->enc_dp, c->pipes.qw_enc_ops.dsl);
    g->ds_enc_im2col1   = alloc_ds(c, g->enc_dp, c->pipes.qw_enc_ops.dsl);
    g->ds_enc_im2col2   = alloc_ds(c, g->enc_dp, c->pipes.qw_enc_ops.dsl);
    g->ds_enc_addpos    = alloc_ds(c, g->enc_dp, c->pipes.qw_enc_ops.dsl);
    g->ds_enc_ln        = alloc_ds(c, g->enc_dp, c->pipes.layernorm.dsl);
    g->ds_enc_qcast_s3  = alloc_ds(c, g->enc_dp, c->pipes.quant_cast.dsl);
    g->ds_enc_qcast_qkv = alloc_ds(c, g->enc_dp, c->pipes.quant_cast.dsl);
    g->ds_enc_qcast_ex  = alloc_ds(c, g->enc_dp, c->pipes.quant_cast.dsl);
    const pk_vk_pipe *enc_attn_p = c->pipes.qw_enc_attn_xmx.pipe
                                 ? &c->pipes.qw_enc_attn_xmx : &c->pipes.qw_enc_attn;
    g->ds_enc_attn      = alloc_ds(c, g->enc_dp, enc_attn_p->dsl);
    g->ds_enc_gemm_out_ex = alloc_ds(c, g->enc_dp, c->pipes.gemm_t2.dsl);
    g->ds_enc_gemm_proj2  = alloc_ds(c, g->enc_dp, c->pipes.gemm_t2.dsl);
    if (!g->ds_enc_conv0 || !g->ds_enc_im2col1 || !g->ds_enc_im2col2 || !g->ds_enc_addpos
        || !g->ds_enc_ln || !g->ds_enc_qcast_s3 || !g->ds_enc_qcast_qkv || !g->ds_enc_qcast_ex
        || !g->ds_enc_attn || !g->ds_enc_gemm_out_ex || !g->ds_enc_gemm_proj2) {
        free_enc_ws(g); return -1;
    }
    for (uint32_t bi = 0; bi < qm->n_wbufs; bi++) {
        g->ds_enc_gemm_s2[bi]  = alloc_ds(c, g->enc_dp, c->pipes.gemm_t2.dsl);
        g->ds_enc_gemm_s3[bi]  = alloc_ds(c, g->enc_dp, c->pipes.gemm_t2.dsl);
        g->ds_enc_gemm_ex[bi]  = alloc_ds(c, g->enc_dp, c->pipes.gemm_t2.dsl);
        g->ds_enc_gemm_qkv[bi] = alloc_ds(c, g->enc_dp, c->pipes.gemm_t2.dsl);
        if (!g->ds_enc_gemm_s2[bi] || !g->ds_enc_gemm_s3[bi]
            || !g->ds_enc_gemm_ex[bi] || !g->ds_enc_gemm_qkv[bi]) {
            free_enc_ws(g); return -1;
        }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_enc_au.buf, g->b_enc_ad.buf, g->b_enc_s2.buf };
          pk_vk_write_ds(c, g->ds_enc_gemm_s2[bi], 5, b); }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_enc_au.buf, g->b_enc_ad.buf, g->b_enc_s3.buf };
          pk_vk_write_ds(c, g->ds_enc_gemm_s3[bi], 5, b); }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_enc_au.buf, g->b_enc_ad.buf, g->b_enc_ex.buf };
          pk_vk_write_ds(c, g->ds_enc_gemm_ex[bi], 5, b); }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_enc_au.buf, g->b_enc_ad.buf, g->b_enc_qkv.buf };
          pk_vk_write_ds(c, g->ds_enc_gemm_qkv[bi], 5, b); }
    }
    { VkBuffer b[7] = { g->b_enc_mel.buf, g->b_enc_s1u.buf, g->b_enc_s1d.buf, qm->f_buf.buf,
                        g->b_enc_s1u.buf, g->b_enc_s1d.buf, g->b_enc_ex.buf };
      pk_vk_write_ds(c, g->ds_enc_conv0, 7, b); }
    { VkBuffer b[7] = { g->b_enc_s2.buf, g->b_enc_s1u.buf, g->b_enc_s1d.buf, qm->f_buf.buf,
                        g->b_enc_au.buf, g->b_enc_ad.buf, g->b_enc_ex.buf };
      pk_vk_write_ds(c, g->ds_enc_im2col1, 7, b); }
    { VkBuffer b[7] = { g->b_enc_s2.buf, g->b_enc_s1u.buf, g->b_enc_s1d.buf, qm->f_buf.buf,
                        g->b_enc_au.buf, g->b_enc_ad.buf, g->b_enc_ex.buf };
      pk_vk_write_ds(c, g->ds_enc_im2col2, 7, b); }
    { VkBuffer b[7] = { g->b_enc_s2.buf, g->b_enc_s1u.buf, g->b_enc_s1d.buf, qm->f_buf.buf,
                        g->b_enc_au.buf, g->b_enc_ad.buf, g->b_enc_ex.buf };
      pk_vk_write_ds(c, g->ds_enc_addpos, 7, b); }
    { VkBuffer b[5] = { g->b_enc_ex.buf, qm->f_buf.buf, g->b_enc_ex.buf, g->b_enc_au.buf, g->b_enc_ad.buf };
      pk_vk_write_ds(c, g->ds_enc_ln, 5, b); }
    { VkBuffer b[3] = { g->b_enc_s3.buf, g->b_enc_au.buf, g->b_enc_ad.buf };
      pk_vk_write_ds(c, g->ds_enc_qcast_s3, 3, b); }
    { VkBuffer b[3] = { g->b_enc_qkv.buf, g->b_enc_au.buf, g->b_enc_ad.buf };
      pk_vk_write_ds(c, g->ds_enc_qcast_qkv, 3, b); }
    { VkBuffer b[3] = { g->b_enc_ex.buf, g->b_enc_au.buf, g->b_enc_ad.buf };
      pk_vk_write_ds(c, g->ds_enc_qcast_ex, 3, b); }
    { VkBuffer b[3] = { g->b_enc_qkv.buf, g->b_enc_au.buf, g->b_enc_ad.buf };
      pk_vk_write_ds(c, g->ds_enc_attn, 3, b); }
    { VkBuffer b[5] = { qm->w_bufs[qm->enc_out.buf_idx].buf, qm->f_buf.buf,
                        g->b_enc_s3u.buf, g->b_enc_s3d.buf, g->b_enc_ex.buf };
      pk_vk_write_ds(c, g->ds_enc_gemm_out_ex, 5, b); }
    if (g->b_pf_audio.buf) {
        VkBuffer b[5] = { qm->w_bufs[qm->enc_proj2.buf_idx].buf, qm->f_buf.buf,
                          g->b_enc_au.buf, g->b_enc_ad.buf, g->b_pf_audio.buf };
        pk_vk_write_ds(c, g->ds_enc_gemm_proj2, 5, b);
        g->enc_audio_bound = g->b_pf_audio.buf;
    }

    g->enc_max_C = Cc;
    g->enc_max_A = Ac;
    return 0;
}

static void bind_pf_kv_ds(pk_vk_qwen *g) {
    pk_vk_ctx *c = g->c;
    const vk_qw_model *qm = g->qm;
    VkBuffer sk  = g->b_dec_sk.buf  ? g->b_dec_sk.buf  : g->b_pf_au.buf;
    VkBuffer sks = g->b_dec_sks.buf ? g->b_dec_sks.buf : g->b_pf_ad.buf;
    VkBuffer sv  = g->b_dec_sv.buf  ? g->b_dec_sv.buf  : g->b_pf_au.buf;
    VkBuffer svs = g->b_dec_svs.buf ? g->b_dec_svs.buf : g->b_pf_ad.buf;
    VkBuffer meta = g->b_dec_meta.buf ? g->b_dec_meta.buf : g->b_pf_prompt.buf;
    VkBuffer b[11] = { g->b_pf_q.buf, g->b_pf_k.buf, g->b_pf_v.buf,
                       sk, sks, sv, svs, qm->f_buf.buf,
                       g->b_pf_cos.buf, g->b_pf_sin.buf, meta };
    pk_vk_write_ds(c, g->ds_pf_kv_store, 11, b);
    g->pf_kv_gen = g->dec_gen;
}

static int ensure_pf_ws(pk_vk_qwen *g, uint32_t P, uint32_t A, uint32_t n_ts) {
    uint32_t Pc = P < 128u ? 128u : ((P + 127u) & ~127u);
    uint32_t Ac = A < 16u ? 16u : ((A + 31u) & ~31u);
    uint32_t tc = n_ts < 1u ? 1u : ((n_ts + 31u) & ~31u);
    if (Pc <= g->pf_max_P && Ac <= g->pf_max_A && tc <= g->pf_max_ts) {
        if (g->pf_kv_gen != g->dec_gen)
            bind_pf_kv_ds(g);
        return 0;
    }

    if (Pc < g->pf_max_P)  Pc = g->pf_max_P;
    if (Ac < g->pf_max_A)  Ac = g->pf_max_A;
    if (tc < g->pf_max_ts) tc = g->pf_max_ts;
    free_pf_ws(g);

    pk_vk_ctx         *c  = g->c;
    const vk_qw_model *qm = g->qm;
    const pk_qwenw    *w  = qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t Q = QH * HD, KV = KH * HD, lmR = qm->lm.R;

    size_t max_w = H;
    if (Q > max_w)   max_w = Q;
    if (Pff > max_w) max_w = Pff;
    size_t au_el = (size_t)Pc * max_w;
    if ((size_t)((tc + 127u) & ~127u) * H > au_el) au_el = (size_t)((tc + 127u) & ~127u) * H;

    const VkFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    int ok = pk_vk_buf_alloc(c, &g->b_pf_prompt, (VkDeviceSize)Pc * sizeof(uint32_t), ssbo, 1) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_aidx,   (VkDeviceSize)Pc * sizeof(uint32_t), ssbo, 1) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_audio,  (VkDeviceSize)Ac * H * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_h,      (VkDeviceSize)Pc * H * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_q,      (VkDeviceSize)Pc * Q * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_k,      (VkDeviceSize)Pc * KV * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_v,      (VkDeviceSize)Pc * KV * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_g,      (VkDeviceSize)Pc * Pff * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_u,      (VkDeviceSize)Pc * Pff * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_cos,    (VkDeviceSize)Pc * (HD / 2u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_sin,    (VkDeviceSize)Pc * (HD / 2u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_au,     (VkDeviceSize)au_el, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_ad,     (VkDeviceSize)((au_el / 32u) + 16u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_ts_idx, (VkDeviceSize)tc * sizeof(uint32_t), ssbo, 1) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_gather, (VkDeviceSize)tc * H * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_logits, (VkDeviceSize)tc * lmR * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_pf_pred,   (VkDeviceSize)tc * sizeof(uint32_t), ssbo, 1) == 0;
    if (!ok) { free_pf_ws(g); return -1; }

    c->vkResetDescriptorPool(c->dev, g->pf_dp, 0);
    g->ds_pf_embed      = alloc_ds(c, g->pf_dp, c->pipes.dec_embed.dsl);
    g->ds_pf_rms_h      = alloc_ds(c, g->pf_dp, c->pipes.layernorm.dsl);
    g->ds_pf_rms_gather = alloc_ds(c, g->pf_dp, c->pipes.layernorm.dsl);
    g->ds_pf_kv_store   = alloc_ds(c, g->pf_dp, c->pipes.dec_kv_store.dsl);
    const pk_vk_pipe *pf_attn_p = c->pipes.qw_prefill_attn_wmma.pipe
                                ? &c->pipes.qw_prefill_attn_wmma : &c->pipes.qw_prefill_attn;
    g->ds_pf_attn       = alloc_ds(c, g->pf_dp, pf_attn_p->dsl);
    g->ds_pf_swiglu     = alloc_ds(c, g->pf_dp, c->pipes.cohere_swiglu.dsl);
    g->ds_pf_gather     = alloc_ds(c, g->pf_dp, c->pipes.dec_util.dsl);
    g->ds_pf_lm_big     = alloc_ds(c, g->pf_dp, c->pipes.gemm_t2.dsl);
    g->ds_pf_lm_dec     = alloc_ds(c, g->pf_dp, c->pipes.dec_q8_gemm.dsl);
    g->ds_pf_argmax     = alloc_ds(c, g->pf_dp, c->pipes.dec_util.dsl);
    if (!g->ds_pf_embed || !g->ds_pf_rms_h || !g->ds_pf_rms_gather || !g->ds_pf_kv_store
        || !g->ds_pf_attn || !g->ds_pf_swiglu || !g->ds_pf_gather
        || !g->ds_pf_lm_big || !g->ds_pf_lm_dec || !g->ds_pf_argmax) {
        free_pf_ws(g); return -1;
    }

    for (uint32_t bi = 0; bi < qm->n_wbufs; bi++) {
        g->ds_pf_gemm_q[bi] = alloc_ds(c, g->pf_dp, c->pipes.gemm_t2.dsl);
        g->ds_pf_gemm_k[bi] = alloc_ds(c, g->pf_dp, c->pipes.gemm_t2.dsl);
        g->ds_pf_gemm_v[bi] = alloc_ds(c, g->pf_dp, c->pipes.gemm_t2.dsl);
        g->ds_pf_gemm_h[bi] = alloc_ds(c, g->pf_dp, c->pipes.gemm_t2.dsl);
        g->ds_pf_gemm_g[bi] = alloc_ds(c, g->pf_dp, c->pipes.gemm_t2.dsl);
        g->ds_pf_gemm_u[bi] = alloc_ds(c, g->pf_dp, c->pipes.gemm_t2.dsl);
        if (!g->ds_pf_gemm_q[bi] || !g->ds_pf_gemm_k[bi] || !g->ds_pf_gemm_v[bi]
            || !g->ds_pf_gemm_h[bi] || !g->ds_pf_gemm_g[bi] || !g->ds_pf_gemm_u[bi]) {
            free_pf_ws(g); return -1;
        }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_pf_au.buf, g->b_pf_ad.buf, g->b_pf_q.buf };
          pk_vk_write_ds(c, g->ds_pf_gemm_q[bi], 5, b); }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_pf_au.buf, g->b_pf_ad.buf, g->b_pf_k.buf };
          pk_vk_write_ds(c, g->ds_pf_gemm_k[bi], 5, b); }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_pf_au.buf, g->b_pf_ad.buf, g->b_pf_v.buf };
          pk_vk_write_ds(c, g->ds_pf_gemm_v[bi], 5, b); }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_pf_au.buf, g->b_pf_ad.buf, g->b_pf_h.buf };
          pk_vk_write_ds(c, g->ds_pf_gemm_h[bi], 5, b); }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_pf_au.buf, g->b_pf_ad.buf, g->b_pf_g.buf };
          pk_vk_write_ds(c, g->ds_pf_gemm_g[bi], 5, b); }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_pf_au.buf, g->b_pf_ad.buf, g->b_pf_u.buf };
          pk_vk_write_ds(c, g->ds_pf_gemm_u[bi], 5, b); }
    }

    { VkBuffer b[8] = { qm->w_bufs[qm->embed_buf_idx].buf, qm->f_buf.buf, g->b_pf_prompt.buf,
                        g->b_pf_aidx.buf, g->b_pf_audio.buf, g->b_pf_h.buf,
                        g->b_pf_cos.buf, g->b_pf_sin.buf };
      pk_vk_write_ds(c, g->ds_pf_embed, 8, b); }
    { VkBuffer b[5] = { g->b_pf_h.buf, qm->f_buf.buf, g->b_pf_h.buf, g->b_pf_au.buf, g->b_pf_ad.buf };
      pk_vk_write_ds(c, g->ds_pf_rms_h, 5, b); }
    { VkBuffer b[5] = { g->b_pf_gather.buf, qm->f_buf.buf, g->b_pf_gather.buf, g->b_pf_au.buf, g->b_pf_ad.buf };
      pk_vk_write_ds(c, g->ds_pf_rms_gather, 5, b); }
    bind_pf_kv_ds(g);
    { VkBuffer b[5] = { g->b_pf_q.buf, g->b_pf_k.buf, g->b_pf_v.buf, g->b_pf_au.buf, g->b_pf_ad.buf };
      pk_vk_write_ds(c, g->ds_pf_attn, 5, b); }
    { VkBuffer b[5] = { g->b_pf_g.buf, g->b_pf_u.buf, g->b_pf_q.buf, g->b_pf_au.buf, g->b_pf_ad.buf };
      pk_vk_write_ds(c, g->ds_pf_swiglu, 5, b); }
    { VkBuffer b[4] = { g->b_pf_h.buf, g->b_pf_ts_idx.buf, g->b_pf_gather.buf, g->b_pf_pred.buf };
      pk_vk_write_ds(c, g->ds_pf_gather, 4, b); }
    { VkBuffer b[5] = { qm->w_bufs[qm->lm.buf_idx].buf, qm->f_buf.buf,
                        g->b_pf_au.buf, g->b_pf_ad.buf, g->b_pf_logits.buf };
      pk_vk_write_ds(c, g->ds_pf_lm_big, 5, b);
      pk_vk_write_ds(c, g->ds_pf_lm_dec, 5, b); }
    { VkBuffer b[4] = { g->b_pf_logits.buf, g->b_pf_ts_idx.buf, g->b_pf_h.buf, g->b_pf_pred.buf };
      pk_vk_write_ds(c, g->ds_pf_argmax, 4, b); }

    g->pf_max_P = Pc;
    g->pf_max_A = Ac;
    g->pf_max_ts = tc;
    return 0;
}

/* ------------------------------------------- command recording helpers --- */

static void cmd_rms(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                    uint32_t T, uint32_t D, uint32_t w_off, float eps) {
    const pk_vk_pipe *p = &c->pipes.layernorm;
    pk_vk_pc_ln pc = { T, D, w_off, 0u, 1u | 4u, eps }; /* RMSNorm + PK_Q8 */
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, T, 1u, 1u);
}

static void cmd_ln(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                   uint32_t T, uint32_t D, uint32_t w_off, uint32_t b_off, float eps) {
    const pk_vk_pipe *p = &c->pipes.layernorm;
    pk_vk_pc_ln pc = { T, D, w_off, b_off, 1u, eps }; /* LayerNorm + PK_Q8 */
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, T, 1u, 1u);
}

static void cmd_qcast(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                      uint32_t T, uint32_t N, uint32_t act) {
    const pk_vk_pipe *p = &c->pipes.quant_cast;
    pk_vk_pc_qcast pc = { T, N, 0u, act };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, (T * (N / 32u) + 31u) / 32u, 1u, 1u);
}

static void cmd_swiglu(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds, uint32_t T, uint32_t Pff) {
    const pk_vk_pipe *p = &c->pipes.cohere_swiglu;
    pk_vk_pc_swiglu pc = { T, Pff, 1u, 1.0f };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, (T * (Pff / 32u) + 31u) / 32u, 1u, 1u);
}

static void cmd_gemm_big(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                         const vk_mat *mat, uint32_t T, uint32_t bias_off, uint32_t flags) {
    pk_vk_pc_gemm pc = { mat->R, mat->K, T, mat->R, mat->w_off, mat->ws_off, bias_off, flags | 32u };
    pk_vk_cmd_gemm(c, cmd, &c->pipes.gemm_t2, ds, &pc);
}

static void cmd_gemm_dec(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                         const vk_mat *mat, uint32_t T, uint32_t flags) {
    const pk_vk_pipe *p = &c->pipes.dec_q8_gemm;
    pk_vk_pc_gemm pc = { mat->R, mat->K, T, mat->R, mat->w_off, mat->ws_off, 0u, flags };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, mat->R / 16u, 1u, 1u);
}

static void cmd_qkv_dec(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                        const vk_mat *mq, const vk_mat *mk, const vk_mat *mv, uint32_t T) {
    const pk_vk_pipe *p = &c->pipes.dec_q8_qkv;
    pk_vk_pc_dec_qkv pc = { mq->R, mk->R, mv->R, mq->K, T,
                            mq->w_off, mq->ws_off, mk->w_off, mk->ws_off, mv->w_off, mv->ws_off };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, (mq->R + mk->R + mv->R) / 16u, 1u, 1u);
}

static void cmd_pair_dec(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                         const vk_mat *m0, const vk_mat *m1, uint32_t T) {
    const pk_vk_pipe *p = &c->pipes.dec_q8_pair;
    pk_vk_pc_dec_pair pc = { m0->R, m1->R, m0->K, T, m0->w_off, m0->ws_off, m1->w_off, m1->ws_off };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, (m0->R + m1->R) / 16u, 1u, 1u);
}

/* ----------------------------------------------------------- public API --- */

pk_vk_qwen *pk_vk_qwen_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!qwen_dec_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Qwen geometry not supported on Vulkan");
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
    if (mode == PK_GPU_MODE_AUTO && pk_vk_asr_never(&gi)) {
        if (info_out) *info_out = gi;
        return NULL;
    }
    pk_vk_ctx *c = pk_vk_acquire(mode, &gi);
    if (!c) {
        if (info_out) *info_out = gi;
        return NULL;
    }
    if (mode == PK_GPU_MODE_AUTO && !c->pinned_tier && c->is_unified
        && !(c->unified_flags & PK_VK_U_ASR)) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            if (!info_out->reason[0])
                snprintf(info_out->reason, sizeof info_out->reason,
                         "unified GPU below ASR auto-adoption threshold");
        }
        return NULL;
    }
    if (!c->has_dot4x8 || !c->has_subg_shuffle) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Qwen Vulkan backend requires dot4x8 and subgroup shuffle");
        }
        return NULL;
    }

    int want_enc = qwen_enc_supported(m);
    uint64_t dec_bytes = estimate_weight_bytes(m);
    uint64_t enc_bytes = want_enc ? (estimate_enc_weight_bytes(m) + 128ull * 1024ull * 1024ull) : 0ull;
    uint64_t need = dec_bytes + enc_bytes + 256ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_vk_avail_bytes(c) / 100ull) * 85ull;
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

    if (pk_vk_ensure_model_pipes(c, PK_VK_PIPES_QWEN, PK_VK_TIER_2_Q8_DOT4X8) != 0) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Qwen Vulkan pipeline compile failed");
        }
        return NULL;
    }
    snprintf(gi.tier, sizeof gi.tier, "%s", pk_vk_t2_label(c));
    gi.exact = c->exact_t2;

    vk_qw_model *qm = get_qw_model(c, m, want_enc);
    if (!qm) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Qwen Vulkan weight upload failed");
        }
        return NULL;
    }

    pk_vk_qwen *g = calloc(1, sizeof *g);
    if (!g) { put_qw_model(qm); return NULL; }
    g->c    = c;
    g->qm   = qm;
    g->info = gi;

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = c->qfam;

    uint32_t nw = qm->n_wbufs;
    VkDescriptorPoolSize dec_sz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (nw * 3u + 16u) * 12u };
    VkDescriptorPoolCreateInfo dec_dpci = {0};
    dec_dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dec_dpci.maxSets = nw * 3u + 16u;
    dec_dpci.poolSizeCount = 1;
    dec_dpci.pPoolSizes = &dec_sz;

    VkDescriptorPoolSize pf_sz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (nw * 6u + 16u) * 12u };
    VkDescriptorPoolCreateInfo pf_dpci = {0};
    pf_dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pf_dpci.maxSets = nw * 6u + 16u;
    pf_dpci.poolSizeCount = 1;
    pf_dpci.pPoolSizes = &pf_sz;

    VkDescriptorPoolSize enc_sz = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, (nw * 4u + 16u) * 8u };
    VkDescriptorPoolCreateInfo enc_dpci = {0};
    enc_dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    enc_dpci.maxSets = nw * 4u + 16u;
    enc_dpci.poolSizeCount = 1;
    enc_dpci.pPoolSizes = &enc_sz;

    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    if (c->vkCreateCommandPool(c->dev, &cpci, NULL, &g->cp) != VK_SUCCESS
        || c->vkCreateDescriptorPool(c->dev, &dec_dpci, NULL, &g->dec_dp) != VK_SUCCESS
        || c->vkCreateDescriptorPool(c->dev, &pf_dpci,  NULL, &g->pf_dp)  != VK_SUCCESS
        || c->vkCreateDescriptorPool(c->dev, &enc_dpci, NULL, &g->enc_dp) != VK_SUCCESS
        || c->vkCreateFence(c->dev, &fci, NULL, &g->fen) != VK_SUCCESS) {
        pk_vk_qwen_free(g);
        return NULL;
    }

    VkCommandBuffer cbs[QW_DEC_MAX_BATCH + 2u];
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = g->cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = QW_DEC_MAX_BATCH + 2u;
    if (c->vkAllocateCommandBuffers(c->dev, &cbai, cbs) != VK_SUCCESS) {
        pk_vk_qwen_free(g);
        return NULL;
    }
    g->cmd = cbs[0];
    for (uint32_t i = 0; i <= QW_DEC_MAX_BATCH; i++)
        g->dec_cmds[i] = cbs[1u + i];

    if (info_out) *info_out = g->info;
    return g;
}

void pk_vk_qwen_free(pk_vk_qwen *g) {
    if (!g) return;
    pk_vk_ctx *c = g->c;
    if (c && c->dev) {
        free_dec_ws(g);
        free_enc_ws(g);
        free_pf_ws(g);
        if (!c->lost) {
            if (g->fen)    c->vkDestroyFence(c->dev, g->fen, NULL);
            if (g->enc_dp) c->vkDestroyDescriptorPool(c->dev, g->enc_dp, NULL);
            if (g->pf_dp)  c->vkDestroyDescriptorPool(c->dev, g->pf_dp, NULL);
            if (g->dec_dp) c->vkDestroyDescriptorPool(c->dev, g->dec_dp, NULL);
            if (g->cp)     c->vkDestroyCommandPool(c->dev, g->cp, NULL);
        }
    }
    free(g->h_aidx);
    put_qw_model(g->qm);
    free(g);
}

int pk_vk_qwen_info(const pk_vk_qwen *g, pk_gpu_info *out) {
    return g && pk_vk_context_info(g->c, &g->info, out);
}

int pk_vk_qwen_has_encoder(const pk_vk_qwen *g) {
    return g && g->qm && g->qm->has_enc && !g->c->lost;
}

/* ------------------------------------------- decode KV setup & steps --- */

int pk_vk_qwen_decode_setup(pk_vk_qwen *g, uint32_t n_slots, uint32_t max_tokens) {
    if (!g || g->c->lost || n_slots == 0 || n_slots > QW_DEC_MAX_BATCH || max_tokens == 0)
        return -1;
    uint32_t mt = (max_tokens + 31u) & ~31u;
    if (mt < 64u) mt = 64u;
    if (n_slots <= g->dec_slots && mt <= g->dec_max_tokens)
        return 0;

    uint32_t sc = n_slots > g->dec_slots ? n_slots : g->dec_slots;
    if (mt < g->dec_max_tokens) mt = g->dec_max_tokens;
    free_dec_ws(g);

    pk_vk_ctx         *c  = g->c;
    const vk_qw_model *qm = g->qm;
    const pk_qwenw    *w  = qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t Q = QH * HD, KV = KH * HD, DL = w->dec_layers, lmR = qm->lm.R;

    size_t sk_q_bytes = (size_t)sc * DL * KH * mt * HD;
    size_t sk_s_bytes = (size_t)sc * DL * KH * mt * 4u * sizeof(float);
    size_t part_bytes = (size_t)QW_DEC_MAX_BATCH * QH * QW_DEC_MAX_SPLITS * 130u * sizeof(float);
    size_t max_w = H;
    if (Q > max_w)   max_w = Q;
    if (Pff > max_w) max_w = Pff;
    size_t au_el = (size_t)QW_DEC_MAX_BATCH * max_w;

    if (c->max_ssbo_range > 0 && (sk_q_bytes > c->max_ssbo_range || sk_s_bytes > c->max_ssbo_range))
        return -1;
    uint64_t need = 2ull * (sk_q_bytes + sk_s_bytes) + part_bytes
                  + (size_t)QW_DEC_MAX_BATCH * (H + 2u * Q + 2u * KV + 2u * Pff + lmR + HD) * sizeof(float)
                  + au_el + (au_el / 32u) * sizeof(float) + 64ull * 1024ull * 1024ull;
    if (need > (pk_vk_avail_bytes(c) / 100ull) * 85ull)
        return -1;

    const VkFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    int ok = pk_vk_buf_alloc(c, &g->b_dec_meta,   (VkDeviceSize)QW_META_UINTS * sizeof(uint32_t), ssbo, 1) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_h,      (VkDeviceSize)QW_DEC_MAX_BATCH * H * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_q,      (VkDeviceSize)QW_DEC_MAX_BATCH * Q * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_k,      (VkDeviceSize)QW_DEC_MAX_BATCH * KV * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_v,      (VkDeviceSize)QW_DEC_MAX_BATCH * KV * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_o,      (VkDeviceSize)QW_DEC_MAX_BATCH * Q * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_g,      (VkDeviceSize)QW_DEC_MAX_BATCH * Pff * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_u,      (VkDeviceSize)QW_DEC_MAX_BATCH * Pff * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_cos,    (VkDeviceSize)QW_DEC_MAX_BATCH * (HD / 2u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_sin,    (VkDeviceSize)QW_DEC_MAX_BATCH * (HD / 2u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_au,     (VkDeviceSize)au_el, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_ad,     (VkDeviceSize)((au_el / 32u) + 16u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_logits, (VkDeviceSize)QW_DEC_MAX_BATCH * lmR * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_sk,     (VkDeviceSize)sk_q_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_sks,    (VkDeviceSize)sk_s_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_sv,     (VkDeviceSize)sk_q_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_svs,    (VkDeviceSize)sk_s_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_part,   (VkDeviceSize)part_bytes, ssbo, 0) == 0;
    if (!ok) { free_dec_ws(g); return -1; }

    c->vkResetDescriptorPool(c->dev, g->dec_dp, 0);
    g->ds_dec_embed    = alloc_ds(c, g->dec_dp, c->pipes.dec_embed.dsl);
    g->ds_dec_rms      = alloc_ds(c, g->dec_dp, c->pipes.layernorm.dsl);
    g->ds_dec_kv_store = alloc_ds(c, g->dec_dp, c->pipes.dec_kv_store.dsl);
    g->ds_dec_attn     = alloc_ds(c, g->dec_dp, c->pipes.dec_attn_q8.dsl);
    g->ds_dec_reduce   = alloc_ds(c, g->dec_dp, c->pipes.dec_attn_reduce.dsl);
    g->ds_dec_swiglu   = alloc_ds(c, g->dec_dp, c->pipes.cohere_swiglu.dsl);
    g->ds_dec_lm       = alloc_ds(c, g->dec_dp, c->pipes.dec_q8_gemm.dsl);
    g->ds_dec_argmax   = alloc_ds(c, g->dec_dp, c->pipes.dec_util.dsl);
    if (!g->ds_dec_embed || !g->ds_dec_rms || !g->ds_dec_kv_store || !g->ds_dec_attn
        || !g->ds_dec_reduce || !g->ds_dec_swiglu || !g->ds_dec_lm || !g->ds_dec_argmax) {
        free_dec_ws(g); return -1;
    }
    for (uint32_t bi = 0; bi < qm->n_wbufs; bi++) {
        g->ds_dec_qkv[bi]    = alloc_ds(c, g->dec_dp, c->pipes.dec_q8_qkv.dsl);
        g->ds_dec_gemm_h[bi] = alloc_ds(c, g->dec_dp, c->pipes.dec_q8_gemm.dsl);
        g->ds_dec_pair[bi]   = alloc_ds(c, g->dec_dp, c->pipes.dec_q8_pair.dsl);
        if (!g->ds_dec_qkv[bi] || !g->ds_dec_gemm_h[bi] || !g->ds_dec_pair[bi]) {
            free_dec_ws(g); return -1;
        }
        { VkBuffer b[7] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_dec_au.buf, g->b_dec_ad.buf,
                            g->b_dec_q.buf, g->b_dec_k.buf, g->b_dec_v.buf };
          pk_vk_write_ds(c, g->ds_dec_qkv[bi], 7, b); }
        { VkBuffer b[5] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_h.buf };
          pk_vk_write_ds(c, g->ds_dec_gemm_h[bi], 5, b); }
        { VkBuffer b[6] = { qm->w_bufs[bi].buf, qm->f_buf.buf, g->b_dec_au.buf, g->b_dec_ad.buf,
                            g->b_dec_g.buf, g->b_dec_u.buf };
          pk_vk_write_ds(c, g->ds_dec_pair[bi], 6, b); }
    }
    { VkBuffer b[8] = { qm->w_bufs[qm->embed_buf_idx].buf, qm->f_buf.buf, g->b_dec_meta.buf,
                        g->b_dec_meta.buf, g->b_dec_h.buf, g->b_dec_h.buf,
                        g->b_dec_cos.buf, g->b_dec_sin.buf };
      pk_vk_write_ds(c, g->ds_dec_embed, 8, b); }
    { VkBuffer b[5] = { g->b_dec_h.buf, qm->f_buf.buf, g->b_dec_h.buf, g->b_dec_au.buf, g->b_dec_ad.buf };
      pk_vk_write_ds(c, g->ds_dec_rms, 5, b); }
    { VkBuffer b[11] = { g->b_dec_q.buf, g->b_dec_k.buf, g->b_dec_v.buf,
                         g->b_dec_sk.buf, g->b_dec_sks.buf, g->b_dec_sv.buf, g->b_dec_svs.buf,
                         qm->f_buf.buf, g->b_dec_cos.buf, g->b_dec_sin.buf, g->b_dec_meta.buf };
      pk_vk_write_ds(c, g->ds_dec_kv_store, 11, b); }
    { VkBuffer b[9] = { g->b_dec_q.buf, g->b_dec_sk.buf, g->b_dec_sks.buf,
                        g->b_dec_sv.buf, g->b_dec_svs.buf, g->b_dec_part.buf,
                        g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_meta.buf };
      pk_vk_write_ds(c, g->ds_dec_attn, 9, b); }
    { VkBuffer b[3] = { g->b_dec_part.buf, g->b_dec_au.buf, g->b_dec_ad.buf };
      pk_vk_write_ds(c, g->ds_dec_reduce, 3, b); }
    { VkBuffer b[5] = { g->b_dec_g.buf, g->b_dec_u.buf, g->b_dec_o.buf, g->b_dec_au.buf, g->b_dec_ad.buf };
      pk_vk_write_ds(c, g->ds_dec_swiglu, 5, b); }
    { VkBuffer b[5] = { qm->w_bufs[qm->lm.buf_idx].buf, qm->f_buf.buf,
                        g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_logits.buf };
      pk_vk_write_ds(c, g->ds_dec_lm, 5, b); }
    { VkBuffer b[4] = { g->b_dec_logits.buf, g->b_dec_meta.buf, g->b_dec_part.buf, g->b_dec_meta.buf };
      pk_vk_write_ds(c, g->ds_dec_argmax, 4, b); }

    g->dec_slots = sc;
    g->dec_max_tokens = mt;
    g->dec_gen++;
    if (g->pf_max_P > 0) bind_pf_kv_ds(g);
    return 0;
}

static int record_dec_step_cmd(pk_vk_qwen *g, uint32_t n_run) {
    pk_vk_ctx         *c  = g->c;
    const vk_qw_model *qm = g->qm;
    const pk_qwenw    *w  = qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t DL = w->dec_layers, MT = g->dec_max_tokens;
    const float eps = w->rms_eps, scale = 1.0f / sqrtf((float)HD);

    VkCommandBuffer cmd = g->dec_cmds[n_run];
    c->vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL };
    c->vkBeginCommandBuffer(cmd, &bi);

    /* Embed step + RoPE cos/sin */
    {
        const pk_vk_pipe *p = &c->pipes.dec_embed;
        pk_vk_pc_dec_embed pc = { n_run, H, HD, 0u, qm->embed_w_off, qm->embed_ws_off,
                                  qm->rope_off, (uint32_t)qm->embed_f32 };
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_embed, 0, NULL);
        c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        c->vkCmdDispatch(cmd, n_run, 1u, 1u);
    }
    pk_vk_barrier_compute(c, cmd);

    uint32_t base_wg  = QH * n_run;
    uint32_t n_splits = (base_wg < 64u) ? ((64u + base_wg - 1u) / base_wg) : 1u;
    if (n_splits > QW_DEC_MAX_SPLITS) n_splits = QW_DEC_MAX_SPLITS;

    for (uint32_t l = 0; l < DL; l++) {
        const vk_qw_dec_layer *L = &qm->layers[l];

        cmd_rms(c, cmd, g->ds_dec_rms, n_run, H, L->in_n, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_qkv_dec(c, cmd, g->ds_dec_qkv[L->q.buf_idx], &L->q, &L->k, &L->v, n_run);
        pk_vk_barrier_compute(c, cmd);

        {
            const pk_vk_pipe *p = &c->pipes.dec_kv_store;
            pk_vk_pc_dec_kv pc = { 0u, n_run, 0u, l, DL, QH, KH, MT, 0u, L->qn, L->kn, 0u, eps };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_kv_store, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH + KH, n_run, 1u);
        }
        pk_vk_barrier_compute(c, cmd);

        {
            const pk_vk_pipe *p = &c->pipes.dec_attn_q8;
            pk_vk_pc_dec_attn pc = { l, DL, QH, KH, MT, n_splits, 0u, scale };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_attn, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH, n_run, n_splits);
        }
        pk_vk_barrier_compute(c, cmd);

        if (n_splits > 1u) {
            const pk_vk_pipe *p = &c->pipes.dec_attn_reduce;
            pk_vk_pc_dec_red pc = { QH, n_splits };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_reduce, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH, n_run, 1u);
            pk_vk_barrier_compute(c, cmd);
        }

        cmd_gemm_dec(c, cmd, g->ds_dec_gemm_h[L->o.buf_idx], &L->o, n_run, 2u);
        pk_vk_barrier_compute(c, cmd);

        cmd_rms(c, cmd, g->ds_dec_rms, n_run, H, L->post_n, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_pair_dec(c, cmd, g->ds_dec_pair[L->gate.buf_idx], &L->gate, &L->up, n_run);
        pk_vk_barrier_compute(c, cmd);
        cmd_swiglu(c, cmd, g->ds_dec_swiglu, n_run, Pff);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_dec(c, cmd, g->ds_dec_gemm_h[L->down.buf_idx], &L->down, n_run, 2u);
        pk_vk_barrier_compute(c, cmd);
    }

    cmd_rms(c, cmd, g->ds_dec_rms, n_run, H, qm->norm_off, eps);
    pk_vk_barrier_compute(c, cmd);
    cmd_gemm_dec(c, cmd, g->ds_dec_lm, &qm->lm, n_run, 0u);
    pk_vk_barrier_compute(c, cmd);
    {
        const pk_vk_pipe *p = &c->pipes.dec_util;
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_argmax, 0, NULL);
        if (w->n_classes > 16384u) {
            const uint32_t S = 16u;
            pk_vk_pc_dec_util pc3 = { 3u, n_run, qm->lm.R, w->n_classes, S, 0u };
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc3, &pc3);
            c->vkCmdDispatch(cmd, S, n_run, 1u);
            pk_vk_barrier_compute(c, cmd);
            pk_vk_pc_dec_util pc4 = { 4u, n_run, S, 0u, 48u, 0u };
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc4, &pc4);
            c->vkCmdDispatch(cmd, n_run, 1u, 1u);
        } else {
            pk_vk_pc_dec_util pc = { 0u, n_run, qm->lm.R, w->n_classes, 48u, 0u };
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, n_run, 1u, 1u);
        }
    }
    pk_vk_barrier_compute_to_host(c, cmd);
    if (pk_vk_cmd_done(c, cmd) != 0)
        return -1;
    c->vkEndCommandBuffer(cmd);
    g->dec_recorded[n_run] = 1;
    return 0;
}

int pk_vk_qwen_decode_step(pk_vk_qwen *g, uint32_t n_run, const uint32_t *slots,
                           const uint32_t *in_toks, const uint32_t *pos, uint32_t *out_toks) {
    if (!g || g->c->lost || !slots || !in_toks || !pos || !out_toks)
        return -1;
    if (n_run == 0 || n_run > QW_DEC_MAX_BATCH || n_run > g->dec_slots)
        return -1;

    pk_vk_ctx *c = g->c;
    uint32_t *meta = (uint32_t *)g->b_dec_meta.mapped;
    for (uint32_t i = 0; i < n_run; i++) {
        if (slots[i] >= g->dec_slots || pos[i] >= g->dec_max_tokens)
            return -1;
        meta[0u  + i] = slots[i];
        meta[16u + i] = in_toks[i];
        meta[32u + i] = pos[i];
    }
    if (!g->b_dec_meta.coherent && c->vkFlushMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_dec_meta.mem, 0, VK_WHOLE_SIZE };
        c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
    }

    if (!g->dec_recorded[n_run]) {
        if (record_dec_step_cmd(g, n_run) != 0)
            return -1;
    }
    if (pk_vk_submit_done(c, g->dec_cmds[n_run], g->fen) != 0)
        return -1;

    if (!g->b_dec_meta.coherent && c->vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_dec_meta.mem, 0, VK_WHOLE_SIZE };
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    }
    memcpy(out_toks, meta + 48u, (size_t)n_run * sizeof(uint32_t));
    return 0;
}

/* ------------------------------------------- audio encoder & prefill --- */

static inline uint32_t enc_audio_tokens(uint32_t T) {
    uint32_t r = (T % 100u + 1u) / 2u;
    r = (r + 1u) / 2u;
    r = (r + 1u) / 2u;
    return r + (T / 100u) * 13u;
}

static int run_audio_encoder(pk_vk_qwen *g, const float *mel, uint32_t T, uint32_t C, double *enc_sec_out) {
    pk_vk_ctx         *c  = g->c;
    const vk_qw_model *qm = g->qm;
    const pk_model    *m  = qm->m;
    const pk_qwenw    *w  = m->qwen;
    const uint32_t Csub = w->sub_channels, M = m->n_mels, P = w->chunk_mels;
    const uint32_t D = w->enc_d, FF = w->enc_ff, H = w->enc_heads, W = w->window;
    const uint32_t F1 = (M + 1u) / 2u, F2 = (F1 + 1u) / 2u, F3 = (F2 + 1u) / 2u;
    const uint32_t T1 = (P + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    const uint32_t out_n = F3 * Csub, nb_c = Csub / 32u;
    const uint32_t A = enc_audio_tokens(T);
    const float eps = w->ln_eps, scale = 1.0f / sqrtf(64.0f);

    const double t0 = enc_sec_out ? pk_os_now() : 0.0;
    memcpy(g->b_enc_mel.mapped, mel, (size_t)C * P * M * sizeof(float));
    if (!g->b_enc_mel.coherent && c->vkFlushMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_enc_mel.mem, 0, VK_WHOLE_SIZE };
        c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
    }
    if (A == 0) {
        if (enc_sec_out) *enc_sec_out = 0.0;
        return 0;
    }

    VkCommandBuffer cmd = g->cmd;
    c->vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
    c->vkBeginCommandBuffer(cmd, &bi);

    uint32_t at = 0u;
    for (uint32_t c0 = 0u; c0 < C; c0 += QW_ENC_CG) {
        uint32_t cg = (C - c0 < QW_ENC_CG) ? (C - c0) : QW_ENC_CG;
        uint32_t n_frames = (c0 + cg < C) ? (cg * T3) : (A - at);

        /* conv0 + bias + GELU + fused PK_Q8 */
        {
            const pk_vk_pipe *p = &c->pipes.qw_enc_ops;
            pk_vk_pc_qw_enc_ops pc = { 0u, cg, P, M, Csub, c0 * P * M, qm->enc_conv0_w, qm->enc_conv0_b };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_enc_conv0, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, (Csub + 127u) / 128u, F1, cg * ((T1 + 3u) / 4u));
        }
        pk_vk_barrier_compute(c, cmd);

        /* im2col_copy_q8 -> conv1 GEMM (bias + GELU) -> s2 */
        {
            const pk_vk_pipe *p = &c->pipes.qw_enc_ops;
            pk_vk_pc_qw_enc_ops pc = { 1u, cg, T1, F1, Csub, 0u, 0u, 0u };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_enc_im2col1, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, 9u * ((nb_c + 15u) / 16u), F2, cg * T2);
        }
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_big(c, cmd, g->ds_enc_gemm_s2[qm->enc_conv1.buf_idx],
                     &qm->enc_conv1, cg * T2 * F2, qm->enc_conv1_b, 1u | 16u);
        pk_vk_barrier_compute(c, cmd);

        /* im2col_q8 -> conv2 GEMM (bias) -> s3 -> GELU+Q8 -> copy into s3u/s3d[at..] */
        {
            const pk_vk_pipe *p = &c->pipes.qw_enc_ops;
            pk_vk_pc_qw_enc_ops pc = { 2u, cg, T2, F2, Csub, 0u, 0u, 0u };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_enc_im2col2, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, 9u * ((nb_c + 15u) / 16u), F3, cg * T3);
        }
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_big(c, cmd, g->ds_enc_gemm_s3[qm->enc_conv2.buf_idx],
                     &qm->enc_conv2, cg * T3 * F3, qm->enc_conv2_b, 1u);
        pk_vk_barrier_compute(c, cmd);

        if (n_frames > 0u) {
            cmd_qcast(c, cmd, g->ds_enc_qcast_s3, n_frames, out_n, 3u);
            pk_vk_barrier_compute_to_xfer(c, cmd);
            VkBufferCopy ru = { 0, (VkDeviceSize)at * out_n, (VkDeviceSize)n_frames * out_n };
            VkBufferCopy rd = { 0, (VkDeviceSize)at * (out_n / 32u) * sizeof(float),
                                   (VkDeviceSize)n_frames * (out_n / 32u) * sizeof(float) };
            c->vkCmdCopyBuffer(cmd, g->b_enc_au.buf, g->b_enc_s3u.buf, 1, &ru);
            c->vkCmdCopyBuffer(cmd, g->b_enc_ad.buf, g->b_enc_s3d.buf, 1, &rd);
            pk_vk_barrier_xfer_to_compute(c, cmd);
        }
        at += n_frames;
    }

    /* out projection + sinusoidal pos add */
    cmd_gemm_big(c, cmd, g->ds_enc_gemm_out_ex, &qm->enc_out, A, 0u, 0u);
    pk_vk_barrier_compute(c, cmd);
    {
        const pk_vk_pipe *p = &c->pipes.qw_enc_ops;
        pk_vk_pc_qw_enc_ops pc = { 3u, A, D, T3, 0u, 0u, qm->enc_pos, 0u };
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_enc_addpos, 0, NULL);
        c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        c->vkCmdDispatch(cmd, A, 1u, 1u);
    }
    pk_vk_barrier_compute(c, cmd);

    /* ViT encoder stack */
    for (uint32_t l = 0; l < qm->enc_n_layers; l++) {
        const vk_qw_enc_layer *L = &qm->enc_layers[l];
        cmd_ln(c, cmd, g->ds_enc_ln, A, D, L->n1w, L->n1b, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_big(c, cmd, g->ds_enc_gemm_qkv[L->qkv.buf_idx], &L->qkv, A, L->qkv_b, 1u);
        pk_vk_barrier_compute(c, cmd);
        {
            const pk_vk_pipe *p = c->pipes.qw_enc_attn_xmx.pipe
                                ? &c->pipes.qw_enc_attn_xmx : &c->pipes.qw_enc_attn;
            pk_vk_pc_qw_enc_attn pc = { A, D, W, scale };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_enc_attn, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, H, (W + 31u) / 32u, (A + W - 1u) / W);
        }
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_big(c, cmd, g->ds_enc_gemm_ex[L->o.buf_idx], &L->o, A, L->ob, 1u | 2u);
        pk_vk_barrier_compute(c, cmd);

        cmd_ln(c, cmd, g->ds_enc_ln, A, D, L->n2w, L->n2b, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_big(c, cmd, g->ds_enc_gemm_qkv[L->fc1.buf_idx], &L->fc1, A, L->fc1b, 1u);
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_enc_qcast_qkv, A, FF, 3u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_big(c, cmd, g->ds_enc_gemm_ex[L->fc2.buf_idx], &L->fc2, A, L->fc2b, 1u | 2u);
        pk_vk_barrier_compute(c, cmd);
    }

    /* Post-LN + 2-layer GELU projector -> directly into g->b_pf_audio! */
    cmd_ln(c, cmd, g->ds_enc_ln, A, D, qm->enc_post_w, qm->enc_post_b, eps);
    pk_vk_barrier_compute(c, cmd);
    cmd_gemm_big(c, cmd, g->ds_enc_gemm_ex[qm->enc_proj1.buf_idx], &qm->enc_proj1, A, qm->enc_proj1_b, 1u);
    pk_vk_barrier_compute(c, cmd);
    cmd_qcast(c, cmd, g->ds_enc_qcast_ex, A, D, 3u);
    pk_vk_barrier_compute(c, cmd);
    cmd_gemm_big(c, cmd, g->ds_enc_gemm_proj2, &qm->enc_proj2, A, qm->enc_proj2_b, 1u);
    if (pk_vk_cmd_done(c, cmd) != 0)
        return -1;
    c->vkEndCommandBuffer(cmd);

    if (pk_vk_submit_done(c, cmd, g->fen) != 0)
        return -1;
    if (enc_sec_out) *enc_sec_out = pk_os_now() - t0;
    return 0;
}

static int run_prefill_and_head(pk_vk_qwen *g, uint32_t slot,
                                const uint32_t *prompt, uint32_t P,
                                const float *audio, uint32_t A, int store_kv,
                                const uint32_t *ts_pos, uint32_t n_ts,
                                uint32_t *pred_out) {
    pk_vk_ctx         *c  = g->c;
    const vk_qw_model *qm = g->qm;
    const pk_qwenw    *w  = qm->m->qwen;
    const uint32_t H = w->H, Pff = w->P, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t DL = w->dec_layers, MT = store_kv ? g->dec_max_tokens : 0u;
    const float eps = w->rms_eps, scale = 1.0f / sqrtf((float)HD);

    if (P > g->h_aidx_cap) {
        uint32_t *na = malloc((size_t)P * sizeof *na);
        if (!na) return -1;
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

    memcpy(g->b_pf_prompt.mapped, prompt,    (size_t)P * sizeof(uint32_t));
    memcpy(g->b_pf_aidx.mapped,   g->h_aidx, (size_t)P * sizeof(uint32_t));
    memcpy(g->b_pf_ts_idx.mapped, ts_pos,    (size_t)n_ts * sizeof(uint32_t));
    if (!g->b_pf_prompt.coherent && c->vkFlushMappedMemoryRanges) {
        VkMappedMemoryRange rs[3] = {
            { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_pf_prompt.mem, 0, VK_WHOLE_SIZE },
            { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_pf_aidx.mem,   0, VK_WHOLE_SIZE },
            { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_pf_ts_idx.mem, 0, VK_WHOLE_SIZE }
        };
        c->vkFlushMappedMemoryRanges(c->dev, 3, rs);
    }
    if (A > 0 && audio) {
        if (pk_vk_buf_upload(c, &g->b_pf_audio, audio, (VkDeviceSize)A * H * sizeof(float), 0) != 0)
            return -1;
    }

    VkCommandBuffer cmd = g->cmd;
    c->vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
    c->vkBeginCommandBuffer(cmd, &bi);

    /* Embed prompt + splice audio + RoPE cos/sin */
    {
        const pk_vk_pipe *p = &c->pipes.dec_embed;
        pk_vk_pc_dec_embed pc = { P, H, HD, 0u, qm->embed_w_off, qm->embed_ws_off,
                                  qm->rope_off, (uint32_t)qm->embed_f32 | 2u };
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_pf_embed, 0, NULL);
        c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        c->vkCmdDispatch(cmd, P, 1u, 1u);
    }
    pk_vk_barrier_compute(c, cmd);

    for (uint32_t l = 0; l < DL; l++) {
        const vk_qw_dec_layer *L = &qm->layers[l];

        cmd_rms(c, cmd, g->ds_pf_rms_h, P, H, L->in_n, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_big(c, cmd, g->ds_pf_gemm_q[L->q.buf_idx], &L->q, P, 0u, 0u);
        cmd_gemm_big(c, cmd, g->ds_pf_gemm_k[L->k.buf_idx], &L->k, P, 0u, 0u);
        cmd_gemm_big(c, cmd, g->ds_pf_gemm_v[L->v.buf_idx], &L->v, P, 0u, 0u);
        pk_vk_barrier_compute(c, cmd);

        {
            const pk_vk_pipe *p = &c->pipes.dec_kv_store;
            pk_vk_pc_dec_kv pc = { 1u, P, slot, l, DL, QH, KH, MT, 0u, L->qn, L->kn,
                                   store_kv ? 1u : 0u, eps };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_pf_kv_store, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH + KH, P, 1u);
        }
        pk_vk_barrier_compute(c, cmd);

        {
            const pk_vk_pipe *p = c->pipes.qw_prefill_attn_wmma.pipe
                                ? &c->pipes.qw_prefill_attn_wmma : &c->pipes.qw_prefill_attn;
            pk_vk_pc_pf_attn pc = { P, QH, KH, scale };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_pf_attn, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH, (P + 31u) / 32u, 1u);
        }
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_big(c, cmd, g->ds_pf_gemm_h[L->o.buf_idx], &L->o, P, 0u, 2u);
        pk_vk_barrier_compute(c, cmd);

        cmd_rms(c, cmd, g->ds_pf_rms_h, P, H, L->post_n, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_big(c, cmd, g->ds_pf_gemm_g[L->gate.buf_idx], &L->gate, P, 0u, 0u);
        cmd_gemm_big(c, cmd, g->ds_pf_gemm_u[L->up.buf_idx],   &L->up,   P, 0u, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_swiglu(c, cmd, g->ds_pf_swiglu, P, Pff);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_big(c, cmd, g->ds_pf_gemm_h[L->down.buf_idx], &L->down, P, 0u, 2u);
        pk_vk_barrier_compute(c, cmd);
    }

    /* Gather requested row(s) -> final RMSNorm -> lm_head -> strided argmax */
    {
        const pk_vk_pipe *p = &c->pipes.dec_util;
        pk_vk_pc_dec_util pc = { 1u, n_ts, H, 0u, 0u, 0u };
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_pf_gather, 0, NULL);
        c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        c->vkCmdDispatch(cmd, n_ts, 1u, 1u);
    }
    pk_vk_barrier_compute(c, cmd);
    cmd_rms(c, cmd, g->ds_pf_rms_gather, n_ts, H, qm->norm_off, eps);
    pk_vk_barrier_compute(c, cmd);
    if (n_ts <= QW_DEC_MAX_BATCH)
        cmd_gemm_dec(c, cmd, g->ds_pf_lm_dec, &qm->lm, n_ts, 0u);
    else
        cmd_gemm_big(c, cmd, g->ds_pf_lm_big, &qm->lm, n_ts, 0u, 0u);
    pk_vk_barrier_compute(c, cmd);
    {
        const pk_vk_pipe *p = &c->pipes.dec_util;
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_pf_argmax, 0, NULL);
        if (w->n_classes > 16384u && n_ts < 32u) {
            const uint32_t S = 16u;
            pk_vk_pc_dec_util pc3 = { 3u, n_ts, qm->lm.R, w->n_classes, S, 0u };
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc3, &pc3);
            c->vkCmdDispatch(cmd, S, n_ts, 1u);
            pk_vk_barrier_compute(c, cmd);
            pk_vk_pc_dec_util pc4 = { 4u, n_ts, S, 0u, 0u, 0u };
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc4, &pc4);
            c->vkCmdDispatch(cmd, n_ts, 1u, 1u);
        } else {
            pk_vk_pc_dec_util pc = { 0u, n_ts, qm->lm.R, w->n_classes, 0u, 0u };
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, n_ts, 1u, 1u);
        }
    }
    pk_vk_barrier_compute_to_host(c, cmd);
    if (pk_vk_cmd_done(c, cmd) != 0)
        return -1;
    c->vkEndCommandBuffer(cmd);

    if (pk_vk_submit_done(c, cmd, g->fen) != 0)
        return -1;

    if (!g->b_pf_pred.coherent && c->vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_pf_pred.mem, 0, VK_WHOLE_SIZE };
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    }
    memcpy(pred_out, g->b_pf_pred.mapped, (size_t)n_ts * sizeof(uint32_t));
    return 0;
}

int pk_vk_qwen_prefill(pk_vk_qwen *g, uint32_t slot,
                       const uint32_t *prompt, uint32_t P,
                       const float *audio, uint32_t A,
                       uint32_t *first_tok_out) {
    if (!g || g->c->lost || !prompt || !first_tok_out || P == 0)
        return -1;
    if (slot >= g->dec_slots || P > g->dec_max_tokens)
        return -1;
    if (ensure_pf_ws(g, P, A, 1u) != 0)
        return -1;
    uint32_t last = P - 1u;
    return run_prefill_and_head(g, slot, prompt, P, audio, A, 1, &last, 1u, first_tok_out);
}

int pk_vk_qwen_encode_prefill(pk_vk_qwen *g, uint32_t slot,
                              const float *mel, uint32_t T, uint32_t C,
                              const uint32_t *prompt, uint32_t P,
                              uint32_t *first_tok_out, double *enc_sec_out) {
    if (!g || g->c->lost || !g->qm->has_enc
        || !mel || T == 0 || C == 0 || !prompt || !first_tok_out || P == 0)
        return -1;
    if (T > C * g->qm->m->qwen->chunk_mels || slot >= g->dec_slots || P > g->dec_max_tokens)
        return -1;
    const uint32_t A = enc_audio_tokens(T);
    if (ensure_pf_ws(g, P, A, 1u) != 0 || ensure_enc_ws(g, C, A) != 0)
        return -1;
    if (run_audio_encoder(g, mel, T, C, enc_sec_out) != 0)
        return -1;
    uint32_t last = P - 1u;
    return run_prefill_and_head(g, slot, prompt, P, NULL, A, 1, &last, 1u, first_tok_out);
}

int pk_vk_qwen_align_pass(pk_vk_qwen *g,
                          const uint32_t *prompt, uint32_t P,
                          const float *audio, uint32_t A,
                          const uint32_t *ts_pos, uint32_t n_ts,
                          uint32_t *pred_out) {
    if (!g || g->c->lost || !prompt || P == 0)
        return -1;
    if (n_ts == 0) return 0;
    if (!ts_pos || !pred_out) return -1;
    if (ensure_pf_ws(g, P, A, n_ts) != 0)
        return -1;
    return run_prefill_and_head(g, 0u, prompt, P, audio, A, 0, ts_pos, n_ts, pred_out);
}

int pk_vk_qwen_encode_align(pk_vk_qwen *g,
                            const float *mel, uint32_t T, uint32_t C,
                            const uint32_t *prompt, uint32_t P,
                            const uint32_t *ts_pos, uint32_t n_ts,
                            uint32_t *pred_out, double *enc_sec_out) {
    if (enc_sec_out) *enc_sec_out = 0.0;
    if (!g || g->c->lost || !g->qm->has_enc
        || !mel || T == 0 || C == 0 || !prompt || P == 0)
        return -1;
    if (n_ts == 0) return 0;
    if (!ts_pos || !pred_out || T > C * g->qm->m->qwen->chunk_mels)
        return -1;
    const uint32_t A = enc_audio_tokens(T);
    if (ensure_pf_ws(g, P, A, n_ts) != 0 || ensure_enc_ws(g, C, A) != 0)
        return -1;
    if (run_audio_encoder(g, mel, T, C, enc_sec_out) != 0)
        return -1;
    return run_prefill_and_head(g, 0u, prompt, P, NULL, A, 0, ts_pos, n_ts, pred_out);
}
