/* Cohere Transcribe 2 FastConformer encoder on Vulkan:
 * Runs 2D subsampling (conv0+SiLU -> dw1 -> pw1+SiLU -> dw2 -> pw2+SiLU -> sub_out),
 * all FastConformer layers (FF1 SwiGLU, per-head QK-RMSNorm + RoPE FlashAttention,
 * fused GLU+DWConv+BN+SiLU, FF2 SwiGLU, with optional alignment tap copies hc/hb),
 * and final RMSNorm in submissions capped at PK_VK_PART_S (~0.1 s).
 *
 * Weights are cached read-only per (pk_model*, tier) and released when
 * pk_model_free() calls pk_vk_cohere_release().
 */
#include "env.h"
#include "model.h"
#include "os.h"
#include "pkf.h"
#include "pool.h"
#include "vk_internal.h"
#include "vmath.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static INIT_ONCE        g_co_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_co_cs;
static BOOL CALLBACK    co_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_co_cs);
    return TRUE;
}
static void cache_lock(void) { InitOnceExecuteOnce(&g_co_once, co_cs_init, NULL, NULL); EnterCriticalSection(&g_co_cs); }
static void cache_unlock(void) { LeaveCriticalSection(&g_co_cs); }
#else
#include <pthread.h>
static pthread_mutex_t g_co_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void) { pthread_mutex_lock(&g_co_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_co_mu); }
#endif

/* 64 x 128 MiB = 8 GiB capacity: Cohere 2B Tier 1 FP16 encoder is ~3.95 GB (~34 chunks),
 * and Tier 2 INT8 encoder + decoder is ~2.11 GB (~18 chunks). */
#define PK_VK_CO_MAX_WBUFS 64
#define CO_NO_BIAS         UINT32_MAX
#define CO_DEC_MAX_BATCH   16u
#define CO_DEC_MAX_SPLITS  8u
#define CO_META_UINTS      80u /* [0..15]=slots, [16..31]=in_toks, [32..47]=pos, [48..63]=out_toks, [64..79]=slot_A */

/* Power-of-2 FP16 weight scaling (Tier 1 & Tier 3 only; Tier 2 stays 1.0):
 * - att.q/k have weight steps down to 8.8e-6 (FP16 subnormals): scale W by 32
 *   and rms_eps by 32^2 = 1024 in cohere_qknorm_rope (algebraically identical).
 * - ff.down has SwiGLU inputs up to ~17,000 in 2B and weight steps down to 1e-5:
 *   scale W by 16 and SwiGLU FP16 output by 1/16 (eliminates both subnormals
 *   and FP16 activation overflow with zero mantissa rounding). */
#define CO_QK_SCALE 32.0f
#define CO_FF_SCALE 16.0f

typedef struct {
    uint32_t buf_idx;
    uint32_t w_off;  /* element offset: int32 (T2), float16_t (T1), f16vec2 (T3) */
    uint32_t ws_off; /* float offset into f_buf for row scales */
    uint32_t R, K;
} vk_mat;

typedef struct {
    uint32_t ff1_n, ff1_gate_b, ff1_up_b, ff1_down_b;
    uint32_t att_n, qn, kn, o_b;
    uint32_t conv_n, pw1_b, dw, dw_b, pw2_b;
    uint32_t ff2_n, ff2_gate_b, ff2_up_b, ff2_down_b;
    vk_mat   ff1_gate, ff1_up, ff1_down;
    vk_mat   q, k, v, o;
    vk_mat   pw1, pw2;
    vk_mat   ff2_gate, ff2_up, ff2_down;
} vk_co_layer;

typedef struct {
    uint32_t self_n, self_qn, self_kn;
    uint32_t cross_n, cross_qn, cross_kn;
    uint32_t mlp_n;
    vk_mat   self_q, self_k, self_v, self_o;
    vk_mat   cross_q, cross_k, cross_v, cross_o;
    vk_mat   gate, up, down;
} vk_co_dec_layer;

typedef struct vk_co_model {
    const pk_model     *m;
    pk_vk_ctx          *c;
    int                 tier;
    int                 refs;
    int                 released;
    struct vk_co_model *next;

    pk_vk_buf w_bufs[PK_VK_CO_MAX_WBUFS];
    uint32_t  n_wbufs;
    pk_vk_buf f_buf;

    uint32_t conv0_w, conv0_b, dw1_w, dw1_b, pw1_b, dw2_w, dw2_b, pw2_b, out_b, enc_norm;
    vk_mat   sub_pw1, sub_pw2, sub_out;
    vk_co_layer *layers;
    uint32_t n_layers;

    /* Native PK_Q8 decoder weights (Tier 2 only) */
    int              has_dec;
    int              dec_embed_f32;
    uint32_t         dec_embed_f32_off;
    uint32_t         dec_rope_off;
    uint32_t         dec_norm_off;
    vk_mat           bridge;
    vk_mat           dec_head;
    vk_mat           dec_embed;
    vk_co_dec_layer *dec_layers;
    uint32_t         n_dec_layers;
} vk_co_model;

/* ------------------------------------------------- weight upload helpers --- */

typedef struct {
    float   *data;
    uint32_t len, cap;
} fvec;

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
    if (!src) {
        *off_out = CO_NO_BIAS;
        return 0;
    }
    return fvec_push(v, src, n, off_out);
}

typedef struct {
    const pk_q8 *src;
    vk_mat      *dst;
    uint64_t     byte_off;
    uint32_t     buf_idx;
    uint32_t     group_cnt;
    float        w_scale;
} mat_plan;

static int mat_q8_ok(const pk_mat *mat) {
    return mat && !mat->f && !mat->lo.q && mat->q.q && mat->q.s
        && mat->q.rows >= 16u && (mat->q.rows & 15u) == 0u
        && mat->q.cols >= 32u && (mat->q.cols & 31u) == 0u;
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

typedef struct {
    unsigned char  *base;
    const mat_plan *items;
    uint32_t        count;
    int             tier;
} unpack_job;

static void unpack_one(const pk_q8 *src, unsigned char *dst, int tier, float w_scale) {
    const uint32_t R = src->rows, K = src->cols, K4 = K / 4u;
    if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
        memcpy(dst, src->q, (size_t)R * K);
        return;
    }
    uint16_t *h = (uint16_t *)dst;
    for (uint32_t r = 0; r < R; r++) {
        const float sc = src->s[r] * w_scale;
        const uint32_t p = r / 16u, l = r % 16u;
        const int8_t *rp = src->q + (size_t)p * K4 * 64u + l * 4u;
        if (tier == PK_VK_TIER_1_W8A16) {
            uint16_t *row = h + (size_t)r * K;
            for (uint32_t g = 0; g < K4; g++) {
                const int8_t *gp = rp + (size_t)g * 64u;
                row[g * 4u + 0u] = pk_f32_to_f16((float)gp[0] * sc);
                row[g * 4u + 1u] = pk_f32_to_f16((float)gp[1] * sc);
                row[g * 4u + 2u] = pk_f32_to_f16((float)gp[2] * sc);
                row[g * 4u + 3u] = pk_f32_to_f16((float)gp[3] * sc);
            }
        } else {
            /* Tier 3: transposed [K][R] */
            for (uint32_t g = 0; g < K4; g++) {
                const int8_t *gp = rp + (size_t)g * 64u;
                h[(size_t)(g * 4u + 0u) * R + r] = pk_f32_to_f16((float)gp[0] * sc);
                h[(size_t)(g * 4u + 1u) * R + r] = pk_f32_to_f16((float)gp[1] * sc);
                h[(size_t)(g * 4u + 2u) * R + r] = pk_f32_to_f16((float)gp[2] * sc);
                h[(size_t)(g * 4u + 3u) * R + r] = pk_f32_to_f16((float)gp[3] * sc);
            }
        }
    }
}

static void unpack_item(void *arg, int i, int th) {
    (void)th;
    unpack_job *j = arg;
    const mat_plan *mp = &j->items[i];
    unpack_one(mp->src, j->base + mp->byte_off, j->tier, mp->w_scale);
}

static void free_co_model(vk_co_model *cm) {
    if (!cm) return;
    pk_vk_ctx *c = cm->c;
    if (c && c->dev) {
        for (uint32_t i = 0; i < cm->n_wbufs; i++)
            pk_vk_buf_free(c, &cm->w_bufs[i]);
        pk_vk_buf_free(c, &cm->f_buf);
    }
    free(cm->layers);
    free(cm->dec_layers);
    free(cm);
}

static vk_co_model *upload_co_model(pk_vk_ctx *c, const pk_model *m, int tier, int want_dec) {
    const pk_coherew *w = m->co;
    const uint32_t L = m->n_layers, C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = D / H, K_dw = m->conv_kernel;
    want_dec = want_dec && tier == PK_VK_TIER_2_Q8_DOT4X8 && cohere_dec_supported(m)
            && c->pipes.dec_q8_gemm.pipe && c->pipes.dec_q8_qkv.pipe && c->pipes.dec_q8_pair.pipe
            && c->pipes.dec_embed.pipe && c->pipes.dec_util.pipe && c->pipes.dec_kv_store.pipe
            && c->pipes.dec_attn_q8.pipe && c->pipes.dec_attn_reduce.pipe;
    const uint32_t DL = want_dec ? w->dec_layers : 0u;
    const int tied_embed = want_dec && !w->embedf
                        && w->embed.q == w->head.q.q && w->embed.s == w->head.q.s;
    const uint32_t n_mats = 3u + L * 12u
                          + (want_dec ? (2u + DL * 11u + (!w->embedf && !tied_embed ? 1u : 0u)) : 0u);
    vk_co_model *cm = calloc(1, sizeof *cm);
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
    ok &= fvec_push(&fv, w->conv0_w,  C * 9u, &cm->conv0_w) == 0;
    ok &= fvec_push(&fv, w->conv0_b,  C,      &cm->conv0_b) == 0;
    ok &= fvec_push(&fv, w->dw1_w,    C * 9u, &cm->dw1_w) == 0;
    ok &= fvec_push(&fv, w->dw1_b,    C,      &cm->dw1_b) == 0;
    ok &= fvec_push_opt(&fv, w->pw1_b, C,     &cm->pw1_b) == 0;
    ok &= fvec_push(&fv, w->dw2_w,    C * 9u, &cm->dw2_w) == 0;
    ok &= fvec_push(&fv, w->dw2_b,    C,      &cm->dw2_b) == 0;
    ok &= fvec_push_opt(&fv, w->pw2_b, C,     &cm->pw2_b) == 0;
    ok &= fvec_push_opt(&fv, w->out_b, D,     &cm->out_b) == 0;
    ok &= fvec_push(&fv, w->enc_norm, D,      &cm->enc_norm) == 0;

    uint32_t mi = 0;
#define ADD_Q8(Q8PTR, DST, WSC, GRP) do { \
        plan[mi].src = (Q8PTR); \
        plan[mi].dst = &(DST); \
        plan[mi].w_scale = (WSC); \
        plan[mi].group_cnt = (GRP); \
        (DST).R = (Q8PTR)->rows; \
        (DST).K = (Q8PTR)->cols; \
        ok &= fvec_push(&fv, (Q8PTR)->s, (Q8PTR)->rows, &(DST).ws_off) == 0; \
        mi++; \
    } while (0)
#define ADD_MAT(SRC, DST, WSC) ADD_Q8(&((SRC).q), DST, WSC, 1u)

    ADD_MAT(w->sub_pw1, cm->sub_pw1, 1.0f);
    ADD_MAT(w->sub_pw2, cm->sub_pw2, 1.0f);
    ADD_MAT(w->sub_out, cm->sub_out, 1.0f);

    for (uint32_t l = 0; l < L && ok; l++) {
        const pk_co_enc *sl = &w->el[l];
        vk_co_layer     *dl = &cm->layers[l];

        ok &= fvec_push(&fv,     sl->ff1.norm,   D,        &dl->ff1_n) == 0;
        ok &= fvec_push_opt(&fv, sl->ff1.gate_b, F,        &dl->ff1_gate_b) == 0;
        ok &= fvec_push_opt(&fv, sl->ff1.up_b,   F,        &dl->ff1_up_b) == 0;
        ok &= fvec_push_opt(&fv, sl->ff1.down_b, D,        &dl->ff1_down_b) == 0;

        ok &= fvec_push(&fv,     sl->att_n,      D,        &dl->att_n) == 0;
        ok &= fvec_push(&fv,     sl->qn,         dk,       &dl->qn) == 0;
        ok &= fvec_push(&fv,     sl->kn,         dk,       &dl->kn) == 0;
        ok &= fvec_push_opt(&fv, sl->o_b,        D,        &dl->o_b) == 0;

        ok &= fvec_push(&fv,     sl->conv_n,     D,        &dl->conv_n) == 0;
        ok &= fvec_push_opt(&fv, sl->pw1_b,      2u * D,   &dl->pw1_b) == 0;
        ok &= fvec_push(&fv,     sl->dw,         D * K_dw, &dl->dw) == 0;
        ok &= fvec_push(&fv,     sl->dw_b,       D,        &dl->dw_b) == 0;
        ok &= fvec_push_opt(&fv, sl->pw2_b,      D,        &dl->pw2_b) == 0;

        ok &= fvec_push(&fv,     sl->ff2.norm,   D,        &dl->ff2_n) == 0;
        ok &= fvec_push_opt(&fv, sl->ff2.gate_b, F,        &dl->ff2_gate_b) == 0;
        ok &= fvec_push_opt(&fv, sl->ff2.up_b,   F,        &dl->ff2_up_b) == 0;
        ok &= fvec_push_opt(&fv, sl->ff2.down_b, D,        &dl->ff2_down_b) == 0;

        ADD_MAT(sl->ff1.gate, dl->ff1_gate, 1.0f);
        ADD_MAT(sl->ff1.up,   dl->ff1_up,   1.0f);
        ADD_MAT(sl->ff1.down, dl->ff1_down, CO_FF_SCALE);
        ADD_MAT(sl->q,        dl->q,        CO_QK_SCALE);
        ADD_MAT(sl->k,        dl->k,        CO_QK_SCALE);
        ADD_MAT(sl->v,        dl->v,        1.0f);
        ADD_MAT(sl->o,        dl->o,        1.0f);
        ADD_MAT(sl->pw1,      dl->pw1,      1.0f);
        ADD_MAT(sl->pw2,      dl->pw2,      1.0f);
        ADD_MAT(sl->ff2.gate, dl->ff2_gate, 1.0f);
        ADD_MAT(sl->ff2.up,   dl->ff2_up,   1.0f);
        ADD_MAT(sl->ff2.down, dl->ff2_down, CO_FF_SCALE);
    }

    if (want_dec && ok) {
        const uint32_t dH = w->H, dHD = w->HD;
        ok &= fvec_push(&fv, w->dec_rope, dHD / 2u, &cm->dec_rope_off) == 0;
        ok &= fvec_push(&fv, w->dec_norm, dH,       &cm->dec_norm_off) == 0;
        ADD_MAT(w->bridge, cm->bridge, 1.0f);
        ADD_MAT(w->head,   cm->dec_head, 1.0f);
        if (w->embedf) {
            cm->dec_embed_f32 = 1;
            ok &= fvec_push(&fv, w->embedf, w->V * dH, &cm->dec_embed_f32_off) == 0;
        } else if (!tied_embed) {
            ADD_Q8(&w->embed, cm->dec_embed, 1.0f, 1u);
        }
        for (uint32_t l = 0; l < DL && ok; l++) {
            const pk_co_dec *sl = &w->dl[l];
            vk_co_dec_layer *dl = &cm->dec_layers[l];
            ok &= fvec_push(&fv, sl->self.norm,  dH,  &dl->self_n)   == 0;
            ok &= fvec_push(&fv, sl->self.qn,    dHD, &dl->self_qn)  == 0;
            ok &= fvec_push(&fv, sl->self.kn,    dHD, &dl->self_kn)  == 0;
            ok &= fvec_push(&fv, sl->cross.norm, dH,  &dl->cross_n)  == 0;
            ok &= fvec_push(&fv, sl->cross.qn,   dHD, &dl->cross_qn) == 0;
            ok &= fvec_push(&fv, sl->cross.kn,   dHD, &dl->cross_kn) == 0;
            ok &= fvec_push(&fv, sl->mlp_n,      dH,  &dl->mlp_n)    == 0;

            ADD_Q8(&sl->self.q.q, dl->self_q, 1.0f, 3u);
            ADD_MAT(sl->self.k,   dl->self_k, 1.0f);
            ADD_MAT(sl->self.v,   dl->self_v, 1.0f);
            ADD_MAT(sl->self.o,   dl->self_o, 1.0f);
            ADD_MAT(sl->cross.q,  dl->cross_q, 1.0f);
            ADD_MAT(sl->cross.k,  dl->cross_k, 1.0f);
            ADD_MAT(sl->cross.v,  dl->cross_v, 1.0f);
            ADD_MAT(sl->cross.o,  dl->cross_o, 1.0f);
            ADD_Q8(&sl->gate.q,   dl->gate,   1.0f, 2u);
            ADD_MAT(sl->up,       dl->up,     1.0f);
            ADD_MAT(sl->down,     dl->down,   1.0f);
        }
    }
#undef ADD_MAT
#undef ADD_Q8

    if (!ok) { free(fv.data); free(plan); free_co_model(cm); return NULL; }

    /* Pack matrices into <= min(max_ssbo_range, 128 MiB) weight chunks,
     * keeping decoder (self_q/k/v) and (gate/up) grouped in the same chunk. */
    uint64_t chunk_cap = 128ull * 1024ull * 1024ull;
    if (c->max_ssbo_range > 0 && (uint64_t)c->max_ssbo_range < chunk_cap)
        chunk_cap = (uint64_t)c->max_ssbo_range;
    chunk_cap &= ~255ull;

    const uint64_t bpe = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1ull : 2ull;
    const uint64_t off_div = (tier == PK_VK_TIER_1_W8A16) ? 2ull : 4ull;

    uint64_t chunk_sz[PK_VK_CO_MAX_WBUFS] = {0};
    uint32_t chunk_lo[PK_VK_CO_MAX_WBUFS] = {0};
    uint32_t chunk_hi[PK_VK_CO_MAX_WBUFS] = {0};
    uint32_t cur = 0;
    chunk_lo[0] = 0;
    for (uint32_t i = 0; i < n_mats; i++) {
        uint64_t sz = (uint64_t)plan[i].src->rows * plan[i].src->cols * bpe;
        sz = (sz + 255ull) & ~255ull;
        uint64_t req = sz;
        if (plan[i].group_cnt > 1u) {
            for (uint32_t g = 1u; g < plan[i].group_cnt && i + g < n_mats; g++) {
                uint64_t gsz = (uint64_t)plan[i + g].src->rows * plan[i + g].src->cols * bpe;
                req += (gsz + 255ull) & ~255ull;
            }
        }
        if (chunk_sz[cur] > 0 && chunk_sz[cur] + req > chunk_cap) {
            chunk_hi[cur] = i;
            cur++;
            if (cur >= PK_VK_CO_MAX_WBUFS) { ok = 0; break; }
            chunk_lo[cur] = i;
        }
        if (chunk_sz[cur] + sz > chunk_cap) { ok = 0; break; }
        plan[i].buf_idx = cur;
        plan[i].byte_off = chunk_sz[cur];
        plan[i].dst->buf_idx = cur;
        plan[i].dst->w_off = (uint32_t)(chunk_sz[cur] / off_div);
        chunk_sz[cur] += sz;
    }
    if (ok) {
        chunk_hi[cur] = n_mats;
        cm->n_wbufs = cur + 1u;
        if (want_dec) {
            if (w->embedf) {
                cm->dec_embed.buf_idx = 0u;
                cm->dec_embed.w_off   = 0u;
                cm->dec_embed.ws_off  = cm->dec_embed_f32_off;
            } else if (tied_embed) {
                cm->dec_embed = cm->dec_head;
            }
            for (uint32_t l = 0; l < DL; l++) {
                const vk_co_dec_layer *dl = &cm->dec_layers[l];
                if (dl->self_q.buf_idx != dl->self_k.buf_idx
                    || dl->self_q.buf_idx != dl->self_v.buf_idx
                    || dl->gate.buf_idx != dl->up.buf_idx) {
                    ok = 0;
                    break;
                }
            }
            cm->has_dec = ok;
        }
    }

    if (ok) {
        VkDeviceSize fsz = (VkDeviceSize)fv.len * sizeof(float);
        if (pk_vk_buf_alloc(c, &cm->f_buf, fsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0
            || pk_vk_buf_upload(c, &cm->f_buf, fv.data, fsz, 0) != 0)
            ok = 0;
    }
    free(fv.data);

    pk_pool *pool = (ok && n_mats > 16) ? pk_pool_new(pk_os_cores()) : NULL;
    for (uint32_t bi = 0; bi < cm->n_wbufs && ok; bi++) {
        VkDeviceSize bsz = (VkDeviceSize)chunk_sz[bi];
        if (pk_vk_buf_alloc(c, &cm->w_bufs[bi], bsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) {
            ok = 0;
            break;
        }
        uint32_t cnt = chunk_hi[bi] - chunk_lo[bi];
        if (cm->w_bufs[bi].mapped) {
            unpack_job uj = { (unsigned char *)cm->w_bufs[bi].mapped, plan + chunk_lo[bi], cnt, tier };
            if (pool) pk_pool_run(pool, unpack_item, &uj, (int)cnt);
            else for (uint32_t k = 0; k < cnt; k++) unpack_item(&uj, (int)k, 0);
            if (!cm->w_bufs[bi].coherent && c->vkFlushMappedMemoryRanges) {
                VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, cm->w_bufs[bi].mem, 0, VK_WHOLE_SIZE };
                c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
            }
        } else {
            pk_vk_buf stg;
            if (pk_vk_buf_alloc(c, &stg, bsz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) != 0) {
                ok = 0;
                break;
            }
            unpack_job uj = { (unsigned char *)stg.mapped, plan + chunk_lo[bi], cnt, tier };
            if (pool) pk_pool_run(pool, unpack_item, &uj, (int)cnt);
            else for (uint32_t k = 0; k < cnt; k++) unpack_item(&uj, (int)k, 0);
            if (!stg.coherent && c->vkFlushMappedMemoryRanges) {
                VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, stg.mem, 0, VK_WHOLE_SIZE };
                c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
            }
            if (pk_vk_copy_weights(c, stg.buf, cm->w_bufs[bi].buf, bsz) != 0)
                ok = 0;
            pk_vk_buf_free(c, &stg);
        }
    }
    pk_pool_free(pool);
    free(plan);

    if (!ok) {
        free_co_model(cm);
        return NULL;
    }
    return cm;
}

static vk_co_model *g_co_cache = NULL;

static vk_co_model *get_co_model(pk_vk_ctx *c, const pk_model *m, int tier, int want_dec) {
    cache_lock();
    for (vk_co_model *p = g_co_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && p->has_dec == want_dec && !p->released) {
            p->refs++;
            cache_unlock();
            return p;
        }
    }
    cache_unlock();

    vk_co_model *cm = upload_co_model(c, m, tier, want_dec);
    if (!cm) return NULL;

    cache_lock();
    for (vk_co_model *p = g_co_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && p->has_dec == cm->has_dec && !p->released) {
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

static void put_co_model(vk_co_model *cm) {
    if (!cm) return;
    int do_free = 0;
    cache_lock();
    if (--cm->refs == 0 && cm->released)
        do_free = 1;
    cache_unlock();
    if (do_free) free_co_model(cm);
}

void pk_vk_cohere_release(const pk_model *m) {
    vk_co_model *to_free = NULL;
    cache_lock();
    vk_co_model **pp = &g_co_cache;
    while (*pp) {
        vk_co_model *p = *pp;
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
        vk_co_model *n = to_free->next;
        free_co_model(to_free);
        to_free = n;
    }
}

/* ------------------------------------------- per-transcriber workspace --- */

enum {
    CO_OUT_S1 = 0,
    CO_OUT_S2 = 1,
    CO_OUT_X  = 2,
    CO_OUT_Q  = 3,
    CO_OUT_K  = 4,
    CO_OUT_V  = 5,
    CO_OUT_O  = 6,
    CO_OUT_N  = 7
};

struct pk_vk_cohere {
    pk_vk_ctx   *c;
    vk_co_model *cm;
    pk_gpu_info  info;

    VkCommandPool    cp;
    VkCommandBuffer  cmd;
    VkFence          fen;
    VkDescriptorPool dp;

    uint32_t cap_T0;
    uint32_t cap_B;

    /* Workspace buffers (resized lazily to max T0 and max B <= 4 seen) */
    pk_vk_buf b_in;    /* host-visible input staging [B][T0][F0] */
    pk_vk_buf b_feat;  /* device-local single-chunk [T0][F0] */
    pk_vk_buf b_out;   /* host-visible output staging [B*T3][D] */
    pk_vk_buf b_hc;    /* host-visible alignment CTC tap [B*T3][D] */
    pk_vk_buf b_hb;    /* host-visible alignment boundary tap [B*T3][D] */
    pk_vk_buf b_s1;    /* device-local conv0/pw1/pw2/ff_gate/conv_pw1 scratch */
    pk_vk_buf b_s2;    /* device-local dw1/dw2/ff_up scratch */
    pk_vk_buf b_x;     /* device-local encoder stream [B*T3][D] */
    pk_vk_buf b_q, b_k, b_v, b_o;
    pk_vk_buf b_cosr, b_sinr;
    pk_vk_buf b_act_u, b_act_d;

    /* Pre-bound descriptor sets (rebuilt only when workspace grows) */
    VkDescriptorSet ds_gemm_act[PK_VK_CO_MAX_WBUFS][CO_OUT_N];
    VkDescriptorSet ds_ln_x;
    VkDescriptorSet ds_qcast_s2;
    VkDescriptorSet ds_qcast_s1;
    VkDescriptorSet ds_qcast_o;
    VkDescriptorSet ds_conv_0;
    VkDescriptorSet ds_conv_1;
    VkDescriptorSet ds_swiglu;
    VkDescriptorSet ds_qknorm;
    VkDescriptorSet ds_coattn;
    VkDescriptorSet ds_coattn_wmma;
    VkDescriptorSet ds_gludw;

    double layer_s;

    /* Separate thread-safe Vulkan decoder resources (core/cohere.c can run
     * encode_batch on a background thread concurrently with decode_admit/step!) */
    VkCommandPool    dec_cp;
    VkCommandBuffer  dec_admit_cmd;
    VkCommandBuffer  dec_cmds[CO_DEC_MAX_BATCH + 1u];
    int              dec_recorded[CO_DEC_MAX_BATCH + 1u];
    VkFence          dec_fen;
    VkDescriptorPool dec_dp;

    uint32_t dec_slots;
    uint32_t dec_max_A;
    pk_vk_buf b_dec_meta;
    pk_vk_buf b_dec_ex, b_dec_xb, b_dec_xk, b_dec_xv;
    pk_vk_buf b_dec_h, b_dec_q, b_dec_k, b_dec_v, b_dec_o, b_dec_g, b_dec_u;
    pk_vk_buf b_dec_cos, b_dec_sin, b_dec_au, b_dec_ad, b_dec_logits;
    pk_vk_buf b_dec_sk, b_dec_sks, b_dec_sv, b_dec_svs;
    pk_vk_buf b_dec_ck, b_dec_cks, b_dec_cv, b_dec_cvs;
    pk_vk_buf b_dec_part;

    VkDescriptorSet ds_dec_qkv[PK_VK_CO_MAX_WBUFS];
    VkDescriptorSet ds_dec_gemm_h[PK_VK_CO_MAX_WBUFS];
    VkDescriptorSet ds_dec_gemm_q[PK_VK_CO_MAX_WBUFS];
    VkDescriptorSet ds_dec_pair[PK_VK_CO_MAX_WBUFS];
    VkDescriptorSet ds_dec_big_xk[PK_VK_CO_MAX_WBUFS];
    VkDescriptorSet ds_dec_big_xv[PK_VK_CO_MAX_WBUFS];
    VkDescriptorSet ds_dec_big_xb;
    VkDescriptorSet ds_dec_head;
    VkDescriptorSet ds_dec_qcast_ex;
    VkDescriptorSet ds_dec_qcast_xb;
    VkDescriptorSet ds_dec_embed;
    VkDescriptorSet ds_dec_rms;
    VkDescriptorSet ds_dec_rms_o;
    VkDescriptorSet ds_dec_self_kv;
    VkDescriptorSet ds_dec_cross_kv;
    VkDescriptorSet ds_dec_self_attn;
    VkDescriptorSet ds_dec_cross_qnorm;
    VkDescriptorSet ds_dec_cross_attn;
    VkDescriptorSet ds_dec_reduce;
    VkDescriptorSet ds_dec_swiglu;
    VkDescriptorSet ds_dec_argmax;
};

/* gpu/vk_parakeet.c's, and its reasons */
#define PK_VK_PART_S 0.1

static uint32_t part_layers(const pk_vk_cohere *g, uint32_t Ttot, uint32_t left) {
    if (g->layer_s <= 0.0)
        return 1;
    const double n = PK_VK_PART_S / (g->layer_s * (double)Ttot);
    return n < 1.0 ? 1u : n >= (double)left ? left : (uint32_t)n;
}

static int run_part(pk_vk_cohere *g, VkCommandBuffer cmd, uint32_t layers, uint32_t Ttot, double *spent,
                    double *longest) {
    pk_vk_ctx *c = g->c;
    if (pk_vk_cmd_done(c, cmd) != 0)
        return -1;
    c->vkEndCommandBuffer(cmd);
    const double t0 = pk_os_now();
    if (pk_vk_submit_done(c, cmd, g->fen) != 0)
        return -1;
    const double s = pk_os_now() - t0;
    g->layer_s = s / ((double)layers * (double)Ttot);
    *spent += s;
    if (s > *longest)
        *longest = s;
    return 0;
}

static void free_ws(pk_vk_cohere *g) {
    pk_vk_ctx *c = g->c;
    pk_vk_buf_free(c, &g->b_in);
    pk_vk_buf_free(c, &g->b_feat);
    pk_vk_buf_free(c, &g->b_out);
    pk_vk_buf_free(c, &g->b_hc);
    pk_vk_buf_free(c, &g->b_hb);
    pk_vk_buf_free(c, &g->b_s1);
    pk_vk_buf_free(c, &g->b_s2);
    pk_vk_buf_free(c, &g->b_x);
    pk_vk_buf_free(c, &g->b_q);
    pk_vk_buf_free(c, &g->b_k);
    pk_vk_buf_free(c, &g->b_v);
    pk_vk_buf_free(c, &g->b_o);
    pk_vk_buf_free(c, &g->b_cosr);
    pk_vk_buf_free(c, &g->b_sinr);
    pk_vk_buf_free(c, &g->b_act_u);
    pk_vk_buf_free(c, &g->b_act_d);
    g->cap_T0 = 0;
    g->cap_B  = 0;
}

static void free_dec_ws(pk_vk_cohere *g) {
    pk_vk_ctx *c = g->c;
    pk_vk_buf_free(c, &g->b_dec_meta);
    pk_vk_buf_free(c, &g->b_dec_ex);
    pk_vk_buf_free(c, &g->b_dec_xb);
    pk_vk_buf_free(c, &g->b_dec_xk);
    pk_vk_buf_free(c, &g->b_dec_xv);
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
    pk_vk_buf_free(c, &g->b_dec_ck);
    pk_vk_buf_free(c, &g->b_dec_cks);
    pk_vk_buf_free(c, &g->b_dec_cv);
    pk_vk_buf_free(c, &g->b_dec_cvs);
    pk_vk_buf_free(c, &g->b_dec_part);
    memset(g->dec_recorded, 0, sizeof g->dec_recorded);
    g->dec_slots = 0;
    g->dec_max_A = 0;
}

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

static const pk_vk_pipe *gemm_pipe_for(pk_vk_ctx *c, int tier) {
    if (tier == PK_VK_TIER_1_W8A16) return &c->pipes.gemm_t1;
    if (tier == PK_VK_TIER_2_Q8_DOT4X8) return &c->pipes.gemm_t2;
    return &c->pipes.gemm_t3;
}

static int ensure_ws(pk_vk_cohere *g, uint32_t T0, uint32_t B) {
    if (T0 <= g->cap_T0 && B <= g->cap_B) return 0;
    pk_vk_ctx *c = g->c;
    const pk_model *m = g->cm->m;
    const pk_coherew *w = m->co;
    const int tier = g->cm->tier;

    uint32_t cap = T0 < 512u ? 512u : T0;
    if (g->cap_T0 > 0 && cap < g->cap_T0) cap = g->cap_T0;
    uint32_t cap_b = B > g->cap_B ? B : g->cap_B;
    if (cap_b > PK_VK_ASR_MAX_BATCH) cap_b = PK_VK_ASR_MAX_BATCH;

    free_ws(g);

    const uint32_t T1 = (cap + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    const uint32_t Ttot = cap_b * T3;
    const uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    const uint32_t C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = D / H, h2 = dk / 2u;

    size_t s1_f = (size_t)T1 * F1 * C;
    if ((size_t)Ttot * F > s1_f)      s1_f = (size_t)Ttot * F;
    if ((size_t)Ttot * 2u * D > s1_f) s1_f = (size_t)Ttot * 2u * D;
    size_t s2_f = (size_t)T2 * F2 * C;
    if ((size_t)Ttot * F > s2_f)      s2_f = (size_t)Ttot * F;
    size_t act_elems = (size_t)((T2 * F2 + 127u) & ~127u) * C;
    if ((size_t)((T3 * F3 + 127u) & ~127u) * C > act_elems) act_elems = (size_t)((T3 * F3 + 127u) & ~127u) * C;
    if ((size_t)((T3 + 127u) & ~127u) * F3 * C > act_elems) act_elems = (size_t)((T3 + 127u) & ~127u) * F3 * C;
    if ((size_t)((Ttot + 127u) & ~127u) * F > act_elems)    act_elems = (size_t)((Ttot + 127u) & ~127u) * F;
    if ((size_t)((Ttot + 127u) & ~127u) * D > act_elems)    act_elems = (size_t)((Ttot + 127u) & ~127u) * D;

    const size_t act_bpe = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1u : 2u;
    const VkFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    int ok = 1;
    ok &= pk_vk_buf_alloc(c, &g->b_in,    (VkDeviceSize)cap_b * cap * F0 * 4u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_feat,  (VkDeviceSize)cap * F0 * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_out,   (VkDeviceSize)Ttot * D * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1) == 0;
    if (w->has_align) {
        ok &= pk_vk_buf_alloc(c, &g->b_hc, (VkDeviceSize)Ttot * D * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1) == 0;
        ok &= pk_vk_buf_alloc(c, &g->b_hb, (VkDeviceSize)Ttot * D * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1) == 0;
    }
    ok &= pk_vk_buf_alloc(c, &g->b_s1,    (VkDeviceSize)s1_f * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_s2,    (VkDeviceSize)(s2_f ? s2_f : 16u) * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_x,     (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_q,     (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_k,     (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_v,     (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_o,     (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_act_u, (VkDeviceSize)act_elems * act_bpe, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_act_d, (VkDeviceSize)((act_elems / 32u) + 16u) * 4u, ssbo, 0) == 0;

    /* Precompute & upload RoPE cos/sin tables [T3][dk/2] using exact pk_sincosf bits */
    if (ok) {
        const size_t n_rope = (size_t)T3 * h2;
        float *cosr = malloc(n_rope * sizeof(float));
        float *sinr = malloc(n_rope * sizeof(float));
        if (!cosr || !sinr) {
            ok = 0;
        } else {
            for (uint32_t t = 0; t < T3; t++)
                for (uint32_t i = 0; i < h2; i++)
                    pk_sincosf((float)t * w->rope[i], &sinr[(size_t)t * h2 + i], &cosr[(size_t)t * h2 + i]);
            VkDeviceSize rsz = (VkDeviceSize)n_rope * sizeof(float);
            if (pk_vk_buf_alloc(c, &g->b_cosr, rsz, ssbo, 0) != 0
                || pk_vk_buf_alloc(c, &g->b_sinr, rsz, ssbo, 0) != 0
                || pk_vk_buf_upload(c, &g->b_cosr, cosr, rsz, 0) != 0
                || pk_vk_buf_upload(c, &g->b_sinr, sinr, rsz, 0) != 0)
                ok = 0;
        }
        free(cosr);
        free(sinr);
    }

    if (!ok) {
        free_ws(g);
        return -1;
    }

    /* Rebuild pre-bound descriptor sets */
    c->vkResetDescriptorPool(c->dev, g->dp, 0);
    const pk_vk_pipe *gp = gemm_pipe_for(c, tier);
    VkBuffer out_bufs[CO_OUT_N] = {
        g->b_s1.buf, g->b_s2.buf, g->b_x.buf, g->b_q.buf, g->b_k.buf, g->b_v.buf, g->b_o.buf
    };

    for (uint32_t bi = 0; bi < g->cm->n_wbufs; bi++) {
        for (int oi = 0; oi < CO_OUT_N; oi++) {
            g->ds_gemm_act[bi][oi] = alloc_ds(c, g->dp, gp->dsl);
            if (!g->ds_gemm_act[bi][oi]) { free_ws(g); return -1; }
            if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
                VkBuffer b[5] = { g->cm->w_bufs[bi].buf, g->cm->f_buf.buf, g->b_act_u.buf, g->b_act_d.buf, out_bufs[oi] };
                pk_vk_write_ds(c, g->ds_gemm_act[bi][oi], 5, b);
            } else {
                VkBuffer b[4] = { g->cm->w_bufs[bi].buf, g->cm->f_buf.buf, g->b_act_u.buf, out_bufs[oi] };
                pk_vk_write_ds(c, g->ds_gemm_act[bi][oi], 4, b);
            }
        }
    }

    g->ds_ln_x     = alloc_ds(c, g->dp, c->pipes.layernorm.dsl);
    g->ds_qcast_s2 = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_s1 = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_o  = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_conv_0   = alloc_ds(c, g->dp, c->pipes.conv3x3s2.dsl);
    g->ds_conv_1   = alloc_ds(c, g->dp, c->pipes.conv3x3s2.dsl);
    g->ds_swiglu   = alloc_ds(c, g->dp, c->pipes.cohere_swiglu.dsl);
    g->ds_qknorm   = alloc_ds(c, g->dp, c->pipes.cohere_qknorm_rope.dsl);
    g->ds_coattn   = alloc_ds(c, g->dp, c->pipes.cohere_attn.dsl);
    g->ds_gludw    = alloc_ds(c, g->dp, c->pipes.conv_glu_dw.dsl);
    const pk_vk_pipe *cw = (dk == 96u)  ? &c->pipes.cohere_attn_wmma96
                         : (dk == 160u) ? &c->pipes.cohere_attn_wmma160 : NULL;
    g->ds_coattn_wmma = (cw && cw->pipe) ? alloc_ds(c, g->dp, cw->dsl) : 0;
    if (!g->ds_ln_x || !g->ds_qcast_s2 || !g->ds_qcast_s1 || !g->ds_qcast_o
        || !g->ds_conv_0 || !g->ds_conv_1 || !g->ds_swiglu || !g->ds_qknorm
        || !g->ds_coattn || !g->ds_gludw) {
        free_ws(g);
        return -1;
    }

    { VkBuffer b[5] = { g->b_x.buf, g->cm->f_buf.buf, g->b_x.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_ln_x, 5, b); }
    { VkBuffer b[3] = { g->b_s2.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_qcast_s2, 3, b); }
    { VkBuffer b[3] = { g->b_s1.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_qcast_s1, 3, b); }
    { VkBuffer b[3] = { g->b_o.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_qcast_o, 3, b); }
    { VkBuffer b[3] = { g->b_feat.buf, g->cm->f_buf.buf, g->b_s1.buf };
      pk_vk_write_ds(c, g->ds_conv_0, 3, b); }
    { VkBuffer b[3] = { g->b_s1.buf, g->cm->f_buf.buf, g->b_s2.buf };
      pk_vk_write_ds(c, g->ds_conv_1, 3, b); }
    { VkBuffer b[5] = { g->b_s1.buf, g->b_s2.buf, g->b_o.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_swiglu, 5, b); }
    { VkBuffer b[5] = { g->b_q.buf, g->b_k.buf, g->cm->f_buf.buf, g->b_cosr.buf, g->b_sinr.buf };
      pk_vk_write_ds(c, g->ds_qknorm, 5, b); }
    { VkBuffer b[4] = { g->b_q.buf, g->b_k.buf, g->b_v.buf, g->b_o.buf };
      pk_vk_write_ds(c, g->ds_coattn, 4, b); }
    if (g->ds_coattn_wmma) {
        VkBuffer b[6] = { g->b_q.buf, g->b_k.buf, g->b_v.buf, g->b_o.buf, g->b_act_u.buf, g->b_act_d.buf };
        pk_vk_write_ds(c, g->ds_coattn_wmma, 6, b);
    }
    { VkBuffer b[5] = { g->b_s1.buf, g->cm->f_buf.buf, g->b_o.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_gludw, 5, b); }

    g->cap_T0 = cap;
    g->cap_B  = cap_b;
    return 0;
}

/* ----------------------------------------------------- command recording --- */

static void cmd_gemm(pk_vk_ctx *c, VkCommandBuffer cmd, const pk_vk_pipe *gp,
                     VkDescriptorSet ds, const vk_mat *w, uint32_t T,
                     uint32_t bias_off, uint32_t flags) {
    uint32_t bo = bias_off;
    if (bo == CO_NO_BIAS) {
        bo = 0u;
        flags &= ~1u;
    } else {
        flags |= 1u;
    }
    pk_vk_pc_gemm pc = { w->R, w->K, T, w->R, w->w_off, w->ws_off, bo,
                         flags | (gp == &c->pipes.gemm_t2 ? 32u : 0u) };
    pk_vk_cmd_gemm(c, cmd, gp, ds, &pc);
}

static void cmd_qcast(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                      uint32_t T, uint32_t N, uint32_t mode, uint32_t flags) {
    const pk_vk_pipe *p = &c->pipes.quant_cast;
    pk_vk_pc_qcast pc = { T, N, mode, flags };
    uint32_t gx = (mode == 0u) ? ((T * (N / 32u) + 31u) / 32u) : ((T * (N / 2u) + 255u) / 256u);
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, gx, 1u, 1u);
}

static void cmd_rms(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                    uint32_t T, uint32_t D, uint32_t w_off, uint32_t mode, float eps) {
    const pk_vk_pipe *p = &c->pipes.layernorm;
    pk_vk_pc_ln pc = { T, D, w_off, 0u, mode | 4u, eps };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, T, 1u, 1u);
}

static void cmd_swiglu(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                       uint32_t T, uint32_t N, uint32_t mode, float f16_scale) {
    const pk_vk_pipe *p = &c->pipes.cohere_swiglu;
    pk_vk_pc_swiglu pc = { T, N, mode, f16_scale };
    uint32_t gx = (mode == 1u) ? ((T * (N / 32u) + 31u) / 32u)
                : (mode == 2u) ? ((T * (N / 2u) + 255u) / 256u)
                : ((T * N + 255u) / 256u);
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, gx, 1u, 1u);
}

static void cmd_conv2d(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                       uint32_t Ti, uint32_t Fi, uint32_t C, uint32_t w_off, uint32_t b_off,
                       uint32_t flags) {
    const pk_vk_pipe *p = &c->pipes.conv3x3s2;
    pk_vk_pc_conv2d pc = { Ti, Fi, C, w_off, b_off, flags };
    uint32_t To = (Ti + 1u) / 2u, Fo = (Fi + 1u) / 2u;
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, (C + 63u) / 64u, Fo, (To + 3u) / 4u);
}

static void cmd_ff(pk_vk_ctx *c, VkCommandBuffer cmd, const pk_vk_pipe *gp, pk_vk_cohere *g,
                   uint32_t Ttot, uint32_t D, uint32_t F, uint32_t norm_off,
                   const vk_mat *gate, uint32_t gate_b, const vk_mat *up, uint32_t up_b,
                   const vk_mat *down, uint32_t down_b, uint32_t ln_mode, float eps, float f16_scale) {
    cmd_rms(c, cmd, g->ds_ln_x, Ttot, D, norm_off, ln_mode, eps);
    pk_vk_barrier_compute(c, cmd);
    cmd_gemm(c, cmd, gp, g->ds_gemm_act[gate->buf_idx][CO_OUT_S1], gate, Ttot, gate_b, 0u);
    cmd_gemm(c, cmd, gp, g->ds_gemm_act[up->buf_idx][CO_OUT_S2],   up,   Ttot, up_b,   0u);
    pk_vk_barrier_compute(c, cmd);
    cmd_swiglu(c, cmd, g->ds_swiglu, Ttot, F, ln_mode, f16_scale);
    pk_vk_barrier_compute(c, cmd);
    cmd_gemm(c, cmd, gp, g->ds_gemm_act[down->buf_idx][CO_OUT_X], down, Ttot, down_b, 2u);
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

static uint64_t estimate_weight_elems(const pk_model *m) {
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
    return n;
}

static uint64_t estimate_dec_weight_elems(const pk_model *m) {
    if (!cohere_dec_supported(m)) return 0;
    const pk_coherew *w = m->co;
    uint64_t n = (uint64_t)w->bridge.q.rows * w->bridge.q.cols
               + (uint64_t)w->head.q.rows   * w->head.q.cols;
    if (w->embedf)
        n += (uint64_t)w->V * w->H * sizeof(float);
    else if (w->embed.q != w->head.q.q)
        n += (uint64_t)w->embed.rows * w->embed.cols;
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
    return n;
}

pk_vk_cohere *pk_vk_cohere_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!cohere_model_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason,
                     "model geometry not supported on GPU");
        }
        return NULL;
    }
    if (mode == PK_GPU_MODE_AUTO && m->d_model < 256u) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason,
                     "tiny model runs on CPU");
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

    int tier = c->tier;
    uint64_t we = estimate_weight_elems(m);
    uint64_t de = estimate_dec_weight_elems(m);
    uint64_t headroom = 256ull * 1024ull * 1024ull;
    uint64_t avail = pk_vk_avail_bytes(c);
    uint64_t cap_vram = (avail / 100ull) * 85ull;
    uint64_t need = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? we + headroom : we * 2ull + headroom;
    if (need > cap_vram) {
        if (!c->pinned_tier && tier != PK_VK_TIER_2_Q8_DOT4X8 && c->has_dot4x8
            && we + headroom <= cap_vram) {
            tier = PK_VK_TIER_2_Q8_DOT4X8;
            snprintf(gi.tier, sizeof gi.tier, "%s", pk_vk_t2_label(c));
            gi.exact = c->exact_t2;
        } else {
            if (info_out) {
                *info_out = gi;
                info_out->status = PK_GPU_REJECTED;
                snprintf(info_out->reason, sizeof info_out->reason,
                         "insufficient GPU memory");
            }
            return NULL;
        }
    }

    /* Vulkan Cohere decoder serializes encode + decode on one queue instead of
     * overlapping GPU encode with CPU decode. On compact unified iGPUs
     * (< 4000 GMAC/s: Iris Xe, Intel Xe3 304, Radeon 680M/780M/880M) and on
     * Nano's small 4-layer decoder on unified memory, overlapped CPU decoding
     * beats the serialized Vulkan decoder (gpu/CLIMB.md, 2026-12-16). Enable
     * it only on discrete GPUs (>= 2x CPU) or large unified APUs
     * (>= 4000 GMAC/s) with heavy decoders (dec_layers > 4, i.e. Cohere 2B). */
    int dec_fast = !c->is_unified
        ? (c->info.cpu_gmac <= 0.0 || c->info.gpu_gmac >= c->info.cpu_gmac * 2.0)
        : (c->info.gpu_gmac >= 4000.0 && m->co->dec_layers > 4u);
    int want_dec = (dec_fast && tier == PK_VK_TIER_2_Q8_DOT4X8 && c->has_dot4x8 && c->has_subg_shuffle
                    && de > 0 && we + de + headroom <= cap_vram);
    int pflags = PK_VK_PIPES_COHERE | (want_dec ? PK_VK_PIPES_DEC : 0);
    if (pk_vk_ensure_model_pipes(c, pflags, tier) != 0) {
        if (want_dec) {
            want_dec = 0;
            if (pk_vk_ensure_model_pipes(c, PK_VK_PIPES_COHERE, tier) != 0) {
                if (info_out) {
                    *info_out = gi;
                    info_out->status = PK_GPU_REJECTED;
                    snprintf(info_out->reason, sizeof info_out->reason,
                             "GPU pipeline compile failed");
                }
                return NULL;
            }
        } else {
            if (info_out) {
                *info_out = gi;
                info_out->status = PK_GPU_REJECTED;
                snprintf(info_out->reason, sizeof info_out->reason,
                         "GPU pipeline compile failed");
            }
            return NULL;
        }
    }

    vk_co_model *cm = get_co_model(c, m, tier, want_dec);
    if (!cm && want_dec) {
        want_dec = 0;
        cm = get_co_model(c, m, tier, 0);
    }
    if (!cm && !c->pinned_tier && tier != PK_VK_TIER_2_Q8_DOT4X8 && c->has_dot4x8) {
        tier = PK_VK_TIER_2_Q8_DOT4X8;
        snprintf(gi.tier, sizeof gi.tier, "%s", pk_vk_t2_label(c));
        gi.exact = c->exact_t2;
        want_dec = (dec_fast && c->has_subg_shuffle && de > 0 && we + de + headroom <= cap_vram);
        if (pk_vk_ensure_model_pipes(c, PK_VK_PIPES_COHERE | (want_dec ? PK_VK_PIPES_DEC : 0), tier) == 0)
            cm = get_co_model(c, m, tier, want_dec);
        if (!cm && want_dec) {
            want_dec = 0;
            if (pk_vk_ensure_model_pipes(c, PK_VK_PIPES_COHERE, tier) == 0)
                cm = get_co_model(c, m, tier, 0);
        }
    }
    if (!cm) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason,
                     "GPU weight upload failed");
        }
        return NULL;
    }

    pk_vk_cohere *g = calloc(1, sizeof *g);
    if (!g) { put_co_model(cm); return NULL; }
    g->c = c;
    g->cm = cm;
    g->info = gi;

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = c->qfam;

    uint32_t max_sets = cm->n_wbufs * CO_OUT_N + 32u;
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets * 6u };
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = max_sets;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;

    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    if (c->vkCreateCommandPool(c->dev, &cpci, NULL, &g->cp) != VK_SUCCESS
        || c->vkCreateDescriptorPool(c->dev, &dpci, NULL, &g->dp) != VK_SUCCESS
        || c->vkCreateFence(c->dev, &fci, NULL, &g->fen) != VK_SUCCESS) {
        pk_vk_cohere_free(g);
        return NULL;
    }
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = g->cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (c->vkAllocateCommandBuffers(c->dev, &cbai, &g->cmd) != VK_SUCCESS) {
        pk_vk_cohere_free(g);
        return NULL;
    }

    if (cm->has_dec) {
        uint32_t dec_sets = cm->n_wbufs * 6u + 24u;
        VkDescriptorPoolSize dec_dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, dec_sets * 12u };
        VkDescriptorPoolCreateInfo dec_dpci = {0};
        dec_dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        dec_dpci.maxSets = dec_sets;
        dec_dpci.poolSizeCount = 1;
        dec_dpci.pPoolSizes = &dec_dps;

        VkCommandBuffer dcbs[CO_DEC_MAX_BATCH + 2u];
        VkCommandBufferAllocateInfo dcbai = {0};
        dcbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        dcbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        dcbai.commandBufferCount = CO_DEC_MAX_BATCH + 2u;

        if (c->vkCreateCommandPool(c->dev, &cpci, NULL, &g->dec_cp) != VK_SUCCESS
            || c->vkCreateDescriptorPool(c->dev, &dec_dpci, NULL, &g->dec_dp) != VK_SUCCESS
            || c->vkCreateFence(c->dev, &fci, NULL, &g->dec_fen) != VK_SUCCESS) {
            pk_vk_cohere_free(g);
            return NULL;
        }
        dcbai.commandPool = g->dec_cp;
        if (c->vkAllocateCommandBuffers(c->dev, &dcbai, dcbs) != VK_SUCCESS) {
            pk_vk_cohere_free(g);
            return NULL;
        }
        g->dec_admit_cmd = dcbs[0];
        for (uint32_t i = 0; i <= CO_DEC_MAX_BATCH; i++)
            g->dec_cmds[i] = dcbs[1u + i];
    }

    if (info_out) *info_out = g->info;
    return g;
}

void pk_vk_cohere_free(pk_vk_cohere *g) {
    if (!g) return;
    pk_vk_ctx *c = g->c;
    if (c && c->dev) {
        free_dec_ws(g);
        free_ws(g);
        if (!c->lost) {             /* a lost device's objects are left alone (vk_device.c) */
            if (g->dec_fen) c->vkDestroyFence(c->dev, g->dec_fen, NULL);
            if (g->dec_dp)  c->vkDestroyDescriptorPool(c->dev, g->dec_dp, NULL);
            if (g->dec_cp)  c->vkDestroyCommandPool(c->dev, g->dec_cp, NULL);
            if (g->fen)     c->vkDestroyFence(c->dev, g->fen, NULL);
            if (g->dp)      c->vkDestroyDescriptorPool(c->dev, g->dp, NULL);
            if (g->cp)      c->vkDestroyCommandPool(c->dev, g->cp, NULL);
        }
    }
    put_co_model(g->cm);
    free(g);
}

int pk_vk_cohere_info(const pk_vk_cohere *g, pk_gpu_info *out) {
    return g && pk_vk_context_info(g->c, &g->info, out);
}

/* On the 12900HK the hybrid race can pick 14 for the cross
 * projections while the GPU is encoding. Six workers on the
 * decoder took 2.14 s against 2.33 for nano on 310 s of speech,
 * using half the CPU time (gpu/CLIMB.md, 2026-12-11). Limit this
 * to the tested topology and Xe path. With an explicit thread
 * count, fast and total are equal. */
int pk_vk_cohere_fast_cpu(const pk_vk_cohere *g, int fast, int total) {
    return fast == 6 && total == 14 && g->cm->tier == PK_VK_TIER_2_Q8_DOT4X8
        && g->c->pipes.gemm_t2.xe.rows;
}

int pk_vk_cohere_encode_batch(pk_vk_cohere *g, uint32_t B, const float *const *feats,
                              const uint32_t *T0s, float *const *x_outs,
                              float *const *hc_outs, float *const *hb_outs,
                              uint32_t *T3_outs) {
    if (!g || !feats || !T0s || !x_outs || B == 0 || B > PK_VK_ASR_MAX_BATCH)
        return -1;
    if (g->c->lost)                 /* nothing of a lost device's is touched again (vk_device.c) */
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
    if (ensure_ws(g, T0_max, B) != 0) return -1;

    pk_vk_ctx         *c    = g->c;
    const vk_co_model *cm   = g->cm;
    const pk_model    *m    = cm->m;
    const pk_coherew  *w    = m->co;
    const int          tier = cm->tier;
    const pk_vk_pipe  *gp   = gemm_pipe_for(c, tier);
    const uint32_t q_mode   = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 0u : 1u;
    const uint32_t ln_mode  = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1u : 2u;
    const float    f16_sc   = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1.0f : (1.0f / CO_FF_SCALE);
    const float    qk_sc    = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1.0f : CO_QK_SCALE;

    if (!w->has_align) need_hc = need_hb = 0;

    const uint32_t Ttot = B * T3_max;
    const uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    const uint32_t C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = D / H, K_dw = m->conv_kernel;
    const float    eps = w->rms_eps, qk_eps = eps * qk_sc * qk_sc;
    const float    scale = 1.0f / sqrtf((float)dk);
    const VkDeviceSize total_out_bytes = (VkDeviceSize)Ttot * D * sizeof(float);

    /* Stage all B chunks' mel features into b_in */
    const VkDeviceSize slot_in_bytes = (VkDeviceSize)T0_max * F0 * sizeof(float);
    for (uint32_t b = 0; b < B; b++) {
        memcpy((unsigned char *)g->b_in.mapped + b * slot_in_bytes,
               feats[b], (size_t)T0s[b] * F0 * sizeof(float));
    }
    if (!g->b_in.coherent && c->vkFlushMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_in.mem, 0, VK_WHOLE_SIZE };
        c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
    }

    VkCommandBuffer cmd = g->cmd;
    c->vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
    c->vkBeginCommandBuffer(cmd, &bi);

    /* 1. Subsampling per chunk (with SiLU) -> packed into b_x[b * T3_max ..] */
    for (uint32_t b = 0; b < B; b++) {
        const uint32_t t0 = T0s[b], t1 = (t0 + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = T3_lens[b];
        if (b > 0)
            pk_vk_barrier_compute_to_xfer(c, cmd);
        VkBufferCopy in_reg = { b * slot_in_bytes, 0, (VkDeviceSize)t0 * F0 * sizeof(float) };
        c->vkCmdCopyBuffer(cmd, g->b_in.buf, g->b_feat.buf, 1, &in_reg);
        pk_vk_barrier_xfer_to_compute(c, cmd);

        cmd_conv2d(c, cmd, g->ds_conv_0, t0, F0, C, cm->conv0_w, cm->conv0_b, 4u); /* SiLU */
        pk_vk_barrier_compute(c, cmd);
        cmd_conv2d(c, cmd, g->ds_conv_1, t1, F1, C, cm->dw1_w, cm->dw1_b, 1u);     /* dw */
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_s2, t2 * F2, C, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[cm->sub_pw1.buf_idx][CO_OUT_S1], &cm->sub_pw1, t2 * F2, cm->pw1_b, 8u); /* SiLU */
        pk_vk_barrier_compute(c, cmd);
        cmd_conv2d(c, cmd, g->ds_conv_1, t2, F2, C, cm->dw2_w, cm->dw2_b, 1u);     /* dw */
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_s2, t3 * F3, C, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[cm->sub_pw2.buf_idx][CO_OUT_S1], &cm->sub_pw2, t3 * F3, cm->pw2_b, 8u); /* SiLU */
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_s1, t3, F3 * C, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);

        if (B == 1u) {
            cmd_gemm(c, cmd, gp, g->ds_gemm_act[cm->sub_out.buf_idx][CO_OUT_X], &cm->sub_out, t3, cm->out_b, 0u);
            pk_vk_barrier_compute(c, cmd);
        } else {
            cmd_gemm(c, cmd, gp, g->ds_gemm_act[cm->sub_out.buf_idx][CO_OUT_O], &cm->sub_out, t3, cm->out_b, 0u);
            pk_vk_barrier_compute_to_xfer(c, cmd);
            VkDeviceSize dst_off = (VkDeviceSize)b * T3_max * D * sizeof(float);
            VkBufferCopy x_reg = { 0, dst_off, (VkDeviceSize)t3 * D * sizeof(float) };
            c->vkCmdCopyBuffer(cmd, g->b_o.buf, g->b_x.buf, 1, &x_reg);
            for (uint32_t pf = t3; pf < T3_max; pf++) {
                VkBufferCopy p_reg = { 0, dst_off + (VkDeviceSize)pf * D * sizeof(float), (VkDeviceSize)D * sizeof(float) };
                c->vkCmdCopyBuffer(cmd, g->b_o.buf, g->b_x.buf, 1, &p_reg);
            }
            pk_vk_barrier_xfer_to_compute(c, cmd);
        }
    }

    /* 2. All FastConformer layers in lockstep over Ttot = B * T3_max frames */
    double   spent = 0.0, longest = 0.0;
    uint32_t part_first = 0, parts = 1;
    uint32_t part_end = part_layers(g, Ttot, cm->n_layers);
    for (uint32_t l = 0; l < cm->n_layers; l++) {
        const vk_co_layer *L = &cm->layers[l];

        /* FF1 */
        cmd_ff(c, cmd, gp, g, Ttot, D, F, L->ff1_n,
               &L->ff1_gate, L->ff1_gate_b, &L->ff1_up, L->ff1_up_b, &L->ff1_down, L->ff1_down_b,
               ln_mode, eps, f16_sc);
        pk_vk_barrier_compute(c, cmd);

        /* Attention: RMSNorm -> Q,K,V -> QK-RMSNorm+RoPE -> FlashAttention -> O */
        cmd_rms(c, cmd, g->ds_ln_x, Ttot, D, L->att_n, ln_mode, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->q.buf_idx][CO_OUT_Q], &L->q, Ttot, CO_NO_BIAS, 0u);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->k.buf_idx][CO_OUT_K], &L->k, Ttot, CO_NO_BIAS, 0u);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->v.buf_idx][CO_OUT_V], &L->v, Ttot, CO_NO_BIAS, 0u);
        pk_vk_barrier_compute(c, cmd);

        {
            const pk_vk_pipe *qp = &c->pipes.cohere_qknorm_rope;
            pk_vk_pc_co_qk pc = { T3_max, D, H, dk, L->qn, L->kn, qk_eps,
                                  T3_lens[0], T3_lens[1], T3_lens[2], T3_lens[3] };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, qp->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, qp->pl, 0, 1, &g->ds_qknorm, 0, NULL);
            c->vkCmdPushConstants(cmd, qp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, 2u * H, T3_max, B);
        }
        pk_vk_barrier_compute(c, cmd);

        {
            const pk_vk_pipe *cw = (dk == 96u)  ? &c->pipes.cohere_attn_wmma96
                                 : (dk == 160u) ? &c->pipes.cohere_attn_wmma160 : NULL;
            if (cw && cw->pipe && g->ds_coattn_wmma) {
                const uint32_t q8_out = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1u : 0u;
                pk_vk_pc_co_attn_wmma pc = { T3_max, D, H, dk, scale,
                                             T3_lens[0], T3_lens[1], T3_lens[2], T3_lens[3], q8_out };
                c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cw->pipe);
                c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cw->pl, 0, 1, &g->ds_coattn_wmma, 0, NULL);
                c->vkCmdPushConstants(cmd, cw->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                c->vkCmdDispatch(cmd, H, (T3_max + 63u) / 64u, B);
                pk_vk_barrier_compute(c, cmd);
                if (!q8_out) {
                    cmd_qcast(c, cmd, g->ds_qcast_o, Ttot, D, q_mode, 0u);
                    pk_vk_barrier_compute(c, cmd);
                }
            } else {
                const pk_vk_pipe *ap = &c->pipes.cohere_attn;
                pk_vk_pc_co_attn pc = { T3_max, D, H, dk, scale,
                                        T3_lens[0], T3_lens[1], T3_lens[2], T3_lens[3] };
                c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ap->pipe);
                c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ap->pl, 0, 1, &g->ds_coattn, 0, NULL);
                c->vkCmdPushConstants(cmd, ap->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                c->vkCmdDispatch(cmd, H, (T3_max + 31u) / 32u, B);
                pk_vk_barrier_compute(c, cmd);
                cmd_qcast(c, cmd, g->ds_qcast_o, Ttot, D, q_mode, 0u);
                pk_vk_barrier_compute(c, cmd);
            }
        }
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->o.buf_idx][CO_OUT_X], &L->o, Ttot, L->o_b, 2u);
        pk_vk_barrier_compute(c, cmd);

        /* Convolution module */
        cmd_rms(c, cmd, g->ds_ln_x, Ttot, D, L->conv_n, ln_mode, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->pw1.buf_idx][CO_OUT_S1], &L->pw1, Ttot, L->pw1_b, 0u);
        pk_vk_barrier_compute(c, cmd);
        {
            const pk_vk_pipe *dp = &c->pipes.conv_glu_dw;
            pk_vk_pc_gludw pc = { T3_max, D, K_dw, L->dw, L->dw_b, ln_mode,
                                  T3_lens[0], T3_lens[1], T3_lens[2], T3_lens[3] };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dp->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, dp->pl, 0, 1, &g->ds_gludw, 0, NULL);
            c->vkCmdPushConstants(cmd, dp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, D / 32u, (T3_max + 15u) / 16u, B);
        }
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->pw2.buf_idx][CO_OUT_X], &L->pw2, Ttot, L->pw2_b, 2u);
        pk_vk_barrier_compute(c, cmd);

        /* FF2 */
        cmd_ff(c, cmd, gp, g, Ttot, D, F, L->ff2_n,
               &L->ff2_gate, L->ff2_gate_b, &L->ff2_up, L->ff2_up_b, &L->ff2_down, L->ff2_down_b,
               ln_mode, eps, f16_sc);

        /* Optional alignment taps (before final RMSNorm and before next layer writes b_x) */
        const int tap_c = need_hc && l == w->al.ctc_layer;
        const int tap_b = need_hb && l == w->al.boundary_layer;
        if (tap_c || tap_b) {
            pk_vk_barrier_compute_to_xfer(c, cmd);
            VkBufferCopy treg = { 0, 0, total_out_bytes };
            if (tap_c) c->vkCmdCopyBuffer(cmd, g->b_x.buf, g->b_hc.buf, 1, &treg);
            if (tap_b) c->vkCmdCopyBuffer(cmd, g->b_x.buf, g->b_hb.buf, 1, &treg);
            VkMemoryBarrier mb = {
                VK_STRUCTURE_TYPE_MEMORY_BARRIER, NULL,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT
            };
            c->vkCmdPipelineBarrier(cmd,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                    0, 1, &mb, 0, NULL, 0, NULL);
        } else {
            pk_vk_barrier_compute(c, cmd);
        }

        if (l + 1u == part_end && l + 1u < cm->n_layers) {
            if (run_part(g, cmd, l + 1u - part_first, Ttot, &spent, &longest) != 0)
                return -1;
            part_first = l + 1u;
            part_end = part_first + part_layers(g, Ttot, cm->n_layers - part_first);
            parts++;
            c->vkResetCommandBuffer(cmd, 0);
            c->vkBeginCommandBuffer(cmd, &bi);
        }
    }

    /* 3. Final RMSNorm (in-place FP32) */
    cmd_rms(c, cmd, g->ds_ln_x, Ttot, D, cm->enc_norm, 0u, eps);

    if (!pk_vk_buf_readable(c, &g->b_x)) {
        pk_vk_barrier_compute_to_xfer(c, cmd);
        VkBufferCopy reg = { 0, 0, total_out_bytes };
        c->vkCmdCopyBuffer(cmd, g->b_x.buf, g->b_out.buf, 1, &reg);
        pk_vk_barrier_xfer_to_host(c, cmd);
    } else {
        pk_vk_barrier_compute_to_host(c, cmd);
        if (need_hc || need_hb)
            pk_vk_barrier_xfer_to_host(c, cmd);
    }

    if (run_part(g, cmd, cm->n_layers - part_first, Ttot, &spent, &longest) != 0)
        return -1;
    if (pk_env_on("PIQUITO_GPU_PROFILE")) {
        fprintf(stderr, "vk cohere batch B=%u T3_max=%u (tier %d): %.2f ms (%.2f ms/chunk) in %u submission%s, the longest %.2f ms\n",
                B, T3_max, tier, spent * 1000.0, spent * 1000.0 / (double)B, parts, parts == 1u ? "" : "s",
                longest * 1000.0);
    }

    pk_vk_buf *rd = pk_vk_buf_readable(c, &g->b_x) ? &g->b_x : &g->b_out;
    if (!rd->coherent && c->vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, rd->mem, 0, VK_WHOLE_SIZE };
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    }
    if (need_hc && !g->b_hc.coherent && c->vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_hc.mem, 0, VK_WHOLE_SIZE };
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    }
    if (need_hb && !g->b_hb.coherent && c->vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_hb.mem, 0, VK_WHOLE_SIZE };
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    }

    const float *src_x  = (const float *)rd->mapped;
    const float *src_hc = need_hc ? (const float *)g->b_hc.mapped : NULL;
    const float *src_hb = need_hb ? (const float *)g->b_hb.mapped : NULL;
    for (uint32_t b = 0; b < B; b++) {
        const size_t off = (size_t)b * T3_max * D;
        const size_t bytes = (size_t)T3_lens[b] * D * sizeof(float);
        memcpy(x_outs[b], src_x + off, bytes);
        if (src_hc && hc_outs && hc_outs[b]) memcpy(hc_outs[b], src_hc + off, bytes);
        if (src_hb && hb_outs && hb_outs[b]) memcpy(hb_outs[b], src_hb + off, bytes);
        if (T3_outs) T3_outs[b] = T3_lens[b];
    }
    return 0;
}

uint32_t pk_vk_cohere_encode(pk_vk_cohere *g, const float *feat, uint32_t T0,
                             float *x_out, float *hc_out, float *hb_out) {
    uint32_t T3 = 0;
    float *hcs[1] = { hc_out };
    float *hbs[1] = { hb_out };
    if (pk_vk_cohere_encode_batch(g, 1u, &feat, &T0, &x_out,
                                  hc_out ? hcs : NULL, hb_out ? hbs : NULL, &T3) != 0)
        return 0;
    return T3;
}

/* ------------------------------------------- Vulkan batched GPU decoder --- */

int pk_vk_cohere_has_decoder(const pk_vk_cohere *g) {
    return g && g->cm && g->cm->has_dec && g->dec_cp && !g->c->lost;
}

int pk_vk_cohere_decode_setup(pk_vk_cohere *g, uint32_t n_slots, uint32_t max_A) {
    if (!pk_vk_cohere_has_decoder(g) || n_slots == 0 || n_slots > CO_DEC_MAX_BATCH || max_A == 0)
        return -1;
    uint32_t Ac = (max_A + 31u) & ~31u;
    if (Ac < 64u) Ac = 64u;
    if (n_slots <= g->dec_slots && Ac <= g->dec_max_A)
        return 0;

    uint32_t sc = n_slots > g->dec_slots ? n_slots : g->dec_slots;
    if (Ac < g->dec_max_A) Ac = g->dec_max_A;
    free_dec_ws(g);

    pk_vk_ctx         *c  = g->c;
    const vk_co_model *cm = g->cm;
    const pk_model    *m  = cm->m;
    const pk_coherew  *w  = m->co;
    const uint32_t D = m->d_model, H = w->H, P = w->P, V = w->V;
    const uint32_t QH = w->QH, KH = w->KH, HD = w->HD, Q = QH * HD, KV = KH * HD;
    const uint32_t DL = w->dec_layers, MT = w->max_tokens;
    const uint32_t o_w = Q > H ? Q : H;

    size_t sk_q_bytes = (size_t)sc * DL * KH * MT * HD;
    size_t sk_s_bytes = (size_t)sc * DL * KH * MT * 4u * sizeof(float);
    size_t ck_q_bytes = (size_t)sc * DL * QH * Ac * HD;
    size_t ck_s_bytes = (size_t)sc * DL * QH * Ac * 4u * sizeof(float);
    size_t part_bytes = (size_t)CO_DEC_MAX_BATCH * QH * CO_DEC_MAX_SPLITS * 130u * sizeof(float);

    size_t au_el = (size_t)((Ac + 127u) & ~127u) * (D > H ? D : H);
    if ((size_t)CO_DEC_MAX_BATCH * P > au_el) au_el = (size_t)CO_DEC_MAX_BATCH * P;
    if ((size_t)CO_DEC_MAX_BATCH * H > au_el) au_el = (size_t)CO_DEC_MAX_BATCH * H;
    if ((size_t)CO_DEC_MAX_BATCH * Q > au_el) au_el = (size_t)CO_DEC_MAX_BATCH * Q;

    if (c->max_ssbo_range > 0
        && (sk_q_bytes > c->max_ssbo_range || ck_q_bytes > c->max_ssbo_range))
        return -1;

    uint64_t need = 2ull * (sk_q_bytes + sk_s_bytes + ck_q_bytes + ck_s_bytes) + part_bytes
                  + (size_t)Ac * (D + H + 2u * Q) * sizeof(float)
                  + (size_t)CO_DEC_MAX_BATCH * (H + Q + o_w + 2u * KV + 2u * P + V + HD) * sizeof(float)
                  + au_el + (au_el / 32u) * sizeof(float) + 32ull * 1024ull * 1024ull;
    if (need > (pk_vk_avail_bytes(c) / 100ull) * 85ull)
        return -1;

    const VkFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    int ok = pk_vk_buf_alloc(c, &g->b_dec_meta,   (VkDeviceSize)CO_META_UINTS * sizeof(uint32_t), ssbo, 1) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_ex,     (VkDeviceSize)Ac * D * sizeof(float), ssbo, 1) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_xb,     (VkDeviceSize)Ac * H * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_xk,     (VkDeviceSize)Ac * Q * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_xv,     (VkDeviceSize)Ac * Q * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_h,      (VkDeviceSize)CO_DEC_MAX_BATCH * H * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_q,      (VkDeviceSize)CO_DEC_MAX_BATCH * Q * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_k,      (VkDeviceSize)CO_DEC_MAX_BATCH * KV * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_v,      (VkDeviceSize)CO_DEC_MAX_BATCH * KV * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_o,      (VkDeviceSize)CO_DEC_MAX_BATCH * o_w * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_g,      (VkDeviceSize)CO_DEC_MAX_BATCH * P * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_u,      (VkDeviceSize)CO_DEC_MAX_BATCH * P * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_cos,    (VkDeviceSize)CO_DEC_MAX_BATCH * (HD / 2u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_sin,    (VkDeviceSize)CO_DEC_MAX_BATCH * (HD / 2u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_au,     (VkDeviceSize)au_el, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_ad,     (VkDeviceSize)((au_el / 32u) + 16u) * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_logits, (VkDeviceSize)CO_DEC_MAX_BATCH * V * sizeof(float), ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_sk,     (VkDeviceSize)sk_q_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_sks,    (VkDeviceSize)sk_s_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_sv,     (VkDeviceSize)sk_q_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_svs,    (VkDeviceSize)sk_s_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_ck,     (VkDeviceSize)ck_q_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_cks,    (VkDeviceSize)ck_s_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_cv,     (VkDeviceSize)ck_q_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_cvs,    (VkDeviceSize)ck_s_bytes, ssbo, 0) == 0
          && pk_vk_buf_alloc(c, &g->b_dec_part,   (VkDeviceSize)part_bytes, ssbo, 0) == 0;
    if (!ok) { free_dec_ws(g); return -1; }

    c->vkResetDescriptorPool(c->dev, g->dec_dp, 0);
    g->ds_dec_big_xb      = alloc_ds(c, g->dec_dp, c->pipes.gemm_t2.dsl);
    g->ds_dec_head        = alloc_ds(c, g->dec_dp, c->pipes.dec_q8_gemm.dsl);
    g->ds_dec_qcast_ex    = alloc_ds(c, g->dec_dp, c->pipes.quant_cast.dsl);
    g->ds_dec_qcast_xb    = alloc_ds(c, g->dec_dp, c->pipes.quant_cast.dsl);
    g->ds_dec_embed       = alloc_ds(c, g->dec_dp, c->pipes.dec_embed.dsl);
    g->ds_dec_rms         = alloc_ds(c, g->dec_dp, c->pipes.layernorm.dsl);
    g->ds_dec_rms_o       = alloc_ds(c, g->dec_dp, c->pipes.layernorm.dsl);
    g->ds_dec_self_kv     = alloc_ds(c, g->dec_dp, c->pipes.dec_kv_store.dsl);
    g->ds_dec_cross_kv    = alloc_ds(c, g->dec_dp, c->pipes.dec_kv_store.dsl);
    g->ds_dec_self_attn   = alloc_ds(c, g->dec_dp, c->pipes.dec_attn_q8.dsl);
    g->ds_dec_cross_qnorm = alloc_ds(c, g->dec_dp, c->pipes.dec_util.dsl);
    g->ds_dec_cross_attn  = alloc_ds(c, g->dec_dp, c->pipes.dec_attn_q8.dsl);
    g->ds_dec_reduce      = alloc_ds(c, g->dec_dp, c->pipes.dec_attn_reduce.dsl);
    g->ds_dec_swiglu      = alloc_ds(c, g->dec_dp, c->pipes.cohere_swiglu.dsl);
    g->ds_dec_argmax      = alloc_ds(c, g->dec_dp, c->pipes.dec_util.dsl);
    if (!g->ds_dec_big_xb || !g->ds_dec_head || !g->ds_dec_qcast_ex || !g->ds_dec_qcast_xb
        || !g->ds_dec_embed || !g->ds_dec_rms || !g->ds_dec_rms_o
        || !g->ds_dec_self_kv || !g->ds_dec_cross_kv || !g->ds_dec_self_attn
        || !g->ds_dec_cross_qnorm || !g->ds_dec_cross_attn || !g->ds_dec_reduce
        || !g->ds_dec_swiglu || !g->ds_dec_argmax) {
        free_dec_ws(g); return -1;
    }

    for (uint32_t bi = 0; bi < cm->n_wbufs; bi++) {
        g->ds_dec_qkv[bi]    = alloc_ds(c, g->dec_dp, c->pipes.dec_q8_qkv.dsl);
        g->ds_dec_gemm_h[bi] = alloc_ds(c, g->dec_dp, c->pipes.dec_q8_gemm.dsl);
        g->ds_dec_gemm_q[bi] = alloc_ds(c, g->dec_dp, c->pipes.dec_q8_gemm.dsl);
        g->ds_dec_pair[bi]   = alloc_ds(c, g->dec_dp, c->pipes.dec_q8_pair.dsl);
        g->ds_dec_big_xk[bi] = alloc_ds(c, g->dec_dp, c->pipes.gemm_t2.dsl);
        g->ds_dec_big_xv[bi] = alloc_ds(c, g->dec_dp, c->pipes.gemm_t2.dsl);
        if (!g->ds_dec_qkv[bi] || !g->ds_dec_gemm_h[bi] || !g->ds_dec_gemm_q[bi]
            || !g->ds_dec_pair[bi] || !g->ds_dec_big_xk[bi] || !g->ds_dec_big_xv[bi]) {
            free_dec_ws(g); return -1;
        }
        { VkBuffer b[7] = { cm->w_bufs[bi].buf, cm->f_buf.buf, g->b_dec_au.buf, g->b_dec_ad.buf,
                            g->b_dec_q.buf, g->b_dec_k.buf, g->b_dec_v.buf };
          pk_vk_write_ds(c, g->ds_dec_qkv[bi], 7, b); }
        { VkBuffer b[5] = { cm->w_bufs[bi].buf, cm->f_buf.buf, g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_h.buf };
          pk_vk_write_ds(c, g->ds_dec_gemm_h[bi], 5, b); }
        { VkBuffer b[5] = { cm->w_bufs[bi].buf, cm->f_buf.buf, g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_q.buf };
          pk_vk_write_ds(c, g->ds_dec_gemm_q[bi], 5, b); }
        { VkBuffer b[6] = { cm->w_bufs[bi].buf, cm->f_buf.buf, g->b_dec_au.buf, g->b_dec_ad.buf,
                            g->b_dec_g.buf, g->b_dec_u.buf };
          pk_vk_write_ds(c, g->ds_dec_pair[bi], 6, b); }
        { VkBuffer b[5] = { cm->w_bufs[bi].buf, cm->f_buf.buf, g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_xk.buf };
          pk_vk_write_ds(c, g->ds_dec_big_xk[bi], 5, b); }
        { VkBuffer b[5] = { cm->w_bufs[bi].buf, cm->f_buf.buf, g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_xv.buf };
          pk_vk_write_ds(c, g->ds_dec_big_xv[bi], 5, b); }
    }

    { VkBuffer b[5] = { cm->w_bufs[cm->bridge.buf_idx].buf, cm->f_buf.buf,
                        g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_xb.buf };
      pk_vk_write_ds(c, g->ds_dec_big_xb, 5, b); }
    { VkBuffer b[5] = { cm->w_bufs[cm->dec_head.buf_idx].buf, cm->f_buf.buf,
                        g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_logits.buf };
      pk_vk_write_ds(c, g->ds_dec_head, 5, b); }
    { VkBuffer b[3] = { g->b_dec_ex.buf, g->b_dec_au.buf, g->b_dec_ad.buf };
      pk_vk_write_ds(c, g->ds_dec_qcast_ex, 3, b); }
    { VkBuffer b[3] = { g->b_dec_xb.buf, g->b_dec_au.buf, g->b_dec_ad.buf };
      pk_vk_write_ds(c, g->ds_dec_qcast_xb, 3, b); }
    { VkBuffer b[8] = { cm->w_bufs[cm->dec_embed.buf_idx].buf, cm->f_buf.buf, g->b_dec_meta.buf,
                        g->b_dec_meta.buf, g->b_dec_h.buf, g->b_dec_h.buf,
                        g->b_dec_cos.buf, g->b_dec_sin.buf };
      pk_vk_write_ds(c, g->ds_dec_embed, 8, b); }
    { VkBuffer b[5] = { g->b_dec_h.buf, cm->f_buf.buf, g->b_dec_h.buf, g->b_dec_au.buf, g->b_dec_ad.buf };
      pk_vk_write_ds(c, g->ds_dec_rms, 5, b); }
    { VkBuffer b[5] = { g->b_dec_o.buf, cm->f_buf.buf, g->b_dec_o.buf, g->b_dec_au.buf, g->b_dec_ad.buf };
      pk_vk_write_ds(c, g->ds_dec_rms_o, 5, b); }
    { VkBuffer b[11] = { g->b_dec_q.buf, g->b_dec_k.buf, g->b_dec_v.buf,
                         g->b_dec_sk.buf, g->b_dec_sks.buf, g->b_dec_sv.buf, g->b_dec_svs.buf,
                         cm->f_buf.buf, g->b_dec_cos.buf, g->b_dec_sin.buf, g->b_dec_meta.buf };
      pk_vk_write_ds(c, g->ds_dec_self_kv, 11, b); }
    { VkBuffer b[11] = { g->b_dec_q.buf, g->b_dec_xk.buf, g->b_dec_xv.buf,
                         g->b_dec_ck.buf, g->b_dec_cks.buf, g->b_dec_cv.buf, g->b_dec_cvs.buf,
                         cm->f_buf.buf, g->b_dec_cos.buf, g->b_dec_sin.buf, g->b_dec_meta.buf };
      pk_vk_write_ds(c, g->ds_dec_cross_kv, 11, b); }
    { VkBuffer b[9] = { g->b_dec_q.buf, g->b_dec_sk.buf, g->b_dec_sks.buf,
                        g->b_dec_sv.buf, g->b_dec_svs.buf, g->b_dec_part.buf,
                        g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_meta.buf };
      pk_vk_write_ds(c, g->ds_dec_self_attn, 9, b); }
    { VkBuffer b[4] = { cm->f_buf.buf, g->b_dec_meta.buf, g->b_dec_q.buf, g->b_dec_meta.buf };
      pk_vk_write_ds(c, g->ds_dec_cross_qnorm, 4, b); }
    { VkBuffer b[9] = { g->b_dec_q.buf, g->b_dec_ck.buf, g->b_dec_cks.buf,
                        g->b_dec_cv.buf, g->b_dec_cvs.buf, g->b_dec_part.buf,
                        g->b_dec_au.buf, g->b_dec_ad.buf, g->b_dec_meta.buf };
      pk_vk_write_ds(c, g->ds_dec_cross_attn, 9, b); }
    { VkBuffer b[3] = { g->b_dec_part.buf, g->b_dec_au.buf, g->b_dec_ad.buf };
      pk_vk_write_ds(c, g->ds_dec_reduce, 3, b); }
    { VkBuffer b[5] = { g->b_dec_g.buf, g->b_dec_u.buf, g->b_dec_o.buf, g->b_dec_au.buf, g->b_dec_ad.buf };
      pk_vk_write_ds(c, g->ds_dec_swiglu, 5, b); }
    { VkBuffer b[4] = { g->b_dec_logits.buf, g->b_dec_meta.buf, g->b_dec_h.buf, g->b_dec_meta.buf };
      pk_vk_write_ds(c, g->ds_dec_argmax, 4, b); }

    g->dec_slots = sc;
    g->dec_max_A = Ac;
    return 0;
}

static void record_dec_pass_cmds(pk_vk_cohere *g, VkCommandBuffer cmd, uint32_t n_run, int last_only) {
    pk_vk_ctx         *c  = g->c;
    const vk_co_model *cm = g->cm;
    const pk_coherew  *w  = cm->m->co;
    const uint32_t H = w->H, P = w->P, V = w->V, QH = w->QH, KH = w->KH, HD = w->HD;
    const uint32_t DL = w->dec_layers, MT = w->max_tokens, Ac = g->dec_max_A;
    const float eps = w->dec_rms_eps, scale = 1.0f / sqrtf((float)HD);
    uint32_t eps_u32 = 0u;
    memcpy(&eps_u32, &eps, sizeof eps_u32);

    /* Embed step + RoPE cos/sin */
    {
        const pk_vk_pipe *p = &c->pipes.dec_embed;
        pk_vk_pc_dec_embed pc = { n_run, H, HD, 0u, cm->dec_embed.w_off, cm->dec_embed.ws_off,
                                  cm->dec_rope_off, (uint32_t)cm->dec_embed_f32 };
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_embed, 0, NULL);
        c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        c->vkCmdDispatch(cmd, n_run, 1u, 1u);
    }
    pk_vk_barrier_compute(c, cmd);

    uint32_t base_wg      = QH * n_run;
    uint32_t cross_splits = (base_wg < 64u) ? ((64u + base_wg - 1u) / base_wg) : 1u;
    if (cross_splits > CO_DEC_MAX_SPLITS) cross_splits = CO_DEC_MAX_SPLITS;
    uint32_t self_splits  = last_only ? 1u : cross_splits;

    for (uint32_t l = 0; l < DL; l++) {
        const vk_co_dec_layer *L = &cm->dec_layers[l];

        /* Self-attention */
        cmd_rms(c, cmd, g->ds_dec_rms, n_run, H, L->self_n, 1u, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_qkv_dec(c, cmd, g->ds_dec_qkv[L->self_q.buf_idx], &L->self_q, &L->self_k, &L->self_v, n_run);
        pk_vk_barrier_compute(c, cmd);

        {
            const pk_vk_pipe *p = &c->pipes.dec_kv_store;
            pk_vk_pc_dec_kv pc = { 0u, n_run, 0u, l, DL, QH, KH, MT, 0u, L->self_qn, L->self_kn, 0u, eps };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_self_kv, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH + KH, n_run, 1u);
        }
        pk_vk_barrier_compute(c, cmd);

        {
            const pk_vk_pipe *p = &c->pipes.dec_attn_q8;
            pk_vk_pc_dec_attn pc = { l, DL, QH, KH, MT, self_splits, 0u, scale };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_self_attn, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH, n_run, self_splits);
        }
        pk_vk_barrier_compute(c, cmd);

        if (self_splits > 1u) {
            const pk_vk_pipe *p = &c->pipes.dec_attn_reduce;
            pk_vk_pc_dec_red pc = { QH, self_splits };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_reduce, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH, n_run, 1u);
            pk_vk_barrier_compute(c, cmd);
        }

        cmd_gemm_dec(c, cmd, g->ds_dec_gemm_h[L->self_o.buf_idx], &L->self_o, n_run, 2u);
        pk_vk_barrier_compute(c, cmd);

        /* Cross-attention (Q-RMSNorm -> Split-K INT8 cross-attn -> cross_o residual) */
        cmd_rms(c, cmd, g->ds_dec_rms, n_run, H, L->cross_n, 1u, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_dec(c, cmd, g->ds_dec_gemm_q[L->cross_q.buf_idx], &L->cross_q, n_run, 0u);
        pk_vk_barrier_compute(c, cmd);

        {
            const pk_vk_pipe *p = &c->pipes.dec_util;
            pk_vk_pc_dec_util pc = { 2u, n_run, QH, HD, L->cross_qn, eps_u32 };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_cross_qnorm, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH, n_run, 1u);
        }
        pk_vk_barrier_compute(c, cmd);

        {
            const pk_vk_pipe *p = &c->pipes.dec_attn_q8;
            pk_vk_pc_dec_attn pc = { l, DL, QH, QH, Ac, cross_splits, 1u, scale };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_cross_attn, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH, n_run, cross_splits);
        }
        pk_vk_barrier_compute(c, cmd);

        if (cross_splits > 1u) {
            const pk_vk_pipe *p = &c->pipes.dec_attn_reduce;
            pk_vk_pc_dec_red pc = { QH, cross_splits };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_reduce, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH, n_run, 1u);
            pk_vk_barrier_compute(c, cmd);
        }

        cmd_gemm_dec(c, cmd, g->ds_dec_gemm_h[L->cross_o.buf_idx], &L->cross_o, n_run, 2u);
        pk_vk_barrier_compute(c, cmd);

        /* SwiGLU MLP */
        cmd_rms(c, cmd, g->ds_dec_rms, n_run, H, L->mlp_n, 1u, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_pair_dec(c, cmd, g->ds_dec_pair[L->gate.buf_idx], &L->gate, &L->up, n_run);
        pk_vk_barrier_compute(c, cmd);
        cmd_swiglu(c, cmd, g->ds_dec_swiglu, n_run, P, 1u, 1.0f);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm_dec(c, cmd, g->ds_dec_gemm_h[L->down.buf_idx], &L->down, n_run, 2u);
        pk_vk_barrier_compute(c, cmd);
    }

    /* Final RMSNorm + output head + argmax */
    uint32_t head_T = last_only ? 1u : n_run;
    if (last_only) {
        pk_vk_barrier_compute_to_xfer(c, cmd);
        VkBufferCopy reg = { (VkDeviceSize)(n_run - 1u) * H * sizeof(float), 0, (VkDeviceSize)H * sizeof(float) };
        c->vkCmdCopyBuffer(cmd, g->b_dec_h.buf, g->b_dec_o.buf, 1, &reg);
        pk_vk_barrier_xfer_to_compute(c, cmd);
        cmd_rms(c, cmd, g->ds_dec_rms_o, 1u, H, cm->dec_norm_off, 1u, eps);
    } else {
        cmd_rms(c, cmd, g->ds_dec_rms, n_run, H, cm->dec_norm_off, 1u, eps);
    }
    pk_vk_barrier_compute(c, cmd);
    cmd_gemm_dec(c, cmd, g->ds_dec_head, &cm->dec_head, head_T, 0u);
    pk_vk_barrier_compute(c, cmd);
    {
        const pk_vk_pipe *p = &c->pipes.dec_util;
        pk_vk_pc_dec_util pc = { 0u, head_T, cm->dec_head.R, V, 48u, 0u };
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_argmax, 0, NULL);
        c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        c->vkCmdDispatch(cmd, head_T, 1u, 1u);
    }
    pk_vk_barrier_compute_to_host(c, cmd);
}

static int record_dec_step_cmd(pk_vk_cohere *g, uint32_t n_run) {
    pk_vk_ctx *c = g->c;
    VkCommandBuffer cmd = g->dec_cmds[n_run];
    c->vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL, 0, NULL };
    c->vkBeginCommandBuffer(cmd, &bi);
    record_dec_pass_cmds(g, cmd, n_run, 0);
    if (pk_vk_cmd_done(c, cmd) != 0)
        return -1;
    c->vkEndCommandBuffer(cmd);
    g->dec_recorded[n_run] = 1;
    return 0;
}

int pk_vk_cohere_decode_admit(pk_vk_cohere *g, uint32_t slot, const float *enc_x, uint32_t A,
                              const uint32_t *prompt, uint32_t P, uint32_t *first_tok_out) {
    if (!pk_vk_cohere_has_decoder(g) || !enc_x || !prompt || !first_tok_out)
        return -1;
    if (slot >= g->dec_slots || A == 0 || A > g->dec_max_A || P == 0 || P > CO_DEC_MAX_BATCH)
        return -1;

    pk_vk_ctx         *c  = g->c;
    const vk_co_model *cm = g->cm;
    const pk_model    *m  = cm->m;
    const pk_coherew  *w  = m->co;
    const uint32_t D = m->d_model, H = w->H, QH = w->QH, DL = w->dec_layers;
    const float eps = w->dec_rms_eps;
    const pk_vk_pipe *gp = &c->pipes.gemm_t2;

    memcpy(g->b_dec_ex.mapped, enc_x, (size_t)A * D * sizeof(float));
    if (!g->b_dec_ex.coherent && c->vkFlushMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_dec_ex.mem, 0, VK_WHOLE_SIZE };
        c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
    }

    uint32_t *meta = (uint32_t *)g->b_dec_meta.mapped;
    meta[64u + slot] = A;
    for (uint32_t i = 0; i < P; i++) {
        meta[0u  + i] = slot;
        meta[16u + i] = prompt[i];
        meta[32u + i] = i;
    }
    if (!g->b_dec_meta.coherent && c->vkFlushMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_dec_meta.mem, 0, VK_WHOLE_SIZE };
        c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
    }

    VkCommandBuffer cmd = g->dec_admit_cmd;
    c->vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
    c->vkBeginCommandBuffer(cmd, &bi);

    /* 1. Bridge + per-layer cross K/V pack */
    cmd_qcast(c, cmd, g->ds_dec_qcast_ex, A, D, 0u, 0u);
    pk_vk_barrier_compute(c, cmd);
    cmd_gemm(c, cmd, gp, g->ds_dec_big_xb, &cm->bridge, A, CO_NO_BIAS, 0u);
    pk_vk_barrier_compute(c, cmd);
    cmd_qcast(c, cmd, g->ds_dec_qcast_xb, A, H, 0u, 0u);
    pk_vk_barrier_compute(c, cmd);

    for (uint32_t l = 0; l < DL; l++) {
        const vk_co_dec_layer *L = &cm->dec_layers[l];
        cmd_gemm(c, cmd, gp, g->ds_dec_big_xk[L->cross_k.buf_idx], &L->cross_k, A, CO_NO_BIAS, 0u);
        cmd_gemm(c, cmd, gp, g->ds_dec_big_xv[L->cross_v.buf_idx], &L->cross_v, A, CO_NO_BIAS, 0u);
        pk_vk_barrier_compute(c, cmd);
        {
            const pk_vk_pipe *p = &c->pipes.dec_kv_store;
            pk_vk_pc_dec_kv pc = { 2u, A, slot, l, DL, QH, QH, g->dec_max_A, 0u, 0u, L->cross_kn, 0u, eps };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &g->ds_dec_cross_kv, 0, NULL);
            c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, QH, A, 1u);
        }
        pk_vk_barrier_compute(c, cmd);
    }

    /* 2. Prompt prefill (P tokens at pos = 0..P-1, head + argmax on row P - 1) */
    record_dec_pass_cmds(g, cmd, P, 1);

    if (pk_vk_cmd_done(c, cmd) != 0)
        return -1;
    c->vkEndCommandBuffer(cmd);
    if (pk_vk_submit_done(c, cmd, g->dec_fen) != 0)
        return -1;

    if (!g->b_dec_meta.coherent && c->vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_dec_meta.mem, 0, VK_WHOLE_SIZE };
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    }
    *first_tok_out = meta[48u];
    return 0;
}

int pk_vk_cohere_decode_step(pk_vk_cohere *g, uint32_t n_run, const uint32_t *slots,
                             const uint32_t *in_toks, const uint32_t *pos, uint32_t *out_toks) {
    if (!pk_vk_cohere_has_decoder(g) || !slots || !in_toks || !pos || !out_toks)
        return -1;
    if (n_run == 0 || n_run > CO_DEC_MAX_BATCH || n_run > g->dec_slots)
        return -1;

    pk_vk_ctx *c = g->c;
    const uint32_t MT = g->cm->m->co->max_tokens;
    uint32_t *meta = (uint32_t *)g->b_dec_meta.mapped;
    for (uint32_t i = 0; i < n_run; i++) {
        if (slots[i] >= g->dec_slots || pos[i] >= MT)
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
    if (pk_vk_submit_done(c, g->dec_cmds[n_run], g->dec_fen) != 0)
        return -1;

    if (!g->b_dec_meta.coherent && c->vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_dec_meta.mem, 0, VK_WHOLE_SIZE };
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    }
    memcpy(out_toks, meta + 48u, (size_t)n_run * sizeof(uint32_t));
    return 0;
}
