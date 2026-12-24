/* Parakeet TDT 0.6B (Ultra / v2 / v3) and Haas TDT (haas-ja-v1.5) FastConformer
 * encoder on Metal 4:
 * Runs 2D subsampling (with Haas's xscaling = sqrt(d_model) folded into
 * sub.out.{w,b}), sinusoidal relative positions (exact core/vmath.h), and all
 * 24 Conformer layers directly on .pkf int8 weights unpacked once to row-major
 * int8_t in unified memory, using W8A16-BF16 mpp::tensor_ops::matmul2d on
 * Apple10+ Neural Accelerators.
 *
 * Weights are cached read-only per (pk_model*, pk_mtl_ctx*, tier) and released
 * when pk_model_free() calls pk_mtl_parakeet_release().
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

static pthread_mutex_t g_mtl_asr_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_mtl_asr_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_mtl_asr_mu); }

typedef struct {
    uint64_t w_byte_off;
    uint32_t ws_off;
    uint32_t R, K;
} mtl_mat;

typedef struct {
    uint32_t ff1_nw, ff1_nb, att_nw, att_nb, bias_u, bias_v;
    uint32_t conv_nw, conv_nb, dw, dw_b;
    uint32_t ff2_nw, ff2_nb, out_nw, out_nb;
    mtl_mat  ff1_up, ff1_down;
    mtl_mat  q, k, v, qkv, pos, o;
    mtl_mat  pw1, pw2;
    mtl_mat  ff2_up, ff2_down;
} mtl_layer;

typedef struct mtl_asr_model {
    const pk_model       *m;
    pk_mtl_ctx           *c;
    int                   tier;
    int                   refs;
    int                   released;
    struct mtl_asr_model *next;

    pk_mtl_buf w_buf;
    pk_mtl_buf f_buf;

    uint32_t conv0_w, conv0_b, dw1_w, dw1_b, pw1_b, dw2_w, dw2_b, pw2_b, out_b;
    mtl_mat  sub_pw1, sub_pw2, sub_out;
    mtl_layer *layers;
    uint32_t n_layers;
} mtl_asr_model;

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

static void free_asr_model(mtl_asr_model *am) {
    if (!am) return;
    pk_mtl_buf_free(am->c, &am->w_buf);
    pk_mtl_buf_free(am->c, &am->f_buf);
    free(am->layers);
    free(am);
}

static mtl_asr_model *upload_asr_model(pk_mtl_ctx *c, const pk_model *m, int tier) {
    const uint32_t L = m->n_layers, C = m->sub_channels, D = m->d_model, K_dw = m->conv_kernel;
    const uint32_t n_mats = 3u + L * 11u;
    mtl_asr_model *am   = calloc(1, sizeof *am);
    mat_plan      *plan = calloc(n_mats, sizeof *plan);
    if (!am || !plan) { free(am); free(plan); return NULL; }

    am->m = m; am->c = c; am->tier = tier; am->n_layers = L;
    am->layers = calloc(L, sizeof *am->layers);
    if (!am->layers) { free(am); free(plan); return NULL; }

    fvec fv = {0};
    int ok = 1;
    ok &= fvec_push(&fv, m->conv0_w, C * 9u, &am->conv0_w) == 0;
    ok &= fvec_push(&fv, m->conv0_b, C,      &am->conv0_b) == 0;
    ok &= fvec_push(&fv, m->dw1_w,   C * 9u, &am->dw1_w)   == 0;
    ok &= fvec_push(&fv, m->dw1_b,   C,      &am->dw1_b)   == 0;
    ok &= fvec_push(&fv, m->pw1_b,   C,      &am->pw1_b)   == 0;
    ok &= fvec_push(&fv, m->dw2_w,   C * 9u, &am->dw2_w)   == 0;
    ok &= fvec_push(&fv, m->dw2_b,   C,      &am->dw2_b)   == 0;
    ok &= fvec_push(&fv, m->pw2_b,   C,      &am->pw2_b)   == 0;
    ok &= fvec_push(&fv, m->out_b,   D,      &am->out_b)   == 0;

    uint32_t mi = 0;
    uint64_t w_total = 0;
#define ADD_MAT(SRC, DST) do { \
        plan[mi].src = &(SRC); \
        plan[mi].byte_off = w_total; \
        (DST).w_byte_off = w_total; \
        (DST).R = (SRC).rows; \
        (DST).K = (SRC).cols; \
        ok &= fvec_push(&fv, (SRC).s, (SRC).rows, &(DST).ws_off) == 0; \
        w_total += ((uint64_t)(SRC).rows * (SRC).cols + 255ull) & ~255ull; \
        mi++; \
    } while (0)

    ADD_MAT(m->sub_pw1, am->sub_pw1);
    ADD_MAT(m->sub_pw2, am->sub_pw2);
    ADD_MAT(m->sub_out, am->sub_out);
    for (uint32_t l = 0; l < L && ok; l++) {
        const pk_layer *sl = &m->layers[l];
        mtl_layer      *dl = &am->layers[l];
        ok &= fvec_push(&fv, sl->ff1_nw,  D,        &dl->ff1_nw)  == 0;
        ok &= fvec_push(&fv, sl->ff1_nb,  D,        &dl->ff1_nb)  == 0;
        ok &= fvec_push(&fv, sl->att_nw,  D,        &dl->att_nw)  == 0;
        ok &= fvec_push(&fv, sl->att_nb,  D,        &dl->att_nb)  == 0;
        ok &= fvec_push(&fv, sl->bias_u,  D,        &dl->bias_u)  == 0;
        ok &= fvec_push(&fv, sl->bias_v,  D,        &dl->bias_v)  == 0;
        ok &= fvec_push(&fv, sl->conv_nw, D,        &dl->conv_nw) == 0;
        ok &= fvec_push(&fv, sl->conv_nb, D,        &dl->conv_nb) == 0;
        ok &= fvec_push(&fv, sl->dw,      D * K_dw, &dl->dw)      == 0;
        ok &= fvec_push(&fv, sl->dw_b,    D,        &dl->dw_b)    == 0;
        ok &= fvec_push(&fv, sl->ff2_nw,  D,        &dl->ff2_nw)  == 0;
        ok &= fvec_push(&fv, sl->ff2_nb,  D,        &dl->ff2_nb)  == 0;
        ok &= fvec_push(&fv, sl->out_nw,  D,        &dl->out_nw)  == 0;
        ok &= fvec_push(&fv, sl->out_nb,  D,        &dl->out_nb)  == 0;
        ADD_MAT(sl->ff1_up,   dl->ff1_up);
        ADD_MAT(sl->ff1_down, dl->ff1_down);
        ADD_MAT(sl->q,        dl->q);
        ADD_MAT(sl->k,        dl->k);
        ADD_MAT(sl->v,        dl->v);
        /* D % 32 == 0 guarantees D*D % 256 == 0, so q/k/v are contiguous in w_buf and f_buf. */
        dl->qkv.w_byte_off = dl->q.w_byte_off;
        dl->qkv.ws_off     = dl->q.ws_off;
        dl->qkv.R          = 3u * D;
        dl->qkv.K          = D;
        ADD_MAT(sl->pos,      dl->pos);
        ADD_MAT(sl->o,        dl->o);
        ADD_MAT(sl->pw1,      dl->pw1);
        ADD_MAT(sl->pw2,      dl->pw2);
        ADD_MAT(sl->ff2_up,   dl->ff2_up);
        ADD_MAT(sl->ff2_down, dl->ff2_down);
    }
#undef ADD_MAT

    if (!ok || pk_mtl_buf_alloc(c, &am->f_buf, (size_t)fv.len * sizeof(float)) != 0
        || pk_mtl_buf_alloc(c, &am->w_buf, (size_t)w_total) != 0) {
        free(fv.data); free(plan); free_asr_model(am);
        return NULL;
    }
    memcpy(am->f_buf.ptr, fv.data, (size_t)fv.len * sizeof(float));
    free(fv.data);

    int8_t *wdst = (int8_t *)am->w_buf.ptr;
    pk_mtl_unpack_item *uit = malloc(n_mats * sizeof *uit);
    if (uit) {
        for (uint32_t i = 0; i < n_mats; i++)
            uit[i] = (pk_mtl_unpack_item){ wdst + plan[i].byte_off, plan[i].src->q, plan[i].src->rows, plan[i].src->cols };
        pk_mtl_unpack_q8_many(uit, n_mats);
        free(uit);
    } else {
        for (uint32_t i = 0; i < n_mats; i++)
            pk_mtl_unpack_q8(wdst + plan[i].byte_off, plan[i].src->q, plan[i].src->rows, plan[i].src->cols);
    }

    free(plan);
    return am;
}

static mtl_asr_model *g_asr_cache = NULL;

static mtl_asr_model *get_asr_model(pk_mtl_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (mtl_asr_model *p = g_asr_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++; cache_unlock(); return p;
        }
    }
    cache_unlock();

    mtl_asr_model *am = upload_asr_model(c, m, tier);
    if (!am) return NULL;

    cache_lock();
    for (mtl_asr_model *p = g_asr_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++; cache_unlock(); free_asr_model(am); return p;
        }
    }
    am->refs = 1;
    am->next = g_asr_cache;
    g_asr_cache = am;
    cache_unlock();
    return am;
}

static void put_asr_model(mtl_asr_model *am) {
    if (!am) return;
    int do_free = 0;
    cache_lock();
    /* nothing finds a lost context's copy again: a reopened GPU uploads its own */
    if (--am->refs == 0 && (am->released || atomic_load(&am->c->lost))) {
        mtl_asr_model **pp = &g_asr_cache;
        while (*pp && *pp != am) pp = &(*pp)->next;
        if (*pp == am) *pp = am->next;
        do_free = 1;
    }
    cache_unlock();
    if (do_free) free_asr_model(am);
}

void pk_mtl_parakeet_release(const pk_model *m) {
    mtl_asr_model *dead = NULL;
    cache_lock();
    mtl_asr_model **pp = &g_asr_cache;
    while (*pp) {
        mtl_asr_model *p = *pp;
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
        mtl_asr_model *nx = dead->next;
        free_asr_model(dead);
        dead = nx;
    }
}

/* ------------------------------------------- per-transcriber workspace --- */

struct pk_mtl_asr {
    pk_mtl_ctx    *c;
    mtl_asr_model *am;
    pk_gpu_info    info;

    uint32_t max_T0, max_T3, max_B, pos_T3;

    pk_mtl_buf b_feat[PK_GPU_ASR_MAX_BATCH];
    pk_mtl_buf b_lens;
    pk_mtl_buf b_s1, b_s2;
    pk_mtl_buf b_x, b_q, b_o, b_p;
    pk_mtl_buf b_act_bf;   /* bfloat16 ping scratch feeding gemm_w8_bf16 */
    pk_mtl_buf b_act_bf2;  /* bfloat16 pong scratch for OUT_BF16 GEMMs (no A/Out alias) */
    pk_mtl_buf b_pe_f, b_pe_bf;
};

static void free_ws(pk_mtl_asr *g) {
    pk_mtl_ctx *c = g->c;
    for (int i = 0; i < PK_GPU_ASR_MAX_BATCH; i++)
        pk_mtl_buf_free(c, &g->b_feat[i]);
    pk_mtl_buf_free(c, &g->b_lens);
    pk_mtl_buf_free(c, &g->b_s1);
    pk_mtl_buf_free(c, &g->b_s2);
    pk_mtl_buf_free(c, &g->b_x);
    pk_mtl_buf_free(c, &g->b_q);
    pk_mtl_buf_free(c, &g->b_o);
    pk_mtl_buf_free(c, &g->b_p);
    pk_mtl_buf_free(c, &g->b_act_bf);
    pk_mtl_buf_free(c, &g->b_act_bf2);
    pk_mtl_buf_free(c, &g->b_pe_f);
    pk_mtl_buf_free(c, &g->b_pe_bf);
    g->max_T0 = g->max_T3 = g->max_B = g->pos_T3 = 0;
}

static int ensure_ws(pk_mtl_asr *g, uint32_t T0, uint32_t T3_stride, uint32_t B) {
    if (T0 <= g->max_T0 && T3_stride <= g->max_T3 && B <= g->max_B) return 0;
    uint32_t prev_T0 = g->max_T0, prev_T3 = g->max_T3, prev_B = g->max_B;
    free_ws(g);

    pk_mtl_ctx     *c = g->c;
    const pk_model *m = g->am->m;
    uint32_t T0c = T0 < 512u ? 512u : T0;
    if (T0c < T3_stride * 8u) T0c = T3_stride * 8u;
    if (T0c < prev_T0) T0c = prev_T0;
    uint32_t Bc = B < prev_B ? prev_B : B;
    uint32_t T1 = (T0c + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    if (T3 < T3_stride) T3 = T3_stride;
    if (T3 < prev_T3)   T3 = prev_T3;
    uint32_t Ttot = Bc * T3;
    uint32_t Rpos = 2u * T3 - 1u;
    uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    uint32_t C = m->sub_channels, D = m->d_model, F = m->ff_dim;

    size_t s1_el = (size_t)T1 * F1 * C;
    if ((size_t)Ttot * F > s1_el)       s1_el = (size_t)Ttot * F;
    if ((size_t)Ttot * 2u * D > s1_el)  s1_el = (size_t)Ttot * 2u * D;
    size_t s2_el = (size_t)T2 * F2 * C;
    if ((size_t)T3 * F3 * C > s2_el)    s2_el = (size_t)T3 * F3 * C;

    size_t act_el = (size_t)Ttot * F;
    if ((size_t)Ttot * D > act_el)      act_el = (size_t)Ttot * D;
    if ((size_t)T2 * F2 * C > act_el)   act_el = (size_t)T2 * F2 * C;
    if ((size_t)T3 * F3 * C > act_el)   act_el = (size_t)T3 * F3 * C;

    int ok = 1;
    for (uint32_t b = 0; b < Bc && ok; b++)
        ok &= pk_mtl_buf_alloc(c, &g->b_feat[b], (size_t)T0c * F0 * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_lens,   4u * sizeof(uint32_t)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_s1,     s1_el * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_s2,     s2_el * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_x,      (size_t)Ttot * D * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_q,      (size_t)Ttot * 3u * D * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_o,      (size_t)Ttot * D * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_p,      (size_t)(Rpos + 32u) * D * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_act_bf,  act_el * 2u) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_act_bf2, act_el * 2u) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_pe_f,    (size_t)Rpos * D * sizeof(float)) == 0;
    ok &= pk_mtl_buf_alloc(c, &g->b_pe_bf,  (size_t)Rpos * D * 2u) == 0;
    if (!ok) { free_ws(g); return -1; }
    g->max_T0 = T0c; g->max_T3 = T3; g->max_B = Bc;
    return 0;
}

/* ------------------------------------------- kernel arg structs --- */

typedef struct { uint32_t T, D, w_off, b_off, mode; float eps; } ln_args;
typedef struct { uint32_t Ti, Fi, C, w_off, b_off, flags; } conv3x3_args;
typedef struct { uint32_t T_stride, D, K, dw_off, dwb_off, mode; } conv_glu_args;
typedef struct { uint32_t T_stride, D, S_in, H, dk, bu_off, bv_off; float scale; uint32_t out_bf; } rel_attn_args;

static void enc_ln(pk_mtl_asr *g, id<MTLComputeCommandEncoder> enc,
                   const pk_mtl_buf *X, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                   uint32_t T, uint32_t D, uint32_t w_off, uint32_t b_off, uint32_t mode, float eps) {
    ln_args a = { T, D, w_off, b_off, mode, eps };
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.layernorm];
    [enc setBuffer:(__bridge id<MTLBuffer>)X->buf             offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)g->am->f_buf.buf   offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutF->buf          offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutBF->buf         offset:0 atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void enc_conv2d(pk_mtl_asr *g, id<MTLComputeCommandEncoder> enc,
                       const pk_mtl_buf *In, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                       uint32_t Ti, uint32_t Fi, uint32_t C, uint32_t w_off, uint32_t b_off, uint32_t flags) {
    conv3x3_args a = { Ti, Fi, C, w_off, b_off, flags };
    uint32_t Fo = (Fi + 1u) / 2u, To = (Ti + 1u) / 2u;
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.conv3x3s2];
    [enc setBuffer:(__bridge id<MTLBuffer>)In->buf          offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)g->am->f_buf.buf offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutF->buf        offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutBF->buf       offset:0 atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake((C + 63u) / 64u, Fo, (To + 3u) / 4u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
}

static void enc_gemm(pk_mtl_asr *g, id<MTLComputeCommandEncoder> enc, const mtl_mat *mat,
                     const pk_mtl_buf *A_bf, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                     uint32_t T, uint32_t bias_off, uint32_t flags) {
    pk_mtl_encode_gemm(g->c, (__bridge void *)enc,
                       &g->am->w_buf, &g->am->f_buf, A_bf, OutF, OutBF,
                       mat->R, mat->K, T, mat->R, mat->w_byte_off, mat->ws_off, bias_off, flags);
}

/* ----------------------------------------------------------- public API --- */

static int asr_model_supported(const pk_model *m) {
    if (!m || m->diar || m->embedder || m->co || m->ga || m->qwen || m->encoder_coreml || m->n_layers == 0)
        return 0;
    const uint32_t F0 = m->n_mels, C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = H ? D / H : 0;
    if (F0 < 8 || (F0 & 7u) != 0) return 0;
    if (C < 32 || (C & 31u) != 0) return 0;
    if (D < 32 || D > 4096 || (D & 31u) != 0) return 0;
    if (F < 32 || (F & 31u) != 0) return 0;
    if (((F0 / 8u) * C) % 32u != 0) return 0;
    if (dk < 16 || dk > 128 || (dk & 15u) != 0 || H * dk != D) return 0;
    if (m->conv_kernel < 1 || m->conv_kernel > 17 || (m->conv_kernel & 1u) == 0) return 0;
    return 1;
}

static uint64_t estimate_weight_bytes(const pk_model *m) {
    uint64_t n = (uint64_t)m->sub_pw1.rows * m->sub_pw1.cols
               + (uint64_t)m->sub_pw2.rows * m->sub_pw2.cols
               + (uint64_t)m->sub_out.rows * m->sub_out.cols;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pk_layer *L = &m->layers[l];
        n += (uint64_t)L->ff1_up.rows * L->ff1_up.cols + (uint64_t)L->ff1_down.rows * L->ff1_down.cols
           + (uint64_t)L->q.rows * L->q.cols + (uint64_t)L->k.rows * L->k.cols
           + (uint64_t)L->v.rows * L->v.cols + (uint64_t)L->pos.rows * L->pos.cols
           + (uint64_t)L->o.rows * L->o.cols + (uint64_t)L->pw1.rows * L->pw1.cols
           + (uint64_t)L->pw2.rows * L->pw2.cols
           + (uint64_t)L->ff2_up.rows * L->ff2_up.cols + (uint64_t)L->ff2_down.rows * L->ff2_down.cols;
    }
    return n;
}

pk_mtl_asr *pk_mtl_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!asr_model_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "model geometry not supported on Metal");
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
    if (!c) {
        if (info_out) *info_out = gi;
        return NULL;
    }
    if (mode == PK_GPU_MODE_AUTO && !gi.asr) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Metal GPU not enabled for ASR");
        }
        return NULL;
    }

    uint64_t need = estimate_weight_bytes(m) + 192ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_mtl_avail_bytes(c) / 100ull) * 85ull;
    if (need > cap) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "insufficient GPU memory");
        }
        return NULL;
    }

    mtl_asr_model *am = get_asr_model(c, m, c->tier);
    if (!am) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Metal weight unpack failed");
        }
        return NULL;
    }

    pk_mtl_asr *g = calloc(1, sizeof *g);
    if (!g) { put_asr_model(am); return NULL; }
    g->c = c; g->am = am; g->info = gi;
    if (info_out) *info_out = g->info;
    return g;
}

void pk_mtl_asr_free(pk_mtl_asr *g) {
    if (!g) return;
    free_ws(g);
    put_asr_model(g->am);
    free(g);
}

int pk_mtl_asr_info(const pk_mtl_asr *g, pk_gpu_info *out) {
    return g && pk_mtl_context_info(g->c, &g->info, out);
}

int pk_mtl_asr_encode_batch(pk_mtl_asr *g, uint32_t B, const float *const *feats,
                            const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs) {
    if (!g || !feats || !T0s || !x_outs || B == 0 || B > PK_GPU_ASR_MAX_BATCH)
        return -1;
    if (atomic_load(&g->c->lost))
        return -1;

    uint32_t T0_max = 0, T3_lens[4] = {0, 0, 0, 0}, T3_max = 0;
    for (uint32_t b = 0; b < B; b++) {
        if (!feats[b] || !x_outs[b] || T0s[b] == 0) return -1;
        if (T0s[b] > T0_max) T0_max = T0s[b];
        uint32_t t1 = (T0s[b] + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = (t2 + 1u) / 2u;
        T3_lens[b] = t3;
        if (t3 > T3_max) T3_max = t3;
    }
    uint32_t T3_stride = (T3_max + 31u) & ~31u;
    if (ensure_ws(g, T0_max, T3_stride, B) != 0) return -1;

    pk_mtl_ctx          *c  = g->c;
    const mtl_asr_model *am = g->am;
    const pk_model      *m  = am->m;
    const uint32_t Ttot = B * T3_stride;
    const uint32_t Rpos = 2u * T3_stride - 1u;
    const uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    const uint32_t C = m->sub_channels, D = m->d_model, H = m->n_heads, dk = D / H, K_dw = m->conv_kernel;
    const float eps = m->ln_eps, scale = 1.0f / sqrtf((float)dk);
    const double t_start = pk_env_on("PIQUITO_GPU_PROFILE") ? pk_os_now() : 0.0;

    memcpy(g->b_lens.ptr, T3_lens, sizeof T3_lens);
    for (uint32_t b = 0; b < B; b++)
        memcpy(g->b_feat[b].ptr, feats[b], (size_t)T0s[b] * F0 * sizeof(float));

    /* Compute exact sinusoidal relative position table on CPU once per T3_stride */
    int need_pe_cast = 0;
    if (g->pos_T3 != T3_stride) {
        float *pe = (float *)g->b_pe_f.ptr;
        const uint32_t D2 = D / 2u;
        for (uint32_t r = 0; r < Rpos; r++) {
            float pos = (float)((int32_t)T3_stride - 1 - (int32_t)r);
            for (uint32_t k = 0; k < D2; k++)
                pk_sincosf(pos * m->pos_freq[k], &pe[(size_t)r * D + 2u * k], &pe[(size_t)r * D + 2u * k + 1u]);
        }
        need_pe_cast = 1;
        g->pos_T3 = T3_stride;
    }

    /* Zero padded rows of b_x (only the tail rows beyond T3_lens[b]) */
    for (uint32_t b = 0; b < B; b++) {
        if (T3_lens[b] < T3_stride) {
            memset((float *)g->b_x.ptr + ((size_t)b * T3_stride + T3_lens[b]) * D,
                   0, (size_t)(T3_stride - T3_lens[b]) * D * sizeof(float));
        }
    }

    const int use_nax_attn = c->has_apple10 && dk == 128u && c->pso.rel_attn_nax_dk128 != NULL;
    if (use_nax_attn)
        memset((uint16_t *)g->b_p.ptr + (size_t)Rpos * D, 0, (size_t)32u * D * sizeof(uint16_t));

    void *cb = pk_mtl_cb_begin(c);
    if (!cb) return -1;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];

        if (need_pe_cast)
            pk_mtl_encode_cast_bf16(c, (__bridge void *)enc, &g->b_pe_f, &g->b_pe_bf, Rpos * D, 0u);

        /* 1. Subsampling per chunk -> packed into b_x[b * T3_stride ..] */
        for (uint32_t b = 0; b < B; b++) {
            const uint32_t t0 = T0s[b], t1 = (t0 + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = T3_lens[b];
            enc_conv2d(g, enc, &g->b_feat[b], &g->b_s1, &g->b_act_bf, t0, F0, C, am->conv0_w, am->conv0_b, 2u);
            enc_conv2d(g, enc, &g->b_s1,      &g->b_s2, &g->b_act_bf, t1, F1, C, am->dw1_w,   am->dw1_b,   1u | 8u);
            enc_gemm(g, enc, &am->sub_pw1, &g->b_act_bf, &g->b_s1, &g->b_act_bf, t2 * F2, am->pw1_b, 1u | 4u);
            enc_conv2d(g, enc, &g->b_s1,      &g->b_s2, &g->b_act_bf, t2, F2, C, am->dw2_w,   am->dw2_b,   1u | 8u);
            enc_gemm(g, enc, &am->sub_pw2, &g->b_act_bf, &g->b_s1, &g->b_act_bf2, t3 * F3, am->pw2_b, 1u | 4u | 32u);
            /* sub_out -> b_x at offset b * T3_stride * D floats */
            const size_t x_byte_off = (size_t)b * T3_stride * D * sizeof(float);
            if (b == 0) {
                enc_gemm(g, enc, &am->sub_out, &g->b_act_bf2, &g->b_x, &g->b_act_bf, t3, am->out_b, 1u);
            } else {
                enc_gemm(g, enc, &am->sub_out, &g->b_act_bf2, &g->b_o, &g->b_act_bf, t3, am->out_b, 1u);
                [enc endEncoding];
                id<MTLBlitCommandEncoder> blit = [mcb blitCommandEncoder];
                [blit copyFromBuffer:(__bridge id<MTLBuffer>)g->b_o.buf sourceOffset:0
                            toBuffer:(__bridge id<MTLBuffer>)g->b_x.buf destinationOffset:x_byte_off
                                size:(size_t)t3 * D * sizeof(float)];
                [blit endEncoding];
                enc = [mcb computeCommandEncoder];
            }
        }

        /* 2. All 24 Conformer layers over Ttot = B * T3_stride */
        for (uint32_t l = 0; l < am->n_layers; l++) {
            const mtl_layer *L = &am->layers[l];

            /* FF1: LN -> b_act_bf -> ff1_up(SiLU, b_act_bf2) -> ff1_down(+x) */
            enc_ln(g, enc, &g->b_x, &g->b_x, &g->b_act_bf, Ttot, D, L->ff1_nw, L->ff1_nb, 1u, eps);
            enc_gemm(g, enc, &L->ff1_up,   &g->b_act_bf,  &g->b_s1, &g->b_act_bf2, Ttot, 0u, 8u | 32u);
            enc_gemm(g, enc, &L->ff1_down, &g->b_act_bf2, &g->b_x,  &g->b_act_bf,  Ttot, 0u, 2u);

            /* Attention: LN -> bfloat -> fused QKV -> pos -> rel_attn(bfloat) -> o(+x) */
            enc_ln(g, enc, &g->b_x, &g->b_x, &g->b_act_bf, Ttot, D, L->att_nw, L->att_nb, 1u, eps);
            if (use_nax_attn) {
                enc_gemm(g, enc, &L->qkv, &g->b_act_bf, &g->b_o, &g->b_q, Ttot, 0u, 32u);
                enc_gemm(g, enc, &L->pos, &g->b_pe_bf,  &g->b_o, &g->b_p, Rpos, 0u, 32u);
                rel_attn_args ra = { T3_stride, D, 3u * D, H, dk, L->bias_u, L->bias_v, scale, 1u };
                id<MTLBuffer> bq = (__bridge id<MTLBuffer>)g->b_q.buf;
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.rel_attn_nax_dk128];
                [enc setBuffer:bq                                      offset:0                           atIndex:0];
                [enc setBuffer:bq                                      offset:(NSUInteger)D * 2u          atIndex:1];
                [enc setBuffer:bq                                      offset:(NSUInteger)(2u * D) * 2u   atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_p.buf      offset:0                           atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)am->f_buf.buf   offset:0                           atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf offset:0                           atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_lens.buf   offset:0                           atIndex:6];
                [enc setBytes:&ra length:sizeof ra atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(H, (T3_stride + 31u) / 32u, B)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                enc_gemm(g, enc, &L->qkv, &g->b_act_bf, &g->b_q, &g->b_act_bf, Ttot, 0u, 0u);
                enc_gemm(g, enc, &L->pos, &g->b_pe_bf,  &g->b_p, &g->b_act_bf, Rpos, 0u, 0u);
                rel_attn_args ra = { T3_stride, D, 3u * D, H, dk, L->bias_u, L->bias_v, scale, 1u };
                id<MTLBuffer> bq = (__bridge id<MTLBuffer>)g->b_q.buf;
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.rel_attn];
                [enc setBuffer:bq                                      offset:0                           atIndex:0];
                [enc setBuffer:bq                                      offset:(NSUInteger)D * 4u          atIndex:1];
                [enc setBuffer:bq                                      offset:(NSUInteger)(2u * D) * 4u   atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_p.buf      offset:0                           atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)am->f_buf.buf   offset:0                           atIndex:4];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_o.buf      offset:0                           atIndex:5];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf offset:0                           atIndex:6];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_lens.buf   offset:0                           atIndex:7];
                [enc setBytes:&ra length:sizeof ra atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(H, (T3_stride + 31u) / 32u, B)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
            enc_gemm(g, enc, &L->o, &g->b_act_bf, &g->b_x, &g->b_act_bf, Ttot, 0u, 2u);

            /* Conv module: LN -> bfloat -> pw1 -> conv_glu_dw(bfloat) -> pw2(+x) */
            enc_ln(g, enc, &g->b_x, &g->b_x, &g->b_act_bf, Ttot, D, L->conv_nw, L->conv_nb, 1u, eps);
            enc_gemm(g, enc, &L->pw1, &g->b_act_bf, &g->b_s1, &g->b_act_bf, Ttot, 0u, 0u);
            {
                conv_glu_args ca = { T3_stride, D, K_dw, L->dw, L->dw_b, 1u };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.conv_glu_dw];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_s1.buf     offset:0 atIndex:0];
                [enc setBuffer:(__bridge id<MTLBuffer>)am->f_buf.buf   offset:0 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_o.buf      offset:0 atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf offset:0 atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_lens.buf   offset:0 atIndex:4];
                [enc setBytes:&ca length:sizeof ca atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(D / 32u, (T3_stride + 15u) / 16u, B)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            }
            enc_gemm(g, enc, &L->pw2, &g->b_act_bf, &g->b_x, &g->b_act_bf, Ttot, 0u, 2u);

            /* FF2: LN -> b_act_bf -> ff2_up(SiLU, b_act_bf2) -> ff2_down(+x) */
            enc_ln(g, enc, &g->b_x, &g->b_x, &g->b_act_bf, Ttot, D, L->ff2_nw, L->ff2_nb, 1u, eps);
            enc_gemm(g, enc, &L->ff2_up,   &g->b_act_bf,  &g->b_s1, &g->b_act_bf2, Ttot, 0u, 8u | 32u);
            enc_gemm(g, enc, &L->ff2_down, &g->b_act_bf2, &g->b_x,  &g->b_act_bf,  Ttot, 0u, 2u);

            /* Out LayerNorm (in-place FP32) */
            enc_ln(g, enc, &g->b_x, &g->b_x, &g->b_act_bf, Ttot, D, L->out_nw, L->out_nb, 0u, eps);
        }
        [enc endEncoding];
    }

    if (pk_mtl_cb_commit_wait(c, cb) != 0)
        return -1;

    for (uint32_t b = 0; b < B; b++) {
        memcpy(x_outs[b], (const float *)g->b_x.ptr + (size_t)b * T3_stride * D,
               (size_t)T3_lens[b] * D * sizeof(float));
        if (T3_outs) T3_outs[b] = T3_lens[b];
    }

    if (t_start > 0.0) {
        double ms = (pk_os_now() - t_start) * 1000.0;
        fprintf(stderr, "metal asr batch B=%u T3_max=%u: %.2f ms (%.2f ms/chunk)\n",
                B, T3_max, ms, ms / (double)B);
    }
    return 0;
}

uint32_t pk_mtl_asr_encode(pk_mtl_asr *g, const float *feat, uint32_t T0, float *x_out) {
    uint32_t T3 = 0;
    if (pk_mtl_asr_encode_batch(g, 1u, &feat, &T0, &x_out, &T3) != 0)
        return 0;
    return T3;
}
