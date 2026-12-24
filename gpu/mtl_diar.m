/* Nemotron-3 Diarization (Streaming Sortformer 31-layer RoPE Transformer +
 * upsampler + speaker head) on Metal 4 (W8A16-BF16 NAX).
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

static pthread_mutex_t g_mtl_diar_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_mtl_diar_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_mtl_diar_mu); }

typedef struct {
    uint64_t w_byte_off;
    uint32_t ws_off;
    uint32_t R, K;
} mtl_mat;

typedef struct {
    uint32_t att_nw, att_nb, o_b;
    uint32_t ff_nw, ff_nb, up_b, down_b;
    mtl_mat  q, k, v, qkv, o, up, down;
} mtl_tlayer;

typedef struct mtl_diar_model {
    const pk_model        *m;
    pk_mtl_ctx            *c;
    int                    tier;
    int                    refs;
    int                    released;
    struct mtl_diar_model *next;

    pk_mtl_buf w_buf, f_buf, b_cosr, b_sinr;
    uint32_t   tmax;

    uint32_t   embed_nw, embed_nb, final_nw, final_nb;
    uint32_t   proj_b, up_b, head_hidden_b, head_out_b;
    mtl_mat    proj, up, head_hidden, head_out;
    mtl_tlayer *layers;
    uint32_t   n_layers;
} mtl_diar_model;

typedef struct { float *data; uint32_t len, cap; } fvec;

static int fvec_push(fvec *v, const float *src, uint32_t n, uint32_t *off_out) {
    if (v->len + n > v->cap) {
        uint32_t ncap = v->cap ? v->cap * 2u : 32768u;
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

static void free_diar_model(mtl_diar_model *dm) {
    if (!dm) return;
    pk_mtl_buf_free(dm->c, &dm->w_buf);
    pk_mtl_buf_free(dm->c, &dm->f_buf);
    pk_mtl_buf_free(dm->c, &dm->b_cosr);
    pk_mtl_buf_free(dm->c, &dm->b_sinr);
    free(dm->layers);
    free(dm);
}

static mtl_diar_model *upload_diar_model(pk_mtl_ctx *c, const pk_model *m, int tier) {
    const pk_diarw *w = &m->dw;
    const uint32_t L = m->n_layers, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = D / H, h2 = dk / 2u;
    const uint32_t P = w->proj_dim, U = w->upsample, S16 = (w->n_spk + 15u) & ~15u;
    const uint32_t tmax = w->cache_len + w->fifo_len + w->chunk_left + w->chunk_len + w->chunk_right;
    const uint32_t n_mats = L * 6u + 4u;

    mtl_diar_model *dm   = calloc(1, sizeof *dm);
    mat_plan       *plan = calloc(n_mats, sizeof *plan);
    if (!dm || !plan) { free(dm); free(plan); return NULL; }

    dm->m = m; dm->c = c; dm->tier = tier; dm->tmax = tmax; dm->n_layers = L;
    dm->layers = calloc(L, sizeof *dm->layers);
    if (!dm->layers) { free(dm); free(plan); return NULL; }

    fvec fv = {0};
    int ok = 1;
    ok &= fvec_push(&fv, w->embed_nw,      D,     &dm->embed_nw)      == 0;
    ok &= fvec_push(&fv, w->embed_nb,      D,     &dm->embed_nb)      == 0;
    ok &= fvec_push(&fv, w->final_nw,      D,     &dm->final_nw)      == 0;
    ok &= fvec_push(&fv, w->final_nb,      D,     &dm->final_nb)      == 0;
    ok &= fvec_push(&fv, w->proj_b,        P,     &dm->proj_b)        == 0;
    ok &= fvec_push(&fv, w->up_b,          U * P, &dm->up_b)          == 0;
    ok &= fvec_push(&fv, w->head_hidden_b, P,     &dm->head_hidden_b) == 0;
    ok &= fvec_push(&fv, w->head_out_b,    S16,   &dm->head_out_b)    == 0;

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

    for (uint32_t l = 0; l < L && ok; l++) {
        const pk_tlayer *sl = &w->layers[l];
        mtl_tlayer      *dl = &dm->layers[l];
        ok &= fvec_push(&fv, sl->att_nw, D, &dl->att_nw) == 0;
        ok &= fvec_push(&fv, sl->att_nb, D, &dl->att_nb) == 0;
        ok &= fvec_push(&fv, sl->o_b,    D, &dl->o_b)    == 0;
        ok &= fvec_push(&fv, sl->ff_nw,  D, &dl->ff_nw)  == 0;
        ok &= fvec_push(&fv, sl->ff_nb,  D, &dl->ff_nb)  == 0;
        ok &= fvec_push(&fv, sl->up_b,   F, &dl->up_b)   == 0;
        ok &= fvec_push(&fv, sl->down_b, D, &dl->down_b) == 0;
        ADD_MAT(sl->q,    dl->q);
        ADD_MAT(sl->k,    dl->k);
        ADD_MAT(sl->v,    dl->v);
        dl->qkv.w_byte_off = dl->q.w_byte_off;
        dl->qkv.ws_off     = dl->q.ws_off;
        dl->qkv.R          = 3u * D;
        dl->qkv.K          = D;
        ADD_MAT(sl->o,    dl->o);
        ADD_MAT(sl->up,   dl->up);
        ADD_MAT(sl->down, dl->down);
    }
    ADD_MAT(w->proj,        dm->proj);
    ADD_MAT(w->up,          dm->up);
    ADD_MAT(w->head_hidden, dm->head_hidden);
    ADD_MAT(w->head_out,    dm->head_out);
#undef ADD_MAT

    size_t rsz = (size_t)tmax * h2 * sizeof(float);
    if (!ok || pk_mtl_buf_alloc(c, &dm->f_buf, (size_t)fv.len * sizeof(float)) != 0
        || pk_mtl_buf_alloc(c, &dm->w_buf, (size_t)w_total) != 0
        || pk_mtl_buf_alloc(c, &dm->b_cosr, rsz) != 0
        || pk_mtl_buf_alloc(c, &dm->b_sinr, rsz) != 0) {
        free(fv.data); free(plan); free_diar_model(dm);
        return NULL;
    }
    memcpy(dm->f_buf.ptr, fv.data, (size_t)fv.len * sizeof(float));
    free(fv.data);

    float *cosr = (float *)dm->b_cosr.ptr, *sinr = (float *)dm->b_sinr.ptr;
    for (uint32_t t = 0; t < tmax; t++)
        for (uint32_t i = 0; i < h2; i++)
            pk_sincosf((float)t * w->rope_freq[i], &sinr[(size_t)t * h2 + i], &cosr[(size_t)t * h2 + i]);

    int8_t *wdst = (int8_t *)dm->w_buf.ptr;
    for (uint32_t i = 0; i < n_mats; i++)
        pk_mtl_unpack_q8(wdst + plan[i].byte_off, plan[i].src->q, plan[i].src->rows, plan[i].src->cols);

    free(plan);
    return dm;
}

static mtl_diar_model *g_diar_cache = NULL;

static mtl_diar_model *get_diar_model(pk_mtl_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (mtl_diar_model *p = g_diar_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++; cache_unlock(); return p;
        }
    }
    cache_unlock();

    mtl_diar_model *dm = upload_diar_model(c, m, tier);
    if (!dm) return NULL;

    cache_lock();
    for (mtl_diar_model *p = g_diar_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++; cache_unlock(); free_diar_model(dm); return p;
        }
    }
    dm->refs = 1; dm->next = g_diar_cache; g_diar_cache = dm;
    cache_unlock();
    return dm;
}

static void put_diar_model(mtl_diar_model *dm) {
    if (!dm) return;
    int do_free = 0;
    cache_lock();
    /* nothing finds a lost context's copy again: a reopened GPU uploads its own */
    if (--dm->refs == 0 && (dm->released || atomic_load(&dm->c->lost))) {
        mtl_diar_model **pp = &g_diar_cache;
        while (*pp && *pp != dm) pp = &(*pp)->next;
        if (*pp == dm) *pp = dm->next;
        do_free = 1;
    }
    cache_unlock();
    if (do_free) free_diar_model(dm);
}

void pk_mtl_diar_release(const pk_model *m) {
    mtl_diar_model *dead = NULL;
    cache_lock();
    mtl_diar_model **pp = &g_diar_cache;
    while (*pp) {
        mtl_diar_model *p = *pp;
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
        mtl_diar_model *nx = dead->next;
        free_diar_model(dead);
        dead = nx;
    }
}

struct pk_mtl_diar {
    pk_mtl_ctx     *c;
    mtl_diar_model *dm;
    pk_gpu_info     info;

    uint32_t   max_T;
    pk_mtl_buf b_x, b_q, b_k, b_v, b_o, b_u, b_act_bf, b_act_bf2;
};

static void free_ws(pk_mtl_diar *g) {
    pk_mtl_ctx *c = g->c;
    pk_mtl_buf_free(c, &g->b_x);
    pk_mtl_buf_free(c, &g->b_q);
    pk_mtl_buf_free(c, &g->b_k);
    pk_mtl_buf_free(c, &g->b_v);
    pk_mtl_buf_free(c, &g->b_o);
    pk_mtl_buf_free(c, &g->b_u);
    pk_mtl_buf_free(c, &g->b_act_bf);
    pk_mtl_buf_free(c, &g->b_act_bf2);
    g->max_T = 0;
}

static int ensure_ws(pk_mtl_diar *g, uint32_t T) {
    if (T <= g->max_T) return 0;
    free_ws(g);
    pk_mtl_ctx     *c = g->c;
    const pk_model *m = g->dm->m;
    const pk_diarw *w = &m->dw;
    uint32_t Tc = g->dm->tmax;
    if (T > Tc) Tc = T;
    const uint32_t D = m->d_model, F = m->ff_dim, P = w->proj_dim, U = w->upsample;
    const uint32_t S = w->n_spk, S16 = (S + 15u) & ~15u;

    size_t q_el = (size_t)Tc * 3u * D;
    if ((size_t)Tc * P > q_el) q_el = (size_t)Tc * P;
    size_t k_el = (size_t)U * Tc * S16;
    size_t v_el = (size_t)U * Tc * S;
    size_t o_el = (size_t)Tc * D;
    if ((size_t)U * Tc * P > o_el) o_el = (size_t)U * Tc * P;
    size_t u_el = (size_t)Tc * F;
    if ((size_t)Tc * 3u * P > u_el) u_el = (size_t)Tc * 3u * P;
    if ((size_t)U * Tc * P > u_el)  u_el = (size_t)U * Tc * P;
    size_t act_el = u_el > o_el ? u_el : o_el;
    if ((size_t)Tc * D > act_el) act_el = (size_t)Tc * D;

    int ok = pk_mtl_buf_alloc(c, &g->b_x,      (size_t)Tc * D * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_q,      q_el * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_k,      k_el * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_v,      v_el * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_o,      o_el * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_u,      u_el * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &g->b_act_bf,  act_el * 2u) == 0
          && pk_mtl_buf_alloc(c, &g->b_act_bf2, act_el * 2u) == 0;
    if (!ok) { free_ws(g); return -1; }
    g->max_T = Tc;
    return 0;
}

typedef struct { uint32_t T, D, w_off, b_off, mode; float eps; } ln_args;
typedef struct { uint32_t T, S_in, H, dk; } rope_qk_args;
typedef struct { uint32_t T, D, S_in, H, dk; float scale; uint32_t out_bf; } rope_attn_args;
typedef struct { uint32_t A, B, C, mode; } diar_ops_args;

static int diar_model_supported(const pk_model *m) {
    if (!m || !m->diar || m->n_layers == 0) return 0;
    const pk_diarw *w = &m->dw;
    const uint32_t D = m->d_model, F = m->ff_dim, H = m->n_heads, dk = H ? D / H : 0;
    const uint32_t P = w->proj_dim, U = w->upsample, S = w->n_spk;
    if (D < 32 || D > 4096 || (D & 31u) != 0) return 0;
    if (F < 32 || (F & 31u) != 0) return 0;
    if (dk < 16 || dk > 128 || (dk & 15u) != 0 || H * dk != D) return 0;
    if (P < 32 || (P & 31u) != 0 || U == 0 || S == 0) return 0;
    return 1;
}

static uint64_t estimate_weight_bytes(const pk_model *m) {
    const pk_diarw *w = &m->dw;
    uint64_t n = (uint64_t)w->proj.rows * w->proj.cols
               + (uint64_t)w->up.rows * w->up.cols
               + (uint64_t)w->head_hidden.rows * w->head_hidden.cols
               + (uint64_t)w->head_out.rows * w->head_out.cols;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pk_tlayer *L = &w->layers[l];
        n += (uint64_t)L->q.rows * L->q.cols + (uint64_t)L->k.rows * L->k.cols
           + (uint64_t)L->v.rows * L->v.cols + (uint64_t)L->o.rows * L->o.cols
           + (uint64_t)L->up.rows * L->up.cols + (uint64_t)L->down.rows * L->down.cols;
    }
    return n;
}

pk_mtl_diar *pk_mtl_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!diar_model_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "diarizer geometry not supported on Metal");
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

    uint64_t need = estimate_weight_bytes(m) + 128ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_mtl_avail_bytes(c) / 100ull) * 85ull;
    if (need > cap) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "insufficient GPU memory");
        }
        return NULL;
    }

    mtl_diar_model *dm = get_diar_model(c, m, c->tier);
    if (!dm) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "Metal weight unpack failed");
        }
        return NULL;
    }

    pk_mtl_diar *g = calloc(1, sizeof *g);
    if (!g) { put_diar_model(dm); return NULL; }
    g->c = c; g->dm = dm; g->info = gi;
    if (info_out) *info_out = g->info;
    return g;
}

void pk_mtl_diar_free(pk_mtl_diar *g) {
    if (!g) return;
    free_ws(g);
    put_diar_model(g->dm);
    free(g);
}

int pk_mtl_diar_info(const pk_mtl_diar *g, pk_gpu_info *out) {
    return g && pk_mtl_context_info(g->c, &g->info, out);
}

static void diar_ln(pk_mtl_diar *g, id<MTLComputeCommandEncoder> enc,
                    const pk_mtl_buf *X, const pk_mtl_buf *OutF,
                    uint32_t T, uint32_t D, uint32_t w_off, uint32_t b_off, uint32_t mode, float eps) {
    ln_args a = { T, D, w_off, b_off, mode, eps };
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)g->c->pso.layernorm];
    [enc setBuffer:(__bridge id<MTLBuffer>)X->buf             offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)g->dm->f_buf.buf   offset:0 atIndex:1];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutF->buf          offset:0 atIndex:2];
    [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf    offset:0 atIndex:3];
    [enc setBytes:&a length:sizeof a atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u) threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

static void diar_gemm(pk_mtl_diar *g, id<MTLComputeCommandEncoder> enc, const mtl_mat *mat,
                      const pk_mtl_buf *A_bf, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                      uint32_t T, uint32_t bias_off, uint32_t flags) {
    pk_mtl_encode_gemm(g->c, (__bridge void *)enc,
                       &g->dm->w_buf, &g->dm->f_buf, A_bf, OutF, OutBF,
                       mat->R, mat->K, T, mat->R, mat->w_byte_off, mat->ws_off, bias_off, flags);
}

int pk_mtl_diar_step(pk_mtl_diar *g, const float *in, uint32_t T, float *prob_out) {
    if (!g || !in || !prob_out || T == 0 || T > g->dm->tmax)
        return -1;
    if (atomic_load(&g->c->lost) || ensure_ws(g, T) != 0)
        return -1;

    pk_mtl_ctx           *c  = g->c;
    const mtl_diar_model *dm = g->dm;
    const pk_model       *m  = dm->m;
    const pk_diarw       *w  = &m->dw;
    const uint32_t D = m->d_model, H = m->n_heads, dk = D / H;
    const uint32_t P = w->proj_dim, U = w->upsample, S = w->n_spk, S16 = (S + 15u) & ~15u;
    const float eps = m->ln_eps, scale = 1.0f / sqrtf((float)dk);

    memcpy(g->b_q.ptr, in, (size_t)T * D * sizeof(float));

    void *cb = pk_mtl_cb_begin(c);
    if (!cb) return -1;

    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];

        diar_ln(g, enc, &g->b_q, &g->b_x, T, D, dm->embed_nw, dm->embed_nb, 0u, eps);

        const int use_nax_attn = c->has_apple10 && dk == 64u
                              && c->pso.rope_qk_bf != NULL && c->pso.rope_attn_nax_dk64 != NULL;

        for (uint32_t l = 0; l < dm->n_layers; l++) {
            const mtl_tlayer *L = &dm->layers[l];

            diar_ln(g, enc, &g->b_x, &g->b_x, T, D, L->att_nw, L->att_nb, 1u, eps);
            if (use_nax_attn) {
                diar_gemm(g, enc, &L->qkv, &g->b_act_bf, &g->b_o, &g->b_q, T, 0u, 32u);
                id<MTLBuffer> bq = (__bridge id<MTLBuffer>)g->b_q.buf;
                rope_qk_args rq = { T, 3u * D, H, dk };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.rope_qk_bf];
                [enc setBuffer:bq                                    offset:0                 atIndex:0];
                [enc setBuffer:bq                                    offset:(NSUInteger)D * 2 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)dm->b_cosr.buf offset:0                atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)dm->b_sinr.buf offset:0                atIndex:3];
                [enc setBytes:&rq length:sizeof rq atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H, (T + 7u) / 8u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                rope_attn_args ra = { T, D, 3u * D, H, dk, scale, 1u };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.rope_attn_nax_dk64];
                [enc setBuffer:bq                                      offset:0                         atIndex:0];
                [enc setBuffer:bq                                      offset:(NSUInteger)D * 2         atIndex:1];
                [enc setBuffer:bq                                      offset:(NSUInteger)(2u * D) * 2  atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf offset:0                         atIndex:3];
                [enc setBytes:&ra length:sizeof ra atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H, (T + 31u) / 32u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                diar_gemm(g, enc, &L->qkv, &g->b_act_bf, &g->b_q, &g->b_act_bf2, T, 0u, 0u);
                id<MTLBuffer> bq = (__bridge id<MTLBuffer>)g->b_q.buf;
                rope_qk_args rq = { T, 3u * D, H, dk };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.rope_qk];
                [enc setBuffer:bq                                    offset:0                 atIndex:0];
                [enc setBuffer:bq                                    offset:(NSUInteger)D * 4 atIndex:1];
                [enc setBuffer:(__bridge id<MTLBuffer>)dm->b_cosr.buf offset:0                atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)dm->b_sinr.buf offset:0                atIndex:3];
                [enc setBytes:&rq length:sizeof rq atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(H, (T + 7u) / 8u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                rope_attn_args ra = { T, D, 3u * D, H, dk, scale, 1u };
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.rope_attn];
                [enc setBuffer:bq                                      offset:0                         atIndex:0];
                [enc setBuffer:bq                                      offset:(NSUInteger)D * 4         atIndex:1];
                [enc setBuffer:bq                                      offset:(NSUInteger)(2u * D) * 4  atIndex:2];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_o.buf      offset:0                         atIndex:3];
                [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf offset:0                         atIndex:4];
                [enc setBytes:&ra length:sizeof ra atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(H, (T + 15u) / 16u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
            diar_gemm(g, enc, &L->o, &g->b_act_bf, &g->b_x, &g->b_act_bf2, T, L->o_b, 1u | 2u);

            diar_ln(g, enc, &g->b_x, &g->b_x, T, D, L->ff_nw, L->ff_nb, 1u, eps);
            diar_gemm(g, enc, &L->up,   &g->b_act_bf,  &g->b_u, &g->b_act_bf2, T, L->up_b,   1u | 16u | 32u);
            diar_gemm(g, enc, &L->down, &g->b_act_bf2, &g->b_x, &g->b_act_bf,  T, L->down_b, 1u | 2u);
        }

        diar_ln(g, enc, &g->b_x, &g->b_x, T, D, dm->final_nw, dm->final_nb, 1u, eps);
        diar_gemm(g, enc, &dm->proj, &g->b_act_bf, &g->b_q, &g->b_act_bf2, T, dm->proj_b, 1u);
        {
            diar_ops_args da = { T, P, 0u, 0u }; /* mode 0: 3-frame concat -> b_act_bf */
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.diar_ops];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_q.buf      offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_u.buf      offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf offset:0 atIndex:2];
            [enc setBytes:&da length:sizeof da atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((T * 3u * P + 255u) / 256u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        diar_gemm(g, enc, &dm->up,          &g->b_act_bf,  &g->b_u, &g->b_act_bf2, T,     dm->up_b,          1u | 4u | 32u);
        diar_gemm(g, enc, &dm->head_hidden, &g->b_act_bf2, &g->b_o, &g->b_act_bf,  U * T, dm->head_hidden_b, 1u | 4u | 32u);
        diar_gemm(g, enc, &dm->head_out,    &g->b_act_bf,  &g->b_k, &g->b_act_bf2, U * T, dm->head_out_b,    1u);
        {
            diar_ops_args da = { U * T, S, S16, 1u }; /* mode 1: sigmoid + strip S16 -> b_v */
            [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.diar_ops];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_k.buf      offset:0 atIndex:0];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_v.buf      offset:0 atIndex:1];
            [enc setBuffer:(__bridge id<MTLBuffer>)g->b_act_bf.buf offset:0 atIndex:2];
            [enc setBytes:&da length:sizeof da atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((U * T * S + 255u) / 256u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc endEncoding];
    }

    if (pk_mtl_cb_commit_wait(c, cb) != 0)
        return -1;

    memcpy(prob_out, g->b_v.ptr, (size_t)U * T * S * sizeof(float));
    return 0;
}
