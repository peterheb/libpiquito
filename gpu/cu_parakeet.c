/* Parakeet TDT 0.6B Conformer encoder on CUDA (Driver API + PTX 7.0):
 * Runs 2D subsampling (conv0 -> dw1 -> pw1 -> dw2 -> pw2 -> sub_out),
 * sinusoidal relative position table, and all Conformer layers (FF1,
 * Transformer-XL relative FlashAttention, fused GLU+DWConv+BN+SiLU, FF2,
 * out LayerNorm) directly on native .pkf PK_Q8 weights (~580 MB VRAM,
 * 0 bit-diffs on GEMM vs backend/ref).
 *
 * Weights are cached read-only per (pk_model*, pk_cu_ctx*, tier) and released
 * when pk_model_free() calls pk_cu_parakeet_release().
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
static INIT_ONCE        g_cu_asr_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_cu_asr_cs;
static BOOL CALLBACK    cu_asr_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_cu_asr_cs);
    return TRUE;
}
static void cache_lock(void)   { InitOnceExecuteOnce(&g_cu_asr_once, cu_asr_cs_init, NULL, NULL); EnterCriticalSection(&g_cu_asr_cs); }
static void cache_unlock(void) { LeaveCriticalSection(&g_cu_asr_cs); }
#else
#include <pthread.h>
static pthread_mutex_t g_cu_asr_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_cu_asr_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_cu_asr_mu); }
#endif

typedef struct {
    uint32_t w_off;  /* uint32 offset into w_buf (byte_off / 4) */
    uint32_t ws_off; /* float offset into f_buf for row scales */
    uint32_t R, K;
} cu_mat;

typedef struct {
    uint32_t ff1_nw, ff1_nb, att_nw, att_nb, bias_u, bias_v;
    uint32_t conv_nw, conv_nb, dw, dw_b;
    uint32_t ff2_nw, ff2_nb, out_nw, out_nb;
    cu_mat   ff1_up, ff1_down;
    cu_mat   q, k, v, qkv, pos, o;
    cu_mat   pw1, pw2;
    cu_mat   ff2_up, ff2_down;
} cu_layer;

typedef struct cu_asr_model {
    const pk_model      *m;
    pk_cu_ctx           *c;
    int                  tier;
    int                  refs;
    int                  released;
    struct cu_asr_model *next;

    pk_cu_buf w_buf;
    pk_cu_buf f_buf;

    uint32_t conv0_w, conv0_b, dw1_w, dw1_b, pw1_b, dw2_w, dw2_b, pw2_b, out_b, pos_freq;
    cu_mat   sub_pw1, sub_pw2, sub_out;
    cu_layer *layers;
    uint32_t n_layers;
} cu_asr_model;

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

typedef struct {
    const pk_q8 *src;
    cu_mat      *dst;
    uint64_t     byte_off;
} mat_plan;

static void free_asr_model(cu_asr_model *am) {
    if (!am) return;
    pk_cu_buf_free(am->c, &am->w_buf);
    pk_cu_buf_free(am->c, &am->f_buf);
    free(am->layers);
    free(am);
}

static cu_asr_model *upload_asr_model(pk_cu_ctx *c, const pk_model *m, int tier) {
    const uint32_t L = m->n_layers, C = m->sub_channels, D = m->d_model, K_dw = m->conv_kernel;
    const uint32_t n_mats = 3u + L * 11u;
    cu_asr_model *am = calloc(1, sizeof *am);
    mat_plan     *plan = calloc(n_mats, sizeof *plan);
    if (!am || !plan) { free(am); free(plan); return NULL; }

    am->m = m;
    am->c = c;
    am->tier = tier;
    am->n_layers = L;
    am->layers = calloc(L, sizeof *am->layers);
    if (!am->layers) { free(am); free(plan); return NULL; }

    fvec fv = {0};
    int ok = 1;
    ok &= fvec_push(&fv, m->conv0_w,  C * 9u, &am->conv0_w)  == 0;
    ok &= fvec_push(&fv, m->conv0_b,  C,      &am->conv0_b)  == 0;
    ok &= fvec_push(&fv, m->dw1_w,    C * 9u, &am->dw1_w)    == 0;
    ok &= fvec_push(&fv, m->dw1_b,    C,      &am->dw1_b)    == 0;
    ok &= fvec_push(&fv, m->pw1_b,    C,      &am->pw1_b)    == 0;
    ok &= fvec_push(&fv, m->dw2_w,    C * 9u, &am->dw2_w)    == 0;
    ok &= fvec_push(&fv, m->dw2_b,    C,      &am->dw2_b)    == 0;
    ok &= fvec_push(&fv, m->pw2_b,    C,      &am->pw2_b)    == 0;
    ok &= fvec_push(&fv, m->out_b,    D,      &am->out_b)    == 0;
    ok &= fvec_push(&fv, m->pos_freq, D / 2u, &am->pos_freq) == 0;

    uint32_t mi = 0;
    uint64_t w_total = 0;
#define ADD_MAT(SRC, DST) do { \
        plan[mi].src = &(SRC); \
        plan[mi].dst = &(DST); \
        plan[mi].byte_off = w_total; \
        (DST).w_off = (uint32_t)(w_total >> 2u); \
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
        cu_layer       *dl = &am->layers[l];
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
        /* D % 32 == 0 guarantees D*D % 256 == 0, so q/k/v weights & scales are contiguous. */
        dl->qkv.w_off  = dl->q.w_off;
        dl->qkv.ws_off = dl->q.ws_off;
        dl->qkv.R      = 3u * D;
        dl->qkv.K      = D;
        ADD_MAT(sl->pos,      dl->pos);
        ADD_MAT(sl->o,        dl->o);
        ADD_MAT(sl->pw1,      dl->pw1);
        ADD_MAT(sl->pw2,      dl->pw2);
        ADD_MAT(sl->ff2_up,   dl->ff2_up);
        ADD_MAT(sl->ff2_down, dl->ff2_down);
    }
#undef ADD_MAT

    if (!ok || w_total >= (1ull << 34)) {
        free(fv.data); free(plan); free_asr_model(am);
        return NULL;
    }

    /* Upload float params + native PK_Q8 weights verbatim (no CPU unpacking!). */
    if (pk_cu_buf_alloc(c, &am->f_buf, (size_t)fv.len * sizeof(float)) != 0
        || pk_cu_upload(c, am->f_buf.ptr, fv.data, (size_t)fv.len * sizeof(float)) != 0
        || pk_cu_buf_alloc(c, &am->w_buf, (size_t)w_total) != 0)
        ok = 0;
    free(fv.data);

    if (ok && pk_cu_bind(c) == 0) {
        pk_cu_stager st;
        pk_cu_stager_init(c, &st, 16u * 1024u * 1024u);
        for (uint32_t i = 0; i < n_mats && ok; i++) {
            size_t sz = (size_t)plan[i].src->rows * plan[i].src->cols;
            if (pk_cu_stager_put(c, &st, am->w_buf.ptr + plan[i].byte_off, plan[i].src->q, sz) != 0)
                ok = 0;
        }
        pk_cu_stager_free(c, &st);
    } else {
        ok = 0;
    }

    free(plan);
    if (!ok) { free_asr_model(am); return NULL; }
    return am;
}

static cu_asr_model *g_asr_cache = NULL;

static cu_asr_model *get_asr_model(pk_cu_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (cu_asr_model *p = g_asr_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            return p;
        }
    }
    cache_unlock();

    cu_asr_model *am = upload_asr_model(c, m, tier);
    if (!am) return NULL;

    cache_lock();
    for (cu_asr_model *p = g_asr_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            free_asr_model(am);
            return p;
        }
    }
    am->refs = 1;
    am->next = g_asr_cache;
    g_asr_cache = am;
    cache_unlock();
    return am;
}

static void put_asr_model(cu_asr_model *am) {
    if (!am) return;
    int do_free = 0;
    cache_lock();
    if (--am->refs == 0 && am->released) {
        cu_asr_model **pp = &g_asr_cache;
        while (*pp && *pp != am) pp = &(*pp)->next;
        if (*pp == am) *pp = am->next;
        do_free = 1;
    }
    cache_unlock();
    if (do_free) free_asr_model(am);
}

void pk_cu_parakeet_release(const pk_model *m) {
    cu_asr_model *dead = NULL;
    cache_lock();
    cu_asr_model **pp = &g_asr_cache;
    while (*pp) {
        cu_asr_model *p = *pp;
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
        cu_asr_model *nx = dead->next;
        free_asr_model(dead);
        dead = nx;
    }
}

/* ------------------------------------------- per-transcriber workspace --- */

#define PK_CU_ASR_GRAPH_CAP 8

typedef struct {
    uint32_t    B;
    uint32_t    T3_stride;
    CUgraphExec exec;
} asr_graph_ent;

struct pk_cu_asr {
    pk_cu_ctx    *c;
    cu_asr_model *am;
    pk_gpu_info   info;
    CUstream      stream;

    uint32_t max_T0;
    uint32_t max_T3;
    uint32_t max_B;
    uint32_t pos_T3;

    pk_cu_buf b_feat, b_lens;
    pk_cu_buf b_s1, b_s2;
    pk_cu_buf b_x, b_q, b_o, b_pe, b_p;
    pk_cu_buf b_act_u, b_act_d;
    pk_cu_buf b_ape_u, b_ape_d;

    asr_graph_ent graphs[PK_CU_ASR_GRAPH_CAP];
    uint32_t      graph_next;
};

static void destroy_asr_graphs(pk_cu_asr *g) {
    pk_cu_ctx *c = g->c;
    int ok = c && !atomic_load(&c->lost) && c->cuGraphExecDestroy && pk_cu_bind(c) == 0;
    for (int i = 0; i < PK_CU_ASR_GRAPH_CAP; i++) {
        if (g->graphs[i].exec) {
            if (ok) c->cuGraphExecDestroy(g->graphs[i].exec);
            g->graphs[i].exec = NULL;
        }
        g->graphs[i].B = 0;
        g->graphs[i].T3_stride = 0;
    }
    g->graph_next = 0;
}

static void free_ws(pk_cu_asr *g) {
    pk_cu_ctx *c = g->c;
    destroy_asr_graphs(g);
    pk_cu_buf_free(c, &g->b_feat);
    pk_cu_buf_free(c, &g->b_lens);
    pk_cu_buf_free(c, &g->b_s1);
    pk_cu_buf_free(c, &g->b_s2);
    pk_cu_buf_free(c, &g->b_x);
    pk_cu_buf_free(c, &g->b_q);
    pk_cu_buf_free(c, &g->b_o);
    pk_cu_buf_free(c, &g->b_pe);
    pk_cu_buf_free(c, &g->b_p);
    pk_cu_buf_free(c, &g->b_act_u);
    pk_cu_buf_free(c, &g->b_act_d);
    pk_cu_buf_free(c, &g->b_ape_u);
    pk_cu_buf_free(c, &g->b_ape_d);
    g->max_T0 = 0;
    g->max_T3 = 0;
    g->max_B  = 0;
    g->pos_T3 = 0;
}

static int ensure_ws(pk_cu_asr *g, uint32_t T0, uint32_t T3_stride, uint32_t B) {
    if (T0 <= g->max_T0 && T3_stride <= g->max_T3 && B <= g->max_B) return 0;
    uint32_t prev_T0 = g->max_T0, prev_T3 = g->max_T3, prev_B = g->max_B;
    free_ws(g);

    pk_cu_ctx      *c  = g->c;
    const pk_model *m  = g->am->m;
    uint32_t T0c = T0 < 512u ? 512u : T0;
    if (T0c < T3_stride * 8u) T0c = T3_stride * 8u;
    if (T0c < prev_T0) T0c = prev_T0;
    uint32_t Bc  = B < prev_B ? prev_B : B;
    uint32_t T1  = (T0c + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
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

    int ok = pk_cu_buf_alloc(c, &g->b_feat,  (size_t)T0c * F0 * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_lens,  4u * sizeof(uint32_t)) == 0
          && pk_cu_buf_alloc(c, &g->b_s1,    s1_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_s2,    s2_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_x,     (size_t)Ttot * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_q,     (size_t)Ttot * 3u * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_o,     (size_t)Ttot * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_pe,    (size_t)Rpos * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_p,     (size_t)Rpos * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_act_u, act_el) == 0
          && pk_cu_buf_alloc(c, &g->b_act_d, (act_el / 32u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_ape_u, (size_t)Rpos * D) == 0
          && pk_cu_buf_alloc(c, &g->b_ape_d, ((size_t)Rpos * D / 32u) * sizeof(float)) == 0;
    if (!ok) { free_ws(g); return -1; }
    g->max_T0 = T0c;
    g->max_T3 = T3;
    g->max_B  = Bc;
    return 0;
}

/* ------------------------------------------- kernel launch helpers --- */

static inline CUresult launch_gemm(pk_cu_asr *g, const cu_mat *mat, CUdeviceptr aq, CUdeviceptr ad,
                                   CUdeviceptr out, uint32_t T, uint32_t bias_off, uint32_t flags) {
    return pk_cu_launch_gemm(g->c, g->stream, g->am->tier,
                             g->am->w_buf.ptr, g->am->f_buf.ptr, aq, ad, out,
                             mat->R, mat->K, T, mat->R, mat->w_off, mat->ws_off, bias_off, flags);
}

static inline CUresult launch_q8(pk_cu_asr *g, CUdeviceptr x, CUdeviceptr outu, CUdeviceptr outd,
                                 uint32_t T, uint32_t N, uint32_t act) {
    void *p[6] = { &x, &outu, &outd, &T, &N, &act };
    uint32_t gx = (T * (N / 32u) + 31u) / 32u;
    return g->c->cuLaunchKernel(g->c->fn.quant_q8, gx, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_ln(pk_cu_asr *g, CUdeviceptr x, CUdeviceptr outf, CUdeviceptr outu,
                                 CUdeviceptr outd, uint32_t T, uint32_t D,
                                 uint32_t w_off, uint32_t b_off, uint32_t mode, float eps) {
    CUdeviceptr par = g->am->f_buf.ptr;
    void *p[11] = { &x, &par, &outf, &outu, &outd, &T, &D, &w_off, &b_off, &mode, &eps };
    return g->c->cuLaunchKernel(g->c->fn.layernorm, T, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_conv2d(pk_cu_asr *g, CUdeviceptr in, CUdeviceptr out,
                                     uint32_t Ti, uint32_t Fi, uint32_t C,
                                     uint32_t w_off, uint32_t b_off, uint32_t flags) {
    CUdeviceptr par = g->am->f_buf.ptr;
    uint32_t Fo = (Fi + 1u) / 2u, To = (Ti + 1u) / 2u;
    void *p[9] = { &in, &par, &out, &Ti, &Fi, &C, &w_off, &b_off, &flags };
    return g->c->cuLaunchKernel(g->c->fn.conv3x3s2, (C + 63u) / 64u, Fo, (To + 3u) / 4u,
                                64, 1, 1, 0, g->stream, p, NULL);
}

/* ----------------------------------------------------------- public API --- */

static int asr_model_supported(const pk_model *m) {
    if (!m || m->diar || m->embedder || m->co || m->qwen || m->ga || m->encoder_coreml || m->n_layers == 0)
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

pk_cu_asr *pk_cu_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!asr_model_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "model geometry not supported on CUDA");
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

    uint64_t need = estimate_weight_bytes(m) + 192ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_cu_avail_bytes(c) / 100ull) * 85ull;
    if (need > cap) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "insufficient GPU memory");
        }
        return NULL;
    }

    cu_asr_model *am = get_asr_model(c, m, c->tier);
    if (!am) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "CUDA weight upload failed");
        }
        return NULL;
    }

    pk_cu_asr *g = calloc(1, sizeof *g);
    if (!g) { put_asr_model(am); return NULL; }
    g->c = c;
    g->am = am;
    g->info = gi;
    if (pk_cu_bind(c) != 0 || c->cuStreamCreate(&g->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        pk_cu_asr_free(g);
        return NULL;
    }
    if (info_out) *info_out = g->info;
    return g;
}

void pk_cu_asr_free(pk_cu_asr *g) {
    if (!g) return;
    free_ws(g);
    if (g->c && g->stream && !atomic_load(&g->c->lost) && pk_cu_bind(g->c) == 0)
        g->c->cuStreamDestroy(g->stream);
    put_asr_model(g->am);
    free(g);
}

int pk_cu_asr_info(const pk_cu_asr *g, pk_gpu_info *out) {
    return g && pk_cu_context_info(g->c, &g->info, out);
}

static CUresult record_asr_layers(pk_cu_asr *g, uint32_t B, uint32_t T3_stride) {
    pk_cu_ctx          *c  = g->c;
    const cu_asr_model *am = g->am;
    const pk_model     *m  = am->m;
    const uint32_t Ttot = B * T3_stride;
    const uint32_t Rpos = 2u * T3_stride - 1u;
    const uint32_t D = m->d_model, F = m->ff_dim, H = m->n_heads, dk = D / H, K_dw = m->conv_kernel;
    const float    eps = m->ln_eps, scale = 1.0f / sqrtf((float)dk);
    CUresult cr = CUDA_SUCCESS;

    for (uint32_t l = 0; l < am->n_layers && cr == CUDA_SUCCESS; l++) {
        const cu_layer *L = &am->layers[l];

        /* FF1 */
        cr = launch_ln(g, g->b_x.ptr, g->b_x.ptr, g->b_act_u.ptr, g->b_act_d.ptr, Ttot, D, L->ff1_nw, L->ff1_nb, 1u, eps);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->ff1_up, g->b_act_u.ptr, g->b_act_d.ptr, g->b_s1.ptr, Ttot, 0u, 8u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_s1.ptr, g->b_act_u.ptr, g->b_act_d.ptr, Ttot, F, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->ff1_down, g->b_act_u.ptr, g->b_act_d.ptr, g->b_x.ptr, Ttot, 0u, 2u);

        /* Attention (fused Q+K+V in one GEMM -> packed [Ttot][3*D] in b_q) */
        if (cr == CUDA_SUCCESS) cr = launch_ln(g, g->b_x.ptr, g->b_x.ptr, g->b_act_u.ptr, g->b_act_d.ptr, Ttot, D, L->att_nw, L->att_nb, 1u, eps);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->qkv, g->b_act_u.ptr, g->b_act_d.ptr, g->b_q.ptr, Ttot, 0u, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->pos, g->b_ape_u.ptr, g->b_ape_d.ptr, g->b_p.ptr, Rpos, 0u, 0u);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr qp = g->b_q.ptr;
            CUdeviceptr kp = g->b_q.ptr + (size_t)D * sizeof(float);
            CUdeviceptr vp = g->b_q.ptr + (size_t)2u * D * sizeof(float);
            CUdeviceptr par = am->f_buf.ptr;
            CUdeviceptr au = (dk & 31u) == 0u ? g->b_act_u.ptr : 0;
            CUdeviceptr ad = (dk & 31u) == 0u ? g->b_act_d.ptr : 0;
            uint32_t ts = T3_stride, d_ = D, s_in = 3u * D, h_ = H, dk_ = dk, bu = L->bias_u, bv = L->bias_v;
            float sc = scale;
            void *p[17] = { &qp, &kp, &vp, &g->b_p.ptr, &par,
                            &g->b_o.ptr, &au, &ad,
                            &ts, &d_, &s_in, &h_, &dk_, &bu, &bv, &sc, &g->b_lens.ptr };
            cr = c->cuLaunchKernel(c->fn.rel_attn, H, (T3_stride + 31u) / 32u, B,
                                   128, 1, 1, 0, g->stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS && (dk & 31u) != 0u)
            cr = launch_q8(g, g->b_o.ptr, g->b_act_u.ptr, g->b_act_d.ptr, Ttot, D, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->o, g->b_act_u.ptr, g->b_act_d.ptr, g->b_x.ptr, Ttot, 0u, 2u);

        /* Conformer conv module */
        if (cr == CUDA_SUCCESS) cr = launch_ln(g, g->b_x.ptr, g->b_x.ptr, g->b_act_u.ptr, g->b_act_d.ptr, Ttot, D, L->conv_nw, L->conv_nb, 1u, eps);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->pw1, g->b_act_u.ptr, g->b_act_d.ptr, g->b_s1.ptr, Ttot, 0u, 0u);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr par = am->f_buf.ptr;
            uint32_t ts = T3_stride, d_ = D, kd = K_dw, dwo = L->dw, dwbo = L->dw_b, md = 1u;
            void *p[12] = { &g->b_s1.ptr, &par, &g->b_o.ptr, &g->b_act_u.ptr, &g->b_act_d.ptr,
                            &ts, &d_, &kd, &dwo, &dwbo, &md, &g->b_lens.ptr };
            cr = c->cuLaunchKernel(c->fn.conv_glu_dw, D / 32u, (T3_stride + 15u) / 16u, B,
                                   256, 1, 1, 0, g->stream, p, NULL);
        }
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->pw2, g->b_act_u.ptr, g->b_act_d.ptr, g->b_x.ptr, Ttot, 0u, 2u);

        /* FF2 */
        if (cr == CUDA_SUCCESS) cr = launch_ln(g, g->b_x.ptr, g->b_x.ptr, g->b_act_u.ptr, g->b_act_d.ptr, Ttot, D, L->ff2_nw, L->ff2_nb, 1u, eps);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->ff2_up, g->b_act_u.ptr, g->b_act_d.ptr, g->b_s1.ptr, Ttot, 0u, 8u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_s1.ptr, g->b_act_u.ptr, g->b_act_d.ptr, Ttot, F, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->ff2_down, g->b_act_u.ptr, g->b_act_d.ptr, g->b_x.ptr, Ttot, 0u, 2u);

        /* Out LayerNorm (in-place FP32) */
        if (cr == CUDA_SUCCESS) cr = launch_ln(g, g->b_x.ptr, g->b_x.ptr, g->b_act_u.ptr, g->b_act_d.ptr, Ttot, D, L->out_nw, L->out_nb, 0u, eps);
    }
    return cr;
}

int pk_cu_asr_encode_batch(pk_cu_asr *g, uint32_t B, const float *const *feats,
                           const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs) {
    if (!g || !feats || !T0s || !x_outs || B == 0 || B > PK_GPU_ASR_MAX_BATCH)
        return -1;
    if (atomic_load(&g->c->lost) || pk_cu_bind(g->c) != 0)
        return -1;

    uint32_t T0_max = 0, T3_lens[4] = {0, 0, 0, 0}, T3_max = 0;
    for (uint32_t b = 0; b < B; b++) {
        if (!feats[b] || !x_outs[b] || T0s[b] == 0) return -1;
        if (T0s[b] > T0_max) T0_max = T0s[b];
        uint32_t t1 = (T0s[b] + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = (t2 + 1u) / 2u;
        T3_lens[b] = t3;
        if (t3 > T3_max) T3_max = t3;
    }
    uint32_t T3_stride = (T3_max + 15u) & ~15u;
    if (ensure_ws(g, T0_max, T3_stride, B) != 0) return -1;

    pk_cu_ctx          *c  = g->c;
    const cu_asr_model *am = g->am;
    const pk_model     *m  = am->m;
    const uint32_t Rpos = 2u * T3_stride - 1u;
    const uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    const uint32_t C = m->sub_channels, D = m->d_model;
    const double   t_start = pk_env_on("PIQUITO_GPU_PROFILE") ? pk_os_now() : 0.0;

    CUresult cr = c->cuMemcpyHtoDAsync(g->b_lens.ptr, T3_lens, sizeof T3_lens, g->stream);

    /* 1. Subsampling per chunk -> packed into b_x[b * T3_stride ..] */
    for (uint32_t b = 0; b < B && cr == CUDA_SUCCESS; b++) {
        const uint32_t t0 = T0s[b], t1 = (t0 + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = T3_lens[b];
        cr = c->cuMemcpyHtoDAsync(g->b_feat.ptr, feats[b], (size_t)t0 * F0 * sizeof(float), g->stream);
        if (cr == CUDA_SUCCESS) cr = launch_conv2d(g, g->b_feat.ptr, g->b_s1.ptr, t0, F0, C, am->conv0_w, am->conv0_b, 2u);
        if (cr == CUDA_SUCCESS) cr = launch_conv2d(g, g->b_s1.ptr,   g->b_s2.ptr, t1, F1, C, am->dw1_w,   am->dw1_b,   1u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_s2.ptr, g->b_act_u.ptr, g->b_act_d.ptr, t2 * F2, C, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &am->sub_pw1, g->b_act_u.ptr, g->b_act_d.ptr, g->b_s1.ptr, t2 * F2, am->pw1_b, 1u | 4u);
        if (cr == CUDA_SUCCESS) cr = launch_conv2d(g, g->b_s1.ptr,   g->b_s2.ptr, t2, F2, C, am->dw2_w,   am->dw2_b,   1u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_s2.ptr, g->b_act_u.ptr, g->b_act_d.ptr, t3 * F3, C, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &am->sub_pw2, g->b_act_u.ptr, g->b_act_d.ptr, g->b_s1.ptr, t3 * F3, am->pw2_b, 1u | 4u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_s1.ptr, g->b_act_u.ptr, g->b_act_d.ptr, t3, F3 * C, 0u);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr dst = g->b_x.ptr + (size_t)b * T3_stride * D * sizeof(float);
            cr = launch_gemm(g, &am->sub_out, g->b_act_u.ptr, g->b_act_d.ptr, dst, t3, am->out_b, 1u);
            if (cr == CUDA_SUCCESS && t3 < T3_stride)
                cr = c->cuMemsetD8Async(dst + (size_t)t3 * D * sizeof(float), 0,
                                        (size_t)(T3_stride - t3) * D * sizeof(float), g->stream);
        }
    }

    /* 2. Shared sinusoidal relative positions (cached per T3_stride!) */
    if (cr == CUDA_SUCCESS && g->pos_T3 != T3_stride) {
        CUdeviceptr par = am->f_buf.ptr, out = g->b_pe.ptr;
        uint32_t t_ = T3_stride, d_ = D, fo = am->pos_freq;
        void *p[5] = { &par, &out, &t_, &d_, &fo };
        cr = c->cuLaunchKernel(c->fn.pos_emb, (Rpos * (D / 2u) + 255u) / 256u, 1, 1,
                               256, 1, 1, 0, g->stream, p, NULL);
        if (cr == CUDA_SUCCESS)
            cr = launch_q8(g, g->b_pe.ptr, g->b_ape_u.ptr, g->b_ape_d.ptr, Rpos, D, 0u);
        if (cr == CUDA_SUCCESS)
            g->pos_T3 = T3_stride;
    }

    /* 3. All Conformer layers over Ttot = B * T3_stride (CUDA-Graphed!) */
    if (cr == CUDA_SUCCESS) {
        CUgraphExec exec = NULL;
        for (int i = 0; i < PK_CU_ASR_GRAPH_CAP; i++) {
            if (g->graphs[i].exec && g->graphs[i].B == B && g->graphs[i].T3_stride == T3_stride) {
                exec = g->graphs[i].exec;
                break;
            }
        }
        if (!exec && c->has_graphs) {
            CUgraph graph = NULL;
            if (c->cuStreamBeginCapture(g->stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
                CUresult rcr = record_asr_layers(g, B, T3_stride);
                CUresult ecr = c->cuStreamEndCapture(g->stream, &graph);
                if (rcr == CUDA_SUCCESS && ecr == CUDA_SUCCESS && graph) {
                    CUresult icr = c->cuGraphInstantiateWithFlags
                        ? c->cuGraphInstantiateWithFlags(&exec, graph, 0)
                        : c->cuGraphInstantiate(&exec, graph, NULL, NULL, 0);
                    c->cuGraphDestroy(graph);
                    if (icr == CUDA_SUCCESS && exec) {
                        uint32_t slot = g->graph_next++ % PK_CU_ASR_GRAPH_CAP;
                        if (g->graphs[slot].exec) c->cuGraphExecDestroy(g->graphs[slot].exec);
                        g->graphs[slot].B = B;
                        g->graphs[slot].T3_stride = T3_stride;
                        g->graphs[slot].exec = exec;
                    } else {
                        exec = NULL;
                    }
                } else if (graph) {
                    c->cuGraphDestroy(graph);
                }
            }
        }
        cr = exec ? c->cuGraphLaunch(exec, g->stream) : record_asr_layers(g, B, T3_stride);
    }

    for (uint32_t b = 0; b < B && cr == CUDA_SUCCESS; b++) {
        cr = c->cuMemcpyDtoHAsync(x_outs[b],
                                  g->b_x.ptr + (size_t)b * T3_stride * D * sizeof(float),
                                  (size_t)T3_lens[b] * D * sizeof(float), g->stream);
    }
    if (cr != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA kernel launch failed");
        return -1;
    }
    if (pk_cu_stream_sync(c, g->stream) != 0)
        return -1;

    if (t_start > 0.0) {
        double ms = (pk_os_now() - t_start) * 1000.0;
        fprintf(stderr, "cuda asr batch B=%u T3_max=%u (tier %d): %.2f ms (%.2f ms/chunk)\n",
                B, T3_max, am->tier, ms, ms / (double)B);
    }
    for (uint32_t b = 0; b < B; b++)
        if (T3_outs) T3_outs[b] = T3_lens[b];
    return 0;
}

uint32_t pk_cu_asr_encode(pk_cu_asr *g, const float *feat, uint32_t T0, float *x_out) {
    uint32_t T3 = 0;
    if (pk_cu_asr_encode_batch(g, 1u, &feat, &T0, &x_out, &T3) != 0)
        return 0;
    return T3;
}
