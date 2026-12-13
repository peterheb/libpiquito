/* Nemotron-3 Diarization (Streaming Sortformer 31-layer RoPE Transformer +
 * upsampler + speaker head) on CUDA (Driver API + PTX 7.0).
 *
 * Uses native .pkf PK_Q8 weights (~98.5 MB VRAM, bit-exact GEMM vs ref) and
 * captures the entire 31-layer step into a CUDA Graph keyed on T so all ~380
 * kernels launch in a single ~10 us cuGraphLaunch call!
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
static INIT_ONCE        g_cu_diar_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_cu_diar_cs;
static BOOL CALLBACK    cu_diar_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_cu_diar_cs);
    return TRUE;
}
static void cache_lock(void)   { InitOnceExecuteOnce(&g_cu_diar_once, cu_diar_cs_init, NULL, NULL); EnterCriticalSection(&g_cu_diar_cs); }
static void cache_unlock(void) { LeaveCriticalSection(&g_cu_diar_cs); }
#else
#include <pthread.h>
static pthread_mutex_t g_cu_diar_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_cu_diar_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_cu_diar_mu); }
#endif

typedef struct {
    uint32_t w_off;
    uint32_t ws_off;
    uint32_t R, K;
} cu_mat;

typedef struct {
    uint32_t att_nw, att_nb, o_b;
    uint32_t ff_nw, ff_nb, up_b, down_b;
    cu_mat   q, k, v, qkv, o, up, down;
} cu_tlayer;

typedef struct cu_diar_model {
    const pk_model       *m;
    pk_cu_ctx            *c;
    int                   tier;
    int                   refs;
    int                   released;
    struct cu_diar_model *next;

    pk_cu_buf w_buf;
    pk_cu_buf f_buf;
    pk_cu_buf b_cosr;
    pk_cu_buf b_sinr;
    uint32_t  tmax;

    uint32_t  embed_nw, embed_nb, final_nw, final_nb;
    uint32_t  proj_b, up_b, head_hidden_b, head_out_b;
    cu_mat    proj, up, head_hidden, head_out;
    cu_tlayer *layers;
    uint32_t  n_layers;
} cu_diar_model;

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

typedef struct { const pk_q8 *src; cu_mat *dst; uint64_t byte_off; } mat_plan;

static void free_diar_model(cu_diar_model *dm) {
    if (!dm) return;
    pk_cu_buf_free(dm->c, &dm->w_buf);
    pk_cu_buf_free(dm->c, &dm->f_buf);
    pk_cu_buf_free(dm->c, &dm->b_cosr);
    pk_cu_buf_free(dm->c, &dm->b_sinr);
    free(dm->layers);
    free(dm);
}

static cu_diar_model *upload_diar_model(pk_cu_ctx *c, const pk_model *m, int tier) {
    const pk_diarw *w = &m->dw;
    const uint32_t L = m->n_layers, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = D / H, h2 = dk / 2u;
    const uint32_t P = w->proj_dim, U = w->upsample, S16 = (w->n_spk + 15u) & ~15u;
    const uint32_t tmax = w->cache_len + w->fifo_len + w->chunk_left + w->chunk_len + w->chunk_right;
    const uint32_t n_mats = L * 6u + 4u;

    cu_diar_model *dm = calloc(1, sizeof *dm);
    mat_plan      *plan = calloc(n_mats, sizeof *plan);
    if (!dm || !plan) { free(dm); free(plan); return NULL; }

    dm->m = m;
    dm->c = c;
    dm->tier = tier;
    dm->tmax = tmax;
    dm->n_layers = L;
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
        plan[mi].dst = &(DST); \
        plan[mi].byte_off = w_total; \
        (DST).w_off = (uint32_t)(w_total >> 2u); \
        (DST).R = (SRC).rows; \
        (DST).K = (SRC).cols; \
        ok &= fvec_push(&fv, (SRC).s, (SRC).rows, &(DST).ws_off) == 0; \
        w_total += ((uint64_t)(SRC).rows * (SRC).cols + 255ull) & ~255ull; \
        mi++; \
    } while (0)

    for (uint32_t l = 0; l < L && ok; l++) {
        const pk_tlayer *sl = &w->layers[l];
        cu_tlayer       *dl = &dm->layers[l];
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
        /* D % 32 == 0 guarantees D*D % 256 == 0, so q/k/v weights & scales are contiguous. */
        dl->qkv.w_off  = dl->q.w_off;
        dl->qkv.ws_off = dl->q.ws_off;
        dl->qkv.R      = 3u * D;
        dl->qkv.K      = D;
        ADD_MAT(sl->o,    dl->o);
        ADD_MAT(sl->up,   dl->up);
        ADD_MAT(sl->down, dl->down);
    }
    ADD_MAT(w->proj,        dm->proj);
    ADD_MAT(w->up,          dm->up);
    ADD_MAT(w->head_hidden, dm->head_hidden);
    ADD_MAT(w->head_out,    dm->head_out);
#undef ADD_MAT

    if (!ok) { free(fv.data); free(plan); free_diar_model(dm); return NULL; }

    if (pk_cu_buf_alloc(c, &dm->f_buf, (size_t)fv.len * sizeof(float)) != 0
        || pk_cu_upload(c, dm->f_buf.ptr, fv.data, (size_t)fv.len * sizeof(float)) != 0
        || pk_cu_buf_alloc(c, &dm->w_buf, (size_t)w_total) != 0)
        ok = 0;
    free(fv.data);

    /* RoPE cos/sin tables [tmax][dk/2] using exact pk_sincosf */
    if (ok) {
        size_t n_rope = (size_t)tmax * h2;
        float *cosr = malloc(n_rope * sizeof(float));
        float *sinr = malloc(n_rope * sizeof(float));
        if (!cosr || !sinr) {
            ok = 0;
        } else {
            for (uint32_t t = 0; t < tmax; t++)
                for (uint32_t i = 0; i < h2; i++)
                    pk_sincosf((float)t * w->rope_freq[i], &sinr[(size_t)t * h2 + i], &cosr[(size_t)t * h2 + i]);
            size_t rsz = n_rope * sizeof(float);
            if (pk_cu_buf_alloc(c, &dm->b_cosr, rsz) != 0
                || pk_cu_buf_alloc(c, &dm->b_sinr, rsz) != 0
                || pk_cu_upload(c, dm->b_cosr.ptr, cosr, rsz) != 0
                || pk_cu_upload(c, dm->b_sinr.ptr, sinr, rsz) != 0)
                ok = 0;
        }
        free(cosr); free(sinr);
    }

    if (ok && pk_cu_bind(c) == 0) {
        pk_cu_stager st;
        pk_cu_stager_init(c, &st, 16u * 1024u * 1024u);
        for (uint32_t i = 0; i < n_mats && ok; i++) {
            size_t sz = (size_t)plan[i].src->rows * plan[i].src->cols;
            if (pk_cu_stager_put(c, &st, dm->w_buf.ptr + plan[i].byte_off, plan[i].src->q, sz) != 0)
                ok = 0;
        }
        pk_cu_stager_free(c, &st);
    } else {
        ok = 0;
    }

    free(plan);
    if (!ok) { free_diar_model(dm); return NULL; }
    return dm;
}

static cu_diar_model *g_diar_cache = NULL;

static cu_diar_model *get_diar_model(pk_cu_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (cu_diar_model *p = g_diar_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            return p;
        }
    }
    cache_unlock();

    cu_diar_model *dm = upload_diar_model(c, m, tier);
    if (!dm) return NULL;

    cache_lock();
    for (cu_diar_model *p = g_diar_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            free_diar_model(dm);
            return p;
        }
    }
    dm->refs = 1;
    dm->next = g_diar_cache;
    g_diar_cache = dm;
    cache_unlock();
    return dm;
}

static void put_diar_model(cu_diar_model *dm) {
    if (!dm) return;
    int do_free = 0;
    cache_lock();
    if (--dm->refs == 0 && dm->released) {
        cu_diar_model **pp = &g_diar_cache;
        while (*pp && *pp != dm) pp = &(*pp)->next;
        if (*pp == dm) *pp = dm->next;
        do_free = 1;
    }
    cache_unlock();
    if (do_free) free_diar_model(dm);
}

void pk_cu_diar_release(const pk_model *m) {
    cu_diar_model *dead = NULL;
    cache_lock();
    cu_diar_model **pp = &g_diar_cache;
    while (*pp) {
        cu_diar_model *p = *pp;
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
        cu_diar_model *nx = dead->next;
        free_diar_model(dead);
        dead = nx;
    }
}

/* ------------------------------------------- per-diarizer workspace --- */

struct pk_cu_diar {
    pk_cu_ctx     *c;
    cu_diar_model *dm;
    pk_gpu_info    info;
    CUstream       stream;

    uint32_t       max_T;
    pk_cu_buf      b_x, b_q, b_k, b_v, b_o, b_u;
    pk_cu_buf      b_act_u, b_act_d;

    /* Cached CUDA Graph for the steady-state window length T */
    CUgraphExec    graph_exec;
    uint32_t       graph_T;
};

static void free_graph(pk_cu_diar *g) {
    if (g->graph_exec) {
        if (g->c && !atomic_load(&g->c->lost) && pk_cu_bind(g->c) == 0)
            g->c->cuGraphExecDestroy(g->graph_exec);
        g->graph_exec = NULL;
        g->graph_T = 0;
    }
}

static void free_ws(pk_cu_diar *g) {
    free_graph(g);
    pk_cu_ctx *c = g->c;
    pk_cu_buf_free(c, &g->b_x);
    pk_cu_buf_free(c, &g->b_q);
    pk_cu_buf_free(c, &g->b_k);
    pk_cu_buf_free(c, &g->b_v);
    pk_cu_buf_free(c, &g->b_o);
    pk_cu_buf_free(c, &g->b_u);
    pk_cu_buf_free(c, &g->b_act_u);
    pk_cu_buf_free(c, &g->b_act_d);
    g->max_T = 0;
}

static int ensure_ws(pk_cu_diar *g, uint32_t T) {
    if (T <= g->max_T) return 0;
    free_ws(g);

    pk_cu_ctx      *c = g->c;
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
    if ((size_t)U * Tc * P > o_el)   o_el = (size_t)U * Tc * P;
    size_t u_el = (size_t)Tc * F;
    if ((size_t)Tc * 3u * P > u_el)  u_el = (size_t)Tc * 3u * P;
    if ((size_t)U * Tc * P > u_el)   u_el = (size_t)U * Tc * P;

    size_t act_el = u_el > o_el ? u_el : o_el;
    if ((size_t)Tc * D > act_el) act_el = (size_t)Tc * D;

    int ok = pk_cu_buf_alloc(c, &g->b_x,     (size_t)Tc * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_q,     q_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_k,     k_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_v,     v_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_o,     o_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_u,     u_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_act_u, act_el) == 0
          && pk_cu_buf_alloc(c, &g->b_act_d, (act_el / 32u) * sizeof(float)) == 0;
    if (!ok) { free_ws(g); return -1; }
    g->max_T = Tc;
    return 0;
}

static inline CUresult launch_gemm(pk_cu_diar *g, const cu_mat *mat, CUdeviceptr out,
                                   uint32_t T, uint32_t bias_off, uint32_t flags) {
    return pk_cu_launch_gemm(g->c, g->stream, g->dm->tier,
                             g->dm->w_buf.ptr, g->dm->f_buf.ptr, g->b_act_u.ptr, g->b_act_d.ptr, out,
                             mat->R, mat->K, T, mat->R, mat->w_off, mat->ws_off, bias_off, flags);
}

static inline CUresult launch_q8(pk_cu_diar *g, CUdeviceptr x, uint32_t T, uint32_t N) {
    uint32_t act = 0u;
    void *p[6] = { &x, &g->b_act_u.ptr, &g->b_act_d.ptr, &T, &N, &act };
    return g->c->cuLaunchKernel(g->c->fn.quant_q8, (T * (N / 32u) + 31u) / 32u, 1, 1,
                                256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_ln(pk_cu_diar *g, CUdeviceptr x, CUdeviceptr outf,
                                 uint32_t T, uint32_t D, uint32_t w_off, uint32_t b_off,
                                 uint32_t mode, float eps) {
    CUdeviceptr par = g->dm->f_buf.ptr;
    void *p[11] = { &x, &par, &outf, &g->b_act_u.ptr, &g->b_act_d.ptr,
                    &T, &D, &w_off, &b_off, &mode, &eps };
    return g->c->cuLaunchKernel(g->c->fn.layernorm, T, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_diarop(pk_cu_diar *g, CUdeviceptr in, CUdeviceptr out,
                                     uint32_t A, uint32_t B, uint32_t C, uint32_t mode, uint32_t n_el) {
    void *p[6] = { &in, &out, &A, &B, &C, &mode };
    return g->c->cuLaunchKernel(g->c->fn.diar_ops, (n_el + 255u) / 256u, 1, 1,
                                256, 1, 1, 0, g->stream, p, NULL);
}

static CUresult emit_diar_kernels(pk_cu_diar *g, uint32_t T) {
    pk_cu_ctx           *c  = g->c;
    const cu_diar_model *dm = g->dm;
    const pk_model      *m  = dm->m;
    const pk_diarw      *w  = &m->dw;
    const uint32_t D = m->d_model, F = m->ff_dim, H = m->n_heads, dk = D / H;
    const uint32_t P = w->proj_dim, U = w->upsample, S = w->n_spk, S16 = (S + 15u) & ~15u;
    const float eps = m->ln_eps, scale = 1.0f / sqrtf((float)dk);

    CUresult cr = launch_ln(g, g->b_q.ptr, g->b_x.ptr, T, D, dm->embed_nw, dm->embed_nb, 0u, eps);

    for (uint32_t l = 0; l < dm->n_layers && cr == CUDA_SUCCESS; l++) {
        const cu_tlayer *L = &dm->layers[l];
        cr = launch_ln(g, g->b_x.ptr, g->b_x.ptr, T, D, L->att_nw, L->att_nb, 1u, eps);
        /* Fused Q+K+V in one GEMM -> packed [T][3*D] in b_q, then RoPE Q/K + Q_TILE=16 FlashAttention */
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->qkv, g->b_q.ptr, T, 0u, 0u);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr qp = g->b_q.ptr;
            CUdeviceptr kp = g->b_q.ptr + (size_t)D * sizeof(float);
            CUdeviceptr vp = g->b_q.ptr + (size_t)2u * D * sizeof(float);
            CUdeviceptr cosr = dm->b_cosr.ptr, sinr = dm->b_sinr.ptr;
            uint32_t t_ = T, d_ = D, s_in = 3u * D, h_ = H, dk_ = dk;
            void *pr[8] = { &qp, &kp, &cosr, &sinr, &t_, &s_in, &h_, &dk_ };
            cr = c->cuLaunchKernel(c->fn.rope_qk, H, (T + 7u) / 8u, 1,
                                   128, 1, 1, 0, g->stream, pr, NULL);
            if (cr == CUDA_SUCCESS) {
                float sc = scale;
                CUdeviceptr au = (dk & 31u) == 0u ? g->b_act_u.ptr : 0;
                CUdeviceptr ad = (dk & 31u) == 0u ? g->b_act_d.ptr : 0;
                if (dm->tier == PK_CU_TIER_1_Q8_MMA && dk == 64u && c->fn.rope_attn_tf32_dk64) {
                    void *pa[11] = { &qp, &kp, &vp, &g->b_o.ptr, &au, &ad,
                                     &t_, &d_, &s_in, &h_, &sc };
                    cr = c->cuLaunchKernel(c->fn.rope_attn_tf32_dk64, H, (T + 15u) / 16u, 1,
                                           32, 1, 1, 0, g->stream, pa, NULL);
                } else {
                    void *pa[12] = { &qp, &kp, &vp, &g->b_o.ptr, &au, &ad,
                                     &t_, &d_, &s_in, &h_, &dk_, &sc };
                    cr = c->cuLaunchKernel(c->fn.rope_attn, H, (T + 15u) / 16u, 1,
                                           128, 1, 1, 0, g->stream, pa, NULL);
                }
            }
        }
        if (cr == CUDA_SUCCESS && (dk & 31u) != 0u)
            cr = launch_q8(g, g->b_o.ptr, T, D);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->o, g->b_x.ptr, T, L->o_b, 1u | 2u);

        if (cr == CUDA_SUCCESS) cr = launch_ln(g, g->b_x.ptr, g->b_x.ptr, T, D, L->ff_nw, L->ff_nb, 1u, eps);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->up, g->b_u.ptr, T, L->up_b, 1u | 16u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_u.ptr, T, F);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->down, g->b_x.ptr, T, L->down_b, 1u | 2u);
    }

    if (cr == CUDA_SUCCESS) cr = launch_ln(g, g->b_x.ptr, g->b_x.ptr, T, D, dm->final_nw, dm->final_nb, 1u, eps);
    if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &dm->proj, g->b_q.ptr, T, dm->proj_b, 1u);
    if (cr == CUDA_SUCCESS) cr = launch_diarop(g, g->b_q.ptr, g->b_u.ptr, T, P, 0u, 0u, T * 3u * P);
    if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_u.ptr, T, 3u * P);
    if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &dm->up, g->b_u.ptr, T, dm->up_b, 1u | 4u);
    if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_u.ptr, U * T, P);
    if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &dm->head_hidden, g->b_o.ptr, U * T, dm->head_hidden_b, 1u | 4u);
    if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_o.ptr, U * T, P);
    if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &dm->head_out, g->b_k.ptr, U * T, dm->head_out_b, 1u);
    if (cr == CUDA_SUCCESS) cr = launch_diarop(g, g->b_k.ptr, g->b_v.ptr, U * T, S, S16, 1u, U * T * S);
    return cr;
}

/* ----------------------------------------------------------- public API --- */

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

pk_cu_diar *pk_cu_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!diar_model_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "diarizer geometry not supported on CUDA");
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

    uint64_t need = estimate_weight_bytes(m) + 128ull * 1024ull * 1024ull;
    uint64_t cap  = (pk_cu_avail_bytes(c) / 100ull) * 85ull;
    if (need > cap) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "insufficient GPU memory");
        }
        return NULL;
    }

    cu_diar_model *dm = get_diar_model(c, m, c->tier);
    if (!dm) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "CUDA weight upload failed");
        }
        return NULL;
    }

    pk_cu_diar *g = calloc(1, sizeof *g);
    if (!g) { put_diar_model(dm); return NULL; }
    g->c = c;
    g->dm = dm;
    g->info = gi;
    if (pk_cu_bind(c) != 0 || c->cuStreamCreate(&g->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        pk_cu_diar_free(g);
        return NULL;
    }
    if (info_out) *info_out = g->info;
    return g;
}

void pk_cu_diar_free(pk_cu_diar *g) {
    if (!g) return;
    free_ws(g);
    if (g->c && g->stream && !atomic_load(&g->c->lost) && pk_cu_bind(g->c) == 0)
        g->c->cuStreamDestroy(g->stream);
    put_diar_model(g->dm);
    free(g);
}

int pk_cu_diar_info(const pk_cu_diar *g, pk_gpu_info *out) {
    return g && pk_cu_context_info(g->c, &g->info, out);
}

int pk_cu_diar_step(pk_cu_diar *g, const float *in, uint32_t T, float *prob_out) {
    if (!g || !in || !prob_out || T == 0 || T > g->dm->tmax)
        return -1;
    if (atomic_load(&g->c->lost) || pk_cu_bind(g->c) != 0)
        return -1;
    if (ensure_ws(g, T) != 0)
        return -1;

    pk_cu_ctx      *c = g->c;
    const pk_model *m = g->dm->m;
    const pk_diarw *w = &m->dw;
    const uint32_t D = m->d_model, U = w->upsample, S = w->n_spk;
    const size_t in_bytes  = (size_t)T * D * sizeof(float);
    const size_t out_bytes = (size_t)U * T * S * sizeof(float);

    CUresult cr = c->cuMemcpyHtoDAsync(g->b_q.ptr, in, in_bytes, g->stream);

    if (cr == CUDA_SUCCESS && c->has_graphs) {
        if (!g->graph_exec || g->graph_T != T) {
            free_graph(g);
            if (c->cuStreamBeginCapture(g->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
                CUresult gr = emit_diar_kernels(g, T);
                CUgraph graph = NULL;
                CUresult er = c->cuStreamEndCapture(g->stream, &graph);
                if (gr == CUDA_SUCCESS && er == CUDA_SUCCESS && graph) {
                    CUresult ir = c->cuGraphInstantiateWithFlags
                        ? c->cuGraphInstantiateWithFlags(&g->graph_exec, graph, 0ull)
                        : c->cuGraphInstantiate(&g->graph_exec, graph, NULL, NULL, 0);
                    c->cuGraphDestroy(graph);
                    if (ir == CUDA_SUCCESS)
                        g->graph_T = T;
                    else
                        g->graph_exec = NULL;
                } else if (graph) {
                    c->cuGraphDestroy(graph);
                }
            }
        }
        if (g->graph_exec && g->graph_T == T)
            cr = c->cuGraphLaunch(g->graph_exec, g->stream);
        else
            cr = emit_diar_kernels(g, T);
    } else if (cr == CUDA_SUCCESS) {
        cr = emit_diar_kernels(g, T);
    }

    if (cr == CUDA_SUCCESS)
        cr = c->cuMemcpyDtoHAsync(prob_out, g->b_v.ptr, out_bytes, g->stream);
    if (cr != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA diarizer step failed");
        return -1;
    }
    return pk_cu_stream_sync(c, g->stream);
}
