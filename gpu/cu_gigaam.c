/* GigaAM Multilingual v2 Zapformer encoder on CUDA (Driver API + PTX 7.0):
 * Runs the causal Conv2d + ConvNeXt frontend, all Zapformer stacks (with
 * zero-copy 2x downsampling via 32-frame stride alignment, RoPE + gated
 * FlashAttention, global-mean depthwise conv, 0.25 residual post-RMSNorm,
 * optional language FiLM), output scalar RmsNorm, and language late fusion
 * directly on native .pkf PK_Q8 weights (~765 MB VRAM).
 *
 * All (n_langs + 1) language conditioning vectors (FiLM gamma/beta and late
 * fusion bias) are precomputed once at model upload time so switching
 * languages requires zero H2D transfer.
 *
 * Weights are cached read-only per (pk_model*, pk_cu_ctx*, tier) and released
 * when pk_model_free() calls pk_cu_gigaam_release().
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
static INIT_ONCE        g_cu_ga_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_cu_ga_cs;
static BOOL CALLBACK    cu_ga_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_cu_ga_cs);
    return TRUE;
}
static void cache_lock(void)   { InitOnceExecuteOnce(&g_cu_ga_once, cu_ga_cs_init, NULL, NULL); EnterCriticalSection(&g_cu_ga_cs); }
static void cache_unlock(void) { LeaveCriticalSection(&g_cu_ga_cs); }
#else
#include <pthread.h>
static pthread_mutex_t g_cu_ga_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_cu_ga_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_cu_ga_mu); }
#endif

typedef struct {
    uint32_t w_off;  /* uint32 offset into w_buf (byte_off / 4) */
    uint32_t ws_off; /* float offset into f_buf for row scales */
    uint32_t R, K;
} cu_mat;

typedef struct {
    uint32_t ff1_up_b, ff1_dn_b;
    uint32_t att_n, att_qk_b, att_vg_b, att_o_b;
    uint32_t conv_in_b, conv_dw, conv_dw_b, conv_wm, conv_out_b;
    uint32_t ff2_up_b, ff2_dn_b;
    uint32_t norm;
    uint32_t film_gb_off; /* [n_slots][2*Ds] in f_buf, or 0xffffffffu if no FiLM */
    cu_mat   ff1_up, ff1_dn;
    cu_mat   att_qk, att_vg, att_o;
    cu_mat   conv_in, conv_out;
    cu_mat   ff2_up, ff2_dn;
} cu_ga_layer;

typedef struct {
    cu_mat proj, proj_t;
} cu_ga_stack;

typedef struct cu_ga_model {
    const pk_model     *m;
    pk_cu_ctx          *c;
    int                 tier;
    int                 refs;
    int                 released;
    struct cu_ga_model *next;

    pk_cu_buf w_buf;
    pk_cu_buf f_buf;

    uint32_t fe_c1_w, fe_c1_b, fe_c2_w, fe_c2_b, fe_c3_w, fe_c3_b, fe_dw_w, fe_dw_b;
    uint32_t fe_pw1_b, fe_pw2_b, fe_out_b;
    uint32_t rope_off;
    cu_mat   fe_pw1, fe_pw2, fe_out;

    cu_ga_stack  stacks[PK_GA_MAX_STACKS];
    cu_ga_layer *layers;
    uint32_t     n_layers;

    cu_mat   fusion_w0_x, fusion_w1;
    uint32_t fusion_b0_off; /* [n_slots][FH] if n_langs > 0 else [FH] */
    uint32_t fusion_b1_off;
} cu_ga_model;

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

static int fvec_push_unpanel(fvec *v, const float *src, uint32_t rows, uint32_t cols, uint32_t *off_out) {
    const size_t n = (size_t)rows * cols;
    float *tmp = malloc(n * sizeof(float));
    if (!tmp) return -1;
    for (uint32_t r = 0; r < rows; r++) {
        const uint32_t p = r / 16u, l = r % 16u;
        for (uint32_t k = 0; k < cols; k++)
            tmp[(size_t)r * cols + k] = src[((size_t)p * cols + k) * 16u + l];
    }
    int rc = fvec_push(v, tmp, (uint32_t)n, off_out);
    free(tmp);
    return rc;
}

typedef struct {
    const pk_q8 *src;
    cu_mat      *dst;
    uint64_t     byte_off;
} mat_plan;

static void free_ga_model(cu_ga_model *am) {
    if (!am) return;
    pk_cu_buf_free(am->c, &am->w_buf);
    pk_cu_buf_free(am->c, &am->f_buf);
    free(am->layers);
    free(am);
}

static cu_ga_model *upload_ga_model(pk_cu_ctx *c, const pk_model *m, int tier) {
    const pk_gigaamw *w = m->ga;
    const uint32_t L = m->n_layers, D = m->d_model;
    const uint32_t C1 = w->fe_c1, C2 = w->fe_c2, C3 = w->fe_c3;
    const uint32_t FH = w->fusion_hidden;
    const uint32_t n_mats = 3u + 2u * w->n_stacks + 9u * L + (FH ? 2u : 0u);

    cu_ga_model *am = calloc(1, sizeof *am);
    mat_plan    *plan = calloc(n_mats, sizeof *plan);
    if (!am || !plan) { free(am); free(plan); return NULL; }

    am->m = m;
    am->c = c;
    am->tier = tier;
    am->n_layers = L;
    am->layers = calloc(L, sizeof *am->layers);
    if (!am->layers) { free(am); free(plan); return NULL; }

    fvec fv = {0};
    int ok = 1;
    ok &= fvec_push(&fv, w->fe_c1_w, C1 * 9u, &am->fe_c1_w) == 0;
    ok &= fvec_push(&fv, w->fe_c1_b, C1,      &am->fe_c1_b) == 0;
    ok &= fvec_push_unpanel(&fv, w->fe_c2_w, C2, 9u * C1, &am->fe_c2_w) == 0;
    ok &= fvec_push(&fv, w->fe_c2_b, C2,      &am->fe_c2_b) == 0;
    ok &= fvec_push_unpanel(&fv, w->fe_c3_w, C3, 9u * C2, &am->fe_c3_w) == 0;
    ok &= fvec_push(&fv, w->fe_c3_b, C3,      &am->fe_c3_b) == 0;
    ok &= fvec_push(&fv, w->fe_dw_w, C3 * 9u, &am->fe_dw_w) == 0;
    ok &= fvec_push(&fv, w->fe_dw_b, C3,      &am->fe_dw_b) == 0;
    ok &= fvec_push(&fv, w->fe_pw1_b, 3u * C3, &am->fe_pw1_b) == 0;
    ok &= fvec_push(&fv, w->fe_pw2_b, C3,      &am->fe_pw2_b) == 0;
    ok &= fvec_push(&fv, w->fe_out_b, D,       &am->fe_out_b) == 0;
    ok &= fvec_push(&fv, w->rope, w->q_dim / 2u, &am->rope_off) == 0;

    uint32_t mi = 0;
    uint64_t w_total = 0;
#define ADD_MAT(SRC, DST) do { \
        plan[mi].src = &(SRC).q; \
        plan[mi].dst = &(DST); \
        plan[mi].byte_off = w_total; \
        (DST).w_off = (uint32_t)(w_total >> 2u); \
        (DST).R = (SRC).q.rows; \
        (DST).K = (SRC).q.cols; \
        ok &= fvec_push(&fv, (SRC).q.s, (SRC).q.rows, &(DST).ws_off) == 0; \
        w_total += ((uint64_t)(SRC).q.rows * (SRC).q.cols + 255ull) & ~255ull; \
        mi++; \
    } while (0)

    ADD_MAT(w->fe_pw1, am->fe_pw1);
    ADD_MAT(w->fe_pw2, am->fe_pw2);
    ADD_MAT(w->fe_out, am->fe_out);

    const uint32_t n_slots = w->n_langs > 0 ? w->n_langs + 1u : 1u;
    const uint32_t Ldim = w->lang_dim;

    for (uint32_t s = 0; s < w->n_stacks && ok; s++) {
        const pk_ga_stack *st = &w->stacks[s];
        const uint32_t Ds = st->dim, Fs = st->ff_dim, Ks = st->kernel;
        ADD_MAT(st->proj,   am->stacks[s].proj);
        ADD_MAT(st->proj_t, am->stacks[s].proj_t);
        for (uint32_t l = 0; l < st->layers && ok; l++) {
            const uint32_t gi = st->layer0 + l;
            const pk_ga_layer *sl = &w->layers[gi];
            cu_ga_layer       *dl = &am->layers[gi];
            ok &= fvec_push(&fv, sl->ff1_up_b,   Fs,      &dl->ff1_up_b)   == 0;
            ok &= fvec_push(&fv, sl->ff1_dn_b,   Ds,      &dl->ff1_dn_b)   == 0;
            ok &= fvec_push(&fv, sl->att_n,      Ds,      &dl->att_n)      == 0;
            ok &= fvec_push(&fv, sl->att_qk_b,   2u * Ds, &dl->att_qk_b)   == 0;
            ok &= fvec_push(&fv, sl->att_vg_b,   3u * Ds, &dl->att_vg_b)   == 0;
            ok &= fvec_push(&fv, sl->att_o_b,    Ds,      &dl->att_o_b)    == 0;
            ok &= fvec_push(&fv, sl->conv_in_b,  2u * Ds, &dl->conv_in_b)  == 0;
            ok &= fvec_push(&fv, sl->conv_dw,    Ds * Ks, &dl->conv_dw)    == 0;
            ok &= fvec_push(&fv, sl->conv_dw_b,  Ds,      &dl->conv_dw_b)  == 0;
            ok &= fvec_push(&fv, sl->conv_wm,    Ds,      &dl->conv_wm)    == 0;
            ok &= fvec_push(&fv, sl->conv_out_b, Ds,      &dl->conv_out_b) == 0;
            ok &= fvec_push(&fv, sl->ff2_up_b,   Fs,      &dl->ff2_up_b)   == 0;
            ok &= fvec_push(&fv, sl->ff2_dn_b,   Ds,      &dl->ff2_dn_b)   == 0;
            ok &= fvec_push(&fv, sl->norm,       Ds,      &dl->norm)       == 0;

            if (sl->film_w && w->n_langs > 0 && w->lang_embed) {
                float *tmp = malloc((size_t)n_slots * 2u * Ds * sizeof(float));
                if (!tmp) {
                    ok = 0;
                } else {
                    for (uint32_t ls = 0; ls < n_slots; ls++) {
                        const float *emb = w->lang_embed + (size_t)ls * Ldim;
                        float *out = tmp + (size_t)ls * 2u * Ds;
                        for (uint32_t r = 0; r < 2u * Ds; r++) {
                            const float *row = sl->film_w + (size_t)r * Ldim;
                            float acc = 0.0f;
                            for (uint32_t k = 0; k < Ldim; k++)
                                acc = pk_fmaf(row[k], emb[k], acc);
                            out[r] = acc + sl->film_b[r];
                        }
                    }
                    ok &= fvec_push(&fv, tmp, n_slots * 2u * Ds, &dl->film_gb_off) == 0;
                    free(tmp);
                }
            } else {
                dl->film_gb_off = 0xffffffffu;
            }

            ADD_MAT(sl->ff1_up,   dl->ff1_up);
            ADD_MAT(sl->ff1_dn,   dl->ff1_dn);
            ADD_MAT(sl->att_qk,   dl->att_qk);
            ADD_MAT(sl->att_vg,   dl->att_vg);
            ADD_MAT(sl->att_o,    dl->att_o);
            ADD_MAT(sl->conv_in,  dl->conv_in);
            ADD_MAT(sl->conv_out, dl->conv_out);
            ADD_MAT(sl->ff2_up,   dl->ff2_up);
            ADD_MAT(sl->ff2_dn,   dl->ff2_dn);
        }
    }

    if (FH > 0u && ok) {
        ADD_MAT(w->fusion_w0_x, am->fusion_w0_x);
        ADD_MAT(w->fusion_w1,   am->fusion_w1);
        if (w->n_langs > 0u && w->lang_embed) {
            float *tmp = malloc((size_t)n_slots * FH * sizeof(float));
            if (!tmp) {
                ok = 0;
            } else {
                for (uint32_t ls = 0; ls < n_slots; ls++) {
                    const float *emb = w->lang_embed + (size_t)ls * Ldim;
                    float *out = tmp + (size_t)ls * FH;
                    for (uint32_t r = 0; r < FH; r++) {
                        const float *row = w->fusion_w0_l + (size_t)r * Ldim;
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < Ldim; k++)
                            acc = pk_fmaf(row[k], emb[k], acc);
                        out[r] = acc + w->fusion_b0[r];
                    }
                }
                ok &= fvec_push(&fv, tmp, n_slots * FH, &am->fusion_b0_off) == 0;
                free(tmp);
            }
        } else {
            ok &= fvec_push(&fv, w->fusion_b0, FH, &am->fusion_b0_off) == 0;
        }
        ok &= fvec_push(&fv, w->fusion_b1, D, &am->fusion_b1_off) == 0;
    }
#undef ADD_MAT

    if (!ok || w_total >= (1ull << 34)) {
        free(fv.data); free(plan); free_ga_model(am);
        return NULL;
    }

    if (pk_cu_buf_alloc(c, &am->f_buf, (size_t)fv.len * sizeof(float)) != 0
        || pk_cu_upload(c, am->f_buf.ptr, fv.data, (size_t)fv.len * sizeof(float)) != 0
        || pk_cu_buf_alloc(c, &am->w_buf, (size_t)w_total) != 0)
        ok = 0;
    free(fv.data);

    if (ok && pk_cu_bind(c) == 0) {
        pk_cu_stager st;
        pk_cu_stager_init(c, &st, 16u * 1024u * 1024u);
        for (uint32_t i = 0; i < mi && ok; i++) {
            size_t sz = (size_t)plan[i].src->rows * plan[i].src->cols;
            if (pk_cu_stager_put(c, &st, am->w_buf.ptr + plan[i].byte_off, plan[i].src->q, sz) != 0)
                ok = 0;
        }
        pk_cu_stager_free(c, &st);
    } else {
        ok = 0;
    }

    free(plan);
    if (!ok) { free_ga_model(am); return NULL; }
    return am;
}

static cu_ga_model *g_ga_cache = NULL;

static cu_ga_model *get_ga_model(pk_cu_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (cu_ga_model *p = g_ga_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            return p;
        }
    }
    cache_unlock();

    cu_ga_model *am = upload_ga_model(c, m, tier);
    if (!am) return NULL;

    cache_lock();
    for (cu_ga_model *p = g_ga_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            free_ga_model(am);
            return p;
        }
    }
    am->refs = 1;
    am->next = g_ga_cache;
    g_ga_cache = am;
    cache_unlock();
    return am;
}

static void put_ga_model(cu_ga_model *am) {
    if (!am) return;
    int do_free = 0;
    cache_lock();
    if (--am->refs == 0 && am->released) {
        cu_ga_model **pp = &g_ga_cache;
        while (*pp && *pp != am) pp = &(*pp)->next;
        if (*pp == am) *pp = am->next;
        do_free = 1;
    }
    cache_unlock();
    if (do_free) free_ga_model(am);
}

void pk_cu_gigaam_release(const pk_model *m) {
    cu_ga_model *dead = NULL;
    cache_lock();
    cu_ga_model **pp = &g_ga_cache;
    while (*pp) {
        cu_ga_model *p = *pp;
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
        cu_ga_model *nx = dead->next;
        free_ga_model(dead);
        dead = nx;
    }
}

/* ------------------------------------------- per-transcriber workspace --- */

#define PK_CU_GA_GRAPH_CAP 8

typedef struct {
    uint32_t    B;
    uint32_t    T_pad_stride;
    uint32_t    lang_slot;
    CUgraphExec exec;
} ga_graph_ent;

struct pk_cu_gigaam {
    pk_cu_ctx   *c;
    cu_ga_model *am;
    pk_gpu_info  info;
    CUstream     stream;

    uint32_t max_T0;
    uint32_t max_Tpad;
    uint32_t max_B;
    uint32_t rope_T;

    pk_cu_buf b_feat, b_lens;
    pk_cu_buf b_f1, b_f2, b_f3, b_f4;
    pk_cu_buf b_x, b_sx, b_bypass, b_lres, b_u, b_qk, b_ao;
    pk_cu_buf b_cosr, b_sinr;
    pk_cu_buf b_act_u, b_act_d;

    ga_graph_ent graphs[PK_CU_GA_GRAPH_CAP];
    uint32_t     graph_next;
};

static void destroy_ga_graphs(pk_cu_gigaam *g) {
    pk_cu_ctx *c = g->c;
    int ok = c && !atomic_load(&c->lost) && c->cuGraphExecDestroy && pk_cu_bind(c) == 0;
    for (int i = 0; i < PK_CU_GA_GRAPH_CAP; i++) {
        if (g->graphs[i].exec) {
            if (ok) c->cuGraphExecDestroy(g->graphs[i].exec);
            g->graphs[i].exec = NULL;
        }
        g->graphs[i].B = 0;
        g->graphs[i].T_pad_stride = 0;
        g->graphs[i].lang_slot = 0;
    }
    g->graph_next = 0;
}

static void free_ws(pk_cu_gigaam *g) {
    pk_cu_ctx *c = g->c;
    destroy_ga_graphs(g);
    pk_cu_buf_free(c, &g->b_feat);
    pk_cu_buf_free(c, &g->b_lens);
    pk_cu_buf_free(c, &g->b_f1);
    pk_cu_buf_free(c, &g->b_f2);
    pk_cu_buf_free(c, &g->b_f3);
    pk_cu_buf_free(c, &g->b_f4);
    pk_cu_buf_free(c, &g->b_x);
    pk_cu_buf_free(c, &g->b_sx);
    pk_cu_buf_free(c, &g->b_bypass);
    pk_cu_buf_free(c, &g->b_lres);
    pk_cu_buf_free(c, &g->b_u);
    pk_cu_buf_free(c, &g->b_qk);
    pk_cu_buf_free(c, &g->b_ao);
    pk_cu_buf_free(c, &g->b_cosr);
    pk_cu_buf_free(c, &g->b_sinr);
    pk_cu_buf_free(c, &g->b_act_u);
    pk_cu_buf_free(c, &g->b_act_d);
    g->max_T0 = 0;
    g->max_Tpad = 0;
    g->max_B = 0;
    g->rope_T = 0;
}

static int ensure_ws(pk_cu_gigaam *g, uint32_t T0, uint32_t T_pad_stride, uint32_t B) {
    if (T0 <= g->max_T0 && T_pad_stride <= g->max_Tpad && B <= g->max_B) return 0;
    uint32_t prev_T0 = g->max_T0, prev_Tpad = g->max_Tpad, prev_B = g->max_B;
    free_ws(g);

    pk_cu_ctx        *c = g->c;
    const pk_model   *m = g->am->m;
    const pk_gigaamw *w = m->ga;

    uint32_t T0c = T0 < 512u ? 512u : T0;
    if (T0c < prev_T0) T0c = prev_T0;
    uint32_t T1c = (T0c + 1u) / 2u, T2c = (T1c + 1u) / 2u;
    uint32_t Tpad_c = (T2c + 31u) & ~31u;
    if (Tpad_c < T_pad_stride) Tpad_c = T_pad_stride;
    if (Tpad_c < prev_Tpad)    Tpad_c = prev_Tpad;
    uint32_t Bc = B < prev_B ? prev_B : B;

    const uint32_t F0 = m->n_mels;
    const uint32_t F2 = (F0 - 3u) / 2u + 1u, F3 = (F2 - 3u) / 2u + 1u;
    const uint32_t C1 = w->fe_c1, C2 = w->fe_c2, C3 = w->fe_c3, D = m->d_model;
    const uint32_t Ttot = Bc * Tpad_c;

    size_t f1_el = (size_t)T0c * F0 * C1;
    if ((size_t)T2c * F3 * C3 > f1_el) f1_el = (size_t)T2c * F3 * C3;
    size_t f2_el = (size_t)T1c * F2 * C2;
    size_t f3_el = (size_t)T2c * F3 * C3;
    size_t f4_el = (size_t)T2c * F3 * 3u * C3;

    size_t sx_el = (size_t)Ttot * D;
    size_t qk_el = (size_t)Ttot * 2u * D;
    size_t u_el  = (size_t)Ttot * (w->fusion_hidden ? w->fusion_hidden : D);
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        const pk_ga_stack *st = &w->stacks[s];
        const size_t ts_tot = (size_t)Bc * (Tpad_c / st->ds);
        if (ts_tot * st->dim > sx_el)      sx_el = ts_tot * st->dim;
        if (ts_tot * 2u * st->dim > qk_el) qk_el = ts_tot * 2u * st->dim;
        if (ts_tot * 3u * st->dim > u_el)  u_el  = ts_tot * 3u * st->dim;
        if (ts_tot * st->ff_dim > u_el)    u_el  = ts_tot * st->ff_dim;
    }

    size_t act_el = u_el;
    if (f4_el > act_el) act_el = f4_el;
    if (sx_el > act_el) act_el = sx_el;
    if ((size_t)Ttot * D > act_el) act_el = (size_t)Ttot * D;

    int ok = pk_cu_buf_alloc(c, &g->b_feat,   (size_t)T0c * F0 * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_lens,   (PK_GA_MAX_STACKS + 1u) * 4u * sizeof(uint32_t)) == 0
          && pk_cu_buf_alloc(c, &g->b_f1,     f1_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_f2,     f2_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_f3,     f3_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_f4,     f4_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_x,      (size_t)Ttot * D * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_sx,     sx_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_bypass, sx_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_lres,   sx_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_u,      u_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_qk,     qk_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_ao,     sx_el * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_cosr,   (size_t)Tpad_c * (w->q_dim / 2u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_sinr,   (size_t)Tpad_c * (w->q_dim / 2u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &g->b_act_u,  act_el) == 0
          && pk_cu_buf_alloc(c, &g->b_act_d,  (act_el / 32u + 16u) * sizeof(float)) == 0;
    if (!ok) { free_ws(g); return -1; }
    g->max_T0 = T0c;
    g->max_Tpad = Tpad_c;
    g->max_B = Bc;
    return 0;
}

/* ------------------------------------------- kernel launch helpers --- */

static inline CUresult launch_gemm(pk_cu_gigaam *g, const cu_mat *mat,
                                   CUdeviceptr out, uint32_t T,
                                   uint32_t bias_off, uint32_t flags) {
    return pk_cu_launch_gemm(g->c, g->stream, g->am->tier,
                             g->am->w_buf.ptr, g->am->f_buf.ptr,
                             g->b_act_u.ptr, g->b_act_d.ptr, out,
                             mat->R, mat->K, T, mat->R, mat->w_off, mat->ws_off, bias_off, flags);
}

static inline CUresult launch_q8(pk_cu_gigaam *g, CUdeviceptr x,
                                 uint32_t T, uint32_t N, uint32_t act) {
    void *p[6] = { &x, &g->b_act_u.ptr, &g->b_act_d.ptr, &T, &N, &act };
    uint32_t gx = (T * (N / 32u) + 31u) / 32u;
    return g->c->cuLaunchKernel(g->c->fn.quant_q8, gx, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_rms_q8(pk_cu_gigaam *g, CUdeviceptr x,
                                     uint32_t T, uint32_t D, uint32_t w_off, float eps) {
    CUdeviceptr par = g->am->f_buf.ptr;
    uint32_t b_off = 0u, mode = 4u | 1u; /* RMSNorm + fused PK_Q8 */
    void *p[11] = { &x, &par, &x, &g->b_act_u.ptr, &g->b_act_d.ptr,
                    &T, &D, &w_off, &b_off, &mode, &eps };
    return g->c->cuLaunchKernel(g->c->fn.layernorm, T, 1, 1, 256, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_fe_conv(pk_cu_gigaam *g, CUdeviceptr in, CUdeviceptr out,
                                      uint32_t Ti, uint32_t Fi, uint32_t To, uint32_t Fo,
                                      uint32_t Cin, uint32_t Cout,
                                      uint32_t w_off, uint32_t b_off, uint32_t mode) {
    CUdeviceptr par = g->am->f_buf.ptr;
    void *p[12] = { &in, &par, &out, &Ti, &Fi, &To, &Fo, &Cin, &Cout, &w_off, &b_off, &mode };
    return g->c->cuLaunchKernel(g->c->fn.ga_fe_conv,
                                (Cout + 63u) / 64u, Fo, (To + 3u) / 4u,
                                64, 1, 1, 0, g->stream, p, NULL);
}

static inline CUresult launch_post(pk_cu_gigaam *g, CUdeviceptr X, CUdeviceptr Bypass,
                                   CUdeviceptr Lres, uint32_t T, uint32_t D,
                                   uint32_t norm_off, uint32_t film_off,
                                   float p0, float p1, uint32_t mode, uint32_t q_out,
                                   CUdeviceptr lens, uint32_t gx, uint32_t gy) {
    CUdeviceptr par = g->am->f_buf.ptr;
    void *p[15] = { &X, &Bypass, &Lres, &par, &g->b_act_u.ptr, &g->b_act_d.ptr,
                    &T, &D, &norm_off, &film_off, &p0, &p1, &mode, &q_out, &lens };
    return g->c->cuLaunchKernel(g->c->fn.ga_post, gx, gy, 1, 256, 1, 1, 0, g->stream, p, NULL);
}

/* ----------------------------------------------------------- public API --- */

static int mat_is_q8(const pk_mat *mat) {
    return !mat->f && !mat->lo.q && mat->q.q && mat->q.s
        && mat->rows >= 16u && (mat->rows & 15u) == 0u
        && mat->cols >= 32u && (mat->cols & 31u) == 0u;
}

static int gigaam_model_supported(const pk_model *m) {
    if (!m || !m->ga || m->n_layers == 0) return 0;
    const pk_gigaamw *w = m->ga;
    if (!w->fe_causal || w->n_stacks == 0 || w->n_stacks > PK_GA_MAX_STACKS) return 0;
    if (m->n_mels < 7u || w->fe_c1 == 0 || (w->fe_c2 & 15u) != 0u || (w->fe_c3 & 31u) != 0u) return 0;
    const uint32_t D = m->d_model;
    if (D < 32u || D > 4096u || (D & 31u) != 0u) return 0;
    if (w->q_dim != w->v_dim || w->q_dim < 16u || w->q_dim > 128u || (w->q_dim & 15u) != 0u) return 0;
    if (w->max_ds == 0 || w->max_ds > 4u || (32u % w->max_ds) != 0u) return 0;
    if (!mat_is_q8(&w->fe_pw1) || !mat_is_q8(&w->fe_pw2) || !mat_is_q8(&w->fe_out)) return 0;
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        const pk_ga_stack *st = &w->stacks[s];
        if (st->ds == 0 || st->ds > w->max_ds || (w->max_ds % st->ds) != 0u) return 0;
        if (st->dim < 32u || st->dim > 4096u || (st->dim & 31u) != 0u) return 0;
        if (st->ff_dim < 32u || (st->ff_dim & 31u) != 0u) return 0;
        if (st->heads * w->q_dim != st->dim) return 0;
        if (st->kernel < 1u || st->kernel > 17u || (st->kernel & 1u) == 0u) return 0;
        if (!mat_is_q8(&st->proj) || !mat_is_q8(&st->proj_t)) return 0;
        for (uint32_t l = 0; l < st->layers; l++) {
            const pk_ga_layer *ly = &w->layers[st->layer0 + l];
            if (!mat_is_q8(&ly->ff1_up) || !mat_is_q8(&ly->ff1_dn)
                || !mat_is_q8(&ly->att_qk) || !mat_is_q8(&ly->att_vg) || !mat_is_q8(&ly->att_o)
                || !mat_is_q8(&ly->conv_in) || !mat_is_q8(&ly->conv_out)
                || !mat_is_q8(&ly->ff2_up) || !mat_is_q8(&ly->ff2_dn))
                return 0;
        }
    }
    if (w->fusion_hidden > 0u) {
        if (!mat_is_q8(&w->fusion_w0_x) || !mat_is_q8(&w->fusion_w1)) return 0;
    }
    return 1;
}

static uint64_t estimate_weight_bytes(const pk_model *m) {
    const pk_gigaamw *w = m->ga;
    uint64_t n = (uint64_t)w->fe_pw1.rows * w->fe_pw1.cols
               + (uint64_t)w->fe_pw2.rows * w->fe_pw2.cols
               + (uint64_t)w->fe_out.rows * w->fe_out.cols;
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        const pk_ga_stack *st = &w->stacks[s];
        n += (uint64_t)st->proj.rows * st->proj.cols
           + (uint64_t)st->proj_t.rows * st->proj_t.cols;
        for (uint32_t l = 0; l < st->layers; l++) {
            const pk_ga_layer *ly = &w->layers[st->layer0 + l];
            n += (uint64_t)ly->ff1_up.rows * ly->ff1_up.cols + (uint64_t)ly->ff1_dn.rows * ly->ff1_dn.cols
               + (uint64_t)ly->att_qk.rows * ly->att_qk.cols + (uint64_t)ly->att_vg.rows * ly->att_vg.cols
               + (uint64_t)ly->att_o.rows  * ly->att_o.cols
               + (uint64_t)ly->conv_in.rows * ly->conv_in.cols + (uint64_t)ly->conv_out.rows * ly->conv_out.cols
               + (uint64_t)ly->ff2_up.rows * ly->ff2_up.cols + (uint64_t)ly->ff2_dn.rows * ly->ff2_dn.cols;
        }
    }
    if (w->fusion_hidden > 0u) {
        n += (uint64_t)w->fusion_w0_x.rows * w->fusion_w0_x.cols
           + (uint64_t)w->fusion_w1.rows * w->fusion_w1.cols;
    }
    return n;
}

pk_cu_gigaam *pk_cu_gigaam_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!gigaam_model_supported(m)) {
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

    cu_ga_model *am = get_ga_model(c, m, c->tier);
    if (!am) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "CUDA weight upload failed");
        }
        return NULL;
    }

    pk_cu_gigaam *g = calloc(1, sizeof *g);
    if (!g) { put_ga_model(am); return NULL; }
    g->c = c;
    g->am = am;
    g->info = gi;
    if (pk_cu_bind(c) != 0 || c->cuStreamCreate(&g->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        pk_cu_gigaam_free(g);
        return NULL;
    }
    if (info_out) *info_out = g->info;
    return g;
}

void pk_cu_gigaam_free(pk_cu_gigaam *g) {
    if (!g) return;
    free_ws(g);
    if (g->c && g->stream && !atomic_load(&g->c->lost) && pk_cu_bind(g->c) == 0)
        g->c->cuStreamDestroy(g->stream);
    put_ga_model(g->am);
    free(g);
}

int pk_cu_gigaam_info(const pk_cu_gigaam *g, pk_gpu_info *out) {
    return g && pk_cu_context_info(g->c, &g->info, out);
}

static CUresult record_gigaam_body(pk_cu_gigaam *g, uint32_t B, uint32_t T_pad_stride,
                                   uint32_t lang_slot) {
    pk_cu_ctx         *c  = g->c;
    const cu_ga_model *am = g->am;
    const pk_model    *m  = am->m;
    const pk_gigaamw  *w  = m->ga;
    const uint32_t D = m->d_model, dk = w->q_dim, FH = w->fusion_hidden;
    const float    eps = w->rms_eps, scale = 1.0f / sqrtf((float)dk);
    const CUdeviceptr lens_orig = g->b_lens.ptr + (size_t)PK_GA_MAX_STACKS * 4u * sizeof(uint32_t);
    CUresult cr = CUDA_SUCCESS;

    for (uint32_t s = 0; s < w->n_stacks && cr == CUDA_SUCCESS; s++) {
        const pk_ga_stack *st = &w->stacks[s];
        const cu_ga_stack *cs = &am->stacks[s];
        const uint32_t ds = st->ds, Ds = st->dim, Fs = st->ff_dim, H = st->heads;
        const uint32_t in_d = ds * D;
        const uint32_t Ts_stride = T_pad_stride / ds;
        const uint32_t Ts_tot = B * Ts_stride;
        const CUdeviceptr lens_s = g->b_lens.ptr + (size_t)s * 4u * sizeof(uint32_t);

        /* Zero tail frames before ds > 1 stacking so odd-T pairs see exact 0.0 */
        if (ds > 1u) {
            cr = launch_post(g, g->b_x.ptr, g->b_bypass.ptr, g->b_lres.ptr,
                             T_pad_stride, D, 0u, 0xffffffffu, 0.0f, 0.0f,
                             3u, 0u, lens_orig, T_pad_stride, B);
        }

        /* Stack input projection: b_x[B*Ts_stride][ds*D] -> b_sx[B*Ts_stride][Ds] */
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_x.ptr, Ts_tot, in_d, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &cs->proj, g->b_sx.ptr, Ts_tot, 0u, 0u);

        /* Stack init: bypass = r0*sx; sx = lres = sc*sx; fused PK_Q8 for layer 0 ff1_up */
        if (cr == CUDA_SUCCESS) {
            uint32_t q_init = st->layers > 0u ? 1u : 0u;
            cr = launch_post(g, g->b_sx.ptr, g->b_bypass.ptr, g->b_lres.ptr,
                             Ts_tot, Ds, 0u, 0xffffffffu, st->res_scale[0], st->in_scale[0],
                             0u, q_init, lens_s, Ts_tot, 1u);
        }

        for (uint32_t l = 0; l < st->layers && cr == CUDA_SUCCESS; l++) {
            const uint32_t gi = st->layer0 + l;
            const cu_ga_layer *L = &am->layers[gi];

            /* 1. FF1 (b_act already holds quantized b_sx from stack init / prev layer post) */
            cr = launch_gemm(g, &L->ff1_up, g->b_u.ptr, Ts_tot, L->ff1_up_b, 1u);
            if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_u.ptr, Ts_tot, Fs, 4u /* SwishR */);
            if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->ff1_dn, g->b_sx.ptr, Ts_tot, L->ff1_dn_b, 1u | 2u);

            /* 2. Self-Attention: Q,K from RMSNorm(lres); V,gate_in,gate_out from sx */
            if (cr == CUDA_SUCCESS) cr = launch_rms_q8(g, g->b_lres.ptr, Ts_tot, Ds, L->att_n, eps);
            if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->att_qk, g->b_qk.ptr, Ts_tot, L->att_qk_b, 1u);
            if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_sx.ptr, Ts_tot, Ds, 0u);
            if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->att_vg, g->b_u.ptr, Ts_tot, L->att_vg_b, 1u);
            if (cr == CUDA_SUCCESS) {
                uint32_t ts = Ts_stride, d_ = Ds, h_ = H, dk_ = dk;
                CUdeviceptr ls_ptr = lens_s;
                void *p[9] = { &g->b_qk.ptr, &g->b_u.ptr, &g->b_cosr.ptr, &g->b_sinr.ptr,
                               &ts, &d_, &h_, &dk_, &ls_ptr };
                cr = c->cuLaunchKernel(c->fn.ga_qkv_rope, H, (Ts_stride + 3u) / 4u, B,
                                       256, 1, 1, 0, g->stream, p, NULL);
            }
            if (cr == CUDA_SUCCESS) {
                CUdeviceptr au = (dk & 31u) == 0u ? g->b_act_u.ptr : 0;
                CUdeviceptr ad = (dk & 31u) == 0u ? g->b_act_d.ptr : 0;
                uint32_t ts = Ts_stride, d_ = Ds, h_ = H, dk_ = dk;
                float sc = scale;
                CUdeviceptr ls_ptr = lens_s;
                void *p[11] = { &g->b_qk.ptr, &g->b_u.ptr, &g->b_ao.ptr, &au, &ad,
                                &ts, &d_, &h_, &dk_, &sc, &ls_ptr };
                cr = c->cuLaunchKernel(c->fn.ga_attn, H, (Ts_stride + 31u) / 32u, B,
                                       128, 1, 1, 0, g->stream, p, NULL);
            }
            if (cr == CUDA_SUCCESS && (dk & 31u) != 0u)
                cr = launch_q8(g, g->b_ao.ptr, Ts_tot, Ds, 0u);
            if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->att_o, g->b_sx.ptr, Ts_tot, L->att_o_b, 1u | 2u);

            /* 3. Conv module (global mean + dwconv + gate + SwishR + fused PK_Q8) */
            if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_sx.ptr, Ts_tot, Ds, 0u);
            if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->conv_in, g->b_u.ptr, Ts_tot, L->conv_in_b, 1u);
            if (cr == CUDA_SUCCESS) {
                CUdeviceptr par = am->f_buf.ptr, ls_ptr = lens_s;
                uint32_t ts = Ts_stride, d_ = Ds, K_dw = st->kernel;
                uint32_t dwo = L->conv_dw, dwbo = L->conv_dw_b, wmo = L->conv_wm, md = 1u;
                void *p[13] = { &g->b_u.ptr, &par, &g->b_ao.ptr, &g->b_act_u.ptr, &g->b_act_d.ptr,
                                &ts, &d_, &K_dw, &dwo, &dwbo, &wmo, &md, &ls_ptr };
                cr = c->cuLaunchKernel(c->fn.ga_conv, Ds / 32u, B, 1,
                                       256, 1, 1, 0, g->stream, p, NULL);
            }
            if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->conv_out, g->b_sx.ptr, Ts_tot, L->conv_out_b, 1u | 2u);

            /* 4. FF2 */
            if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_sx.ptr, Ts_tot, Ds, 0u);
            if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->ff2_up, g->b_u.ptr, Ts_tot, L->ff2_up_b, 1u);
            if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_u.ptr, Ts_tot, Fs, 4u /* SwishR */);
            if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &L->ff2_dn, g->b_sx.ptr, Ts_tot, L->ff2_dn_b, 1u | 2u);

            /* 5. Post-norm + 0.25 residual + optional FiLM + bypass accumulate + lres save */
            if (cr == CUDA_SUCCESS) {
                uint32_t film_off = (L->film_gb_off != 0xffffffffu)
                    ? (L->film_gb_off + lang_slot * 2u * Ds)
                    : 0xffffffffu;
                uint32_t q_next = (l + 1u < st->layers) ? 1u : 0u;
                cr = launch_post(g, g->b_sx.ptr, g->b_bypass.ptr, g->b_lres.ptr,
                                 Ts_tot, Ds, L->norm, film_off, eps, st->res_scale[l + 1u],
                                 1u, q_next, lens_s, Ts_tot, 1u);
            }
        }

        /* Stack output projection: b_x += b_bypass @ proj_t^T (zero-copy unstack!) */
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_bypass.ptr, Ts_tot, Ds, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &cs->proj_t, g->b_x.ptr, Ts_tot, 0u, 2u);
    }

    /* Output scalar RmsNorm + optional language late fusion MLP */
    if (cr == CUDA_SUCCESS) {
        const uint32_t Ttot = B * T_pad_stride;
        const float out_scale = w->out_norm[0];
        const float out_eps2  = w->out_norm[1] * w->out_norm[1];
        cr = launch_post(g, g->b_x.ptr, g->b_bypass.ptr, g->b_lres.ptr,
                         Ttot, D, 0u, 0xffffffffu, out_scale, out_eps2,
                         2u, FH > 0u ? 1u : 0u, lens_orig, Ttot, 1u);
        if (cr == CUDA_SUCCESS && FH > 0u) {
            uint32_t b0_off = am->fusion_b0_off + (w->n_langs > 0u ? lang_slot * FH : 0u);
            cr = launch_gemm(g, &am->fusion_w0_x, g->b_u.ptr, Ttot, b0_off, 1u | 4u /* +bias +ReLU */);
            if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_u.ptr, Ttot, FH, 0u);
            if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &am->fusion_w1, g->b_x.ptr, Ttot, am->fusion_b1_off, 1u | 2u);
        }
    }
    return cr;
}

int pk_cu_gigaam_encode_batch(pk_cu_gigaam *g, uint32_t B, const float *const *feats,
                              const uint32_t *T0s, uint32_t lang_slot,
                              float *const *x_outs, uint32_t *T2_outs) {
    if (!g || !feats || !T0s || !x_outs || B == 0 || B > PK_GPU_GIGAAM_MAX_BATCH)
        return -1;
    if (atomic_load(&g->c->lost) || pk_cu_bind(g->c) != 0)
        return -1;

    const cu_ga_model *am = g->am;
    const pk_model    *m  = am->m;
    const pk_gigaamw  *w  = m->ga;
    if (w->n_langs == 0u) lang_slot = 0u;
    else if (lang_slot > w->n_langs) return -1;

    uint32_t T0_max = 0, T2_lens[4] = {0, 0, 0, 0}, T2_max = 0;
    for (uint32_t b = 0; b < B; b++) {
        if (!feats[b] || !x_outs[b] || T0s[b] == 0) return -1;
        if (T0s[b] > T0_max) T0_max = T0s[b];
        uint32_t t1 = (T0s[b] + 1u) / 2u, t2 = (t1 + 1u) / 2u;
        T2_lens[b] = t2;
        if (t2 > T2_max) T2_max = t2;
    }
    uint32_t T_pad_stride = (T2_max + 31u) & ~31u;
    if (ensure_ws(g, T0_max, T_pad_stride, B) != 0) return -1;

    uint32_t lens_all[PK_GA_MAX_STACKS + 1u][4];
    memset(lens_all, 0, sizeof lens_all);
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        uint32_t ds = w->stacks[s].ds;
        for (uint32_t b = 0; b < B; b++)
            lens_all[s][b] = (T2_lens[b] + ds - 1u) / ds;
    }
    for (uint32_t b = 0; b < B; b++)
        lens_all[PK_GA_MAX_STACKS][b] = T2_lens[b];

    pk_cu_ctx     *c  = g->c;
    const uint32_t F0 = m->n_mels;
    const uint32_t F2 = (F0 - 3u) / 2u + 1u, F3 = (F2 - 3u) / 2u + 1u;
    const uint32_t C1 = w->fe_c1, C2 = w->fe_c2, C3 = w->fe_c3, D = m->d_model;
    const double   t_start = pk_env_on("PIQUITO_GPU_PROFILE") ? pk_os_now() : 0.0;

    CUresult cr = c->cuMemcpyHtoDAsync(g->b_lens.ptr, lens_all, sizeof lens_all, g->stream);

    /* 1. Frontend per chunk -> packed into b_x[b * T_pad_stride ..] */
    for (uint32_t b = 0; b < B && cr == CUDA_SUCCESS; b++) {
        const uint32_t t0 = T0s[b], t1 = (t0 + 1u) / 2u, t2 = T2_lens[b], p2 = t2 * F3;
        cr = c->cuMemcpyHtoDAsync(g->b_feat.ptr, feats[b], (size_t)t0 * F0 * sizeof(float), g->stream);
        if (cr == CUDA_SUCCESS) cr = launch_fe_conv(g, g->b_feat.ptr, g->b_f1.ptr, t0, F0, t0, F0, 1u, C1, am->fe_c1_w, am->fe_c1_b, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_fe_conv(g, g->b_f1.ptr,   g->b_f2.ptr, t0, F0, t1, F2, C1, C2, am->fe_c2_w, am->fe_c2_b, 1u);
        if (cr == CUDA_SUCCESS) cr = launch_fe_conv(g, g->b_f2.ptr,   g->b_f3.ptr, t1, F2, t2, F3, C2, C3, am->fe_c3_w, am->fe_c3_b, 1u);
        if (cr == CUDA_SUCCESS) cr = launch_fe_conv(g, g->b_f3.ptr,   g->b_f1.ptr, t2, F3, t2, F3, C3, C3, am->fe_dw_w, am->fe_dw_b, 2u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_f1.ptr, p2, C3, 0u);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &am->fe_pw1, g->b_f4.ptr, p2, am->fe_pw1_b, 1u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_f4.ptr, p2, 3u * C3, 5u /* SwishL */);
        if (cr == CUDA_SUCCESS) cr = launch_gemm(g, &am->fe_pw2, g->b_f3.ptr, p2, am->fe_pw2_b, 1u | 2u);
        if (cr == CUDA_SUCCESS) cr = launch_q8(g, g->b_f3.ptr, t2, F3 * C3, 0u);
        if (cr == CUDA_SUCCESS) {
            CUdeviceptr dst = g->b_x.ptr + (size_t)b * T_pad_stride * D * sizeof(float);
            cr = launch_gemm(g, &am->fe_out, dst, t2, am->fe_out_b, 1u);
            if (cr == CUDA_SUCCESS && t2 < T_pad_stride)
                cr = c->cuMemsetD8Async(dst + (size_t)t2 * D * sizeof(float), 0,
                                        (size_t)(T_pad_stride - t2) * D * sizeof(float), g->stream);
        }
    }

    /* 2. Shared RoPE cos/sin table (cached up to max T_pad_stride) */
    if (cr == CUDA_SUCCESS && T_pad_stride > g->rope_T) {
        CUdeviceptr par = am->f_buf.ptr;
        uint32_t t_ = T_pad_stride, hd = w->q_dim / 2u, ro = am->rope_off;
        void *p[6] = { &par, &g->b_cosr.ptr, &g->b_sinr.ptr, &t_, &hd, &ro };
        cr = c->cuLaunchKernel(c->fn.ga_rope_table, (t_ * hd + 255u) / 256u, 1, 1,
                               256, 1, 1, 0, g->stream, p, NULL);
        if (cr == CUDA_SUCCESS)
            g->rope_T = T_pad_stride;
    }

    /* 3. All Zapformer stacks + output RmsNorm + late fusion (CUDA-Graphed!) */
    if (cr == CUDA_SUCCESS) {
        CUgraphExec exec = NULL;
        for (int i = 0; i < PK_CU_GA_GRAPH_CAP; i++) {
            if (g->graphs[i].exec && g->graphs[i].B == B
                && g->graphs[i].T_pad_stride == T_pad_stride
                && g->graphs[i].lang_slot == lang_slot) {
                exec = g->graphs[i].exec;
                break;
            }
        }
        if (!exec && c->has_graphs) {
            CUgraph graph = NULL;
            if (c->cuStreamBeginCapture(g->stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
                CUresult rcr = record_gigaam_body(g, B, T_pad_stride, lang_slot);
                CUresult ecr = c->cuStreamEndCapture(g->stream, &graph);
                if (rcr == CUDA_SUCCESS && ecr == CUDA_SUCCESS && graph) {
                    CUresult icr = c->cuGraphInstantiateWithFlags
                        ? c->cuGraphInstantiateWithFlags(&exec, graph, 0)
                        : c->cuGraphInstantiate(&exec, graph, NULL, NULL, 0);
                    c->cuGraphDestroy(graph);
                    if (icr == CUDA_SUCCESS && exec) {
                        uint32_t slot = g->graph_next++ % PK_CU_GA_GRAPH_CAP;
                        if (g->graphs[slot].exec) c->cuGraphExecDestroy(g->graphs[slot].exec);
                        g->graphs[slot].B = B;
                        g->graphs[slot].T_pad_stride = T_pad_stride;
                        g->graphs[slot].lang_slot = lang_slot;
                        g->graphs[slot].exec = exec;
                    } else {
                        exec = NULL;
                    }
                } else if (graph) {
                    c->cuGraphDestroy(graph);
                }
            }
        }
        cr = exec ? c->cuGraphLaunch(exec, g->stream)
                  : record_gigaam_body(g, B, T_pad_stride, lang_slot);
    }

    /* 4. D2H valid frames [0..T2_lens[b]) per batch slot */
    for (uint32_t b = 0; b < B && cr == CUDA_SUCCESS; b++) {
        cr = c->cuMemcpyDtoHAsync(x_outs[b],
                                  g->b_x.ptr + (size_t)b * T_pad_stride * D * sizeof(float),
                                  (size_t)T2_lens[b] * D * sizeof(float), g->stream);
    }
    if (cr != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA kernel launch failed");
        return -1;
    }
    if (pk_cu_stream_sync(c, g->stream) != 0)
        return -1;

    if (t_start > 0.0) {
        double ms = (pk_os_now() - t_start) * 1000.0;
        fprintf(stderr, "cuda gigaam batch B=%u T2_max=%u lang=%u (tier %d): %.2f ms (%.2f ms/chunk)\n",
                B, T2_max, lang_slot, am->tier, ms, ms / (double)B);
    }
    for (uint32_t b = 0; b < B; b++)
        if (T2_outs) T2_outs[b] = T2_lens[b];
    return 0;
}

uint32_t pk_cu_gigaam_encode(pk_cu_gigaam *g, const float *feat, uint32_t T0,
                             uint32_t lang_slot, float *x_out) {
    uint32_t T2 = 0;
    if (pk_cu_gigaam_encode_batch(g, 1u, &feat, &T0, lang_slot, &x_out, &T2) != 0)
        return 0;
    return T2;
}
