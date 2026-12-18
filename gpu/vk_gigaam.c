/* GigaAM Multilingual v2 Zapformer encoder on Vulkan:
 * Runs the causal Conv2d + ConvNeXt frontend, all Zapformer stacks (zero-copy
 * 2x downsampling via 32-frame stride alignment, RoPE + gated FlashAttention,
 * global-mean depthwise conv, 0.25 residual post-RMSNorm, optional language
 * FiLM), output scalar RmsNorm, and language late fusion across Tier 1
 * (coop_matrix FP16), Tier 2 (dot4x8 exact PK_Q8), and Tier 3 (FP16 f16vec2),
 * splitting submissions around PK_VK_PART_S (0.1 s) for watchdog safety.
 *
 * Weights are cached read-only per (pk_model*, pk_vk_ctx*, tier) and released
 * when pk_model_free() calls pk_vk_gigaam_release().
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
static INIT_ONCE        g_ga_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_ga_cs;
static BOOL CALLBACK    ga_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_ga_cs);
    return TRUE;
}
static void cache_lock(void)   { InitOnceExecuteOnce(&g_ga_once, ga_cs_init, NULL, NULL); EnterCriticalSection(&g_ga_cs); }
static void cache_unlock(void) { LeaveCriticalSection(&g_ga_cs); }
#else
#include <pthread.h>
static pthread_mutex_t g_ga_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void)   { pthread_mutex_lock(&g_ga_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_ga_mu); }
#endif

#define PK_VK_GA_MAX_WBUFS 24

typedef struct {
    uint32_t buf_idx;
    uint32_t w_off;  /* element offset: int32 (T2), float16_t (T1), f16vec2 (T3) */
    uint32_t ws_off; /* float offset into f_buf for row scales */
    uint32_t R, K;
} vk_mat;

typedef struct {
    uint32_t ff1_up_b, ff1_dn_b;
    uint32_t att_n, att_qk_b, att_vg_b, att_o_b;
    uint32_t conv_in_b, conv_dw, conv_dw_b, conv_wm, conv_out_b;
    uint32_t ff2_up_b, ff2_dn_b;
    uint32_t norm;
    uint32_t film_gb_off; /* [n_slots][2*Ds] in f_buf, or 0xffffffffu if no FiLM */
    vk_mat   ff1_up, ff1_dn;
    vk_mat   att_qk, att_vg, att_o;
    vk_mat   conv_in, conv_out;
    vk_mat   ff2_up, ff2_dn;
} vk_ga_layer;

typedef struct {
    vk_mat proj, proj_t;
} vk_ga_stack;

typedef struct vk_ga_model {
    const pk_model     *m;
    pk_vk_ctx          *c;
    int                 tier;
    int                 refs;
    int                 released;
    struct vk_ga_model *next;

    pk_vk_buf w_bufs[PK_VK_GA_MAX_WBUFS];
    uint32_t  n_wbufs;
    pk_vk_buf f_buf;

    uint32_t fe_c1_w, fe_c1_b, fe_c2_w, fe_c2_b, fe_c3_w, fe_c3_b, fe_dw_w, fe_dw_b;
    uint32_t fe_pw1_b, fe_pw2_b, fe_out_b;
    vk_mat   fe_pw1, fe_pw2, fe_out;

    vk_ga_stack  stacks[PK_GA_MAX_STACKS];
    vk_ga_layer *layers;
    uint32_t     n_layers;

    vk_mat   fusion_w0_x, fusion_w1;
    uint32_t fusion_b0_off;
    uint32_t fusion_b1_off;
} vk_ga_model;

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
    vk_mat      *dst;
    uint64_t     byte_off;
    uint32_t     buf_idx;
} mat_plan;

typedef struct {
    unsigned char  *base;
    const mat_plan *items;
    uint32_t        count;
    int             tier;
} unpack_job;

static void unpack_one(const pk_q8 *src, unsigned char *dst, int tier) {
    const uint32_t R = src->rows, K = src->cols, K4 = K / 4u;
    if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
        memcpy(dst, src->q, (size_t)R * K);
        return;
    }
    uint16_t *h = (uint16_t *)dst;
    for (uint32_t r = 0; r < R; r++) {
        const float sc = src->s[r];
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
    unpack_one(mp->src, j->base + mp->byte_off, j->tier);
}

static void free_ga_model(vk_ga_model *am) {
    if (!am) return;
    pk_vk_ctx *c = am->c;
    if (c && c->dev) {
        for (uint32_t i = 0; i < am->n_wbufs; i++)
            pk_vk_buf_free(c, &am->w_bufs[i]);
        pk_vk_buf_free(c, &am->f_buf);
    }
    free(am->layers);
    free(am);
}

static vk_ga_model *upload_ga_model(pk_vk_ctx *c, const pk_model *m, int tier) {
    const pk_gigaamw *w = m->ga;
    const uint32_t L = m->n_layers, D = m->d_model;
    const uint32_t C1 = w->fe_c1, C2 = w->fe_c2, C3 = w->fe_c3, FH = w->fusion_hidden;
    const uint32_t n_mats = 3u + 2u * w->n_stacks + 9u * L + (FH ? 2u : 0u);

    vk_ga_model *am = calloc(1, sizeof *am);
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

    uint32_t mi = 0;
#define ADD_MAT(SRC, DST) do { \
        plan[mi].src = &(SRC).q; \
        plan[mi].dst = &(DST); \
        (DST).R = (SRC).q.rows; \
        (DST).K = (SRC).q.cols; \
        ok &= fvec_push(&fv, (SRC).q.s, (SRC).q.rows, &(DST).ws_off) == 0; \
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
            vk_ga_layer       *dl = &am->layers[gi];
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

    if (!ok) { free(fv.data); free(plan); free_ga_model(am); return NULL; }

    uint64_t chunk_cap = 128ull * 1024ull * 1024ull;
    if (c->max_ssbo_range > 0 && (uint64_t)c->max_ssbo_range < chunk_cap)
        chunk_cap = (uint64_t)c->max_ssbo_range;
    chunk_cap &= ~255ull;

    const uint64_t bpe = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1ull : 2ull;
    const uint64_t off_div = (tier == PK_VK_TIER_1_W8A16) ? 2ull : 4ull;

    uint64_t chunk_sz[PK_VK_GA_MAX_WBUFS] = {0};
    uint32_t chunk_lo[PK_VK_GA_MAX_WBUFS] = {0};
    uint32_t chunk_hi[PK_VK_GA_MAX_WBUFS] = {0};
    uint32_t cur = 0;
    chunk_lo[0] = 0;
    for (uint32_t i = 0; i < mi; i++) {
        uint64_t sz = (uint64_t)plan[i].src->rows * plan[i].src->cols * bpe;
        sz = (sz + 255ull) & ~255ull;
        if (chunk_sz[cur] > 0 && chunk_sz[cur] + sz > chunk_cap) {
            chunk_hi[cur] = i;
            cur++;
            if (cur >= PK_VK_GA_MAX_WBUFS) { ok = 0; break; }
            chunk_lo[cur] = i;
        }
        plan[i].buf_idx = cur;
        plan[i].byte_off = chunk_sz[cur];
        plan[i].dst->buf_idx = cur;
        plan[i].dst->w_off = (uint32_t)(chunk_sz[cur] / off_div);
        chunk_sz[cur] += sz;
    }
    if (ok) {
        chunk_hi[cur] = mi;
        am->n_wbufs = cur + 1u;
    }

    if (ok) {
        VkDeviceSize fsz = (VkDeviceSize)fv.len * sizeof(float);
        if (pk_vk_buf_alloc(c, &am->f_buf, fsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0
            || pk_vk_buf_upload(c, &am->f_buf, fv.data, fsz, 0) != 0)
            ok = 0;
    }
    free(fv.data);

    pk_pool *pool = (ok && mi > 16) ? pk_pool_new(pk_os_cores()) : NULL;
    for (uint32_t bi = 0; bi < am->n_wbufs && ok; bi++) {
        VkDeviceSize bsz = (VkDeviceSize)chunk_sz[bi];
        if (pk_vk_buf_alloc(c, &am->w_bufs[bi], bsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) {
            ok = 0;
            break;
        }
        uint32_t cnt = chunk_hi[bi] - chunk_lo[bi];
        if (am->w_bufs[bi].mapped) {
            unpack_job uj = { (unsigned char *)am->w_bufs[bi].mapped, plan + chunk_lo[bi], cnt, tier };
            if (pool) pk_pool_run(pool, unpack_item, &uj, (int)cnt);
            else for (uint32_t k = 0; k < cnt; k++) unpack_item(&uj, (int)k, 0);
            if (!am->w_bufs[bi].coherent && c->vkFlushMappedMemoryRanges) {
                VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, am->w_bufs[bi].mem, 0, VK_WHOLE_SIZE };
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
            if (pk_vk_copy_weights(c, stg.buf, am->w_bufs[bi].buf, bsz) != 0)
                ok = 0;
            pk_vk_buf_free(c, &stg);
        }
    }
    pk_pool_free(pool);
    free(plan);

    if (!ok) {
        free_ga_model(am);
        return NULL;
    }
    return am;
}

static vk_ga_model *g_ga_cache = NULL;

static vk_ga_model *get_ga_model(pk_vk_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (vk_ga_model *p = g_ga_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            return p;
        }
    }
    cache_unlock();

    vk_ga_model *am = upload_ga_model(c, m, tier);
    if (!am) return NULL;

    cache_lock();
    for (vk_ga_model *p = g_ga_cache; p; p = p->next) {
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

static void put_ga_model(vk_ga_model *am) {
    if (!am) return;
    int do_free = 0;
    cache_lock();
    if (--am->refs == 0 && am->released)
        do_free = 1;
    cache_unlock();
    if (do_free) free_ga_model(am);
}

void pk_vk_gigaam_release(const pk_model *m) {
    vk_ga_model *to_free = NULL;
    cache_lock();
    vk_ga_model **pp = &g_ga_cache;
    while (*pp) {
        vk_ga_model *p = *pp;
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
        vk_ga_model *n = to_free->next;
        free_ga_model(to_free);
        to_free = n;
    }
}

/* ------------------------------------------- per-transcriber workspace --- */

enum {
    GA_OUT_F4 = 0,
    GA_OUT_F3 = 1,
    GA_OUT_X  = 2,
    GA_OUT_SX = 3,
    GA_OUT_U  = 4,
    GA_OUT_QK = 5,
    GA_OUT_AO = 6,
    GA_OUT_N  = 7
};

struct pk_vk_gigaam {
    pk_vk_ctx   *c;
    vk_ga_model *am;
    pk_gpu_info  info;

    VkCommandPool    cp;
    VkCommandBuffer  cmd;
    VkFence          fen;
    VkDescriptorPool dp;

    uint32_t cap_T0;
    uint32_t cap_Tpad;
    uint32_t cap_B;
    uint32_t rope_T;

    pk_vk_buf b_in;    /* host-visible input staging [B][T0][F0] */
    pk_vk_buf b_feat;  /* device-local single-chunk [T0][F0] */
    pk_vk_buf b_out;   /* host-visible output staging [B*Tpad][D] */
    pk_vk_buf b_f1, b_f2, b_f3, b_f4;
    pk_vk_buf b_x, b_sx, b_bypass, b_lres, b_u, b_qk, b_ao;
    pk_vk_buf b_cosr, b_sinr;
    pk_vk_buf b_act_u, b_act_d;

    VkDescriptorSet ds_gemm[PK_VK_GA_MAX_WBUFS][GA_OUT_N];
    VkDescriptorSet ds_fe_c1, ds_fe_c2, ds_fe_c3, ds_fe_dw;
    VkDescriptorSet ds_qcast_f1, ds_qcast_f4, ds_qcast_f3;
    VkDescriptorSet ds_qcast_x, ds_qcast_sx, ds_qcast_u, ds_qcast_ao, ds_qcast_bypass;
    VkDescriptorSet ds_ln_lres;
    VkDescriptorSet ds_qkv_rope, ds_attn, ds_conv;
    VkDescriptorSet ds_post_sx, ds_post_x;

    double layer_s; /* seconds per layer-frame in last submission */
};

#define PK_VK_PART_S 0.1

static int run_part(pk_vk_gigaam *g, VkCommandBuffer cmd, uint64_t frame_layers,
                    double *spent, double *longest) {
    pk_vk_ctx *c = g->c;
    if (pk_vk_cmd_done(c, cmd) != 0)
        return -1;
    c->vkEndCommandBuffer(cmd);
    const double t0 = pk_os_now();
    if (pk_vk_submit_done(c, cmd, g->fen) != 0)
        return -1;
    const double s = pk_os_now() - t0;
    if (frame_layers > 0)
        g->layer_s = s / (double)frame_layers;
    *spent += s;
    if (s > *longest)
        *longest = s;
    return 0;
}

static void free_ws(pk_vk_gigaam *g) {
    pk_vk_ctx *c = g->c;
    pk_vk_buf_free(c, &g->b_in);
    pk_vk_buf_free(c, &g->b_feat);
    pk_vk_buf_free(c, &g->b_out);
    pk_vk_buf_free(c, &g->b_f1);
    pk_vk_buf_free(c, &g->b_f2);
    pk_vk_buf_free(c, &g->b_f3);
    pk_vk_buf_free(c, &g->b_f4);
    pk_vk_buf_free(c, &g->b_x);
    pk_vk_buf_free(c, &g->b_sx);
    pk_vk_buf_free(c, &g->b_bypass);
    pk_vk_buf_free(c, &g->b_lres);
    pk_vk_buf_free(c, &g->b_u);
    pk_vk_buf_free(c, &g->b_qk);
    pk_vk_buf_free(c, &g->b_ao);
    pk_vk_buf_free(c, &g->b_cosr);
    pk_vk_buf_free(c, &g->b_sinr);
    pk_vk_buf_free(c, &g->b_act_u);
    pk_vk_buf_free(c, &g->b_act_d);
    g->cap_T0 = 0;
    g->cap_Tpad = 0;
    g->cap_B = 0;
    g->rope_T = 0;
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

static int ensure_ws(pk_vk_gigaam *g, uint32_t T0, uint32_t T_pad_stride, uint32_t B) {
    if (T0 <= g->cap_T0 && T_pad_stride <= g->cap_Tpad && B <= g->cap_B) return 0;
    pk_vk_ctx        *c = g->c;
    const pk_model   *m = g->am->m;
    const pk_gigaamw *w = m->ga;
    const int         tier = g->am->tier;

    uint32_t cap = T0 < 512u ? 512u : T0;
    if (g->cap_T0 > 0 && cap < g->cap_T0) cap = g->cap_T0;
    uint32_t T1c = (cap + 1u) / 2u, T2c = (T1c + 1u) / 2u;
    uint32_t Tpad_c = (T2c + 31u) & ~31u;
    if (Tpad_c < T_pad_stride) Tpad_c = T_pad_stride;
    if (Tpad_c < g->cap_Tpad)  Tpad_c = g->cap_Tpad;
    uint32_t cap_b = B > g->cap_B ? B : g->cap_B;
    if (cap_b > PK_GPU_GIGAAM_MAX_BATCH) cap_b = PK_GPU_GIGAAM_MAX_BATCH;

    free_ws(g);

    const uint32_t F0 = m->n_mels;
    const uint32_t F2 = (F0 - 3u) / 2u + 1u, F3 = (F2 - 3u) / 2u + 1u;
    const uint32_t C1 = w->fe_c1, C2 = w->fe_c2, C3 = w->fe_c3, D = m->d_model;
    const uint32_t Ttot = cap_b * Tpad_c;

    size_t f1_el = (size_t)cap * F0 * C1;
    if ((size_t)T2c * F3 * C3 > f1_el) f1_el = (size_t)T2c * F3 * C3;
    size_t f2_el = (size_t)T1c * F2 * C2;
    size_t f3_el = (size_t)T2c * F3 * C3;
    size_t f4_el = (size_t)T2c * F3 * 3u * C3;

    size_t sx_el = (size_t)Ttot * D;
    size_t qk_el = (size_t)Ttot * 2u * D;
    size_t u_el  = (size_t)Ttot * (w->fusion_hidden ? w->fusion_hidden : D);
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        const pk_ga_stack *st = &w->stacks[s];
        const size_t ts_tot = (size_t)cap_b * (Tpad_c / st->ds);
        if (ts_tot * st->dim > sx_el)      sx_el = ts_tot * st->dim;
        if (ts_tot * 2u * st->dim > qk_el) qk_el = ts_tot * 2u * st->dim;
        if (ts_tot * 3u * st->dim > u_el)  u_el  = ts_tot * 3u * st->dim;
        if (ts_tot * st->ff_dim > u_el)    u_el  = ts_tot * st->ff_dim;
    }

    size_t act_el = u_el;
    if (f4_el > act_el) act_el = f4_el;
    if (sx_el > act_el) act_el = sx_el;
    if ((size_t)Ttot * D > act_el) act_el = (size_t)Ttot * D;

    const size_t act_bpe = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1u : 2u;
    const VkFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    int ok = 1;
    ok &= pk_vk_buf_alloc(c, &g->b_in,     (VkDeviceSize)cap_b * cap * F0 * 4u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_feat,   (VkDeviceSize)cap * F0 * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_out,    (VkDeviceSize)Ttot * D * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_f1,     (VkDeviceSize)f1_el * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_f2,     (VkDeviceSize)f2_el * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_f3,     (VkDeviceSize)f3_el * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_f4,     (VkDeviceSize)f4_el * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_x,      (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_sx,     (VkDeviceSize)sx_el * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_bypass, (VkDeviceSize)sx_el * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_lres,   (VkDeviceSize)sx_el * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_u,      (VkDeviceSize)u_el * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_qk,     (VkDeviceSize)qk_el * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_ao,     (VkDeviceSize)sx_el * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_cosr,   (VkDeviceSize)Tpad_c * (w->q_dim / 2u) * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_sinr,   (VkDeviceSize)Tpad_c * (w->q_dim / 2u) * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_act_u,  (VkDeviceSize)act_el * act_bpe, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_act_d,  (VkDeviceSize)((act_el / 32u) + 16u) * 4u, ssbo, 0) == 0;
    if (!ok) { free_ws(g); return -1; }

    c->vkResetDescriptorPool(c->dev, g->dp, 0);
    const pk_vk_pipe *gp = gemm_pipe_for(c, tier);
    VkBuffer out_bufs[GA_OUT_N] = {
        g->b_f4.buf, g->b_f3.buf, g->b_x.buf, g->b_sx.buf, g->b_u.buf, g->b_qk.buf, g->b_ao.buf
    };
    for (uint32_t bi = 0; bi < g->am->n_wbufs; bi++) {
        for (int oi = 0; oi < GA_OUT_N; oi++) {
            g->ds_gemm[bi][oi] = alloc_ds(c, g->dp, gp->dsl);
            if (!g->ds_gemm[bi][oi]) { free_ws(g); return -1; }
            if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
                VkBuffer b[5] = { g->am->w_bufs[bi].buf, g->am->f_buf.buf, g->b_act_u.buf, g->b_act_d.buf, out_bufs[oi] };
                pk_vk_write_ds(c, g->ds_gemm[bi][oi], 5, b);
            } else {
                VkBuffer b[4] = { g->am->w_bufs[bi].buf, g->am->f_buf.buf, g->b_act_u.buf, out_bufs[oi] };
                pk_vk_write_ds(c, g->ds_gemm[bi][oi], 4, b);
            }
        }
    }

    g->ds_fe_c1        = alloc_ds(c, g->dp, c->pipes.gigaam_fe_conv.dsl);
    g->ds_fe_c2        = alloc_ds(c, g->dp, c->pipes.gigaam_fe_conv.dsl);
    g->ds_fe_c3        = alloc_ds(c, g->dp, c->pipes.gigaam_fe_conv.dsl);
    g->ds_fe_dw        = alloc_ds(c, g->dp, c->pipes.gigaam_fe_conv.dsl);
    g->ds_qcast_f1     = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_f4     = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_f3     = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_x      = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_sx     = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_u      = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_ao     = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_bypass = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_ln_lres      = alloc_ds(c, g->dp, c->pipes.layernorm.dsl);
    g->ds_qkv_rope     = alloc_ds(c, g->dp, c->pipes.gigaam_qkv_rope.dsl);
    g->ds_attn         = alloc_ds(c, g->dp, c->pipes.gigaam_attn.dsl);
    g->ds_conv         = alloc_ds(c, g->dp, c->pipes.gigaam_conv.dsl);
    g->ds_post_sx      = alloc_ds(c, g->dp, c->pipes.gigaam_post.dsl);
    g->ds_post_x       = alloc_ds(c, g->dp, c->pipes.gigaam_post.dsl);

    if (!g->ds_fe_c1 || !g->ds_fe_c2 || !g->ds_fe_c3 || !g->ds_fe_dw
        || !g->ds_qcast_f1 || !g->ds_qcast_f4 || !g->ds_qcast_f3
        || !g->ds_qcast_x || !g->ds_qcast_sx || !g->ds_qcast_u || !g->ds_qcast_ao || !g->ds_qcast_bypass
        || !g->ds_ln_lres || !g->ds_qkv_rope || !g->ds_attn || !g->ds_conv
        || !g->ds_post_sx || !g->ds_post_x) {
        free_ws(g);
        return -1;
    }

    { VkBuffer b[3] = { g->b_feat.buf, g->am->f_buf.buf, g->b_f1.buf }; pk_vk_write_ds(c, g->ds_fe_c1, 3, b); }
    { VkBuffer b[3] = { g->b_f1.buf,   g->am->f_buf.buf, g->b_f2.buf }; pk_vk_write_ds(c, g->ds_fe_c2, 3, b); }
    { VkBuffer b[3] = { g->b_f2.buf,   g->am->f_buf.buf, g->b_f3.buf }; pk_vk_write_ds(c, g->ds_fe_c3, 3, b); }
    { VkBuffer b[3] = { g->b_f3.buf,   g->am->f_buf.buf, g->b_f1.buf }; pk_vk_write_ds(c, g->ds_fe_dw, 3, b); }
    { VkBuffer b[3] = { g->b_f1.buf,     g->b_act_u.buf, g->b_act_d.buf }; pk_vk_write_ds(c, g->ds_qcast_f1,     3, b); }
    { VkBuffer b[3] = { g->b_f4.buf,     g->b_act_u.buf, g->b_act_d.buf }; pk_vk_write_ds(c, g->ds_qcast_f4,     3, b); }
    { VkBuffer b[3] = { g->b_f3.buf,     g->b_act_u.buf, g->b_act_d.buf }; pk_vk_write_ds(c, g->ds_qcast_f3,     3, b); }
    { VkBuffer b[3] = { g->b_x.buf,      g->b_act_u.buf, g->b_act_d.buf }; pk_vk_write_ds(c, g->ds_qcast_x,      3, b); }
    { VkBuffer b[3] = { g->b_sx.buf,     g->b_act_u.buf, g->b_act_d.buf }; pk_vk_write_ds(c, g->ds_qcast_sx,     3, b); }
    { VkBuffer b[3] = { g->b_u.buf,      g->b_act_u.buf, g->b_act_d.buf }; pk_vk_write_ds(c, g->ds_qcast_u,      3, b); }
    { VkBuffer b[3] = { g->b_ao.buf,     g->b_act_u.buf, g->b_act_d.buf }; pk_vk_write_ds(c, g->ds_qcast_ao,     3, b); }
    { VkBuffer b[3] = { g->b_bypass.buf, g->b_act_u.buf, g->b_act_d.buf }; pk_vk_write_ds(c, g->ds_qcast_bypass, 3, b); }
    { VkBuffer b[5] = { g->b_lres.buf, g->am->f_buf.buf, g->b_lres.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_ln_lres, 5, b); }
    { VkBuffer b[4] = { g->b_qk.buf, g->b_u.buf, g->b_cosr.buf, g->b_sinr.buf };
      pk_vk_write_ds(c, g->ds_qkv_rope, 4, b); }
    { VkBuffer b[3] = { g->b_qk.buf, g->b_u.buf, g->b_ao.buf };
      pk_vk_write_ds(c, g->ds_attn, 3, b); }
    { VkBuffer b[5] = { g->b_u.buf, g->am->f_buf.buf, g->b_ao.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_conv, 5, b); }
    { VkBuffer b[6] = { g->b_sx.buf, g->b_bypass.buf, g->b_lres.buf, g->am->f_buf.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_post_sx, 6, b); }
    { VkBuffer b[6] = { g->b_x.buf, g->b_bypass.buf, g->b_lres.buf, g->am->f_buf.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_post_x, 6, b); }

    g->cap_T0 = cap;
    g->cap_Tpad = Tpad_c;
    g->cap_B = cap_b;
    return 0;
}

static int ensure_rope(pk_vk_gigaam *g, uint32_t T_pad_stride) {
    if (T_pad_stride <= g->rope_T) return 0;
    const pk_gigaamw *w = g->am->m->ga;
    const uint32_t hd = w->q_dim / 2u;
    const size_t n = (size_t)T_pad_stride * hd;
    float *cr = malloc(n * sizeof(float));
    float *sr = malloc(n * sizeof(float));
    if (!cr || !sr) { free(cr); free(sr); return -1; }
    for (uint32_t t = 0; t < T_pad_stride; t++) {
        for (uint32_t d = 0; d < hd; d++)
            pk_sincosf((float)t * w->rope[d], &sr[(size_t)t * hd + d], &cr[(size_t)t * hd + d]);
    }
    int rc = pk_vk_buf_upload(g->c, &g->b_cosr, cr, (VkDeviceSize)n * sizeof(float), 0)
          || pk_vk_buf_upload(g->c, &g->b_sinr, sr, (VkDeviceSize)n * sizeof(float), 0);
    free(cr);
    free(sr);
    if (rc != 0) return -1;
    g->rope_T = T_pad_stride;
    return 0;
}

/* ----------------------------------------------------- command recording --- */

static void cmd_gemm(pk_vk_ctx *c, VkCommandBuffer cmd, const pk_vk_pipe *gp,
                     VkDescriptorSet ds, const vk_mat *w, uint32_t T,
                     uint32_t bias_off, uint32_t flags) {
    pk_vk_pc_gemm pc = { w->R, w->K, T, w->R, w->w_off, w->ws_off, bias_off, flags };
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
    pk_vk_pc_ln pc = { T, D, w_off, 0u, 4u | mode, eps };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, T, 1u, 1u);
}

static void cmd_fe_conv(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                        uint32_t Ti, uint32_t Fi, uint32_t To, uint32_t Fo,
                        uint32_t Cin, uint32_t Cout, uint32_t w_off, uint32_t b_off, uint32_t mode) {
    const pk_vk_pipe *p = &c->pipes.gigaam_fe_conv;
    pk_vk_pc_ga_fe pc = { Ti, Fi, To, Fo, Cin, Cout, w_off, b_off, mode };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, (Cout + 63u) / 64u, Fo, (To + 3u) / 4u);
}

static void cmd_post(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                     uint32_t T, uint32_t D, uint32_t norm_off, uint32_t film_off,
                     float p0, float p1, uint32_t mode, uint32_t q_out,
                     const uint32_t lens[4], uint32_t gx, uint32_t gy) {
    const pk_vk_pipe *p = &c->pipes.gigaam_post;
    pk_vk_pc_ga_post pc = { T, D, norm_off, film_off, p0, p1, mode, q_out,
                            lens[0], lens[1], lens[2], lens[3] };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, gx, gy, 1u);
}

/* ----------------------------------------------------------- public API --- */

static int mat_is_q8(const pk_mat *mat) {
    return !mat->f && !mat->lo.q && mat->q.q && mat->q.s
        && mat->rows >= 16u && (mat->rows & 15u) == 0u
        && mat->cols >= 32u && (mat->cols & 31u) == 0u;
}

static int model_supported(const pk_model *m) {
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

static uint64_t estimate_weight_elems(const pk_model *m) {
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

pk_vk_gigaam *pk_vk_gigaam_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!model_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "model geometry not supported on GPU");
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
            snprintf(info_out->reason, sizeof info_out->reason, "unified GPU not in verified ASR table");
        }
        return NULL;
    }

    int tier = c->tier;
    uint64_t we = estimate_weight_elems(m);
    uint64_t headroom = 256ull * 1024ull * 1024ull;
    uint64_t avail = pk_vk_avail_bytes(c);
    uint64_t cap_vram = (avail / 100ull) * 85ull;
    uint64_t need = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? we + headroom : we * 2ull + headroom;
    if (need > cap_vram) {
        if (!c->pinned_tier && tier != PK_VK_TIER_2_Q8_DOT4X8 && c->has_dot4x8
            && we + headroom <= cap_vram) {
            tier = PK_VK_TIER_2_Q8_DOT4X8;
            snprintf(gi.tier, sizeof gi.tier, "%s", c->exact_t2 ? "tier2-q8 (dot4x8, exact)" : "tier2-q8 (dot4x8)");
            gi.exact = c->exact_t2;
        } else {
            if (info_out) {
                *info_out = gi;
                info_out->status = PK_GPU_REJECTED;
                snprintf(info_out->reason, sizeof info_out->reason, "insufficient GPU memory");
            }
            return NULL;
        }
    }

    if (pk_vk_ensure_model_pipes(c, PK_VK_PIPES_GIGAAM, tier) != 0) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "GPU pipeline compile failed");
        }
        return NULL;
    }

    vk_ga_model *am = get_ga_model(c, m, tier);
    if (!am && !c->pinned_tier && tier != PK_VK_TIER_2_Q8_DOT4X8 && c->has_dot4x8) {
        tier = PK_VK_TIER_2_Q8_DOT4X8;
        snprintf(gi.tier, sizeof gi.tier, "%s", c->exact_t2 ? "tier2-q8 (dot4x8, exact)" : "tier2-q8 (dot4x8)");
        gi.exact = c->exact_t2;
        if (pk_vk_ensure_model_pipes(c, PK_VK_PIPES_GIGAAM, tier) == 0)
            am = get_ga_model(c, m, tier);
    }
    if (!am) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason, "GPU weight upload failed");
        }
        return NULL;
    }

    pk_vk_gigaam *g = calloc(1, sizeof *g);
    if (!g) { put_ga_model(am); return NULL; }
    g->c = c;
    g->am = am;
    g->info = gi;

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = c->qfam;

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1536 };
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 256;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;

    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;

    if (c->vkCreateCommandPool(c->dev, &cpci, NULL, &g->cp) != VK_SUCCESS
        || c->vkCreateDescriptorPool(c->dev, &dpci, NULL, &g->dp) != VK_SUCCESS
        || c->vkCreateFence(c->dev, &fci, NULL, &g->fen) != VK_SUCCESS) {
        pk_vk_gigaam_free(g);
        return NULL;
    }
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = g->cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (c->vkAllocateCommandBuffers(c->dev, &cbai, &g->cmd) != VK_SUCCESS) {
        pk_vk_gigaam_free(g);
        return NULL;
    }

    if (info_out) *info_out = g->info;
    return g;
}

void pk_vk_gigaam_free(pk_vk_gigaam *g) {
    if (!g) return;
    pk_vk_ctx *c = g->c;
    if (c && c->dev) {
        free_ws(g);
        if (!c->lost) {
            if (g->fen) c->vkDestroyFence(c->dev, g->fen, NULL);
            if (g->dp)  c->vkDestroyDescriptorPool(c->dev, g->dp, NULL);
            if (g->cp)  c->vkDestroyCommandPool(c->dev, g->cp, NULL);
        }
    }
    put_ga_model(g->am);
    free(g);
}

int pk_vk_gigaam_info(const pk_vk_gigaam *g, pk_gpu_info *out) {
    return g && pk_vk_context_info(g->c, &g->info, out);
}

int pk_vk_gigaam_encode_batch(pk_vk_gigaam *g, uint32_t B, const float *const *feats,
                              const uint32_t *T0s, uint32_t lang_slot,
                              float *const *x_outs, uint32_t *T2_outs) {
    if (!g || !feats || !T0s || !x_outs || B == 0 || B > PK_GPU_GIGAAM_MAX_BATCH)
        return -1;
    if (g->c->lost)
        return -1;

    pk_vk_ctx         *c    = g->c;
    const vk_ga_model *am   = g->am;
    const pk_model    *m    = am->m;
    const pk_gigaamw  *w    = m->ga;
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
    if (ensure_rope(g, T_pad_stride) != 0) return -1;

    const int         tier    = am->tier;
    const pk_vk_pipe *gp      = gemm_pipe_for(c, tier);
    const uint32_t    q_mode  = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 0u : 1u; /* quant_cast: 0=Q8, 1=FP16 */
    const uint32_t    f_qmode = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1u : 2u; /* fused ln/conv/post: 1=Q8, 2=FP16 */

    const uint32_t F0 = m->n_mels;
    const uint32_t F2 = (F0 - 3u) / 2u + 1u, F3 = (F2 - 3u) / 2u + 1u;
    const uint32_t C1 = w->fe_c1, C2 = w->fe_c2, C3 = w->fe_c3, D = m->d_model;
    const uint32_t dk = w->q_dim, FH = w->fusion_hidden;
    const float    eps = w->rms_eps, scale = 1.0f / sqrtf((float)dk);
    const uint32_t Ttot = B * T_pad_stride;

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

    /* 1. Frontend per chunk -> packed into b_x[b * T_pad_stride ..] */
    for (uint32_t b = 0; b < B; b++) {
        const uint32_t t0 = T0s[b], t1 = (t0 + 1u) / 2u, t2 = T2_lens[b], p2 = t2 * F3;
        if (b > 0)
            pk_vk_barrier_compute_to_xfer(c, cmd);
        VkBufferCopy in_reg = { b * slot_in_bytes, 0, (VkDeviceSize)t0 * F0 * sizeof(float) };
        c->vkCmdCopyBuffer(cmd, g->b_in.buf, g->b_feat.buf, 1, &in_reg);
        pk_vk_barrier_xfer_to_compute(c, cmd);

        cmd_fe_conv(c, cmd, g->ds_fe_c1, t0, F0, t0, F0, 1u, C1, am->fe_c1_w, am->fe_c1_b, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_fe_conv(c, cmd, g->ds_fe_c2, t0, F0, t1, F2, C1, C2, am->fe_c2_w, am->fe_c2_b, 1u);
        pk_vk_barrier_compute(c, cmd);
        cmd_fe_conv(c, cmd, g->ds_fe_c3, t1, F2, t2, F3, C2, C3, am->fe_c3_w, am->fe_c3_b, 1u);
        pk_vk_barrier_compute(c, cmd);
        cmd_fe_conv(c, cmd, g->ds_fe_dw, t2, F3, t2, F3, C3, C3, am->fe_dw_w, am->fe_dw_b, 2u);
        pk_vk_barrier_compute(c, cmd);

        cmd_qcast(c, cmd, g->ds_qcast_f1, p2, C3, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm[am->fe_pw1.buf_idx][GA_OUT_F4], &am->fe_pw1, p2, am->fe_pw1_b, 1u);
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_f4, p2, 3u * C3, q_mode, 5u /* SwishL */);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm[am->fe_pw2.buf_idx][GA_OUT_F3], &am->fe_pw2, p2, am->fe_pw2_b, 1u | 2u);
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_f3, t2, F3 * C3, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);

        if (B == 1u) {
            cmd_gemm(c, cmd, gp, g->ds_gemm[am->fe_out.buf_idx][GA_OUT_X], &am->fe_out, t2, am->fe_out_b, 1u);
        } else {
            cmd_gemm(c, cmd, gp, g->ds_gemm[am->fe_out.buf_idx][GA_OUT_AO], &am->fe_out, t2, am->fe_out_b, 1u);
            pk_vk_barrier_compute_to_xfer(c, cmd);
            VkBufferCopy x_reg = { 0, (VkDeviceSize)b * T_pad_stride * D * sizeof(float),
                                   (VkDeviceSize)t2 * D * sizeof(float) };
            c->vkCmdCopyBuffer(cmd, g->b_ao.buf, g->b_x.buf, 1, &x_reg);
            pk_vk_barrier_xfer_to_compute(c, cmd);
        }
    }
    pk_vk_barrier_compute(c, cmd);
    /* Zero trailing padding frames [T2_lens[b]..T_pad_stride) in b_x */
    cmd_post(c, cmd, g->ds_post_x, T_pad_stride, D, 0u, 0xffffffffu, 0.0f, 0.0f,
             3u, 0u, T2_lens, T_pad_stride, B);
    pk_vk_barrier_compute(c, cmd);

    /* 2. Zapformer stacks, split into ~PK_VK_PART_S submissions between layers */
    double   spent = 0.0, longest = 0.0;
    uint32_t parts = 1, done_layers = 0;
    uint64_t part_frames = 0;

    for (uint32_t s = 0; s < w->n_stacks; s++) {
        const pk_ga_stack *st = &w->stacks[s];
        const vk_ga_stack *vs = &am->stacks[s];
        const uint32_t ds = st->ds, Ds = st->dim, Fs = st->ff_dim, H = st->heads;
        const uint32_t in_d = ds * D;
        const uint32_t Ts_stride = T_pad_stride / ds;
        const uint32_t Ts_tot = B * Ts_stride;
        uint32_t lens_s[4] = {0, 0, 0, 0};
        for (uint32_t b = 0; b < B; b++)
            lens_s[b] = (T2_lens[b] + ds - 1u) / ds;

        if (ds > 1u) {
            cmd_post(c, cmd, g->ds_post_x, T_pad_stride, D, 0u, 0xffffffffu, 0.0f, 0.0f,
                     3u, 0u, T2_lens, T_pad_stride, B);
            pk_vk_barrier_compute(c, cmd);
        }

        cmd_qcast(c, cmd, g->ds_qcast_x, Ts_tot, in_d, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm[vs->proj.buf_idx][GA_OUT_SX], &vs->proj, Ts_tot, 0u, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_post(c, cmd, g->ds_post_sx, Ts_tot, Ds, 0u, 0xffffffffu,
                 st->res_scale[0], st->in_scale[0], 0u, st->layers > 0u ? f_qmode : 0u,
                 lens_s, Ts_tot, 1u);
        pk_vk_barrier_compute(c, cmd);

        for (uint32_t l = 0; l < st->layers; l++) {
            const uint32_t gi = st->layer0 + l;
            const vk_ga_layer *L = &am->layers[gi];

            /* 1. FF1 */
            cmd_gemm(c, cmd, gp, g->ds_gemm[L->ff1_up.buf_idx][GA_OUT_U], &L->ff1_up, Ts_tot, L->ff1_up_b, 1u);
            pk_vk_barrier_compute(c, cmd);
            cmd_qcast(c, cmd, g->ds_qcast_u, Ts_tot, Fs, q_mode, 4u /* SwishR */);
            pk_vk_barrier_compute(c, cmd);
            cmd_gemm(c, cmd, gp, g->ds_gemm[L->ff1_dn.buf_idx][GA_OUT_SX], &L->ff1_dn, Ts_tot, L->ff1_dn_b, 1u | 2u);
            pk_vk_barrier_compute(c, cmd);

            /* 2. Self-Attention */
            cmd_rms(c, cmd, g->ds_ln_lres, Ts_tot, Ds, L->att_n, f_qmode, eps);
            pk_vk_barrier_compute(c, cmd);
            cmd_gemm(c, cmd, gp, g->ds_gemm[L->att_qk.buf_idx][GA_OUT_QK], &L->att_qk, Ts_tot, L->att_qk_b, 1u);
            pk_vk_barrier_compute(c, cmd);
            cmd_qcast(c, cmd, g->ds_qcast_sx, Ts_tot, Ds, q_mode, 0u);
            pk_vk_barrier_compute(c, cmd);
            cmd_gemm(c, cmd, gp, g->ds_gemm[L->att_vg.buf_idx][GA_OUT_U], &L->att_vg, Ts_tot, L->att_vg_b, 1u);
            pk_vk_barrier_compute(c, cmd);

            {
                const pk_vk_pipe *qp = &c->pipes.gigaam_qkv_rope;
                pk_vk_pc_ga_qkv pc = { Ts_stride, Ds, H, dk, lens_s[0], lens_s[1], lens_s[2], lens_s[3] };
                c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, qp->pipe);
                c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, qp->pl, 0, 1, &g->ds_qkv_rope, 0, NULL);
                c->vkCmdPushConstants(cmd, qp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                c->vkCmdDispatch(cmd, H, (Ts_stride + 3u) / 4u, B);
            }
            pk_vk_barrier_compute(c, cmd);
            {
                const pk_vk_pipe *ap = &c->pipes.gigaam_attn;
                pk_vk_pc_ga_attn pc = { Ts_stride, Ds, H, dk, scale, lens_s[0], lens_s[1], lens_s[2], lens_s[3] };
                c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ap->pipe);
                c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ap->pl, 0, 1, &g->ds_attn, 0, NULL);
                c->vkCmdPushConstants(cmd, ap->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                c->vkCmdDispatch(cmd, H, (Ts_stride + 31u) / 32u, B);
            }
            pk_vk_barrier_compute(c, cmd);
            cmd_qcast(c, cmd, g->ds_qcast_ao, Ts_tot, Ds, q_mode, 0u);
            pk_vk_barrier_compute(c, cmd);
            cmd_gemm(c, cmd, gp, g->ds_gemm[L->att_o.buf_idx][GA_OUT_SX], &L->att_o, Ts_tot, L->att_o_b, 1u | 2u);
            pk_vk_barrier_compute(c, cmd);

            /* 3. Conv module */
            cmd_qcast(c, cmd, g->ds_qcast_sx, Ts_tot, Ds, q_mode, 0u);
            pk_vk_barrier_compute(c, cmd);
            cmd_gemm(c, cmd, gp, g->ds_gemm[L->conv_in.buf_idx][GA_OUT_U], &L->conv_in, Ts_tot, L->conv_in_b, 1u);
            pk_vk_barrier_compute(c, cmd);
            {
                const pk_vk_pipe *cp = &c->pipes.gigaam_conv;
                pk_vk_pc_ga_conv pc = { Ts_stride, Ds, st->kernel,
                                        L->conv_dw, L->conv_dw_b, L->conv_wm, f_qmode,
                                        lens_s[0], lens_s[1], lens_s[2], lens_s[3] };
                c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp->pipe);
                c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cp->pl, 0, 1, &g->ds_conv, 0, NULL);
                c->vkCmdPushConstants(cmd, cp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                c->vkCmdDispatch(cmd, Ds / 32u, B, 1u);
            }
            pk_vk_barrier_compute(c, cmd);
            cmd_gemm(c, cmd, gp, g->ds_gemm[L->conv_out.buf_idx][GA_OUT_SX], &L->conv_out, Ts_tot, L->conv_out_b, 1u | 2u);
            pk_vk_barrier_compute(c, cmd);

            /* 4. FF2 */
            cmd_qcast(c, cmd, g->ds_qcast_sx, Ts_tot, Ds, q_mode, 0u);
            pk_vk_barrier_compute(c, cmd);
            cmd_gemm(c, cmd, gp, g->ds_gemm[L->ff2_up.buf_idx][GA_OUT_U], &L->ff2_up, Ts_tot, L->ff2_up_b, 1u);
            pk_vk_barrier_compute(c, cmd);
            cmd_qcast(c, cmd, g->ds_qcast_u, Ts_tot, Fs, q_mode, 4u /* SwishR */);
            pk_vk_barrier_compute(c, cmd);
            cmd_gemm(c, cmd, gp, g->ds_gemm[L->ff2_dn.buf_idx][GA_OUT_SX], &L->ff2_dn, Ts_tot, L->ff2_dn_b, 1u | 2u);
            pk_vk_barrier_compute(c, cmd);

            /* 5. Post-norm + 0.25 residual + optional FiLM + bypass accumulate + lres save */
            {
                uint32_t film_off = (L->film_gb_off != 0xffffffffu)
                    ? (L->film_gb_off + lang_slot * 2u * Ds)
                    : 0xffffffffu;
                uint32_t q_next = (l + 1u < st->layers) ? f_qmode : 0u;
                cmd_post(c, cmd, g->ds_post_sx, Ts_tot, Ds, L->norm, film_off,
                         eps, st->res_scale[l + 1u], 1u, q_next, lens_s, Ts_tot, 1u);
            }
            pk_vk_barrier_compute(c, cmd);

            done_layers++;
            part_frames += Ts_tot;
            if (done_layers < am->n_layers) {
                int split = (g->layer_s <= 0.0) || ((double)part_frames * g->layer_s >= PK_VK_PART_S);
                if (split) {
                    if (run_part(g, cmd, part_frames, &spent, &longest) != 0)
                        return -1;
                    part_frames = 0;
                    parts++;
                    c->vkResetCommandBuffer(cmd, 0);
                    c->vkBeginCommandBuffer(cmd, &bi);
                }
            }
        }

        /* Stack output projection: b_x += b_bypass @ proj_t^T */
        cmd_qcast(c, cmd, g->ds_qcast_bypass, Ts_tot, Ds, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm[vs->proj_t.buf_idx][GA_OUT_X], &vs->proj_t, Ts_tot, 0u, 2u);
        pk_vk_barrier_compute(c, cmd);
    }

    /* 3. Output scalar RmsNorm + optional language late fusion MLP */
    {
        const float out_scale = w->out_norm[0];
        const float out_eps2  = w->out_norm[1] * w->out_norm[1];
        cmd_post(c, cmd, g->ds_post_x, Ttot, D, 0u, 0xffffffffu, out_scale, out_eps2,
                 2u, FH > 0u ? f_qmode : 0u, T2_lens, Ttot, 1u);
        if (FH > 0u) {
            uint32_t b0_off = am->fusion_b0_off + (w->n_langs > 0u ? lang_slot * FH : 0u);
            pk_vk_barrier_compute(c, cmd);
            cmd_gemm(c, cmd, gp, g->ds_gemm[am->fusion_w0_x.buf_idx][GA_OUT_U], &am->fusion_w0_x, Ttot, b0_off, 1u | 4u);
            pk_vk_barrier_compute(c, cmd);
            cmd_qcast(c, cmd, g->ds_qcast_u, Ttot, FH, q_mode, 0u);
            pk_vk_barrier_compute(c, cmd);
            cmd_gemm(c, cmd, gp, g->ds_gemm[am->fusion_w1.buf_idx][GA_OUT_X], &am->fusion_w1, Ttot, am->fusion_b1_off, 1u | 2u);
        }
    }

    const VkDeviceSize total_out_bytes = (VkDeviceSize)Ttot * D * sizeof(float);
    if (!g->b_x.mapped) {
        pk_vk_barrier_compute_to_xfer(c, cmd);
        VkBufferCopy reg = { 0, 0, total_out_bytes };
        c->vkCmdCopyBuffer(cmd, g->b_x.buf, g->b_out.buf, 1, &reg);
        pk_vk_barrier_xfer_to_host(c, cmd);
    } else {
        pk_vk_barrier_compute_to_host(c, cmd);
    }
    if (run_part(g, cmd, part_frames, &spent, &longest) != 0)
        return -1;
    if (pk_env_on("PIQUITO_GPU_PROFILE")) {
        fprintf(stderr, "vk gigaam batch B=%u T2_max=%u lang=%u (tier %d): %.2f ms (%.2f ms/chunk) in %u submission%s, longest %.2f ms\n",
                B, T2_max, lang_slot, tier, spent * 1000.0, spent * 1000.0 / (double)B,
                parts, parts == 1u ? "" : "s", longest * 1000.0);
    }

    pk_vk_buf *rd = g->b_x.mapped ? &g->b_x : &g->b_out;
    if (!rd->coherent && c->vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, rd->mem, 0, VK_WHOLE_SIZE };
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    }
    const float *src_x = (const float *)rd->mapped;
    for (uint32_t b = 0; b < B; b++) {
        memcpy(x_outs[b], src_x + (size_t)b * T_pad_stride * D, (size_t)T2_lens[b] * D * sizeof(float));
        if (T2_outs) T2_outs[b] = T2_lens[b];
    }
    return 0;
}

uint32_t pk_vk_gigaam_encode(pk_vk_gigaam *g, const float *feat, uint32_t T0,
                             uint32_t lang_slot, float *x_out) {
    uint32_t T2 = 0;
    if (pk_vk_gigaam_encode_batch(g, 1u, &feat, &T0, lang_slot, &x_out, &T2) != 0)
        return 0;
    return T2;
}
