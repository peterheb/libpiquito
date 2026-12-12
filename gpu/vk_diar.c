/* Nemotron-3 Diarization (Streaming Sortformer) encoder on Vulkan:
 * Runs embed LayerNorm, all 31 RoPE Transformer layers (pre-LN, Q/K/V GEMMs,
 * fused FP32 RoPE FlashAttention, O GEMM + residual, FF pre-LN, up GEMM +
 * GELU, down GEMM + residual), final LayerNorm, projection, 3-frame taps,
 * upsampler + ReLU, head hidden + ReLU, head output, and sigmoid + strip in
 * a single vkQueueSubmit + vkWaitForFences per streaming step.
 *
 * Weights and RoPE cos/sin tables are cached read-only per (pk_model*, tier)
 * and released when pk_model_free() calls pk_vk_diar_release().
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
static INIT_ONCE        g_diar_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_diar_cs;
static BOOL CALLBACK    diar_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_diar_cs);
    return TRUE;
}
static void cache_lock(void) { InitOnceExecuteOnce(&g_diar_once, diar_cs_init, NULL, NULL); EnterCriticalSection(&g_diar_cs); }
static void cache_unlock(void) { LeaveCriticalSection(&g_diar_cs); }
#else
#include <pthread.h>
static pthread_mutex_t g_diar_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void) { pthread_mutex_lock(&g_diar_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_diar_mu); }
#endif

#define PK_VK_MAX_WBUFS 16

typedef struct {
    uint32_t buf_idx;
    uint32_t w_off;  /* element offset: int32 (T2), float16_t (T1), f16vec2 (T3) */
    uint32_t ws_off; /* float offset into f_buf for row scales */
    uint32_t R, K;
} vk_mat;

typedef struct {
    uint32_t att_nw, att_nb, o_b;
    uint32_t ff_nw, ff_nb, up_b, down_b;
    vk_mat   q, k, v, o, up, down;
} vk_tlayer;

typedef struct vk_diar_model {
    const pk_model       *m;
    pk_vk_ctx            *c;
    int                   tier;
    int                   refs;
    int                   released;
    struct vk_diar_model *next;

    pk_vk_buf w_bufs[PK_VK_MAX_WBUFS];
    uint32_t  n_wbufs;
    pk_vk_buf f_buf;
    pk_vk_buf b_cosr;
    pk_vk_buf b_sinr;
    uint32_t  tmax;

    uint32_t embed_nw, embed_nb, final_nw, final_nb;
    uint32_t proj_b, up_b, head_hidden_b, head_out_b;
    vk_mat   proj, up, head_hidden, head_out;
    vk_tlayer *layers;
    uint32_t n_layers;
} vk_diar_model;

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

static void free_diar_model(vk_diar_model *dm) {
    if (!dm) return;
    pk_vk_ctx *c = dm->c;
    if (c && c->dev) {
        for (uint32_t i = 0; i < dm->n_wbufs; i++)
            pk_vk_buf_free(c, &dm->w_bufs[i]);
        pk_vk_buf_free(c, &dm->f_buf);
        pk_vk_buf_free(c, &dm->b_cosr);
        pk_vk_buf_free(c, &dm->b_sinr);
    }
    free(dm->layers);
    free(dm);
}

static vk_diar_model *upload_diar_model(pk_vk_ctx *c, const pk_model *m, int tier) {
    const pk_diarw *w = &m->dw;
    const uint32_t L = m->n_layers, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = D / H, h2 = dk / 2u;
    const uint32_t P = w->proj_dim, U = w->upsample, S16 = (w->n_spk + 15u) & ~15u;
    const uint32_t emax = w->chunk_left + w->chunk_len + w->chunk_right;
    const uint32_t tmax = w->cache_len + w->fifo_len + emax;
    const uint32_t n_mats = L * 6u + 4u;

    vk_diar_model *dm = calloc(1, sizeof *dm);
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
    ok &= fvec_push(&fv, w->embed_nw,      D,     &dm->embed_nw) == 0;
    ok &= fvec_push(&fv, w->embed_nb,      D,     &dm->embed_nb) == 0;
    ok &= fvec_push(&fv, w->final_nw,      D,     &dm->final_nw) == 0;
    ok &= fvec_push(&fv, w->final_nb,      D,     &dm->final_nb) == 0;
    ok &= fvec_push(&fv, w->proj_b,        P,     &dm->proj_b) == 0;
    ok &= fvec_push(&fv, w->up_b,          U * P, &dm->up_b) == 0;
    ok &= fvec_push(&fv, w->head_hidden_b, P,     &dm->head_hidden_b) == 0;
    ok &= fvec_push(&fv, w->head_out_b,    S16,   &dm->head_out_b) == 0;

    uint32_t mi = 0;
#define ADD_MAT(SRC, DST) do { \
        plan[mi].src = &(SRC); \
        plan[mi].dst = &(DST); \
        (DST).R = (SRC).rows; \
        (DST).K = (SRC).cols; \
        ok &= fvec_push(&fv, (SRC).s, (SRC).rows, &(DST).ws_off) == 0; \
        mi++; \
    } while (0)

    for (uint32_t l = 0; l < L && ok; l++) {
        const pk_tlayer *sl = &w->layers[l];
        vk_tlayer       *dl = &dm->layers[l];
        ok &= fvec_push(&fv, sl->att_nw, D, &dl->att_nw) == 0;
        ok &= fvec_push(&fv, sl->att_nb, D, &dl->att_nb) == 0;
        ok &= fvec_push(&fv, sl->o_b,    D, &dl->o_b) == 0;
        ok &= fvec_push(&fv, sl->ff_nw,  D, &dl->ff_nw) == 0;
        ok &= fvec_push(&fv, sl->ff_nb,  D, &dl->ff_nb) == 0;
        ok &= fvec_push(&fv, sl->up_b,   F, &dl->up_b) == 0;
        ok &= fvec_push(&fv, sl->down_b, D, &dl->down_b) == 0;

        ADD_MAT(sl->q,    dl->q);
        ADD_MAT(sl->k,    dl->k);
        ADD_MAT(sl->v,    dl->v);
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

    /* Pack weight matrices into <= min(max_ssbo_range, 128 MiB) buffers */
    uint64_t chunk_cap = 128ull * 1024ull * 1024ull;
    if (c->max_ssbo_range > 0 && (uint64_t)c->max_ssbo_range < chunk_cap)
        chunk_cap = (uint64_t)c->max_ssbo_range;
    chunk_cap &= ~255ull;

    const uint64_t bpe = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1ull : 2ull;
    const uint64_t off_div = (tier == PK_VK_TIER_1_W8A16) ? 2ull : 4ull;

    uint64_t chunk_sz[PK_VK_MAX_WBUFS] = {0};
    uint32_t chunk_lo[PK_VK_MAX_WBUFS] = {0};
    uint32_t chunk_hi[PK_VK_MAX_WBUFS] = {0};
    uint32_t cur = 0;
    chunk_lo[0] = 0;
    for (uint32_t i = 0; i < n_mats; i++) {
        uint64_t sz = (uint64_t)plan[i].src->rows * plan[i].src->cols * bpe;
        sz = (sz + 255ull) & ~255ull;
        if (chunk_sz[cur] > 0 && chunk_sz[cur] + sz > chunk_cap) {
            chunk_hi[cur] = i;
            cur++;
            if (cur >= PK_VK_MAX_WBUFS) { ok = 0; break; }
            chunk_lo[cur] = i;
        }
        plan[i].buf_idx = cur;
        plan[i].byte_off = chunk_sz[cur];
        plan[i].dst->buf_idx = cur;
        plan[i].dst->w_off = (uint32_t)(chunk_sz[cur] / off_div);
        chunk_sz[cur] += sz;
    }
    if (ok) {
        chunk_hi[cur] = n_mats;
        dm->n_wbufs = cur + 1u;
    }

    /* Upload float parameter buffer */
    if (ok) {
        VkDeviceSize fsz = (VkDeviceSize)fv.len * sizeof(float);
        if (pk_vk_buf_alloc(c, &dm->f_buf, fsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0
            || pk_vk_buf_upload(c, &dm->f_buf, fv.data, fsz, 0) != 0)
            ok = 0;
    }
    free(fv.data);

    /* Upload RoPE cos/sin tables [tmax][dk/2] (same pk_sincosf bits as CPU) */
    if (ok) {
        const size_t n_rope = (size_t)tmax * h2;
        float *cosr = malloc(n_rope * sizeof(float));
        float *sinr = malloc(n_rope * sizeof(float));
        if (!cosr || !sinr) {
            ok = 0;
        } else {
            for (uint32_t t = 0; t < tmax; t++)
                for (uint32_t i = 0; i < h2; i++)
                    pk_sincosf((float)t * w->rope_freq[i], &sinr[(size_t)t * h2 + i], &cosr[(size_t)t * h2 + i]);
            VkDeviceSize rsz = (VkDeviceSize)n_rope * sizeof(float);
            if (pk_vk_buf_alloc(c, &dm->b_cosr, rsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0
                || pk_vk_buf_alloc(c, &dm->b_sinr, rsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0
                || pk_vk_buf_upload(c, &dm->b_cosr, cosr, rsz, 0) != 0
                || pk_vk_buf_upload(c, &dm->b_sinr, sinr, rsz, 0) != 0)
                ok = 0;
        }
        free(cosr);
        free(sinr);
    }

    /* Upload weight chunks */
    pk_pool *pool = (ok && n_mats > 16) ? pk_pool_new(pk_os_cores()) : NULL;
    for (uint32_t bi = 0; bi < dm->n_wbufs && ok; bi++) {
        VkDeviceSize bsz = (VkDeviceSize)chunk_sz[bi];
        if (pk_vk_buf_alloc(c, &dm->w_bufs[bi], bsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) {
            ok = 0;
            break;
        }
        uint32_t cnt = chunk_hi[bi] - chunk_lo[bi];
        if (dm->w_bufs[bi].mapped) {
            unpack_job uj = { (unsigned char *)dm->w_bufs[bi].mapped, plan + chunk_lo[bi], cnt, tier };
            if (pool) pk_pool_run(pool, unpack_item, &uj, (int)cnt);
            else for (uint32_t k = 0; k < cnt; k++) unpack_item(&uj, (int)k, 0);
            if (!dm->w_bufs[bi].coherent && c->vkFlushMappedMemoryRanges) {
                VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, dm->w_bufs[bi].mem, 0, VK_WHOLE_SIZE };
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
            pk_lock_take(c->q_lock);
            c->vkResetCommandBuffer(c->xfer_cmd, 0);
            VkCommandBufferBeginInfo cbi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                             VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
            c->vkBeginCommandBuffer(c->xfer_cmd, &cbi);
            VkBufferCopy reg = { 0, 0, bsz };
            c->vkCmdCopyBuffer(c->xfer_cmd, stg.buf, dm->w_bufs[bi].buf, 1, &reg);
            c->vkEndCommandBuffer(c->xfer_cmd);
            c->vkResetFences(c->dev, 1, &c->xfer_fen);
            VkSubmitInfo si = {0};
            si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            si.commandBufferCount = 1;
            si.pCommandBuffers = &c->xfer_cmd;
            VkResult vr = c->vkQueueSubmit(c->queue, 1, &si, c->xfer_fen);
            if (vr == VK_SUCCESS)
                vr = c->vkWaitForFences(c->dev, 1, &c->xfer_fen, VK_TRUE, UINT64_MAX);
            pk_lock_give(c->q_lock);
            pk_vk_buf_free(c, &stg);
            if (vr != VK_SUCCESS) ok = 0;
        }
    }
    pk_pool_free(pool);
    free(plan);

    if (!ok) {
        free_diar_model(dm);
        return NULL;
    }
    return dm;
}

static vk_diar_model *g_diar_cache = NULL;

static vk_diar_model *get_diar_model(pk_vk_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (vk_diar_model *p = g_diar_cache; p; p = p->next) {
        if (p->m == m && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            return p;
        }
    }
    cache_unlock();

    vk_diar_model *dm = upload_diar_model(c, m, tier);
    if (!dm) return NULL;

    cache_lock();
    for (vk_diar_model *p = g_diar_cache; p; p = p->next) {
        if (p->m == m && p->tier == tier && !p->released) {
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

static void put_diar_model(vk_diar_model *dm) {
    if (!dm) return;
    int do_free = 0;
    cache_lock();
    if (--dm->refs == 0 && dm->released)
        do_free = 1;
    cache_unlock();
    if (do_free) free_diar_model(dm);
}

void pk_vk_diar_release(const pk_model *m) {
    vk_diar_model *to_free = NULL;
    cache_lock();
    vk_diar_model **pp = &g_diar_cache;
    while (*pp) {
        vk_diar_model *p = *pp;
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
        vk_diar_model *n = to_free->next;
        free_diar_model(to_free);
        to_free = n;
    }
}

/* ---------------------------------------------- per-diarizer workspace --- */

enum {
    DOUT_X = 0,
    DOUT_Q = 1,
    DOUT_K = 2,
    DOUT_V = 3,
    DOUT_O = 4,
    DOUT_U = 5,
    DOUT_N = 6
};

struct pk_vk_diar {
    pk_vk_ctx     *c;
    vk_diar_model *dm;
    pk_gpu_info    info;

    VkCommandPool    cp;
    VkCommandBuffer  cmd;
    VkFence          fen;
    VkDescriptorPool dp;

    uint32_t cap_T;

    pk_vk_buf b_in;    /* host-visible input staging [T][D] */
    pk_vk_buf b_out;   /* host-visible output staging [U*T][S] */
    pk_vk_buf b_x;     /* device-local stream [T][D] */
    pk_vk_buf b_q;     /* device-local in_dev / Q / pj [T][max(D, P)] */
    pk_vk_buf b_k;     /* device-local K / logit [max(T*D, U*T*S16)] */
    pk_vk_buf b_v;     /* device-local V / prob [max(T*D, U*T*S)] */
    pk_vk_buf b_o;     /* device-local attn out / head_hidden [max(T*D, U*T*P)] */
    pk_vk_buf b_u;     /* device-local ff_up / taps / ups [max(T*F, T*3*P, U*T*P)] */
    pk_vk_buf b_act_u, b_act_d;

    VkDescriptorSet ds_gemm[PK_VK_MAX_WBUFS][DOUT_N];
    VkDescriptorSet ds_ln_embed; /* b_q -> b_x (mode 0) */
    VkDescriptorSet ds_ln_x;     /* b_x -> act (mode 1/2) */
    VkDescriptorSet ds_qcast_o;  /* b_o -> act */
    VkDescriptorSet ds_qcast_u;  /* b_u -> act */
    VkDescriptorSet ds_rope;     /* b_q, b_k, b_v, b_cosr, b_sinr -> b_o */
    VkDescriptorSet ds_taps;     /* b_q -> b_u (diar_ops mode 0) */
    VkDescriptorSet ds_sig;      /* b_k -> b_v (diar_ops mode 1) */
};

static void free_ws(pk_vk_diar *g) {
    pk_vk_ctx *c = g->c;
    pk_vk_buf_free(c, &g->b_in);
    pk_vk_buf_free(c, &g->b_out);
    pk_vk_buf_free(c, &g->b_x);
    pk_vk_buf_free(c, &g->b_q);
    pk_vk_buf_free(c, &g->b_k);
    pk_vk_buf_free(c, &g->b_v);
    pk_vk_buf_free(c, &g->b_o);
    pk_vk_buf_free(c, &g->b_u);
    pk_vk_buf_free(c, &g->b_act_u);
    pk_vk_buf_free(c, &g->b_act_d);
    g->cap_T = 0;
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

static size_t maxz(size_t a, size_t b) { return a > b ? a : b; }

static int ensure_ws(pk_vk_diar *g, uint32_t T) {
    if (T <= g->cap_T) return 0;
    pk_vk_ctx *c = g->c;
    const vk_diar_model *dm = g->dm;
    const pk_model *m = dm->m;
    const pk_diarw *w = &m->dw;
    const int tier = dm->tier;

    /* Allocate directly for tmax so workspace never reallocates mid-stream */
    uint32_t cap = dm->tmax > T ? dm->tmax : T;
    free_ws(g);

    const uint32_t D = m->d_model, F = m->ff_dim, P = w->proj_dim, U = w->upsample;
    const uint32_t S = w->n_spk, S16 = (S + 15u) & ~15u;

    const size_t q_f = maxz((size_t)cap * D, (size_t)cap * P);
    const size_t k_f = maxz((size_t)cap * D, (size_t)U * cap * S16);
    const size_t v_f = maxz((size_t)cap * D, (size_t)U * cap * S);
    const size_t o_f = maxz((size_t)cap * D, (size_t)U * cap * P);
    const size_t u_f = maxz(maxz((size_t)cap * F, (size_t)cap * 3u * P), (size_t)U * cap * P);
    const size_t act_elems = maxz((size_t)cap * D, u_f);
    const size_t act_bpe = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1u : 2u;
    const VkFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    int ok = 1;
    ok &= pk_vk_buf_alloc(c, &g->b_in,    (VkDeviceSize)cap * D * 4u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_out,   (VkDeviceSize)U * cap * S * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_x,     (VkDeviceSize)cap * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_q,     (VkDeviceSize)q_f * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_k,     (VkDeviceSize)k_f * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_v,     (VkDeviceSize)v_f * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_o,     (VkDeviceSize)o_f * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_u,     (VkDeviceSize)u_f * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_act_u, (VkDeviceSize)act_elems * act_bpe, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_act_d, (VkDeviceSize)((act_elems / 32u) + 16u) * 4u, ssbo, 0) == 0;
    if (!ok) {
        free_ws(g);
        return -1;
    }

    c->vkResetDescriptorPool(c->dev, g->dp, 0);
    const pk_vk_pipe *gp = gemm_pipe_for(c, tier);
    VkBuffer out_bufs[DOUT_N] = { g->b_x.buf, g->b_q.buf, g->b_k.buf, g->b_v.buf, g->b_o.buf, g->b_u.buf };

    for (uint32_t bi = 0; bi < dm->n_wbufs; bi++) {
        for (int oi = 0; oi < DOUT_N; oi++) {
            g->ds_gemm[bi][oi] = alloc_ds(c, g->dp, gp->dsl);
            if (!g->ds_gemm[bi][oi]) { free_ws(g); return -1; }
            if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
                VkBuffer b[5] = { dm->w_bufs[bi].buf, dm->f_buf.buf, g->b_act_u.buf, g->b_act_d.buf, out_bufs[oi] };
                pk_vk_write_ds(c, g->ds_gemm[bi][oi], 5, b);
            } else {
                VkBuffer b[4] = { dm->w_bufs[bi].buf, dm->f_buf.buf, g->b_act_u.buf, out_bufs[oi] };
                pk_vk_write_ds(c, g->ds_gemm[bi][oi], 4, b);
            }
        }
    }

    g->ds_ln_embed = alloc_ds(c, g->dp, c->pipes.layernorm.dsl);
    g->ds_ln_x     = alloc_ds(c, g->dp, c->pipes.layernorm.dsl);
    g->ds_qcast_o  = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_u  = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_rope     = alloc_ds(c, g->dp, c->pipes.rope_attn.dsl);
    g->ds_taps     = alloc_ds(c, g->dp, c->pipes.diar_ops.dsl);
    g->ds_sig      = alloc_ds(c, g->dp, c->pipes.diar_ops.dsl);
    if (!g->ds_ln_embed || !g->ds_ln_x || !g->ds_qcast_o || !g->ds_qcast_u
        || !g->ds_rope || !g->ds_taps || !g->ds_sig) {
        free_ws(g);
        return -1;
    }

    { VkBuffer b[5] = { g->b_q.buf, dm->f_buf.buf, g->b_x.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_ln_embed, 5, b); }
    { VkBuffer b[5] = { g->b_x.buf, dm->f_buf.buf, g->b_x.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_ln_x, 5, b); }
    { VkBuffer b[3] = { g->b_o.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_qcast_o, 3, b); }
    { VkBuffer b[3] = { g->b_u.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_qcast_u, 3, b); }
    { VkBuffer b[6] = { g->b_q.buf, g->b_k.buf, g->b_v.buf, dm->b_cosr.buf, dm->b_sinr.buf, g->b_o.buf };
      pk_vk_write_ds(c, g->ds_rope, 6, b); }
    { VkBuffer b[2] = { g->b_q.buf, g->b_u.buf };
      pk_vk_write_ds(c, g->ds_taps, 2, b); }
    { VkBuffer b[2] = { g->b_k.buf, g->b_v.buf };
      pk_vk_write_ds(c, g->ds_sig, 2, b); }

    g->cap_T = cap;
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

static void cmd_ln(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                   uint32_t T, uint32_t D, uint32_t w_off, uint32_t b_off,
                   uint32_t mode, float eps) {
    const pk_vk_pipe *p = &c->pipes.layernorm;
    pk_vk_pc_ln pc = { T, D, w_off, b_off, mode, eps };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, T, 1u, 1u);
}

static void cmd_diarop(pk_vk_ctx *c, VkCommandBuffer cmd, VkDescriptorSet ds,
                       uint32_t N, uint32_t C, uint32_t C_pad, uint32_t mode, uint32_t n_elem) {
    const pk_vk_pipe *p = &c->pipes.diar_ops;
    pk_vk_pc_diarop pc = { N, C, C_pad, mode };
    c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    c->vkCmdDispatch(cmd, (n_elem + 255u) / 256u, 1u, 1u);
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

static uint64_t estimate_weight_elems(const pk_model *m) {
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

pk_vk_diar *pk_vk_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!diar_model_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason,
                     "diarizer geometry not supported on GPU");
        }
        return NULL;
    }
    /* In AUTO mode, skip synthetic tiny test models (CPU finishes in <0.1 ms). */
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
    pk_vk_ctx *c = pk_vk_acquire(mode, &gi);
    if (!c) {
        if (info_out) *info_out = gi;
        return NULL;
    }

    int tier = c->tier;
    uint64_t we = estimate_weight_elems(m);
    uint64_t headroom = 128ull * 1024ull * 1024ull;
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
                snprintf(info_out->reason, sizeof info_out->reason,
                         "insufficient GPU memory");
            }
            return NULL;
        }
    }

    if (pk_vk_ensure_model_pipes(c, PK_VK_PIPES_DIAR, tier) != 0) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason,
                     "GPU pipeline compile failed");
        }
        return NULL;
    }

    vk_diar_model *dm = get_diar_model(c, m, tier);
    if (!dm && !c->pinned_tier && tier != PK_VK_TIER_2_Q8_DOT4X8 && c->has_dot4x8) {
        tier = PK_VK_TIER_2_Q8_DOT4X8;
        snprintf(gi.tier, sizeof gi.tier, "%s", c->exact_t2 ? "tier2-q8 (dot4x8, exact)" : "tier2-q8 (dot4x8)");
        gi.exact = c->exact_t2;
        if (pk_vk_ensure_model_pipes(c, PK_VK_PIPES_DIAR, tier) == 0)
            dm = get_diar_model(c, m, tier);
    }
    if (!dm) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason,
                     "GPU weight upload failed");
        }
        return NULL;
    }

    pk_vk_diar *g = calloc(1, sizeof *g);
    if (!g) { put_diar_model(dm); return NULL; }
    g->c = c;
    g->dm = dm;
    g->info = gi;

    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = c->qfam;

    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024 };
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
        pk_vk_diar_free(g);
        return NULL;
    }
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = g->cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (c->vkAllocateCommandBuffers(c->dev, &cbai, &g->cmd) != VK_SUCCESS) {
        pk_vk_diar_free(g);
        return NULL;
    }

    if (info_out) *info_out = g->info;
    return g;
}

void pk_vk_diar_free(pk_vk_diar *g) {
    if (!g) return;
    pk_vk_ctx *c = g->c;
    if (c && c->dev) {
        free_ws(g);
        if (g->fen) c->vkDestroyFence(c->dev, g->fen, NULL);
        if (g->dp)  c->vkDestroyDescriptorPool(c->dev, g->dp, NULL);
        if (g->cp)  c->vkDestroyCommandPool(c->dev, g->cp, NULL);
    }
    put_diar_model(g->dm);
    free(g);
}

int pk_vk_diar_info(const pk_vk_diar *g, pk_gpu_info *out) {
    if (!g) return 0;
    if (out) *out = g->info;
    return 1;
}

int pk_vk_diar_step(pk_vk_diar *g, const float *in, uint32_t T, float *prob_out) {
    if (!g || !in || !prob_out || T == 0 || T > g->dm->tmax)
        return -1;
    if (ensure_ws(g, T) != 0)
        return -1;

    pk_vk_ctx           *c    = g->c;
    const vk_diar_model *dm   = g->dm;
    const pk_model      *m    = dm->m;
    const pk_diarw      *w    = &m->dw;
    const int            tier = dm->tier;
    const pk_vk_pipe    *gp   = gemm_pipe_for(c, tier);
    const uint32_t q_mode  = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 0u : 1u;
    const uint32_t ln_mode = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1u : 2u;

    const uint32_t D = m->d_model, F = m->ff_dim, H = m->n_heads, dk = D / H;
    const uint32_t P = w->proj_dim, U = w->upsample, S = w->n_spk, S16 = (S + 15u) & ~15u;
    const float    eps = m->ln_eps, scale = 1.0f / sqrtf((float)dk);
    const VkDeviceSize in_bytes  = (VkDeviceSize)T * D * sizeof(float);
    const VkDeviceSize out_bytes = (VkDeviceSize)U * T * S * sizeof(float);

    if (g->b_q.mapped) {
        memcpy(g->b_q.mapped, in, (size_t)in_bytes);
        if (!g->b_q.coherent && c->vkFlushMappedMemoryRanges) {
            VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_q.mem, 0, VK_WHOLE_SIZE };
            c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
        }
    } else {
        memcpy(g->b_in.mapped, in, (size_t)in_bytes);
        if (!g->b_in.coherent && c->vkFlushMappedMemoryRanges) {
            VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, g->b_in.mem, 0, VK_WHOLE_SIZE };
            c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
        }
    }

    VkCommandBuffer cmd = g->cmd;
    c->vkResetCommandBuffer(cmd, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
    c->vkBeginCommandBuffer(cmd, &bi);

    if (!g->b_q.mapped) {
        VkBufferCopy reg = { 0, 0, in_bytes };
        c->vkCmdCopyBuffer(cmd, g->b_in.buf, g->b_q.buf, 1, &reg);
        pk_vk_barrier_xfer_to_compute(c, cmd);
    }

    /* 1. Embed LayerNorm: b_q [T][D] -> b_x [T][D] (FP32) */
    cmd_ln(c, cmd, g->ds_ln_embed, T, D, dm->embed_nw, dm->embed_nb, 0u, eps);
    pk_vk_barrier_compute(c, cmd);

    /* 2. All 31 RoPE Transformer layers */
    for (uint32_t l = 0; l < dm->n_layers; l++) {
        const vk_tlayer *L = &dm->layers[l];

        /* Pre-LN + Q/K/V */
        cmd_ln(c, cmd, g->ds_ln_x, T, D, L->att_nw, L->att_nb, ln_mode, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm[L->q.buf_idx][DOUT_Q], &L->q, T, 0u, 0u);
        cmd_gemm(c, cmd, gp, g->ds_gemm[L->k.buf_idx][DOUT_K], &L->k, T, 0u, 0u);
        cmd_gemm(c, cmd, gp, g->ds_gemm[L->v.buf_idx][DOUT_V], &L->v, T, 0u, 0u);
        pk_vk_barrier_compute(c, cmd);

        /* Fused FP32 RoPE FlashAttention */
        {
            const pk_vk_pipe *ap = &c->pipes.rope_attn;
            pk_vk_pc_ropeattn pc = { T, D, H, dk, scale };
            c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ap->pipe);
            c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ap->pl, 0, 1, &g->ds_rope, 0, NULL);
            c->vkCmdPushConstants(cmd, ap->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
            c->vkCmdDispatch(cmd, H, (T + 31u) / 32u, 1u);
        }
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_o, T, D, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm[L->o.buf_idx][DOUT_X], &L->o, T, L->o_b, 1u | 2u);
        pk_vk_barrier_compute(c, cmd);

        /* Feed-forward: pre-LN -> up (+bias +GELU) -> down (+bias +residual) */
        cmd_ln(c, cmd, g->ds_ln_x, T, D, L->ff_nw, L->ff_nb, ln_mode, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm[L->up.buf_idx][DOUT_U], &L->up, T, L->up_b, 1u | 16u);
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_u, T, F, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm[L->down.buf_idx][DOUT_X], &L->down, T, L->down_b, 1u | 2u);
        pk_vk_barrier_compute(c, cmd);
    }

    /* 3. Final LayerNorm -> proj -> 3-frame taps -> upsampler -> head -> sigmoid */
    cmd_ln(c, cmd, g->ds_ln_x, T, D, dm->final_nw, dm->final_nb, ln_mode, eps);
    pk_vk_barrier_compute(c, cmd);
    cmd_gemm(c, cmd, gp, g->ds_gemm[dm->proj.buf_idx][DOUT_Q], &dm->proj, T, dm->proj_b, 1u);
    pk_vk_barrier_compute(c, cmd);

    cmd_diarop(c, cmd, g->ds_taps, T, P, 0u, 0u, T * 3u * P);
    pk_vk_barrier_compute(c, cmd);
    cmd_qcast(c, cmd, g->ds_qcast_u, T, 3u * P, q_mode, 0u);
    pk_vk_barrier_compute(c, cmd);

    cmd_gemm(c, cmd, gp, g->ds_gemm[dm->up.buf_idx][DOUT_U], &dm->up, T, dm->up_b, 1u | 4u);
    pk_vk_barrier_compute(c, cmd);
    cmd_qcast(c, cmd, g->ds_qcast_u, U * T, P, q_mode, 0u);
    pk_vk_barrier_compute(c, cmd);

    cmd_gemm(c, cmd, gp, g->ds_gemm[dm->head_hidden.buf_idx][DOUT_O], &dm->head_hidden, U * T, dm->head_hidden_b, 1u | 4u);
    pk_vk_barrier_compute(c, cmd);
    cmd_qcast(c, cmd, g->ds_qcast_o, U * T, P, q_mode, 0u);
    pk_vk_barrier_compute(c, cmd);

    cmd_gemm(c, cmd, gp, g->ds_gemm[dm->head_out.buf_idx][DOUT_K], &dm->head_out, U * T, dm->head_out_b, 1u);
    pk_vk_barrier_compute(c, cmd);
    cmd_diarop(c, cmd, g->ds_sig, U * T, S, S16, 1u, U * T * S);

    if (!g->b_v.mapped) {
        pk_vk_barrier_compute_to_xfer(c, cmd);
        VkBufferCopy reg = { 0, 0, out_bytes };
        c->vkCmdCopyBuffer(cmd, g->b_v.buf, g->b_out.buf, 1, &reg);
        pk_vk_barrier_xfer_to_host(c, cmd);
    } else {
        pk_vk_barrier_compute_to_host(c, cmd);
    }
    /* a step is a window of the recording, far under what a driver stops
     * (gpu/vk_parakeet.c, PK_VK_PART_S): one submission, and its proof */
    if (pk_vk_cmd_done(c, cmd) != 0)
        return -1;
    c->vkEndCommandBuffer(cmd);

    double t0 = pk_os_now();
    if (pk_vk_submit_done(c, cmd, g->fen) != 0)
        return -1;
    if (pk_env_on("PKTITO_GPU_PROFILE")) {
        fprintf(stderr, "vk diar T=%u (tier %d): %.2f ms\n", T, tier, (pk_os_now() - t0) * 1000.0);
    }

    pk_vk_buf *rd = g->b_v.mapped ? &g->b_v : &g->b_out;
    if (!rd->coherent && c->vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, rd->mem, 0, VK_WHOLE_SIZE };
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    }
    memcpy(prob_out, rd->mapped, (size_t)out_bytes);
    return 0;
}
