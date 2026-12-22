/* Parakeet TDT 0.6B Conformer encoder on Vulkan:
 * Runs 2D subsampling (conv0 -> dw1 -> pw1 -> dw2 -> pw2 -> sub_out),
 * sinusoidal relative position table, and all Conformer layers (FF1,
 * Transformer-XL relative FlashAttention, fused GLU+DWConv+BN+SiLU, FF2,
 * out LayerNorm) in one vkQueueSubmit + vkWaitForFences per batch of chunks,
 * or several where one would run long (PK_VK_PART_S).
 *
 * Weights are cached read-only per (pk_model*, tier) and released when
 * pk_model_free() calls pk_vk_parakeet_release().
 */
#include "env.h"
#include "model.h"
#include "os.h"
#include "pkf.h"
#include "pool.h"
#include "vk_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static INIT_ONCE        g_asr_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_asr_cs;
static BOOL CALLBACK    asr_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_asr_cs);
    return TRUE;
}
static void cache_lock(void) { InitOnceExecuteOnce(&g_asr_once, asr_cs_init, NULL, NULL); EnterCriticalSection(&g_asr_cs); }
static void cache_unlock(void) { LeaveCriticalSection(&g_asr_cs); }
#else
#include <pthread.h>
static pthread_mutex_t g_asr_mu = PTHREAD_MUTEX_INITIALIZER;
static void cache_lock(void) { pthread_mutex_lock(&g_asr_mu); }
static void cache_unlock(void) { pthread_mutex_unlock(&g_asr_mu); }
#endif

#define PK_VK_MAX_WBUFS 16

typedef struct {
    uint32_t buf_idx;
    uint32_t w_off;  /* element offset: int32 (T2), float16_t (T1), f16vec2 (T3) */
    uint32_t ws_off; /* float offset into f_buf for row scales */
    uint32_t R, K;
} vk_mat;

typedef struct {
    uint32_t ff1_nw, ff1_nb, att_nw, att_nb, bias_u, bias_v;
    uint32_t conv_nw, conv_nb, dw, dw_b;
    uint32_t ff2_nw, ff2_nb, out_nw, out_nb;
    vk_mat   ff1_up, ff1_down;
    vk_mat   q, k, v, pos, o;
    vk_mat   pw1, pw2;
    vk_mat   ff2_up, ff2_down;
} vk_layer;

typedef struct vk_asr_model {
    const pk_model      *m;
    pk_vk_ctx           *c;
    int                  tier;
    int                  refs;
    int                  released;
    struct vk_asr_model *next;

    pk_vk_buf w_bufs[PK_VK_MAX_WBUFS];
    uint32_t  n_wbufs;
    pk_vk_buf f_buf;

    uint32_t conv0_w, conv0_b, dw1_w, dw1_b, pw1_b, dw2_w, dw2_b, pw2_b, out_b, pos_freq;
    vk_mat   sub_pw1, sub_pw2, sub_out;
    vk_layer *layers;
    uint32_t n_layers;
} vk_asr_model;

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
    unsigned char *base;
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
    unpack_one(mp->src, j->base + mp->byte_off, j->tier);
}

static void free_asr_model(vk_asr_model *am) {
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

static vk_asr_model *upload_asr_model(pk_vk_ctx *c, const pk_model *m, int tier) {
    const uint32_t L = m->n_layers, C = m->sub_channels, D = m->d_model, K_dw = m->conv_kernel;
    const uint32_t n_mats = 3u + L * 11u;
    vk_asr_model *am = calloc(1, sizeof *am);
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
    ok &= fvec_push(&fv, m->conv0_w, C * 9u, &am->conv0_w) == 0;
    ok &= fvec_push(&fv, m->conv0_b, C,      &am->conv0_b) == 0;
    ok &= fvec_push(&fv, m->dw1_w,   C * 9u, &am->dw1_w) == 0;
    ok &= fvec_push(&fv, m->dw1_b,   C,      &am->dw1_b) == 0;
    ok &= fvec_push(&fv, m->pw1_b,   C,      &am->pw1_b) == 0;
    ok &= fvec_push(&fv, m->dw2_w,   C * 9u, &am->dw2_w) == 0;
    ok &= fvec_push(&fv, m->dw2_b,   C,      &am->dw2_b) == 0;
    ok &= fvec_push(&fv, m->pw2_b,   C,      &am->pw2_b) == 0;
    ok &= fvec_push(&fv, m->out_b,   D,      &am->out_b) == 0;
    ok &= fvec_push(&fv, m->pos_freq, D / 2u, &am->pos_freq) == 0;

    uint32_t mi = 0;
#define ADD_MAT(SRC, DST) do { \
        plan[mi].src = &(SRC); \
        plan[mi].dst = &(DST); \
        (DST).R = (SRC).rows; \
        (DST).K = (SRC).cols; \
        ok &= fvec_push(&fv, (SRC).s, (SRC).rows, &(DST).ws_off) == 0; \
        mi++; \
    } while (0)

    ADD_MAT(m->sub_pw1, am->sub_pw1);
    ADD_MAT(m->sub_pw2, am->sub_pw2);
    ADD_MAT(m->sub_out, am->sub_out);

    for (uint32_t l = 0; l < L && ok; l++) {
        const pk_layer *sl = &m->layers[l];
        vk_layer       *dl = &am->layers[l];
        ok &= fvec_push(&fv, sl->ff1_nw,  D,        &dl->ff1_nw) == 0;
        ok &= fvec_push(&fv, sl->ff1_nb,  D,        &dl->ff1_nb) == 0;
        ok &= fvec_push(&fv, sl->att_nw,  D,        &dl->att_nw) == 0;
        ok &= fvec_push(&fv, sl->att_nb,  D,        &dl->att_nb) == 0;
        ok &= fvec_push(&fv, sl->bias_u,  D,        &dl->bias_u) == 0;
        ok &= fvec_push(&fv, sl->bias_v,  D,        &dl->bias_v) == 0;
        ok &= fvec_push(&fv, sl->conv_nw, D,        &dl->conv_nw) == 0;
        ok &= fvec_push(&fv, sl->conv_nb, D,        &dl->conv_nb) == 0;
        ok &= fvec_push(&fv, sl->dw,      D * K_dw, &dl->dw) == 0;
        ok &= fvec_push(&fv, sl->dw_b,    D,        &dl->dw_b) == 0;
        ok &= fvec_push(&fv, sl->ff2_nw,  D,        &dl->ff2_nw) == 0;
        ok &= fvec_push(&fv, sl->ff2_nb,  D,        &dl->ff2_nb) == 0;
        ok &= fvec_push(&fv, sl->out_nw,  D,        &dl->out_nw) == 0;
        ok &= fvec_push(&fv, sl->out_nb,  D,        &dl->out_nb) == 0;

        ADD_MAT(sl->ff1_up,   dl->ff1_up);
        ADD_MAT(sl->ff1_down, dl->ff1_down);
        ADD_MAT(sl->q,        dl->q);
        ADD_MAT(sl->k,        dl->k);
        ADD_MAT(sl->v,        dl->v);
        ADD_MAT(sl->pos,      dl->pos);
        ADD_MAT(sl->o,        dl->o);
        ADD_MAT(sl->pw1,      dl->pw1);
        ADD_MAT(sl->pw2,      dl->pw2);
        ADD_MAT(sl->ff2_up,   dl->ff2_up);
        ADD_MAT(sl->ff2_down, dl->ff2_down);
    }
#undef ADD_MAT

    if (!ok) { free(fv.data); free(plan); free_asr_model(am); return NULL; }

    /* Pack matrices into <= min(max_ssbo_range, 128 MiB) weight chunks to reduce
     * contiguous allocation pressure on fragmented unified memory. */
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
        am->n_wbufs = cur + 1u;
    }

    /* Allocate & upload float parameter buffer */
    if (ok) {
        VkDeviceSize fsz = (VkDeviceSize)fv.len * sizeof(float);
        if (pk_vk_buf_alloc(c, &am->f_buf, fsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0
            || pk_vk_buf_upload(c, &am->f_buf, fv.data, fsz, 0) != 0)
            ok = 0;
    }
    free(fv.data);

    /* Allocate & upload each weight chunk (parallel FP16 unpack across CPU cores) */
    pk_pool *pool = (ok && n_mats > 16) ? pk_pool_new(pk_os_cores()) : NULL;
    for (uint32_t bi = 0; bi < am->n_wbufs && ok; bi++) {
        VkDeviceSize bsz = (VkDeviceSize)chunk_sz[bi];
        if (pk_vk_buf_alloc(c, &am->w_bufs[bi], bsz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0) != 0) {
            ok = 0;
            break;
        }
        uint32_t cnt = chunk_hi[bi] - chunk_lo[bi];
        if (am->w_bufs[bi].mapped) {
            /* Unified memory: unpack directly into mapped device-local buffer */
            unpack_job uj = { (unsigned char *)am->w_bufs[bi].mapped, plan + chunk_lo[bi], cnt, tier };
            if (pool) pk_pool_run(pool, unpack_item, &uj, (int)cnt);
            else for (uint32_t k = 0; k < cnt; k++) unpack_item(&uj, (int)k, 0);
            if (!am->w_bufs[bi].coherent && c->vkFlushMappedMemoryRanges) {
                VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, am->w_bufs[bi].mem, 0, VK_WHOLE_SIZE };
                c->vkFlushMappedMemoryRanges(c->dev, 1, &r);
            }
        } else {
            /* Discrete VRAM: unpack into host staging buffer, then single DMA copy */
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
            /* Copy staging -> device-local */
            if (pk_vk_copy_weights(c, stg.buf, am->w_bufs[bi].buf, bsz) != 0)
                ok = 0;
            pk_vk_buf_free(c, &stg);
        }
    }
    pk_pool_free(pool);
    free(plan);

    if (!ok) {
        free_asr_model(am);
        return NULL;
    }
    return am;
}

static vk_asr_model *g_asr_cache = NULL;

static vk_asr_model *get_asr_model(pk_vk_ctx *c, const pk_model *m, int tier) {
    cache_lock();
    for (vk_asr_model *p = g_asr_cache; p; p = p->next) {
        if (p->m == m && p->c == c && p->tier == tier && !p->released) {
            p->refs++;
            cache_unlock();
            return p;
        }
    }
    cache_unlock();

    vk_asr_model *am = upload_asr_model(c, m, tier);
    if (!am) return NULL;

    cache_lock();
    for (vk_asr_model *p = g_asr_cache; p; p = p->next) {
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

static void put_asr_model(vk_asr_model *am) {
    if (!am) return;
    int do_free = 0;
    cache_lock();
    if (--am->refs == 0 && am->released)
        do_free = 1;
    cache_unlock();
    if (do_free) free_asr_model(am);
}

void pk_vk_parakeet_release(const pk_model *m) {
    vk_asr_model *to_free = NULL;
    cache_lock();
    vk_asr_model **pp = &g_asr_cache;
    while (*pp) {
        vk_asr_model *p = *pp;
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
        vk_asr_model *n = to_free->next;
        free_asr_model(to_free);
        to_free = n;
    }
}

/* ------------------------------------------- per-transcriber workspace --- */

enum {
    OUT_S1 = 0,
    OUT_X  = 1,
    OUT_Q  = 2,
    OUT_K  = 3,
    OUT_V  = 4,
    OUT_O  = 5,
    OUT_N  = 6
};

struct pk_vk_asr {
    pk_vk_ctx    *c;
    vk_asr_model *am;
    pk_gpu_info   info;

    VkCommandPool    cp;
    VkCommandBuffer  cmd;
    VkFence          fen;
    VkDescriptorPool dp;

    uint32_t cap_T0;
    uint32_t cap_B;

    /* Workspace buffers (resized lazily to max T0 and max B <= 4 seen) */
    pk_vk_buf b_in;    /* host-visible input staging [B][T0][F0] */
    pk_vk_buf b_feat;  /* device-local single-chunk [T0][F0] (used by conv0) */
    pk_vk_buf b_out;   /* host-visible output staging [B*T3][D] */
    pk_vk_buf b_s1;    /* device-local conv0/pw1/pw2/ff_up/pw1_conv scratch */
    pk_vk_buf b_s2;    /* device-local dw1/dw2 scratch */
    pk_vk_buf b_x;     /* device-local encoder stream [B*T3][D] */
    pk_vk_buf b_q, b_k, b_v, b_o;
    pk_vk_buf b_pe, b_p;
    pk_vk_buf b_act_u, b_act_d;
    pk_vk_buf b_ape_u, b_ape_d;

    /* Pre-bound descriptor sets (rebuilt only when workspace grows) */
    VkDescriptorSet ds_gemm_act[PK_VK_MAX_WBUFS][OUT_N];
    VkDescriptorSet ds_gemm_ape[PK_VK_MAX_WBUFS];
    VkDescriptorSet ds_ln_x;
    VkDescriptorSet ds_qcast_s2;
    VkDescriptorSet ds_qcast_s1;
    VkDescriptorSet ds_qcast_o;
    VkDescriptorSet ds_qcast_pe;
    VkDescriptorSet ds_conv_0;
    VkDescriptorSet ds_conv_1;
    VkDescriptorSet ds_gludw;
    VkDescriptorSet ds_pos;
    VkDescriptorSet ds_relattn;
    VkDescriptorSet ds_relattn_wmma;

    /* seconds one layer took a frame, in the last submission that held
     * layers; 0 before the first (part_layers) */
    double layer_s;
};

/* An encode goes to the GPU in submissions of about PK_VK_PART_S each, not
 * as one. A driver may stop a submission that runs too long: Windows resets
 * a GPU that has not answered in 2 s (its TdrDelay), and an Adreno X2-85's
 * driver stops one at 2.5 s and calls it done (pk_vk_submit_done). One
 * 30 s chunk there is 0.75 s of work that takes 1.8 to 2.6 s when the CPU
 * sleeps through the wait (gpu/CLIMB.md, 2026-12-03, "A submission cut
 * off"), and on an RTX Spark N1X three submissions of 0.4 s in 869 took 2.2
 * to 3.1 s where none of 0.1 s in 2,606 took 1 s, for the same time over a
 * three-hour book there and on a GB10 (gpu/CLIMB.md, 2026-12-12, "The
 * submission's size"): 0.1 s. A GPU that encodes a batch in less still
 * sends one submission, after the first encode's two, at under 1 ms an
 * encode for the proof and 2 ms for that first one (N1X, 2026-12-03). */
#define PK_VK_PART_S 0.1

/* How many of the `left` layers the next submission holds, over Ttot
 * frames: what PK_VK_PART_S has room for at the last measured pace, and one
 * where nothing is measured yet, so that the next is */
static uint32_t part_layers(const pk_vk_asr *g, uint32_t Ttot, uint32_t left) {
    if (g->layer_s <= 0.0)
        return 1;
    const double n = PK_VK_PART_S / (g->layer_s * (double)Ttot);
    return n < 1.0 ? 1u : n >= (double)left ? left : (uint32_t)n;
}

/* One submission of an encode: cmd ended with its proof (pk_vk_cmd_done),
 * run and waited for. The seconds it ran over `layers` layers of Ttot
 * frames are the pace the next is sized by; the first of an encode also
 * holds the subsampling and reads slow by that much, which errs short. */
static int run_part(pk_vk_asr *g, VkCommandBuffer cmd, uint32_t layers, uint32_t Ttot, double *spent,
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

static void free_ws(pk_vk_asr *g) {
    pk_vk_ctx *c = g->c;
    pk_vk_buf_free(c, &g->b_in);
    pk_vk_buf_free(c, &g->b_feat);
    pk_vk_buf_free(c, &g->b_out);
    pk_vk_buf_free(c, &g->b_s1);
    pk_vk_buf_free(c, &g->b_s2);
    pk_vk_buf_free(c, &g->b_x);
    pk_vk_buf_free(c, &g->b_q);
    pk_vk_buf_free(c, &g->b_k);
    pk_vk_buf_free(c, &g->b_v);
    pk_vk_buf_free(c, &g->b_o);
    pk_vk_buf_free(c, &g->b_pe);
    pk_vk_buf_free(c, &g->b_p);
    pk_vk_buf_free(c, &g->b_act_u);
    pk_vk_buf_free(c, &g->b_act_d);
    pk_vk_buf_free(c, &g->b_ape_u);
    pk_vk_buf_free(c, &g->b_ape_d);
    g->cap_T0 = 0;
    g->cap_B  = 0;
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

static int ensure_ws(pk_vk_asr *g, uint32_t T0, uint32_t B) {
    if (T0 <= g->cap_T0 && B <= g->cap_B) return 0;
    pk_vk_ctx *c = g->c;
    const pk_model *m = g->am->m;
    const int tier = g->am->tier;

    uint32_t cap = T0 < 512u ? 512u : T0;
    if (g->cap_T0 > 0 && cap < g->cap_T0) cap = g->cap_T0;
    uint32_t cap_b = B > g->cap_B ? B : g->cap_B;
    if (cap_b > PK_VK_ASR_MAX_BATCH) cap_b = PK_VK_ASR_MAX_BATCH;

    free_ws(g);

    const uint32_t T1 = (cap + 1u) / 2u, T2 = (T1 + 1u) / 2u, T3 = (T2 + 1u) / 2u;
    const uint32_t Ttot = cap_b * T3;
    const uint32_t Rpos = 2u * T3 - 1u;
    const uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    const uint32_t C = m->sub_channels, D = m->d_model, F = m->ff_dim;

    size_t s1_f = (size_t)T1 * F1 * C;
    if ((size_t)Ttot * F > s1_f)      s1_f = (size_t)Ttot * F;
    if ((size_t)Ttot * 2u * D > s1_f) s1_f = (size_t)Ttot * 2u * D;
    size_t s2_f = (size_t)T2 * F2 * C;
    size_t act_elems = (size_t)((T2 * F2 + 127u) & ~127u) * C;
    if ((size_t)((Ttot + 127u) & ~127u) * F > act_elems)   act_elems = (size_t)((Ttot + 127u) & ~127u) * F;
    if ((size_t)((T3 * F3 + 127u) & ~127u) * C > act_elems) act_elems = (size_t)((T3 * F3 + 127u) & ~127u) * C;
    if ((size_t)((T3 + 127u) & ~127u) * F3 * C > act_elems) act_elems = (size_t)((T3 + 127u) & ~127u) * F3 * C;
    if ((size_t)((Ttot + 127u) & ~127u) * D > act_elems)   act_elems = (size_t)((Ttot + 127u) & ~127u) * D;
    size_t ape_elems = (size_t)((Rpos + 127u) & ~127u) * D;

    const size_t act_bpe = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1u : 2u;
    const VkFlags ssbo = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;

    int ok = 1;
    ok &= pk_vk_buf_alloc(c, &g->b_in,   (VkDeviceSize)cap_b * cap * F0 * 4u, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 1) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_feat, (VkDeviceSize)cap * F0 * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_out,  (VkDeviceSize)Ttot * D * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 1) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_s1,   (VkDeviceSize)s1_f * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_s2,   (VkDeviceSize)(s2_f ? s2_f : 16u) * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_x,    (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_q,    (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_k,    (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_v,    (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_o,    (VkDeviceSize)Ttot * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_pe,   (VkDeviceSize)Rpos * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_p,    (VkDeviceSize)Rpos * D * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_act_u, (VkDeviceSize)act_elems * act_bpe, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_act_d, (VkDeviceSize)((act_elems / 32u) + 16u) * 4u, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_ape_u, (VkDeviceSize)ape_elems * act_bpe, ssbo, 0) == 0;
    ok &= pk_vk_buf_alloc(c, &g->b_ape_d, (VkDeviceSize)((ape_elems / 32u) + 16u) * 4u, ssbo, 0) == 0;

    if (!ok) {
        free_ws(g);
        return -1;
    }

    /* Rebuild pre-bound descriptor sets for the new buffers */
    c->vkResetDescriptorPool(c->dev, g->dp, 0);
    const pk_vk_pipe *gp = gemm_pipe_for(c, tier);
    VkBuffer out_bufs[OUT_N] = { g->b_s1.buf, g->b_x.buf, g->b_q.buf, g->b_k.buf, g->b_v.buf, g->b_o.buf };

    for (uint32_t bi = 0; bi < g->am->n_wbufs; bi++) {
        for (int oi = 0; oi < OUT_N; oi++) {
            g->ds_gemm_act[bi][oi] = alloc_ds(c, g->dp, gp->dsl);
            if (!g->ds_gemm_act[bi][oi]) { free_ws(g); return -1; }
            if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
                VkBuffer b[5] = { g->am->w_bufs[bi].buf, g->am->f_buf.buf, g->b_act_u.buf, g->b_act_d.buf, out_bufs[oi] };
                pk_vk_write_ds(c, g->ds_gemm_act[bi][oi], 5, b);
            } else {
                VkBuffer b[4] = { g->am->w_bufs[bi].buf, g->am->f_buf.buf, g->b_act_u.buf, out_bufs[oi] };
                pk_vk_write_ds(c, g->ds_gemm_act[bi][oi], 4, b);
            }
        }
        g->ds_gemm_ape[bi] = alloc_ds(c, g->dp, gp->dsl);
        if (!g->ds_gemm_ape[bi]) { free_ws(g); return -1; }
        if (tier == PK_VK_TIER_2_Q8_DOT4X8) {
            VkBuffer b[5] = { g->am->w_bufs[bi].buf, g->am->f_buf.buf, g->b_ape_u.buf, g->b_ape_d.buf, g->b_p.buf };
            pk_vk_write_ds(c, g->ds_gemm_ape[bi], 5, b);
        } else {
            VkBuffer b[4] = { g->am->w_bufs[bi].buf, g->am->f_buf.buf, g->b_ape_u.buf, g->b_p.buf };
            pk_vk_write_ds(c, g->ds_gemm_ape[bi], 4, b);
        }
    }

    g->ds_ln_x     = alloc_ds(c, g->dp, c->pipes.layernorm.dsl);
    g->ds_qcast_s2 = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_s1 = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_o  = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_qcast_pe = alloc_ds(c, g->dp, c->pipes.quant_cast.dsl);
    g->ds_conv_0   = alloc_ds(c, g->dp, c->pipes.conv3x3s2.dsl);
    g->ds_conv_1   = alloc_ds(c, g->dp, c->pipes.conv3x3s2.dsl);
    g->ds_gludw    = alloc_ds(c, g->dp, c->pipes.conv_glu_dw.dsl);
    g->ds_pos      = alloc_ds(c, g->dp, c->pipes.pos_emb.dsl);
    g->ds_relattn  = alloc_ds(c, g->dp, c->pipes.rel_attn.dsl);
    g->ds_relattn_wmma = ((m->n_heads ? D / m->n_heads : 0u) == 128u && c->pipes.rel_attn_wmma.pipe)
                       ? alloc_ds(c, g->dp, c->pipes.rel_attn_wmma.dsl) : 0;
    if (!g->ds_ln_x || !g->ds_qcast_s2 || !g->ds_qcast_s1 || !g->ds_qcast_o || !g->ds_qcast_pe
        || !g->ds_conv_0 || !g->ds_conv_1 || !g->ds_gludw || !g->ds_pos || !g->ds_relattn) {
        free_ws(g);
        return -1;
    }

    { VkBuffer b[5] = { g->b_x.buf, g->am->f_buf.buf, g->b_x.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_ln_x, 5, b); }
    { VkBuffer b[3] = { g->b_s2.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_qcast_s2, 3, b); }
    { VkBuffer b[3] = { g->b_s1.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_qcast_s1, 3, b); }
    { VkBuffer b[3] = { g->b_o.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_qcast_o, 3, b); }
    { VkBuffer b[3] = { g->b_pe.buf, g->b_ape_u.buf, g->b_ape_d.buf };
      pk_vk_write_ds(c, g->ds_qcast_pe, 3, b); }
    { VkBuffer b[3] = { g->b_feat.buf, g->am->f_buf.buf, g->b_s1.buf };
      pk_vk_write_ds(c, g->ds_conv_0, 3, b); }
    { VkBuffer b[3] = { g->b_s1.buf, g->am->f_buf.buf, g->b_s2.buf };
      pk_vk_write_ds(c, g->ds_conv_1, 3, b); }
    { VkBuffer b[5] = { g->b_s1.buf, g->am->f_buf.buf, g->b_o.buf, g->b_act_u.buf, g->b_act_d.buf };
      pk_vk_write_ds(c, g->ds_gludw, 5, b); }
    { VkBuffer b[2] = { g->am->f_buf.buf, g->b_pe.buf };
      pk_vk_write_ds(c, g->ds_pos, 2, b); }
    { VkBuffer b[6] = { g->b_q.buf, g->b_k.buf, g->b_v.buf, g->b_p.buf, g->am->f_buf.buf, g->b_o.buf };
      pk_vk_write_ds(c, g->ds_relattn, 6, b); }
    if (g->ds_relattn_wmma) {
        VkBuffer b[8] = { g->b_q.buf, g->b_k.buf, g->b_v.buf, g->b_p.buf,
                          g->am->f_buf.buf, g->b_o.buf, g->b_act_u.buf, g->b_act_d.buf };
        pk_vk_write_ds(c, g->ds_relattn_wmma, 8, b);
    }

    g->cap_T0 = cap;
    g->cap_B  = cap_b;
    return 0;
}

/* ----------------------------------------------------- command recording --- */

static void cmd_gemm(pk_vk_ctx *c, VkCommandBuffer cmd, const pk_vk_pipe *gp,
                     VkDescriptorSet ds, const vk_mat *w, uint32_t T,
                     uint32_t bias_off, uint32_t flags) {
    pk_vk_pc_gemm pc = { w->R, w->K, T, w->R, w->w_off, w->ws_off, bias_off,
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

/* ----------------------------------------------------------- public API --- */

static int model_supported(const pk_model *m) {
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

static uint64_t estimate_weight_elems(const pk_model *m) {
    uint64_t n = (uint64_t)m->sub_pw1.rows * m->sub_pw1.cols
               + (uint64_t)m->sub_pw2.rows * m->sub_pw2.cols
               + (uint64_t)m->sub_out.rows * m->sub_out.cols;
    for (uint32_t l = 0; l < m->n_layers; l++) {
        const pk_layer *L = &m->layers[l];
        n += (uint64_t)L->ff1_up.rows * L->ff1_up.cols + (uint64_t)L->ff1_down.rows * L->ff1_down.cols
           + (uint64_t)L->q.rows * L->q.cols + (uint64_t)L->k.rows * L->k.cols
           + (uint64_t)L->v.rows * L->v.cols + (uint64_t)L->pos.rows * L->pos.cols
           + (uint64_t)L->o.rows * L->o.cols
           + (uint64_t)L->pw1.rows * L->pw1.cols + (uint64_t)L->pw2.rows * L->pw2.cols
           + (uint64_t)L->ff2_up.rows * L->ff2_up.cols + (uint64_t)L->ff2_down.rows * L->ff2_down.cols;
    }
    return n;
}

pk_vk_asr *pk_vk_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (!model_supported(m)) {
        if (info_out) {
            memset(info_out, 0, sizeof *info_out);
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason,
                     "model geometry not supported on GPU");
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
    /* a machine whose GPUs the list alone rules out for Parakeet: no probe */
    if (mode == PK_GPU_MODE_AUTO && pk_vk_asr_never(&gi)) {
        if (info_out) *info_out = gi;
        return NULL;
    }
    pk_vk_ctx *c = pk_vk_acquire(mode, &gi);
    if (!c) {
        if (info_out) *info_out = gi;
        return NULL;
    }

    /* Per-model auto-adoption: unified iGPUs auto-adopt ASR when either
     * table-verified in k_unified_devs or passing the Vulkan 1.4+ / >=1 GB UMA
     * / speedup gates in gpu/vk_device.c; others stay on CPU for ASR while
     * still accelerating the smaller Nemotron diarizer when faster. */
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
    uint64_t headroom = 256ull * 1024ull * 1024ull;
    uint64_t avail = pk_vk_avail_bytes(c);
    uint64_t cap_vram = (avail / 100ull) * 85ull;
    uint64_t need = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? we + headroom : we * 2ull + headroom;
    /* If weights exceed available memory budget, step down to compact Tier 2
     * PK_Q8 (half memory) when allowed and it fits; otherwise fall back to CPU
     * instead of over-allocating GPU/unified RAM. */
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

    if (pk_vk_ensure_model_pipes(c, PK_VK_PIPES_ASR, tier) != 0) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason,
                     "GPU pipeline compile failed");
        }
        return NULL;
    }

    vk_asr_model *am = get_asr_model(c, m, tier);
    if (!am && !c->pinned_tier && tier != PK_VK_TIER_2_Q8_DOT4X8 && c->has_dot4x8) {
        /* OOM on FP16 upload — retry with compact Tier 2 PK_Q8 */
        tier = PK_VK_TIER_2_Q8_DOT4X8;
        snprintf(gi.tier, sizeof gi.tier, "%s", pk_vk_t2_label(c));
        gi.exact = c->exact_t2;
        if (pk_vk_ensure_model_pipes(c, PK_VK_PIPES_ASR, tier) == 0)
            am = get_asr_model(c, m, tier);
    }
    if (!am) {
        if (info_out) {
            *info_out = gi;
            info_out->status = PK_GPU_REJECTED;
            snprintf(info_out->reason, sizeof info_out->reason,
                     "GPU weight upload failed");
        }
        return NULL;
    }

    pk_vk_asr *g = calloc(1, sizeof *g);
    if (!g) { put_asr_model(am); return NULL; }
    g->c = c;
    g->am = am;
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
        pk_vk_asr_free(g);
        return NULL;
    }
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = g->cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (c->vkAllocateCommandBuffers(c->dev, &cbai, &g->cmd) != VK_SUCCESS) {
        pk_vk_asr_free(g);
        return NULL;
    }

    if (info_out) *info_out = g->info;
    return g;
}

void pk_vk_asr_free(pk_vk_asr *g) {
    if (!g) return;
    pk_vk_ctx *c = g->c;
    if (c && c->dev) {
        free_ws(g);
        if (!c->lost) {             /* a lost device's objects are left alone (vk_device.c) */
            if (g->fen) c->vkDestroyFence(c->dev, g->fen, NULL);
            if (g->dp)  c->vkDestroyDescriptorPool(c->dev, g->dp, NULL);
            if (g->cp)  c->vkDestroyCommandPool(c->dev, g->cp, NULL);
        }
    }
    put_asr_model(g->am);
    free(g);
}

int pk_vk_asr_info(const pk_vk_asr *g, pk_gpu_info *out) {
    return g && pk_vk_context_info(g->c, &g->info, out);
}

int pk_vk_asr_encode_batch(pk_vk_asr *g, uint32_t B, const float *const *feats,
                           const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs) {
    if (!g || !feats || !T0s || !x_outs || B == 0 || B > PK_VK_ASR_MAX_BATCH)
        return -1;
    if (g->c->lost)                 /* nothing of a lost device's is touched again (vk_device.c) */
        return -1;
    uint32_t T0_max = 0, T3_lens[4] = {0, 0, 0, 0}, T3_max = 0;
    for (uint32_t b = 0; b < B; b++) {
        if (!feats[b] || !x_outs[b] || T0s[b] == 0) return -1;
        if (T0s[b] > T0_max) T0_max = T0s[b];
        uint32_t t1 = (T0s[b] + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = (t2 + 1u) / 2u;
        T3_lens[b] = t3;
        if (t3 > T3_max) T3_max = t3;
    }
    if (ensure_ws(g, T0_max, B) != 0) return -1;

    pk_vk_ctx          *c    = g->c;
    const vk_asr_model *am   = g->am;
    const pk_model     *m    = am->m;
    const int           tier = am->tier;
    const pk_vk_pipe   *gp   = gemm_pipe_for(c, tier);
    const uint32_t q_mode  = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 0u : 1u;
    const uint32_t ln_mode = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1u : 2u;

    const uint32_t Ttot = B * T3_max;
    const uint32_t Rpos = 2u * T3_max - 1u;
    const uint32_t F0 = m->n_mels, F1 = F0 / 2u, F2 = F0 / 4u, F3 = F0 / 8u;
    const uint32_t C = m->sub_channels, D = m->d_model, F = m->ff_dim;
    const uint32_t H = m->n_heads, dk = D / H, K_dw = m->conv_kernel;
    const float    eps = m->ln_eps, scale = 1.0f / sqrtf((float)dk);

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

    /* 1. Subsampling per chunk -> packed into b_x[b * T3_max ..] */
    for (uint32_t b = 0; b < B; b++) {
        const uint32_t t0 = T0s[b], t1 = (t0 + 1u) / 2u, t2 = (t1 + 1u) / 2u, t3 = T3_lens[b];
        if (b > 0)
            pk_vk_barrier_compute_to_xfer(c, cmd);
        VkBufferCopy in_reg = { b * slot_in_bytes, 0, (VkDeviceSize)t0 * F0 * sizeof(float) };
        c->vkCmdCopyBuffer(cmd, g->b_in.buf, g->b_feat.buf, 1, &in_reg);
        pk_vk_barrier_xfer_to_compute(c, cmd);

        cmd_conv2d(c, cmd, g->ds_conv_0, t0, F0, C, am->conv0_w, am->conv0_b, 2u);
        pk_vk_barrier_compute(c, cmd);
        cmd_conv2d(c, cmd, g->ds_conv_1, t1, F1, C, am->dw1_w, am->dw1_b, 1u);
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_s2, t2 * F2, C, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[am->sub_pw1.buf_idx][OUT_S1], &am->sub_pw1, t2 * F2, am->pw1_b, 1u | 4u);
        pk_vk_barrier_compute(c, cmd);
        cmd_conv2d(c, cmd, g->ds_conv_1, t2, F2, C, am->dw2_w, am->dw2_b, 1u);
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_s2, t3 * F3, C, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[am->sub_pw2.buf_idx][OUT_S1], &am->sub_pw2, t3 * F3, am->pw2_b, 1u | 4u);
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_s1, t3, F3 * C, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);

        if (B == 1u) {
            cmd_gemm(c, cmd, gp, g->ds_gemm_act[am->sub_out.buf_idx][OUT_X], &am->sub_out, t3, am->out_b, 1u);
        } else {
            cmd_gemm(c, cmd, gp, g->ds_gemm_act[am->sub_out.buf_idx][OUT_O], &am->sub_out, t3, am->out_b, 1u);
            pk_vk_barrier_compute_to_xfer(c, cmd);
            VkDeviceSize dst_off = (VkDeviceSize)b * T3_max * D * sizeof(float);
            VkBufferCopy x_reg = { 0, dst_off, (VkDeviceSize)t3 * D * sizeof(float) };
            c->vkCmdCopyBuffer(cmd, g->b_o.buf, g->b_x.buf, 1, &x_reg);
            /* Fill any trailing pad frames in slot b with finite values from frame 0 */
            for (uint32_t pf = t3; pf < T3_max; pf++) {
                VkBufferCopy p_reg = { 0, dst_off + (VkDeviceSize)pf * D * sizeof(float), (VkDeviceSize)D * sizeof(float) };
                c->vkCmdCopyBuffer(cmd, g->b_o.buf, g->b_x.buf, 1, &p_reg);
            }
            pk_vk_barrier_xfer_to_compute(c, cmd);
        }
    }

    /* 2. Shared sinusoidal relative positions for T3_max (once for all B chunks!) */
    {
        const pk_vk_pipe *pp = &c->pipes.pos_emb;
        pk_vk_pc_pos pc = { T3_max, D, am->pos_freq, 0u };
        c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pp->pipe);
        c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pp->pl, 0, 1, &g->ds_pos, 0, NULL);
        c->vkCmdPushConstants(cmd, pp->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
        c->vkCmdDispatch(cmd, (Rpos * (D / 2u) + 255u) / 256u, 1u, 1u);
    }
    pk_vk_barrier_compute(c, cmd);
    cmd_qcast(c, cmd, g->ds_qcast_pe, Rpos, D, q_mode, 0u);
    pk_vk_barrier_compute(c, cmd);

    /* 3. All Conformer layers over Ttot = B * T3_max frames in lockstep, a
     * submission ending after layer part_end - 1 (PK_VK_PART_S) */
    double   spent = 0.0, longest = 0.0;
    uint32_t part_first = 0, parts = 1;
    uint32_t part_end = part_layers(g, Ttot, am->n_layers);
    for (uint32_t l = 0; l < am->n_layers; l++) {
        const vk_layer *L = &am->layers[l];

        /* FF1 */
        cmd_ln(c, cmd, g->ds_ln_x, Ttot, D, L->ff1_nw, L->ff1_nb, ln_mode, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->ff1_up.buf_idx][OUT_S1], &L->ff1_up, Ttot, 0u, 8u);
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_s1, Ttot, F, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->ff1_down.buf_idx][OUT_X], &L->ff1_down, Ttot, 0u, 2u);
        pk_vk_barrier_compute(c, cmd);

        /* Attention: Q, K, V over Ttot, shared P over Rpos */
        cmd_ln(c, cmd, g->ds_ln_x, Ttot, D, L->att_nw, L->att_nb, ln_mode, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->q.buf_idx][OUT_Q], &L->q, Ttot, 0u, 0u);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->k.buf_idx][OUT_K], &L->k, Ttot, 0u, 0u);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->v.buf_idx][OUT_V], &L->v, Ttot, 0u, 0u);
        cmd_gemm(c, cmd, gp, g->ds_gemm_ape[L->pos.buf_idx],      &L->pos, Rpos, 0u, 0u);
        pk_vk_barrier_compute(c, cmd);

        {
            if (dk == 128u && c->pipes.rel_attn_wmma.pipe && g->ds_relattn_wmma
                && (L->bias_u & 3u) == 0u && (L->bias_v & 3u) == 0u) {
                const pk_vk_pipe *ap = &c->pipes.rel_attn_wmma;
                const uint32_t q8_out = (tier == PK_VK_TIER_2_Q8_DOT4X8) ? 1u : 0u;
                pk_vk_pc_relattn_wmma pc = { T3_max, D, H, dk, L->bias_u, L->bias_v, scale,
                                             T3_lens[0], T3_lens[1], T3_lens[2], T3_lens[3], q8_out };
                c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ap->pipe);
                c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ap->pl, 0, 1, &g->ds_relattn_wmma, 0, NULL);
                c->vkCmdPushConstants(cmd, ap->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                const uint32_t bq = c->pipes.rel_attn_bq ? c->pipes.rel_attn_bq : 64u;
                c->vkCmdDispatch(cmd, H, (T3_max + bq - 1u) / bq, B);
                pk_vk_barrier_compute(c, cmd);
                if (!q8_out) {
                    cmd_qcast(c, cmd, g->ds_qcast_o, Ttot, D, q_mode, 0u);
                    pk_vk_barrier_compute(c, cmd);
                }
            } else {
                const pk_vk_pipe *ap = &c->pipes.rel_attn;
                pk_vk_pc_relattn pc = { T3_max, D, H, dk, L->bias_u, L->bias_v, scale,
                                        T3_lens[0], T3_lens[1], T3_lens[2], T3_lens[3] };
                c->vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ap->pipe);
                c->vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ap->pl, 0, 1, &g->ds_relattn, 0, NULL);
                c->vkCmdPushConstants(cmd, ap->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
                c->vkCmdDispatch(cmd, H, (T3_max + 31u) / 32u, B);
                pk_vk_barrier_compute(c, cmd);
                cmd_qcast(c, cmd, g->ds_qcast_o, Ttot, D, q_mode, 0u);
                pk_vk_barrier_compute(c, cmd);
            }
        }
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->o.buf_idx][OUT_X], &L->o, Ttot, 0u, 2u);
        pk_vk_barrier_compute(c, cmd);

        /* Conformer convolution module */
        cmd_ln(c, cmd, g->ds_ln_x, Ttot, D, L->conv_nw, L->conv_nb, ln_mode, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->pw1.buf_idx][OUT_S1], &L->pw1, Ttot, 0u, 0u);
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
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->pw2.buf_idx][OUT_X], &L->pw2, Ttot, 0u, 2u);
        pk_vk_barrier_compute(c, cmd);

        /* FF2 */
        cmd_ln(c, cmd, g->ds_ln_x, Ttot, D, L->ff2_nw, L->ff2_nb, ln_mode, eps);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->ff2_up.buf_idx][OUT_S1], &L->ff2_up, Ttot, 0u, 8u);
        pk_vk_barrier_compute(c, cmd);
        cmd_qcast(c, cmd, g->ds_qcast_s1, Ttot, F, q_mode, 0u);
        pk_vk_barrier_compute(c, cmd);
        cmd_gemm(c, cmd, gp, g->ds_gemm_act[L->ff2_down.buf_idx][OUT_X], &L->ff2_down, Ttot, 0u, 2u);
        pk_vk_barrier_compute(c, cmd);

        /* Out LayerNorm (in-place FP32) */
        cmd_ln(c, cmd, g->ds_ln_x, Ttot, D, L->out_nw, L->out_nb, 0u, eps);
        if (l + 1u < am->n_layers)
            pk_vk_barrier_compute(c, cmd);
        if (l + 1u == part_end && l + 1u < am->n_layers) {
            if (run_part(g, cmd, l + 1u - part_first, Ttot, &spent, &longest) != 0)
                return -1;
            part_first = l + 1u;
            part_end = part_first + part_layers(g, Ttot, am->n_layers - part_first);
            parts++;
            c->vkResetCommandBuffer(cmd, 0);
            c->vkBeginCommandBuffer(cmd, &bi);
        }
    }

    const VkDeviceSize total_out_bytes = (VkDeviceSize)Ttot * D * sizeof(float);
    if (!pk_vk_buf_readable(c, &g->b_x)) {
        pk_vk_barrier_compute_to_xfer(c, cmd);
        VkBufferCopy reg = { 0, 0, total_out_bytes };
        c->vkCmdCopyBuffer(cmd, g->b_x.buf, g->b_out.buf, 1, &reg);
        pk_vk_barrier_xfer_to_host(c, cmd);
    } else {
        pk_vk_barrier_compute_to_host(c, cmd);
    }
    if (run_part(g, cmd, am->n_layers - part_first, Ttot, &spent, &longest) != 0)
        return -1;
    if (pk_env_on("PIQUITO_GPU_PROFILE")) {
        fprintf(stderr, "vk batch B=%u T3_max=%u (tier %d): %.2f ms (%.2f ms/chunk) in %u submission%s, the longest %.2f ms\n",
                B, T3_max, tier, spent * 1000.0, spent * 1000.0 / (double)B, parts, parts == 1u ? "" : "s",
                longest * 1000.0);
    }

    pk_vk_buf *rd = pk_vk_buf_readable(c, &g->b_x) ? &g->b_x : &g->b_out;
    if (!rd->coherent && c->vkInvalidateMappedMemoryRanges) {
        VkMappedMemoryRange r = { VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, NULL, rd->mem, 0, VK_WHOLE_SIZE };
        c->vkInvalidateMappedMemoryRanges(c->dev, 1, &r);
    }
    const float *src_x = (const float *)rd->mapped;
    for (uint32_t b = 0; b < B; b++) {
        memcpy(x_outs[b], src_x + (size_t)b * T3_max * D, (size_t)T3_lens[b] * D * sizeof(float));
        if (T3_outs) T3_outs[b] = T3_lens[b];
    }
    return 0;
}

uint32_t pk_vk_asr_encode(pk_vk_asr *g, const float *feat, uint32_t T0, float *x_out) {
    uint32_t T3 = 0;
    if (pk_vk_asr_encode_batch(g, 1u, &feat, &T0, &x_out, &T3) != 0)
        return 0;
    return T3;
}
