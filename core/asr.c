/* A transcriber: its memory, its pool, and audio in, tokens out.
 *
 * The working memory is one block, sized for the longest recording seen so
 * far and grown when a longer one comes: a minute of audio needs about 60
 * MB of it at Parakeet 0.6B's widths, most of it the encoder's activations.
 */
#include "asr.h"
#include "cohere.h"
#include "qwen.h"
#include "env.h"
#include "gigaam.h"
#include "gpu.h"
#include "kernels.h"
#include "mel.h"
#include "os.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef PK_ANE
#include "ane.h"
#include <dispatch/dispatch.h>
#endif
#ifdef PK_QNN
#include "qnn.h"
#include <pthread.h>
#endif

static size_t up16z(size_t x) { return (x + 15) & ~(size_t)15; }

/* The block's arrays, each 64-byte aligned: a first pass counts from 0, a
 * second assigns them from the block's aligned start, the same offsets. */
#define CARVE(dst, n, sz) do {                                         \
        uintptr_t at_ = (p + 63) & ~(uintptr_t)63;                     \
        p = at_ + (size_t)(n) * (sz);                                  \
        if (pass) (dst) = (void *)at_;                                 \
    } while (0)

static int reserve(pk_asr *a, size_t T0) {
    if (T0 <= a->cap)
        return 0;
    const pk_model *m = a->m;
    const size_t Te = pk_enc_frames((uint32_t)T0), D = m->d_model, F = m->ff_dim;
    const size_t C = m->sub_channels, M = m->n_mels, J = m->joint_hidden;
    const size_t H = m->n_heads, dk = D / H, F1 = (M + 1) / 2, F2 = (F1 + 1) / 2, F3 = M / 8;
    const size_t U = F > 2 * D ? F : 2 * D, R = 2 * Te - 1;
    const size_t Tp = up16z(Te), Pp = up16z(R) + 16;
    const size_t widest = F3 * C > D ? F3 * C : D;     /* of a->act's inputs */
    /* the subsampling's windows (core/encoder.c, sub_item) */
    const size_t s1 = 3 * F1 * C, s2 = F2 * C, s3 = 3 * F2 * C, s4 = PK_SUB_BLOCK * F3 * C;
    const size_t sq = s2 > s4 ? s2 : s4;
    /* the largest of a->act, a->hid and a->ape, where the backend packs */
    const size_t pk_hid = PK_PACKED_CAP(Te, widest > F ? widest : F), pk_ape = PK_PACKED_CAP(R, D);
    const size_t packed = !pk_k_packs() ? 0 : pk_hid > pk_ape ? pk_hid : pk_ape;

    void *mem = NULL;
    for (int pass = 0; pass < 2; pass++) {
        uintptr_t p = pass ? ((uintptr_t)mem + 63) & ~(uintptr_t)63 : 0;
        CARVE(a->mel_scratch, pk_mel_scratch(m, T0), sizeof(float));
        CARVE(a->feat, T0 * M, sizeof(float));
        CARVE(a->win, T0, sizeof(float *));
        CARVE(a->s5, Te * F3 * C, sizeof(float));
        CARVE(a->x, Te * D, sizeof(float));
        CARVE(a->h, Te * D, sizeof(float));
        CARVE(a->u, Te * U, sizeof(float));
        CARVE(a->q, Te * D, sizeof(float));
        CARVE(a->o, Te * D, sizeof(float));
        CARVE(a->pe, R * D, sizeof(float));
        CARVE(a->p, R * D, sizeof(float));
        CARVE(a->kp, H * Tp * dk, sizeof(float));
        CARVE(a->vp, Te * D, sizeof(float));
        CARVE(a->pp, H * Pp * dk, sizeof(float));
        CARVE(a->act.q, Te * widest, 1);
        CARVE(a->act.d, Te * widest / 32, sizeof(float));
        CARVE(a->ape.q, R * D, 1);
        CARVE(a->ape.d, R * D / 32, sizeof(float));
        CARVE(a->hid.q, Te * F, 1);
        CARVE(a->hid.d, Te * F / 32, sizeof(float));
        CARVE(a->packed.x, packed, 1);
        CARVE(a->packed.d, packed / 32, sizeof(float));
        CARVE(a->packed.st, packed / 512, 1);
        CARVE(a->fproj[0], Te * J, sizeof(float));
        CARVE(a->fproj[1], Te * J, sizeof(float));
        for (int t = 0; t < a->nth; t++) {
            pk_thread_ws *w = &a->tws[t];
            CARVE(w->s1, s1, sizeof(float));
            CARVE(w->s2, s2, sizeof(float));
            CARVE(w->s3, s3, sizeof(float));
            CARVE(w->s4, s4, sizeof(float));
            CARVE(w->aq, sq, 1);
            CARVE(w->ad, sq / 32, sizeof(float));
            CARVE(w->qu, PK_ATT_BLOCK * dk, sizeof(float));
            CARVE(w->qv, PK_ATT_BLOCK * dk, sizeof(float));
            CARVE(w->sc, PK_ATT_BLOCK * Tp, sizeof(float));
            CARVE(w->bd, PK_ATT_BLOCK * (Tp + 32), sizeof(float));
            CARVE(w->mel, pk_mel_thread_scratch(m), sizeof(float));
            CARVE(w->row, D > F ? D : F, sizeof(float));
        }
        if (!pass) {
            mem = malloc((size_t)p + 64);
            if (!mem)
                return -1;
            free(a->mem);
            a->mem = mem;
        }
    }
    a->packed.cap = packed;
    a->cap = T0;
    return 0;
}

static int alloc_dec_buffers(pk_asr *a, const pk_model *m) {
    const size_t P = m->pred_hidden, L = m->pred_layers, J = m->joint_hidden;
    size_t wide = P > J ? P : J;
    size_t dh_n = L * P, dc_n = L * P, gates_n = 4 * P;
    if (m->kda) {
        const size_t H = m->kda->heads, kh = m->kda->head_dim, vh = m->kda->v_dim;
        const size_t K = H * kh, V_d = H * vh, C = 2 * K + V_d;
        dh_n = L * C * m->kda->conv_size;
        dc_n = L * H * kh * vh;
        gates_n = P + m->kda->in_pad + K + 2 * V_d + C;
        if (vh > wide) wide = vh;
        if (V_d > wide) wide = V_d;
        a->dx = calloc(P, sizeof(float));
        if (!a->dx)
            return -1;
    }
    a->dh = calloc(dh_n, sizeof(float));
    a->dc = calloc(dc_n, sizeof(float));
    a->gates = calloc(gates_n, sizeof(float));
    a->gp = calloc(J, sizeof(float));
    a->z = calloc(J, sizeof(float));
    a->logit = calloc(m->n_out_pad, sizeof(float));
    a->dact.q = calloc(wide, 1);
    a->dact.d = calloc(wide, sizeof(float));
    return (!a->dh || !a->dc || !a->gates || !a->gp || !a->z || !a->logit
            || !a->dact.q || !a->dact.d) ? -1 : 0;
}

/* A transcriber of one lane: pk_asr_new's, and each of its other lanes */
static pk_asr *transcriber(const pk_model *m, int threads) {
    if (!m)
        return NULL;
    if (m->ga) {
        pk_asr *g = calloc(1, sizeof *g);
        if (!g || !(g->ga = pk_gigaam_new(m, threads))) {
            free(g);
            return NULL;
        }
        g->m = m;
        g->pool = pk_gigaam_pool(g->ga);
        g->nth = pk_pool_threads(g->pool);
        g->wide = pk_gigaam_threads(g->ga);
        g->fast = threads > 0 ? g->nth : pk_os_fast_cores();
        g->gpu_mode = PK_GPU_MODE_AUTO;
        return g;
    }
    pk_asr *a = calloc(1, sizeof *a);
    if (!a)
        return NULL;
    a->m = m;
    a->nth = threads > 0 ? threads : pk_os_cores();
    a->pool = pk_pool_new(a->nth);
    a->tws = calloc((size_t)a->nth, sizeof *a->tws);
    if (!a->pool || !a->tws || alloc_dec_buffers(a, m)) {
        pk_asr_free(a);
        return NULL;
    }
    a->nth = pk_pool_threads(a->pool);
    a->wide = a->nth;
    a->fast = threads > 0 ? a->nth : pk_os_fast_cores();
    a->tune = a->fast > 0 && a->fast < a->nth ? PK_TUNE_AT : 0;
    a->gpu_mode = PK_GPU_MODE_AUTO;
    return a;
}

/* A model with an engine of its own, which the transcriber hosts: one
 * chunk after another on the engine's pool, on the CPU alone */
#define OWN(a) ((a)->co || (a)->qw)

pk_asr *pk_asr_new(const pk_model *m, int threads) {
    if (!m || m->diar || m->embedder || (m->qwen && m->qwen->aligner))   /* a diarizer's, an embedder's, an aligner's */
        return NULL;
    if (m->qwen) {
        pk_asr *c = calloc(1, sizeof *c);
        if (!c || !(c->qw = pk_qwen_new(m, threads))) {
            free(c);
            return NULL;
        }
        c->m = m;
        c->pool = c->qw->pool;
        c->nth = c->wide = c->qw->nth;
        c->fast = c->qw->fast_nth;
        c->gpu_mode = PK_GPU_MODE_AUTO;
        return c;
    }
    if (m->co) {                            /* its own engine, on its own pool */
        pk_asr *c = calloc(1, sizeof *c);
        if (!c || !(c->co = pk_cohere_new(m, threads))) {
            free(c);
            return NULL;
        }
        c->m = m;
        c->pool = c->co->pool;
        c->nth = c->wide = c->fast = pk_cohere_threads(c->co);
        c->gpu_mode = PK_GPU_MODE_AUTO;
        return c;
    }
    pk_asr *a = transcriber(m, threads);
#ifndef PK_PROFILE                       /* whose stage times are one thread's */
    if (a && a->nth / PK_LANE_THREADS > 1) {
        a->lanes = a->nth / PK_LANE_THREADS < PK_LANES_MAX ? a->nth / PK_LANE_THREADS : PK_LANES_MAX;
        if (!(a->lane = calloc((size_t)a->lanes, sizeof *a->lane))) {
            pk_asr_free(a);
            return NULL;
        }
    }
#endif
    return a;
}

int pk_asr_threads(const pk_asr *a) {
    return a->co ? pk_cohere_threads(a->co) : a->ga ? pk_gigaam_threads(a->ga) : a->wide;
}
const pk_model *pk_asr_model(const pk_asr *a) { return a->m; }

void pk_asr_set_fast_mode(pk_asr *a, int on) {
    a->qb64 = on != 0;
    if (a->ga)
        pk_gigaam_set_fast_mode(a->ga, on);
}

int pk_asr_ensure_gpu(pk_asr *a) {
    if (!a || a->ane || a->qnn || a->gpu_mode == PK_GPU_MODE_OFF)
        return 0;
    if (a->co)
        return pk_cohere_ensure_gpu(a->co);
    if (a->qw) {
        const int on = pk_qwen_ensure_gpu(a->qw);
        if (on && a->aligner)
            pk_qwen_ensure_gpu(a->aligner);
        return on;
    }
    if (a->ga) {
        if (!a->gpu_tried) {
            a->gpu_tried = 1;
            a->gpu_ga = pk_gpu_gigaam_open(a->m, a->gpu_mode, &a->gpu_info);
        }
        return a->gpu_ga != NULL;
    }
    if (!a->gpu_tried) {
        a->gpu_tried = 1;
        a->gpu = pk_gpu_asr_open(a->m, a->gpu_mode, &a->gpu_info);
    }
    return a->gpu != NULL;
}

void pk_asr_drop_gpu(pk_asr *a, const char *reason) {
    if (!a) return;
    if (a->co) {
        pk_cohere_drop_gpu(a->co, reason);
        return;
    }
    if (a->qw) {
        pk_qwen_drop_gpu(a->qw, reason);
        if (a->aligner)
            pk_qwen_drop_gpu(a->aligner, reason);
        return;
    }
    if (a->gpu_ga) {
        pk_gpu_gigaam_info(a->gpu_ga, &a->gpu_info);
        pk_gpu_gigaam_free(a->gpu_ga);
        a->gpu_ga = NULL;
    }
    if (a->gpu) {
        pk_gpu_asr_info(a->gpu, &a->gpu_info);
        pk_gpu_asr_free(a->gpu);
        a->gpu = NULL;
    }
    a->gpu_tried = 1;
    a->gpu_info.status = PK_GPU_REJECTED;
    snprintf(a->gpu_info.reason, sizeof a->gpu_info.reason, "%s",
             reason ? reason : "GPU encode failed");
}

int pk_asr_set_gpu(pk_asr *a, int mode) {
    if (!a || mode < 0 || mode > 2) return -1;
    if (a->qw) {
        a->gpu_mode = mode;
        if (a->aligner)
            pk_qwen_set_gpu(a->aligner, mode);
        return pk_qwen_set_gpu(a->qw, mode);
    }
    if (a->co) {
        a->gpu_mode = mode;
        return pk_cohere_set_gpu(a->co, mode);
    }
    if (a->gpu_mode != mode) {
        pk_gpu_asr_free(a->gpu);
        a->gpu = NULL;
        pk_gpu_gigaam_free(a->gpu_ga);
        a->gpu_ga = NULL;
        a->gpu_tried = 0;
        memset(&a->gpu_info, 0, sizeof a->gpu_info);
        a->gpu_mode = mode;
    }
    return 0;
}

int pk_asr_gpu(const pk_asr *a, pk_gpu_info *out) {
    if (!a) {
        if (out) pk_gpu_probe(out);
        return 0;
    }
    if (a->ane || a->qnn) {
        if (out) {
            memset(out, 0, sizeof *out);
            out->status = PK_GPU_OFF;
            snprintf(out->reason, sizeof out->reason, "using explicit NPU encoder");
        }
        return 0;
    }
    if (a->co)
        return pk_cohere_gpu(a->co, out);
    if (a->qw)
        return pk_qwen_gpu(a->qw, out);
    if (a->gpu_mode == PK_GPU_MODE_OFF) {
        if (out) {
            memset(out, 0, sizeof *out);
            out->status = PK_GPU_OFF;
            snprintf(out->reason, sizeof out->reason, "off: the caller's mode");
        }
        return 0;
    }
    if (a->gpu_ga)
        return pk_gpu_gigaam_info(a->gpu_ga, out);
    if (a->gpu)
        return pk_gpu_asr_info(a->gpu, out);
    if (a->gpu_tried) {
        if (out) *out = a->gpu_info;
        return 0;
    }
    if (out)
        pk_gpu_probe(out);
    return 0;
}

int pk_asr_gpu_open(pk_asr *a, pk_gpu_info *out) {
    if (a)
        pk_asr_ensure_gpu(a);
    return pk_asr_gpu(a, out);
}

int pk_asr_use_ane(pk_asr *a, const char *path, char *err, size_t errlen) {
    if (a->qw && path) {
        if (err && errlen)
            snprintf(err, errlen, "%s runs on the CPU alone", pk_model_name(a->m));
        return -1;
    }
#ifdef PK_ANE
    pk_ane *e = NULL;
    if (path && !(e = pk_ane_open(path, a->m, err, errlen)))
        return -1;
    /* GigaAM's takes the language as an input of its own, which has to be
     * the length the model's FiLM layers and fusion give */
    if (a->ga && pk_gigaam_set_ane(a->ga, e)) {
        if (err && errlen && pk_ane_cond_len(e) != pk_gigaam_cond_len(a->m))
            snprintf(err, errlen, "the Core ML model's language input is %u long, this model's %u",
                     pk_ane_cond_len(e), pk_gigaam_cond_len(a->m));
        else if (err && errlen)
            snprintf(err, errlen, "out of memory");
        pk_ane_free(e);
        return -1;
    }
    pk_ane_free(a->ane);
    a->ane = e;
    if (a->co)
        pk_cohere_set_ane(a->co, e);
    return 0;
#else
    (void)a;
    (void)path;
    if (err && errlen)
        snprintf(err, errlen, "this libpiquito was built without ANE=1");
    return -1;
#endif
}

double pk_asr_ane_warm_seconds(pk_asr *a) {
#ifdef PK_ANE
    return a && a->ane ? pk_ane_warm_seconds(a->ane) : 0;
#else
    (void)a;
    return 0;
#endif
}

int pk_asr_ane_warm(pk_asr *a, char *err, size_t errlen) {
#ifdef PK_ANE
    if (!a->ane) {
        if (err && errlen)
            snprintf(err, errlen, "no Core ML model given");
        return -1;
    }
    return pk_ane_warm(a->ane, err, errlen);
#else
    (void)a;
    if (err && errlen)
        snprintf(err, errlen, "this libpiquito was built without ANE=1");
    return -1;
#endif
}

int pk_asr_use_qnn(pk_asr *a, int on, const char *cache, char *err, size_t errlen) {
    if (a->qw && on) {
        if (err && errlen)
            snprintf(err, errlen, "%s runs on the CPU alone", pk_model_name(a->m));
        return -1;
    }
#ifdef PK_QNN
    pk_qnn *e = NULL;
    if (on && !(e = pk_qnn_open(a->m, 0, cache, err, errlen)))
        return -1;
    /* GigaAM's takes the language as an input of its own (pk_gigaam_cond),
     * which has to be the length the model's FiLM layers and fusion give */
    if (a->ga && pk_gigaam_set_qnn(a->ga, e)) {
        if (err && errlen && pk_qnn_cond_len(e) != pk_gigaam_cond_len(a->m))
            snprintf(err, errlen, "the QNN graph's language input is %u long, this model's %u",
                     pk_qnn_cond_len(e), pk_gigaam_cond_len(a->m));
        else if (err && errlen)
            snprintf(err, errlen, "out of memory");
        pk_qnn_free(e);
        return -1;
    }
    pk_qnn_free(a->qnn);
    a->qnn = e;
    if (a->co)
        pk_cohere_set_qnn(a->co, e);
    return 0;
#else
    (void)a;
    (void)on;
    (void)cache;
    if (err && errlen)
        snprintf(err, errlen, "this libpiquito was built without QNN=1");
    return -1;
#endif
}

static int ends_with(const char *s, size_t n, const char *suffix) {
    const size_t k = strlen(suffix);
    return n >= k && !memcmp(s + n - k, suffix, k);
}

static int refuse(char *err, size_t errlen, const char *why) {
    if (err && errlen)
        snprintf(err, errlen, "%s", why);
    return -1;
}

int pk_asr_use_encoder(pk_asr *a, const char *path, char *err, size_t errlen) {
    if (a->qw && path) {
        if (err && errlen)
            snprintf(err, errlen, "%s runs on the CPU alone", pk_model_name(a->m));
        return -1;
    }
    char p[4096];
    size_t n = path ? strlen(path) : 0;
    while (n > 1 && (path[n - 1] == '/' || path[n - 1] == '\\'))    /* a folder given with its slash */
        n--;
    if (!n || n >= sizeof p)
        return refuse(err, errlen, n ? "path too long" : "no path");
    memcpy(p, path, n);
    p[n] = 0;
    if (ends_with(p, n, ".mlmodelc"))
        return pk_asr_use_ane(a, p, err, errlen);
    if (ends_with(p, n, ".qnn")) {
        /* a graph that isn't there would have pk_asr_use_qnn compile one
         * from the whole model and write it there, 714 MB in a minute or
         * two: what --npu asks for with no graph beside the model, and not what naming a file does */
        FILE *f = pk_os_fopen(p, "rb");
        if (!f)
            return refuse(err, errlen, "no such file");
        fclose(f);
        return pk_asr_use_qnn(a, 1, p, err, errlen);
    }
    return refuse(err, errlen, ends_with(p, n, ".aar") ? "a Core ML model still in its archive: aa extract it first"
                                                       : "not an encoder: a Core ML model (.mlmodelc) or a QNN graph (.qnn)");
}

int pk_qnn_chip(char *chip, size_t cap, char *err, size_t errlen) {
#ifdef PK_QNN
    return pk_qnn_target(chip, cap, err, errlen);
#else
    (void)chip;
    (void)cap;
    if (err && errlen)
        snprintf(err, errlen, "this libpiquito was built without QNN=1");
    return -1;
#endif
}

void pk_asr_free(pk_asr *a) {
    if (!a)
        return;
    pk_hbuf_free(&a->heard);
    if (OWN(a)) {                           /* the pool is the engine's */
        pk_cohere_free(a->co);
        pk_qwen_free(a->qw);
        pk_qwen_free(a->aligner);
        a->pool = NULL;
    }
    if (a->ga) {
        pk_gigaam_free(a->ga);
        a->pool = NULL;
    }
    free(a->ask_context);
    pk_pool_free(a->drive);
    for (int j = 1; a->lane && j < a->lanes; j++)
        pk_asr_free(a->lane[j]);
    free(a->lane);
    pk_vad_free(a->vad);
    pk_pool_free(a->pool);
#ifdef PK_ANE
    pk_ane_free(a->ane);
#endif
#if defined(PK_ANE) || defined(PK_QNN)
    for (int k = 0; k < 4; k++) {
        free(a->ane_feat[k]);
        free(a->ane_x[k]);
    }
#endif
#ifdef PK_QNN
    pk_qnn_free(a->qnn);
#endif
    pk_gpu_asr_free(a->gpu);
    pk_gpu_gigaam_free(a->gpu_ga);
    for (int k = 0; k < 4; k++) {
        free(a->gpu_feat[k]);
        free(a->gpu_x[0][k]);
        free(a->gpu_x[1][k]);
        free(a->gpu_fproj[k]);
        free(a->gpu_aq[k]);
        free(a->gpu_ad[k]);
        pk_asr_free(a->gpu_dec[k]);
        pk_gigaam_free(a->gpu_ga_dec[k]);
    }
    free(a->tws);
    free(a->mem);
    free(a->dx);
    free(a->dh);
    free(a->dc);
    free(a->gates);
    free(a->gp);
    free(a->z);
    free(a->logit);
    free(a->dact.q);
    free(a->dact.d);
    free(a->toks);
    free(a->pcm);
    free(a);
}

#ifdef PK_WIN_PAGES
/* Several workers can fault on the same pages of a newly mapped
 * model. Let one get ahead while the others encode. Serial reads
 * before starting lost 16% on a Windows N1X (Cohere 2B, test.wav).
 * Overlap trials gained 8% there and 39% on Parakeet v2. See
 * backend/neon-dp/CLIMB.md, 2026-12-12. Keep at least two workers
 * per lane. A mapping only needs the help on its first use. */
int pk_pages_begin(pk_pages *r, pk_pool *pool, const pk_model *m) {
    if (r->map || m->raw || !m->map)
        return 0;
    r->map = m->map;   /* skip later calls even if this one has no worker to spare */
    const int width = pk_pool_active(pool);
    if (width <= 2 || !pk_os_pages(r, m->size))
        return 0;
    pk_pool_aside_active(pool, pk_os_read_pages, r);
    return 1;
}

void pk_pages_end(pk_pages *r, pk_pool *pool, int reading) {
    if (reading) {
        atomic_store_explicit(&r->stop, 1, memory_order_relaxed);
        pk_pool_join(pool);
    }
}

static int asr_pages(pk_asr *a) {
    if (a->pages.map || a->ane || a->qnn || pk_asr_ensure_gpu(a))
        return 0;
    return pk_pages_begin(&a->pages, a->pool, a->m);
}
#endif

/* A chunk up to its search: its features, the encoder, and the joint's
 * encoder half of its frames, into f. Returns its encoder frames, or -1
 * where the encoder can't run: a slim model's with no accelerator's
 * encoder given, the accelerator failing it, or an input longer than it
 * takes. */
static long encode(pk_asr *a, const float *x, size_t n, float *f) {
    const size_t T0 = pk_mel_frames(a->m, n);
    if (T0 == 0)
        return 0;
    PROF(PK_P_MEL, pk_mel(a, x, n));
    uint32_t Te = pk_encode(a, (uint32_t)T0);
    if (!Te)
        return -1;
    PROF(PK_P_DEC, pk_joint_frames(a, Te, f));
    return Te;
}

/* Room in a->pcm for n samples: 0, or -1 if memory runs out. Nothing in it
 * outlives a chunk, so it is made again, not copied. */
static int reserve_pcm(pk_asr *a, size_t n) {
    if (n <= a->pcm_cap)
        return 0;
    free(a->pcm);
    a->pcm_cap = 0;
    if (n > SIZE_MAX / sizeof *a->pcm || !(a->pcm = malloc(n * sizeof *a->pcm)))
        return -1;
    a->pcm_cap = n;
    return 0;
}

/* encode for chunk c of x, its samples read into a->pcm first: -1 also
 * where the read fails */
static long encode_at(pk_asr *a, const pk_audio *x, const pk_seg *c, float *f) {
    const size_t n = (size_t)(c->end - c->start);
    if (n > a->pcm_cap || pk_audio_read(x, c->start, a->pcm, n))
        return -1;
    return encode(a, a->pcm, n, f);
}

/* What the caller may say of a recording, for the runs after this: 0, or
 * -1 where the model cannot take it (pk_asr_check says why) */
int pk_asr_set_ask(pk_asr *a, const pk_ask *ask) {
    const pk_ask none = { 0 };
    if (!ask)
        ask = &none;
    if (pk_asr_check(a->m, ask, NULL, 0))
        return -1;
    a->ask = *ask;
    a->ask.context = NULL;
    if (ask->context) {                     /* a model that takes one: pk_asr_check passed it */
        char *c = malloc(strlen(ask->context) + 1);
        if (!c)
            return -1;
        strcpy(c, ask->context);
        free(a->ask_context);
        a->ask.context = a->ask_context = c;
    }
    if (ask->language) {
        snprintf(a->ask_language, sizeof a->ask_language, "%s", ask->language);
        a->ask.language = a->ask_language;
    }
    if (a->ga && pk_gigaam_set_language(a->ga, a->ask.language))
        return -1;
    return 0;
}

/* A Cohere Transcribe model's chunk: its tokens, each with the 10 ms
 * frame the alignment gives it (core/cohere_align.c), a word's tokens
 * sharing its span, so that pk_words has the word's own times back */
static long co_run(pk_asr *a, const float *x, size_t n, const pk_ftok **toks) {
    if (a->qw)                              /* Qwen's: its text's tokens, at the aligner's words' times */
        return qw_chunk(a->qw, a->aligner, x, n, a->ask.language, a->ask.context, toks);
    pk_cohere_opts o;
    pk_cohere_defaults(&o);
    o.language = a->ask.language;
    o.clean = a->ask.style == PK_STYLE_CLEAN;
    const uint32_t *ids;
    const long nt = pk_cohere_run(a->co, x, n, &o, &ids);
    if (nt < 0 || pk_cohere_align(a->co, &o, ids, (size_t)nt, toks, NULL) < 0)
        return -1;
    return nt;
}

int pk_asr_use_aligner(pk_asr *a, const pk_model *aligner, char *err, size_t errlen) {
    pk_qwen *al = NULL;
    if (aligner) {
        const int takes = a->qw != NULL, is = aligner->qwen && aligner->qwen->aligner;
        if (!takes || !is) {
            if (err && errlen)
                snprintf(err, errlen, takes ? "%s is not a forced aligner's model"
                                            : "%s takes no aligner: its words' times are its own, or it has none",
                         pk_model_name(takes ? aligner : a->m));
            return -1;
        }
        if (!(al = pk_qwen_new(aligner, a->qw->pinned ? a->qw->nth : 0))) {
            if (err && errlen)
                snprintf(err, errlen, "out of memory");
            return -1;
        }
        pk_qwen_set_gpu(al, a->gpu_mode);
    }
    pk_qwen_free(a->aligner);
    a->aligner = al;
    return 0;
}

int pk_asr_has_aligner(const pk_asr *a) { return a->aligner != NULL; }

/* The language of the nt tokens a has just heard: the one asked, or the one
 * a model that tells it said; NULL where neither is. */
const char *pk_heard_language(const pk_asr *a, long nt) {
    if (a->ask.language || !a->qw || nt <= 0 || !a->qw->lang)
        return a->ask.language;
    return qw_language_code(a->qw->lang);
}

int pk_asr_qwen_times(const pk_asr *a, double *mel, double *enc, double *pre, double *gen,
                      size_t *toks, double *align) {
    if (!a || !a->qw)
        return 0;
    pk_qwen_times(a->qw, mel, enc, pre, gen, toks);
    if (align) {
        double am = 0, ae = 0, ap = 0, ag = 0;
        size_t at = 0;
        if (a->aligner)
            pk_qwen_times(a->aligner, &am, &ae, &ap, &ag, &at);
        *align = am + ae + ap + ag;
    }
    return 1;
}

long pk_asr_run(pk_asr *a, const float *x, size_t n, const pk_ask *ask, pk_heard *out) {
    const pk_ftok *t;
    if (n > INT32_MAX || pk_asr_set_ask(a, ask))
        return -1;
    const long nt = pk_asr_run_f(a, x, n, &t);
    if (nt < 0 || pk_heard_of(a->m, pk_heard_language(a, nt), t, nt, NULL, &a->heard, out))
        return -1;
    return nt;
}

/* Single-chunk GigaAM run: uses GPU encoder when active (with optional
 * PIQUITO_GPU_CHECK=1 parity check vs CPU and automatic CPU fallback), else
 * delegates straight to pk_gigaam_run. */
static long ga_run_one(pk_asr *a, const float *x, size_t n, const pk_ftok **toks) {
    if (!pk_asr_ensure_gpu(a))
        return pk_gigaam_run(a->ga, x, n, toks);
    const long T0 = pk_gigaam_mel(a->ga, x, n, NULL);
    if (T0 <= 0) {
        *toks = NULL;
        return T0;
    }
    const uint32_t D = a->m->d_model;
    const uint32_t T2 = pk_gigaam_enc_frames((uint32_t)T0);
    if ((size_t)T0 > a->gpu_cap) {
        for (int k = 0; k < PK_GPU_GIGAAM_MAX_BATCH; k++) {
            free(a->gpu_feat[k]);
            free(a->gpu_x[0][k]);
            free(a->gpu_x[1][k]);
            a->gpu_feat[k] = a->gpu_x[0][k] = a->gpu_x[1][k] = NULL;
        }
        a->gpu_cap = (size_t)T0;
    }
    if (!a->gpu_x[0][0]) {
        const size_t cap_t2 = pk_gigaam_enc_frames((uint32_t)a->gpu_cap);
        a->gpu_x[0][0] = malloc(cap_t2 * D * sizeof(float));
        if (!a->gpu_x[0][0])
            return -1;
    }
    const float *feat = pk_gigaam_feat_ptr(a->ga);
    const uint32_t lang_slot = pk_gigaam_get_lang_slot(a->ga);
    const uint32_t got = pk_gpu_gigaam_encode(a->gpu_ga, feat, (uint32_t)T0, lang_slot, a->gpu_x[0][0]);
    if (got == 0) {
        pk_asr_drop_gpu(a, "GPU encode failed");
        const long cT2 = pk_gigaam_encode_cpu(a->ga, feat, (uint32_t)T0, a->gpu_x[0][0]);
        if (cT2 <= 0)
            return cT2;
        return pk_gigaam_decode_enc(a->ga, a->gpu_x[0][0], (uint32_t)cT2, toks);
    }
    if (pk_env_on("PIQUITO_GPU_CHECK")) {
        float *cpu_x = malloc((size_t)T2 * D * sizeof(float));
        if (cpu_x && pk_gigaam_encode_cpu(a->ga, feat, (uint32_t)T0, cpu_x) == (long)got) {
            double worst = 1.0, sum = 0.0, maxd = 0.0;
            size_t bad = 0;
            for (uint32_t t = 0; t < got; t++) {
                double xy = 0.0, xx = 0.0, yy = 0.0;
                for (uint32_t d = 0; d < D; d++) {
                    const double u = a->gpu_x[0][0][(size_t)t * D + d];
                    const double v = cpu_x[(size_t)t * D + d];
                    if (!isfinite(u)) bad++;
                    xy += u * v; xx += u * u; yy += v * v;
                    if (fabs(u - v) > maxd) maxd = fabs(u - v);
                }
                const double cs = xy / sqrt(xx * yy + 1e-30);
                sum += cs;
                if (cs < worst) worst = cs;
            }
            fprintf(stderr, "gigaam gpu check: %u frames, cosine to the CPU's mean %.6f, worst %.6f, max |diff| %.4g, %zu not finite\n",
                    got, sum / got, worst, maxd, bad);
        }
        free(cpu_x);
    }
    return pk_gigaam_decode_enc(a->ga, a->gpu_x[0][0], got, toks);
}

long pk_asr_run_f(pk_asr *a, const float *x, size_t n, const pk_ftok **toks) {
    if (OWN(a))
        return co_run(a, x, n, toks);
    if (a->ga) {
        pk_os_throttle was = pk_os_unthrottle();
        const long nt = ga_run_one(a, x, n, toks);
        pk_os_rethrottle(was);
        return nt;
    }
    const size_t T0 = pk_mel_frames(a->m, n);
    *toks = a->toks;
    a->ntoks = 0;
    if (T0 == 0)
        return 0;
    if (T0 > UINT32_MAX / 4 || reserve(a, T0))
        return -1;
    pk_os_throttle was = pk_os_unthrottle();  /* this thread runs a share of every job */
#ifdef PK_WIN_PAGES
    const int reading = asr_pages(a);
#endif
    const long Te = encode(a, x, n, a->fproj[0]);
#ifdef PK_WIN_PAGES
    pk_pages_end(&a->pages, a->pool, reading);
#endif
    long nt = -1;
    if (Te >= 0)
        PROF(PK_P_DEC, nt = pk_decode(a, (uint32_t)Te, a->fproj[0], 1));
    pk_os_rethrottle(was);
    *toks = a->toks;
    return nt;
}

/* ----------------------------------------------------------------- lanes --- */

/* Lane j's threads of a transcriber's nth, in a run of k lanes */
static int share(int nth, int j, int k) { return nth / k + (j < nth % k); }

/* A lane's time for a chunk when k run at once, against one transcriber's
 * on every thread: k over the gain in rate that k lanes of 16 / k threads
 * gave a 9950X over 300 s of AliceBench, as processes, at k = 2, 3, 4, 8
 * and 16 (backend/avx2/CLIMB.md, 2026-11-02), between them by a straight
 * line. The least gain of the boards of 8 threads or more measured, where
 * an M5 Ultra's lanes gave 1.81 to 2.69 times its one transcriber's rate,
 * so that a run takes lanes only where they pay on the board that gains
 * least. */
static double lane_time(int k) {
    static const int at[] = { 1, 2, 3, 4, 8, 16 };
    static const double gain[] = { 1.00, 1.11, 1.22, 1.32, 1.35, 1.46 };
    int i = 1;
    while (i < 5 && at[i] < k)
        i++;
    const double g = gain[i - 1] + (gain[i] - gain[i - 1]) * (k - at[i - 1]) / (at[i] - at[i - 1]);
    return k / g;
}

/* The lanes a run of n chunks takes, of one to a->lanes: the count whose
 * run ends first, the chunks dealt in order to the lane free first, as
 * lane_job takes them, each taking its length times lane_time. One lane
 * where no count beats it. A recording's last chunk is often short, so
 * it counts lengths, not chunks: test.wav's three chunks, 28.6, 28.0 and
 * 3.2 s, take two lanes, where three would wait on the first chunk at a
 * third of the threads. */
static int lanes_for(const pk_asr *a, const pk_seg *c, size_t n) {
    int best = 1;
    double soonest = 0;
    for (int k = 1; k <= a->lanes && (size_t)k <= n; k++) {
        double ends[PK_LANES_MAX] = { 0 }, end = 0;     /* when each lane is free */
        for (size_t i = 0; i < n; i++) {
            int j = 0;
            for (int q = 1; q < k; q++)
                j = ends[q] < ends[j] ? q : j;
            ends[j] += (double)(c[i].end - c[i].start) * lane_time(k);
            end = ends[j] > end ? ends[j] : end;
        }
        if (k == 1 || end < soonest)
            best = k, soonest = end;
    }
    return best;
}

/* A run's chunks: a list, or a source that has each as the recording it
 * is cut from comes (asr.h, pk_chunk_src) */
typedef struct {
    const pk_seg *c;
    size_t n;
    const pk_chunk_src *src;
} chunk_list;

/* Chunk i into *c: 1, 0 where the run has fewer, or -1 where the source
 * fails. A source may wait for its recording, and hears it on pool. */
static int chunk_get(const chunk_list *l, size_t i, pk_pool *pool, pk_seg *c) {
    if (l->src)
        return l->src->get(l->src->arg, i, pool, c);
    if (i >= l->n)
        return 0;
    *c = l->c[i];
    return 1;
}

typedef struct {
    pk_ftok *t;
    long n;
    int done;
} lane_out;

typedef struct {
    pk_asr *a;                       /* lane 0, the caller's */
    const pk_audio *x;               /* read in turns: pk_run_chunks_with */
    const chunk_list *l;
    _Atomic size_t next;             /* the next chunk a lane takes */
    _Atomic int stop;                /* each stopped the run, or a lane failed */
    _Atomic int failed;              /* the latter */
    pk_lock *lock;                   /* out and len, which the lanes write and give reads */
    lane_out *out;                   /* chunk i's tokens, once done */
    size_t len, cap;
    size_t given;                    /* chunks each has had: the calling thread's */
    int rc;                          /* each's last word: the calling thread's */
    pk_each_fn each;
    void *arg;
} lanes_run;

/* each for the chunks done since the last, in order, on the calling
 * thread between lane 0's chunks, where lane 0's second joint buffer is
 * free for a retry */
static void give(lanes_run *r) {
    while (r->rc == 0) {
        pk_lock_take(r->lock);
        const int ready = r->given < r->len && r->out[r->given].done;
        const lane_out o = ready ? r->out[r->given] : (lane_out){ 0 };
        if (ready)
            r->out[r->given].t = NULL;
        pk_lock_give(r->lock);
        if (!ready)
            break;
        r->rc = r->each(r->arg, r->given++, o.t, o.n, r->a->fproj[1]);
        free(o.t);
    }
    if (r->rc)
        atomic_store_explicit(&r->stop, 1, memory_order_relaxed);
}

/* Chunk i's tokens kept for give: 0, or -1 if memory runs out */
static int keep(lanes_run *r, size_t i, pk_ftok *t, long n) {
    int rc = 0;
    pk_lock_take(r->lock);
    if (i >= r->cap) {
        size_t cap = r->cap ? r->cap : 16;
        while (cap <= i)
            cap *= 2;
        lane_out *o = realloc(r->out, cap * sizeof *o);
        if (o) {
            memset(o + r->cap, 0, (cap - r->cap) * sizeof *o);
            r->out = o;
            r->cap = cap;
        } else {
            rc = -1;
        }
    }
    if (rc == 0) {
        r->out[i] = (lane_out){ t, n, 1 };
        r->len = i + 1 > r->len ? i + 1 : r->len;
    }
    pk_lock_give(r->lock);
    return rc;
}

/* Lane `thread`'s part of a run: the next chunk while there is one, its
 * encoder and then its search on the lane's threads, and its tokens kept
 * for each. Thread 0 is the caller's, and its lane is the transcriber. */
static void lane_job(void *arg, int item, int thread) {
    (void)item;
    lanes_run *r = arg;
    pk_asr *l = thread ? r->a->lane[thread] : r->a;
    while (!atomic_load_explicit(&r->stop, memory_order_relaxed)) {
        const size_t i = atomic_fetch_add_explicit(&r->next, 1, memory_order_relaxed);
        pk_seg c;
        const int has = chunk_get(r->l, i, l->pool, &c);
        if (has == 0)
            break;
#ifdef PK_WIN_PAGES
        /* Only the main lane lends a worker, for one chunk even
         * if the queue holds a whole book. */
        const int reading = !thread && has > 0 && !l->ga ? asr_pages(l) : 0;
#endif
        const pk_ftok *src = NULL;
        long nt;
        if (l->ga) {
            const size_t len = has < 0 ? 0 : (size_t)(c.end - c.start);
            nt = (has < 0 || len > l->pcm_cap || pk_audio_read(r->x, c.start, l->pcm, len))
                     ? -1
                     : pk_gigaam_run(l->ga, l->pcm, len, &src);
        } else {
            const long Te = has < 0 ? -1 : encode_at(l, r->x, &c, l->fproj[0]);
#ifdef PK_WIN_PAGES
            pk_pages_end(&l->pages, l->pool, reading);
#endif
            nt = Te < 0 ? -1 : pk_decode(l, (uint32_t)Te, l->fproj[0], 1);
            src = l->toks;
        }
        pk_ftok *t = nt > 0 ? malloc((size_t)nt * sizeof *t) : NULL;
        if (nt > 0 && t)
            memcpy(t, src, (size_t)nt * sizeof *t);
        if (nt < 0 || (nt > 0 && !t) || keep(r, i, t, nt)) {
            free(t);
            atomic_store_explicit(&r->failed, 1, memory_order_relaxed);
            atomic_store_explicit(&r->stop, 1, memory_order_relaxed);
            break;
        }
        if (thread == 0)
            give(r);
    }
}

/* How many of k lanes a run can have, each with the memory for chunks of
 * `most` feature frames and `longest` samples: lane j > 0 is made the
 * first time a run needs it, with the most threads a run gives it, and
 * kept. Fewer where memory or a thread cannot be had, down to one: the
 * loop below. */
static int lanes_ready(pk_asr *a, int k, size_t most, size_t longest) {
    if (!a->drive && !(a->drive = pk_pool_new(a->lanes)))
        return 1;
    for (int j = 1; j < k; j++) {
        if (!a->lane[j]) {
            int w = 1;
            for (int q = j + 1; q <= a->lanes; q++)
                w = share(a->nth, j, q) > w ? share(a->nth, j, q) : w;
            a->lane[j] = transcriber(a->m, w);
            if (a->lane[j])
                pk_asr_set_gpu(a->lane[j], PK_GPU_MODE_OFF);
        }
        if (!a->lane[j] || (!a->lane[j]->ga && reserve(a->lane[j], most)) || reserve_pcm(a->lane[j], longest))
            return j;
    }
    return k;
}

/* A run's chunks on k lanes at once, lane j on its share of the
 * transcriber's threads. The encoder's race between every core and the
 * fast kind waits for a run of one lane, whose timing the other lanes
 * would muddle. */
static int run_lanes(pk_asr *a, const pk_audio *x, const chunk_list *l, int k, pk_each_fn each,
                     void *arg) {
    lanes_run r = { .a = a, .x = x, .l = l, .each = each, .arg = arg };
    if (!(r.lock = pk_lock_new()))
        return -1;
    atomic_init(&r.next, 0);
    atomic_init(&r.stop, 0);
    atomic_init(&r.failed, 0);

    const int wide = a->ga ? pk_gigaam_get_wide(a->ga) : a->wide;
    const int tune = a->ga ? pk_gigaam_get_tune(a->ga) : a->tune;
    for (int j = 0; j < k; j++) {
        pk_asr *q = j ? a->lane[j] : a;
        q->wide = share(a->nth, j, k);
        q->qb64 = a->qb64;                     /* the caller's mode, in every lane */
        q->ask.style = a->ask.style;
        if (j)
            pk_asr_set_gpu(q, PK_GPU_MODE_OFF); /* lanes are CPU-only */
        if (q->ga) {
            pk_gigaam_set_fast_mode(q->ga, a->qb64);
            pk_gigaam_set_wide(q->ga, q->wide);
            pk_gigaam_set_tune(q->ga, 0);
            pk_gigaam_set_language(q->ga, a->ask.language);
        } else {
            pk_pool_set_active(q->pool, q->wide);
        }
    }
    a->tune = 0;
    pk_os_throttle was = pk_os_unthrottle();  /* this thread runs lane 0 */
    pk_pool_set_active(a->drive, k);
    pk_pool_run(a->drive, lane_job, &r, k);
    a->wide = wide;
    a->tune = tune;
    if (a->ga) {
        pk_gigaam_set_wide(a->ga, wide);
        pk_gigaam_set_tune(a->ga, tune);
    } else {
        pk_pool_set_active(a->pool, a->wide);
    }
    give(&r);                                  /* what the other lanes did last */
    pk_os_rethrottle(was);
    const int rc = r.rc ? r.rc : atomic_load_explicit(&r.failed, memory_order_relaxed) ? -1 : 0;
    for (size_t i = 0; i < r.len; i++)
        free(r.out[i].t);
    free(r.out);
    pk_lock_free(r.lock);
    return rc;
}

/* ---------------------------------------------------------- one at a time --- */

/* A chunk's search, for the pool's last thread */
typedef struct {
    pk_asr *a;
    uint32_t Te;
    const float *f;
    long n;
} search_job;

static void search_aside(void *arg) {
    search_job *s = arg;
    s->n = pk_decode(s->a, s->Te, s->f, 0);
}

/* Chunk i's search, on the pool's last thread, while chunk i + 1's
 * features and encoder take the others, each chunk's joint half in a
 * buffer of its own; the last chunk's search alone, as pk_asr_run's.
 * Over test.wav's three chunks a run waited 2.8 ms on the decoder where
 * it had waited 11.8, on a 9950X at 16 threads, and ran 1.9 to 5.6%
 * faster, a GB10's X925s 2.0 to 2.8%, whose race leaves the last thread
 * idle. Where the encoder gives up a thread of its own for the search,
 * and shares its memory with the search's reads, it gives back some of
 * that: all but 0.2 to 0.4% of it on a Pi 5's four cores, 0.6 to 0.7% on
 * a Pi 4's and 0.8% on a Pi 3's (backend/avx2/CLIMB.md, 2026-10-28). */
#ifdef PK_ANE
static int ane_chunks(pk_asr *a, const pk_audio *x, const chunk_list *l, size_t most, int depth,
                      pk_each_fn each, void *arg);
static int ga_ane_chunks(pk_asr *a, const pk_audio *x, const chunk_list *l, size_t most, int depth,
                         pk_each_fn each, void *arg);

/* The Neural Engine's calls a run keeps in flight: two. AliceBench v2,
 * one process, best of three (2 of 2 on the M4 Pro), x real time:
 *   M5 Ultra (two Neural Engines): 1 380, 2 656, 3 642, 4 631
 *   M4 Pro (one):                  1 341, 2 359, 3 359
 * the transcript the same at each (tools/ane/CLIMB.md, 2026-11-02). Two
 * keep both of the Ultra's busy, a chunk every 31 ms; one Neural Engine
 * gains 5% from the CPU's side of a call hidden behind the other's.
 * GigaAM's (ga_ane_chunks), whose search the second call hides, on the
 * M4 Pro over long300: 1 180x, 2 209x; test.wav 2 and 3 the same
 * (tools/ane/CLIMB.md, 2026-12-19). PIQUITO_ANE_INFLIGHT (1 to 4, 1 the one-at-a-time path) is for measuring
 * a chip again. */
static int ane_depth(void) {
    return pk_env_int("PIQUITO_ANE_INFLIGHT", 2);
}
#endif

#ifdef PK_QNN
static int ga_qnn_chunks(pk_asr *a, const pk_audio *x, const chunk_list *l, size_t most, pk_each_fn each,
                         void *arg);

/* GigaAM's NPU calls a run keeps in flight: 2, the next chunk's call
 * beside this one's search (ga_qnn_chunks), or 1, one after the other
 * (run_one), PIQUITO_QNN_INFLIGHT=1, for measuring. Two take a quarter off
 * AliceBench on the Galaxy S24 Ultra (118.5 and 119.6 s against 157.1 and
 * 160.2; tools/qnn/CLIMB.md, 2026-12-19). QNN runs one call at a time, so
 * more is not more. */
static int qnn_depth(void) {
    return pk_env_int("PIQUITO_QNN_INFLIGHT", 2);
}
#endif

/* A run's chunks one at a time, each one's search beside the next one's
 * encoder (above). Of a source, the next chunk is asked for before this
 * one's search starts, and the source may wait for it. */
static int run_one(pk_asr *a, const pk_audio *x, const chunk_list *l, pk_each_fn each, void *arg) {
    pk_seg c, next;
    int has = chunk_get(l, 0, a->pool, &c);
    if (has <= 0)
        return has;
    if (a->ga) {
        pk_os_throttle was = pk_os_unthrottle();
        int rc = 0;
        for (size_t i = 0; has == 1 && rc == 0; i++) {
            const size_t len = (size_t)(c.end - c.start);
            const pk_ftok *toks = NULL;
            const long nt = (len > a->pcm_cap || pk_audio_read(x, c.start, a->pcm, len))
                                ? -1
                                : ga_run_one(a, a->pcm, len, &toks);
            rc = nt < 0 ? -1 : each(arg, i, toks, nt, NULL);
            if (rc == 0)
                has = chunk_get(l, i + 1, a->pool, &c);
            if (has < 0)
                rc = -1;
        }
        pk_os_rethrottle(was);
        return rc;
    }
    pk_os_throttle was = pk_os_unthrottle();  /* this thread runs a share of every job */
#ifdef PK_WIN_PAGES
    const int reading = asr_pages(a);
#endif
    long Te = encode_at(a, x, &c, a->fproj[0]);
#ifdef PK_WIN_PAGES
    pk_pages_end(&a->pages, a->pool, reading);
#endif
    int rc = Te < 0 ? -1 : 0;
    for (size_t i = 0; has == 1 && rc == 0; i++) {
        const float *f = a->fproj[i % 2];
        long nt;
        has = chunk_get(l, i + 1, a->pool, &next);
        if (has < 0) {
            rc = -1;
        } else if (has) {
            search_job s = { a, (uint32_t)Te, f, 0 };
            pk_pool_aside(a->pool, search_aside, &s);
            Te = encode_at(a, x, &next, a->fproj[(i + 1) % 2]);
            PROF(PK_P_DEC, pk_pool_join(a->pool));
            nt = s.n;
        } else {
            PROF(PK_P_DEC, nt = pk_decode(a, (uint32_t)Te, f, 1));
        }
        if (rc == 0)
            rc = nt < 0 ? -1 : each(arg, i, a->toks, nt, a->fproj[i % 2]);
        if (rc == 0 && Te < 0)          /* the next chunk's encoder could not run */
            rc = -1;
    }
    pk_os_rethrottle(was);
    return rc;
}

/* On k lanes where there are that many to be had, else one at a time */
static int run_chunks(pk_asr *a, const pk_audio *x, const chunk_list *l, size_t most,
                      size_t longest, int k, pk_each_fn each, void *arg) {
    if (k > 1 && (k = lanes_ready(a, k, most, longest)) > 1)
        return run_lanes(a, x, l, k, each, arg);
    return run_one(a, x, l, each, arg);
}

static int gpu_batch_max(const pk_asr *a) {
    const int b = pk_env_int("PIQUITO_GPU_BATCH", 0);
    if (b)
        return b;
    pk_gpu_info gi;
    pk_asr_gpu(a, &gi);
    /* Compact unified iGPUs (e.g. Vega 8, Intel N97, Iris Xe) saturate their
     * CUs/EUs and L2 cache at B=1; discrete GPUs and high-bandwidth unified
     * chips (GB10, Strix Halo) gain strongly from B=2..4 batching. The
     * driver ends "(unified)" on Vulkan and "(sm_NN, unified)" on CUDA. */
    if (strstr(gi.driver, "unified)") != NULL && gi.gpu_gmac < 4000.0)
        return 1;
    return PK_GPU_ASR_MAX_BATCH;
}

static pk_asr *gpu_dec_new(const pk_model *m) {
    pk_asr *w = calloc(1, sizeof *w);
    if (!w)
        return NULL;
    w->m = m;
    if (alloc_dec_buffers(w, m)) {
        pk_asr_free(w);
        return NULL;
    }
    return w;
}

static long gpu_dec_one(pk_asr *w, const float *x, uint32_t Te,
                        float *fproj, int8_t *aq, float *ad) {
    if (!Te) {
        w->ntoks = 0;
        return 0;
    }
    const pk_model *m = w->m;
    const uint32_t D = m->d_model;
    pk_act act = { aq, ad, D, D, Te };
    pk_k_quantize(&act, x, D);
    pk_k_gemm_q8(fproj, m->joint_hidden, m->jenc.q, m->jenc.s, m->jenc_b, m->joint_hidden, &act, 0);
    return pk_decode(w, Te, fproj, 0);
}

static uint32_t gpu_pick_batch(const pk_model *m, const pk_seg *c, size_t n, size_t at,
                               int max_b, uint32_t *T0s) {
    const uint32_t t0 = (uint32_t)pk_mel_frames(m, (size_t)(c[at].end - c[at].start));
    T0s[0] = t0;
    if (t0 == 0)
        return 1;
    uint32_t tmin = t0, tmax = t0, B = 1;
    while ((int)B < max_b && at + B < n) {
        const uint32_t tk = (uint32_t)pk_mel_frames(m, (size_t)(c[at + B].end - c[at + B].start));
        if (tk == 0)
            break;
        const uint32_t nmin = tk < tmin ? tk : tmin;
        const uint32_t nmax = tk > tmax ? tk : tmax;
        if (nmin * 3u < nmax)       /* don't pad a short tail chunk into a 3x longer batch */
            break;
        T0s[B++] = tk;
        tmin = nmin;
        tmax = nmax;
    }
    return B;
}

static int gpu_mel_batch(pk_asr *a, const pk_audio *x, const pk_seg *c, size_t at,
                         uint32_t B, const uint32_t *T0s) {
    const size_t M = a->m->n_mels;
    if (B == 1 && T0s[0] == 0)
        return 0;
    for (uint32_t b = 0; b < B; b++) {
        const size_t len = (size_t)(c[at + b].end - c[at + b].start);
        if (len > a->pcm_cap || pk_audio_read(x, c[at + b].start, a->pcm, len))
            return -1;
        PROF(PK_P_MEL, pk_mel(a, a->pcm, len));
        memcpy(a->gpu_feat[b], a->feat, (size_t)T0s[b] * M * sizeof(float));
    }
    return 0;
}

static int gpu_encode_fallback(pk_asr *a, uint32_t B, const uint32_t *T0s,
                               float *const *dst_x, long *Tes) {
    /* Permanently drop GPU on this transcriber once an encode fails so later
     * batches stay on CPU and pk_asr_gpu() reflects the fallback cleanly. */
    pk_asr_drop_gpu(a, "GPU encode failed");
    const size_t M = a->m->n_mels, D = a->m->d_model;
    for (uint32_t b = 0; b < B; b++) {
        if (T0s[b] == 0) {
            Tes[b] = 0;
            continue;
        }
        memcpy(a->feat, a->gpu_feat[b], (size_t)T0s[b] * M * sizeof(float));
        const uint32_t te = pk_encode(a, T0s[b]);
        if (!te)
            return -1;
        memcpy(dst_x[b], a->x, (size_t)te * D * sizeof(float));
        Tes[b] = (long)te;
    }
    return 0;
}

static int gpu_encode_try(pk_asr *a, uint32_t B, const uint32_t *T0s,
                          float *const *dst_x, long *Tes) {
    if (B == 1 && T0s[0] == 0) {
        Tes[0] = 0;
        return 0;
    }
    if (!a->gpu)
        return -1;
    const float *feats[PK_GPU_ASR_MAX_BATCH] = { 0 };
    for (uint32_t b = 0; b < B; b++)
        feats[b] = a->gpu_feat[b];
    uint32_t T3s[PK_GPU_ASR_MAX_BATCH] = { 0 };
    if (pk_gpu_asr_encode_batch(a->gpu, B, feats, T0s, dst_x, T3s) == 0) {
        for (uint32_t b = 0; b < B; b++)
            Tes[b] = (long)T3s[b];
        return 0;
    }
    return -1;
}

typedef struct {
    pk_asr         *a;
    uint32_t        prev_B;
    int             prev_slot;
    const long     *prev_Tes;
    long            nt[PK_GPU_ASR_MAX_BATCH];
    int             has_next;
    uint32_t        next_B;
    int             next_slot;
    const uint32_t *next_T0s;
    long            next_Tes[PK_GPU_ASR_MAX_BATCH];
    int             gpu_fail;
} gpu_step_ctx;

static void gpu_step_item(void *arg, int item, int th) {
    (void)th;
    gpu_step_ctx *st = arg;
    pk_asr *a = st->a;
    if (st->has_next && item == 0) {
        if (gpu_encode_try(a, st->next_B, st->next_T0s, a->gpu_x[st->next_slot], st->next_Tes) != 0)
            st->gpu_fail = 1;
        return;
    }
    const uint32_t b = (uint32_t)(st->has_next ? item - 1 : item);
    st->nt[b] = gpu_dec_one(a->gpu_dec[b], a->gpu_x[st->prev_slot][b], (uint32_t)st->prev_Tes[b],
                            a->gpu_fproj[b], a->gpu_aq[b], a->gpu_ad[b]);
}

/* Batched GPU encoder over a known list of chunks: up to max_b chunks of
 * compatible length share one GPU submit (amortizing weight reads, relative
 * position projections, and pipeline barriers across the batch) while ALL B
 * chunks of the previous batch project & decode in parallel across CPU cores
 * behind the next GPU batch. */
static int gpu_chunks(pk_asr *a, const pk_audio *x, const pk_seg *c, size_t n, size_t most,
                      int max_b, pk_each_fn each, void *arg) {
    const pk_model *m = a->m;
    const size_t M = m->n_mels, D = m->d_model, J = m->joint_hidden;
    if (a->gpu_cap < most) {
        for (int k = 0; k < PK_GPU_ASR_MAX_BATCH; k++) {
            free(a->gpu_feat[k]);
            free(a->gpu_x[0][k]);
            free(a->gpu_x[1][k]);
            free(a->gpu_fproj[k]);
            free(a->gpu_aq[k]);
            free(a->gpu_ad[k]);
            a->gpu_feat[k] = a->gpu_x[0][k] = a->gpu_x[1][k] = a->gpu_fproj[k] = a->gpu_ad[k] = NULL;
            a->gpu_aq[k] = NULL;
        }
        a->gpu_cap = most;
    }
    const size_t Tc = pk_enc_frames((uint32_t)a->gpu_cap);
    for (int k = 0; k < max_b; k++) {
        if (!a->gpu_feat[k])  a->gpu_feat[k]  = malloc(a->gpu_cap * M * sizeof(float));
        if (!a->gpu_x[0][k])  a->gpu_x[0][k]  = malloc(Tc * D * sizeof(float));
        if (!a->gpu_x[1][k])  a->gpu_x[1][k]  = malloc(Tc * D * sizeof(float));
        if (!a->gpu_fproj[k]) a->gpu_fproj[k] = malloc(Tc * J * sizeof(float));
        if (!a->gpu_aq[k])    a->gpu_aq[k]    = malloc(Tc * D);
        if (!a->gpu_ad[k])    a->gpu_ad[k]    = malloc(Tc * (D / 32u + 1u) * sizeof(float));
        if (!a->gpu_dec[k])   a->gpu_dec[k]   = gpu_dec_new(m);
        if (!a->gpu_feat[k] || !a->gpu_x[0][k] || !a->gpu_x[1][k] || !a->gpu_fproj[k]
            || !a->gpu_aq[k] || !a->gpu_ad[k] || !a->gpu_dec[k])
            return -1;
        a->gpu_dec[k]->ask.style = a->ask.style;
    }

    pk_os_throttle was = pk_os_unthrottle();
    uint32_t T0s[PK_GPU_ASR_MAX_BATCH], next_T0s[PK_GPU_ASR_MAX_BATCH];
    long Tes[PK_GPU_ASR_MAX_BATCH];
    int slot = 0;

    uint32_t B = gpu_pick_batch(m, c, n, 0, max_b, T0s);
    int rc = gpu_mel_batch(a, x, c, 0, B, T0s);
    if (rc == 0 && gpu_encode_try(a, B, T0s, a->gpu_x[slot], Tes) != 0)
        rc = gpu_encode_fallback(a, B, T0s, a->gpu_x[slot], Tes);

    size_t cur = 0;
    while (cur < n && rc == 0) {
        const size_t at_next = cur + B;
        if (at_next < n) {
            const uint32_t next_B = gpu_pick_batch(m, c, n, at_next, max_b, next_T0s);
            const int mrc = gpu_mel_batch(a, x, c, at_next, next_B, next_T0s);
            gpu_step_ctx st = {
                .a = a,
                .prev_B = B, .prev_slot = slot, .prev_Tes = Tes,
                .has_next = mrc == 0, .next_B = next_B, .next_slot = 1 - slot,
                .next_T0s = next_T0s, .gpu_fail = 0
            };
            PROF(PK_P_DEC, pk_pool_run(a->pool, gpu_step_item, &st, (int)B + (mrc == 0 ? 1 : 0)));
            int brc = mrc;
            if (brc == 0 && st.gpu_fail)
                brc = gpu_encode_fallback(a, next_B, next_T0s, a->gpu_x[1 - slot], st.next_Tes);
            for (uint32_t b = 0; b < B && rc == 0; b++)
                rc = st.nt[b] < 0 ? -1 : each(arg, cur + b, a->gpu_dec[b]->toks, st.nt[b], a->fproj[0]);
            if (rc == 0 && brc != 0)
                rc = -1;
            cur = at_next;
            B = next_B;
            memcpy(Tes, st.next_Tes, B * sizeof *Tes);
            slot = 1 - slot;
        } else if (B == 1u) {
            long nt = 0;
            if (Tes[0] > 0) {
                memcpy(a->x, a->gpu_x[slot][0], (size_t)Tes[0] * D * sizeof(float));
                PROF(PK_P_DEC, pk_joint_frames(a, (uint32_t)Tes[0], a->fproj[0]));
                PROF(PK_P_DEC, nt = pk_decode(a, (uint32_t)Tes[0], a->fproj[0], 1));
            } else {
                a->ntoks = 0;
            }
            rc = nt < 0 ? -1 : each(arg, cur, a->toks, nt, a->fproj[0]);
            cur += B;
        } else {
            gpu_step_ctx st = {
                .a = a,
                .prev_B = B, .prev_slot = slot, .prev_Tes = Tes,
                .has_next = 0
            };
            PROF(PK_P_DEC, pk_pool_run(a->pool, gpu_step_item, &st, (int)B));
            for (uint32_t b = 0; b < B && rc == 0; b++)
                rc = st.nt[b] < 0 ? -1 : each(arg, cur + b, a->gpu_dec[b]->toks, st.nt[b], a->fproj[0]);
            cur += B;
        }
    }
    pk_os_rethrottle(was);
    return rc;
}

static uint32_t ga_pick_batch(const pk_model *m, const pk_seg *c, size_t n, size_t at,
                              int max_b, uint32_t *T0s) {
    const uint32_t t0 = (uint32_t)pk_gigaam_mel_frames(m, (size_t)(c[at].end - c[at].start));
    T0s[0] = t0;
    if (t0 == 0)
        return 1;
    uint32_t tmin = t0, tmax = t0, B = 1;
    while ((int)B < max_b && at + B < n) {
        const uint32_t tk = (uint32_t)pk_gigaam_mel_frames(m, (size_t)(c[at + B].end - c[at + B].start));
        if (tk == 0)
            break;
        const uint32_t nmin = tk < tmin ? tk : tmin;
        const uint32_t nmax = tk > tmax ? tk : tmax;
        if (nmin * 3u < nmax)
            break;
        T0s[B++] = tk;
        tmin = nmin;
        tmax = nmax;
    }
    return B;
}

static int ga_mel_batch(pk_asr *a, const pk_audio *x, const pk_seg *c, size_t at,
                        uint32_t B, const uint32_t *T0s) {
    if (B == 1 && T0s[0] == 0)
        return 0;
    for (uint32_t b = 0; b < B; b++) {
        const size_t len = (size_t)(c[at + b].end - c[at + b].start);
        if (len > a->pcm_cap || pk_audio_read(x, c[at + b].start, a->pcm, len))
            return -1;
        if (pk_gigaam_mel(a->ga, a->pcm, len, a->gpu_feat[b]) < 0)
            return -1;
    }
    return 0;
}

static int ga_encode_fallback(pk_asr *a, uint32_t B, const uint32_t *T0s,
                              float *const *dst_x, long *T2s) {
    pk_asr_drop_gpu(a, "GPU encode failed");
    for (uint32_t b = 0; b < B; b++) {
        if (T0s[b] == 0) {
            T2s[b] = 0;
            continue;
        }
        const long t2 = pk_gigaam_encode_cpu(a->ga, a->gpu_feat[b], T0s[b], dst_x[b]);
        if (t2 < 0)
            return -1;
        T2s[b] = t2;
    }
    return 0;
}

static int ga_encode_try(pk_asr *a, uint32_t B, const uint32_t *T0s,
                         float *const *dst_x, long *T2s) {
    if (B == 1 && T0s[0] == 0) {
        T2s[0] = 0;
        return 0;
    }
    if (!a->gpu_ga)
        return -1;
    const float *feats[PK_GPU_GIGAAM_MAX_BATCH] = { 0 };
    for (uint32_t b = 0; b < B; b++)
        feats[b] = a->gpu_feat[b];
    uint32_t outs[PK_GPU_GIGAAM_MAX_BATCH] = { 0 };
    const uint32_t ls = pk_gigaam_get_lang_slot(a->ga);
    if (pk_gpu_gigaam_encode_batch(a->gpu_ga, B, feats, T0s, ls, dst_x, outs) == 0) {
        for (uint32_t b = 0; b < B; b++)
            T2s[b] = (long)outs[b];
        return 0;
    }
    return -1;
}

typedef struct {
    pk_asr         *a;
    uint32_t        prev_B;
    int             prev_slot;
    const long     *prev_T2s;
    const pk_ftok  *toks[PK_GPU_GIGAAM_MAX_BATCH];
    long            nt[PK_GPU_GIGAAM_MAX_BATCH];
    int             has_next;
    uint32_t        next_B;
    int             next_slot;
    const uint32_t *next_T0s;
    long            next_T2s[PK_GPU_GIGAAM_MAX_BATCH];
    int             gpu_fail;
} ga_gpu_step_ctx;

static void ga_gpu_step_item(void *arg, int item, int th) {
    (void)th;
    ga_gpu_step_ctx *st = arg;
    pk_asr *a = st->a;
    if (st->has_next && item == 0) {
        if (ga_encode_try(a, st->next_B, st->next_T0s, a->gpu_x[st->next_slot], st->next_T2s) != 0)
            st->gpu_fail = 1;
        return;
    }
    const uint32_t b = (uint32_t)(st->has_next ? item - 1 : item);
    st->nt[b] = pk_gigaam_decode_enc(a->gpu_ga_dec[b], a->gpu_x[st->prev_slot][b],
                                     (uint32_t)st->prev_T2s[b], &st->toks[b]);
}

static int gpu_chunks_gigaam(pk_asr *a, const pk_audio *x, const pk_seg *c, size_t n, size_t most,
                             int max_b, pk_each_fn each, void *arg) {
    const pk_model *m = a->m;
    const size_t M = m->n_mels, D = m->d_model;
    if (a->gpu_cap < most) {
        for (int k = 0; k < PK_GPU_GIGAAM_MAX_BATCH; k++) {
            free(a->gpu_feat[k]);
            free(a->gpu_x[0][k]);
            free(a->gpu_x[1][k]);
            a->gpu_feat[k] = a->gpu_x[0][k] = a->gpu_x[1][k] = NULL;
        }
        a->gpu_cap = most;
    }
    const size_t Tc = pk_gigaam_enc_frames((uint32_t)a->gpu_cap);
    for (int k = 0; k < max_b; k++) {
        if (!a->gpu_feat[k])   a->gpu_feat[k]   = malloc(a->gpu_cap * M * sizeof(float));
        if (!a->gpu_x[0][k])   a->gpu_x[0][k]   = malloc(Tc * D * sizeof(float));
        if (!a->gpu_x[1][k])   a->gpu_x[1][k]   = malloc(Tc * D * sizeof(float));
        if (!a->gpu_ga_dec[k]) a->gpu_ga_dec[k] = pk_gigaam_new(m, 1);
        if (!a->gpu_feat[k] || !a->gpu_x[0][k] || !a->gpu_x[1][k] || !a->gpu_ga_dec[k])
            return -1;
        pk_gigaam_set_fast_mode(a->gpu_ga_dec[k], a->qb64);
    }

    pk_os_throttle was = pk_os_unthrottle();
    uint32_t T0s[PK_GPU_GIGAAM_MAX_BATCH], next_T0s[PK_GPU_GIGAAM_MAX_BATCH];
    long T2s[PK_GPU_GIGAAM_MAX_BATCH];
    int slot = 0;

    uint32_t B = ga_pick_batch(m, c, n, 0, max_b, T0s);
    int rc = ga_mel_batch(a, x, c, 0, B, T0s);
    if (rc == 0 && ga_encode_try(a, B, T0s, a->gpu_x[slot], T2s) != 0)
        rc = ga_encode_fallback(a, B, T0s, a->gpu_x[slot], T2s);

    size_t cur = 0;
    while (cur < n && rc == 0) {
        const size_t at_next = cur + B;
        if (at_next < n) {
            const uint32_t next_B = ga_pick_batch(m, c, n, at_next, max_b, next_T0s);
            const int mrc = ga_mel_batch(a, x, c, at_next, next_B, next_T0s);
            ga_gpu_step_ctx st = {
                .a = a,
                .prev_B = B, .prev_slot = slot, .prev_T2s = T2s,
                .has_next = mrc == 0, .next_B = next_B, .next_slot = 1 - slot,
                .next_T0s = next_T0s, .gpu_fail = 0
            };
            pk_pool_run(a->pool, ga_gpu_step_item, &st, (int)B + (mrc == 0 ? 1 : 0));
            int brc = mrc;
            if (brc == 0 && st.gpu_fail)
                brc = ga_encode_fallback(a, next_B, next_T0s, a->gpu_x[1 - slot], st.next_T2s);
            for (uint32_t b = 0; b < B && rc == 0; b++)
                rc = st.nt[b] < 0 ? -1 : each(arg, cur + b, st.toks[b], st.nt[b], NULL);
            if (rc == 0 && brc != 0)
                rc = -1;
            cur = at_next;
            B = next_B;
            memcpy(T2s, st.next_T2s, B * sizeof *T2s);
            slot = 1 - slot;
        } else if (B == 1u) {
            const pk_ftok *toks = NULL;
            const long nt = pk_gigaam_decode_enc(a->ga, a->gpu_x[slot][0], (uint32_t)T2s[0], &toks);
            rc = nt < 0 ? -1 : each(arg, cur, toks, nt, NULL);
            cur += B;
        } else {
            ga_gpu_step_ctx st = {
                .a = a,
                .prev_B = B, .prev_slot = slot, .prev_T2s = T2s,
                .has_next = 0
            };
            pk_pool_run(a->pool, ga_gpu_step_item, &st, (int)B);
            for (uint32_t b = 0; b < B && rc == 0; b++)
                rc = st.nt[b] < 0 ? -1 : each(arg, cur + b, st.toks[b], st.nt[b], NULL);
            cur += B;
        }
    }
    pk_os_rethrottle(was);
    return rc;
}

typedef struct {
    pk_each_fn each;
    void *arg;
} co_each_ctx;

static int co_each_cb(void *arg, size_t i, pk_seg seg, const uint32_t *ids, long n_ids,
                      const pk_ftok *toks, const pk_cohere_word *words, long n_words) {
    (void)seg, (void)ids, (void)words, (void)n_words;
    co_each_ctx *e = arg;
    return e->each(e->arg, i, toks, n_ids, NULL);
}

int pk_run_chunks_with(pk_asr *a, const pk_audio *x, const pk_seg *c, size_t n,
                       pk_each_fn each, void *arg) {
    size_t most = 0, longest = 0;   /* feature frames, and samples */
    for (size_t i = 0; i < n; i++) {
        const size_t len = (size_t)(c[i].end - c[i].start);
        const size_t T0 = a->ga ? pk_gigaam_mel_frames(a->m, len) : pk_mel_frames(a->m, len);
        most = T0 > most ? T0 : most;
        longest = len > longest ? len : longest;
    }
    if (a->co) {
        pk_cohere_opts o;
        pk_cohere_defaults(&o);
        o.language = a->ask.language;
        o.clean = a->ask.style == PK_STYLE_CLEAN;
        co_each_ctx ctx = { each, arg };
        return co_run_chunks(a->co, x, c, n, &o, co_each_cb, &ctx);
    }
    if (a->qw)
        return qw_run_chunks(a->qw, a->aligner, x, c, n, a->ask.language, a->ask.context, each, arg);
    if (most > UINT32_MAX / 4 || (!a->ga && reserve(a, most)) || reserve_pcm(a, longest))
        return -1;
    if (n == 0)
        return 0;
    const chunk_list l = { c, n, NULL };
#ifdef PK_ANE
    if (a->ane && n > 1 && ane_depth() > 1)
        return a->ga ? ga_ane_chunks(a, x, &l, most, ane_depth(), each, arg)
                     : ane_chunks(a, x, &l, most, ane_depth(), each, arg);
#endif
#ifdef PK_QNN
    if (a->qnn && a->ga && n > 1 && qnn_depth() > 1)
        return ga_qnn_chunks(a, x, &l, most, each, arg);
#endif
    const int has_gpu = !a->ane && !a->qnn && pk_asr_ensure_gpu(a);
    const int gbatch = has_gpu ? gpu_batch_max(a) : 1;
    if (has_gpu && n > 1 && gbatch > 1 && !pk_env_on("PIQUITO_GPU_CHECK"))
        return a->ga ? gpu_chunks_gigaam(a, x, c, n, most, gbatch, each, arg)
                     : gpu_chunks(a, x, c, n, most, gbatch, each, arg);
    /* one lane with the Neural Engine, NPU, or GPU: a lane's transcriber
     * has the CPU's encoder, and GPU runs best with one encoder stream
     * overlapped with the background CPU decoder in run_one */
    const int has_accel = a->ane || a->qnn || has_gpu;
    return run_chunks(a, x, &l, most, longest, has_accel ? 1 : lanes_for(a, c, n), each, arg);
}

/* Every lane the transcriber has, where the chunks are not there to count
 * (lanes_for): a source is asked for its first chunk before this, so more
 * of the recording is to come than a chunk, and the count that ends a long
 * recording soonest is the most (lane_time's gain rises with it). With the
 * Neural Engine its calls in flight, as a list's chunks have (ane_chunks);
 * with the NPU one lane and one call at a time. */
int pk_run_source_with(pk_asr *a, const pk_audio *x, const pk_chunk_src *src, size_t longest,
                       pk_each_fn each, void *arg) {
    const size_t most = a->ga ? pk_gigaam_mel_frames(a->m, longest) : pk_mel_frames(a->m, longest);
    if (a->co) {
        pk_cohere_opts o;
        pk_cohere_defaults(&o);
        o.language = a->ask.language;
        o.clean = a->ask.style == PK_STYLE_CLEAN;
        co_each_ctx ctx = { each, arg };
        const co_seg_src csrc = { src->get, src->arg };
        return co_run_source(a->co, x, &csrc, a->pool, longest, &o, co_each_cb, &ctx);
    }
    if (a->qw) {
        const qw_seg_src qsrc = { src->get, src->arg };
        return qw_run_source(a->qw, a->aligner, x, &qsrc, a->pool, longest, a->ask.language,
                             a->ask.context, each, arg);
    }
    if (most > UINT32_MAX / 4 || (!a->ga && reserve(a, most)) || reserve_pcm(a, longest))
        return -1;
    const chunk_list l = { NULL, 0, src };
#ifdef PK_ANE
    if (a->ane && ane_depth() > 1)
        return a->ga ? ga_ane_chunks(a, x, &l, most, ane_depth(), each, arg)
                     : ane_chunks(a, x, &l, most, ane_depth(), each, arg);
#endif
#ifdef PK_QNN
    if (a->qnn && a->ga && qnn_depth() > 1)
        return ga_qnn_chunks(a, x, &l, most, each, arg);
#endif
    const int has_accel = a->ane || a->qnn || pk_asr_ensure_gpu(a);
    return run_chunks(a, x, &l, most, longest, has_accel ? 1 : a->lanes, each, arg);
}

#ifdef PK_QNN
/* A chunk's call to the NPU for GigaAM, in a slot of its own: its
 * features in, its frames out (a->ane_feat, a->ane_x) */
typedef struct {
    pk_asr *a;
    int slot, cpu, running;          /* cpu: the CPU's encoder takes it (ga_qnn_take) */
    uint32_t T0;
    long Te;
    pthread_t th;
} qnn_call;

static void *ga_qnn_run(void *arg) {
    qnn_call *k = arg;
    const uint32_t Te = pk_qnn_encode_cond(k->a->qnn, k->a->ane_feat[k->slot], k->T0, pk_gigaam_cond(k->a->ga),
                                           k->a->ane_x[k->slot]);
    k->Te = (long)Te;
    k->cpu = !Te;
    return NULL;
}

/* chunk c's features into its slot on this thread, and its call started
 * on a thread of its own; Te -1 where its samples cannot be read, cpu
 * where it is longer than the graph takes */
static void ga_qnn_send(pk_asr *a, const pk_audio *x, const pk_seg *c, qnn_call *k) {
    const size_t n = (size_t)(c->end - c->start);
    k->T0 = (uint32_t)pk_gigaam_mel_frames(a->m, n);
    k->cpu = k->T0 > pk_qnn_frames(a->qnn);
    k->Te = 0;
    k->running = 0;
    if (k->T0 && (n > a->pcm_cap || pk_audio_read(x, c->start, a->pcm, n)
                  || pk_gigaam_mel(a->ga, a->pcm, n, a->ane_feat[k->slot]) != (long)k->T0))
        k->Te = -1;
    if (k->T0 == 0 || k->Te < 0 || k->cpu)
        return;
    if (pthread_create(&k->th, NULL, ga_qnn_run, k))
        k->cpu = 1;
    else
        k->running = 1;
}

static void ga_qnn_wait(qnn_call *k) {
    if (k->running)
        pthread_join(k->th, NULL);
    k->running = 0;
}

/* chunk k's tokens searched on this thread, its call waited for: their
 * count, -1 if not */
static long ga_qnn_take(pk_asr *a, qnn_call *k, const pk_ftok **toks) {
    ga_qnn_wait(k);
    *toks = NULL;
    if (k->Te < 0 || k->T0 == 0)
        return k->Te;
    long Te = k->Te;
    if (k->cpu)
        Te = pk_gigaam_encode_cpu(a->ga, a->ane_feat[k->slot], k->T0, a->ane_x[k->slot]);
    if (Te <= 0)
        return Te;
    PROF(PK_P_DEC, Te = pk_gigaam_decode_enc(a->ga, a->ane_x[k->slot], (uint32_t)Te, toks));
    return Te;
}

/* GigaAM's chunks with the NPU's call for chunk i + 1 running while chunk
 * i's tokens are searched here, as ga_ane_chunks keeps the Neural
 * Engine's: the call on a thread of its own, which waits on the HTP, and
 * the search, whose joint projection takes the pool, on this one. QNN
 * runs one call at a time, so chunk i + 1's goes out once chunk i's is
 * back. The chunks are taken in order, so the tokens are run_one's. A
 * thread a call costs nothing measurable: one thread kept for every call
 * gave the same 118.9 and 119.6 s on AliceBench. */
static int ga_qnn_chunks(pk_asr *a, const pk_audio *x, const chunk_list *l, size_t most, pk_each_fn each,
                         void *arg) {
    const pk_model *m = a->m;
    if (a->ane_cap < most) {
        for (int k = 0; k < 4; k++) {
            free(a->ane_feat[k]);
            free(a->ane_x[k]);
            a->ane_feat[k] = a->ane_x[k] = NULL;
        }
        a->ane_cap = most;
    }
    const size_t Tc = pk_gigaam_enc_frames((uint32_t)a->ane_cap);
    for (int k = 0; k < 2; k++) {
        if (!a->ane_feat[k])
            a->ane_feat[k] = malloc(a->ane_cap * m->n_mels * sizeof(float));
        if (!a->ane_x[k])
            a->ane_x[k] = malloc(Tc * m->d_model * sizeof(float));
        if (!a->ane_feat[k] || !a->ane_x[k])
            return -1;
    }
    qnn_call call[2] = { { .a = a, .slot = 0 }, { .a = a, .slot = 1 } };
    pk_os_throttle was = pk_os_unthrottle();
    pk_seg c;
    int more = chunk_get(l, 0, a->pool, &c);
    size_t sent = 0;
    if (more == 1)
        ga_qnn_send(a, x, &c, &call[sent++ % 2]);
    int rc = more < 0 ? -1 : 0;
    for (size_t i = 0; i < sent && rc == 0; i++) {
        qnn_call *k = &call[i % 2];
        ga_qnn_wait(k);
        /* the NPU is free: chunk i + 1's call goes out before chunk i's
         * search starts */
        if (more == 1 && (more = chunk_get(l, i + 1, a->pool, &c)) == 1)
            ga_qnn_send(a, x, &c, &call[sent++ % 2]);
        const pk_ftok *toks;
        const long nt = ga_qnn_take(a, k, &toks);
        rc = nt < 0 || more < 0 ? -1 : each(arg, i, toks, nt, NULL);
    }
    /* a call still out holds its slot's buffers */
    for (int k = 0; k < 2; k++)
        ga_qnn_wait(&call[k]);
    pk_os_rethrottle(was);
    return rc;
}
#endif

#ifdef PK_ANE
/* A chunk's call to the Neural Engine, in a slot of its own */
typedef struct {
    pk_asr *a;
    int slot, cpu;                   /* cpu: longer than the Core ML model takes */
    uint32_t T0;
    long Te;
    dispatch_semaphore_t done;
} ane_call;

static void ane_call_run(void *arg) {
    ane_call *k = arg;
    const uint32_t Te = pk_ane_encode_in(k->a->ane, k->slot, k->a->ane_feat[k->slot], k->T0,
                                         k->a->ane_x[k->slot]);
    k->Te = Te ? (long)Te : -1;
    dispatch_semaphore_signal(k->done);
}

/* chunk j's features on this thread, and its call sent off; Te -1 where
 * its samples cannot be read */
static void ane_send(pk_asr *a, const pk_audio *x, const pk_seg *c, ane_call *k) {
    const size_t n = (size_t)(c->end - c->start);
    k->T0 = (uint32_t)pk_mel_frames(a->m, n);
    k->cpu = k->T0 > pk_ane_frames(a->ane);
    const int unread = !k->cpu && k->T0 && (n > a->pcm_cap || pk_audio_read(x, c->start, a->pcm, n));
    if (k->T0 == 0 || k->cpu || unread) {
        k->Te = unread ? -1 : 0;
        dispatch_semaphore_signal(k->done);
        return;
    }
    PROF(PK_P_MEL, pk_mel(a, a->pcm, n));
    memcpy(a->ane_feat[k->slot], a->feat, (size_t)k->T0 * a->m->n_mels * sizeof(float));
    dispatch_async_f(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), k, ane_call_run);
}

/* chunk j's call waited for, and its encoder frames through the joint's
 * encoder half into f, on this thread, in order; its frames, -1 if not */
static long ane_take(pk_asr *a, const pk_audio *x, const pk_seg *c, ane_call *k, float *f) {
    dispatch_semaphore_wait(k->done, DISPATCH_TIME_FOREVER);
    if (k->cpu)
        return encode_at(a, x, c, f);
    if (k->Te > 0) {
        memcpy(a->x, a->ane_x[k->slot], (size_t)k->Te * a->m->d_model * sizeof(float));
        PROF(PK_P_DEC, pk_joint_frames(a, (uint32_t)k->Te, f));
    }
    return k->Te;
}

/* The chunk after the `sent` already sent, asked of the list and its call
 * sent off in the slot the chunk depth before it has left: 1, 0 where the
 * list has no more, or -1 where its source fails */
static int ane_next(pk_asr *a, const pk_audio *x, const chunk_list *l, pk_seg *c, ane_call *call,
                    int depth, size_t *sent) {
    const size_t k = *sent % (size_t)depth;
    const int has = chunk_get(l, *sent, a->pool, &c[k]);
    if (has == 1) {
        ane_send(a, x, &c[k], &call[k]);
        ++*sent;
    }
    return has;
}

/* A run's chunks with depth of the Neural Engine's calls in flight: a
 * chip of two Neural Engines (the M5 Ultra's H11ANE and H11ANE1) runs two
 * chunks' at once, where one call at a time left the second idle; AliceBench
 * v2 on it as separate processes, 1 380x, 2 756x, 3 842x, 4 868x
 * (libpiquito, 2026-11-02). Each chunk's features are made here and its
 * call sent off; the joint and the search take the chunks in order, as the
 * one-at-a-time path does, the search beside the next chunk's joint, so the
 * tokens are that path's.
 *
 * Of a source, chunk i + depth is asked for while chunk i is searched, and
 * the source may wait for it: a recording still being read has chunk i's
 * tokens once it has been heard depth chunks past it, where the
 * one-at-a-time path needs one. The source hears the recording on this
 * thread while the calls before are out. */
static int ane_chunks(pk_asr *a, const pk_audio *x, const chunk_list *l, size_t most, int depth,
                      pk_each_fn each, void *arg) {
    const pk_model *m = a->m;
    /* each slot's buffers, for the longest chunk yet: kept on pk_asr */
    if (a->ane_cap < most) {
        for (int k = 0; k < 4; k++) {
            free(a->ane_feat[k]);
            free(a->ane_x[k]);
            a->ane_feat[k] = a->ane_x[k] = NULL;
        }
        a->ane_cap = most;
    }
    size_t Tc = a->ane_cap;
    for (int i = 0; i < 3; i++)
        Tc = (Tc + 1) / 2;
    for (int k = 0; k < depth; k++) {
        if (!a->ane_feat[k])
            a->ane_feat[k] = malloc(a->ane_cap * m->n_mels * sizeof(float));
        if (!a->ane_x[k])
            a->ane_x[k] = malloc(Tc * m->d_model * sizeof(float));
        if (!a->ane_feat[k] || !a->ane_x[k])
            return -1;
    }
    ane_call call[4];
    pk_seg c[4];                     /* slot k's chunk, from its send to its take */
    for (int k = 0; k < depth; k++)
        call[k] = (ane_call){ a, k, 0, 0, 0, dispatch_semaphore_create(0) };
    pk_os_throttle was = pk_os_unthrottle();
    /* chunks [i, sent) are out; while the list has more, depth of them */
    size_t sent = 0, i = 0;
    int more = 1;
    while (more == 1 && sent < (size_t)depth)
        more = ane_next(a, x, l, c, call, depth, &sent);
    long Te = sent ? ane_take(a, x, &c[0], &call[0], a->fproj[0]) : 0;
    int rc = more < 0 || Te < 0 ? -1 : 0;
    for (; i < sent && rc == 0; i++) {
        const float *f = a->fproj[i % 2];
        const size_t k = (i + 1) % (size_t)depth;
        long nt;
        if (i + 1 < sent) {
            search_job s = { a, (uint32_t)Te, f, 0 };
            pk_pool_aside(a->pool, search_aside, &s);
            /* chunk i's slot is free: chunk i + depth's call goes out */
            if (more == 1)
                more = ane_next(a, x, l, c, call, depth, &sent);
            Te = ane_take(a, x, &c[k], &call[k], a->fproj[(i + 1) % 2]);
            PROF(PK_P_DEC, pk_pool_join(a->pool));
            nt = s.n;
        } else {
            PROF(PK_P_DEC, nt = pk_decode(a, (uint32_t)Te, f, 1));
        }
        if (nt < 0 || more < 0)
            rc = -1;
        else
            rc = each(arg, i, a->toks, nt, a->fproj[i % 2]);
        if (rc == 0 && Te < 0)
            rc = -1;
    }
    /* the calls still out, which hold their slots' buffers, waited for */
    for (size_t j = i + 1; j < sent; j++)
        dispatch_semaphore_wait(call[j % (size_t)depth].done, DISPATCH_TIME_FOREVER);
    for (int k = 0; k < depth; k++)
        dispatch_release(call[k].done);
    pk_os_rethrottle(was);
    return rc;
}

/* GigaAM's chunk call: its language input with it, and the CPU's encoder
 * where Core ML fails it (cpu), as pk_gigaam_run falls back */
static void ga_call_run(void *arg) {
    ane_call *k = arg;
    const uint32_t Te = pk_ane_encode_cond(k->a->ane, k->slot, k->a->ane_feat[k->slot], k->T0,
                                           pk_gigaam_cond(k->a->ga), k->a->ane_x[k->slot]);
    k->Te = (long)Te;
    k->cpu = !Te;
    dispatch_semaphore_signal(k->done);
}

/* chunk c's features into its slot on this thread, and its call sent off;
 * Te -1 where its samples cannot be read, cpu where it is longer than the
 * Core ML model takes */
static void ga_ane_send(pk_asr *a, const pk_audio *x, const pk_seg *c, ane_call *k) {
    const size_t n = (size_t)(c->end - c->start);
    k->T0 = (uint32_t)pk_gigaam_mel_frames(a->m, n);
    k->cpu = k->T0 > pk_ane_frames(a->ane);
    k->Te = 0;
    if (k->T0 && (n > a->pcm_cap || pk_audio_read(x, c->start, a->pcm, n)
                  || pk_gigaam_mel(a->ga, a->pcm, n, a->ane_feat[k->slot]) != (long)k->T0))
        k->Te = -1;
    if (k->T0 == 0 || k->Te < 0 || k->cpu) {
        dispatch_semaphore_signal(k->done);
        return;
    }
    dispatch_async_f(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), k, ga_call_run);
}

/* chunk k's call waited for, and its tokens searched on this thread: their
 * count, -1 if not */
static long ga_ane_take(pk_asr *a, ane_call *k, const pk_ftok **toks) {
    dispatch_semaphore_wait(k->done, DISPATCH_TIME_FOREVER);
    *toks = NULL;
    if (k->Te < 0 || k->T0 == 0)
        return k->Te;
    long Te = k->Te;
    if (k->cpu)
        Te = pk_gigaam_encode_cpu(a->ga, a->ane_feat[k->slot], k->T0, a->ane_x[k->slot]);
    if (Te <= 0)
        return Te;
    PROF(PK_P_DEC, Te = pk_gigaam_decode_enc(a->ga, a->ane_x[k->slot], (uint32_t)Te, toks));
    return Te;
}

/* GigaAM's chunks with depth of the Neural Engine's calls in flight, as
 * ane_chunks has Parakeet's: chunk i's tokens searched on this thread
 * while chunk i + 1's encoder runs, then chunk i + depth's features made
 * and its call sent into the slot chunk i left. The chunks are taken in
 * order, so the tokens are pk_gigaam_run's one at a time. */
static int ga_ane_chunks(pk_asr *a, const pk_audio *x, const chunk_list *l, size_t most, int depth,
                         pk_each_fn each, void *arg) {
    const pk_model *m = a->m;
    if (a->ane_cap < most) {
        for (int k = 0; k < 4; k++) {
            free(a->ane_feat[k]);
            free(a->ane_x[k]);
            a->ane_feat[k] = a->ane_x[k] = NULL;
        }
        a->ane_cap = most;
    }
    const size_t Tc = pk_gigaam_enc_frames((uint32_t)a->ane_cap);
    for (int k = 0; k < depth; k++) {
        if (!a->ane_feat[k])
            a->ane_feat[k] = malloc(a->ane_cap * m->n_mels * sizeof(float));
        if (!a->ane_x[k])
            a->ane_x[k] = malloc(Tc * m->d_model * sizeof(float));
        if (!a->ane_feat[k] || !a->ane_x[k])
            return -1;
    }
    ane_call call[4];
    for (int k = 0; k < depth; k++)
        call[k] = (ane_call){ a, k, 0, 0, 0, dispatch_semaphore_create(0) };
    pk_os_throttle was = pk_os_unthrottle();
    pk_seg c;
    size_t sent = 0, i = 0;
    int more = 1;
    while (more == 1 && sent < (size_t)depth)
        if ((more = chunk_get(l, sent, a->pool, &c)) == 1)
            ga_ane_send(a, x, &c, &call[sent++ % (size_t)depth]);
    int rc = more < 0 ? -1 : 0;
    for (; i < sent && rc == 0; i++) {
        const pk_ftok *toks;
        const long nt = ga_ane_take(a, &call[i % (size_t)depth], &toks);
        /* chunk i's slot is free: chunk i + depth's call goes out */
        if (nt >= 0 && more == 1 && (more = chunk_get(l, sent, a->pool, &c)) == 1)
            ga_ane_send(a, x, &c, &call[sent++ % (size_t)depth]);
        rc = nt < 0 || more < 0 ? -1 : each(arg, i, toks, nt, NULL);
    }
    /* the calls still out, which hold their slots' buffers, waited for */
    for (size_t j = i; j < sent; j++)
        dispatch_semaphore_wait(call[j % (size_t)depth].done, DISPATCH_TIME_FOREVER);
    for (int k = 0; k < depth; k++)
        dispatch_release(call[k].done);
    pk_os_rethrottle(was);
    return rc;
}
#endif

/* pk_asr_run_chunks' fn as an each: each chunk with its place and the
 * run's progress */
typedef struct {
    pk_chunk_fn fn;
    void *arg;
    const pk_model *m;
    const pk_seg *c;
    size_t n;
    int64_t done, total;
    pk_asr *a;
} plain_each;

static int plain(void *arg, size_t i, const pk_ftok *t, long nt, float *spare) {
    (void)spare;
    plain_each *p = arg;
    p->done += p->c[i].end - p->c[i].start;
    pk_chunk_out out = { i, p->n, p->c[i], { 0 }, 0, p->done, p->total, 0, NULL, 0 };
    if (pk_heard_of(p->m, pk_heard_language(p->a, nt), t, nt, NULL, &p->a->heard, &out.heard))
        return -1;
    return p->fn(p->arg, &out) ? 1 : 0;
}

int pk_asr_run_chunks(pk_asr *a, const pk_audio *x, const pk_seg *c, size_t n, const pk_ask *ask,
                      pk_chunk_fn fn, void *arg) {
    if (pk_asr_set_ask(a, ask))
        return -1;
    plain_each p = { fn, arg, a->m, c, n, 0, 0, a };
    for (size_t i = 0; i < n; i++)
        p.total += c[i].end - c[i].start;
    pk_turns t;
    pk_audio y;
    if (pk_audio_turns(&t, x, &y))
        return -1;
    const int rc = pk_run_chunks_with(a, &y, c, n, plain, &p);
    pk_audio_turns_free(&t);
    return rc;
}

long pk_retry_run(pk_asr *a, const float *x, size_t n, float *spare, const pk_ftok **toks) {
    if (a->co) {
        if (a->co->gpu_pool)
            pk_pool_join(a->co->gpu_pool);
        return co_run(a, x, n, toks);
    }
    if (a->ga) {
        pk_os_throttle was = pk_os_unthrottle();
        const long nt = ga_run_one(a, x, n, toks);
        pk_os_rethrottle(was);
        return nt;
    }
    const long Te = encode(a, x, n, spare);
    const long nt = Te < 0 ? -1 : pk_decode(a, (uint32_t)Te, spare, 1);
    *toks = a->toks;
    return nt;
}

const char *pk_backend(void) { return pk_k_name(); }

const char *pk_version(void) { return PIQUITO_VERSION; }

/* The compiler's own words for itself; Apple's clang names a version of its
 * own, unlike the LLVM one it comes from. */
const char *pk_compiler(void) {
#if defined(__apple_build_version__)
    return "Apple clang " __clang_version__;
#elif defined(__clang__)
    return "clang " __clang_version__;
#elif defined(__GNUC__)
    return "gcc " __VERSION__;
#else
    return "an unknown compiler";
#endif
}

/* ------------------------------------------------------------- recording --- */

static int floats_read(void *arg, int64_t at, float *out, size_t count) {
    memcpy(out, (const float *)arg + at, count * sizeof *out);
    return 0;
}

pk_audio pk_audio_floats(const float *x, size_t n) {
    return (pk_audio){ (int64_t)n, floats_read, (void *)x, NULL };
}

int pk_audio_read(const pk_audio *x, int64_t at, float *out, size_t n) {
    if (at < 0 || at > x->n || (uint64_t)(x->n - at) < n)
        return -1;
    return n == 0 || x->read(x->arg, at, out, n) == 0 ? 0 : -1;
}

static int turns_read(void *arg, int64_t at, float *out, size_t count) {
    pk_turns *t = arg;
    pk_lock_take(t->lock);
    const int rc = t->x.read(t->x.arg, at, out, count);
    pk_lock_give(t->lock);
    return rc;
}

int pk_audio_turns(pk_turns *t, const pk_audio *x, pk_audio *out) {
    t->x = *x;
    if (!(t->lock = pk_lock_new()))
        return -1;
    *out = (pk_audio){ x->n, turns_read, t, NULL };
    return 0;
}

void pk_audio_turns_free(pk_turns *t) { pk_lock_free(t->lock); }

/* ---------------------------------------------------------------- chunks --- */

/* Silence kept on the far side of a speech chunk's first and last segment,
 * at most: what lies further from the speech is a gap's. */
#define PK_CHUNK_PAD 16000

/* A gap between speech chunks is transcribed too, since Silero hears voices
 * rather than words: singing, and speech over music, are not speech to it.
 * But not in a piece shorter than PK_GAP_MIN, where the recognizer makes
 * words of anything: of 28 one-second pieces of instrumental music, v2
 * heard "Yeah." or the like in 27, and from 3 s up in none (AGENT_NOTES.md,
 * "Between the speech"). Nor in a silent piece, which holds nothing to hear. */
#define PK_GAP_MIN    48000      /* 3 s */
/* A shorter piece heard on into speech is one too, from PK_GAP_SHORT up:
 * under it no word fits (test.wav at 30.72 s has a 16-sample gap) */
#define PK_GAP_SHORT  16000      /* 1 s */
/* a 32 ms frame with a mean square under this is silent: 50 dB below full
 * scale, 18 dB under the quietest of 42 pieces of that music at its loudest */
#define PK_GAP_SILENT 1e-5

/* Samples of a gap read at a time, whole frames: 128 KB */
#define PK_GAP_READ (64 * PK_VAD_SAMPLES)

/* 1 if no 32 ms frame of x[at, at + n) is louder than PK_GAP_SILENT, else
 * 0, or -1 if a read fails; read PK_GAP_READ at a time into buf. A sample
 * that is not finite is read as 0, as pk_asr_run reads it. */
static int silent(const pk_audio *x, int64_t at, int64_t n, float *buf) {
    for (int64_t i = 0; i < n; i += PK_GAP_READ) {
        const int64_t got = n - i < PK_GAP_READ ? n - i : PK_GAP_READ;
        if (pk_audio_read(x, at + i, buf, (size_t)got))
            return -1;
        for (int64_t f = 0; f < got; f += PK_VAD_SAMPLES) {
            int64_t len = got - f < PK_VAD_SAMPLES ? got - f : PK_VAD_SAMPLES;
            double ss = 0;
            for (int64_t j = 0; j < len; j++) {
                double v = isfinite(buf[f + j]) ? buf[f + j] : 0;
                ss += v * v;
            }
            if (ss > PK_GAP_SILENT * (double)len)
                return 0;
        }
    }
    return 1;
}

/* The pieces of the gap [a, b): the fewest of at most max_len, all of a
 * length; with ctx, of at most max_len - ctx, room left past each for it. */
int64_t pk_gap_pieces(int64_t a, int64_t b, int64_t max_len, int64_t ctx) {
    const int64_t len = max_len - ctx;
    return b > a ? (b - a + len - 1) / len : 0;
}

/* The gap [a, b) as chunks from out[*k] on: its pieces but those shorter
 * than PK_GAP_MIN or silent. Silero cannot say where a gap's words are, so
 * its cuts fall where they fall, in a word as often as not. With ctx, each
 * piece is heard ctx past its cut, up to lim (the end of the next speech
 * chunk's window, or of the recording), as a speech chunk is at a short
 * pause; and a piece of PK_GAP_SHORT to PK_GAP_MIN is a chunk where it is
 * audible and has the whole ctx past it to hear: on its own it would be
 * made words of, heard on into speech it is not (AGENT_NOTES.md, "Between the
 * speech"). 0, or -1 if a read fails or memory runs out. */
int pk_gap_chunks(const pk_audio *x, int64_t a, int64_t b, int64_t max_len, int64_t ctx, int64_t lim,
                  pk_seg *out, pk_seg *win, size_t *k) {
    const int64_t m = pk_gap_pieces(a, b, max_len, ctx);
    float *buf = m ? malloc(PK_GAP_READ * sizeof *buf) : NULL;
    if (m && !buf)
        return -1;
    int rc = 0;
    for (int64_t i = 0; i < m && rc == 0; i++) {
        int64_t pa = a + (b - a) * i / m, pb = a + (b - a) * (i + 1) / m;
        const int heard = pb - pa >= PK_GAP_MIN || (ctx && pb - pa >= PK_GAP_SHORT && pb + ctx <= lim);
        const int quiet = heard ? silent(x, pa, pb - pa, buf) : 1;
        if (quiet < 0)
            rc = -1;
        else if (!quiet) {
            out[*k].start = pa;
            out[*k].end = pb;
            if (win) {
                win[*k] = out[*k];
                win[*k].end = pb + ctx < lim ? pb + ctx : lim;
            }
            (*k)++;
        }
    }
    free(buf);
    return rc;
}

/* The speech chunk that opens with segment i of s[0, n), sorted: from half
 * way into the silence before it to the last segment that fits, with what
 * it hears past that one's cut, ctx where the silence after it is under
 * pause. `total` is the recording's length where it has ended; where it has
 * not, the samples of it there are so far, and `peek` the start of segment
 * n where that much of it is known, or -1. Returns 1 with the chunk in *c,
 * what it is heard in in *w and its last segment in *last; or 0, of a
 * recording that has not ended, where the chunk depends on what is still to
 * come: a segment not yet whole that may fit, or the recording's end. */
int pk_chunk_at(const pk_seg *s, size_t n, int64_t peek, int ended, int64_t total, size_t i,
                int64_t max_len, int64_t ctx, int64_t pause, pk_seg *c, pk_seg *w, size_t *last_out) {
    const size_t starts = n + (peek >= 0);      /* segments whose start is known */
    /* the chunk opens half way into the silence before segment i */
    int64_t gap0 = i ? s[i].start - s[i - 1].end : s[i].start;
    int64_t lead = s[i].start - (gap0 / 2 < PK_CHUNK_PAD ? gap0 / 2 : PK_CHUNK_PAD);
    /* and ends with the last segment that fits, with what it hears
     * past that one's cut: ctx where the silence after it is short */
    size_t last = i, j = i;
    int64_t trail = 0, past = 0;
    for (; j < n; j++) {
        if (j + 1 >= starts && !ended)
            return 0;
        int64_t gap = j + 1 < starts ? (j + 1 < n ? s[j + 1].start : peek) - s[j].end : total - s[j].end;
        int64_t t = s[j].end + (gap / 2 < PK_CHUNK_PAD ? gap / 2 : PK_CHUNK_PAD);
        if (j > i && t - lead > max_len)
            break;
        int64_t pj = 0;
        if (j + 1 < starts && gap < pause) {
            if (!ended && total - t < ctx)
                return 0;
            pj = total - t < ctx ? total - t : ctx;
        }
        if (j == i || t - lead + pj <= max_len) {
            last = j;
            trail = t;
            past = pj;
        }
    }
    if (j == n && !ended)                       /* the next segment may fit too */
        return 0;
    if (trail - lead > max_len) {               /* one segment, too long with its silence */
        lead = s[i].end - max_len > lead ? s[i].end - max_len : lead;
        trail = lead + max_len < trail ? lead + max_len : trail;
    }
    if (trail - lead + past > max_len)          /* no room for it */
        past = 0;
    c->start = lead;
    c->end = trail;
    *w = *c;
    w->end += past;
    *last_out = last;
    return 1;
}

long pk_chunks(const pk_audio *x, const pk_seg *s, size_t n, int64_t max_len, pk_seg *out) {
    return pk_chunks_past(x, s, n, max_len, 0, 0, out, NULL);
}

long pk_chunks_past(const pk_audio *x, const pk_seg *s, size_t n, int64_t max_len, int64_t ctx,
                    int64_t pause, pk_seg *out, pk_seg *win) {
    const int64_t total = x->n;
    if (total <= max_len && n) {
        out[0].start = 0;
        out[0].end = total;
        if (win)
            win[0] = out[0];
        return 1;
    }
    size_t k = 0;
    int64_t done = 0;                           /* the end of the last speech chunk */
    for (size_t i = 0; i < n;) {
        pk_seg c, w;
        size_t last;
        pk_chunk_at(s, n, -1, 1, total, i, max_len, ctx, pause, &c, &w, &last);
        if (pk_gap_chunks(x, done, c.start, max_len, ctx, w.end, out, win, &k))
            return -1;
        out[k] = c;
        if (win)
            win[k] = w;
        k++;
        done = c.end;
        i = last + 1;
    }
    return pk_gap_chunks(x, done, total, max_len, ctx, total, out, win, &k) ? -1 : (long)k;
}
