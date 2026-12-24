/* GPU accelerator dispatch facade: CUDA Driver API on NVIDIA sm_80+, Metal 4
 * on Apple Silicon (targeting Apple10+ GPU Neural Accelerators), Vulkan on any
 * other GPU or where CUDA/Metal do not take it, and quietly the CPU where none
 * opens (pk_gpu_probe).
 * Always compiled into libpiquito so callers can query pk_gpu_describe() on
 * every platform, including CUDA=0 VULKAN=0 METAL=0 builds. */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "gpu.h"
#include "env.h"
#include "kernels.h"
#include "os.h"
#include "piquito.h"
#include "pool.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef PK_CUDA
#include "cu_internal.h"
#endif
#ifdef PK_METAL
#include "mtl_internal.h"
#endif
#ifdef PK_VULKAN
#include "vk_internal.h"
#endif

enum {
    PK_GPU_BE_CUDA   = 1,
    PK_GPU_BE_VULKAN = 2,
    PK_GPU_BE_METAL  = 3
};

/* Each call into CUDA that can reach the driver is bracketed by pk_cu_enter
 * and pk_cu_leave, so that the caller's own CUDA context, if it has one, is
 * current again when it returns (cu_device.c, pk_cu_bind). The info calls
 * only read what the open recorded. */

struct pk_gpu_asr    { int be; void *impl; };
struct pk_gpu_diar   { int be; void *impl; };
struct pk_gpu_cohere { int be; void *impl; };
struct pk_gpu_qwen   { int be; void *impl; };
struct pk_gpu_gigaam { int be; void *impl; };

#if defined(PK_CUDA) || defined(PK_VULKAN) || defined(PK_METAL)
/* ---------------------------------------------------------- CPU baseline --- */

static double thread_cpu_now(void) {
#if !defined(_WIN32) && defined(CLOCK_THREAD_CPUTIME_ID)
    struct timespec ts;
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0)
        return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
#endif
    return pk_os_now();
}

typedef struct {
    const int8_t *w;
    const float  *ws;
    const pk_act *act;
    uint32_t      R_tot, R_sl, K;
    double       *best_dt;
} cpu_probe_job;

/* Load-resilient CPU GEMM probe: each thread runs 6 short micro-GEMMs across
 * cycling 256-row slices of a 16 MB weight buffer (so large-L2 cores stream
 * from L3/DRAM like real model layers) and keeps the fastest unpreempted
 * iteration (timed with CLOCK_THREAD_CPUTIME_ID on POSIX, monotonic wall clock
 * on Windows). Summing per-thread rates measures true all-core throughput even
 * when competing processes saturate 100% of CPU cores. */
static void cpu_probe_item(void *arg, int i, int th) {
    (void)th;
    cpu_probe_job *j = arg;
    const uint32_t slices = j->R_tot / j->R_sl;
    float *o = malloc((size_t)j->act->T * j->R_sl * sizeof(float));
    if (!o) return;
    double best = 1e30;
    double w_start = pk_os_now();
    /* Run at least 6 iterations and >= 15 ms so idle CPPC / DVFS governors
     * (e.g. amd-pstate, Intel HWP) ramp out of deep idle before we record peak rate. */
    for (int r = 0; r < 32; r++) {
        const uint32_t r0 = (((uint32_t)i * 7u + (uint32_t)r * 13u) % slices) * j->R_sl;
        double t0 = thread_cpu_now();
        pk_k_gemm_q8(o, j->R_sl, j->w + (size_t)r0 * j->K, j->ws + r0, NULL, j->R_sl, j->act, 0);
        double dt = thread_cpu_now() - t0;
        if (r > 0 && dt < best) best = dt;
        if (r >= 5 && (pk_os_now() - w_start) >= 0.015) break;
    }
    j->best_dt[i] = best;
    free(o);
}

static double measure_cpu_gmac(void) {
    const uint32_t R_tot = 16384u, R_sl = 256u, K = 1024u, T = 128u, nb = K / 32u;
    int nth = pk_os_cores();
    if (nth < 1) nth = 1;
    int8_t *w  = calloc((size_t)R_tot * K, 1);
    float  *ws = calloc(R_tot, sizeof(float));
    int8_t *aq = calloc((size_t)T * K, 1);
    float  *ad = calloc((size_t)T * nb, sizeof(float));
    double *best_dt = calloc((size_t)nth, sizeof(double));
    if (!w || !ws || !aq || !ad || !best_dt) {
        free(w); free(ws); free(aq); free(ad); free(best_dt);
        return 0.0;
    }
    for (size_t i = 0; i < (size_t)R_tot * K; i += 64u) w[i] = (int8_t)((i * 37u) % 251u - 125);
    for (uint32_t i = 0; i < R_tot; i++) ws[i] = 0.004f;
    for (size_t i = 0; i < (size_t)T * K; i++) aq[i] = (int8_t)((i * 53u) % 251u - 125);
    for (size_t i = 0; i < (size_t)T * nb; i++) ad[i] = 0.01f;

    pk_pool *pool = pk_pool_new(nth);
    pk_act act = { aq, ad, K, 32u, T };
    cpu_probe_job j = { w, ws, &act, R_tot, R_sl, K, best_dt };

    pk_os_throttle was = pk_os_unthrottle();
    if (pool) pk_pool_run(pool, cpu_probe_item, &j, nth);
    else      cpu_probe_item(&j, 0, 0);
    pk_os_rethrottle(was);

    double gmac_one = (double)R_sl * K * T * 1e-9;
    double total_gmac = 0.0;
    int ran = pool ? nth : 1;
    for (int i = 0; i < ran; i++) {
        if (best_dt[i] > 1e-9 && best_dt[i] < 1e20)
            total_gmac += gmac_one / best_dt[i];
    }
    pk_pool_free(pool);
    free(w); free(ws); free(aq); free(ad); free(best_dt);
    return total_gmac;
}

/* The CPU's figure that a GPU's probe races, measured once for a process,
 * so that CUDA and Vulkan compare against the same one. 0 where it could not
 * be measured, which no probe takes for a GPU's win. Two probes at once may
 * both measure; either figure is the CPU's. */
double pk_gpu_cpu_gmac(void) {
    static _Atomic double measured;
    double g = atomic_load(&measured);
    if (g <= 0.0) {
        g = measure_cpu_gmac();
        if (g > 0.0)
            atomic_store(&measured, g);
    }
    return g;
}
#endif

#if defined(PK_CUDA) || defined(PK_VULKAN) || defined(PK_METAL)
static int env_off(pk_gpu_info *out) {
    if (pk_env_int("PIQUITO_GPU", 1) != 0)
        return 0;
    if (out) {
        out->status = PK_GPU_OFF;
        snprintf(out->reason, sizeof out->reason, "off: PIQUITO_GPU=0");
    }
    return 1;
}
#endif

#if defined(PK_CUDA) || defined(PK_VULKAN) || defined(PK_METAL)
/* What a caller is told when no API opened: the first that saw a GPU, for it
 * was the one to decline it, else the last asked. CUDA is asked first and
 * names no device on a PC without NVIDIA's, where "libcuda.so.1 not found"
 * would send its owner after the wrong driver: Vulkan is what serves any
 * other GPU, and its word is the useful one. */
static void record_decline(pk_gpu_info *best, int *have_best, const pk_gpu_info *cand) {
    if (!*have_best || !best->device[0]) {
        *best = *cand;
        *have_best = 1;
    }
}
#endif

void pk_gpu_probe(pk_gpu_info *out) {
    if (!out)
        return;
    memset(out, 0, sizeof *out);
#if defined(PK_CUDA) || defined(PK_VULKAN) || defined(PK_METAL)
    if (env_off(out))
        return;
    pk_gpu_info declined;
    memset(&declined, 0, sizeof declined);
    int have_declined = 0;
#ifdef PK_CUDA
    {
        pk_gpu_info ci;
        memset(&ci, 0, sizeof ci);
        /* lost and still to be reopened: the next open is CUDA's again */
        pk_cu_enter();
        const int again = pk_cu_probe(&ci);
        pk_cu_leave();
        if (again || ci.status == PK_GPU_ACTIVE) {
            *out = ci;
#ifdef PK_VULKAN
            /* CUDA takes the GPU but not every model on it (an unlisted unified
             * GPU's recognizers): the opens then try Vulkan for that model, so
             * what Vulkan would take is the machine's answer too */
            if (!again && (!ci.asr || !ci.diar)) {
                pk_gpu_info vi;
                memset(&vi, 0, sizeof vi);
                pk_vk_probe(&vi);
                if (vi.status == PK_GPU_ACTIVE && ((vi.asr && !ci.asr) || (vi.diar && !ci.diar))) {
                    const size_t n = strlen(out->reason);
                    snprintf(out->reason + n, sizeof out->reason - n, "; %s on Vulkan",
                             vi.asr && !ci.asr ? (vi.diar && !ci.diar ? "the recognizers and the diarizer" : "the recognizers")
                                               : "the diarizer");
                    out->asr |= vi.asr;
                    out->diar |= vi.diar;
                }
            }
#endif
            return;
        }
        record_decline(&declined, &have_declined, &ci);
    }
#endif
#ifdef PK_METAL
    {
        pk_gpu_info mi;
        memset(&mi, 0, sizeof mi);
        const int again = pk_mtl_probe(&mi);
        if (again || mi.status == PK_GPU_ACTIVE) {
            *out = mi;
            return;
        }
        record_decline(&declined, &have_declined, &mi);
    }
#endif
#ifdef PK_VULKAN
    {
        pk_gpu_info vi;
        memset(&vi, 0, sizeof vi);
        pk_vk_probe(&vi);
        if (vi.status == PK_GPU_ACTIVE) {
            *out = vi;
            return;
        }
        record_decline(&declined, &have_declined, &vi);
    }
#endif
    if (have_declined)
        *out = declined;
#else
    out->status = PK_GPU_OFF;
    snprintf(out->reason, sizeof out->reason, "built without GPU support");
#endif
}

void pk_gpu_describe(pk_gpu_info *out) { pk_gpu_probe(out); }

int pk_gpu_asr_probe(pk_gpu_info *out, uint64_t *vram_out) {
    if (out)
        memset(out, 0, sizeof *out);
    if (vram_out)
        *vram_out = 0;
#if defined(PK_CUDA) || defined(PK_VULKAN) || defined(PK_METAL)
    if (env_off(out))
        return 0;
    pk_gpu_info declined;
    memset(&declined, 0, sizeof declined);
    int have_declined = 0;
#ifdef PK_CUDA
    {
        pk_gpu_info ci;
        memset(&ci, 0, sizeof ci);
        pk_cu_enter();
        pk_cu_ctx *cc = pk_cu_acquire(0, &ci);
        uint64_t cv = (cc && ci.status == PK_GPU_ACTIVE && ci.asr) ? pk_cu_avail_bytes(cc) : 0;
        pk_cu_leave();
        if (cc && ci.status == PK_GPU_ACTIVE && ci.asr) {
            if (out)
                *out = ci;
            if (vram_out)
                *vram_out = cv;
            return 1;
        }
        record_decline(&declined, &have_declined, &ci);
    }
#endif
#ifdef PK_METAL
    {
        pk_gpu_info mi;
        memset(&mi, 0, sizeof mi);
        pk_mtl_ctx *mc = pk_mtl_acquire(0, &mi);
        if (mc && mi.status == PK_GPU_ACTIVE && mi.asr) {
            if (out)
                *out = mi;
            if (vram_out)
                *vram_out = pk_mtl_avail_bytes(mc);
            return 1;
        }
        record_decline(&declined, &have_declined, &mi);
    }
#endif
#ifdef PK_VULKAN
    {
        pk_gpu_info vi;
        memset(&vi, 0, sizeof vi);
        if (!pk_vk_asr_never(&vi)) {
            pk_vk_ctx *vc = pk_vk_acquire(PK_GPU_MODE_AUTO, &vi);
            if (vc && vi.status == PK_GPU_ACTIVE && vi.asr) {
                if (out)
                    *out = vi;
                if (vram_out)
                    *vram_out = pk_vk_avail_bytes(vc);
                return 1;
            }
        }
        record_decline(&declined, &have_declined, &vi);
    }
#endif
    if (out && have_declined)
        *out = declined;
#else
    if (out) {
        out->status = PK_GPU_OFF;
        snprintf(out->reason, sizeof out->reason, "built without GPU support");
    }
#endif
    return 0;
}

size_t pk_gpu_note(char *buf, size_t cap) {
    if (!buf || !cap) return 0;
    buf[0] = '\0';
#ifdef PK_VULKAN
    if (env_off(NULL)) return 0;
    return pk_vk_note(buf, cap);
#else
    return 0;
#endif
}

void pk_gpu_model_release(const pk_model *m) {
#ifdef PK_CUDA
    pk_cu_enter();
    pk_cu_model_release(m);
    pk_cu_leave();
#endif
#ifdef PK_METAL
    pk_mtl_model_release(m);
#endif
#ifdef PK_VULKAN
    pk_vk_model_release(m);
#endif
#if !defined(PK_CUDA) && !defined(PK_VULKAN) && !defined(PK_METAL)
    (void)m;
#endif
}

/* ----------------------------------------------------- Parakeet encoder --- */

pk_gpu_asr *pk_gpu_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (info_out) memset(info_out, 0, sizeof *info_out);
    if (mode == PK_GPU_MODE_OFF) {
        if (info_out) {
            info_out->status = PK_GPU_OFF;
            snprintf(info_out->reason, sizeof info_out->reason, "off: the caller's mode");
        }
        return NULL;
    }
#if defined(PK_CUDA) || defined(PK_VULKAN) || defined(PK_METAL)
    if (env_off(info_out))
        return NULL;
    pk_gpu_asr *g = malloc(sizeof *g);
    if (!g)
        return NULL;
    pk_gpu_info declined;
    memset(&declined, 0, sizeof declined);
    int have_declined = 0;
#ifdef PK_CUDA
    {
        pk_gpu_info ci;
        memset(&ci, 0, sizeof ci);
        pk_cu_enter();
        g->impl = pk_cu_asr_open(m, mode, &ci);
        pk_cu_leave();
        if (g->impl) {
            g->be = PK_GPU_BE_CUDA;
            if (info_out) *info_out = ci;
            return g;
        }
        record_decline(&declined, &have_declined, &ci);
    }
#endif
#ifdef PK_METAL
    {
        pk_gpu_info mi;
        memset(&mi, 0, sizeof mi);
        if ((g->impl = pk_mtl_asr_open(m, mode, &mi))) {
            g->be = PK_GPU_BE_METAL;
            if (info_out) *info_out = mi;
            return g;
        }
        record_decline(&declined, &have_declined, &mi);
    }
#endif
#ifdef PK_VULKAN
    {
        pk_gpu_info vi;
        memset(&vi, 0, sizeof vi);
        if ((g->impl = pk_vk_asr_open(m, mode, &vi))) {
            g->be = PK_GPU_BE_VULKAN;
            if (info_out) *info_out = vi;
            return g;
        }
        record_decline(&declined, &have_declined, &vi);
    }
#endif
    if (info_out && have_declined) *info_out = declined;
    free(g);
#else
    (void)m;
    if (info_out) {
        info_out->status = PK_GPU_OFF;
        snprintf(info_out->reason, sizeof info_out->reason, "built without GPU support");
    }
#endif
    return NULL;
}

void pk_gpu_asr_free(pk_gpu_asr *g) {
    if (!g) return;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        pk_cu_asr_free((pk_cu_asr *)g->impl);
        pk_cu_leave();
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) pk_mtl_asr_free((pk_mtl_asr *)g->impl);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) pk_vk_asr_free((pk_vk_asr *)g->impl);
#endif
    free(g);
}

int pk_gpu_asr_info(const pk_gpu_asr *g, pk_gpu_info *out) {
    if (!g) {
        if (out) pk_gpu_probe(out);
        return 0;
    }
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_asr_info((const pk_cu_asr *)g->impl, out);
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) return pk_mtl_asr_info((const pk_mtl_asr *)g->impl, out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_asr_info((const pk_vk_asr *)g->impl, out);
#endif
    return 0;
}

uint32_t pk_gpu_asr_encode(pk_gpu_asr *g, const float *feat, uint32_t T0, float *x_out) {
    if (!g) return 0;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const uint32_t r = pk_cu_asr_encode((pk_cu_asr *)g->impl, feat, T0, x_out);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) return pk_mtl_asr_encode((pk_mtl_asr *)g->impl, feat, T0, x_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_asr_encode((pk_vk_asr *)g->impl, feat, T0, x_out);
#endif
    (void)feat; (void)T0; (void)x_out;
    return 0;
}

int pk_gpu_asr_encode_batch(pk_gpu_asr *g, uint32_t B, const float *const *feats,
                            const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_asr_encode_batch((pk_cu_asr *)g->impl, B, feats, T0s, x_outs, T3_outs);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_asr_encode_batch((pk_mtl_asr *)g->impl, B, feats, T0s, x_outs, T3_outs);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_asr_encode_batch((pk_vk_asr *)g->impl, B, feats, T0s, x_outs, T3_outs);
#endif
    (void)B; (void)feats; (void)T0s; (void)x_outs; (void)T3_outs;
    return -1;
}

/* ----------------------------------------------------- Diarizer --- */

pk_gpu_diar *pk_gpu_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (info_out) memset(info_out, 0, sizeof *info_out);
    if (mode == PK_GPU_MODE_OFF) {
        if (info_out) {
            info_out->status = PK_GPU_OFF;
            snprintf(info_out->reason, sizeof info_out->reason, "off: the caller's mode");
        }
        return NULL;
    }
#if defined(PK_CUDA) || defined(PK_VULKAN) || defined(PK_METAL)
    if (env_off(info_out))
        return NULL;
    pk_gpu_diar *g = malloc(sizeof *g);
    if (!g)
        return NULL;
    pk_gpu_info declined;
    memset(&declined, 0, sizeof declined);
    int have_declined = 0;
#ifdef PK_CUDA
    {
        pk_gpu_info ci;
        memset(&ci, 0, sizeof ci);
        pk_cu_enter();
        g->impl = pk_cu_diar_open(m, mode, &ci);
        pk_cu_leave();
        if (g->impl) {
            g->be = PK_GPU_BE_CUDA;
            if (info_out) *info_out = ci;
            return g;
        }
        record_decline(&declined, &have_declined, &ci);
    }
#endif
#ifdef PK_METAL
    {
        pk_gpu_info mi;
        memset(&mi, 0, sizeof mi);
        if ((g->impl = pk_mtl_diar_open(m, mode, &mi))) {
            g->be = PK_GPU_BE_METAL;
            if (info_out) *info_out = mi;
            return g;
        }
        record_decline(&declined, &have_declined, &mi);
    }
#endif
#ifdef PK_VULKAN
    {
        pk_gpu_info vi;
        memset(&vi, 0, sizeof vi);
        if ((g->impl = pk_vk_diar_open(m, mode, &vi))) {
            g->be = PK_GPU_BE_VULKAN;
            if (info_out) *info_out = vi;
            return g;
        }
        record_decline(&declined, &have_declined, &vi);
    }
#endif
    if (info_out && have_declined) *info_out = declined;
    free(g);
#else
    (void)m;
    if (info_out) {
        info_out->status = PK_GPU_OFF;
        snprintf(info_out->reason, sizeof info_out->reason, "built without GPU support");
    }
#endif
    return NULL;
}

void pk_gpu_diar_free(pk_gpu_diar *g) {
    if (!g) return;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        pk_cu_diar_free((pk_cu_diar *)g->impl);
        pk_cu_leave();
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) pk_mtl_diar_free((pk_mtl_diar *)g->impl);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) pk_vk_diar_free((pk_vk_diar *)g->impl);
#endif
    free(g);
}

int pk_gpu_diar_info(const pk_gpu_diar *g, pk_gpu_info *out) {
    if (!g) {
        if (out) pk_gpu_probe(out);
        return 0;
    }
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_diar_info((const pk_cu_diar *)g->impl, out);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) return pk_mtl_diar_info((const pk_mtl_diar *)g->impl, out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_diar_info((const pk_vk_diar *)g->impl, out);
#endif
    return 0;
}

int pk_gpu_diar_step(pk_gpu_diar *g, const float *in, uint32_t T, float *prob_out) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_diar_step((pk_cu_diar *)g->impl, in, T, prob_out);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) return pk_mtl_diar_step((pk_mtl_diar *)g->impl, in, T, prob_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_diar_step((pk_vk_diar *)g->impl, in, T, prob_out);
#endif
    (void)in; (void)T; (void)prob_out;
    return -1;
}

/* ----------------------------------------------------- Cohere --- */

pk_gpu_cohere *pk_gpu_cohere_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (info_out) memset(info_out, 0, sizeof *info_out);
    if (mode == PK_GPU_MODE_OFF) {
        if (info_out) {
            info_out->status = PK_GPU_OFF;
            snprintf(info_out->reason, sizeof info_out->reason, "off: the caller's mode");
        }
        return NULL;
    }
#if defined(PK_CUDA) || defined(PK_VULKAN) || defined(PK_METAL)
    if (env_off(info_out))
        return NULL;
    pk_gpu_cohere *g = malloc(sizeof *g);
    if (!g)
        return NULL;
    pk_gpu_info declined;
    memset(&declined, 0, sizeof declined);
    int have_declined = 0;
#ifdef PK_CUDA
    {
        pk_gpu_info ci;
        memset(&ci, 0, sizeof ci);
        pk_cu_enter();
        g->impl = pk_cu_cohere_open(m, mode, &ci);
        pk_cu_leave();
        if (g->impl) {
            g->be = PK_GPU_BE_CUDA;
            if (info_out) *info_out = ci;
            return g;
        }
        record_decline(&declined, &have_declined, &ci);
    }
#endif
#ifdef PK_METAL
    {
        pk_gpu_info mi;
        memset(&mi, 0, sizeof mi);
        if ((g->impl = pk_mtl_cohere_open(m, mode, &mi))) {
            g->be = PK_GPU_BE_METAL;
            if (info_out) *info_out = mi;
            return g;
        }
        record_decline(&declined, &have_declined, &mi);
    }
#endif
#ifdef PK_VULKAN
    {
        pk_gpu_info vi;
        memset(&vi, 0, sizeof vi);
        if ((g->impl = pk_vk_cohere_open(m, mode, &vi))) {
            g->be = PK_GPU_BE_VULKAN;
            if (info_out) *info_out = vi;
            return g;
        }
        record_decline(&declined, &have_declined, &vi);
    }
#endif
    if (info_out && have_declined) *info_out = declined;
    free(g);
#else
    (void)m;
    if (info_out) {
        info_out->status = PK_GPU_OFF;
        snprintf(info_out->reason, sizeof info_out->reason, "built without GPU support");
    }
#endif
    return NULL;
}

void pk_gpu_cohere_free(pk_gpu_cohere *g) {
    if (!g) return;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        pk_cu_cohere_free((pk_cu_cohere *)g->impl);
        pk_cu_leave();
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) pk_mtl_cohere_free((pk_mtl_cohere *)g->impl);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) pk_vk_cohere_free((pk_vk_cohere *)g->impl);
#endif
    free(g);
}

int pk_gpu_cohere_info(const pk_gpu_cohere *g, pk_gpu_info *out) {
    if (!g) {
        if (out) pk_gpu_probe(out);
        return 0;
    }
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_cohere_info((const pk_cu_cohere *)g->impl, out);
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) return pk_mtl_cohere_info((const pk_mtl_cohere *)g->impl, out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_cohere_info((const pk_vk_cohere *)g->impl, out);
#endif
    return 0;
}

int pk_gpu_cohere_fast_cpu(const pk_gpu_cohere *g, int fast, int total) {
    if (!g) return 0;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_cohere_fast_cpu((const pk_cu_cohere *)g->impl, fast, total);
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) return pk_mtl_cohere_fast_cpu((const pk_mtl_cohere *)g->impl, fast, total);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_cohere_fast_cpu((const pk_vk_cohere *)g->impl, fast, total);
#endif
    (void)fast; (void)total;
    return 0;
}

uint32_t pk_gpu_cohere_encode(pk_gpu_cohere *g, const float *feat, uint32_t T0,
                              float *x_out, float *hc_out, float *hb_out) {
    if (!g) return 0;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const uint32_t r = pk_cu_cohere_encode((pk_cu_cohere *)g->impl, feat, T0, x_out, hc_out, hb_out);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_cohere_encode((pk_mtl_cohere *)g->impl, feat, T0, x_out, hc_out, hb_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_cohere_encode((pk_vk_cohere *)g->impl, feat, T0, x_out, hc_out, hb_out);
#endif
    (void)feat; (void)T0; (void)x_out; (void)hc_out; (void)hb_out;
    return 0;
}

int pk_gpu_cohere_encode_batch(pk_gpu_cohere *g, uint32_t B, const float *const *feats,
                               const uint32_t *T0s, float *const *x_outs,
                               float *const *hc_outs, float *const *hb_outs,
                               uint32_t *T3_outs) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_cohere_encode_batch((pk_cu_cohere *)g->impl, B, feats, T0s, x_outs, hc_outs, hb_outs, T3_outs);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_cohere_encode_batch((pk_mtl_cohere *)g->impl, B, feats, T0s, x_outs, hc_outs, hb_outs, T3_outs);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_cohere_encode_batch((pk_vk_cohere *)g->impl, B, feats, T0s, x_outs, hc_outs, hb_outs, T3_outs);
#endif
    (void)B; (void)feats; (void)T0s; (void)x_outs; (void)hc_outs; (void)hb_outs; (void)T3_outs;
    return -1;
}

int pk_gpu_cohere_has_decoder(const pk_gpu_cohere *g) {
    if (!g) return 0;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_cohere_has_decoder((const pk_cu_cohere *)g->impl);
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) return pk_mtl_cohere_has_decoder((const pk_mtl_cohere *)g->impl);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_cohere_has_decoder((const pk_vk_cohere *)g->impl);
#endif
    return 0;
}

int pk_gpu_cohere_decode_setup(pk_gpu_cohere *g, uint32_t n_slots, uint32_t max_A) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_cohere_decode_setup((pk_cu_cohere *)g->impl, n_slots, max_A);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_cohere_decode_setup((pk_mtl_cohere *)g->impl, n_slots, max_A);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_cohere_decode_setup((pk_vk_cohere *)g->impl, n_slots, max_A);
#endif
    (void)n_slots; (void)max_A;
    return -1;
}

int pk_gpu_cohere_decode_admit(pk_gpu_cohere *g, uint32_t slot,
                               const float *enc_x, uint32_t A,
                               const uint32_t *prompt, uint32_t P,
                               uint32_t *first_tok_out) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_cohere_decode_admit((pk_cu_cohere *)g->impl, slot, enc_x, A, prompt, P, first_tok_out);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_cohere_decode_admit((pk_mtl_cohere *)g->impl, slot, enc_x, A, prompt, P, first_tok_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_cohere_decode_admit((pk_vk_cohere *)g->impl, slot, enc_x, A, prompt, P, first_tok_out);
#endif
    (void)slot; (void)enc_x; (void)A; (void)prompt; (void)P; (void)first_tok_out;
    return -1;
}

int pk_gpu_cohere_decode_step(pk_gpu_cohere *g, uint32_t n_run,
                              const uint32_t *slots, const uint32_t *in_toks,
                              const uint32_t *pos, uint32_t *out_toks) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_cohere_decode_step((pk_cu_cohere *)g->impl, n_run, slots, in_toks, pos, out_toks);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_cohere_decode_step((pk_mtl_cohere *)g->impl, n_run, slots, in_toks, pos, out_toks);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_cohere_decode_step((pk_vk_cohere *)g->impl, n_run, slots, in_toks, pos, out_toks);
#endif
    (void)n_run; (void)slots; (void)in_toks; (void)pos; (void)out_toks;
    return -1;
}

/* ----------------------------------------------------- Qwen3 --- */

pk_gpu_qwen *pk_gpu_qwen_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (info_out) memset(info_out, 0, sizeof *info_out);
    if (mode == PK_GPU_MODE_OFF) {
        if (info_out) {
            info_out->status = PK_GPU_OFF;
            snprintf(info_out->reason, sizeof info_out->reason, "off: the caller's mode");
        }
        return NULL;
    }
#if defined(PK_CUDA) || defined(PK_VULKAN) || defined(PK_METAL)
    if (env_off(info_out))
        return NULL;
    pk_gpu_qwen *g = malloc(sizeof *g);
    if (!g)
        return NULL;
    pk_gpu_info declined;
    memset(&declined, 0, sizeof declined);
    int have_declined = 0;
#ifdef PK_CUDA
    {
        pk_gpu_info ci;
        memset(&ci, 0, sizeof ci);
        pk_cu_enter();
        g->impl = pk_cu_qwen_open(m, mode, &ci);
        pk_cu_leave();
        if (g->impl) {
            g->be = PK_GPU_BE_CUDA;
            if (info_out) *info_out = ci;
            return g;
        }
        record_decline(&declined, &have_declined, &ci);
    }
#endif
#ifdef PK_METAL
    {
        pk_gpu_info mi;
        memset(&mi, 0, sizeof mi);
        if ((g->impl = pk_mtl_qwen_open(m, mode, &mi))) {
            g->be = PK_GPU_BE_METAL;
            if (info_out) *info_out = mi;
            return g;
        }
        record_decline(&declined, &have_declined, &mi);
    }
#endif
#ifdef PK_VULKAN
    {
        pk_gpu_info vi;
        memset(&vi, 0, sizeof vi);
        if ((g->impl = pk_vk_qwen_open(m, mode, &vi))) {
            g->be = PK_GPU_BE_VULKAN;
            if (info_out) *info_out = vi;
            return g;
        }
        record_decline(&declined, &have_declined, &vi);
    }
#endif
    if (info_out && have_declined) *info_out = declined;
    free(g);
#else
    (void)m;
    if (info_out) {
        info_out->status = PK_GPU_OFF;
        snprintf(info_out->reason, sizeof info_out->reason, "built without GPU support");
    }
#endif
    return NULL;
}

void pk_gpu_qwen_free(pk_gpu_qwen *g) {
    if (!g) return;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        pk_cu_qwen_free((pk_cu_qwen *)g->impl);
        pk_cu_leave();
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) pk_mtl_qwen_free((pk_mtl_qwen *)g->impl);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) pk_vk_qwen_free((pk_vk_qwen *)g->impl);
#endif
    free(g);
}

int pk_gpu_qwen_info(const pk_gpu_qwen *g, pk_gpu_info *out) {
    if (!g) {
        if (out) pk_gpu_probe(out);
        return 0;
    }
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_qwen_info((const pk_cu_qwen *)g->impl, out);
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) return pk_mtl_qwen_info((const pk_mtl_qwen *)g->impl, out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_qwen_info((const pk_vk_qwen *)g->impl, out);
#endif
    return 0;
}

int pk_gpu_qwen_has_encoder(const pk_gpu_qwen *g) {
    if (!g) return 0;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_qwen_has_encoder((const pk_cu_qwen *)g->impl);
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) return pk_mtl_qwen_has_encoder((const pk_mtl_qwen *)g->impl);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_qwen_has_encoder((const pk_vk_qwen *)g->impl);
#endif
    return 0;
}

int pk_gpu_qwen_decode_setup(pk_gpu_qwen *g, uint32_t n_slots, uint32_t max_tokens) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_qwen_decode_setup((pk_cu_qwen *)g->impl, n_slots, max_tokens);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_qwen_decode_setup((pk_mtl_qwen *)g->impl, n_slots, max_tokens);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_qwen_decode_setup((pk_vk_qwen *)g->impl, n_slots, max_tokens);
#endif
    (void)n_slots; (void)max_tokens;
    return -1;
}

int pk_gpu_qwen_prefill(pk_gpu_qwen *g, uint32_t slot,
                        const uint32_t *prompt, uint32_t P,
                        const float *audio, uint32_t A,
                        uint32_t *first_tok_out) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_qwen_prefill((pk_cu_qwen *)g->impl, slot, prompt, P, audio, A, first_tok_out);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_qwen_prefill((pk_mtl_qwen *)g->impl, slot, prompt, P, audio, A, first_tok_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_qwen_prefill((pk_vk_qwen *)g->impl, slot, prompt, P, audio, A, first_tok_out);
#endif
    (void)slot; (void)prompt; (void)P; (void)audio; (void)A; (void)first_tok_out;
    return -1;
}

int pk_gpu_qwen_encode_prefill(pk_gpu_qwen *g, uint32_t slot,
                               const float *mel, uint32_t T, uint32_t C,
                               const uint32_t *prompt, uint32_t P,
                               uint32_t *first_tok_out, double *enc_sec_out) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_qwen_encode_prefill((pk_cu_qwen *)g->impl, slot, mel, T, C,
                                                prompt, P, first_tok_out, enc_sec_out);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_qwen_encode_prefill((pk_mtl_qwen *)g->impl, slot, mel, T, C,
                                          prompt, P, first_tok_out, enc_sec_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_qwen_encode_prefill((pk_vk_qwen *)g->impl, slot, mel, T, C,
                                         prompt, P, first_tok_out, enc_sec_out);
#endif
    (void)slot; (void)mel; (void)T; (void)C; (void)prompt; (void)P;
    (void)first_tok_out; (void)enc_sec_out;
    return -1;
}

int pk_gpu_qwen_decode_step(pk_gpu_qwen *g, uint32_t n_run,
                            const uint32_t *slots, const uint32_t *in_toks,
                            const uint32_t *pos, uint32_t *out_toks) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_qwen_decode_step((pk_cu_qwen *)g->impl, n_run, slots, in_toks, pos, out_toks);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_qwen_decode_step((pk_mtl_qwen *)g->impl, n_run, slots, in_toks, pos, out_toks);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_qwen_decode_step((pk_vk_qwen *)g->impl, n_run, slots, in_toks, pos, out_toks);
#endif
    (void)n_run; (void)slots; (void)in_toks; (void)pos; (void)out_toks;
    return -1;
}

int pk_gpu_qwen_align_pass(pk_gpu_qwen *g,
                           const uint32_t *prompt, uint32_t P,
                           const float *audio, uint32_t A,
                           const uint32_t *ts_pos, uint32_t n_ts,
                           uint32_t *pred_out) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_qwen_align_pass((pk_cu_qwen *)g->impl, prompt, P, audio, A, ts_pos, n_ts, pred_out);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_qwen_align_pass((pk_mtl_qwen *)g->impl, prompt, P, audio, A, ts_pos, n_ts, pred_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_qwen_align_pass((pk_vk_qwen *)g->impl, prompt, P, audio, A, ts_pos, n_ts, pred_out);
#endif
    (void)prompt; (void)P; (void)audio; (void)A; (void)ts_pos; (void)n_ts; (void)pred_out;
    return -1;
}

int pk_gpu_qwen_encode_align(pk_gpu_qwen *g,
                             const float *mel, uint32_t T, uint32_t C,
                             const uint32_t *prompt, uint32_t P,
                             const uint32_t *ts_pos, uint32_t n_ts,
                             uint32_t *pred_out, double *enc_sec_out) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_qwen_encode_align((pk_cu_qwen *)g->impl, mel, T, C,
                                              prompt, P, ts_pos, n_ts, pred_out, enc_sec_out);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_qwen_encode_align((pk_mtl_qwen *)g->impl, mel, T, C,
                                        prompt, P, ts_pos, n_ts, pred_out, enc_sec_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_qwen_encode_align((pk_vk_qwen *)g->impl, mel, T, C,
                                       prompt, P, ts_pos, n_ts, pred_out, enc_sec_out);
#endif
    (void)mel; (void)T; (void)C; (void)prompt; (void)P;
    (void)ts_pos; (void)n_ts; (void)pred_out; (void)enc_sec_out;
    return -1;
}

/* ----------------------------------------------------- GigaAM encoder --- */

pk_gpu_gigaam *pk_gpu_gigaam_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (info_out) memset(info_out, 0, sizeof *info_out);
    if (mode == PK_GPU_MODE_OFF) {
        if (info_out) {
            info_out->status = PK_GPU_OFF;
            snprintf(info_out->reason, sizeof info_out->reason, "off: the caller's mode");
        }
        return NULL;
    }
#if defined(PK_CUDA) || defined(PK_VULKAN) || defined(PK_METAL)
    if (env_off(info_out))
        return NULL;
    pk_gpu_gigaam *g = malloc(sizeof *g);
    if (!g)
        return NULL;
    pk_gpu_info declined;
    memset(&declined, 0, sizeof declined);
    int have_declined = 0;
#ifdef PK_CUDA
    {
        pk_gpu_info ci;
        memset(&ci, 0, sizeof ci);
        pk_cu_enter();
        g->impl = pk_cu_gigaam_open(m, mode, &ci);
        pk_cu_leave();
        if (g->impl) {
            g->be = PK_GPU_BE_CUDA;
            if (info_out) *info_out = ci;
            return g;
        }
        record_decline(&declined, &have_declined, &ci);
    }
#endif
#ifdef PK_METAL
    {
        pk_gpu_info mi;
        memset(&mi, 0, sizeof mi);
        if ((g->impl = pk_mtl_gigaam_open(m, mode, &mi))) {
            g->be = PK_GPU_BE_METAL;
            if (info_out) *info_out = mi;
            return g;
        }
        record_decline(&declined, &have_declined, &mi);
    }
#endif
#ifdef PK_VULKAN
    {
        pk_gpu_info vi;
        memset(&vi, 0, sizeof vi);
        if ((g->impl = pk_vk_gigaam_open(m, mode, &vi))) {
            g->be = PK_GPU_BE_VULKAN;
            if (info_out) *info_out = vi;
            return g;
        }
        record_decline(&declined, &have_declined, &vi);
    }
#endif
    if (info_out && have_declined) *info_out = declined;
    free(g);
#else
    (void)m;
    if (info_out) {
        info_out->status = PK_GPU_OFF;
        snprintf(info_out->reason, sizeof info_out->reason, "built without GPU support");
    }
#endif
    return NULL;
}

void pk_gpu_gigaam_free(pk_gpu_gigaam *g) {
    if (!g) return;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        pk_cu_gigaam_free((pk_cu_gigaam *)g->impl);
        pk_cu_leave();
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) pk_mtl_gigaam_free((pk_mtl_gigaam *)g->impl);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) pk_vk_gigaam_free((pk_vk_gigaam *)g->impl);
#endif
    free(g);
}

int pk_gpu_gigaam_info(const pk_gpu_gigaam *g, pk_gpu_info *out) {
    if (!g) {
        if (out) pk_gpu_probe(out);
        return 0;
    }
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_gigaam_info((const pk_cu_gigaam *)g->impl, out);
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL) return pk_mtl_gigaam_info((const pk_mtl_gigaam *)g->impl, out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_gigaam_info((const pk_vk_gigaam *)g->impl, out);
#endif
    return 0;
}

uint32_t pk_gpu_gigaam_encode(pk_gpu_gigaam *g, const float *feat, uint32_t T0,
                              uint32_t lang_slot, float *x_out) {
    if (!g) return 0;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const uint32_t r = pk_cu_gigaam_encode((pk_cu_gigaam *)g->impl, feat, T0, lang_slot, x_out);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_gigaam_encode((pk_mtl_gigaam *)g->impl, feat, T0, lang_slot, x_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_gigaam_encode((pk_vk_gigaam *)g->impl, feat, T0, lang_slot, x_out);
#endif
    (void)feat; (void)T0; (void)lang_slot; (void)x_out;
    return 0;
}

int pk_gpu_gigaam_encode_batch(pk_gpu_gigaam *g, uint32_t B, const float *const *feats,
                               const uint32_t *T0s, uint32_t lang_slot,
                               float *const *x_outs, uint32_t *T2_outs) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) {
        pk_cu_enter();
        const int r = pk_cu_gigaam_encode_batch((pk_cu_gigaam *)g->impl, B, feats, T0s, lang_slot, x_outs, T2_outs);
        pk_cu_leave();
        return r;
    }
#endif
#ifdef PK_METAL
    if (g->be == PK_GPU_BE_METAL)
        return pk_mtl_gigaam_encode_batch((pk_mtl_gigaam *)g->impl, B, feats, T0s, lang_slot, x_outs, T2_outs);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_gigaam_encode_batch((pk_vk_gigaam *)g->impl, B, feats, T0s, lang_slot, x_outs, T2_outs);
#endif
    (void)B; (void)feats; (void)T0s; (void)lang_slot; (void)x_outs; (void)T2_outs;
    return -1;
}
