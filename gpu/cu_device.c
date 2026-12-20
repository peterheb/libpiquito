/* CUDA Driver API lazy loader, multi-GPU enumerator, startup probe, LZ4 PTX
 * loader, and shared buffer / stream / GEMM dispatch helpers.
 *
 * Zero build-time CUDA SDK dependencies (uses gpu/cu_min.h and precompiled
 * PTX 7.0 bundles in gpu/kernels_ptx.h) and zero runtime NVIDIA library
 * dependencies: lazily opens libcuda.so.1 (Linux / WSL2) or nvcuda.dll
 * (System32's, on Windows) via dlopen / LoadLibraryExW, quietly yielding to
 * Vulkan or the CPU if absent, incompatible, or slower than the host CPU.
 */
#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#include "cu_internal.h"
#include "env.h"
#include "kernels.h"
#include "kernels_ptx.h"
#include "os.h"
#include "pool.h"
#include "vmath.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef _WIN32
#include <sched.h>
#endif

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static INIT_ONCE        g_cu_once = INIT_ONCE_STATIC_INIT;
static CRITICAL_SECTION g_cu_cs;
static BOOL CALLBACK    cu_cs_init(PINIT_ONCE o, PVOID p, PVOID *c) {
    (void)o; (void)p; (void)c;
    InitializeCriticalSection(&g_cu_cs);
    return TRUE;
}
static void cu_lock(void)   { InitOnceExecuteOnce(&g_cu_once, cu_cs_init, NULL, NULL); EnterCriticalSection(&g_cu_cs); }
static void cu_unlock(void) { LeaveCriticalSection(&g_cu_cs); }
#else
#include <dlfcn.h>
#ifndef PK_NO_THREADS
#include <pthread.h>
static pthread_mutex_t g_cu_mu = PTHREAD_MUTEX_INITIALIZER;
static void cu_lock(void)   { pthread_mutex_lock(&g_cu_mu); }
static void cu_unlock(void) { pthread_mutex_unlock(&g_cu_mu); }
#else
static void cu_lock(void)   {}
static void cu_unlock(void) {}
#endif
#endif

#define PK_CU_MIN_VRAM    (256ull * 1024ull * 1024ull)

/* --------------------------------------------------------- dynamic load --- */

static void *dl_open_cuda(void) {
#ifdef _WIN32
    /* System32 alone, where NVIDIA's driver installs it. The default search
     * goes on to the current folder and PATH on every PC without an NVIDIA
     * driver, so an nvcuda.dll left in a folder of downloads would run in the
     * program that transcribes them (as vulkan-1.dll, vk_device.c). */
    return (void *)LoadLibraryExW(L"nvcuda.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32);
#else
    /* The driver's own library. Not "libcuda.so": a toolkit's link-time stub
     * goes by that name, and it can only fail at cuInit. */
    return dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
}

static void *dl_sym(void *lib, const char *name) {
#ifdef _WIN32
    FARPROC p = GetProcAddress((HMODULE)lib, name);
    void *r;
    memcpy(&r, &p, sizeof r);
    return r;
#else
    return dlsym(lib, name);
#endif
}

static void dl_close(void *lib) {
    if (!lib) return;
#ifdef _WIN32
    FreeLibrary((HMODULE)lib);
#else
    dlclose(lib);
#endif
}

#define LOAD_SYM(c, field, symname) do { \
    void *_p = dl_sym((c)->lib, symname); \
    memcpy(&(c)->field, &_p, sizeof _p); \
} while (0)

static int load_driver_procs(pk_cu_ctx *c) {
    LOAD_SYM(c, cuInit,                 "cuInit");
    LOAD_SYM(c, cuDriverGetVersion,     "cuDriverGetVersion");
    LOAD_SYM(c, cuDeviceGetCount,       "cuDeviceGetCount");
    LOAD_SYM(c, cuDeviceGet,            "cuDeviceGet");
    LOAD_SYM(c, cuDeviceGetName,        "cuDeviceGetName");
    LOAD_SYM(c, cuDeviceGetAttribute,   "cuDeviceGetAttribute");
    LOAD_SYM(c, cuDeviceTotalMem,       "cuDeviceTotalMem_v2");
    LOAD_SYM(c, cuCtxCreate,            "cuCtxCreate_v2");
    LOAD_SYM(c, cuCtxDestroy,           "cuCtxDestroy_v2");
    LOAD_SYM(c, cuCtxSetCurrent,        "cuCtxSetCurrent");
    LOAD_SYM(c, cuCtxGetCurrent,        "cuCtxGetCurrent");
    LOAD_SYM(c, cuCtxPopCurrent,        "cuCtxPopCurrent_v2");
    LOAD_SYM(c, cuMemGetInfo,           "cuMemGetInfo_v2");
    LOAD_SYM(c, cuMemAlloc,             "cuMemAlloc_v2");
    LOAD_SYM(c, cuMemFree,              "cuMemFree_v2");
    LOAD_SYM(c, cuMemAllocHost,         "cuMemAllocHost_v2");
    LOAD_SYM(c, cuMemFreeHost,          "cuMemFreeHost");
    LOAD_SYM(c, cuMemcpyHtoDAsync,      "cuMemcpyHtoDAsync_v2");
    LOAD_SYM(c, cuMemcpyDtoHAsync,      "cuMemcpyDtoHAsync_v2");
    LOAD_SYM(c, cuMemcpyDtoDAsync,      "cuMemcpyDtoDAsync_v2");
    LOAD_SYM(c, cuMemsetD8Async,        "cuMemsetD8Async");
    LOAD_SYM(c, cuMemsetD32Async,       "cuMemsetD32Async");
    LOAD_SYM(c, cuModuleLoadData,       "cuModuleLoadData");
    LOAD_SYM(c, cuModuleUnload,         "cuModuleUnload");
    LOAD_SYM(c, cuModuleGetFunction,    "cuModuleGetFunction");
    LOAD_SYM(c, cuLaunchKernel,         "cuLaunchKernel");
    LOAD_SYM(c, cuStreamCreate,         "cuStreamCreate");
    LOAD_SYM(c, cuStreamDestroy,        "cuStreamDestroy_v2");
    LOAD_SYM(c, cuStreamQuery,          "cuStreamQuery");
    /* Optional CUDA Graph entry points (CUDA 10.0+ / 11.4+) */
    LOAD_SYM(c, cuStreamBeginCapture,        "cuStreamBeginCapture_v2");
    LOAD_SYM(c, cuStreamEndCapture,          "cuStreamEndCapture");
    LOAD_SYM(c, cuGraphInstantiate,          "cuGraphInstantiate_v2");
    LOAD_SYM(c, cuGraphInstantiateWithFlags, "cuGraphInstantiateWithFlags");
    LOAD_SYM(c, cuGraphLaunch,               "cuGraphLaunch");
    LOAD_SYM(c, cuGraphExecDestroy,          "cuGraphExecDestroy");
    LOAD_SYM(c, cuGraphDestroy,              "cuGraphDestroy");

    c->has_graphs = c->cuStreamBeginCapture && c->cuStreamEndCapture
        && (c->cuGraphInstantiateWithFlags || c->cuGraphInstantiate)
        && c->cuGraphLaunch && c->cuGraphExecDestroy && c->cuGraphDestroy;

    return c->cuInit && c->cuDriverGetVersion && c->cuDeviceGetCount && c->cuDeviceGet
        && c->cuDeviceGetName && c->cuDeviceGetAttribute && c->cuDeviceTotalMem
        && c->cuCtxCreate && c->cuCtxDestroy && c->cuCtxSetCurrent && c->cuCtxGetCurrent
        && c->cuCtxPopCurrent
        && c->cuMemGetInfo && c->cuMemAlloc && c->cuMemFree
        && c->cuMemcpyHtoDAsync && c->cuMemcpyDtoHAsync && c->cuMemcpyDtoDAsync
        && c->cuMemsetD8Async && c->cuMemsetD32Async
        && c->cuModuleLoadData && c->cuModuleUnload && c->cuModuleGetFunction && c->cuLaunchKernel
        && c->cuStreamCreate && c->cuStreamDestroy && c->cuStreamQuery
        ? 0 : -1;
}

/* ----------------------------------------------------- LZ4 PTX decoder --- */

/* Strict bounds-checked LZ4 raw-block decoder into a NUL-terminated buffer. */
static char *lz4_decompress_str(const unsigned char *src, size_t src_len, size_t raw_len) {
    char *dst = malloc(raw_len + 1u);
    if (!dst) return NULL;
    size_t si = 0, di = 0;
    while (si < src_len) {
        unsigned tok = src[si++];
        size_t lit = tok >> 4u;
        if (lit == 15u) {
            for (;;) {
                if (si >= src_len) { free(dst); return NULL; }
                unsigned b = src[si++];
                lit += b;
                if (b != 255u) break;
            }
        }
        if (si + lit > src_len || di + lit > raw_len) { free(dst); return NULL; }
        if (lit) memcpy(dst + di, src + si, lit);
        si += lit;
        di += lit;
        if (si >= src_len) break;
        if (si + 2u > src_len) { free(dst); return NULL; }
        size_t off = (size_t)src[si] | ((size_t)src[si + 1u] << 8u);
        si += 2u;
        if (off == 0u || off > di) { free(dst); return NULL; }
        size_t ml = (tok & 0xFu) + 4u;
        if ((tok & 0xFu) == 15u) {
            for (;;) {
                if (si >= src_len) { free(dst); return NULL; }
                unsigned b = src[si++];
                ml += b;
                if (b != 255u) break;
            }
        }
        if (di + ml > raw_len) { free(dst); return NULL; }
        for (size_t k = 0; k < ml; k++)
            dst[di + k] = dst[di + k - off];
        di += ml;
    }
    if (di != raw_len) { free(dst); return NULL; }
    dst[raw_len] = '\0';
    return dst;
}

static int load_ptx_module(pk_cu_ctx *c, const unsigned char *lz4, size_t lz4_len,
                           size_t raw_len, CUmodule *out) {
    char *ptx = lz4_decompress_str(lz4, lz4_len, raw_len);
    if (!ptx) return -1;
    CUresult cr = c->cuModuleLoadData(out, ptx);
    free(ptx);
    return cr == CUDA_SUCCESS ? 0 : -1;
}

/* The one PTX bundle's kernels, every one required: a driver that cannot
 * compile it, or a bundle missing a kernel, leaves the GPU to Vulkan. */
static int load_modules(pk_cu_ctx *c) {
    if (c->fn.ready) return 0;
    if (load_ptx_module(c, pk_ptx_sm80_lz4, sizeof pk_ptx_sm80_lz4,
                        pk_ptx_sm80_raw_len, &c->fn.mod) != 0)
        return -1;
    static const struct { size_t off; const char *name; } k[] = {
#define K(f) { offsetof(pk_cu_funcs, f), #f }
        K(gemm_q8_mma_128x64), K(gemm_q8_mma_64x32), K(gemm_q8_mma_16x16_sk4),
        K(rope_attn_tf32_dk64), K(cohere_attn_tf32_dk96), K(cohere_attn_tf32_dk128),
        K(quant_q8), K(layernorm), K(conv3x3s2), K(conv_glu_dw), K(pos_emb), K(diar_ops),
        K(cohere_swiglu), K(cohere_qknorm_rope), K(rope_qk), K(rel_attn), K(rope_attn),
        K(cohere_attn), K(pk_stall),
        K(dec_embed_step), K(dec_gemm_q8), K(dec_gemm_q8_qkv), K(dec_gemm_q8_pair),
        K(dec_gemm_q8_mma), K(dec_gemm_q8_qkv_mma), K(dec_gemm_q8_pair_mma),
        K(dec_self_kv_store), K(dec_self_attn), K(dec_cross_kv_pack), K(dec_cross_attn_q8),
        K(dec_argmax),
        K(qw_embed_prompt), K(qw_prefill_kv_store), K(qw_dec_self_kv_store),
        K(qw_prefill_attn_tf32_dk128),
        K(qw_dec_self_attn_g2), K(qw_dec_self_attn_reduce), K(qw_gather_rows), K(qw_argmax_strided),
        K(qw_conv0_gelu_q8), K(qw_im2col_copy_q8), K(qw_im2col_q8), K(qw_enc_add_pos),
        K(qw_enc_attn_tf32_dk64),
        K(ga_fe_conv), K(ga_rope_table), K(ga_qkv_rope), K(ga_attn), K(ga_conv), K(ga_post),
#undef K
    };
    for (size_t i = 0; i < sizeof k / sizeof k[0]; i++) {
        CUfunction *f = (CUfunction *)((char *)&c->fn + k[i].off);
        if (c->cuModuleGetFunction(f, c->fn.mod, k[i].name) != CUDA_SUCCESS) {
            c->cuModuleUnload(c->fn.mod);
            memset(&c->fn, 0, sizeof c->fn);
            return -1;
        }
    }
    c->fn.ready = 1;
    return 0;
}

static void unload_modules(pk_cu_ctx *c) {
    if (!c->fn.ready || atomic_load(&c->lost)) return;
    if (c->fn.mod) c->cuModuleUnload(c->fn.mod);
    memset(&c->fn, 0, sizeof c->fn);
}

/* ------------------------------------------- context & memory helpers --- */

/* A host program may use CUDA itself on the thread that calls libpiquito
 * (PyTorch, ONNX Runtime), and the driver has one current context a thread.
 * libpiquito's is current only inside a call into this backend: gpu/gpu.c
 * brackets each with pk_cu_enter and pk_cu_leave, and the outermost leave
 * puts back the context the caller had, read at the call's first bind. The
 * thread's stack of contexts is as deep after a call as before, its top the
 * caller's, because
 *   - a context is made current only by cuCtxSetCurrent (pk_cu_bind), which
 *     replaces the top of the stack;
 *   - cuCtxCreate pushes the context it makes, and is followed at once by
 *     cuCtxPopCurrent (open_device_ctx);
 *   - cuCtxDestroy pops a context that is current, so none is destroyed
 *     while it is (cu_unbind).
 * A call not bracketed (tests/cucheck's own) leaves libpiquito's current. */
static _Thread_local int                 tl_depth;
static _Thread_local int                 tl_saved;
static _Thread_local CUcontext           tl_prev;
static _Thread_local PFN_cuCtxSetCurrent tl_set;

void pk_cu_enter(void) { tl_depth++; }

/* the caller's context current again: at the outermost leave, and before
 * the probe closes the library its procs are in */
static void cu_restore_caller(void) {
    if (tl_saved) {
        tl_set(tl_prev);
        tl_saved = 0;
    }
}

void pk_cu_leave(void) {
    if (tl_depth > 0 && --tl_depth == 0)
        cu_restore_caller();
}

int pk_cu_bind(pk_cu_ctx *c) {
    if (!c || !c->ctx || atomic_load(&c->lost)) return -1;
    CUcontext cur = NULL;
    if (c->cuCtxGetCurrent(&cur) != CUDA_SUCCESS)
        return -1;
    if (cur == c->ctx)
        return 0;
    if (tl_depth > 0 && !tl_saved) {
        tl_prev  = cur;
        tl_set   = c->cuCtxSetCurrent;
        tl_saved = 1;
    }
    return c->cuCtxSetCurrent(c->ctx) == CUDA_SUCCESS ? 0 : -1;
}

/* ctx not current on this thread, so that destroying it pops nothing */
static void cu_unbind(pk_cu_ctx *c, CUcontext ctx) {
    CUcontext cur = NULL;
    if (c->cuCtxGetCurrent(&cur) == CUDA_SUCCESS && cur == ctx)
        c->cuCtxSetCurrent(tl_saved ? tl_prev : NULL);
}

/* A wait is bounded, as Vulkan's is (vk_device.c, wait_ns), and for the same
 * reason: work that never finishes may not hold a transcript for ever. The
 * stream is polled, not given to cuStreamSynchronize, which has no bound: a
 * busy spin for the first PK_CU_SPIN_S, where every wait of a working GPU
 * ends (an encoder pass, a decoder step) and where cuStreamSynchronize spun
 * too (CU_CTX_SCHED_AUTO, one context), then yielding the core between
 * polls. The bound is Vulkan's 120 s, as many times longer as the GPU
 * measured slower than the CPU, for one forced with --gpu. A wait that ends
 * past it, or in an error, loses the device: nothing touches it again
 * (pk_cu_mark_lost), the caller falls back to the CPU, and the next model to
 * open gets a new context (reopen_locked).
 *
 * PIQUITO_GPU_STALL=n makes the process's nth wait with it set a real stall,
 * for tests/lostcheck: pk_stall holds the stream for PK_CU_STALL_S of the
 * GPU's clock, and that wait's bound is PK_CU_STALL_WAIT_S, so it is the
 * bound that ends it, by the same path as a GPU that stopped answering. The
 * stall is short enough that Windows's watchdog (2 s by default) never sees
 * it. */
#define PK_CU_WAIT_S       120.0
#define PK_CU_SPIN_S       0.002
#define PK_CU_STALL_S      0.5
#define PK_CU_STALL_WAIT_S 0.1

static void cu_yield(void) {
#ifdef _WIN32
    SwitchToThread();
#else
    sched_yield();
#endif
}

/* the bound of this wait in seconds; a stall asked for is queued on st */
static double wait_bound(pk_cu_ctx *c, CUstream st) {
    static _Atomic int n_waits = 0;
    const int stall = pk_env_int("PIQUITO_GPU_STALL", 0);
    if (stall > 0 && atomic_fetch_add(&n_waits, 1) + 1 == stall) {
        unsigned long long ns = (unsigned long long)(PK_CU_STALL_S * 1e9);
        void *p[] = { &ns };
        c->cuLaunchKernel(c->fn.pk_stall, 1, 1, 1, 1, 1, 1, 0, st, p, NULL);
        return PK_CU_STALL_WAIT_S;
    }
    double s = PK_CU_WAIT_S;
    if (c->info.gpu_gmac > 0.0 && c->info.cpu_gmac > c->info.gpu_gmac)
        s *= c->info.cpu_gmac / c->info.gpu_gmac;
    return s;
}

int pk_cu_stream_sync(pk_cu_ctx *c, CUstream st) {
    if (!c || atomic_load(&c->lost)) return -1;
    if (pk_cu_bind(c) != 0) {
        pk_cu_mark_lost(c, "CUDA context bind failed");
        return -1;
    }
    if (!st) st = c->xfer_stream;
    const double bound = wait_bound(c, st), t0 = pk_os_now();
    for (;;) {
        const CUresult cr = c->cuStreamQuery(st);
        if (cr == CUDA_SUCCESS)
            return 0;
        const double t = pk_os_now() - t0;
        if (cr != CUDA_ERROR_NOT_READY || t > bound) {
            pk_cu_mark_lost(c, cr != CUDA_ERROR_NOT_READY ? "it failed a submission"
                                                          : "it did not finish a submission");
            return -1;
        }
        if (t > PK_CU_SPIN_S)
            cu_yield();
    }
}

#ifdef __linux__
static uint64_t linux_mem_available_bytes(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char line[128];
    uint64_t avail = 0;
    while (fgets(line, sizeof line, f)) {
        unsigned long long kb = 0;
        if (sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
            avail = (uint64_t)kb * 1024ull;
            break;
        }
    }
    fclose(f);
    return avail;
}
#endif

uint64_t pk_cu_avail_bytes(pk_cu_ctx *c) {
    if (!c || atomic_load(&c->lost)) return 0;
    if (pk_cu_bind(c) != 0) return 0;
    size_t free_b = 0, total_b = 0;
    uint64_t avail = (uint64_t)c->vram_total;
    if (c->cuMemGetInfo(&free_b, &total_b) == CUDA_SUCCESS)
        avail = (uint64_t)free_b;
#ifdef __linux__
    /* On Linux unified-memory GPUs (GB10, Jetson), cuMemGetInfo reports raw
     * MemFree rather than reclaimable page cache; MemAvailable reflects what
     * cuMemAlloc can actually claim without false OOM rejections. */
    if (c->is_unified) {
        uint64_t ma = linux_mem_available_bytes();
        if (ma > avail)
            avail = ma < (uint64_t)c->vram_total ? ma : (uint64_t)c->vram_total;
    }
#endif
    return avail;
}

int pk_cu_buf_alloc(pk_cu_ctx *c, pk_cu_buf *b, size_t size) {
    memset(b, 0, sizeof *b);
    if (!c || atomic_load(&c->lost)) return -1;
    if (pk_cu_bind(c) != 0) return -1;
    if (size == 0) size = 16;
    CUdeviceptr ptr = 0;
    if (c->cuMemAlloc(&ptr, size) != CUDA_SUCCESS)
        return -1;
    b->ptr  = ptr;
    b->size = size;
    return 0;
}

void pk_cu_buf_free(pk_cu_ctx *c, pk_cu_buf *b) {
    if (!b || !b->ptr) return;
    if (c && !atomic_load(&c->lost) && pk_cu_bind(c) == 0)
        c->cuMemFree(b->ptr);
    b->ptr  = 0;
    b->size = 0;
}

int pk_cu_upload(pk_cu_ctx *c, CUdeviceptr dst, const void *src, size_t size) {
    if (!c || atomic_load(&c->lost)) return -1;
    if (size == 0) return 0;
    if (pk_cu_bind(c) != 0) return -1;
    if (c->cuMemcpyHtoDAsync(dst, src, size, c->xfer_stream) != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA upload failed");
        return -1;
    }
    return pk_cu_stream_sync(c, c->xfer_stream);
}

int pk_cu_download(pk_cu_ctx *c, void *dst, CUdeviceptr src, size_t size) {
    if (!c || atomic_load(&c->lost)) return -1;
    if (size == 0) return 0;
    if (pk_cu_bind(c) != 0) return -1;
    if (c->cuMemcpyDtoHAsync(dst, src, size, c->xfer_stream) != CUDA_SUCCESS) {
        pk_cu_mark_lost(c, "CUDA download failed");
        return -1;
    }
    return pk_cu_stream_sync(c, c->xfer_stream);
}

void pk_cu_stager_init(pk_cu_ctx *c, pk_cu_stager *s, size_t cap) {
    memset(s, 0, sizeof *s);
    if (!c || atomic_load(&c->lost) || cap == 0 || pk_cu_bind(c) != 0) return;
    void *h = NULL;
    if (c->cuMemAllocHost(&h, cap) == CUDA_SUCCESS && h) {
        s->host = h;
        s->cap  = cap;
    }
}

/* src to dst through the pinned staging buffer, each chunk waited for before
 * the buffer is filled again; without one, straight from src (pk_cu_upload).
 * Both on xfer_stream and waited for there, so bounded (pk_cu_stream_sync)
 * and finished before the call returns. cuMemcpyHtoD, as this was, has no
 * bound, and from pageable memory (no staging buffer) it returns once the
 * bytes are staged, its DMA not yet done and not ordered before work on a
 * non-blocking stream that reads dst. */
int pk_cu_stager_put(pk_cu_ctx *c, pk_cu_stager *s, CUdeviceptr dst, const void *src, size_t size) {
    if (!c || atomic_load(&c->lost)) return -1;
    if (size == 0) return 0;
    if (!s || !s->host || s->cap == 0)
        return pk_cu_upload(c, dst, src, size);
    if (pk_cu_bind(c) != 0) return -1;
    const uint8_t *p = (const uint8_t *)src;
    size_t off = 0;
    while (off < size) {
        size_t chunk = size - off;
        if (chunk > s->cap) chunk = s->cap;
        memcpy(s->host, p + off, chunk);
        if (c->cuMemcpyHtoDAsync(dst + off, s->host, chunk, c->xfer_stream) != CUDA_SUCCESS) {
            pk_cu_mark_lost(c, "CUDA upload failed");
            return -1;
        }
        if (pk_cu_stream_sync(c, c->xfer_stream) != 0)
            return -1;
        off += chunk;
    }
    return 0;
}

void pk_cu_stager_free(pk_cu_ctx *c, pk_cu_stager *s) {
    if (!s || !s->host) return;
    if (c && !atomic_load(&c->lost) && pk_cu_bind(c) == 0)
        c->cuMemFreeHost(s->host);
    s->host = NULL;
    s->cap  = 0;
}

CUresult pk_cu_launch_gemm(pk_cu_ctx *c, CUstream st, int tier,
                           CUdeviceptr W, CUdeviceptr F, CUdeviceptr Aq, CUdeviceptr Ad,
                           CUdeviceptr Out, uint32_t R, uint32_t K, uint32_t T, uint32_t os,
                           uint32_t w_off, uint32_t ws_off, uint32_t bias_off, uint32_t flags)
{
    void *params[13] = {
        &W, &F, &Aq, &Ad, &Out,
        &R, &K, &T, &os,
        &w_off, &ws_off, &bias_off, &flags
    };
    if (tier == PK_CU_TIER_1_Q8_MMA) {
        uint32_t sm    = (uint32_t)(c->sm_count > 0 ? c->sm_count : 64);
        uint32_t gx128 = (R + 127u) / 128u;
        uint32_t gy64  = (T + 63u) / 64u;
        /* Use finer tiles when 128x64 (or 64x32) wouldn't fill all SMs (B=1, diarizer, tail chunks). */
        if (T <= 32u || (uint64_t)gx128 * gy64 < (uint64_t)sm) {
            uint32_t gx64 = (R + 63u) / 64u;
            uint32_t gy32 = (T + 31u) / 32u;
            if (c->fn.gemm_q8_mma_16x16_sk4 && K >= 256u && (R & 15u) == 0u
                && (uint64_t)gx64 * gy32 * 4ull < (uint64_t)sm * 3ull) {
                return c->cuLaunchKernel(c->fn.gemm_q8_mma_16x16_sk4,
                                         R / 16u, (T + 15u) / 16u, 1u, 128u, 1u, 1u, 0u, st, params, NULL);
            }
            return c->cuLaunchKernel(c->fn.gemm_q8_mma_64x32,
                                     gx64, gy32, 1u, 128u, 1u, 1u, 0u, st, params, NULL);
        }
        return c->cuLaunchKernel(c->fn.gemm_q8_mma_128x64,
                                 gx128, gy64, 1u, 128u, 1u, 1u, 0u, st, params, NULL);
    }
    return CUDA_ERROR_INVALID_VALUE;
}

/* ------------------------------------------- GPU sanity & timing probe --- */

static double probe_tier(pk_cu_ctx *c, int tier, int sanity_only) {
    if (tier != PK_CU_TIER_1_Q8_MMA)
        return 0.0;

    const uint32_t R = 4096u, K = 1024u, T = 256u;
    pk_cu_buf bw = {0}, bf = {0}, ba = {0}, bad = {0}, bo = {0};
    int ok = pk_cu_buf_alloc(c, &bw,  (size_t)R * K) == 0
          && pk_cu_buf_alloc(c, &bf,  (size_t)R * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &ba,  (size_t)T * K) == 0
          && pk_cu_buf_alloc(c, &bad, (size_t)T * (K / 32u) * sizeof(float)) == 0
          && pk_cu_buf_alloc(c, &bo,  (size_t)T * R * sizeof(float)) == 0;

    double gmac = 0.0;
    if (ok) {
        /* 64x64x64 bit-exact correctness check against backend/ref arithmetic */
        const uint32_t sR = 64u, sK = 64u, sT = 64u, sK4 = sK / 4u;
        int8_t hw[64 * 64], haq[64 * 64];
        float  hws[64], had[64 * 2], hout[64 * 64];
        uint32_t st = 0x12345678u;
        for (uint32_t i = 0; i < sR * sK; i++) { st = st * 1664525u + 1013904223u; hw[i]  = (int8_t)((int)(st >> 24) - 128); }
        for (uint32_t i = 0; i < sR;      i++) { st = st * 1664525u + 1013904223u; hws[i] = ((st & 0xffffu) / 65535.0f - 0.5f) * 0.02f; }
        for (uint32_t i = 0; i < sT * sK; i++) { st = st * 1664525u + 1013904223u; haq[i] = (int8_t)((int)(st >> 24) - 128); }
        for (uint32_t i = 0; i < sT * 2u; i++) { st = st * 1664525u + 1013904223u; had[i] = ((st & 0xffffu) / 65535.0f) * 0.05f; }

        int up = pk_cu_upload(c, bw.ptr,  hw,  sizeof hw)  == 0
              && pk_cu_upload(c, bf.ptr,  hws, sizeof hws) == 0
              && pk_cu_upload(c, ba.ptr,  haq, sizeof haq) == 0
              && pk_cu_upload(c, bad.ptr, had, sizeof had) == 0;

        int sane = 0;
        if (up) {
            CUresult cr = pk_cu_launch_gemm(c, c->xfer_stream, tier,
                                            bw.ptr, bf.ptr, ba.ptr, bad.ptr, bo.ptr,
                                            sR, sK, sT, sR, 0, 0, 0, 0);
            if (cr == CUDA_SUCCESS && pk_cu_stream_sync(c, c->xfer_stream) == 0
                && pk_cu_download(c, hout, bo.ptr, sizeof hout) == 0) {
                int bit_diffs = 0;
                for (uint32_t t = 0; t < sT; t++) {
                    for (uint32_t r = 0; r < sR; r++) {
                        uint32_t p = r / 16u, l = r % 16u;
                        float acc = 0.0f;
                        for (uint32_t b = 0; b < 2u; b++) {
                            int32_t s = 0;
                            for (uint32_t k = b * 32u; k < (b + 1u) * 32u; k++)
                                s += (int32_t)hw[(p * sK4 + k / 4u) * 64u + l * 4u + (k % 4u)]
                                   * (int32_t)haq[t * sK + k];
                            acc = pk_fmaf((float)s, had[t * 2u + b], acc);
                        }
                        float refv = acc * hws[r];
                        uint32_t u0, u1;
                        memcpy(&u0, &refv, 4);
                        memcpy(&u1, &hout[t * sR + r], 4);
                        if (u0 != u1) bit_diffs++;
                    }
                }
                sane = (bit_diffs == 0);
            }
        }

        if (sane && sanity_only) {
            gmac = 1.0;
        } else if (sane) {
            int zok = c->cuMemsetD8Async(bw.ptr,  0, (size_t)R * K, c->xfer_stream) == CUDA_SUCCESS
                   && c->cuMemsetD8Async(bf.ptr,  0, (size_t)R * 4u, c->xfer_stream) == CUDA_SUCCESS
                   && c->cuMemsetD8Async(ba.ptr,  0, (size_t)T * K, c->xfer_stream) == CUDA_SUCCESS
                   && c->cuMemsetD8Async(bad.ptr, 0, (size_t)T * (K / 32u) * 4u, c->xfer_stream) == CUDA_SUCCESS
                   && pk_cu_stream_sync(c, c->xfer_stream) == 0;

            double best = 1e30;
            int reps = 1;
            double p_start = pk_os_now();
            for (int r = 0; zok && r < 24; r++) {
                double t0 = pk_os_now();
                CUresult cr = CUDA_SUCCESS;
                for (int k = 0; k < reps && cr == CUDA_SUCCESS; k++)
                    cr = pk_cu_launch_gemm(c, c->xfer_stream, tier,
                                           bw.ptr, bf.ptr, ba.ptr, bad.ptr, bo.ptr,
                                           R, K, T, R, 0, 0, 0, 0);
                if (cr != CUDA_SUCCESS || pk_cu_stream_sync(c, c->xfer_stream) != 0) {
                    best = 1e30;
                    break;
                }
                double dt = (pk_os_now() - t0) / (double)reps;
                if (r == 0) {
                    if (dt < 0.0005) reps = 24;
                    else if (dt < 0.002) reps = 10;
                    else if (dt < 0.008) reps = 4;
                    else if (dt < 0.020) reps = 2;
                    else reps = 1;
                } else {
                    if (dt < best) best = dt;
                    if (r >= 2 && dt > 0.050) break;
                    if (r >= 6 && (pk_os_now() - p_start) >= 0.045) break;
                }
            }
            if (best < 1e20 && best > 1e-9)
                gmac = ((double)R * K * T * 1e-9) / best;
        }
    }

    pk_cu_buf_free(c, &bw);
    pk_cu_buf_free(c, &bf);
    pk_cu_buf_free(c, &ba);
    pk_cu_buf_free(c, &bad);
    pk_cu_buf_free(c, &bo);
    return gmac;
}

static const char *tier_label(int tier) {
    if (tier == PK_CU_TIER_1_Q8_MMA)  return "tier1-q8-tc (mma.sync)";
    return "";
}

/* ------------------------------------------- singleton probe & lifecycle --- */

static int        g_probed     = 0;
static int        g_probe_lost = 0;
static int        g_reopens    = 0;
static int        g_attempts   = 0;
static pk_gpu_info g_verdict;   /* the probe's, for every context after a loss */
static CUdevice   g_best_dev   = -1;
static int        g_best_tier  = PK_CU_TIER_NONE;
static pk_cu_ctx  g_ctx0;
static pk_cu_ctx *g_cur        = &g_ctx0;
static pk_cu_ctx *g_retired    = NULL;

/* PIQUITO_GPU_TIER=1 pins CUDA's one tier; 2 and 3 are Vulkan's tiers, so
 * they leave an NVIDIA GPU to Vulkan (run_probe_body_locked) */
static int env_want_tier(void) {
    return pk_env_int("PIQUITO_GPU_TIER", 0) == 1 ? PK_CU_TIER_1_Q8_MMA : 0;
}

static int open_device_ctx(pk_cu_ctx *c, CUdevice dev) {
    int maj = 0, min = 0, sm = 0, integ = 0;
    size_t vram = 0;
    if (c->cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev) != CUDA_SUCCESS
        || c->cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev) != CUDA_SUCCESS
        || c->cuDeviceGetAttribute(&sm, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev) != CUDA_SUCCESS
        || c->cuDeviceTotalMem(&vram, dev) != CUDA_SUCCESS)
        return -1;
    c->cuDeviceGetAttribute(&integ, CU_DEVICE_ATTRIBUTE_INTEGRATED, dev);
    /* sm_80 (Ampere) and later: the int8 tensor-core GEMMs, cp.async and the
     * TF32 attention all need it, and no older GPU was measured; Pascal,
     * Volta and Turing are Vulkan's */
    if (maj < 8 || vram < PK_CU_MIN_VRAM)
        return -1;

    CUcontext ctx = NULL, popped = NULL;
    if (c->cuCtxCreate(&ctx, CU_CTX_SCHED_AUTO, dev) != CUDA_SUCCESS)
        return -1;
    c->cuCtxPopCurrent(&popped);  /* made current by a push (pk_cu_bind's note) */
    c->ctx = ctx;
    atomic_store(&c->lost, 0);
    CUstream st = NULL;
    if (pk_cu_bind(c) != 0 || c->cuStreamCreate(&st, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
        cu_unbind(c, ctx);
        c->cuCtxDestroy(ctx);
        c->ctx = NULL;
        return -1;
    }
    c->dev         = dev;
    c->xfer_stream = st;
    c->cc_major    = maj;
    c->cc_minor    = min;
    c->sm_count    = sm;
    c->is_unified  = integ != 0;
    c->vram_total  = vram;

    if (load_modules(c) != 0) {
        c->cuStreamDestroy(st);
        cu_unbind(c, ctx);
        c->cuCtxDestroy(ctx);
        c->ctx = NULL;
        c->xfer_stream = NULL;
        return -1;
    }
    return 0;
}

static void close_device_ctx(pk_cu_ctx *c) {
    if (!c || !c->ctx) return;
    if (!atomic_load(&c->lost)) {
        if (pk_cu_bind(c) == 0) {
            unload_modules(c);
            if (c->xfer_stream) c->cuStreamDestroy(c->xfer_stream);
        }
        cu_unbind(c, c->ctx);
        c->cuCtxDestroy(c->ctx);
    }
    c->ctx = NULL;
    c->xfer_stream = NULL;
}

static int g_in_probe = 0;

void pk_cu_mark_lost(pk_cu_ctx *c, const char *why) {
    if (!c) return;
    atomic_store(&c->lost, 1);
    if (!g_in_probe) cu_lock();
    if (c == g_cur) {
        g_cur->info.status = PK_GPU_REJECTED;
        g_cur->info.asr    = 0;
        g_cur->info.diar   = 0;
        snprintf(g_cur->info.reason, sizeof g_cur->info.reason, "%s",
                 why ? why : "it stopped answering");
    }
    if (!g_in_probe) cu_unlock();
}

/* Unified-memory GPUs whose verdict is fixed, as in Vulkan's k_unified_devs
 * and for its reasons (vk_device.c): on memory the CPU shares, a race
 * against the CPU swings with load, so a listed GPU skips it, runs only the
 * sanity check and takes every model. ref_gmac is its tier-1 rate as this
 * probe timed it on an idle board, so that what follows from the figure (a
 * wait's bound, a batch) does not move with load either. An unlisted
 * unified GPU races the CPU for the diarizer alone
 * (PK_CU_ADOPT_RATIO_UNIFIED_DIAR), and its ASR is Vulkan's (gpu/gpu.c). */
static const struct {
    const char *name_sub;
    double      ref_gmac;
    const char *climb_ref;
} k_cu_unified[] = {
    { "GB10", 32700.0, "gpu/CLIMB.md: CUDA on the GB10 (32,688 to 32,726 in 8 probes, 2026-12-13)" },
    { "N1X",  36000.0, "gpu/CLIMB.md: CUDA on the N1X (35,491 to 37,175 in 12 probes, 2026-12-13)" },
};

static double verified_gmac(const char *dname) {
    for (size_t i = 0; i < sizeof k_cu_unified / sizeof k_cu_unified[0]; i++)
        if (strstr(dname, k_cu_unified[i].name_sub))
            return k_cu_unified[i].ref_gmac;
    return 0.0;
}

static void run_probe_body_locked(void) {
    memset(g_cur, 0, sizeof *g_cur);

    pk_gpu_info *info = &g_cur->info;
    info->status = PK_GPU_NONE;

    const int tier_env = pk_env_int("PIQUITO_GPU_TIER", 0);
    if (tier_env >= 2) {
        snprintf(info->reason, sizeof info->reason, "PIQUITO_GPU_TIER=%d is a Vulkan tier", tier_env);
        return;
    }
    if (pk_env_int("PIQUITO_GPU_CUDA", 1) == 0) {
        snprintf(info->reason, sizeof info->reason, "off: PIQUITO_GPU_CUDA=0");
        return;
    }
    g_cur->lib = dl_open_cuda();
    if (!g_cur->lib) {
#ifdef _WIN32
        snprintf(info->reason, sizeof info->reason, "nvcuda.dll not found");
#else
        snprintf(info->reason, sizeof info->reason, "libcuda.so.1 not found");
#endif
        return;
    }
    if (load_driver_procs(g_cur) != 0) {
        cu_restore_caller();
        dl_close(g_cur->lib); g_cur->lib = NULL;
        snprintf(info->reason, sizeof info->reason, "incomplete CUDA driver");
        return;
    }
    if (g_cur->cuInit(0) != CUDA_SUCCESS) {
        cu_restore_caller();
        dl_close(g_cur->lib); g_cur->lib = NULL;
        snprintf(info->reason, sizeof info->reason, "no NVIDIA CUDA driver");
        return;
    }
    int drv_ver = 0, nd = 0;
    g_cur->cuDriverGetVersion(&drv_ver);
    g_cur->drv_ver = drv_ver;
    if (g_cur->cuDeviceGetCount(&nd) != CUDA_SUCCESS || nd <= 0) {
        cu_restore_caller();
        dl_close(g_cur->lib); g_cur->lib = NULL;
        snprintf(info->reason, sizeof info->reason, "no CUDA devices");
        return;
    }
    if (nd > 16) nd = 16;

    int want_dev  = pk_env_int("PIQUITO_GPU_DEV", -1);
    int want_tier = env_want_tier();

    double cpu_gmac   = 0.0;
    double best_gmac  = 0.0;
    int    best_idx   = -1;
    int    best_tier  = PK_CU_TIER_NONE;
    int    best_unif  = 0;
    int    best_uflag = 0;
    int    best_timed = 0;
    char   best_name[128] = "";
    char   best_drv[64]   = "";

    for (int i = 0; i < nd; i++) {
        if (want_dev >= 0 && i != want_dev) continue;
        CUdevice dev = 0;
        if (g_cur->cuDeviceGet(&dev, i) != CUDA_SUCCESS) continue;
        if (open_device_ctx(g_cur, dev) != 0) continue;

        char dname[128] = "NVIDIA GPU";
        g_cur->cuDeviceGetName(dname, (int)sizeof dname, dev);

        const double ref = g_cur->is_unified ? verified_gmac(dname) : 0.0;
        const int is_gb = ref > 0.0;
        if (cpu_gmac <= 0.0 && !is_gb)
            cpu_gmac = pk_gpu_cpu_gmac();

        int    pick_t = PK_CU_TIER_NONE;
        double pick_g = 0.0;
        int    timed  = 0;

        if (!want_tier && is_gb) {
            if (probe_tier(g_cur, PK_CU_TIER_1_Q8_MMA, 1) > 0.0) {
                pick_t = PK_CU_TIER_1_Q8_MMA;
                pick_g = ref;
            }
        }
        if (pick_t == PK_CU_TIER_NONE) {
            double g1 = probe_tier(g_cur, PK_CU_TIER_1_Q8_MMA, 0);
            if (g1 > 0.0) { pick_t = PK_CU_TIER_1_Q8_MMA; pick_g = g1; timed = 1; }
        }

        if (atomic_load(&g_cur->lost)) {
            g_probe_lost = 1;
            info->status = PK_GPU_REJECTED;
            snprintf(info->api,    sizeof info->api,    "cuda");
            snprintf(info->device, sizeof info->device, "%.127s", dname);
            snprintf(info->reason, sizeof info->reason, "it did not finish a submission");
            return;
        }

        if (pick_g > best_gmac) {
            best_gmac  = pick_g;
            best_idx   = i;
            best_tier  = pick_t;
            best_unif  = g_cur->is_unified;
            best_timed = timed;
            best_uflag = !g_cur->is_unified || is_gb ? (PK_CU_U_DIAR | PK_CU_U_ASR) : 0;
            snprintf(best_name, sizeof best_name, "%.127s", dname);
            snprintf(best_drv, sizeof best_drv, "CUDA %d.%d (sm_%d%d, %s)",
                     drv_ver / 1000, (drv_ver % 1000) / 10,
                     g_cur->cc_major, g_cur->cc_minor,
                     g_cur->is_unified ? "unified" : "discrete");
        }
        if (i + 1 < nd || i != best_idx)
            close_device_ctx(g_cur);
    }

    if (best_idx < 0 || best_tier == PK_CU_TIER_NONE) {
        close_device_ctx(g_cur);
        cu_restore_caller();
        dl_close(g_cur->lib); g_cur->lib = NULL;
        snprintf(info->reason, sizeof info->reason, "no CUDA GPU of sm_80 or later (older ones are Vulkan's)");
        return;
    }

    g_cur->cuDeviceGet(&g_best_dev, best_idx);
    g_best_tier = best_tier;
    g_cur->pinned_tier = want_tier;

    snprintf(info->api,    sizeof info->api,    "cuda");
    snprintf(info->device, sizeof info->device, "%s", best_name);
    snprintf(info->driver, sizeof info->driver, "%s", best_drv);
    snprintf(info->tier,   sizeof info->tier,   "%s", tier_label(best_tier));
    info->gpu_gmac = best_gmac;
    info->cpu_gmac = cpu_gmac;
    /* Not ref's bits: the two tiled GEMMs are (tests/cucheck), but the
     * split-K ones (gemm_q8_mma_16x16_sk4, chosen by the SM count, and the
     * decoder's 8- and 16-way splits) add partial sums in another order, and
     * the attention runs in TF32 with ex2.approx. A transcript is fixed by
     * the file and the card; its distance from the CPU's is gpu/CLIMB.md's. */
    info->exact    = 0;

    /* a CPU that could not be measured wins no race: only a listed GPU, or
     * one asked for, is taken without one. Every sm_80+ CUDA GPU has Tensor
     * Cores, so unlisted unified GPUs that clear PK_CU_ADOPT_RATIO_UNIFIED_ASR
     * auto-adopt both diarizer and ASR. */
    double ratio = cpu_gmac > 0.0 ? best_gmac / cpu_gmac : 0.0;
    if (best_unif && !best_uflag && ratio >= PK_CU_ADOPT_RATIO_UNIFIED_ASR)
        best_uflag = PK_CU_U_DIAR | PK_CU_U_ASR;
    double floor = !best_unif ? PK_CU_ADOPT_RATIO_DISCRETE : PK_CU_ADOPT_RATIO_UNIFIED_DIAR;
    int adopt = (best_uflag != 0 && best_unif) || ratio >= floor || want_tier != 0;

    if (adopt && (g_cur->ctx || open_device_ctx(g_cur, g_best_dev) == 0)) {
        g_cur->tier          = best_tier;
        g_cur->unified_flags = best_uflag;
        info->status = PK_GPU_ACTIVE;
        info->diar   = 1;
        info->asr    = !best_unif || (best_uflag & PK_CU_U_ASR) || want_tier != 0;
        if (cpu_gmac > 0.0)
            snprintf(info->reason, sizeof info->reason,
                     "GPU %.0f vs CPU %.0f GMAC/s (%.1fx)", best_gmac, cpu_gmac, ratio);
        else if (best_timed)  /* listed, and timed for a pinned tier */
            snprintf(info->reason, sizeof info->reason,
                     "verified unified GPU; timed at %.0f GMAC/s", best_gmac);
        else
            snprintf(info->reason, sizeof info->reason,
                     "verified unified GPU; %.0f GMAC/s by gpu/CLIMB.md", best_gmac);
    } else {
        close_device_ctx(g_cur);
        info->status = PK_GPU_REJECTED;
        if (cpu_gmac > 0.0)
            snprintf(info->reason, sizeof info->reason,
                     "GPU %.0f vs CPU %.0f GMAC/s (%.2fx < %.2fx)", best_gmac, cpu_gmac, ratio, floor);
        else
            snprintf(info->reason, sizeof info->reason,
                     "GPU %.0f GMAC/s; the CPU's could not be measured", best_gmac);
    }
}

static void run_probe_locked(void) {
    if (g_probed) return;
    g_probed = 1;
    g_in_probe = 1;
    run_probe_body_locked();
    g_in_probe = 0;
    g_verdict = g_cur->info;
}

/* A new context where the last was lost, for the next model that wants the
 * GPU (pk_cu_acquire), as Vulkan's reopen_locked, whose reasons hold here
 * too. PK_CU_REOPENS attempts a process, counted whether or not the context
 * opens, so that a GPU that cannot be opened again is not tried at every
 * model's open; the new context has the probe's verdict, not one taken
 * from the open that lost the last. */
#define PK_CU_REOPENS 3
static int reopen_locked(void) {
    if (g_probe_lost || g_best_dev < 0 || !g_cur->lib)
        return -1;
    if (g_attempts >= PK_CU_REOPENS) {
        snprintf(g_cur->info.reason, sizeof g_cur->info.reason,
                 "it stopped answering %d times in this run", g_reopens + 1);
        g_cur->info.status = PK_GPU_REJECTED;
        g_cur->info.asr = g_cur->info.diar = 0;
        return -1;
    }
    pk_cu_ctx *nc = calloc(1, sizeof *nc);
    if (!nc) return -1;
    *nc = *g_cur;
    nc->ctx = NULL;
    nc->xfer_stream = NULL;
    memset(&nc->fn, 0, sizeof nc->fn);
    atomic_store(&nc->lost, 0);
    nc->retired_next = NULL;

    g_attempts++;
    if (open_device_ctx(nc, g_best_dev) != 0) {
        free(nc);
        g_cur->info.status = PK_GPU_REJECTED;
        g_cur->info.asr = g_cur->info.diar = 0;
        snprintf(g_cur->info.reason, sizeof g_cur->info.reason, "CUDA reopen failed");
        return -1;
    }
    nc->tier = g_best_tier;
    nc->info = g_verdict;

    /* Retire lost context without freeing it (active encoders may still reference it). */
    g_cur->retired_next = g_retired;
    g_retired = g_cur;
    g_cur = nc;
    g_reopens++;
    return 0;
}

int pk_cu_probe(pk_gpu_info *out) {
    cu_lock();
    run_probe_locked();
    if (out) *out = g_cur->info;
    const int again = atomic_load(&g_cur->lost) && !g_probe_lost && g_best_dev >= 0
                   && g_cur->lib && g_attempts < PK_CU_REOPENS && g_verdict.status == PK_GPU_ACTIVE;
    cu_unlock();
    return again;
}

pk_cu_ctx *pk_cu_acquire(int force, pk_gpu_info *info_out) {
    cu_lock();
    run_probe_locked();
    /* reopened only for an open that would have had the GPU before the loss */
    if (atomic_load(&g_cur->lost)) {
        if (!(force || g_verdict.status == PK_GPU_ACTIVE) || reopen_locked() != 0) {
            if (info_out) *info_out = g_cur->info;
            cu_unlock();
            return NULL;
        }
    }
    if (!g_cur->ctx && force && g_best_dev >= 0 && !g_probe_lost && g_cur->lib) {
        if (open_device_ctx(g_cur, g_best_dev) == 0)
            g_cur->tier = g_best_tier;
    }
    pk_cu_ctx *ret = NULL;
    if (g_cur->ctx && (g_cur->info.status == PK_GPU_ACTIVE || force)) {
        ret = g_cur;
    }
    if (info_out) {
        *info_out = g_cur->info;
        if (ret) {
            info_out->status = PK_GPU_ACTIVE;
            snprintf(info_out->tier, sizeof info_out->tier, "%s", tier_label(ret->tier));
        }
    }
    cu_unlock();
    return ret;
}

int pk_cu_context_info(const pk_cu_ctx *c, const pk_gpu_info *info, pk_gpu_info *out) {
    int lost = c ? atomic_load(&c->lost) : 1;
    if (out) {
        *out = *info;
        if (lost) {
            out->status = PK_GPU_REJECTED;
            out->asr = 0;
            out->diar = 0;
            if (!out->reason[0] || strstr(out->reason, "GMAC"))
                snprintf(out->reason, sizeof out->reason, "it did not finish a submission");
        }
    }
    return !lost;
}

void pk_cu_model_release(const pk_model *m) {
    pk_cu_parakeet_release(m);
    pk_cu_diar_release(m);
    pk_cu_cohere_release(m);
    pk_cu_qwen_release(m);
    pk_cu_gigaam_release(m);
}
