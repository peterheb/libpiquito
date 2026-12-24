/* Metal 4 GPU device manager, startup probe, runtime MSL 4.0 compiler,
 * unified memory helpers, GEMM dispatcher, and bounded-wait / lost-device
 * recovery for Apple Silicon (targeting Apple10+ GPU Neural Accelerators
 * via Metal Performance Primitives mpp::tensor_ops::matmul2d).
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "mtl_internal.h"
#include "env.h"
#include "kernels_mtl.h"
#include "os.h"
#include "pool.h"

#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static pthread_mutex_t g_mtl_mu = PTHREAD_MUTEX_INITIALIZER;
static void mtl_lock(void)   { pthread_mutex_lock(&g_mtl_mu); }
static void mtl_unlock(void) { pthread_mutex_unlock(&g_mtl_mu); }

/* ----------------------------------------------------- kernel arg structs --- */

typedef struct {
    uint32_t R, K, T, os;
    uint32_t w_off, w_off_hi;
    uint32_t ws_off, bias_off;
    uint32_t flags;
} mtl_gemm_args;

typedef struct {
    uint32_t R, K, T, os;
    uint32_t w_off, w_off_hi;
    uint32_t ws_off, bias_off;
    uint32_t flags;
    uint32_t sk, k_chunk;
} mtl_gemm_splitk_args;

typedef struct {
    uint32_t N, act;
} mtl_cast_args;

/* ----------------------------------------------------- memory & unpack --- */

uint64_t pk_mtl_avail_bytes(pk_mtl_ctx *c) {
    if (!c || !c->dev || atomic_load(&c->lost)) return 0;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        uint64_t cap = (uint64_t)dev.recommendedMaxWorkingSetSize;
        uint64_t cur = (uint64_t)dev.currentAllocatedSize;
        return cap > cur ? (cap - cur) : 0;
    }
}

int pk_mtl_buf_alloc(pk_mtl_ctx *c, pk_mtl_buf *b, size_t size) {
    memset(b, 0, sizeof *b);
    if (!c || !c->dev || atomic_load(&c->lost)) return -1;
    if (size == 0) size = 16;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
        id<MTLBuffer> mb = [dev newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!mb) return -1;
        b->ptr  = mb.contents;
        b->size = size;
        b->buf  = (void *)CFBridgingRetain(mb);
        return 0;
    }
}

void pk_mtl_buf_free(pk_mtl_ctx *c, pk_mtl_buf *b) {
    (void)c;
    if (!b || !b->buf) return;
    @autoreleasepool {
        CFBridgingRelease(b->buf);
    }
    b->buf  = NULL;
    b->ptr  = NULL;
    b->size = 0;
}

/* Unpack .pkf PK_Q8 16x4 panels into contiguous row-major int8_t [R][K].
 * Reads src linearly while writing 16 rows in L1 cache. */
void pk_mtl_unpack_q8(int8_t *dst_rm, const int8_t *src_pk, uint32_t R, uint32_t K) {
    const uint32_t K4 = K >> 2u;
    const uint32_t np = R >> 4u;
    for (uint32_t p = 0; p < np; p++) {
        const uint32_t *sp = (const uint32_t *)(src_pk + (size_t)p * K4 * 64u);
        int8_t *dp = dst_rm + (size_t)(p * 16u) * K;
        for (uint32_t k4 = 0; k4 < K4; k4++) {
            const uint32_t *g = sp + (size_t)k4 * 16u;
            const size_t coff = (size_t)k4 * 4u;
            for (uint32_t l = 0; l < 16u; l++) {
                uint32_t v = g[l];
                memcpy(dp + (size_t)l * K + coff, &v, 4u);
            }
        }
    }
}

typedef struct {
    const pk_mtl_unpack_item *items;
} unpack_job_ctx;

static void unpack_item_fn(void *arg, int i, int th) {
    (void)th;
    const pk_mtl_unpack_item *it = &((const unpack_job_ctx *)arg)->items[i];
    pk_mtl_unpack_q8(it->dst, it->src, it->R, it->K);
}

void pk_mtl_unpack_q8_many(const pk_mtl_unpack_item *items, uint32_t n_items) {
    if (!items || n_items == 0) return;
    uint64_t total = 0;
    for (uint32_t i = 0; i < n_items; i++)
        total += (uint64_t)items[i].R * items[i].K;
    int nth = pk_os_cores();
    if (nth > 12) nth = 12;
    if (total < 32ull * 1024ull * 1024ull || n_items < 4u || nth <= 1) {
        for (uint32_t i = 0; i < n_items; i++)
            pk_mtl_unpack_q8(items[i].dst, items[i].src, items[i].R, items[i].K);
        return;
    }
    pk_pool *pool = pk_pool_new(nth);
    if (!pool) {
        for (uint32_t i = 0; i < n_items; i++)
            pk_mtl_unpack_q8(items[i].dst, items[i].src, items[i].R, items[i].K);
        return;
    }
    unpack_job_ctx ctx = { items };
    pk_pool_run(pool, unpack_item_fn, &ctx, (int)n_items);
    pk_pool_free(pool);
}

/* ----------------------------------------------------- PSO compilation --- */

static void unload_psos(pk_mtl_ctx *c) {
    if (!c) return;
    @autoreleasepool {
        void **fields = (void **)&c->pso.lib;
        size_t n = (sizeof(c->pso) - offsetof(pk_mtl_psos, lib)) / sizeof(void *);
        for (size_t i = 0; i < n; i++) {
            if (fields[i]) {
                CFBridgingRelease(fields[i]);
                fields[i] = NULL;
            }
        }
        c->pso.ready = 0;
    }
}

static int compile_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char *name,
                       int required, void **dst) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:@(name)];
    if (!fn) return required ? -1 : 0;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) return required ? -1 : 0;
    *dst = (void *)CFBridgingRetain(pso);
    return 0;
}

static int load_psos(pk_mtl_ctx *c) {
    if (c->pso.ready) return 0;
    if (@available(macOS 26.0, iOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)c->dev;
            MTLCompileOptions *opts = [MTLCompileOptions new];
            opts.languageVersion = MTLLanguageVersion4_0;
            /* The compiler's default is fast math, which may assume there is
             * no NaN or infinity and so drop the kernels' isfinite guards. */
            opts.mathMode = MTLMathModeSafe;
            NSError *err = nil;
            NSString *src = [[NSString alloc] initWithBytes:pk_mtl_src
                                                     length:pk_mtl_src_len
                                                   encoding:NSUTF8StringEncoding];
            if (!src) return -1;
            id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
            if (!lib) {
                if (pk_env_on("PIQUITO_GPU_PROFILE"))
                    fprintf(stderr, "metal: MSL 4.0 compile failed: %s\n",
                            err ? err.localizedDescription.UTF8String : "unknown");
                return -1;
            }
            c->pso.lib = (void *)CFBridgingRetain(lib);

            static const struct { size_t off; const char *name; int req; } k[] = {
#define K(f, r) { offsetof(pk_mtl_psos, f), #f, r }
                K(gemm_w8_bf16_128x64, 1), K(gemm_w8_bf16_64x64, 1),
                K(gemm_w8_bf16_64x32,  1), K(gemm_w8_bf16_64x16, 1),
                K(gemm_w8_bf16_32x16,  1), K(gemm_w8_bf16_16x16, 1),
                K(gemm_w8_bf16_splitk_16x16, 1), K(gemm_w8_bf16_splitk_reduce, 1),
                K(gemv_w8_bf16_t1,     1),
                K(cast_f32_bf16,       1),
                K(layernorm,           1), K(conv3x3s2,          1),
                K(conv_glu_dw,         1), K(diar_ops,           1),
                K(cohere_swiglu,       1), K(cohere_qknorm_rope, 1),
                K(cohere_qknorm_rope_bf, 1),
                K(rope_qk,             1), K(rope_qk_bf,         1),
                K(rel_attn,            1), K(rel_attn_nax_dk128, 1),
                K(rope_attn,           1), K(rope_attn_nax_dk64, 1),
                K(cohere_attn,         1), K(cohere_attn_nax_dk96, 1),
                K(cohere_attn_nax_dk128, 1), K(cohere_attn_nax_dk160, 1),
                K(pk_stall,            1),
                /* Cohere decoder kernels */
                K(co_dec_embed,        1), K(co_dec_swiglu,      1),
                K(co_dec_self_kv,      1), K(co_dec_self_attn,   1),
                K(co_dec_cross_kv,     1), K(co_dec_cross_attn,  1),
                K(co_dec_argmax,       1),
                K(ga_fe_conv,          1), K(ga_qkv_rope,        1),
                K(ga_qkv_rope_bf,      1), K(ga_attn,            1),
                K(ga_attn_nax_dk64,    1), K(ga_conv,            1),
                K(ga_post,             1),
                K(qw_conv0_gelu,       1), K(qw_im2col_copy,     1),
                K(qw_enc_add_pos,      1), K(qw_enc_attn,        1),
                K(qw_enc_attn_nax_dk64, 1),
                K(qw_embed_prompt,     1), K(qw_prefill_kv_store, 1),
                K(qw_prefill_kv_store_bf, 1),
                K(qw_prefill_attn,     1), K(qw_prefill_attn_nax_dk128, 1),
                K(qw_dec_self_kv_store, 1),
                K(qw_dec_self_attn,    1), K(qw_dec_self_attn_reduce, 1),
                K(qw_gather_rows,      1), K(qw_argmax_strided,  1),
#undef K
            };
            for (size_t i = 0; i < sizeof k / sizeof k[0]; i++) {
                void **slot = (void **)((char *)&c->pso + k[i].off);
                if (compile_pso(dev, lib, k[i].name, k[i].req, slot) != 0) {
                    unload_psos(c);
                    return -1;
                }
            }
            c->pso.ready = 1;
            return 0;
        }
    }
    return -1;
}

/* ----------------------------------------------------- command buffers --- */

/* A wait is bounded, as CUDA's and Vulkan's are (cu_device.c): a submission
 * that never finishes may not hold a transcript for ever. The first
 * PK_MTL_SPIN_S is a poll, which ends a decoder step sooner than a wake-up
 * does; past it the thread sleeps on a semaphore the command buffer's
 * completion signals, so an encoder pass leaves its core to others
 * (gpu/CLIMB.md, "Waiting without spinning"). Metal has the timed wait CUDA's
 * streams lack. */
#define PK_MTL_WAIT_S       120.0
#define PK_MTL_SPIN_S       0.0002
#define PK_MTL_STALL_WAIT_S 0.04
#define PK_MTL_STALL_ITERS  40000000u

void *pk_mtl_cb_begin(pk_mtl_ctx *c) {
    if (!c || !c->queue || atomic_load(&c->lost)) return NULL;
    @autoreleasepool {
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)c->queue;
        id<MTLCommandBuffer> cb = [q commandBuffer];
        return cb ? (void *)CFBridgingRetain(cb) : NULL;
    }
}

void pk_mtl_cb_discard(void *cb_retained) {
    if (!cb_retained) return;
    @autoreleasepool {
        CFBridgingRelease(cb_retained);
    }
}

static double wait_bound(pk_mtl_ctx *c, id<MTLCommandBuffer> cb) {
    static _Atomic int n_waits = 0;
    const int stall = pk_env_int("PIQUITO_GPU_STALL", 0);
    if (stall > 0 && atomic_fetch_add(&n_waits, 1) + 1 == stall) {
        if (c->pso.pk_stall && c->stall_sink.buf) {
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc) {
                uint32_t iters = PK_MTL_STALL_ITERS;
                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.pk_stall];
                [enc setBuffer:(__bridge id<MTLBuffer>)c->stall_sink.buf offset:0 atIndex:0];
                [enc setBytes:&iters length:sizeof iters atIndex:1];
                [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
                [enc endEncoding];
            }
        }
        return PK_MTL_STALL_WAIT_S;
    }
    double s = PK_MTL_WAIT_S;
    if (!c->has_apple10)
        s *= 3.0;
    if (c->info.gpu_gmac > 0.0 && c->info.cpu_gmac > c->info.gpu_gmac)
        s *= c->info.cpu_gmac / c->info.gpu_gmac;
    return s;
}

int pk_mtl_cb_commit_wait(pk_mtl_ctx *c, void *cb_retained) {
    if (!c || !cb_retained || atomic_load(&c->lost)) {
        pk_mtl_cb_discard(cb_retained);
        return -1;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>)CFBridgingRelease(cb_retained);
        const double bound = wait_bound(c, cb);
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        [cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
            (void)b;
            dispatch_semaphore_signal(done);
        }];
        const double t0 = pk_os_now();
        [cb commit];
        while (cb.status < MTLCommandBufferStatusCompleted && pk_os_now() - t0 < PK_MTL_SPIN_S)
            ;
        if (cb.status < MTLCommandBufferStatusCompleted) {
            const double left = bound - (pk_os_now() - t0);
            if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(left * 1e9))) != 0
                && cb.status < MTLCommandBufferStatusCompleted) {
                pk_mtl_mark_lost(c, "it did not finish a submission");
                return -1;
            }
        }
        if (cb.status != MTLCommandBufferStatusCompleted) {
            pk_mtl_mark_lost(c, "it failed a submission");
            return -1;
        }
        return 0;
    }
}

/* ----------------------------------------------------- GEMM dispatch --- */

void pk_mtl_encode_gemm(pk_mtl_ctx *c, void *enc_bridge,
                        const pk_mtl_buf *W, const pk_mtl_buf *F,
                        const pk_mtl_buf *A_bf, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                        uint32_t R, uint32_t K, uint32_t T, uint32_t os,
                        uint64_t w_byte_off, uint32_t ws_off, uint32_t bias_off, uint32_t flags)
{
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_bridge;
    mtl_gemm_args args = {
        R, K, T, os,
        (uint32_t)(w_byte_off & 0xffffffffull),
        (uint32_t)(w_byte_off >> 32u),
        ws_off, bias_off, flags
    };

    id<MTLBuffer> bW   = (__bridge id<MTLBuffer>)W->buf;
    id<MTLBuffer> bF   = (__bridge id<MTLBuffer>)F->buf;
    id<MTLBuffer> bA   = (__bridge id<MTLBuffer>)A_bf->buf;
    id<MTLBuffer> bOF  = (__bridge id<MTLBuffer>)(OutF && OutF->buf ? OutF->buf : OutBF->buf);
    id<MTLBuffer> bOBF = (__bridge id<MTLBuffer>)(OutBF && OutBF->buf ? OutBF->buf : OutF->buf);

    void *pso_ptr = NULL;
    MTLSize grid, tg;

    if (T == 1u && (K & 3u) == 0u) {
        pso_ptr = c->pso.gemv_w8_bf16_t1;
        grid = MTLSizeMake((R + 3u) / 4u, 1u, 1u);
        tg   = MTLSizeMake(128u, 1u, 1u);
    } else if (T <= 16u) {
        /* 16x16 1-simdgroup tile maximizes TG wave occupancy for decode batches
         * across both 80-core (M5 Ultra) and 12-core (M6) Apple10/11 GPUs. */
        pso_ptr = c->pso.gemm_w8_bf16_16x16;
        grid = MTLSizeMake((R + 15u) / 16u, (T + 15u) / 16u, 1u);
        tg   = MTLSizeMake(32u, 1u, 1u);
    } else if (T <= 48u || R < 512u) {
        pso_ptr = c->pso.gemm_w8_bf16_64x32;
        grid = MTLSizeMake((R + 63u) / 64u, (T + 31u) / 32u, 1u);
        tg   = MTLSizeMake(128u, 1u, 1u);
    } else {
        /* 64x64 4sg beat 128x64 on M5 Ultra for both T=384 (34.6k vs 30.3k)
         * and T=1536 (37.9k vs 36.6k), and on M4 Pro (3.0k vs 2.8k). */
        pso_ptr = c->pso.gemm_w8_bf16_64x64;
        grid = MTLSizeMake((R + 63u) / 64u, (T + 63u) / 64u, 1u);
        tg   = MTLSizeMake(128u, 1u, 1u);
    }

    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso_ptr];
    [enc setBuffer:bW   offset:0 atIndex:0];
    [enc setBuffer:bF   offset:0 atIndex:1];
    [enc setBuffer:bA   offset:0 atIndex:2];
    [enc setBuffer:bOF  offset:0 atIndex:3];
    [enc setBuffer:bOBF offset:0 atIndex:4];
    [enc setBytes:&args length:sizeof args atIndex:5];
    [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void pk_mtl_encode_gemm_splitk(pk_mtl_ctx *c, void *enc_bridge,
                               const pk_mtl_buf *W, const pk_mtl_buf *F,
                               const pk_mtl_buf *A_bf, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                               const pk_mtl_buf *Part,
                               uint32_t R, uint32_t K, uint32_t T, uint32_t os,
                               uint64_t w_byte_off, uint32_t ws_off, uint32_t bias_off, uint32_t flags)
{
    if (T >= 2u && T <= 16u && Part && Part->buf && c->pso.gemm_w8_bf16_splitk_16x16
        && c->pso.gemm_w8_bf16_splitk_reduce
        && (R & 15u) == 0u && K >= 1024u && (K & 255u) == 0u) {
        /* On high-core-count Apple Silicon (Ultra/Max, 32-80 GPU cores),
         * small-R / large-K decode projections (o, down, qkv) have only 64..256 TGs
         * and stall at 70-180 GB/s; splitting K in deterministic 256-elem chunks
         * scales them to 200-750 GB/s (2.2-4.4x faster). On smaller GPUs (base
         * M5/M6 10-12 cores), only split when R/16 < 128 and K >= 2048 so reduce
         * overhead never exceeds occupancy gains. Chosen from static device name
         * (c->split_target_tgs) rather than runtime timing so reduction order is
         * 100% deterministic under background GPU load. */
        const uint32_t r_tgs = R >> 4u;
        const uint32_t target_tgs = c->split_target_tgs ? c->split_target_tgs : 128u;
        if (r_tgs < target_tgs) {
            static const uint32_t cands[] = { 16u, 8u, 6u, 4u, 2u };
            uint32_t best_sk = 1u;
            for (size_t i = 0; i < sizeof cands / sizeof cands[0]; i++) {
                uint32_t sk = cands[i];
                if (sk == 16u && (K < 8192u || target_tgs < 512u)) continue;
                uint32_t kc = K / sk;
                if (kc * sk != K || kc < 256u || (kc & 255u) != 0u) continue;
                if ((uint64_t)sk * (uint64_t)T * (uint64_t)R * sizeof(float) > Part->size) continue;
                if (r_tgs * sk > target_tgs * 4u) continue;
                best_sk = sk;
                break;
            }
            if (best_sk >= 2u) {
                id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_bridge;
                mtl_gemm_splitk_args sa = {
                    R, K, T, os,
                    (uint32_t)(w_byte_off & 0xffffffffull),
                    (uint32_t)(w_byte_off >> 32u),
                    ws_off, bias_off, flags,
                    best_sk, K / best_sk
                };
                id<MTLBuffer> bW   = (__bridge id<MTLBuffer>)W->buf;
                id<MTLBuffer> bF   = (__bridge id<MTLBuffer>)F->buf;
                id<MTLBuffer> bA   = (__bridge id<MTLBuffer>)A_bf->buf;
                id<MTLBuffer> bP   = (__bridge id<MTLBuffer>)Part->buf;
                id<MTLBuffer> bOF  = (__bridge id<MTLBuffer>)(OutF && OutF->buf ? OutF->buf : OutBF->buf);
                id<MTLBuffer> bOBF = (__bridge id<MTLBuffer>)(OutBF && OutBF->buf ? OutBF->buf : OutF->buf);

                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.gemm_w8_bf16_splitk_16x16];
                [enc setBuffer:bW offset:0 atIndex:0];
                [enc setBuffer:bA offset:0 atIndex:1];
                [enc setBuffer:bP offset:0 atIndex:2];
                [enc setBytes:&sa length:sizeof sa atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(r_tgs, 1u, best_sk)
                    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

                [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.gemm_w8_bf16_splitk_reduce];
                [enc setBuffer:bP   offset:0 atIndex:0];
                [enc setBuffer:bF   offset:0 atIndex:1];
                [enc setBuffer:bOF  offset:0 atIndex:2];
                [enc setBuffer:bOBF offset:0 atIndex:3];
                [enc setBytes:&sa length:sizeof sa atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((T * R + 255u) / 256u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                return;
            }
        }
    }
    pk_mtl_encode_gemm(c, enc_bridge, W, F, A_bf, OutF, OutBF, R, K, T, os,
                       w_byte_off, ws_off, bias_off, flags);
}

void pk_mtl_encode_cast_bf16(pk_mtl_ctx *c, void *enc_bridge,
                             const pk_mtl_buf *X, const pk_mtl_buf *OutBF,
                             uint32_t N, uint32_t act)
{
    if (N == 0) return;
    id<MTLComputeCommandEncoder> enc = (__bridge id<MTLComputeCommandEncoder>)enc_bridge;
    mtl_cast_args args = { N, act };
    [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)c->pso.cast_f32_bf16];
    [enc setBuffer:(__bridge id<MTLBuffer>)X->buf     offset:0 atIndex:0];
    [enc setBuffer:(__bridge id<MTLBuffer>)OutBF->buf offset:0 atIndex:1];
    [enc setBytes:&args length:sizeof args atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake((N + 255u) / 256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
}

int pk_mtl_run_kernel(pk_mtl_ctx *c, void *pso,
                      const pk_mtl_buf *const *bufs, const size_t *offsets, uint32_t n_bufs,
                      const void *args, size_t args_len,
                      uint32_t gx, uint32_t gy, uint32_t gz,
                      uint32_t tx, uint32_t ty, uint32_t tz)
{
    if (!c || !pso || atomic_load(&c->lost)) return -1;
    void *cb = pk_mtl_cb_begin(c);
    if (!cb) return -1;
    @autoreleasepool {
        id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
        id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
        [enc setComputePipelineState:(__bridge id<MTLComputePipelineState>)pso];
        for (uint32_t i = 0; i < n_bufs; i++) {
            NSUInteger off = offsets ? (NSUInteger)offsets[i] : 0u;
            [enc setBuffer:(__bridge id<MTLBuffer>)bufs[i]->buf offset:off atIndex:i];
        }
        if (args && args_len > 0)
            [enc setBytes:args length:args_len atIndex:n_bufs];
        [enc dispatchThreadgroups:MTLSizeMake(gx, gy, gz)
            threadsPerThreadgroup:MTLSizeMake(tx, ty, tz)];
        [enc endEncoding];
    }
    return pk_mtl_cb_commit_wait(c, cb);
}

/* ----------------------------------------------------- sanity & timing --- */

static float f32_round_bf16(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    /* round-to-nearest-even to bfloat16 */
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7fffu + lsb;
    u &= 0xffff0000u;
    float r;
    memcpy(&r, &u, 4);
    return r;
}

static double probe_tier(pk_mtl_ctx *c, int sanity_only) {
    /* T=1024 saturates 80-core Apple Silicon GPUs (1024 threadgroups for 64x64)
     * matching batched encoder wave occupancy (~15 ms probe on M5 Ultra). */
    const uint32_t R = sanity_only ? 64u : 4096u, K = sanity_only ? 64u : 1024u, T = sanity_only ? 64u : 1024u;
    pk_mtl_buf bw = {0}, bf = {0}, ba_f = {0}, ba_bf = {0}, bo = {0};
    int ok = pk_mtl_buf_alloc(c, &bw,    (size_t)R * K) == 0
          && pk_mtl_buf_alloc(c, &bf,    (size_t)R * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &ba_f,  (size_t)T * K * sizeof(float)) == 0
          && pk_mtl_buf_alloc(c, &ba_bf, (size_t)T * K * 2u) == 0
          && pk_mtl_buf_alloc(c, &bo,    (size_t)T * R * sizeof(float)) == 0;

    double gmac = 0.0;
    if (ok) {
        /* 64x64x64 numerical sanity check against exact W_i8 * bf16(A) * ws */
        const uint32_t sR = 64u, sK = 64u, sT = 64u;
        int8_t *hw = (int8_t *)bw.ptr;
        float  *hws = (float *)bf.ptr;
        float  *haf = (float *)ba_f.ptr;
        uint32_t st = 0x12345678u;
        for (uint32_t i = 0; i < sR * sK; i++) { st = st * 1664525u + 1013904223u; hw[i]  = (int8_t)((int)(st >> 24) - 128); }
        for (uint32_t i = 0; i < sR;      i++) { st = st * 1664525u + 1013904223u; hws[i] = ((st & 0xffffu) / 65535.0f - 0.5f) * 0.02f; }
        for (uint32_t i = 0; i < sT * sK; i++) { st = st * 1664525u + 1013904223u; haf[i] = ((st & 0xffffu) / 65535.0f - 0.5f) * 4.0f; }

        int sane = 0;
        void *cb = pk_mtl_cb_begin(c);
        if (cb) {
            @autoreleasepool {
                id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
                id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
                pk_mtl_encode_cast_bf16(c, (__bridge void *)enc, &ba_f, &ba_bf, sT * sK, 0u);
                pk_mtl_encode_gemm(c, (__bridge void *)enc, &bw, &bf, &ba_bf, &bo, &bo,
                                   sR, sK, sT, sR, 0u, 0u, 0u, 0u);
                [enc endEncoding];
            }
            if (pk_mtl_cb_commit_wait(c, cb) == 0) {
                const float *got = (const float *)bo.ptr;
                int bad = 0;
                for (uint32_t t = 0; t < sT && !bad; t++) {
                    for (uint32_t r = 0; r < sR; r++) {
                        float acc = 0.0f;
                        for (uint32_t k = 0; k < sK; k++)
                            acc += (float)hw[(size_t)r * sK + k] * f32_round_bf16(haf[(size_t)t * sK + k]);
                        float ref = acc * hws[r];
                        float g = got[(size_t)t * sR + r];
                        if (!isfinite(g) || fabsf(g - ref) > 1e-4f + 1e-4f * fabsf(ref)) {
                            bad = 1;
                            break;
                        }
                    }
                }
                sane = !bad;
            }
        }

        if (sane && sanity_only) {
            gmac = 1.0;
        } else if (sane) {
            memset(bw.ptr, 1, (size_t)R * K);
            memset(ba_bf.ptr, 0, (size_t)T * K * 2u);
            double best = 1e30;
            int reps = 1;
            double p_start = pk_os_now();
            for (int r = 0; r < 20; r++) {
                double t0 = pk_os_now();
                void *tcb = pk_mtl_cb_begin(c);
                if (!tcb) { best = 1e30; break; }
                @autoreleasepool {
                    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)tcb;
                    id<MTLComputeCommandEncoder> enc = [mcb computeCommandEncoder];
                    for (int k = 0; k < reps; k++)
                        pk_mtl_encode_gemm(c, (__bridge void *)enc, &bw, &bf, &ba_bf, &bo, &bo,
                                           R, K, T, R, 0u, 0u, 0u, 0u);
                    [enc endEncoding];
                }
                if (pk_mtl_cb_commit_wait(c, tcb) != 0) {
                    best = 1e30;
                    break;
                }
                double dt = (pk_os_now() - t0) / (double)reps;
                if (r == 0) {
                    if (dt < 0.0005) reps = 20;
                    else if (dt < 0.002) reps = 10;
                    else if (dt < 0.008) reps = 4;
                    else reps = 2;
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

    pk_mtl_buf_free(c, &bw);
    pk_mtl_buf_free(c, &bf);
    pk_mtl_buf_free(c, &ba_f);
    pk_mtl_buf_free(c, &ba_bf);
    pk_mtl_buf_free(c, &bo);
    return gmac;
}

static const char *tier_label(int tier, int has_apple10) {
    if (tier == PK_MTL_TIER_1_W8_BF16)
        return has_apple10 ? "tier1-w8-bf16 (Metal 4 NAX)" : "tier1-w8-bf16 (Metal 4)";
    return "";
}

/* ----------------------------------------------------- singleton probe --- */

static int         g_probed     = 0;
static int         g_probe_lost = 0;
static int         g_reopens    = 0;
static int         g_attempts   = 0;
static pk_gpu_info g_verdict;
static int         g_best_idx   = -1;
static int         g_best_tier  = PK_MTL_TIER_NONE;
static pk_mtl_ctx  g_ctx0;
static pk_mtl_ctx *g_cur        = &g_ctx0;
static pk_mtl_ctx *g_retired    = NULL;
/* this thread holds g_mtl_mu for a probe, so mark_lost must not take it */
static _Thread_local int tl_in_probe = 0;

void pk_mtl_mark_lost(pk_mtl_ctx *c, const char *why) {
    if (!c) return;
    atomic_store(&c->lost, 1);
    if (!tl_in_probe) mtl_lock();
    if (c == g_cur) {
        g_cur->info.status = PK_GPU_REJECTED;
        g_cur->info.asr    = 0;
        g_cur->info.diar   = 0;
        snprintf(g_cur->info.reason, sizeof g_cur->info.reason, "%s",
                 why ? why : "it stopped answering");
    }
    if (!tl_in_probe) mtl_unlock();
}

static id<MTLDevice> pick_device(int idx) {
#if TARGET_OS_OSX
    NSArray<id<MTLDevice>> *devs = MTLCopyAllDevices();
    if (idx < 0) idx = 0;
    if ((NSUInteger)idx < devs.count) return devs[(NSUInteger)idx];
    return nil;
#else
    return idx <= 0 ? MTLCreateSystemDefaultDevice() : nil;
#endif
}

static int open_device_ctx(pk_mtl_ctx *c, int dev_idx) {
    if (@available(macOS 26.0, iOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = pick_device(dev_idx);
            if (!dev) return -1;
            if (![dev supportsFamily:MTLGPUFamilyMetal4]) return -1;
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (!q) return -1;

            c->dev             = (void *)CFBridgingRetain(dev);
            c->queue           = (void *)CFBridgingRetain(q);
            c->has_metal4      = 1;
            c->has_apple10     = [dev supportsFamily:MTLGPUFamilyApple10] ? 1 : 0;
#ifdef __MAC_27_0
            c->has_apple11     = [dev supportsFamily:MTLGPUFamilyApple11] ? 1 : 0;
#else
            c->has_apple11     = 0;
#endif
            c->max_working_set = (uint64_t)dev.recommendedMaxWorkingSetSize;
            const char *dn = dev.name.UTF8String;
            c->split_target_tgs = (dn && (strstr(dn, "Ultra") || strstr(dn, "Max"))) ? 512u
                                : (dn && strstr(dn, "Pro")) ? 256u : 128u;
            atomic_store(&c->lost, 0);

            if (pk_mtl_buf_alloc(c, &c->stall_sink, 16u) != 0 || load_psos(c) != 0) {
                pk_mtl_buf_free(c, &c->stall_sink);
                unload_psos(c);
                CFBridgingRelease(c->queue); c->queue = NULL;
                CFBridgingRelease(c->dev);   c->dev   = NULL;
                return -1;
            }
            return 0;
        }
    }
    return -1;
}

/* Whether device idx has Neural Accelerators; its name in dname, empty where
 * there is no Metal 4 device. */
static int family_apple10(int idx, char *dname, size_t n) {
    dname[0] = 0;
    if (@available(macOS 26.0, iOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = pick_device(idx);
            if (!dev || ![dev supportsFamily:MTLGPUFamilyMetal4]) return 0;
            snprintf(dname, n, "%s", dev.name.UTF8String);
            return [dev supportsFamily:MTLGPUFamilyApple10] ? 1 : 0;
        }
    }
    return 0;
}

static void close_device_ctx(pk_mtl_ctx *c) {
    if (!c) return;
    if (!atomic_load(&c->lost)) {
        pk_mtl_buf_free(c, &c->stall_sink);
        unload_psos(c);
        @autoreleasepool {
            if (c->queue) { CFBridgingRelease(c->queue); c->queue = NULL; }
            if (c->dev)   { CFBridgingRelease(c->dev);   c->dev   = NULL; }
        }
    } else {
        c->queue = NULL;
        c->dev   = NULL;
    }
}

/* Table-verified idle Metal 4 NAX GEMM rates (matching cu_device.c
 * k_cu_unified[] and vk_device.c k_unified_devs[]) so verified boards run only
 * the ~2 ms 64x64x64 sanity check and expose a load-invariant info->gpu_gmac
 * to pk_probe_gpu. Unlisted Apple10+ chips (e.g. M5/M5 Pro/M5 Max, M6 Pro/Max/
 * Ultra, A19+) time the GPU GEMM without racing the CPU while still adopting
 * deterministically. */
static double verified_gmac(const char *dname) {
    if (!dname) return 0.0;
    if (!strcmp(dname, "Apple M5 Ultra")) return 42600.0; /* gpu/CLIMB.md: 42,119-42,844 in 8 probes */
    if (!strcmp(dname, "Apple M6"))       return  9600.0; /* gpu/CLIMB.md:  9,551- 9,678 in 7 probes */
    return 0.0;
}

/* The rate from which the GPU outruns the same Mac's Neural Engine (info->asr
 * 2). Over AliceBench's 10,731 s, two chips measured (gpu/CLIMB.md, "Metal
 * against the Neural Engine"): at the M6's 9,600 the Neural Engine is ahead
 * with all four recognizers, by 1.09x (Ultra) to 1.22x (the 2B); at the M5
 * Ultra's 42,600 the GPU is, by 1.25x (nano) to 3.6x (GigaAM), though that
 * chip has two Neural Engines. No chip between has been measured: this is the
 * rate at which the M6's widest gap would have closed, and a third more. */
#define PK_MTL_OVER_ANE_GMAC 16000.0

static void run_probe_body_locked(void) {
    memset(g_cur, 0, sizeof *g_cur);
    pk_gpu_info *info = &g_cur->info;
    info->status = PK_GPU_NONE;

    const int tier_env = pk_env_int("PIQUITO_GPU_TIER", 0);
    if (tier_env >= 2) {
        snprintf(info->reason, sizeof info->reason, "PIQUITO_GPU_TIER=%d is a Vulkan tier", tier_env);
        return;
    }

    if (@available(macOS 26.0, iOS 26.0, *)) {
        int want_dev = pk_env_int("PIQUITO_GPU_DEV", 0);
        /* A GPU without Neural Accelerators (M1 to M4) is declined by its
         * family alone, before the shaders are compiled: they are for a run
         * that asks for the GPU (pk_mtl_acquire compiles them then). The
         * device is named first, so that what goes wrong after it is said of
         * a GPU that is there (tests/mtlcheck fails on that, and skips where
         * there is none). */
        const int has_nax = family_apple10(want_dev, info->device, sizeof info->device);
        if (!info->device[0]) {
            snprintf(info->reason, sizeof info->reason, "no Metal 4 GPU device");
            return;
        }
        snprintf(info->api, sizeof info->api, "metal");
        if (tier_env != 1 && !has_nax) {
            g_best_idx   = want_dev;
            g_best_tier  = PK_MTL_TIER_1_W8_BF16;
            info->status = PK_GPU_REJECTED;
            snprintf(info->driver, sizeof info->driver, "Metal 4 (Apple9 or earlier)");
            snprintf(info->reason, sizeof info->reason,
                     "pre-M5 GPU without Neural Accelerators; use --gpu to force");
            return;
        }
        if (open_device_ctx(g_cur, want_dev) != 0) {
            snprintf(info->reason, sizeof info->reason, "its Metal 4 kernels did not compile");
            info->status = PK_GPU_REJECTED;
            return;
        }
        char dname[128] = "Apple GPU";
        @autoreleasepool {
            id<MTLDevice> dev = (__bridge id<MTLDevice>)g_cur->dev;
            snprintf(dname, sizeof dname, "%.127s", dev.name.UTF8String);
        }

        /* Skip the CPU+GPU startup timing race on normal runs: verified
         * Apple10+ boards run only the ~2 ms 64x64x64 sanity check and use
         * verified_gmac(dname), and unlisted Apple10+ chips time the GPU GEMM
         * alone so background Metal load or DVFS idle clocks never flip an
         * Apple10+ NAX GPU back to CPU mid-session (same policy as cu_device.c
         * GB10/N1X and vk_device.c k_unified_devs[]). PIQUITO_GPU_TIER=1 runs
         * the full CPU+GPU timed probe for explicit throughput inspection. */
        const int timed = (tier_env == 1);
        const double ref_gmac = (!timed && g_cur->has_apple10) ? verified_gmac(dname) : 0.0;
        const int time_gpu = timed || (g_cur->has_apple10 && ref_gmac <= 0.0);
        double cpu_gmac = timed ? pk_gpu_cpu_gmac() : 0.0;
        double gpu_gmac = probe_tier(g_cur, time_gpu ? 0 : 1);

        if (atomic_load(&g_cur->lost)) {
            g_probe_lost = 1;
            info->status = PK_GPU_REJECTED;
            snprintf(info->api,    sizeof info->api,    "metal");
            snprintf(info->device, sizeof info->device, "%s", dname);
            snprintf(info->reason, sizeof info->reason, "it did not finish a submission");
            return;
        }
        if (gpu_gmac <= 0.0) {
            close_device_ctx(g_cur);
            snprintf(info->api,    sizeof info->api,    "metal");
            snprintf(info->device, sizeof info->device, "%s", dname);
            info->status = PK_GPU_REJECTED;
            snprintf(info->reason, sizeof info->reason, "Metal 4 GEMM probe failed");
            return;
        }

        g_best_idx  = want_dev;
        g_best_tier = PK_MTL_TIER_1_W8_BF16;
        g_cur->pinned_tier = timed ? PK_MTL_TIER_1_W8_BF16 : 0;

        snprintf(info->api,    sizeof info->api,    "metal");
        snprintf(info->device, sizeof info->device, "%s", dname);
        snprintf(info->driver, sizeof info->driver, "Metal 4 (%s)",
                 g_cur->has_apple11 ? "Apple11 NAX" :
                 g_cur->has_apple10 ? "Apple10 NAX" : "Apple9");
        snprintf(info->tier,   sizeof info->tier,   "%s", tier_label(g_best_tier, g_cur->has_apple10));
        info->gpu_gmac = time_gpu ? gpu_gmac : ref_gmac;
        info->cpu_gmac = cpu_gmac;
        info->exact    = 0;

        /* Auto-adopt on Apple10+ GPUs (M5/M6/A19+ hardware Neural Accelerators,
         * measured 1.9-5.4x faster than CPU SME2 from base M6 to M5 Ultra in
         * gpu/CLIMB.md). Pre-M5 Apple9 GPUs stay on CPU/ANE unless forced with
         * --gpu or PIQUITO_GPU_TIER=1. */
        g_cur->tier  = g_best_tier;
        info->status = PK_GPU_ACTIVE;
        info->diar   = 1;
        info->asr    = info->gpu_gmac >= PK_MTL_OVER_ANE_GMAC ? 2 : 1;
        if (timed && cpu_gmac > 0.0)
            snprintf(info->reason, sizeof info->reason,
                     "GPU %.0f vs CPU %.0f GMAC/s (%.1fx)", gpu_gmac, cpu_gmac, gpu_gmac / cpu_gmac);
        else if (timed)
            snprintf(info->reason, sizeof info->reason,
                     "Metal 4 GPU timed at %.0f GMAC/s", gpu_gmac);
        else
            snprintf(info->reason, sizeof info->reason,
                     "%s Neural Accelerators (verified by gpu/CLIMB.md)",
                     g_cur->has_apple11 ? "Apple11" : "Apple10");
    } else {
        snprintf(info->reason, sizeof info->reason, "Metal 4 needs macOS 26 or iOS 26, or later");
    }
}

static void run_probe_locked(void) {
    if (g_probed) return;
    g_probed = 1;
    tl_in_probe = 1;
    run_probe_body_locked();
    tl_in_probe = 0;
    g_verdict = g_cur->info;
}

#define PK_MTL_REOPENS 3
static int reopen_locked(void) {
    if (g_probe_lost || g_best_idx < 0)
        return -1;
    if (g_attempts >= PK_MTL_REOPENS) {
        snprintf(g_cur->info.reason, sizeof g_cur->info.reason,
                 "it stopped answering %d times in this run", g_reopens + 1);
        g_cur->info.status = PK_GPU_REJECTED;
        g_cur->info.asr = g_cur->info.diar = 0;
        return -1;
    }
    pk_mtl_ctx *nc = calloc(1, sizeof *nc);
    if (!nc) return -1;
    g_attempts++;
    if (open_device_ctx(nc, g_best_idx) != 0) {
        free(nc);
        g_cur->info.status = PK_GPU_REJECTED;
        g_cur->info.asr = g_cur->info.diar = 0;
        snprintf(g_cur->info.reason, sizeof g_cur->info.reason, "Metal reopen failed");
        return -1;
    }
    nc->tier = g_best_tier;
    nc->info = g_verdict;

    g_cur->retired_next = g_retired;
    g_retired = g_cur;
    g_cur = nc;
    g_reopens++;
    return 0;
}

int pk_mtl_probe(pk_gpu_info *out) {
    mtl_lock();
    run_probe_locked();
    if (out) *out = g_cur->info;
    const int again = atomic_load(&g_cur->lost) && !g_probe_lost && g_best_idx >= 0
                   && g_attempts < PK_MTL_REOPENS && g_verdict.status == PK_GPU_ACTIVE;
    mtl_unlock();
    return again;
}

pk_mtl_ctx *pk_mtl_acquire(int force, pk_gpu_info *info_out) {
    mtl_lock();
    run_probe_locked();
    if (atomic_load(&g_cur->lost)) {
        if (!(force || g_verdict.status == PK_GPU_ACTIVE) || reopen_locked() != 0) {
            if (info_out) *info_out = g_cur->info;
            mtl_unlock();
            return NULL;
        }
    }
    if (!g_cur->dev && force && g_best_idx >= 0 && !g_probe_lost) {
        /* asked for on a GPU the probe declined unopened: its first compile, and the same check of its arithmetic */
        if (open_device_ctx(g_cur, g_best_idx) == 0) {
            tl_in_probe = 1;
            const int sane = probe_tier(g_cur, 1) > 0.0;
            tl_in_probe = 0;
            if (sane) {
                g_cur->tier = g_best_tier;
            } else {
                close_device_ctx(g_cur);
                g_probe_lost = 1;
                snprintf(g_cur->info.reason, sizeof g_cur->info.reason, "Metal 4 GEMM probe failed");
            }
        } else {
            g_probe_lost = 1;
            snprintf(g_cur->info.reason, sizeof g_cur->info.reason, "its Metal 4 kernels did not compile");
        }
    }
    pk_mtl_ctx *ret = NULL;
    if (g_cur->dev && (g_cur->info.status == PK_GPU_ACTIVE || force))
        ret = g_cur;
    if (info_out) {
        *info_out = g_cur->info;
        if (ret) {
            info_out->status = PK_GPU_ACTIVE;
            snprintf(info_out->tier, sizeof info_out->tier, "%s",
                     tier_label(ret->tier, ret->has_apple10));
        }
    }
    mtl_unlock();
    return ret;
}

int pk_mtl_context_info(const pk_mtl_ctx *c, const pk_gpu_info *info, pk_gpu_info *out) {
    int lost = c ? atomic_load(&c->lost) : 1;
    if (out) {
        *out = *info;
        if (lost) {
            out->status = PK_GPU_REJECTED;
            out->asr = 0;
            out->diar = 0;
            mtl_lock();
            const char *why = (c && c->info.reason[0]) ? c->info.reason : "it did not finish a submission";
            snprintf(out->reason, sizeof out->reason, "%s", why);
            mtl_unlock();
        }
    }
    return !lost;
}

void pk_mtl_model_release(const pk_model *m) {
    pk_mtl_parakeet_release(m);
    pk_mtl_diar_release(m);
    pk_mtl_cohere_release(m);
    pk_mtl_gigaam_release(m);
    pk_mtl_qwen_release(m);
}
