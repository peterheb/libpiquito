/* core/probe.h: lightweight CPU + GPU speed probe for the catalog's
 * transcribers, before any model is downloaded.
 *
 * Instead of constructing fake .pkf model files and running full audio
 * chunks through the engine (which took 1.3-4.8 s on a desktop, 21 s on a
 * Pi 3B+, and 265-675 MB of memory), this probe times six short, lane-
 * scheduled micro-benchmarks of the actual engine kernels over one shared
 * 16 MB weight slab (~35-50 ms desktop, ~70-150 ms Pi, ~23-33 MB peak):
 *
 *   0. Multi-lane int8 encoder GEMM (pk_gemm_on, including packed SME paths),
 *      cycling across 8 slices of a 16 MB slab so large-L2 cores stream from
 *      L3/DRAM like real model layers;
 *   1. Multi-lane FP32 attention (pk_k_gemm_f32 Q*K^T, pk_k_softmax, P*V);
 *   2. Multi-lane Conformer vectorized non-GEMM ops (LayerNorm, SiLU, GLU,
 *      depthwise conv, activation quantization);
 *   3. Multi-lane GigaAM non-GEMM ops (pk_k_swish, RoPE + pk_k_gate,
 *      pk_k_rmsnorm, frame-by-frame conv with pk_k_gate + pk_k_swish,
 *      pk_quantize_on) — using the real backend/kernels.h kernels;
 *   4. Multi-lane subsampling FP32 conv3x3s2 (conv0 + dw1);
 *   5. Cohere CPU decoder: batched int8 GEMM (T=6 streaming weights) plus
 *      unbatched per-token cross-attention (q8 K + softmax + f32 V).
 *
 * On GPUs (CUDA, Metal, and Vulkan), pk_probe_gpu reuses pk_gpu_asr_probe's
 * already-measured (or table-verified) GEMM rate and available VRAM together
 * with the CPU probe's rates — adding zero model weight uploads and zero extra
 * shader compilations. NPUs (Core ML, QNN) are not probed at runtime; apps
 * use the precalculated catalog speeds in models.json (ed_speed). */
#include "probe.h"
#include "asr.h"
#include "cohere.h"
#include "gpu.h"
#include "kernels.h"
#include "os.h"
#include "passes.h"
#include "pool.h"
#include "vmath.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* 3-constant universal Amdahl + Cohere decode/align GPU model (fitted and
 * cross-validated across 19 lab GPUs / 59 measurements / 66 pairs by
 * tools/probe_fit.py; --check verifies these defines stay in sync):
 *   t_enc  = (speech * q8_gmac) / (PR_GPU_EFF * gpu_gmac) + PR_GPU_TFIX + t_cpu_ov
 *   t_wall = t_enc + PR_GPU_DEC * (dec_w_gb / 0.0744)  (Cohere on GPU dec) */
#define PR_GPU_EFF  0.64
#define PR_GPU_TFIX 0.00045
#define PR_GPU_DEC  0.00035

/* splitmix64: deterministic pseudo-random bytes so no backend sees zeros */
static uint64_t mix64(uint64_t *s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/* Portable 64-byte aligned allocation (works on POSIX, Windows, Android 24) */
typedef struct {
    void *raw;
    void *ptr;
} abuf;

static int abuf_alloc(abuf *a, size_t n) {
    a->raw = malloc((n ? n : 64u) + 64u);
    if (!a->raw) {
        a->ptr = NULL;
        return -1;
    }
    a->ptr = (void *)(((uintptr_t)a->raw + 63u) & ~(uintptr_t)63u);
    return 0;
}

static void abuf_free(abuf *a) {
    free(a->raw);
    a->raw = NULL;
    a->ptr = NULL;
}

static int lane_share(int nth, int j, int k) { return nth / k + (j < nth % k); }

/* ------------------------------------------- model analytical work table --- */

/* Each catalog transcriber's work per second of AliceBench audio (10,731 s),
 * derived from .pkf headers and checked by tools/probe_models.py --check:
 *   speech      encoder audio / book audio (>1 for transducers with retry,
 *               <1 for Cohere's VAD; counted over AliceBench 2026-12-20)
 *   q8_gmac     encoder int8 GEMM GMAC per second of encoder input
 *   att_gfmac   encoder FP32 attention GFMAC per second of encoder input
 *               (at AliceBench's ~28.6 s average chunk length)
 *   vec_l128    Conformer vectorized non-GEMM work, in 128-frame D=1024
 *               layer units per second of encoder input
 *   ga_l128     GigaAM non-GEMM work, in 128-frame D=1024 layer units
 *   sub_mul     subsampling + mel + VAD (+ aligner) overhead relative to
 *               Phase 4's conv0+dw1 unit: 1.00 Parakeet (PROFILE=1 M4 Pro),
 *               1.15 GigaAM (docs/GIGAAM.md:721 frontend + RNN-T), 1.45
 *               Cohere (docs/COHERE.md:533 subsampling + bridge + align taps)
 *   is_cohere   1 for encoder-decoder models (pipelined on >=5 CPU threads)
 *   enc_work    n_layers * d_model^2 (passed to pk_cohere_dec_threads)
 *   dec_layers  Cohere decoder layer count (4 nano, 8 2B)
 *   dec_w_gb    Cohere decoder + tied head Q8 weights in GB per batched step
 *   dec_tok_s   AliceBench generated tokens per second of book audio
 *   enc_mb      MiB of int8 weights the GPU encoder uploads (rows x cols of
 *               the tensors gpu/'s estimate_weight_elems counts; FP16 tiers
 *               twice that)
 *   dec_mb      MiB of int8 weights a Cohere decoder adds on the GPU: bridge,
 *               head and decoder layers (vk_cohere.c's
 *               estimate_dec_weight_elems; cu_cohere.c counts them with the
 *               encoder). tools/probe_models.py --check holds both to the
 *               .pkf to the MiB. */
typedef struct {
    const char *name;
    double   speech;
    double   q8_gmac;
    double   att_gfmac;
    double   vec_l128;
    double   ga_l128;
    double   sub_mul;
    int      is_cohere;
    size_t   enc_work;
    int      dec_layers;
    double   dec_w_gb;
    double   dec_tok_s;
    uint64_t enc_mb;
    uint64_t dec_mb;
} model_spec;

static const model_spec MODELS[] = {
    /* Parakeet family: 24L Conformer, D=1024, FF=4096, 80 ms frames (12.5 fps).
     * 24 * 24M * 12.5 = 7.20 GMAC + att.pos (R=2T: +0.315) + sub/misc (+0.425) = 7.94.
     * Rel-pos attention: 3 * T^2 * D * 24 / 28.6 s at T=358 = 0.330 GFMAC/s. */
    { "parakeet-ultra",             1.0438,  7.94, 0.330, 2.344, 0.000, 1.00, 0,        0u, 0, 0.0000, 0.000,  580u,   0u },
    { "parakeet-tdt-0.6b-v3",       1.0520,  7.94, 0.330, 2.344, 0.000, 1.00, 0,        0u, 0, 0.0000, 0.000,  580u,   0u },
    { "parakeet-tdt-0.6b-v2",       1.0525,  7.94, 0.330, 2.344, 0.000, 1.00, 0,        0u, 0, 0.0000, 0.000,  580u,   0u },
    /* Haas-ja-v1.5: Parakeet's encoder and chunks; its prediction network's step
     * is 6 us on an M4 Pro (backend/neon-dp/CLIMB.md), five a second of speech. */
    { "haas-ja-v1.5",               1.0438,  7.94, 0.330, 2.344, 0.000, 1.00, 0,        0u, 0, 0.0000, 0.000,  580u,   0u },
    /* GigaAM Multilingual v2: 3-stack Zapformer (7L D=1024 @ 40 ms, 12L D=1280 @ 80 ms,
     * 6L D=1024 @ 40 ms). Q8 = 13.68 + 0.32 fe/proj/fusion = 14.00 GMAC/s.
     * Attention: 13L@T=700 (0.466) + 12L@T=350 (0.134) = 0.600 GFMAC/s. */
    { "gigaam-multilingual-v2",     1.0536, 14.00, 0.600, 0.000, 4.004, 1.15, 0,        0u, 0, 0.0000, 0.000,  734u,   0u },
    /* Cohere Transcribe 2 nano: 24L D=768 FF=2304 @ 80 ms + 4L D=1024 decoder (74.4 MB). */
    { "cohere-transcribe-2.0-nano", 0.9970,  4.67, 0.161, 1.758, 0.000, 1.45, 1, 14155776u, 4, 0.0744, 3.691,  341u,  81u },
    /* Cohere Transcribe 2 2B: 48L D=1280 FF=3840 @ 80 ms + 8L D=1024 decoder (132.0 MB). */
    { "cohere-transcribe-2.0",      0.9970, 25.03, 0.538, 5.859, 0.000, 1.45, 1, 78643200u, 8, 0.1320, 3.689, 1880u, 145u },
};

static const size_t N_MODELS = sizeof MODELS / sizeof *MODELS;

/* The spec of the catalog transcriber named name, or NULL */
static const model_spec *spec_of(const char *name) {
    for (size_t i = 0; name && i < N_MODELS; i++)
        if (!strcmp(MODELS[i].name, name))
            return &MODELS[i];
    return NULL;
}

/* ------------------------------------------- multi-lane CPU micro-probe --- */

enum {
    PR_PHASE_Q8  = 0,
    PR_PHASE_ATT = 1,
    PR_PHASE_VEC = 2,
    PR_PHASE_GA  = 3,
    PR_PHASE_SUB = 4
};

/* Shared weight slab: 8 slices of 2048 x 1024 = 16 MB (exceeds per-core L2
 * caches while staying small enough for a 905 MB Pi 3B+ and mobile apps). */
#define PR_SLICE_R   2048u
#define PR_SLICE_K   1024u
#define PR_N_SLICES  8u
#define PR_T_Q8      128u
#define PR_T_ATT     256u
#define PR_DK_ATT    128u
#define PR_T_VEC     128u
#define PR_D_VEC     1024u

typedef struct {
    pk_pool  *pool;
    pk_packed pk;
    abuf      b_big, b_x, b_act, b_aux, b_pkx, b_pkd;
    float    *big;    /* 524,288 floats (2.0 MB), reused across phases */
    float    *x;      /* 262,144 floats (1.0 MB) */
    int8_t   *aq;     /* 128 * 4096 int8 */
    float    *ad;     /* 128 * 128 floats */
    float    *kp, *vp, *sc;
    double    dt;
    int       iters;
} pr_lane;

typedef struct {
    const int8_t *w;
    const float  *ws;
    const float  *ln_w, *ln_b, *dw_w, *dw_b, *sub_w, *sub_b;
    int           n_lanes;
    pr_lane       lanes[PK_LANES_MAX];
    double        target_s, max_s;
    _Atomic int   ready;
    _Atomic int   stop;
    int           phase;
} pr_ctx;

static void pr_barrier(pr_ctx *c) {
    if (c->n_lanes <= 1)
        return;
    const int arrived = atomic_fetch_add_explicit(&c->ready, 1, memory_order_acq_rel) + 1;
    if (arrived < c->n_lanes) {
        while (atomic_load_explicit(&c->ready, memory_order_acquire) < c->n_lanes) {
#if defined(__aarch64__)
            __asm__ __volatile__("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }
    }
}

/* Phase 1: FP32 Attention (Q*K^T + softmax + P*V, 4 heads, T=256, dk=128) */
typedef struct {
    pr_lane *l;
    uint32_t T, Tp, dk, H;
} pr_att_arg;

static void pr_att_item(void *arg, int item, int th) {
    const pr_att_arg *a = arg;
    const uint32_t T = a->T, Tp = a->Tp, dk = a->dk;
    const uint32_t nb = (T + 15u) / 16u;
    const uint32_t h = (uint32_t)item / nb, i0 = ((uint32_t)item % nb) * 16u;
    const uint32_t nq = (i0 + 16u <= T) ? 16u : (T - i0);
    float *sc = a->l->sc + (size_t)th * 16u * Tp;
    const float scale = 1.0f / sqrtf((float)dk);
    pk_k_gemm_f32(sc, Tp, a->l->kp, dk, Tp, dk,
                  a->l->big + (size_t)i0 * 1024u + (size_t)h * dk, 1024u, nq, NULL, 0, 0);
    for (uint32_t i = 0; i < nq; i++)
        pk_k_softmax(sc + (size_t)i * Tp, T, scale);
    pk_k_gemm_f32(a->l->x + (size_t)i0 * 1024u + (size_t)h * dk, 1024u,
                  a->l->vp, T, dk, T, sc, Tp, nq, NULL, 0, 0);
}

/* Phases 2, 3, 4 argument */
typedef struct {
    pr_lane      *l;
    const pr_ctx *c;
    uint32_t      T, D;
} pr_vec_arg;

/* Phase 2: Conformer vectorized layer ops */
static void pr_ln_item(void *arg, int i, int th) {
    (void)th;
    const pr_vec_arg *a = arg;
    const uint32_t t0 = (uint32_t)i * 16u, nt = (t0 + 16u <= a->T) ? 16u : (a->T - t0);
    pk_k_layernorm(a->l->x + (size_t)t0 * a->D, a->D, a->l->x + (size_t)t0 * a->D, a->D,
                   nt, a->D, a->c->ln_w, a->c->ln_b, 1e-5f);
}

static void pr_silu_item(void *arg, int i, int th) {
    (void)th;
    const pr_vec_arg *a = arg;
    const uint32_t t0 = (uint32_t)i * 16u, nt = (t0 + 16u <= a->T) ? 16u : (a->T - t0);
    pk_k_silu(a->l->big + (size_t)t0 * (4u * a->D), (size_t)nt * 4u * a->D);
}

static void pr_glu_item(void *arg, int i, int th) {
    (void)th;
    const pr_vec_arg *a = arg;
    const uint32_t t0 = (uint32_t)i * 16u, nt = (t0 + 16u <= a->T) ? 16u : (a->T - t0);
    pk_k_glu(a->l->x + (size_t)t0 * a->D, a->D, a->l->big + (size_t)t0 * 2u * a->D,
             2u * a->D, nt, a->D);
}

static void pr_dw_item(void *arg, int i, int th) {
    (void)th;
    const pr_vec_arg *a = arg;
    const uint32_t c0 = (uint32_t)i * 64u, nc = (c0 + 64u <= a->D) ? 64u : (a->D - c0);
    pk_k_dwconv(a->l->big + c0, a->D, a->l->x + c0, a->D, a->T, nc,
                a->c->dw_w + (size_t)c0 * 9u, a->c->dw_b + c0, 9u);
}

/* Phase 3: GigaAM layer ops calling backend/kernels.h (pk_k_swish, pk_k_gate,
 * pk_k_rmsnorm) directly, matching core/gigaam.c's kernel paths. */
static const float PR_GA_SWISH_R[4] = { 0.683202862739563f, -0.31602001190185547f,
                                        -0.012898006476461887f, 0.133248575988922f };

static void pr_ga_swish_item(void *arg, int i, int th) {
    (void)th;
    const pr_vec_arg *a = arg;
    const size_t n = (size_t)a->T * 4u * a->D;
    const size_t i0 = (size_t)i * 4096u, i1 = i0 + 4096u < n ? i0 + 4096u : n;
    pk_k_swish(a->l->big + i0, i1 - i0, PR_GA_SWISH_R);
}

static void pr_ga_gate_item(void *arg, int i, int th) {
    (void)th;
    const pr_vec_arg *a = arg;
    const uint32_t t0 = (uint32_t)i * 16u, t1 = t0 + 16u < a->T ? t0 + 16u : a->T;
    const uint32_t D = a->D;
    for (uint32_t t = t0; t < t1; t++) {
        float *xt = a->l->x + (size_t)t * D;
        const float *gt = a->l->big + (size_t)t * 2u * D;
        for (uint32_t d = 0; d < D; d += 2u) {
            const float q0 = xt[d], q1 = xt[d + 1u];
            xt[d]      = q0 * 0.8f - q1 * 0.6f;
            xt[d + 1u] = q0 * 0.6f + q1 * 0.8f;
        }
        pk_k_gate(xt, xt, gt, D);
        pk_k_gate(xt, xt, gt + D, D);
    }
}

static void pr_ga_rms_item(void *arg, int i, int th) {
    (void)th;
    const pr_vec_arg *a = arg;
    const uint32_t t0 = (uint32_t)i * 16u, nt = (t0 + 16u <= a->T) ? 16u : (a->T - t0);
    pk_k_rmsnorm(a->l->x + (size_t)t0 * a->D, a->D, a->l->x + (size_t)t0 * a->D, a->D,
                 nt, a->D, a->c->ln_w, 1e-5f);
}

static void pr_ga_conv_item(void *arg, int i, int th) {
    (void)th;
    const pr_vec_arg *a = arg;
    const uint32_t D = a->D, T = a->T, K = 5u, rad = 2u;
    const uint32_t c0 = (uint32_t)i * 64u, c1 = c0 + 64u < D ? c0 + 64u : D, nc = c1 - c0;
    const float inv_t = 1.0f / (float)T;
    float wm[64], y[64];
    for (uint32_t c = c0; c < c1; c++) {
        float sum = 0.0f;
        for (uint32_t t = 0; t < T; t++)
            sum += a->l->big[(size_t)t * 2u * D + c];
        wm[c - c0] = (sum * inv_t) * a->c->ln_w[c];
    }
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t c = c0; c < c1; c++) {
            const float *dw = a->c->dw_w + (size_t)c * K;
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; k++) {
                const int ti = (int)t + (int)k - (int)rad;
                if (ti >= 0 && (uint32_t)ti < T)
                    acc = pk_fmaf(dw[k], a->l->big[(size_t)ti * 2u * D + c], acc);
            }
            y[c - c0] = acc + a->c->dw_b[c] + wm[c - c0];
        }
        float *out = a->l->x + (size_t)t * D + c0;
        pk_k_gate(out, y, a->l->big + (size_t)t * 2u * D + D + c0, nc);
        pk_k_swish(out, nc, PR_GA_SWISH_R);
    }
}

/* Phase 4: Subsampling FP32 conv3x3s2 (conv0 1->256 + dw1 256->256 over 0.64 s) */
static void pr_sub_conv0(void *arg, int i, int th) {
    (void)th;
    const pr_vec_arg *a = arg;
    const uint32_t t0 = (uint32_t)i * 4u, t1 = t0 + 4u < 32u ? t0 + 4u : 32u;
    pk_k_conv3x3s2(a->l->big + (size_t)t0 * 64u * 256u, a->l->x, 0, 64u, 128u, 256u, 0,
                   a->c->sub_w, a->c->sub_b, 1, t0, t1);
}

static void pr_sub_dw1(void *arg, int i, int th) {
    (void)th;
    const pr_vec_arg *a = arg;
    const uint32_t u0 = (uint32_t)i * 2u, u1 = u0 + 2u < 16u ? u0 + 2u : 16u;
    pk_k_conv3x3s2(a->l->x + 8192u + (size_t)u0 * 32u * 256u, a->l->big, 0, 32u, 64u, 256u, 1,
                   a->c->sub_w, a->c->sub_b, 0, u0, u1);
}

static void run_unit(pr_ctx *c, int idx, int rep) {
    pr_lane *l = &c->lanes[idx];
    if (c->phase == PR_PHASE_Q8) {
        const uint32_t sl = ((uint32_t)idx * 3u + (uint32_t)rep) % PR_N_SLICES;
        const pk_act act = { l->aq, l->ad, PR_SLICE_K, 32u, PR_T_Q8 };
        const pk_q8 w1 = { c->w + (size_t)sl * PR_SLICE_R * PR_SLICE_K,
                           c->ws + (size_t)sl * PR_SLICE_R, PR_SLICE_R, PR_SLICE_K };
        pk_gemm_on(l->pool, pk_k_packs() ? &l->pk : NULL, l->big, PR_SLICE_R, &w1, NULL, &act, 0, NULL, NULL);
    } else if (c->phase == PR_PHASE_ATT) {
        const uint32_t Tp = (PR_T_ATT + 15u) & ~15u;
        pr_att_arg a = { l, PR_T_ATT, Tp, PR_DK_ATT, 4u };
        pk_pool_run(l->pool, pr_att_item, &a, (int)(a.H * ((PR_T_ATT + 15u) / 16u)));
    } else if (c->phase == PR_PHASE_VEC) {
        pr_vec_arg a = { l, c, PR_T_VEC, PR_D_VEC };
        const int nt16 = (int)((PR_T_VEC + 15u) / 16u);
        for (int k = 0; k < 5; k++)
            pk_pool_run(l->pool, pr_ln_item, &a, nt16);
        for (int k = 0; k < 2; k++)
            pk_pool_run(l->pool, pr_silu_item, &a, nt16);
        pk_pool_run(l->pool, pr_glu_item, &a, nt16);
        pk_pool_run(l->pool, pr_dw_item, &a, (int)((PR_D_VEC + 63u) / 64u));
        pk_act act = { l->aq, l->ad, PR_D_VEC, 32u, PR_T_VEC };
        for (int k = 0; k < 5; k++)
            pk_quantize_on(l->pool, &act, l->x, PR_D_VEC, PR_T_VEC, PR_D_VEC, 32u);
        pk_act hid = { l->aq, l->ad, 4u * PR_D_VEC, 32u, PR_T_VEC };
        for (int k = 0; k < 2; k++)
            pk_quantize_on(l->pool, &hid, l->big, 4u * PR_D_VEC, PR_T_VEC, 4u * PR_D_VEC, 32u);
    } else if (c->phase == PR_PHASE_GA) {
        pr_vec_arg a = { l, c, PR_T_VEC, PR_D_VEC };
        const int nt16 = (int)((PR_T_VEC + 15u) / 16u);
        const int n4k = (int)(((size_t)PR_T_VEC * 4u * PR_D_VEC + 4095u) / 4096u);
        for (int k = 0; k < 2; k++)
            pk_pool_run(l->pool, pr_ga_swish_item, &a, n4k);
        pk_pool_run(l->pool, pr_ga_gate_item, &a, nt16);
        for (int k = 0; k < 2; k++)
            pk_pool_run(l->pool, pr_ga_rms_item, &a, nt16);
        pk_pool_run(l->pool, pr_ga_conv_item, &a, (int)((PR_D_VEC + 63u) / 64u));
        pk_act act = { l->aq, l->ad, PR_D_VEC, 32u, PR_T_VEC };
        for (int k = 0; k < 4; k++)
            pk_quantize_on(l->pool, &act, l->x, PR_D_VEC, PR_T_VEC, PR_D_VEC, 32u);
        pk_act hid = { l->aq, l->ad, 4u * PR_D_VEC, 32u, PR_T_VEC };
        for (int k = 0; k < 2; k++)
            pk_quantize_on(l->pool, &hid, l->big, 4u * PR_D_VEC, PR_T_VEC, 4u * PR_D_VEC, 32u);
    } else if (c->phase == PR_PHASE_SUB) {
        pr_vec_arg a = { l, c, 32u, 256u };
        pk_pool_run(l->pool, pr_sub_conv0, &a, 8);
        pk_pool_run(l->pool, pr_sub_dw1, &a, 8);
    }
}

static void lane_worker(void *arg, int idx, int th) {
    (void)th;
    pr_ctx *c = arg;
    /* Warmup: at least 1 unit; on the first phase spin >=3 ms so idle DVFS
     * governors (amd-pstate, Intel HWP) ramp out of deep sleep before timing. */
    const double w0 = pk_os_now();
    int wr = 0;
    do {
        run_unit(c, idx, wr++);
    } while (c->phase == PR_PHASE_Q8 && wr < 64 && (pk_os_now() - w0) < 0.003);
    pr_barrier(c);
    const double t0 = pk_os_now();
    int it = 0;
    for (;;) {
        run_unit(c, idx, wr + it);
        it++;
        const double el = pk_os_now() - t0;
        if ((it >= 2 && el >= c->target_s) || el >= c->max_s) {
            atomic_store_explicit(&c->stop, 1, memory_order_release);
            break;
        }
        if (atomic_load_explicit(&c->stop, memory_order_acquire) && it >= 1)
            break;
    }
    c->lanes[idx].dt = pk_os_now() - t0;
    c->lanes[idx].iters = it;
}

static double run_phase(pk_pool *outer, pr_ctx *c, int phase, double target_s, double max_s) {
    c->phase = phase;
    c->target_s = target_s;
    c->max_s = max_s;
    atomic_store_explicit(&c->ready, 0, memory_order_relaxed);
    atomic_store_explicit(&c->stop, 0, memory_order_relaxed);
    if (c->n_lanes > 1)
        pk_pool_run(outer, lane_worker, c, c->n_lanes);
    else
        lane_worker(c, 0, 0);
    double total = 0.0;
    for (int i = 0; i < c->n_lanes; i++)
        if (c->lanes[i].dt > 0.0)
            total += (double)c->lanes[i].iters / c->lanes[i].dt;
    return total;
}

/* ------------------------------------------- Cohere CPU decoder probe --- */

typedef struct {
    const int8_t *ck;
    const float  *cks, *cv, *q;
    float        *o, *sc;
    uint32_t      A, Ap, dk;
} pr_xatt_arg;

static void pr_xatt_item(void *arg, int h, int th) {
    const pr_xatt_arg *a = arg;
    int8_t qq[128];
    float qd[4];
    pk_act qa = { qq, qd, a->dk, 32u, 1u };
    pk_k_quantize(&qa, a->q + (size_t)h * a->dk, a->dk);
    float *sc = a->sc + (size_t)th * a->Ap;
    pk_k_gemm_q8(sc, a->Ap, a->ck + (size_t)h * a->Ap * a->dk,
                 a->cks + (size_t)h * a->Ap, NULL, a->Ap, &qa, 0);
    pk_k_softmax(sc, a->A, 1.0f / sqrtf((float)a->dk));
    pk_k_gemm_f32(a->o + (size_t)h * a->dk, 1024u, a->cv + (size_t)h * a->A * a->dk,
                  a->A, a->dk, a->A, sc, a->Ap, 1u, NULL, 0, 0);
}

static int measure_dec(const int8_t *w, const float *ws, const int8_t *pat, int dec_th,
                       double *gb_s_out, double *xatt_ms_out) {
    pk_pool *p = pk_pool_new(dec_th);
    if (!p)
        return -1;
    const uint32_t T_dec = 6u;
    abuf baq = { 0 }, bad = { 0 }, bout = { 0 }, bcv = { 0 }, bsc = { 0 };
    const int ok = !abuf_alloc(&baq, (size_t)T_dec * PR_SLICE_K)
                && !abuf_alloc(&bad, (size_t)T_dec * (PR_SLICE_K / 32u) * sizeof(float))
                && !abuf_alloc(&bout, (size_t)T_dec * PR_SLICE_R * sizeof(float))
                && !abuf_alloc(&bcv, (size_t)8u * 352u * 128u * sizeof(float))
                && !abuf_alloc(&bsc, (size_t)pk_pool_threads(p) * 352u * sizeof(float));
    if (!ok) {
        pk_pool_free(p);
        abuf_free(&baq); abuf_free(&bad); abuf_free(&bout); abuf_free(&bcv); abuf_free(&bsc);
        return -1;
    }
    memcpy(baq.ptr, pat, (size_t)T_dec * PR_SLICE_K);
    float *ad = bad.ptr, *cv = bcv.ptr, *out = bout.ptr;
    for (size_t i = 0; i < (size_t)T_dec * (PR_SLICE_K / 32u); i++)
        ad[i] = 0.01f;
    for (size_t i = 0; i < (size_t)8u * 352u * 128u; i++)
        cv[i] = 0.02f;
    for (size_t i = 0; i < 1024u; i++)
        out[i] = 0.05f;

    const pk_act act = { baq.ptr, ad, PR_SLICE_K, 32u, T_dec };
    double t0 = 0.0;
    int slices = 0;
    for (int r = 0; r < 24; r++) {
        if (r == 2)
            t0 = pk_os_now();
        const uint32_t s = (uint32_t)r % PR_N_SLICES;
        const pk_q8 m = { w + (size_t)s * PR_SLICE_R * PR_SLICE_K,
                          ws + (size_t)s * PR_SLICE_R, PR_SLICE_R, PR_SLICE_K };
        pk_gemm_on(p, NULL, out, PR_SLICE_R, &m, NULL, &act, 0, NULL, NULL);
        if (r >= 2) {
            slices++;
            const double el = pk_os_now() - t0;
            if ((slices >= 4 && el >= 0.005) || el >= 0.015)
                break;
        }
    }
    const double dt_g = pk_os_now() - t0;
    const double slice_gb = (double)PR_SLICE_R * (double)PR_SLICE_K * 1e-9;
    *gb_s_out = dt_g > 0.0 ? ((double)slices * slice_gb) / dt_g : 1.0;

    pr_xatt_arg xa = { w, ws, cv, out, out + 1024u, bsc.ptr, 350u, 352u, 128u };
    int xreps = 0;
    for (int r = 0; r < 64; r++) {
        if (r == 2)
            t0 = pk_os_now();
        pk_pool_run(p, pr_xatt_item, &xa, 8);
        if (r >= 2) {
            xreps++;
            const double el = pk_os_now() - t0;
            if ((xreps >= 4 && el >= 0.003) || el >= 0.010)
                break;
        }
    }
    const double dt_x = pk_os_now() - t0;
    *xatt_ms_out = xreps > 0 ? 1e3 * dt_x / (double)xreps : 0.01;

    pk_pool_free(p);
    abuf_free(&baq); abuf_free(&bad); abuf_free(&bout); abuf_free(&bcv); abuf_free(&bsc);
    return 0;
}

/* ------------------------------------------- CPU + GPU estimation math --- */

size_t pk_probe_result_size(void) { return sizeof(pk_probe_result); }

int pk_probe_abs_bolts(double x) {
    return x >= PK_PROBE_BOLT_3 ? 3 : x >= PK_PROBE_BOLT_2 ? 2 : 1;
}

int pk_probe_bolts(double x, double max_x) {
    if (max_x <= 0)
        return pk_probe_abs_bolts(x);
    int b = x >= PK_PROBE_HYBRID_3 * max_x ? 3 : x >= PK_PROBE_HYBRID_2 * max_x ? 2 : 1;
    if (x < 1)
        b = 1;
    else if (x < PK_PROBE_BOLT_2 && b == 3)
        b = 2;
    if (x >= PK_PROBE_HYBRID_FAST && b == 1)
        b = 2;
    return b;
}

static void refresh_bolts(pk_probe_result *r) {
    double max_x = 0.0;
    for (int i = 0; i < r->n; i++)
        if (r->est[i].x > max_x)
            max_x = r->est[i].x;
    for (int i = 0; i < r->n; i++) {
        r->est[i].bolts = pk_probe_bolts(r->est[i].x, max_x);
        r->est[i].runs_well = r->est[i].x >= PK_PROBE_BOLT_2 ? 1 : 0;
    }
}

static void estimate_cpu(pk_probe_result *out) {
    const pk_probe_rates *rt = &out->rates;
    const int nth = out->threads;
    const double vec_s = rt->vec_ms_l128 * 1e-3;
    const double ga_s  = rt->ga_ms_l128 * 1e-3;
    const double sub_s = rt->sub_ms_s * 1e-3;
    const double dec_s_gb = rt->dec_gb_s > 0.0 ? 1.0 / rt->dec_gb_s : 1.0;
    const double xatt_s = rt->dec_xatt_ms * 1e-3;

    out->n = 0;
    for (size_t i = 0; i < N_MODELS && out->n < PK_PROBE_MAX; i++) {
        const model_spec *ms = &MODELS[i];
        double es = ms->speech * (
            ms->q8_gmac / rt->q8_gmac_s
            + ms->att_gfmac / rt->att_gfmac_s
            + ms->vec_l128 * vec_s
            + ms->ga_l128 * ga_s
            + ms->sub_mul * sub_s
        );
        double ds = 0.0, wall = es;
        if (ms->is_cohere) {
            const int dth = pk_cohere_dec_threads(nth, ms->enc_work);
            const int piped = nth >= 5;
            if (piped)
                es *= (double)nth / (double)(nth - dth);
            /* Average active decode batch size across staggered chunk drain
             * (co_batch_size is 16 for nano and 8 for 2B in core/cohere.c;
             * half-full unpiped, ~3.5-4.0 while pipelined behind encoder).
             * 1.35x xatt_s adds per-token self-attention + RMSNorm/SwiGLU on
             * top of Phase 5's cross-attention; 0.45 * sub_s is cohere_align
             * (docs/COHERE.md:533). Pipelined wall adds 10% of the shorter
             * stage for chunk-0 prime, tail drain, and shared DRAM traffic. */
            const int big_enc = ms->enc_work >= 40000000u;
            const double eff_b = big_enc ? (piped ? 3.5 : 6.0) : (piped ? 4.0 : 8.0);
            const double th_scale = (double)rt->dec_threads / (double)dth;
            ds = ms->dec_tok_s * ((ms->dec_w_gb / eff_b) * dec_s_gb + (double)ms->dec_layers * 1.35 * xatt_s) * th_scale
                 + 0.45 * sub_s;
            if (piped) {
                const double hi = es > ds ? es : ds;
                const double lo = es > ds ? ds : es;
                wall = hi + 0.10 * lo;
            } else {
                wall = es + ds;
            }
        }
        pk_probe_est *e = &out->est[out->n++];
        e->model = ms->name;
        e->cpu_x = wall > 0.0 ? 1.0 / wall : 0.0;
        e->gpu_x = 0.0;
        e->x = e->cpu_x;
        e->encoder = 60.0 * es;
        e->decoder = 60.0 * ds;
    }
    refresh_bolts(out);
}

/* Whether model ms's weights fit this GPU as the runtime's open decides,
 * which rejects need > cap (cap 85% of the available bytes) and sends the
 * model to the CPU:
 *   CUDA and Metal (tier1-w8-bf16) count int8 weights, a Cohere model's
 *   decoder with its encoder (cu_cohere.c / mtl_cohere.m estimate_weight_bytes),
 *   with 192 MiB of headroom for Parakeet and Haas (cu_parakeet.c,
 *   mtl_parakeet.m) and 256 MiB for GigaAM and Cohere (cu_gigaam.c,
 *   mtl_gigaam.m, cu_cohere.c, mtl_cohere.m), and decode Cohere on the GPU;
 *   Vulkan counts the encoder's int8 weights on Tier 2 and twice them on
 *   Tier 1 and Tier 3, which upload FP16, with 256 MiB of headroom
 *   (vk_parakeet.c, vk_gigaam.c, vk_cohere.c), and puts a Cohere decoder
 *   on the GPU only on Tier 2 where encoder and decoder fit together
 *   (*dec_fits; vk_cohere.c's want_dec).
 * Where FP16 does not fit, Vulkan steps a model down to Tier 2 if the
 * device has dot4x8 and no tier is pinned. The tier race keeps only its
 * winner's rate, so the probe cannot price that step and leaves such a
 * model on the CPU, below what the runtime may give; Tier 3 is chosen only
 * where Tier 2 did not run (vk_device.c), so it never steps down. */
static int gpu_fits(const model_spec *ms, int is_i8_full, int is_t2, uint64_t cap, int *dec_fits) {
    const uint64_t mib = 1024ull * 1024ull;
    const uint64_t enc = ms->enc_mb * mib, dec = ms->dec_mb * mib;
    if (is_i8_full) {
        const int is_tdt = !strncmp(ms->name, "parakeet", 8) || !strncmp(ms->name, "haas", 4);
        const uint64_t headroom = (is_tdt ? 192ull : 256ull) * mib;
        *dec_fits = 1;
        return enc + dec + headroom <= cap;
    }
    const uint64_t headroom = 256ull * mib;
    *dec_fits = is_t2 && enc + dec + headroom <= cap;
    return (is_t2 ? enc : 2ull * enc) + headroom <= cap;
}

/* Estimate GPU speeds from pk_gpu_asr_probe's verdict + available VRAM.
 *
 * Uses the 3-constant universal Amdahl + Cohere decode/align model fitted and
 * cross-validated by tools/probe_fit.py (19 lab GPUs / 59 measurements / 66
 * pairs; 93.9% pairwise order and 96.6% hybrid/abs bolts under LOO-CV):
 *   t_enc = (speech * q8_gmac) / (PR_GPU_EFF * gpu_gmac) + PR_GPU_TFIX + t_cpu_ov
 *
 * Cohere adds PR_GPU_DEC * (dec_w_gb / 0.0744) for autoregressive decoding
 * and alignment (1.0x nano, 1.77x 2B). On Vulkan configs where Cohere
 * overlaps GPU encoding with CPU decoding (gpu/vk_cohere.c), wall time is
 * max(t_enc, t_dec_cpu) + PR_GPU_DEC * (dec_w_gb / 0.0744). */
void pk_probe_apply_gpu(pk_probe_result *r, const pk_gpu_info *gi, uint64_t vram_bytes) {
    if (!r || !gi)
        return;
    r->gpu_active = 0;
    r->gpu_gmac = 0.0;
    r->gpu_vram = 0;
    r->gpu[0] = '\0';
    r->gpu_tier[0] = '\0';
    for (int i = 0; i < r->n; i++) {
        r->est[i].gpu_x = 0.0;
        r->est[i].x = r->est[i].cpu_x;
    }
    if (gi->device[0])
        snprintf(r->gpu, sizeof r->gpu, "%s (%s)", gi->device, gi->api[0] ? gi->api : "gpu");
    else if (gi->reason[0])
        snprintf(r->gpu, sizeof r->gpu, "%s", gi->reason);

    if (gi->status != PK_GPU_ACTIVE || !gi->asr || gi->gpu_gmac <= 0.0) {
        refresh_bolts(r);
        return;
    }

    r->gpu_active = 1;
    r->gpu_gmac = gi->gpu_gmac;
    r->gpu_vram = vram_bytes;
    snprintf(r->gpu_tier, sizeof r->gpu_tier, "%s", gi->tier);

    const int is_i8_full = !strcmp(gi->api, "cuda") || !strcmp(gi->api, "metal");
    const int is_unified = strstr(gi->driver, "unified") != NULL || !strcmp(gi->api, "metal");
    const int is_t2 = strstr(gi->tier, "tier2") != NULL;

    /* Host-side CPU mel/VAD/search/staging overhead when encoder runs on GPU:
     * scales with the CPU's FP32/conv throughput (sub_ms_s), falling back to
     * cpu_ultra when raw CPU rates were not populated. */
    double cpu_ultra = 1.0;
    for (int i = 0; i < r->n; i++) {
        if (r->est[i].model && !strcmp(r->est[i].model, "parakeet-ultra") && r->est[i].cpu_x > 1.0)
            cpu_ultra = r->est[i].cpu_x;
    }
    const double t_cpu_ov = r->rates.sub_ms_s > 0.0
                          ? (2.0 * r->rates.sub_ms_s * 1e-3)
                          : (0.05 / cpu_ultra);
    /* 85% usable VRAM cap, as every GPU open in gpu/ computes it */
    const uint64_t cap_vram = (vram_bytes / 100ull) * 85ull;

    for (int i = 0; i < r->n; i++) {
        /* by name, not by place: a binding that kept its answer rebuilds r
         * from what it kept (probe.h), in whatever order it kept it */
        pk_probe_est *e = &r->est[i];
        const model_spec *ms = spec_of(e->model);
        if (!ms)
            continue;
        /* Where the weights will not fit (gpu_fits), the runtime keeps this
         * model on the CPU. A cap of 0 fits nothing: every GPU open rejects
         * need > cap, and the available bytes read 0 for a lost CUDA device
         * or a failed bind (pk_cu_avail_bytes) and a spent Vulkan heap
         * budget (pk_vk_avail_bytes). */
        /* Where CUDA's footprint does not fit, gpu/gpu.c opens the model on
         * Vulkan on the same device next (pk_gpu_asr_open, pk_gpu_cohere_open,
         * pk_gpu_gigaam_open: CUDA's open first, then Vulkan's), but this is
         * CUDA's fit alone: Vulkan's tier and rate on a device measured
         * through CUDA are not known here, so such a model is shown on the
         * CPU, below what the runtime gives and never above it, as with
         * gpu_fits's Tier 1 to Tier 2 step. */
        int dec_fits = 0;
        if (!gpu_fits(ms, is_i8_full, is_t2, cap_vram, &dec_fits))
            continue;

        const double gmac = ms->speech * ms->q8_gmac;
        const double t_enc = gmac / (PR_GPU_EFF * gi->gpu_gmac) + PR_GPU_TFIX + t_cpu_ov;
        double t_wall = t_enc;
        if (ms->is_cohere) {
            const double dec_ov = PR_GPU_DEC * (ms->dec_w_gb / 0.0744);
            const int vk_gpu_dec = is_i8_full || (is_t2 && dec_fits && (!is_unified
                ? (gi->cpu_gmac <= 0.0 || gi->gpu_gmac >= gi->cpu_gmac * 2.0)
                : (gi->gpu_gmac >= 4000.0 && ms->dec_layers > 4)));
            if (!vk_gpu_dec) {
                /* Overlapped CPU decode uses the full decoder pool (B~8). */
                double t_dec_cpu;
                if (r->rates.dec_gb_s > 0.0) {
                    const double dec_s_gb = 1.0 / r->rates.dec_gb_s;
                    const double xatt_s = r->rates.dec_xatt_ms * 1e-3;
                    const double sub_s = r->rates.sub_ms_s * 1e-3;
                    t_dec_cpu = ms->dec_tok_s * ((ms->dec_w_gb / 8.0) * dec_s_gb
                                + (double)ms->dec_layers * 1.35 * xatt_s) + 0.45 * sub_s;
                } else if (e->decoder > 0.0) {
                    t_dec_cpu = e->decoder / 60.0;
                } else {
                    const double frac = ms->dec_layers > 4 ? 0.25 : 0.30;
                    t_dec_cpu = frac / (e->cpu_x > 1.0 ? e->cpu_x : 1.0);
                }
                t_wall = (t_enc > t_dec_cpu ? t_enc : t_dec_cpu) + dec_ov;
            } else {
                t_wall = t_enc + dec_ov;
            }
        }
        if (t_wall > 0.0) {
            e->gpu_x = 1.0 / t_wall;
            e->x = e->gpu_x;
        }
    }
    refresh_bolts(r);
}

int pk_probe_gpu(pk_probe_result *r) {
    if (!r)
        return 0;
    const double t0 = pk_os_now();
    pk_gpu_info gi;
    uint64_t vram = 0;
    const int active = pk_gpu_asr_probe(&gi, &vram);
    pk_probe_apply_gpu(r, &gi, vram);
    r->gpu_seconds = pk_os_now() - t0;
    r->seconds = r->cpu_seconds + r->gpu_seconds;
    return active && r->gpu_active;
}

int pk_probe_gpu_info(pk_gpu_info *out, uint64_t *vram_out) {
    pk_gpu_info gi;
    uint64_t vram = 0;
    const int active = pk_gpu_asr_probe(&gi, &vram);
    const int on = active && gi.status == PK_GPU_ACTIVE && gi.asr && gi.gpu_gmac > 0.0;
    if (out)
        *out = gi;
    if (vram_out)
        *vram_out = on ? vram : 0;
    return on;
}

/* ------------------------------------------- public CPU+GPU entry point --- */

/* err may be NULL or errlen 0, as pk_model_load allows (core/model.c's
 * fail): a caller that wants only the return value passes neither. */
static int probe_fail(char *err, size_t errlen, const char *msg) {
    if (err && errlen)
        snprintf(err, errlen, "%s", msg);
    return -1;
}

int pk_probe(int gpu, int threads, pk_probe_result *out, char *err, size_t errlen) {
    if (!out)
        return probe_fail(err, errlen, "no result to fill");
    memset(out, 0, sizeof *out);
    const double wall0 = pk_os_now();
    const pk_os_throttle was = pk_os_unthrottle();

    int nth = threads > 0 ? threads : pk_os_cores();
    if (nth < 1)
        nth = 1;
#ifdef PK_NO_THREADS
    nth = 1;
#endif
    int n_lanes = nth / PK_LANE_THREADS;
    if (n_lanes < 1)
        n_lanes = 1;
    if (n_lanes > PK_LANES_MAX)
        n_lanes = PK_LANES_MAX;

    /* Pick the CPU kernel backend before timing */
    snprintf(out->backend, sizeof out->backend, "%s", pk_k_name());

    const size_t w_bytes = (size_t)PR_N_SLICES * PR_SLICE_R * PR_SLICE_K;
    abuf bw = { 0 }, bws = { 0 }, bmisc = { 0 };
    int8_t *pat = malloc(65536u);
    const size_t misc_f = 1024u * 2u + 1024u * 10u + 256u * 10u;
    if (!pat || abuf_alloc(&bw, w_bytes) || abuf_alloc(&bws, (size_t)PR_N_SLICES * PR_SLICE_R * sizeof(float))
        || abuf_alloc(&bmisc, misc_f * sizeof(float))) {
        free(pat); abuf_free(&bw); abuf_free(&bws); abuf_free(&bmisc);
        pk_os_rethrottle(was);
        return probe_fail(err, errlen, "out of memory");
    }

    uint64_t seed = 20261220;
    for (size_t i = 0; i < 65536u; i++)
        pat[i] = (int8_t)((int)(mix64(&seed) & 127u) - 64);
    for (size_t off = 0; off < w_bytes; off += 65536u)
        memcpy((unsigned char *)bw.ptr + off, pat, w_bytes - off < 65536u ? w_bytes - off : 65536u);
    float *ws = bws.ptr;
    for (size_t i = 0; i < (size_t)PR_N_SLICES * PR_SLICE_R; i++)
        ws[i] = 1.0f / 1024.0f;
    float *mf = bmisc.ptr;
    float *ln_w = mf;
    float *ln_b = ln_w + 1024;
    float *dw_w = ln_b + 1024;
    float *dw_b = dw_w + 1024 * 9;
    float *sub_w = dw_b + 1024;
    float *sub_b = sub_w + 256 * 9;
    for (int i = 0; i < 1024; i++) {
        ln_w[i] = 1.0f;
        ln_b[i] = 0.0f;
        dw_b[i] = 0.0f;
    }
    for (int i = 0; i < 1024 * 9; i++)
        dw_w[i] = 0.1f;
    for (int i = 0; i < 256 * 9; i++)
        sub_w[i] = 0.1f;
    for (int i = 0; i < 256; i++)
        sub_b[i] = 0.0f;

    pr_ctx *c = calloc(1, sizeof *c);
    pk_pool *outer = (c && n_lanes > 1) ? pk_pool_new(n_lanes) : NULL;
    if (c && n_lanes > 1 && (!outer || pk_pool_threads(outer) < n_lanes)) {
        pk_pool_free(outer);
        outer = NULL;
        n_lanes = 1;
    }
    int oom = (c == NULL);
    if (c) {
        c->w = bw.ptr;
        c->ws = ws;
        c->ln_w = ln_w; c->ln_b = ln_b;
        c->dw_w = dw_w; c->dw_b = dw_b;
        c->sub_w = sub_w; c->sub_b = sub_b;
        c->n_lanes = n_lanes;
        for (int i = 0; i < n_lanes && !oom; i++) {
            pr_lane *l = &c->lanes[i];
            const int lth = lane_share(nth, i, n_lanes);
            l->pool = pk_pool_new(lth);
            const size_t aux_f = (size_t)PR_T_ATT * PR_DK_ATT * 2u
                               + (size_t)(l->pool ? pk_pool_threads(l->pool) : 1) * 16u * PR_T_ATT;
            if (!l->pool
                || abuf_alloc(&l->b_big, 524288u * sizeof(float))
                || abuf_alloc(&l->b_x, 262144u * sizeof(float))
                || abuf_alloc(&l->b_act, (size_t)128u * 4096u + (size_t)128u * 128u * sizeof(float))
                || abuf_alloc(&l->b_aux, aux_f * sizeof(float))) {
                oom = 1;
                break;
            }
            l->big = l->b_big.ptr;
            l->x = l->b_x.ptr;
            l->aq = l->b_act.ptr;
            l->ad = (float *)((unsigned char *)l->b_act.ptr + (size_t)128u * 4096u);
            l->kp = l->b_aux.ptr;
            l->vp = l->kp + (size_t)PR_T_ATT * PR_DK_ATT;
            l->sc = l->vp + (size_t)PR_T_ATT * PR_DK_ATT;
            for (size_t off = 0; off < (size_t)128u * 4096u; off += 65536u)
                memcpy(l->aq + off, pat, 65536u);
            for (size_t k = 0; k < 128u * 128u; k++)
                l->ad[k] = 0.01f;
            for (size_t k = 0; k < 262144u; k++)
                l->x[k] = 0.25f;
            for (size_t k = 0; k < 524288u; k++)
                l->big[k] = 0.25f;
            for (size_t k = 0; k < (size_t)PR_T_ATT * PR_DK_ATT * 2u; k++)
                l->kp[k] = 0.05f;
            if (pk_k_packs()) {
                const size_t cap = PK_PACKED_CAP(PR_T_Q8, PR_SLICE_K);
                if (abuf_alloc(&l->b_pkx, cap)
                    || abuf_alloc(&l->b_pkd, (cap / 32u) * sizeof(float))
                    || !(l->pk.st = calloc(cap / 512u + 16u, 1))) {
                    oom = 1;
                    break;
                }
                l->pk.x = l->b_pkx.ptr;
                l->pk.d = l->b_pkd.ptr;
                l->pk.cap = cap;
            }
        }
    }

    int rc = 0;
    if (oom) {
        rc = probe_fail(err, errlen, "out of memory");
    } else {
        const double q8_u  = run_phase(outer, c, PR_PHASE_Q8,  0.010, 0.025);
        const double att_u = run_phase(outer, c, PR_PHASE_ATT, 0.006, 0.018);
        const double vec_u = run_phase(outer, c, PR_PHASE_VEC, 0.005, 0.015);
        const double ga_u  = run_phase(outer, c, PR_PHASE_GA,  0.005, 0.015);
        const double sub_u = run_phase(outer, c, PR_PHASE_SUB, 0.004, 0.012);

        const int dth = pk_cohere_dec_threads(nth, 0u);
        double dec_gb_s = 0.0, xatt_ms = 0.0;
        if (measure_dec(c->w, c->ws, pat, dth, &dec_gb_s, &xatt_ms)) {
            rc = probe_fail(err, errlen, "out of memory");
        } else {
            out->threads = nth;
            out->lanes = n_lanes;
            out->rates.q8_gmac_s   = q8_u * ((double)PR_SLICE_R * PR_SLICE_K * PR_T_Q8 * 1e-9);
            out->rates.att_gfmac_s = att_u * (4.0 * 2.0 * (double)PR_T_ATT * PR_T_ATT * PR_DK_ATT * 1e-9);
            out->rates.vec_ms_l128 = vec_u > 0.0 ? 1e3 / vec_u : 1.0;
            out->rates.ga_ms_l128  = ga_u > 0.0 ? 1e3 / ga_u : 1.0;
            /* 1 sub unit is 0.64 s of conv0+dw1; full subsampling FP32 + mel + VAD is ~1.5x -> 2.34x */
            out->rates.sub_ms_s    = sub_u > 0.0 ? 2.34e3 / sub_u : 1.0;
            out->rates.dec_gb_s    = dec_gb_s;
            out->rates.dec_xatt_ms = xatt_ms;
            out->rates.dec_threads = dth;
            estimate_cpu(out);
        }
    }

    if (c) {
        for (int i = 0; i < c->n_lanes; i++) {
            pk_pool_free(c->lanes[i].pool);
            abuf_free(&c->lanes[i].b_big);
            abuf_free(&c->lanes[i].b_x);
            abuf_free(&c->lanes[i].b_act);
            abuf_free(&c->lanes[i].b_aux);
            abuf_free(&c->lanes[i].b_pkx);
            abuf_free(&c->lanes[i].b_pkd);
            free((void *)c->lanes[i].pk.st);
        }
        free(c);
    }
    pk_pool_free(outer);
    free(pat);
    abuf_free(&bw); abuf_free(&bws); abuf_free(&bmisc);
    pk_os_rethrottle(was);

    out->cpu_seconds = pk_os_now() - wall0;
    out->seconds = out->cpu_seconds;
    if (rc == 0 && gpu)
        pk_probe_gpu(out);
    return rc;
}
