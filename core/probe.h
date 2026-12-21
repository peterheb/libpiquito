/* Lightweight hardware speed probe: estimates each catalog transcriber's
 * steady-state real-time factor and 1..3 lightning bolts before any model is
 * downloaded.
 *
 * Display bolts use a hybrid max+caps rule (pk_probe_bolts): relative to
 * the fastest model on this device (>= 60% -> 3, >= 30% -> 2, else 1) with
 * three absolute guardrails (< 1x -> 1, < 20x -> max 2, >= 120x -> min 2)
 * so neither slow boards (Pi 5) nor fast desktops (M4 Pro, RTX 5090) flatten
 * every model to the same rating. Absolute recommendation gating (runs_well:
 * x >= PK_PROBE_BOLT_2, 20x, which core/editions.h's ED_BOLT_2 is) stays
 * separate so ed_best still picks the most accurate model once speeds are
 * comfortable.
 *
 * CPU path (~35-50 ms on a desktop, ~70-150 ms on a Pi, ~23-33 MB peak):
 * runs short, lane-scheduled micro-benchmarks of the actual engine kernels
 * (pk_gemm_on int8 GEMM, FP32 attention + softmax, Conformer vectorized
 * ops, GigaAM's pk_k_swish / pk_k_gate / pk_k_rmsnorm / conv, subsampling
 * conv3x3s2, and Cohere's batched decoder GEMM + per-token cross-attention)
 * over one shared 16 MB weight slab, then combines the measured rates with
 * each model's analytical work per second of audio (verified by
 * tools/probe_models.py).
 *
 * GPU path (optional; 0 ms if pk_gpu_probe already ran, ~25-250 ms cold):
 * reuses pk_gpu_asr_probe's measured/verified GEMM rate (no fake model
 * uploads or extra shader compiles) together with a 3-constant Amdahl +
 * Cohere decode/align fit (tools/probe_fit.py), the CPU probe's rates, and
 * available VRAM (falling back to CPU for models that will not fit). Callers
 * concerned about slow GPU driver wakeup (such as a sleeping discrete laptop
 * GPU) can run pk_probe(0, 0, ...) first for instant CPU estimates and then
 * call pk_probe_gpu(&r) on a background thread.
 *
 * NPUs (Core ML ANE, Qualcomm QNN) are not probed at runtime: models.json's
 * NPU figures are one reference device's per NPU (the iPhone 16e for Core
 * ML, the Galaxy S24 Ultra for QNN), and a list's bolts weigh them beside the probed CPU and GPU
 * estimates (pk_probe_bolts; piquito-c's ed_device.probed carries these
 * estimates into ed_speed and ed_best, core/editions.h). */
#ifndef PK_PROBE_H
#define PK_PROBE_H

#include "piquito.h"

#include <stddef.h>
#include <stdint.h>

#define PK_PROBE_MAX 16

/* One catalog transcriber's speed estimate. */
typedef struct {
    const char *model;        /* catalog name ("parakeet-ultra", ...) */
    double x;                 /* active estimate (gpu_x when > 0, else cpu_x) */
    double cpu_x;             /* CPU estimate, times real time (AliceBench scale) */
    double gpu_x;             /* GPU estimate when adopted and fits in VRAM, else 0 */
    double encoder, decoder;  /* CPU encoder and decoder seconds per minute of audio */
    int    bolts;             /* hybrid display bolts (1..3, relative to device max + caps) */
    int    runs_well;         /* 1 when x >= PK_PROBE_BOLT_2 (20x), for ed_best gating */
} pk_probe_est;

/* Raw CPU kernel rates measured by the micro-probe (for diagnostics and for
 * pk_probe_gpu / pk_probe_apply_gpu after a CPU-only probe). */
typedef struct {
    double q8_gmac_s;         /* multi-lane int8 encoder GEMM, GMAC/s */
    double att_gfmac_s;       /* multi-lane FP32 attention + softmax, GFMAC/s */
    double vec_ms_l128;       /* multi-lane Conformer non-GEMM, ms per 128-frame layer */
    double ga_ms_l128;        /* multi-lane GigaAM ops, ms per 128-frame layer */
    double sub_ms_s;          /* multi-lane subsampling/mel overhead, ms per audio-s */
    double dec_gb_s;          /* Cohere CPU decoder batched Q8 GEMM, GB/s */
    double dec_xatt_ms;       /* Cohere CPU decoder cross-attention, ms per layer-token */
    int    dec_threads;       /* thread count used for dec_gb_s / dec_xatt_ms */
} pk_probe_rates;

typedef struct {
    pk_probe_est   est[PK_PROBE_MAX];
    int            n;
    pk_probe_rates rates;
    double         seconds;      /* total probe wall time (CPU + GPU if requested) */
    double         cpu_seconds;  /* CPU micro-probe wall time */
    double         gpu_seconds;  /* GPU probe wall time (0 if skipped or cached) */
    double         gpu_gmac;     /* active ASR GPU's GMAC/s, or 0 */
    uint64_t       gpu_vram;     /* active ASR GPU's available VRAM in bytes, or 0 */
    int            gpu_active;   /* 1 if an ASR GPU was adopted */
    char           gpu[160];     /* active or declined GPU summary */
    char           gpu_tier[64]; /* active GPU tier, or "" */
    char           backend[96];  /* CPU kernel backend description */
    int            threads;      /* CPU threads probed */
    int            lanes;        /* concurrent CPU lanes probed */
} pk_probe_result;

/* Probe CPU speed for every catalog transcriber; if gpu != 0, also calls
 * pk_probe_gpu(out) to populate GPU estimates where an ASR GPU is adopted.
 * threads <= 0 uses pk_os_cores(). Returns 0, or -1 with the reason in err
 * where err is not NULL and errlen not 0. */
int pk_probe(int gpu, int threads, pk_probe_result *out, char *err, size_t errlen);

/* sizeof(pk_probe_result) as this library was built: a binding that mirrors
 * the struct (the Piquito app's probe.rs) compares its own size with it
 * and does not call pk_probe where they differ, so that a field added on
 * one side is a probe skipped, not memory written past the caller's. */
size_t pk_probe_result_size(void);

/* Probe for an adopted ASR GPU (lazy, cached once per process) and update r's
 * GPU estimates in place. Safe to run on a background thread after an instant
 * pk_probe(0, 0, &r, ...). Returns 1 if an ASR GPU is active, 0 otherwise. */
int pk_probe_gpu(pk_probe_result *r);

/* The GPU pk_probe_gpu measures on: pk_gpu_asr_probe's answer (lazy, cached
 * once per process), 1 with it in *out where a transcriber is given one
 * (pk_probe_gpu's condition), else 0 with *out saying why. A binding that
 * keeps the probe's answer keys it on this GPU's api, device and tier, not
 * on pk_gpu_describe's machine-wide one: where CUDA takes the GPU but not
 * the recognizers, that one names CUDA's device and tier while Vulkan's
 * run them and the probe measures them (gpu/gpu.c, pk_gpu_probe).
 * *vram_out, where not NULL, is the bytes that GPU has free now (0 where
 * none is given), read at each call as each GPU open reads them
 * (pk_cu_avail_bytes, pk_vk_avail_bytes): they change from run to run with
 * what else holds the GPU, so a binding keeps the probe's answer without
 * them and fits it again against them (pk_probe_apply_gpu) before it shows
 * it. Either pointer may be NULL. */
int pk_probe_gpu_info(pk_gpu_info *out, uint64_t *vram_out);

/* Apply a GPU probe verdict and available VRAM to a CPU-probed result without
 * touching any GPU driver (pure arithmetic; used by pk_probe_gpu and tests).
 * It reads each estimate's model, cpu_x and decoder, and r's rates and n,
 * and matches an estimate to its model by name, so a binding that kept
 * those and gi may rebuild r from them, in any order, and fit it again
 * against the VRAM free now (pk_probe_gpu_info) as the runtime's open
 * does: a model that no longer fits goes back to the CPU. */
void pk_probe_apply_gpu(pk_probe_result *r, const pk_gpu_info *gi, uint64_t vram_bytes);

/* A speed as absolute bolts: 3 at PK_PROBE_BOLT_3 times real time or more
 * (an hour in a minute), 2 at PK_PROBE_BOLT_2 (an hour in three minutes),
 * else 1. piquito-c's ed_bolts counts by them (core/editions.h's ED_BOLT_3
 * and ED_BOLT_2 are these), and 2 bolts is "runs well" to ed_best on every
 * device. */
#define PK_PROBE_BOLT_3 60.0
#define PK_PROBE_BOLT_2 20.0

/* A list's bolts, relative: 3 at PK_PROBE_HYBRID_3 of the list's fastest or
 * more, 2 at PK_PROBE_HYBRID_2, else 1, and never fewer than 2 at
 * PK_PROBE_HYBRID_FAST times real time (pk_probe_bolts). */
#define PK_PROBE_HYBRID_3 0.60
#define PK_PROBE_HYBRID_2 0.30
#define PK_PROBE_HYBRID_FAST 120.0

/* The bolts a list shows (1..3) for a model at x times real time beside
 * the fastest of the list's models at max_x (the models offered for the
 * person's languages, each at piquito-c's ed_speed): >= 60% -> 3, >= 30%
 * -> 2, else 1, with absolute guardrails (< 1x -> 1, < 20x -> max 2,
 * >= 120x -> min 2). Speeds that absolute bolts flatten tell the models
 * apart: nano, Ultra, GigaAM and the 2B are all 3 on an M4 Pro's CPU and
 * all 1 on a Pi 3B+'s, and here 3 3 2 1 and 2 2 1 1 (docs/PROBE.md,
 * "Display bolts vs. runs_well"). If max_x <= 0, pk_probe_abs_bolts(x).
 * tests/hybrid.tsv holds it (tests/probecheck), and the apps' editions.rs
 * mirror it from that file. */
int pk_probe_bolts(double x, double max_x);

/* Absolute 20x/60x bolts (PK_PROBE_BOLT_2 / PK_PROBE_BOLT_3). */
int pk_probe_abs_bolts(double x);

#endif /* PK_PROBE_H */
