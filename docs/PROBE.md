# The lightweight speed probe

The apps show each model's speed as one to three lightning bolts, and
`ed_best` (`core/editions.h`) gates default recommendations on models that
run well (`>= 20x` real time). Static class-floor figures in `models.json`
(`cpu-computer`, `cpu-small`, `cpu-phone`, `gpu`) are right for the slowest
machine in each class and wrong for fast ones: a GB10's CPU runs Parakeet
Ultra at 219x where its class says 15.8x (`AGENT_NOTES.md`'s table at
1.0.0-rc.1), and an M4 Pro's CPU runs GigaAM at 133x where a computer's CPU
says 27.7x (`docs/GIGAAM.md`'s `piquito-c bench --cpu` on `test.wav`; the
class's figure is a Surface Pro 8's).

The earlier `exp/speed-probe` experiment built four synthetic `.pkf` images
in memory (up to 248 MB) and ran 16 full engine passes over 20 s chunks. It
was accurate to ~10% on CPU, but took 1.3–4.8 s on desktops (21 s on a
Pi 3B+) and 265–675 MB of memory — far too heavy for an interactive model
picker — and did not estimate GPU speeds.

`core/probe.h` (`speed-probe-2`) takes a much lighter approach:

- **CPU (~40–50 ms desktop, ~70–150 ms Pi, ~23–33 MB peak):** times six
  short, lane-scheduled micro-benchmarks of the real `backend/kernels.h`
  kernels over one shared 16 MB weight slab, then combines the measured
  rates with each model's analytical work per second of audio
  (`tools/probe_models.py --check`). Zero fake `.pkf` files and zero
  generated shape tables.
- **GPU (0 ms if `pk_gpu_probe` already ran, ~25–250 ms cold):** reuses
  `pk_gpu_asr_probe`'s already-measured (or verified table) GEMM rate and
  available VRAM with a 3-constant universal Amdahl + Cohere decode/align
  fit (`tools/probe_fit.py --check`), plus the CPU probe's measured rates
  for host-side overhead and overlapped Vulkan CPU decoding. Zero fake
  weight uploads or extra shader compilations.
- **NPU (Core ML ANE, Qualcomm QNN):** not probed at runtime. NPU graphs
  have fixed target chips and expensive first-load compilation; apps use
  the precalculated ratings in `models.json` (`ed_speed`).

```
$ piquito-c probe --cpu -v         # on an Apple M4 Pro (in use), 2026-12-20
backend   neon-sme (NEON and SME2: SMOPA int8, FMOPA fp32 products), 12 threads (3 lanes)
rates     q8 2764 GMAC/s, att 847 GFMAC/s, vec 0.15 ms/L, ga 0.18 ms/L, sub 0.09 ms/s, dec 56.5 GB/s (2t), xatt 0.010 ms/L
npu       Core ML edition available (precalculated in catalog; not probed)
model                             here bolts   catalog bolts  encoder, decoder (s a minute)
parakeet-ultra                  259.6x     3     51.8x     2  0.23, 0.00
parakeet-tdt-0.6b-v3            257.6x     3     51.8x     2  0.23, 0.00
parakeet-tdt-0.6b-v2            257.5x     3     51.8x     2  0.23, 0.00
gigaam-multilingual-v2          143.7x     2     27.7x     2  0.42, 0.00
cohere-transcribe-2.0-nano      350.7x     3     80.6x     3  0.16, 0.09
cohere-transcribe-2.0            82.1x     1     18.5x     1  0.70, 0.35
time      0.045 s
```

## Display bolts vs. `runs_well`

Fixed `20x / 60x` thresholds flatten the model picker at both ends: a Pi 5
rates Parakeet Ultra (`15.8x`), GigaAM (`8.5x`), and Cohere 2B (`5.3x`)
identically at 1 bolt, while an M4 Pro or RTX 5090 rates every model 3
bolts even though Cohere nano is ~4x faster than Cohere 2B.

`pk_probe_bolts(x, max_x)` separates **display bolts** from `ed_best`'s
absolute recommendation gate (`runs_well = x >= 20.0`, `pk_probe_abs_bolts`):

- Start relative to `max_x` (the fastest model on the **visible list** for
  the user's chosen language(s) — e.g. Parakeet Ultra for Russian, since
  Cohere nano does not support Russian; on a 1-model language such as
  Kazakh, `x == max_x` falls back naturally to the guardrails below):
  `>= 60%` → 3 bolts, `>= 30%` → 2 bolts, `< 30%` → 1 bolt.
- Apply three absolute sanity guardrails:
  - `< 1x` (slower than real time) → capped at **1 bolt**.
  - `< 20x` → capped at **2 bolts** (never 3 bolts if an hour takes >3 min).
  - `>= 120x` (an hour in ≤30 s) → floor of **2 bolts** (never mark a
    sub-30-second model as 1 bolt).

Across the hardware range (`nano / Ultra / GigaAM / Cohere 2B`):

| Device                  | Real speeds                | Fixed `20/60` | Hybrid `pk_probe_bolts` |
| ----------------------- | -------------------------- | :-----------: | :---------------------: |
| Pi 3B+ (CPU)            | `1.8 / 1.3 / 0.7 / 0.4`    |   `1 1 1 1`   |        `2 2 1 1`        |
| Pi 5 (CPU)              | `22 / 16 / 8.5 / 5.3`      |   `2 1 1 1`   |        `3 2 2 1`        |
| Galaxy S24 Ultra (CPU)  | `44 / 25 / 14 / 8.3`       |   `2 2 1 1`   |        `3 2 2 1`        |
| Surface Pro 8 (CPU)     | `81 / 52 / 28 / 18`        |   `3 2 2 1`   |        `3 3 2 1`        |
| Surface Pro 8 (Iris Xe) | `162 / 92 / 52 / 44`       |   `3 3 2 2`   |        `3 2 2 1`        |
| Apple M4 Pro (CPU)      | `346 / 246 / 126 / 88`     |   `3 3 3 3`   |        `3 3 2 1`        |
| RTX 5090 (CUDA)         | `1739 / 1937 / 1200 / 925` |   `3 3 3 3`   |        `3 3 3 2`        |

The rule is `pk_probe_bolts` in `core/probe.c`, and the apps' `editions.rs`
mirrors it; `tests/hybrid.tsv` holds both to the same counts (tests/probecheck
and the apps' cargo test). Its absolute thresholds, `PK_PROBE_BOLT_3` and
`PK_PROBE_BOLT_2`, are piquito-c's `ED_BOLT_3` and `ED_BOLT_2`. A list's `max_x` is the fastest of the models it shows
for the person's languages, each at `ed_speed`: the probe's estimate for a
model the device runs from its CPU edition, and `models.json`'s figure for
one it runs from an NPU edition. Those NPU figures are one reference
device's per NPU, so that they compare with each other: the iPhone 16e for
Core ML and the Galaxy S24 Ultra for QNN; every model's is measured there
but Parakeet v2's and v3's, which are Ultra's (the same encoder). Cohere
2B's Core ML figure was the M1 iPad Pro's `22.7x` until the 16e ran it at
`82.6x` (tools/ane/CLIMB.md, 2026-12-20). Where the probe has not run, the
lists show `ed_bolts`' absolute count, as before.

`ed_best` takes the probe's estimates too (`ed_device.probed`, read by
`ed_speed`), but it still asks "runs well" in absolute terms, `20x` or
more: a recommendation means an hour in three minutes or less on this
device, whatever the other models do. Strong devices therefore get
recommendations their class's slowest device would not, such as the 2B
on a computer whose CPU runs it at `20x` or more where the Surface Pro
8's runs it at `18.5x`. Among the most accurate of those that run well,
its tie-break and its reason's "faster" count the bolts the list shows, so
that the reason agrees with the bolts beside it: on an M4 Pro's CPU the 2B
at `83.5x` and nano at `356.5x` both have the absolute 3, and nano's reason
read "the smaller of the fastest" beside the 2B's 1 bolt; counted as the
list counts, it is "the faster". Of 35 languages on four probed devices
(the M4 Pro on macOS 14 and 26, the 12900HK's Iris Xe, an RTX 5090) no
pick changed and 12 reasons went from the smaller to the faster.
`tests/best.tsv`'s rows that end in a `speeds` column hold this.

## CPU path: multi-primitive lane micro-probe

A single GEMM benchmark (`measure_cpu_gmac`) cannot predict all six models
across all CPUs because different architectures have wildly different
ratios between int8 GEMM, FP32 attention, vectorized elementwise ops, and
scalar C math:

- On Zen 3+ AVX2 (`VPMADDUBSW`), int8 GEMM is ~85% of Parakeet's runtime;
  on 16-core Zen 5 AVX-512 VNNI or Apple SME2, int8 GEMM is so fast that
  FP32 attention, subsampling, and elementwise ops become 20–40%.
- GigaAM runs ~5.9M `pk_k_swish` / `pk_k_gate` elements per second of audio
  plus 40 ms attention (`T ≈ 700`) and a frame-by-frame depthwise conv
  module (`core/gigaam.c`), so its ratio to Parakeet Ultra still varies with
  each CPU's int8 GEMM vs FP32 transcendental/attention balance.
- Measuring per thread independently overstates Apple Silicon SME2 (where
  multiple cores share one matrix unit per cluster) and ignores DRAM/L3
  contention and thread-pool synchronization.

Instead, `core/probe.c` spawns the engine's real lane topology
(`n_lanes = clamp(threads / PK_LANE_THREADS, 1, 16)`, each lane on its
share of threads via `pk_pool_new`) and runs six short adaptive windows
(total ~40 ms on a desktop, ~70–150 ms on a Pi 3B+-speed CPU) over one
shared 16 MB weight buffer (`8 × 2048×1024`, exceeding per-core L2 caches):

1. **`q8` (~13 ms):** `pk_gemm_on` (`2048×1024, T=128`, including
   `pk_k_gemm_q8_packed` on `neon-sme`), cycling through all 8 slices across
   all lanes concurrently. Includes a 3 ms DVFS warmup so idle governors
   (amd-pstate, Intel HWP) ramp clocks before timing.
2. **`att` (~6 ms):** `pk_k_gemm_f32` (`Q·K^T`, `P·V`) + `pk_k_softmax`
   (`4` heads, `T=256, dk=128`) across all lanes.
3. **`vec` (~6 ms):** one Conformer layer's vectorized non-GEMM work
   (`5× layernorm`, `2× silu`, `glu`, `dwconv(K=9)`, `quantize`) across all
   lanes.
4. **`ga` (~6 ms):** one GigaAM layer's non-GEMM work calling
   `backend/kernels.h` directly (`2× pk_k_swish`, RoPE + dual `pk_k_gate`,
   `2× pk_k_rmsnorm`, frame-by-frame 5-tap conv with `pk_k_gate` +
   `pk_k_swish`, `pk_quantize_on`) across all lanes.
5. **`sub` (~4 ms):** `pk_k_conv3x3s2` (`conv0` + `dw1`) across all lanes.
6. **`dec` (~2 ms):** Cohere's CPU decoder on
   `pk_cohere_dec_threads(nth, ...)` threads (shared directly with
   `core/cohere.c`): batched `T=6` `pk_gemm_on` streaming weights +
   unbatched `T=1` cross-attention (`pk_k_gemm_q8` + `pk_k_softmax` +
   `pk_k_gemm_f32`).

Each lane runs concurrently and records `iters / dt`, summing across lanes
so hybrid P+E CPUs measure true steady-state aggregate lane throughput
without straggler bias. Each phase stops adaptively once `>= 2` iterations
and the target window elapse (or a hard cap on slow CPUs).

Each catalog model's per-second-of-audio work is known statically from its
architecture and AliceBench's speech/token counts:

| model                      | speech | Q8 GMAC/s | Att GFMAC/s | Non-GEMM unit/s | Decoder (GB/step, tok/s) |
| -------------------------- | -----: | --------: | ----------: | --------------: | ------------------------ |
| parakeet-ultra             | 1.0438 |      7.94 |       0.330 |       2.344 vec | overlapped TDT search    |
| parakeet-tdt-0.6b-v3       | 1.0520 |      7.94 |       0.330 |       2.344 vec | overlapped TDT search    |
| parakeet-tdt-0.6b-v2       | 1.0525 |      7.94 |       0.330 |       2.344 vec | overlapped TDT search    |
| gigaam-multilingual-v2     | 1.0536 |     14.00 |       0.600 |        4.004 ga | overlapped RNN-T search  |
| cohere-transcribe-2.0-nano | 0.9970 |      4.67 |       0.161 |       1.758 vec | 0.0744 GB, 3.691 tok/s   |
| cohere-transcribe-2.0      | 0.9970 |     25.03 |       0.538 |       5.859 vec | 0.1320 GB, 3.689 tok/s   |

For Cohere on `>= 5` threads (`co_run_chunks_cpu_pipe`), the encoder scales
by `nth / (nth - dec_th)` and total time is
`max(encoder, decoder) + 0.10 * min(encoder, decoder)` (chunk-0 prime,
tail drain, and shared DRAM contention); on `<= 4` threads
(`co_run_chunks_cpu`), encoder and decoder add.

### Local validation (Apple M4 Pro, across 5 ISA backends)

Testing all five compiled backends on one machine exercises a **80x** span
in int8 GEMM speed (`2,652` down to `12 GMAC/s`) while FP32/scalar ratios
shift drastically. Compare `speed-probe-2` (40–105 ms, 23–33 MB RSS) against
real `parakeet-tdt-0.6b-v3.pkf` (`bench` on `test.wav`) and AliceBench
(`AGENT_NOTES.md`, `docs/GIGAAM.md`):

| config                   | probe time |  RSS | Ultra real / probe | GigaAM ref / probe | Nano ref / probe | 2B ref / probe |
| ------------------------ | ---------: | ---: | -----------------: | -----------------: | ---------------: | -------------: |
| `neon-sme`, 12t (3L)     |      45 ms | 33 M |   242–251 / 251.5x |      126.5 / 131.9 |    334–346 / 357 |   88.4 / 83.0x |
| `neon-i8mm`, 12t (3L)    |      41 ms | 32 M |     141.2 / 144.1x |          — / 77.8x |        — / 210.5 |       — / 47.4 |
| `neon-i8mm`, 4t (1L)     |      38 ms | 24 M |       65.0 / 64.8x |          — / 34.6x |        — / 107.3 |       — / 22.5 |
| `neon-dp`, 12t (3L)      |      41 ms | 31 M |     150.0 / 160.8x |          — / 86.0x |        — / 234.0 |       — / 53.2 |
| `neon-dp`, 4t (1L)       |      38 ms | 23 M |       71.5 / 71.8x |          — / 38.1x |        — / 118.8 |       — / 25.2 |
| `neon`, 12t (3L)         |      43 ms | 31 M |       62.3 / 64.0x |          — / 35.3x |         — / 94.1 |       — / 20.1 |
| `neon`, 4t (1L)          |      39 ms | 24 M |       29.4 / 28.4x |          — / 15.7x |         — / 47.7 |        — / 9.5 |
| `ref`, 4t (Pi 3B+ speed) |     105 ms | 23 M |     ~1.2–1.4 / 1.4 |           — / 0.8x |   ~1.8–2.4 / 2.4 |        — / 0.5 |

Across five consecutive runs on a live M4 Pro in use, run-to-run spread was
±2.8% (Ultra 242.7–256.3x, 45.0–45.9 ms). Cross-board validation on four
real Linux boards (DGX Spark GB10, Core i9-12900HK, Raspberry Pi 5, and
Raspberry Pi 3B+) matched **14 / 14** hybrid bolts with all four models and
**6 / 6** on Russian's list (GigaAM + Ultra), with exact pairwise model order
on all four boards. On the 12900HK across a 16% boost-clock swing between
runs (`697` vs `809 GMAC/s`, Ultra `70.2x` vs `82.6x`), relative shares
canceled the clock drift cleanly (`Ultra/nano = 0.660` vs `0.664`,
`2B/nano = 0.218` vs `0.218`).

## GPU path and startup time

GPU probing has a different bottleneck than CPU probing: **driver and
hardware startup latency**, not kernel runtime.

- On Linux Mesa / Intel Windows (Iris Xe, Strix Halo), `pk_vk_probe` takes
  ~25–40 ms (and known slow unified GPUs like Snapdragon Adreno short-circuit
  in `pk_vk_asr_never` in ~5–15 ms without creating a Vulkan device).
- On NVIDIA CUDA (GB10, RTX 5090) or Windows AMD (Radeon 880M), first-time
  init + PTX/shader load + probe takes ~150–290 ms, and waking a sleeping
  discrete laptop GPU (Optimus D3cold) or building a cold driver shader
  cache can exceed 500 ms.
- Crucially, `pk_gpu_probe` / `pk_gpu_asr_probe` is **cached once per
  process** and is already called by `pk_gpu_describe` whenever an app
  classifies the device (`ed_this_device`).

Because `pk_gpu_asr_probe` already provides `gpu_gmac` (either timed via
its 45 ms `4096×1024 T=256` GEMM probe or read from the verified unified
table), `api`, `tier`, `driver` (unified vs discrete), and available VRAM
(`pk_cu_avail_bytes` / `pk_mtl_avail_bytes` / `pk_vk_avail_bytes`),
`core/probe.c` never opens a fake GPU model, never uploads fake weights,
and never compiles model pipelines (Metal's kernels are one library, compiled
when the GPU is opened and cached by the driver after that; a Mac whose GPU has
no Neural Accelerators is answered without it):

- **Two-phase API for latency-sensitive UIs:** call `pk_probe(0, 0, &r, ...)`
  first (~40 ms, zero GPU driver `dlopen`) to render initial CPU bolts,
  then call `pk_probe_gpu(&r)` on a background thread to update `gpu_x` and
  `x` once the GPU driver responds.
- **One-shot API:** `pk_probe(1, 0, &r, ...)` runs both and reports
  `cpu_seconds` and `gpu_seconds` separately.
- **Bindings:** `pk_probe_result_size()` is `sizeof(pk_probe_result)` as the
  library was built. A binding that mirrors the struct (the app's
  `probe.rs`) compares its own size with it and skips the probe where they
  differ, so a field added on one side leaves the catalog's figures rather
  than writing past the caller's struct. A binding that keeps the probe's
  answer keys it on `pk_probe_gpu_info`'s GPU, the one `pk_probe_gpu`
  measures on (`pk_gpu_asr_probe`'s), not on `pk_gpu_describe`'s: where
  CUDA takes the GPU but not the recognizers, that one names CUDA's device
  and tier while Vulkan's run them. It keeps the answer from before the fit
  rather than after it: the free bytes the fit reads change from launch to
  launch with what else holds the GPU (a vLLM worker on a GB10 leaves about
  9.2 GB, and that moves), so a key holding them would almost never match.
  It keeps each estimate's `model`, `cpu_x` and `decoder`, the `rates` and
  the `pk_gpu_info`, and at each launch rebuilds the result and fits it
  again with `pk_probe_apply_gpu` against the bytes `pk_probe_gpu_info`
  reads free then, as the runtime's open does when it opens a model. The
  function matches each estimate to its model by name, so the order the
  binding kept them in does not matter (tests/probecheck's 3d).
- **Per-model VRAM fallback:** a model whose weights the runtime would not
  open on the adopted GPU leaves `gpu_x = 0` and stays on `cpu_x`. The probe
  makes the check the runtime's GPU opens in `gpu/` make: the weights plus
  headroom against 85% of the available bytes, rejecting `need > cap`, so a
  cap of 0 fits nothing. CUDA and Metal (`tier1-w8-bf16`) count int8 weights,
  a Cohere model's decoder with its encoder, with 192 MiB of headroom for
  Parakeet and Haas and 256 MiB for the others. Vulkan counts the encoder's int8
  weights on Tier 2 and twice them
  on Tier 1 and Tier 3, which upload FP16, with 256 MiB, and decodes Cohere
  on the GPU only on Tier 2 where encoder and decoder fit together.
  `MODELS[]`'s `enc_mb` and `dec_mb` are those weights, held to each
  `.pkf` to the MiB by `tools/probe_models.py --check`: Parakeet 580 + 0,
  GigaAM 734 + 0, nano 341 + 81, 2B 1880 + 145. So the 2B stays on the CPU
  on a 2 GB GPU of any tier, and on a 3 GB one of Tier 1 or Tier 3 (FP16
  needs 4,016 MiB of its 2,611). Where FP16 does not fit, Vulkan steps the
  model down to Tier 2 if the device has dot4x8 and no tier is pinned; the
  tier race keeps only its winner's rate, so the probe leaves such a model
  on the CPU, below what the runtime may give. Likewise where the probe's
  GPU is CUDA's: `gpu/gpu.c` opens each model on CUDA first and, where that
  fails (its footprint past CUDA's cap, say), on Vulkan on the same device,
  but the probe checks CUDA's fit alone, so a model that CUDA cannot hold
  and Vulkan can is shown on the CPU. Pricing it would take Vulkan's tier
  and rate on a device measured through CUDA, which the probe does not have,
  so only an NVIDIA GPU with too little free memory for CUDA's footprint
  is shown below what it gives, never above.
- **Diarizer-only GPUs (`asr == 0`):** `pk_gpu_asr_probe` declines them so
  all transcribers stay on `cpu_x`.

### Analytical GPU model validation (19 lab GPUs, 3 fitted constants)

`pk_probe_apply_gpu` uses a 3-constant universal Amdahl + Cohere
decode/align model fitted and cross-validated by `tools/probe_fit.py`
(`PR_GPU_EFF = 0.64`, `PR_GPU_TFIX = 0.00045` s/audio-s,
`PR_GPU_DEC = 0.00035` s/audio-s per `74.4 MB` of decoder weights):

```
t_enc  = (speech * q8_gmac) / (PR_GPU_EFF * gpu_gmac) + PR_GPU_TFIX + t_cpu_ov
t_wall = t_enc                                         (Parakeet, GigaAM)
       = t_enc + PR_GPU_DEC * (dec_w_gb / 0.0744)      (Cohere on CUDA / Vk GPU dec)
       = max(t_enc, t_dec_cpu) + PR_GPU_DEC * (dec_w_gb / 0.0744)
                                                       (Cohere Vk overlapped CPU dec)
```

Fitting jointly on `log(x)` and `log(x / max_x)` captures both absolute
guardrails and within-device ordering (`Ultra > nano > 2B` on fast GPUs like
RTX 5090 CUDA, GB10 CUDA, RTX A4000 CUDA, and Arc Pro B50 XMX, flipping to
`nano > Ultra > GigaAM > 2B` on compact iGPUs like Iris Xe, Radeon
680M/780M/880M, and Intel N97).

Cross-validated across all 19 measured GPU configurations (59 model
measurements, 66 model pairs) recorded in `AGENT_NOTES.md`, `gpu/CLIMB.md`,
and `docs/GIGAAM.md`:

- **In-sample:** **62 / 66 (93.9%)** pairwise order, **57 / 59 (96.6%)**
  hybrid bolts, **58 / 59 (98.3%)** absolute `20/60` bolts; median share
  error **0.048**, median relative error **10.6%**.
- **Leave-one-GPU-out CV:** **62 / 66 (93.9%)** pairwise order,
  **57 / 59 (96.6%)** hybrid bolts, **57 / 59 (96.6%)** absolute bolts;
  median share error **0.051**, median relative error **10.7%** (negligible
  overfitting gap).
- **Leave-one-vendor-out CV:** holding out NVIDIA gives **32/32 (100%)**
  abs / **29/32 (90.6%)** hybrid bolts (13.6% med err); holding out AMD
  gives **9/10 (90.0%)** abs / **10/10 (100%)** hybrid (13.6% med err);
  holding out Intel gives **16/17 (94.1%)** abs / **17/17 (100%)** hybrid
  (15.5% med err).

## NPU path (Core ML ANE, Qualcomm QNN)

NPUs are intentionally **not probed at runtime**:

- Core ML compiles `.mlmodelc` encoders per chip on first load (15–21 s on
  an iPhone 16e, `docs/GIGAAM.md`), and QNN runs precompiled chip-specific
  Hexagon context binaries. There is no lightweight generic matmul shader
  API that reflects compiled NPU graph speed.
- Every supported NPU chip family is already a small, known set in
  `models.json` (`ed_speed` for `npu-coreml` and `npu-qnn`, plus
  `fast_memory` gating 6 GB iPhones out of Cohere 2B).
- `models.json`'s NPU figures are one reference device's per NPU (the
  iPhone 16e for Core ML, the Galaxy S24 Ultra for QNN), so the lists can
  compare them with the probed CPU and GPU estimates (`pk_probe_bolts`,
  above).

## Maintenance: adding models, kernel changes, and refitting

Both `make check-python` and standalone scripts keep `core/probe.c` from
drifting silently:

1. **Adding a new transcriber to `models.json`:**
   - Run `python3 tools/probe_models.py models/<new-model>.pkf` to compute
     the exact `MODELS[]` row directly from the `.pkf` header and tensor
     directory (update `speech` and `dec_tok_s` from an AliceBench run if
     different from `1.0` / `0.0`).
   - Add the row to `MODELS[]` in `core/probe.c` and verify with
     `python3 tools/probe_models.py --check` (which fails automatically if
     any `stable` transcriber in `models.json` is missing from `MODELS[]`
     or diverges from a local `.pkf` header).
2. **Optimizing CPU kernels or GigaAM/Cohere paths:**
   - Because `core/probe.c` runs the real `backend/kernels.h` functions
     (`pk_gemm_on`, `pk_k_gemm_f32`, `pk_k_softmax`, `pk_k_layernorm`,
     `pk_k_silu`, `pk_k_glu`, `pk_k_dwconv`, `pk_k_conv3x3s2`,
     `pk_k_rmsnorm`, `pk_k_swish`, `pk_k_gate`, `pk_k_quantize`) and shares
     `pk_cohere_dec_threads` (`core/cohere.h`), CPU backend speedups are
     reflected automatically with no constant edits.
3. **Refitting the 3 GPU constants (`PR_GPU_EFF`, `PR_GPU_TFIX`, `PR_GPU_DEC`):**
   - Append new measured GPU rows (with doc citations for both speeds and
     probe rates) to `ROWS` in `tools/probe_fit.py`, run
     `python3 tools/probe_fit.py`, update the three `#define` lines in
     `core/probe.c` if the fit moves, and confirm with
     `python3 tools/probe_fit.py --check`.
