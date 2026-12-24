# Vulkan GPU Backend — Engineering Record & Benchmarks

Opportunistic, zero-SDK, zero-hard-dependency Vulkan compute acceleration for
both **Parakeet TDT 0.6B** (`gpu/vk_parakeet.c`) and **Nemotron-3 Diarization**
(`gpu/vk_diar.c`), sitting behind the API-agnostic `gpu/gpu.h` facade (leaving
room for a future zero-runtime-DLL direct CUDA Driver API backend in `gpu/`).

## Design Goals & Constraints

1. **Zero build-time SDK:** `gpu/vk_min.h` declares only the Vulkan 1.2–1.4
   compute subset and extension structs (`VK_KHR_shader_integer_dot_product`,
   `VK_KHR_cooperative_matrix`, `VK_EXT_memory_budget`, `VK_KHR_16bit_storage`,
   `VK_KHR_shader_float16_int8`). All 11 compute shaders live in
   `gpu/shaders/*.comp` and are precompiled to embedded SPIR-V word arrays in
   `gpu/shaders_spv.h` via `gpu/gen_spv.py` (with `--check` verification and
   `glslangValidator` version stamped in the header).
2. **Zero runtime dependency:** `gpu/vk_device.c` lazily opens `libvulkan.so.1`
   (`dlopen`) on Linux or `vulkan-1.dll` (`LoadLibraryA`) on Windows. Systems
   without Vulkan, headless servers, or GPUs that do not beat the host CPU for
   the model being run quietly fall back to CPU `ref`/SIMD.
3. **On by default on Linux & Windows:** `VULKAN ?= 1` on Linux/Windows; `0`
   on macOS (`Darwin`, where SME2 + ANE dominate) and Android cross-builds.
   Override at build time with `VULKAN=0/1`, or at runtime with `--cpu` /
   `--gpu` or `pk_asr_set_gpu` / `pk_diar_set_gpu`; `PKTITO_GPU=0` in the
   environment keeps every model off the GPU whatever those say.
4. **Full introspection:** `pk_gpu_describe(&info)` (safe before loading any
   model) and per-instance `pk_asr_gpu` / `pk_diar_gpu` expose status, API,
   device, driver, tier, measured GMAC/s, and human-readable reason for
   `pktito-c info`, `pktito-c bench`, `pktito-c -v`, `pktito-server`, and
   `pktito-app`'s About dialog.

---

## Compute Tiers & Selection Policy

| Tier       | Shader               | Weight Format                         | VRAM (Parakeet / Diar) | Requirements                                                 |
| ---------- | -------------------- | ------------------------------------- | ---------------------- | ------------------------------------------------------------ |
| **Tier 1** | `gemm_w8a16_t1.comp` | FP16 unpacked `[R][K]`                | ~1,160 MB / ~197 MB    | `VK_KHR_cooperative_matrix` (16×16×16 FP16→FP32) + `float16` |
| **Tier 2** | `gemm_q8_t2.comp`    | Native `.pkf` `PK_Q8` (16-row panels) | ~580 MB / ~98.5 MB     | `VK_KHR_shader_integer_dot_product` (`dotPacked4x8EXT`)      |
| **Tier 3** | `gemm_w8a16_t3.comp` | FP16 transposed `[K][R]` (`f16vec2`)  | ~1,160 MB / ~197 MB    | Vulkan 1.2 + `storageBuffer16BitAccess` + `shaderFloat16`    |

### Tier 1 vs Tier 2 Crossover (`2026-12-01`, updated `2026-12-02`)

At single-chunk `B=1` (`T <= 383`), Parakeet is partly weight-bandwidth-bound
so Tier 2 (`PK_Q8`, 580 MB) narrowly edged Tier 1 (`FP16`, 1.16 GB) on
Blackwell. Once `B <= 4` batching (`T <= 1,500`) shifts Parakeet into the
compute-bound regime, **Tier 1 (`coop_matrix`) wins cleanly on every NVIDIA
GPU** while **Tier 2 (`dot4x8`) wins decisively on AMD RDNA 3.5** (where Tier 1
probes at ~0.53× of Tier 2):

- RTX 5090 (`long300`, `B=4`): Tier 1 **0.148 s (2,040×)** vs Tier 2 0.171 s (1,766×)
- RTX A4000 (`test.wav` / `long300`, `B=4`): Tier 1 **0.119 s (505×) / 0.524 s (577×)** vs Tier 2 0.157 s (383×) / 0.596 s (507×)
- DGX Spark GB10 (`test.wav` / 87 min `long.wav`, `B=4`): Tier 1 **0.103 s (584×) / 8.62 s (605×)** vs Tier 2 0.110 s (546×) / 9.47 s (551×)
- AMD Strix Halo GFX1151 (`test.wav` / `conv2`): Tier 2 **0.115 s (520×) / 0.059 s (1,016×)** vs Tier 1 0.172 s / 0.077 s

`gpu/vk_device.c` picks Tier 1 whenever `g1 >= g2 * 0.85` (separating NVIDIA
Tensor Cores at 1.0–2.5× from AMD RDNA 3.5 at ~0.53× with a wide deadband so
unified clock jitter never flips tiers between runs). If FP16 weights plus
headroom exceed 85% of available memory (`VK_EXT_memory_budget` clamped against
OS `MemAvailable` / `ullAvailPhys` on unified memory), unpinned opens step down
deterministically to compact Tier 2.

### Per-Model Auto-Adoption Thresholds (`2026-12-02`)

Measured with the load-resilient per-thread DRAM-streaming CPU probe (`16 MB`
cycling slices, `CLOCK_THREAD_CPUTIME_ID` on POSIX, monotonic wall clock on
Windows, ~15 ms CPPC boost warmup) and ~20 ms GPU boost warmup:

- **Discrete GPUs (`PK_VK_ADOPT_RATIO_DISCRETE = 1.35`):** dedicated VRAM + TDP;
  adopted for both models (RTX 5090 ~7.9×, RTX A4000 ~13.1×, Win11 RTX Spark N1X ~2.6–2.9×).
- **Verified unified GPUs (`k_unified_devs` in `gpu/vk_device.c`):**
  on unified memory, shared package TDP and overlapping single-GEMM ratios make
  runtime ratio thresholds unreliable across runs (e.g. Strix Halo wins the
  diarizer at **1.39×** and loses Parakeet at **0.87×**, and under 200% CPU
  load its iGPU throttles from 2.0× down to ~1.05×). Verified chips run only
  their 64×64×64 mathematical correctness sanity check (~2 ms, skipping both
  secondary tier probes and the CPU race) so the same machine never flips tiers,
  batch size, or backend under load:
  - **NVIDIA GB10 / N1X:** Tier 1, both models (`diar 2.35–2.87×`; `ASR 1.12–3.23× 1m`, `2.81× 87m`).
  - **AMD Strix Halo (`GFX1151`):** Tier 2, diarizer only (`1.39×`; ASR stays on CPU; verified 30/30 idle + 20/20 under 200% CPU load).
  - **AMD Vega 8 (`RENOIR`):** Tier 3, diarizer only (`1.29×`; ASR stays on CPU).
- **Unlisted unified iGPUs (`PK_VK_ADOPT_RATIO_UNIFIED_DIAR = 1.50`):**
  auto-adopt the diarizer when GPU beats CPU by ≥1.50× (declining Radeon 880M
  at 0.65×, Intel Iris Xe at 0.52–0.84× idle/loaded, Intel N97 at 0.9×) and
  keep Parakeet on CPU (`--gpu` forces Parakeet on any Vulkan GPU).

---

## Shader & Numerical Climb Log

### `2026-12-01` — Initial bring-up, zero-spill attention & `B <= 4` batching

1. **Cross-vendor 0-bit-diff quantization (`exact_div127`):** SPIR-V `FDiv`
   only guarantees 2.5 ULP, causing 1-ULP `amax / 127.0f` disagreements on
   AMD RADV/Adrenalin and Intel ANV/Windows drivers. Replacing `amax / 127.0`
   with integer IEEE-754 mantissa division in `quant_cast.comp`,
   `layernorm.comp`, and `conv_glu_dw.comp` eliminated 100% of scale diffs
   across all 10 Linux + Windows GPUs (0/500,400 diffs exhaustively).
2. **Blackwell FMA contraction fix (`gemm_q8_t2.comp`):** RTX 5090 fused
   `acc * sc + bias` into an FMA (1-ULP diff vs `backend/ref`). Adding
   `precise float v = acc[i][j] * sc;` restored 0 bit-diffs on RTX 5090.
3. **Eliminating register spilling in FlashAttention (`rel_attn.comp`,
   `rope_attn.comp`):** Dynamically-indexed `float o[8]` / `float o[4][8]`
   accumulators caused NVIDIA, AMD RDNA, AMD GCN, and Intel compilers to spill
   accumulators to local memory. Replacing them with explicit `vec4 o0a, o0b,
o1a, o1b` registers cut `rel_attn` time by **3.4×–3.6×**:
   - RTX 5090: `18.8 ms → 7.4 ms` (`test.wav` lifted `686× → 946×`)
   - AMD Strix Halo: `31.3 ms → 9.3 ms`
   - AMD Vega 8: `257 ms → 71 ms`
4. **Register-only `layernorm.comp` (`D <= 1024`):** Holding 4 elements per
   thread in registers shrank shared memory from 17 KB to 1 KB with explicit
   `barrier()`s after reading `s_red[0]`.
5. **Multi-chunk batching (`B <= 4`) + parallel overlapped CPU decoding
   (`core/asr.c`, `gpu/vk_parakeet.c`):** Packing `B <= 4` compatible-length
   chunks into one `vkQueueSubmit` with shared `pos_emb(T3_max)` and per-slot
   length masking in `rel_attn.comp` / `conv_glu_dw.comp`, overlapped with 4
   lightweight CPU decoder workers (`a->gpu_dec[0..3]`):
   - RTX 5090 `test.wav`: `0.063 s (956×) → 0.055 s (1,092×)`
   - RTX 5090 `long300`: `0.261 s (1,161×) → 0.148 s (2,040×)` (Tier 1)
   - DGX Spark GB10 `test.wav`: `0.112 s (B=1) → 0.103 s (584×)`
   - Compact unified iGPUs (`unified && gpu_gmac < 4000`, e.g. Vega 8 840, Iris Xe
     850, N97 145) saturate their 8–24 EUs/CUs at `B=1`, whereas 40–170 SM/CU GPUs
     (RTX A4000 7,859, Strix Halo 10,500, GB10 14,000, RTX 5090 47,828) benefit from
     `B=4`. `gpu_pick_batch` caps length spread at `3×` (`nmin * 3u >= nmax`) as
     simple padding hygiene so short tail chunks aren't padded into $O(T_{\max}^2)$
     attention beside a much longer chunk.

### `2026-12-02` — ARM64 coherency, load-resilient probe & determinism hardening

6. **Missing Vulkan `HOST_READ` barriers on ARM64 unified memory (`vk_device.c`,
   `vk_parakeet.c`, `vk_diar.c`, `tests/vkcheck.c`):** On DGX Spark GB10
   (Grace ARM64 + Blackwell unified `HOST_CACHED | HOST_COHERENT` memory),
   reading mapped GPU output buffers after `vkWaitForFences` without an
   explicit `VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT → VK_PIPELINE_STAGE_HOST_BIT`
   (`SHADER_WRITE → HOST_READ`) barrier allowed stale cache lines to leak into
   1–10 frames on ~3/8–4/20 runs of 87-minute `long.wav`, and intermittently
   failed `probe_tier()`'s 64×64×64 sanity readback (flipping tiers or falling
   back to CPU). Adding `pk_vk_barrier_compute_to_host()` and
   `pk_vk_barrier_xfer_to_host()` eliminated both completely: **40/40
   consecutive 87-minute `long.wav` runs (~8,000 GPU chunks)** on GB10 produced
   identical hashes (`20/20` T1 `B=1` + `10/10` T1 `B=4` all
   `e85dd83034660b82e900aa5d157d8c67f3ac0239`; `10/10` T2 all
   `6b1150264f5f7e4c5d7f9eebc6b960e0be4fe060`).
7. **`--cpu` lane propagation (`core/asr.c`):** `lanes_ready()` / `run_lanes()`
   now force `PK_GPU_MODE_OFF` on worker lanes `1..k` so `--cpu` and
   `pk_asr_set_gpu(a, 0)` never open Vulkan on secondary lanes (verified 3/3
   byte-identical to `PKTITO_GPU=0` on GB10 `long.wav` with zero Mesa stderr,
   and 10/10 bit-exact on i9-12900HK v3 / v3 `--fast`).
8. **Load-resilient CPU adoption probe & clock warmup (`gpu/vk_device.c`):**
   Replaced the barrier-bound 4-rep full-pool GEMM (which collapsed from 900 to
   176–234 GMAC/s on i9-12900HK when another `pktito-c` ran, falsely adopting
   Iris Xe at 2.8–3.8×) with per-thread micro-GEMMs cycling across 16 MB of
   weights timed via `CLOCK_THREAD_CPUTIME_ID` (POSIX) / monotonic wall clock
   (Windows) over ≥15 ms for CPPC boost, plus ≥20 ms GPU boost warmup and a
   `0.85×` Tier 1/2 deadband. On i9-12900HK Iris Xe stays declined at `0.37×`
   idle and `0.53–0.63×` under 200% CPU overload (2 competing `pktito-c`
   processes); Strix Halo probes cleanly at `1.9–2.7×` (10/10); GB10 probes
   cleanly at `2.9–3.7×` Tier 1 (15/15).
9. **Memory budget, 128 MiB weight chunks & lazy pipelines (`vk_device.c`,
   `vk_parakeet.c`, `vk_diar.c`):** Added `pk_vk_avail_bytes()` using
   `VK_EXT_memory_budget` clamped against `/proc/meminfo` `MemAvailable` /
   `GlobalMemoryStatusEx` on unified memory, shrank weight buffer chunks from
   512 MiB to 128 MiB, respected explicit `PKTITO_GPU_TIER` pins, kept the
   winning device open on single-GPU systems, and switched to lazy per-model
   pipeline compilation (`pk_vk_ensure_model_pipes`).

---

### `2026-12-02` — one off switch, and the measuring switches under one name

The environment's part, as it stands for 1.0 (`core/env.c`, README
"Environment variables"). Rows above this one use the names of their day:

- `PKTITO_GPU` takes `0` alone, and it wins: every open is refused, whatever
  mode `pk_asr_set_gpu` set, so a program that sets a mode of its own still
  leaves its user a way off a driver that fails. `PKTITO_GPU=1` and the ten
  other spellings are gone: putting a model on the GPU is `--gpu` or
  `pk_asr_set_gpu(a, 2)`, where a failure has somewhere to be reported.
- `PKTITO_VK_CHECK` is `PKTITO_GPU_CHECK=1`, `PKTITO_VK_PROF` is
  `PKTITO_GPU_PROFILE=1`; `PKTITO_GPU_TIER` takes `1`, `2` or `3`.
- A variable that holds anything else is refused by `pk_model_load` with what
  it takes, where before `PKTITO_GPU_DEV=x` or `PKTITO_GPU_TIER=teir1` ran as
  if unset.

`make check-c` on the Mac (no Vulkan), GB10 and the i9-12900HK's Iris Xe
after the change: the same transcripts and hashes as before it, and
`tests/gpucheck` under `PKTITO_GPU=0` finds a transcriber told the GPU
opening nothing.

### `2026-12-03` — Adreno X1-85 and X2-85, and a transcriber that asks before it times

The first runs on a Snapdragon's GPU (Windows 11 on Arm, llvm-mingw clang
23.1.2; an X Elite X1E-78-100 with an Adreno X1-85, Vulkan 1.3.295, and an X2
Elite X2E-84-100 with an X2-85, Vulkan 1.4.295; the engine at `ffb52f8`, run
by the Windows session, and this entry's changes rerun on both).

**Tier 2 is not `ref`'s bits there.** Both have `dot4x8` and no cooperative
matrices, so they run tier 2. `tests/vkcheck`'s tier-2 products are `ref`'s
bits over one block of 32 inputs (`K=32`) and not over more: of the 25,968
values in the four cases with `K >= 64`, 13,769 differ, by 6.1e-5 at most,
the same values on both GPUs. The integer part cannot differ, so it is the
float accumulation across blocks (`fma(float(s), d, acc)` in
`gemm_q8_t2.comp`) that rounds another way there. The probe had it right
already (`tier2-q8 (dot4x8)`, without "exact"), and the engine runs such a
GPU as it runs tiers 1 and 3. `vkcheck` held every tier-2 GPU to bits, so
`check-c` could not pass on a Snapdragon PC. It now holds tier 2 to bits on
Intel's, AMD's and NVIDIA's GPUs and wherever the probe finds it exact, and
elsewhere to the tolerance tier 2's activations have (1e-4), and says which
on its last line. Not tried: an fma built from exact products in the shader,
which would cost several times the float work for a GPU the probe declines.

Transcripts on these GPUs (`--gpu`): `test.wav` the CPU's words, ch01 (640 s)
1 word of 2,194 from the CPU's, one hash in 20 runs on the X2 Elite.

**The probe and the encoder disagree there, and it is not settled.** The
probe says 386 against the CPU's 3,027 GMAC/s on the X2 Elite (0.13x; 251
against 2,170 on the X Elite), and declines both models. Forced, the X2-85
runs ch01 at 154.7x real time against the twelve cores' 152.0x: level, where
the probe's ratio says eight times slower. Parakeet stays on the CPU there
either way (an unlisted GPU sharing the CPU's memory). The diarizer, which
the probe decides, was not timed on either; that is the measurement to make
before either GPU goes in `k_unified_devs`.

**A transcriber no longer pays for a timing whose answer is fixed.** On a
machine whose GPUs all share the CPU's memory and are not in the table for
Parakeet, a transcriber left to choose is on the CPU whatever the probe
measures, and the probe ran anyway, in every process. The probe is now two
halves (`list_devices_locked`, then the timing), and `pk_vk_asr_open` asks
the list first (`pk_vk_asr_never`). One run of `test.wav`, no device named,
against `--cpu`:

| Machine                | `--cpu` | before | after   | `PKTITO_GPU=0` |
| ---------------------- | ------- | ------ | ------- | -------------- |
| i9-12900HK, Iris Xe    | 0.88 s  | 0.98 s | 0.90 s  |                |
| X2 Elite, Adreno X2-85 | 0.537 s |        | 0.705 s | 0.536 s        |

(i9: three runs each, the middle one; X2 Elite: the median of seven. Its
"before" was not timed on `test.wav`: over ch01 it was 4.71 s against
`--cpu`'s 4.21 s, 0.5 s.) What is left is the Vulkan loader and its
instance, which the list needs: 0.02 s on the i9 under Linux, 0.17 s on the
X2 Elite under Windows. `PKTITO_GPU=0` is the way to pay none of it. A
diarizer, and `pktito-c info`, still time the GPU. `tests/gpucheck` now asks
a transcriber before the machine's probe has run and holds its answer to
the one after.

**Reasons say what was found.** Each ended "— using CPU", which is what a run
left to choose does and not what `--gpu` does: `--gpu: no GPU runs the
encoder here: no compatible Vulkan compute GPU — using CPU`, and exit 1.
They end at the finding now.

**`gen_spv.py --check` and glslang's version.** It compared the whole header,
first line and all, so it passed under 15.2.0 alone. Under 16.2.0 ten of the
eleven shaders compile to the same bytes and `gemm_w8a16_t1` to 14,904 for
15,144, with no source changed. It now ends 0 where every shader's bytes
match, whichever glslang, 1 where they differ under the header's own
version, and 2, "cannot check", where they differ under another.

`make check-c` after these: the i9-12900HK (Iris Xe, tier 2, exact) and GB10
(tier 1), 0 warnings; `vkcheck` on the N1X under Windows (80 checks) and on
both Adrenos (72, with the line above).

### `2026-12-03` — A submission cut off: the X2-85's wrong transcripts

Found by the Windows session rerunning `0a4e20d` on the X2 Elite: `--gpu`
gave a wrong transcript of `test.wav` in 7 runs of 20 (one chunk garbled,
cosine 0.21 to the CPU's encoder output), at every `PKTITO_GPU_BATCH`, and
never on the X1-85 or with `PKTITO_GPU_TIER=3`. No run left to choose
reaches that GPU, so it was `--gpu`'s alone.

**What it was not.** The tier-2 product: `gemm_q8_t2` and `gemm_w8a16_t3`
at Parakeet's sizes, six cases, 100 runs each, gave one result every time
on the X2-85. One pass of every kernel passes there.

**What it was.** An encode was one submission. Ending the command buffer
and submitting at the barriers of any one of a layer's four modules, or
once every 12 layers, gave 20 right of 20 (30 of 30 once a layer); splitting
only the subsampling did not (14 of 20). With each submission's time printed beside
the transcript's hash, every wrong run held a submission of 2.52 to 2.57 s,
no right run held one over 2.42 s, and after it the run printed no more:
the next submission fails at once and the CPU takes over. The driver stops a
submission at 2.5 s and reports it finished: `vkQueueSubmit`,
`vkWaitForFences` and `vkDeviceWaitIdle` all `VK_SUCCESS`, the buffers as
far as it got. Windows' event log has no display-driver reset for it, and
`TdrDelay` is not set there.

**Why a 0.75 s encode takes 2.5 s.** The same 30 s chunk is 0.75 s or 1.8
to 2.6 s on that GPU. It is the CPU: with a thread polling the fence
(`vkWaitForFences` with no timeout, in a loop) instead of sleeping in it,
the 30 s chunks of a 480 s recording were 0.63 to 0.76 s each, and
sleeping, 1.4 to 2.7 s, whatever rest the machine had before. The whole
recording, `--gpu` against `--cpu`: 15.4 s polling, 39.4 s sleeping, 4.05 s
on the CPU (X2 Elite on mains, Windows' "best performance"). So the 154.7x
the entry above gives for ch01 forced cannot have been the GPU's: 640 s is
16 s of encoding there at the least, and a run then went to the CPU at its
first cut-off submission and said nothing. The probe's 0.13x was the better
figure, and the question that entry left open is closed: at its best the
X2-85 is a quarter of its CPU's speed on Parakeet, and the diarizer on it,
which the Windows session timed, is 8 to 12 times slower than the CPU's.
Polling is not adopted: a core spent to make a GPU lose by less.

**The change.** Two parts, each for every GPU.

- `pk_vk_cmd_done` / `pk_vk_submit_done` (`gpu/vk_device.c`): the last
  command of a submission copies four bytes the host chose, and the host
  reads them back. A submission that was cut off never reaches the copy,
  and is a failed encode, whatever Vulkan returned. `tests/vkcheck` holds a
  submission without the copy to be refused and one with it to pass.
- `PK_VK_PART_S` (`gpu/vk_parakeet.c`): a Parakeet encode is submitted in
  parts of about 0.4 s, sized by the pace of the part before, a part
  ending between two layers. The first encode of a transcriber sends one
  layer first to have a pace. A diarizer's step stays one submission.

After it, X2 Elite, `--gpu`: 70 of 70 runs of `test.wav` the CPU's words
(30 and 20 with the submissions printed, 5 to 9 an encode; 20 more on the
build that is committed), and the 480 s recording one hash in four runs.
X Elite: 20 of 20, and `speakers --gpu` 5 of 5.

What it costs where an encode never came near the limit (`test.wav`,
`--gpu`, the wait alone, six runs each way on the N1X under Windows):

| Encode                      | one submission | after   |
| --------------------------- | -------------- | ------- |
| first, B=2 (two parts)      | 68.4 ms        | 70.3 ms |
| later, B=1 (40 frames, one) | 23.4 ms        | 24.1 ms |

The Iris Xe's first 30 s chunk is 3 submissions (0.46 s) and its later ones
1 (0.44 s); GB10's are 2 and 1.

**`--gpu` to the end.** A failed encode has always dropped the GPU and gone
on on the CPU, right for a run left to choose. Under `--gpu` it was the
other device run quietly: `pktito-c` now ends such a run 1, with
`--gpu: GPU encode failed: the CPU ran the rest`, its output whole. Held by
hand, with a submission made to fail in a scratch build on GB10: exit 1 and
the line for a transcriber and for `speakers`, exit 0 and no line without
`--gpu`.

**Seen on the way, open.** On the N1X `quant_cast`'s int8 output was one
step from `ref`'s in one value (byte 9,650, 0xb2 for 0xb3) under other
random inputs than `vkcheck`'s own, which pass: the shader's `127.0 / amax`
is a division the GPU need not round as the CPU does. Tier 2 "exact" on
NVIDIA is exact on `vkcheck`'s data, then, and not proven beyond it; the
transcripts and WER above are measured through it.

`make check-c` after these: the M4 Pro, the i9-12900HK (Iris Xe, 74
checks), GB10 (82), the N1X under Windows (`check-c.sh` and `check-c.ps1`,
82), 0 warnings each; `vkcheck` (74, with tier 2's line) and
`tests/gpucheck` on both Adrenos.

### `2026-12-03` — The proof's copy waits for what it proves

Found reading the entry above against the Vulkan specification, not on a
GPU. Two commands of one command buffer are ordered only where a barrier
says so, and none recorded ahead of `pk_vk_cmd_done`'s four-byte copy made
a transfer command wait: the layers' barriers are compute to compute, a
submission's last is compute or transfer to the host. A driver was free to
run the copy ahead of the dispatches, and a submission cut off after it
would then have passed for whole. No driver here does: the X2-85's cut
submissions were all refused before this change (the entry above).

**The change.** One barrier ahead of the copy that names no memory, compute
and transfer to transfer: every dispatch and copy recorded so far has
finished before the four bytes move.

**Measured.** The X2-85 with an encode sent as one submission again
(`PK_VK_PART_S` 100 in a scratch build, `--gpu`, `test.wav`): 7 runs of 20
cut off, each ended 1 with `--gpu: GPU encode failed: the CPU ran the
rest` and the CPU's transcript; the other 13 ended 0 with the same text. As
built, 30 of 30 there and 20 of 20 on the X1-85 give one transcript and
end 0, `speakers --gpu` 5 of 5 on the X1-85.

The wait for an encode (`test.wav`, `--gpu`, five runs each way, the range):

| Encode           | GPU  | before          | after           |
| ---------------- | ---- | --------------- | --------------- |
| first, B=2 (two) | N1X  | 67.9 to 69.4 ms | 68.8 to 73.4 ms |
| later, B=1 (one) | N1X  | 23.4 to 24.1 ms | 23.5 to 24.2 ms |
| first, B=2 (two) | GB10 | 66.9 to 71.4 ms | 67.7 to 68.9 ms |
| later, B=1 (one) | GB10 | 23.6 to 25.7 ms | 24.2 to 26.3 ms |

Nothing outside the spread between runs. `make check-c` after it: the
i9-12900HK (Iris Xe, 74 checks), GB10 (82), the N1X under Windows
(`check-c.sh` and `check-c.ps1`, 82), 0 warnings each; `vkcheck` (74) and
`tests/gpucheck` on both Adrenos.

## Shader Verification (`tests/vkcheck`, 11/11 GPUs)

Every compute shader (including uneven `B=3` batching `T = {37, 19, 7}` for
`conv_glu_dw` and `rel_attn`, NaN/Inf/edge quantization blocks, and `R=16`
diarizer `head_out` GEMM) passed against `backend/ref` on 11 live GPUs:

| GPU                                      | OS / Driver                       | Tiers      | `vkcheck` |
| ---------------------------------------- | --------------------------------- | ---------- | --------- |
| NVIDIA GeForce RTX 5090                  | Win11 / Vulkan 1.4.351 (discrete) | T1, T2, T3 | 80/80 ok  |
| NVIDIA RTX A4000                         | Linux / Vulkan 1.4.312 (discrete) | T1, T2, T3 | 80/80 ok  |
| NVIDIA GB10 (DGX Spark)                  | Linux / Vulkan 1.4.312 (unified)  | T1, T2, T3 | 80/80 ok  |
| NVIDIA RTX Spark N1X (6144-core)         | Win11 ARM64 / Vulkan 1.4.351      | T1, T2, T3 | 80/80 ok  |
| AMD Radeon Graphics (Strix Halo GFX1151) | Linux / Vulkan 1.4.318 (unified)  | T1, T2, T3 | 80/80 ok  |
| AMD Radeon 880M                          | Win11 / Vulkan 1.3.302 (unified)  | T1, T2, T3 | 80/80 ok  |
| AMD Radeon Graphics (Vega 8 RENOIR)      | Linux / Vulkan 1.4.335 (unified)  | T3         | 64/64 ok  |
| Intel Iris Xe Graphics (ADL GT2)         | Linux / Vulkan 1.4.335 (unified)  | T2, T3     | 72/72 ok  |
| Intel Iris Xe Graphics                   | Win11 / Vulkan 1.4.323 (unified)  | T2, T3     | 72/72 ok  |
| Intel UHD (Core 3 304)                   | Win11 / Vulkan 1.4.356 (unified)  | T2, T3     | 72/72 ok  |
| Intel UHD Graphics (N97)                 | Win11 / Vulkan 1.3.224 (unified)  | T2, T3     | 72/72 ok  |

---

## Accuracy Verification

### Parakeet TDT 0.6B (`v2`) — Paired `dlogp` & Encoder Error vs Float32 NeMo (`ls200`, `2026-12-02`)

Live encoder outputs from `libpktito` (CPU `ref` and Vulkan Tiers 1–3 on AMD
Strix Halo) scored through `tools/quantcheck.py`'s `path_logp` and float32
reference decoder over all 200 LibriSpeech recordings (26.5 min, 4,226 words),
mirroring `tools/ane/anecheck.py`:

| Encoder Path                  | WER   | Errors / Words | Changed vs f32 | Paired `dlogp` | `t`  | `enc err` |
| ----------------------------- | ----- | -------------- | -------------- | -------------- | ---- | --------- |
| NeMo `f32` (reference)        | 1.51% | 64 / 4,226     | —              | —              | —    | —         |
| CPU `ref` (int8 `qb=32`)      | 1.49% | 63 / 4,226     | 2 / 200        | -0.01204       | -2.1 | 0.0366    |
| Vulkan **T1** (`coop_matrix`) | 1.51% | 64 / 4,226     | 4 / 200        | -0.02161       | -2.5 | 0.0308    |
| Vulkan **T2** (`dot4x8` q8)   | 1.49% | 63 / 4,226     | 2 / 200        | -0.01428       | -2.4 | 0.0372    |
| Vulkan **T3** (`f16vec2`)     | 1.49% | 63 / 4,226     | 5 / 200        | -0.02112       | -2.6 | 0.0308    |

### Parakeet TDT 0.6B — Full 560-Recording Corpus WER (RTX 5090, `2026-12-01`)

| Corpus                               | Backend / Tier                    | WER   | Errors / Words | Differ vs NeMo f32 | WER vs NeMo f32 |
| ------------------------------------ | --------------------------------- | ----- | -------------- | ------------------ | --------------- |
| **LibriSpeech 200** (`v2`, 26.5 min) | CPU `ref` (bit-exact)             | 1.51% | 64 / 4,226     | 4 / 200            | 0.07%           |
| **LibriSpeech 200** (`v2`, 26.5 min) | Vulkan **T1** (`coop_matrix` f16) | 1.49% | 63 / 4,226     | 5 / 200            | 0.05%           |
| **LibriSpeech 200** (`v2`, 26.5 min) | Vulkan **T2** (`dot4x8` q8)       | 1.49% | 63 / 4,226     | 4 / 200            | 0.05%           |
| **LibriSpeech 200** (`v2`, 26.5 min) | Vulkan **T3** (`f16vec2`)         | 1.49% | 63 / 4,226     | 4 / 200            | 0.05%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | CPU `ref` (bit-exact)             | 4.42% | 338 / 7,649    | 45 / 360           | 0.35%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | Vulkan **T1** (`coop_matrix` f16) | 4.45% | 340 / 7,649    | 46 / 360           | 0.42%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | Vulkan **T2** (`dot4x8` q8)       | 4.37% | 334 / 7,649    | 44 / 360           | 0.45%           |
| **FLEURS 6-lang** (`v3`, 70.2 min)   | Vulkan **T3** (`f16vec2`)         | 4.43% | 339 / 7,649    | 42 / 360           | 0.39%           |

Encoder cosine similarity vs CPU `ref` on `test.wav`: mean `0.99988–0.99990`, 0 NaNs across all 3 tiers.

### Nemotron-3 Diarization — Parity on `tests/data/conv2.wav` (60 s, 92,032 probs, `2026-12-01`)

- **Probability MAE vs CPU `ref`:** `0.00002` (Tier 2), `0.00003` (Tiers 1 & 3), 0 NaNs.
- **Decision flips (`p > 0.5`):** `0–3 / 92,032` (`0.00%–0.01%`).
- **Speaker turn diff vs `tests/data/conv2.speakers.txt`:** **0.000 s diff** (byte-for-byte identical) on RTX 5090 (T1, T2, T3), DGX Spark GB10 (T2), and Vega 8 (T3); 10 ms edge on one turn on Strix Halo (T2) and Intel Iris Xe (T2).
- **`tests/holdcheck` (9 streaming / held runs):** passed 9/9 on RTX 5090, RTX A4000, GB10, Strix Halo, Vega 8, and Iris Xe.

---

## End-to-End Speed Benchmarks (`2026-12-01` / `2026-12-02`)

### Parakeet TDT 0.6B (`parakeet-tdt-0.6b-v2`, Best of 5 unless noted)

| Board                           | Host CPU               | Tier / Auto Policy          | Clip                | CPU Time (×RT)     | Vulkan GPU Time (×RT)              | GPU vs CPU             |
| ------------------------------- | ---------------------- | --------------------------- | ------------------- | ------------------ | ---------------------------------- | ---------------------- |
| **RTX 5090** (Win11)            | 16c 9950X AVX-512 VNNI | T1 / auto (`B=4`)           | `test.wav` (60 s)   | 0.131 s (457×)     | **0.055 s (1,092×)** (T2: 0.054 s) | **2.38×**              |
| **RTX 5090** (Win11)            | 16c 9950X AVX-512 VNNI | T1 / auto (`B=4`)           | `long300` (302.5 s) | 0.301 s (1,004×)   | **0.148 s (2,040×)** (T2: 0.171 s) | **2.03×**              |
| **RTX A4000** (Linux)           | 8c Ryzen 7 5700X AVX2  | T1 / auto (`B=4`)           | `test.wav` (60 s)   | 0.541 s (111×)     | **0.119 s (505×)** (T2: 0.157 s)   | **4.55×**              |
| **RTX A4000** (Linux)           | 8c Ryzen 7 5700X AVX2  | T1 / auto (`B=4`)           | `long300` (302.5 s) | 0.739 s (409×)     | **0.524 s (577×)** (T2: 0.596 s)   | **1.41×**              |
| **DGX Spark GB10** (Linux)      | 20c Grace SVE+I8MM     | T1 / auto (`B=4`)           | `test.wav` (60 s)   | 0.115 s (520×)     | **0.103 s (584×)** (T2: 0.110 s)   | **1.12×**              |
| **DGX Spark GB10** (Linux)      | 20c Grace SVE+I8MM     | T1 / auto (`B=4`, cold CLI) | `long.wav` (87 min) | 24.2 s (215×)      | **8.62 s (605×)** (T2: 9.47 s)     | **2.81×**              |
| **RTX Spark N1X** (Win11 ARM64) | 20c Grace SVE+I8MM     | T1 / auto (`B=4`)           | `test.wav` (60 s)   | 0.333 s (180×)     | **0.103 s (585×)**                 | **3.23×**              |
| **Strix Halo** (Linux)          | 16c Zen 5 AVX-512 VNNI | T2 / auto → CPU (ASR)       | `test.wav` (60 s)   | **0.102 s (587×)** | 0.115 s (`--gpu`, 520×)            | 0.89× (declined → CPU) |
| **Strix Halo** (Linux)          | 16c Zen 5 AVX-512 VNNI | T2 / auto → CPU (ASR)       | `test5m` (300 s)    | **0.442 s (679×)** | 0.507 s (`--gpu`, 592×)            | 0.87× (declined → CPU) |
| **Vega 8** (Linux)              | 8c Zen 2 AVX2          | T3 / auto → CPU (ASR)       | `test.wav` (60 s)   | 0.829 s (72.3×)    | 0.800 s (`--gpu`, 75.0×)           | 1.04× (declined → CPU) |
| **Intel N97** (Win11)           | 4c Alder Lake-N VNNI   | T2 / auto → CPU             | `test.wav` (60 s)   | 4.158 s (14.4×)    | 3.757 s (`--gpu`, 16.0×)           | 1.11× (declined → CPU) |
| **Radeon 880M** (Win11)         | 10c Zen 5 AVX-512 VNNI | T2 / auto → CPU             | `test.wav` (60 s)   | **0.350 s (171×)** | 0.542 s (`--gpu`, 111×)            | 0.65× (declined → CPU) |
| **Iris Xe** (Linux)             | 14c i9-12900HK VNNI    | T2 / auto → CPU             | `test.wav` (60 s)   | **0.25 s (240×)**  | slower (`--gpu`)                   | 0.37× probe → CPU      |

### Nemotron-3 Diarization (`nemotron-3-diarization.pkf`, Best of 5)

| Board                           | Host CPU               | Tier / Auto Policy | Clip                | CPU Time (×RT) | Vulkan GPU Time (×RT)                       | GPU vs CPU     |
| ------------------------------- | ---------------------- | ------------------ | ------------------- | -------------- | ------------------------------------------- | -------------- |
| **RTX 5090** (Win11)            | 16c 9950X AVX-512 VNNI | T1 / T2 / auto     | `conv2.wav` (60 s)  | 0.107 s (563×) | **0.040 s (1,493×)** / **0.036 s (1,650×)** | **2.68–2.97×** |
| **RTX 5090** (Win11)            | 16c 9950X AVX-512 VNNI | T1 / T2 / auto     | `long300` (302.5 s) | 0.560 s (540×) | **0.187 s (1,621×)** / **0.183 s (1,657×)** | **3.00–3.06×** |
| **RTX A4000** (Linux)           | 8c Ryzen 7 5700X AVX2  | T1 / T2 / auto     | `conv2.wav` (60 s)  | 0.331 s (181×) | **0.071 s (844×)** / **0.073 s (821×)**     | **4.66×**      |
| **RTX A4000** (Linux)           | 8c Ryzen 7 5700X AVX2  | T2 / auto          | `long300` (302.5 s) | 1.832 s (165×) | **0.427 s (708×)**                          | **4.29×**      |
| **DGX Spark GB10** (Linux)      | 20c Grace X925 SVE     | T1 / T2 / auto     | `conv2.wav` (60 s)  | 0.137 s (437×) | **0.059 s (1,016–1,025×)**                  | **2.35×**      |
| **RTX Spark N1X** (Win11 ARM64) | 20c Grace SVE+I8MM     | T1 / auto          | `conv2.wav` (60 s)  | 0.175 s (342×) | **0.061 s (977×)**                          | **2.87×**      |
| **Strix Halo** (Linux)          | 16c Zen 5 AVX-512 VNNI | T2 / auto          | `conv2.wav` (60 s)  | 0.082 s (732×) | **0.059 s (1,016×)**                        | **1.39×**      |
| **Vega 8** (Linux)              | 8c Zen 2 AVX2          | T3 / auto          | `conv2.wav` (60 s)  | 0.455 s (132×) | **0.354 s (169×)**                          | **1.29×**      |

---

### `2026-12-09` — Cohere Transcribe 2 (`nano` 456M and `2B` 2.15B) Vulkan Encoder & Continuous Batching

Added full Tier 1/2/3 Vulkan GPU acceleration for the **Cohere Transcribe 2**
FastConformer encoder (`gpu/vk_cohere.c`, wired through `gpu/gpu.h`,
`core/cohere.c`, `core/cohere_encoder.c`, `core/asr.c`, and `core/cli.c`),
including intermediate alignment tap readbacks (`hc` at `align_ctc_layer`, `hb`
at `align_boundary_layer`) with full compute/transfer/host barriers.

#### Shaders & Numerical Design (`gpu/shaders_spv.h`, 14 shaders, `glslang 16.7.0`)

1. **Reused kernels:** `gemm_w8a16_t1.comp`, `gemm_q8_t2.comp`,
   `gemm_w8a16_t3.comp`, `conv_glu_dw.comp`, and `quant_cast.comp` unchanged.
2. **Extended kernels:** `conv3x3s2.comp` (+bit 2 = SiLU for Cohere `conv0`) and
   `layernorm.comp` (+bit 2 = RMSNorm without mean subtraction or bias, with
   both `D <= 1024` register fast path and `D = 1280` general path).
3. **New Cohere kernels:**
   - `cohere_swiglu.comp`: fused `silu(G) * U` writing FP32 (`mode 0`), exact
     `PK_Q8 qb=32` (`mode 1`, `exact_div127`), or pre-scaled FP16 (`mode 2`).
   - `cohere_qknorm_rope.comp`: fused in-place per-head QK-RMSNorm + RoPE across
     `B <= 4` batched chunks (`local_size_x = 128`, 1 thread per RoPE pair).
   - `cohere_attn.comp`: batched `B <= 4` zero-spill FlashAttention for
     `dk <= 160` (`vec4 o0a, o0b; vec2 o0c;`, specialized fast loops for nano
     `dk = 96` and 2B `dk = 160`, 16.3 KB LDS).
4. **Exact power-of-2 FP16 weight scaling (Tier 1 & Tier 3):**
   - `att.q` and `att.k` have per-row weight steps down to `8.83e-6` (FP16
     subnormals) and `max|W| = 0.075`. Unpacking `W_q, W_k` scaled by
     `CO_QK_SCALE = 32.0f` and passing `qk_eps = rms_eps * 1024.0f` into
     `cohere_qknorm_rope.comp` is algebraically exact and keeps all weights
     normal with zero extra ops.
   - `ff1.down` and `ff2.down` have weight steps down to `1.01e-5` and SwiGLU
     inputs up to `17,033` in 2B. Multiplying `W_down` by `CO_FF_SCALE = 16.0f`
     and `cohere_swiglu.comp` FP16 output by `0.0625f` (`1/16`) eliminates both
     weight subnormals and FP16 activation overflow with zero mantissa rounding.
5. **Large-model weight pool:** `PK_VK_CO_MAX_WBUFS = 64` (128 MiB chunks) to
   accommodate 2B Tier 1's ~3.95 GB FP16 weight table (~34 chunks; ~1.97 GB in
   Tier 2; nano is ~716 MB T1 / ~358 MB T2).

#### Unit Checks, Cosine Parity, Corpus Accuracy & Determinism

- **`tests/vkcheck`** (extended with RMSNorm, SiLU `conv3x3s2`, SwiGLU,
  QK-RMSNorm+RoPE, and Cohere FlashAttention): **121/121 ok** on NVIDIA GB10
  (`T1=1 T2=1 T3=1`) and NVIDIA RTX 5090 (`T1=1 T2=1 T3=1`), **113/113 ok** on
  Intel Iris Xe ADL GT2 (`T1=0 T2=1 T3=1`) and Qualcomm Adreno X2-85
  (`T1=0 T2=1 T3=1`, T2 error `6.1e-5 <= 1e-4`).
- **`PKTITO_GPU_CHECK=1` encoder cosine vs CPU int8 (`test.wav`, 3 chunks, 0 NaNs):**
  - RTX 5090: nano T1 `0.99982–0.99996`, 2B T1 `0.99729–0.99982`
  - GB10 nano: T1 `0.99982–0.99996`, T2 `0.99991–0.99995`, T3 `0.99734–0.99992`
  - GB10 2B (48 layers): T1 `0.99729–0.99982`, T2 `0.99906–0.99985`, T3 `0.99233–0.99966`
  - Iris Xe nano: T2 `0.99988–0.99994`, T3 `0.99739–0.99992`
- **498-recording corpus accuracy (`ls200` + 5 FLEURS, 5,069 s, GB10 vs CPU int8):**

| Model & Tier                     | Changed / 498 | WER CPU → GPU (diff)  | `dlogp/tok` (`paired t`) | Flips | Word times exact / `<=10ms` / `>90ms` |
| -------------------------------- | ------------- | --------------------- | ------------------------ | ----- | ------------------------------------- |
| **nano T1** (`coop_matrix` FP16) | 6 / 498       | 2.80% → 2.83% (0.03%) | `+0.00001` (`t=+0.6`)    | 6     | 98.88% / 99.88% / 1 of 10,648         |
| **nano T2** (`dot4x8` int8 Q8)   | 6 / 498       | 2.80% → 2.83% (0.03%) | `-0.00000` (`t=+0.6`)    | 6     | 98.91% / 99.91% / 0 of 10,648         |
| **2B T1** (`coop_matrix` FP16)   | **1 / 498**   | 2.02% → 2.02% (0.00%) | `+0.00003` (`t=+1.5`)    | 1     | 97.47% / 99.73% / 4 of 10,643         |
| **2B T2** (`dot4x8` int8 Q8)     | 4 / 498       | 2.02% → 2.02% (0.03%) | `-0.00001` (`t=-0.7`)    | 4     | 99.08% / 99.87% / 2 of 10,643         |

- **Determinism on ARM64 unified memory (GB10, `ch01`, 230 GPU chunks each):**
  - Nano T1: **10/10 identical SHA-256 JSON hashes** (`4eb0b9765eeb700a...`).
  - 2B T1: **10/10 identical SHA-256 JSON hashes** (`d1e82339fcc15845...`).

#### Continuous-Batching Climb (`core/cohere.c`, `co_run_chunks_gpu`)

`PKTITO_GPU_PROFILE=1` on GB10 T1 (`B=4`) measured `19.8–21.4 ms/chunk`
(`6.27 TMAC/s` eff.) on nano and `77–85 ms/chunk` (`8.78 TMAC/s` eff., 87% of
peak GEMM; T2 is `98–103 ms/chunk`) on 2B. End-to-end climb hypotheses:

- **`H_V1` (`first_gb = min(2, max_gb)`, subsequent `max_gb = 4`):** halved
  cold-start GPU pipeline fill latency (`309 ms → 164 ms` on 2B, `79 ms → 41 ms`
  on nano) while keeping overlapped batches at `B=4` to halve unified DRAM
  weight reads. Kept.
- **`H_V2` (`min_batch = 4` when `max_gb < 2`):** prevented compact iGPUs (Iris
  Xe, `max_gb = 1`) from decoding at `nact = 1` (`tokens 5.389 s → 2.670 s`,
  cutting Iris Xe `ch01` nano `6.965 s → 6.731 s`). Kept.
- **`H_V3` (persistent `c->gpu_gb` + zero-copy `feat`/`hc`/`hb` pointer swaps):**
  eliminated per-call 47 MB page faults and 135 MB tap copies on 2B (`test.wav`
  nano `0.198 s → 0.179 s`, 2B `0.486 s → 0.397 s`). Kept.
- **`H_V4` (`B = 12` default decoder slot pool on GPU for 2B):** kept incoming
  GPU batches from stalling on full 8-slot decoder waves (`ch01` 2B
  `2.980 s → 2.764 s`). Kept.

#### End-to-End Speed Benchmarks (`pktito-c bench`, Best of 3, vs Climbed CPU)

| Board                          | Host CPU               | Model | Clip              | CPU Time (×RT)   | Vulkan T1 (×RT)      | Vulkan T2 (×RT)      | Best GPU vs CPU                     |
| ------------------------------ | ---------------------- | ----- | ----------------- | ---------------- | -------------------- | -------------------- | ----------------------------------- |
| **RTX 5090** (Win11)           | 16c 9950X AVX-512 VNNI | nano  | `test.wav` (60 s) | 0.255 s (235.7×) | **0.171 s (351.6×)** | —                    | **1.49×** (T1 auto, 8.7 ms/chunk)   |
| **RTX 5090** (Win11)           | 16c 9950X AVX-512 VNNI | nano  | `ch01` (640.5 s)  | 2.543 s (251.9×) | 1.378 s (464.9×)     | **1.359 s (471.4×)** | **1.87×** (T1 auto, 18 ms enc wait) |
| **RTX 5090** (Win11)           | 16c 9950X AVX-512 VNNI | 2B    | `test.wav` (60 s) | —                | **0.341 s (175.8×)** | —                    | 30.9 ms/chunk (`B=2`), 55 ms wait   |
| **RTX 5090** (Win11)           | 16c 9950X AVX-512 VNNI | 2B    | `ch01` (640.5 s)  | 7.724 s (82.9×)  | 2.740 s (233.7×)     | **2.710 s (236.4×)** | **2.85×** (T1 auto, 62 ms enc wait) |
| **DGX Spark GB10** (Linux)     | 20c Grace SVE+I8MM     | nano  | `test.wav` (60 s) | 0.358 s (167.4×) | **0.179 s (334.7×)** | 0.195 s (307.5×)     | **2.00×** (T1 auto)                 |
| **DGX Spark GB10** (Linux)     | 20c Grace SVE+I8MM     | nano  | `ch01` (640.5 s)  | 3.500 s (183.0×) | 1.441 s (444.5×)     | **1.435 s (446.2×)** | **2.44×** (T1 auto)                 |
| **DGX Spark GB10** (Linux)     | 20c Grace SVE+I8MM     | 2B    | `test.wav` (60 s) | —                | **0.397 s (151.0×)** | 0.421 s (142.5×)     | T1 +6% over T2                      |
| **DGX Spark GB10** (Linux)     | 20c Grace SVE+I8MM     | 2B    | `ch01` (640.5 s)  | 11.704 s (54.7×) | **2.764 s (231.7×)** | 3.074 s (208.4×)     | **4.23×** (T1 auto)                 |
| **Iris Xe** (Linux)            | 14c i9-12900HK VNNI    | nano  | `ch01` (640.5 s)  | 7.467 s (85.8×)  | n/a                  | **6.731 s (95.2×)**  | **1.11×** (`--gpu`, declined auto)  |
| **Adreno X2-85** (Win11 ARM64) | 6P Oryon SVE+I8MM      | nano  | `test.wav` (60 s) | 0.595 s (100.8×) | n/a                  | 1.251 s (48.0×)      | 0.48× (`--gpu`, declined auto)      |
| **Adreno X2-85** (Win11 ARM64) | 6P Oryon SVE+I8MM      | nano  | `ch01` (640.5 s)  | 7.638 s (83.9×)  | n/a                  | 12.999 s (49.3×)     | 0.59× (`--gpu`, declined auto)      |

On RTX 5090 (`gpucheck.exe`: `50,969 vs 6,583 GMAC/s = 7.7×` nano, `50,549 vs 6,902 = 7.3×` 2B), `PKTITO_GPU_PROFILE=1` T1 (`B=2`) runs at **8.70 ms/chunk** on nano and **30.87 ms/chunk** on 2B; on `ch01` the encoder is >97% hidden behind 16-core Zen 5 CPU decoding (`18 ms` wait nano, `62 ms` wait 2B), so T1 and T2 reach virtually identical wall times (`464.9×–471.4×` nano, `233.7×–236.4×` 2B).

### 2026-12-11 — Iris Xe, tier 2 on Linux and Windows (hypotheses)

Both the 12900HK (Mesa 26.2.4) and i7-1185G7 (Intel 101.7085) pass
113 checks at a60f0b2. On the former the three calls of Cohere nano's
encoder take 155, 250 and 124 ms after warmup. Their 265 GMAC of dense
products would take about 270 ms at the probe's 981 GMAC/s. For 2B
the same count is 1471 GMAC in 2149 ms. Test the GPU batch sizes
separately, then the tier 2 product shared by both models and Parakeet.

The 64 by 64 tile has 256 threads, two barriers and 64 scalar reads
of shared memory per thread per block of 32. On Xe, try making the
four inputs of a vector one shared read, varying the pitch and then
the tile each thread owns. Also try reading one operand directly
from the device buffer and using registers for the other within a
subgroup. Each trial keeps the file's panels, the 32-input integer
sums, the order of the float chain and the separate final scale.
Check both drivers against the original product and time the whole
transcription before keeping a faster tile.

A first screen on Mesa makes a smaller workgroup worth a full run.
At 2304 × 768 by 348 frames (nano) a 64 × 64 workgroup tile took
823 GMAC/s at 16 × 16 threads and 1230 at 8 × 16, doing eight rows
by four columns per thread. At 1280 × 3840 by 250 (2B) it went from
942 to 1289. Try the same work as short loops. Test two copies of
shared storage, alternating them to remove the barrier at the end of
a block, and storing one block's data for two groups of four rows as
vectors. Check the two drivers independently. On Windows the same
control has varied by nearly a factor of two within a second.

### Cohere on an iGPU, waiting for the encoder (hypothesis)

On the i7-1185G7 the CPU waits for the GPU for 16.52 of 21.15 s on
2B, ch01, at a60f0b2. That wait is a caller polling the pool's aside
flag on a core for as long as it takes. Try parking it after a short
spin, leaving the pool's short jobs alone. On a shared power budget
this may buy GPU clocks too. Compare process CPU time and wall time,
and check Parakeet where the same mechanism overlaps CPU decoding.

### Uniform reads, convolution and attention (hypotheses)

The test with a subgroup sharing the activation gave a simpler idea.
Give every lane in a workgroup the same eight columns, varying only
the output row. The reads of activations are then uniform and need
no shuffle. On both Xes a thread doing two rows by eight columns
beat the original tile on all four shapes with a subgroup broadcast
of just the scales. Try reading those uniformly too, and arranging
the workgroups to reuse the weights before losing them from cache.
Try more columns and fewer rows, and compile the inner loop down to
constant indices where necessary. Keep the same arithmetic and test
partial tiles, bias, activation and residuals.

Vulkan timestamps after each dispatch, including the overhead of
that instrumentation, put the first 3 × 3 convolution at 13% of
nano's encoder on Mesa with the 8 × 4 tile and 9% on Windows with
the original tile at 348 frames. It reads the same nine weights for
each channel across the whole feature map. Try several neighboring
outputs per thread to reuse the weights, and separate interior from
edges so that the loop can unroll. Keep the order of valid terms at
an edge. The same profiles put attention at 21% on nano, 15–17%
on 2B and 31–33% on v3's 382 frames. Try reducing its shared reads
and barriers while preserving the reduction order and tile boundaries.

Two rows and eight frames per invocation from uniform packed int4
loads give 1390–1504 GMAC/s on the three large shapes on Mesa, but
761–850 on Windows. One row and ten frames give 1426–1453 on Windows,
1148–1167 on Mesa. Try one shader with the two loop bounds as
specialization constants and the frame tile first in the dispatch.
Check nearby tile sizes, the cost of indexing the tail, and whether
the packed loads still work when the drivers see those constants
later. Keep explicit dot4x8, fma and the same 32 inputs per scale.

Loading K at the same barrier as P brought v3's attention from
4.25 to 3.79 ms at 382 frames on Mesa. Try putting each query's two
biases in the two halves of the space the scores will occupy, once
on load instead of in the inner loops. The sum of probabilities
reads the weights in the same order as the product with V. Try
sharing those loads, making the maxima use the whole 32 entries
(masked entries are already the minimum), and reading V directly.
Check against the current shader byte for byte. Try simpler interior
and edge handling and other widths in the first convolution too.

The combined tiles now beat the CPU in warm runs on both boards.
At startup an unlisted GPU still times the CPU and a large matrix,
and loads the encoder's weights. Measure a fresh CLI process as well
as a warm model, with the same small correctness probe as the verified
table. Test a recognizer-only row on just each measured PCI ID and OS,
with the CPU if the checked tier cannot run. Check the device actually
chosen, including the diarizer, against the machine's report. Check
repeats for distance to CPU, to the previous Vulkan, and to reference
text before deciding on a default.

With the faster encoder, try batching one, two or more chunks on it
again. On the compact GPU a four-chunk wait before decoding a long
recording may be too much for 2B, which spends rather more of its
time in the encoder. Try starting decoding sooner. Also try putting
the fast cores alone on the small CPU batches between GPU chunks.

### Reusing attention tiles on Xe (hypotheses)

The register GEMM and four-frame convolution make attention a larger
part of the remaining cost. Can we remove another barrier? Between
the product of probabilities with V and the next tile's loads there
must be a barrier. Between writing probabilities and loading V the
shared arrays are disjoint. Try letting the first V barrier cover
the probabilities too. Also try staging 32 coordinates of Q and K
in each iteration on Cohere instead of 16, using spare space in V's
tile for the second half of K. This would halve the number of
barriers in the dot product. Retain the grouping of softmax by 32
keys and the order of every sum.

GEMM now takes about a millisecond per 2304 by 768 by 348
multiply. Try issuing the independent Q, K and V products under
one barrier and separating the two feed-forward products from the
activation with a single barrier too, wherever the encoder still
serializes disjoint buffers. Check the actual recorded commands
and time the whole model.

### A CPU race while the GPU is busy (hypothesis)

The hybrid race in co_cross_into times four CPU cross projections.
On the 12900HK that sometimes picks all 14 cores, sometimes six.
For the chapter with nano and the new Xe shader, a six-thread
decoder took 4.09 s between 4.53 and 4.52 s on 14, and 54 CPU
seconds over the three samples against 119. With 2B on 310 s it
was 7.48 between 7.85 and 7.82 s, 63 CPU seconds against 116.
The lower width can also reduce the GPU's wait for memory. Test
how many physical cores make the decoder fastest with one GPU
chunk in flight. Compare against both outcomes of the race. Also
try starting narrow and leaving the regular six-slot race in
place. Respect explicit thread counts and the width for CPU runs.

### 2026-12-11 — Results on the two Iris Xe drivers

i9-12900HK, 6P + 8E, PCI 8086:46a6, Ubuntu 26.04, Mesa 26.2.4,
Vulkan 1.4.354, GCC 15.2. i7-1185G7, 4 cores, PCI 8086:9a49,
Windows 11, Intel 101.7085, Vulkan 1.4.323, LLVM-MinGW clang
23.1.7. Both on AC with their existing power settings, one job at a
time. Both have tiers 2 and 3. These results are for tier 2, the
one the probe picked. The CPU on each was the default backend
(AVX-VNNI on the 12900HK, AVX512-VNNI on the 1185G7).

**The product.** A workgroup of 64 threads reads the same frames
in every lane. For each group of four inputs there's one uniform
read of four activation bytes and one contiguous read of a panel's
weights. The same weights serve eight frames on Mesa, ten on Windows,
without a round trip through shared memory. Neighboring workgroups
take the next frames first so they can reuse the weights too. The two
loop bounds are specialization constants at pipeline creation. As
well as the shader the pipeline carries the tile dimensions, so the
sanity check, timed probe and all three encoders agree on the grid.
The other devices keep the 64 × 64 product.

In a separate dispatch loop, median of seven timings after two
warmups, GMAC/s, with repeated controls. Clocks varied, particularly
on Windows. The two right columns are the same SPIR-V specialized
both ways, row count × frame count per invocation.

| Driver  | Rows × inputs × frames | a60f0b2 | 2 × 8 | 1 × 10 |
| ------- | ---------------------- | ------: | ----: | -----: |
| Mesa    | 2304 × 768 × 348       |     771 |  1351 |   1100 |
| Mesa    | 1280 × 3840 × 250      |     942 |  1390 |   1166 |
| Mesa    | 4096 × 1024 × 382      |     956 |  1502 |   1165 |
| Mesa    | 768 × 768 × 150        |     612 |  1073 |    902 |
| Windows | 2304 × 768 × 348       |     863 |   697 |   1042 |
| Windows | 1280 × 3840 × 250      |    1025 |   633 |   1244 |
| Windows | 4096 × 1024 × 382      |    1065 |   835 |   1427 |
| Windows | 768 × 768 × 150        |     714 |   730 |   1150 |

- Tried different shared pitches, transposes, vector loads, alternating
  two tiles and removing one barrier, and 16 to 256 threads per group.
  Eight rows × four frames in shared memory reached 1230 GMAC/s on
  Mesa on the first shape. Written as short loops it reached 1277
  on Mesa but only 109 on Windows. Rejected.
- Tried subgroup broadcasts and direct loads, scalar and vector
  activation reads, 1–2 rows and 4–16 frames, loading the scales
  earlier and skipping the last partial row group. Neither another
  set of loops nor a subgroup-size requirement bought a consistent
  gain over uniform loads of packed bytes through `ivec4`. There
  were 1392 comparisons per device including controls, each the
  CPU product's bytes, with bias. An exact product here concerns
  the integer sums and their scaling. A full encoder has other
  operations, including exp in attention.

**Convolution and attention.** Four adjacent times per invocation
in conv0, with the edge handling outside the interior loop, ran
4.28× and 4.37× as fast at 1599 × 128 with 256 output channels and
SiLU. At eight times it was 5.07× and 3.07×. Four also gave 2.10×
and 2.22× depthwise at 800 × 64. Kept four. The 37 × 17 case with
only 32 channels was 1.19× and 0.95×.

Both attention shaders use the space for Q again for the scores.
Each sums the probabilities as it reads them for the product with
V, still in key order. Parakeet loads P and K before the same
barrier, adds the two biases to Q once and starts the row maximum
with the two scores already in each thread. The maximum sees the
same valid scores. The sums of products retain the P terms before
K in each group of 16. Shared storage went from 15.3 to 12.2 KiB
for Parakeet and 16.3 to 14.2 KiB for Cohere.

- Cohere attention ran 1.48–1.85× as fast on Mesa, 1.44–2.18×
  on Windows, 250 and 348 frames, head widths 96 and 160.
  Parakeet at 382 frames and width 128 ran 1.69× and 1.18×.
  Its paired maximum cost up to 32% of throughput on Windows
  when tried on Cohere. Kept it on Parakeet alone.
- Direct V reads, eight-key steps, padding out the last product,
  moving the probability barrier into V's first load, changing
  the shared pitch and doubling the QK step to 32 all lost on
  at least one shape or came within noise. Q/K/V and gate/up
  already share a barrier. The convolution and attention trials
  made 784 comparisons per device against the previous shaders
  including controls, all byte-identical.
- Measured in stages on the 1185G7 with the earlier one-row,
  eight-frame product, then the convolution, then attention too,
  seconds for test.wav. Nano 0.501 → 0.472 → 0.451, 2B
  1.617 → 1.575 → 1.518, v3 0.656 → 0.615 → 0.599. These are
  individual bench results. Other vendors' convolution and
  attention speeds remain unmeasured here.

**Rejected scheduling changes.** Parking a waiting CPU thread
on Windows saved about 4 CPU seconds in a three-sample 2B bench
but slowed 2.06–2.07 s to 2.13–2.16 s. A GPU batch of two instead
of one lost on the minute on both boards before tuning. With
the Xe shader it won on 118 s on Windows (nano 0.91 → 0.86 s,
2B 3.00 → 2.89 s) but cost CPU time on ch01 and ran 4.33 s
between 4.29 and 4.28 on nano. Four GPU chunks lost on both
boards. Starting CPU decoding at one, two or three chunks instead
of four also helped some 118 s cases and hurt the chapter. At
two, nano took 5.11 s between 4.52 and 4.52 on Mesa. Kept the
batch sizes. In an early decoder experiment the test setting
was ignored by the environment parser. The rerun above checked
the actual sizes.

**Whole recognizers.** Warm seconds on test.wav, tier 2 with
`--gpu`. Six independent triples of a60f0b2, candidate, a60f0b2
for each model on each machine. Each number in a triple is a
`pktito-c bench` result, the best of five for Parakeet (VAD
excluded) or three for Cohere (VAD included). The table gives
the medians of the twelve controls and the six trials. Speedup
is the median of the six ratios of the mean of adjacent controls
to the intervening trial. The interval resamples those triples
6,000 times, percentiles 2.5 and 97.5. All 54 trials beat both
neighbors with the same token count.

| CPU     | Model          | a60f0b2 |    New | Speedup | Paired interval | Audio s/s |
| ------- | -------------- | ------: | -----: | ------: | --------------: | --------: |
| 12900HK | Cohere nano    |  0.6400 | 0.4950 |  1.287× |     1.268–1.316 |     121.2 |
| 12900HK | Cohere 2B      |  2.2840 | 1.5925 |  1.435× |     1.433–1.440 |      37.7 |
| 12900HK | Parakeet v2    |  0.8035 | 0.5170 |  1.553× |     1.552–1.559 |     116.1 |
| 12900HK | Parakeet v3    |  0.8060 | 0.5160 |  1.561× |     1.551–1.567 |     116.3 |
| 12900HK | Parakeet Ultra |  0.8060 | 0.5185 |  1.554× |     1.553–1.556 |     115.7 |
| 1185G7  | Cohere nano    |  0.5730 | 0.4485 |  1.279× |     1.266–1.302 |     133.9 |
| 1185G7  | Cohere 2B      |  2.0680 | 1.4500 |  1.427× |     1.418–1.437 |      41.4 |
| 1185G7  | Parakeet v2    |  0.7915 | 0.5850 |  1.352× |     1.350–1.356 |     102.5 |
| 1185G7  | Parakeet v3    |  0.7910 | 0.5795 |  1.364× |     1.359–1.369 |     103.5 |

At about 1,515 GMAC/s in a large product, the dense projections
alone would need roughly 0.175, 0.971 and 0.311 s for nano, 2B
and Parakeet (about 25 widths squared per layer, 748 frames).
The measured rates for the whole transcription are about 35%,
61% and 60% of that on the 12900HK and 39%, 67% and 54% on
the 1185G7. The rest includes convolution, attention, tails and
the CPU decoder, which has most of two chunks to decode after
the last long chunk finishes encoding on this recording.
The largest device memory samples for 2B were 2,075 MiB on Linux
(DRM resident) and 2,041 MiB on Windows (GPU process memory).
On unified memory these can overlap process RSS.

**A fresh command.** Wall seconds from launching
`pktito-c --gpu -v --json -m MODEL WAV` to its exit, so these
include the loader, probe, upload, VAD, retry if needed, and
writing the JSON. File and driver caches warm. One old run and
the median of three new processes on each input. ch01 is a
different 640.5 s recording, Alice's Adventures in Wonderland.
The four outputs for each file, model and driver are identical
after removing the engine and run metadata, including the
token IDs, word times and captions.

| CPU     | Model          | test.wav old |  New | ch01 old |   New |
| ------- | -------------- | -----------: | ---: | -------: | ----: |
| 12900HK | Cohere nano    |         1.00 | 0.81 |     6.75 |  4.81 |
| 12900HK | Cohere 2B      |         3.05 | 2.30 |    24.52 | 16.24 |
| 12900HK | Parakeet v2    |         1.24 | 0.87 |    10.11 |  6.34 |
| 12900HK | Parakeet v3    |         1.27 | 0.88 |    10.10 |  6.38 |
| 12900HK | Parakeet Ultra |         1.23 | 0.87 |    10.14 |  6.37 |
| 1185G7  | Cohere nano    |         1.13 | 0.97 |     6.17 |  4.52 |
| 1185G7  | Cohere 2B      |         3.20 | 2.64 |    22.31 | 16.34 |
| 1185G7  | Parakeet v2    |         1.39 | 1.14 |    10.14 |  7.63 |
| 1185G7  | Parakeet v3    |         1.39 | 1.14 |    10.19 |  7.64 |

Tried putting these devices on the verified ASR list, including
the short correctness probe in place of the timed one. On a
12 s clip warm nano, 2B and v3 all won on both machines. With
startup included, all six lost. On Linux those commands took
0.33, 0.98 and 0.32 s against about 0.27, 0.75 and 0.23 s
on CPU. On Windows they took 0.58, 1.36 and 0.55 s against
0.45, 1.26 and 0.45 s. Leave ASR on the CPU by default. The
warm and long-recording gains are available with `--gpu`.

**Accuracy.** Compared with a60f0b2 on the same device and with
the exact CPU. Whole recordings, `--no-retry`, the reference
texts and normalization of `tests/wercheck.py`. v2 uses the
200 LibriSpeech utterances, v3 uses the 360 FLEURS utterances
(de, es, fr, it, pl, ru), `--max-chunk 3600`. Cohere uses the
200 English utterances and five supported FLEURS languages
(de, es, fr, it, pl) with the language given, `--max-chunk 35`.
Left out the one Italian recording of 39.96 s to keep each
within one chunk. The two CPUs gave identical texts for all
1,558 model and recording pairs.

Against CPU, the last two columns count recordings whose text
differs before and after WER normalization. Edits count word
insertions, deletions or substitutions from normalized CPU to
normalized GPU. WER itself compares each to the corpus reference.

| Model | Driver  | Ref words | CPU errors | GPU errors | CPU WER | GPU WER | Edits | Raw | Normalized |
| ----- | ------- | --------: | ---------: | ---------: | ------: | ------: | ----: | --: | ---------: |
| nano  | Mesa    |    10,752 |        302 |        305 |  2.809% |  2.837% |     3 |   8 |          3 |
| nano  | Windows |    10,752 |        302 |        306 |  2.809% |  2.846% |     7 |   8 |          5 |
| 2B    | Mesa    |    10,752 |        219 |        219 |  2.037% |  2.037% |     0 |   2 |          0 |
| 2B    | Windows |    10,752 |        219 |        217 |  2.037% |  2.018% |     4 |   6 |          3 |
| v2    | Mesa    |     4,226 |         64 |         63 |  1.514% |  1.491% |     1 |   3 |          1 |
| v2    | Windows |     4,226 |         64 |         63 |  1.514% |  1.491% |     1 |   2 |          1 |
| v3    | Mesa    |     7,649 |        338 |        339 |  4.419% |  4.432% |    17 |  19 |         13 |
| v3    | Windows |     7,649 |        338 |        340 |  4.419% |  4.445% |    16 |  16 |         11 |

Some differences disappear with punctuation and case. v2's
one remaining change on both devices is honorable → honourable.
Other differences can change meaning, e.g. de → a in Spanish
on nano, XIV → XV in German on v3 with Mesa, curry → curie in
French on v3 with Windows. These differences were already there
with a60f0b2. Use `--cpu` for the reference output.

**Word times.** For each recording, align the words with
identical spelling and punctuation in the two JSON documents
(Python SequenceMatcher with autojunk off). Count a word once,
using the larger of its two endpoint shifts. Compared to the
same CPU documents for both drivers, the counts are as follows.

| Model | Driver  | Words paired |  Exact | Within 10 ms | Over 90 ms | Max ms |
| ----- | ------- | -----------: | -----: | -----------: | ---------: | -----: |
| nano  | Mesa    |       10,671 | 10,389 |       10,653 |          0 |     80 |
| nano  | Windows |       10,670 | 10,385 |       10,645 |          1 |    130 |
| 2B    | Mesa    |       10,677 | 10,315 |       10,653 |          1 |    120 |
| 2B    | Windows |       10,671 | 10,326 |       10,639 |          1 |    130 |
| v2    | Mesa    |        4,217 |  4,186 |        4,186 |          3 |    160 |
| v2    | Windows |        4,218 |  4,182 |        4,182 |          4 |    240 |
| v3    | Mesa    |        7,553 |  7,423 |        7,423 |         10 |    240 |
| v3    | Windows |        7,553 |  7,415 |        7,415 |         14 |  2,080 |

The largest shift is the end of the last word, “assenti.”,
in FLEURS it/5939275420399563651.wav. It starts at 15.52 s
everywhere and ends at 16.72 s on the CPU and Mesa, 18.80 s
on Windows Vulkan with both versions.

**Against the previous GPU on each machine**, zero of 3,116
model and recording pairs changed. Compared the whole per-file
JSON except the run and engine metadata, including 67,084 token
IDs on Linux and 67,071 on Windows, captions and word times.
All 127 vkcheck cases passed on both, including the partial
product tiles, short and padded attention rows and convolution
edges. The forced GPU native suites passed with the installed
models. The optional speaker embedding model was absent on
both, and the diarization model on Windows. Linux also passed
the GPU diarizer check.

A separate run of `tests/wercheck.py --gpu --against` on the
12900HK also found zero transcripts changed against the previous
GPU, 200/200 identical for v2 and 360/360 for v3.

### What a Cohere GPU check is measuring (hypothesis, 2026-12-11)

On the 1185G7, the same test.wav through nano at tier 2
changed three word times by 10 ms when PKTITO_GPU_CHECK was
on. Four changed by up to 20 ms on 2B. All those times were
then exactly the CPU's. In co_encode the check runs the CPU
encoder second, replacing both the intermediate layers that
give the words their times. It restores only the final layer
from the GPU. And co_run_chunks_batch, used for the check on
several chunks, can still assign some of them to CPU-only
helper lanes. This could give a misleadingly close agreement.
Count comparisons at 12 workers where three lanes can run.
Force a single GPU chunk per encode in both cases and check
every field of the document with and without the diagnostic.

### Cohere's CPU workers beside Iris Xe (kept on the 12900HK)

With the Xe shader at 4bd2854, run the cross projections and
decoder on the six fast workers for a batch of one GPU chunk.
Previously, the race on the cross projections could pick
fourteen. Even with the GPU busy this did little for the
projections and made the rest of the decode slower. Leaving
the decoder to race once enough chunks arrived gave 2.324 s
for nano on 310 s against 2.334 and 2.355, compared to 2.137
with six throughout. The CPU pool keeps its own settings for
subsequent runs. An explicit thread count, a different tier or
a larger GPU batch keeps its old behavior.

Six controls before and six after the six trials, interleaved,
on prefixes of chapter one. Each wall time is the median of
the best times from `pktito-c bench`. Process CPU seconds
cover the **whole** invocation including the three samples.
They do not measure power or energy.

| Model | Audio s | 4bd2854 |    Six | CPU s before | CPU s after | Beat both |
| ----- | ------: | ------: | -----: | -----------: | ----------: | --------: |
| nano  |     310 |  2.3415 | 2.1405 |       58.325 |      27.505 |       6/6 |
| 2B    |     118 |  3.0675 | 3.0070 |       44.515 |      25.465 |       4/6 |

Nano went from 2.335–2.351 to 2.132–2.142 s. With 2B the
old race sometimes found six anyway. In the first pair of
controls both found six. Then 2B took 3.014 s between 3.000
and 2.992 and used 25.45 CPU seconds against 25.39 and 25.23.
Expect less from this change when the GPU sets the pace.

On the 1185G7, reducing four workers to three or two lost all
eight comparisons. At 118 s nano took 0.904, 1.004 and 1.101 s
and 2B 3.013, 3.083 and 3.292. The four-worker figures are the
medians of three controls, the others one observation each.
Kept four.

On each machine, 42 pairs of Cohere JSON documents against
a60f0b2 matched on the same device, including the word times
(leave out engine and run metadata). The 28 pairs at the defaults
cover both models on CPU and GPU through a whole chapter. The
other 14 vary the number of workers, lanes or chunks per batch.
Also alternated CPU and GPU on one nano handle, stopping at
the first callback, failing a read, and repeating the successful
calls. Same IDs and times on the same device, in order. The
pool had its original width on return. Tried the default and
an explicit count on both machines.

### Starting a forced encoder (hypothesis, 2026-12-11)

With the new Xe product a short warm run can win where a
fresh command loses. The list alone answers the automatic
choice for ASR. For a forced run the probe still times the
CPU and GPU, since another caller might ask the same process
to choose a diarizer. When that comparison declines the last
device, pk_vk_acquire can find it has to reopen the same one
straight away. On an otherwise identical forced run, how
much of startup can keeping that device open recover? Time
each part before changing the order or lifetime of anything.
Leave the correctness check, the measured ratio and both
models' selection rules in place.

### Parakeet Ultra on the 12900HK, and the longest shifts

The same comparison on all 560 recordings with Ultra. WER
3.048% on CPU (362 errors in 11,875 words), 3.057% on Xe
(363). Twelve texts changed, seven after normalization,
including any one → anyone and invirtió → invitió. There
were eight edits in 11,847 normalized CPU words. Of 11,797
paired words, 11,616 had identical times. Nineteen moved
more than 90 ms. On the same GPU all 560 documents matched
a60f0b2 including 26,907 token IDs. With these, the total is
3,676 comparisons and 161,062 IDs.

Three paired words across the nine sets moved by more than a
second. Each was the last word. Every token ID in these files
and the start of each last word agreed between CPU and GPU.
The following are seconds on the recording. The last column
is the largest speech probability in `pktito-c probs` over
the 32 ms frames starting between the two ends.

| Model       | FLEURS                  | Word        | Start | CPU end | GPU end |  Peak |
| ----------- | ----------------------- | ----------- | ----: | ------: | ------: | ----: |
| Ultra, Mesa | fr/18089194814440918695 | Roxhampton. |  9.36 |   12.96 |   10.72 | 0.013 |
| v3, Windows | it/5939275420399563651  | assenti.    | 15.52 |   16.72 |   18.80 | 0.028 |
| Ultra, Mesa | es/2091282180166302823  | abarca.     |  9.76 |   10.96 |   12.16 | 0.014 |

These look like differences in how much trailing silence the
word gets. They can still affect captions. The recordings
with different normalized text merit a separate look. Of 44
across the nine comparisons, 14 had fewer word errors on the
GPU, 18 had more, and 12 tied. These are counts over models and
devices, often the same recording more than once.

### Tier 3 on Iris Xe

One forced tier 3 between two forced tier 2 runs of test.wav
at 4bd2854. Median of the two controls and the single trial,
seconds from `bench`. The timed runs leave PKTITO_GPU_CHECK
off. There is no reason here to prefer the fp16 fallback.

| Machine | nano T2 |    T3 |  2B T2 |    T3 |  v3 T2 |    T3 |
| ------- | ------: | ----: | -----: | ----: | -----: | ----: |
| 12900HK |  0.4860 | 1.120 | 1.5900 | 5.157 | 0.5095 | 1.648 |
| 1185G7  |  0.4505 | 0.994 | 1.4545 | 4.592 | 0.5785 | 1.533 |

In a separate JSON run v2's “is,” became “is:” on Mesa
and “How” became “how” on Windows. The v3 token IDs agreed
across tiers on each machine.

### Cohere GPU checks (fixed)

With 12 workers and PKTITO_GPU_BATCH=1 on test.wav, a60f0b2
and b2d6216 both compared just one chunk of the three. IDs
were unchanged on this file. Four word times changed on nano
and six on 2B on the 12900HK, three and four respectively on
the 1185G7. Largest endpoint shifts 10 ms on nano and 20 ms
on 2B.

For PKTITO_GPU_CHECK, keep the work on the main lane so
every chunk sees the GPU. Keep the two intermediate layers
from the GPU through the CPU comparison, as well as the final
output. Ordinary GPU transcription still overlaps CPU work
and encoding. The check now agrees with it on both machines
on all twelve JSON documents, leaving out run and engine
metadata. Two models, test.wav with 12 workers and with the
default, then the first 118 s of the chapter at the default.
All 3 + 3 + 5 comparisons ran for each model on each machine.
Lowest cosine on nano and 2B respectively, 0.9998773 and
0.9964313 on Mesa, 0.9977614 and 0.9965600 on Windows.
Both native suites now check the three-chunk nano case
including literal JSON bytes without verbose timing.

### Opening a forced encoder (kept the current lifetime)

Elapsed ms within six fresh commands per model in rotation.
The first 12 s of Alice, `--gpu --json -v`, warm filesystem
and driver caches. Measured around each call, separately from
the speed comparisons. Loader includes enumeration, CPU and GPU
are the probe's two speed tests, pipes the encoder pipelines,
and upload includes the buffers and weight copies. Median of
each part. There is other work too, including model load,
transcription, output and teardown.

| Host    | Model | Loader | Device |   CPU |   GPU | Reopen | Pipes | Upload |
| ------- | ----- | -----: | -----: | ----: | ----: | -----: | ----: | -----: |
| 12900HK | nano  |  15.05 |   1.89 | 23.77 | 54.69 |   5.47 |  1.87 |  80.55 |
| 12900HK | 2B    |  16.65 |   2.26 | 25.05 | 54.55 |   5.08 |  1.66 | 378.43 |
| 12900HK | v3    |  15.98 |   1.95 | 24.18 | 54.43 |   5.95 |  1.59 | 127.60 |
| 1185G7  | nano  |  55.55 |   8.42 | 15.01 | 49.01 |  14.80 |  0.84 |  65.75 |
| 1185G7  | 2B    |  53.30 |   8.44 | 15.26 | 49.28 |  14.28 |  0.77 | 330.61 |
| 1185G7  | v3    |  54.26 |   8.45 | 15.13 | 49.00 |  12.60 |  0.73 | 105.95 |

Reopen includes closing the same device and counts zero in
the runs that kept it. Thirteen of the eighteen on each host
closed and reopened it. Even getting all of that time back
would have saved at most 9 ms on the 12900HK and 17 ms on
the 1185G7. The larger cost here is copying in the weights.
A second transcription using the same loaded model can reuse
them. Left the probe and its choice of device alone.

### Additional chunk and output checks

Repeated the full 3,676-pair comparison with the scheduling
and diagnostic changes together. The same-device documents
still matched throughout. Separately, used the four longest
Italian FLEURS recordings, including the 39.96 s one omitted
from the single-chunk comparison. With a 12 s limit that gave
four, three, three and two chunks in one process. On each
machine, both Cohere sizes agreed with a60f0b2 on CPU and on
Vulkan respectively. Across devices the token IDs also agreed.
Word times differed by up to 10 ms except one 130 ms shift on
2B on Windows. Seven errors in 128 words for nano, four for 2B.

## 2026-12-12 — ask for the physical devices once

On the Windows RTX Spark N1X, the Parakeet v2 GPU encoder ran
through a minute of audio in a fraction of a second. A whole
command took over three seconds. Timed the first open in six
fresh processes per model, with the files and driver caches warm.
The cost was in both calls to `vkEnumeratePhysicalDevices`. The
first asked for a count, the second for the handles. Median ms
on Vulkan 1.4.351 with LLVM-MinGW clang 23.1.4. Pipes sums the
calls that create compute pipelines.

| Model |  Count | Handles | Pipes | Upload |
| ----- | -----: | ------: | ----: | -----: |
| v2    | 1156.6 |  1106.0 |   7.4 |  204.1 |
| nano  | 1116.9 |  1137.8 |   2.9 |  110.5 |
| 2B    | 1140.8 |  1123.7 |   2.7 |  643.9 |

The array already holds 16 handles. [Vulkan](https://docs.vulkan.org/refpages/latest/refpages/source/vkEnumeratePhysicalDevices.html)
lets the caller give its capacity and returns the count written,
even on `VK_INCOMPLETE`. Ask once. Check the return of the call
that writes the handles. Keep the same first 16, software filter,
speed probe, tiers and device choice. A mock of the list and
filter passed 600 cases under ASan and UBSan, from zero to 99
devices, all hardware, all software or a mix, success (including
a truncated list) or an error.

Without the timers, `pktito-c --gpu --json -v` on `tests/data/test.wav`.
Only the enumeration changed from `305788e`. Six fresh triples
per model and host, alternating which binary ran in the middle.
Average the two outside process times, report the median of
the six old/new ratios. A win beats both controls. The ms
columns are separate medians of whole commands.

| Host    | Model | Two calls ms | One call ms | Speedup | Wins |
| ------- | ----- | -----------: | ----------: | ------: | ---: |
| N1X     | v2    |       3568.6 |      2433.4 |  1.473× |    6 |
| N1X     | nano  |       4011.5 |      3135.2 |  1.334× |    5 |
| N1X     | 2B    |       4819.1 |      3715.8 |  1.258× |    6 |
| 12900HK | v2    |        862.3 |       859.5 |  1.000× |    0 |
| 12900HK | v3    |        875.4 |       875.7 |  0.995× |    2 |
| 12900HK | ultra |        859.6 |       854.9 |  0.991× |    2 |
| 12900HK | nano  |        805.3 |       804.6 |  1.004× |    3 |
| 12900HK | 2B    |       2280.9 |      2274.7 |  0.999× |    2 |
| 1185G7  | v2    |       1136.8 |      1136.5 |  0.996× |    1 |
| 1185G7  | v3    |       1172.0 |      1172.0 |  1.000× |    1 |
| 1185G7  | nano  |        953.0 |       957.0 |  0.996× |    3 |
| 1185G7  | 2B    |       2663.8 |      2691.2 |  0.996× |    1 |

The same GPU, tier and CLI document (excluding run and engine
metadata) throughout each comparison. Also checked the CPU
commands on both Intel hosts. Little change on Iris Xe. On
the N1X the second saved is per process. The first open
remains expensive and repeated transcriptions on the same
loaded engine do not pay it again.

## 2026-12-12 — a lost device, the storage bit, and the device's features

### The stall on the N1X: Windows resets the GPU, and a destroy never returns

AliceBench on 1.0.0-rc.1 (`deaf857`): Cohere 2B on the RTX Spark N1X's
GPU (Windows 11 on Arm, driver 32.0.16.1742, Vulkan 1.4.351, tier 1)
stopped mid-chapter and never finished, the process at 11% CPU and the GPU
idle, for 8,331 s until stopped by hand. Passes over the twelve chapters
(10,731 s of audio, 48 to 70 s a pass) were then run until it happened
again, with lldb writing the main thread's stack words when a pass went
past 150 s:

| build                                      | passes | resets by Windows | stalls |
| ------------------------------------------ | -----: | ----------------: | -----: |
| rc.1 as it is                              |     78 |                 3 |      3 |
| rc.1 with the storage bit corrected, below |     21 |                 1 |      1 |
| this change                                |     22 |                 1 |      0 |

Both captured stacks are the same. The main thread is in
`pk_vk_cohere_free`, returning to vk_cohere.c:981: the call above it is
`vkDestroyCommandPool`. It was called from `pk_cohere_drop_gpu`, from
`co_run_chunks_gpu` at cohere.c:1445: a batch had failed and the encoder
was being freed so the CPU could finish. Inside nvogla64.dll the thread
spins (SwitchToThread, NtDelayExecution) and a driver thread polls a
timer. The pool's workers are all parked.

Windows's logs hold the reason the batch failed. At each stall, within the
minute: `nvlddmkm` event 153 in System, and in Application a
LiveKernelEvent 141, bucket `LKD_0x141_Tdr:6_IMAGE_nvlddmkm.sys_Blackwell`.
Windows found the GPU not answering and reset it, and the Vulkan device was
lost. Five resets on 2026-12-12 (18:19:57, 20:57:44, 22:34:19, 22:37:19
and 22:43:39), one for each stall and one in a pass of this change. All
five fell 40 to 50 s into a pass, in chapters 9 to 12.

What resets the GPU is not known, and is not this program's use of Vulkan
as far as the validation layer sees (below): the pass that was reset with
this change ran a build the layer reports nothing for. Nothing else was
using the GPU (`\GPU Engine` counters: this process alone), the machine
had 51 of 64 GB free, and TdrDelay is Windows's default. The storage bit is
not the cause: the build with only that corrected stalled the same way one
pass after the unmodified one.

**Kept: a device one submission failed on is not touched again**
(`c->lost`, vk_device.c). No later submission, no destroy of anything it
holds, no model opened on it for the rest of the process; the encoder's
caller falls back to the CPU as it did for any failed encode. Every
submission now goes through one function, `pk_vk_submit_locked`, which
also bounds the wait at 120 s (longer for a GPU measured slower than the
CPU), so a submission that never finishes cannot hold a transcript either.
`PKTITO_GPU_STALL=n` gives up on the nth wait at once; tests/check-c.sh
runs fifteen values of n over test.wav, unasked and under `--gpu`.

On the N1X, the pass of this change that Windows reset ended by itself:
82.07 s against the GPU's 48 to 52, exit 0, 27,120 words. On the GB10,
with the wait given up on mid-chapter (chapter 10, 1,368 s, 2B):

| wait given up on | unasked               | `--gpu`                                       |
| ---------------: | --------------------- | --------------------------------------------- |
|              2nd | exit 0, 23.0 s, whole | exit 1, 22.1 s, whole, "the CPU ran the rest" |
|              6th | exit 0, 19.7 s, whole | exit 1, 18.9 s, whole, "the CPU ran the rest" |
|             12th | exit 0, 10.7 s, whole | exit 1, 9.8 s, whole, "the CPU ran the rest"  |
|             none | exit 0, 5.3 s         | exit 0, 4.4 s                                 |

Whole is 2,072 words, the CPU's count. A lost device's memory stays until
the process ends, and a process that lost its GPU stays on the CPU: a new
device after a reset is not attempted.

### The submission's size

**Kept: `PK_VK_PART_S` 0.1, from 0.4.** With `PKTITO_GPU_PROFILE=1` now
printing a batch's longest submission, 2B's batches of four on the N1X run
0.38 s at the median, and now and then one wait is 0.5 to 0.9 s longer
than the work. Six passes over the book at each size, in turn, the same
transcript every pass (`75f89e946f14`) and no reset in the eighteen:

| `PK_VK_PART_S` | pass, s (six)                            | median | submissions a pass | a batch's longest: median | the five longest, ms        |
| -------------: | ---------------------------------------- | -----: | -----------------: | ------------------------: | --------------------------- |
|            0.4 | 51.89, 47.65, 51.43, 54.86, 47.94, 63.26 |  51.66 |                145 |                    377 ms | 994, 1014, 2190, 2993, 3106 |
|            0.1 | 49.48, 48.24, 52.75, 51.76, 49.00, 56.07 |  50.62 |                434 |                    113 ms | 836, 846, 920, 942, 961     |
|           0.05 | 48.53, 48.33, 56.23, 49.48, 50.63, 56.98 |  50.05 |                865 |                     58 ms | 647, 649, 658, 697, 738     |

Three submissions of 869 at 0.4 ran past Windows's 2 s, and none of 2,606
at 0.1 reached 1 s. None of the three was reset, so this is not shown to
be what resets the GPU; it is the one thing measured here that crosses the
delay Windows documents, and the smaller size takes it away for no time
on this machine. The 0.5 to 0.9 s waits are there at every size; they are
most of why this machine's GPU rounds vary more than any other's, and what
they are is open.

The same two sizes elsewhere, three rounds each in turn, the same
transcript at both:

| machine, input                      | model | 0.4, s              | 0.1, s              | submissions | longest, ms |
| ----------------------------------- | ----- | ------------------- | ------------------- | ----------- | ----------- |
| GB10, the book                      | nano  | 13.96, 14.11, 14.23 | 14.00, 14.18, 14.21 | 113, 116    | 90, 89      |
|                                     | 2B    | 38.13, 38.20, 38.23 | 38.32, 38.17, 38.29 | 115, 391    | 356, 121    |
|                                     | Ultra | 16.70, 16.64, 16.59 | 16.78, 16.64, 16.80 | 108, 201    | 136, 115    |
|                                     | v2    | 16.75, 16.71, 16.74 | 16.75, 16.77, 16.80 | 121, 216    | 135, 117    |
| 12900HK Iris Xe, `--gpu`, chapter 1 | nano  | 4.24, 4.21, 4.18    | 4.24, 4.22, 4.22    | 25, 48      | 204, 162    |
|                                     | 2B    | 14.96, 14.97, 14.95 | 15.00, 15.01, 15.06 | 47, 164     | 545, 158    |
|                                     | Ultra | 6.09, 6.09, 6.09    | 6.13, 6.14, 6.14    | 26, 72      | 260, 131    |

At most 0.8% slower (Ultra on the Iris Xe, where the GPU is not the
default), and inside the rounds' spread on the GB10 but for Ultra's 0.6%.

### The storage bit

`VK_LAYER_KHRONOS_validation` 1.4.328 on the GB10, rc.1, every message:
`VUID-VkWriteDescriptorSet-descriptorType-00331`, a buffer created with
TRANSFER_SRC | TRANSFER_DST | VERTEX_BUFFER bound as a storage buffer.
gpu/vk_min.h had `VK_BUFFER_USAGE_STORAGE_BUFFER_BIT = 0x80`, which is the
vertex buffer's bit; storage is 0x20. Every buffer a shader reads or writes
was created without the usage it was bound with. No driver here objected
or computed anything else for it: the transcripts below are the same bytes
with it corrected.

vk_min.h was then compared with Khronos's `vulkan_core.h` (header 371) by
compiling both: 89 constants, the one above wrong; 48 structs and 236
fields at Khronos's offsets on 64-bit targets, with
`VkPhysicalDeviceProperties` aligned to 4 for Khronos's 8 (now 8); 60
function-pointer types the same. On a 32-bit target 14 to 25 of the
layouts differ, so the header now refuses to compile there and the
Makefile's `VULKAN` default is 0 for one. After this change: 90 constants,
none wrong, and no layout difference.

### The device's features

`open_physical_device` handed back to `vkCreateDevice` the feature structs
the driver had filled, which enabled everything the device has. It now
enables what the shaders' SPIR-V declares and no more: 16-bit storage and
float16, the 4x8 integer dot product, the subgroup size control and
cooperative matrices of tier 1, and the Vulkan memory model, which
`gemm_w8a16_t1` alone is compiled to (the layer named it when the first
narrowing left it out: `VUID-VkShaderModuleCreateInfo-pCode-08740`). The
1.3 structs are chained only where the instance was created at 1.3: the
loader's fallback to 1.2 used to leave them in the chain on a 1.3 device.

### Checks

GB10 (Vulkan 1.4.312, tier 1), this change: `make check-c` passes, with
the new line "a GPU lost at any wait leaves the run whole (--gpu: 1 before
the model, 3 the CPU ran the rest, 11 past the last wait)". The validation
layer with thread safety, synchronization and no message limit reports
nothing for tests/vkcheck, v2 (default and tiers 1, 2 and 3 forced), v3,
Ultra, nano (default and tiers 1, 2 and 3), 2B, the diarizer, and a run
with a wait given up on.

AliceBench's book on the GB10's GPU, rc.1 against this change before the
submission's size changed (the table above has it after), seconds:

| model | rc.1 (three)        | this change (three) | transcript           |
| ----- | ------------------- | ------------------- | -------------------- |
| nano  | 14.38, 14.22, 14.19 | 14.25, 14.25, 14.34 | `d1f00a9720b2`, both |
| 2B    | 38.63, 38.22, 38.27 | 38.20, 38.27, 38.17 | `f7818b96eea0`, both |
| Ultra | 16.77, 16.65, 16.63 | 16.74, 16.73, 16.69 | `ebdc3aee4b4e`, both |

The 12900HK's Iris Xe (Vulkan 1.4.354): `make check-c FORCED_GPU=1`
passes ("--gpu: 1 before the model, 4 the CPU ran the rest, 10 past the
last wait"). The RTX Spark N1X (Windows 11 on Arm, llvm-mingw clang):
tests\check-c.ps1 passes with the same check ("9 before the model, 0 the
CPU ran the rest, 6 past the last wait": the timing of a GPU that is not
listed takes the first waits there, and v2's test.wav has few after it;
the pass Windows reset is this machine's run of that path).

### Iris Xe stays on the CPU

Unlisted, an Iris Xe was timed against the CPU at every start, and the
timing moves across the 1.50x bar, so one laptop's diarizer ran on either
device from run to run (AliceBench chapter 1, 640 s, rc.1, `speakers`):

| machine                   | probes, GPU over CPU    | at or over 1.50x | default runs on the GPU | CPU, s           | `--gpu`, s       |
| ------------------------- | ----------------------- | ---------------: | ----------------------: | ---------------- | ---------------- |
| 12900HK, Linux (ADL GT2)  | 0.67 to 1.5x, 20 probes |          2 of 20 |                  2 of 6 | 3.98, 3.99, 3.99 | 3.69, 3.68, 3.68 |
| 1185G7, Windows (TGL GT2) | 1.31 to 2.4x, 12 probes |         10 of 12 |                  6 of 6 | 4.42, 4.48, 4.53 | 4.22, 4.22, 4.22 |

The GPU's output is the same from run to run and is not the CPU's. For
1.06 to 1.08x that is not worth a default that changes between runs or
leaves `ref`'s bits, so `k_unified_devs` lists "Xe Graphics" with no model:
the CPU, by the list, with no timing run. `--gpu` takes it as before, on
tier 2. The reason line reads "measured no faster than the CPU".

### A new device after a loss

Above, a process that lost its GPU stayed on the CPU. That is right for one
run of pktito-c and wrong for a program that stays up: the app makes a
transcriber for each recording and would have run every later one on the
CPU, 2 to 4 times slower on the machines the GPU is the default on, until
it was restarted.

**Kept: the next model to open gets a new device** (`reopen_locked`,
vk_device.c). The lost context is left as it is, since its encoders still
point at it, and a new context is opened on the same instance and physical
device with the tier the probe chose; a model's weights are uploaded again,
its cache being its context's. Three times in a process, and never after a
loss inside the probe's own timing.

tests/lostcheck loses the device with `PKTITO_GPU_STALL` as a transcriber
encodes test.wav, then makes another, and again. The chunk whose device was
lost is the CPU's transcript, whole; the next transcriber's is the GPU's
from before any loss; after the fourth loss the next is told "it stopped
answering 4 times in this run" and gives the CPU's:

| machine                          | v2             | nano           | Ultra          | 2B                           |
| -------------------------------- | -------------- | -------------- | -------------- | ---------------------------- |
| GB10 (Vulkan 1.4.312)            | lost 4, open 3 | lost 4, open 3 | lost 4, open 3 | lost 3, open 3, then no room |
| RTX Spark N1X (Windows, 1.4.351) | lost 4, open 3 | lost 4, open 3 | lost 4, open 3 | lost 4, open 3               |
| 12900HK Iris Xe (1.4.354)        | lost 4, open 3 | lost 4, open 3 | lost 4, open 3 | lost 4, open 3               |

The validation layer reports nothing for it on the GB10 (v2 and nano).
The 2B's row there is what a lost device costs when the device is not in
fact gone: `PKTITO_GPU_STALL` only gives up on a wait, so each of the
three abandoned devices still held the 2B's weights, and on a machine with
17 of 121 GB free the fourth open was refused for memory ("insufficient GPU
memory") and ran on the CPU, which lostcheck takes for an end as good as
the count's.

`make check-c` passes on the GB10 with lostcheck in it for v2 and nano,
and `make check-c FORCED_GPU=1` on the 12900HK.

### The submission's size on an RTX 5090

The 9950X's RTX 5090 (Windows, NVIDIA 616.92), nano over the book at the
default, rc.1, this change, and this change with `PK_VK_PART_S` back at
0.4, in turn, five rounds, times real time:

| build         | rounds                            |  mean | submissions a run | transcript     |
| ------------- | --------------------------------- | ----: | ----------------: | -------------- |
| rc.1          | 891.6, 882.0, 894.0, 879.6, 887.9 | 887.0 |        111 to 112 | `2a88b469837a` |
| this change   | 886.9, 879.7, 888.9, 885.3, 891.2 | 886.4 |        114 to 116 | `2a88b469837a` |
| the same, 0.4 | 882.7, 884.9, 887.1, 888.6, 882.1 | 885.1 |        111 to 112 | `2a88b469837a` |

The means are within 0.2% and an exe's rounds spread 1.6%. An earlier
comparison of rc.1 and this change run hours apart read 1.9% slower for
nano; in turn it is not there. tests\check-c.ps1 passes there, and the 2B
and Ultra give rc.1's transcripts at rc.1's times (2B 23.58 s for 23.47,
Ultra 8.20 s for 8.21).

## 2026-12-13 — the 2B 150 times in one process on the N1X

The RTX Spark N1X (Windows 11, NVIDIA's Vulkan 1.4.351) at main 3958774,
one process that stays up as the app does: a test program (not in the
tree) loads Cohere 2B once, then 150 times makes a transcriber that
chooses its own device, hears AliceBench's twelve chapters through
`pk_asr_transcribe`, says where its encoder was when it opened and when it
ended, and frees it. Beside it, every 20 s, the count of Windows's
display-driver resets (`nvlddmkm` event 153) and the process's GPU
memory. 2026-12-12 23:38 to 2026-12-13 01:43:

| passes | opened on | ended on | transcript | pass, s: min, median, max | resets | dedicated GPU memory     |
| -----: | --------- | -------- | ---------- | ------------------------- | -----: | ------------------------ |
|    150 | GPU, 150  | GPU, 150 | one, 150   | 42.41, 49.02, 54.84       |      0 | 3,972 MB, 3,803 at times |

The first 75 passes average 48.7 s and the last 75 49.6, and the private
memory's first 30 samples average 5,552 MB and its last 30 5,530: nothing
grows over 150 transcribers. tests/lostcheck passed on the same build
before it for v2, nano, Ultra and the 2B, each lost 4 times and opened
again 3.

On 2026-12-12, at rc.1, with `PK_VK_PART_S` 0.4, Windows reset this GPU
five times in about 120 passes of the 2B over the book, run as separate
processes. At that rate 150 passes would see six, and none in 150 is
unlikely to be chance (about 0.2% if the rate held). Two things changed
between them: the submission's size (0.1, "The submission's size" above,
whose longest submissions no longer reach Windows's 2 s), and one process
in place of many. Which of the two, if either, stopped the resets is not
separated here; the lost-device handling above is what keeps a reset, if
one comes, from stopping the program.

## 2026-12-13 — the failure paths, through a mock

A review of 3958774 drove vk_device.c through a dispatch table of its own
(no driver; two test programs not in the tree, run on the Mac, with
AddressSanitizer and UBSan as well) and found that the paths after a
failure still used the device. 9 of its 18 cases failed:

| case                                        | at 3958774                                               | now                    |
| ------------------------------------------- | -------------------------------------------------------- | ---------------------- |
| a fence reset fails                         | submitted and waited anyway, and said it succeeded       | nothing submitted      |
| the device lost at the wait, not coherent   | memory invalidated and read after the failure            | no host read           |
| a wait times out                            | the next upload re-records and resubmits the same buffer | refused under the lock |
| a transfer takes the lock just after a loss | four calls recorded on the shared command buffer         | none                   |
| the probe's next tier after a loss          | a shader made on the lost context                        | no call                |
| no replacement to be had                    | the open refused, the probe still said active            | both say rejected      |

Its five reopen scenarios pass now, where 3958774 failed the status in
each it reached: three replacements and the fourth refused (cap), no
replacement after a loss inside the probe (probe), no read of a mapped
buffer after a timed-out wait (read), three failed device creations
counted as one loss (fail), and no reopen for an automatic open of a
device only a forced one chose (auto).

| machine                          | check                            | result                                                      |
| -------------------------------- | -------------------------------- | ----------------------------------------------------------- |
| M4 Pro                           | the mock's 18 cases, 5 scenarios | 0 failed                                                    |
|                                  | `make check-c`                   | passed                                                      |
| RTX Spark N1X (Windows, 1.4.351) | `tests\check-c.ps1`              | passed; a loss at any wait: 9 before the model, 0, 6 past   |
|                                  | lostcheck, four models           | lost 4, open 3, then the CPU                                |
| GB10 (Vulkan 1.4.312)            | `make check-c`                   | passed; 1 before the model, 3 the CPU ran the rest, 11 past |
|                                  | lostcheck, four models           | lost 4, open 3; the 2B lost 3, open 3, then no room         |
| 12900HK Iris Xe (1.4.354)        | `make check-c FORCED_GPU=1`      | passed; 1 before the model, 4 the CPU ran the rest, 10 past |
|                                  | lostcheck, four models           | lost 4, open 3, then the CPU                                |

## 2026-12-13 — the Vulkan loader from System32 alone

pktito-9950x's review of the CUDA branch found that `LoadLibraryA("vulkan-1.dll")`
searched Windows' default order. On a PC with no Vulkan driver, where System32
has no `vulkan-1.dll`, that search goes on to the current folder and PATH, so a
`vulkan-1.dll` left in a folder of downloads ran inside `pktito-cli` or the app
transcribing them, at the first automatic GPU probe. `dl_open_vulkan` now calls
`LoadLibraryExW(L"vulkan-1.dll", NULL, LOAD_LIBRARY_SEARCH_SYSTEM32)`: every GPU
driver and the Vulkan runtime install the loader there. No arithmetic changes.

## 2026-12-13 — zero-dependency CUDA Driver API backend (PTX 7.0) and CUDA-Graphed Cohere decoder

Built a low-dependency CUDA backend (`CUDA=1`, default on 64-bit Linux and Windows;
`gpu/cu_min.h`, `gpu/cu_device.c`, `gpu/cu_parakeet.c`, `gpu/cu_diar.c`,
`gpu/cu_cohere.c`, `gpu/cuda/*.cu`, `gpu/gen_ptx.py`, `gpu/kernels_ptx.h`) that
runs directly off standard `.pkf` `PK_Q8` model files behind `gpu/gpu.h`
(CUDA -> Vulkan -> CPU dispatch).

### Design & binary footprint

- **Zero build-time CUDA SDK:** `gpu/cu_min.h` declares the 64-bit CUDA Driver API
  directly; `gpu/gen_ptx.py` compiles `gpu/cuda/*.cu` via `clang -x cuda --cuda-device-only
-nocudainc -nocudalib -ffp-contract=off -emit-llvm | llc -march=nvptx64 -mattr=+ptx70`
  into two LZ4-block compressed PTX ISA 7.0 bundles (`sm_61` Pascal..Blackwell and `sm_80`
  Ampere..Blackwell INT8 Tensor Core MMA, `135,273 B` LZ4 / `464,906 B` raw) checked in as
  `gpu/kernels_ptx.h` and decompressed at runtime by a bounds-checked C11 LZ4 decoder.
- **Zero runtime NVIDIA library dependencies:** `libcuda.so.1` / `nvcuda.dll` is loaded
  lazily via `dlopen` / `LoadLibraryA`. `ldd ./pktito-c` links only `libm.so.6` and `libc.so.6`.
- **Two `PK_Q8` (`qb=32`) tiers** (corrected 2026-12-13: neither gives ref's
  transcript bits. The split-K GEMMs and the TF32 attention below are not exact;
  see "CUDA against the CPU: distance and stability", and the dp4a tier is
  gone since 8dce66f):
  - `tier1-q8-tc (mma.sync, exact)` (`sm_80+`): `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32`
    - `ldmatrix.x4` + XOR-swizzled shared memory (`128x64` and `64x32` tiles), 0 bit-diffs vs
      `backend/ref`. Peak on RTX 5090: `137.25 TMAC/s` (`274.5 TOPS`) on `5120x1280x1536` at half
      the VRAM of Vulkan Tier 1 FP16.
  - `tier2-q8 (dp4a, exact)` (`sm_61+`): `dp4a.s32.s32` `64x64` tile, 0 bit-diffs vs `backend/ref`.
- **CUDA Graphs:** used for both the 31-layer Nemotron-3 Diarization RoPE Transformer (keyed on
  frame count `T`) and the Cohere Transcribe 2 autoregressive Transformer decoder (keyed on active
  batch size `n_run = 1..16`, with fixed GPU metadata buffers for `slots`, `in_toks`, `pos`,
  `out_toks`, `slot_A`, Q8 per-head cross-KV cache matching `core/cohere_decoder.c`, fused
  Q8 output quantization in `dec_self_attn` and `dec_cross_attn_q8`, and on-GPU `dec_argmax`).

| Build configuration               | `pktito-c` (stripped) | `libpktito.so` (stripped) |               Delta |
| --------------------------------- | --------------------: | ------------------------: | ------------------: |
| `CUDA=0 VULKAN=0` (CPU only)      | 1,325,336 B (1.26 MB) |     1,216,960 B (1.16 MB) |            baseline |
| `CUDA=0 VULKAN=1` (Vulkan)        | 1,706,280 B (1.63 MB) |     1,602,392 B (1.53 MB) |             +381 KB |
| `CUDA=1 VULKAN=0` (CUDA)          | 1,579,304 B (1.51 MB) |     1,475,328 B (1.41 MB) |             +254 KB |
| `CUDA=1 VULKAN=1` (CUDA + Vulkan) | 1,956,152 B (1.87 MB) |     1,860,744 B (1.77 MB) | +250 KB over Vulkan |

### Verification & benchmarks on RTX 5090 (WSL2 Linux, Driver 615.71.08 / CUDA 13.4, 16-core AVX-512 VNNI host)

- `tests/cucheck`: **78/78 ok** on both `tier1-q8-tc` (~60,300 GMAC/s) and `tier2-q8` (~26,900 GMAC/s);
  0 bit-diffs vs `backend/ref` on MMA 128x64, MMA 64x32, dp4a, `quant_q8`, `conv3x3s2`, `conv_glu_dw`,
  `pos_emb`, `diar_ops`, `cohere_swiglu`, `dec_embed_step`, and `dec_argmax`.
- Accuracy & determinism vs `--cpu`:
  - `test.wav` (60 s): Parakeet v2, Cohere nano, and Cohere 2B transcripts bit-identical to CPU;
    10/10 auto and 3/3 `--gpu` identical JSON hashes.
  - `conv2.wav` (60 s): Nemotron-3 Diarization MAE `0.00002`, 5/92,032 flips (0.005%), 3/3 identical,
    all turn edges within 0.01 s of CPU ref.
  - `ch01.wav` (640.5 s, 23 chunks): Cohere nano **0 word diffs of 2,187** (3/3 identical JSON);
    Cohere 2B **0 word diffs of 2,184** (3/3 identical JSON).
- Lost-device recovery: `tests/lostcheck` (Parakeet v2 and Cohere nano with GPU decoder),
  `PKTITO_GPU_STALL` across `1..987` (Parakeet) and `1..377` (Cohere nano GPU decoder), and
  `tests/gpucheck` all pass.
- Cohere 2B decoder micro-benchmark (`bench_dec`, 8 layers, `A=360`): `admit` 1.74 ms/slot;
  CUDA-Graphed `decode_step` 0.773 ms (`B=1`, 1,294 tok/s) -> 1.043 ms (`B=16`, **15,340 tok/s**,
  0.065 ms/token; 1.34x faster than un-graphed 1.382 ms/step). All `cohere_dec.cu` kernels compile
  with 0 stack bytes / 0 register spills (18–40 registers).

| Model & audio                         | CPU (16-core AVX-512 VNNI) |       CUDA Encoder-Only | CUDA Full (Enc + Graphed Dec) | Speedup vs CPU |
| ------------------------------------- | -------------------------: | ----------------------: | ----------------------------: | -------------: |
| Parakeet Ultra, `ch01.wav` (640.5 s)  |          1.781 s (360x RT) | **0.228 s (2,809x RT)** |                             — |       **7.8x** |
| Parakeet v3, `ch01.wav` (640.5 s)     |          1.772 s (362x RT) | **0.236 s (2,715x RT)** |                             — |       **7.5x** |
| Parakeet v2, `test.wav` (60 s)        |          0.166 s (361x RT) | **0.038 s (1,559x RT)** |                             — |       **4.4x** |
| Parakeet v2, `ch01.wav` (640.5 s)     |          1.712 s (374x RT) | **0.220 s (2,914x RT)** |                             — |       **7.8x** |
| Nemotron-3 Diar, `conv2.wav` (60 s)   |          0.073 s (823x RT) | **0.027 s (2,189x RT)** |                             — |       **2.7x** |
| Nemotron-3 Diar, `ch01.wav` (640.5 s) |          0.864 s (741x RT) | **0.275 s (2,332x RT)** |                             — |       **3.1x** |
| Cohere Nano, `test.wav` (60 s)        |          0.209 s (288x RT) |       0.129 s (466x RT) |         **0.069 s (874x RT)** |       **3.0x** |
| Cohere Nano, `ch01.wav` (640.5 s)     |          1.789 s (358x RT) |       0.781 s (820x RT) |       **0.452 s (1,419x RT)** |       **4.0x** |
| Cohere 2B, `test.wav` (60 s)          |           0.724 s (83x RT) |       0.269 s (223x RT) |         **0.145 s (413x RT)** |       **5.0x** |
| Cohere 2B, `ch01.wav` (640.5 s)       |           6.539 s (98x RT) |       1.676 s (382x RT) |         **0.839 s (763x RT)** |       **7.8x** |

### Multi-host verification (Ampere & Blackwell, Linux x86_64/ARM64 & Windows x86_64/ARM64)

Tested the exact same PTX 7.0 bundles across five additional NVIDIA GPUs (older drivers `580.x`/`595.x`
and Windows `610.62`/`617.42`, `sm_86`/`sm_120`/`sm_121`, discrete & unified, native Linux/Windows builds
plus copying prebuilt x86_64 binaries to compiler-free Linux and Windows hosts). Every host passed
`tests/cucheck` 78/78 (0 bit-diffs on the kernels it held to bits; the split-K ones to a tolerance) on both Tier 1 (`mma.sync`) and Tier 2 (`dp4a`), `tests/gpucheck`,
`tests/lostcheck` (Parakeet & Cohere Nano), and matched `--cpu` on `ch01.wav` (640.5 s) with
**0 word diffs** on Parakeet Ultra (2,193 words), Cohere Nano (2,187 words), and Cohere 2B (2,184 words;
3/3 identical JSON), and 1 word diff on Parakeet v2 (2,194 words).

| Host & GPU (driver / arch)                                       | Model (`ch01.wav`, 640.5 s) | CPU, s | Vulkan, s |   CUDA, s | CUDA vs CPU / Vulkan |
| ---------------------------------------------------------------- | --------------------------- | -----: | --------: | --------: | -------------------: |
| **DGX Spark GB10** (Linux aarch64, `sm_121`, drv 580.178)        | Parakeet Ultra              |  2.649 |     0.776 | **0.641** |     **4.1x / 1.21x** |
| (20T `neon-sve`, 128 GB unified)                                 | Parakeet v2                 |  2.543 |     0.767 | **0.607** |     **4.2x / 1.26x** |
|                                                                  | Nemotron-3 Diar             |  1.672 |     0.682 | **0.517** |     **3.2x / 1.32x** |
|                                                                  | Cohere Nano                 |  2.413 |     0.957 | **0.912** |     **2.6x / 1.05x** |
|                                                                  | Cohere 2B                   |  8.533 |     2.393 | **2.130** |     **4.0x / 1.12x** |
| **RTX Spark N1X** (Win11 ARM64, `sm_121`, drv 617.42)            | Parakeet Ultra              |  2.816 |     0.757 | **0.576** |     **4.9x / 1.31x** |
| (20T `neon-sve`, 64 GB unified, LLVM-MinGW clang 23.1.4)         | Parakeet v2                 |  2.701 |     0.730 | **0.549** |     **4.9x / 1.33x** |
|                                                                  | Nemotron-3 Diar             |  1.764 |     0.620 | **0.515** |     **3.4x / 1.20x** |
|                                                                  | Cohere Nano                 |  2.586 |     1.179 | **0.934** |     **2.8x / 1.26x** |
|                                                                  | Cohere 2B                   |  9.183 |     2.798 | **2.020** |     **4.5x / 1.39x** |
| **razer17** (Win11 x86_64, **RTX 3060 Laptop**, `sm_86`, 610.62) | Parakeet Ultra              |  9.899 |     2.164 | **1.303** |     **7.6x / 1.66x** |
| (14T i7-12800H AVX2-VNNI, 6 GB VRAM; cross-built binary, no cc;  | Nemotron-3 Diar             |  4.656 |     1.416 | **1.087** |     **4.3x / 1.30x** |
| CUDA 10,768 vs Vulkan 3,884 GMAC/s = 2.77x)                      | Cohere Nano                 |  7.467 |     2.305 | **1.789** |     **4.2x / 1.29x** |
|                                                                  | Cohere 2B                   | 29.905 |     7.797 | **4.665** |     **6.4x / 1.67x** |
| **worker1** (Linux x86_64, 2x **RTX A4000**, `sm_86`, 580.196)   | Parakeet v2                 |  9.380 |     1.052 | **0.714** |    **13.1x / 1.47x** |
| (8C Zen 3 AVX2; CUDA 20,035 vs Vulkan 7,820 GMAC/s = 2.56x)      | Nemotron-3 Diar             |  3.761 |     0.861 | **0.639** |     **5.9x / 1.35x** |
| (both GPUs verified via `PKTITO_GPU_DEV=0,1`)                    | Cohere Nano                 |  6.791 |     1.639 | **1.071** |     **6.3x / 1.53x** |
|                                                                  | Cohere 2B                   | 29.947 |     4.161 | **2.336** |    **12.8x / 1.78x** |
| **RTX PRO 4000 Blackwell SFF** (Linux x86_64, `sm_120`, 595.112) | Parakeet v2                 |  2.913 |     0.772 | **0.512** |     **5.7x / 1.51x** |
| (6C Zen 5 AVX-512; prebuilt binary, no gcc;                      | Nemotron-3 Diar             |  1.357 |     0.594 | **0.509** |     **2.7x / 1.17x** |
| CUDA 36,249 vs Vulkan 17,748 GMAC/s = 2.04x)                     | Cohere Nano                 |  2.446 |     0.981 | **0.697** |     **3.5x / 1.41x** |
|                                                                  | Cohere 2B                   |  9.541 |     2.565 | **1.686** |     **5.7x / 1.52x** |

Cold-start CLI wall time (`test.wav` 60 s, Parakeet v2/Ultra, full process start to exit):

- **Windows x86_64 RTX 3060 Laptop (Optimus):** CUDA **0.74 s** vs Vulkan 4.05–5.64 s (**5.5x–7.6x faster**; Cohere 2B **2.09 s** vs Vulkan 6.36–7.22 s).
- **Windows ARM64 N1X:** CUDA **0.45 s** vs Vulkan 1.91 s (**4.1x faster**; avoids Windows Vulkan ICD enumeration overhead).
- **Linux RTX PRO 4000 Blackwell:** CUDA **0.34 s** vs Vulkan 0.72 s (**2.1x faster**).
- **Linux ARM64 GB10:** initial direct `cuMemcpyHtoDAsync` from freshly `mmap()`'d `.pkf` pages hit a 1.58 s driver page-fault stall on driver 580; staging uploads through a 16 MiB pinned host buffer (`pk_cu_stager`, `cuMemAllocHost`) reduced weight upload from 1.576 s to 0.040 s (39x) and cold-start CLI time from 1.84 s to **0.86 s** (vs Vulkan 1.40 s under memory pressure; Cohere 2B 1.89 s vs Vulkan 2.66 s).
- **Linux unified memory check (`pk_cu_avail_bytes`):** on Linux unified-memory GPUs (`c->is_unified`), `cuMemGetInfo` reports raw `MemFree` rather than reclaimable page cache; reading `MemAvailable` from `/proc/meminfo` prevents false `"insufficient GPU memory"` rejections when page cache is warm.

### CUDA kernel hill-climb (PTX 7.0, Ampere & Blackwell)

Five targeted kernel optimizations, each profiled on RTX 5090 and verified across Ampere (`sm_86`) and Blackwell (`sm_120`/`sm_121`) on Linux and Windows:

1. **Vectorized FP32 encoder FlashAttention + fused `PK_Q8` epilogue (`gpu/cuda/enc_attn.cu`):**
   hoisted `Q` into shared memory, switched to 128 threads with `float4` (`LDG.128`/`LDS.128`) 2x4 register blocking, and fused `cu_quant8_group` directly into `rel_attn`, `rope_attn`, and `cohere_attn` (eliminating separate `quant_q8` passes when `dk % 32 == 0`). Zero local stack spills.
   RTX 5090 micro-timings: `rel_attn` (24L) 9.95 -> 3.84 ms (2.59x), `cohere_attn` (32L) 8.13 -> 5.03 ms (1.62x).
2. **Single-pass `sm_80+` MMA decoder GEMM + CUDA-Graphed prompt prefill (`gpu/cuda/gemm_q8_mma.cu`, `gpu/cu_cohere.c`):**
   `dec_gemm_q8_mma`, `dec_gemm_q8_qkv_mma`, and `dec_gemm_q8_pair_mma` use 8 warps split-K loading `.pkf`'s native 16-row `PK_Q8` panels directly into `mma.sync.m16n8k32` with zero shared memory and zero barriers inside the K-loop (`grid.y = 1` for `T = 2..16`, reading weights once instead of 4x at `B = 16`). Cached `dec_prompt_graphs[P]` replays the 8-layer prompt prefill as a single CUDA Graph.
   Cohere 2B `bench_dec`: `16x admit` 28.31 -> 17.57 ms (1.61x); `decode_step(B=16)` 1.082 -> 0.909 ms/step (**17,610 tok/s**).
3. **Encoder CUDA Graphs + 16-frame stride bucketing + `cuMemsetD8Async` (`gpu/cu_parakeet.c`, `gpu/cu_cohere.c`):**
   replaced scalar `T0..T3` kernel args with a 16-byte GPU `Lens` buffer, cached 8-slot `CUgraphExec` entries keyed on `(B, T3_stride)`, cached Parakeet sinusoidal `pos_emb` across equal `T3_stride`, rounded `T0c >= T3_stride * 8` so workspace allocation never invalidates graphs mid-stream, and replaced per-frame `cuMemcpyDtoDAsync` tail padding with a single `cuMemsetD8Async`.
   _(Ablated and dropped: 2D `G=8` CTA swizzling in `gemm_q8_mma.cu` regressed RTX 5090 GEMM probe `60.5 -> 56.0 TMAC/s` and Cohere 2B `+14 ms` due to integer div/mod register pressure and L2 bank camping.)_
4. **2-stage `cp.async` pipelined MMA GEMM + `16x16` split-K4 small-`T` tile (`gpu/cuda/gemm_q8_mma.cu`, `gpu/cu_device.c`):**
   double-buffered `shW` (`cp.async.ca`, 4 B) and `shA` (`cp.async.cg`, 16 B) in `gemm_q8_mma_128x64` and `gemm_q8_mma_64x32`, cutting barriers in half (2 -> 1 per `k=32` block) and overlapping global loads with `mma.sync.m16n8k32` (0 bit-diffs vs `backend/ref`). Added `gemm_q8_mma_16x16_sk4` for under-saturated small-`T` tiles (`gx64 * gy32 * 4 < sm * 3`).
   GEMM probe jumped on Ampere (`A4000` 20.0 -> **24.6 TMAC/s** [+23%], `RTX 3060 Laptop` 10.8 -> **13.4 TMAC/s** [+25%]) and Blackwell (`5090` 55.6 -> **62.6 TMAC/s**).
5. **Fused Q+K+V GEMMs + 1-warp `sm_80+` TF32 Tensor Core FlashAttention (`gpu/cuda/gemm_q8_mma.cu`, `gpu/cuda/enc_ops.cu`, `gpu/cu_diar.c`, `gpu/cu_parakeet.c`, `gpu/cu_cohere.c`):**
   exploited contiguous `(q, k, v)` weight/scale layout (`D % 32 == 0 => D*D % 256 == 0`) to fuse Q+K+V into a single `3*D x D` GEMM with zero extra VRAM across all three model families; split Diarizer RoPE into a single-pass `rope_qk` kernel; and added 1-warp (`32` threads, zero `bar.sync`, 12–16 KB XOR-swizzled `cp.async16` double-buffered `sK`/`sV`, `ldmatrix.m8n8.x2`, `mma.sync.m16n8k8.tf32`, `ex2.approx.ftz.f32`, fused `PK_Q8` epilogue) FlashAttention for `dk=64` (Diarizer), `dk=96` (Cohere Nano), and `dk=128` (Cohere 2B).
   Diarizer steady-state `rope_attn` (`T=684`, 31L) dropped `110.05 -> 33.09 us` (**3.33x**, `MAE = 5.3e-6` vs FP32, **0/114** segment/speaker diffs on `ch01.wav`).

Verification after hill-climb: `gpu/kernels_ptx.h` is **242,242 B LZ4** (`pktito-c` stripped overhead **+364 KiB** over `CUDA=0`, still zero NVIDIA runtime libs), `sm_80` compiles with **0 `.local` stack decls**, `tests/cucheck` passes **94/94** on both Tier 1 and Tier 2 across all 5 tested GPUs (including `gemm_q8_mma_16x16_sk4`, `dec_gemm_q8_mma`, `rope_attn_tf32_dk64`, `cohere_attn_tf32_dk96`, `cohere_attn_tf32_dk128`), `tests/gpucheck`, `tests/lostcheck`, `make check-c`, and `make check-sanitize` all pass, and `ch01.wav` vs `--cpu` has **0/2,193** word diffs on Parakeet Ultra, **0/2,184** on Cohere 2B, **0/114** speaker/segment diffs on Nemotron-3 Diarization (`0/18` on `conv2.wav`), and **1/2,187** contraction diff (`she'd` -> `she had`) on Cohere Nano.

| Host & GPU                                                       | Model (`ch01.wav`, 640.5 s) | CPU, s | Vulkan, s | CUDA Pre-Climb, s | **CUDA Post-Climb, s** | Speedup (Climb / Vulkan / CPU) |
| ---------------------------------------------------------------- | --------------------------- | -----: | --------: | ----------------: | ---------------------: | -----------------------------: |
| **RTX 5090** (WSL2 x86_64, `sm_120`, 16C AVX-512 VNNI)           | Parakeet Ultra              |  1.781 |         — |             0.228 |  **0.174** (3,686x RT) |          **1.31x / — / 10.2x** |
|                                                                  | Parakeet v3                 |  1.772 |         — |             0.236 |  **0.180** (3,551x RT) |           **1.31x / — / 9.8x** |
|                                                                  | Parakeet v2                 |  1.712 |         — |             0.220 |  **0.160** (3,994x RT) |          **1.38x / — / 10.7x** |
|                                                                  | Nemotron-3 Diar             |  0.864 |         — |             0.275 |  **0.136** (4,697x RT) |           **2.02x / — / 6.4x** |
|                                                                  | Cohere Nano                 |  1.789 |         — |             0.452 |  **0.386** (1,661x RT) |           **1.17x / — / 4.6x** |
|                                                                  | Cohere 2B                   |  6.539 |         — |             0.839 |    **0.723** (886x RT) |           **1.16x / — / 9.0x** |
| **DGX Spark GB10** (Linux aarch64, `sm_121`, drv 580.178)        | Parakeet Ultra              |  2.649 |     0.776 |             0.641 |  **0.476** (1,344x RT) |       **1.35x / 1.63x / 5.6x** |
|                                                                  | Nemotron-3 Diar             |  1.672 |     0.682 |             0.517 |  **0.247** (2,593x RT) |       **2.09x / 2.76x / 6.8x** |
|                                                                  | Cohere Nano                 |  2.413 |     0.957 |             0.912 |    **0.829** (772x RT) |       **1.10x / 1.15x / 2.9x** |
|                                                                  | Cohere 2B                   |  8.533 |     2.393 |             2.130 |    **1.835** (349x RT) |       **1.16x / 1.30x / 4.7x** |
| **RTX Spark N1X** (Win11 ARM64, `sm_121`, drv 617.42)            | Parakeet Ultra              |  2.816 |     0.757 |             0.576 |  **0.473** (1,355x RT) |       **1.22x / 1.60x / 6.0x** |
|                                                                  | Nemotron-3 Diar             |  1.764 |     0.620 |             0.515 |  **0.260** (2,464x RT) |       **1.98x / 2.38x / 6.8x** |
|                                                                  | Cohere Nano                 |  2.586 |     1.179 |             0.934 |    **0.815** (786x RT) |       **1.15x / 1.45x / 3.2x** |
|                                                                  | Cohere 2B                   |  9.183 |     2.798 |             2.020 |    **1.722** (372x RT) |       **1.17x / 1.62x / 5.3x** |
| **razer17** (Win11 x86_64, **RTX 3060 Laptop**, `sm_86`, 610.62) | Parakeet Ultra              |  9.899 |     2.164 |             1.303 |    **1.016** (630x RT) |       **1.28x / 2.13x / 9.7x** |
| (6 GB VRAM, 14T AVX2-VNNI; CUDA 13.4 vs Vulkan 3.9 TMAC/s)       | Nemotron-3 Diar             |  4.656 |     1.416 |             1.087 |  **0.524** (1,223x RT) |       **2.07x / 2.70x / 8.9x** |
|                                                                  | Cohere Nano                 |  7.467 |     2.305 |             1.789 |    **1.323** (484x RT) |       **1.35x / 1.74x / 5.6x** |
|                                                                  | Cohere 2B                   | 29.905 |     7.797 |             4.665 |    **3.742** (171x RT) |       **1.25x / 2.08x / 8.0x** |
| **worker1** (Linux x86_64, **RTX A4000**, `sm_86`, drv 580.196)  | Parakeet v2 / Ultra         |  9.380 |     1.052 |             0.714 |  **0.547** (1,171x RT) |     (two models: struck below) |
| (8C Zen 3 AVX2; CUDA 24.6 vs Vulkan 7.8 TMAC/s = 3.14x)          | Nemotron-3 Diar             |  3.761 |     0.861 |             0.639 |  **0.307** (2,084x RT) |      **2.08x / 2.80x / 12.3x** |
| (CPU, Vulkan, pre-climb: v2; post-climb: Ultra)                  | Cohere Nano                 |  6.791 |     1.639 |             1.071 |    **0.921** (695x RT) |       **1.16x / 1.78x / 7.4x** |
|                                                                  | Cohere 2B                   | 29.947 |     4.161 |             2.336 |    **1.922** (333x RT) |      **1.22x / 2.17x / 15.6x** |

Corrected 2026-12-13, before the merge: worker1's Parakeet row set Ultra's
post-climb time against v2's CPU, Vulkan and pre-climb times, so its
ratios (1.31x / 1.92x / 17.1x) were across two models; they are struck.
Ultra through both APIs on the A4000 is in "AliceBench on the GPU, CUDA
against Vulkan" below: the book in 17.37 s against 29.36 s, 1.69x. The RTX
PRO 4000 Blackwell SFF is in the pre-climb table only. It was not measured
after the climb, nor since, and "all 5 tested GPUs" above are this table's
five.

## 2026-12-13 — CUDA's probe: the CPU's figure Vulkan's, the verified GPUs measured

The CUDA probe at 3c454bc raced the GPU against a CPU measurement of its
own. It read a 16 MB weight buffer that was calloc'd and never written, so
on Linux every page was the zero page, in cache, and not DRAM as its
comment said. It ran on every core but the slowest, with no unthrottling.
A failed measurement set the ratio to 10, so the GPU was adopted. The GB10
and N1X skipped the race, as Vulkan's verified devices do, behind a fixed
24000 GMAC/s that cited no source.

Now both backends race one figure: Vulkan's measurement (written weights,
every core, unthrottled), moved to gpu/gpu.c as `pk_gpu_cpu_gmac` and taken
once a process. A CPU that could not be measured wins no race, on either
backend: a GPU is adopted without one only when listed or pinned.

The 9950X's CPU figure, from the probe lines of this branch's runs on the
RTX 5090 (`pktito-c info`, tests/cucheck, tests/gpucheck):

| measurement                    |    CPU, GMAC/s | RTX 5090 (CUDA), ratio |
| ------------------------------ | -------------: | ---------------------: |
| CUDA's own (WSL and Windows)   | 3,675 to 4,922 |          12.0 to 16.6x |
| Vulkan's, shared (WSL)         | 6,437 to 6,594 |                   9.5x |
| Vulkan's, shared (Windows x64) | 6,604 to 6,879 |            9.5 to 9.8x |

The listed unified GPUs' figures are now CUDA's tier-1 rate as this probe
times it, read with `PKTITO_GPU_TIER=1`, which times the GPU rather than
taking the table's figure:

| GPU, board                                       | probes |           GMAC/s |  table |
| ------------------------------------------------ | -----: | ---------------: | -----: |
| GB10, spark-9eba (its LLM cluster idle), b85ea6d |      8 | 32,688 to 32,726 | 32,700 |
| N1X, rtxspark (pktito-mac), b85ea6d              |     12 | 35,491 to 37,175 | 36,000 |

The N1X's 12 are 3 for each of Ultra, v2, nano and 2B. The probe's reason
names which figure it holds: "32700 GMAC/s by gpu/CLIMB.md" from the
table, "timed at 32690 GMAC/s" when pinned. No verdict changed on the
boards checked:

- the 5090 adopts on both APIs;
- the GB10 takes every model;
- the X2 Elite's Adreno X2-85 is still rejected, GPU 139 vs CPU 2,173
  GMAC/s (0.06x). Its CPU figure is the same measurement as before, now
  in gpu.c.

## 2026-12-13 — CUDA against the CPU: distance and stability

The CUDA tier is not ref's bits, and `info->exact` is now 0 for it, as for
Vulkan's w8a16 tiers. The two tiled GEMMs (128x64, 64x32) are exact
(tests/cucheck). Two things are not:

- three kernels split K and add the partial sums in another order than
  ref's one chain: `gemm_q8_mma_16x16_sk4` (4 ways), chosen when
  `gx64 * gy32 * 4 < sm * 3`, so it depends on the SM count; and the
  decoder's `dec_mma_panel` (8) and `dec_gemm_q8` (16);
- the attention runs in TF32 with `ex2.approx`.

The decoder uses the 16-way split for one running stream and the 8-way one
for 2 to 16, so a chunk's tokens can depend on how many chunks of the same
file decode beside it. Only the transcriber's own streams count
(core/cohere.c: the decode loop's `nrun`, and one GPU decoder per
transcriber, `c->gpu`), so a transcript is fixed by the file and the card.

Distance from the CPU on the RTX 5090 (WSL, 3c454bc), LibriSpeech 200 and
FLEURS de/es/fr/it/pl, tools/corpus.py's sets:

| model | path                      | transcripts changed | WER, CPU to CUDA | other                                                                         |
| ----- | ------------------------- | ------------------: | ---------------- | ----------------------------------------------------------------------------- |
| nano  | cohere_anecheck           |             9 / 498 | 2.80% to 2.81%   | dlogp/token -0.00004 (t = -0.6); word times exact 97.74%, within 10 ms 99.91% |
| 2B    | cohere_anecheck           |             6 / 498 | 2.02% to 2.02%   | dlogp/token -0.00001 (t = -0.3); exact 97.10%, within 10 ms 99.77%            |
| nano  | pktito-c, GPU decoder     |             5 / 500 | 2.88% to 2.87%   | 6 of 10,729 words                                                             |
| 2B    | pktito-c, GPU decoder     |             9 / 500 | 2.02% to 2.02%   | 10 of 10,730 words                                                            |
| Ultra | pktito-c                  |            12 / 500 | 2.87% to 2.87%   | 13 of 10,751 words                                                            |
| v2    | pktito-c, LibriSpeech 200 |             4 / 200 | 1.51% to 1.49%   | FLEURS not counted: English only                                              |

Vulkan's on the GB10 for comparison (above): nano 6/498, 2B 1/498 (T1)
and 4/498 (T2). CUDA is in the same band.

Chapter 1 (640.5 s), words against the CPU: Ultra 0, v2 1 ("Why," to
"Why"), nano 1 ("she'd" to "she had"), 2B 0, the same on the 5090 and the
GB10. The diarizer: 0.07% of 10 ms frames differ, at pause edges.

Stability: chapter 1 three times, the same bytes each time, for Ultra, v2,
nano and 2B on the 5090 and for nano and 2B on the GB10. Windows and Linux
give the same bytes on the same card. Across cards the words are the same
and the bytes are not (word times, for v2, nano and 2B; Ultra's bytes are
the same), as the SM-count choice of sk4 predicts.

## 2026-12-13 — AliceBench on the GPU, CUDA against Vulkan

AliceBench (AGENT_NOTES, "How fast": the twelve chapters, 10,731.4 s, to
one `pktito-c -v`) at e977e80 on each NVIDIA GPU here, twice: by default,
which is CUDA, and with `PKTITO_GPU_CUDA=0`, which is Vulkan. nano, 2B and
Ultra in turn, three rounds, the best of them, in seconds and times real
time. The CPU's row is 1.0.0-rc.1's, from AGENT_NOTES, where the machine
has one. 522e7ca, after these runs, changes only what the probe reports,
and nothing on these GPUs. The N1X's runs are pktito-mac's.

| machine                                     | path          | nano          | 2B             | Ultra         |
| ------------------------------------------- | ------------- | ------------- | -------------- | ------------- |
| RTX 5090, Ryzen 9 9950X, Windows 11         | CUDA          | 6.17 (1,739x) | 11.60 (925x)   | 5.54 (1,937x) |
| (driver 616.92, llvm-mingw clang 23.1)      | Vulkan        | 11.73 (915x)  | 23.11 (464x)   | 8.08 (1,328x) |
|                                             | the CPU, rc.1 | 26.11 (411x)  | 99.29 (108x)   | 29.83 (360x)  |
| the same, WSL2 (gcc 15.2)                   | CUDA          | 6.06 (1,771x) | 11.15 (962x)   | 5.32 (2,017x) |
| DGX Spark GB10, Linux                       | CUDA          | 12.47 (861x)  | 28.33 (379x)   | 10.92 (983x)  |
| (580.178, gcc 13.3)                         | Vulkan        | 14.06 (763x)  | 38.60 (278x)   | 16.72 (642x)  |
|                                             | the CPU, rc.1 | 37.99 (282x)  | 141.09 (76.1x) | 49.09 (219x)  |
| RTX Spark N1X, Windows 11                   | CUDA          | 14.03 (765x)  | 28.40 (378x)   | 16.24 (661x)  |
| (617.42, llvm-mingw clang 23.1.4)           | Vulkan        | 23.90 (449x)  | 50.89 (211x)   | 23.13 (464x)  |
|                                             | the CPU, rc.1 | 39.88 (269x)  | 147.34 (72.8x) | 51.92 (207x)  |
| RTX A4000, Ryzen 7 5700X, Linux             | CUDA          | 19.86 (540x)  | 35.08 (306x)   | 17.37 (618x)  |
| (580.196, gcc 11.4)                         | Vulkan        | 31.43 (341x)  | 72.97 (147x)   | 29.36 (366x)  |
| RTX 3060 Laptop, Core i7-12800H, Windows 11 | CUDA          | 21.23 (505x)  | 62.06 (173x)   | 25.92 (414x)  |
| (610.62, the 9950X's Windows build)         | Vulkan        | 41.66 (258x)  | 132.02 (81.3x) | 46.94 (229x)  |

CUDA against Vulkan, nano / 2B / Ultra: the 5090 1.90 / 1.99 / 1.46, the
GB10 1.13 / 1.36 / 1.53, the N1X 1.70 / 1.79 / 1.42, the A4000 1.58 /
2.08 / 1.69, the 3060 1.96 / 2.13 / 1.81. Against rc.1's CPU: the 5090
4.2 / 8.6 / 5.4, the GB10 3.0 / 5.0 / 4.5, the N1X 2.8 / 5.2 / 3.2.

Vulkan's figures are rc.1's GPU rows within 2% on the 5090 (11.99 /
23.47 / 8.21) and the GB10 (13.99 / 38.03 / 16.71): the branch did not move
Vulkan. The N1X's are slower than its rc.1 row (18.09 / 47.12 / 19.13),
and main (cb27769) was as slow there on the same day, interleaved with the
branch: nano 22.57 to 25.25 s on main against 23.63 to 24.80 s, Ultra
21.71 to 23.29 s against 21.13 to 23.52 s. That is the board, not the
change, and its rc.1 row is to be measured again for 1.0. Its Windows
Vulkan driver calls the GPU discrete, so Vulkan races it against the CPU
(3.0x) instead of taking its unified row, as on main.

The rounds are within 2% of the best on the 5090 (both systems), the
GB10's CUDA and the A4000's Vulkan; within 6.2% on the A4000's CUDA (the
2B); within 12% on the N1X, both paths, as its waits in the 2026-12-12
entry; and within 22% on the 3060 laptop (CUDA's nano, 21.23 to 25.90 s;
Vulkan's Ultra 46.94 to 52.27 s), a laptop warming through its run. The
GB10's third Vulkan round of the 2B and Ultra took 74.31 and 41.54 s,
twice the first two: the box serves an LLM (vLLM holds 98 GB of its
memory), which took work in that round. Its best is of the first two.

Threads: CUDA took every core for all three models (16 on the 9950X, 20
on the GB10 and the N1X, 8 on the 5700X, 14 on the i7-12800H). Vulkan took
as many for Ultra and, for Cohere, the big cores alone where the CPU has
two kinds (10 of 20 on the GB10 and the N1X, 6 of 14 on the i7-12800H).

Transcripts: each path gave the same bytes in its three rounds. CUDA's 2B
and Ultra are the same bytes on the 5090 (Windows and WSL alike, once the
file names are written the same), the GB10, the A4000 and the 3060. Its
nano is the same on the 5090 and the GB10, and different on the A4000 and
the 3060, as sk4's choice by SM count allows ("CUDA against the CPU",
above).

The same tip passed check-c on the 5090 (Windows and WSL), the GB10, the
N1X and the 3060 laptop, and cucheck (161/161) on all five GPUs.

## 2026-12-14 — pktito is now Piquito (a note)

The project is Piquito from 1.0, and the library libpiquito: its header is
core/piquito.h, its archive libpiquito.a, its converter
tools/piquito-tools, and every environment variable's prefix `PIQUITO_`
(PKTITO_GPU is PIQUITO_GPU, and the other GPU variables likewise). The
records above keep the names they were written under.

## 2026-12-14 — CUDA Qwen3-ASR & ForcedAligner decoder climb on DGX Spark GB10

Added the `sm_80+` CUDA Driver API decoder for Qwen3-ASR (0.6B & 1.7B) and
Qwen3-ForcedAligner (0.6B) in `gpu/cuda/qwen_dec.cu` and `gpu/cu_qwen.c`, wired
into `core/qwen.c` and `core/asr.c` on branch `qwen-batch` (DGX Spark GB10,
`sm_121`, unified ~273 GB/s LPDDR5X, driver 580.178.04, CUDA 13.0, 20 ARM cores
`neon-sve` `SMMLA`, gcc 13.3.0; note an idle `VLLM::Worker_TP2` process held
~99 GB of 121 GB unified RAM, leaving ~9.8 GiB `MemAvailable`).

### Climb progression on GB10

1. **Stage 1 (`7bf2763`) — initial FP32-KV CUDA decoder:** `qw_embed_prompt`,
   `qw_prefill_kv_store`, 1-warp TF32 causal GQA FlashAttention
   (`qw_prefill_attn_tf32_dk128`), GQA-grouped 8-warp FP32 FlashDecoding
   (`qw_dec_self_attn_g2`), `qw_gather_rows`, `qw_argmax_strided`, and one
   captured `CUgraphExec` per active batch `n_run = 1..16`. `nsys` on `ch01.wav`
   (640.5 s, 23 chunks, 2 waves of 12+11) exposed two clear bandwidth ceilings:
   - `qw_dec_self_attn_g2` (FP32 KV) took **1,413 ms** (42.2% of GPU time, 0.6B)
     and **2,026 ms** (26.2%, 1.7B) at only ~141 GB/s, plus 115–159 ms in
     4-warp `dec_self_kv_store`.
   - `dec_gemm_q8*_mma` (`dec_mma_panel`) took **1,344 ms** (40.1%, 0.6B) and
     **4,330 ms** (55.9%, 1.7B) at only **83–101 GB/s** (30–37% of peak) due to
     4 strided 32-bit `LDG.E.32` loads per block polluting L1 while non-MMA
     `dec_gemm_q8_pair` at `T=1` achieved 187 GB/s.
2. **Climb 1 — FP16 KV cache + 1-warp zero-barrier KV store:** switched Qwen's
   self-KV buffers to packed 2x FP16 (`u32`, halving both KV VRAM from 4.1 GB
   to 2.05 GB at 16 slots and KV DRAM reads), replaced 4-warp `dec_self_kv_store`
   with 1-warp zero-smem zero-barrier `qw_dec_self_kv_store` (and 1-warp
   `qw_prefill_kv_store`), and issued coalesced 64-bit K and V loads together in
   `qw_dec_self_attn_g2`. `ch01.wav --no-align`: 0.6B `5.00 -> 4.39 s`
   (`tokens 2.64 -> 2.13 s`), 1.7B `8.27 -> 7.68 s` (`tokens 5.06 -> 4.54 s`).
3. **Climb 2 — 16-byte `cp.async.cg` double-buffered `dec_mma_panel` (`gemm_q8_mma.cu`):**
   replaced the 4 scattered `u32` weight loads with 100%-coalesced 16-byte
   `cp.async.cg.shared.global` (L2-only, keeping `Aq`/`Ad` hot in L1) into a
   zero-bank-conflict XOR-swizzled `union dec_mma_smem` sharing the existing
   8,704-byte reduction buffer (0 extra smem, 0 spills, bit-exact to `ref`).
   `nsys` on 1.7B `ch01.wav`: `dec_gemm_q8_pair_mma` jumped from `248.3 us`
   (101 GB/s) to **`112.8 us` (223 GB/s, 2.20x)**, `dec_gemm_q8_qkv_mma` from
   `83.7 us` to **`41.0 us` (2.04x)**, and `dec_gemm_q8_mma` avg from `129.0 us`
   to **`65.6 us` (1.97x)**; `qw_dec_self_attn_g2` dropped to `98–99 us` (187 GB/s)
   and `qw_dec_self_kv_store` from `159 ms` to `83 ms`. Also speeds up Cohere's
   CUDA decoder. `ch01.wav --no-align`: 0.6B `4.39 -> 3.90 s`, 1.7B `7.68 -> 6.09 s`.
4. **Climb 3 (`f496f87`) — micro-kernel polish:** 2-step software-pipelined KV
   prefetch + hardware `ex2.approx.ftz.f32` in `qw_dec_self_attn_g2`, `float4`
   vectorized `qw_argmax_strided`, 1-pass register path for `1024 < D <= 2048`
   in `layernorm` (40 regs, 0 spills; benefits both Qwen 1.7B `D=2048` and
   Cohere 2B `D=1280`), and `T >= 1` dispatch to `dec_gemm_q8_mma`.
   `test.wav --no-align`: 0.6B `0.583 -> 0.521 s`, 1.7B `1.087 -> 1.023 s`;
   `ch01.wav --no-align`: 0.6B `3.90 -> 3.78 s`, 1.7B `6.09 -> 5.97 s`.
5. **Climb 4 (`f519873`) — CPU-encode / GPU-decode pipelining:** overlapped
   multi-lane CPU audio encoding (the current wave's aligner audio during GPU
   ASR decode, and the next wave's ASR audio during GPU ASR decode or GPU
   aligner passes) via `pk_pool_aside` on a 2-thread `pipe_pool` with
   double-buffered slot banks, keeping 100% of CUDA calls and ordered chunk
   emission on the calling thread (bit-exact to Climb 3). On `ch01.wav`,
   `B=16` (12+11 waves) beat `B=8` and `B=11` (8+8+7 waves) by 0.1–1.0 s
   (`3.07 s` vs `3.17 s` on 0.6B, `6.52 s` vs `7.52 s` on 1.7B + aligner).

| Benchmark (GB10, 2026-12-14) | CPU (`af2204c`) | Stage 1 (`7bf2763`) | Climb 1 (FP16 KV) | Climb 2 (`cp.async`) | Climb 3 (`f496f87`) | Climb 4 (`f519873`) | vs CPU |
| ---------------------------- | --------------: | ------------------: | ----------------: | -------------------: | ------------------: | ------------------: | -----: |
| `test.wav` 0.6B `--no-align` | 0.977 s (61.4x) |     0.689 s (87.1x) |   0.661 s (90.8x) |     0.583 s (103.0x) |    0.521 s (115.2x) |    0.517 s (116.1x) |  1.89x |
| `test.wav` 0.6B + aligner    | 1.524 s (39.4x) |     0.972 s (61.7x) |                   |                      |                     |    0.582 s (103.0x) |  2.62x |
| `test.wav` 1.7B `--no-align` | 2.160 s (27.8x) |     1.359 s (44.1x) |   1.331 s (45.1x) |      1.087 s (55.2x) |     1.023 s (58.7x) |     1.023 s (58.6x) |  2.11x |
| `test.wav` 1.7B + aligner    | 2.722 s (22.0x) |     1.639 s (36.6x) |                   |                      |                     |     1.095 s (54.8x) |  2.49x |
| `ch01.wav` 0.6B `--no-align` |  9.33 s (68.6x) |     5.00 s (128.2x) |   4.39 s (145.8x) |      3.90 s (164.4x) |     3.78 s (169.3x) |     3.08 s (208.2x) |  3.03x |
| `ch01.wav` 0.6B + aligner    | 15.23 s (42.1x) |      7.86 s (81.5x) |    7.20 s (88.9x) |       6.68 s (95.8x) |      6.61 s (96.9x) |     4.84 s (132.5x) |  3.15x |
| `ch01.wav` 1.7B `--no-align` | 15.76 s (40.6x) |      8.27 s (77.5x) |    7.68 s (83.4x) |      6.09 s (105.2x) |     5.97 s (107.2x) |     5.06 s (126.5x) |  3.11x |
| `ch01.wav` 1.7B + aligner    | 21.96 s (29.2x) |     12.52 s (51.2x) |   10.45 s (61.3x) |       8.83 s (72.5x) |      8.78 s (72.9x) |      6.56 s (97.6x) |  3.35x |

### Verification (GB10, 2026-12-14)

- `gen_ptx.py --check` passed; `ptxas -v` reported 0 bytes stack frame and 0
  spills across all new/modified kernels; `tests/cucheck` passed 180/180.
- `tests/gpucheck` passed on `qwen3-asr-0.6b.pkf` (active and `PKTITO_GPU=0`);
  `tests/lostcheck` passed on both 0.6B and 1.7B; mid-wave `PKTITO_GPU_STALL`
  (including mid-decode during active background pipelining) fell back cleanly
  to CPU with complete transcripts.
- ThreadSanitizer (`-fsanitize=thread`, single-wave and multi-wave `B=2`, with
  and without aligner) and ASan+UBSan passed with zero errors.
- Parity vs CPU (`--json`): `test.wav` 0/0 word/char diffs and 0.000 s max
  timestamp diff on 0.6B and 1.7B; `ch01.wav` 13 word / 17 char diffs (0.15%)
  on 0.6B and 8 word / 15 char diffs (0.13%) on 1.7B; 3/3 deterministic, file
  vs pipe byte-identical, and `--cpu` byte-identical to baseline.

### Next bottleneck assessment: Qwen CUDA audio encoder

With the decoder at 80–90% of GB10's LPDDR5X bandwidth and Wave 1+ CPU encoding
largely hidden behind GPU decode, remaining unoverlapped CPU encoder time is
Wave 0 fill (`~0.9–1.1 s` on `ch01.wav`, `~0.18–0.23 s` on `test.wav`) plus the
excess of aligner audio encoding over 0.6B GPU decode (`~0.15 s`/wave). Moving
Qwen's windowed Conv2d + ViT audio encoder to CUDA would shave another ~1.0–1.5 s
off `ch01.wav` (especially on short 1–3 chunk clips or slower host CPUs beside a
discrete GPU like an RTX 5090), where a 4–8x faster GPU encoder would cut
`test.wav` 0.6B from `0.52 s` toward `~0.35 s`.

## 2026-12-14 — CUDA Qwen3-ASR & ForcedAligner audio encoder + INT8-KV Split-K climb (RTX 5090, RTX A4000, GB10)

Extended Qwen's CUDA path to run the entire Conv2d + windowed ViT audio encoder
zero-copy on GPU (`gpu/cuda/qwen_enc.cu`, `gpu/cu_qwen.c`, `core/qwen.c`,
`core/asr.c`) and climbed both the audio encoder and decode attention across
three NVIDIA architectures:

- **RTX 5090** (`sm_120`, 170 SMs, 32 GB GDDR7, Ryzen 9 9950X 16c AVX-512 VNNI,
  CUDA 13.4, WSL2)
- **RTX A4000** (`sm_86`, 48 SMs, 16 GB GDDR6, Ryzen 7 5700X 8c AVX2, CUDA 13.0,
  Linux, gcc 11.4.0)
- **DGX Spark GB10** (`sm_121`, 48 SMs, unified LPDDR5X, 20c ARM `neon-sve`
  `SMMLA`, CUDA 13.0, gcc 13.3.0; idle `VLLM::Worker_TP2` holding ~99 GB RAM)

### Progression

1. **Full CUDA audio encoder (v1):** added `gpu/cuda/qwen_enc.cu` (PTX 7.0,
   compiled with Ubuntu `clang-18`, 0 bytes stack frame and 0 spills across all
   kernels via `ptxas -v`), fused `3*D x D` ViT QKV weight packing in
   `upload_qw_model` (graceful decoder-only fallback if VRAM is tight), zero-copy
   `pk_gpu_qwen_encode_prefill` / `pk_gpu_qwen_encode_align` (writing directly
   into `b_pf_audio`), aligner mel-buffer sharing in `core/qwen.c` (zero second
   PCM read or `qw_mel`), and `pk_pool_aside` overlap of Wave `w+1` VAD+mel
   during GPU decode. On RTX A4000 (`ch01.wav` 0.6B), audio encoder time dropped
   **23.3x** (`5.652 -> 0.243 s`), cutting total 0.6B `+ aligner` wall time from
   `14.76 s (43.4x)` to `3.24 s (197.7x)`. On RTX 5090, `ch01.wav` 0.6B
   `--no-align` dropped from `1.53 s (419.7x)` to `0.97 s (661.5x)` and `0.6B +
aligner` from `2.83 s` to `1.41 s`.
2. **Pre-climb `nsys` diagnosis on RTX 5090 (`ch01.wav` 0.6B):**
   - Decode self-attention `qw_dec_self_attn_g2` took **168 ms** (`23 us`/call)
     because `grid = KH * n_run = 8 * 12 = 96` CTAs left 44% of the 5090's 170
     SMs idle (and 86% idle on `test.wav` at `n_run = 3`, only 24 CTAs) while
     reading FP16 KV (256 B/tok/head).
   - Encoder `conv0` + `conv1` im2col (`FP32` `s1` buffer, ~48 MB) took **38 ms**
     of non-GEMM time.
   - `pk_asr_ensure_gpu` only pre-opened `a->qw`, leaving the ForcedAligner's
     first-call CUDA weight upload (`0.10–0.45 s`) inside timed transcription.
   - Rejected: lowering the `128x64` vs `64x32` GEMM SM-occupancy threshold in
     `gpu/cu_device.c` (`100%, 75%, 50%, 35%, 25%` sweep on RTX 5090) showed
     `100%`/`75%` tied best (`1.40–1.41 s`) and lower thresholds slower
     (`1.46–1.53 s`); kept `100%`.
3. **Move 1 — `qb=32` INT8 self-KV + dynamic Split-K decode (`gpu/cuda/qwen_dec.cu`):**
   upgraded self-KV storage from FP16 (256 B/tok/head) to per-block `qb=32` INT8
   (128 coalesced int8 bytes + 4 FP16 scales = 136 B/tok/head, **1.88x** less KV
   bandwidth and **~880 MB** less VRAM at 16 slots) via 1-warp zero-barrier
   `qw_prefill_kv_store` (32 regs) and `qw_dec_self_kv_store` (32 regs). Added
   dynamic Split-K (`n_splits = 1..8`, chosen per `n_run` at CUDA Graph capture
   time so `KH * n_run * n_splits >= sm_count`, keeping `n_splits = 1` with zero
   reduce launch when already saturated): `qw_dec_self_attn_g2` (53 regs, 8,320 B
   smem, 1 barrier, 0 spills) + `qw_dec_self_attn_reduce` (32 regs, 0 barriers,
   0 spills).
4. **Move 2 — Fused `qw_conv0_gelu_q8` + `qw_im2col_copy_q8` + aligner pre-open:**
   fused Conv0 + bias + exact GELU + warp-level `PK_Q8` (`qb=32`) straight into
   `s1u/s1d` (40 regs, 0 spills, 3.55x smaller than FP32 `s1`, -35 MB VRAM,
   bit-exact to `ref`) paired with zero-math `qw_im2col_copy_q8` (18 regs,
   0 spills, bit-exact to `ref`), plus `qw_im2col_q8` (22 regs),
   `qw_enc_add_pos` (14 regs), and `qw_enc_attn_tf32_dk64` (151 regs, 8 KB smem,
   0 barriers, 0 spills). Updated `pk_asr_ensure_gpu` in `core/asr.c` to also
   pre-open `a->aligner`'s GPU weights upfront.

### Post-v2 `nsys` kernel profile (RTX 5090, `ch01.wav` 0.6B `--no-align`, `--cuda-graph-trace=node`)

Total GPU kernel time across all 23 chunks (encoder + prefill + 277 batched
decode steps, 2,696 tokens) = **603.7 ms** (out of 850 ms unprofiled wall time):

- Tensor Core GEMMs (`gemm_q8_mma_*` + `dec_gemm_q8*_mma`): **386.1 ms (64.0%)**
- Decode attention (`qw_dec_self_attn_g2` **93.9 ms**, `12.1 us` avg + `reduce`
  **10.8 ms**, `1.39 us` avg): **104.6 ms (17.3%)** — down **63.4 ms** from
  168 ms FP16 non-split-K
- Prefill FlashAttention (`qw_prefill_attn_tf32_dk128`): **22.3 ms (3.7%)**
- All audio-encoder non-GEMM kernels combined (`qw_conv0_gelu_q8` 5.9 ms +
  `qw_im2col_copy_q8` 2.5 ms + `qw_im2col_q8` 0.8 ms + `qw_enc_attn_tf32_dk64`
  3.8 ms + `qw_enc_add_pos` 0.05 ms): **13.1 ms (2.2% of GPU time)**

### Benchmark progression across all 3 NVIDIA GPUs (2026-12-14)

`ch01.wav` (640.5 s, 23 chunks, `-v` wall time):

| GPU (CPU)     | Model             | CPU (same host) |   Dec-only CUDA | Full Enc+Dec v1 | **v2 (INT8 KV + Split-K + Conv0-Q8)** |    vs CPU |
| ------------- | ----------------- | --------------: | --------------: | --------------: | ------------------------------------: | --------: |
| **RTX 5090**  | 0.6B `--no-align` | 10.53 s (60.8x) | 1.53 s (419.7x) | 0.97 s (661.5x) |                   **0.85 s (749.5x)** | **12.4x** |
| (9950X 16c)   | 0.6B + aligner    |                 | 2.83 s (226.3x) | 1.41 s (453.0x) |                   **1.18 s (542.6x)** |           |
|               | 1.7B `--no-align` |                 | 2.07 s (309.5x) | 1.29 s (494.6x) |                   **1.22 s (525.8x)** |           |
|               | 1.7B + aligner    |                 | 3.17 s (202.2x) | 1.75 s (366.6x) |                   **1.55 s (413.3x)** |           |
| **RTX A4000** | 0.6B `--no-align` | 26.61 s (24.1x) |  6.63 s (96.7x) | 1.87 s (342.1x) |                   **1.78 s (359.2x)** | **14.9x** |
| (5700X 8c)    | 0.6B + aligner    |                 | 14.76 s (43.4x) | 3.24 s (197.7x) |                   **2.70 s (236.8x)** |           |
|               | 1.7B `--no-align` |                 |  9.35 s (68.5x) | 3.25 s (196.8x) |                   **3.16 s (202.6x)** |           |
|               | 1.7B + aligner    |                 | 16.70 s (38.4x) | 4.64 s (138.0x) |                   **4.10 s (156.2x)** |           |
| **DGX GB10**  | 0.6B `--no-align` | 10.33 s (62.0x) | 3.08 s (208.0x) | 2.34 s (274.0x) |                   **2.05 s (312.9x)** | **5.04x** |
| (20c SMMLA)   | 0.6B + aligner    | 15.10 s (42.4x) | 4.83 s (132.5x) | 3.25 s (197.3x) |                   **2.85 s (224.8x)** | **5.30x** |
|               | 1.7B `--no-align` | 16.76 s (38.2x) | 5.06 s (126.5x) | 4.10 s (156.3x) |                   **3.80 s (168.6x)** | **4.41x** |
|               | 1.7B + aligner    | 20.66 s (31.0x) |  6.56 s (97.6x) | 5.02 s (127.7x) |                   **4.59 s (139.5x)** | **4.50x** |

`tests/data/test.wav` (60.0 s, 3 chunks, `piquito-c bench` best of 5):

| GPU           |  0.6B `--no-align` |     0.6B + aligner |  1.7B `--no-align` |     1.7B + aligner |
| ------------- | -----------------: | -----------------: | -----------------: | -----------------: |
| **RTX 5090**  | **0.123 s (488x)** | **0.159 s (378x)** | **0.208 s (289x)** | **0.244 s (246x)** |
| **RTX A4000** | **0.259 s (231x)** | **0.339 s (177x)** | **0.567 s (106x)** |  **0.646 s (93x)** |
| **DGX GB10**  | **0.329 s (182x)** | **0.415 s (145x)** |  **0.782 s (77x)** |  **0.866 s (69x)** |

(RTX 5090 CPU `test.wav` baselines: `1.247 s` for 0.6B -> **10.1x** speedup,
`2.938 s` for 1.7B -> **14.1x** speedup. Cohere CUDA regression checks on
`ch01.wav`: RTX 5090 Nano `0.45 s (1,424x)` / 2B `0.77 s (831x)`; RTX A4000
Nano `0.99 s (646x)` / 2B `2.02 s (318x)` — zero regression.)

### Verification & parity (2026-12-14)

- **PTX & kernels:** `python3 gpu/gen_ptx.py --check` passed on GB10 (301,053 B
  LZ4 / 1,040,892 B raw, Ubuntu clang 18.1.3); all encoder & decoder kernels
  compiled with 0 bytes stack frame and 0 spills (`ptxas -v`); `tests/cucheck`
  passed **200/200** on RTX 5090, RTX A4000, and GB10.
- **Accuracy vs CPU (`--json`):**
  - `test.wav` (116 words): **0 normalized diffs (0.000% WER)** and `0.00 ms`
    timestamp diff on both 0.6B (byte-exact) and 1.7B (1 trailing period
    `'I'` -> `'I.'`).
  - `ch01.wav` (~2,195 words): **1 normalized word diff (0.046% WER)** on 0.6B
    (`know` -> `knew`, remaining diffs punctuation/case, `mean_dt 0.15–0.24 ms`,
    `max_dt 80.0 ms`) and **1 normalized diff (0.046% WER)** on 1.7B
    (`dinah'll` -> `dinah will`, `mean_dt 0.26–0.37 ms`, `max_dt 120.0 ms`)
    consistently across RTX 5090, RTX A4000, and GB10.
- **Determinism, streaming, fallback & sanitizers:** 3/3 byte-exact determinism,
  exact file-vs-pipe parity, `tests/gpucheck` (0.6B & 1.7B), `tests/lostcheck`
  (0.6B & 1.7B), mid-wave `PKTITO_GPU_STALL=15` CPU fallback (with & without
  aligner), and `--cpu` bit-exactness passed on all 3 GPUs. On GB10, TSan (5/5
  configs: single-wave, multi-wave `B=2`, with/without aligner, pipe) and
  ASan+UBSan (`cucheck`, single-wave, multi-wave, mid-wave stall, `lostcheck`)
  passed with zero errors; on Apple M4 Pro, `make check-qwen`, `tests/kcheck`,
  and `./scripts/fmt.sh --check` passed cleanly.

## Strix Halo (`gfx1151`) Vulkan WMMA + Qwen3-ASR & Cohere Decoder (2026-12-16)

Target machine: **AMD Ryzen AI Max+ 395 (`evo1`, Strix Halo / Radeon 8060S,
`gfx1151`)** — 40 RDNA 3.5 CUs (up to 2.9 GHz boost, ~2.13 GHz sustained under
full-CU WMMA TDP -> `29.7 TMAC/s` peak / `~21.8 TMAC/s` sustained INT8 WMMA),
124 GiB unified LPDDR5X (`~242 GB/s` measured DRAM, 32 MB MALL), 16-core /
32-thread Zen 5 (`avx512-vnni`), Ubuntu 24.04, Mesa RADV `Vulkan 1.4.318
(unified)`, `gcc 13.3.0`. Zero Vulkan/ROCm build or link dependencies
(`dlopen("libvulkan.so.1")` + 30 precompiled SPIR-V shaders in
`gpu/shaders_spv.h`, `757,576` bytes, `Glslang Version: 11:16.7.0`).

### Root causes & optimizations implemented

1. **RADV unified-memory WC readback fix & bit-exact INT8 WMMA GEMM
   (`gpu/vk_device.c`, `gpu/shaders/gemm_q8_t2_wmma.comp`):**
   - On RADV unified memory, `host_mt` previously resolved to an uncached
     write-combined heap (`HOST_VISIBLE | HOST_COHERENT` without `HOST_CACHED`),
     making every CPU readback crawl at ~100 MB/s. Preferring `HOST_CACHED` for
     `host_mt` eliminated the readback stall.
   - Added `VK_KHR_cooperative_matrix` (`16x16x16` `int8 -> int32`) GEMM
     (`gemm_q8_t2_wmma.comp`, bit-exact to CPU `ref`, `flags & 32u` `aq_pad128`
     fast path) gated on hardware capability + mathematical exactness probe
     (`pick_wmma`). Hits **`19.79 TMAC/s`** sustained (`16.2–17.7 TMAC/s` in
     real Cohere 2B encoder GEMMs) — a **~6x** jump over scalar `dotPacked4x8`
     Tier 2 (`~3.3 TMAC/s`), with 0 spills and 0 scratch.
   - Also fixed `b_ape_d` scale-buffer sizing in `gpu/vk_parakeet.c` for
     `aq_pad128` (`(ape_elems / 32u) + 16u`).
2. **Full Vulkan Qwen3-ASR + ForcedAligner backend (`gpu/vk_qwen.c`) &
   thread-safe Vulkan Cohere batched decoder (`gpu/vk_cohere.c`):**
   - Ported the entire Qwen3-ASR pipeline (audio encoder, prefill, batched
     decode with `qb=32` INT8 self-KV cache + dynamic Split-K, and
     ForcedAligner) and Cohere batched decoder to Vulkan compute shaders
     (`dec_q8_gemm/qkv/pair.comp`, `dec_embed.comp`, `dec_kv_store.comp`,
     `dec_attn_q8.comp`, `dec_attn_reduce.comp`, `dec_util.comp`,
     `qw_enc_ops.comp`, `qw_enc_attn.comp`, `qw_prefill_attn.comp`), all
     protected by `q_lock` for safe concurrent GPU encoder + GPU decoder
     execution.
   - 256-thread LDS-reusing decode GEMMs (`dec_q8_gemm/qkv/pair.comp`) sustain
     **`212–220 GB/s`** (`88–91%` of `242 GB/s` DRAM ceiling; up to `385 GB/s`
     on MALL-resident weights).
3. **Qwen prefill FP16 WMMA FlashAttention, zero-barrier decode attention &
   split argmax:**
   - Replaced `dec_attn_q8.comp` with a zero-barrier-loop subgroup-shuffle
     kernel (`1.42–1.65x` faster, 84 VGPRs, 0 spills), gated on
     `VK_SUBGROUP_FEATURE_SHUFFLE_BIT` (`c->has_subg_shuffle` via
     `VkPhysicalDeviceVulkan11Properties` in `gpu/vk_min.h`). (Tested and
     rejected `G=2` GQA decode attention: only `0.3–0.6 us` faster at `T=12`
     since MALL caches shared KV, at higher register pressure.)
   - Added `qw_prefill_attn_wmma.comp` (reverse-Y causal `BQ=32xBK=32` FP16
     WMMA FlashAttention with fused `PK_Q8` output, clamped FP16 inputs, and
     spec-valid `stride=16` `sS` broadcast; 0 spills).
   - Added 16-way split argmax (`dec_util.comp` modes `3`/`4`) with identical
     lowest-index tie-breaking for Qwen's 151,936-token vocab.
4. **FP16 WMMA FlashAttention for Cohere & Parakeet encoders:**
   - Pre-climb profiling showed non-WMMA attention took `28.1%` of Parakeet
     Ultra (`1,083 us/layer`), `20.8%` of Cohere Nano (`503 us/layer`), and
     `15.4%` of Cohere 2B (`775 us/layer`), while `cohere_swiglu` on 2B
     (`238 us`) already sat at LPDDR5X bandwidth (`52 MB / 242 GB/s = 215 us`).
   - Added `cohere_attn_wmma.comp` (`BQ=64xBK=32`, 128 threads, specialization
     constant `DK = 96 | 160` via `pipe_create_spec()`, register-resident `Q`,
     fused `PK_Q8` output eliminating `quant_cast`): **`2.57x`** on Nano
     (`532 -> 212 us`, `max_f32_err = 0.00016`) and **`2.74x`** on 2B
     (`813 -> 302 us`), 0 spills.
   - Added `rel_attn_wmma.comp` (`BQ=64xBK=32`, 128 threads, `dk=128`) for
     Parakeet's Transformer-XL relative self-attention using `(Q+bu)*K^T +
(Q+bu)*P^T + (bv-bu)*P^T` with a 10-slice per-subgroup FP16 ring buffer in
     unified `sQP[]` (single 32-row `P` load per `j0`, branchless select,
     bank-conflict-free LDS strides `KVS=136`, `NEW_S=36`, `RING_S=20`, fused
     `PK_Q8` output): **`2.28x`** (`1,192 -> 522.8 us`, `max_f32_err =
0.00026`), 0 spills.
5. **Auto-adoption (`gpu/vk_device.c`):**
   - Promoted `GFX1151` in `k_unified_devs[]` from `PK_VK_U_DIAR` to
     `PK_VK_U_DIAR | PK_VK_U_ASR` (`ref_gmac = 19500.0`), with a defensive
     guard clearing `PK_VK_U_ASR` if a driver lacks verified WMMA (`!pick_wmma`).

### Thermally-paced final benchmarks on `evo1` (2026-12-16)

Long recording — `ch01.wav` (640.5 s = 10.7 min, cold CLI one-shot `-v` wall
time including Vulkan init & weight upload, default auto GPU vs `--cpu` 16t
Zen 5 AVX-512 VNNI):

| Model                         | CPU (16t AVX-512 VNNI) | **Vulkan Auto (`GFX1151`)** |    vs CPU | GPU stages / notes                                               |
| ----------------------------- | ---------------------: | --------------------------: | --------: | ---------------------------------------------------------------- |
| **Parakeet Ultra**            |        1.92 s (333.5x) |         **1.03 s (623.2x)** | **1.86x** | Exact string match vs CPU (`0/2080`, `0.000%` WER)               |
| **Parakeet v2**               |        1.88 s (340.6x) |         **1.01 s (635.8x)** | **1.86x** | `0/2085` (`0.000%` WER, 1 comma diff)                            |
| **Cohere Nano**               |        1.52 s (421.1x) |         **1.06 s (605.7x)** | **1.43x** | 0 real word diffs (6 punct-only)                                 |
| **Cohere 2B**                 |        5.89 s (108.7x) |         **2.72 s (235.2x)** | **2.17x** | `0/2067` (`0.000%` WER, 2 punct diffs)                           |
| **Qwen3-ASR 0.6B --no-align** |         7.32 s (87.5x) |         **3.05 s (210.1x)** | **2.40x** | `enc 0.436, prefill 0.664, tok 1.574 (0.58 ms/tok)`              |
| **Qwen3-ASR 0.6B + FA**       |        12.19 s (52.5x) |         **4.93 s (129.8x)** | **2.47x** | `enc 0.448, prefill 0.685, tok 1.598 (0.59 ms/tok), align 1.635` |
| **Qwen3-ASR 1.7B --no-align** |        13.22 s (48.5x) |         **6.01 s (106.6x)** | **2.20x** | `enc 0.638, prefill 1.522, tok 3.100 (1.15 ms/tok)`              |
| **Qwen3-ASR 1.7B + FA**       |        18.18 s (35.2x) |          **7.96 s (80.5x)** | **2.28x** | `enc 0.682, prefill 1.584, tok 3.056 (1.13 ms/tok), align 1.682` |

Warm steady-state — `tests/data/test.wav` (60.0 s) & `tests/data/conv2.wav`
(60.0 s, `piquito-c bench`, best of 5 / best of 3 for Cohere):

| Model                         |    CPU (`bench`) | **Vulkan Auto (`bench`)** |    vs CPU |
| ----------------------------- | ---------------: | ------------------------: | --------: |
| **Parakeet Ultra**            | 0.160 s (376.0x) |      **0.093 s (644.9x)** | **1.72x** |
| **Parakeet v2**               | 0.163 s (369.1x) |      **0.093 s (645.8x)** | **1.75x** |
| **Cohere Nano**               | 0.172 s (348.4x) |      **0.129 s (465.6x)** | **1.33x** |
| **Cohere 2B**                 | 0.546 s (109.9x) |      **0.342 s (175.6x)** | **1.60x** |
| **Qwen3-ASR 0.6B --no-align** |  0.803 s (74.7x) |      **0.424 s (141.7x)** | **1.89x** |
| **Qwen3-ASR 0.6B + FA**       |  1.183 s (50.7x) |      **0.578 s (103.7x)** | **2.05x** |
| **Qwen3-ASR 1.7B --no-align** |  1.894 s (31.7x) |       **0.986 s (60.9x)** | **1.92x** |
| **Qwen3-ASR 1.7B + FA**       |  2.300 s (26.1x) |       **1.144 s (52.4x)** | **2.01x** |
| **Nemotron 3 Diarization**    | 0.083 s (722.9x) |      **0.072 s (838.3x)** | **1.15x** |

(Note on cold 60 s CLI `-v` runs: for the 2+ GB models, cold weight upload
adds ~0.35–0.75 s once per process — amortized on long recordings or warm
library/server sessions. Compared to the pre-WMMA Strix Halo Vulkan baseline on
Parakeet v2 [`0.87x` CPU], Parakeet Ultra/v2 jumped **>2x** to `1.72–1.86x`
faster than 16-core Zen 5 AVX-512 VNNI.)

### Verification & parity (2026-12-16)

- **SPIR-V & shader stats:** `python3 gpu/gen_spv.py --check` passed (30
  shaders, 757,576 bytes); `RADV_DEBUG=shaderstats` verified **0 scratch bytes**
  and **0 spilled VGPRs/SGPRs** across all 30 shaders.
- **Unit & cross-vendor checks:** `tests/vkcheck` passed **157/157** on both
  AMD Strix Halo (`RADV GFX1151`) and NVIDIA GB10 (`Blackwell Vulkan 1.4.312`);
  `sh tests/check-c.sh` passed 100% on `evo1` (including 10/10 default GPU
  determinism, 3/3 `--gpu`, 15-point `PKTITO_GPU_STALL`, `lostcheck` on
  Parakeet v2 & Cohere Nano, `PKTITO_GPU_CHECK=1`, pipe parity) and on Apple
  Silicon macOS (`CUDA=0 VULKAN=0`).
- **Qwen, Cohere 2B, Parakeet Ultra & Diarizer checks on `evo1`:** 3/3
  byte-identical `--json` determinism, exact file-vs-pipe parity, `--cpu` vs
  `PKTITO_GPU=0` bit-exactness, `tests/gpucheck`, `tests/holdcheck --gpu`
  (diarizer turn edges within `0.05 s`), `tests/lostcheck` on Qwen 0.6B, and
  12-point `PKTITO_GPU_STALL` on Qwen 0.6B all passed.
- **Sanitizers (with `-DPK_VULKAN` active on `evo1`):** ASan+UBSan (`vkcheck` +
  Parakeet Ultra + Cohere Nano + Qwen 0.6B+FA + Nemotron Diarizer) passed with
  **0 errors**; TSan across all 4 models (including concurrent GPU encoder +
  decoder threads; suppressing only uninstrumented `libvulkan_radeon.so`
  internal disk-cache worker) passed with **0 races**. `./scripts/fmt.sh
--check` passed cleanly.

### Windows AMDVLK portability fixes & Radeon 780M / 880M benchmarks (2026-12-16)

Testing native Windows UCRT64 builds (`GCC 16.2.0`) on two 12-CU RDNA 3/3.5
laptops uncovered two real Windows AMD Vulkan (`AMDVLK` / `LLPC`) bugs that
Linux RADV and NVIDIA Blackwell tolerated:

1. **16-byte aligned `coopMatLoad` LDS strides (`VUID-RuntimeSpirv-OpCooperativeMatrixLoadKHR-08986`):**
   - `AMDVLK` lowers `coopMatLoad` from LDS to 16-byte-aligned `ds_read_b128`
     and silently truncates misaligned offsets, causing `gemm_q8_t2_wmma`
     (`stride = 9` uint32 = 36 B -> 3,840/4,096 diffs, matching only rows/cols
     mod 4) and all three FP16 WMMA attention shaders (`sP` `stride = 36` f16 =
     72 B) to corrupt outputs.
   - Aligned `shW`/`shA_edge` stride `9u -> 12u` (48 B) in
     `gemm_q8_t2_wmma.comp` and `sP` stride `36u -> 40u` (80 B) in
     `qw_prefill_attn_wmma.comp`, `cohere_attn_wmma.comp`, and
     `rel_attn_wmma.comp` (`757,560` B total SPIR-V, still 0 scratch / 0 spills
     on RADV; `Parakeet Ultra` on `evo1` nudged `0.093 -> 0.090 s`, `668.4x`).
   - Result: `vkcheck.exe` went from 19 WMMA failures to **157/157 ok** on both
     Windows 11 AMD drivers (`Radeon 780M` Vulkan `1.4.349` and `Radeon 880M`
     Vulkan `1.3.302`).
2. **Large-heap `mem_types()` selection on Windows WDDM iGPUs (`gpu/vk_device.c`):**
   - Windows AMD iGPUs expose `mt[2]` (`DEVICE_LOCAL | HOST_VISIBLE |
HOST_COHERENT`) as only a **256 MB BAR aperture**, while exposing 16–32 GB
     in `mt[0]` (`DEVICE_LOCAL`, `lenny` 32.4 GB UMA) or `mt[1]`/`mt[3]`
     (shared WDDM GART, `vivobook` 15.9 GB with 256 MB BIOS UMA). Requiring
     `dev_mt`'s heap to be `>= max_heap / 2` avoids the 256 MB trap and prefers
     non-snooped WC GART (`mt[1]`) over CPU-cached snooped GART (`mt[3]`) when
     BIOS UMA is tiny (+10–14% on `vivobook`).

Windows 11 benchmarks (`PKTITO_GPU_TIER=2 --gpu` with bit-exact INT8 WMMA +
FP16 WMMA FlashAttention vs `--cpu`, both laptops on AC, Balanced power plan):

| Host (GPU / Driver / RAM)                                                                                 | Model & Clip                             | CPU (`avx512-vnni`) | **Vulkan T2 WMMA (`--gpu`)** |    vs CPU |
| --------------------------------------------------------------------------------------------------------- | ---------------------------------------- | ------------------: | ---------------------------: | --------: |
| **`lenny`** (8c Zen 4 8840HS / **Radeon 780M** 12 CU, `1.4.349`, 64 GB DDR5-5600, 32 GB UMA)              | Parakeet v2 `test.wav` (60 s `bench`)    |    0.464 s (129.2x) |         **0.219 s (274.5x)** | **2.12x** |
|                                                                                                           | Cohere Nano `test.wav` (60 s `bench`)    |    0.448 s (134.0x) |         **0.312 s (192.5x)** | **1.44x** |
|                                                                                                           | Parakeet v2 `ch01.wav` (640.5 s `-v`)    |     5.67 s (113.0x) |          **2.69 s (238.1x)** | **2.11x** |
|                                                                                                           | Cohere Nano `ch01.wav` (640.5 s `-v`)    |     5.00 s (128.2x) |          **2.57 s (248.8x)** | **1.95x** |
| **`vivobook`** (10c Zen 5/5c AI 9 365 / **Radeon 880M** 12 CU, `1.3.302`, 32 GB LPDDR5X-7500, 256 MB UMA) | Parakeet v2 `test.wav` (60 s `bench`)    |    0.404 s (148.5x) |         **0.334 s (179.5x)** | **1.21x** |
|                                                                                                           | Cohere Nano `test.wav` (60 s `bench`)    |    0.381 s (157.5x) |             0.453 s (132.4x) |     0.84x |
|                                                                                                           | Cohere 2B `test.wav` (60 s `bench`)      |     1.390 s (43.2x) |              1.505 s (39.9x) |     0.92x |
|                                                                                                           | Parakeet Ultra `ch01.wav` (640.5 s `-v`) |     5.00 s (128.0x) |          **3.93 s (162.8x)** | **1.27x** |
|                                                                                                           | Cohere Nano `ch01.wav` (640.5 s `-v`)    |     3.72 s (172.0x) |              3.73 s (171.5x) |     1.00x |
|                                                                                                           | Cohere 2B `ch01.wav` (640.5 s `-v`)      |     15.39 s (41.6x) |          **13.66 s (46.9x)** | **1.13x** |

(Before WMMA, `CLIMB.md` measured `vivobook` 880M at `0.542 s` on `test.wav`
Parakeet -> now **`0.334 s`**, **1.62x** faster. Both 780M and 880M stay
declined under auto-adoption for now because their `4096x1024` probe ratios sit
at `0.9–1.3x < 1.50x`, and `vivobook`'s 256 MB BIOS UMA + older `1.3.302` OEM
driver + tighter thin-and-light TDP keep its 880M ~1.5x slower than `lenny`'s
780M despite faster LPDDR5X-7500.)

- **UEFI UMA A/B experiment on `vivobook` (256 MB -> 4 GB UMA, `vk_device.c`
  BAR floor capped at 1 GiB so 3,840 MB `DEVICE_LOCAL` `mt[0]` is chosen over
  14.1 GB GART `mt[1]`):** raising UEFI UMA from 256 MB to 4 GB improved every
  GPU workload by **+5–20%** (`Parakeet v2` `test.wav` `0.380 -> 0.317 s`,
  `189.3x` / `1.29x` CPU; `Cohere 2B` `test.wav` `1.571 -> 1.327 s`, flipping
  faster than CPU `1.373 s` with decode dropping `2.08 -> 1.37 ms/tok`;
  `Parakeet Ultra` `ch01.wav` `3.85 -> 3.67 s`, `174.4x` / `1.57x` CPU;
  `Cohere 2B` `ch01.wav` `14.87 -> 12.82 s`, `50.0x` / `1.20x` CPU). Short
  45 ms GEMM probe matched `lenny` (`2,139` vs `2,137 GMAC/s`), isolating the
  remaining ~1.4x sustained gap on `vivobook` to its older `1.3.302` OEM driver
  and thinner chassis TDP envelope rather than UMA alone.
- **AMD Adrenalin 26.11.2 (`32.0.32029.2010`, Vulkan `1.4.359`, `2026-11-17`)
  update on `vivobook` (keeping 4 GB UMA, identical `--cpu` anchor):**
  `vkcheck.exe` passed **157/157 ok**; INT8 WMMA GEMM probe jumped **+81%**
  (`2,139 -> 3,865 GMAC/s`, `1.6–1.9x` CPU, automatically adopting the
  diarizer!), and every ASR workload jumped another **+20–45%** — overtaking
  `lenny`'s 780M: `Parakeet v2` `test.wav` `0.317 -> 0.218 s` (**`274.8x`**,
  **`1.83x` CPU**, **`2.49x` faster** than pre-WMMA `CLIMB.md` `0.542 s`),
  `Cohere Nano` `test.wav` `0.432 -> 0.361 s` (encoder `0.210 -> 0.142 s`),
  `Cohere 2B` `test.wav` `1.327 -> 1.055 s` (**`56.9x`**, **`1.43x` CPU**,
  encoder `0.996 -> 0.714 s`), `Parakeet Ultra` `ch01.wav` `3.67 -> 2.55 s`
  (**`251.6x`**, **`2.25x` CPU**), `Cohere Nano` `ch01.wav` `3.50 -> 2.77 s`
  (**`231.6x`**, **`1.29x` CPU**), `Cohere 2B` `ch01.wav` `12.82 -> 10.95 s`
  (**`58.5x`**, **`1.33x` CPU**).
- **Qwen3-ASR 0.6B / 1.7B + ForcedAligner 0.6B on `vivobook` (Radeon 880M,
  4 GB UMA, Adrenalin 26.11.2 `1.4.359`):** all combinations including
  **1.7B + FA simultaneously** fit in the 3,840 MB `DEVICE_LOCAL` UMA heap and
  achieved **EXACT MATCH (0 line diffs vs CPU)** on `test.wav`:
  - `test.wav` (60 s warm `bench`): `0.6B --no-align` `1.613 -> 1.021 s`
    (**`58.8x`**, **`1.58x` CPU**); `0.6B + FA` `2.404 -> 1.423 s`
    (**`42.2x`**, **`1.69x` CPU**); `1.7B --no-align` `3.837 -> 2.383 s`
    (**`25.2x`**, **`1.61x` CPU**); `1.7B + FA` `4.623 -> 2.761 s`
    (**`21.7x`**, **`1.67x` CPU**).
  - `ch01.wav` (640.5 s cold `-v`): `0.6B --no-align` `15.58 -> 7.55 s`
    (**`84.8x`**, **`2.06x` CPU**, `1.37 ms/tok`); `0.6B + FA`
    `26.34 -> 12.13 s` (**`52.8x`**, **`2.17x` CPU**); `1.7B --no-align`
    `29.51 -> 13.50 s` (**`47.5x`**, **`2.19x` CPU**, `2.65 ms/tok`);
    `1.7B + FA` `42.38 -> 18.48 s` (**`34.7x`**, **`2.29x` CPU**, align
    `11.28 -> 4.55 s`).
- **Qwen3-ASR 0.6B / 1.7B + ForcedAligner 0.6B on `lenny` (8c Zen 4 8840HS /
  Radeon 780M 12 CU, 64 GB DDR5-5600, 32 GB UMA, Vulkan `1.4.359`, probe up to
  `3,003 GMAC/s`):** **EXACT MATCH (0 line diffs vs CPU)** on `test.wav`:
  - `test.wav` (60 s warm `bench`): `0.6B --no-align` `1.791 -> 1.012 s`
    (**`59.3x`**, **`1.77x` CPU**); `0.6B + FA` `2.828 -> 1.381 s`
    (**`43.4x`**, **`2.05x` CPU**); `1.7B --no-align` `4.160 -> 2.567 s`
    (**`23.4x`**, **`1.62x` CPU**); `1.7B + FA` `5.332 -> 2.920 s`
    (**`20.5x`**, **`1.83x` CPU**).
  - `ch01.wav` (640.5 s cold `-v`): `0.6B --no-align` `16.91 -> 6.99 s`
    (**`91.6x`**, **`2.42x` CPU**, `1.39 ms/tok`); `0.6B + FA`
    `30.46 -> 11.43 s` (**`56.1x`**, **`2.66x` CPU**, align `13.52 -> 4.41 s`);
    `1.7B --no-align` `31.61 -> 14.33 s` (**`44.7x`**, **`2.21x` CPU**,
    `2.95 ms/tok`); `1.7B + FA` `44.66 -> 18.92 s` (**`33.9x`**,
    **`2.36x` CPU**, align `13.58 -> 4.39 s`).
  - **780M vs 880M on identical Vulkan `1.4.359`:** `lenny`'s higher-TDP
    chassis edges out `vivobook` on compute-bound `0.6B` (`6.99` vs `7.55 s`,
    `11.43` vs `12.13 s` with FA), while `vivobook`'s faster LPDDR5X-7500
    beats `lenny`'s DDR5-5600 on bandwidth-bound `1.7B` decode (`7.15` vs
    `7.97 s` tokens -> `13.50` vs `14.33 s` total, `18.48` vs `18.92 s` with
    FA).
- **Gated auto-adoption for `780M` / `880M` (`gpu/vk_device.c`):** added
  `"780M"` (`ref_gmac = 2800`) and `"880M"` (`ref_gmac = 3600`) to
  `k_unified_devs[]` (`PK_VK_U_DIAR | PK_VK_U_ASR`, `PK_VK_TIER_2_Q8_DOT4X8`),
  strictly gated on verified WMMA (`pick_wmma`), Vulkan `1.4+` (`min_api`), and
  `>= 1 GB` UMA (`!small_uma_mb`) — falling back cleanly to CPU with an
  actionable driver/UMA hint when any gate fails. Verified on both `lenny`
  (780M) and `vivobook` (880M): `vkcheck` 157/157, `gpucheck` (auto +
  `PKTITO_GPU=0`), `lostcheck` (Parakeet v2 + Cohere Nano), 3/3 byte-identical
  default auto-GPU `--json` (0 line diffs vs CPU, identical JSON hashes across
  both laptops: `3DEE53E40B2C` Parakeet v2, `9D974584120B` Cohere Nano).

### Radeon 680M (RDNA 2) & generalized unified-GPU auto-adoption (2026-12-16)

Benchmarked **`orbot1`** (Ryzen 7 7735HS, 8c/16t Zen 3+ AVX2-only, 32 GB RAM,
Ubuntu Linux kernel `7.0.0-30-generic`, **AMD Radeon 680M (`RADV REMBRANDT`)**,
12 CU RDNA 2, no WMMA, Vulkan `1.4.354`):

- **`vkcheck`:** **129/129 ok** (`T1=0 T2=1 T3=1`).
- **Probe:** `tier2-q8 (dot4x8, exact)` **`2,134–2,162 GMAC/s`** vs CPU `avx2`
  (`VPMADDUBSW`, 8 threads) **`435–497 GMAC/s`** (**`4.3–4.9x`**); T3 fp16
  `1,550 GMAC/s` (`3.1x`). Because Zen 3+ lacks AVX-512 VNNI, scalar RDNA 2
  `dot4x8` beats the host CPU by **1.57–2.80x** across every ASR model with
  **0 diff lines vs CPU** on `test.wav`:

| Model & Clip                                     | CPU (`avx2`, 8t) | **680M T2 `dot4x8` (`--gpu`)** |    vs CPU |
| ------------------------------------------------ | ---------------: | -----------------------------: | --------: |
| Parakeet Ultra `test.wav` (60 s `bench`)         |  0.891 s (67.3x) |           **0.355 s (169.0x)** | **2.51x** |
| Parakeet Ultra `ch01.wav` (640.5 s `-v`)         |  10.94 s (58.5x) |            **4.35 s (147.1x)** | **2.51x** |
| Cohere Nano `test.wav` (60 s `bench`)            |  0.691 s (86.8x) |           **0.439 s (136.8x)** | **1.57x** |
| Cohere Nano `ch01.wav` (640.5 s `-v`)            |   7.61 s (84.2x) |            **3.46 s (185.1x)** | **2.20x** |
| Qwen 0.6B `--no-align` `test.wav` (60 s `bench`) |  2.404 s (25.0x) |            **1.312 s (45.7x)** | **1.83x** |
| Qwen 0.6B `--no-align` `ch01.wav` (640.5 s `-v`) |  23.73 s (27.0x) |             **9.13 s (70.2x)** | **2.60x** |
| Qwen 0.6B + FA `test.wav` (60 s `bench`)         |  4.114 s (14.6x) |            **1.917 s (31.3x)** | **2.15x** |
| Qwen 0.6B + FA `ch01.wav` (640.5 s `-v`)         |  46.38 s (13.8x) |            **16.57 s (38.7x)** | **2.80x** |

- **Added `"680M"` to `k_unified_devs[]` & generalized unlisted unified-GPU
  auto-adoption (`gpu/vk_device.c`, `gpu/vk_internal.h`, `gpu/cu_device.c`):**
  - Added `PK_VK_U_NEED_WMMA` so `GFX1151`, `880M`, and `780M` explicitly
    require verified WMMA while `"680M"` (`ref_gmac = 2150`, Vulkan `1.4+`,
    `>= 1 GB` UMA) auto-adopts on exact scalar `dot4x8`; added `"X1-"` /
    `"X2-"` (`0x5143`, `flags = 0`) so Snapdragon X1/X2 Adreno keeps its
    zero-timing fast-reject in `pk_vk_asr_never()`.
  - **Generalized unlisted unified GPUs** (no SKU safelisting needed for
    890M, 760M, 860M, 8050S, 8040S, 660M, Steam Deck `VANGOGH`, future RDNA 4,
    Intel Arc 130V/140V/140T, future NVIDIA unified SoCs, or Windows 680M
    drivers reporting generic `"AMD Radeon(TM) Graphics"`): any unlisted modern
    unified GPU (`has_dot || has_coop_f16`, Vulkan `1.4+`, `>= 1 GB` UMA) runs
    the timing probe and auto-adopts ASR + diarizer when either (a) hardware
    matrix cores (`T1 coop_f16` or exact `T2 WMMA`) beat CPU by **`>= 1.50x`**
    (`PK_VK_ADOPT_RATIO_UNIFIED_ASR_MAT`, matching CUDA's
    `PK_CU_ADOPT_RATIO_UNIFIED_ASR = 1.50` for unlisted `sm_80+` unified GPUs)
    or (b) exact scalar `T2 dot4x8` beats CPU by **`>= 2.80x`**
    (`PK_VK_ADOPT_RATIO_UNIFIED_ASR_SCALAR`, clearing Iris Xe / pre-WMMA Strix
    Halo `<= 2.7x` while cleanly adopting RDNA 2 `680M` at `2.9–4.9x` even if
    unlisted, Steam Deck `VANGOGH`, and fast scalar iGPUs). Legacy Tier-3-only
    iGPUs and known slow chips still short-circuit in `pk_vk_asr_never()`
    without device creation or timing. Verified on `orbot1` (listed `"680M"`:
    `vkcheck` 129/129, `gpucheck` auto + `PKTITO_GPU=0`, `lostcheck` Parakeet
    Ultra + Cohere Nano, 3/3 byte-identical auto-GPU `--json` on Parakeet Ultra,
    Cohere Nano, and Qwen 0.6B+FA; also verified simulated unlisted 680M on
    `orbot1` and simulated unlisted `GFX1151` on `evo1`).

### Cohere Vulkan decoder gating & review findings (2026-12-16)

Investigating the Cohere `--gpu` regression reported on Intel Iris Xe
(`qwen-batch-review/REVIEW.md`) revealed a general pipeline-overlap rule rather
than an Intel shader defect:

- **Shader audit on Intel Iris Xe (`storage1`, Mesa 26.2.4 ANV, `INTEL_DEBUG=cs`):**
  every Vulkan shader compiles cleanly with **0 spills:fills** (`dec_q8_gemm`,
  `dec_q8_qkv`, `dec_q8_pair` all `SIMD16`, coalesced `untyped_read:x`,
  hardware `dp4a`).
- **Root cause (serialized queue vs GPU-encode/CPU-decode overlap):** putting
  Cohere's decoder on Vulkan serializes encode and decode on the single Vulkan
  queue (`wall = T_enc + T_gpu_dec`) and waits for `min_batch = B` before
  stepping, whereas keeping the decoder on CPU overlaps GPU encoding with CPU
  decoding (`wall = max(T_enc, T_cpu_dec)`). Across 7 machines, overlapped CPU
  decoding beats the serialized Vulkan decoder on **every compact unified iGPU
  (`< 4000 GMAC/s`)**, on **Cohere Nano's tiny 4-layer decoder even on Strix
  Halo**, and on **short `< 4`-chunk clips of Cohere 2B on Strix Halo**, while
  the Vulkan decoder wins on **discrete GPUs (`RTX A4000 T2`, +21–55%)** and
  **multi-chunk Cohere 2B on Strix Halo (`ch01.wav`, 2.64 vs 2.88 s, +9%)**:

| Machine (GPU / Driver)                                    | Model & Clip                            |        Vulkan Dec ON |    **CPU Overlapped (Fix)** |               Delta |
| --------------------------------------------------------- | --------------------------------------- | -------------------: | --------------------------: | ------------------: |
| **`storage1`** (Iris Xe ADL, ANV `1.4.354`)               | Nano `test.wav` / `ch01.wav`            |     0.637 s / 5.11 s |        **0.479 s / 4.21 s** |     **+33% / +21%** |
|                                                           | 2B `test.wav` / `ch01.wav`              |    1.818 s / 16.24 s |       **1.591 s / 15.03 s** |      **+14% / +8%** |
| **`surface8`** (Iris Xe TGL, Win11 `1.4.323`)             | Nano `test.wav` / 2B `test.wav`         |    0.558 s / 1.690 s |       **0.429 s / 1.438 s** |     **+30% / +18%** |
| **`desktop-9bulfme`** (Core 3 304 Xe3, `0.49x` auto-CPU)  | Nano `test.wav` (`--gpu`)               |              1.729 s |                 **1.491 s** |            **+16%** |
| **`vivobook`** (Radeon 880M, Win11 `1.4.359`, auto-GPU)   | Nano `test.wav` / `ch01.wav`            |     0.312 s / 2.63 s |        **0.273 s / 2.31 s** |     **+14% / +14%** |
|                                                           | 2B `test.wav` / `ch01.wav`              |     0.943 s / 9.45 s |   **0.864 s / 9.02–9.89 s** |       **+9% / +5%** |
| **`lenny`** (Radeon 780M, Win11 `1.4.359`, auto-GPU)      | Nano `ch01.wav`                         |               2.52 s |             **2.30–2.46 s** |            **+10%** |
| **`orbot1`** (Radeon 680M, RADV `1.4.354`, auto-GPU)      | Nano `ch01.wav`                         |               3.47 s |                  **3.35 s** |             **+4%** |
| **`evo1`** (Strix Halo 8060S, RADV `1.4.318`, auto-GPU)   | Nano `test.wav` / `ch01.wav`            |     0.122 s / 0.96 s | **0.114 s / 0.90 s (713x)** |       **+7% / +7%** |
|                                                           | 2B `test.wav` (`n=2 < 4`)               |              0.334 s |        **0.290 s (206.9x)** |            **+15%** |
|                                                           | 2B `ch01.wav` (`n=24 >= 4`, stays ON)   |  **2.64 s (242.5x)** |             2.88 s (222.1x) |         **GPU +9%** |
| **`RTX A4000`** (discrete Vulkan T2, `PKTITO_GPU_CUDA=0`) | Nano `test.wav` / `ch01.wav` (stays ON) | **0.168 s / 1.51 s** |            0.261 s / 1.83 s | **GPU +55% / +21%** |
|                                                           | 2B `test.wav` (stays ON)                |          **0.520 s** |                     0.653 s |        **GPU +26%** |

- **Fix (`gpu/vk_cohere.c`, `core/cohere.c`):** enable the Vulkan Cohere decoder
  only on discrete GPUs (`>= 2x` CPU) or large unified APUs
  (`gpu_gmac >= 4000`) with heavy decoders (`dec_layers > 4`, i.e. Cohere 2B),
  and on unified Vulkan APUs require `n >= 4` chunks before switching off
  CPU-overlapped decode (leaving CUDA and discrete Vulkan unchanged). On
  `storage1`, `ch01.wav` Nano CPU-diff lines also returned from 4 changed lines
  back to base's 1 changed line (`diff -u` count `2`).
- **NVIDIA Vulkan FP16 WMMA attention (`rel_attn_wmma`, `cohere_attn_wmma`)
  distance vs CPU (`PKTITO_GPU_CUDA=0`):**
  - **RTX 5090 (Blackwell, Win11 Vulkan `1.4.351`, `vkcheck` 157/157):**
    Parakeet v2 `ch01.wav` `0.40 s (1,612.3x)` T1 (`2` diff lines / 110, same
    on T2 `0.43 s`); Parakeet v3 `ch01.wav` `0.40 s (1,584.5x)` T1 (**`0` diff
    lines / 114**, same on T2 `0.43 s`).
  - **RTX A4000 (Ampere, Linux Vulkan `1.4.312`, `vkcheck` 157/157):**
    Parakeet Ultra `ch01.wav` `1.22 s (525.6x)` (`3` diff lines / 114);
    Cohere Nano `ch01.wav` `1.82 s (352.2x)` (`2` diff lines / 135);
    Cohere 2B `ch01.wav` `3.96 s (161.9x)` (`5` diff lines / 118).
- **Restored `open_physical_device()` feature comment (`gpu/vk_device.c`):**
  restored the validation-layer explanation citing `gpu/CLIMB.md, 2026-12-12`.
- **Signed Windows verification on App-Control Intel boxes (`Core 3 304` Xe3 &
  `nucboxg5` N97 UHD 24 EU, signed via Azure Trusted Signing):**
  - **`desktop-9bulfme` (Core 3 304, Intel Xe3 2 Xe-cores, Vulkan `1.4.356`):**
    `vkcheck` **129/129 ok**, `gpucheck` ok (auto + `PKTITO_GPU=0`, stays on
    CPU at `276 vs 695 GMAC/s = 0.40x < 1.50x`). Forced `--gpu`: Parakeet v2
    `test.wav` `2.282 s` vs CPU `1.212 s`; Cohere Nano `test.wav` `1.497 s`
    (down from `1.729 s` pre-fix, CPU `0.956 s`); Cohere Nano `ch01.wav`
    `15.71 s` (down from `17.80 s` pre-fix, CPU `9.60 s`), **`0` diff lines vs
    CPU**.
  - **`nucboxg5` (Intel N97 4 E-cores, UHD 24 EU, Vulkan `1.3.224`):**
    `vkcheck` **129/129 ok**, `gpucheck` ok (auto + `PKTITO_GPU=0`, stays on
    CPU at `185 vs 144 GMAC/s = 1.28x < 1.50x`). Forced `--gpu`: Parakeet v2
    `test.wav` `3.499 s (17.2x)` vs CPU `4.170 s (14.4x)` (`1.19x`); Cohere
    Nano `test.wav` `2.351 s (25.5x)` vs CPU `3.099 s (19.4x)` (`1.32x`);
    Cohere Nano `ch01.wav` `24.39 s (26.3x)` vs CPU `33.83 s (18.9x)`
    (`1.39x`), **`0` diff lines vs CPU**. Tightened `best_gate_fail` hint so
    low-ratio scalar iGPUs (`< 2.80x`) don't print a Vulkan 1.4 upgrade hint.

### Intel XMX (`VK_KHR_cooperative_matrix`) shaders on Arc Pro B50 (2026-12-16)

Added native Intel XMX (`8×16×32` INT8 and `8×16×16` FP16 at `subgroupSize=16`)
Vulkan cooperative-matrix shaders targeting Intel Battlemage (`Arc B50`/`B580`/`B60`),
Alchemist (`Arc A`-series), Lunar Lake (`130V`/`140V`), Arrow Lake-H (`140T`), and
Panther Lake, plus fixed a pre-existing SLM WAR race in `dec_kv_store.comp`.

- **Hardware (xeb50):** Intel Arc Pro B50 Graphics (Battlemage G21,
  PCI `8086:e212`, 16 Xe2 cores, 128 XMX engines, 16 GB GDDR6 @ 224 GB/s,
  70 W power cap, `1900 MHz` loaded GT clock), Ubuntu 26.04.1, kernel
  `7.0.0-48-generic`, Mesa `26.2.4` ANV, Vulkan `1.4.354`. Host CPU: 10-thread
  x86-64 AVX2 (`755 GMAC/s` CPU probe).
- **Hard silicon ceiling for bit-exact `PK_Q8` (`qb=32`, `fma`):** 128 SIMD16
  XVEs @ 1.90 GHz must convert `i32 -> f32` and `fma` every 32 K-steps for bit
  exactness vs `backend/ref`, capping bit-exact throughput at ~`41.5 TMAC/s`
  under the 70 W envelope (even though raw XMX `dpas` peak is higher).
- **XMX INT8 GEMM (`gpu/shaders/gemm_q8_t2_xmx.comp`, `4096×1024 T=256`, 0 bit-diffs):**
  - Scalar `dot4x8` baseline (`cb514d3`): `5,500 GMAC/s` (`7.3x` CPU).
  - v1 (`128t`, 8 accum, 71:112 spills:fills): `5,760 GMAC/s`.
  - v2 (`256t`, 4 accum, `0:0` spills, 2 barriers): `14,044 GMAC/s`.
  - Exp A (double-buffered SLM, 1 barrier): `19,253 GMAC/s`.
  - Exp B (`K_STEP=64`, `shW` stride `8u`, abandoned): `19,500 GMAC/s`.
  - Exp C2 (`128×128`, `512t`, `2×2`, abandoned): `18,280 GMAC/s`;
    Exp C5 (`64×128`, `128t`, `2×4`, abandoned): `17,160 GMAC/s`.
  - Exp C3 (`128×128`, `256t` = 16 SIMD16 subgroups `8×2` -> `2×4` tiles of
    `8×16`/sg, `gl_SubgroupID` keeping `shD` subgroup-uniform so ANV emits 1
    scalar `load.slm.d32x16t` into 1 GRF instead of 16-wide vector loads into
    16 GRFs): `23,551 GMAC/s`.
  - Exp C4 (+ pipelined `bm` SLM loads hidden behind `fma`): `28,935 GMAC/s`.
  - **Final C4c (+ staggered prefetch `W4` over cols 0..1 and `Aq4+Ad` over
    cols 2..3 + dual back-to-back `dpas.8x8`, `0:0 spills:fills`):**
    **`31,285–31,596 GMAC/s`** (**`41.3–42.0x` CPU**, **`5.74x`** over scalar
    `dot4x8`, ~76% of the ~41.5 TMAC/s bit-exact XVE ceiling).
- **2-Subgroup Split-D XMX FP16 FlashAttention (`0:0 spills:fills`, zero `sO` SLM reloads):**
  Initial single-subgroup drafts spilled `41:233` to `289:599` on 128-GRF Xe2;
  spilling `o_hi` to SLM (`sO_hi`) cut spills but hurt occupancy and lost to
  scalar on Parakeet/Qwen. Splitting `DK` across 2 SIMD16 subgroups (`sg_d = 0, 1`)
  keeps every FP32 `o` accumulator 100% in registers (`<= 40 GRFs`), halves
  per-subgroup `Q·K^T` and `P·V` work, and achieves `0:0 spills:fills` across
  all 32 compiled shader stages on Mesa `26.2.4` ANV:
  - `gpu/shaders/rel_attn_xmx.comp` (`BQ=32 × BK=32`, `dk=128`, `128t`, `30.7 KB` SLM = 32 waves/core, 2-tile `[sPrev, sNew]` relative window with precomputed `sDv = bv - bu`).
  - `gpu/shaders/cohere_attn_xmx.comp` (`BQ=64 × BK=32`, spec `DK=96/160`, `256t`, `41.2/53.5 KB` SLM = 48/32 waves/core, shared middle `qb=32` block assembly in epilogue).
  - `gpu/shaders/qw_prefill_attn_xmx.comp` (`BQ=32 × BK=32`, `HD=128`, `128t`, `28.0 KB` SLM = 32 waves/core, reverse-Y causal scheduling).
  - `gpu/shaders/qw_enc_attn_xmx.comp` (`BQ=32 × BK=32`, `HD=64`, `128t`, `19.8 KB` SLM = 48 waves/core, windowed bidirectional encoder attention).
- **Runtime & tests (`gpu/vk_device.c`, `gpu/vk_internal.h`, `gpu/vk_parakeet.c`,
  `gpu/vk_qwen.c`, `tests/vkcheck.c`):** XMX detection gated on Vulkan 1.3 +
  `shaderInt8` + `subgroupSizeControl` (`minSubgroupSize <= 16 <= maxSubgroupSize`)
  - `computeFullSubgroups` + `vulkanMemoryModel` (`use_t2_wmma == 2`,
    `"tier2-q8 (xmx, exact)"`); `requiredSubgroupSize = 16` pipeline creation;
    `vkcheck` expanded to `168` checks on XMX (`178` on RDNA 3.5 WMMA, `135` on
    non-XMX Iris Xe) covering `gemm_t2_xmx`, all XMX attention shaders, and
    `qw_enc_attn` / `qw_enc_attn_xmx`.
- **Pre-existing bug fixed (`gpu/shaders/dec_kv_store.comp`):** `--json`
  determinism testing on `xeb50` caught occasional `SKS` scale corruption on
  Cohere and Qwen (invisible on AMD Wave64 where `local_size_x = 64` is a single
  wave, exposed on Intel Xe2 SIMD16 = 4 independent subgroups/WG). Root cause:
  `quant_128_k()` immediately overwrote `s_red[tid]` without a `barrier()` after
  all threads read `s_red[0]` from RMSNorm, letting subgroup 0 clobber `s_red[0]`
  before subgroups 1–3 read it. Adding `barrier();` at the entry of `quant_128_k()`
  made all **28/28** `--json` runs on `wonderland_ch_01.wav` across all 5 models
  byte-identical.
- **Arc Pro B50 final warm wall times (best of 2) & parity vs CPU (`PKTITO_GPU=0`):**

| Model & Clip                                    | CPU (10t AVX2) | Scalar `dot4x8` (`cb514d3`) | **XMX (`tier2-q8 (xmx, exact)`)** | vs Scalar | vs CPU | CPU Parity (`diff`) |
| ----------------------------------------------- | -------------: | --------------------------: | --------------------------------: | --------: | -----: | ------------------: |
| **Parakeet Ultra** `test.wav` (60 s)            |   0.89 s (68x) |                           — |                 **0.53 s (114x)** |         — |  1.68x |         `1/8` comma |
| **Parakeet Ultra** `ch01.wav` (640.5 s)         |  10.03 s (64x) |               2.23 s (287x) |                 **1.89 s (338x)** |      +18% |  5.31x | **`0/114` (exact)** |
| **Cohere Nano** `test.wav` (60 s)               |   0.72 s (84x) |                           — |                 **0.48 s (125x)** |         — |  1.50x |   **`0/9` (exact)** |
| **Cohere Nano** `ch01.wav` (640.5 s)            |   6.45 s (99x) |               2.05 s (312x) |                 **1.82 s (352x)** |      +13% |  3.54x | **`0/135` (exact)** |
| **Cohere 2B** `test.wav` (60 s)                 |   2.76 s (22x) |                           — |                  **1.36 s (44x)** |         — |  2.03x |   **`0/8` (exact)** |
| **Cohere 2B** `ch01.wav` (640.5 s)              |  29.70 s (22x) |                6.57 s (98x) |                 **4.00 s (160x)** |  **+64%** |  7.43x |         `5/118` pnc |
| **Qwen 0.6B `--no-align`** `test.wav` (60 s)    |   2.82 s (21x) |                           — |                  **1.09 s (55x)** |         — |  2.59x |   **`0/9` (exact)** |
| **Qwen 0.6B `--no-align`** `ch01.wav` (640.5 s) |  25.73 s (25x) |               4.88 s (131x) |                 **4.25 s (151x)** |      +15% |  6.05x |      `21/941` words |
| **Qwen 0.6B `+ FA`** `test.wav` (60 s)          |   4.38 s (14x) |                           — |                  **2.04 s (29x)** |         — |  2.15x |   **`0/8` (exact)** |
| **Qwen 0.6B `+ FA`** `ch01.wav` (640.5 s)       |  46.51 s (14x) |                8.88 s (72x) |                  **6.94 s (92x)** |  **+28%** |  6.70x |        `22/132` pnc |

- **Stage / batch highlights on `ch01.wav` (B50 XMX):** Parakeet `B=4` batch
  `150–166 ms`; Cohere Nano `B=4` `85–100 ms`; Cohere 2B `B=4` `272–296 ms`
  (down from `818–860 ms` scalar = `2.95x` faster); Qwen 0.6B+FA stages:
  `enc 0.663 s` (`7.9x` vs CPU `5.22 s`), `prefill 0.668 s` (`10.5x` vs CPU
  `7.00 s`), `tokens 2.144 s` (`0.80 ms/tok`, `6.2x` vs CPU `13.23 s`),
  `align 1.864 s` (`2.13x` vs scalar `3.98 s`, `11.2x` vs CPU `20.85 s`).
- **Qualification & regression checks:**
  - `xeb50` (Arc Pro B50): `vkcheck` **168/168 ok** (`0:0 spills:fills` across
    all 32 compiled stages), `gpucheck` ok (auto + `PKTITO_GPU=0`), `lostcheck`
    ok (Parakeet Ultra, Cohere Nano, Qwen 0.6B), `28/28` byte-identical `--json`
    determinism across all 5 models on `ch01.wav`.
  - `evo1` (AMD Strix Halo Radeon 8060S, RDNA 3.5 WMMA): `vkcheck` **178/178 ok**,
    `gpucheck` ok (`verified unified GPU`, `tier2-q8 (wmma, exact)`), `3/3`
    byte-identical Cohere 2B `--json` on `ch01.wav`.
  - `storage1` (Intel Iris Xe 96 EU ADL GT2, non-XMX): `vkcheck` **135/135 ok**,
    `gpucheck` ok (`rejected` auto, `active` forced on `tier2-q8 (dot4x8, exact)`).
  - macOS: `python3 gpu/gen_spv.py --check` OK (`35 shaders, 996324 bytes,
glslang 11:16.7.0`), `./scripts/fmt.sh --check` OK (`57 files already formatted`),
    clean C11 build.

## 2026-12-16 — qwen-batch rebased onto 1.0 (a note)

The qwen-batch records above, 2026-12-08 to 12-16, and docs/QWEN.md's
tables name the branch's commits as they were before it was rebased onto
main at 20538e5 (libpiquito 1.0.0 and the rename). The same commits on
main, old then new: 82485a3 dfdb0f5, 67a07b4 cc4f8d9, bcd8529 32333df,
7cd1455 12bdb03, af2204c 4087924, 7bf2763 05dee64, f496f87 b5812b0,
f519873 72d0ee0, 1f4b543 20cf1d6, 2420c79 5ef5900, 34d17bb 47b3781,
d8a0fdd 4a290fb, 5a9f4fc 069aa24, 46f604b 7dd532a, c460433 a15356e,
4a0a778 ca16449, b2561ed 58d09e5, fc91b9d 4f3fec7, 41a5821 372e333,
a5e35ae 3911349, 387a7c4 79308db, cb514d3 17209ad, 9889936 2127a97. The
rebase gives them libpiquito's names, and Qwen's u32 tensors type 4,
since 1.0's Cohere files have bfloat16 at 3.

The rebased tip against main, on the same boards the same day, Alice
chapter 1 (10 min), `piquito-c bench`, ABBA:

- The CPU's `--json` for v2, Ultra, Cohere nano and 2B, on test.wav and
  the chapter, is main's bytes on the i9-12900HK (storage1) and the GB10.
- GB10, CUDA by default: Ultra 0.478 and 0.490 s against main's 0.480 and
  0.493; nano 0.760 and 0.770 against 0.848 and 0.839; 2B 1.738 and 1.718
  against 1.863 and 1.844 (gemm_q8_mma.cu's changes). The transcripts are
  main's. cucheck 200/200, vkcheck 167, `make check-c FORCED_GPU=1`, and
  `gen_ptx.py --check` with the header's clang 18.1.3.
- Arc Pro B50 (xeb50, i9-10850K), Vulkan XMX by default: Ultra 1.056 and
  1.056 s against main's 1.768 and 1.776; nano 1.645 and 1.622 against
  1.935 and 1.930; 2B 3.132 and 3.086 against 5.777 and 5.811. Against
  the CPU, 0 of 114, 0 of 135 and 3 of 118 lines differ, the same lines
  run to run. vkcheck 168, check-c.
- Iris Xe (storage1), the CPU by default: `make check-c FORCED_GPU=1`,
  vkcheck 135; the CPU's times main's within the run-to-run spread (Ultra
  on test.wav 0.742 to 0.776 s in both).
- M4 Pro: check-c, check-qwen (the tiny files written again with u32 at
  4), check-sanitize, check-tsan.
- Qwen3-ASR 0.6B with its aligner on the GB10, its files' merges retyped
  to 4: CUDA's transcript of test.wav is the CPU's.

## 2026-12-16 — Intel Iris Xe auto-adoption, generalized Xe tiles, and `pk_fmaf` probe fix

Enabled default Vulkan GPU adoption for Intel Iris Xe (`"Xe Graphics"`,
`PK_VK_U_DIAR | PK_VK_U_ASR`) behind the `Vulkan 1.4+` and `>= 1 GB` UMA gates,
generalized `xe_tile()` across unified Gen12 Iris Xe parts (`1 x 10` on Windows,
`2 x 8` on Linux Mesa ANV, guarded by `!has_xmx_i8`) instead of limiting it to
PCI IDs `0x9a49` / `0x46a6`, and switched `probe_tier()` in `gpu/vk_device.c`
from `fmaf()` to `pk_fmaf()` (matching `gpu/cu_device.c`) so MSVCRT MinGW-w64
builds report `exact_t2 = 1` instead of losing exactness to double-rounded libm
`fmaf()`.

Although Vulkan startup time does not pay off for very short files, most files
are long enough where the 1.4–2.3× speedup matters, so it was decided to default
to the GPU on Vulkan 1.4+ Iris Xe drivers. Table-listing keeps the choice
deterministic rather than jittering across the timed probe threshold (the
diarizer also gains 1.06–1.09×).

### Verification (`piquito-c bench`, auto default vs `--cpu`, 3× `--json` determinism)

| Machine / Driver                                      | Clip / Model               | CPU Time |  **Auto-GPU Time** |   Speedup | 3× Stable | CPU Text Distance                        |
| ----------------------------------------------------- | -------------------------- | -------: | -----------------: | --------: | --------- | ---------------------------------------- |
| **i9-12900HK** (Iris Xe ADL `0x46a6`, Mesa `1.4.354`) | `ch01.wav` Ultra           |  8.361 s | **5.554 s (115×)** | **1.51×** | 3/3 exact | 0 / 114 lines                            |
|                                                       | `ch01.wav` Cohere nano     |  5.903 s | **4.102 s (156×)** | **1.44×** | 3/3 exact | 1 / 135 lines                            |
|                                                       | `ch01.wav` Cohere 2B       | 25.517 s | **14.853 s (43×)** | **1.72×** | 3/3 exact | 0 word diffs (2 punctuation marks / 118) |
|                                                       | `ch01.wav` Diarizer (`-v`) |   3.99 s |  **3.67 s (174×)** | **1.09×** | —         | `check-c` 3/3 within 0.05 s              |
| **i7-1185G7** (Iris Xe TGL `0x9a49`, Win11 `1.4.323`) | `test.wav` Ultra           |  0.903 s | **0.581 s (103×)** | **1.55×** | 3/3 exact | 0 / 8 lines                              |
|                                                       | `test.wav` Cohere nano     |  0.692 s | **0.435 s (138×)** | **1.59×** | 3/3 exact | 0 / 9 lines                              |
|                                                       | `test.wav` Cohere 2B       |  2.797 s |  **1.451 s (41×)** | **1.93×** | 3/3 exact | 0 / 8 lines                              |
|                                                       | `ch01.wav` Ultra           | 10.727 s |  **6.513 s (98×)** | **1.65×** | 3/3 exact | 0 word diffs (2 punctuation marks / 114) |
|                                                       | `ch01.wav` Cohere nano     |  7.961 s | **4.114 s (156×)** | **1.94×** | 3/3 exact | 0 / 135 lines                            |
|                                                       | `ch01.wav` Cohere 2B       | 34.149 s | **14.621 s (44×)** | **2.34×** | 3/3 exact | 0 word diffs (2 punctuation marks / 118) |

- **i9-12900HK (Linux, Mesa `1.4.354`):** `vkcheck` **135/135 ok**, `gpucheck`
  ok (auto `active (asr 1, diar 1)` + `PIQUITO_GPU=0`), `lostcheck` ok, full
  `make VULKAN=1 CUDA=1 check-c` passed (including default auto-GPU 10/10,
  Cohere nano 3/3, diarizer 3/3, GPU `holdcheck` 9/9).
- **i7-1185G7 (Windows 11, Intel `32.0.101.7085`, Vulkan `1.4.323`):** `vkcheck`
  **135/135 ok**, `gpucheck` ok (auto `active (asr 1, diar 1)` +
  `PIQUITO_GPU=0`), `lostcheck` ok, reports `tier2-q8 (dot4x8, exact)` even on
  MinGW-w64 MSVCRT builds.
- **Regression matrix (no unintended adoption / no XMX regression):**
  - **i7-12800H + RTX 3060 Laptop (Windows 11, old Intel `30.0.101.1298` Vulkan
    `1.2.201`):** default picks RTX 3060 CUDA (`9.7×`), Vulkan auto picks RTX
    3060 (`2.8×`), pinned to old Iris Xe (`PIQUITO_GPU_CUDA=0 PIQUITO_GPU_DEV=1`)
    cleanly stays on CPU (`0.22× < 1.50×`, `gpucheck` ok).
  - **Intel Arc Pro B50 (Linux, Mesa `1.4.354` XMX):** `vkcheck` **168/168 ok**,
    `gpucheck` ok (`tier2-q8 (xmx, exact)`, `42.0×`).
  - **Intel N97 UHD 24 EU (Windows 11, `1.3.224`, signed):** stays on CPU
    (`1.30× < 1.50×`, `gpucheck` ok).
  - **Intel Core 3 304 Xe3 2 Xe-cores (Windows 11, `1.4.356`, signed):** stays
    on CPU (`0.48× < 1.50×`, `gpucheck` ok).
  - **macOS M4 Pro:** `python3 gpu/gen_spv.py --check`, `./scripts/fmt.sh --check`,
    `make check-c`, and `make check-qwen` all pass.

### Intel Arc 140V (Lunar Lake) listed: the race read 1.5x, whole files 2-3x (2026-12-20)

`k13`: a GMKtec NucBox K13, Core Ultra 7 256V (four Lion Cove and four
Skymont low-power cores, no hyperthreading, 16 GB LPDDR5X on the package),
Arc 140V (eight Xe2 cores), Windows 11 Pro 26300, Intel `32.0.101.9261`,
Vulkan `1.4.364`. libpiquito 976f569 (feat/speed-probe; `gpu/` as main's),
llvm-mingw clang 23.1.4, built on the 9950X.

- **`vkcheck`:** **197/197 ok** (`T1=0 T2=1 T3=1`).
- **The race:** `tier2-q8 (dot4x8, exact)` at `2,165-2,407 GMAC/s` against
  the CPU's (`avx2-vnni`, 8 threads) `1,380-1,582 GMAC/s`, **1.4-1.7x**. As
  an unlisted unified GPU on scalar `dot4x8` it needs 2.80x for the
  recognizers, so `auto` gave it the diarizer and kept them on the CPU. The
  2026-12-16 entry above counted the Arc 130V/140V among the GPUs that
  adopt unlisted; the 140V does not.
- **Whole files, `--cpu` against `--gpu`** (`ch01.wav`, 640.5 s; `bench`'s
  best of 5, or of 3 for Cohere; three rounds, the 2B two):

| Model  |        CPU |          GPU |  GPU/CPU |
| ------ | ---------: | -----------: | -------: |
| Ultra  | 62.4-63.0x | 154.7-174.1x | 2.5-2.8x |
| GigaAM | 34.6-34.9x |   80.9-83.1x | 2.3-2.4x |
| nano   | 82.4-87.7x | 167.4-174.5x | 1.9-2.1x |
| 2B     | 19.2-20.1x |   54.4-57.3x | 2.7-3.0x |

On the 60 s `test.wav`, `bench` gave Ultra 62.0-67.7x against
145.4-148.9x and nano 76.6-78.8x against 158.4-173.2x; a whole run with
the driver's start (PowerShell's `Measure-Command`, Ultra) took 1.21 s on
the CPU and 1.19 s on the GPU, so a minute is about where it breaks even.

- **The CPU's distance** (`ch01.wav`, `--json`, `--cpu` against `--gpu`):
  Ultra the same 2,193 words, 32 of them a frame earlier or later; nano the
  same 2,187, 36 moved; the 2B the same 2,184, 57 moved; GigaAM 7 of 2,178
  words (0.32%: "Earth." for "earth.", "hand in hand" for "hand-in-hand",
  "key" for "quay").
- **Why the race misjudges it:** a short timing runs a Lunar Lake CPU at its
  burst; a whole file runs it at what it sustains. `piquito-c probe`, which
  times the CPU's kernels for 50 ms the same way, put Ultra at 89x where
  the chapter ran at 63x. The GPU's timing holds up over a file. The rule's
  2.80x was set where AMD's AVX2-only CPUs read low and their GPUs high (the
  680M's race 4.3-4.9x for 2.5x on files), the opposite error.
- **Kept:** `"140V"` in `k_unified_devs[]` with the recognizers and the
  diarizer, Vulkan 1.4+ and 1 GB of UMA, as Iris Xe is listed, and `"130V"`
  beside it (seven of the 140V's eight Xe cores, a slower CPU of the same
  kind; not measured). Arrow Lake's 130T/140T (Xe-LPG+) are not listed.
- **XMX is slower here:** the 140V's driver offers the 8x16x32 int8
  matrices, and the race had already chosen `dot4x8` over them. Listed, the
  140V skipped the race, and the listed path takes a matrix GEMM wherever
  one passes its sanity check: `tier2-q8 (xmx, exact)` ran Ultra at 84.4x,
  GigaAM 51.5x, nano 125.9x and the 2B 35.5x, about half of `dot4x8` (the
  same bytes as `dot4x8`'s, three runs alike). `PK_VK_U_SCALAR` marks an
  entry whose verified tier 2 is `dot4x8`, and the listed path then takes no
  matrix GEMM; the 140V and 130V carry it. The Arc Pro B50, a discrete Xe2,
  still wins on XMX (`42.0x`, above).
- **Verified, b4adc78 on `k13`:** `vkcheck` 197/197, `gpucheck` ok (auto
  `active (asr 1, diar 1)`, and off with `PIQUITO_GPU=0`), `lostcheck` ok
  for Ultra and nano. The default, no flag, runs `tier2-q8 (dot4x8, exact);
verified unified GPU`: Ultra 139.5-148.0x, GigaAM 72.9-76.2x, nano
  176.1-184.0x, the 2B 56.2-57.5x (two rounds), three `--json` runs of each
  alike and the same bytes as `--gpu` before the entry. With no race to run,
  a whole run of the 60 s `test.wav` (Ultra) took 0.92 s, where the CPU
  took 1.21 s.

### Haas-ja-v1.5 GPU support & 1-warp TF32 Tensor-Core `rel_attn_tf32_dk128` on CUDA (2026-12-22, hypothesis)

Haas-ja-v1.5 (`haas-tdt`) shares Parakeet TDT's 24-layer FastConformer encoder
(`d_model = 1024, n_heads = 8, dk = 128, conv_kernel = 9`), with
`xscaling = sqrt(d_model) = 32` folded offline into `sub.out.{w,b}`, paired
with a 2-layer KDA recurrent prediction network. While Vulkan already accelerates
`dk = 128` Transformer-XL relative attention on FP16 matrix cores
(`rel_attn_wmma`, `rel_attn_xmx`) and CUDA already accelerates Cohere (`dk = 96,
128`) and Qwen (`dk = 64, 128`) attention on 1-warp TF32 Tensor Cores
(`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`), CUDA's Conformer
encoder (`gpu/cu_parakeet.c`) still dispatches scalar FP32 `rel_attn`
(`enc_attn.cu`, 128 threads, `f4_dot`, loading 63 rows of `P` per 32 keys).

**Hypothesis:**

1. Enable `haas-tdt` across CUDA and Vulkan (`gpu/cu_parakeet.c`,
   `gpu/vk_parakeet.c`, tightening `model_supported` so non-Conformer families
   `embedder, co, qw, ga` are rejected cleanly while both `parakeet-tdt` and
   `haas-tdt` run batched `B <= 4` GPU Conformer encoding overlapped with
   4-worker CPU decoding in `core/asr.c`).
2. Add a 1-warp (`32` threads, zero `bar.sync`, `19.0 KB` shared memory) TF32
   Tensor-Core kernel `rel_attn_tf32_dk128` (`BQ = 16 x BK = 16`) in
   `gpu/cuda/gemm_q8_mma.cu`:
   - Holds `(Q + bu) * (scale * log2e)` in 64 TF32 registers (`q[16][4]`),
     `O[16x128]` in 64 FP32 registers (`o[16][4]`), and `(bv - bu) * (scale *
log2e)` in 4 FP32 registers (`dv0..3`), matching `cohere_attn_tf32_dk128`'s
     zero-spill register footprint.
   - Uses `(Q + bu).K^T + (Q + bv).P^T = (Q + bu).K^T + (Q + bu).P^T +
(bv - bu).P^T` with a 2-slot ping-pong `sQP[2][16][20]` table in shared
     memory: because `p_base(j0 + 16) = p_base(j0) + 16`, each `BK = 16` step
     loads only **one** 16-row tile of `P` via `cp.async.cg`, evaluates
     `(Q + bu).P^T` on TF32 Tensor Cores + `(bv - bu).P^T` via warp butterfly,
     and reuses that slot as the low half of the next `j0` step with zero copy.
   - Fuses `PK_Q8` (`qb = 32`) output quantization in the epilogue.
3. Also measure whether `B = 4` CUDA Graph Conformer encoding + 4-worker
   overlapped NEON CPU KDA decoding on DGX Spark GB10 saturates the pipeline
   (`T_cpu_dec` hidden behind `T_gpu_enc` or vice versa) before adding any
   separate GPU KDA kernel.

**Predict:**

- `tests/cucheck` passes `rel_attn_tf32_dk128` (`B = 2, T = 105/67`) within
  `5e-4` of FP32 reference, including fused `PK_Q8` epilogue parity.
- On DGX Spark GB10 (`sm_121`), `rel_attn_tf32_dk128` reduces Conformer encoder
  batch latency on both `haas-ja-v1.5.pkf` and `parakeet-tdt-0.6b-v2.pkf`
  (`PIQUITO_GPU_PROFILE=1`, `PIQUITO_CU_SCALAR_ATTN=1` vs `0`), while keeping
  `PIQUITO_GPU_CHECK=1` cosine parity `> 0.9999` and the Japanese error rate
  unchanged.

### Haas-ja-v1.5 GPU support & 1-warp TF32 `rel_attn_tf32_dk128` (2026-12-22, result: GPU support kept; `rel_attn_tf32_dk128` rejected)

#### 1. CUDA & Vulkan `haas-tdt` Support (`gpu/cu_parakeet.c`, `gpu/vk_parakeet.c` — KEPT)

Tightened `asr_model_supported` (`gpu/cu_parakeet.c`) and `model_supported`
(`gpu/vk_parakeet.c`) to reject `m->embedder || m->co || m->qwen || m->ga` while
accepting both `parakeet-tdt` and `haas-tdt` (whose `xscaling = sqrt(1024) = 32`
is folded offline into `sub.out.{w,b}`). `core/asr.c`'s `gpu_chunks` propagates
`a->ask.style` (`PK_STYLE_VERBATIM` / `PK_STYLE_CLEAN`) to all four overlapped
CPU KDA decoder workers (`a->gpu_dec[0..3]`).

- **DGX Spark GB10 (`sm_121`, CUDA 13.0 & Vulkan 1.4.312):**
  - `tests/cucheck`: **228/228 ok**; `tests/vkcheck`: **196/196 ok**;
    `tests/gpucheck models/haas-ja-v1.5.pkf`: **ok** (`active`).
  - `PIQUITO_GPU_CHECK=1` on `ja_bench60.wav` (3 chunks):
    - CUDA (`tier1-q8-tc`): mean cosine **`0.999960–0.999966`**, worst
      **`0.999845`**, `0 not finite`.
    - Vulkan (`tier1-w8a16 coop_matrix`): mean cosine **`0.999944–0.999953`**,
      worst **`0.999812`**, `0 not finite`.
- **Intel Arc Pro B50 (`xeb50`, Battlemage G21 discrete Xe2 + `i9-10850K` 10c AVX2, Mesa Vulkan `1.4.354`):**
  - Full `tests/check-c.sh`: **ok** (`rc = 0`, including `lostcheck` 4× GPU loss/recovery);
    `tests/kcheck`: **3,502/3,502 `ref`'s bits** (`avx2`); `tests/vkcheck`:
    **197/197 ok**; `tests/gpucheck models/haas-ja-v1.5.pkf`: **ok** (`auto: active`,
    `tier2-q8 (xmx, exact)`, `GPU 31,434 vs CPU 751 GMAC/s = 41.8x`).
  - `PIQUITO_GPU_CHECK=1` on `ja_bench60.wav`: mean cosine **`0.999954–0.999965`**,
    worst **`0.999821`**, max `|diff| 0.04722`, `0 not finite`.
  - Determinism & parity: `auto`, `--gpu` (`B=4`), and `PIQUITO_GPU_BATCH=1 --gpu`
    produced raw `--json` SHA-256 **`8356ef01b62ce870`** (identical byte-for-byte
    tokens and timestamps to `--cpu` `ref`); `--clean` `B=4` == `B=1`
    (`dca36cbe83b83790`).
  - `PIQUITO_GPU_PROFILE=1` on `ja_long600.wav`: steady-state `B=4` XMX batches
    run in **`151.63–165.23 ms` (`37.91–41.31 ms/chunk`)** while 4 AVX2 CPU
    workers decode KDA-TDT in parallel behind the next GPU batch.
- **Core i9-12900HK (`Intel Iris Xe ADL GT2`, Mesa Vulkan `1.4.354`):**
  - `tests/vkcheck`: **164/164 ok**; `tests/gpucheck models/haas-ja-v1.5.pkf`:
    **ok** (`active`, `tier2-q8 (dot4x8, exact)`).
  - `PIQUITO_GPU_CHECK=1` on `ja_bench60.wav`: mean cosine
    **`0.999954–0.999965`**, worst **`0.999847`**, `0 not finite`.

| Board                     | Backend / Tier                                            | Clip                     |   CPU Time (xRT) |                              GPU Time (xRT) |         GPU / CPU |
| ------------------------- | --------------------------------------------------------- | ------------------------ | ---------------: | ------------------------------------------: | ----------------: |
| **DGX Spark GB10**        | CUDA `tier1-q8-tc` (`B=4` CUDA Graph)                     | `ja_bench60.wav` (60 s)  | 0.262 s (228.8x) |                      **0.051 s (1,175.8x)** |         **5.14x** |
| **DGX Spark GB10**        | CUDA `tier1-q8-tc` (`B=4`, `-v` w/ VAD)                   | `ja_long600.wav` (600 s) |  2.64 s (227.3x) |                         **0.61 s (978.1x)** |         **4.30x** |
| **DGX Spark GB10**        | Vulkan `tier1-w8a16` (`coop_matrix`, `B=4`)               | `ja_bench60.wav` (60 s)  | 0.262 s (228.8x) |                        **0.081 s (743.1x)** |         **3.25x** |
| **Arc Pro B50 (`xeb50`)** | Vulkan `tier2-q8` (`xmx, exact`, `auto`, `B=4`)           | `ja_bench60.wav` (60 s)  |  0.784 s (76.5x) |                        **0.111 s (539.8x)** |         **7.06x** |
| **Arc Pro B50 (`xeb50`)** | Vulkan `tier2-q8` (`xmx, exact`, `auto` / `--gpu`, `B=4`) | `ja_long600.wav` (600 s) |  8.462 s (70.9x) | **1.027 s (584.4x)** / **1.013 s (592.1x)** | **8.24x / 8.35x** |
| **i9-12900HK**            | Vulkan `tier2-q8` (Iris Xe `dot4x8`, `B=1`)               | `ja_bench60.wav` (60 s)  |  0.754 s (79.6x) |                        **0.537 s (111.8x)** |         **1.40x** |

On `ja_long600.wav` (10 min, 23 chunks), `PIQUITO_GPU_PROFILE=1` on GB10 CUDA
shows steady-state `B=4` Conformer CUDA Graph batches taking **`67.23–67.61 ms`
(`16.81 ms/chunk`)**, while 4-worker parallel NEON CPU KDA decoding
(`7.4–7.8 us/step`, ~520 emitted tokens per 4-chunk batch) finishes in ~18–22 ms
and is **100% hidden** behind the next GPU Conformer batch. Moving sequential
per-token KDA recurrence onto the single GPU stream would serialize decode
behind encode (matching 2026-12-16's Parakeet LSTM finding), so the overlapped
`B=4` GPU Conformer + 4-worker CPU KDA pipeline is kept as optimal.

#### 2. 1-Warp `BQ=16 x BK=16` TF32 `rel_attn_tf32_dk128` (`gpu/cuda/gemm_q8_mma.cu` — REJECTED & REVERTED)

Built `rel_attn_tf32_dk128` and verified mathematical correctness (`cucheck`
229/229 ok, max abs diff `1.7e-4 < 5e-4`, fused `PK_Q8` epilogue `0` scale diffs
and max q diff `1`). Note: an initial A/B using `pk_env_on("PIQUITO_CU_SCALAR_ATTN")`
was confounded because unregistered `PIQUITO_*` names return `0` in `core/env.c`;
re-tested cleanly with `getenv("PK_SCALAR")` in interleaved ABBA rounds on GB10:

- **`ja_bench60.wav` (`piquito-c bench`, best of 5, 3 interleaved rounds):**
  - Existing 4-warp `BQ=32 x BK=32` full-FP32 `rel_attn` (`enc_attn.cu`):
    **`0.051–0.052 s` (`1,175.8x RT`)**
  - 1-warp `BQ=16 x BK=16` TF32 `rel_attn_tf32_dk128`:
    `0.057–0.065 s` (`1,061.6x RT`, **~10% slower**)
- **`ja_long600.wav` (`PIQUITO_GPU_PROFILE=1`, steady-state `B=4` CUDA Graph
  batches, `T3 = 374..375`):**
  - Existing 4-warp `BQ=32 x BK=32` FP32 `rel_attn`: **`67.23–67.61 ms/batch`**
  - 1-warp `BQ=16 x BK=16` TF32 `rel_attn_tf32_dk128`: `71.29–74.61 ms/batch`
    (**+4–7 ms/batch slower**)

**Why it lost:** At Conformer chunk lengths (`T3 <= 384`), attention is
L2-bandwidth- and instruction-overhead-bound rather than FP32-FMA-bound. The
existing 4-warp `BQ=32 x BK=32` kernel shares each loaded `K`, `V`, and 63-row
`P` tile across **32 queries** in shared memory with direct FP32 register dots,
whereas a 1-warp `BQ=16` tile halves query reuse (doubling `K`/`V` L2 traffic)
and pays an extra `ldmatrix` + shared-memory ping-pong `sQP` write/read + warp
butterfly for `(bv - bu).P^T` on every 16 keys, while also trading IEEE-754
FP32 precision (`mean cosine 0.999966`) for TF32 (`mean cosine 0.999912`).
Reverted `rel_attn_tf32_dk128` cleanly so `gpu/kernels_ptx.h` and `enc_attn.cu`
remain untouched.

## 2026-12-21 — Metal 4 GPU backend (Apple10+ Neural Accelerators)

Added a native Metal 4 GPU backend (`METAL=1` default on macOS arm64; `METAL=0`
compiles it out) targeting Apple Silicon's per-core GPU Neural Accelerators
("NAX", `MTLGPUFamilyApple10` / `Apple11`: M5, M6, A19+) via
`MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`).

### Architecture & adoption policy

- **Zero build-time Metal Toolchain dependency:** `gpu/gen_mtl.py` bundles
  `gpu/metal/*.metal` (MSL 4.0) into `gpu/kernels_mtl.h` (`179,299` bytes of
  source). At run time `gpu/mtl_device.m` compiles the bundle through
  `newLibraryWithSource:` (driver-cached across runs) against the system
  `Metal` and `Foundation` frameworks, so binaries built on one Mac run
  directly on Macs without Xcode Command Line Tools installed (verified on
  Base M6).
- **Single W8A16-BF16 tier (`tier1-w8-bf16`):** `.pkf` `PK_Q8` weights are
  unpacked once in parallel (`pk_mtl_unpack_q8_many`, up to 12 `pk_pool`
  threads when total weight bytes >= 32 MB) to row-major `int8_t` in unified
  `MTLResourceStorageModeShared` memory; activations cast to `bfloat16`, and
  `mpp::tensor_ops::matmul2d` accumulates in FP32. Covers all six model
  families end-to-end: Parakeet TDT 0.6B & Haas TDT (`mtl_parakeet.m`),
  Nemotron-3 Diarization (`mtl_diar.m`), Cohere Transcribe 2 nano & 2B encoder +
  continuous-batched GPU decoder (`mtl_cohere.m`), GigaAM Multilingual v2
  (`mtl_gigaam.m`), and Qwen3-ASR + Qwen3-ForcedAligner (`mtl_qwen.m`).
- **Deterministic Apple10+ adoption & Split-K sizing:** On startup
  `gpu/mtl_device.m` runs a ~2 ms 64×64×64 numerical sanity check against
  exact scalar `W_i8 * bf16(A) * ws` (`< 1e-4`) and auto-adopts `Apple10+`
  GPUs deterministically (matching `cu_device.c`'s `GB10`/`N1X` and
  `vk_device.c`'s `k_unified_devs[]`). An initial timed `>= 1.50×` startup
  probe jittered when background Metal jobs (`omlx-server` on M5 Ultra)
  lowered the 45 ms GPU probe from `42.8k` to `18.2k` GMAC/s or when shared
  SME2 CPU timing spiked to `8.7k` GMAC/s on Base M6, flipping runs back to
  CPU even though real models still beat CPU by 1.9–5.4× across both boards.
  Pre-M5 `Apple9` GPUs (M4 Pro: `~3.0k` vs `~7.7k` GMAC/s, `0.39×`) stay on
  CPU/ANE by default unless forced (`--gpu` or `PIQUITO_GPU_TIER=1`, which
  also runs the timed GMAC/s probe). Split-K target occupancy (`512` Ultra/Max,
  `256` Pro, `128` Base) is selected from static `MTLDevice.name` rather than
  runtime timing so floating-point reduction order is invariant across runs.
- **Lost-device recovery:** Every command buffer wait is bounded; a stalled or
  failed submission marks the context lost without destroying live handles,
  finishes the active request on CPU, and reopens up to three times per
  process (`tests/lostcheck`).

### Kernel climb (and rejected hypotheses)

1. **GEMM tile sizing (`gemm_w8_bf16.metal`):**
   - `64×64` 4-simdgroup (`128` threads) beat `128×64` on M5 Ultra at `T=384`
     (`34.6k` vs `30.3k` GMAC/s) and `T=1536` (`37.9k` vs `36.6k` GMAC/s), and
     on M4 Pro (`3.0k` vs `2.8k` GMAC/s).
   - `64×32` for `T <= 48` or `R < 512`; `16×16` 1-simdgroup (`32` threads)
     for `T <= 16`; SIMD `gemv_w8_bf16_t1` for `T = 1` (`1,193 GB/s` on M5
     Ultra).
2. **Wave 1 — Decode occupancy, encoder FFN fusion, parallel unpack:**
   - _Rejected:_ Register-blocked multi-T SIMD GEMV (`gemv_t4/t8/t16`,
     `gemv_t8_tiled`) for `T = 4..16` lost badly to NAX `matmul2d` at `T >= 8`
     (e.g. `190 µs` vs `32 µs` on Cohere `gate_up` at `T = 16`).
   - _Kept:_ Deterministic Split-K (`gemm_w8_bf16_splitk_16x16` + fixed
     ascending-order `gemm_w8_bf16_splitk_reduce`, `K_step = 256`, per-instance
     4 MB scratch) scaled small-`R`/large-`K` decode projections on M5 Ultra
     from 70–180 GB/s to 200–750 GB/s: `co_dn (2048×8192)` `99 -> 22.4 µs`
     (4.42×), `qw_dn (1024×3072)` `42 -> 15.6 µs` (2.70×), `qw_o (1024×2048)`
     `31 -> 13.8 µs` (2.25×).
   - _Kept:_ Fused Cohere encoder `ff1.gate + ff1.up` and `ff2.gate + ff2.up`
     via `co_dec_swiglu` (96 -> 48 FFN GEMM dispatches on Cohere 2B) and
     parallel `pk_mtl_unpack_q8_many`.
3. **Wave 2 — Direct `device bfloat` NAX FlashAttention (all 5 families):**
   - _Rejected:_ Threadgroup-buffered `sQ/sK/sV` NAX FlashAttention (`10.38 ms`
     on 48-layer Cohere 2B) and `BQ=64, BK=32` NAX FlashAttention (`4.83 ms` on
     Cohere 2B, `4.05 ms` on GigaAM) due to halved threadgroup occupancy.
   - _Kept:_ Direct `device bfloat` `mpp::tensor_ops::matmul2d` FlashAttention
     (`BQ=32, BK=32`, ~6 KB TG memory for `sS`/`sP`/`sM`/`sL`/`sAlpha`,
     `mtl_expf` online softmax) on `Apple10+` with scalar FP32 fallback for
     `Apple9` and non-standard `dk`: `cohere_attn_nax_dk{96,128,160}` cut
     48-layer Cohere 2B attention `24.75 -> 4.42 ms` (5.60×), plus
     `rel_attn_nax_dk128` (Parakeet relative Toeplitz), `rope_attn_nax_dk64`
     (Nemotron-3 Diarization), `ga_attn_nax_dk64` (GigaAM Zapformer),
     `qw_enc_attn_nax_dk64` (Qwen3 ViT windowed), and
     `qw_prefill_attn_nax_dk128` (Qwen3 causal GQA prefill & aligner).
   - _Apple9 compiler bug workaround:_ `matmul2d_descriptor(32, 160, 32)` on
     `Apple9` (M4 Pro) miscompiled columns `128..159` for rows `16..31` (512
     zeros in `cohere_attn_nax_dk160`) while passing on `Apple10`/`Apple11`.
     Splitting `dk = 160` into power-of-2 `128 + 32` tiles passed `mtlcheck`
     215/215 on Apple9, Apple10, and Apple11 and saved ~1 ms on M5 Ultra.

### Benchmarks: `wonderland_ch_01.wav` (640.5 s, `piquito-c bench`)

#### Apple M5 Ultra (`Apple10 NAX`, 80 GPU cores, 36 CPU SME2 cores, macOS 27.2)

| Model                                  | CPU (`neon-sme`) | Metal Untuned | Metal Wave 1 | **Metal Wave 2 (Final)** | **vs CPU** |
| -------------------------------------- | ---------------: | ------------: | -----------: | -----------------------: | ---------: |
| Parakeet TDT 0.6B v2                   |   0.982 s (652×) |       0.215 s |            — |  **0.183 s (3,497× RT)** |  **5.37×** |
| Parakeet Ultra                         |   0.998 s (642×) |       0.233 s |            — |  **0.211 s (3,041× RT)** |  **4.73×** |
| Nemotron-3 Diarizer                    |   0.827 s (774×) |       0.293 s |            — |  **0.219 s (2,927× RT)** |  **3.78×** |
| GigaAM Multilingual v2                 |   1.801 s (356×) |       0.404 s |            — |  **0.345 s (1,854× RT)** |  **5.22×** |
| Cohere Transcribe 2 nano               |   0.880 s (728×) |       0.569 s |      0.486 s |  **0.458 s (1,398× RT)** |  **1.92×** |
| Cohere Transcribe 2 (2B)               |   3.154 s (203×) |       1.195 s |      1.019 s |    **0.932 s (688× RT)** |  **3.38×** |
| Qwen3-ASR 0.6B (`--no-align`)          |   3.606 s (178×) |       1.766 s |      1.286 s |    **1.246 s (514× RT)** |  **2.89×** |
| Qwen3-ASR 0.6B + FA (`test.wav`, 60 s) |   0.601 s (100×) |       0.383 s |            — |    **0.291 s (206× RT)** |  **2.07×** |

#### Base Apple M6 Mac mini (`Apple11 NAX`, 12 CPU SME2 cores, 16 GB, macOS 27.2.1, `caffeinate -u -s`)

| Model                    | CPU (`neon-sme`) | Metal Untuned | Metal Wave 1 | **Metal Wave 2 (Final)** | **vs CPU** |
| ------------------------ | ---------------: | ------------: | -----------: | -----------------------: | ---------: |
| Parakeet TDT 0.6B v2     |   2.987 s (215×) |       1.084 s |            — |    **0.801 s (800× RT)** |  **3.73×** |
| Parakeet Ultra           |   2.977 s (215×) |       1.009 s |            — |    **0.816 s (785× RT)** |  **3.65×** |
| Nemotron-3 Diarizer      |   1.519 s (422×) |       0.962 s |            — |  **0.433 s (1,480× RT)** |  **3.51×** |
| GigaAM Multilingual v2   |   5.685 s (113×) |       2.297 s |            — |    **1.764 s (363× RT)** |  **3.22×** |
| Cohere Transcribe 2 nano |   2.732 s (235×) |       1.331 s |      1.245 s |    **1.098 s (583× RT)** |  **2.49×** |
| Cohere Transcribe 2 (2B) |   10.888 s (59×) |       4.029 s |      3.754 s |    **3.278 s (195× RT)** |  **3.32×** |

### Full-book AliceBench (12 chapters, 10,731.4 s, `./piquito-c -v`, best of 3)

Apple M5 Ultra Metal 4 NAX (all models 3/3 identical SHA-256 across rounds):

| Model          | M5U CPU (`--cpu`) | M5U ANE (`--npu`) |   RTX 5090 CUDA |    **M5U Metal 4 NAX** |  **vs CPU / ANE** | CPU Distance (word edits / WER / char edits) |
| -------------- | ----------------: | ----------------: | --------------: | ---------------------: | ----------------: | -------------------------------------------- |
| Parakeet Ultra |    19.17 s (560×) |    12.41 s (865×) | 5.54 s (1,937×) | **5.61 s (1,914× RT)** | **3.42× / 2.21×** | 36 / 27,153 (0.133%), 59 chars               |
| Cohere nano    |    13.79 s (778×) |   9.08 s (1,182×) | 6.17 s (1,739×) | **7.12 s (1,508× RT)** | **1.94× / 1.28×** | 29 / 27,134 (0.107%), 37 chars               |
| Cohere 2B      |    51.44 s (209×) |    27.05 s (397×) |  11.60 s (925×) |  **14.65 s (733× RT)** | **3.51× / 1.85×** | 20 / 27,118 (0.074%), 25 chars               |
| GigaAM v2      |    32.82 s (327×) |                 — |               — | **8.50 s (1,262× RT)** |     **3.86× / —** | 108 / 27,015 (0.400%), 171 chars             |

### Verification matrix

- **Apple M5 Ultra (`Apple10 NAX`):** `tests/mtlcheck` **215/215 ok**, full
  `make check-c` passed (including default auto-GPU 10/10, `--gpu` 3/3,
  Fibonacci `PIQUITO_GPU_STALL` recovery, `lostcheck` on Parakeet v2 and
  Cohere nano, Cohere `PIQUITO_GPU_CHECK=1`, diarizer `--gpu` 3/3 and
  `holdcheck --gpu` 9/9, `gpucheck` 30/30 active alongside `omlx-server`),
  and 10/10 `--json` determinism on `ch01.wav` across all 5 model families
  (nano, 2B, Ultra, GigaAM v2, Qwen3-ASR 0.6B), plus 0-diff parity on
  `test.wav` / `conv2.wav` across all 6 checks (including Qwen3-ASR 0.6B +
  ForcedAligner 0.6B byte-identical JSON).
- **Base Apple M6 (`Apple11 NAX`):** `tests/mtlcheck` **215/215 ok**, full
  `sh tests/check-c.sh` passed (default 10/10, `--gpu` 3/3,
  `PIQUITO_GPU_STALL`, `lostcheck`, diarizer `--gpu` 3/3, `holdcheck --gpu`
  9/9, `gpucheck`), 5/5 `--json` determinism on `ch01.wav` across Ultra,
  GigaAM v2, Cohere nano, Cohere 2B, and 0-diff parity on `test.wav` /
  `conv2.wav`.
- **Apple M4 Pro (`Apple9`, auto-declined):** `tests/mtlcheck` **215/215 ok**
  (and **215/215 ok under ASan + UBSan**), `make check-c` (default
  auto-declined) and `make check-c FORCED_GPU=1` (forced Metal 4 on Apple9)
  both passed, plus `make check-sanitize`, `make check-qwen`,
  `make check-tsan`, `make shared`, `make ANE=1 METAL=1`, `make METAL=0`,
  `sh tests/envcheck.sh`, `python3 gpu/gen_mtl.py --check`, and
  `./scripts/fmt.sh --check`.

### 2026-12-22 — Haas-ja-v1.5 (`haas-tdt`) on Metal 4 NAX

`gpu/mtl_parakeet.m`'s `asr_model_supported` and `B <= 4` batched `W8A16-BF16`
FastConformer encoder (`rel_attn_nax_dk128` Toeplitz relative NAX
FlashAttention + overlapped 4-worker parallel NEON CPU KDA-TDT decoding in
`core/asr.c`) run `haas-ja-v1.5.pkf` (with `xscaling = sqrt(1024) = 32` folded
offline into `sub.out.{w,b}`) with zero overflow (`bfloat16`'s 8-bit exponent +
FP32 accumulation + FP32 LayerNorm). Aligned `core/probe.c`'s 192 MiB CUDA/Metal
headroom rule for `haas-*` (`tests/probecheck`) and added `--gpu` / `:gpu`
support to `tests/haascheck.c` and `tools/haas_quantcheck.py`.

- **Encoder parity (`PIQUITO_GPU_CHECK=1` on `ja_bench60.wav` & `haascheck --gpu enc` on 5 FLEURS clips):**
  - M5 Ultra (`Apple10 NAX`) & Base M6 (`Apple11 NAX`): identical cosines across
    both GPU generations — `ja_bench60.wav` mean cosine **`0.999951–0.999961`**,
    worst **`0.999856–0.999880`**, `max |diff| 0.0486–0.0669`, `0 not finite`;
    5 FLEURS clips relative L2 error **`0.86%–1.03%`**, mean cosine
    **`0.999953–0.999965`**, worst **`0.999826–0.999886`**.
  - Determinism & cross-chip parity: `3/3` verbatim `--json` SHA-256
    `2378e4badabecead` and `--clean` `B=4 == B=1` `e7e6a2b8b23fe797`
    **byte-for-byte identical** between M5 Ultra (`Apple10`) and Base M6
    (`Apple11`), and **byte-for-byte identical** over 10-minute `ja_long600.wav`
    (**`2` of `3,937` characters** from CPU `ref` on both chips); `gpucheck` and
    `lostcheck` (4× GPU loss/reopen) ok on M5 Ultra, Base M6, and M4 Pro.
- **440-recording PyTorch float32 golden evaluation (`tools/haas_quantcheck.py`, M5 Ultra Metal 4 NAX, `31,200` TDT decisions):**
  - FLEURS `ja` dev (`verbatim`, 190 clips, 11,375 decisions): `dlogp -0.00017`
    (`t = -1.2`), `79 / 11,375 (0.69%)` flips, `14 / 190` changed (`0.28%` vs
    `f32`), `jacer` `2.18% / 1.88% / 1.28%` (`strict / flex / kana`),
    **`574.3x RT`** unbatched `B=1`.
  - Formal speech (`--clean`, 250 clips, 19,825 decisions): `dlogp +0.00002`
    (`t = +0.2`), `167 / 19,825 (0.84%)` flips, `38 / 250` changed (`0.24%` vs
    `f32`), `jacer` `5.43% / 4.18% / 3.39%` (matching PyTorch `f32`'s
    `5.43% / 4.18% / 3.38%`), **`604.1x RT`** unbatched `B=1`.
- **End-to-end throughput (`piquito-c bench`, best of 5):**
  - **Apple M5 Ultra (`Apple10 NAX`):** `ja_bench60.wav` **`0.033 s (1,836.9x RT)`**
    vs CPU `0.117 s (514.1x)` & dual-ANE `0.101 s (594.7x)`; `ja_long600.wav`
    **`0.195 s (3,080.5x RT)`** vs CPU `0.903 s (664.1x)` (`4.64×`) & dual-ANE
    `0.623 s (963.1x)` (`3.20×`).
  - **Base Apple M6 (`Apple11 NAX`):** `ja_bench60.wav` **`0.089 s (671.7x RT)`**
    vs CPU `0.284 s (211.6x)` (`3.17×`); `ja_long600.wav` **`0.934 s (642.7x RT)`**
    vs CPU `2.807 s (213.7x)` (`3.01×`).

### 2026-12-23 — Review: waiting without spinning, safe math, and Metal against the Neural Engine

AliceBench's 12 chapters (10,731.4 s) in one process, whole-process wall time
and CPU time (user + system), best of three rounds or four, builds and devices
taking turns; `ANE=1 METAL=1`, macOS 27.2 (M5 Ultra) and 27.2.1 (M6).

**Waiting without spinning.** `pk_mtl_cb_commit_wait` polled a submission to
its end, `sched_yield` after 2 ms: a core at 100% for as long as the GPU
worked. It now polls 0.2 ms, then sleeps on a semaphore the command buffer's
completion handler signals, with the same bound. The transcripts are the same
bytes.

| M5 Ultra, CPU seconds (wall) | polling to the end | 0.2 ms, then asleep |
| ---------------------------- | -----------------: | ------------------: |
| Parakeet Ultra               |      20.9 (5.67 s) |       18.1 (5.67 s) |
| Cohere nano                  |      35.9 (7.23 s) |       31.4 (7.41 s) |
| Cohere 2B                    |     52.5 (14.83 s) |      35.7 (15.19 s) |
| GigaAM v2                    |      26.7 (8.57 s) |       21.2 (8.59 s) |

On the M6: Ultra 30.6 to 18.0 CPU seconds, nano 43.5 to 22.9, the 2B 118.5 to
30.6, GigaAM 73.2 to 41.3, with wall times level or better (the 2B 56.5 to
52.5 s). What it costs is up to 2.5% on the M5 Ultra for the Cohere models,
whose decoders wait on thousands of short submissions.

- _Rejected:_ a 0.5 ms poll: nano 7.30 s, but the 2B 16.12-16.18 s in four
  runs of four, against 15.30 s at 0.2 ms and 15.12 s at 1 ms.
- _Rejected:_ 1 ms and 2 ms: within 1% of polling to the end, for 39.6 and
  40.0 CPU seconds on the 2B (35.9 at 0.2 ms).

**Safe math.** `MTLCompileOptions` defaults to fast math, which may assume no
NaN or infinity and so drop the `isfinite` guards of `mtl_quant8_sg128` and
`qw_quant_half64`. `MTLMathModeSafe` costs 1% at most (GigaAM 8.57 to 8.64 s,
the 2B 14.83 to 14.95 s) and moves the transcripts within the same distance of
the CPU's: Ultra 36 to 39 words of 27,141, nano 29 to 32 of 27,122, the 2B 20
and GigaAM 108 both ways.

**Metal against the Neural Engine.** The backend above was measured against
the CPU alone on the M6, whose Neural Engine runs the same models' Core ML
editions faster:

| wall (x real time) | M6, Metal      | M6, Neural Engine  | M5 Ultra, Metal     | M5 Ultra, Neural Engine |
| ------------------ | -------------- | ------------------ | ------------------- | ----------------------- |
| Parakeet Ultra     | 16.24 s (661x) | **14.92 s (719x)** | **5.69 s (1,886x)** | 12.47 s (861x)          |
| Cohere nano        | 17.33 s (619x) | **15.05 s (713x)** | **7.26 s (1,478x)** | 9.08 s (1,182x)         |
| Cohere 2B          | 52.53 s (204x) | **43.54 s (246x)** | **15.02 s (714x)**  | 27.07 s (396x)          |
| GigaAM v2          | 34.18 s (314x) | **28.43 s (377x)** | **8.61 s (1,246x)** | 31.22 s (344x)          |

So `pk_gpu_info.asr` is 2 from `PK_MTL_OVER_ANE_GMAC` (16,000) on, a rate
between the M6's 9,600 and the M5 Ultra's 42,600 that no measured chip has
tested: there a run left to choose takes the GPU though the Neural Engine's
encoder is beside the model, and below it the Neural Engine. With no encoder
there, or in a build without `ANE=1`, both chips take Metal, as before.

The diarizer has no Neural Engine edition: 56 minutes of an 8-voice programme
in 3.24 s on the M6's GPU and 1.3 CPU seconds, against 10.55 s and 117. Its
speakers are CUDA's: 0.23% of the speech goes to another voice than on a GB10's
GPU, where both GPUs give 3.7-4.4% of it to another than the CPU's int8 path.

**An M4 Pro forced** (`--gpu`, chapters 1-3): Ultra 288x against its CPU's
265x, nano 331x and 308x, GigaAM 154x and 139x, the 2B 86x and 89x, all behind
its Neural Engine's Ultra. A GPU without Neural Accelerators is now declined
by its family before the shaders are compiled: the first start on an M4 Pro
took 1.38 s where the later ones took 0.33 s.

### 2026-12-23 — Vulkan: no matrix shader before the matrices have been checked

On the 9950X's own Radeon (Raphael, RDNA 2, which has no matrix cores; Windows
driver 32.0.21042.62, Vulkan 1.4.315) the driver offers cooperative matrices
and gets them wrong: `vkcheck` forced onto it fails 32 checks, the INT8 WMMA
GEMM (11) and the attention shaders built on them (`rel_attn_wmma` 10,
`cohere_attn_wmma` 10, `qw_prefill_attn_wmma` 1). The probe drops the INT8 GEMM
when it fails its check and runs `dot4x8`, exact. The FP16 attention shaders
had no check and ran on: forced with `--gpu`, nano wrote 1,415 words for 719,
the rest repeats. libpiquito 1.0.1 and 1.1.0 give the same bytes.

That GPU is declined by itself (0.05x the CPU). A faster GPU of the kind under
the same driver need not be: the Radeon 680M is listed for its `dot4x8` rate,
measured on Linux, whose RADV offers it no matrices.

Now the first shader that uses matrices asks `matrices_right`, once a device:
the INT8 matrix GEMM against its exact answer, or the FP16 one where there is
no INT8. Wrong, and every attention runs its scalar shader.

| GPU                      | matrices    | nano, Ultra and GigaAM before and after | nano's mean of 10, before and after | vkcheck |
| ------------------------ | ----------- | --------------------------------------- | ----------------------------------- | ------- |
| Radeon 8060S (evo1)      | INT8 WMMA   | the same transcripts                    | 605.8x, 600.9x                      | 207 ok  |
| Arc Pro B50 (xeb50)      | XMX         | the same transcripts                    | 403.0x, 398.9x                      | 197 ok  |
| NVIDIA GB10 (its Vulkan) | coopmat F16 |                                         |                                     | 196 ok  |

GigaAM, which has no matrix attention, wrote nothing on that Radeon either:
still open.

### 2026-12-23 — Vulkan: GigaAM's silence on an RDNA 2 Radeon

The open question above. Forced onto the 9950X's Radeon (Raphael, Windows
driver 32.0.21042.62), GigaAM wrote nothing at any tier or length: its encoder's
cosine to the CPU's was 0.2207 on 10 s of English. The weights read back from
the GPU whole. With every step's buffer saved and set beside an RTX 5090's, 200
steps agreed within 3%, and the first wrong one was the end of stack 0, its
`Bypass` sum.

`gigaam_post`'s layer mode went wrong where `q_out` is 0 and D is 1024: a
stack's last layer, whose weight in that sum is 0.92 against 0.04 at most for
the six before it. X, Lres and Bypass were all wrong; no other combination was.
`vkcheck` had tried the mode with `q_out` 1 and 2 alone, and passed. It now
tries 24 combinations and reads back all three buffers (72 checks): 12 fail on
that Radeon with the old shader, none with the new.

Tried on it:

| Change                                         | `gigaam_post` failures | cosine, 10 s | transcript |
| ---------------------------------------------- | ---------------------- | ------------ | ---------- |
| none                                           | 12                     | 0.2207       | empty      |
| Bypass read first, and written before X        | 12                     | 0.2207       | empty      |
| the last layer's output quantized all the same | the case is not run    | 0.9994       | the CPU's  |
| **Bypass added after a barrier of its own**    | **0**                  | **0.9994**   | the CPU's  |

Kept the last: it puts the shader itself right, whoever calls it. (Of 130 s of
Russian, 193 words to the CPU's 191, from none.) The arithmetic needs no such
barrier, so this works around the driver's compiler, and `vkcheck` is what will
say if another version needs more.

Nothing changes where it was right: the same GigaAM transcript on a Radeon 8060S
(359.9x real time against 351.4x, means of 10, spread 337-380x) and an Arc Pro
B50 (407.0x against 407.6x). `make check-c` passes on the 8060S and the GB10.
