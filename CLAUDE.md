# libpiquito

The speech recognizers behind Piquito 1.0, in C11, for anything with a C
compiler, written to be read: Cohere Transcribe 2 nano and 2B and Parakeet
Ultra, the three 1.0 recommends, and NVIDIA's Parakeet TDT 0.6B v2 (English)
and v3, still supported; beside them NVIDIA's Nemotron 3 Diarization for who
spoke when. The reader is someone putting speech-to-text on a small device -
a Pi, an old laptop, a board with no network - or learning how a speech
recognizer runs, with the C library and nothing else. NeMo and transformers
already exist for everyone with Python, PyTorch and a GPU; libpiquito is the
version you can read end to end, that gives their transcripts, and that
gets as much out of the board as the silicon allows. README.md is the page
for people; AGENT_NOTES.md has the measurements and design history behind
the code.

## What decides a change

1. **Does NeMo agree?** The answer is NeMo's transcript. The float64
   reference (tools/piquito_tools/reference.py) gives NeMo's token ids and
   timestamps; the engine's int8 numerics were chosen by measurement against
   float32 (AGENT_NOTES.md, "Why int8") and every backend computes the same bits as
   `ref` on every machine. A change that moves a transcript off that, or a
   bit between backends, is a bug, whatever it buys. This holds the low
   level (`pk_asr_run` and the blocks beside it). The high level,
   `pk_asr_transcribe`, adds processing on top - its retry of speech the
   model dropped - that leaves NeMo's transcript on purpose, measured and
   documented (AGENT_NOTES.md, "Transcribing a recording"), and off with
   `--no-retry`; it never changes what the low level computes. Who said a
   word (`pk_speakers`) is NeMo's rule but for its 0.01 floor, which sent a
   word no one was heard saying to whoever spoke first: measured and
   documented too (docs/DIARIZATION.md, "From frames to words").

   **The CPU path is the reference.** Every default build has a CPU path
   that gives `ref`'s exact bits on every machine (`--cpu` or `PIQUITO_GPU=0`).
   Because its output is exact, a check can compare bytes, and any change shows
   up right away. The other paths are measured against it.

   Paths that are faster or use less power but aren't exact are strongly
   encouraged, like the fast mode (`--fast`), the NPU encoders (`npu/`, built
   with `ANE=1` or `QNN=1`), and the GPU encoders (`gpu/`, CUDA and Vulkan on
   by default on Linux and Windows via `CUDA=1` and `VULKAN=1`, and Metal 4 on
   by default on macOS arm64 via `METAL=1`). An accelerated
   path may be the default where its distance from the CPU is measured and
   recorded, it is stable run to run, and it does not lose on speed for the
   model it runs (AGENT_NOTES.md, "Why int8", "GPU acceleration";
   `gpu/CLIMB.md`; `tools/ane/CLIMB.md`; `tools/qnn/CLIMB.md`).

2. **Can a learner follow it?** The tree reads top down: core/encoder.c and
   core/decoder.c are the model, core/mel.c the features, backend/ref the
   arithmetic. Code outside the tuned backends is written for a reader first,
   and a clever form has to buy something measurable.
3. **Is it the most the hardware can give?** A tuned backend's kernels.c is
   the one place allowed to be dense, on measurements (see Measuring).
4. **Does it hand the user a decision they can't make well?** Don't. The
   backend is picked by the CPU at run time from every one the build holds
   for its family (one binary per family: a copy that lands on another
   machine of it still runs, at that machine's best), the numerics by
   measurement, the thread count from the cores, the chunking by the VAD. A flag exists only for what the
   user knows and the engine cannot: their file, their model, their
   language's model.
5. **Does it need anything?** The C library, libm and pthreads. No network,
   no allocation the caller cannot bound. Conversion is offline Python whose
   only dependency is numpy. On Linux and Windows, `gpu/` opens the NVIDIA
   driver's library (`libcuda.so.1` / `nvcuda.dll`) and the system Vulkan
   loader (`libvulkan.so.1` / `vulkan-1.dll`) lazily at run time, Windows's
   from System32 alone, with no CUDA toolkit or Vulkan SDK at build time; it
   falls back quietly from CUDA to Vulkan and from Vulkan to the CPU when one
   is absent, broken, or not faster for the model (`CUDA=0` and `VULKAN=0`
   compile them out; both are off on macOS and Android). On macOS arm64,
   `gpu/` builds Metal 4 (`METAL=1` by default; `METAL=0` compiles it out)
   against the system `Metal` and `Foundation` frameworks, compiling embedded
   MSL 4.0 shaders (`gpu/kernels_mtl.h`) at run time with no Xcode Metal
   Toolchain at build time; it auto-adopts Apple10+ GPUs (M5/M6/A19+ hardware
   Neural Accelerators) and leaves pre-M5 GPUs to the CPU unless `--gpu` asks
   for them. An NPU's runtime
   (Core ML with ANE=1, QNN, loaded at run time, with QNN=1) is opt-in twice
   over: a build asks for it, and a run is given an encoder.

## Code

- C11. `core/` never contains an intrinsic; everything that touches a weight
  goes through backend/kernels.h, and backend/ref is the definition of
  correct. The other backends match it bit for bit on every kernel - not to
  a tolerance - which tests/kcheck holds them to; keep it so.
- `-ffp-contract=off` everywhere: a fused multiply-add is written as `fmaf`
  where it is meant, and nowhere else. core/vmath.h's functions are the only
  transcendentals that reach a transcript; libm's `exp`, `log`, `sin` are not
  the same bits on every platform.
- backend/neon serves neon, neon-dp and neon-sve, backend/avx2 serves avx2,
  avx2-vnni and avx512-vnni (each variant a file that includes the first with
  a macro, compiled with its own instruction set; backend/kernels.c picks
  among them). Inside a family a variant replaces a kernel only where it
  measures faster: the int8 product in each, and in the AVX-512 builds the
  float kernels in zmm - each to ref's bits, like every kernel.
- npu/ is the encoder on an NPU, not a backend: Core ML's (ane.m) and
  QNN's (qnn.c), compiled only with ANE=1 or QNN=1, and reached from core/
  only under `#ifdef PK_ANE` and `PK_QNN`. gpu/ is the encoder on a GPU,
  behind `gpu/gpu.h`, which tries CUDA first: CUDA through `cu_device.c`,
  `cu_parakeet.c`, `cu_cohere.c` and `cu_diar.c`, its kernels in `gpu/cuda/`
  compiled to PTX in `gpu/kernels_ptx.h` by `gpu/gen_ptx.py`, Metal 4 on macOS
  arm64 (`METAL=1` by default) through `mtl_device.m`, `mtl_parakeet.m`,
  `mtl_diar.m`, `mtl_cohere.m`, `mtl_gigaam.m` and `mtl_qwen.m`, its MSL 4.0
  shaders in `gpu/metal/` bundled into `gpu/kernels_mtl.h` by `gpu/gen_mtl.py`,
  and Vulkan through `vk_device.c`, `vk_parakeet.c`, `vk_cohere.c` and
  `vk_diar.c`. CUDA and Vulkan are compiled by default on Linux and Windows
  (`CUDA=1`, `VULKAN=1`; `0` on macOS and Android). models.json is the catalog of
  model files and the hardware each edition runs on, the Piquito app's as
  well as piquito-c's: tools/catalog.py writes core/catalog.c from it, and
  tests/editions.tsv holds core/editions.c's choice to the app's.
- Comments explain _why_ and carry the number that justified it, and say
  where the number came from (a CLIMB.md row, a check), because a bare
  figure goes stale when the code under it changes.
- Comments and commit messages describe the code and its measurements as
  they stand. A reader has the tree, not the conversation that produced it.
- A change that moves a rule or a number that AGENT_NOTES.md or a docs/ page
  gives updates that section in the same commit.
- backend/\*/CLIMB.md are dated records. Append to them; do not rewrite old
  rows, and keep the rejected ones.
- The model file and WAV parsing follow docs/MEMORY_SAFETY.md; a format
  change extends its validator and its corpus in the same change.

## Measuring

- A kernel change: the hypothesis in the backend's CLIMB.md before the edit,
  tests/kcheck passing, and kept only if `./piquito-c bench` moves by more than
  the run-to-run spread on a quiet board (`make remote HOST=` runs both
  there). `make PROFILE=1` says which stage moved.
- A change to arithmetic - a rounding, an accumulation order, a block size,
  a kernel's definition - changes `ref`'s bits, so it reruns
  tests/wercheck.py over tools/corpus.py's LibriSpeech and FLEURS sets and
  records the WER and the transcripts that changed against the run before.
- A quantization choice comes from tools/quantcheck.py: paired dlogp, the
  transcripts that change, and WER, against float32 on the same recordings.
- A finding is true of the board, compiler and code it was measured on.
  Before relying on one after any of those changed, measure again.
- A tuned kernel's change is benched under two compilers where the board
  has them (two gcc majors, or gcc and clang), and one that wins under one
  and loses under the other is not finished: gcc 15 spilled a loop gcc 13
  kept in registers (backend/avx2/CLIMB.md, amx-int8's pipelined loop).

## Checking

- `make check-c` before every commit, on every backend touched, on its board.
- `make check` where Python and NeMo's checkpoints are, before every merge.
- Before a release, `make check` runs, on the machine that holds the reference
  data, with nothing skipped for a missing file or package (its last lines
  say); a step skipped for hardware a machine lacks is run on a board that
  has it.
- `make check-sanitize` for any change to core/model.c or core/wav.c.
- A change to npu/ runs check-c with ANE=1 or QNN=1, and
  `make check-ffi ENCODER=`, on a machine with that NPU.
- A change to gpu/ runs `make check-c` (including `tests/vkcheck`,
  `tests/cucheck`, `tests/mtlcheck` and the GPU stability/distance checks) on a
  machine with Vulkan, on an NVIDIA GPU of sm_80 or later when it touches CUDA,
  and on an Apple Silicon Mac (macOS 26+) when it touches Metal; it verifies
  `python3 gpu/gen_spv.py --check` when any `gpu/shaders/*.comp` changes,
  `python3 gpu/gen_ptx.py --check`, with the clang the header names, when any
  `gpu/cuda/*` changes, and `python3 gpu/gen_mtl.py --check` when any
  `gpu/metal/*` changes.
  Where a machine's default declines its GPU, check-c skips the runs forced
  onto it; `make check-c FORCED_GPU=1` (`-ForcedGpu` on Windows) runs them.
- `scripts/fmt.sh --check` before every commit: prettier, ruff, cargo fmt
  and gofmt at their defaults, as in the app and the server.

## Working

- Commit at milestones, with the numbers in the message.
- The boards: an i9-12900HK (AVX2, AVX-VNNI), a Pi 3B+ (Cortex-A53,
  905 MB), a Pi 5 (Cortex-A76, 4 GB; pi5a), a DGX Spark (GB10: ten
  Cortex-X925 and ten Cortex-A725; a vLLM worker lives there too), a
  Snapdragon 7c mini PC, a 4-inch box on Wi-Fi (Windows 11 on ARM: two
  Cortex-A76, six A55; 7.6 GB; armlet), and the M4 Pro here, the one machine that is also in use while
  measuring. Their logins and addresses are in CLAUDE.local.md, which is
  not committed. One job at a time on a board when measuring.
- When a request comes with a reason, weigh the reason. If it points
  somewhere other than the literal ask, say so.
