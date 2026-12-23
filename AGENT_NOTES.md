# libpiquito: notes for agents and contributors

These are the measurements and design history behind Piquito's library and
its CLI, `piquito-c`, written for agents and contributors; README.md is the
page for people. Each section gives a rule as the code has it, the number
that justified it, and where that number came from (a CLIMB.md row, a
check, a commit). Rounds that a later one replaced are in git history and
in the CLIMB.md files, which are append-only.

At 1.0 the recommended recognizers are Cohere Transcribe 2 nano and 2B (14
languages; docs/COHERE.md) and Parakeet Ultra (25 European languages,
Moondream's post-training of NVIDIA's Parakeet TDT 0.6B v3). Parakeet TDT
0.6B v2 (English) and v3 stay supported. Many measurements below were made
on v2 and v3 and are kept where they are the evidence a current rule rests
on; new decisions rest on nano, the 2B and Ultra. For 1.1, GigaAM Multilingual
v2 (ai-sage, Sber's Hugging Face organization; 21 languages, 20 of them offered) joins them for Russian and
Romanian where it runs well, and for eleven CIS languages (docs/GIGAAM.md). For
1.2, Haas-ja-v1.5 (Third Intelligence) joins them for Japanese, which is all it
writes (docs/HAAS.md). Speakers come from
NVIDIA's Nemotron 3 Diarization, and saved voices are told apart across
recordings with ReDimNet2 B4 (docs/VOICES.md).

## What this is

- **Models:** Cohere Transcribe 2 nano (479 MB) and 2B (2,186 MB), Parakeet
  Ultra (648 MB), GigaAM Multilingual v2 (792 MB), Haas-ja-v1.5 (626 MB), Parakeet TDT 0.6B v2
  (624 MB) and v3 (648 MB); Nemotron 3
  Diarization (100 MB); ReDimNet2 B4 (9 MB). models.json is the catalog;
  `./piquito-c models --all` lists it.
- **Backends:** `neon-sme` (SME2's SMOPA, and FMOPA for the attention's
  float products: Apple's M4 and M5, on macOS), `neon-sve` (SVE and I8MM's
  SMMLA: the GB10's X925 and A725), `neon-i8mm` (SMMLA without SVE:
  Snapdragon 8 phones, Snapdragon X), `neon-dp-a76` (SDOT in a tile written
  for the A76, where its probe finds it faster: the Pi 5, Graviton2),
  `neon-dp` (ARMv8.2 + SDOT: Apple M), `neon` (ARMv8.0: the Pi 3's A53, the
  Pi 4's A72), `amx-int8` (Sapphire and Granite Rapids), `avx512-vnni` (Ice
  Lake, Tiger Lake, Zen 4 and 5), `avx2-vnni` (Alder Lake and later Intel
  cores without AVX-512), `avx2` (Haswell and later), `ref` (scalar C).
- **Numerics:** int8 weights and activations with exact integer sums;
  float32 attention, norms and decoder state ("Why int8").
- **Audio:** WAV (PCM 8/16/24/32, float 32/64, A-law, mu-law, EXTENSIBLE,
  RF64, streamed from a pipe) and AIFF/AIFF-C (PCM 8 to 32 bits either byte
  order, float 32/64, A-law, mu-law); any channel count; any rate, brought
  to 16 kHz.
- **Accelerators:** a GPU, on by default on Linux, Windows and macOS arm64:
  CUDA on an NVIDIA GPU of compute capability 8.0 or later, Metal 4 on Apple
  Silicon GPUs with per-core Neural Accelerators (Apple10+, M5/M6+ on macOS
  26+), Vulkan on any other ("GPU acceleration"); Apple's Neural Engine or a
  Snapdragon's Hexagon NPU in a build that asks for one ("The Neural Engine
  and NPUs").
- **Dependencies:** the C library, libm and pthreads (and `libdl` on Linux
  with `VULKAN=1` or `CUDA=1`, and `-framework Metal -framework Foundation` on
  macOS arm64 with `METAL=1`); at run time, a GPU's driver where there is one,
  opened only if present.
- **Systems:** Linux, macOS, Windows 10 and later (MSYS2's MinGW-w64 gcc, or
  llvm-mingw's clang), Android (the NDK).

## Building and running

README.md, "Try it", has the commands. What lies behind them:

A build holds every backend of its family that the compiler can make, and
the CPU picks the first it can run, `neon-sme`, `neon-i8mm` and
`neon-dp-a76` only where their int8 product times faster on its fastest
cores; so a binary copied to another machine of the family runs at that
machine's best (one built on an Alder Lake runs on a Zen 4, one built on a
Pi 5 on a Pi 3). `./piquito-c info` says what the probe timed, and
`PIQUITO_KERNELS=neon` runs a given backend, to compare.

On Windows, piquito-c.exe is linked statically and runs from cmd or
PowerShell. It reads its arguments in UTF-16 and opens files by those
names, so a name past the code page opens, and it writes UTF-8 to the
console. Neither cmd nor PowerShell expands `*.wav` for a program, and
piquito-c.exe doesn't either, so it says so (core/cli.c, cannot_open).
Windows PowerShell 5.1's `>` decodes a program's output in the console's
code page, so first `[Console]::OutputEncoding = [Text.Encoding]::UTF8`.

Each `.pkf` on models.piquito.net is the converter's file, byte for byte.
`make models` converts Parakeet v2 and v3 from NVIDIA's `.nemo` checkpoints
and Silero's VAD, with a converter in Python whose only dependency is numpy
(tools/piquito_tools/convert.py); Cohere's converter and checks are in
docs/COHERE.md. A board needs memory for the file (mapped, so the page
cache is its one copy) and 25 to 90 MB besides at the default chunking,
more threads taking more (v2's peak: 652 MB on a Pi 3B+, 711 MB on an M4
Pro at 12 threads), and about 45 MB more for each chunk run at once beyond
the first ("How fast"). A file is read a stretch at a time, and a pipe's
samples are kept in a scratch file ($TMPDIR, else /var/tmp): holding an
hour whole, a Pi 3B+ paged 12,200 times a minute and had not finished after
100 minutes, and read this way it transcribes the hour with v2 in 61.

piquito-c ends 0, or 1 where the run failed (a file, a model or a device
that is not there), or 2 where the command line cannot be acted on.

## How close to the reference

Each layer is held to the one above it.

**The models.** `tools/piquito_tools/reference.py` is NeMo 3.0's arithmetic
for Parakeet in float64 numpy, batch size one: the features, the
FastConformer encoder, the prediction network and joint, and the
label-looping TDT search `model.transcribe()` runs. On four test recordings
it gives NeMo's token ids and timestamps exactly, the encoder's output
within 2e-6 of NeMo's. Cohere's reference is transformers' float32 run of
the checkpoint over 499 recordings (tools/cohere_golden.py; docs/COHERE.md,
"What the reference is").

**The numerics.** libpiquito multiplies in int8 ("Why int8"). Cohere nano's int8
file writes 14 of the reference's 499 transcripts differently, 0.07% WER
from libpiquito's own float32 (docs/COHERE.md, "The quantization: int8
everywhere"); against float32, Parakeet v2's
changes 4 of LibriSpeech test-clean's 200 (1.51% both), and v3's 45 of 360
FLEURS recordings in six languages (4.42% against 4.41%), through
`tests/wercheck.py` over `tools/corpus.py`'s sets.

**The text.** `tests/tokcheck.py` holds the C detokenizer to
sentencepiece's decoding, with NeMo's one change after it, on every piece
alone and 3000 random sequences. The VAD is vadito's: its probabilities on
Silero's test.wav are vadito's bits on all 1,875 frames, and vadito holds
those to onnxruntime's within 1.4e-5.

**The bits.** `tests/data/test.*.json` are the transcripts `ref` writes
for test.wav, every token and its time, and `make check-c` holds every
backend on every machine to them byte for byte; backend/\*/CLIMB.md
records the machines and compilers each has been held on. A GPU, the
Neural Engine or an NPU gives its own transcript, measured against the same
machine's CPU ("How fast").

## How fast

AliceBench is the figure for a whole recording: the twelve chapters of
LibriVox's _Alice's Adventures in Wonderland_ (10,731 s, 2:58:51, as 16 kHz
WAVs) given to one `./piquito-c -v`, and the time its last line reports, the
VAD and the reading of the files in it and the model's load out of it. At
1.0.0-rc.1 (deaf857), 2026-12-12, each machine's own compiler, through the
three models 1.0 recommends (Cohere Transcribe 2 nano and 2B, and Parakeet
Ultra), the best of three rounds with the models taken in turn (two on the
Snapdragons, the Vivobook, the Surface, the Pis and the S24); seconds,
and how many times real time:

|                              | compiler         | backend       | threads | the encoder on              | nano           | 2B             | Ultra          |
| ---------------------------- | ---------------- | ------------- | ------- | --------------------------- | -------------- | -------------- | -------------- |
| Apple M5 Ultra, Mac Studio   | Apple clang 21.0 | `neon-sme`    | 36      | the CPU                     | 15.52 (692x)   | 54.40 (197x)   | 19.16 (560x)   |
|                              |                  |               |         | the Neural Engine (`--npu`) | 9.08 (1,182x)  | 27.05 (397x)   | 12.41 (865x)   |
| Ryzen 9 9950X, Windows 11    | clang 23.1       | `avx512-vnni` | 16      | the CPU (`--cpu`)           | 26.11 (411x)   | 99.29 (108x)   | 29.83 (360x)   |
|                              |                  |               |         | an RTX 5090 (the default)   | 11.99 (895x)   | 23.47 (457x)   | 8.21 (1,307x)  |
| DGX Spark GB10, Linux        | gcc 13.3         | `neon-sve`    | 20      | the CPU (`--cpu`)           | 37.99 (282x)   | 141.09 (76.1x) | 49.09 (219x)   |
|                              |                  |               |         | its GPU (the default)       | 13.99 (767x)   | 38.03 (282x)   | 16.71 (642x)   |
| Apple M4 Pro, in use         | Apple clang 21.0 | `neon-sme`    | 12      | the CPU                     | 32.17 (334x)   | 121.34 (88.4x) | 44.40 (242x)   |
|                              |                  |               |         | the Neural Engine (`--npu`) | 16.08 (667x)   | 55.48 (193x)   | 23.34 (460x)   |
| RTX Spark N1X, Windows 11    | clang 23.1       | `neon-sve`    | 20      | the CPU (`--cpu`)           | 39.88 (269x)   | 147.34 (72.8x) | 51.92 (207x)   |
|                              |                  |               |         | its GPU (the default)       | 18.09 (593x)   | 47.12 (228x)   | 19.13 (561x)   |
| Ryzen AI Max+ 395, Linux     | gcc 13.3         | `avx512-vnni` | 16      | the CPU                     | 28.25 (380x)   | 113.15 (94.8x) | 38.35 (280x)   |
| Snapdragon X2 Elite X2E84100 | clang 23.1       | `neon-sve`    | 12      | the CPU                     | 76.36 (140x)   | 318.18 (33.7x) | 116.20 (92.4x) |
|                              |                  |               |         | its NPU (`--npu`)           | 29.67 (362x)   | 110.43 (97.2x) | 34.11 (315x)   |
| Snapdragon X Elite X1E78100  | clang 23.1       | `neon-i8mm`   | 12      | the CPU                     | 62.40 (172x)   | 241.51 (44.4x) | 90.91 (118x)   |
|                              |                  |               |         | its NPU (`--npu`)           | 38.30 (280x)   |                | 69.17 (155x)   |
| Ryzen AI 9 365, Windows 11   | clang 23.1       | `avx512-vnni` | 10      | the CPU                     | 58.55 (183x)   | 236.31 (45.4x) | 85.24 (126x)   |
| Galaxy S24 Ultra, Android 17 | NDK r30 clang    | `neon-i8mm`   | 8       | the CPU                     | 286.63 (37.4x) | 1355.19 (7.9x) | 452.36 (23.7x) |
|                              |                  |               |         | its NPU (`--npu`)           | 63.95 (168x)   | 197.43 (54.4x) | 71.24 (151x)   |
| Core i9-12900HK, Linux       | gcc 15.2         | `avx2-vnni`   | 14      | the CPU                     | 95.99 (112x)   | 417.61 (25.7x) | 146.47 (73.3x) |
| Core i7-1185G7, Windows 11   | clang 23.1       | `avx512-vnni` | 4       | the CPU                     | 131.76 (81.4x) | 574.53 (18.7x) | 210.68 (50.9x) |
| Raspberry Pi 5               | gcc 14.2         | `neon-dp-a76` | 4       | the CPU                     | 479.09 (22.4x) | 1985.08 (5.4x) | 683.28 (15.7x) |
| Raspberry Pi 3B+, 1 GB       | gcc 14.2         | `neon`        | 4       | the CPU                     | 5695.13 (1.9x) |                | 9059.98 (1.2x) |

A machine's rounds are within 4.2% of its best, but for the M4 Pro's 2B
(5.4%, other work on the machine), the M5 Ultra's nano on the Neural Engine
(6.4%), the two Windows laptops' (4.6 to 6.7%), the N1X's GPU (23 to 34%,
where now and then one wait for the GPU takes 0.5 to 0.9 s longer than its
work; gpu/CLIMB.md, 2026-12-12), and the S24, which heated through its run,
so its row is its first round. The X Elite's 2B has no NPU figure: its one
AliceBench there, awake, took 189.84 s from start to end, about 57x
(tools/qnn/CLIMB.md, 2026-12-12). The X2 Elite's CPU rows are the laptop in
the power state it was in on 12-12, about 1.4 times slower than the same
build on 12-03. The Windows clang is llvm-mingw's. The Pi 3B+ ran d041e42,
whose CPU path is rc.1's; the 2B does not fit in its 1 GB. The CPU's
transcript is the same bytes on all fourteen machines, model by model (nano
`af661622ee69`, 2B `cc349e4ccb85`, Ultra `45c5e167c819`).

Since rc.1 an NVIDIA GPU from Ampere on runs through CUDA by default
(gpu/cu\_\*.c). The GPU rows above for the 5090, the GB10 and the N1X are
Vulkan's, which `PIQUITO_GPU_CUDA=0` still gives. Through CUDA at e977e80,
2026-12-13 (gpu/CLIMB.md has the rounds, with Vulkan beside them; the
N1X's Vulkan was slower that day than its row above, on main as well):

|                                 | nano          | 2B           | Ultra         |
| ------------------------------- | ------------- | ------------ | ------------- |
| RTX 5090, Ryzen 9 9950X, Win 11 | 6.17 (1,739x) | 11.60 (925x) | 5.54 (1,937x) |
| DGX Spark GB10, Linux           | 12.47 (861x)  | 28.33 (379x) | 10.92 (983x)  |
| RTX Spark N1X, Windows 11       | 14.03 (765x)  | 28.40 (378x) | 16.24 (661x)  |
| RTX A4000, Ryzen 7 5700X, Linux | 19.86 (540x)  | 35.08 (306x) | 17.37 (618x)  |
| RTX 3060 Laptop, i7-12800H      | 21.23 (505x)  | 62.06 (173x) | 25.92 (414x)  |

On macOS 26+ with Apple10+ GPUs (M5/M6+ hardware Neural Accelerators), Metal 4
runs by default (`gpu/mtl_*.m`, `METAL=1`). On the M5 Ultra Mac Studio (best of
three rounds, 3/3 identical SHA-256, 2026-12-21; `gpu/CLIMB.md` also has Base
M6, GigaAM v2 at 8.50 s / 1,262x, Nemotron-3 Diarization and Qwen3-ASR):

|                         | nano          | 2B           | Ultra         |
| ----------------------- | ------------- | ------------ | ------------- |
| Apple M5 Ultra, Metal 4 | 7.26 (1,478x) | 15.02 (714x) | 5.69 (1,886x) |

On the Neural Engine through the iOS app's debug bench, the iPhone 16e ran
nano at 255x, the 2B at 50.0x and Ultra at 247x, its transcripts the M4
Pro's Neural Engine's to the character, and the M1 iPad Pro at 303x, 21.5x
and 325x; the M1's 2B is slower because its decoder runs on `neon-dp`,
without the A18's I8MM and SME.

A GPU, the Neural Engine or an NPU gives its own transcript, the same in
every round; its distance from the same machine's CPU, in words changed,
the WER between the two, and character edits:

| the encoder on                       | nano (27,122 words) | 2B (27,106)     | Ultra (27,141) |
| ------------------------------------ | ------------------- | --------------- | -------------- |
| an NVIDIA GPU (RTX 5090, GB10, N1X)  | 7, 0.026%, 24       | 7, 0.026%, 29   | 5, 0.018%, 40  |
| Apple M5 Ultra (Metal 4 NAX)         | 32, 0.118%, 43      | 20, 0.074%, 26  | 39, 0.144%, 55 |
| the Neural Engine (M4 Pro, M5 Ultra) | 18, 0.066%, 165     | 17, 0.063%, 132 | 9, 0.033%, 70  |
| the X2 Elite's NPU                   | 15, 0.055%, 92      | 9, 0.033%, 38   | 17, 0.063%, 76 |
| the X Elite's NPU                    | 20, 0.074%, 101     |                 | 11, 0.041%, 72 |
| the S24's NPU                        | 20, 0.074%, 103     | 9, 0.033%, 41   | 11, 0.041%, 75 |

The NVIDIA GPUs run tier 1 and give one transcript between them, as the two
Macs' Neural Engines do, and are 2.2 to 4.2 times their machines' CPUs, so
their default puts the encoder on the GPU. The Neural Engine is 1.5 to 2.2
times the Macs' CPUs, and the NPUs 1.3 to 6.9 times their CPUs. The other
GPUs measured leave these models on the CPU: the Radeon 8060S takes the
diarizer alone; the Radeon 880M, the Adrenos X2-85 and X1-85 and the Pi 5's
V3D timed at 0.66, 0.15, 0.11 and 0.02 of their CPUs' rate; and the Iris
Xe timed either side of the bar from one run to the next (gpu/CLIMB.md,
2026-12-12).

The compiler moves the speed and never the transcript, by as much as a
tenth: on a Sapphire Rapids Xeon, `amx-int8`'s first loop ran 22.8x built
by gcc 15.2 against 24.8 to 26.0x by gcc 13.3, where gcc 15 spilled it to
memory (backend/avx2/CLIMB.md, the pipelined loop), which is why a tuned
kernel is benched under two compilers.

The default thread count is one a physical core of every kind (a second
thread on an SMT core adds nothing), of those the process may run on
(`taskset`, `CPUAffinity=`, a container's CPU set, `start /affinity`), and
on Linux no more than the CPUs' worth of time a cgroup v2 gives it
(Docker's `--cpus`, a Kubernetes CPU limit, `CPUQuota=`; core/os.c,
quota_cpus); a chip's slower cores take fewer of each pass's items and
still add their share. On 8 threads or more `pk_asr_run_chunks` runs up to a chunk for each
four threads at once, each on its share of them, and gives them to its
caller in order, the same bits: one transcription's passes each wait for
their slowest item, and on many cores they wait more than they work. These
lanes took an M5 Ultra's AliceBench from 201x to 407x (v2, 2026-11-02,
backend/avx2/CLIMB.md); on a Pi 5 two lanes of two threads were no faster,
so a Pi runs one.

`make PROFILE=1` says which stage moved. On the M4 Pro at eight threads the
feed-forward modules' int8 products are about half of the encoder's time
and the attention's float products and q k v about a seventh each (v2,
test.wav's minute); the int8 product runs at about 2.0 T multiply-adds a
second on the M4 Pro's SME units (backend/neon-dp/CLIMB.md, 2026-11-23), 19
multiply-adds a cycle of SDOT's 32 on an A76, and 47 of VNNI's 64 on a
12900HK P-core. backend/\*/CLIMB.md has every measurement the kernels and
the defaults rest on.

## Why int8

A 0.6B model in float32 is 2.5 GB, and a Pi 3 has 0.9 GB.
`tools/quantcheck.py` runs the model in float32 with its matrices, and the
activations entering them, rounded each way, over LibriSpeech's 200, and
reports `dlogp`: how much less likely the rounded model finds float32's own
decisions, per decision, a paired measure much finer than WER. On v2
(transcripts changed, dlogp, the encoder's error):

- int8 weights with a scale a row, and int8 activations in blocks of 32: 7,
  -0.012, 3.4%. These are the files' numerics.
- the same activations with a scale a row: 20, -0.080, 10.4%. The loss is
  the feed-forward modules' inputs (-0.060 for the second matrix's, -0.030
  for the first's), where q, k, v and the positions cost nothing
  measurable; so the encoder's activations are in blocks and the decoder's
  and the joint's, which lose nothing, a row at a time.
- fp16 weights: 0, -0.00001, 0.05%. 4-bit weights (ggml's q4_0, q4_K): 36
  and 31, -0.25 and -0.20, 20% and 18%; on v3 over FLEURS 4-bit is 4.76%
  WER against float32's 4.41%, with 127 of 360 transcripts changed, which is
  why the files are int8.

Cohere's files keep the same rule (docs/COHERE.md, "The quantization: int8
everywhere"), and so does the diarizer's (docs/DIARIZATION.md, "Why
int8").

Blocks of 64 halve what the blocks cost for a little of that nearness, and
are the fast mode's (`--fast`, `pk_asr_set_fast_mode`): v2 over LibriSpeech
7 transcripts not float32's (4 at 32), v3 over FLEURS 49 (45); 3.9 to 7.3%
faster where the int8 product is a dot product (SDOT, VPDPBUSD), 3.2 to
5.5% on a Pi 3 or 4, 1 to 3% with VPMADDUBSW (backend/avx2/CLIMB.md and
backend/neon/CLIMB.md, 2026-10-29). The default stays the transcript
nearest float32's.

The attention's own three products stay float: int8 there moved nothing
measurable on v2, but on v3 over FLEURS it took dlogp from -0.024 to -0.041
(t -5.4), for a stage that is about an eighth of the time.

The integer sums are what make every backend agree: a block's 32 products
add up to the same int32 in any order, so SDOT, SMULL, VPMADDUBSW and
VPDPBUSD each take them their own way, and only the one fused multiply-add a
block that scales the sum is fixed (backend/kernels.h).

## The Neural Engine and NPUs

Apple's Neural Engine (`make ANE=1`: Core ML, on Apple silicon with macOS 15
or iOS 18 and later, its encoder a compiled Core ML model, `.mlmodelc`) and
a Snapdragon's Hexagon NPU (`make QNN=1 QNN_SDK=...`: QNN loaded at run
time, on Windows on a Snapdragon X Elite or X2 Elite and Android on a
Snapdragon 8 Gen 3, 8 Elite, 8 Elite Gen 5 or X Elite, its encoder a QNN
graph compiled for the chip, `.qnn`) can run the encoder, most of a run's
work, and leave the CPU nearly idle: on a Snapdragon X Elite ten minutes of
speech took 4.2 s with the encoder on the NPU and 2.3 s of CPU time, and
4.7 s on the twelve cores and 51 s of theirs (tools/qnn/CLIMB.md,
2026-11-08). Their arithmetic is fp16, so a transcript can differ from the
CPU's, and from one chip's to another's ("How fast" has each one's
distance). The features, the VAD and the decoder stay on the CPU, and a
build with either computes what a default one does, bit for bit (check-c),
unless a run is given an encoder, or a slim model, which has none of its
own.

An NPU's edition of a model is its slim file, which leaves the encoder out,
and the encoder made for that hardware. `./piquito-c models` says which
edition this machine and this build run, and prints the commands that fetch
it; `--all` lists every edition, from models.json, the catalog the Piquito
app builds from too. An edition models.json calls a preview is never chosen,
and runs where `--encoder` names its encoder. `--cpu` runs a whole model's
own encoder, `--npu` means the NPU or nothing, `--encoder FILE` names an
encoder, and `-v` says where it ran. A QNN graph runs on its own chip and on
another of the same Hexagon with at least its VTCM. In the library,
`pk_asr_use_encoder`; examples/README.md has it from Python, Go, Rust and
Node.

Which transcriber a person starts on is core/editions.h's `ed_best`, which
the apps mirror: of the models offered for their languages, those that run
well on the device (2 bolts or more: 20x real time at the speed probe's
estimate for an edition on the CPU or GPU, where the apps have run it on
the device, else models.json's `speed`, a CPU class's slowest device or an
NPU's reference device: docs/PROBE.md), then the most
accurate by units, which count only the part of a model's gap to the best
that an internal set of everyday recordings is sure of (models.json's
`meter`, written by that set's tools/everyday.py), then the fastest, then
the smaller download; where none runs well, the fastest, then the most
accurate. It replaced, in 1.1, a rule of the smallest download
stepped up for 1.5 fewer errors in 100 where a larger model ran fast,
whose German list showed nano recommended at 4 dots above three 5-dot
models; tests/best.tsv has its answer on each device. The bolts the lists
show are `pk_probe_bolts` (core/probe.h): a model's speed beside the
fastest of the list's, with absolute guardrails, where the probe has run,
so that a Pi does not show every model at 1 bolt nor an M4 Pro every model
at 3 (docs/PROBE.md, "Display bolts vs. runs_well"); "runs well" stays
20x, and "the fastest" of the most accurate is counted in those bolts, so
the reason agrees with the list beside it.

On a Mac the Command Line Tools are enough: `make ANE=1`, then
`./piquito-c models`. The first time a program runs the encoder, Core ML
compiles it for the Mac's Neural Engine, 9 s on an M4 mini, and keeps that
in /Library/Caches/com.apple.aned, about 0.6 GB a program, which only the
system clears.

On Windows on a Snapdragon, MSYS2's CLANGARM64 shell builds against
Qualcomm's AI Runtime SDK, QAIRT. Its license lets an application carry
QNN's runtime but not a source tree, so libpiquito ships none of it. QAIRT 2.51
is one public zip of 2.97 GB, with no login; a build takes its headers, and
a run four of its files:

```sh
pacman -S --needed libarchive    # bsdtar, which takes from a zip what it is asked for
curl -fLO https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.51.0.260929/v2.51.0.260929.zip
q=qairt/2.51.0.260929
bsdtar -xf v2.51.0.260929.zip -C ~ $q/include/QNN $q/lib/aarch64-windows-msvc/{QnnHtp,QnnHtpV73Stub}.dll $q/lib/hexagon-v73/unsigned/{libQnnHtpV73Skel.so,libqnnhtpv73.cat}
make QNN=1 QNN_SDK=~/$q
cp ~/$q/lib/aarch64-windows-msvc/{QnnHtp,QnnHtpV73Stub}.dll ~/$q/lib/hexagon-v73/unsigned/{libQnnHtpV73Skel.so,libqnnhtpv73.cat} .
./piquito-c models             # the X Elite's edition: in models/, the lines it prints
./piquito-c -v talk.wav        # "... the encoder on the Hexagon NPU (models/...x1e80100.qnn)"
```

V73's files are the X Elite's; the X2 Elite takes V81's. The four go
together: beside piquito-c.exe, beside a program that links libpiquito.a, or
beside libpiquito.dll, or in a folder on PATH, but never in the current
folder. Without the skel and its .cat beside QnnHtp.dll the NPU runs its
driver's own older QNN, which refuses the graph ("Can't read future blob"),
and the error says which is missing. An X Elite's FastRPC writes
`DSP_INFO UNSUPPORTED_KEY` lines to stderr the first time a process
reaches the NPU, which piquito-c sends to NUL unless `PIQUITO_QNN_LOG` asks
for QNN's messages (core/cli.c, hush_begin).

## GPU acceleration

On Linux and Windows, `make` builds two GPU APIs into libpiquito, CUDA and
Vulkan, and on macOS arm64 it builds Metal 4 (`METAL=1`; `METAL=0` leaves it
out). A model's accelerator runs on the first API that takes the GPU
(`gpu/gpu.c`): CUDA is tried first on NVIDIA sm_80+, Metal 4 on Apple Silicon
macOS 26+, and Vulkan on any other GPU (or an NVIDIA GPU CUDA does not take).
Where none takes the GPU, the CPU runs the model.

Metal 4 (`METAL=1`, default on macOS arm64) compiles against the system `Metal`
and `Foundation` frameworks with no Xcode Metal Toolchain at build time:
`gpu/gen_mtl.py` bundles `gpu/metal/*.metal` (MSL 4.0) into
`gpu/kernels_mtl.h`, which the driver compiles and caches at run time via
`newLibraryWithSource:`. Its tier (`tier1-w8-bf16`) unpacks `.pkf` int8 weights
to row-major unified memory in parallel and multiplies against bfloat16
activations via `MetalPerformancePrimitives` (`mpp::tensor_ops::matmul2d`) with
FP32 accumulation across all six model families (`gpu/mtl_parakeet.m` for
Parakeet TDT and Haas TDT, `gpu/mtl_diar.m`, `gpu/mtl_cohere.m`,
`gpu/mtl_gigaam.m`, `gpu/mtl_qwen.m`), including full GPU decoders for Cohere
and Qwen3-ASR/ForcedAligner and direct `device bfloat` NAX FlashAttention on
Apple10+ GPUs. On startup it runs a ~2 ms
64×64×64 numerical sanity check and deterministically auto-adopts `Apple10+`
GPUs (M5/M6/A19+ per-core Neural Accelerators, measured 1.9–5.4× faster than
CPU SME2 from Base M6 to M5 Ultra in `gpu/CLIMB.md`) so transient background
GPU load cannot flip runs back to the CPU; pre-M5 `Apple9` GPUs (M4) stay on
CPU/ANE unless forced with `--gpu` or `PIQUITO_GPU_TIER=1` (which also runs the
timed GMAC/s probe). `ANE=1 METAL=1` builds coexist cleanly (`--npu`, `--gpu`,
`--cpu`): left to choose, a run takes the Neural Engine's encoder where it is
beside the model, except on a GPU fast enough to outrun it (`pk_gpu_info.asr`
2: the M5 Ultra and not the M6; `gpu/CLIMB.md`, 2026-12-23). Like CUDA and
Vulkan, Metal bounds every command buffer wait, marks a
stalled device lost without destroying live handles, and reopens up to three
times per process before falling back to the CPU (`tests/lostcheck`).

CUDA (`CUDA=1`; `CUDA=0` leaves it out, and it is off on macOS, Android and
32-bit targets) needs no CUDA toolkit to build or run. `gpu/gen_ptx.py`
compiles `gpu/cuda/*.cu` with clang and llc into one PTX bundle for sm_80,
kept LZ4-compressed in `gpu/kernels_ptx.h`. A run opens the driver's own
`libcuda.so.1`, or System32's `nvcuda.dll`, only if it is there. The driver
compiles the PTX for its GPU on the first run after an install or a driver
update (about 1 s on a 9950X) and caches it. PTX alone, with no compiled
code for each architecture, is the choice for 1.0. CUDA's one tier is int8
tensor-core products on `PK_Q8` weights. Its transcripts are not ref's
bits: three products split K, and the attention runs in TF32. Their
distance from the CPU's is in Vulkan's band (`gpu/CLIMB.md`, 2026-12-13,
"CUDA against the CPU"). A host program's own CUDA context is current
again after every call into libpiquito.

Vulkan (`VULKAN=1`; `VULKAN=0` leaves it out, and it is off on macOS, which
has SME2 and the Neural Engine, and on Android) needs no Vulkan SDK (SPIR-V
embedded in `gpu/shaders_spv.h`, the declarations it uses in
`gpu/vk_min.h`), and a run opens `libvulkan.so.1`, or System32's
`vulkan-1.dll`, only if it is there. On either API a missing driver, too
little memory or a slower GPU leaves the work to the CPU.

On first use a cached micro-benchmark compares the GPU with the CPU, the
same measurement of the CPU for both APIs (`pk_gpu_cpu_gmac`). CUDA times
its one tier; Vulkan times every device across three tiers: tier 1, FP16 cooperative matrices; tier 2, int8 dot
products on `PK_Q8` weights, half the memory; tier 3, `f16vec2` (Vulkan
1.2). Tier 1 is taken where it runs within 85% of tier 2, and tier 2 where
FP16 weights would fill more than 85% of the memory. Each model is adopted
on its own, where the GPU wins for it, by the same rules on both APIs:

- **A discrete GPU** is adopted for all three when it beats the CPU by 1.35
  times or more.
- **A unified GPU recorded in `gpu/CLIMB.md`** (`k_unified_devs` in
  `gpu/vk_device.c`) runs a 2 ms correctness check on its tier, with no
  timed race, so its verdict does not move with the load: NVIDIA's GB10 and
  N1X, AMD's Strix Halo, 880M, 780M and 680M, Intel's Iris Xe (Vulkan 1.4
  and 1 GB of UMA, 1.4 to 2.3 times on the recognizers; gpu/CLIMB.md,
  2026-12-16) and Arc 140V and 130V (2.0 to 2.8 times; 2026-12-20) take the
  recognizers and the diarizer, AMD's Vega 8 the diarizer only, and
  Snapdragon's Adreno X1 and X2 nothing.
- **An unlisted unified GPU** with Vulkan 1.4 and 1 GB of UMA takes the
  diarizer when its timed race beats the CPU by 1.50 times or more, and the
  recognizers too when that race is 1.50 times on matrix cores (tier 1, or
  an exact tier 2 on WMMA) or 2.80 times on scalar `dot4x8`. The race is
  short, and a laptop CPU's burst can outrun its sustained speed: Lunar
  Lake's read 1.5 times against its Arc 140V and lost to it 2.6 times on a
  whole chapter, which is why the 140V is listed.

The encoders run end to end on the GPU (`gpu/vk_parakeet.c`,
`gpu/vk_cohere.c`, `gpu/vk_diar.c`), chunks batched up to 4 and the CPU's
decoder overlapped with the next encode (`core/asr.c`). A one-shot run pays
0.35 to 0.55 s of driver start and weight upload, which long recordings,
several files, piquito-server and the apps spread out (break-even about 1.5
to 2 minutes on a GB10); `--cpu` is quicker for a short clip.

A Parakeet encode is one submission where the GPU finishes it in about 0.1
s and several of that size where it does not, because a driver may stop a
submission that runs for seconds; each submission's last command is a
four-byte copy the host reads back, and one that never made it is a failed
encode, which the CPU then runs (`gpu/CLIMB.md`, 2026-12-03, "A submission
cut off"). A device that failed a submission is treated as lost: nothing
more is sent to it or destroyed on it, since Windows resets a GPU it finds
not answering and a driver may never return from a destroy on the device it
lost, and the CPU finishes what was running. The next transcriber or
diarizer opens a new device, up to three times in a process, so a program
that stays up is back on the GPU without a restart (`gpu/CLIMB.md`,
2026-12-12). CUDA bounds each wait the same way, and past its third
reopening it leaves the GPU to Vulkan.

`--cpu`, `--gpu` and `--npu` each name where the encoder runs, one at most,
and mean that device or nothing: piquito-c says why and exits 1 where it
cannot, and never runs another quietly. A GPU that fails partway through a
`--gpu` run leaves the rest to the CPU, so the output is whole, and the run
says so and ends 1. Without one it chooses (an NPU's edition that is all
here, else a GPU the probe adopts, else the CPU) and `-v` says which.
`PIQUITO_GPU=0` keeps every model of the process off the GPU, whatever a
program built on the library asks, for a machine whose GPU driver fails
under a program that has no `--cpu` to give. In the library,
`pk_gpu_describe` reports the probe without loading a model,
`pk_asr_set_gpu` and `pk_diar_set_gpu` choose for an instance, and
`pk_asr_gpu_open` and `pk_diar_gpu_open` open the GPU at once, for a
program that must say what it runs on before any audio arrives
(`tests/gpucheck`). `gpu/CLIMB.md` has the shaders' design, the accuracy
tables and each board's measurements.

## Environment variables

What a run does is said on the command line, or through the library's
calls. The environment holds three settings, and switches for testing.
Each takes what is listed and nothing else: `pk_model_load` refuses a model
where one holds anything other (`PIQUITO_GPU=off`, say), so a switch
misspelt is not a run believed switched (`core/env.c`).

| Setting                  | Read by     |                                                                         |
| ------------------------ | ----------- | ----------------------------------------------------------------------- |
| `PIQUITO_MODEL=FILE`     | piquito-c   | the recognizer's model, where no `-m` names one                         |
| `PIQUITO_QNN_CACHE=FILE` | piquito-c   | where `--npu` keeps a graph it builds, and finds it the next time       |
| `PIQUITO_GPU=0`          | the library | every model off the GPU, whatever the program asks ("GPU acceleration") |

The switches pin what the library would have chosen, or show its working;
they are for a check or a measurement, and may change between versions.
`PIQUITO_KERNELS=NAME` picks the CPU backend, by the name `piquito-c info`
prints. `PIQUITO_GPU_DEV`, `PIQUITO_GPU_TIER` and `PIQUITO_GPU_BATCH` pick the
GPU, its tier and the chunks encoded together: the device's number is in
the list of the API that opens it (CUDA's on an NVIDIA GPU CUDA takes,
Vulkan's otherwise), tier 1 is CUDA's where CUDA opens the GPU, and tiers 2
and 3 are Vulkan's alone. `PIQUITO_GPU_CUDA=0` leaves every GPU to Vulkan, as
a build without CUDA would, to measure Vulkan on an NVIDIA GPU.
`PIQUITO_GPU_CHECK=1` runs the CPU's encoder beside the GPU's and prints how
far apart they are, `PIQUITO_GPU_PROFILE=1` each encode's time, and
`PIQUITO_GPU_STALL=N` makes the Nth wait for the GPU a stall it gives up on,
for a check. `PIQUITO_COHERE_BATCH` (1 to 16) and
`PIQUITO_COHERE_LANES` (1 to 4) set the Cohere chunks decoded together and
encoded together on the CPU; `PIQUITO_QWEN_BATCH` (1 to 16) and
`PIQUITO_QWEN_LANES` (1 to 4) do the same for Qwen's CPU decoder,
encoder+prefill, and forced aligner. `PIQUITO_ANE_INFLIGHT` (1 to 4, 2),
`PIQUITO_ANE_LOG=1` and `PIQUITO_ANE_CPU=1` (Core ML's CPU alone, the state
an M1 iPad was in on 2026-12-15, for a check: tools/ane/CLIMB.md) are the
Neural Engine's; `PIQUITO_QNN_CHECK`,
`PIQUITO_QNN_LOG` (1 to 5), `PIQUITO_QNN_PROFILE`, `PIQUITO_QNN_LAYERS=K` (the
graph through layer K, to find where the NPU's numbers leave the CPU's) and
`PIQUITO_QNN_TARGET` (a graph for another chip) are QNN's. core/env.c has
each and what it takes, but for `PIQUITO_KERNELS`, `PIQUITO_QNN_LAYERS` and
`PIQUITO_QNN_TARGET`, which are checked where they are read.

## Transcribing a recording

The library has two ways in, a low level and a high one.

**The low level** is `pk_asr_run`: samples in, tokens with their times out,
all of the samples through the encoder at once. Its transcript is the
model's transcript of exactly those samples (NeMo's, bit for bit, for
Parakeet), and it does nothing else. Beside it are the blocks everything
else is built from, each as plain: `pk_vad_probs` and `pk_segments`
(Silero's VAD and its speech segments), `pk_chunks` (a recording cut into
chunks), and `pk_asr_run_chunks` (chunks transcribed, each chunk's decoder
beside the next one's encoder, several chunks at once where there are
threads for it). examples/transcribe.c is a page of it.

**The high level** is `pk_asr_transcribe`: a recording of any length in,
each chunk's tokens out as soon as the chunk is done. The recording is a
`pk_audio`, its length and a function that reads a stretch of it, so that
an hour need not be in memory at once; one still being decoded has no
length yet and a `wait` ("While the file is still being read"). It does, in
order:

1. **Finds the speech.** Silero's VAD gives a probability of speech every
   32 ms, and `pk_segments` turns them into segments as Silero's
   `get_speech_timestamps` does. Silero ends a segment at a pause of 160 ms;
   the chunks are cut between the same segments ended at 64 ms, and the
   retry goes by Silero's. Silero's encoder runs over the transcriber's
   threads and only its LSTM on one: the same probabilities, 1.9 times as
   fast on 16 threads and on a Pi 5's 4 (backend/avx2/CLIMB.md,
   2026-11-02).
2. **Cuts the recording into chunks** of at most 30.72 s (`--max-chunk`),
   at the last pause that fits, half way into it and at most a second into a
   long one, the rest of the silence left out. 30 s is where the error rate
   is as low as whole recordings' ("Long recordings"), and 30.72 s is 3072
   mel frames, the length the Neural Engine's encoder is built for.
3. **Keeps what lies between the speech** ("Between the speech").
4. **Transcribes each chunk** as `pk_asr_run` would, the same bits, the
   search over one chunk running beside the next chunk's encoder (1.2 to
   5.6% less time where there are more than four cores), and joins chunks
   heard past their cuts ("Where chunks meet").
5. **Hears dropped speech again** ("When the model drops speech"). This
   and the context are where the high level leaves the model's transcript,
   on purpose; `--no-context` and `--no-retry` leave them out, and each
   chunk is then `pk_asr_run`'s.
6. **Hands each chunk to the caller** as it is done, with its place in the
   recording, its tokens and how far the run has got; the caller's function
   returns nonzero to stop the run.

`pk_steps` is the high level with the transcribing handed to the caller,
for one that runs it on threads of its own, such as a server dealing
several recordings' chunks among its workers: `pk_steps_new` does steps 1
to 3, the caller hears each job with `pk_asr_run` on any transcriber, in any
order, and hands it back with `pk_steps_put`, and `pk_steps_take` has the
chunks in order, the bits `pk_asr_transcribe` gives.

### Where chunks meet

The model writes a chunk as one utterance, so a cut in mid-sentence gets a
period, and the chunk after it a capital. At 30 s chunks, v3 ended a
sentence where the whole recording's transcript goes on at 7% of long40's
cuts (LibriSpeech test-clean, 40 recordings, 2.6 hours) and v2 at 10%; in
26 English recordings of court arguments, interviews and press conferences
(89 minutes), v3 at 19% and v2 at 37%.

So a chunk whose cut falls in a silence under a second is heard with 2 s of
the recording past the cut, and keeps the words that start before it. The
next chunk opens where the cut is. Up to the first of its first four words
that agrees with one of the last chunk's copies (the same letters, case and
punctuation aside, starting within 4 encoder frames), the chunk opens with
the last chunk's words, and that word takes the last chunk's letters where
the two differ in case alone. That takes out the capital, and a word beside
the cut that the next chunk wrote again or in part. Where a cut falls inside
the last chunk's last word and the next chunk opens with the same letters,
starting before the last chunk's copy ends, the copy goes. The retry does
not hear again what the last chunk's words cover. False sentence ends at a
cut went from 22 to 10 on long40 and from 36 to 7 on the talks with v3, and
from 70 to 2 on the talks with v2, for 5.1% and 7.3% more audio heard. The
chunks are cut at pauses of 64 ms rather than Silero's 160 ms, since
conversation goes 10 to 21 s without a 160 ms pause: 9% fewer chunks on the
talks, false ends level. Case is set aside by pk_fold (core/letters.h), the
fold the sentence rules read capitals by, which knows GigaAM's Ə, Ә, Қ and the
rest of its Cyrillic, Armenian's capitals, Romanian's Ș and Ț, Greek's
accented capitals and Vietnamese's toned vowels; the seam's own fold before
it, of Latin, Greek and basic Cyrillic alone, left those unmatched. The
change moved no transcript over 3,783 seams (2026-12-20): GigaAM on its 21
sets run together, Ultra and v3 on their ten, AliceBench and long40, and nano
on its eight, long40 and 80 minutes of Greek and Vietnamese from an internal
set of everyday recordings.

Rejected, on the same recordings: 2 s heard before the cut too (a window
that opens inside speech makes the model drop it: 22 of 386 chunks lost 771
words); the search carried over the cut in the last chunk's state (the
model then writes nothing for a window's first seconds, in 102 of 350
chunks); whole speech segments either side of the cut (v2's false ends on
the talks 19% for 17% more audio); cutting at the longest silence in the 8 s
before a chunk is full, or at pauses planned over the whole recording (no
fewer false ends on the talks); 1 s past the cut (v2 kept 15 false ends on
long40) and 3 s (no better than 2, for 11.4% more audio).

### When the model drops speech

Parakeet now and then writes nothing for speech it plainly hears. It is the
model's failure: NeMo 3.0's own float32 transcription of AliceBench chapter
8's first chunk with v2 is empty too, and blank beat the next word at every
frame the search visited. Heard again on its own, each such stretch gives
its words. So the high level hears a stretch again, once, when:

- no word of the chunk covers it, and Silero heard at least 2 s of speech
  in it, or 1 s where it follows the end of a sentence or ends the chunk.
  A sentence's end is . ? or !, or a mark a script has of its own (。 ？ ؟).
  At 1 s inside a sentence, a FLEURS Polish "km" left a second that gave its
  words twice; at 2 s between sentences, six of AliceBench's chunks lost
  words that 1 s gets back.
- its speech is no more than 4 dB quieter than the recording's speech, or
  3 dB quieter than its chunk's. What the model drops is the voice the rest
  of the recording is in, and hearing a quieter voice in the background
  again puts the background's words in: on long40 with three other readers
  mixed in at 10 dB, hearing every stretch again took v2's WER from 3.82% to
  5.48%, the gate keeps it at 3.86%, and v3's falls from 14.35% to 7.99%.
  The chunk's 3 dB catches a passage read softly (AliceBench chapter 9, 4.9
  dB under the chapter).
- the stretches heard again for nothing so far are under a fifth of the
  recording, or a chunk if that is more, since music that Silero takes for
  speech gives no words however it is cut. A stretch that gives words costs
  none of that budget.

A chunk that gave no words at all is heard again in two halves, cut at its
quietest 300 ms within its middle third. On AliceBench the retry gave v2 177
more words and v3 181, WER against the book from 2.55% to 2.18% and from
3.00% to 2.46% (2026-11-02); over 1,224 recordings of LibriSpeech and FLEURS
it changed no transcript (`tests/wercheck.py --retry`). core/transcribe.c's
comments carry the same measurements.

A stretch heard again is a transcript of its own. Its first token starts a
word whatever its piece, with a space before it in the text, and so does
the chunk's own first token, unless it is a mark that closes the word
before it. GigaAM writes its space as a piece before every word but the
first of what it hears, so a stretch's first word ran into the word before
it (`Gracias,Pues`, `ойлайды.Бұған`). Over GigaAM's 20 FLEURS and Common
Voice sets run together (not English) that split 179 words, and WER fell
from 31.70% to 30.42%. Parakeet's and Cohere's first pieces carry their
space, and their JSON is as before (docs/GIGAAM.md, "A stretch heard again
starts a word"). Haas's carry it into Japanese, which has none, and the joined
text leaves it out there (docs/HAAS.md, "Stretches joined").

A stretch ends where the chunk's next word starts as the model wrote it,
and GigaAM writes the first word after a pause late: against Parakeet
Ultra's times, 0.48 s at the 95th percentile over FLEURS and 0.50 s at the
99th over conversation and parliament speech, where inside speech the
median is 0.04 s. So a GigaAM stretch holds the start of that word's sound
and wrote it again (`Weil man | Weil man eigentlich`, `Señora Pres | Señora
Presidenta`). Its last words, up to four, go where they are the chunk's
words from the stretch's end, the last whole or its first three letters or
more, starting within 0.5 s of the chunk's copy; further off, the words
were said twice. Over 6,519 everyday recordings where GigaAM's retry changes
the text, such copies went from 56 to 12 and WER from 15.85% to 15.83%
(17.24% with no retry). Ultra's retry wrote such a copy at 2 of 83
stretches and nano's at none of 3, so theirs stay whole (docs/GIGAAM.md, "A
stretch heard again ends before the chunk's next word").

A word's mark can come long after its letters, at the end of speech the
model dropped: on a Snapdragon X Elite's NPU and on the Neural Engine,
GigaAM wrote the comma of "возраста" 10.12 s after it, just before the next
word, and the 14 words between were lost, since the time no word covers
was measured from the word's end, its comma's. So a stretch also runs from
a word's letters to its first mark after them, heard again with 2 s of
Silero's speech in it whatever the mark, as inside a sentence, and where
the chunk writes a closing mark at a stretch's end the stretch's own
closing marks go, so that it reads `ночь, когда` and not `ночь., когда`. A
mark 2 s or more late is rare: 0.17% of GigaAM's words over an internal
set of everyday recordings, 0.04% of Ultra's and 0.06% of v3's over 536 of
them, none of Cohere's, whose marks have no time of their own. GigaAM's
errors went from 34,368 to 34,271 over 12,772 everyday recordings (29
changed: 21 fewer, 6 more) and from 6,499 to 6,425 over its 21 sets run
together, where Uzbek's rose from 448 to 487, new stretches that gave
nothing using up the budget before later ones that gave words; v3 gained 3
recordings, and Ultra's transcripts are unchanged (docs/GIGAAM.md, "A
word's mark written late").

Cohere Transcribe 2 drops speech where the recording changes language
inside a chunk, 4 to 11 s at a time, and that speech can be far under the
recording's level, so for Cohere a stretch of 4 s or more of Silero's
speech with no word is heard again whatever its level, inside the same
budget. On 5.5 hours of English, AliceBench among it, nano heard nothing
again and the 2B one stretch; on 12 recordings with another language
spliced in, every gap `pk_marks` found was heard again and written
(docs/COHERE.md, "A language that changes mid-chunk").

### While the file is still being read

A `pk_audio` with no length yet (`n < 0`) has a `wait`, which the library
calls to say how far it needs the recording to be readable. The transcript
is the one the recording read whole gives, token for token, because almost
nothing needs the whole recording: the VAD is causal, the segments are
Silero's state machine, and a chunk is sure once the first segment that
does not fit in it is known. The retry is the exception: it is measured
against the whole recording's speech and paid from its budget, so a chunk
that may have one is marked `provisional` when it first comes and comes
once more after the last chunk (8 of 391 chunks on AliceBench with v2).
tests/growcheck holds it to the whole recording's tokens. A 39.5-minute
podcast behind a decoder at 88 times real time was done 0.3 s after the
decoder (9950X, v2, 2026-11-19). `piquito-c` transcribes a pipe this way;
with `--speakers` it copies the pipe first, since the diarizer runs before
the recognizer.

## Long recordings

The encoder hears a chunk whole, its attention over every frame, so its
work grows with the square of the length. Over 12 LibriSpeech chapters
stitched into recordings of 1.5 to 5 minutes (`tools/corpus.py longform`,
45 minutes), 30 s chunks gave v2 1.58% (the whole recording's 1.58%) and v3
2.06% (whole, 2.24%), where 10 s gave 1.80% and 2.27%. At 60 s one chunk
came out as its last sentence alone, in NeMo's float32 and the float64
reference too, a reason not to hand the model long stretches; at 30 s it did
not happen once over every speaker of test-clean.

### Between the speech

Silero hears voices, not words: of a 4.6-minute song sung over a
synthesizer it found 30 s of speech. So what lies between the speech chunks
is transcribed too, in the fewest pieces of at most `--max-chunk`, all of a
length; of that song v2 gives 458 words where it gave 118 with the gaps
skipped, and NeMo's transcript of the whole has 453.

A silent piece (no 32 ms of it within 50 dB of full scale) is left out, and
so is one shorter than 3 s, of which the recognizer makes words out of
anything: of 28 random pieces of 7 instrumental tracks by Kevin MacLeod
(incompetech.com, CC BY 4.0), v2 wrote words for 27 of the 1 s ones and none
from 3 s, v3 for 12 of the 1 s ones, 3 of the 2 s ones and at most 2 of any
longer length.

A gap's cuts fall where they fall, since Silero cannot say where its words
are, so each piece is heard 2 s past its cut and keeps the words that start
before it, and a piece of 1 to 3 s that is not silent is transcribed where
the whole 2 s past it is there, heard on into the speech after it. Where a
speech chunk ends and a piece begins, nothing is heard past the cut, and a
word cut there comes out whole from the one and as its end from the other
("misunderstood. | Understood my role"). So the piece's first word goes
where its letters are the end of the last word's, three or more and fewer,
it starts in the piece's first five encoder frames (0.4 s), and that word
ends within 0.4 s before the cut. Of 37,537 places where two pieces met
(AliceBench and long40 heard as one gap, v2, v3 and Ultra, 2026-12-03), 121
first words were the end of a word cut in two, all in frames 0 to 4, and 10
were said, 6 of them from frame 5 on. Runs of three words or more lost in
six decodings of four songs went from 45 to 32 words with v2 and 38 to 23
with v3.

Rejected: a speech chunk heard 2 s past its end where music follows (the
model drops speech from a window that ends in music); a short gap given to
a speech chunk whole (the window opens or ends in music, and v2 and v3 left
out 47 and 72 more words); a gap's cuts moved to its quietest 96 ms (the
songs' lost runs went from 32 to 52 words with v2); a short piece with
nothing past it at a recording's end ("Mm-hmm" and "Yeah" at the ends of 6
of long40's recordings); and the cut word's rule wherever a chunk is heard
to its cut alone (at a pause of a second it took out an "And" that was
said).

## Streaming

`--stream` reads its input as it arrives and transcribes each stretch of
speech when a pause of `--pause` ends it (VADIterator, Silero's streaming
state machine); only what Silero calls speech, so a live input's singing is
not transcribed. The pause trades how soon a line appears against how much
the model hears at once: on the long-form set, 1000 ms gave v2 1.66% and v3
1.89%, 100 ms 3.10% and 4.02%, 2000 ms 1.68% and 1.73%.

## Captions

`--srt` and `--vtt` write a subtitle track from the words' times: lines of
42 characters at most, one or two to a cue, each cue shown from its first
word until a little after its last. Every possible cue is laid out and
timed, and the track is the cheapest path through all of them
(core/captions.c, after docs/caption-spec.md): a long pause is always a
cut, a sentence's end or a comma is a good one, a cue shorter than a second
or faster than 20 characters a second costs, and in English no cue or line
ends on "the" or "to", or splits "going to" and the other semi-modals. A cue
that a pause of a second cuts in mid-sentence ends in an ellipsis, as the
Netflix and DCMP style guides mark a pause.

Japanese, Chinese and Korean take Netflix's line length and reading rate:
16 full-width characters a line (18 in Chinese at need), and at most 9, 11
and 14 of them a second, a Latin letter, a digit or a space counting half.
A line of Japanese breaks where the writing shows a phrase starting, after
hiragana and before a Chinese character or katakana: 194 of the 208 line
and cue ends in Cohere nano's subtitles of FLEURS's 60 Japanese recordings
(docs/COHERE.md, "Text that is not European").

Parakeet v3 and Ultra do not say which of their 25 languages they heard, so
`pk_language_guess` (core/language.c) scores each language by how many of
its 100 commonest words the transcript uses, a word weighing more the fewer
languages share it, and answers when one leads by half again; the table
uses data derived from FLEURS (google/fleurs, CC BY 4.0; tools/langwords.py
counts it). On FLEURS transcripts the table never saw, no text of 20 words
or more is called English by mistake, and English is found 99.6% of the
time at 20 words and always from 50 (`tests/langcheck --eval`). Japanese,
Chinese, Korean, Arabic and Vietnamese are told by their writing: 703 of
FLEURS's 707 dev transcripts in the five, none wrongly
(`tests/langcheck --scripts`). So are GigaAM's Armenian and Georgian, and
nine more of its languages by the letters of their alphabets that the 25
do not write, before the commonest words are counted: Belarusian, Kazakh,
Kyrgyz, Tatar, Bashkir, Tajik, Azerbaijani, Turkmen and Uzbek (by its o'
and g'). Of GigaAM's transcripts of 540 recordings in the nine, a sentence
each, 311 are told and one wrongly, a Bashkir sentence whose letters are
all Tatar's too, and as texts of 50 words 143 of 145; the 25's held-out
texts are each called what they were before (`tests/langcheck --guess`).
Its 1,400 recordings, each language's run together, are each called their
language, where 11 of the 21 were called another or nothing.

The track is the library's `pk_captions`, which the apps' subtitles come
from too. piquito-c gives it the language `--language` told the model, else
"en" for v2's words and `pk_language_guess`'s answer for another model's.
`make check-c` holds it to the spec's own cases (tests/capcheck.c) and to an
exhaustive search over every partition of 3000 random transcripts.

## Sentences

`pk_sentences` (core/sentences.c) finds the sentences in a recording's
words. A sentence ends at a word ending in . ? ! or an ellipsis, before any
closing quote or bracket, except where the mark ends nothing:

- the next word starts with a small letter: the mark closes a question or a
  cry the sentence goes on past ("What is a caucus race?" said Alice), or an
  abbreviation.
- the word is shaped like an abbreviation (one capital, as in "George W.
  Bush"; a period inside it, as in "U.S."; letters and no vowel, as in "Dr."
  and "św."; and in German a number, as in "am 6. Oktober") and its times
  say no sentence ended there: its period lasts under 3 frames and the next
  word starts under 0.56 s after its letters.

The times are the model's: a sentence's last period is given the pause
after it, and an abbreviation's lasts a frame or two. Of 114 words shaped
like an abbreviation before a word with no small letter, read against their
texts, the rule gets 5 wrong, the period alone 6 and the pause alone 10
(`tests/sentcheck --eval`). The sets are AliceBench and long40 with v2, v3
and Cohere nano, FLEURS's six with v3, and the first four recordings of
eight LibriVox books in eight languages (10.8 hours) with v3; against a
sentence at every mark, the rules take out 79 of AliceBench's 1,703 ends
with v2 and 130 of the LibriVox set's 4,848; read against the texts, 5 of
the 324 ends they take out with v2 and v3 were sentences' ends.

Neither rule reads a list of one language's abbreviations, so both hold in
Latin, Greek, Cyrillic and Armenian, with the letters GigaAM's languages
add: Azerbaijani's Ə, Cyrillic's Ә Ө Ӣ Ӯ and the rest of U+04C0 to U+04FF,
and Armenian's capitals, with their vowels. German's ordinals, and the small
m of "mister" and "misses" that the models write at an English sentence's
start, are the only rules of one language, and `lang` NULL leaves them off.
Armenian ends a sentence with ։, or with a colon after an Armenian word,
which GigaAM writes for it in 49 of its 60 FLEURS Armenian transcripts.
Writing with no capitals has neither exception: a sentence ends at 。 ？ ！ in
Japanese and Chinese, at . ? ! in Korean and Georgian and at . ؟ in Arabic;
Vietnamese's vowels with tone marks are vowels and have a case. On GigaAM's
1,400 recordings, each set run together and the CIS sets' recordings each
alone too, the sentences change only in Armenian (5 recordings of 60 now two
sentences each, all right; run together, 16 ends more at ։), Azerbaijani
and Bashkir (an end before Ə or Ө, three in all), and are as before in the
other 18 sets (docs/GIGAAM.md, "Language and sentences in the CIS
languages"). A sentence longer than 30 s is broken
after the last comma, semicolon, colon or dash that leaves a first part of
10 to 20 s, else at the longest pause there, and is flagged
`PK_SENTENCE_LONG`.

A sentence's end depends on its own words and the word after it alone, so
a caller hearing a recording chunk by chunk gets the same sentences as from
the whole: it passes each chunk's words (`pk_twords`) with `done` 0, which
leaves the words after the last end for the next call, and `done` 1 with
the last. `tests/sentcheck` holds it to that at every split of test.wav's
words.

## Who said what

`--speakers` gives each word to the voice that said it, the speakers
numbered from 1 in the order they first say a word. A change of speaker
ends a sentence and a cue, and each turn is named on its first line
(`Speaker 1: `; WebVTT's `<v Speaker 1>` on every cue). A voice heard for
under a minute takes no number where the numbers are needed for others
(docs/SHORT_SPEAKERS.md), and the turns of such voices are named `Other`:
one name for what may be several voices. `piquito-c speakers` prints the
diarizer's answer alone (with `--json`, a `piquito-speakers/1` document),
and `piquito-c probs` with the diarizer's `-m` its probabilities.

The diarizer is NVIDIA's Nemotron 3 Diarization (99.2M parameters, up to
eight speakers, OpenMDW-1.1), a Streaming Sortformer: 31 Transformer layers
that hear a recording in chunks of 27.2 s, each with the 3.2 s after it, and
a cache of what each voice sounded like, so that a recording of any length
takes the same memory. It gives each speaker a probability of speaking
every 10 ms (core/diar.c). A word goes to the speaker most probable over its
80 ms frames and the frame before them, NeMo's rule but for its 0.01 floor
(core/speakers.c; docs/DIARIZATION.md, "From frames to words"). How many
speakers there are is not an option: the model finds up to eight.

Its file is made from NVIDIA's checkpoint as a recognizer's is:

```sh
.venv/bin/hf download nvidia/Nemotron-3-Diarization Nemotron-3-Diarization.nemo README.md \
    --local-dir models/src/Nemotron-3-Diarization
.venv/bin/python tools/piquito-tools convert \
    models/src/Nemotron-3-Diarization/Nemotron-3-Diarization.nemo models/nemotron-3-diarization.pkf  # 100 MB
```

With it in `models/`, `--speakers` finds it; `--diarizer FILE` names
another, and asks for `--speakers` by itself (`-m` is always the
recognizer's). Its numerics are Parakeet's: on AMI's 16 evaluation meetings, 9 hours, the C makes a DER
of 9.23% against NTT's forced alignment, where float32 makes 9.19% and the
model card gives 9.25% (docs/DIARIZATION.md, "Why int8"). On conv2.wav's
minute it takes 1.57 s on a Pi 5's four cores and about 0.1 s on a 9950X's
16 threads (2026-11-09), and `--speakers` adds about 150 MB to the peak,
the file's 100 MB included (docs/DIARIZATION.md, "Memory"). `--stream`
doesn't take `--speakers` yet.

## JSON

`--json` writes a file's transcript as one document, `piquito/1`, which
the apps write too from 1.0; docs/API-1.0.md's section on it has its shape
and why. What a reader of it relies on:

- It says what made it: `engine` (the library's version), `models` (each
  model that ran, by name, `id`, the SHA-256 of its file, and `family`),
  and `asked`, every option that shaped the transcript, null where the
  model was left to itself.
- Times are seconds, to the millisecond. `segments` are the sentences
  ("Sentences"), each with its words and, with `--speakers`, its speaker's
  id in `speakers`. The words of held voices that took no number have
  `"speaker": 0`, and `speakers` then ends with
  `{"id": 0, "name": "Other", "other": true}`, told by its id or `other`,
  not by its name. A word ends at its last token's end, but never past the
  end of its chunk nor past the next word's start; the tokens under
  `chunks` keep their own times.
- `marks` are the passages where the model likely failed, found without a
  reference (`pk_marks`, core/marks.c): `"gap"`, 5 s or more of speech with
  no word; `"sparse"`, 30 s with words at under 0.3 of the language's rate;
  `"loop"`, a phrase over and over, 16 words or more. Over 3.16 hours of
  good transcripts from four models none fell, and they found Parakeet's
  nonsense for a spliced-in minute of Chinese, Arabic or Greek in 12 of 14
  cases, the 2B writing "yeah" 160 times over a minute of a meeting, and the
  English Cohere drops where a recording changes language inside a chunk.
- Without `-v` the document is the same on every machine and every run of
  one release, but for `engine`, so that check-c compares test.wav's byte
  for byte; `-v` adds `run`, the time, speed, backend, compiler and threads.
  `--stream --json` is lines: `piquito-stream/1`'s header, then
  `{"start", "end", "text"}` a pause.

## How it works

Parakeet TDT is, for a recording of n samples at 16 kHz:

- **Features** (n/160 x 128): preemphasis; a 512-point STFT, 400-sample
  Hann window, hop 160; power through 128 mel bands; log; each band
  normalized over the recording.
- **Subsampling** (n/1280 x 1024): 3x3 stride-2 convolutions over time and
  frequency, one to 256 channels, then twice depthwise and pointwise, with
  ReLUs; flattened and projected.
- **24 conformer layers**: half a feed-forward (1024 to 4096 to 1024,
  SiLU); Transformer-XL attention, 8 heads, relative positions; a
  convolution module (GLU, depthwise 9, BatchNorm, SiLU); half a
  feed-forward; LayerNorm.
- **Prediction network** (640): the last token's embedding through two
  640-unit LSTMs.
- **Joint** (1024 + 1 + 5 logits): relu(encoder half + prediction half)
  through one matrix.
- **TDT search**: the best token and the best of five durations (0 to 4
  frames); emit the token unless it is blank, and move on by the duration.

Four things here are not what NeMo computes, and none moves a transcript
off NeMo's by more than the numerics above: the matrices are int8
(converter); BatchNorm is folded into the depthwise convolution before it,
the feed-forward's 0.5 into its second matrix and the LSTM's two biases into
one (converter, `canon.py`); the position products are taken over the
window of positions each block of queries uses (core/encoder.c); and the
prediction network runs once a token rather than once a step, since its
input only changes with a token (core/decoder.c). The transcendental
functions are libpiquito's own (core/vmath.h), not libm's, whose last bits
differ between platforms.

Cohere Transcribe 2 is a FastConformer encoder and a Transformer decoder
writing tokens one at a time, with two more heads on the encoder for the
words' times; docs/COHERE.md, "The model, beside Parakeet", has its stages
and what libpiquito does differently.

## The library

core/piquito.h is all of the library's interface, and docs/API-1.0.md has
the 1.0 shapes and why. In brief:

```c
#include "piquito.h"

pk_model *m = pk_model_load("models/cohere-transcribe-2.0-nano.pkf", err, sizeof err);
pk_asr *a = pk_asr_new(m, 0);                     /* 0: a thread a core */

/* the high level: a recording of any length, VAD, chunks and retries done */
int show(void *arg, const pk_chunk_out *c) {      /* each chunk as it is done */
    puts(c->heard.text);                          /* and c->heard.words, c->heard.toks */
    return 0;                                     /* nonzero stops the run here */
}
pk_audio x = pk_audio_floats(samples, n_samples); /* 16 kHz mono float, or a reader of one's own */
pk_asr_transcribe(a, &x, NULL, show, arg);       /* NULL: the defaults, 30.72 s chunks */

/* the low level: the model's transcript of exactly these samples */
pk_heard h;
long n = pk_asr_run(a, samples, n_samples, NULL, &h);

/* who speaks when, with a diarizer's model beside the recognizer's */
pk_model *dm = pk_model_load("models/nemotron-3-diarization.pkf", err, sizeof err);
pk_diar *d = pk_diar_new(dm, 0);
pk_diar_run(d, samples, n_samples, keep, arg);    /* each speaker's probability, a row each 10 ms */
pk_speakers(dm, p, rows, spans, nw, spk);         /* a speaker for each word */
```

Beside these are `pk_steps` ("Transcribing a recording"), `pk_captions`
("Captions"), `pk_sentences` ("Sentences"), `pk_speaker_segments`,
`pk_marks` and the VAD's blocks. A model is read-only once loaded and may
be shared by transcribers on any number of threads; a transcriber, or a
diarizer, belongs to one thread at a time and runs its own pool. Every path
it takes is UTF-8, on Windows too. `make libpiquito.a` builds the library
alone, `make shared` the shared library; core/wav.h and core/resample.h are
the WAV and AIFF library's interface, and `pk_version()` the version it was
built as. examples/transcribe.c is a whole program against it in a page,
and `make check-c` holds its transcript to the CLI's; examples/ has the same
program in Python, Go, Rust and Node (examples/README.md).

## The model file

A `.pkf` (core/pkf.h) is a recognizer, its vocabulary and Silero VAD in one
file, or a diarizer or an embedder alone, mapped read-only and used in
place, with a metadata table that says what it was made from: the
Hugging Face repo, file, commit and SHA-256 of the checkpoint, its licence
and what that licence asks to travel with the weights, the VAD's source and
licence, the converter's version and the recipe. `piquito-c info` prints it.
The loader holds every extent, shape, type and value of the file to what
the architecture and docs/MEMORY_SAFETY.md say before it forms a pointer,
and tests/pkfcheck runs its malformed corpus at it.

`tools/piquito-tools convert` writes one; `info` lists one; `ref` runs the
float64 reference on a WAV from either a `.nemo` or a `.pkf`, and `diar`
the diarizer's on a `.nemo`; `tiny` writes a 1.2 MB model with random
weights that has every tensor, param and piece type, for the checks, and
`tiny --diarizer` a diarizer's.

## Checking

```sh
make check-c                 # a compiler and a model: any board
make check                   # and the Python half: sentencepiece, Silero, torchaudio, the corpora
make check-sanitize          # the model file and WAV/AIFF parsers under ASan and UBSan
make check-tsan              # the pool under ThreadSanitizer
make check-math              # every float through exp, sigmoid, tanh and log
make check-ffi               # the examples in other languages, where they are installed
make check-ffi ANE=1 MODEL=... ENCODER=...   # and on an NPU, against ./piquito-c --encoder
make remote HOST=user@board  # rsync, build, check-c and bench there
scripts/fmt.sh --check       # every language but C in its formatter's form, before each commit
```

`check-c` is the math library's bounds, every kernel of every backend the
CPU can run against `ref` bit for bit (tests/kcheck), the model file's
validator on its malformed corpus and the whole engine on the tiny models,
the WAV and AIFF reader, a WAV and a model under a name past ASCII, test.wav
through `./piquito-c` and through examples/transcribe (vadito's VAD bits, and
each model's transcript byte for byte), and conv2.wav through `--speakers`.
`check` adds the detokenizer against sentencepiece, the state machines
against Silero's Python, the resampler against torchaudio and the corpora's
WER. tests/README.md has each check. A build copied to Windows without
MSYS2 runs check-c's commands with `powershell -File tests\check-c.ps1`.

## The tree

```
core/        the models (encoder.c, decoder.c, cohere*.c, mel.c), the file (model.c,
             pkf.h), the text (tokens.c), the transcriber (asr.c, transcribe.c), the
             VAD (vad.c, segment.c), the diarizer (diar.c, speakers.c), the WAV and
             AIFF library (wav.c, resample.c), the captions and sentences
             (captions.c, sentences.c), the math (vmath.h), the pool and the passes
             over it (pool.c, passes.c), the catalog's choice (editions.c), the
             environment's variables (env.c), the CLI (cli.c)
backend/     the seam (kernels.h, and kernels.c, which picks the backend that
             runs) and ref/, neon/ (and neon-dp/, neon-dp-a76/, neon-i8mm/,
             neon-sve/, neon-sme/), avx2/ (and avx2-vnni/, avx512-vnni/,
             amx-int8/); a CLIMB.md beside each tuned backend
npu/         the encoder on an NPU, in a build that asks for one: Core ML's
             (ane.m, make ANE=1) and QNN's (qnn.c, make QNN=1)
gpu/         the encoders and decoders on a GPU behind gpu.h: CUDA (cu_device.c,
             cu_parakeet.c, cu_cohere.c, cu_diar.c, cuda/*.cu -> kernels_ptx.h
             by gen_ptx.py, cu_min.h), Metal 4 on macOS arm64 (mtl_device.m,
             mtl_parakeet.m, mtl_diar.m, mtl_cohere.m, mtl_gigaam.m, mtl_qwen.m,
             metal/*.metal -> kernels_mtl.h by gen_mtl.py), and Vulkan
             (vk_device.c, vk_parakeet.c, vk_cohere.c, vk_diar.c,
             shaders/*.comp -> shaders_spv.h, vk_min.h); gpu/CLIMB.md records
             their measurements
tools/       the converters, the float64 reference, the corpora, the
             quantization experiments; ane/ and qnn/, the NPUs' makers and
             CLIMB.md records; catalog.py, models.json as core/catalog.c
tests/       the C checks, the Python ones, and test.wav with its golden files
models.json  the model files models.piquito.net serves: each model's task,
             status, licence and source, and the hardware each edition runs
             on (`./piquito-c models`)
examples/    the library from the outside: from C, Python, Go, Rust and Node
docs/        API-1.0.md: the 1.0 interface; COHERE.md: Cohere Transcribe 2;
             DIARIZATION.md, SHORT_SPEAKERS.md, VOICES.md: speakers;
             MEMORY_SAFETY.md: the parsers' rules; caption-spec.md: the
             method core/captions.c follows; VULKAN_*.md: GPU notes
```

## License

MIT for the code (LICENSE). Each model's `.pkf` carries its licence, and
what that licence asks to travel with the weights, in its metadata
(`piquito-c info`): Cohere Transcribe 2 nano and 2B are Cohere's, under
Apache-2.0; Parakeet Ultra is Moondream's, from NVIDIA's v3, and Parakeet v2
and v3 are NVIDIA's, under CC-BY-4.0, whose attribution whoever shares one
owes; Nemotron 3 Diarization is NVIDIA's, under OpenMDW-1.1, whose
agreement and notices travel with its file; ReDimNet2 B4 is Palabra.ai's,
under MIT. Silero VAD's weights, and the parts of the code that port its
model and state machines, are MIT, Copyright (c) 2020-present Silero Team.
