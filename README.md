# libpktito

NVIDIA's [Parakeet TDT](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v2)
speech recognizers in C11, with nothing beyond the C library and pthreads:
no NeMo, no PyTorch, no ONNX Runtime, no Python at run time. One binary, one
model file (the recognizer, its vocabulary, and Silero's VAD to cut long
recordings at their pauses), and NeMo's transcripts.

```
$ ./pktito-c talk.wav
And says, how do I get to Dublin? And the answer that comes back is, well, I
wouldn't start from here, Sonny. That is to say, much of political philosophy...
```

A minute of English speech takes 0.22 s on a Ryzen 9 9950X (277 times
real time), 0.24 s on an M4 Pro, 0.83 s on a Core i9-12900HK, 1.3 s on a
Core 3 304, 3.7 s on a Raspberry Pi 5 and 45 s on a Raspberry Pi 3B+, cut
at its pauses as `./pktito-c` cuts it by default. Every backend computes the
same bits on every machine.

That is the default build, and what pktito is for: Parakeet exact, with
nothing to install. On Linux and Windows, a Vulkan GPU that beats the CPU
for the model it runs accelerates the encoder automatically (pass `--cpu`
for bit-exact CPU output; below, "Vulkan GPU acceleration"). Apple's Neural
Engine and a Snapdragon's Hexagon NPU can run its encoder too, in a build
that asks for them (below, "The Neural Engine and NPUs").

## What this is

|              |                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| ------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| models       | Parakeet TDT 0.6B v2 (English) and v3 (25 European languages), converted from NVIDIA's `.nemo` checkpoints                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
| backends     | `neon-sme` (SME2's SMOPA, and FMOPA for the attention's float products: Apple's M4 and M5 chips, on macOS), `neon-sve` (SVE and I8MM's SMMLA: the GB10's X925 and A725), `neon-i8mm` (I8MM's SMMLA without SVE: Snapdragon 8 phones, Snapdragon X), `neon-dp-a76` (SDOT in a tile written for the A76, where its probe finds it the faster: the Pi 5, Graviton2), `neon-dp` (ARMv8.2 + SDOT: Apple M), `neon` (ARMv8.0: Pi 3's A53, Pi 4's A72), `amx-int8` (AMX's tiles: Sapphire and Granite Rapids), `avx512-vnni` (AVX512-VNNI in zmm: Ice Lake and Tiger Lake, Zen 4 and 5), `avx2-vnni` (AVX-VNNI: Alder Lake and later Intel cores without AVX-512), `avx2` (Haswell and later), `ref` (scalar C, anything) |
| numerics     | int8 weights and activations with exact integer sums; float32 attention, norms and decoder state (README, "Why int8")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                              |
| what it does | a recording to punctuated, cased text, every token with its time; long recordings cut at their silences; live input transcribed at its pauses; subtitles                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| audio        | WAV: PCM 8/16/24/32, float 32/64, A-law, mu-law, EXTENSIBLE, RF64, streamed from a pipe; AIFF and AIFF-C: PCM 8 to 32 bits either byte order, float 32/64, A-law, mu-law; any channel count; any rate, brought to 16 kHz                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           |
| NPUs         | opt-in, in a build that asks for one: the encoder on Apple's Neural Engine (`make ANE=1`) or a Snapdragon's Hexagon NPU (`make QNN=1`), in fp16, from model files made for it ("The Neural Engine and NPUs")                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| GPUs         | on by default on Linux and Windows (`VULKAN=1`, off on macOS and Android; override with `VULKAN=0/1`): zero-SDK Vulkan compute acceleration for Parakeet, Cohere Transcribe 2 and Nemotron-3 Diarization, lazily loaded (`libvulkan.so.1` / `vulkan-1.dll`) with per-model auto-adoption and quiet CPU fallback ("Vulkan GPU acceleration")                                                                                                                                                                                                                                                                                                                                                                        |
| dependencies | the C library, libm and pthreads (plus `libdl` on Linux when `VULKAN=1`; Vulkan driver loaded lazily at run time if present)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| systems      | Linux, macOS, and Windows 10 and later (built with MSYS2's MinGW-w64 gcc)                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                          |

## Try it

```sh
make                          # every backend of this machine's family, and ref
make BACKEND=ref              # scalar C alone, for anything
```

A build holds every backend of its family that the compiler can make
(neon-sve, neon-i8mm, neon-dp-a76, neon-dp and neon on AArch64, and
neon-sme on macOS; amx-int8, avx512-vnni, avx2-vnni and avx2 on x86-64) and
the CPU picks the first it can run - neon-sme, neon-i8mm and neon-dp-a76
where their int8 product times the faster on its fastest cores - so a
binary copied to
another machine of the family runs there at that machine's best: one
built on an Alder Lake runs on a Zen 4, one built on a Pi 5 on a Pi 3.
`./pktito-c info` says what the probe timed, and
`PKTITO_KERNELS=neon ./pktito-c ...` runs a given one of them, to compare.

On Windows the same, in an [MSYS2](https://www.msys2.org) UCRT64 shell with
`pacman -S make diffutils mingw-w64-ucrt-x86_64-gcc`, and on Windows on Arm
in its CLANGARM64 shell with
`pacman -S make diffutils mingw-w64-clang-aarch64-clang`; pktito-c.exe is
linked statically and runs from cmd or PowerShell as well. It reads its
arguments from Windows in UTF-16 and opens files by those names, so a
model or recording named past the code page (`C:\Users\José\ñ.wav`)
opens, and a transcript's accents and Cyrillic reach the console as
UTF-8. Neither cmd nor PowerShell expands `*.wav` for a program, and
pktito-c.exe doesn't either: in PowerShell, `.\pktito-c (Get-ChildItem
*.wav).FullName`; MSYS2's bash expands it as any Unix shell does.
Windows PowerShell 5.1's `>` decodes a program's output in the console's
code page before it writes the file, so to keep a transcript's accents
there, first `[Console]::OutputEncoding = [Text.Encoding]::UTF8` (cmd's
`>` writes pktito-c's UTF-8 as it is).

Then a model. `./pktito-c models` prints the commands that fetch this
machine's from models.pktito.net, where each `.pkf` is the file
`make models` writes, byte for byte (`./pktito-c models --all` has every
file and its SHA-256, and the previews, which run only when `-m` names
them):

```sh
./pktito-c models             # v2 (English, 624 MB) and v3 (25 languages, 648 MB): the lines that fetch them
```

Or make one, converted once from NVIDIA's checkpoint and Silero's VAD. The
converter is Python with numpy and nothing else: it reads the `.nemo`
archive, the PyTorch checkpoint inside it and the SentencePiece model
itself.

```sh
uv venv .venv && uv pip install --python .venv/bin/python numpy huggingface_hub
.venv/bin/hf download nvidia/parakeet-tdt-0.6b-v2 parakeet-tdt-0.6b-v2.nemo README.md \
    --local-dir models/src/parakeet-tdt-0.6b-v2          # and -v3 for the multilingual one
git clone --depth 1 --branch v6.2.3 https://github.com/snakers4/silero-vad models/src/silero-vad
make models                   # models/parakeet-tdt-0.6b-v2.pkf (624 MB), -v3.pkf (648 MB)
```

Copy a `.pkf` to a board beside the binary; the board needs no Python, and
memory for the file (it is mapped, and the page cache is its one copy) and
some 25 to 90 MB besides at the default chunking, more threads taking more:
652 MB at its peak on a Pi 3B+ with v2, 651 MB on a Pi 5, 663 MB on a
12900HK at 14 threads, 711 MB on an M4 Pro at 12, a chunk at a time. A
recording run several chunks at once (below, "How fast") takes about 45
MB more for each chunk beyond the first: AliceBench's longest chapter,
23 minutes, peaked at 693 MB a chunk at a time on a 9950X's 16 threads,
831 MB four at once, and an hour at the same, since pktito-c reads a file a
stretch at a time. On a Pi 3B+, v2 so transcribes an hour in 61 minutes
without paging; holding the recording whole, it paged 12,200 times a minute
and had not finished after 100. A pipe is transcribed as it arrives, its
samples kept in a scratch file on disk ($TMPDIR, else /var/tmp) and read
from there the same way. The
VAD's encoder keeps 0.85 MB a thread besides, 3.4 MB on a Pi's four
(below, "Transcribing a recording"). A 512 MB board (a Pi Zero 2 W)
cannot hold an int8 0.6B model; README, "Why int8", has what 4-bit would
cost. Then:

```sh
./pktito-c talk.wav                        # the transcript, a sentence a line
./pktito-c --json talk.wav                 # the transcript as JSON (below, "JSON")
./pktito-c --srt talk.wav > talk.srt       # subtitles (--vtt for WebVTT), cut where they read best
./pktito-c a.wav b.wav c.wav               # several: a line each, the name, a tab, the text
./pktito-c --speakers talk.wav             # who said what (below, "Who said what")
ffmpeg -i talk.mp4 -f wav - | ./pktito-c -  # any format ffmpeg reads, down a pipe
arecord -f S16_LE -r 16000 -c 1 -t wav | ./pktito-c --stream -     # live, a line a pause
./pktito-c segments talk.wav               # Silero VAD's speech segments, as vadito prints them
./pktito-c bench talk.wav                  # this machine's speed
./pktito-c info                            # the model file: its source, licence and recipe
```

`-m` picks the model when `models/` holds both, `-t` the thread count (one
a core by default). A recording longer than `--max-chunk` (30.72 s) is cut at
its pauses into chunks that long at most, each transcribed whole, a cut in
mid-sentence heard past, and speech the model wrote no word for heard again;
`--no-context --no-retry` leaves those out, for NeMo's transcript of each
chunk ("Transcribing a recording").
`--stream`'s lines end at a pause of `--pause` (1000 ms). Both defaults are
measured below. `--fast` trades a little of the transcript's nearness to
float32's for up to 7% of the time (README, "Why int8"); it is the CPU's
arithmetic, and refused beside `--gpu` or `--npu`. Past `--`, every argument
is a file. pktito-c ends 0, or 1 where the run failed (a file, a model or a
device that is not there), or 2 where the command line cannot be acted on,
so that a script can tell a call to correct from a run to look into.

## How close to NeMo

There are three layers, and each is held to the one above it.

**The model.** `tools/pktito_tools/reference.py` is NeMo 3.0's arithmetic in
float64 numpy, batch size one, written from NeMo's code: the features, the
FastConformer encoder, the prediction network and joint, and the
label-looping TDT search `model.transcribe()` runs. On four test recordings
(English, German and French speech, one of them a minute long) it gives
NeMo's token ids and timestamps exactly, for both models, with the encoder's
output within 2e-6 of NeMo's.

**The numerics.** pktito multiplies in int8. Against float32 - what NeMo
computes - over real speech (`tools/corpus.py`: 200 LibriSpeech test-clean
recordings, every speaker; 360 FLEURS recordings in German, French, Spanish,
Italian, Polish and Russian), whole recordings, `tests/wercheck.py`:

|                 | recordings     | WER, float32 | WER, pktito | transcripts not float32's | WER between them |
| --------------- | -------------- | ------------ | ----------- | ------------------------- | ---------------- |
| v2, LibriSpeech | 200 (26.5 min) | 1.51%        | 1.51%       | 4                         | 0.07%            |
| v3, FLEURS      | 360 (70.2 min) | 4.41%        | 4.42%       | 45                        | 0.35%            |

**The text.** `tests/tokcheck.py` holds the C detokenizer to sentencepiece's
own decoding and NeMo's one change after it (the space before punctuation
taken away) on every piece alone and 3000 random sequences: 4,024 sequences
for v2 and 11,192 for v3, NeMo's text every time. And the VAD is vadito's:
its probabilities on Silero's test.wav are vadito's bits on all 1,875
frames, and vadito holds those to onnxruntime's within 1.4e-5.

And the bits are the same everywhere. `tests/data/test.v2.json` and
`test.v3.json` are the transcripts `ref` writes for test.wav, every token and
its time (`test.v2.fast.json` and `test.v3.fast.json` in the fast mode), and
`make check-c` holds every backend on every machine to them byte for byte: so
far `neon-sve` on a DGX Spark's GB10 (gcc 13.3 and clang 18.1), `neon-sme`
on an M4 Pro, a base M4 and an M5 Ultra (Apple clang 21), `neon-dp` on
the M4 Pro and a Pi 5 (gcc 14.2), `neon` on a
Pi 3B+ (gcc 14.2) and the M4 Pro, `avx2` and `avx2-vnni` on a 12900HK (gcc
15.2) and on a Core 3 304 under Windows 11 (MSYS2's gcc 16.2), `avx2-vnni`,
`avx512-vnni` and `avx2` on a Ryzen 9 9950X (gcc 15.2), `amx-int8` on a
Sapphire Rapids Xeon (gcc 13.3), and `ref`; and the 304's Windows build,
copied as it was, runs `avx512-vnni` on a Zen 4 and all three on the 9950X,
the same bytes.

## How fast

`./pktito-c bench`: Silero's test.wav (60 s of English), best of five,
2026-10-20 (the 9950X's 2026-10-24; the M4 Pro's 2026-11-23 and its first row's 2026-11-24, its chunks two at a time as the default takes them now, below). A machine's first row is what it picks itself, its default
thread count and the fastest backend its CPU can run; the rows under it
force another backend (`PKTITO_KERNELS`) or one thread. Seconds, and how
many times real time, for the minute whole (`--max-chunk 60`, 750 encoder
frames) and in 30 s chunks, the default then:

|                                      | compiler         | backend       | threads | whole         | in 30 s chunks |
| ------------------------------------ | ---------------- | ------------- | ------- | ------------- | -------------- |
| Apple M4 Pro                         | Apple clang 21.0 | `neon-sme`    | 12      | 0.287 (209x)  | 0.241 (249x)   |
|                                      |                  | `neon-dp`     | 12      | 0.470 (128x)  | 0.417 (144x)   |
|                                      |                  | `neon`        | 12      | 0.955 (63x)   | 0.909 (66x)    |
|                                      |                  | `ref`         | 12      | 20.4 (2.9x)   | 19.6 (3.1x)    |
| Intel Core i9-12900HK                | gcc 15.2         | `avx2-vnni`   | 14      | 0.909 (66x)   | 0.828 (72x)    |
|                                      |                  | `avx2-vnni`   | 1       | 3.28 (18.3x)  | 2.84 (21x)     |
|                                      |                  | `avx2`        | 14      | 1.682 (36x)   | 1.597 (38x)    |
|                                      |                  | `avx2`        | 1       | 6.80 (8.8x)   | 6.12 (9.8x)    |
| Intel Core 3 304, Windows 11         | MSYS2 gcc 16.2   | `avx2-vnni`   | 5       | 1.392 (43x)   | 1.290 (47x)    |
| AMD Ryzen 9 9950X, Windows 11        | MSYS2 gcc 16.2   | `avx512-vnni` | 16      | 0.228 (263x)  | 0.217 (277x)   |
|                                      |                  | `avx2-vnni`   | 16      | 0.292 (205x)  | 0.274 (219x)   |
|                                      |                  | `avx2`        | 16      | 0.534 (112x)  | 0.529 (113x)   |
| AMD Ryzen 7 PRO 8840HS, Windows 11   | the 304's build  | `avx512-vnni` | 8       | 0.607 (99x)   | 0.537 (112x)   |
| Raspberry Pi 5, Cortex-A76 2.4 GHz   | gcc 14.2         | `neon-dp`     | 4       | 4.150 (14.5x) | 3.710 (16.2x)  |
| Raspberry Pi 3B+, Cortex-A53 1.4 GHz | gcc 14.2         | `neon`        | 4       | 48.1 (1.2x)   | 44.6 (1.3x)    |

The compiler moves the speed and never the transcript: every backend
computes `ref`'s bits whatever builds it. It can be a tenth: on a
Sapphire Rapids Xeon, `amx-int8`'s first loop ran 22.8x built by gcc 15.2
against 24.8 to 26.0x by gcc 13.3, where gcc 15 spilled it to memory, and
its rewrite runs 28.3 to 28.6x against 28.5 to 28.9x (backend/avx2/CLIMB.md,
the pipelined loop) - a tuned kernel is held to more than one compiler for
that reason. Compare a machine's rows compiler to compiler. `bench` and `info` print the compiler of the build;
where gcc and clang are both installed, `make clean && make CC=clang` and
bench each.

Against [parakeet.cpp](https://github.com/mudler/parakeet.cpp) (ggml, its
q8_0 files) on the same 100 LibriSpeech test-clean recordings, the M4 Pro's
CPU at eight threads, both transcripts through one normalizer:

|                       | WER   | real time                     |
| --------------------- | ----- | ----------------------------- |
| pktito, v2            | 1.71% | 119x                          |
| parakeet.cpp, v2 q8_0 | 1.75% | 30x                           |
| pktito, v3            | 1.88% | 119x                          |
| parakeet.cpp, v3 q8_0 | 1.96% | 30x (its Metal GPU path: 90x) |

Where the time goes (`make PROFILE=1`, the minute whole). On the M4 Pro
at eight threads, its int8 products on SME2's SMOPA and the attention's
float ones on FMOPA: the feed-forward modules' int8 products 46%, the
attention's float products 14%, q k v and the positions 15%, the
convolution module 11%, the decoder 5%, the attention's output 3%,
quantizing 2%, the features and subsampling 4%. On
a Pi 5 at four, in that order: 43%, 20%, 13%, 10%, 3%, 3%, 5% and 3%;
quantizing, which waits on memory there, is the share that grows. The
int8 product runs at about 2.0 T multiply-adds a second on the M4 Pro,
three quarters of what eight threads that do nothing else get of its SME
units, two of a cluster at a time, and the others' SDOT (2.7 T; a
cluster's cores share a unit, backend/neon-dp/CLIMB.md, 2026-11-23), at
19 multiply-adds a cycle of SDOT's 32 on an
A76 (about 81% of what its blocks' float work leaves), and at 47 of VNNI's
64 on a 12900HK P-core (about 92%).

The default thread count is one a physical core of every kind (a second
thread on an SMT core adds nothing), of those the process may run on: under
`taskset`, systemd's `CPUAffinity=`, a container's CPU set or Windows'
`start /affinity`, the ones they leave it. A chip's slower cores take fewer of
each pass's items and still add their share: a Core 3 304, one P-core and
four E-cores, runs the minute whole in 5.02 s on its P-core and 1.39 s on
all five; a 12900HK in 0.96 s on its six P-cores and 0.91 s on all 14
(though 8, 16 and 18 threads take 1.10 to 1.15 s there, the same in every
pass); an M4 Pro in 0.32 s on eight threads and 0.29 s on
all 12. backend/\*/CLIMB.md has every measurement the kernels and the
defaults rest on.

A recording of several chunks keeps more of many threads busy taken
several chunks at a time: one transcription's passes each wait for their
slowest item, and on a chip of many cores they wait more than they work.
On 8 threads or more `pk_asr_run_chunks` runs up to a chunk for each four
threads at once, each on its share of them, as many as the chunks'
lengths say end the recording soonest, and gives them to its caller in
order; the transcript is the same bits. Against a chunk at a time
(d2c70f0), through the v2 model, best of two interleaved rounds (the M4
Pro's and the 12900HK's three; the bench's best of five, in two to
four), 2026-11-02
(backend/avx2/CLIMB.md):

|                                                        | AliceBench   | 26 talks     | long40       | test.wav, `bench` in chunks |
| ------------------------------------------------------ | ------------ | ------------ | ------------ | --------------------------- |
| M5 Ultra, 36 threads, Apple clang 21                   | 201x -> 407x | 189x -> 376x | 195x -> 386x | 188x -> 334x                |
| M4 Pro, 12 (8 P + 4 E), Apple clang 21                 | 120x -> 131x | 125x -> 130x |              | 142x -> 146x                |
| i9-12900HK, 14 (6 P + 8 E), gcc 15.2                   | 70x -> 75x   |              | 70x -> 74x   | 77x -> 83x                  |
| Ryzen 9 9950X, 16, gcc 15.2                            | 259x -> 316x | 254x -> 304x | 256x -> 298x | 289x -> 308x                |
| Ryzen 9 9950X, 16, clang 21.1                          | 266x -> 328x | 260x -> 317x | 263x -> 312x | 296x -> 320x                |
| GB10, 20 (10 X925 + 10 A725), gcc 13.3                 | 141x -> 182x | 136x -> 175x |              |                             |
| Galaxy S24 Ultra, 8 (Snapdragon 8 Gen 3), NDK clang 21 | 29x -> 31x   |              |              | 37x -> 42x                  |
| Galaxy S25 Ultra, 8 (Snapdragon 8 Elite), NDK clang 21 | 37x -> 41x   |              |              | 49x -> 54x                  |

The 9950X's, the 12900HK's and the GB10's AliceBench is six of the
twelve chapters, the 9950X's and the 12900HK's long40 half of the 40, the
GB10's talks 13 of the 26. The phones' AliceBench is chapter 1 alone, on
AC, the best of four rounds 180 s apart, lanes faster in every one. The GB10
ran a chunk at a time on its ten X925s, which beat all twenty there; as
lanes of their own, its A725s add their share. A Pi's four threads run a
chunk at a time, as before: on a Pi 5 two lanes of two threads
transcribed at one lane's rate and four of one 9% slower, on a Pi 4 3%
and 4% slower. The bench table at the top of this section is from
before: its chunked column now runs two lanes on 8 threads or more, and
one on the Pis.

AliceBench is the figure for a whole recording: the twelve chapters of
LibriVox's _Alice's Adventures in Wonderland_ (10,731 s, 2:58:51, as 16 kHz
WAVs) given to one `./pktito-c -v`, and the time its last line reports, the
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

A machine's rounds are within 4.2% of its best, with these exceptions: the
M4 Pro's 2B, 5.4%, other work on the machine; the M5 Ultra's nano on the
Neural Engine, 6.4%; the Vivobook's 2B and Ultra, 6.7% and 5.0%, and the
Surface's 2B, 4.6%, laptops; the RTX Spark N1X's GPU, 23 to 34%, where now
and then one wait for the GPU takes 0.5 to 0.9 s longer than its work
(gpu/CLIMB.md, 2026-12-12), and one round of its 2B that Windows's reset
of the GPU stopped, which 3958774 now finishes on the CPU; and the S24,
which heated through its run (its CPU's nano took 365 s the second time),
so its row is its first round. The S24's 2B on the NPU is the graph that
is now its catalog edition (66d95fa); the X Elite's 2B has no NPU row,
its edition a preview after it reset the laptop in Modern Standby
(tools/qnn/CLIMB.md, 2026-12-12). The X2 Elite's CPU rows are the laptop
as it was on 12-12: built from 091a8ec, Ultra over the book took 82.71 s
there on 12-03 and 115.76 s on 12-13, every build since within 1.5% of it,
with its twelve cores at 2.3 to 2.4 GHz under the load; what changed is
its power state, not the code. The Snapdragons' are Windows 11 on Arm and
Android builds with `QNN=1`, the Windows clang is llvm-mingw's.

The Pi 3B+ ran d041e42, whose CPU path is rc.1's, and has no 2B row: the
model does not fit in its 1 GB. The CPU's transcript is the same bytes on all
fourteen machines, model by model (nano `af661622ee69`, 2B `cc349e4ccb85`,
Ultra `45c5e167c819`).

The iPhone 16e and the M1 iPad Pro ran the chapters through the iOS app's
debug bench (pktito-app app-1.0, one launch a chapter, each timed from the
file's opening with its decoding in it, the twelve summed) on the Neural
Engine: the 16e nano 255x, 2B 50.0x and Ultra 247x, its transcripts the M4
Pro's Neural Engine's to the character; the M1 303x, 21.5x and 325x, 2 to 7
words from the M4 Pro's. The M1's 2B is slower than the 16e's in every
chapter by about 2.3 times: its decoder runs on `neon-dp`, without the I8MM
and SME the A18 has.

A GPU, the Neural Engine or an NPU gives its own transcript, the same in
every round, and its distance is from the same machine's CPU: words
changed, the WER between the two, and character edits:

| the encoder on                       | nano (27,122 words) | 2B (27,106)     | Ultra (27,141) |
| ------------------------------------ | ------------------- | --------------- | -------------- |
| an NVIDIA GPU (RTX 5090, GB10, N1X)  | 7, 0.026%, 24       | 7, 0.026%, 29   | 5, 0.018%, 40  |
| the Neural Engine (M4 Pro, M5 Ultra) | 18, 0.066%, 165     | 17, 0.063%, 132 | 9, 0.033%, 70  |
| the X2 Elite's NPU                   | 15, 0.055%, 92      | 9, 0.033%, 38   | 17, 0.063%, 76 |
| the X Elite's NPU                    | 20, 0.074%, 101     |                 | 11, 0.041%, 72 |
| the S24's NPU                        | 20, 0.074%, 103     | 9, 0.033%, 41   | 11, 0.041%, 75 |

The three NVIDIA GPUs run tier 1 and give one transcript between them,
as the two Macs' Neural Engines do. The NVIDIA defaults put the encoder on
the GPU ("Vulkan GPU acceleration"): 2.2 to 4.2 times the 9950X's sixteen
cores, 2.7 to 3.7 times the GB10's twenty and 2.2 to 3.1 times the N1X's.
The Neural Engine is 1.5 to 2.2 times the Macs' CPUs, and the NPUs 2.6 to
3.4 times the X2 Elite's, 1.3 to 1.6 times the X Elite's and 4.5 to 6.9
times the S24's. The other GPUs leave these models on the CPU: the Radeon 8060S, listed
for the diarizer alone; the Radeon 880M, the Adrenos X2-85 and X1-85 and
the Pi 5's V3D, which timed at 0.66, 0.15, 0.11 and 0.02 of their CPUs'
rate; and the Iris Xe, which timed either side of the bar from one run to
the next and is now listed to stay on the CPU (gpu/CLIMB.md, 2026-12-12). The M4 Pro's 131x in the lanes table above was
`neon-dp`'s v2, before `neon-sme`, and the 12900HK's and the GB10's there
are six of the chapters.

## Why int8

A 0.6B model in float32 is 2.5 GB, and a Pi 3 has 0.9 GB. `tools/quantcheck.py`
runs the model in float32 with its matrices, and the activations entering
them, rounded each way, over the 200 LibriSpeech recordings, and reports
`dlogp`: how much less likely the rounded model finds float32's own token and
duration decisions, per decision, a paired measure much finer than WER.

| rounded (v2)                                                  | WER           | transcripts changed | dlogp           | encoder error |
| ------------------------------------------------------------- | ------------- | ------------------- | --------------- | ------------- |
| float32                                                       | 1.51%         |                     |                 |               |
| fp16 weights                                                  | 1.51%         | 0                   | -0.00001        | 0.05%         |
| int8 weights, a scale a row                                   | 1.49%         | 6                   | -0.012          | 2.8%          |
| ... and int8 activations, a scale a row                       | 1.49%         | 20                  | -0.080          | 10.4%         |
| ... and int8 activations, a scale a block of 32               | 1.47%         | 7                   | -0.012          | 3.4%          |
| ... blocks of 64 / 128                                        | 1.49% / 1.42% | 5 / 6               | -0.016 / -0.028 | 4.0% / 4.7%   |
| int8 weights and activations, blocks of 32 both (ggml's q8_0) | 1.49%         | 1                   | -0.017          | 2.9%          |
| 4-bit weights (ggml's q4_0, q4_K)                             | 1.51%         | 36 / 31             | -0.25 / -0.20   | 20% / 18%     |

Activations with a scale a row lose what blocks of 32 keep, and the loss is
the feed-forward modules': rounding only their inputs a row at a time costs
-0.060 (the second matrix's) and -0.030 (the first's), where q, k, v and the
positions cost nothing measurable. So the encoder's activations are int8 in
blocks of 32, and the decoder's and the joint's a row at a time, which costs
nothing there. On v3 over FLEURS the same choice is 4.42% against float32's
4.41%; 4-bit weights are 4.76% there, with 127 of 360 transcripts changed,
which is why the files are int8.

Blocks of 64 halve what the blocks cost - the convert and fused
multiply-add each block's integer sum ends in, and the quantizer's maximum
and divisions - for a little of that nearness, and are the fast mode's
(`--fast`, `pk_asr_set_fast_mode`). Through `tests/wercheck.py`, v2 over
LibriSpeech is 1.47% in it, 7 transcripts not float32's (4 at 32), and v3
over FLEURS 4.43%, 49 (45); the WER between them and float32's 0.07% and
0.50% (0.07% and 0.35%). On the boards measured a run in it is 3.9 to 7.3%
faster where the int8 product is a dot product (SDOT, VPDPBUSD), 5.5% on a
Pi 4 and 3.2 to 3.4% on a Pi 3 with the ARMv8.0 loop, and 1 to 3% with
x86's VPMADDUBSW, avx2 forced on two of them (backend/avx2/CLIMB.md and
backend/neon/CLIMB.md, 2026-10-29). The default stays the transcript
nearest float32's.

The attention's own three products stay float. Making them int8 as well -
keys, positions and values rounded a row at a time like weights, queries and
attention probabilities in blocks of 32 like activations (`quantcheck.py
... ;att8`) - moved nothing measurable on v2, but on v3 over FLEURS it took
dlogp from -0.024 to -0.041 (t -5.4) and the encoder's error from 5.2% to
5.9%, for a stage that is about an eighth of the time at 30 s chunks.

The integer sums are what make every backend agree: a block's 32 products
add up to the same int32 in any order, so SDOT, SMULL, VPMADDUBSW and
VPDPBUSD each take them their own way, and only the one fused multiply-add a
block that scales the sum is fixed (backend/kernels.h).

## The Neural Engine and NPUs

A default build runs on the CPU alone, and every backend computes `ref`'s
bits: the transcripts above. Apple's Neural Engine and a Snapdragon's
Hexagon NPU can run the encoder instead, most of a run's work, and leave
the CPU nearly idle: on a Snapdragon X Elite ten minutes of speech took
4.2 s with the encoder on the NPU and 2.3 s of CPU time, and 4.7 s on the
twelve cores and 51 s of theirs (tools/qnn/CLIMB.md, 2026-11-08).
pktito-app does where a device has one. That takes a build that asks for
it and model files made for it:

|               | build                                     | runs on                                                                                                               | its encoder                                |
| ------------- | ----------------------------------------- | --------------------------------------------------------------------------------------------------------------------- | ------------------------------------------ |
| Neural Engine | `make ANE=1`: Core ML and Foundation      | Apple silicon, macOS 15 or iOS 18 and later                                                                           | a compiled Core ML model (`.mlmodelc`)     |
| Hexagon NPU   | `make QNN=1 QNN_SDK=...`: QNN at run time | Windows on a Snapdragon X Elite, and the X2 Elite; Android on a Snapdragon 8 Gen 3, 8 Elite, 8 Elite Gen 5 or X Elite | a QNN graph compiled for the chip (`.qnn`) |

Their arithmetic is fp16, not the int8 every backend computes the same
bits of, so a transcript can differ from pktito's own, and from one chip's
to another's. Over LibriSpeech's 200 the Neural Engine's v2 has float32's
WER, 1.51%, with 2 transcripts not float32's where pktito's int8 has 7, and
its v3 over FLEURS 4.47% for float32's 4.43% (tools/ane/CLIMB.md,
2026-11-02); the Hexagon's AliceBench is 17 words of 27,114 from the CPU's
(tools/qnn/CLIMB.md). The features, the VAD and the decoder stay on the
CPU, and a build with either computes what a default one does, bit for
bit (check-c), unless a run is given an encoder, or a slim model, which
has none of its own.

The files are on models.pktito.net beside the CPU's: an NPU's edition of a
model is its slim file, which leaves the encoder out (12 MB for v2, 35 MB
for v3), and the encoder made for that hardware. `./pktito-c models` says
which edition this machine and this build run, and prints the commands
that fetch it; `--all` lists every edition and what each runs on, from
models.json, the catalog pktito-app builds from too. An edition
models.json calls a preview is never chosen, and runs where `--encoder`
names its encoder. With a model in models/ and its edition's encoder
beside it, `./pktito-c talk.wav` needs nothing more, the model's file slim
or whole (pktito-app leaves a whole one where it added the NPU's encoder to
a model already downloaded); `--cpu` then runs a whole model's own encoder,
`--npu` says the NPU or nothing (pktito-c stops where it cannot),
`--encoder FILE` names an encoder, and `-v` says where it ran. A QNN
graph runs on its own chip and on another of the same Hexagon with at
least its VTCM: a Snapdragon X1E-78-100 runs the X1E80100's. In the library,
`pk_asr_use_encoder(a, path, err, errlen)` (core/pktito.h); examples/README.md
has it from Python, Go, Rust and Node.

On a Mac, the Command Line Tools are enough (`xcode-select --install`):
Core ML and Apple Archive's `aa` come with macOS.

```sh
make ANE=1
./pktito-c models             # the Neural Engine's editions: in models/, the lines it prints
./pktito-c -v talk.wav        # "... the encoder on Apple's Neural Engine (models/...mlmodelc)"
```

The first time a program runs the encoder, Core ML compiles it for the
Mac's Neural Engine, 9 s on an M4 mini, and keeps that in
/Library/Caches/com.apple.aned, about 0.6 GB a program, which only the
system clears. From then on test.wav's minute takes 0.3 s there, and on
an M5 Ultra AliceBench's three hours take 12.2 s, 879 times real time
(tools/ane/CLIMB.md).

On Windows on a Snapdragon, MSYS2's CLANGARM64 shell (above, "Try it")
builds against Qualcomm's AI Runtime SDK, QAIRT. Its license lets an
application carry QNN's runtime but not a source tree, so pktito ships
none of it. QAIRT 2.51 is one public zip of 2.97 GB, with no login; a
build takes its headers, and a run four of its files:

```sh
pacman -S --needed libarchive    # bsdtar, which takes from a zip what it is asked for
curl -fLO https://softwarecenter.qualcomm.com/api/download/software/sdks/Qualcomm_AI_Runtime_Community/All/2.51.0.260929/v2.51.0.260929.zip
q=qairt/2.51.0.260929
bsdtar -xf v2.51.0.260929.zip -C ~ $q/include/QNN $q/lib/aarch64-windows-msvc/{QnnHtp,QnnHtpV73Stub}.dll $q/lib/hexagon-v73/unsigned/{libQnnHtpV73Skel.so,libqnnhtpv73.cat}
make QNN=1 QNN_SDK=~/$q
cp ~/$q/lib/aarch64-windows-msvc/{QnnHtp,QnnHtpV73Stub}.dll ~/$q/lib/hexagon-v73/unsigned/{libQnnHtpV73Skel.so,libqnnhtpv73.cat} .
./pktito-c models             # the X Elite's edition: in models/, the lines it prints
./pktito-c -v talk.wav        # "... the encoder on the Hexagon NPU (models/...x1e80100.qnn)"
```

V73's are the X Elite's; the X2 Elite takes V81's (`QnnHtpV81Stub.dll`,
hexagon-v81's skel and .cat). The four go together: beside pktito-c.exe,
beside a program of yours that links libpktito.a, or beside libpktito.dll
where Python or Node loads it; or in a folder on PATH, as the examples'
own programs find them (examples/README.md), but never in the current
folder. Without the skel and its .cat beside QnnHtp.dll the NPU runs its
driver's own older QNN, which refuses the graph ("Can't read future
blob"), and the error says which is missing. The Snapdragon driver's
FastRPC writes `DSP_INFO UNSUPPORTED_KEY: 49`, 50 and 51 to stderr, twice,
the first time a process reaches the NPU (an X Elite's; an X2 Elite's
writes none): harmless, and pktito-c sends them to NUL unless
`PKTITO_QNN_LOG` asks for QNN's messages. A program of yours on libpktito
sees them on its own stderr, and turns it as pktito-c does if it wants
them gone (core/cli.c, hush_begin). A run first loads the graph onto the
NPU, 1.2 s; then test.wav's minute takes 0.52 s (tools/qnn/CLIMB.md,
2026-11-08).

## Vulkan GPU acceleration

On Linux and Windows, `make` builds opportunistic Vulkan compute acceleration
into `libpktito` by default (`VULKAN=1`; off by default on macOS, which uses
SME2 and ANE, and on Android cross-builds; override with `VULKAN=0` or
`VULKAN=1`). It requires **no Vulkan SDK at build time** (embedded SPIR-V
shaders in `gpu/shaders_spv.h` and minimal ABI declarations in `gpu/vk_min.h`)
and **no hard Vulkan runtime dependency** (`dlopen("libvulkan.so.1")` /
`LoadLibraryA("vulkan-1.dll")` at run time). Missing drivers, headless
servers, insufficient VRAM, or slower GPUs fall back quietly to the CPU.

On first use, a cached, load-resilient micro-benchmark compares every Vulkan
physical device against the host CPU across three compute tiers — Tier 1 FP16
cooperative matrices (`VK_KHR_cooperative_matrix`), Tier 2 native `PK_Q8`
integer dot products (`VK_KHR_shader_integer_dot_product`, half VRAM, zero
unpack), and Tier 3 universal `f16vec2` fallback (Vulkan 1.2) — picking Tier 1
whenever it runs within 85% of Tier 2 (stepping down automatically to compact
Tier 2 if FP16 weights exceed 85% of available VRAM/RAM). Auto-adoption is
per-model so a GPU is only used where it wins on speed for the model it runs:

- **Discrete GPUs:** adopted for all three when GPU beats CPU by ≥1.35×.
- **Unified iGPUs:** verified unified chips recorded in `gpu/CLIMB.md` run a
  ~2 ms 64×64×64 correctness check on their verified tier and adopt each model
  they beat the host CPU on. NVIDIA GB10 / N1X runs ASR and diarization.
  AMD Strix Halo and Vega 8 run the diarizer only. Intel Iris Xe is listed
  to stay on the CPU: its diarizer measured 1.06 to 1.08× on the GPU, and
  its timing fell either side of the bar from one run to the next. These
  choices are stable across runs. Unlisted unified iGPUs auto-adopt the
  diarizer when GPU beats CPU by ≥1.50× and stay on CPU for Parakeet and
  Cohere.

On **Intel Iris Xe**, try `--gpu` for long recordings or repeated use of a
loaded model. On a 12900HK (Linux) and an 1185G7 (Windows), a 640 s chapter
took 6.4 and 7.6 s with Parakeet v3, 4.8 and 4.5 s with Cohere nano, and
16.2 and 16.3 s with Cohere 2B, including startup. The decoder still runs
on the CPU. Both machines default to CPU for speech recognition and for
the diarizer. It was
quicker for a single 12 s clip and gives exact results. GPU output can
differ in punctuation, words and word times ([measurements and accuracy
checks](gpu/CLIMB.md#2026-12-11--results-on-the-two-iris-xe-drivers),
2026-12-11).

The encoders run end-to-end on the GPU, with read-only GPU weight caching
per `pk_model`. A diarizer's step is one `vkQueueSubmit`. A Parakeet encode
is one where the GPU finishes it in about 0.1 s and several of that size
where it does not, because a driver may stop a submission that runs for
seconds; each submission's last command is a four-byte copy the host reads
back, and one that never made it is a failed encode, which the CPU then
runs (`gpu/CLIMB.md`, 2026-12-03, "A submission cut off"). A device that
failed a submission is treated as lost: nothing more is sent to it or
destroyed on it, and the CPU finishes what was running. Windows resets a
GPU it finds not answering, and a driver may never return from a destroy
on the device it lost. The next transcriber or diarizer made opens a new
device, up to three times in a process, so a program that stays up is
back on the GPU without a restart (`gpu/CLIMB.md`, 2026-12-12):

- **Parakeet TDT 0.6B (`gpu/vk_parakeet.c`):** 2D subsampling, shared
  sinusoidal positions, and all 24 Conformer layers, with multi-chunk batching
  (`B <= 4`) and overlapped parallel CPU TDT decoding (`core/asr.c`). Across
  560 recordings (LibriSpeech 200 v2 + 6-language FLEURS v3), WER is
  indistinguishable from CPU `ref` (`1.49%` vs `1.51%` on LS200; `4.37%–4.45%`
  vs `4.42%` on FLEURS v3). On an RTX 5090 (Win11 vs 16c 9950X): `test.wav`
  (60 s) drops from `0.131 s` (`457×`) to **`0.055 s` (`1,092×`)**, and 5 min
  `long300` drops from `0.301 s` (`1,004×`) to **`0.148 s` (`2,040×`)**; on an
  RTX A4000 (Linux vs 8c Ryzen 7 5700X): `test.wav` drops from `0.541 s`
  (`111×`) to **`0.119 s` (`505×`, 4.55× faster)**; on DGX Spark GB10, an
  87-minute recording drops from `24.2 s` to **`8.6 s` (`2.8×`)**. One-shot CLI
  invocations pay ~0.35–0.55 s cold startup for Vulkan driver init and weight
  upload, which amortizes over long recordings (break-even ~1.5–2 min on GB10),
  multi-file CLI runs, `pktito-server`, and `pktito-app`; pass `--cpu` for
  short one-shot clips when cold latency matters more than throughput.
- **Nemotron-3 Diarization (`gpu/vk_diar.c`):** embed LayerNorm, all 31 RoPE
  Transformer layers (full FP32 RoPE FlashAttention), projection, 3-frame
  taps, upsampler, and speaker head; streaming speaker cache, FIFO, and
  `core/hold.c` stay untouched. On `conv2.wav` (60 s): RTX 5090 **`0.036 s`
  (`1,650×`, 3.0× faster than 9950X)**, RTX A4000 **`0.071 s` (`844×`, 4.66×
  faster than Ryzen 7 5700X)**, DGX Spark GB10 **`0.059 s` (`1,025×`, 2.35×
  faster)**, Strix Halo **`0.059 s` (`1,016×`, 1.39× faster)**, Vega 8
  **`0.354 s` (`169×`, 1.29× faster)**.

Control and introspection:

```sh
./pktito-c info                         # shows active or declined GPU, tier, and probe GMAC/s
./pktito-c --cpu talk.wav               # the CPU: ref's bits on every machine
./pktito-c --gpu talk.wav               # the GPU, even one the probe found slower; stops if there is none
```

`--cpu`, `--gpu` and `--npu` each name where the encoder runs, one at most,
and mean that device or nothing: pktito-c says why and exits 1 where it
cannot, and never runs another quietly. A GPU that fails partway through a
`--gpu` run leaves the rest to the CPU, so the output is whole, and the run
says so and ends 1. Without one it chooses (an NPU's
edition that is all here, else a GPU the probe adopts, else the CPU) and
`-v` says which. `PKTITO_GPU=0` in the environment keeps every model of the
process off the GPU, whatever a program built on the library asks of it:
it is for a machine whose Vulkan driver fails, under a program that has no
`--cpu` to give. `--gpu` then stops and names the variable.

From C / Rust / Python / Go, `pk_gpu_describe(&info)` reports the machine
probe for CLI or GUI About dialogs without loading a model, and
`pk_asr_set_gpu` / `pk_asr_gpu` / `pk_diar_set_gpu` / `pk_diar_gpu` control
and query each instance. `info.asr` and `info.diar` say which of the two
models a run left to choose puts on the GPU (a unified GPU may take the
diarizer alone). A transcriber opens its GPU encoder at the first audio it
hears; `pk_asr_gpu_open` and `pk_diar_gpu_open` open it at once and give the
same answer, for a program that must say what it runs on, or refuse to
start, before any audio arrives (`tests/gpucheck`). See `gpu/CLIMB.md` for full shader design, accuracy
tables, and per-board benchmarks across 10 GPUs.

## Environment variables

What a run does is said on the command line, or through the library's
calls. The environment holds three settings, and switches for testing.
Each takes what is listed and nothing else: `pk_model_load` refuses a model
where one holds anything other (`PKTITO_GPU=off`, say), with the variable
and what it takes as its reason, so a switch misspelt is not a run believed
switched (`core/env.c`).

| Setting                 | Read by     |                                                                                |
| ----------------------- | ----------- | ------------------------------------------------------------------------------ |
| `PKTITO_MODEL=FILE`     | pktito-c    | the recognizer's model, where no `-m` names one                                |
| `PKTITO_QNN_CACHE=FILE` | pktito-c    | where `--npu` keeps a graph it builds, and finds it the next time              |
| `PKTITO_GPU=0`          | the library | every model off the GPU, whatever the program asks ("Vulkan GPU acceleration") |

The switches pin what the library would have chosen, or show its working.
They are for a check or a measurement, and may change between versions:

| Switch                                        |                                                                                                                                             |
| --------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `PKTITO_KERNELS=NAME`                         | the CPU backend, by the name `pktito-c info` prints (`ref`, `neon`, `avx2`, ...); refused where the build lacks it or the CPU cannot run it |
| `PKTITO_GPU_DEV=N`                            | the GPU, by its place in Vulkan's list, 0 to 15, where the probe would pick among several                                                   |
| `PKTITO_GPU_TIER=1\|2\|3`                     | the GPU's arithmetic, a tier of `gpu/CLIMB.md`, where the probe would pick                                                                  |
| `PKTITO_GPU_BATCH=N`                          | the chunks encoded together, 1 to 4                                                                                                         |
| `PKTITO_GPU_CHECK=1`                          | the CPU's encoder run beside the GPU's, and how far apart they are, on stderr                                                               |
| `PKTITO_GPU_PROFILE=1`                        | each encode's time on the GPU on stderr                                                                                                     |
| `PKTITO_GPU_STALL=N`                          | the Nth wait for the GPU given up on at once, as where the GPU is lost, so the CPU takes over (a check's)                                   |
| `PKTITO_ANE_INFLIGHT=N`                       | the Neural Engine's predictions in flight, 1 to 4 (2)                                                                                       |
| `PKTITO_ANE_LOG=1`                            | each step of opening and loading a Core ML encoder on stderr, with its time                                                                 |
| `PKTITO_QNN_CHECK=1`                          | the CPU's encoder run beside the NPU's, and how far apart they are                                                                          |
| `PKTITO_QNN_LOG=N`                            | QNN's messages on stderr, 1 (errors) to 5 (debug), and the chip as QNN names it                                                             |
| `PKTITO_QNN_PROFILE=1\|optrace`               | QNN's profile of the compile and of each run (`npu/qnn.c`)                                                                                  |
| `PKTITO_QNN_LAYERS=K`                         | the graph through layer K only, to find where the NPU's numbers leave the CPU's                                                             |
| `PKTITO_QNN_TARGET=soc,arch,vtcm,dlbc,signed` | a graph built for another chip than this one                                                                                                |

## Transcribing a recording

The library has two ways in, a low level and a high one.

**The low level** is `pk_asr_run`: samples in, tokens with their times out,
all of the samples through the encoder at once. Its transcript is NeMo's
transcript of exactly those samples, bit for bit, and it does nothing else -
transcript = f(x). Beside it are the blocks pktito builds everything else
from, each as plain: `pk_vad_probs` and `pk_segments` (Silero's VAD and its
speech segments), `pk_chunks` (a recording cut into chunks), and
`pk_asr_run_chunks` (chunks transcribed, each chunk's decoder beside the
next one's encoder, several chunks at once where there are threads for
it). A caller who wants NeMo's behaviour, or processing of
their own, builds from these; examples/transcribe.c is a page of it.

**The high level** is `pk_asr_transcribe`: a recording of any length in, each
chunk's tokens out as soon as the chunk is done, with everything pktito
does for a long recording done for you. The recording is a `pk_audio`, its
length and a function that reads a stretch of it: samples in memory
(`pk_audio_floats`), or a file read as the library asks, so that an hour
need not be in memory at once. `pktito-c` transcribes with it, and reads a
file so. A recording need not be all there when the call starts: one still
being decoded has no length yet and a `wait` in its `pk_audio`, and is
transcribed as it comes ("While the file is still being read", below). It
does, in order:

1. **Finds the speech.** Silero's VAD gives a probability of speech every
   32 ms, and `pk_segments` turns them into segments as Silero's
   `get_speech_timestamps` does, a segment longer than a chunk split at
   its longest pause. Silero ends a segment at a pause of 160 ms (its
   `min_silence_ms`, 100, is five frames); the chunks are cut between the
   same segments ended at 64 ms, two frames, and the retry goes by Silero's.
   Silero's encoder, which a frame computes from its own samples, runs
   over the transcriber's threads, and only its LSTM on one: the same
   probabilities, 1.9 times as fast on a 9950X's 16 threads and a Pi 5's
   4, 2.9 on an M5 Ultra's 36 (backend/avx2/CLIMB.md, 2026-11-02).
2. **Cuts the recording into chunks** of at most 30.72 s (`max_chunk_s`,
   `--max-chunk`). A recording that fits is one chunk, heard whole, as
   NeMo hears a file. A longer one is cut at the last pause that fits, half
   way into it and at most a second into a long one, and the rest of the
   silence is left out. 30 s is where the error rate is as low as whole
   recordings' and the encoder's cost a fraction of theirs ("Long
   recordings"), and 30.72 s is 3072 mel frames, the length the Neural
   Engine's encoder is built for. A chunk whose cut falls in a silence under
   a second is heard with 2 s of the recording past it, room left in the
   chunk for that ("Where chunks meet").
3. **Keeps what lies between the speech.** Silero hears voices, not words,
   so singing and speech over music are not speech to it. What lies between
   the speech chunks is transcribed too, in pieces of at most a chunk, each
   heard 2 s past its cut, but not a silent piece, nor one under 3 s, of
   which the model makes words out of anything, unless it is 1 s or more
   and has speech past it to hear on into ("Between the speech").
4. **Transcribes each chunk** as `pk_asr_run` would, the same bits, the
   search over one chunk running beside the next chunk's encoder: 1.2 to
   5.6% less time where there are more than four cores. Of a chunk heard
   past its cut it keeps the words that start before the cut, and the next
   chunk opens with that chunk's copies of its first words, up to where the
   two agree.
5. **Hears dropped speech again.** A stretch of a chunk that Silero heard
   speech in but the model wrote no word for is transcribed again on its
   own (below). This and the context are where the high level leaves
   NeMo's transcript, on purpose; `context = 0` and `retry = 0`
   (`--no-context`, `--no-retry`) leave them out, and each chunk is then
   `pk_asr_run`'s.
6. **Hands each chunk to the caller** as it is done: its place in the
   recording, its tokens, how many of its stretches were heard again, and
   how far the run has got. The caller's function returns nonzero to stop
   the run there.

**In steps**, `pk_steps` is the high level with the transcribing handed to
the caller, for one who runs it on threads of their own: a server dealing
several recordings' chunks among its workers. `pk_steps_new` finds the
speech and cuts the chunks (1 to 3), and the rest is jobs, each a stretch
to hear - a chunk whole, or a stretch the retry hears again - which the
caller reads and hears with `pk_asr_run` on any transcriber, in any order,
and hands back with `pk_steps_put`. `pk_steps_take` has the chunks in order (4 to 6),
the bits `pk_asr_transcribe` gives, which is the same steps with its own
hearing of the jobs. The retry's stretches come one at a time, each heard
only while the recording's budget for them lasts. The VAD on its own is
`pk_asr_vad`, Silero's probabilities over a recording on the transcriber's
threads, and `pk_asr_speech`, its speech segments.

### Where chunks meet

The model writes a chunk as one utterance, so a cut in mid-sentence gets a
period, and the chunk after it a capital. At 30 s, of the cuts in long40
(LibriSpeech test-clean, 40 recordings, 2.6 hours) that line up with the
whole recording's transcript (`--max-chunk 3600`), v3 ended a sentence at
7% where that transcript goes on, v2 at 10%; in 26 English recordings of
court arguments, interviews and press conferences (89 minutes), v3 at 19%
and v2 at 37%.

So a chunk whose cut falls in a silence under a second is heard with 2 s of
the recording past the cut, and keeps the words that start before it: the
model has heard the sentence go on. The next chunk opens where the cut is,
and its first words, heard at the head of its window, have a copy in the
last chunk's, heard with what came before them. Up to the first of its
first four words that agrees with one of those - the same letters, case
and punctuation aside, starting within 4 encoder frames - the chunk opens
with the last chunk's words, and that word has the last chunk's letters
where the two differ in case alone. That takes out the capital, and a word
the cut fell beside that the next chunk wrote again ("again, there | There
was no") or in part ("reve" for "grieve").

|                              | long40, v3    | long40, v2    | 26 talks, v3 | 26 talks, v2 |
| ---------------------------- | ------------- | ------------- | ------------ | ------------ |
| false sentence ends at a cut | 22 → 10 (3%)  | 30 → 11 (3%)  | 36 → 7 (4%)  | 70 → 2 (1%)  |
| false capitals after one     | 22 → 4        | 23 → 10       | 37 → 5       | 80 → 2       |
| sentence ends lost at one    | 5 → 2         | 7 → 8         | 5 → 4        | 1 → 5        |
| WER                          | 2.27% → 2.19% | 1.89% → 1.95% |              |              |
| chunks                       | 350 → 368     | 350 → 368     | 226 → 239    | 226 → 239    |

The cost is the audio heard twice, 5.1% more on long40 and 7.3% on the
talks, and the chunks, which leave room for it. The false ends left are at
pauses: their median on the talks is 2 to 3 s, where none is heard past.
WER moves as it does when any cut moves - per recording, by up to six
errors either way, words the model spells either way ("colour", "color")
as its windows move. Without the retry 2 of
long40's 368 chunks dropped speech with v3 (68 words, WER 2.54%) and 1 with
v2 (53); the retry hears it again. On AliceBench v2 drops three phrases
from windows heard past their cut, phrases that chunks without context
keep (the chunks of 2026-10-31, and `--no-context`'s): "said the Cat"
(chapter 6), "it was Bill, the lizard" (11) and "And how many hours a day
did you do lessons?" (9). v3 drops none. Each drop depends on where its
window ends, not on whether the window goes past the cut. With the window
ending 0, 0.25, 0.5 and so on up to 3 s past the cut, chapters 6 and 9
lose theirs at 2 s alone, and chapter 11 at 6 of the 12 ends. The retry
hears chapter 9's again. The other two are under the speech it needs: 1 s
after a sentence ends, 2 s inside one.

A cut can fall inside the last chunk's last word, which that chunk keeps,
since the word starts before the cut. The next chunk may open with the
same word again: if it has the same letters and starts before the last
chunk's copy ends, it goes ("talking familiarly | Familiarly with them" in
AliceBench's chapter 3, "Lewis Carroll. | Carroll." in chapter 10, v2).
The retry does not hear again what the last chunk's words cover of the next
chunk's head; in chapter 3 it had put back "Familiarly with the" after
the seam took it out.

A chunk ends at the last pause that fits, which makes as few chunks as
those pauses allow. At Silero's 160 ms, conversation goes 10 to 21 s
without one, and a segment longer than the room left ended its chunk
early: 52 of the talks' 239 chunks ended under 20 s. So the chunks are cut
at pauses of 64 ms, and are 30.72 s at most, the Neural Engine encoder's
length, which pads a shorter chunk to it: at 30 s every window was at least
2.3% padding. A window there costs the same however much it holds, so the
chunks are most of its time. A CPU's work is the audio heard, and that is
about the same: on long40 4.9% of it heard twice, where it was 5.1%.

| from 160 ms and 30 s         | long40, v3    | long40, v2    | 26 talks, v3 | 26 talks, v2 |
| ---------------------------- | ------------- | ------------- | ------------ | ------------ |
| chunks                       | 368 → 354     | 368 → 354     | 239 → 217    | 239 → 217    |
| false sentence ends at a cut | 10 → 11       | 11 → 14       | 7 → 5        | 2 → 2        |
| false capitals after one     | 4 → 6         | 10 → 13       | 5 → 3        | 2 → 1        |
| WER                          | 2.19% → 2.12% | 1.95% → 1.99% |              |              |

Each part on its own, long40's chunks and the talks': 64 ms 364 and 223,
96 ms 366 and 231, 192 ms 371 and 243, 288 ms 373 and 250; 30.72 s 359 and 235. The fewest that could hold the words, cut anywhere between two and
with no silence or context in a chunk, are 333 and 193.

What did not work, on the same recordings (v3 unless named, no retry):

- **2 s heard before the cut too**, so that the next chunk opens in the
  sentence: 1 false capital, but a window that opens inside speech, not in
  the silence a chunk opens in, makes the model drop it - 22 of 386 chunks
  lost 771 words (WER 5.65%). With those edges at the quietest 100 ms
  within half a second of 2 s, 18 chunks lost 571.
- **The search carried over the cut** in the last chunk's state, so that
  it knows the sentence is under way: the model then writes nothing for
  the first seconds of a window, in 102 of 350 chunks with no context
  heard and in 210 of 386 with 2 s each side.
- **Whole speech segments either side of the cut**, so that every window
  opens and ends in a silence, with the cuts moved as in the next item: no
  speech dropped, but those within 6 s took v2's false ends on the talks
  only from 37% to 19%, for 17% more audio, and those within 10 s to 3%,
  for 92% more.
- **Cutting at the longest silence** in the 8 s before a chunk is full:
  fewer cuts in mid-sentence on read speech (46% to 17%), none fewer on the
  talks, and no fewer false ends.
- **1 s past the cut**: v2 kept 15 false ends on long40 and 7 on the talks.
  3 s did no better than 2, for 7.3% and 11.4% more audio.
- **Cutting at the longest pause**, the cuts planned over the whole
  recording for as few chunks as the last pause makes (both models, the
  retry on): the talks' false ends 7 to 9 (v3) and 2 to 5 (v2), for more
  cuts in a pause over a second, where none is heard past.
- **The last pause of a segment longer than a chunk**, not Silero's
  longest: 2 of the talks' 239 chunks fewer, none of long40's.

### When the model drops speech

Parakeet now and then writes nothing for speech it plainly hears. Over the
12 chapters of LibriVox's _Alice's Adventures in Wonderland_ (AliceBench,
3 hours, at b937d71), v2 gives nothing for the first 28 s of chapter 8, of
the first chunk of chapters 7, 9 and 12 keeps only LibriVox's announcement
and drops what follows it, the chapter's title among it, and drops words
of chapters 3, 8 and 9; v3 gives nothing for 27 s of chapter 7, and drops
chapter 5's title, the "End of chapter" of chapters 4, 5 and 8, and lines
of chapters 7, 10 and 11. It is the model's failure, not pktito's: NeMo
3.0's own float32 transcription of chapter 8's first chunk is empty too,
and in chapter 10's first chunk as 5b85618 cut it, which v2 gave nothing
for, blank beat the next word at every frame the search visited (by 0.02
logits at the closest). Heard again on its own, each of those stretches
gives its words. Which ones drop moves with the cuts: 88293f2's took
chapters 2 and 10 out of v2's, and chapter 1's closing credits out of
v3's.

So the high level hears a stretch again, once, when:

- no word of the chunk covers it - before the first word, between two, or
  after the last - and Silero heard at least 2 s of speech in it, or 1 s
  where it follows the end of a sentence or ends the chunk. At 1 s inside a
  sentence a FLEURS Polish recording's "km", said "kilometrów
  kwadratowych", left a second after it that gave "metrów kwadratowych." a
  second time; at 2 s between sentences six of AliceBench's chunks lose
  words that 1 s gets back, v3's "End of chapter five." among them, as
  chapter 1's "End of chapter one" was lost on 5b85618's chunks. Since
  88293f2's cuts v2 drops only that ending's "End of", under a second of
  speech, too little for either;
- its speech is no more than 4 dB quieter than the recording's speech, or
  3 dB quieter than its chunk's (below). What the model drops is the voice
  the rest of the recording is in; a voice in the background, which Silero
  hears as speech too, is quieter, and hearing it again puts the
  background's words in. AliceBench's dropped stretches, as 5b85618 cut
  the chapters, lie -3.6 to +2.7 dB from their chapters' speech. The
  exception is chapter 9's "And how many hours a day did you do lessons?"
  (v2), in a passage read softly: 4.9 dB under the chapter's speech, 1.8
  dB under its chunk's. Pink noise and a telephone band draw no retry, nor
  do two songs;
- the stretches heard again for nothing so far are under a fifth of the
  recording, or a chunk if that is more: music that Silero takes for
  speech gives no words however it is cut, and costs at most a fifth more
  time. A stretch that gives words costs none of it, since it is speech
  the model dropped. When every stretch was charged, long40's 1320-122612
  (134 s, v3, chunks cut at Silero's own pauses into 30.72 s) left its
  second dropped stretch, 49 words, unheard after its first. A stretch is
  heard again at most once, so the retries hear at most the recording
  over again, whatever they give.

The level's test was set in pktito-app on LibriSpeech recordings with
three other speakers mixed in. At 10 dB SNR stretches were retried down
to -24 dB, and WER went from 6.21% to 9.20% with every one heard again,
and to 6.02% at 4 dB; at 5 dB SNR, 19.88%, 21.91% and 19.79%. Mixed again
from long40, each of its first 24 recordings with the next three
speakers looped to its length, WER is:

|                            | v2, 10 dB | v2, 5 dB | v3, 10 dB | v3, 5 dB |
| -------------------------- | --------- | -------- | --------- | -------- |
| no retry                   | 3.82%     | 12.05%   | 14.35%    | 31.48%   |
| every stretch heard again  | 5.48%     | 15.60%   | 10.57%    | 24.29%   |
| 4 dB under the recording's | 3.86%     | 13.60%   | 8.11%     | 22.62%   |
| or 4 dB under its chunk's  | 3.91%     | 13.91%   | 8.04%     | 22.75%   |
| or 3 dB under its chunk's  | 3.86%     | 13.62%   | 7.99%     | 22.62%   |

Under the babble, v3 drops much of the reader's speech, and the retry
hears it again. v2 drops less, and at 5 dB the retry costs it 1.55 points
in the background's words. A chunk's own speech at 3 dB takes back
chapter 9's line and leaves the mixes as they were. At 4 dB it lets in
more of the background.

A chunk that gave no words at all is heard again in two halves, cut at its
quietest 300 ms within its middle third, since whole it would give nothing
again. A retry's tokens go in among the chunk's at their own times. In
pktito's AliceBench run (2026-11-02) the retry gives v2 177 more words in
5 of the 12 chapters and v3 181 in 6, WER against the book's text from
2.55% to 2.18% and from 3.00% to 2.46%, and every chunk with nothing to
retry is the same bits as `--no-retry`'s. On the sets the rest of this
README measures - ls200 (v2), the six FLEURS sets (v3), and the two
LibriSpeech long-form sets with both models, 1,224 recordings in all - it
heard nothing again in the chunks of 2026-10-29, and every transcript and
WER was as without it (`tests/wercheck.py --retry`). When chunks are heard
past their cuts, a few of long40's and long300's drop speech, which the
retry hears again ("Where chunks meet").

The rules and their numbers were found in pktito-app, which shipped them
first (2026-10-26), and are core/transcribe.c's now, with the same
measurements in its comments.

Cohere Transcribe 2 has a rule of its own. It drops speech where the
recording changes language inside a chunk, 4 to 11 s at a time, and
that speech can be far under the recording's level, so a stretch of 4 s
or more of Silero's speech with no word is heard again whatever its
level, inside the same budget. On 5.5 hours of English (PickBench's long
recordings and AliceBench) nano heard nothing again and the 2B one
stretch; on 12 recordings with another language spliced in, every gap
pk_marks found was heard again and written (docs/COHERE.md, "A language
that changes mid-chunk").

### While the file is still being read

A recording does not have to be whole before its transcription starts. A
compressed file's decoder can take longer than the transcription itself (a
phone's read 39 minutes in 26.5 s and transcribed them in 10, in the
Android app's log), and
the two have no need to take turns. A `pk_audio` with no length yet
(`n < 0`) has a `wait`, which the library calls to say how far it needs the
recording to be readable, and which returns when it is or the recording
has ended. Everything else is `pk_asr_transcribe` as above, and the
transcript is the one the recording read whole gives, token for token.

What made that possible is that almost nothing in the steps above needs
the whole recording:

- **The VAD** is causal: a frame's probability comes from the frames
  before it.
- **The segments** are Silero's state machine, a frame at a time, and a
  segment is final once the next one has started, which its padding waits
  for.
- **A chunk** is sure once the first segment that does not fit in it is
  known: it is cut about one more stretch of speech after its end has been
  heard. A stretch of music, which is cut into equal pieces, waits for the
  speech after it.
- **The retry** is the exception. What it hears again is measured against
  the whole recording's speech (the 4 dB gate) and paid for from the whole
  recording's budget, in the chunks' order. So the retries wait for the
  end, and a chunk that may have one is marked `provisional` when it first
  comes and comes once more after the last chunk. On AliceBench that is 8
  of 391 chunks with v2 and 10 with v3; in recordings with other voices in
  the background, where Silero hears more speech than the model writes, 67
  and 179 of 228.

tests/growcheck holds it to the whole recording's tokens, with the
recording there a wait at a time, all at once, or in any amounts between:
AliceBench's twelve chapters, long40, long300, and long40's first 24
recordings with three other speakers mixed in at 10 dB SNR, where the gate
decides the most, with both models (2026-11-19, 90 recordings a model;
breaking the retry's level or its place on purpose fails on the mixed set
and not on AliceBench). On a 9950X's 16 threads, a 39.5 minute podcast
(v2):

| The recording comes                        | read whole first | as it comes |
| ------------------------------------------ | ---------------- | ----------- |
| from a file                                | 6.6 s            | 6.6 s       |
| down a pipe from `cat`                     | 6.7 s            | 6.4 s       |
| from ffmpeg decoding its MP3 (2.5 s alone) | 9.1 s            | 7.3 s       |
| at 88 times real time (27.0 s alone)       | 33.6 s           | 27.3 s      |

The last row is a phone's decoder: the transcript is done 0.3 s after the
file is. `pktito-c` transcribes a pipe this way, and prints at the end.
With `--speakers` it still copies the pipe first, since it runs the
diarizer before the recognizer. A recording that ends before its first
chunk is cut, one of a chunk or two, is read whole from there, exactly as
before. With the Neural Engine a recording still being read keeps two
calls in flight, as a file's chunks do, and a chunk's words come once the
recording has been heard two chunks past it: the same podcast on an M4 Pro,
5.59 s from a file, 5.18 s down a pipe, and 5.85 s down a pipe with one call
at a time (three runs each, the machine in use, 2026-11-19).

### How it got here

- **2026-10-20**: recordings longer than a chunk cut at Silero's silences,
  each chunk transcribed whole; 30 s chosen over 10 s to whole recordings
  on 45 minutes of stitched LibriSpeech, then checked over every speaker of
  test-clean, no chunk lost ("Long recordings").
- **2026-10-22**: what lies between the speech transcribed too, after a
  sung recording lost three quarters of its words; silent pieces and
  pieces under 3 s left out, after the model made words of 27 of 28
  one-second pieces of music ("Between the speech").
- **2026-10-26**: the retry, in pktito-app, after AliceBench's chapters
  came back without their openings; gated at 4 dB after recordings with
  background speakers.
- **2026-10-28**: each chunk's decoder beside the next chunk's encoder
  (`pk_asr_run_chunks`), 1.2 to 5.6% faster on more than four cores.
- **2026-10-29**: all of it one call, `pk_asr_transcribe`, with a way to
  stop, so that a program gets what pktito-app does without writing it
  again, and pktito-app the pipelined run it could not use while the retry
  and its Stop button lived outside the library.
- **2026-11-01**: a cut in a short silence heard 2 s past, and the seam,
  after pktito-app's transcripts broke a sentence at every cut: false
  sentence ends on 26 talks from 19% of cuts to 4% (v3) and 37% to 1% (v2)
  ("Where chunks meet").
- **2026-11-02**: chunks cut at pauses of 64 ms and 30.72 s long, for the
  Neural Engine's windows: 4% fewer chunks on read speech, 9% on the talks,
  WER and false ends at the cuts about level ("Where chunks meet").
- **2026-11-02**: after pktito-app's AliceBench run, three fixes:
  - the word a cut fell in is no longer written twice;
  - the retry no longer hears again what the last chunk's words cover;
  - a stretch in a passage read softly is heard again, against its chunk's
    speech.
    The retry's budget is now charged only for stretches that give nothing.
- **2026-11-02**: a recording's chunks several at once on 8 threads or more
  (`pk_asr_run_chunks`), after pktito-mac's profile had an M5 Ultra's CPU
  path keeping 21 of its 36 cores busy: twice as fast there, a fifth on a
  9950X, the same bits ("How fast").
- **2026-11-02**: Silero's encoder over the transcriber's threads, its LSTM
  alone on one: the VAD 1.9 to 2.9 times as fast, a recording 2% faster on
  a 9950X and 6% on an M5 Ultra, the same bits ("Transcribing a
  recording").
- **2026-11-09**: the recording read a stretch at a time (`pk_audio`),
  not handed over whole as floats: an hour's peak on a 9950X's 16 threads
  833 MB rather than 1,048, a chunk at a time 692 rather than 914, the same
  as 23 minutes' and the same bits; a Pi 3B+'s hour in 61 minutes, which
  had not finished in 100.
- **2026-11-09**: a pipe's samples copied to a scratch file on disk and
  read a stretch at a time, as a file's are, not held whole: an hour down a
  pipe peaked at 832 MB on a 9950X's 16 threads rather than 1,057, a chunk
  at a time 692 rather than 918, a file's figures and the same bits.
- **2026-11-19**: a recording transcribed while it is still being read
  (`pk_audio`'s `wait`), after the Android app's decoder took longer than
  its transcription: 39.5 minutes behind a decoder at 88 times real time
  done in 27.3 s rather than 33.6, the same tokens ("While the file is
  still being read").

## Long recordings

The encoder hears a recording whole - its attention is over every frame -
so its work grows with the square of the length and its memory with the
length. pktito cuts anything longer than `--max-chunk` at its pauses: Silero's
VAD finds the speech, segments longer than a chunk are split at their
longest pause, and each cut falls half way into the last pause of 64 ms that
fits, at most a second into it. Over 12 LibriSpeech chapters stitched
into recordings of 1.5 to 5 minutes (`tools/corpus.py longform`, 45 minutes,
7,098 words):

| `--max-chunk` | 10 s  | 20 s  | 30 s      | 60 s  | 120 s | whole |
| ------------- | ----- | ----- | --------- | ----- | ----- | ----- |
| v2            | 1.80% | 1.70% | **1.58%** | 4.27% | 1.68% | 1.58% |
| v3            | 2.27% | 2.16% | **2.06%** | 2.45% | 2.10% | 2.24% |

30 s is as good as the whole recording for v2 and better for v3, at a
fraction of the attention's cost. The 60 s outlier is one 58 s chunk that
came out as its last sentence: NeMo 3.0 in float32 and the float64 reference
lose the same on the same samples, and a start 2 ms earlier avoids it in all
three. That is the model's own failure, and a reason not to hand it long
stretches. At 30 s it did not happen once over every speaker of test-clean
(40 recordings, 2.6 hours, 350 chunks a model): the slowest chunk came out
at 3.1 tokens a second against a median of 5.3, and WER was 1.89% (v2) and
2.27% (v3) over its 23,874 words.

### Between the speech

Silero hears voices, not words, and singing or speech over music is not
speech to it: of a 4.6-minute song sung over a synthesizer it found 30 s. So
what lies between the speech chunks is transcribed too, in the fewest pieces
of at most `--max-chunk`, all of a length. Of that song v2 gives 458 words
where it gave 118 with the gaps skipped, and NeMo 3.0's transcript of the
whole of it has 453; v3 gains 308.

Two kinds of piece are left out. A silent one - no 32 ms of it within 50 dB
of full scale - holds nothing to hear; the quietest of the 42 half-minutes
of music below is -32 dB in its loudest 32 ms. And a piece shorter than 3 s,
of which the recognizer makes words out of anything, digital silence
included. Random pieces of 7 instrumental tracks by Kevin MacLeod
(incompetech.com, CC BY 4.0: Carefree, Investigations, Local Forecast -
Elevator, Monkeys Spinning Monkeys, Sneaky Snitch, Volatile Reaction,
Wallpaper; 18.9 minutes), 28 of each length, each transcribed whole by
8c735c1, which heard any recording that fit in a chunk whole; how many came
out with words:

| piece | 1 s | 1.5 s | 2 s | 3 s | 4 s | 6 s | 9 s | 14 s | 20 s | 30 s    |
| ----- | --- | ----- | --- | --- | --- | --- | --- | ---- | ---- | ------- |
| v2    | 27  | 2     | 1   | 0   | 0   | 0   | 0   | 0    | 0    | 0 of 42 |
| v3    | 12  | 5     | 3   | 1   | 1   | 2   | 0   | 0    | 2    | 0 of 42 |

The 1 s pieces said "Yeah.", "Mm." or "Uh". Of 12 kinds of synthetic noise
and hum, v2 heard words in 10 one-second pieces and in none from 1.5 s up;
v3 in none but one, a sentence of Spanish out of 9 s of white noise at -70
dB, which is silent now. v3 makes a phrase of music now and then ("And then
we're not going to be able to do that.", over 23 s of Investigations), as
NeMo's own v3 transcript of the whole of Sneaky Snitch has a sentence; a
gap's words are kept as they come.

A gap's cuts fall where they fall, since Silero cannot say where its words
are, and a word cut in two was written by both pieces, or by neither. Of
another song, 4.5 minutes sung over music (Peter's, 2026-11-24, LIB-18),
Silero hears no speech from 41 s to 200 s, and on one decoding of it a cut
at 29.98 s fell in a sung "motive", which both sides wrote ("and a motive.
Motive needs a soul"); on another the 3 s that held "my role. Deception
needs a motive" lay between two speech chunks, under 3 s, and was left
out. So each piece is heard 2 s past its cut, as a speech chunk is at a
short pause, and keeps the words that start before it, the next chunk
opening with that piece's copies of its first words ("Where chunks meet");
and a piece of 1 to 3 s that is not silent is transcribed too where the
whole 2 s past it is there, heard on into the speech after it. Where a
speech chunk ends and a piece begins, nothing is heard past the cut, and a
word it fell in comes out whole from the one and as its end from the
other ("misunderstood. | Understood my role"): so the piece's first word
goes where its letters are the end of the last word's, three or more and
fewer, it starts in the piece's first five encoder frames (0.4 s), and
that word ends within 0.4 s before the cut. Both lines come out whole. Against each recording's transcript whole (`--max-chunk
3600`), runs of three words or more lost in six decodings of four songs
went from 45 to 32 words with v2 and from 38 to 23 with v3, and the words
written twice at a cut from 1 to 0. Of 40 of LibriSpeech's long40 with 1.5
to 6 s of those songs in each of their pauses, at 3 dB under the speech,
v2 left out 821 of the reference's words where it left out 831, v3 774
where 769. long40 itself, and 12 of its recordings with their pauses taken
out, with a song under them at 10 and 0 dB and with six other readers
under them at 5 dB, come out as they did with both models, word for word;
the talks (their 28 recordings) have 3 chunks more, and one of them, from
Apollo 11, four words different.

The five frames are from cuts made in words on purpose (M4 Pro,
2026-12-03, LIB-20): AliceBench's twelve chapters and long40, each heard as
one gap with nothing past a cut, in pieces of 7, 8, 9, 10, 11, 13, 20 and
30.72 s, by v2, v3 and Parakeet Ultra (models.json's `parakeet-ultra`):
37,537 places where two pieces meet with words either side. Of the first
words there whose letters are the end of the last word's, each held
against the book's or LibriSpeech's text and the recording's transcript cut
at its pauses, 121 were the end of a word cut in two ("unimportant. |
Important.", "caterpillar. | Pillar that") and 10 were said ("one hand, |
And a piece of bread", "a happy husband. | And would"):

| the piece's first word starts in frame | 0   | 1   | 2   | 3   | 4   | 5 to 12 | 13 on |
| -------------------------------------- | --- | --- | --- | --- | --- | ------- | ----- |
| the end of a word cut in two           | 3   | 17  | 46  | 47  | 8   | 0       | 0     |
| a word that was said                   | 1   | 0   | 0   | 1   | 2   | 4       | 2     |

All but one of the 121 follow a word that ends within 0.4 s of the cut. So
the rule takes 120 of them out and 4 of the 10 with them; within a second
of the cut, as it first was, it took 8 of the 10. With one more, "a long
hand. | And a sad tale" (v3; the book has "a long and a sad tale"), it is
one word wrong either way.

What did not work, on the same recordings:

- **A speech chunk heard 2 s past its end** where music follows it: the
  model drops speech from a window that ends in music - one chunk's 62
  words came out as 17 - and v2 left out 82 more of the 40 recordings'
  words, v3 55.
- **A short gap given to a speech chunk** whole, rather than heard as a
  piece: as the head of the chunk after it, the window opens in music and
  v2 left out 47 more words of 12 of those recordings; as the tail of the
  one before it, v3 72 more of the 40.
- **A gap's cuts at its quietest 96 ms** within 3 s of where they fall:
  the songs' lost runs went from 32 to 52 words with v2.
- **A short piece with nothing past it** to hear, at a recording's end:
  "Mm-hmm", "Yeah" and the like at the ends of 6 of long40's recordings
  and 12 of the 12 with a song under them at 10 dB.
- **The cut word's rule wherever a chunk is heard to its cut alone**, as
  it first was (0237012): two speech chunks at a pause of a second or
  more are, and there it took the "And" out of "with each hand. | And
  now, which is which?" (AliceBench's chapter 5, v2), which was said. By
  the model's times a pause looks like a cut in a word: of 683 such
  pauses in AliceBench, long40, long300, four podcasts and a play, by the
  three models (2026-12-03, LIB-20), the last word ends within 0.4 s of
  the cut at 575, its full stop four frames long, and the two first words
  whose letters are the end of the last word's are that "And", v2's and
  Parakeet Ultra's. And with `--no-context`, where every chunk is: it took
  the "and" out of "in a golden band, | and never part" (long40's
  908-157963, all three models) and a chunk was no longer NeMo's.

A recording that fits in a chunk is one chunk if it has speech and a gap if
it has none, so the VAD runs on it too: 8 ms of the 0.25 s a 30 s recording
took on the M4 Pro with the VAD on one thread. Speech is cut as it was, and recordings of it barely
change: no recording of the LibriSpeech sets above has a gap to transcribe,
and 4.67 hours of conversational recordings gained 13 pieces, 84 s and one word
between their speech chunks ("Seven.", v2), not one of which changed. The
song costs what it holds: its transcription takes 2.14 s on the M4 Pro where
it took 0.43, hearing 276 s rather than 52.

## Streaming

`--stream` reads its input as it arrives and transcribes each stretch of
speech when a pause of `--pause` ends it (VADIterator, Silero's streaming
state machine). Only what Silero calls speech: a live input's singing is not
transcribed. The pause is a trade between how soon a line appears and how
much the model hears at once. On the same long-form set:

| `--pause` | 100   | 300   | 500   | 700   | 1000      | 1500  | 2000 ms |
| --------- | ----- | ----- | ----- | ----- | --------- | ----- | ------- |
| v2        | 3.10% | 2.21% | 2.04% | 1.86% | **1.66%** | 1.66% | 1.68%   |
| v3        | 4.02% | 3.01% | 2.72% | 2.21% | **1.89%** | 1.78% | 1.73%   |

## Captions

`--srt` and `--vtt` write a subtitle track from the words' times: lines of
42 characters at most, one or two to a cue, each cue shown from its first
word until a little after its last. The cut is not the greedy one, filling
each cue until the next word will not fit, which leaves a word or two to
flash by at the end. Every possible cue is laid out and timed, and the track
is the cheapest path through all of them (core/captions.c, after
docs/caption-spec.md): a long pause is always a cut, a sentence's end or a
comma is a good one, a cue shorter than a second or faster than 20
characters a second costs, and in English no cue or line ends on "the" or
"to", or splits "going to" and the other semi-modals. A cue that a pause
of a second cuts in mid-sentence ends in an ellipsis, "So I…", as the
Netflix and DCMP style guides mark a pause: right whether the speaker
trailed off, hesitated or broke off, which the times cannot tell apart.

Japanese, Chinese and Korean have their own line and reading rate, from
Netflix's style guides for subtitles in the language spoken: 16 full-width
characters a line (18 in Chinese at need), and at most 9, 11 and 14 of
them a second, a Latin letter, a digit or a space counting half. Japanese
and Chinese are written without spaces, a word there a character or a few
(`pk_tword`'s `glued` says no space goes before it), and a line of
Japanese breaks where the writing shows a phrase starting, after hiragana
and before a Chinese character or katakana, and not inside a katakana
word, a number, or before a small kana or a long vowel mark. Of the 208
line and cue ends in Cohere nano's subtitles of FLEURS's 60 Japanese
recordings, 194 fall after a mark or before a phrase. Chinese shows no
such thing: 48 of its 125 fall between two characters, some of them
inside a word ("目 / 前"), which only a dictionary would know
(docs/COHERE.md, "Text that is not European").

v3 writes 25 languages and does not say which it heard, so for its
transcripts the English rules follow the words: `pk_language_guess`
(core/language.c) scores each language by how many of its commonest
words the transcript uses, a word weighing more the fewer languages share
it, and answers when one leads by half again. Its table, each language's
100 commonest words, uses data derived from FLEURS (google/fleurs, CC BY
4.0; tools/langwords.py counts it). On FLEURS's dev and test transcripts,
which the table never saw, English is called English by mistake in none
of the texts of 20 words or more, and English texts are found 99.6% of the
time at 20 words, all of them from 50; on v3's own transcripts of FLEURS
and LibriSpeech, all of them from 20 (`tests/langcheck --eval`). Five
languages more are told by their writing alone, which Cohere Transcribe
writes: Japanese by its kana, Chinese by Chinese characters without any,
Korean by Hangul, Arabic by its letters, and Vietnamese by its vowels with
tone marks. Of FLEURS's 707 dev transcripts in the five, 703 are told and
none wrongly, and none of 1278 in nine other languages is
(`tests/langcheck --scripts`). `--json` names the language too (below,
"JSON").

The track is the library's `pk_captions`, which the desktop app's subtitles
come from too. It takes the words' language: pktito-c gives it the one
`--language` told the model, else "en" for v2's words and
`pk_language_guess`'s answer for another model's.

`make check-c` holds it to the spec's own cases (tests/capcheck.c),
including the nine words that greedy packing cuts 8 + 1 and this cuts 4 + 5,
and to an exhaustive search over every partition of 3000 random
transcripts. 20000 words take 17 ms on an M4 Pro.

## Sentences

The models write cased, punctuated text, and a transcript reads best a
sentence to a line. `pk_sentences` (core/sentences.c) finds the sentences in
a recording's tokens. A sentence ends at a word ending in . ? ! or an
ellipsis, before any closing quote or bracket, except where the mark ends
nothing:

- the next word starts with a small letter. The mark closes a question or
  a cry the sentence goes on past ("What is a caucus race?" said Alice;
  "Was ist ein Kaukasrennen?" sagte Alice), or an abbreviation's ("np.
  zastosowanie").
- the word is shaped like an abbreviation - one capital ("George W. Bush",
  "M. Fogg"), a period inside it ("U.S."), letters and no vowel ("Dr.",
  "Mrs.", "św."), and in German a number ("am 6. Oktober") - and its times
  say no sentence ended there.

The times are TDT's, which gives each token a duration of 0 to 4 encoder
frames (0.32 s). A sentence's last period is given the pause after it; an
abbreviation's lasts a frame or two, the word it stands for said on after
it. Of the 114 words shaped like an abbreviation before a word with no small
letter in the sets below, read against their texts, the 76 inside a
sentence have a period of 1 frame (44 of them), 2 (28) or 3 (4), and the 38
that end one 4 (27), 3 (9) or 2 (2). The pause from the end of the word's
letters to the next word says less: up to 0.48 s inside a sentence, and as
little as 0.24 s at an end. So such a word ends a sentence when its period
lasts 3 frames or more, or the next word starts 0.56 s or more after its
letters. That gets 5 of the 114 wrong: "I'm I. | And" and
"Roger W. | Barnett", twice each, with periods of 3 frames, and
"LibriVox.org. | That's", 2 frames and 0.40 s. The period alone gets 6
wrong, and the pause alone 10 at its best (0.56 s) and 16 at 0.32 s.

Neither rule reads a list of one language's abbreviations, so both hold in
each alphabet the models write - Latin, Greek and Cyrillic, whose letters
have a case and whose words have vowels. German's ordinals, and the small m
of "mister" and "misses" that the models write at an English sentence's
start, are the only rules of one language, and `lang` NULL leaves them off.
Writing with no capitals has neither exception: a sentence ends at 。 ？ ！
in Japanese and Chinese, at . ? ! in Korean and at . ؟ in Arabic, wherever
the model wrote one; and Vietnamese's vowels with tone marks are vowels and
have a case, so "thế." is no abbreviation. In Cohere nano's transcripts of
FLEURS's 60 recordings in each of those five, every such mark ends a
sentence (64, 68, 68, 61 and 65 of them).
A sentence longer than 30 s is broken after the last comma, semicolon,
colon or dash that leaves a first part of 10 to 20 s, else at the longest
pause there, as pktito-app breaks them, and is flagged `PK_SENTENCE_LONG`.

Against a sentence at every . ? ! and ellipsis, broken at 30 s the same
way - pktito-app's lines until now - the ends `pk_sentences` takes out are
(`tests/sentcheck --eval`):

|                                 | sentences   | ? ! before a small letter | . before one | an abbreviation's shape |
| ------------------------------- | ----------- | ------------------------- | ------------ | ----------------------- |
| AliceBench, v2                  | 1703 → 1624 | 74                        | 5            | 1                       |
| AliceBench, v3                  | 1893 → 1822 | 65                        | 5            | 1                       |
| long40, v2                      | 1310 → 1288 | 12                        | 5            | 5                       |
| long40, v3                      | 1332 → 1316 | 9                         | 0            | 7                       |
| long40, Cohere nano             | 1444 → 1391 | 12                        | 14           | 33                      |
| FLEURS's six sets, v3           | 420 → 415   | 0                         | 1            | 4                       |
| LibriVox in seven languages, v3 | 4848 → 4720 | 61                        | 14           | 55                      |

The LibriVox set is the first four recordings of eight books, 10.8 hours:
Carroll's _Alice_ and Hoffmann's _Klein Zaches_ in German, Verne in French,
Collodi in Italian, Dickens in Dutch, Reymont in Polish, Castelo Branco in
Portuguese and Cervantes in Spanish. Read against the texts, 5 of the 324
ends taken out were sentences' ends: four periods before a sentence the
model began with a small letter ("replied the Boolaroo. | the worst
punishment", Italian "canzonarlo. | smetti", Dutch "naar huis. | einde van
hoofdstuk", Polish "miejsce. | łańcuch"), and "LibriVox.org. | That's".
Two more could be either. Sentences that joined ran past 30 s and were
broken three more times, once on AliceBench and twice on LibriVox, and one
break moved.

The words' times count from one start, in milliseconds of the recording:
`pk_twords` makes them of what a chunk heard and where the chunk starts.
Each has the end of its letters too (`said`), so what its closing marks
were given is its end less that. A sentence's end depends on its own words
and the word after it alone, so a caller hearing a recording chunk by chunk
gets the same sentences as from the whole: it passes each chunk's words
with `done` 0, which leaves the words after the last end for the next call,
passes those words again with the next chunk's, and passes `done` 1 with
the last. `tests/sentcheck` holds it to that at every split of test.wav's
words. `pktito-c FILE` writes its transcript so, a sentence a line as the
chunks come (core/cli.c), with `lang` NULL for v3 until `pk_language_guess`
names the words heard so far.

## Who said what

`--speakers` gives each word to the voice that said it, the speakers
numbered from 1 in the order they first say a word. A change of speaker
ends a sentence, and the transcript is a sentence a line, each turn after
a blank line and named on its first:

```
Speaker 1: Good night, husband.

Speaker 2: A heart trouble caused by falling in love with a grass widow.
Heaven!
A good place to be raised to.
```

With `--srt` or `--vtt`, a change of speaker ends a cue too, and each
turn's first cue starts with its name, which counts toward the line's 42
characters; WebVTT names every cue's voice as well, `<v Speaker 1>`.

A voice heard for under a minute takes no number where the numbers are
needed for others (docs/SHORT_SPEAKERS.md), and the turns of such voices
are named `Other: `, in the text and the cues, and `<v Other>` in WebVTT:
one name for what may be several voices, an advertisement's and a clip's.

With `--json`, the document names the `diarizer` and lists the
`speakers`, and each sentence and each caption carries its speaker's id
(below, "JSON"): a turn is a run of sentences with one speaker.
`pktito-c speakers` prints the diarizer's answer alone, with no
transcript: each speaker's stretches of speech, a line each, the start and
end in seconds and the speaker; with `--json`, a `piquito-speakers/1`
document, the stretches under `speech` (below, "JSON"). `pktito-c probs` with the diarizer's `-m`
prints the probabilities themselves, a line each 10 ms.

The diarizer is NVIDIA's Nemotron 3 Diarization (99.2M parameters, up to
eight speakers, OpenMDW-1.1), a Streaming Sortformer: 31 Transformer layers
that hear a recording in chunks of 27.2 s, each with the 3.2 s after it,
and a cache of what each voice sounded like, carried from one chunk to the
next, so that a recording of any length takes the same memory. It gives
each speaker a probability of speaking every 10 ms (core/diar.c). A word
goes to the speaker most probable over its 80 ms frames and the frame
before them, NeMo's rule (core/speakers.c; docs/DIARIZATION.md, "From
frames to words"), so where two people talk at once each word still has
one speaker. How many speakers there are is not an option: the model finds
up to eight.

Its file is made from NVIDIA's checkpoint as a recognizer's is. With it in
`models/`, `--speakers` finds it as the recognizer is found, and a
recording is diarized only where `--speakers` asks; `--diarizer FILE`
names another, and asks for `--speakers` by itself (`-m` is always the
recognizer's):

```sh
.venv/bin/hf download nvidia/Nemotron-3-Diarization Nemotron-3-Diarization.nemo README.md \
    --local-dir models/src/Nemotron-3-Diarization
.venv/bin/python tools/pktito-tools convert \
    models/src/Nemotron-3-Diarization/Nemotron-3-Diarization.nemo models/nemotron-3-diarization.pkf  # 100 MB
./pktito-c --diarizer models/nemotron-3-diarization.pkf talk.wav
```

Its numerics are Parakeet's: every matrix int8 with a scale a row, the
activations entering them in blocks of 32, the rest float. On AMI's 16
evaluation meetings, 9 hours, the C changes 0.086% of float32's labels (a
speaker's speech or silence each 10 ms) and makes a DER of 9.23% against
NTT's forced alignment, where float32 makes 9.19% and the model card gives
9.25%. It gives 0.35% of the words another speaker than float32 does, and
837 of the 74,737 to a speaker who did not say them, where float32 gives
855 (docs/DIARIZATION.md, "Why int8"). Every backend writes ref's bits:
avx2, avx2-vnni and avx512-vnni on a 9950X, neon, neon-dp and neon-dp-a76
on a Pi 5.

`pktito-c bench` with the diarizer's `-m` times it alone. On
tests/data/conv2.wav, a minute of two speakers, it took 1.57 s on a Pi 5's
four cores (38x real time; neon-dp-a76, gcc 14.2). On a 9950X's 16
threads it took 0.093 to 0.099 s (about 620x; avx512-vnni, WSL2, gcc
15.2). Both were measured on 2026-11-09. On the 9950X, `--speakers` added
0.12 s to that minute's 0.33 s transcription, and 149 MB to the peak
memory, the file's 100 MB included.

Over an hour of two speakers (LibriSpeech readers, as in conv2.wav), a Pi
5 took 6.4 minutes to transcribe the hour with v2 and label it: 387 s,
9.3x real time, of which the diarizer was 109 s. It peaked at 971 MB,
107 MB more than v2 alone, most of it the diarizer's file. Four
episodes of a podcast, 9 to 40 minutes each, ran at 10.3 to 10.4x, and
their transcripts with speakers were the 9950X's bytes. The diarizer's own
memory does not grow with the recording, but `pktito-c` reads the whole
file first and holds it as floats: 230 MB an hour. On a Pi 3B+ that is
more than fits beside v2's file. It diarizes the hour alone in 18 minutes
at 365 MB, but transcribing it reads v2's file from the card again and
again: with `--speakers` the hour took 89 minutes, its transcript the Pi
5's bytes (docs/DIARIZATION.md, "Memory").

`--stream` doesn't take `--speakers` yet. `pktito-c models --all` lists
the diarizer's file, a preview, which runs where `-m` names it, and the line
that fetches it.

## JSON

`--json` writes a file's transcript as one document, `piquito/1`
(docs/API-1.0.md has why it is shaped so; it follows `pktito/1`, the
name's change starting the count again; pktito-cli's `-f json` and the
desktop and Android apps write `pktito/1`, the document before it, until
they move). Here is tests/data/conv2.wav's, with v2 and the diarizer, cut
short:

```json
{
  "format": "piquito/1",
  "engine": {"version": "0.9.9"},
  "models": {"recognizer": {"name": "parakeet-tdt-0.6b-v2", "id": "c5c98afb…", "family": "parakeet-tdt"}, "diarizer": {"name": "Nemotron-3-Diarization", "id": "7c8bf…", "family": "sortformer"}},
  "file": "conv2.wav",
  "duration": 60,
  "asked": {"language": null, "style": null, "context": null, "max_chunk": 30.72, "retry": true, "context_cut": true, "fast": false},
  "language": "en",
  "times": {"step": 0.08, "from": "recognizer"},
  "speakers": [
    {"id": 1, "name": "Speaker 1"},
    {"id": 2, "name": "Speaker 2"}
  ],
  "segments": [
    …
    {"start": 21.793, "end": 24.513, "speaker": 1, "text": "Stuff it into you, his belly counselled him.", "words": [
      {"word": "Stuff", "start": 21.793, "end": 22.193},
      {"word": "it", "start": 22.193, "end": 22.353},
      …
    ]},
    …
  ],
  "captions": [
    …
    {"start": 21.793, "end": 25.013, "speaker": 1, "lines": ["Speaker 1: Stuff it into you,", "his belly counselled him."]},
    …
  ],
  "marks": [],
  "chunks": [
    {"start": 0.273, "end": 24.832, "gap": 0, "first_word": 0, "words": 54, "tokens": [{"id": 391, "piece": "▁He", "start": 0.513, "end": 0.673}, …]},
    …
  ]
}
```

A document says what made it: `engine` is pktito's version, and `models`
each model that ran, by its name and by `id`, the SHA-256 of its file,
which tells two files of one name apart, with its `family`. `asked` is
every option that shaped the transcript as it was in force, null where the
model was left to itself: the language and style a model was told
(`--language`, `--clean`), the words to expect (no model here takes any
yet), the longest chunk in seconds, whether a doubted stretch was heard
again and whether a cut kept its context, and the fast mode. `times` says
what every time of a word is a multiple of, in seconds, and whose the times
are: the recognizer's own.

Times are seconds, to the millisecond. `segments` are the sentences
(above, "Sentences"), each with its words; with `--speakers` each is one
speaker's, and `speaker` is an id in `speakers`, numbered from 1 in the
order they first say a word. Where a diarizer ran, `models` names it and
`speakers` is there, `[]` when no one said a word. The words of held voices
that took no number (above, "Who said what") have `"speaker": 0`, and
`speakers` then ends with `{"id": 0, "name": "Other", "other": true}`: a
reader tells Other by the id or by `other`, not by its name, and counts
the people as the entries without it. A sentence's `text` is
the model's own, with NeMo's spacing round punctuation, and is not always
its `words` joined by spaces. A word starts where the model wrote it and
ends at its last token's end, but never past the end of the chunk it was
heard in, nor past the next word's start: a token's length is the model's
guess, and a chunk's last word often ran past the chunk with it. The tokens
under `chunks` keep their own times. `captions` are `--srt`'s cues, line
for line, each with its speaker. `language` is the one asked for, v2's
"en", or what `pk_language_guess` says of all of v3's words (above, "Captions"), null when they
say too little; v3's sentences are split as its words come, by the
language the first of them name, which in a recording that changes
language early is not always the one the document names.
`marks` are the passages where the model likely failed, found without a
reference (`pk_marks`, core/marks.c), `[]` where there are none: each its
`start` and `end`, its `kinds` - `"gap"`, 5 s or more of speech with no
word; `"sparse"`, 30 s with words at under 0.3 of the language's rate;
`"loop"`, a phrase over and over, 16 words or more - and `unheard`, the
seconds of speech in it that no word was written for. Measured on
PickBench's long recordings (core/marks.c): none fell on 3.16 hours of
good transcripts from four models, and they found Parakeet's nonsense for
a spliced-in minute of Chinese, Arabic or Greek in 12 of 14 cases, the 2B
writing "yeah" 160 times over a minute of a meeting, and the English
Cohere drops where a recording changes language inside a chunk.
`chunks` are the stretches `pk_asr_transcribe` heard (above, "Transcribing
a recording"): where each starts and ends, the silence to the next, its
words as the index of its first in the file and how many, `retried` where
some of it was heard again, and its tokens, each the model's id, its piece
and its frames as times (`"bytes"`, in hex, for `"piece"` where a Cohere
model wrote a character as its bytes, each a token and no text alone).

The sentences, cues and chunks are what `pktito/1` had, byte for byte:
pktito-cli's `-f json` of the same recording has the same `segments` and
`captions`. With `-v`, `run` adds what the `-v` line on stderr says: the
seconds the transcription took with its VAD (and the diarizer's), the
speed, the backend, the compiler and the threads. Without it the document
is the same on every machine and every run of one release, so that check-c
compares test.wav's byte for byte, but for the `engine` line. Several files give
`{"files": [...]}`, a document each, and with `-v` the whole run's `run`
after the list. `--stream --json` is not this document but lines: first
`{"format": "piquito-stream/1", "engine", "models", "asked"}`, then one a
pause, as it comes: `{"start", "end", "text"}`.

A file's name is written as UTF-8, with U+FFFD for the bytes of one that
is not. A recording with no samples is refused, with a line on stderr and
an exit status of 1, in every format, as pktito-cli and the apps refuse
one; the files beside it are still transcribed.

## How it works

Parakeet TDT is, for a recording of n samples at 16 kHz:

| stage               |                                                                                                                                                                                                   | shape               |
| ------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- |
| features            | preemphasis; 512-point STFT, 400-sample Hann window, hop 160; power through 128 mel bands; log; each band normalized over the recording                                                           | n/160 x 128         |
| subsampling         | 3x3 stride-2 convolutions over time and frequency: one to 256 channels, then twice depthwise and pointwise, ReLUs; flattened and projected                                                        | n/1280 x 1024       |
| 24 conformer layers | half a feed-forward (1024 -> 4096 -> 1024, SiLU); Transformer-XL attention, 8 heads, relative positions; a convolution module (GLU, depthwise 9, BatchNorm, SiLU); half a feed-forward; LayerNorm | n/1280 x 1024       |
| prediction network  | the last token's embedding through two 640-unit LSTMs                                                                                                                                             | 640                 |
| joint               | relu(encoder half + prediction half) through one matrix                                                                                                                                           | 1024 + 1 + 5 logits |
| TDT search          | the best token and the best of five durations (0-4 frames); emit the token unless it is blank, move on by the duration                                                                            | tokens              |

Four things here are not what NeMo computes, and none moves a transcript
off NeMo's by more than the numerics above: the matrices are int8
(converter); BatchNorm is folded into the depthwise convolution before it,
the feed-forward's 0.5 into its second matrix and the LSTM's two biases into
one (converter, `canon.py`, each exact or closer to exact); the position
products are taken over the window of positions each block of queries uses
rather than over all of them (core/encoder.c), and the prediction network
runs once a token rather than once a step, since its input only changes with
a token (core/decoder.c). The transcendental functions are pktito's own
(core/vmath.h), not libm's, whose last bits differ between platforms.

## The library

```c
#include "pktito.h"

pk_model *m = pk_model_load("models/parakeet-tdt-0.6b-v2.pkf", err, sizeof err);
pk_asr *a = pk_asr_new(m, 0);                     /* 0: a thread a core */
pk_asr_set_fast_mode(a, 1);                       /* optional: faster, "Why int8" */

/* a recording, which the library reads a stretch at a time */
pk_audio x = pk_audio_floats(samples, n_samples); /* 16 kHz mono float in memory */
/* or one's own: { n_samples, read, arg }, read(arg, at, out, count) filling
   out with samples at..at+count of a file, 0 or -1 */

/* the high level: a recording of any length, VAD, chunks and retries done */
int show(void *arg, const pk_chunk_out *c) {      /* each chunk as it is done */
    puts(c->heard.text);                          /* and c->heard.words, c->heard.toks */
    return stop_wanted;                           /* nonzero stops the run here */
}
pk_asr_transcribe(a, &x, NULL, show, arg);       /* NULL: the defaults, 30.72 s chunks */
/* (c->at.start + c->heard.words[i].start) / 16000.: when word i was said, in seconds */

/* the low level: NeMo's transcript of exactly these samples */
pk_heard h;                                       /* the transcriber's, until its next call */
long n = pk_asr_run(a, samples, n_samples, NULL, &h);   /* 16 kHz mono float; NULL: nothing asked */
/* h.text is NeMo's transcript; h.words[i] is bytes [text, text + len) of it, said from
   sample start to end; h.toks[i].start / 1280 is NeMo's frame for token i */

/* the high level in steps, for a caller who hears the chunks itself */
pk_steps *s = pk_steps_new(a, &x, NULL);         /* the VAD and the chunks */
pk_job j;
pk_chunk_out c;
while (pk_steps_job(s, &j) == 1) {                /* any transcriber, any thread, any order */
    n = pk_asr_run(b, samples + j.at.start, (size_t)(j.at.end - j.at.start), NULL, &h);
    if (pk_steps_put(s, &j, &h) < 0)            /* -1: memory ran out, and the run is over */
        break;
    while (pk_steps_take(s, &c) == 1)             /* the chunks in order, as show has them */
        ;
}
pk_steps_free(s);

long nsp = pk_asr_speech(a, &x, NULL, seg, cap); /* the speech; NULL: Silero's defaults */
pk_vad *v = pk_vad_new(m);                        /* Silero VAD, as vadito has it */
pk_vad_probs(v, frames, n_frames, probs);
size_t ns = pk_segments(probs, n_frames, 16000, n_samples, &sp, seg, cap);
long nc = pk_chunks(&x, seg, ns, 30 * 16000, chunk);  /* -1: a read failed, or memory ran out */
if (nc >= 0)
    pk_asr_run_chunks(a, &x, chunk, (size_t)nc, NULL, show, arg);
/* show has each chunk as above, its decoder run beside the next one's encoder */

pk_tword w[] = { { "Hello", 1000, 1300, 1300 }, { "world.", 1400, 1800, 1700 } };   /* ms: start, end, its letters' end */
long nq = pk_captions(w, 2, NULL, "en", 0, cue);   /* NULL: no speakers; "en": English's rules too; 0: the end unknown */
/* cue[0]: words 0-1, one line, 1000-2000 ms */

/* the chunks' words in one array: pk_twords(&c->heard, c->at.start, 16000, buf, cap, w + nw) for each */
long nsen = pk_sentences(w, nw, NULL, "en", 1, sen);   /* NULL: no speakers; "en": the language, or NULL; 1: the last */
/* sen[0]: w[sen[0].first] up to w[sen[0].first + sen[0].n] */

/* who speaks when: a diarizer's model, beside the recognizer's */
pk_model *dm = pk_model_load("models/nemotron-3-diarization.pkf", err, sizeof err);
pk_diar *d = pk_diar_new(dm, 0);
int keep(void *arg, int64_t row, size_t n, const float *p) {   /* rows [row, row + n), in order */
    /* p[i * 8 + s]: speaker s's probability in row row + i, a row each 10 ms */
    return 0;
}
pk_diar_run(d, samples, n_samples, keep, arg);    /* or pk_diar_feed piece by piece, then pk_diar_finish */
pk_speakers(dm, p, rows, spans, nw, spk);         /* spans: words' samples */
/* spk to pk_captions and pk_sentences: a change of speaker ends a cue and a sentence */
size_t nst = pk_speaker_segments(dm, p, rows, st);   /* each speaker's stretches of speech */
```

A model is read-only once loaded and may be shared by transcribers on any
number of threads; a transcriber, or a diarizer, belongs to one thread at
a time and runs its own pool. Every path it takes is UTF-8, on Windows too, whatever the
process's code page. `make libpktito.a` builds the library alone;
core/pktito.h is all of its interface, core/wav.h and core/resample.h the
WAV and AIFF library's, and `pk_version()` the version it was built as, for
a program that loads it as a shared library.
examples/transcribe.c is a whole program against it in a page, and `make
check-c` holds its transcript to the CLI's. examples/ has the same program
in Python, Go, Rust and Node, Go and Rust linking the archive and Python
and Node the shared library `make shared` builds, libpktito.so (.dylib on
macOS, .dll on Windows): examples of the wiring, not packages
(examples/README.md).

## The model file

A `.pkf` (core/pkf.h) is the recognizer, its vocabulary and Silero VAD in
one file, or the diarizer alone, mapped read-only and used in place, with a
metadata table that says what it was made from: the HuggingFace repo, file,
commit and sha256 of the checkpoint, its licence and what that licence asks
to travel with the weights (CC-BY-4.0's attribution; OpenMDW-1.1's copy of
the agreement and the model's notices), the VAD's source and licence, the
converter's version and the recipe. `pktito info` prints it. The loader
holds every extent, shape, type and value of the file to what the
architecture and docs/MEMORY_SAFETY.md say before it forms a pointer, and
tests/pkfcheck's 29,200 cases run malformed files at it, 22,808 more for
the diarizer's.

`tools/pktito-tools convert` writes one; `info` lists one; `ref` runs the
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
make check-ffi ANE=1 MODEL=... ENCODER=...   # and on an NPU, against ./pktito-c --encoder
make remote HOST=user@board  # rsync, build, check-c and bench there
scripts/fmt.sh --check       # every language but C in its formatter's form, before each commit
```

`check-c` is the math library's bounds, every kernel of every backend the
CPU can run against `ref` bit for bit (tests/kcheck: 1,525 cases each), the
model file's validator on its malformed corpus and the whole engine on the
tiny models, a recognizer's and a diarizer's, the WAV and AIFF reader on
its own, a WAV and a model under a name past ASCII (on Windows, the
regression test for UTF-8 paths), test.wav through `./pktito-c` and through
examples/transcribe: vadito's VAD bits, and both models' transcripts byte
for byte; and conv2.wav, a minute of two speakers, through `--speakers`:
the diarizer's stretches of speech and v2's words with their speakers, byte
for byte. `check` adds the detokenizer against sentencepiece, the state
machines against Silero's Python, the resampler against torchaudio and the
corpora's WER. tests/README.md has each check. A build copied to Windows
without MSYS2, which has no make or sh, runs check-c's commands with
`powershell -File tests\check-c.ps1`, given `-V2`, `-V3` and `-Diar` for
models kept outside models\.

## The tree

```
core/        the model (encoder.c, decoder.c, mel.c), the file (model.c, pkf.h),
             the text (tokens.c), the transcriber (asr.c), the VAD (vad.c,
             segment.c), the diarizer (diar.c, speakers.c), the WAV and AIFF
             library (wav.c, resample.c), the captions and sentences
             (captions.c, sentences.c), the math (vmath.h), the pool and the
             passes over it (pool.c, passes.c), the environment's variables
             (env.c), the CLI (cli.c)
backend/     the seam (kernels.h, and kernels.c, which picks the backend that
             runs) and ref/, neon/ (and neon-dp/, neon-dp-a76/, neon-i8mm/,
             neon-sve/, neon-sme/), avx2/ (and avx2-vnni/, avx512-vnni/,
             amx-int8/); a
             CLIMB.md beside each tuned backend
npu/         the encoder on an NPU, in a build that asks for one: Core ML's
             (ane.m, make ANE=1) and QNN's (qnn.c, make QNN=1)
gpu/         opportunistic Vulkan GPU backend (vk_device.c, vk_parakeet.c,
             vk_diar.c, shaders/*.comp -> shaders_spv.h, zero-SDK vk_min.h)
             behind the API-agnostic gpu.h facade; gpu/CLIMB.md records the
             benchmarks and optimization steps
tools/       the converter, the float64 reference, the corpora, the
             quantization experiment; ane/, the Core ML encoder's maker and
             checks; ane/ and qnn/, the NPUs' CLIMB.md records; catalog.py,
             models.json as core/catalog.c
tests/       the C checks, the Python ones, and test.wav with its golden files
models.json  the model files models.pktito.net serves: each model's task,
             status, licence and source, and the hardware each edition runs
             on (`./pktito-c models`)
examples/    the library from the outside: from C, Python, Go, Rust and Node
docs/        MEMORY_SAFETY.md: the rules the two parsers keep; caption-spec.md:
             the method core/captions.c follows; DIARIZATION.md: the study the
             diarizer was built from
```

## License

MIT for the code. The weights a recognizer's `.pkf` holds are NVIDIA's,
under CC-BY-4.0; whoever shares one owes NVIDIA that licence's attribution,
which every such file carries in its metadata. The diarizer's are NVIDIA's,
under OpenMDW-1.1; whoever shares its file shares a copy of the agreement
and the model's notices with it, which the file carries too. Silero VAD's weights, and the parts of the code
that port its model and state machines, are MIT, Copyright (c) 2020-present
Silero Team. LICENSE has all four.
