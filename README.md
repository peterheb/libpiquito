# libpiquito

The speech recognition library behind Piquito: Cohere Transcribe 2 and
NVIDIA's Parakeet in C11, with nothing beyond the C library, libm and
pthreads. It is for putting speech-to-text on a small device, such as a
Raspberry Pi, an old laptop or a board with no network, and for reading how
a speech recognizer runs from end to end. It turns a recording into
punctuated text with a time for every word, cuts long recordings at their
pauses, writes subtitles, and can say who said what, all on the device.

`piquito-c` is its command-line program, and the Piquito apps for desktop
and phone are built on the same library.

## Try it

```sh
make                        # piquito-c, with every CPU backend of this machine's family
./piquito-c models           # the commands that fetch the models this machine runs
curl -fL --create-dirs -o models/cohere-transcribe-2.0-nano.pkf \
    https://models.piquito.net/b8c39da4045a/cohere-transcribe-2.0-nano.pkf
./piquito-c talk.wav         # the transcript, a sentence a line
```

`./piquito-c models` prints a `curl` line for each model, in the edition for
this machine's CPU or NPU; piquito-c finds a model in models/, and `-m` picks
one where models/ holds several. Parakeet v2 and v3 can also be converted
from NVIDIA's checkpoints and Silero's VAD, by a converter in Python whose
only dependency is numpy:

```sh
uv venv .venv && uv pip install --python .venv/bin/python numpy huggingface_hub
.venv/bin/hf download nvidia/parakeet-tdt-0.6b-v2 parakeet-tdt-0.6b-v2.nemo README.md \
    --local-dir models/src/parakeet-tdt-0.6b-v2          # and -v3 for the multilingual one
git clone --depth 1 --branch v6.2.3 https://github.com/snakers4/silero-vad models/src/silero-vad
make models                 # models/parakeet-tdt-0.6b-v2.pkf, the file models.piquito.net serves
```

Then:

```sh
./piquito-c --json talk.wav               # the transcript as JSON, every word with its time
./piquito-c --srt talk.wav > talk.srt     # subtitles (--vtt for WebVTT)
./piquito-c --speakers talk.wav           # who said what, with nemotron-3-diarization.pkf in models/
./piquito-c --language de talk.wav        # tell a Cohere model the language
ffmpeg -i talk.mp4 -f wav - | ./piquito-c -                          # any format ffmpeg reads
arecord -f S16_LE -r 16000 -c 1 -t wav | ./piquito-c --stream -      # live, a line at each pause
./piquito-c bench talk.wav                # this machine's speed
./piquito-c --help                        # everything else
```

piquito-c reads WAV and AIFF at any sample rate and channel count. On
Linux, Windows and Apple Silicon Macs (M5/M6 and later) it uses the GPU
when the GPU is faster for the model: through CUDA on an NVIDIA GPU from
the RTX 30 series (Ampere) on, through Metal 4 on Apple Silicon GPUs with
Neural Accelerators (M5/M6+, macOS 26+), and through Vulkan on any other.
`--cpu` keeps it on the CPU.

On Windows, build in an [MSYS2](https://www.msys2.org) UCRT64 shell
(`pacman -S make diffutils mingw-w64-ucrt-x86_64-gcc`), or CLANGARM64 on
Windows on Arm (`pacman -S make diffutils mingw-w64-clang-aarch64-clang`);
piquito-c.exe then runs from cmd or PowerShell. Neither shell expands
`*.wav` for a program, so in PowerShell give the names with
`.\piquito-c (Get-ChildItem *.wav).FullName`.

## The models

| model                       | languages                                                    | size           |
| --------------------------- | ------------------------------------------------------------ | -------------- |
| Cohere Transcribe 2 nano    | 14, Chinese, Japanese, Korean and Arabic among them          | 479 MB         |
| Cohere Transcribe 2 (2B)    | the same 14, larger and more accurate than nano              | 2,186 MB       |
| Parakeet Ultra              | 24 European languages                                        | 648 MB         |
| GigaAM Multilingual v2      | 20, Russian, Kazakh, Uzbek and Georgian among them           | 792 MB         |
| Haas-ja-v1.5                | Japanese alone, the most accurate in it                      | 626 MB         |
| Parakeet TDT 0.6B v2 and v3 | English (v2), or 24 European languages (v3); still supported | 624 and 648 MB |
| Nemotron 3 Diarization      | who speaks when, up to 8 speakers                            | 100 MB         |

Start with nano, or with Parakeet Ultra for a European language nano does
not cover, GigaAM for Russian and the languages of Central Asia and the
Caucasus, and Haas where all of it is Japanese; the 2B is more accurate than
nano and two to four times slower. The models run in int8, and the CPU gives the same transcript, to
the byte, on every machine and backend; a GPU, Apple's Neural Engine or a
Snapdragon's NPU gives one within about a word in a thousand of it.

## How fast

The twelve chapters of LibriVox's _Alice's Adventures in Wonderland_, 2
hours 59 minutes, in seconds and times real time, at 1.0.0-rc.1, the RTX
5090 through CUDA (2026-12-13) and the M5 Ultra through Metal 4 NAX
(2026-12-21):

|                             | nano         | 2B           | Ultra        |
| --------------------------- | ------------ | ------------ | ------------ |
| Apple M4 Pro, Neural Engine | 16.1 (667x)  | 55.5 (193x)  | 23.3 (460x)  |
| Apple M5 Ultra, Metal 4 NAX | 7.3 (1,478x) | 15.0 (714x)  | 5.7 (1,886x) |
| Ryzen 9 9950X, RTX 5090     | 6.2 (1,739x) | 11.6 (925x)  | 5.5 (1,937x) |
| Core i7-1185G7 laptop, CPU  | 132 (81x)    | 575 (19x)    | 211 (51x)    |
| Raspberry Pi 5, CPU         | 479 (22x)    | 1,985 (5.4x) | 683 (16x)    |
| Raspberry Pi 3B+, 1 GB, CPU | 5,695 (1.9x) |              | 9,060 (1.2x) |

AGENT_NOTES.md, "How fast", has the full table, fourteen machines and their
GPUs and NPUs.

## The library

```c
#include "piquito.h"

pk_model *m = pk_model_load("models/cohere-transcribe-2.0-nano.pkf", err, sizeof err);
pk_asr *a = pk_asr_new(m, 0);                     /* 0: a thread for each core */
pk_audio x = pk_audio_floats(samples, n);         /* 16 kHz mono float */
pk_asr_transcribe(a, &x, NULL, show, arg);        /* show(arg, chunk) gets each chunk's words */
```

`make libpiquito.a` builds the library and `make shared` a shared one.
core/piquito.h is its whole interface, and docs/API-1.0.md explains it.
examples/ has a complete program in C, and the same program in Python, Go,
Rust and Node.

## More

- [AGENT_NOTES.md](AGENT_NOTES.md): the measurements and design history
  behind the code, written for agents and contributors.
- [docs/](docs/): the Cohere port, the diarizer, the model file's safety
  rules and the subtitle method.
- [models.json](models.json): every model file, its source and licence,
  and the hardware each edition runs on.

## Contributing

Much of Piquito's code is written with AI coding tools, but the product is
designed and curated by people. We welcome careful contributions in the
spirit of the product: please read the
[contributor guidelines](CONTRIBUTING.md) first.

For questions, ideas and news, join Piquito's
[Discord server](https://discord.gg/FuusfrrDSW).

## License

The code is MIT (LICENSE). Each model file carries its own licence and its
notices in its metadata (`piquito-c info`): Cohere Transcribe 2 is Cohere's,
under Apache-2.0; Parakeet Ultra (Moondream's) and Parakeet v2 and v3
(NVIDIA's) are under CC-BY-4.0; GigaAM Multilingual v2 is ai-sage's, under
MIT; Haas-ja-v1.5 is Third Intelligence's, under Apache-2.0; Nemotron 3 Diarization is NVIDIA's, under
OpenMDW-1.1; ReDimNet2 B4, which tells voices apart across recordings, is
Palabra.ai's, under MIT; and Silero VAD, inside each recognizer's file, is
MIT.
