# GigaAM Multilingual v2 on Piquito's engine

An evaluation and working CPU + GPU (CUDA and Vulkan) implementation, on the
branch `gigaam`:
`ai-sage/GigaAM-Multilingual-v2` (MIT license, revision `rnnt` / commit
`c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36`, 776.5M parameters, 21 languages)
converted to a `.pkf` and run through `piquito-c` (`pk_asr`, multi-chunk
parallel lanes, Silero VAD, retry, context, native 40 ms word timestamps,
`--language`, and `--fast`).

```sh
piquito-tools gigaam GigaAM-Multilingual-v2/ silero_vad.onnx gigaam-multilingual-v2.pkf
piquito-c -m gigaam-multilingual-v2.pkf talk.wav                  # auto language mode
piquito-c -m gigaam-multilingual-v2.pkf --language kk talk.wav    # explicit language tag
piquito-c -m gigaam-multilingual-v2.pkf --fast talk.wav           # block-64 activations
piquito-c -m gigaam-multilingual-v2.pkf --srt talk.wav            # subtitles from 40 ms frames
piquito-c bench -m gigaam-multilingual-v2.pkf talk.wav
```

## Summary and recommendation

**Recommend including GigaAM Multilingual v2 as Piquito's dedicated Russian and
CIS-state recognizer**, alongside Cohere Transcribe 2 Nano (English, Western
European, CJK, Arabic, Vietnamese) and Parakeet Ultra (fast European, Ukrainian,
lower RAM):

- **Coverage**: MIT-licensed coverage of **11 CIS/post-Soviet languages**
  Piquito does not support at all today — Kazakh (`kk`), Kyrgyz (`ky`), Uzbek
  (`uz`), Belarusian (`be`), Azerbaijani (`az`), Georgian (`ka`), Armenian
  (`hy`), Tajik (`tg`), Bashkir (`ba`), Tatar (`tt`), and Turkmen (`tk`) — with
  3.8–9.2% WER across the 8 available in FLEURS.
- **Russian and Romanian**: Cuts Russian WER by 32% relative over Parakeet Ultra
  (`2.89%` vs `4.28%` with `ё`=`е`; `3.82%` vs `4.84%` strict) and 46% over
  Parakeet v3 (`5.40%`), and cuts Romanian WER by 3.0x over Parakeet Ultra
  (`3.33%` vs `9.91%`). Also beats Parakeet Ultra and Cohere nano on Polish and
  Spanish.
- **Clean Piquito fit**: Quantizes to single-plane int8 (`791.9 MB`) with no
  accuracy loss (`4.83%` vs `4.86%` float32 over 1,400 clips in all 21
  languages), zero
  hallucinations on silence/noise, bit-exact determinism across all CPU backends
  and thread counts, native 40 ms word timestamps, and a tiny 3.83 MB RNN-T
  decoder (2.1–7.0% of CPU runtime) that scales cleanly with multi-chunk CPU
  lanes (`126.5x RT` default / `140.1x RT` `--fast` on M4 Pro) and batched GPU
  encoders (CUDA and Vulkan implemented and verified, up to `716.5x RT` on GB10
  CUDA and `184.9x RT` on Arc Pro B50 Vulkan) and Apple's Neural Engine
  (`208.5x RT` on `long300` on the M4 Pro, as near float32 as the CPU's int8)
  without needing Cohere/Qwen-style continuous-batching decoding.
- **Trade-offs and gaps**: No Ukrainian (`uk`, which Parakeet Ultra retains);
  `791.9 MB` file and `~971 MB` peak RSS (rules out 1 GB boards like Pi 3B+);
  ~1.8x slower than Parakeet Ultra on CPU (~2x encoder MACs/s); drops stretches
  of speech after a change of speaker inside one window, the same stretches
  GigaAM's own PyTorch code drops, which Piquito's retry recovers in part and
  no chunking rule measured recovers better. `core/language.c` tells its 11
  CIS languages, and `core/sentences.c` reads their letters and Armenian's
  full stops ("Language and sentences in the CIS languages").

## The model, beside Parakeet and Cohere

| Property         | GigaAM Multilingual v2                             | Parakeet Ultra / v3            | Cohere Transcribe 2 Nano              |
| ---------------- | -------------------------------------------------- | ------------------------------ | ------------------------------------- |
| License          | MIT                                                | CC-BY-4.0 / NVIDIA Open        | Apache-2.0                            |
| Parameters       | 776.5M (765.6M enc, 3.8M e2e dec)                  | 600M (580M enc, 20M dec)       | 456M (enc + 4-layer dec + align)      |
| Int8 `.pkf` size | **791.9 MB**                                       | 647.6 MB                       | 502.0 MB                              |
| Languages        | 21 (RU + 11 CIS + RO + 8 EU/EN)                    | 25 European (incl. RU, UK, RO) | 14 (EN, EU, CJK, AR, VI; no RU/CIS)   |
| Encoder          | 3-stack Zapformer (7/12/6 layers)                  | 24-layer FastConformer         | 24-layer FastConformer                |
| Frame step       | **40 ms** (stacks 0 & 2; 80 ms stack 1)            | 80 ms                          | 80 ms (10 ms align boundary head)     |
| Decoder          | 1-layer 320 LSTM RNN-T (3.83 MB)                   | 2-layer 640 LSTM TDT           | 4-layer 1024 Transformer (73 MB)      |
| Word timestamps  | Native (40 ms RNN-T frames)                        | Native (80 ms TDT frames)      | Aux CTC + boundary aligner            |
| Language input   | Optional (`auto` or 21 tags via FiLM + LateFusion) | None (always auto)             | Optional (`<\|unklang\|>` or 14 tags) |
| Native streaming | **Yes** (160 / 320 / 640 ms causal modes)          | No (VAD chunking)              | No (VAD chunking)                     |

### Architecture details

- **Features**: 64 HTK mel bands, `n_fft = win_length = 320` (20 ms), `hop = 160`
  (10 ms), `center = False`, `log(clamp(mel, 1e-9, 1e9))`, no preemphasis, no
  CMVN, no dither. `core/gigaam.c` computes the 320-point STFT via an exact
  `5 x 64` Cooley-Tukey FFT using `core/vmath.h`'s `pk_sincosf` so no libm
  transcendentals reach transcripts.
- **Frontend (`ZapformerFrontend`)**: Causal 2D convolutions `1 -> 16 -> 64 -> 128`
  with 4x time/frequency subsampling (`40 ms` frames, 15 frequency bins), a
  ConvNeXt block (`3x3` depthwise + `128 -> 384 -> 128` pointwise with
  `SwishL`), and a `1920 -> 1024` output linear projection.
- **Encoder (`ZapformerEncoder`)**: Three U-Net-style hierarchical stacks:
  - Stack 0: `ds = 1` (40 ms), 7 layers, `dim = 1024`, 16 heads (`q_dim = v_dim = 64`), `ff = 4096`, `kernel = 5`.
  - Stack 1: `ds = 2` (80 ms), 12 layers, `dim = 1280`, 20 heads, `ff = 3840`, `kernel = 3`.
  - Stack 2: `ds = 1` (40 ms), 6 layers, `dim = 1024`, 16 heads, `ff = 4096`, `kernel = 5`.
  - Each layer applies `ff1`, gated self-attention with **interleaved-pair RoPE**
    (`theta = 10000`, `qk` projected from the pre-`ff1` layer input, `vg` from
    the post-`ff1` state), a global-mean-gated depthwise convolution module,
    `ff2`, `SwishR` activations, and `RMSNorm(residual + 0.25 * (x - residual))`.
    Stack down/up projections use `OrthogonalLinear` (weight scale
    `in_dim^(-0.5) / 0.3` folded in float64 at conversion time) plus learned
    stack bypass `residual_scales`, followed by a scalar output `RmsNorm`.
- **Language conditioning**: Learned 128-dim embedding table (index `0` = `auto`,
  `1..21` = language tags) injected via `LanguageFiLM` at layers `{3, 7, 11, 15,
19, 23}` and `LanguageLateFusion` MLP (`1024 + 128 -> 2048 -> 1024`, with the
  language columns pre-folded into the bias once per recording).
- **Decoder**: Checkpoint carries two RNN-T heads (`e2e` cased/punctuated, 4026
  SentencePiece pieces + blank; `raw` lowercase/unpunctuated, 2026 pieces).
  `tools/piquito_tools/gigaam.py` packs only `e2e` and omits the 4x duplicated
  `rope_bank` tables (`2.56M` params). Every linear matrix has dimensions
  divisible by 16 (rows) and 32 (cols), and every encoder matrix divides 64 so
  `--fast` block-64 activation quantization works directly.

## Reference, converter, C11 parity, and safety

- **Offline converter** (`tools/piquito_tools/gigaam.py`): numpy-only, converts
  the safetensors checkpoint + `e2e_tokenizer.model` + `silero_vad.onnx` into
  `gigaam-multilingual-v2.pkf` (`791.9 MB`, 890 tensors) in 3.3 s, or
  `--f32 all` (`3105.4 MB`, 649 tensors) in 5.2 s.
- **Float64 reference vs PyTorch float32** (`tools/piquito_tools/gigaam_ref.py`):
  **10/10 exact** token-ID, frame, and text matches across English (even `T=250`
  and odd `T=251` subsampled lengths), Russian (`auto` and `ru`), and Kazakh
  (`auto` and `kk`); `feat_max <= 3.77e-4`, `enc_max <= 1.02e-2`.
- **C11 float32 `.pkf` vs float64 reference** (`tests/gacheck`): **10/10 exact**
  token-ID, frame, and text matches across `ru`, `kk`, `uz`, `ka`, and `en` (both
  `auto` and explicit language).
- **C11 vs GigaAM's own PyTorch code on conversation** (2026-12-19): 28
  windows of 25 s or less from meeting and conversation recordings in six
  languages, each heard whole by both, `e2e` head, no retry. The float32
  `.pkf` gives the PyTorch transcript word for word on all 28, including
  every stretch the model leaves out, so those drops are the model's and not
  the port's. Int8 matches on 15: on audio this hard a small numeric change
  can decide whether a stretch is dropped, and it goes both ways (1,341
  words against 1,336).
- **Cross-backend and thread determinism** (`tests/data/test.wav --json`, int8
  `.pkf`, M4 Pro):
  - Default (`a8b32`): bit-identical (`sha256=b442bae73e6fad57`, 31,083 bytes)
    across `neon-sme -t 12`, `neon-sme -t 1`, `neon-i8mm -t 12`,
    `neon-dp -t 12`, `neon -t 12`, and `ref -t 12`.
  - Fast mode (`--fast`, `a8b64`): bit-identical (`sha256=6c27744d714427b4`,
    31,076 bytes) across `neon-sme -t 12`, `neon-sme -t 1`, `neon-i8mm -t 12`,
    and `ref -t 12`.
- **Memory safety**: `tests/data/tiny-gigaam.pkf` passes all **23,190**
  `pkfcheck` cases (8 valid, 2,261 truncated, 156 corrupt, 267 semantic, 82
  engine including hostile overflow weights, NaN/Inf/extreme samples, odd/even
  lengths, and auto/explicit languages, plus 20,416 bit-flip cases; 23,192
  with ANE=1, whose slim file loads and runs nothing) under both
  `make check-c` and ASan + UBSan (`make check-sanitize`).

## Quantization study: single-plane int8 everywhere

`tools/gigaam_quantcheck.py` over **1,400 recordings in all 21 languages**
(`tests/gacheck`, M4 Pro `neon-sme`, 2026-12-18): 60 FLEURS dev clips each of
`ru ro hy be uz az ka kk ky tg de es fr it nl pl pt`, 60 Common Voice clips
each of `tk tt ba` (FLEURS has none), and `ls200`; 25,441 reference words and
457,588 RNN-T decisions, float32's `(token, frame)` path replayed through each
candidate:

| Configuration         |         Size |       WER | WER vs f32 | Changed (of 1,400) |      `dlogp` | Paired `t` |  Flips (/457,588) |
| --------------------- | -----------: | --------: | ---------: | -----------------: | -----------: | ---------: | ----------------: |
| Float32 (`--f32 all`) |    3105.4 MB |     4.86% |          — |                  — |            — |          — |                 — |
| **All int8**          | **791.9 MB** | **4.83%** |  **0.15%** |             **68** | **-0.00165** |   **-9.4** | **2,116 (0.46%)** |
| All int8 `--fast`     |     791.9 MB |     4.86% |      0.21% |                 84 |     -0.00222 |      -11.4 |     2,366 (0.52%) |
| `f32` `dec,joint`     |     799.5 MB |     4.85% |      0.15% |                 70 |     -0.00185 |      -10.6 |     2,002 (0.44%) |

Of int8's 68 changed transcripts, 36 differ from float32's in punctuation
or capitals only. Of the 32 whose words differ, int8's is nearer the
reference on 12, further on 6 and as near on 14: 9 errors fewer in all
(case, punctuation and numbers normalized per language). No language moves
more than 0.32 points, and `dlogp` lies between -0.0006 and -0.0040 in
every set:

| Set             | Clips | f32 WER | int8 WER | Changed |  `dlogp` |          Flips | `--fast` WER |
| --------------- | ----: | ------: | -------: | ------: | -------: | -------------: | -----------: |
| `fleurs-ru_ru`  |    60 |   3.82% |    3.82% |       2 | -0.00134 |    92 / 20,777 |        3.82% |
| `fleurs-ro_ro`  |    60 |   3.40% |    3.48% |       3 | -0.00305 |   111 / 19,687 |        3.56% |
| `fleurs-hy_am`  |    60 |   3.98% |    3.80% |       6 | -0.00111 |   114 / 21,263 |        3.80% |
| `fleurs-be_by`  |    60 |   4.42% |    4.50% |       2 | -0.00096 |   104 / 26,101 |        4.59% |
| `fleurs-uz_uz`  |    60 |   5.85% |    5.75% |       3 | -0.00104 |    89 / 20,499 |        5.85% |
| `fleurs-az_az`  |    60 |   6.31% |    6.03% |       3 | -0.00096 |    93 / 22,570 |        6.31% |
| `fleurs-ka_ge`  |    60 |   7.03% |    7.03% |       0 | -0.00104 |    93 / 21,411 |        7.03% |
| `fleurs-kk_kz`  |    60 |   7.14% |    7.25% |       2 | -0.00061 |    81 / 24,283 |        7.14% |
| `fleurs-ky_kg`  |    60 |   8.85% |    8.96% |       2 | -0.00133 |    99 / 19,951 |        8.96% |
| `fleurs-tg_tj`  |    60 |   9.56% |    9.25% |       7 | -0.00065 |   134 / 26,062 |        9.41% |
| `cv-tk`         |    60 |  14.29% |   14.06% |       2 | -0.00104 |    32 / 10,515 |       14.06% |
| `cv-tt`         |    60 |   9.87% |   10.19% |       4 | -0.00131 |     33 / 8,062 |       10.51% |
| `cv-ba`         |    60 |   8.10% |    7.86% |       4 | -0.00396 |     47 / 9,720 |        8.10% |
| `fleurs-de_de`  |    60 |   4.21% |    4.13% |       4 | -0.00104 |   112 / 24,643 |        4.28% |
| `fleurs-es_419` |    60 |   2.09% |    2.09% |       1 | -0.00260 |   113 / 21,737 |        2.02% |
| `fleurs-fr_fr`  |    60 |   4.64% |    4.71% |       2 | -0.00205 |   100 / 20,325 |        4.50% |
| `fleurs-it_it`  |    60 |   3.18% |    3.18% |       6 | -0.00191 |   129 / 25,899 |        3.33% |
| `fleurs-nl_nl`  |    60 |   5.87% |    5.79% |       1 | -0.00360 |    92 / 18,239 |        5.87% |
| `fleurs-pl_pl`  |    60 |   3.54% |    3.54% |       3 | -0.00240 |    97 / 19,431 |        3.63% |
| `fleurs-pt_br`  |    60 |   4.45% |    4.38% |       5 | -0.00185 |    98 / 23,470 |        4.45% |
| `ls200`         |   200 |   2.25% |    2.25% |       6 | -0.00138 |   253 / 52,943 |        2.18% |
| **All**         |  1400 |   4.86% |    4.83% |      68 | -0.00165 | 2116 / 457,588 |        4.86% |

The 140-recording study the format was chosen on, with its float32 and
two-plane ablations (2026-12-18):

Measured via `tools/gigaam_quantcheck.py` (`tests/gacheck`, M4 Pro `neon-sme`,
12 threads, 2026-12-18) over **140 recordings** across 7 languages and 5 scripts
(20 clips each of FLEURS `ru`, `kk`, `uz`, `ka`, `hy`, `de`, plus `ls200` `en`;
2,381 reference words, 38,492 encoder frames, 9,673 tokens, 48,164 RNN-T joint
decisions), replaying float32's exact `(token, frame)` path through each
candidate for paired `dlogp` and decision flips:

| Configuration                      |         Size |       WER | WER vs f32 | Changed (of 140) |      `dlogp` | Paired `t` | Flips (/48,164) |   Run time |
| ---------------------------------- | -----------: | --------: | ---------: | ---------------: | -----------: | ---------: | --------------: | ---------: |
| Float32 (`--f32 all`)              |    3105.4 MB |     3.91% |      0.00% |                0 |      0.00000 |        0.0 |               0 |     57.3 s |
| **All int8 (`w8row + a8b32`)**     | **791.9 MB** | **3.82%** |  **0.25%** |            **8** | **-0.00144** |   **-4.2** | **228 (0.47%)** | **16.0 s** |
| All int8 `--fast` (`a8b64`)        |     791.9 MB |     3.86% |      0.21% |                7 |     -0.00166 |       -3.9 |     229 (0.48%) |     14.8 s |
| `f32` `dec,joint`                  |     799.5 MB |     3.78% |      0.21% |                7 |     -0.00165 |       -4.8 |     212 (0.44%) |     18.0 s |
| 2-plane `dec,joint`                |     794.4 MB |     3.78% |      0.21% |                8 |     -0.00166 |       -4.8 |     213 (0.44%) |     16.6 s |
| `f32` `fusion`                     |     804.4 MB |     3.82% |      0.25% |                9 |     -0.00140 |       -4.1 |     225 (0.47%) |     16.2 s |
| `f32` `proj`                       |     820.2 MB |     3.82% |      0.25% |                7 |     -0.00148 |       -3.7 |     208 (0.43%) |     16.2 s |
| `f32` `fe`                         |     798.1 MB |     3.82% |      0.21% |                8 |     -0.00175 |       -4.0 |     227 (0.47%) |     16.3 s |
| `f32` `fe,proj,fusion,dec,joint`   |     846.5 MB |     3.91% |      0.34% |                7 |     -0.00149 |       -3.9 |     194 (0.40%) |     18.9 s |
| 2-plane `fe,proj,fusion,dec,joint` |     810.2 MB |     3.82% |      0.25% |                7 |     -0.00147 |       -5.4 |     194 (0.40%) |     16.9 s |
| 2-plane `atto,conv`                |     925.5 MB |     3.86% |      0.21% |                7 |     -0.00132 |       -3.5 |     188 (0.39%) |     17.8 s |

Per-language breakdown of all-int8 (`a8b32`) and `--fast` (`a8b64`) against float32:

| Set (20 clips each)   |   f32 WER |  int8 WER | Changed |      `dlogp` |            Flips | `--fast` WER | `--fast` changed |
| --------------------- | --------: | --------: | ------: | -----------: | ---------------: | -----------: | ---------------: |
| `fleurs-ru_ru` (`ru`) |     0.86% |     1.14% |       1 |     -0.00056 |       33 / 6,804 |        0.86% |                0 |
| `fleurs-kk_kz` (`kk`) |     7.05% |     6.73% |       3 |     -0.00098 |       44 / 8,632 |        6.73% |                3 |
| `fleurs-uz_uz` (`uz`) |     3.01% |     3.01% |       0 |     -0.00025 |       21 / 7,153 |        3.01% |                1 |
| `fleurs-ka_ge` (`ka`) |     5.33% |     5.33% |       0 |     -0.00367 |       33 / 7,319 |        5.62% |                1 |
| `fleurs-hy_am` (`hy`) |     4.89% |     4.89% |       1 |     -0.00243 |       42 / 6,760 |        4.89% |                0 |
| `fleurs-de_de` (`de`) |     3.89% |     3.41% |       3 |     -0.00136 |       35 / 7,741 |        3.65% |                2 |
| `ls200` (`en`)        |     2.41% |     2.41% |       0 |     -0.00083 |       20 / 3,755 |        2.41% |                0 |
| **All (140 clips)**   | **3.91%** | **3.82%** |   **8** | **-0.00144** | **228 / 48,164** |    **3.86%** |            **7** |

Every matrix stays single-plane int8 (`w8row + a8b32`, `791.9 MB`). None of the
float32 or 2-plane ablations moves WER, changed count, or `dlogp` meaningfully,
and keeping `dec,joint` in float32 slows inference by 12.5% for zero benefit.
Notice that in RNN-T, shifting a token emission by one 40 ms frame produces two
decision flips (a blank and a non-blank) while emitting the exact same word
sequence — hence 228 decision flips yield only 8 changed transcripts in 140.

## Multilingual and CIS accuracy

All C11 numbers below use `piquito-c --cpu` with the default int8 `.pkf` files
and `tools/piquito_tools/wer.py`'s normalizer (2026-12-18).

### Russian, CIS-state languages, and Romanian (FLEURS dev, 60 clips each)

| Language                   | Words | GigaAM `auto` | GigaAM `--language` | GigaAM `--fast` | Parakeet Ultra | Parakeet v3 | `core/language.c` guess (`auto`)   |
| -------------------------- | ----: | ------------: | ------------------: | --------------: | -------------: | ----------: | ---------------------------------- |
| Russian (`ru`, strict `ё`) | 1,074 |     **3.82%** |               4.10% |           4.00% |          4.84% |       5.87% | `ru` 46, `null` 14                 |
| Russian (`ru`, `ё`=`е`)    | 1,074 |     **2.89%** |               3.17% |           3.07% |          4.28% |       5.40% | —                                  |
| Romanian (`ro`)            | 1,322 |         3.48% |           **3.33%** |       **3.33%** |          9.91% |      12.56% | `ro` 57, `null` 3                  |
| Armenian (`hy`)            | 1,080 |     **3.80%** |               3.89% |       **3.80%** |      105.17%\* |           — | `hy` 60                            |
| Belarusian (`be`)          | 1,199 |         4.50% |           **4.42%** |       **4.42%** |              — |           — | `be` 54, `null` 6                  |
| Uzbek (`uz`)               |   974 |         5.75% |           **5.65%** |       **5.65%** |       96.69%\* |           — | `uz` 31, `null` 22, `ro` 6, `da` 1 |
| Azerbaijani (`az`)         | 1,078 |     **6.03%** |               6.22% |           6.12% |              — |           — | `az` 57, `null` 3                  |
| Georgian (`ka`)            |   981 |         7.03% |           **6.93%** |           7.03% |      115.09%\* |           — | `ka` 60                            |
| Kazakh (`kk`)              |   896 |     **7.48%** |               7.92% |           7.92% |       98.40%\* |           — | `kk` 52, `null` 8                  |
| Kyrgyz (`ky`)              |   938 |     **8.96%** |               9.38% |           9.38% |              — |           — | `ky` 33, `null` 24, `bg` 2, `ru` 1 |
| Tajik (`tg`)               | 1,286 |     **9.18%** |               9.64% |           9.33% |              — |           — | `tg` 53, `null` 7                  |

\* Spot-checked on the first 20 clips of each set to confirm Parakeet Ultra has
no coverage of these languages. Bashkir (`ba`), Tatar (`tt`), and Turkmen (`tk`)
are not in `google/fleurs` (the model card reports 2.74%, 4.31%, and 6.85% WER
on its internal benchmarks). Ukrainian (`uk`) is not among GigaAM's 21
languages.

Note on Russian `ё`: GigaAM writes proper Russian `ё` (`определённые`,
`тёмноте`), while FLEURS references inconsistently substitute `е`; normalizing
`ё` -> `е` brings GigaAM `auto` from `3.82%` to **`2.89%`** (vs Parakeet Ultra
`4.28%` and Parakeet v3 `5.40%`). In PyTorch float32, the unformatted `raw` head
scored worse than `e2e` on 9 of 10 sets (`ru` 5.59% vs 4.00%, `az` 10.85% vs
6.40%, `tg` 12.03% vs 9.11%), validating packing only the formatted `e2e` head.

### European FLEURS (60 clips each) and English `ls200` (200 clips)

| Set                    | Words | GigaAM `auto` | GigaAM `--language` | GigaAM `--fast` | Parakeet Ultra | Parakeet v3 | Cohere Nano |
| ---------------------- | ----: | ------------: | ------------------: | --------------: | -------------: | ----------: | ----------: |
| `ls200` (`en`)         | 4,226 |         2.25% |               2.18% |           2.25% |          1.82% |       1.89% |   **1.66%** |
| `fleurs-de_de` (`de`)  | 1,284 |         4.05% |               4.21% |           4.44% |      **3.89%** |       5.06% |       3.97% |
| `fleurs-es_419` (`es`) | 1,386 |         2.09% |           **2.02%** |       **2.02%** |          2.16% |       2.53% |       2.24% |
| `fleurs-fr_fr` (`fr`)  | 1,423 |         4.71% |               4.71% |           4.71% |          4.29% |       5.06% |   **3.87%** |
| `fleurs-it_it` (`it`)  | 1,353 |         3.18% |               3.10% |           3.33% |      **2.66%** |       3.47% |       2.73% |
| `fleurs-pl_pl` (`pl`)  | 1,129 |     **3.54%** |               3.81% |           3.81% |          4.96% |       4.87% |       5.14% |

GigaAM beats Parakeet v3 on all 5 European FLEURS sets, beats both Parakeet
Ultra and Cohere nano on Polish (`3.54%` vs `4.96%` / `5.14%`) and Spanish
(`2.02%` vs `2.16%` / `2.24%`), and stays competitive on German, French, and
Italian while trailing on English (`2.18%` vs `1.82%` / `1.66%`).

### Language conditioning: `auto` vs explicit vs wrong tag

Across the 16 tested languages above, `auto` (no `--language`) matches or beats
explicit `--language` on 10 sets and is within 0.15 points on the remaining 6.
On code-switched names (e.g., `"Ring"` inside Kazakh), `auto` preserves the
Latin brand name whereas `--language kk` transliterates it (`"Ринг"`).

Told the wrong language (first 30 clips of each set, int8 `.pkf`), GigaAM
**never translates** and degrades gracefully:

| Spoken | `auto` | Told correct | Told `ru` | Told `en` | Told `kk` |
| ------ | -----: | -----------: | --------: | --------: | --------: |
| `ru`   |  3.75% |        3.75% |         — |     5.72% |     4.14% |
| `kk`   |  9.58% |       10.00% |    10.62% |    13.12% |         — |
| `uz`   |  5.67% |        5.67% |     5.67% |     5.88% |         — |
| `en`   |  2.39% |        2.39% |     2.39% |         — |         — |

Apps can safely leave `--language` unset by default, passing it only when the
user explicitly selects a language.

### Language and sentences in the CIS languages (2026-12-19)

`pk_language_guess` (`core/language.c`) tells Armenian and Georgian by their
scripts, like Korean and Arabic, and Belarusian, Kazakh, Kyrgyz, Tatar,
Bashkir, Tajik, Azerbaijani, Turkmen and Uzbek by the letters of their
alphabets that the 25 European languages do not write (Uzbek by its `o'`
and `g'`), before the commonest words are counted. A text is a language's
when two of its words, and a twentieth of them, hold a letter that tells it,
and few hold a letter it does not write (for the Cyrillic alphabets, no more
than half of its words are in Latin letters, which those alphabets do not
write but the nine's texts use for names); among those that pass, the language
with the fewest letters wins, since a Kyrgyz text, for example, passes for
Kazakh, Tatar and Bashkir too. The guess column above counts each recording
alone, one sentence of about 10 to 20 words, where the rule needs two words
with such a letter. On longer texts it does better, and so does it on the
references (`tests/langcheck --guess`):

| Texts                                                 | Told by their letters | Wrongly                     |
| ----------------------------------------------------- | --------------------: | --------------------------- |
| GigaAM's transcripts, 540 recordings in the nine      |                   311 | 1 (`ba` as `tt`)            |
| the same as texts of 20 words                         |            336 of 365 | 0                           |
| the same as texts of 50 words                         |            143 of 145 | 0                           |
| the references, 1,062 sentences                       |                   742 | 0                           |
| the references as texts of 20 words                   |            800 of 861 | 0                           |
| the 25's held-out FLEURS texts of 10, 20 and 50 words |                     — | 0: each is called as before |
| GigaAM's transcripts in its other 10 languages        |                     — | 0                           |

Texts that the letters do not tell go on to the commonest words. Those words
call 10 of the 540 recordings one of the 25 languages, 6 of them Uzbek as
Romanian, where they called 91. With each set's 60 recordings run together
into one file (1 s apart, `piquito-c --cpu --json`), all 21 sets are called
their language, where 11 were called another language or none.

`pk_sentences` (`core/sentences.c`) now knows these letters' cases and vowels:
Azerbaijani `Ə ə`, Cyrillic `U+04C0..U+04FF` (`Ә Ө Ӣ Ӯ` and the rest), Armenian
capitals and small letters, and `ә ө ү ұ ӣ ӯ ə` and Armenian's seven vowels as
vowels. Before, a sentence starting with `Ө` or `Ə` read as starting with a
small letter, so the sentence before it did not end. Armenian ends a sentence
with `։`. GigaAM also writes a colon after an Armenian word for it: 49 of its
60 FLEURS Armenian transcripts, each recording alone, end in a colon and 11 in
`։`. Run together, it writes `։`, 28 times, and no colon. `՝` is Armenian's
comma. Georgian has no capitals, so it ends at every period, as Korean does.
Neither rule reads an abbreviation list, and no list was added.

What moved:

- **Armenian, each recording alone:** 60 sentences became 65. The 5 recordings
  that hold two sentences are now split (2 at `։`, 3 at a colon), every one
  correctly.
- **Armenian, run together:** 16 more sentence ends, all at `։`. There are 19
  fewer 30 s breaks, which the run-on sentences had needed.
- **Azerbaijani:** a sentence now ends before `Ə`, once alone and twice run
  together.
- **Bashkir, run together:** a sentence now ends before `Ө`, once.
- **Every other set:** the sentences are the same in the other eight CIS
  sets, alone and run together. GigaAM's other ten languages, English's 200
  among them, were run together only, and their JSON is byte for byte as
  before.
- **Marks:** where a set run together was called one of the 25 and is now
  called its own language (`kk`, `ky`, `uz`), `pk_marks` reads its speech
  rate as the lowest, as for every language `core/marks.c` has no rate for.
  6 stretches marked sparse in the three are now shorter or marked as a gap
  alone.

With the recordings run together, the transcript ran a sentence's last word
into the next sentence's first with no space (`ойлайды.Бұған`), 84 times in
the 20 sets other than English. `pk_sentences` ends no sentence inside a
word, so those sentences ran on. That was Piquito's retry, not GigaAM, and
it is fixed there ("A stretch heard again starts a word").

### Silence, noise, and short clips

Zero hallucinations across all six synthetic edge cases in both PyTorch float32
and C11 `piquito-c`: 5 s silence, 25 s silence, 10 s `-80 dB` hiss (`1e-4`),
10 s `-40 dB` noise (`1e-2`), 5 s 440 Hz sine wave, and a 50 ms noise burst all
emit empty transcripts (`""`).

## Long-form behavior and chunking

### `long40` (40 LibriSpeech recordings, 154 minutes, 23,874 words)

| Run                                       |   WER | Errors / words | Chunks | Retries | Wall time (M4 Pro, 12t) |   RTFx |
| ----------------------------------------- | ----: | -------------: | -----: | ------: | ----------------------: | -----: |
| GigaAM `auto` (`--max-chunk 30`)          | 2.66% |   634 / 23,874 |    364 |       0 |                  74.0 s | 125.0x |
| GigaAM `--language en` (`--max-chunk 30`) | 2.66% |   636 / 23,874 |    364 |       0 |                  73.1 s | 126.5x |
| GigaAM `--no-context`                     | 2.71% |   647 / 23,874 |      — |       0 |                  71.0 s | 130.4x |
| GigaAM `--no-retry`                       | 2.66% |   636 / 23,874 |    364 |       0 |                  72.9 s | 126.9x |
| GigaAM `--no-context --no-retry`          | 2.71% |   647 / 23,874 |      — |       0 |                  70.4 s | 131.4x |
| GigaAM `--fast`                           | 2.67% |   638 / 23,874 |    364 |       0 |                  66.0 s | 140.1x |
| GigaAM `--stream` (`--pause 1000`)        | 2.79% |   665 / 23,874 |      — |       — |                  94.3 s |  98.1x |
| GigaAM `--max-chunk 25`                   | 2.69% |   642 / 23,874 |    447 |       0 |                  75.0 s | 123.3x |
| GigaAM `--max-chunk 20`                   | 2.68% |   641 / 23,874 |    572 |       0 |                  76.5 s | 120.9x |
| GigaAM `--max-chunk 15`                   | 2.72% |   649 / 23,874 |    809 |       0 |                  77.5 s | 119.3x |
| Parakeet Ultra `--cpu`                    | 2.13% |   508 / 23,874 |      — |       — |                  40.2 s | 230.2x |
| Cohere Nano `--cpu --language en`         | 1.90% |   454 / 23,874 |      — |       — |                  29.0 s | 318.7x |

On continuous single-speaker recordings (`long40`), 30 s chunks achieve both the
lowest WER (`2.66%`) and fastest throughput (`126.5x RT`), with zero speech-drop
retries across 2.57 hours; Piquito's chunk-edge context cuts 11 errors (`2.71%`
-> `2.66%`). On `tests/data/conv2.wav` (60 s, two alternating LibriSpeech
readers), GigaAM transcribes every turn cleanly — including a sentence Parakeet
v2 omits.

### Caveat: multi-speaker splices inside ~25 s chunks

Concatenating the first 18 `fleurs-ru_ru` clips (18 different speakers, 0.6 s
pauses, 208.3 s total, with clip RMS ranging from `-40.6 dB` to `-24.2 dB`)
exposed a genuine model behavior reproduced identically in PyTorch float32
(both offline and 640 ms streaming):

| Run on 208.3 s multi-speaker Russian concat (319 words) |               WER | Chunks |
| ------------------------------------------------------- | ----------------: | -----: |
| GigaAM `--max-chunk 30 --no-retry`                      |   21.00% (67/319) |     12 |
| GigaAM `--max-chunk 30` (default retry, `-4 dB` gate)   |    7.52% (24/319) |     12 |
| GigaAM `--max-chunk 30 --no-context`                    |    3.45% (11/319) |      8 |
| **GigaAM `--max-chunk 15`**                             | **0.94% (3/319)** | **22** |
| Parakeet Ultra (default)                                |     1.88% (6/319) |     12 |

Isolated on clips 0 + 1 (`13.68 s + 11.04 s = 25.32 s`): at `25.32 s`, both
PyTorch float32 and C11 drop a 9-word clause right after the speaker switch
whether the gap is digital zero, `-50 dB` noise, or 0 s; trimming 5 s from the
start (`20.32 s` total) recovers every word cleanly. Piquito's retry recovers 43
of the 67 dropped words at 30 s, missing the remaining quiet (`-40 dB`) clips
beside louder (`-25 dB`) clips because of Parakeet's `-4 dB` `RETRY_LEVEL` gate
— the exact failure mode Cohere's level-ungated 4 s retry (`CO_RETRY_SPEECH_S`
in `core/transcribe.c`) was designed to fix.

### Chunking on everyday recordings: the default stays

The splice above is the model's: GigaAM's own PyTorch code drops the same
clause, and on 28 windows of real meetings and conversation it drops the same
stretches as the float32 `.pkf`, word for word (see "Reference, converter,
C11 parity, and safety"). The rules that could recover them were measured as
mean WER over an internal set of everyday recordings in all 21 languages
(2026-12-18 and 19, M4 Pro, int8):

| Rule                                                                      |   Mean WER |
| ------------------------------------------------------------------------- | ---------: |
| **Default: speech packed to 30 s, context at cuts, Parakeet's retry**     | **11.15%** |
| GigaAM's own long-form recipe: split at pauses of 0.7 s past 30 s only    |     11.16% |
| Split at pauses of 0.7 s everywhere, context only at shorter cuts         |     11.41% |
| `--max-chunk 15`                                                          |     11.75% |
| No retry (`--no-retry`)                                                   |     11.69% |
| Retry by Parakeet's rule or Cohere's 4 s rule                             |     11.13% |
| Both retry rules, a wordless stretch re-heard in pieces cut at its pauses |     11.11% |

No chunking or retry rule buys more than 0.04 points over the default, and
each trades gains on some recordings for losses of about the same size on
others: 15 s chunks fix the splice above but cost GigaAM context everywhere
else, and splitting at short pauses cuts recordings of 30 s or less that
GigaAM's own code hears whole. The re-hearing variants' engine change is not
in the tree.

The retry itself earns its place: run back to back on the same set, it costs
2% more time in all (up to 29% on the hardest conversation) and removes 0.54
points of the mean, nearly all on conversation, meetings and accented
speech, where GigaAM drops the most. The default is kept with no
GigaAM-specific rule.

### A stretch heard again starts a word (2026-12-19)

GigaAM writes SentencePiece's space as a piece of its own (`▁`, a
user-defined piece) before every word but the first of whatever it hears.
The retry hears a stretch on its own and sorts its tokens into the chunk's
by frame, and a word started only at a piece with a space. So a stretch's
first word ran into the word before it, and the chunk's own first word into
a stretch's last where the stretch came first: `ойлайды.Бұған`,
`Gracias,Pues`, `нәрсәдәБеләкле`. Parakeet's first piece carries its space,
so it never showed there.

It was the port's doing, not the model's. Five broadcast recordings in an
internal set of everyday recordings show it (`Gracias,Gracias,`, `GraciY
bueno`). On
them GigaAM's own PyTorch code (float32, each clip whole, `auto`),
`tests/gacheck` and `piquito-c --no-retry` give the same text, with none of
it. Over the 21 sets run together with the retry off, the only mark between
two letters is Kyrgyz's `ж.б.`.

The high level now starts a word at the first token of the chunk's own
transcript and of each stretch heard again, whatever its piece, with a
space before it in the text. The exception is a mark that closes the word
before it. `pk_heard_of` takes those starts, which are kept beside the
chunk's tokens through the seam and the sort. The tokens are untouched, and
the low level passes no starts. So `pk_asr_run`, `pk_asr_run_chunks` and
`tests/gacheck` (CPU `dac5a841…`, Neural Engine `0e3699f0…`) give what they
gave before.

| GigaAM, `piquito-c --cpu`                                  | Words glued |              WER |
| ---------------------------------------------------------- | ----------: | ---------------: |
| 20 FLEURS and Common Voice sets run together, 20,986 words |    179 to 0 | 31.70% to 30.42% |
| Spanish broadcast speech in the internal set, 7,000 words  |     35 to 0 |   9.74% to 8.97% |

In the sets run together, 84 of the 179 words split at a sentence's mark,
every sentence end run on, so 785 sentences became 832. The other 95 split
between two letters. English's set gives byte-identical JSON. With the
retry off, the sets are at 39.76% and the broadcast speech at 13.20%.
Parakeet Ultra and v3 (nine FLEURS sets and `ls200`) and Cohere 2 nano and
2B (seven FLEURS sets and `ls200`) give byte-identical JSON.

The retry still repeats one thing the model does: GigaAM writes "Gracias"
for some speech it does not hear. For three whole broadcast clips it writes
only `Gracias,`, in PyTorch as in C, and drops all their speech; none of
them says "gracias". The retry, hearing that speech again, writes it once
more (`Gracias, Gracias,`). In FLEURS Spanish run together it writes
"Gracias" 5 times with the retry and once without, and the texts have none.
A chunk with no words is cut in two at its quietest 300 ms, which in one
clip fell inside a word (`Graci Y bueno`).

### A stretch heard again ends before the chunk's next word (2026-12-19)

With the words apart, a repeat showed where the glue had hidden it:
`Weil man Weil man`, `Señora Pres Señora Presidenta`, `Monsieur le
Président, Monsieur le Président,`. It was the retry's doing again. A
stretch ends where the chunk's next word starts, as the model wrote it, and
GigaAM writes the first word after a pause late. Against Parakeet Ultra's
times for the same words, with the retry off, such a word starts 0.16 s
late at the median and 0.48 s at the 95th percentile over the FLEURS sets
run together (341 words after a pause of 0.5 s or more), and 0.04 s and
0.40 s over conversation, meetings and parliament speech in the internal
set (658 words; 0.50 s at the 99th). Inside speech the median is 0.04 s.
So the stretch holds the start of the word's sound, and heard on its own
writes it again, or its start. In one German conversation Ultra puts "weil
man" at 0.64 s, the chunk writes it at 1.00 s, and the stretch before it, 0
to 1.00 s, writes it at 0.68 s. GigaAM's own PyTorch code gives the same:
the chunk (0 to 1.904 s) is `Weil man eigentlich` and the stretch alone
`Weil man`, and so for a Spanish and a French parliament speech (`Señora
Presidenta, la Presidencia…` and `Señora Pres`; `Monsieur le Président,
Madame…` and `Monsieur le Président,`). Each window's text is the model's;
the copy comes from splicing one into the other.

A GigaAM stretch's last words, up to four, now go where they are the
chunk's words from the stretch's end, the last whole or its first three
letters or more (`Pres` of `Presidenta`, `Мно` of `Много`), and the first of
them starts within 0.5 s of the chunk's copy, the lag's 95th percentile
on FLEURS and its 99th on the internal set. Further off, the words were said twice: "Lange her. - Lange her?"
(two speakers, 0.68 s apart), "il faut les. Il faut les" (0.96 s). A
stretch's decode that ends in a lone space is read to its last word, and a
stretch left with none of its own words is charged to the retry's budget,
as one that gave none.

Over the part of the internal set where GigaAM's retry changes the text
(6,519 recordings, 179,776 words), with `piquito-c --cpu`:

|                                                      | Retry off |              Retry on |            Now |
| ---------------------------------------------------- | --------: | --------------------: | -------------: |
| Errors                                               |    30,996 |                28,496 |         28,465 |
| WER                                                  |    17.24% |                15.85% |         15.83% |
| Stretches ending in a copy of the chunk's next words |         - |                    56 |             12 |
| 20 FLEURS and Common Voice sets run together, WER    |    39.76% | 30.42% (6,383 errors) | 30.41% (6,382) |

The text of 58 recordings changed: 25 have fewer errors, 27 the same (most
of them a "yeah" the scoring leaves out), 6 more. Two of those 6 lose a word
said twice inside 0.5 s ("c'est ça, c'est ça", "dan dan"); in the other 4
the copy was not said, but lined up against a word the reference has. In
the sets run together 4 copies go (`месца. месца`, `რომ რომ`), and English's
set is byte-identical. `pk_asr_run`, `pk_asr_run_chunks` and `tests/gacheck`
are untouched (CPU `dac5a841…`, Neural Engine `0e3699f0…`).

Of the 12 copies left, 9 start further than 0.5 s before the chunk's: 3 of
them said twice, 6 not (three at 0.52 to 0.56 s, three at 0.92 to 2.88 s).
The other 3 are a copy that ends in a piece of another word (`Señora
Presidenta, se | Señora Presidenta, la`), a word written and then its start
(`Voorzitter, voorz | Voorzitter,`, where one copy goes), and a number the
chunk writes with a percent sign (`26. | 26%`).

Parakeet Ultra and Cohere 2 nano were run with the retry on and off over
the internal set's conversation, meetings and two of its parliament groups
(536 recordings). Of the 83 stretches Ultra's retry added words at, 2 end in
the chunk's next words, `destacar | destacar el buen estado` (said once) and
`hij uh hij kan | hij kan op` (said twice); nano's retry added words at 3,
none a copy. Their stretches stay whole: their JSON on the sets run together
(nine FLEURS sets and `ls200` for Ultra, seven and `ls200` for nano) is
byte-identical.

### A word's mark written late (2026-12-19)

On a Snapdragon X Elite's NPU, GigaAM lost 14 words of a 130 s Russian
recording (11 FLEURS recordings joined) that the CPU writes. After
"возраста" it wrote nothing until that word's comma, 10.12 s later, just
before the next word. The retry hears again the time no word covers, and
measured it from a word's end, which is its last token's, here the comma's,
so it found no time there. The Neural Engine on an M4 Pro does the same
with this recording: the comma 10.12 s late, the clause lost, and on the
CPU the clause written.

A late mark is rare. As the retry's first pass sees each chunk's words,
with `piquito-c` on the CPU and the Neural Engine (ANE=1), a word's first
mark after its letters comes this late after them:

| Model, path        | Recordings                                   |   Words | 1 s or more   | 2 s or more | 5 s or more |
| ------------------ | -------------------------------------------- | ------: | ------------- | ----------- | ----------- |
| GigaAM, CPU        | 21 FLEURS and Common Voice sets run together |  19,145 | 436 (2.28%)   | 171 (0.89%) | 36 (0.19%)  |
| GigaAM, ANE        | the same                                     |  19,135 | 428 (2.24%)   | 166 (0.87%) | 33 (0.17%)  |
| GigaAM, CPU        | the internal set, 12,772                     | 276,709 | 2,045 (0.74%) | 470 (0.17%) | 34 (0.012%) |
| GigaAM, ANE        | the same                                     | 276,696 | 2,037 (0.74%) | 469 (0.17%) | 34 (0.012%) |
| Ultra, CPU         | 9 FLEURS sets and `ls200` run together       |  15,289 | 140 (0.92%)   | 39 (0.26%)  | 2 (0.013%)  |
| Ultra, ANE         | the same                                     |  15,260 | 138 (0.90%)   | 44 (0.29%)  | 4 (0.026%)  |
| Ultra, CPU         | 536 of the internal set's                    |  46,861 | 84 (0.18%)    | 21 (0.04%)  | 6 (0.013%)  |
| Ultra, CPU         | AliceBench, 12 chapters                      |  27,150 | 195 (0.72%)   | 27 (0.10%)  | 0           |
| Ultra, CPU         | `long40`                                     |  23,859 | 13 (0.05%)    | 0           | 0           |
| v3, CPU            | the 10 sets run together                     |  13,341 | 244 (1.83%)   | 115 (0.86%) | 11 (0.08%)  |
| v3, CPU            | 536 of the internal set's                    |  41,515 | 100 (0.24%)   | 23 (0.06%)  | 3 (0.007%)  |
| Cohere 2 nano, CPU | 8 sets run together, and the 536             |  61,191 | 0             | 0           | 0           |

Ultra on the Neural Engine counts close to its CPU on the 536 (84, 19 and
6), AliceBench (201, 28, 0) and `long40` (13, 0, 0). Cohere's marks have no time of their own: its
aligner puts a mark at its word's end. Of GigaAM's words with a mark 1 s
or more late, 821 have the mark before the next word or inside the time to
it, and 1,660 are a chunk's last word, its mark at the chunk's end.

A stretch now also runs from the end of a word's last token with a letter
or a digit (the `said` of `pk_word`) to the first mark after it, and is
heard again on the rules of one between two words, with 2 s of Silero's
speech in it whatever the mark, since the mark comes after it: the
sentence it ends has not ended there. From the mark on, the time to the
next word is a stretch as before. Where the chunk writes a closing mark at
a stretch's end, the stretch's own closing marks go, and a lone space at
its end, so the chunk's mark follows the stretch's words: `полярная ночь,
когда`, not `полярная ночь., когда`, and `რომ, გამოთქმა`, not `რომ ,
გამოთქმა`. A GigaAM stretch's last words are matched against the chunk's
first word after the mark (above). The recording from the NPU now reads
"…среднего возраста Если вы посетите Арктику или Антарктику зимой, вы
узнаете, что такое полярная ночь, когда солнце…" on the Neural Engine, and
its CPU transcript is byte-identical to before.

With the retry on, before and after (stretches heard again, and their
share of the audio; the retry may spend a fifth of a recording on
stretches that give nothing):

| Model, path | Recordings                           | Errors                     | WER             | Changed: fewer, same, more | Heard again                |
| ----------- | ------------------------------------ | -------------------------- | --------------- | -------------------------- | -------------------------- |
| GigaAM, CPU | the 21 sets run together             | 6,499 → 6,425 of 25,212    | 25.78% → 25.48% | 9: 8, 0, 1                 | 317 → 340, 18.24% → 19.60% |
| GigaAM, CPU | the internal set, 12,772             | 34,368 → 34,271 of 297,300 | 11.56% → 11.53% | 29: 21, 2, 6               | 863 → 897, 2.76% → 2.87%   |
| GigaAM, ANE | the 21 sets run together             | 6,472 → 6,392 of 25,212    | 25.67% → 25.35% | 9: 8, 0, 1                 | 321 → 341, 18.54% → 19.70% |
| GigaAM, ANE | the internal set, 12,772             | 34,330 → 34,232 of 297,300 | 11.55% → 11.51% | 30: 20, 2, 8               | 862 → 896, 2.78% → 2.89%   |
| Ultra, CPU  | the 10 sets run together and the 536 | 15,377 → 15,377            | 24.08%          | 0                          | 131 → 132                  |
| Ultra, ANE  | the same                             | 15,370 → 15,370            | 24.07%          | 0                          | 134 → 135                  |
| v3, CPU     | the 10 sets run together             | 5,558 → 5,558 of 15,722    | 35.35%          | 0                          | 95 → 96                    |
| v3, CPU     | the 536                              | 18,873 → 18,869 of 48,142  | 39.20% → 39.19% | 3: 3, 0, 0                 | 345 → 348                  |

Ultra's and v3's AliceBench transcripts and `long40`'s are unchanged, and
Cohere never has such a stretch. In the sets run together, Uzbek's went
from 448 errors to 487 (on the Neural Engine from 487 to 522): four of the
new stretches, 8 to 17 s long, gave nothing, which brought what the retry
had heard for nothing to the fifth of the recording it may spend, so the
four stretches after 614 s that gave 201 words before were not heard. The other eight sets that changed have fewer
errors (Tatar's 127 → 102, Armenian's 228 → 193). Of the six recordings of
the internal set with more errors, in each the stretch wrote words the
reference does not have, among them a sentence in another language in a
broadcast and words after a short read clip's last word.

Rejected, each on the same recordings with GigaAM on the CPU:

- a late sentence's mark taken as a sentence's end, its stretch heard with
  1 s of speech, as the time after the mark is: the internal set's errors
  34,368 → 34,247, but 67 recordings changed (40 fewer, 10 the same, 17
  more) and 91 stretches more heard; on the sets run together 56 more
  stretches, 43 of them giving nothing. v3 wrote English words into its
  Spanish, Italian and Portuguese sets (5 more errors, and one more word in
  AliceBench), and Ultra gained one recording (4 fewer errors).
- every stretch measured from a word's letters instead of its end, the
  stretch and its mark heard as one: 201 recordings of the internal set
  changed for 34,232 errors (85 fewer, 50 the same, 66 more), and the
  marks doubled went from 11 to 62 (`ночь., когда`), the stretch's own
  mark landing before the chunk's.
- the same where the mark is 1 s or more late: 77 changed (45, 12, 20),
  and doubled marks 11 to 60; with the stretch's mark taken out, 15, but
  marks then sorted before the stretch's last word (`una .volta`), the
  stretch ending past the chunk's mark.

With `tests/wercheck.py --retry` over `tools/corpus.py`'s LibriSpeech and
FLEURS sets (1,280 recordings, each whole), v2's `ls200` and v3's sets in
its own languages are byte-identical; v2 changed 22 recordings in languages
it does not speak (18,951 errors to 18,953) and v3 one in Kazakh (the same
errors). Without `--retry`, as `make check` runs it, the change cannot move
a transcript.

`pk_asr_run`, its tokens and their times, and how a word's start and end
come from its tokens are untouched. A word whose late mark goes to the
stretch's last word ends at its letters in the JSON, the mark now that
word's.

## Speed, memory, stage breakdown, and batching architecture

### Wall time and Peak RSS on `tests/data/test.wav` (60 s, 3 chunks)

Measured on a quiet Apple M4 Pro (`neon-sme`, best of 3 runs via
`/usr/bin/time -l`, 2026-12-18):

| Model & config                     |   Wall time | Real-time factor | Peak RSS |
| ---------------------------------- | ----------: | ---------------: | -------: |
| GigaAM int8 `-t 12` (3 lanes x 4t) | **0.550 s** |    **109.1x RT** | 971.4 MB |
| GigaAM int8 `--fast -t 12`         | **0.506 s** |    **118.7x RT** | 973.0 MB |
| GigaAM int8 `-t 8`                 |     0.643 s |         93.3x RT | 970.4 MB |
| GigaAM int8 `-t 4` (1 lane)        |     0.935 s |         64.2x RT | 897.0 MB |
| GigaAM int8 `-t 1`                 |     2.204 s |         27.2x RT | 895.6 MB |
| GigaAM int8 `--fast -t 1`          |     1.972 s |         30.4x RT | 894.5 MB |
| Parakeet Ultra `--cpu -t 12`       |     0.305 s |        196.8x RT | 725.8 MB |
| Parakeet Ultra `--cpu -t 1`        |     1.146 s |         52.3x RT | 666.1 MB |
| Parakeet v3 `--cpu -t 12`          |     0.305 s |        196.5x RT | 725.9 MB |
| Cohere Nano `--cpu -t 12`          |     0.256 s |        234.2x RT | 634.3 MB |
| Cohere Nano `--cpu -t 1`           |     0.856 s |         70.1x RT | 597.3 MB |

GigaAM is ~1.8x slower than Parakeet Ultra on CPU (reflecting ~2x higher
encoder MACs/s from 40 ms frames in Stacks 0 & 2 and 1280-dim Stack 1) and uses
`~971 MB` peak RSS (`792 MB` mmap'd weights + `~180 MB` activations/scratch for
3 lanes). Multi-chunk parallel lanes (`run_lanes` in `core/asr.c`) scale
throughput cleanly from `27.2x RT` (1t) -> `64.2x RT` (4t, 1 lane) -> `109.1x RT`
(12t on 3 chunks) -> `126.5x RT` default / `140.1x RT` `--fast` on `long40`.

### Per-stage timing breakdown (`tests/gacheck --times`, three 20 s chunks = 60 s)

| Config             |  `mel` | `frontend` | `stack 0` (40 ms) | `stack 1` (80 ms) | `stack 2` (40 ms) | `fusion` | `decoder` (RNN-T) | Decoder share |
| ------------------ | -----: | ---------: | ----------------: | ----------------: | ----------------: | -------: | ----------------: | ------------: |
| `int8 -t 1`        | 7.6 ms |    52.5 ms |          643.5 ms |          644.0 ms |          549.2 ms |  13.2 ms |       **40.4 ms** |      **2.1%** |
| `int8 -t 4`        | 2.4 ms |    19.0 ms |          260.5 ms |          264.3 ms |          222.9 ms |   5.2 ms |       **40.5 ms** |      **5.0%** |
| `int8 -t 12`       | 1.1 ms |    14.1 ms |          171.7 ms |          196.0 ms |          141.7 ms |   3.3 ms |       **39.9 ms** |      **7.0%** |
| `int8 --fast -t 1` | 7.6 ms |    52.5 ms |          574.7 ms |          557.3 ms |          489.8 ms |  11.4 ms |       **40.7 ms** |      **2.3%** |
| `int8 --fast -t 4` | 2.3 ms |    19.0 ms |          232.3 ms |          233.5 ms |          197.1 ms |   4.6 ms |       **40.4 ms** |      **5.5%** |

### GPU acceleration (CUDA and Vulkan)

`gpu/cu_gigaam.c` and `gpu/vk_gigaam.c` accelerate the entire 3-stack Zapformer
encoder (frontend, Stacks 0–2, language FiLM, and LateFusion) while keeping the
3.83 MB RNN-T decoder on CPU:

- **Kernel reuse**: All 227 encoder int8 linear projections reuse Piquito's
  existing GEMM kernels unchanged (CUDA `gemm_q8_mma` Tensor Core MMA; Vulkan
  Tier 1 `coop_matrix` FP16, Tier 2 `dot4x8` exact int8, and Tier 3 `f16vec2`
  FP16) and existing `RMSNorm` (`layernorm` mode `4|1`/`4|2`). Only five
  GigaAM-specific Vulkan compute shaders (`gigaam_fe_conv.comp`,
  `gigaam_qkv_rope.comp`, `gigaam_attn.comp`, `gigaam_conv.comp`,
  `gigaam_post.comp`), six matching CUDA kernels (`gpu/cuda/gigaam_ops.cu`), and
  `SwishR`/`SwishL` activation modes (`quant_cast.comp`, `cu_defs.cuh`) were
  added.
- **Overlapped chunk batching**: `gpu_chunks_gigaam` in `core/asr.c` batches up
  to `B <= 4` speech chunks per GPU encoder pass while running CPU RNN-T
  decoding across the previous batch in parallel. CUDA caches CUDA Graphs per
  `(B, T_pad, lang_slot)`; Vulkan splits command submissions across layers
  (`PK_VK_PART_S = 0.1`) and automatically falls back from Tier 1 to Tier 2
  under VRAM pressure.
- **Parity and verification** (2026-12-18):
  - Kernel unit suites pass on every tested GPU: `tests/cucheck` **186/186**
    (DGX Spark GB10), `tests/vkcheck` **165/165** (GB10, `T1=1 T2=1 T3=1`), and
    **156/156** (Intel Arc Pro B50 and Intel Iris Xe, `T1=0 T2=1 T3=1`).
  - On `tests/data/tiny-gigaam.pkf` (float32 weights, including odd frame counts
    through `ds = 2` Stack 1), `PIQUITO_GPU_CHECK=1` matches CPU to
    `mean cosine 1.000000`, `max |diff| 1.192e-07`.
  - On `gigaam-multilingual-v2.pkf` (`tests/data/test.wav`, 60 s, 3 chunks),
    `PIQUITO_GPU_CHECK=1` yields `mean cosine 0.99960–0.99970` (CUDA),
    `0.99974–0.99984` (Vulkan T1 and T3), and `0.99963–0.99971` (Vulkan T2 on
    GB10, Arc Pro B50, and Iris Xe), with 0 non-finite values and word-for-word
    identical transcripts. On 20 Russian FLEURS clips (`--language ru`, GB10),
    Vulkan T2 matches CPU **20/20** exact, and CUDA / Vulkan T1 match **18/20**
    exact (one em-dash punctuation difference, and GPU correcting `Хонцзю` ->
    `Хонсю`).
  - `tests/gpucheck` auto-adopts GB10 CUDA and Arc Pro B50 Vulkan (`5,643 vs
761 GMAC/s`, `7.4x`) while rejecting integrated Iris Xe in `auto` mode
    (runs cleanly when forced with `--gpu`). That run predates main's Iris
    Xe adoption (7341670, 2026-12-16), which reached this branch with the
    merge of 2026-12-19 (3728f64): since then `auto` runs GigaAM on an Iris
    Xe with Vulkan 1.4 and 1 GB of UMA, as it runs Parakeet and Cohere
    ("On a Surface Pro 8", below). All three machines pass 3/3
    byte-identical `--json` stability runs and `tests/lostcheck` (4 synthetic
    device losses -> 3 reopens -> fallback to Vulkan or CPU).
- **After merging `main` (2026-12-19, branch `gigaam-1.1`, DGX Spark GB10)**:
  main's CUDA `layernorm` (`gpu/cuda/enc_ops.cu`) takes widths over 1024 and
  up to 2048 in one pass over registers, so stack 1's RMSNorm (D 1280) sums
  in another order and CUDA's encoder output moved. With that path turned
  off, the merged tree gives the earlier CUDA transcripts byte for byte.
  Vulkan's did not move: T1 and T2 give the earlier `--json` bytes on
  `test.wav`, the 20 Russian clips and `long300`'s 12 recordings. CUDA
  against the CPU, before and after:
  - `PIQUITO_GPU_CHECK=1` on `test.wav`: mean cosine `0.99960–0.99970`
    before, `0.99964–0.99966` after, 0 non-finite, the CPU's words both
    times.
  - The 20 Russian clips (`--language ru`): the CPU's text on 18 before, 19
    after.
  - `long300` (12 LibriSpeech recordings, 7,070 words): 11 words from the
    CPU's before, 17 after.
  - Two runs give the same bytes. `tests/cucheck` passes 225/225 and
    `tests/vkcheck` 196, Qwen's kernels included.

Measured on quiet machines via `piquito-c bench` (best of 5,
`gigaam-multilingual-v2.pkf`, 2026-12-18):

| Machine & backend                                | `test.wav` (60 s, 3 chunks) | Speedup vs CPU | `long300` (287.6 s, 11 chunks) | Speedup vs CPU |
| ------------------------------------------------ | --------------------------: | -------------: | -----------------------------: | -------------: |
| **DGX Spark GB10** — CPU (20t NEON-SVE/I8MM)     |         0.526 s (114.1x RT) |          1.00x |            2.231 s (128.9x RT) |          1.00x |
| DGX Spark GB10 — Vulkan T2 (`dot4x8` exact)      |         0.195 s (306.9x RT) |          2.69x |            0.784 s (366.9x RT) |          2.85x |
| DGX Spark GB10 — Vulkan T1 (`coop_matrix` FP16)  |         0.166 s (362.4x RT) |          3.18x |            0.642 s (448.1x RT) |          3.48x |
| DGX Spark GB10 — CUDA `B=1`                      |         0.111 s (541.9x RT) |          4.75x |            0.540 s (532.5x RT) |          4.13x |
| **DGX Spark GB10 — CUDA default (`B<=4`+Graph)** |     **0.104 s (576.6x RT)** |      **5.05x** |        **0.401 s (716.5x RT)** |      **5.56x** |
| **Intel Arc Pro B50 16 GB** — CPU (10t AVX2)     |          2.651 s (22.6x RT) |          1.00x |            12.623 s (22.8x RT) |          1.00x |
| Intel Arc Pro B50 — Vulkan T2 `B=1`              |                           — |              — |            1.986 s (144.8x RT) |          6.36x |
| **Intel Arc Pro B50 — Vulkan T2 (`B<=4`, auto)** |     **0.396 s (151.5x RT)** |      **6.70x** |        **1.555 s (184.9x RT)** |      **8.12x** |
| **Intel Iris Xe 96 EU** — CPU (14t AVX2-VNNI)    |          2.318 s (25.9x RT) |          1.00x |                              — |              — |
| **Intel Iris Xe 96 EU — Vulkan T2 (`--gpu`)**    |      **0.929 s (64.6x RT)** |      **2.49x** |                              — |              — |

On `long300`, every GB10 and Arc Pro B50 run above emitted the exact same
2,243 tokens as CPU. Batching (`B <= 4` + overlapped CPU decoding) adds +35%
throughput over `B = 1` on GB10 CUDA (`532.5x` -> `716.5x RT`) and +28% on
Arc Pro B50 Vulkan (`144.8x` -> `184.9x RT`).

The Iris Xe rows are the i9-12900HK's, from before the merge of main on
2026-12-19: on 2026-12-18 this branch did not yet have main's Iris Xe
adoption, so `auto` kept GigaAM on its CPU (25.9x). Its CPU figure is not
a GPU's, and the catalog's GPU figure is the Surface Pro 8's below.

### On a Surface Pro 8 (2026-12-19)

The class floor of a computer's CPU and of a GPU in models.json's `speed`
is a Surface Pro 8 (i7-1185G7, 4 cores and 8 threads, Iris Xe 96 EU,
Windows 11, Intel driver 32.0.101.7085, Vulkan 1.4.323), on mains power
in the Balanced plan, with nothing else running. `piquito-c` was built on
it (MSYS2 UCRT64, gcc 16.2.0, `avx512-vnni`, 4 threads) from feat/ranking
97e1f93 with gigaam-1.1's Windows allocator (1ed4c5a). Each figure is
`piquito-c bench` (best of 5) run three times, the middle one in bold;
`auto` put both models on the Iris Xe (`tier2-q8 (dot4x8, exact)`,
"verified unified GPU").

| Model and path     | `test.wav` (60.0 s)      | Alice chapter 1 (640.5 s) |
| ------------------ | ------------------------ | ------------------------- |
| GigaAM, `--cpu`    | 12.2, **12.7**, 13.3x    | 12.1, **12.2**, 12.4x     |
| GigaAM, auto (GPU) | 55.5, **55.5**, 55.8x    | 51.4, **51.5**, 51.5x     |
| Ultra, `--cpu`     | 59.2, **63.6**, 65.4x    | 52.7, **53.0**, 56.8x     |
| Ultra, auto (GPU)  | 103.1, **103.4**, 103.6x | 98.3, **98.4**, 98.5x     |

The catalog takes chapter 1's, as GigaAM's Core ML figure does: 12.2x on
the CPU (1 bolt) and 51.5x on the GPU (2 bolts). Ultra's chapter 1 here,
53.0x and 98.4x, is within 3% and 7% of its catalog figures from the
whole book (51.8x and 91.8x, AliceBench 1.0.0 and 1.0.1). Against Ultra,
GigaAM runs at 0.23 of its speed on this CPU, where the 12900HK's gave
0.345, so the estimate the catalog held before, 17.9x, was 47% high;
neither figure moved a recommendation, as both were 1 bolt. GigaAM's
`--cpu --json` on `test.wav` here is the M4 Pro's, byte for byte. The
cause of the 0.23 was found the next day: GigaAM's swishes and gates ran
with a software FMA on x86. In the kernels it runs this chapter at 27.7x,
the catalog's figure since ("The swishes and gates in the kernels").

### On an iPhone 16e (2026-12-19)

These runs used the iOS app's debug bench (`-bench KEY FILE`,
`ios/App/Bench.swift`) on an iPhone 16e (A18, 8 GB, iOS 27.2.1, `neon-sme`).
The app was a scratch build of the app's `main` (a2987f8) with this branch
vendored (3728f64). GigaAM was added to that build's catalog with two
editions: a CPU edition, and a Core ML edition that is the whole `.pkf` plus
`gigaam-f3072.mlmodelc`, because `bind_gigaam` took no slim file then. Two small
scratch changes to the bench went with it: a `-cpu` switch that runs the
whole `.pkf` on the CPU when an encoder is also in place, and peak memory
read from `task_info` over the launch. Each run was one launch, with 30-45 s
between runs and the phone on USB. Real-time factor is from the file's
opening to the transcript, as in AliceBench's iOS rows; each cell gives the
three runs. Parakeet Ultra ran beside it on the same build, its catalog
editions as shipped:

| Model, edition                |      `test.wav` (60 s) |      Alice ch. 1 (640.5 s) | Peak footprint / resident: `test.wav`, ch. 1 |
| ----------------------------- | ---------------------: | -------------------------: | -------------------------------------------: |
| GigaAM, CPU                   |    47.4x, 47.1x, 47.3x |        39.8x, 38.2x, 37.4x |                 176 / 996 MB, 251 / 1,074 MB |
| **GigaAM, Neural Engine**     | 107.9x, 110.9x, 111.2x | **145.5x, 146.4x, 145.6x** |               1,028 / 148 MB, 1,144 / 264 MB |
| Parakeet Ultra, CPU           |    88.0x, 87.6x, 87.3x |        82.8x, 81.2x, 80.7x |                    82 / 757 MB, 159 / 835 MB |
| Parakeet Ultra, Neural Engine |         255.8x, 258.7x |     356.7x, 359.5x, 357.9x |                   777 / 140 MB, 890 / 253 MB |

- **GigaAM against Ultra.** GigaAM runs at 0.54 of Ultra's speed on the CPU
  (`test.wav`) and at 0.41 of it on the Neural Engine (the chapter). From the
  chapter's first CPU run to its third, GigaAM slowed by 6% and Ultra by 2.5%.
- **Loading.** The Neural Engine edition's first load took 15.5 s, while
  Core ML compiled the encoder for the device; later loads took 0.5 s. Ultra's
  first load in the same new build took 21.1 s, and the transcription that
  followed it ran at 144.8x, a figure left out of the table.
- **Transcripts.** The CPU gives the Mac CPU's transcript
  (`piquito-c --cpu`) on both recordings, line for line and word for word: 7
  lines and 116 words on `test.wav`, 112 lines and 2,178 words on the chapter.
  The three runs of each recording give the same bytes. The Neural Engine
  gives the same bytes on every run and the CPU's words on `test.wav`. On the
  chapter it is 3 word edits in 2,178 from the CPU, in two places (`2` ->
  `two`, `Why? There's` -> `Why, there's`). The M4 Pro's Neural Engine is 6
  word edits from the CPU on the same chapter: those two places and
  `hand in hand` -> `hand-in-hand`. So the A18's Neural Engine and the M4
  Pro's do not give the same bytes as each other. Ultra's CPU transcript
  equals the Mac's on both recordings too.
- **Memory.** Footprint is the figure iOS limits an app by. Resident also
  counts the clean pages of the mapped `.pkf`. On the Neural Engine, Core ML's
  copy of the encoder counts toward footprint, which is 1.0-1.1 GB for GigaAM
  and 0.8-0.9 GB for Ultra. The whole `.pkf` that GigaAM's Core ML edition
  loads stays mostly unread: 148-264 MB resident, because its CPU encoder
  weights are never touched. Its cost is on disk: the 792 MB file sits beside
  the 773 MB encoder (a 701 MB download as `.mlmodelc.aar`), where Ultra's
  slim file is 35 MB. GigaAM's slim file, made since, is 17.0 MB ("The
  slim file for the NPU editions").

### On a Galaxy S24 Ultra's CPU (2026-12-19)

The whole AliceBench book (10,731.4 s) through `piquito-c` for Android
(branch `gigaam` 8348ff5, `neon-i8mm`, 8 threads), each run from a cool
start (zone0 31.8 C and 39.5 C): GigaAM at 13.8x real time (778.4 s) and
Parakeet Ultra at 25.4x (422.5 s), 0.54 of Ultra's speed, as on the 16e's
CPU. AliceBench 1.0.0's S24 row for Ultra, 17.9x, started at 77 C, after
the 2B's 21 minutes. The catalog's speeds for a phone's CPU take the
cool-start figures, as nano's 43.6x is (models.json's `speed`).

### The files' metadata (2026-12-19)

The first files (`piquito-tools 1.0.0-rc.1 ddca376`) had no `card`, which
tools/catalog.py holds to a model's `source`, and said `pktito_min` 1.0.0,
where only 1.1.0 runs GigaAM. `piquito-tools gigaam` now writes the card
(5606f2a), and the files were made again from the same checkpoint and
Silero VAD by `piquito-tools 1.1.0-beta.1 c922692`: the whole file
791,869,316 bytes (`ae2028051a40…`), the slim file 17,009,668
(`9da9e4b45109…`). Their 890 and 48 tensors, params and vocabulary are
the first files' byte for byte (the header's data digest `5b94e2fc…` is
unchanged); only the metadata grew. `tests/gacheck` over the 1,400
recordings gives the CPU's lines as before (path-free md5 `dac5a841…`) and,
with `gigaam-f3072.mlmodelc`, the Neural Engine's (`0e3699f0…`); the slim
file gives the whole file's lines on the 1,397 of 30.72 s or less
(`4745d388…`). The Core ML encoder needs nothing new: Core ML matches it to
the file by `source_sha256`, the checkpoint's, which is unchanged. A QNN
graph is keyed by `source_sha256` and `converter` together (npu/qnn.c,
cache_key), so graphs compiled from the first file are the graphs of
another model to these, and are compiled again from them.

### The swishes and gates in the kernels (2026-12-20)

GigaAM ran its two swishes (SwishL, SwishR) and its three sigmoid gates
(the values', the attention output's and the convolution module's) in
core/gigaam.c, a float at a time through core/vmath.h's `pk_sigmoidf`.
core/ is built for the family's baseline, which on x86 is x86-64 without
the FMA instruction, so each of a sigmoid's eight `pk_fmaf` was
`pk_fmaf_soft`'s dozen double operations. That is why GigaAM ran at 0.345 of
Ultra's speed on the 12900HK's CPU and 0.23 on a Surface Pro 8's
(feat/ranking's "On a Surface Pro 8", 2026-12-19), where
Ultra's own SiLU and GLU run in the kernels, eight and sixteen lanes at a
time, against 0.54 on an iPhone 16e's, whose core/ has the instruction. They
are now `pk_k_swish` and `pk_k_gate` (backend/kernels.h), ref's arithmetic
in every backend's lanes: no operation moved, so the transcripts are the
same bytes. The convolution and mel loops that call `pk_fmaf` themselves
stay in core/: forcing them back to the soft one in a build with FMA cost
2% (backend/avx2/CLIMB.md, 2026-12-20).

`piquito-c bench --cpu`, best of 5, three runs alternating with the build
before (feat/gigaam 6827c95; chapter 1 on the 12900HK one run each), quiet
boards but the M4 Pro (in use, load 4 to 6):

| Machine (backend, compiler)                      | `test.wav` before    | after                | Alice chapter 1 before | after             |
| ------------------------------------------------ | -------------------- | -------------------- | ---------------------- | ----------------- |
| Surface Pro 8, i7-1185G7 (avx512-vnni, gcc 16.2) | 12.3, 12.3, 11.6x    | 29.8, 27.6, 27.7x    | 12.2, 12.0, 11.7x      | 28.6, 27.6, 27.7x |
| i9-12900HK (avx2-vnni, gcc 15.2)                 | 26.0, 26.2, 25.2x    | 43.6, 43.7, 43.9x    | 25.6x                  | 42.0x             |
| Raspberry Pi 5 (neon-dp-a76, gcc 14.2)           | 8.1, 8.1, 8.1x       | 9.2, 9.2, 9.2x       |                        |                   |
| Raspberry Pi 5 (neon-dp-a76, clang 19.1)         | 7.7, 7.7, 7.9x       | 8.8, 8.8, 8.9x       |                        |                   |
| DGX Spark GB10 (neon-sve, gcc 13.3)              | 115.6, 116.0, 114.7x | 121.0, 119.1, 121.0x |                        |                   |
| DGX Spark GB10 (neon-sve, clang 18.1)            | 112.6, 110.9, 110.1x | 113.8, 113.9, 115.3x |                        |                   |
| M4 Pro (neon-sme, Apple clang 21.0)              | 128.5, 128.9, 128.8x | 132.6, 132.8, 134.8x |                        |                   |

Parakeet Ultra, which runs none of the new kernels, did not move beyond
its spread on the same builds: 51.6 and 51.7x before, 52.2 and 51.5x after
on the Surface; 75.5 and 78.9x, 80.6 and 80.2x on the 12900HK; 17.3x every
run on the Pi 5; 218.1 and 215.5x, 216.0 and 214.1x on the GB10. GigaAM's
`--cpu --json` on `test.wav`, chapter 1 and 26 recordings of thirteen of
its languages (two each of FLEURS's Russian, Kazakh, Uzbek, Kyrgyz,
Belarusian, Georgian, Armenian, Azerbaijani, Tajik and Romanian and Common
Voice's Bashkir, Tatar and Turkmen, each with its `--language`) is the
build before's, byte for byte, on all five machines, and the five give the
same 28 documents; the Pi 5's and the GB10's clang builds give gcc's on
`test.wav`. `tests/kcheck` holds both kernels to ref's bits on every
backend, and ref's swish to the expression core/gigaam.c wrote before
("swish as written").

Against Ultra in the same build on `test.wav`, GigaAM's CPU now runs at
0.53 of its speed on the Surface (27.7 against 51.9x) and 0.54 on the
12900HK (43.7 against 80.4x), as on the iPhone 16e. The catalog's figure
for a computer's CPU is this chapter's middle run, 27.7x, where it was
12.2x ("On a Surface Pro 8"): 2 bolts, so Russian and Romanian on a
computer's CPU get GigaAM, and Portuguese too, where the 2B (18.5x) does
not run well and nano has 3 units to GigaAM's 4.

### The slim file for the NPU editions (2026-12-19)

`piquito-tools slim gigaam-multilingual-v2.pkf gigaam-multilingual-v2-slim.pkf`
writes the model without its encoder, as Parakeet's and Cohere's NPU editions
have it: 48 of the 890 tensors, 17,009,668 bytes, sha256
`9da9e4b45109ce409089283aa1d6b5f14995c6e8a4fcc8227d4e65f492f4774e`, from the
int8 file (791,869,316 bytes, `ae2028051a40…`), both as reconverted on
2026-12-19 ("The files' metadata", below). An NPU's encoder takes the features and the
language's vectors (`cond`: each FiLM layer's gamma and beta and the fusion's
bias), so the slim file keeps what the CPU still runs and what it makes those
vectors from:

| Kept                                              | Tensors |        MB |
| ------------------------------------------------- | ------: | --------: |
| Mel filterbank and window                         |       2 |      0.04 |
| FiLM weights of layers 3, 7, 11, 15, 19 and 23    |      12 |      7.13 |
| Language table (`lang.embed`)                     |       1 |      0.01 |
| Fusion's language columns and bias (`w0_l`, `b0`) |       2 |      1.06 |
| RNN-T prediction network (`dec.*`)                |       6 |      5.99 |
| Joint                                             |       9 |      1.76 |
| Silero VAD                                        |      16 |      0.97 |
| **All**                                           |  **48** | **16.96** |

Every param, the vocabulary and the metadata are the whole file's byte for
byte, with `encoder_coreml 1` added. The frontend, the stacks' projections and
scales, every layer's weights but FiLM's, the rotation, the output norm and
the fusion's other matrices are left out. The param is the one Parakeet's and
Cohere's slim files carry, so the same file serves a Core ML encoder and a
QNN graph; both find their model by the checkpoint and conversion it names
(`source_sha256`, `converter`).

Checks on the M4 Pro (`make ANE=1`, `gigaam-f3072.mlmodelc`):

- `tests/gacheck` over the 1,400 recordings: the whole file gives the Neural
  Engine's tokens as before (path-free md5 `0e3699f0…`). The slim file gives
  the whole file's lines byte for byte on the 1,397 recordings of 30.72 s or
  less. The other three (32.5, 34.6 and 40.0 s) are longer than the encoder
  takes: the whole file encodes them on the CPU, and the slim file, which
  has no CPU encoder, refuses them ("run failed"), as a slim Parakeet file
  does. A transcription's chunks are 30 s at most, so it never meets that:
  `piquito-c --json` on `test.wav` and on a `long300` recording gives the
  whole file's bytes but for the model's id.
- Given no encoder, a slim file runs nothing: `pk_asr_run` returns -1,
  `tests/gacheck` stops with "run failed", `piquito-c` says the file runs
  only on an NPU, and a build without ANE=1 or QNN=1 refuses it at load.
  `tests/pkfcheck` holds these on the tiny model, along with a slim file that
  keeps an encoder tensor or drops one of the 48 (each refused), and the slim
  file's language input being as long as the whole file's.

On the Galaxy S24 Ultra (`make QNN=1`, the `sm8650` graph), the slim file
opens the graph compiled from the whole file, keyed by the checkpoint and
conversion both name, and gives the whole file's lines byte for byte on the
same 1,397 recordings; it refuses the other three as here. `examples/check.sh`
with the graph as `ENCODER` passes with either file.

### Why GigaAM does NOT need continuous-batching decoding (and how accelerators fit)

The stage table makes the architectural contrast with Cohere Transcribe 2 and
Qwen3-ASR unambiguous:

- **Cohere / Qwen3-ASR** have large autoregressive decoders (`73 MB` int8 in
  Cohere nano, `~200 MB` in Cohere 2B, `450M–1.5B` in Qwen3-ASR) that read all
  decoder weights for every single generated token (`M = 1` GEMV). Decoding
  takes 30–55% of CPU time and dominates GPU latency unless **continuous
  batching** groups `B = 8..16` active streams in lockstep (`co_slots_step` in
  `core/cohere.c`).
- **GigaAM Multilingual v2** has a **3.83 MB int8 RNN-T decoder** (0.48% of the
  model) that stays resident in L2/L3 cache. Decoding 60 s of speech (1,500
  frames, 325 tokens) takes **40 ms on a single core (~1,500x real time)** —
  just 2.1% of single-threaded runtime and 7.0% at 12 threads.

Consequently, GigaAM follows **`core/asr.c`'s Parakeet acceleration model**
rather than Cohere's continuous-batching decoder:

1. **CPU (working now)**: Multi-chunk parallel lanes (`run_lanes`, e.g., 3 lanes
   x 4 threads on 12 cores) already saturate memory bandwidth and compute across
   multi-chunk recordings (`126.5x–140.1x RT` on `long40`). Further CPU climb
   headroom exists in fusing `SwishR` + int8 quantization into `ff1`/`ff2`
   tiles, fusing `RMSNorm` + quantize, and vectorizing `conv_module` global-mean
   gating.
2. **GPU (CUDA / Vulkan, working now)**: `gpu_chunks_gigaam` in `core/asr.c`
   batches up to `B = 4` chunks per GPU encoder pass (`gpu/cu_gigaam.c`,
   `gpu/vk_gigaam.c`) asynchronously overlapped with parallel CPU RNN-T decoding
   of the previous batch — reaching `716.5x RT` on GB10 CUDA and `184.9x RT` on
   Arc Pro B50 Vulkan with zero decoder bottleneck and no KV-cache memory growth.
3. **NPU (Apple's Neural Engine and Qualcomm's Hexagon, working now)**:
   `tools/ane/gigaam_encoder.py` writes the encoder as a Core ML program of
   three functions, one a stack, at one length (3072 feature frames, 30.72 s;
   a shorter chunk padded and masked), with the `.pkf`'s int8 weights and fp16
   activations. The language is an input, the FiLM layers' gamma and beta and
   the fusion's bias as `core/gigaam.c` computes them, so one program serves
   `auto` and all 21 tags. Every op runs on the Neural Engine, the 40 ms
   stacks' `768 x 768` scores included, in 128 ms a chunk on the M4 Pro.
   `core/asr.c` (`ga_ane_chunks`) keeps two calls in flight, each chunk's
   RNN-T search on the CPU beside the next chunk's encoder. Over the 1,400
   recordings it changes 41 transcripts against the CPU's (WER `4.83%` to
   `4.85%`, `dlogp -0.00053`), is as far from float32 as the CPU's int8
   (73 changed against 68, `dlogp -0.00115` against `-0.00165`), and gives
   the same tokens run to run. Whole runs: `208.5x RT` on `long300` against
   the CPU's `131.4x`, `155.7x` against `132.4x` on `test.wav`; alone, a
   recording under about 25 s is encoded sooner by the M4 Pro's CPU than by a
   30.72 s call. `tools/ane/CLIMB.md` (2026-12-19) has the measurements.
   On a Snapdragon, `npu/qnn.c` builds the same program as a QNN graph
   (`make QNN=1`, `piquito-c --encoder gigaam-multilingual-v2-sm8650.qnn`):
   one length, the language an input, int8 weights and fp16 activations,
   and every sigmoid as `(1 + tanh(x / 2)) / 2`, since the HTP's own sigmoid
   is biased as Core ML's is. On the Galaxy S24 Ultra a 30.72 s chunk takes
   217 ms. Over the 1,400 recordings it changes 49 transcripts against the
   CPU's (WER `4.83%`, the CPU's own; `dlogp -0.00051`), is as far from
   float32 as the CPU's int8 (70 changed against 68, `dlogp -0.00117`
   against `-0.00165`), and gives the same tokens run to run. AliceBench
   runs at `100.9x RT` on a cool phone and `90x` on a warm one, against the
   phone's CPU's `13.8x`, 108 words in 26,985 from the CPU's. Two calls in
   flight (`ga_qnn_chunks`, each chunk's search beside the next chunk's
   call) take a quarter off a run: one at a time took 157-160 s. The slim
   file opens the same graph and gives the whole file's bytes. Graphs are
   compiled for the five chips the other models' `qnn-*` editions cover
   (`sm8650`, `sm8750`, `sm8850`, `x1e80100`, `sc8480xp`), and four have run
   on their chips: AliceBench at `131.6x` on the S25 Ultra (its CPU
   `17.4x`), `169.4x` on the X2 Elite (`34.9x`) and `77.0x` on the X Elite
   (`41.2x`), each about as far from the CPU's words as the S24 (105 to 115
   words in 26,985). `tools/qnn/CLIMB.md` (2026-12-19) has the
   measurements.
4. **Native dual-mode stateful streaming**: Unlike Parakeet and Cohere, GigaAM's
   exact same weights support causal streaming with **160 / 320 / 640 ms**
   future context (cached attention K/V + causal Conv2d / ConvNeXt / depthwise
   conv states). Spot-checked in PyTorch float32 at 640 ms on the first 20
   Russian FLEURS clips (350 words), streaming achieved **1.43% WER** (`1.14%`
   with `ё`=`е`) — matching full-context accuracy at sub-second latency.

## What a merge to `main` still needs

1. **Text language detection (`core/language.c`)**: done. All 11 CIS
   languages are told ("Language and sentences in the CIS languages"), and
   `tools/catalog.py` takes them in `models.json`. GigaAM's 21 languages
   are all ones that core knows.
2. **Sentence splitting (`core/sentences.c`)**: done, in the same section.
   The words run together at a sentence's end (`ойлайды.Бұған`) were the
   retry's, and are fixed ("A stretch heard again starts a word").
3. **NPU encoders**: Apple's Neural Engine is done (`make ANE=1`,
   `piquito-c --encoder gigaam-f3072.mlmodelc`, built by
   `tools/ane/gigaam_encoder.py`, measured by `tools/ane/gigaam_anecheck.py`;
   item 3 above). It also runs in the iOS app on an iPhone 16e, at 146x on a
   10.7-minute chapter against the CPU's 38x ("On an iPhone 16e"), and is
   the catalog's `coreml` edition (item 4). Qualcomm's Hexagon is done too
   (`make QNN=1`, `npu/qnn.c`, measured through `tools/qnn/gacheck_adb.py`;
   item 3 above): `100.9x` on AliceBench on the S24 against its CPU's
   `13.8x`, with graphs compiled for `sm8650`, `sm8750`, `sm8850`,
   `x1e80100` and `sc8480xp`, all but the S26's run on their chips; they are
   the catalog's `qnn-*` editions (item 4), which take the slim file,
   `gigaam-multilingual-v2-slim.pkf` (17.0 MB; "The slim file for the NPU
   editions"), in place of the whole 792 MB `.pkf`. Still left: the `sm8850`
   graph on an S26. (CUDA `gpu/cu_gigaam.c` and Vulkan `gpu/vk_gigaam.c` are
   complete.)
4. **Catalog (`models.json`, `core/editions.h`)**: done, with a `cpu`
   edition (the whole `.pkf`), a `coreml` edition (the slim file and
   `gigaam-f3072.mlmodelc` as `gigaam-multilingual-v2-encoder.mlmodelc.aar`,
   701.2 MB) and five `qnn-*` editions (the slim file and the chip's graph,
   `gigaam-multilingual-v2-<chip>.qnn`, 800.0 to 803.5 MB; the `sm8850` one
   compiled, not yet run on an S26, and noted so), needing 1.1.0; the files
   were uploaded to the models server on 2026-12-19. `ed_best` (core/editions.h, the rule of accuracy
   units and speed bolts) on the everyday rates of an internal set of everyday
   recordings (2026-12-20) recommends it for the 11 CIS languages it alone
   covers, on every device, and for `ru` (3.58%; Ultra 5.83%, 4 units) and
   `ro` (4.41%; Ultra 9.18%, 3 units) where it runs well: Core ML (146x on the
   16e), QNN (100.4x on the Galaxy S24 Ultra, the reference device for QNN;
   of the four chips its graphs ran on the X Elite was the slowest at 77.0x;
   tools/qnn/CLIMB.md, 2026-12-19), a GPU (51.5x
   on a Surface Pro 8's Iris Xe, below) and a computer's CPU (27.7x on the
   same Surface, the class's floor, since its swishes and gates run in the
   kernels, below). Elsewhere those get Ultra: phones that run it on their
   CPU (13.8x on the S24, below), and small computers, where neither runs
   well and Ultra is the faster. In Portuguese it has 4 units to nano's 3
   and is recommended where the 2B is slow and it is not (a 6 GB iPhone's
   Core ML, a computer's CPU). Its units: 5 in
   `de`, `fr`, `ru`, `ro` and its CIS languages, 4 in `en`, `es`, `it` and
   `pt`, 3 in `pl`. Peak RSS is `~971 MB`, so devices with >= 2 GB RAM. The
   catalog lists 20 of its 21 languages, all but Dutch (`nl`): on broadcast
   and conversational Dutch it writes parliamentary speaker labels no one
   said, real ministers' names among them ("De voorzitter:", "Minister Van
   Gennip:"; 56 of 157 broadcast clips, 39 of 70 conversational), and on
   broadcast it makes 18.52% errors against Ultra's 8.45%, last of the five
   models. An ordinary error costs a word; an invented name puts words in a
   real person's mouth, so a ranking that lists it last is not enough. These
   rates and units are GigaAM's with the retry's three fixes above (word
   starts, f498953; copies, 96ed2ef; and a word's late mark, 4df83ac: 136
   fewer errors over the set, 34,407 to 34,271, no units moved), over the
   set's recordings as they stood on 2026-12-20. The files carry their card and
   `pktito_min` 1.1.0 ("The files' metadata"), and the catalog names it
   by ai-sage, the Hugging Face organization Sber publishes it under, the
   name people find it by.
5. **Optional native streaming API**: Expose GigaAM's cached 160/320/640 ms
   Zapformer streaming mode through `pk_stream` for true sub-second live
   transcription.
