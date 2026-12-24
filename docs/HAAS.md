# Haas-ja-v1.5 on Piquito's engine

`third-intelligence/Haas-ja-v1.5` (Apache-2.0, Hugging Face commit
`47249ad0723ee1c8863f5c992325f7e83c69c6d0`) transcribes Japanese and nothing
else: Parakeet TDT's FastConformer encoder with a Kimi Delta Attention
prediction network. This page has its converter, how the engine runs it on
the CPU, GPUs (CUDA, Metal and Vulkan) and NPUs (Apple's Neural Engine and
Qualcomm's Hexagon), what int8 costs it, its accuracy and its speed.

```sh
piquito-tools haas Haas-ja-v1.5.nemo silero_vad.onnx haas-ja-v1.5.pkf
piquito-c -m haas-ja-v1.5.pkf interview.wav                # as it was said
piquito-c -m haas-ja-v1.5.pkf --clean interview.wav        # without fillers and restarts
piquito-c -m haas-ja-v1.5.pkf --srt interview.wav

# an NPU's edition: the slim file and the encoder's graph
piquito-tools slim haas-ja-v1.5.pkf haas-ja-v1.5-slim.pkf
python3 tools/ane/encoder.py Haas-ja-v1.5.nemo -o haas-ja-v1.5-encoder.mlmodelc
piquito-c -m haas-ja-v1.5-slim.pkf --encoder haas-ja-v1.5-encoder.mlmodelc interview.wav
```

## Summary

- **Accuracy**: the fewest errors in Japanese of the models measured here
  ("Accuracy"), at 28% of Cohere 2B's size.
- **Size**: 626.4 MB in int8 (1,285.4 MB in float32), and int8 costs it
  nothing that can be measured ("Int8"). An NPU's slim file is 14.1 MB beside
  its graph.
- **Speed**: about Parakeet's, whose encoder it has: 269x real time on an M4
  Pro's CPU and 479x on its Neural Engine, 17.5x on a Raspberry Pi 5 ("Speed").
- **Japanese alone**: it takes no language and writes everything it hears as
  Japanese. English speech gives nothing or katakana that is no word, where
  Cohere writes English. Silence, noise and music without words give nothing.
- **Times**: it writes a word late, which the engine takes back ("Word times").

## The model, beside Parakeet, Cohere and Qwen

| Property             | Haas-ja-v1.5 (`haas-tdt`)                               | Parakeet Ultra / v3 (`parakeet-tdt`) | Cohere Transcribe 2 (`nano` / `2B`) | Qwen3-ASR 0.6B (`qwen3-asr`) |
| -------------------- | ------------------------------------------------------- | ------------------------------------ | ----------------------------------- | ---------------------------- |
| License              | **Apache-2.0**                                          | CC-BY-4.0                            | Apache-2.0                          | Apache-2.0                   |
| Parameters (shipped) | **~611M** (25.1M Focus speaker net stripped)            | 600M                                 | 456M / 2.15B                        | 600M (+ 600M forced aligner) |
| Int8 `.pkf` size     | **626.4 MB** (**14.07 MB** slim)                        | 647.6 MB (35.2 MB slim)              | 502.0 MB / 2,224.7 MB               | 791.3 MB (+ 883 MB aligner)  |
| Languages            | Japanese (`ja`, with embedded English/ASCII)            | 25 European                          | 14 (incl. `ja`)                     | 30 (incl. `ja`)              |
| Encoder              | 24-layer FastConformer (`d = 1024`, `xscaling = 32`)    | 24-layer FastConformer (`d = 1024`)  | 24 / 48-layer FastConformer         | Audio Tower + Qwen3 LLM      |
| Frame step           | **80 ms** (`3x` stride-2 2D conv subsampling)           | 80 ms                                | 80 ms (10 ms align head)            | LLM + forced aligner         |
| Prediction / Decoder | **2-layer KDA** (`P = 640, H = 5, kh = vh = 64, W = 4`) | 2-layer LSTM (`P = 640`)             | 4 / 8-layer Transformer             | 28-layer Qwen3 causal LLM    |
| Joint & Search       | TDT (`3,072` pieces + blank + `5` durations `0..4`)     | TDT (`8,192` + blank + `0..4`)       | Autoregressive + CTC align          | Autoregressive + FA          |
| Styles               | **`verbatim`** (default) and **`--clean`** (`intended`) | `verbatim`                           | `verbatim` and `--clean`            | `verbatim`                   |

### 1. FastConformer encoder and folded `xscaling = 32`

- **Log-mel frontend**: Identical to Parakeet TDT (`16 kHz`, `128` Slaney mel
  bins, `n_fft = 512`, `win_length = 400`, `hop = 160`, `preemph = 0.97`,
  per-feature mean/std normalization with Bessel's `N - 1` variance and
  `norm_eps = 1e-5`, `dither = 0`).
- **Subsampling & `xscaling`**: Three stride-2 `3x3` 2D convolution stages
  (`256` channels, ReLU) project `[T0, 128]` to `[Te, 1024]` (`80 ms` frames).
  Unlike Parakeet (`xscaling = false`), Haas enables NeMo's `xscaling = true`,
  multiplying `sub.out`'s output by $\sqrt{d_{\text{model}}} = \sqrt{1024} = 32$
  before adding sinusoidal relative positional encodings (`att.pos` acts only on
  `pe`, not `x`). `tools/piquito_tools/haas.py` folds `* 32.0` in float64
  directly into `sub.out.w` and `sub.out.b` (`xscaling = 1` param recorded in
  the `.pkf`), so `core/encoder.c`, `gpu/cu_parakeet.c` and `gpu/vk_parakeet.c` execute the 24 Conformer layers with zero extra ops.
- **FP16 NPU stream scaling**: Because `sub.out` enters layer 0 ~32x larger than
  Parakeet's, `tools/ane/encoder.py` and `npu/qnn.c` carry the FP16 residual
  stream divided by **`16.0`** (`--scale 16.0` when `xscaling == 1`, vs `8.0`
  for Parakeet), scaling `ln_eps = 1e-5` by $1/16^2 = 3.90625 \times 10^{-8}$ so
  FP16 variance reductions never overflow `65,504` while keeping `cos > 0.99988`
  against CPU int8.

### 2. 2-layer Kimi Delta Attention (KDA) prediction network

Each emitted non-blank token $y_u$ (starting from `blank = 3072` at $u = 0$)
passes through two recurrent KDA layers (`pred_hidden = P = 640`, `H = 5` heads,
`kh = 64`, `vh = 64`, `K = V_d = 320`, `C = 2K + V_d = 960`, ShortConv window
`W = 4`):

1. **Embedding + style conditioning**:
   $$x^{(0)} = E[y_u] + \mathbb{1}_{\text{style}=\text{clean}} \cdot m_{\text{clean}}$$
   In the checkpoint, `mode_embeddings.verbatim` is exact zeros, so `verbatim`
   adds nothing and `--clean` (`PK_STYLE_CLEAN`) adds `dec.mode.clean` (`[640]`
   float32).
2. **Pre-norm & fused input projection (`dec.l{i}.in`)**:
   `tools/piquito_tools/haas.py` fuses `q_proj` (`320`), `k_proj` (`320`),
   `v_proj` (`320`), `f_A` (`64`), `g_A` (`64`), and `b_proj` (`5`) into one
   matrix `dec.l{i}.in` of `1,093` rows, zero-padded to **`1,104` rows** (a
   multiple of `PK_QR = 16`) so `PK_Q8` GEMV runs in a single pass over the
   quantized `LayerNorm(x)` vector, followed by low-rank gate projections
   `g_raw = f_B(f_0)` (`[320, 64]`) and `gate = g_B(g_0) + g_b` (`[320, 64]`).
3. **Causal depthwise ShortConv + SiLU (`W = 4`)**:
   Maintains a 3-step ring/shift state `cs` (`[960, 4]`) per layer, computing
   $\text{qkv} = \text{SiLU}(\sum_{w=0}^{3} w_{c,w}\,\text{cs}_{c,w})$ to yield
   $(q, k, v) \in \mathbb{R}^{320 \times 3}$.
4. **L2 head normalization, channel-wise decay & delta-rule state recurrence
   (`pk_k_kda_step`)**:
   For each head $h \in \{0,\dots,4\}$ with state matrix $S_h \in \mathbb{R}^{64 \times 64}$:
   $$
   \hat{q} = \frac{q_h}{\sqrt{\|q_h\|_2^2 + 10^{-12}}} \cdot 64^{-1/2}, \qquad
     \hat{k} = \frac{k_h}{\sqrt{\|k_h\|_2^2 + 10^{-12}}}
   $$
   $$
   \alpha_i = \exp\!\big(-a_h \cdot \text{softplus}(g_{\text{raw},h,i} + \text{dt\_bias}_{h,i})\big), \qquad
     \beta = \sigma(b_{\text{raw},h})
   $$
   $$
   S_h \leftarrow \text{diag}(\alpha)\,S_h, \qquad
     \delta = \beta\,(v_h - S_h^\top \hat{k}), \qquad
     S_h \leftarrow S_h + \hat{k}\,\delta^\top, \qquad
     o_h = S_h^\top \hat{q}
   $$
5. **Gated RMSNorm & output residual**:
   $$
   o_h \leftarrow \frac{o_h}{\sqrt{\frac{1}{64}\|o_h\|_2^2 + 10^{-5}}} \odot w_{\text{o\_norm}} \odot \sigma(\text{gate}_h), \qquad
     x \leftarrow x + W_o\,o
   $$
   After layer 1, `dec.norm` (`LayerNorm`, $\epsilon = 10^{-5}$) and `joint.pred`
   produce the `640`-dim prediction vector `gp`. Every transcendental in
   `pk_k_kda_step` uses `core/vmath.h` (`pk_softplusf`, `pk_expf`,
   `pk_sigmoidf` and their SIMD equivalents `v_silu`, `v_sigmoid`, `z_sigmoid`),
   guaranteeing bit-for-bit identical transcripts across every CPU ISA and
   thread count.

### 3. Why Focus mode is excluded

The upstream `.nemo` checkpoint also carries a `25.1M`-parameter target-speaker
enrollment module (`speaker_embedder.*` ECAPA-TDNN + `speaker_modulation.*` FiLM
conditioning on a separate reference WAV of the desired speaker). Piquito has no
single-speaker enrollment workflow — multi-speaker recordings are handled across
all models by Piquito's unified Sortformer/ReDimNet2 diarization pipeline
(`--speakers`). Omitting `speaker_embedder.*` and `speaker_modulation.*` saves
`~25 MB` of int8 weights and keeps `.pkf` capabilities orthogonal (`PK_STYLE_VERBATIM | PK_STYLE_CLEAN`).

### 4. Byte-fallback SentencePiece detokenizer & Japanese word grouping

- **Byte pieces (`PK_PIECE_BYTE`)**: Haas's 3,072-piece SentencePiece model
  (`unk_id = 0`, pieces `1..256` = `<0x00>..<0xFF>`, pieces `257..3071` =
  Japanese/ASCII subwords) uses byte fallback for rare kanji and symbols outside
  the inventory. `tools/piquito_tools/spm.py` parses `<0xHH>` pieces as
  `PK_PIECE_BYTE` (`type = 4`), and `core/tokens.c` decodes runs of raw bytes
  with SentencePiece C++ `DecodeUTF8` semantics — validating UTF-8 codepoint
  boundaries, rejecting surrogates/overlongs/`> U+10FFFF`, and emitting one
  `U+FFFD` (`EF BF BD`) for each byte that is part of none (`tests/tokcheck.{c,py}`:
  every piece alone and 3,000 random sequences, sentencepiece's text each time).
- **Words without spaces (`pk_token_words` in `core/tokens.c`)**: Japanese
  writes no spaces (`▁` comes mainly before Latin words and at an utterance's
  start), so a word is a token, by the rules Cohere's Japanese and Chinese
  have: the bytes of one character stay together, a closing mark goes with the
  word before it and an opening one with the word after, and a number or a
  Latin word is one word, its point inside it (`7.4`).

## Accuracy

Errors in 100 characters, each set's recordings through `piquito-c --cpu` and
int8 files, Cohere and Qwen told the language. _plain_ counts every character
but punctuation, case, width and fillers (えー, あのー); _words_ is jacer's
"flex" (github.com/third-intelligence/jacer), which also evens out how a
number is written and does not count kanji against kana of the same word.

| Model                       |   Disk MB | Everyday, plain | Everyday, words | FLEURS dev, plain | FLEURS dev, words |
| --------------------------- | --------: | --------------: | --------------: | ----------------: | ----------------: |
| **Haas-ja-v1.5**            | **626.4** |       **10.13** |        **8.61** |              2.83 |              1.84 |
| Haas-ja-v1.5, `--clean`     |     626.4 |           10.38 |            8.85 |              2.74 |              1.73 |
| Cohere Transcribe 2 (2B)    |   2,224.7 |           11.93 |           10.14 |          **1.57** |          **1.09** |
| Cohere Transcribe 2 nano    |     502.0 |           12.58 |           10.76 |              2.99 |              2.09 |
| Qwen3-ASR 0.6B, its aligner |   1,674.3 |           15.68 |           13.70 |              8.37 |              7.37 |

"Everyday" is an internal set of everyday recordings, 4.9 hours. Over it Haas
makes 1.80 fewer errors in 100 than the 2B (95% of 2,000 paired draws: 3.19
to 0.76 fewer) and 2.45 fewer than nano (3.58 to 1.69). Part of the lead over
the 2B is two recordings where the 2B repeats a syllable for hundreds of
characters. The 2B is ahead on read speech, and on formal speech whose
reference is edited Haas needs `--clean` to equal it.

Its makers say version 1.0, whose encoder this one keeps, was trained on
ReazonSpeech, Common Voice 26, YODAS and recordings of their own; they say
nothing of 1.5's. A lead on Common Voice is not evidence.

## Word times

Haas writes a token one to four of its 80 ms frames after the sound. The
delay is the weights' own and not the port's: 99.0% of the 7,185 words the
engine writes over FLEURS dev start on a frame at which the makers' PyTorch
code writes a token, and that code gives no times to correct.

Two of its training settings, which the checkpoint carries, allow it. One set
of weights was trained to transcribe whole recordings and to stream, there
with 0, 1, 3, 7 or 13 frames heard past the ones it writes (`unified.rights`);
and TDT's loss counts every alignment that writes the words, with nothing
against a late one (`fastemit_lambda: 0.0`). A token written a frame or two
late has heard more of its sound, which streaming rewards, and the same
weights write late when they have the whole recording too. That is the likely
cause and not a proven one: a training run without the short contexts would
show it.

How late, from the first word after each pause against the sound itself
(`tools/wordtimes.py`; the median, and the middle half):

| Recordings    | Pauses | As the model writes them | Two frames taken back |
| ------------- | -----: | -----------------------: | --------------------: |
| Talk          |    458 |    +140 ms (+60 to +220) |   +20 ms (-40 to +90) |
| News          |    274 |    +150 ms (+73 to +240) |   +20 ms (-30 to +90) |
| Formal speech |    822 |    +140 ms (+70 to +200) |   +10 ms (-40 to +60) |
| FLEURS, read  |    175 |   +240 ms (+180 to +300) |  +80 ms (+30 to +150) |

Cohere's words are 14 to 20 ms before the sound by the same measure, and
Parakeet Ultra's, in English, 29 ms. Late by this much, a player lit the word
after the one being said, and one that played from a line's start had cut the
line's first sound.

So the file says how many frames its tokens come late (`late_frames`, 2) and
`core/decoder.c` takes them back. It is a mean and not a cure: words still
differ from Cohere 2B's by 80 ms in the middle and 160 ms at the 90th
percentile. A line fitted to each token's duration and the gaps beside it
brings those to 63 and 154 ms, too little to be worth its parts. Other
weights need their own number, 0 where they are on time.

The retry and the cuts between chunks read the same times, so they too look
for dropped speech where it is. `tests/haascheck run` prints the corrected
frames; its `score` takes the frames of the run it is given.

## Stretches joined

A recording longer than a chunk is joined from several runs, and speech that
gave no words is heard again (AGENT_NOTES.md, "Transcribing a recording").
Two things in that are Japanese's own:

- A run opens with `▁`, which became a space inside a sentence where the run
  went into one ("です。 次の"): 17 in an hour of talk. Between two characters
  written without spaces it is left out of the joined text. A single run's
  text keeps it, as sentencepiece's does.
- 。 、 ？ and ！ are marks to `core/transcribe.c`, as `.` `,` `?` and `!` are.
  As letters they made "です。" and "です" two words at a cut, and a pause after
  a sentence was held to the rule for one inside it, which asks for 2 s of
  speech and not 1 s before it listens again.

With the times above, over the internal set: errors in 100 are as they were or
fewer in every part but one, which has 0.01 more, and no text has a space
inside a sentence. Cohere nano's transcripts of 670 Japanese, 150 Chinese and
120 Arabic recordings do not change by a character.

## Int8

The formats were compared before the choice, when a `.pkf` could still hold the
prediction network and the joint in float32 or in two int8 planes; it holds one
plane now. Measured against PyTorch float32 `RefModel` (`dither = 0`) replaying float32's
exact `(frame, token, duration)` greedy trace through C11 `tests/haascheck` to
compute paired per-decision $\Delta \log p$ (`dlogp`), paired $t$-statistic, TDT
argmax flip rate, and `jacer` CER (`strict / flex / kana`) over **440
recordings** (`100.3` minutes, **`31,200` TDT decisions**):

### FLEURS `ja` dev (`verbatim`, 190 recordings, 40.1 min, 11,375 TDT decisions)

| Candidate                                           | Size (MB) |        `dlogp` |        `t` |                 TDT Flips |        Changed |      vs f32 |    `strict` |      `flex` |      `kana` |        Speed |
| --------------------------------------------------- | --------: | -------------: | ---------: | ------------------------: | -------------: | ----------: | ----------: | ----------: | ----------: | -----------: |
| PyTorch float32 (`RefModel`)                        |    1285.4 |      `0.00000` |      `0.0` |              `0 / 11,375` |      `0 / 190` |     `0.00%` |     `2.02%` |     `1.72%` |     `1.24%` |            — |
| `f32-kj` (float32 KDA + joint, int8 enc)            |     641.2 |     `+0.00004` |     `+0.5` |     `27 / 11,375 (0.24%)` |      `4 / 190` |     `0.12%` |     `2.07%` |     `1.79%` |     `1.29%` |     `146.8x` |
| `f32-kda` (float32 KDA, int8 enc + joint)           |     632.1 |     `+0.00006` |     `+0.4` |     `76 / 11,375 (0.67%)` |     `16 / 190` |     `0.21%` |     `2.07%` |     `1.79%` |     `1.28%` |     `159.9x` |
| `2-kda` (2-plane int8 KDA, 1-plane enc + joint)     |     628.4 |     `-0.00014` |     `-0.8` |     `79 / 11,375 (0.69%)` |     `15 / 190` |     `0.21%` |     `2.15%` |     `1.85%` |     `1.30%` |     `169.1x` |
| **`haas-ja-v1.5.pkf` (pure 1-plane int8, shipped)** | **626.4** | **`-0.00006`** | **`-0.4`** | **`79 / 11,375 (0.69%)`** | **`16 / 190`** | **`0.27%`** | **`2.14%`** | **`1.86%`** | **`1.30%`** | **`170.0x`** |
| `haas-ja-v1.5.pkf:fast` (`--fast`, `qb = 64`)       |     626.4 |     `-0.00001` |     `-0.1` |     `77 / 11,375 (0.68%)` |     `15 / 190` |     `0.23%` |     `2.13%` |     `1.85%` |     `1.26%` |     `174.8x` |
| **Core ML ANE (`slim` 14.1 MB + `.mlmodelc`)**      | **621.5** | **`-0.00011`** | **`-0.7`** | **`68 / 11,375 (0.60%)`** | **`12 / 190`** | **`0.19%`** | **`2.02%`** | **`1.74%`** | **`1.24%`** | **`212.1x`** |
| **Metal 4 NAX (`--gpu`, `W8A16-BF16`, M5 Ultra)**   | **626.4** | **`-0.00017`** | **`-1.2`** | **`79 / 11,375 (0.69%)`** | **`14 / 190`** | **`0.28%`** | **`2.18%`** | **`1.88%`** | **`1.28%`** | **`574.3x`** |

### Formal speech (`--clean`, 250 recordings, 60.2 min, 19,825 TDT decisions)

| Candidate                                           | Size (MB) |        `dlogp` |        `t` |                  TDT Flips |        Changed |      vs f32 |    `strict` |      `flex` |      `kana` |        Speed |
| --------------------------------------------------- | --------: | -------------: | ---------: | -------------------------: | -------------: | ----------: | ----------: | ----------: | ----------: | -----------: |
| PyTorch float32 (`RefModel`)                        |    1285.4 |      `0.00000` |      `0.0` |               `0 / 19,825` |      `0 / 250` |     `0.00%` |     `5.43%` |     `4.18%` |     `3.38%` |            — |
| `f32-kj` (float32 KDA + joint, int8 enc)            |     641.2 |     `+0.00009` |     `+1.7` |      `61 / 19,825 (0.31%)` |     `12 / 250` |     `0.05%` |     `5.42%` |     `4.17%` |     `3.37%` |     `145.5x` |
| `f32-kda` (float32 KDA, int8 enc + joint)           |     632.1 |     `+0.00012` |     `+0.9` |     `185 / 19,825 (0.93%)` |     `34 / 250` |     `0.20%` |     `5.38%` |     `4.15%` |     `3.35%` |     `159.8x` |
| `2-kda` (2-plane int8 KDA, 1-plane enc + joint)     |     628.4 |     `-0.00001` |     `-0.1` |     `179 / 19,825 (0.90%)` |     `37 / 250` |     `0.23%` |     `5.39%` |     `4.14%` |     `3.35%` |     `171.2x` |
| **`haas-ja-v1.5.pkf` (pure 1-plane int8, shipped)** | **626.4** | **`+0.00014`** | **`+1.0`** | **`175 / 19,825 (0.88%)`** | **`34 / 250`** | **`0.19%`** | **`5.37%`** | **`4.14%`** | **`3.35%`** | **`174.2x`** |
| `haas-ja-v1.5.pkf:fast` (`--fast`, `qb = 64`)       |     626.4 |     `+0.00026` |     `+1.9` |     `170 / 19,825 (0.86%)` |     `38 / 250` |     `0.22%` |     `5.39%` |     `4.15%` |     `3.36%` |     `193.6x` |
| **Core ML ANE (`slim` 14.1 MB + `.mlmodelc`)**      | **621.5** | **`+0.00014`** | **`+1.0`** | **`165 / 19,825 (0.83%)`** | **`36 / 250`** | **`0.24%`** | **`5.38%`** | **`4.15%`** | **`3.37%`** | **`235.0x`** |
| **Metal 4 NAX (`--gpu`, `W8A16-BF16`, M5 Ultra)**   | **626.4** | **`+0.00002`** | **`+0.2`** | **`167 / 19,825 (0.84%)`** | **`38 / 250`** | **`0.24%`** | **`5.43%`** | **`4.18%`** | **`3.39%`** | **`604.1x`** |

**Finding**: Every candidate has $|t| < 2.0$ and $|\text{dlogp}| \le 0.00026$ per
decision. Keeping `dec.embed`, `dec.mode.clean`, ShortConv taps, `a`, `dt_bias`,
`o_norm`, and LayerNorm vectors in float32 while quantizing all Conformer, KDA
(`in`, `f1`, `g1`, `o_proj`), and joint matrices to 1-plane `PK_Q8` loses zero
accuracy, avoids 2-plane GEMV overhead, and works seamlessly with `--fast`
(`qb = 64`) and both NPUs.

## Speed

### End-to-end throughput (`piquito-c bench`, best of 5 unless noted)

`ja_bench60.wav` is 60.0 s of Japanese speech (`3` chunks, `312` tokens);
`ja_long600.wav` is 600.0 s (`10.0` min, `23` chunks, `~3,006` tokens).

The JSON digests in this table and in the CLIMB files are of documents with the
model's own times, before `late_frames`; a document made now has others, the
same on every machine.

| Board                                    | Accelerator / Backend                               | `ja_bench60.wav` (60 s) |                            `ja_long600.wav` (600 s) |           Accel vs CPU | Parity / Verification                                                            |
| ---------------------------------------- | --------------------------------------------------- | ----------------------: | --------------------------------------------------: | ---------------------: | -------------------------------------------------------------------------------- |
| **DGX Spark GB10** (`sm_121`)            | **CUDA `tier1-q8-tc`** (`B=4` CUDA Graph)           |  **0.051 s (1,175.8x)** |                         **0.61 s (978.1x, w/ VAD)** |      **5.14x / 4.30x** | `cos 0.999960–0.999966`, `cucheck` 228/228                                       |
| **DGX Spark GB10**                       | **Vulkan `tier1-w8a16`** (`coop_matrix`, `B=4`)     |    **0.081 s (743.1x)** |                                                   — |              **3.25x** | `cos 0.999944–0.999953`, `vkcheck` 196/196                                       |
| **DGX Spark GB10** (20c Grace)           | CPU `neon-sve` (10 X925s picked)                    |        0.262 s (228.8x) |                             2.64 s (227.3x, w/ VAD) |                  1.00x | `kcheck` 3,502/3,502 `ref`'s bits                                                |
| **Intel Arc Pro B50** (`xeb50`, BMG G21) | **Vulkan `tier2-q8` (`xmx, exact`, `auto`, `B=4`)** |    **0.111 s (539.8x)** | **1.027 s (584.4x)** (`--gpu`: **1.013 s, 592.1x**) | **7.06x / 8.24–8.35x** | `cos 0.999954–0.999965`, `vkcheck` 197/197, JSON `8356ef01b62ce870` == CPU `ref` |
| **Core i9-10850K** (`xeb50`, 10c)        | CPU `avx2` (10 threads)                             |         0.784 s (76.5x) |                                     8.462 s (70.9x) |                  1.00x | `kcheck` 3,502/3,502 `ref`'s bits, JSON `8356ef01b62ce870`                       |
| **Mac Studio M5 Ultra** (`Apple10 NAX`)  | **Metal 4 `tier1-w8-bf16`** (`auto`, `B=4`)         |  **0.033 s (1,836.9x)** |                              **0.195 s (3,080.5x)** |      **3.57x / 4.64x** | `cos 0.999951–0.999961`, `mtlcheck` 215/215, 440-clip `quantcheck`               |
| **Mac Studio M5 Ultra** (2 ANEs)         | **Core ML `ANE=1`** (`INFLIGHT=2`, `14.1 MB` slim)  |    **0.101 s (594.7x)** |                                **0.623 s (963.1x)** |      **1.16x / 1.45x** | Whole == slim == M4 Pro ANE byte-exact                                           |
| **Mac Studio M5 Ultra** (36c)            | CPU `neon-sme` (36 threads)                         |        0.117 s (514.1x) |                                    0.903 s (664.1x) |                  1.00x | Raw JSON `8356ef01b62ce870` (`ref`'s bits)                                       |
| **Mac mini Base M6** (`Apple11 NAX`)     | **Metal 4 `tier1-w8-bf16`** (`auto`, `B=4`)         |    **0.089 s (671.7x)** |                                **0.934 s (642.7x)** |      **3.17x / 3.01x** | `cos 0.999951–0.999961`, `mtlcheck` 215/215, byte-exact to M5 Ultra              |
| **Mac mini Base M6** (12c)               | CPU `neon-sme` (12 threads)                         |        0.284 s (211.6x) |                                    2.807 s (213.7x) |                  1.00x | `ref`'s bits                                                                     |
| **Mac mini M4 Pro** (1 ANE)              | **Core ML `ANE=1`** (`INFLIGHT=2`, `14.1 MB` slim)  |    **0.164 s (366.3x)** |                                **1.254 s (478.6x)** |      **1.44x / 1.78x** | `cos 0.999943–0.999959`, 440-clip `quantcheck`                                   |
| **Mac mini M4 Pro** (12c)                | CPU `neon-sme` (12 threads)                         |        0.236 s (254.6x) |                                    2.230 s (269.0x) |                  1.00x | `kcheck` 3,991/3,991 `ref`'s bits                                                |
| **Snapdragon X2 Elite** (`X2E-84-100`)   | **Hexagon V81 `QNN=1`** (`14.1 MB` slim + `.qnn`)   |    **0.246 s (243.6x)** |                                **1.903 s (315.3x)** |      **1.52x / 2.87x** | `cos 0.999879–0.999897`, whole == slim == V73                                    |
| **Snapdragon X2 Elite** (12c Oryon v3)   | CPU `neon-i8mm` / `neon-sve` (12 threads)           |        0.375 s (160.1x) |                                    5.467 s (109.7x) |                  1.00x | `kcheck` 3,502/3,502 `ref`'s bits                                                |
| **Snapdragon X Elite** (`X1E-78-100`)    | **Hexagon V73 `QNN=1`** (`14.1 MB` slim + `.qnn`)   |        0.501 s (119.8x) |                                **3.846 s (156.0x)** |      0.76x / **1.03x** | `cos 0.999881–0.999890`, byte-exact to V81                                       |
| **Snapdragon X Elite** (12c Oryon v1)    | CPU `neon-i8mm` (12 threads)                        |        0.382 s (157.2x) |                                    3.952 s (151.8x) |                  1.00x | `kcheck` 3,502/3,502 `ref`'s bits                                                |
| **Core i9-12900HK** (`Iris Xe`)          | **Vulkan `tier2-q8`** (`dot4x8`, `auto`, `B=1`)     |    **0.537 s (111.8x)** |                                                   — |              **1.40x** | `cos 0.999954–0.999965`, `vkcheck` 164/164                                       |
| **Core i9-12900HK** (6P + 8E)            | CPU `avx2-vnni` (14 threads; `avx2`: 43.7x)         |         0.754 s (79.6x) |                                                   — |                  1.00x | `kcheck` 3,502/3,502 `ref`'s bits                                                |
| **Raspberry Pi 5** (4x Cortex-A76)       | CPU `neon-dp-a76` (4 threads)                       |         3.432 s (17.5x) |                                                   — |                  1.00x | `kcheck` 3,502/3,502 `ref`'s bits                                                |

### On phones, laptops and a Pi, by the file 1.2.0 ships (2026-12-22)

`ja_long600.wav`, best of five (the iPhone: the median of three runs in the
app), the CPU's transcript the same bytes on all of them and on the M4 Pro:

| Device                          | CPU    | NPU or GPU         | Characters of 3,938 from the CPU's |
| ------------------------------- | ------ | ------------------ | ---------------------------------- |
| Mac Studio M5 Ultra (Apple10)   | 654.0x | 3,080.5x (Metal 4) | 2                                  |
| Mac mini Base M6 (Apple11)      | 213.7x | 642.7x (Metal 4)   | 2                                  |
| Galaxy S24 Ultra (SM8650)       | 35.1x  | 200.0x (NPU)       | 9                                  |
| Galaxy S25 Ultra (SM8750)       | 52.9x  | 269.4x (NPU)       | 7                                  |
| iPhone 16e (A18)                | -      | 362.0x (NPU)       | 0                                  |
| Snapdragon X2 Elite (Windows)   | 113.0x | 319.5x (NPU)       | 10                                 |
| Snapdragon X Elite (Windows)    | 149.5x | 154.8x (NPU)       | 7                                  |
| Surface Pro 8 (i7-1185G7, Iris) | 65.5x  | 100.4x (Vulkan)    | 9                                  |
| Raspberry Pi 5 (Cortex-A76)     | 17.6x  | none               |                                    |

The five QNN graphs were compiled on the 9950X from that file (QAIRT
2.51.0.260929, 51 to 95 s and 4.4 to 4.6 GB each). `tools/qnn/check.wav` is
English, which Haas writes as letters that make no word; each graph writes
its own the same way every time, so the text still tells a graph that runs
right from one that does not. The S26's graph was run on the X2 Elite, whose
Hexagon is the same V81, and writes what the X2's own does.

### Hill-climb summary (kept and rejected)

1. **Vectorized `pk_k_kda_step` in NEON (`backend/neon/kernels.c` — KEPT,
   `backend/neon-dp/CLIMB.md`)**: 4-channel `vld4q_f32`/`vst4q_f32` `W = 4`
   ShortConv + `v_silu`, 16-lane unfused squared norms, and 32-column
   (`8 x float32x4_t`) register-resident `ks` / `delta` / `oh` state strips
   (22 of 32 NEON registers live, zero stack traffic). Bit-exact (`ref`'s bits)
   across M4 Pro, M5 Ultra, GB10, X2 Elite, X Elite, and Pi 5; **`4.30–4.53x`**
   faster on GB10 (`33.5 → 7.4 us/step`), **`2.04x`** on M4 Pro (`11.8 →
5.8 us/step`), **`1.79x`** on Pi 5 (`57.8 → 32.3 us/step`).
2. **Vectorized `pk_k_kda_step` in AVX2 & AVX-512 (`backend/avx2/kernels.c` —
   KEPT, `backend/avx2/CLIMB.md`)**: Hardware `-mfma` ShortConv + `k_silu`,
   64-column (`4 x __m512`) AVX-512 path and 32-column (`4 x __m256`) AVX2
   path, eliminating ~192,000 `pk_fmaf_soft` calls per emitted token on baseline
   x86-64. Bit-exact on `avx2` and `avx2-vnni`; **`12.25x` faster** on
   i9-12900HK (`114.86 → 9.38 us/step`).
3. **Overlapped `B = 4` GPU Conformer + 4-worker parallel CPU KDA decoding
   (`core/asr.c`, `gpu/cu_parakeet.c`, `gpu/vk_parakeet.c` — KEPT,
   `gpu/CLIMB.md`)**: On GB10 CUDA, a `B = 4` CUDA Graph Conformer batch takes
   `67.23–67.61 ms` (`16.81 ms/chunk`) while 4 CPU workers decode all 4 chunks'
   KDA-TDT steps in `~18–22 ms` in parallel — **100% hidden** behind the next
   GPU batch (`978.1x RT` on 10-minute Japanese audio including Silero VAD).
4. **1-warp `BQ = 16 x BK = 16` TF32 `rel_attn_tf32_dk128` on CUDA
   (`gpu/cuda/gemm_q8_mma.cu` — REJECTED & REVERTED, `gpu/CLIMB.md`)**: Built
   and verified (`cucheck` 229/229 ok), but interleaved ABBA benchmarking on
   GB10 showed existing 4-warp `BQ = 32 x BK = 32` full-FP32 `rel_attn`
   (`enc_attn.cu`) was **10% faster** (`0.051 s` vs `0.057 s` on `ja_bench60`,
   `67.2 ms` vs `71.3–74.6 ms` per `B = 4` batch) because `BQ = 32` halves `K/V`
   L2 memory traffic per query on `T3 <= 384` Conformer chunks while keeping
   higher cosine parity (`0.999966` vs `0.999912`). Reverted cleanly.
