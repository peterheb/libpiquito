# Qwen3-ASR in libpiquito: an experiment

libpiquito runs Qwen3-ASR 0.6B and 1.7B, and Qwen3-ForcedAligner 0.6B, on
its own weights, kernels, VAD and thread pool, in C, for Chinese. The models
are not in the catalog (models.json): nothing offers or downloads them, and
their files are converted by hand, as below. Its reference is transformers' float32 run of Qwen's model, since NeMo
does not hold this model, and only the tiny models are in `make check-qwen`.

## Running it

```sh
# the checkpoints' weights, tokenizer and Silero's VAD into one file each
tools/piquito-tools qwen models/src/Qwen3-ASR-0.6B silero_vad.onnx models/qwen3-asr-0.6b.pkf
tools/piquito-tools qwen models/src/Qwen3-ForcedAligner-0.6B silero_vad.onnx models/qwen3-fa-0.6b.pkf

./piquito-c -m models/qwen3-asr-0.6b.pkf --language zh talk.wav
./piquito-c -m models/qwen3-asr-0.6b.pkf --json talk.wav     # words and their times
./piquito-c -m models/qwen3-asr-0.6b.pkf --no-align talk.wav # the text alone
./piquito-c -m models/qwen3-asr-0.6b.pkf --speakers talk.wav # who said what
./piquito-c bench -m models/qwen3-asr-0.6b.pkf talk.wav

make check-qwen        # the tiny models: numerics, corrupt files, piquito-c end to end; ASan, UBSan
```

A file converted before the merge into 1.0 keeps its merges at tensor
type 3, which 1.0's files give bfloat16, and is refused ("tensor
tok.merges: type 3"): convert it again, and the merges are type 4.

A transcript takes the aligner unasked: `qwen3-fa-0.6b.pkf` beside the model,
or in `models/`, or the file `--align` names. Its words' times are what a
transcript's words, captions and speakers are built from, as Parakeet's
tokens' are, so running without it is the exception, `--no-align`.

`tools/qwen_golden.py` dumps transformers' run of a recording for
`tests/qwencheck model.pkf dir`, `tools/qwen_batch.py` and
`tools/qwen_quantcheck.py` compare a corpus against float32, and
`tests/qwentok.py` holds the tokenizer to transformers'.

## In pk_asr

A Qwen recognizer is a `pk_asr` like any other (`pk_asr_new`), and the
forced aligner is given to it (`pk_asr_use_aligner`; `pk_model_caps` says
`word_times` 2 for the one and `PK_TASK_ALIGN` for the other). So its
transcripts, sentences, captions, speakers, `--stream` and the piquito/1
JSON (`"times": {"from": "aligner"}`) are the code Parakeet's and Cohere's are. What the engine hands the
transcriber for a chunk is tokens in 10 ms steps (core/qwen.h,
`qw_chunk`):

- The tokens are the text's own, the tokenizer's of what Qwen's cleaning
  left (`pk_qwen_parse`), not the ids the decoder wrote: those begin with
  "language X<asr_text>" and may hold a loop the cleaning takes out, and
  the aligner's words are words of the cleaned text.
- A token has the time of the aligner's word it begins in, to the end of
  the last word it runs into; a word is the tokens that begin in it. Text
  written without spaces has a token of two or three characters where the
  aligner has a word a character, so a word there is a token's characters
  ("报告", "伊拉克"), and a token of marks across two words joins them
  ("称：“没有人").
- The chunk's speech is Silero's over the chunk alone, where the path
  this replaced had Silero's over the whole recording: a chunk with none
  is no tokens, and the words are fitted to it ("Word times").
- A language is told by its code (`--language zh`; core/qwen.c, `QW_LANG`,
  has Qwen's name for each), and a file's `languages` are codes.
- The cut is libpiquito's (`pk_asr_transcribe`'s), not the one the path it
  replaced made of the same Silero segments.

Against the path it replaced (a build of e6c452f with its own files), the
0.6B model and aligner, on the 9950X, 2026-12-08:

| recordings                                                          | text                 | words' times                                     |
| ------------------------------------------------------------------- | -------------------- | ------------------------------------------------ |
| 30 FLEURS Mandarin, 20 LibriSpeech (a chunk)                        | the same, 50         | 1097 words, every one equal                      |
| long40, 40 of 1.4 to 5.3 min, 23,874 words                          | WER 2.27%, was 2.23% | equal where the cut is: 3 of 8 files, 1007 words |
| FLEURS Mandarin end to end, 17 of 1.5 to 5.9 min, 14,729 characters | CER 7.85%, was 7.81% |                                                  |
| 19 min of instrumental music, 7 files                               | 0 words, was 0       |                                                  |

long40's 0.04 points are the cut's: the files whose chunks are the same
have the same text and times. The Mandarin files are FLEURS's 409 dev
recordings, 25 a file with 0.5 s of silence between; Cohere nano, told
the language, has 8.43% on them.

The 1.7B model in pk_asr with the 0.6B aligner, the same sets on the
9950X, 2026-12-08 (2048.7 MB as int8; no run of the branch's own path to
set it against):

| set                                 | 1.7B  | 0.6B  | Cohere nano |
| ----------------------------------- | ----- | ----- | ----------- |
| long40, WER                         | 1.80% | 2.27% | 1.90%       |
| FLEURS Mandarin end to end, CER     | 7.50% | 7.85% | 8.43%       |
| 19 min of instrumental music, words | 0     | 0     | 0           |

tests/data/test.wav (60 s), 1.7B, and the document the same bytes on the
three boards:

| board                  | piquito-c with the aligner, the files' load in it          | `piquito-c bench --no-align` |
| ---------------------- | ---------------------------------------------------------- | ---------------------------- |
| 9950X, 16 threads      | 6.2 s                                                      | 5.25 s                       |
| 12900HK, its 6 P cores | 11.4 s                                                     | 9.23 s                       |
| Pi 5, 4 threads        | 44.7 s (83.5 the first time, the files read from the card) | 36.7 s                       |

The Pi 5's 4 GB hold the two files, 2.9 GB, with nothing else running.

The Pi 5 (neon-dp-a76) writes the 9950X's (avx512-vnni) `--json` document
byte for byte for tests/data/test.wav (60 s, three chunks) and a FLEURS
Mandarin recording, the aligner's times in them, and passes `make
check-c` and `make check-qwen`. The 60 s recording, 0.6B, the same day:

| board                           | piquito-c with the aligner, the files' load in it | `piquito-c bench --no-align` |
| ------------------------------- | ------------------------------------------------- | ---------------------------- |
| 9950X, 16 threads               | 3.05 s                                            | 2.19 s                       |
| 12900HK, its 6 P cores          | 5.8 s                                             | 3.71 s                       |
| M4 Pro, its 8 performance cores | 2.19 to 2.30 s (3.78 s the first, cold)           | 1.24 s                       |
| Pi 5, 4 threads                 | 22.7 s                                            | 14.6 s                       |

The 12900HK and the M4 Pro (neon-sme) write the same document, the
M4 Pro's with the aligner's times too (2026-12-08, four runs, the
machine in use). Its count is
pk_os_cores_but_slowest's: on all fourteen cores the bench is 4.19 to
4.36 s (backend/avx2/CLIMB.md, 2026-12-08).

## What was measured

The figures below were measured on this branch's own erf (Norbert Juffa's, in
core/vmath.h then), before it moved onto main at be9c1f0. Main has an erf of
its own for the diarizer's GELU, 0.90 ulp at most over [-8, 8], and a GELU
kernel vectorized to ref's bits (`pk_k_gelu`), and Qwen's encoder now uses
both. That changes transcripts, and only that does: with Juffa's erf back on
`backend/ref`, all 16 changed 0.6B recordings come back. M4 Pro, int8, the
recordings changed and the error rate, Juffa's erf then main's:

| Model | Set                  | Changed | Distance | CER %       | WER %       |
| ----- | -------------------- | ------- | -------- | ----------- | ----------- |
| 0.6B  | LibriSpeech, 200     | 9       | 13       | 0.74 → 0.74 | 2.60 → 2.65 |
| 0.6B  | FLEURS Mandarin, 120 | 7       | 8        | 8.01 → 8.19 | n/a         |
| 1.7B  | LibriSpeech, 200     | 6       | 9        | 0.52 → 0.54 | 2.18 → 2.20 |
| 1.7B  | FLEURS Mandarin, 120 | 10      | 8        | 7.30 → 7.37 | n/a         |

Most of the changes are a comma. With the aligner on the 301 s recording, one
chunk's text of 10 loses a comma, and its 805 words are the same words, two
of them at other times. Whether float32 on main's erf still gives all of
transformers' transcripts (below) has not been measured again.

M4 Pro, 12 threads, neon-dp, the machine in use. FLEURS `cmn_hans_cn` dev, 120
clips, 1363.7 s. The error rate is on this subset with `tools/qwen_quantcheck.py`'s
normalization, which does not map Traditional to Simplified, so it does not
compare with Qwen's published Fleurs-zh figure.

| Model     | Size    | Changed against float32 | Distance | CER float32 | CER int8 | Tokens/s | x real time, one by one |
| --------- | ------- | ----------------------- | -------- | ----------- | -------- | -------- | ----------------------- |
| 0.6B int8 | 791 MB  | 8 of 120                | 14       | 7.91%       | 8.01%    | 115      | 29.1                    |
| 1.7B int8 | 2049 MB | 14 of 120               | 15       | 7.02%       | 7.30%    | 77       | 16.8                    |

The 0.6B built all in float32 (3291 MB) gives all 120 of transformers'
transcripts, so what int8 changes is int8's and not the port's. It runs at 14.3x;
transformers' float32 on the same clips ran at 10.9x.

Each class of weights alone in float32, 0.6B, same clips:

| float32         | Changed | Distance | CER % | x real time |
| --------------- | ------- | -------- | ----- | ----------- |
| none            | 8       | 14       | 8.01  | 29.1        |
| subsampling     | 11      | 17       | 8.03  | 27.3        |
| encoder         | 7       | 6        | 7.82  | 26.8        |
| decoder q, k, v | 6       | 15       | 8.12  | 26.0        |
| attention out   | 7       | 16       | 8.05  | 27.1        |
| decoder MLP     | 4       | 2        | 7.87  | 21.1        |
| output head     | 7       | 16       | 8.01  | 26.4        |

These differences are a few characters in 4372, so they say where to look next,
not what to ship.

A 301 s recording of 27 of those clips with 0.75 s of silence between them, cut
by Silero: 0.6B 35.9x and 10.55%, 1.7B 20.8x and 10.32%, against 10.21% and 9.29%
for the same clips one by one. `piquito-c bench`, best of 3, on 29.5 s: 41.3x and
24.3x. With the aligner, 0.6B peaks at a 1.23 GB footprint over the mapped
weights. The aligner's words on that recording: 805, times monotone; two of
them start 2 to 3 s into a silence between clips, which "Word times" below
fits.

A recording is read a stretch at a time, as Parakeet's is (`pk_audio`): Silero's
run of frames, then each chunk into one buffer. The decoder's key and value
cache, 229 KB a token for 0.6B, is sized once for the longest chunk: about 1060
tokens at 30 s (its audio, the prompt and 20 a second it may generate), 240 MB.
Grown chunk by chunk instead, what it grew out of stayed in the footprint. That
recording repeated, 0.6B, 8 threads, peak footprint:

| Length     | Read whole, cache grown | Stretches, cache grown | Stretches, cache once |
| ---------- | ----------------------- | ---------------------- | --------------------- |
| 5 minutes  | 808 MB                  | 798 MB                 | 364 MB                |
| 30 minutes |                         | 799 MB                 | 364 MB                |
| 1 hour     | 1048 MB                 | 924 MB                 | 365 MB                |
| 2 hours    |                         | 827 MB                 | 363 MB                |

The transcripts, and the aligner's JSON at 16 and 48 kHz, are the same bits
every way. A 10 s clip peaks at 156 MB. That is macOS's footprint, which keeps
what was freed; glibc hands it back, so on Linux reserving once costs a little
instead: on a Pi 3B+, the 5 minutes peaked at 234 MB of anonymous memory with
the cache grown and 253 MB with it reserved.

On that Pi 3B+ (4 threads, `neon`, gcc 14.2) 0.6B runs, at 0.46x real time:
the 5 minutes in 10 min 51 s, the same transcript as the M4 Pro's. The 755 MB of
weights and 253 MB besides do not fit its 905 MB, so 634 MB of the weights stay
resident and the rest is read again from the card, 245,000 times, and the four
cores are busy 292% of 400. Without paging the 1881 s of CPU it took would still
be 0.64x on four cores. Parakeet v2 transcribes an hour there in 61 minutes.

On a Pi 5 (4 GB, 4 threads, `neon-dp-a76`, gcc 14.2) everything fits, and
every transcript, and the aligner's JSON, is the M4 Pro's byte for byte. The
same 301 s, weights in the page cache:

| Model            | Wall    | x real time | Anonymous peak | Mapped |
| ---------------- | ------- | ----------- | -------------- | ------ |
| Parakeet v2      | 25.6 s  | 11.8        | 51 MB          | 597 MB |
| 0.6B int8        | 62.6 s  | 4.8         | 306 MB         | 756 MB |
| 0.6B and aligner | 107.8 s | 2.8         | 556 MB         | 1.5 GB |
| 1.7B int8        | 152.2 s | 2.0         | 327 MB         | 2.0 GB |

`piquito-c bench` on 29.5 s, best of 3: 0.6B 5.6x (encoder 1.24 s, prefill
1.40 s, 43 tokens at 16.2 a second), 1.7B 2.4x (1.57, 3.83, 6.3 a second).
Generating is the bandwidth again: 581 MB and 1.67 GB read a token. Parakeet v3 holds 106 MB on the same
recording: a transducer carries a state of fixed size from token to token, and
this decoder the keys and values of every token in the chunk. The aligner's
cache is still grown chunk by chunk, as its prompt holds the transcript's words.

On a 44.6 s recording, 0.6B with the aligner, `backend/ref` under ASan and UBSan
ran clean and wrote the same JSON, byte for byte, as neon-dp.

## Word times

The aligner times each word on an 80 ms grid, after `qw_fix_times` makes them
monotone as upstream's `_fix_timestamps` does. Against Silero's speech, with
0.2 s of slack for its edges and the grid (the farthest a word in speech
started outside it was 0.14 s), the aligner's times as it gives them:

| Recordings               | Words | No length | Start in a silence | End in a silence past its speech | Longest |
| ------------------------ | ----- | --------- | ------------------ | -------------------------------- | ------- |
| 301 s Mandarin, 27 clips | 805   | 5         | 2                  | 2                                | 3.52 s  |
| FLEURS Mandarin, 120     | 4174  | 32        | 2                  | 0                                | 1.04 s  |
| LibriSpeech, 200         | 4211  | 78        | 1                  | 0                                | 1.12 s  |

A word with no length can be given no speaker, and a cue none either. The
ones in a silence are a sentence's last character put seconds after it
(问世's 世, at 55.03 s with its speech over at 51.97; 质疑's 疑), and the one
that runs on is 言, 164.78 to 168.30 s with its last 3.2 s silent. So
a chunk's words are fitted (core/qwen.c, `qw_fit_words`, from `qw_chunk`),
each rule the least that fixes what was seen:

- a word that starts in a silence goes back to the end of the speech before
  it, unless the word before fills that and the next stretch has room at
  its start;
- a word that ends in a silence, past its speech, ends where the speech
  does; an end in the next stretch is left (神 over a 0.1 s gap in Silero's
  speech, a breath);
- a run of words with no length shares the next word's span by characters
  when it starts where they do ("the" and "splendid" on one time), takes
  80 ms each up to the next word when it does not, and at a chunk's end
  shares the word before.

After it every count above is 0 on all three, and the longest word on the
301 s recording is 1.04 s ("Champogh"). It changes 8 words' times of 805
there, 57 of 4174 and 155 of 4211 on the clips, and no text.
`tests/qwencheck -m` holds the rules to these cases. With no reference word
times for this aligner, that says the faults seen are gone, not that the
times are closer to the truth.

## Speakers

With `--speakers`, or `--diarizer` and its model, the diarizer (Nemotron 3
Diarization, docs/DIARIZATION.md) hears the whole file first, as it does for
Parakeet, short speakers held (`--no-hold` leaves that out). Each aligned
word goes to a speaker by `pk_speakers` over its samples. Speakers are
numbered from 1 in the order they first say a word. A change of speaker ends
a line of the text and a cue, each turn named "Speaker N: " (`<v Speaker N>`
in WebVTT). `--json` gives each word its `"speaker"` and lists the
speakers after the chunks. A turn's text is a slice of the chunk's text, from
its first word's bytes to the next turn's, so it keeps what lies between
words: a space in English, nothing in Chinese. `--no-align` with a diarizer is
refused, since speakers are given to words.

On two Mandarin recordings from YouTube (2026-11-24, M4 Pro, 0.6B, int8):

| Recording                                | Length | Speakers | Changes | Inside a phrase |
| ---------------------------------------- | ------ | -------- | ------- | --------------- |
| podcast, two hosts                       | 1533 s | 2        | 87      | 0               |
| street interviews, a host and passers-by | 2061 s | 7        | 314     | 58              |

"Inside a phrase" means a change after a word with no mark and less than 0.2 s
before the next word. On the podcast every change falls at a mark or a pause,
and short turns land on the right host: "怎么不一样？", "特殊。" said into
the other's sentence. Of the street interviews' 58, some are two people
answering at once ("对|对"), and some split a word between two speakers
("歧|视", "了|解|一|下" over four). There the diarizer's own segments
(`piquito-c speakers`) change speaker every 0.1-0.5 s, so the cause is its
rows, not the mapping. A Chinese word is a character to the aligner, so a
change can fall inside a word as it cannot in Parakeet's English. Whether
to keep a turn from changing mid-phrase is a rule beyond NeMo's, to be
measured against labeled Mandarin speakers before it is made. The diarizer
took 4.3 s and 8.6 s of the two runs, which were 31.7x and 23.2x real time.

## Which bits to keep

`tests/qwenscore` and `tools/qwen_dlogp.py` score each variant on float32's own
tokens, so its differences are paired: dlogp is the mean change in log probability
a token, flips the tokens it would have replaced. The float32 reference flips 0 of
its 9280. Standard error on dlogp is about 0.0004 and flips move by about 4 from
noise, so only large gaps mean anything.

What the MLP's rounding costs, 0.6B (flips English/Mandarin; dlogp English,
Mandarin):

| MLP                                  | Flips | dlogp en | dlogp zh |
| ------------------------------------ | ----- | -------- | -------- |
| int8 weights, int8 activations       | 17/11 | -0.00067 | -0.00092 |
| int8 weights, float32 activations    | 14/9  | -0.00052 | -0.00077 |
| int8 weights, activation blocks of 8 | 14/7  | -0.00052 | -0.00078 |
| 10-bit weights, float32 activations  | 10/5  | -0.00033 | +0.00014 |
| float32 weights, int8 activations    | 9/8   | -0.00047 | -0.00008 |
| float32 weights and activations      | 8/5   | -0.00020 | +0.00009 |

So weights are what to keep, about 10 bits of them, and activations can stay as
they are. The other classes alone are within noise of int8, and no subset of
layers does the MLP's work. Hence two planes: `--f32 2:mlp` stores each matrix as
int8 plus int8's rounding error in int8, about 14 bits, through the same
`pk_k_gemm_q8` with its `add`, so no backend needs a new kernel.
`2:mlp,2:enc,2:qkv` on 0.6B with the aligner gives the same JSON byte for byte
from `backend/ref` under ASan and UBSan as from neon-dp, on one clip.

Generated transcripts against float32 (changed of 200 English / of 120 Mandarin;
distance likewise; CER), and speed on 301 s of Mandarin, M4 Pro, 8 threads:

| 0.6B            | Size    | Changed | Distance | CER en | CER zh | x real time |
| --------------- | ------- | ------- | -------- | ------ | ------ | ----------- |
| float32         | 3914 MB | 0/0     | 0/0      | 0.75   | 7.91   |             |
| int8            | 791 MB  | 16/8    | 15/14    | 0.74   | 8.01   | 53.9        |
| `2:mlp`         | 1056 MB | 9/5     | 4/3      | 0.75   | 7.89   | 40.3        |
| `2:mlp,enc,qkv` | 1350 MB | 7/3     | 8/2      | 0.72   | 7.87   | 34.5        |
| float32 MLP     | 1583 MB | 8/4     | 9/2      | 0.74   | 7.87   | 32.2        |

| 1.7B            | Size    | Changed | Distance | CER en | CER zh | x real time |
| --------------- | ------- | ------- | -------- | ------ | ------ | ----------- |
| float32         | 9714 MB | 0/0     | 0/0      | 0.55   | 7.02   |             |
| int8            | 2048 MB | 10/14   | 11/15    | 0.52   | 7.30   | 24.6        |
| `2:mlp`         | 3107 MB | 9/10    | 11/6     | 0.52   | 7.11   | 17.1        |
| `2:mlp,enc,qkv` | 3648 MB | 10/6    | 5/2      | 0.56   | 7.02   | 15.3        |
| float32 MLP     | 5217 MB | 9/10    | 10/5     | 0.51   | 7.04   | 11.4        |

(`2:mlp,enc,qkv` is `--f32 2:mlp,2:enc,2:qkv`.) 1.7B has more to gain: its Mandarin
dlogp at int8 is -0.0039 (t -3.4, 28 flips), four times 0.6B's. The default is
still plain int8.

## Where the time goes

M4 Pro, neon-dp, sampled with `sample` and timed around each product. One thread,
`k_gemm_q8` is 88% of samples and `k_gemm_f32` (attention) 7%. Generation and the
rest differ in kind:

- **Generating is bound by memory.** A token reads every decoder weight once: 581 MB
  for 0.6B and 1.67 GB for 1.7B. Read bandwidth here measures 76 GB/s on one thread
  and 237 GB/s from 8 up, a floor of 2.5 and 7.0 ms a token. They run at 4.3 and
  9.4 ms on 8 threads.
- **The encoder and prefill are bound by the cores:** a block of columns reuses
  each weight from cache, 184 GMAC/s a thread against 70 for a single column, and
  1000 to 1380 GMAC/s together.
- **Twelve threads are worse than eight.** Generating 44.6 s, 0.6B: 232 tokens/s on
  8 threads, 155 on 10, 113 on 12; 1.7B 106, 84, 76. The pool's empty round trip of
  16 items goes from 1.2 us to 14.7 us when the 4 efficiency cores join. Encoder and
  prefill do not gain from them either. The default is still one thread a core.
- **Mapping the file** costs 64 ms to touch the 2 GB model's 125041 pages with
  the file in the page cache. A cold cache was not measured.

## CPU optimization and batched decoding (2026-12-14)

Three changes on top of the rebased tree (`82485a3`, onto `main` `798112e`) cut
Qwen's CPU time by 1.85–2.87x on Apple M4 Pro (`8P+4E`, `neon-sme`) while
preserving byte-for-byte identical `--json` output (with and without the
aligner, and down a pipe):

1. **Single-chunk packing, fusion, and batched subsampling (`67a07b4`):** route
   int8 GEMMs through `pk_gemm_on` with shared `pk_packed` activations and
   fused residual adds; batch the subsampling `conv1` (`T=800`), `conv2`
   (`T=208`), and `enc.out` projections into single GEMMs (cutting subsampling
   weight reads up to 100x and engaging SME2 `SMOPA`); fuse Q+K+V and Gate+Up
   through `pk_parts_on`; fuse LayerNorm/RMSNorm/GELU/SwiGLU with int8
   quantization; use main's SIMD `pk_k_rmsnorm`, KV-head-grouped GQA, and
   parallel branchless argmax.
2. **Bit-exact multi-chunk batched CPU decoding (`bcd8529`):** add
   `qw_run_chunks` and streaming `qw_run_source` (growing wave sizes
   `1, 2, 4, 8, ..., B` down a pipe). A wave's chunks decode together in
   lockstep (`qw_slots_step`), amortizing the 581 MB (0.6B) and 1.67 GB (1.7B)
   per-token decoder weight reads across up to `B` chunks while fusing
   Q/K-norm, RoPE, KV append, and GQA attention per `(slot, kv_head)` into a
   single pool pass (`batch_kv_att_item`). Slots allocate lazy KV headroom
   (`QW_SLOT_HEADROOM = 192` tokens beyond prompt), grow their panels on demand,
   and zero only trailing panel lanes so untouched KV pages are not faulted.
   Default `PIQUITO_QWEN_BATCH` (1–16): `12` for 0.6B (`H <= 1024`) and `16` for
   1.7B (`H > 1024`), clamped by `pk_os_memory()` on low-RAM boards.
3. **Multi-lane encode+prefill and forced alignment (`7cd1455`):** allocate
   `pk_qwen` with all physical cores (`q->nth`) while keeping single-chunk work
   and lockstep batched decode on `fast_nth = pk_os_cores_but_slowest()` so
   efficiency cores never stall decode barriers. Multi-chunk waves pull chunks
   from atomic queues across `L` independent lanes for Phase 1 (VAD + mel +
   encoder + decoder prefill) and Phase 3 (forced aligner + `qw_fit_words`),
   emitting chunks strictly in order. Default `PIQUITO_QWEN_LANES` (1–4): `4` on
   `>= 12` cores, `2` on `>= 8`, `1` otherwise, clamped on `< 4/6/8 GB` RAM.

M4 Pro (`8P+4E`, `neon-sme`, 2026-12-14). `tests/data/test.wav` (60 s, 3 chunks)
is `piquito-c bench` best of 5; `ch01.wav` (640.5 s, 23 chunks) is `-v` wall
time. Every row produces the exact `--json` bytes of `82485a3`:

| Benchmark                    | Baseline (`82485a3`) | Stage 1 (`67a07b4`) | Stage 2 (`bcd8529`) | Stage 3 (`7cd1455`) |   Speedup |
| ---------------------------- | -------------------: | ------------------: | ------------------: | ------------------: | --------: |
| `test.wav` 0.6B `--no-align` |      1.238 s (48.5x) |     0.984 s (61.0x) |     0.762 s (78.8x) | **0.638 s (94.0x)** | **1.94x** |
| `test.wav` 0.6B + aligner    |      2.003 s (30.0x) |     1.575 s (38.1x) |     1.343 s (44.7x) | **1.084 s (55.4x)** | **1.85x** |
| `test.wav` 1.7B `--no-align` |      2.922 s (20.5x) |     2.193 s (27.4x) |     1.577 s (38.1x) | **1.373 s (43.7x)** | **2.13x** |
| `test.wav` 1.7B + aligner    |      3.611 s (16.6x) |     2.785 s (21.5x) |     2.158 s (27.8x) | **1.821 s (32.9x)** | **1.98x** |
| `ch01.wav` 0.6B `--no-align` |      18.74 s (34.2x) |     15.29 s (41.9x) |      8.76 s (73.2x) |  **6.94 s (92.4x)** | **2.70x** |
| `ch01.wav` 0.6B + aligner    |      30.90 s (20.7x) |     23.31 s (27.5x) |     16.06 s (39.9x) | **12.30 s (52.1x)** | **2.51x** |
| `ch01.wav` 1.7B `--no-align` |      39.42 s (16.2x) |     33.57 s (19.1x) |     16.30 s (39.3x) | **13.72 s (46.7x)** | **2.87x** |
| `ch01.wav` 1.7B + aligner    |      52.16 s (12.3x) |     40.63 s (15.8x) |     23.88 s (26.8x) | **18.81 s (34.0x)** | **2.77x** |

Stage 3 breakdowns on `ch01.wav` (640.5 s, 23 chunks, 12 threads, `L=4`):

- `0.6B + aligner`: mel 0.014 s, encoder 1.493 s, prefill 1.789 s, tokens 3.460 s (2,695 tok, 1.28 ms/tok), align 5.414 s.
- `1.7B + aligner`: mel 0.014 s, encoder 2.028 s, prefill 4.667 s, tokens 6.517 s (2,698 tok, 2.42 ms/tok), align 5.460 s.

Batch-size sweep on `ch01.wav --max-chunk 16` (~42 chunks, `L=1`): 0.6B peaked
at `B=12` (8.24 s, 1.05 ms/tok vs 8.56 s at `B=8` and 8.90 s at `B=16`, where
FP32 KV bandwidth overtakes weight amortization), while 1.7B scaled to `B=16`
(15.54 s, 1.97 ms/tok vs 16.08 s at `B=12` and 16.77 s at `B=8`). Multi-lane
sweep on `ch01.wav` + aligner: 0.6B improved from 15.88 s (`L=1`) to 14.63 s
(`-t 8 L=2`, cluster isolation) to 13.20 s (`L=4`, all 12 cores); 1.7B improved
from 24.13 s (`L=1`) to 21.05 s (`-t 8 L=2`) to 19.43 s (`L=4`, all 12 cores).

## CUDA decoder and forced aligner (2026-12-14)

`gpu/cuda/qwen_dec.cu` and `gpu/cu_qwen.c` accelerate the 28-layer Qwen3-ASR
decoder (0.6B and 1.7B) and the 28-layer Qwen3-ForcedAligner (0.6B) on NVIDIA
`sm_80+` GPUs through the Driver API (`dlopen("libcuda.so.1")` /
`LoadLibraryExW`, zero build-time or link-time CUDA SDK dependencies). Native
`.pkf` `PK_Q8` decoder weights upload once (~596 MB for 0.6B with tied
`embed == lm`, ~1.72 GB for 1.7B, ~601 MB for the 0.6B aligner) and run through:

- `qw_embed_prompt` + 1-warp zero-barrier `qw_prefill_kv_store` + 1-warp TF32
  causal GQA FlashAttention (`qw_prefill_attn_tf32_dk128`, `HD=128`, double-buffered
  `cp.async16` with fused `PK_Q8` output quantization) for prompt prefill and
  forced-aligner passes;
- one captured `CUgraphExec` per active batch size `n_run = 1..16` for
  autoregressive decoding (`dec_embed_step`, 1-pass `D <= 2048` RMSNorm+Q8,
  16-byte `cp.async.cg` double-buffered `dec_gemm_q8*_mma`, 1-warp FP16
  `qw_dec_self_kv_store`, GQA-grouped 8-warp FP16 `qw_dec_self_attn_g2` with
  2-step K/V prefetch and `ex2.approx`, `cohere_swiglu`, and `float4`
  `qw_argmax_strided`);
- CPU-encode / GPU-decode pipelining (`pk_pool_aside` on `q->pipe_pool`):
  multi-lane CPU workers encode the current wave's aligner audio (independent of
  transcript text) or the next wave's ASR audio while the calling thread drives
  all CUDA calls sequentially, keeping 100% of CUDA context use on one thread
  with clean automatic CPU fallback on GPU loss (`PIQUITO_GPU_STALL`).

DGX Spark GB10 (`sm_121`, unified, CUDA 13.0, driver 580.178.04, 20 ARM cores
`neon-sve` `SMMLA`, gcc 13.3.0, 2026-12-14). `tests/data/test.wav` (60 s, 3
chunks) is `piquito-c bench` best of 5; `ch01.wav` (640.5 s, 23 chunks) is `-v`
wall time:

| Benchmark (GB10)             | CPU (`af2204c`) | CUDA Stage 1 (`7bf2763`) | CUDA Kernels (`f496f87`) | **CUDA Pipelined (`f519873`)** | Speedup vs CPU |
| ---------------------------- | --------------: | -----------------------: | -----------------------: | -----------------------------: | -------------: |
| `test.wav` 0.6B `--no-align` | 0.977 s (61.4x) |          0.689 s (87.1x) |         0.521 s (115.2x) |           **0.517 s (116.1x)** |      **1.89x** |
| `test.wav` 0.6B + aligner    | 1.524 s (39.4x) |          0.972 s (61.7x) |                          |           **0.582 s (103.0x)** |      **2.62x** |
| `test.wav` 1.7B `--no-align` | 2.160 s (27.8x) |          1.359 s (44.1x) |          1.023 s (58.7x) |            **1.023 s (58.6x)** |      **2.11x** |
| `test.wav` 1.7B + aligner    | 2.722 s (22.0x) |          1.639 s (36.6x) |                          |            **1.095 s (54.8x)** |      **2.49x** |
| `ch01.wav` 0.6B `--no-align` |  9.33 s (68.6x) |          5.00 s (128.2x) |          3.78 s (169.3x) |            **3.08 s (208.2x)** |      **3.03x** |
| `ch01.wav` 0.6B + aligner    | 15.23 s (42.1x) |           7.86 s (81.5x) |           6.61 s (96.9x) |            **4.84 s (132.5x)** |      **3.15x** |
| `ch01.wav` 1.7B `--no-align` | 15.76 s (40.6x) |           8.27 s (77.5x) |          5.97 s (107.2x) |            **5.06 s (126.5x)** |      **3.11x** |
| `ch01.wav` 1.7B + aligner    | 21.96 s (29.2x) |          12.52 s (51.2x) |           8.78 s (72.9x) |             **6.56 s (97.6x)** |      **3.35x** |

Parity and stability on GB10 (2026-12-14):

- **Determinism & batch invariance:** 3/3 byte-identical `--json` outputs on
  `test.wav` and 2/2 on `ch01.wav` (both 0.6B and 1.7B), file vs stdin pipe
  (`-`) byte-identical across all 2,605 tokens on `ch01.wav`, and Climb 4
  pipelining byte-identical to Climb 3 on both models.
- **Distance from CPU:** `test.wav` matches CPU with 0 word diffs, 0 char diffs,
  and 0.000 s max timestamp diff on both 0.6B and 1.7B; `ch01.wav` (640.5 s,
  ~2,195 words, 11,384 chars) has 13 word / 17 char diffs (0.15%) on 0.6B and
  8 word / 15 char diffs (0.13%) on 1.7B (mostly capitalization and punctuation).
- **`--cpu` and `PIQUITO_GPU=0`:** remain byte-for-byte identical to the CPU
  baseline; `tests/lostcheck` passes on both 0.6B and 1.7B, and TSan + ASan/UBSan
  pass across single-wave and multi-wave pipelined runs. See `gpu/CLIMB.md` for
  per-kernel `nsys` profiles and bandwidth measurements.

## Full CUDA audio encoder + INT8-KV Split-K decoder (2026-12-14)

Moving Qwen's Conv2d subsampling + windowed ViT audio encoder onto CUDA
(`gpu/cuda/qwen_enc.cu`, zero host round-trip into `b_pf_audio`) alongside
per-block `qb=32` INT8 self-KV caching and dynamic Split-K decode attention
(`gpu/cuda/qwen_dec.cu`) puts the entire Qwen3-ASR and Qwen3-ForcedAligner
pipeline on NVIDIA `sm_80+` GPUs:

- **CUDA audio encoder (`gpu/cuda/qwen_enc.cu`):** five PTX 7.0 kernels (all
  0 spills, 0 stack frame): fused Conv0 + bias + exact GELU + warp-level `PK_Q8`
  (`qw_conv0_gelu_q8`), zero-math pre-quantized im2col (`qw_im2col_copy_q8`),
  fused im2col + `PK_Q8` (`qw_im2col_q8`), chunk-periodic positional add
  (`qw_enc_add_pos`), and 1-warp `sm_80+` TF32 Tensor Core windowed bidirectional
  FlashAttention (`qw_enc_attn_tf32_dk64`, `dk=64`, double-buffered `cp.async16`,
  fused `PK_Q8` output). Encoder projections reuse `gemm_q8_mma_*` with fused
  `3*D x D` QKV weights and fused bias+GELU/residual epilogues.
- **Zero-copy encoder -> decoder & aligner mel sharing:** `pk_gpu_qwen_encode_prefill`
  and `pk_gpu_qwen_encode_align` feed encoder output straight into `b_pf_audio`;
  when ASR and aligner share identical mel parameters, the aligner reuses the
  ASR wave's mel buffer directly (no second PCM read or `qw_mel`), and
  `pk_asr_ensure_gpu` pre-opens the aligner GPU weights upfront.
- **`qb=32` INT8 self-KV + dynamic Split-K decode (`gpu/cuda/qwen_dec.cu`):**
  stores each token's 128-dim K/V head as 128 coalesced int8 bytes + 4 FP16
  block scales (136 B vs 256 B FP16, saving ~880 MB VRAM at 16 slots and 1.88x
  KV bandwidth), and splits KV sequence length across `n_splits = 1..8` CTAs
  (chosen per `n_run` at CUDA Graph capture time) so high-SM GPUs like the
  RTX 5090 (170 SMs) stay saturated even at small batch sizes (`qw_dec_self_attn_g2`
  - `qw_dec_self_attn_reduce`).

Measured across three NVIDIA architectures (`test.wav` 60.0 s `bench` best of 5;
`ch01.wav` 640.5 s `-v` wall time, 2026-12-14):

| GPU (Host CPU)                        | 0.6B `--no-align` |    0.6B + aligner | 1.7B `--no-align` |    1.7B + aligner |
| ------------------------------------- | ----------------: | ----------------: | ----------------: | ----------------: |
| **RTX 5090** (`sm_120`, 9950X) `ch01` | **0.85 s (749x)** | **1.18 s (543x)** | **1.22 s (526x)** | **1.55 s (413x)** |
| RTX 5090 `test.wav` (60 s)            |    0.123 s (488x) |    0.159 s (378x) |    0.208 s (289x) |    0.244 s (246x) |
| **RTX A4000** (`sm_86`, 5700X) `ch01` | **1.78 s (359x)** | **2.70 s (237x)** | **3.16 s (203x)** | **4.10 s (156x)** |
| RTX A4000 `test.wav` (60 s)           |    0.259 s (231x) |    0.339 s (177x) |    0.567 s (106x) |     0.646 s (93x) |
| **DGX Spark GB10** (`sm_121`) `ch01`  | **2.05 s (313x)** | **2.85 s (225x)** | **3.80 s (169x)** | **4.59 s (140x)** |
| DGX Spark GB10 `test.wav` (60 s)      |    0.329 s (182x) |    0.415 s (145x) |     0.782 s (77x) |     0.866 s (69x) |

Against the CPU on `ch01.wav` 0.6B `--no-align`, full CUDA runs **12.4x** faster
than the 16-core AVX-512 VNNI 9950X (`10.53 -> 0.85 s`), **14.9x** faster than
the 8-core AVX2 5700X (`26.61 -> 1.78 s`), and **4.6–5.0x** faster than the
20-core ARM SMMLA GB10 (`9.33–10.33 -> 2.05 s`). Normalized accuracy against
the CPU is **0.000% WER** on `test.wav` (0 normalized diffs on 0.6B and 1.7B)
and **0.046% WER** on `ch01.wav` (1 normalized word diff in ~2,195 words on
0.6B and 1.7B, mean word timestamp diff `0.15–0.37 ms`) across all three GPUs.
See `gpu/CLIMB.md` for full progression tables, `nsys` kernel profiles, and
verification results.

## What differs from upstream

- With every matrix and the embedding in float32, transcripts equal transformers'
  float32 on all 640 tested: 200 LibriSpeech and 120 FLEURS Mandarin, for each of
  0.6B and 1.7B. Tokens, prompt and aligner times also match on `asr_zh` (11 tokens,
  26 timestamps) and the tokens on `asr_en16` (46).
- `asr_en` gains "Mhm." at its start through int8, or through libpiquito's resampler
  from its 48 kHz file, even in float32. On the same 16 kHz samples, float32 does
  not. The token is a near tie that either perturbation tips.
- Chunks are Silero's, at most 30.72 s, where upstream cuts at low energy and up
  to 20 minutes. What longer chunks would do to accuracy is unmeasured.
- A chunk with no speech in it is skipped: this decoder writes "嗯。" on silence
  (core/qwen.c, `qw_chunk`'s Silero over the chunk).
- The aligner's text is the transcript's, in chunks. Its times are fitted to
  Silero's speech ("Word times"), where upstream's are as the aligner gives
  them.
- A word carries its punctuation ("称：", "“没", "concerned."), as Parakeet's
  words do; upstream's are bare. The aligner still hears them bare.

## What is missing

- Japanese and Korean word split: upstream uses nagisa and soynlp, this the
  default split, so the aligner's words there differ.
- NFC on tokenizer input (core/qwen_text.c): decomposed `--context` takes other ids.
- Captions are one cue a chunk, or a turn of one with speakers, with no CJK
  sentence profile; no retry of dropped
  speech; no streaming, `--segments` or `--probs`.
- Runs on other boards and the x86 backends, and a kcheck-level hold on
  those paths' bits for the full-size models.
- A bound on the decoder's memory that a caller can state: the KV cache grows
  with a chunk's tokens, up to 64 + 20 a second.
