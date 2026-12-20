# Cohere Transcribe 2 on Piquito's engine

An experiment, on the branch `cohere`: Cohere's Transcribe 2 Nano
(CohereLabs/cohere-transcribe-2.0-nano, Apache-2.0, 14 languages) converted
to a `.pkf` and run by `piquito-c`: its text, and its words' times. What is
here is the model, a quantization chosen by measurement, and the numbers;
what a merge still needs is at the end. The larger model has a section of
its own.

    piquito-tools cohere cohere-transcribe-2.0-nano/ silero_vad.onnx nano.pkf
    piquito-c -m nano.pkf talk.wav                  the model tells the language
    piquito-c -m nano.pkf --language de talk.wav    or is told it
    piquito-c -m nano.pkf --clean talk.wav          fillers and repeats left out
    piquito-c -m nano.pkf --srt talk.wav            subtitles (--vtt), from the words' times
    piquito-c -m nano.pkf -v talk.wav               each word with its times, on stderr
    piquito-c bench -m nano.pkf talk.wav

## The model, beside Parakeet

The features are NeMo's, core/mel.c's, with one thing more (the dither,
below) and the filterbank and window transformers' extractor makes: the
checkpoint carries its own in bfloat16, 0.3% of a filter's peak off, and
features made with those differ from the reference's by up to 0.13 where a
band is quiet beside a loud one (measured on one recording, 2026-12-07;
with the extractor's they agree to 2e-5). The
encoder is a FastConformer like Parakeet's with four parts changed
(core/cohere_encoder.c): SiLU for ReLU in the subsampling, RMS norms for
layer norms, a gated feed-forward of three matrices for two, and rotary
positions on the attention's queries and keys in place of the
relative-position matrix. Nano's is 24 blocks of 768; Parakeet v3's is 24
of 1024.

The decoder is the difference. Parakeet's is a transducer: an LSTM and a
joint that walk the encoder's frames once, with a state of fixed size, and
give each token the frame it was written at. Cohere's is a 4-layer
Transformer of 1024 that starts from a prompt of six tokens (the language,
or "tell it yourself"; verbatim or clean) and writes a token at a time,
reading every frame through cross-attention at each (core/cohere_decoder.c).
So it takes a language and a style where Parakeet takes neither; its memory
grows with the chunk and the tokens written (8.4 MB of self-attention keys
and values at the file's 512 tokens, 3.8 MB of cross-attention, int8, at
35 s);
a chunk is 35 s at most; and a token has no time of its own: the
checkpoint's word times come from two more heads on the encoder
(`aux_ctc.*`, a CTC head at layer 8 and a boundary head at layer 18) and an
alignment pass ("Word times", below).

## What the reference is

transformers' float32 run of the checkpoint (tools/cohere_golden.py), over
499 recordings: tools/corpus.py's ls200 and its FLEURS sets for de, es, fr,
it and pl (one Italian recording is over 35 s and left out), the language
told. tools/cohere_quantcheck.py runs a `.pkf` over the same recordings
through tests/cocheck and reports the transcripts whose tokens differ, WER,
and with the decoder made to follow the reference's tokens, the log
probability it gives them and the tokens it would have written otherwise.

## The dither

Cohere's feature extractor adds 1e-5 of Gaussian noise to the samples, from
torch's generator seeded with the chunk's length. libpiquito does not make it.
With it turned off in transformers, 2 of the 499 transcripts change (a
comma and a semicolon) and WER does not move (2.83%); and against that run
this engine with every matrix in float32 writes the same tokens on all 499.
So the engine computes the model, and the noise is worth two punctuation
marks in 499 recordings.

## The quantization: int8 everywhere

The table is from before the filterbank was the extractor's (above); the
int8 file measured again with it is under the table. Measured 2026-12-07 on a Ryzen 9950X (avx512-vnni), against the float32
reference with its dither, 499 recordings and 20309 tokens:

| file                                  | size        | transcripts changed | WER   | WER against float32 | log p a token | flips |
| ------------------------------------- | ----------- | ------------------- | ----- | ------------------- | ------------- | ----- |
| float32 (transformers)                | 912 MB bf16 |                     | 2.83% |                     |               |       |
| every matrix float32                  | 1838 MB     | 2                   | 2.83% | 0.00%               | -0.0208       | 2     |
| **every matrix int8**                 | **448 MB**  | 14                  | 2.86% | 0.05%               | -0.0209       | 14    |
| encoder int8, decoder float32         | 768 MB      | 11                  | 2.86% | 0.04%               | -0.0209       | 12    |
| encoder float32, decoder int8         | 1518 MB     | 11                  | 2.84% | 0.06%               | -0.0208       | 11    |
| int8, decoder feed-forward two planes | 485 MB      | 10                  | 2.85% | 0.05%               | -0.0209       | 10    |
| int8, decoder two planes              | 549 MB      | 13                  | 2.84% | 0.07%               | -0.0209       | 14    |

Int8 is Parakeet's: a scale a row for the weights, activations in blocks of 32. It changes 12 transcripts more than float32 does in 499, by a comma, a
capital or a digit group in the ones read, moves WER by 0.03 of a point,
and leaves the model as sure of the reference's tokens as float32 is. A
second int8 plane on the decoder buys nothing that 499 recordings can see. The file is every
matrix int8.

With the extractor's filterbank and window, the same day: every matrix
float32 writes the reference's tokens (no dither) on all 499, and the
model gives them the log probability the table's row does, with no flip;
every matrix int8, against the reference with its dither, changes 14
transcripts as before, with WER 2.81% (0.07% against float32), log p a
token -0.0209 and 14 flips. With the word times' heads and tables, and
the CTC head of those in the checkpoint's bfloat16 ("Word times"), the
file is 479.0 MB (502.0 with that head float32).

The cross-attention's keys and values int8 since 2026-12-10
(core/cohere_decoder.c, a scale for each frame and head, 3.8 MB at 35 s
where float32's was 14.7), measured on the same machine 2026-12-14 against
the same reference: 16 transcripts change, where 14 did with them float32.
Six moved, four off the reference and two onto it, each by punctuation or
a capital ("Surely one" became "Surely, one", "Las Canitas-Polofeldern"
lost its hyphen, and two Italian recordings gained the reference's comma
and its brackets). WER (2.81%, 0.07% against float32) and every set's WER
do not move, log p a token is -0.0208 (-0.0209 before), and the flips are
the 16 changed. The check holds the file to 16 (`make check`).

Eight more of the model's languages, 60 FLEURS recordings each, the same
file against the reference with its dither (2026-12-07). Japanese and
Chinese are written without spaces, so their WER counts a sentence as a
word or two and says nothing; the other columns stand. By characters,
the file's transcripts against FLEURS's texts, both NFKC and without
marks or spaces (2026-12-08): Japanese 2.45% (69 of 2822), Chinese 6.18%
(129 of 2089), Korean 4.86% (134 of 2755).

| set | transcripts changed of 60 | WER float32 | WER int8 | log p a token | flips |
| --- | ------------------------- | ----------- | -------- | ------------- | ----- |
| ja  | 2                         |             |          | -0.0273       | 2     |
| zh  | 2                         |             |          | -0.0280       | 2     |
| ko  | 0                         | 12.06%      | 12.06%   | -0.0184       | 0     |
| ar  | 3                         | 11.87%      | 11.96%   | -0.0192       | 3     |
| el  | 5                         | 7.13%       | 7.13%    | -0.0357       | 5     |
| vi  | 9                         | 6.94%       | 7.00%    | -0.0688       | 10    |
| nl  | 4                         | 6.90%       | 6.83%    | -0.0328       | 4     |
| pt  | 1                         | 3.87%       | 3.87%    | -0.0285       | 1     |

26 of 480 changed, 27 flips in 23933 tokens.

By set, that int8 file, and Parakeet v3's int8 file on the same recordings
(tests/wercheck.py; 60 of Italian where Cohere has 59). The sets are 1100
to 4200 words, so a set's difference is a handful of words:

| set       | Cohere nano | Parakeet v3 |
| --------- | ----------- | ----------- |
| ls200     | 1.66%       | 1.89%       |
| fleurs de | 3.97%       | 5.14%       |
| fleurs es | 2.24%       | 2.53%       |
| fleurs fr | 3.87%       | 5.06%       |
| fleurs it | 2.84%       | 3.47%       |
| fleurs pl | 5.14%       | 4.87%       |

## Word times

transformers times a transcript after it is written
(CohereAsrV2Processor.align_word_timestamps), and core/cohere_align.c is
that for a chunk: each word's text to the labels of a CTC head on the
encoder's ninth block; the likeliest laying of those labels over the 80 ms
frames (torchaudio's forced_align); a small convolutional head over the
features and the nineteenth block's output that scores every 10 ms frame as
a word's start and as a word's end; and a dynamic program that moves each
word's start and end to the best frames within 0.48 s of the alignment's,
in order, no word shorter than 60 ms. One thing is not the reference's
arithmetic: the alignment is given the head's logits for the transcript's
labels where torchaudio is given log probabilities over all of them. What
that leaves out of a frame is the same for every path through it, so it
chooses nothing, and the head is computed for a tenth of its rows
(backend/avx2/CLIMB.md, 2026-12-07). The file carries the two heads, the CTC head in the
checkpoint's bfloat16 (23 MB; core/pkf.h, PK_BF16), each panel the product needs widened into
float32 first, and the boundary head in float32 (7.7 MB); and the alignment tokenizer.

That tokenizer is the transcript's own with fewer pieces and fewer merges,
over text that is NFKC, case-folded and stripped of punctuation. The file
has it as tables of integers (core/pkf.h): each piece's label, the merges
by the pieces they join, every character Unicode folds to something else
with what it folds to, and every character's class as ranges; made from
Python's unicodedata when the file is converted, so that the engine has no
Unicode tables of its own. The words are the transcript's tokens grouped
at their word marks, and in Japanese and Chinese each token.

Against transformers (tools/cohere_golden.py --times, no dither), with the
reference's tokens given to both, 2026-12-07 on the 9950X:

- the text side alone, 522 texts: the 499 transcripts and 23 sentences
  written to reach what they do not (all 14 languages, digits and decimal
  points, ligatures, characters the vocabulary can only write as bytes).
  The words and labels are transformers' on all 522, 10911 words;
- every matrix float32, 499 recordings, 10678 timed words: 10667 start and
  end on the reference's frames; 11 are off, 10 by one frame of 10 ms and
  one by 5;
- the file (every matrix int8 but the CTC head): 10491 the same; 166 off
  by one frame, 19 by 2 to 9, and 2 by more (the larger 1.25 s: a
  recording's last word, ending where the speech does and not where the
  recording does).

The eight other languages, 480 recordings and 11515 words, the same way.
A Japanese or Chinese word is a token and its times are the alignment's
own 80 ms frames, with no boundary head after, so a word that moves,
moves by a frame of those:

|                    | words | float32 the same | file the same | file, CTC head int8 |
| ------------------ | ----- | ---------------- | ------------- | ------------------- |
| ja                 | 2239  | 2232             | 2217          | 2126                |
| zh                 | 1714  | 1714             | 1701          | 1694                |
| ko                 | 874   | 873              | 870           | 866                 |
| ar, el, vi, nl, pt | 6688  | 6678             | 6559          | 6521                |

That is why the CTC head is not int8: in int8 it moves 113 of the 2239
Japanese words, 109 of them by 80 ms or more; in float32 22, and in two
int8 planes (11 MB) 48. In the languages with spaces what moves is mostly
one 10 ms frame, the boundary head's, whatever the CTC head is. It is the
checkpoint's own bfloat16, which float32 held exactly, each value with 16
zero bits (all 11.5 million of nano's and 19.2 million of the 2B's,
2026-12-14): 23 MB of nano's file where float32 took 46, and the same
floats once widened, so the same words and times to the byte (nano and
the 2B, six recordings in English, German, Chinese and Japanese, the
float32 file's JSON and the bfloat16 file's alike but for the model's id,
2026-12-14; tests/pkfcheck, the tiny model's head both ways).

ref and avx512-vnni write the same bytes for tests/data/test.wav's
subtitles, on 16 threads and on one (tests/data/test.cohere-nano.vtt,
which `make check-c` holds a build to): the boundary head's exponentials
and logarithms are core/vmath.h's.

The checkpoints ship samples of their own (tests/samples.json: two FLEURS
test recordings a language, 28, each in both styles, with transformers'
float32 transcript and words' times), and tests/samplecheck.py runs
piquito-c on them. 2026-12-09, the 9950X, the int8 files, 56 transcripts:

|      | transcripts the same | their words | this file has the word | the same times | within 10 ms |
| ---- | -------------------- | ----------- | ---------------------- | -------------- | ------------ |
| nano | 51                   | 1906        | 1876                   | 1826           | 1862         |
| 2B   | 51                   | 1883        | 1871                   | 1812           | 1860         |

Nano's five: a Greek article (το, τον) and a Polish word (zniesionych,
wzniesionych) in both styles, and a Chinese full stop that is a comma
here. 2B's: an English citation's last words and the Polish "przed naszą
erą", theirs abbreviated, in both styles, and a Japanese ビー written B in
clean. Of the words this file does not have, 26 of nano's 30 are a
Chinese recording's Latin name, one word a run here and the tokenizer's
pieces there. The times further off than 10 ms are 14 of nano's and 11 of
2B's, 12 and 9 of them Chinese and Japanese, off by a CTC frame of 80 ms
or two.

Not measured: the times against a hand-made alignment (how good the
reference's own times are).

## Text that is not European

Five of the model's 14 languages are not written as Parakeet's 25 are, and
what works on a transcript's words was made for those: Japanese and Chinese
have no spaces and their own marks, Korean's syllables are full-width,
Arabic has its own marks and no capitals, Vietnamese's vowels carry tone
marks. Measured on nano's transcripts of FLEURS's 60 recordings a language
(dev, the language told; 9950X, 2026-12-08):

|            | words | with no time | sentences | cues | over the rate | lines' and cues' ends | at a mark or a phrase |
| ---------- | ----- | ------------ | --------- | ---- | ------------- | --------------------- | --------------------- |
| Japanese   | 2317  | 82           | 64        | 150  | 0             | 208                   | 194                   |
| Chinese    | 1994  | 295          | 68        | 129  | 0             | 125                   | 77                    |
| Korean     | 874   | 0            | 68        | 150  | 0             |                       |                       |
| Arabic     | 1067  | 0            | 61        | 127  | 0             |                       |                       |
| Vietnamese | 1639  | 0            | 65        | 210  | 1             |                       |                       |

- **Words.** transformers times a token of Japanese or Chinese as a word,
  and so does core/cohere_align.c. What was heard (`pk_heard`) keeps a
  token a word but where that leaves one that cannot stand alone: the
  later bytes of a character written in byte pieces, a mark that closes
  ("、" "。" "」", with the word before) or opens (with the word after), and
  a piece of Latin letters or digits after another. Before this a
  character in byte pieces was three words of no text, and each word after
  it in its chunk lost its text too, in 29 of the 60 Chinese recordings.
  A chunk with no words in it (noise, music, a recording's quiet end) the
  model writes as the word mark alone, and that makes no word; nor does a
  mark after a chunk's last word. Kept, the first was a caption of no text
  as long as its chunk and the second an empty word glued to the one
  before (20 such chunks in 15 test recordings of speech around noise,
  clicks, music and silence, both models, 2026-12-14).
- **Characters with no time.** The vocabulary has no piece for many
  Chinese characters (采 阻 宗 增 in one sentence), the model writes them
  as their three bytes, and transformers gives such a word no labels, so
  the alignment does not see it: it stands, zero long, where the word
  before it ends. That is 295 of nano's 1994 Chinese words and 82 of its
  2317 Japanese ones. Giving it its bytes' labels, which the alignment
  head's vocabulary has, is not tried.
- **Sentences.** A sentence ends at each of the transcripts' 。 ？ ！ . ? !
  ؟: the counts above are the marks'. Nano writes Chinese with few of
  them and "," for "，", so a Chinese sentence is often the recording.
- **Subtitles.** A line is 16 full-width characters in Japanese and
  Korean and 18 in Chinese, from Netflix's style guides for subtitles in
  the language spoken, and the most a second 9, 11 and 14. The guide's 7
  for Japanese is what an editor reaches by leaving words out: read at 6.8
  characters a second at the median sentence and 7.9 at the ninth decile,
  19 of 148 cues were over 7, and the rate chose their cuts ("の足 / 元に").
  German's 16.3 at the median is to its 20 as 6.8 is to 8.3.
- **Lines.** Japanese breaks before a phrase, hiragana then a Chinese
  character or katakana (119 of the 208 ends), or after a mark (75); 9
  fall between two Chinese characters, 4 between two hiragana and one
  after katakana. Chinese
  has marks alone to go by: 77 of 125 after one, 48 between two
  characters.
- **The language.** Told by the writing where the model was not told
  (core/language.c): 703 of FLEURS's 707 dev transcripts in the five, none
  wrongly.

Not looked at: Arabic's line as a right-to-left one (the cues' text is in
reading order, which a player lays out), and the 2B model's transcripts.

## FLEURS's whole dev sets

Every recording of thirteen languages' dev sets (tools/corpus.py fleurs,
`--count 0`), the int8 files, the language told to the Cohere models,
pktito's cut, 2026-12-08 on the 9950X. WER, and the characters' error
rate for Japanese, Korean and Chinese; the references are FLEURS's raw
transcriptions through tools/pktito_tools/wer.py's normalizer.

| language | recordings | words or characters | nano   | 2B     | Parakeet v3 |
| -------- | ---------- | ------------------- | ------ | ------ | ----------- |
| ar       | 295        | 5 325               | 11.66% | 10.59% |             |
| de       | 363        | 7 410               | 4.35%  | 3.16%  | 5.74%       |
| el       | 271        | 6 062               | 8.40%  | 4.88%  | 36.90%      |
| es       | 408        | 10 125              | 2.88%  | 2.09%  | 3.58%       |
| fr       | 289        | 6 644               | 4.23%  | 2.63%  | 5.09%       |
| it       | 391        | 8 752               | 1.78%  | 1.18%  | 2.75%       |
| ja       | 266        | 12 820              | 3.18%  | 1.61%  |             |
| ko       | 226        | 10 419              | 4.68%  | 3.71%  |             |
| nl       | 171        | 3 733               | 6.08%  | 4.66%  | 8.57%       |
| pl       | 338        | 5 938               | 5.61%  | 2.80%  | 6.16%       |
| pt       | 386        | 8 461               | 3.62%  | 2.78%  | 4.81%       |
| vi       | 361        | 10 422              | 5.01%  | 3.40%  |             |
| zh       | 409        | 14 729              | 8.03%  | 6.20%  |             |

Nano is ahead of Parakeet v3 in each of the eight languages both have,
and the 2B model ahead of nano in all thirteen. Parakeet v3's Greek is
its own: it leaves the final sigma off words ("Οι άραβε έφεραν επίση"),
and 48 of its 271 transcripts are more than half wrong, some written as
another language. The sets of 60 above are a seventh of these, and agree
with them to within a point and a half but for Chinese (6.18% of 60,
8.03% of 409) and Vietnamese (7.00% of 60, 5.01% of 361).

## LibriSpeech's test sets, whole

Every recording of test-clean and test-other (tools/corpus.py
librispeech), the int8 files, piquito-c as it runs by default (the
language told to the Cohere models, Parakeet with its retry and on the
CPU), 2026-12-08 on the 9950X. WER through tools/pktito_tools/wer.py's
normalizer, the same for every model:

| set        | recordings | words  | nano  | 2B    | Parakeet v2 | Parakeet v3 |
| ---------- | ---------- | ------ | ----- | ----- | ----------- | ----------- |
| test-clean | 2620       | 52 576 | 1.96% | 1.68% | 1.92%       | 2.16%       |
| test-other | 2939       | 52 343 | 3.73% | 2.96% | 3.42%       | 3.83%       |

In English nano is between the two Parakeets: behind v2, the English
model, by 0.04 points on clean speech and 0.31 on test-other, and ahead
of v3, the multilingual one it would stand beside, by 0.20 and 0.10. The
2B model is ahead of all three, by the most on test-other.

## The language, told or not

The prompt has a place for the language, and a token for "not told"
(`<|unklang|>`), which is what piquito-c gives it without `--language`.
Nano writes the same either way. FLEURS's dev sets, 60 recordings a
language, nano's int8 file, 2026-12-08 (WER, or the characters' error
rate where the text has no spaces); "changed" is the transcripts that
differ at all, and the last column the document's `language`, pktito's
guess from the text (core/language.c), where the model was not told:

| language | told   | not told | changed | guessed right |
| -------- | ------ | -------- | ------- | ------------- |
| ar       | 11.96% | 11.96%   | 3       | 60            |
| de       | 3.97%  | 3.97%    | 2       | 55            |
| el       | 7.13%  | 6.77%    | 5       | 59            |
| es       | 2.24%  | 2.31%    | 2       | 55            |
| fr       | 3.87%  | 3.94%    | 1       | 53            |
| it       | 2.73%  | 2.88%    | 4       | 57            |
| ja       | 2.45%  | 2.45%    | 1       | 60            |
| ko       | 4.86%  | 4.86%    | 1       | 60            |
| nl       | 6.83%  | 6.75%    | 6       | 55            |
| pl       | 5.14%  | 5.40%    | 5       | 51            |
| pt       | 3.87%  | 3.87%    | 1       | 53            |
| vi       | 7.00%  | 7.91%    | 10      | 58            |
| zh       | 6.18%  | 6.03%    | 6       | 60            |

47 of 780 transcripts change and no language is worse by a point, so
`--language` is for the caller who knows it and not something the model
needs: an app need not ask. The guess is of one sentence of about ten
seconds here. English is not in the table
(the corpus here has no FLEURS English set), nor is the 2B model.

Told the wrong language, neither model translates: it writes the
language spoken. The read recordings of an internal set (LibriSpeech for English, FLEURS
for Spanish and Chinese), the first 30 recordings of each, the int8
files, piquito-c on the M4 Pro, 2026-12-10; WER, CER for Chinese, through
the set's normalizer:

| spoken | told | nano  | 2B    |
| ------ | ---- | ----- | ----- |
| en     | none | 2.50% | 1.61% |
| en     | en   | 2.50% | 1.61% |
| en     | es   | 2.50% | 2.15% |
| en     | zh   | 2.33% | 1.43% |
| es     | none | 4.13% | 3.07% |
| es     | es   | 4.13% | 3.07% |
| es     | en   | 4.00% | 3.07% |
| zh     | none | 4.71% | 2.41% |
| zh     | zh   | 4.82% | 2.30% |
| zh     | en   | 4.82% | 4.13% |

No transcript in the 600 is more than half wrong. The cost of a wrong
language is the 2B's Chinese told English, 2.30% to 4.13%, and its
English told Spanish, 1.61% to 2.15%; nano's moves are within a
recording or two. So the apps tell the model nothing by default and
the transcript carries the language core/language.c reads from it; a
language the person chooses is told, and a wrong choice costs a little
accuracy, not a translation.

## A language that changes mid-chunk

The model writes a chunk in one language. Where a recording changes
language inside a chunk, it writes the language most of the chunk is in
and drops the rest. Spliced recordings (a minute of FLEURS Arabic,
Greek or Chinese put in the middle of an English recording, 2026-12-10)
lost 4.3 to 11.4 s of English beside the
inserted minute, with both models, and the minute itself was written in
its own language: with Arabic in one long English recording, nano's last English word
before the Arabic ends at 634.9 s and the Arabic starts at 647.4 s, with
11.4 s of speech between.

Heard alone, such a stretch is one language, and the model writes it, so
pk_asr_transcribe's retry (AGENT_NOTES.md, "Transcribing a recording") hears it
again. Its rule for Cohere is its own: a stretch with 4 s or more of
Silero's speech and no word, with no test of its level, inside the same
budget of a fifth of the recording. Parakeet's level test missed these
stretches, which lay 10 to 22 dB under their recordings' speech beside a
louder inserted minute, and its 1 and 2 s stretches had the model repeat
words its aligner had left a gap around (AliceBench nano 1.24% to 1.26%;
long40 under 5 dB of three-speaker babble 5.59% to 6.90%). Nano and the
2B, the M4 Pro, 2026-12-11, retry off and on:

- 12 splices, 3.57 hours: pk_marks' gaps 7 to 0 (nano) and 4 to 0 (2B),
  in 8 and 6 stretches heard again, 0.50% and 0.37% more audio. With
  the retry on and off the transcripts differ only by the words put back
  (Arabic in that long recording: 74 words for nano and 76 for the 2B,
  the speaker's own repetitions in them; Chinese in a podcast: nano 20).
- An internal set's long English recordings, meetings, podcasts and songs, and
  AliceBench's 12 chapters, 5.5 hours: nano heard nothing again and every
  WER is as without it (the long recordings 12.40%, the meetings 17.77%, AliceBench
  1.24%), nor did it on long40, long300 and long40 under 10 and 5 dB of
  babble. The 2B heard one stretch again, 10.97 s of one of the meetings,
  18.90% to 18.88%.

A chunk that now holds Chinese and English words, a retry's or the
speaker's own, keeps a word to each Chinese character or kana even where
its Latin letters are more (core/cohere_align.c, co_tok_words); before,
the chunk's count of the two decided, and 27 to 58 Chinese characters ran
together as one word on the -zh splices.

## Verbatim or clean

The prompt's other place is the style: `<|verbatim|>`, piquito-c's
default, or `<|clean|>`, `--clean`. Nano, English told, 2026-12-08:

- 28 conversational talks (1.6 hours, outside the tree): 16 351 words
  verbatim, 15 760 clean. Of the 605 taken out, 290 are "uh" and "um",
  111 the words of 55 "you know", 34 of 17 "I mean", and most of the
  rest a repeated word's second saying ("the the", "I I", "and and");
  14 words are new.
- long40, read speech with nothing of the kind: 23 842 words for 23 856,
  WER 1.96% for 1.90%.

It does what it says, and is the caller's taste: verbatim stays the
default, since a transcript that leaves words out is the wrong one to
find a word's time in. The words' times of a clean transcript are not
compared with anything.

## The recording's cut

The cut is Piquito's, the transcriber's (core/transcribe.c): the VAD's
pauses, chunks of 30 s at most, the silence between them not heard. The
checkpoint's processor has no VAD: it cuts audio past 30 s at the quietest
tenth of a second in the last 5 s of each 35 s, and the model hears
everything. On long recordings the two write the same, and neither has
this model write words where there is no speech.

WER against LibriSpeech's texts, English told, 2026-12-08. piquito-c is
this tree's int8 on the 9950X (avx512-vnni) with its own cut;
"transformers" is the checkpoint in float32 on a GPU with the processor's
cut and no dither, so its column differs in the numbers too, by what "The
quantization" measured (2.20% against 2.23% on test-clean). long40 is
models/corpus/long40, 40 recordings of 1.4 to 5.3 minutes, 154 minutes and 23 874 words. The
others are made from 12 of them and are not in the tree: `gapless` has
every frame the VAD calls quiet taken out, `babble5` six other recordings
summed 5 dB under, `songbed10` and `songbed0` a song under the speech at
10 and 0 dB, `musicgaps` each pause replaced by 1.5 to 6 s of a song, and
`inst` is seven instrumental pieces, 19 minutes with no speech at all.

| set       | nano, pktito's cut | nano, transformers | 2B, pktito's cut | Parakeet v2 | Parakeet v3 |
| --------- | ------------------ | ------------------ | ---------------- | ----------- | ----------- |
| long40    | 1.90%, 345 chunks  | 2.00%, 303         | 1.70%            | 1.99%       | 2.12%       |
| gapless   | 2.64%, 86          | 2.41%, 77          |                  | 2.30%       | 2.42%       |
| babble5   | 7.68%, 108         | 7.18%, 94          |                  | 10.72%      | 15.18%      |
| songbed10 | 2.92%, 111         | 3.02%, 92          |                  | 3.15%       | 3.20%       |
| songbed0  | 6.50%, 117         | 6.86%, 92          |                  | 18.26%      | 14.75%      |
| musicgaps | 27.95%, 185        | 27.66%, 148        | 14.93%           | 27.12%      | 30.56%      |
| inst      | 0 words, 42        | 0 words, 17        | 0 words          | 0 words     | 11 words    |

- The two cuts are within 0.5 points of each other on every set and
  neither is ahead on all: pktito's on long40, songbed10 and songbed0,
  the processor's on gapless, babble5 and musicgaps. The VAD's makes a
  seventh more chunks (345 against 303 on long40), which costs nothing
  measured here.
- Music alone writes nothing with either: no word in 19 minutes of
  instruments, though pktito's cut hands the model 42 chunks of it. That
  was the case for the processor's cut, a model that invents text in
  what a VAD lets through, and it is not this model's.
- `musicgaps`' errors are the songs' own words, which every model here
  writes (9 007 words against the speech's 7 228); the 2B model writes
  half as many of them.
- Chunks of 35 s at most (`--max-chunk 35`, the model's limit) for the
  default's 30, pktito's cut, nano: long40 1.92% in 300 chunks for 1.90%
  in 345, gapless 2.57% for 2.64%, babble5 7.28% for 7.68%, songbed10
  3.03% for 2.92%, songbed0 6.50% for 6.50%, and no word in the
  instruments. Nothing in it argues for the longer chunk, whose memory
  and whose wait for a first word are a sixth more. `musicgaps` is 23.73%
  for 27.95%, by 279 fewer of the songs' words.
- Under a song as loud as the speech, nano's WER is a third of
  Parakeet v2's (6.50% against 18.26%), and under other speech two
  thirds.

## Speed

tests/data/test.wav, 60 s in three chunks, 180 tokens, a quiet 9950X,
2026-12-07, with the words' times:

|             | 16 threads     | 1 thread      |
| ----------- | -------------- | ------------- |
| Cohere nano | 0.365 s (164x) | 1.068 s (56x) |
| Parakeet v3 | 0.161 s (374x) | 1.239 s (48x) |

Nano's peak is 634 MB, of which the file was 502 (479 since its CTC head is bfloat16). At 16 threads: encoder 0.127 s, tokens 0.191 (1.06 ms each), word times
0.018. At 1: encoder 0.678, tokens 0.264 (1.47 ms), word times 0.076.

Nano's encoder is the smaller, and on one thread the whole run is faster
than Parakeet's. On sixteen it is 2.3 times slower, and half of it is the
tokens. A token is one column through 73 MB of int8 weights, each read
once, and that is the memory's work, not the kernels': two threads read
them as fast as sixteen (1.21 ms a token at 2 threads, 1.09 at 16), and
one core multiplies a column at 164 GB/s of weights from its cache and 55
to 60 from memory (backend/avx2/CLIMB.md, 2026-12-07, which also has the
encoder's climb, from 0.175 s to 0.127 at 16 threads).

The other boards, 2026-12-08, the same recording and `piquito-c bench`,
each writing ref's document byte for byte:

| board (backend)              | nano           | of it the encoder, the tokens | Parakeet v3 --cpu |
| ---------------------------- | -------------- | ----------------------------- | ----------------- |
| M4 Pro (neon-sme), 8 threads | 0.350 s (171x) | 0.205, 0.092 (0.51 ms each)   |                   |
| i9-12900HK (avx2-vnni), 6    | 0.852 s (70x)  | 0.458, 0.282 (1.57 ms)        | 0.745 s           |
| Pi 5 (neon-dp-a76), 4        | 3.90 s (15x)   | 2.22, 1.31 (7.29 ms)          | 3.504 s           |

The threads are a core of every kind but the slowest, and the tokens run
on two of them where a race on a transcriber's first sixteen finds two
quicker, which of these boards is the Pi 5 alone
(backend/neon/CLIMB.md, backend/avx2/CLIMB.md and
backend/neon-dp/CLIMB.md of that day: before them the M4 Pro took
0.54 s, the 12900HK 0.97 and the Pi 5 4.3 to 4.6).

## The larger model

CohereLabs/cohere-transcribe-2.0 goes through the same converter and the
same code: an encoder of 48 blocks of 1280 and a decoder of 8 layers of
1024, where nano is 24 of 768 and 4. Int8 everywhere it was 2139.1 MB, and
with the word times' heads and tables (the boundary head on its
twenty-fifth block) it is 2186.3 MB, its CTC head bfloat16 (2224.7 float32). Before those, the
same 499 recordings against its own float32 run, the same day and machine:
10 transcripts changed, WER 2.04% against float32's 2.02%, log p a token
-0.0136, 11 flips. On the six sets together nano's int8 file is 2.86%,
this one 2.04%, and Parakeet v3's 3.29% (355 of 10801 words).

The file with the heads, 2026-12-07: on the eight other languages against
its own float32 run, 12 of 480 transcripts changed and 14 flips in 24011
tokens, log p a token -0.0182 (nano's file: 26, 27, -0.0323); WER in the
six of them with spaces 2.6% (pt) to 10.5% (ko), each within 0.25 of
float32's. Its word times against transformers' on all fourteen, 979
recordings: 21545 of 22172 words on the reference's frames, 480 off by one
frame, 122 by 2 to 9, 25 by more.

test.wav: 1.23 s on 16 threads (49x; encoder 0.697 s, tokens 0.488 s at
2.71 ms each) and 4.09 s on one (14.7x), 2.3 GB at its peak. Its other
variants were not measured: int8 everywhere is nano's choice carried over,
and held.

On the 9950X at 8c40d9f, after nano's climbs and with the words' times,
2026-12-08: 1.01 and 1.03 s on 16 threads (59x; encoder 0.527 s, tokens
0.42 to 0.44 at 2.34 to 2.43 ms each, word times 0.019).

The other boards, the same day (the file reconverted): the
12900HK (avx2-vnni, its six P cores) and a Pi 5 (neon-dp-a76, four
threads) write the 9950X's document of test.wav byte for byte. The
minute takes the 12900HK 3.03 s (19.8x; encoder 2.30 s, tokens 0.58 at
3.23 ms each) and 2.3 GB at its peak, and the Pi 5 12.7 s (4.7x;
encoder 10.03 s, tokens 2.25 at 12.42 ms): it runs in the Pi's 4 GB and
is not what one would run there.

## What a climb has, and would start from

Done, on the 9950X (backend/avx2/CLIMB.md, 2026-12-07): the CTC head for
the transcript's rows alone; the queries' and keys' pass 16 frames an
item; the residual added by the last product's kernel; a norm, or the
feed-forward's gate, and its quantize as one item; the subsampling 8
frames an item (2 since 2026-12-08: 1.1% of a Pi 5's minute, 1.6% of the
9950X's, backend/neon-dp/CLIMB.md). Tried and rejected: a token's products with each thread
its own rows of every matrix, faster on the 9950X's two caches and slower
on a 12900HK.

None of those was measured apart on Arm: the M4 Pro, the Pi 5 and the
12900HK have the whole run's times above, and the two changes to the
threads that came of them. Not tried:

- the encoder on Arm, which is 2.12 s of the Pi 5's 3.72. Its passes are
  timed there (backend/neon-dp/CLIMB.md, 2026-12-08), the subsampling's
  items are its one gain, and the gate inside the product's tiles was
  tried from core and is level;

- the products are no faster at 16 threads than at 8 (0.092 s of the
  encoder's 0.127), where Parakeet's gain a fifth;
- the RMS norm and the head norm of queries and keys are C in core, in
  PK_LANES order; they want a kernel in backend/kernels.h;
- the feed-forward's gate and up products read the same int8 input and
  could be one product of 2F rows with the SiLU and the multiply in its
  tiles;
- a token's pool runs: q, k and v as one, gate and up as one, the
  attention of one query on the calling thread, about 0.1 ms of 1.06;
- the subsampling recomputes an item's edge rows, and holds 4.4 MB a
  thread where core/encoder.c's three rows stay in L2.

## What a merge still needs

- The transcriber is pk*asr, as any recognizer's (docs/API-1.0.md):
  pk_asr_new takes this model, pk_asr_run a pk_ask with its language and
  style, and what it hears is a pk_heard as Parakeet's, its words' times
  the alignment's, in samples (multiples of 160, 10 ms). So --json, --speakers, --stream, sentences and
  subtitles are the CLI's one path, and tests/data/test.cohere-nano.json
  is ref's document, which avx512-vnni (9950X), avx2-vnni (12900HK),
  neon-sme (M4 Pro) and neon-dp-a76 (Pi 5) write byte for byte,
  2026-12-08. Still this family's alone: piquito-c bench's
  stage times, and the pk_cohere*\* names, which docs/API-1.0.md retires.
- Chinese characters in byte pieces have no time of their own (above,
  "Text that is not European"): 15% of nano's Chinese words on FLEURS.
- Chinese subtitle lines break between any two characters, with no
  dictionary to say where a word ends.
- Sentences: the rule's frame counts are scaled to 10 ms, and a period has
  no time of its own here, so an abbreviation's period is judged by the
  pause after it alone. On long40 (`tests/sentcheck --eval`, nano,
  2026-12-08) 1444 ends at every mark become 1391 sentences: 12 joined at
  a ? or ! before a small letter, 14 at a period before one, and 33 at an
  abbreviation's period, every one of them a title's or an initial's
  (Mr., Mrs., Dr., "Littleburn W. Boggs"), which this model writes with
  the period Parakeet mostly leaves out (5 and 7 there). Of 34 periods
  shaped like one, the one that ended a sentence did ("C. B. | I cannot
  deny", a pause of 170 ms). Not read against the texts in the other
  languages.
- --stream: the stretches are heard as Parakeet's are, and the 1000 ms
  pause chosen on Parakeet's WER holds for this model, which the pause
  moves less. long40, `--stream --pause`, 2026-12-08 (the file whole:
  nano 1.90%, v2 1.99%):

  | `--pause` | 300   | 500   | 700   | 1000  | 1500  | 2000 ms |
  | --------- | ----- | ----- | ----- | ----- | ----- | ------- |
  | nano      | 2.22% | 2.11% | 2.05% | 2.01% | 1.99% | 1.98%   |
  | v2        |       | 2.29% |       | 2.06% |       | 1.91%   |

- `make check`: the Python half holds the nano file to transformers'
  tokens where tools/cohere_golden.py's no-dither run is
  (`COHERE_GOLDEN`, models/corpus/cohere-nano-nodither.jsonl): 14 of 499
  recordings may differ, the int8 file's count against that run on
  2026-12-08, and one more fails
  (tools/cohere_quantcheck.py `--changed-at-most`). There is no numpy
  float64 reference of Cohere's as tools/piquito_tools/reference.py is
  Parakeet's: the reference is transformers' own run, which needs torch
  to make and nothing to check against.
