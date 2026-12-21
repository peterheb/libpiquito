# The 1.0 shape: one transcriber, any recognizer

A proposal, on the branch `cohere`, 2026-12-07. pktito's API, its JSON and
its model file were written round one recognizer, Parakeet TDT. Two more
families now run on the engine, each behind an API of its own: Cohere
Transcribe 2 (`pk_cohere_*`, this branch) and Qwen3-ASR (`pk_qwen_*`, the
branch `qwen`). This is the shape that holds all three and the next one,
to break things once, before 1.0. What is built is marked at the end.

## What the three families make different

|                         | Parakeet TDT                            | Cohere Transcribe 2                              | Qwen3-ASR                                        |
| ----------------------- | --------------------------------------- | ------------------------------------------------ | ------------------------------------------------ |
| a token's time          | its encoder frame and a duration, 80 ms | none; the aligner gives each a 10 ms frame       | none                                             |
| a word's time           | its tokens'                             | two heads on the encoder and an alignment, 10 ms | a second model file (a forced aligner), 80 ms    |
| a word                  | tokens grouped at U+2581                | the same, but a token in ja and zh               | split from the text; a character in CJK          |
| a piece                 | UTF-8                                   | UTF-8, or one byte (`<0xNN>`)                    | raw bytes, part of a character at times          |
| what the caller may say | nothing                                 | language, or none; verbatim or clean             | language, words to expect                        |
| the language of a chunk | guessed from its words (25 languages)   | asked, or the model's                            | asked, or the model writes it                    |
| a chunk                 | 30.72 s by measurement, no limit        | 35 s at most                                     | 30.72 s                                          |
| streaming               | yes                                     | no                                               | no                                               |
| silence                 | writes nothing                          | not measured                                     | writes a word: chunks without speech are skipped |

So nothing downstream may be written against tokens: not their times, not
their grouping into words, not their text one at a time. What every family
can give is a chunk's text, its language, and its words, each a span of
that text with a start and an end.

## The rules

1. One transcriber, `pk_asr`, for every recognizer. What differs between
   families is data the model declares (`pk_model_caps`), never a second
   set of functions. No public name carries a family's name except an
   accelerator's (`pk_asr_use_ane`).
2. A result is a chunk's text, language and words. Tokens are there for
   who wants them, with what times the family has, and no promise that one
   is printable alone.
3. One unit of time in the API: samples of the recording, at
   `pk_model_rate`. A frame is a family's own business; NeMo's frame is a
   token's start / 1280 for who checks against NeMo.
4. One spelling of a language: a BCP 47 code ("en", "zh"). A converter
   maps its checkpoint's names; the file's `languages` is codes.
5. Everything a caller stores carries what made it: each model's name and
   its file's digest, the options asked, the engine's version.
6. A caller asks a model what it can do, and an option a model cannot
   take is refused with a reason, never ignored.

## The API

```c
/* What a model is and can do, from its file: nothing here is inferred
 * from the architecture's name by a caller. */
typedef enum { PK_TASK_ASR = 1, PK_TASK_DIAR, PK_TASK_EMBED, PK_TASK_ALIGN } pk_task;
typedef struct {
    pk_task     task;
    const char *family;         /* "parakeet-tdt", "cohere-asr", "qwen3-asr" */
    const char *id;             /* SHA-256 of the file's data (its weights, from data_off on), as its header records it, 64 hex digits: what a stored result names */
    const char *languages;      /* "en de fr ...", codes; NULL for a task with none */
    int    takes_language;      /* 0 no; 1 may be told; 2 must be told */
    int    tells_language;      /* the model says a chunk's language itself */
    int    takes_context;       /* words to expect */
    int    styles;              /* a bit for each pk_style it writes in */
    int    word_times;          /* 0 none; 1 its own; 2 with an aligner's file (pk_asr_use_aligner) */
    int    streams;             /* pk_stream takes it */
    int    fast_mode;           /* pk_asr_set_fast_mode changes something */
    double time_step_s;         /* what its times are multiples of: 0.08, 0.01 */
    double chunk_s, max_chunk_s;/* the chunk it is measured at, and the most it takes (0: no limit) */
    int    retry, context;      /* pk_transcribe_defaults' for it */
} pk_model_caps;
void pk_model_caps_get(const pk_model *m, pk_model_caps *out);

/* What a caller may say about a recording. NULL and 0 are "the model's
 * own": pk_asr_check says why a model cannot take a value. */
typedef enum { PK_STYLE_DEFAULT = 0, PK_STYLE_VERBATIM, PK_STYLE_CLEAN } pk_style;
typedef struct {
    const char *language;       /* a code of the model's languages, or NULL */
    const char *context;        /* words to expect, or NULL */
    pk_style    style;
} pk_ask;
int pk_asr_check(const pk_model *m, const pk_ask *ask, char *err, size_t errlen);

/* A word: a span of its chunk's text, and when it was said, in samples
 * from the chunk's first. start -1: the model has no time for it. */
typedef struct {
    int32_t text, len;          /* bytes of the chunk's text */
    int32_t start, end;
    int32_t tok, ntok;          /* its tokens, where the family's words are made of them; else 0, 0 */
} pk_word;
typedef struct { int32_t id, start, end; } pk_tok;      /* -1, -1: no time of its own */

/* What was heard in a stretch: pk_asr_run's, and each chunk's. */
typedef struct {
    const char    *text;        /* UTF-8, NUL-terminated */
    size_t         text_len;
    const char    *language;    /* asked, or the model's own, or NULL: not known */
    const pk_word *words;
    long           n_words;
    const pk_tok  *toks;
    long           n_toks;
} pk_heard;

long pk_asr_run(pk_asr *a, const float *x, size_t n, const pk_ask *ask, pk_heard *out);

typedef struct {
    pk_ask ask;
    double max_chunk_s;
    int    retry, context;
} pk_transcribe_opts;
void pk_transcribe_defaults(const pk_model *m, pk_transcribe_opts *o);   /* the model's, not Parakeet's */

typedef struct {
    size_t   i, n;
    pk_seg   at;
    pk_heard heard;             /* times from at.start */
    int      retried, provisional;
    int64_t  done, total;
} pk_chunk_out;

/* A recognizer whose word times are another file's (word_times 2) */
int pk_asr_use_aligner(pk_asr *a, const pk_model *aligner, char *err, size_t errlen);
```

`pk_asr_transcribe`, `pk_asr_run_chunks` and `pk_steps_*` keep their
shapes with these types; `pk_steps_put` takes a `pk_heard`. What works on
a transcript takes text and words, not a model and tokens:

```c
long pk_sentences(const char *text, const pk_word *w, size_t n, const int32_t *speaker,
                  const char *lang, int done, pk_sentence *out);
long pk_captions(const char *text, const pk_word *w, size_t n, ...);
const char *pk_language_guess(const char *text, const pk_word *w, size_t n);   /* was pk_language */
```

Gone: `pk_text` and `pk_words` (a chunk has its text and words),
`pk_model_frame_seconds` for a recognizer (`time_step_s`),
`pk_chunk_out.at_frame`, `pk_model_info`'s transducer fields from the
public header (`piquito-c info` prints from the file), every `pk_cohere_*`
and `pk_qwen_*` name, `pk_model_cohere`, `pk_model_speakers` and
`pk_embed_dim` as the way to tell a task (`caps.task`). `pk_piece` stays
for printing a token, as bytes with a length.

`pk_speakers` takes words' times in samples, not a frame's length in
samples. `pk_diar_save`'s state and a stored voice begin with the id of
the model that made them, and are refused by another's by that, not by a
size that happens to differ.

## The model file

- Tensor types: `PK_F32 0, PK_Q8 1, PK_I32 2, PK_BF16 3, PK_U32 4`: bf16
  is the Cohere CTC head's (c895d0f), which took 3 in the files 1.0
  publishes, so Qwen's unsigned tables, 3 on the branch, are 4.
- Piece types: 1 to 5 as SentencePiece's, and `PK_PIECE_BYTE 6`, a piece
  that is raw bytes and may be part of a character. Cohere's `<0xNN>`
  pieces become that one byte in the file, and Qwen's byte-level pieces
  are type 6 too; one decoder (bytes joined, then checked as UTF-8) serves
  both.
- Every file says, as metadata the validator requires: `task`, `family`,
  `languages` (codes; a recognizer's), `source_sha256`, `license`,
  `pktito_min`. The embedders' `checkpoint_sha256` becomes
  `source_sha256`.
- What `pk_model_caps` says is params in the file where a converter
  knows it (the chunk a model is measured at, its limit, its time step),
  so a new family is a converter and a binder, not an edit to every `if
(arch ==`.

## The JSON document, "piquito/1"

It follows pktito/1. The product is Piquito from 1.0, and the name's
change starts the count again: piquito/1 is the second shape, and
piquito-stream/1 and piquito-speakers/1 go with it.

```json
{
  "format": "piquito/1",
  "engine": {"version": "1.0.0"},
  "file": "talk.wav", "duration": 60.0,
  "models": {
    "recognizer": {"name": "...", "id": "sha256...", "family": "cohere-asr"},
    "aligner":    null,
    "diarizer":   {"name": "...", "id": "..."},
    "embedder":   {"name": "...", "id": "..."}
  },
  "asked": {"language": null, "style": "verbatim", "context": null,
            "max_chunk": 30.0, "retry": false, "context_cut": false, "fast": false},
  "language": "de",
  "times": {"step": 0.01, "from": "aligner"},
  "speakers": [...],
  "segments": [{"start": 0.02, "end": 2.21, "speaker": 1, "language": "de",
                "text": "...", "words": [{"word": "...", "start": 0.02, "end": 0.31}]}],
  "captions": [...],
  "marks": [{"start": 403.1, "end": 475.6, "kinds": ["gap"], "unheard": 72.0}],
  "chunks": [{"start": 0.0, "end": 19.4, "gap": 0.3, "language": "de",
              "first_word": 0, "words": 41, "retried": 0}],
  "run": {...}
}
```

Against pktito/1: `models` with ids where `model` and `diarizer` were
names; `engine.version` always, not under -v alone; `asked`, every option
that shaped the transcript; `language` the recording's, and each chunk's
and segment's where a model tells it; `times`, how fine the times are and
where they came from, with `"from": null` and no `start`/`end` where a
model has none; a chunk's `tokens` under -v alone, each `{"id", "start",
"end"}` with `"bytes"` in hex where a piece is not UTF-8 alone. `--stream
--json` begins with a line `{"format": "piquito-stream/1", "models": ...,
"asked": ...}` before its stretches. `piquito-c speakers --json` is
"piquito-speakers/1", its own name for its own shape.

## Text that is not European

Found by the same look, and not model-swap breakage but the same class:
`pk_sentences` ended a sentence at `. ? !` and the ellipsis alone (no 。？！),
`pk_captions` measured a line in graphemes of Latin, Greek and Cyrillic
and broke it at spaces, and `pk_language_guess` knew 25 languages. With a
model that writes Japanese these gave one sentence a recording and a
space between a line's characters.

Built (2026-12-08; docs/COHERE.md, "Text that is not European", has the
measurements): the functions' shapes are as above but for one field,
`pk_tword.glued`, 1 where no space goes between a word and the one before
it, which a caller joining a line's words reads. `pk_sentences` knows
Japanese's, Chinese's and Arabic's marks and Vietnamese's letters;
`pk_captions` has a line and a reading rate for "ja", "zh" and "ko" and
breaks Japanese before a phrase; `pk_language_guess` tells ar, ja, ko, vi
and zh by their writing.

## The catalog (models.json), for PKT-59

Peter, 2026-12-07, for 1.0: Manage models lists every model; the first
run picks the best model for the person's language; each model shows its
vendor and release date. Built in the engine, 2026-12-08, as far as the
published models go ("What of it is built" below). The shape:

```json
{
  "name": "cohere-transcribe-2.0-nano",
  "task": "transcribe",
  "family": "cohere-asr",
  "by": "Cohere",
  "released": "2026-..",
  "languages": ["ar", "de", "..."],
  "measured": {
    "de": {
      "wer": 0.0,
      "set": "fleurs-de_de test",
      "at": "2026-12-..",
      "edition": "cpu"
    }
  }
}
```

- `by` is there already and is the vendor. `released` is the date the
  vendor published the checkpoint (ISO 8601, a day or a month), which a
  converter cannot know and a person writes once.
- `family` is the file's, so an app tells what a model can be asked
  without loading it; tools/catalog.py checks it against the .pkf, as it
  does the licence and the languages.
- `measured` is one row a language the model was measured in: the error
  rate (WER, or CER where `set` says so: ja, zh, ko), the set, the date
  and the edition it was measured on. It is written by the tool that
  measures (tests/wercheck.py over tools/corpus.py's sets), never by
  hand, and a language with no row was not measured.
- `everyday` is a transcriber's error rate in each language on an
  internal set of everyday recordings, each recording's errors counted up
  to its words, and `meter` its accuracy there as the apps draw it: the
  part of its gap to the language's most accurate model the recordings are
  sure of (the 5th percentile of a paired bootstrap) and the units that
  gives, 5 less the lines of 1, 2.5, 5 and 10 errors in 100 it is over.
  Both are written by `tools/catalog.py --everyday` from the set's
  aggregate table and named by the file's `everyday` block (what measured
  them, and the day). `speed` is a transcriber's real-time factor on each
  class of device (an NPU, Core ML's or QNN's; a GPU; a computer's CPU of
  8 logical CPUs or more, a smaller one's, a phone's): a CPU class's
  slowest device measured, an NPU class's reference device (the iPhone 16e
  for Core ML, the Galaxy S24 Ultra for QNN), with its record, or an
  estimate marked as one. An Arm
  computer that is not a Mac, with no GPU a transcriber runs on and no NPU
  QNN runs on, is a small one whatever its count. An NPU
  edition may carry `fast_memory`, the GiB a device must report for the
  rule below to give it its class's speed.
- The recommendation is a rule, not a field, over the languages someone
  speaks, the first the one they speak most. Of the stable transcribers
  with an edition that runs here (`ed_choose`), those offered for the
  most of the languages, the first language breaking a tie; of those, the
  ones that run well here, 2 bolts or more (20x real time; 3 at 60x); of
  those the most accurate, by its units in the first language, then over
  the others; then the most bolts the list shows (below), the smaller
  download (within 1% one size), the later released. Where none runs well, the fastest, then the
  most accurate. The result says why (the only model, a more accurate one
  slow here, the fastest where none runs well, the most accurate, the
  fastest of the most accurate, the smallest of those) and names the
  languages it lacks, so an app can say why in a sentence; `ed_units` and
  `ed_bolts` give the figures an app's list shows for every model.
  A device can carry the speed probe's estimates (`ed_device.probed`,
  core/probe.h), which `ed_speed` takes over models.json's for the CPU's
  editions; "runs well" is still 20x of that speed. A list then shows
  the library's `pk_probe_bolts` of each model's speed beside the fastest
  of the list's (core/probe.h, docs/PROBE.md), and those are the bolts
  `ed_best` breaks a tie by and calls one model faster than another by,
  so the reason agrees with the list. core/editions.c holds the rule and
  tests/editioncheck holds it to tables, as it does `ed_choose`, so
  piquito-c and the apps recommend the same model on the same speeds:

```c
ed_pick ed_best(const ed_model *catalog, int n, const char *const *languages, int n_languages,
                const ed_device *d, int (*can_run)(const ed_edition *));
int ed_units(const ed_model *m, const char *language);
double ed_speed(const ed_model *m, const ed_edition *e, const ed_device *d);
int ed_bolts(const ed_model *m, const ed_edition *e, const ed_device *d);
```

On models.json (2026-12-20) that is nano for English, German, Spanish,
French, Italian, Dutch, Japanese, Korean and Vietnamese, 5 units in each
and the fastest or smallest of those with 5; the 2B for Chinese, Greek,
Polish, Portuguese and Arabic where it runs well (Core ML on an 8 GB
device, QNN, a GPU: 82.6x on an iPhone 16e, 51.8x on an S24, 44.1x on a
Surface Pro 8's Iris Xe), and nano elsewhere
(21.7x on a Pi 5), or GigaAM for Portuguese on a 6 GB iPhone and on a
computer's CPU; GigaAM for Russian and Romanian where it runs well (Core
ML, QNN, a GPU, a computer's CPU: 27.7x on a Surface Pro 8), and Parakeet
Ultra elsewhere (a phone's CPU, where GigaAM runs at 13.8x on the S24; a
small computer, where Ultra is the faster of two that do not run well); GigaAM alone for its eleven CIS languages;
Ultra for the European languages only Parakeet lists. The 2B's Core ML
edition carries `fast_memory` 7: an 8 GB iPhone or iPad
reports a little under 8 GiB (the 16e 8,095 MB, the M1 iPad Pro 7,904) and
a 6 GB one under 6. On the 16e the 2B peaks at 2,468 MB with 1,173 MB of
the app's allowance left. core/editions.h has the numbers behind each
clause, and tests/best.tsv the answer on each device.

A model may withhold some of the languages its file lists (models.json's
`withheld`, each with the measurement that says why): ed_best and the
app's mirror of it pass over it for them, Manage models does not list it
under them, and it still runs on them when named. Since 2026-12-10
Parakeet v3 and Ultra withhold Greek, where they measure 33.5-36.9% on
FLEURS against Cohere's 4.9-8.4%, and GigaAM withholds Dutch, where it
writes speaker labels no one said in 56 of 157 broadcast clips of the
everyday set.

A transcriber a release adds may carry `announce`: the app version it
came in (`since`), the languages the app's start screen names it to, and
why. The app says it once (Not now holds), to someone whose first
language is one of those, who last ran a version before `since`, and for
whom it is the recommended model, not downloaded, and more accurate
there than the model in use; nothing is downloaded. The languages are
chosen by hand each release, so that every new model gets a decision on
who is told: GigaAM, since 1.1.0, is announced for Russian and Romanian,
where a paired bootstrap on the everyday set puts it 2.26 and 4.77
points of error under Ultra (95% intervals 1.79 to 2.76 and 3.85 to
5.59), and not for Portuguese, where nano's interval with it runs from
0.99 over to 0.23 under.

### What of it is built (2026-12-08)

- models.json takes `released`, `family` and `measured`, and
  tools/catalog.py holds them to their rules: a row is of a language the
  model lists and an edition it has, every model's row for a language is
  of the same set (so two rows compare), and `family` is the .pkf
  header's architecture where models/ holds the file. `python3
tools/catalog.py --measured MODEL LANGUAGE wer|cer RATE SET DATE
EDITION` writes a row. A rate is a fraction (0.0192), not the 0.0 of the
  sketch above's percent.
- core/editions.h: `ed_model` has `by`, `released`, `family`, `languages`
  and its rows; `ed_best(catalog, n, language, device, can_run)` is the
  rule, as written above, with the spread a constant, `ED_BEST_SPREAD`,
  0.1 point. tests/editioncheck holds it to tests/best-rules.tsv (seven
  made-up models, a row for each clause) and tests/best.tsv (models.json),
  both in make check-c, and written for pktito-app's cargo test to read
  as it reads editions.tsv.
- The five published models have their `family`. The three Parakeets
  have rows from runs of 2026-12-08, each recording whole on the CPU:
  English on LibriSpeech test-clean (v2 1.92%, Ultra 2.04%, v3 2.16%, so
  `ed_best("en")` is v2, Ultra being 0.12 from it), and eight FLEURS dev
  languages for v3 and Ultra, Ultra the lower in each:

  | FLEURS dev | recordings | v3     | Ultra  |
  | ---------- | ---------- | ------ | ------ |
  | de         | 363        | 5.74%  | 4.71%  |
  | el         | 271        | 36.90% | 33.50% |
  | es         | 408        | 3.58%  | 3.16%  |
  | fr         | 289        | 5.09%  | 4.83%  |
  | it         | 391        | 2.75%  | 2.10%  |
  | nl         | 171        | 8.57%  | 7.15%  |
  | pl         | 338        | 6.16%  | 5.71%  |
  | pt         | 386        | 4.81%  | 3.86%  |

  So every language the two share is Ultra's: these eight by their rows,
  and the other sixteen, which have none, by its release, the two listing
  the same 25 languages in files 128 bytes apart. Before Ultra had rows
  the rule gave v3 for each, the one model measured, where pktito-app
  offers Ultra in v3's place. `piquito-c models --all` prints each model's
  vendor and rows.

- piquito-c with several recognizers in models/ and no -m takes
  `--language`'s best of them (`ed_best` over the ones found): v2 for
  `--language en`, v3 for `--language de`, where it stopped and asked for
  -m. A Parakeet is not told a language, so there the flag has chosen
  the model and is the document's language, and is not asked of it.
  tests/check-c.sh holds the choice where both files are.
- `released` is written for four models from their vendors' pages, read
  2026-12-08: Parakeet v2 2025-05-01 and v3 2025-08-14 (each card's
  "Release Date"), Nemotron-3-Diarization 2026-09-23 (its card's), and
  ReDimNet2 2026-03-04 (the day its v1.0.0 release was published on
  GitHub). Parakeet Ultra's card states none; its is 2026-09-23, the day
  of its repository's one commit, which holds the weights.
- tests/wercheck.py writes a row itself: `--retry --measured LANGUAGE SET`
  calls `catalog.py --measured` with the WER it found, SET and the count
  of recordings, the day, and the CPU's edition. A row on another set than
  the language's other rows is refused by the catalog's check (tried
  2026-12-08: v2's 200-recording sample against v3's test-clean row).
- Not built: pktito-app's editions.rs, which mirrors core/editions.c; and an entry
  for any Cohere or Qwen file, none being published.

### An aligner in the catalog (built with step 4, 2026-12-08)

A Qwen recognizer's word times are a second file's, so the catalog says
which:

```json
{"name": "qwen3-fa-0.6b", "task": "align", "family": "qwen3-asr", "by": "Alibaba Cloud", "...": "..."},
{"name": "qwen3-asr-0.6b", "task": "transcribe", "family": "qwen3-asr",
 "word_times": {"from": "qwen3-fa-0.6b"}}
```

- An aligner is a model of its own, task `align` (`ED_ALIGN`,
  `PK_TASK_ALIGN`), with the CPU's edition alone and its licence and
  source as any other: one aligner serves every recognizer that names
  it, and is downloaded once. Its size is its own entry's.
- A recognizer whose `pk_model_caps.word_times` is 2 names the aligner
  it takes in `word_times.from` (`ed_model.word_times_from`,
  `ed_aligner`). Without that file it still transcribes (`--no-align`:
  text and sentences, no word times, so no captions and no speakers by
  word), and Manage models can say what the second download buys and
  what it weighs before it is taken.
- tools/catalog.py holds `word_times.from` to an aligner of the same
  catalog and, where both say one, the same family. tests/editioncheck
  holds `ed_aligner` to two made-up models, and an aligner out of
  `ed_best`. `piquito-c models --all` says which aligner a model's word
  times are from.
- Not built: piquito-c finding the aligner by the catalog (it looks for
  qwen3-fa-0.6b.pkf beside the model, or takes `--align`), and the app's
  side.

Nothing of Cohere's or Qwen's is in models.json: an entry is a file on
models.piquito.net with its bytes and digest, and none of these files is
published.

## What is built (branch `cohere`, 2026-12-07)

Steps 1 to 3 of the order below:

- `pk_model_caps_get`, `pk_ask`, `pk_asr_check`, `pk_transcribe_defaults(m,
o)` and `pk_transcribe_opts.ask`; a Cohere model inside `pk_asr`; the
  CLI's one path, with what a model cannot take refused.
- `pk_heard`, `pk_word` and `pk_tok` in samples, from `pk_asr_run(a, x, n,
ask, &heard)`, `pk_asr_run_chunks`, `pk_steps_put` and each
  `pk_chunk_out`. `pk_text`, `pk_words`, `pk_asr_ask`, `at_frame` and
  every `pk_cohere_*` name are gone from pktito.h. Frames stay inside the
  engine (`pk_ftok`).
- `pk_sentences`, `pk_captions` and `pk_language_guess` on words;
  `pk_speakers` without a frame.
- "piquito/1", "piquito-stream/1" and "piquito-speakers/1" from piquito-c.

Against the sketch above, as built:

- `pk_word` has `said`, the end of its letters: what its closing marks
  were given is `end - said`, which `pk_sentences` reads where it read a
  token's duration (the same sentence ends on long40 and FLEURS,
  core/sentences.c).
- What works on a transcript takes `pk_tword {text, start, end, said}`, a
  word with its own text and times in milliseconds of the recording, not
  a chunk's text and `pk_word`s: a transcript's words come from many
  chunks, each with its own text and its own zero. `pk_twords` makes them
  of a chunk.
- The ask is a parameter of `pk_asr_run` and `pk_asr_run_chunks`, and no
  state of the transcriber's a caller sets.
- `takes_language` is 0 or 1 (no model must be told), `word_times` 0 or 1
  until an aligner's file exists, so `times.from` is "recognizer" or
  null, and `models` has no `aligner` or `embedder` yet. `streams` is 1
  for Cohere, since piquito-c's stream is `pk_asr_run` on each stretch
  between pauses and asks nothing more of a model.
- piquito-c writes each chunk's `tokens` always, not under -v alone:
  tests/data's documents hold every backend to ref's token ids and times
  through them. Each is `{"id", "piece", "start", "end"}`, or with
  `"bytes"`, in hex, for `"piece"` where a piece is a byte of a character
  and no text alone.
- No chunk or segment has a `language`: no model here tells one. The
  document's is the one asked for, or the guess.
- `asked.context_cut` is the transcriber's `context`; `asked.context`,
  the words to expect, is null until a model takes them.
- The caps are a table in core/model.c by family, and stay one: every
  figure in it is the family's code's (the 35 s a Cohere chunk may be is
  what core/cohere.c's working memory is sized for) or pktito's own
  measurement, and no two files of a family differ in one. A file that
  does would bring its figure as a param then.
- The file (step 3): `pktito_min` is read in every file that has one, and
  a later release's file is refused by it. A "cohere-asr" file, none of
  which is published, must say its `languages`, `license`,
  `source_sha256` and `pktito_min`, and its byte pieces are the one byte
  each (`"bytes"`, in hex, in a document's tokens). Its task and its
  family are the header's `arch`, which every file has, and are not
  asked for again as metadata. Parakeet's, the
  diarizer's and the embedders' files are published and are read as they
  are: `checkpoint_sha256` stays the embedders' name for their source's
  digest, and none is required to say more than it does.
- A diarizer's saved state begins with its model's id and is refused by
  another's. A voice is the caller's array of numbers and has no format
  of the engine's: a caller that stores one stores `pk_model_caps`' id
  of the embedder beside it.
- `PK_TASK_ALIGN` and `pk_asr_use_aligner` are not built: no file is an
  aligner alone until `qwen` is rebased.

## Order of work

1. `pk_model_caps`, `pk_ask`, `pk_heard`; Cohere inside `pk_asr`;
   `pk_transcribe_defaults` per model; the CLI one path; piquito/1.
2. Sentences, captions and the language guess on text and words; CJK
   sentence ends and caption lines.
3. The file: metadata required, tensor and piece types as above, caps as
   params; ids in diarizer state and voices.
4. `qwen` rebased onto it: its engine behind `pk_asr`, its aligner
   through `pk_asr_use_aligner`.
5. pktito-server and the apps on the new shapes (the Mac session's, after
   0.9.9).

### Step 4, as the branches stand (2026-12-08)

Done since, on this branch: "Step 4, the merge" and "Step 4, Qwen in
pk_asr" below say what was built, and docs/QWEN.md what was measured.
What follows is the state the merge started from.

`qwen` (e6c452f, nine commits from be9c1f0, 5338 lines) is not rebased
here: it is another session's, and is left as it is. A merge of it into
`cohere` conflicts in nine files (`git merge-tree`): Makefile,
core/asr.c, core/cli.c, core/model.c, core/model.h, core/pkf.h,
core/pktito.h, tools/pktito_tools/cli.py and tools/pktito_tools/pkf.py.
What each meets:

- core/pkf.h, core/model.c: its `PK_U32 = 2` is this branch's
  `PK_I32 = 2`, a Cohere file's tables. One of them moves; the rule
  above gives Qwen's 3, and its three tiny files and converter change
  with it. Its pieces are raw bytes of any length, NUL among them, under
  types 1 to 5; here a piece that is not UTF-8 alone is type 6 and one
  byte. The validator needs one rule for both: type 6 of any length,
  NUL allowed, and no piece of another type that is not UTF-8.
- The file's metadata: a "qwen3-asr" file is not published either, so it
  takes the rule a Cohere file has (`languages`, `license`,
  `source_sha256`, `pktito_min`), and `validate_meta`'s `whole` becomes
  "not one of the three architectures published before it".
- core/pktito.h: `pk_qwen`, `pk_qwen_opts`, `pk_qwen_word`,
  `pk_qwen_chunk` and `pk_qwen_transcribe` are a second transcriber. Its
  options are `pk_ask`'s (`language` as a BCP 47 code where it has
  "Chinese", `context`, and `max_new` a cap a caller does not set); its
  words are `pk_word`s in samples with `glued` from their bytes, as
  Cohere's; `raw_times` is a state of the aligner's, not a caller's ask.
  `pk_model_is_qwen` and `pk_qwen_is_aligner` are `pk_model_caps`' task.
- core/asr.c: `pk_asr_new` hosts it as it hosts Cohere (`m->co`), and
  `pk_asr_use_aligner` gives a recognizer without word times the
  aligner's, which is where `PK_TASK_ALIGN` and `times.from` =
  "aligner" are first needed.
- core/cli.c: its 382 lines are a path of its own for one family; with
  the above they go, as Cohere's did (d9c5216).
- core/transcribe.c, core/vad.c: its 17 lines merge without conflict and
  are to be read against the cut this branch measured for Cohere
  (docs/COHERE.md, "The recording's cut").

### Step 4, the merge (branch `cohere-qwen`, 2026-12-08)

`cohere-qwen` is `cohere` with `qwen` (e6c452f) merged in; `qwen` itself
is as it was. This much is done, and `make check-qwen` passes on it:

- One file format for both. `PK_I32` stays 2 and Qwen's `PK_U32` is 3
  (4 since the rebase onto 1.0, where bf16 is 3),
  each refused outside its own architecture's files. A "qwen3-asr"
  file's pieces stay raw bytes under types 1 to 5 (`validate_vocab`'s
  `raw`), not type 6: the one rule for both sketched above would have
  changed every Qwen piece's type and the BPE's reading of them, for a
  validator no simpler. A "qwen3-asr" file says its `languages`,
  `license`, `source_sha256` and `pktito_min` or is refused;
  tools/piquito_tools/qwen.py writes `pktito_min`, and the three tiny
  files are written again. A Qwen .pkf converted before this is refused
  (its merges are type 2) and is converted again.
- piquito-c: one `-m`, the diarizer's model by `--diarizer`, and
  `--language` one flag for both families (a code for Cohere, a name
  for Qwen). `--max-chunk` unset is the model's own, 30.72 s.
  `pk_speakers` takes the words' samples and no frame.
- The transcripts of the tiny models are the bytes `qwen`'s own build
  writes: text, `--json`, `--srt`, `--raw-times --vtt`, `--no-align`,
  and with a diarizer text, `--json` and `--vtt`, on tests/data's two
  recordings. The real checkpoints are not on this machine, so the
  merge is unmeasured on them.

With the real 0.6B checkpoints (downloaded and converted here), the
merge writes what `qwen`'s own build writes on 23 recordings, words and
times included (`--json`).

### Step 4, Qwen in pk_asr (branch `cohere-qwen`, 2026-12-08)

Built on the merge; docs/QWEN.md, "In pk_asr", has the measurements.

- `pk_asr_new` takes a Qwen recognizer and hosts it as it hosts Cohere:
  a chunk is `qw_chunk`'s tokens in 10 ms steps, the text's own tokens
  with the aligner's words' times. `pk_ftext` and `pk_fwords` have a
  Qwen model's text and words (`qw_tok_text`, `qw_tok_words`).
- `pk_asr_use_aligner(a, model, err, errlen)` and `pk_asr_has_aligner`;
  `PK_TASK_ALIGN`; `pk_model_caps.word_times` 2. An aligner's model is
  no recognizer's (`pk_asr_new` NULL, `pk_asr_check` says so).
- `pk_ask.context` reaches a model that takes one (`takes_context`), and
  `pk_ask.language` is a code for Qwen too. `pk_heard.language` from
  `pk_asr_run` is the language Qwen says it heard where none was asked;
  `pk_asr_transcribe`'s chunks do not carry it yet.
- `pk_qwen_*` are out of core/piquito.h (core/qwen.h, for the checks);
  `pk_qwen_transcribe`, its chunk type and `raw_times` are gone, and
  piquito-c's Qwen path with them (core/cli.c is 304 lines shorter): `--align`, `--no-align`
  and `--context` stay, `--raw-times` does not, and the JSON is
  piquito/1 with `"times": {"from": "aligner"}`, the value piquito/1
  keeps for it.
- tests/qwencheck.c holds the hosted recognizer to the engine's own text
  on the tiny models, its tokens to spelling that text, and its words to
  times in order inside the chunk; `make check-qwen` runs piquito-c's
  text, `--srt`, `--stream`, `--no-align` and speakers under ASan.

Every way of hearing gives a chunk the language the model said where
none was asked: `pk_asr_run`, `pk_asr_run_chunks`, `pk_asr_transcribe`
and the steps a caller drives, which keep the language of the `pk_heard`
each chunk is put with (`pk_steps_put`). 0.6B, 2026-12-08: "de", "en" and
"zh" for a German, an English and a Mandarin stretch as a run and as a
chunk; a recording of Mandarin then English and German, 56 s, "zh" for
its second chunk and "de" for its third from `pk_asr_transcribe` and
from the steps, and "de" for all three when asked for German. The tiny
files' random weights name no language, so tests/qwencheck holds only
that a chunk agrees with a run, and tests/transcheck that a chunk put
with a language has it. piquito-c still reads a document's language from
its words (`pk_language_guess`), for every model. Left of step 4: the
catalog and editions for an aligner's file (which model takes which).
`pk_qwen_new`'s threads are a core of every kind but the slowest, as
Cohere's pool: 12 to 15% quicker on the 12900HK (backend/avx2/CLIMB.md,
2026-12-08), and 1.24 s against 1.95 on the M4 Pro (backend/neon/CLIMB.md).
