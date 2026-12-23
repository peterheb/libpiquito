/* libpiquito: NVIDIA's Parakeet TDT speech recognizers in C11, with nothing
 * beyond the C library (and pthreads, where there are threads to use).
 *
 * Parakeet TDT 0.6B (huggingface.co/nvidia/parakeet-tdt-0.6b-v2, English,
 * and -v3, 25 European languages) turns 16 kHz audio into punctuated,
 * cased text: a FastConformer encoder hears the audio at 12.5 frames a
 * second, and a Token-and-Duration Transducer reads the text off it, a
 * token and how many frames it lasts at a time. This is that model without
 * NeMo or PyTorch, and Silero's VAD beside it to cut long recordings at
 * their silences:
 *
 *   a model      pk_model_load    a .pkf file: the model, its vocabulary and
 *                                 the VAD, with where every number came from
 *   a recording  pk_audio         its length, and a function that reads it
 *                                 a stretch at a time, so that no call holds
 *                                 it whole; pk_audio_floats, one in memory
 *   transcribe   pk_asr_transcribe  the high-level path: a recording of any
 *                                 length in, each chunk's tokens out, VAD,
 *                                 chunking and the retries done;
 *                                 pk_steps_new, the same in steps for a
 *                                 caller who runs the transcribing itself
 *                pk_asr_run       the low-level path: 16 kHz samples in,
 *                                 what was heard out (pk_heard): its text,
 *                                 its words with their times, its tokens
 *   segments     pk_asr_speech    Silero's speech segments of a recording;
 *                pk_vad_probs,    its per-frame speech probabilities, and
 *                pk_segments      get_speech_timestamps' segments from them
 *   chunks       pk_chunks        a long recording cut at its silences into
 *                                 pieces the encoder takes whole, its
 *                                 silence left out; pk_asr_run_chunks
 *                                 transcribes them, each chunk's decoder
 *                                 beside the next one's encoder
 *   captions     pk_captions      words with times to a subtitle track's cues
 *   language     pk_language_guess  which of 41 languages words are in
 *   sentences    pk_sentences     words to the sentences a transcript reads in
 *   marks        pk_marks         where the model likely failed: speech with
 *                                 no words, too few words, a phrase looping
 *   speakers     pk_diar_run      who speaks when: each speaker's
 *                                 probability every 10 ms, from a
 *                                 diarizer's model
 *
 * A model is read-only once loaded and may be shared by any number of
 * transcribers on any number of threads; a transcriber belongs to one
 * thread at a time, and runs its own pool of worker threads. Nothing here
 * keeps global state or prints.
 *
 * Throughout: a count is a size_t where nothing can fail and a long where
 * something can, -1 then; a status is an int, -1 a failure; a constructor
 * fails with NULL; each function says what its failures are, most often
 * memory run out. Every *_free takes NULL, and an options pointer may be
 * NULL for the defaults. A time is in its own unit: a token's or a word's
 * in encoder frames (pk_model_frame_seconds), a stretch of audio's in
 * samples, a caption's in milliseconds. A language is a two-letter code, as
 * pk_language_guess names it. core/wav.h reads WAV and AIFF files, front to back
 * or, in a file that can seek, from any frame, and core/resample.h brings
 * another rate to the model's, from any sample on: piquito-c's file_audio
 * (core/cli.c) puts the two together as a pk_audio.
 */
#ifndef PIQUITO_H
#define PIQUITO_H

#include <stddef.h>
#include <stdint.h>

/* a.b.c, and before a release a.b.c-beta.N, then a.b.c-rc.N (the
 * candidates), as SemVer writes them. A pre-release is its release to
 * what a file or edition needs (pktito_min, models.json's needs): main
 * carries the formats it is to ship with. */
#define PIQUITO_VERSION "1.2.0-beta.1"

/* ---------------------------------------------------------------- model --- */

typedef struct pk_model pk_model;

/* A .pkf file, mapped and checked before anything in it is used. NULL on
 * failure, with the reason in err (which may be NULL): a file that cannot
 * be read or is not a sound model, or a PIQUITO_KERNELS in the environment
 * that names a backend the build lacks or the CPU cannot run. The path is
 * UTF-8 on every system: on Windows it is opened as UTF-16, so a model in
 * a user folder whose name is past ASCII loads whatever the process's
 * code page, and bytes that are not UTF-8 are refused, never read in the
 * code page instead. The checks run on the calling thread, readied for the
 * call as for a pk_asr_run. */
pk_model *pk_model_load(const char *path, char *err, size_t errlen);

/* The same from a copy the caller holds - a file embedded in a binary, or
 * read some other way. The bytes are copied, so they need not outlive the
 * call, and the copy is a second one in memory where pk_model_load's
 * mapping is the page cache's only one: for a file, load it. */
pk_model *pk_model_from_bytes(const void *bytes, size_t n, char *err, size_t errlen);
void      pk_model_free(pk_model *m);

/* The model's name ("parakeet-tdt-0.6b-v2"), and a value from the file's
 * metadata table (license, source, recipe, ...) or NULL. */
const char *pk_model_name(const pk_model *m);
const char *pk_model_meta(const pk_model *m, const char *key);
/* The i-th metadata pair, for listing: 0, or -1 past the last. */
int pk_model_meta_at(const pk_model *m, int i, const char **key, const char **value);

/* 0 for a slim model file (`piquito-tools slim`; a build with ANE=1 or
 * QNN=1 loads one), which leaves its encoder out for an accelerator's: it
 * transcribes only with the encoder pk_asr_use_ane or pk_asr_use_qnn gives
 * it, and without one pk_asr_run returns -1. 1 for every other. */
int pk_model_has_encoder(const pk_model *m);

/* The architecture's numbers, for printing (`piquito-c info`). */
typedef struct {
    size_t   file_bytes;
    uint32_t sample_rate, n_mels, n_layers, d_model, n_heads, ff_dim;
    uint32_t vocab, pred_hidden, pred_layers, joint_hidden, n_durations;
    uint32_t durations[16];
} pk_model_info;

void pk_model_describe(const pk_model *m, pk_model_info *out);

/* Samples a second the model hears (16000), and seconds an encoder frame
 * lasts (0.08: a token's frame times this is when it was heard), or for a
 * diarizer a row of its probabilities (0.01). */
int    pk_model_rate(const pk_model *m);
double pk_model_frame_seconds(const pk_model *m);

/* What a model is and can do: a caller asks, and does not tell a family by
 * its name (docs/API-1.0.md). family and id last as long as the model. */
typedef enum { PK_TASK_ASR = 1, PK_TASK_DIAR, PK_TASK_EMBED, PK_TASK_ALIGN } pk_task;
typedef enum { PK_STYLE_DEFAULT = 0, PK_STYLE_VERBATIM, PK_STYLE_CLEAN } pk_style;
typedef struct {
    pk_task     task;
    const char *family;         /* "parakeet-tdt", "cohere-asr", ...: the file's architecture */
    const char *id;             /* the SHA-256 of the file's data (its weights, from
                                   data_off on) its header records, 64 hex digits, not
                                   the whole file's: what a stored result names its
                                   model by, beside pk_model_name */
    const char *languages;      /* a recognizer's, as its file lists them; NULL: not said */
    int    takes_language;      /* a caller may tell it the language spoken */
    int    tells_language;      /* it says a chunk's language itself */
    int    takes_context;       /* words to expect */
    int    styles;              /* bit 1 << s for each pk_style s it writes in */
    int    word_times;          /* 1: its words have times; 2: with an aligner's model
                                   (pk_asr_use_aligner), and without one each is its chunk's */
    int    streams;             /* it hears a recording a stretch at a time as it arrives */
    int    fast_mode;           /* pk_asr_set_fast_mode changes something */
    double time_step_s;         /* what its times are multiples of: 0.08, 0.01 */
    double chunk_s;             /* the chunk it is measured at: pk_transcribe_defaults' */
    double max_chunk_s;         /* the most it hears at once; 0: no limit of its own */
    int    retry, context;      /* pk_transcribe_defaults' for it; 0: it has neither */
} pk_model_caps;

void pk_model_caps_get(const pk_model *m, pk_model_caps *out);

/* What a caller may say of a recording: NULL and PK_STYLE_DEFAULT are the
 * model's own. A model that cannot take a value refuses it, with why in
 * err (pk_asr_check: 0, or -1), and never ignores it. */
typedef struct {
    const char *language;       /* one of the model's languages ("de"), or NULL */
    const char *context;        /* words to expect, or NULL */
    pk_style    style;
} pk_ask;

int pk_asr_check(const pk_model *m, const pk_ask *ask, char *err, size_t errlen);

/* The speakers a diarizer's model tells apart (8 for Nemotron 3
 * Diarization), or 0 for a recognizer's. */
int pk_model_speakers(const pk_model *m);

/* ------------------------------------------------------------ recording --- */

/* A recording, read a stretch at a time as a call needs it rather than held
 * whole, by the caller or by the library: n samples of 16 kHz mono audio,
 * nominally in [-1, 1] (a sample that is not finite is heard as 0). read
 * puts samples [at, at + count) into out and returns 0, or nonzero where it
 * can't, and the call that asked then fails with -1. A call asks only for
 * samples inside [0, n), and makes one read at a time, but not always on
 * the thread that called it: a run of several chunks at once
 * (pk_asr_run_chunks) reads each lane's chunks on the lane's thread. It
 * reads a stretch more than once - the VAD over the whole recording, then
 * the chunker's gaps, each chunk, and the stretches the retry hears again -
 * so read gives the same samples each time. A call copies *x and is done
 * with it when it returns: x, its arg and what read reads need last only
 * that long, but for pk_steps, which reads until pk_steps_free. What a
 * call holds of the recording is a stretch at a time: a chunk for each
 * lane and one for the retry, 2 MB each at 30.72 s, and while the VAD runs
 * a run of its frames, 0.5 MB a thread.
 *
 * A recording still being read - a file whose decoder has not finished -
 * has n < 0 and a wait, which pk_asr_transcribe alone takes: wait(arg,
 * want) returns once samples [0, want) can be read, with how many can be
 * read now, that or more, or once the recording has ended, with its length,
 * which is then less than want; a negative return fails the call. It may
 * be called from several threads at once, and read is asked only for
 * samples a wait has said are there, which it gives as it would of a
 * recording that was whole: the same samples each time, however long ago
 * they came. wait is NULL where n is the length. */
typedef struct {
    int64_t n;
    int   (*read)(void *arg, int64_t at, float *out, size_t count);
    void   *arg;
    int64_t (*wait)(void *arg, int64_t want);   /* a recording still being read: below */
} pk_audio;

/* x[0, n), in memory, as a recording: its read copies from x, which must
 * last as long as the calls that read it. */
pk_audio pk_audio_floats(const float *x, size_t n);

/* -------------------------------------------------------- transcription --- */

typedef struct pk_asr pk_asr;

/* A transcriber on `threads` threads (0: one a core). NULL if m is a
 * diarizer's (pk_model_speakers), or memory or a thread cannot be had.
 * With 0, on a chip whose cores are of two kinds, the second recording of
 * 8 s or more times the encoder on every core and on the fast kind alone,
 * and the transcriber keeps the faster;
 * pk_asr_threads says how many it runs on. On 8 threads or more it may run
 * a recording's chunks several at once (pk_asr_run_chunks), and makes the
 * threads and the memory for that the first time a recording takes them. */
pk_asr *pk_asr_new(const pk_model *m, int threads);
void    pk_asr_free(pk_asr *a);

int     pk_asr_threads(const pk_asr *a);
const pk_model *pk_asr_model(const pk_asr *a);      /* the model it was made for */

/* The fast mode, off until asked for: the encoder's activations in blocks of
 * 64 inputs, not 32, wherever an input is whole blocks of 64 (every one of
 * Parakeet's). For a caller who wants the speed more than the transcript
 * nearest float32's: WER is level, a few more transcripts differ from
 * float32's (49 of FLEURS' 360 against 45), and on the boards measured a run
 * is 3.9 to 7.3% faster where the int8 product is a dot product (SDOT,
 * VPDPBUSD), 5.5% on a Pi 4 and 3.2 to 3.4% on a Pi 3 with the ARMv8.0 loop,
 * and 1 to 3% with x86's VPMADDUBSW (AGENT_NOTES.md, "Why int8";
 * backend/avx2/CLIMB.md and backend/neon/CLIMB.md, 2026-10-29). AMX's pipeline
 * takes blocks of 32 alone, and in the mode the amx-int8 build runs its zmm
 * tile, unmeasured. From the next call on; every backend computes the same
 * bits in either mode. */
void    pk_asr_set_fast_mode(pk_asr *a, int on);

/* The encoder in path on the accelerator it was made for, by its suffix: a
 * compiled Core ML model (a .mlmodelc folder, as models.json's
 * .mlmodelc.aar unpacks) on Apple's Neural Engine, in a build with ANE=1,
 * or a QNN graph (.qnn) on a Snapdragon's NPU, in a build with QNN=1
 * (pk_asr_use_ane and pk_asr_use_qnn below). A slim model, which has no
 * encoder of its own (pk_model_has_encoder 0), runs only with one. Its
 * arithmetic is fp16, not the int8 every backend computes the same bits
 * of. 0, or -1 with why in err: path is neither, or is not there, or this
 * build has no such accelerator, or the accelerator refuses it. */
int     pk_asr_use_encoder(pk_asr *a, const char *path, char *err, size_t errlen);

/* The encoder on Apple's Neural Engine (a build with ANE=1; macOS 15,
 * iOS 18): the compiled Core ML model tools/ane/encoder.py makes, at path,
 * or with NULL the CPU's again. It must have been made from the
 * model's own checkpoint (both name its SHA-256). An input longer than its
 * longest function still takes the CPU's encoder, where the model has one
 * (pk_model_has_encoder). Its arithmetic is fp16, not the int8 every
 * backend computes the same bits of: a transcript can differ from
 * libpiquito's, and from one chip's to another's. 0, or -1 with why in err. */
int     pk_asr_use_ane(pk_asr *a, const char *path, char *err, size_t errlen);

/* The Neural Engine's encoder loaded and run once, on silence, now rather
 * than at the first input that needs it: Core ML compiles it for this
 * device the first time (16 s on an M1 iPad), and keeps that for the build
 * of the app. 0, or -1 if there is none or this device can't run it, with
 * Core ML's why in err: where a slim model's can't, the caller's way on is
 * the full model file, whose encoder is libpiquito's own. */
int     pk_asr_ane_warm(pk_asr *a, char *err, size_t errlen);

/* The seconds pk_asr_ane_warm's run of the encoder took, its longest
 * length's predictions on silence (not the loading): a model of fixed
 * shapes, so the work of any chunk of that length. Core ML can place the
 * encoder on the CPU and say nothing: an M1 iPad's put the 2B's there on
 * 2026-12-15 until it restarted, 7.8x real time where the Neural Engine
 * gives 22x. The time is what tells, against the least this device has
 * taken for the same encoder. 0 before a warm, or with no Core ML model. */
double  pk_asr_ane_warm_seconds(pk_asr *a);

/* The encoder on Qualcomm's Hexagon NPU (a build with QNN=1; Android or
 * Windows on a Snapdragon), on: a graph built from the model's own weights
 * (npu/qnn.h), which QNN compiles now, in a minute or two (94 to 114 s
 * on a Galaxy S24 Ultra, tools/qnn/CLIMB.md); with cache a path, the
 * compiled graph is kept there and read back the next time, in a second
 * or two.
 * Off (on 0) the CPU's again. An input longer than its 30.72 s still
 * takes the CPU's encoder. A slim model's (pk_model_has_encoder 0) is
 * the graph in cache alone, compiled ahead of time for this chip (on a
 * PC, PIQUITO_QNN_TARGET: tools/qnn/CLIMB.md), and with no CPU encoder an
 * input longer than the graph's is not transcribed. Where QNN refuses the
 * graph there - made for another chip, or by a QNN this one does not
 * read - err says so and the QNN that made it, for the caller to fetch
 * the graph again. Its arithmetic is fp16 against the model's int8
 * weights, not the int8 every backend computes the same bits of: a
 * transcript can differ from libpiquito's, and from one chip's to another's.
 * 0, or -1 with why in err. */
int     pk_asr_use_qnn(pk_asr *a, int on, const char *cache, char *err, size_t errlen);

/* The NPU here as QNN describes it to a PC that compiles a graph for it
 * (PIQUITO_QNN_TARGET): "57,75,8,1,0", the SoC's number in QNN's table,
 * its Hexagon's version, its VTCM in MB, and whether it has DLBC and a
 * signed PD, into chip, cap bytes; for the caller to fetch the graph
 * compiled for this chip, which pk_asr_use_qnn reads. 0, or -1 where QNN
 * finds none (a PC's QNN has no NPU to ask) or the build has no QNN, with
 * why in err. */
int     pk_qnn_chip(char *chip, size_t cap, char *err, size_t errlen);

/* What was heard in a stretch of audio: its text, its words and its
 * tokens. The same for every recognizer, whatever its tokens are; times are
 * samples at pk_model_rate, counted from the stretch's first, and multiples
 * of the model's time step (pk_model_caps: 1280 samples for Parakeet, whose
 * step is NeMo's encoder frame, so NeMo's frame is a time / 1280).
 *
 * A token is a piece of the vocabulary and when the model wrote it: for
 * Parakeet the frame it was emitted at and the frames TDT says it lasts;
 * for a model whose tokens have no times of their own, its share of its
 * word's. A token alone may not be text (pk_piece). */
typedef struct {
    int32_t id, start, end;
} pk_tok;

/* A word: bytes [text, text + len) of the stretch's text, the punctuation
 * it carries with it, and when it was said, [start, end). said is where
 * the last of its tokens with a letter or a digit ends: start <= said <=
 * end, and the time past it is what the model gave the marks that close
 * it. A word is tokens [tok, tok + ntok): for Parakeet NeMo's words, a
 * word starting at a piece with SentencePiece's space (and in
 * pk_asr_transcribe's, at the first token of a stretch heard on its own,
 * which GigaAM writes with none); in text written without spaces, a
 * character or a few. */
typedef struct {
    int32_t text, len;
    int32_t start, end, said;
    int32_t tok, ntok;
} pk_word;

typedef struct {
    const char    *text;        /* UTF-8, NUL-terminated: for Parakeet as NeMo writes it */
    size_t         text_len;
    const char    *language;    /* the code asked for (pk_ask); with none asked, the one
                                   a model that tells it (pk_model_caps) heard, a
                                   chunk's own in a recording's; or NULL: not known,
                                   which pk_language_guess may tell */
    const pk_word *words;
    long           n_words;
    const pk_tok  *toks;
    long           n_toks;
} pk_heard;

/* The times of a recognizer's words from a forced aligner's model, for a
 * recognizer that has none of its own (pk_model_caps: word_times 2, and
 * the aligner's task PK_TASK_ALIGN; Qwen3-ASR and Qwen3-ForcedAligner).
 * From then each chunk is heard twice, by the recognizer and then, with
 * its text, by the aligner, on as many threads again, and a word's time is
 * the aligner's fitted to the chunk's speech (docs/QWEN.md, "Word times").
 * The aligner's model must outlast the transcriber; NULL takes it away.
 * 0, or -1 with why in err: a is not such a recognizer, the model is not
 * an aligner's, or memory ran out. pk_asr_has_aligner: whether it has one. */
int pk_asr_use_aligner(pk_asr *a, const pk_model *aligner, char *err, size_t errlen);
int pk_asr_has_aligner(const pk_asr *a);

/* Transcribe n samples of 16 kHz mono audio, nominally in [-1, 1], as one
 * utterance: the whole of it through the encoder at once, as NeMo's
 * transcribe() does with a file. ask is what the caller says of it, or
 * NULL (pk_asr_check). *out is what was heard, which belongs to the
 * transcriber and lasts until its next call. Returns the count of tokens,
 * or -1 if the model cannot take the ask, memory runs out or the encoder
 * can't run (a slim model's with no accelerator's encoder given, the
 * accelerator failing it, or an input longer than it takes: a model's
 * max_chunk_s, and 2^31 samples for any). A sample that is not finite is
 * read as 0.
 *
 * The encoder's attention costs grow with the square of the length, and
 * its working memory with the length: a minute is about 60 MB. Long
 * recordings are pk_chunks' business.
 *
 * The calling thread does a share of the work. For the call it is out of
 * the power throttling Windows gives a process without a window, and runs
 * SVE at 128 bits where Linux gives it more, as the transcriber's own
 * threads are for good; it leaves as it came (core/os.h). */
long pk_asr_run(pk_asr *a, const float *x, size_t n, const pk_ask *ask, pk_heard *out);

/* A stretch of a recording, in samples; end is exclusive. */
typedef struct { int64_t start, end; } pk_seg;

/* A chunk of a recording, transcribed (pk_asr_run_chunks,
 * pk_asr_transcribe, pk_steps_take). */
typedef struct {
    size_t        i, n;         /* this chunk, of how many */
    pk_seg        at;           /* its samples in the recording */
    pk_heard      heard;        /* what was heard in it, times from at.start, retries' included */
    int           retried;      /* stretches of it transcribed again */
    int64_t       done, total;  /* samples of chunks done, of all of them: progress */
    int           provisional;  /* of a recording still being read (pk_asr_transcribe): 1
                                   where this chunk comes again at the end */
    const pk_seg *speech;       /* Silero's speech segments that meet the chunk, in the
                                   recording's samples, for pk_marks; NULL from
                                   pk_asr_run_chunks, which is given none. Like
                                   heard, good until fn returns: a caller that
                                   keeps the chunk copies them */
    size_t        n_speech;
} pk_chunk_out;

/* Has each chunk of a run in order, on the calling thread, what was heard
 * lasting until it returns; nonzero stops the run there. */
typedef int (*pk_chunk_fn)(void *arg, const pk_chunk_out *c);

/* pk_asr_run over a recording's chunks c[0..n) of x (pk_chunks), with ask
 * said of each (or NULL): fn has what pk_asr_run would return for chunk i,
 * the same bits, and retried 0. Each chunk's decoder runs beside the next chunk's encoder, on a
 * thread of its own, so that only the last one's is waited for, and fn has
 * a chunk once the next one's encoder is done: 1.2 to 5.6% less time than
 * through pk_asr_run a chunk at a time where there are more than four
 * cores, and about the same on four (core/asr.c).
 *
 * On 8 threads or more a run may take several chunks at once, a lane for
 * each four threads at most, each lane on its share of them with working
 * memory of its own, because one chunk keeps few of many threads busy. It
 * takes as many as its chunks' lengths say end it soonest, and one where
 * none would; fn has the chunks in order as before. AliceBench's chapters
 * ran 1.22 times as fast this way on a 9950X's 16 threads and 2.03 times on
 * an M5 Ultra's 36, and a Pi's four threads keep one lane (AGENT_NOTES.md,
 * "How fast"). A transcriber with the Neural Engine (pk_asr_use_ane) keeps one
 * lane, its chunks on the Neural Engine two at a time (core/asr.c,
 * ane_chunks). The working memory is the longest chunk's, and a second
 * chunk's joint half, 1 MB at 30 s, for each lane: about 45 MB a lane at
 * 30.72 s. Returns 0, 1 when fn stopped it, or -1 if memory runs out or the
 * encoder can't run, as pk_asr_run's (fn has then seen the chunks before). */
int pk_asr_run_chunks(pk_asr *a, const pk_audio *x, const pk_seg *c, size_t n, const pk_ask *ask,
                      pk_chunk_fn fn, void *arg);

/* A recording of any length, x, to its transcript, with all the
 * processing libpiquito does for one: the high-level path, where pk_asr_run is
 * the low-level one, transcript = f(x), NeMo's to the bit. In order:
 * Silero's VAD, its encoder over the transcriber's threads, and its speech
 * segments (pk_vad_probs, pk_segments); the chunks of at most max_chunk_s
 * (pk_chunks: the whole recording if it fits, else its speech cut at the
 * last pause that fits, and what lies between), a cut in mid-sentence heard
 * with the speech past it (context); each chunk transcribed, its search
 * beside the next chunk's encoder, and several chunks at once where there
 * are threads for it (pk_asr_run_chunks); and, with retry, each stretch of
 * a chunk that Silero heard speech in but the model wrote no word for,
 * transcribed again on its own - where the model drops speech, as NeMo's
 * own float32 transcription does, a whole chunk of it at times
 * (core/transcribe.c; AGENT_NOTES.md, "Transcribing a recording", has why
 * and the measurements). Without the context and the retry each chunk is
 * pk_asr_run's transcript of it.
 *
 * fn has each chunk as soon as it is done, and o NULL is
 * pk_transcribe_defaults'. Returns 0 when every chunk is done, 1 when fn
 * stopped it, and -1 if memory runs out, the encoder can't run (pk_asr_run)
 * or max_chunk_s is under a second. Besides the transcriber's working
 * memory, which is the longest chunk's for each chunk run at once, and its
 * VAD's, which it keeps (0.85 MB a thread), the call holds the recording's
 * speech segments and chunks, 16 bytes each, and a stretch of the
 * recording at a time (pk_audio).
 *
 * A recording still being read (pk_audio's wait) is heard as it comes:
 * the VAD, the cuts and each chunk's transcription run while its decoder
 * does, a chunk cut once the speech after it has been heard as far as the
 * next pause, and the transcript is the one the recording read whole
 * gives, token for token. Only the retry waits for the recording's end,
 * since what it hears again is measured against the whole recording's
 * speech: fn has each chunk once its own words are written, provisional
 * set where a stretch of it may yet be heard again, and has those chunks
 * once more, in order, after the last chunk, with their words as they
 * stand; a chunk not provisional does not come again. Until the end is
 * known a chunk's n and total are 0. A recording that has ended by the
 * time its first chunk is cut, one of a chunk or two, is a recording read
 * whole from then on, and no chunk of it is provisional.
 * With the Neural Engine, which has two chunks' calls at once, fn has a
 * chunk once the recording has been heard two chunks past it, or has
 * ended. */
typedef struct {
    double max_chunk_s;         /* 30.72: the most the encoder hears at once (AGENT_NOTES.md, "Long recordings") */
    int    retry;               /* 1: speech the model wrote nothing for heard again */
    int    context;             /* 1: a cut in mid-sentence heard with the speech past it */
    pk_ask ask;                 /* the language, the style: nothing */
} pk_transcribe_opts;

/* m's own: the chunk it was measured at, and the retry and the context
 * where it has them (pk_model_caps). A run is refused (-1, NULL) with a
 * chunk longer than the model takes, a retry or a context it has not, or
 * an ask it cannot take. */
void pk_transcribe_defaults(const pk_model *m, pk_transcribe_opts *o);

int pk_asr_transcribe(pk_asr *a, const pk_audio *x, const pk_transcribe_opts *o, pk_chunk_fn fn,
                      void *arg);

/* pk_asr_transcribe in steps, for a caller who runs the transcribing
 * itself: on threads of its own, over several transcribers, with several
 * recordings' chunks dealt among them, as a server's queue would.
 * pk_steps_new runs the VAD and cuts the chunks, on a's threads, and the
 * rest is jobs, each a stretch of x to hear: a chunk whole, or a stretch
 * of one that the retry hears again. The caller reads a job's samples from
 * x and hears them with pk_asr_run, on any transcriber of the same model
 * and mode, on any thread, and hands what it heard back with pk_steps_put,
 * the jobs in any order;
 * pk_steps_take has each chunk in order once its job and its retries are
 * in. They are the bits pk_asr_transcribe's fn has: pk_asr_run's are the
 * same on every transcriber, and pk_asr_transcribe is these steps, its
 * chunks heard as pk_asr_run_chunks hears them.
 *
 * pk_steps_job hands out the next job, a stretch the retry hears again
 * before the next chunk, since a chunk waits for its retries. It returns
 * 1, 0 when there is none to hand out now, or -1 if memory runs out. With
 * every chunk handed out, the retry's stretches come as the chunks are
 * taken: a chunk's once its tokens are in and the chunk before is taken,
 * and one at a time, since each is heard only while the recording's
 * budget for them lasts, which the last one's tokens decide
 * (core/transcribe.c, RETRY_SHARE). pk_steps_put returns 0, or -1 if
 * memory runs out, heard is NULL (pk_asr_run failed), or j is not a job of
 * s's that is out, as pk_steps_job handed it out. pk_steps_take returns 1
 * with the next chunk in *out, its tokens lasting until the next call on
 * s; 0 while that chunk is not done; -1 if memory runs out. The run is
 * over after pk_steps_chunks(s) of them, or at any call's -1, after which
 * every call on s returns -1 and s is for pk_steps_free alone. s belongs to
 * one thread at a time, and holds what a pk_asr_transcribe call holds
 * (above) and the tokens of chunks put and not yet taken. It reads x
 * itself, inside pk_steps_new, pk_steps_put, pk_steps_job and
 * pk_steps_take, on the thread that calls them. pk_steps_new keeps a copy
 * of *x, so x itself may go, but its arg and what read reads must last
 * until pk_steps_free, and a caller that reads jobs' samples on other
 * threads meanwhile needs a read that allows it. pk_steps_new takes o
 * NULL as pk_asr_transcribe does, and returns NULL if memory runs out, a
 * read fails, max_chunk_s is under a second, or x's length is not known
 * (a recording still being read is pk_asr_transcribe's alone). */
typedef struct pk_steps pk_steps;

typedef struct {
    size_t chunk;               /* the chunk it is for */
    int    retry;               /* 0: the chunk whole; 1: a stretch of it heard again */
    pk_seg at;                  /* the samples to hear, x[at.start, at.end) */
} pk_job;

pk_steps *pk_steps_new(pk_asr *a, const pk_audio *x, const pk_transcribe_opts *o);
size_t    pk_steps_chunks(const pk_steps *s);
int       pk_steps_job(pk_steps *s, pk_job *j);
int       pk_steps_put(pk_steps *s, const pk_job *j, const pk_heard *heard);
int       pk_steps_take(pk_steps *s, pk_chunk_out *out);
void      pk_steps_free(pk_steps *s);

/* One piece of the vocabulary and its length, with SentencePiece's U+2581
 * still standing for a space: for printing a token on its own. A piece
 * may be less than a character, and no UTF-8 alone: one byte of one (a
 * Cohere model's 0xE3, the first of a kana's three). */
const char *pk_piece(const pk_model *m, int32_t id, size_t *len);

/* The backend the library runs, picked from those it was built with for
 * this CPU, e.g. "neon-dp (ARMv8.2 NEON: SDOT int8, fp32)": the text before
 * the first " (" is its id, as PIQUITO_KERNELS names it. */
const char *pk_backend(void);

/* The compiler that built it, e.g. "gcc 15.2.0" or "Apple clang 21.0.0":
 * a transcript is the same from any, its speed not (AGENT_NOTES.md, "How
 * fast"). */
const char *pk_compiler(void);

/* The library's version, PIQUITO_VERSION as it was built: for a caller that
 * loads it as a shared library, whose header may be another's. */
const char *pk_version(void);

/* ------------------------------------------------------------------ GPU --- */

/* Opportunistic GPU acceleration (CUDA and Vulkan on Linux and Windows by
 * default, Metal 4 on Apple silicon Macs; CUDA=0, VULKAN=0 and METAL=0 compile
 * them out). A lazy, cached probe adopts discrete GPUs that beat the CPU by
 * >= 1.35x, verified unified GPUs from gpu/CLIMB.md (after a quick
 * correctness check), unlisted unified GPUs for the diarizer when >= 1.50x,
 * and Apple GPUs with Neural Accelerators (M5 and later, macOS 26); missing
 * drivers, headless servers, or slower GPUs quietly fall back to the CPU. */
typedef enum {
    PK_GPU_OFF      = 0,  /* built without GPU support, or disabled (--cpu / PIQUITO_GPU=0) */
    PK_GPU_NONE     = 1,  /* no compatible GPU / Vulkan ICD found */
    PK_GPU_REJECTED = 2,  /* GPU found, but probe kept CPU (e.g. Radeon 880M, Core 3 304) */
    PK_GPU_ACTIVE   = 3   /* GPU selected and active */
} pk_gpu_status;

typedef struct {
    pk_gpu_status status;
    char          api[16];     /* "cuda", "metal", "vulkan", or "" */
    char          device[128]; /* e.g. "NVIDIA GeForce RTX 5090" */
    char          driver[64];  /* e.g. "Vulkan 1.4.351 (discrete)" */
    char          tier[64];    /* e.g. "tier2-q8 (dot4x8)" */
    char          reason[160]; /* human-readable summary for CLI & GUI About dialogs */
    double        gpu_gmac;
    double        cpu_gmac;
    int           exact;       /* 1 if its GEMMs match backend/ref, 0 if not (W8A16, FP16, split-K) */
    /* In pk_gpu_describe's answer, which models a run left to choose (auto)
     * puts on this GPU: a unified GPU may run the diarizer and leave
     * Parakeet's encoder to the CPU (gpu/CLIMB.md's Strix Halo and Vega 8),
     * so an About line reads these, not status alone. Both 0 where the
     * machine's status is not PK_GPU_ACTIVE. What one transcriber or
     * diarizer runs is pk_asr_gpu's and pk_diar_gpu's return. */
    int           asr;         /* 1: Parakeet's encoder; 2: a recognizer's, and faster than the same
                                * machine's NPU runs its NPU's edition, so the whole model on the GPU is
                                * the one to have (an Apple GPU of PK_MTL_OVER_ANE_GMAC, gpu/mtl_device.m) */
    int           diar;        /* 1: the diarizer */
} pk_gpu_info;

/* Machine-level GPU probe result (lazy, cached once per process; safe to call
 * before any model is loaded, e.g. for CLI `info` or GUI About dialogs). */
void pk_gpu_describe(pk_gpu_info *out);

/* Per-transcriber GPU mode & status query:
 *   mode: 0 = off (force bit-exact CPU), 1 = auto (default), 2 = force GPU.
 * pk_asr_gpu returns 1 if this instance runs its encoder on GPU, 0 if on CPU
 * or an explicit NPU, and fills *out (if non-NULL). */
int pk_asr_set_gpu(pk_asr *a, int mode);
int pk_asr_gpu(const pk_asr *a, pk_gpu_info *out);

/* The same answer now, not after the first chunk: a transcriber opens its
 * GPU encoder at the first audio it hears, and until then pk_asr_gpu can
 * only say what the machine's probe found. pk_asr_gpu_open opens it (the
 * probe if it has not run, then the model's weights to the GPU: 0.33 s in
 * all on a GB10, gpu/CLIMB.md) and returns as pk_asr_gpu does, *out filled
 * with what this transcriber runs. For a program told to use the GPU (mode
 * 2) that must refuse to start where it cannot, and for one that says what
 * it runs on before it runs. pk_diar_gpu_open is the diarizer's. */
int pk_asr_gpu_open(pk_asr *a, pk_gpu_info *out);

/* ------------------------------------------------------------------ VAD --- */

/* Silero VAD, as vadito runs it: one stream's state. A new or reset
 * stream is Silero's after reset_states(). */
typedef struct pk_vad pk_vad;

pk_vad *pk_vad_new(const pk_model *m);
void    pk_vad_reset(pk_vad *v);
void    pk_vad_free(pk_vad *v);

#define PK_VAD_SAMPLES 512      /* a frame: 32 ms at 16 kHz */

/* P(speech) for the next frame, or for n consecutive frames x[n * 512] ->
 * probs[n] (the same bits, several times quicker; the calling thread
 * readied for the call as pk_asr_run's is). */
float pk_vad_prob(pk_vad *v, const float *frame);
void  pk_vad_probs(pk_vad *v, const float *x, size_t n, float *probs);

/* get_speech_timestamps' parameters (vadito's core/vadito.h has the story of each);
 * pk_seg_defaults sets Silero's defaults. */
typedef struct {
    double threshold;                      /* 0.5 */
    double neg_threshold;                  /* < 0: max(threshold - 0.15, 0.01) */
    double min_speech_ms;                  /* 250 */
    double max_speech_s;                   /* INFINITY */
    double min_silence_ms;                 /* 100 */
    double speech_pad_ms;                  /* 30 */
    double min_silence_at_max_speech_ms;   /* 98 */
    int    use_max_poss_sil_at_max_speech; /* 1 */
} pk_seg_params;

void pk_seg_defaults(pk_seg_params *p);

/* get_speech_timestamps_from_probs (silero_vad/utils_vad.py; core/segment.c
 * says of which day): the
 * speech in n frames' probabilities, with p, or Silero's defaults where p is
 * NULL. Returns how many segments there are; if that is more than cap, out
 * is unfinished. 2n + 1 is always enough. */
size_t pk_segments(const float *probs, size_t n, int rate, int64_t n_samples,
                   const pk_seg_params *p, pk_seg *out, size_t cap);

/* Silero over a recording of any length, x, as pk_asr_transcribe runs it:
 * the transcriber's own stream made new, its encoder over the transcriber's
 * threads and its LSTM on the calling thread, a run of frames read at a
 * time, and the last frame padded with silence. P(speech) for each 32 ms
 * frame into probs, (x->n + 511) / 512 of them, the bits pk_vad_probs
 * gives from a new stream, 1.9 times as fast as one thread on a 9950X's 16
 * and a Pi 5's 4, 2.9 on an M5 Ultra's 36 (backend/avx2/CLIMB.md,
 * 2026-11-02). Returns their count, or -1 if memory runs out or a read
 * fails. */
long pk_asr_vad(pk_asr *a, const pk_audio *x, float *probs);

/* The speech in x: pk_asr_vad's probabilities through pk_segments with p,
 * Silero's defaults where p is NULL. Returns how many segments there are,
 * out unfinished if that is more than cap (twice the frames plus one is
 * always enough), or -1 if memory runs out or a read fails. */
long pk_asr_speech(pk_asr *a, const pk_audio *x, const pk_seg_params *p, pk_seg *out, size_t cap);

/* Silero's VADIterator: speech starts and ends as they happen, from each
 * frame's probability in turn. pk_vad_iter_init starts one with p, or
 * Silero's defaults where p is NULL. pk_vad_iter_step takes the next
 * frame's probability and returns PK_VAD_START or PK_VAD_END, with the
 * sample the speech started or ended at in *at, or PK_VAD_NONE. */
typedef struct {
    int     frame;
    double  threshold, neg_threshold;
    double  min_silence_samples, speech_pad_samples;
    double  last_speech_end;        /* the last end given: a start's pad stops at it */
    int     triggered;
    int64_t temp_end, current_sample;
} pk_vad_iter;

enum { PK_VAD_NONE = 0, PK_VAD_START = 1, PK_VAD_END = 2 };

void pk_vad_iter_init(pk_vad_iter *it, int rate, const pk_seg_params *p);
int  pk_vad_iter_step(pk_vad_iter *it, float prob, int64_t *at);

/* --------------------------------------------------------------- chunks --- */

/* A recording, x, cut into the chunks to transcribe, of
 * at most max_len samples each, from its speech segments (pk_segments'
 * output, sorted, none longer than max_len: pk_seg_params.max_speech_s sees
 * to that). A cut between two segments falls in the middle of the silence
 * between them, at most a second into it, so a speech chunk is whole speech
 * with up to a second of silence on either side. A recording that fits in
 * max_len and has any speech is one chunk, the whole of it, which is how
 * NeMo hears a file.
 *
 * What lies between the speech chunks is chunks too, since Silero hears
 * voices, not words: singing and speech over music are not speech to it. A
 * gap is cut into the fewest pieces of at most max_len, all of a length,
 * and a piece is left out if it is silent (no 32 ms of it within 50 dB of
 * full scale) or shorter than 3 s, where the recognizer makes words of
 * anything. Returns the count, or -1 if a read fails or memory runs out
 * (it reads the gaps a stretch at a time); out has room for 2 n_speech + 2
 * + x->n / max_len. */
long pk_chunks(const pk_audio *x, const pk_seg *speech, size_t n_speech, int64_t max_len,
               pk_seg *out);

/* ------------------------------------------------------------- captions --- */

/* A word of a transcript, for what works on one whatever model wrote it
 * (pk_captions, pk_sentences, pk_language_guess): its text, UTF-8 and
 * NUL-terminated, with the punctuation it carries, and when it was said in
 * milliseconds of the recording, the unit a subtitle is written in. said
 * is pk_word's, where its letters end, which pk_sentences reads and the
 * others do not. glued is 1 where no space goes between it and the word
 * before it: a line of several words is their texts with a space before
 * each that is not glued. Japanese and Chinese are written so, a word
 * there a character or a few.
 *
 * pk_twords makes them of a chunk: out[i] for h's word i, the times from
 * the recording's start for a chunk that starts at sample `at` (rounded
 * to the millisecond, a half up), at `rate` samples a second, the texts
 * copied one after another into buf, each with its NUL; glued as the
 * chunk's text has them, and for its first word, which follows another
 * chunk's last, whether it starts with a Chinese character or a kana.
 * Returns the bytes
 * of buf the texts take, h->text_len + h->n_words at most; with less room
 * than that in cap, nothing is written. */
typedef struct {
    const char *text;
    int64_t     start, end, said;
    int         glued;
} pk_tword;

size_t pk_twords(const pk_heard *h, int64_t at, int rate, char *buf, size_t cap, pk_tword *out);

/* A cue of a subtitle track: words [first, first + n), shown from start to
 * end (milliseconds), on one line, or on two with the second from word
 * line2 on (0: one line); a line is its words' texts, with a space before
 * each that is not glued. chars is what a reader reads, graphemes and the
 * spaces between words - in Japanese, Chinese and Korean counted in
 * half-widths, a full-width character two; flags say where the track could
 * not be all it should. */
typedef struct {
    int32_t first, n, line2, chars, flags;
    int64_t start, end;
} pk_cue;

enum {
    PK_CUE_FAST   = 1,  /* over 20 characters a second to read (Japanese 9, Chinese 11, Korean 14):
                           the words come faster than that */
    PK_CUE_SHORT  = 2,  /* on for less than a second: the next words or the recording's end come first */
    PK_CUE_FORCED = 4,  /* a word, or words said over each other, too wide or too long for any cue */
    PK_CUE_PAUSE  = 8,  /* cut at a pause in mid-sentence: shown with an ellipsis, U+2026, after its
                           last word, which chars and its last line count */
};

/* The captions of n words in order: lines of at most 42 characters (16
 * full-width ones in Japanese and Korean, 18 in Chinese), one or two to a
 * cue, each cue on from its first word until a little after its
 * last, and the words cut into cues where their pauses, punctuation and
 * timing read best - the cheapest of every possible cut by
 * core/captions.c's costs, not the first that fits. speaker, if not NULL,
 * is each word's (pk_speakers'), and a change of speaker ends a cue
 * wherever the words' times let one end (they always do for libpiquito's own
 * words, which never overlap); a speaker's name, to be counted in the
 * line, goes in the text of the first word of their turn. lang is the
 * words' language as pk_language_guess names it: "en" adds the English rules (no
 * cue or line ends on "the" or "to"; an abbreviation's period ends no
 * sentence), "ja", "zh" and "ko" their own line and reading rate, and
 * another, or NULL, leaves punctuation and pauses. Between words with no
 * space between them a line breaks before a phrase where the writing
 * shows one, and not inside a word of katakana or a number.
 * media_end is when the recording ends (ms), or 0 if unknown. out has room
 * for n. Returns the count of cues, or -1 if memory runs out (91 bytes a
 * word, given back before it returns). */
long pk_captions(const pk_tword *w, size_t n, const int32_t *speaker, const char *lang, int64_t media_end,
                 pk_cue *out);

/* The language of n words, as its two-letter code: one of the 25 Parakeet's
 * multilingual model writes (bg cs da de el en es et fi fr hr hu it lt lv
 * mt nl pl pt ro ru sk sl sv uk), the language their commonest words are
 * commonest in; one told by its writing alone (ar ja ko vi zh, which
 * Cohere Transcribe writes too, and GigaAM's hy ka); or one of GigaAM's
 * told by the letters of its alphabet (az ba be kk ky tg tk tt uz)
 * (core/language.c). NULL for words too few, or no language ahead by
 * enough. Only the words' text is read. */
const char *pk_language_guess(const pk_tword *w, size_t n);

/* ---------------------------------------------------------------- marks --- */

/* A passage of a transcript where the model likely failed (pk_marks):
 * [start, end) in milliseconds, which of PK_MARK_* found it, and of a gap
 * the milliseconds of speech in it that no word was written for. */
#define PK_MARK_GAP    1        /* 5 s of speech or more between two words */
#define PK_MARK_SPARSE 2        /* 30 s with words under 0.3 of the language's rate */
#define PK_MARK_LOOP   4        /* a phrase over and over, 16 words or more */
typedef struct {
    int64_t start, end;
    int     kinds;
    int64_t unheard;
} pk_mark;

/* The passages of a transcript where the model likely failed, found
 * without a reference, in time order, those under 5 s apart joined: its
 * n words w (pk_twords, times from the recording's start), the
 * recording's speech, ns of Silero's segments in samples at rate
 * (pk_chunk_out's speech, or pk_asr_speech's), and the words' language
 * (pk_language_guess's, or NULL: the rate of the language that speaks
 * fewest units a second). Over an internal set's long recordings no mark fell
 * on a good transcript of nano, the 2B, Parakeet v2 or v3 in 3.16 hours,
 * and over its 52,847 clips one fell on 0.04% of those more than 70% right
 * (core/marks.c has the measurements). Returns how many there are, which
 * where it is more than cap is the room to give for them all: then out
 * holds the first cap found, not joined. */
long pk_marks(const pk_tword *w, size_t n, const pk_seg *speech, size_t ns, int rate, const char *lang,
              pk_mark *out, size_t cap);

/* ------------------------------------------------------------ sentences --- */

/* A sentence: words [first, first + n) of those pk_sentences was given. */
typedef struct {
    int32_t first, n, flags;
} pk_sentence;

enum {
    PK_SENTENCE_LONG = 1,   /* broken because it ran past 30 s, at a comma or a pause, not at its end */
};

/* The sentences of n words in order (pk_twords', a recording's chunks one
 * after another). A sentence ends at a word ending in . ? ! or an ellipsis (or
 * Japanese's and Chinese's 。 ？ ！, Arabic's ؟), unless the next word starts
 * with a small letter, or the word is shaped like an abbreviation ("Dr.",
 * "F.", "U.S.") and its times say no sentence ended there; and one that runs
 * past 30 s is broken after a comma, semicolon, colon or dash that leaves a
 * first part of 10 to 20 s, else at the longest pause there (core/sentences.c;
 * AGENT_NOTES.md, "Sentences", has the measurements). speaker, if not NULL, is
 * each word's speaker (pk_speakers'), and a change of speaker ends a sentence
 * too. lang is the words' language as pk_language_guess names it, for the
 * rules of one language's ("en", "de"), or NULL.
 *
 * done is 1 when the words run to the recording's end, so that the words
 * after the last sentence's end make one too, and 0 when more may come:
 * then those words are no sentence yet, and a caller hearing a recording
 * chunk by chunk passes them again with the next chunk's words. A
 * sentence's end depends on its own words and the word after it alone, so
 * the sentences are the same however the words come.
 *
 * Returns the count; out has room for n. -1 if memory runs out (four
 * bytes a byte of the longest word's text, given back before it
 * returns). */
long pk_sentences(const pk_tword *w, size_t n, const int32_t *speaker, const char *lang, int done,
                  pk_sentence *out);

/* ------------------------------------------------------------- speakers --- */

/* Who speaks when, from a diarizer's model (NVIDIA's Nemotron 3
 * Diarization, a Streaming Sortformer; core/diar.c): each speaker's
 * probability of speaking, a row every pk_model_frame_seconds, so R =
 * pk_model_frame_seconds times pk_model_rate samples a row (10 ms and 160
 * for Nemotron 3 Diarization), row r the R from r R on. The speakers are
 * numbered in the order they first speak, 0 first. A recording is heard in
 * the model's chunks (27.2 s), each with the 3.2 s after it, and a speaker
 * cache carries what was heard before, so a recording of any length takes
 * the same memory. */
typedef struct pk_diar pk_diar;

/* A diarizer on `threads` threads (0: one a core). NULL if m is a
 * recognizer's, or memory or a thread cannot be had. With 0, on a chip
 * whose cores are of more kinds than one, the four whole chunks after its
 * first, of one recording or several, are heard on every core and on
 * every kind's but the slowest's by turns, and the diarizer keeps the
 * fewer where they were the faster in both their turns, the second by a
 * sixteenth; a lone fast core is not tried, and the fewer are left early
 * where they are behind (core/diar.c, layers). pk_diar_threads says how
 * many it runs on, and pk_diar_settled whether that is its choice made: 1
 * if it was given its threads, had no turns to run or has run them, and 0
 * before, when the count is every core's and not one to keep. A settled
 * count given as `threads` to the diarizers after it on the same machine
 * saves them the turns, which a program that makes a diarizer a recording
 * runs every time: three minutes took an M5 Ultra 0.487 s with them and
 * 0.402 s given its twelve (backend/neon-dp/CLIMB.md, 2026-11-24). */
pk_diar *pk_diar_new(const pk_model *m, int threads);
void     pk_diar_free(pk_diar *d);
int      pk_diar_threads(const pk_diar *d);
int      pk_diar_settled(const pk_diar *d);
int      pk_diar_set_gpu(pk_diar *d, int mode);
int      pk_diar_gpu(const pk_diar *d, pk_gpu_info *out);
int      pk_diar_gpu_open(pk_diar *d, pk_gpu_info *out);

/* Rows [row, row + n) of a recording's probabilities, p[n][S], S =
 * pk_model_speakers: p[i S + s] is speaker s's in row row + i. The rows
 * come in order, each once. Nonzero stops the run. */
typedef int (*pk_diar_fn)(void *arg, int64_t row, size_t n, const float *p);

/* A recording heard in pieces, 16 kHz mono floats: pk_diar_feed takes the
 * next n samples and hands fn every chunk they complete, pk_diar_finish
 * says the recording has ended and hands fn the rest: every row that starts
 * within the recording's whole 10 ms feature frames, n / 160 rows for n
 * samples when a row is a frame, as in Nemotron 3 Diarization. The pieces'
 * sizes change nothing. A sample that is not finite is heard as 0. Each
 * returns 0, 1 if fn stopped it, or -1 if the diarizer could not take the
 * samples (its buffer full, which its own sizes do not let happen);
 * pk_diar_finish, and pk_diar_reset, ready the diarizer for the next
 * recording. */
int  pk_diar_feed(pk_diar *d, const float *x, size_t n, pk_diar_fn fn, void *arg);
int  pk_diar_finish(pk_diar *d, pk_diar_fn fn, void *arg);
void pk_diar_reset(pk_diar *d);

/* Going back. Between two calls of pk_diar_feed a diarizer's state is the
 * chunks it has handed over and what it remembers of them; pk_diar_save
 * writes that to `state`, room for pk_diar_state_size bytes (about 0.6 MB
 * for Nemotron 3 Diarization once its cache is full), and returns the bytes
 * written. pk_diar_load takes a diarizer of the same model back to it, and
 * returns the sample the next pk_diar_feed must start from (-1, the
 * diarizer unchanged, for another model's state: a state begins with its
 * model's id, pk_model_caps'), which is before
 * the saved state's last chunk ended (the next chunk's first frame reaches
 * back 16 ms, and further in a model whose chunks have context before
 * them). Fed the same samples from there, it hands over the same rows as
 * the first time, from the row after the last it had handed over; fed
 * others, it hears a recording that goes on differently. The samples a
 * state had been fed past its last chunk are not in it. `state` is the
 * caller's memory and holds no pointers: it may be copied, and loaded any
 * number of times. */
size_t  pk_diar_state_size(const pk_diar *d);
size_t  pk_diar_save(const pk_diar *d, void *state);
int64_t pk_diar_load(pk_diar *d, const void *state);

/* The same for a whole recording at once. */
int pk_diar_run(pk_diar *d, const float *x, size_t n, pk_diar_fn fn, void *arg);

/* Which speaker said each of n words: out[i] for the word heard over
 * samples w[i] of a recording (start 0 or more) whose rows from the
 * diarizer's model d are p[rows][S], S = pk_model_speakers(d): its column,
 * 0 the first speaker to speak. NeMo's rule: the rows averaged over frames
 * of 80 ms (1280 samples, Parakeet's encoder frame, which the rule was
 * measured with), then each speaker's averaged over the word's frames and
 * the frame before them; the largest wins, the first of equals (core/speakers.c;
 * docs/DIARIZATION.md, "From frames to words"). Unlike NeMo, no average is
 * raised to 0.01 first, so a word no one was heard saying still goes to the
 * speaker likeliest over it, not to speaker 0. */
void pk_speakers(const pk_model *d, const float *p, size_t rows, const pk_seg *w, size_t n,
                 int32_t *out);

/* A stretch of one speaker's speech, in samples; end is exclusive. */
typedef struct {
    int64_t start, end;
    int32_t speaker;
} pk_spk_seg;

/* Each speaker's stretches of speech in the rows p[rows][S] of d: runs of
 * rows where its probability is over one half, NeMo's default (no padding,
 * no shortest stretch), ordered by start, then speaker. out has room for S
 * (rows + 1) / 2; returns how many. */
size_t pk_speaker_segments(const pk_model *d, const float *p, size_t rows, pk_spk_seg *out);

/* A whole recording's rows with its short speakers held out of the
 * diarizer's numbers (core/hold.c; docs/SHORT_SPEAKERS.md). Nemotron 3
 * Diarization gives a number to every voice it hears and has eight; a
 * voice with under a minute of speech that has gone quiet is cut from what
 * the diarizer hears, once seven numbers are in use, and the diarizer goes
 * back (pk_diar_load) and hears the rest without it. At the end the voices
 * held are heard after the recording and take what numbers are left. Last,
 * two numbers that are one voice are joined: the diarizer, the recording
 * forgotten, hears clips of each speaker with a minute alone, and joins
 * two it calls one speaker five times on different clips.
 *
 * p[rows][S] is then the recording's rows, a held voice's probability in
 * the column it took. `held` lists the stretches that were cut, each with
 * its column, or -1 for a voice that took none: p is 0 for it there, and
 * its words are no numbered speaker's. joined[s] is the speaker that s was
 * found to be, an earlier number, whose column has s's rows (s's are then
 * 0), or s. `again` is the seconds the diarizer heard besides the
 * recording's own.
 *
 * This is processing on top of the model: pk_diar_run's rows are NeMo's,
 * and these leave them on purpose, as measured in docs/SHORT_SPEAKERS.md.
 * A recording that never has seven numbers in use, and no two of them
 * joined, gets pk_diar_run's rows.
 * x is read again where the diarizer goes back, so its read must give any
 * sample asked for. The memory is the rows three times over and a state
 * for each 27.2 s that a going back could still reach (0.6 MB each; on
 * docs/SHORT_SPEAKERS.md's 100 podcasts, piquito-c's peak with the model
 * 141-210 MB, where keeping all of them was 149-280). d is the diarizer
 * of model m, and is left reset. Returns 0, or -1 for want of memory or a
 * read that failed. */
typedef struct {
    float      *p;
    size_t      rows;
    pk_spk_seg *held;
    size_t      n_held;
    int32_t    *joined;         /* S of them */
    double      again;
} pk_held;
int  pk_diar_run_held(pk_diar *d, const pk_model *m, const pk_audio *x, pk_held *out);
void pk_held_free(pk_held *h);

/* The words of a held voice that took no number: out[i], pk_speakers'
 * column for the word over samples w[i], set to -1, no one's, where the
 * word's middle is in a stretch h held with speaker -1. Its rows there are
 * 0 in every column, and pk_speakers, NeMo's rule, gives such a word to the
 * first of equals, column 0, which is the first speaker heard: the voice
 * the hold kept from a number would take theirs. */
void pk_held_others(const pk_held *h, const pk_seg *w, size_t n, int32_t *out);

/* The same as the recording is heard, for a caller that wants each row's
 * speakers before the end, as a transcription does that names its words'
 * speakers as it goes: pk_diar_run_held is pk_hold_new, pk_hold_end and
 * pk_hold_free. x may be a recording still being read (n < 0 and a wait),
 * which is waited for as the rows need it.
 *
 * pk_hold_to hears until the recording's rows [0, want) are given, or all
 * of them are, and returns how many are, with *p the recording's rows
 * [given][S] so far as pk_hold_end's p would be with nothing held after
 * them, a held voice's rows 0. A row given is not final: a voice held later
 * takes the diarizer back to before its first word, and the rows from there
 * on are heard again, so *from is the first row that may differ from what
 * the last call gave (0 the first time), and rows past the count returned
 * are not given yet, though the last call may have given them. *p is the
 * run's and lasts until the next call. -1 for want of memory or a failed
 * read. pk_hold_end hears what is left, and gives the run's result, as
 * pk_diar_run_held does; pk_hold_to is not called after it. */
typedef struct pk_hold pk_hold;
pk_hold *pk_hold_new(pk_diar *d, const pk_model *m, const pk_audio *x);
int64_t  pk_hold_to(pk_hold *h, int64_t want, const float **p, int64_t *from);
/* fn(arg, from, to) as a voice is held and the diarizer goes back: it
 * hears the recording again from `from` seconds, to where it had got,
 * `to`, before pk_hold_to returns, for a caller that says why it waits. On
 * the thread that called pk_hold_to or pk_hold_end. NULL for none. */
void     pk_hold_notify(pk_hold *h, void (*fn)(void *arg, double from, double to), void *arg);
int      pk_hold_end(pk_hold *h, pk_held *out);
void     pk_hold_free(pk_hold *h);

/* ------------------------------------------------------------ voices --- */

/* A speaker embedding, from an embedder's model (PalabraAI's ReDimNet2,
 * B0 to B6; core/embed.c): a clip of one voice to pk_embed_dim numbers of
 * length 1, whose dot product with another clip's, their cosine, says how
 * alike the two voices are - near 1 the same speaker, near 0 strangers.
 * The numbers are the official PyTorch model's on the same weights, to
 * float rounding (tests/embedcheck.py), and a different model's
 * embeddings, B2's and B4's, are not comparable with each other: what
 * keeps embeddings keeps pk_model_name beside them, which says whose they
 * are.
 *
 * pk_embed_dim is 192 for ReDimNet2, or 0 for a model that is not an
 * embedder's. */
typedef struct pk_embed pk_embed;

int pk_embed_dim(const pk_model *m);

/* An embedder on `threads` threads (0: one a core of every kind but the
 * slowest, eight at most).
 * NULL if m is not an embedder's, or memory or a thread cannot be had. */
pk_embed *pk_embed_new(const pk_model *m, int threads);
void      pk_embed_free(pk_embed *e);
int       pk_embed_threads(const pk_embed *e);

/* The embedding of n samples of 16 kHz mono audio into out, room for
 * pk_embed_dim. A sample that is not finite is heard as 0. The embedder's
 * workspace is carved for the longest clip it has been given and kept
 * until pk_embed_free: about 19 MB a second of clip for B4 (75 MB at 4 s,
 * the clips the model was chosen on) and 8 for B2. Returns 0, or -1 for a
 * clip too short for the network (B4's least is 1360 samples, 85 ms) or longer
 * than ten minutes, or for want of memory. */
int pk_embed_run(pk_embed *e, const float *x, size_t n, float *out);

/* Which saved person, if any, a recording's speaker is (core/voices.c).
 *
 * pk_voice_clips: the starts of the speaker's clean 4 s clips in the
 * stretches s[n] (pk_speaker_segments', or pk_held's rows made into them),
 * in samples at 16 kHz: each 0.25 s into a stretch of at least 4.5 s of
 * theirs that no other speaker's stretch overlaps, at most max of them,
 * spread evenly over the recording when there are more. starts has room
 * for max; returns how many. The rule was measured with 8 and names the
 * same with 3, which the app takes (docs/VOICES.md, "Three clips a
 * speaker").
 *
 * pk_voice_pieces: the speaker's clips as the pieces of the recording
 * each is made of, for a caller who would hear a speaker with little
 * speech too: put a clip's pieces end to end, in order, and it is 4 s.
 * A speaker pk_voice_clips finds three clips or more of has those, one
 * piece each. One with fewer has instead 4 s windows back to back through
 * every clean piece of their speech of 4.5 s or more (a stretch less the
 * other speakers' stretches; from 0.25 s in, ending 0.25 s before its end
 * or sooner), spread evenly when there are more than max, and after them,
 * while there is room, the clean pieces of 1.5 s to 4.5 s, 0.25 s off
 * each end, put end to end and cut into 4 s. So a soundbite of one long
 * stretch is several clips, and a speaker of short answers may be one or
 * two (docs/VOICES.md, "Speakers with little speech"). out has room for
 * PK_VOICE_PIECES * max pieces; *pieces is how many it was given, clip
 * by clip, and the clips are returned.
 *
 * pk_voice_first: which of a speaker's clips[n][dim] to save them by, as
 * a person's first profile or one more voice: the first whose cosine is
 * over PK_VOICE_CUTOFF with at least half of the others, or 0 if none is
 * or there is one clip. It is clip 0 but where the speaker's stretches
 * open on someone else's line, and a person saved by such a clip is named
 * where that someone speaks (docs/VOICES.md, 2026-12-04).
 *
 * pk_voice_profile: a profile from n clips' embeddings, clips[n][dim]:
 * their sum made length 1. The rule is measured with one clip a profile,
 * pk_voice_first's: a sum draws strangers nearer too, and named a speaker
 * heard as someone else at cutoffs up to 0.55 (docs/VOICES.md).
 *
 * pk_voice_name: the saved person a speaker with clips[n][dim] is, or -1
 * for no one. profiles[n_profiles][dim] are the saved people's and
 * person[n_profiles] says whose each is, a number of the caller's, 0 or
 * more: a person has one profile, or several where the caller has said a
 * speaker the rule did not name is them (another room, an ad they read;
 * five a person at most is what it was measured with). Each clip votes
 * for the person of the nearest profile when its cosine is over
 * PK_VOICE_CUTOFF and PK_VOICE_MARGIN over the nearest profile of anyone
 * else; the speaker is the person at least two clips and more than half of
 * them voted for. A speaker with one clip, all a soundbite of a few
 * seconds has, is the person that clip votes for at the higher cutoff
 * PK_VOICE_ALONE; or at PK_VOICE_NEAR when it is PK_VOICE_NEAR_CLEAR over
 * the nearest profile of anyone else; or at PK_VOICE_CUTOFF when it is
 * PK_VOICE_CLEAR over it: the less near, the more clear. With no clip a
 * speaker is no one. Embeddings are one model's (pk_embed_run): the
 * cutoffs were chosen on ReDimNet2 B2's and are B4's unchanged
 * (docs/VOICES.md, "The network's size"). */
#define PK_VOICE_CUTOFF     0.46
#define PK_VOICE_MARGIN     0.05
#define PK_VOICE_ALONE      0.55
#define PK_VOICE_NEAR       0.50
#define PK_VOICE_NEAR_CLEAR 0.15
#define PK_VOICE_CLEAR      0.20
/* A piece of a clip: n samples from start, at 16 kHz, of clip `clip`. */
typedef struct {
    int64_t start;
    int32_t n, clip;
} pk_voice_piece;
/* The most pieces a clip has: a pooled piece is 1 s at least, so 4 s is
 * three whole ones and a part at each end. */
#define PK_VOICE_PIECES 5
size_t  pk_voice_clips(const pk_spk_seg *s, size_t n, int32_t speaker, size_t max, int64_t *starts);
size_t  pk_voice_pieces(const pk_spk_seg *s, size_t n, int32_t speaker, size_t max, pk_voice_piece *out,
                        size_t *pieces);
size_t  pk_voice_first(const float *clips, size_t n, int dim);
void    pk_voice_profile(const float *clips, size_t n, int dim, float *out);
int32_t pk_voice_name(const float *clips, size_t n, const float *profiles, const int32_t *person,
                      size_t n_profiles, int dim);
#endif /* PIQUITO_H */
