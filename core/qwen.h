/* Qwen3-ASR and Qwen3-ForcedAligner's working memory, and the passes that use
 * it. Internal: a caller's interface is pk_asr's (piquito.h).
 *
 * Audio takes the shape of Whisper's features (core/qwen_encoder.c), which an
 * encoder of independent one-second chunks and eight-second attention windows
 * turns into a token's embedding per 1.3/16 of a second or so. Those are
 * written over the <|audio_pad|> tokens of a chat prompt, and a 28-layer
 * language model reads the prompt and then writes the transcript a token at a
 * time, each token a pass through all its weights (core/qwen_decoder.c).
 * core/qwen_text.c is its tokenizer and the cleaning of its output; core/qwen.c
 * a chunk, the aligner, and a chunk as pk_asr takes it.
 */
#ifndef PK_QWEN_H
#define PK_QWEN_H

#include "gpu.h"
#include "model.h"
#include "passes.h"
#include "pool.h"

/* ------------------------------------------------------------ the engine ---
 *
 * Qwen3-ASR (0.6B, 1.7B: 30 languages, Chinese among them) and its forced
 * aligner, from a .pkf of arch "qwen3-asr" (tools/piquito_tools/qwen.py).
 * A caller's way in is pk_asr (pk_asr_new, pk_asr_use_aligner: "for
 * pk_asr" below); these are the engine's own calls, which tests/qwencheck
 * and tests/qwenscore hold it to transformers' run by. Its tokens carry no
 * times, so a word's come from the aligner, or not at all. */

typedef struct pk_qwen pk_qwen;

/* A chunk's choices. pk_qwen_defaults zeroes them. */
typedef struct {
    const char *language;    /* "Chinese", as Qwen's support_languages spells it, or NULL
                                for the model to say which it hears */
    const char *context;     /* words to expect (the prompt's system turn), or NULL */
    int max_new;             /* tokens a chunk may write: 0 is 64 + 20 a second */
} pk_qwen_opts;

void pk_qwen_defaults(pk_qwen_opts *o);

typedef struct {
    const char *text;        /* a word, or a single CJK character, with the punctuation it
                                carries ("you," "称：" "“没"), as Parakeet's words carry theirs */
    double start, end;       /* seconds from the chunk's start */
    size_t from, to;         /* text's bytes in the chunk's: words i to j are its [from_i, to_j) */
} pk_qwen_word;

int      pk_model_is_qwen(const pk_model *m);
int      pk_qwen_is_aligner(const pk_model *m);
pk_qwen *pk_qwen_new(const pk_model *m, int threads);   /* threads 0: one a core of every kind but the slowest */
void     pk_qwen_free(pk_qwen *q);
int      pk_qwen_set_gpu(pk_qwen *q, int mode);
int      pk_qwen_gpu(const pk_qwen *q, pk_gpu_info *out);
int      pk_qwen_gpu_open(pk_qwen *q, pk_gpu_info *out);
int      pk_qwen_ensure_gpu(pk_qwen *q);
void     pk_qwen_drop_gpu(pk_qwen *q, const char *reason);

/* One chunk through the recognizer: how many ids, *ids good until the next
 * call on q; -1 out of memory. The low level: what transformers' generate gives
 * for the chunk heard alone, EOS included. */
long pk_qwen_run(pk_qwen *q, const float *x, size_t n, const pk_qwen_opts *o, const uint32_t **ids);

/* The text of ids, special tokens left out, with anything still not UTF-8 as
 * U+FFFD: its length, which may be cap or more (out then cut). out NULL with
 * cap 0 measures it. */
size_t pk_qwen_decode(const pk_model *m, const uint32_t *ids, size_t n, char *out, size_t cap);

/* That text's language and words, as Qwen's parse_asr_output: repetitions
 * fixed, "language X<asr_text>" split off. forced: the prompt gave the
 * language, and all of it is words. 0, or -1 out of memory. */
int pk_qwen_parse(const char *raw, int forced, char *lang, size_t lang_cap, char *text, size_t text_cap);

/* text's words in x[0, n) through an aligner: how many, *words good until the
 * next call on q; -1 out of memory, or q is no aligner. Japanese and Korean
 * want morphological analyzers upstream (nagisa, soynlp) that are not here, so
 * they split as every other language does: CJK by the character, the rest by
 * white space. */
long pk_qwen_align(pk_qwen *q, const float *x, size_t n, const char *text, const pk_qwen_word **words);

/* Seconds spent in each stage, in total, and tokens written */
void pk_qwen_times(const pk_qwen *q, double *mel, double *encoder, double *prefill, double *generate,
                   size_t *tokens);

/* Activations are int8 in blocks of this many inputs, as Parakeet's encoder's
 * are (README, "Why int8"). */
#define QW_QB 32

typedef struct {
    float  *patch;             /* the subsampling's matrix inputs: a block of (t, f) */
    float  *spec;              /* the DFT of a block of frames */
    float  *kp, *vp, *sc;      /* an encoder head's window, as panels; its scores */
    float  *dsc;               /* a decoder head's scores for a block of queries */
    size_t  dsc_cap;
} qw_thread;

typedef struct { double start, end; } qw_span;    /* a stretch of a chunk, in seconds from its start */

#define QW_BATCH_MAX 16
#define QW_LANES_MAX 4

/* Multi-chunk batched decoding slot (core/qwen_decoder.c, core/qwen.c):
 * holds one chunk's Silero speech spans, self-attention KV cache panels, and
 * generated token state so up to QW_BATCH_MAX chunks share every decoder and
 * lm_head weight read in lockstep (bit-exact to T=1). */
typedef struct {
    pk_seg seg;
    size_t chunk_idx;
    size_t n_samples;
    int has_speech;
    qw_span *fit;
    size_t ns, fit_cap;
    float *kc, *vc;
    size_t cache_cap, max_cap;
    size_t pos, max_new;
    uint32_t *ids;
    size_t n_ids, ids_cap;
    uint32_t next_tok;
    int active;
    char *text, *lang;
    size_t text_cap, lang_cap, text_len;
    pk_qwen_word *words;
    size_t words_cap;
    long nw;
    /* stashed mel or encoded audio & prompt for main-thread GPU encode/prefill/align */
    float *mel;
    size_t mel_cap;
    uint32_t mel_T, mel_C;
    float *audio;
    size_t audio_cap;
    uint32_t A;
    uint32_t *prompt;
    size_t prompt_cap;
    size_t P;
    /* stashed aligner audio for overlapped CPU aligner encode + GPU ASR decode */
    float *al_audio;
    size_t al_audio_cap;
    uint32_t al_A;
} qw_slot;

typedef struct {
    double mel, encoder, prefill, generate;    /* wall seconds, in total */
    size_t tokens;                             /* generated */
} qw_times;

struct pk_qwen {
    const pk_model *m;
    const pk_qwenw *w;
    pk_pool *pool;
    int nth;                   /* pool capacity (all physical cores when threads == 0) */
    int fast_nth;              /* non-slowest cores (single-chunk and batched decode) */
    int pinned;                /* 1 when caller pinned threads > 0 */
    pk_pool *lane_drive;       /* driver pool for multi-lane encode/prefill and align */
    pk_pool *pipe_pool;        /* 2-thread pool for overlapping CPU encode with GPU decode */
    struct pk_qwen *lanes[QW_LANES_MAX]; /* lanes[1..L-1] helper engines */
    qw_thread *tws;
    qw_times times;

    /* features */
    float *y, *mel;
    size_t y_cap, mel_cap;
    uint32_t T;                /* valid mel frames */
    uint32_t C;                /* one-second chunks, the last zero-padded */

    /* the encoder */
    float *s1, *s2, *s3;       /* a chunk's stages, channel-last */
    int8_t *s3q;
    float *s3d;
    size_t s3q_cap, s3d_cap;
    float *ex, *en, *eq, *ek, *ev, *ea;
    size_t ex_cap;
    uint32_t A;                /* audio tokens */
    float *audio;              /* [A][enc_out] */

    /* int8 activations, one set live at a time */
    int8_t *aq;
    float *ad;
    size_t aq_cap, ad_cap;
    pk_packed packed;

    /* the decoder */
    float *h, *dn, *dq, *dk, *dv, *da, *dg, *du, *rc, *rs;
    size_t h_cap;              /* tokens these hold */
    float *kc, *vc;            /* the key and value caches: panels, see qwen_decoder.c */
    size_t cache_cap;          /* tokens they hold */
    size_t pos;                /* tokens in them */
    float *logits;
    size_t logits_cap;

    /* the transcript */
    uint32_t *prompt, *ids;
    size_t prompt_cap, ids_cap;

    /* the BPE's table of merges: open addressing on (left, right) */
    uint64_t *mk;
    uint32_t *mv;
    uint32_t mmask;
    uint32_t byte_id[256];

    pk_qwen_word *words;
    size_t *span;              /* the bare words' bytes in the text, two a word */
    char *wordtext, *said, *text, *lang;   /* the words bare, the aligner's; with their marks */
    size_t words_cap, span_cap, wordtext_cap, said_cap, text_cap, lang_cap;

    /* a chunk for pk_asr (qw_chunk): Silero over it, its speech, and the
     * text's tokens with their words' times */
    pk_vad *vad;
    float *probs;
    pk_seg *sp;
    qw_span *fit;
    uint32_t *tid;
    pk_ftok *ft;
    size_t probs_cap, sp_cap, fit_cap, tid_cap, ft_cap;

    /* persistent batched-decoding slot pool */
    qw_slot *slots;
    int n_slots;

    /* optional CUDA decoder (ASR or ForcedAligner) */
    pk_gpu_qwen *gpu;
    int gpu_mode;
    int gpu_tried;
    pk_gpu_info gpu_info;
};

/* 64-byte aligned allocation: posix_memalign / _aligned_malloc */
void *qw_alloc(size_t bytes);
void  qw_free(void *p);

/* A buffer of at least bytes, 64-byte aligned, its old contents gone: 0, or
 * -1 out of memory, with *p and *cap as they were. */
int qw_grow(void **p, size_t *cap, size_t bytes);

/* out[t os + r] = m x(t) + bias, over the pool. act is x as int8 in QW_QB
 * blocks (qw_quantize), or NULL for a float32 matrix. */
void qw_product(pk_qwen *q, float *out, size_t os, const pk_mat *m, const float *bias,
                const pk_act *act, const float *x, size_t xs, uint32_t T);
void qw_product_add(pk_qwen *q, float *x, float *tmp, size_t os, const pk_mat *m, const float *bias,
                    const pk_act *act, const float *in, size_t xs, uint32_t T);

/* Reserve activation buffers (and pack buffer when backend packs) for T x n. */
int  qw_act(pk_qwen *q, pk_act *act, uint32_t T, uint32_t n);
void qw_quantize_rows(const pk_act *act, const float *x, size_t xs, uint32_t t0, uint32_t nt);

/* x as int8 into q's buffers: T columns of n, column t at x + t xs */
int qw_quantize(pk_qwen *q, pk_act *act, const float *x, size_t xs, uint32_t T, uint32_t n);

/* The features of x[0, n) into q->mel, [C * chunk_mels][n_mels], zeros past
 * the T valid frames: 0, or -1 out of memory. */
int qw_mel(pk_qwen *q, const float *x, size_t n);

/* q->mel to q->audio: 0, or -1 out of memory. */
int qw_encode(pk_qwen *q);

/* Frames of audio token T mel frames make */
uint32_t qw_audio_tokens(uint32_t T);

/* Room in the decoder for a pass of T tokens, and a cache of cap in all: 0, or
 * -1 out of memory. The cache is 229 KB a token for 0.6B, and grown chunk by
 * chunk what it grew out of stayed in the peak: a 301 s recording, 8 threads,
 * peaked at 798 MB that way and 365 MB with the longest chunk's reserved first,
 * as qw_reserve does for pk_asr (macOS's footprint). */
int qw_room(pk_qwen *q, uint32_t T, size_t cap);

/* The decoder over the prompt: 0, or -1 out of memory. With ids NULL it stops
 * after the prefill, with logits at every position that holds tok (the
 * aligner's), [count][classes rows]; else it generates into q->ids up to
 * max_new tokens and returns how many. */
long qw_generate(pk_qwen *q, const uint32_t *prompt, size_t P, size_t max_new);
long qw_align_pass(pk_qwen *q, const uint32_t *prompt, size_t P, uint32_t **pred);
void qw_slot_free(qw_slot *s);
int  qw_slot_prefill(pk_qwen *q, qw_slot *s, const uint32_t *prompt, size_t P, size_t max_new);
int  qw_slots_step(pk_qwen *q, qw_slot **slots, uint32_t nb);

/* How well the model, over prompt with ids[0, n - 1) after it, gives ids, each token heard after those before
 * it, whatever this model would itself have said: *sum the log probabilities, *flips
 * the tokens it would have put another in front of. n, or -1. For comparing a
 * rounding with float32 on the same tokens (tests/qwenscore.c). */
long qw_score_pass(pk_qwen *q, const uint32_t *prompt, size_t P, const uint32_t *ids, size_t n,
                   double *sum, size_t *flips);
long qw_score(pk_qwen *q, const float *x, size_t n, const uint32_t *ids, size_t nids, double *sum,
              size_t *flips);

/* core/qwen_text.c */
int  qw_tokens_init(pk_qwen *q);
/* The BPE of text's bytes into out, up to cap: the count, which may be more. */
size_t qw_encode_text(const pk_qwen *q, const char *text, size_t n, uint32_t *out, size_t cap);
/* The aligner's word split: UTF-8 words, each NUL-terminated, into out, up to
 * cap bytes; the count of words, *bytes the room they want. span, if not NULL,
 * has room for two a word: each word's bytes in text, [span[2i], span[2i+1]). */
size_t qw_split_words(const char *text, char *out, size_t cap, size_t *bytes, size_t *span);
/* The n words of span with the punctuation each carries, as Parakeet's words
 * carry theirs: [from[i], to[i]) in text. A mark between two words closes
 * the first ("，" "." "”"), up to a space or a mark that opens ("“" "("
 * "《"), which and what follows it open the second; white space is no
 * word's. Words and their marks cover text but for white space, so a run
 * of words is text[from[first], to[last]). */
void qw_word_spans(const char *text, size_t n, const size_t *span, size_t *from, size_t *to);
/* A chunk's words, len seconds, fitted in place to its speech stretches sp
 * (seconds from the chunk's start, in order), as qw_chunk does: a word the
 * aligner put in a silence goes back to the speech beside it, one that
 * runs on into a silence ends where the speech does, and one with no
 * length shares the next word's. This is processing on top of the aligner,
 * and leaves its times on purpose (docs/QWEN.md, "Word times"). */
void qw_fit_words(pk_qwen_word *w, size_t n, const qw_span *sp, size_t ns, double len);
/* Monotone timestamps from the model's, in place, as Qwen's _fix_timestamps */
int  qw_fix_times(double *t, size_t n);

/* ------------------------------------------------------------ for pk_asr ---
 *
 * What core/asr.c hosts Qwen by, as it hosts Cohere (core/cohere.h): a
 * chunk as tokens in 10 ms steps, and those tokens' text and words.
 *
 * qw_chunk: x[0, n) heard as one chunk. A chunk Silero hears no speech in
 * is no tokens (this decoder writes "嗯。" into a silence: speech_only,
 * core/qwen.c). The text is Qwen's as parse_asr_output cleans it, and the
 * tokens are that text's own, the tokenizer's (qw_encode_text): the ids
 * the decoder wrote carry "language X<asr_text>" before the words and a
 * loop that the cleaning takes out, and are not the text's. With an
 * aligner, each token has the time of the word it spells, the aligner's
 * fitted to the chunk's speech (qw_fit_words), in steps of 10 ms; without
 * one every token is the whole chunk. language is a code of QW_LANG's, or
 * NULL for the model to say; context the words to expect, or NULL. The
 * count of tokens, *toks good until the next call; -1 out of memory.
 *
 * qw_language: Qwen's name for a code ("zh": "Chinese"), or NULL; and
 * qw_language_code the code for a name.
 *
 * qw_tok_text, qw_tok_words: n tokens' text, and their words as the
 * aligner splits that text (qw_split_words, qw_word_spans), a word the
 * tokens that begin in it; pk_ftext and pk_fwords for a Qwen model. */
long qw_chunk(pk_qwen *q, pk_qwen *aligner, const float *x, size_t n, const char *language,
              const char *context, const pk_ftok **toks);
int  qw_reserve(pk_qwen *q, size_t longest, const char *language, const char *context);
typedef int (*qw_each_fn)(void *arg, size_t i, const pk_ftok *t, long n, float *spare);
typedef struct {
    int (*get)(void *arg, size_t i, pk_pool *pool, pk_seg *c);
    void *arg;
} qw_seg_src;
int  qw_run_chunks(pk_qwen *q, pk_qwen *aligner, const pk_audio *x, const pk_seg *segs, size_t n,
                   const char *language, const char *context, qw_each_fn fn, void *arg);
int  qw_run_source(pk_qwen *q, pk_qwen *aligner, const pk_audio *x, const qw_seg_src *src,
                   pk_pool *vad_pool, size_t longest, const char *language, const char *context,
                   qw_each_fn fn, void *arg);
const char *qw_language(const char *code);
const char *qw_language_code(const char *name);
size_t qw_tok_text(const pk_model *m, const pk_ftok *t, size_t n, char *out, size_t cap);
size_t qw_tok_words(const pk_model *m, const pk_ftok *t, size_t n, pk_fword *out);

#endif /* PK_QWEN_H */
