/* A transcriber's working memory and the passes that use it (asr.c,
 * encoder.c, decoder.c). Internal. */
#ifndef PK_ASR_H
#define PK_ASR_H

#include "model.h"
#include "passes.h"
#include "pool.h"

/* Encoder frames the subsampling deals to a thread at a time. Its stages
 * run a row at a time inside one (core/encoder.c, sub_item), so this sets
 * only how often the rows at a block's edges are computed twice. */
#define PK_SUB_BLOCK 8

/* Queries the attention takes at a time on one thread */
#define PK_ATT_BLOCK 16

/* Which recording of PK_TUNE_FRAMES or more races every core against the
 * fast kind (core/encoder.c, layers): the second */
#define PK_TUNE_AT 2

/* A chunk keeps few of many threads busy: each pass is a job over the
 * pool, and each job waits for its slowest item. Several transcriptions
 * at once, each on its share of the threads, keep more of them busy; but
 * a Pi 5's four cores gave its one transcriber's rate as two of two
 * threads and 0.91 of it as four of one (backend/avx2/CLIMB.md,
 * 2026-11-02). So a lane for each PK_LANE_THREADS threads, PK_LANES_MAX
 * at most (core/asr.c, run_lanes). */
#define PK_LANE_THREADS 4
#define PK_LANES_MAX    16

typedef struct {
    float  *s1, *s2, *s3, *s4;       /* the subsampling's stages: windows of rows, and a block's output */
    int8_t *aq;                      /* its pointwise convolutions' int8 input */
    float  *ad;
    float  *qu, *qv;                 /* a block of queries plus each position bias */
    float  *sc, *bd;                 /* its scores, and their position half */
    float  *mel;                     /* a block of power spectra, and the FFT's scratch */
    float  *row;                     /* a frame of a layer norm's output, or of the hidden's */
} pk_thread_ws;

/* The engine's own tokens and words, in the model's time steps (Parakeet's
 * encoder frames; 10 ms for Cohere): what the search writes, and what the
 * transcriber's seams and retries were measured in. The public ones
 * (piquito.h) are these in samples, made by pk_heard_of. */
/* pk_ftok and pk_fword are core/model.h's, which every engine includes. */

/* SentencePiece's decoding of n tokens with NeMo's one change, or a Cohere
 * vocabulary's: UTF-8, NUL-terminated in out[cap]; the length, and with
 * cap or more of it, what fits, cut at a character */
size_t pk_ftext(const pk_model *m, const pk_ftok *t, size_t n, char *out, size_t cap);
/* The words of n tokens as NeMo groups them, or a Cohere model's: out has
 * room for n */
size_t pk_fwords(const pk_model *m, const pk_ftok *t, size_t n, pk_fword *out);
/* Of word w of tokens t, the last token with a letter or a digit, whose
 * end is pk_word's said: its index in t, or -1 where it has none */
int32_t pk_fword_letters(const pk_model *m, const pk_ftok *t, const pk_fword *w);

/* Samples in a model's time step */
int32_t pk_model_step(const pk_model *m);

/* What a pk_heard points at, grown as it needs and kept */
typedef struct {
    char *text, *word;
    size_t text_cap;
    pk_tok *t;
    pk_word *w;
    pk_fword *fw;
    pk_ftok *ft;
    size_t cap;
} pk_hbuf;

/* n tokens as what was heard, in b: 0, or -1 if memory runs out. starts:
 * NULL, or for each token 1 where a word starts whatever its piece, the
 * first token of each stretch heard on its own that the tokens were spliced
 * from (core/transcribe.c's chunk and its retries), and the text has a
 * space before it */
int  pk_heard_of(const pk_model *m, const char *language, const pk_ftok *t, long n, const unsigned char *starts,
                 pk_hbuf *b, pk_heard *out);
/* A heard's tokens back in steps, in b->ft: 0, or -1 */
int  pk_heard_ftoks(const pk_model *m, const pk_heard *h, pk_hbuf *b);
void pk_hbuf_free(pk_hbuf *b);

/* A piece with no letter or digit in it, past its space (core/sentences.c) */
int pk_punct_piece(const char *s, size_t len);
/* A mark that ends a sentence, or a part of one, in a script that has its
 * own: 。 and 、, Arabic's ؟ (core/sentences.c) */
int pk_ends_sentence(uint32_t c);
int pk_ends_part(uint32_t c);

/* Text of byte pieces, and of words written without spaces (core/tokens.c) */
int32_t pk_utf8_next(const unsigned char *s, size_t n, size_t *i, int *bad);
int     pk_is_cjk(int32_t c);
size_t  pk_piece_bytes(const pk_model *m, uint32_t id, const unsigned char **out, int *byte, int *mark);
size_t  pk_token_words(const pk_model *m, const pk_ftok *t, size_t n, const unsigned char *starts, int each,
                       pk_fword *out);

/* What the caller says of the stretches after this call (pk_ask): 0, or -1
 * where the model cannot take it, which leaves what was said before */
int pk_asr_set_ask(pk_asr *a, const pk_ask *ask);
/* pk_asr_run to the engine's tokens: a->toks */
long pk_asr_run_f(pk_asr *a, const float *x, size_t n, const pk_ftok **toks);

#ifdef PK_WIN_PAGES
/* Lend a worker until the first CPU chunk has been encoded.
 * Begin returns one if a worker was borrowed. */
int  pk_pages_begin(pk_pages *r, pk_pool *pool, const pk_model *m);
void pk_pages_end(pk_pages *r, pk_pool *pool, int reading);
#endif

struct pk_asr {
    const pk_model *m;
    pk_pool *pool;
#ifdef PK_WIN_PAGES
    pk_pages pages;                /* first use of a mapped model on CPU */
#endif
    int nth;
    /* A Cohere Transcribe model's engine (core/cohere.h), where m is one:
     * then pool is its pool, and nothing below but ask, vad and pcm is
     * used */
    struct pk_cohere *co;
    /* A Qwen3-ASR model's engine (core/qwen.h), hosted the same way, and
     * the forced aligner's that times its words (pk_asr_use_aligner), or
     * NULL: both freed with the transcriber */
    struct pk_qwen *qw, *aligner;
    /* A GigaAM Multilingual v2 model's engine (core/gigaam.h), where m is one */
    struct pk_gigaam *ga;
    /* What the caller said of the recording (pk_asr_set_ask); language is a
     * copy */
    pk_ask ask;
    char ask_language[16];
    char *ask_context;          /* a copy too, for a model that takes one */
    /* Every core, or the fast kind alone (pk_os_fast_cores, `fast` of them)
     * where the cores are of two kinds and the threads are libpiquito's choice:
     * `tune` the long recordings until the one that times the encoder's
     * layers on each (encoder.c, layers), `wide` the threads the passes
     * run on. */
    int fast, wide, tune;
    /* The caller's fast mode (pk_asr_set_fast_mode): the encoder's
     * activations in blocks of 64 where an input allows, not 32 */
    int qb64;
    /* The encoder on the Neural Engine, where the caller gave a Core ML
     * model (pk_asr_use_ane; make ANE=1): npu/ane.h */
    struct pk_ane *ane;
    /* the Neural Engine's calls in flight (asr.c, ane_chunks): each slot's
     * features in and encoder frames out, ane_cap feature frames each */
    float *ane_feat[4], *ane_x[4];
    size_t ane_cap;
    /* The encoder on Qualcomm's NPU, where the caller asked for it
     * (pk_asr_use_qnn; make QNN=1): npu/qnn.h */
    struct pk_qnn *qnn;
    /* Opportunistic GPU encoder (gpu/gpu.h): mode 0=off, 1=auto, 2=force;
     * opened lazily on first encode unless disabled or an NPU is set. */
    int                   gpu_mode;
    int                   gpu_tried;
    struct pk_gpu_asr    *gpu;
    struct pk_gpu_gigaam *gpu_ga;
    pk_gpu_info           gpu_info;
    /* Batched GPU encoder slots (asr.c, gpu_chunks): up to 4 chunks per submit,
     * double-buffered encoder outputs + 4 lightweight decoder workers for
     * overlapped parallel CPU decoding behind the next GPU batch. */
    float                *gpu_feat[4];
    float                *gpu_x[2][4];
    float                *gpu_fproj[4];
    int8_t               *gpu_aq[4];
    float                *gpu_ad[4];
    pk_asr               *gpu_dec[4];
    struct pk_gigaam     *gpu_ga_dec[4];
    size_t                gpu_cap;
    /* A recording's chunks several at once (core/asr.c, run_lanes): at
     * most `lanes`, lane j > 0 a transcriber of its own on this one's
     * model, made the first time a run needs it, lane 0 this one; `drive`
     * the threads that run them, one a lane. */
    int lanes;
    pk_asr **lane;
    pk_pool *drive;
    /* pk_asr_transcribe's VAD, made the first time it runs and kept, with
     * a block's activations for each of the pool's threads */
    pk_vad *vad;
    /* the samples of the chunk being heard, read from the recording
     * (pk_audio) as it comes: pcm_cap of them */
    float *pcm;
    size_t pcm_cap;

    size_t cap;                      /* feature frames the buffers below hold */
    void  *mem;

    /* the features */
    float *mel_scratch, *feat;       /* feat: [T0][n_mels] */
    const float **win;

    /* the encoder, Te frames */
    float *s5;                       /* [Te][F3 C]: the subsampling's output, flattened */
    float *x, *h, *u;                /* [Te][D], [Te][D], [Te][max(F, 2D)] */
    float *q, *o;                    /* [Te][D] */
    float *pe, *p;                   /* [2Te-1][D]: positions, and their projection */
    float *kp, *vp, *pp;             /* K, V and P per head, as pk_k_gemm_f32 panels */
    pk_act act, ape, hid;            /* int8 activations; the positions'; the feed-forward's hidden */
    pk_packed packed;                /* a product's of them, in the backend's order (passes.h) */
    pk_thread_ws *tws;

    /* the decoder */
    float *fproj[2];                 /* [Te][J]: the joint's encoder half, a chunk's and the next's */
    int dsplit;                      /* the search's widest products split over the pool */
    float *dx, *gates, *dh, *dc, *gp, *z, *logit;
    pk_act dact;
    pk_ftok *toks;
    size_t ntoks, toks_cap;
    pk_hbuf heard;                   /* pk_asr_run's, and pk_asr_run_chunks' */
};

/* Lazy-open GPU encoder for this transcriber (returns 1 if GPU is active). */
int  pk_asr_ensure_gpu(pk_asr *a);
void pk_asr_drop_gpu(pk_asr *a, const char *reason);

/* The encoder over T0 feature frames in a->feat: a->x holds the output,
 * Te frames, which it returns. */
uint32_t pk_encode(pk_asr *a, uint32_t T0);

/* The joint's encoder half of Te encoder frames in a->x, every frame at
 * once: f[Te][J] */
void pk_joint_frames(pk_asr *a, uint32_t Te, float *f);

/* TDT's greedy search over Te frames whose joint half is f: a->toks.
 * Returns the token count, or -1 if memory runs out. With split, its
 * widest products go over the pool's first threads, from the thread that
 * runs its jobs; without, the search runs on a thread of its own beside
 * them (pk_pool_aside), each product whole. */
long pk_decode(pk_asr *a, uint32_t Te, const float *f, int split);

/* pk_asr_run_chunks with a hook that can stop it: each(arg, i, toks,
 * count, spare) has chunk i's tokens, on the calling thread, and returns
 * nonzero to stop there (which the call returns). spare is a joint buffer
 * of a's free until each returns, the one chunk i used where one chunk
 * runs at a time, while the other holds chunk i + 1's encoder output:
 * pk_retry_run may use it then, and only it (core/transcribe.c). x's reads
 * may come from several threads at once where the run takes lanes: the
 * caller gives one whose read takes turns (pk_audio_turns). */
typedef int (*pk_each_fn)(void *arg, size_t i, const pk_ftok *toks, long count, float *spare);
int pk_run_chunks_with(pk_asr *a, const pk_audio *x, const pk_seg *c, size_t n,
                       pk_each_fn each, void *arg);

/* pk_run_chunks_with for chunks cut from the recording as it comes
 * (core/transcribe.c, the cuts): get has chunk i in *c and returns 1, 0
 * where the recording has no more, or -1. It is asked for each chunk once,
 * in order, by whichever lane takes it, and may wait for the recording; it
 * hears what it needs of it on pool, the asking lane's. longest is the
 * most samples a chunk has. */
typedef struct {
    int (*get)(void *arg, size_t i, pk_pool *pool, pk_seg *c);
    void *arg;
} pk_chunk_src;
int pk_run_source_with(pk_asr *a, const pk_audio *x, const pk_chunk_src *src, size_t longest,
                       pk_each_fn each, void *arg);

/* samples [at, at + n) of x into out: 0, or -1 where they are not in x or
 * its read fails */
int pk_audio_read(const pk_audio *x, int64_t at, float *out, size_t n);

/* x with its reads one at a time, from whichever thread makes them: *t
 * reads x under lock, which pk_audio_turns makes (0, or -1 if memory runs
 * out) and pk_audio_turns_free frees. */
typedef struct {
    pk_audio x;
    pk_lock *lock;
} pk_turns;

int  pk_audio_turns(pk_turns *t, const pk_audio *x, pk_audio *out);
void pk_audio_turns_free(pk_turns *t);

/* pk_asr_run on n samples no longer than the longest chunk of the run in
 * progress, its joint half in spare: its tokens in *toks, the count, or -1. */
long pk_retry_run(pk_asr *a, const float *x, size_t n, float *spare, const pk_ftok **toks);

/* The language of the nt tokens a has just heard: the one asked, or the one
 * a model that tells it said; NULL where neither is. */
const char *pk_heard_language(const pk_asr *a, long nt);

/* Stage times for a hosted Qwen recognizer (and its aligner, if attached):
 * returns 1 if a hosts Qwen, else 0. */
int pk_asr_qwen_times(const pk_asr *a, double *mel, double *enc, double *pre, double *gen,
                      size_t *toks, double *align);

/* pk_vad_probs with Silero's encoder over the pool's active threads, a run
 * of blocks at a time, and the LSTM on the calling thread after each run:
 * the same bits, since a block's encoder needs only its own samples and the
 * 64 before them (core/vad.c), however the frames are cut into calls.
 * pk_vad_probs itself where the pool is one thread, or the threads' memory
 * cannot be had. */
void pk_vad_probs_on(pk_vad *v, pk_pool *pool, const float *x, size_t n, float *probs);

/* Silero's probability for each 32 ms frame of x, read a run of frames at a
 * time (pk_vad_run_frames) and the stream made new first: pk_asr_vad's, and
 * Qwen's (core/qwen.c). The frame count, or -1 if a read fails or memory
 * runs out. */
long pk_vad_audio(pk_vad *v, pk_pool *pool, const pk_audio *x, float *probs);

/* The frames one of pk_vad_probs_on's runs takes on this pool: a call
 * given a multiple of it runs whole runs, as one call over the recording
 * would. */
size_t pk_vad_run_frames(const pk_pool *pool);

/* pk_chunks' two parts, for a recording cut as it comes (core/transcribe.c,
 * the cuts): the speech chunk that opens with segment i, and a gap's
 * pieces (core/asr.c has each). */
int pk_chunk_at(const pk_seg *s, size_t n, int64_t peek, int ended, int64_t total, size_t i,
                int64_t max_len, int64_t ctx, int64_t pause, pk_seg *c, pk_seg *w, size_t *last);
int64_t pk_gap_pieces(int64_t a, int64_t b, int64_t max_len, int64_t ctx);
int pk_gap_chunks(const pk_audio *x, int64_t a, int64_t b, int64_t max_len, int64_t ctx, int64_t lim,
                  pk_seg *out, pk_seg *win, size_t *k);

/* pk_chunks, with what each chunk is heard in (core/transcribe.c): win[k]
 * is out[k] and, where out[k]'s cut falls in a silence shorter than pause,
 * ctx of the recording past it, room left for that in its max_len. A gap's
 * pieces are of at most max_len - ctx, each heard ctx past its cut, and
 * one of 1 to 3 s is a chunk where it is audible and ctx past it is
 * there (pk_gap_chunks). out has room for 2 n + 2 + x->n / (max_len - ctx).
 * With ctx 0, out is pk_chunks', and win NULL is allowed. */
long pk_chunks_past(const pk_audio *x, const pk_seg *s, size_t n, int64_t max_len, int64_t ctx,
                    int64_t pause, pk_seg *out, pk_seg *win);

/* Encoder frames T0 feature frames make: three halvings, each rounding up. */
static inline uint32_t pk_enc_frames(uint32_t T0) {
    uint32_t t = T0;
    for (int i = 0; i < 3; i++) t = (t + 1) / 2;
    return t;
}

/* Run fn over [0, items) on the transcriber's pool */
static inline void pk_par(pk_asr *a, pk_job_fn fn, void *arg, int items) {
    pk_pool_run(a->pool, fn, arg, items);
}

/* Matrix products and their activations, split over the pool: a.T columns
 * of x (column t at x + t * xs) quantized into act in blocks of qb, then
 * out = w act (+ bias) (+ out, with add). */
void pk_quantize(pk_asr *a, pk_act *act, const float *x, size_t xs, uint32_t T, uint32_t n,
                 uint32_t qb);
void pk_gemm(pk_asr *a, float *out, size_t os, const pk_q8 *w, const float *bias,
             const pk_act *act, int add);

#endif /* PK_ASR_H */
