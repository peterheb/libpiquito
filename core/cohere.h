/* Cohere Transcribe 2's working memory, and the passes that use it.
 * Internal: the public interface is at the end of piquito.h, and
 * docs/COHERE.md says what was measured.
 *
 * Audio takes Parakeet's road as far as the features (core/mel.c). The
 * encoder is a FastConformer too, with other parts in the same places
 * (core/cohere_encoder.c), and gives a vector each 80 ms. Where Parakeet's
 * decoder then walks those frames once with a state of fixed size, this
 * one is a small Transformer that reads all of them through
 * cross-attention at every token it writes, starting from a prompt that
 * names the language and the style (core/cohere_decoder.c). core/cohere.c
 * is a recording's chunks and the text.
 */
#ifndef PK_COHERE_H
#define PK_COHERE_H

#include "gpu.h"
#include "model.h"
#include "passes.h"
#include "pool.h"

/* ------------------------------------------------- Cohere Transcribe 2 --- */

/* The engine as it is run on its own: by pk_asr (core/asr.c), by piquito-c
 * bench for its stages' times, and by the checks. Not the library's API,
 * which is pk_asr for every recognizer.
 *
 * A second kind of recognizer (docs/COHERE.md): Cohere's Transcribe 2
 * models, whose file a pk_asr does not take. An encoder like Parakeet's,
 * and a decoder that writes the text a token at a time from a prompt, so
 * the caller may say the language, or leave the model to tell it, and
 * whether fillers and repeats are written.
 *
 * pk_model_cohere: whether m is one. pk_cohere_language: whether the model
 * was trained to be told `language`, a code such as "en" or "ja".
 *
 * pk_cohere_run: n samples at 16 kHz, 35 s at most, to the transcript's
 * tokens, *ids, the transcriber's until its next call: how many, -1 on a
 * chunk too long or out of memory, -2 on a language the model does not
 * take. pk_cohere_text: their text, as pk_ftext is of a recognizer's (out
 * may be NULL with cap 0, for the length).
 *
 * pk_cohere_transcribe: a recording, cut as pk_asr_transcribe cuts one
 * (pk_chunks, with chunks of opts' max_chunk_s), fn called with each
 * chunk's tokens and text in order; a chunk with no speech in it is not
 * run. 0, fn's own non-zero, or pk_cohere_run's error.
 *
 * pk_cohere_align, after pk_cohere_run: when each word of the chunk was
 * said, from two more heads on the encoder (docs/COHERE.md, "Word times").
 *
 * pk_cohere_score: for measuring a file's numerics against another run of
 * the model. The chunk heard, and the decoder made to follow ids[0, n) and
 * the end token after them: *sum the log probability it gives those n + 1
 * and *flips how many of them it would not have written itself. n + 1, or
 * pk_cohere_run's errors. */
typedef struct pk_cohere pk_cohere;
/* A word of a chunk: tokens [first, first + count) of it, from frame start
 * up to frame end of the chunk, a frame 10 ms; -1 and -1 for one with
 * nothing said in it (punctuation standing alone). */
typedef struct {
    uint32_t first, count;
    int32_t  start, end;
} pk_cohere_word;
typedef struct {
    const char *language;      /* NULL: the model tells it */
    int clean;                 /* fillers, repeats and false starts left out */
    double max_chunk_s;        /* 30; 35 at most */
} pk_cohere_opts;
typedef struct {
    size_t i, n;               /* chunk i of n */
    pk_seg at;                 /* its samples */
    const uint32_t *ids;
    size_t n_ids;
    const char *text;
    const pk_ftok *toks;        /* the tokens with their times (pk_cohere_align) */
    const pk_cohere_word *words;
    size_t n_words;
} pk_cohere_chunk;
typedef int (*pk_cohere_fn)(void *arg, const pk_cohere_chunk *c);
/* Seconds in each stage since the transcriber was made, and the tokens written */
typedef struct {
    double mel, encoder, cross, prefill, generate, align;
    size_t tokens;
} pk_cohere_times;

typedef struct { uint32_t layers, hidden, heads, kv_heads, mlp, max_tokens; } pk_cohere_info;

int        pk_model_cohere(const pk_model *m);
void       pk_cohere_describe(const pk_model *m, pk_cohere_info *out);   /* the decoder's shapes */
int        pk_cohere_language(const pk_model *m, const char *language);
pk_cohere *pk_cohere_new(const pk_model *m, int threads);     /* threads 0: the cores */
void       pk_cohere_free(pk_cohere *c);
int        pk_cohere_threads(const pk_cohere *c);
void       pk_cohere_defaults(pk_cohere_opts *o);
long       pk_cohere_run(pk_cohere *c, const float *x, size_t n, const pk_cohere_opts *o, const uint32_t **ids);
size_t     pk_cohere_text(const pk_model *m, const uint32_t *ids, size_t n, char *out, size_t cap);
int        pk_cohere_transcribe(pk_cohere *c, const pk_audio *x, const pk_cohere_opts *o, pk_cohere_fn fn,
                                void *arg);
long       pk_cohere_score(pk_cohere *c, const float *x, size_t n, const pk_cohere_opts *o,
                           const uint32_t *ids, size_t nids, double *sum, size_t *flips);
/* When each word of the chunk pk_cohere_run last heard was said
 * (core/cohere_align.c): ids its transcript, n tokens. *words, and *toks,
 * every token with a frame of 10 ms from the chunk's start and how many it
 * lasts (a word's tokens share its time), are the transcriber's until its
 * next call. The words, or -1 out of memory. In a file without the
 * alignment heads (pk_model_cohere_times 0) there are no words, and the
 * tokens are spread over the chunk. */
int        pk_model_cohere_times(const pk_model *m);
long       pk_cohere_align(pk_cohere *c, const pk_cohere_opts *o, const uint32_t *ids, size_t n,
                           const pk_ftok **toks, const pk_cohere_word **words);
void       pk_cohere_times_get(const pk_cohere *c, pk_cohere_times *out);
#ifdef PK_ANE
struct pk_ane;
void       pk_cohere_set_ane(pk_cohere *c, struct pk_ane *e);
#endif
#ifdef PK_QNN
struct pk_qnn;
void       pk_cohere_set_qnn(pk_cohere *c, struct pk_qnn *e);
#endif
int        pk_cohere_set_gpu(pk_cohere *c, int mode);
int        pk_cohere_ensure_gpu(pk_cohere *c);
int        pk_cohere_gpu(const pk_cohere *c, pk_gpu_info *out);
int        pk_cohere_gpu_open(pk_cohere *c, pk_gpu_info *out);
void       pk_cohere_drop_gpu(pk_cohere *c, const char *reason);

/* Decoder thread count for the CPU pipeline (core/cohere.c, also shared by
 * core/probe.c): enc_work is n_layers * d_model * d_model. For nth < 5 the
 * pipeline is inactive and all threads decode together. */
int        pk_cohere_dec_threads(int nth, size_t enc_work);


/* Activations are int8 in blocks of this many inputs, as Parakeet's
 * encoder's are (AGENT_NOTES.md, "Why int8") */
#define CO_QB 32
/* Encoder frames an item of the subsampling makes: 2. Fewer rows of the
 * first stage for a thread to hold, and more items than threads, against
 * an item's edge rows being made again by its neighbour. Cohere nano,
 * test.wav, piquito-c bench, 8 frames an item against 2, 2026-12-08: a Pi 5
 * at 4 threads 3.760 to 3.774 s and 3.712 to 3.735; a 9950X at 16 threads
 * 0.369 to 0.374 and 0.362 to 0.369 (its encoder 0.127 to 0.129 and 0.121
 * to 0.123); a 12900HK at 6 threads and an M4 Pro at 8 level (0.855 to
 * 0.858 and 0.349 to 0.350, both). On one
 * thread 2 is the slower by 0.6% (9950X 1.071 and 1.078 s, 12900HK 2.466
 * and 2.480). backend/neon-dp/CLIMB.md, 2026-12-08; the 8 before it,
 * backend/avx2/CLIMB.md, 2026-12-07. And the queries an item of an
 * attention takes. */
#define CO_SUB_BLOCK 2
#define CO_ATT_BLOCK 16
/* The longest chunk, in seconds: the checkpoint's own (max_audio_clip_s) */
#define CO_MAX_CHUNK_S 35

typedef struct {
    float  *mel;               /* pk_mel_block's scratch */
    float  *s1, *s2, *s3, *s4; /* the subsampling's stages for an item, channel-last */
    int8_t *aq;                /* and its int8 activations */
    float  *ad;
    float  *sc;                /* an attention head's scores for a block of queries */
    size_t  sc_cap;
    float  *gather;            /* a tile of a boundary head's convolution's input */
    size_t  gather_cap;
} co_thread;

/* A word of a chunk's transcript (core/cohere_align.c): its tokens, its
 * labels in c->labels, and its start and end in 10 ms frames, -1 with no
 * label to time it by */
typedef struct {
    uint32_t first, count, lab0, nlab;
    int32_t  start, end;
} co_word;

/* The tokens each side of co_generate's race times (core/cohere_decoder.c) */
#define CO_TOK_RACE 8
/* Active slots needed to start racing the two widths in co_slots_step */
#define CO_DEC_RACE_MIN 6

/* Multi-chunk batched decoding slot (core/cohere_decoder.c, core/cohere.c):
 * holds one chunk's saved features, alignment taps, self/cross KV caches, and
 * generated token state so up to CO_BATCH_MAX chunks share every decoder and
 * head matrix read in lockstep (bit-exact to T=1). */
typedef struct {
    float *ck, *cv;            /* FP32 fallback when HD % 32 != 0 or HD > 256 */
    int8_t *ck_q, *cv_q;       /* int8 cross keys (PK_Q8 panels) & row-major values */
    float *ck_s, *cv_s;        /* per-frame scales [L * QH * cap] */
    size_t cap;                /* frames allocated (multiple of 16) */
} co_cross_kv;

#define CO_BATCH_MAX 16
typedef struct {
    size_t chunk_idx;
    pk_seg seg;
    uint32_t T0, A;
    float *feat, *hc, *hb;
    size_t feat_cap, tap_cap;
    co_cross_kv cross;
    float *kc, *vc;
    size_t cache_cap;
    uint32_t *ids;
    size_t ids_cap, n_ids, pos;
    uint32_t next_tok;
    int active, state;         /* state: 0 free, 1 decoding, 2 done, 3 encoding, 4 ready */
} co_slot;

#define CO_LANES_MAX 4

struct pk_cohere {
    const pk_model *m;
    const pk_coherew *w;
    pk_pool *pool;
#ifdef PK_WIN_PAGES
    pk_pages pages;                /* first use of a mapped model on CPU */
    int retry_width;               /* one encoder trial without the reader */
#endif
    int nth;                       /* pool capacity (threads allocated) */
    int wide;                      /* active worker count for single-chunk encoder */
    int fast_nth;                  /* non-slowest core count (when hybrid and > 1) */
    int dec_wide;                  /* active worker count for batched decode (0 until raced) */
    int tune_hybrid;               /* 1 until first single-chunk encode races fast_nth vs nth */
    double dec_ratio[CO_TOK_RACE]; /* paired all/fast step-time ratios during dec_wide race */
    double dec_pair_dt;            /* first half of current matched-nrun race pair */
    uint32_t dec_pairs;            /* completed matched-nrun race pairs */
    uint32_t dec_race_nrun;        /* nrun of current half-completed race pair (0 = none) */
    int dec_pair_side;             /* side (0=all, 1=fast) of current half-pair */
    int dec_warm;                  /* warmup steps completed for dec_wide race */
    pk_pool *lane_drive;           /* driver pool for parallel CPU encoder lanes */
    pk_pool *enc_bg;               /* background driver for overlapped CPU encode+decode */
    struct pk_cohere *lanes[CO_LANES_MAX + 1]; /* lanes[1..CO_LANES_MAX] helper transcribers */
#ifdef PK_ANE
    struct pk_ane *ane;            /* borrowed from pk_asr or caller; not freed here */
    float *ane_x;                  /* [Te][D] when encoder runs on ANE (avoids CPU ebuf) */
    size_t ane_x_cap;
#endif
#ifdef PK_QNN
    struct pk_qnn *qnn;            /* borrowed from pk_asr or caller; not freed here */
    float *qnn_x;                  /* [Te][D] when encoder runs on QNN (single-chunk) */
    size_t qnn_x_cap;
    void *qnn_slots;               /* persistent double-buffered QNN pipeline workspace */
#endif
    pk_gpu_cohere *gpu;            /* Vulkan GPU encoder when active */
    int            gpu_mode;       /* PK_GPU_MODE_OFF / AUTO / FORCE */
    int            gpu_tried;
    pk_gpu_info    gpu_info;
    pk_pool       *gpu_pool;       /* 1 background thread for overlapped GPU batching */
    void          *gpu_gb;         /* persistent double-buffered GPU batch workspace */
    float         *gpu_x;          /* [Te][D] when encoder runs on GPU (single-chunk) */
    size_t         gpu_x_cap;
    int tok_wide;                  /* the threads a token runs on; 0 until co_generate's race says */
    double tok_took[2][CO_TOK_RACE];   /* the race's tokens: on every thread, on two */
    uint32_t tok_n[2];
    co_thread *tws;
    pk_cohere_times times;

    /* the features */
    float *y, *feat;
    const float **win;
    size_t y_cap, feat_cap, win_cap;

    /* the encoder: every buffer T frames of what its name's comment says */
    float *ebuf;
    size_t ebuf_cap;
    float *s5;                 /* [C * n_mels / 8]: the subsampling, before its projection */
    float *x, *n, *r;          /* [D]: the stream, its norm, a product to add to it */
    float *g, *u;              /* [ff_dim], [max(ff_dim, 2D)]: gate, up; the GLU's input */
    float *q, *k, *v, *o;      /* [D] */
    float *kp, *vp;            /* the keys and values as pk_k_gemm_f32's panels */
    float *rc, *rs;            /* [dk / 2]: each frame's rotation */
    uint32_t A;                /* frames the last encode made, in x */

    /* int8 activations, one set live at a time */
    int8_t *aq;
    float *ad;
    size_t aq_cap, ad_cap;
    pk_packed packed;

    /* the decoder: every buffer T tokens of its width */
    float *dbuf;
    size_t dbuf_cap;
    float *h, *dn, *dq, *dk, *dv, *da, *dg, *du, *dr, *drc, *drs;
    float *kc, *vc;            /* self-attention's keys and values of every token so far */
    size_t cache_cap;          /* tokens they hold */
    float *xb;                 /* [A][H]: the encoder's output at the decoder's width */
    float *xk, *xv;            /* [A][Q]: a layer's cross keys and values before the panels */
    size_t xb_cap;             /* frames xb/xk/xv hold */
    co_cross_kv cross;         /* every layer's cross keys and values */
    float *logits;
    size_t logits_cap;

    uint32_t *ids;
    size_t ids_cap;
    char *text;
    size_t text_cap;

    /* word times (core/cohere_align.c) */
    uint32_t T;                /* the last chunk's feature frames */
    float *hc, *hb;            /* [A][D]: the blocks' outputs the CTC and boundary heads read */
    size_t hc_cap, hb_cap;
    co_word *words;
    int32_t *labels;
    size_t n_words, n_labels, words_cap, labels_cap;
    int timed;                 /* 0 no word timed, 1 by the alignment alone, 2 placed */
    float *ctc, *em, *bbuf;
    float *ctcw;               /* a bf16 CTC head's panel widened, one a thread */
    size_t ctcw_cap;
    double *alpha;
    uint32_t *panel;           /* the CTC head's panels a transcript needs */
    size_t panel_cap;
    unsigned char *bp;
    uint32_t *span;
    double *score;
    void *dp;
    size_t ctc_cap, em_cap, alpha_cap, bbuf_cap, bp_cap, span_cap, score_cap, dp_cap;
    pk_ftok *toks;
    size_t toks_cap;
    pk_cohere_word *wout;
    size_t wout_cap;
    void *bh_q8;               /* lazily quantized int8 boundary-head weights */

    /* persistent multi-chunk decoder slots (avoids per-call page faults) */
    co_slot *slots;
    int n_slots;
};

/* bytes of memory, 64-byte aligned, or NULL: posix_memalign (_aligned_malloc
 * on Windows); free with co_free */
void *co_alloc(size_t bytes);
void  co_free(void *p);

/* A buffer of at least bytes, 64-byte aligned, its old contents gone: 0, or
 * -1 out of memory, with *p and *cap as they were. */
int co_grow(void **p, size_t *cap, size_t bytes);

/* x as int8 into c's buffers: T columns of n, column t at x + t xs. 0, or
 * -1 out of memory. */
int co_quantize(pk_cohere *c, pk_act *act, const float *x, size_t xs, uint32_t T, uint32_t n);

/* The RMS norm of T rows of n (co_rms) into out, and out as int8 in act:
 * co_rms_rows and co_quantize in one pass, 16 rows an item, each quantized
 * by the thread that normed it. 0, or -1 out of memory. */
int co_rms_quantize(pk_cohere *c, pk_act *act, float *out, const float *x, uint32_t T, uint32_t n,
                    const float *w, float eps);

/* act's room for T columns of n (0, or -1), and its columns [t0, t0 + nt)
 * from x's rows: what co_quantize does, for a pass that quantizes its own
 * rows as it makes them */
int co_act(pk_cohere *c, pk_act *act, uint32_t T, uint32_t n);
void co_quantize_rows(const pk_act *act, const float *x, size_t xs, uint32_t t0, uint32_t nt);

/* out[t os + r] = m x(t) + bias, over the pool. act is x as int8
 * (co_quantize), read where m is int8; x the floats, read where it is
 * float32. */
void co_product(pk_cohere *c, float *out, size_t os, const pk_mat *m, const float *bias,
                const pk_act *act, const float *x, size_t xs, uint32_t T);

/* x[t os + r] += m in(t) + bias: a module's last product, onto the
 * residual stream. An int8 matrix of one plane is added by the kernel as
 * it is made; any other is made in tmp, [T][os], and added from there:
 * the same bits, x + (m in + bias). */
void co_product_add(pk_cohere *c, float *x, float *tmp, size_t os, const pk_mat *m, const float *bias,
                    const pk_act *act, const float *in, size_t xs, uint32_t T);

/* The same on the calling thread, for T columns of its own (an item of the
 * subsampling's): aq and ad its room for them as int8 */
void co_product_here(float *out, size_t os, const pk_mat *m, const float *bias, const float *x,
                     size_t xs, uint32_t T, int8_t *aq, float *ad);

/* An RMS norm of T rows of n: out = x / sqrt(mean(x^2) + eps) * w, the sum
 * in backend/kernels.h's lanes. out may be x. */
void co_rms(float *out, const float *x, uint32_t n, const float *w, float eps);
void co_rms_rows(pk_cohere *c, float *out, const float *x, uint32_t T, uint32_t n, const float *w,
                 float eps);

/* A head's vector of HD, rotated to its position: c and s the cosines and
 * sines of the position times each of the HD / 2 frequencies */
void co_rotate(float *x, const float *c, const float *s, uint32_t HD);

/* dst[i] += src[i] */
void co_add(float *dst, const float *src, size_t n);

/* The features of x[0, n) into c->feat, [T][n_mels]: T, or -1 out of memory */
long co_mel(pk_cohere *c, const float *x, size_t n);

/* c->feat's T0 frames to c->x, [A][d_model]: 0, or -1 out of memory */
int co_encode(pk_cohere *c, uint32_t T0);

/* The encoder's output readied for the decoder: its cross-attention's keys
 * and values, every layer's. 0, or -1 out of memory. */
int co_cross(pk_cohere *c);

/* The decoder over the prompt's P tokens, then writing up to max_new into
 * c->ids, stopping before the end token: how many, or -1 out of memory. */
long co_generate(pk_cohere *c, const uint32_t *prompt, size_t P, size_t max_new);

void co_cross_kv_free(co_cross_kv *kv);
void co_slot_free(co_slot *s);
int  co_slot_cross(pk_cohere *c, co_slot *s, const float *x, uint32_t A);
int  co_slot_prefill(pk_cohere *c, co_slot *s, const uint32_t *prompt, size_t P);
int  co_slots_step(pk_cohere *c, co_slot **slots, uint32_t nb, size_t max_new);

/* How well the model, over prompt with ids[0, n - 1) after it, gives ids:
 * *sum the log probabilities, *flips the tokens it would have put another
 * in front of. n, or -1. */
long co_score(pk_cohere *c, const uint32_t *prompt, size_t P, const uint32_t *ids, size_t n,
              double *sum, size_t *flips);

/* ids[0, n) as the words that are timed, c->words, each with the alignment
 * head's labels for its text, in c->labels: 0, or -1 out of memory. */
/* pk_cohere_text and pk_text for this family: the ids n fields of
 * int32 or uint32, stride bytes apart */
size_t co_text(const pk_model *m, const void *ids, size_t stride, size_t n, char *out, size_t cap);
/* pk_words for this family: co_words' words of the tokens, a token each
 * where the text is written without spaces, with their tokens' times */
size_t co_tok_words(const pk_model *m, const pk_ftok *t, size_t n, pk_fword *out);
int co_words(pk_cohere *c, const char *language, const uint32_t *ids, size_t n);

/* The times of the chunk last heard, whose transcript is ids[0, n), in
 * the language given or NULL: c->words, and c->toks, every token a 10 ms
 * frame of the chunk's T. 0, or -1 out of memory. */
int co_align(pk_cohere *c, const char *language, const uint32_t *ids, size_t n, uint32_t T);
void co_align_free(void *bh_q8);

/* Run n chunks of audio x through features, encoder (pipelined on ANE/QNN/GPU
 * when active and n > 1), decoder and alignment, calling fn in order. */
typedef int (*co_chunk_done_fn)(void *arg, size_t i, pk_seg seg, const uint32_t *ids, long n_ids,
                                const pk_ftok *toks, const pk_cohere_word *words, long n_words);
int co_run_chunks(pk_cohere *c, const pk_audio *x, const pk_seg *segs, size_t n,
                  const pk_cohere_opts *o, co_chunk_done_fn fn, void *arg);

/* Streaming chunk source matching pk_chunk_src (core/asr.h): get returns 1
 * with chunk i in *c, 0 at end of recording, or -1 on failure. */
typedef struct {
    int (*get)(void *arg, size_t i, pk_pool *pool, pk_seg *c);
    void *arg;
} co_seg_src;
int co_run_source(pk_cohere *c, const pk_audio *x, const co_seg_src *src, pk_pool *vad_pool,
                  size_t longest, const pk_cohere_opts *o, co_chunk_done_fn fn, void *arg);

#endif /* PK_COHERE_H */
