/* Qwen3-ASR and its forced aligner, end to end: a chunk's prompt, its tokens
 * and text; a recording's chunks; the aligner's words.
 *
 * Upstream's own path takes up to 20 minutes in a go, cut by energy. Here a
 * recording is cut as Parakeet's is, at its pauses by Silero (pk_chunks), at
 * at most 30.72 s by default, as a token's cost grows with the tokens before it
 * and its cached keys take 229 KB each. What that does to the words against
 * upstream's longer chunks is unmeasured (the features' per-clip ceiling and
 * the decoder's context both change).
 */
#include "qwen.h"
#include "asr.h"
#include "env.h"
#include "pkf.h"
#include "os.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <malloc.h>
void *qw_alloc(size_t bytes) { return _aligned_malloc(bytes ? ((bytes + 63) & ~(size_t)63) : 64, 64); }
void  qw_free(void *p) { _aligned_free(p); }
#else
void *qw_alloc(size_t bytes) {
    void *p = NULL;
    return posix_memalign(&p, 64, bytes ? bytes : 64) ? NULL : p;
}
void qw_free(void *p) { free(p); }
#endif

/* Tokens a chunk may generate. Speech is at most a few tokens a second, in
 * English or Chinese, so this is room for everything but a repetition loop, and
 * a bound on the cache: 64 + 20/s at 229 KB each. */
static size_t max_tokens(const pk_qwen *q, size_t n, const pk_qwen_opts *o) {
    if (o && o->max_new)
        return (size_t)o->max_new;
    return 64 + 20 * (n / q->m->sample_rate + 1);
}

pk_qwen *pk_qwen_new(const pk_model *m, int threads) {
    if (!m || !m->qwen)
        return NULL;
    pk_qwen *q = calloc(1, sizeof *q);
    if (!q)
        return NULL;
    const pk_qwenw *w = m->qwen;
    q->m = m;
    q->w = w;
    q->gpu_mode = PK_GPU_MODE_AUTO;
    /* Allocate pool for all physical cores when threads == 0, but keep active
     * threads on pk_os_cores_but_slowest() for single-chunk and batched decode
     * (where E-core barriers stall P-cores). Multi-lane encode/prefill and
     * alignment recruit all q->nth cores across independent chunk lanes. */
    const int all = pk_os_cores(), fast = pk_os_cores_but_slowest();
    q->pinned = threads > 0;
    q->nth = threads > 0 ? threads : all;
    if (q->nth > 256)
        q->nth = 256;
    q->fast_nth = threads > 0 ? q->nth : (fast <= 1 || fast >= q->nth ? q->nth : fast);
    const uint32_t C = w->sub_channels, M = m->n_mels;
    const uint32_t F1 = (M + 1) / 2, F2 = (F1 + 1) / 2, F3 = (F2 + 1) / 2;
    const uint32_t P = w->chunk_mels, T1 = (P + 1) / 2, T2 = (T1 + 1) / 2, T3 = (T2 + 1) / 2;
    const uint32_t W = (w->window + 15) & ~15u, dk = w->enc_d / w->enc_heads;
    q->s1 = qw_alloc((size_t)T1 * F1 * C * sizeof(float));
    q->s2 = qw_alloc((size_t)T2 * F2 * C * sizeof(float));
    q->s3 = qw_alloc((size_t)T3 * F3 * C * sizeof(float));
    q->tws = calloc((size_t)q->nth, sizeof *q->tws);
    int bad = !q->s1 || !q->s2 || !q->s3 || !q->tws;
    for (int i = 0; i < q->nth && !bad; i++) {
        qw_thread *t = &q->tws[i];
        t->patch = qw_alloc((size_t)8 * 9 * C * sizeof(float));
        t->spec = qw_alloc((size_t)32 * w->dft_rows * sizeof(float));
        t->kp = qw_alloc((size_t)W * dk * sizeof(float));
        t->vp = qw_alloc((size_t)W * dk * sizeof(float));
        t->sc = qw_alloc((size_t)W * W * sizeof(float));
        bad = !t->patch || !t->spec || !t->kp || !t->vp || !t->sc;
    }
    if (bad || !(q->pool = pk_pool_new(q->nth)) || qw_tokens_init(q)) {
        pk_qwen_free(q);
        return NULL;
    }
    if (q->fast_nth < q->nth)
        pk_pool_set_active(q->pool, q->fast_nth);
    return q;
}

void pk_qwen_free(pk_qwen *q) {
    if (!q)
        return;
    if (q->pipe_pool)
        pk_pool_free(q->pipe_pool);
    if (q->lane_drive)
        pk_pool_free(q->lane_drive);
    for (int j = 1; j < QW_LANES_MAX; j++)
        pk_qwen_free(q->lanes[j]);
    if (q->pool)
        pk_pool_free(q->pool);
    if (q->tws)
        for (int i = 0; i < q->nth; i++) {
            qw_thread *t = &q->tws[i];
            qw_free(t->patch);
            qw_free(t->spec);
            qw_free(t->kp);
            qw_free(t->vp);
            qw_free(t->sc);
            qw_free(t->dsc);
        }
    free(q->tws);
    qw_free(q->s1);
    qw_free(q->s2);
    qw_free(q->s3);
    qw_free(q->s3q);
    qw_free(q->s3d);
    qw_free(q->y);
    qw_free(q->mel);
    qw_free(q->ex);
    qw_free(q->aq);
    qw_free(q->ad);
    qw_free(q->packed.x);
    qw_free(q->packed.d);
    qw_free(q->packed.st);
    qw_free(q->h);
    qw_free(q->kc);
    qw_free(q->vc);
    qw_free(q->logits);
    qw_free(q->prompt);
    qw_free(q->ids);
    free(q->mk);
    free(q->mv);
    qw_free(q->words);
    qw_free(q->span);
    qw_free(q->wordtext);
    qw_free(q->said);
    qw_free(q->text);
    qw_free(q->lang);
    if (q->vad)
        pk_vad_free(q->vad);
    qw_free(q->probs);
    qw_free(q->sp);
    qw_free(q->fit);
    qw_free(q->tid);
    qw_free(q->ft);
    if (q->slots) {
        for (int i = 0; i < q->n_slots; i++)
            qw_slot_free(&q->slots[i]);
        free(q->slots);
    }
    pk_gpu_qwen_free(q->gpu);
    free(q);
}

int pk_qwen_ensure_gpu(pk_qwen *q) {
    if (!q || q->gpu_mode == PK_GPU_MODE_OFF)
        return 0;
    if (!q->gpu_tried) {
        q->gpu_tried = 1;
        q->gpu = pk_gpu_qwen_open(q->m, q->gpu_mode, &q->gpu_info);
    }
    return q->gpu != NULL;
}

void pk_qwen_drop_gpu(pk_qwen *q, const char *reason) {
    if (!q)
        return;
    if (q->gpu) {
        pk_gpu_qwen_info(q->gpu, &q->gpu_info);
        pk_gpu_qwen_free(q->gpu);
        q->gpu = NULL;
    }
    q->gpu_tried = 1;
    q->gpu_info.status = PK_GPU_REJECTED;
    snprintf(q->gpu_info.reason, sizeof q->gpu_info.reason, "%s",
             reason ? reason : "GPU decode failed");
}

int pk_qwen_set_gpu(pk_qwen *q, int mode) {
    if (!q || mode < 0 || mode > 2)
        return -1;
    if (q->gpu_mode != mode) {
        pk_gpu_qwen_free(q->gpu);
        q->gpu = NULL;
        q->gpu_tried = 0;
        memset(&q->gpu_info, 0, sizeof q->gpu_info);
        q->gpu_mode = mode;
    }
    return 0;
}

int pk_qwen_gpu(const pk_qwen *q, pk_gpu_info *out) {
    if (!q) {
        if (out)
            pk_gpu_probe(out);
        return 0;
    }
    if (q->gpu_mode == PK_GPU_MODE_OFF) {
        if (out) {
            memset(out, 0, sizeof *out);
            out->status = PK_GPU_OFF;
            snprintf(out->reason, sizeof out->reason, "off: the caller's mode");
        }
        return 0;
    }
    if (q->gpu)
        return pk_gpu_qwen_info(q->gpu, out);
    if (q->gpu_tried) {
        if (out)
            *out = q->gpu_info;
        return 0;
    }
    if (out)
        pk_gpu_probe(out);
    return 0;
}

int pk_qwen_gpu_open(pk_qwen *q, pk_gpu_info *out) {
    if (q)
        pk_qwen_ensure_gpu(q);
    return pk_qwen_gpu(q, out);
}

int pk_qwen_is_aligner(const pk_model *m) { return m && m->qwen && m->qwen->aligner; }
int pk_model_is_qwen(const pk_model *m) { return m && m->qwen; }

void pk_qwen_times(const pk_qwen *q, double *mel, double *encoder, double *prefill, double *generate,
                   size_t *tokens) {
    *mel = q->times.mel;
    *encoder = q->times.encoder;
    *prefill = q->times.prefill;
    *generate = q->times.generate;
    *tokens = q->times.tokens;
}

/* -------------------------------------------------------------- the prompt --- */

/* Grow the prompt keeping what it holds */
static int prompt_room(pk_qwen *q, size_t P, size_t more) {
    if ((P + more) * sizeof *q->prompt <= q->prompt_cap)
        return 0;
    uint32_t *keep = malloc((P + 1) * sizeof *keep);     /* qw_grow keeps nothing */
    if (!keep)
        return -1;
    if (P)
        memcpy(keep, q->prompt, P * sizeof *keep);
    if (qw_grow((void **)&q->prompt, &q->prompt_cap, (P + more) * sizeof *q->prompt)) {
        free(keep);
        return -1;
    }
    if (P)
        memcpy(q->prompt, keep, P * sizeof *keep);
    free(keep);
    return 0;
}

static int add_tok(pk_qwen *q, size_t *P, uint32_t id) {
    if (prompt_room(q, *P, 1))
        return -1;
    q->prompt[(*P)++] = id;
    return 0;
}

/* Text after what's there already */
static int add_str(pk_qwen *q, size_t *P, const char *text) {
    const size_t n = strlen(text);
    const size_t c = qw_encode_text(q, text, n, NULL, 0);
    if (prompt_room(q, *P, c))
        return -1;
    qw_encode_text(q, text, n, q->prompt + *P, c);
    *P += c;
    return 0;
}

/* The chat template: <|im_start|>system\n{context}<|im_end|>\n<|im_start|>user\n
 * <|audio_start|><|audio_pad|>*A<|audio_end|><|im_end|>\n<|im_start|>assistant\n,
 * with language <NAME><asr_text> after it to force the language. */
static long asr_prompt(pk_qwen *q, const pk_qwen_opts *o) {
    const pk_qwenw *w = q->w;
    size_t P = 0;
    const char *ctx = o && o->context ? o->context : "";
    char *sys = malloc(strlen(ctx) + 8);
    if (!sys)
        return -1;
    strcpy(sys, "system\n");
    strcat(sys, ctx);
    int bad = add_tok(q, &P, w->im_start) || add_str(q, &P, sys) || add_tok(q, &P, w->im_end)
           || add_str(q, &P, "\n") || add_tok(q, &P, w->im_start) || add_str(q, &P, "user\n")
           || add_tok(q, &P, w->audio_start);
    free(sys);
    if (bad || prompt_room(q, P, q->A))
        return -1;
    for (uint32_t i = 0; i < q->A; i++)
        q->prompt[P++] = w->audio_pad;
    bad = add_tok(q, &P, w->audio_end) || add_tok(q, &P, w->im_end) || add_str(q, &P, "\n")
       || add_tok(q, &P, w->im_start) || add_str(q, &P, "assistant\n");
    if (!bad && o && o->language) {
        char run[80];
        snprintf(run, sizeof run, "language %s", o->language);
        bad = add_str(q, &P, run) || add_tok(q, &P, w->asr_text);
    }
    return bad ? -1 : (long)P;
}

/* ----------------------------------------------------------------- a chunk --- */

/* The decoder's room for a chunk of n samples: its prompt, with the audio
 * tokens qw_mel and qw_encode will make of it, and all it may generate */
static int reserve(pk_qwen *q, size_t n, const pk_qwen_opts *o) {
    const size_t heard = n < q->w->n_samples_min ? q->w->n_samples_min : n;
    q->A = qw_audio_tokens((uint32_t)(heard / q->m->hop));
    const long P = asr_prompt(q, o);
    return P < 0 ? -1 : qw_room(q, (uint32_t)P, (size_t)P + max_tokens(q, n, o));
}

static int listen(pk_qwen *q, const float *x, size_t n) {
    double t0 = pk_os_now();
    if (qw_mel(q, x, n))
        return -1;
    double t1 = pk_os_now();
    if (qw_encode(q))
        return -1;
    q->times.mel += t1 - t0;
    q->times.encoder += pk_os_now() - t1;
    return 0;
}

long qw_score(pk_qwen *q, const float *x, size_t n, const uint32_t *ids, size_t nids, double *sum,
              size_t *flips) {
    long P;
    if (!nids || listen(q, x, n) || (P = asr_prompt(q, NULL)) < 0 || prompt_room(q, (size_t)P, nids))
        return -1;
    memcpy(q->prompt + P, ids, (nids - 1) * sizeof *ids);
    return qw_score_pass(q, q->prompt, (size_t)P, ids, nids, sum, flips);
}

/* Single-chunk GPU prefill + autoregressive decode (optionally encoding
 * q->mel on GPU zero-copy when from_mel != 0). Returns token count in q->ids,
 * -1 on OOM, or -2 when GPU is unavailable or lost (caller falls back to CPU). */
static long qw_gpu_generate(pk_qwen *q, const uint32_t *prompt, size_t P, size_t max_new, int from_mel) {
    const pk_qwenw *w = q->w;
    if (!P || P + max_new > UINT32_MAX || !pk_qwen_ensure_gpu(q))
        return -2;
    if (pk_gpu_qwen_decode_setup(q->gpu, 1u, (uint32_t)(P + max_new)) != 0) {
        pk_qwen_drop_gpu(q, "CUDA Qwen KV cache setup failed");
        return -2;
    }
    if (qw_grow((void **)&q->ids, &q->ids_cap, (max_new + 1) * sizeof *q->ids))
        return -1;
    double t0 = pk_os_now();
    uint32_t id = 0;
    if (from_mel) {
        double enc_dt = 0.0;
        if (pk_gpu_qwen_encode_prefill(q->gpu, 0u, q->mel, q->T, q->C, prompt, (uint32_t)P, &id, &enc_dt) != 0) {
            pk_qwen_drop_gpu(q, "CUDA Qwen encode/prefill failed");
            return -2;
        }
        const double tot = pk_os_now() - t0;
        q->times.encoder += enc_dt;
        q->times.prefill += tot > enc_dt ? tot - enc_dt : 0.0;
    } else {
        if (pk_gpu_qwen_prefill(q->gpu, 0u, prompt, (uint32_t)P, q->audio, q->A, &id) != 0) {
            pk_qwen_drop_gpu(q, "CUDA Qwen prefill failed");
            return -2;
        }
        q->times.prefill += pk_os_now() - t0;
    }
    t0 = pk_os_now();
    size_t n = 0;
    uint32_t slot = 0u, pos = (uint32_t)P;
    while (n < max_new) {
        q->ids[n++] = id;
        if (id == w->eos0 || id == w->eos1 || n == max_new)
            break;
        uint32_t next_id = 0;
        if (pk_gpu_qwen_decode_step(q->gpu, 1u, &slot, &id, &pos, &next_id) != 0) {
            pk_qwen_drop_gpu(q, "CUDA Qwen decode failed");
            return -2;
        }
        pos++;
        id = next_id;
    }
    q->times.generate += pk_os_now() - t0;
    q->times.tokens += n;
    return (long)n;
}

/* Single-chunk GPU ForcedAligner pass from pre-encoded audio or zero-copy from
 * mel. Returns timestamp count in *pred (= q->ids), -1 on OOM, or -2 to fall
 * back to CPU. */
static long qw_gpu_align_pass(pk_qwen *q, const uint32_t *prompt, size_t P,
                              const float *audio, uint32_t A, uint32_t **pred) {
    const pk_qwenw *w = q->w;
    if (!P || P > UINT32_MAX || !pk_qwen_ensure_gpu(q))
        return -2;
    uint32_t n = 0;
    for (size_t i = 0; i < P; i++)
        if (prompt[i] == w->timestamp)
            n++;
    if (qw_grow((void **)&q->ids, &q->ids_cap, ((size_t)n + 1) * sizeof *q->ids))
        return -1;
    if (n > 0) {
        uint32_t *ts_pos = malloc((size_t)n * sizeof *ts_pos);
        if (!ts_pos)
            return -1;
        uint32_t k = 0;
        for (size_t i = 0; i < P; i++)
            if (prompt[i] == w->timestamp)
                ts_pos[k++] = (uint32_t)i;
        const double t0 = pk_os_now();
        const int rc = pk_gpu_qwen_align_pass(q->gpu, prompt, (uint32_t)P, audio, A, ts_pos, n, q->ids);
        free(ts_pos);
        if (rc != 0) {
            pk_qwen_drop_gpu(q, "CUDA Qwen align failed");
            return -2;
        }
        q->times.prefill += pk_os_now() - t0;
    }
    *pred = q->ids;
    return (long)n;
}

static long qw_gpu_align_mel(pk_qwen *q, const uint32_t *prompt, size_t P,
                             const float *mel, uint32_t T, uint32_t C, uint32_t **pred) {
    const pk_qwenw *w = q->w;
    if (!P || P > UINT32_MAX || !pk_qwen_ensure_gpu(q) || !pk_gpu_qwen_has_encoder(q->gpu))
        return -2;
    uint32_t n = 0;
    for (size_t i = 0; i < P; i++)
        if (prompt[i] == w->timestamp)
            n++;
    if (qw_grow((void **)&q->ids, &q->ids_cap, ((size_t)n + 1) * sizeof *q->ids))
        return -1;
    if (n > 0) {
        uint32_t *ts_pos = malloc((size_t)n * sizeof *ts_pos);
        if (!ts_pos)
            return -1;
        uint32_t k = 0;
        for (size_t i = 0; i < P; i++)
            if (prompt[i] == w->timestamp)
                ts_pos[k++] = (uint32_t)i;
        const double t0 = pk_os_now();
        double enc_dt = 0.0;
        const int rc = pk_gpu_qwen_encode_align(q->gpu, mel, T, C, prompt, (uint32_t)P,
                                                ts_pos, n, q->ids, &enc_dt);
        free(ts_pos);
        if (rc != 0) {
            pk_qwen_drop_gpu(q, "CUDA Qwen encode/align failed");
            return -2;
        }
        const double tot = pk_os_now() - t0;
        q->times.encoder += enc_dt;
        q->times.prefill += tot > enc_dt ? tot - enc_dt : 0.0;
    }
    *pred = q->ids;
    return (long)n;
}

static int qw_cpu_encode_from_mel(pk_qwen *q, float *mel, uint32_t T, uint32_t C) {
    float *save_mel = q->mel;
    const uint32_t save_T = q->T, save_C = q->C;
    q->mel = mel;
    q->T = T;
    q->C = C;
    const double t0 = pk_os_now();
    const int rc = qw_encode(q);
    q->times.encoder += pk_os_now() - t0;
    q->mel = save_mel;
    q->T = save_T;
    q->C = save_C;
    return rc;
}

static int qw_same_mel(const pk_model *a, const pk_model *b) {
    if (!a || !b || !a->qwen || !b->qwen)
        return 0;
    if (a->sample_rate != b->sample_rate || a->n_fft != b->n_fft
        || a->hop != b->hop || a->n_mels != b->n_mels)
        return 0;
    const pk_qwenw *wa = a->qwen, *wb = b->qwen;
    if (wa->n_samples_min != wb->n_samples_min || wa->chunk_mels != wb->chunk_mels
        || wa->bins != wb->bins || wa->dft_rows != wb->dft_rows)
        return 0;
    if (memcmp(a->mel_fb, b->mel_fb, (size_t)a->n_mels * wa->bins * sizeof(float)) != 0)
        return 0;
    if (memcmp(wa->dft, wb->dft, (size_t)wa->dft_rows * a->n_fft * sizeof(float)) != 0)
        return 0;
    return 1;
}

long pk_qwen_run(pk_qwen *q, const float *x, size_t n, const pk_qwen_opts *o, const uint32_t **ids) {
    if (q->w->aligner)
        return -1;
    pk_os_throttle was = pk_os_unthrottle();
    long r = -1, P;
    const int gpu_enc = pk_qwen_ensure_gpu(q) && pk_gpu_qwen_has_encoder(q->gpu);
    if (gpu_enc) {
        const double mt0 = pk_os_now();
        if (!qw_mel(q, x, n)) {
            q->times.mel += pk_os_now() - mt0;
            q->A = qw_audio_tokens(q->T);
            if ((P = asr_prompt(q, o)) >= 0) {
                const size_t mn = max_tokens(q, n, o);
                r = qw_gpu_generate(q, q->prompt, (size_t)P, mn, 1);
                if (r == -2) {
                    const double et0 = pk_os_now();
                    if (!qw_encode(q)) {
                        q->times.encoder += pk_os_now() - et0;
                        r = qw_generate(q, q->prompt, (size_t)P, mn);
                    }
                }
                if (r >= 0 && ids)
                    *ids = q->ids;
            }
        }
    } else if (!listen(q, x, n) && (P = asr_prompt(q, o)) >= 0) {
        const size_t mn = max_tokens(q, n, o);
        r = qw_gpu_generate(q, q->prompt, (size_t)P, mn, 0);
        if (r == -2)
            r = qw_generate(q, q->prompt, (size_t)P, mn);
        if (r >= 0 && ids)
            *ids = q->ids;
    }
    pk_os_rethrottle(was);
    return r;
}

/* The ids' text and language, cleaned as Qwen's parse_asr_output cleans them,
 * in q's buffers */
static int chunk_text(pk_qwen *q, const uint32_t *ids, size_t n, int forced) {
    const pk_model *m = q->m;
    const size_t want = pk_qwen_decode(m, ids, n, NULL, 0) + 1;
    if (qw_grow((void **)&q->text, &q->text_cap, 2 * want)
        || qw_grow((void **)&q->lang, &q->lang_cap, 64))
        return -1;
    pk_qwen_decode(m, ids, n, q->text + want, want);
    return pk_qwen_parse(q->text + want, forced, q->lang, q->lang_cap, q->text, want);
}

/* --------------------------------------------------------------- the words --- */

long pk_qwen_align(pk_qwen *q, const float *x, size_t n, const char *text, const pk_qwen_word **words) {
    const pk_qwenw *w = q->w;
    if (!w->aligner)
        return -1;
    pk_os_throttle was = pk_os_unthrottle();
    long r = -1;
    size_t bytes;
    const size_t nw = qw_split_words(text, NULL, 0, &bytes, NULL), len = strlen(text);
    if (qw_grow((void **)&q->wordtext, &q->wordtext_cap, bytes + 1)
        || qw_grow((void **)&q->said, &q->said_cap, len + nw + 1)
        || qw_grow((void **)&q->span, &q->span_cap, (2 * nw + 2) * sizeof *q->span)
        || qw_grow((void **)&q->words, &q->words_cap, (nw + 1) * sizeof *q->words))
        goto done;
    qw_split_words(text, q->wordtext, bytes + 1, &bytes, q->span);
    const int gpu_enc = pk_qwen_ensure_gpu(q) && pk_gpu_qwen_has_encoder(q->gpu);
    if (gpu_enc) {
        const double mt0 = pk_os_now();
        if (qw_mel(q, x, n))
            goto done;
        q->times.mel += pk_os_now() - mt0;
        q->A = qw_audio_tokens(q->T);
    } else if (listen(q, x, n)) {
        goto done;
    }
    /* <|audio_start|><|audio_pad|>*A<|audio_end|> then each word and two <timestamp>s */
    size_t P = 0;
    if (add_tok(q, &P, w->audio_start) || prompt_room(q, P, q->A))
        goto done;
    for (uint32_t i = 0; i < q->A; i++)
        q->prompt[P++] = w->audio_pad;
    if (add_tok(q, &P, w->audio_end))
        goto done;
    /* the aligner hears the bare words; each is handed out with its marks */
    size_t *from = malloc((nw + 1) * sizeof *from), *to = malloc((nw + 1) * sizeof *to);
    if (!from || !to) {
        free(from);
        free(to);
        goto done;
    }
    qw_word_spans(text, nw, q->span, from, to);
    const char *wd = q->wordtext;
    char *said = q->said;
    int bad = 0;
    for (size_t i = 0; i < nw && !bad; i++) {
        q->words[i].from = from[i];
        q->words[i].to = to[i];
        q->words[i].text = said;
        memcpy(said, text + from[i], to[i] - from[i]);
        said += to[i] - from[i];
        *said++ = 0;
        bad = add_str(q, &P, wd) || add_tok(q, &P, w->timestamp) || add_tok(q, &P, w->timestamp);
        wd += strlen(wd) + 1;
    }
    free(from);
    free(to);
    if (bad)
        goto done;
    uint32_t *pred;
    long got;
    if (gpu_enc) {
        got = qw_gpu_align_mel(q, q->prompt, P, q->mel, q->T, q->C, &pred);
        if (got == -2) {
            const double et0 = pk_os_now();
            if (qw_encode(q))
                goto done;
            q->times.encoder += pk_os_now() - et0;
            got = qw_align_pass(q, q->prompt, P, &pred);
        }
    } else {
        got = qw_gpu_align_pass(q, q->prompt, P, q->audio, q->A, &pred);
        if (got == -2)
            got = qw_align_pass(q, q->prompt, P, &pred);
    }
    if (got < 0 || (size_t)got != 2 * nw)
        goto done;
    double *t = malloc((2 * nw + 1) * sizeof *t);
    if (!t)
        goto done;
    for (size_t i = 0; i < 2 * nw; i++)
        t[i] = (double)pred[i] * w->timestamp_ms;
    if (!qw_fix_times(t, 2 * nw)) {
        for (size_t i = 0; i < nw; i++) {
            q->words[i].start = t[2 * i] / 1000.0;
            q->words[i].end = t[2 * i + 1] / 1000.0;
        }
        *words = q->words;
        r = (long)nw;
    }
    free(t);
done:
    pk_os_rethrottle(was);
    return r;
}

void pk_qwen_defaults(pk_qwen_opts *o) {
    memset(o, 0, sizeof *o);
}

/* ------------------------------------------------------- fitting the times --- */

/* How far outside Silero's speech a word may start and end and be left
 * there: its edges and the aligner's 80 ms steps disagree by up to 0.14 s on
 * a 301 s Mandarin recording, where the words put in a silence were 2 to 3 s
 * into it (docs/QWEN.md, "Word times") */
#define FIT_SLACK 0.2
/* The length given a word that has none and no word right after it to share */
#define FIT_SHORTEST 0.08

/* The speech stretch t is in, else the nearest within FIT_SLACK, else -1;
 * *before the last stretch that ends by t (-1 for none) */
static long stretch_at(const qw_span *sp, size_t ns, double t, long *before) {
    long best = -1;
    double near = FIT_SLACK;
    *before = -1;
    for (size_t j = 0; j < ns; j++) {
        if (t >= sp[j].start && t < sp[j].end)
            return (long)j;
        if (sp[j].end <= t)
            *before = (long)j;
        const double d = t < sp[j].start ? sp[j].start - t : t - sp[j].end;
        if (d <= near)
            near = d, best = (long)j;
    }
    return best;
}

/* A word's characters, its marks among them, and at least one */
static double chars(const char *s) {
    size_t n = 0;
    for (; *s; s++)
        n += ((unsigned char)*s & 0xC0) != 0x80;
    return n ? (double)n : 1;
}

/* Each rule is the least that fixes what was seen on the 301 s recording;
 * docs/QWEN.md, "Word times", has the counts, and tests/qwencheck -m the
 * cases. */
void qw_fit_words(pk_qwen_word *w, size_t n, const qw_span *sp, size_t ns, double len) {
    for (size_t i = 0; i < n && ns; i++) {
        const double prev_end = i ? w[i - 1].end : 0;
        long before, at = stretch_at(sp, ns, w[i].start, &before);
        if (at < 0) {
            /* put in a silence: the last words of what came before (问世's
             * 世, 质疑's 疑), back to where that speech ends, unless the word
             * before fills it and the next stretch has room at its start */
            const long after = before + 1 < (long)ns ? before + 1 : -1;
            const int fills = before >= 0 && prev_end >= sp[before].end - FIT_SLACK;
            const int room = after >= 0 && (i + 1 == n || w[i + 1].start > sp[after].start + FIT_SLACK);
            if (before >= 0 && !(fills && room)) {
                const double e = sp[before].end;
                w[i].start = prev_end > sp[before].start && prev_end < e ? prev_end : e - FIT_SHORTEST;
                w[i].end = e;
            } else if (after >= 0) {
                w[i].start = w[i].end = sp[after].start;
            }
            at = stretch_at(sp, ns, w[i].start, &before);
        }
        /* run on into a silence: ended where its speech ends (言, 3.52 s, its
         * last 3.2 s none). An end in the next stretch, or near one, is left:
         * a gap of 0.1 s in Silero's speech is a breath, not the end */
        long dummy;
        if (at >= 0 && w[i].end > sp[at].end + FIT_SLACK && stretch_at(sp, ns, w[i].end, &dummy) < 0)
            w[i].end = sp[at].end > w[i].start ? sp[at].end : w[i].start;
        if (w[i].start < prev_end)
            w[i].start = prev_end;
        if (w[i].end < w[i].start)
            w[i].end = w[i].start;
    }
    /* no length: a run of such words shares the word after it, when it
     * starts where they do ("the" "splendid" on one time, 1188-133604 of
     * LibriSpeech), each by its characters, else takes FIT_SHORTEST each up
     * to it */
    for (size_t i = 0; i < n;) {
        if (w[i].end > w[i].start) {
            i++;
            continue;
        }
        size_t j = i;
        while (j < n && w[j].end <= w[j].start && w[j].start == w[i].start)
            j++;
        const double t = w[i].start;
        double to, end;
        size_t k = j;
        if (j < n && w[j].start <= t)
            to = w[j].end, k = j + 1;           /* share the next word */
        else {
            const double lim = j < n ? w[j].start : len;
            end = t + FIT_SHORTEST * (double)(j - i);
            to = end < lim ? end : lim;
        }
        if (to <= t) {          /* at the chunk's end: share the word before, if any */
            const size_t a = i ? i - 1 : i;
            const double from = i ? w[i - 1].start : t - FIT_SHORTEST * (double)(j - i);
            const double lo = from > 0 ? from : 0;
            for (size_t m = a; m < j; m++) {
                w[m].start = lo + (t - lo) * (double)(m - a) / (double)(j - a);
                w[m].end = lo + (t - lo) * (double)(m - a + 1) / (double)(j - a);
            }
            k = j;
        } else {
            double all = 0, at = 0;
            for (size_t m = i; m < k; m++)
                all += chars(w[m].text);
            for (size_t m = i; m < k; m++) {
                w[m].start = t + (to - t) * at / all;
                at += chars(w[m].text);
                w[m].end = m + 1 == k ? to : t + (to - t) * at / all;
            }
        }
        i = k > i ? k : i + 1;
    }
}

/* ------------------------------------------------------------ for pk_asr --- */

/* Qwen's name for each language its checkpoints list (support_languages),
 * by the code a caller tells one with; tools/piquito_tools/qwen.py has the
 * same table, and writes a file's `languages` as codes */
static const struct { const char *code, *name; } QW_LANG[] = {
    { "zh", "Chinese" }, { "en", "English" }, { "yue", "Cantonese" }, { "ar", "Arabic" },
    { "de", "German" }, { "fr", "French" }, { "es", "Spanish" }, { "pt", "Portuguese" },
    { "id", "Indonesian" }, { "it", "Italian" }, { "ko", "Korean" }, { "ru", "Russian" },
    { "th", "Thai" }, { "vi", "Vietnamese" }, { "ja", "Japanese" }, { "tr", "Turkish" },
    { "hi", "Hindi" }, { "ms", "Malay" }, { "nl", "Dutch" }, { "sv", "Swedish" },
    { "da", "Danish" }, { "fi", "Finnish" }, { "pl", "Polish" }, { "cs", "Czech" },
    { "fil", "Filipino" }, { "fa", "Persian" }, { "el", "Greek" }, { "hu", "Hungarian" },
    { "mk", "Macedonian" }, { "ro", "Romanian" },
};

const char *qw_language(const char *code) {
    for (size_t i = 0; code && i < sizeof QW_LANG / sizeof *QW_LANG; i++)
        if (!strcmp(code, QW_LANG[i].code))
            return QW_LANG[i].name;
    return NULL;
}

const char *qw_language_code(const char *name) {
    for (size_t i = 0; name && i < sizeof QW_LANG / sizeof *QW_LANG; i++)
        if (!strcmp(name, QW_LANG[i].name))
            return QW_LANG[i].code;
    return NULL;
}

static void host_opts(pk_qwen_opts *o, const char *language, const char *context) {
    pk_qwen_defaults(o);
    o->language = qw_language(language);
    o->context = context;
}

int qw_reserve(pk_qwen *q, size_t longest, const char *language, const char *context) {
    pk_qwen_opts o;
    host_opts(&o, language, context);
    return reserve(q, longest, &o);
}

/* The 10 ms steps a time in seconds is */
static int32_t steps_of(double s) {
    return (int32_t)(s * 100 + 0.5);
}

/* Where a piece's text begins: its first byte that is not white space, or
 * its length if it has none */
static size_t piece_ink(const char *s, size_t n) {
    size_t i = 0;
    while (i < n && strchr(" \t\n\r", s[i]))
        i++;
    return i;
}

/* Which of nw words, by where each begins in the text (from, ascending),
 * the byte at holds: the last that begins at or before it, the first for a
 * byte before them all */
static size_t word_at(const size_t *from, size_t nw, size_t stride, size_t at, size_t k) {
#define FROM(i) (*(const size_t *)(const void *)((const char *)from + (i) * stride))
    while (k + 1 < nw && FROM(k + 1) <= at)
        k++;
#undef FROM
    return k;
}

/* Run Silero VAD on one chunk x[0..n), storing its speech stretches in seconds
 * into *fit / *fit_cap. Returns stretch count (>= 0), or -1 out of memory. */
static long qw_chunk_vad(pk_qwen *q, const float *x, size_t n, qw_span **fit, size_t *fit_cap) {
    const pk_model *m = q->m;
    const int rate = (int)m->sample_rate;
    const size_t frames = (n + PK_VAD_SAMPLES - 1) / PK_VAD_SAMPLES;
    const pk_audio a = pk_audio_floats(x, n);
    if (!q->vad && !(q->vad = pk_vad_new(m)))
        return -1;
    if (qw_grow((void **)&q->probs, &q->probs_cap, (frames + 1) * sizeof *q->probs)
        || qw_grow((void **)&q->sp, &q->sp_cap, (2 * frames + 1) * sizeof *q->sp)
        || qw_grow((void **)fit, fit_cap, (2 * frames + 1) * sizeof **fit))
        return -1;
    pk_vad_reset(q->vad);
    if (pk_vad_audio(q->vad, q->pool, &a, q->probs) < 0)
        return -1;
    pk_seg_params p;
    pk_seg_defaults(&p);
    const size_t ns = pk_segments(q->probs, frames, rate, (int64_t)n, &p, q->sp, 2 * frames + 1);
    for (size_t j = 0; j < ns; j++)
        (*fit)[j] = (qw_span){ (double)q->sp[j].start / rate, (double)q->sp[j].end / rate };
    return (long)ns;
}

/* Encode q->text[0..len) into q->ft[0..nt) with 10 ms times from aligned words
 * w[0..nw) (or the whole chunk when nw == 0). */
static long qw_chunk_tokens(pk_qwen *q, size_t n_samples, size_t len, const pk_qwen_word *w, long nw,
                            const pk_ftok **toks) {
    const pk_model *m = q->m;
    const int rate = (int)m->sample_rate;
    const size_t nt = qw_encode_text(q, q->text, len, NULL, 0);
    if (qw_grow((void **)&q->tid, &q->tid_cap, (nt + 1) * sizeof *q->tid)
        || qw_grow((void **)&q->ft, &q->ft_cap, (nt + 1) * sizeof *q->ft))
        return -1;
    *toks = q->ft;
    qw_encode_text(q, q->text, len, q->tid, nt);
    size_t at = 0, k = 0;
    const int32_t whole = steps_of((double)n_samples / rate);
    for (size_t i = 0; i < nt; i++) {
        const uint32_t id = q->tid[i];
        const size_t pn = id < m->n_pieces && m->piece_type[id] != PK_PIECE_CONTROL
                        ? m->piece_off[id + 1] - m->piece_off[id] : 0;
        q->ft[i] = (pk_ftok){ (int32_t)id, 0, whole };
        if (nw) {
            /* a token of white space alone is the word's before it */
            const size_t ink = piece_ink(m->piece_text + (pn ? m->piece_off[id] : 0), pn);
            if (ink < pn)
                k = word_at(&w[0].from, (size_t)nw, sizeof *w, at + ink, k);
            /* and one that runs into later words ends with the last of them */
            const size_t last = pn ? word_at(&w[0].from, (size_t)nw, sizeof *w, at + pn - 1, k) : k;
            const int32_t a = steps_of(w[k].start), b = steps_of(w[ink < pn ? last : k].end);
            q->ft[i].frame = a;
            q->ft[i].dur = b > a ? b - a : 0;
        }
        at += pn;
    }
    if (at != len && nw)                    /* not the text's bytes: no word is told from them */
        for (size_t i = 0; i < nt; i++)
            q->ft[i].frame = 0, q->ft[i].dur = whole;
    return (long)nt;
}

long qw_chunk(pk_qwen *q, pk_qwen *aligner, const float *x, size_t n, const char *language,
              const char *context, const pk_ftok **toks) {
    const int rate = (int)q->m->sample_rate;
    pk_qwen_opts o;
    host_opts(&o, language, context);
    *toks = q->ft;
    /* The chunk's speech, by the file's Silero from silence: the stretches
     * the words are fitted to, and none is nothing said. A transducer
     * writes nothing into a silence; this decoder writes "嗯。": 3 of 13
     * chunks of a 301 s Mandarin recording, CER 10.89% with them and 10.55%
     * without; none of 120 FLEURS clips' transcripts changes (the chunks
     * Silero's over the whole recording then, docs/QWEN.md). */
    size_t ns = 0;
    if (q->w->has_vad) {
        const long got_ns = qw_chunk_vad(q, x, n, &q->fit, &q->fit_cap);
        if (got_ns <= 0)
            return got_ns;
        ns = (size_t)got_ns;
    }
    const uint32_t *ids;
    const long got = pk_qwen_run(q, x, n, &o, &ids);
    if (got < 0 || chunk_text(q, ids, (size_t)got, o.language != NULL))
        return -1;
    const size_t len = strlen(q->text);
    if (!len)
        return 0;
    const pk_qwen_word *w = NULL;
    long nw = 0;
    if (aligner) {
        if ((nw = pk_qwen_align(aligner, x, n, q->text, &w)) < 0)
            return -1;
        if (ns)
            qw_fit_words(aligner->words, (size_t)nw, q->fit, ns, (double)n / rate);
    }
    return qw_chunk_tokens(q, n, len, w, nw, toks);
}

static qw_slot *qw_ensure_slots(pk_qwen *q, int B) {
    if (B > q->n_slots) {
        qw_slot *s = realloc(q->slots, (size_t)B * sizeof *s);
        if (!s)
            return NULL;
        memset(s + q->n_slots, 0, (size_t)(B - q->n_slots) * sizeof *s);
        q->slots = s;
        q->n_slots = B;
    }
    for (int k = 0; k < B; k++) {
        q->slots[k].active = 0;
        q->slots[k].has_speech = 0;
        q->slots[k].ns = 0;
        q->slots[k].n_ids = 0;
    }
    return q->slots;
}

/* Chunks decoded together in a wave: PIQUITO_QWEN_BATCH if set, else capped
 * cleanly by physical RAM so low-memory boards (4 GB Pi 5, 1 GB Pi 3B+) do
 * not page or OOM on the 229 KB/token KV caches. */
static int qw_batch_size(const pk_qwen *q, const pk_qwen *aligner, size_t n) {
    const int env = pk_env_int("PIQUITO_QWEN_BATCH", 0);
    const int def = q->w->H <= 1024 ? 12 : 16;
    int b = env > 0 ? env : def;
    if (!env) {
        const uint64_t ram = pk_os_memory();
        if (ram > 0) {
            const pk_qwenw *w = q->w;
            const uint64_t per_tok = (uint64_t)w->dec_layers * w->KH * w->HD * 2 * sizeof(float);
            const uint64_t slot_b = per_tok * 650;
            const uint64_t base = (uint64_t)q->m->size
                                + (aligner ? (uint64_t)aligner->m->size : 0)
                                + (512ull << 20);
            const uint64_t avail = ram * 3 / 4 > base ? ram * 3 / 4 - base : 0;
            if (slot_b > 0) {
                const uint64_t fit = avail / slot_b;
                if (fit < (uint64_t)b)
                    b = fit > 1 ? (int)fit : 1;
            }
        }
    }
    if (b < 1)
        b = 1;
    if (b > QW_BATCH_MAX)
        b = QW_BATCH_MAX;
    if ((size_t)b > n)
        b = (int)n;
    return b;
}

/* Number of independent chunk lanes for CPU encode+prefill or alignment:
 * PIQUITO_QWEN_LANES if set, else scaled to core count and RAM so low-memory
 * boards stay single-lane. */
static int qw_lanes_pick(const pk_qwen *q, size_t nb, int is_aligner) {
    const int env = pk_env_int("PIQUITO_QWEN_LANES", 0);
    int L = env;
    if (L <= 0) {
        if (q->nth >= 12)
            L = QW_LANES_MAX;
        else if (q->nth >= 8)
            L = 2;
        else
            L = 1;
        const uint64_t ram = pk_os_memory();
        if (ram > 0) {
            if (ram < (4ull << 30))
                L = 1;
            else if (is_aligner && ram < (6ull << 30))
                L = 1;
            else if (is_aligner && ram < (8ull << 30) && L > 2)
                L = 2;
        }
    }
    if (L > QW_LANES_MAX)
        L = QW_LANES_MAX;
    if ((size_t)L > nb)
        L = (int)nb;
    if (L > q->nth / 2)
        L = q->nth / 2;
    return L < 1 ? 1 : L;
}

/* Split total threads across L lanes: even when pulling from a queue (nb > L)
 * or at L == 2; proportional to chunk length when each lane takes one chunk
 * so a short tail chunk (e.g. test.wav's 3.2 s) leaves threads for the long
 * chunks beside it. */
static void qw_lane_shares(int *share, int total, int L, const pk_seg *segs, size_t nb) {
    if (nb != (size_t)L || L == 2) {
        for (int j = 0; j < L; j++)
            share[j] = total / L + (j < total % L);
        return;
    }
    for (int j = 0; j < L; j++)
        share[j] = 2;
    const int cap = (total + 1) / 2;
    for (int t = 2 * L; t < total; t++) {
        int next = 0;
        double longest = -1.0;
        for (int j = 0; j < L; j++) {
            const double load = (double)(segs[j].end - segs[j].start) / share[j];
            if (share[j] < cap && load > longest) {
                longest = load;
                next = j;
            }
        }
        share[next]++;
    }
}

static int qw_lanes_ready(pk_qwen *q, int L) {
    if (!q->lane_drive && !(q->lane_drive = pk_pool_new(QW_LANES_MAX)))
        return 1;
    const int cap = (q->nth + 1) / 2;
    for (int j = 1; j < L; j++) {
        if (!q->lanes[j]) {
            q->lanes[j] = pk_qwen_new(q->m, cap > 0 ? cap : 1);
            if (!q->lanes[j])
                return j;
            pk_qwen_set_gpu(q->lanes[j], PK_GPU_MODE_OFF);
        }
    }
    return L;
}

typedef struct {
    pk_qwen *q;
    const pk_audio *x;
    const pk_seg *segs;
    qw_slot *slots;
    const pk_qwen_opts *o;
    float *pcm_all;
    size_t longest, base, nb;
    int enc_mode; /* 0 = CPU encode+prefill, 1 = CPU encode only, 2 = mel only (GPU encoder) */
    pk_lock *io_lock;
    _Atomic size_t next;
    _Atomic int failed;
    double mel_t[QW_LANES_MAX], enc_t[QW_LANES_MAX], pre_t[QW_LANES_MAX];
} qw_lane_enc_job;

static int qw_encode_one_slot(pk_qwen *ln, const pk_audio *x, pk_lock *io_lock, pk_seg seg,
                              size_t chunk_idx, qw_slot *s, const pk_qwen_opts *o, float *pcm,
                              size_t longest, int enc_mode,
                              double *t_mel, double *t_enc, double *t_pre) {
    const size_t cn = (size_t)(seg.end - seg.start);
    s->seg = seg;
    s->chunk_idx = chunk_idx;
    s->n_samples = cn;
    s->has_speech = 1;
    s->ns = 0;
    s->active = 0;
    s->n_ids = 0;
    s->text_len = 0;
    s->nw = 0;
    s->A = 0;
    s->P = 0;
    s->mel_T = 0;
    s->mel_C = 0;
    if (cn > longest)
        return -1;
    if (io_lock)
        pk_lock_take(io_lock);
    const int rrc = pk_audio_read(x, seg.start, pcm, cn);
    if (io_lock)
        pk_lock_give(io_lock);
    if (rrc)
        return -1;
    if (ln->w->has_vad) {
        const long ns = qw_chunk_vad(ln, pcm, cn, &s->fit, &s->fit_cap);
        if (ns < 0)
            return -1;
        s->ns = (size_t)ns;
        if (!ns) {
            s->has_speech = 0;
            return 0;
        }
    }
    if (enc_mode == 2) {
        const double mt0 = pk_os_now();
        if (qw_mel(ln, pcm, cn))
            return -1;
        const double mdt = pk_os_now() - mt0;
        ln->A = qw_audio_tokens(ln->T);
        const long P = asr_prompt(ln, o);
        if (P < 0)
            return -1;
        const size_t mn = max_tokens(ln, cn, o);
        const size_t mb = (size_t)ln->C * ln->w->chunk_mels * ln->m->n_mels * sizeof(float);
        const size_t pb = (size_t)P * sizeof(uint32_t);
        if (qw_grow((void **)&s->mel, &s->mel_cap, mb ? mb : sizeof(float))
            || qw_grow((void **)&s->prompt, &s->prompt_cap, pb ? pb : sizeof(uint32_t)))
            return -1;
        if (mb)
            memcpy(s->mel, ln->mel, mb);
        if (pb)
            memcpy(s->prompt, ln->prompt, pb);
        s->mel_T = ln->T;
        s->mel_C = ln->C;
        s->A = ln->A;
        s->P = (size_t)P;
        s->max_new = mn;
        if (t_mel)
            *t_mel += mdt;
        else
            ln->times.mel += mdt;
        return 0;
    }
    const double m0 = ln->times.mel, e0 = ln->times.encoder, p0 = ln->times.prefill;
    long P;
    if (listen(ln, pcm, cn) || (P = asr_prompt(ln, o)) < 0)
        return -1;
    const size_t mn = max_tokens(ln, cn, o);
    if (enc_mode == 1) {
        const size_t ab = (size_t)ln->A * ln->w->enc_out * sizeof(float);
        const size_t pb = (size_t)P * sizeof(uint32_t);
        if (qw_grow((void **)&s->audio, &s->audio_cap, ab ? ab : sizeof(float))
            || qw_grow((void **)&s->prompt, &s->prompt_cap, pb ? pb : sizeof(uint32_t)))
            return -1;
        if (ab)
            memcpy(s->audio, ln->audio, ab);
        if (pb)
            memcpy(s->prompt, ln->prompt, pb);
        s->A = ln->A;
        s->P = (size_t)P;
        s->max_new = mn;
    } else if (qw_slot_prefill(ln, s, ln->prompt, (size_t)P, mn)) {
        return -1;
    }
    if (t_mel)
        *t_mel += ln->times.mel - m0;
    if (t_enc)
        *t_enc += ln->times.encoder - e0;
    if (t_pre)
        *t_pre += ln->times.prefill - p0;
    return 0;
}

static void qw_enc_lane_item(void *arg, int it, int th) {
    (void)th;
    qw_lane_enc_job *j = arg;
    pk_qwen *ln = it == 0 ? j->q : j->q->lanes[it];
    float *pcm = j->pcm_all + (size_t)it * j->longest;
    for (size_t k = (size_t)it; k < j->nb;
         k = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) {
        if (atomic_load_explicit(&j->failed, memory_order_relaxed))
            break;
        if (qw_encode_one_slot(ln, j->x, j->io_lock, j->segs[j->base + k], j->base + k,
                               &j->slots[k], j->o, pcm, j->longest, j->enc_mode,
                               &j->mel_t[it], &j->enc_t[it], &j->pre_t[it])) {
            atomic_store_explicit(&j->failed, 1, memory_order_relaxed);
            break;
        }
    }
}

/* Run Phase 1 (Silero VAD + mel + optional audio encoder + prompt, plus CPU
 * prefill when enc_mode == 0) for one wave of nb chunks into slots[0..nb-1]. */
static int qw_encode_wave(pk_qwen *q, const pk_audio *x, const pk_seg *segs,
                          size_t base, size_t nb, qw_slot *slots, const pk_qwen_opts *o,
                          float **pcm_all, size_t *pcm_lanes, size_t longest, int enc_mode) {
    int L = nb >= 2 ? qw_lanes_pick(q, nb, 0) : 1;
    if (L > 1)
        L = qw_lanes_ready(q, L);
    if (*pcm_lanes < (size_t)L) {
        float *np = malloc((size_t)L * longest * sizeof *np);
        if (!np) {
            if (*pcm_lanes >= 1)
                L = 1;
            else
                return -1;
        } else {
            free(*pcm_all);
            *pcm_all = np;
            *pcm_lanes = (size_t)L;
        }
    }
    if (L > 1) {
        pk_lock *io_lock = pk_lock_new();
        if (!io_lock) {
            L = 1;
        } else {
            const double m0 = q->times.mel, e0 = q->times.encoder, p0 = q->times.prefill;
            int share[QW_LANES_MAX];
            qw_lane_shares(share, q->nth, L, segs + base, nb);
            for (int j = 0; j < L; j++) {
                pk_qwen *ln = j == 0 ? q : q->lanes[j];
                pk_pool_set_active(ln->pool, share[j]);
            }
            qw_lane_enc_job ej = {
                .q = q, .x = x, .segs = segs, .slots = slots, .o = o,
                .pcm_all = *pcm_all, .longest = longest, .base = base, .nb = nb,
                .enc_mode = enc_mode, .io_lock = io_lock,
            };
            atomic_init(&ej.next, (size_t)L);
            atomic_init(&ej.failed, 0);
            const double wt0 = pk_os_now();
            pk_pool_set_active(q->lane_drive, L);
            pk_pool_run(q->lane_drive, qw_enc_lane_item, &ej, L);
            const double wall = pk_os_now() - wt0;
            pk_pool_set_active(q->pool, q->fast_nth);
            pk_lock_free(io_lock);
            if (atomic_load(&ej.failed))
                return -1;
            double sm = 0, se = 0, sp = 0;
            for (int j = 0; j < L; j++) {
                sm += ej.mel_t[j];
                se += ej.enc_t[j];
                sp += ej.pre_t[j];
            }
            if (enc_mode == 2) {
                q->times.mel = m0 + sm / (double)L;
            } else {
                const double tot = sm + se + sp;
                const double scale = tot > 0.0 ? wall / tot : 0.0;
                q->times.mel = m0 + sm * scale;
                q->times.encoder = e0 + se * scale;
                if (enc_mode == 0)
                    q->times.prefill = p0 + sp * scale;
            }
            return 0;
        }
    }
    for (size_t k = 0; k < nb; k++)
        if (qw_encode_one_slot(q, x, NULL, segs[base + k], base + k, &slots[k], o,
                               *pcm_all, longest, enc_mode, NULL, NULL, NULL))
            return -1;
    return 0;
}

/* Aligner audio-only encoder for one slot (independent of decoded transcript
 * text, so it can overlap with GPU ASR decoding on the calling thread). */
static int qw_align_audio_slot(pk_qwen *aln, const pk_audio *x, pk_lock *io_lock,
                               qw_slot *s, float *pcm, double *t_mel, double *t_enc) {
    if (io_lock)
        pk_lock_take(io_lock);
    const int rrc = pk_audio_read(x, s->seg.start, pcm, s->n_samples);
    if (io_lock)
        pk_lock_give(io_lock);
    if (rrc)
        return -1;
    const double m0 = aln->times.mel, e0 = aln->times.encoder;
    if (listen(aln, pcm, s->n_samples))
        return -1;
    if (t_mel)
        *t_mel += aln->times.mel - m0;
    if (t_enc)
        *t_enc += aln->times.encoder - e0;
    const size_t ab = (size_t)aln->A * aln->w->enc_out * sizeof(float);
    if (qw_grow((void **)&s->al_audio, &s->al_audio_cap, ab ? ab : sizeof(float)))
        return -1;
    if (ab)
        memcpy(s->al_audio, aln->audio, ab);
    s->al_A = aln->A;
    return 0;
}

/* Build the aligner prompt into aligner->prompt and word spans into s->words
 * on the calling thread once s->text and s->al_A are ready. */
static int qw_align_build_prompt(pk_qwen *aln, qw_slot *s, size_t *P_out) {
    const pk_qwenw *w = aln->w;
    size_t bytes = 0;
    const size_t nw = qw_split_words(s->text, NULL, 0, &bytes, NULL);
    if (qw_grow((void **)&aln->wordtext, &aln->wordtext_cap, bytes + 1)
        || qw_grow((void **)&aln->span, &aln->span_cap, (2 * nw + 2) * sizeof *aln->span)
        || qw_grow((void **)&s->words, &s->words_cap, (nw + 1) * sizeof *s->words))
        return -1;
    qw_split_words(s->text, aln->wordtext, bytes + 1, &bytes, aln->span);
    size_t P = 0;
    if (add_tok(aln, &P, w->audio_start) || prompt_room(aln, P, s->al_A))
        return -1;
    for (uint32_t i = 0; i < s->al_A; i++)
        aln->prompt[P++] = w->audio_pad;
    if (add_tok(aln, &P, w->audio_end))
        return -1;
    size_t *from = malloc((nw + 1) * sizeof *from), *to = malloc((nw + 1) * sizeof *to);
    if (!from || !to) {
        free(from);
        free(to);
        return -1;
    }
    qw_word_spans(s->text, nw, aln->span, from, to);
    const char *wd = aln->wordtext;
    int bad = 0;
    for (size_t i = 0; i < nw && !bad; i++) {
        s->words[i].from = from[i];
        s->words[i].to = to[i];
        s->words[i].text = NULL;
        s->words[i].start = 0.0;
        s->words[i].end = 0.0;
        bad = add_str(aln, &P, wd) || add_tok(aln, &P, w->timestamp) || add_tok(aln, &P, w->timestamp);
        wd += strlen(wd) + 1;
    }
    free(from);
    free(to);
    if (bad)
        return -1;
    s->nw = (long)nw;
    *P_out = P;
    return 0;
}

typedef struct {
    pk_qwen *aligner;
    const pk_audio *x;
    qw_slot *slots;
    const size_t *al_idx;
    size_t n_al, longest;
    int rate;
    int audio_only;
    float *pcm_all;
    pk_lock *io_lock;
    _Atomic size_t next;
    _Atomic int failed;
    double mel_t[QW_LANES_MAX], enc_t[QW_LANES_MAX], pre_t[QW_LANES_MAX];
} qw_lane_al_job;

static void qw_align_lane_item(void *arg, int it, int th) {
    (void)th;
    qw_lane_al_job *j = arg;
    pk_qwen *aln = it == 0 ? j->aligner : j->aligner->lanes[it];
    float *pcm = j->pcm_all + (size_t)it * j->longest;
    for (size_t a = (size_t)it; a < j->n_al;
         a = atomic_fetch_add_explicit(&j->next, 1, memory_order_relaxed)) {
        if (atomic_load_explicit(&j->failed, memory_order_relaxed))
            break;
        qw_slot *s = &j->slots[j->al_idx[a]];
        if (j->audio_only) {
            if (qw_align_audio_slot(aln, j->x, j->io_lock, s, pcm, &j->mel_t[it], &j->enc_t[it])) {
                atomic_store_explicit(&j->failed, 1, memory_order_relaxed);
                break;
            }
            continue;
        }
        pk_lock_take(j->io_lock);
        const int rrc = pk_audio_read(j->x, s->seg.start, pcm, s->n_samples);
        pk_lock_give(j->io_lock);
        if (rrc) {
            atomic_store_explicit(&j->failed, 1, memory_order_relaxed);
            break;
        }
        const double m0 = aln->times.mel, e0 = aln->times.encoder, p0 = aln->times.prefill;
        const pk_qwen_word *w = NULL;
        const long nw = pk_qwen_align(aln, pcm, s->n_samples, s->text, &w);
        if (nw < 0) {
            atomic_store_explicit(&j->failed, 1, memory_order_relaxed);
            break;
        }
        j->mel_t[it] += aln->times.mel - m0;
        j->enc_t[it] += aln->times.encoder - e0;
        j->pre_t[it] += aln->times.prefill - p0;
        if (s->ns)
            qw_fit_words(aln->words, (size_t)nw, s->fit, s->ns, (double)s->n_samples / j->rate);
        if (qw_grow((void **)&s->words, &s->words_cap, ((size_t)nw + 1) * sizeof *s->words)) {
            atomic_store_explicit(&j->failed, 1, memory_order_relaxed);
            break;
        }
        if (nw > 0) {
            memcpy(s->words, aln->words, (size_t)nw * sizeof *s->words);
            for (long i = 0; i < nw; i++)
                s->words[i].text = NULL;
        }
        s->nw = nw;
    }
}

/* Encode aligner audio (mel + audio encoder) for every speech slot in a wave
 * into s->al_audio / s->al_A using multi-lane CPU parallelism. */
static int qw_align_audio_wave(pk_qwen *aligner, const pk_audio *x, qw_slot *slots, size_t nb,
                               float **pcm_all, size_t *pcm_lanes, size_t longest) {
    size_t al_idx[QW_BATCH_MAX], n_al = 0;
    pk_seg al_segs[QW_BATCH_MAX];
    for (size_t k = 0; k < nb; k++) {
        if (slots[k].has_speech) {
            al_segs[n_al] = slots[k].seg;
            al_idx[n_al++] = k;
        }
    }
    if (!n_al)
        return 0;
    int L_al = n_al >= 2 ? qw_lanes_pick(aligner, n_al, 1) : 1;
    if (L_al > 1)
        L_al = qw_lanes_ready(aligner, L_al);
    if (*pcm_lanes < (size_t)L_al) {
        float *np = malloc((size_t)L_al * longest * sizeof *np);
        if (!np) {
            if (*pcm_lanes >= 1)
                L_al = 1;
            else
                return -1;
        } else {
            free(*pcm_all);
            *pcm_all = np;
            *pcm_lanes = (size_t)L_al;
        }
    }
    if (L_al > 1) {
        pk_lock *io_lock = pk_lock_new();
        if (!io_lock) {
            L_al = 1;
        } else {
            const double am0 = aligner->times.mel, ae0 = aligner->times.encoder;
            int share[QW_LANES_MAX];
            qw_lane_shares(share, aligner->nth, L_al, al_segs, n_al);
            for (int j = 0; j < L_al; j++) {
                pk_qwen *aln = j == 0 ? aligner : aligner->lanes[j];
                pk_pool_set_active(aln->pool, share[j]);
            }
            qw_lane_al_job aj = {
                .aligner = aligner, .x = x, .slots = slots, .al_idx = al_idx,
                .n_al = n_al, .longest = longest, .rate = 0,
                .audio_only = 1, .pcm_all = *pcm_all, .io_lock = io_lock,
            };
            atomic_init(&aj.next, (size_t)L_al);
            atomic_init(&aj.failed, 0);
            const double wt0 = pk_os_now();
            pk_pool_set_active(aligner->lane_drive, L_al);
            pk_pool_run(aligner->lane_drive, qw_align_lane_item, &aj, L_al);
            const double wall = pk_os_now() - wt0;
            pk_pool_set_active(aligner->pool, aligner->fast_nth);
            pk_lock_free(io_lock);
            if (atomic_load(&aj.failed))
                return -1;
            double sm = 0, se = 0;
            for (int j = 0; j < L_al; j++) {
                sm += aj.mel_t[j];
                se += aj.enc_t[j];
            }
            const double tot = sm + se;
            const double scale = tot > 0.0 ? wall / tot : 0.0;
            aligner->times.mel = am0 + sm * scale;
            aligner->times.encoder = ae0 + se * scale;
            return 0;
        }
    }
    for (size_t a = 0; a < n_al; a++)
        if (qw_align_audio_slot(aligner, x, NULL, &slots[al_idx[a]], *pcm_all, NULL, NULL))
            return -1;
    return 0;
}

typedef struct {
    int kind;     /* 1 = aligner audio encode for cur wave, 2 = ASR prep for next wave */
    int enc_mode; /* for kind == 2: 1 = CPU encode only, 2 = mel only (GPU encoder) */
    pk_qwen *q;
    pk_qwen *aligner;
    const pk_audio *x;
    const pk_seg *segs;
    size_t base, nb, longest;
    qw_slot *slots;
    const pk_qwen_opts *o;
    float **pcm_bg;
    size_t *pcm_bg_lanes;
    int rc;
} qw_pipe_bg_job;

static void qw_pipe_bg_fn(void *arg) {
    qw_pipe_bg_job *j = arg;
    if (j->kind == 1)
        j->rc = qw_align_audio_wave(j->aligner, j->x, j->slots, j->nb,
                                    j->pcm_bg, j->pcm_bg_lanes, j->longest);
    else if (j->kind == 2)
        j->rc = qw_encode_wave(j->q, j->x, j->segs, j->base, j->nb, j->slots, j->o,
                               j->pcm_bg, j->pcm_bg_lanes, j->longest, j->enc_mode);
    else
        j->rc = 0;
}

int qw_run_chunks(pk_qwen *q, pk_qwen *aligner, const pk_audio *x, const pk_seg *segs, size_t n,
                  const char *language, const char *context, qw_each_fn fn, void *arg) {
    if (n == 0)
        return 0;
    size_t longest = 1;
    for (size_t i = 0; i < n; i++) {
        const size_t cn = (size_t)(segs[i].end - segs[i].start);
        if (cn > longest)
            longest = cn;
    }
    pk_qwen_opts o;
    host_opts(&o, language, context);

    int use_gpu = pk_qwen_ensure_gpu(q);
    int B;
    if (use_gpu) {
        const int env = pk_env_int("PIQUITO_QWEN_BATCH", 0);
        B = env > 0 ? env : QW_BATCH_MAX;
        if (B > QW_BATCH_MAX)
            B = QW_BATCH_MAX;
        if ((size_t)B > n)
            B = (int)n;
        const size_t heard = longest < q->w->n_samples_min ? q->w->n_samples_min : longest;
        const size_t est_P = (size_t)qw_audio_tokens((uint32_t)(heard / q->m->hop)) + 64
                           + (context ? strlen(context) : 0);
        const size_t est_cap = est_P + max_tokens(q, longest, &o);
        while (use_gpu && B >= 1) {
            const size_t wt = (n + (size_t)B - 1) / (size_t)B;
            const uint32_t mw = (uint32_t)((n + wt - 1) / wt);
            if (pk_gpu_qwen_decode_setup(q->gpu, mw, (uint32_t)est_cap) == 0)
                break;
            if (B == 1) {
                pk_qwen_drop_gpu(q, "CUDA Qwen KV cache setup failed");
                use_gpu = 0;
                break;
            }
            B = B > 8 ? 8 : B / 2;
        }
    }
    if (!use_gpu)
        B = qw_batch_size(q, aligner, n);

    if (n == 1 || B <= 1) {
        float *pcm = malloc(longest * sizeof *pcm);
        if (!pcm)
            return -1;
        int rc = (!use_gpu && qw_reserve(q, longest, language, context)) ? -1 : 0;
        for (size_t i = 0; i < n && !rc; i++) {
            const pk_ftok *t;
            const size_t cn = (size_t)(segs[i].end - segs[i].start);
            const long nt = pk_audio_read(x, segs[i].start, pcm, cn)
                          ? -1 : qw_chunk(q, aligner, pcm, cn, language, context, &t);
            rc = nt < 0 ? -1 : fn(arg, i, t, nt, NULL);
        }
        free(pcm);
        return rc;
    }
    /* Split into balanced waves of at most B chunks so a 17-chunk file runs
     * 9+8 instead of 16+1 and allocates at most the largest wave's slots. */
    const size_t waves_all = (n + (size_t)B - 1) / (size_t)B;
    const int max_wave = (int)((n + waves_all - 1) / waves_all);
    const int al_gpu = (aligner && use_gpu) ? pk_qwen_ensure_gpu(aligner) : 0;
    const int al_gpu_enc_init = al_gpu && pk_gpu_qwen_has_encoder(aligner->gpu);
    const int same_mel = aligner ? qw_same_mel(q->m, aligner->m) : 0;
    int do_pipe = use_gpu && q->nth >= 2 && ((al_gpu && !al_gpu_enc_init) || waves_all > 1);
    if (do_pipe && !q->pipe_pool)
        q->pipe_pool = pk_pool_new(2);
    if (!q->pipe_pool)
        do_pipe = 0;

    const int n_banks = (do_pipe && waves_all > 1) ? 2 : 1;
    qw_slot *slots = qw_ensure_slots(q, n_banks * max_wave);
    if (!slots)
        return -1;
    const int rate = (int)q->m->sample_rate;
    pk_os_throttle was = pk_os_unthrottle();
    float *pcm_all = NULL, *pcm_bg = NULL;
    size_t pcm_lanes = 0, pcm_bg_lanes = 0;
    int rc = 0;
    int preencoded = 0;
    int preencoded_mode = 0;

    size_t base = 0;
    for (size_t w_idx = 0; base < n && !rc; w_idx++) {
        const size_t rem = n - base;
        const size_t waves_left = (rem + (size_t)B - 1) / (size_t)B;
        const size_t nb = (rem + waves_left - 1) / waves_left;
        const size_t next_base = base + nb;
        size_t next_nb = 0;
        if (next_base < n) {
            const size_t nrem = n - next_base;
            const size_t nwl = (nrem + (size_t)B - 1) / (size_t)B;
            next_nb = (nrem + nwl - 1) / nwl;
        }
        qw_slot *cur = &slots[(n_banks == 2 && (w_idx & 1)) ? max_wave : 0];
        qw_slot *nxt = &slots[(n_banks == 2 && !(w_idx & 1)) ? max_wave : 0];
        const int gpu_wave = use_gpu;
        const int wave_gpu_enc = gpu_wave && pk_gpu_qwen_has_encoder(q->gpu);
        int wave_has_mel = 0;

        /* 1. Per-chunk Silero VAD, mel, and (unless GPU encodes) CPU audio
         * encoder (unless already overlapped in the prior wave's bg job). */
        if (!preencoded) {
            const int em = gpu_wave ? (wave_gpu_enc ? 2 : 1) : 0;
            if (qw_encode_wave(q, x, segs, base, nb, cur, &o, &pcm_all, &pcm_lanes, longest, em)) {
                rc = -1;
                break;
            }
            wave_has_mel = (em == 2);
        } else {
            wave_has_mel = (preencoded_mode == 2);
            if (!gpu_wave) {
                /* Next wave was prepared for GPU before GPU dropped: run CPU
                 * encode (if mel-only) and CPU prefill from stashed slot data. */
                for (size_t k = 0; k < nb && !rc; k++) {
                    qw_slot *s = &cur[k];
                    if (!s->has_speech)
                        continue;
                    if (wave_has_mel) {
                        if (qw_cpu_encode_from_mel(q, s->mel, s->mel_T, s->mel_C)
                            || qw_slot_prefill(q, s, s->prompt, s->P, s->max_new))
                            rc = -1;
                    } else {
                        float *save_audio = q->audio;
                        const uint32_t save_A = q->A;
                        q->audio = s->audio;
                        q->A = s->A;
                        const int prc = qw_slot_prefill(q, s, s->prompt, s->P, s->max_new);
                        q->audio = save_audio;
                        q->A = save_A;
                        if (prc)
                            rc = -1;
                    }
                }
            }
        }
        preencoded = 0;
        preencoded_mode = 0;

        /* 2. Decode the wave's active chunks together (GPU CUDA Graph or CPU lockstep).
         * While the GPU decodes this wave on the calling thread, overlap either
         * this wave's CPU aligner audio encoder (when al_gpu && !al_gpu_enc) or
         * the next wave's ASR prep (VAD + mel, or CPU encode) on CPU cores. */
        int al_preencoded = 0;
        const int al_gpu_enc = al_gpu && pk_gpu_qwen_has_encoder(aligner->gpu);
        if (gpu_wave && !rc) {
            qw_pipe_bg_job bg = { 0 };
            int bg_running = 0;
            if (do_pipe) {
                if (al_gpu && !al_gpu_enc) {
                    bg = (qw_pipe_bg_job){
                        .kind = 1, .aligner = aligner, .x = x, .nb = nb,
                        .longest = longest, .slots = cur,
                        .pcm_bg = &pcm_bg, .pcm_bg_lanes = &pcm_bg_lanes,
                    };
                    pk_pool_aside(q->pipe_pool, qw_pipe_bg_fn, &bg);
                    bg_running = 1;
                } else if (next_nb > 0) {
                    bg = (qw_pipe_bg_job){
                        .kind = 2, .enc_mode = wave_gpu_enc ? 2 : 1,
                        .q = q, .x = x, .segs = segs,
                        .base = next_base, .nb = next_nb, .longest = longest,
                        .slots = nxt, .o = &o,
                        .pcm_bg = &pcm_bg, .pcm_bg_lanes = &pcm_bg_lanes,
                    };
                    pk_pool_aside(q->pipe_pool, qw_pipe_bg_fn, &bg);
                    bg_running = 1;
                }
            }

            double wave_enc_dt = 0.0, wave_pre_dt = 0.0;
            size_t wave_cap = 1;
            for (size_t k = 0; k < nb; k++) {
                if (cur[k].has_speech && cur[k].P + cur[k].max_new > wave_cap)
                    wave_cap = cur[k].P + cur[k].max_new;
            }
            if (pk_gpu_qwen_decode_setup(q->gpu, (uint32_t)nb, (uint32_t)wave_cap) != 0) {
                pk_qwen_drop_gpu(q, "CUDA Qwen KV cache setup failed");
                use_gpu = 0;
            }
            for (size_t k = 0; k < nb && use_gpu && !rc; k++) {
                qw_slot *s = &cur[k];
                if (!s->has_speech)
                    continue;
                if (qw_grow((void **)&s->ids, &s->ids_cap, (s->max_new + 1) * sizeof *s->ids)) {
                    rc = -1;
                    break;
                }
                const double pt0 = pk_os_now();
                uint32_t tok = 0;
                if (wave_has_mel) {
                    double enc_dt = 0.0;
                    if (pk_gpu_qwen_encode_prefill(q->gpu, (uint32_t)k, s->mel, s->mel_T, s->mel_C,
                                                   s->prompt, (uint32_t)s->P, &tok, &enc_dt) != 0) {
                        pk_qwen_drop_gpu(q, "CUDA Qwen encode/prefill failed");
                        use_gpu = 0;
                        break;
                    }
                    const double tot = pk_os_now() - pt0;
                    wave_enc_dt += enc_dt;
                    wave_pre_dt += tot > enc_dt ? tot - enc_dt : 0.0;
                } else {
                    if (pk_gpu_qwen_prefill(q->gpu, (uint32_t)k, s->prompt, (uint32_t)s->P,
                                            s->audio, s->A, &tok) != 0) {
                        pk_qwen_drop_gpu(q, "CUDA Qwen prefill failed");
                        use_gpu = 0;
                        break;
                    }
                    wave_pre_dt += pk_os_now() - pt0;
                }
                s->ids[0] = tok;
                s->n_ids = 1;
                s->pos = s->P;
                s->next_tok = tok;
                s->active = !(tok == q->w->eos0 || tok == q->w->eos1 || s->n_ids >= s->max_new);
                q->times.tokens += 1;
            }
            while (!rc && use_gpu) {
                uint32_t sl_idx[QW_BATCH_MAX], in_toks[QW_BATCH_MAX], pos_arr[QW_BATCH_MAX], out_toks[QW_BATCH_MAX];
                uint32_t nact = 0;
                for (size_t k = 0; k < nb; k++) {
                    if (cur[k].active) {
                        sl_idx[nact]  = (uint32_t)k;
                        in_toks[nact] = cur[k].next_tok;
                        pos_arr[nact] = (uint32_t)cur[k].pos;
                        nact++;
                    }
                }
                if (!nact)
                    break;
                const double gt0 = pk_os_now();
                if (pk_gpu_qwen_decode_step(q->gpu, nact, sl_idx, in_toks, pos_arr, out_toks) != 0) {
                    pk_qwen_drop_gpu(q, "CUDA Qwen decode failed");
                    use_gpu = 0;
                    break;
                }
                q->times.generate += pk_os_now() - gt0;
                q->times.tokens += nact;
                for (uint32_t i = 0; i < nact; i++) {
                    qw_slot *s = &cur[sl_idx[i]];
                    const uint32_t id = out_toks[i];
                    s->pos++;
                    s->ids[s->n_ids++] = id;
                    s->next_tok = id;
                    if (id == q->w->eos0 || id == q->w->eos1 || s->n_ids >= s->max_new)
                        s->active = 0;
                }
            }
            if (bg_running) {
                pk_pool_join(q->pipe_pool);
                if (bg.rc) {
                    rc = -1;
                } else if (bg.kind == 1) {
                    al_preencoded = 1;
                } else if (bg.kind == 2) {
                    preencoded = 1;
                    preencoded_mode = bg.enc_mode;
                }
            }
            q->times.encoder += wave_enc_dt;
            q->times.prefill += wave_pre_dt;
            /* If the GPU failed mid-wave, recover the whole wave on CPU using the
             * stashed s->mel (or s->audio) and s->prompt in each slot. */
            if (!rc && !use_gpu) {
                for (size_t k = 0; k < nb && !rc; k++) {
                    qw_slot *s = &cur[k];
                    if (!s->has_speech)
                        continue;
                    if (wave_has_mel) {
                        if (qw_cpu_encode_from_mel(q, s->mel, s->mel_T, s->mel_C)
                            || qw_slot_prefill(q, s, s->prompt, s->P, s->max_new))
                            rc = -1;
                    } else {
                        float *save_audio = q->audio;
                        const uint32_t save_A = q->A;
                        q->audio = s->audio;
                        q->A = s->A;
                        const int prc = qw_slot_prefill(q, s, s->prompt, s->P, s->max_new);
                        q->audio = save_audio;
                        q->A = save_A;
                        if (prc)
                            rc = -1;
                    }
                }
            }
        }
        if (!use_gpu) {
            while (!rc) {
                qw_slot *act[QW_BATCH_MAX];
                uint32_t nact = 0;
                for (size_t k = 0; k < nb; k++)
                    if (cur[k].active)
                        act[nact++] = &cur[k];
                if (!nact)
                    break;
                if (qw_slots_step(q, act, nact))
                    rc = -1;
            }
        }
        /* 3. Clean text, optionally align, and emit in chunk order so
         * pk_heard_language sees each chunk's q->lang. */
        size_t al_idx[QW_BATCH_MAX], n_al = 0;
        pk_seg al_segs[QW_BATCH_MAX];
        for (size_t k = 0; k < nb && !rc; k++) {
            qw_slot *s = &cur[k];
            if (!s->has_speech)
                continue;
            if (chunk_text(q, s->ids, s->n_ids, o.language != NULL)) {
                rc = -1;
                break;
            }
            const size_t tlen = strlen(q->text), llen = strlen(q->lang);
            if (qw_grow((void **)&s->text, &s->text_cap, tlen + 1)
                || qw_grow((void **)&s->lang, &s->lang_cap, llen + 1)) {
                rc = -1;
                break;
            }
            memcpy(s->text, q->text, tlen + 1);
            memcpy(s->lang, q->lang, llen + 1);
            s->text_len = tlen;
            if (tlen > 0) {
                al_segs[n_al] = s->seg;
                al_idx[n_al++] = k;
            }
        }

        if (al_gpu && !rc) {
            const int al_use_gpu_enc = al_gpu_enc;
            if (!al_use_gpu_enc && n_al > 0 && !al_preencoded) {
                if (qw_align_audio_wave(aligner, x, cur, nb, &pcm_all, &pcm_lanes, longest))
                    rc = -1;
            }
            /* Overlap next wave's ASR prep with this wave's GPU aligner passes
             * and chunk emission when not already started in Phase 2. */
            qw_pipe_bg_job bg2 = { 0 };
            int bg2_running = 0;
            if (!rc && do_pipe && use_gpu && next_nb > 0 && !preencoded) {
                bg2 = (qw_pipe_bg_job){
                    .kind = 2, .enc_mode = pk_gpu_qwen_has_encoder(q->gpu) ? 2 : 1,
                    .q = q, .x = x, .segs = segs,
                    .base = next_base, .nb = next_nb, .longest = longest,
                    .slots = nxt, .o = &o,
                    .pcm_bg = &pcm_bg, .pcm_bg_lanes = &pcm_bg_lanes,
                };
                pk_pool_aside(q->pipe_pool, qw_pipe_bg_fn, &bg2);
                bg2_running = 1;
            }
            for (size_t a = 0; a < n_al && !rc; a++) {
                qw_slot *s = &cur[al_idx[a]];
                float *al_mel = NULL;
                uint32_t al_T = 0, al_C = 0;
                if (al_use_gpu_enc) {
                    if (same_mel && wave_has_mel) {
                        al_mel = s->mel;
                        al_T = s->mel_T;
                        al_C = s->mel_C;
                        s->al_A = s->A;
                    } else {
                        if (pcm_lanes < 1) {
                            pcm_all = malloc(longest * sizeof *pcm_all);
                            if (!pcm_all) {
                                rc = -1;
                                break;
                            }
                            pcm_lanes = 1;
                        }
                        if (pk_audio_read(x, s->seg.start, pcm_all, s->n_samples)) {
                            rc = -1;
                            break;
                        }
                        const double mt0 = pk_os_now();
                        if (qw_mel(aligner, pcm_all, s->n_samples)) {
                            rc = -1;
                            break;
                        }
                        aligner->times.mel += pk_os_now() - mt0;
                        al_mel = aligner->mel;
                        al_T = aligner->T;
                        al_C = aligner->C;
                        s->al_A = qw_audio_tokens(al_T);
                    }
                }
                size_t P = 0;
                if (qw_align_build_prompt(aligner, s, &P)) {
                    rc = -1;
                    break;
                }
                if (s->nw <= 0)
                    continue;
                const size_t nw = (size_t)s->nw;
                uint32_t *pred = NULL;
                long got;
                if (al_use_gpu_enc) {
                    got = qw_gpu_align_mel(aligner, aligner->prompt, P, al_mel, al_T, al_C, &pred);
                    if (got == -2) {
                        if (qw_cpu_encode_from_mel(aligner, al_mel, al_T, al_C)) {
                            rc = -1;
                            break;
                        }
                        got = qw_align_pass(aligner, aligner->prompt, P, &pred);
                    }
                } else {
                    got = qw_gpu_align_pass(aligner, aligner->prompt, P, s->al_audio, s->al_A, &pred);
                    if (got == -2) {
                        float *save_audio = aligner->audio;
                        const uint32_t save_A = aligner->A;
                        aligner->audio = s->al_audio;
                        aligner->A = s->al_A;
                        got = qw_align_pass(aligner, aligner->prompt, P, &pred);
                        aligner->audio = save_audio;
                        aligner->A = save_A;
                    }
                }
                if (got < 0 || (size_t)got != 2 * nw) {
                    rc = -1;
                    break;
                }
                double *t = malloc((2 * nw + 1) * sizeof *t);
                if (!t) {
                    rc = -1;
                    break;
                }
                for (size_t i = 0; i < 2 * nw; i++)
                    t[i] = (double)pred[i] * aligner->w->timestamp_ms;
                if (qw_fix_times(t, 2 * nw)) {
                    free(t);
                    rc = -1;
                    break;
                }
                for (size_t i = 0; i < nw; i++) {
                    s->words[i].start = t[2 * i] / 1000.0;
                    s->words[i].end = t[2 * i + 1] / 1000.0;
                }
                free(t);
                if (s->ns) {
                    if (qw_grow((void **)&aligner->said, &aligner->said_cap, s->text_len + nw + 1)) {
                        rc = -1;
                        break;
                    }
                    char *said = aligner->said;
                    for (size_t i = 0; i < nw; i++) {
                        const size_t wlen = s->words[i].to - s->words[i].from;
                        s->words[i].text = said;
                        memcpy(said, s->text + s->words[i].from, wlen);
                        said += wlen;
                        *said++ = 0;
                    }
                    qw_fit_words(s->words, nw, s->fit, s->ns, (double)s->n_samples / rate);
                    for (size_t i = 0; i < nw; i++)
                        s->words[i].text = NULL;
                }
            }
            for (size_t k = 0; k < nb && !rc; k++) {
                const qw_slot *s = &cur[k];
                if (!s->has_speech || !s->text_len) {
                    rc = fn(arg, base + k, q->ft, 0, NULL);
                    continue;
                }
                const size_t llen = strlen(s->lang);
                if (qw_grow((void **)&q->text, &q->text_cap, s->text_len + 1)
                    || qw_grow((void **)&q->lang, &q->lang_cap, llen + 1)) {
                    rc = -1;
                    break;
                }
                memcpy(q->text, s->text, s->text_len + 1);
                memcpy(q->lang, s->lang, llen + 1);
                const pk_ftok *toks;
                const long nt = qw_chunk_tokens(q, s->n_samples, s->text_len, s->words, s->nw, &toks);
                if (nt < 0) {
                    rc = -1;
                    break;
                }
                rc = fn(arg, base + k, toks, nt, NULL);
            }
            if (bg2_running) {
                pk_pool_join(q->pipe_pool);
                if (bg2.rc)
                    rc = -1;
                else {
                    preencoded = 1;
                    preencoded_mode = bg2.enc_mode;
                }
            }
        } else {
            int L_al = (aligner && n_al >= 2 && !rc) ? qw_lanes_pick(aligner, n_al, 1) : 1;
            if (L_al > 1)
                L_al = qw_lanes_ready(aligner, L_al);
            if (L_al > 1 && pcm_lanes < (size_t)L_al) {
                float *np = malloc((size_t)L_al * longest * sizeof *np);
                if (!np) {
                    L_al = 1;
                } else {
                    free(pcm_all);
                    pcm_all = np;
                    pcm_lanes = (size_t)L_al;
                }
            }
            if (L_al > 1 && !rc) {
                pk_lock *io_lock = pk_lock_new();
                if (!io_lock) {
                    L_al = 1;
                } else {
                    const double am0 = aligner->times.mel, ae0 = aligner->times.encoder;
                    const double ap0 = aligner->times.prefill;
                    int share[QW_LANES_MAX];
                    qw_lane_shares(share, aligner->nth, L_al, al_segs, n_al);
                    for (int j = 0; j < L_al; j++) {
                        pk_qwen *aln = j == 0 ? aligner : aligner->lanes[j];
                        pk_pool_set_active(aln->pool, share[j]);
                    }
                    qw_lane_al_job aj = {
                        .aligner = aligner, .x = x, .slots = cur, .al_idx = al_idx,
                        .n_al = n_al, .longest = longest, .rate = rate,
                        .audio_only = 0, .pcm_all = pcm_all, .io_lock = io_lock,
                    };
                    atomic_init(&aj.next, (size_t)L_al);
                    atomic_init(&aj.failed, 0);
                    const double wt0 = pk_os_now();
                    pk_pool_set_active(aligner->lane_drive, L_al);
                    pk_pool_run(aligner->lane_drive, qw_align_lane_item, &aj, L_al);
                    const double wall = pk_os_now() - wt0;
                    pk_pool_set_active(aligner->pool, aligner->fast_nth);
                    pk_lock_free(io_lock);
                    if (atomic_load(&aj.failed)) {
                        rc = -1;
                        break;
                    }
                    double sm = 0, se = 0, sp = 0;
                    for (int j = 0; j < L_al; j++) {
                        sm += aj.mel_t[j];
                        se += aj.enc_t[j];
                        sp += aj.pre_t[j];
                    }
                    const double tot = sm + se + sp;
                    const double scale = tot > 0.0 ? wall / tot : 0.0;
                    aligner->times.mel = am0 + sm * scale;
                    aligner->times.encoder = ae0 + se * scale;
                    aligner->times.prefill = ap0 + sp * scale;
                }
            }
            for (size_t k = 0; k < nb && !rc; k++) {
                const qw_slot *s = &cur[k];
                if (!s->has_speech || !s->text_len) {
                    rc = fn(arg, base + k, q->ft, 0, NULL);
                    continue;
                }
                const size_t llen = strlen(s->lang);
                if (qw_grow((void **)&q->text, &q->text_cap, s->text_len + 1)
                    || qw_grow((void **)&q->lang, &q->lang_cap, llen + 1)) {
                    rc = -1;
                    break;
                }
                memcpy(q->text, s->text, s->text_len + 1);
                memcpy(q->lang, s->lang, llen + 1);
                const pk_qwen_word *w = NULL;
                long nw = 0;
                if (aligner) {
                    if (L_al > 1) {
                        w = s->words;
                        nw = s->nw;
                    } else {
                        if (pcm_lanes < 1) {
                            pcm_all = malloc(longest * sizeof *pcm_all);
                            if (!pcm_all) {
                                rc = -1;
                                break;
                            }
                            pcm_lanes = 1;
                        }
                        if (pk_audio_read(x, s->seg.start, pcm_all, s->n_samples)
                            || (nw = pk_qwen_align(aligner, pcm_all, s->n_samples, q->text, &w)) < 0) {
                            rc = -1;
                            break;
                        }
                        if (s->ns)
                            qw_fit_words(aligner->words, (size_t)nw, s->fit, s->ns,
                                         (double)s->n_samples / rate);
                    }
                }
                const pk_ftok *toks;
                const long nt = qw_chunk_tokens(q, s->n_samples, s->text_len, w, nw, &toks);
                if (nt < 0) {
                    rc = -1;
                    break;
                }
                rc = fn(arg, base + k, toks, nt, NULL);
            }
        }
        base = next_base;
    }
    pk_os_rethrottle(was);
    free(pcm_all);
    free(pcm_bg);
    return rc;
}

typedef struct {
    qw_each_fn fn;
    void *arg;
    size_t base;
} qw_src_cb_ctx;

static int qw_src_cb(void *arg, size_t i, const pk_ftok *t, long n, float *spare) {
    qw_src_cb_ctx *ctx = arg;
    return ctx->fn(ctx->arg, ctx->base + i, t, n, spare);
}

int qw_run_source(pk_qwen *q, pk_qwen *aligner, const pk_audio *x, const qw_seg_src *src,
                  pk_pool *vad_pool, size_t longest, const char *language, const char *context,
                  qw_each_fn fn, void *arg) {
    (void)longest;
    const int B = qw_batch_size(q, aligner, QW_BATCH_MAX);
    pk_seg group[QW_BATCH_MAX];
    qw_src_cb_ctx ctx = { fn, arg, 0 };
    for (size_t want = 1;; want = want < (size_t)B ? 2 * want : (size_t)B) {
        if (want > (size_t)B)
            want = (size_t)B;
        size_t k = 0;
        int got = 1;
        while (k < want && (got = src->get(src->arg, ctx.base + k, vad_pool, &group[k])) > 0)
            k++;
        if (got < 0)
            return got;
        if (k) {
            const int rc = qw_run_chunks(q, aligner, x, group, k, language, context, qw_src_cb, &ctx);
            if (rc)
                return rc;
            ctx.base += k;
        }
        if (got == 0)
            return 0;
    }
}

size_t qw_tok_text(const pk_model *m, const pk_ftok *t, size_t n, char *out, size_t cap) {
    uint32_t *ids = malloc((n + 1) * sizeof *ids);
    if (!ids) {
        if (cap)
            out[0] = 0;
        return 0;
    }
    for (size_t i = 0; i < n; i++)
        ids[i] = (uint32_t)t[i].id;
    const size_t len = pk_qwen_decode(m, ids, n, out, cap);
    free(ids);
    return len;
}

size_t qw_tok_words(const pk_model *m, const pk_ftok *t, size_t n, pk_fword *out) {
    /* the split is the aligner's, made again of the same text */
    const size_t len = qw_tok_text(m, t, n, NULL, 0);
    char *text = malloc(len + 1), *bare = NULL;
    size_t *span = NULL, *from = NULL, *to = NULL, nw = 0, bytes = 0, k = 0;
    if (text) {
        qw_tok_text(m, t, n, text, len + 1);
        nw = qw_split_words(text, NULL, 0, &bytes, NULL);
        bare = malloc(bytes + 1);
        span = malloc((2 * nw + 2) * sizeof *span);
        from = malloc((nw + 1) * sizeof *from);
        to = malloc((nw + 1) * sizeof *to);
    }
    if (text && bare && span && from && to && nw) {
        qw_split_words(text, bare, bytes + 1, &bytes, span);
        qw_word_spans(text, nw, span, from, to);
        size_t at = 0, w = 0, reach = 0;    /* reach: the last word the open one's tokens run into */
        for (size_t i = 0; i < n; i++) {
            size_t pn;
            const char *s = pk_piece(m, t[i].id, &pn);
            if (pn && m->piece_type[t[i].id] == PK_PIECE_CONTROL)
                pn = 0;                     /* written by no one (pk_qwen_decode) */
            const size_t ink = piece_ink(s, pn);
            if (ink < pn)
                w = word_at(from, nw, sizeof *from, at + ink, w);
            if (k == 0 || (ink < pn && w > reach)) {
                out[k++] = (pk_fword){ (int32_t)i, 0, t[i].frame, t[i].frame };
                reach = w;
            }
            if (pn)
                reach = word_at(from, nw, sizeof *from, at + pn - 1, reach);
            out[k - 1].ntok++;
            out[k - 1].end = t[i].frame + t[i].dur;
            at += pn;
        }
    } else {
        for (size_t i = 0; i < n; i++)      /* no memory, or no word: a word a token */
            out[k++] = (pk_fword){ (int32_t)i, 1, t[i].frame, t[i].frame + t[i].dur };
    }
    free(text);
    free(bare);
    free(span);
    free(from);
    free(to);
    return k;
}
