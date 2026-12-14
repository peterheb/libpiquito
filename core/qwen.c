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
    /* a core of every kind but the slowest: the six P cores of a 12900HK
     * are 12 to 15% quicker than its fourteen (backend/avx2/CLIMB.md,
     * 2026-12-08), as Cohere's pool found */
    q->nth = threads > 0 ? threads : pk_os_cores_but_slowest();
    if (q->nth > 256)
        q->nth = 256;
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
    return q;
}

void pk_qwen_free(pk_qwen *q) {
    if (!q)
        return;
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
    free(q);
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

long pk_qwen_run(pk_qwen *q, const float *x, size_t n, const pk_qwen_opts *o, const uint32_t **ids) {
    if (q->w->aligner)
        return -1;
    pk_os_throttle was = pk_os_unthrottle();
    long r = -1, P;
    if (!listen(q, x, n) && (P = asr_prompt(q, o)) >= 0) {
        r = qw_generate(q, q->prompt, (size_t)P, max_tokens(q, n, o));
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
    if (listen(q, x, n))
        goto done;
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
    const long got = qw_align_pass(q, q->prompt, P, &pred);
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
    float *pcm = malloc(longest * sizeof *pcm);
    if (!pcm)
        return -1;
    const int B = qw_batch_size(q, aligner, n);
    if (n == 1 || B <= 1) {
        int rc = qw_reserve(q, longest, language, context) ? -1 : 0;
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
    qw_slot *slots = qw_ensure_slots(q, max_wave);
    if (!slots) {
        free(pcm);
        return -1;
    }
    const int rate = (int)q->m->sample_rate;
    pk_qwen_opts o;
    host_opts(&o, language, context);
    pk_os_throttle was = pk_os_unthrottle();
    int rc = 0;
    for (size_t base = 0; base < n && !rc;) {
        const size_t rem = n - base;
        const size_t waves_left = (rem + (size_t)B - 1) / (size_t)B;
        const size_t nb = (rem + waves_left - 1) / waves_left;
        /* 1. Per-chunk Silero VAD, mel, encoder, and decoder prefill. */
        for (size_t k = 0; k < nb && !rc; k++) {
            qw_slot *s = &slots[k];
            const pk_seg seg = segs[base + k];
            const size_t cn = (size_t)(seg.end - seg.start);
            s->seg = seg;
            s->chunk_idx = base + k;
            s->n_samples = cn;
            s->has_speech = 1;
            s->ns = 0;
            s->active = 0;
            s->n_ids = 0;
            if (cn > longest || pk_audio_read(x, seg.start, pcm, cn)) {
                rc = -1;
                break;
            }
            if (q->w->has_vad) {
                const long ns = qw_chunk_vad(q, pcm, cn, &s->fit, &s->fit_cap);
                if (ns < 0) {
                    rc = -1;
                    break;
                }
                s->ns = (size_t)ns;
                if (!ns) {
                    s->has_speech = 0;
                    continue;
                }
            }
            long P;
            if (listen(q, pcm, cn) || (P = asr_prompt(q, &o)) < 0
                || qw_slot_prefill(q, s, q->prompt, (size_t)P, max_tokens(q, cn, &o))) {
                rc = -1;
                break;
            }
        }
        /* 2. Decode the wave's active chunks together in lockstep. */
        while (!rc) {
            qw_slot *act[QW_BATCH_MAX];
            uint32_t nact = 0;
            for (size_t k = 0; k < nb; k++)
                if (slots[k].active)
                    act[nact++] = &slots[k];
            if (!nact)
                break;
            if (qw_slots_step(q, act, nact))
                rc = -1;
        }
        /* 3. Clean text, optionally align, and emit in chunk order so
         * pk_heard_language sees each chunk's detected q->lang. */
        for (size_t k = 0; k < nb && !rc; k++) {
            const qw_slot *s = &slots[k];
            if (!s->has_speech) {
                rc = fn(arg, base + k, q->ft, 0, NULL);
                continue;
            }
            if (chunk_text(q, s->ids, s->n_ids, o.language != NULL)) {
                rc = -1;
                break;
            }
            const size_t len = strlen(q->text);
            if (!len) {
                rc = fn(arg, base + k, q->ft, 0, NULL);
                continue;
            }
            const pk_qwen_word *w = NULL;
            long nw = 0;
            if (aligner) {
                if (pk_audio_read(x, s->seg.start, pcm, s->n_samples)
                    || (nw = pk_qwen_align(aligner, pcm, s->n_samples, q->text, &w)) < 0) {
                    rc = -1;
                    break;
                }
                if (s->ns)
                    qw_fit_words(aligner->words, (size_t)nw, s->fit, s->ns, (double)s->n_samples / rate);
            }
            const pk_ftok *toks;
            const long nt = qw_chunk_tokens(q, s->n_samples, len, w, nw, &toks);
            if (nt < 0) {
                rc = -1;
                break;
            }
            rc = fn(arg, base + k, toks, nt, NULL);
        }
        base += nb;
    }
    pk_os_rethrottle(was);
    free(pcm);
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
