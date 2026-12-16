/* The Qwen engine against transformers (tools/qwen_golden.py): the features,
 * the encoder's output, the prompt, the first logits, the tokens, and the
 * aligner's. int8 is not expected to give transformers' floats, so the floats
 * are reported and the tokens are the test.
 *
 *   tests/qwencheck -m                         erf and GELU over a sweep
 *   tests/qwencheck -t tiny.pkf tiny-fa.pkf    the engine on the tiny models
 *                                              and the loader on corrupt ones
 *   (-t takes a third file, tiny with float32 and int8 mixed in a layer)
 *   tests/qwencheck -e asr.pkf < lines         each line's token ids (tests/qwentok.py)
 *   tests/qwencheck asr.pkf dir [fa.pkf]       a golden directory
 */
#include "qwen.h"
#include "pkf.h"
#include "kernels.h"
#include "os.h"
#include "vmath.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

static void *slurp(const char *dir, const char *name, size_t *bytes) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (!f) {
        *bytes = 0;
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)n + 1);
    if (!p || fread(p, 1, (size_t)n, f) != (size_t)n)
        exit(2);
    fclose(f);
    *bytes = (size_t)n;
    return p;
}

/* The largest and RMS difference, and the difference's RMS over the golden's */
static void compare(const char *what, const float *a, const float *gold, size_t n) {
    double mx = 0, se = 0, sg = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = (double)a[i] - gold[i];
        mx = fabs(d) > mx ? fabs(d) : mx;
        se += d * d;
        sg += (double)gold[i] * gold[i];
    }
    printf("  %-14s %zu values: max %.3g, rms %.3g, relative %.3g\n", what, n, mx, sqrt(se / (double)n),
           sqrt(se / (sg > 0 ? sg : 1)));
}

static void ids_equal(const char *what, const uint32_t *a, size_t na, const uint32_t *b, size_t nb) {
    size_t i = 0;
    while (i < na && i < nb && a[i] == b[i])
        i++;
    if (i == na && i == nb) {
        printf("  %-14s %zu the same\n", what, na);
        return;
    }
    printf("  %-14s DIFFER at %zu of %zu and %zu: %u against %u\n", what, i, na, nb, i < na ? a[i] : 0,
           i < nb ? b[i] : 0);
    failures++;
}

static int math_check(void) {
    double worst_erf = 0, worst_gelu = 0, at_e = 0;
    for (double x = -8; x <= 8; x += 1.0 / 4096) {
        const float f = (float)x;
        const double want = erf((double)f), got = pk_erff(f);
        const double ulp = nextafterf((float)fabs(want), INFINITY) - fabs((float)want);
        const double e = fabs(got - want) / (ulp > 0 ? ulp : 1e-45);
        if (e > worst_erf) {
            worst_erf = e;
            at_e = x;
        }
        float gf = f;
        pk_k_gelu(&gf, 1);
        const double g = 0.5 * (double)f * (1 + erf((double)f / sqrt(2.0))), gg = gf;
        worst_gelu = fabs(gg - g) > worst_gelu ? fabs(gg - g) : worst_gelu;
    }
    printf("erf at most %.2f ulp (at %.4f), GELU at most %.3g away, over [-8, 8]\n", worst_erf, at_e, worst_gelu);
    return worst_erf > 2.5;
}

/* Each word with the marks it carries (qw_word_spans), | between them: what
 * pk_qwen_align hands out for the aligner's bare words */
static int spans_check(void) {
    static const char *const cases[][2] = {
        { "报告警告称：“没有人能保证。”加南没有大森林。", "报|告|警|告|称：|“没|有|人|能|保|证。”|加|南|没|有|大|森|林。" },
        { "He said, \"Stuff it,\" and left.", "He|said,|\"Stuff|it,\"|and|left." },
        { "  (Well) don't -- U.S. well-known!  ", "(Well)|don't --|U.S.|well-known!" },
        { "《三体》是刘慈欣的（科幻）小说", "《三|体》|是|刘|慈|欣|的|（科|幻）|小|说" },
        { "2026年，GPT-5 来了…", "2026|年，|GPT-5|来|了…" },
        { "\u201cHi\u201d", "\u201cHi\u201d" },
        { "a , b", "a ,|b" },
        { "", "" },
    };
    int bad = 0;
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        const char *text = cases[c][0];
        size_t bytes, span[64], from[32], to[32];
        const size_t n = qw_split_words(text, NULL, 0, &bytes, NULL);
        qw_split_words(text, NULL, 0, &bytes, span);
        qw_word_spans(text, n, span, from, to);
        char got[512] = "";
        size_t o = 0;
        for (size_t i = 0; i < n; i++) {
            if (i)
                got[o++] = '|';
            memcpy(got + o, text + from[i], to[i] - from[i]);
            o += to[i] - from[i];
            if (i && from[i] < to[i - 1])
                bad = 1;
        }
        got[o] = 0;
        if (strcmp(got, cases[c][1])) {
            printf("  spans of \"%s\": %s, not %s\n", text, got, cases[c][1]);
            bad = 1;
        }
    }
    printf("word spans: %s\n", bad ? "DIFFER" : "every case as written");
    return bad;
}

/* qw_fit_words on the cases the 301 s Mandarin recording showed, its times
 * relative to an imagined chunk: each word before and after */
static int fit_check(void) {
    typedef struct { const char *text; double start, end; } tw;
    typedef struct { const char *what; qw_span sp[3]; size_t ns; tw in[3], want[3]; size_t n; double len; } fit_case;
    static const fit_case cases[] = {
        { "put in a silence after its sentence (问世's 世)", { { 0.0, 1.966 }, { 7.058, 8.8 } }, 2,
          { { "问", 1.4, 1.594 }, { "世", 5.034, 5.034 }, { "我", 7.034, 7.2 } },
          { { "问", 1.4, 1.594 }, { "世", 1.594, 1.966 }, { "我", 7.034, 7.2 } }, 3, 9.0 },
        { "run on into a silence (言, 3.52 s)", { { 0.0, 5.086 }, { 9.826, 12 } }, 2,
          { { "语", 4.5, 4.778 }, { "言", 4.778, 8.298 }, { "科", 9.9, 10 } },
          { { "语", 4.5, 4.778 }, { "言", 4.778, 5.086 }, { "科", 9.9, 10 } }, 3, 12.0 },
        { "over a breath of 0.1 s (神)", { { 0.0, 1.710 }, { 1.810, 3 } }, 2,
          { { "神", 1.658, 2.058 }, { "灵", 2.058, 2.138 } },
          { { "神", 1.658, 2.058 }, { "灵", 2.058, 2.138 } }, 2, 4.0 },
        { "between two stretches, nearer the second (或)", { { 0.0, 1.526 }, { 1.754, 3 } }, 2,
          { { "或", 1.650, 1.810 }, { "者", 1.810, 2 } },
          { { "或", 1.650, 1.810 }, { "者", 1.810, 2 } }, 2, 4.0 },
        { "no length, sharing the next word (于水)", { { 0.0, 3 } }, 1,
          { { "决", 1.0, 1.338 }, { "于", 1.338, 1.338 }, { "水", 1.338, 1.578 } },
          { { "决", 1.0, 1.338 }, { "于", 1.338, 1.458 }, { "水", 1.458, 1.578 } }, 3, 4.0 },
        { "no length, sharing by characters (the splendid)", { { 0.0, 12 } }, 1,
          { { "the", 9.12, 9.12 }, { "splendid", 9.12, 9.68 } },
          { { "the", 9.12, 9.12 + 0.56 * 3 / 11 }, { "splendid", 9.12 + 0.56 * 3 / 11, 9.68 } }, 2, 12.0 },
        { "no length, a gap after it (此)", { { 0.0, 3 } }, 1,
          { { "在", 1.0, 1.57 }, { "此", 1.57, 1.57 }, { "讨", 1.65, 1.9 } },
          { { "在", 1.0, 1.57 }, { "此", 1.57, 1.65 }, { "讨", 1.65, 1.9 } }, 3, 4.0 },
        { "no length at the chunk's end", { { 0.0, 2 } }, 1,
          { { "好", 1.5, 2.0 }, { "的", 2.0, 2.0 } },
          { { "好", 1.5, 1.75 }, { "的", 1.75, 2.0 } }, 2, 2.0 },
    };
    int bad = 0;
    for (size_t c = 0; c < sizeof cases / sizeof cases[0]; c++) {
        const fit_case *f = &cases[c];
        pk_qwen_word w[3];
        memset(w, 0, sizeof w);
        for (size_t i = 0; i < f->n; i++)
            w[i].text = f->in[i].text, w[i].start = f->in[i].start, w[i].end = f->in[i].end;
        qw_fit_words(w, f->n, f->sp, f->ns, f->len);
        for (size_t i = 0; i < f->n; i++)
            if (fabs(w[i].start - f->want[i].start) > 1e-9 || fabs(w[i].end - f->want[i].end) > 1e-9) {
                printf("  fit, %s: %s %.3f-%.3f, not %.3f-%.3f\n", f->what, w[i].text, w[i].start, w[i].end,
                       f->want[i].start, f->want[i].end);
                bad = 1;
            }
    }
    printf("word times fitted: %s\n", bad ? "DIFFER" : "every case as written");
    return bad;
}

/* ---------------------------------------------------------------- tiny --- */

static uint64_t rng_state = 20261105;
static uint32_t rng(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 16);
}

/* Lengths around every edge: a hop, half a second, a chunk, a window */
static const size_t lengths[] = { 0, 1, 159, 160, 161, 7999, 8000, 8001, 15999, 16000, 16001, 16160,
                                  32000, 48000, 130000, 160000 };

static void engine(const pk_model *m, const pk_model *fm) {
    pk_qwen *q = pk_qwen_new(m, 2), *f = fm ? pk_qwen_new(fm, 2) : NULL;
    if (!q || (fm && !f))
        exit(2);
    float *x = malloc(160001 * sizeof *x);
    for (int kind = 0; kind < 3; kind++) {
        for (size_t i = 0; i <= 160000; i++)
            x[i] = kind == 0 ? ((float)(rng() % 2001) - 1000) / 1000
                 : kind == 1 ? (i % 97 ? 0.0f : NAN)
                 : (i % 2 ? 1e30f : -1e30f);
        for (size_t l = 0; l < sizeof lengths / sizeof lengths[0]; l++) {
            pk_qwen_opts o;
            pk_qwen_defaults(&o);
            o.max_new = l % 2 ? 3 : 40;
            o.language = l % 3 ? NULL : "Chinese";
            o.context = l % 4 ? NULL : "hello 世界 \xff\xfe";
            const uint32_t *ids;
            const long got = pk_qwen_run(q, x, lengths[l], &o, &ids);
            if (got < 0) {
                printf("engine: no tokens at %zu samples\n", lengths[l]);
                failures++;
                continue;
            }
            char raw[1024], text[1024], lang[64];
            pk_qwen_decode(m, ids, (size_t)got, raw, sizeof raw);
            pk_qwen_decode(m, ids, (size_t)got, raw, 3);
            pk_qwen_decode(m, ids, (size_t)got, raw, sizeof raw);
            if (pk_qwen_parse(raw, l % 3 == 0, lang, sizeof lang, text, sizeof text))
                exit(2);
            if (f) {
                const pk_qwen_word *w;
                const char *say = l % 2 ? "hello hello world 你好 it's" : "";
                const long nw = pk_qwen_align(f, x, lengths[l], say, &w);
                if (nw < 0)
                    failures++;
                for (long i = 0; i + 1 < nw; i++)
                    if (w[i].end < w[i].start || w[i + 1].start < w[i].end - 1e-6) {
                        printf("engine: times go backward\n");
                        failures++;
                    }
                for (long i = 0; i < nw; i++)   /* the words' marks: in the text, in order */
                    if (w[i].to > strlen(say) || w[i].from >= w[i].to || (i && w[i].from < w[i - 1].to)
                        || strncmp(w[i].text, say + w[i].from, w[i].to - w[i].from)) {
                        printf("engine: word %ld's bytes are not the text's\n", i);
                        failures++;
                    }
                /* fitted to stretches around the random times: still in order, in the chunk */
                const double len = (double)lengths[l] / 16000;
                const qw_span sp[3] = { { 0, len / 4 }, { len / 3, len / 2 }, { 0.9 * len, len } };
                pk_qwen_word fw[16];
                const long k = nw < 16 ? nw : 16;
                memcpy(fw, w, (size_t)(k > 0 ? k : 0) * sizeof *fw);
                qw_fit_words(fw, (size_t)(k > 0 ? k : 0), sp, 3, len);
                for (long i = 0; i < k; i++)
                    if (fw[i].end < fw[i].start || (i && fw[i].start < fw[i - 1].end - 1e-9)) {
                        printf("engine: fitted times go backward\n");
                        failures++;
                    }
            }
        }
    }
    free(x);
    pk_qwen_free(q);
    pk_qwen_free(f);
}

/* The text layer, on its own: a table of what Python does */
/* The recognizer in pk_asr, as a caller has it: a chunk's text is the
 * engine's own for the same samples (pk_qwen_run, then the cleaning), its
 * tokens' pieces end to end are that text, and with the aligner every word
 * has a time inside the chunk and no word starts before the one before it. */
typedef struct {
    long n_toks;
    char language[16];
} as_chunk;

static int chunk_seen(void *arg, const pk_chunk_out *c) {
    as_chunk *g = arg;
    g->n_toks = c->heard.n_toks;
    if (c->heard.language)
        snprintf(g->language, sizeof g->language, "%s", c->heard.language);
    return 0;
}

static void hosted(const pk_model *m, const pk_model *fm) {
    pk_model_caps cm, cf;
    pk_model_caps_get(m, &cm);
    pk_model_caps_get(fm, &cf);
    pk_asr *a = pk_asr_new(m, 2);
    pk_qwen *q = pk_qwen_new(m, 2);
    char err[256];
    if (!a || !q)
        exit(2);
    if (pk_asr_new(fm, 1) || cm.task != PK_TASK_ASR || cm.word_times != 2 || !cm.takes_context
        || cf.task != PK_TASK_ALIGN || !pk_asr_use_aligner(a, m, err, sizeof err) || pk_asr_has_aligner(a)
        || pk_asr_use_aligner(a, fm, err, sizeof err) || !pk_asr_has_aligner(a)) {
        printf("hosted: the models' tasks or the aligner's taking: wrong\n");
        failures++;
    }
    float *x = malloc(160000 * sizeof *x);
    int said = 0, runs = 0, told = 0;
    for (int kind = 0; kind < 4; kind++) {
        const size_t n = 16000 * (size_t)(2 + 2 * kind);
        for (size_t i = 0; i < n; i++)      /* noise in bursts, for Silero's random weights to call speech or not */
            x[i] = (i / 4000 + kind) % 3 ? ((float)(rng() % 2001) - 1000) / (kind % 2 ? 1000 : 4000) : 0.0f;
        const pk_ask ask = { kind == 1 ? "zh" : NULL, kind == 2 ? "hello 世界" : NULL, PK_STYLE_DEFAULT };
        pk_heard h;
        const long nt = pk_asr_run(a, x, n, &ask, &h);
        runs++;
        if (nt < 0) {
            printf("hosted: run %d failed\n", kind);
            failures++;
            continue;
        }
        if (!nt)
            continue;
        said++;
        if (kind == 1 && (!h.language || strcmp(h.language, "zh"))) {
            printf("hosted: run %d's language is not the one asked\n", kind);
            failures++;
        }
        pk_qwen_opts o;
        pk_qwen_defaults(&o);
        o.language = kind == 1 ? "Chinese" : NULL;
        o.context = ask.context;
        const uint32_t *ids;
        const long got = pk_qwen_run(q, x, n, &o, &ids);
        char raw[4096], text[4096], lang[64], own[4096];
        size_t at = 0;
        if (got < 0 || pk_qwen_decode(m, ids, (size_t)got, raw, sizeof raw) >= sizeof raw
            || pk_qwen_parse(raw, kind == 1, lang, sizeof lang, text, sizeof text) || strcmp(text, h.text)) {
            printf("hosted: run %d's text is not the engine's\n", kind);
            failures++;
        }
        for (long i = 0; i < h.n_toks; i++) {
            size_t len;
            const char *piece = pk_piece(m, h.toks[i].id, &len);
            if (at + len < sizeof own)
                memcpy(own + at, piece, len);
            at += len;
        }
        if (at != h.text_len || memcmp(own, h.text, at < sizeof own ? at : 0)) {
            printf("hosted: run %d's tokens do not spell its text\n", kind);
            failures++;
        }
        int32_t before = 0;
        long toks = 0;
        for (long i = 0; i < h.n_words; i++) {
            const pk_word *w = &h.words[i];
            if (w->start < before || w->end < w->start || w->end > (int32_t)n + 160 || w->tok != toks || w->ntok < 1) {
                printf("hosted: run %d's word %ld: [%d, %d) after %d, tokens %d + %d\n", kind, i, (int)w->start,
                       (int)w->end, (int)before, (int)w->tok, (int)w->ntok);
                failures++;
                break;
            }
            before = w->start;
            toks += w->ntok;
        }
        if (toks != h.n_toks && h.n_words) {
            printf("hosted: run %d's words hold %ld of %ld tokens\n", kind, toks, h.n_toks);
            failures++;
        }
        /* the same stretch as a chunk of a recording: the same tokens, and
         * the language the run said */
        char said_in[16] = "";
        if (h.language)
            snprintf(said_in, sizeof said_in, "%s", h.language);
        told += kind != 1 && said_in[0];
        const long want = h.n_toks;
        const pk_audio au = pk_audio_floats(x, n);
        const pk_seg whole = { 0, (int64_t)n };
        as_chunk ch = { -1, "" };
        if (pk_asr_run_chunks(a, &au, &whole, 1, &ask, chunk_seen, &ch) || ch.n_toks != want
            || strcmp(ch.language, said_in)) {
            printf("hosted: run %d as a chunk: %ld tokens in \"%s\", the run's %ld in \"%s\"\n", kind,
                   ch.n_toks, ch.language, want, said_in);
            failures++;
        }
    }
    printf("hosted in pk_asr: %d of %d stretches said something, each the engine's text; %d said their language "
           "unasked, a chunk's as a run's\n",
           said, runs, told);
    free(x);
    pk_qwen_free(q);
    pk_asr_free(a);
}

typedef struct {
    long n_toks, n_words;
    pk_tok *toks;
    pk_word *words;
    char *text;
    char language[32];
    int has_lang;
} batch_snap;

static void snap_free(batch_snap *s) {
    free(s->toks);
    free(s->words);
    free(s->text);
    memset(s, 0, sizeof *s);
}

static void snap_copy(batch_snap *dst, const pk_heard *h) {
    memset(dst, 0, sizeof *dst);
    dst->n_toks = h->n_toks;
    dst->n_words = h->n_words;
    if (h->n_toks > 0) {
        dst->toks = malloc((size_t)h->n_toks * sizeof *dst->toks);
        if (!dst->toks)
            exit(2);
        memcpy(dst->toks, h->toks, (size_t)h->n_toks * sizeof *dst->toks);
    }
    if (h->n_words > 0) {
        dst->words = malloc((size_t)h->n_words * sizeof *dst->words);
        if (!dst->words)
            exit(2);
        memcpy(dst->words, h->words, (size_t)h->n_words * sizeof *dst->words);
    }
    dst->text = malloc(h->text_len + 1);
    if (!dst->text)
        exit(2);
    if (h->text_len)
        memcpy(dst->text, h->text, h->text_len);
    dst->text[h->text_len] = 0;
    if (h->language) {
        dst->has_lang = 1;
        snprintf(dst->language, sizeof dst->language, "%s", h->language);
    }
}

static int snap_equal(const char *tag, size_t idx, const batch_snap *got, const batch_snap *want) {
    if (got->n_toks != want->n_toks || got->n_words != want->n_words || got->has_lang != want->has_lang
        || (got->has_lang && strcmp(got->language, want->language)) || strcmp(got->text, want->text)) {
        printf("batched (%s) chunk %zu: toks %ld/%ld words %ld/%ld lang %d(%s)/%d(%s)\n", tag, idx,
               got->n_toks, want->n_toks, got->n_words, want->n_words, got->has_lang, got->language,
               want->has_lang, want->language);
        return 0;
    }
    for (long i = 0; i < want->n_toks; i++)
        if (got->toks[i].id != want->toks[i].id || got->toks[i].start != want->toks[i].start
            || got->toks[i].end != want->toks[i].end) {
            printf("batched (%s) chunk %zu tok %ld: (%d,%d,%d) != (%d,%d,%d)\n", tag, idx, i,
                   (int)got->toks[i].id, (int)got->toks[i].start, (int)got->toks[i].end,
                   (int)want->toks[i].id, (int)want->toks[i].start, (int)want->toks[i].end);
            return 0;
        }
    for (long i = 0; i < want->n_words; i++)
        if (got->words[i].text != want->words[i].text || got->words[i].len != want->words[i].len
            || got->words[i].start != want->words[i].start || got->words[i].end != want->words[i].end
            || got->words[i].said != want->words[i].said || got->words[i].tok != want->words[i].tok
            || got->words[i].ntok != want->words[i].ntok) {
            printf("batched (%s) chunk %zu word %ld differs\n", tag, idx, i);
            return 0;
        }
    return 1;
}

typedef struct {
    batch_snap chunks[6];
    size_t count;
    int stop_at;
    int order_bad;
} batch_col;

static int batch_seen(void *arg, const pk_chunk_out *c) {
    batch_col *col = arg;
    if (c->i != col->count || col->count >= 6) {
        col->order_bad = 1;
        return 1;
    }
    snap_copy(&col->chunks[col->count], &c->heard);
    col->count++;
    if (col->stop_at >= 0 && (int)c->i == col->stop_at)
        return 1;
    return 0;
}

static void batched(const pk_model *m, const pk_model *fm) {
    static const pk_seg segs[6] = {
        { 0, 48000 },       /* 3.0 s */
        { 48000, 80000 },   /* 2.0 s pure silence */
        { 80000, 160000 },  /* 5.0 s */
        { 160000, 184000 }, /* 1.5 s */
        { 184000, 248000 }, /* 4.0 s */
        { 248000, 256000 }, /* 0.5 s */
    };
    const size_t total = 256000;
    float *x = calloc(total, sizeof *x);
    if (!x)
        exit(2);
    for (size_t c = 0; c < 6; c++) {
        if (c == 1)
            continue;
        for (int64_t i = segs[c].start; i < segs[c].end; i++)
            x[i] = ((size_t)(i - segs[c].start) / 4000 + c) % 3
                 ? ((float)(rng() % 2001) - 1000) / (c % 2 ? 1000 : 3000) : 0.0f;
    }
    pk_asr *ref = pk_asr_new(m, 2), *a = pk_asr_new(m, 8);
    if (!ref || !a)
        exit(2);
    const pk_audio au = pk_audio_floats(x, total);
    const int n_passes = fm ? 3 : 1;
    for (int pass = 0; pass < n_passes; pass++) {
        char err[256];
        if (pass == 1 && (pk_asr_use_aligner(ref, fm, err, sizeof err) || pk_asr_use_aligner(a, fm, err, sizeof err)))
            exit(2);
        const pk_ask ask = pass == 0 ? (pk_ask){ NULL, "hello 世界", PK_STYLE_DEFAULT }
                         : pass == 1 ? (pk_ask){ NULL, NULL, PK_STYLE_DEFAULT }
                                     : (pk_ask){ "zh", "context", PK_STYLE_DEFAULT };
        const char *tag = pass == 0 ? "no-align" : pass == 1 ? "align-auto" : "align-zh";
        batch_snap want[6];
        memset(want, 0, sizeof want);
        for (size_t i = 0; i < 6; i++) {
            pk_heard h;
            const size_t cn = (size_t)(segs[i].end - segs[i].start);
            if (pk_asr_run(ref, x + segs[i].start, cn, &ask, &h) < 0)
                exit(2);
            snap_copy(&want[i], &h);
        }
        batch_col col;
        memset(&col, 0, sizeof col);
        col.stop_at = -1;
        const int rc = pk_asr_run_chunks(a, &au, segs, 6, &ask, batch_seen, &col);
        if (rc != 0 || col.order_bad || col.count != 6) {
            printf("batched (%s): rc=%d order_bad=%d count=%zu\n", tag, rc, col.order_bad, col.count);
            failures++;
        } else {
            for (size_t i = 0; i < 6; i++)
                if (!snap_equal(tag, i, &col.chunks[i], &want[i]))
                    failures++;
        }
        for (size_t i = 0; i < col.count; i++)
            snap_free(&col.chunks[i]);
        if (pass == n_passes - 1) {
            /* Early stop at chunk 2, then reuse the same transcriber and its slots. */
            memset(&col, 0, sizeof col);
            col.stop_at = 2;
            const int src = pk_asr_run_chunks(a, &au, segs, 6, &ask, batch_seen, &col);
            if (src != 1 || col.order_bad || col.count != 3) {
                printf("batched (stop): rc=%d order_bad=%d count=%zu\n", src, col.order_bad, col.count);
                failures++;
            } else {
                for (size_t i = 0; i < 3; i++)
                    if (!snap_equal("stop", i, &col.chunks[i], &want[i]))
                        failures++;
            }
            for (size_t i = 0; i < col.count; i++)
                snap_free(&col.chunks[i]);
            memset(&col, 0, sizeof col);
            col.stop_at = -1;
            const int rrc = pk_asr_run_chunks(a, &au, segs, 6, &ask, batch_seen, &col);
            if (rrc != 0 || col.order_bad || col.count != 6) {
                printf("batched (reuse): rc=%d order_bad=%d count=%zu\n", rrc, col.order_bad, col.count);
                failures++;
            } else {
                for (size_t i = 0; i < 6; i++)
                    if (!snap_equal("reuse", i, &col.chunks[i], &want[i]))
                        failures++;
            }
            for (size_t i = 0; i < col.count; i++)
                snap_free(&col.chunks[i]);
        }
        for (size_t i = 0; i < 6; i++)
            snap_free(&want[i]);
    }
    pk_asr_free(a);
    pk_asr_free(ref);

    /* Direct slot KV-cache growth test (max_new > QW_SLOT_HEADROOM = 192) on
     * three unequal non-16-aligned prompts (two staying active across growth
     * at different steps, one finishing early), bit-exact to qw_generate. */
    pk_qwen *q = pk_qwen_new(m, 4);
    if (!q)
        exit(2);
    if (qw_mel(q, x, 32000) || qw_encode(q))
        exit(2);
    const size_t plens[3] = { 15, 23, 17 };
    uint32_t prompts[3][23];
    for (int s = 0; s < 3; s++) {
        for (size_t i = 0; i < plens[s]; i++) {
            uint32_t id = (uint32_t)((i * 7 + (size_t)(s == 1 ? 13 : 0) + 3) % q->w->V);
            if (id == q->w->audio_pad || id == q->w->eos0 || id == q->w->eos1)
                id = (id + 5) % q->w->V;
            prompts[s][i] = id;
        }
        if (q->A > 0)
            prompts[s][2] = q->w->audio_pad;
    }
    const size_t max_new = 240;
    uint32_t ref_ids[3][240];
    size_t ref_n[3] = { 0, 0, 0 };
    for (int s = 0; s < 3; s++) {
        const long got = qw_generate(q, prompts[s], plens[s], max_new);
        if (got < 0)
            exit(2);
        ref_n[s] = (size_t)got;
        memcpy(ref_ids[s], q->ids, ref_n[s] * sizeof(uint32_t));
    }
    qw_slot slots[3];
    memset(slots, 0, sizeof slots);
    size_t cap0[3];
    for (int s = 0; s < 3; s++) {
        if (qw_slot_prefill(q, &slots[s], prompts[s], plens[s], max_new))
            exit(2);
        cap0[s] = slots[s].cache_cap;
    }
    while (slots[0].active || slots[1].active || slots[2].active) {
        qw_slot *act[3];
        uint32_t nact = 0;
        for (int s = 0; s < 3; s++)
            if (slots[s].active)
                act[nact++] = &slots[s];
        if (qw_slots_step(q, act, nact))
            exit(2);
    }
    int grown = 0;
    for (int s = 0; s < 3; s++) {
        if (slots[s].cache_cap > cap0[s])
            grown++;
        if (slots[s].n_ids != ref_n[s]
            || (ref_n[s] && memcmp(slots[s].ids, ref_ids[s], ref_n[s] * sizeof(uint32_t)))) {
            printf("batched (kv-grow) slot %d: %zu tokens != %zu ref\n", s, slots[s].n_ids, ref_n[s]);
            failures++;
        }
        qw_slot_free(&slots[s]);
    }
    if (grown < 1) {
        printf("batched (kv-grow): expected KV growth on at least one slot\n");
        failures++;
    }
    printf("batched (%s): 6 chunks x %d passes + stop/reuse matched pk_asr_run; kv slots %zu,%zu,%zu tok (%d grew)\n",
           fm ? "asr+fa" : "mix", n_passes, ref_n[0], ref_n[1], ref_n[2], grown);
    pk_qwen_free(q);
    free(x);
}

static void text_checks(void) {
    static const struct { const char *in, *lang, *text; int forced; } cases[] = {
        { "language Chinese<asr_text>甚至出现。", "Chinese", "甚至出现。", 0 },
        { "  language English<asr_text>  Hello there.  ", "English", "Hello there.", 0 },
        { "language None<asr_text>", "", "", 0 },
        { "no tag at all", "", "no tag at all", 0 },
        { "forced text<asr_text>x", "", "x", 1 },
        { "", "", "", 0 },
    };
    for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
        char lang[64], text[256];
        if (pk_qwen_parse(cases[i].in, cases[i].forced, lang, sizeof lang, text, sizeof text))
            exit(2);
        if (strcmp(lang, cases[i].lang) || strcmp(text, cases[i].text)) {
            printf("parse %zu: [%s] [%s]\n", i, lang, text);
            failures++;
        }
    }
    /* a character over 20 times is one; a pattern 20 times or more is one */
    char in[512] = "ab", lang[8], text[512];
    for (int i = 0; i < 30; i++)
        strcat(in, "x");
    strcat(in, "cd");
    for (int i = 0; i < 25; i++)
        strcat(in, "好的");
    strcat(in, "end");
    if (pk_qwen_parse(in, 1, lang, sizeof lang, text, sizeof text) || strcmp(text, "abxcd好的end")) {
        printf("repetitions: [%s]\n", text);
        failures++;
    }
    double t[] = { 100, 200, 50, 300, 400, 10, 20, 30, 500 };
    double want[] = { 100, 200, 200, 300, 400, 420, 440, 480, 500 };
    (void)want;
    if (qw_fix_times(t, 9))
        exit(2);
    for (int i = 0; i < 8; i++)
        if (t[i] > t[i + 1]) {
            printf("fix_times: %d goes backward\n", i);
            failures++;
        }
}

/* The file changed under the loader: truncated at every table, and random bits
 * flipped before the tensor data. Each must be refused, or load and run. */
static void corrupt(const char *path, const char *fa) {
    FILE *fp = fopen(path, "rb");
    if (!fp)
        exit(2);
    fseek(fp, 0, SEEK_END);
    const size_t size = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    unsigned char *b = malloc(size), *c = malloc(size);
    if (!b || !c || fread(b, 1, size, fp) != size)
        exit(2);
    fclose(fp);
    (void)fa;
    char err[256];
    pk_model *m0 = pk_model_from_bytes(b, size, err, sizeof err);
    if (!m0) {
        printf("corrupt: the good file was refused: %s\n", err);
        failures++;
        return;
    }
    pk_model_free(m0);
    pk_header h;
    memcpy(&h, b, sizeof h);
    /* The rules a "qwen3-asr" file is held to by name (core/model.c):
     * tok.merges is PK_U32 and nothing else is; the file says the release
     * that reads it, and what a catalog names it by. */
    pk_tensor *d = (pk_tensor *)(void *)(c + h.tensors_off);
    unsigned char *meta = c + h.meta_off, *min = NULL;
    uint32_t merges = h.n_tensors, floats = h.n_tensors;
    memcpy(c, b, size);
    for (uint32_t i = 0; i < h.n_tensors; i++) {
        if (!strcmp(d[i].name, "tok.merges"))
            merges = i;
        else if (d[i].type == PK_F32 && floats == h.n_tensors)
            floats = i;
    }
    for (size_t at = 0; at + 11 < h.meta_size; at++)
        if (!memcmp(meta + at, "pktito_min", 11))
            min = meta + at;
    if (merges == h.n_tensors || floats == h.n_tensors || !min) {
        printf("corrupt: %s has no tok.merges, no float32 tensor or no pktito_min\n", path);
        failures++;
        return;
    }
#define REFUSED(what, edit) do { \
        memcpy(c, b, size); \
        edit; \
        if ((m0 = pk_model_from_bytes(c, size, err, sizeof err))) { \
            printf("corrupt: %s loaded\n", what); \
            failures++; \
            pk_model_free(m0); \
        } \
    } while (0)
    REFUSED("merges typed int32, a Cohere file's type", d[merges].type = PK_I32);
    REFUSED("merges typed float32", d[merges].type = PK_F32);
    REFUSED("floats typed uint32", d[floats].type = PK_U32);
    REFUSED("a file that does not say its pktito_min", min[9] = 'x');
    REFUSED("a file for a later libpiquito", min[11] = '9');   /* 9.9.9 */
    REFUSED("a pktito_min that is no version", min[11] = 'v');
#undef REFUSED
    long loaded = 0, refused = 0;
    for (size_t cut = 0; cut < size; cut += cut < 4096 ? 251 : 65537)
        if ((m0 = pk_model_from_bytes(b, cut, err, sizeof err))) {
            printf("corrupt: a file cut at %zu loaded\n", cut);
            failures++;
            pk_model_free(m0);
        }
    for (int t = 0; t < 4000; t++) {
        memcpy(c, b, size);
        for (int k = 0; k < 1; k++)
            c[rng() % h.data_off] ^= (unsigned char)(1u << (rng() % 8));
        pk_model *m = pk_model_from_bytes(c, size, err, sizeof err);
        if (m) {
            loaded++;
            if (t % 40 == 0) {
                pk_qwen *q = pk_qwen_new(m, 1);
                if (q) {
                    static float x[16000];
                    pk_qwen_opts o;
                    pk_qwen_defaults(&o);
                    o.max_new = 2;
                    if (!pk_qwen_is_aligner(m))
                        pk_qwen_run(q, x, sizeof x / sizeof x[0], &o, NULL);
                    pk_qwen_free(q);
                }
            }
            pk_model_free(m);
        } else {
            refused++;
        }
    }
    printf("corrupt %s: %ld loaded, %ld refused of 4000 flips\n", path, loaded, refused);
    free(b);
    free(c);
}

/* Each line of stdin, its \\n and \\r spelt so, as ids; words split for the
 * aligner after a tab */
static int encode_lines(const char *path) {
    char err[256], line[8192];
    pk_model *m = pk_model_load(path, err, sizeof err);
    if (!m) {
        fprintf(stderr, "%s\n", err);
        return 2;
    }
    pk_qwen *q = pk_qwen_new(m, 1);
    uint32_t ids[8192];
    while (fgets(line, sizeof line, stdin)) {
        size_t n = strcspn(line, "\n"), o = 0;
        for (size_t i = 0; i < n; i++) {
            if (line[i] == '\\' && i + 1 < n && (line[i + 1] == 'n' || line[i + 1] == 'r')) {
                line[o++] = line[i + 1] == 'n' ? '\n' : '\r';
                i++;
            } else {
                line[o++] = line[i];
            }
        }
        line[o] = 0;
        const size_t c = qw_encode_text(q, line, o, ids, 8192);
        for (size_t i = 0; i < c && i < 8192; i++)
            printf("%s%u", i ? " " : "", ids[i]);
        char words[8192];
        size_t bytes;
        const size_t nw = qw_split_words(line, words, sizeof words, &bytes, NULL);
        printf("\t");
        const char *w = words;
        for (size_t i = 0; i < nw; i++) {
            printf("%s%s", i ? "|" : "", w);
            w += strlen(w) + 1;
        }
        printf("\n");
    }
    pk_qwen_free(q);
    pk_model_free(m);
    return 0;
}

int main(int argc, char **argv) {
    if (argc > 2 && !strcmp(argv[1], "-e"))
        return encode_lines(argv[2]);
    if (argc > 3 && !strcmp(argv[1], "-t")) {
        char err[256];
        pk_model *m = pk_model_load(argv[2], err, sizeof err);
        pk_model *f = m ? pk_model_load(argv[3], err, sizeof err) : NULL;
        if (!f) {
            fprintf(stderr, "%s\n", err);
            return 2;
        }
        pk_model_info mi;
        pk_model_describe(m, &mi);
        /* both files carry Silero's VAD, as the real ones are converted
         * with it, so that piquito-c can cut a recording at its pauses */
        pk_vad *vm = pk_vad_new(m), *vf = pk_vad_new(f);
        if (!pk_model_is_qwen(m) || pk_model_is_qwen(NULL) || !pk_qwen_is_aligner(f) || !vm || !vf) {
            printf("the arch's seams: wrong\n");
            failures++;
        }
        pk_vad_free(vm);
        pk_vad_free(vf);
        text_checks();
        engine(m, f);
        hosted(m, f);
        batched(m, f);
        /* A layer of both types runs, and in bounds. This does not hold the products
         * right: an activation left unquantized here reads the last product's, valid
         * memory and no crash, and these random weights have no right answer. */
        if (argc > 4) {
            pk_model *mix = pk_model_load(argv[4], err, sizeof err);
            if (!mix) {
                fprintf(stderr, "%s\n", err);
                return 2;
            }
            engine(mix, NULL);
            batched(mix, NULL);
            pk_model_free(mix);
            corrupt(argv[4], argv[3]);
            printf("mixed float32 and int8 in one layer: ran in bounds\n");
        }
        corrupt(argv[2], argv[3]);
        corrupt(argv[3], argv[3]);
        pk_model_free(m);
        pk_model_free(f);
        printf(failures ? "FAILED\n" : "ok\n");
        return failures ? 1 : 0;
    }
    if (argc > 1 && !strcmp(argv[1], "-m"))
        return math_check() | spans_check() | fit_check();
    if (argc < 3) {
        fprintf(stderr, "usage: %s asr.pkf golden-dir [aligner.pkf]\n", argv[0]);
        return 2;
    }
    char err[256];
    pk_model *m = pk_model_load(argv[1], err, sizeof err);
    if (!m) {
        fprintf(stderr, "%s\n", err);
        return 2;
    }
    pk_qwen *q = pk_qwen_new(m, 0);
    size_t b;
    const char *dir = argv[2];
    float *x = slurp(dir, "samples.f32", &b);
    const size_t n = b / 4;
    float *gmel = slurp(dir, "mel.f32", &b);
    const size_t gmel_n = b / 4;
    float *gaud = slurp(dir, "audio.f32", &b);
    const size_t gaud_n = b / 4;
    uint32_t *gpr = slurp(dir, "prompt.u32", &b);
    const size_t gpr_n = b / 4;
    uint32_t *gids = slurp(dir, "ids.u32", &b);
    const size_t gids_n = b / 4;
    float *glog = slurp(dir, "logits0.f32", &b);
    const size_t glog_n = b / 4;
    if (!x || !gmel || !gaud || !gpr || !gids || !glog) {
        fprintf(stderr, "%s: a golden file is missing\n", dir);
        return 2;
    }
    printf("%s: %.2f s\n", pk_model_name(m), (double)n / 16000);

    if (qw_mel(q, x, n))
        return 2;
    if (gmel_n != (size_t)q->T * m->n_mels) {
        printf("  mel: %u frames, transformers' %zu\n", q->T, gmel_n / m->n_mels);
        failures++;
    } else {
        compare("features", q->mel, gmel, gmel_n);
    }
    if (qw_encode(q))
        return 2;
    if (gaud_n != (size_t)q->A * q->w->enc_out) {
        printf("  audio: %u tokens of %u, transformers' %zu values\n", q->A, q->w->enc_out, gaud_n);
        failures++;
    } else {
        compare("encoder", q->audio, gaud, gaud_n);
    }
    /* the golden's own prompt, the one logit vector, then the whole run */
    if (qw_generate(q, gpr, gpr_n, 1) < 0)
        return 2;
    compare("first logits", q->logits, glog, glog_n < q->w->V ? glog_n : q->w->V);
    uint32_t top = q->ids[0], gtop = 0;
    for (size_t i = 1; i < glog_n; i++)
        if (glog[i] > glog[gtop])
            gtop = (uint32_t)i;
    printf("  %-14s %u, transformers' %u\n", "first token", top, gtop);

    pk_qwen_opts o;
    pk_qwen_defaults(&o);
    const uint32_t *ids;
    double t0 = pk_os_now();
    long got = pk_qwen_run(q, x, n, &o, &ids);
    double dt = pk_os_now() - t0;
    if (got < 0)
        return 2;
    ids_equal("prompt", q->prompt, gpr_n, gpr, gpr_n);
    ids_equal("tokens", ids, (size_t)got, gids, gids_n);
    size_t rawn = pk_qwen_decode(m, ids, (size_t)got, NULL, 0) + 1;
    char *raw = malloc(rawn), *text = malloc(rawn), lang[64];
    pk_qwen_decode(m, ids, (size_t)got, raw, rawn);
    pk_qwen_parse(raw, 0, lang, sizeof lang, text, rawn);
    printf("  %s: %s\n  %.2f s, %.1f x real time\n", lang, text, dt, (double)n / 16000 / dt);

    if (argc > 3) {
        pk_model *fm = pk_model_load(argv[3], err, sizeof err);
        if (!fm) {
            fprintf(stderr, "%s\n", err);
            return 2;
        }
        pk_qwen *f = pk_qwen_new(fm, 0);
        float *gfa = slurp(dir, "fa.audio.f32", &b);
        const size_t gfa_n = b / 4;
        uint32_t *gfp = slurp(dir, "fa.prompt.u32", &b);
        const size_t gfp_n = b / 4;
        uint32_t *gfr = slurp(dir, "fa.pred.u32", &b);
        const pk_qwen_word *w;
        printf("%s\n", pk_model_name(fm));
        t0 = pk_os_now();
        long nw = pk_qwen_align(f, x, n, text, &w);
        dt = pk_os_now() - t0;
        if (nw < 0)
            return 2;
        if (gfa && gfa_n == (size_t)f->A * f->w->enc_out)
            compare("encoder", f->audio, gfa, gfa_n);
        ids_equal("prompt", f->prompt, gfp_n, gfp, gfp_n);
        const uint32_t *pred = f->ids;
        size_t k = 0, same = 0, ts = 0, worst = 0;
        for (size_t i = 0; i < gfp_n; i++)
            if (gfp[i] == f->w->timestamp) {
                ts++;
                same += pred[k] == gfr[i];
                const size_t d = pred[k] > gfr[i] ? pred[k] - gfr[i] : gfr[i] - pred[k];
                worst = d > worst ? d : worst;
                k++;
            }
        printf("  %-14s %zu of %zu the same; the worst %zu classes (%zu ms) off\n", "timestamps", same, ts, worst,
               worst * f->w->timestamp_ms);
        for (long i = 0; i < nw && i < 16; i++)
            printf("  %s[%.2f-%.2f]", w[i].text, w[i].start, w[i].end);
        printf("\n  %.2f s, %.1f x real time\n", dt, (double)n / 16000 / dt);
    }
    printf(failures ? "FAILED\n" : "ok\n");
    return failures ? 1 : 0;
}
