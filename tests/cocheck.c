/* A Cohere Transcribe 2 file against another run of the model, a recording
 * at a time: what tools/cohere_quantcheck.py reads (docs/COHERE.md).
 *
 *   cocheck MODEL.pkf < manifest > results
 *
 * A manifest line is a 16 kHz mono WAV of 35 s at most, a language's code
 * ("-" for the model to tell it) and the reference's tokens for it,
 * tab-separated, the tokens with spaces between them. A result line is the
 * WAV, the tokens this file writes for it, their text, and for the reference's tokens
 * and the end token after them the log probability this file gives them
 * and how many of them it would not have written, how many there are, the
 * seconds the transcription took, and the reference's tokens' words, each
 * first:count:start:end, tokens and 10 ms frames.
 *
 *   cocheck MODEL.pkf --labels < lines > words
 *
 * The text side of word times alone, with no audio: a line is a language's
 * code and a transcript's tokens, and its result each word the tokens make,
 * first:count:labels, the alignment head's labels with commas between
 * them (core/cohere_align.c, co_words).
 *
 *   cocheck MODEL.pkf --words < lines > words
 *
 * And what was heard of a transcript's tokens alone (pk_heard_of): a line
 * is the tokens, its result the words, each on from the one before with a
 * space, or with "+" where it is glued to it (pk_twords), and a word with
 * no text as "∅", so that a line of no words shows apart from one of an
 * empty word.
 */
#include "asr.h"
#include "cohere.h"
#include "os.h"
#include "piquito.h"
#include "wav.h"
#ifdef PK_ANE
#include "ane.h"
#endif
#ifdef PK_QNN
#include "qnn.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

double pk_os_now(void);

int main(int argc, char **argv) {
    char err[256];
    pk_os_stdio();      /* lines that end \n on Windows too, as tests/data/cocheck.words's */
    if (argc < 2) {
        fprintf(stderr, "usage: cocheck MODEL.pkf [THREADS] < manifest\n");
        return 2;
    }
    pk_model *m = pk_model_load(argv[1], err, sizeof err);
    if (!m || !pk_model_cohere(m)) {
        fprintf(stderr, "cocheck: %s: %s\n", argv[1], m ? "not a Cohere model" : err);
        return 1;
    }
    int labels = 0, words = 0, threads = 0, use_gpu = 0;
    const char *encoder = NULL;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--labels"))
            labels = 1;
        else if (!strcmp(argv[i], "--words"))
            words = 1;
        else if (!strcmp(argv[i], "--gpu"))
            use_gpu = 1;
        else if (!strcmp(argv[i], "--cpu"))
            use_gpu = 0;
        else if (!strcmp(argv[i], "--encoder") && i + 1 < argc)
            encoder = argv[++i];
        else
            threads = atoi(argv[i]);
    }
    pk_cohere *c = pk_cohere_new(m, threads);
    if (use_gpu) {
        pk_gpu_info gi;
        pk_cohere_set_gpu(c, PK_GPU_MODE_FORCE);
        if (!pk_cohere_gpu_open(c, &gi)) {
            fprintf(stderr, "cocheck: --gpu: %s\n", gi.reason[0] ? gi.reason : "no GPU available");
            return 1;
        }
    } else {
        pk_cohere_set_gpu(c, PK_GPU_MODE_OFF);
    }
#ifdef PK_ANE
    pk_ane *ane = NULL;
#endif
#ifdef PK_QNN
    pk_qnn *qnn = NULL;
#endif
    if (encoder) {
        const size_t elen = strlen(encoder);
        const int is_qnn = elen >= 4 && !strcmp(encoder + elen - 4, ".qnn");
        if (is_qnn) {
#ifdef PK_QNN
            if (!(qnn = pk_qnn_open(m, 0, encoder, err, sizeof err))) {
                fprintf(stderr, "cocheck: %s: %s\n", encoder, err);
                return 1;
            }
            pk_cohere_set_qnn(c, qnn);
#else
            fprintf(stderr, "cocheck: %s: built without QNN=1\n", encoder);
            return 1;
#endif
        } else {
#ifdef PK_ANE
            if (!(ane = pk_ane_open(encoder, m, err, sizeof err))) {
                fprintf(stderr, "cocheck: %s: %s\n", encoder, err);
                return 1;
            }
            pk_cohere_set_ane(c, ane);
#else
            fprintf(stderr, "cocheck: %s: built without ANE=1\n", encoder);
            return 1;
#endif
        }
    }
    static char line[1 << 16];
    static float x[35 * 16000 + 1];
    static uint32_t ref[4096];
    while (words && fgets(line, sizeof line, stdin)) {
        static pk_ftok ft[4096];
        static pk_tword tw[4096];
        static char texts[1 << 16];
        static pk_hbuf hb;
        pk_heard h;
        long n = 0;
        for (char *t = strtok(line, " \t\n"); t && n < 4096; t = strtok(NULL, " \t\n"), n++)
            ft[n] = (pk_ftok){ (int32_t)strtol(t, NULL, 10), (int32_t)n, 1 };
        if (pk_heard_of(m, NULL, ft, n, NULL, &hb, &h) || pk_twords(&h, 0, 16000, texts, sizeof texts, tw) > sizeof texts) {
            fprintf(stderr, "cocheck: out of memory, or a line too long\n");
            return 1;
        }
        for (long i = 0; i < h.n_words; i++)
            printf("%s%s", !i ? "" : tw[i].glued ? "+" : " ", tw[i].text[0] ? tw[i].text : "∅");
        printf("\n");
    }
    while (labels && fgets(line, sizeof line, stdin)) {
        char *lang = strtok(line, "\t\n"), *ids = strtok(NULL, "\t\n");
        size_t nref = 0;
        for (char *t = ids ? strtok(ids, " ") : NULL; t && nref < 4096; t = strtok(NULL, " "))
            ref[nref++] = (uint32_t)strtoul(t, NULL, 10);
        if (!lang || co_words(c, strcmp(lang, "-") ? lang : NULL, ref, nref)) {
            fprintf(stderr, "cocheck: a line without a language, or out of memory\n");
            return 1;
        }
        for (size_t i = 0; i < c->n_words; i++) {
            const co_word *w = &c->words[i];
            printf("%s%u:%u:", i ? " " : "", (unsigned)w->first, (unsigned)w->count);
            for (uint32_t k = 0; k < w->nlab; k++)
                printf("%s%d", k ? "," : "", (int)c->labels[w->lab0 + k]);
        }
        printf("\n");
    }
    while (!words && fgets(line, sizeof line, stdin)) {
        char *wav = strtok(line, "\t\r\n"), *lang = strtok(NULL, "\t\r\n"), *ids = strtok(NULL, "\t\r\n");
        if (!wav || !lang)
            continue;
        size_t nref = 0;
        for (char *t = ids ? strtok(ids, " ") : NULL; t && nref < 4096; t = strtok(NULL, " "))
            ref[nref++] = (uint32_t)strtoul(t, NULL, 10);
        pk_wav_info info;
        pk_wav *w = pk_wav_open(wav, &info, err, sizeof err);
        if (!w || info.rate != 16000 || info.channels != 1) {
            fprintf(stderr, "cocheck: %s: %s\n", wav, w ? "not 16 kHz mono" : err);
            return 1;
        }
        const size_t n = pk_wav_read(w, x, sizeof x / sizeof *x);
        pk_wav_close(w);
        pk_cohere_opts o;
        pk_cohere_defaults(&o);
        o.language = strcmp(lang, "-") ? lang : NULL;
        const uint32_t *got;
        const double t0 = pk_os_now();
        const long ng = pk_cohere_run(c, x, n, &o, &got);
        const double dt = pk_os_now() - t0;
        if (ng < 0) {
            fprintf(stderr, "cocheck: %s: the run failed (%ld)\n", wav, ng);
            return 1;
        }
        printf("%s\t", wav);
        for (long i = 0; i < ng; i++)
            printf("%s%u", i ? " " : "", (unsigned)got[i]);
        static char text[1 << 16];
        pk_cohere_text(m, got, (size_t)ng, text, sizeof text);
        printf("\t%s", text);
        double sum = 0;
        size_t flips = 0;
        if (pk_cohere_score(c, x, n, &o, ref, nref, &sum, &flips) < 0) {
            fprintf(stderr, "cocheck: %s: the scoring failed\n", wav);
            return 1;
        }
        printf("\t%.6f\t%zu\t%zu\t%.4f\t", sum, flips, nref + 1, dt);
        /* the reference's tokens' words and times, the chunk as the scoring heard it */
        const pk_cohere_word *words;
        const long nw = pk_cohere_align(c, &o, ref, nref, NULL, &words);
        if (nw < 0) {
            fprintf(stderr, "cocheck: %s: the alignment failed\n", wav);
            return 1;
        }
        for (long i = 0; i < nw; i++)
            printf("%s%u:%u:%d:%d", i ? " " : "", (unsigned)words[i].first, (unsigned)words[i].count,
                   (int)words[i].start, (int)words[i].end);
        printf("\n");
        fflush(stdout);
    }
    pk_cohere_free(c);
#ifdef PK_ANE
    pk_ane_free(ane);
#endif
#ifdef PK_QNN
    pk_qnn_free(qnn);
#endif
    pk_model_free(m);
    return 0;
}
