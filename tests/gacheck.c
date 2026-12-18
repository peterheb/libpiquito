/* Drive GigaAM Multilingual v2 directly from C for parity and quantization
 * measurements (tools/gigaam_quantcheck.py):
 *
 *   tests/gacheck [--fast] [--threads N] [--times] model.pkf
 *
 * Reads tab-separated lines on stdin:
 *   run\tWAV\tLANG           -> prints: WAV\tids_csv\tframes_csv\tTEXT
 *   score\tWAV\tLANG\tID:FRAME,...  -> prints: WAV\tdecs\tflips\tsum_logp
 *
 * With --times, prints per-stage wall seconds on stderr at exit.
 */
#include "asr.h"
#include "gigaam.h"
#include "model.h"
#include "wav.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static float *read_wav16(const char *path, size_t *out_n) {
    char err[256];
    pk_wav_info info;
    pk_wav *w = pk_wav_open(path, &info, err, sizeof err);
    if (!w) {
        fprintf(stderr, "gacheck: %s: %s\n", path, err);
        return NULL;
    }
    if (info.rate != 16000) {
        fprintf(stderr, "gacheck: %s: expected 16000 Hz, got %u\n", path, (unsigned)info.rate);
        pk_wav_close(w);
        return NULL;
    }
    size_t cap = 16000 * 32, len = 0;
    float *buf = malloc(cap * sizeof *buf);
    if (!buf) {
        pk_wav_close(w);
        return NULL;
    }
    for (;;) {
        if (len + 8192 > cap) {
            cap *= 2;
            float *q = realloc(buf, cap * sizeof *q);
            if (!q) {
                free(buf);
                pk_wav_close(w);
                return NULL;
            }
            buf = q;
        }
        size_t got = pk_wav_read(w, buf + len, cap - len);
        if (!got)
            break;
        len += got;
    }
    pk_wav_close(w);
    *out_n = len;
    return buf;
}

static size_t parse_ref(char *s, pk_ftok **out) {
    if (!s || !*s) {
        *out = NULL;
        return 0;
    }
    size_t cap = 64, n = 0;
    pk_ftok *v = malloc(cap * sizeof *v);
    if (!v)
        return SIZE_MAX;
    for (char *p = s; *p;) {
        char *end = strchr(p, ',');
        if (end)
            *end = 0;
        char *colon = strchr(p, ':');
        if (!colon) {
            free(v);
            return SIZE_MAX;
        }
        *colon = 0;
        if (n == cap) {
            cap *= 2;
            pk_ftok *q = realloc(v, cap * sizeof *q);
            if (!q) {
                free(v);
                return SIZE_MAX;
            }
            v = q;
        }
        v[n++] = (pk_ftok){ atoi(p), atoi(colon + 1), 1 };
        if (!end)
            break;
        p = end + 1;
    }
    *out = v;
    return n;
}

int main(int argc, char **argv) {
    int fast = 0, threads = 0, show_times = 0;
    const char *mpath = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--fast"))
            fast = 1;
        else if (!strcmp(argv[i], "--times"))
            show_times = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = atoi(argv[++i]);
        else
            mpath = argv[i];
    }
    if (!mpath) {
        fprintf(stderr, "usage: gacheck [--fast] [--threads N] [--times] model.pkf\n");
        return 2;
    }
    char err[256];
    pk_model *m = pk_model_load(mpath, err, sizeof err);
    if (!m) {
        fprintf(stderr, "gacheck: %s: %s\n", mpath, err);
        return 1;
    }
    pk_gigaam *g = pk_gigaam_new(m, threads);
    if (!g) {
        fprintf(stderr, "gacheck: pk_gigaam_new failed\n");
        pk_model_free(m);
        return 1;
    }
    pk_gigaam_set_fast_mode(g, fast);

    char *line = NULL;
    size_t lcap = 0;
    char text[65536];
    while (getline(&line, &lcap, stdin) > 0) {
        size_t len = strlen(line);
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = 0;
        if (!len)
            continue;
        char *cmd = line;
        char *t1 = strchr(cmd, '\t');
        if (!t1) continue;
        *t1++ = 0;
        char *wav = t1;
        char *t2 = strchr(wav, '\t');
        if (!t2) continue;
        *t2++ = 0;
        char *lang = t2;
        char *t3 = strchr(lang, '\t');
        if (t3)
            *t3++ = 0;

        if (pk_gigaam_set_language(g, !strcmp(lang, "auto") ? NULL : lang)) {
            fprintf(stderr, "gacheck: unknown language %s\n", lang);
            return 1;
        }
        size_t ns = 0;
        float *pcm = read_wav16(wav, &ns);
        if (!pcm)
            return 1;
        if (!strcmp(cmd, "run")) {
            const pk_ftok *toks = NULL;
            long nt = pk_gigaam_run(g, pcm, ns, &toks);
            if (nt < 0) {
                fprintf(stderr, "gacheck: run failed on %s\n", wav);
                free(pcm);
                return 1;
            }
            pk_ftext(m, toks, (size_t)nt, text, sizeof text);
            printf("%s\t", wav);
            for (long i = 0; i < nt; i++)
                printf("%s%d", i ? "," : "", toks[i].id);
            putchar('\t');
            for (long i = 0; i < nt; i++)
                printf("%s%d", i ? "," : "", toks[i].frame);
            printf("\t%s\n", text);
            fflush(stdout);
        } else if (!strcmp(cmd, "score")) {
            pk_ftok *ref = NULL;
            size_t nref = parse_ref(t3, &ref);
            if (nref == SIZE_MAX) {
                fprintf(stderr, "gacheck: bad ref on %s\n", wav);
                free(pcm);
                return 1;
            }
            double sum = 0.0;
            size_t flips = 0;
            long decs = pk_gigaam_score(g, pcm, ns, ref, nref, &sum, &flips);
            free(ref);
            if (decs < 0) {
                fprintf(stderr, "gacheck: score failed on %s\n", wav);
                free(pcm);
                return 1;
            }
            printf("%s\t%ld\t%zu\t%.9f\n", wav, decs, flips, sum);
            fflush(stdout);
        }
        free(pcm);
    }
    if (show_times) {
        pk_gigaam_times tm;
        pk_gigaam_times_get(g, &tm);
        fprintf(stderr,
                "times mel=%.4f fe=%.4f s0=%.4f s1=%.4f s2=%.4f fusion=%.4f dec=%.4f frames=%zu tokens=%zu\n",
                tm.mel, tm.frontend, tm.stack[0], tm.stack[1], tm.stack[2], tm.fusion, tm.decoder,
                tm.frames, tm.tokens);
    }
    free(line);
    pk_gigaam_free(g);
    pk_model_free(m);
    return 0;
}
