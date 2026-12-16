/* What rounding does to the model's opinion of a transcript, where a count of the
 * transcripts it changes is too coarse to rank one choice against another:
 *
 *   tests/qwenscore gen model.pkf OUT.ids a.wav b.wav ...   float32's own tokens
 *   tests/qwenscore score model.pkf IN.ids a.wav ...        each recording's name,
 *                                                           tokens, log p and flips
 *
 * Every variant is scored on the same tokens, so tools/qwen_dlogp.py's differences
 * are paired, as tools/quantcheck.py's are for Parakeet.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "piquito.h"
#include "qwen.h"
#include "wav.h"

static float *read_all(const char *path, size_t *n) {
    char err[256];
    pk_wav_info info;
    pk_wav *w = pk_wav_open(path, &info, err, sizeof err);
    if (!w || info.channels != 1 || info.rate != 16000) {
        fprintf(stderr, "%s: not 16 kHz mono: %s\n", path, w ? "" : err);
        exit(2);
    }
    size_t cap = 1 << 20, have = 0;
    float *x = malloc(cap * sizeof *x);
    for (;;) {
        if (have + 65536 > cap)
            x = realloc(x, (cap *= 2) * sizeof *x);
        const size_t r = pk_wav_read(w, x + have, 65536);
        if (!r)
            break;
        have += r;
    }
    pk_wav_close(w);
    *n = have;
    return x;
}

static const char *base(const char *p) {
    const char *s = strrchr(p, '/');
    return s ? s + 1 : p;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: %s gen|score model.pkf FILE.ids a.wav ...\n", argv[0]);
        return 2;
    }
    const int gen = !strcmp(argv[1], "gen");
    char err[256];
    pk_model *m = pk_model_load(argv[2], err, sizeof err);
    if (!m) {
        fprintf(stderr, "%s\n", err);
        return 2;
    }
    pk_qwen *q = pk_qwen_new(m, 8);
    FILE *f = fopen(argv[3], gen ? "w" : "r");
    if (!f)
        return 2;
    static uint32_t ids[65536];
    static char line[1 << 20];
    pk_qwen_opts o;
    pk_qwen_defaults(&o);
    for (int a = 4; a < argc; a++) {
        size_t n;
        float *x = read_all(argv[a], &n);
        if (gen) {
            const uint32_t *out;
            const long c = pk_qwen_run(q, x, n, &o, &out);
            if (c < 0)
                return 1;
            fprintf(f, "%s", base(argv[a]));
            for (long i = 0; i < c; i++)
                fprintf(f, " %u", out[i]);
            fprintf(f, "\n");
        } else {
            if (!fgets(line, sizeof line, f))
                return 3;
            char *t = strtok(line, " \n");
            if (!t || strcmp(t, base(argv[a]))) {
                fprintf(stderr, "%s: the ids are for %s\n", argv[a], t ? t : "nothing");
                return 3;
            }
            size_t c = 0;
            while ((t = strtok(NULL, " \n")) && c < 65536)
                ids[c++] = (uint32_t)strtoul(t, NULL, 10);
            double sum;
            size_t flips;
            if (qw_score(q, x, n, ids, c, &sum, &flips) < 0)
                return 1;
            printf("%s\t%zu\t%.6f\t%zu\n", base(argv[a]), c, sum, flips);
            fflush(stdout);
        }
        free(x);
    }
    fclose(f);
    pk_qwen_free(q);
    pk_model_free(m);
    return 0;
}
