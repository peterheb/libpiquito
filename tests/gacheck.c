/* Drive GigaAM Multilingual v2 directly from C for parity and quantization
 * measurements (tools/gigaam_quantcheck.py), and, built with ANE=1 or
 * QNN=1 and given an NPU's encoder, for its distance from the CPU's
 * (tools/ane/gigaam_anecheck.py):
 *
 *   tests/gacheck [--fast] [--threads N] [--times] [--encoder ENC.mlmodelc|ENC.qnn] model.pkf
 *
 * ENC.qnn is a QNN graph's file (npu/qnn.c), compiled and written there
 * where it isn't yet.
 *
 * Reads tab-separated lines on stdin:
 *   run\tWAV\tLANG           -> prints: WAV\tids_csv\tframes_csv\tTEXT
 *   score\tWAV\tLANG\tID:FRAME,...  -> prints: WAV\tdecs\tflips\tsum_logp
 *   enc\tWAV\tLANG           -> prints: WAV\tframes\trel\tcos_mean\tcos_min\tmax_abs
 *     (with --encoder: the encoder's output against the CPU's, ||a - c|| /
 *     ||c|| over the recording and the cosine of each frame's)
 *
 * With --encoder, run and score take the Neural Engine's encoder where it
 * takes the recording, as piquito-c does. With --times, prints per-stage
 * wall seconds on stderr at exit.
 */
#include "asr.h"
#include "gigaam.h"
#include "model.h"
#include "wav.h"
#ifdef PK_ANE
#include "ane.h"
#endif
#ifdef PK_QNN
#include "qnn.h"
#endif

#include <math.h>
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

/* the encoder's output for one recording on the NPU and on the CPU, and
 * how far apart: enc's line */
static int enc_line(pk_gigaam *g, const pk_model *m, const char *wav, const float *pcm, size_t ns) {
    const long T0 = pk_gigaam_mel(g, pcm, ns, NULL);
    if (T0 <= 0)
        return -1;
    const size_t D = m->d_model, T2 = pk_gigaam_enc_frames((uint32_t)T0);
    float *a = malloc(T2 * D * sizeof *a), *c = malloc(T2 * D * sizeof *c);
    long ta = -1, tc = -1;
    if (a && c) {
        ta = pk_gigaam_encode(g, pk_gigaam_feat_ptr(g), (uint32_t)T0, a);
        tc = pk_gigaam_encode_cpu(g, pk_gigaam_feat_ptr(g), (uint32_t)T0, c);
    }
    if (ta <= 0 || ta != tc) {
        free(a);
        free(c);
        return -1;
    }
    double dd = 0, cc = 0, cmean = 0, cmin = 1, maxd = 0;
    for (long t = 0; t < tc; t++) {
        double xy = 0, xx = 0, yy = 0;
        for (size_t d = 0; d < D; d++) {
            const double u = a[t * D + d], v = c[t * D + d];
            dd += (u - v) * (u - v);
            cc += v * v;
            xy += u * v;
            xx += u * u;
            yy += v * v;
            maxd = fabs(u - v) > maxd || !isfinite(u) ? fabs(u - v) : maxd;
        }
        const double cs = xy / sqrt(xx * yy + 1e-30);
        cmean += cs;
        cmin = cs < cmin || !isfinite(cs) ? cs : cmin;
    }
    printf("%s\t%ld\t%.6g\t%.6f\t%.6f\t%.6g\n", wav, tc, sqrt(dd / (cc + 1e-30)), cmean / tc, cmin, maxd);
    fflush(stdout);
    free(a);
    free(c);
    return 0;
}

int main(int argc, char **argv) {
    int fast = 0, threads = 0, show_times = 0;
    const char *mpath = NULL, *enc = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--fast"))
            fast = 1;
        else if (!strcmp(argv[i], "--times"))
            show_times = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--encoder") && i + 1 < argc)
            enc = argv[++i];
        else
            mpath = argv[i];
    }
    if (!mpath) {
        fprintf(stderr, "usage: gacheck [--fast] [--threads N] [--times] [--encoder ENC.mlmodelc|ENC.qnn] model.pkf\n");
        return 2;
    }
    const size_t el = enc ? strlen(enc) : 0;
    const int qnn_enc = el > 4 && !strcmp(enc + el - 4, ".qnn");
#ifndef PK_ANE
    if (enc && !qnn_enc) {
        fprintf(stderr, "gacheck: --encoder: built without ANE=1\n");
        return 2;
    }
#endif
#ifndef PK_QNN
    if (qnn_enc) {
        fprintf(stderr, "gacheck: --encoder: built without QNN=1\n");
        return 2;
    }
#endif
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
#ifdef PK_QNN
    pk_qnn *qnn = NULL;
    if (qnn_enc) {
        qnn = pk_qnn_open(m, 0, enc, err, sizeof err);
        if (!qnn || pk_gigaam_set_qnn(g, qnn)) {
            fprintf(stderr, "gacheck: %s: %s\n", enc, qnn ? "its language input is not this model's" : err);
            return 1;
        }
    }
#endif
#ifdef PK_ANE
    pk_ane *ane = NULL;
    if (enc && !qnn_enc) {
        ane = pk_ane_open(enc, m, err, sizeof err);
        if (!ane || pk_gigaam_set_ane(g, ane)) {
            fprintf(stderr, "gacheck: %s: %s\n", enc, ane ? "its language input is not this model's" : err);
            return 1;
        }
    }
#endif

    /* fgets, not POSIX's getline, which Windows' C library has not; a line
     * is a command, a path and a language, and one longer than the buffer
     * is refused, not split */
    static char line[16384];
    char text[65536];
    while (fgets(line, sizeof line, stdin)) {
        size_t len = strlen(line);
        if (len == sizeof line - 1 && line[len - 1] != '\n' && !feof(stdin)) {
            fprintf(stderr, "gacheck: a line longer than %zu bytes\n", sizeof line - 2);
            return 1;
        }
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
        } else if (!strcmp(cmd, "enc")) {
            if (!enc || enc_line(g, m, wav, pcm, ns)) {
                fprintf(stderr, "gacheck: enc %s on %s\n", enc ? "failed" : "needs --encoder", wav);
                free(pcm);
                return 1;
            }
        }
        free(pcm);
    }
    if (show_times) {
        pk_gigaam_times tm;
        pk_gigaam_times_get(g, &tm);
        fprintf(stderr,
                "times mel=%.4f fe=%.4f s0=%.4f s1=%.4f s2=%.4f fusion=%.4f npu=%.4f dec=%.4f frames=%zu tokens=%zu\n",
                tm.mel, tm.frontend, tm.stack[0], tm.stack[1], tm.stack[2], tm.fusion, tm.npu, tm.decoder,
                tm.frames, tm.tokens);
    }
    pk_gigaam_free(g);
#ifdef PK_ANE
    pk_ane_free(ane);
#endif
#ifdef PK_QNN
    pk_qnn_free(qnn);
#endif
    pk_model_free(m);
    return 0;
}
