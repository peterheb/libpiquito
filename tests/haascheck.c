/* Drive Haas TDT (or Parakeet TDT) directly from C for parity, quantization
 * and GPU / NPU encoder measurements (tools/haas_quantcheck.py):
 *
 *   tests/haascheck [--clean] [--fast] [--cpu|--gpu] [--threads N] [--times]
 *                   [--encoder ENC.mlmodelc|ENC.qnn] model.pkf
 *
 * Reads tab-separated lines on stdin:
 *   run\tWAV                 -> prints: WAV\tids_csv\tframes_csv\tTEXT
 *   score\tWAV\tF:ID:DI,...  -> prints: WAV\tdecs\tflips\tsum_logp
 *   enc\tWAV                 -> prints: WAV\tframes\trel\tcos_mean\tcos_min\tmax_abs
 *     (with --encoder or --gpu: compares NPU/GPU encoder frames against CPU)
 */
#include "../core/decoder.c"
#include "gpu.h"
#include "mel.h"
#include "model.h"
#include "os.h"
#include "piquito.h"
#include "wav.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double logsumexp_f(const float *z, uint32_t n) {
    double mx = z[0];
    for (uint32_t i = 1; i < n; i++)
        if (z[i] > mx)
            mx = z[i];
    double s = 0.0;
    for (uint32_t i = 0; i < n; i++)
        s += exp((double)z[i] - mx);
    return mx + log(s);
}

/* A greedy run's decisions (frame, token, duration), ref[0..nref), taken
 * again over the joint's frames f[Te][J]: how many there are, how many this
 * model would take otherwise, and the sum of their log-probabilities, the
 * token's and the duration's */
static int tdt_score(pk_asr *a, uint32_t Te, const float *f, const pk_ftok *ref, size_t nref,
                     size_t *decs, size_t *flips, double *sum_logp) {
    const pk_model *m = a->m;
    const uint32_t V = m->vocab, J = m->joint_hidden;
    *decs = 0;
    *flips = 0;
    *sum_logp = 0.0;
    if (!Te)
        return 0;
    zero_dec_state(a);
    a->dsplit = 1;
    pk_pool_set_active(a->pool, PK_DEC_THREADS < a->wide ? PK_DEC_THREADS : a->wide);
    predict(a, m->blank);
    for (size_t i = 0; i < nref; i++) {
        const uint32_t t = (uint32_t)ref[i].frame;
        const uint32_t k_ref = (uint32_t)ref[i].id;
        const uint32_t di_ref = (uint32_t)ref[i].dur;
        if (t >= Te || k_ref > V || di_ref >= m->n_dur) {
            pk_pool_set_active(a->pool, a->wide);
            return -1;
        }
        uint32_t k_got, di_got;
        joint(a, f + (size_t)t * J, &k_got, &di_got);
        const double lse_tok = logsumexp_f(a->logit, V + 1);
        const double lse_dur = logsumexp_f(a->logit + V + 1, m->n_dur);
        *sum_logp += ((double)a->logit[k_ref] - lse_tok)
                   + ((double)a->logit[V + 1 + di_ref] - lse_dur);
        *decs += 1;
        if (k_got != k_ref || di_got != di_ref)
            *flips += 1;
        if (k_ref != m->blank)
            predict(a, k_ref);
    }
    pk_pool_set_active(a->pool, a->wide);
    return 0;
}

static float *read_wav16(const char *path, size_t *out_n) {
    char err[256];
    pk_wav_info info;
    pk_wav *w = pk_wav_open(path, &info, err, sizeof err);
    if (!w) {
        fprintf(stderr, "haascheck: %s: %s\n", path, err);
        return NULL;
    }
    if (info.rate != 16000) {
        fprintf(stderr, "haascheck: %s: expected 16000 Hz, got %u\n", path, (unsigned)info.rate);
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

static size_t parse_trace(char *s, pk_ftok **out) {
    if (!s || !*s) {
        *out = NULL;
        return 0;
    }
    size_t cap = 128, n = 0;
    pk_ftok *v = malloc(cap * sizeof *v);
    if (!v)
        return SIZE_MAX;
    for (char *p = s; *p;) {
        char *end = strchr(p, ',');
        if (end)
            *end = 0;
        char *c1 = strchr(p, ':');
        char *c2 = c1 ? strchr(c1 + 1, ':') : NULL;
        if (!c1 || !c2) {
            free(v);
            return SIZE_MAX;
        }
        *c1 = 0;
        *c2 = 0;
        if (n == cap) {
            cap *= 2;
            pk_ftok *q = realloc(v, cap * sizeof *q);
            if (!q) {
                free(v);
                return SIZE_MAX;
            }
            v = q;
        }
        v[n++] = (pk_ftok){ atoi(c1 + 1), atoi(p), atoi(c2 + 1) };
        if (!end)
            break;
        p = end + 1;
    }
    *out = v;
    return n;
}

static int enc_line(pk_asr *a_npu, pk_asr *a_cpu, const char *wav, const float *pcm, size_t ns) {
    const pk_model *m = pk_asr_model(a_cpu);
    const size_t T0 = pk_mel_frames(m, ns);
    if (T0 == 0)
        return -1;
    /* Run once through pk_asr_run_f on both so internal workspace is reserved */
    const pk_ftok *dummy;
    if (pk_asr_run_f(a_npu, pcm, ns, &dummy) < 0 || pk_asr_run_f(a_cpu, pcm, ns, &dummy) < 0)
        return -1;
    const size_t D = m->d_model, Te = pk_enc_frames((uint32_t)T0);
    const float *an = a_npu->x, *ac = a_cpu->x;
    double dd = 0, cc = 0, cmean = 0, cmin = 1, maxd = 0;
    for (size_t t = 0; t < Te; t++) {
        double xy = 0, xx = 0, yy = 0;
        for (size_t d = 0; d < D; d++) {
            const double u = an[t * D + d], v = ac[t * D + d];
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
    printf("%s\t%zu\t%.6g\t%.6f\t%.6f\t%.6g\n", wav, Te, sqrt(dd / (cc + 1e-30)),
           cmean / (double)Te, cmin, maxd);
    fflush(stdout);
    return 0;
}

int main(int argc, char **argv) {
    int clean = 0, fast = 0, cpu_only = 0, gpu_force = 0, threads = 0, show_times = 0;
    const char *mpath = NULL, *enc = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--clean"))
            clean = 1;
        else if (!strcmp(argv[i], "--fast"))
            fast = 1;
        else if (!strcmp(argv[i], "--cpu"))
            cpu_only = 1;
        else if (!strcmp(argv[i], "--gpu"))
            gpu_force = 1;
        else if (!strcmp(argv[i], "--times"))
            show_times = 1;
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc)
            threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--encoder") && i + 1 < argc)
            enc = argv[++i];
        else
            mpath = argv[i];
    }
    if (!mpath || (cpu_only && gpu_force) || (enc && gpu_force)) {
        fprintf(stderr, "usage: haascheck [--clean] [--fast] [--cpu|--gpu] [--threads N] [--times] "
                        "[--encoder ENC.mlmodelc|ENC.qnn] model.pkf\n");
        return 2;
    }
    char err[256];
    pk_model *m = pk_model_load(mpath, err, sizeof err);
    if (!m) {
        fprintf(stderr, "haascheck: %s: %s\n", mpath, err);
        return 1;
    }
    pk_asr *a = pk_asr_new(m, threads);
    pk_asr *a_cpu = (enc || gpu_force) ? pk_asr_new(m, threads) : NULL;
    if (!a || ((enc || gpu_force) && !a_cpu)) {
        fprintf(stderr, "haascheck: pk_asr_new failed\n");
        return 1;
    }
    if (cpu_only)
        pk_asr_set_gpu(a, PK_GPU_MODE_OFF);
    else if (gpu_force) {
        pk_gpu_info gi;
        pk_asr_set_gpu(a, PK_GPU_MODE_FORCE);
        if (!pk_asr_gpu_open(a, &gi)) {
            fprintf(stderr, "haascheck: --gpu: %s\n", gi.reason[0] ? gi.reason : "no GPU available");
            return 1;
        }
    }
    if (a_cpu)
        pk_asr_set_gpu(a_cpu, PK_GPU_MODE_OFF);
    pk_asr_set_fast_mode(a, fast);
    if (enc && pk_asr_use_encoder(a, enc, err, sizeof err)) {
        fprintf(stderr, "haascheck: %s: %s\n", enc, err);
        return 1;
    }
    pk_ask ask = { .style = clean ? PK_STYLE_CLEAN : PK_STYLE_VERBATIM };
    if (pk_asr_set_ask(a, &ask)) {
        fprintf(stderr, "haascheck: model refused requested style\n");
        return 1;
    }

    double t_wall = 0.0, audio_s = 0.0;
    size_t n_clips = 0;
    char *line = NULL;
    size_t lcap = 0;
    for (;;) {
        if (!line) {
            lcap = 65536;
            line = malloc(lcap);
            if (!line) return 1;
        }
        if (!fgets(line, (int)lcap, stdin))
            break;
        while (strlen(line) + 1 == lcap && line[strlen(line) - 1] != '\n') {
            lcap *= 2;
            char *q = realloc(line, lcap);
            if (!q) return 1;
            line = q;
            if (!fgets(line + strlen(line), (int)(lcap - strlen(line)), stdin))
                break;
        }
        size_t len = strlen(line);
        while (len && (line[len - 1] == '\n' || line[len - 1] == '\r'))
            line[--len] = 0;
        if (!len)
            continue;
        char *t1 = strchr(line, '\t');
        if (!t1)
            continue;
        *t1 = 0;
        const char *cmd = line;
        char *wav = t1 + 1;
        char *t2 = strchr(wav, '\t');
        if (t2)
            *t2 = 0;

        size_t ns = 0;
        float *pcm = read_wav16(wav, &ns);
        if (!pcm)
            return 1;
        audio_s += (double)ns / 16000.0;
        n_clips++;

        if (!strcmp(cmd, "run")) {
            const double t0 = pk_os_now();
            pk_heard h;
            if (pk_asr_run(a, pcm, ns, &ask, &h) < 0) {
                fprintf(stderr, "haascheck: run failed on %s\n", wav);
                free(pcm);
                return 1;
            }
            t_wall += pk_os_now() - t0;
            const int32_t step = pk_model_step(m);
            printf("%s\t", wav);
            for (long i = 0; i < h.n_toks; i++)
                printf("%s%d", i ? "," : "", (int)h.toks[i].id);
            putchar('\t');
            for (long i = 0; i < h.n_toks; i++)
                printf("%s%d", i ? "," : "", (int)(h.toks[i].start / step));
            const char *txt = h.text;
            size_t tl = h.text_len;
            while (tl && *txt == ' ') txt++, tl--;
            while (tl && txt[tl - 1] == ' ') tl--;
            printf("\t%.*s\n", (int)tl, txt);
            fflush(stdout);
        } else if (!strcmp(cmd, "score")) {
            pk_ftok *ref = NULL;
            size_t nref = parse_trace(t2 ? t2 + 1 : "", &ref);
            if (nref == SIZE_MAX) {
                fprintf(stderr, "haascheck: bad trace on %s\n", wav);
                free(pcm);
                return 1;
            }
            const double t0 = pk_os_now();
            const pk_ftok *dummy;
            if (pk_asr_run_f(a, pcm, ns, &dummy) < 0) {
                fprintf(stderr, "haascheck: encode failed on %s\n", wav);
                free(ref);
                free(pcm);
                return 1;
            }
            const uint32_t Te = pk_enc_frames((uint32_t)pk_mel_frames(m, ns));
            size_t decs = 0, flips = 0;
            double sum_lp = 0.0;
            if (tdt_score(a, Te, a->fproj[0], ref, nref, &decs, &flips, &sum_lp)) {
                fprintf(stderr, "haascheck: tdt_score failed on %s\n", wav);
                free(ref);
                free(pcm);
                return 1;
            }
            t_wall += pk_os_now() - t0;
            printf("%s\t%zu\t%zu\t%.10f\n", wav, decs, flips, sum_lp);
            fflush(stdout);
            free(ref);
        } else if (!strcmp(cmd, "enc")) {
            if (!a_cpu || enc_line(a, a_cpu, wav, pcm, ns)) {
                fprintf(stderr, "haascheck: enc failed on %s\n", wav);
                free(pcm);
                return 1;
            }
        }
        free(pcm);
    }
    if (show_times && t_wall > 0.0)
        fprintf(stderr, "haascheck: %zu clips, %.1f s audio in %.2f s (%.1fx RT)\n",
                n_clips, audio_s, t_wall, audio_s / t_wall);
    free(line);
    pk_asr_free(a_cpu);
    pk_asr_free(a);
    pk_model_free(m);
    return 0;
}
