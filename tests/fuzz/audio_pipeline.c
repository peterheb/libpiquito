/* Arbitrary float bit patterns through the model and the audio state around
 * it.  The synthetic tiny model has every kind of layer but makes a bounded
 * two-second iteration cheap enough for coverage-guided fuzzing. */
#include "piquito.h"

#include "fuzz.h"

#define AUDIO_MAX_SAMPLES 32000

static pk_model *model;
static pk_asr *asr;
static pk_vad *vad;
static pk_model_info info;
static size_t hop;

int LLVMFuzzerInitialize(int *argc, char ***argv) {
    (void)argc;
    (void)argv;
    fz_force_ref();
    const char *path = getenv("PK_FUZZ_MODEL");
    if (!path || !*path)
        path = "tests/data/tiny.pkf";
    char err[256];
    model = pk_model_load(path, err, sizeof err);
    if (!model) {
        fprintf(stderr, "audio_pipeline: %s\n", err);
        abort();
    }
    pk_model_describe(model, &info);
    hop = (size_t)(pk_model_frame_seconds(model) * pk_model_rate(model) / 8.0 + 0.5);
    FZ_ASSERT(hop > 0);
    asr = pk_asr_new(model, 1);
    vad = pk_vad_new(model);
    FZ_ASSERT(asr && vad);
    return 0;
}

static int duration_ok(int32_t d) {
    for (uint32_t i = 0; i < info.n_durations; i++)
        if (d == (int32_t)info.durations[i])
            return 1;
    return 0;
}

static void check_asr(const float *x, size_t n, int repeat) {
    pk_heard h;
    long got = pk_asr_run(asr, x, n, NULL, &h);
    FZ_ASSERT(got >= 0 && got == h.n_toks);
    const int32_t step = (int32_t)(8 * hop);
    size_t nt = (size_t)got, t0 = n / hop;
    uint32_t te = (uint32_t)t0;
    for (int i = 0; i < 3; i++)
        te = (te + 1) / 2;
    for (size_t i = 0; i < nt; i++) {
        const pk_tok *tok = &h.toks[i];
        FZ_ASSERT(tok->id >= 0 && (uint32_t)tok->id < info.vocab);
        FZ_ASSERT(tok->start >= 0 && tok->start % step == 0 && (uint32_t)(tok->start / step) < te);
        FZ_ASSERT(tok->end >= tok->start && (tok->end - tok->start) % step == 0
                  && duration_ok((tok->end - tok->start) / step));
    }
    FZ_ASSERT(h.text_len <= 16 * 1024 * 1024 && strlen(h.text) == h.text_len && fz_utf8(h.text, h.text_len));

    size_t next = 0;
    int32_t at = 0;
    FZ_ASSERT((size_t)h.n_words <= nt);
    for (long i = 0; i < h.n_words; i++) {
        const pk_word *w = &h.words[i];
        FZ_ASSERT(w->tok == (int32_t)next && w->ntok > 0);
        FZ_ASSERT(w->start >= 0 && w->said >= w->start && w->end >= w->said);
        FZ_ASSERT(w->text >= at && w->len >= 0 && (size_t)w->text + (size_t)w->len <= h.text_len
                  && fz_utf8(h.text + w->text, (size_t)w->len));
        at = w->text + w->len;
        next += (size_t)w->ntok;
    }
    FZ_ASSERT(next == nt);

    if (repeat) {
        pk_tok *copy = malloc((nt ? nt : 1) * sizeof *copy);
        char *text = malloc(h.text_len + 1);
        FZ_ASSERT(copy && text);
        if (nt)
            memcpy(copy, h.toks, nt * sizeof *copy);
        memcpy(text, h.text, h.text_len + 1);
        pk_heard again;
        long n_again = pk_asr_run(asr, x, n, NULL, &again);
        FZ_ASSERT(n_again == got && !strcmp(text, again.text));
        if (nt)
            FZ_ASSERT(!memcmp(copy, again.toks, nt * sizeof *copy));
        free(copy);
        free(text);
    }
}

static void check_vad(const float *x, size_t n, int transcribe) {
    size_t nf = n / PK_VAD_SAMPLES;
    float *batch = malloc((nf ? nf : 1) * sizeof *batch);
    FZ_ASSERT(batch);
    pk_vad_reset(vad);
    pk_vad_probs(vad, x, nf, batch);
    for (size_t i = 0; i < nf; i++)
        FZ_ASSERT(isfinite(batch[i]) && batch[i] >= 0 && batch[i] <= 1);
    pk_vad_reset(vad);
    for (size_t i = 0; i < nf; i++) {
        float one = pk_vad_prob(vad, x + i * PK_VAD_SAMPLES);
        FZ_ASSERT(!memcmp(&one, &batch[i], sizeof one));
    }

    pk_seg_params p;
    pk_seg_defaults(&p);
    int64_t max_len = n > 16000 ? 16000 : (int64_t)(n ? n : 1);
    p.max_speech_s = (double)max_len / 16000.0;
    size_t seg_cap = 2 * nf + 1;
    pk_seg *seg = malloc(seg_cap * sizeof *seg);
    FZ_ASSERT(seg);
    size_t ns = pk_segments(batch, nf, 16000, (int64_t)n, &p, seg, seg_cap);
    FZ_ASSERT(ns <= seg_cap);
    size_t chunk_cap = 2 * ns + 2 + n / (size_t)max_len;
    pk_seg *chunk = malloc(chunk_cap * sizeof *chunk);
    FZ_ASSERT(chunk);
    const pk_audio X = pk_audio_floats(x, n);
    const long lc = pk_chunks(&X, seg, ns, max_len, chunk);
    FZ_ASSERT(lc >= 0);
    size_t nc = (size_t)lc;
    FZ_ASSERT(nc <= chunk_cap);
    for (size_t i = 0; i < nc; i++) {
        FZ_ASSERT(chunk[i].start >= 0 && chunk[i].end > chunk[i].start && chunk[i].end <= (int64_t)n);
        FZ_ASSERT(chunk[i].end - chunk[i].start <= max_len);
        if (i)
            FZ_ASSERT(chunk[i - 1].end <= chunk[i].start);
        if (transcribe)
            check_asr(x + chunk[i].start, (size_t)(chunk[i].end - chunk[i].start), 0);
    }
    free(chunk);
    free(seg);
    free(batch);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (!size || size > 1 + AUDIO_MAX_SAMPLES * sizeof(float))
        return 0;
    unsigned mode = data[0];
    size_t n = (size - 1) / sizeof(float);
    float *x = malloc((n ? n : 1) * sizeof *x);
    FZ_ASSERT(x);
    for (size_t i = 0; i < n; i++) {
        uint32_t u = (uint32_t)data[1 + 4 * i] | (uint32_t)data[2 + 4 * i] << 8
                   | (uint32_t)data[3 + 4 * i] << 16 | (uint32_t)data[4 + 4 * i] << 24;
        memcpy(&x[i], &u, sizeof x[i]);
    }
    if (mode % 3 != 1)
        check_asr(x, n, mode & 4);
    if (mode % 3 != 0)
        check_vad(x, n, mode & 8);
    free(x);
    return 0;
}
