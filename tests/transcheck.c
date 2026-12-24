/* transcheck MODEL WAV: pk_asr_transcribe, the high-level path, against the
 * low-level one it is made of. Without the context and the retry every
 * chunk is pk_asr_run_chunks' (which is pk_asr_run's), token for token,
 * each chunk's place and the run's progress the same; with them every word
 * starts in its own chunk; fn returning nonzero stops either run there; two
 * lanes give one lane's chunks, in the fast mode too; the same in steps
 * (pk_steps), its jobs heard out of order on other transcribers, gives
 * pk_asr_transcribe's chunks, and a chunk put back empty its retries one at
 * a time; the VAD over a pool gives one thread's probabilities, and
 * pk_asr_vad and pk_asr_speech pk_vad_probs' and pk_segments'; the retry's
 * own parts as the Piquito app's transcribe.rs tested them, where they came
 * from; and the seam's and the retry level's, on tokens and samples built
 * for them. Includes core/transcribe.c, for its static parts. */
#include "../core/transcribe.c"
#include "os.h"
#include "wav.h"

#include <stdatomic.h>
#include <stdio.h>

static int fails;
#define CHECK(c, what) do { if (!(c)) { printf("transcheck: FAIL - %s\n", what); fails++; } } while (0)

/* every chunk's tokens, as one list a chunk */
typedef struct {
    size_t n;
    pk_seg at[64];
    pk_ftok *t[64];
    long nt[64];
    int retried[64];            /* pk_chunk_out's */
    int shaped;                 /* every chunk's heard was whole (heard_whole) */
    int64_t done[64], total;
    size_t stop_after;          /* stop after this many chunks; 0: never */
} seen;

static void keep(seen *s, size_t i, pk_seg at, const pk_ftok *t, long nt) {
    if (i >= 64)
        return;
    s->at[i] = at;
    s->nt[i] = nt;
    s->t[i] = malloc(((size_t)nt + 1) * sizeof *t);
    memcpy(s->t[i], t, (size_t)nt * sizeof *t);
    s->n = i + 1;
}

/* The model's time step in samples, and a heard's tokens in steps, as the
 * transcriber keeps them: in a buffer that lasts until the next call */
static int32_t step;

static const pk_ftok *steps_of(const pk_heard *h) {
    static pk_ftok *t;
    static long cap;
    if (h->n_toks + 1 > cap)
        t = realloc(t, (size_t)(cap = 2 * h->n_toks + 64) * sizeof *t);
    for (long i = 0; i < h->n_toks; i++)
        t[i] = (pk_ftok){ h->toks[i].id, h->toks[i].start / step, (h->toks[i].end - h->toks[i].start) / step };
    return t;
}

/* What a heard promises: times in whole steps, each word a stretch of the
 * text in order with its tokens following the last word's, its times its
 * tokens', and every token in a word */
static int heard_whole(const pk_heard *h) {
    int ok = h->text && strlen(h->text) == h->text_len;
    long tok = 0;
    int32_t at = 0;
    for (long i = 0; ok && i < h->n_toks; i++)
        ok = h->toks[i].start % step == 0 && h->toks[i].end % step == 0 && h->toks[i].end >= h->toks[i].start;
    for (long i = 0; ok && i < h->n_words; i++) {
        const pk_word *w = &h->words[i];
        ok = w->text >= at && w->len >= 0 && (size_t)(w->text + w->len) <= h->text_len && w->tok == tok && w->ntok > 0
             && w->tok + w->ntok <= h->n_toks && w->start == h->toks[w->tok].start
             && w->end == h->toks[w->tok + w->ntok - 1].end && w->said >= w->start && w->said <= w->end;
        at = w->text + w->len;
        tok += w->ntok;
    }
    return ok && tok == h->n_toks;
}

static int on_out(void *arg, const pk_chunk_out *c) {
    seen *s = arg;
    if (c->i == 0)
        s->shaped = 1;
    s->shaped &= heard_whole(&c->heard);
    keep(s, c->i, c->at, steps_of(&c->heard), c->heard.n_toks);
    if (c->i < 64) {
        s->retried[c->i] = c->retried;
        s->done[c->i] = c->done;
        s->total = c->total;
    }
    return s->stop_after && s->n == s->stop_after;
}

static uint32_t cut_rnd(uint64_t *rs) {
    *rs ^= *rs << 13, *rs ^= *rs >> 7, *rs ^= *rs << 17;
    return (uint32_t)(*rs >> 20);
}

/* A run of pk_steps, as a caller with workers of its own runs it: every job
 * there is handed out at once, and the last handed out heard first, on h[0]
 * and h[1] by turns, each chunk taken into s as soon as it is done. With
 * drop, chunk 0 is put back with no tokens, as where the model drops a
 * chunk, and its retries' tokens are kept in want[0, *nwant), their frames
 * from the chunk's start (spf samples a frame), and their stretches in
 * got[0, *nst). *ok is whether the chunks were handed out once each in
 * order, the retries one at a time for the chunk the seam is at, and the
 * chunks taken in order. Returns 0, or -1 where a call failed or the run
 * stalled, nothing out and nothing to hand out. */
static int drive(pk_steps *st, pk_asr *h[2], const float *x, int64_t spf, seen *s, int drop,
                 pk_ftok *want, long *nwant, pk_seg *got, int *nst, int *ok) {
    pk_job out[256];
    size_t nout = 0, next = 0, taken = 0, turn = 0;
    const size_t nc = pk_steps_chunks(st);
    int retries_out = 0, rc = 0;
    int64_t start0 = 0;         /* chunk 0's first sample, where its job starts */
    *ok = 1;
    *nwant = 0;
    *nst = 0;
    while (taken < nc) {
        pk_job j;
        while (nout < 256 && (rc = pk_steps_job(st, &j)) == 1) {
            if (j.retry)
                *ok &= ++retries_out == 1 && j.chunk == taken;
            else
                *ok &= j.chunk == next++;
            out[nout++] = j;
        }
        if (rc < 0 || nout == 0)
            return -1;
        j = out[--nout];
        pk_heard hd;
        long nt = pk_asr_run(h[turn++ % 2], x + j.at.start, (size_t)(j.at.end - j.at.start), NULL, &hd);
        if (nt < 0)
            return -1;
        const pk_ftok *t = steps_of(&hd);
        if (!j.retry && j.chunk == 0) {
            start0 = j.at.start;
            if (drop)
                nt = hd.n_toks = 0;
        }
        if (j.retry) {
            retries_out--;
            if (j.chunk == 0 && *nst < 8) {
                got[(*nst)++] = j.at;
                for (long q = 0; q < nt && *nwant < 4096; q++) {
                    want[*nwant] = t[q];
                    want[(*nwant)++].frame += (int32_t)((j.at.start - start0) / spf);
                }
            }
        }
        if (pk_steps_put(st, &j, &hd))
            return -1;
        pk_chunk_out c;
        while ((rc = pk_steps_take(st, &c)) == 1) {
            *ok &= c.i == taken++ && c.n == nc;
            on_out(s, &c);
        }
        if (rc < 0)
            return -1;
    }
    pk_job j;
    return pk_steps_job(st, &j) == 0 && nout == 0 ? 0 : -1;
}

static int same(const seen *a, const seen *b) {
    if (a->n != b->n)
        return 0;
    for (size_t i = 0; i < a->n; i++)
        if (a->at[i].start != b->at[i].start || a->at[i].end != b->at[i].end || a->nt[i] != b->nt[i]
            || a->done[i] != b->done[i]
            || memcmp(a->t[i], b->t[i], (size_t)a->nt[i] * sizeof *a->t[i]))
            return 0;
    return a->total == b->total;
}

/* the token whose piece is text, -1 if the model has none */
static int32_t piece(const pk_model *m, const char *text) {
    for (uint32_t id = 0; id < m->n_pieces; id++) {
        size_t len;
        const char *p = pk_piece(m, (int32_t)id, &len);
        if (len == strlen(text) && !memcmp(p, text, len))
            return (int32_t)id;
    }
    return -1;
}

static void forget(seen *s) {
    for (size_t i = 0; i < s->n; i++)
        free(s->t[i]);
    s->n = 0;
}

/* A recording read through checks: every stretch inside [0, n), no two
 * reads at once (each lasts a millisecond, so that two lanes starting
 * their first chunks together would meet without the lock), and with
 * fail_at, that read and every one after it failing */
typedef struct {
    const float *x;
    int64_t n;
    _Atomic int busy, bad;
    _Atomic long reads;
    long fail_at;
} probe;

static int probe_read(void *arg, int64_t at, float *out, size_t count) {
    probe *p = arg;
    if (atomic_fetch_add(&p->busy, 1))
        atomic_store(&p->bad, 1);
    const long k = atomic_fetch_add(&p->reads, 1) + 1;
    if (at < 0 || count == 0 || at > p->n || (uint64_t)(p->n - at) < count)
        atomic_store(&p->bad, 1);
    else
        memcpy(out, p->x + at, count * sizeof *out);
    for (const double t = pk_os_now(); pk_os_now() - t < 1e-3;)
        ;
    atomic_fetch_sub(&p->busy, 1);
    return p->fail_at && k >= p->fail_at ? -1 : 0;
}

static pk_audio probed(probe *p, const float *x, size_t n, long fail_at) {
    p->x = x, p->n = (int64_t)n, p->fail_at = fail_at;
    atomic_init(&p->busy, 0), atomic_init(&p->bad, 0), atomic_init(&p->reads, 0);
    return (pk_audio){ (int64_t)n, probe_read, p, NULL };
}

int main(int argc, char **argv) {
    /* quietest: in the pause, else in the middle third, else the middle */
    {
        static float x[9000];
        for (int i = 0; i < 9000; i++)
            x[i] = i >= 4000 && i < 4400 ? 0 : 0.5f;
        size_t q = quietest(x, 9000, 1000);
        CHECK(q >= 4000 && q < 4400, "quietest: a pause's middle");
        for (int i = 0; i < 9000; i++)
            x[i] = 0.5f;
        q = quietest(x, 9000, 1000);
        CHECK(q >= 3000 && q < 6000, "quietest: no pause, the middle third");
        CHECK(quietest(x, 400, 1000) == 200, "quietest: too short, the middle");
    }
    /* power: the speech in a stretch, and how much of it there is */
    {
        static float x[1000], y[1000];
        for (int i = 0; i < 1000; i++)
            x[i] = 1, y[i] = (float)(i % 7);
        const pk_seg sp[] = { { 100, 300 }, { 500, 900 } };
        int64_t h, h2;
        power(x, 0, sp, 2, 100, 1000, INT64_MAX, &h);
        CHECK(h == 600, "power: all the speech");
        CHECK(power(x, 0, sp, 2, 250, 600, INT64_MAX, &h) == 150 && h == 150, "power: part of two segments");
        power(x, 0, sp, 2, 300, 500, INT64_MAX, &h);
        CHECK(h == 0, "power: between them, none");
        CHECK(power(y + 250, 250, sp, 2, 250, 600, INT64_MAX, &h) == power(y, 0, sp, 2, 250, 600, INT64_MAX, &h2) && h == h2,
              "power: the stretch read alone, the same");
    }
    /* pk_fold and utf8: the seam's letters, of the alphabets the models
     * write: GigaAM's Ə, Қ, Ә and Armenian's capitals among them, which a
     * fold of Latin, Greek and basic Cyrillic alone left as they were */
    {
        const uint32_t up[] = { 'A', 'Z', 0xC9, 0xDE, 0x100, 0x141, 0x17D, 0x178, 0x391, 0x3A9, 0x386, 0x401, 0x410,
                                0x42F, 0x218, 0x18F, 0x49A, 0x4D8, 0x4E8, 0x4C0, 0x531, 0x556 };
        const uint32_t lo[] = { 'a', 'z', 0xE9, 0xFE, 0x101, 0x142, 0x17E, 0xFF, 0x3B1, 0x3C9, 0x3AC, 0x451, 0x430,
                                0x44F, 0x219, 0x259, 0x49B, 0x4D9, 0x4E9, 0x4CF, 0x561, 0x586 };
        int ok = 1;
        for (size_t i = 0; i < sizeof up / sizeof *up; i++)
            ok &= pk_fold(up[i]) == lo[i] && pk_fold(lo[i]) == lo[i];
        CHECK(ok, "pk_fold: the models' capitals, their small letters as they are");
        CHECK(pk_fold(0xD7) == 0xD7 && pk_fold(0xDF) == 0xDF && pk_fold(0x131) == 0x131 && pk_fold('1') == '1'
                  && pk_fold(0x10D0) == 0x10D0,
              "pk_fold: the multiplication sign, sharp s, dotless i, a digit and Georgian as they are");
        const char *t = "a\xc3\xa9\xc5\x82\xd0\x94\xe2\x82\xac\xf0\x9f\x98\x80", *end = t + strlen(t);
        const uint32_t cp[] = { 'a', 0xE9, 0x142, 0x414, 0x20AC, 0x1F600 };
        ok = 1;
        for (size_t i = 0; i < 6; i++)
            ok &= t < end && utf8(&t, end) == cp[i];
        CHECK(ok && t == end, "utf8: one to four bytes");
    }
    if (argc != 3) {
        fprintf(stderr, "usage: transcheck MODEL WAV\n");
        return 2;
    }
    char err[256];
    pk_model *m = pk_model_load(argv[1], err, sizeof err);
    pk_wav_info info;
    pk_wav *w = m ? pk_wav_open(argv[2], &info, err, sizeof err) : NULL;
    if (!w) {
        printf("transcheck: %s\n", err);
        return 1;
    }
    step = pk_model_step(m);
    float *x = malloc((size_t)info.frames * sizeof *x);
    size_t n = x ? pk_wav_read(w, x, (size_t)info.frames) : 0;
    pk_wav_close(w);
    const pk_audio X = pk_audio_floats(x, n), X0 = pk_audio_floats(x, 0);
    pk_asr *a = pk_asr_new(m, 0);
    seen hi = { 0 }, lo = { 0 };

    /* without the context and the retry, the low-level path's chunks */
    pk_transcribe_opts o;
    pk_transcribe_defaults(m, &o);
    o.retry = 0;
    o.context = 0;
    CHECK(pk_asr_transcribe(a, &X, &o, on_out, &hi) == 0, "no retry: runs to the end");
    {
        /* the chunks by the call's own steps: segments ended at a pause of
         * 64 ms (core/transcribe.c's CUT_SILENCE_MS), chunks of at most
         * max_chunk_s cut between them */
        const int rate = pk_model_rate(m);
        size_t frames = (n + PK_VAD_SAMPLES - 1) / PK_VAD_SAMPLES;
        float *pad = calloc(frames * PK_VAD_SAMPLES, sizeof *pad), *probs = malloc(frames * sizeof *probs);
        pk_seg *seg = malloc((2 * frames + 1) * sizeof *seg);
        pk_vad *v = pk_vad_new(m);
        memcpy(pad, x, n * sizeof *x);
        pk_vad_probs(v, pad, frames, probs);
        pk_seg_params sp;
        pk_seg_defaults(&sp);
        sp.min_silence_ms = 32;
        sp.max_speech_s = o.max_chunk_s - 2 * sp.speech_pad_ms / 1000 - 0.1;
        const int64_t max_len = (int64_t)(o.max_chunk_s * rate);
        size_t ns = pk_segments(probs, frames, rate, (int64_t)n, &sp, seg, 2 * frames + 1);
        pk_seg *c = malloc((2 * ns + 2 + (size_t)((int64_t)n / max_len)) * sizeof *c);
        const long lc = pk_chunks(&X, seg, ns, max_len, c);
        const size_t nc = lc > 0 ? (size_t)lc : 0;
        CHECK(lc >= 0 && pk_asr_run_chunks(a, &X, c, nc, NULL, on_out, &lo) == 0, "pk_asr_run_chunks runs");
        CHECK(nc > 1 && lo.n == nc, "the recording is more than one chunk");
        const int64_t spf = llround(pk_model_frame_seconds(m) * rate);
        int64_t done = 0;
        int ok = 1;
        for (size_t i = 0; i < lo.n; i++) {
            done += c[i].end - c[i].start;
            ok &= lo.at[i].start == c[i].start && lo.at[i].end == c[i].end && !lo.retried[i]
                  && lo.done[i] == done;
        }
        CHECK(ok && lo.total == done && lo.shaped && spf == step,
              "pk_asr_run_chunks: each chunk's place, what was heard in it and the progress");
        seen one = { .stop_after = 1 };
        CHECK(pk_asr_run_chunks(a, &X, c, nc, NULL, on_out, &one) == 1 && one.n == 1 && one.nt[0] == lo.nt[0],
              "pk_asr_run_chunks: stopped after one chunk");
        forget(&one);
        one.stop_after = 0;
        probe pf;
        const pk_audio F = probed(&pf, x, n, 2);
        CHECK(pk_asr_run_chunks(a, &F, c, nc, NULL, on_out, &one) == -1, "pk_asr_run_chunks: a read failing, -1");
        forget(&one);
        pk_vad_free(v);
        free(pad), free(probs), free(seg), free(c);
    }
    CHECK(same(&hi, &lo), "no retry: every chunk pk_asr_run_chunks', token for token");

    /* with retry, where the model drops nothing: the same */
    seen r = { 0 };
    o.retry = 1;
    CHECK(pk_asr_transcribe(a, &X, &o, on_out, &r) == 0, "retry: runs to the end");
    CHECK(same(&r, &lo), "retry: nothing dropped, nothing changed");
    forget(&r);

    /* fn stops it after the first chunk */
    r.stop_after = 1;
    CHECK(pk_asr_transcribe(a, &X, &o, on_out, &r) == 1 && r.n == 1, "stopped after one chunk");
    CHECK(r.nt[0] == lo.nt[0] && !memcmp(r.t[0], lo.t[0], (size_t)lo.nt[0] * sizeof *lo.t[0]),
          "stopped: its one chunk the same");
    forget(&r);
    r.stop_after = 0;

    /* with the context too (opts NULL, the defaults): every word starts in
     * its own chunk, and fn still stops it */
    {
        const int64_t spf = llround(pk_model_frame_seconds(m) * pk_model_rate(m));
        CHECK(pk_asr_transcribe(a, &X, NULL, on_out, &r) == 0 && r.n > 1, "defaults: runs to the end");
        int in = 1;
        pk_fword *wd = malloc(4096 * sizeof *wd);
        for (size_t i = 0; i < r.n && i < 64; i++) {
            const size_t nw = r.nt[i] < 4096 ? pk_fwords(m, r.t[i], (size_t)r.nt[i], wd) : 0;
            for (size_t j = 0; j < nw; j++)
                in &= r.at[i].start + (int64_t)wd[j].start * spf < r.at[i].end;
        }
        free(wd);
        CHECK(in, "context: every word starts in its own chunk");
        forget(&r);
        r.stop_after = 1;
        CHECK(pk_asr_transcribe(a, &X, NULL, on_out, &r) == 1 && r.n == 1, "context: stopped after one chunk");
        forget(&r);
        r.stop_after = 0;
    }

    /* several chunks at once (core/asr.c, run_lanes): the recording four
     * times over in chunks of at most 10 s, through a transcriber of one
     * lane (4 threads) and one of two (8 threads; a lane for each four, and
     * four chunks a lane at least), with the context and the retry: every
     * chunk the same tokens, fn's in order, and a stop the same */
    {
        float *x4 = malloc(4 * n * sizeof *x4);
        const pk_audio X4 = pk_audio_floats(x4, 4 * n);
        pk_asr *one = pk_asr_new(m, 4), *two = pk_asr_new(m, 8);
        seen s1 = { 0 }, s2 = { 0 };
        pk_transcribe_opts o4;
        pk_transcribe_defaults(m, &o4);
        o4.max_chunk_s = 10;
        CHECK(x4 && one && two, "lanes: two transcribers");
        if (x4 && one && two) {
            for (int k = 0; k < 4; k++)
                memcpy(x4 + (size_t)k * n, x, n * sizeof *x);
            CHECK(one->lanes <= 1 && two->lanes == 2, "lanes: one for each four threads");
            CHECK(pk_asr_transcribe(one, &X4, &o4, on_out, &s1) == 0 && s1.n >= 8,
                  "lanes: one lane runs to the end, in 8 chunks or more");
            CHECK(pk_asr_transcribe(two, &X4, &o4, on_out, &s2) == 0, "lanes: two run to the end");
            CHECK(same(&s1, &s2), "lanes: every chunk one lane's, token for token, in order");
            forget(&s2);
            s2.stop_after = 3;
            CHECK(pk_asr_transcribe(two, &X4, &o4, on_out, &s2) == 1 && s2.n == 3,
                  "lanes: stopped after three chunks");
            int first = s2.n == 3;
            for (size_t i = 0; first && i < 3; i++)
                first = s2.nt[i] == s1.nt[i] && !memcmp(s2.t[i], s1.t[i], (size_t)s1.nt[i] * sizeof *s1.t[i]);
            CHECK(first, "lanes: stopped, its three chunks the same");
            /* the fast mode, asked for after two's second lane was made */
            forget(&s1), forget(&s2);
            s2.stop_after = 0;
            pk_asr_set_fast_mode(one, 1), pk_asr_set_fast_mode(two, 1);
            CHECK(pk_asr_transcribe(one, &X4, &o4, on_out, &s1) == 0
                      && pk_asr_transcribe(two, &X4, &o4, on_out, &s2) == 0 && same(&s1, &s2),
                  "lanes: the fast mode in every lane, every chunk one lane's");
        }
        forget(&s1), forget(&s2);
        pk_asr_free(one), pk_asr_free(two);
        free(x4);
    }

    /* the recording read a stretch at a time (pk_audio), through a probe:
     * on two lanes, every stretch inside it and no two reads at once, the
     * chunks the same as from memory; a read failing, from the first to the
     * last, failing the run with -1; and the other calls that read, a read
     * failing */
    {
        float *x4 = malloc(4 * n * sizeof *x4);
        pk_asr *two = pk_asr_new(m, 8);
        seen s1 = { 0 }, s2 = { 0 };
        pk_transcribe_opts o4;
        pk_transcribe_defaults(m, &o4);
        o4.max_chunk_s = 10;
        probe p;
        CHECK(x4 && two, "reads: made");
        if (x4 && two) {
            for (int k = 0; k < 4; k++)
                memcpy(x4 + (size_t)k * n, x, n * sizeof *x);
            const pk_audio X4 = pk_audio_floats(x4, 4 * n), P = probed(&p, x4, 4 * n, 0);
            CHECK(pk_asr_transcribe(two, &X4, &o4, on_out, &s1) == 0 && two->lanes == 2
                      && pk_asr_transcribe(two, &P, &o4, on_out, &s2) == 0 && same(&s1, &s2)
                      && !memcmp(s1.retried, s2.retried, sizeof s1.retried),
                  "reads: two lanes' chunks, through a read, the same as from memory");
            const long all = atomic_load(&p.reads);
            CHECK(all > 0 && !atomic_load(&p.bad), "reads: every stretch inside the recording, one at a time");
            int ok = 1;
            for (int q = 0; q <= 4; q++) {
                forget(&s2);
                const pk_audio F = probed(&p, x4, 4 * n, q ? all * q / 4 : 1);
                ok &= pk_asr_transcribe(two, &F, &o4, on_out, &s2) == -1 && !atomic_load(&p.bad);
            }
            CHECK(ok, "reads: a read failing, the first to the last, fails the run");
            const size_t cap = 8 * n / PK_VAD_SAMPLES + 3;
            float *probs = malloc((4 * n / PK_VAD_SAMPLES + 2) * sizeof *probs);
            pk_seg *g = malloc(cap * sizeof *g);
            const pk_audio F = probed(&p, x4, 4 * n, 1);
            CHECK(probs && g && pk_steps_new(two, &F, &o4) == NULL && pk_asr_vad(two, &F, probs) == -1
                      && pk_asr_speech(two, &F, NULL, g, cap) == -1,
                  "reads: pk_steps_new, pk_asr_vad and pk_asr_speech, a read failing");
            free(probs), free(g);
        }
        forget(&s1), forget(&s2);
        pk_asr_free(two);
        free(x4);
    }

    /* the same in steps (pk_steps): the recording four times over in chunks
     * of at most 10 s, with the context and the retry, the jobs handed out
     * as they come and heard last first on transcribers of 3 and 5 threads,
     * against pk_asr_transcribe on one of 4 - every chunk its tokens, as
     * many retried, in order. Then test.wav whole with chunk 0 put back
     * empty, as where the model drops a chunk: its two halves heard again
     * (core/transcribe.c, stretches), one at a time, from the chunk's start
     * to its end, and the chunk their tokens. */
    {
        const int64_t spf = llround(pk_model_frame_seconds(m) * pk_model_rate(m));
        float *x4 = malloc(4 * n * sizeof *x4);
        const pk_audio X4 = pk_audio_floats(x4, 4 * n);
        pk_asr *one = pk_asr_new(m, 4), *h[2] = { pk_asr_new(m, 3), pk_asr_new(m, 5) };
        pk_ftok *want = malloc(4096 * sizeof *want);
        seen s1 = { 0 }, s2 = { 0 }, s3 = { 0 };
        pk_transcribe_opts o4;
        pk_transcribe_defaults(m, &o4);
        o4.max_chunk_s = 10;
        pk_seg got[8];
        long nwant = 0;
        int nst = 0, ok = 0;
        CHECK(x4 && one && h[0] && h[1] && want, "steps: three transcribers");
        if (x4 && one && h[0] && h[1] && want) {
            for (int k = 0; k < 4; k++)
                memcpy(x4 + (size_t)k * n, x, n * sizeof *x);
            pk_steps *st = pk_steps_new(one, &X4, &o4);
            CHECK(pk_asr_transcribe(one, &X4, &o4, on_out, &s1) == 0 && s1.n >= 8,
                  "steps: pk_asr_transcribe runs to the end, in 8 chunks or more");
            CHECK(st && drive(st, h, x4, spf, &s2, 0, want, &nwant, got, &nst, &ok) == 0 && ok,
                  "steps: every chunk handed out once, in order, and taken in order");
            CHECK(same(&s1, &s2) && !memcmp(s1.retried, s2.retried, sizeof s1.retried),
                  "steps: every chunk pk_asr_transcribe's, token for token, as many retried");
            pk_steps_free(st);

            st = pk_steps_new(one, &X, NULL);
            CHECK(st && drive(st, h, x, spf, &s3, 1, want, &nwant, got, &nst, &ok) == 0 && ok,
                  "steps, a chunk dropped: the jobs as before, its retries one at a time");
            CHECK(s3.n > 1 && nst == 2 && s3.retried[0] == 2 && got[0].start == s3.at[0].start
                      && got[0].end == got[1].start && got[1].end == s3.at[0].end,
                  "steps, a chunk dropped: its two halves heard again, from its start to its end");
            CHECK(nwant > 0 && s3.nt[0] == nwant && !memcmp(s3.t[0], want, (size_t)nwant * sizeof *want),
                  "steps, a chunk dropped: the chunk its halves' tokens");
            pk_steps_free(st);
        }
        forget(&s1), forget(&s2), forget(&s3);
        pk_asr_free(one), pk_asr_free(h[0]), pk_asr_free(h[1]);
        free(want);
        free(x4);
    }

    /* pk_steps' edges: max_chunk_s under a second, no samples, and jobs
     * that are not out - a chunk not handed out, one put twice, a retry,
     * a chunk's samples not its own - each refused, and every call after
     * a refusal refused too */
    {
        pk_transcribe_opts oh;
        pk_transcribe_defaults(m, &oh);
        oh.max_chunk_s = 0.5;
        CHECK(pk_steps_new(a, &X, &oh) == NULL, "steps: max_chunk_s under a second, none");
        pk_steps *st = pk_steps_new(a, &X0, NULL);
        pk_job j;
        pk_chunk_out c;
        CHECK(st && pk_steps_chunks(st) == 0 && pk_steps_job(st, &j) == 0 && pk_steps_take(st, &c) == 0,
              "steps: no samples, no jobs, no chunks");
        pk_steps_free(st);
        st = pk_steps_new(a, &X, NULL);
        CHECK(st && pk_steps_job(st, &j) == 1 && j.chunk == 0 && !j.retry, "steps: chunk 0 first");
        pk_steps_free(st);
        pk_heard heard;
        const long nt = pk_asr_run(a, x + j.at.start, (size_t)(j.at.end - j.at.start), NULL, &heard);
        pk_tok *t = malloc(((size_t)(nt > 0 ? nt : 1)) * sizeof *t);     /* past the next call on a */
        if (!t)
            return 1;
        if (nt > 0)
            memcpy(t, heard.toks, (size_t)nt * sizeof *t);
        heard.toks = t;         /* its tokens are all pk_steps_put reads */
        const pk_job later = { 1, 0, j.at }, again = { 0, 1, j.at },
                     moved = { 0, 0, { j.at.start + 1, j.at.end } };
        const struct { const pk_job *bad; int first; const char *what; } refused[] = {
            { &later, 0, "steps: a chunk not handed out, refused, and every call after it" },
            { &j, 1, "steps: a chunk put twice, refused the second time, and every call after it" },
            { &again, 0, "steps: a retry not handed out, refused, and every call after it" },
            { &moved, 0, "steps: a chunk's samples not its own, refused, and every call after it" },
        };
        for (size_t k = 0; k < sizeof refused / sizeof *refused; k++) {
            pk_job h;
            st = pk_steps_new(a, &X, NULL);
            int ok = st && pk_steps_job(st, &h) == 1 && h.chunk == 0;
            if (ok && refused[k].first)
                ok = pk_steps_put(st, &h, &heard) == 0;
            ok = ok && pk_steps_put(st, refused[k].bad, &heard) == -1 && pk_steps_put(st, &h, &heard) == -1
                 && pk_steps_job(st, &h) == -1 && pk_steps_take(st, &c) == -1;
            CHECK(ok, refused[k].what);
            pk_steps_free(st);
        }
        /* a chunk put with the language its model said has it in its
         * heard, where none was asked; put with none, none */
        for (int said = 0; said < 2 && nt > 0; said++) {
            pk_job h;
            int rc, ok = 1;
            st = pk_steps_new(a, &X, NULL);
            while (ok && st && (rc = pk_steps_job(st, &h)) == 1) {
                pk_heard more = heard;
                more.language = said ? "zh" : NULL;
                if (h.chunk || h.retry)
                    ok = pk_asr_run(a, x + h.at.start, (size_t)(h.at.end - h.at.start), NULL, &more) >= 0;
                ok = ok && pk_steps_put(st, &h, &more) == 0;
            }
            ok = ok && st && pk_steps_take(st, &c) == 1 && c.i == 0;
            const char *l = ok ? c.heard.language : NULL;
            CHECK(ok && (said ? l && !strcmp(l, "zh") : !l), "steps: a chunk's language is the one it was put with");
            pk_steps_free(st);
        }
        free(t);
    }

    /* pk_asr_vad: Silero over the transcriber's threads, its last frame of
     * 300 samples padded with silence - pk_vad_probs' bits over a copy
     * padded with zeros, twice over, its stream made new each time; and
     * pk_asr_speech pk_segments' speech from them, Silero's or not */
    {
        const int rate = pk_model_rate(m);
        const size_t nn = (n / PK_VAD_SAMPLES - 1) * PK_VAD_SAMPLES + 300;
        const pk_audio XN = pk_audio_floats(x, nn);
        const size_t frames = (nn + PK_VAD_SAMPLES - 1) / PK_VAD_SAMPLES, cap = 2 * frames + 1;
        float *pad = calloc(frames * PK_VAD_SAMPLES, sizeof *pad);
        float *p1 = malloc(frames * sizeof *p1), *p2 = malloc(frames * sizeof *p2);
        pk_seg *g1 = malloc(cap * sizeof *g1), *g2 = malloc(cap * sizeof *g2);
        pk_vad *v = pk_vad_new(m);
        pk_asr *b = pk_asr_new(m, 6);
        const int made = pad && p1 && p2 && g1 && g2 && v && b;
        CHECK(made, "pk_asr_vad: made");
        if (made) {
            memcpy(pad, x, nn * sizeof *x);
            pk_vad_probs(v, pad, frames, p1);
            int ok = 1;
            for (int k = 0; k < 2; k++)
                ok &= pk_asr_vad(b, &XN, p2) == (long)frames && !memcmp(p1, p2, frames * sizeof *p1);
            CHECK(ok, "pk_asr_vad: every probability pk_vad_probs', twice, the last frame padded with silence");
            pk_seg_params sp;
            pk_seg_defaults(&sp);
            for (int k = 0; k < 2; k++) {
                const size_t ns = pk_segments(p1, frames, rate, (int64_t)nn, &sp, g1, cap);
                const long ns2 = pk_asr_speech(b, &XN, k ? &sp : NULL, g2, cap);
                CHECK(ns > 1 && ns2 == (long)ns && !memcmp(g1, g2, ns * sizeof *g1),
                      k ? "pk_asr_speech: pk_segments' speech, at 32 ms pauses"
                        : "pk_asr_speech: pk_segments' speech, Silero's defaults");
                sp.min_silence_ms = 32;
            }
            CHECK(pk_asr_vad(b, &X0, p2) == 0 && pk_asr_speech(b, &X0, NULL, g2, cap) == 0,
                  "pk_asr_vad: no samples, no frames");
        }
        pk_asr_free(b);
        pk_vad_free(v);
        free(pad), free(p1), free(p2), free(g1), free(g2);
    }

    /* Silero's encoder over a pool (core/vad.c, pk_vad_probs_on): the
     * recording four times over, cut to a block and a frame past a run, so
     * that runs follow runs and the last block is one frame, then a second
     * call that carries the stream on. Every probability pk_vad_probs's. */
    {
        const size_t f1 = 4 * (n / PK_VAD_SAMPLES) / 32 * 32 + 1, f2 = 77;
        float *xs = calloc((f1 + f2) * PK_VAD_SAMPLES, sizeof *xs);
        float *p1 = malloc((f1 + f2) * sizeof *p1), *p2 = malloc((f1 + f2) * sizeof *p2);
        pk_vad *s = pk_vad_new(m), *t = pk_vad_new(m);
        pk_pool *pool = pk_pool_new(8);
        CHECK(xs && p1 && p2 && s && t && pool, "VAD over a pool: made");
        if (xs && p1 && p2 && s && t && pool) {
            for (size_t i = 0; i < (f1 + f2) * PK_VAD_SAMPLES; i++)
                xs[i] = x[i % n];
            pk_vad_probs(s, xs, f1, p1);
            pk_vad_probs(s, xs + f1 * PK_VAD_SAMPLES, f2, p1 + f1);
            pk_vad_probs_on(t, pool, xs, f1, p2);
            pk_vad_probs_on(t, pool, xs + f1 * PK_VAD_SAMPLES, f2, p2 + f1);
            CHECK(!memcmp(p1, p2, (f1 + f2) * sizeof *p1),
                  "VAD over a pool: every probability one thread's, bit for bit");
        }
        pk_pool_free(pool);
        pk_vad_free(s), pk_vad_free(t);
        free(xs), free(p1), free(p2);
    }

    /* the seam, on tokens built for it: a word the cut fell beside written
     * twice, a capital, and words that start apart */
    {
        const char *sp = "\xe2\x96\x81";
        char b[4][16];
        const char *words[4] = { "The", "the", "was", "no" };
        int32_t id[4];
        for (int k = 0; k < 4; k++) {
            snprintf(b[k], sizeof b[k], "%s%s", sp, words[k]);
            id[k] = piece(m, b[k]);
        }
        CHECK(id[0] >= 0 && id[1] >= 0 && id[2] >= 0 && id[3] >= 0, "seam: the model has the test's pieces");
        const int32_t The = id[0], the = id[1], was = id[2], no = id[3];
        const int64_t spf = llround(pk_model_frame_seconds(m) * pk_model_rate(m));
        const pk_seg ch = { 100 * spf, 400 * spf };
        run sr = { 0 };
        sr.m = m;
        sr.t = malloc((8 + SEAM_TOKS) * sizeof *sr.t);
        sr.w = malloc(8 * sizeof *sr.w);
        if (The >= 0 && the >= 0 && was >= 0 && no >= 0 && sr.t && sr.w) {
            /* the last chunk heard "was no" past its cut; this one "The was no" */
            sr.nseam = 2;
            sr.seam[0] = (pk_ftok){ was, 0, 1 };
            sr.seam[1] = (pk_ftok){ no, 0, 1 };
            sr.seam_at[0] = ch.start + 2 * spf;
            sr.seam_at[1] = ch.start + 5 * spf;
            sr.seam_word[0] = 0, sr.seam_word[1] = 1, sr.seam_word[2] = 2;
            sr.t[0] = (pk_ftok){ The, 0, 1 };
            sr.t[1] = (pk_ftok){ was, 3, 1 };
            sr.t[2] = (pk_ftok){ no, 5, 1 };
            int64_t head = 0;
            size_t k = seam(&sr, &ch, 3, &head);
            CHECK(k == 2 && sr.t[0].id == was && sr.t[1].id == no, "seam: the word written twice goes");
            CHECK(head == 3, "seam: the retry kept off the head the last chunk's words cover");
            /* the last chunk heard "the no", this one "The no" */
            sr.seam[0] = (pk_ftok){ the, 0, 1 };
            sr.seam_at[0] = ch.start;
            sr.seam_at[1] = ch.start + 3 * spf;
            sr.t[0] = (pk_ftok){ The, 1, 1 };
            sr.t[1] = (pk_ftok){ no, 3, 1 };
            k = seam(&sr, &ch, 2, &head);
            CHECK(k == 2 && sr.t[0].id == the && sr.t[0].frame == 0 && sr.t[1].id == no,
                  "seam: the first word's case as the last chunk wrote it");
            /* this one's words start apart from the last chunk's */
            sr.t[0] = (pk_ftok){ The, 20, 1 };
            sr.t[1] = (pk_ftok){ was, 22, 1 };
            k = seam(&sr, &ch, 2, &head);
            CHECK(k == 2 && sr.t[0].id == The && sr.t[1].id == was, "seam: words that start apart as they are");
            /* the cut fell in the last chunk's last word, "the", which ends
             * 4 frames into this chunk; this one opens "The no" */
            sr.ntail = 1;
            sr.tail[0] = (pk_ftok){ the, 0, 1 };
            sr.tail_end = ch.start + 4 * spf;
            sr.t[0] = (pk_ftok){ The, 1, 1 };
            sr.t[1] = (pk_ftok){ no, 3, 1 };
            k = repeat(&sr, &ch, 2);
            CHECK(k == 1 && sr.t[0].id == no, "seam: the word the cut fell in, written again, goes");
            /* and so where its capital is Kazakh's Ә or Armenian's Ա: the
             * last chunk ended "әке", this one opens "Әке արամ", and then
             * "արամ" and "Արամ әке", in a vocabulary of those words standing
             * in for GigaAM's */
            {
                static const char *const words[] = { "\xe2\x96\x81\xd3\x98\xd0\xba\xd0\xb5",
                                                     "\xe2\x96\x81\xd3\x99\xd0\xba\xd0\xb5",
                                                     "\xe2\x96\x81\xd4\xb1\xd6\x80\xd5\xa1\xd5\xb4",
                                                     "\xe2\x96\x81\xd5\xa1\xd6\x80\xd5\xa1\xd5\xb4" };
                char text[64];
                uint32_t off[5] = { 0 };
                for (int q = 0; q < 4; q++) {
                    memcpy(text + off[q], words[q], strlen(words[q]));
                    off[q + 1] = off[q] + (uint32_t)strlen(words[q]);
                }
                pk_model alpha = *m;
                alpha.n_pieces = 4, alpha.piece_off = off, alpha.piece_text = text;
                sr.m = &alpha;
                sr.tail[0] = (pk_ftok){ 1, 0, 1 };
                sr.t[0] = (pk_ftok){ 0, 1, 1 };
                sr.t[1] = (pk_ftok){ 3, 3, 1 };
                CHECK(repeat(&sr, &ch, 2) == 1 && sr.t[0].id == 3, "seam: the word again with Kazakh's capital goes");
                sr.tail[0] = (pk_ftok){ 3, 0, 1 };
                sr.t[0] = (pk_ftok){ 2, 1, 1 };
                sr.t[1] = (pk_ftok){ 1, 3, 1 };
                CHECK(repeat(&sr, &ch, 2) == 1 && sr.t[0].id == 1, "seam: the word again with Armenian's capital goes");
                sr.m = m;
                sr.tail[0] = (pk_ftok){ the, 0, 1 };
            }
            sr.t[0] = (pk_ftok){ The, 5, 1 };
            sr.t[1] = (pk_ftok){ no, 7, 1 };
            k = repeat(&sr, &ch, 2);
            CHECK(k == 2 && sr.t[0].id == The, "seam: that word starting after the last chunk's copy stays");
            sr.t[0] = (pk_ftok){ was, 1, 1 };
            k = repeat(&sr, &ch, 2);
            CHECK(k == 2 && sr.t[0].id == was, "seam: another word there stays");
            /* the edge: the last chunk, heard to its cut alone, ended "hand."
             * and this one starts at the cut and opens "And no" */
            char bh[16], bA[16];
            snprintf(bh, sizeof bh, "%sh", sp);
            snprintf(bA, sizeof bA, "%sAnd", sp);
            const int32_t ha = piece(m, bh), nd = piece(m, "and"), stop = piece(m, "."), And = piece(m, bA);
            pk_seg said = { ch.start + 12 * spf, ch.start + 200 * spf };
            sr.lock = pk_lock_new();
            CHECK(ha >= 0 && nd >= 0 && stop >= 0 && And >= 0 && sr.lock, "edge: the model has the test's pieces");
            if (ha >= 0 && nd >= 0 && stop >= 0 && And >= 0 && sr.lock) {
                sr.nedge = 3;
                sr.edge[0] = (pk_ftok){ ha, 0, 1 }, sr.edge[1] = (pk_ftok){ nd, 0, 1 }, sr.edge[2] = (pk_ftok){ stop, 0, 1 };
                sr.edge_cut = ch.start;
                /* a speech chunk after a pause, as AliceBench's chapter 5 has
                 * "with each hand. | And now, which is which?": "And" was said */
                sr.cs = &said, sr.ncs = 1;
                sr.t[0] = (pk_ftok){ And, 2, 1 };
                sr.t[1] = (pk_ftok){ no, 4, 1 };
                head = 0;
                k = cut_word(&sr, &ch, 2, &head);
                CHECK(k == 2 && sr.t[0].id == And && head == 0, "edge: a speech chunk's first word stays, whatever its letters");
                /* a gap's piece, as the song has "misunderstood. | Understood
                 * my role": the end of the word the cut fell in */
                sr.ncs = 0;
                k = cut_word(&sr, &ch, 2, &head);
                CHECK(k == 1 && sr.t[0].id == no && head == 3, "edge: a piece's first word, the end of the last word, goes");
                sr.t[0] = (pk_ftok){ And, EDGE_FRAMES, 1 };
                sr.t[1] = (pk_ftok){ no, EDGE_FRAMES + 2, 1 };
                head = 0;
                k = cut_word(&sr, &ch, 2, &head);
                CHECK(k == 2 && sr.t[0].id == And && head == 0, "edge: that word starting EDGE_FRAMES into the piece stays");
                sr.t[0] = (pk_ftok){ And, EDGE_FRAMES - 1, 1 };
                sr.edge_cut = ch.start - 1;
                k = cut_word(&sr, &ch, 2, &head);
                CHECK(k == 2 && sr.t[0].id == And, "edge: and in a piece that starts past the last chunk's cut");
                sr.edge_cut = ch.start;
                sr.nedge = 1;
                sr.edge[0] = (pk_ftok){ And, 0, 1 };
                k = cut_word(&sr, &ch, 2, &head);
                CHECK(k == 2 && sr.t[0].id == And, "edge: the last word whole again stays");
                sr.nedge = 3;
                sr.edge[0] = (pk_ftok){ ha, 0, 1 };
                k = cut_word(&sr, &ch, 2, &head);
                CHECK(k == 1 && sr.t[0].id == no && head == EDGE_FRAMES, "edge: the end of the last word in the last of those frames goes");
            }
            sr.cs = NULL, sr.ncs = 0, sr.nedge = 0;
            pk_lock_free(sr.lock);
            sr.lock = NULL;
            /* the word starts of a chunk spliced from stretches heard apart:
             * the chunk's own first token where the seam puts it, and a
             * stretch heard again, its first token a word's start after the
             * sort, and the text a space before it where its piece has none,
             * as GigaAM writes a stretch's first ("Gracias,Pues"); a mark
             * that closes the word before it stays with it */
            sr.ws = malloc(8 + SEAM_TOKS);
            sr.st = malloc(8 * sizeof *sr.st);
            CHECK(sr.ws && sr.st, "word starts: memory");
            if (sr.ws && sr.st && nd >= 0 && stop >= 0) {
                sr.ntail = 0, sr.nseam = 2;
                sr.seam[0] = (pk_ftok){ was, 0, 1 };
                sr.seam[1] = (pk_ftok){ no, 0, 1 };
                sr.seam_at[0] = ch.start + 2 * spf;
                sr.seam_at[1] = ch.start + 5 * spf;
                sr.t[0] = (pk_ftok){ no, 5, 1 };
                sr.first = 0, head = 0;
                k = seam(&sr, &ch, 1, &head);
                CHECK(k == 2 && sr.t[0].id == was && sr.t[1].id == no && sr.first == 1,
                      "word starts: the chunk's first token after the last chunk's words the seam puts before it");
                sr.t[0] = (pk_ftok){ the, 0, 1 };
                sr.t[1] = (pk_ftok){ no, 10, 1 };
                sr.n = 2, sr.first = 0;
                starts(&sr);
                sr.st[0][0] = 3, sr.st[0][1] = 9, sr.k = 0;
                const pk_ftok again[2] = { { nd, 0, 1 }, { stop, 1, 1 } };
                const pk_seg at = { ch.start + 3 * spf, ch.start + 9 * spf };
                CHECK(!heard_again(&sr, &at, again, 2), "word starts: heard again");
                finish(&sr);
                CHECK(sr.n == 4 && sr.t[1].id == nd && sr.ws[0] && sr.ws[1] && !sr.ws[2] && !sr.ws[3],
                      "word starts: the chunk's first token and the stretch's, sorted with them");
                pk_hbuf hb = { 0 };
                pk_heard h;
                CHECK(!pk_heard_of(m, "en", sr.t, 4, sr.ws, &hb, &h) && h.n_words == 3 && h.text
                          && !strcmp(h.text, "the and. no"),
                      "word starts: the stretch's first word apart, with a space before it");
                CHECK(!pk_heard_of(m, "en", sr.t, 4, NULL, &hb, &h) && h.n_words == 2 && h.text
                          && !strcmp(h.text, "theand. no"),
                      "word starts: none given, the low level's words");
                sr.ws[2] = 1;
                CHECK(!pk_heard_of(m, "en", sr.t, 4, sr.ws, &hb, &h) && h.n_words == 3 && h.text
                          && !strcmp(h.text, "the and. no"),
                      "word starts: a closing mark at one stays with the word before it");
                pk_hbuf_free(&hb);
            }
            /* a GigaAM stretch heard again that ends with the words the chunk
             * writes from the stretch's end, starting within RETRY_SAME_S
             * before them, as "Weil man | Weil man eigentlich" and "Señora
             * Pres | Señora Presidenta": those go. The pieces are v2's, its
             * model's copy marked as GigaAM's standing in. */
            char bthere[16];
            snprintf(bthere, sizeof bthere, "%sthere", sp);
            const int32_t there = piece(m, bthere);
            CHECK(there >= 0, "same words: the model has the test's pieces");
            pk_model gm = *m;
            static char ga_mark;
            gm.ga = (pk_gigaamw *)(void *)&ga_mark;
            sr.m = &gm;
            if (sr.ws && sr.st && there >= 0) {
                const pk_ftok own[3] = { { the, 0, 1 }, { was, 20, 1 }, { no, 22, 1 } };
                const pk_seg at = { ch.start + 3 * spf, ch.start + 20 * spf };
                struct {
                    pk_ftok t[3];
                    int n;
                    size_t kept;
                    const char *what;
                } c[] = {
                    { { { The, 10, 1 }, { was, 12, 1 }, { no, 14, 1 } }, 3, 1, "same words: the chunk's next two go" },
                    { { { The, 10, 1 }, { was, 12, 1 } }, 2, 1, "same words: the chunk's next goes" },
                    { { { The, 10, 1 }, { no, 12, 1 } }, 2, 2, "same words: another word stays" },
                    { { { was, 10, 1 }, { The, 12, 1 } }, 2, 2, "same words: the chunk's word, not last, stays" },
                    /* 17 of GigaAM's 40 ms frames before it, 0.68 s */
                    { { { was, 0, 1 } }, 1, 1, "same words: a copy starting further before the chunk's stays" },
                };
                for (size_t q = 0; q < sizeof c / sizeof c[0]; q++) {
                    memcpy(sr.t, own, sizeof own);
                    sr.n = sr.own = 3, sr.first = 0;
                    starts(&sr);
                    sr.st[0][0] = 3, sr.st[0][1] = 20, sr.k = 0;
                    const int64_t budget = sr.budget;
                    CHECK(!heard_again(&sr, &at, c[q].t, c[q].n) && sr.n == 3 + c[q].kept
                              && sr.t[3].id == c[q].t[0].id && sr.budget == budget,
                          c[q].what);
                }
                /* the start of the chunk's next word, of EDGE_LETTERS letters
                 * or more: "the" of "there" */
                const pk_ftok own2[2] = { { the, 0, 1 }, { there, 20, 1 } };
                const pk_ftok cut[2] = { { was, 10, 1 }, { the, 12, 1 } };
                memcpy(sr.t, own2, sizeof own2);
                sr.n = sr.own = 2, sr.k = 0;
                CHECK(!heard_again(&sr, &at, cut, 2) && sr.n == 3 && sr.t[2].id == was,
                      "same words: the start of the chunk's next word goes");
                /* a stretch's decode that ends in a space with no word after it */
                const int32_t space = piece(m, sp);
                CHECK(space >= 0, "same words: the model has a space of its own");
                const pk_ftok spaced[3] = { { was, 10, 1 }, { the, 12, 1 }, { space, 13, 1 } };
                memcpy(sr.t, own2, sizeof own2);
                sr.n = sr.own = 2, sr.k = 0;
                CHECK(space >= 0 && !heard_again(&sr, &at, spaced, 3) && sr.n == 3 && sr.t[2].id == was,
                      "same words: past a space that ends the stretch");
                /* all of a stretch the chunk's: heard for nothing */
                const pk_ftok all[1] = { { there, 12, 1 } };
                memcpy(sr.t, own2, sizeof own2);
                sr.n = sr.own = 2, sr.k = 0, sr.budget = 1000 * spf;
                CHECK(!heard_again(&sr, &at, all, 1) && sr.n == 2 && sr.budget == 1000 * spf - 17 * spf,
                      "same words: a stretch with none of its own is charged to the budget");
                sr.budget = 0;
                /* Parakeet's stretches stay whole */
                sr.m = m;
                memcpy(sr.t, own, sizeof own);
                sr.n = sr.own = 3, sr.k = 0;
                CHECK(!heard_again(&sr, &at, c[0].t, c[0].n) && sr.n == 6, "same words: Parakeet's stay");
            }
            sr.m = m;
            /* the marks scripts of their own have are no letters: as one,
             * "です。" and "です" were two words where a chunk was cut */
            CHECK(punct_char(0x3002) && punct_char(0x3001) && punct_char(0xFF1F) && punct_char(0x61F)
                      && !punct_char(0x3067) && !punct_char('a') && !punct_char(0),
                  "marks: 。 、 ？ and Arabic's ؟ are no letters");
            /* a stretch heard again up to the chunk's mark, a word's mark
             * written late (stretches): the stretch's own closing mark goes
             * and the chunk's stays, as GigaAM's "полярная ночь., когда"
             * became "полярная ночь, когда", and so does a lone space it
             * ends in, which left the chunk's mark a word of its own
             * ("რომ , გამოთქმა"); where the chunk writes no mark at the
             * stretch's end, the stretch's stays */
            const int32_t comma = piece(m, ","), lone = piece(m, sp);
            CHECK(comma >= 0 && lone >= 0, "late marks: the model has a comma and a space");
            /* such a lone space and the mark it took are a word with no
             * letter: said is where it ends, and no stretch runs from the
             * space to the mark as from a word's letters (stretches) */
            if (comma >= 0 && lone >= 0 && the >= 0) {
                const pk_ftok sm[3] = { { the, 0, 1 }, { lone, 5, 1 }, { comma, 9, 1 } };
                pk_fword fw[3];
                CHECK(pk_fwords(m, sm, 3, fw) == 2 && pk_fword_letters(m, sm, &fw[0]) == 0
                          && pk_fword_letters(m, sm, &fw[1]) == -1,
                      "late marks: a lone space is no word's letter");
            }
            if (sr.ws && sr.st && comma >= 0 && lone >= 0 && nd >= 0 && stop >= 0) {
                const pk_ftok own[3] = { { the, 0, 1 }, { comma, 9, 1 }, { no, 10, 1 } };
                const pk_ftok again[2] = { { nd, 0, 1 }, { stop, 2, 1 } };
                pk_hbuf hb = { 0 };
                pk_heard h;
                memcpy(sr.t, own, sizeof own);
                sr.n = sr.own = 3, sr.first = 0, sr.k = 0;
                starts(&sr);
                sr.st[0][0] = 1, sr.st[0][1] = 9;
                const pk_seg up = { ch.start + 1 * spf, ch.start + 9 * spf };
                CHECK(!heard_again(&sr, &up, again, 2) && sr.n == 4, "late marks: up to the chunk's mark, the stretch's goes");
                finish(&sr);
                CHECK(!pk_heard_of(m, "en", sr.t, (long)sr.n, sr.ws, &hb, &h) && h.text
                          && !strcmp(h.text, "the and, no"),
                      "late marks: the chunk's mark after the stretch's words");
                const pk_ftok spaced[2] = { { nd, 0, 1 }, { lone, 2, 1 } };
                memcpy(sr.t, own, sizeof own);
                sr.n = sr.own = 3, sr.k = 0;
                starts(&sr);
                CHECK(!heard_again(&sr, &up, spaced, 2) && sr.n == 4, "late marks: a lone space before the chunk's mark goes");
                finish(&sr);
                CHECK(!pk_heard_of(m, "en", sr.t, (long)sr.n, sr.ws, &hb, &h) && h.text
                          && !strcmp(h.text, "the and, no"),
                      "late marks: the chunk's mark on the stretch's last word");
                memcpy(sr.t, own, sizeof own);
                sr.t[1].frame = 1;
                sr.n = sr.own = 3, sr.k = 0;
                starts(&sr);
                sr.st[0][0] = 2, sr.st[0][1] = 10;
                const pk_seg to = { ch.start + 2 * spf, ch.start + 10 * spf };
                CHECK(!heard_again(&sr, &to, again, 2) && sr.n == 5, "late marks: up to the next word, the stretch's stays");
                finish(&sr);
                CHECK(!pk_heard_of(m, "en", sr.t, (long)sr.n, sr.ws, &hb, &h) && h.text
                          && !strcmp(h.text, "the, and. no"),
                      "late marks: the stretch's mark before the next word");
                pk_hbuf_free(&hb);
            }
            free(sr.ws);
            free(sr.st);
            sr.ws = NULL, sr.st = NULL, sr.n = 0;
            /* the retry's level: speech between two words in a chunk 6 dB
             * under the recording's, 0.6 dB under the chunk's and then 4.5 */
            pk_seg speech = { ch.start, ch.start + 250 * spf };
            float *xs = malloc((size_t)ch.end * sizeof *xs);
            sr.bufcap = (size_t)(ch.end - ch.start);
            sr.buf = malloc(sr.bufcap * sizeof *sr.buf);
            sr.st = malloc(8 * sizeof *sr.st);
            sr.text = malloc(sr.textcap = 256);
            const float level[2] = { 0.09f, 0.05f };
            for (int q = 0; q < 2 && xs && sr.buf && sr.st && sr.text; q++) {
                for (int64_t j = 0; j < ch.end; j++) {
                    const int64_t f = (j - ch.start) / spf;
                    xs[j] = j < ch.start || f >= 250 ? 0 : f >= 100 && f < 200 ? level[q] : 0.1f;
                }
                sr.x = pk_audio_floats(xs, (size_t)ch.end), sr.sp = &speech, sr.ns = 1;
                sr.floor = 0.04 * RETRY_LEVEL;
                sr.t[0] = (pk_ftok){ the, 0, 100 };
                sr.t[1] = (pk_ftok){ no, 200, 50 };
                const long ns = stretches(&sr, &ch, sr.t, 2, 0, 0, INT64_MAX);
                if (q == 0)
                    CHECK(ns == 1 && sr.st[0][0] == 100 && sr.st[0][1] == 200,
                          "retry: speech near its chunk's, under the recording's, heard again");
                else
                    CHECK(ns == 0, "retry: speech under its chunk's too, not");
                /* before the recording's end, its level not known: either may be */
                CHECK(stretches(&sr, &ch, sr.t, 2, 0, 1, INT64_MAX) == 1, "retry: a stretch there may be, at any level");
                /* and with no segment final yet, the silence past the words as well */
                sr.ns = 0;
                CHECK(stretches(&sr, &ch, sr.t, 2, 0, 1, ch.start) == 2, "retry: and where the speech is not known yet");
                sr.ns = 1;
                if (q == 0 && comma >= 0 && stop >= 0) {
                    /* a word's mark written long after its letters, just
                     * before the next word, as GigaAM writes one at the end
                     * of speech it dropped ("возраста," its comma 10.12 s
                     * after its letters): the time between is a stretch, up
                     * to the mark, where measured from the word's end there
                     * was none */
                    sr.t[0] = (pk_ftok){ the, 0, 50 };
                    sr.t[1] = (pk_ftok){ comma, 199, 1 };
                    sr.t[2] = (pk_ftok){ no, 200, 50 };
                    CHECK(stretches(&sr, &ch, sr.t, 3, 0, 0, INT64_MAX) == 1 && sr.st[0][0] == 50
                              && sr.st[0][1] == 199,
                          "retry: from a word's letters to its late mark, heard again");
                    /* a mark beside its letters, as nearly all are: from its end */
                    sr.t[1] = (pk_ftok){ comma, 52, 1 };
                    CHECK(stretches(&sr, &ch, sr.t, 3, 0, 0, INT64_MAX) == 1 && sr.st[0][0] == 53
                              && sr.st[0][1] == 200,
                          "retry: past a mark beside its letters, from its end");
                    /* a sentence's mark 1.5 s after its letters: 2 s of
                     * speech before it, as inside a sentence, and the 1 s
                     * after a sentence's end from the mark on */
                    sr.t[1] = (pk_ftok){ stop, 69, 1 };
                    CHECK(stretches(&sr, &ch, sr.t, 3, 0, 0, INT64_MAX) == 1 && sr.st[0][0] == 70
                              && sr.st[0][1] == 200,
                          "retry: before a sentence's late mark, 2 s of speech");
                }
            }
            free(xs);
            free(sr.buf);
            free(sr.st);
            free(sr.text);
        }
        free(sr.t);
        free(sr.w);
    }

    /* a chunk the seam lengthens: its first word the last chunk's sixth
     * past its cut, the five before it put back before it (seam), so 63
     * tokens become 68 words, which take_chunk's buffers hold (stretches
     * counts them all); sized for the chunk's own tokens alone, 64 words,
     * under ASan pk_fwords wrote past them */
    {
        const char *sp = "\xe2\x96\x81";
        char b[3][16];
        const char *words[3] = { "the", "was", "no" };
        int32_t id[3];
        for (int k = 0; k < 3; k++) {
            snprintf(b[k], sizeof b[k], "%s%s", sp, words[k]);
            id[k] = piece(m, b[k]);
        }
        const int64_t spf = llround(pk_model_frame_seconds(m) * pk_model_rate(m));
        pk_seg ch = { 100 * spf, 400 * spf };
        run sr = { 0 };
        sr.m = m;
        sr.c = sr.win = &ch, sr.nc = 1, sr.ctx = 1;
        sr.lock = pk_lock_new();
        CHECK(id[0] >= 0 && id[1] >= 0 && id[2] >= 0 && sr.lock, "seam's length: the model has the test's pieces");
        if (id[0] >= 0 && id[1] >= 0 && id[2] >= 0 && sr.lock) {
            sr.nseam = 6;
            for (int q = 0; q < 6; q++) {
                sr.seam[q] = (pk_ftok){ q < 5 ? id[0] : id[2], 0, 1 };
                sr.seam_at[q] = ch.start + (q < 5 ? 2 * q : 20) * spf;
                sr.seam_word[q + 1] = q + 1;
            }
            pk_ftok toks[63];
            toks[0] = (pk_ftok){ id[2], 20, 1 };
            for (int q = 1; q < 63; q++)
                toks[q] = (pk_ftok){ id[q % 2], 20 + q, 1 };
            CHECK(!take_chunk(&sr, toks, 63) && sr.n == 68 && sr.t[0].id == id[0] && sr.t[5].id == id[2]
                      && sr.t[6].id == id[1],
                  "seam's length: the last chunk's five words before the chunk's first");
            CHECK(sr.wcap >= sr.n && sr.stcap >= sr.n + 2,
                  "seam's length: room for a word and a stretch before each of its tokens and after them");
        }
        pk_lock_free(sr.lock);
        free(sr.t), free(sr.ws), free(sr.w), free(sr.st), free(sr.text);
    }

    /* the cuts as the recording comes: its probabilities in runs of any
     * length give pk_segments' segments and pk_chunks_past's chunks of the
     * whole recording, each chunk cut with only what has been heard */
    {
        enum { FR = 3000 };
        static float pr[FR], au[FR * PK_VAD_SAMPLES];
        static pk_seg sp[2 * FR + 1], cs[2 * FR + 1], want[4 * FR + 4], wwin[4 * FR + 4];
        const int rate = pk_model_rate(m);
        uint64_t rs = 0x9E3779B97F4A7C15ull;
#define RND() cut_rnd(&rs)
        int ok_sp = 1, ok_c = 1, ok_early = 1;
        size_t early = 0, cases = 0, cut = 0;
        for (int it = 0; it < 4000; it++) {
            const size_t nf = 1 + RND() % (it % 8 ? 400 : FR);
            const int64_t N = (int64_t)(nf - 1) * PK_VAD_SAMPLES + 1 + RND() % PK_VAD_SAMPLES;
            /* speech and silence in runs, some long, and the samples loud
             * in part, so that a gap's pieces are kept and left out */
            for (size_t i = 0, on = 0; i < nf; on = !on)
                for (size_t most = RND() % 4 ? 12 : 300, k = 1 + RND() % most; k && i < nf; k--, i++) {
                    const uint32_t odd = RND() % 16;
                    pr[i] = odd ? (on ? 0.9f : 0.05f) : (float)(RND() % 1000) / 1000;
                }
            const size_t quiet0 = RND() % (size_t)N;
            const size_t quiet1 = quiet0 + RND() % (size_t)N;
            for (int64_t j = 0; j < N; j++)
                au[j] = (size_t)j >= quiet0 && (size_t)j < quiet1 ? 0 : (j & 1 ? 0.3f : -0.3f);
            const pk_audio AU = pk_audio_floats(au, (size_t)N);
            const double secs[] = { 30.72, 12, 5, 2 };
            pk_transcribe_opts co;
            pk_transcribe_defaults(m, &co);
            co.max_chunk_s = secs[RND() % 4];
            co.context = RND() % 4 != 0;
            run *c = run_new(a, &AU, &co);
            if (!c)
                break;
            /* the whole recording's, as pk_steps_new had them before */
            pk_seg_params p;
            pk_seg_defaults(&p);
            p.max_speech_s = co.max_chunk_s - (double)c->ctx / rate - 2 * p.speech_pad_ms / 1000 - 0.1;
            const size_t nsp = pk_segments(pr, nf, rate, N, &p, sp, 2 * FR + 1);
            p.min_silence_ms = CUT_SILENCE_MS;
            const size_t ncs = pk_segments(pr, nf, rate, N, &p, cs, 2 * FR + 1);
            const long nw = pk_chunks_past(&AU, cs, ncs, c->max_len, c->ctx, (int64_t)(CONTEXT_PAUSE_S * rate), want, wwin);
            /* and as they come */
            int bad = 0;
            for (size_t f = 0; f < nf && !bad;) {
                const size_t most = RND() % 3 ? 4 : 200;
                size_t k = 1 + RND() % most;
                k = k < nf - f ? k : nf - f;
                const int end = f + k == nf;
                c->heard = end ? N : (int64_t)(f + k) * PK_VAD_SAMPLES;
                c->ended = end;
                c->length = end ? N : 0;
                bad = cut_frames(c, pr + f, k, end) || cut_chunks(c);
                f += k;
                if (!end) {
                    early += c->nc;
                    /* a chunk cut before the end is heard in samples there already */
                    for (size_t q = 0; q < c->nc; q++)
                        ok_early &= c->win[q].end <= c->heard;
                }
            }
            ok_sp &= !bad && c->ns == nsp && !memcmp(c->sp, sp, nsp * sizeof *sp) && c->ncs == ncs
                     && !memcmp(c->cs, cs, ncs * sizeof *cs);
            ok_c &= !bad && c->cut_over && (long)c->nc == nw && !memcmp(c->c, want, (size_t)nw * sizeof *want)
                    && !memcmp(c->win, wwin, (size_t)nw * sizeof *wwin);
            cut += c->nc;
            cases++;
            pk_steps_free(c);
        }
#undef RND
        CHECK(cases == 4000 && ok_sp, "the cuts: the segments as they come are pk_segments'");
        CHECK(ok_c, "the cuts: the chunks as they come are pk_chunks_past's");
        CHECK(ok_early && early > 1000 && cut > 4000, "the cuts: chunks are cut before the end, from what has been heard");
    }

    /* and the transcriber is whole after a stop */
    CHECK(pk_asr_transcribe(a, &X, &o, on_out, &r) == 0 && same(&r, &lo), "after a stop: the same");
    forget(&r);

    o.max_chunk_s = 0.5;
    CHECK(pk_asr_transcribe(a, &X, &o, on_out, &r) == -1 && r.n == 0, "max_chunk_s under a second: -1");
    CHECK(pk_asr_transcribe(a, &X0, NULL, on_out, &r) == 0 && r.n == 0, "no samples: no chunks");

    if (!fails)
        printf("transcheck: %zu chunks the low-level path's, a stop, two lanes one's, reads a stretch at a time "
               "memory's, the steps pk_asr_transcribe's, a pool's VAD one thread's, the retry's and the seam's parts, "
               "the cuts as they come the whole recording's: ok\n",
               lo.n);
    forget(&hi), forget(&lo);
    pk_asr_free(a);
    pk_model_free(m);
    free(x);
    return fails != 0;
}
