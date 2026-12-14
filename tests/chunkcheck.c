/* chunkcheck: pk_chunks (core/asr.c) on recordings built for it.
 *
 * On 1000 random layouts of speech segments, each over audio that is
 * silent, audible throughout, and silent and audible by turns, and on the
 * cases at each rule's edge, it holds:
 *
 *   speech   the chunks that hold speech segments are the same whatever the
 *            audio, every segment in one of them, and over silent audio they
 *            are all there is: the speech is cut as it was before the gaps
 *            between it were transcribed
 *   gaps     every other chunk is one of the fewest equal pieces, of at most
 *            max_len, of the stretch between two speech chunks (or before
 *            the first, after the last), and a piece is a chunk exactly when
 *            it is 3 s or longer and audible: a 32 ms frame of it, counted
 *            from its start, with a mean square over 1e-5
 *   cover    over audible audio, the stretches no chunk covers are each
 *            shorter than 3 s
 *   short    a recording that fits in max_len is one chunk, the whole of it,
 *            if it has speech, and a gap if it has none
 *   past     pk_chunks_past with no context is pk_chunks; with 2 s, each
 *            chunk is heard in itself and, past a cut in a silence under a
 *            second, 2 s more or to the recording's end, in no more than
 *            max_len where the chunk leaves room, and every segment is
 *            still in one chunk; a gap's pieces are of at most max_len -
 *            2 s, each heard 2 s past its cut or to the end of what the
 *            next speech chunk is heard in, and one of 1 to 3 s is a chunk
 *            exactly when it is audible and has the whole 2 s past it
 *   reads    every stretch the chunking reads is inside the recording, and a
 *            read failing, wherever it falls among them, fails the chunking:
 *            -1, never fewer chunks
 *
 * The numbers - 3 s, 1e-5 over 32 ms, a sample that is not finite read as
 * 0 - are AGENT_NOTES.md's ("Between the speech") and piquito.h's.
 */
#include "piquito.h"
#include "asr.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RATE    16000
#define GAP_MIN (3 * RATE)
#define LONGEST (400 * RATE)       /* a layout's recording at most */

static int fails;
static long cases;

#define FAIL(...)                                                                \
    do {                                                                         \
        if (++fails <= 20) {                                                     \
            printf("chunkcheck: FAIL ");                                         \
            printf(__VA_ARGS__);                                                 \
            putchar('\n');                                                       \
        }                                                                        \
    } while (0)

static uint64_t state = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
    state = state * 6364136223846793005ull + 1442695040888963407ull;
    return (uint32_t)(state >> 33);
}
static int64_t between(int64_t lo, int64_t hi) { return lo + (int64_t)(rnd() % (uint32_t)(hi - lo + 1)); }

/* some 32 ms frame of x[a, b), counted from a, has a mean square over 1e-5 */
static int audible(const float *x, int64_t a, int64_t b) {
    for (int64_t i = a; i < b; i += PK_VAD_SAMPLES) {
        int64_t e = i + PK_VAD_SAMPLES < b ? i + PK_VAD_SAMPLES : b;
        double ss = 0;
        for (int64_t j = i; j < e; j++) {
            double v = isfinite(x[j]) ? x[j] : 0;
            ss += v * v;
        }
        if (ss > 1e-5 * (double)(e - i))
            return 1;
    }
    return 0;
}

static int holds_speech(pk_seg c, const pk_seg *s, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (s[i].start >= c.start && s[i].end <= c.end)
            return 1;
    return 0;
}

/* x read as a pk_audio, each read checked: inside x and not empty; with
 * fail_at, that read and every one after it failing */
typedef struct {
    const float *x;
    int64_t n;
    long reads, bad, fail_at;
} reader;

static int reader_read(void *arg, int64_t at, float *out, size_t count) {
    reader *r = arg;
    r->reads++;
    if (at < 0 || count == 0 || at > r->n || (uint64_t)(r->n - at) < count) {
        r->bad++;
        return -1;
    }
    memcpy(out, r->x + at, count * sizeof *out);
    return r->fail_at && r->reads >= r->fail_at ? -1 : 0;
}

/* pk_chunks over x; the chunks, their count in *nc, checked for what any
 * answer must be: in order, apart, inside the recording, none empty or
 * longer than max_len, no more than the room piquito.h promises */
static pk_seg *chunks(const float *x, const pk_seg *s, size_t n, int64_t total, int64_t max_len, size_t *nc,
                      const char *what) {
    size_t room = 2 * n + 2 + (size_t)(total / max_len);
    pk_seg *c = malloc(room * sizeof *c);
    reader r = { x, total, 0, 0, 0 };
    const pk_audio X = { total, reader_read, &r, NULL };
    const long lc = pk_chunks(&X, s, n, max_len, c);
    *nc = lc > 0 ? (size_t)lc : 0;
    cases++;
    if (lc < 0 || r.bad)
        FAIL("%s: pk_chunks %ld, %ld reads outside the recording", what, lc, r.bad);
    if (*nc > room)
        FAIL("%s: %zu chunks, room for %zu", what, *nc, room);
    for (size_t i = 0; i < *nc && i < room; i++)
        if (c[i].start < (i ? c[i - 1].end : 0) || c[i].end > total || c[i].end <= c[i].start
            || c[i].end - c[i].start > max_len)
            FAIL("%s: chunk %zu of %zu is %lld..%lld", what, i, *nc, (long long)c[i].start, (long long)c[i].end);
    return c;
}

/* The end of what the first speech chunk after chunk i is heard in, or
 * the recording's end */
static int64_t next_heard(const pk_seg *s, size_t n, const pk_seg *c, const pk_seg *w, size_t nc, size_t i,
                          int64_t total) {
    for (size_t j = i + 1; j < nc; j++)
        if (holds_speech(c[j], s, n))
            return w[j].end;
    return total;
}

/* The speech chunks and the gaps between them over x: c's chunks that hold
 * no segment must be exactly each gap's audible pieces of 3 s and more, of
 * at most max_len; with ctx, of at most max_len - ctx, and those under 3 s
 * too, of 1 s or more, that have ctx to hear past them (w, what each is
 * heard in) */
static void gaps_are_pieces(const float *x, const pk_seg *s, size_t n, int64_t total, int64_t max_len,
                            int64_t ctx, const pk_seg *c, const pk_seg *w, size_t nc, const char *what) {
    size_t k = 0;
    int64_t from = 0;
    for (size_t i = 0; i <= nc; i++) {
        if (i < nc && !holds_speech(c[i], s, n))
            continue;
        int64_t to = i < nc ? c[i].start : total;
        const int64_t lim = i < nc ? w[i].end : total;
        if (to > from) {
            int64_t m = (to - from + (max_len - ctx) - 1) / (max_len - ctx);
            for (int64_t p = 0; p < m; p++) {
                int64_t a = from + (to - from) * p / m, b = from + (to - from) * (p + 1) / m;
                if ((b - a < GAP_MIN && !(ctx && b - a >= RATE && b + ctx <= lim)) || !audible(x, a, b))
                    continue;
                while (k < nc && holds_speech(c[k], s, n))
                    k++;
                cases++;
                if (k >= nc || c[k].start != a || c[k].end != b) {
                    FAIL("%s: the gap %lld..%lld's piece %lld..%lld is not a chunk", what, (long long)from,
                         (long long)to, (long long)a, (long long)b);
                    return;
                }
                k++;
            }
        }
        if (i < nc)
            from = c[i].end;
    }
    while (k < nc && holds_speech(c[k], s, n))
        k++;
    cases++;
    if (k != nc)
        FAIL("%s: chunk %zu, %lld..%lld, is neither speech nor a gap's piece", what, k, (long long)c[k].start,
             (long long)c[k].end);
}

/* pk_chunks_past over x, against pk_chunks' c0 */
static void past_case(const float *x, const pk_seg *s, size_t n, int64_t total, int64_t max_len,
                      const pk_seg *c0, size_t n0, const char *what) {
    const int64_t ctx = 2 * RATE, pause = RATE;
    size_t room = 2 * n + 2 + (size_t)(total / (max_len - ctx));
    pk_seg *c = malloc(room * sizeof *c), *w = malloc(room * sizeof *w);
    reader r = { x, total, 0, 0, 0 };
    const pk_audio X = { total, reader_read, &r, NULL };
    long lc = pk_chunks_past(&X, s, n, max_len, 0, pause, c, w);
    size_t nc = lc > 0 ? (size_t)lc : 0;
    cases++;
    if (lc < 0 || nc != n0 || memcmp(c, c0, nc * sizeof *c) || memcmp(w, c0, nc * sizeof *w))
        FAIL("%s: with no context, not pk_chunks' chunks", what);
    lc = pk_chunks_past(&X, s, n, max_len, ctx, pause, c, w);
    nc = lc > 0 ? (size_t)lc : 0;
    cases++;
    if (lc < 0 || r.bad)
        FAIL("%s: pk_chunks_past %ld, %ld reads outside the recording", what, lc, r.bad);
    if (nc > room)
        FAIL("%s: %zu chunks past, room for %zu", what, nc, room);
    for (size_t i = 0; i < nc && i < room; i++) {
        cases++;
        if (c[i].start < (i ? c[i - 1].end : 0) || c[i].end > total || c[i].end <= c[i].start
            || w[i].start != c[i].start || w[i].end < c[i].end || w[i].end > total
            || (total > max_len && w[i].end - w[i].start > max_len)) {
            FAIL("%s: chunk %zu, %lld..%lld, heard in %lld..%lld", what, i, (long long)c[i].start,
                 (long long)c[i].end, (long long)w[i].start, (long long)w[i].end);
            continue;
        }
        /* the silence the cut falls in, after the chunk's last segment */
        int64_t gap = INT64_MAX;
        if (holds_speech(c[i], s, n)) {
            size_t j = 0;
            while (j < n && s[j].end <= c[i].end)
                j++;
            if (j > 0 && j < n)
                gap = s[j].start - s[j - 1].end;
        }
        int64_t want = gap < pause ? (total - c[i].end < ctx ? total - c[i].end : ctx) : 0;
        if (!holds_speech(c[i], s, n)) {  /* a gap's piece: to the next speech chunk's end at most */
            const int64_t lim = next_heard(s, n, c, w, nc, i, total);
            want = lim - c[i].end < ctx ? lim - c[i].end : ctx;
        }
        cases++;
        if (w[i].end - c[i].end != want && !(w[i].end == c[i].end && c[i].end - c[i].start + want > max_len))
            FAIL("%s: chunk %zu heard %lld past its cut, not %lld", what, i, (long long)(w[i].end - c[i].end),
                 (long long)want);
    }
    for (size_t i = 0; i < n; i++) {
        size_t in = 0;
        for (size_t j = 0; j < nc; j++)
            in += s[i].start >= c[j].start && s[i].end <= c[j].end;
        cases++;
        if (in != 1)
            FAIL("%s: past, segment %zu is in %zu chunks", what, i, in);
    }
    if (nc <= room && total > max_len)
        gaps_are_pieces(x, s, n, total, max_len, ctx, c, w, nc, what);
    free(c);
    free(w);
}

/* the three recordings a layout is heard over, LONGEST samples each:
 * silence, a tone, and the tone by turns with silence (layout_case's) */
static float *quiet, *loud, *mixed;

static void layout_case(int it) {
    const int64_t max_len = it % 3 ? 30 * RATE : between(6 * RATE, 60 * RATE);
    pk_seg s[8];
    size_t n = 0;
    int64_t at = between(0, 20 * RATE);
    size_t want = rnd() % 4 == 0 ? 0 : 1 + rnd() % 6;
    while (n < want) {
        /* now and then a segment as long as a chunk allows, up to 30 s */
        int64_t most = max_len - RATE / 4 < 30 * RATE ? max_len - RATE / 4 : 30 * RATE;
        int64_t len = rnd() % 8 ? between(RATE / 4, most < 10 * RATE ? most : 10 * RATE) : between(most / 2, most);
        s[n].start = at;
        s[n].end = at + len;
        n++;
        uint32_t kind = rnd() % 3;
        at += len + (kind == 0 ? between(0, 2 * RATE) : kind == 1 ? between(2 * RATE, 10 * RATE)
                                                                  : between(10 * RATE, 30 * RATE));
    }
    const int64_t total = n ? s[n - 1].end + between(0, 20 * RATE) : between(1, 120 * RATE);
    for (int64_t i = 0; i < total;) {
        int64_t len = between(RATE / 10, 40 * RATE), on = rnd() % 2;
        for (int64_t j = i; j < i + len && j < total; j++)
            mixed[j] = on ? loud[j] : 0;
        i += len;
    }
    char what[64];
    snprintf(what, sizeof what, "layout %d", it);

    size_t nq, nl, nm;
    pk_seg *cq = chunks(quiet, s, n, total, max_len, &nq, what);
    pk_seg *cl = chunks(loud, s, n, total, max_len, &nl, what);
    pk_seg *cm = chunks(mixed, s, n, total, max_len, &nm, what);

    /* speech: over silence, only speech chunks; the same ones over any audio */
    for (size_t i = 0; i < nq; i++) {
        cases++;
        if (!holds_speech(cq[i], s, n))
            FAIL("%s: over silence, chunk %zu holds no speech", what, i);
    }
    const pk_seg *by[2] = { cl, cm };
    const size_t nby[2] = { nl, nm };
    for (int v = 0; v < 2; v++) {
        size_t j = 0;
        for (size_t i = 0; i < nby[v]; i++) {
            if (!holds_speech(by[v][i], s, n))
                continue;
            cases++;
            if (j >= nq || by[v][i].start != cq[j].start || by[v][i].end != cq[j].end) {
                FAIL("%s: speech chunk %zu is not the one over silence", what, i);
                break;
            }
            j++;
        }
        cases++;
        if (j != nq)
            FAIL("%s: %zu speech chunks, %zu over silence", what, j, nq);
    }
    for (size_t i = 0; i < n; i++) {
        size_t in = 0;
        for (size_t j = 0; j < nq; j++)
            in += s[i].start >= cq[j].start && s[i].end <= cq[j].end;
        cases++;
        if (in != 1)
            FAIL("%s: segment %zu is in %zu chunks", what, i, in);
    }

    /* gaps */
    gaps_are_pieces(loud, s, n, total, max_len, 0, cl, cl, nl, what);
    gaps_are_pieces(mixed, s, n, total, max_len, 0, cm, cm, nm, what);

    /* past */
    past_case(quiet, s, n, total, max_len, cq, nq, what);
    past_case(mixed, s, n, total, max_len, cm, nm, what);

    /* cover: over audible audio, nothing of 3 s or more left out */
    int64_t end = 0;
    for (size_t i = 0; i <= nl; i++) {
        int64_t next = i < nl ? cl[i].start : total;
        cases++;
        if (next - end >= GAP_MIN)
            FAIL("%s: %lld..%lld is audible and in no chunk", what, (long long)end, (long long)next);
        if (i < nl)
            end = cl[i].end;
    }
    free(cq); free(cl); free(cm);
}

/* x of total samples, every sample v, with no speech, cut at max_len: the
 * chunks expected, as start, end pairs */
static void flat_case(const char *what, int64_t total, float v, int64_t max_len, size_t want_n,
                      const int64_t *want) {
    float *x = malloc((size_t)total * sizeof *x);
    for (int64_t i = 0; i < total; i++)
        x[i] = v;
    size_t nc;
    pk_seg *c = chunks(x, NULL, 0, total, max_len, &nc, what);
    cases++;
    int ok = nc == want_n;
    for (size_t i = 0; ok && i < nc; i++)
        ok = c[i].start == want[2 * i] && c[i].end == want[2 * i + 1];
    if (!ok)
        FAIL("%s: %zu chunks, not %zu as expected", what, nc, want_n);
    free(c);
    free(x);
}

static void edge_cases(void) {
    const int64_t M = 30 * RATE;
    /* a gap of a constant: a mean square of 0.0031^2 is silent, 0.0032^2 is not */
    flat_case("20 s at 0.0031", 20 * RATE, 0.0031f, M, 0, NULL);
    flat_case("20 s at 0.0032", 20 * RATE, 0.0032f, M, 1, (const int64_t[]){ 0, 20 * RATE });
    /* the shortest piece: 3 s is one, a sample less is not */
    flat_case("3 s, audible", GAP_MIN, 0.1f, M, 1, (const int64_t[]){ 0, GAP_MIN });
    flat_case("3 s less a sample", GAP_MIN - 1, 0.1f, M, 0, NULL);
    flat_case("1 s, audible", RATE, 0.1f, M, 0, NULL);
    flat_case("20 s of digital silence", 20 * RATE, 0, M, 0, NULL);
    /* not finite is 0: silent */
    flat_case("20 s of NaN", 20 * RATE, NAN, M, 0, NULL);
    flat_case("20 s of infinity", 20 * RATE, INFINITY, M, 0, NULL);
    /* the fewest pieces, all of a length: 100 s in four of 25 */
    flat_case("100 s, audible", 100 * RATE, 0.1f, M, 4,
              (const int64_t[]){ 0, 25 * RATE, 25 * RATE, 50 * RATE, 50 * RATE, 75 * RATE, 75 * RATE, 100 * RATE });
    /* 61 s in three of 20.33 s, the cuts where integer division puts them */
    flat_case("61 s, audible", 61 * RATE, 0.1f, M, 3,
              (const int64_t[]){ 0, 61 * RATE / 3, 61 * RATE / 3, 2 * 61 * RATE / 3, 2 * 61 * RATE / 3, 61 * RATE });

    /* short: a recording that fits and has speech is one chunk, the whole
     * of it, even silent */
    float *x = calloc(20 * RATE, sizeof *x);
    pk_seg seg = { 5 * RATE, 6 * RATE }, c[4];
    const pk_audio X = pk_audio_floats(x, 20 * RATE);
    long nc = pk_chunks(&X, &seg, 1, M, c);
    cases++;
    if (nc != 1 || c[0].start != 0 || c[0].end != 20 * RATE)
        FAIL("a silent 20 s with speech: %ld chunks, not the whole of it", nc);
    free(x);
}

/* reads: 100 s audible, no speech, four gap pieces to hear; a read failing,
 * each of the reads in turn, fails pk_chunks and pk_chunks_past */
static void failing_reads(void) {
    const int64_t total = 100 * RATE, M = 30 * RATE;
    float *x = malloc((size_t)total * sizeof *x);
    pk_seg c[8], w[8];
    for (int64_t i = 0; i < total; i++)
        x[i] = 0.1f;
    reader r = { x, total, 0, 0, 0 };
    const pk_audio X = { total, reader_read, &r, NULL };
    const long n = pk_chunks(&X, NULL, 0, M, c), all = r.reads;
    cases++;
    if (n != 4 || all < 4 || r.bad)
        FAIL("reads: %ld chunks of 100 s in %ld reads, %ld outside it", n, all, r.bad);
    for (long k = 1; k <= all; k++) {
        r = (reader){ x, total, 0, 0, k };
        const long a = pk_chunks(&X, NULL, 0, M, c);
        r = (reader){ x, total, 0, 0, k };
        const long b = pk_chunks_past(&X, NULL, 0, M, 2 * RATE, RATE, c, w);
        cases++;
        if (a != -1 || b != -1)
            FAIL("reads: read %ld of %ld failing, pk_chunks %ld and pk_chunks_past %ld, not -1", k, all, a, b);
    }
    free(x);
}

/* The speech the chunks are cut from, where Silero's answer changed after
 * its v6.2.3 (utils_vad.py at 446da2a, 2026-11-26; tests/segcheck.py holds
 * every case to the Python, and these two are here for a run without it).
 *
 * A cut forced at max_speech with no pause to cut at: speech the model
 * holds (0.45: under the 0.5 that starts speech, over the 0.35 that ends
 * it) for 40 s after a second it is sure of goes on in the next segment.
 * Before, the cut ended the speech until 0.5 came again: 0 to 9.95 s and
 * 40.96 to 43.01 s were kept, 12.0 s of the 43.
 *
 * And the iterator's start, whose pad stops at the end before it: with a
 * pad of 300 ms and a gap of 160 ms, the second start is the first end. */
static void silero_cases(void) {
    enum { N = 31 + 1250 + 62 + 31 };
    static float p[N];
    int n = 0;
    for (int i = 0; i < 31; i++)
        p[n++] = 0.9f;
    for (int i = 0; i < 1250; i++)
        p[n++] = 0.45f;
    for (int i = 0; i < 62; i++)
        p[n++] = 0.9f;
    for (int i = 0; i < 31; i++)
        p[n++] = 0.01f;
    pk_seg_params sp;
    pk_seg_defaults(&sp);
    sp.max_speech_s = 10;
    static pk_seg out[2 * N + 1];
    static const pk_seg WANT[] = { { 0, 158720 }, { 158720, 317440 }, { 317440, 476160 }, { 476160, 634880 }, { 634880, 688096 } };
    const size_t k = pk_segments(p, N, RATE, 0, &sp, out, 2 * N + 1);
    int same = k == 5;
    for (size_t i = 0; same && i < 5; i++)
        same = out[i].start == WANT[i].start && out[i].end == WANT[i].end;
    cases++;
    if (!same)
        FAIL("segments: speech held across a forced cut, %zu segments, the first ending at %lld", k, (long long)out[0].end);

    pk_seg_defaults(&sp);
    sp.speech_pad_ms = 300;
    pk_vad_iter it;
    pk_vad_iter_init(&it, RATE, &sp);
    static const int64_t EVENTS[] = { 0, 9920, 9920, 17600 };
    int e = 0, ok = 1;
    for (int i = 0; i < 35; i++) {
        int64_t at = 0;
        const int what = pk_vad_iter_step(&it, i < 10 || (i >= 15 && i < 25) ? 0.9f : 0.01f, &at);
        if (what != PK_VAD_NONE) {
            ok &= e < 4 && at == EVENTS[e] && what == (e % 2 ? PK_VAD_END : PK_VAD_START);
            e++;
        }
    }
    cases++;
    if (!ok || e != 4)
        FAIL("iterator: a start padded back past the end before it, %d events", e);
}

int main(void) {
    silero_cases();
    edge_cases();
    failing_reads();
    quiet = calloc(LONGEST, sizeof *quiet);
    loud = malloc(LONGEST * sizeof *loud);
    mixed = malloc(LONGEST * sizeof *mixed);
    for (int64_t i = 0; i < LONGEST; i++)
        loud[i] = (float)(0.1 * sin(0.05 * (double)i));
    for (int it = 0; it < 1000; it++)
        layout_case(it);
    free(quiet);
    free(loud);
    free(mixed);
    printf("chunkcheck: %ld cases, %s\n", cases, fails ? "FAIL" : "ok");
    return fails != 0;
}
