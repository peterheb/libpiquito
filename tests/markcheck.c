/* markcheck: core/marks.c's pk_marks on made-up transcripts whose marks are
 * known, and on real ones.
 *
 *   tests/markcheck                    the fixtures: exit 0 if every one holds
 *   tests/markcheck WORDS SPEECH [LANG] a transcript's marks, a line each:
 *                                      start and end (s), kinds, unheard (s)
 *
 * WORDS is a word a line: start and end in milliseconds, a tab between
 * each, and its text; SPEECH a segment a line, start and end in seconds,
 * as piquito-c segments prints them. The second form is how the marks were
 * held to the internal set's transcripts (core/marks.c). */
#include "piquito.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RATE 16000

static int fails;

static void expect(const char *what, const pk_tword *w, size_t n, const pk_seg *sp, size_t ns, const char *lang,
                   long want_n, int want_kinds) {
    pk_mark m[16];
    const long got = pk_marks(w, n, sp, ns, RATE, lang, m, 16);
    int kinds = 0;
    for (long i = 0; i < got && i < 16; i++)
        kinds |= m[i].kinds;
    if (got != want_n || kinds != want_kinds) {
        fails++;
        printf("markcheck: FAIL %s: %ld marks of kinds %d, not %ld of %d\n", what, got, kinds, want_n, want_kinds);
    }
}

/* n words of text, one every `every` ms from `from`, each 250 ms long */
static size_t words(pk_tword *w, size_t at, size_t n, const char *const *text, size_t nt, int64_t from, int64_t every) {
    for (size_t i = 0; i < n; i++)
        w[at + i] = (pk_tword){ text[i % nt], from + (int64_t)i * every, from + (int64_t)i * every + 250, 0, 0 };
    return at + n;
}

/* speech from the start to the last of n words' end */
static pk_seg upto(const pk_tword *w, size_t n) {
    return (pk_seg){ 0, n ? w[n - 1].end * (RATE / 1000) : 0 };
}

static void fixtures(void) {
    static pk_tword w[400];
    static const char *const say[] = { "the", "cat", "sat", "on", "a", "mat", "and", "then", "it", "slept" };
    const pk_seg all[] = { { 0, 120 * RATE } };            /* two minutes of speech */

    /* three words a second throughout: nothing */
    size_t n = words(w, 0, 360, say, 10, 0, 333);
    expect("steady speech", w, n, (pk_seg[]){ upto(w, n) }, 1, "en", 0, 0);

    /* the same with 8 s of speech and no words at 60 s: a gap */
    n = words(w, 0, 180, say, 10, 0, 333);
    n = words(w, n, 156, say, 10, 68000, 333);
    expect("8 s with no words", w, n, all, 1, "en", 1, PK_MARK_GAP);

    /* 8 s with no words, but silence there too: nothing */
    const pk_seg paused[] = { { 0, 60 * RATE }, { 68 * RATE, 120 * RATE } };
    expect("8 s of silence", w, n, paused, 2, "en", 0, 0);

    /* 4 s with no words: under the gap */
    n = words(w, 0, 180, say, 10, 0, 333);
    n = words(w, n, 168, say, 10, 64000, 333);
    expect("4 s with no words", w, n, (pk_seg[]){ upto(w, n) }, 1, "en", 0, 0);

    /* a word every 3 s for two minutes, never 5 s apart: sparse */
    n = words(w, 0, 40, say, 10, 0, 3000);
    expect("a word every 3 s", w, n, all, 1, "en", 1, PK_MARK_SPARSE);

    /* the same rate is no mark in a language that writes more units
     * a second? It is: Japanese's rate is higher, so sparse too */
    expect("a word every 3 s, ja", w, n, all, 1, "ja", 1, PK_MARK_SPARSE);

    /* "yeah" 20 times among steady speech: a loop; 12 times: not */
    static const char *const yeah[] = { "Yeah," };
    n = words(w, 0, 150, say, 10, 0, 333);
    n = words(w, n, 20, yeah, 1, 50000, 333);
    n = words(w, n, 150, say, 10, 56700, 333);
    expect("yeah 20 times", w, n, (pk_seg[]){ upto(w, n) }, 1, "en", 1, PK_MARK_LOOP);
    n = words(w, 0, 150, say, 10, 0, 333);
    n = words(w, n, 12, yeah, 1, 50000, 333);
    n = words(w, n, 150, say, 10, 54000, 333);
    expect("yeah 12 times", w, n, (pk_seg[]){ upto(w, n) }, 1, "en", 0, 0);

    /* a phrase of four, five times over: a loop (Parakeet's "a little bit
     * of", core/marks.c); a song's line three times: not */
    static const char *const bit[] = { "a", "little", "bit", "of" };
    n = words(w, 0, 150, say, 10, 0, 333);
    n = words(w, n, 20, bit, 4, 50000, 333);
    n = words(w, n, 150, say, 10, 56700, 333);
    expect("a little bit of, five times", w, n, (pk_seg[]){ upto(w, n) }, 1, "en", 1, PK_MARK_LOOP);
    static const char *const first[] = { "for", "the", "first", "time" };
    n = words(w, 0, 150, say, 10, 0, 333);
    n = words(w, n, 12, first, 4, 50000, 333);
    n = words(w, n, 150, say, 10, 54000, 333);
    expect("for the first time, three times", w, n, (pk_seg[]){ upto(w, n) }, 1, "en", 0, 0);

    /* Chinese a character a word, five a second: nothing */
    static const char *const zh[] = { "意", "大", "利", "语", "的", "发", "音", "相", "对", "容" };
    n = words(w, 0, 400, zh, 10, 0, 200);
    expect("Chinese at five characters a second", w, n, (pk_seg[]){ upto(w, n) }, 1, "zh", 0, 0);

    /* no words at all in two minutes of speech: one passage, both signs */
    expect("no words", w, 0, all, 1, "en", 1, PK_MARK_GAP | PK_MARK_SPARSE);

    /* room for none: the count, and nothing written */
    if (pk_marks(w, 0, all, 1, RATE, "en", NULL, 0) < 1) {
        fails++;
        printf("markcheck: FAIL no room: no count\n");
    }
}

static int real(const char *wpath, const char *spath, const char *lang) {
    FILE *fw = fopen(wpath, "r"), *fs = fopen(spath, "r");
    if (!fw || !fs)
        return fprintf(stderr, "markcheck: can't read %s or %s\n", wpath, spath), 1;
    size_t n = 0, cap = 1024, ns = 0, scap = 256;
    pk_tword *w = malloc(cap * sizeof *w);
    pk_seg *sp = malloc(scap * sizeof *sp);
    char line[4096];
    while (fgets(line, sizeof line, fw)) {
        long long a, b;
        int off;
        if (sscanf(line, "%lld\t%lld\t%n", &a, &b, &off) < 2)
            continue;
        line[strcspn(line, "\r\n")] = 0;
        if (n == cap)
            w = realloc(w, (cap *= 2) * sizeof *w);
        w[n++] = (pk_tword){ strdup(line + off), a, b, b, 0 };
    }
    double a, b;
    while (fscanf(fs, "%lf %lf", &a, &b) == 2) {
        if (ns == scap)
            sp = realloc(sp, (scap *= 2) * sizeof *sp);
        sp[ns++] = (pk_seg){ (int64_t)(a * RATE + 0.5), (int64_t)(b * RATE + 0.5) };
    }
    const long k = pk_marks(w, n, sp, ns, RATE, lang, NULL, 0);
    pk_mark *m = malloc((size_t)(k > 0 ? k : 1) * sizeof *m);
    const long got = pk_marks(w, n, sp, ns, RATE, lang, m, (size_t)(k > 0 ? k : 1));
    for (long i = 0; i < got; i++)
        printf("%.3f\t%.3f\t%s%s%s\t%.3f\n", m[i].start / 1000.0, m[i].end / 1000.0,
               m[i].kinds & PK_MARK_GAP ? "gap " : "", m[i].kinds & PK_MARK_SPARSE ? "sparse " : "",
               m[i].kinds & PK_MARK_LOOP ? "loop " : "", m[i].unheard / 1000.0);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 3)
        return real(argv[1], argv[2], argc > 3 ? argv[3] : NULL);
    fixtures();
    if (!fails)
        printf("markcheck: gaps, sparse words and loops marked where made, and nowhere else\n");
    return fails != 0;
}
