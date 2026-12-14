/* Marks: the passages of a transcript where the model likely failed, found
 * without a reference, so that an app can say "No words for 1:12 of speech"
 * and offer another model there.
 *
 * Three signs, each measured on an internal set of everyday recordings
 * (its long recordings and spliced minutes, 2026-12-10):
 *
 * - a gap: GAP_MS or more of what Silero heard as speech between one word
 *   and the next. On 3.16 hours of long recordings (earnings calls,
 *   meetings, talks, songs, four Alice chapters) no model's transcript had
 *   one - nano, the 2B, Parakeet v2 and v3 - and over the set's 52,847
 *   clips one fired on 0.04% of the transcripts more than 70% right. Where
 *   a minute of speech the model cannot write was spliced into English
 *   (Chinese, Arabic, Greek), Parakeet left gaps around it in 12 of 14
 *   cases and Cohere lost 9 to 12 s of English where the language changed
 *   mid-chunk.
 *
 * - sparse: a window of WINDOW_MS with at least half of it speech, whose
 *   words come at under SPARSE of the language's rate (RATE, the units a
 *   second of speech of the set's references). None on the long
 *   recordings; Parakeet's few words for a spliced minute of Chinese are
 *   the case.
 *
 * - a loop: a phrase of one to six words said over again, back to back,
 *   LOOP_UNITS words or more in all. The longest such run in the long
 *   recordings' good transcripts was 12 words (a song's "for the first time"
 *   three times); the 2B wrote "yeah" 160 times over a minute of meeting
 *   (AMI) where the others wrote the sentences,
 *   and v3 "a little bit of" five times for a minute of Chinese.
 *
 * A word's units are those the set counts: a Chinese character, a kana
 * or a Hangul syllable each, else a run of other letters and digits. */
#include "piquito.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define GAP_MS      5000
#define WINDOW_MS   30000
#define SPARSE      0.3
#define LOOP_UNITS  16
#define LOOP_MAX_N  6

/* Units a second of speech in each language, the median over the set's
 * references of clips of 3 s of speech or more (tools/score.py's units);
 * a language not here takes the lowest, Estonian's, so that sparse fires
 * only where it would in any of them. */
static const struct { const char *code; double rate; } RATE[] = {
    { "ar", 2.23 }, { "bg", 2.69 }, { "cs", 2.26 }, { "da", 2.77 }, { "de", 2.44 }, { "el", 2.61 },
    { "en", 3.06 }, { "es", 2.80 }, { "et", 1.70 }, { "fi", 1.84 }, { "fr", 3.18 }, { "hr", 2.43 },
    { "hu", 2.22 }, { "it", 2.43 }, { "ja", 6.32 }, { "ko", 5.64 }, { "lt", 1.99 }, { "lv", 1.95 },
    { "mt", 2.53 }, { "nl", 3.10 }, { "pl", 2.37 }, { "pt", 3.09 }, { "ro", 2.79 }, { "ru", 2.13 },
    { "sk", 2.35 }, { "sl", 2.52 }, { "sv", 2.42 }, { "vi", 4.04 }, { "zh", 5.02 },
};
#define LOWEST_RATE 1.70

static double rate_of(const char *lang) {
    for (size_t i = 0; lang && i < sizeof RATE / sizeof *RATE; i++)
        if (!strcmp(RATE[i].code, lang))
            return RATE[i].rate;
    return LOWEST_RATE;
}

/* The next code point of s, and how many bytes it took */
static uint32_t next(const unsigned char *s, int *len) {
    if (s[0] < 0x80)
        return *len = 1, s[0];
    int n = s[0] >= 0xF0 ? 4 : s[0] >= 0xE0 ? 3 : 2;
    uint32_t c = s[0] & (0x3F >> (n - 1));
    for (int i = 1; i < n; i++) {
        if ((s[i] & 0xC0) != 0x80)
            return *len = i, 0xFFFD;
        c = c << 6 | (s[i] & 0x3F);
    }
    return *len = n, c;
}

static int ideograph(uint32_t c) {      /* a unit of its own: CJK, kana, Hangul */
    return (c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) ||
           (c >= 0xAC00 && c <= 0xD7AF) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x20000 && c <= 0x2FA1F);
}

static int letter(uint32_t c) {         /* a letter or a digit, near enough: not ASCII punctuation or space */
    if (c < 0x80)
        return (c >= '0' && c <= '9') || ((c | 0x20) >= 'a' && (c | 0x20) <= 'z');
    return !(c >= 0x2000 && c <= 0x206F) && !(c >= 0x3000 && c <= 0x303F) && !(c >= 0xFF00 && c <= 0xFF0F);
}

static int units(const char *text) {
    int n = 0, in_run = 0, len;
    for (const unsigned char *s = (const unsigned char *)text; *s; s += len) {
        const uint32_t c = next(s, &len);
        if (ideograph(c))
            n++, in_run = 0;
        else if (letter(c))
            n += !in_run, in_run = 1;
        else
            in_run = 0;
    }
    return n;
}

/* The next byte of a word that counts in comparing it: ASCII letters in
 * lower case, other ASCII (punctuation, spaces) skipped, every other byte
 * as it is; 0 at its end */
static int folded(const char **s) {
    while (**s && (unsigned char)**s < 0x80 && !letter((unsigned char)**s))
        (*s)++;
    if (!**s)
        return 0;
    const int c = (unsigned char)*(*s)++;
    return c >= 'A' && c <= 'Z' ? c | 0x20 : c;
}

/* Whether words a and b are the same, but for case and punctuation */
static int same(const char *a, const char *b) {
    for (;;) {
        const int x = folded(&a), y = folded(&b);
        if (x != y)
            return 0;
        if (!x)
            return 1;
    }
}

/* Milliseconds of speech in [from, to), the segments in samples at rate */
static int64_t speech_in(const pk_seg *sp, size_t ns, int rate, int64_t from, int64_t to) {
    int64_t t = 0;
    for (size_t i = 0; i < ns; i++) {
        const int64_t s = sp[i].start * 1000 / rate, e = sp[i].end * 1000 / rate;
        const int64_t a = s > from ? s : from, b = e < to ? e : to;
        if (b > a)
            t += b - a;
    }
    return t;
}

/* Puts mark m into out where there is room: n the marks so far */
static long put(pk_mark *out, size_t cap, long n, pk_mark m) {
    if ((size_t)n < cap)
        out[n] = m;
    return n + 1;
}

static int by_start(const void *a, const void *b) {
    const int64_t x = ((const pk_mark *)a)->start, y = ((const pk_mark *)b)->start;
    return (x > y) - (x < y);
}

long pk_marks(const pk_tword *w, size_t n, const pk_seg *speech, size_t ns, int rate, const char *lang,
              pk_mark *out, size_t cap) {
    long found = 0;
    if (rate <= 0)
        return 0;
    const int64_t end = ns ? speech[ns - 1].end * 1000 / rate : (n ? w[n - 1].end : 0);

    /* gaps: between the start (or the last word's end) and each word */
    int64_t prev = 0;
    for (size_t i = 0; i <= n; i++) {
        const int64_t next_start = i < n ? w[i].start : end;
        const int64_t heard = speech_in(speech, ns, rate, prev, next_start);
        if (heard >= GAP_MS)
            found = put(out, cap, found, (pk_mark){ prev, next_start, PK_MARK_GAP, heard });
        if (i < n && w[i].end > prev)
            prev = w[i].end;
    }

    /* sparse: windows of WINDOW_MS a half window apart */
    const double want = rate_of(lang) * SPARSE;
    size_t first = 0;
    for (int64_t t = 0; t < end; t += WINDOW_MS / 2) {
        const int64_t heard = speech_in(speech, ns, rate, t, t + WINDOW_MS);
        while (first < n && w[first].start < t)
            first++;
        if (heard < WINDOW_MS / 2)
            continue;
        int u = 0;
        for (size_t i = first; i < n && w[i].start < t + WINDOW_MS; i++)
            u += units(w[i].text);
        if (u < want * (double)heard / 1000)
            found = put(out, cap, found, (pk_mark){ t, t + WINDOW_MS, PK_MARK_SPARSE, 0 });
    }

    /* loops: a phrase of k words, then the same again, LOOP_UNITS words or
     * more in all, the shortest phrase that makes it */
    for (size_t i = 0; i < n;) {
        size_t run = 0;
        for (size_t k = 1; k <= LOOP_MAX_N && !run; k++) {
            size_t j = i + k;
            while (j < n && same(w[j].text, w[j - k].text))
                j++;
            const size_t whole = (j - i) / k * k;   /* whole repeats only */
            if (whole >= 2 * k && whole >= LOOP_UNITS)
                run = whole;
        }
        if (run) {
            found = put(out, cap, found, (pk_mark){ w[i].start, w[i + run - 1].end, PK_MARK_LOOP, 0 });
            i += run;
        } else
            i++;
    }

    /* the three kinds were found one after another: in time order, and those
     * that meet or are under GAP_MS apart joined */
    const size_t kept = (size_t)found < cap ? (size_t)found : cap;
    if (kept)                           /* out may be NULL, for the count alone */
        qsort(out, kept, sizeof *out, by_start);
    long m = 0;
    for (size_t i = 0; i < kept; i++) {
        if (m && out[i].start <= out[m - 1].end + GAP_MS) {   /* a passage, not pieces of one */
            pk_mark *o = &out[m - 1];
            o->end = out[i].end > o->end ? out[i].end : o->end;
            o->kinds |= out[i].kinds;
            o->unheard += out[i].unheard;
        } else
            out[m++] = out[i];
    }
    return (size_t)found <= cap ? m : found;
}
