/* Sentences from a transcript's words: where its lines end.
 *
 * The models write cased, punctuated text, so a sentence ends where they put
 * . ? ! or an ellipsis - at a word ending in one, before any closing quote
 * or bracket - except where that mark ends nothing:
 *
 *   - the next word starts with a small letter: the mark closes a question
 *     or a cry the sentence goes on past ("What is a caucus race?" said
 *     Alice), or is an abbreviation's ("e.g. the");
 *   - the word is shaped like an abbreviation - one capital ("Roger W.
 *     Barnett", "M. Fogg"), a period inside it ("U.S."), letters and no
 *     vowel ("Dr.", "Mrs.", "św."), and in German a number, there an
 *     ordinal ("am 6. Oktober") - and nothing in the times says a sentence
 *     ended: the word's marks last under PERIOD (what follows its letters,
 *     a word's end less its `said`), and the next word starts within
 *     PAUSE of the end of the word's letters.
 *
 * Both read the words' letters and times, not a language's list of
 * abbreviations, so they hold in each alphabet the models write with
 * capitals (Latin with Vietnamese's and Azerbaijani's letters, Greek,
 * Cyrillic with the letters of GigaAM's Cyrillic languages, Armenian), all
 * of whose letters have a case and whose words have vowels. German's
 * ordinals, and the small m of "mister" and "misses" that the models write
 * at a sentence's start in English, are the only rules of one language's.
 * Armenian ends a sentence with ։, and GigaAM writes a colon after an
 * Armenian word for it more often: 49 of its 60 transcripts of FLEURS's
 * Armenian end in one and 11 in ։, and the 3 colons inside them after an
 * Armenian word end sentences too (2026-12-19). ՝ is Armenian's comma.
 *
 * Text with no capitals has neither exception: a sentence ends at 。 ？ ！
 * in Japanese and Chinese (a word there is a character or a few, with the
 * marks that close it: core/cohere_align.c), at . ? ! in Korean and
 * Georgian, at . ؟ in Arabic, wherever the model wrote one.
 *
 * The times are TDT's. A sentence's period is given the pause after it, up
 * to its 4 frames, so it is the period's duration that says a sentence
 * ended, and the gap after the word's end says little; an abbreviation's
 * period lasts 1 or 2 frames, with the word it stands for said after it
 * ("M." 0.08 to 0.16 s, then "onsieur" to "Fogg" 0.16 to 0.32 s). Of the
 * 114 such words before no small letter in AGENT_NOTES.md's sets, read
 * against their texts, the 76 inside a sentence had a period of 1 or 2
 * frames but 4, and a pause of 0.48 s at most; PERIOD and PAUSE get 5 of
 * the 114 wrong, the pause alone 10 at its best (AGENT_NOTES.md,
 * "Sentences"; tests/sentcheck --eval).
 * A word's marks are counted from the end of its letters here, where those
 * figures took the duration of the token holding the last mark: the same
 * sentence ends on long40 with both Parakeets (2.57 h, 1288 and 1316
 * sentences) and on 120 of FLEURS's German and French recordings
 * (sentcheck --eval against the tree before, 2026-12-07).
 *
 * And a sentence that runs past LONG is broken where it reads best:
 * the Piquito app's rule, measured there on 10.3 h of LibriVox in seven
 * languages (the app's 2899b83 and 223d209, 2026-11-03 and 04), which
 * these lines are the same as but where the rules above differ.
 */
#include "piquito.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* In milliseconds. The measurements were made in Parakeet's encoder frames
 * of 80 ms, whose times every one of these is a multiple of. A model that
 * gives a word's marks no time of their own (Cohere's: core/cohere_align.c
 * gives a word's span to its letters) leaves the pause to say whether an
 * abbreviation ended a sentence. */
#define PERIOD   240    /* 3 frames */
#define PAUSE    560    /* 7 */
#define LONG     30000  /* a sentence longer than this is broken */
#define PART_MIN 10000  /* into a first part of 10 */
#define PART_MAX 20000  /* to 20 s */

/* ----------------------------------------------------------------- letters --- */

static uint32_t utf8(const char **s, const char *end) {
    const unsigned c = (unsigned char)*(*s)++;
    const int more = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 0;
    uint32_t cp = more ? c & (0x3Fu >> more) : c;
    for (int k = 0; k < more && *s < end && ((unsigned char)**s & 0xC0) == 0x80; k++)
        cp = cp << 6 | ((unsigned char)*(*s)++ & 0x3F);
    return cp;
}

/* c's case in the alphabets the models write - Latin's blocks as far as
 * their languages use them, Greek's, Cyrillic's and Armenian's: 1 a
 * capital, -1 a small letter, 0 neither (a digit, a mark, another script,
 * Georgian, which has none) */
static int letter_case(uint32_t c) {
    if (c >= 'A' && c <= 'Z')
        return 1;
    if (c >= 'a' && c <= 'z')
        return -1;
    if (c >= 0xC0 && c <= 0xFF && c != 0xD7 && c != 0xF7)
        return c <= 0xDE ? 1 : -1;
    if (c >= 0x100 && c <= 0x17F) {
        if (c == 0x130 || c == 0x178)                       /* İ Ÿ */
            return 1;
        if (c == 0x131 || c == 0x138 || c == 0x149 || c == 0x17F)
            return -1;                                      /* ı ĸ ŉ ſ */
        const uint32_t odd = (c >= 0x139 && c <= 0x148) || c >= 0x179;   /* capitals odd */
        return (c & 1) == odd ? 1 : -1;
    }
    if (c >= 0x218 && c <= 0x21B)                           /* Ș ș Ț ț */
        return c & 1 ? -1 : 1;
    if (c == 0x18F)                                         /* Azerbaijani's Ə ə */
        return 1;
    if (c == 0x259)
        return -1;
    if (c == 0x386 || (c >= 0x388 && c <= 0x38F && c != 0x38B && c != 0x38D)
        || (c >= 0x391 && c <= 0x3AB && c != 0x3A2))
        return 1;
    if (c == 0x390 || (c >= 0x3AC && c <= 0x3CE))
        return -1;
    if (c >= 0x400 && c <= 0x45F)
        return c <= 0x42F ? 1 : -1;
    if (c >= 0x490 && c <= 0x4BF)                           /* Ґ ґ and their block's pairs */
        return c & 1 ? -1 : 1;
    if (c == 0x4C0 || c == 0x4CF)                           /* Ӏ and its small ӏ, */
        return c == 0x4C0 ? 1 : -1;
    if (c >= 0x4C1 && c <= 0x4CE)                           /* the pairs between, capitals odd, */
        return c & 1 ? 1 : -1;
    if (c >= 0x4D0 && c <= 0x4FF)                           /* and Ә ә Ӣ ӣ Ө ө Ӯ ӯ's pairs even */
        return c & 1 ? -1 : 1;
    if (c >= 0x531 && c <= 0x556)                           /* Armenian */
        return 1;
    if (c >= 0x560 && c <= 0x588)
        return -1;
    if (c == 0x1A0 || c == 0x1AF)                           /* Vietnamese's Ơ Ư, */
        return 1;
    if (c == 0x1A1 || c == 0x1B0)
        return -1;
    if (c >= 0x1EA0 && c <= 0x1EF9)                         /* and its vowels with their tones */
        return c & 1 ? -1 : 1;
    return 0;
}

/* c in lower case, for the letters letter_case knows */
static uint32_t fold(uint32_t c) {
    if (letter_case(c) != 1)
        return c;
    if (c <= 'Z' || c <= 0xDE || (c >= 0x391 && c <= 0x3AB) || (c >= 0x410 && c <= 0x42F))
        return c + 32;
    if (c >= 0x400 && c <= 0x40F)
        return c + 80;
    if (c == 0x386)
        return 0x3AC;
    if (c >= 0x388 && c <= 0x38A)
        return c + 37;
    if (c == 0x38C)
        return 0x3CC;
    if (c == 0x38E || c == 0x38F)
        return c + 63;
    if (c == 0x178)
        return 0xFF;
    if (c == 0x18F)
        return 0x259;
    if (c == 0x4C0)
        return 0x4CF;
    if (c >= 0x531 && c <= 0x556)
        return c + 48;
    return c + 1;               /* İ to ı, the rest pairs */
}

/* The vowels of the models' alphabets, in lower case: Bulgarian's ъ among
 * them, the vowel of "път" and "сън"; Azerbaijani's ə, Kazakh's, Tatar's,
 * Bashkir's and Tajik's ә ө ү ұ ӣ ӯ, and Armenian's ա ե է ը ի ո օ and և */
static const uint32_t VOWELS[] = {
    'a', 'e', 'i', 'o', 'u', 'y',
    0xE0, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE8, 0xE9, 0xEA, 0xEB, 0xEC, 0xED, 0xEE, 0xEF,
    0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF8, 0xF9, 0xFA, 0xFB, 0xFC, 0xFD, 0xFF,
    0x101, 0x103, 0x105, 0x113, 0x115, 0x117, 0x119, 0x11B, 0x129, 0x12B, 0x12D, 0x12F, 0x131,
    0x14D, 0x14F, 0x151, 0x153, 0x169, 0x16B, 0x16D, 0x16F, 0x171, 0x173, 0x177,
    0x390, 0x3AC, 0x3AD, 0x3AE, 0x3AF, 0x3B0, 0x3B1, 0x3B5, 0x3B7, 0x3B9, 0x3BF, 0x3C5, 0x3C9,
    0x3CA, 0x3CB, 0x3CC, 0x3CD, 0x3CE,
    0x430, 0x435, 0x438, 0x43E, 0x443, 0x44A, 0x44B, 0x44D, 0x44E, 0x44F, 0x451, 0x454, 0x456, 0x457,
    0x259, 0x4AF, 0x4B1, 0x4D9, 0x4E3, 0x4E9, 0x4EF,
    0x561, 0x565, 0x567, 0x568, 0x56B, 0x578, 0x585, 0x587,
};

static int vowel(uint32_t c) {
    c = fold(c);
    if ((c >= 0x1EA0 && c <= 0x1EF9) || c == 0x1A1 || c == 0x1B0)   /* Vietnamese's: every one a vowel */
        return 1;
    for (size_t k = 0; k < sizeof VOWELS / sizeof *VOWELS; k++)
        if (VOWELS[k] == c)
            return 1;
    return 0;
}

/* a closing quote or bracket, which may follow a word's mark */
static int closer(uint32_t c) {
    return c == '"' || c == '\'' || c == ')' || c == ']' || c == '}' || c == 0x2019 || c == 0x201D
           || c == 0x201C || c == 0xBB || c == 0x203A    /* ’ ” “ (German's) » › */
           || c == 0x300D || c == 0x300F || c == 0x3009 || c == 0x300B || c == 0x3011 || c == 0x3015
           || c == 0xFF09 || c == 0xFF3D || c == 0xFF5D; /* 」 』 〉 》 】 〕 ） ］ ｝ */
}

/* an opening one, or Spanish's ¿ ¡, which may come before a word's letters */
static int opener(uint32_t c) {
    return c == '"' || c == '\'' || c == '(' || c == '[' || c == '{' || c == 0x2018 || c == 0x201C
           || c == 0x201E || c == 0xAB || c == 0x2039 || c == 0xBF || c == 0xA1
           || c == 0x300C || c == 0x300E || c == 0x3008 || c == 0x300A || c == 0x3010 || c == 0x3014
           || c == 0xFF08 || c == 0xFF3B || c == 0xFF5B; /* 「 『 〈 《 【 〔 （ ［ ｛ */
}

/* what ends a sentence where . ? ! do not: Japanese's and Chinese's 。 and
 * its full-width forms, Arabic's ؟ and ۔, Armenian's ։ */
static int full_stop(uint32_t c) { return c == 0x3002 || c == 0xFF0E || c == 0x6D4 || c == 0x589; }
static int full_query(uint32_t c) { return c == 0xFF1F || c == 0xFF01 || c == 0x61F; }

/* and what ends a part of one: 、 ， ； ： Arabic's ، ؛ and Armenian's ՝ */
static int full_part(uint32_t c) {
    return c == 0x3001 || c == 0xFF0C || c == 0xFF1B || c == 0xFF1A || c == 0x60C || c == 0x61B || c == 0x55D;
}

/* Armenian's other marks: ՚ ՛ ՜ ՞ ՟, written on a word's letters, and ֊ */
static int armenian_mark(uint32_t c) { return (c >= 0x55A && c <= 0x55F) || c == 0x58A; }

/* punctuation of the kinds the models write, which a piece may be alone */
static int punct(uint32_t c) {
    return (c < 0x80 && c > ' ' && !(c >= '0' && c <= '9') && !(c >= 'A' && c <= 'Z') && !(c >= 'a' && c <= 'z'))
           || closer(c) || opener(c) || c == 0x2026 || c == 0x2013 || c == 0x2014 || c == 0xB7
           || c == 0x37E || full_stop(c) || full_query(c) || full_part(c) || armenian_mark(c)
           || c == 0x30FB || c == 0xFF5E || c == 0x2025;   /* ・ ～ ‥ */
}

/* ------------------------------------------------------------------- words --- */

typedef struct {
    const pk_tword *w;
    size_t          n;
    int             english, ordinals;
    uint32_t       *cp;
    size_t          cap;
} sent;

enum { PLAIN, INITIAL, DOTTED, NO_VOWEL, NUMBER };

typedef struct {
    size_t  a, b;                   /* itself, a, and the word after it, b = a + 1 */
    int64_t start, end, said;       /* ms: pk_tword's */
    int64_t period;                 /* what its closing marks were given: end - said */
    int     mark;                   /* what it ends in: 0, '.', '?' for ? ! and an ellipsis */
    int     shape;                  /* a period's word: PLAIN or one of an abbreviation's shapes */
    int     part;                   /* it ends in , ; : or a dash */
    int     first;                  /* its first letter's case, or 0 */
    int     title;                  /* English's "mister" or "misses" */
} word;

int pk_punct_piece(const char *s, size_t len) {
    const char *e = s + len;
    if (len >= 3 && !memcmp(s, "\xE2\x96\x81", 3))
        s += 3;
    if (s == e)
        return 0;
    int opens = 1;
    while (s < e) {
        /* a byte piece's one byte, a part of a character, is no mark,
         * though read alone 0xBB is "»" */
        const unsigned char b = (unsigned char)*s;
        const int more = b < 0x80 ? 0 : b >= 0xF0 ? 3 : b >= 0xE0 ? 2 : b >= 0xC0 ? 1 : -1;
        if (more < 0 || more >= e - s)
            return 0;
        const uint32_t c = utf8(&s, e);
        if (!punct(c))
            return 0;
        opens &= opener(c) && c != '"' && c != '\'';   /* " and ' close as often */
    }
    return opens ? 2 : 1;
}

/* What word w's text, its code points c[0, nc), ends in, and the case its
 * letters start with */
static void marks(const uint32_t *c, size_t nc, int english, word *w) {
    size_t o = 0, e = nc;           /* past the openers, before the closers */
    while (o < nc && opener(c[o]))
        o++;
    while (e > o && closer(c[e - 1]))
        e--;
    for (size_t k = o; k < nc; k++)
        if (letter_case(c[k]) || (c[k] >= '0' && c[k] <= '9')) {
            w->first = letter_case(c[k]);
            break;
        }
    if (english && e - o == 6) {
        char low[7];
        for (size_t k = 0; k < 6; k++)
            low[k] = (char)(fold(c[o + k]) < 0x80 ? fold(c[o + k]) : '?');
        low[6] = 0;
        w->title = !strcmp(low, "mister") || !strcmp(low, "misses");
    }
    if (e == o)
        return;
    const uint32_t last = c[e - 1];
    w->part = last == ',' || last == ';' || last == ':' || last == 0x2014 || last == 0x2013 || full_part(last);
    if (last == '?' || last == '!' || last == 0x2026 || full_query(last)
        || (last == '.' && e - o >= 2 && c[e - 2] == '.')) {
        w->mark = '?';
        return;
    }
    if (full_stop(last)) {          /* no abbreviation is written with one */
        w->mark = '.';
        return;
    }
    if (last == ':') {              /* after an Armenian word, and its closers: its ։ */
        size_t k = e - 1;
        while (k > o && closer(c[k - 1]))
            k--;
        if (k > o && letter_case(c[k - 1]) && c[k - 1] >= 0x531 && c[k - 1] <= 0x588) {
            w->mark = '.';
            w->part = 0;
            return;
        }
    }
    if (last != '.')
        return;
    w->mark = '.';
    /* the word before its period */
    size_t letters = 0, vowels = 0, digits = 0, dots = 0;
    for (size_t k = o; k < e - 1; k++) {
        letters += letter_case(c[k]) != 0;
        vowels += vowel(c[k]);
        digits += c[k] >= '0' && c[k] <= '9';
        dots += c[k] == '.';
    }
    const size_t core = e - 1 - o;
    if (core && digits == core)
        w->shape = NUMBER;
    else if (dots)
        w->shape = DOTTED;
    else if (core == 1 && letter_case(c[o]) == 1)
        w->shape = INITIAL;
    else if (letters && !vowels)
        w->shape = NO_VOWEL;
}

/* Word a: its times and its text's marks. 0, or -1 if memory runs out. */
static int describe(sent *s, size_t a, word *w) {
    const pk_tword *t = &s->w[a];
    memset(w, 0, sizeof *w);
    w->a = a, w->b = a + 1;
    w->start = t->start;
    w->end = t->end;
    w->said = t->said;
    w->period = t->end - t->said;
    const char *text = t->text ? t->text : "";
    const size_t len = strlen(text);
    if (len + 1 > s->cap) {
        size_t cap = s->cap;
        while (cap < len + 1)
            cap *= 2;
        uint32_t *cp = realloc(s->cp, cap * sizeof *cp);
        if (!cp)
            return -1;
        s->cp = cp, s->cap = cap;
    }
    size_t nc = 0;
    for (const char *p = text, *e = text + len; p < e;)
        s->cp[nc++] = utf8(&p, e);
    marks(s->cp, nc, s->english, w);
    return 0;
}

/* Whether a sentence ends at word w, with x after it */
static int ends(const sent *s, const word *w, const word *x) {
    if (!w->mark)
        return 0;
    if (x->first < 0 && !x->title)
        return 0;
    if (w->mark == '.' && w->shape != PLAIN && (w->shape != NUMBER || s->ordinals)
        && w->period < PERIOD && x->start - w->said < PAUSE)
        return 0;
    return 1;
}

/* A sentence from word a0 on, which ran past LONG at the word before b,
 * from `start`: the word its second part starts at, in *at -
 * after the last word ending in , ; : or a dash that leaves a first part
 * of PART_MIN to PART_MAX, else after the word before the longest pause in
 * that span, the last of equals; with no word ending in the span, the
 * longest pause of all (a first word alone is a candidate wherever its
 * pause lies). 0, or -1 if memory runs out. */
static int part_end(sent *s, size_t a0, size_t b, int64_t start, size_t *at) {
    word w, x;
    if (describe(s, a0, &w))
        return -1;
    size_t marked = 0, best = w.b, best_all = w.b;
    int64_t pause_best = INT64_MIN, pause_all = INT64_MIN;
    int spans = 0;
    for (size_t i = 0; w.b < b; i++, w = x) {
        if (describe(s, w.b, &x))
            return -1;
        const int span = w.end - start >= PART_MIN && w.end - start <= PART_MAX;
        const int64_t pause = x.start - w.end;
        if (span && w.part)
            marked = w.b;
        if ((span || i == 0) && pause >= pause_best)
            best = w.b, pause_best = pause;
        if (pause >= pause_all)
            best_all = w.b, pause_all = pause;
        spans += span;
    }
    *at = marked ? marked : spans ? best : best_all;
    return 0;
}

long pk_sentences(const pk_tword *t, size_t n, const int32_t *speaker, const char *lang, int done,
                  pk_sentence *out) {
    sent s = { .w = t, .n = n, .english = lang && !strcmp(lang, "en"),
               .ordinals = lang && !strcmp(lang, "de"), .cap = 64 };
    long k = 0;
    word w, x;
    if (!n)
        return 0;
    if (!(s.cp = malloc(s.cap * sizeof *s.cp)) || describe(&s, 0, &w))
        goto oom;
    size_t s0 = 0;              /* the open sentence's first word */
    int64_t start = w.start;
    for (;;) {
        if (w.end - start > LONG && s0 < w.a) {
            size_t at;
            if (part_end(&s, s0, w.b, start, &at))
                goto oom;
            out[k++] = (pk_sentence){ (int32_t)s0, (int32_t)(at - s0), PK_SENTENCE_LONG };
            s0 = at;
            start = t[at].start;
        }
        if (w.b == n) {
            if (done)
                out[k++] = (pk_sentence){ (int32_t)s0, (int32_t)(n - s0), 0 };
            break;
        }
        if (describe(&s, w.b, &x))
            goto oom;
        if (ends(&s, &w, &x) || (speaker && speaker[x.a] != speaker[w.a])) {
            out[k++] = (pk_sentence){ (int32_t)s0, (int32_t)(w.b - s0), 0 };
            s0 = w.b;
            start = x.start;
        }
        w = x;
    }
    free(s.cp);
    return k;
oom:
    free(s.cp);
    return -1;
}
