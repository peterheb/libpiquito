/* The language of a transcript, from its commonest words.
 *
 * Parakeet TDT v3 writes 25 European languages and does not say which one
 * it heard, and the captioner's English rules (core/captions.c) are for
 * English alone. Each of the 25 has its commonest words in core/langwords.h,
 * which tools/langwords.py counted in FLEURS's transcripts. A transcript's
 * words that are among them count for those languages, each by its weight:
 * the fewer of the 25 share a word, the more it says (100 log2(25 / k) for a
 * word common to k: "the" 464, "a" 118). The language with the most, by a
 * margin, is the transcript's; too few words, or no clear winner, is no
 * answer, and the English rules stay off as they were.
 *
 * Seven more are told by their writing alone (by_script, below), which the
 * 25 are not: all of those are Latin, Greek or Cyrillic. Nine more of
 * GigaAM's, Latin or Cyrillic, are told by the letters of their alphabets
 * (by_letters): before the commonest words, which they are not counted in.
 *
 * Integers throughout, so a transcript has the same language on every
 * machine. tests/langcheck.c has the measurements that set LANG_MIN_WORDS
 * and the margin.
 */
#include "piquito.h"

#include <stdint.h>
#include <string.h>

#include "langwords.h"

#define LANG_N   (sizeof PK_LANG_CODES / sizeof *PK_LANG_CODES)
#define WORD_MAX 64              /* bytes of a normalized word: a longer one is no common word */

#ifndef LANG_MIN_WORDS
#define LANG_MIN_WORDS 10        /* fewer words than this: no answer */
#endif
#ifndef LANG_MARGIN
#define LANG_MARGIN 150          /* the winner's score, as a percentage of the next one's at least */
#endif

/* A capital letter's small one, for the letters the 25 write; any other code
 * point as it is. tools/langwords.py's fold, rule for rule. */
static uint32_t fold(uint32_t c) {
    if ((c >= 0x41 && c <= 0x5A) || (c >= 0xC0 && c <= 0xDE && c != 0xD7))
        return c + 0x20;                                          /* ASCII, Latin-1 */
    if (((c >= 0x100 && c <= 0x12F) || (c >= 0x132 && c <= 0x137) || (c >= 0x14A && c <= 0x177) ||
         (c >= 0x218 && c <= 0x21B)) && c % 2 == 0)
        return c + 1;                                             /* Latin Extended-A pairs, Ș Ț */
    if (((c >= 0x139 && c <= 0x148) || (c >= 0x179 && c <= 0x17E)) && c % 2 == 1)
        return c + 1;
    if (c == 0x178)
        return 0xFF;                                              /* Ÿ */
    if (c >= 0x391 && c <= 0x3A9 && c != 0x3A2)
        return c + 0x20;                                          /* Greek */
    if (c == 0x386)
        return 0x3AC;
    if (c >= 0x388 && c <= 0x38A)
        return c + 0x25;
    if (c == 0x38C)
        return 0x3CC;
    if (c >= 0x38E && c <= 0x38F)
        return c + 0x3F;
    if (c >= 0x410 && c <= 0x42F)
        return c + 0x20;                                          /* Cyrillic */
    if (c >= 0x400 && c <= 0x40F)
        return c + 0x50;
    if (c == 0x490)
        return 0x491;                                             /* Ukrainian's Ґ */
    return c;
}

/* the punctuation a word's ends lose: ASCII's, and the quotes, dashes and
 * marks the 25 write */
static int punct(uint32_t c) {
    return (c < 0x80 && c > 0x20 && strchr("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~", (int)c)) || c == 0xA1 ||
           c == 0xAB || c == 0xB7 || c == 0xBB || c == 0xBF || c == 0x2026 || c == 0x2039 || c == 0x203A ||
           (c >= 0x2010 && c <= 0x2015) || (c >= 0x2018 && c <= 0x201F);
}

/* the code point at s, of n bytes, and its length; a byte that starts no
 * well-formed UTF-8 sequence is itself, one long */
static uint32_t utf8(const unsigned char *s, size_t n, size_t *len) {
    uint32_t c = s[0];
    size_t k = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
    if (k <= 1 || k > n) {
        *len = 1;
        return c;
    }
    c &= 0x7F >> k;
    for (size_t i = 1; i < k; i++) {
        if ((s[i] & 0xC0) != 0x80) {
            *len = 1;
            return s[0];
        }
        c = c << 6 | (s[i] & 0x3F);
    }
    *len = k;
    return c;
}

static size_t put8(char *out, uint32_t c) {
    if (c < 0x80) { out[0] = (char)c; return 1; }
    if (c < 0x800) { out[0] = (char)(0xC0 | c >> 6); out[1] = (char)(0x80 | (c & 0x3F)); return 2; }
    if (c < 0x10000) {
        out[0] = (char)(0xE0 | c >> 12); out[1] = (char)(0x80 | (c >> 6 & 0x3F)); out[2] = (char)(0x80 | (c & 0x3F));
        return 3;
    }
    out[0] = (char)(0xF0 | c >> 18); out[1] = (char)(0x80 | (c >> 12 & 0x3F));
    out[2] = (char)(0x80 | (c >> 6 & 0x3F)); out[3] = (char)(0x80 | (c & 0x3F));
    return 4;
}

/* word w as the table holds words, in out[WORD_MAX]: its ends' punctuation
 * off and its capitals small; its length, 0 if nothing is left or it will
 * not fit */
static size_t normal(const char *w, char *out) {
    const unsigned char *s = (const unsigned char *)w;
    size_t n = strlen(w), a = 0, b = n, len;
    while (a < b && punct(utf8(s + a, b - a, &len)))
        a += len;
    /* the last code point: back over its continuation bytes */
    while (a < b) {
        size_t start = b - 1;
        while (start > a && (s[start] & 0xC0) == 0x80 && b - start < 4)
            start--;
        if (!punct(utf8(s + start, b - start, &len)) || start + len != b)
            break;
        b = start;
    }
    size_t o = 0;
    for (size_t i = a; i < b; i += len) {
        uint32_t c = fold(utf8(s + i, b - i, &len));
        if (o + 4 >= WORD_MAX)
            return 0;
        o += put8(out + o, c);
    }
    out[o] = 0;
    return o;
}

/* the table's entry for a normalized word, or -1 */
static long entry(const char *w) {
    size_t lo = 0, hi = sizeof PK_LANG_WORDS / sizeof *PK_LANG_WORDS;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int c = strcmp(PK_LANG_WORDS[mid].w, w);
        if (!c)
            return (long)mid;
        if (c < 0) lo = mid + 1; else hi = mid;
    }
    return -1;
}

/* Each language's score for words [0, n), into score[LANG_N], weighted or
 * every common word 100; the number of words, punctuation alone not one. */
static size_t scores(const pk_tword *w, size_t n, int weighted, int64_t *score) {
    memset(score, 0, LANG_N * sizeof *score);
    size_t words = 0;
    char buf[WORD_MAX];
    for (size_t i = 0; i < n; i++) {
        if (!w[i].text || !normal(w[i].text, buf))
            continue;
        words++;
        long e = entry(buf);
        if (e < 0)
            continue;
        for (size_t l = 0; l < LANG_N; l++)
            if (PK_LANG_WORDS[e].langs >> l & 1)
                score[l] += weighted ? PK_LANG_WORDS[e].weight : 100;
    }
    return words;
}

/* the winner of score[], if it wins: at least LANG_MIN_WORDS words and
 * LANG_MARGIN percent of the runner-up's score */
static int winner(const int64_t *score, size_t words, int64_t margin) {
    size_t best = 0, next = 1;
    if (score[next] > score[best]) best = 1, next = 0;
    for (size_t l = 2; l < LANG_N; l++)
        if (score[l] > score[best]) next = best, best = l;
        else if (score[l] > score[next]) next = l;
    if (words < LANG_MIN_WORDS || score[best] <= 0 || score[best] * 100 < score[next] * margin)
        return -1;
    return (int)best;
}

/* A language told by its writing alone, of those Cohere Transcribe and
 * GigaAM write and the 25 do not: Japanese by its kana, Chinese by Chinese
 * characters with none, Korean by Hangul, Arabic by its letters, Georgian
 * and Armenian by theirs, and Vietnamese by the vowels no other of them
 * writes (ơ ư and the ones with a tone mark, U+1EA0 to U+1EF9), in a fifth
 * of its words at the least. NULL for any other text, or fewer than
 * LANG_MIN_WORDS of the letters that tell.
 *
 * Of the 707 transcripts of FLEURS's dev sets in the five, 703 are told
 * and none wrongly (a Chinese one and three Vietnamese of a few words are
 * no answer), and of the 1278 in nine of the 25 none is told
 * (tests/langcheck --scripts, 2026-12-08). In Cohere nano's transcripts
 * of 60 recordings a language, the Vietnamese vowels are in 29% of a
 * recording's words at the least (52% at the median), and kana are 43% to
 * 82% of a Japanese recording's kana and Chinese characters. GigaAM's 60
 * transcripts of FLEURS's Georgian and 60 of its Armenian are all told
 * (tests/langcheck --guess, 2026-12-19). */
static const char *by_script(const pk_tword *w, size_t n) {
    size_t kana = 0, han = 0, hangul = 0, arabic = 0, georgian = 0, armenian = 0, other = 0, viet = 0, words = 0;
    for (size_t i = 0; i < n; i++) {
        const unsigned char *s = (const unsigned char *)(w[i].text ? w[i].text : "");
        size_t len, left = strlen((const char *)s);
        int tone = 0, letters = 0;
        for (; left; s += len, left -= len) {
            const uint32_t c = utf8(s, left, &len);
            if ((c >= 0x3041 && c <= 0x30FF && c != 0x30FB) || (c >= 0x31F0 && c <= 0x31FF))
                kana++;
            else if ((c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0xF900 && c <= 0xFAFF)
                     || (c >= 0x20000 && c <= 0x3FFFD))
                han++;
            else if ((c >= 0xAC00 && c <= 0xD7A3) || (c >= 0x1100 && c <= 0x11FF))
                hangul++;
            else if ((c >= 0x620 && c <= 0x64A) || (c >= 0x671 && c <= 0x6D3))
                arabic++;
            else if ((c >= 0x10A0 && c <= 0x10FF && c != 0x10FB) || (c >= 0x1C90 && c <= 0x1CBF)
                     || (c >= 0x2D00 && c <= 0x2D2F))
                georgian++;                     /* Mkhedruli, Mtavruli, the old scripts */
            else if ((c >= 0x531 && c <= 0x556) || (c >= 0x560 && c <= 0x588))
                armenian++;                     /* its capitals and small letters */
            else if (c >= 0x530 && c <= 0x58F)
                ;                               /* its marks: ։ ՝ ՞ and the others */
            else if (c >= 0x80 || ((c | 32) >= 'a' && (c | 32) <= 'z')) {
                if (!punct(c))
                    other++, letters++;
                tone |= (c >= 0x1EA0 && c <= 0x1EF9) || c == 0x1A0 || c == 0x1A1 || c == 0x1AF || c == 0x1B0;
            }
        }
        words += letters > 0;
        viet += tone;
    }
    const size_t cjk = kana + han, script = cjk + hangul + arabic + georgian + armenian;
    if (script > other) {
        if (script < LANG_MIN_WORDS)
            return NULL;
        if (georgian > cjk + hangul + arabic + armenian)
            return "ka";
        if (armenian > cjk + hangul + arabic + georgian)
            return "hy";
        if (hangul >= cjk && hangul >= arabic)
            return "ko";
        if (arabic >= cjk)
            return "ar";
        return 10 * kana >= cjk ? "ja" : "zh";      /* a tenth kana at the least */
    }
    return words >= LANG_MIN_WORDS && 5 * viet >= words ? "vi" : NULL;
}

/* Nine of GigaAM's languages, which the 25 are not, by the letters of
 * their alphabets: each one's letters past ASCII, those of them that tell
 * it, and for Uzbek its o' and g'. Kazakh, Kyrgyz, Tatar and Bashkir write
 * Russian's letters and more, Belarusian and Tajik Russian's less a few
 * and more; Azerbaijani, Turkmen and Uzbek ASCII's and more. A text is a
 * language's when two of its words at least, and a twentieth, hold a
 * letter that tells it, and the words holding a letter it does not write
 * are a sixth as many at the most, and for a Russian-script alphabet half
 * its words at the most are in Latin letters; of the languages that pass,
 * the one with the fewest letters, as a Kyrgyz text, whose ң ө ү Kazakh,
 * Tatar and Bashkir write too, passes for all four; two as few are no
 * answer.
 * Belarusian's і is Ukrainian's too, so a Belarusian text needs a word
 * with ў, ы or э, which Ukrainian does not write, and Turkmen's ý is
 * Czech's and Slovak's, so ň and ş tell it alone: else short Ukrainian
 * and Slovak texts passed (5 and 2 of the 25's held-out texts of 10
 * words). Azerbaijani is told by ə alone, which Turkish does not write. A
 * sixth and not a tenth, because GigaAM's Uzbek drifts into Tajik's
 * Cyrillic now and then: 10 of the 629 words of its transcript of the 60
 * recordings run together, which a tenth left no answer.
 *
 * Of the nine's 1,062 sentences in the references of GigaAM's 1,400
 * recordings (FLEURS's dev and Common Voice's), 742 are told by their
 * letters and none wrongly; of their texts of 20 words 800 of 861, and of
 * 50 words 338 of 342. Of GigaAM's transcripts of the 540 recordings, one
 * sentence each, 311 are told, and one wrongly: a Bashkir sentence of 11
 * words whose letters are all Tatar's too; of them as texts of 20 words
 * 336 of 365, and of 50 words 143 of 145, none wrongly. Of the 25's
 * held-out transcripts as texts of 10, 20 and 50 words none is, so each is
 * called what it was before, and none of GigaAM's in its other ten
 * languages (tests/langcheck --guess, 2026-12-19). In those texts none of
 * the 25 writes ў ғ җ ҙ қ ҡ ң ҫ ү ұ ҳ ҷ һ ә ӣ ө ӯ ə ı ğ, and Uzbek's o' and g'
 * are in 11.5% of its words and 0.15% of any of the 25's at the most. The
 * rest of the nine's texts go on to the commonest words, which call 10 of
 * the 540 one of the 25 (Uzbek Romanian 6 times), where they called 91. */
#define TELL_MIN   2            /* words with a letter that tells, at the least */
#define TELL_SHARE 20           /* and a twentieth of the text's */
#define MISFIT     6            /* words with a letter it does not write: a sixth of those at the most */
/* A Russian-script alphabet writes none of ASCII's letters, but a word in
 * them is no misfit (MISFIT): the nine's texts write names and terms in
 * Latin letters, and counted as misfits those words left 719 of the 742
 * references told, 7 more of the 1,062 called another language, and 306
 * of GigaAM's 311 transcripts, 2 more called another. A text whose words
 * in Latin letters are more than half is none of those languages', where
 * 40 words of English with two Kyrgyz ones in it passed for Kyrgyz; that
 * changed no text above, nor any of the 25's held-out ones
 * (tests/langcheck --guess, 2026-12-20). */
#define LATIN_SHARE 2

typedef struct {
    const char    *code;
    int            russian;     /* Russian's 33 letters, but those of lacks */
    const uint32_t lacks[4];
    const uint32_t more[10];    /* its letters past ASCII and Russian's, small */
    const uint32_t tells[10];   /* those that tell it */
    const uint32_t needs[4];    /* one word at least holds one of these */
    int            apostrophe;  /* o' and g' tell it */
} alphabet;

static const alphabet ALPHABETS[] = {
    { "be", 1, { 0x438, 0x449, 0x44A }, { 0x456, 0x45E }, { 0x456, 0x45E }, { 0x45E, 0x44B, 0x44D }, 0 },
    { "kk", 1, { 0 }, { 0x456, 0x493, 0x49B, 0x4A3, 0x4AF, 0x4B1, 0x4BB, 0x4D9, 0x4E9 },
      { 0x493, 0x49B, 0x4A3, 0x4AF, 0x4B1, 0x4BB, 0x4D9, 0x4E9 }, { 0 }, 0 },
    { "ky", 1, { 0 }, { 0x4A3, 0x4AF, 0x4E9 }, { 0x4A3, 0x4AF, 0x4E9 }, { 0 }, 0 },
    { "tt", 1, { 0 }, { 0x497, 0x4A3, 0x4AF, 0x4BB, 0x4D9, 0x4E9 }, { 0x497, 0x4A3, 0x4AF, 0x4BB, 0x4D9, 0x4E9 },
      { 0 }, 0 },
    { "ba", 1, { 0 }, { 0x493, 0x499, 0x4A1, 0x4A3, 0x4AB, 0x4AF, 0x4BB, 0x4D9, 0x4E9 },
      { 0x493, 0x499, 0x4A1, 0x4A3, 0x4AB, 0x4AF, 0x4BB, 0x4D9, 0x4E9 }, { 0 }, 0 },
    { "tg", 1, { 0x446, 0x449, 0x44B, 0x44C }, { 0x493, 0x49B, 0x4B3, 0x4B7, 0x4E3, 0x4EF },
      { 0x493, 0x49B, 0x4B3, 0x4B7, 0x4E3, 0x4EF }, { 0 }, 0 },
    { "az", 0, { 0 }, { 0xE7, 0xF6, 0xFC, 0x11F, 0x131, 0x15F, 0x259 }, { 0x259 }, { 0 }, 0 },
    { "tk", 0, { 0 }, { 0xE4, 0xE7, 0xF6, 0xFC, 0xFD, 0x148, 0x15F, 0x17E }, { 0x148, 0x15F }, { 0 }, 0 },
    { "uz", 0, { 0 }, { 0 }, { 0 }, { 0 }, 1 },
};
/* be  и щ ъ out, і ў in; ў ы э needed     tg  ц щ ы ь out, ғ қ ҳ ҷ ӣ ӯ in
 * kk  і ғ қ ң ү ұ һ ә ө, і no tell         az  ç ö ü ğ ı ş ə, ə the tell
 * ky  ң ү ө                                tk  ä ç ö ü ý ň ş ž, ň ş the tells
 * tt  җ ң ү һ ә ө                          uz  ASCII's, with o' and g'
 * ba  ғ ҙ ҡ ң ҫ ү һ ә ө */
#define ALPHABETS_N (sizeof ALPHABETS / sizeof *ALPHABETS)

/* whether c is among the first cap of set, which ends at a 0 */
static int among(const uint32_t *set, size_t cap, uint32_t c) {
    for (size_t k = 0; k < cap && set[k]; k++)
        if (set[k] == c)
            return 1;
    return 0;
}

#define AMONG(set, c) among(set, sizeof set / sizeof *set, c)

/* the letters of a's alphabet past ASCII */
static size_t letters_of(const alphabet *a) {
    size_t n = a->russian ? 33 : 0;
    for (size_t k = 0; k < sizeof a->lacks / sizeof *a->lacks && a->lacks[k]; k++)
        n--;
    for (size_t k = 0; k < sizeof a->more / sizeof *a->more && a->more[k]; k++)
        n++;
    return n;
}

/* whether a writes c, a small letter past ASCII */
static int writes(const alphabet *a, uint32_t c) {
    if (a->russian && ((c >= 0x430 && c <= 0x44F) || c == 0x451) && !AMONG(a->lacks, c))
        return 1;
    return AMONG(a->more, c);
}

/* c small, for the nine's letters too: fold's, and Cyrillic's further
 * pairs, Ə and İ */
static uint32_t small(uint32_t c) {
    if (((c >= 0x492 && c <= 0x4BF) || (c >= 0x4D0 && c <= 0x4FF)) && c % 2 == 0)
        return c + 1;
    if (c == 0x18F)
        return 0x259;
    if (c == 0x130)
        return 'i';
    return fold(c);
}

/* a letter of a word: ASCII's, and past it whatever is no punctuation,
 * modifier, combining mark or symbol */
static int letter(uint32_t c) {
    if (c < 0x80)
        return (c | 32) >= 'a' && (c | 32) <= 'z';
    return c >= 0xC0 && c != 0xD7 && c != 0xF7 && !(c >= 0x2B0 && c <= 0x36F) && !(c >= 0x2000 && c <= 0x2BFF)
           && !punct(c);
}

/* the apostrophes Uzbek's o' and g' are written with: ' ʻ ʼ ‘ ’ ` */
static int apostrophe(uint32_t c) {
    return c == '\'' || c == 0x2BB || c == 0x2BC || c == 0x2018 || c == 0x2019 || c == '`';
}

static const char *by_letters(const pk_tword *w, size_t n) {
    size_t words = 0, latin = 0, tell[ALPHABETS_N] = { 0 }, misfit[ALPHABETS_N] = { 0 }, need[ALPHABETS_N] = { 0 };
    for (size_t i = 0; i < n; i++) {
        const unsigned char *s = (const unsigned char *)(w[i].text ? w[i].text : "");
        size_t len, left = strlen((const char *)s);
        int letters = 0, uz = 0, s_next = 0, ascii = 0;
        unsigned told = 0, odd = 0, needed = 0;     /* a bit a language */
        uint32_t c1 = 0, c2 = 0;                    /* the two before */
        for (; left; s += len, left -= len) {
            const uint32_t c = small(utf8(s, left, &len));
            const int is = letter(c);
            uz |= s_next && is;                     /* o's: a letter after the s */
            s_next = 0;
            if (is && (c2 == 'o' || c2 == 'g') && apostrophe(c1)) {
                if (c == 's')                       /* English's dog's, not Uzbek's */
                    s_next = 1;
                else
                    uz = 1;
            }
            c2 = c1, c1 = c;
            if (!is)
                continue;
            letters++;
            if (c < 0x80) {
                ascii = 1;
                continue;
            }
            for (size_t l = 0; l < ALPHABETS_N; l++) {
                const alphabet *a = &ALPHABETS[l];
                told |= (unsigned)AMONG(a->tells, c) << l;
                needed |= (unsigned)AMONG(a->needs, c) << l;
                odd |= (unsigned)!writes(a, c) << l;
            }
        }
        if (!letters)
            continue;
        words++;
        latin += ascii;             /* a word with ASCII's letters (LATIN_SHARE) */
        for (size_t l = 0; l < ALPHABETS_N; l++) {
            tell[l] += (told >> l & 1) || (ALPHABETS[l].apostrophe && uz);
            misfit[l] += odd >> l & 1;
            need[l] += needed >> l & 1;
        }
    }
    if (words < LANG_MIN_WORDS)
        return NULL;
    const char *best = NULL;
    size_t fewest = 0;
    int tie = 0;
    for (size_t l = 0; l < ALPHABETS_N; l++) {
        const alphabet *a = &ALPHABETS[l];
        if (tell[l] < TELL_MIN || tell[l] * TELL_SHARE < words || misfit[l] * MISFIT > tell[l]
            || (a->needs[0] && !need[l]) || (a->russian && latin * LATIN_SHARE > words))
            continue;
        const size_t size = letters_of(a);
        if (!best || size < fewest)
            best = a->code, fewest = size, tie = 0;
        else if (size == fewest)
            tie = 1;
    }
    return tie ? NULL : best;
}

const char *pk_language_guess(const pk_tword *w, size_t n) {
    const char *told = by_script(w, n);
    if (!told)
        told = by_letters(w, n);
    if (told)
        return told;
    int64_t score[LANG_N];
    int l = winner(score, scores(w, n, 1, score), LANG_MARGIN);
    return l < 0 ? NULL : PK_LANG_CODES[l];
}
