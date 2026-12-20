/*
 * The letters' case in the alphabets the models write, for the library's
 * two readers of it: core/sentences.c, which asks whether a word starts
 * with a capital, and core/transcribe.c, which asks whether two words have
 * the same letters, case aside, where chunks meet and where a stretch heard
 * again ends. One fold for both, so that a letter the sentence rules know
 * as a capital (Azerbaijani's Ə, Kazakh's Ә and Қ, Armenian's capitals,
 * Romanian's Ș and Ț, Greek's accented capitals) is the same letter as its
 * small one at a seam too.
 */
#ifndef PK_LETTERS_H
#define PK_LETTERS_H

#include <stdint.h>

/* c's case in the alphabets the models write - Latin's blocks as far as
 * their languages use them, Greek's, Cyrillic's and Armenian's: 1 a
 * capital, -1 a small letter, 0 neither (a digit, a mark, another script,
 * Georgian, which has none) */
static inline int pk_letter_case(uint32_t c) {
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

/* c in lower case, for the letters pk_letter_case knows */
static inline uint32_t pk_fold(uint32_t c) {
    if (pk_letter_case(c) != 1)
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

#endif
