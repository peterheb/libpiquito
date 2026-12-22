/* Cohere Transcribe 2's word times: when each word of a chunk's transcript
 * was said.
 *
 * The decoder writes text and no times. The checkpoint times it afterwards
 * from two more heads on the encoder, and this is transformers'
 * CohereAsrV2Processor.align_word_timestamps for a chunk, in four steps:
 *
 *   labels     each word's text through the alignment tokenizer: folded
 *              (NFKC, case), its punctuation dropped, and cut into the
 *              pieces the CTC head was trained on
 *   alignment  the CTC head gives every 80 ms frame a distribution over
 *              those pieces and a blank; the likeliest way to lay the
 *              labels over the frames in order (a Viterbi search) gives
 *              each label its frames
 *   boundaries the word boundary head, a small convolutional network over
 *              the features and a later block's output, scores every 10 ms
 *              frame as a word's start and as a word's end
 *   placement  a dynamic program moves each word's start and end from the
 *              alignment's to the best-scored frames near them, the words
 *              kept in order and none shorter than 60 ms
 *
 * What comes out is a frame of 10 ms for every token, so that the rest of
 * libpiquito reads a Cohere transcript as it reads Parakeet's.
 *
 * Two things are not transformers' to the letter, and docs/COHERE.md has
 * what each was measured to change. The alignment tokenizer's text
 * folding is a table over the characters the vocabulary can write, made
 * with Python's unicodedata when the file was (tools/piquito_tools/
 * cohere.py), where transformers runs Unicode's algorithms on the text.
 * And the words are the transcript's tokens grouped at their word marks,
 * where transformers decodes the tokens to text and splits that again.
 */
#include "asr.h"
#include "cohere.h"
#include "kernels.h"
#include "os.h"
#include "passes.h"
#include "pkf.h"
#include "vmath.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { CLASS_KEEP = 0, CLASS_DROP = 1, CLASS_DIGIT = 2, CLASS_DOT = 3, CLASS_ARABIC_DOT = 4,
       CLASS_SPACE = 5, CLASS_LETTER = 8 };

#define WORD_CHARS 512         /* the characters of a word that are read: no word is longer */
#define SYM_UNKNOWN (-2)       /* a character the alignment tokenizer has no piece for */

/* ----------------------------------------------------------- the tables --- */

/* The row of align.char for code point cp, or NULL */
static const int32_t *char_row(const pk_co_align *a, int32_t cp) {
    size_t lo = 0, hi = a->n_char;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        const int32_t *r = a->chr + 4 * mid;
        if (r[0] == cp)
            return r;
        if (r[0] < cp)
            lo = mid + 1;
        else
            hi = mid;
    }
    return NULL;
}

/* cp's class, CLASS_*: its range's in align.class, or kept */
static int class_of(const pk_co_align *a, int32_t cp) {
    size_t lo = 0, hi = a->n_class;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        const int32_t *r = a->klass + 3 * mid;
        if (cp < r[0])
            hi = mid;
        else if (cp > r[1])
            lo = mid + 1;
        else
            return r[2];
    }
    return CLASS_KEEP;
}

/* The row of a table of `width` whose first two columns are (x, y), or NULL */
static const int32_t *pair_row(const int32_t *t, size_t n, int width, int32_t x, int32_t y) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        const int32_t *r = t + (size_t)width * mid;
        if (r[0] == x && r[1] == y)
            return r;
        if (r[0] < x || (r[0] == x && r[1] < y))
            lo = mid + 1;
        else
            hi = mid;
    }
    return NULL;
}

/* The code point at s[*i], and *i past it; a byte that starts no character
 * is itself, with *bad set */
static int32_t utf8_next(const unsigned char *s, size_t n, size_t *i, int *bad) {
    const unsigned char c = s[*i];
    const size_t k = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
    int32_t cp = k == 1 ? c : k == 2 ? c & 0x1F : k == 3 ? c & 0x0F : c & 0x07;
    *bad = !k || *i + k > n;
    for (size_t j = 1; !*bad && j < k; j++) {
        *bad = (s[*i + j] & 0xC0) != 0x80;
        cp = (cp << 6) | (s[*i + j] & 0x3F);
    }
    if (*bad) {
        *i += 1;
        return c;
    }
    *i += k;
    return cp;
}

static size_t utf8_put(int32_t cp, unsigned char *out) {
    if (cp < 0x80) {
        out[0] = (unsigned char)cp;
        return 1;
    }
    if (cp < 0x800) {
        out[0] = (unsigned char)(0xC0 | (cp >> 6));
        out[1] = (unsigned char)(0x80 | (cp & 0x3F));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = (unsigned char)(0xE0 | (cp >> 12));
        out[1] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
        out[2] = (unsigned char)(0x80 | (cp & 0x3F));
        return 3;
    }
    out[0] = (unsigned char)(0xF0 | (cp >> 18));
    out[1] = (unsigned char)(0x80 | ((cp >> 12) & 0x3F));
    out[2] = (unsigned char)(0x80 | ((cp >> 6) & 0x3F));
    out[3] = (unsigned char)(0x80 | (cp & 0x3F));
    return 4;
}

/* transformers' _is_chinese_or_japanese_char: a Chinese character or kana */
static int is_cjk(int32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF)
        || (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF)
        || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F) || (c >= 0x3040 && c <= 0x30FF)
        || (c >= 0x31F0 && c <= 0x31FF) || (c >= 0xFF66 && c <= 0xFF9F);
}

/* --------------------------------------------------------------- labels --- */

typedef struct { int32_t cp, cls; } folded;

/* A word's text, n bytes, to the alignment head's labels: at most cap of
 * them into out, and how many there are.
 *
 * As transformers' _map_to_ctc_labels: the text NFKC and case-folded; then
 * the alignment tokenizer's normalizer, which makes white space one space,
 * drops control characters, punctuation and symbols but a point between
 * two digits, and puts the word mark in front; then its BPE, a piece a
 * character joined by the merges in the order of their rank; and the
 * labels that are the word mark alone, the head's blank, left out. */
static size_t word_labels(const pk_model *m, const unsigned char *s, size_t n, int32_t *out, size_t cap) {
    const pk_coherew *w = m->co;
    const pk_co_align *a = &w->al;
    int32_t cps[WORD_CHARS];
    unsigned char bad[WORD_CHARS];
    size_t nc = 0;
    for (size_t i = 0; i < n && nc < WORD_CHARS;) {
        int b;
        cps[nc] = utf8_next(s, n, &i, &b);
        bad[nc++] = (unsigned char)b;
    }
    /* NFC's part of NFKC: a character and the mark after it made one */
    size_t k = 0;
    for (size_t i = 0; i < nc; i++) {
        const int32_t *r = k && !bad[i] && !bad[k - 1] ? pair_row(a->compose, a->n_compose, 3, cps[k - 1], cps[i]) : NULL;
        if (r)
            cps[k - 1] = r[2];
        else {
            cps[k] = cps[i];
            bad[k++] = bad[i];
        }
    }
    nc = k;
    /* each character's folded form, with what the normalizer does to it; a
     * byte that is no character is kept as it is, negative */
    folded f[WORD_CHARS];
    size_t nf = 0;
    for (size_t i = 0; i < nc && nf < WORD_CHARS; i++) {
        const int32_t *r = bad[i] ? NULL : char_row(a, cps[i]);
        if (bad[i]) {
            f[nf++] = (folded){ -1 - cps[i], CLASS_KEEP };
        } else if (r && r[3]) {
            for (int32_t j = 0; j < r[3] && nf < WORD_CHARS; j++) {
                const int32_t c = a->fold[r[2] + j];
                f[nf++] = (folded){ c, class_of(a, c) & 7 };
            }
        } else
            f[nf++] = (folded){ cps[i], class_of(a, cps[i]) & 7 };
    }
    /* runs of white space to one space */
    k = 0;
    for (size_t i = 0; i < nf; i++)
        if (f[i].cls != CLASS_SPACE || !k || f[k - 1].cls != CLASS_SPACE)
            f[k++] = f[i];
    nf = k;
    /* the Arabic decimal point between two digits is a point */
    for (size_t i = 1; i + 1 < nf; i++)
        if (f[i].cls == CLASS_ARABIC_DOT && f[i - 1].cls == CLASS_DIGIT && f[i + 1].cls == CLASS_DIGIT)
            f[i] = (folded){ '.', CLASS_DOT };
    /* what is dropped: by each character's neighbours before any is */
    unsigned char keep[WORD_CHARS];
    for (size_t i = 0; i < nf; i++)
        keep[i] = f[i].cls == CLASS_DOT ? i && i + 1 < nf && f[i - 1].cls == CLASS_DIGIT && f[i + 1].cls == CLASS_DIGIT
                : f[i].cls != CLASS_DROP && f[i].cls != CLASS_ARABIC_DOT;
    k = 0;
    for (size_t i = 0; i < nf; i++)
        if (keep[i])
            f[k++] = f[i];
    nf = k;
    while (nf && f[nf - 1].cls == CLASS_SPACE)
        nf--;
    size_t first = 0;
    while (first < nf && f[first].cls == CLASS_SPACE)
        first++;

    /* the pieces: the word mark, then a piece a character, a space the
     * word mark, and a character with no piece its bytes' pieces */
    int32_t sym[4 * WORD_CHARS + 1];
    size_t ns = 0;
    sym[ns++] = (int32_t)w->tok_start;
    for (size_t i = first; i < nf; i++) {
        if (f[i].cls == CLASS_SPACE) {
            sym[ns++] = (int32_t)w->tok_start;
            continue;
        }
        const int32_t *r = f[i].cp >= 0 ? char_row(a, f[i].cp) : NULL;
        if (r && r[1] >= 0) {
            sym[ns++] = r[1];
            continue;
        }
        unsigned char b[4];
        const size_t nb = f[i].cp >= 0 ? utf8_put(f[i].cp, b) : (b[0] = (unsigned char)(-1 - f[i].cp), 1);
        int ok = 1;
        for (size_t j = 0; j < nb; j++)
            ok = ok && a->byte_piece[b[j]] >= 0 && a->piece[a->byte_piece[b[j]]] >= 0;
        if (!ok)
            sym[ns++] = SYM_UNKNOWN;
        for (size_t j = 0; ok && j < nb; j++)
            sym[ns++] = a->byte_piece[b[j]];
    }
    /* the merges: the pair of the lowest rank, the leftmost of them, until
     * no pair is one */
    for (;;) {
        size_t at = 0;
        const int32_t *best = NULL;
        for (size_t i = 0; i + 1 < ns; i++) {
            const int32_t *r = sym[i] >= 0 && sym[i + 1] >= 0 ? pair_row(a->merge, a->n_merge, 4, sym[i], sym[i + 1]) : NULL;
            if (r && (!best || r[3] < best[3])) {
                best = r;
                at = i;
            }
        }
        if (!best)
            break;
        sym[at] = best[2];
        memmove(sym + at + 1, sym + at + 2, (ns - at - 2) * sizeof *sym);
        ns--;
    }
    size_t nl = 0;
    for (size_t i = 0; i < ns; i++) {
        /* the unknown piece is label 0, and fused: one for a run of them */
        const int32_t l = sym[i] == SYM_UNKNOWN || a->piece[sym[i]] < 0 ? 0 : a->piece[sym[i]];
        if (l == (int32_t)a->labels - 1 || (l == 0 && i && (sym[i - 1] == SYM_UNKNOWN || a->piece[sym[i - 1]] < 0)))
            continue;
        if (nl < cap)
            out[nl] = l;
        nl++;
    }
    return nl;
}

/* ---------------------------------------------------------------- words --- */

/* A piece's bytes as the transcript writes them, without its word mark:
 * how many, at *out; *mark whether it had the mark, *byte whether it is a
 * byte piece's one, a part of a character. 0 for a piece that writes
 * nothing. */
static size_t piece_bytes(const pk_model *m, uint32_t id, const unsigned char **out, int *byte, int *mark) {
    *mark = *byte = 0;
    if (id >= m->n_pieces)
        return 0;
    const int type = m->piece_type[id];
    const unsigned char *s = (const unsigned char *)m->piece_text + m->piece_off[id];
    size_t n = m->piece_off[id + 1] - m->piece_off[id];
    if (type == PK_PIECE_BYTE) {
        *byte = 1;
        *out = s;
        return n;
    }
    if (type != PK_PIECE_NORMAL && type != PK_PIECE_USER)
        return 0;
    if (n >= 3 && s[0] == 0xE2 && s[1] == 0x96 && s[2] == 0x81) {
        *mark = 1;
        s += 3;
        n -= 3;
    }
    *out = s;
    return n;
}

/* Whether the transcript is written without spaces, so that its tokens
 * are timed and not its words: Japanese or Chinese by the prompt, or with
 * no language given, most of its letters Chinese characters or kana. */
static int no_spaces(const pk_model *m, const char *language, const void *ids, size_t stride, size_t n) {
    if (language)
        return !strcmp(language, "ja") || !strcmp(language, "zh");
    if (!m->co->has_align)                  /* the letters' classes are the alignment's tables */
        return 0;
    size_t letters = 0, cjk = 0;
    for (size_t i = 0; i < n; i++) {
        const unsigned char *s;
        int byte, mark;
        const uint32_t id = *(const uint32_t *)(const void *)((const char *)ids + i * stride);
        const size_t len = piece_bytes(m, id, &s, &byte, &mark);
        for (size_t j = 0; j < len;) {
            int bad;
            const int32_t cp = utf8_next(s, len, &j, &bad);
            if (!bad && (class_of(&m->co->al, cp) & CLASS_LETTER)) {
                letters++;
                cjk += (size_t)is_cjk(cp);
            }
        }
    }
    return 2 * cjk > letters;
}

/* The words co_words makes, from tokens that carry their times
 * (token_times): a word's first token starts it and its last ends it.
 * The language is not known here, so text is taken to be without spaces
 * by its letters alone.
 *
 * Without spaces a word is a token, as transformers times them, but for
 * what would leave a word that cannot stand alone: the later bytes of a
 * character written in byte pieces (a word of half a character has no
 * text: of FLEURS's 60 Chinese recordings 29 have such a character, and
 * each lost its chunk's words' texts from there on, 2026-12-08); marks
 * that close a word ("、" "。" "」"), which go with the word before them as a
 * comma does in English, and marks that open one, with the word after;
 * and a piece of Latin letters or digits after another ("20" "19", "Net"
 * "flix"), a point, comma, colon or apostrophe between them too ("7" "."
 * "4"): as a word of its own "7." ended a sentence, and "4の地震" began the
 * next. */
size_t co_tok_words(const pk_model *m, const pk_ftok *t, size_t n, pk_fword *out) {
    const int each = no_spaces(m, NULL, t, sizeof *t, n);
    size_t k = 0;
    int text = 0;                           /* the open word has a byte written, */
    int opens = 0;                          /* all of them marks that open, */
    int last_cjk = 0;                       /* previous non-punct token was CJK/kana */
    unsigned char last = 0;                 /* this its last one, */
    int inner = 0;                          /* and that a mark after a letter or digit, */
                                            /* as inside a number or a Latin word */
    for (size_t i = 0; i < n; i++) {
        const unsigned char *s;
        int is_byte, mark;
        const size_t pn = piece_bytes(m, (uint32_t)t[i].id, &s, &is_byte, &mark);
        const int punct = pn && !is_byte ? pk_punct_piece((const char *)s, pn) : 0;
        int cur_cjk = 0;
        if (pn && !is_byte) {
            size_t pos = 0;
            int bad = 0;
            const int32_t cp = utf8_next(s, pn, &pos, &bad);
            cur_cjk = !bad && is_cjk(cp);
        } else if (pn && is_byte) {
            cur_cjk = s[0] >= 0xE3 && s[0] <= 0xE9;
        }
#define ALNUM(c) (((c) >= '0' && (c) <= '9') || (((c) | 32) >= 'a' && ((c) | 32) <= 'z'))
        const int joins = pn && !mark && (is_byte ? (s[0] & 0xC0) == 0x80
                                                  : punct == 1 || opens || ((ALNUM(last) || inner) && ALNUM(s[0])));
        /* a word with nothing written yet, a mark alone or tokens that
         * write nothing, takes what follows it; in mixed CJK/Latin chunks
         * (e.g. after a language-switch retry), CJK tokens keep word breaks
         * even when Latin letters outnumber CJK across the chunk */
        const int cjk_break = cur_cjk || last_cjk;
        if (k == 0 || (text && (mark || ((each || cjk_break) && pn && !joins)))) {
            out[k++] = (pk_fword){ (int32_t)i, 0, t[i].frame, t[i].frame };
            text = 0;
        }
        if (pn && !text) {
            out[k - 1].start = t[i].frame;
            text = 1;
            opens = 1;
        }
        if (pn) {
            opens &= punct == 2;
            const unsigned char before = pn > 1 ? s[pn - 2] : last;
            last = s[pn - 1];
            inner = strchr(".,:'", last) && last && ALNUM(before);
            if (is_byte) {
                if ((s[0] & 0xC0) != 0x80)
                    last_cjk = s[0] >= 0xE3 && s[0] <= 0xE9;
            } else if (!punct) {
                last_cjk = cur_cjk;
            }
        }
        out[k - 1].ntok++;
        out[k - 1].end = t[i].frame + t[i].dur;
    }
#undef ALNUM
    /* with nothing after it to take, a word that wrote nothing is none:
     * Cohere writes the word mark alone for a chunk with no words in it
     * (nano and 2B, for the 14.4 s that end a 12.8-minute recording), and
     * kept, it made a caption and a segment with no text that spanned the
     * chunk; after a chunk's last word it made an empty word glued to it */
    return k - (k && !text);
}

/* The chunk's tokens as words, each with its labels: c->words, c->labels.
 * A word is the tokens from one with the word mark up to the next; without
 * spaces, a token.
 * 0, or -1 out of memory. */
int co_words(pk_cohere *c, const char *language, const uint32_t *ids, size_t n) {
    const pk_model *m = c->m;
    const int each = no_spaces(m, language, ids, sizeof *ids, n);
    /* a word has a label for each byte of its text at most, and one for
     * its mark */
    size_t room = 0;
    for (size_t i = 0; i < n; i++)
        room += 1 + (ids[i] < m->n_pieces ? m->piece_off[ids[i] + 1] - m->piece_off[ids[i]] : 0);
    if (co_grow((void **)&c->words, &c->words_cap, (n + 1) * sizeof *c->words)
        || co_grow((void **)&c->labels, &c->labels_cap, (room + 1) * sizeof(int32_t)))
        return -1;
    const size_t lcap = c->labels_cap / sizeof(int32_t);
    unsigned char text[4 * WORD_CHARS];
    size_t nw = 0, nl = 0, len = 0;
    int open = 0;
    for (size_t i = 0; i <= n; i++) {
        const unsigned char *s = NULL;
        int is_byte = 0, mark = 0;
        const size_t pn = i < n ? piece_bytes(m, ids[i], &s, &is_byte, &mark) : 0;
        const int writes = i < n && (pn || mark);
        const int starts = writes && (mark || !open || each);
        if (open && (i == n || starts)) {
            /* the word is whole: its labels */
            co_word *wd = &c->words[nw - 1];
            wd->count = (uint32_t)(i - wd->first);
            wd->lab0 = (uint32_t)nl;
            size_t got = word_labels(m, text, len, c->labels + nl, lcap - nl);
            if (got > lcap - nl)
                got = lcap - nl;
            wd->nlab = (uint32_t)got;
            nl += got;
            open = 0;
        }
        if (i == n)
            break;
        if (starts) {
            c->words[nw++] = (co_word){ (uint32_t)i, 0, 0, 0, -1, -1 };
            len = 0;
            open = 1;
        }
        /* without spaces a byte piece is a word of no text, as transformers
         * decodes one token: the character it is a part of is not timed */
        if (open && writes && !(each && is_byte)) {
            const size_t take = pn < sizeof text - len ? pn : sizeof text - len;
            memcpy(text + len, s, take);
            len += take;
        }
    }
    /* tokens that write nothing after a word are its own */
    for (size_t i = 0; i < nw; i++)
        c->words[i].count = (uint32_t)((i + 1 < nw ? c->words[i + 1].first : n) - c->words[i].first);
    c->n_words = nw;
    c->n_labels = nl;
    return 0;
}

/* ------------------------------------------------------------ alignment --- */

/* The CTC head's rows for the transcript alone. The head is 16 rows a
 * panel (core/pkf.h), and a panel is the least a product makes, so the
 * panels that hold one of the transcript's labels or the blank are
 * computed, a hundred or so of nano's 936 (backend/avx2/CLIMB.md,
 * 2026-12-07). A bfloat16 head, the converter's, is widened a panel at a
 * time into the thread's own float32 copy, 48 KB of nano's and 80 KB of
 * the 2B's, and the product over it is the float32 head's to the bit. */
typedef struct {
    pk_cohere *c;
    const pk_act *act;
    const uint32_t *panel;     /* the panels wanted, in order */
    uint32_t n;                /* how many: out is [A][16 n] */
    float *out;
} ctc_job;

static void ctc_item(void *arg, int i, int th) {
    ctc_job *j = arg;
    const pk_cohere *c = j->c;
    const pk_co_align *a = &c->w->al;
    const pk_mat *m = &a->ctc;
    const uint32_t p = j->panel[i], D = m->cols;
    float *out = j->out + (size_t)i * 16;
    const size_t os = (size_t)j->n * 16;
    if (m->h) {
        float *w = c->ctcw + (size_t)th * D * 16;
        pk_k_bf16_f32(w, m->h + (size_t)p * D * 16, (size_t)D * 16);
        pk_k_gemm_f32(out, os, w, D, 16, D, c->hc, D, c->A, a->ctc_b + p * 16, 0, 0);
        return;
    }
    if (m->f) {
        pk_k_gemm_f32(out, os, m->f + (size_t)p * D * 16, D, 16, D, c->hc, D, c->A, a->ctc_b + p * 16, 0, 0);
        return;
    }
    pk_k_gemm_q8(out, os, m->q.q + (size_t)p * D * 16, m->q.s + p * 16, a->ctc_b + p * 16, 16, j->act, 0);
    if (m->lo.q)
        pk_k_gemm_q8(out, os, m->lo.q + (size_t)p * D * 16, m->lo.s + p * 16, NULL, 16, j->act, 1);
}

/* The labels laid over the frames: torchaudio's forced_align, the Viterbi
 * path of CTC's lattice, whose states are the labels with a blank before
 * each and after the last. em[t][j] is frame t's logit for label j (the
 * blank's at j = L). On return span[j] is label j's first frame and the
 * one after its last. 0, or -1 out of memory.
 *
 * torchaudio is given log probabilities, each frame's logits less the log
 * of the sum of their exponentials. Every path takes one emission from
 * every frame, so that term is in every path's score alike and chooses
 * nothing: the logits serve, and the head's other rows are not needed. A
 * path's score is then a sum of numbers in the tens, kept in float64. */
static int forced_align(pk_cohere *c, const float *em, size_t T, const int32_t *lab, size_t L, uint32_t *span) {
    const size_t S = 2 * L + 1;
    if (co_grow((void **)&c->bp, &c->bp_cap, T * S) || co_grow((void **)&c->alpha, &c->alpha_cap, 2 * S * sizeof(double)))
        return -1;
    double *prev = c->alpha, *cur = c->alpha + S;
    unsigned char *bp = c->bp;
    const double NONE = -INFINITY;
    for (size_t s = 0; s < S; s++)
        prev[s] = NONE;
    prev[0] = em[L];
    prev[1] = em[0];
    memset(bp, 0, S);
    for (size_t t = 1; t < T; t++) {
        const float *e = em + t * (L + 1);
        unsigned char *b = bp + t * S;
        for (size_t s = 0; s < S; s++) {
            const double x0 = prev[s], x1 = s ? prev[s - 1] : NONE;
            /* a label is reached from the label before it, the blank
             * between them skipped, unless the two are the same */
            const double x2 = (s & 1) && s != 1 && lab[s / 2] != lab[s / 2 - 1] ? prev[s - 2] : NONE;
            double best;
            if (x2 > x1 && x2 > x0) {
                best = x2;
                b[s] = 2;
            } else if (x1 > x0 && x1 > x2) {
                best = x1;
                b[s] = 1;
            } else {
                best = x0;
                b[s] = 0;
            }
            cur[s] = best + (double)((s & 1) ? e[s / 2] : e[L]);
        }
        double *sw = prev;
        prev = cur;
        cur = sw;
    }
    size_t s = prev[S - 1] > prev[S - 2] ? S - 1 : S - 2;
    for (size_t j = 0; j < L; j++)
        span[2 * j] = span[2 * j + 1] = 0;
    for (size_t t = T; t-- > 0;) {
        if (s & 1) {
            if (!span[s])                          /* 2 (s / 2) + 1: the label's end, set once */
                span[s] = (uint32_t)t + 1;
            span[s - 1] = (uint32_t)t;
        }
        s -= bp[t * S + s];
    }
    return 0;
}

/* ------------------------------------------------------ the boundary head --- */

typedef struct {
    pk_cohere *c;
    const float *in;
    float *out;
    const float *w, *bias;
    uint32_t T, n, taps, dil, rows;
} conv1_job;

static void conv1_item(void *arg, int item, int th) {
    (void)th;
    conv1_job *j = arg;
    const uint32_t t0 = (uint32_t)item * 16, nt = j->T - t0 < 16 ? j->T - t0 : 16;
    const uint32_t cols = j->taps * j->n;
    pk_k_gemm_f32(j->out + (size_t)t0 * j->rows, j->rows, j->w, cols, j->rows, cols,
                  j->in + (size_t)t0 * j->n, j->n, nt, j->bias, 0, 0);
}

static void score_frame(pk_cohere *c, const pk_co_align *a, const float *xt, uint32_t t, uint32_t Ah) {
    for (int o = 0; o < 2; o++) {
        float acc = 0;
        for (uint32_t k = 0; k < Ah; k++)
            acc = acc + a->out_w[(size_t)o * Ah + k] * xt[k];
        const float v = acc + a->out_b[o];
        /* log(sigmoid(v)) = min(v, 0) - log(1 + exp(-|v|)) */
        c->score[2 * (size_t)t + (size_t)o] = (double)((v < 0 ? v : 0) - pk_logf(1.0f + pk_expf(-fabsf(v))));
    }
}

static void frame_stats(const float *xt, uint32_t Ah, double *s1_out, double *s2_out) {
    double s1 = 0, s2 = 0;
    for (uint32_t k = 0; k < Ah; k++) {
        s1 += xt[k];
        s2 += (double)xt[k] * xt[k];
    }
    *s1_out = s1;
    *s2_out = s2;
}

typedef struct {
    int8_t *q;
    float *s;
} bh_qmat;

typedef struct {
    bh_qmat mel;
    bh_qmat *conv;
    bh_qmat *pw;
    uint32_t blocks;
    uint32_t qb;
} bh_q8_cache;

void co_align_free(void *p) {
    bh_q8_cache *q = p;
    if (!q)
        return;
    co_free(q->mel.q), co_free(q->mel.s);
    for (uint32_t b = 0; b < q->blocks; b++) {
        co_free(q->conv[b].q), co_free(q->conv[b].s);
        co_free(q->pw[b].q), co_free(q->pw[b].s);
    }
    free(q->conv), free(q->pw), free(q);
}

/* Pack a 16-row panel FP32 weight matrix [rows/16][cols][16] into PK_Q8
 * per-row int8 format [rows/16][cols/4][16][4] + per-row scales. */
static int bh_pack_q8(bh_qmat *dst, const float *wf, uint32_t rows, uint32_t cols) {
    int8_t *wq = co_alloc((size_t)rows * cols);
    float *ws = co_alloc((size_t)rows * sizeof(float));
    if (!wq || !ws) {
        co_free(wq), co_free(ws);
        return -1;
    }
    const uint32_t np = rows / PK_QR, ng = cols / PK_QG;
    for (uint32_t p = 0; p < np; p++) {
        const float *wp = wf + (size_t)p * cols * PK_QR;
        for (uint32_t i = 0; i < PK_QR; i++) {
            float amax = 0.0f;
            for (uint32_t k = 0; k < cols; k++) {
                const float v = fabsf(wp[(size_t)k * PK_QR + i]);
                if (v > amax)
                    amax = v;
            }
            const uint32_t r = p * PK_QR + i;
            if (!isfinite(amax) || amax < 0x1p-121f) {
                ws[r] = 0.0f;
                for (uint32_t g = 0; g < ng; g++)
                    for (uint32_t j = 0; j < PK_QG; j++)
                        wq[((size_t)p * ng + g) * (PK_QR * PK_QG) + i * PK_QG + j] = 0;
            } else {
                ws[r] = amax / 127.0f;
                const float id = 127.0f / amax;
                for (uint32_t g = 0; g < ng; g++)
                    for (uint32_t j = 0; j < PK_QG; j++) {
                        const float v = wp[(size_t)(g * PK_QG + j) * PK_QR + i] * id;
                        long qi = lrintf(v);
                        if (qi > 127) qi = 127;
                        if (qi < -127) qi = -127;
                        wq[((size_t)p * ng + g) * (PK_QR * PK_QG) + i * PK_QG + j] = (int8_t)qi;
                    }
            }
        }
    }
    dst->q = wq;
    dst->s = ws;
    return 0;
}

static const bh_q8_cache *bh_q8_ready(pk_cohere *c) {
    if (c->bh_q8)
        return c->bh_q8;
    const pk_co_align *a = &c->w->al;
    const uint32_t Ah = a->A, M = c->m->n_mels;
    if (Ah == 0 || Ah % 32 != 0 || M == 0 || M % 32 != 0 || (a->K * Ah) % 32 != 0)
        return NULL;
    bh_q8_cache *q = calloc(1, sizeof *q);
    if (!q)
        return NULL;
    q->blocks = a->blocks;
    q->qb = (Ah % 64 == 0 && M % 64 == 0) ? 64 : CO_QB;
    if (a->blocks) {
        q->conv = calloc(a->blocks, sizeof *q->conv);
        q->pw = calloc(a->blocks, sizeof *q->pw);
        if (!q->conv || !q->pw) {
            co_align_free(q);
            return NULL;
        }
    }
    if (bh_pack_q8(&q->mel, a->mel, Ah, 5 * M)) {
        co_align_free(q);
        return NULL;
    }
    for (uint32_t b = 0; b < a->blocks; b++) {
        if (bh_pack_q8(&q->conv[b], a->b[b].conv, Ah, a->K * Ah)
            || bh_pack_q8(&q->pw[b], a->b[b].pw, Ah, Ah)) {
            co_align_free(q);
            return NULL;
        }
    }
    c->bh_q8 = q;
    return q;
}

typedef struct {
    pk_cohere *c;
    const bh_q8_cache *bq;
    const float *fp, *e;
    const int8_t *fp_q;
    const float *fp_d;
    float *x;
    double *stats;
    uint32_t T, M, Ah, step;
    int do_score;
} mel_init_job;

/* One tile of mel conv + (enc + sub + mel) + first GroupNorm's per-frame sums */
static void mel_init_item(void *arg, int item, int th) {
    mel_init_job *j = arg;
    const pk_co_align *a = &j->c->w->al;
    const uint32_t step = j->step;
    const uint32_t t0 = (uint32_t)item * step, nt = j->T - t0 < step ? j->T - t0 : step;
    const uint32_t M = j->M, cols = 5 * M, Ah = j->Ah;
    if (j->bq) {
        const uint32_t qb = j->bq->qb, bm = M / qb;
        int8_t *gq = (int8_t *)j->c->tws[th].gather;
        float *gd = (float *)(void *)(gq + (((size_t)step * cols + 63) & ~(size_t)63));
        for (uint32_t t = 0; t < nt; t++) {
            memcpy(gq + (size_t)t * cols, j->fp_q + (size_t)(t0 + t) * M, cols);
            memcpy(gd + (size_t)t * 5 * bm, j->fp_d + (size_t)(t0 + t) * bm, 5 * bm * sizeof(float));
        }
        const pk_act ma = { gq, gd, cols, qb, nt };
        pk_k_gemm_q8(j->x + (size_t)t0 * Ah, Ah, j->bq->mel.q, j->bq->mel.s, a->mel_b, Ah, &ma, 0);
    } else {
        pk_k_gemm_f32(j->x + (size_t)t0 * Ah, Ah, a->mel, cols, Ah, cols,
                      j->fp + (size_t)t0 * M, M, nt, a->mel_b, 0, 0);
    }
    for (uint32_t t = t0; t < t0 + nt; t++) {
        const float *et = j->e + (size_t)(t / 8) * Ah, *st = a->sub + (size_t)(t % 8) * Ah;
        float *xt = j->x + (size_t)t * Ah;
        for (uint32_t k = 0; k < Ah; k++)
            xt[k] = (et[k] + st[k]) + xt[k];
        if (j->do_score)
            score_frame(j->c, a, xt, t, Ah);
        else
            frame_stats(xt, Ah, &j->stats[2 * (size_t)t], &j->stats[2 * (size_t)t + 1]);
    }
}

typedef struct {
    const float *x, *nw, *nb;
    float *nrm;
    int8_t *nrm_q;
    float *nrm_d;
    uint32_t T, Ah, qb;
    float mf, r;
} gn_apply_job;

static void gn_apply_item(void *arg, int item, int th) {
    (void)th;
    gn_apply_job *j = arg;
    const uint32_t t0 = (uint32_t)item * 32, nt = j->T - t0 < 32 ? j->T - t0 : 32;
    const uint32_t Ah = j->Ah;
    const float mf = j->mf, r = j->r;
    const float *nw = j->nw, *nb = j->nb;
    for (uint32_t t = t0; t < t0 + nt; t++) {
        const float *xt = j->x + (size_t)t * Ah;
        float *nt_p = j->nrm + (size_t)t * Ah;
        for (uint32_t k = 0; k < Ah; k++)
            nt_p[k] = (xt[k] - mf) * r * nw[k] + nb[k];
    }
    if (j->nrm_q) {
        const uint32_t qb = j->qb;
        pk_act qa = { j->nrm_q + (size_t)t0 * Ah, j->nrm_d + (size_t)t0 * (Ah / qb), Ah, qb, nt };
        pk_k_quantize(&qa, j->nrm + (size_t)t0 * Ah, Ah);
    }
}

typedef struct {
    pk_cohere *c;
    const bh_q8_cache *bq;
    const float *nrm;
    const int8_t *nrm_q;
    const float *nrm_d;
    float *x;
    float *tile;               /* per-thread [step * Ah] (q8) or [2 * step * Ah] (f32) scratch */
    double *stats;
    uint32_t T, Ah, b, step;
    int last;
} bblock_job;

/* One tile of a boundary block in cache: gather + dilated conv -> GELU
 * -> pointwise conv -> residual add -> next block's per-frame GroupNorm sums
 * (or final log-sigmoid output scores on the last block). */
static void bblock_item(void *arg, int item, int th) {
    bblock_job *j = arg;
    const pk_co_align *a = &j->c->w->al;
    const uint32_t step = j->step;
    const uint32_t t0 = (uint32_t)item * step, nt = j->T - t0 < step ? j->T - t0 : step;
    const uint32_t Ah = j->Ah, K = a->K, dil = a->b[j->b].dil, cols = K * Ah;
    if (j->bq) {
        const uint32_t qb = j->bq->qb, ba = Ah / qb;
        float *yt = j->tile + (size_t)th * step * Ah;
        int8_t *gq = (int8_t *)j->c->tws[th].gather;
        float *gd = (float *)(void *)(gq + (((size_t)step * cols + 63) & ~(size_t)63));
        for (uint32_t t = 0; t < nt; t++)
            for (uint32_t k = 0; k < K; k++) {
                const long at = (long)(t0 + t) + ((long)k - (long)(K / 2)) * (long)dil;
                int8_t *dq = gq + (size_t)t * cols + (size_t)k * Ah;
                float *dd = gd + ((size_t)t * K + k) * ba;
                if (at < 0 || at >= (long)j->T) {
                    memset(dq, 0, Ah);
                    memset(dd, 0, ba * sizeof(float));
                } else {
                    memcpy(dq, j->nrm_q + (size_t)at * Ah, Ah);
                    memcpy(dd, j->nrm_d + (size_t)at * ba, ba * sizeof(float));
                }
            }
        const pk_act ga = { gq, gd, cols, qb, nt };
        pk_k_gemm_q8(yt, Ah, j->bq->conv[j->b].q, j->bq->conv[j->b].s, a->b[j->b].conv_b, Ah, &ga, 0);
        pk_k_gelu(yt, (size_t)nt * Ah);
        int8_t *yq = gq;
        float *yd = (float *)(void *)(yq + (((size_t)step * Ah + 63) & ~(size_t)63));
        pk_act ya = { yq, yd, Ah, qb, nt };
        pk_k_quantize(&ya, yt, Ah);
        pk_k_gemm_q8(j->x + (size_t)t0 * Ah, Ah, j->bq->pw[j->b].q, j->bq->pw[j->b].s, a->b[j->b].pw_b, Ah, &ya, 1);
    } else {
        float *yt = j->tile + (size_t)th * 2 * step * Ah;
        float *g = j->c->tws[th].gather;
        for (uint32_t t = 0; t < nt; t++)
            for (uint32_t k = 0; k < K; k++) {
                const long at = (long)(t0 + t) + ((long)k - (long)(K / 2)) * (long)dil;
                float *dst = g + (size_t)t * cols + (size_t)k * Ah;
                if (at < 0 || at >= (long)j->T)
                    memset(dst, 0, Ah * sizeof *dst);
                else
                    memcpy(dst, j->nrm + (size_t)at * Ah, Ah * sizeof *dst);
            }
        float *pt = yt + (size_t)step * Ah;
        pk_k_gemm_f32(yt, Ah, a->b[j->b].conv, cols, Ah, cols, g, cols, nt, a->b[j->b].conv_b, 0, 0);
        pk_k_gelu(yt, (size_t)nt * Ah);
        pk_k_gemm_f32(pt, Ah, a->b[j->b].pw, Ah, Ah, Ah, yt, Ah, nt, a->b[j->b].pw_b, 0, 0);
        co_add(j->x + (size_t)t0 * Ah, pt, (size_t)nt * Ah);
    }
    for (uint32_t t = t0; t < t0 + nt; t++) {
        const float *xt = j->x + (size_t)t * Ah;
        if (j->last)
            score_frame(j->c, a, xt, t, Ah);
        else
            frame_stats(xt, Ah, &j->stats[2 * (size_t)t], &j->stats[2 * (size_t)t + 1]);
    }
}

/* The word boundary head (transformers' CohereAsrV2AlignmentHeadProjector
 * and CohereAsrV2WordBoundaryHead) over the chunk's T feature frames:
 * c->score[t] = the log of the sigmoid of its two logits, a word's start
 * and a word's end at frame t. hb is the encoder block's output, [A][D].
 *
 *   x(t) = Enc hb(t / 8) + sub(t % 8) + Mel features(t - 2 .. t + 2)
 *   four times:  x += Pw gelu(Conv_dilated(groupnorm(x)))
 *   logits(t) = Out x(t)
 *
 * transformers runs a batch padded to its longest member, and one frame
 * more than the features have, masked: here the features past the chunk's
 * end are the zeros that frame holds, and a convolution's input past the
 * ends is zeros, as its group norm's masked output is there. */
static int boundary_head(pk_cohere *c, const float *hb, uint32_t T) {
    const pk_model *m = c->m;
    const pk_co_align *a = &c->w->al;
    const uint32_t Ah = a->A, M = m->n_mels, D = m->d_model, A = c->A;
    const bh_q8_cache *bq = bh_q8_ready(c);
    const uint32_t step = bq ? (T >= 1024 ? 64 : (T >= 384 ? 32 : 16)) : 16;
    const uint32_t qb = bq ? bq->qb : CO_QB;
    const size_t tile_per = (size_t)(bq ? step : 2 * step) * Ah;
    const size_t ffloats = (size_t)T * Ah * 2 + (size_t)(T + 4) * M + (size_t)A * Ah + (size_t)c->nth * tile_per;
    const size_t fbytes = ((ffloats * sizeof(float)) + 63) & ~(size_t)63;
    const size_t sbytes = ((2 * (size_t)T * sizeof(double)) + 63) & ~(size_t)63;
    const size_t qn_bytes = bq ? ((((size_t)T * Ah) + 63) & ~(size_t)63)
                               + (((size_t)T * (Ah / qb) * sizeof(float) + 63) & ~(size_t)63)
                               + ((((size_t)(T + 4) * M) + 63) & ~(size_t)63)
                               + (((size_t)(T + 4) * (M / qb) * sizeof(float) + 63) & ~(size_t)63) : 0;
    const size_t need = fbytes + sbytes + qn_bytes;
    if (co_grow((void **)&c->bbuf, &c->bbuf_cap, need)
        || co_grow((void **)&c->score, &c->score_cap, 2 * ((size_t)T + 1) * sizeof(double)))
        return -1;
    const size_t g_f32 = (size_t)16 * a->K * Ah * sizeof(float);
    const size_t g_conv = (((size_t)step * a->K * Ah + 63) & ~(size_t)63)
                        + (size_t)step * (a->K * Ah / qb + 1) * sizeof(float);
    const size_t g_mel = (((size_t)step * 5 * M + 63) & ~(size_t)63)
                       + (size_t)step * (5 * M / qb + 1) * sizeof(float);
    size_t g_need = bq ? (g_conv > g_mel ? g_conv : g_mel) : g_f32;
    for (int i = 0; i < c->nth; i++)
        if (co_grow((void **)&c->tws[i].gather, &c->tws[i].gather_cap, g_need))
            return -1;
    float *x = c->bbuf, *nrm = x + (size_t)T * Ah;
    float *fp = nrm + (size_t)T * Ah, *e = fp + (size_t)(T + 4) * M;
    float *tile = e + (size_t)A * Ah;
    double *stats = (double *)(void *)((char *)c->bbuf + fbytes);
    int8_t *nrm_q = NULL, *fp_q = NULL;
    float *nrm_d = NULL, *fp_d = NULL;
    if (bq) {
        char *qp = (char *)c->bbuf + fbytes + sbytes;
        nrm_q = (int8_t *)qp;
        qp += (((size_t)T * Ah) + 63) & ~(size_t)63;
        nrm_d = (float *)(void *)qp;
        qp += (((size_t)T * (Ah / qb) * sizeof(float) + 63) & ~(size_t)63);
        fp_q = (int8_t *)qp;
        qp += (((size_t)(T + 4) * M) + 63) & ~(size_t)63;
        fp_d = (float *)(void *)qp;
    }

    memset(fp, 0, 2 * (size_t)M * sizeof *fp);
    memcpy(fp + 2 * (size_t)M, c->feat, (size_t)T * M * sizeof *fp);
    memset(fp + (size_t)(T + 2) * M, 0, 2 * (size_t)M * sizeof *fp);
    if (bq) {
        pk_act fpa = { fp_q, fp_d, M, qb, T + 4 };
        pk_quantize_on(c->pool, &fpa, fp, M, T + 4, M, qb);
    }
    conv1_job ej = { c, hb, e, a->enc, a->enc_b, A, D, 1, 1, Ah };
    pk_pool_run(c->pool, conv1_item, &ej, (int)((A + 15) / 16));
    mel_init_job mj = { c, bq, fp, e, fp_q, fp_d, x, stats, T, M, Ah, step, a->blocks == 0 };
    pk_pool_run(c->pool, mel_init_item, &mj, (int)((T + step - 1) / step));
    for (uint32_t b = 0; b < a->blocks; b++) {
        /* a group norm of one group: the mean and variance of every channel
         * of every frame, summed in exact frame order in float64 */
        double sum = 0, sq = 0;
        for (uint32_t t = 0; t < T; t++) {
            sum += stats[2 * (size_t)t];
            sq += stats[2 * (size_t)t + 1];
        }
        const double count = (double)T * Ah, mean = sum / count;
        const double var = sq / count - mean * mean;
        const float mf = (float)mean, r = (float)(1.0 / sqrt((var > 0 ? var : 0) + (double)a->gn_eps));
        gn_apply_job gj = { x, a->b[b].nw, a->b[b].nb, nrm, nrm_q, nrm_d, T, Ah, qb, mf, r };
        pk_pool_run(c->pool, gn_apply_item, &gj, (int)((T + 31) / 32));
        bblock_job bj = { c, bq, nrm, nrm_q, nrm_d, x, tile, stats, T, Ah, b, step, b + 1 == a->blocks };
        pk_pool_run(c->pool, bblock_item, &bj, (int)((T + step - 1) / step));
    }
    /* one position more, where the last word may end: the last frame's again */
    c->score[2 * (size_t)T] = c->score[2 * (size_t)T - 2];
    c->score[2 * (size_t)T + 1] = c->score[2 * (size_t)T - 1];
    return 0;
}

/* ------------------------------------------------------------ placement --- */

/* transformers' _place_word_boundaries: each timed word's start and end,
 * start_1 < end_1 <= start_2 < end_2 ..., each word min_frames at least,
 * each boundary within `window` of where the alignment put it, the sum of
 * the boundaries' scores less `penalty` a frame moved the most there can
 * be. In place over the words' start and end; 0, 1 if no placement keeps
 * the rules (the words keep the alignment's), -1 out of memory. */
static int place(pk_cohere *c, size_t npos) {
    const pk_co_align *a = &c->w->al;
    size_t nt = 0;
    for (size_t i = 0; i < c->n_words; i++)
        nt += c->words[i].nlab != 0;
    if (!nt)
        return 0;
    const long win = (long)a->window, gapmin = (long)a->min_frames;
    const size_t width = 2 * (size_t)win + 2, nb = 2 * nt;
    if (co_grow((void **)&c->dp, &c->dp_cap, (3 * width * sizeof(double) + nb * width * sizeof(int32_t) + nb * sizeof(long)))
        )
        return -1;
    double *val = (double *)c->dp, *best = val + width, *pval = best + width;
    long *lows = (long *)(pval + width);
    int32_t *back = (int32_t *)(lows + nb);
    int32_t pidx[2 * 1024 + 2];                /* the latest position of the running best */
    const double UNREACH = -1e18;
    long plow = 0;
    size_t plen = 0, b = 0;
    for (size_t i = 0; i < c->n_words; i++) {
        if (!c->words[i].nlab)
            continue;
        for (int end = 0; end < 2; end++, b++) {
            const long anchor = end ? c->words[i].end : c->words[i].start;
            const long low = anchor - win > 0 ? anchor - win : 0;
            const long high = anchor + win < (long)npos - 1 ? anchor + win : (long)npos - 1;
            if (low > high)
                return 1;
            const size_t len = (size_t)(high - low + 1);
            lows[b] = low;
            int any = 0;
            for (size_t k = 0; k < len; k++) {
                const long pos = low + (long)k;
                const double sc = c->score[2 * (size_t)pos + (size_t)end] - (double)a->penalty * fabs((double)(pos - anchor));
                if (!b) {
                    val[k] = sc;
                    back[b * width + k] = 0;
                } else {
                    /* an end comes min_frames after its start at least; a
                     * start no earlier than the end before it */
                    long latest = pos - (end ? gapmin : 0);
                    if (latest > plow + (long)plen - 1)
                        latest = plow + (long)plen - 1;
                    latest -= plow;
                    const double pb = latest >= 0 ? best[latest] : UNREACH;
                    val[k] = pb > UNREACH / 2 ? sc + pb : UNREACH;
                    back[b * width + k] = latest >= 0 ? pidx[latest] : 0;
                }
                any = any || val[k] > UNREACH / 2;
            }
            if (!any)
                return 1;
            /* the running best, and among equals the latest position */
            double run = val[0];
            int32_t at = 0;
            for (size_t k = 0; k < len; k++) {
                if (val[k] >= run) {
                    run = val[k];
                    at = (int32_t)k;
                }
                pval[k] = run;
                pidx[k] = at;
            }
            double *sw = best;
            best = pval;
            pval = sw;
            plow = low;
            plen = len;
            if (b + 1 == nb) {
                /* the best last end, the first of equals; then back along the pointers */
                size_t arg = 0;
                for (size_t k = 1; k < len; k++)
                    if (val[k] > val[arg])
                        arg = k;
                long idx = (long)arg;
                size_t wi = c->n_words;
                for (size_t bb = nb; bb-- > 0;) {
                    if (bb & 1) {
                        do
                            wi--;
                        while (!c->words[wi].nlab);
                        c->words[wi].end = (int32_t)(lows[bb] + idx);
                    } else
                        c->words[wi].start = (int32_t)(lows[bb] + idx);
                    idx = back[bb * width + (size_t)idx];
                }
            }
        }
    }
    return 0;
}

/* ----------------------------------------------------------------- times --- */

/* Every token a frame of 10 ms and a length: a word's tokens share its
 * span evenly, and a word with no labels (punctuation alone) stands at
 * the end of the word before it. With no word timed the tokens are spread
 * over the chunk. */
/* Whether a piece has a letter or a digit in it: something said */
static int spoken(const pk_model *m, uint32_t id) {
    const unsigned char *s;
    int byte, mark;
    const size_t len = piece_bytes(m, id, &s, &byte, &mark);
    if (byte)
        return 1;                           /* a part of a character the vocabulary lacks */
    for (size_t j = 0; j < len;) {
        int bad;
        const int32_t cp = utf8_next(s, len, &j, &bad);
        const int cl = bad ? 0 : class_of(&m->co->al, cp);
        if (cl & CLASS_LETTER || (cl & 7) == CLASS_DIGIT)
            return 1;
    }
    return 0;
}

static void token_times(pk_cohere *c, const uint32_t *ids, size_t n, uint32_t T) {
    size_t timed = 0;
    for (size_t i = 0; i < c->n_words; i++)
        timed += c->words[i].start >= 0;
    long at = 0;
    for (size_t i = 0; i < n; i++)
        c->toks[i] = (pk_ftok){ (int32_t)ids[i], 0, 0 };
    if (!timed) {
        for (size_t i = 0; i < n; i++) {
            c->toks[i].frame = (int32_t)(i * T / (n ? n : 1));
            c->toks[i].dur = (int32_t)((i + 1) * T / n - i * T / n);
        }
        return;
    }
    size_t first = c->n_words ? c->words[0].first : n;
    for (size_t i = 0; i < c->n_words; i++) {
        const co_word *w = &c->words[i];
        if (w->start < 0) {
            for (uint32_t k = 0; k < w->count; k++)
                c->toks[w->first + k].frame = (int32_t)at;
            continue;
        }
        /* the word's span to its tokens that have a letter or a digit,
         * each a share; its punctuation at the end of what it follows,
         * with no time of its own */
        const long span = w->end - w->start;
        long said = 0, done = 0;
        for (uint32_t k = 0; k < w->count; k++)
            said += spoken(c->m, ids[w->first + k]);
        for (uint32_t k = 0; k < w->count; k++) {
            const int sp = said ? spoken(c->m, ids[w->first + k]) : 1;
            const long of = said ? said : (long)w->count;
            const long f0 = w->start + span * done / of;
            done += sp;
            const long f1 = w->start + span * done / of;
            c->toks[w->first + k].frame = (int32_t)f0;
            c->toks[w->first + k].dur = (int32_t)(f1 - f0);
        }
        at = w->end;
    }
    /* tokens before the first word, which write nothing, and words with
     * no time before the first timed one: at that one's start */
    long start0 = 0;
    for (size_t i = 0; i < c->n_words; i++)
        if (c->words[i].start >= 0) {
            start0 = c->words[i].start;
            for (size_t k = 0; k < i; k++)
                for (uint32_t q = 0; q < c->words[k].count; q++)
                    c->toks[c->words[k].first + q].frame = (int32_t)start0;
            break;
        }
    for (size_t i = 0; i < first; i++)
        c->toks[i].frame = (int32_t)start0;
}

int co_align(pk_cohere *c, const char *language, const uint32_t *ids, size_t n, uint32_t T) {
    const pk_co_align *a = &c->w->al;
    const uint32_t A = c->A;
    c->n_words = 0;
    c->timed = 0;
    if (co_grow((void **)&c->toks, &c->toks_cap, (n + 1) * sizeof *c->toks))
        return -1;
    if (!c->w->has_align || !n || !A) {
        c->n_words = 0;
        token_times(c, ids, n, T);
        return 0;
    }
    if (co_words(c, language, ids, n))
        return -1;
    const size_t L = c->n_labels;
    size_t repeats = 0;
    for (size_t i = 1; i < L; i++)
        repeats += c->labels[i] == c->labels[i - 1];
    /* a frame a label, and one between two the same; where speech is
     * faster than that, each frame is taken twice */
    const uint32_t split = A >= L + repeats ? 1 : 2 * (size_t)A >= L + repeats ? 2 : 0;
    if (!L || !split) {
        token_times(c, ids, n, T);
        return 0;
    }
    /* the CTC head over the block's output, in the panels that hold the
     * transcript's labels and the blank: c->panel their numbers in order,
     * and for each of the head's panels its place among them, or none */
    pk_act act;
    const size_t Tf = (size_t)A * split, npanels = a->rows / 16;
    const uint32_t blank = a->labels - 1, NOT = UINT32_MAX;
    if (co_grow((void **)&c->panel, &c->panel_cap, 2 * npanels * sizeof(uint32_t)))
        return -1;
    uint32_t *place_of = c->panel + npanels, np = 0;
    for (size_t p = 0; p < npanels; p++)
        place_of[p] = NOT;
    for (size_t j = 0; j <= L; j++) {
        const uint32_t p = (j < L ? (uint32_t)c->labels[j] : blank) / 16;
        if (place_of[p] == NOT) {
            place_of[p] = 0;
            np++;
        }
    }
    np = 0;
    for (size_t p = 0; p < npanels; p++)
        if (place_of[p] != NOT) {
            c->panel[np] = (uint32_t)p;
            place_of[p] = np++;
        }
    if (co_grow((void **)&c->ctc, &c->ctc_cap, (size_t)A * np * 16 * sizeof(float))
        || co_grow((void **)&c->em, &c->em_cap, Tf * (L + 1) * sizeof(float))
        || co_grow((void **)&c->span, &c->span_cap, 2 * L * sizeof(uint32_t))
        || (a->ctc.h
            && co_grow((void **)&c->ctcw, &c->ctcw_cap,
                       (size_t)pk_pool_threads(c->pool) * c->m->d_model * 16 * sizeof(float)))
        || (!a->ctc.f && !a->ctc.h && co_quantize(c, &act, c->hc, c->m->d_model, A, c->m->d_model)))
        return -1;
    ctc_job cj = { c, &act, c->panel, np, c->ctc };
    pk_pool_run(c->pool, ctc_item, &cj, (int)np);
    for (size_t t = 0; t < Tf; t++) {
        const float *row = c->ctc + (t / split) * np * 16;
        float *e = c->em + t * (L + 1);
        for (size_t j = 0; j <= L; j++) {
            const uint32_t l = j < L ? (uint32_t)c->labels[j] : blank;
            e[j] = row[(size_t)place_of[l / 16] * 16 + l % 16];
        }
    }
    if (forced_align(c, c->em, Tf, c->labels, L, c->span))
        return -1;
    /* each word from its first label's first frame to its last's end, in
     * 10 ms frames; the head's last frame can pass the chunk's end */
    const uint32_t step = 8 / split;
    for (size_t i = 0; i < c->n_words; i++) {
        co_word *w = &c->words[i];
        if (!w->nlab)
            continue;
        w->start = (int32_t)(c->span[2 * (size_t)w->lab0] * step);
        w->end = (int32_t)(c->span[2 * ((size_t)w->lab0 + w->nlab - 1) + 1] * step);
    }
    const int rc = boundary_head(c, c->hb, T) ? -1 : place(c, (size_t)T + 1);
    if (rc < 0)
        return -1;
    c->timed = rc ? 1 : 2;
    for (size_t i = 0; i < c->n_words; i++)
        if (c->words[i].nlab && c->words[i].end > (int32_t)T)
            c->words[i].end = (int32_t)T;
    token_times(c, ids, n, T);
    return 0;
}
