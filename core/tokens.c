/* Tokens to text, as NeMo writes a transcript.
 *
 * NeMo's text is SentencePiece's decoding of the token ids
 * (decode_tokens_to_str: sp.decode_pieces) with one change made after it
 * (decode_tokens_to_str_with_strip_punctuation): a whitespace character
 * just before a punctuation mark is taken away, the marks being every
 * punctuation character in the vocabulary's ordinary pieces (the converter
 * collects them as NeMo does and the file carries them). For Parakeet
 * that is ! % ' , - . / : ? and the Spanish openers ¡ ¿.
 *
 * The decoding is sentencepiece's Decode for the models Parakeet ships
 * (add_dummy_prefix, no extra-whitespace removal, no byte pieces, which the
 * converter checks): a control piece writes nothing; the unknown piece
 * writes SentencePiece's default surface, " ⁇ "; any other piece writes
 * its text with U+2581 made a space, except that the first piece to start
 * with U+2581 while nothing has been written has that one consumed.
 * tools/piquito_tools/spm.py has the same in Python, and tests/tokcheck.py
 * holds the two to each other and to sentencepiece itself.
 */
#include "asr.h"
#include "cohere.h"
#include "qwen.h"
#include "model.h"
#include "pkf.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static const char SPACE[3] = { (char)0xE2, (char)0x96, (char)0x81 };   /* U+2581 */
static const char BAD[3] = { (char)0xEF, (char)0xBF, (char)0xBD };     /* U+FFFD */
static const char UNK[] = " \xE2\x81\x87 ";                         /* " ⁇ " */

typedef struct {
    char  *out;
    size_t cap, len;
    int    last_ws;          /* byte length (1..3) of the last whitespace char written, or 0 */
    int    joined;           /* Haas's text of several stretches: a space between two characters */
    int    gap, cjk;         /*   written without one is not wanted: one waits, and the last was such */
    const pk_model *m;
} writer;

static size_t utf8_len(unsigned char c) {
    return c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
}

static size_t utf8_want(unsigned char c) {
    return c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
}

/* Byte length of s[0..n) if it is Unicode whitespace (Python's \s, which
 * NeMo strips before punctuation), else 0 */
static int ws_bytes(const char *s, size_t n) {
    const unsigned char c0 = (unsigned char)s[0];
    if (n == 1)
        return (c0 == ' ' || (c0 >= '\t' && c0 <= '\r') || (c0 >= 0x1C && c0 <= 0x1F)) ? 1 : 0;
    if (n == 2) {
        const unsigned char c1 = (unsigned char)s[1];
        return (c0 == 0xC2 && (c1 == 0x85 || c1 == 0xA0)) ? 2 : 0;
    }
    if (n == 3) {
        const unsigned char c1 = (unsigned char)s[1], c2 = (unsigned char)s[2];
        if (c0 == 0xE1 && c1 == 0x9A && c2 == 0x80)
            return 3;                                           /* U+1680 */
        if (c0 == 0xE2 && c1 == 0x80 && ((c2 >= 0x80 && c2 <= 0x8A) || c2 == 0xA8 || c2 == 0xA9 || c2 == 0xAF))
            return 3;                                           /* U+2000..200A, 2028, 2029, 202F */
        if (c0 == 0xE2 && c1 == 0x81 && c2 == 0x9F)
            return 3;                                           /* U+205F */
        if (c0 == 0xE3 && c1 == 0x80 && c2 == 0x80)
            return 3;                                           /* U+3000 */
    }
    return 0;
}

/* the character at s (n bytes long) is one NeMo strips the space before */
static int is_punct(const pk_model *m, const char *s, size_t n) {
    for (uint32_t i = 0; i < m->punct_len; i += (uint32_t)utf8_len((unsigned char)m->punct[i]))
        if (utf8_len((unsigned char)m->punct[i]) == n && !memcmp(m->punct + i, s, n))
            return 1;
    return 0;
}

/* a character of a script written without spaces, or one of its marks */
static int wide(const char *s, size_t n) {
    size_t i = 0;
    int bad;
    const int32_t c = pk_utf8_next((const unsigned char *)s, n, &i, &bad);
    return !bad && (pk_is_cjk(c) || (c >= 0x3001 && c <= 0x303F) || (c >= 0xFF01 && c <= 0xFFEF));
}

static void put_char(writer *w, const char *s, size_t n) {
    if (w->joined) {
        /* a stretch heard on its own opens with a word mark, which is no
         * space where Japanese goes on: "です。 次の" */
        if (n == 1 && s[0] == ' ' && w->cjk) {
            w->gap = 1;
            return;
        }
        const int cjk = wide(s, n), gap = w->gap && !cjk;
        w->gap = w->cjk = 0;
        if (gap)
            put_char(w, " ", 1);
        w->cjk = cjk;
    }
    if (w->last_ws && is_punct(w->m, s, n))
        w->len -= (size_t)w->last_ws;               /* (\s)(punct) -> punct */
    for (size_t i = 0; i < n; i++, w->len++)
        if (w->len < w->cap)
            w->out[w->len] = s[i];
    w->last_ws = ws_bytes(s, n);
}

/* SentencePiece's string_util::DecodeUTF8 over a run of PK_PIECE_BYTE tokens:
 * each well-formed codepoint advances 1..4 bytes (NUL writes nothing so C
 * callers see a full string); each ill-formed byte advances 1 byte and
 * writes U+FFFD. */
static void flush_bytes(writer *w, const unsigned char *b, size_t n) {
    for (size_t i = 0; i < n;) {
        const unsigned char b0 = b[i];
        if (b0 < 0x80) {
            if (b0)
                put_char(w, (const char *)(b + i), 1);
            else
                w->last_ws = 0;
            i++;
            continue;
        }
        size_t k = 0;
        uint32_t cp = 0, lo = 0;
        if (b0 >= 0xC2 && b0 <= 0xDF) {
            k = 2, cp = b0 & 0x1Fu, lo = 0x80u;
        } else if (b0 >= 0xE0 && b0 <= 0xEF) {
            k = 3, cp = b0 & 0x0Fu, lo = 0x800u;
        } else if (b0 >= 0xF0 && b0 <= 0xF4) {
            k = 4, cp = b0 & 0x07u, lo = 0x10000u;
        }
        if (k && i + k <= n) {
            int ok = 1;
            for (size_t j = 1; j < k; j++) {
                if ((b[i + j] & 0xC0) != 0x80) {
                    ok = 0;
                    break;
                }
                cp = (cp << 6) | (b[i + j] & 0x3Fu);
            }
            if (ok && cp >= lo && cp <= 0x10FFFFu && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
                put_char(w, (const char *)(b + i), k);
                i += k;
                continue;
            }
        }
        put_char(w, BAD, 3);
        i++;
    }
}

/* text of n bytes, U+2581 written as a space */
static void put_text(writer *w, const char *s, size_t n) {
    for (size_t i = 0; i < n;) {
        size_t k = utf8_len((unsigned char)s[i]);
        if (k == 3 && !memcmp(s + i, SPACE, 3))
            put_char(w, " ", 1);
        else
            put_char(w, s + i, k);
        i += k;
    }
}

/* Whether starts says a word starts at token i though its piece starts
 * none: the first token of a stretch heard on its own and spliced into
 * another's (pk_heard_of), unless it is a mark that closes what comes before
 * it. GigaAM writes its space as a piece of its own between words and none
 * before a stretch's first, so a stretch heard again by the retry ran into
 * the word before it ("Gracias,Pues", "ойлайды.Бұған"); Parakeet's first
 * piece carries its space. */
static int spliced(const pk_model *m, const pk_ftok *t, const unsigned char *starts, size_t i) {
    size_t len;
    const char *s = pk_piece(m, t[i].id, &len);
    return starts && starts[i] && !(len >= 3 && !memcmp(s, SPACE, 3)) && pk_punct_piece(s, len) != 1;
}

/* pk_ftext, with a space before each token starts has a word start at */
static size_t ftext(const pk_model *m, const pk_ftok *t, size_t n, const unsigned char *starts, char *out,
                    size_t cap) {
    if (m->co)                              /* byte pieces, and no NeMo in it */
        return co_text(m, t, sizeof *t, n, out, cap);
    if (m->qwen)                            /* raw bytes, a character across pieces */
        return qw_tok_text(m, t, n, out, cap);
    writer w = { .out = out, .cap = cap, .m = m, .joined = m->kda && starts };
    unsigned char run[256];
    size_t nrun = 0;
    int consumed = 0, has_out = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t id = (uint32_t)t[i].id;
        if (id >= m->n_pieces)
            continue;                               /* the blank, never emitted */
        uint8_t type = m->piece_type[id];
        const char *s = m->piece_text + m->piece_off[id];
        size_t len = m->piece_off[id + 1] - m->piece_off[id];
        if (type == PK_PIECE_BYTE) {
            if (nrun == sizeof run) {
                size_t j = nrun - 1;
                while (j && (run[j] & 0xC0) == 0x80 && nrun - j < 4)
                    j--;
                if (!j || j + utf8_want(run[j]) <= nrun)
                    j = nrun;
                flush_bytes(&w, run, j);
                memmove(run, run + j, nrun - j);
                nrun -= j;
            }
            run[nrun++] = (unsigned char)s[0];
            consumed = 0;
            has_out = 1;
            continue;
        }
        if (nrun) {
            flush_bytes(&w, run, nrun);
            nrun = 0;
        }
        int bos = !consumed && !has_out && w.len == 0;
        consumed = 0;
        if (type == PK_PIECE_CONTROL)
            continue;
        if (type == PK_PIECE_UNKNOWN) {
            put_text(&w, UNK, sizeof UNK - 1);
            has_out = 1;
            continue;
        }
        if (w.len && !m->kda && spliced(m, t, starts, i))
            put_char(&w, " ", 1);
        if (bos && len >= 3 && !memcmp(s, SPACE, 3)) {
            s += 3;
            len -= 3;
            consumed = 1;
        }
        if (len) {
            put_text(&w, s, len);
            has_out = 1;
        }
    }
    if (nrun)
        flush_bytes(&w, run, nrun);
    if (w.gap)
        w.gap = w.cjk = 0, put_char(&w, " ", 1);
    if (cap) {
        size_t end = w.len < cap ? w.len : cap - 1;
        if (end < w.len) {
            /* cut at a character's start: back to the lead byte before the
             * cut, and before it too if its character does not fit */
            size_t s = end;
            while (s > 0 && ((unsigned char)out[s - 1] & 0xC0) == 0x80) s--;
            if (s > 0 && s - 1 + utf8_len((unsigned char)out[s - 1]) > end)
                end = s - 1;
        }
        out[end] = 0;
    }
    return w.len;
}

size_t pk_ftext(const pk_model *m, const pk_ftok *t, size_t n, char *out, size_t cap) {
    return ftext(m, t, n, NULL, out, cap);
}

const char *pk_piece(const pk_model *m, int32_t id, size_t *len) {
    if (id < 0 || (uint32_t)id >= m->n_pieces) {
        *len = 0;
        return "";
    }
    *len = m->piece_off[id + 1] - m->piece_off[id];
    return m->piece_text + m->piece_off[id];
}

/* ------------------------------------------------- words without spaces --- */

/* The code point at s[*i], and *i past it; a byte that starts no character
 * is itself, with *bad set */
int32_t pk_utf8_next(const unsigned char *s, size_t n, size_t *i, int *bad) {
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

/* transformers' _is_chinese_or_japanese_char: a Chinese character or kana */
int pk_is_cjk(int32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x20000 && c <= 0x2A6DF)
        || (c >= 0x2A700 && c <= 0x2B73F) || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF)
        || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F) || (c >= 0x3040 && c <= 0x30FF)
        || (c >= 0x31F0 && c <= 0x31FF) || (c >= 0xFF66 && c <= 0xFF9F);
}

/* A piece's bytes as the transcript writes them, without its word mark:
 * how many, at *out; *mark whether it had the mark, *byte whether it is a
 * byte piece's one, a part of a character. 0 for a piece that writes
 * nothing. */
size_t pk_piece_bytes(const pk_model *m, uint32_t id, const unsigned char **out, int *byte, int *mark) {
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
    if (type == PK_PIECE_UNKNOWN && m->kda) {
        *out = (const unsigned char *)UNK + 1;
        return sizeof UNK - 3;              /* the mark alone, no space around it */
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

/* The words of n tokens that carry their times: a word's first token starts
 * it and its last ends it. each: the text is written without spaces.
 * starts: NULL, or for each token 1 where a word starts whatever its piece
 * (pk_heard_of).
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
size_t pk_token_words(const pk_model *m, const pk_ftok *t, size_t n, const unsigned char *starts, int each,
                      pk_fword *out) {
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
        const size_t pn = pk_piece_bytes(m, (uint32_t)t[i].id, &s, &is_byte, &mark);
        const int punct = pn && !is_byte ? pk_punct_piece((const char *)s, pn) : 0;
        int cur_cjk = 0;
        if (pn && !is_byte) {
            size_t pos = 0;
            int bad = 0;
            const int32_t cp = pk_utf8_next(s, pn, &pos, &bad);
            cur_cjk = !bad && pk_is_cjk(cp);
        } else if (pn && is_byte) {
            cur_cjk = s[0] >= 0xE3 && s[0] <= 0xE9;
        }
#define ALNUM(c) (((c) >= '0' && (c) <= '9') || (((c) | 32) >= 'a' && ((c) | 32) <= 'z'))
        const int first = mark || (pn && starts && starts[i]);
        const int joins = pn && !first
            && (opens || (is_byte ? (s[0] & 0xC0) == 0x80
                                  : punct == 1 || ((ALNUM(last) || inner) && ALNUM(s[0]))));
        /* a word with nothing written yet, a mark alone or tokens that
         * write nothing, takes what follows it; in mixed CJK/Latin chunks
         * (e.g. after a language-switch retry), CJK tokens keep word breaks
         * even when Latin letters outnumber CJK across the chunk */
        const int cjk_break = cur_cjk || last_cjk;
        if (k == 0 || (text && (first || ((each || cjk_break) && pn && !joins)))) {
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

/* pk_fwords, with a word started at each token starts has one at */
static size_t fwords(const pk_model *m, const pk_ftok *t, size_t n, const unsigned char *starts, pk_fword *out) {
    if (m->co)
        return co_tok_words(m, t, n, out);
    if (m->qwen)
        return qw_tok_words(m, t, n, out);
    if (m->kda)
        return pk_token_words(m, t, n, starts, 1, out);
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
        size_t len;
        const char *s = pk_piece(m, t[i].id, &len);
        if (k == 0 || (len >= 3 && !memcmp(s, SPACE, 3)) || spliced(m, t, starts, i)) {
            out[k].tok = (int32_t)i;
            out[k].ntok = 0;
            out[k].start = t[i].frame;
            k++;
        }
        out[k - 1].ntok++;
        out[k - 1].end = t[i].frame + t[i].dur;
    }
    return k;
}

size_t pk_fwords(const pk_model *m, const pk_ftok *t, size_t n, pk_fword *out) {
    return fwords(m, t, n, NULL, out);
}

int32_t pk_fword_letters(const pk_model *m, const pk_ftok *t, const pk_fword *w) {
    for (int32_t j = w->tok + w->ntok; j-- > w->tok;) {
        const uint32_t id = (uint32_t)t[j].id;
        if (id < m->n_pieces && m->piece_type[id] == PK_PIECE_BYTE)
            return j;
        size_t len;
        const char *p = pk_piece(m, t[j].id, &len);
        /* a lone space, which GigaAM's decode can write before a mark or
         * end in, is no letter, though no mark either (pk_punct_piece) */
        const size_t space = len >= 3 && !memcmp(p, SPACE, 3) ? 3 : 0;
        if (len > space && !pk_punct_piece(p, len))
            return j;
    }
    return -1;
}

/* ------------------------------------------------------------ what was heard --- */

int32_t pk_model_step(const pk_model *m) {
    return (int32_t)llround(pk_model_frame_seconds(m) * pk_model_rate(m));
}

void pk_hbuf_free(pk_hbuf *b) {
    free(b->text);
    free(b->word);
    free(b->t);
    free(b->w);
    free(b->fw);
    free(b->ft);
    memset(b, 0, sizeof *b);
}

static int room(pk_hbuf *b, size_t n) {
    if (n <= b->cap)
        return 0;
    size_t cap = b->cap ? b->cap : 64;
    while (cap < n)
        cap *= 2;
    pk_tok *t = realloc(b->t, cap * sizeof *t);
    if (t) b->t = t;
    pk_word *w = realloc(b->w, cap * sizeof *w);
    if (w) b->w = w;
    pk_fword *fw = realloc(b->fw, cap * sizeof *fw);
    if (fw) b->fw = fw;
    pk_ftok *ft = realloc(b->ft, cap * sizeof *ft);
    if (ft) b->ft = ft;
    if (!t || !w || !fw || !ft)
        return -1;
    b->cap = cap;
    return 0;
}

/* The tokens' text in b->text, grown to hold it: its length, or -1 */
static long text_of(const pk_model *m, const pk_ftok *t, size_t n, const unsigned char *starts, pk_hbuf *b) {
    for (;;) {
        const size_t len = b->text_cap ? ftext(m, t, n, starts, b->text, b->text_cap) : 64;
        if (len < b->text_cap)
            return (long)len;
        size_t cap = b->text_cap ? b->text_cap : 256;
        while (cap <= len)
            cap *= 2;
        char *text = realloc(b->text, cap), *word = text ? realloc(b->word, cap) : NULL;
        if (text) b->text = text;
        if (word) b->word = word;
        if (!text || !word)
            return -1;
        b->text_cap = cap;
    }
}

int pk_heard_of(const pk_model *m, const char *language, const pk_ftok *t, long n, const unsigned char *starts,
                pk_hbuf *b, pk_heard *out) {
    const int32_t step = pk_model_step(m);
    const size_t N = n > 0 ? (size_t)n : 0;
    if (room(b, N + 1))
        return -1;
    const long len = text_of(m, t, N, starts, b);
    if (len < 0)
        return -1;
    for (size_t i = 0; i < N; i++)
        b->t[i] = (pk_tok){ t[i].id, t[i].frame * step, (t[i].frame + t[i].dur) * step };
    const size_t nw = N ? fwords(m, t, N, starts, b->fw) : 0;
    /* each word's text is the tokens' text again, found in the stretch's
     * past the spaces between words; where it is not (a word of marks
     * alone that the text has no room for), the word has none */
    size_t at = 0;
    for (size_t k = 0; k < nw; k++) {
        const pk_fword *f = &b->fw[k];
        size_t wl = pk_ftext(m, t + f->tok, (size_t)f->ntok, b->word, b->text_cap);
        const char *ws = b->word;
        while (wl && ws[wl - 1] == ' ')
            wl--;
        while (wl && *ws == ' ')
            ws++, wl--;
        while (at < (size_t)len && b->text[at] == ' ')
            at++;
        int found = wl <= (size_t)len - at && !memcmp(b->text + at, ws, wl);
        /* a word the text does not have here (bytes that made no
         * character, which the two write differently) is looked for
         * further on, so that the words after it keep their texts */
        for (size_t j = at + 1; !found && wl && j + wl <= (size_t)len; j++)
            if (!memcmp(b->text + j, ws, wl))
                at = j, found = 1;
        const int32_t l = pk_fword_letters(m, t, f);
        const int32_t said = l < 0 ? f->end : t[l].frame + t[l].dur;
        b->w[k] = (pk_word){ (int32_t)at, found ? (int32_t)wl : 0, f->start * step, f->end * step, said * step,
                             f->tok, f->ntok };
        if (found)
            at += wl;
    }
    *out = (pk_heard){ b->text, (size_t)len, language, b->w, (long)nw, b->t, (long)N };
    return 0;
}

int pk_heard_ftoks(const pk_model *m, const pk_heard *h, pk_hbuf *b) {
    const int32_t step = pk_model_step(m);
    const size_t N = h->n_toks > 0 ? (size_t)h->n_toks : 0;
    if (room(b, N + 1))
        return -1;
    for (size_t i = 0; i < N; i++)
        b->ft[i] = (pk_ftok){ h->toks[i].id, h->toks[i].start / step, (h->toks[i].end - h->toks[i].start) / step };
    return 0;
}

size_t pk_twords(const pk_heard *h, int64_t at, int rate, char *buf, size_t cap, pk_tword *out) {
    const size_t need = h->text_len + (size_t)h->n_words;
    if (cap < need)
        return need;
    size_t len = 0;
    for (long i = 0; i < h->n_words; i++) {
        const pk_word *w = &h->words[i];
#define MS(v) (((at + (v)) * 1000 + rate / 2) / rate)
        const unsigned char *c = (const unsigned char *)h->text + w->text;
        /* U+2E80 to U+9FFF: CJK punctuation, kana and Chinese characters */
        const int unspaced = w->len >= 3 && ((c[0] == 0xE2 && c[1] >= 0xBA) || (c[0] >= 0xE3 && c[0] <= 0xE9));
        const int glued = i ? w->text == w[-1].text + w[-1].len && w[-1].len > 0 : unspaced;
        out[i] = (pk_tword){ buf + len, MS(w->start), MS(w->end), MS(w->said), glued };
#undef MS
        memcpy(buf + len, h->text + w->text, (size_t)w->len);
        len += (size_t)w->len;
        buf[len++] = 0;
    }
    return len;
}
