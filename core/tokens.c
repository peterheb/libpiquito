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
static const char UNK[] = " \xE2\x81\x87 ";                         /* " ⁇ " */

typedef struct {
    char  *out;
    size_t cap, len;
    int    last_ws;          /* the last character written is whitespace */
    const pk_model *m;
} writer;

static size_t utf8_len(unsigned char c) {
    return c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : 4;
}

static int is_ws(unsigned char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

/* the character at s (n bytes long) is one NeMo strips the space before */
static int is_punct(const pk_model *m, const char *s, size_t n) {
    for (uint32_t i = 0; i < m->punct_len; i += (uint32_t)utf8_len((unsigned char)m->punct[i]))
        if (utf8_len((unsigned char)m->punct[i]) == n && !memcmp(m->punct + i, s, n))
            return 1;
    return 0;
}

static void put_char(writer *w, const char *s, size_t n) {
    if (w->last_ws && is_punct(w->m, s, n))
        w->len--;                                   /* (\s)(punct) -> punct */
    for (size_t i = 0; i < n; i++, w->len++)
        if (w->len < w->cap)
            w->out[w->len] = s[i];
    w->last_ws = n == 1 && is_ws((unsigned char)s[0]);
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
    writer w = { out, cap, 0, 0, m };
    int consumed = 0;
    for (size_t i = 0; i < n; i++) {
        uint32_t id = (uint32_t)t[i].id;
        if (id >= m->n_pieces)
            continue;                               /* the blank, never emitted */
        uint8_t type = m->piece_type[id];
        const char *s = m->piece_text + m->piece_off[id];
        size_t len = m->piece_off[id + 1] - m->piece_off[id];
        int bos = !consumed && w.len == 0;
        consumed = 0;
        if (type == PK_PIECE_CONTROL)
            continue;
        if (type == PK_PIECE_UNKNOWN) {
            put_text(&w, UNK, sizeof UNK - 1);
            continue;
        }
        if (w.len && spliced(m, t, starts, i))
            put_char(&w, " ", 1);
        if (bos && len >= 3 && !memcmp(s, SPACE, 3)) {
            s += 3;
            len -= 3;
            consumed = 1;
        }
        put_text(&w, s, len);
    }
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

/* pk_fwords, with a word started at each token starts has one at */
static size_t fwords(const pk_model *m, const pk_ftok *t, size_t n, const unsigned char *starts, pk_fword *out) {
    if (m->co)
        return co_tok_words(m, t, n, out);
    if (m->qwen)
        return qw_tok_words(m, t, n, out);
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
