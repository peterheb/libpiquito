/* Qwen's text: the tokenizer the prompt and the aligner need, what the model's
 * ids mean, and the cleaning its output gets.
 *
 * The tokenizer is GPT-2's byte-level BPE with Qwen's pattern for the runs of
 * text between special tokens:
 *
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
 *   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
 *
 * so that is written out by hand below, one alternative a branch, and each
 * match's bytes are merged by the file's table of merges, lowest rank first.
 * tests/qwentok.py holds it to transformers' tokenizer.
 */
#include "qwen.h"
#include "qwen_uni.h"
#include "pkf.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------ characters --- */

static int in_table(const uint32_t (*t)[2], size_t n, uint32_t c) {
    size_t lo = 0, hi = n;
    while (lo < hi) {
        const size_t mid = (lo + hi) / 2;
        if (c < t[mid][0])
            hi = mid;
        else if (c > t[mid][1])
            lo = mid + 1;
        else
            return 1;
    }
    return 0;
}

#define COUNT(t) (sizeof(t) / sizeof((t)[0]))
static int is_letter(uint32_t c) { return in_table(qw_letter, COUNT(qw_letter), c); }
static int is_number(uint32_t c) { return in_table(qw_number, COUNT(qw_number), c); }
static int is_space(uint32_t c) { return in_table(qw_space, COUNT(qw_space), c); }

static int is_cjk(uint32_t c) {
    return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF)
        || (c >= 0x20000 && c <= 0x2A6DF) || (c >= 0x2A700 && c <= 0x2B73F)
        || (c >= 0x2B740 && c <= 0x2B81F) || (c >= 0x2B820 && c <= 0x2CEAF)
        || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x2F800 && c <= 0x2FA1F);
}

/* The character at s[0, n), n > 0, and its length; a byte that starts no
 * well-formed character is U+FFFD, of length 1 (Python's errors="replace",
 * except that it may take a truncated sequence's bytes one replacement each,
 * where Python takes a maximal prefix as one). */
static uint32_t utf8_next(const unsigned char *s, size_t n, size_t *len) {
    const unsigned c = s[0];
    size_t l = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (!l || l > n) {
        *len = 1;
        return 0xFFFD;
    }
    uint32_t cp = l == 1 ? c : c & (0x7Fu >> l);
    for (size_t j = 1; j < l; j++) {
        if ((s[j] & 0xC0) != 0x80) {
            *len = 1;
            return 0xFFFD;
        }
        cp = cp << 6 | (s[j] & 0x3F);
    }
    if ((l == 2 && cp < 0x80) || (l == 3 && cp < 0x800) || (l == 4 && cp < 0x10000) || cp > 0x10FFFF
        || (cp >= 0xD800 && cp <= 0xDFFF)) {
        *len = 1;
        return 0xFFFD;
    }
    *len = l;
    return cp;
}

static size_t utf8_put(uint32_t c, char *o) {
    if (c < 0x80) {
        o[0] = (char)c;
        return 1;
    }
    if (c < 0x800) {
        o[0] = (char)(0xC0 | c >> 6);
        o[1] = (char)(0x80 | (c & 0x3F));
        return 2;
    }
    if (c < 0x10000) {
        o[0] = (char)(0xE0 | c >> 12);
        o[1] = (char)(0x80 | (c >> 6 & 0x3F));
        o[2] = (char)(0x80 | (c & 0x3F));
        return 3;
    }
    o[0] = (char)(0xF0 | c >> 18);
    o[1] = (char)(0x80 | (c >> 12 & 0x3F));
    o[2] = (char)(0x80 | (c >> 6 & 0x3F));
    o[3] = (char)(0x80 | (c & 0x3F));
    return 4;
}

/* ------------------------------------------------------------ the merges --- */

static uint64_t hash64(uint64_t k) {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    return k;
}

int qw_tokens_init(pk_qwen *q) {
    const pk_qwenw *w = q->w;
    const pk_model *m = q->m;
    uint32_t size = 1024;
    while (size < 4 * w->n_merges + 1)
        size *= 2;
    q->mk = malloc(size * sizeof *q->mk);
    q->mv = malloc(size * sizeof *q->mv);
    if (!q->mk || !q->mv)
        return -1;
    q->mmask = size - 1;
    memset(q->mk, 0xff, size * sizeof *q->mk);      /* an empty slot: no ids are 2^32 - 1 */
    for (uint32_t r = 0; r < w->n_merges; r++) {
        const uint64_t k = (uint64_t)w->merges[3 * r] << 32 | w->merges[3 * r + 1];
        uint32_t at = (uint32_t)hash64(k) & q->mmask;
        while (q->mk[at] != UINT64_MAX && q->mk[at] != k)
            at = (at + 1) & q->mmask;
        if (q->mk[at] == UINT64_MAX) {               /* the first is the lowest rank */
            q->mk[at] = k;
            q->mv[at] = r;
        }
    }
    /* the one-byte pieces: every byte has one in a real vocabulary */
    for (int b = 0; b < 256; b++)
        q->byte_id[b] = UINT32_MAX;
    for (uint32_t i = 0; i < m->n_pieces; i++)
        if (m->piece_off[i + 1] - m->piece_off[i] == 1 && m->piece_type[i] == PK_PIECE_NORMAL)
            q->byte_id[(unsigned char)m->piece_text[m->piece_off[i]]] = i;
    return 0;
}

/* The rank of merging a and b, or UINT32_MAX */
static uint32_t rank_of(const pk_qwen *q, uint32_t a, uint32_t b) {
    const uint64_t k = (uint64_t)a << 32 | b;
    uint32_t at = (uint32_t)hash64(k) & q->mmask;
    while (q->mk[at] != UINT64_MAX) {
        if (q->mk[at] == k)
            return q->mv[at];
        at = (at + 1) & q->mmask;
    }
    return UINT32_MAX;
}

/* One match's bytes to ids, merged in place */
static size_t bpe(const pk_qwen *q, const unsigned char *s, size_t n, uint32_t *ids) {
    size_t c = 0;
    for (size_t i = 0; i < n; i++)
        if (q->byte_id[s[i]] != UINT32_MAX)
            ids[c++] = q->byte_id[s[i]];
    while (c > 1) {
        uint32_t best = UINT32_MAX;
        for (size_t i = 0; i + 1 < c; i++) {
            const uint32_t r = rank_of(q, ids[i], ids[i + 1]);
            if (r < best)
                best = r;
        }
        if (best == UINT32_MAX)
            break;
        const uint32_t a = q->w->merges[3 * best], b = q->w->merges[3 * best + 1];
        const uint32_t to = q->w->merges[3 * best + 2];
        size_t o = 0;
        for (size_t i = 0; i < c; i++) {
            if (i + 1 < c && ids[i] == a && ids[i + 1] == b) {
                ids[o++] = to;
                i++;
            } else {
                ids[o++] = ids[i];
            }
        }
        c = o;
    }
    return c;
}

/* ------------------------------------------------------------ the pattern --- */

/* Characters of text[i..) as a run this tests: length of the match at s[0, n) */
static size_t one_match(const unsigned char *s, size_t n) {
    size_t l0;
    const uint32_t c0 = utf8_next(s, n, &l0);
    /* (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (c0 == '\'' && n > 1) {
        const unsigned a = s[1] | 0x20, b = n > 2 ? s[2] | 0x20 : 0;
        if (a == 's' || a == 't' || a == 'm' || a == 'd')
            return 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l'))
            return 3;
    }
    /* [^\r\n\p{L}\p{N}]?\p{L}+ */
    size_t at = 0;
    if (!is_letter(c0) && !is_number(c0) && c0 != '\r' && c0 != '\n')
        at = l0;
    if (at < n) {
        size_t l;
        uint32_t c = utf8_next(s + at, n - at, &l);
        if (is_letter(c)) {
            while (at < n) {
                c = utf8_next(s + at, n - at, &l);
                if (!is_letter(c))
                    break;
                at += l;
            }
            return at;
        }
    }
    /* \p{N} */
    if (is_number(c0))
        return l0;
    /*  ?[^\s\p{L}\p{N}]+[\r\n]* */
    at = c0 == ' ' ? 1 : 0;
    size_t start = at;
    while (at < n) {
        size_t l;
        const uint32_t c = utf8_next(s + at, n - at, &l);
        if (is_space(c) || is_letter(c) || is_number(c))
            break;
        at += l;
    }
    if (at > start) {
        while (at < n && (s[at] == '\r' || s[at] == '\n'))
            at++;
        return at;
    }
    /* \s*[\r\n]+, through the run's last line end; then \s+(?!\S), then \s+ */
    at = 0;
    size_t last = 0, line_end = 0;
    while (at < n) {
        size_t l;
        const uint32_t c = utf8_next(s + at, n - at, &l);
        if (!is_space(c))
            break;
        last = at;
        at += l;
        if (c == '\r' || c == '\n')
            line_end = at;
    }
    if (at == 0)
        return l0;                 /* no alternative matches: never in a pattern this total */
    if (line_end)
        return line_end;
    return at < n && last > 0 ? last : at;
}

/* transformers' tokenizer applies NFC first and this does not, for want of the
 * tables: decomposed text takes other ids ("cafe\u0301" 924 1859 53839 against
 * 924 58858). Composed text matches on all tests/qwentok.py's lines. */
size_t qw_encode_text(const pk_qwen *q, const char *text, size_t n, uint32_t *out, size_t cap) {
    const unsigned char *s = (const unsigned char *)text;
    size_t at = 0, count = 0;
    while (at < n) {
        const size_t m = one_match(s + at, n - at);
        uint32_t stack[256], *ids = m <= 256 ? stack : malloc(m * sizeof *ids);
        if (!ids)
            return count;
        const size_t c = bpe(q, s + at, m, ids);
        for (size_t i = 0; i < c; i++) {
            if (count < cap)
                out[count] = ids[i];
            count++;
        }
        if (ids != stack)
            free(ids);
        at += m;
    }
    return count;
}

/* ---------------------------------------------- what the ids and text mean --- */

size_t pk_qwen_decode(const pk_model *m, const uint32_t *ids, size_t n, char *out, size_t cap) {
    /* first the pieces' bytes, a character cut across two tokens rejoined; then
     * anything that is still not UTF-8, as U+FFFD */
    size_t bytes = 0;
    for (size_t i = 0; i < n; i++)
        if (ids[i] < m->n_pieces && m->piece_type[ids[i]] != PK_PIECE_CONTROL)
            bytes += m->piece_off[ids[i] + 1] - m->piece_off[ids[i]];
    unsigned char *raw = malloc(bytes + 1);
    if (!raw)
        return 0;
    size_t at = 0;
    for (size_t i = 0; i < n; i++)
        if (ids[i] < m->n_pieces && m->piece_type[ids[i]] != PK_PIECE_CONTROL) {
            const uint32_t a = m->piece_off[ids[i]], b = m->piece_off[ids[i] + 1];
            memcpy(raw + at, m->piece_text + a, b - a);
            at += b - a;
        }
    size_t o = 0;
    for (size_t i = 0; i < at;) {
        size_t l;
        const uint32_t c = utf8_next(raw + i, at - i, &l);
        char u[4];
        const size_t ul = utf8_put(c, u);
        for (size_t k = 0; k < ul; k++) {
            if (o + 1 < cap)
                out[o] = u[k];
            o++;
        }
        i += l;
    }
    if (cap)
        out[o < cap ? o : cap - 1] = 0;
    free(raw);
    return o;
}

/* Python's str.strip, in place over [*a, *b) of a run of characters */
static void strip(const uint32_t *s, size_t *a, size_t *b) {
    while (*a < *b && is_space(s[*a]))
        ++*a;
    while (*b > *a && is_space(s[*b - 1]))
        --*b;
}

/* _detect_and_fix_repetitions, threshold 20: a character repeated more than 20
 * times becomes one; then a pattern of up to 20 characters repeated 20 times
 * or more from some point becomes one copy of it and the search goes on after
 * the repeats. Characters, as Python's strings are, in place; the new length.
 * transformers' version is recursive on the rest; this is that as a loop. */
static size_t fix_repeats(uint32_t *s, size_t n) {
    enum { THRESH = 20, MAX_LEN = 20 };
    size_t o = 0;
    for (size_t i = 0; i < n;) {
        size_t c = 1;
        while (i + c < n && s[i + c] == s[i])
            c++;
        if (c > THRESH) {
            s[o++] = s[i];
        } else {
            memmove(s + o, s + i, c * sizeof *s);
            o += c;
        }
        i += c;
    }
    n = o;
    size_t base = 0;            /* where the rest being searched starts */
    o = 0;
    while (n - base >= 2 * THRESH) {
        size_t i = base;
        int found = 0;
        while (i + 2 * THRESH <= n) {
            for (size_t k = 1; k <= MAX_LEN && i + k * THRESH <= n; k++) {
                int valid = 1;
                for (size_t rep = 1; rep < THRESH && valid; rep++)
                    valid = !memcmp(s + i + rep * k, s + i, k * sizeof *s);
                if (valid) {
                    size_t end = i + THRESH * k;
                    while (end + k <= n && !memcmp(s + end, s + i, k * sizeof *s))
                        end += k;
                    memmove(s + o, s + i, k * sizeof *s);
                    o += k;
                    base = end;
                    found = 1;
                    break;
                }
            }
            if (found)
                break;
            s[o++] = s[i++];
        }
        if (!found) {
            base = i;
            break;
        }
    }
    memmove(s + o, s + base, (n - base) * sizeof *s);
    return o + n - base;
}

int pk_qwen_parse(const char *raw, int forced, char *lang, size_t lang_cap, char *text, size_t text_cap) {
    const size_t rn = strlen(raw);
    uint32_t *s = malloc((rn + 1) * sizeof *s);
    if (!s)
        return -1;
    size_t n = 0;
    for (size_t i = 0; i < rn;) {
        size_t l;
        s[n++] = utf8_next((const unsigned char *)raw + i, rn - i, &l);
        i += l;
    }
    size_t a = 0, b = n;
    strip(s, &a, &b);
    n = fix_repeats(s + a, b - a);
    uint32_t *c = s + a;
    if (lang_cap)
        lang[0] = 0;
    /* <asr_text> splits what the model said of the language from the words */
    static const char tag[] = "<asr_text>";
    const size_t tl = sizeof tag - 1;
    size_t cut = n;
    for (size_t i = 0; i + tl <= n && cut == n; i++) {
        size_t k = 0;
        while (k < tl && c[i + k] == (unsigned char)tag[k])
            k++;
        if (k == tl)
            cut = i;
    }
    size_t ta = 0, tb = n;
    if (cut < n) {
        ta = cut + tl;
        if (!forced) {
            size_t pa = 0, pb = cut;
            strip(c, &pa, &pb);
            /* the prefix's first line, less "language " */
            size_t e = pa;
            while (e < pb && c[e] != '\n')
                e++;
            static const char lw[] = "language ";
            size_t k = 0;
            while (k < 9 && pa + k < e && (c[pa + k] | 0x20) == (uint32_t)lw[k])
                k++;
            if (k == 9)
                pa += 9;
            size_t ol = 0;
            for (size_t i = pa; i < e; i++) {
                char u[4];
                const size_t ul = utf8_put(c[i], u);
                if (ol + ul < lang_cap) {
                    memcpy(lang + ol, u, ul);
                    ol += ul;
                }
            }
            if (lang_cap)
                lang[ol] = 0;
            /* "language None": there was no speech */
            if (ol == 4 && (lang[0] | 0x20) == 'n' && !strncmp(lang + 1, "one", 3))
                lang[0] = 0;
        }
    }
    strip(c, &ta, &tb);
    size_t o = 0;
    for (size_t i = ta; i < tb; i++) {
        char u[4];
        const size_t ul = utf8_put(c[i], u);
        if (o + ul < text_cap) {
            memcpy(text + o, u, ul);
            o += ul;
        }
    }
    if (text_cap)
        text[o] = 0;
    free(s);
    return 0;
}

/* -------------------------------------------------------- the aligner's text --- */

size_t qw_split_words(const char *text, char *out, size_t cap, size_t *bytes, size_t *span) {
    const unsigned char *s = (const unsigned char *)text;
    const size_t n = strlen(text);
    size_t words = 0, o = 0, last = 0;
    int open = 0;
#define PUT(ch) do { if (o < cap) out[o] = (char)(ch); o++; } while (0)
#define FLUSH() do { if (open) { PUT(0); if (span) span[2 * words + 1] = last; words++; open = 0; } } while (0)
#define BEGIN(at) do { if (span) span[2 * words] = (at); } while (0)
    for (size_t i = 0; i < n;) {
        size_t l;
        const uint32_t c = utf8_next(s + i, n - i, &l);
        if (is_cjk(c)) {
            FLUSH();
            BEGIN(i);
            for (size_t k = 0; k < l; k++)
                PUT(s[i + k]);
            PUT(0);
            if (span)
                span[2 * words + 1] = i + l;
            words++;
        } else if (is_space(c)) {
            FLUSH();
        } else if (c == '\'' || is_letter(c) || is_number(c)) {
            if (!open)
                BEGIN(i);
            for (size_t k = 0; k < l; k++)
                PUT(s[i + k]);
            open = 1;
            last = i + l;
        }
        i += l;
    }
    FLUSH();
#undef PUT
#undef FLUSH
#undef BEGIN
    *bytes = o;
    return words;
}

/* Punctuation that opens what follows it: Unicode's Ps and Pi as Chinese,
 * Japanese and the European languages write them. A character in no word
 * that is not one of these closes what came before it. */
static int is_opening(uint32_t c) {
    switch (c) {
    case '(': case '[': case '{': case 0x00AB: case 0x2018: case 0x201C: case 0x2039:
    case 0x3008: case 0x300A: case 0x300C: case 0x300E: case 0x3010: case 0x3014:
    case 0x3016: case 0x3018: case 0x301A: case 0x301D: case 0xFF08: case 0xFF3B:
    case 0xFF5B: case 0xFF62:
        return 1;
    default:
        return 0;
    }
}

void qw_word_spans(const char *text, size_t n, const size_t *span, size_t *from, size_t *to) {
    const unsigned char *s = (const unsigned char *)text;
    const size_t len = strlen(text);
    if (!n)
        return;
    /* what is before the first word is its, white space aside */
    size_t a = 0, l;
    while (a < span[0] && is_space(utf8_next(s + a, len - a, &l)))
        a += l;
    from[0] = a;
    for (size_t i = 0; i < n; i++) {
        const size_t e0 = span[2 * i + 1], next = i + 1 < n ? span[2 * i + 2] : len;
        /* what closes word i runs up to a space or an opening mark; what
         * touches word i + 1 opens it; marks that touch neither close word i */
        size_t t = e0, after_space = e0, end = e0;
        int closing = 1;
        for (size_t e = e0; e < next; e += l) {
            const uint32_t c = utf8_next(s + e, len - e, &l);
            if (is_space(c) || (i + 1 < n && is_opening(c)))
                closing = 0;
            if (closing)
                t = e + l;
            if (is_space(c))
                after_space = e + l;
        }
        const size_t opens = i + 1 < n ? (after_space > t ? after_space : t) : len;
        for (size_t e = e0; e < opens; e += l)
            if (!is_space(utf8_next(s + e, len - e, &l)))
                end = e + l;
        to[i] = end;
        if (i + 1 < n)
            from[i + 1] = opens;
    }
}

/* _fix_timestamps: the longest non-decreasing subsequence is believed, and
 * what lies outside it snaps to a neighbour (two or fewer in a row) or is
 * interpolated between them. */
int qw_fix_times(double *t, size_t n) {
    if (!n)
        return 0;
    size_t *dp = malloc(n * sizeof *dp), *parent = malloc(n * sizeof *parent);
    unsigned char *normal = calloc(n, 1);
    if (!dp || !parent || !normal) {
        free(dp);
        free(parent);
        free(normal);
        return -1;
    }
    size_t best = 0;
    for (size_t i = 0; i < n; i++) {
        dp[i] = 1;
        parent[i] = SIZE_MAX;
        for (size_t j = 0; j < i; j++)
            if (t[j] <= t[i] && dp[j] + 1 > dp[i]) {
                dp[i] = dp[j] + 1;
                parent[i] = j;
            }
        if (dp[i] > dp[best])
            best = i;
    }
    for (size_t i = best; i != SIZE_MAX; i = parent[i])
        normal[i] = 1;
    for (size_t i = 0; i < n;) {
        if (normal[i]) {
            i++;
            continue;
        }
        size_t j = i;
        while (j < n && !normal[j])
            j++;
        const int has_l = i > 0, has_r = j < n;   /* i-1 and j are normal, if they exist */
        const double l = has_l ? t[i - 1] : 0, r = has_r ? t[j] : 0;
        const size_t count = j - i;
        for (size_t k = i; k < j; k++) {
            if (count <= 2) {
                if (!has_l)
                    t[k] = r;
                else if (!has_r)
                    t[k] = l;
                else
                    t[k] = (k - (i - 1)) <= (j - k) ? l : r;
            } else if (has_l && has_r) {
                t[k] = l + (r - l) / (double)(count + 1) * (double)(k - i + 1);
            } else if (has_l) {
                t[k] = l;
            } else if (has_r) {
                t[k] = r;
            }
        }
        i = j;
    }
    for (size_t i = 0; i < n; i++)
        t[i] = (double)(long long)t[i];    /* int(val) */
    free(dp);
    free(parent);
    free(normal);
    return 0;
}
