/* Loading a .pkf: map it, prove it well formed, then bind every tensor the
 * model needs by name and by the shape its params give it.
 *
 * The file is input like any other - a truncated download, some other
 * program's file, a flipped bit - and docs/MEMORY_SAFETY.md has the rules
 * this applies. The header and each descriptor are copied out before
 * anything in them is believed, every extent is checked without forming its
 * end, tensors may not overlap, and a tensor's shape is held to the one the
 * params imply rather than taken from its descriptor. Only then is a
 * pointer into the file made, and before the model is handed back every
 * float it will multiply by is checked to be finite. The int8 weights need
 * no such check: every byte is a valid one.
 */
#include "model.h"
#include "cohere.h"
#include "env.h"
#include "gpu.h"
#include "kernels.h"
#include "os.h"
#include "pkf.h"
#include "vmath.h"

#include <ctype.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A model file past this is not one; refusing it bounds every size below
 * well inside a 64-bit size_t. A 1.1B Parakeet in int8 is about 1.2 GB. */
#define PK_FILE_MAX ((uint64_t)16 << 30)
#define PK_MAX_PARAMS 256
#define PK_MAX_TENSORS 4096
#define PK_MAX_PIECES (1u << 20)
/* The least a guard against zero may be: the layer norms' variance's, the
 * features' standard deviation's and the log's. A layer norm of a flat row
 * with eps 0 is 0 times infinity, and that NaN goes straight into the int8
 * quantizer, whose conversion of it is undefined behaviour. (The features'
 * NaN would be flushed to 0 by the subsampling's first ReLU, which is why
 * a 1e30 sample is safe; their guards are held to the same bound anyway.)
 * A normal float, so it cannot flush to 0. */
#define PK_EPS_MIN 1e-30f

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "a .pkf is little-endian and libpiquito reads it in place"
#endif

static int fail(char *err, size_t errlen, const char *fmt, ...) {
    if (err && errlen) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, errlen, fmt, ap);
        va_end(ap);
    }
    return -1;
}

static uint64_t align64(uint64_t x) { return (x + PK_ALIGN - 1) & ~(uint64_t)(PK_ALIGN - 1); }

/* 1 if s[0..n) is well-formed UTF-8: no overlong form, no surrogate, nothing
 * past U+10FFFF */
static int utf8_ok(const unsigned char *s, size_t n) {
    for (size_t i = 0; i < n;) {
        unsigned c = s[i];
        size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!len || len > n - i)
            return 0;
        uint32_t cp = len == 1 ? c : c & (0x7F >> len);
        for (size_t j = 1; j < len; j++) {
            if ((s[i + j] & 0xC0) != 0x80)
                return 0;
            cp = cp << 6 | (s[i + j] & 0x3F);
        }
        if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000)
            || cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF))
            return 0;
        i += len;
    }
    return 1;
}

/* A fixed-size char field holds a NUL-terminated string, NUL-padded after */
static int name_ok(const char *s, size_t n) {
    const char *z = memchr(s, 0, n);
    if (!z || z == s)
        return 0;
    for (; z < s + n; z++)
        if (*z)
            return 0;
    return 1;
}

static uint32_t rd32(const unsigned char *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

/* ------------------------------------------------------------ validate --- */

/* "1.2.3" as 1002003, each part 999 at most, and "1.2.3-rc.1" the same;
 * -1 for anything else */
static long version_of(const char *s) {
    long v = 0;
    for (int part = 0; part < 3; part++) {
        if (*s < '0' || *s > '9')
            return -1;
        long n = 0;
        for (int d = 0; *s >= '0' && *s <= '9'; s++, d++)
            if (d == 3)
                return -1;
            else
                n = 10 * n + (*s - '0');
        if (part < 2 ? *s != '.' : *s && *s != '-')   /* -beta.N, -rc.N: PIQUITO_VERSION */
            return -1;
        s += part < 2;
        v = 1000 * v + n;
    }
    return v;
}

/* What the metadata says that the engine acts on. `pktito_min` is the
 * first release that reads the file as its converter meant: an older one
 * says so and stops, where it would otherwise bind a file whose numbers
 * mean something it does not know. And a file of an architecture made
 * since the rule (whole: 1) says what a catalog and a transcript's record
 * name it by: its languages, its licence, its source's SHA-256 and
 * `pktito_min` itself (docs/API-1.0.md, "The model file"). Parakeet's,
 * the diarizer's and the embedders' files were published before it, and
 * are read as they are. The key keeps the project's name before
 * Piquito, which the published files carry. */
static int validate_meta(const char *meta, size_t size, int whole, char *err, size_t errlen) {
    static const char *NEED[] = { "languages", "license", "source_sha256", "pktito_min" };
    int have[4] = { 0 };
    for (size_t at = 0; at < size;) {
        const char *k = meta + at, *v = k + strlen(k) + 1;
        at += strlen(k) + strlen(v) + 2;
        for (int i = 0; i < 4; i++)
            have[i] |= !strcmp(k, NEED[i]) && *v;
        if (!strcmp(k, "pktito_min")) {
            const long min = version_of(v);
            if (min < 0)
                return fail(err, errlen, "pktito_min is not a version, a.b.c: %.20s", v);
            if (min > version_of(PIQUITO_VERSION))
                return fail(err, errlen, "the file needs libpiquito %s or later: this is %s", v, PIQUITO_VERSION);
        }
        if (!strcmp(k, "source_sha256") && whole
            && (strlen(v) != 64 || strspn(v, "0123456789abcdef") != 64))
            return fail(err, errlen, "source_sha256 is not 64 hex digits");
    }
    for (int i = 0; whole && i < 4; i++)
        if (!have[i])
            return fail(err, errlen, "the file does not say its %s", NEED[i]);
    return 0;
}

/* bytes: the file may have byte pieces (PK_PIECE_BYTE), each one byte, any
 * byte (a "cohere-asr" file's). raw: every piece is bytes, of any length, a
 * NUL among them, and need not be UTF-8 alone (a "qwen3-asr" file's
 * byte-level BPE cuts characters across tokens). */
static int validate_vocab(const unsigned char *v, uint64_t size, int bytes, int raw, char *err, size_t errlen) {
    if (size < 4)
        return fail(err, errlen, "the vocabulary is shorter than its count");
    uint32_t n = rd32(v);
    if (n == 0 || n > PK_MAX_PIECES)
        return fail(err, errlen, "a vocabulary of %u pieces", (unsigned)n);
    /* count, offsets, types: 4 + 4(n+1) + n, all inside size (n is bounded) */
    uint64_t head = 4 + 4 * ((uint64_t)n + 1) + n;
    if (head > size)
        return fail(err, errlen, "the vocabulary's tables run past its end");
    if (rd32(v + 4) != 0)
        return fail(err, errlen, "the vocabulary's first offset is not 0");
    for (uint32_t i = 0; i < n; i++)
        if (rd32(v + 4 + 4 * (uint64_t)i) > rd32(v + 4 + 4 * ((uint64_t)i + 1)))
            return fail(err, errlen, "the vocabulary's offsets go backward at piece %u", (unsigned)i);
    uint64_t text = rd32(v + 4 + 4 * (uint64_t)n);
    if (text > size - head || size - head - text < 4)
        return fail(err, errlen, "the vocabulary's text runs past its end");
    const unsigned char *types = v + 4 + 4 * ((uint64_t)n + 1), *t0 = types + n;
    for (uint32_t i = 0; i < n; i++) {
        if (types[i] < PK_PIECE_NORMAL || types[i] > (bytes ? PK_PIECE_BYTE : PK_PIECE_UNUSED))
            return fail(err, errlen, "piece %u has type %u", (unsigned)i, types[i]);
        uint32_t a = rd32(v + 4 + 4 * (uint64_t)i), b = rd32(v + 4 + 4 * ((uint64_t)i + 1));
        if (types[i] == PK_PIECE_BYTE) {
            if (b - a != 1)
                return fail(err, errlen, "byte piece %u is %u bytes", (unsigned)i, (unsigned)(b - a));
            continue;                       /* part of a character, or none: any byte */
        }
        if (!raw && (!utf8_ok(t0 + a, b - a) || memchr(t0 + a, 0, b - a)))
            return fail(err, errlen, "piece %u is not UTF-8 text", (unsigned)i);
    }
    uint64_t np = rd32(t0 + text);
    if (np != size - head - text - 4)
        return fail(err, errlen, "the vocabulary's punctuation is %llu bytes where %llu are left",
                    (unsigned long long)np, (unsigned long long)(size - head - text - 4));
    if (!utf8_ok(t0 + text + 4, np) || memchr(t0 + text + 4, 0, np))
        return fail(err, errlen, "the punctuation is not UTF-8 text");
    return 0;
}

int pk_pkf_validate(const unsigned char *p, size_t n, char *err, size_t errlen) {
    pk_header h;
    if (!p)
        return fail(err, errlen, "no model bytes");
    if (n < sizeof h)
        return fail(err, errlen, "%zu bytes is shorter than a header", n);
    if ((uint64_t)n > PK_FILE_MAX)
        return fail(err, errlen, "%zu bytes is larger than any model file", n);
    memcpy(&h, p, sizeof h);
    if (h.magic != PK_MAGIC)
        return fail(err, errlen, "not a Piquito model file (magic %08x)", (unsigned)h.magic);
    if (h.version != PK_VERSION)
        return fail(err, errlen, "model file version %u; this build reads %u",
                    (unsigned)h.version, PK_VERSION);
    if (h.file_bytes != n)
        return fail(err, errlen, "the header says %llu bytes and there are %zu",
                    (unsigned long long)h.file_bytes, n);
    if (!name_ok(h.arch, sizeof h.arch)
        || (strcmp(h.arch, "parakeet-tdt") && strcmp(h.arch, "haas-tdt") && strcmp(h.arch, "sortformer")
            && strcmp(h.arch, "redimnet2") && strcmp(h.arch, "cohere-asr") && strcmp(h.arch, "qwen3-asr")
            && strcmp(h.arch, "gigaam-rnnt")))
        return fail(err, errlen,
                    "the architecture is none of parakeet-tdt, haas-tdt, sortformer, redimnet2, cohere-asr, qwen3-asr "
                    "and gigaam-rnnt");
    /* a diarizer's file and an embedder's have no vocabulary */
    const int diar = !strcmp(h.arch, "sortformer") || !strcmp(h.arch, "redimnet2");
    if (!name_ok(h.name, sizeof h.name))
        return fail(err, errlen, "the model's name is empty or not terminated");
    for (size_t i = 0; i < sizeof h.reserved; i++)
        if (h.reserved[i])
            return fail(err, errlen, "reserved header byte %zu is not zero", i);
    if (h.n_params == 0 || h.n_params > PK_MAX_PARAMS)
        return fail(err, errlen, "%u params", (unsigned)h.n_params);
    if (h.n_tensors == 0 || h.n_tensors > PK_MAX_TENSORS)
        return fail(err, errlen, "%u tensors", (unsigned)h.n_tensors);

    /* The tables sit end to end in a fixed order, which leaves one way to
     * lay a file out; every bound below is a sum of terms bounded by
     * PK_FILE_MAX and the table counts, so none can wrap. */
    uint64_t at = sizeof h;
    if (h.params_off != at)
        return fail(err, errlen, "the params do not follow the header");
    at += (uint64_t)h.n_params * sizeof(pk_param);
    if (h.tensors_off != at)
        return fail(err, errlen, "the tensor table does not follow the params");
    at += (uint64_t)h.n_tensors * sizeof(pk_tensor);
    if (h.vocab_off != at || h.vocab_size > n || at > n - h.vocab_size)
        return fail(err, errlen, "the vocabulary is misplaced or runs past the end of the file");
    at += h.vocab_size;
    if (h.meta_off != at || h.meta_size > n || at > n - h.meta_size)
        return fail(err, errlen, "the metadata is misplaced or runs past the end of the file");
    at += h.meta_size;
    if (h.data_off != align64(at) || h.data_off > n)
        return fail(err, errlen, "the tensor data does not start after the tables");
    for (uint64_t i = at; i < h.data_off; i++)
        if (p[i])
            return fail(err, errlen, "padding byte %llu is not zero", (unsigned long long)i);

    for (uint32_t i = 0; i < h.n_params; i++) {
        pk_param q;
        memcpy(&q, p + h.params_off + (size_t)i * sizeof q, sizeof q);
        if (!name_ok(q.key, sizeof q.key))
            return fail(err, errlen, "param %u: the key is empty or not terminated", (unsigned)i);
        if (q.kind > PK_PARAM_F32)
            return fail(err, errlen, "param %s: kind %u", q.key, (unsigned)q.kind);
        for (uint32_t j = 0; j < i; j++) {
            pk_param r;
            memcpy(&r, p + h.params_off + (size_t)j * sizeof r, sizeof r);
            if (!strcmp(r.key, q.key))
                return fail(err, errlen, "param %s appears twice", q.key);
        }
    }

    /* a recognizer's vocabulary; a diarizer has none */
    if (diar ? h.vocab_size != 0
             : validate_vocab(p + h.vocab_off, h.vocab_size,
                              !strcmp(h.arch, "cohere-asr") || !strcmp(h.arch, "haas-tdt"),
                              !strcmp(h.arch, "qwen3-asr"), err, errlen))
        return diar ? fail(err, errlen, "a %s file with a vocabulary", h.arch) : -1;

    /* key\0value\0 ...: whole strings, in pairs, no empty key */
    size_t strings = 0;
    for (uint64_t i = h.meta_off; i < h.meta_off + h.meta_size; strings++) {
        const unsigned char *s = p + i;
        const unsigned char *z = memchr(s, 0, (size_t)(h.meta_off + h.meta_size - i));
        if (!z)
            return fail(err, errlen, "the metadata's last string is not terminated");
        if (z == s && strings % 2 == 0)
            return fail(err, errlen, "an empty metadata key");
        if (!utf8_ok(s, (size_t)(z - s)))
            return fail(err, errlen, "a metadata string is not UTF-8");
        i += (uint64_t)(z - s) + 1;
    }
    if (strings % 2)
        return fail(err, errlen, "a metadata key with no value");
    if (validate_meta((const char *)p + h.meta_off, (size_t)h.meta_size,
                      !strcmp(h.arch, "cohere-asr") || !strcmp(h.arch, "qwen3-asr")
                          || !strcmp(h.arch, "gigaam-rnnt") || !strcmp(h.arch, "haas-tdt"),
                      err, errlen))
        return -1;

    pk_tensor *d = malloc((size_t)h.n_tensors * sizeof *d);
    uint32_t *order = malloc((size_t)h.n_tensors * sizeof *order);
    if (!d || !order) {
        free(d);
        free(order);
        return fail(err, errlen, "out of memory");
    }
    int rc = 0;
    for (uint32_t i = 0; i < h.n_tensors && !rc; i++) {
        memcpy(&d[i], p + h.tensors_off + (size_t)i * sizeof(pk_tensor), sizeof(pk_tensor));
        const pk_tensor *t = &d[i];
        if (!name_ok(t->name, PK_NAME))
            rc = fail(err, errlen, "tensor %u: the name is empty or not terminated", (unsigned)i);
        else if (t->type >= PK_NTYPES
                 || ((t->type == PK_I32 || t->type == PK_BF16) && strcmp(h.arch, "cohere-asr"))
                 || (t->type == PK_U32 && strcmp(h.arch, "qwen3-asr")))
            rc = fail(err, errlen, "tensor %s: type %u", t->name, (unsigned)t->type);
        else if (t->ndim < 1 || t->ndim > 2 || t->dims[0] == 0 || t->dims[1] == 0
                 || (t->ndim == 1 && t->dims[1] != 1))
            rc = fail(err, errlen, "tensor %s: shape %ux%u in %u dimensions", t->name,
                      (unsigned)t->dims[0], (unsigned)t->dims[1], (unsigned)t->ndim);
        else if (t->offset % PK_ALIGN || t->offset < h.data_off)
            rc = fail(err, errlen, "tensor %s: offset %llu is misaligned or inside the tables",
                      t->name, (unsigned long long)t->offset);
        else if (t->offset > n || t->bytes > n - t->offset)
            rc = fail(err, errlen, "tensor %s runs past the end of the file", t->name);
        /* both dims are u32, so their product times 4 fits a u64 */
        else if ((uint64_t)t->dims[0] * t->dims[1] * (t->type == PK_Q8 ? 1 : t->type == PK_BF16 ? 2 : 4)
                 != t->bytes)
            rc = fail(err, errlen, "tensor %s: %llu bytes for %ux%u", t->name,
                      (unsigned long long)t->bytes, (unsigned)t->dims[0], (unsigned)t->dims[1]);
        else if (t->reserved[0] || t->reserved[1])
            rc = fail(err, errlen, "tensor %s: reserved bytes are not zero", t->name);
    }
    /* names unique, and no two tensors share a byte: sorted by offset, each
     * ends at or before the next starts */
    for (uint32_t i = 0; i < h.n_tensors && !rc; i++) {
        uint32_t j = i;
        for (; j > 0 && d[order[j - 1]].offset > d[i].offset; j--) order[j] = order[j - 1];
        order[j] = i;
    }
    for (uint32_t i = 1; i < h.n_tensors && !rc; i++) {
        const pk_tensor *a = &d[order[i - 1]], *b = &d[order[i]];
        if (a->bytes > b->offset - a->offset)
            rc = fail(err, errlen, "tensors %s and %s overlap", a->name, b->name);
    }
    for (uint32_t i = 0; i < h.n_tensors && !rc; i++)
        for (uint32_t j = i + 1; j < h.n_tensors && !rc; j++)
            if (!strcmp(d[i].name, d[j].name))
                rc = fail(err, errlen, "tensor %s appears twice", d[i].name);
    free(d);
    free(order);
    return rc;
}

/* ---------------------------------------------------------------- bind --- */

typedef struct {
    const unsigned char *buf;
    pk_header h;
    uint8_t *used;                 /* a tensor bound, by descriptor */
    uint8_t pused[PK_MAX_PARAMS];  /* a param read, by its place in the table */
    char *err;
    size_t errlen;
} pk_file;

static const pk_param *param(pk_file *f, const char *key, pk_param *out) {
    for (uint32_t i = 0; i < f->h.n_params; i++) {
        memcpy(out, f->buf + f->h.params_off + (size_t)i * sizeof *out, sizeof *out);
        if (!strcmp(out->key, key)) {
            f->pused[i] = 1;
            return out;
        }
    }
    return NULL;
}

static int u32p(pk_file *f, const char *key, uint32_t lo, uint32_t hi, uint32_t *v) {
    pk_param q;
    if (!param(f, key, &q))
        return fail(f->err, f->errlen, "no param %s", key);
    if (q.kind != PK_PARAM_U32 || q.v.u < lo || q.v.u > hi)
        return fail(f->err, f->errlen, "param %s is not a whole number in [%u, %u]", key,
                    (unsigned)lo, (unsigned)hi);
    *v = q.v.u;
    return 0;
}

static int f32p(pk_file *f, const char *key, float lo, float hi, float *v) {
    pk_param q;
    if (!param(f, key, &q))
        return fail(f->err, f->errlen, "no param %s", key);
    if (q.kind != PK_PARAM_F32 || !(q.v.f >= lo && q.v.f <= hi))
        return fail(f->err, f->errlen, "param %s is not a number in [%g, %g]", key, lo, hi);
    *v = q.v.f;
    return 0;
}

/* A tensor's type as an error names it */
static const char *type_name(uint32_t type) {
    return type == PK_F32 ? "f32" : type == PK_Q8 ? "q8" : type == PK_I32 ? "i32" : type == PK_BF16 ? "bf16" : "u32";
}

static int find(pk_file *f, const char *name, pk_tensor *t) {
    for (uint32_t i = 0; i < f->h.n_tensors; i++) {
        memcpy(t, f->buf + f->h.tensors_off + (size_t)i * sizeof *t, sizeof *t);
        if (!strcmp(t->name, name)) {
            f->used[i] = 1;
            return 0;
        }
    }
    return fail(f->err, f->errlen, "no tensor %s", name);
}

/* The f32 tensor `name`, which must be d0 x d1 (d1 == 1: a vector) and
 * hold only finite values. */
static int f32t(pk_file *f, const char *name, uint32_t d0, uint32_t d1, const float **out) {
    pk_tensor t;
    if (find(f, name, &t))
        return -1;
    if (t.type != PK_F32 || t.dims[0] != d0 || t.dims[1] != d1 || t.ndim != (d1 == 1 ? 1u : 2u))
        return fail(f->err, f->errlen, "tensor %s is %s %ux%u; the model's is f32 %ux%u", name,
                    type_name(t.type), (unsigned)t.dims[0], (unsigned)t.dims[1],
                    (unsigned)d0, (unsigned)d1);
    const float *x = (const float *)(f->buf + t.offset);
    for (uint64_t k = 0; k < (uint64_t)d0 * d1; k++)
        if (!isfinite(x[k]))
            return fail(f->err, f->errlen, "tensor %s: element %llu is not finite",
                        name, (unsigned long long)k);
    *out = x;
    return 0;
}

/* The q8 matrix `name`, rows x cols, and its scales */
static int q8t(pk_file *f, const char *name, uint32_t rows, uint32_t cols, pk_q8 *out) {
    pk_tensor t;
    char sname[PK_NAME + 8];
    if (find(f, name, &t))
        return -1;
    if (t.type != PK_Q8 || t.ndim != 2 || t.dims[0] != rows || t.dims[1] != cols)
        return fail(f->err, f->errlen, "tensor %s is %s %ux%u; the model's is q8 %ux%u", name,
                    type_name(t.type), (unsigned)t.dims[0], (unsigned)t.dims[1],
                    (unsigned)rows, (unsigned)cols);
    if (rows % PK_QR || cols % 32 || cols / 32 > PK_MAX_BLOCKS)
        return fail(f->err, f->errlen, "tensor %s: a q8 matrix is 16 rows by 32 columns at a time, "
                    "and at most %d columns", name, 32 * PK_MAX_BLOCKS);
    snprintf(sname, sizeof sname, "%s.scale", name);
    if (f32t(f, sname, rows, 1, &out->s))
        return -1;
    out->q = (const int8_t *)(f->buf + t.offset);
    out->rows = rows;
    out->cols = cols;
    return 0;
}

/* The bf16 tensor `name`, rows x cols, which must hold only finite values:
 * a bfloat16 whose exponent bits are all ones is an infinity or a NaN */
static int bf16t(pk_file *f, const char *name, uint32_t rows, uint32_t cols, const uint16_t **out) {
    pk_tensor t;
    if (find(f, name, &t))
        return -1;
    if (t.type != PK_BF16 || t.ndim != 2 || t.dims[0] != rows || t.dims[1] != cols)
        return fail(f->err, f->errlen, "tensor %s is %s %ux%u; the model's is bf16 %ux%u", name,
                    type_name(t.type), (unsigned)t.dims[0], (unsigned)t.dims[1], (unsigned)rows,
                    (unsigned)cols);
    const uint16_t *x = (const uint16_t *)(f->buf + t.offset);
    for (uint64_t k = 0; k < (uint64_t)rows * cols; k++)
        if ((x[k] & 0x7F80) == 0x7F80)
            return fail(f->err, f->errlen, "tensor %s: element %llu is not finite", name,
                        (unsigned long long)k);
    *out = x;
    return 0;
}

/* A table of twiddles is something anyone can compute, so a file whose are
 * wrong is corrupt or was made for another FFT. The tolerance is far above
 * fp32 rounding and far below any real mistake. */
static int check_twiddles(pk_file *f, const char *what, const float *c, const float *s, uint32_t n) {
    const double pi = 3.14159265358979323846;
    for (uint32_t k = 0; k < n / 2; k++)
        if (fabs(c[k] - cos(2 * pi * k / n)) > 1e-6 || fabs(s[k] - sin(2 * pi * k / n)) > 1e-6)
            return fail(f->err, f->errlen, "%s: FFT twiddle %u is wrong", what, (unsigned)k);
    return 0;
}

/* These multiply a signed frame position before pk_sincosf reduces the
 * angle to an integer quadrant. NeMo's frequencies are in (0, 1], and that
 * bound keeps the reduction in range for every recording pk_asr_run accepts. */
static int check_pos_freq(pk_file *f, const float *x, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        if (!(x[i] > 0 && x[i] <= 1))
            return fail(f->err, f->errlen, "pos.freq: element %u is not in (0, 1]", (unsigned)i);
    return 0;
}

static void bitrev(uint16_t *rev, uint32_t m) {
    uint32_t bits = 0;
    while ((1u << bits) < m) bits++;
    for (uint32_t j = 0; j < m; j++) {
        uint32_t r = 0;
        for (uint32_t k = 0; k < bits; k++) r |= ((j >> k) & 1u) << (bits - 1 - k);
        rev[j] = (uint16_t)r;
    }
}

static int bind_vad(pk_file *f, pk_vadw *v) {
    const uint32_t B = PK_VAD_BINS;
    if (f32t(f, "vad.stft.window", PK_VAD_NFFT, 1, &v->window)
        || f32t(f, "vad.fft.cos", PK_VAD_NFFT / 2, 1, &v->fcos)
        || f32t(f, "vad.fft.sin", PK_VAD_NFFT / 2, 1, &v->fsin)
        || f32t(f, "vad.conv1.w", 3 * B, PK_VAD_C1, &v->w1)
        || f32t(f, "vad.conv1.b", PK_VAD_C1, 1, &v->b1)
        || f32t(f, "vad.conv2.w", 3 * PK_VAD_C1, PK_VAD_C2, &v->w2)
        || f32t(f, "vad.conv2.b", PK_VAD_C2, 1, &v->b2)
        || f32t(f, "vad.conv3.w", 3 * PK_VAD_C2, PK_VAD_C3, &v->w3)
        || f32t(f, "vad.conv3.b", PK_VAD_C3, 1, &v->b3)
        || f32t(f, "vad.conv4.w", 3 * PK_VAD_C3, PK_VAD_C4, &v->w4)
        || f32t(f, "vad.conv4.b", PK_VAD_C4, 1, &v->b4)
        || f32t(f, "vad.lstm.wx", PK_VAD_C4, PK_VAD_GATES, &v->wx)
        || f32t(f, "vad.lstm.wh", PK_VAD_HIDDEN, PK_VAD_GATES, &v->wh)
        || f32t(f, "vad.lstm.b", PK_VAD_GATES, 1, &v->bg)
        || f32t(f, "vad.head.w", PK_VAD_HIDDEN, 1, &v->hw)
        || f32t(f, "vad.head.b", 1, 1, &v->hb)
        || check_twiddles(f, "the VAD", v->fcos, v->fsin, PK_VAD_NFFT))
        return -1;
    const double pi = 3.14159265358979323846;
    for (uint32_t i = 0; i < PK_VAD_NFFT; i++)
        if (fabs(v->window[i] - (0.5 - 0.5 * cos(2 * pi * i / PK_VAD_NFFT))) > 1e-6)
            return fail(f->err, f->errlen, "the VAD's window is not Hann at %u", (unsigned)i);
    bitrev(v->rev, PK_VAD_NFFT / 2);
    v->fft.n = PK_VAD_NFFT;
    v->fft.window = v->window;
    v->fft.fcos = v->fcos;
    v->fft.fsin = v->fsin;
    v->fft.rev = v->rev;
    return 0;
}

/* The features' tables, each architecture's: the filterbank, the window
 * centred in n_fft as torch.stft pads a shorter one, and the FFT's
 * twiddles; then the filterbank's nonzero run in each band, which is all
 * the features read */
static int bind_mel(pk_file *f, pk_model *m) {
    const uint32_t N = m->n_fft, bins = N / 2 + 1;
    const float *wfile, *fc, *fs;
    if (f32t(f, "mel.fb", m->n_mels, bins, &m->mel_fb)
        || f32t(f, "mel.window", m->win_length, 1, &wfile)
        || f32t(f, "mel.fft.cos", N / 2, 1, &fc) || f32t(f, "mel.fft.sin", N / 2, 1, &fs)
        || check_twiddles(f, "the features", fc, fs, N))
        return -1;
    m->window = calloc(N, sizeof *m->window);
    m->rev = calloc(N / 2, sizeof *m->rev);
    m->mel_lo = calloc(m->n_mels, sizeof *m->mel_lo);
    m->mel_n = calloc(m->n_mels, sizeof *m->mel_n);
    if (!m->window || !m->rev || !m->mel_lo || !m->mel_n)
        return fail(f->err, f->errlen, "out of memory");
    memcpy(m->window + (N - m->win_length) / 2, wfile, m->win_length * sizeof(float));
    bitrev(m->rev, N / 2);
    m->fft.n = N;
    m->fft.window = m->window;
    m->fft.fcos = fc;
    m->fft.fsin = fs;
    m->fft.rev = m->rev;
    for (uint32_t b = 0; b < m->n_mels; b++) {
        const float *row = m->mel_fb + (size_t)b * bins;
        uint32_t lo = 0, hi = bins;
        while (lo < bins && row[lo] == 0) lo++;
        while (hi > lo && row[hi - 1] == 0) hi--;
        m->mel_lo[b] = lo;
        m->mel_n[b] = hi - lo;
    }
    return 0;
}

static int bind_params(pk_file *f, pk_model *m) {
    char key[16];
    if (u32p(f, "sample_rate", 16000, 16000, &m->sample_rate)
        || u32p(f, "n_fft", 64, 4096, &m->n_fft)
        || u32p(f, "win_length", 1, m->n_fft, &m->win_length)
        || u32p(f, "hop_length", 1, 4096, &m->hop)
        || u32p(f, "n_mels", 8, 1024, &m->n_mels)
        || f32p(f, "preemph", 0, 1, &m->preemph)
        || f32p(f, "log_guard", PK_EPS_MIN, 1, &m->log_guard)
        || f32p(f, "norm_eps", PK_EPS_MIN, 1, &m->norm_eps)
        || u32p(f, "n_layers", 1, 256, &m->n_layers)
        || u32p(f, "d_model", 32, 16384, &m->d_model)
        || u32p(f, "n_heads", 1, 256, &m->n_heads)
        || u32p(f, "ff_dim", 32, 65536, &m->ff_dim)
        || u32p(f, "conv_kernel", 1, 63, &m->conv_kernel)
        || u32p(f, "sub_channels", 32, 4096, &m->sub_channels)
        || f32p(f, "ln_eps", PK_EPS_MIN, 1, &m->ln_eps)
        || u32p(f, "vocab", 1, PK_MAX_PIECES, &m->vocab)
        || u32p(f, "pred_hidden", 32, 16384, &m->pred_hidden)
        || u32p(f, "pred_layers", 1, 16, &m->pred_layers)
        || u32p(f, "joint_hidden", 32, 16384, &m->joint_hidden)
        || u32p(f, "n_durations", 1, PK_MAX_DUR, &m->n_dur)
        || u32p(f, "max_symbols", 1, 1000, &m->max_symbols))
        return -1;
    for (uint32_t i = 0; i < m->n_dur; i++) {
        snprintf(key, sizeof key, "dur%u", (unsigned)i);
        if (u32p(f, key, 0, 1000, &m->dur[i]))
            return -1;
    }
    /* the shapes the kernels take: 16-row panels, 32-input blocks, and
     * heads that are whole panels for the attention's float products */
    uint32_t dk = m->n_heads ? m->d_model / m->n_heads : 0;
    if ((m->n_fft & (m->n_fft - 1)) || m->n_mels % 8 || m->d_model % 32 || m->ff_dim % 32
        || m->sub_channels % 32 || m->pred_hidden % 32 || m->joint_hidden % 32
        || m->d_model % m->n_heads || dk % 16 || m->conv_kernel % 2 == 0)
        return fail(f->err, f->errlen, "the model's shapes are not ones libpiquito's kernels take");
    m->blank = m->vocab;
    m->n_out = m->vocab + 1 + m->n_dur;
    m->n_out_pad = (m->n_out + 15) & ~15u;
    return 0;
}

static int bind_layer(pk_file *f, pk_model *m, uint32_t i, pk_layer *L) {
    const uint32_t D = m->d_model, F = m->ff_dim;
    char n[PK_NAME];
#define NM(s) (snprintf(n, sizeof n, "l%u." s, (unsigned)i), n)
    return f32t(f, NM("ff1.norm.w"), D, 1, &L->ff1_nw) || f32t(f, NM("ff1.norm.b"), D, 1, &L->ff1_nb)
        || q8t(f, NM("ff1.up"), F, D, &L->ff1_up) || q8t(f, NM("ff1.down"), D, F, &L->ff1_down)
        || f32t(f, NM("att.norm.w"), D, 1, &L->att_nw) || f32t(f, NM("att.norm.b"), D, 1, &L->att_nb)
        || q8t(f, NM("att.q"), D, D, &L->q) || q8t(f, NM("att.k"), D, D, &L->k)
        || q8t(f, NM("att.v"), D, D, &L->v) || q8t(f, NM("att.pos"), D, D, &L->pos)
        || q8t(f, NM("att.o"), D, D, &L->o)
        || f32t(f, NM("att.bias_u"), D, 1, &L->bias_u) || f32t(f, NM("att.bias_v"), D, 1, &L->bias_v)
        || f32t(f, NM("conv.norm.w"), D, 1, &L->conv_nw) || f32t(f, NM("conv.norm.b"), D, 1, &L->conv_nb)
        || q8t(f, NM("conv.pw1"), 2 * D, D, &L->pw1)
        || f32t(f, NM("conv.dw"), D, m->conv_kernel, &L->dw) || f32t(f, NM("conv.dw_b"), D, 1, &L->dw_b)
        || q8t(f, NM("conv.pw2"), D, D, &L->pw2)
        || f32t(f, NM("ff2.norm.w"), D, 1, &L->ff2_nw) || f32t(f, NM("ff2.norm.b"), D, 1, &L->ff2_nb)
        || q8t(f, NM("ff2.up"), F, D, &L->ff2_up) || q8t(f, NM("ff2.down"), D, F, &L->ff2_down)
        || f32t(f, NM("out.norm.w"), D, 1, &L->out_nw) || f32t(f, NM("out.norm.b"), D, 1, &L->out_nb);
#undef NM
}

static int all_used(pk_file *f);
static int bind_tail(pk_file *f, pk_model *m);

/* A slim file (piquito-tools slim): the model with its encoder's tensors
 * left out - Parakeet's subsampling and layers, 612 MB of a v2 file's 624;
 * Cohere's the same; GigaAM's frontend, stacks and layers but for the
 * language's weights - for an encoder that brings its own weights: a Core
 * ML model's (tools/ane/), given to a transcriber with pk_asr_use_ane, or
 * the NPU's graph compiled ahead of time, read from pk_asr_use_qnn's cache.
 * The param's name is the Neural Engine's, whose encoder came first; the
 * file is the same for both. Each binder then binds none of the encoder's
 * tensors, and one that holds any of them anyway is refused by all_used,
 * as holding what is not the model's. A build with neither accelerator
 * runs no slim file, and says so by name, where otherwise the first
 * encoder tensor it lacks would be all it said. 0, or -1 with why. */
static int bind_slim(pk_file *f, pk_model *m) {
    pk_param q;
    if (!param(f, "encoder_coreml", &q))
        return 0;
#if defined(PK_ANE) || defined(PK_QNN)
    if (q.kind != PK_PARAM_U32 || q.v.u != 1)
        return fail(f->err, f->errlen, "param encoder_coreml is not 1");
    m->encoder_coreml = 1;
    return 0;
#else
    (void)m;
    return fail(f->err, f->errlen,
                "a slim model file, whose encoder is an NPU's: it loads in a build with ANE=1 or QNN=1");
#endif
}

/* A recognizer's file, "parakeet-tdt" */
static int bind_tdt(pk_file *f, pk_model *m) {
    if (bind_params(f, m) || bind_slim(f, m))
        return -1;
    const uint32_t C = m->sub_channels, D = m->d_model, P = m->pred_hidden, J = m->joint_hidden;
    if (bind_mel(f, m) || f32t(f, "pos.freq", D / 2, 1, &m->pos_freq)
        || check_pos_freq(f, m->pos_freq, D / 2))
        return -1;
    if (!m->encoder_coreml
        && (f32t(f, "sub.conv0.w", C, 9, &m->conv0_w) || f32t(f, "sub.conv0.b", C, 1, &m->conv0_b)
            || f32t(f, "sub.dw1.w", C, 9, &m->dw1_w) || f32t(f, "sub.dw1.b", C, 1, &m->dw1_b)
            || q8t(f, "sub.pw1.w", C, C, &m->sub_pw1) || f32t(f, "sub.pw1.b", C, 1, &m->pw1_b)
            || f32t(f, "sub.dw2.w", C, 9, &m->dw2_w) || f32t(f, "sub.dw2.b", C, 1, &m->dw2_b)
            || q8t(f, "sub.pw2.w", C, C, &m->sub_pw2) || f32t(f, "sub.pw2.b", C, 1, &m->pw2_b)
            || q8t(f, "sub.out.w", D, C * (m->n_mels / 8), &m->sub_out)
            || f32t(f, "sub.out.b", D, 1, &m->out_b)))
        return -1;

    m->layers = m->encoder_coreml ? NULL : calloc(m->n_layers, sizeof *m->layers);
    m->lstm = calloc(m->pred_layers, sizeof *m->lstm);
    if ((!m->layers && !m->encoder_coreml) || !m->lstm)
        return fail(f->err, f->errlen, "out of memory");

    for (uint32_t i = 0; i < m->n_layers && !m->encoder_coreml; i++)
        if (bind_layer(f, m, i, &m->layers[i]))
            return -1;

    char n[PK_NAME];
    if (f32t(f, "dec.embed", m->vocab + 1, P, &m->embed))
        return -1;
    for (uint32_t i = 0; i < m->pred_layers; i++) {
        snprintf(n, sizeof n, "dec.l%u.wx", (unsigned)i);
        if (q8t(f, n, 4 * P, P, &m->lstm[i].wx))
            return -1;
        snprintf(n, sizeof n, "dec.l%u.wh", (unsigned)i);
        if (q8t(f, n, 4 * P, P, &m->lstm[i].wh))
            return -1;
        snprintf(n, sizeof n, "dec.l%u.b", (unsigned)i);
        if (f32t(f, n, 4 * P, 1, &m->lstm[i].b))
            return -1;
    }
    if (q8t(f, "joint.enc.w", J, D, &m->jenc) || f32t(f, "joint.enc.b", J, 1, &m->jenc_b)
        || q8t(f, "joint.pred.w", J, P, &m->jpred) || f32t(f, "joint.pred.b", J, 1, &m->jpred_b)
        || q8t(f, "joint.out.w", m->n_out_pad, J, &m->jout)
        || f32t(f, "joint.out.b", m->n_out_pad, 1, &m->jout_b))
        return -1;
    if (bind_vad(f, &m->vad))
        return -1;

    return bind_tail(f, m);
}

/* What every architecture ends with: the vocabulary, the metadata, and the
 * refusal of anything not bound. */
static int bind_tail(pk_file *f, pk_model *m) {
    /* the vocabulary, validated already */
    const unsigned char *v = f->buf + f->h.vocab_off;
    m->n_pieces = rd32(v);
    if (!m->qwen && m->n_pieces != m->vocab)
        return fail(f->err, f->errlen, "%u pieces for a vocabulary of %u",
                    (unsigned)m->n_pieces, (unsigned)m->vocab);
    m->piece_off = (const uint32_t *)(v + 4);
    m->piece_type = v + 4 + 4 * ((size_t)m->n_pieces + 1);
    m->piece_text = (const char *)m->piece_type + m->n_pieces;
    m->punct_len = rd32((const unsigned char *)m->piece_text + m->piece_off[m->n_pieces]);
    m->punct = m->piece_text + m->piece_off[m->n_pieces] + 4;
    m->meta = (const char *)f->buf + f->h.meta_off;
    m->meta_size = (size_t)f->h.meta_size;
    memcpy(m->name, f->h.name, sizeof m->name);

    return all_used(f);
}

/* Anything the binder did not ask for is refused, not ignored: a param
 * or a tensor this build does not know is a file made for something it
 * does not implement, and would otherwise run as a different model. */
static int all_used(pk_file *f) {
    for (uint32_t i = 0; i < f->h.n_params; i++)
        if (!f->pused[i]) {
            pk_param q;
            memcpy(&q, f->buf + f->h.params_off + (size_t)i * sizeof q, sizeof q);
            return fail(f->err, f->errlen, "param %s is not one this model has", q.key);
        }
    for (uint32_t i = 0; i < f->h.n_tensors; i++)
        if (!f->used[i]) {
            pk_tensor t;
            memcpy(&t, f->buf + f->h.tensors_off + (size_t)i * sizeof t, sizeof t);
            return fail(f->err, f->errlen, "tensor %s is not part of the model", t.name);
        }
    return 0;
}

/* The rotary positions' frequencies are the file's so that the engine
 * takes no power (tools/piquito_tools/diarconvert.py), and each must be the
 * float that theta^(-2i/dk) rounds to, within 2 ulp for the power's
 * rounding: anything else is a corrupt file, or one made for other
 * positions. They are in (0, 1], which keeps a step's angles, position
 * times frequency, under its 7168 frames (the params' ranges), inside the
 * [-8192, 8192] pk_sincosf is checked exact over (core/vmath.h). */
static int check_rope(pk_file *f, const float *x, uint32_t n, float theta) {
    for (uint32_t i = 0; i < n; i++) {
        const float want = (float)pow((double)theta, -(double)i / n);
        const float ulp = nextafterf(want, 2.0f) - want;
        if (!(x[i] > 0 && x[i] <= 1) || fabsf(x[i] - want) > 2 * ulp)
            return fail(f->err, f->errlen, "rope.freq: element %u is not theta^(-%u/%u)", (unsigned)i,
                        (unsigned)i, (unsigned)n);
    }
    return 0;
}

static int bind_tlayer(pk_file *f, pk_model *m, uint32_t i, pk_tlayer *L) {
    const uint32_t D = m->d_model, F = m->ff_dim;
    char n[PK_NAME];
#define NM(s) (snprintf(n, sizeof n, "l%u." s, (unsigned)i), n)
    return f32t(f, NM("att.norm.w"), D, 1, &L->att_nw) || f32t(f, NM("att.norm.b"), D, 1, &L->att_nb)
        || q8t(f, NM("att.q"), D, D, &L->q) || q8t(f, NM("att.k"), D, D, &L->k)
        || q8t(f, NM("att.v"), D, D, &L->v) || q8t(f, NM("att.o"), D, D, &L->o)
        || f32t(f, NM("att.o.b"), D, 1, &L->o_b)
        || f32t(f, NM("ff.norm.w"), D, 1, &L->ff_nw) || f32t(f, NM("ff.norm.b"), D, 1, &L->ff_nb)
        || q8t(f, NM("ff.up"), F, D, &L->up) || f32t(f, NM("ff.up.b"), F, 1, &L->up_b)
        || q8t(f, NM("ff.down"), D, F, &L->down) || f32t(f, NM("ff.down.b"), D, 1, &L->down_b);
#undef NM
}

/* A diarizer's file, "sortformer": Nemotron 3 Diarization's network and
 * its speaker cache's numbers (core/pkf.h; core/diar.c runs them). The
 * cache's sizes bound a step's frames, cache + FIFO + a chunk and its
 * context, which bound the diarizer's working memory: at most 8192
 * frames here, 684 in Nemotron 3's 30.4 s configuration. */
static int bind_sortformer(pk_file *f, pk_model *m) {
    pk_diarw *w = &m->dw;
    m->diar = 1;
    if (u32p(f, "sample_rate", 16000, 16000, &m->sample_rate)
        || u32p(f, "n_fft", 64, 4096, &m->n_fft)
        || u32p(f, "win_length", 1, m->n_fft, &m->win_length)
        || u32p(f, "hop_length", 1, 4096, &m->hop)
        || u32p(f, "n_mels", 8, 1024, &m->n_mels)
        || f32p(f, "preemph", 0, 1, &m->preemph)
        || f32p(f, "log_guard", PK_EPS_MIN, 1, &m->log_guard)
        || u32p(f, "n_layers", 1, 256, &m->n_layers)
        || u32p(f, "d_model", 32, 16384, &m->d_model)
        || u32p(f, "n_heads", 1, 256, &m->n_heads)
        || u32p(f, "ff_dim", 32, 65536, &m->ff_dim)
        || f32p(f, "ln_eps", PK_EPS_MIN, 1, &m->ln_eps)
        || f32p(f, "rope_theta", 2, 1e9f, &w->rope_theta)
        || u32p(f, "stack", 1, 64, &w->stack)
        || u32p(f, "proj_dim", 32, 16384, &w->proj_dim)
        || u32p(f, "upsample", 1, 64, &w->upsample)
        || u32p(f, "n_spk", 1, PK_MAX_SPK, &w->n_spk)
        || u32p(f, "chunk_len", 1, 2048, &w->chunk_len)
        || u32p(f, "chunk_left", 0, 512, &w->chunk_left)
        || u32p(f, "chunk_right", 0, 512, &w->chunk_right)
        || u32p(f, "fifo_len", 0, 2048, &w->fifo_len)
        || u32p(f, "cache_len", 1, 2048, &w->cache_len)
        || u32p(f, "update_period", 1, 4096, &w->update_period)
        || u32p(f, "sil_frames", 0, 64, &w->sil_frames)
        || f32p(f, "score_threshold", 1e-6f, 1, &w->score_threshold)
        || f32p(f, "boost_latest", 0, 100, &w->boost_latest)
        || f32p(f, "strong_boost", 0, 100, &w->strong_boost)
        || f32p(f, "weak_boost", 0, 100, &w->weak_boost)
        || f32p(f, "min_pos_scores", 0, 1, &w->min_pos_scores))
        return -1;
    const uint32_t D = m->d_model, F = m->ff_dim, H = m->n_heads, P = w->proj_dim;
    const uint32_t dk = D % H ? 0 : D / H, S16 = (w->n_spk + 15) & ~15u;
    /* the shapes the kernels take, as a recognizer's: 16-row panels and
     * 32-input blocks, and heads that are whole blocks, a head's
     * dimensions being the input of its scores' int8 product (core/diar.c,
     * keys_tile) and in pairs for the rotation; and a cache that holds
     * each speaker's silence frames and a frame of its own */
    if ((m->n_fft & (m->n_fft - 1)) || D % 32 || F % 32 || P % 32 || !dk || dk % 32
        || (w->stack * m->n_mels) % 32)
        return fail(f->err, f->errlen, "the model's shapes are not ones libpiquito's kernels take");
    /* a row of probabilities is a whole number of samples */
    if ((m->hop * w->stack) % w->upsample)
        return fail(f->err, f->errlen, "an upsampling of %u that does not divide %u samples",
                    (unsigned)w->upsample, (unsigned)(m->hop * w->stack));
    if (w->cache_len < w->n_spk * (w->sil_frames + 1))
        return fail(f->err, f->errlen, "a speaker cache of %u frames for %u speakers and %u silence frames each",
                    (unsigned)w->cache_len, (unsigned)w->n_spk, (unsigned)w->sil_frames);
    if (bind_mel(f, m) || f32t(f, "rope.freq", dk / 2, 1, &w->rope_freq)
        || check_rope(f, w->rope_freq, dk / 2, w->rope_theta)
        || q8t(f, "stack", D, w->stack * m->n_mels, &w->stack_w)
        || f32t(f, "embed_norm.w", D, 1, &w->embed_nw) || f32t(f, "embed_norm.b", D, 1, &w->embed_nb))
        return -1;
    if (!(w->layers = calloc(m->n_layers, sizeof *w->layers)))
        return fail(f->err, f->errlen, "out of memory");
    for (uint32_t i = 0; i < m->n_layers; i++)
        if (bind_tlayer(f, m, i, &w->layers[i]))
            return -1;
    if (f32t(f, "final_norm.w", D, 1, &w->final_nw) || f32t(f, "final_norm.b", D, 1, &w->final_nb)
        || q8t(f, "proj", P, D, &w->proj) || f32t(f, "proj.b", P, 1, &w->proj_b)
        || q8t(f, "up", w->upsample * P, 3 * P, &w->up) || f32t(f, "up.b", w->upsample * P, 1, &w->up_b)
        || q8t(f, "head.hidden", P, P, &w->head_hidden) || f32t(f, "head.hidden.b", P, 1, &w->head_hidden_b)
        || q8t(f, "head.out", S16, P, &w->head_out) || f32t(f, "head.out.b", S16, 1, &w->head_out_b)
        || f32t(f, "sil", D, 1, &w->sil))
        return -1;
    memcpy(m->name, f->h.name, sizeof m->name);
    m->meta = (const char *)f->buf + f->h.meta_off;
    m->meta_size = (size_t)f->h.meta_size;
    return all_used(f);
}

/* ------------------------------------------------ the speaker embedder --- */

/* ReDimNet2's file holds the checkpoint's tensors as they are, a kernel
 * float32 or q8 (tools/piquito_tools/redimnet2.py): every weight here is
 * read into float32 of the load's own, the q8 ones expanded to
 * int8 x scale, which is the arithmetic the research that chose the model
 * measured (core/embed.c). So the embedder's memory is its weights in
 * float32, 15.7 MB for B2, besides the file. */

/* bytes the load allocates for the model, zeroed, freed with it */
static void *emb_alloc(pk_file *f, pk_embw *e, size_t n) {
    if (e->n_mem == e->cap_mem) {
        size_t cap = e->cap_mem ? 2 * e->cap_mem : 256;
        void **mem = realloc(e->mem, cap * sizeof *mem);
        if (!mem)
            return fail(f->err, f->errlen, "out of memory"), NULL;
        e->mem = mem;
        e->cap_mem = cap;
    }
    void *p = calloc(n ? n : 1, 1);
    if (!p)
        return fail(f->err, f->errlen, "out of memory"), NULL;
    return e->mem[e->n_mem++] = p;
}

static float *emb_floats(pk_file *f, pk_embw *e, size_t n) {
    return emb_alloc(f, e, n * sizeof(float));
}

/* The tensor `name`, rows x cols, into dst row-major: f32 of that shape (a
 * vector when cols is 1), or q8 padded to 16 rows and 32 columns, which is
 * expanded, element (r, k) q(r, k) * scale[r] as core/pkf.h has it, and
 * the padding left. Only finite values: f32t's check, and the scales'. */
static int emb_get(pk_file *f, const char *name, uint32_t rows, uint32_t cols, float *dst) {
    pk_tensor t;
    if (find(f, name, &t))
        return -1;
    if (t.type == PK_F32) {
        /* [n][1] is a vector as [n] is: PyTorch's shape, flattened */
        if (t.dims[0] != rows || t.dims[1] != cols || (cols > 1 && t.ndim != 2))
            return fail(f->err, f->errlen, "tensor %s is %ux%u; the model's is %ux%u", name,
                        (unsigned)t.dims[0], (unsigned)t.dims[1], (unsigned)rows, (unsigned)cols);
        const float *x = (const float *)(f->buf + t.offset);
        for (uint64_t k = 0; k < (uint64_t)rows * cols; k++)
            if (!isfinite(x[k]))
                return fail(f->err, f->errlen, "tensor %s: element %llu is not finite", name,
                            (unsigned long long)k);
        memcpy(dst, x, (size_t)rows * cols * sizeof(float));
        return 0;
    }
    const uint32_t r16 = (rows + 15) & ~15u, c32 = (cols + 31) & ~31u;
    pk_q8 q;
    if (q8t(f, name, r16, c32, &q))
        return -1;
    for (uint32_t r = 0; r < rows; r++)
        for (uint32_t k = 0; k < cols; k++) {
            const size_t at = ((size_t)(r / 16) * (c32 / 4) + k / 4) * 64 + (r % 16) * 4 + k % 4;
            dst[(size_t)r * cols + k] = (float)q.q[at] * q.s[r];
        }
    return 0;
}

/* emb_get into an array of the load's */
static float *emb_tensor(pk_file *f, pk_embw *e, const char *name, uint32_t rows, uint32_t cols) {
    float *x = emb_floats(f, e, (size_t)rows * cols);
    return x && !emb_get(f, name, rows, cols, x) ? x : NULL;
}

/* A BatchNorm's affine at inference, as torch computes it (aten's
 * batch_norm_cpu_collect_linear_and_constant_terms): a = w / sqrt(var +
 * eps), b = bias - mean a, from name.w, .b, .mean and .var. eps is the
 * module's, a constant of ReDimNet2's code: 1e-5, torch's default, but for
 * the stages' projections' 1e-6. */
static int emb_bn(pk_file *f, pk_embw *e, const char *name, uint32_t n, float eps, float **a, float **b) {
    char k[PK_NAME + 8];
    float *w, *bias, *mean, *var;
#define BN_PART(x, s) (snprintf(k, sizeof k, "%s." s, name), x = emb_tensor(f, e, k, n, 1))
    if (!BN_PART(w, "w") || !BN_PART(bias, "b") || !BN_PART(mean, "mean") || !BN_PART(var, "var"))
        return -1;
#undef BN_PART
    for (uint32_t i = 0; i < n; i++) {
        const float invstd = 1.0f / sqrtf(var[i] + eps);
        w[i] = invstd * w[i];
        bias[i] = bias[i] - mean[i] * w[i];
        if (!isfinite(w[i]) || !isfinite(bias[i]))
            return fail(f->err, f->errlen, "%s: channel %u's variance is not one", name, (unsigned)i);
    }
    *a = w;
    *b = bias;
    return 0;
}

/* m [rows][n] row-major, and its bias (or none), into l's panels; with a
 * and sh, the BatchNorm after it folded in: row r times a[r], its bias
 * a[r] bias[r] + sh[r] */
static int emb_pack(pk_file *f, pk_embw *e, pk_lin *l, const float *m, uint32_t rows, uint32_t n,
                    const float *bias, const float *a, const float *sh) {
    l->rows = rows;
    l->rows16 = (rows + 15) & ~15u;
    l->n = n;
    if (!(l->w = emb_floats(f, e, (size_t)l->rows16 * n)) || !(l->b = emb_floats(f, e, l->rows16)))
        return -1;
    for (uint32_t r = 0; r < rows; r++) {
        float *col = l->w + (size_t)(r / 16) * n * 16 + r % 16;
        for (uint32_t k = 0; k < n; k++) col[(size_t)16 * k] = a ? a[r] * m[(size_t)r * n + k] : m[(size_t)r * n + k];
        const float b0 = bias ? bias[r] : 0.0f;
        l->b[r] = a ? a[r] * b0 + sh[r] : b0;
    }
    return 0;
}

/* A 1x1 convolution or a linear layer, name.w [rows][n] and name.b */
static int emb_lin(pk_file *f, pk_embw *e, pk_lin *l, const char *name, uint32_t rows, uint32_t n,
                   const float *a, const float *sh) {
    char k[PK_NAME + 8];
    float *w, *b;
    snprintf(k, sizeof k, "%s.w", name);
    if (!(w = emb_tensor(f, e, k, rows, n)))
        return -1;
    snprintf(k, sizeof k, "%s.b", name);
    if (!(b = emb_tensor(f, e, k, rows, 1)))
        return -1;
    return emb_pack(f, e, l, w, rows, n, b, a, sh);
}

/* name [n][CF], softmaxed over n for each channel as torch's F.softmax:
 * exp(x - max) / sum */
static float *emb_mix(pk_file *f, pk_embw *e, const char *name, uint32_t n) {
    const uint32_t CF = e->CF;
    float *w = emb_tensor(f, e, name, n, CF);
    if (!w)
        return NULL;
    for (uint32_t c = 0; c < CF; c++) {
        float mx = -INFINITY, s = 0;
        for (uint32_t i = 0; i < n; i++) mx = fmaxf(mx, w[(size_t)i * CF + c]);
        for (uint32_t i = 0; i < n; i++) s += w[(size_t)i * CF + c] = pk_expf(w[(size_t)i * CF + c] - mx);
        for (uint32_t i = 0; i < n; i++) w[(size_t)i * CF + c] = w[(size_t)i * CF + c] / s;
    }
    return w;
}

/* A stage's 2-D residual block j */
static int emb_block(pk_file *f, pk_embw *e, uint32_t i, uint32_t j, pk_eblock *B, uint32_t c) {
    char k[PK_NAME];
    float *a, *sh;
#define NM(s) (snprintf(k, sizeof k, "s%u.b%u." s, (unsigned)i, (unsigned)j), k)
    if (!(B->dw1 = emb_tensor(f, e, NM("dw1"), c, 9)) || !(B->dw2 = emb_tensor(f, e, NM("dw2"), c, 9))
        || emb_lin(f, e, &B->pw1, NM("pw1"), c, c, NULL, NULL)
        || emb_bn(f, e, NM("bn1"), c, 1e-5f, &B->bn1_a, &B->bn1_b)
        || emb_bn(f, e, NM("bn2"), c, 1e-5f, &a, &sh)
        || emb_lin(f, e, &B->pw2, NM("pw2"), c, c, a, sh))
        return -1;
#undef NM
    return 0;
}

/* A stage's time context block */
static int emb_tcm(pk_file *f, pk_embw *e, uint32_t i, pk_etcm *t) {
    static const uint32_t taps[PK_EMB_CNX] = { 7, 19, 31, 59 };   /* 'conv+att' */
    const uint32_t hC = t->hC, CF = e->CF;
    char k[PK_NAME];
    float *a, *sh;
#define NM(...) (snprintf(k, sizeof k, "s%u.t." __VA_ARGS__), k)
    if (emb_lin(f, e, &t->red, NM("red", (unsigned)i), hC, CF, NULL, NULL)
        || !(t->red_lnw = emb_tensor(f, e, NM("red.ln.w", (unsigned)i), hC, 1))
        || !(t->red_lnb = emb_tensor(f, e, NM("red.ln.b", (unsigned)i), hC, 1)))
        return -1;
    for (uint32_t c = 0; c < PK_EMB_CNX; c++) {
        pk_ecnx *x = &t->cnx[c];
        x->k = taps[c];
        if (!(x->dw = emb_tensor(f, e, NM("c%u.dw.w", (unsigned)i, (unsigned)c), hC, x->k))
            || !(x->dw_b = emb_tensor(f, e, NM("c%u.dw.b", (unsigned)i, (unsigned)c), hC, 1))
            || emb_bn(f, e, NM("c%u.bn", (unsigned)i, (unsigned)c), hC, 1e-5f, &a, &sh)
            || emb_lin(f, e, &x->pw, NM("c%u.pw", (unsigned)i, (unsigned)c), hC, hC, NULL, NULL))
            return -1;
        for (uint32_t ch = 0; ch < hC; ch++) {      /* BN(conv + b) = (a w) conv + (a b + sh) */
            for (uint32_t j = 0; j < x->k; j++) x->dw[(size_t)ch * x->k + j] = a[ch] * x->dw[(size_t)ch * x->k + j];
            x->dw_b[ch] = a[ch] * x->dw_b[ch] + sh[ch];
        }
    }
    if (emb_lin(f, e, &t->q, NM("att.q", (unsigned)i), hC, hC, NULL, NULL)
        || emb_lin(f, e, &t->k, NM("att.k", (unsigned)i), hC, hC, NULL, NULL)
        || emb_lin(f, e, &t->v, NM("att.v", (unsigned)i), hC, hC, NULL, NULL)
        || emb_lin(f, e, &t->o, NM("att.o", (unsigned)i), hC, hC, NULL, NULL)
        || !(t->ln1w = emb_tensor(f, e, NM("ln1.w", (unsigned)i), hC, 1))
        || !(t->ln1b = emb_tensor(f, e, NM("ln1.b", (unsigned)i), hC, 1))
        || emb_lin(f, e, &t->up, NM("up", (unsigned)i), hC, hC, NULL, NULL)
        || emb_lin(f, e, &t->down, NM("down", (unsigned)i), hC, hC, NULL, NULL)
        || !(t->ln2w = emb_tensor(f, e, NM("ln2.w", (unsigned)i), hC, 1))
        || !(t->ln2b = emb_tensor(f, e, NM("ln2.b", (unsigned)i), hC, 1))
        || emb_lin(f, e, &t->exp, NM("exp", (unsigned)i), CF, hC, NULL, NULL))
        return -1;
#undef NM
    return 0;
}

/* A speaker embedder's file, "redimnet2" (core/pkf.h): the architecture's
 * numbers from the params, every shape derived from them, and the tensors
 * bound to those shapes. The ranges keep every size below in 32 bits and
 * a model's weights under a few hundred MB: ReDimNet2's B6 is 12.3M. */
static int bind_redimnet2(pk_file *f, pk_model *m) {
    pk_embw *e = &m->ew;
    uint32_t u[3];
    m->embedder = 1;
    if (u32p(f, "sample_rate", 16000, 16000, &m->sample_rate)
        || u32p(f, "n_fft", 16, 4096, &m->n_fft)
        || u32p(f, "win_length", 1, 4096, &e->win)
        || u32p(f, "hop_length", 1, 4096, &m->hop)
        || u32p(f, "n_mels", 1, 1024, &m->n_mels)
        || f32p(f, "feat_eps", PK_EPS_MIN, 1, &e->eps)
        || u32p(f, "norm_signal", 0, 1, &u[0]) || u32p(f, "preemph", 0, 1, &u[1])
        || u32p(f, "channels", 1, 1024, &e->C)
        || u32p(f, "n_stages", 1, PK_EMB_STAGES, &e->n_stages)
        || u32p(f, "pool_2d", 0, 1, &u[2])
        || u32p(f, "bottleneck", 1, 4096, &e->bottleneck)
        || u32p(f, "embed_dim", 1, 4096, &e->embed_dim))
        return -1;
    e->norm_signal = (int)u[0];
    e->preemph = (int)u[1];
    e->pool_2d = (int)u[2];
    m->win_length = e->win;
    e->bins = m->n_fft / 2;
    const uint32_t F = m->n_mels, C = e->C, CF = C * F;
    if (m->n_fft % 2 || CF > 65536)
        return fail(f->err, f->errlen, "an embedder of %u channels by %u bands, %u-point FFT",
                    (unsigned)C, (unsigned)F, (unsigned)m->n_fft);
    e->CF = CF;

    /* the stages' shapes: each multiplies the channels by its frequency
     * stride and divides the bands by it, so that c f is CF throughout */
    uint32_t c = C, fb = F, stt = 1;
    for (uint32_t i = 0; i < e->n_stages; i++) {
        pk_estage *S = &e->st[i];
        char k[PK_KEY];
        uint32_t red;
#define KEY(s) (snprintf(k, sizeof k, "s%u." s, (unsigned)i), k)
        if (u32p(f, KEY("sf"), 1, 16, &S->sf) || u32p(f, KEY("st"), 1, 16, &S->st)
            || u32p(f, KEY("blocks"), 0, 64, &S->blocks) || u32p(f, KEY("exp"), 1, 16, &S->exp)
            || u32p(f, KEY("red"), 0, CF, &red))
            return -1;
#undef KEY
        if (fb % S->sf || stt * S->st > 1024)
            return fail(f->err, f->errlen, "stage %u: strides %u and %u of %u bands", (unsigned)i,
                        (unsigned)S->sf, (unsigned)S->st, (unsigned)fb);
        S->c_in = c;
        S->f_in = fb;
        S->stt = stt *= S->st;
        c *= S->sf;
        fb /= S->sf;
        S->c = c;
        S->f = fb;
        S->cexp = c * S->exp;
        if (red) {
            const uint32_t hC = CF / red;
            if (hC < PK_EMB_HEADS || hC % PK_EMB_HEADS)
                return fail(f->err, f->errlen, "stage %u: %u channels in %d heads", (unsigned)i,
                            (unsigned)hC, PK_EMB_HEADS);
            if (!(S->t = emb_alloc(f, e, sizeof *S->t)))
                return -1;
            S->t->hC = hC;
        }
    }
    e->c_last = c;
    e->f_last = fb;
    e->time_stride = stt;

    /* the features: the pre-emphasis, the DFT's rows windowed (torch's
     * conv1d kernels, cos then sin), the mel filterbank */
    const uint32_t bins = e->bins, win = e->win;
    float *dft, *mel;
    if (e->preemph) {
        const float *p = NULL;       /* f32t's 0 has set it, which gcc 13.3 does not see (-Wmaybe-uninitialized) */
        if (f32t(f, "spec.preemph", 2, 1, &p))
            return -1;
        e->pre[0] = p[0];
        e->pre[1] = p[1];
    }
    if (!(dft = emb_floats(f, e, (size_t)2 * bins * win)) || emb_get(f, "spec.re", bins, win, dft)
        || emb_get(f, "spec.im", bins, win, dft + (size_t)bins * win)
        || emb_pack(f, e, &e->dft, dft, 2 * bins, win, NULL, NULL, NULL)
        || !(mel = emb_tensor(f, e, "spec.mel", F, bins))
        || emb_pack(f, e, &e->mel, mel, F, bins, NULL, NULL, NULL))
        return -1;

    /* the stem, a 3x3 convolution from one channel and a layer norm */
    if (!(e->stem_w = emb_tensor(f, e, "stem.w", C, 9)) || !(e->stem_b = emb_tensor(f, e, "stem.b", C, 1))
        || !(e->stem_lnw = emb_tensor(f, e, "stem.ln.w", C, 1))
        || !(e->stem_lnb = emb_tensor(f, e, "stem.ln.b", C, 1)))
        return -1;

    for (uint32_t i = 0; i < e->n_stages; i++) {
        pk_estage *S = &e->st[i];
        char k[PK_NAME];
        float *a, *sh;
#define NM(s) (snprintf(k, sizeof k, "s%u." s, (unsigned)i), k)
        if (!(S->mix = emb_mix(f, e, NM("mix"), i + 1))
            || !(S->down_w = emb_tensor(f, e, NM("down.w"), S->cexp, S->sf * S->stt))
            || !(S->down_b = emb_tensor(f, e, NM("down.b"), S->cexp, 1)))
            return -1;
        if (S->blocks && !(S->b = emb_alloc(f, e, (size_t)S->blocks * sizeof *S->b)))
            return -1;
        for (uint32_t j = 0; j < S->blocks; j++)
            if (emb_block(f, e, i, j, &S->b[j], S->cexp))
                return -1;
        if (S->exp != 1
            && (emb_bn(f, e, NM("proj.bn"), S->c, 1e-6f, &a, &sh)
                || emb_lin(f, e, &S->proj, NM("proj"), S->c, S->cexp, a, sh)))
            return -1;
#undef NM
        if (S->t && emb_tcm(f, e, i, S->t))
            return -1;
    }

    /* the head: the stages' mix, the attentive statistics pooling (its
     * first layer's columns on the frames apart from those on their
     * statistics, which are the same for every frame), a BatchNorm and
     * the embedding's linear layer */
    const uint32_t B = e->bottleneck, E = e->embed_dim;
    float *l1, *l1b, *xs, *ms;
    if (!(e->fin_mix = emb_mix(f, e, "fin.mix", e->n_stages + 1))
        || !(l1 = emb_tensor(f, e, "pool.l1.w", B, 3 * CF)) || !(l1b = emb_tensor(f, e, "pool.l1.b", B, 1))
        || !(xs = emb_floats(f, e, (size_t)B * CF)) || !(ms = emb_floats(f, e, (size_t)B * 2 * CF)))
        return -1;
    for (uint32_t r = 0; r < B; r++) {
        memcpy(xs + (size_t)r * CF, l1 + (size_t)r * 3 * CF, CF * sizeof(float));
        memcpy(ms + (size_t)r * 2 * CF, l1 + (size_t)r * 3 * CF + CF, 2 * CF * sizeof(float));
    }
    if (emb_pack(f, e, &e->l1x, xs, B, CF, NULL, NULL, NULL) || emb_pack(f, e, &e->l1s, ms, B, 2 * CF, l1b, NULL, NULL)
        || emb_lin(f, e, &e->l2, "pool.l2", CF, B, NULL, NULL)
        || emb_bn(f, e, "head.bn", 2 * CF, 1e-5f, &e->hbn_a, &e->hbn_b)
        || emb_lin(f, e, &e->head, "head", E, 2 * CF, NULL, NULL))
        return -1;
    memcpy(m->name, f->h.name, sizeof m->name);
    m->meta = (const char *)f->buf + f->h.meta_off;
    m->meta_size = (size_t)f->h.meta_size;
    return all_used(f);
}

/* ------------------------------------------------- Cohere Transcribe 2 --- */

/* The type of the file's tensor `name`, leaving it unbound, or -1: none */
static int type_of(pk_file *f, const char *name) {
    pk_tensor t;
    for (uint32_t i = 0; i < f->h.n_tensors; i++) {
        memcpy(&t, f->buf + f->h.tensors_off + (size_t)i * sizeof t, sizeof t);
        if (!strcmp(t.name, name))
            return (int)t.type;
    }
    return -1;
}

/* The matrix `name`, rows x cols, as the file holds it: q8, q8 with its
 * second plane "<name>.lo", or float32 panels (core/pkf.h, "cohere-asr") */
static int matt(pk_file *f, const char *name, uint32_t rows, uint32_t cols, pk_mat *out) {
    char lo[PK_NAME + 8];
    memset(out, 0, sizeof *out);
    out->rows = rows;
    out->cols = cols;
    snprintf(lo, sizeof lo, "%s.lo", name);
    if (type_of(f, name) == PK_F32) {
        if (rows % 16 || type_of(f, lo) >= 0)
            return fail(f->err, f->errlen, "tensor %s: float32 panels are 16 rows at a time, with no second plane",
                        name);
        return f32t(f, name, rows, cols, &out->f);
    }
    if (q8t(f, name, rows, cols, &out->q))
        return -1;
    return type_of(f, lo) >= 0 ? q8t(f, lo, rows, cols, &out->lo) : 0;
}

/* The CTC head: bfloat16 panels, as the converter writes it, the one
 * matrix whose product widens it first (core/cohere_align.c, ctc_item);
 * or as any matrix. Anywhere else a bf16 tensor is refused by matt. */
static int ctc_head(pk_file *f, uint32_t rows, uint32_t cols, pk_mat *out) {
    if (type_of(f, "align.ctc") != PK_BF16)
        return matt(f, "align.ctc", rows, cols, out);
    memset(out, 0, sizeof *out);
    out->rows = rows;
    out->cols = cols;
    if (rows % 16 || type_of(f, "align.ctc.lo") >= 0)
        return fail(f->err, f->errlen,
                    "tensor align.ctc: bfloat16 panels are 16 rows at a time, with no second plane");
    return bf16t(f, "align.ctc", rows, cols, &out->h);
}

/* The i32 table `name`, cols wide and at most max_rows long: its rows */
static int i32t(pk_file *f, const char *name, uint32_t cols, uint32_t max_rows, const int32_t **out,
                uint32_t *rows) {
    pk_tensor t;
    if (find(f, name, &t))
        return -1;
    if (t.type != PK_I32 || t.dims[1] != cols || t.ndim != (cols == 1 ? 1u : 2u) || t.dims[0] > max_rows)
        return fail(f->err, f->errlen, "tensor %s is not an i32 table %u wide of at most %u rows", name,
                    (unsigned)cols, (unsigned)max_rows);
    *out = (const int32_t *)(f->buf + t.offset);
    *rows = t.dims[0];
    return 0;
}

#define PK_UNICODE_MAX 0x10FFFF

/* The alignment's heads and tables (core/pkf.h): every index a table
 * holds is checked here, so that core/cohere_align.c follows them without
 * looking. */
static int bind_co_align(pk_file *f, pk_model *m, pk_coherew *w) {
    pk_co_align *a = &w->al;
    const uint32_t D = m->d_model, V = m->vocab;
    uint32_t n;
    if (u32p(f, "align_labels", 2, PK_MAX_PIECES, &a->labels)
        || u32p(f, "align_ctc_layer", 0, m->n_layers - 1, &a->ctc_layer)
        || u32p(f, "align_boundary_layer", 0, m->n_layers - 1, &a->boundary_layer)
        || u32p(f, "align_hidden", 32, 512, &a->A)
        || u32p(f, "align_kernel", 1, 9, &a->K)
        || u32p(f, "align_blocks", 1, PK_CO_ALIGN_BLOCKS, &a->blocks)
        || f32p(f, "align_gn_eps", PK_EPS_MIN, 1, &a->gn_eps)
        || u32p(f, "align_window", 1, 1024, &a->window)
        || f32p(f, "align_penalty", 0, 1e6f, &a->penalty)
        || u32p(f, "align_min_frames", 0, 1024, &a->min_frames))
        return -1;
    const uint32_t A = a->A;
    if (A % 16 || a->K % 2 == 0)
        return fail(f->err, f->errlen, "the alignment head's shapes are not ones libpiquito's kernels take");
    a->rows = (a->labels + 15) & ~15u;
    const int32_t *dil;
    if (ctc_head(f, a->rows, D, &a->ctc) || f32t(f, "align.ctc.b", a->rows, 1, &a->ctc_b)
        || f32t(f, "align.enc", A, D, &a->enc) || f32t(f, "align.enc.b", A, 1, &a->enc_b)
        || f32t(f, "align.sub", 8, A, &a->sub)
        || f32t(f, "align.mel", A, 5 * m->n_mels, &a->mel) || f32t(f, "align.mel.b", A, 1, &a->mel_b)
        || f32t(f, "align.out.w", 2, A, &a->out_w) || f32t(f, "align.out.b", 2, 1, &a->out_b)
        || i32t(f, "align.dil", 1, a->blocks, &dil, &n))
        return -1;
    if (n != a->blocks)
        return fail(f->err, f->errlen, "align.dil has %u dilations for %u blocks", (unsigned)n, (unsigned)a->blocks);
    char nm[PK_NAME];
    for (uint32_t i = 0; i < a->blocks; i++) {
#define NM(s) (snprintf(nm, sizeof nm, "align.b%u." s, (unsigned)i), nm)
        if (dil[i] < 1 || dil[i] > 64)
            return fail(f->err, f->errlen, "align.dil: block %u's dilation is %d", (unsigned)i, (int)dil[i]);
        a->b[i].dil = (uint32_t)dil[i];
        if (f32t(f, NM("norm.w"), A, 1, &a->b[i].nw) || f32t(f, NM("norm.b"), A, 1, &a->b[i].nb)
            || f32t(f, NM("conv"), A, a->K * A, &a->b[i].conv) || f32t(f, NM("conv.b"), A, 1, &a->b[i].conv_b)
            || f32t(f, NM("pw"), A, A, &a->b[i].pw) || f32t(f, NM("pw.b"), A, 1, &a->b[i].pw_b))
            return -1;
#undef NM
    }
    if (i32t(f, "align.piece", 1, V, &a->piece, &n))
        return -1;
    if (n != V)
        return fail(f->err, f->errlen, "align.piece has %u pieces of %u", (unsigned)n, (unsigned)V);
    for (uint32_t i = 0; i < V; i++)
        if (a->piece[i] < -1 || a->piece[i] >= (int32_t)a->labels)
            return fail(f->err, f->errlen, "align.piece: piece %u's label is %d", (unsigned)i, (int)a->piece[i]);
    if (i32t(f, "align.merge", 4, 1u << 20, &a->merge, &a->n_merge)
        || i32t(f, "align.char", 4, 1u << 20, &a->chr, &a->n_char)
        || i32t(f, "align.fold", 1, 1u << 22, &a->fold, &a->n_fold)
        || i32t(f, "align.class", 3, 1u << 20, &a->klass, &a->n_class)
        || i32t(f, "align.compose", 3, 1u << 20, &a->compose, &a->n_compose))
        return -1;
    for (uint32_t i = 0; i < a->n_merge; i++) {
        const int32_t *r = a->merge + 4 * (size_t)i;
        if (r[0] < 0 || r[1] < 0 || r[2] < 0 || r[3] < 0 || r[0] >= (int32_t)V || r[1] >= (int32_t)V
            || r[2] >= (int32_t)V || (i && (r[-4] > r[0] || (r[-4] == r[0] && r[-3] >= r[1]))))
            return fail(f->err, f->errlen, "align.merge: row %u is out of range or out of order", (unsigned)i);
    }
    for (uint32_t i = 0; i < a->n_fold; i++)
        if (a->fold[i] < 0 || a->fold[i] > PK_UNICODE_MAX)
            return fail(f->err, f->errlen, "align.fold: element %u is no code point", (unsigned)i);
    for (uint32_t i = 0; i < a->n_char; i++) {
        const int32_t *r = a->chr + 4 * (size_t)i;
        if (r[0] < 0 || r[0] > PK_UNICODE_MAX || (i && r[-4] >= r[0]) || r[1] < -1 || r[1] >= (int32_t)V
            || r[2] < 0 || r[3] < 0 || r[3] > 32 || (uint32_t)r[2] > a->n_fold
            || (uint32_t)r[3] > a->n_fold - (uint32_t)r[2])
            return fail(f->err, f->errlen, "align.char: row %u is out of range or out of order", (unsigned)i);
    }
    for (uint32_t i = 0; i < a->n_class; i++) {
        const int32_t *r = a->klass + 3 * (size_t)i;
        if (r[0] < 0 || r[1] < r[0] || r[1] > PK_UNICODE_MAX || (i && r[-2] >= r[0]) || r[2] < 1
            || (r[2] & ~8) > 5)
            return fail(f->err, f->errlen, "align.class: row %u is out of range or out of order", (unsigned)i);
    }
    for (uint32_t i = 0; i < a->n_compose; i++) {
        const int32_t *r = a->compose + 3 * (size_t)i;
        const int last = i + 1 == a->n_compose;
        if (last ? (r[0] || r[1] || r[2])
                 : (r[0] <= 0 || r[1] <= 0 || r[2] <= 0 || r[0] > PK_UNICODE_MAX || r[1] > PK_UNICODE_MAX
                    || r[2] > PK_UNICODE_MAX || (i && (r[-3] > r[0] || (r[-3] == r[0] && r[-2] >= r[1])))))
            return fail(f->err, f->errlen, "align.compose: row %u is out of range or out of order", (unsigned)i);
    }
    if (!a->n_compose)
        return fail(f->err, f->errlen, "align.compose has no end");
    a->n_compose--;
    /* the pieces that are a byte, by the byte (validate_vocab saw each is one) */
    for (int b = 0; b < 256; b++)
        a->byte_piece[b] = -1;
    for (uint32_t i = 0; i < V; i++)
        if (m->piece_type[i] == PK_PIECE_BYTE)
            a->byte_piece[(unsigned char)m->piece_text[m->piece_off[i]]] = (int32_t)i;
    /* the alignment tokenizer's word mark is the piece the decoder starts
     * from, U+2581 alone, and its label the head's blank */
    const uint32_t mark = w->tok_start;
    if (m->piece_off[mark + 1] - m->piece_off[mark] != 3 || memcmp(m->piece_text + m->piece_off[mark], "\xE2\x96\x81", 3)
        || a->piece[mark] != (int32_t)a->labels - 1)
        return fail(f->err, f->errlen, "the start token is not the word mark, or its label not the blank");
    w->has_align = 1;
    return 0;
}

static int bind_co_ff(pk_file *f, const char *pre, uint32_t D, uint32_t F, pk_co_ff *ff) {
    char n[PK_NAME + 16];
#define NM(s) (snprintf(n, sizeof n, "%s." s, pre), n)
    return f32t(f, NM("norm"), D, 1, &ff->norm)
        || matt(f, NM("gate"), F, D, &ff->gate) || f32t(f, NM("gate.b"), F, 1, &ff->gate_b)
        || matt(f, NM("up"), F, D, &ff->up) || f32t(f, NM("up.b"), F, 1, &ff->up_b)
        || matt(f, NM("down"), D, F, &ff->down) || f32t(f, NM("down.b"), D, 1, &ff->down_b);
#undef NM
}

static int bind_co_att(pk_file *f, const char *pre, uint32_t H, uint32_t Q, uint32_t KV, uint32_t kin,
                       uint32_t HD, pk_co_att *a) {
    char n[PK_NAME + 16];
#define NM(s) (snprintf(n, sizeof n, "%s." s, pre), n)
    return f32t(f, NM("norm"), H, 1, &a->norm)
        || matt(f, NM("q"), Q, H, &a->q) || matt(f, NM("k"), KV, kin, &a->k)
        || matt(f, NM("v"), KV, kin, &a->v) || matt(f, NM("o"), H, Q, &a->o)
        || f32t(f, NM("qn"), HD, 1, &a->qn) || f32t(f, NM("kn"), HD, 1, &a->kn);
#undef NM
}

/* The id of the prompt's token `key` names: a control piece */
static int tokp(pk_file *f, const pk_model *m, const char *key, uint32_t *v) {
    if (u32p(f, key, 0, m->vocab - 1, v))
        return -1;
    if (strcmp(key, "tok_start") && m->piece_type[*v] != PK_PIECE_CONTROL)
        return fail(f->err, f->errlen, "param %s names a piece that is not a prompt's", key);
    return 0;
}

/* A Cohere Transcribe 2 file, "cohere-asr" (core/pkf.h; core/cohere.h runs
 * it). The shapes are the engine's own from the params; max_tokens bounds
 * the decoder's cache, and with the 35 s a chunk may be (core/cohere.c)
 * its working memory. */
static int bind_cohere(pk_file *f, pk_model *m) {
    pk_coherew *w = calloc(1, sizeof *w);
    if (!w)
        return fail(f->err, f->errlen, "out of memory");
    m->co = w;
    if (u32p(f, "sample_rate", 16000, 16000, &m->sample_rate)
        || u32p(f, "n_fft", 64, 4096, &m->n_fft)
        || u32p(f, "win_length", 1, m->n_fft, &m->win_length)
        || u32p(f, "hop_length", 1, 4096, &m->hop)
        || u32p(f, "n_mels", 8, 1024, &m->n_mels)
        || f32p(f, "preemph", 0, 1, &m->preemph)
        || f32p(f, "log_guard", PK_EPS_MIN, 1, &m->log_guard)
        || f32p(f, "norm_eps", PK_EPS_MIN, 1, &m->norm_eps)
        || u32p(f, "n_layers", 1, 256, &m->n_layers)
        || u32p(f, "d_model", 32, 16384, &m->d_model)
        || u32p(f, "n_heads", 1, 256, &m->n_heads)
        || u32p(f, "ff_dim", 32, 16384, &m->ff_dim)
        || u32p(f, "conv_kernel", 1, 63, &m->conv_kernel)
        || u32p(f, "sub_channels", 32, 4096, &m->sub_channels)
        || f32p(f, "rms_eps", PK_EPS_MIN, 1, &w->rms_eps)
        || f32p(f, "rope_theta", 2, 1e9f, &w->rope_theta)
        || u32p(f, "vocab", 16, PK_MAX_PIECES, &m->vocab)
        || u32p(f, "dec_layers", 1, 64, &w->dec_layers)
        || u32p(f, "dec_hidden", 32, 16384, &w->H)
        || u32p(f, "dec_mlp", 32, 16384, &w->P)
        || u32p(f, "dec_heads", 1, 256, &w->QH)
        || u32p(f, "dec_kv_heads", 1, 256, &w->KH)
        || u32p(f, "dec_head_dim", 16, 1024, &w->HD)
        || f32p(f, "dec_rms_eps", PK_EPS_MIN, 1, &w->dec_rms_eps)
        || f32p(f, "dec_rope_theta", 2, 1e9f, &w->dec_rope_theta)
        || u32p(f, "max_tokens", 16, 4096, &w->max_tokens))
        return -1;
    const uint32_t D = m->d_model, F = m->ff_dim, C = m->sub_channels, K = m->conv_kernel;
    const uint32_t dk = D % m->n_heads ? 0 : D / m->n_heads;
    const uint32_t H = w->H, P = w->P, HD = w->HD, V = m->vocab;
    w->V = V;
    /* the shapes the kernels take: 16-row panels and 32-input blocks, a
     * head's dimensions whole panels and in pairs for the rotation, and
     * each key head read by a whole number of query heads */
    if ((m->n_fft & (m->n_fft - 1)) || m->n_mels % 8 || D % 32 || F % 32 || C % 32 || !dk || dk % 16
        || K % 2 == 0 || H % 32 || P % 32 || HD % 16 || V % 16 || w->QH % w->KH
        || (uint64_t)w->QH * HD > 16384 || (C * (m->n_mels / 8)) % 32 || C * (m->n_mels / 8) > 16384)
        return fail(f->err, f->errlen, "the model's shapes are not ones libpiquito's kernels take");
    const uint32_t Q = w->QH * HD, KV = w->KH * HD;

    /* the vocabulary, as a recognizer's (bind_tdt), with no punctuation */
    {
        const unsigned char *v = f->buf + f->h.vocab_off;
        m->n_pieces = rd32(v);
        if (m->n_pieces != V)
            return fail(f->err, f->errlen, "%u pieces for a vocabulary of %u", (unsigned)m->n_pieces, (unsigned)V);
        m->piece_off = (const uint32_t *)(v + 4);
        m->piece_type = v + 4 + 4 * ((size_t)V + 1);
        m->piece_text = (const char *)m->piece_type + V;
        m->punct_len = 0;
        m->punct = m->piece_text + m->piece_off[V] + 4;
    }
    if (tokp(f, m, "tok_start", &w->tok_start) || tokp(f, m, "tok_eos", &w->tok_eos)
        || tokp(f, m, "tok_context", &w->tok_context) || tokp(f, m, "tok_transcript", &w->tok_transcript)
        || tokp(f, m, "tok_pnc", &w->tok_pnc) || tokp(f, m, "tok_verbatim", &w->tok_verbatim)
        || tokp(f, m, "tok_clean", &w->tok_clean) || tokp(f, m, "tok_unklang", &w->tok_unklang))
        return -1;

    if (bind_slim(f, m))
        return -1;

    if (bind_mel(f, m) || bind_vad(f, &m->vad)
        || (!m->encoder_coreml
            && (f32t(f, "sub.conv0.w", C, 9, &w->conv0_w) || f32t(f, "sub.conv0.b", C, 1, &w->conv0_b)
                || f32t(f, "sub.dw1.w", C, 9, &w->dw1_w) || f32t(f, "sub.dw1.b", C, 1, &w->dw1_b)
                || matt(f, "sub.pw1.w", C, C, &w->sub_pw1) || f32t(f, "sub.pw1.b", C, 1, &w->pw1_b)
                || f32t(f, "sub.dw2.w", C, 9, &w->dw2_w) || f32t(f, "sub.dw2.b", C, 1, &w->dw2_b)
                || matt(f, "sub.pw2.w", C, C, &w->sub_pw2) || f32t(f, "sub.pw2.b", C, 1, &w->pw2_b)
                || matt(f, "sub.out.w", D, C * (m->n_mels / 8), &w->sub_out)
                || f32t(f, "sub.out.b", D, 1, &w->out_b)))
        || f32t(f, "enc.rope", dk / 2, 1, &w->rope) || check_rope(f, w->rope, dk / 2, w->rope_theta))
        return -1;
    w->el = m->encoder_coreml ? NULL : calloc(m->n_layers, sizeof *w->el);
    w->dl = calloc(w->dec_layers, sizeof *w->dl);
    if ((!w->el && !m->encoder_coreml) || !w->dl)
        return fail(f->err, f->errlen, "out of memory");
    char n[PK_NAME], pre[PK_NAME];
    for (uint32_t i = 0; i < m->n_layers && !m->encoder_coreml; i++) {
        pk_co_enc *L = &w->el[i];
#define NM(s) (snprintf(n, sizeof n, "l%u." s, (unsigned)i), n)
        if ((snprintf(pre, sizeof pre, "l%u.ff1", (unsigned)i), bind_co_ff(f, pre, D, F, &L->ff1))
            || (snprintf(pre, sizeof pre, "l%u.ff2", (unsigned)i), bind_co_ff(f, pre, D, F, &L->ff2))
            || f32t(f, NM("att.norm"), D, 1, &L->att_n)
            || matt(f, NM("att.q"), D, D, &L->q) || matt(f, NM("att.k"), D, D, &L->k)
            || matt(f, NM("att.v"), D, D, &L->v)
            || f32t(f, NM("att.qn"), dk, 1, &L->qn) || f32t(f, NM("att.kn"), dk, 1, &L->kn)
            || matt(f, NM("att.o"), D, D, &L->o) || f32t(f, NM("att.o.b"), D, 1, &L->o_b)
            || f32t(f, NM("conv.norm"), D, 1, &L->conv_n)
            || matt(f, NM("conv.pw1"), 2 * D, D, &L->pw1) || f32t(f, NM("conv.pw1.b"), 2 * D, 1, &L->pw1_b)
            || f32t(f, NM("conv.dw"), D, K, &L->dw) || f32t(f, NM("conv.dw.b"), D, 1, &L->dw_b)
            || matt(f, NM("conv.pw2"), D, D, &L->pw2) || f32t(f, NM("conv.pw2.b"), D, 1, &L->pw2_b))
            return -1;
#undef NM
    }
    if (f32t(f, "enc.norm", D, 1, &w->enc_norm) || matt(f, "bridge", H, D, &w->bridge)
        || f32t(f, "dec.rope", HD / 2, 1, &w->dec_rope) || check_rope(f, w->dec_rope, HD / 2, w->dec_rope_theta)
        || f32t(f, "dec.norm", H, 1, &w->dec_norm))
        return -1;
    /* the embedding: int8, which is the head too unless the file has a
     * dec.head, or float32 rows with the head a matrix of its own */
    if (type_of(f, "dec.embed") == PK_F32) {
        if (f32t(f, "dec.embed", V, H, &w->embedf) || matt(f, "dec.head", V, H, &w->head))
            return -1;
    } else {
        if (q8t(f, "dec.embed", V, H, &w->embed))
            return -1;
        w->head.q = w->embed;
        w->head.rows = V;
        w->head.cols = H;
        if (type_of(f, "dec.head") >= 0 && matt(f, "dec.head", V, H, &w->head))
            return -1;
    }
    for (uint32_t i = 0; i < w->dec_layers; i++) {
        pk_co_dec *L = &w->dl[i];
#define NM(s) (snprintf(n, sizeof n, "dec.l%u." s, (unsigned)i), n)
        if ((snprintf(pre, sizeof pre, "dec.l%u.self", (unsigned)i), bind_co_att(f, pre, H, Q, KV, H, HD, &L->self))
            || (snprintf(pre, sizeof pre, "dec.l%u.cross", (unsigned)i), bind_co_att(f, pre, H, Q, Q, H, HD, &L->cross))
            || f32t(f, NM("mlp.norm"), H, 1, &L->mlp_n)
            || matt(f, NM("mlp.gate"), P, H, &L->gate) || matt(f, NM("mlp.up"), P, H, &L->up)
            || matt(f, NM("mlp.down"), H, P, &L->down))
            return -1;
#undef NM
    }
    if (type_of(f, "align.piece") >= 0 && bind_co_align(f, m, w))
        return -1;
    memcpy(m->name, f->h.name, sizeof m->name);
    m->meta = (const char *)f->buf + f->h.meta_off;
    m->meta_size = (size_t)f->h.meta_size;
    return all_used(f);
}

/* ------------------------------------------------------------ Qwen3-ASR --- */

/* A matrix and its bias */
static int matb(pk_file *f, const char *name, uint32_t rows, uint32_t cols, pk_mat *out,
                const float **b) {
    char bn[PK_NAME + 8];
    snprintf(bn, sizeof bn, "%s.b", name);
    return matt(f, name, rows, cols, out) || f32t(f, bn, rows, 1, b);
}

/* tok.merges: every id a piece, or the BPE would index past the table */
static int bind_merges(pk_file *f, pk_qwenw *w) {
    pk_tensor t;
    if (find(f, "tok.merges", &t))
        return -1;
    if (t.type != PK_U32 || t.ndim != 2 || t.dims[0] != w->n_merges || t.dims[1] != 3)
        return fail(f->err, f->errlen, "tok.merges is not u32 [%u][3]", (unsigned)w->n_merges);
    w->merges = (const uint32_t *)(f->buf + t.offset);
    for (uint32_t i = 0; i < 3 * w->n_merges; i++)
        if (w->merges[i] >= w->V)
            return fail(f->err, f->errlen, "tok.merges: element %u is no piece", (unsigned)i);
    return 0;
}

static int bind_qwen(pk_file *f, pk_model *m) {
    pk_qwenw *w = calloc(1, sizeof *w);
    if (!w)
        return fail(f->err, f->errlen, "out of memory");
    m->qwen = w;
    uint32_t aligner, window_mels;
    if (u32p(f, "aligner", 0, 1, &aligner)
        || u32p(f, "sample_rate", 16000, 16000, &m->sample_rate)
        || u32p(f, "n_fft", 64, 4096, &m->n_fft)
        || u32p(f, "hop_length", 1, 4096, &m->hop)
        || u32p(f, "n_mels", 8, 1024, &m->n_mels)
        || u32p(f, "n_samples_min", 0, 1u << 24, &w->n_samples_min)
        || u32p(f, "enc_layers", 1, 256, &w->enc_layers)
        || u32p(f, "enc_d", 32, 16384, &w->enc_d)
        || u32p(f, "enc_heads", 1, 256, &w->enc_heads)
        || u32p(f, "enc_ff", 32, 16384, &w->enc_ff)
        || u32p(f, "enc_out", 32, 16384, &w->enc_out)
        || u32p(f, "sub_channels", 32, 1024, &w->sub_channels)
        || u32p(f, "chunk_mels", 100, 100, &w->chunk_mels)
        || u32p(f, "window_mels", 100, 65500, &window_mels)
        || f32p(f, "ln_eps", PK_EPS_MIN, 1, &w->ln_eps)
        || u32p(f, "dec_layers", 1, 256, &w->dec_layers)
        || u32p(f, "dec_hidden", 32, 16384, &w->H)
        || u32p(f, "dec_mlp", 32, 16384, &w->P)
        || u32p(f, "dec_heads", 1, 256, &w->QH)
        || u32p(f, "dec_kv_heads", 1, 256, &w->KH)
        || u32p(f, "dec_head_dim", 16, 4096, &w->HD)
        || f32p(f, "rms_eps", PK_EPS_MIN, 1, &w->rms_eps)
        || u32p(f, "vocab", 1, PK_MAX_PIECES, &w->V)
        || u32p(f, "n_merges", 0, PK_MAX_PIECES, &w->n_merges)
        || u32p(f, "tok_eos0", 0, w->V - 1, &w->eos0)
        || u32p(f, "tok_eos1", 0, w->V - 1, &w->eos1)
        || u32p(f, "tok_im_start", 0, w->V - 1, &w->im_start)
        || u32p(f, "tok_im_end", 0, w->V - 1, &w->im_end)
        || u32p(f, "tok_audio_start", 0, w->V - 1, &w->audio_start)
        || u32p(f, "tok_audio_pad", 0, w->V - 1, &w->audio_pad)
        || u32p(f, "tok_audio_end", 0, w->V - 1, &w->audio_end)
        || u32p(f, "tok_asr_text", 0, w->V - 1, &w->asr_text))
        return -1;
    w->aligner = (int)aligner;
    w->n_classes = w->V;
    if (aligner
        && (u32p(f, "tok_timestamp", 0, w->V - 1, &w->timestamp)
            || u32p(f, "timestamp_ms", 1, 1000, &w->timestamp_ms)
            || u32p(f, "fa_classes", 1, 1u << 20, &w->n_classes)))
        return -1;
    /* A chunk's 100 mels make 13 frames (three halvings); the attention's
     * windows are whole chunks of them; its heads and the decoder's are
     * whole panels for the float products, and the query heads share each
     * key head evenly. */
    const uint32_t C = w->sub_channels, D = w->enc_d, M = m->n_mels, H = w->H;
    const uint32_t dk = D / w->enc_heads, Q = w->QH * w->HD, K = w->KH * w->HD;
    const uint32_t bins = m->n_fft / 2 + 1, Fo = (((M + 1) / 2 + 1) / 2 + 1) / 2;
    if (M % 8 || C % 32 || D % 32 || D % w->enc_heads || dk % 16 || w->enc_ff % 32
        || w->enc_out % 32 || H % 32 || w->P % 32 || w->HD % 16 || w->QH % w->KH
        || Q % 32 || K % 32 || window_mels % w->chunk_mels
        || (uint64_t)9 * C > 32 * PK_MAX_BLOCKS || (uint64_t)Fo * C > 32 * PK_MAX_BLOCKS)
        return fail(f->err, f->errlen, "the model's shapes are not ones libpiquito's kernels take");
    w->window = window_mels / w->chunk_mels * 13;
    w->bins = bins;
    w->dft_rows = (2 * bins + 15) & ~15u;
    if (!(m->mel_lo = calloc(M, sizeof *m->mel_lo)) || !(m->mel_n = calloc(M, sizeof *m->mel_n))
        || !(w->el = calloc(w->enc_layers, sizeof *w->el))
        || !(w->dl = calloc(w->dec_layers, sizeof *w->dl)))
        return fail(f->err, f->errlen, "out of memory");

    if (f32t(f, "mel.fb", M, bins, &m->mel_fb)
        || f32t(f, "mel.dft", w->dft_rows, m->n_fft, &w->dft)
        || f32t(f, "enc.conv0.w", C, 9, &w->conv0_w)
        || f32t(f, "enc.conv0.b", C, 1, &w->conv0_b)
        || matt(f, "enc.conv1.w", C, 9 * C, &w->conv1)
        || f32t(f, "enc.conv1.b", C, 1, &w->conv1_b)
        || matt(f, "enc.conv2.w", C, 9 * C, &w->conv2)
        || f32t(f, "enc.conv2.b", C, 1, &w->conv2_b)
        || matt(f, "enc.out", D, Fo * C, &w->out)
        || f32t(f, "enc.pos", 13, D, &w->pos)
        || f32t(f, "enc.post.w", D, 1, &w->post_w)
        || f32t(f, "enc.post.b", D, 1, &w->post_b)
        || matb(f, "enc.proj1", D, D, &w->proj1, &w->proj1_b)
        || matb(f, "enc.proj2", w->enc_out, D, &w->proj2, &w->proj2_b)
        || q8t(f, "dec.embed", w->V, H, &w->embed)
        || f32t(f, "dec.norm", H, 1, &w->norm)
        || f32t(f, "dec.rope", w->HD / 2, 1, &w->rope)
        || bind_merges(f, w))
        return -1;
    for (uint32_t i = 0; i < w->HD / 2; i++)
        if (!(w->rope[i] > 0 && w->rope[i] <= 1))
            return fail(f->err, f->errlen, "dec.rope: element %u is not in (0, 1]", (unsigned)i);
    /* each band's nonzero bins, as Parakeet's filterbank */
    for (uint32_t b = 0; b < M; b++) {
        const float *row = m->mel_fb + (size_t)b * bins;
        uint32_t lo = 0, hi = bins;
        while (lo < bins && row[lo] == 0) lo++;
        while (hi > lo && row[hi - 1] == 0) hi--;
        m->mel_lo[b] = lo;
        m->mel_n[b] = hi - lo;
    }

    char name[PK_NAME];
#define NAME(fmt, i) (snprintf(name, sizeof name, fmt, (unsigned)(i)), name)
    for (uint32_t i = 0; i < w->enc_layers; i++) {
        pk_qw_enc *L = &w->el[i];
        if (f32t(f, NAME("enc.l%u.n1.w", i), D, 1, &L->n1w)
            || f32t(f, NAME("enc.l%u.n1.b", i), D, 1, &L->n1b)
            || f32t(f, NAME("enc.l%u.n2.w", i), D, 1, &L->n2w)
            || f32t(f, NAME("enc.l%u.n2.b", i), D, 1, &L->n2b)
            || matb(f, NAME("enc.l%u.q", i), D, D, &L->q, &L->qb)
            || matb(f, NAME("enc.l%u.k", i), D, D, &L->k, &L->kb)
            || matb(f, NAME("enc.l%u.v", i), D, D, &L->v, &L->vb)
            || matb(f, NAME("enc.l%u.o", i), D, D, &L->o, &L->ob)
            || matb(f, NAME("enc.l%u.fc1", i), w->enc_ff, D, &L->fc1, &L->fc1b)
            || matb(f, NAME("enc.l%u.fc2", i), D, w->enc_ff, &L->fc2, &L->fc2b))
            return -1;
    }
    for (uint32_t i = 0; i < w->dec_layers; i++) {
        pk_qw_dec *L = &w->dl[i];
        if (f32t(f, NAME("dec.l%u.in", i), H, 1, &L->in)
            || f32t(f, NAME("dec.l%u.post", i), H, 1, &L->post)
            || f32t(f, NAME("dec.l%u.qn", i), w->HD, 1, &L->qn)
            || f32t(f, NAME("dec.l%u.kn", i), w->HD, 1, &L->kn)
            || matt(f, NAME("dec.l%u.q", i), Q, H, &L->q)
            || matt(f, NAME("dec.l%u.k", i), K, H, &L->k)
            || matt(f, NAME("dec.l%u.v", i), K, H, &L->v)
            || matt(f, NAME("dec.l%u.o", i), H, Q, &L->o)
            || matt(f, NAME("dec.l%u.gate", i), w->P, H, &L->gate)
            || matt(f, NAME("dec.l%u.up", i), w->P, H, &L->up)
            || matt(f, NAME("dec.l%u.down", i), H, w->P, &L->down))
            return -1;
    }
#undef NAME

    /* lm_head: its own tensor, or the one int8 matrix with embed_tokens */
    pk_tensor t;
    const uint32_t lm_rows = (w->n_classes + 15) & ~15u;
    {
        int has = 0;
        for (uint32_t i = 0; i < f->h.n_tensors; i++) {
            memcpy(&t, f->buf + f->h.tensors_off + (size_t)i * sizeof t, sizeof t);
            if (!strcmp(t.name, "dec.lm"))
                has = 1;
            if (!strcmp(t.name, "dec.embedf") && f32t(f, "dec.embedf", w->V, H, &w->embedf))
                return -1;
        }
        if (has) {
            if (matt(f, "dec.lm", lm_rows, H, &w->lm))
                return -1;
        } else if (aligner) {
            return fail(f->err, f->errlen, "an aligner has its own head, and this file has none");
        } else {
            w->lm.q = w->embed;
            w->lm.rows = w->V;
            w->lm.cols = H;
        }
    }

    /* Silero: only a recognizer's, an aligner hears chunks already cut */
    for (uint32_t i = 0; i < f->h.n_tensors; i++) {
        memcpy(&t, f->buf + f->h.tensors_off + (size_t)i * sizeof t, sizeof t);
        if (!strncmp(t.name, "vad.", 4))
            w->has_vad = 1;
    }
    if (w->has_vad && bind_vad(f, &m->vad))
        return -1;

    if (bind_tail(f, m))
        return -1;
    if (m->n_pieces != w->V)
        return fail(f->err, f->errlen, "%u pieces for a vocabulary of %u", (unsigned)m->n_pieces,
                    (unsigned)w->V);
    return 0;
}

/* ------------------------------------------- GigaAM Multilingual v2 --- */

static uint32_t count_languages(const char *list) {
    uint32_t n = 0;
    for (const char *p = list; p && *p;) {
        const size_t len = strcspn(p, ", ");
        if (len)
            n++;
        p += len;
        p += strspn(p, ", ");
    }
    return n;
}

static int bind_gigaam(pk_file *f, pk_model *m) {
    pk_gigaamw *w = calloc(1, sizeof *w);
    if (!w)
        return fail(f->err, f->errlen, "out of memory");
    m->ga = w;
    if (u32p(f, "sample_rate", 16000, 16000, &m->sample_rate)
        || u32p(f, "n_fft", 320, 320, &m->n_fft)
        || u32p(f, "win_length", 320, 320, &m->win_length)
        || u32p(f, "hop_length", 1, 4096, &m->hop)
        || u32p(f, "n_mels", 16, 1024, &m->n_mels)
        || f32p(f, "log_guard", 1e-12f, 1.0f, &w->log_guard)
        || f32p(f, "log_cap", 1.0f, 1e12f, &w->log_cap)
        || u32p(f, "fe_c1", 16, 256, &w->fe_c1)
        || u32p(f, "fe_c2", 16, 512, &w->fe_c2)
        || u32p(f, "fe_c3", 32, 1024, &w->fe_c3)
        || u32p(f, "fe_causal", 1, 1, &w->fe_causal)
        || u32p(f, "n_stacks", 1, PK_GA_MAX_STACKS, &w->n_stacks)
        || u32p(f, "d_model", 32, 16384, &m->d_model)
        || u32p(f, "q_dim", 16, 256, &w->q_dim)
        || u32p(f, "v_dim", 16, 256, &w->v_dim)
        || f32p(f, "rms_eps", PK_EPS_MIN, 1.0f, &w->rms_eps)
        || f32p(f, "rope_theta", 10.0f, 1e7f, &w->rope_theta)
        || u32p(f, "n_langs", 0, 256, &w->n_langs)
        || u32p(f, "lang_dim", 0, 1024, &w->lang_dim)
        || u32p(f, "film_mask", 0, 0xFFFFFFFFu, &w->film_mask)
        || u32p(f, "fusion_hidden", 0, 16384, &w->fusion_hidden)
        || u32p(f, "vocab", 1, PK_MAX_PIECES, &m->vocab)
        || u32p(f, "pred_hidden", 32, 4096, &m->pred_hidden)
        || u32p(f, "pred_layers", 1, 1, &m->pred_layers)
        || u32p(f, "joint_hidden", 32, 4096, &m->joint_hidden)
        || u32p(f, "max_symbols", 1, 100, &m->max_symbols)
        || bind_slim(f, m))
        return -1;
    /* A slim file's encoder is an NPU's (bind_slim), which takes the
     * features and the language's vectors (pk_gigaam_cond_len): it keeps
     * what makes those - the filterbank, each FiLM layer's weights, the
     * language table and the fusion's language columns and bias - and the
     * VAD, the decoder, the joint and the vocabulary, 17 MB of 792. */
    const int enc = !m->encoder_coreml;
    const uint32_t D = m->d_model, V = m->vocab, P = m->pred_hidden, J = m->joint_hidden;
    const uint32_t F2 = (m->n_mels - 3) / 2 + 1, F3 = (F2 - 3) / 2 + 1;
    const uint32_t fe_in = F3 * w->fe_c3;
    if (w->q_dim != w->v_dim || w->q_dim % 16 || D % 32 || w->fe_c1 % 16 || w->fe_c2 % 16 || w->fe_c3 % 32
        || fe_in % 32 || fe_in > 32u * PK_MAX_BLOCKS
        || P % 32 || J % 32 || (w->fusion_hidden && (w->fusion_hidden % 32 || w->fusion_hidden > 32u * PK_MAX_BLOCKS))
        || (w->n_langs > 0 && w->lang_dim == 0) || (w->n_langs == 0 && (w->film_mask || w->fusion_hidden)))
        return fail(f->err, f->errlen, "the model's shapes are not ones libpiquito's kernels take");

    uint32_t total_layers = 0, max_ds = 1;
    char key[PK_KEY];
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        pk_ga_stack *st = &w->stacks[s];
        st->layer0 = total_layers;
#define SP(suf) (snprintf(key, sizeof key, "s%u." suf, (unsigned)s), key)
        if (u32p(f, SP("ds"), 1, 4, &st->ds)
            || u32p(f, SP("dim"), 32, 16384, &st->dim)
            || u32p(f, SP("layers"), 1, 32, &st->layers)
            || u32p(f, SP("heads"), 1, 256, &st->heads)
            || u32p(f, SP("ff_dim"), 32, 16384, &st->ff_dim)
            || u32p(f, SP("kernel"), 1, 63, &st->kernel))
            return -1;
#undef SP
        if ((st->ds & (st->ds - 1)) || st->dim % 32 || st->ff_dim % 32 || st->kernel % 2 == 0
            || st->heads * w->q_dim != st->dim
            || (uint64_t)st->ds * D > 32u * PK_MAX_BLOCKS
            || st->ff_dim > 32u * PK_MAX_BLOCKS)
            return fail(f->err, f->errlen, "stack %u shapes are not ones libpiquito's kernels take", (unsigned)s);
        if (st->ds > max_ds)
            max_ds = st->ds;
        total_layers += st->layers;
    }
    if (total_layers == 0 || total_layers > 32)
        return fail(f->err, f->errlen, "total encoder layers %u out of range", (unsigned)total_layers);
    for (uint32_t i = total_layers; i < 32; i++)
        if ((w->film_mask >> i) & 1u)
            return fail(f->err, f->errlen, "film_mask sets layer %u past %u", (unsigned)i, (unsigned)total_layers);
    w->max_ds = max_ds;
    m->n_layers = total_layers;
    m->n_heads = w->stacks[0].heads;
    m->ff_dim = w->stacks[0].ff_dim;
    m->conv_kernel = w->stacks[0].kernel;
    m->blank = V;
    m->n_out = V + 1;
    m->n_out_pad = (m->n_out + 15u) & ~15u;

    /* Vocabulary */
    {
        const unsigned char *v = f->buf + f->h.vocab_off;
        uint32_t nv;
        memcpy(&nv, v, 4);
        if (nv != V)
            return fail(f->err, f->errlen, "vocabulary has %u pieces, vocab param is %u",
                        (unsigned)nv, (unsigned)V);
        m->n_pieces = nv;
        m->piece_off = (const uint32_t *)(v + 4);
        m->piece_type = v + 4 + 4 * ((size_t)V + 1);
        m->piece_text = (const char *)m->piece_type + V;
        uint32_t np;
        memcpy(&np, m->piece_text + m->piece_off[V], 4);
        m->punct_len = np;
        m->punct = m->piece_text + m->piece_off[V] + 4;
    }
    m->meta = (const char *)f->buf + f->h.meta_off;
    m->meta_size = (size_t)f->h.meta_size;
    if (w->n_langs > 0 && count_languages(pk_model_meta(m, "languages")) != w->n_langs)
        return fail(f->err, f->errlen, "metadata languages count does not match n_langs %u", (unsigned)w->n_langs);

    /* Features (n_fft=320 HTK mel, no power-of-2 FFT twiddles) + Silero VAD */
    const uint32_t bins = m->n_fft / 2 + 1;
    const float *wfile = NULL;
    if (f32t(f, "mel.fb", m->n_mels, bins, &m->mel_fb)
        || f32t(f, "mel.window", m->win_length, 1, &wfile)
        || bind_vad(f, &m->vad))
        return -1;
    m->window = calloc(m->win_length, sizeof *m->window);
    m->mel_lo = calloc(m->n_mels, sizeof *m->mel_lo);
    m->mel_n = calloc(m->n_mels, sizeof *m->mel_n);
    if (!m->window || !m->mel_lo || !m->mel_n)
        return fail(f->err, f->errlen, "out of memory");
    memcpy(m->window, wfile, m->win_length * sizeof(float));
    for (uint32_t b = 0; b < m->n_mels; b++) {
        const float *row = m->mel_fb + (size_t)b * bins;
        uint32_t lo = 0, hi = bins;
        while (lo < bins && row[lo] == 0) lo++;
        while (hi > lo && row[hi - 1] == 0) hi--;
        m->mel_lo[b] = lo;
        m->mel_n[b] = hi - lo;
    }

    /* Frontend tensors */
    if (enc
        && (f32t(f, "fe.c1.w", w->fe_c1, 9, &w->fe_c1_w) || f32t(f, "fe.c1.b", w->fe_c1, 1, &w->fe_c1_b)
            || f32t(f, "fe.c2.w", w->fe_c2, 9 * w->fe_c1, &w->fe_c2_w) || f32t(f, "fe.c2.b", w->fe_c2, 1, &w->fe_c2_b)
            || f32t(f, "fe.c3.w", w->fe_c3, 9 * w->fe_c2, &w->fe_c3_w) || f32t(f, "fe.c3.b", w->fe_c3, 1, &w->fe_c3_b)
            || f32t(f, "fe.dw.w", w->fe_c3, 9, &w->fe_dw_w) || f32t(f, "fe.dw.b", w->fe_c3, 1, &w->fe_dw_b)
            || matt(f, "fe.pw1.w", 3 * w->fe_c3, w->fe_c3, &w->fe_pw1) || f32t(f, "fe.pw1.b", 3 * w->fe_c3, 1, &w->fe_pw1_b)
            || matt(f, "fe.pw2.w", w->fe_c3, 3 * w->fe_c3, &w->fe_pw2) || f32t(f, "fe.pw2.b", w->fe_c3, 1, &w->fe_pw2_b)
            || matt(f, "fe.out.w", D, fe_in, &w->fe_out) || f32t(f, "fe.out.b", D, 1, &w->fe_out_b)
            || f32t(f, "enc.rope", w->q_dim / 2, 1, &w->rope)
            || check_rope(f, w->rope, w->q_dim / 2, w->rope_theta)))
        return -1;

    w->layers = calloc(total_layers, sizeof *w->layers);
    if (!w->layers)
        return fail(f->err, f->errlen, "out of memory");
    char n[PK_NAME];
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        pk_ga_stack *st = &w->stacks[s];
        const uint32_t Ds = st->dim, Fs = st->ff_dim, Ks = st->kernel, in_d = st->ds * D;
#define SN(suf) (snprintf(n, sizeof n, "s%u." suf, (unsigned)s), n)
        if (enc
            && (matt(f, SN("proj"), Ds, in_d, &st->proj)
                || matt(f, SN("proj_t"), in_d, Ds, &st->proj_t)
                || f32t(f, SN("in_scale"), 1, 1, &st->in_scale)
                || f32t(f, SN("res_scale"), st->layers + 1, 1, &st->res_scale)))
            return -1;
#undef SN
        for (uint32_t l = 0; l < st->layers; l++) {
            const uint32_t gi = st->layer0 + l;
            pk_ga_layer *ly = &w->layers[gi];
#define LN(suf) (snprintf(n, sizeof n, "l%u." suf, (unsigned)gi), n)
            if (enc
                && (matt(f, LN("ff1.up"), Fs, Ds, &ly->ff1_up) || f32t(f, LN("ff1.up.b"), Fs, 1, &ly->ff1_up_b)
                    || matt(f, LN("ff1.dn"), Ds, Fs, &ly->ff1_dn) || f32t(f, LN("ff1.dn.b"), Ds, 1, &ly->ff1_dn_b)
                    || f32t(f, LN("att.norm"), Ds, 1, &ly->att_n)
                    || matt(f, LN("att.qk"), 2 * Ds, Ds, &ly->att_qk) || f32t(f, LN("att.qk.b"), 2 * Ds, 1, &ly->att_qk_b)
                    || matt(f, LN("att.vg"), 3 * Ds, Ds, &ly->att_vg) || f32t(f, LN("att.vg.b"), 3 * Ds, 1, &ly->att_vg_b)
                    || matt(f, LN("att.o"), Ds, Ds, &ly->att_o) || f32t(f, LN("att.o.b"), Ds, 1, &ly->att_o_b)
                    || matt(f, LN("conv.in"), 2 * Ds, Ds, &ly->conv_in) || f32t(f, LN("conv.in.b"), 2 * Ds, 1, &ly->conv_in_b)
                    || f32t(f, LN("conv.dw"), Ds, Ks, &ly->conv_dw) || f32t(f, LN("conv.dw.b"), Ds, 1, &ly->conv_dw_b)
                    || f32t(f, LN("conv.wm"), Ds, 1, &ly->conv_wm)
                    || matt(f, LN("conv.out"), Ds, Ds, &ly->conv_out) || f32t(f, LN("conv.out.b"), Ds, 1, &ly->conv_out_b)
                    || matt(f, LN("ff2.up"), Fs, Ds, &ly->ff2_up) || f32t(f, LN("ff2.up.b"), Fs, 1, &ly->ff2_up_b)
                    || matt(f, LN("ff2.dn"), Ds, Fs, &ly->ff2_dn) || f32t(f, LN("ff2.dn.b"), Ds, 1, &ly->ff2_dn_b)
                    || f32t(f, LN("norm"), Ds, 1, &ly->norm)))
                return -1;
            if ((w->film_mask >> gi) & 1u) {
                if (f32t(f, LN("film.w"), 2 * Ds, w->lang_dim, &ly->film_w)
                    || f32t(f, LN("film.b"), 2 * Ds, 1, &ly->film_b))
                    return -1;
            }
#undef LN
        }
    }

    if (enc && f32t(f, "enc.out_norm", 2, 1, &w->out_norm))
        return -1;
    /* the output norm adds its eps squared (scale / sqrt(mean square +
     * eps * eps): outnorm_item, the GPUs' and QNN's alike), so the square
     * is held to the other epsilons' floor, PK_EPS_MIN: an eps of 0, or
     * one under 1e-15 whose square rounds to 0, would divide an all-zero
     * frame by 0. Its sign squares away. GigaAM's eps is 0.2289. */
    if (enc) {
        const float eps2 = w->out_norm[1] * w->out_norm[1];
        if (!(eps2 >= PK_EPS_MIN) || !isfinite(eps2))
            return fail(f->err, f->errlen, "enc.out_norm's eps %g: its square is not in [%g, a float's largest]",
                        (double)w->out_norm[1], (double)PK_EPS_MIN);
    }
    if (w->n_langs > 0 && f32t(f, "lang.embed", w->n_langs + 1, w->lang_dim, &w->lang_embed))
        return -1;
    if (w->fusion_hidden > 0) {
        if (f32t(f, "fusion.w0_l", w->fusion_hidden, w->lang_dim, &w->fusion_w0_l)
            || f32t(f, "fusion.b0", w->fusion_hidden, 1, &w->fusion_b0)
            || (enc
                && (matt(f, "fusion.w0_x", w->fusion_hidden, D, &w->fusion_w0_x)
                    || matt(f, "fusion.w1", D, w->fusion_hidden, &w->fusion_w1)
                    || f32t(f, "fusion.b1", D, 1, &w->fusion_b1))))
            return -1;
    }

    if (f32t(f, "dec.embed", V + 1, P, &m->embed)
        || matt(f, "dec.l0.wx", 4 * P, P, &w->dec_wx)
        || matt(f, "dec.l0.wh", 4 * P, P, &w->dec_wh)
        || f32t(f, "dec.l0.b", 4 * P, 1, &w->dec_b)
        || matt(f, "joint.enc.w", J, D, &w->jenc) || f32t(f, "joint.enc.b", J, 1, &w->jenc_b)
        || matt(f, "joint.pred.w", J, P, &w->jpred) || f32t(f, "joint.pred.b", J, 1, &w->jpred_b)
        || matt(f, "joint.out.w", m->n_out_pad, J, &w->jout)
        || f32t(f, "joint.out.b", m->n_out_pad, 1, &w->jout_b))
        return -1;

    memcpy(m->name, f->h.name, sizeof m->name);
    return all_used(f);
}

/* A Haas TDT file, "haas-tdt" (docs/HAAS.md) */
static int bind_haas(pk_file *f, pk_model *m) {
    if (bind_params(f, m) || bind_slim(f, m))
        return -1;
    pk_kdaw *kd = calloc(1, sizeof *kd);
    if (!kd)
        return fail(f->err, f->errlen, "out of memory");
    m->kda = kd;

    uint32_t final_norm = 0, has_clean = 0;
    if (u32p(f, "xscaling", 0, 1, &kd->xscaling)
        || u32p(f, "kda_heads", 1, 64, &kd->heads)
        || u32p(f, "kda_head_dim", 16, 256, &kd->head_dim)
        || u32p(f, "kda_v_dim", 32, 256, &kd->v_dim)
        || u32p(f, "kda_conv", 1, 16, &kd->conv_size)
        || u32p(f, "kda_final_norm", 0, 1, &final_norm)
        || u32p(f, "has_clean_mode", 0, 1, &has_clean)
        || u32p(f, "late_frames", 0, 16, &kd->late))
        return -1;
    if (kd->head_dim % 16 || kd->v_dim % 32)
        return fail(f->err, f->errlen, "the KDA prediction network's head dims (%u, %u) are not 16 and 32 wide",
                    (unsigned)kd->head_dim, (unsigned)kd->v_dim);

    const uint32_t C = m->sub_channels, D = m->d_model, P = m->pred_hidden, J = m->joint_hidden;
    const uint32_t H = kd->heads, kh = kd->head_dim, vh = kd->v_dim, W = kd->conv_size;
    const uint32_t K = H * kh, V_d = H * vh;
    kd->in_rows = 2 * K + V_d + 2 * vh + H;
    kd->in_pad = (kd->in_rows + 15u) & ~15u;

    if (bind_mel(f, m) || f32t(f, "pos.freq", D / 2, 1, &m->pos_freq)
        || check_pos_freq(f, m->pos_freq, D / 2))
        return -1;
    if (!m->encoder_coreml
        && (f32t(f, "sub.conv0.w", C, 9, &m->conv0_w) || f32t(f, "sub.conv0.b", C, 1, &m->conv0_b)
            || f32t(f, "sub.dw1.w", C, 9, &m->dw1_w) || f32t(f, "sub.dw1.b", C, 1, &m->dw1_b)
            || q8t(f, "sub.pw1.w", C, C, &m->sub_pw1) || f32t(f, "sub.pw1.b", C, 1, &m->pw1_b)
            || f32t(f, "sub.dw2.w", C, 9, &m->dw2_w) || f32t(f, "sub.dw2.b", C, 1, &m->dw2_b)
            || q8t(f, "sub.pw2.w", C, C, &m->sub_pw2) || f32t(f, "sub.pw2.b", C, 1, &m->pw2_b)
            || q8t(f, "sub.out.w", D, C * (m->n_mels / 8), &m->sub_out)
            || f32t(f, "sub.out.b", D, 1, &m->out_b)))
        return -1;

    m->layers = m->encoder_coreml ? NULL : calloc(m->n_layers, sizeof *m->layers);
    kd->layers = calloc(m->pred_layers, sizeof *kd->layers);
    if ((!m->layers && !m->encoder_coreml) || !kd->layers)
        return fail(f->err, f->errlen, "out of memory");

    for (uint32_t i = 0; i < m->n_layers && !m->encoder_coreml; i++)
        if (bind_layer(f, m, i, &m->layers[i]))
            return -1;

    if (f32t(f, "dec.embed", m->vocab + 1, P, &m->embed))
        return -1;
    if (has_clean && f32t(f, "dec.mode.clean", P, 1, &kd->mode_clean))
        return -1;

    char n[PK_NAME];
    for (uint32_t i = 0; i < m->pred_layers; i++) {
        pk_kda_layer *L = &kd->layers[i];
#define NM(s) (snprintf(n, sizeof n, "dec.l%u." s, (unsigned)i), n)
        if (f32t(f, NM("norm.w"), P, 1, &L->norm_w) || f32t(f, NM("norm.b"), P, 1, &L->norm_b)
            || q8t(f, NM("in"), kd->in_pad, P, &L->in_proj)
            || f32t(f, NM("conv"), 2 * K + V_d, W, &L->conv_w)
            || q8t(f, NM("f1"), K, vh, &L->f1)
            || q8t(f, NM("g1"), V_d, vh, &L->g1) || f32t(f, NM("g1.b"), V_d, 1, &L->g1_b)
            || f32t(f, NM("a"), H, 1, &L->a)
            || f32t(f, NM("dt_bias"), K, 1, &L->dt_bias)
            || f32t(f, NM("o_norm"), vh, 1, &L->o_norm)
            || q8t(f, NM("o_proj"), P, V_d, &L->o_proj))
            return -1;
        for (uint32_t h = 0; h < H; h++)
            if (!(L->a[h] > 0.0f))
                return fail(f->err, f->errlen, "dec.l%u.a: head %u is not positive", (unsigned)i, (unsigned)h);
#undef NM
    }
    if (final_norm && (f32t(f, "dec.norm.w", P, 1, &kd->final_nw) || f32t(f, "dec.norm.b", P, 1, &kd->final_nb)))
        return -1;

    if (q8t(f, "joint.enc.w", J, D, &m->jenc) || f32t(f, "joint.enc.b", J, 1, &m->jenc_b)
        || q8t(f, "joint.pred.w", J, P, &m->jpred) || f32t(f, "joint.pred.b", J, 1, &m->jpred_b)
        || q8t(f, "joint.out.w", m->n_out_pad, J, &m->jout)
        || f32t(f, "joint.out.b", m->n_out_pad, 1, &m->jout_b))
        return -1;

    if (bind_vad(f, &m->vad))
        return -1;
    return bind_tail(f, m);
}

static int bind(pk_file *f, pk_model *m) {
    memcpy(m->arch, f->h.arch, sizeof m->arch);
    for (size_t i = 0; i < sizeof f->h.digest; i++)
        snprintf(m->id + 2 * i, 3, "%02x", f->h.digest[i]);
    if (!strcmp(f->h.arch, "cohere-asr"))
        return bind_cohere(f, m);
    if (!strcmp(f->h.arch, "qwen3-asr"))
        return bind_qwen(f, m);
    if (!strcmp(f->h.arch, "gigaam-rnnt"))
        return bind_gigaam(f, m);
    if (!strcmp(f->h.arch, "haas-tdt"))
        return bind_haas(f, m);
    if (!strcmp(f->h.arch, "sortformer"))
        return bind_sortformer(f, m);
    if (!strcmp(f->h.arch, "redimnet2"))
        return bind_redimnet2(f, m);
    return bind_tdt(f, m);
}

/* ---------------------------------------------------------------- load --- */

/* Validate and bind the file at buf[0..size), which m holds (mapped, or in
 * a buffer of its own): 0, or -1 with the reason in why. */
static int open_buffer(pk_model *m, char *why, size_t whylen) {
    pk_file f;
    memset(&f, 0, sizeof f);
    f.buf = m->map;
    f.err = why;
    f.errlen = whylen;
    if (pk_pkf_validate(m->map, m->size, why, whylen))
        return -1;
    memcpy(&f.h, m->map, sizeof f.h);
    f.used = calloc(f.h.n_tensors, 1);
    int rc = f.used ? bind(&f, m) : fail(why, whylen, "out of memory");
    free(f.used);
    return rc;
}

/* 0, or -1 and why, if the backend asked for cannot run: some backend of
 * the build always can (ref if nothing else, backend/kernels.c), so only a
 * PIQUITO_KERNELS naming one the build lacks or the CPU cannot run is
 * refused, rather than taking another one quietly. */
static int cpu_ok(char *err, size_t errlen) {
    char why[160];
    if (!pk_env_problem(why, sizeof why) && pk_kernels_pick(why, sizeof why))
        return 0;
    return fail(err, errlen, "%s", why);
}

static pk_model *load_file(const char *path, char *err, size_t errlen) {
    char why[256];
    size_t size = 0;
    if (!path) {
        fail(err, errlen, "no model path");
        return NULL;
    }
    if (cpu_ok(err, errlen))
        return NULL;
    const unsigned char *map = pk_map_file(path, &size, why, sizeof why);
    if (!map) {
        fail(err, errlen, "%s: %s", path, why);
        return NULL;
    }
    pk_model *m = calloc(1, sizeof *m);
    if (!m) {
        pk_unmap(map, size);
        fail(err, errlen, "%s: out of memory", path);
        return NULL;
    }
    m->map = map;
    m->size = size;
    if (open_buffer(m, why, sizeof why)) {
        fail(err, errlen, "%s: %s", path, why);
        pk_model_free(m);
        return NULL;
    }
    return m;
}

static pk_model *load_bytes(const void *bytes, size_t n, char *err, size_t errlen) {
    char why[256];
    if (!bytes) {
        fail(err, errlen, "no model bytes");
        return NULL;
    }
    if (cpu_ok(err, errlen))
        return NULL;
    if ((uint64_t)n > PK_FILE_MAX || n > SIZE_MAX - PK_ALIGN) {
        fail(err, errlen, "%zu bytes is larger than any model file", n);
        return NULL;
    }
    pk_model *m = calloc(1, sizeof *m);
    void *raw = malloc(n + PK_ALIGN);          /* the copy, at a PK_ALIGN boundary */
    if (!m || !raw) {
        free(m);
        free(raw);
        fail(err, errlen, "out of memory");
        return NULL;
    }
    unsigned char *buf = (unsigned char *)(((uintptr_t)raw + PK_ALIGN - 1) & ~(uintptr_t)(PK_ALIGN - 1));
    if (n)
        memcpy(buf, bytes, n);
    m->raw = raw;
    m->map = buf;
    m->size = n;
    if (open_buffer(m, why, sizeof why)) {
        fail(err, errlen, "%s", why);
        pk_model_free(m);
        return NULL;
    }
    return m;
}

/* The checks run on the calling thread, and a load is the first thing a
 * program does, before any of its threads are libpiquito's: on Windows that
 * thread is out of power throttling for the call (core/os.h), as it is
 * for a pk_asr_run. One start of piquito-c on an i7-10875H was still
 * loading 4 s in, its thread system-managed and busy, where the checks
 * take 3.4 ms on a 9950X with the file cached (backend/avx2/CLIMB.md,
 * 2026-10-28). */
pk_model *pk_model_load(const char *path, char *err, size_t errlen) {
    pk_os_throttle was = pk_os_unthrottle();
    pk_model *m = load_file(path, err, errlen);
    pk_os_rethrottle(was);
    return m;
}

pk_model *pk_model_from_bytes(const void *bytes, size_t n, char *err, size_t errlen) {
    pk_os_throttle was = pk_os_unthrottle();
    pk_model *m = load_bytes(bytes, n, err, errlen);
    pk_os_rethrottle(was);
    return m;
}

void pk_model_free(pk_model *m) {
    if (!m)
        return;
    pk_gpu_model_release(m);
    free(m->window);
    free(m->rev);
    free(m->mel_lo);
    free(m->mel_n);
    free(m->layers);
    free(m->lstm);
    free(m->dw.layers);
    if (m->co) {
        free(m->co->el);
        free(m->co->dl);
        free(m->co);
    }
    if (m->ga) {
        free(m->ga->layers);
        free(m->ga);
    }
    if (m->kda) {
        free(m->kda->layers);
        free(m->kda);
    }
    for (size_t i = 0; i < m->ew.n_mem; i++) free(m->ew.mem[i]);
    free(m->ew.mem);
    if (m->qwen) {
        free(m->qwen->el);
        free(m->qwen->dl);
        free(m->qwen);
    }
    if (m->raw)
        free(m->raw);
    else
        pk_unmap(m->map, m->size);
    free(m);
}

const char *pk_model_name(const pk_model *m) { return m->name; }

/* What a model is and can do. Each family's answers are here, in one
 * place, until a file says them itself (docs/API-1.0.md, "The model
 * file"); Cohere's from docs/COHERE.md, Parakeet's from AGENT_NOTES.md. */
void pk_model_caps_get(const pk_model *m, pk_model_caps *out) {
    memset(out, 0, sizeof *out);
    out->family = m->arch;
    out->id = m->id;
    if (m->embedder) {
        out->task = PK_TASK_EMBED;
        return;
    }
    if (m->diar) {
        out->task = PK_TASK_DIAR;
        out->time_step_s = pk_model_frame_seconds(m);
        return;
    }
    out->task = PK_TASK_ASR;
    out->languages = pk_model_meta(m, "languages");
    out->time_step_s = pk_model_frame_seconds(m);
    if (m->qwen) {
        if (m->qwen->aligner) {         /* times a recognizer's words: pk_asr_use_aligner */
            out->task = PK_TASK_ALIGN;
            return;
        }
        out->takes_language = out->tells_language = out->takes_context = 1;
        out->styles = 1 << PK_STYLE_VERBATIM;
        out->word_times = 2;
        out->streams = 1;
        out->chunk_s = 30.72;
        return;
    }
    if (m->co) {
        out->takes_language = 1;
        out->styles = 1 << PK_STYLE_VERBATIM | 1 << PK_STYLE_CLEAN;
        out->word_times = m->co->has_align ? 1 : 0;
        out->streams = 1;
        out->chunk_s = 30;
        out->max_chunk_s = 35;          /* the checkpoint's max_audio_clip_s */
        out->retry = m->co->has_align ? 1 : 0;
        return;
    }
    if (m->ga) {
        out->takes_language = m->ga->n_langs > 0;
        out->styles = 1 << PK_STYLE_VERBATIM;
        out->word_times = 1;
        out->streams = 1;
        out->fast_mode = 1;
        out->chunk_s = 30.0;
        out->retry = 1;
        out->context = 1;
        return;
    }
    if (m->kda) {
        out->styles = 1 << PK_STYLE_VERBATIM | (m->kda->mode_clean ? 1 << PK_STYLE_CLEAN : 0);
        out->word_times = 1;
        out->streams = 1;
        out->fast_mode = 1;
        out->chunk_s = 30.72;
        out->retry = 1;
        out->context = 1;
        return;
    }
    out->styles = 1 << PK_STYLE_VERBATIM;
    out->word_times = 1;
    out->streams = 1;
    out->fast_mode = 1;
    out->chunk_s = 30.72;
    out->retry = 1;
    out->context = 1;
}

static int no(char *err, size_t errlen, const pk_model *m, const char *what) {
    if (err && errlen)
        snprintf(err, errlen, "%s %s", m->name, what);
    return -1;
}

/* A language as the file's `languages` lists them, by commas or spaces */
static int has_language(const char *list, const char *code) {
    const size_t n = strlen(code);
    for (const char *p = list; p && *p;) {
        const size_t len = strcspn(p, ", ");
        if (len == n && !memcmp(p, code, n))
            return 1;
        p += len;
        p += strspn(p, ", ");
    }
    return 0;
}

int pk_asr_check(const pk_model *m, const pk_ask *ask, char *err, size_t errlen) {
    pk_model_caps c;
    pk_model_caps_get(m, &c);
    if (c.task != PK_TASK_ASR)
        return no(err, errlen, m, "is not a recognizer's model");
    if (!ask)
        return 0;
    if (ask->language && !c.takes_language)
        return no(err, errlen, m, "is not told a language: it writes the one it hears");
    if (ask->language && (!*ask->language || strlen(ask->language) > 15 || !has_language(c.languages, ask->language)))
        return no(err, errlen, m, "has no such language (piquito-c info lists them)");
    if (ask->language && m->co && !pk_cohere_language(m, ask->language))    /* listed, with no token to say it by */
        return no(err, errlen, m, "has no such language (piquito-c info lists them)");
    if (ask->context && !c.takes_context)
        return no(err, errlen, m, "takes no words to expect");
    if (ask->style < 0 || ask->style > PK_STYLE_CLEAN || (ask->style && !(c.styles >> ask->style & 1)))
        return no(err, errlen, m, "does not write in that style");
    return 0;
}
int pk_model_has_encoder(const pk_model *m) { return !m->encoder_coreml; }

void pk_model_describe(const pk_model *m, pk_model_info *out) {
    memset(out, 0, sizeof *out);
    out->file_bytes = m->size;
    out->sample_rate = m->sample_rate;
    out->n_mels = m->n_mels;
    out->n_layers = m->n_layers;
    out->d_model = m->d_model;
    out->n_heads = m->n_heads;
    out->ff_dim = m->ff_dim;
    out->vocab = m->vocab;
    out->pred_hidden = m->pred_hidden;
    out->pred_layers = m->pred_layers;
    out->joint_hidden = m->joint_hidden;
    out->n_durations = m->n_dur;
    for (uint32_t i = 0; i < m->n_dur && i < 16; i++)
        out->durations[i] = m->dur[i];
}
int pk_model_rate(const pk_model *m) { return (int)m->sample_rate; }
double pk_model_frame_seconds(const pk_model *m) {
    if (m->embedder)                /* a feature frame of an embedder's */
        return (double)m->hop / m->sample_rate;
    if (m->diar)                   /* a row of a diarizer's probabilities */
        return (double)m->dw.stack / m->dw.upsample * m->hop / m->sample_rate;
    if (m->co || m->qwen)          /* a feature frame: what the alignment's times are in */
        return (double)m->hop / m->sample_rate;
    if (m->ga)                     /* 4x frontend subsampling: 40 ms frames */
        return 4.0 * m->hop / m->sample_rate;
    return 8.0 * m->hop / m->sample_rate;
}

int pk_model_meta_at(const pk_model *m, int i, const char **key, const char **value) {
    size_t at = 0;
    for (int k = 0; at < m->meta_size; k++) {
        const char *kk = m->meta + at;
        at += strlen(kk) + 1;
        const char *vv = m->meta + at;
        at += strlen(vv) + 1;
        if (k == i) {
            *key = kk;
            *value = vv;
            return 0;
        }
    }
    return -1;
}

const char *pk_model_meta(const pk_model *m, const char *key) {
    const char *k, *v;
    for (int i = 0; pk_model_meta_at(m, i, &k, &v) == 0; i++)
        if (!strcmp(k, key))
            return v;
    return NULL;
}
