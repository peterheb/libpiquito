/* The model-file loader on a malformed corpus (docs/MEMORY_SAFETY.md), and
 * the engine end to end on the tiny model.
 *
 * Every file here is built in memory by a writer of this test's own,
 * written from core/pkf.h rather than from the converter, out of the tables
 * and tensors of tests/data/tiny.pkf (`piquito-tools tiny` writes it), or of
 * tests/data/tiny-diar.pkf, the diarizer's (`piquito-tools tiny --diarizer`),
 * or of tests/data/tiny-embed.pkf, the speaker embedder's (`piquito-tools
 * tiny --embedder`), whose cases below are their own where a recognizer's
 * would not apply. The
 * first check is that the writer remakes the converter's bytes exactly, so
 * the format is held to its definition from both sides. Then:
 *
 *   valid      the tiny model, loaded from its path and from bytes
 *   truncated  every length of a small file, with the header's size left
 *              alone and with it patched to agree; the tiny model cut inside
 *              each tensor and inside each table
 *   corrupt    each field of the header, a param, a descriptor, the
 *              vocabulary and the metadata set to each way it can be wrong,
 *              one at a time
 *   meaning    byte-valid files that are not the model: a tensor missing,
 *              extra, of the wrong shape or type or with a value that is not
 *              finite; a param missing, unknown, of the wrong kind or out of
 *              range; a twiddle, position frequency or window wrong; a finite
 *              extreme weight whose arithmetic overflows; the vocabulary's count off;
 *              the slim file, loaded by a build with ANE=1 or QNN=1 and
 *              refused by one with neither, and every way it can be wrong;
 *              the chip its graph for the NPU is fetched for
 *   graph      in a build with QNN=1, the header of the NPU's compiled
 *              graph (pk_qnn_check): taken whole, cut at every length,
 *              and each field wrong in a way only its own check refuses
 *   flipped    random bits of everything before the tensor data changed,
 *              20,000 times over, and the engine run on what still loads
 *   engine     the tiny model through pk_asr_run, pk_text, the VAD and
 *              pk_chunks: every length round a frame's edges, samples that
 *              are not finite, the text cut at every size; the diarizer
 *              through pk_diar_run and pk_diar_feed: every length round a
 *              row's and a chunk's edges, in pieces of every size and on
 *              one thread and three, the same bits each way; the embedder
 *              through pk_embed_run, every length round the least it takes,
 *              on one thread and three, the same bits each way
 *
 * and every file must load or be refused with a message - never crash,
 * never hand back a model that should have been refused. `make
 * check-sanitize` runs it under ASan and UBSan.
 *
 *     ./tests/pkfcheck tests/data/tiny.pkf [WAV_OUT]
 *
 * WAV_OUT, if given, gets the 35 s recording the engine checks used, for
 * `make check-c` to put through ./piquito-c as well.
 */
#include "asr.h"
#include "cohere.h"
#include "gigaam.h"
#include "model.h"
#include "pkf.h"
#include "vmath.h"
#include "piquito.h"
#include "wav.h"
#ifdef PK_QNN
#include "qnn.h"
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_bad, g_cases;
static int g_diar;                /* the tiny model is the diarizer's */
static int g_embed;               /* the tiny model is the speaker embedder's */
static int g_cohere;              /* the tiny model is a Cohere Transcribe 2 model's */
static int g_gigaam;              /* the tiny model is a GigaAM Multilingual v2 model's */
static int g_haas;                /* the tiny model is a Haas TDT model's */

#define FAIL(...) do { if (g_bad++ < 40) { printf("FAIL "); printf(__VA_ARGS__); printf("\n"); } } while (0)

/* ------------------------------------------------------------ a writer --- */

#define MAXP 64
#define MAXT 512

typedef struct {
    char name[PK_NAME];
    uint32_t type, ndim, d0, d1;
    const unsigned char *data;
    size_t bytes;
} tensor;

typedef struct {
    char arch[32], name[64];
    uint8_t digest[32];
    int np, nt;
    pk_param p[MAXP];
    tensor t[MAXT];
    const unsigned char *vocab, *meta;
    size_t vocab_n, meta_n;
} model;

static size_t al(size_t x) { return (x + PK_ALIGN - 1) & ~(size_t)(PK_ALIGN - 1); }

/* A file by core/pkf.h: header, params, descriptors, vocabulary, metadata,
 * zeros to 64, then each tensor at the next 64-byte boundary, the file
 * ending where the last one does. */
static unsigned char *build(const model *m, size_t *size) {
    size_t at = sizeof(pk_header) + (size_t)m->np * sizeof(pk_param)
              + (size_t)m->nt * sizeof(pk_tensor) + m->vocab_n + m->meta_n;
    size_t data = al(at), end = data;
    for (int i = 0; i < m->nt; i++)
        end = al(end) + m->t[i].bytes;
    unsigned char *p = calloc(1, end + PK_ALIGN);
    if (!p) { printf("pkfcheck: out of memory\n"); exit(2); }
    pk_header h;
    memset(&h, 0, sizeof h);
    h.magic = PK_MAGIC;
    h.version = PK_VERSION;
    memcpy(h.arch, m->arch, sizeof h.arch);
    memcpy(h.name, m->name, sizeof h.name);
    h.n_params = (uint32_t)m->np;
    h.n_tensors = (uint32_t)m->nt;
    h.params_off = sizeof h;
    h.tensors_off = h.params_off + (uint64_t)m->np * sizeof(pk_param);
    h.vocab_off = h.tensors_off + (uint64_t)m->nt * sizeof(pk_tensor);
    h.vocab_size = m->vocab_n;
    h.meta_off = h.vocab_off + m->vocab_n;
    h.meta_size = m->meta_n;
    h.data_off = data;
    h.file_bytes = end;
    memcpy(h.digest, m->digest, sizeof h.digest);
    memcpy(p, &h, sizeof h);
    memcpy(p + h.params_off, m->p, (size_t)m->np * sizeof(pk_param));
    memcpy(p + h.vocab_off, m->vocab, m->vocab_n);
    memcpy(p + h.meta_off, m->meta, m->meta_n);
    size_t off = data;
    for (int i = 0; i < m->nt; i++) {
        pk_tensor d;
        memset(&d, 0, sizeof d);
        memcpy(d.name, m->t[i].name, sizeof d.name);
        d.type = m->t[i].type;
        d.ndim = m->t[i].ndim;
        d.dims[0] = m->t[i].d0;
        d.dims[1] = m->t[i].d1;
        off = al(off);
        d.offset = off;
        d.bytes = m->t[i].bytes;
        memcpy(p + h.tensors_off + (size_t)i * sizeof d, &d, sizeof d);
        memcpy(p + off, m->t[i].data, m->t[i].bytes);
        off += m->t[i].bytes;
    }
    *size = end;
    return p;
}

/* A file's tables back into a model, its tensors pointing into the file */
static void parse(const unsigned char *f, model *m) {
    pk_header h;
    memcpy(&h, f, sizeof h);
    memset(m, 0, sizeof *m);
    memcpy(m->arch, h.arch, sizeof m->arch);
    memcpy(m->name, h.name, sizeof m->name);
    memcpy(m->digest, h.digest, sizeof m->digest);
    m->np = (int)h.n_params;
    m->nt = (int)h.n_tensors;
    memcpy(m->p, f + h.params_off, (size_t)m->np * sizeof(pk_param));
    for (int i = 0; i < m->nt; i++) {
        pk_tensor d;
        memcpy(&d, f + h.tensors_off + (size_t)i * sizeof d, sizeof d);
        memcpy(m->t[i].name, d.name, PK_NAME);
        m->t[i].type = d.type;
        m->t[i].ndim = d.ndim;
        m->t[i].d0 = d.dims[0];
        m->t[i].d1 = d.dims[1];
        m->t[i].data = f + d.offset;
        m->t[i].bytes = (size_t)d.bytes;
    }
    m->vocab = f + h.vocab_off;
    m->vocab_n = (size_t)h.vocab_size;
    m->meta = f + h.meta_off;
    m->meta_n = (size_t)h.meta_size;
}

static pk_header *hdr(unsigned char *p) { return (pk_header *)(void *)p; }
static pk_param *prm(unsigned char *p, int i) {
    return (pk_param *)(void *)(p + hdr(p)->params_off + (size_t)i * sizeof(pk_param));
}
static pk_tensor *dsc(unsigned char *p, int i) {
    return (pk_tensor *)(void *)(p + hdr(p)->tensors_off + (size_t)i * sizeof(pk_tensor));
}
static unsigned char *voc(unsigned char *p) { return p + hdr(p)->vocab_off; }
static uint32_t rd32(const unsigned char *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static void wr32(unsigned char *p, uint32_t v) { memcpy(p, &v, 4); }

static int find_tensor(const model *m, const char *name) {
    for (int i = 0; i < m->nt; i++)
        if (!strcmp(m->t[i].name, name)) return i;
    printf("pkfcheck: the tiny model has no %s\n", name);
    exit(2);
}

static int find_param(const model *m, const char *key) {
    for (int i = 0; i < m->np; i++)
        if (!strcmp(m->p[i].key, key)) return i;
    printf("pkfcheck: the tiny model has no param %s\n", key);
    exit(2);
}

/* ----------------------------------------------------------- the checks --- */

static unsigned char *g_file;     /* tests/data/tiny.pkf, as read */
static size_t g_n;
static model g_m;                 /* its tables */

/* a built file must load (want 1) or be refused with a message (want 0) */
static void expect(const char *what, const unsigned char *p, size_t n, int want) {
    char err[256] = "";
    pk_model *m = pk_model_from_bytes(p, n, err, sizeof err);
    g_cases++;
    if (!!m != want)
        FAIL("%s: %s", what, m ? "loaded" : err);
    else if (!m && !err[0])
        FAIL("%s: refused without a reason", what);
    pk_model_free(m);
}

static void expect_model(const char *what, const model *m, int want) {
    size_t n;
    unsigned char *p = build(m, &n);
    expect(what, p, n, want);
    free(p);
}

/* a rule of the format's own, which the binder might catch for some other
 * reason: pk_pkf_validate itself must refuse the file */
static void expect_invalid(const char *what, const model *m) {
    size_t n;
    unsigned char *p = build(m, &n);
    char err[256] = "";
    g_cases++;
    if (!pk_pkf_validate(p, n, err, sizeof err))
        FAIL("%s: the validator let it through", what);
    else if (!err[0])
        FAIL("%s: the validator refused without a reason", what);
    free(p);
}

static unsigned char *fresh(size_t *n) { return build(&g_m, n); }

#define CORRUPT(what, stmt) do { size_t n_; unsigned char *c = fresh(&n_); stmt; expect(what, c, n_, 0); free(c); } while (0)

static void valid_cases(const char *path) {
    char err[256];
    err[0] = 0;
    g_cases++;
    if (pk_pkf_validate(NULL, sizeof(pk_header), err, sizeof err) == 0 || !err[0])
        FAIL("a null validation buffer: %s", err[0] ? "accepted" : "no reason");
    err[0] = 0;
    g_cases++;
    pk_model *none = pk_model_from_bytes(NULL, sizeof(pk_header), err, sizeof err);
    if (none || !err[0])
        FAIL("a null model buffer: %s", none ? "loaded" : "no reason");
    pk_model_free(none);
    err[0] = 0;
    g_cases++;
    none = pk_model_load(NULL, err, sizeof err);
    if (none || !err[0])
        FAIL("a null model path: %s", none ? "loaded" : "no reason");
    pk_model_free(none);

    pk_model *m = pk_model_load(path, err, sizeof err);
    g_cases++;
    if (!m) {
        FAIL("the tiny model from its path: %s", err);
        return;
    }
    const char *k, *v;
    int pairs = 0;
    while (pk_model_meta_at(m, pairs, &k, &v) == 0) pairs++;
    g_cases++;
    if (strcmp(pk_model_name(m), g_cohere ? "piquito-tiny-cohere" : g_gigaam ? "piquito-tiny-gigaam" : g_haas ? "piquito-tiny-haas" : g_embed ? "piquito-tiny-embed" : g_diar ? "piquito-tiny-diar" : "piquito-tiny") || !pk_model_meta(m, "family")
        || strcmp(pk_model_meta(m, "family"), "tiny") || pk_model_meta(m, "no such key") || pairs < 4)
        FAIL("the tiny model's name or metadata");
    pk_model_free(m);
    size_t n;
    unsigned char *f = fresh(&n);
    g_cases++;
    if (n != g_n || memcmp(f, g_file, n))
        FAIL("this test's writer does not remake the converter's bytes (%zu against %zu)", n, g_n);
    expect("the tiny model from bytes", f, n, 1);
    free(f);
    model e = g_m;
    e.meta_n = 0;
    expect_model("no metadata at all", &e, !g_cohere && !g_gigaam && !g_haas);  /* a Cohere, GigaAM or Haas file says what it is (meta_cases) */
}

static void truncated_cases(void) {
    /* a small file, valid to the validator though no model: every length */
    static const float three[3] = { 1, 2, 3 };
    static unsigned char q[16 * 32];
    static const unsigned char vocab[] = {
        2, 0, 0, 0,  0, 0, 0, 0,  4, 0, 0, 0,  5, 0, 0, 0,  1, 1,
        0xE2, 0x96, 0x81, 'a', 'b',  1, 0, 0, 0, '.' };
    static const char meta[] = "k\0v\0";
    model s;
    memset(&s, 0, sizeof s);
    strcpy(s.arch, "parakeet-tdt");
    strcpy(s.name, "small");
    s.np = 2;
    strcpy(s.p[0].key, "a");
    s.p[0].kind = PK_PARAM_U32;
    s.p[0].v.u = 1;
    strcpy(s.p[1].key, "b");
    s.p[1].kind = PK_PARAM_F32;
    s.p[1].v.f = 0.5f;
    s.nt = 2;
    s.t[0] = (tensor){ "t0", PK_F32, 1, 3, 1, (const unsigned char *)three, sizeof three };
    s.t[1] = (tensor){ "t1", PK_Q8, 2, 16, 32, q, sizeof q };
    s.vocab = vocab;
    s.vocab_n = sizeof vocab;
    s.meta = (const unsigned char *)meta;
    s.meta_n = sizeof meta - 1;
    size_t m;
    unsigned char *g = build(&s, &m);
    char e[256] = "";
    g_cases++;
    if (pk_pkf_validate(g, m, e, sizeof e))
        FAIL("the small file is not valid: %s", e);
    for (size_t len = 0; len < m; len++) {
        unsigned char *c = malloc(len ? len : 1);
        memcpy(c, g, len);
        e[0] = 0;
        g_cases++;
        int r = pk_pkf_validate(c, len, e, sizeof e);
        if (r == 0 || !e[0])
            FAIL("truncated to %zu: %s", len, r == 0 ? "accepted" : "no reason");
        if (len >= sizeof(pk_header)) {
            hdr(c)->file_bytes = len;
            e[0] = 0;
            g_cases++;
            r = pk_pkf_validate(c, len, e, sizeof e);
            if (r == 0 || !e[0])         /* the last tensor ends the file: every cut loses some */
                FAIL("truncated to %zu, size patched: %s", len, r == 0 ? "accepted" : "no reason");
        }
        free(c);
    }
    free(g);

    /* The same file with every byte after the vocabulary valid text, its
     * tensors spelled in ASCII, and the vocabulary's offsets going backward.
     * Without the order check the UTF-8 check would take a piece of 2^32 - 1
     * bytes and read on past the end of the file, which it only reaches when
     * nothing on the way is invalid; check-sanitize sees the read. The
     * buffer is the file's size exactly, as the truncations' are. */
    {
        static unsigned char text3[12], text_q[16 * 32];
        memset(text3, 'a', sizeof text3);
        memset(text_q, 'b', sizeof text_q);
        model t = s;
        static const char ascii_meta[] = "key\0value\0";
        t.t[0].data = text3;
        t.t[1].data = text_q;
        t.meta = (const unsigned char *)ascii_meta;
        t.meta_n = sizeof ascii_meta - 1;
        unsigned char v2[sizeof vocab];
        memcpy(v2, vocab, sizeof vocab);
        v2[8] = 5;                                          /* off[1] = 5 */
        v2[12] = 4;                                         /* off[2] = 4: backward */
        t.vocab = v2;
        size_t tn;
        unsigned char *tf = build(&t, &tn);
        unsigned char *exact = malloc(tn);
        memcpy(exact, tf, tn);
        e[0] = 0;
        g_cases++;
        if (!pk_pkf_validate(exact, tn, e, sizeof e) || !e[0])
            FAIL("vocabulary offsets backward, all text after: %s", e[0] ? "accepted" : "no reason");
        free(exact);
        free(tf);
    }

    /* the tiny model cut inside each tensor, and inside each table */
    size_t n;
    unsigned char *f = fresh(&n);
    pk_header h;
    memcpy(&h, f, sizeof h);
    for (int i = 0; i < g_m.nt; i++) {
        size_t cut = (size_t)(dsc(f, i)->offset + dsc(f, i)->bytes / 2);
        unsigned char *c = malloc(cut);
        memcpy(c, f, cut);
        hdr(c)->file_bytes = cut;
        expect("cut inside a tensor", c, cut, 0);
        free(c);
    }
    const uint64_t marks[] = { h.params_off + 20, h.tensors_off + 50, h.vocab_off + 3,
                               h.vocab_off + h.vocab_size / 2, h.meta_off + h.meta_size / 2,
                               h.data_off - 1, h.data_off };
    for (size_t i = 0; i < sizeof marks / sizeof marks[0]; i++) {
        unsigned char *c = malloc((size_t)marks[i]);
        memcpy(c, f, (size_t)marks[i]);
        hdr(c)->file_bytes = marks[i];
        expect("cut inside the tables", c, (size_t)marks[i], 0);
        free(c);
    }
    free(f);
}

static void header_cases(void) {
    CORRUPT("magic", hdr(c)->magic ^= 1);
    CORRUPT("version 0", hdr(c)->version = 0);
    CORRUPT("a later version", hdr(c)->version = PK_VERSION + 1);
    CORRUPT("file_bytes one more", hdr(c)->file_bytes++);
    CORRUPT("file_bytes one fewer", hdr(c)->file_bytes--);
    CORRUPT("another architecture", memcpy(hdr(c)->arch, "parakeet-ctc", 13));
    CORRUPT("the other model's architecture", (memset(hdr(c)->arch, 0, sizeof hdr(c)->arch),
                                               strcpy(hdr(c)->arch, g_diar || g_embed ? "parakeet-tdt" : "sortformer")));
    if (!g_embed)
        CORRUPT("an embedder's architecture", (memset(hdr(c)->arch, 0, sizeof hdr(c)->arch),
                                                strcpy(hdr(c)->arch, "redimnet2")));
    CORRUPT("architecture unterminated", memset(hdr(c)->arch, 'x', sizeof hdr(c)->arch));
    CORRUPT("bytes after the architecture", hdr(c)->arch[31] = 'x');
    CORRUPT("name empty", hdr(c)->name[0] = 0);
    CORRUPT("name unterminated", memset(hdr(c)->name, 'x', sizeof hdr(c)->name));
    CORRUPT("bytes after the name", hdr(c)->name[63] = 'x');
    for (size_t i = 0; i < sizeof hdr((unsigned char *)0)->reserved; i += 7)
        CORRUPT("a reserved byte", hdr(c)->reserved[i] = 1);
    CORRUPT("n_params 0", hdr(c)->n_params = 0);
    CORRUPT("n_params 257", hdr(c)->n_params = 257);
    CORRUPT("n_params huge", hdr(c)->n_params = 0xFFFFFFFFu);
    CORRUPT("n_params one fewer", hdr(c)->n_params--);
    CORRUPT("n_params one more", hdr(c)->n_params++);
    CORRUPT("n_tensors 0", hdr(c)->n_tensors = 0);
    CORRUPT("n_tensors 4097", hdr(c)->n_tensors = 4097);
    CORRUPT("n_tensors huge", hdr(c)->n_tensors = 0xFFFFFFFFu);
    CORRUPT("n_tensors one fewer", hdr(c)->n_tensors--);
    CORRUPT("params_off", hdr(c)->params_off += 40);
    CORRUPT("tensors_off", hdr(c)->tensors_off += 96);
    CORRUPT("tensors_off one fewer", hdr(c)->tensors_off--);
    CORRUPT("vocab_off", hdr(c)->vocab_off++);
    CORRUPT("vocab_size huge", hdr(c)->vocab_size = UINT64_MAX);
    CORRUPT("vocab_size one more", hdr(c)->vocab_size++);
    CORRUPT("vocab_size one fewer", hdr(c)->vocab_size--);
    if (!g_diar && !g_embed)
        CORRUPT("vocab_size 0", hdr(c)->vocab_size = 0);
    CORRUPT("meta_off", hdr(c)->meta_off--);
    CORRUPT("meta_size huge", hdr(c)->meta_size = UINT64_MAX - 7);
    CORRUPT("meta_size into the data", hdr(c)->meta_size += 64);
    CORRUPT("data_off a block later", hdr(c)->data_off += 64);
    CORRUPT("data_off a block earlier", hdr(c)->data_off -= 64);
    CORRUPT("data_off misaligned", hdr(c)->data_off += 1);
    CORRUPT("data_off past the end", hdr(c)->data_off = (uint64_t)1 << 40);
    {
        /* padding between the tables and the data that is not zeros */
        size_t n;
        unsigned char *c = fresh(&n);
        uint64_t end = hdr(c)->meta_off + hdr(c)->meta_size;
        if (end < hdr(c)->data_off) {
            c[end] = 1;
            expect("padding that is not zero", c, n, 0);
        } else {
            FAIL("the tiny model has no padding to corrupt");
        }
        free(c);
    }
}

static void poke(unsigned char *c, int t, size_t i, float v);

/* a recognizer's params alone */
static void tdt_param_cases(void) {
    CORRUPT("n_mels not a multiple of 8", prm(c, find_param(&g_m, "n_mels"))->v.u = 12);
    CORRUPT("an even convolution", prm(c, find_param(&g_m, "conv_kernel"))->v.u = 8);
    CORRUPT("a convolution past 63", prm(c, find_param(&g_m, "conv_kernel"))->v.u = 65);
    CORRUPT("norm_eps 0", prm(c, find_param(&g_m, "norm_eps"))->v.f = 0.0f);
    CORRUPT("norm_eps subnormal", prm(c, find_param(&g_m, "norm_eps"))->v.f = 1e-40f);
    CORRUPT("vocab 0", prm(c, find_param(&g_m, "vocab"))->v.u = 0);
    CORRUPT("vocab one fewer than the pieces", prm(c, find_param(&g_m, "vocab"))->v.u--);
    CORRUPT("n_durations 0", prm(c, find_param(&g_m, "n_durations"))->v.u = 0);
    CORRUPT("n_durations 17", prm(c, find_param(&g_m, "n_durations"))->v.u = 17);
    CORRUPT("n_durations one fewer", prm(c, find_param(&g_m, "n_durations"))->v.u--);
    CORRUPT("a duration of 2000", prm(c, find_param(&g_m, "dur0"))->v.u = 2000);
    CORRUPT("max_symbols 0", prm(c, find_param(&g_m, "max_symbols"))->v.u = 0);
    CORRUPT("pred_layers one more", prm(c, find_param(&g_m, "pred_layers"))->v.u++);
    model e = g_m;
    e.p[e.np] = e.p[find_param(&g_m, "dur4")];
    strcpy(e.p[e.np].key, "dur5");
    e.np++;
    expect_model("a duration past n_durations", &e, 0);
    if (g_haas) {
        CORRUPT("xscaling 2", prm(c, find_param(&g_m, "xscaling"))->v.u = 2);
        CORRUPT("kda_heads 0", prm(c, find_param(&g_m, "kda_heads"))->v.u = 0);
        CORRUPT("kda_heads 65", prm(c, find_param(&g_m, "kda_heads"))->v.u = 65);
        CORRUPT("kda_head_dim 24", prm(c, find_param(&g_m, "kda_head_dim"))->v.u = 24);
        CORRUPT("kda_v_dim 48", prm(c, find_param(&g_m, "kda_v_dim"))->v.u = 48);
        CORRUPT("kda_conv 0", prm(c, find_param(&g_m, "kda_conv"))->v.u = 0);
        CORRUPT("kda_conv 17", prm(c, find_param(&g_m, "kda_conv"))->v.u = 17);
        CORRUPT("kda_final_norm 2", prm(c, find_param(&g_m, "kda_final_norm"))->v.u = 2);
        CORRUPT("has_clean_mode 2", prm(c, find_param(&g_m, "has_clean_mode"))->v.u = 2);
        CORRUPT("late_frames 17", prm(c, find_param(&g_m, "late_frames"))->v.u = 17);
        CORRUPT("dec.l0.a zero", poke(c, find_tensor(&g_m, "dec.l0.a"), 0, 0.0f));
        CORRUPT("dec.l0.a negative", poke(c, find_tensor(&g_m, "dec.l0.a"), 0, -1.0f));
    }
}

/* a diarizer's params alone: the stacking, the upsampling and the speaker
 * cache, each out of its range or out of step with the tensors */
static void diar_param_cases(void) {
#define DP(what, key, stmt) CORRUPT(what, (void)(prm(c, find_param(&g_m, key))->stmt))
    DP("stack 0", "stack", v.u = 0);
    DP("a stack whose input is not whole blocks", "stack", v.u = 3);
    DP("a stack of 65", "stack", v.u = 65);
    DP("upsample 0", "upsample", v.u = 0);
    DP("an upsampling that does not divide a row's samples", "upsample", v.u = 3);
    DP("an upsampling the tensors do not have", "upsample", v.u = 4);
    DP("proj_dim not a multiple of 32", "proj_dim", v.u = 48);
    DP("heads narrower than a block", "n_heads", v.u = 4);
    DP("no speakers", "n_spk", v.u = 0);
    DP("17 speakers", "n_spk", v.u = 17);
    DP("chunk_len 0", "chunk_len", v.u = 0);
    DP("chunk_len 2049", "chunk_len", v.u = 2049);
    DP("chunk_left 513", "chunk_left", v.u = 513);
    DP("chunk_right 513", "chunk_right", v.u = 513);
    DP("fifo_len 2049", "fifo_len", v.u = 2049);
    DP("cache_len 0", "cache_len", v.u = 0);
    DP("a cache too small for each speaker's silence frames", "cache_len", v.u = 9);
    DP("update_period 0", "update_period", v.u = 0);
    DP("sil_frames 65", "sil_frames", v.u = 65);
    DP("rope_theta 1", "rope_theta", v.f = 1.0f);
    DP("rope_theta NaN", "rope_theta", v.f = NAN);
    DP("a rope_theta the frequencies are not", "rope_theta", v.f = 500.0f);
    DP("score_threshold 0", "score_threshold", v.f = 0.0f);
    DP("score_threshold 2", "score_threshold", v.f = 2.0f);
    DP("boost_latest negative", "boost_latest", v.f = -0.05f);
    DP("strong_boost infinite", "strong_boost", v.f = INFINITY);
    DP("weak_boost NaN", "weak_boost", v.f = NAN);
    DP("min_pos_scores 1.5", "min_pos_scores", v.f = 1.5f);
    DP("an int where a float is", "score_threshold", kind = PK_PARAM_U32);
    DP("a float where an int is", "cache_len", kind = PK_PARAM_F32);
#undef DP
    model e = g_m;
    e.p[e.np] = e.p[find_param(&g_m, "n_layers")];
    strcpy(e.p[e.np].key, "vocab");
    e.np++;
    expect_model("a recognizer's param", &e, 0);
}

static void embed_param_cases(void);
static void cohere_param_cases(void);
static void gigaam_param_cases(void);

static void param_cases(void) {
    if (g_embed) {
        embed_param_cases();
        return;
    }
    if (g_gigaam) {
        gigaam_param_cases();
        return;
    }
    int ns = find_param(&g_m, "n_fft");
    CORRUPT("param key unterminated", memset(prm(c, 3)->key, 'x', PK_KEY));
    CORRUPT("param key empty", prm(c, 3)->key[0] = 0);
    CORRUPT("bytes after a param key", prm(c, 3)->key[PK_KEY - 1] = 'x');
    CORRUPT("a param twice", memcpy(prm(c, 4)->key, prm(c, 3)->key, PK_KEY));
    CORRUPT("param kind 3", prm(c, 3)->kind = 3);
    CORRUPT("param kind huge", prm(c, 3)->kind = 0xFFFFFFFFu);
    CORRUPT("an int where a float is", prm(c, find_param(&g_m, "preemph"))->kind = PK_PARAM_U32);
    CORRUPT("a signed int where an unsigned is", prm(c, ns)->kind = PK_PARAM_I32);
    CORRUPT("sample rate 8000", prm(c, find_param(&g_m, "sample_rate"))->v.u = 8000);
    CORRUPT("n_fft not a power of two", prm(c, ns)->v.u = 500);
    CORRUPT("n_fft 32", prm(c, ns)->v.u = 32);
    CORRUPT("win_length past n_fft", prm(c, find_param(&g_m, "win_length"))->v.u = 513);
    CORRUPT("hop_length 0", prm(c, find_param(&g_m, "hop_length"))->v.u = 0);
    CORRUPT("d_model not a multiple of 32", prm(c, find_param(&g_m, "d_model"))->v.u = 48);
    CORRUPT("heads that do not divide d_model", prm(c, find_param(&g_m, "n_heads"))->v.u = 3);
    CORRUPT("heads narrower than a panel", prm(c, find_param(&g_m, "n_heads"))->v.u = 8);
    CORRUPT("preemph NaN", prm(c, find_param(&g_m, "preemph"))->v.f = NAN);
    CORRUPT("preemph 2", prm(c, find_param(&g_m, "preemph"))->v.f = 2.0f);
    CORRUPT("ln_eps negative", prm(c, find_param(&g_m, g_cohere ? "rms_eps" : "ln_eps"))->v.f = -1e-5f);
    CORRUPT("ln_eps 0", prm(c, find_param(&g_m, g_cohere ? "rms_eps" : "ln_eps"))->v.f = 0.0f);
    CORRUPT("log_guard 0", prm(c, find_param(&g_m, "log_guard"))->v.f = 0.0f);
    CORRUPT("ln_eps infinite", prm(c, find_param(&g_m, g_cohere ? "rms_eps" : "ln_eps"))->v.f = INFINITY);
    CORRUPT("n_layers 0", prm(c, find_param(&g_m, "n_layers"))->v.u = 0);
    CORRUPT("n_layers one more than the tensors", prm(c, find_param(&g_m, "n_layers"))->v.u++);
    CORRUPT("a param missing", prm(c, find_param(&g_m, "hop_length"))->key[9] = 'x');
    {
        model e = g_m;
        e.p[e.np] = e.p[5];
        e.np++;
        expect_invalid("a param twice, the copy added", &e);
        e = g_m;
        e.p[e.np] = e.p[0];
        strcpy(e.p[e.np].key, "flavour");
        e.np++;
        expect_model("a param this build does not know", &e, 0);
    }
    if (g_cohere)
        cohere_param_cases();
    else if (g_diar)
        diar_param_cases();
    else
        tdt_param_cases();
}

static void descriptor_cases(void) {
    const int last = g_m.nt - 1;
    CORRUPT("tensor name unterminated", memset(dsc(c, 7)->name, 'x', PK_NAME));
    CORRUPT("tensor name empty", dsc(c, 7)->name[0] = 0);
    CORRUPT("bytes after a tensor name", dsc(c, 7)->name[PK_NAME - 1] = 'x');
    CORRUPT("a tensor twice", memcpy(dsc(c, 8)->name, dsc(c, 7)->name, PK_NAME));
    CORRUPT("type 2", dsc(c, 7)->type = 2);        /* a Cohere file's tables', which tensor 7 is not */
    CORRUPT("type 3", dsc(c, 7)->type = 3);        /* bf16, the CTC head's, with float32's bytes */
    /* and with bf16's: a type outside a Cohere file, in one not the CTC head's */
    CORRUPT("bf16 for a float32 tensor", (dsc(c, 7)->type = PK_BF16, dsc(c, 7)->bytes /= 2));
    CORRUPT("type 4", dsc(c, 7)->type = 4);
    CORRUPT("type huge", dsc(c, 7)->type = 0xFFFFFFFFu);
    CORRUPT("ndim 0", dsc(c, 7)->ndim = 0);
    CORRUPT("ndim 3", dsc(c, 7)->ndim = 3);
    CORRUPT("a vector of two dims",
            dsc(c, find_tensor(&g_m, g_embed ? "stem.b" : g_diar ? "rope.freq" : (g_cohere || g_gigaam) ? "enc.rope" : "pos.freq"))->dims[1] = 2);
    CORRUPT("dim 0", dsc(c, 7)->dims[0] = 0);
    CORRUPT("second dim 0", dsc(c, find_tensor(&g_m, g_embed ? "spec.mel" : "mel.fb"))->dims[1] = 0);
    CORRUPT("offset misaligned", dsc(c, 7)->offset += 4);
    CORRUPT("offset in the tables", dsc(c, 0)->offset = 64);
    CORRUPT("offset before the data", dsc(c, 0)->offset = hdr(c)->data_off - 64);
    CORRUPT("offset past the end", dsc(c, 7)->offset = (uint64_t)1 << 40);
    CORRUPT("offset at the end", dsc(c, last)->offset = (hdr(c)->file_bytes + 63) & ~(uint64_t)63);
    CORRUPT("bytes one element short", dsc(c, 7)->bytes -= 4);
    CORRUPT("bytes past the end", dsc(c, last)->bytes += 64);
    CORRUPT("dims and bytes that wrap", (dsc(c, 7)->dims[0] = 0x80000000u,
                                         dsc(c, 7)->dims[1] = 0x80000000u, dsc(c, 7)->bytes = 0));
    CORRUPT("dims whose product wraps 32 bits",
            (dsc(c, 7)->dims[0] = 0x10000u, dsc(c, 7)->dims[1] = 0x10000u,
             dsc(c, 7)->bytes = (uint64_t)4 << 32));
    CORRUPT("bytes huge", dsc(c, 7)->bytes = UINT64_MAX - 3);
    CORRUPT("reserved word 0", dsc(c, 7)->reserved[0] = 1);
    CORRUPT("reserved word 1", dsc(c, 7)->reserved[1] = 1);
    CORRUPT("tensors overlap", dsc(c, 8)->offset = dsc(c, 7)->offset);
    CORRUPT("tensors overlap by a block", dsc(c, 9)->offset = dsc(c, 8)->offset + 64);
    CORRUPT("the last two overlap", dsc(c, last)->offset = dsc(c, last - 1)->offset);
}

/* the vocabulary's fields in a built file: n, off[n+1], type[n], text, np, punct */
static unsigned char *v_off(unsigned char *c, uint32_t i) { return voc(c) + 4 + 4 * (size_t)i; }
static unsigned char *v_type(unsigned char *c, uint32_t i) {
    return voc(c) + 4 + 4 * ((size_t)rd32(voc(c)) + 1) + i;
}
static unsigned char *v_text(unsigned char *c, uint32_t i) {
    uint32_t n = rd32(voc(c));
    return voc(c) + 4 + 4 * ((size_t)n + 1) + n + rd32(v_off(c, i));
}
static unsigned char *v_np(unsigned char *c) { return v_text(c, rd32(voc(c))); }

/* the first piece whose text starts with these bytes */
static uint32_t piece_with(unsigned char *c, const char *lead) {
    uint32_t n = rd32(voc(c));
    for (uint32_t i = 0; i < n; i++)
        if (rd32(v_off(c, i + 1)) - rd32(v_off(c, i)) >= strlen(lead)
            && !memcmp(v_text(c, i), lead, strlen(lead)))
            return i;
    printf("pkfcheck: no piece starts with %s\n", lead);
    exit(2);
}

static void vocab_cases(void) {
    size_t n;
    unsigned char *c0 = fresh(&n);
    const uint32_t N = rd32(voc(c0));
    const uint32_t euro = piece_with(c0, "\xE2\x82\xAC"), acute = piece_with(c0, "\xE2\x96\x81\xC3\xA9");
    const uint32_t emoji = piece_with(c0, "\xE2\x96\x81\xF0\x9F");
    unsigned char *c0b = c0;
    CORRUPT("vocabulary count 0", wr32(voc(c), 0));
    CORRUPT("vocabulary count past the limit", wr32(voc(c), (1u << 20) + 1));
    CORRUPT("vocabulary count huge", wr32(voc(c), 0xFFFFFFFFu));
    CORRUPT("vocabulary count one more", wr32(voc(c), N + 1));
    CORRUPT("vocabulary count one fewer", wr32(voc(c), N - 1));
    CORRUPT("vocabulary count past its size", wr32(voc(c), (uint32_t)hdr(c)->vocab_size));
    CORRUPT("first offset 1", wr32(v_off(c, 0), 1));
    CORRUPT("offsets backward", wr32(v_off(c, 5), rd32(v_off(c, 6)) + 1));
    CORRUPT("last offset past the end", wr32(v_off(c, N), 0xFFFFFFF0u));
    CORRUPT("last offset one more", wr32(v_off(c, N), rd32(v_off(c, N)) + 1));
    CORRUPT("piece type 0", *v_type(c, 9) = 0);
    CORRUPT("piece type 6 (bytes)", *v_type(c, 9) = 6);
    CORRUPT("piece type 255", *v_type(c, 9) = 255);
    CORRUPT("a byte that is never UTF-8", v_text(c, euro)[1] = 0xFF);
    CORRUPT("an overlong form", memcpy(v_text(c, euro), "\xE0\x80\x80", 3));
    CORRUPT("a surrogate", memcpy(v_text(c, euro), "\xED\xA0\x80", 3));
    CORRUPT("a character cut short", v_text(c, acute)[4] = 'A');
    CORRUPT("past U+10FFFF", memcpy(v_text(c, emoji) + 3, "\xF4\x90\x80\x80", 4));
    CORRUPT("a NUL in a piece", v_text(c, 9)[0] = 0);
    CORRUPT("punctuation one byte more", wr32(v_np(c), rd32(v_np(c)) + 1));
    CORRUPT("punctuation one byte fewer", wr32(v_np(c), rd32(v_np(c)) - 1));
    CORRUPT("punctuation huge", wr32(v_np(c), 0xFFFFFFFFu));
    if (!g_cohere && !g_gigaam) {    /* whose file has no punctuation */
        CORRUPT("punctuation not UTF-8", v_np(c)[4 + rd32(v_np(c)) - 1] = 0xFF);
        CORRUPT("a NUL in the punctuation", v_np(c)[4] = 0);
    } else if (g_cohere) {
        /* a byte piece is one byte, and any byte: a piece of three is none */
        CORRUPT("a byte piece of three bytes", *v_type(c, euro) = PK_PIECE_BYTE);
    }
    if (g_haas)
        CORRUPT("a byte piece of three bytes", *v_type(c, euro) = PK_PIECE_BYTE);
    {
        /* one piece fewer, the vocab param left at the old count */
        model e = g_m;
        size_t vn = g_m.vocab_n;
        unsigned char *v = malloc(vn);
        memcpy(v, g_m.vocab, vn);
        /* drop the last piece: count, its offset and its type and text */
        uint32_t cnt = rd32(v), text = rd32(v + 4 + 4 * cnt), last = rd32(v + 4 + 4 * (cnt - 1));
        size_t head = 4 + 4 * ((size_t)cnt + 1) + cnt;
        unsigned char *w = calloc(1, vn);
        size_t k = 0;
        wr32(w, cnt - 1);
        k = 4;
        memcpy(w + k, v + 4, 4 * (size_t)cnt);                    /* off[0..cnt-1] */
        k += 4 * (size_t)cnt;
        memcpy(w + k, v + 4 + 4 * ((size_t)cnt + 1), cnt - 1);    /* type[0..cnt-2] */
        k += cnt - 1;
        memcpy(w + k, v + head, last);                            /* text of pieces 0..cnt-2 */
        k += last;
        memcpy(w + k, v + head + text, vn - head - text);         /* np and punct */
        k += vn - head - text;
        e.vocab = w;
        e.vocab_n = k;
        expect_model("one piece fewer than the vocab param", &e, 0);
        free(v);
        free(w);
    }
    free(c0b);
}

static void meta_cases(void) {
    CORRUPT("metadata unterminated", c[hdr(c)->meta_off + hdr(c)->meta_size - 1] = 'x');
    CORRUPT("metadata empty key", c[hdr(c)->meta_off] = 0);
    CORRUPT("metadata not UTF-8", c[hdr(c)->meta_off + 2] = 0xC0);
    {
        static const char empty_key[] = "\0tiny\0";
        model e0 = g_m;
        e0.meta = (const unsigned char *)empty_key;
        e0.meta_n = sizeof empty_key - 1;
        expect_invalid("metadata whose one key is empty", &e0);
        static const char odd[] = "family\0tiny\0source\0";
        model e = g_m;
        e.meta = (const unsigned char *)odd;
        e.meta_n = sizeof odd - 1;
        expect_model("metadata key with no value", &e, 0);
        static const char empty_value[] = "family\0\0";
        e.meta = (const unsigned char *)empty_value;
        e.meta_n = sizeof empty_value - 1;
        expect_model("metadata with an empty value", &e, !g_cohere && !g_gigaam && !g_haas);
    }
    /* pktito_min: a file made for a later release is refused by its
     * number, and one whose number is no version; the first of two wins
     * nothing, each is read */
    static const char *MIN[] = { "999.0.0", "0.10", "1.2.3.4", "1.2.x", "", "1000.0.0", "0.9.9 ", "v1.0.0" };
    for (size_t i = 0; i <= sizeof MIN / sizeof *MIN; i++) {
        const char *v = i < sizeof MIN / sizeof *MIN ? MIN[i] : "0.0.1";
        unsigned char *meta = malloc(g_m.meta_n + 64);
        memcpy(meta, g_m.meta, g_m.meta_n);
        const size_t n = g_m.meta_n + (size_t)sprintf((char *)meta + g_m.meta_n, "pktito_min%c%s", 0, v) + 1;
        model e = g_m;
        e.meta = meta;
        e.meta_n = n;
        char what[64];
        snprintf(what, sizeof what, "pktito_min \"%s\"", v);
        if (i < sizeof MIN / sizeof *MIN)
            expect_invalid(what, &e);
        else
            expect_model(what, &e, 1);
        free(meta);
    }
    /* a Cohere file without one of what it must say, or with a digest
     * that is none */
    static const char *NEED[] = { "languages", "license", "source_sha256", "pktito_min" };
    for (size_t i = 0; (g_cohere || g_gigaam || g_haas) && i < 5; i++) {
        unsigned char *meta = malloc(g_m.meta_n + 1);
        size_t n = 0;
        for (size_t at = 0; at < g_m.meta_n;) {
            const char *k = (const char *)g_m.meta + at, *v = k + strlen(k) + 1;
            const size_t len = strlen(k) + strlen(v) + 2;
            if (i == 4 || strcmp(k, NEED[i])) {
                memcpy(meta + n, k, len);
                if (i == 4 && !strcmp(k, "source_sha256"))
                    meta[n + strlen(k) + 1] = 'G';
                n += len;
            }
            at += len;
        }
        model e = g_m;
        e.meta = meta;
        e.meta_n = n;
        char what[64];
        snprintf(what, sizeof what, i < 4 ? "a Cohere file with no %s" : "a source_sha256 that is not hex", i < 4 ? NEED[i] : "");
        expect_invalid(what, &e);
        free(meta);
    }
}

/* a float tensor's element i set to v */
static void poke(unsigned char *c, int t, size_t i, float v) {
    memcpy(c + dsc(c, t)->offset + 4 * i, &v, 4);
}

static void engine_cases(const pk_model *m, int deep);
static void diar_engine_cases(const pk_model *m, int deep);
static void embed_engine_cases(const pk_model *m, int deep);
static void embed_meaning_cases(void);
static void speakers_cases(const pk_model *m);

static void meaning_cases(void) {
    model e;
    static const char *drop[] = { "l1.att.k", "l0.ff1.up.scale", "mel.window", "vad.head.b",
                                  "dec.embed", "joint.out.b", "sub.out.w", "pos.freq" };
    for (size_t i = 0; i < sizeof drop / sizeof drop[0]; i++) {
        e = g_m;
        int k = find_tensor(&e, drop[i]);
        memmove(&e.t[k], &e.t[k + 1], (size_t)(e.nt - k - 1) * sizeof e.t[0]);
        e.nt--;
        char what[96];
        snprintf(what, sizeof what, "no %s", drop[i]);
        expect_model(what, &e, 0);
    }
    e = g_m;
    e.t[e.nt] = e.t[find_tensor(&g_m, "pos.freq")];
    strcpy(e.t[e.nt].name, "extra.w");
    e.nt++;
    expect_model("a tensor that is not the model's", &e, 0);
    e = g_m;
    e.t[e.nt] = e.t[find_tensor(&g_m, "pos.freq")];
    e.nt++;
    expect_invalid("a tensor twice, the copy added", &e);

    /* shapes and types, byte-valid */
    int conv0 = find_tensor(&g_m, "sub.conv0.w");
    CORRUPT("a shape transposed", (dsc(c, conv0)->dims[0] = g_m.t[conv0].d1,
                                   dsc(c, conv0)->dims[1] = g_m.t[conv0].d0));
    {
        int nw = find_tensor(&g_m, "l0.ff1.norm.w");
        e = g_m;
        e.t[nw].type = PK_Q8;            /* the same element count, as int8 */
        e.t[nw].bytes /= 4;
        expect_model("an int8 vector where a float one is", &e, 0);
        int qm = find_tensor(&g_m, "l0.att.q");
        e = g_m;
        unsigned char *wide = calloc(g_m.t[qm].bytes, 4);
        e.t[qm].type = PK_F32;
        e.t[qm].data = wide;
        e.t[qm].bytes *= 4;
        expect_model("a float matrix where an int8 one is", &e, 0);
        free(wide);
        int sc = find_tensor(&g_m, "l0.att.q.scale");
        e = g_m;
        e.t[sc].d0 /= 2;
        e.t[sc].bytes /= 2;
        expect_model("a scale for half the rows", &e, 0);
    }
    /* values that are not finite, and tables that are not what they say */
    static const struct { const char *name; size_t at; float v; } bad[] = {
        { "l0.ff1.norm.w", 3, NAN }, { "l1.out.norm.b", 63, INFINITY }, { "l0.att.q.scale", 5, NAN },
        { "mel.fb", 300, -INFINITY }, { "vad.lstm.wx", 1000, NAN }, { "dec.embed", 17, NAN },
        { "joint.out.b", 0, NAN }, { "pos.freq", 2, INFINITY }, { "sub.conv0.b", 1, NAN },
        { "l1.conv.dw", 8, NAN },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, find_tensor(&g_m, bad[i].name), bad[i].at, bad[i].v);
        char what[96];
        snprintf(what, sizeof what, "%g in %s", bad[i].v, bad[i].name);
        expect(what, c, n, 0);
        free(c);
    }
    static const char *tables[] = { "mel.fft.cos", "mel.fft.sin", "vad.fft.cos", "vad.fft.sin",
                                    "vad.stft.window" };
    for (size_t i = 0; i < sizeof tables / sizeof tables[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        int t = find_tensor(&g_m, tables[i]);
        float v;
        memcpy(&v, c + dsc(c, t)->offset + 12, 4);
        poke(c, t, 3, v + 1e-3f);
        char what[96];
        snprintf(what, sizeof what, "a wrong value in %s", tables[i]);
        expect(what, c, n, 0);
        free(c);
    }
    CORRUPT("a finite position frequency above one",
            poke(c, find_tensor(&g_m, "pos.freq"), 0, 0x1.fffffep+127f));
    {
        /* Every stored float is finite, but hostile weights may overflow
         * intermediate arithmetic. They must not make a narrowing conversion
         * undefined or let its result escape an activation buffer. */
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, find_tensor(&g_m, "sub.conv0.w"), 0, 0x1.fffffep+127f);
        char err[256] = "";
        pk_model *m = pk_model_from_bytes(c, n, err, sizeof err);
        g_cases++;
        if (!m) {
            FAIL("a finite extreme weight: %s", err);
        } else {
            engine_cases(m, 0);
            pk_model_free(m);
        }
        free(c);
    }
}

/* The diarizer's file: a tensor missing, extra, of another shape or type,
 * a value that is not finite or a table that is not what it says; a
 * vocabulary, which a diarizer's file has none of; and weights whose
 * arithmetic overflows, which must still run */
static void diar_meaning_cases(void) {
    model e;
    static const char *drop[] = { "l1.att.k", "l0.ff.up.scale", "mel.window", "rope.freq", "stack",
                                  "embed_norm.w", "final_norm.b", "up.b", "head.out", "sil" };
    for (size_t i = 0; i < sizeof drop / sizeof drop[0]; i++) {
        e = g_m;
        int k = find_tensor(&e, drop[i]);
        memmove(&e.t[k], &e.t[k + 1], (size_t)(e.nt - k - 1) * sizeof e.t[0]);
        e.nt--;
        char what[96];
        snprintf(what, sizeof what, "no %s", drop[i]);
        expect_model(what, &e, 0);
    }
    e = g_m;
    e.t[e.nt] = e.t[find_tensor(&g_m, "sil")];
    strcpy(e.t[e.nt].name, "extra.w");
    e.nt++;
    expect_model("a tensor that is not the model's", &e, 0);
    e = g_m;
    e.t[e.nt] = e.t[find_tensor(&g_m, "sil")];
    e.nt++;
    expect_invalid("a tensor twice, the copy added", &e);
    {
        /* a recognizer's vocabulary, which a diarizer has no use for */
        static const unsigned char vocab[] = {
            2, 0, 0, 0,  0, 0, 0, 0,  4, 0, 0, 0,  5, 0, 0, 0,  1, 1,
            0xE2, 0x96, 0x81, 'a', 'b',  1, 0, 0, 0, '.' };
        e = g_m;
        e.vocab = vocab;
        e.vocab_n = sizeof vocab;
        expect_model("a diarizer's file with a vocabulary", &e, 0);
    }

    int up = find_tensor(&g_m, "up");
    CORRUPT("a shape transposed", (dsc(c, up)->dims[0] = g_m.t[up].d1, dsc(c, up)->dims[1] = g_m.t[up].d0));
    {
        int nw = find_tensor(&g_m, "l0.att.norm.w");
        e = g_m;
        e.t[nw].type = PK_Q8;
        e.t[nw].bytes /= 4;
        expect_model("an int8 vector where a float one is", &e, 0);
        int qm = find_tensor(&g_m, "l0.att.q");
        e = g_m;
        unsigned char *wide = calloc(g_m.t[qm].bytes, 4);
        e.t[qm].type = PK_F32;
        e.t[qm].data = wide;
        e.t[qm].bytes *= 4;
        expect_model("a float matrix where an int8 one is", &e, 0);
        free(wide);
        int sc = find_tensor(&g_m, "l0.att.q.scale");
        e = g_m;
        e.t[sc].d0 /= 2;
        e.t[sc].bytes /= 2;
        expect_model("a scale for half the rows", &e, 0);
    }
    static const struct { const char *name; size_t at; float v; } bad[] = {
        { "l0.att.norm.w", 3, NAN }, { "l1.ff.norm.b", 63, INFINITY }, { "l0.att.q.scale", 5, NAN },
        { "mel.fb", 300, -INFINITY }, { "rope.freq", 2, INFINITY }, { "stack.scale", 1, NAN },
        { "up.b", 9, NAN }, { "head.out.b", 0, NAN }, { "sil", 7, NAN }, { "l1.ff.down.b", 2, -INFINITY },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, find_tensor(&g_m, bad[i].name), bad[i].at, bad[i].v);
        char what[96];
        snprintf(what, sizeof what, "%g in %s", bad[i].v, bad[i].name);
        expect(what, c, n, 0);
        free(c);
    }
    static const char *tables[] = { "mel.fft.cos", "mel.fft.sin" };
    for (size_t i = 0; i < sizeof tables / sizeof tables[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        int t = find_tensor(&g_m, tables[i]);
        float v;
        memcpy(&v, c + dsc(c, t)->offset + 12, 4);
        poke(c, t, 3, v + 1e-3f);
        char what[96];
        snprintf(what, sizeof what, "a wrong value in %s", tables[i]);
        expect(what, c, n, 0);
        free(c);
    }
    {
        /* the rotary frequencies: each within 2 ulp of the float that
         * theta^(-i/n) rounds to (core/model.c, check_rope), in (0, 1] */
        int rf = find_tensor(&g_m, "rope.freq");
        const float theta = g_m.p[find_param(&g_m, "rope_theta")].v.f;
        const float want = (float)pow((double)theta, -3.0 / g_m.t[rf].d0);
        const float up2 = nextafterf(nextafterf(want, 1), 1), up3 = nextafterf(up2, 1);
        CORRUPT("a rotary frequency 3 ulp off", poke(c, rf, 3, up3));
        CORRUPT("a rotary frequency above one", poke(c, rf, 0, 1.5f));
        CORRUPT("a rotary frequency of zero", poke(c, rf, 5, 0.0f));
        CORRUPT("a negative rotary frequency", poke(c, rf, 1, -want));
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, rf, 3, up2);
        expect("a rotary frequency 2 ulp off", c, n, 1);
        free(c);
    }
    /* finite and extreme: the arithmetic overflows to infinity and NaN,
     * which quantizing makes zeros and the cut's scores take as silence;
     * the engine must run, the probabilities in [0, 1] or NaN */
    static const struct { const char *name; size_t at; } extreme[] = {
        { "stack.scale", 0 }, { "l0.ff.norm.w", 1 }, { "sil", 0 }, { "up.b", 3 }, { "head.out.b", 1 },
    };
    for (size_t i = 0; i < sizeof extreme / sizeof extreme[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, find_tensor(&g_m, extreme[i].name), extreme[i].at, 0x1.fffffep+127f);
        char err[256] = "";
        pk_model *m = pk_model_from_bytes(c, n, err, sizeof err);
        g_cases++;
        if (!m) {
            FAIL("a finite extreme value in %s: %s", extreme[i].name, err);
        } else {
            diar_engine_cases(m, 0);
            pk_model_free(m);
        }
        free(c);
    }
}

/* 1 if name is an encoder's tensor, as tools/piquito_tools/pkf.py's
 * is_encoder has it: the subsampling's, or a layer's; in GigaAM's, the
 * frontend's, the stacks', a layer's but for its FiLM weights, the
 * rotation, the output norm, and the fusion's but for its language columns
 * and bias, which make the language's vectors an NPU's encoder takes */
static int encoder_tensor(const char *name) {
    const size_t head = strcspn(name, ".");
    const int layer = head > 1 && name[0] == 'l' && strspn(name + 1, "0123456789") == head - 1;
    if (g_gigaam) {
        const int stack = head > 1 && name[0] == 's' && strspn(name + 1, "0123456789") == head - 1;
        return (head == 2 && !strncmp(name, "fe", 2)) || (head == 3 && !strncmp(name, "enc", 3)) || stack
            || !strncmp(name, "fusion.w0_x", 11) || !strncmp(name, "fusion.w1", 9)
            || !strncmp(name, "fusion.b1", 9) || (layer && strncmp(name + head, ".film.", 6));
    }
    return (head == 3 && !strncmp(name, "sub", 3)) || layer;
}

/* The slim file (piquito-tools slim): the tiny model without its encoder's
 * tensors, and the param encoder_coreml 1. A build with ANE=1 or QNN=1
 * loads it, and with no accelerator's encoder given runs nothing:
 * pk_asr_run returns -1; with QNN=1 the NPU asked for with no compiled
 * graph's file is refused before QNN's libraries are looked for. A build
 * with neither refuses the file, saying it is a slim one. Every build
 * refuses the param with another value or kind, and a slim file that
 * holds an encoder's tensor or lacks another of the model's: in GigaAM's,
 * the weights the language's vectors are made of among them. */
static void slim_cases(void) {
    model s = g_m;
    s.nt = 0;
    for (int i = 0; i < g_m.nt; i++)
        if (!encoder_tensor(g_m.t[i].name))
            s.t[s.nt++] = g_m.t[i];
    memset(&s.p[s.np], 0, sizeof s.p[0]);
    strcpy(s.p[s.np].key, "encoder_coreml");
    s.p[s.np].kind = PK_PARAM_U32;
    s.p[s.np].v.u = 1;
    s.np++;
#if defined(PK_ANE) || defined(PK_QNN)
    {
        size_t n;
        unsigned char *p = build(&s, &n);
        char err[256] = "";
        pk_model *m = pk_model_from_bytes(p, n, err, sizeof err);
        g_cases++;
        if (!m) {
            FAIL("a slim file: %s", err);
        } else {
            static float x[16000];
            for (size_t i = 0; i < sizeof x / sizeof x[0]; i++)
                x[i] = 0.1f * sinf(0.05f * (float)i);
            pk_asr *a = pk_asr_new(m, 2);
            pk_heard t;
            g_cases++;
            if (pk_model_has_encoder(m))
                FAIL("a slim file: an encoder of its own");
            else if (!a || pk_asr_run(a, x, sizeof x / sizeof x[0], NULL, &t) != -1)
                FAIL("a slim file with no accelerator's encoder: pk_asr_run did not refuse");
#ifdef PK_QNN
            g_cases++;
            if (a && pk_asr_use_qnn(a, 1, NULL, err, sizeof err) != -1)
                FAIL("a slim file, the NPU with no compiled graph's file: not refused");
#endif
            pk_asr_free(a);
            pk_model_free(m);
        }
        free(p);
        pk_model *full = pk_model_from_bytes(g_file, g_n, err, sizeof err);
        g_cases++;
        if (!full || !pk_model_has_encoder(full))
            FAIL("the tiny model: no encoder of its own");
        /* GigaAM's NPU encoder takes the language's vectors, which the slim
         * file makes as the full one does */
        if (g_gigaam && full) {
            p = build(&s, &n);
            pk_model *sm = pk_model_from_bytes(p, n, err, sizeof err);
            g_cases++;
            if (!sm || !pk_gigaam_cond_len(sm) || pk_gigaam_cond_len(sm) != pk_gigaam_cond_len(full))
                FAIL("a slim file: its language input %u long, the full file's %u",
                     sm ? (unsigned)pk_gigaam_cond_len(sm) : 0, (unsigned)pk_gigaam_cond_len(full));
            pk_model_free(sm);
            free(p);
        }
        pk_model_free(full);
    }
#else
    expect_model("a slim file, in a build without ANE=1 or QNN=1", &s, 0);
    {
        size_t n;
        unsigned char *p = build(&s, &n);
        char err[256] = "";
        pk_model *m = pk_model_from_bytes(p, n, err, sizeof err);
        g_cases++;
        if (m || !strstr(err, "slim model file"))
            FAIL("a slim file, in a build without ANE=1 or QNN=1: refused as %s, not as a slim file",
                 m ? "nothing" : err);
        pk_model_free(m);
        free(p);
    }
#endif
    /* the chip a slim file's graph is fetched for (pk_qnn_chip): none in a
     * build without QNN=1, nor where QNN finds no NPU, as on a PC, each
     * with why; on a phone PIQUITO_QNN_TARGET's five numbers */
    {
        char chip[64] = "", why[256] = "";
        unsigned v[5];
        g_cases++;
        if (pk_qnn_chip(chip, sizeof chip, why, sizeof why) == 0
                ? sscanf(chip, "%u,%u,%u,%u,%u", &v[0], &v[1], &v[2], &v[3], &v[4]) != 5
                : !why[0])
            FAIL("pk_qnn_chip: neither a chip nor why (\"%s\")", chip);
    }
    model e = s;
    e.p[e.np - 1].v.u = 2;
    expect_model("encoder_coreml 2", &e, 0);
    e = s;
    e.p[e.np - 1].kind = PK_PARAM_F32;
    e.p[e.np - 1].v.f = 1;
    expect_model("encoder_coreml a float", &e, 0);
    static const char *keep_tdt[] = { "l1.att.k", "l1.att.k.scale", "sub.conv0.b", NULL };
    static const char *keep_ga[] = { "fe.c1.w", "fe.out.w.scale", "s0.proj", "s1.res_scale", "l0.att.qk",
                                     "l1.ff2.dn.scale", "enc.rope", "enc.out_norm", "fusion.w0_x",
                                     "fusion.w1", "fusion.b1", NULL };
    for (const char **k = g_gigaam ? keep_ga : keep_tdt; *k; k++) {
        e = s;
        e.t[e.nt++] = g_m.t[find_tensor(&g_m, *k)];
        char what[96];
        snprintf(what, sizeof what, "a slim file with %s", *k);
        expect_model(what, &e, 0);
    }
    static const char *drop_tdt[] = { "dec.embed", "joint.out.w", "pos.freq", "mel.fb", "vad.lstm.b", NULL };
    static const char *drop_ga[] = { "dec.embed", "dec.l0.wh", "joint.out.w", "mel.fb", "mel.window",
                                     "vad.lstm.b", "lang.embed", "l0.film.w", "l2.film.b", "fusion.w0_l",
                                     "fusion.b0", NULL };
    for (const char **d = g_gigaam ? drop_ga : drop_tdt; *d; d++) {
        e = s;
        int k = find_tensor(&e, *d);
        memmove(&e.t[k], &e.t[k + 1], (size_t)(e.nt - k - 1) * sizeof e.t[0]);
        e.nt--;
        char what[96];
        snprintf(what, sizeof what, "a slim file without %s", *d);
        expect_model(what, &e, 0);
    }
}

/* -------------------------------------------------------- the NPU's graph --- */

#ifdef PK_QNN
/* A compiled graph's file (docs/MEMORY_SAFETY.md, "The NPU's graph
 * file"): its header as that describes it, 616 bytes, little-endian, then
 * QNN's binary, which pk_qnn_check never reads, so a few bytes stand for
 * it */
typedef struct {
    char magic[32], key[176], chip[32], made[64], built[64], names[6][16];
    uint32_t id[6], rank[6], dims[6][4];
    uint64_t bytes;
} graph_head;
_Static_assert(sizeof(graph_head) == 616, "the graph file's header");

#define GRAPH_BIN 40

/* the header of m's graph for T0 frames, compiled for chip: its key the
 * model's checkpoint and converter from its metadata, else digest, its
 * data's SHA-256. GigaAM's (docs/MEMORY_SAFETY.md) has a magic of its own
 * and its five inputs: the features, the masks at 10, 20 and 40 ms, and
 * the language's vectors */
static void graph_write(graph_head *h, const pk_model *m, const uint8_t digest[32], uint32_t T0,
                        const char *chip) {
    const uint32_t T1 = (T0 + 1) / 2, T2 = (T1 + 1) / 2, T3 = (T2 + 1) / 2;
    const uint32_t shape[6][4] = { { 1, T0, m->n_mels, 1 }, { 1, T1, 1, 1 }, { 1, T2, 1, 1 },
                                   { T3, 1 },               { 1, 1, T3 },    { T3, m->d_model } };
    const uint32_t ga_shape[6][4] = { { 1, T0, m->n_mels, 1 }, { 1, T0, 1, 1 },
                                      { 1, T1, 1, 1 },         { T2, 1 },
                                      { 1, m->ga ? pk_gigaam_cond_len(m) : 0 }, { T2, m->d_model } };
    static const uint32_t rank[6] = { 4, 4, 4, 2, 3, 2 }, ga_rank[6] = { 4, 4, 4, 2, 2, 2 };
    memset(h, 0, sizeof *h);
    strcpy(h->magic, m->ga ? "pktito-qnn-gigaam 1" : "pktito-qnn-graph 2");
    const char *src = pk_model_meta(m, "source_sha256"), *conv = pk_model_meta(m, "converter");
    if (src && conv) {
        snprintf(h->key, sizeof h->key, "%s %s %u %u", src, conv, T0, m->n_layers);
    } else {
        char hex[65];
        for (int i = 0; i < 32; i++)
            snprintf(hex + 2 * i, 3, "%02x", digest[i]);
        snprintf(h->key, sizeof h->key, "%s %u %u", hex, T0, m->n_layers);
    }
    snprintf(h->chip, sizeof h->chip, "%s", chip);
    strcpy(h->made, "piquito 0.1.0 pkfcheck");
    strcpy(h->built, "v2.51.0.260929181845");
    for (int k = 0; k < 6; k++) {
        snprintf(h->names[k], sizeof h->names[k], "t%d", k < 5 ? k : 5522);
        h->id[k] = k < 5 ? (uint32_t)k + 1 : 3398;
        h->rank[k] = m->ga ? ga_rank[k] : rank[k];
        memcpy(h->dims[k], m->ga ? ga_shape[k] : shape[k], sizeof shape[k]);
    }
    h->bytes = GRAPH_BIN;
}

/* pk_qnn_check on the first n bytes of h, in a file of size bytes: taken
 * (want 1) or refused with a reason (want 0). The n bytes are a buffer of
 * their own, so that a check that read past them is ASan's to see */
static void expect_graph(const char *what, const pk_model *m, uint32_t frames, const char *chip,
                         const graph_head *h, size_t n, uint64_t size, int want) {
    unsigned char *p = malloc(n ? n : 1);
    memcpy(p, h, n);
    char err[256] = "";
    g_cases++;
    const int taken = pk_qnn_check(m, frames, chip, p, n, size, err, sizeof err) == 0;
    if (taken != want)
        FAIL("%s: %s", what, taken ? "taken" : err);
    else if (!taken && !err[0])
        FAIL("%s: refused without a reason", what);
    free(p);
}

/* The checks before QNN sees a graph's binary, on the tiny model's graph:
 * the header taken whole; cut at every length; and each field wrong, one
 * at a time, in a way only its own check refuses - the magic and the key
 * a bit off anywhere, the strings unterminated or with a byte after their
 * end, another Hexagon's chip, a name empty or another's, an id another's,
 * each rank and dim off, and the binary's size against what follows the
 * header, and past 4 GiB with the file to match */
static void graph_cases(void) {
    char err[256], what[96];
    pk_model *m = pk_model_from_bytes(g_file, g_n, err, sizeof err);
    g_cases++;
    if (!m) {
        FAIL("the tiny model, for its graph: %s", err);
        return;
    }
    static const char chip[] = "57,75,8,1,0";
    const uint64_t size = sizeof(graph_head) + GRAPH_BIN;
    graph_head h0, h;
    graph_write(&h0, m, g_m.digest, 3072, chip);
#define GRAPH(why, on, stmt) do { h = h0; stmt; expect_graph(why, m, 0, on, &h, sizeof h, size, 0); } while (0)

    expect_graph("a graph", m, 0, chip, &h0, sizeof h0, size, 1);
    expect_graph("a graph, where QNN names no chip", m, 0, NULL, &h0, sizeof h0, size, 1);
    expect_graph("a graph, on another SoC of its Hexagon", m, 0, "99,75,8,1,0", &h0, sizeof h0, size, 1);
    h = h0;
    memset(h.chip, 0, sizeof h.chip);
    expect_graph("a graph that names no chip", m, 0, chip, &h, sizeof h, size, 1);
    GRAPH("a graph of another Hexagon's", "69,79,8,1,0", (void)0);

    for (size_t n = 0; n < sizeof h0; n++)
        expect_graph("a header cut short", m, 0, chip, &h0, n, n, 0);
    expect_graph("a header cut short of the file", m, 0, chip, &h0, sizeof h0 - 1, size, 0);
    expect_graph("a header longer than its file", m, 0, chip, &h0, sizeof h0, sizeof h0 - 1, 0);
    expect_graph("a binary a byte short", m, 0, chip, &h0, sizeof h0, size - 1, 0);
    expect_graph("a binary a byte long", m, 0, chip, &h0, sizeof h0, size + 1, 0);

    for (size_t i = 0; i < sizeof h0.magic; i++)
        GRAPH("the magic a bit off", chip, h.magic[i] ^= 1);
    GRAPH("graph 1's magic", chip, h.magic[17] = '1');
    /* a Parakeet graph for a GigaAM model, and GigaAM's for Parakeet's */
    GRAPH("the other recognizer's magic", chip,
          memset(h.magic, 0, sizeof h.magic);
          strcpy(h.magic, m->ga ? "pktito-qnn-graph 2" : "pktito-qnn-gigaam 1"));
    for (size_t i = 0; i < sizeof h0.key; i++)
        GRAPH("the key a bit off", chip, h.key[i] ^= 1);
    /* GigaAM's graph with another sigmoid's form (PIQUITO_QNN_SIGMOID,
     * npu/qnn.c) is another graph, and its key says so */
    if (m->ga) {
        GRAPH("a GigaAM graph of another sigmoid's form", chip,
              strncat(h.key, " native", sizeof h.key - strlen(h.key) - 1));
    }
    graph_write(&h, m, g_m.digest, 3000, chip);
    expect_graph("a graph for 3000 frames, read for 3072", m, 0, chip, &h, sizeof h, size, 0);
    expect_graph("a graph for 3000 frames, read for 3000", m, 3000, chip, &h, sizeof h, size, 1);

    GRAPH("the chip unterminated", NULL, memset(h.chip, '7', sizeof h.chip));
    GRAPH("the chip with a byte after it", NULL, h.chip[sizeof h.chip - 1] = '7');
    GRAPH("made unterminated", chip, memset(h.made, 'x', sizeof h.made));
    GRAPH("made with a byte after it", chip, h.made[sizeof h.made - 1] = 'x');
    GRAPH("built unterminated", chip, memset(h.built, 'x', sizeof h.built));
    GRAPH("built with a byte after it", chip, h.built[sizeof h.built - 1] = 'x');

    for (int k = 0; k < 6; k++) {
        snprintf(what, sizeof what, "input or output %d's name empty", k);
        GRAPH(what, chip, memset(h.names[k], 0, sizeof h.names[k]));
        snprintf(what, sizeof what, "input or output %d's name unterminated", k);
        GRAPH(what, chip, memset(h.names[k], 'n', sizeof h.names[k]));
        snprintf(what, sizeof what, "input or output %d's name with a byte after it", k);
        GRAPH(what, chip, h.names[k][sizeof h.names[k] - 1] = 'n');
        for (int j = 0; j < k; j++) {
            snprintf(what, sizeof what, "input or output %d with %d's name", k, j);
            GRAPH(what, chip, memcpy(h.names[k], h.names[j], sizeof h.names[k]));
            snprintf(what, sizeof what, "input or output %d with %d's id", k, j);
            GRAPH(what, chip, h.id[k] = h.id[j]);
        }
        const uint32_t r = h0.rank[k], ranks[] = { 0, r - 1, r + 1, 5, UINT32_MAX };
        for (size_t i = 0; i < sizeof ranks / sizeof ranks[0]; i++) {
            snprintf(what, sizeof what, "input or output %d of rank %u", k, ranks[i]);
            GRAPH(what, chip, h.rank[k] = ranks[i]);
        }
        for (int j = 0; j < 4; j++) {
            const uint32_t v = h0.dims[k][j], vs[] = { v + 1, v ? v - 1 : 2, UINT32_MAX };
            for (size_t i = 0; i < sizeof vs / sizeof vs[0]; i++) {
                snprintf(what, sizeof what, "input or output %d's dim %d %u, not %u", k, j, vs[i], v);
                GRAPH(what, chip, h.dims[k][j] = vs[i]);
            }
        }
    }

    GRAPH("a binary of no bytes", chip, h.bytes = 0);
    GRAPH("a binary a byte shorter than the file's", chip, h.bytes = GRAPH_BIN - 1);
    GRAPH("a binary a byte longer than the file's", chip, h.bytes = GRAPH_BIN + 1);
    GRAPH("a binary of 2^64 - 1 bytes", chip, h.bytes = UINT64_MAX);
    h = h0;
    h.bytes = 0;
    expect_graph("a header alone that says so", m, 0, chip, &h, sizeof h, sizeof h, 0);
    h.bytes = (uint64_t)1 << 32;
    expect_graph("a binary of 4 GiB, the file to match", m, 0, chip, &h, sizeof h, sizeof h + h.bytes, 0);
    h.bytes = ((uint64_t)1 << 32) - 1;
    expect_graph("a binary of 4 GiB less a byte, the file to match", m, 0, chip, &h, sizeof h,
                 sizeof h + h.bytes, 1);

    /* a model keyed by its checkpoint and converter, as the converter
     * writes it: its graph taken, and one keyed by its data refused */
    static const char named[] = "source_sha256\0"
                                "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff\0"
                                "converter\0piquito-tools 0.1.0 pkfcheck\0";
    unsigned char *meta = malloc(g_m.meta_n + sizeof named - 1);
    memcpy(meta, g_m.meta, g_m.meta_n);
    memcpy(meta + g_m.meta_n, named, sizeof named - 1);
    model e = g_m;
    e.meta = meta;
    e.meta_n = g_m.meta_n + sizeof named - 1;
    size_t n;
    unsigned char *p = build(&e, &n);
    pk_model *mk = pk_model_from_bytes(p, n, err, sizeof err);
    g_cases++;
    if (!mk || !pk_model_meta(mk, "converter")) {
        FAIL("the tiny model with its checkpoint and converter: %s", mk ? "no converter" : err);
    } else {
        graph_write(&h, mk, g_m.digest, 3072, chip);
        expect_graph("a graph keyed by its model's checkpoint", mk, 0, chip, &h, sizeof h, size, 1);
        expect_graph("a graph keyed by the data, of a model with a checkpoint", mk, 0, chip, &h0, sizeof h0,
                     size, 0);
    }
    pk_model_free(mk);
    free(p);
    free(meta);
    pk_model_free(m);
#undef GRAPH
}

typedef struct {
    char magic[32], key[176], chip[32], made[64], built[64];
    uint32_t n_out, pad;
    char names[8][16];
    uint32_t id[8], rank[8], dims[8][4];
    uint64_t bytes;
} cohere_graph_head;
_Static_assert(sizeof(cohere_graph_head) == 704, "Cohere graph file header");

static void cohere_graph_write(cohere_graph_head *h, const pk_model *m, const uint8_t digest[32],
                               uint32_t T0, const char *chip) {
    const uint32_t T1 = (T0 + 1) / 2, T2 = (T1 + 1) / 2, T3 = (T2 + 1) / 2;
    const uint32_t shape[6][4] = { { 1, T0, m->n_mels, 1 }, { 1, T1, 1, 1 }, { 1, T2, 1, 1 },
                                   { T3, 1 },               { 1, 1, T3 },    { T3, m->d_model } };
    static const uint32_t rank[6] = { 4, 4, 4, 2, 3, 2 };
    const uint32_t n_out = (m->co && m->co->has_align) ? 3u : 1u;
    memset(h, 0, sizeof *h);
    strcpy(h->magic, "pktito-qnn-cohere 1");
    const char *src = pk_model_meta(m, "source_sha256"), *conv = pk_model_meta(m, "converter");
    if (src && conv) {
        snprintf(h->key, sizeof h->key, "%s %s %u %u", src, conv, T0, m->n_layers);
    } else {
        char hex[65];
        for (int i = 0; i < 32; i++)
            snprintf(hex + 2 * i, 3, "%02x", digest[i]);
        snprintf(h->key, sizeof h->key, "%s %u %u", hex, T0, m->n_layers);
    }
    snprintf(h->chip, sizeof h->chip, "%s", chip);
    strcpy(h->made, "piquito 0.1.0 pkfcheck");
    strcpy(h->built, "v2.51.0.260929181845");
    h->n_out = n_out;
    h->pad = 0;
    for (uint32_t k = 0; k < 5u + n_out; k++) {
        const uint32_t idx = k < 5u ? k : 5u;
        snprintf(h->names[k], sizeof h->names[k], "t%u", k < 5u ? k : 5500u + k);
        h->id[k] = k < 5u ? k + 1u : 3300u + k;
        h->rank[k] = rank[idx];
        memcpy(h->dims[k], shape[idx], sizeof shape[idx]);
    }
    h->bytes = GRAPH_BIN;
}

static void expect_cohere_graph(const char *what, const pk_model *m, uint32_t frames, const char *chip,
                                const cohere_graph_head *h, size_t n, uint64_t size, int want) {
    unsigned char *p = malloc(n ? n : 1);
    memcpy(p, h, n);
    char err[256] = "";
    g_cases++;
    const int taken = pk_qnn_check(m, frames, chip, p, n, size, err, sizeof err) == 0;
    if (taken != want)
        FAIL("%s: %s", what, taken ? "taken" : err);
    else if (!taken && !err[0])
        FAIL("%s: refused without a reason", what);
    free(p);
}

static void cohere_graph_cases(void) {
    char err[256], what[96];
    pk_model *m = pk_model_from_bytes(g_file, g_n, err, sizeof err);
    g_cases++;
    if (!m) {
        FAIL("the tiny Cohere model, for its graph: %s", err);
        return;
    }
    static const char chip[] = "88,81,8,1,1";
    const uint64_t size = sizeof(cohere_graph_head) + GRAPH_BIN;
    cohere_graph_head h0, h;
    cohere_graph_write(&h0, m, g_m.digest, 3072, chip);
    const uint32_t nio = 5u + h0.n_out;
#define CGRAPH(why, on, stmt) do { h = h0; stmt; expect_cohere_graph(why, m, 0, on, &h, sizeof h, size, 0); } while (0)

    expect_cohere_graph("a Cohere graph", m, 0, chip, &h0, sizeof h0, size, 1);
    expect_cohere_graph("a Cohere graph, where QNN names no chip", m, 0, NULL, &h0, sizeof h0, size, 1);
    expect_cohere_graph("a Cohere graph, on another SoC of its Hexagon", m, 0, "87,81,8,1,0", &h0, sizeof h0, size, 1);
    h = h0;
    memset(h.chip, 0, sizeof h.chip);
    expect_cohere_graph("a Cohere graph that names no chip", m, 0, chip, &h, sizeof h, size, 1);
    CGRAPH("a Cohere graph of another Hexagon's", "69,79,8,1,0", (void)0);

    for (size_t n = 0; n < sizeof h0; n++)
        expect_cohere_graph("a Cohere header cut short", m, 0, chip, &h0, n, n, 0);
    expect_cohere_graph("a Cohere header cut short of the file", m, 0, chip, &h0, sizeof h0 - 1, size, 0);
    expect_cohere_graph("a Cohere header longer than its file", m, 0, chip, &h0, sizeof h0, sizeof h0 - 1, 0);
    expect_cohere_graph("a Cohere binary a byte short", m, 0, chip, &h0, sizeof h0, size - 1, 0);
    expect_cohere_graph("a Cohere binary a byte long", m, 0, chip, &h0, sizeof h0, size + 1, 0);

    CGRAPH("a Cohere graph with pad nonzero", chip, h.pad = 1);
    CGRAPH("a Cohere graph with n_out 0", chip, h.n_out = 0);
    CGRAPH("a Cohere graph with n_out 2", chip, h.n_out = 2);
    CGRAPH("a Cohere graph with wrong n_out", chip, h.n_out = h0.n_out == 3u ? 1u : 3u);
    CGRAPH("Parakeet magic on a Cohere graph", chip, memset(h.magic, 0, sizeof h.magic); strcpy(h.magic, "pktito-qnn-graph 2"));
    for (size_t i = 0; i < sizeof h0.magic; i++)
        CGRAPH("Cohere magic a bit off", chip, h.magic[i] ^= 1);
    for (size_t i = 0; i < sizeof h0.key; i++)
        CGRAPH("Cohere key a bit off", chip, h.key[i] ^= 1);
    cohere_graph_write(&h, m, g_m.digest, 3000, chip);
    expect_cohere_graph("a Cohere graph for 3000 frames, read for 3072", m, 0, chip, &h, sizeof h, size, 0);
    expect_cohere_graph("a Cohere graph for 3000 frames, read for 3000", m, 3000, chip, &h, sizeof h, size, 1);

    for (uint32_t k = 0; k < nio; k++) {
        snprintf(what, sizeof what, "Cohere io %u name empty", k);
        CGRAPH(what, chip, memset(h.names[k], 0, sizeof h.names[k]));
        snprintf(what, sizeof what, "Cohere io %u name unterminated", k);
        CGRAPH(what, chip, memset(h.names[k], 'n', sizeof h.names[k]));
        for (uint32_t j = 0; j < k; j++) {
            snprintf(what, sizeof what, "Cohere io %u dup name %u", k, j);
            CGRAPH(what, chip, memcpy(h.names[k], h.names[j], sizeof h.names[k]));
            snprintf(what, sizeof what, "Cohere io %u dup id %u", k, j);
            CGRAPH(what, chip, h.id[k] = h.id[j]);
        }
        snprintf(what, sizeof what, "Cohere io %u wrong rank", k);
        CGRAPH(what, chip, h.rank[k] = h0.rank[k] + 1);
        snprintf(what, sizeof what, "Cohere io %u wrong dim 0", k);
        CGRAPH(what, chip, h.dims[k][0] = h0.dims[k][0] + 1);
    }

    CGRAPH("Cohere binary 0 bytes", chip, h.bytes = 0);
    CGRAPH("Cohere binary short", chip, h.bytes = GRAPH_BIN - 1);
    CGRAPH("Cohere binary long", chip, h.bytes = GRAPH_BIN + 1);
    h = h0;
    h.bytes = (uint64_t)1 << 32;
    expect_cohere_graph("Cohere binary 4 GiB", m, 0, chip, &h, sizeof h, sizeof h + h.bytes, 0);
    h.bytes = ((uint64_t)1 << 32) - 1;
    expect_cohere_graph("Cohere binary 4 GiB - 1", m, 0, chip, &h, sizeof h, sizeof h + h.bytes, 1);

    pk_model_free(m);
#undef CGRAPH
}
#endif

/* ------------------------------------------------------------- the engine --- */

/* 1 if s[0..n) is well-formed UTF-8 */
static int utf8_ok(const unsigned char *s, size_t n) {
    for (size_t i = 0; i < n;) {
        unsigned c = s[i];
        size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        if (!len || len > n - i)
            return 0;
        for (size_t j = 1; j < len; j++)
            if ((s[i + j] & 0xC0) != 0x80)
                return 0;
        i += len;
    }
    return 1;
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (uint32_t)((g_rng * 0x2545F4914F6CDD1Dull) >> 32);
}

/* a recording: a tone that comes and goes, and noise. The sine is
 * core/vmath.h's, not libm's, whose last bits differ between platforms: a
 * random model's transcript of this follows them, and with it the number
 * of cases the text checks make, which should be the same everywhere. */
static float *audio(size_t n) {
    float *x = malloc((n ? n : 1) * sizeof *x);
    for (size_t i = 0; i < n; i++) {
        float on = (i / 8000) % 3 ? 1.0f : 0.01f, sn, cs;
        pk_sincosf((float)i * 0.05f, &sn, &cs);
        x[i] = 0.3f * on * sn + 0.05f * ((float)(rnd() >> 8) / 16777216.0f - 0.5f);
    }
    return x;
}

/* the text of a run, whole and cut at every size up to it */
static void text_checks(const pk_model *m, const pk_ftok *t, long nt, const char *what) {
    size_t len = pk_ftext(m, t, (size_t)nt, NULL, 0);
    char *full = malloc(len + 1);
    g_cases++;
    if (pk_ftext(m, t, (size_t)nt, full, len + 1) != len || strlen(full) != len
        || !utf8_ok((const unsigned char *)full, len)) {
        FAIL("%s: the text is not %zu bytes of UTF-8", what, len);
        free(full);
        return;
    }
    char *cut = malloc(len + 2);
    for (size_t cap = 1; cap <= len + 1; cap += 1 + cap / 8) {
        memset(cut, 0x7F, len + 2);
        pk_ftext(m, t, (size_t)nt, cut, cap);
        size_t k = strlen(cut);
        g_cases++;
        if (k >= cap || memcmp(cut, full, k) || !utf8_ok((const unsigned char *)cut, k)
            || (cap > len && k != len) || cut[cap] != 0x7F)
            FAIL("%s: the text cut to %zu bytes", what, cap);
    }
    free(cut);
    free(full);
}

/* What was heard, whole: its text UTF-8 of the length it says, each word
 * a stretch of the text after the last word's, with its tokens and their
 * times; every token in a word */
static int heard_whole(const pk_heard *h, const char *what) {
    g_cases++;
    if (!h->text || strlen(h->text) != h->text_len || !utf8_ok((const unsigned char *)h->text, h->text_len)) {
        FAIL("%s: what was heard has no text of its length in UTF-8", what);
        return 0;
    }
    long tok = 0;
    int32_t at = 0;
    for (long i = 0; i < h->n_words; i++) {
        const pk_word *w = &h->words[i];
        g_cases++;
        if (w->text < at || w->len < 0 || (size_t)w->text + (size_t)w->len > h->text_len || w->tok != tok || w->ntok <= 0
            || w->tok + w->ntok > h->n_toks || w->start < 0 || w->said < w->start || w->end < w->said
            || !utf8_ok((const unsigned char *)h->text + w->text, (size_t)w->len)) {
            FAIL("%s: word %ld of what was heard", what, i);
            return 0;
        }
        at = w->text + w->len;
        tok += w->ntok;
    }
    g_cases++;
    if (tok != h->n_toks) {
        FAIL("%s: %ld of %ld tokens are in words", what, tok, h->n_toks);
        return 0;
    }
    return 1;
}

static void run(pk_asr *a, const pk_model *m, const float *x, size_t n, const char *what) {
    pk_heard h;
    long nt = pk_asr_run(a, x, n, NULL, &h);
    g_cases++;
    if (nt < 0 || nt != h.n_toks) {
        FAIL("%s: pk_asr_run failed", what);
        return;
    }
    pk_ftok *t = malloc(((size_t)nt + 1) * sizeof *t);
    for (long i = 0; i < nt; i++) {
        if (h.toks[i].id < 0 || h.toks[i].id >= (int32_t)m->vocab || h.toks[i].start < 0
            || h.toks[i].end < h.toks[i].start) {
            FAIL("%s: token %ld is %d from %d to %d", what, i, h.toks[i].id, h.toks[i].start, h.toks[i].end);
            free(t);
            return;
        }
        t[i] = (pk_ftok){ h.toks[i].id, 0, 0 };
    }
    if (heard_whole(&h, what))
        text_checks(m, t, nt, what);
    free(t);
}

static void engine_cases(const pk_model *m, int deep) {
    static const size_t lengths[] = { 0, 1, 159, 160, 161, 319, 320, 1279, 1280, 1281, 16000,
                                      3 * 16000 + 17 };
    for (int threads = 1; threads <= (deep ? 3 : 1); threads += 2) {
        pk_asr *a = pk_asr_new(m, threads);
        g_cases++;
        if (!a) {
            FAIL("pk_asr_new with %d threads", threads);
            return;
        }
        for (size_t i = 0; i < sizeof lengths / sizeof lengths[0]; i++) {
            if (!deep && lengths[i] > 16000)
                continue;
            float *x = audio(lengths[i]);
            char what[64];
            snprintf(what, sizeof what, "%zu samples, %d threads", lengths[i], threads);
            run(a, m, x, lengths[i], what);
            free(x);
        }
        if (deep) {
            /* samples that are not finite: read as 0 */
            float *x = audio(8000);
            for (size_t i = 0; i < 8000; i += 97) x[i] = i % 2 ? NAN : -INFINITY;
            run(a, m, x, 8000, "NaN and infinite samples");
            free(x);
            /* finite and huge, as a float WAV may hold: the power spectrum
             * overflows to infinity and the log-mels to NaN, which the
             * subsampling's first ReLU makes 0 on every backend, so nothing
             * that is not finite reaches an int8 quantizer (UBSan, under
             * check-sanitize, would see the conversion) */
            x = audio(16000);
            for (size_t i = 0; i < 16000; i += 7) x[i] = i % 2 ? 1e30f : -3e38f;
            run(a, m, x, 16000, "samples of 1e30");
            free(x);
            /* longer, then shorter again, through the same transcriber */
            x = audio(5 * 16000);
            run(a, m, x, 5 * 16000, "five seconds");
            run(a, m, x, 1000, "a short one after a long one");
            free(x);
        }
        pk_asr_free(a);
    }
    if (!deep)
        return;
    if (g_haas) {
        pk_model_caps caps;
        pk_model_caps_get(m, &caps);
        pk_ask clean = { .style = PK_STYLE_CLEAN };
        pk_ask bad_lang = { .language = "ja" };
        pk_ask bad_ctx = { .context = "東京" };
        char err[256] = "";
        float *cx = audio(3 * 16000);
        pk_asr *a1 = pk_asr_new(m, 1), *a3 = pk_asr_new(m, 3);
        pk_heard h1 = { 0 }, h3 = { 0 };
        g_cases++;
        if (caps.task != PK_TASK_ASR || strcmp(caps.family, "haas-tdt")
            || caps.styles != ((1u << PK_STYLE_VERBATIM) | (1u << PK_STYLE_CLEAN))
            || !caps.fast_mode || !caps.word_times || !caps.streams
            || pk_asr_check(m, &clean, err, sizeof err) != 0
            || pk_asr_check(m, &bad_lang, err, sizeof err) != -1 || !err[0]
            || pk_asr_check(m, &bad_ctx, err, sizeof err) != -1 || !err[0]
            || !a1 || !a3
            || pk_asr_run(a1, cx, 3 * 16000, &clean, &h1) < 0
            || pk_asr_run(a3, cx, 3 * 16000, &clean, &h3) < 0
            || h1.n_toks != h3.n_toks || h1.text_len != h3.text_len
            || memcmp(h1.text, h3.text, h1.text_len))
            FAIL("Haas caps or --clean parity across 1 and 3 threads");
        pk_asr_free(a1);
        pk_asr_free(a3);
        free(cx);
    }
    size_t len;
    const char *p;
    p = pk_piece(m, -1, &len);
    g_cases++;
    if (len || !p) FAIL("pk_piece(-1)");
    p = pk_piece(m, (int32_t)m->vocab, &len);
    g_cases++;
    if (len || !p) FAIL("pk_piece(vocab)");
    p = pk_piece(m, 5, &len);
    g_cases++;
    if (!len || !utf8_ok((const unsigned char *)p, len)) FAIL("pk_piece(5)");

    /* every piece, alone and in runs, through the text */
    pk_ftok t[64];
    for (uint32_t i = 0; i < m->vocab; i++) {
        t[0].id = (int32_t)i;
        t[0].frame = t[0].dur = 0;
        text_checks(m, t, 1, "a piece alone");
    }
    for (int rep = 0; rep < 200; rep++) {
        int k = 1 + (int)(rnd() % 64);
        for (int i = 0; i < k; i++) {
            t[i].id = (int32_t)(rnd() % (m->vocab + 2)) - 1;   /* and ids past both ends */
            t[i].frame = t[i].dur = 0;
        }
        text_checks(m, t, k, "random pieces");
    }

    /* the VAD over a recording with samples that are not finite or huge */
    size_t frames = 300;
    float *x = audio(frames * PK_VAD_SAMPLES), *probs = malloc(frames * sizeof *probs);
    for (size_t i = 0; i < frames * PK_VAD_SAMPLES; i += 1009)
        x[i] = i % 3 == 0 ? NAN : i % 3 == 1 ? 1e30f : -INFINITY;
    pk_vad *v = pk_vad_new(m);
    g_cases++;
    if (!v) {
        FAIL("pk_vad_new");
    } else {
        pk_vad_probs(v, x, frames, probs);
        for (size_t i = 0; i < frames; i++)
            if (!(probs[i] >= 0 && probs[i] <= 1)) {
                FAIL("VAD frame %zu: %g", i, probs[i]);
                break;
            }
        pk_vad_reset(v);
        float p1 = pk_vad_prob(v, x);
        g_cases++;
        if (memcmp(&p1, &probs[0], sizeof p1))
            FAIL("a frame alone is not the batch's first frame");
        pk_seg_params sp;
        pk_seg_defaults(&sp);
        sp.max_speech_s = 2.0;
        size_t cap = 2 * frames + 1;
        pk_seg *seg = malloc(cap * sizeof *seg);
        size_t ns = pk_segments(probs, frames, 16000, (int64_t)(frames * PK_VAD_SAMPLES), &sp, seg, cap);
        pk_seg *ch = malloc((2 * ns + 2 + frames * PK_VAD_SAMPLES / (3 * 16000)) * sizeof *ch);
        const pk_audio X = pk_audio_floats(x, frames * PK_VAD_SAMPLES);
        const long lc = pk_chunks(&X, seg, ns, 3 * 16000, ch);
        g_cases++;
        if (lc < 0)
            FAIL("pk_chunks: %ld", lc);
        const size_t nc = lc > 0 ? (size_t)lc : 0;
        for (size_t i = 0; i < nc; i++) {
            g_cases++;
            if (ch[i].start < 0 || ch[i].end > (int64_t)(frames * PK_VAD_SAMPLES) || ch[i].end <= ch[i].start
                || ch[i].end - ch[i].start > 3 * 16000 || (i && ch[i].start < ch[i - 1].end))
                FAIL("chunk %zu of %zu: %lld .. %lld", i, nc, (long long)ch[i].start, (long long)ch[i].end);
        }
        free(seg);
        free(ch);
    }
    pk_vad_free(v);
    free(x);
    free(probs);
}

/* ------------------------------------------------------ the diarizer --- */

typedef struct {
    int64_t next;                 /* the row that should come next */
    size_t S, cap;
    float *keep;                  /* the rows, [cap][S], or NULL */
    int strict;                   /* every probability in [0, 1]; else NaN may be too */
    int bad;                      /* 1 out of order, 2 a probability outside, 4 past cap */
    int64_t stop;                 /* stop once this many rows have come, or -1 */
} diar_sink;

static int diar_rows(void *arg, int64_t row, size_t n, const float *p) {
    diar_sink *k = arg;
    if (row != k->next || !n)
        k->bad |= 1;
    for (size_t i = 0; i < n * k->S; i++)
        if (!(p[i] >= 0 && p[i] <= 1) && (k->strict || p[i] == p[i]))
            k->bad |= 2;
    if (k->keep && row >= 0 && (size_t)row + n <= k->cap)
        memcpy(k->keep + (size_t)row * k->S, p, n * k->S * sizeof *p);
    else if (k->keep)
        k->bad |= 4;
    k->next = row + (int64_t)n;
    return k->stop >= 0 && k->next >= k->stop;
}

/* the rows n samples make: a row every stack / upsample feature frames,
 * a part of one counting */
static int64_t diar_nrows(const pk_model *m, size_t n) {
    const int64_t T0 = (int64_t)(n / m->hop);
    return (T0 * m->dw.upsample + m->dw.stack - 1) / m->dw.stack;
}

/* x[0..n) through d, whole (piece 0) or fed in pieces, its rows into keep
 * (if not NULL): 0, or 1 having said what went wrong */
static int diar_run(pk_diar *d, const pk_model *m, const float *x, size_t n, size_t piece, int strict,
                    float *keep, const char *what) {
    diar_sink k = { 0, (size_t)pk_model_speakers(m), (size_t)diar_nrows(m, n), keep, strict, 0, -1 };
    int rc = 0;
    if (!piece)
        rc = pk_diar_run(d, x, n, diar_rows, &k);
    else {
        for (size_t i = 0; i < n && !rc; i += piece)
            rc = pk_diar_feed(d, x + i, n - i < piece ? n - i : piece, diar_rows, &k);
        if (!rc)
            rc = pk_diar_finish(d, diar_rows, &k);
    }
    g_cases++;
    if (rc || k.bad || k.next != diar_nrows(m, n)) {
        FAIL("%s: returned %d, %lld rows of %lld%s", what, rc, (long long)k.next, (long long)diar_nrows(m, n),
             k.bad & 1 ? ", out of order" : k.bad & 2 ? ", a probability outside [0, 1]"
             : k.bad & 4 ? ", past the end" : "");
        return 1;
    }
    return 0;
}

static void same_rows(const float *a, const float *b, size_t n, const char *what) {
    g_cases++;
    if (memcmp(a, b, n * sizeof *a))
        FAIL("%s: not the same bits", what);
}

static void diar_engine_cases(const pk_model *m, int deep) {
    const size_t S = (size_t)pk_model_speakers(m);
    if (!deep) {
        /* a model a flip or an extreme value made: it must run */
        static const size_t lengths[] = { 0, 161, 2 * 16000 };
        pk_diar *d = pk_diar_new(m, 1);
        g_cases++;
        if (!d) {
            FAIL("pk_diar_new");
            return;
        }
        for (size_t i = 0; i < sizeof lengths / sizeof lengths[0]; i++) {
            float *x = audio(lengths[i]);
            char what[64];
            snprintf(what, sizeof what, "%zu samples", lengths[i]);
            diar_run(d, m, x, lengths[i], 0, 0, NULL, what);
            free(x);
        }
        pk_diar_free(d);
        return;
    }
    g_cases += 4;
    if (pk_diar_new(NULL, 1) || pk_model_speakers(NULL))
        FAIL("a diarizer of no model");
    pk_asr *a = pk_asr_new(m, 1);
    if (a)
        FAIL("a transcriber of the diarizer's model");
    pk_asr_free(a);
    if (pk_model_speakers(m) != (int)m->dw.n_spk)
        FAIL("pk_model_speakers: %d", pk_model_speakers(m));
    if (pk_model_frame_seconds(m) != (double)m->dw.stack * m->hop / ((double)m->dw.upsample * m->sample_rate))
        FAIL("pk_model_frame_seconds: %g", pk_model_frame_seconds(m));

    pk_diar *d1 = pk_diar_new(m, 1), *d3 = pk_diar_new(m, 3);
    g_cases++;
    if (!d1 || !d3) {
        FAIL("pk_diar_new");
        pk_diar_free(d1);
        pk_diar_free(d3);
        return;
    }
    /* every length round a row's, a chunk's and a chunk's context's edges:
     * the same bits on one thread and three, and fed in pieces of 1, 7,
     * 1000 and 4096 samples */
    const size_t chunk = (size_t)m->dw.chunk_len * m->dw.stack * m->hop;
    const size_t ctx = (size_t)m->dw.chunk_right * m->dw.stack * m->hop;
    const size_t lengths[] = { 0, 1, 159, 160, 161, 319, 320, 321, 639, 640, 641, chunk - 1, chunk,
                               chunk + 1, chunk + ctx - 1, chunk + ctx, chunk + ctx + 1, 16000, 2 * 16000,
                               6 * 16000 + 17 };
    static const size_t pieces[] = { 1, 7, 1000, 4096 };
    for (size_t i = 0; i < sizeof lengths / sizeof lengths[0]; i++) {
        const size_t n = lengths[i], rows = (size_t)diar_nrows(m, n) * S;
        float *x = audio(n), *r1 = malloc((rows ? rows : 1) * sizeof *r1), *r = malloc((rows ? rows : 1) * sizeof *r);
        char what[96];
        snprintf(what, sizeof what, "%zu samples", n);
        if (!diar_run(d1, m, x, n, 0, 1, r1, what)) {
            snprintf(what, sizeof what, "%zu samples, three threads", n);
            if (!diar_run(d3, m, x, n, 0, 1, r, what))
                same_rows(r1, r, rows, what);
            for (size_t j = 0; j < sizeof pieces / sizeof pieces[0]; j++) {
                if (pieces[j] == 1 && n > 2 * 16000)
                    continue;
                snprintf(what, sizeof what, "%zu samples in pieces of %zu", n, pieces[j]);
                if (!diar_run(j % 2 ? d3 : d1, m, x, n, pieces[j], 1, r, what))
                    same_rows(r1, r, rows, what);
            }
        }
        free(x);
        free(r1);
        free(r);
    }

    /* going back: a state saved between pieces, loaded into the other
     * diarizer and fed the samples from where it says, hands over the rest
     * of the rows, the same bits; and fed a recording that is the same to
     * the end of the saved chunk's context and another after, that
     * recording's */
    {
        const size_t n = 6 * 16000 + 17, rows = (size_t)diar_nrows(m, n), R = n / rows;
        float *x = audio(n), *y = malloc(n * sizeof *y), *r1 = malloc(rows * S * sizeof *r1);
        float *ry = malloc(rows * S * sizeof *ry), *r = malloc(rows * S * sizeof *r);
        void *st = malloc(pk_diar_state_size(d1));
        diar_run(d1, m, x, n, 0, 1, r1, "a recording to go back in");
        int64_t seen = -1;
        for (size_t at = 0; at < n; at += 1000) {
            diar_sink k = { 0, S, rows, NULL, 1, 0, -1 };
            pk_diar_reset(d1);
            for (size_t i = 0; i <= at; i += 1000)
                pk_diar_feed(d1, x + i, n - i < 1000 ? n - i : 1000, diar_rows, &k);
            if (k.next == seen)          /* no chunk since the last state tried */
                continue;
            seen = k.next;
            char what[96];
            g_cases++;
            if (pk_diar_save(d1, st) > pk_diar_state_size(d1))
                FAIL("pk_diar_save: more than pk_diar_state_size");
            /* a state with more cache, or more FIFO, than the diarizer has
             * room for (another model's) is refused, not written past it:
             * its counts follow the int64 of where the next chunk starts */
            enum { COUNTS = 64 + 8 };       /* past the model's id and the int64 */
            for (int field = 0; field < 2; field++) {
                const uint32_t big = 0xffffffffu, keep = ((const uint32_t *)((const char *)st + COUNTS))[field];
                memcpy((char *)st + COUNTS + 4 * field, &big, 4);
                g_cases++;
                if (pk_diar_load(d3, st) != -1)
                    FAIL("pk_diar_load: a state with more %s than there is room for", field ? "FIFO" : "cache");
                memcpy((char *)st + COUNTS + 4 * field, &keep, 4);
            }
            /* and a state of another model's, by the id it begins with */
            ((char *)st)[17] ^= 1;
            g_cases++;
            if (pk_diar_load(d3, st) != -1)
                FAIL("pk_diar_load: another model's state");
            ((char *)st)[17] ^= 1;
            for (int other = 0; other < 2; other++) {
                /* the same to the end of the last chunk's context, then the recording backwards */
                const size_t same = (size_t)k.next * R + ctx + m->n_fft;
                const float *src = x, *want = r1;
                if (other) {
                    for (size_t i = 0; i < n; i++)
                        y[i] = i < same ? x[i] : x[n - 1 - i];
                    snprintf(what, sizeof what, "another recording after %lld rows", (long long)k.next);
                    if (diar_run(d1, m, y, n, 0, 1, ry, what))
                        continue;
                    src = y, want = ry;
                }
                const int64_t from = pk_diar_load(d3, st);
                diar_sink k3 = { k.next, S, rows, r, 1, 0, -1 };
                snprintf(what, sizeof what, "a state after %lld rows, %s", (long long)k.next,
                         other ? "another recording after it" : "the same recording");
                g_cases++;
                if (from < 0 || (size_t)from > n || (size_t)from > (size_t)k.next * R) {
                    FAIL("%s: pk_diar_load says sample %lld", what, (long long)from);
                    continue;
                }
                int rc = pk_diar_feed(d3, src + from, n - (size_t)from, diar_rows, &k3);
                if (!rc)
                    rc = pk_diar_finish(d3, diar_rows, &k3);
                if (rc || k3.bad || k3.next != (int64_t)rows)
                    FAIL("%s: returned %d, to row %lld of %zu", what, rc, (long long)k3.next, rows);
                else
                    same_rows(want + (size_t)k.next * S, r + (size_t)k.next * S, (rows - (size_t)k.next) * S, what);
            }
        }
        pk_diar_reset(d1);
        free(x), free(y), free(r1), free(ry), free(r), free(st);
    }

    /* short speakers held (core/hold.c): the plain run's rows, the same
     * bits, where no one was held or joined; what it says it held is inside
     * the recording, to a speaker the model has or none, and a speaker is
     * joined to itself or an earlier one; on one thread and three alike */
    {
        static const size_t lengths[] = { 0, 161, 6 * 16000 + 17, 200 * 16000 };
        for (size_t i = 0; i < sizeof lengths / sizeof lengths[0]; i++) {
            const size_t n = lengths[i], rows = (size_t)diar_nrows(m, n);
            float *x = audio(n), *r1 = malloc((rows ? rows : 1) * S * sizeof *r1);
            const pk_audio au = pk_audio_floats(x, n);
            pk_held h1 = { 0 }, h3 = { 0 };
            char what[96];
            snprintf(what, sizeof what, "%zu samples, short speakers held", n);
            g_cases++;
            if (pk_diar_run_held(d1, m, &au, &h1) || pk_diar_run_held(d3, m, &au, &h3)) {
                FAIL("%s: pk_diar_run_held failed", what);
            } else if (h1.rows != rows || h3.rows != rows || h1.n_held != h3.n_held || h1.again != h3.again) {
                FAIL("%s: %zu and %zu rows of %zu, %zu and %zu held", what, h1.rows, h3.rows, rows, h1.n_held,
                     h3.n_held);
            } else {
                int plain = !h1.n_held;
                for (size_t k = 0; k < h1.n_held; k++)
                    if (h1.held[k].start < 0 || h1.held[k].end <= h1.held[k].start || h1.held[k].end > (int64_t)n
                        || h1.held[k].speaker < -1 || h1.held[k].speaker >= (int32_t)S
                        || h1.held[k].start != h3.held[k].start || h1.held[k].end != h3.held[k].end
                        || h1.held[k].speaker != h3.held[k].speaker)
                        FAIL("%s: held stretch %zu", what, k);
                for (size_t k = 0; k < S; k++) {
                    if (h1.joined[k] < 0 || h1.joined[k] > (int32_t)k || h1.joined[k] != h3.joined[k])
                        FAIL("%s: speaker %zu joined to %d", what, k, h1.joined[k]);
                    plain &= h1.joined[k] == (int32_t)k;
                }
                same_rows(h1.p, h3.p, rows * S, what);
                if (plain && !diar_run(d1, m, x, n, 0, 1, r1, what))
                    same_rows(r1, h1.p, rows * S, what);
            }
            pk_held_free(&h1);
            pk_held_free(&h3);
            free(x), free(r1);
        }
    }

    /* samples that are not finite are heard as 0 */
    const size_t n = 2 * 16000, rows = (size_t)diar_nrows(m, n) * S;
    float *x = audio(n), *z = malloc(n * sizeof *z), *r1 = malloc(rows * sizeof *r1), *r = malloc(rows * sizeof *r);
    memcpy(z, x, n * sizeof *z);
    for (size_t i = 0; i < n; i += 97) {
        x[i] = i % 3 == 0 ? NAN : i % 3 == 1 ? INFINITY : -INFINITY;
        z[i] = 0;
    }
    if (!diar_run(d1, m, z, n, 0, 1, r1, "zeros where the next has NaN")
        && !diar_run(d1, m, x, n, 0, 1, r, "NaN and infinite samples"))
        same_rows(r1, r, rows, "NaN and infinite samples, against zeros there");
    /* finite and huge: the power spectrum overflows, and quantizing makes
     * those blocks zeros */
    for (size_t i = 0; i < n; i += 7)
        x[i] = i % 2 ? 1e30f : -3e38f;
    diar_run(d3, m, x, n, 0, 1, NULL, "samples of 1e30");

    /* a diarizer of libpiquito's own threads (pk_diar_new, 0): one given its
     * threads is settled from the first; this one once its turns are run,
     * the same bits through them, on a count from the lone core's up to
     * every core's, every core's if there were no turns to run; and a
     * diarizer given the count it kept is settled on it */
    {
        const size_t n0 = 6 * 16000 + 17, rows0 = (size_t)diar_nrows(m, n0) * S;
        float *x0 = audio(n0), *r0 = malloc(rows0 * sizeof *r0), *rk = malloc(rows0 * sizeof *rk);
        pk_diar *d0 = pk_diar_new(m, 0);
        g_cases++;
        if (!d0 || !pk_diar_settled(d1) || pk_diar_threads(d1) != 1 || !pk_diar_settled(d3) || pk_diar_threads(d3) != 3)
            FAIL("pk_diar_settled of a diarizer given its threads, or pk_diar_new on a thread a core");
        else if (!diar_run(d1, m, x0, n0, 0, 1, r0, "a recording to settle on")) {
            const int all = pk_diar_threads(d0), was = pk_diar_settled(d0);
            if (!diar_run(d0, m, x0, n0, 0, 1, rk, "a recording on libpiquito's own threads"))
                same_rows(r0, rk, rows0, "a recording on libpiquito's own threads");
            const int kept = pk_diar_threads(d0);
            g_cases++;
            if (!pk_diar_settled(d0) || kept < 1 || kept > all || (was && kept != all))
                FAIL("pk_diar_settled after %zu samples: %d, on %d threads of %d", n0, pk_diar_settled(d0), kept, all);
            pk_diar *dk = pk_diar_new(m, kept);
            g_cases++;
            if (!dk || !pk_diar_settled(dk) || pk_diar_threads(dk) != kept)
                FAIL("a diarizer given the %d threads another kept", kept);
            else if (!diar_run(dk, m, x0, n0, 0, 1, rk, "a recording on the threads another kept"))
                same_rows(r0, rk, rows0, "a recording on the threads another kept");
            pk_diar_free(dk);
        }
        pk_diar_free(d0);
        free(x0), free(r0), free(rk);
    }

    /* a run fn stops: 1, and the next recording as if it had not been */
    free(x);
    x = audio(n);
    diar_run(d1, m, x, n, 0, 1, r1, "a recording");
    diar_sink k = { 0, S, 0, NULL, 1, 0, 1 };
    int rc = pk_diar_run(d1, x, n, diar_rows, &k);
    g_cases++;
    if (rc != 1 || k.next >= diar_nrows(m, n))
        FAIL("a run fn stops: returned %d after %lld rows", rc, (long long)k.next);
    if (!diar_run(d1, m, x, n, 0, 1, r, "the recording after a stopped one"))
        same_rows(r1, r, rows, "the recording after a stopped one");
    k = (diar_sink){ 0, S, 0, NULL, 1, 0, 1 };
    rc = 0;
    for (size_t i = 0; i < n && !rc; i += 5000)
        rc = pk_diar_feed(d1, x + i, n - i < 5000 ? n - i : 5000, diar_rows, &k);
    g_cases++;
    if (rc != 1)
        FAIL("a feed fn stops: returned %d", rc);
    pk_diar_reset(d1);
    if (!diar_run(d1, m, x, n, 0, 1, r, "the recording after a reset"))
        same_rows(r1, r, rows, "the recording after a reset");
    k = (diar_sink){ 0, S, 0, NULL, 1, 0, -1 };
    g_cases++;
    if (pk_diar_feed(d1, x, 0, diar_rows, &k) || pk_diar_finish(d1, diar_rows, &k) || k.next)
        FAIL("an empty recording: %lld rows", (long long)k.next);
    free(x);
    free(z);
    free(r1);
    free(r);
    pk_diar_free(d1);
    pk_diar_free(d3);
    speakers_cases(m);
}

/* pk_speakers and pk_speaker_segments on rows made to give known answers:
 * NeMo's word rule (the frame before a word's counts, the first of equals
 * wins) without its floor (an average under 0.01 counts as itself), words
 * past the rows or of no samples, no rows at all, and the most stretches
 * rows can hold, in exactly the room piquito.h asks for */
static void speakers_cases(const pk_model *m) {
    const size_t S = (size_t)pk_model_speakers(m);
    const int64_t F = 1280, row = llround(pk_model_frame_seconds(m) * pk_model_rate(m)), rpf = F / row;
    g_cases++;
    if (S < 5 || F % row) {
        FAIL("speakers: %zu speakers, rows of %lld samples", S, (long long)row);
        return;
    }
    /* speaker 3 at 0.9 in frames 0-4, speaker 1 at 0.8 from frame 5 to
     * half way through frame 12, where the rows end */
    const size_t R = (size_t)(12 * rpf + rpf / 2), R5 = (size_t)(5 * rpf);
    float *p = calloc(R * S, sizeof *p);
    for (size_t r = 0; r < R; r++)
        p[r * S + (r < R5 ? 3 : 1)] = r < R5 ? 0.9f : 0.8f;
    /* speakers 2 and 3 at 0.6 in frames 0-3, then speaker 4 at 0.005 */
    float *q = calloc(R * S, sizeof *q);
    for (size_t r = 0; r < R; r++)
        if (r < (size_t)(4 * rpf))
            q[r * S + 2] = q[r * S + 3] = 0.6f;
        else
            q[r * S + 4] = 0.005f;
    static const struct {
        int64_t start, end;
        int which, want;
        const char *what;
    } w[] = {
        { 0, 1280, 0, 3, "the first frame" },
        { 6 * 1280, 8 * 1280, 0, 1, "frames 6 and 7, and 5 before them" },
        { 5 * 1280, 6 * 1280, 0, 3, "frame 5, and frame 4 before it: 0.45 against 0.4" },
        { 2 * 1280 + 5, 2 * 1280 + 5, 0, 3, "no samples, in frame 2" },
        { 100 * 1280, 101 * 1280, 0, 1, "past the rows: the last frame" },
        { 13 * 1280 - 1, 13 * 1280, 0, 1, "the last frame's last sample" },
        { 1280, 2 * 1280, 1, 2, "two speakers equal: the first" },
        { 8 * 1280, 9 * 1280, 1, 4, "an average of 0.005, the only one over 0: speaker 4 (NeMo's floor gives 0)" },
    };
    const size_t n = sizeof w / sizeof w[0];
    pk_seg *at = malloc(n * sizeof *at);
    int32_t *out = malloc(n * sizeof *out);
    for (size_t i = 0; i < n; i++)
        at[i] = (pk_seg){ w[i].start, w[i].end };
    for (int which = 0; which < 2; which++) {
        pk_speakers(m, which ? q : p, R, at, n, out);
        for (size_t i = 0; i < n; i++)
            if (w[i].which == which) {
                g_cases++;
                if (out[i] != w[i].want)
                    FAIL("pk_speakers, %s: speaker %d, not %d", w[i].what, (int)out[i], w[i].want);
            }
    }
    pk_speakers(m, p, 0, at, n, out);
    for (size_t i = 0; i < n; i++) {
        g_cases++;
        if (out[i])
            FAIL("pk_speakers, no rows, %s: speaker %d, not 0", w[i].what, (int)out[i]);
    }

    pk_spk_seg *sg = malloc((S * (R + 1) / 2) * sizeof *sg);
    size_t k = pk_speaker_segments(m, p, R, sg);
    g_cases++;
    if (k != 2 || sg[0].start || sg[0].end != (int64_t)R5 * row || sg[0].speaker != 3
        || sg[1].start != (int64_t)R5 * row || sg[1].end != (int64_t)R * row || sg[1].speaker != 1)
        FAIL("pk_speaker_segments: %zu stretches, not speaker 3's and then 1's", k);
    free(sg);
    /* every speaker over one half in every other row of an odd count, and
     * at exactly one half, which is not over, between */
    const size_t R2 = 2 * (size_t)rpf + 1;
    float *e = malloc(R2 * S * sizeof *e);
    for (size_t r = 0; r < R2; r++)
        for (size_t c = 0; c < S; c++)
            e[r * S + c] = r % 2 ? 0.5f : 0.51f;
    sg = malloc((S * (R2 + 1) / 2) * sizeof *sg);
    k = pk_speaker_segments(m, e, R2, sg);
    g_cases++;
    if (k != S * (R2 + 1) / 2)
        FAIL("pk_speaker_segments: %zu stretches, not %zu", k, S * (R2 + 1) / 2);
    for (size_t i = 0; i < k; i++)
        if (sg[i].start != (int64_t)(i / S) * 2 * row || sg[i].end != sg[i].start + row
            || sg[i].speaker != (int32_t)(i % S)) {
            FAIL("pk_speaker_segments: stretch %zu out of order", i);
            break;
        }
    free(sg);
    free(e);
    free(at);
    free(out);
    free(p);
    free(q);
}

/* ---------------------------------------------------- the speaker embedder --- */

/* An embedder's params (core/model.c, bind_redimnet2): each out of its
 * range or out of step with the tensors */
static void embed_param_cases(void) {
#define EP(what, key, stmt) CORRUPT(what, (void)(prm(c, find_param(&g_m, key))->stmt))
    CORRUPT("param key unterminated", memset(prm(c, 3)->key, 'x', PK_KEY));
    CORRUPT("param key empty", prm(c, 3)->key[0] = 0);
    CORRUPT("a param twice", memcpy(prm(c, 4)->key, prm(c, 3)->key, PK_KEY));
    CORRUPT("param kind 3", prm(c, 3)->kind = 3);
    EP("sample rate 8000", "sample_rate", v.u = 8000);
    EP("n_fft odd", "n_fft", v.u = 63);
    EP("an n_fft the tensors do not have", "n_fft", v.u = 128);
    EP("a window the tensors do not have", "win_length", v.u = 40);
    EP("a window past n_fft", "win_length", v.u = 65);
    EP("hop_length 0", "hop_length", v.u = 0);
    EP("bands the tensors do not have", "n_mels", v.u = 24);
    EP("feat_eps 0", "feat_eps", v.f = 0.0f);
    EP("feat_eps NaN", "feat_eps", v.f = NAN);
    EP("feat_eps 2", "feat_eps", v.f = 2.0f);
    EP("norm_signal 2", "norm_signal", v.u = 2);
    EP("no pre-emphasis, its filter there", "preemph", v.u = 0);
    EP("channels the tensors do not have", "channels", v.u = 8);
    EP("channels 0", "channels", v.u = 0);
    EP("no stages", "n_stages", v.u = 0);
    EP("9 stages", "n_stages", v.u = 9);
    EP("a stage more than the tensors", "n_stages", v.u++);
    EP("a stage fewer than the tensors", "n_stages", v.u--);
    EP("a frequency stride that does not divide the bands", "s1.sf", v.u = 5);
    EP("a time stride of 0", "s2.st", v.u = 0);
    EP("a time stride of 17", "s2.st", v.u = 17);
    EP("a time stride the tensors do not have", "s2.st", v.u = 3);
    EP("a time context whose heads are not whole", "s0.red", v.u = 5);
    EP("a time context the tensors do not have", "s1.red", v.u = 4);
    EP("a time context past the channels", "s0.red", v.u = 49);
    EP("no time context, its tensors there", "s0.red", v.u = 0);
    EP("an expansion the tensors do not have", "s3.exp", v.u = 1);
    EP("an expansion of 0", "s3.exp", v.u = 0);
    EP("a block more than the tensors", "s2.blocks", v.u++);
    EP("pool_2d 2", "pool_2d", v.u = 2);
    EP("a bottleneck the tensors do not have", "bottleneck", v.u = 64);
    EP("an embedding the tensors do not have", "embed_dim", v.u = 32);
    EP("an embedding of 0", "embed_dim", v.u = 0);
    EP("a float where an int is", "embed_dim", kind = PK_PARAM_F32);
    EP("an int where a float is", "feat_eps", kind = PK_PARAM_U32);
    EP("a param missing", "hop_length", key[9] = 'x');
#undef EP
    model e = g_m;
    e.p[e.np] = e.p[find_param(&g_m, "channels")];
    strcpy(e.p[e.np].key, "n_layers");
    e.np++;
    expect_model("a recognizer's param", &e, 0);
    e = g_m;
    e.p[e.np] = e.p[find_param(&g_m, "s0.sf")];
    strcpy(e.p[e.np].key, "s4.sf");
    e.np++;
    expect_model("a stage past n_stages", &e, 0);
}

/* A byte-valid embedder's file that is not the model: a tensor missing,
 * extra, of the wrong shape or type, a value that is not finite, a
 * BatchNorm's variance below zero; and finite extremes the engine must
 * run through */
static void embed_meaning_cases(void) {
    model e;
    int q8 = -1;
    for (int i = 0; i < g_m.nt && q8 < 0; i++)
        if (g_m.t[i].type == PK_Q8)
            q8 = i;
    if (q8 < 0) {
        FAIL("the tiny embedder has no q8 kernel");
        return;
    }
    char q8s[PK_NAME + 8];
    snprintf(q8s, sizeof q8s, "%s.scale", g_m.t[q8].name);
    const char *drop[] = { "stem.w", "s0.mix", "s0.down.b", "s0.b0.bn1.var", "s2.b1.pw2.w", "s0.t.c3.dw.w",
                           "s3.t.att.o.b", "fin.mix", "pool.l1.w", "head.bn.mean", "spec.preemph", "spec.im",
                           "s0.proj.w", q8s };
    for (size_t i = 0; i < sizeof drop / sizeof drop[0]; i++) {
        e = g_m;
        int k = find_tensor(&e, drop[i]);
        if (k < 0) {
            FAIL("the tiny embedder has no %s", drop[i]);
            continue;
        }
        memmove(&e.t[k], &e.t[k + 1], (size_t)(e.nt - k - 1) * sizeof e.t[0]);
        e.nt--;
        char what[96];
        snprintf(what, sizeof what, "no %s", drop[i]);
        expect_model(what, &e, 0);
    }
    e = g_m;
    e.t[e.nt] = e.t[find_tensor(&g_m, "stem.b")];
    strcpy(e.t[e.nt].name, "extra.w");
    e.nt++;
    expect_model("a tensor that is not the model's", &e, 0);
    e = g_m;
    e.t[e.nt] = e.t[find_tensor(&g_m, "stem.b")];
    e.nt++;
    expect_invalid("a tensor twice, the copy added", &e);
    {
        static const unsigned char vocab[] = {
            2, 0, 0, 0,  0, 0, 0, 0,  4, 0, 0, 0,  5, 0, 0, 0,  1, 1,
            0xE2, 0x96, 0x81, 'a', 'b',  1, 0, 0, 0, '.' };
        e = g_m;
        e.vocab = vocab;
        e.vocab_n = sizeof vocab;
        expect_model("an embedder's file with a vocabulary", &e, 0);
    }
    int sw = find_tensor(&g_m, "stem.w");
    CORRUPT("a shape transposed", (dsc(c, sw)->dims[0] = g_m.t[sw].d1, dsc(c, sw)->dims[1] = g_m.t[sw].d0));
    {
        int nw = find_tensor(&g_m, "stem.ln.w");
        e = g_m;
        e.t[nw].type = PK_Q8;
        e.t[nw].bytes /= 4;
        expect_model("an int8 vector where a float one is", &e, 0);
        int sc = find_tensor(&g_m, q8s);
        e = g_m;
        e.t[sc].d0 /= 2;
        e.t[sc].bytes /= 2;
        expect_model("a scale for half the rows", &e, 0);
        /* a q8 kernel whose padded shape is not its rows' and inputs' */
        e = g_m;
        e.t[q8].d0 += 16;
        e.t[q8].bytes += (size_t)16 * e.t[q8].d1;
        unsigned char *big = calloc(e.t[q8].bytes, 1);
        e.t[q8].data = big;
        expect_model("a q8 kernel of 16 rows too many", &e, 0);
        free(big);
    }
    static const struct { const char *name; size_t at; float v; } bad[] = {
        { "stem.b", 3, NAN }, { "s0.mix", 5, INFINITY }, { "spec.re", 30, NAN }, { "head.b", 0, -INFINITY },
        { "s2.b0.bn2.var", 1, NAN }, { "pool.l2.b", 7, NAN }, { "spec.preemph", 0, INFINITY },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, find_tensor(&g_m, bad[i].name), bad[i].at, bad[i].v);
        char what[96];
        snprintf(what, sizeof what, "%g in %s", bad[i].v, bad[i].name);
        expect(what, c, n, 0);
        free(c);
    }
    CORRUPT("a NaN scale", poke(c, find_tensor(&g_m, q8s), 0, NAN));
    CORRUPT("a variance below zero", poke(c, find_tensor(&g_m, "s0.b0.bn1.var"), 2, -1.0f));
    CORRUPT("a variance below zero in the head", poke(c, find_tensor(&g_m, "head.bn.var"), 9, -3.0f));
    /* finite and extreme: the arithmetic overflows to infinity and NaN, and
     * the engine must run through it */
    static const struct { const char *name; size_t at; } extreme[] = {
        { "stem.w", 0 }, { "s0.mix", 1 }, { "spec.mel", 40 }, { "s3.t.att.q.b", 2 }, { "head.w", 5 },
        { "s2.b0.bn1.var", 0 },
    };
    for (size_t i = 0; i < sizeof extreme / sizeof extreme[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, find_tensor(&g_m, extreme[i].name), extreme[i].at, 0x1.fffffep+127f);
        char err[256] = "";
        pk_model *m = pk_model_from_bytes(c, n, err, sizeof err);
        g_cases++;
        if (!m) {
            FAIL("a finite extreme value in %s: %s", extreme[i].name, err);
        } else {
            embed_engine_cases(m, 0);
            pk_model_free(m);
        }
        free(c);
    }
}

/* 1 if two embeddings are the same bits, NaNs and all */
static int same_embedding(const float *a, const float *b, int dim) { return !memcmp(a, b, (size_t)dim * 4); }

/* The embedder through pk_embed_run: every length round the least it takes,
 * on one thread and three, the same bits each way; a clip after a longer
 * one as on a fresh embedder; samples that are not finite heard as 0; a
 * clip too long refused before it is read. deep 0, for a model with
 * extreme weights or a flipped param, runs a few and checks only that they
 * run. */
static void embed_engine_cases(const pk_model *m, int deep) {
    const int dim = pk_embed_dim(m);
    pk_embed *e1 = pk_embed_new(m, 1), *e3 = pk_embed_new(m, 3);
    g_cases++;
    if (!dim || !e1 || !e3) {
        FAIL("an embedder of %d numbers could not be made", dim);
        pk_embed_free(e1);
        pk_embed_free(e3);
        return;
    }
    const size_t N = 3 * 16000;
    float *x = audio(N), *v1 = malloc((size_t)dim * 4), *v3 = malloc((size_t)dim * 4);
    float *w = malloc((size_t)dim * 4);
    if (!deep) {
        g_cases++;
        if (pk_embed_run(e1, x, 8000, v1) || pk_embed_run(e3, x, N, v3))
            FAIL("the embedder refused a clip of 0.5 s or 3 s");
    } else {
        size_t least = 0;
        for (size_t n = 1; n <= 400; n++) {
            const int r1 = pk_embed_run(e1, x, n, v1), r3 = pk_embed_run(e3, x, n, v3);
            g_cases++;
            if (r1 != r3) {
                FAIL("%zu samples: %d on one thread, %d on three", n, r1, r3);
                continue;
            }
            if (r1) {
                if (least)
                    FAIL("%zu samples refused after %zu were taken", n, least);
                continue;
            }
            if (!least)
                least = n;
            double norm = 0;
            for (int k = 0; k < dim; k++) norm += (double)v1[k] * v1[k];
            if (!same_embedding(v1, v3, dim))
                FAIL("%zu samples: one thread and three differ", n);
            else if (!(fabs(norm - 1) < 1e-5))
                FAIL("%zu samples: an embedding of length %g", n, sqrt(norm));
        }
        if (!least)
            FAIL("no clip of up to 400 samples taken");
        /* a long clip, then a short one: the workspace kept, the result a
         * fresh embedder's */
        pk_embed *f = pk_embed_new(m, 2);
        g_cases++;
        if (!f || pk_embed_run(e3, x, N, v3) || pk_embed_run(e3, x + 777, 9000, v3)
            || pk_embed_run(f, x + 777, 9000, w) || !same_embedding(v3, w, dim))
            FAIL("a clip after a longer one is not a fresh embedder's");
        pk_embed_free(f);
        /* samples that are not finite are heard as 0 */
        float *y = malloc(8000 * 4), *z = malloc(8000 * 4);
        memcpy(y, x, 8000 * 4);
        memcpy(z, x, 8000 * 4);
        y[0] = NAN, z[0] = 0;
        y[100] = INFINITY, z[100] = 0;
        y[7999] = -INFINITY, z[7999] = 0;
        g_cases++;
        if (pk_embed_run(e1, y, 8000, v1) || pk_embed_run(e1, z, 8000, w) || !same_embedding(v1, w, dim))
            FAIL("samples that are not finite are not heard as 0");
        free(y);
        free(z);
        /* past ten minutes, refused without a read: x is far shorter */
        g_cases++;
        if (pk_embed_run(e1, x, (size_t)601 * 16000, v1) != -1)
            FAIL("a clip of 601 s taken");
        g_cases++;
        if (pk_embed_dim(NULL) != 0 || pk_embed_new(NULL, 1))
            FAIL("no model taken for an embedder's");
    }
    free(x);
    free(v1);
    free(v3);
    free(w);
    pk_embed_free(e1);
    pk_embed_free(e3);
}

/* -------------------------------------------------------------- flipped --- */

/* ------------------------------------------- a Cohere Transcribe 2 model --- */

static void cohere_param_cases(void) {
    const uint32_t V = prm(g_file, find_param(&g_m, "vocab"))->v.u;
#define P(key) prm(c, find_param(&g_m, key))
    CORRUPT("a head of 8", P("dec_head_dim")->v.u = 8);
    CORRUPT("key heads that do not divide the query heads", P("dec_kv_heads")->v.u = 3);
    CORRUPT("no query heads", P("dec_heads")->v.u = 0);
    CORRUPT("max_tokens 8", P("max_tokens")->v.u = 8);
    CORRUPT("rope_theta 1", P("rope_theta")->v.f = 1.0f);
    CORRUPT("another rope_theta than the table's", P("dec_rope_theta")->v.f = 5000.0f);
    CORRUPT("dec_layers one more than the tensors", P("dec_layers")->v.u++);
    CORRUPT("an end token that is text", P("tok_eos")->v.u = P("tok_start")->v.u + 1);
    CORRUPT("a start token past the vocabulary", P("tok_start")->v.u = V);
    CORRUPT("a start token that is not the word mark", P("tok_start")->v.u++);
    CORRUPT("align_labels one more", P("align_labels")->v.u++);
    CORRUPT("align_labels 1", P("align_labels")->v.u = 1);
    CORRUPT("a CTC layer past the encoder's", P("align_ctc_layer")->v.u = P("n_layers")->v.u);
    CORRUPT("a boundary layer past the encoder's", P("align_boundary_layer")->v.u = 1000);
    CORRUPT("align_hidden 48", P("align_hidden")->v.u = 48);
    CORRUPT("align_hidden 40", P("align_hidden")->v.u = 40);
    CORRUPT("an even align_kernel", P("align_kernel")->v.u = 4);
    CORRUPT("align_blocks 0", P("align_blocks")->v.u = 0);
    CORRUPT("align_blocks one more than the tensors", P("align_blocks")->v.u++);
    CORRUPT("align_blocks 9", P("align_blocks")->v.u = 9);
    CORRUPT("align_window 0", P("align_window")->v.u = 0);
    CORRUPT("align_window 2000", P("align_window")->v.u = 2000);
    CORRUPT("align_penalty NaN", P("align_penalty")->v.f = NAN);
    CORRUPT("align_penalty negative", P("align_penalty")->v.f = -1.0f);
    CORRUPT("align_min_frames 5000", P("align_min_frames")->v.u = 5000);
    CORRUPT("align_gn_eps 0", P("align_gn_eps")->v.f = 0.0f);
#undef P
}

/* element i of an i32 table set to v */
static void poke32(unsigned char *c, int t, size_t i, int32_t v) {
    memcpy(c + dsc(c, t)->offset + 4 * i, &v, 4);
}
static int32_t peek32(const unsigned char *c, int t, size_t i) {
    int32_t v;
    memcpy(&v, c + dsc((unsigned char *)c, t)->offset + 4 * i, 4);
    return v;
}

static void cohere_run_checks(pk_cohere *c, const pk_model *m, const float *x, size_t n, const char *what);

static void cohere_meaning_cases(void) {
    model e;
    static const char *drop[] = { "l1.att.k", "l0.ff1.up.scale", "mel.window", "vad.head.b", "dec.embed",
                                  "bridge", "sub.out.w", "enc.rope", "dec.l1.cross.kn", "align.ctc",
                                  "align.ctc.b", "align.piece", "align.class", "align.fold", "align.b1.pw",
                                  "align.dil", "align.sub" };
    for (size_t i = 0; i < sizeof drop / sizeof drop[0]; i++) {
        e = g_m;
        int k = find_tensor(&e, drop[i]);
        memmove(&e.t[k], &e.t[k + 1], (size_t)(e.nt - k - 1) * sizeof e.t[0]);
        e.nt--;
        char what[96];
        snprintf(what, sizeof what, "no %s", drop[i]);
        expect_model(what, &e, 0);
    }
    e = g_m;
    e.t[e.nt] = e.t[find_tensor(&g_m, "enc.rope")];
    strcpy(e.t[e.nt].name, "extra.w");
    e.nt++;
    expect_model("a tensor that is not the model's", &e, 0);
    {
        /* every tensor and param of the word times left out: a file
         * without them, which loads, and runs with no words */
        e = g_m;
        int k = 0;
        for (int i = 0; i < g_m.nt; i++)
            if (strncmp(g_m.t[i].name, "align.", 6))
                e.t[k++] = g_m.t[i];
        e.nt = k;
        k = 0;
        for (int i = 0; i < g_m.np; i++)
            if (strncmp(g_m.p[i].key, "align_", 6))
                e.p[k++] = g_m.p[i];
        e.np = k;
        size_t n;
        unsigned char *f = build(&e, &n);
        char err[256] = "";
        pk_model *m = pk_model_from_bytes(f, n, err, sizeof err);
        g_cases++;
        if (!m || pk_model_cohere_times(m))
            FAIL("a file without word times: %s", m ? "has them" : err);
        if (m) {
            pk_cohere *c = pk_cohere_new(m, 2);
            float *x = audio(40000);
            cohere_run_checks(c, m, x, 40000, "without word times");
            free(x);
            pk_cohere_free(c);
        }
        pk_model_free(m);
        free(f);
        /* and with one param of them left in */
        e.p[e.np] = g_m.p[find_param(&g_m, "align_window")];
        e.np++;
        expect_model("a word times' param with none of their tensors", &e, 0);
    }

    int conv0 = find_tensor(&g_m, "sub.conv0.w");
    CORRUPT("a shape transposed", (dsc(c, conv0)->dims[0] = g_m.t[conv0].d1,
                                   dsc(c, conv0)->dims[1] = g_m.t[conv0].d0));
    static const struct { const char *name; size_t at; float v; } bad[] = {
        { "l0.ff1.norm", 3, NAN }, { "l0.att.q.scale", 5, NAN }, { "mel.fb", 300, -INFINITY },
        { "dec.embed.scale", 17, NAN }, { "enc.rope", 2, INFINITY }, { "dec.l0.self.qn", 1, NAN },
        { "align.enc", 40, NAN }, { "align.sub", 7, INFINITY }, { "align.out.b", 1, NAN },
        { "align.b0.conv", 99, NAN }, { "align.ctc.b", 0, -INFINITY }, { "align.mel.b", 3, NAN },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, find_tensor(&g_m, bad[i].name), bad[i].at, bad[i].v);
        char what[96];
        snprintf(what, sizeof what, "%g in %s", bad[i].v, bad[i].name);
        expect(what, c, n, 0);
        free(c);
    }
    /* the CTC head is bfloat16 (core/pkf.h, PK_BF16): one that is not
     * finite, one with a second plane, and bfloat16 where float32 panels
     * or int8 are wanted are refused; the same head as float32 panels, as
     * files had it before, loads and hears the same to the bit */
    const int ctc = find_tensor(&g_m, "align.ctc");
    g_cases++;
    if (g_m.t[ctc].type != PK_BF16)
        FAIL("the tiny Cohere model's CTC head is not bf16");
    else {
        static const uint16_t nonfinite[] = { 0x7FC0, 0x7F80, 0xFF80 };   /* NaN, +inf, -inf */
        for (size_t i = 0; i < 3; i++) {
            size_t n;
            unsigned char *c = fresh(&n);
            memcpy(c + dsc(c, ctc)->offset + 2 * (37 + 1000 * i), &nonfinite[i], 2);
            char what[64];
            snprintf(what, sizeof what, "bf16 %04x in align.ctc", (unsigned)nonfinite[i]);
            expect(what, c, n, 0);
            free(c);
        }
        e = g_m;
        tensor lo = g_m.t[ctc];
        strcpy(lo.name, "align.ctc.lo");
        lo.type = PK_Q8;
        lo.bytes = (size_t)lo.d0 * lo.d1;
        unsigned char *zero = calloc(2 * lo.bytes, 1);
        lo.data = zero;
        e.t[e.nt++] = lo;
        expect_model("a bf16 CTC head with a second plane", &e, 0);
        e = g_m;
        const int enc = find_tensor(&e, "align.enc");
        e.t[enc].type = PK_BF16;
        e.t[enc].bytes /= 2;
        expect_model("align.enc in bf16", &e, 0);
        e = g_m;
        const int gate = find_tensor(&e, "l0.ff1.gate");
        e.t[gate].type = PK_BF16;
        e.t[gate].data = zero;
        e.t[gate].bytes = 2 * (size_t)e.t[gate].d0 * e.t[gate].d1;
        if (e.t[gate].bytes <= 2 * lo.bytes)
            expect_model("an int8 matrix in bf16", &e, 0);
        free(zero);

        e = g_m;
        const size_t ne = (size_t)g_m.t[ctc].d0 * g_m.t[ctc].d1;
        float *w = malloc(ne * sizeof *w);
        for (size_t k = 0; k < ne; k++) {
            uint16_t b;
            memcpy(&b, g_m.t[ctc].data + 2 * k, 2);
            const uint32_t u = (uint32_t)b << 16;
            memcpy(w + k, &u, 4);
        }
        e.t[ctc].type = PK_F32;
        e.t[ctc].data = (const unsigned char *)w;
        e.t[ctc].bytes = ne * sizeof *w;
        size_t n32, n16;
        unsigned char *f32 = build(&e, &n32), *f16 = build(&g_m, &n16);
        char err[256] = "";
        pk_model *m32 = pk_model_from_bytes(f32, n32, err, sizeof err);
        pk_model *m16 = m32 ? pk_model_from_bytes(f16, n16, err, sizeof err) : NULL;
        g_cases++;
        if (!m16)
            FAIL("the CTC head as float32 panels or as bf16: %s", err);
        else {
            pk_asr *a32 = pk_asr_new(m32, 3), *a16 = pk_asr_new(m16, 2);
            float *y = audio(4 * 16000);
            pk_heard h32, h16;
            int same = a32 && a16 && pk_asr_run(a32, y, 4 * 16000, NULL, &h32) >= 0
                       && pk_asr_run(a16, y, 4 * 16000, NULL, &h16) >= 0 && h32.n_toks == h16.n_toks
                       && h32.n_toks > 0;
            for (long i = 0; same && i < h32.n_toks; i++)
                same = h32.toks[i].id == h16.toks[i].id && h32.toks[i].start == h16.toks[i].start
                       && h32.toks[i].end == h16.toks[i].end;
            if (!same)
                FAIL("the CTC head as float32 panels hears other than as bf16");
            free(y);
            pk_asr_free(a32);
            pk_asr_free(a16);
        }
        pk_model_free(m32);
        pk_model_free(m16);
        free(f32);
        free(f16);
        free(w);
    }

    CORRUPT("a rotation that is not theta's", poke(c, find_tensor(&g_m, "enc.rope"), 1, 0.5f));
    CORRUPT("a decoder's rotation that is not theta's", poke(c, find_tensor(&g_m, "dec.rope"), 3, 0.25f));

    /* the tables: a type that is not theirs, and every index they hold */
    const int piece = find_tensor(&g_m, "align.piece"), merge = find_tensor(&g_m, "align.merge");
    const int chr = find_tensor(&g_m, "align.char"), fold = find_tensor(&g_m, "align.fold");
    const int klass = find_tensor(&g_m, "align.class"), comp = find_tensor(&g_m, "align.compose");
    const int dil = find_tensor(&g_m, "align.dil");
    const int32_t V = (int32_t)prm(g_file, find_param(&g_m, "vocab"))->v.u;
    const int32_t labels = (int32_t)prm(g_file, find_param(&g_m, "align_labels"))->v.u;
    const size_t n_comp = g_m.t[comp].d0, n_fold = g_m.t[fold].d0;
    CORRUPT("a table typed float", dsc(c, piece)->type = PK_F32);
    CORRUPT("floats typed a table", dsc(c, find_tensor(&g_m, "enc.rope"))->type = PK_I32);
    CORRUPT("a table of another width", (dsc(c, merge)->dims[1] = 2, dsc(c, merge)->dims[0] *= 2));
    CORRUPT("a piece's label past the labels", poke32(c, piece, 40, labels));
    CORRUPT("a piece's label -2", poke32(c, piece, 40, -2));
    CORRUPT("a merge of a piece past the vocabulary", poke32(c, merge, 0, V));
    CORRUPT("a merge of a negative piece", poke32(c, merge, 4 + 1, -1));
    CORRUPT("a merge into a piece past the vocabulary", poke32(c, merge, 2, V + 7));
    CORRUPT("a merge of negative rank", poke32(c, merge, 3, -1));
    CORRUPT("merges out of order", (poke32(c, merge, 4, peek32(c, merge, 0)), poke32(c, merge, 5, peek32(c, merge, 1))));
    CORRUPT("a character past U+10FFFF", poke32(c, chr, 4 * (g_m.t[chr].d0 - 1), 0x110000));
    CORRUPT("a negative character", poke32(c, chr, 0, -5));
    CORRUPT("characters out of order", poke32(c, chr, 4 * 3, peek32(c, chr, 4 * 2)));
    CORRUPT("a character's piece past the vocabulary", poke32(c, chr, 4 * 3 + 1, V));
    CORRUPT("a character's piece -2", poke32(c, chr, 4 * 3 + 1, -2));
    CORRUPT("a fold that starts past the table", poke32(c, chr, 4 * 3 + 2, (int32_t)n_fold + 1));
    CORRUPT("a fold that runs past the table", (poke32(c, chr, 4 * 3 + 2, (int32_t)n_fold - 1), poke32(c, chr, 4 * 3 + 3, 2)));
    CORRUPT("a fold of 33", poke32(c, chr, 4 * 3 + 3, 33));
    CORRUPT("a fold of negative length", poke32(c, chr, 4 * 3 + 3, -1));
    CORRUPT("a folded character past U+10FFFF", poke32(c, fold, 0, 0x110000));
    CORRUPT("a negative folded character", poke32(c, fold, 1, -1));
    CORRUPT("a class's range backward", poke32(c, klass, 1, peek32(c, klass, 0) - 1));
    CORRUPT("a class's ranges overlapping", poke32(c, klass, 3, peek32(c, klass, 1)));
    CORRUPT("class 0", poke32(c, klass, 2, 0));
    CORRUPT("class 6", poke32(c, klass, 2, 6));
    CORRUPT("class 16", poke32(c, klass, 2, 16));
    CORRUPT("a class past U+10FFFF", poke32(c, klass, 3 * (g_m.t[klass].d0 - 1) + 1, 0x110000));
    CORRUPT("compositions without their end", poke32(c, comp, 3 * (n_comp - 1), 65));
    if (n_comp > 2) {
        CORRUPT("a composition of nothing", poke32(c, comp, 1, 0));
        CORRUPT("compositions out of order", (poke32(c, comp, 3, peek32(c, comp, 0)), poke32(c, comp, 4, peek32(c, comp, 1))));
        CORRUPT("a composition past U+10FFFF", poke32(c, comp, 2, 0x110000));
    }
    CORRUPT("a dilation of 0", poke32(c, dil, 0, 0));
    CORRUPT("a dilation of 65", poke32(c, dil, 1, 65));
    CORRUPT("a negative dilation", poke32(c, dil, 1, -2));
}

/* a run's tokens, text, and words: every one in its bounds */
static void cohere_run_checks(pk_cohere *c, const pk_model *m, const float *x, size_t n, const char *what) {
    pk_cohere_opts o;
    pk_cohere_defaults(&o);
    const uint32_t *ids;
    const long got = pk_cohere_run(c, x, n, &o, &ids);
    g_cases++;
    if (got < 0) {
        FAIL("%s: pk_cohere_run failed (%ld)", what, got);
        return;
    }
    for (long i = 0; i < got; i++)
        if (ids[i] >= m->vocab) {
            FAIL("%s: token %ld is %u", what, i, (unsigned)ids[i]);
            return;
        }
    const size_t len = pk_cohere_text(m, ids, (size_t)got, NULL, 0);
    char *text = malloc(len + 2);
    g_cases++;
    if (pk_cohere_text(m, ids, (size_t)got, text, len + 1) != len || strlen(text) != len
        || !utf8_ok((const unsigned char *)text, len))
        FAIL("%s: the text is not %zu bytes of UTF-8", what, len);
    for (size_t cap = 1; cap <= len; cap += 1 + cap / 4) {
        memset(text, 0x7F, len + 2);
        pk_cohere_text(m, ids, (size_t)got, text, cap);
        g_cases++;
        if (strlen(text) >= cap || text[cap] != 0x7F || !utf8_ok((const unsigned char *)text, strlen(text)))
            FAIL("%s: the text cut to %zu bytes", what, cap);
    }
    free(text);
    /* the words of its own tokens, then of tokens it never wrote: every
     * kind of piece, ids past the vocabulary, more than a chunk holds */
    const long frames = (long)(n / m->hop) + 2;
    uint32_t *any = malloc(700 * sizeof *any);
    static const char *const langs[] = { NULL, "en", "ja" };
    for (int pass = 0; pass < 8; pass++) {
        const size_t count = pass == 0 ? (size_t)got : pass == 1 ? 0 : pass == 2 ? 1 : pass < 6 ? 5 + rnd() % 40 : 600;
        const uint32_t *t = ids;
        if (pass) {
            for (size_t i = 0; i < count; i++)
                any[i] = pass == 5 ? rnd() : rnd() % (m->vocab + 3);
            t = any;
        }
        o.language = langs[pass % 3];
        const pk_ftok *toks;
        const pk_cohere_word *w;
        const long nw = pk_cohere_align(c, &o, t, count, &toks, &w);
        g_cases++;
        if (nw < 0 || (size_t)nw > count) {
            FAIL("%s: %ld words of %zu tokens", what, nw, count);
            continue;
        }
        int bad = 0;
        long at = 0, end = 0;
        for (long i = 0; i < nw && !bad; i++) {
            /* the tokens before the first word write nothing; from it on
             * every token is some word's */
            bad = (i && w[i].first != (uint32_t)at) || !w[i].count || w[i].first + w[i].count > count;
            at = (long)(w[i].first + w[i].count);
            if (w[i].start < 0)
                bad = bad || w[i].end != -1;
            else {
                bad = bad || w[i].start < end || w[i].end < w[i].start || w[i].end > frames;
                end = w[i].end;
            }
        }
        for (size_t i = 0; i < count && !bad; i++)
            bad = toks[i].id != (int32_t)t[i] || toks[i].frame < 0 || toks[i].dur < 0
               || toks[i].frame + toks[i].dur > frames;
        if (bad || (nw && (size_t)at != count))
            FAIL("%s: pass %d's words or tokens are out of their bounds", what, pass);
    }
    free(any);
    o.language = NULL;
    double sum = 0;
    size_t flips = 0;
    g_cases++;
    if (n >= 1600 && got > 0 && pk_cohere_score(c, x, n, &o, ids, (size_t)got, &sum, &flips) != got + 1)
        FAIL("%s: the scoring failed", what);
}

typedef struct { uint32_t ids[4096]; int32_t times[4096]; size_t n, chunks; } cohere_kept;

static int cohere_keep(void *arg, const pk_cohere_chunk *c) {
    cohere_kept *k = arg;
    k->chunks++;
    for (size_t i = 0; i < c->n_ids && k->n < 4096; i++) {
        k->ids[k->n] = c->ids[i];
        k->times[k->n++] = c->toks[i].frame * 4096 + c->toks[i].dur;
    }
    return 0;
}

/* Text without spaces, a word a token: what is written as one number or
 * one Latin word is one word, though a point or a comma inside it is a
 * mark that closes the word before it alone. As two, "7." ended a sentence
 * and "4の地震" began the next. */
typedef struct { const char *piece[6]; int words, ntok[6]; const char *what; } word_case;

static int piece_tokens(const pk_model *m, const char *const *piece, size_t most, pk_ftok *t, size_t *n) {
    for (*n = 0; *n < most && piece[*n]; ++*n) {
        int32_t id = -1;
        for (uint32_t i = 0; i < m->n_pieces && id < 0; i++) {
            size_t len;
            const char *s = pk_piece(m, (int32_t)i, &len);
            if (m->piece_type[i] == PK_PIECE_NORMAL && len == strlen(piece[*n]) && !memcmp(s, piece[*n], len))
                id = (int32_t)i;
        }
        if (id < 0)
            return 0;
        t[*n] = (pk_ftok){ id, (int32_t)(2 * *n), 1 };
    }
    return 1;
}

static void word_cases(const pk_model *m, const word_case *c, size_t n) {
    for (size_t k = 0; k < n; k++) {
        pk_ftok t[6];
        pk_fword w[6];
        size_t nt;
        int ok = piece_tokens(m, c[k].piece, 6, t, &nt);
        const size_t nw = ok ? pk_fwords(m, t, nt, w) : 0;
        ok &= nw == (size_t)c[k].words;
        for (size_t i = 0; ok && i < nw; i++)
            ok = w[i].ntok == c[k].ntok[i];
        g_cases++;
        if (!ok)
            FAIL("words without spaces, %s: %zu of them", c[k].what, nw);
    }
}

#define HI "\xE6\x97\xA5"      /* 日 */
#define HON "\xE6\x9C\xAC"     /* 本 */
#define GO "\xE8\xAA\x9E"      /* 語 */
#define DESU "\xE3\x81\xA7\xE3\x81\x99"   /* です */
#define MARU "\xE3\x80\x82"    /* 。 */
#define SP "\xE2\x96\x81"

static void cohere_word_cases(const pk_model *m) {
    static const word_case C[] = {
        { { HI, "3", ".", "5", HON }, 3, { 1, 3, 1 }, "a decimal" },
        { { HI, "3", ",", "5", "5", HON }, 3, { 1, 4, 1 }, "a comma between digits" },
        { { HI, HON, HI, "a", "'", "s" }, 4, { 1, 1, 1, 3 }, "an apostrophe inside a word" },
        { { HI, "3", ".", HON, "5" }, 4, { 1, 2, 1, 1 }, "a point that ends a number" },
        { { HI, ".", "5", HON }, 3, { 2, 1, 1 }, "a point after a character" },
        { { HI, "3", "?", "5", HON }, 4, { 1, 2, 1, 1 }, "a question mark after a digit" },
    };
    word_cases(m, C, sizeof C / sizeof *C);
}

/* A Haas model's words, and the text of stretches joined: the word mark a
 * stretch opens with is no space where Japanese goes on, and is one before
 * a Latin word; a stretch's own text keeps every space, as its decode does */
static void haas_text_cases(const pk_model *m) {
    static const word_case C[] = {
        { { HON, "a", ".", "b", GO }, 3, { 1, 3, 1 }, "a point inside a Latin word" },
        { { HON, DESU, MARU, GO }, 3, { 1, 2, 1 }, "a mark that closes a word" },
        { { HON, SP "test", GO }, 3, { 1, 1, 1 }, "a word after a word mark" },
    };
    word_cases(m, C, sizeof C / sizeof *C);
    static const struct { const char *piece[6]; int at; const char *joined, *alone; } T[] = {
        { { HON, DESU, MARU, SP HI, HON }, 3, HON DESU MARU HI HON, HON DESU MARU " " HI HON },
        { { HON, DESU, SP, GO }, 2, HON DESU GO, HON DESU " " GO },
        { { HON, DESU, SP "test", GO }, 2, HON DESU " test" GO, HON DESU " test" GO },
    };
    for (size_t k = 0; k < sizeof T / sizeof *T; k++) {
        pk_ftok t[6];
        size_t n;
        unsigned char starts[6] = { 0 };
        pk_hbuf b = { 0 };
        pk_heard h;
        starts[T[k].at] = 1;
        const int have = piece_tokens(m, T[k].piece, 6, t, &n);
        for (int j = 0; j < 2; j++) {
            const char *want = j ? T[k].alone : T[k].joined;
            g_cases++;
            if (!have || pk_heard_of(m, "ja", t, (long)n, j ? NULL : starts, &b, &h) || strcmp(h.text, want))
                FAIL("the text of joined stretches, case %zu%s", k, j ? " alone" : "");
            else
                heard_whole(&h, "a Haas model's joined stretches");
        }
        pk_hbuf_free(&b);
    }
}

static void cohere_engine_cases(const pk_model *m, int deep) {
    pk_cohere *c = pk_cohere_new(m, deep ? 3 : 1);
    g_cases++;
    if (!c) {
        FAIL("pk_cohere_new");
        return;
    }
    /* the transcriber hears what the engine does: the same tokens, with
     * the alignment's times where the file has them; and what the model
     * cannot take is refused */
    {
        pk_asr *a = pk_asr_new(m, deep ? 3 : 1);
        float *y = audio(4 * 16000);
        pk_cohere_opts o;
        pk_cohere_defaults(&o);
        const uint32_t *ids;
        const pk_ftok *want = NULL;
        pk_heard got;
        const long n = pk_cohere_run(c, y, 4 * 16000, &o, &ids);
        if (n > 0)
            pk_cohere_align(c, &o, ids, (size_t)n, &want, NULL);
        g_cases++;
        int differ = !a || pk_asr_run(a, y, 4 * 16000, NULL, &got) != n;
        /* a frame's samples the model's own: a flipped hop_length that
         * still loads makes them other than 160 */
        const int32_t step = pk_model_step(m);
        for (long i = 0; !differ && want && i < n; i++)
            differ = got.toks[i].id != want[i].id || got.toks[i].start != step * want[i].frame
                     || got.toks[i].end != step * (want[i].frame + want[i].dur);
        if (differ)
            FAIL("pk_asr_run and the engine differ");
        if (!differ)
            heard_whole(&got, "a Cohere model's transcriber");
        char err[128];
        const pk_ask xx = { "xx", NULL, PK_STYLE_DEFAULT }, ctx = { NULL, "words", PK_STYLE_DEFAULT },
                     ja = { "ja", NULL, PK_STYLE_CLEAN };
        pk_model_caps caps;
        pk_model_caps_get(m, &caps);
        g_cases++;
        if (!a || pk_asr_run(a, y, 16000, &xx, &got) != -1 || pk_asr_run(a, y, 16000, &ctx, &got) != -1
            || (pk_asr_run(a, y, 16000, &ja, &got) < 0) != (pk_asr_check(m, &ja, NULL, 0) != 0)
            || (!pk_asr_check(m, &ja, NULL, 0) && (!got.language || strcmp(got.language, "ja")))
            || pk_asr_run(a, y, 16000, NULL, &got) < 0 || got.language
            || pk_asr_check(m, &xx, err, sizeof err) != -1 || !err[0] || caps.task != PK_TASK_ASR || !caps.streams
            || !caps.takes_language || strcmp(caps.family, "cohere-asr") || strlen(caps.id) != 64
            || pk_asr_set_gpu(a, 1) != 0 || pk_asr_set_gpu(a, 0) != 0 || pk_asr_set_gpu(a, 3) != -1)
            FAIL("what a Cohere model's transcriber takes and refuses");
        free(y);
        pk_asr_free(a);
    }
    static const size_t lens[] = { 0, 1, 159, 160, 161, 400, 1279, 1280, 1281, 4000, 16000, 48000, 88000 };
    const size_t nl = deep ? sizeof lens / sizeof lens[0] : 7;
    float *x = audio(36 * 16000);
    for (size_t i = 0; i < nl; i++) {
        char what[64];
        snprintf(what, sizeof what, "%zu samples", lens[i]);
        cohere_run_checks(c, m, x, lens[i], what);
    }
    if (deep) {
        cohere_run_checks(c, m, x, 35 * 16000, "35 s");
        pk_cohere_opts o;
        pk_cohere_defaults(&o);
        const uint32_t *ids;
        g_cases++;
        if (pk_cohere_run(c, x, 35 * 16000 + 1, &o, &ids) != -1)
            FAIL("a chunk over 35 s was run");
        o.language = "xx";
        g_cases++;
        if (pk_cohere_run(c, x, 16000, &o, &ids) != -2 || pk_cohere_language(m, "xx") || !pk_cohere_language(m, "ja"))
            FAIL("a language the model does not take");
        /* a recording's chunks, on three threads and on one: the same
         * tokens and times */
        pk_cohere_defaults(&o);
        o.max_chunk_s = 10;
        const pk_audio X = pk_audio_floats(x, 36 * 16000);
        cohere_kept *k3 = calloc(1, sizeof *k3), *k1 = calloc(1, sizeof *k1);
        pk_cohere *c1 = pk_cohere_new(m, 1);
        g_cases++;
        if (pk_cohere_transcribe(c, &X, &o, cohere_keep, k3) || pk_cohere_transcribe(c1, &X, &o, cohere_keep, k1))
            FAIL("pk_cohere_transcribe failed");
        g_cases++;
        if (k3->n != k1->n || k3->chunks != k1->chunks || k3->chunks < 2 || memcmp(k3->ids, k1->ids, k1->n * sizeof k1->ids[0])
            || memcmp(k3->times, k1->times, k1->n * sizeof k1->times[0]))
            FAIL("three threads and one differ: %zu tokens in %zu chunks against %zu in %zu", k3->n, k3->chunks,
                 k1->n, k1->chunks);
        o.max_chunk_s = 36;
        g_cases++;
        if (pk_cohere_transcribe(c, &X, &o, cohere_keep, k3) != -1)
            FAIL("chunks of 36 s were taken");
        pk_cohere_free(c1);
        free(k3);
        free(k1);
    }
    free(x);
    pk_cohere_free(c);
}

/* A bit flipped in the word times' tables, which the tables' own flips
 * (flip_cases) do not reach: the file is refused, or its words are still
 * in their bounds. */
static void cohere_table_flips(void) {
    static const char *const names[] = { "align.piece", "align.merge", "align.char", "align.fold",
                                         "align.class", "align.compose", "align.dil" };
    size_t n;
    unsigned char *f = fresh(&n);
    float *x = audio(24000);
    int loaded = 0;
    for (int it = 0; it < 3000; it++) {
        unsigned char *c = malloc(n);
        memcpy(c, f, n);
        for (int k = 0; k < 1 + it % 2; k++) {
            const int t = find_tensor(&g_m, names[rnd() % (sizeof names / sizeof names[0])]);
            c[dsc(c, t)->offset + rnd() % dsc(c, t)->bytes] ^= (unsigned char)(1u << (rnd() & 7));
        }
        char e[256] = "";
        pk_model *m = pk_model_from_bytes(c, n, e, sizeof e);
        g_cases++;
        if (m) {
            if (loaded++ % 8 == 0) {
                pk_cohere *co = pk_cohere_new(m, 1);
                cohere_run_checks(co, m, x, 24000, "a table's bit flipped");
                pk_cohere_free(co);
            }
        } else if (!e[0]) {
            FAIL("table flip %d: refused without a reason", it);
        }
        pk_model_free(m);
        free(c);
    }
    free(x);
    free(f);
    printf("pkfcheck: %d of 3000 flips in the word times' tables loaded\n", loaded);
}

/* ------------------------------------------- a GigaAM Multilingual v2 model --- */

static void gigaam_param_cases(void) {
#define GP(what, key, stmt) CORRUPT(what, (void)(prm(c, find_param(&g_m, key))->stmt))
    CORRUPT("param key unterminated", memset(prm(c, 3)->key, 'x', PK_KEY));
    CORRUPT("param key empty", prm(c, 3)->key[0] = 0);
    CORRUPT("bytes after a param key", prm(c, 3)->key[PK_KEY - 1] = 'x');
    CORRUPT("a param twice", memcpy(prm(c, 4)->key, prm(c, 3)->key, PK_KEY));
    CORRUPT("param kind 3", prm(c, 3)->kind = 3);
    GP("int where float is", "rms_eps", kind = PK_PARAM_U32);
    GP("signed where unsigned is", "n_fft", kind = PK_PARAM_I32);
    GP("sample rate 8000", "sample_rate", v.u = 8000);
    GP("n_fft 512", "n_fft", v.u = 512);
    GP("win_length 400", "win_length", v.u = 400);
    GP("hop_length 0", "hop_length", v.u = 0);
    GP("n_mels 8", "n_mels", v.u = 8);
    GP("fe_c1 8", "fe_c1", v.u = 8);
    GP("fe_c3 not mult 32", "fe_c3", v.u = 48);
    GP("fe_causal 0", "fe_causal", v.u = 0);
    GP("n_stacks 0", "n_stacks", v.u = 0);
    GP("n_stacks 5", "n_stacks", v.u = 5);
    GP("d_model not mult 32", "d_model", v.u = 48);
    GP("q_dim != v_dim", "q_dim", v.u = 32);
    GP("rms_eps 0", "rms_eps", v.f = 0.0f);
    GP("rms_eps NaN", "rms_eps", v.f = NAN);
    GP("rope_theta 1", "rope_theta", v.f = 1.0f);
    GP("s0.ds 3", "s0.ds", v.u = 3);
    GP("s0.dim not mult 32", "s0.dim", v.u = 48);
    GP("s0.heads mismatch", "s0.heads", v.u = 3);
    GP("s0.kernel even", "s0.kernel", v.u = 4);
    GP("s1.layers past tensors", "s1.layers", v.u++);
    GP("film_mask past total_layers", "film_mask", v.u = 1u << 10);
    GP("n_langs mismatch metadata", "n_langs", v.u = 5);
    GP("lang_dim 0 with langs", "lang_dim", v.u = 0);
    GP("fusion_hidden not mult 32", "fusion_hidden", v.u = 48);
    GP("vocab mismatch pieces", "vocab", v.u--);
    GP("pred_hidden not mult 32", "pred_hidden", v.u = 48);
    GP("pred_layers 2", "pred_layers", v.u = 2);
    GP("joint_hidden not mult 32", "joint_hidden", v.u = 48);
    GP("max_symbols 0", "max_symbols", v.u = 0);
    GP("a param missing", "hop_length", key[9] = 'x');
#undef GP
    model e = g_m;
    e.p[e.np] = e.p[5];
    e.np++;
    expect_invalid("a param twice, the copy added", &e);
    e = g_m;
    e.p[e.np] = e.p[0];
    strcpy(e.p[e.np].key, "flavour");
    e.np++;
    expect_model("a param this build does not know", &e, 0);
}

static void gigaam_engine_cases(const pk_model *m, int deep);

static void gigaam_meaning_cases(void) {
    model e;
    static const char *drop[] = { "fe.c1.w", "fe.c2.w", "fe.out.w", "s0.proj", "s1.proj_t",
                                  "l0.ff1.up.scale", "l0.att.qk", "l0.conv.dw", "l0.film.w",
                                  "enc.out_norm", "lang.embed", "fusion.w0_x", "dec.embed",
                                  "dec.l0.wx", "joint.out.w", "mel.window", "vad.head.b" };
    for (size_t i = 0; i < sizeof drop / sizeof drop[0]; i++) {
        e = g_m;
        int k = find_tensor(&e, drop[i]);
        memmove(&e.t[k], &e.t[k + 1], (size_t)(e.nt - k - 1) * sizeof e.t[0]);
        e.nt--;
        char what[96];
        snprintf(what, sizeof what, "no %s", drop[i]);
        expect_model(what, &e, 0);
    }
    e = g_m;
    e.t[e.nt] = e.t[find_tensor(&g_m, "fe.c1.b")];
    strcpy(e.t[e.nt].name, "extra.w");
    e.nt++;
    expect_model("a tensor that is not the model's", &e, 0);
    e = g_m;
    e.t[e.nt] = e.t[find_tensor(&g_m, "fe.c1.b")];
    e.nt++;
    expect_invalid("a tensor twice, the copy added", &e);

    int ffup = find_tensor(&g_m, "l0.ff1.up");
    CORRUPT("a shape transposed", (dsc(c, ffup)->dims[0] = g_m.t[ffup].d1,
                                   dsc(c, ffup)->dims[1] = g_m.t[ffup].d0));
    {
        int nw = find_tensor(&g_m, "l0.att.norm");
        e = g_m;
        e.t[nw].type = PK_Q8;
        e.t[nw].bytes /= 4;
        expect_model("an int8 vector where a float one is", &e, 0);
        int sc = find_tensor(&g_m, "l0.att.qk.scale");
        e = g_m;
        e.t[sc].d0 /= 2;
        e.t[sc].bytes /= 2;
        expect_model("a scale for half the rows", &e, 0);
    }
    static const struct { const char *name; size_t at; float v; } bad[] = {
        { "fe.c1.b", 0, NAN }, { "l0.att.norm", 3, NAN }, { "l1.norm", 5, INFINITY },
        { "l0.att.qk.scale", 5, NAN }, { "l0.conv.dw", 8, NAN }, { "l0.film.b", 1, -INFINITY },
        { "enc.out_norm", 0, NAN }, { "lang.embed", 2, INFINITY }, { "fusion.b1", 1, NAN },
        { "dec.embed", 0, NAN }, { "joint.out.b", 0, INFINITY }, { "mel.fb", 10, -INFINITY },
        { "vad.lstm.wx", 1000, NAN },
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, find_tensor(&g_m, bad[i].name), bad[i].at, bad[i].v);
        char what[96];
        snprintf(what, sizeof what, "%g in %s", bad[i].v, bad[i].name);
        expect(what, c, n, 0);
        free(c);
    }
    /* the output norm's eps, which enters squared: 0, a square that rounds
     * to 0, and one past a float's range refused; a negative one, whose
     * square is the positive one's, taken */
    static const struct { float v; int ok; } eps[] = {
        { 0.0f, 0 }, { 1e-20f, 0 }, { -1e-20f, 0 }, { 3e19f, 0 }, { 1e-14f, 1 }, { -0.2f, 1 },
    };
    for (size_t i = 0; i < sizeof eps / sizeof eps[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, find_tensor(&g_m, "enc.out_norm"), 1, eps[i].v);
        char what[96];
        snprintf(what, sizeof what, "enc.out_norm's eps %g", eps[i].v);
        expect(what, c, n, eps[i].ok);
        free(c);
    }
    static const char *tables[] = { "enc.rope", "vad.fft.cos", "vad.fft.sin", "vad.stft.window" };
    for (size_t i = 0; i < sizeof tables / sizeof tables[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        int t = find_tensor(&g_m, tables[i]);
        float v;
        memcpy(&v, c + dsc(c, t)->offset + 12, 4);
        poke(c, t, 3, v + 1e-3f);
        char what[96];
        snprintf(what, sizeof what, "a wrong value in %s", tables[i]);
        expect(what, c, n, 0);
        free(c);
    }
    /* a frontend whose first convolution is wider than its second, fe_c1
     * 64 to fe_c2 16, which bind_gigaam takes: conv2's patches hold 9 x C1
     * inputs, more than conv3's 9 x C2, and run inside the engine's
     * scratch, where under ASan (make check-sanitize) conv2 wrote past one
     * sized by C2 alone */
    {
        const uint32_t C1 = 64, C2 = g_m.p[find_param(&g_m, "fe_c2")].v.u;
        float *w1 = malloc((size_t)C1 * 9 * sizeof *w1), *b1 = malloc(C1 * sizeof *b1);
        float *w2 = malloc((size_t)C2 * 9 * C1 * sizeof *w2);
        for (size_t i = 0; i < (size_t)C1 * 9; i++)
            w1[i] = (float)((int)(i * 37 % 61) - 30) / 256.0f;
        for (size_t i = 0; i < C1; i++)
            b1[i] = (float)((int)(i * 11 % 13) - 6) / 64.0f;
        for (size_t i = 0; i < (size_t)C2 * 9 * C1; i++)
            w2[i] = (float)((int)(i * 29 % 53) - 26) / 1024.0f;
        e = g_m;
        e.p[find_param(&e, "fe_c1")].v.u = C1;
        int k = find_tensor(&e, "fe.c1.w");
        e.t[k].d0 = C1, e.t[k].data = (const unsigned char *)w1, e.t[k].bytes = (size_t)C1 * 9 * sizeof *w1;
        k = find_tensor(&e, "fe.c1.b");
        e.t[k].d0 = C1, e.t[k].data = (const unsigned char *)b1, e.t[k].bytes = C1 * sizeof *b1;
        k = find_tensor(&e, "fe.c2.w");
        e.t[k].d1 = 9 * C1, e.t[k].data = (const unsigned char *)w2, e.t[k].bytes = (size_t)C2 * 9 * C1 * sizeof *w2;
        size_t n;
        unsigned char *c = build(&e, &n);
        char err[256] = "";
        pk_model *m = pk_model_from_bytes(c, n, err, sizeof err);
        g_cases++;
        if (!m) {
            FAIL("a frontend wider at conv1 than at conv2: %s", err);
        } else {
            gigaam_engine_cases(m, 0);
            pk_model_free(m);
        }
        free(c);
        free(w1), free(b1), free(w2);
    }
    static const struct { const char *name; size_t at; } extreme[] = {
        { "fe.out.w.scale", 0 }, { "l0.att.norm", 1 }, { "l0.conv.dw", 0 },
        { "fusion.b1", 0 }, { "joint.out.b", 0 },
    };
    for (size_t i = 0; i < sizeof extreme / sizeof extreme[0]; i++) {
        size_t n;
        unsigned char *c = fresh(&n);
        poke(c, find_tensor(&g_m, extreme[i].name), extreme[i].at, 0x1.fffffep+127f);
        char err[256] = "";
        pk_model *m = pk_model_from_bytes(c, n, err, sizeof err);
        g_cases++;
        if (!m) {
            FAIL("a finite extreme value in %s: %s", extreme[i].name, err);
        } else {
            gigaam_engine_cases(m, 0);
            pk_model_free(m);
        }
        free(c);
    }
}

typedef struct {
    int32_t ids[4096];
    int64_t times[4096];
    size_t n, chunks;
} gigaam_kept;

static int gigaam_keep(void *arg, const pk_chunk_out *c) {
    gigaam_kept *k = arg;
    k->chunks++;
    for (long i = 0; i < c->heard.n_toks && k->n < 4096; i++) {
        k->ids[k->n] = c->heard.toks[i].id;
        k->times[k->n++] = (c->at.start + c->heard.toks[i].start) * 1000003ll + (c->at.start + c->heard.toks[i].end);
    }
    return 0;
}

static void gigaam_engine_cases(const pk_model *m, int deep) {
    pk_asr *a = pk_asr_new(m, deep ? 3 : 1);
    g_cases++;
    if (!a) {
        FAIL("pk_asr_new (gigaam)");
        return;
    }
    if (!deep) {
        static const size_t lens[] = { 0, 160, 320, 640, 2 * 16000 };
        for (size_t i = 0; i < sizeof lens / sizeof lens[0]; i++) {
            float *x = audio(lens[i]);
            char what[64];
            snprintf(what, sizeof what, "gigaam %zu samples", lens[i]);
            run(a, m, x, lens[i], what);
            free(x);
        }
        pk_asr_free(a);
        return;
    }
    {
        pk_model_caps caps;
        pk_model_caps_get(m, &caps);
        pk_ask ok_lang = { .language = "ru" };
        pk_ask bad_lang = { .language = "zz" };
        pk_ask ctx = { .context = "hello" };
        pk_ask clean = { .style = PK_STYLE_CLEAN };
        char err[256] = "";
        float *y = audio(16000);
        pk_heard got;
        g_cases++;
        if (pk_asr_check(m, &ok_lang, err, sizeof err) != 0
            || pk_asr_check(m, &bad_lang, err, sizeof err) != -1 || !err[0]
            || pk_asr_check(m, &ctx, err, sizeof err) != -1 || !err[0]
            || pk_asr_check(m, &clean, err, sizeof err) != -1 || !err[0]
            || pk_asr_run(a, y, 16000, &bad_lang, &got) != -1
            || pk_asr_run(a, y, 16000, &ok_lang, &got) < 0
            || caps.task != PK_TASK_ASR || !caps.streams || !caps.takes_language || caps.takes_context
            || !caps.fast_mode || !caps.word_times || caps.styles != (1u << PK_STYLE_VERBATIM)
            || strcmp(caps.family, "gigaam-rnnt") || strlen(caps.id) != 64)
            FAIL("what a GigaAM model's transcriber takes and refuses");
        free(y);
    }

    static const size_t lens[] = { 0, 1, 319, 320, 321, 480, 640, 960, 1280, 1600, 4000, 16000, 16640, 48000 };
    float *x = audio(35 * 16000);
    for (size_t i = 0; i < sizeof lens / sizeof lens[0]; i++) {
        char what[64];
        snprintf(what, sizeof what, "gigaam %zu samples", lens[i]);
        run(a, m, x, lens[i], what);
    }

    /* NaN and Inf samples are heard as 0; huge finite samples run safely */
    {
        const size_t n = 2 * 16000;
        float *y = malloc(n * sizeof *y), *z = malloc(n * sizeof *z);
        memcpy(y, x, n * sizeof *y);
        memcpy(z, x, n * sizeof *z);
        for (size_t i = 0; i < n; i += 97) {
            y[i] = i % 3 == 0 ? NAN : i % 3 == 1 ? INFINITY : -INFINITY;
            z[i] = 0;
        }
        pk_heard h1, h2;
        const long n1 = pk_asr_run(a, z, n, NULL, &h1);
        int32_t *ids1 = malloc(((size_t)(n1 > 0 ? n1 : 1)) * sizeof *ids1);
        for (long i = 0; i < n1; i++)
            ids1[i] = h1.toks[i].id;
        const long n2 = pk_asr_run(a, y, n, NULL, &h2);
        g_cases++;
        int same = n1 >= 0 && n1 == n2;
        for (long i = 0; same && i < n1; i++)
            same = ids1[i] == h2.toks[i].id;
        if (!same)
            FAIL("gigaam: NaN/Inf samples not heard as 0");
        free(ids1);
        for (size_t i = 0; i < n; i += 7)
            y[i] = i % 2 ? 1e30f : -3e38f;
        run(a, m, y, n, "gigaam samples of 1e30");
        free(y);
        free(z);
    }

    /* chunked recording on 3 threads vs 1 thread, default and --fast, auto and --language ru */
    for (int fast = 0; fast < 2; fast++) {
        pk_asr *a1 = pk_asr_new(m, 1);
        pk_asr_set_fast_mode(a, fast);
        pk_asr_set_fast_mode(a1, fast);
        pk_transcribe_opts o;
        pk_transcribe_defaults(m, &o);
        o.max_chunk_s = 10;
        if (fast)
            o.ask.language = "ru";
        const pk_audio X = pk_audio_floats(x, 35 * 16000);
        gigaam_kept *k3 = calloc(1, sizeof *k3), *k1 = calloc(1, sizeof *k1);
        g_cases++;
        if (pk_asr_transcribe(a, &X, &o, gigaam_keep, k3)
            || pk_asr_transcribe(a1, &X, &o, gigaam_keep, k1))
            FAIL("gigaam: pk_asr_transcribe failed (fast=%d)", fast);
        g_cases++;
        if (k3->n != k1->n || k3->chunks != k1->chunks || k3->chunks < 2
            || memcmp(k3->ids, k1->ids, k1->n * sizeof k1->ids[0])
            || memcmp(k3->times, k1->times, k1->n * sizeof k1->times[0]))
            FAIL("gigaam (fast=%d): 3 threads and 1 differ (%zu vs %zu tokens)", fast, k3->n, k1->n);
        free(k3);
        free(k1);
        pk_asr_free(a1);
    }
    pk_asr_set_fast_mode(a, 0);
    free(x);
    pk_asr_free(a);
}

static void flip_cases(void) {
    size_t n;
    unsigned char *f = fresh(&n);
    const size_t span = (size_t)hdr(f)->data_off;
    uint64_t s = 0x243F6A8885A308D3ull;
    int loaded = 0, ran = 0;
    for (int it = 0; it < 20000; it++) {
        unsigned char *c = malloc(n);
        memcpy(c, f, n);
        for (int k = 0; k < 1 + it % 3; k++) {
            s = s * 6364136223846793005ull + 1442695040888963407ull;
            c[(s >> 33) % span] ^= (unsigned char)(1u << ((s >> 29) & 7));
        }
        char e[256] = "";
        pk_model *m = pk_model_from_bytes(c, n, e, sizeof e);
        g_cases++;
        if (m) {
            /* a flip that loads hit something the binder lets vary - a
             * param within its range, text, a name's spelling - and the
             * engine must still run on it */
            loaded++;
            if (ran < 400 && it % 4 == 0) {
                ran++;
                if (g_cohere)
                    cohere_engine_cases(m, 0);
                else if (g_gigaam)
                    gigaam_engine_cases(m, 0);
                else if (g_embed)
                    embed_engine_cases(m, 0);
                else if (g_diar)
                    diar_engine_cases(m, 0);
                else
                    engine_cases(m, 0);
            }
        } else if (!e[0]) {
            FAIL("flip %d: refused without a reason", it);
        }
        pk_model_free(m);
        free(c);
    }
    free(f);
    printf("pkfcheck: %d of 20000 flips loaded, the engine run on %d of them\n", loaded, ran);
}

static void write_wav(const char *path) {
    char err[256];
    pk_wav_out *o = pk_wav_create(path, 16000, 0, err, sizeof err);
    float *x = audio(35 * 16000);
    if (!o || pk_wav_write(o, x, 35 * 16000) || pk_wav_finish(o, err, sizeof err))
        FAIL("writing %s: %s", path, err);
    free(x);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: pkfcheck tests/data/tiny.pkf [WAV_OUT], or tests/data/tiny-diar.pkf\n");
        return 2;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        printf("pkfcheck: cannot open %s\n", argv[1]);
        return 2;
    }
    fseek(fp, 0, SEEK_END);
    g_n = (size_t)ftell(fp);
    fseek(fp, 0, SEEK_SET);
    g_file = malloc(g_n);
    if (fread(g_file, 1, g_n, fp) != g_n) {
        printf("pkfcheck: cannot read %s\n", argv[1]);
        return 2;
    }
    fclose(fp);
    char err[256];
    if (pk_pkf_validate(g_file, g_n, err, sizeof err)) {
        printf("pkfcheck: %s is not valid: %s\n", argv[1], err);
        return 1;
    }
    parse(g_file, &g_m);
    g_diar = !strcmp(g_m.arch, "sortformer");
    g_embed = !strcmp(g_m.arch, "redimnet2");
    g_cohere = !strcmp(g_m.arch, "cohere-asr");
    g_gigaam = !strcmp(g_m.arch, "gigaam-rnnt");
    g_haas = !strcmp(g_m.arch, "haas-tdt");
    if (g_m.nt + 2 > MAXT || g_m.np + 2 > MAXP) {
        printf("pkfcheck: %s is bigger than this test's tables\n", argv[1]);
        return 2;
    }

    int at = 0, valid, trunc, corrupt, meaning, graph, engine;
    valid_cases(argv[1]);
    valid = g_cases - at, at = g_cases;
    truncated_cases();
    trunc = g_cases - at, at = g_cases;
    header_cases();
    param_cases();
    descriptor_cases();
    if (!g_diar && !g_embed)
        vocab_cases();                   /* a recognizer's, and a Cohere model's */
    meta_cases();
    corrupt = g_cases - at, at = g_cases;
    if (g_cohere) {
        cohere_meaning_cases();
    } else if (g_gigaam) {
        gigaam_meaning_cases();
        slim_cases();
    } else if (g_embed) {
        embed_meaning_cases();
    } else if (g_diar) {
        diar_meaning_cases();
    } else {
        meaning_cases();
        slim_cases();
    }
    meaning = g_cases - at, at = g_cases;
#ifdef PK_QNN
    if (g_cohere)
        cohere_graph_cases();
    else if (!g_diar && !g_embed)
        graph_cases();
#endif
    graph = g_cases - at, at = g_cases;
    pk_model *m = pk_model_from_bytes(g_file, g_n, err, sizeof err);
    if (m) {
        if (g_cohere)
            cohere_engine_cases(m, 1), cohere_word_cases(m);
        else if (g_gigaam)
            gigaam_engine_cases(m, 1);
        else if (g_embed)
            embed_engine_cases(m, 1);
        else if (g_diar)
            diar_engine_cases(m, 1);
        else
            engine_cases(m, 1);
        if (g_haas)
            haas_text_cases(m);
        pk_model_free(m);
    }
    engine = g_cases - at, at = g_cases;
    flip_cases();
    if (g_cohere)
        cohere_table_flips();
    if (argc > 2)
        write_wav(argv[2]);
    printf("pkfcheck: valid %d, truncated %d, corrupt %d, meaning %d, graph %d, engine %d, flipped %d\n",
           valid, trunc, corrupt, meaning, graph, engine, g_cases - at);

    free(g_file);
    if (g_bad) {
        printf("pkfcheck: %d of %d cases wrong\n", g_bad, g_cases);
        return 1;
    }
    printf("pkfcheck: %d cases, every one loaded, refused or run as it should be\n", g_cases);
    return 0;
}
