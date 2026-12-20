/* GigaAM Multilingual v2: features, Zapformer encoder, language conditioning
 * and e2e RNN-T decoder (core/gigaam.h, docs/GIGAAM.md).
 *
 * Plain C11 over backend/kernels.h and core/vmath.h: no intrinsics, no libm
 * transcendentals, and every parallel pass produces the same bits at any
 * thread count and on every backend.
 */
#include "gigaam.h"
#include "kernels.h"
#include "os.h"
#include "vmath.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef PK_ANE
#include "ane.h"
#endif
#ifdef PK_QNN
#include "qnn.h"
#endif
#if defined(PK_ANE) || defined(PK_QNN)
#define GA_NPU 1                 /* an NPU's encoder may stand in for the CPU's */
#endif

#define GA_ATT_BLOCK 16
#define GA_TUNE_AT   2
#define GA_TUNE_MIN  128u    /* >= ~5 s at 40 ms frames */

static uint32_t min32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t up16(uint32_t x) { return (x + 15u) & ~15u; }

/* bytes of memory, 64-byte aligned, or NULL, as co_alloc: Windows's C
 * library has no posix_memalign, and Android's has aligned_alloc only from
 * API 28 (tests/adb.sh builds for 24) */
#ifdef _WIN32
#include <malloc.h>
static void *ga_alloc(size_t bytes) { return _aligned_malloc(bytes ? ((bytes + 63) & ~(size_t)63) : 64, 64); }
static void ga_free(void *p) { _aligned_free(p); }
#else
static void *ga_alloc(size_t bytes) {
    void *p = NULL;
    return posix_memalign(&p, 64, bytes ? bytes : 64) ? NULL : p;
}
static void ga_free(void *p) { free(p); }
#endif

static int ga_grow(void **p, size_t *cap, size_t bytes) {
    if (bytes <= *cap)
        return 0;
    size_t n = *cap ? *cap : 4096;
    while (n < bytes)
        n *= 2;
    void *q = ga_alloc(n);
    if (!q)
        return -1;
    ga_free(*p);
    *p = q;
    *cap = n;
    return 0;
}

/* SwishL and SwishR, GigaAM's two swishes: u = alpha x - beta, then
 * u sigmoid(u) - a x + b, with the model's constants as
 * tools/piquito_tools/gigaam_ref.py and the GPU shaders have them. Here
 * they are pk_k_swish's p = { alpha, -beta, -a, b }: adding a negation is
 * subtracting, bit for bit (tests/kcheck, "swish as written"). They run in
 * the kernels and not here because core/ on x86 has no FMA instruction,
 * which made every sigmoid's eight fmaf pk_fmaf_soft: about a third of
 * GigaAM's CPU time on a 12900HK, which the kernels took from 26.0x to
 * 43.7x, and 12.1x to 28.4x on a Surface Pro 8 (backend/avx2/CLIMB.md,
 * 2026-12-20). */
static const float GA_SWISH_L[4] = { 0.639521598815918f, -2.087040662765503f, -0.021007252857089043f,
                                     0.2303316444158554f };
static const float GA_SWISH_R[4] = { 0.683202862739563f, -0.31602001190185547f, -0.012898006476461887f,
                                     0.133248575988922f };

/* ------------------------------------------------------------ 320-pt FFT --- */

/* Real 320-point power spectrum via 5 x 64 Cooley-Tukey: five 64-point
 * radix-2 FFTs combined by a 5-point DFT with precomputed 320-point twiddles
 * from pk_sincosf. Exact IEEE arithmetic, zero libm calls. */
typedef struct {
    float c64[32], s64[32];
    float c320[320], s320[320];
    uint8_t rev6[64];
} ga_fft320;

static void ga_fft320_init(ga_fft320 *f) {
    const double two_pi = 6.283185307179586476925286766559;
    for (uint32_t k = 0; k < 32; k++) {
        float s, c;
        pk_sincosf((float)(two_pi * (double)k / 64.0), &s, &c);
        f->c64[k] = c;
        f->s64[k] = -s;  /* exp(-2pi i k / 64) */
    }
    for (uint32_t k = 0; k < 320; k++) {
        float s, c;
        pk_sincosf((float)(two_pi * (double)k / 320.0), &s, &c);
        f->c320[k] = c;
        f->s320[k] = -s; /* exp(-2pi i k / 320) */
    }
    for (uint32_t i = 0; i < 64; i++) {
        uint32_t r = 0;
        for (int b = 0; b < 6; b++)
            r = (r << 1) | ((i >> b) & 1u);
        f->rev6[i] = (uint8_t)r;
    }
}

static void fft64_real(const ga_fft320 *f, const float *in, uint32_t stride,
                       float *re, float *im) {
    for (uint32_t i = 0; i < 64; i++) {
        re[f->rev6[i]] = in[(size_t)i * stride];
        im[f->rev6[i]] = 0.0f;
    }
    for (uint32_t len = 2; len <= 64; len <<= 1) {
        const uint32_t half = len >> 1;
        const uint32_t step = 64 / len;
        for (uint32_t i = 0; i < 64; i += len) {
            for (uint32_t j = 0; j < half; j++) {
                const uint32_t idx = j * step;
                const float wr = f->c64[idx], wi = f->s64[idx];
                const uint32_t a = i + j, b = a + half;
                const float br = re[b], bi = im[b];
                const float tr = wr * br - wi * bi;
                const float ti = wr * bi + wi * br;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] = re[a] + tr;
                im[a] = im[a] + ti;
            }
        }
    }
}

static void stft320_power(const ga_fft320 *f, const float *x, const float *win, float *pwr) {
    float y[320];
    for (uint32_t i = 0; i < 320; i++) {
        float v = isfinite(x[i]) ? x[i] : 0.0f;
        y[i] = v * win[i];
    }
    float ar[5][64], ai[5][64];
    for (uint32_t q = 0; q < 5; q++)
        fft64_real(f, y + q, 5, ar[q], ai[q]);
    for (uint32_t k = 0; k <= 160; k++) {
        const uint32_t m = k & 63u;
        float sr = ar[0][m], si = ai[0][m];
        for (uint32_t q = 1; q < 5; q++) {
            const uint32_t tw = (q * k) % 320u;
            const float wr = f->c320[tw], wi = f->s320[tw];
            const float xr = ar[q][m], xi = ai[q][m];
            sr += wr * xr - wi * xi;
            si += wr * xi + wi * xr;
        }
        pwr[k] = sr * sr + si * si;
    }
}

/* ----------------------------------------------------------- workspace --- */

typedef struct {
    float *sc;           /* [GA_ATT_BLOCK * Tp] */
    size_t sc_cap;
    float *patch;        /* im2col scratch for frontend conv2/conv3 */
    size_t patch_cap;
} ga_thread;

struct pk_gigaam {
    const pk_model  *m;
    const pk_gigaamw *w;
    pk_pool *pool;
    int nth, fast, wide, tune, qb64;
    uint32_t lang_slot;

    ga_fft320 fft;
    pk_gigaam_times times;
    ga_thread *tws;

    /* per-utterance language conditioning vectors */
    float *film_gb;      /* [n_layers][2 * max_dim] (only film layers populated) */
    uint32_t max_dim;
    float *fusion_b0;    /* [fusion_hidden] */

    /* features & frontend buffers */
    float *feat;         /* [T0][n_mels] */
    size_t feat_cap;
    float *f1, *f2, *f3, *f4;
    size_t f1_cap, f2_cap, f3_cap, f4_cap;

    /* encoder buffers */
    float *x;            /* [T_pad][D] (stream across stacks) */
    float *sres;         /* [T_s][in_dim] */
    float *sx, *bypass, *lres; /* [T_s][Ds] */
    float *u;            /* [T_s][max(Fs, 3*Ds, fusion_hidden)] */
    float *n, *r;        /* [T_s][Ds] */
    float *qk;           /* [T_s][2*Ds] */
    float *ao;           /* [T_s][Ds] */
    float *kp, *vp;      /* [H][Tp][dk], [H][T_valid][dk] */
    float *rc, *rs;      /* [T_s][q_dim/2] */
    float *cmean;        /* [max_dim] */
    size_t enc_cap;

    /* int8 activations & SME/AMX packed buffer */
    int8_t *aq;
    float  *ad;
    size_t aq_cap, ad_cap;
    pk_packed packed;

#ifdef GA_NPU
    /* the encoder on the Neural Engine (pk_gigaam_set_ane) or the Hexagon
     * NPU (pk_gigaam_set_qnn), its language input, and its frames out */
    struct pk_ane *ane;
    struct pk_qnn *qnn;
    float *cond;         /* [pk_gigaam_cond_len] */
    float *ane_x;        /* [T2][D] */
    size_t ane_x_cap;
#endif

    /* decoder buffers */
    float *fproj;        /* [T_orig][J] */
    size_t fproj_cap;
    float *dh, *dc, *gates, *gp, *z, *logit;
    pk_act dact;
    pk_ftok *toks;
    size_t ntoks, toks_cap;
};

int pk_model_gigaam(const pk_model *m) { return m && m->ga != NULL; }

int pk_gigaam_lang_slot(const pk_model *m, const char *lang) {
    if (!m || !m->ga)
        return -1;
    if (!lang || !*lang || !strcmp(lang, "auto"))
        return 0;
    const char *want = !strcmp(lang, "kz") ? "kk" : lang;
    const size_t n = strlen(want);
    const char *list = pk_model_meta(m, "languages");
    int idx = 1;
    for (const char *p = list; p && *p; idx++) {
        const size_t len = strcspn(p, ", ");
        if (len == n && !memcmp(p, want, n))
            return idx <= (int)m->ga->n_langs ? idx : -1;
        p += len;
        p += strspn(p, ", ");
    }
    return -1;
}

uint32_t pk_gigaam_cond_len(const pk_model *m) {
    const pk_gigaamw *w = m->ga;
    if (!w || !w->n_langs || !w->lang_embed)
        return 0;
    uint32_t n = 0;
    for (uint32_t s = 0; s < w->n_stacks; s++)
        for (uint32_t l = 0; l < w->stacks[s].layers; l++)
            if (w->layers[w->stacks[s].layer0 + l].film_w)
                n += 2 * w->stacks[s].dim;
    return n + w->fusion_hidden;
}

#ifdef GA_NPU
/* An NPU's language input: each FiLM layer's gamma and beta in layer
 * order, then the fusion's bias, the language's columns folded in - the
 * vectors update_lang_vectors computed, in the order
 * tools/ane/gigaam_encoder.py's cond_layout gives the program and
 * npu/qnn.c's make_gigaam_graph the graph */
static void fill_cond(pk_gigaam *g) {
    const pk_gigaamw *w = g->w;
    if (!g->cond)
        return;
    float *c = g->cond;
    for (uint32_t s = 0; s < w->n_stacks; s++)
        for (uint32_t l = 0; l < w->stacks[s].layers; l++) {
            const uint32_t gi = w->stacks[s].layer0 + l, n = 2 * w->stacks[s].dim;
            if (!w->layers[gi].film_w)
                continue;
            memcpy(c, g->film_gb + (size_t)gi * 2 * g->max_dim, n * sizeof *c);
            c += n;
        }
    if (w->fusion_hidden)
        memcpy(c, g->fusion_b0, w->fusion_hidden * sizeof *c);
}
#endif

static void update_lang_vectors(pk_gigaam *g) {
    const pk_gigaamw *w = g->w;
    if (!w->n_langs || !w->lang_embed)
        return;
    const uint32_t L = w->lang_dim;
    const float *emb = w->lang_embed + (size_t)g->lang_slot * L;
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        const uint32_t Ds = w->stacks[s].dim;
        for (uint32_t l = 0; l < w->stacks[s].layers; l++) {
            const uint32_t gi = w->stacks[s].layer0 + l;
            const pk_ga_layer *ly = &w->layers[gi];
            if (!ly->film_w)
                continue;
            float *out = g->film_gb + (size_t)gi * 2 * g->max_dim;
            for (uint32_t r = 0; r < 2 * Ds; r++) {
                const float *row = ly->film_w + (size_t)r * L;
                float acc = 0.0f;
                for (uint32_t k = 0; k < L; k++)
                    acc = pk_fmaf(row[k], emb[k], acc);
                out[r] = acc + ly->film_b[r];
            }
        }
    }
    if (w->fusion_hidden > 0) {
        for (uint32_t r = 0; r < w->fusion_hidden; r++) {
            const float *row = w->fusion_w0_l + (size_t)r * L;
            float acc = 0.0f;
            for (uint32_t k = 0; k < L; k++)
                acc = pk_fmaf(row[k], emb[k], acc);
            g->fusion_b0[r] = acc + w->fusion_b0[r];
        }
    }
#ifdef GA_NPU
    fill_cond(g);
#endif
}

int pk_gigaam_set_language(pk_gigaam *g, const char *lang) {
    if (!g)
        return -1;
    const int slot = pk_gigaam_lang_slot(g->m, lang);
    if (slot < 0)
        return -1;
    if ((uint32_t)slot != g->lang_slot) {
        g->lang_slot = (uint32_t)slot;
        update_lang_vectors(g);
    }
    return 0;
}

#ifdef PK_ANE
int pk_gigaam_set_ane(pk_gigaam *g, struct pk_ane *e) {
    const uint32_t n = pk_gigaam_cond_len(g->m);
    float *cond = NULL;
    if (e && (pk_ane_cond_len(e) != n || (n && !(cond = malloc(n * sizeof *cond)))))
        return -1;
    free(g->cond);
    g->cond = cond;
    g->ane = e;
    fill_cond(g);
    return 0;
}

#endif

#ifdef PK_QNN
int pk_gigaam_set_qnn(pk_gigaam *g, struct pk_qnn *e) {
    const uint32_t n = pk_gigaam_cond_len(g->m);
    if (e && pk_qnn_cond_len(e) != n)
        return -1;
    if (e && n && !g->cond && !(g->cond = malloc(n * sizeof *g->cond)))
        return -1;
    g->qnn = e;
    fill_cond(g);
    return 0;
}
#endif

#ifdef GA_NPU
const float *pk_gigaam_cond(const pk_gigaam *g) { return g->ane || g->qnn ? g->cond : NULL; }
#endif

pk_gigaam *pk_gigaam_new(const pk_model *m, int threads) {
    if (!m || !m->ga)
        return NULL;
    pk_gigaam *g = calloc(1, sizeof *g);
    if (!g)
        return NULL;
    g->m = m;
    g->w = m->ga;
    g->nth = threads > 0 ? threads : pk_os_cores();
    g->fast = threads > 0 ? g->nth : pk_os_fast_cores();
    g->wide = g->nth;
    g->tune = (!threads && g->fast > 0 && g->fast < g->nth) ? GA_TUNE_AT : 0;
    g->pool = pk_pool_new(g->nth);
    g->tws = calloc((size_t)g->nth, sizeof *g->tws);
    if (!g->pool || !g->tws) {
        pk_gigaam_free(g);
        return NULL;
    }
    ga_fft320_init(&g->fft);

    uint32_t max_dim = m->d_model;
    for (uint32_t s = 0; s < g->w->n_stacks; s++)
        if (g->w->stacks[s].dim > max_dim)
            max_dim = g->w->stacks[s].dim;
    g->max_dim = max_dim;
    g->cmean = ga_alloc((size_t)max_dim * sizeof(float));
    if (g->w->n_langs > 0) {
        g->film_gb = calloc((size_t)m->n_layers * 2 * max_dim, sizeof(float));
        if (g->w->fusion_hidden > 0)
            g->fusion_b0 = ga_alloc((size_t)g->w->fusion_hidden * sizeof(float));
    }
    const uint32_t P = m->pred_hidden, J = m->joint_hidden;
    const uint32_t dmax = P > J ? P : J;
    g->dh = ga_alloc((size_t)P * sizeof(float));
    g->dc = ga_alloc((size_t)P * sizeof(float));
    g->gates = ga_alloc((size_t)4 * P * sizeof(float));
    g->gp = ga_alloc((size_t)J * sizeof(float));
    g->z = ga_alloc((size_t)J * sizeof(float));
    g->logit = ga_alloc((size_t)m->n_out_pad * sizeof(float));
    g->dact.q = ga_alloc((size_t)dmax);
    g->dact.d = ga_alloc((size_t)dmax * sizeof(float));
    if (!g->cmean || (g->w->n_langs && !g->film_gb)
        || (g->w->n_langs && g->w->fusion_hidden && !g->fusion_b0)
        || !g->dh || !g->dc || !g->gates || !g->gp || !g->z || !g->logit
        || !g->dact.q || !g->dact.d) {
        pk_gigaam_free(g);
        return NULL;
    }
    g->lang_slot = 0;
    update_lang_vectors(g);
    return g;
}

void pk_gigaam_free(pk_gigaam *g) {
    if (!g)
        return;
    pk_pool_free(g->pool);
    if (g->tws) {
        for (int i = 0; i < g->nth; i++) {
            ga_free(g->tws[i].sc);
            ga_free(g->tws[i].patch);
        }
        free(g->tws);
    }
    free(g->film_gb);
    ga_free(g->fusion_b0);
#ifdef GA_NPU
    free(g->cond);
    ga_free(g->ane_x);
#endif
    ga_free(g->feat);
    ga_free(g->f1);
    ga_free(g->f2);
    ga_free(g->f3);
    ga_free(g->f4);
    ga_free(g->x);
    ga_free(g->cmean);
    ga_free(g->aq);
    ga_free(g->ad);
    ga_free(g->packed.x);
    ga_free(g->packed.d);
    free((void *)g->packed.st);
    ga_free(g->fproj);
    ga_free(g->dh);
    ga_free(g->dc);
    ga_free(g->gates);
    ga_free(g->gp);
    ga_free(g->z);
    ga_free(g->logit);
    ga_free(g->dact.q);
    ga_free(g->dact.d);
    free(g->toks);
    free(g);
}

int pk_gigaam_threads(const pk_gigaam *g) { return g->wide; }
pk_pool *pk_gigaam_pool(const pk_gigaam *g) { return g->pool; }
void pk_gigaam_set_fast_mode(pk_gigaam *g, int on) { g->qb64 = on != 0; }
void pk_gigaam_set_wide(pk_gigaam *g, int wide) {
    g->wide = wide;
    pk_pool_set_active(g->pool, wide);
}
void pk_gigaam_set_tune(pk_gigaam *g, int tune) { g->tune = tune; }
int pk_gigaam_get_wide(const pk_gigaam *g) { return g->wide; }
int pk_gigaam_get_tune(const pk_gigaam *g) { return g->tune; }
uint32_t pk_gigaam_get_lang_slot(const pk_gigaam *g) { return g->lang_slot; }
void pk_gigaam_times_get(const pk_gigaam *g, pk_gigaam_times *out) { *out = g->times; }
size_t pk_gigaam_mel_frames(const pk_model *m, size_t n) {
    return n < m->win_length ? 0 : (n - m->win_length) / m->hop + 1;
}
uint32_t pk_gigaam_enc_frames(uint32_t T0) {
    const uint32_t t1 = (T0 + 1u) / 2u;
    return (t1 + 1u) / 2u;
}
const float *pk_gigaam_feat_ptr(const pk_gigaam *g) { return g->feat; }

/* ----------------------------------------------------- matrix helpers --- */

static uint32_t ga_qb(const pk_gigaam *g, uint32_t n) {
    return (g->qb64 && (n % 64u == 0)) ? 64u : 32u;
}

static int ga_ensure_act(pk_gigaam *g, uint32_t T, uint32_t n, uint32_t qb) {
    const size_t qbytes = (size_t)T * n;
    const size_t dbytes = (size_t)T * (n / qb) * sizeof(float);
    if (ga_grow((void **)&g->aq, &g->aq_cap, qbytes)
        || ga_grow((void **)&g->ad, &g->ad_cap, dbytes))
        return -1;
    if (pk_k_packs()) {
        const size_t need = PK_PACKED_CAP(T, n);
        if (need > g->packed.cap) {
            size_t cap = g->packed.cap ? g->packed.cap : 65536;
            while (cap < need)
                cap *= 2;
            int8_t *px = ga_alloc(cap);
            float *pd = ga_alloc((cap / 32) * sizeof(float));
            _Atomic unsigned char *ps = calloc(cap / 512 + 16, 1);
            if (!px || !pd || !ps) {
                ga_free(px);
                ga_free(pd);
                free((void *)ps);
                return -1;
            }
            ga_free(g->packed.x);
            ga_free(g->packed.d);
            free((void *)g->packed.st);
            g->packed.x = px;
            g->packed.d = pd;
            g->packed.st = ps;
            g->packed.cap = cap;
        }
    }
    return 0;
}

static int ga_quantize(pk_gigaam *g, pk_act *act, const float *x, size_t xs, uint32_t T, uint32_t n) {
    const uint32_t qb = ga_qb(g, n);
    if (ga_ensure_act(g, T, n, qb))
        return -1;
    act->q = g->aq;
    act->d = g->ad;
    pk_quantize_on(g->pool, act, x, xs, T, n, qb);
    return 0;
}

typedef struct {
    float *out;
    size_t os;
    const float *w, *bias, *x;
    size_t xs;
    uint32_t rows, n, T, step;
} f32_gemm_job;

static void f32_gemm_item(void *arg, int i, int th) {
    (void)th;
    const f32_gemm_job *j = arg;
    const uint32_t r0 = (uint32_t)i * j->step;
    const uint32_t nr = min32(j->step, j->rows - r0);
    pk_k_gemm_f32(j->out + r0, j->os, j->w + (size_t)(r0 / 16) * j->n * 16,
                  j->n, nr, j->n, j->x, j->xs, j->T,
                  j->bias ? j->bias + r0 : NULL, 0, 0);
}

static void ga_product(pk_gigaam *g, float *out, size_t os, const pk_mat *m, const float *bias,
                       const pk_act *act, const float *x, size_t xs, uint32_t T) {
    if (m->f) {
        const uint32_t step = 64;
        f32_gemm_job j = { out, os, m->f, bias, x, xs, m->rows, m->cols, T, step };
        pk_pool_run(g->pool, f32_gemm_item, &j, (int)((m->rows + step - 1) / step));
        return;
    }
    pk_gemm_on(g->pool, &g->packed, out, os, &m->q, bias, act, 0, NULL, NULL);
    if (m->lo.q)
        pk_gemm_on(g->pool, &g->packed, out, os, &m->lo, NULL, act, 1, NULL, NULL);
}

typedef struct { float *dst; const float *src; size_t n; } add_job;

static void add_item(void *arg, int i, int th) {
    (void)th;
    const add_job *j = arg;
    const size_t i0 = (size_t)i * 4096, i1 = i0 + 4096 < j->n ? i0 + 4096 : j->n;
    for (size_t k = i0; k < i1; k++)
        j->dst[k] += j->src[k];
}

static void ga_product_add(pk_gigaam *g, float *dst, float *tmp, size_t os, const pk_mat *m,
                           const float *bias, const pk_act *act, const float *x, size_t xs, uint32_t T) {
    if (!m->f && !m->lo.q) {
        pk_gemm_on(g->pool, &g->packed, dst, os, &m->q, bias, act, 1, NULL, NULL);
        return;
    }
    ga_product(g, tmp, os, m, bias, act, x, xs, T);
    add_job aj = { dst, tmp, (size_t)T * os };
    pk_pool_run(g->pool, add_item, &aj, (int)((aj.n + 4095) / 4096));
}

/* ------------------------------------------------------------- features --- */

typedef struct { pk_gigaam *g; const float *x; float *dst; uint32_t T0; } mel_job;

static void mel_item(void *arg, int i, int th) {
    (void)th;
    const mel_job *j = arg;
    const pk_model *m = j->g->m;
    const pk_gigaamw *w = j->g->w;
    const uint32_t t0 = (uint32_t)i * 16, t1 = min32(t0 + 16, j->T0);
    const uint32_t bins = m->n_fft / 2 + 1, M = m->n_mels;
    float pwr[161];
    for (uint32_t t = t0; t < t1; t++) {
        stft320_power(&j->g->fft, j->x + (size_t)t * m->hop, m->window, pwr);
        float *out = j->dst + (size_t)t * M;
        for (uint32_t b = 0; b < M; b++) {
            const uint32_t lo = m->mel_lo[b], n = m->mel_n[b];
            const float *fb = m->mel_fb + (size_t)b * bins + lo;
            float acc = 0.0f;
            for (uint32_t k = 0; k < n; k++)
                acc = pk_fmaf(fb[k], pwr[lo + k], acc);
            if (acc < w->log_guard)
                acc = w->log_guard;
            else if (acc > w->log_cap)
                acc = w->log_cap;
            out[b] = pk_logf(acc);
        }
    }
}

long pk_gigaam_mel(pk_gigaam *g, const float *x, size_t n, float *out) {
    const pk_model *m = g->m;
    const size_t T0s = pk_gigaam_mel_frames(m, n);
    if (T0s == 0)
        return 0;
    const uint32_t T0 = (uint32_t)T0s;
    if (!out) {
        if (ga_grow((void **)&g->feat, &g->feat_cap, (size_t)T0 * m->n_mels * sizeof(float)))
            return -1;
        out = g->feat;
    }
    const double t0 = pk_os_now();
    mel_job j = { g, x, out, T0 };
    pk_pool_run(g->pool, mel_item, &j, (int)((T0 + 15) / 16));
    g->times.mel += pk_os_now() - t0;
    return (long)T0;
}

/* ------------------------------------------------------------- frontend --- */

typedef struct {
    pk_gigaam *g;
    const float *in;
    float *out;
    uint32_t Ti, Fi, To, Fo, Cin, Cout;
    const float *w, *b;
    int stage; /* 1=conv1, 2=conv2/3, 3=dwconv */
} fe_job;

static void fe_conv1_item(void *arg, int i, int th) {
    (void)th;
    const fe_job *j = arg;
    const uint32_t t0 = (uint32_t)i * 8, t1 = min32(t0 + 8, j->To);
    const uint32_t F = j->Fi, C = j->Cout;
    for (uint32_t t = t0; t < t1; t++) {
        for (uint32_t f = 0; f < F; f++) {
            float *o = j->out + ((size_t)t * F + f) * C;
            for (uint32_t c = 0; c < C; c++) {
                const float *wc = j->w + (size_t)c * 9;
                float acc = 0.0f;
                for (int dt = 0; dt < 3; dt++) {
                    const int ti = (int)t + dt - 2; /* causal pad_t=(2, 0) */
                    if (ti < 0 || (uint32_t)ti >= j->Ti)
                        continue;
                    for (int df = 0; df < 3; df++) {
                        const int fi = (int)f + df - 1; /* pad_f=(1, 1) */
                        if (fi < 0 || (uint32_t)fi >= F)
                            continue;
                        acc = pk_fmaf(wc[dt * 3 + df], j->in[(size_t)ti * F + (uint32_t)fi], acc);
                    }
                }
                o[c] = acc + j->b[c];
            }
            pk_k_swish(o, C, GA_SWISH_R);
        }
    }
}

/* Strided 3x3 Conv2d with padding=(1, 0), stride=(2, 2), channel-last -> im2col + gemm_f32 + SwishR */
static void fe_conv23_item(void *arg, int i, int th) {
    const fe_job *j = arg;
    const uint32_t t0 = (uint32_t)i * 4, t1 = min32(t0 + 4, j->To);
    const uint32_t Cin = j->Cin, Cout = j->Cout, K = 9 * Cin;
    const uint32_t Fi = j->Fi, Fo = j->Fo;
    float *patch = j->g->tws[th].patch;
    for (uint32_t t = t0; t < t1; t++) {
        for (uint32_t f = 0; f < Fo; f++) {
            float *p = patch + (size_t)f * K;
            for (int dt = 0; dt < 3; dt++) {
                const int ti = (int)(2 * t) + dt - 1; /* pad_t=(1, 1) */
                if (ti < 0 || (uint32_t)ti >= j->Ti) {
                    memset(p + (size_t)dt * 3 * Cin, 0, (size_t)3 * Cin * sizeof(float));
                    continue;
                }
                const float *row = j->in + ((size_t)ti * Fi + 2 * f) * Cin;
                memcpy(p + (size_t)dt * 3 * Cin, row, (size_t)3 * Cin * sizeof(float));
            }
        }
        float *o = j->out + (size_t)t * Fo * Cout;
        pk_k_gemm_f32(o, Cout, j->w, K, Cout, K, patch, K, Fo, j->b, 0, 0);
        pk_k_swish(o, (size_t)Fo * Cout, GA_SWISH_R);
    }
}

static void fe_dw_item(void *arg, int i, int th) {
    (void)th;
    const fe_job *j = arg;
    const uint32_t t0 = (uint32_t)i * 4, t1 = min32(t0 + 4, j->To);
    const uint32_t F = j->Fi, C = j->Cin;
    for (uint32_t t = t0; t < t1; t++) {
        for (uint32_t f = 0; f < F; f++) {
            float *o = j->out + ((size_t)t * F + f) * C;
            for (uint32_t c = 0; c < C; c++) {
                const float *wc = j->w + (size_t)c * 9;
                float acc = 0.0f;
                for (int dt = 0; dt < 3; dt++) {
                    const int ti = (int)t + dt - 2; /* causal pad_t=(2, 0) */
                    if (ti < 0 || (uint32_t)ti >= j->Ti)
                        continue;
                    for (int df = 0; df < 3; df++) {
                        const int fi = (int)f + df - 1; /* pad_f=(1, 1) */
                        if (fi < 0 || (uint32_t)fi >= F)
                            continue;
                        acc = pk_fmaf(wc[dt * 3 + df], j->in[((size_t)ti * F + (uint32_t)fi) * C + c], acc);
                    }
                }
                o[c] = acc + j->b[c];
            }
        }
    }
}

typedef struct { float *x; size_t n; int left; } swish_job;

static void swish_item(void *arg, int i, int th) {
    (void)th;
    const swish_job *j = arg;
    const size_t i0 = (size_t)i * 4096, i1 = i0 + 4096 < j->n ? i0 + 4096 : j->n;
    pk_k_swish(j->x + i0, i1 - i0, j->left ? GA_SWISH_L : GA_SWISH_R);
}

static void ga_swish(pk_gigaam *g, float *x, size_t n, int left) {
    swish_job j = { x, n, left };
    pk_pool_run(g->pool, swish_item, &j, (int)((n + 4095) / 4096));
}

static long ga_frontend(pk_gigaam *g, const float *feat, uint32_t T0) {
    const pk_model *m = g->m;
    const pk_gigaamw *w = g->w;
    if (!T0)
        return 0;
    const uint32_t F0 = m->n_mels, F2 = (F0 - 3) / 2 + 1, F3 = (F2 - 3) / 2 + 1;
    const uint32_t T1 = (T0 + 1) / 2, T2 = (T1 + 1) / 2;
    const uint32_t C1 = w->fe_c1, C2 = w->fe_c2, C3 = w->fe_c3;
    /* a patch row is 3x3 of the convolution's input channels: conv2's
     * C1, conv3's C2, which bind_gigaam lets be either the larger */
    const size_t patch_floats = (size_t)F2 * 9 * C1 > (size_t)F3 * 9 * C2
                                    ? (size_t)F2 * 9 * C1
                                    : (size_t)F3 * 9 * C2;
    for (int i = 0; i < g->nth; i++)
        if (ga_grow((void **)&g->tws[i].patch, &g->tws[i].patch_cap, patch_floats * sizeof(float)))
            return -1;
    if (ga_grow((void **)&g->f1, &g->f1_cap, (size_t)T0 * F0 * C1 * sizeof(float))
        || ga_grow((void **)&g->f2, &g->f2_cap, (size_t)T1 * F2 * C2 * sizeof(float))
        || ga_grow((void **)&g->f3, &g->f3_cap, (size_t)T2 * F3 * C3 * sizeof(float))
        || ga_grow((void **)&g->f4, &g->f4_cap, (size_t)T2 * F3 * 3 * C3 * sizeof(float)))
        return -1;

    fe_job j1 = { g, feat, g->f1, T0, F0, T0, F0, 1, C1, w->fe_c1_w, w->fe_c1_b, 1 };
    pk_pool_run(g->pool, fe_conv1_item, &j1, (int)((T0 + 7) / 8));

    fe_job j2 = { g, g->f1, g->f2, T0, F0, T1, F2, C1, C2, w->fe_c2_w, w->fe_c2_b, 2 };
    pk_pool_run(g->pool, fe_conv23_item, &j2, (int)((T1 + 3) / 4));

    fe_job j3 = { g, g->f2, g->f3, T1, F2, T2, F3, C2, C3, w->fe_c3_w, w->fe_c3_b, 2 };
    pk_pool_run(g->pool, fe_conv23_item, &j3, (int)((T2 + 3) / 4));

    /* ConvNeXt: dw -> pw1 -> SwishL -> pw2 + residual */
    const uint32_t P2 = T2 * F3;
    fe_job jdw = { g, g->f3, g->f1, T2, F3, T2, F3, C3, C3, w->fe_dw_w, w->fe_dw_b, 3 };
    if (ga_grow((void **)&g->f1, &g->f1_cap, (size_t)P2 * C3 * sizeof(float)))
        return -1;
    jdw.out = g->f1;
    pk_pool_run(g->pool, fe_dw_item, &jdw, (int)((T2 + 3) / 4));

    pk_act act;
    if (!w->fe_pw1.f && ga_quantize(g, &act, g->f1, C3, P2, C3))
        return -1;
    ga_product(g, g->f4, 3 * C3, &w->fe_pw1, w->fe_pw1_b, &act, g->f1, C3, P2);
    ga_swish(g, g->f4, (size_t)P2 * 3 * C3, 1);

    if (!w->fe_pw2.f && ga_quantize(g, &act, g->f4, 3 * C3, P2, 3 * C3))
        return -1;
    ga_product_add(g, g->f3, g->f1, C3, &w->fe_pw2, w->fe_pw2_b, &act, g->f4, 3 * C3, P2);

    return (long)T2;
}

/* --------------------------------------------------------- encoder ops --- */

typedef struct {
    float *out;
    const float *x, *w;
    uint32_t T, D;
    float eps;
} rms_job;

static void rms_item(void *arg, int i, int th) {
    (void)th;
    const rms_job *j = arg;
    const uint32_t t0 = (uint32_t)i * 16, nt = min32(16, j->T - t0);
    pk_k_rmsnorm(j->out + (size_t)t0 * j->D, j->D, j->x + (size_t)t0 * j->D, j->D,
                 nt, j->D, j->w, j->eps);
}

static void ga_rmsnorm(pk_gigaam *g, float *out, const float *x, uint32_t T, uint32_t D, const float *w) {
    rms_job j = { out, x, w, T, D, g->w->rms_eps };
    pk_pool_run(g->pool, rms_item, &j, (int)((T + 15) / 16));
}

typedef struct {
    pk_gigaam *g;
    uint32_t T, T_valid, Tp, D, H, dk;
} att_job;

/* Interleaved-pair RoPE + K/V gating and panel packing */
static void qkv_item(void *arg, int it, int th) {
    (void)th;
    const att_job *j = arg;
    pk_gigaam *g = j->g;
    const uint32_t D = j->D, H = j->H, dk = j->dk, hd = dk / 2;
    const uint32_t t0 = (uint32_t)it * 16, t1 = min32(t0 + 16, j->T);
    for (uint32_t t = t0; t < t1; t++) {
        const float *rc = g->rc + (size_t)t * hd;
        const float *rs = g->rs + (size_t)t * hd;
        float *qt = g->qk + (size_t)t * 2 * D;
        float *kt = qt + D;
        float *vt = g->u + (size_t)t * 3 * D;
        /* the values gated in place, sigmoid(gi) * v: nothing reads the
         * ungated values after this */
        if (t < j->T_valid)
            pk_k_gate(vt, vt, vt + D, D);
        for (uint32_t h = 0; h < H; h++) {
            float *qh = qt + (size_t)h * dk;
            float *kh = kt + (size_t)h * dk;
            for (uint32_t d = 0; d < hd; d++) {
                const float c = rc[d], s = rs[d];
                const float q0 = qh[2 * d], q1 = qh[2 * d + 1];
                qh[2 * d] = q0 * c - q1 * s;
                qh[2 * d + 1] = q0 * s + q1 * c;
                const float k0 = kh[2 * d], k1 = kh[2 * d + 1];
                kh[2 * d] = k0 * c - k1 * s;
                kh[2 * d + 1] = k0 * s + k1 * c;
            }
            if (t < j->T_valid) {
                float *kp = g->kp + (size_t)h * j->Tp * dk;
                float *vp = g->vp + (size_t)h * j->T_valid * dk;
                const float *vh = vt + (size_t)h * dk;
                for (uint32_t d = 0; d < dk; d++) {
                    kp[((size_t)(t / 16) * dk + d) * 16 + t % 16] = kh[d];
                    vp[((size_t)(d / 16) * j->T_valid + t) * 16 + d % 16] = vh[d];
                }
            }
        }
    }
}

static void att_item(void *arg, int item, int th) {
    const att_job *j = arg;
    pk_gigaam *g = j->g;
    const uint32_t D = j->D, dk = j->dk, T = j->T, Tv = j->T_valid, Tp = j->Tp;
    const uint32_t nb = (T + GA_ATT_BLOCK - 1) / GA_ATT_BLOCK;
    const uint32_t h = (uint32_t)item / nb, i0 = ((uint32_t)item % nb) * GA_ATT_BLOCK;
    const uint32_t nq = min32(GA_ATT_BLOCK, T - i0);
    float *sc = g->tws[th].sc;
    pk_k_gemm_f32(sc, Tp, g->kp + (size_t)h * Tp * dk, dk, Tp, dk,
                  g->qk + (size_t)i0 * 2 * D + (size_t)h * dk, 2 * D, nq, NULL, 0, 0);
    const float scale = 1.0f / sqrtf((float)dk);
    for (uint32_t i = 0; i < nq; i++)
        pk_k_softmax(sc + (size_t)i * Tp, Tv, scale);
    pk_k_gemm_f32(g->ao + (size_t)i0 * D + (size_t)h * dk, D,
                  g->vp + (size_t)h * Tv * dk, Tv, dk, Tv, sc, Tp, nq, NULL, 0, 0);
    /* Multiply by sigmoid(gate_out) in place */
    for (uint32_t i = 0; i < nq; i++) {
        float *o = g->ao + (size_t)(i0 + i) * D + (size_t)h * dk;
        pk_k_gate(o, o, g->u + (size_t)(i0 + i) * 3 * D + 2 * D + (size_t)h * dk, dk);
    }
}

typedef struct {
    pk_gigaam *g;
    const pk_ga_layer *ly;
    uint32_t T, T_valid, D, K;
} conv_job;

/* 64 channels over all T frames: global mean over valid frames, linear dwconv,
 * + mean, * sigmoid(gate), SwishR. Per-channel sequential sum => thread-count exact.
 * Frame by frame, so that the gate and SwishR take the block's channels at
 * once in the kernels; each channel's sum and taps run in the same order. */
static void conv_item(void *arg, int i, int th) {
    (void)th;
    const conv_job *j = arg;
    pk_gigaam *g = j->g;
    const uint32_t D = j->D, T = j->T, Tv = j->T_valid, K = j->K, rad = K / 2;
    const uint32_t c0 = (uint32_t)i * 64, c1 = min32(c0 + 64, D), nc = c1 - c0;
    const float inv_tv = Tv ? 1.0f / (float)Tv : 0.0f;
    float wm[64], y[64];
    for (uint32_t c = c0; c < c1; c++) {
        float sum = 0.0f;
        for (uint32_t t = 0; t < Tv; t++)
            sum += g->u[(size_t)t * 2 * D + c];
        wm[c - c0] = (sum * inv_tv) * j->ly->conv_wm[c];
    }
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t c = c0; c < c1; c++) {
            const float *dw = j->ly->conv_dw + (size_t)c * K;
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; k++) {
                const int ti = (int)t + (int)k - (int)rad;
                if (ti >= 0 && (uint32_t)ti < Tv)
                    acc = pk_fmaf(dw[k], g->u[(size_t)ti * 2 * D + c], acc);
            }
            y[c - c0] = acc + j->ly->conv_dw_b[c] + wm[c - c0];
        }
        float *n = g->n + (size_t)t * D + c0;
        pk_k_gate(n, y, g->u + (size_t)t * 2 * D + D + c0, nc);
        pk_k_swish(n, nc, GA_SWISH_R);
    }
}

typedef struct {
    float *x, *bypass;
    const float *lres, *norm_w, *film_gb;
    uint32_t T, D;
    float eps, res_scale;
} post_job;

static void post_item(void *arg, int i, int th) {
    (void)th;
    const post_job *j = arg;
    const uint32_t D = j->D, t0 = (uint32_t)i * 16, nt = min32(16, j->T - t0);
    for (uint32_t t = t0; t < t0 + nt; t++) {
        float *xt = j->x + (size_t)t * D;
        const float *lt = j->lres + (size_t)t * D;
        for (uint32_t c = 0; c < D; c++)
            xt[c] = lt[c] + 0.25f * (xt[c] - lt[c]);
    }
    pk_k_rmsnorm(j->x + (size_t)t0 * D, D, j->x + (size_t)t0 * D, D, nt, D, j->norm_w, j->eps);
    const float rs = j->res_scale;
    for (uint32_t t = t0; t < t0 + nt; t++) {
        float *xt = j->x + (size_t)t * D;
        float *bt = j->bypass + (size_t)t * D;
        if (j->film_gb) {
            const float *gm = j->film_gb, *be = j->film_gb + D;
            for (uint32_t c = 0; c < D; c++)
                xt[c] = xt[c] * (1.0f + gm[c]) + be[c];
        }
        for (uint32_t c = 0; c < D; c++)
            bt[c] += rs * xt[c];
    }
}

typedef struct {
    float *x;
    uint32_t T, D;
    float scale, eps2;
} outnorm_job;

static void outnorm_item(void *arg, int i, int th) {
    (void)th;
    const outnorm_job *j = arg;
    const uint32_t D = j->D, t0 = (uint32_t)i * 16, t1 = min32(t0 + 16, j->T);
    for (uint32_t t = t0; t < t1; t++) {
        float *xt = j->x + (size_t)t * D;
        float acc[PK_LANES] = { 0 };
        for (uint32_t c = 0; c < D; c++)
            acc[c & (PK_LANES - 1)] += xt[c] * xt[c];
        for (int h = PK_LANES / 2; h > 0; h >>= 1)
            for (int k = 0; k < h; k++)
                acc[k] += acc[k + h];
        const float s = j->scale / sqrtf(acc[0] / (float)D + j->eps2);
        for (uint32_t c = 0; c < D; c++)
            xt[c] *= s;
    }
}

typedef struct { float *x; size_t n; } relu_job;

static void relu_item(void *arg, int i, int th) {
    (void)th;
    const relu_job *j = arg;
    const size_t i0 = (size_t)i * 4096, i1 = i0 + 4096 < j->n ? i0 + 4096 : j->n;
    for (size_t k = i0; k < i1; k++)
        if (j->x[k] < 0.0f)
            j->x[k] = 0.0f;
}

static int ensure_enc_bufs(pk_gigaam *g, uint32_t T_orig) {
    const pk_model *m = g->m;
    const pk_gigaamw *w = g->w;
    const uint32_t T_pad = (T_orig + w->max_ds - 1) / w->max_ds * w->max_ds;
    const uint32_t D = m->d_model;
    uint32_t max_Ds = D, max_Ts = T_pad, max_U = w->fusion_hidden;
    size_t max_kp = 0, max_vp = 0, max_Tp = 0;
    for (uint32_t s = 0; s < w->n_stacks; s++) {
        const pk_ga_stack *st = &w->stacks[s];
        const uint32_t Ts = T_pad / st->ds, Tp = up16(Ts), in_d = st->ds * D;
        if (st->dim > max_Ds) max_Ds = st->dim;
        if (Ts > max_Ts) max_Ts = Ts;
        if (st->ff_dim > max_U) max_U = st->ff_dim;
        if (3 * st->dim > max_U) max_U = 3 * st->dim;
        /* a float or two-part proj_t adds its product through u, Ts rows
         * of ds * D (ga_product_add) */
        if (in_d > max_U) max_U = in_d;
        const size_t ksz = (size_t)st->heads * Tp * w->q_dim;
        const size_t vsz = (size_t)st->heads * Ts * w->v_dim;
        if (ksz > max_kp) max_kp = ksz;
        if (vsz > max_vp) max_vp = vsz;
        if (Tp > max_Tp) max_Tp = Tp;
    }
    const size_t total = (size_t)T_pad * D                         /* x */
                         + (size_t)T_pad * D                       /* sres (max T_s*in_dim == T_pad*D) */
                         + 5 * (size_t)max_Ts * max_Ds             /* sx, bypass, lres, n, r */
                         + (size_t)max_Ts * max_U                  /* u */
                         + 2 * (size_t)max_Ts * max_Ds             /* qk */
                         + (size_t)max_Ts * max_Ds                 /* ao */
                         + max_kp + max_vp
                         + (size_t)max_Ts * w->q_dim;              /* rc + rs */
    if (ga_grow((void **)&g->x, &g->enc_cap, total * sizeof(float)))
        return -1;
    float *p = g->x;
    p += (size_t)T_pad * D;
    g->sres = p, p += (size_t)T_pad * D;
    g->sx = p, p += (size_t)max_Ts * max_Ds;
    g->bypass = p, p += (size_t)max_Ts * max_Ds;
    g->lres = p, p += (size_t)max_Ts * max_Ds;
    g->n = p, p += (size_t)max_Ts * max_Ds;
    g->r = p, p += (size_t)max_Ts * max_Ds;
    g->u = p, p += (size_t)max_Ts * max_U;
    g->qk = p, p += (size_t)max_Ts * 2 * max_Ds;
    g->ao = p, p += (size_t)max_Ts * max_Ds;
    g->kp = p, p += max_kp;
    g->vp = p, p += max_vp;
    g->rc = p, p += (size_t)max_Ts * (w->q_dim / 2);
    g->rs = p;
    for (int i = 0; i < g->nth; i++)
        if (ga_grow((void **)&g->tws[i].sc, &g->tws[i].sc_cap,
                    (size_t)GA_ATT_BLOCK * max_Tp * sizeof(float)))
            return -1;
    return 0;
}

static int run_layer(pk_gigaam *g, const pk_ga_stack *st, uint32_t l, uint32_t Ts, uint32_t Tv, uint32_t Tp) {
    const pk_gigaamw *w = g->w;
    const uint32_t gi = st->layer0 + l;
    const pk_ga_layer *ly = &w->layers[gi];
    const uint32_t D = st->dim, F = st->ff_dim, H = st->heads, dk = w->q_dim;
    pk_act act;

    /* Save layer input (used as residual and as qk input) */
    memcpy(g->lres, g->sx, (size_t)Ts * D * sizeof(float));

    /* 1. ff1: sx += ff1.dn(SwishR(ff1.up(sx))) */
    if (!ly->ff1_up.f && ga_quantize(g, &act, g->sx, D, Ts, D))
        return -1;
    ga_product(g, g->u, F, &ly->ff1_up, ly->ff1_up_b, &act, g->sx, D, Ts);
    ga_swish(g, g->u, (size_t)Ts * F, 0);
    if (!ly->ff1_dn.f && ga_quantize(g, &act, g->u, F, Ts, F))
        return -1;
    ga_product_add(g, g->sx, g->r, D, &ly->ff1_dn, ly->ff1_dn_b, &act, g->u, F, Ts);

    /* 2. self_attn: q,k from RMSNorm(lres), v,gi,go from sx */
    ga_rmsnorm(g, g->n, g->lres, Ts, D, ly->att_n);
    if (!ly->att_qk.f && ga_quantize(g, &act, g->n, D, Ts, D))
        return -1;
    ga_product(g, g->qk, 2 * D, &ly->att_qk, ly->att_qk_b, &act, g->n, D, Ts);

    if (!ly->att_vg.f && ga_quantize(g, &act, g->sx, D, Ts, D))
        return -1;
    ga_product(g, g->u, 3 * D, &ly->att_vg, ly->att_vg_b, &act, g->sx, D, Ts);

    memset(g->kp, 0, (size_t)H * Tp * dk * sizeof(float));
    att_job aj = { g, Ts, Tv, Tp, D, H, dk };
    pk_pool_run(g->pool, qkv_item, &aj, (int)((Ts + 15) / 16));
    pk_pool_run(g->pool, att_item, &aj, (int)(H * ((Ts + GA_ATT_BLOCK - 1) / GA_ATT_BLOCK)));

    if (!ly->att_o.f && ga_quantize(g, &act, g->ao, D, Ts, D))
        return -1;
    ga_product_add(g, g->sx, g->r, D, &ly->att_o, ly->att_o_b, &act, g->ao, D, Ts);

    /* 3. conv_module */
    if (!ly->conv_in.f && ga_quantize(g, &act, g->sx, D, Ts, D))
        return -1;
    ga_product(g, g->u, 2 * D, &ly->conv_in, ly->conv_in_b, &act, g->sx, D, Ts);
    conv_job cj = { g, ly, Ts, Tv, D, st->kernel };
    pk_pool_run(g->pool, conv_item, &cj, (int)((D + 63) / 64));
    if (!ly->conv_out.f && ga_quantize(g, &act, g->n, D, Ts, D))
        return -1;
    ga_product_add(g, g->sx, g->r, D, &ly->conv_out, ly->conv_out_b, &act, g->n, D, Ts);

    /* 4. ff2 */
    if (!ly->ff2_up.f && ga_quantize(g, &act, g->sx, D, Ts, D))
        return -1;
    ga_product(g, g->u, F, &ly->ff2_up, ly->ff2_up_b, &act, g->sx, D, Ts);
    ga_swish(g, g->u, (size_t)Ts * F, 0);
    if (!ly->ff2_dn.f && ga_quantize(g, &act, g->u, F, Ts, F))
        return -1;
    ga_product_add(g, g->sx, g->r, D, &ly->ff2_dn, ly->ff2_dn_b, &act, g->u, F, Ts);

    /* 5. post-norm + 0.25 residual + optional FiLM + bypass accumulation */
    const float *fgb = ly->film_w ? g->film_gb + (size_t)gi * 2 * g->max_dim : NULL;
    post_job pj = { g->sx, g->bypass, g->lres, ly->norm, fgb, Ts, D, w->rms_eps, st->res_scale[l + 1] };
    pk_pool_run(g->pool, post_item, &pj, (int)((Ts + 15) / 16));
    return 0;
}

static int ga_encode(pk_gigaam *g, uint32_t T_orig) {
    const pk_model *m = g->m;
    const pk_gigaamw *w = g->w;
    const uint32_t D = m->d_model;
    const uint32_t T_pad = (T_orig + w->max_ds - 1) / w->max_ds * w->max_ds;
    const uint32_t F3 = ((m->n_mels - 1) / 2 - 1) / 2;
    const uint32_t fe_in = F3 * w->fe_c3;
    if (ensure_enc_bufs(g, T_orig))
        return -1;

    /* Frontend final linear projection into g->x[0..T_orig) */
    pk_act act;
    if (!w->fe_out.f && ga_quantize(g, &act, g->f3, fe_in, T_orig, fe_in))
        return -1;
    ga_product(g, g->x, D, &w->fe_out, w->fe_out_b, &act, g->f3, fe_in, T_orig);
    if (T_pad > T_orig)
        memset(g->x + (size_t)T_orig * D, 0, (size_t)(T_pad - T_orig) * D * sizeof(float));

    for (uint32_t s = 0; s < w->n_stacks; s++) {
        const double ts0 = pk_os_now();
        const pk_ga_stack *st = &w->stacks[s];
        const uint32_t ds = st->ds, Ds = st->dim, Ts = T_pad / ds, in_d = ds * D;
        const uint32_t Tv = (T_orig + ds - 1) / ds;
        const uint32_t Tp = up16(Tv);
        if (ds > 1 && T_pad > T_orig)
            memset(g->x + (size_t)T_orig * D, 0, (size_t)(T_pad - T_orig) * D * sizeof(float));

        /* Compute RoPE cos/sin for positions 0..Ts-1 */
        const uint32_t hd = w->q_dim / 2;
        for (uint32_t t = 0; t < Ts; t++) {
            float *rc = g->rc + (size_t)t * hd, *rs = g->rs + (size_t)t * hd;
            for (uint32_t d = 0; d < hd; d++)
                pk_sincosf((float)t * w->rope[d], &rs[d], &rc[d]);
        }

        memcpy(g->sres, g->x, (size_t)Ts * in_d * sizeof(float));
        if (!st->proj.f && ga_quantize(g, &act, g->sres, in_d, Ts, in_d))
            return -1;
        ga_product(g, g->sx, Ds, &st->proj, NULL, &act, g->sres, in_d, Ts);

        const float r0 = st->res_scale[0], sc = st->in_scale[0];
        const size_t n_el = (size_t)Ts * Ds;
        for (size_t i = 0; i < n_el; i++) {
            const float v = g->sx[i];
            g->bypass[i] = r0 * v;
            g->sx[i] = sc * v;
        }

        for (uint32_t l = 0; l < st->layers; l++) {
            /* Hybrid core race on stack 0's middle layers during the second long clip */
            if (g->tune > 0 && s == 0 && l == 0 && T_orig >= GA_TUNE_MIN && --g->tune == 0
                && st->layers >= 4) {
                pk_pool_set_active(g->pool, g->nth);
                const double t_a0 = pk_os_now();
                if (run_layer(g, st, 0, Ts, Tv, Tp) || run_layer(g, st, 1, Ts, Tv, Tp))
                    return -1;
                const double dt_all = pk_os_now() - t_a0;
                pk_pool_set_active(g->pool, g->fast);
                const double t_f0 = pk_os_now();
                if (run_layer(g, st, 2, Ts, Tv, Tp) || run_layer(g, st, 3, Ts, Tv, Tp))
                    return -1;
                const double dt_fast = pk_os_now() - t_f0;
                g->wide = dt_fast < dt_all ? g->fast : g->nth;
                pk_pool_set_active(g->pool, g->wide);
                l = 3;
                continue;
            }
            if (run_layer(g, st, l, Ts, Tv, Tp))
                return -1;
        }

        if (!st->proj_t.f && ga_quantize(g, &act, g->bypass, Ds, Ts, Ds))
            return -1;
        memcpy(g->x, g->sres, (size_t)Ts * in_d * sizeof(float));
        ga_product_add(g, g->x, g->u, in_d, &st->proj_t, NULL, &act, g->bypass, Ds, Ts);
        g->times.stack[s] += pk_os_now() - ts0;
    }

    /* Output RmsNorm on frames [0..T_orig) */
    const double tf0 = pk_os_now();
    outnorm_job oj = { g->x, T_orig, D, w->out_norm[0], w->out_norm[1] * w->out_norm[1] };
    pk_pool_run(g->pool, outnorm_item, &oj, (int)((T_orig + 15) / 16));

    /* Language late fusion MLP */
    if (w->fusion_hidden > 0) {
        const uint32_t FH = w->fusion_hidden;
        const float *b0 = w->n_langs ? g->fusion_b0 : w->fusion_b0;
        if (!w->fusion_w0_x.f && ga_quantize(g, &act, g->x, D, T_orig, D))
            return -1;
        ga_product(g, g->u, FH, &w->fusion_w0_x, b0 ? b0 : w->fusion_b0, &act, g->x, D, T_orig);
        relu_job rj = { g->u, (size_t)T_orig * FH };
        pk_pool_run(g->pool, relu_item, &rj, (int)((rj.n + 4095) / 4096));
        if (!w->fusion_w1.f && ga_quantize(g, &act, g->u, FH, T_orig, FH))
            return -1;
        ga_product_add(g, g->x, g->r, D, &w->fusion_w1, w->fusion_b1, &act, g->u, FH, T_orig);
    }
    g->times.fusion += pk_os_now() - tf0;
    return 0;
}

/* -------------------------------------------------------- RNN-T decoder --- */

static void dec_gemv(pk_gigaam *g, float *out, const pk_mat *m, const float *bias,
                     const float *x, int add) {
    if (m->f) {
        if (!add) {
            pk_k_gemm_f32(out, m->rows, m->f, m->cols, m->rows, m->cols, x, m->cols, 1, bias, 0, 0);
        } else {
            pk_k_gemm_f32(out, m->rows, m->f, m->cols, m->rows, m->cols, x, m->cols, 1, out, m->rows, 0);
        }
        return;
    }
    pk_act *act = &g->dact;
    act->n = act->qb = m->cols;
    act->T = 1;
    pk_k_quantize(act, x, m->cols);
    pk_k_gemm_q8(out, 0, m->q.q, m->q.s, bias, m->rows, act, add);
    if (m->lo.q)
        pk_k_gemm_q8(out, 0, m->lo.q, m->lo.s, NULL, m->rows, act, 1);
}

static void dec_predict(pk_gigaam *g, uint32_t label) {
    const pk_model *m = g->m;
    const pk_gigaamw *w = g->w;
    const uint32_t P = m->pred_hidden;
    const float *emb = m->embed + (size_t)label * P;
    dec_gemv(g, g->gates, &w->dec_wx, w->dec_b, emb, 0);
    dec_gemv(g, g->gates, &w->dec_wh, NULL, g->dh, 1);
    pk_k_lstm(g->dh, g->dc, g->gates, P);
    dec_gemv(g, g->gp, &w->jpred, w->jpred_b, g->dh, 0);
}

static uint32_t dec_joint(pk_gigaam *g, const float *f) {
    const pk_model *m = g->m;
    const pk_gigaamw *w = g->w;
    const uint32_t J = m->joint_hidden, V = m->vocab;
    for (uint32_t j = 0; j < J; j++) {
        const float v = f[j] + g->gp[j];
        g->z[j] = v > 0.0f ? v : 0.0f;
    }
    dec_gemv(g, g->logit, &w->jout, w->jout_b, g->z, 0);
    uint32_t best = 0;
    for (uint32_t i = 1; i <= V; i++)
        if (g->logit[i] > g->logit[best])
            best = i;
    return best;
}

static int dec_emit(pk_gigaam *g, uint32_t k, uint32_t t) {
    if (g->ntoks == g->toks_cap) {
        const size_t cap = g->toks_cap ? 2 * g->toks_cap : 256;
        pk_ftok *p = realloc(g->toks, cap * sizeof *p);
        if (!p)
            return -1;
        g->toks = p;
        g->toks_cap = cap;
    }
    if (g->ntoks > 0 && g->toks[g->ntoks - 1].frame == (int32_t)t)
        g->toks[g->ntoks - 1].dur = 0;
    g->toks[g->ntoks++] = (pk_ftok){ (int32_t)k, (int32_t)t, 1 };
    return 0;
}

long pk_gigaam_encode_cpu(pk_gigaam *g, const float *feat, uint32_t T0, float *x_out) {
    if (!T0)
        return 0;
    /* a slim file's encoder is an NPU's alone (core/model.c, bind_slim):
     * with none given, or a chunk longer than it takes, nothing encodes */
    if (!pk_model_has_encoder(g->m))
        return -1;
    const double t1 = pk_os_now();
    const long T2 = ga_frontend(g, feat, T0);
    g->times.frontend += pk_os_now() - t1;
    if (T2 <= 0)
        return T2;
    if (ga_encode(g, (uint32_t)T2))
        return -1;
    if (x_out)
        memcpy(x_out, g->x, (size_t)T2 * g->m->d_model * sizeof(float));
    return T2;
}

static int ga_proj_enc(pk_gigaam *g, const float *enc, uint32_t T) {
    const pk_model *m = g->m;
    const pk_gigaamw *w = g->w;
    const double t2 = pk_os_now();
    const uint32_t J = m->joint_hidden, D = m->d_model;
    if (ga_grow((void **)&g->fproj, &g->fproj_cap, (size_t)T * J * sizeof(float)))
        return -1;
    pk_act act;
    if (!w->jenc.f && ga_quantize(g, &act, enc, D, T, D))
        return -1;
    ga_product(g, g->fproj, J, &w->jenc, w->jenc_b, &act, enc, D, T);
    g->times.decoder += pk_os_now() - t2;
    g->times.frames += (size_t)T;
    return 0;
}

/* feat's encoder frames in *enc: the Neural Engine's or the Hexagon NPU's
 * where it was given one that takes T0 frames, else, or where its call
 * fails, the CPU's, as core/encoder.c falls back for Parakeet */
static long ga_encode_feat(pk_gigaam *g, const float *feat, uint32_t T0, const float **enc) {
#ifdef PK_QNN
    if (g->qnn && T0 <= pk_qnn_frames(g->qnn)) {
        const uint32_t T2 = pk_gigaam_enc_frames(T0);
        if (ga_grow((void **)&g->ane_x, &g->ane_x_cap, (size_t)T2 * g->m->d_model * sizeof(float)))
            return -1;
        const double t0 = pk_os_now();
        const uint32_t Te = pk_qnn_encode_cond(g->qnn, feat, T0, g->cond, g->ane_x);
        g->times.npu += pk_os_now() - t0;
        if (Te) {
            *enc = g->ane_x;
            return (long)Te;
        }
    }
#endif
#ifdef PK_ANE
    if (g->ane && T0 <= pk_ane_frames(g->ane)) {
        const uint32_t T2 = pk_gigaam_enc_frames(T0);
        if (ga_grow((void **)&g->ane_x, &g->ane_x_cap, (size_t)T2 * g->m->d_model * sizeof(float)))
            return -1;
        const double t0 = pk_os_now();
        const uint32_t Te = pk_ane_encode_cond(g->ane, PK_ANE_SLOTS - 1, feat, T0, g->cond, g->ane_x);
        g->times.npu += pk_os_now() - t0;
        if (Te) {
            *enc = g->ane_x;
            return (long)Te;
        }
    }
#endif
    const long T2 = pk_gigaam_encode_cpu(g, feat, T0, NULL);
    *enc = g->x;                     /* where the encode left it: it grows g->x */
    return T2;
}

long pk_gigaam_encode(pk_gigaam *g, const float *feat, uint32_t T0, float *x_out) {
    const float *enc;
    const long T2 = ga_encode_feat(g, feat, T0, &enc);
    if (T2 > 0)
        memcpy(x_out, enc, (size_t)T2 * g->m->d_model * sizeof(float));
    return T2;
}

static int ga_encode_and_proj(pk_gigaam *g, const float *x, size_t n, uint32_t *out_T) {
    *out_T = 0;
    const long T0 = pk_gigaam_mel(g, x, n, NULL);
    if (T0 <= 0)
        return (int)T0;
    const float *enc;
    const long T2 = ga_encode_feat(g, g->feat, (uint32_t)T0, &enc);
    if (T2 <= 0)
        return (int)T2;
    if (ga_proj_enc(g, enc, (uint32_t)T2))
        return -1;
    *out_T = (uint32_t)T2;
    return 0;
}

static long ga_decode_fproj(pk_gigaam *g, uint32_t T, const pk_ftok **toks) {
    const pk_model *m = g->m;
    const double td0 = pk_os_now();
    const uint32_t P = m->pred_hidden, J = m->joint_hidden, blank = m->blank;
    memset(g->dh, 0, (size_t)P * sizeof(float));
    memset(g->dc, 0, (size_t)P * sizeof(float));
    dec_predict(g, blank);
    uint32_t t = 0, rep = 0;
    while (t < T) {
        const uint32_t k = dec_joint(g, g->fproj + (size_t)t * J);
        if (k == blank) {
            t++;
            rep = 0;
        } else {
            if (dec_emit(g, k, t))
                return -1;
            dec_predict(g, k);
            rep++;
            if (rep >= m->max_symbols) {
                t++;
                rep = 0;
            }
        }
    }
    g->times.decoder += pk_os_now() - td0;
    g->times.tokens += g->ntoks;
    *toks = g->toks;
    return (long)g->ntoks;
}

long pk_gigaam_decode_enc(pk_gigaam *g, const float *enc, uint32_t T, const pk_ftok **toks) {
    g->ntoks = 0;
    *toks = g->toks;
    if (!T)
        return 0;
    if (ga_proj_enc(g, enc, T))
        return -1;
    return ga_decode_fproj(g, T, toks);
}

long pk_gigaam_run(pk_gigaam *g, const float *x, size_t n, const pk_ftok **toks) {
    g->ntoks = 0;
    *toks = g->toks;
    if (!n)
        return 0;
    uint32_t T = 0;
    if (ga_encode_and_proj(g, x, n, &T) < 0)
        return -1;
    if (!T)
        return 0;
    return ga_decode_fproj(g, T, toks);
}

static double logp_of(const float *logits, uint32_t n, uint32_t target, uint32_t *argmax) {
    uint32_t best = 0;
    float mx = logits[0];
    for (uint32_t i = 1; i < n; i++)
        if (logits[i] > mx) {
            mx = logits[i];
            best = i;
        }
    double sum = 0.0;
    for (uint32_t i = 0; i < n; i++)
        sum += exp((double)logits[i] - (double)mx);
    *argmax = best;
    return (double)logits[target] - (double)mx - log(sum);
}

long pk_gigaam_score(pk_gigaam *g, const float *x, size_t n, const pk_ftok *ref, size_t nref,
                     double *sum, size_t *flips) {
    const pk_model *m = g->m;
    *sum = 0.0;
    *flips = 0;
    uint32_t T = 0;
    if (ga_encode_and_proj(g, x, n, &T) < 0)
        return -1;
    if (!T)
        return 0;
    const uint32_t P = m->pred_hidden, J = m->joint_hidden, blank = m->blank, C = m->vocab + 1;
    memset(g->dh, 0, (size_t)P * sizeof(float));
    memset(g->dc, 0, (size_t)P * sizeof(float));
    dec_predict(g, blank);
    size_t ri = 0, decs = 0;
    for (uint32_t t = 0; t < T; t++) {
        uint32_t rep = 0;
        while (ri < nref && (uint32_t)ref[ri].frame == t && rep < m->max_symbols) {
            const uint32_t target = (uint32_t)ref[ri].id;
            if (target >= m->vocab)
                return -1;
            dec_joint(g, g->fproj + (size_t)t * J);
            uint32_t best;
            *sum += logp_of(g->logit, C, target, &best);
            if (best != target)
                (*flips)++;
            decs++;
            dec_predict(g, target);
            ri++;
            rep++;
        }
        if (rep < m->max_symbols) {
            dec_joint(g, g->fproj + (size_t)t * J);
            uint32_t best;
            *sum += logp_of(g->logit, C, blank, &best);
            if (best != blank)
                (*flips)++;
            decs++;
        }
    }
    return (long)decs;
}
