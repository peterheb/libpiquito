/* Qwen3-ASR's decoder: a language model reading a prompt whose audio tokens
 * are the encoder's output, then writing the transcript.
 *
 * A layer (Qwen3ASRTextDecoderLayer, transformers' Qwen3):
 *
 *   x = rms_norm(h)
 *   q = q_norm(Q x) per head, k = k_norm(K x) per head, v = V x
 *   q, k rotated by their position (RoPE)
 *   h = h + O softmax(q k' / sqrt(head dim)) v         only keys at or before q
 *   x = rms_norm(h)
 *   h = h + Down (silu(Gate x) * Up x)
 *
 * and after the last, rms_norm(h) through the head. There are half as many key
 * heads as query heads: two neighbouring query heads read one. The checkpoint's
 * interleaved "MRoPE" is plain RoPE here, as all three of its position streams
 * are the same numbers.
 *
 * The keys and values of every token so far are kept, so a new token costs one
 * column through the weights and one query against all of them. They are kept
 * as pk_k_gemm_f32 wants its operands, so the two products of the attention
 * read them in place and a token is appended in place, for a key head h of
 * layer l:
 *
 *   key (token j, dim d)    kc + (l KH + h) up16(cap) HD + ((j / 16) HD + d) 16 + j % 16
 *   value (token j, dim d)  vc + (l KH + h) cap HD       + ((d / 16) cap + j) 16 + d % 16
 *
 * 8.2 KB a token a layer at 8 key heads of 128: 229 KB a token on 28 layers.
 * That memory is why a caller bounds the tokens (core/qwen.c).
 */
#include "qwen.h"
#include "kernels.h"
#include "os.h"
#include "vmath.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define QW_ATT_BLOCK 16

static uint32_t min32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static size_t up16z(size_t x) { return (x + 15) & ~(size_t)15; }

/* T5's LayerNorm: x * 1 / sqrt(mean(x^2) + eps) * w. The sum in the lanes of
 * backend/kernels.h. */
static void rms_norm(float *out, const float *x, uint32_t n, const float *w, float eps) {
    float acc[PK_LANES] = { 0 };
    for (uint32_t i = 0; i < n; i += PK_LANES)
        for (uint32_t l = 0; l < PK_LANES; l++)
            acc[l] = acc[l] + x[i + l] * x[i + l];
    for (int h = PK_LANES / 2; h >= 1; h /= 2)
        for (int l = 0; l < h; l++)
            acc[l] = acc[l] + acc[l + h];
    const float r = 1.0f / sqrtf(acc[0] / (float)n + eps);
    for (uint32_t i = 0; i < n; i++)
        out[i] = x[i] * r * w[i];
}

typedef struct { const float *x; float *out; uint32_t n; const float *w; float eps; } rms_job;

static void rms_item(void *arg, int i, int th) {
    (void)th;
    rms_job *j = arg;
    rms_norm(j->out + (size_t)i * j->n, j->x + (size_t)i * j->n, j->n, j->w, j->eps);
}

static void rms_rows(pk_qwen *q, float *out, const float *x, uint32_t T, uint32_t n, const float *w) {
    rms_job j = { x, out, n, w, q->w->rms_eps };
    if (T == 1)
        rms_norm(out, x, n, w, j.eps);
    else
        pk_pool_run(q->pool, rms_item, &j, (int)T);
}

/* A head of T tokens' keys and values: normed, rotated, kept. Each query head
 * too, in dq. Items are tokens. */
typedef struct { pk_qwen *q; const pk_qw_dec *L; uint32_t l, T; size_t pos; } kv_job;

static void rotate(float *x, const float *c, const float *s, uint32_t HD) {
    const uint32_t half = HD / 2;
    for (uint32_t i = 0; i < half; i++) {
        const float a = x[i], b = x[half + i];
        x[i] = a * c[i] - b * s[i];
        x[half + i] = b * c[i] + a * s[i];
    }
}

static void kv_item(void *arg, int it, int th) {
    (void)th;
    kv_job *j = arg;
    pk_qwen *q = j->q;
    const pk_qwenw *w = q->w;
    const uint32_t t = (uint32_t)it, HD = w->HD, QH = w->QH, KH = w->KH, half = HD / 2;
    const size_t cap = q->cache_cap, pos = j->pos + t;
    const float *c = q->rc + (size_t)t * half, *s = q->rs + (size_t)t * half;
    float *qt = q->dq + (size_t)t * QH * HD;
    for (uint32_t h = 0; h < QH; h++) {
        float *x = qt + h * HD;
        rms_norm(x, x, HD, j->L->qn, w->rms_eps);
        rotate(x, c, s, HD);
    }
    float *kt = q->dk + (size_t)t * KH * HD;
    const float *vt = q->dv + (size_t)t * KH * HD;
    for (uint32_t h = 0; h < KH; h++) {
        float *x = kt + h * HD;
        rms_norm(x, x, HD, j->L->kn, w->rms_eps);
        rotate(x, c, s, HD);
        float *kc = q->kc + ((size_t)j->l * KH + h) * up16z(cap) * HD;
        float *vc = q->vc + ((size_t)j->l * KH + h) * cap * HD;
        const float *v = vt + h * HD;
        for (uint32_t d = 0; d < HD; d++) {
            kc[((pos / 16) * HD + d) * 16 + pos % 16] = x[d];
            vc[((size_t)(d / 16) * cap + pos) * 16 + d % 16] = v[d];
        }
    }
}

/* One query head over a block of tokens, each seeing the keys up to itself. */
static void att_item(void *arg, int it, int th) {
    kv_job *j = arg;
    pk_qwen *q = j->q;
    const pk_qwenw *w = q->w;
    const uint32_t HD = w->HD, QH = w->QH, KH = w->KH, Q = QH * HD;
    const uint32_t nb = (j->T + QW_ATT_BLOCK - 1) / QW_ATT_BLOCK;
    const uint32_t h = (uint32_t)it / nb, b = (uint32_t)it % nb, i0 = b * QW_ATT_BLOCK;
    const uint32_t i1 = min32(i0 + QW_ATT_BLOCK, j->T), nq = i1 - i0;
    const uint32_t kh = h / (QH / KH);
    const size_t cap = q->cache_cap, n1 = j->pos + i1, rows = up16z(n1);
    const float *kc = q->kc + ((size_t)j->l * KH + kh) * up16z(cap) * HD;
    const float *vc = q->vc + ((size_t)j->l * KH + kh) * cap * HD;
    float *sc = q->tws[th].dsc;
    pk_k_gemm_f32(sc, rows, kc, HD, (uint32_t)rows, HD, q->dq + (size_t)i0 * Q + h * HD, Q, nq, NULL, 0, 0);
    const float scale = 1.0f / sqrtf((float)HD);
    for (uint32_t i = 0; i < nq; i++) {
        float *s = sc + (size_t)i * rows;
        const size_t n = j->pos + i0 + i + 1;
        pk_k_softmax(s, (uint32_t)n, scale);
        for (size_t k = n; k < n1; k++)
            s[k] = 0;
    }
    pk_k_gemm_f32(q->da + (size_t)i0 * Q + h * HD, Q, vc, (uint32_t)cap, HD, (uint32_t)n1, sc, rows, nq, NULL, 0, 0);
}

static int layer(pk_qwen *q, uint32_t l, uint32_t T, size_t pos) {
    const pk_qwenw *w = q->w;
    const pk_qw_dec *L = &w->dl[l];
    const uint32_t H = w->H, P = w->P, HD = w->HD, Q = w->QH * HD, K = w->KH * HD;
    pk_act a;
    rms_rows(q, q->dn, q->h, T, H, L->in);
    if ((!L->q.f || !L->k.f || !L->v.f) && qw_quantize(q, &a, q->dn, H, T, H))
        return -1;
    qw_product(q, q->dq, Q, &L->q, NULL, &a, q->dn, H, T);
    qw_product(q, q->dk, K, &L->k, NULL, &a, q->dn, H, T);
    qw_product(q, q->dv, K, &L->v, NULL, &a, q->dn, H, T);
    kv_job kj = { q, L, l, T, pos };
    if (T == 1)
        kv_item(&kj, 0, 0);
    else
        pk_pool_run(q->pool, kv_item, &kj, (int)T);
    pk_pool_run(q->pool, att_item, &kj, (int)(w->QH * ((T + QW_ATT_BLOCK - 1) / QW_ATT_BLOCK)));
    if (!L->o.f && qw_quantize(q, &a, q->da, Q, T, Q))
        return -1;
    qw_product(q, q->dn, H, &L->o, NULL, &a, q->da, Q, T);
    for (size_t i = 0; i < (size_t)T * H; i++)
        q->h[i] = q->h[i] + q->dn[i];

    rms_rows(q, q->dn, q->h, T, H, L->post);
    if ((!L->gate.f || !L->up.f) && qw_quantize(q, &a, q->dn, H, T, H))
        return -1;
    qw_product(q, q->dg, P, &L->gate, NULL, &a, q->dn, H, T);
    qw_product(q, q->du, P, &L->up, NULL, &a, q->dn, H, T);
    pk_k_silu(q->dg, (size_t)T * P);
    for (size_t i = 0; i < (size_t)T * P; i++)
        q->dg[i] = q->dg[i] * q->du[i];
    if (!L->down.f && qw_quantize(q, &a, q->dg, P, T, P))
        return -1;
    qw_product(q, q->dn, H, &L->down, NULL, &a, q->dg, P, T);
    for (size_t i = 0; i < (size_t)T * H; i++)
        q->h[i] = q->h[i] + q->dn[i];
    return 0;
}

/* ----------------------------------------------------------- generation --- */

int qw_room(pk_qwen *q, uint32_t T, size_t cap) {
    const pk_qwenw *w = q->w;
    const uint32_t H = w->H, P = w->P, HD = w->HD, Q = w->QH * HD, K = w->KH * HD;
    const size_t unit = (size_t)H * 2 + Q * 2 + K * 2 + P * 2 + HD;
    if (qw_grow((void **)&q->h, &q->h_cap, (size_t)T * unit * sizeof(float)))
        return -1;
    float *p = q->h;
    q->dn = p += (size_t)T * H;
    q->dq = p += (size_t)T * H;
    q->dk = p += (size_t)T * Q;
    q->dv = p += (size_t)T * K;
    q->da = p += (size_t)T * K;
    q->dg = p += (size_t)T * Q;
    q->du = p += (size_t)T * P;
    q->rc = p += (size_t)T * P;
    q->rs = p + (size_t)T * (HD / 2);
    if (cap > q->cache_cap || !q->kc) {
        const size_t per = (size_t)w->dec_layers * w->KH * HD;
        free(q->kc);
        free(q->vc);
        q->kc = aligned_alloc(64, ((per * up16z(cap) * sizeof(float)) + 63) & ~(size_t)63);
        q->vc = aligned_alloc(64, ((per * cap * sizeof(float)) + 63) & ~(size_t)63);
        if (!q->kc || !q->vc) {
            q->cache_cap = 0;
            return -1;
        }
        memset(q->kc, 0, per * up16z(cap) * sizeof(float));
        q->cache_cap = cap;
    }
    const size_t scb = (size_t)QW_ATT_BLOCK * up16z(q->cache_cap) * sizeof(float);
    for (int i = 0; i < q->nth; i++)
        if (qw_grow((void **)&q->tws[i].dsc, &q->tws[i].dsc_cap, scb))
            return -1;
    return 0;
}

static void embed_row(float *out, const pk_qwenw *w, uint32_t r) {
    const pk_q8 *e = &w->embed;
    if (w->embedf) {
        memcpy(out, w->embedf + (size_t)r * w->H, w->H * sizeof *out);
        return;
    }
    const uint32_t cols = e->cols;
    const int8_t *panel = e->q + (size_t)(r / 16) * cols * 16;
    const float s = e->s[r];
    for (uint32_t k = 0; k < cols; k++)
        out[k] = (float)panel[((size_t)(k / 4) * 64) + (r % 16) * 4 + k % 4] * s;
}

static void rotations(pk_qwen *q, uint32_t T, size_t pos) {
    const uint32_t half = q->w->HD / 2;
    for (uint32_t t = 0; t < T; t++) {
        const float at = (float)(pos + t);
        float *c = q->rc + (size_t)t * half, *s = q->rs + (size_t)t * half;
        for (uint32_t i = 0; i < half; i++)
            pk_sincosf(q->w->rope[i] * at, &s[i], &c[i]);
    }
}

static int pass(pk_qwen *q, uint32_t T, size_t pos) {
    rotations(q, T, pos);
    for (uint32_t l = 0; l < q->w->dec_layers; l++)
        if (layer(q, l, T, pos))
            return -1;
    return 0;
}

/* The prompt's embeddings: each token's row, or the next audio frame */
static void embed_prompt(pk_qwen *q, const uint32_t *prompt, size_t P) {
    const pk_qwenw *w = q->w;
    size_t next = 0;
    for (size_t i = 0; i < P; i++) {
        if (prompt[i] == w->audio_pad && next < q->A)
            memcpy(q->h + i * w->H, q->audio + next++ * w->enc_out, w->H * sizeof(float));
        else
            embed_row(q->h + i * w->H, w, prompt[i]);
    }
}

/* The head over T rows of h, each through the final norm, into q->logits */
static int head(pk_qwen *q, const float *rows, uint32_t T) {
    const pk_qwenw *w = q->w;
    pk_act a;
    if (qw_grow((void **)&q->logits, &q->logits_cap, (size_t)T * w->lm.rows * sizeof(float)))
        return -1;
    float *n = q->dn;
    for (uint32_t t = 0; t < T; t++)
        rms_norm(n + (size_t)t * w->H, rows + (size_t)t * w->H, w->H, w->norm, w->rms_eps);
    if (!w->lm.f && qw_quantize(q, &a, n, w->H, T, w->H))
        return -1;
    qw_product(q, q->logits, w->lm.rows, &w->lm, NULL, &a, n, w->H, T);
    return 0;
}

static uint32_t argmax(const float *x, uint32_t n) {
    uint32_t best = 0;
    for (uint32_t i = 1; i < n; i++)
        if (x[i] > x[best])
            best = i;
    return best;
}

long qw_generate(pk_qwen *q, const uint32_t *prompt, size_t P, size_t max_new) {
    const pk_qwenw *w = q->w;
    const size_t cap = P + max_new;
    if (qw_grow((void **)&q->ids, &q->ids_cap, max_new * sizeof *q->ids)
        || qw_room(q, (uint32_t)P, cap))
        return -1;
    double t0 = pk_os_now();
    embed_prompt(q, prompt, P);
    if (pass(q, (uint32_t)P, 0))
        return -1;
    if (head(q, q->h + (P - 1) * w->H, 1))
        return -1;
    q->times.prefill += pk_os_now() - t0;
    t0 = pk_os_now();
    size_t n = 0, pos = P;
    uint32_t id = argmax(q->logits, w->n_classes);
    while (n < max_new) {
        q->ids[n++] = id;
        if (id == w->eos0 || id == w->eos1 || n == max_new)
            break;
        embed_row(q->h, w, id);
        if (pass(q, 1, pos++) || head(q, q->h, 1))
            return -1;
        id = argmax(q->logits, w->n_classes);
    }
    q->times.generate += pk_os_now() - t0;
    q->times.tokens += n;
    return (long)n;
}

long qw_align_pass(pk_qwen *q, const uint32_t *prompt, size_t P, uint32_t **pred) {
    const pk_qwenw *w = q->w;
    if (qw_room(q, (uint32_t)P, P))
        return -1;
    double t0 = pk_os_now();
    embed_prompt(q, prompt, P);
    if (pass(q, (uint32_t)P, 0))
        return -1;
    /* the rows at the timestamp tokens: h is all of them in order, gather them */
    uint32_t n = 0;
    for (size_t i = 0; i < P; i++)
        if (prompt[i] == w->timestamp) {
            memmove(q->h + (size_t)n * w->H, q->h + i * w->H, w->H * sizeof(float));
            n++;
        }
    if (n && head(q, q->h, n))
        return -1;
    if (qw_grow((void **)&q->ids, &q->ids_cap, ((size_t)n + 1) * sizeof *q->ids))
        return -1;
    for (uint32_t t = 0; t < n; t++)
        q->ids[t] = argmax(q->logits + (size_t)t * w->lm.rows, w->n_classes);
    *pred = q->ids;
    q->times.prefill += pk_os_now() - t0;
    return (long)n;
}

long qw_score_pass(pk_qwen *q, const uint32_t *prompt, size_t P, const uint32_t *ids, size_t n,
                   double *sum, size_t *flips) {
    const pk_qwenw *w = q->w;
    const size_t T = P + n - 1;
    if (!n || qw_room(q, (uint32_t)T, T))
        return -1;
    embed_prompt(q, prompt, T);
    if (pass(q, (uint32_t)T, 0))
        return -1;
    memmove(q->h, q->h + (P - 1) * w->H, n * w->H * sizeof(float));
    if (head(q, q->h, (uint32_t)n))
        return -1;
    *sum = 0;
    *flips = 0;
    for (size_t t = 0; t < n; t++) {
        const float *l = q->logits + t * w->lm.rows;
        const uint32_t best = argmax(l, w->n_classes);
        double total = 0;
        for (uint32_t i = 0; i < w->n_classes; i++)
            total += exp((double)l[i] - (double)l[best]);
        *sum += (double)l[ids[t]] - (double)l[best] - log(total);
        *flips += best != ids[t];
    }
    return (long)n;
}
