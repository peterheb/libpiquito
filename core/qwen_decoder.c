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

/* T5's LayerNorm via SIMD pk_k_rmsnorm (exact PK_LANES tree). */
static void rms_norm(float *out, const float *x, uint32_t n, const float *w, float eps) {
    pk_k_rmsnorm(out, n, x, n, 1, n, w, eps);
}

typedef struct {
    const float *x;
    float *out;
    uint32_t T, n, step;
    const float *w;
    float eps;
    const pk_act *act;
} rmsq_job;

static void rmsq_item(void *arg, int i, int th) {
    (void)th;
    rmsq_job *j = arg;
    const uint32_t t0 = (uint32_t)i * j->step, nt = min32(j->step, j->T - t0);
    pk_k_rmsnorm(j->out + (size_t)t0 * j->n, j->n, j->x + (size_t)t0 * j->n, j->n,
                 nt, j->n, j->w, j->eps);
    if (j->act)
        qw_quantize_rows(j->act, j->out, j->n, t0, nt);
}

static int rms_quant(pk_qwen *q, pk_act *act, float *out, const float *x, uint32_t T, uint32_t n,
                     const float *w, int need_q) {
    if (need_q && qw_act(q, act, T, n))
        return -1;
    const uint32_t step = T > 16 ? 16 : (T >= 4 ? 1 : T);
    rmsq_job j = { x, out, T, n, step, w, q->w->rms_eps, need_q ? act : NULL };
    if (T < 4)
        rmsq_item(&j, 0, 0);
    else
        pk_pool_run(q->pool, rmsq_item, &j, (int)((T + step - 1) / step));
    return 0;
}

typedef struct { float *dg; const float *du; uint32_t T, P, step; const pk_act *act; } swiglu_job;

static void swiglu_item(void *arg, int i, int th) {
    (void)th;
    swiglu_job *j = arg;
    const uint32_t t0 = (uint32_t)i * j->step, nt = min32(j->step, j->T - t0);
    float *g = j->dg + (size_t)t0 * j->P;
    const float *u = j->du + (size_t)t0 * j->P;
    const size_t total = (size_t)nt * j->P;
    pk_k_silu(g, total);
    for (size_t k = 0; k < total; k++)
        g[k] = g[k] * u[k];
    if (j->act)
        qw_quantize_rows(j->act, j->dg, j->P, t0, nt);
}

static int swiglu_quant(pk_qwen *q, pk_act *act, uint32_t T, uint32_t P, int need_q) {
    if (need_q && qw_act(q, act, T, P))
        return -1;
    const uint32_t step = T > 16 ? 16 : 1;
    swiglu_job j = { q->dg, q->du, T, P, step, need_q ? act : NULL };
    if (T == 1)
        swiglu_item(&j, 0, 0);
    else
        pk_pool_run(q->pool, swiglu_item, &j, (int)((T + step - 1) / step));
    return 0;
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
        const size_t pbase = (pos / 16) * HD * 16, lane = pos % 16;
        for (uint32_t d = 0; d < HD; d++) {
            kc[pbase + (size_t)d * 16 + lane] = x[d];
            vc[((size_t)(d / 16) * cap + pos) * 16 + d % 16] = v[d];
        }
        /* Zero the trailing unused lanes of the last 16-token panel so
         * pk_k_gemm_f32 never reads uninitialized padding without zeroing the
         * entire KV cache up front. */
        if (t + 1 == j->T && (j->T > 1 || lane == 0) && lane < 15) {
            for (uint32_t d = 0; d < HD; d++)
                for (size_t z = lane + 1; z < 16; z++)
                    kc[pbase + (size_t)d * 16 + z] = 0.0f;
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

/* One KV head over a block of tokens, computing all G = QH / KH query heads
 * sharing it so K and V stay hot in cache (and at T == 1, reading K and V once
 * via nq = G). Bit-exact to per-query-head calls. */
static void att_gqa_item(void *arg, int it, int th) {
    kv_job *j = arg;
    pk_qwen *q = j->q;
    const pk_qwenw *w = q->w;
    const uint32_t HD = w->HD, QH = w->QH, KH = w->KH, G = QH / KH, Q = QH * HD;
    const uint32_t nb = (j->T + QW_ATT_BLOCK - 1) / QW_ATT_BLOCK;
    const uint32_t kh = (uint32_t)it / nb, b = (uint32_t)it % nb, i0 = b * QW_ATT_BLOCK;
    const uint32_t i1 = min32(i0 + QW_ATT_BLOCK, j->T), nq = i1 - i0;
    const size_t cap = q->cache_cap, n1 = j->pos + i1, rows = up16z(n1);
    const float *kc = q->kc + ((size_t)j->l * KH + kh) * up16z(cap) * HD;
    const float *vc = q->vc + ((size_t)j->l * KH + kh) * cap * HD;
    float *sc = q->tws[th].dsc;
    const float scale = 1.0f / sqrtf((float)HD);
    if (j->T == 1 && G <= QW_ATT_BLOCK) {
        const float *qh = q->dq + (size_t)(kh * G) * HD;
        float *out = q->da + (size_t)(kh * G) * HD;
        pk_k_gemm_f32(sc, rows, kc, HD, (uint32_t)rows, HD, qh, HD, G, NULL, 0, 0);
        for (uint32_t g = 0; g < G; g++)
            pk_k_softmax(sc + (size_t)g * rows, (uint32_t)n1, scale);
        pk_k_gemm_f32(out, HD, vc, (uint32_t)cap, HD, (uint32_t)n1, sc, rows, G, NULL, 0, 0);
        return;
    }
    for (uint32_t g = 0; g < G; g++) {
        const uint32_t h = kh * G + g;
        pk_k_gemm_f32(sc, rows, kc, HD, (uint32_t)rows, HD, q->dq + (size_t)i0 * Q + h * HD, Q, nq, NULL, 0, 0);
        for (uint32_t i = 0; i < nq; i++) {
            float *s = sc + (size_t)i * rows;
            const size_t n = j->pos + i0 + i + 1;
            pk_k_softmax(s, (uint32_t)n, scale);
            for (size_t k = n; k < n1; k++)
                s[k] = 0;
        }
        pk_k_gemm_f32(q->da + (size_t)i0 * Q + h * HD, Q, vc, (uint32_t)cap, HD, (uint32_t)n1, sc, rows, nq, NULL, 0, 0);
    }
}

static int layer(pk_qwen *q, uint32_t l, uint32_t T, size_t pos) {
    const pk_qwenw *w = q->w;
    const pk_qw_dec *L = &w->dl[l];
    const uint32_t H = w->H, P = w->P, HD = w->HD, Q = w->QH * HD, K = w->KH * HD;
    pk_act a;
    if (rms_quant(q, &a, q->dn, q->h, T, H, L->in, !L->q.f || !L->k.f || !L->v.f))
        return -1;
    if (!L->q.f && !L->q.lo.q && !L->k.f && !L->k.lo.q && !L->v.f && !L->v.lo.q) {
        pk_gemm_job j[3];
        const pk_part p[3] = {
            pk_gemm_part(&j[0], q->pool, &q->packed, q->dq, Q, &L->q.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[1], q->pool, &q->packed, q->dk, K, &L->k.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[2], q->pool, &q->packed, q->dv, K, &L->v.q, NULL, &a, 0, 0, 0, NULL, NULL),
        };
        pk_parts_on(q->pool, p, 3);
    } else {
        qw_product(q, q->dq, Q, &L->q, NULL, &a, q->dn, H, T);
        qw_product(q, q->dk, K, &L->k, NULL, &a, q->dn, H, T);
        qw_product(q, q->dv, K, &L->v, NULL, &a, q->dn, H, T);
    }
    kv_job kj = { q, L, l, T, pos };
    if (T == 1)
        kv_item(&kj, 0, 0);
    else
        pk_pool_run(q->pool, kv_item, &kj, (int)T);
    const uint32_t nb = (T + QW_ATT_BLOCK - 1) / QW_ATT_BLOCK;
    if (w->KH < w->QH && w->QH % w->KH == 0)
        pk_pool_run(q->pool, att_gqa_item, &kj, (int)(w->KH * nb));
    else
        pk_pool_run(q->pool, att_item, &kj, (int)(w->QH * nb));
    if (!L->o.f && qw_quantize(q, &a, q->da, Q, T, Q))
        return -1;
    qw_product_add(q, q->h, q->dn, H, &L->o, NULL, &a, q->da, Q, T);

    if (rms_quant(q, &a, q->dn, q->h, T, H, L->post, !L->gate.f || !L->up.f))
        return -1;
    if (!L->gate.f && !L->gate.lo.q && !L->up.f && !L->up.lo.q) {
        pk_gemm_job j[2];
        const pk_part p[2] = {
            pk_gemm_part(&j[0], q->pool, &q->packed, q->dg, P, &L->gate.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[1], q->pool, &q->packed, q->du, P, &L->up.q, NULL, &a, 0, 0, 0, NULL, NULL),
        };
        pk_parts_on(q->pool, p, 2);
    } else {
        qw_product(q, q->dg, P, &L->gate, NULL, &a, q->dn, H, T);
        qw_product(q, q->du, P, &L->up, NULL, &a, q->dn, H, T);
    }
    if (swiglu_quant(q, &a, T, P, !L->down.f))
        return -1;
    qw_product_add(q, q->h, q->dn, H, &L->down, NULL, &a, q->dg, P, T);
    return 0;
}

/* ----------------------------------------------------------- generation --- */

static int room_work(pk_qwen *q, uint32_t T, size_t max_sc) {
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
    const size_t g = w->QH / w->KH;
    const size_t block = g > QW_ATT_BLOCK ? g : QW_ATT_BLOCK;
    const size_t scb = block * up16z(max_sc) * sizeof(float);
    for (int i = 0; i < q->nth; i++)
        if (qw_grow((void **)&q->tws[i].dsc, &q->tws[i].dsc_cap, scb))
            return -1;
    return 0;
}

int qw_room(pk_qwen *q, uint32_t T, size_t cap) {
    const pk_qwenw *w = q->w;
    const size_t cap16 = up16z(cap ? cap : 1);
    if (cap16 > q->cache_cap || !q->kc) {
        const size_t per = (size_t)w->dec_layers * w->KH * w->HD;
        qw_free(q->kc);
        qw_free(q->vc);
        q->kc = qw_alloc(per * cap16 * sizeof(float));
        q->vc = qw_alloc(per * cap16 * sizeof(float));
        if (!q->kc || !q->vc) {
            qw_free(q->kc);
            qw_free(q->vc);
            q->kc = q->vc = NULL;
            q->cache_cap = 0;
            return -1;
        }
        q->cache_cap = cap16;
    }
    return room_work(q, T, q->cache_cap);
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
    if (rms_quant(q, &a, q->dn, rows, T, w->H, w->norm, !w->lm.f))
        return -1;
    qw_product(q, q->logits, w->lm.rows, &w->lm, NULL, &a, q->dn, w->H, T);
    return 0;
}

/* Exact first-maximum index (identical to scalar `x[i] > x[best]` for all
 * floats including NaNs and ties): each 64-element block checks for any value
 * strictly above bval in a branchless vectorizable scan, and only takes the
 * scalar scan on the ~ln(n/64) blocks that raise the maximum. */
static uint32_t argmax(const float *x, uint32_t n) {
    uint32_t best = 0;
    float bval = x[0];
    uint32_t i = 0;
    for (; i + 64 <= n; i += 64) {
        int hit = 0;
        for (uint32_t j = 0; j < 64; j++)
            hit |= (x[i + j] > bval);
        if (hit) {
            for (uint32_t j = 0; j < 64; j++)
                if (x[i + j] > bval) {
                    bval = x[i + j];
                    best = i + j;
                }
        }
    }
    for (; i < n; i++)
        if (x[i] > bval) {
            bval = x[i];
            best = i;
        }
    return best;
}

typedef struct {
    const float *x;
    uint32_t n, step;
    uint32_t idx[64];
    float val[64];
} argmax_par_job;

static void argmax_par_item(void *arg, int it, int th) {
    (void)th;
    argmax_par_job *j = arg;
    const uint32_t lo = (uint32_t)it * j->step;
    const uint32_t cnt = min32(j->step, j->n - lo);
    const uint32_t rel = argmax(j->x + lo, cnt);
    j->idx[it] = lo + rel;
    j->val[it] = j->x[lo + rel];
}

static uint32_t argmax_on(pk_qwen *q, const float *x, uint32_t n) {
    if (n < 32768 || pk_pool_active(q->pool) <= 1)
        return argmax(x, n);
    uint32_t nb = (uint32_t)pk_pool_active(q->pool) * 2;
    if (nb > 64)
        nb = 64;
    const uint32_t step = ((n + nb - 1) / nb + 63u) & ~63u;
    nb = (n + step - 1) / step;
    argmax_par_job j = { .x = x, .n = n, .step = step };
    pk_pool_run(q->pool, argmax_par_item, &j, (int)nb);
    uint32_t best = j.idx[0];
    float bval = j.val[0];
    for (uint32_t i = 1; i < nb; i++)
        if (j.val[i] > bval) {
            bval = j.val[i];
            best = j.idx[i];
        }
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
    uint32_t id = argmax_on(q, q->logits, w->n_classes);
    while (n < max_new) {
        q->ids[n++] = id;
        if (id == w->eos0 || id == w->eos1 || n == max_new)
            break;
        embed_row(q->h, w, id);
        if (pass(q, 1, pos++) || head(q, q->h, 1))
            return -1;
        id = argmax_on(q, q->logits, w->n_classes);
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

/* ----------------------------------------------------- batched decoding --- */

/* Initial KV-cache headroom beyond the prompt per slot. Typical 30 s chunks
 * generate 70-130 tokens; a slot that exceeds this grows cleanly in place. */
#define QW_SLOT_HEADROOM 192

void qw_slot_free(qw_slot *s) {
    if (!s)
        return;
    qw_free(s->fit);
    qw_free(s->kc);
    qw_free(s->vc);
    qw_free(s->ids);
    qw_free(s->text);
    qw_free(s->lang);
    qw_free(s->words);
    qw_free(s->mel);
    qw_free(s->audio);
    qw_free(s->prompt);
    qw_free(s->al_audio);
    memset(s, 0, sizeof *s);
}

static int qw_slot_grow_kv(const pk_qwen *q, qw_slot *s) {
    const pk_qwenw *w = q->w;
    const uint32_t HD = w->HD, KH = w->KH;
    const size_t heads = (size_t)w->dec_layers * KH;
    const size_t old_cap = s->cache_cap;
    size_t want = old_cap + 256;
    if (want > s->max_cap)
        want = s->max_cap;
    if (want <= s->pos)
        want = s->pos + 1;
    const size_t new_cap = up16z(want);
    const size_t per = heads * HD;
    float *nkc = qw_alloc(per * new_cap * sizeof(float));
    float *nvc = qw_alloc(per * new_cap * sizeof(float));
    if (!nkc || !nvc) {
        qw_free(nkc);
        qw_free(nvc);
        return -1;
    }
    const size_t kcopy = up16z(s->pos) * HD;
    const uint32_t dblocks = HD / 16;
    for (size_t i = 0; i < heads; i++) {
        memcpy(nkc + i * new_cap * HD, s->kc + i * old_cap * HD, kcopy * sizeof(float));
        const float *ov = s->vc + i * old_cap * HD;
        float *nv = nvc + i * new_cap * HD;
        for (uint32_t db = 0; db < dblocks; db++)
            memcpy(nv + (size_t)db * new_cap * 16, ov + (size_t)db * old_cap * 16,
                   s->pos * 16 * sizeof(float));
    }
    qw_free(s->kc);
    qw_free(s->vc);
    s->kc = nkc;
    s->vc = nvc;
    s->cache_cap = new_cap;
    return 0;
}

int qw_slot_prefill(pk_qwen *q, qw_slot *s, const uint32_t *prompt, size_t P, size_t max_new) {
    const pk_qwenw *w = q->w;
    if (!P)
        return -1;
    s->max_new = max_new;
    s->max_cap = P + max_new;
    const size_t head_cap = P + (max_new < QW_SLOT_HEADROOM ? max_new : QW_SLOT_HEADROOM);
    const size_t init_cap = up16z(head_cap ? head_cap : 1);
    if (init_cap > s->cache_cap || !s->kc) {
        const size_t per = (size_t)w->dec_layers * w->KH * w->HD;
        float *nkc = qw_alloc(per * init_cap * sizeof(float));
        float *nvc = qw_alloc(per * init_cap * sizeof(float));
        if (!nkc || !nvc) {
            qw_free(nkc);
            qw_free(nvc);
            return -1;
        }
        qw_free(s->kc);
        qw_free(s->vc);
        s->kc = nkc;
        s->vc = nvc;
        s->cache_cap = init_cap;
    }
    if (qw_grow((void **)&s->ids, &s->ids_cap, (max_new + 1) * sizeof *s->ids))
        return -1;
    /* Temporarily point q's single-chunk caches at s so pass() and head() run
     * unchanged on the P prompt tokens. */
    float *save_kc = q->kc, *save_vc = q->vc;
    const size_t save_cc = q->cache_cap;
    q->kc = s->kc;
    q->vc = s->vc;
    q->cache_cap = s->cache_cap;
    const double t0 = pk_os_now();
    int rc = room_work(q, (uint32_t)P, s->cache_cap);
    if (!rc) {
        embed_prompt(q, prompt, P);
        rc = pass(q, (uint32_t)P, 0) || head(q, q->h + (P - 1) * w->H, 1);
    }
    q->times.prefill += pk_os_now() - t0;
    q->kc = save_kc;
    q->vc = save_vc;
    q->cache_cap = save_cc;
    if (rc)
        return -1;
    s->next_tok = argmax_on(q, q->logits, w->n_classes);
    s->pos = P;
    s->n_ids = 0;
    s->active = max_new > 0;
    return 0;
}

typedef struct { pk_qwen *q; const pk_qw_dec *L; qw_slot **slots; uint32_t l, nb; } batch_att_job;

/* Fused Q/K norm + RoPE + KV cache append + grouped-query self-attention for
 * one (slot t, KV head kh): eliminates the pool barrier between KV update and
 * attention, keeps the new key/value hot in L1, and computes all G = QH / KH
 * query heads sharing one KV head in a single nq = G GEMM. Bit-exact to T=1. */
static void batch_kv_att_item(void *arg, int it, int th) {
    batch_att_job *j = arg;
    pk_qwen *q = j->q;
    const pk_qwenw *w = q->w;
    const uint32_t HD = w->HD, QH = w->QH, KH = w->KH, G = QH / KH, Q = QH * HD, K = KH * HD;
    const uint32_t half = HD / 2, t = (uint32_t)it / KH, kh = (uint32_t)it % KH;
    qw_slot *s = j->slots[t];
    const size_t cap = s->cache_cap, pos = s->pos, n1 = pos + 1, rows = up16z(n1);
    const float *c = q->rc + (size_t)t * half, *sn = q->rs + (size_t)t * half;
    float *qh = q->dq + (size_t)t * Q + (size_t)(kh * G) * HD;
    for (uint32_t g = 0; g < G; g++) {
        float *x = qh + (size_t)g * HD;
        rms_norm(x, x, HD, j->L->qn, w->rms_eps);
        rotate(x, c, sn, HD);
    }
    float *xk = q->dk + (size_t)t * K + (size_t)kh * HD;
    const float *v = q->dv + (size_t)t * K + (size_t)kh * HD;
    rms_norm(xk, xk, HD, j->L->kn, w->rms_eps);
    rotate(xk, c, sn, HD);
    float *kc = s->kc + ((size_t)j->l * KH + kh) * cap * HD;
    float *vc = s->vc + ((size_t)j->l * KH + kh) * cap * HD;
    const size_t pbase = (pos / 16) * HD * 16, lane = pos % 16;
    for (uint32_t d = 0; d < HD; d++) {
        kc[pbase + (size_t)d * 16 + lane] = xk[d];
        vc[((size_t)(d / 16) * cap + pos) * 16 + d % 16] = v[d];
    }
    if (lane == 0) {
        for (uint32_t d = 0; d < HD; d++)
            for (size_t z = 1; z < 16; z++)
                kc[pbase + (size_t)d * 16 + z] = 0.0f;
    }
    const float scale = 1.0f / sqrtf((float)HD);
    float *out = q->da + (size_t)t * Q + (size_t)(kh * G) * HD;
    float *sc = q->tws[th].dsc;
    pk_k_gemm_f32(sc, rows, kc, HD, (uint32_t)rows, HD, qh, HD, G, NULL, 0, 0);
    for (uint32_t g = 0; g < G; g++)
        pk_k_softmax(sc + (size_t)g * rows, (uint32_t)n1, scale);
    pk_k_gemm_f32(out, HD, vc, (uint32_t)cap, HD, (uint32_t)n1, sc, rows, G, NULL, 0, 0);
}

static int layer_batch(pk_qwen *q, uint32_t l, qw_slot **slots, uint32_t T) {
    const pk_qwenw *w = q->w;
    const pk_qw_dec *L = &w->dl[l];
    const uint32_t H = w->H, P = w->P, HD = w->HD, Q = w->QH * HD, K = w->KH * HD;
    pk_act a;
    if (rms_quant(q, &a, q->dn, q->h, T, H, L->in, !L->q.f || !L->k.f || !L->v.f))
        return -1;
    if (!L->q.f && !L->q.lo.q && !L->k.f && !L->k.lo.q && !L->v.f && !L->v.lo.q) {
        pk_gemm_job j[3];
        const pk_part p[3] = {
            pk_gemm_part(&j[0], q->pool, &q->packed, q->dq, Q, &L->q.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[1], q->pool, &q->packed, q->dk, K, &L->k.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[2], q->pool, &q->packed, q->dv, K, &L->v.q, NULL, &a, 0, 0, 0, NULL, NULL),
        };
        pk_parts_on(q->pool, p, 3);
    } else {
        qw_product(q, q->dq, Q, &L->q, NULL, &a, q->dn, H, T);
        qw_product(q, q->dk, K, &L->k, NULL, &a, q->dn, H, T);
        qw_product(q, q->dv, K, &L->v, NULL, &a, q->dn, H, T);
    }
    batch_att_job aj = { q, L, slots, l, T };
    pk_pool_run(q->pool, batch_kv_att_item, &aj, (int)(T * w->KH));
    if (!L->o.f && qw_quantize(q, &a, q->da, Q, T, Q))
        return -1;
    qw_product_add(q, q->h, q->dn, H, &L->o, NULL, &a, q->da, Q, T);

    if (rms_quant(q, &a, q->dn, q->h, T, H, L->post, !L->gate.f || !L->up.f))
        return -1;
    if (!L->gate.f && !L->gate.lo.q && !L->up.f && !L->up.lo.q) {
        pk_gemm_job j[2];
        const pk_part p[2] = {
            pk_gemm_part(&j[0], q->pool, &q->packed, q->dg, P, &L->gate.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[1], q->pool, &q->packed, q->du, P, &L->up.q, NULL, &a, 0, 0, 0, NULL, NULL),
        };
        pk_parts_on(q->pool, p, 2);
    } else {
        qw_product(q, q->dg, P, &L->gate, NULL, &a, q->dn, H, T);
        qw_product(q, q->du, P, &L->up, NULL, &a, q->dn, H, T);
    }
    if (swiglu_quant(q, &a, T, P, !L->down.f))
        return -1;
    qw_product_add(q, q->h, q->dn, H, &L->down, NULL, &a, q->dg, P, T);
    return 0;
}

typedef struct { qw_slot **slots; const float *logits; size_t lstride; uint32_t n_classes; } batch_argmax_job;

static void batch_argmax_item(void *arg, int it, int th) {
    (void)th;
    batch_argmax_job *j = arg;
    qw_slot *s = j->slots[it];
    s->pos++;
    s->next_tok = argmax(j->logits + (size_t)it * j->lstride, j->n_classes);
}

int qw_slots_step(pk_qwen *q, qw_slot **slots, uint32_t nb) {
    const pk_qwenw *w = q->w;
    qw_slot *active[QW_BATCH_MAX];
    uint32_t nrun = 0;
    size_t max_sc = 16, emitted = 0;
    for (uint32_t i = 0; i < nb; i++) {
        qw_slot *s = slots[i];
        if (!s->active)
            continue;
        const uint32_t id = s->next_tok;
        s->ids[s->n_ids++] = id;
        emitted++;
        if (id == w->eos0 || id == w->eos1 || s->n_ids == s->max_new) {
            s->active = 0;
            continue;
        }
        if (s->pos >= s->cache_cap && qw_slot_grow_kv(q, s))
            return -1;
        active[nrun++] = s;
        if (s->pos + 1 > max_sc)
            max_sc = s->pos + 1;
    }
    q->times.tokens += emitted;
    if (!nrun)
        return 0;
    if (room_work(q, nrun, max_sc))
        return -1;
    const double t0 = pk_os_now();
    const uint32_t half = w->HD / 2;
    for (uint32_t t = 0; t < nrun; t++) {
        const qw_slot *s = active[t];
        embed_row(q->h + (size_t)t * w->H, w, s->ids[s->n_ids - 1]);
        const float at = (float)s->pos;
        float *c = q->rc + (size_t)t * half, *sn = q->rs + (size_t)t * half;
        for (uint32_t i = 0; i < half; i++)
            pk_sincosf(w->rope[i] * at, &sn[i], &c[i]);
    }
    int rc = 0;
    for (uint32_t l = 0; l < w->dec_layers && !rc; l++)
        rc = layer_batch(q, l, active, nrun);
    if (!rc)
        rc = head(q, q->h, nrun);
    if (!rc) {
        if (nrun == 1) {
            active[0]->pos++;
            active[0]->next_tok = argmax_on(q, q->logits, w->n_classes);
        } else {
            batch_argmax_job amj = { active, q->logits, w->lm.rows, w->n_classes };
            pk_pool_run(q->pool, batch_argmax_item, &amj, (int)nrun);
        }
    }
    if (rc)
        return -1;
    q->times.generate += pk_os_now() - t0;
    return 0;
}
