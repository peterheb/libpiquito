/* Cohere Transcribe 2's decoder: a small Transformer that writes the
 * transcript a token at a time, reading the encoder's frames at each.
 *
 * transformers' CohereAsrV2Decoder. A layer:
 *
 *   x = rms(h)                                          self-attention
 *   q = norm(Q x) a head, k = norm(K x) a head, v = V x
 *   q, k rotated by their token's position (RoPE)
 *   h = h + O softmax(q k' / sqrt(HD)) v                keys at or before q
 *
 *   x = rms(h)                                          cross-attention
 *   q = norm(Q x) a head; k = norm(K e) a head, v = V e over the encoder's
 *   frames e, at the decoder's width (the bridge); no rotation
 *   h = h + O softmax(q k' / sqrt(HD)) v                every frame
 *
 *   x = rms(h)                                          feed-forward
 *   h = h + Down (silu(Gate x) * Up x)
 *
 * and after the last, rms(h) through the head, which is the embedding's own
 * matrix. Self-attention has half as many key heads as query heads: two
 * neighbouring query heads read one (grouped-query attention).
 *
 * Two caches make a token cost one column through the weights. The
 * cross-attention's keys and values depend on the audio alone, so they are
 * computed once a chunk, every layer's (co_cross). The self-attention's of
 * every token so far are kept and a new token's appended. The
 * self-attention's lie as pk_k_gemm_f32 wants its operands, so the
 * attention's two products read them in place, for a head h of layer l (KH
 * key heads, n tokens of room, n16 that rounded up to 16):
 *
 *   key (j, dim d)     (l heads + h) n16 HD + ((j / 16) HD + d) 16 + j % 16
 *   value (j, dim d)   (l heads + h) n HD   + ((d / 16) n + j) 16 + d % 16
 *
 * The cross-attention's are int8, a scale for each frame and head: the
 * keys as pk_k_gemm_q8's panels, the values a frame a row (cross_item,
 * cross_pv_q8). Against float32 there, 16 of 499 transcripts change where
 * 14 did, each by punctuation or a capital, and WER not at all
 * (docs/COHERE.md, "The quantization"). A head wider than 256 or not a
 * multiple of 32 keeps them float32, laid out as the self-attention's
 * (QH heads, n frames).
 *
 * At nano's 4 layers, 4 key heads of 128 and 512 tokens that is 8.4 MB of
 * self-attention, and at 35 s (438 frames, room for 448) 3.8 MB of cross,
 * where float32's was 14.7: the decoder's memory is bounded by the file's
 * max_tokens and the chunk's length, where a transducer's is a state of
 * fixed size.
 */
#include "cohere.h"
#include "kernels.h"
#include "os.h"
#include "pkf.h"
#include "vmath.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

static uint32_t min32(uint32_t a, uint32_t b) { return a < b ? a : b; }
static size_t up16z(size_t x) { return (x + 15) & ~(size_t)15; }

/* A head's keys and values, n of them from the rows at k and v (a row
 * stride apart, the head's HD at each), into panels that hold cap */
static void to_panels(float *kp, float *vp, size_t cap, const float *k, const float *v, size_t stride,
                      size_t first, size_t n, uint32_t HD) {
    for (size_t i = 0; i < n; i++) {
        const size_t j = first + i;
        const float *kr = k + i * stride, *vr = v + i * stride;
        for (uint32_t d = 0; d < HD; d++) {
            kp[((j / 16) * HD + d) * 16 + j % 16] = kr[d];
            vp[((size_t)(d / 16) * cap + j) * 16 + d % 16] = vr[d];
        }
    }
}

/* ------------------------------------------------------ cross-attention --- */

#define CO_CROSS_Q8_MAX_HD 256u
#define CO_CROSS_PV_THRESH 1e-5f

void co_cross_kv_free(co_cross_kv *kv) {
    if (!kv)
        return;
    co_free(kv->ck), co_free(kv->cv);
    co_free(kv->ck_q), co_free(kv->cv_q);
    co_free(kv->ck_s), co_free(kv->cv_s);
    memset(kv, 0, sizeof *kv);
}

typedef struct { pk_cohere *c; const pk_co_att *L; co_cross_kv *kv; uint32_t l, A; int direct_v, use_q8; } cross_job;

/* 16 frames per item (one key panel's column group) so threads never write the
 * same 64-byte cache line in ck, zeroing any padding lanes in the last panel
 * instead of zeroing the entire cross-key buffer up front.
 * When use_q8 is set (HD % 32 == 0 && HD <= 256), quantize normed K into PK_Q8
 * panels [rows/16][HD/4][16][4] + per-frame scales and V into row-major int8
 * [cap][HD] + per-frame scales via pk_k_quantize (3.88x smaller memory & DRAM
 * traffic, bit-exact across all backends). */
static void cross_item(void *arg, int it, int th) {
    (void)th;
    cross_job *j = arg;
    pk_cohere *c = j->c;
    const pk_coherew *w = c->w;
    const uint32_t HD = w->HD, QH = w->QH, Q = QH * HD;
    const size_t t0 = (size_t)it * 16, t1 = t0 + 16 < j->A ? t0 + 16 : j->A, cap = j->kv->cap;
    const size_t nt = t1 - t0, pad = 16 - nt;
    if (j->use_q8) {
        const size_t ng = HD / PK_QG, pstride = ng * (PK_QR * PK_QG);
        int8_t ktmp[16 * CO_CROSS_Q8_MAX_HD];
        for (uint32_t h = 0; h < QH; h++) {
            const size_t hidx = (size_t)j->l * QH + h;
            int8_t *kp = j->kv->ck_q + hidx * cap * HD + (size_t)it * pstride;
            float *ks = j->kv->ck_s + hidx * cap + t0;
            int8_t *vp = j->kv->cv_q + hidx * cap * HD + t0 * HD;
            float *vs = j->kv->cv_s + hidx * cap + t0;
            for (size_t t = t0; t < t1; t++) {
                float *k = c->xk + t * Q + h * HD;
                co_rms(k, k, HD, j->L->kn, w->dec_rms_eps);
            }
            pk_act ka = { ktmp, ks, HD, HD, (uint32_t)nt };
            pk_k_quantize(&ka, c->xk + t0 * Q + h * HD, Q);
            for (size_t lane = 0; lane < nt; lane++) {
                const int8_t *kr = ktmp + lane * HD;
                for (size_t g = 0; g < ng; g++)
                    memcpy(kp + g * (PK_QR * PK_QG) + lane * PK_QG, kr + g * PK_QG, PK_QG);
            }
            if (pad) {
                for (size_t lane = nt; lane < 16; lane++) {
                    ks[lane] = 0.0f;
                    for (size_t g = 0; g < ng; g++)
                        memset(kp + g * (PK_QR * PK_QG) + lane * PK_QG, 0, PK_QG);
                }
            }
            pk_act va = { vp, vs, HD, HD, (uint32_t)nt };
            pk_k_quantize(&va, c->xv + t0 * Q + h * HD, Q);
        }
        return;
    }
    const size_t cap16 = up16z(cap), pbase = (size_t)it * HD * 16;
    for (uint32_t h = 0; h < QH; h++) {
        float *kp = j->kv->ck + ((size_t)j->l * QH + h) * cap16 * HD + pbase;
        float *vp = j->direct_v ? NULL : j->kv->cv + ((size_t)j->l * QH + h) * cap * HD;
        for (size_t t = t0; t < t1; t++) {
            float *k = c->xk + t * Q + h * HD;
            co_rms(k, k, HD, j->L->kn, w->dec_rms_eps);
            const size_t lane = t - t0;
            if (j->direct_v) {
                for (uint32_t d = 0; d < HD; d++)
                    kp[(size_t)d * 16 + lane] = k[d];
            } else {
                const float *v = c->xv + t * Q + h * HD;
                for (uint32_t d = 0; d < HD; d++) {
                    kp[(size_t)d * 16 + lane] = k[d];
                    vp[((size_t)(d / 16) * cap + t) * 16 + d % 16] = v[d];
                }
            }
        }
        if (pad) {
            for (uint32_t d = 0; d < HD; d++)
                for (size_t lane = 16 - pad; lane < 16; lane++)
                    kp[(size_t)d * 16 + lane] = 0.0f;
        }
    }
}

static void cross_pv_q8(float *out, const int8_t *vq, const float *vs, const float *sc, uint32_t A, uint32_t HD) {
    memset(out, 0, (size_t)HD * sizeof(float));
    for (uint32_t k = 0; k < A; k++) {
        const float p = sc[k];
        if (p < CO_CROSS_PV_THRESH)
            continue;
        const float wt = p * vs[k];
        const int8_t *vk = vq + (size_t)k * HD;
        for (uint32_t d = 0; d < HD; d++)
            out[d] = out[d] + wt * (float)vk[d];
    }
}

static int co_cross_into(pk_cohere *c, co_cross_kv *kv, const float *x, uint32_t A) {
    const pk_coherew *w = c->w;
    const uint32_t H = w->H, HD = w->HD, QH = w->QH, Q = QH * HD, D = c->m->d_model;
    const size_t per_heads = (size_t)w->dec_layers * QH;
    const size_t per = per_heads * HD;
    const size_t cap = up16z(A);
    const int use_q8 = (HD > 0 && HD % CO_QB == 0 && HD <= CO_CROSS_Q8_MAX_HD);
    pk_act a;
    if (A > kv->cap || (use_q8 ? !kv->ck_q : !kv->ck)) {
        co_cross_kv_free(kv);
        if (use_q8) {
            kv->ck_q = co_alloc(per * cap);
            kv->cv_q = co_alloc(per * cap);
            kv->ck_s = co_alloc(per_heads * cap * sizeof(float));
            kv->cv_s = co_alloc(per_heads * cap * sizeof(float));
            kv->cap = kv->ck_q && kv->cv_q && kv->ck_s && kv->cv_s ? cap : 0;
        } else {
            kv->ck = co_alloc(per * cap * sizeof(float));
            kv->cv = co_alloc(per * cap * sizeof(float));
            kv->cap = kv->ck && kv->cv ? cap : 0;
        }
        if (!kv->cap) {
            co_cross_kv_free(kv);
            return -1;
        }
    }
    if (cap > c->xb_cap || !c->xb) {
        co_free(c->xb);
        c->xb = co_alloc(cap * ((size_t)H + 2 * Q) * sizeof(float));
        c->xb_cap = c->xb ? cap : 0;
        if (!c->xb_cap)
            return -1;
        c->xk = c->xb + cap * H;
        c->xv = c->xk + cap * Q;
    }
    if (co_quantize(c, &a, x, D, A, D))
        return -1;
    co_product(c, c->xb, H, &w->bridge, NULL, &a, x, D, A);
    if (co_quantize(c, &a, c->xb, H, A, H))
        return -1;
    /* When the encoder runs off-CPU (ANE/QNN/GPU), co_encode never runs its
     * hybrid race for c->wide. Race fast_nth vs nth in BAAB order across the
     * first 4 identical cross-projection layers so large-T work-stealing passes
     * (cross keys, boundary_head, mel) pick the faster core set independently
     * of small-B decoder steps (e.g. 6 of 6 on A18 2P+4E, 6 of 8 on S24). */
    const int race_wide = c->tune_hybrid && c->fast_nth < c->nth && w->dec_layers >= 4 && A >= 64;
    double rw_fast = 0.0, rw_all = 0.0;
    for (uint32_t l = 0; l < w->dec_layers; l++) {
        int rw_side = -1;
        if (race_wide && l < 4) {
            rw_side = (l == 1 || l == 2) ? 1 : 0; /* BAAB: all takes cold l=0 */
            pk_pool_set_active(c->pool, rw_side ? c->fast_nth : c->nth);
        }
        const double lt0 = rw_side >= 0 ? pk_os_now() : 0.0;
        const pk_co_att *L = &w->dl[l].cross;
        const int both_q8 = !L->k.f && !L->k.lo.q && !L->v.f && !L->v.lo.q;
        const int direct_v = !use_q8 && (HD % 16 == 0) && both_q8;
        if (use_q8 && both_q8) {
            pk_gemm_job jk, jv;
            const pk_part p[2] = {
                pk_gemm_part(&jk, c->pool, &c->packed, c->xk, Q, &L->k.q, NULL, &a, 0, 0, 0, NULL, NULL),
                pk_gemm_part(&jv, c->pool, &c->packed, c->xv, Q, &L->v.q, NULL, &a, 0, 0, 0, NULL, NULL),
            };
            pk_parts_on(c->pool, p, 2);
        } else if (direct_v) {
            pk_gemm_job jk;
            pk_panel_job jv;
            float *cv = kv->cv + (size_t)l * QH * kv->cap * HD;
            const pk_part p[2] = {
                pk_gemm_part(&jk, c->pool, &c->packed, c->xk, Q, &L->k.q, NULL, &a, 0, 0, 0, NULL, NULL),
                pk_panels_part(&jv, c->pool, &c->packed, cv, kv->cap * 16, &L->v.q, &a),
            };
            pk_parts_on(c->pool, p, 2);
        } else {
            co_product(c, c->xk, Q, &L->k, NULL, &a, c->xb, H, A);
            co_product(c, c->xv, Q, &L->v, NULL, &a, c->xb, H, A);
        }
        cross_job j = { c, L, kv, l, A, direct_v, use_q8 };
        pk_pool_run(c->pool, cross_item, &j, (int)((A + 15) / 16));
        if (rw_side >= 0) {
            const double dt = pk_os_now() - lt0;
            if (rw_side)
                rw_fast += dt;
            else
                rw_all += dt;
            if (l == 3) {
                c->wide = rw_all < rw_fast * 0.90 ? c->nth : c->fast_nth;
                c->tune_hybrid = 0;
                pk_pool_set_active(c->pool, c->wide);
            }
        }
    }
    return 0;
}

int co_cross(pk_cohere *c) {
    return co_cross_into(c, &c->cross, c->x, c->A);
}

int co_slot_cross(pk_cohere *c, co_slot *s, const float *x, uint32_t A) {
    s->A = A;
    if (!A)
        return 0;
    return co_cross_into(c, &s->cross, x, A);
}

/* --------------------------------------------------------------- a layer --- */

typedef struct { pk_cohere *c; const pk_co_dec *L; uint32_t l, T; size_t pos; int cross; } att_job;

/* Token t's self-attention queries and keys: normed a head, rotated, the
 * keys and values kept */
static void kv_item(void *arg, int it, int th) {
    (void)th;
    att_job *j = arg;
    pk_cohere *c = j->c;
    const pk_coherew *w = c->w;
    const uint32_t t = (uint32_t)it, HD = w->HD, QH = w->QH, KH = w->KH, half = HD / 2;
    const size_t cap = c->cache_cap;
    const float *rc = c->drc + (size_t)t * half, *rs = c->drs + (size_t)t * half;
    for (uint32_t h = 0; h < QH; h++) {
        float *q = c->dq + (size_t)t * QH * HD + h * HD;
        co_rms(q, q, HD, j->L->self.qn, w->dec_rms_eps);
        co_rotate(q, rc, rs, HD);
    }
    for (uint32_t h = 0; h < KH; h++) {
        float *k = c->dk + (size_t)t * KH * HD + h * HD;
        co_rms(k, k, HD, j->L->self.kn, w->dec_rms_eps);
        co_rotate(k, rc, rs, HD);
        to_panels(c->kc + ((size_t)j->l * KH + h) * up16z(cap) * HD, c->vc + ((size_t)j->l * KH + h) * cap * HD,
                  cap, k, c->dv + (size_t)t * KH * HD + h * HD, 0, j->pos + t, 1, HD);
    }
}

/* One query head over a block of tokens: self-attention, each seeing the
 * keys up to itself, or cross-attention, each seeing every frame */
static void att_item(void *arg, int it, int th) {
    att_job *j = arg;
    pk_cohere *c = j->c;
    const pk_coherew *w = c->w;
    const uint32_t HD = w->HD, QH = w->QH, Q = QH * HD;
    const uint32_t nb = (j->T + CO_ATT_BLOCK - 1) / CO_ATT_BLOCK;
    const uint32_t h = (uint32_t)it / nb, i0 = ((uint32_t)it % nb) * CO_ATT_BLOCK;
    const uint32_t nq = min32(CO_ATT_BLOCK, j->T - i0);
    const float scale = 1.0f / sqrtf((float)HD);
    const float *q = c->dq + (size_t)i0 * Q + h * HD;
    float *out = c->da + (size_t)i0 * Q + h * HD, *sc = c->tws[th].sc;
    if (j->cross) {
        const size_t cap = c->cross.cap, A = c->A, rows = up16z(A);
        const size_t hidx = (size_t)j->l * QH + h;
        if (c->cross.ck_q) {
            int8_t qq[CO_ATT_BLOCK * CO_CROSS_Q8_MAX_HD];
            float qd[CO_ATT_BLOCK];
            pk_act qa = { qq, qd, HD, HD, nq };
            pk_k_quantize(&qa, q, Q);
            const int8_t *kp = c->cross.ck_q + hidx * cap * HD;
            const float *ks = c->cross.ck_s + hidx * cap;
            const int8_t *vp = c->cross.cv_q + hidx * cap * HD;
            const float *vs = c->cross.cv_s + hidx * cap;
            pk_k_gemm_q8(sc, rows, kp, ks, NULL, (uint32_t)rows, &qa, 0);
            for (uint32_t i = 0; i < nq; i++) {
                float *si = sc + (size_t)i * rows;
                pk_k_softmax(si, (uint32_t)A, scale);
                cross_pv_q8(out + (size_t)i * Q, vp, vs, si, (uint32_t)A, HD);
            }
        } else {
            const float *kp = c->cross.ck + hidx * up16z(cap) * HD;
            const float *vp = c->cross.cv + hidx * cap * HD;
            pk_k_gemm_f32(sc, rows, kp, HD, (uint32_t)rows, HD, q, Q, nq, NULL, 0, 0);
            for (uint32_t i = 0; i < nq; i++)
                pk_k_softmax(sc + (size_t)i * rows, (uint32_t)A, scale);
            pk_k_gemm_f32(out, Q, vp, (uint32_t)cap, HD, (uint32_t)A, sc, rows, nq, NULL, 0, 0);
        }
    } else {
        const uint32_t KH = w->KH, kh = h / (QH / KH);
        const size_t cap = c->cache_cap, n1 = j->pos + i0 + nq, rows = up16z(n1);
        const float *kp = c->kc + ((size_t)j->l * KH + kh) * up16z(cap) * HD;
        const float *vp = c->vc + ((size_t)j->l * KH + kh) * cap * HD;
        pk_k_gemm_f32(sc, rows, kp, HD, (uint32_t)rows, HD, q, Q, nq, NULL, 0, 0);
        for (uint32_t i = 0; i < nq; i++) {
            float *s = sc + (size_t)i * rows;
            const size_t n = j->pos + i0 + i + 1;
            pk_k_softmax(s, (uint32_t)n, scale);
            for (size_t k = n; k < n1; k++)
                s[k] = 0;
        }
        pk_k_gemm_f32(out, Q, vp, (uint32_t)cap, HD, (uint32_t)n1, sc, rows, nq, NULL, 0, 0);
    }
}

typedef struct { pk_cohere *c; const float *qn; } qnorm_job;

/* Token t's cross-attention queries, normed a head */
static void qnorm_item(void *arg, int it, int th) {
    (void)th;
    qnorm_job *j = arg;
    const pk_coherew *w = j->c->w;
    for (uint32_t h = 0; h < w->QH; h++) {
        float *q = j->c->dq + ((size_t)it * w->QH + h) * w->HD;
        co_rms(q, q, w->HD, j->qn, w->dec_rms_eps);
    }
}

static void run(pk_cohere *c, pk_job_fn fn, void *arg, uint32_t items) {
    if (items == 1)
        fn(arg, 0, 0);
    else
        pk_pool_run(c->pool, fn, arg, (int)items);
}

static int layer(pk_cohere *c, uint32_t l, uint32_t T, size_t pos) {
    const pk_coherew *w = c->w;
    const pk_co_dec *L = &w->dl[l];
    const uint32_t H = w->H, P = w->P, HD = w->HD, Q = w->QH * HD, K = w->KH * HD;
    const uint32_t blocks = w->QH * ((T + CO_ATT_BLOCK - 1) / CO_ATT_BLOCK);
    pk_act a;

    if (co_rms_quantize(c, &a, c->dn, c->h, T, H, L->self.norm, w->dec_rms_eps))
        return -1;
    if (!L->self.q.f && !L->self.q.lo.q && !L->self.k.f && !L->self.k.lo.q && !L->self.v.f && !L->self.v.lo.q) {
        pk_gemm_job j[3];
        const pk_part p[3] = {
            pk_gemm_part(&j[0], c->pool, &c->packed, c->dq, Q, &L->self.q.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[1], c->pool, &c->packed, c->dk, K, &L->self.k.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[2], c->pool, &c->packed, c->dv, K, &L->self.v.q, NULL, &a, 0, 0, 0, NULL, NULL),
        };
        pk_parts_on(c->pool, p, 3);
    } else {
        co_product(c, c->dq, Q, &L->self.q, NULL, &a, c->dn, H, T);
        co_product(c, c->dk, K, &L->self.k, NULL, &a, c->dn, H, T);
        co_product(c, c->dv, K, &L->self.v, NULL, &a, c->dn, H, T);
    }
    att_job aj = { c, L, l, T, pos, 0 };
    run(c, kv_item, &aj, T);
    pk_pool_run(c->pool, att_item, &aj, (int)blocks);
    if (co_quantize(c, &a, c->da, Q, T, Q))
        return -1;
    co_product_add(c, c->h, c->dr, H, &L->self.o, NULL, &a, c->da, Q, T);

    if (co_rms_quantize(c, &a, c->dn, c->h, T, H, L->cross.norm, w->dec_rms_eps))
        return -1;
    co_product(c, c->dq, Q, &L->cross.q, NULL, &a, c->dn, H, T);
    qnorm_job qj = { c, L->cross.qn };
    run(c, qnorm_item, &qj, T);
    aj.cross = 1;
    pk_pool_run(c->pool, att_item, &aj, (int)blocks);
    if (co_quantize(c, &a, c->da, Q, T, Q))
        return -1;
    co_product_add(c, c->h, c->dr, H, &L->cross.o, NULL, &a, c->da, Q, T);

    if (co_rms_quantize(c, &a, c->dn, c->h, T, H, L->mlp_n, w->dec_rms_eps))
        return -1;
    if (!L->gate.f && !L->gate.lo.q && !L->up.f && !L->up.lo.q) {
        pk_gemm_job j[2];
        const pk_part p[2] = {
            pk_gemm_part(&j[0], c->pool, &c->packed, c->dg, P, &L->gate.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[1], c->pool, &c->packed, c->du, P, &L->up.q, NULL, &a, 0, 0, 0, NULL, NULL),
        };
        pk_parts_on(c->pool, p, 2);
    } else {
        co_product(c, c->dg, P, &L->gate, NULL, &a, c->dn, H, T);
        co_product(c, c->du, P, &L->up, NULL, &a, c->dn, H, T);
    }
    pk_k_silu(c->dg, (size_t)T * P);
    for (size_t i = 0; i < (size_t)T * P; i++)
        c->dg[i] = c->dg[i] * c->du[i];
    if (co_quantize(c, &a, c->dg, P, T, P))
        return -1;
    co_product_add(c, c->h, c->dr, H, &L->down, NULL, &a, c->dg, P, T);
    return 0;
}

/* ----------------------------------------------------------- generation --- */

/* Room for a pass of T tokens, and a self-attention cache of the file's
 * max_tokens, made once */
static int room(pk_cohere *c, uint32_t T) {
    const pk_coherew *w = c->w;
    const uint32_t H = w->H, P = w->P, HD = w->HD, Q = w->QH * HD, K = w->KH * HD;
    const size_t unit = (size_t)H * 3 + Q * 2 + K * 2 + P * 2 + HD;
    if (co_grow((void **)&c->dbuf, &c->dbuf_cap, (size_t)T * unit * sizeof(float)))
        return -1;
    float *p = c->dbuf;
    c->h = p, p += (size_t)T * H;
    c->dn = p, p += (size_t)T * H;
    c->dr = p, p += (size_t)T * H;
    c->dq = p, p += (size_t)T * Q;
    c->da = p, p += (size_t)T * Q;
    c->dk = p, p += (size_t)T * K;
    c->dv = p, p += (size_t)T * K;
    c->dg = p, p += (size_t)T * P;
    c->du = p, p += (size_t)T * P;
    c->drc = p, p += (size_t)T * (HD / 2);
    c->drs = p;
    if (!c->kc) {
        const size_t cap = up16z(w->max_tokens), per = (size_t)w->dec_layers * w->KH * HD;
        c->kc = co_alloc(per * cap * sizeof(float));
        c->vc = co_alloc(per * cap * sizeof(float));
        if (!c->kc || !c->vc)
            return -1;
        memset(c->kc, 0, per * cap * sizeof(float));
        c->cache_cap = cap;
    }
    /* a block of queries' scores, over the tokens or the frames */
    const size_t most = c->cache_cap > up16z(c->A) ? c->cache_cap : up16z(c->A);
    for (int i = 0; i < c->nth; i++)
        if (co_grow((void **)&c->tws[i].sc, &c->tws[i].sc_cap, (size_t)CO_ATT_BLOCK * most * sizeof(float)))
            return -1;
    return 0;
}

/* Token r's row of the embedding: its float32, or its int8 times its scale */
static void embed_row(float *out, const pk_coherew *w, uint32_t r) {
    if (w->embedf) {
        memcpy(out, w->embedf + (size_t)r * w->H, w->H * sizeof *out);
        return;
    }
    const pk_q8 *e = &w->embed;
    const int8_t *panel = e->q + (size_t)(r / 16) * e->cols * 16;
    const float s = e->s[r];
    for (uint32_t k = 0; k < e->cols; k++)
        out[k] = (float)panel[((size_t)(k / 4) * 64) + (r % 16) * 4 + k % 4] * s;
}

/* T tokens, the first at position pos, through every layer: their
 * embeddings in c->h on entry */
static int pass(pk_cohere *c, uint32_t T, size_t pos) {
    const pk_coherew *w = c->w;
    const uint32_t half = w->HD / 2;
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t i = 0; i < half; i++)
            pk_sincosf((float)(pos + t) * w->dec_rope[i], &c->drs[(size_t)t * half + i],
                       &c->drc[(size_t)t * half + i]);
    for (uint32_t l = 0; l < w->dec_layers; l++)
        if (layer(c, l, T, pos))
            return -1;
    return 0;
}

/* The head over T rows of h, each through the final norm, into c->logits */
static int head(pk_cohere *c, const float *rows, uint32_t T) {
    const pk_coherew *w = c->w;
    pk_act a;
    if (co_grow((void **)&c->logits, &c->logits_cap, (size_t)T * w->V * sizeof(float)))
        return -1;
    if (co_rms_quantize(c, &a, c->dn, rows, T, w->H, w->dec_norm, w->dec_rms_eps))
        return -1;
    co_product(c, c->logits, w->V, &w->head, NULL, &a, c->dn, w->H, T);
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

typedef struct { co_slot **slots; const float *logits; uint32_t V; } argmax_job;

static void argmax_item(void *arg, int it, int th) {
    (void)th;
    argmax_job *j = arg;
    co_slot *s = j->slots[it];
    s->pos++;
    s->next_tok = argmax(j->logits + (size_t)it * j->V, j->V);
}

static double median(double *t, uint32_t n) {
    for (uint32_t i = 1; i < n; i++)
        for (uint32_t j = i; j > 0 && t[j - 1] > t[j]; j--) {
            const double x = t[j];
            t[j] = t[j - 1];
            t[j - 1] = x;
        }
    return (t[(n - 1) / 2] + t[n / 2]) / 2;
}

/* Greedy, as transformers' generate is with this checkpoint's
 * generation_config: the likeliest token each time, until the end token or
 * max_new.
 *
 * A token's products are a few matrices read once each, and how many
 * threads read them fastest is the board's memory more than its cores: a
 * Pi 5's four A76s take 9.40 ms a token, two of them 7.35 and one 7.96,
 * where an M4 Pro's eight P cores take 0.51 for two's 0.78, a 12900HK's
 * six 1.57 for 2.08 and a 9950X's sixteen 1.07 for 1.23
 * (backend/neon-dp/CLIMB.md, 2026-12-08). So a transcriber's first tokens
 * race the two, CO_TOK_RACE each in turns of two, and the rest run on two
 * where two were quicker by CO_TOK_BY, a tenth: the Pi 5's are by a
 * fifth, and without the tenth a 9950X, whose threads are still waking in
 * a race's turns, chose two in two runs of three and lost its 13%. The
 * tokens are the same on any count. */
#define CO_TOK_BY 1.1
long co_generate(pk_cohere *c, const uint32_t *prompt, size_t P, size_t max_new) {
    const pk_coherew *w = c->w;
    if (!P || P + max_new > w->max_tokens)
        return -1;
    if (co_grow((void **)&c->ids, &c->ids_cap, (max_new + 1) * sizeof *c->ids) || room(c, (uint32_t)P))
        return -1;
    double t0 = pk_os_now();
    for (size_t i = 0; i < P; i++)
        embed_row(c->h + i * w->H, w, prompt[i]);
    if (pass(c, (uint32_t)P, 0) || head(c, c->h + (P - 1) * w->H, 1))
        return -1;
    c->times.prefill += pk_os_now() - t0;
    t0 = pk_os_now();
    size_t n = 0, pos = P;
    int rc = 0;
    const int wide = c->wide ? c->wide : c->nth;
    const int fast = c->fast_nth ? c->fast_nth : wide;
    if (fast <= 2)
        c->tok_wide = fast;
    pk_pool_set_active(c->pool, c->tok_wide ? c->tok_wide : fast);
    for (;;) {
        const uint32_t id = argmax(c->logits, w->V);
        if (id == w->tok_eos || n == max_new)
            break;
        c->ids[n++] = id;
        embed_row(c->h, w, id);
        /* the race: tokens in turns of two, on fast threads and on two */
        const int side = (int)(n / 2) % 2, racing = !c->tok_wide && c->tok_n[side] < CO_TOK_RACE;
        if (!c->tok_wide)
            pk_pool_set_active(c->pool, side ? 2 : fast);
        const double s0 = racing ? pk_os_now() : 0;
        if ((rc = pass(c, 1, pos++) || head(c, c->h, 1)))
            break;
        if (racing)
            c->tok_took[side][c->tok_n[side]++] = pk_os_now() - s0;
        if (!c->tok_wide && c->tok_n[0] == CO_TOK_RACE && c->tok_n[1] == CO_TOK_RACE) {
            c->tok_wide = median(c->tok_took[1], CO_TOK_RACE) * CO_TOK_BY < median(c->tok_took[0], CO_TOK_RACE) ? 2 : fast;
            pk_pool_set_active(c->pool, c->tok_wide);
        }
    }
    pk_pool_set_active(c->pool, wide);
    if (rc)
        return -1;
    c->times.generate += pk_os_now() - t0;
    c->times.tokens += n;
    return (long)n;
}

long co_score(pk_cohere *c, const uint32_t *prompt, size_t P, const uint32_t *ids, size_t n,
              double *sum, size_t *flips) {
    const pk_coherew *w = c->w;
    const size_t T = P + n - 1;
    if (!n || !P || T > w->max_tokens || room(c, (uint32_t)T))
        return -1;
    for (size_t i = 0; i < T; i++)
        embed_row(c->h + i * w->H, w, i < P ? prompt[i] : ids[i - P]);
    if (pass(c, (uint32_t)T, 0))
        return -1;
    memmove(c->h, c->h + (P - 1) * w->H, n * w->H * sizeof(float));
    if (head(c, c->h, (uint32_t)n))
        return -1;
    *sum = 0;
    *flips = 0;
    for (size_t t = 0; t < n; t++) {
        const float *l = c->logits + t * w->V;
        const uint32_t best = argmax(l, w->V);
        double total = 0;
        for (uint32_t i = 0; i < w->V; i++)
            total += exp((double)l[i] - (double)l[best]);
        *sum += (double)l[ids[t]] - (double)l[best] - log(total);
        *flips += best != ids[t];
    }
    return (long)n;
}

/* ----------------------------------------------------- batched decoding --- */

void co_slot_free(co_slot *s) {
    if (!s)
        return;
    co_free(s->feat), co_free(s->hc), co_free(s->hb);
    co_cross_kv_free(&s->cross);
    co_free(s->kc), co_free(s->vc);
    co_free(s->ids);
    memset(s, 0, sizeof *s);
}

static int room_batch(pk_cohere *c, uint32_t T, size_t max_sc) {
    const pk_coherew *w = c->w;
    const uint32_t H = w->H, P = w->P, HD = w->HD, Q = w->QH * HD, K = w->KH * HD;
    const size_t unit = (size_t)H * 3 + Q * 2 + K * 2 + P * 2 + HD;
    if (co_grow((void **)&c->dbuf, &c->dbuf_cap, (size_t)T * unit * sizeof(float)))
        return -1;
    float *p = c->dbuf;
    c->h = p, p += (size_t)T * H;
    c->dn = p, p += (size_t)T * H;
    c->dr = p, p += (size_t)T * H;
    c->dq = p, p += (size_t)T * Q;
    c->da = p, p += (size_t)T * Q;
    c->dk = p, p += (size_t)T * K;
    c->dv = p, p += (size_t)T * K;
    c->dg = p, p += (size_t)T * P;
    c->du = p, p += (size_t)T * P;
    c->drc = p, p += (size_t)T * (HD / 2);
    c->drs = p;
    for (int i = 0; i < c->nth; i++)
        if (co_grow((void **)&c->tws[i].sc, &c->tws[i].sc_cap, (size_t)CO_ATT_BLOCK * max_sc * sizeof(float)))
            return -1;
    return 0;
}

int co_slot_prefill(pk_cohere *c, co_slot *s, const uint32_t *prompt, size_t P) {
    const pk_coherew *w = c->w;
    if (!P || P > w->max_tokens)
        return -1;
    const size_t cap = up16z(w->max_tokens), per = (size_t)w->dec_layers * w->KH * w->HD;
    if (!s->kc) {
        s->kc = co_alloc(per * cap * sizeof(float));
        s->vc = co_alloc(per * cap * sizeof(float));
        if (!s->kc || !s->vc)
            return -1;
        s->cache_cap = cap;
    }
    memset(s->kc, 0, per * s->cache_cap * sizeof(float));
    if (co_grow((void **)&s->ids, &s->ids_cap, (w->max_tokens + 1) * sizeof *s->ids))
        return -1;
    /* Temporarily point c's single-chunk caches at s so pass() and head() run
     * unchanged on the P prompt tokens. */
    float *save_kc = c->kc, *save_vc = c->vc;
    const size_t save_cc = c->cache_cap;
    const co_cross_kv save_cross = c->cross;
    const uint32_t save_A = c->A;
    c->kc = s->kc;
    c->vc = s->vc;
    c->cache_cap = s->cache_cap;
    c->cross = s->cross;
    c->A = s->A;
    const double t0 = pk_os_now();
    const int save_w = pk_pool_active(c->pool);
    const int pre_w = c->fast_nth ? c->fast_nth : (c->dec_wide ? c->dec_wide : save_w);
    if (pre_w != save_w)
        pk_pool_set_active(c->pool, pre_w);
    int rc = room(c, (uint32_t)P);
    if (!rc) {
        for (size_t i = 0; i < P; i++)
            embed_row(c->h + i * w->H, w, prompt[i]);
        rc = pass(c, (uint32_t)P, 0) || head(c, c->h + (P - 1) * w->H, 1);
    }
    if (pre_w != save_w)
        pk_pool_set_active(c->pool, save_w);
    c->times.prefill += pk_os_now() - t0;
    c->kc = save_kc;
    c->vc = save_vc;
    c->cache_cap = save_cc;
    c->cross = save_cross;
    c->A = save_A;
    if (rc)
        return -1;
    s->next_tok = argmax(c->logits, w->V);
    s->pos = P;
    s->n_ids = 0;
    s->active = 1;
    return 0;
}

typedef struct { pk_cohere *c; const pk_co_dec *L; co_slot **slots; uint32_t l, nb; int cross; } batch_att_job;

static void batch_kv_item(void *arg, int it, int th) {
    (void)th;
    batch_att_job *j = arg;
    pk_cohere *c = j->c;
    const pk_coherew *w = c->w;
    const uint32_t t = (uint32_t)it, HD = w->HD, QH = w->QH, KH = w->KH, half = HD / 2;
    co_slot *s = j->slots[t];
    const size_t cap = s->cache_cap;
    const float *rc = c->drc + (size_t)t * half, *rs = c->drs + (size_t)t * half;
    for (uint32_t h = 0; h < QH; h++) {
        float *q = c->dq + (size_t)t * QH * HD + h * HD;
        co_rms(q, q, HD, j->L->self.qn, w->dec_rms_eps);
        co_rotate(q, rc, rs, HD);
    }
    for (uint32_t h = 0; h < KH; h++) {
        float *k = c->dk + (size_t)t * KH * HD + h * HD;
        co_rms(k, k, HD, j->L->self.kn, w->dec_rms_eps);
        co_rotate(k, rc, rs, HD);
        to_panels(s->kc + ((size_t)j->l * KH + h) * up16z(cap) * HD,
                  s->vc + ((size_t)j->l * KH + h) * cap * HD,
                  cap, k, c->dv + (size_t)t * KH * HD + h * HD, 0, s->pos, 1, HD);
    }
}

/* Grouped-query self-attention: compute all G = QH / KH query heads sharing
 * one KV head in a single nq = G GEMM so K and V are read once instead of G
 * times. Bit-exact to calling batch_att_item per query head. */
static void batch_self_att_item(void *arg, int it, int th) {
    batch_att_job *j = arg;
    pk_cohere *c = j->c;
    const pk_coherew *w = c->w;
    const uint32_t HD = w->HD, QH = w->QH, KH = w->KH, G = QH / KH, Q = QH * HD;
    const uint32_t t = (uint32_t)it / KH, kh = (uint32_t)it % KH;
    const co_slot *s = j->slots[t];
    const float scale = 1.0f / sqrtf((float)HD);
    const size_t cap = s->cache_cap, n1 = s->pos + 1, rows = up16z(n1);
    const float *kp = s->kc + ((size_t)j->l * KH + kh) * up16z(cap) * HD;
    const float *vp = s->vc + ((size_t)j->l * KH + kh) * cap * HD;
    const float *q = c->dq + (size_t)t * Q + (size_t)(kh * G) * HD;
    float *out = c->da + (size_t)t * Q + (size_t)(kh * G) * HD, *sc = c->tws[th].sc;
    pk_k_gemm_f32(sc, rows, kp, HD, (uint32_t)rows, HD, q, HD, G, NULL, 0, 0);
    for (uint32_t g = 0; g < G; g++)
        pk_k_softmax(sc + (size_t)g * rows, (uint32_t)n1, scale);
    pk_k_gemm_f32(out, HD, vp, (uint32_t)cap, HD, (uint32_t)n1, sc, rows, G, NULL, 0, 0);
}

static void batch_att_item(void *arg, int it, int th) {
    batch_att_job *j = arg;
    pk_cohere *c = j->c;
    const pk_coherew *w = c->w;
    const uint32_t HD = w->HD, QH = w->QH, Q = QH * HD;
    const uint32_t t = (uint32_t)it / QH, h = (uint32_t)it % QH;
    const co_slot *s = j->slots[t];
    const float scale = 1.0f / sqrtf((float)HD);
    const float *q = c->dq + (size_t)t * Q + h * HD;
    float *out = c->da + (size_t)t * Q + h * HD, *sc = c->tws[th].sc;
    if (j->cross) {
        const size_t cap = s->cross.cap, A = s->A, rows = up16z(A);
        const size_t hidx = (size_t)j->l * QH + h;
        if (s->cross.ck_q) {
            int8_t qq[CO_CROSS_Q8_MAX_HD];
            float qd[1];
            pk_act qa = { qq, qd, HD, HD, 1 };
            pk_k_quantize(&qa, q, Q);
            const int8_t *kp = s->cross.ck_q + hidx * cap * HD;
            const float *ks = s->cross.ck_s + hidx * cap;
            const int8_t *vp = s->cross.cv_q + hidx * cap * HD;
            const float *vs = s->cross.cv_s + hidx * cap;
            pk_k_gemm_q8(sc, rows, kp, ks, NULL, (uint32_t)rows, &qa, 0);
            pk_k_softmax(sc, (uint32_t)A, scale);
            cross_pv_q8(out, vp, vs, sc, (uint32_t)A, HD);
        } else {
            const float *kp = s->cross.ck + hidx * up16z(cap) * HD;
            const float *vp = s->cross.cv + hidx * cap * HD;
            pk_k_gemm_f32(sc, rows, kp, HD, (uint32_t)rows, HD, q, Q, 1, NULL, 0, 0);
            pk_k_softmax(sc, (uint32_t)A, scale);
            pk_k_gemm_f32(out, Q, vp, (uint32_t)cap, HD, (uint32_t)A, sc, rows, 1, NULL, 0, 0);
        }
    } else {
        const uint32_t KH = w->KH, kh = h / (QH / KH);
        const size_t cap = s->cache_cap, n1 = s->pos + 1, rows = up16z(n1);
        const float *kp = s->kc + ((size_t)j->l * KH + kh) * up16z(cap) * HD;
        const float *vp = s->vc + ((size_t)j->l * KH + kh) * cap * HD;
        pk_k_gemm_f32(sc, rows, kp, HD, (uint32_t)rows, HD, q, Q, 1, NULL, 0, 0);
        pk_k_softmax(sc, (uint32_t)n1, scale);
        pk_k_gemm_f32(out, Q, vp, (uint32_t)cap, HD, (uint32_t)n1, sc, rows, 1, NULL, 0, 0);
    }
}

typedef struct { float *dg; const float *du; uint32_t P; const pk_act *act; } batch_mlp_job;

static void batch_mlp_item(void *arg, int it, int th) {
    (void)th;
    batch_mlp_job *j = arg;
    const uint32_t t = (uint32_t)it;
    float *g = j->dg + (size_t)t * j->P;
    const float *u = j->du + (size_t)t * j->P;
    pk_k_silu(g, j->P);
    for (uint32_t i = 0; i < j->P; i++)
        g[i] = g[i] * u[i];
    co_quantize_rows(j->act, j->dg, j->P, t, 1);
}

static int layer_batch(pk_cohere *c, uint32_t l, co_slot **slots, uint32_t T) {
    const pk_coherew *w = c->w;
    const pk_co_dec *L = &w->dl[l];
    const uint32_t H = w->H, P = w->P, HD = w->HD, Q = w->QH * HD, K = w->KH * HD;
    pk_act a;

    if (co_rms_quantize(c, &a, c->dn, c->h, T, H, L->self.norm, w->dec_rms_eps))
        return -1;
    if (!L->self.q.f && !L->self.q.lo.q && !L->self.k.f && !L->self.k.lo.q && !L->self.v.f && !L->self.v.lo.q) {
        pk_gemm_job j[3];
        const pk_part p[3] = {
            pk_gemm_part(&j[0], c->pool, &c->packed, c->dq, Q, &L->self.q.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[1], c->pool, &c->packed, c->dk, K, &L->self.k.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[2], c->pool, &c->packed, c->dv, K, &L->self.v.q, NULL, &a, 0, 0, 0, NULL, NULL),
        };
        pk_parts_on(c->pool, p, 3);
    } else {
        co_product(c, c->dq, Q, &L->self.q, NULL, &a, c->dn, H, T);
        co_product(c, c->dk, K, &L->self.k, NULL, &a, c->dn, H, T);
        co_product(c, c->dv, K, &L->self.v, NULL, &a, c->dn, H, T);
    }
    batch_att_job aj = { c, L, slots, l, T, 0 };
    run(c, batch_kv_item, &aj, T);
    if (w->KH < w->QH && w->QH % w->KH == 0 && w->QH / w->KH <= CO_ATT_BLOCK)
        pk_pool_run(c->pool, batch_self_att_item, &aj, (int)(T * w->KH));
    else
        pk_pool_run(c->pool, batch_att_item, &aj, (int)(T * w->QH));
    if (co_quantize(c, &a, c->da, Q, T, Q))
        return -1;
    co_product_add(c, c->h, c->dr, H, &L->self.o, NULL, &a, c->da, Q, T);

    if (co_rms_quantize(c, &a, c->dn, c->h, T, H, L->cross.norm, w->dec_rms_eps))
        return -1;
    co_product(c, c->dq, Q, &L->cross.q, NULL, &a, c->dn, H, T);
    qnorm_job qj = { c, L->cross.qn };
    run(c, qnorm_item, &qj, T);
    aj.cross = 1;
    pk_pool_run(c->pool, batch_att_item, &aj, (int)(T * w->QH));
    if (co_quantize(c, &a, c->da, Q, T, Q))
        return -1;
    co_product_add(c, c->h, c->dr, H, &L->cross.o, NULL, &a, c->da, Q, T);

    if (co_rms_quantize(c, &a, c->dn, c->h, T, H, L->mlp_n, w->dec_rms_eps))
        return -1;
    if (!L->gate.f && !L->gate.lo.q && !L->up.f && !L->up.lo.q) {
        pk_gemm_job j[2];
        const pk_part p[2] = {
            pk_gemm_part(&j[0], c->pool, &c->packed, c->dg, P, &L->gate.q, NULL, &a, 0, 0, 0, NULL, NULL),
            pk_gemm_part(&j[1], c->pool, &c->packed, c->du, P, &L->up.q, NULL, &a, 0, 0, 0, NULL, NULL),
        };
        pk_parts_on(c->pool, p, 2);
    } else {
        co_product(c, c->dg, P, &L->gate, NULL, &a, c->dn, H, T);
        co_product(c, c->du, P, &L->up, NULL, &a, c->dn, H, T);
    }
    if (co_act(c, &a, T, P))
        return -1;
    batch_mlp_job mj = { c->dg, c->du, P, &a };
    run(c, batch_mlp_item, &mj, T);
    co_product_add(c, c->h, c->dr, H, &L->down, NULL, &a, c->dg, P, T);
    return 0;
}

int co_slots_step(pk_cohere *c, co_slot **slots, uint32_t nb, size_t max_new) {
    const pk_coherew *w = c->w;
    co_slot *active[CO_BATCH_MAX];
    uint32_t nrun = 0;
    size_t max_sc = 16;
    for (uint32_t i = 0; i < nb; i++) {
        co_slot *s = slots[i];
        if (!s->active)
            continue;
        if (s->next_tok == w->tok_eos || s->n_ids == max_new) {
            s->active = 0;
            continue;
        }
        s->ids[s->n_ids++] = s->next_tok;
        active[nrun++] = s;
        if (s->cache_cap > max_sc)
            max_sc = s->cache_cap;
        const size_t ac = up16z(s->A);
        if (ac > max_sc)
            max_sc = ac;
    }
    if (!nrun)
        return 0;
    if (room_batch(c, nrun, max_sc))
        return -1;
    const double t0 = pk_os_now();
    int wide = c->wide ? c->wide : c->nth;
    const int fast = c->fast_nth ? c->fast_nth : wide;
    int want = wide, race_side = -1;
    if (nrun == 1) {
        if (fast <= 2)
            c->tok_wide = fast;
        want = c->tok_wide ? c->tok_wide : fast;
    } else if (c->dec_wide) {
        want = c->dec_wide;
    } else if (fast < c->nth) {
        /* Race batched decode on hybrid chips once nrun >= 6 in ABBA
         * matched-nrun pairs so continuous batching does not lock dec_wide on
         * small-B steps where barrier overhead hides strong E/Perf cores
         * (e.g. A18 2P+4E with neon-sme). Before this race, use c->wide
         * from the encoder, cross keys or a small multi-lane wave's
         * own trial (co_try_width in cohere.c). */
        if (nrun < CO_DEC_RACE_MIN && !c->dec_pairs && !c->dec_race_nrun) {
            want = wide;
        } else if (c->dec_warm < 2) {
            want = c->dec_warm == 0 ? fast : c->nth;
            c->dec_warm++;
        } else if (c->dec_race_nrun == nrun) {
            race_side = c->dec_pair_side ^ 1;
            want = race_side ? fast : c->nth;
        } else {
            c->dec_race_nrun = nrun;
            c->dec_pair_side = (int)(c->dec_pairs & 1u);
            race_side = c->dec_pair_side;
            want = race_side ? fast : c->nth;
        }
    } else {
        c->dec_wide = c->nth;
        want = c->nth;
    }
    if (pk_pool_active(c->pool) != want)
        pk_pool_set_active(c->pool, want);
    const double s0 = race_side >= 0 ? pk_os_now() : 0.0;
    const uint32_t half = w->HD / 2;
    for (uint32_t t = 0; t < nrun; t++) {
        const co_slot *s = active[t];
        embed_row(c->h + (size_t)t * w->H, w, s->ids[s->n_ids - 1]);
        for (uint32_t i = 0; i < half; i++)
            pk_sincosf((float)s->pos * w->dec_rope[i], &c->drs[(size_t)t * half + i],
                       &c->drc[(size_t)t * half + i]);
    }
    int rc = 0;
    for (uint32_t l = 0; l < w->dec_layers && !rc; l++)
        rc = layer_batch(c, l, active, nrun);
    if (!rc)
        rc = head(c, c->h, nrun);
    if (!rc) {
        argmax_job amj = { active, c->logits, w->V };
        run(c, argmax_item, &amj, nrun);
    }
    if (!rc && race_side >= 0) {
        const double dt = pk_os_now() - s0;
        if (race_side == c->dec_pair_side) {
            c->dec_pair_dt = dt;
        } else {
            const double dt_all = race_side == 0 ? dt : c->dec_pair_dt;
            const double dt_fast = race_side == 1 ? dt : c->dec_pair_dt;
            c->dec_race_nrun = 0;
            if (dt_fast > 0.0)
                c->dec_ratio[c->dec_pairs++] = dt_all / dt_fast;
            if (c->dec_pairs >= 4) {
                c->dec_wide = median(c->dec_ratio, c->dec_pairs) < 0.95 ? c->nth : fast;
                /* If the encoder never ran on CPU (NPU/GPU offload), keep mel,
                 * cross keys, prompt, and alignment off slow cores too. */
                if (c->tune_hybrid) {
                    c->wide = c->dec_wide;
                    c->tune_hybrid = 0;
                    wide = c->wide;
                }
            }
        }
    }
    if (pk_pool_active(c->pool) != wide)
        pk_pool_set_active(c->pool, wide);
    if (rc)
        return -1;
    c->times.generate += pk_os_now() - t0;
    c->times.tokens += nrun;
    return 0;
}
