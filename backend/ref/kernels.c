/* The reference backend: every kernel in plain scalar C.
 *
 * This is the definition of correct. It builds with any C11 compiler on any
 * host and computes the same bits as a tuned backend, only slower; every
 * other backend is held to it bit for bit (tests/kcheck). The loops are
 * backend/kernels.h's contracts written out, in the order a SIMD backend
 * runs them: outputs innermost wherever an output is a chain, so that the
 * inner loop is what one vector of lanes does in one instruction.
 *
 * Built for x86 it has no -mfma (it is the one that runs anywhere), so its
 * fused multiply-adds are core/vmath.h's pk_fmaf_soft, a dozen double
 * operations each where a tuned backend has one instruction. That is the
 * price of being the definition.
 */
#include "kernels.h"
#include "pkf.h"
#include "vmath.h"

#include <math.h>
#include <string.h>

/* ------------------------------------------------------- int8 products -- */

static void k_quantize(pk_act *a, const float *x, size_t xs) {
    const uint32_t nb = a->n / a->qb;
    for (uint32_t t = 0; t < a->T; t++)
        for (uint32_t b = 0; b < nb; b++) {
            const float *v = x + t * xs + (size_t)b * a->qb;
            int8_t *q = a->q + (size_t)t * a->n + (size_t)b * a->qb;
            float amax = 0;
            int bad = 0;
            for (uint32_t i = 0; i < a->qb; i++) {
                if (v[i] != v[i]) {
                    bad = 1;
                    break;
                }
                amax = fmaxf(amax, fabsf(v[i]));
            }
            /* A block whose amax is under 2^-121 is quantized as zero, as a
             * block holding a NaN or inf is. Below about 2^-121 127/amax is
             * inf, v * id inf or 0 * inf = NaN, and turning either into
             * int8_t is undefined (each backend's vector conversion makes
             * something different of it; tests/fuzz's model_semantic reached
             * it through a model's weights). 2^-121 is the round number
             * above that edge (127 * 2^121 is finite), tested before the
             * division so that a block of zeros raises no divide-by-zero
             * or overflow flag. */
            if (bad || !isfinite(amax) || amax < 0x1p-121f) {
                a->d[(size_t)t * nb + b] = 0;
                memset(q, 0, a->qb);
                continue;
            }
            a->d[(size_t)t * nb + b] = amax / 127.0f;
            float id = 127.0f / amax;
            for (uint32_t i = 0; i < a->qb; i++)
                q[i] = (int8_t)rintf(v[i] * id);
        }
}

/* q(r, k) of a PK_Q8 matrix (core/pkf.h) with n inputs */
static inline int32_t wq(const int8_t *w, uint32_t n, uint32_t r, uint32_t k) {
    return w[((size_t)(r / PK_QR) * (n / PK_QG) + k / PK_QG) * (PK_QR * PK_QG)
             + (r % PK_QR) * PK_QG + k % PK_QG];
}

static void k_gemm_q8(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                      uint32_t rows, const pk_act *a, int add) {
    const uint32_t n = a->n, qb = a->qb, nb = n / qb;
    for (uint32_t t = 0; t < a->T; t++) {
        const int8_t *q = a->q + (size_t)t * n;
        const float *d = a->d + (size_t)t * nb;
        for (uint32_t r = 0; r < rows; r++) {
            float acc = 0;
            for (uint32_t b = 0; b < nb; b++) {
                int32_t s = 0;
                for (uint32_t k = b * qb; k < (b + 1) * qb; k++)
                    s += wq(w, n, r, k) * q[k];
                acc = pk_fmaf((float)s, d[b], acc);
            }
            float v = acc * ws[r];
            if (bias)
                v = v + bias[r];
            out[t * os + r] = add ? out[t * os + r] + v : v;
        }
    }
}

/* ------------------------------------------------------ float products -- */

static void k_gemm_f32(float *out, size_t os, const float *w, uint32_t ld, uint32_t rows, uint32_t n,
                       const float *x, size_t xs, uint32_t T,
                       const float *bias, size_t bs, int relu) {
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t p = 0; p < rows / 16; p++) {
            /* a panel's 16 outputs, each one chain over k */
            const float *wp = w + (size_t)p * ld * 16, *xt = x + t * xs;
            float acc[16] = { 0 };
            for (uint32_t k = 0; k < n; k++)
                for (int i = 0; i < 16; i++) acc[i] = pk_fmaf(wp[16 * k + i], xt[k], acc[i]);
            for (int i = 0; i < 16; i++) {
                float v = acc[i] + (bias ? bias[t * bs + 16 * p + i] : 0.0f);
                out[t * os + 16 * p + i] = relu ? (v > 0 ? v : 0) : v;
            }
        }
}

/* ------------------------------------------------- reductions and rows -- */

static float lanes_sum(float *acc) {
    for (int h = PK_LANES / 2; h > 0; h /= 2)
        for (int i = 0; i < h; i++) acc[i] += acc[i + h];
    return acc[0];
}

static void k_layernorm(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                        const float *w, const float *b, float eps) {
    for (uint32_t t = 0; t < T; t++) {
        const float *v = x + t * xs;
        float *o = out + t * os;
        float acc[PK_LANES] = { 0 };
        for (uint32_t i = 0; i < n; i++) acc[i % PK_LANES] += v[i];
        float mean = lanes_sum(acc) / (float)n;
        memset(acc, 0, sizeof acc);
        for (uint32_t i = 0; i < n; i++) {
            float c = v[i] - mean;
            acc[i % PK_LANES] += c * c;
        }
        float var = lanes_sum(acc) / (float)n;
        float r = 1.0f / sqrtf(var + eps);
        for (uint32_t i = 0; i < n; i++) o[i] = (v[i] - mean) * r * w[i] + b[i];
    }
}

static void k_softmax(float *x, uint32_t n, float scale) {
    float m = -INFINITY;
    for (uint32_t i = 0; i < n; i++) {
        x[i] = x[i] * scale;
        m = fmaxf(m, x[i]);
    }
    float acc[PK_LANES] = { 0 };
    for (uint32_t i = 0; i < n; i++) {
        x[i] = pk_expf(x[i] - m);
        acc[i % PK_LANES] += x[i];
    }
    float inv = 1.0f / lanes_sum(acc);
    for (uint32_t i = 0; i < n; i++) x[i] = x[i] * inv;
}

static void k_silu(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = x[i] * pk_sigmoidf(x[i]);
}

static void k_gelu(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = x[i] * 0.5f * (1.0f + pk_erff(x[i] * PK_SQRT1_2F));
}

static void k_glu(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n) {
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t i = 0; i < n; i++)
            out[t * os + i] = x[t * xs + i] * pk_sigmoidf(x[t * xs + n + i]);
}

static void k_dwconv(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t C,
                     const float *w, const float *b, uint32_t K) {
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t c = 0; c < C; c++) {
            float acc = 0;
            for (uint32_t j = 0; j < K; j++) {
                int64_t s = (int64_t)t + j - K / 2;
                if (s >= 0 && s < T)
                    acc = pk_fmaf(w[(size_t)c * K + j], x[(size_t)s * xs + c], acc);
            }
            float v = acc + b[c];
            out[(size_t)t * os + c] = v * pk_sigmoidf(v);
        }
}

static void k_conv3x3s2(float *out, const float *in, uint32_t r0, uint32_t Ti, uint32_t Fi,
                        uint32_t C, int depthwise, const float *w, const float *b, int relu,
                        uint32_t t0, uint32_t t1) {
    const uint32_t Fo = (Fi + 1) / 2, cin = depthwise ? C : 1;
    for (uint32_t t = t0; t < t1; t++)
        for (uint32_t f = 0; f < Fo; f++)
            for (uint32_t c = 0; c < C; c++) {
                float acc = 0;
                for (int di = 0; di < 3; di++) {
                    int64_t ti = 2 * (int64_t)t + di - 1;
                    if (ti < 0 || ti >= Ti)
                        continue;
                    for (int dj = 0; dj < 3; dj++) {
                        int64_t fi = 2 * (int64_t)f + dj - 1;
                        if (fi < 0 || fi >= Fi)
                            continue;
                        float v = in[((size_t)(ti - r0) * Fi + (size_t)fi) * cin + (depthwise ? c : 0)];
                        acc = pk_fmaf(w[(size_t)c * 9 + 3 * di + dj], v, acc);
                    }
                }
                float v = acc + b[c];
                out[((size_t)(t - t0) * Fo + f) * C + c] = relu ? (v > 0 ? v : 0) : v;
            }
}

static void k_lstm(float *h, float *c, const float *g, uint32_t H) {
    for (uint32_t j = 0; j < H; j++) {
        float i = pk_sigmoidf(g[j]);
        float f = pk_sigmoidf(g[H + j]);
        float u = pk_tanhf(g[2 * H + j]);
        float o = pk_sigmoidf(g[3 * H + j]);
        c[j] = f * c[j] + i * u;
        h[j] = o * pk_tanhf(c[j]);
    }
}

/* --------------------------------------------------------------- STFT -- */

/* |X[k]|^2 for k = 0 .. n/2 of the windowed n points at x, by the textbook
 * real-FFT trick: the n reals are packed as n/2 complex points z[j] =
 * x[2j] + i x[2j+1], their n/2-point FFT Z is taken, and the spectra of the
 * even and odd samples are pulled back apart:
 *
 *   E[k] = (Z[k] + conj Z[n/2-k]) / 2,   O[k] = -i (Z[k] - conj Z[n/2-k]) / 2
 *   X[k] = E[k] + e^(-2 pi i k / n) O[k]
 *
 * The FFT is radix-2, decimation in time: the input goes in at its index's
 * bit reversal, then log2(n/2) passes of butterflies. Every twiddle is a
 * power of e^(-2 pi i / n), which the file holds as fcos and fsin. This is
 * vadito's FFT, its magnitudes squared. */
static void stft_one(float *out, const float *x, const pk_fft *f, float *zr, float *zi) {
    const uint32_t n = f->n, m = n / 2;
    const float *w = f->window, *fc = f->fcos, *fs = f->fsin;
    for (uint32_t j = 0; j < m; j++) {
        zr[f->rev[j]] = w[2 * j] * x[2 * j];
        zi[f->rev[j]] = w[2 * j + 1] * x[2 * j + 1];
    }
    for (uint32_t len = 2; len <= m; len *= 2) {
        uint32_t half = len / 2, step = n / len;      /* W_len^j is W_n^(j step) */
        for (uint32_t s = 0; s < m; s += len)
            for (uint32_t j = 0; j < half; j++) {
                float cs = fc[j * step], sn = fs[j * step];
                uint32_t p = s + j, q = p + half;
                float tr = cs * zr[q] + sn * zi[q];   /* (cs - i sn) z[q] */
                float ti = cs * zi[q] - sn * zr[q];
                zr[q] = zr[p] - tr;
                zi[q] = zi[p] - ti;
                zr[p] = zr[p] + tr;
                zi[p] = zi[p] + ti;
            }
    }
    /* k = 0 and k = n/2 are real: the sums of the even and odd samples,
     * added and subtracted */
    float e0 = zr[0] + zi[0], em = zr[0] - zi[0];
    out[0] = e0 * e0;
    out[m] = em * em;
    for (uint32_t k = 1; k < m; k++) {
        float ar = zr[k], ai = zi[k], br = zr[m - k], bi = zi[m - k];
        float er = 0.5f * (ar + br), ei = 0.5f * (ai - bi);     /* E[k] */
        float odr = 0.5f * (ai + bi), odi = -0.5f * (ar - br);  /* O[k] */
        float cs = fc[k], sn = fs[k];
        float re = er + (cs * odr + sn * odi);
        float im = ei + (cs * odi - sn * odr);
        out[k] = re * re + im * im;
    }
}

static void k_stft(float *out, size_t os, const float *const *x, uint32_t count,
                   const pk_fft *f, float *scratch) {
    for (uint32_t w = 0; w < count; w++)
        stft_one(out + w * os, x[w], f, scratch, scratch + f->n / 2);
}

static void k_resample(float *y, const float *x, uint32_t nb, uint32_t orig, uint32_t nw, const float *k,
                       const size_t *at, const uint32_t *first, const uint32_t *len) {
    for (uint32_t b = 0; b < nb; b++)
        for (uint32_t j = 0; j < nw; j++) {
            const float *kj = k + at[j], *xj = x + (size_t)b * orig + first[j];
            float acc = 0.0f;
            for (uint32_t m = 0; m < len[j]; m++)
                acc = pk_fmaf(kj[m], xj[m], acc);
            y[(size_t)b * nw + j] = acc;
        }
}

/* ------------------------------------------------- the speaker embedder -- */

static void k_dwconv2d(float *out, const float *x, uint32_t T, uint32_t F, uint32_t C, int depthwise,
                       const float *w, const float *b, uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1) {
    const int64_t ht = kt / 2, hf = kf / 2;
    const size_t cs = depthwise ? C : 1;        /* the input's channels a position */
    for (uint32_t t = t0; t < t1; t++)
        for (uint32_t f = 0; f < F; f++) {
            float *o = out + ((size_t)t * F + f) * C;
            for (uint32_t c = 0; c < C; c++) o[c] = 0;
            /* the taps in order, each into every channel: outputs innermost */
            for (uint32_t i = 0; i < kf; i++) {
                const int64_t fi = (int64_t)f + i - hf;
                if (fi < 0 || fi >= F)
                    continue;
                for (uint32_t j = 0; j < kt; j++) {
                    const int64_t tj = (int64_t)t + j - ht;
                    if (tj < 0 || tj >= T)
                        continue;
                    const float *in = x + ((size_t)tj * F + (size_t)fi) * cs;
                    const float *wk = w + (size_t)i * kt + j;
                    for (uint32_t c = 0; c < C; c++)
                        o[c] = o[c] + wk[(size_t)c * kf * kt] * in[depthwise ? c : 0];
                }
            }
            if (b)
                for (uint32_t c = 0; c < C; c++) o[c] = o[c] + b[c];
        }
}

static void k_patchconv(float *out, const float *x, uint32_t F, uint32_t Ci, uint32_t Co, const float *w,
                        const float *b, uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1) {
    const uint32_t g = Co / Ci, Fi = F * kf;    /* outputs a group, the input's columns */
    for (uint32_t t = t0; t < t1; t++)
        for (uint32_t f = 0; f < F; f++) {
            float *o = out + ((size_t)t * F + f) * Co;
            for (uint32_t c = 0; c < Co; c++) o[c] = 0;
            for (uint32_t i = 0; i < kf; i++)
                for (uint32_t j = 0; j < kt; j++) {
                    const float *in = x + (((size_t)t * kt + j) * Fi + (size_t)f * kf + i) * Ci;
                    const float *wk = w + (size_t)i * kt + j;
                    for (uint32_t c = 0; c < Co; c++)
                        o[c] = o[c] + wk[(size_t)c * kf * kt] * in[c / g];
                }
            for (uint32_t c = 0; c < Co; c++) o[c] = o[c] + b[c];
        }
}

static void k_chanscale(float *out, const float *x, size_t P, uint32_t C, const float *a, const float *b,
                        int add) {
    for (size_t p = 0; p < P; p++)
        for (uint32_t c = 0; c < C; c++) {
            float v = x[p * C + c] * a[c];
            if (b)
                v = v + b[c];
            if (add)
                v = out[p * C + c] + v;
            out[p * C + c] = v;
        }
}

static void k_layernorm_div(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                            const float *w, const float *b, float eps) {
    for (uint32_t t = 0; t < T; t++) {
        const float *v = x + t * xs;
        float *o = out + t * os;
        float acc[PK_LANES] = { 0 };
        for (uint32_t i = 0; i < n; i++) acc[i % PK_LANES] += v[i];
        float mean = lanes_sum(acc) / (float)n;
        memset(acc, 0, sizeof acc);
        for (uint32_t i = 0; i < n; i++) {
            float c = v[i] - mean;
            acc[i % PK_LANES] += c * c;
        }
        float sd = sqrtf(lanes_sum(acc) / (float)n + eps);
        for (uint32_t i = 0; i < n; i++) o[i] = (v[i] - mean) / sd * w[i] + b[i];
    }
}

/* sqrt(2 / pi), Python's double as torch takes it into a float tensor's op */
#define PK_GELU_TANH_S 0.7978845608028654f

static void k_gelu_tanh(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const float v = x[i];
        x[i] = (0.5f * v) * (1.0f + pk_tanhf(PK_GELU_TANH_S * (v + 0.044715f * (v * v * v))));
    }
}

static void k_tanh(float *x, size_t n) {
    for (size_t i = 0; i < n; i++) x[i] = pk_tanhf(x[i]);
}

static void k_swish(float *x, size_t n, const float *p) {
    for (size_t i = 0; i < n; i++) {
        const float v = x[i], u = p[0] * v + p[1];
        x[i] = u * pk_sigmoidf(u) + p[2] * v + p[3];
    }
}

static void k_gate(float *out, const float *a, const float *g, size_t n) {
    for (size_t i = 0; i < n; i++) out[i] = a[i] * pk_sigmoidf(g[i]);
}

static void k_rmsnorm(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                      const float *w, float eps) {
    for (uint32_t t = 0; t < T; t++) {
        const float *v = x + t * xs;
        float *o = out + t * os;
        float acc[PK_LANES] = { 0 };
        for (uint32_t i = 0; i < n; i += PK_LANES)
            for (uint32_t l = 0; l < PK_LANES; l++)
                acc[l] = acc[l] + v[i + l] * v[i + l];
        const float r = 1.0f / sqrtf(lanes_sum(acc) / (float)n + eps);
        for (uint32_t i = 0; i < n; i++)
            o[i] = v[i] * r * w[i];
    }
}

static void k_kda_step(float *out, float *conv_state, float *S, float *qkv,
                       const float *qkv_in, const float *g_raw, const float *gate, const float *b_raw,
                       const float *conv_w, const float *a, const float *dt_bias, const float *o_norm,
                       uint32_t H, uint32_t kh, uint32_t vh, uint32_t W) {
    const uint32_t K = H * kh, C = 2 * K + H * vh;
    for (uint32_t c = 0; c < C; c++) {
        float *cs = conv_state + (size_t)c * W;
        const float *cw = conv_w + (size_t)c * W;
        for (uint32_t w = 0; w + 1 < W; w++)
            cs[w] = cs[w + 1];
        cs[W - 1] = qkv_in[c];
        float acc = 0.0f;
        for (uint32_t w = 0; w < W; w++)
            acc = pk_fmaf(cs[w], cw[w], acc);
        qkv[c] = acc * pk_sigmoidf(acc);
    }

    const float q_scale = 1.0f / sqrtf((float)kh);
    for (uint32_t h = 0; h < H; h++) {
        float *q = qkv + (size_t)h * kh;
        float *k = qkv + (size_t)(H + h) * kh;
        const float *v = qkv + (size_t)(2 * K) + (size_t)h * vh;
        float *Sh = S + (size_t)h * kh * vh;
        float *oh = out + (size_t)h * vh;
        const float *gh = g_raw + (size_t)h * kh;
        const float *dth = dt_bias + (size_t)h * kh;
        const float *gate_h = gate + (size_t)h * vh;

        float acc_q[PK_LANES] = { 0 };
        for (uint32_t i = 0; i < kh; i += PK_LANES)
            for (uint32_t l = 0; l < PK_LANES; l++)
                acc_q[l] = acc_q[l] + q[i + l] * q[i + l];
        const float rq = 1.0f / sqrtf(lanes_sum(acc_q) + 1e-6f);
        for (uint32_t i = 0; i < kh; i++)
            q[i] = (q[i] * rq) * q_scale;

        float acc_k[PK_LANES] = { 0 };
        for (uint32_t i = 0; i < kh; i += PK_LANES)
            for (uint32_t l = 0; l < PK_LANES; l++)
                acc_k[l] = acc_k[l] + k[i + l] * k[i + l];
        const float rk = 1.0f / sqrtf(lanes_sum(acc_k) + 1e-6f);
        for (uint32_t i = 0; i < kh; i++)
            k[i] = k[i] * rk;

        const float ah = a[h];
        const float beta = pk_sigmoidf(b_raw[h]);
        float ks[256] = { 0 }, delta[256];
        for (uint32_t i = 0; i < kh; i++) {
            const float dec = pk_expf(-ah * pk_softplusf(gh[i] + dth[i]));
            const float ki = k[i];
            float *row = Sh + (size_t)i * vh;
            for (uint32_t j = 0; j < vh; j++) {
                const float s = row[j] * dec;
                row[j] = s;
                ks[j] = pk_fmaf(ki, s, ks[j]);
            }
        }
        for (uint32_t j = 0; j < vh; j++) {
            delta[j] = (v[j] - ks[j]) * beta;
            oh[j] = 0.0f;
        }
        for (uint32_t i = 0; i < kh; i++) {
            const float ki = k[i], qi = q[i];
            float *row = Sh + (size_t)i * vh;
            for (uint32_t j = 0; j < vh; j++) {
                const float s = pk_fmaf(ki, delta[j], row[j]);
                row[j] = s;
                oh[j] = pk_fmaf(qi, s, oh[j]);
            }
        }

        float acc_o[PK_LANES] = { 0 };
        for (uint32_t j = 0; j < vh; j += PK_LANES)
            for (uint32_t l = 0; l < PK_LANES; l++)
                acc_o[l] = acc_o[l] + oh[j + l] * oh[j + l];
        const float ro = 1.0f / sqrtf(lanes_sum(acc_o) / (float)vh + 1e-5f);
        for (uint32_t j = 0; j < vh; j++)
            oh[j] = ((oh[j] * ro) * o_norm[j]) * pk_sigmoidf(gate_h[j]);
    }
}

static void k_bf16_f32(float *out, const uint16_t *w, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const uint32_t u = (uint32_t)w[i] << 16;
        memcpy(out + i, &u, sizeof u);
    }
}

static const char *const needs[] = { NULL };

const pk_kernels pk_kernels_ref = {
    .id = "ref",
    .name = "ref (scalar C)",
    .needs = needs,
    .quantize = k_quantize,
    .gemm_q8 = k_gemm_q8,
    .gemm_f32 = k_gemm_f32,
    .layernorm = k_layernorm,
    .softmax = k_softmax,
    .silu = k_silu,
    .gelu = k_gelu,
    .glu = k_glu,
    .dwconv = k_dwconv,
    .conv3x3s2 = k_conv3x3s2,
    .lstm = k_lstm,
    .stft = k_stft,
    .resample = k_resample,
    .dwconv2d = k_dwconv2d,
    .patchconv = k_patchconv,
    .chanscale = k_chanscale,
    .layernorm_div = k_layernorm_div,
    .gelu_tanh = k_gelu_tanh,
    .tanh = k_tanh,
    .rmsnorm = k_rmsnorm,
    .swish = k_swish,
    .gate = k_gate,
    .kda_step = k_kda_step,
    .bf16_f32 = k_bf16_f32,
};
