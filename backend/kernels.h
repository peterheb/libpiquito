/* The backend seam: every operation on the weights, and the elementwise
 * ones whose cost is an exponential. A build holds every backend its
 * compiler can make for the machine's family - neon-sme, neon-sve,
 * neon-i8mm, neon-dp and neon on AArch64; avx2-vnni, avx512-vnni and avx2
 * on x86-64 - and ref,
 * and the first of them whose instructions the CPU has, and whose probe if
 * it has one says it is worth them, is the one that runs
 * (backend/kernels.c): one binary for a family, whatever its CPU.
 *
 * backend/ref/ implements these in plain C and is the definition of
 * correct. Every other backend computes the same bits, not merely close
 * ones, which tests/kcheck holds them to on random data and the real
 * weights. That is what lets a transcript be the same on a Pi 3 and on a
 * desktop, at one thread and at twenty, and what lets `make check` compare
 * a transcript's bits rather than its words.
 *
 * Two shapes make the promise cheap. The int8 product's inner sums are
 * integers, which add up the same in any order, so a backend may take
 * them with whatever its CPU multiplies int8 with (SDOT, SMULL/SADALP,
 * VPMADDUBSW, VPDPBUSD) in whatever order; only the few float operations
 * per block are fixed. And every float sum is either one chain of fused
 * multiply-adds per output, with SIMD lanes over outputs (the lanes then run
 * the scalar chain exactly, whatever the vector width or tiling), or a
 * reduction in sixteen lanes combined in a fixed tree (PK_LANES below),
 * which a backend reproduces with four NEON vectors or two AVX ones.
 */
#ifndef PK_KERNELS_H
#define PK_KERNELS_H

#include <stddef.h>
#include <stdint.h>

/* ------------------------------------------------------- int8 products --
 *
 * The encoder's matrices are int8 (core/pkf.h, PK_Q8: per-row scales, in
 * panels of 16 rows and groups of 4 inputs) and so are the activations
 * they multiply, quantized per column in blocks of qb inputs, each block
 * with its own scale. qb is a whole row (one scale for the column) where the
 * activations allow it and 32 where they have outliers that a row's scale
 * would crush: AGENT_NOTES.md, "Why int8", has the measurement for each
 * matrix. */

typedef struct {
    int8_t   *q;            /* [T][n], column t at q + t * n */
    float    *d;            /* [T][n / qb], each block's scale */
    uint32_t  n, qb, T;
} pk_act;

/* Quantize T columns of n inputs (column t at x + t * xs) in blocks of qb,
 * qb dividing n:
 *
 *   amax = max |x| over the block
 *   d    = amax / 127                       (a float division)
 *   q    = rint(x * (127 / amax)), or 0 when amax is 0
 *
 * so q is in [-127, 127] (never -128: AVX2's sign trick, backend/avx2,
 * needs that) and x is about q * d. If arithmetic before this overflowed,
 * a block containing a NaN or infinity becomes q = 0, d = 0; no non-finite
 * value is narrowed to an integer. */
void pk_k_quantize(pk_act *a, const float *x, size_t xs);

/* out[t * os + r] for r < rows and every column t of a:
 *
 *   acc = 0
 *   for each block b of a, in order:
 *       s   = sum of w(r, k) * q(t, k) over the block's k    (an exact int32)
 *       acc = fmaf((float)s, d(t, b), acc)
 *   v = acc * ws[r]
 *   if bias: v = v + bias[r]
 *   out = add ? out + v : v
 *
 * w is the PK_Q8 matrix (rows a multiple of 16, a->n inputs, a multiple of
 * 32) and ws its scales; a call may take a run of whole panels, w, ws and
 * bias pointing at its first row. With add, out holds a residual stream
 * that the product is added to (a feed-forward's second matrix, the
 * attention's output, the convolution module's last). An integer sum is at
 * most 127^2 n, inside an int32 for n below 133,000; Parakeet's widest is
 * 4096. */
void pk_k_gemm_q8(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                  uint32_t rows, const pk_act *a, int add);

/* A backend may read a product's activations faster in an order of its own
 * than a column after another: neon-sme's SMOPA takes the same 4 inputs of
 * 16 columns as one vector. pk_k_packs says whether the backend in use has
 * such an order. Where it does, pk_k_act_pack writes a's columns [t0, t0 +
 * 16), those past its last as zeros, in it: 16 * a->n bytes at xp, and each
 * block's 16 scales, 16 * a->n / a->qb floats, at dp. And
 * pk_k_gemm_q8_packed is pk_k_gemm_q8, the same bits, given a's columns
 * that way as well: xp and dp hold them from a's first, a sixteen after
 * another, so that the product need not pack them itself in every call
 * (core/passes.c packs a product's once for all its items). a's blocks are
 * whole 32s for both. */
int pk_k_packs(void);
void pk_k_act_pack(int8_t *xp, float *dp, const pk_act *a, uint32_t t0);
void pk_k_gemm_q8_packed(float *out, size_t os, const int8_t *w, const float *ws,
                         const float *bias, uint32_t rows, const pk_act *a, int add,
                         const int8_t *xp, const float *dp);

/* The most blocks of activations a product may have (a->n / a->qb): a
 * backend may keep a value a block on its stack. 512 blocks of 32 is an
 * input of 16384, which core/model.c holds every matrix to. */
#define PK_MAX_BLOCKS 512

/* ------------------------------------------------------ float products --
 *
 * For t < T and r < rows:
 *
 *   acc = 0
 *   for k = 0 .. n-1:  acc = fmaf(W(k, r), x[t*xs + k], acc)
 *   v = acc + (bias ? bias[t*bs + r] : 0)
 *   out[t*os + r] = relu ? (v > 0 ? v : 0) : v
 *
 * with W(k, r) = w[((r / 16) * ld + k) * 16 + r % 16]: the matrix is k-major
 * in panels of 16 rows, ld k to a panel, and w points at the first k of the
 * run this call takes. rows is a multiple of 16. bs is 0 for one bias for
 * every column. out may be bias itself (os == bs); no other argument may
 * overlap out. This is vadito's matrix kernel, and Silero's VAD runs on it
 * as it does there; here it also takes the attention's products (core/
 * encoder.c lays its operands out as panels) and the decoder's. */
void pk_k_gemm_f32(float *out, size_t os, const float *w, uint32_t ld, uint32_t rows, uint32_t n,
                   const float *x, size_t xs, uint32_t T,
                   const float *bias, size_t bs, int relu);

/* ------------------------------------------------- reductions and rows --
 *
 * A float sum over a row is taken in PK_LANES lanes, element i into lane
 * i % 16 in order, and the lanes combined as acc[i] += acc[i + h] for h =
 * 8, 4, 2, 1, leaving the sum in acc[0]. */
#define PK_LANES 16

/* T rows of n (a multiple of 16), row t at x + t * xs, normalized into
 * out + t * os (which may be x):
 *
 *   mean = sum(x) / n
 *   var  = sum((x - mean)^2) / n
 *   r    = 1 / sqrtf(var + eps)
 *   out  = (x - mean) * r * w + b         (in that order, left to right)
 *
 * with both sums in the lanes above: torch's LayerNorm, to fp32 rounding. */
void pk_k_layernorm(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                    const float *w, const float *b, float eps);

/* A row of attention scores, scaled and softmaxed in place:
 *
 *   y   = x * scale
 *   m   = max(y)
 *   e   = pk_expf(y - m)
 *   x   = e * (1 / sum(e))                 the sum in the lanes above */
void pk_k_softmax(float *x, uint32_t n, float scale);

/* x[i] = x[i] * pk_sigmoidf(x[i]): SiLU, in place over n. */
void pk_k_silu(float *x, size_t n);

/* x[i] = x[i] * 0.5f * (1.0f + pk_erff(x[i] * PK_SQRT1_2F)), in that order:
 * GELU, torch's exact one as it writes it, in place over n. The diarizer's
 * feed-forward (core/diar.c). */
void pk_k_gelu(float *x, size_t n);

/* GLU over T rows: out[t*os + i] = a[i] * pk_sigmoidf(a[i + n]) for i < n,
 * with a = x + t * xs: the first half of each row gated by its second. */
void pk_k_glu(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n);

/* The convolution module's depthwise convolution over T rows of C
 * channels (row t of x at x + t*xs, of out at out + t*os; C a multiple of
 * 16), K taps centred, then its bias and SiLU:
 *
 *   acc = 0
 *   for j = 0 .. K-1 with 0 <= t + j - K/2 < T:
 *       acc = fmaf(w[c*K + j], x[(t + j - K/2)*xs + c], acc)
 *   v = acc + b[c]
 *   out[t*os + c] = v * pk_sigmoidf(v)
 *
 * the taps that would read padding skipped, the BatchNorm folded into w
 * and b by the converter. A call may take a block of the channels, x, out,
 * w and b each pointing at its first. out does not overlap x. */
void pk_k_dwconv(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t C,
                 const float *w, const float *b, uint32_t K);

/* The subsampling's 3x3 convolutions, stride 2, padding 1, over a
 * channel-last image of Ti rows by Fi columns: C channels (depthwise), or
 * one (depthwise 0, the first convolution, every output channel reading the
 * same input). Output rows [t0, t1) of the To = (Ti+1)/2 by Fo = (Fi+1)/2
 * result:
 *
 *   acc = 0
 *   for di, dj in 0..2 (di outer), taps inside the image only:
 *       acc = fmaf(w[c*9 + 3*di + dj], in(2t+di-1, 2f+dj-1, c or 0), acc)
 *   out = relu ? max(acc + b[c], 0) : acc + b[c]
 *
 * `in` holds the image from row r0 on (the subsampling runs a block of
 * rows at a time, core/encoder.c), every row a tap inside the image needs;
 * `out` is output row t0. C is a multiple of 16. */
void pk_k_conv3x3s2(float *out, const float *in, uint32_t r0, uint32_t Ti, uint32_t Fi,
                    uint32_t C, int depthwise, const float *w, const float *b, int relu,
                    uint32_t t0, uint32_t t1);

/* One LSTM step for H units (H a multiple of 16), gates in PyTorch's order:
 * g[0, H) input, [H, 2H) forget, [2H, 3H) candidate, [3H, 4H) output.
 *
 *   c[j] = sigmoid(g[H+j]) * c[j] + sigmoid(g[j]) * tanh(g[2H+j])
 *   h[j] = sigmoid(g[3H+j]) * tanh(c[j])
 *
 * with core/vmath.h's sigmoid and tanh, each product rounded on its own and
 * then summed (vadito's cell, which Silero's VAD and Parakeet's
 * prediction network both run). */
void pk_k_lstm(float *h, float *c, const float *g, uint32_t H);

/* --------------------------------------------------------------- STFT --
 *
 * What the STFT kernel needs of a model's FFT: n points, the analysis
 * window (n of them, zero where a shorter window was padded), the twiddles
 * cos and sin of 2 pi k / n for k < n/2, and the bit reversal of the n/2
 * complex points the real FFT packs them as. */
typedef struct {
    uint32_t n;
    const float *window, *fcos, *fsin;
    const uint16_t *rev;
} pk_fft;

/* Floats of scratch pk_k_stft may use at n points: two arrays of n/2
 * complex points, eight lanes wide, 64-byte aligned (a backend may address
 * it as vectors). */
#define PK_K_STFT_SCRATCH(n) (8 * (size_t)(n))

/* The power spectrum: window w is the n samples at x[w], times the window,
 * and its n/2 + 1 values re^2 + im^2 go to out + w * os. backend/ref has
 * the FFT, every operation in its order; a backend runs a window in each
 * lane. (Silero's VAD takes the square root, as vadito's kernel did inside:
 * the same bits, since sqrt(x * x) is |x| in IEEE arithmetic.) */
void pk_k_stft(float *out, size_t os, const float *const *x, uint32_t count,
               const pk_fft *f, float *scratch);

/* --------------------------------------------------------- resampling --
 *
 * torchaudio's sinc resampler (core/resample.c), with the rates reduced by
 * their gcd to orig in and nw out: the outputs come in blocks of nw, one
 * for each phase j, and block b's input starts b * orig samples into x.
 * Phase j is len[j] taps at k + at[j], over the input from its first[j]th
 * sample:
 *
 *   acc = 0
 *   for m = 0 .. len[j]-1:  acc = fmaf(k[at[j] + m], x[b*orig + first[j] + m], acc)
 *   y[b*nw + j] = acc
 *
 * for blocks b < nb. A backend runs a block in each lane, at the same phase
 * across the lanes, so that each lane runs the chain exactly. */
void pk_k_resample(float *y, const float *x, uint32_t nb, uint32_t orig, uint32_t nw, const float *k,
                   const size_t *at, const uint32_t *first, const uint32_t *len);

/* ------------------------------------------------- the speaker embedder --
 *
 * ReDimNet2's operations besides its matrix products, which are
 * pk_k_gemm_f32's (core/embed.c). Its activations are channel-last: an
 * image of T rows (frames) by F columns (bands) of C channels is
 * x[(t * F + f) * C + c], and a 1-D sequence the same with F = 1. Widths
 * are whatever the model's are (20 channels, 36, 9 taps), none a multiple
 * of anything.
 *
 * Each product here is rounded and then added, never fused: the model's
 * arithmetic is float32 and its parity is PyTorch's to fp32 rounding, not
 * to the bit, so nothing is gained by fmaf, and ref built for x86 without
 * -mfma would pay pk_fmaf_soft's dozen double operations a tap.
 *
 * These are new kernels, and a backend may leave any of them NULL in its
 * table: backend/kernels.c then runs ref's, whose bits it trivially has. A
 * backend gives one its own only where it measures faster, to ref's bits
 * like every kernel (tests/kcheck). */

/* A depthwise convolution over a T x F image of C channels, a kt x kf
 * kernel (both odd) zero-padded to the image's size, rows [t0, t1) of out:
 *
 *   acc = 0
 *   for i < kf, j < kt (i outer), the taps inside the image:
 *       acc = acc + w[c*kf*kt + i*kt + j] * in(t + j - kt/2, f + i - kf/2)
 *   out[(t*F + f)*C + c] = b ? acc + b[c] : acc
 *
 * in(t, f) is channel c of x, or with depthwise 0 the one channel of an
 * image of one, x[t*F + f], that every output channel reads (the stem's).
 * w is PyTorch's [C][1][kf][kt] (frequency, then time). out does not
 * overlap x. */
void pk_k_dwconv2d(float *out, const float *x, uint32_t T, uint32_t F, uint32_t C, int depthwise,
                   const float *w, const float *b, uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1);

/* The strided convolution a stage begins with: an image of T kt rows by F
 * kf columns of Ci channels to T x F of Co, over patches of kt x kf that
 * meet without overlapping, each output channel o reading input channel
 * o / (Co / Ci) alone (groups of one input channel), rows [t0, t1):
 *
 *   acc = 0
 *   for i < kf, j < kt (i outer):
 *       acc = acc + w[o*kf*kt + i*kt + j] * x[((t*kt + j)*F*kf + f*kf + i)*Ci + o / (Co/Ci)]
 *   out[(t*F + f)*Co + o] = acc + b[o]
 *
 * Co is a multiple of Ci. */
void pk_k_patchconv(float *out, const float *x, uint32_t F, uint32_t Ci, uint32_t Co, const float *w,
                    const float *b, uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1);

/* A scale and a shift for each of C channels over P positions:
 *
 *   v = x[p*C + c] * a[c]
 *   if b:   v = v + b[c]
 *   if add: v = out[p*C + c] + v
 *   out[p*C + c] = v
 *
 * a BatchNorm at inference (a and b its affine, torch's alpha and beta)
 * and, with add, a stage's mix of the outputs before it. out may be x. */
void pk_k_chanscale(float *out, const float *x, size_t P, uint32_t C, const float *a, const float *b,
                    int add);

/* A layer norm of T rows of any width n, row t at x + t * xs, into out + t
 * * os (which may be x), as ReDimNet2's own LayerNorm divides:
 *
 *   mean = sum(x) / n
 *   var  = sum((x - mean)^2) / n
 *   out  = (x - mean) / sqrtf(var + eps) * w + b    (left to right)
 *
 * both sums in PK_LANES lanes, as pk_k_layernorm's, the elements past the
 * last whole sixteen in the lanes they fall in. */
void pk_k_layernorm_div(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                        const float *w, const float *b, float eps);

/* Transformers' gelu_new, tanh's GELU, in place over n, in torch's order:
 *   x = (0.5f * x) * (1.0f + pk_tanhf(s * (x + 0.044715f * (x * x * x))))
 * with s = sqrt(2 / pi) rounded to float, as torch takes Python's double. */
void pk_k_gelu_tanh(float *x, size_t n);

/* x[i] = pk_tanhf(x[i]), in place over n: the attentive pooling's */
void pk_k_tanh(float *x, size_t n);

/* GigaAM's swish (core/gigaam.c's SwishL and SwishR), in place over n with
 * its four constants p:
 *
 *   u = p[0] * x + p[1]
 *   x = u * pk_sigmoidf(u) + p[2] * x + p[3]        (left to right)
 *
 * each operation rounded on its own. In core/ on x86, built without the
 * FMA instruction, each of a sigmoid's eight fmaf was pk_fmaf_soft; here it
 * is the instruction, eight or sixteen lanes at a time: GigaAM's CPU 26.0x
 * to 43.7x on a 12900HK and 12.1x to 28.4x on a Surface Pro 8, 8.1x to
 * 9.2x on a Pi 5 (docs/GIGAAM.md, "The swishes and gates in the kernels"). */
void pk_k_swish(float *x, size_t n, const float *p);

/* out[i] = a[i] * pk_sigmoidf(g[i]) over n: a sigmoid gate, GigaAM's on
 * its values, its attention's output and its convolution module. out may
 * be a; it does not overlap g otherwise. */
void pk_k_gate(float *out, const float *a, const float *g, size_t n);

/* T rows of n (a multiple of 16), row t at x + t * xs, RMS-normalized into
 * out + t * os (which may be x):
 *
 *   ms  = sum(x^2) / n                   (the sum in PK_LANES lanes, unfused)
 *   r   = 1 / sqrtf(ms + eps)
 *   out = x * r * w                      (left to right) */
void pk_k_rmsnorm(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                  const float *w, float eps);

/* One recurrent step of a Kimi Delta Attention (KDA) prediction layer
 * ("haas-tdt", core/decoder.c), after its linear projections:
 *
 *   1. ShortConv + SiLU over C = H * (2 * kh + vh) channels (q, k, v):
 *        cs[0..W-2] = cs[1..W-1]; cs[W-1] = qkv_in[c]
 *        acc = sum_{w=0..W-1} fmaf(cs[w], conv_w[c*W + w], acc)
 *        qkv[c] = acc * pk_sigmoidf(acc)
 *   2. Per head h < H (kh a multiple of 16, vh a multiple of 32 <= 256):
 *        q = (q * (1 / sqrtf(sum16(q^2) + 1e-6f))) * (1 / sqrtf(kh))
 *        k = k * (1 / sqrtf(sum16(k^2) + 1e-6f))
 *        beta = pk_sigmoidf(b_raw[h])
 *        for i = 0 .. kh-1:
 *            dec = pk_expf(-a[h] * pk_softplusf(g_raw[h*kh + i] + dt_bias[h*kh + i]))
 *            S[i, j] *= dec;  ks[j] = fmaf(k[i], S[i, j], ks[j])
 *        delta[j] = (v[j] - ks[j]) * beta
 *        for i = 0 .. kh-1:
 *            S[i, j] = fmaf(k[i], delta[j], S[i, j])
 *            oh[j]   = fmaf(q[i], S[i, j], oh[j])
 *        ro = 1 / sqrtf(sum16(oh^2) / vh + 1e-5f)
 *        out[h*vh + j] = ((oh[j] * ro) * o_norm[j]) * pk_sigmoidf(gate[h*vh + j])
 *
 * qkv is C floats of caller scratch. All three squared-norm sums use
 * PK_LANES (16-lane unfused v * v, combined by h = 8, 4, 2, 1). */
void pk_k_kda_step(float *out, float *conv_state, float *S, float *qkv,
                   const float *qkv_in, const float *g_raw, const float *gate, const float *b_raw,
                   const float *conv_w, const float *a, const float *dt_bias, const float *o_norm,
                   uint32_t H, uint32_t kh, uint32_t vh, uint32_t W);

/* ------------------------------------------------------------ widening --
 *
 * n bfloat16 values made float32: out[i] is the float whose bits are w[i]
 * << 16. A bfloat16 is a float32's top half, so this is exact, and a
 * product over the widened panel is the product over the float32 the
 * checkpoint's bfloat16 was (core/pkf.h, PK_BF16: Cohere's CTC head).
 * ref's alone: a shift does not want a backend's own. */
void pk_k_bf16_f32(float *out, const uint16_t *w, size_t n);

/* ------------------------------------------------------------ backends --
 *
 * Every function above is a call through the table of the backend in use.
 * A backend's file defines its kernels as its own and exports the table:
 * pk_kernels_ref, pk_kernels_neon, _neon_dp, _neon_sve, _neon_i8mm and
 * _neon_sme (backend/neon, without PK_NEON_DOTPROD, with it, and with
 * PK_NEON_SVE, PK_NEON_I8MM or PK_NEON_SME as well),
 * pk_kernels_avx2, _avx2_vnni, _avx512_vnni and _amx_int8 (backend/avx2,
 * without PK_AVX_VNNI, and with it in AVX-VNNI's encoding, AVX512-VNNI's,
 * or AVX512-VNNI's with AMX), each compiled with its own instruction set,
 * the rest of the tree with the family's baseline. */
typedef struct {
    const char *id;                 /* "avx2-vnni", as PIQUITO_KERNELS names it */
    const char *name;               /* and what it is built for, for `piquito-c bench` */
    const char *const *needs;       /* the CPU features its code uses, NULL-ended:
                                       "avx2", "fma", "avxvnni", "avx512vnni",
                                       "avx512vl", "asimddp" (ARMv8.2's dot product),
                                       "i8mm" (its matrix product, SMMLA), "sve",
                                       "svei8mm" (SVE's SMMLA), "sme2" (SME2 at
                                       a streaming vector of 512 bits) */
    int competes;                   /* nonzero for one that may be slower than the
                                       next on some cores, what the needs cannot
                                       say: taken only where its gemm_q8 measures
                                       the faster on the fastest cores
                                       (backend/kernels.c; neon-i8mm's SMMLA,
                                       neon-dp-a76's tile, neon-sme's SMOPA on
                                       a unit its cluster shares) */
    void (*quantize)(pk_act *a, const float *x, size_t xs);
    void (*gemm_q8)(float *out, size_t os, const int8_t *w, const float *ws, const float *bias,
                    uint32_t rows, const pk_act *a, int add);
    /* the two below NULL in a backend with no packed order */
    void (*act_pack)(int8_t *xp, float *dp, const pk_act *a, uint32_t t0);
    void (*gemm_q8_packed)(float *out, size_t os, const int8_t *w, const float *ws,
                           const float *bias, uint32_t rows, const pk_act *a, int add,
                           const int8_t *xp, const float *dp);
    void (*gemm_f32)(float *out, size_t os, const float *w, uint32_t ld, uint32_t rows,
                     uint32_t n, const float *x, size_t xs, uint32_t T,
                     const float *bias, size_t bs, int relu);
    void (*layernorm)(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                      const float *w, const float *b, float eps);
    void (*softmax)(float *x, uint32_t n, float scale);
    void (*silu)(float *x, size_t n);
    void (*gelu)(float *x, size_t n);
    void (*glu)(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n);
    void (*dwconv)(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t C,
                   const float *w, const float *b, uint32_t K);
    void (*conv3x3s2)(float *out, const float *in, uint32_t r0, uint32_t Ti, uint32_t Fi,
                      uint32_t C, int depthwise, const float *w, const float *b, int relu,
                      uint32_t t0, uint32_t t1);
    void (*lstm)(float *h, float *c, const float *g, uint32_t H);
    void (*stft)(float *out, size_t os, const float *const *x, uint32_t count,
                 const pk_fft *f, float *scratch);
    void (*resample)(float *y, const float *x, uint32_t nb, uint32_t orig, uint32_t nw, const float *k,
                     const size_t *at, const uint32_t *first, const uint32_t *len);
    /* the speaker embedder's, NULL for ref's (above) */
    void (*dwconv2d)(float *out, const float *x, uint32_t T, uint32_t F, uint32_t C, int depthwise,
                     const float *w, const float *b, uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1);
    void (*patchconv)(float *out, const float *x, uint32_t F, uint32_t Ci, uint32_t Co, const float *w,
                      const float *b, uint32_t kt, uint32_t kf, uint32_t t0, uint32_t t1);
    void (*chanscale)(float *out, const float *x, size_t P, uint32_t C, const float *a, const float *b,
                      int add);
    void (*layernorm_div)(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                          const float *w, const float *b, float eps);
    void (*gelu_tanh)(float *x, size_t n);
    void (*tanh)(float *x, size_t n);
    void (*rmsnorm)(float *out, size_t os, const float *x, size_t xs, uint32_t T, uint32_t n,
                    const float *w, float eps);
    void (*swish)(float *x, size_t n, const float *p);
    void (*gate)(float *out, const float *a, const float *g, size_t n);
    void (*kda_step)(float *out, float *conv_state, float *S, float *qkv,
                     const float *qkv_in, const float *g_raw, const float *gate, const float *b_raw,
                     const float *conv_w, const float *a, const float *dt_bias, const float *o_norm,
                     uint32_t H, uint32_t kh, uint32_t vh, uint32_t W);
    void (*bf16_f32)(float *out, const uint16_t *w, size_t n);   /* ref's alone */
} pk_kernels;

extern const pk_kernels pk_kernels_ref, pk_kernels_neon, pk_kernels_neon_dp, pk_kernels_neon_sve,
                        pk_kernels_neon_i8mm, pk_kernels_neon_dp_a76, pk_kernels_neon_sme,
                        pk_kernels_avx2, pk_kernels_avx2_vnni, pk_kernels_avx512_vnni, pk_kernels_amx_int8;

/* This build's backends, the fastest first and ref last, NULL-ended. */
extern const pk_kernels *const pk_kernels_built[];

/* The backend that runs, chosen on the first call and kept: the first of
 * pk_kernels_built whose needs this CPU meets, or where that one competes,
 * the fastest of it and the competitors after it, if 3% the faster than
 * the first that does not, timed on the fastest cores the process may use.
 * Or the one the environment's PIQUITO_KERNELS names (to compare them; not
 * a setting anyone should need). NULL, with the reason in why, when
 * PIQUITO_KERNELS names one the build lacks or the CPU cannot run. */
const pk_kernels *pk_kernels_pick(char *why, size_t whylen);

/* The name of the backend in use, for `piquito-c bench`. */
const char *pk_k_name(void);

/* What the pick timed, for `piquito-c info`, into out: each competitor's
 * time over the base's, on how many cores, and how long the timing took
 * ("neon-dp-a76 0.912 of neon-dp's time on 4 cores at once, timed in 4.6
 * ms"); 0 where nothing competed, 1 otherwise. */
int pk_k_picks(char *out, size_t len);

#endif /* PK_KERNELS_H */
