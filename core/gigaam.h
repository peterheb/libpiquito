/* GigaAM Multilingual v2's working memory and forward pass.
 * Internal: the public interface is pk_asr in piquito.h, and docs/GIGAAM.md
 * says what was measured.
 */
#ifndef PK_GIGAAM_H
#define PK_GIGAAM_H

#include "model.h"
#include "passes.h"
#include "pool.h"

typedef struct pk_gigaam pk_gigaam;

typedef struct {
    double mel, frontend, stack[PK_GA_MAX_STACKS], fusion, decoder;
    double npu;          /* the Neural Engine's calls (pk_gigaam_set_ane) */
    size_t frames, tokens;
} pk_gigaam_times;

int         pk_model_gigaam(const pk_model *m);
int         pk_gigaam_lang_slot(const pk_model *m, const char *lang);
pk_gigaam  *pk_gigaam_new(const pk_model *m, int threads);
void        pk_gigaam_free(pk_gigaam *g);
int         pk_gigaam_threads(const pk_gigaam *g);
pk_pool    *pk_gigaam_pool(const pk_gigaam *g);
void        pk_gigaam_set_fast_mode(pk_gigaam *g, int on);
void        pk_gigaam_set_wide(pk_gigaam *g, int wide);
void        pk_gigaam_set_tune(pk_gigaam *g, int tune);
int         pk_gigaam_get_wide(const pk_gigaam *g);
int         pk_gigaam_get_tune(const pk_gigaam *g);
int         pk_gigaam_set_language(pk_gigaam *g, const char *lang);
uint32_t    pk_gigaam_get_lang_slot(const pk_gigaam *g);
void        pk_gigaam_times_get(const pk_gigaam *g, pk_gigaam_times *out);

size_t       pk_gigaam_mel_frames(const pk_model *m, size_t n);
uint32_t     pk_gigaam_enc_frames(uint32_t T0);
long         pk_gigaam_mel(pk_gigaam *g, const float *x, size_t n, float *out);
const float *pk_gigaam_feat_ptr(const pk_gigaam *g);
long         pk_gigaam_encode_cpu(pk_gigaam *g, const float *feat, uint32_t T0, float *x_out);
/* feat's encoder frames into x_out [T2][d_model]: the Neural Engine's or
 * the Hexagon NPU's where g has its encoder and it takes T0 frames, else
 * the CPU's */
long         pk_gigaam_encode(pk_gigaam *g, const float *feat, uint32_t T0, float *x_out);
long         pk_gigaam_decode_enc(pk_gigaam *g, const float *enc, uint32_t T, const pk_ftok **toks);

/* The length of the language input a Neural Engine's encoder of m takes
 * (npu/ane.h, pk_ane_cond_len): its FiLM layers' gamma and beta and its
 * late fusion's bias; 0 for a model without languages */
uint32_t    pk_gigaam_cond_len(const pk_model *m);
#ifdef PK_QNN
struct pk_qnn;
/* The encoder on the Hexagon NPU (npu/qnn.c's GigaAM graph), as
 * pk_gigaam_set_ane's: every encode after this tries it first. 0, or -1
 * if its language input is not m's length or memory runs out. */
int         pk_gigaam_set_qnn(pk_gigaam *g, struct pk_qnn *e);
#endif
#if defined(PK_ANE) || defined(PK_QNN)
/* The language input as the language last set makes it, for a call of
 * one's own (core/asr.c's calls in flight); NULL without an encoder */
const float *pk_gigaam_cond(const pk_gigaam *g);
#endif
#ifdef PK_ANE
struct pk_ane;
/* The encoder on the Neural Engine (tools/ane/gigaam_encoder.py's), or
 * NULL for the CPU's: every encode after this tries it first, falling back
 * to the CPU where it fails or the input is longer than it takes. The
 * caller keeps e alive. 0, or -1 if its language input is not m's length
 * or memory runs out, g then as it was. */
int         pk_gigaam_set_ane(pk_gigaam *g, struct pk_ane *e);
#endif

/* Run GigaAM Multilingual v2 on n 16 kHz samples: 64-bin HTK log-mel
 * features, causal Conv2d+ConvNeXt frontend (4x), 3-stage Zapformer encoder
 * with optional language FiLM + late fusion, and e2e RNN-T greedy search.
 * Returns emitted token count (in *toks, owned by g until next call), or -1
 * on out-of-memory or invalid length. */
long pk_gigaam_run(pk_gigaam *g, const float *x, size_t n, const pk_ftok **toks);

/* Teacher-forced RNN-T log-probability scoring against a reference (token,
 * frame) sequence from the float32 model: runs the encoder on x[0..n), then
 * replays the exact decision trace (blanks and emissions at each frame) that
 * produced ref[0..nref), summing log-probabilities in *sum and counting
 * argmax disagreements in *flips. Returns total decisions scored, or -1. */
long pk_gigaam_score(pk_gigaam *g, const float *x, size_t n, const pk_ftok *ref, size_t nref,
                     double *sum, size_t *flips);

#endif /* PK_GIGAAM_H */
