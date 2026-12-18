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
long         pk_gigaam_decode_enc(pk_gigaam *g, const float *enc, uint32_t T, const pk_ftok **toks);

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
