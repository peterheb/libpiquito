/* Internal GPU accelerator facade for core/ (CUDA Driver API, Metal 4, and Vulkan).
 * core/ includes only this header and never depends on a specific GPU API.
 * When built without any GPU backend (e.g. CUDA=0 VULKAN=0 METAL=0), core/
 * still compiles cleanly against the stub implementations. */
#ifndef PK_GPU_H
#define PK_GPU_H

#include "piquito.h"

#include <stddef.h>
#include <stdint.h>

typedef struct pk_gpu_asr    pk_gpu_asr;
typedef struct pk_gpu_diar   pk_gpu_diar;
typedef struct pk_gpu_cohere pk_gpu_cohere;
typedef struct pk_gpu_qwen   pk_gpu_qwen;
typedef struct pk_gpu_gigaam pk_gpu_gigaam;

/* Machine-level probe (lazy, cached once per process). */
void   pk_gpu_probe(pk_gpu_info *out);
/* ASR-specific probe (lazy, cached once per process): checks CUDA, Metal, then
 * Vulkan for a GPU that auto-adopts transcribers, short-circuiting known slow
 * unified GPUs without device creation (pk_vk_asr_never). Returns 1 with *out
 * and available VRAM in *vram_out when an ASR GPU is active, 0 otherwise. */
int    pk_gpu_asr_probe(pk_gpu_info *out, uint64_t *vram_out);
/* Optional diagnostic note from the last probe (e.g., small UEFI UMA fallback);
 * returns bytes written (0 when there is no note). */
size_t pk_gpu_note(char *buf, size_t cap);

/* The CPU's int8 GEMM rate in GMAC/s, all cores, that the GPU backends'
 * probes race (gpu.c); 0 where it could not be measured. */
double pk_gpu_cpu_gmac(void);

/* GPU mode constants matching pk_asr_set_gpu / pk_diar_set_gpu:
 *   0 = off (force CPU), 1 = auto (default), 2 = force GPU if any exists. */
enum {
    PK_GPU_MODE_OFF   = 0,
    PK_GPU_MODE_AUTO  = 1,
    PK_GPU_MODE_FORCE = 2
};

/* A transcriber or a diarizer starts in PK_GPU_MODE_AUTO, and
 * pk_asr_set_gpu / pk_diar_set_gpu change it. PIQUITO_GPU=0 in the
 * environment refuses every open, whatever the mode (gpu.c). */

/* Drop any cached GPU weights owned by model m (called from pk_model_free). */
void pk_gpu_model_release(const pk_model *m);

/* Parakeet Conformer encoder on GPU (subsampling + all Conformer layers). */
#define PK_GPU_ASR_MAX_BATCH 4

pk_gpu_asr *pk_gpu_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void        pk_gpu_asr_free(pk_gpu_asr *g);
int         pk_gpu_asr_info(const pk_gpu_asr *g, pk_gpu_info *out);
/* feat[T0][n_mels] -> x_out[T3][d_model]. Returns T3 on success, 0 on
 * fallback (caller runs CPU encoder). */
uint32_t    pk_gpu_asr_encode(pk_gpu_asr *g, const float *feat, uint32_t T0, float *x_out);
/* Batched Conformer encoder over B (1..4) chunks in one GPU submit.
 * Returns 0 on success (filling T3_outs[0..B-1]), -1 on fallback. */
int         pk_gpu_asr_encode_batch(pk_gpu_asr *g, uint32_t B, const float *const *feats,
                                    const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs);

/* Nemotron-3 Diarization 31-layer RoPE Transformer + upsampler + head on GPU. */
pk_gpu_diar *pk_gpu_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void         pk_gpu_diar_free(pk_gpu_diar *g);
int          pk_gpu_diar_info(const pk_gpu_diar *g, pk_gpu_info *out);
/* in[T][D] (stacked cache + FIFO + chunk) -> prob_out[U*T][S].
 * Returns 0 on success, -1 on fallback (caller runs CPU diarizer). */
int          pk_gpu_diar_step(pk_gpu_diar *g, const float *in, uint32_t T, float *prob_out);

/* Cohere Transcribe 2 FastConformer encoder (+ optional GPU Transformer decoder). */
pk_gpu_cohere *pk_gpu_cohere_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void           pk_gpu_cohere_free(pk_gpu_cohere *g);
int            pk_gpu_cohere_info(const pk_gpu_cohere *g, pk_gpu_info *out);
/* Whether the fast cores alone win with one GPU chunk in flight. */
int            pk_gpu_cohere_fast_cpu(const pk_gpu_cohere *g, int fast, int total);
/* feat[T0][n_mels] -> x_out[T3][d_model], optional hc_out/hb_out[T3][d_model].
 * Returns T3 on success, 0 on fallback. */
uint32_t       pk_gpu_cohere_encode(pk_gpu_cohere *g, const float *feat, uint32_t T0,
                                    float *x_out, float *hc_out, float *hb_out);
/* Batched Cohere encoder over B (1..4) chunks. hc_outs/hb_outs may be NULL
 * (or individual entries NULL) when alignment taps are not needed.
 * Returns 0 on success (filling T3_outs[0..B-1]), -1 on fallback. */
int            pk_gpu_cohere_encode_batch(pk_gpu_cohere *g, uint32_t B, const float *const *feats,
                                          const uint32_t *T0s, float *const *x_outs,
                                          float *const *hc_outs, float *const *hb_outs,
                                          uint32_t *T3_outs);

/* Optional GPU-resident Cohere autoregressive decoder (CUDA). */
int            pk_gpu_cohere_has_decoder(const pk_gpu_cohere *g);
int            pk_gpu_cohere_decode_setup(pk_gpu_cohere *g, uint32_t n_slots, uint32_t max_A);
int            pk_gpu_cohere_decode_admit(pk_gpu_cohere *g, uint32_t slot,
                                          const float *enc_x, uint32_t A,
                                          const uint32_t *prompt, uint32_t P,
                                          uint32_t *first_tok_out);
int            pk_gpu_cohere_decode_step(pk_gpu_cohere *g, uint32_t n_run,
                                         const uint32_t *slots, const uint32_t *in_toks,
                                         const uint32_t *pos, uint32_t *out_toks);

/* Qwen3-ASR / Qwen3-ForcedAligner GPU encoder + decoder (CUDA). */
pk_gpu_qwen   *pk_gpu_qwen_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void           pk_gpu_qwen_free(pk_gpu_qwen *g);
int            pk_gpu_qwen_info(const pk_gpu_qwen *g, pk_gpu_info *out);
int            pk_gpu_qwen_has_encoder(const pk_gpu_qwen *g);
int            pk_gpu_qwen_decode_setup(pk_gpu_qwen *g, uint32_t n_slots, uint32_t max_tokens);
int            pk_gpu_qwen_prefill(pk_gpu_qwen *g, uint32_t slot,
                                   const uint32_t *prompt, uint32_t P,
                                   const float *audio, uint32_t A,
                                   uint32_t *first_tok_out);
int            pk_gpu_qwen_encode_prefill(pk_gpu_qwen *g, uint32_t slot,
                                          const float *mel, uint32_t T, uint32_t C,
                                          const uint32_t *prompt, uint32_t P,
                                          uint32_t *first_tok_out, double *enc_sec_out);
int            pk_gpu_qwen_decode_step(pk_gpu_qwen *g, uint32_t n_run,
                                       const uint32_t *slots, const uint32_t *in_toks,
                                       const uint32_t *pos, uint32_t *out_toks);
int            pk_gpu_qwen_align_pass(pk_gpu_qwen *g,
                                      const uint32_t *prompt, uint32_t P,
                                      const float *audio, uint32_t A,
                                      const uint32_t *ts_pos, uint32_t n_ts,
                                      uint32_t *pred_out);
int            pk_gpu_qwen_encode_align(pk_gpu_qwen *g,
                                        const float *mel, uint32_t T, uint32_t C,
                                        const uint32_t *prompt, uint32_t P,
                                        const uint32_t *ts_pos, uint32_t n_ts,
                                        uint32_t *pred_out, double *enc_sec_out);

/* GigaAM Multilingual v2 Zapformer encoder on GPU (frontend + stacks + fusion). */
#define PK_GPU_GIGAAM_MAX_BATCH 4

pk_gpu_gigaam *pk_gpu_gigaam_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void           pk_gpu_gigaam_free(pk_gpu_gigaam *g);
int            pk_gpu_gigaam_info(const pk_gpu_gigaam *g, pk_gpu_info *out);
/* feat[T0][n_mels] -> x_out[T2][d_model]. Returns T2 on success, 0 on fallback. */
uint32_t       pk_gpu_gigaam_encode(pk_gpu_gigaam *g, const float *feat, uint32_t T0,
                                    uint32_t lang_slot, float *x_out);
/* Batched Zapformer encoder over B (1..4) chunks with language slot `lang_slot`.
 * Returns 0 on success (filling T2_outs[0..B-1]), -1 on fallback. */
int            pk_gpu_gigaam_encode_batch(pk_gpu_gigaam *g, uint32_t B, const float *const *feats,
                                          const uint32_t *T0s, uint32_t lang_slot,
                                          float *const *x_outs, uint32_t *T2_outs);

#endif /* PK_GPU_H */
