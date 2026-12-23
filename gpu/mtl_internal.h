/* Internal Metal 4 GPU context, buffer, kernel table, and model accelerator
 * declarations. Pure C header (Objective-C Metal objects held as opaque void*
 * handles owned via CFBridgingRetain/Release inside gpu/mtl_*.m).
 */
#ifndef PK_MTL_INTERNAL_H
#define PK_MTL_INTERNAL_H

#include "gpu.h"
#include "model.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

enum {
    PK_MTL_TIER_NONE      = 0,
    PK_MTL_TIER_1_W8_BF16 = 1
};

/* Apple10+ GPUs (M5/M6/A19+) have per-core hardware Neural Accelerators (NAX)
 * verified in gpu/CLIMB.md (1.9-5.4x faster than CPU SME2 from base M6 to M5
 * Ultra) and auto-adopt after a ~2 ms 64x64x64 numerical sanity check. */

typedef struct {
    void  *buf;  /* id<MTLBuffer> */
    void  *ptr;  /* cached host pointer ([buf contents]) for unified memory */
    size_t size;
} pk_mtl_buf;

typedef struct {
    int   ready;
    void *lib; /* id<MTLLibrary> */

    /* Core W8A16-BF16 GEMM / GEMV / cast */
    void *gemm_w8_bf16_128x64;
    void *gemm_w8_bf16_64x64;
    void *gemm_w8_bf16_64x32;
    void *gemm_w8_bf16_64x16;
    void *gemm_w8_bf16_32x16;
    void *gemm_w8_bf16_16x16;
    void *gemm_w8_bf16_splitk_16x16;
    void *gemm_w8_bf16_splitk_reduce;
    void *gemv_w8_bf16_t1;
    void *cast_f32_bf16;

    /* Shared encoder & diarizer ops */
    void *layernorm;
    void *conv3x3s2;
    void *conv_glu_dw;
    void *diar_ops;
    void *cohere_swiglu;
    void *cohere_qknorm_rope;
    void *cohere_qknorm_rope_bf;
    void *rope_qk;
    void *rope_qk_bf;
    void *rel_attn;
    void *rel_attn_nax_dk128;
    void *rope_attn;
    void *rope_attn_nax_dk64;
    void *cohere_attn;
    void *cohere_attn_nax_dk96;
    void *cohere_attn_nax_dk128;
    void *cohere_attn_nax_dk160;
    void *pk_stall;

    /* Cohere decoder kernels (Step 4) */
    void *co_dec_embed;
    void *co_dec_swiglu;
    void *co_dec_self_kv;
    void *co_dec_self_attn;
    void *co_dec_cross_kv;
    void *co_dec_cross_attn;
    void *co_dec_argmax;

    /* GigaAM Zapformer kernels (Step 5) */
    void *ga_fe_conv;
    void *ga_qkv_rope;
    void *ga_qkv_rope_bf;
    void *ga_attn;
    void *ga_attn_nax_dk64;
    void *ga_conv;
    void *ga_post;

    /* Qwen3-ASR / ForcedAligner kernels (Step 6) */
    void *qw_conv0_gelu;
    void *qw_im2col_copy;
    void *qw_enc_add_pos;
    void *qw_enc_attn;
    void *qw_enc_attn_nax_dk64;
    void *qw_embed_prompt;
    void *qw_prefill_kv_store;
    void *qw_prefill_kv_store_bf;
    void *qw_prefill_attn;
    void *qw_prefill_attn_nax_dk128;
    void *qw_dec_self_kv_store;
    void *qw_dec_self_attn;
    void *qw_dec_self_attn_reduce;
    void *qw_gather_rows;
    void *qw_argmax_strided;
} pk_mtl_psos;

typedef struct pk_mtl_ctx {
    void       *dev;   /* id<MTLDevice> */
    void       *queue; /* id<MTLCommandQueue> */
    pk_mtl_buf  stall_sink;

    int         has_apple10;
    int         has_apple11;
    int         has_metal4;
    int         tier;
    int         pinned_tier;
    uint32_t    split_target_tgs;
    uint64_t    max_working_set;
    _Atomic int lost;

    pk_mtl_psos pso;
    pk_gpu_info info;
    struct pk_mtl_ctx *retired_next;
} pk_mtl_ctx;

/* Probe & lifecycle */
int         pk_mtl_probe(pk_gpu_info *out);
pk_mtl_ctx *pk_mtl_acquire(int force, pk_gpu_info *info_out);
int         pk_mtl_context_info(const pk_mtl_ctx *c, const pk_gpu_info *info, pk_gpu_info *out);
void        pk_mtl_mark_lost(pk_mtl_ctx *c, const char *why);

/* Memory & weight unpack helpers */
typedef struct {
    int8_t       *dst;
    const int8_t *src;
    uint32_t      R;
    uint32_t      K;
} pk_mtl_unpack_item;

uint64_t    pk_mtl_avail_bytes(pk_mtl_ctx *c);
int         pk_mtl_buf_alloc(pk_mtl_ctx *c, pk_mtl_buf *b, size_t size);
void        pk_mtl_buf_free(pk_mtl_ctx *c, pk_mtl_buf *b);
void        pk_mtl_unpack_q8(int8_t *dst_rm, const int8_t *src_pk, uint32_t R, uint32_t K);
void        pk_mtl_unpack_q8_many(const pk_mtl_unpack_item *items, uint32_t n_items);

/* Command buffer helpers (void* cb = __bridge id<MTLCommandBuffer>, enc = __bridge id<MTLComputeCommandEncoder>) */
void       *pk_mtl_cb_begin(pk_mtl_ctx *c);
int         pk_mtl_cb_commit_wait(pk_mtl_ctx *c, void *cb_retained);
void        pk_mtl_cb_discard(void *cb_retained);

/* GEMM dispatch helper onto an active MTLComputeCommandEncoder */
void        pk_mtl_encode_gemm(pk_mtl_ctx *c, void *enc_bridge,
                               const pk_mtl_buf *W, const pk_mtl_buf *F,
                               const pk_mtl_buf *A_bf, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                               uint32_t R, uint32_t K, uint32_t T, uint32_t os,
                               uint64_t w_byte_off, uint32_t ws_off, uint32_t bias_off, uint32_t flags);

/* Decode GEMM dispatcher with deterministic Split-K when small R / large K
 * under-fills GPU cores (Part is a per-instance scratch buffer, e.g. 4 MB). */
void        pk_mtl_encode_gemm_splitk(pk_mtl_ctx *c, void *enc_bridge,
                                      const pk_mtl_buf *W, const pk_mtl_buf *F,
                                      const pk_mtl_buf *A_bf, const pk_mtl_buf *OutF, const pk_mtl_buf *OutBF,
                                      const pk_mtl_buf *Part,
                                      uint32_t R, uint32_t K, uint32_t T, uint32_t os,
                                      uint64_t w_byte_off, uint32_t ws_off, uint32_t bias_off, uint32_t flags);

void        pk_mtl_encode_cast_bf16(pk_mtl_ctx *c, void *enc_bridge,
                                    const pk_mtl_buf *X, const pk_mtl_buf *OutBF,
                                    uint32_t N, uint32_t act);

/* Synchronous single-kernel launch helper (for tests/mtlcheck.c) */
int         pk_mtl_run_kernel(pk_mtl_ctx *c, void *pso,
                              const pk_mtl_buf *const *bufs, const size_t *offsets, uint32_t n_bufs,
                              const void *args, size_t args_len,
                              uint32_t gx, uint32_t gy, uint32_t gz,
                              uint32_t tx, uint32_t ty, uint32_t tz);

/* Release cached weights across all Metal model accelerators */
void        pk_mtl_model_release(const pk_model *m);
void        pk_mtl_parakeet_release(const pk_model *m);
void        pk_mtl_diar_release(const pk_model *m);
void        pk_mtl_cohere_release(const pk_model *m);
void        pk_mtl_gigaam_release(const pk_model *m);
void        pk_mtl_qwen_release(const pk_model *m);

/* Parakeet TDT / Haas TDT FastConformer encoder */
typedef struct pk_mtl_asr pk_mtl_asr;
pk_mtl_asr *pk_mtl_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void        pk_mtl_asr_free(pk_mtl_asr *g);
int         pk_mtl_asr_info(const pk_mtl_asr *g, pk_gpu_info *out);
uint32_t    pk_mtl_asr_encode(pk_mtl_asr *g, const float *feat, uint32_t T0, float *x_out);
int         pk_mtl_asr_encode_batch(pk_mtl_asr *g, uint32_t B, const float *const *feats,
                                    const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs);

/* Nemotron-3 Diarization */
typedef struct pk_mtl_diar pk_mtl_diar;
pk_mtl_diar *pk_mtl_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void         pk_mtl_diar_free(pk_mtl_diar *g);
int          pk_mtl_diar_info(const pk_mtl_diar *g, pk_gpu_info *out);
int          pk_mtl_diar_step(pk_mtl_diar *g, const float *in, uint32_t T, float *prob_out);

/* Cohere Transcribe 2 encoder + GPU decoder */
typedef struct pk_mtl_cohere pk_mtl_cohere;
pk_mtl_cohere *pk_mtl_cohere_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void           pk_mtl_cohere_free(pk_mtl_cohere *g);
int            pk_mtl_cohere_info(const pk_mtl_cohere *g, pk_gpu_info *out);
int            pk_mtl_cohere_fast_cpu(const pk_mtl_cohere *g, int fast, int total);
uint32_t       pk_mtl_cohere_encode(pk_mtl_cohere *g, const float *feat, uint32_t T0,
                                    float *x_out, float *hc_out, float *hb_out);
int            pk_mtl_cohere_encode_batch(pk_mtl_cohere *g, uint32_t B, const float *const *feats,
                                          const uint32_t *T0s, float *const *x_outs,
                                          float *const *hc_outs, float *const *hb_outs,
                                          uint32_t *T3_outs);
int            pk_mtl_cohere_has_decoder(const pk_mtl_cohere *g);
int            pk_mtl_cohere_decode_setup(pk_mtl_cohere *g, uint32_t n_slots, uint32_t max_A);
int            pk_mtl_cohere_decode_admit(pk_mtl_cohere *g, uint32_t slot,
                                          const float *enc_x, uint32_t A,
                                          const uint32_t *prompt, uint32_t P,
                                          uint32_t *first_tok_out);
int            pk_mtl_cohere_decode_step(pk_mtl_cohere *g, uint32_t n_run,
                                         const uint32_t *slots, const uint32_t *in_toks,
                                         const uint32_t *pos, uint32_t *out_toks);

/* GigaAM Multilingual v2 Zapformer encoder */
typedef struct pk_mtl_gigaam pk_mtl_gigaam;
pk_mtl_gigaam *pk_mtl_gigaam_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void           pk_mtl_gigaam_free(pk_mtl_gigaam *g);
int            pk_mtl_gigaam_info(const pk_mtl_gigaam *g, pk_gpu_info *out);
uint32_t       pk_mtl_gigaam_encode(pk_mtl_gigaam *g, const float *feat, uint32_t T0,
                                    uint32_t lang_slot, float *x_out);
int            pk_mtl_gigaam_encode_batch(pk_mtl_gigaam *g, uint32_t B, const float *const *feats,
                                          const uint32_t *T0s, uint32_t lang_slot,
                                          float *const *x_outs, uint32_t *T2_outs);

/* Qwen3-ASR / ForcedAligner */
typedef struct pk_mtl_qwen pk_mtl_qwen;
pk_mtl_qwen *pk_mtl_qwen_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void         pk_mtl_qwen_free(pk_mtl_qwen *g);
int          pk_mtl_qwen_info(const pk_mtl_qwen *g, pk_gpu_info *out);
int          pk_mtl_qwen_has_encoder(const pk_mtl_qwen *g);
int          pk_mtl_qwen_decode_setup(pk_mtl_qwen *g, uint32_t n_slots, uint32_t max_tokens);
int          pk_mtl_qwen_prefill(pk_mtl_qwen *g, uint32_t slot,
                                 const uint32_t *prompt, uint32_t P,
                                 const float *audio, uint32_t A,
                                 uint32_t *first_tok_out);
int          pk_mtl_qwen_encode_prefill(pk_mtl_qwen *g, uint32_t slot,
                                        const float *mel, uint32_t T, uint32_t C,
                                        const uint32_t *prompt, uint32_t P,
                                        uint32_t *first_tok_out, double *enc_sec_out);
int          pk_mtl_qwen_decode_step(pk_mtl_qwen *g, uint32_t n_run,
                                     const uint32_t *slots, const uint32_t *in_toks,
                                     const uint32_t *pos, uint32_t *out_toks);
int          pk_mtl_qwen_align_pass(pk_mtl_qwen *g,
                                    const uint32_t *prompt, uint32_t P,
                                    const float *audio, uint32_t A,
                                    const uint32_t *ts_pos, uint32_t n_ts,
                                    uint32_t *pred_out);
int          pk_mtl_qwen_encode_align(pk_mtl_qwen *g,
                                      const float *mel, uint32_t T, uint32_t C,
                                      const uint32_t *prompt, uint32_t P,
                                      const uint32_t *ts_pos, uint32_t n_ts,
                                      uint32_t *pred_out, double *enc_sec_out);

#endif /* PK_MTL_INTERNAL_H */
