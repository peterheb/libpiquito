/* Internal CUDA Driver API context, device buffer, kernel table, and model
 * accelerator declarations.
 */
#ifndef PK_CU_INTERNAL_H
#define PK_CU_INTERNAL_H

#include "cu_min.h"
#include "gpu.h"
#include "pool.h"

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

/* One tier: int8 tensor-core GEMMs (mma.sync.m16n8k32) on sm_80 and later.
 * Older NVIDIA GPUs are left to Vulkan (cu_device.c, open_device_ctx). */
enum {
    PK_CU_TIER_NONE        = 0,
    PK_CU_TIER_1_Q8_MMA    = 1
};

enum {
    PK_CU_U_DIAR = 1,
    PK_CU_U_ASR  = 2
};

#define PK_CU_ADOPT_RATIO_DISCRETE     1.35
#define PK_CU_ADOPT_RATIO_UNIFIED_DIAR 1.50
#define PK_CU_ADOPT_RATIO_UNIFIED_ASR  1.50 /* sm_80+ Tensor Core unified GPUs */

typedef struct {
    CUdeviceptr ptr;
    size_t      size;
} pk_cu_buf;

typedef struct {
    int        ready;
    CUmodule   mod;

    CUfunction gemm_q8_mma_128x64;
    CUfunction gemm_q8_mma_64x32;
    CUfunction gemm_q8_mma_16x16_sk4;
    CUfunction rope_attn_tf32_dk64;
    CUfunction cohere_attn_tf32_dk96;
    CUfunction cohere_attn_tf32_dk128;
    CUfunction quant_q8;
    CUfunction layernorm;
    CUfunction conv3x3s2;
    CUfunction conv_glu_dw;
    CUfunction pos_emb;
    CUfunction diar_ops;
    CUfunction cohere_swiglu;
    CUfunction cohere_qknorm_rope;
    CUfunction rope_qk;
    CUfunction rel_attn;
    CUfunction rope_attn;
    CUfunction cohere_attn;
    CUfunction pk_stall;

    /* Cohere decoder kernels */
    CUfunction dec_embed_step;
    CUfunction dec_gemm_q8;
    CUfunction dec_gemm_q8_qkv;
    CUfunction dec_gemm_q8_pair;
    CUfunction dec_gemm_q8_mma;
    CUfunction dec_gemm_q8_qkv_mma;
    CUfunction dec_gemm_q8_pair_mma;
    CUfunction dec_self_kv_store;
    CUfunction dec_self_attn;
    CUfunction dec_cross_kv_pack;
    CUfunction dec_cross_attn_q8;
    CUfunction dec_argmax;

    /* Qwen3-ASR / ForcedAligner decoder kernels */
    CUfunction qw_embed_prompt;
    CUfunction qw_prefill_kv_store;
    CUfunction qw_dec_self_kv_store;
    CUfunction qw_prefill_attn_tf32_dk128;
    CUfunction qw_dec_self_attn_g2;
    CUfunction qw_dec_self_attn_reduce;
    CUfunction qw_gather_rows;
    CUfunction qw_argmax_strided;

    /* Qwen3-ASR / ForcedAligner audio encoder kernels */
    CUfunction qw_conv0_gelu_q8;
    CUfunction qw_im2col_copy_q8;
    CUfunction qw_im2col_q8;
    CUfunction qw_enc_add_pos;
    CUfunction qw_enc_attn_tf32_dk64;

    /* GigaAM Zapformer encoder kernels */
    CUfunction ga_fe_conv;
    CUfunction ga_rope_table;
    CUfunction ga_qkv_rope;
    CUfunction ga_attn;
    CUfunction ga_conv;
    CUfunction ga_post;
} pk_cu_funcs;

typedef struct pk_cu_ctx {
    void *lib;

    PFN_cuInit                      cuInit;
    PFN_cuDriverGetVersion          cuDriverGetVersion;
    PFN_cuDeviceGetCount            cuDeviceGetCount;
    PFN_cuDeviceGet                 cuDeviceGet;
    PFN_cuDeviceGetName             cuDeviceGetName;
    PFN_cuDeviceGetAttribute        cuDeviceGetAttribute;
    PFN_cuDeviceTotalMem_v2         cuDeviceTotalMem;

    PFN_cuCtxCreate_v2              cuCtxCreate;
    PFN_cuCtxDestroy_v2             cuCtxDestroy;
    PFN_cuCtxSetCurrent             cuCtxSetCurrent;
    PFN_cuCtxGetCurrent             cuCtxGetCurrent;
    PFN_cuCtxPopCurrent_v2          cuCtxPopCurrent;

    PFN_cuMemGetInfo_v2             cuMemGetInfo;
    PFN_cuMemAlloc_v2               cuMemAlloc;
    PFN_cuMemFree_v2                cuMemFree;
    PFN_cuMemAllocHost_v2           cuMemAllocHost;
    PFN_cuMemFreeHost               cuMemFreeHost;
    PFN_cuMemcpyHtoDAsync_v2        cuMemcpyHtoDAsync;
    PFN_cuMemcpyDtoHAsync_v2        cuMemcpyDtoHAsync;
    PFN_cuMemcpyDtoDAsync_v2        cuMemcpyDtoDAsync;
    PFN_cuMemsetD8Async             cuMemsetD8Async;
    PFN_cuMemsetD32Async            cuMemsetD32Async;

    PFN_cuModuleLoadData            cuModuleLoadData;
    PFN_cuModuleUnload              cuModuleUnload;
    PFN_cuModuleGetFunction         cuModuleGetFunction;
    PFN_cuLaunchKernel              cuLaunchKernel;

    PFN_cuStreamCreate              cuStreamCreate;
    PFN_cuStreamDestroy_v2          cuStreamDestroy;
    PFN_cuStreamQuery               cuStreamQuery;

    PFN_cuStreamBeginCapture_v2     cuStreamBeginCapture;
    PFN_cuStreamEndCapture          cuStreamEndCapture;
    PFN_cuGraphInstantiate_v2       cuGraphInstantiate;
    PFN_cuGraphInstantiateWithFlags cuGraphInstantiateWithFlags;
    PFN_cuGraphLaunch               cuGraphLaunch;
    PFN_cuGraphExecDestroy          cuGraphExecDestroy;
    PFN_cuGraphDestroy              cuGraphDestroy;

    CUdevice    dev;
    CUcontext   ctx;
    CUstream    xfer_stream;
    int         drv_ver;
    int         cc_major;
    int         cc_minor;
    int         sm_count;
    int         is_unified;
    int         unified_flags;
    size_t      vram_total;
    int         tier;
    int         pinned_tier;
    int         has_graphs;
    _Atomic int lost;

    pk_cu_funcs fn;
    pk_gpu_info info;
    struct pk_cu_ctx *retired_next;
} pk_cu_ctx;

/* Probe & context acquisition */
/* The process's CUDA verdict in *out; returns 1 where the GPU was lost and
 * the next open will try it again (cu_device.c, reopen_locked), so that the
 * dispatch does not hand the machine to Vulkan between a loss and a reopen. */
int        pk_cu_probe(pk_gpu_info *out);
pk_cu_ctx *pk_cu_acquire(int force, pk_gpu_info *info_out);
int        pk_cu_bind(pk_cu_ctx *c);
int        pk_cu_context_info(const pk_cu_ctx *c, const pk_gpu_info *info, pk_gpu_info *out);
void       pk_cu_mark_lost(pk_cu_ctx *c, const char *why);
/* Around each call into this backend from gpu/gpu.c: the caller's context
 * is current again after it (cu_device.c) */
void       pk_cu_enter(void);
void       pk_cu_leave(void);

/* Everything queued on st finished, within a bound; -1, the device lost,
 * where it did not (cu_device.c) */
int        pk_cu_stream_sync(pk_cu_ctx *c, CUstream st);

/* Memory helpers */
uint64_t   pk_cu_avail_bytes(pk_cu_ctx *c);
int        pk_cu_buf_alloc(pk_cu_ctx *c, pk_cu_buf *b, size_t size);
void       pk_cu_buf_free(pk_cu_ctx *c, pk_cu_buf *b);
int        pk_cu_upload(pk_cu_ctx *c, CUdeviceptr dst, const void *src, size_t size);
int        pk_cu_download(pk_cu_ctx *c, void *dst, CUdeviceptr src, size_t size);

/* Pinned staging helper for fast weight uploads from file-backed mmap */
typedef struct {
    void  *host;
    size_t cap;
} pk_cu_stager;
void       pk_cu_stager_init(pk_cu_ctx *c, pk_cu_stager *s, size_t cap);
int        pk_cu_stager_put(pk_cu_ctx *c, pk_cu_stager *s, CUdeviceptr dst, const void *src, size_t size);
void       pk_cu_stager_free(pk_cu_ctx *c, pk_cu_stager *s);

/* GEMM dispatch helper (chooses MMA 128x64, 64x32 or 16x16 split-K by shape) */
CUresult   pk_cu_launch_gemm(pk_cu_ctx *c, CUstream st, int tier,
                             CUdeviceptr W, CUdeviceptr F, CUdeviceptr Aq, CUdeviceptr Ad,
                             CUdeviceptr Out, uint32_t R, uint32_t K, uint32_t T, uint32_t os,
                             uint32_t w_off, uint32_t ws_off, uint32_t bias_off, uint32_t flags);

/* Release cached weights across all CUDA model accelerators */
void       pk_cu_model_release(const pk_model *m);
void       pk_cu_parakeet_release(const pk_model *m);
void       pk_cu_diar_release(const pk_model *m);
void       pk_cu_cohere_release(const pk_model *m);
void       pk_cu_qwen_release(const pk_model *m);
void       pk_cu_gigaam_release(const pk_model *m);

/* Parakeet Conformer encoder */
typedef struct pk_cu_asr pk_cu_asr;
pk_cu_asr *pk_cu_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void       pk_cu_asr_free(pk_cu_asr *g);
int        pk_cu_asr_info(const pk_cu_asr *g, pk_gpu_info *out);
uint32_t   pk_cu_asr_encode(pk_cu_asr *g, const float *feat, uint32_t T0, float *x_out);
int        pk_cu_asr_encode_batch(pk_cu_asr *g, uint32_t B, const float *const *feats,
                                  const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs);

/* Nemotron-3 Diarization */
typedef struct pk_cu_diar pk_cu_diar;
pk_cu_diar *pk_cu_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void        pk_cu_diar_free(pk_cu_diar *g);
int         pk_cu_diar_info(const pk_cu_diar *g, pk_gpu_info *out);
int         pk_cu_diar_step(pk_cu_diar *g, const float *in, uint32_t T, float *prob_out);

/* Cohere Transcribe 2 encoder + CUDA-Graphed decoder */
typedef struct pk_cu_cohere pk_cu_cohere;
pk_cu_cohere *pk_cu_cohere_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void          pk_cu_cohere_free(pk_cu_cohere *g);
int           pk_cu_cohere_info(const pk_cu_cohere *g, pk_gpu_info *out);
int           pk_cu_cohere_fast_cpu(const pk_cu_cohere *g, int fast, int total);
uint32_t      pk_cu_cohere_encode(pk_cu_cohere *g, const float *feat, uint32_t T0,
                                  float *x_out, float *hc_out, float *hb_out);
int           pk_cu_cohere_encode_batch(pk_cu_cohere *g, uint32_t B, const float *const *feats,
                                        const uint32_t *T0s, float *const *x_outs,
                                        float *const *hc_outs, float *const *hb_outs,
                                        uint32_t *T3_outs);

/* Cohere GPU decoder (Stage 2) */
int           pk_cu_cohere_has_decoder(const pk_cu_cohere *g);
int           pk_cu_cohere_decode_setup(pk_cu_cohere *g, uint32_t n_slots, uint32_t max_A);
int           pk_cu_cohere_decode_admit(pk_cu_cohere *g, uint32_t slot,
                                        const float *enc_x, uint32_t A,
                                        const uint32_t *prompt, uint32_t P,
                                        uint32_t *first_tok_out);
int           pk_cu_cohere_decode_step(pk_cu_cohere *g, uint32_t n_run,
                                       const uint32_t *slots, const uint32_t *in_toks,
                                       const uint32_t *pos, uint32_t *out_toks);

/* Qwen3-ASR / ForcedAligner CUDA encoder + decoder */
typedef struct pk_cu_qwen pk_cu_qwen;
pk_cu_qwen *pk_cu_qwen_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void        pk_cu_qwen_free(pk_cu_qwen *g);
int         pk_cu_qwen_info(const pk_cu_qwen *g, pk_gpu_info *out);
int         pk_cu_qwen_has_encoder(const pk_cu_qwen *g);
int         pk_cu_qwen_decode_setup(pk_cu_qwen *g, uint32_t n_slots, uint32_t max_tokens);
int         pk_cu_qwen_prefill(pk_cu_qwen *g, uint32_t slot,
                               const uint32_t *prompt, uint32_t P,
                               const float *audio, uint32_t A,
                               uint32_t *first_tok_out);
int         pk_cu_qwen_encode_prefill(pk_cu_qwen *g, uint32_t slot,
                                      const float *mel, uint32_t T, uint32_t C,
                                      const uint32_t *prompt, uint32_t P,
                                      uint32_t *first_tok_out, double *enc_sec_out);
int         pk_cu_qwen_decode_step(pk_cu_qwen *g, uint32_t n_run,
                                   const uint32_t *slots, const uint32_t *in_toks,
                                   const uint32_t *pos, uint32_t *out_toks);
int         pk_cu_qwen_align_pass(pk_cu_qwen *g,
                                  const uint32_t *prompt, uint32_t P,
                                  const float *audio, uint32_t A,
                                  const uint32_t *ts_pos, uint32_t n_ts,
                                  uint32_t *pred_out);
int         pk_cu_qwen_encode_align(pk_cu_qwen *g,
                                    const float *mel, uint32_t T, uint32_t C,
                                    const uint32_t *prompt, uint32_t P,
                                    const uint32_t *ts_pos, uint32_t n_ts,
                                    uint32_t *pred_out, double *enc_sec_out);

/* GigaAM Multilingual v2 Zapformer encoder */
typedef struct pk_cu_gigaam pk_cu_gigaam;
pk_cu_gigaam *pk_cu_gigaam_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void          pk_cu_gigaam_free(pk_cu_gigaam *g);
int           pk_cu_gigaam_info(const pk_cu_gigaam *g, pk_gpu_info *out);
uint32_t      pk_cu_gigaam_encode(pk_cu_gigaam *g, const float *feat, uint32_t T0,
                                  uint32_t lang_slot, float *x_out);
int           pk_cu_gigaam_encode_batch(pk_cu_gigaam *g, uint32_t B, const float *const *feats,
                                        const uint32_t *T0s, uint32_t lang_slot,
                                        float *const *x_outs, uint32_t *T2_outs);

#endif /* PK_CU_INTERNAL_H */
