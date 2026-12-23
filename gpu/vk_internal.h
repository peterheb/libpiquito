/* Internal Vulkan context, buffer, pipeline, and model weight declarations. */
#ifndef PK_VK_INTERNAL_H
#define PK_VK_INTERNAL_H

#include <stdatomic.h>
#include "gpu.h"
#include "pool.h"
#include "vk_min.h"

#include <stddef.h>
#include <stdint.h>

enum {
    PK_VK_TIER_NONE        = 0,
    PK_VK_TIER_1_W8A16     = 1, /* VK_KHR_cooperative_matrix f16x16x16 -> f32 */
    PK_VK_TIER_2_Q8_DOT4X8 = 2, /* dotPacked4x8EXT, native PK_Q8, exact qb=32 */
    PK_VK_TIER_3_W8A16     = 3  /* f16vec2 fallback (Vega 8, Vulkan 1.2) */
};

enum {
    PK_VK_PIPES_ASR    = 1,
    PK_VK_PIPES_DIAR   = 2,
    PK_VK_PIPES_COHERE = 4,
    PK_VK_PIPES_DEC    = 8,
    PK_VK_PIPES_QWEN   = 16,
    PK_VK_PIPES_GIGAAM = 32,
    PK_VK_PIPES_ALL    = 63
};

enum {
    PK_VK_U_DIAR      = 1,
    PK_VK_U_ASR       = 2,
    PK_VK_U_NEED_WMMA = 4, /* ASR auto-adoption requires verified INT8 WMMA */
    PK_VK_U_SCALAR    = 8  /* the verified tier 2 is scalar dot4x8: its
                            * matrix GEMM measured slower, so it is not taken */
};

#define PK_VK_ADOPT_RATIO_DISCRETE           1.35
#define PK_VK_ADOPT_RATIO_UNIFIED_DIAR       1.50
#define PK_VK_ADOPT_RATIO_UNIFIED_ASR_MAT    1.50 /* T1 coop_f16 or exact T2 WMMA (Vk 1.4+, >=1 GB UMA) */
#define PK_VK_ADOPT_RATIO_UNIFIED_ASR_SCALAR 2.80 /* exact scalar T2 dot4x8 (Vk 1.4+, >=1 GB UMA) */

typedef struct {
    VkBuffer       buf;
    VkDeviceMemory mem;
    VkDeviceSize   size;
    void          *mapped;     /* non-NULL if host-visible & permanently mapped */
    int            coherent;   /* 1 if HOST_COHERENT */
    int            host_cached;/* 1 if HOST_CACHED (fast CPU reads) */
    int            device_only;/* 1 if pure DEVICE_LOCAL (requires staging copy) */
} pk_vk_buf;

typedef struct { uint32_t rows, frames; } pk_vk_tile;

typedef struct {
    VkDescriptorSetLayout dsl;
    VkPipelineLayout      pl;
    VkPipeline            pipe;
    uint32_t              n_bindings;
    uint32_t              pc_size;
    pk_vk_tile            xe; /* rows and frames per invocation, zero for the usual grid */
} pk_vk_pipe;

/* Intel's tier 2 tile visits frames first to reuse the weights.
 * The probe, vkcheck and the three encoders must dispatch the same grid. */
typedef struct { uint32_t x, y; } pk_vk_grid;

static inline pk_vk_grid pk_vk_gemm_grid(const pk_vk_pipe *p, uint32_t R, uint32_t T) {
    if (p->xe.rows) {
        uint32_t rows = 64u * p->xe.rows, frames = p->xe.frames;
        return (pk_vk_grid){ (T + frames - 1) / frames, (R + rows - 1) / rows };
    }
    return (pk_vk_grid){ (R + 63u) / 64u, (T + 63u) / 64u };
}

/* Shared push constant layouts (must match gpu/shaders) */
typedef struct { uint32_t R, K, T, os, w_off, ws_off, bias_off, flags; } pk_vk_pc_gemm;
typedef struct { uint32_t T, D, w_off, b_off, mode; float eps; }         pk_vk_pc_ln;
typedef struct { uint32_t T, N, mode, flags; }                           pk_vk_pc_qcast;
typedef struct { uint32_t Ti, Fi, C, w_off, b_off, flags; }              pk_vk_pc_conv2d;
typedef struct { uint32_t T_stride, D, K, dw_off, dwb_off, mode, T0, T1, T2, T3; } pk_vk_pc_gludw;
typedef struct { uint32_t T, D, freq_off, unused; }                                 pk_vk_pc_pos;
typedef struct { uint32_t T_stride, D, H, dk, bu_off, bv_off; float scale; uint32_t T0, T1, T2, T3; } pk_vk_pc_relattn;
typedef struct { uint32_t T_stride, D, H, dk, bu_off, bv_off; float scale; uint32_t T0, T1, T2, T3, flags; } pk_vk_pc_relattn_wmma;
typedef struct { uint32_t T, D, H, dk; float scale; }                    pk_vk_pc_ropeattn;
typedef struct { uint32_t A, B, C, mode; }                               pk_vk_pc_diarop;
typedef struct { uint32_t T, N, mode; float f16_scale; }                 pk_vk_pc_swiglu;
typedef struct { uint32_t T_stride, D, H, dk, qn_off, kn_off; float eps; uint32_t T0, T1, T2, T3; } pk_vk_pc_co_qk;
typedef struct { uint32_t T_stride, D, H, dk; float scale; uint32_t T0, T1, T2, T3; }               pk_vk_pc_co_attn;
typedef struct { uint32_t T_stride, D, H, dk; float scale; uint32_t T0, T1, T2, T3, flags; }        pk_vk_pc_co_attn_wmma;
typedef struct { uint32_t Rq, Rk, Rv, K, T, wq, wsq, wk, wsk, wv, wsv; }                            pk_vk_pc_dec_qkv;
typedef struct { uint32_t R0, R1, K, T, w0, ws0, w1, ws1; }                                         pk_vk_pc_dec_pair;
typedef struct { uint32_t N, H, HD, pos0, emb_w_off, emb_ws_off, rope_off, flags; }                 pk_vk_pc_dec_embed;
typedef struct { uint32_t mode, N, stride, n_classes, out_off, aux; }                               pk_vk_pc_dec_util;
typedef struct { uint32_t mode, T, slot_arg, layer, dec_layers, QH, KH, max_tokens, pos0, qn_off, kn_off, flags; float eps; } pk_vk_pc_dec_kv;
typedef struct { uint32_t layer, dec_layers, QH, KH, max_tokens, n_splits, flags; float scale; }    pk_vk_pc_dec_attn;
typedef struct { uint32_t QH, n_splits; }                                                           pk_vk_pc_dec_red;
typedef struct { uint32_t T, QH, KH; float scale; }                                                 pk_vk_pc_pf_attn;
typedef struct { uint32_t mode, B, Ti, Fi, C, in_off, w_off, b_off; }                               pk_vk_pc_qw_enc_ops;
typedef struct { uint32_t A, D, W; float scale; }                                                   pk_vk_pc_qw_enc_attn;
typedef struct { uint32_t Ti, Fi, To, Fo, Cin, Cout, w_off, b_off, mode; }                           pk_vk_pc_ga_fe;
typedef struct { uint32_t T_stride, D, H, dk, T0, T1, T2, T3; }                                      pk_vk_pc_ga_qkv;
typedef struct { uint32_t T_stride, D, H, dk; float scale; uint32_t T0, T1, T2, T3; }                pk_vk_pc_ga_attn;
typedef struct { uint32_t T_stride, D, K, dw_off, dwb_off, wm_off, mode, T0, T1, T2, T3; }           pk_vk_pc_ga_conv;
typedef struct { uint32_t T, D, norm_off, film_off; float p0, p1; uint32_t mode, q_out, T0, T1, T2, T3; } pk_vk_pc_ga_post;

/* Shared compute pipelines created once per logical device */
typedef struct {
    int        ready;
    pk_vk_pipe gemm_t1;
    pk_vk_pipe gemm_t2;
    pk_vk_pipe gemm_t2_wmma;
    pk_vk_pipe gemm_t2_xmx;
    pk_vk_pipe gemm_t3;
    pk_vk_pipe layernorm;
    pk_vk_pipe quant_cast;
    pk_vk_pipe conv3x3s2;
    pk_vk_pipe conv_glu_dw;
    pk_vk_pipe pos_emb;
    pk_vk_pipe rel_attn;
    pk_vk_pipe rel_attn_wmma;
    uint32_t   rel_attn_bq;     /* 64 for WMMA, 32 for Intel XMX */
    pk_vk_pipe rope_attn;
    pk_vk_pipe diar_ops;
    pk_vk_pipe cohere_swiglu;
    pk_vk_pipe cohere_qknorm_rope;
    pk_vk_pipe cohere_attn;
    pk_vk_pipe cohere_attn_wmma96;
    pk_vk_pipe cohere_attn_wmma160;
    pk_vk_pipe dec_q8_gemm;
    pk_vk_pipe dec_q8_qkv;
    pk_vk_pipe dec_q8_pair;
    pk_vk_pipe dec_embed;
    pk_vk_pipe dec_util;
    pk_vk_pipe dec_kv_store;
    pk_vk_pipe dec_attn_q8;
    pk_vk_pipe dec_attn_reduce;
    pk_vk_pipe qw_prefill_attn;
    pk_vk_pipe qw_prefill_attn_wmma;
    pk_vk_pipe qw_enc_ops;
    pk_vk_pipe qw_enc_attn;
    pk_vk_pipe qw_enc_attn_xmx;
    pk_vk_pipe gigaam_fe_conv;
    pk_vk_pipe gigaam_qkv_rope;
    pk_vk_pipe gigaam_attn;
    pk_vk_pipe gigaam_conv;
    pk_vk_pipe gigaam_post;
} pk_vk_pipes;

typedef struct {
    void *lib;
    PFN_vkGetInstanceProcAddr                             vkGetInstanceProcAddr;
    PFN_vkCreateInstance                                  vkCreateInstance;
    PFN_vkDestroyInstance                                 vkDestroyInstance;
    PFN_vkEnumeratePhysicalDevices                        vkEnumeratePhysicalDevices;
    PFN_vkGetPhysicalDeviceProperties                     vkGetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceProperties2                    vkGetPhysicalDeviceProperties2;
    PFN_vkGetPhysicalDeviceFeatures2                      vkGetPhysicalDeviceFeatures2;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties          vkGetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties               vkGetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties2              vkGetPhysicalDeviceMemoryProperties2;
    PFN_vkEnumerateDeviceExtensionProperties              vkEnumerateDeviceExtensionProperties;
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR;
    PFN_vkCreateDevice                                    vkCreateDevice;
    PFN_vkDestroyDevice                                   vkDestroyDevice;
    PFN_vkGetDeviceProcAddr                               vkGetDeviceProcAddr;

    PFN_vkGetDeviceQueue             vkGetDeviceQueue;
    PFN_vkQueueSubmit                vkQueueSubmit;
    PFN_vkQueueWaitIdle              vkQueueWaitIdle;
    PFN_vkDeviceWaitIdle             vkDeviceWaitIdle;
    PFN_vkCreateFence                vkCreateFence;
    PFN_vkDestroyFence               vkDestroyFence;
    PFN_vkResetFences                vkResetFences;
    PFN_vkWaitForFences              vkWaitForFences;
    PFN_vkCreateBuffer               vkCreateBuffer;
    PFN_vkDestroyBuffer              vkDestroyBuffer;
    PFN_vkGetBufferMemoryRequirements vkGetBufferMemoryRequirements;
    PFN_vkAllocateMemory             vkAllocateMemory;
    PFN_vkFreeMemory                 vkFreeMemory;
    PFN_vkBindBufferMemory           vkBindBufferMemory;
    PFN_vkMapMemory                  vkMapMemory;
    PFN_vkUnmapMemory                vkUnmapMemory;
    PFN_vkFlushMappedMemoryRanges    vkFlushMappedMemoryRanges;
    PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges;
    PFN_vkCreateShaderModule         vkCreateShaderModule;
    PFN_vkDestroyShaderModule        vkDestroyShaderModule;
    PFN_vkCreateDescriptorSetLayout  vkCreateDescriptorSetLayout;
    PFN_vkDestroyDescriptorSetLayout vkDestroyDescriptorSetLayout;
    PFN_vkCreatePipelineLayout       vkCreatePipelineLayout;
    PFN_vkDestroyPipelineLayout      vkDestroyPipelineLayout;
    PFN_vkCreateComputePipelines     vkCreateComputePipelines;
    PFN_vkDestroyPipeline            vkDestroyPipeline;
    PFN_vkCreateDescriptorPool       vkCreateDescriptorPool;
    PFN_vkDestroyDescriptorPool      vkDestroyDescriptorPool;
    PFN_vkResetDescriptorPool        vkResetDescriptorPool;
    PFN_vkAllocateDescriptorSets     vkAllocateDescriptorSets;
    PFN_vkUpdateDescriptorSets       vkUpdateDescriptorSets;
    PFN_vkCreateCommandPool          vkCreateCommandPool;
    PFN_vkDestroyCommandPool         vkDestroyCommandPool;
    PFN_vkAllocateCommandBuffers     vkAllocateCommandBuffers;
    PFN_vkFreeCommandBuffers         vkFreeCommandBuffers;
    PFN_vkResetCommandBuffer         vkResetCommandBuffer;
    PFN_vkBeginCommandBuffer         vkBeginCommandBuffer;
    PFN_vkEndCommandBuffer           vkEndCommandBuffer;
    PFN_vkCmdBindPipeline            vkCmdBindPipeline;
    PFN_vkCmdBindDescriptorSets      vkCmdBindDescriptorSets;
    PFN_vkCmdPushConstants           vkCmdPushConstants;
    PFN_vkCmdDispatch                vkCmdDispatch;
    PFN_vkCmdCopyBuffer              vkCmdCopyBuffer;
    PFN_vkCmdPipelineBarrier         vkCmdPipelineBarrier;

    VkInstance       inst;
    VkPhysicalDevice phys;
    VkDevice         dev;
    VkQueue          queue;
    pk_lock         *q_lock;     /* serializes queue submits across threads */
    uint32_t         qfam;
    uint32_t         api_version;
    uint32_t         inst_api;   /* what the instance was created at: 1.3, or 1.2 where the loader refused 1.3 */
    _Atomic int      lost;       /* a submission failed (pk_vk_submit_locked): nothing more is submitted or
                                  * destroyed. Set on the thread that submitted, read on any */
    uint32_t         dev_type;
    uint32_t         device_id;
    uint32_t         vendor_id;  /* PCI's: 0x8086 Intel, 0x1002 AMD, 0x10de NVIDIA, 0x5143 Qualcomm */
    uint32_t         subg_size;
    uint32_t         max_ssbo_range;
    uint64_t         vram_bytes;
    uint32_t         dev_heap_idx;
    int              is_unified;
    int              is_iris_xe; /* unified Intel Gen12 Iris Xe ("Xe Graphics", non-XMX) */
    int              unified_flags;
    int              has_mem_budget;
    int              pinned_tier;
    uint32_t         dev_mem_type;
    uint32_t         dev_mem_flags;
    uint32_t         host_mem_type;
    uint32_t         host_mem_flags;
    uint32_t         small_uma_mb; /* >0 if integrated GPU fell back from <=512 MB UMA to GART */

    int              has_dot4x8;
    int              has_fp16;
    int              has_coop_f16;
    int              has_coop_i8;
    int              has_xmx_f16;    /* Intel XMX 8x16x16 f16->f32 (SIMD16) */
    int              has_xmx_i8;     /* Intel XMX 8x16x32 s8->s32 (SIMD16) */
    int              has_subg_ctrl;
    int              has_subg_ctrl_16;
    int              has_subg_shuffle;
    int              tier;       /* selected PK_VK_TIER_* */
    int              exact_t2;   /* 1 if Tier 2 verified 0 bit-diffs vs ref */
    int              mat_asked;  /* matrices_right has checked this device: mat_right is its answer */
    int              mat_right;
    int              use_t2_wmma;/* 1: 16x16x16 INT8 WMMA, 2: 8x16x32 Intel INT8 XMX */

    /* Reusable transfer staging command resources (protected by q_lock) */
    VkCommandPool    xfer_pool;
    VkCommandBuffer  xfer_cmd;
    VkFence          xfer_fen;

    /* A submission's proof that it ran to its end (pk_vk_cmd_done,
     * pk_vk_submit_done): four bytes the host writes in done_src, which the
     * submission's last command copies to done_dst. Under q_lock. */
    pk_vk_buf        done_src, done_dst;
    uint32_t         done_seq;

    pk_vk_pipes      pipes;
    pk_gpu_info      info;
} pk_vk_ctx;

/* Probe & singleton device access */
static inline const char *pk_vk_t2_label(const pk_vk_ctx *c) {
    if (c->use_t2_wmma == 2)
        return c->exact_t2 ? "tier2-q8 (xmx, exact)" : "tier2-q8 (xmx)";
    if (c->use_t2_wmma == 1)
        return c->exact_t2 ? "tier2-q8 (wmma, exact)" : "tier2-q8 (wmma)";
    return c->exact_t2 ? "tier2-q8 (dot4x8, exact)" : "tier2-q8 (dot4x8)";
}

void       pk_vk_probe(pk_gpu_info *out);
size_t     pk_vk_note(char *buf, size_t cap);
int        pk_vk_context_info(const pk_vk_ctx *c, const pk_gpu_info *info, pk_gpu_info *out);
pk_vk_ctx *pk_vk_acquire(int mode, pk_gpu_info *info_out);
int        pk_vk_asr_never(pk_gpu_info *out);
int        pk_vk_ensure_pipes(pk_vk_ctx *c);
int        pk_vk_ensure_model_pipes(pk_vk_ctx *c, int which, int tier);
uint64_t   pk_vk_avail_bytes(pk_vk_ctx *c);

/* Buffer, descriptor, submit & pipeline helpers */
static inline int pk_vk_buf_readable(const pk_vk_ctx *c, const pk_vk_buf *b) {
    return b->mapped != NULL
        && (b->host_cached || !(c->host_mem_flags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT));
}

int  pk_vk_buf_alloc(pk_vk_ctx *c, pk_vk_buf *b, VkDeviceSize size, VkFlags usage, int host_visible);
void pk_vk_buf_free(pk_vk_ctx *c, pk_vk_buf *b);
int  pk_vk_copy_weights(pk_vk_ctx *c, VkBuffer src, VkBuffer dst, VkDeviceSize size);
int  pk_vk_buf_upload(pk_vk_ctx *c, pk_vk_buf *dst, const void *src, VkDeviceSize size, VkDeviceSize dst_off);
int  pk_vk_buf_download(pk_vk_ctx *c, void *dst, pk_vk_buf *src, VkDeviceSize size, VkDeviceSize src_off);

int  pk_vk_pipe_create(pk_vk_ctx *c, pk_vk_pipe *p, const uint32_t *spv, size_t spv_bytes,
                       uint32_t n_bindings, uint32_t pc_size, uint32_t req_subg);
void pk_vk_pipe_free(pk_vk_ctx *c, pk_vk_pipe *p);

/* cmd submitted and waited for, for at most a time no submission should
 * take, the queue's lock held by the caller. Anything but VK_SUCCESS sets
 * c->lost (vk_device.c, "A device that is lost"). */
VkResult pk_vk_submit_locked(pk_vk_ctx *c, VkCommandBuffer cmd, VkFence fen);

void pk_vk_write_ds(pk_vk_ctx *c, VkDescriptorSet ds, uint32_t n, const VkBuffer *bufs);
int  pk_vk_submit_sync(pk_vk_ctx *c, VkCommandBuffer cmd, VkFence fen);
int  pk_vk_cmd_done(pk_vk_ctx *c, VkCommandBuffer cmd);
int  pk_vk_submit_done(pk_vk_ctx *c, VkCommandBuffer cmd, VkFence fen);

/* GEMM and barriers inside a recorded command buffer */
void pk_vk_cmd_gemm(pk_vk_ctx *c, VkCommandBuffer cmd, const pk_vk_pipe *gp,
                    VkDescriptorSet ds, const pk_vk_pc_gemm *pc);

void pk_vk_barrier_compute(pk_vk_ctx *c, VkCommandBuffer cmd);
void pk_vk_barrier_xfer_to_compute(pk_vk_ctx *c, VkCommandBuffer cmd);
void pk_vk_barrier_compute_to_xfer(pk_vk_ctx *c, VkCommandBuffer cmd);
void pk_vk_barrier_compute_to_host(pk_vk_ctx *c, VkCommandBuffer cmd);
void pk_vk_barrier_xfer_to_host(pk_vk_ctx *c, VkCommandBuffer cmd);

/* Exact IEEE-754 binary16 round-to-nearest-even conversion */
uint16_t pk_f32_to_f16(float x);
float    pk_f16_to_f32(uint16_t h);

/* Model cache cleanup */
void pk_vk_model_release(const pk_model *m);
void pk_vk_parakeet_release(const pk_model *m);
void pk_vk_diar_release(const pk_model *m);
void pk_vk_cohere_release(const pk_model *m);
void pk_vk_qwen_release(const pk_model *m);
void pk_vk_gigaam_release(const pk_model *m);

/* Parakeet, Diarization, Cohere, Qwen3 and GigaAM handles */
typedef struct pk_vk_asr    pk_vk_asr;
typedef struct pk_vk_diar   pk_vk_diar;
typedef struct pk_vk_cohere pk_vk_cohere;
typedef struct pk_vk_qwen   pk_vk_qwen;
typedef struct pk_vk_gigaam pk_vk_gigaam;

#define PK_VK_ASR_MAX_BATCH 4

pk_vk_asr  *pk_vk_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void        pk_vk_asr_free(pk_vk_asr *g);
int         pk_vk_asr_info(const pk_vk_asr *g, pk_gpu_info *out);
uint32_t    pk_vk_asr_encode(pk_vk_asr *g, const float *feat, uint32_t T0, float *x_out);
int         pk_vk_asr_encode_batch(pk_vk_asr *g, uint32_t B, const float *const *feats,
                                   const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs);

pk_vk_diar *pk_vk_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void        pk_vk_diar_free(pk_vk_diar *g);
int         pk_vk_diar_info(const pk_vk_diar *g, pk_gpu_info *out);
int         pk_vk_diar_step(pk_vk_diar *g, const float *in, uint32_t T, float *prob_out);

pk_vk_cohere *pk_vk_cohere_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void          pk_vk_cohere_free(pk_vk_cohere *g);
int           pk_vk_cohere_info(const pk_vk_cohere *g, pk_gpu_info *out);
int           pk_vk_cohere_fast_cpu(const pk_vk_cohere *g, int fast, int total);
uint32_t      pk_vk_cohere_encode(pk_vk_cohere *g, const float *feat, uint32_t T0,
                                  float *x_out, float *hc_out, float *hb_out);
int           pk_vk_cohere_encode_batch(pk_vk_cohere *g, uint32_t B, const float *const *feats,
                                        const uint32_t *T0s, float *const *x_outs,
                                        float *const *hc_outs, float *const *hb_outs,
                                        uint32_t *T3_outs);
int           pk_vk_cohere_has_decoder(const pk_vk_cohere *g);
int           pk_vk_cohere_decode_setup(pk_vk_cohere *g, uint32_t n_slots, uint32_t max_A);
int           pk_vk_cohere_decode_admit(pk_vk_cohere *g, uint32_t slot,
                                        const float *enc_x, uint32_t A,
                                        const uint32_t *prompt, uint32_t P,
                                        uint32_t *first_tok_out);
int           pk_vk_cohere_decode_step(pk_vk_cohere *g, uint32_t n_run,
                                       const uint32_t *slots, const uint32_t *in_toks,
                                       const uint32_t *pos, uint32_t *out_toks);

pk_vk_qwen *pk_vk_qwen_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void        pk_vk_qwen_free(pk_vk_qwen *g);
int         pk_vk_qwen_info(const pk_vk_qwen *g, pk_gpu_info *out);
int         pk_vk_qwen_has_encoder(const pk_vk_qwen *g);
int         pk_vk_qwen_decode_setup(pk_vk_qwen *g, uint32_t n_slots, uint32_t max_tokens);
int         pk_vk_qwen_prefill(pk_vk_qwen *g, uint32_t slot,
                               const uint32_t *prompt, uint32_t P,
                               const float *audio, uint32_t A,
                               uint32_t *first_tok_out);
int         pk_vk_qwen_encode_prefill(pk_vk_qwen *g, uint32_t slot,
                                      const float *mel, uint32_t T, uint32_t C,
                                      const uint32_t *prompt, uint32_t P,
                                      uint32_t *first_tok_out, double *enc_sec_out);
int         pk_vk_qwen_decode_step(pk_vk_qwen *g, uint32_t n_run,
                                   const uint32_t *slots, const uint32_t *in_toks,
                                   const uint32_t *pos, uint32_t *out_toks);
int         pk_vk_qwen_align_pass(pk_vk_qwen *g,
                                  const uint32_t *prompt, uint32_t P,
                                  const float *audio, uint32_t A,
                                  const uint32_t *ts_pos, uint32_t n_ts,
                                  uint32_t *pred_out);
int         pk_vk_qwen_encode_align(pk_vk_qwen *g,
                                    const float *mel, uint32_t T, uint32_t C,
                                    const uint32_t *prompt, uint32_t P,
                                    const uint32_t *ts_pos, uint32_t n_ts,
                                    uint32_t *pred_out, double *enc_sec_out);

pk_vk_gigaam *pk_vk_gigaam_open(const pk_model *m, int mode, pk_gpu_info *info_out);
void          pk_vk_gigaam_free(pk_vk_gigaam *g);
int           pk_vk_gigaam_info(const pk_vk_gigaam *g, pk_gpu_info *out);
uint32_t      pk_vk_gigaam_encode(pk_vk_gigaam *g, const float *feat, uint32_t T0,
                                  uint32_t lang_slot, float *x_out);
int           pk_vk_gigaam_encode_batch(pk_vk_gigaam *g, uint32_t B, const float *const *feats,
                                        const uint32_t *T0s, uint32_t lang_slot,
                                        float *const *x_outs, uint32_t *T2_outs);

#endif /* PK_VK_INTERNAL_H */
