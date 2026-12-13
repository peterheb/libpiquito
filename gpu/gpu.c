/* GPU accelerator dispatch facade: prefers zero-dep CUDA Driver API on NVIDIA
 * GPUs, falls through seamlessly to Vulkan on AMD / Intel / Qualcomm or older
 * NVIDIA drivers, and falls back quietly to CPU if neither is available.
 * Always compiled into libpktito so callers can query pk_gpu_describe() on
 * every platform, including macOS or CUDA=0 VULKAN=0 builds. */
#include "gpu.h"
#include "env.h"
#include "pktito.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef PK_CUDA
#include "cu_internal.h"
#endif
#ifdef PK_VULKAN
#include "vk_internal.h"
#endif

enum {
    PK_GPU_BE_CUDA   = 1,
    PK_GPU_BE_VULKAN = 2
};

struct pk_gpu_asr    { int be; void *impl; };
struct pk_gpu_diar   { int be; void *impl; };
struct pk_gpu_cohere { int be; void *impl; };

#if defined(PK_CUDA) || defined(PK_VULKAN)
static int env_off(pk_gpu_info *out) {
    if (pk_env_int("PKTITO_GPU", 1) != 0)
        return 0;
    if (out) {
        out->status = PK_GPU_OFF;
        snprintf(out->reason, sizeof out->reason, "off: PKTITO_GPU=0");
    }
    return 1;
}
#endif

void pk_gpu_probe(pk_gpu_info *out) {
    if (!out)
        return;
    memset(out, 0, sizeof *out);
#if defined(PK_CUDA) || defined(PK_VULKAN)
    if (env_off(out))
        return;
#endif
#ifdef PK_CUDA
    pk_gpu_info cu_info;
    pk_cu_probe(&cu_info);
    if (cu_info.status == PK_GPU_ACTIVE) {
        *out = cu_info;
        return;
    }
#ifdef PK_VULKAN
    if (cu_info.status == PK_GPU_NONE) {
        pk_vk_probe(out);
        return;
    }
    /* CUDA saw a device (e.g. rejected or lost); check Vulkan only if not lost
     * in a CUDA run, otherwise surface CUDA's finding. */
    *out = cu_info;
#else
    *out = cu_info;
#endif
#elif defined(PK_VULKAN)
    pk_vk_probe(out);
#else
    out->status = PK_GPU_OFF;
    snprintf(out->reason, sizeof out->reason, "built without GPU support");
#endif
}

void pk_gpu_describe(pk_gpu_info *out) { pk_gpu_probe(out); }

void pk_gpu_model_release(const pk_model *m) {
#ifdef PK_CUDA
    pk_cu_model_release(m);
#endif
#ifdef PK_VULKAN
    pk_vk_model_release(m);
#endif
#if !defined(PK_CUDA) && !defined(PK_VULKAN)
    (void)m;
#endif
}

/* ----------------------------------------------------- Parakeet encoder --- */

pk_gpu_asr *pk_gpu_asr_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (info_out) memset(info_out, 0, sizeof *info_out);
    if (mode == PK_GPU_MODE_OFF) {
        if (info_out) {
            info_out->status = PK_GPU_OFF;
            snprintf(info_out->reason, sizeof info_out->reason, "off: the caller's mode");
        }
        return NULL;
    }
#if defined(PK_CUDA) || defined(PK_VULKAN)
    if (env_off(info_out))
        return NULL;
#endif
#ifdef PK_CUDA
    {
        pk_gpu_info ci;
        memset(&ci, 0, sizeof ci);
        pk_cu_asr *cu = pk_cu_asr_open(m, mode, &ci);
        if (cu) {
            pk_gpu_asr *g = malloc(sizeof *g);
            if (!g) { pk_cu_asr_free(cu); return NULL; }
            g->be = PK_GPU_BE_CUDA;
            g->impl = cu;
            if (info_out) *info_out = ci;
            return g;
        }
        if (ci.status != PK_GPU_NONE) {
            if (info_out) *info_out = ci;
            return NULL;
        }
#ifndef PK_VULKAN
        if (info_out) *info_out = ci;
        return NULL;
#endif
    }
#endif
#ifdef PK_VULKAN
    {
        pk_gpu_info vi;
        memset(&vi, 0, sizeof vi);
        pk_vk_asr *vk = pk_vk_asr_open(m, mode, &vi);
        if (vk) {
            pk_gpu_asr *g = malloc(sizeof *g);
            if (!g) { pk_vk_asr_free(vk); return NULL; }
            g->be = PK_GPU_BE_VULKAN;
            g->impl = vk;
            if (info_out) *info_out = vi;
            return g;
        }
        if (info_out) *info_out = vi;
        return NULL;
    }
#else
    (void)m;
#ifndef PK_CUDA
    if (info_out) {
        info_out->status = PK_GPU_OFF;
        snprintf(info_out->reason, sizeof info_out->reason, "built without GPU support");
    }
#endif
    return NULL;
#endif
}

void pk_gpu_asr_free(pk_gpu_asr *g) {
    if (!g) return;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) pk_cu_asr_free((pk_cu_asr *)g->impl);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) pk_vk_asr_free((pk_vk_asr *)g->impl);
#endif
    free(g);
}

int pk_gpu_asr_info(const pk_gpu_asr *g, pk_gpu_info *out) {
    if (!g) {
        if (out) pk_gpu_probe(out);
        return 0;
    }
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_asr_info((const pk_cu_asr *)g->impl, out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_asr_info((const pk_vk_asr *)g->impl, out);
#endif
    return 0;
}

uint32_t pk_gpu_asr_encode(pk_gpu_asr *g, const float *feat, uint32_t T0, float *x_out) {
    if (!g) return 0;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_asr_encode((pk_cu_asr *)g->impl, feat, T0, x_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_asr_encode((pk_vk_asr *)g->impl, feat, T0, x_out);
#endif
    (void)feat; (void)T0; (void)x_out;
    return 0;
}

int pk_gpu_asr_encode_batch(pk_gpu_asr *g, uint32_t B, const float *const *feats,
                            const uint32_t *T0s, float *const *x_outs, uint32_t *T3_outs) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA)
        return pk_cu_asr_encode_batch((pk_cu_asr *)g->impl, B, feats, T0s, x_outs, T3_outs);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_asr_encode_batch((pk_vk_asr *)g->impl, B, feats, T0s, x_outs, T3_outs);
#endif
    (void)B; (void)feats; (void)T0s; (void)x_outs; (void)T3_outs;
    return -1;
}

/* ----------------------------------------------------- Diarizer --- */

pk_gpu_diar *pk_gpu_diar_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (info_out) memset(info_out, 0, sizeof *info_out);
    if (mode == PK_GPU_MODE_OFF) {
        if (info_out) {
            info_out->status = PK_GPU_OFF;
            snprintf(info_out->reason, sizeof info_out->reason, "off: the caller's mode");
        }
        return NULL;
    }
#if defined(PK_CUDA) || defined(PK_VULKAN)
    if (env_off(info_out))
        return NULL;
#endif
#ifdef PK_CUDA
    {
        pk_gpu_info ci;
        memset(&ci, 0, sizeof ci);
        pk_cu_diar *cu = pk_cu_diar_open(m, mode, &ci);
        if (cu) {
            pk_gpu_diar *g = malloc(sizeof *g);
            if (!g) { pk_cu_diar_free(cu); return NULL; }
            g->be = PK_GPU_BE_CUDA;
            g->impl = cu;
            if (info_out) *info_out = ci;
            return g;
        }
        if (ci.status != PK_GPU_NONE) {
            if (info_out) *info_out = ci;
            return NULL;
        }
#ifndef PK_VULKAN
        if (info_out) *info_out = ci;
        return NULL;
#endif
    }
#endif
#ifdef PK_VULKAN
    {
        pk_gpu_info vi;
        memset(&vi, 0, sizeof vi);
        pk_vk_diar *vk = pk_vk_diar_open(m, mode, &vi);
        if (vk) {
            pk_gpu_diar *g = malloc(sizeof *g);
            if (!g) { pk_vk_diar_free(vk); return NULL; }
            g->be = PK_GPU_BE_VULKAN;
            g->impl = vk;
            if (info_out) *info_out = vi;
            return g;
        }
        if (info_out) *info_out = vi;
        return NULL;
    }
#else
    (void)m;
#ifndef PK_CUDA
    if (info_out) {
        info_out->status = PK_GPU_OFF;
        snprintf(info_out->reason, sizeof info_out->reason, "built without GPU support");
    }
#endif
    return NULL;
#endif
}

void pk_gpu_diar_free(pk_gpu_diar *g) {
    if (!g) return;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) pk_cu_diar_free((pk_cu_diar *)g->impl);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) pk_vk_diar_free((pk_vk_diar *)g->impl);
#endif
    free(g);
}

int pk_gpu_diar_info(const pk_gpu_diar *g, pk_gpu_info *out) {
    if (!g) {
        if (out) pk_gpu_probe(out);
        return 0;
    }
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_diar_info((const pk_cu_diar *)g->impl, out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_diar_info((const pk_vk_diar *)g->impl, out);
#endif
    return 0;
}

int pk_gpu_diar_step(pk_gpu_diar *g, const float *in, uint32_t T, float *prob_out) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_diar_step((pk_cu_diar *)g->impl, in, T, prob_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_diar_step((pk_vk_diar *)g->impl, in, T, prob_out);
#endif
    (void)in; (void)T; (void)prob_out;
    return -1;
}

/* ----------------------------------------------------- Cohere --- */

pk_gpu_cohere *pk_gpu_cohere_open(const pk_model *m, int mode, pk_gpu_info *info_out) {
    if (info_out) memset(info_out, 0, sizeof *info_out);
    if (mode == PK_GPU_MODE_OFF) {
        if (info_out) {
            info_out->status = PK_GPU_OFF;
            snprintf(info_out->reason, sizeof info_out->reason, "off: the caller's mode");
        }
        return NULL;
    }
#if defined(PK_CUDA) || defined(PK_VULKAN)
    if (env_off(info_out))
        return NULL;
#endif
#ifdef PK_CUDA
    {
        pk_gpu_info ci;
        memset(&ci, 0, sizeof ci);
        pk_cu_cohere *cu = pk_cu_cohere_open(m, mode, &ci);
        if (cu) {
            pk_gpu_cohere *g = malloc(sizeof *g);
            if (!g) { pk_cu_cohere_free(cu); return NULL; }
            g->be = PK_GPU_BE_CUDA;
            g->impl = cu;
            if (info_out) *info_out = ci;
            return g;
        }
        if (ci.status != PK_GPU_NONE) {
            if (info_out) *info_out = ci;
            return NULL;
        }
#ifndef PK_VULKAN
        if (info_out) *info_out = ci;
        return NULL;
#endif
    }
#endif
#ifdef PK_VULKAN
    {
        pk_gpu_info vi;
        memset(&vi, 0, sizeof vi);
        pk_vk_cohere *vk = pk_vk_cohere_open(m, mode, &vi);
        if (vk) {
            pk_gpu_cohere *g = malloc(sizeof *g);
            if (!g) { pk_vk_cohere_free(vk); return NULL; }
            g->be = PK_GPU_BE_VULKAN;
            g->impl = vk;
            if (info_out) *info_out = vi;
            return g;
        }
        if (info_out) *info_out = vi;
        return NULL;
    }
#else
    (void)m;
#ifndef PK_CUDA
    if (info_out) {
        info_out->status = PK_GPU_OFF;
        snprintf(info_out->reason, sizeof info_out->reason, "built without GPU support");
    }
#endif
    return NULL;
#endif
}

void pk_gpu_cohere_free(pk_gpu_cohere *g) {
    if (!g) return;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) pk_cu_cohere_free((pk_cu_cohere *)g->impl);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) pk_vk_cohere_free((pk_vk_cohere *)g->impl);
#endif
    free(g);
}

int pk_gpu_cohere_info(const pk_gpu_cohere *g, pk_gpu_info *out) {
    if (!g) {
        if (out) pk_gpu_probe(out);
        return 0;
    }
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_cohere_info((const pk_cu_cohere *)g->impl, out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_cohere_info((const pk_vk_cohere *)g->impl, out);
#endif
    return 0;
}

int pk_gpu_cohere_fast_cpu(const pk_gpu_cohere *g, int fast, int total) {
    if (!g) return 0;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_cohere_fast_cpu((const pk_cu_cohere *)g->impl, fast, total);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN) return pk_vk_cohere_fast_cpu((const pk_vk_cohere *)g->impl, fast, total);
#endif
    (void)fast; (void)total;
    return 0;
}

uint32_t pk_gpu_cohere_encode(pk_gpu_cohere *g, const float *feat, uint32_t T0,
                              float *x_out, float *hc_out, float *hb_out) {
    if (!g) return 0;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA)
        return pk_cu_cohere_encode((pk_cu_cohere *)g->impl, feat, T0, x_out, hc_out, hb_out);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_cohere_encode((pk_vk_cohere *)g->impl, feat, T0, x_out, hc_out, hb_out);
#endif
    (void)feat; (void)T0; (void)x_out; (void)hc_out; (void)hb_out;
    return 0;
}

int pk_gpu_cohere_encode_batch(pk_gpu_cohere *g, uint32_t B, const float *const *feats,
                               const uint32_t *T0s, float *const *x_outs,
                               float *const *hc_outs, float *const *hb_outs,
                               uint32_t *T3_outs) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA)
        return pk_cu_cohere_encode_batch((pk_cu_cohere *)g->impl, B, feats, T0s, x_outs, hc_outs, hb_outs, T3_outs);
#endif
#ifdef PK_VULKAN
    if (g->be == PK_GPU_BE_VULKAN)
        return pk_vk_cohere_encode_batch((pk_vk_cohere *)g->impl, B, feats, T0s, x_outs, hc_outs, hb_outs, T3_outs);
#endif
    (void)B; (void)feats; (void)T0s; (void)x_outs; (void)hc_outs; (void)hb_outs; (void)T3_outs;
    return -1;
}

int pk_gpu_cohere_has_decoder(const pk_gpu_cohere *g) {
    if (!g) return 0;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_cohere_has_decoder((const pk_cu_cohere *)g->impl);
#endif
    return 0;
}

int pk_gpu_cohere_decode_setup(pk_gpu_cohere *g, uint32_t n_slots, uint32_t max_A) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA) return pk_cu_cohere_decode_setup((pk_cu_cohere *)g->impl, n_slots, max_A);
#endif
    (void)n_slots; (void)max_A;
    return -1;
}

int pk_gpu_cohere_decode_admit(pk_gpu_cohere *g, uint32_t slot,
                               const float *enc_x, uint32_t A,
                               const uint32_t *prompt, uint32_t P,
                               uint32_t *first_tok_out) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA)
        return pk_cu_cohere_decode_admit((pk_cu_cohere *)g->impl, slot, enc_x, A, prompt, P, first_tok_out);
#endif
    (void)slot; (void)enc_x; (void)A; (void)prompt; (void)P; (void)first_tok_out;
    return -1;
}

int pk_gpu_cohere_decode_step(pk_gpu_cohere *g, uint32_t n_run,
                              const uint32_t *slots, const uint32_t *in_toks,
                              const uint32_t *pos, uint32_t *out_toks) {
    if (!g) return -1;
#ifdef PK_CUDA
    if (g->be == PK_GPU_BE_CUDA)
        return pk_cu_cohere_decode_step((pk_cu_cohere *)g->impl, n_run, slots, in_toks, pos, out_toks);
#endif
    (void)n_run; (void)slots; (void)in_toks; (void)pos; (void)out_toks;
    return -1;
}
