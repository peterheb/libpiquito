/* Vulkan compute shader unit test suite: verifies every shader in
 * gpu/shaders/ directly against backend/ref on normal and edge shapes.
 *
 * Skips cleanly when built without PK_VULKAN or on a host without a
 * compatible Vulkan GPU. Exits non-zero if any kernel check fails.
 */
#include "kernels.h"
#include "pkf.h"
#include "vmath.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef PK_VULKAN
int main(void) {
    printf("vkcheck: built without Vulkan support - skipped\n");
    return 0;
}
#else

#include "vk_internal.h"

static uint64_t g_rng = 0x9e3779b97f4a7c15ull;

static uint32_t rnd32(void) {
    g_rng ^= g_rng >> 12;
    g_rng ^= g_rng << 25;
    g_rng ^= g_rng >> 27;
    return (uint32_t)((g_rng * 0x2545f4914f6cdd1dull) >> 32);
}

static float frand(float scale) {
    return ((float)(rnd32() & 0x00ffffffu) / (float)0x00800000u - 1.0f) * scale;
}

static void *xmalloc(size_t n) {
    void *p = calloc(1, n ? n : 1);
    if (!p) { fprintf(stderr, "vkcheck: OOM (%zu)\n", n); exit(2); }
    return p;
}

static int g_fail = 0;
static int g_cases = 0;

static const pk_kernels *kr;

typedef struct {
    pk_vk_ctx       *c;
    VkDescriptorPool dp;
    VkCommandPool    cp;
    VkCommandBuffer  cmd;
    VkFence          fen;
} vk_runner;

static int runner_init(vk_runner *r, pk_vk_ctx *c) {
    memset(r, 0, sizeof *r);
    r->c = c;
    VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 256 };
    VkDescriptorPoolCreateInfo dpci = {0};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 32;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &dps;
    if (c->vkCreateDescriptorPool(c->dev, &dpci, NULL, &r->dp) != VK_SUCCESS)
        return -1;
    VkCommandPoolCreateInfo cpci = {0};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = c->qfam;
    if (c->vkCreateCommandPool(c->dev, &cpci, NULL, &r->cp) != VK_SUCCESS)
        return -1;
    VkCommandBufferAllocateInfo cbai = {0};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = r->cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkFenceCreateInfo fci = {0};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    if (c->vkAllocateCommandBuffers(c->dev, &cbai, &r->cmd) != VK_SUCCESS
        || c->vkCreateFence(c->dev, &fci, NULL, &r->fen) != VK_SUCCESS)
        return -1;
    return 0;
}

static void runner_free(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    if (!c) return;
    if (r->fen) c->vkDestroyFence(c->dev, r->fen, NULL);
    if (r->cp)  c->vkDestroyCommandPool(c->dev, r->cp, NULL);
    if (r->dp)  c->vkDestroyDescriptorPool(c->dev, r->dp, NULL);
    memset(r, 0, sizeof *r);
}

static int run_one(vk_runner *r, const pk_vk_pipe *p, uint32_t n_bufs, const VkBuffer *bufs,
                   const void *pc, uint32_t gx, uint32_t gy, uint32_t gz) {
    pk_vk_ctx *c = r->c;
    c->vkResetDescriptorPool(c->dev, r->dp, 0);
    VkDescriptorSetAllocateInfo dsai = {0};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = r->dp;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p->dsl;
    VkDescriptorSet ds = 0;
    if (c->vkAllocateDescriptorSets(c->dev, &dsai, &ds) != VK_SUCCESS)
        return -1;
    pk_vk_write_ds(c, ds, n_bufs, bufs);

    c->vkResetCommandBuffer(r->cmd, 0);
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
    c->vkBeginCommandBuffer(r->cmd, &bi);
    c->vkCmdBindPipeline(r->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pipe);
    c->vkCmdBindDescriptorSets(r->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p->pl, 0, 1, &ds, 0, NULL);
    c->vkCmdPushConstants(r->cmd, p->pl, VK_SHADER_STAGE_COMPUTE_BIT, 0, p->pc_size, pc);
    c->vkCmdDispatch(r->cmd, gx, gy, gz);
    pk_vk_barrier_compute_to_host(c, r->cmd);
    c->vkEndCommandBuffer(r->cmd);
    return pk_vk_submit_sync(c, r->cmd, r->fen);
}

static void check_close(const char *what, const float *got, const float *ref, size_t n,
                        float abs_tol, float rel_tol) {
    g_cases++;
    float max_abs = 0.0f, max_rel = 0.0f;
    size_t worst = 0, bad_nan = 0;
    for (size_t i = 0; i < n; i++) {
        if (!isfinite(got[i])) { bad_nan++; continue; }
        float d = fabsf(got[i] - ref[i]);
        float r = d / (fabsf(ref[i]) + 1e-6f);
        if (d > max_abs) { max_abs = d; worst = i; }
        if (r > max_rel) max_rel = r;
    }
    int ok = (bad_nan == 0);
    if (ok) {
        for (size_t i = 0; i < n; i++) {
            float d = fabsf(got[i] - ref[i]);
            float lim = abs_tol + rel_tol * fabsf(ref[i]);
            if (d > lim) { ok = 0; worst = i; break; }
        }
    }
    if (!ok) {
        g_fail++;
        printf("FAIL %s: worst[%zu] got=%.7g ref=%.7g max_abs=%.4g max_rel=%.4g nan=%zu\n",
               what, worst, got[worst], ref[worst], max_abs, max_rel, bad_nan);
    }
}

static void check_exact(const char *what, const void *got, const void *ref, size_t bytes) {
    g_cases++;
    if (memcmp(got, ref, bytes) != 0) {
        g_fail++;
        const unsigned char *a = got, *b = ref;
        size_t pos = 0;
        while (pos < bytes && a[pos] == b[pos]) pos++;
        printf("FAIL %s: first byte diff at %zu (got 0x%02x ref 0x%02x)\n", what, pos, a[pos], b[pos]);
    }
}

/* Tier 2's products are ref's bits on Intel's, AMD's and NVIDIA's GPUs
 * (gpu/CLIMB.md), and on another make's where the probe's own 64x64x64
 * product came out exact. An Adreno X1-85 and X2-85 give ref's bits over
 * one block of 32 inputs and not over more: 13,769 of these cases' 25,968
 * values differ, by 6.1e-5 at most (gpu/CLIMB.md, 2026-12-03), and the engine
 * runs them as it runs tiers 1 and 3, without the word "exact"
 * (pk_gpu_info's exact). There the products are held to the tolerance tier
 * 2's activations are, and the last line says how far off they were. */
static int t2_exact(const pk_vk_ctx *c) {
    return c->vendor_id == 0x8086u || c->vendor_id == 0x1002u || c->vendor_id == 0x10deu || c->exact_t2;
}

static size_t g_t2_n, g_t2_off;     /* values check_t2_near saw, and those not ref's bits */
static float  g_t2_far;             /* the furthest of them from ref's */

static void check_t2_near(const char *what, const float *got, const float *ref, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!memcmp(&got[i], &ref[i], 4))
            continue;
        g_t2_off++;
        const float d = fabsf(got[i] - ref[i]);
        if (d > g_t2_far)
            g_t2_far = d;
    }
    g_t2_n += n;
    check_close(what, got, ref, n, 1e-4f, 1e-4f);
}

static float ref_act(float x, uint32_t act) {
    if (act == 1u) return x > 0.0f ? x : 0.0f;
    if (act == 2u) return x * pk_sigmoidf(x);
    if (act == 3u) return x * 0.5f * (1.0f + pk_erff(x * PK_SQRT1_2F));
    return x;
}

/* ----------------------------------------------------- GEMM (T1/T2/T3) --- */

static void test_gemm(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    const struct { uint32_t R, K, T, os_extra, flags; } cases[] = {
        { 16,   32,   1,  0, 0 },
        { 48,   64,  17,  0, 1 },         /* bias, non-64 R and T */
        { 64,   64,  64, 16, 3 },         /* bias + residual + stride */
        { 80,  128,  65,  0, 1 | 4 },     /* bias + relu */
        { 192, 576,  33,  0, 1 | 8 },     /* bias + silu */
        { 128, 256,  19,  0, 1 | 16 },    /* bias + gelu */
        { 512, 1024, 37,  0, 2 },         /* residual add only */
        { 144,  32,  41, 16, 3 },         /* one block, partial Xe row and frame tiles */
        { 128,  96,  64,  0, 0 },         /* exact 1-WG interior tile (XMX fast epilogue) */
        { 144,  64, 144, 16, 3 },         /* interior + edge tiles (WMMA & XMX fast+general) */
        { 64,  4096, 17,  0, 1 },         /* long K=4096 (FP16 chunked accum test!) */
    };
    const size_t nc = sizeof cases / sizeof cases[0];

    for (size_t ci = 0; ci < nc; ci++) {
        uint32_t R = cases[ci].R, K = cases[ci].K, T = cases[ci].T;
        uint32_t os = R + cases[ci].os_extra, flags = cases[ci].flags;
        uint32_t nb = K / 32u, K4 = K / 4u;

        int8_t  *wq  = xmalloc((size_t)R * K);
        float   *ws  = xmalloc(R * sizeof(float));
        float   *b   = xmalloc(R * sizeof(float));
        float   *xf  = xmalloc((size_t)T * K * sizeof(float));
        int8_t  *aq  = xmalloc((size_t)T * K);
        float   *ad  = xmalloc((size_t)T * nb * sizeof(float));
        float   *o0  = xmalloc((size_t)T * os * sizeof(float));
        float   *oref = xmalloc((size_t)T * os * sizeof(float));
        float   *ogot = xmalloc((size_t)T * os * sizeof(float));

        for (size_t i = 0; i < (size_t)R * K; i++) wq[i] = (int8_t)((int)(rnd32() % 255u) - 127);
        for (uint32_t i = 0; i < R; i++) { ws[i] = frand(0.02f); b[i] = frand(0.5f); }
        for (size_t i = 0; i < (size_t)T * K; i++) xf[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)T * os; i++) o0[i] = frand(1.0f);

        pk_act act = { aq, ad, K, 32u, T };
        kr->quantize(&act, xf, K);

        /* Float-buf layout: [ws: R floats][bias: R floats] */
        float *fbuf = xmalloc((size_t)2 * R * sizeof(float));
        memcpy(fbuf, ws, R * sizeof(float));
        memcpy(fbuf + R, b, R * sizeof(float));

        /* Tier 2 (dot4x8): ref's bits on flags <= 3, where t2_exact says the GPU gives them */
        if (c->pipes.gemm_t2.pipe) {
            memcpy(oref, o0, (size_t)T * os * sizeof(float));
            kr->gemm_q8(oref, os, wq, ws, (flags & 1u) ? b : NULL, R, &act, (flags & 2u) != 0u);
            uint32_t act_id = (flags & 4u) ? 1u : (flags & 8u) ? 2u : (flags & 16u) ? 3u : 0u;
            if (act_id) {
                for (uint32_t t = 0; t < T; t++)
                    for (uint32_t rr = 0; rr < R; rr++)
                        oref[t * os + rr] = ref_act(oref[t * os + rr], act_id);
            }

            pk_vk_buf bw, bf, baq, bad, bo;
            pk_vk_buf_alloc(c, &bw,  (size_t)R * K, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bf,  (size_t)2 * R * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &baq, (size_t)T * K, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bad, (size_t)T * nb * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bo,  (size_t)T * os * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_upload(c, &bw, wq, (size_t)R * K, 0);
            pk_vk_buf_upload(c, &bf, fbuf, (size_t)2 * R * 4, 0);
            pk_vk_buf_upload(c, &baq, aq, (size_t)T * K, 0);
            pk_vk_buf_upload(c, &bad, ad, (size_t)T * nb * 4, 0);
            pk_vk_buf_upload(c, &bo, o0, (size_t)T * os * 4, 0);

            VkBuffer bufs[5] = { bw.buf, bf.buf, baq.buf, bad.buf, bo.buf };
            pk_vk_pc_gemm pc = { R, K, T, os, 0, 0, R, flags };
            const pk_vk_grid grid = pk_vk_gemm_grid(&c->pipes.gemm_t2, R, T);
            run_one(r, &c->pipes.gemm_t2, 5, bufs, &pc, grid.x, grid.y, 1);
            pk_vk_buf_download(c, ogot, &bo, (size_t)T * os * 4, 0);

            char name[96];
            snprintf(name, sizeof name, "gemm_q8_t2 R=%u K=%u T=%u os=%u f=%u", R, K, T, os, flags);
            if ((flags & 28u) != 0u)
                check_close(name, ogot, oref, (size_t)T * os, 1e-4f, 1e-4f);
            else if (t2_exact(c) || K == 32u)
                check_exact(name, ogot, oref, (size_t)T * os * 4);
            else
                check_t2_near(name, ogot, oref, (size_t)T * os);

            if (c->pipes.gemm_t2_wmma.pipe) {
                pk_vk_buf_upload(c, &bo, o0, (size_t)T * os * 4, 0);
                run_one(r, &c->pipes.gemm_t2_wmma, 5, bufs, &pc, (R + 127u) / 128u, (T + 127u) / 128u, 1);
                pk_vk_buf_download(c, ogot, &bo, (size_t)T * os * 4, 0);
                snprintf(name, sizeof name, "gemm_q8_t2_wmma R=%u K=%u T=%u os=%u f=%u", R, K, T, os, flags);
                if ((flags & 28u) != 0u)
                    check_close(name, ogot, oref, (size_t)T * os, 1e-4f, 1e-4f);
                else
                    check_exact(name, ogot, oref, (size_t)T * os * 4);
            }

            if (c->pipes.gemm_t2_xmx.pipe) {
                pk_vk_buf_upload(c, &bo, o0, (size_t)T * os * 4, 0);
                run_one(r, &c->pipes.gemm_t2_xmx, 5, bufs, &pc, (R + 127u) / 128u, (T + 127u) / 128u, 1);
                pk_vk_buf_download(c, ogot, &bo, (size_t)T * os * 4, 0);
                snprintf(name, sizeof name, "gemm_q8_t2_xmx R=%u K=%u T=%u os=%u f=%u", R, K, T, os, flags);
                if ((flags & 28u) != 0u)
                    check_close(name, ogot, oref, (size_t)T * os, 1e-4f, 1e-4f);
                else
                    check_exact(name, ogot, oref, (size_t)T * os * 4);
            }

            pk_vk_buf_free(c, &bw); pk_vk_buf_free(c, &bf); pk_vk_buf_free(c, &baq);
            pk_vk_buf_free(c, &bad); pk_vk_buf_free(c, &bo);
        }

        /* FP16 tiers (T1 and T3): compare against FP32 dequantized exact product */
        if (c->pipes.gemm_t1.pipe || c->pipes.gemm_t3.pipe) {
            uint16_t *w16_rk = xmalloc((size_t)R * K * 2);
            uint16_t *w16_kr = xmalloc((size_t)R * K * 2);
            uint16_t *a16    = xmalloc((size_t)T * K * 2);
            for (uint32_t rr = 0; rr < R; rr++) {
                uint32_t p = rr / 16u, l = rr % 16u;
                for (uint32_t k = 0; k < K; k++) {
                    int8_t qv = wq[((size_t)p * K4 + k / 4u) * 64u + l * 4u + (k % 4u)];
                    uint16_t h = pk_f32_to_f16((float)qv * ws[rr]);
                    w16_rk[(size_t)rr * K + k] = h;
                    w16_kr[(size_t)k * R + rr] = h;
                }
            }
            for (size_t i = 0; i < (size_t)T * K; i++) a16[i] = pk_f32_to_f16(xf[i]);

            uint32_t act_id = (flags & 4u) ? 1u : (flags & 8u) ? 2u : (flags & 16u) ? 3u : 0u;
            memcpy(oref, o0, (size_t)T * os * sizeof(float));
            for (uint32_t t = 0; t < T; t++) {
                for (uint32_t rr = 0; rr < R; rr++) {
                    double acc = 0.0;
                    for (uint32_t k = 0; k < K; k++)
                        acc += (double)pk_f16_to_f32(w16_rk[(size_t)rr * K + k])
                             * (double)pk_f16_to_f32(a16[(size_t)t * K + k]);
                    float v = (float)acc;
                    if (flags & 1u) v += b[rr];
                    if (flags & 2u) v += o0[t * os + rr];
                    if (act_id)     v = ref_act(v, act_id);
                    oref[t * os + rr] = v;
                }
            }

            if (c->pipes.gemm_t1.pipe) {
                pk_vk_buf bw, bf, ba, bo;
                pk_vk_buf_alloc(c, &bw, (size_t)R * K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
                pk_vk_buf_alloc(c, &bf, (size_t)2 * R * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
                pk_vk_buf_alloc(c, &ba, (size_t)T * K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
                pk_vk_buf_alloc(c, &bo, (size_t)T * os * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
                pk_vk_buf_upload(c, &bw, w16_rk, (size_t)R * K * 2, 0);
                pk_vk_buf_upload(c, &bf, fbuf, (size_t)2 * R * 4, 0);
                pk_vk_buf_upload(c, &ba, a16, (size_t)T * K * 2, 0);
                pk_vk_buf_upload(c, &bo, o0, (size_t)T * os * 4, 0);

                VkBuffer bufs[4] = { bw.buf, bf.buf, ba.buf, bo.buf };
                pk_vk_pc_gemm pc = { R, K, T, os, 0, 0, R, flags };
                run_one(r, &c->pipes.gemm_t1, 4, bufs, &pc, (R + 63u) / 64u, (T + 63u) / 64u, 1);
                pk_vk_buf_download(c, ogot, &bo, (size_t)T * os * 4, 0);

                char name[96];
                snprintf(name, sizeof name, "gemm_w8a16_t1 R=%u K=%u T=%u os=%u f=%u", R, K, T, os, flags);
                check_close(name, ogot, oref, (size_t)T * os, 2e-3f, 2e-3f);

                pk_vk_buf_free(c, &bw); pk_vk_buf_free(c, &bf);
                pk_vk_buf_free(c, &ba); pk_vk_buf_free(c, &bo);
            }

            if (c->pipes.gemm_t3.pipe) {
                pk_vk_buf bw, bf, ba, bo;
                pk_vk_buf_alloc(c, &bw, (size_t)R * K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
                pk_vk_buf_alloc(c, &bf, (size_t)2 * R * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
                pk_vk_buf_alloc(c, &ba, (size_t)T * K * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
                pk_vk_buf_alloc(c, &bo, (size_t)T * os * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
                pk_vk_buf_upload(c, &bw, w16_kr, (size_t)R * K * 2, 0);
                pk_vk_buf_upload(c, &bf, fbuf, (size_t)2 * R * 4, 0);
                pk_vk_buf_upload(c, &ba, a16, (size_t)T * K * 2, 0);
                pk_vk_buf_upload(c, &bo, o0, (size_t)T * os * 4, 0);

                VkBuffer bufs[4] = { bw.buf, bf.buf, ba.buf, bo.buf };
                pk_vk_pc_gemm pc = { R, K, T, os, 0, 0, R, flags };
                run_one(r, &c->pipes.gemm_t3, 4, bufs, &pc, (R + 63u) / 64u, (T + 63u) / 64u, 1);
                pk_vk_buf_download(c, ogot, &bo, (size_t)T * os * 4, 0);

                char name[96];
                snprintf(name, sizeof name, "gemm_w8a16_t3 R=%u K=%u T=%u os=%u f=%u", R, K, T, os, flags);
                /* 16-step f16 inner sum (10-bit mantissa) + FP32 accumulation: error scales as ~0.015 * sqrt(K/16) */
                float t3_tol = 0.02f * sqrtf((float)K / 16.0f);
                check_close(name, ogot, oref, (size_t)T * os, t3_tol, 1e-2f);

                pk_vk_buf_free(c, &bw); pk_vk_buf_free(c, &bf);
                pk_vk_buf_free(c, &ba); pk_vk_buf_free(c, &bo);
            }

            free(w16_rk); free(w16_kr); free(a16);
        }

        free(wq); free(ws); free(b); free(xf); free(aq); free(ad);
        free(o0); free(oref); free(ogot); free(fbuf);
    }
}

/* ----------------------------------------------------------- LayerNorm --- */

static void test_layernorm(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    const struct { uint32_t T, D; float off; } cases[] = {
        {  1,   64,    0.0f },
        { 17,  512, 1000.0f }, /* large mean cancellation */
        { 33, 1024,    0.0f },
    };
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        uint32_t T = cases[ci].T, D = cases[ci].D, nb = D / 32u;
        float eps = 1e-5f;
        float *x    = xmalloc((size_t)T * D * 4);
        float *wb   = xmalloc((size_t)2 * D * 4);
        float *oref = xmalloc((size_t)T * D * 4);
        float *ogot = xmalloc((size_t)T * D * 4);
        int8_t *qref = xmalloc((size_t)T * D);
        float  *dref = xmalloc((size_t)T * nb * 4);
        int8_t *qgot = xmalloc((size_t)T * D);
        float  *dgot = xmalloc((size_t)T * nb * 4);
        uint16_t *hgot = xmalloc((size_t)T * D * 2);

        for (size_t i = 0; i < (size_t)T * D; i++) x[i] = cases[ci].off + frand(3.0f);
        for (uint32_t i = 0; i < D; i++) { wb[i] = frand(2.0f); wb[D + i] = frand(1.0f); }

        kr->layernorm(oref, D, x, D, T, D, wb, wb + D, eps);
        pk_act aref = { qref, dref, D, 32u, T };
        kr->quantize(&aref, oref, D);

        pk_vk_buf bx, bwb, bof, bou, bod;
        pk_vk_buf_alloc(c, &bx,  (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bwb, (size_t)2 * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bof, (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bou, (size_t)T * D * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bod, (size_t)T * nb * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bx, x, (size_t)T * D * 4, 0);
        pk_vk_buf_upload(c, &bwb, wb, (size_t)2 * D * 4, 0);

        char name[96];

        /* mode 0: out-of-place FP32 */
        {
            VkBuffer bufs[5] = { bx.buf, bwb.buf, bof.buf, bou.buf, bod.buf };
            pk_vk_pc_ln pc = { T, D, 0, D, 0, eps };
            run_one(r, &c->pipes.layernorm, 5, bufs, &pc, T, 1, 1);
            pk_vk_buf_download(c, ogot, &bof, (size_t)T * D * 4, 0);
            snprintf(name, sizeof name, "layernorm f32 T=%u D=%u off=%.0f", T, D, cases[ci].off);
            check_close(name, ogot, oref, (size_t)T * D, 5e-4f, 1e-4f);
        }

        /* mode 1: fused PK_Q8 qb=32 */
        {
            VkBuffer bufs[5] = { bx.buf, bwb.buf, bof.buf, bou.buf, bod.buf };
            pk_vk_pc_ln pc = { T, D, 0, D, 1, eps };
            run_one(r, &c->pipes.layernorm, 5, bufs, &pc, T, 1, 1);
            pk_vk_buf_download(c, qgot, &bou, (size_t)T * D, 0);
            pk_vk_buf_download(c, dgot, &bod, (size_t)T * nb * 4, 0);
            /* Compare dequantized values (allows +/-1 LSB rounding when LN differs by 1 ULP) */
            float *dq_got = xmalloc((size_t)T * D * 4), *dq_ref = xmalloc((size_t)T * D * 4);
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t i = 0; i < D; i++) {
                    dq_got[t * D + i] = (float)qgot[t * D + i] * dgot[t * nb + i / 32u];
                    dq_ref[t * D + i] = (float)qref[t * D + i] * dref[t * nb + i / 32u];
                }
            snprintf(name, sizeof name, "layernorm q8 T=%u D=%u", T, D);
            check_close(name, dq_got, dq_ref, (size_t)T * D, 6e-2f, 2e-2f);
            free(dq_got); free(dq_ref);
        }

        /* mode 2: fused FP16 */
        {
            VkBuffer bufs[5] = { bx.buf, bwb.buf, bof.buf, bou.buf, bod.buf };
            pk_vk_pc_ln pc = { T, D, 0, D, 2, eps };
            run_one(r, &c->pipes.layernorm, 5, bufs, &pc, T, 1, 1);
            pk_vk_buf_download(c, hgot, &bou, (size_t)T * D * 2, 0);
            for (size_t i = 0; i < (size_t)T * D; i++) ogot[i] = pk_f16_to_f32(hgot[i]);
            snprintf(name, sizeof name, "layernorm f16 T=%u D=%u", T, D);
            check_close(name, ogot, oref, (size_t)T * D, 5e-3f, 2e-3f);
        }

        /* mode 0 in-place (OutF == X) */
        {
            VkBuffer bufs[5] = { bx.buf, bwb.buf, bx.buf, bou.buf, bod.buf };
            pk_vk_pc_ln pc = { T, D, 0, D, 0, eps };
            run_one(r, &c->pipes.layernorm, 5, bufs, &pc, T, 1, 1);
            pk_vk_buf_download(c, ogot, &bx, (size_t)T * D * 4, 0);
            snprintf(name, sizeof name, "layernorm inplace T=%u D=%u", T, D);
            check_close(name, ogot, oref, (size_t)T * D, 5e-4f, 1e-4f);
        }

        pk_vk_buf_free(c, &bx); pk_vk_buf_free(c, &bwb);
        pk_vk_buf_free(c, &bof); pk_vk_buf_free(c, &bou); pk_vk_buf_free(c, &bod);
        free(x); free(wb); free(oref); free(ogot); free(qref); free(dref);
        free(qgot); free(dgot); free(hgot);
    }

    /* RMSNorm (mode | 4): Cohere tiny D=64, nano D=768, 2B D=1280 with 2B eps & large X */
    const struct { uint32_t T, D; float scale, eps; } rms_cases[] = {
        {  1,   64,    3.0f, 1e-6f },
        { 17,  768,  700.0f, 2.44140625e-10f },
        { 13, 1280, 6000.0f, 2.44140625e-10f },
    };
    for (size_t ci = 0; ci < sizeof rms_cases / sizeof rms_cases[0]; ci++) {
        uint32_t T = rms_cases[ci].T, D = rms_cases[ci].D, nb = D / 32u;
        float eps = rms_cases[ci].eps;
        float *x    = xmalloc((size_t)T * D * 4);
        float *w    = xmalloc((size_t)D * 4);
        float *oref = xmalloc((size_t)T * D * 4);
        float *ogot = xmalloc((size_t)T * D * 4);
        int8_t *qref = xmalloc((size_t)T * D), *qgot = xmalloc((size_t)T * D);
        float  *dref = xmalloc((size_t)T * nb * 4), *dgot = xmalloc((size_t)T * nb * 4);
        uint16_t *hgot = xmalloc((size_t)T * D * 2);

        for (size_t i = 0; i < (size_t)T * D; i++) x[i] = frand(rms_cases[ci].scale);
        for (uint32_t i = 0; i < D; i++) w[i] = frand(1.5f);

        kr->rmsnorm(oref, D, x, D, T, D, w, eps);
        pk_act aref = { qref, dref, D, 32u, T };
        kr->quantize(&aref, oref, D);

        pk_vk_buf bx, bw, bof, bou, bod;
        pk_vk_buf_alloc(c, &bx,  (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bw,  (size_t)D * 4,     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bof, (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bou, (size_t)T * D * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bod, (size_t)T * nb * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bx, x, (size_t)T * D * 4, 0);
        pk_vk_buf_upload(c, &bw, w, (size_t)D * 4, 0);

        char name[96];
        {
            VkBuffer bufs[5] = { bx.buf, bw.buf, bof.buf, bou.buf, bod.buf };
            pk_vk_pc_ln pc = { T, D, 0, 0, 4u, eps };
            run_one(r, &c->pipes.layernorm, 5, bufs, &pc, T, 1, 1);
            pk_vk_buf_download(c, ogot, &bof, (size_t)T * D * 4, 0);
            snprintf(name, sizeof name, "rmsnorm f32 T=%u D=%u", T, D);
            check_close(name, ogot, oref, (size_t)T * D, 5e-4f, 1e-4f);
        }
        {
            VkBuffer bufs[5] = { bx.buf, bw.buf, bof.buf, bou.buf, bod.buf };
            pk_vk_pc_ln pc = { T, D, 0, 0, 5u, eps };
            run_one(r, &c->pipes.layernorm, 5, bufs, &pc, T, 1, 1);
            pk_vk_buf_download(c, qgot, &bou, (size_t)T * D, 0);
            pk_vk_buf_download(c, dgot, &bod, (size_t)T * nb * 4, 0);
            float *dq_got = xmalloc((size_t)T * D * 4), *dq_ref = xmalloc((size_t)T * D * 4);
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t i = 0; i < D; i++) {
                    dq_got[t * D + i] = (float)qgot[t * D + i] * dgot[t * nb + i / 32u];
                    dq_ref[t * D + i] = (float)qref[t * D + i] * dref[t * nb + i / 32u];
                }
            snprintf(name, sizeof name, "rmsnorm q8 T=%u D=%u", T, D);
            check_close(name, dq_got, dq_ref, (size_t)T * D, 6e-2f, 2e-2f);
            free(dq_got); free(dq_ref);
        }
        {
            VkBuffer bufs[5] = { bx.buf, bw.buf, bof.buf, bou.buf, bod.buf };
            pk_vk_pc_ln pc = { T, D, 0, 0, 6u, eps };
            run_one(r, &c->pipes.layernorm, 5, bufs, &pc, T, 1, 1);
            pk_vk_buf_download(c, hgot, &bou, (size_t)T * D * 2, 0);
            for (size_t i = 0; i < (size_t)T * D; i++) ogot[i] = pk_f16_to_f32(hgot[i]);
            snprintf(name, sizeof name, "rmsnorm f16 T=%u D=%u", T, D);
            check_close(name, ogot, oref, (size_t)T * D, 5e-3f, 2e-3f);
        }
        {
            VkBuffer bufs[5] = { bx.buf, bw.buf, bx.buf, bou.buf, bod.buf };
            pk_vk_pc_ln pc = { T, D, 0, 0, 4u, eps };
            run_one(r, &c->pipes.layernorm, 5, bufs, &pc, T, 1, 1);
            pk_vk_buf_download(c, ogot, &bx, (size_t)T * D * 4, 0);
            snprintf(name, sizeof name, "rmsnorm inplace T=%u D=%u", T, D);
            check_close(name, ogot, oref, (size_t)T * D, 5e-4f, 1e-4f);
        }

        pk_vk_buf_free(c, &bx); pk_vk_buf_free(c, &bw);
        pk_vk_buf_free(c, &bof); pk_vk_buf_free(c, &bou); pk_vk_buf_free(c, &bod);
        free(x); free(w); free(oref); free(ogot); free(qref); free(dref);
        free(qgot); free(dgot); free(hgot);
    }
}

/* ---------------------------------------------------------- quant_cast --- */

static void test_quant_cast(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    const uint32_t T = 17, N = 576, nb = N / 32u;
    float *x = xmalloc((size_t)T * N * 4);
    float *xa = xmalloc((size_t)T * N * 4);
    for (size_t i = 0; i < (size_t)T * N; i++) x[i] = frand(3.0f);
    /* Edge blocks in frame 0: all-zero, sub-threshold 2^-140, tiny normal 2^-119, NaN, Inf
     * (note: 2^-121 / 127 is a float32 subnormal which GPU shaders flush to 0 under FTZ). */
    memset(x + 0 * 32, 0, 32 * 4);
    for (int i = 0; i < 32; i++) x[1 * 32 + i] = 0x1p-140f * (i & 1 ? -1.0f : 1.0f);
    for (int i = 0; i < 32; i++) x[2 * 32 + i] = 0x1p-119f * (i == 7 ? 1.0f : 0.25f);
    x[3 * 32 + 5] = NAN;
    x[4 * 32 + 9] = INFINITY;

    pk_vk_buf bx, bu, bd;
    pk_vk_buf_alloc(c, &bx, (size_t)T * N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    pk_vk_buf_alloc(c, &bu, (size_t)T * N * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    pk_vk_buf_alloc(c, &bd, (size_t)T * nb * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    pk_vk_buf_upload(c, &bx, x, (size_t)T * N * 4, 0);

    int8_t *qref = xmalloc((size_t)T * N), *qgot = xmalloc((size_t)T * N);
    float  *dref = xmalloc((size_t)T * nb * 4), *dgot = xmalloc((size_t)T * nb * 4);
    uint16_t *hgot = xmalloc((size_t)T * N * 2);

    for (uint32_t fl = 0; fl <= 3; fl++) {
        for (size_t i = 0; i < (size_t)T * N; i++) xa[i] = (fl && isfinite(x[i])) ? ref_act(x[i], fl) : x[i];
        pk_act aref = { qref, dref, N, 32u, T };
        kr->quantize(&aref, xa, N);

        VkBuffer bufs[3] = { bx.buf, bu.buf, bd.buf };
        pk_vk_pc_qcast pc = { T, N, 0, fl };
        run_one(r, &c->pipes.quant_cast, 3, bufs, &pc, (T * nb + 31u) / 32u, 1, 1);
        pk_vk_buf_download(c, qgot, &bu, (size_t)T * N, 0);
        pk_vk_buf_download(c, dgot, &bd, (size_t)T * nb * 4, 0);

        char name[96];
        snprintf(name, sizeof name, "quant_cast q8 fl=%u", fl);
        if (fl == 0) {
            /* Plain quantize must agree bit-for-bit on every normal scale and every int8! */
            check_exact("quant_cast q8 edge d[0..4]", dgot, dref, 5 * 4);
            check_exact("quant_cast q8 edge q[0..4]", qgot, qref, 5 * 32);
            check_exact("quant_cast q8 d", dgot, dref, (size_t)T * nb * 4);
            check_exact("quant_cast q8 q", qgot, qref, (size_t)T * N);
        } else {
            /* Skip NaN/Inf blocks 3,4 for activated checks */
            float *dg = xmalloc((size_t)T * N * 4), *dr = xmalloc((size_t)T * N * 4);
            size_t cnt = 0;
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t b = 0; b < nb; b++) {
                    if (t == 0 && (b == 3 || b == 4)) continue;
                    for (uint32_t k = 0; k < 32; k++) {
                        dg[cnt] = (float)qgot[t * N + b * 32 + k] * dgot[t * nb + b];
                        dr[cnt] = (float)qref[t * N + b * 32 + k] * dref[t * nb + b];
                        cnt++;
                    }
                }
            check_close(name, dg, dr, cnt, 5e-2f, 2e-2f);
            free(dg); free(dr);
        }

        /* FP16 mode (clean inputs without NaN/Inf) */
        if (fl == 0 || fl == 2 || fl == 3) {
            float *xc = xmalloc((size_t)T * N * 4), *xr = xmalloc((size_t)T * N * 4), *xg = xmalloc((size_t)T * N * 4);
            for (size_t i = 0; i < (size_t)T * N; i++) {
                xc[i] = isfinite(x[i]) ? x[i] : 0.0f;
                xr[i] = ref_act(xc[i], fl);
            }
            pk_vk_buf_upload(c, &bx, xc, (size_t)T * N * 4, 0);
            pk_vk_pc_qcast pc16 = { T, N, 1, fl };
            run_one(r, &c->pipes.quant_cast, 3, bufs, &pc16, (T * (N / 2u) + 255u) / 256u, 1, 1);
            pk_vk_buf_download(c, hgot, &bu, (size_t)T * N * 2, 0);
            for (size_t i = 0; i < (size_t)T * N; i++) xg[i] = pk_f16_to_f32(hgot[i]);
            snprintf(name, sizeof name, "quant_cast f16 fl=%u", fl);
            check_close(name, xg, xr, (size_t)T * N, 3e-3f, 2e-3f);
            pk_vk_buf_upload(c, &bx, x, (size_t)T * N * 4, 0);
            free(xc); free(xr); free(xg);
        }
    }

    pk_vk_buf_free(c, &bx); pk_vk_buf_free(c, &bu); pk_vk_buf_free(c, &bd);
    free(x); free(xa); free(qref); free(qgot); free(dref); free(dgot); free(hgot);
}

/* ----------------------------------------------------------- conv3x3s2 --- */

static void test_conv3x3s2(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    const struct { uint32_t Ti, Fi, C, dw, act; } cases[] = {
        { 17,  16,  32, 0, 1 }, /* relu */
        { 35, 128, 256, 0, 1 }, /* relu */
        { 35, 128, 256, 0, 2 }, /* silu (Cohere conv0) */
        { 18,  64, 256, 1, 0 },
        {  9,  32, 256, 1, 0 },
        {  1,   1,  16, 0, 2 }, /* one real tap */
        { 32,  17,  80, 1, 0 }, /* full time tile at the right edge */
    };
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        uint32_t Ti = cases[ci].Ti, Fi = cases[ci].Fi, C = cases[ci].C;
        uint32_t dw = cases[ci].dw, act = cases[ci].act;
        uint32_t To = (Ti + 1u) / 2u, Fo = (Fi + 1u) / 2u, cin = dw ? C : 1u;
        size_t n_in = (size_t)Ti * Fi * cin, n_out = (size_t)To * Fo * C;

        float *in   = xmalloc(n_in * 4);
        float *wb   = xmalloc((size_t)C * 10 * 4);
        float *oref = xmalloc(n_out * 4);
        float *ogot = xmalloc(n_out * 4);
        for (size_t i = 0; i < n_in; i++) in[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)C * 10; i++) wb[i] = frand(0.5f);

        kr->conv3x3s2(oref, in, 0, Ti, Fi, C, (int)dw, wb, wb + (size_t)C * 9, act == 1u, 0, To);
        if (act == 2u) kr->silu(oref, n_out);

        pk_vk_buf bi, bp, bo;
        pk_vk_buf_alloc(c, &bi, n_in * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bp, (size_t)C * 10 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bo, n_out * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bi, in, n_in * 4, 0);
        pk_vk_buf_upload(c, &bp, wb, (size_t)C * 10 * 4, 0);

        VkBuffer bufs[3] = { bi.buf, bp.buf, bo.buf };
        uint32_t fl = (dw ? 1u : 0u) | (act == 1u ? 2u : act == 2u ? 4u : 0u);
        pk_vk_pc_conv2d pc = { Ti, Fi, C, 0, C * 9u, fl };
        run_one(r, &c->pipes.conv3x3s2, 3, bufs, &pc, (C + 63u) / 64u, Fo, (To + 3u) / 4u);
        pk_vk_buf_download(c, ogot, &bo, n_out * 4, 0);

        char name[96];
        snprintf(name, sizeof name, "conv3x3s2 Ti=%u Fi=%u C=%u dw=%u act=%u", Ti, Fi, C, dw, act);
        check_close(name, ogot, oref, n_out, 1e-5f, 1e-5f);

        pk_vk_buf_free(c, &bi); pk_vk_buf_free(c, &bp); pk_vk_buf_free(c, &bo);
        free(in); free(wb); free(oref); free(ogot);
    }
}

/* --------------------------------------------------------- conv_glu_dw --- */

static void test_conv_glu_dw(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    const struct { uint32_t T, D, K; } cases[] = {
        {  1,   64, 9 },
        {  7,   64, 5 },
        { 16,  512, 9 },
        { 37, 1024, 9 },
    };
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        uint32_t T = cases[ci].T, D = cases[ci].D, K = cases[ci].K, nb = D / 32u;
        float *in   = xmalloc((size_t)T * 2 * D * 4);
        float *glu  = xmalloc((size_t)T * D * 4);
        float *wb   = xmalloc((size_t)D * (K + 1) * 4);
        float *oref = xmalloc((size_t)T * D * 4);
        float *ogot = xmalloc((size_t)T * D * 4);
        int8_t *qref = xmalloc((size_t)T * D), *qgot = xmalloc((size_t)T * D);
        float  *dref = xmalloc((size_t)T * nb * 4), *dgot = xmalloc((size_t)T * nb * 4);
        uint16_t *hgot = xmalloc((size_t)T * D * 2);

        for (size_t i = 0; i < (size_t)T * 2 * D; i++) in[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)D * (K + 1); i++) wb[i] = frand(0.5f);

        kr->glu(glu, D, in, 2 * D, T, D);
        kr->dwconv(oref, D, glu, D, T, D, wb, wb + (size_t)D * K, K);
        pk_act aref = { qref, dref, D, 32u, T };
        kr->quantize(&aref, oref, D);

        pk_vk_buf bi, bp, bof, bou, bod;
        pk_vk_buf_alloc(c, &bi,  (size_t)T * 2 * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bp,  (size_t)D * (K + 1) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bof, (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bou, (size_t)T * D * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bod, (size_t)T * nb * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bi, in, (size_t)T * 2 * D * 4, 0);
        pk_vk_buf_upload(c, &bp, wb, (size_t)D * (K + 1) * 4, 0);

        VkBuffer bufs[5] = { bi.buf, bp.buf, bof.buf, bou.buf, bod.buf };
        char name[96];

        /* mode 0: FP32 */
        pk_vk_pc_gludw pc0 = { T, D, K, 0, D * K, 0, T, 0, 0, 0 };
        run_one(r, &c->pipes.conv_glu_dw, 5, bufs, &pc0, D / 32u, (T + 15u) / 16u, 1);
        pk_vk_buf_download(c, ogot, &bof, (size_t)T * D * 4, 0);
        snprintf(name, sizeof name, "conv_glu_dw f32 T=%u D=%u K=%u", T, D, K);
        check_close(name, ogot, oref, (size_t)T * D, 1e-4f, 1e-4f);

        /* mode 1: PK_Q8 */
        pk_vk_pc_gludw pc1 = { T, D, K, 0, D * K, 1, T, 0, 0, 0 };
        run_one(r, &c->pipes.conv_glu_dw, 5, bufs, &pc1, D / 32u, (T + 15u) / 16u, 1);
        pk_vk_buf_download(c, qgot, &bou, (size_t)T * D, 0);
        pk_vk_buf_download(c, dgot, &bod, (size_t)T * nb * 4, 0);
        float *dg = xmalloc((size_t)T * D * 4), *dr = xmalloc((size_t)T * D * 4);
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t d = 0; d < D; d++) {
                dg[t * D + d] = (float)qgot[t * D + d] * dgot[t * nb + d / 32u];
                dr[t * D + d] = (float)qref[t * D + d] * dref[t * nb + d / 32u];
            }
        snprintf(name, sizeof name, "conv_glu_dw q8 T=%u D=%u K=%u", T, D, K);
        check_close(name, dg, dr, (size_t)T * D, 5e-2f, 2e-2f);
        free(dg); free(dr);

        /* mode 2: FP16 */
        pk_vk_pc_gludw pc2 = { T, D, K, 0, D * K, 2, T, 0, 0, 0 };
        run_one(r, &c->pipes.conv_glu_dw, 5, bufs, &pc2, D / 32u, (T + 15u) / 16u, 1);
        pk_vk_buf_download(c, hgot, &bou, (size_t)T * D * 2, 0);
        for (size_t i = 0; i < (size_t)T * D; i++) ogot[i] = pk_f16_to_f32(hgot[i]);
        snprintf(name, sizeof name, "conv_glu_dw f16 T=%u D=%u K=%u", T, D, K);
        check_close(name, ogot, oref, (size_t)T * D, 4e-3f, 2e-3f);

        pk_vk_buf_free(c, &bi); pk_vk_buf_free(c, &bp);
        pk_vk_buf_free(c, &bof); pk_vk_buf_free(c, &bou); pk_vk_buf_free(c, &bod);
        free(in); free(glu); free(wb); free(oref); free(ogot);
        free(qref); free(qgot); free(dref); free(dgot); free(hgot);
    }

    /* Uneven multi-chunk batch B=3: T = {37, 19, 7} packed with stride 37 */
    {
        const uint32_t B = 3, Ts[4] = { 37, 19, 7, 0 }, Ts_max = 37, D = 128, K = 9, nb = D / 32u;
        const size_t tot = (size_t)B * Ts_max;
        float *in   = xmalloc(tot * 2 * D * 4);
        float *glu  = xmalloc((size_t)Ts_max * D * 4);
        float *wb   = xmalloc((size_t)D * (K + 1) * 4);
        float *oref = xmalloc(tot * D * 4);
        float *ogot = xmalloc(tot * D * 4);
        int8_t *qgot = xmalloc(tot * D);
        float  *dgot = xmalloc(tot * nb * 4);

        for (size_t i = 0; i < tot * 2 * D; i++) in[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)D * (K + 1); i++) wb[i] = frand(0.5f);

        for (uint32_t b = 0; b < B; b++) {
            uint32_t T = Ts[b];
            kr->glu(glu, D, in + (size_t)b * Ts_max * 2 * D, 2 * D, T, D);
            kr->dwconv(oref + (size_t)b * Ts_max * D, D, glu, D, T, D, wb, wb + (size_t)D * K, K);
            /* Padding frames [T, Ts_max) must be zero-filled by shader */
            memset(oref + ((size_t)b * Ts_max + T) * D, 0, (size_t)(Ts_max - T) * D * 4);
        }

        pk_vk_buf bi, bp, bof, bou, bod;
        pk_vk_buf_alloc(c, &bi,  tot * 2 * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bp,  (size_t)D * (K + 1) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bof, tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bou, tot * D * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bod, tot * nb * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bi, in, tot * 2 * D * 4, 0);
        pk_vk_buf_upload(c, &bp, wb, (size_t)D * (K + 1) * 4, 0);

        VkBuffer bufs[5] = { bi.buf, bp.buf, bof.buf, bou.buf, bod.buf };
        pk_vk_pc_gludw pc0 = { Ts_max, D, K, 0, D * K, 0, Ts[0], Ts[1], Ts[2], Ts[3] };
        run_one(r, &c->pipes.conv_glu_dw, 5, bufs, &pc0, D / 32u, (Ts_max + 15u) / 16u, B);
        pk_vk_buf_download(c, ogot, &bof, tot * D * 4, 0);
        check_close("conv_glu_dw batch B=3 f32", ogot, oref, tot * D, 1e-4f, 1e-4f);

        pk_vk_pc_gludw pc1 = { Ts_max, D, K, 0, D * K, 1, Ts[0], Ts[1], Ts[2], Ts[3] };
        run_one(r, &c->pipes.conv_glu_dw, 5, bufs, &pc1, D / 32u, (Ts_max + 15u) / 16u, B);
        pk_vk_buf_download(c, qgot, &bou, tot * D, 0);
        pk_vk_buf_download(c, dgot, &bod, tot * nb * 4, 0);
        for (size_t t = 0; t < tot; t++)
            for (uint32_t d = 0; d < D; d++)
                ogot[t * D + d] = (float)qgot[t * D + d] * dgot[t * nb + d / 32u];
        check_close("conv_glu_dw batch B=3 q8", ogot, oref, tot * D, 5e-2f, 2e-2f);

        pk_vk_buf_free(c, &bi); pk_vk_buf_free(c, &bp);
        pk_vk_buf_free(c, &bof); pk_vk_buf_free(c, &bou); pk_vk_buf_free(c, &bod);
        free(in); free(glu); free(wb); free(oref); free(ogot); free(qgot); free(dgot);
    }
}

/* ------------------------------------------------------------- pos_emb --- */

static void test_pos_emb(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    const uint32_t T = 47, D = 1024, R = 2 * T - 1;
    float *freq = xmalloc((D / 2) * 4);
    float *oref = xmalloc((size_t)R * D * 4);
    float *ogot = xmalloc((size_t)R * D * 4);
    for (uint32_t k = 0; k < D / 2; k++) freq[k] = expf(-(float)k * logf(10000.0f) / (float)(D / 2));
    for (uint32_t rr = 0; rr < R; rr++) {
        float pos = (float)((int64_t)T - 1 - rr);
        for (uint32_t k = 0; k < D / 2; k++)
            pk_sincosf(pos * freq[k], &oref[(size_t)rr * D + 2 * k], &oref[(size_t)rr * D + 2 * k + 1]);
    }
    pk_vk_buf bp, bo;
    pk_vk_buf_alloc(c, &bp, (D / 2) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    pk_vk_buf_alloc(c, &bo, (size_t)R * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    pk_vk_buf_upload(c, &bp, freq, (D / 2) * 4, 0);

    VkBuffer bufs[2] = { bp.buf, bo.buf };
    pk_vk_pc_pos pc = { T, D, 0, 0 };
    run_one(r, &c->pipes.pos_emb, 2, bufs, &pc, (R * (D / 2u) + 255u) / 256u, 1, 1);
    pk_vk_buf_download(c, ogot, &bo, (size_t)R * D * 4, 0);
    check_close("pos_emb T=47 D=1024", ogot, oref, (size_t)R * D, 1e-4f, 1e-4f);

    pk_vk_buf_free(c, &bp); pk_vk_buf_free(c, &bo);
    free(freq); free(oref); free(ogot);
}

/* ------------------------------------------------------------ rel_attn --- */

static void test_rel_attn(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    const struct { uint32_t T, H, dk; } cases[] = {
        {  1, 4,  16 },
        { 15, 4,  16 },
        { 16, 4,  16 },
        { 17, 4,  16 },
        { 37, 4,  16 },
        { 17, 8, 128 },
        { 45, 8, 128 },
        { 33, 8, 128 }, /* one key in the last tile */
        { 73, 8, 128 }, /* multi-tile query + key window shift */
    };
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        uint32_t T = cases[ci].T, H = cases[ci].H, dk = cases[ci].dk, D = H * dk, R = 2 * T - 1;
        float scale = 1.0f / sqrtf((float)dk);
        float *Q = xmalloc((size_t)T * D * 4), *K = xmalloc((size_t)T * D * 4), *V = xmalloc((size_t)T * D * 4);
        float *P = xmalloc((size_t)R * D * 4), *buv = xmalloc((size_t)2 * D * 4);
        float *oref = xmalloc((size_t)T * D * 4), *ogot = xmalloc((size_t)T * D * 4);
        float *sc = xmalloc(T * 4);

        for (size_t i = 0; i < (size_t)T * D; i++) { Q[i] = frand(1.0f); K[i] = frand(1.0f); V[i] = frand(1.0f); }
        for (size_t i = 0; i < (size_t)R * D; i++) P[i] = frand(1.0f);
        for (size_t i = 0; i < (size_t)2 * D; i++) buv[i] = frand(0.5f);

        for (uint32_t h = 0; h < H; h++) {
            uint32_t ho = h * dk;
            for (uint32_t i = 0; i < T; i++) {
                for (uint32_t j = 0; j < T; j++) {
                    double s1 = 0.0, s2 = 0.0;
                    uint32_t pr = T - 1 - i + j;
                    for (uint32_t d = 0; d < dk; d++) {
                        s1 += (double)(Q[i * D + ho + d] + buv[ho + d]) * K[j * D + ho + d];
                        s2 += (double)(Q[i * D + ho + d] + buv[D + ho + d]) * P[pr * D + ho + d];
                    }
                    sc[j] = (float)(s1 + s2);
                }
                kr->softmax(sc, T, scale);
                for (uint32_t d = 0; d < dk; d++) {
                    double acc = 0.0;
                    for (uint32_t j = 0; j < T; j++) acc += (double)sc[j] * V[j * D + ho + d];
                    oref[i * D + ho + d] = (float)acc;
                }
            }
        }

        pk_vk_buf bq, bk, bv, bp, bbuv, bo;
        pk_vk_buf_alloc(c, &bq,   (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bk,   (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bv,   (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bp,   (size_t)R * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bbuv, (size_t)2 * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bo,   (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bq, Q, (size_t)T * D * 4, 0);
        pk_vk_buf_upload(c, &bk, K, (size_t)T * D * 4, 0);
        pk_vk_buf_upload(c, &bv, V, (size_t)T * D * 4, 0);
        pk_vk_buf_upload(c, &bp, P, (size_t)R * D * 4, 0);
        pk_vk_buf_upload(c, &bbuv, buv, (size_t)2 * D * 4, 0);

        VkBuffer bufs[6] = { bq.buf, bk.buf, bv.buf, bp.buf, bbuv.buf, bo.buf };
        pk_vk_pc_relattn pc = { T, D, H, dk, 0, D, scale, T, 0, 0, 0 };
        run_one(r, &c->pipes.rel_attn, 6, bufs, &pc, H, (T + 31u) / 32u, 1);
        pk_vk_buf_download(c, ogot, &bo, (size_t)T * D * 4, 0);

        char name[96];
        snprintf(name, sizeof name, "rel_attn T=%u H=%u dk=%u", T, H, dk);
        check_close(name, ogot, oref, (size_t)T * D, 2e-5f, 2e-5f);

        if (dk == 128u && c->pipes.rel_attn_wmma.pipe) {
            pk_vk_buf bau, bad;
            pk_vk_buf_alloc(c, &bau, (size_t)T * D, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bad, (size_t)T * (D / 32u) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            VkBuffer wbufs[8] = { bq.buf, bk.buf, bv.buf, bp.buf, bbuv.buf, bo.buf, bau.buf, bad.buf };
            pk_vk_pc_relattn_wmma wpc = { T, D, H, dk, 0, D, scale, T, 0, 0, 0, 0u };
            const uint32_t bq = c->pipes.rel_attn_bq ? c->pipes.rel_attn_bq : 64u;
            run_one(r, &c->pipes.rel_attn_wmma, 8, wbufs, &wpc, H, (T + bq - 1u) / bq, 1);
            pk_vk_buf_download(c, ogot, &bo, (size_t)T * D * 4, 0);
            snprintf(name, sizeof name, "rel_attn_wmma f32 T=%u H=%u", T, H);
            check_close(name, ogot, oref, (size_t)T * D, 2e-3f, 2e-3f);

            wpc.flags = 1u;
            run_one(r, &c->pipes.rel_attn_wmma, 8, wbufs, &wpc, H, (T + bq - 1u) / bq, 1);
            int8_t *qu = xmalloc((size_t)T * D);
            float  *qd = xmalloc((size_t)T * (D / 32u) * 4u);
            pk_vk_buf_download(c, qu, &bau, (size_t)T * D, 0);
            pk_vk_buf_download(c, qd, &bad, (size_t)T * (D / 32u) * 4u, 0);
            for (size_t i = 0; i < (size_t)T * D; i++) ogot[i] = (float)qu[i] * qd[i / 32u];
            snprintf(name, sizeof name, "rel_attn_wmma q8 T=%u H=%u", T, H);
            check_close(name, ogot, oref, (size_t)T * D, 2e-2f, 2e-2f);
            free(qu); free(qd);
            pk_vk_buf_free(c, &bau); pk_vk_buf_free(c, &bad);
        }

        pk_vk_buf_free(c, &bq); pk_vk_buf_free(c, &bk); pk_vk_buf_free(c, &bv);
        pk_vk_buf_free(c, &bp); pk_vk_buf_free(c, &bbuv); pk_vk_buf_free(c, &bo);
        free(Q); free(K); free(V); free(P); free(buv); free(oref); free(ogot); free(sc);
    }

    /* Uneven multi-chunk batch B=3: T = {37, 19, 7} sharing P(T_stride=37) */
    {
        const uint32_t B = 3, Ts[4] = { 37, 19, 7, 0 }, Ts_max = 37;
        const uint32_t H = 8, dk = 128, D = H * dk, R = 2 * Ts_max - 1;
        const size_t tot = (size_t)B * Ts_max;
        const float scale = 1.0f / sqrtf((float)dk);
        float *Q = xmalloc(tot * D * 4), *K = xmalloc(tot * D * 4), *V = xmalloc(tot * D * 4);
        float *P = xmalloc((size_t)R * D * 4), *buv = xmalloc((size_t)2 * D * 4);
        float *oref = xmalloc(tot * D * 4), *ogot = xmalloc(tot * D * 4);
        float *sc = xmalloc(Ts_max * 4);

        for (size_t i = 0; i < tot * D; i++) { Q[i] = frand(1.0f); K[i] = frand(1.0f); V[i] = frand(1.0f); }
        for (size_t i = 0; i < (size_t)R * D; i++) P[i] = frand(1.0f);
        for (size_t i = 0; i < (size_t)2 * D; i++) buv[i] = frand(0.5f);

        for (uint32_t b = 0; b < B; b++) {
            uint32_t T = Ts[b];
            size_t base = (size_t)b * Ts_max;
            for (uint32_t h = 0; h < H; h++) {
                uint32_t ho = h * dk;
                for (uint32_t i = 0; i < T; i++) {
                    for (uint32_t j = 0; j < T; j++) {
                        double s1 = 0.0, s2 = 0.0;
                        uint32_t pr = Ts_max - 1 - i + j;
                        for (uint32_t d = 0; d < dk; d++) {
                            s1 += (double)(Q[(base + i) * D + ho + d] + buv[ho + d]) * K[(base + j) * D + ho + d];
                            s2 += (double)(Q[(base + i) * D + ho + d] + buv[D + ho + d]) * P[pr * D + ho + d];
                        }
                        sc[j] = (float)(s1 + s2);
                    }
                    kr->softmax(sc, T, scale);
                    for (uint32_t d = 0; d < dk; d++) {
                        double acc = 0.0;
                        for (uint32_t j = 0; j < T; j++) acc += (double)sc[j] * V[(base + j) * D + ho + d];
                        oref[(base + i) * D + ho + d] = (float)acc;
                    }
                }
            }
            memset(oref + (base + T) * D, 0, (size_t)(Ts_max - T) * D * 4);
        }

        pk_vk_buf bq, bk, bv, bp, bbuv, bo;
        pk_vk_buf_alloc(c, &bq,   tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bk,   tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bv,   tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bp,   (size_t)R * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bbuv, (size_t)2 * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bo,   tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bq, Q, tot * D * 4, 0);
        pk_vk_buf_upload(c, &bk, K, tot * D * 4, 0);
        pk_vk_buf_upload(c, &bv, V, tot * D * 4, 0);
        pk_vk_buf_upload(c, &bp, P, (size_t)R * D * 4, 0);
        pk_vk_buf_upload(c, &bbuv, buv, (size_t)2 * D * 4, 0);

        VkBuffer bufs[6] = { bq.buf, bk.buf, bv.buf, bp.buf, bbuv.buf, bo.buf };
        pk_vk_pc_relattn pc = { Ts_max, D, H, dk, 0, D, scale, Ts[0], Ts[1], Ts[2], Ts[3] };
        run_one(r, &c->pipes.rel_attn, 6, bufs, &pc, H, (Ts_max + 31u) / 32u, B);
        pk_vk_buf_download(c, ogot, &bo, tot * D * 4, 0);
        check_close("rel_attn batch B=3 H=8 dk=128", ogot, oref, tot * D, 2e-5f, 2e-5f);

        if (c->pipes.rel_attn_wmma.pipe) {
            pk_vk_buf bau, bad;
            pk_vk_buf_alloc(c, &bau, tot * D, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bad, tot * (D / 32u) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            VkBuffer wbufs[8] = { bq.buf, bk.buf, bv.buf, bp.buf, bbuv.buf, bo.buf, bau.buf, bad.buf };
            pk_vk_pc_relattn_wmma wpc = { Ts_max, D, H, dk, 0, D, scale, Ts[0], Ts[1], Ts[2], Ts[3], 0u };
            const uint32_t bq = c->pipes.rel_attn_bq ? c->pipes.rel_attn_bq : 64u;
            run_one(r, &c->pipes.rel_attn_wmma, 8, wbufs, &wpc, H, (Ts_max + bq - 1u) / bq, B);
            pk_vk_buf_download(c, ogot, &bo, tot * D * 4, 0);
            check_close("rel_attn_wmma f32 batch B=3", ogot, oref, tot * D, 2e-3f, 2e-3f);

            wpc.flags = 1u;
            run_one(r, &c->pipes.rel_attn_wmma, 8, wbufs, &wpc, H, (Ts_max + bq - 1u) / bq, B);
            int8_t *qu = xmalloc(tot * D);
            float  *qd = xmalloc(tot * (D / 32u) * 4u);
            pk_vk_buf_download(c, qu, &bau, tot * D, 0);
            pk_vk_buf_download(c, qd, &bad, tot * (D / 32u) * 4u, 0);
            for (size_t i = 0; i < tot * D; i++) ogot[i] = (float)qu[i] * qd[i / 32u];
            check_close("rel_attn_wmma q8 batch B=3", ogot, oref, tot * D, 2e-2f, 2e-2f);
            free(qu); free(qd);
            pk_vk_buf_free(c, &bau); pk_vk_buf_free(c, &bad);
        }

        pk_vk_buf_free(c, &bq); pk_vk_buf_free(c, &bk); pk_vk_buf_free(c, &bv);
        pk_vk_buf_free(c, &bp); pk_vk_buf_free(c, &bbuv); pk_vk_buf_free(c, &bo);
        free(Q); free(K); free(V); free(P); free(buv); free(oref); free(ogot); free(sc);
    }
}

/* ----------------------------------------------------------- rope_attn --- */

static void test_rope_attn(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    const struct { uint32_t T, H, dk; } cases[] = {
        {  1, 4, 16 },
        { 15, 4, 16 },
        { 17, 4, 16 },
        { 35, 8, 64 },
        { 45, 8, 64 },
    };
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        uint32_t T = cases[ci].T, H = cases[ci].H, dk = cases[ci].dk, D = H * dk, h2 = dk / 2u;
        float scale = 1.0f / sqrtf((float)dk);
        float *Q = xmalloc((size_t)T * D * 4), *K = xmalloc((size_t)T * D * 4), *V = xmalloc((size_t)T * D * 4);
        float *Qr = xmalloc((size_t)T * D * 4), *Kr = xmalloc((size_t)T * D * 4);
        float *cosr = xmalloc((size_t)T * h2 * 4), *sinr = xmalloc((size_t)T * h2 * 4);
        float *oref = xmalloc((size_t)T * D * 4), *ogot = xmalloc((size_t)T * D * 4);
        float *sc = xmalloc(T * 4);

        for (size_t i = 0; i < (size_t)T * D; i++) { Q[i] = frand(1.0f); K[i] = frand(1.0f); V[i] = frand(1.0f); }
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t k = 0; k < h2; k++) {
                float f = powf(10000.0f, -2.0f * (float)k / (float)dk);
                pk_sincosf((float)t * f, &sinr[t * h2 + k], &cosr[t * h2 + k]);
            }

        for (uint32_t t = 0; t < T; t++)
            for (uint32_t h = 0; h < H; h++) {
                uint32_t ho = h * dk;
                for (uint32_t k = 0; k < h2; k++) {
                    float cc = cosr[t * h2 + k], ss = sinr[t * h2 + k];
                    float qa = Q[t * D + ho + k], qb = Q[t * D + ho + k + h2];
                    Qr[t * D + ho + k]      = qa * cc - qb * ss;
                    Qr[t * D + ho + k + h2] = qb * cc + qa * ss;
                    float ka = K[t * D + ho + k], kb = K[t * D + ho + k + h2];
                    Kr[t * D + ho + k]      = ka * cc - kb * ss;
                    Kr[t * D + ho + k + h2] = kb * cc + ka * ss;
                }
            }

        for (uint32_t h = 0; h < H; h++) {
            uint32_t ho = h * dk;
            for (uint32_t i = 0; i < T; i++) {
                for (uint32_t j = 0; j < T; j++) {
                    double s = 0.0;
                    for (uint32_t d = 0; d < dk; d++) s += (double)Qr[i * D + ho + d] * Kr[j * D + ho + d];
                    sc[j] = (float)s;
                }
                kr->softmax(sc, T, scale);
                for (uint32_t d = 0; d < dk; d++) {
                    double acc = 0.0;
                    for (uint32_t j = 0; j < T; j++) acc += (double)sc[j] * V[j * D + ho + d];
                    oref[i * D + ho + d] = (float)acc;
                }
            }
        }

        pk_vk_buf bq, bk, bv, bc, bs, bo;
        pk_vk_buf_alloc(c, &bq, (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bk, (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bv, (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bc, (size_t)T * h2 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bs, (size_t)T * h2 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bo, (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bq, Q, (size_t)T * D * 4, 0);
        pk_vk_buf_upload(c, &bk, K, (size_t)T * D * 4, 0);
        pk_vk_buf_upload(c, &bv, V, (size_t)T * D * 4, 0);
        pk_vk_buf_upload(c, &bc, cosr, (size_t)T * h2 * 4, 0);
        pk_vk_buf_upload(c, &bs, sinr, (size_t)T * h2 * 4, 0);

        VkBuffer bufs[6] = { bq.buf, bk.buf, bv.buf, bc.buf, bs.buf, bo.buf };
        pk_vk_pc_ropeattn pc = { T, D, H, dk, scale };
        run_one(r, &c->pipes.rope_attn, 6, bufs, &pc, H, (T + 31u) / 32u, 1);
        pk_vk_buf_download(c, ogot, &bo, (size_t)T * D * 4, 0);

        char name[96];
        snprintf(name, sizeof name, "rope_attn T=%u H=%u dk=%u", T, H, dk);
        check_close(name, ogot, oref, (size_t)T * D, 2e-5f, 2e-5f);

        pk_vk_buf_free(c, &bq); pk_vk_buf_free(c, &bk); pk_vk_buf_free(c, &bv);
        pk_vk_buf_free(c, &bc); pk_vk_buf_free(c, &bs); pk_vk_buf_free(c, &bo);
        free(Q); free(K); free(V); free(Qr); free(Kr); free(cosr); free(sinr); free(oref); free(ogot); free(sc);
    }
}

/* ------------------------------------------------------------ diar_ops --- */

static void test_diar_ops(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    /* mode 0: 3-frame taps */
    {
        const uint32_t T = 17, P = 192;
        float *in   = xmalloc((size_t)T * P * 4);
        float *oref = xmalloc((size_t)T * 3 * P * 4);
        float *ogot = xmalloc((size_t)T * 3 * P * 4);
        for (size_t i = 0; i < (size_t)T * P; i++) in[i] = frand(2.0f);
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t k = 0; k < 3; k++) {
                int src = (int)t + (int)k - 1;
                if (src >= 0 && src < (int)T)
                    memcpy(oref + (t * 3 + k) * P, in + (size_t)src * P, P * 4);
            }
        pk_vk_buf bi, bo;
        pk_vk_buf_alloc(c, &bi, (size_t)T * P * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bo, (size_t)T * 3 * P * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bi, in, (size_t)T * P * 4, 0);

        VkBuffer bufs[2] = { bi.buf, bo.buf };
        pk_vk_pc_diarop pc = { T, P, 0, 0 };
        run_one(r, &c->pipes.diar_ops, 2, bufs, &pc, (T * 3 * P + 255u) / 256u, 1, 1);
        pk_vk_buf_download(c, ogot, &bo, (size_t)T * 3 * P * 4, 0);
        check_exact("diar_ops taps T=17 P=192", ogot, oref, (size_t)T * 3 * P * 4);

        pk_vk_buf_free(c, &bi); pk_vk_buf_free(c, &bo);
        free(in); free(oref); free(ogot);
    }
    /* mode 1: sigmoid + strip S16 -> S */
    {
        const uint32_t N = 136, S = 8, S16 = 16;
        float *in   = xmalloc((size_t)N * S16 * 4);
        float *oref = xmalloc((size_t)N * S * 4);
        float *ogot = xmalloc((size_t)N * S * 4);
        for (size_t i = 0; i < (size_t)N * S16; i++) in[i] = frand(6.0f);
        for (uint32_t n = 0; n < N; n++)
            for (uint32_t s = 0; s < S; s++)
                oref[n * S + s] = pk_sigmoidf(in[n * S16 + s]);

        pk_vk_buf bi, bo;
        pk_vk_buf_alloc(c, &bi, (size_t)N * S16 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bo, (size_t)N * S * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bi, in, (size_t)N * S16 * 4, 0);

        VkBuffer bufs[2] = { bi.buf, bo.buf };
        pk_vk_pc_diarop pc = { N, S, S16, 1 };
        run_one(r, &c->pipes.diar_ops, 2, bufs, &pc, (N * S + 255u) / 256u, 1, 1);
        pk_vk_buf_download(c, ogot, &bo, (size_t)N * S * 4, 0);
        check_close("diar_ops sigmoid N=136 S=8", ogot, oref, (size_t)N * S, 1e-6f, 1e-6f);

        pk_vk_buf_free(c, &bi); pk_vk_buf_free(c, &bo);
        free(in); free(oref); free(ogot);
    }
}

/* --------------------------------------------------------- cohere_swiglu --- */

static void test_cohere_swiglu(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    const uint32_t T = 13, N = 2304, nb = N / 32u;
    const size_t n = (size_t)T * N;
    float *G = xmalloc(n * 4), *U = xmalloc(n * 4);
    float *oref = xmalloc(n * 4), *ogot = xmalloc(n * 4);
    int8_t *qref = xmalloc(n), *qgot = xmalloc(n);
    float  *dref = xmalloc((size_t)T * nb * 4), *dgot = xmalloc((size_t)T * nb * 4);
    uint16_t *hgot = xmalloc(n * 2);

    /* Large magnitudes up to ~20,000 matching Cohere 2B SwiGLU outliers */
    for (size_t i = 0; i < n; i++) { G[i] = frand(8.0f); U[i] = frand(2500.0f); }
    for (size_t i = 0; i < n; i++) oref[i] = (G[i] * pk_sigmoidf(G[i])) * U[i];
    pk_act aref = { qref, dref, N, 32u, T };
    kr->quantize(&aref, oref, N);

    pk_vk_buf bg, bu, bof, bou, bod;
    pk_vk_buf_alloc(c, &bg,  n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    pk_vk_buf_alloc(c, &bu,  n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    pk_vk_buf_alloc(c, &bof, n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    pk_vk_buf_alloc(c, &bou, n * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    pk_vk_buf_alloc(c, &bod, (size_t)T * nb * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    pk_vk_buf_upload(c, &bg, G, n * 4, 0);
    pk_vk_buf_upload(c, &bu, U, n * 4, 0);

    VkBuffer bufs[5] = { bg.buf, bu.buf, bof.buf, bou.buf, bod.buf };

    /* mode 0: FP32 */
    pk_vk_pc_swiglu pc0 = { T, N, 0u, 1.0f };
    run_one(r, &c->pipes.cohere_swiglu, 5, bufs, &pc0, (uint32_t)((n + 255u) / 256u), 1, 1);
    pk_vk_buf_download(c, ogot, &bof, n * 4, 0);
    check_close("cohere_swiglu f32", ogot, oref, n, 1e-2f, 1e-4f);

    /* mode 1: PK_Q8 qb=32 */
    pk_vk_pc_swiglu pc1 = { T, N, 1u, 1.0f };
    run_one(r, &c->pipes.cohere_swiglu, 5, bufs, &pc1, (T * nb + 31u) / 32u, 1, 1);
    pk_vk_buf_download(c, qgot, &bou, n, 0);
    pk_vk_buf_download(c, dgot, &bod, (size_t)T * nb * 4, 0);
    float *dg = xmalloc(n * 4), *dr = xmalloc(n * 4);
    for (uint32_t t = 0; t < T; t++)
        for (uint32_t k = 0; k < N; k++) {
            dg[t * N + k] = (float)qgot[t * N + k] * dgot[t * nb + k / 32u];
            dr[t * N + k] = (float)qref[t * N + k] * dref[t * nb + k / 32u];
        }
    check_close("cohere_swiglu q8", dg, dr, n, 1.0f, 2e-2f);
    free(dg); free(dr);

    /* mode 2: FP16 scaled by 1/16 (handles ~20,000 outliers cleanly) */
    pk_vk_pc_swiglu pc2 = { T, N, 2u, 0.0625f };
    run_one(r, &c->pipes.cohere_swiglu, 5, bufs, &pc2, (T * (N / 2u) + 255u) / 256u, 1, 1);
    pk_vk_buf_download(c, hgot, &bou, n * 2, 0);
    for (size_t i = 0; i < n; i++) ogot[i] = pk_f16_to_f32(hgot[i]) * 16.0f;
    check_close("cohere_swiglu f16 scaled", ogot, oref, n, 1e-1f, 2e-3f);

    pk_vk_buf_free(c, &bg); pk_vk_buf_free(c, &bu);
    pk_vk_buf_free(c, &bof); pk_vk_buf_free(c, &bou); pk_vk_buf_free(c, &bod);
    free(G); free(U); free(oref); free(ogot); free(qref); free(qgot); free(dref); free(dgot); free(hgot);
}

/* ------------------------------------------- cohere_qknorm_rope + attn --- */

static void test_cohere_attn(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    /* Test tiny dk=16, nano dk=96, and 2B dk=160 including uneven B=3 batching */
    const struct { uint32_t B, Ts[4], H, dk; float qk_scale; } cases[] = {
        { 1, { 17,  0,  0, 0 }, 4,  16,  1.0f },
        { 1, { 45,  0,  0, 0 }, 8,  96, 32.0f },
        { 1, { 37,  0,  0, 0 }, 8, 160, 32.0f },
        { 3, { 37, 19,  7, 0 }, 8,  96,  1.0f },
        { 3, { 35, 17,  9, 0 }, 8, 160, 32.0f },
        { 4, { 33, 32, 16, 1 }, 8, 160,  1.0f },
    };
    const float eps = 2.44140625e-10f;
    for (size_t ci = 0; ci < sizeof cases / sizeof cases[0]; ci++) {
        uint32_t B = cases[ci].B, H = cases[ci].H, dk = cases[ci].dk, D = H * dk, h2 = dk / 2u;
        uint32_t Ts_max = 0;
        for (uint32_t b = 0; b < B; b++) if (cases[ci].Ts[b] > Ts_max) Ts_max = cases[ci].Ts[b];
        size_t tot = (size_t)B * Ts_max;
        float qk_sc = cases[ci].qk_scale, scale = 1.0f / sqrtf((float)dk);

        float *Q    = xmalloc(tot * D * 4), *K    = xmalloc(tot * D * 4), *V = xmalloc(tot * D * 4);
        float *Qs   = xmalloc(tot * D * 4), *Ks   = xmalloc(tot * D * 4);
        float *Qref = xmalloc(tot * D * 4), *Kref = xmalloc(tot * D * 4);
        float *Qgot = xmalloc(tot * D * 4), *Kgot = xmalloc(tot * D * 4);
        float *qkn  = xmalloc((size_t)2 * dk * 4);
        float *cosr = xmalloc((size_t)Ts_max * h2 * 4), *sinr = xmalloc((size_t)Ts_max * h2 * 4);
        float *oref = xmalloc(tot * D * 4), *ogot = xmalloc(tot * D * 4);
        float *sc   = xmalloc(Ts_max * 4);

        for (size_t i = 0; i < tot * D; i++) {
            Q[i] = frand(0.002f); /* small pre-norm Q/K matching Cohere 2B */
            K[i] = frand(0.002f);
            V[i] = frand(1.0f);
            Qs[i] = Q[i] * qk_sc;
            Ks[i] = K[i] * qk_sc;
        }
        for (uint32_t i = 0; i < 2u * dk; i++) qkn[i] = frand(2.0f);
        for (uint32_t t = 0; t < Ts_max; t++)
            for (uint32_t k = 0; k < h2; k++) {
                float f = powf(10000.0f, -2.0f * (float)k / (float)dk);
                pk_sincosf((float)t * f, &sinr[t * h2 + k], &cosr[t * h2 + k]);
            }

        /* CPU reference: per-head RMSNorm + RoPE + FlashAttention */
        memcpy(Qref, Q, tot * D * 4);
        memcpy(Kref, K, tot * D * 4);
        for (uint32_t b = 0; b < B; b++) {
            uint32_t T = cases[ci].Ts[b];
            size_t base = (size_t)b * Ts_max;
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t h = 0; h < H; h++) {
                    float *qh = Qref + (base + t) * D + h * dk;
                    float *kh = Kref + (base + t) * D + h * dk;
                    kr->rmsnorm(qh, dk, qh, dk, 1, dk, qkn, eps);
                    kr->rmsnorm(kh, dk, kh, dk, 1, dk, qkn + dk, eps);
                    for (uint32_t k = 0; k < h2; k++) {
                        float cc = cosr[t * h2 + k], ss = sinr[t * h2 + k];
                        float qa = qh[k], qb = qh[k + h2];
                        qh[k] = qa * cc - qb * ss; qh[k + h2] = qb * cc + qa * ss;
                        float ka = kh[k], kb = kh[k + h2];
                        kh[k] = ka * cc - kb * ss; kh[k + h2] = kb * cc + ka * ss;
                    }
                }
            for (uint32_t h = 0; h < H; h++) {
                uint32_t ho = h * dk;
                for (uint32_t i = 0; i < T; i++) {
                    for (uint32_t j = 0; j < T; j++) {
                        double s = 0.0;
                        for (uint32_t d = 0; d < dk; d++)
                            s += (double)Qref[(base + i) * D + ho + d] * Kref[(base + j) * D + ho + d];
                        sc[j] = (float)s;
                    }
                    kr->softmax(sc, T, scale);
                    for (uint32_t d = 0; d < dk; d++) {
                        double acc = 0.0;
                        for (uint32_t j = 0; j < T; j++) acc += (double)sc[j] * V[(base + j) * D + ho + d];
                        oref[(base + i) * D + ho + d] = (float)acc;
                    }
                }
            }
            memset(oref + (base + T) * D, 0, (size_t)(Ts_max - T) * D * 4);
        }

        pk_vk_buf bq, bk, bv, bp, bc, bs, bo;
        pk_vk_buf_alloc(c, &bq, tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bk, tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bv, tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bp, (size_t)2 * dk * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bc, (size_t)Ts_max * h2 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bs, (size_t)Ts_max * h2 * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bo, tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bq, Qs, tot * D * 4, 0);
        pk_vk_buf_upload(c, &bk, Ks, tot * D * 4, 0);
        pk_vk_buf_upload(c, &bv, V, tot * D * 4, 0);
        pk_vk_buf_upload(c, &bp, qkn, (size_t)2 * dk * 4, 0);
        pk_vk_buf_upload(c, &bc, cosr, (size_t)Ts_max * h2 * 4, 0);
        pk_vk_buf_upload(c, &bs, sinr, (size_t)Ts_max * h2 * 4, 0);

        VkBuffer qk_bufs[5] = { bq.buf, bk.buf, bp.buf, bc.buf, bs.buf };
        pk_vk_pc_co_qk pc_qk = { Ts_max, D, H, dk, 0, dk, eps * qk_sc * qk_sc,
                                 cases[ci].Ts[0], cases[ci].Ts[1], cases[ci].Ts[2], cases[ci].Ts[3] };
        run_one(r, &c->pipes.cohere_qknorm_rope, 5, qk_bufs, &pc_qk, 2u * H, Ts_max, B);
        pk_vk_buf_download(c, Qgot, &bq, tot * D * 4, 0);
        pk_vk_buf_download(c, Kgot, &bk, tot * D * 4, 0);

        char name[96];
        for (uint32_t b = 0; b < B; b++) {
            size_t off = (size_t)b * Ts_max * D, cnt = (size_t)cases[ci].Ts[b] * D;
            snprintf(name, sizeof name, "cohere_qknorm_rope Q B=%u b=%u dk=%u sc=%.0f", B, b, dk, qk_sc);
            check_close(name, Qgot + off, Qref + off, cnt, 2e-5f, 2e-5f);
            snprintf(name, sizeof name, "cohere_qknorm_rope K B=%u b=%u dk=%u sc=%.0f", B, b, dk, qk_sc);
            check_close(name, Kgot + off, Kref + off, cnt, 2e-5f, 2e-5f);
        }

        VkBuffer at_bufs[4] = { bq.buf, bk.buf, bv.buf, bo.buf };
        pk_vk_pc_co_attn pc_at = { Ts_max, D, H, dk, scale,
                                   cases[ci].Ts[0], cases[ci].Ts[1], cases[ci].Ts[2], cases[ci].Ts[3] };
        run_one(r, &c->pipes.cohere_attn, 4, at_bufs, &pc_at, H, (Ts_max + 31u) / 32u, B);
        pk_vk_buf_download(c, ogot, &bo, tot * D * 4, 0);
        snprintf(name, sizeof name, "cohere_attn B=%u H=%u dk=%u sc=%.0f", B, H, dk, qk_sc);
        check_close(name, ogot, oref, tot * D, 2e-5f, 2e-5f);

        const pk_vk_pipe *cw = (dk == 96u)  ? &c->pipes.cohere_attn_wmma96
                             : (dk == 160u) ? &c->pipes.cohere_attn_wmma160 : NULL;
        if (cw && cw->pipe) {
            pk_vk_buf bau, bad;
            pk_vk_buf_alloc(c, &bau, tot * D, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bad, tot * (D / 32u) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            VkBuffer wbufs[6] = { bq.buf, bk.buf, bv.buf, bo.buf, bau.buf, bad.buf };
            pk_vk_pc_co_attn_wmma wpc = { Ts_max, D, H, dk, scale,
                                          cases[ci].Ts[0], cases[ci].Ts[1], cases[ci].Ts[2], cases[ci].Ts[3], 0u };
            run_one(r, cw, 6, wbufs, &wpc, H, (Ts_max + 63u) / 64u, B);
            pk_vk_buf_download(c, ogot, &bo, tot * D * 4, 0);
            snprintf(name, sizeof name, "cohere_attn_wmma f32 B=%u dk=%u", B, dk);
            check_close(name, ogot, oref, tot * D, 2e-3f, 2e-3f);

            wpc.flags = 1u;
            run_one(r, cw, 6, wbufs, &wpc, H, (Ts_max + 63u) / 64u, B);
            int8_t *qu = xmalloc(tot * D);
            float  *qd = xmalloc(tot * (D / 32u) * 4u);
            pk_vk_buf_download(c, qu, &bau, tot * D, 0);
            pk_vk_buf_download(c, qd, &bad, tot * (D / 32u) * 4u, 0);
            for (size_t i = 0; i < tot * D; i++) ogot[i] = (float)qu[i] * qd[i / 32u];
            snprintf(name, sizeof name, "cohere_attn_wmma q8 B=%u dk=%u", B, dk);
            check_close(name, ogot, oref, tot * D, 2e-2f, 2e-2f);
            free(qu); free(qd);
            pk_vk_buf_free(c, &bau); pk_vk_buf_free(c, &bad);
        }

        pk_vk_buf_free(c, &bq); pk_vk_buf_free(c, &bk); pk_vk_buf_free(c, &bv);
        pk_vk_buf_free(c, &bp); pk_vk_buf_free(c, &bc); pk_vk_buf_free(c, &bs); pk_vk_buf_free(c, &bo);
        free(Q); free(K); free(V); free(Qs); free(Ks); free(Qref); free(Kref);
        free(Qgot); free(Kgot); free(qkn); free(cosr); free(sinr); free(oref); free(ogot); free(sc);
    }
}

static void test_qwen_dec_ops(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    if (c->pipes.qw_prefill_attn.pipe) {
        const uint32_t T = 73u, QH = 4u, KH = 2u, HD = 128u, Q = QH * HD, KV = KH * HD;
        const float scale = 1.0f / sqrtf((float)HD);
        float *Qf = xmalloc((size_t)T * Q * 4u);
        float *Kf = xmalloc((size_t)T * KV * 4u);
        float *Vf = xmalloc((size_t)T * KV * 4u);
        float *oref = xmalloc((size_t)T * Q * 4u);
        float *ogot = xmalloc((size_t)T * Q * 4u);
        float *sc = xmalloc((size_t)T * 4u);
        for (size_t i = 0; i < (size_t)T * Q; i++) Qf[i] = frand(1.0f);
        for (size_t i = 0; i < (size_t)T * KV; i++) { Kf[i] = frand(1.0f); Vf[i] = frand(1.0f); }
        for (uint32_t h = 0; h < QH; h++) {
            uint32_t kh = h / (QH / KH);
            for (uint32_t i = 0; i < T; i++) {
                for (uint32_t j = 0; j <= i; j++) {
                    double s = 0.0;
                    for (uint32_t d = 0; d < HD; d++)
                        s += (double)Qf[(size_t)i * Q + h * HD + d] * Kf[(size_t)j * KV + kh * HD + d];
                    sc[j] = (float)s;
                }
                kr->softmax(sc, i + 1u, scale);
                for (uint32_t d = 0; d < HD; d++) {
                    double acc = 0.0;
                    for (uint32_t j = 0; j <= i; j++) acc += (double)sc[j] * Vf[(size_t)j * KV + kh * HD + d];
                    oref[(size_t)i * Q + h * HD + d] = (float)acc;
                }
            }
        }
        pk_vk_buf bq, bk, bv, bau, bad;
        pk_vk_buf_alloc(c, &bq,  (size_t)T * Q * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bk,  (size_t)T * KV * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bv,  (size_t)T * KV * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bau, (size_t)T * Q, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bad, (size_t)T * (Q / 32u) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bq, Qf, (size_t)T * Q * 4u, 0);
        pk_vk_buf_upload(c, &bk, Kf, (size_t)T * KV * 4u, 0);
        pk_vk_buf_upload(c, &bv, Vf, (size_t)T * KV * 4u, 0);

        VkBuffer bufs[5] = { bq.buf, bk.buf, bv.buf, bau.buf, bad.buf };
        pk_vk_pc_pf_attn pc = { T, QH, KH, scale };
        int8_t *qu = xmalloc((size_t)T * Q);
        float  *qd = xmalloc((size_t)T * (Q / 32u) * 4u);

        run_one(r, &c->pipes.qw_prefill_attn, 5, bufs, &pc, QH, (T + 31u) / 32u, 1);
        pk_vk_buf_download(c, qu, &bau, (size_t)T * Q, 0);
        pk_vk_buf_download(c, qd, &bad, (size_t)T * (Q / 32u) * 4u, 0);
        for (size_t i = 0; i < (size_t)T * Q; i++) ogot[i] = (float)qu[i] * qd[i / 32u];
        check_close("qw_prefill_attn T=73", ogot, oref, (size_t)T * Q, 2e-2f, 2e-2f);

        if (c->pipes.qw_prefill_attn_wmma.pipe) {
            run_one(r, &c->pipes.qw_prefill_attn_wmma, 5, bufs, &pc, QH, (T + 31u) / 32u, 1);
            pk_vk_buf_download(c, qu, &bau, (size_t)T * Q, 0);
            pk_vk_buf_download(c, qd, &bad, (size_t)T * (Q / 32u) * 4u, 0);
            for (size_t i = 0; i < (size_t)T * Q; i++) ogot[i] = (float)qu[i] * qd[i / 32u];
            check_close("qw_prefill_attn_wmma T=73", ogot, oref, (size_t)T * Q, 2e-2f, 2e-2f);
        }

        free(qu); free(qd); free(Qf); free(Kf); free(Vf); free(oref); free(ogot); free(sc);
        pk_vk_buf_free(c, &bq); pk_vk_buf_free(c, &bk); pk_vk_buf_free(c, &bv);
        pk_vk_buf_free(c, &bau); pk_vk_buf_free(c, &bad);
    }

    if (c->pipes.qw_enc_attn.pipe) {
        const uint32_t A = 137u, H = 4u, HD = 64u, D = H * HD, W = 100u;
        const float scale = 1.0f / sqrtf((float)HD);
        float *QKV = xmalloc((size_t)A * 3u * D * 4u);
        float *oref = xmalloc((size_t)A * D * 4u), *ogot = xmalloc((size_t)A * D * 4u);
        float *sc = xmalloc((size_t)W * 4u);
        for (size_t i = 0; i < (size_t)A * 3u * D; i++) QKV[i] = frand(1.0f);
        for (uint32_t ws = 0; ws < A; ws += W) {
            uint32_t we = (ws + W < A) ? (ws + W) : A;
            uint32_t wn = we - ws;
            for (uint32_t h = 0; h < H; h++) {
                for (uint32_t i = 0; i < wn; i++) {
                    for (uint32_t j = 0; j < wn; j++) {
                        double s = 0.0;
                        for (uint32_t d = 0; d < HD; d++)
                            s += (double)QKV[(size_t)(ws + i) * 3u * D + h * HD + d]
                               * QKV[(size_t)(ws + j) * 3u * D + D + h * HD + d];
                        sc[j] = (float)s;
                    }
                    kr->softmax(sc, wn, scale);
                    for (uint32_t d = 0; d < HD; d++) {
                        double acc = 0.0;
                        for (uint32_t j = 0; j < wn; j++)
                            acc += (double)sc[j] * QKV[(size_t)(ws + j) * 3u * D + 2u * D + h * HD + d];
                        oref[(size_t)(ws + i) * D + h * HD + d] = (float)acc;
                    }
                }
            }
        }
        pk_vk_buf bqkv, bau, bad;
        pk_vk_buf_alloc(c, &bqkv, (size_t)A * 3u * D * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bau,  (size_t)A * D, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bad,  (size_t)A * (D / 32u) * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bqkv, QKV, (size_t)A * 3u * D * 4u, 0);
        VkBuffer bufs[3] = { bqkv.buf, bau.buf, bad.buf };
        pk_vk_pc_qw_enc_attn pc = { A, D, W, scale };
        int8_t *qu = xmalloc((size_t)A * D);
        float  *qd = xmalloc((size_t)A * (D / 32u) * 4u);

        run_one(r, &c->pipes.qw_enc_attn, 3, bufs, &pc, H, (W + 31u) / 32u, (A + W - 1u) / W);
        pk_vk_buf_download(c, qu, &bau, (size_t)A * D, 0);
        pk_vk_buf_download(c, qd, &bad, (size_t)A * (D / 32u) * 4u, 0);
        for (size_t i = 0; i < (size_t)A * D; i++) ogot[i] = (float)qu[i] * qd[i / 32u];
        check_close("qw_enc_attn A=137 W=100", ogot, oref, (size_t)A * D, 2e-2f, 2e-2f);

        if (c->pipes.qw_enc_attn_xmx.pipe) {
            run_one(r, &c->pipes.qw_enc_attn_xmx, 3, bufs, &pc, H, (W + 31u) / 32u, (A + W - 1u) / W);
            pk_vk_buf_download(c, qu, &bau, (size_t)A * D, 0);
            pk_vk_buf_download(c, qd, &bad, (size_t)A * (D / 32u) * 4u, 0);
            for (size_t i = 0; i < (size_t)A * D; i++) ogot[i] = (float)qu[i] * qd[i / 32u];
            check_close("qw_enc_attn_xmx A=137 W=100", ogot, oref, (size_t)A * D, 2e-2f, 2e-2f);
        }

        free(qu); free(qd); free(QKV); free(oref); free(ogot); free(sc);
        pk_vk_buf_free(c, &bqkv); pk_vk_buf_free(c, &bau); pk_vk_buf_free(c, &bad);
    }

    if (c->pipes.dec_util.pipe) {
        const uint32_t N = 5u, V = 50003u, stride = 50016u, S = 16u;
        float *logits = xmalloc((size_t)N * stride * 4u);
        uint32_t ref[5], got0[5], got34[5];
        for (uint32_t t = 0; t < N; t++) {
            float best = -1e38f; uint32_t bi = 0;
            for (uint32_t i = 0; i < V; i++) {
                float v = frand(5.0f);
                logits[(size_t)t * stride + i] = v;
                if (i == 0 || v > best) { best = v; bi = i; }
            }
            /* Force exact tie across split boundary on token 2 to verify lowest-index rule */
            if (t == 2u) {
                logits[(size_t)t * stride + 1234u]  = 9.5f;
                logits[(size_t)t * stride + 35000u] = 9.5f;
                bi = 1234u;
            }
            ref[t] = bi;
        }
        pk_vk_buf bsrc, bidx, bdst, bout;
        pk_vk_buf_alloc(c, &bsrc, (size_t)N * stride * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bidx, 64u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bdst, (size_t)N * S * 2u * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bout, (size_t)N * 4u, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bsrc, logits, (size_t)N * stride * 4u, 0);
        VkBuffer bufs[4] = { bsrc.buf, bidx.buf, bdst.buf, bout.buf };

        pk_vk_pc_dec_util pc0 = { 0u, N, stride, V, 0u, 0u };
        run_one(r, &c->pipes.dec_util, 4, bufs, &pc0, N, 1, 1);
        pk_vk_buf_download(c, got0, &bout, sizeof got0, 0);

        pk_vk_pc_dec_util pc3 = { 3u, N, stride, V, S, 0u };
        run_one(r, &c->pipes.dec_util, 4, bufs, &pc3, S, N, 1);
        pk_vk_pc_dec_util pc4 = { 4u, N, S, 0u, 0u, 0u };
        run_one(r, &c->pipes.dec_util, 4, bufs, &pc4, N, 1, 1);
        pk_vk_buf_download(c, got34, &bout, sizeof got34, 0);

        g_cases++;
        int bad = 0;
        for (uint32_t t = 0; t < N; t++)
            if (got0[t] != ref[t] || got34[t] != ref[t]) bad++;
        if (bad) {
            g_fail++;
            printf("FAIL dec_util split argmax: %d mismatches\n", bad);
        }
        free(logits);
        pk_vk_buf_free(c, &bsrc); pk_vk_buf_free(c, &bidx);
        pk_vk_buf_free(c, &bdst); pk_vk_buf_free(c, &bout);
    }
}

/* ---------------------------------------------------------- GigaAM ops --- */

static float ga_swish_r(float x) {
    float u = 0.683202862739563f * x - 0.31602001190185547f;
    return u * pk_sigmoidf(u) - 0.012898006476461887f * x + 0.133248575988922f;
}

static float ga_swish_l(float x) {
    float u = 0.639521598815918f * x - 2.087040662765503f;
    return u * pk_sigmoidf(u) - 0.021007252857089043f * x + 0.2303316444158554f;
}

static void test_gigaam_ops(vk_runner *r) {
    pk_vk_ctx *c = r->c;

    /* 1. quant_cast flags 4 (SwishR) and 5 (SwishL) in PK_Q8 and FP16 */
    for (uint32_t fl = 4u; fl <= 5u; fl++) {
        uint32_t T = 17, N = 128, nb = N / 32u;
        float    *in   = xmalloc((size_t)T * N * 4);
        float    *tmp  = xmalloc((size_t)T * N * 4);
        int8_t   *qgot = xmalloc((size_t)T * N);
        float    *dgot = xmalloc((size_t)T * nb * 4);
        uint16_t *hgot = xmalloc((size_t)T * N * 2);
        float    *ogot = xmalloc((size_t)T * N * 4);
        for (size_t i = 0; i < (size_t)T * N; i++) {
            in[i] = frand(4.0f);
            tmp[i] = (fl == 4u) ? ga_swish_r(in[i]) : ga_swish_l(in[i]);
        }
        pk_vk_buf bx, bu, bd;
        pk_vk_buf_alloc(c, &bx, (size_t)T * N * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bu, (size_t)T * N * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bd, (size_t)T * nb * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bx, in, (size_t)T * N * 4, 0);
        VkBuffer bufs[3] = { bx.buf, bu.buf, bd.buf };

        pk_vk_pc_qcast pc0 = { T, N, 0u, fl };
        run_one(r, &c->pipes.quant_cast, 3, bufs, &pc0, (T * nb + 31u) / 32u, 1, 1);
        pk_vk_buf_download(c, qgot, &bu, (size_t)T * N, 0);
        pk_vk_buf_download(c, dgot, &bd, (size_t)T * nb * 4, 0);
        for (uint32_t t = 0; t < T; t++)
            for (uint32_t d = 0; d < N; d++)
                ogot[t * N + d] = (float)qgot[t * N + d] * dgot[t * nb + d / 32u];
        char lbl[64];
        snprintf(lbl, sizeof lbl, "quant_cast q8 flags=%u", fl);
        check_close(lbl, ogot, tmp, (size_t)T * N, 3e-2f, 2e-2f);

        pk_vk_pc_qcast pc1 = { T, N, 1u, fl };
        run_one(r, &c->pipes.quant_cast, 3, bufs, &pc1, (T * (N / 2u) + 255u) / 256u, 1, 1);
        pk_vk_buf_download(c, hgot, &bu, (size_t)T * N * 2, 0);
        for (size_t i = 0; i < (size_t)T * N; i++) ogot[i] = pk_f16_to_f32(hgot[i]);
        snprintf(lbl, sizeof lbl, "quant_cast f16 flags=%u", fl);
        check_close(lbl, ogot, tmp, (size_t)T * N, 4e-3f, 2e-3f);

        pk_vk_buf_free(c, &bx); pk_vk_buf_free(c, &bu); pk_vk_buf_free(c, &bd);
        free(in); free(tmp); free(qgot); free(dgot); free(hgot); free(ogot);
    }

    /* 2. gigaam_fe_conv modes 0, 1, 2 */
    for (uint32_t mode = 0u; mode <= 2u; mode++) {
        uint32_t Ti = 11, Fi = 16;
        uint32_t To = (mode == 1u) ? (Ti + 1u) / 2u : Ti;
        uint32_t Fo = (mode == 1u) ? (Fi - 3u) / 2u + 1u : Fi;
        uint32_t Cin = (mode == 0u) ? 1u : (mode == 1u ? 16u : 32u);
        uint32_t Cout = (mode == 0u) ? 16u : 32u;
        uint32_t w_sz = (mode == 1u) ? Cout * 9u * Cin : Cout * 9u;
        float *in  = xmalloc((size_t)Ti * Fi * Cin * 4);
        float *par = xmalloc((size_t)(w_sz + Cout) * 4);
        float *ref = xmalloc((size_t)To * Fo * Cout * 4);
        float *got = xmalloc((size_t)To * Fo * Cout * 4);
        for (size_t i = 0; i < (size_t)Ti * Fi * Cin; i++) in[i] = frand(1.5f);
        for (size_t i = 0; i < (size_t)(w_sz + Cout); i++) par[i] = frand(0.5f);
        for (uint32_t t = 0; t < To; t++) {
            for (uint32_t f = 0; f < Fo; f++) {
                for (uint32_t ch = 0; ch < Cout; ch++) {
                    float acc = 0.0f;
                    if (mode == 1u) {
                        for (uint32_t dt = 0; dt < 3; dt++) {
                            int ti = (int)(2 * t) + (int)dt - 1;
                            if (ti < 0 || (uint32_t)ti >= Ti) continue;
                            for (uint32_t df = 0; df < 3; df++) {
                                uint32_t fi = 2 * f + df;
                                for (uint32_t ci = 0; ci < Cin; ci++)
                                    acc = pk_fmaf(par[(ch * 9u + dt * 3u + df) * Cin + ci],
                                                  in[((size_t)ti * Fi + fi) * Cin + ci], acc);
                            }
                        }
                    } else {
                        uint32_t lane = (mode == 2u) ? ch : 0u;
                        for (uint32_t dt = 0; dt < 3; dt++) {
                            int ti = (int)t + (int)dt - 2;
                            if (ti < 0 || (uint32_t)ti >= Ti) continue;
                            for (uint32_t df = 0; df < 3; df++) {
                                int fi = (int)f + (int)df - 1;
                                if (fi < 0 || (uint32_t)fi >= Fi) continue;
                                acc = pk_fmaf(par[ch * 9u + dt * 3u + df],
                                              in[((size_t)ti * Fi + (uint32_t)fi) * Cin + lane], acc);
                            }
                        }
                    }
                    float v = acc + par[w_sz + ch];
                    ref[((size_t)t * Fo + f) * Cout + ch] = (mode == 2u) ? v : ga_swish_r(v);
                }
            }
        }
        pk_vk_buf bi, bp, bo;
        pk_vk_buf_alloc(c, &bi, (size_t)Ti * Fi * Cin * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bp, (size_t)(w_sz + Cout) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bo, (size_t)To * Fo * Cout * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bi, in, (size_t)Ti * Fi * Cin * 4, 0);
        pk_vk_buf_upload(c, &bp, par, (size_t)(w_sz + Cout) * 4, 0);
        VkBuffer bufs[3] = { bi.buf, bp.buf, bo.buf };
        pk_vk_pc_ga_fe pc = { Ti, Fi, To, Fo, Cin, Cout, 0u, w_sz, mode };
        run_one(r, &c->pipes.gigaam_fe_conv, 3, bufs, &pc, (Cout + 63u) / 64u, Fo, (To + 3u) / 4u);
        pk_vk_buf_download(c, got, &bo, (size_t)To * Fo * Cout * 4, 0);
        char lbl[48];
        snprintf(lbl, sizeof lbl, "gigaam_fe_conv mode=%u", mode);
        check_close(lbl, got, ref, (size_t)To * Fo * Cout, 1e-4f, 1e-4f);
        pk_vk_buf_free(c, &bi); pk_vk_buf_free(c, &bp); pk_vk_buf_free(c, &bo);
        free(in); free(par); free(ref); free(got);
    }

    /* 3. gigaam_qkv_rope + gigaam_attn (dk=16 and dk=64 uneven B=3) */
    {
        const struct { uint32_t B, Ts[4], stride, H, dk; } cases[2] = {
            { 1, { 19, 0, 0, 0 }, 32, 4, 16 },
            { 3, { 37, 19, 7, 0 }, 40, 4, 64 }
        };
        for (int ci = 0; ci < 2; ci++) {
            uint32_t B = cases[ci].B, stride = cases[ci].stride, H = cases[ci].H, dk = cases[ci].dk;
            uint32_t D = H * dk, hd = dk / 2u;
            size_t tot = (size_t)B * stride;
            float scale = 1.0f / sqrtf((float)dk);
            float *cr   = xmalloc((size_t)stride * hd * 4);
            float *sr   = xmalloc((size_t)stride * hd * 4);
            float *qk   = xmalloc(tot * 2u * D * 4);
            float *vg   = xmalloc(tot * 3u * D * 4);
            float *qkr  = xmalloc(tot * 2u * D * 4);
            float *vgr  = xmalloc(tot * 3u * D * 4);
            float *oref = calloc(tot * D, 4);
            float *ogot = xmalloc(tot * D * 4);
            float *sc   = xmalloc(stride * 4);
            for (uint32_t t = 0; t < stride; t++)
                for (uint32_t d = 0; d < hd; d++)
                    pk_sincosf((float)t * powf(10000.0f, -2.0f * (float)d / (float)dk),
                               &sr[t * hd + d], &cr[t * hd + d]);
            for (size_t i = 0; i < tot * 2u * D; i++) qk[i] = frand(1.0f);
            for (size_t i = 0; i < tot * 3u * D; i++) vg[i] = frand(1.0f);
            memcpy(qkr, qk, tot * 2u * D * 4);
            memcpy(vgr, vg, tot * 3u * D * 4);

            for (uint32_t b = 0; b < B; b++) {
                uint32_t T = cases[ci].Ts[b];
                for (uint32_t t = 0; t < stride; t++) {
                    size_t row = (size_t)b * stride + t;
                    if (t >= T) {
                        memset(qkr + row * 2u * D, 0, 2u * D * 4);
                        memset(vgr + row * 3u * D, 0, D * 4);
                        continue;
                    }
                    for (uint32_t h = 0; h < H; h++) {
                        for (uint32_t d = 0; d < hd; d++) {
                            float cv = cr[t * hd + d], sv = sr[t * hd + d];
                            size_t qo = row * 2u * D + h * dk + 2u * d, ko = qo + D;
                            float q0 = qkr[qo], q1 = qkr[qo + 1];
                            qkr[qo] = q0 * cv - q1 * sv; qkr[qo + 1] = q0 * sv + q1 * cv;
                            float k0 = qkr[ko], k1 = qkr[ko + 1];
                            qkr[ko] = k0 * cv - k1 * sv; qkr[ko + 1] = k0 * sv + k1 * cv;
                        }
                        for (uint32_t d = 0; d < dk; d++) {
                            size_t vo = row * 3u * D + h * dk + d;
                            vgr[vo] *= pk_sigmoidf(vgr[vo + D]);
                        }
                    }
                }
                for (uint32_t h = 0; h < H; h++) {
                    uint32_t ho = h * dk;
                    for (uint32_t i = 0; i < T; i++) {
                        size_t ri = (size_t)b * stride + i;
                        for (uint32_t j = 0; j < T; j++) {
                            size_t rj = (size_t)b * stride + j;
                            double acc = 0.0;
                            for (uint32_t d = 0; d < dk; d++)
                                acc += (double)qkr[ri * 2u * D + ho + d] * qkr[rj * 2u * D + D + ho + d];
                            sc[j] = (float)acc;
                        }
                        kr->softmax(sc, T, scale);
                        for (uint32_t d = 0; d < dk; d++) {
                            double acc = 0.0;
                            for (uint32_t j = 0; j < T; j++)
                                acc += (double)sc[j] * vgr[((size_t)b * stride + j) * 3u * D + ho + d];
                            oref[ri * D + ho + d] = (float)acc * pk_sigmoidf(vgr[ri * 3u * D + 2u * D + ho + d]);
                        }
                    }
                }
            }

            pk_vk_buf bqk, bvg, bc, bs, bo;
            pk_vk_buf_alloc(c, &bqk, tot * 2u * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bvg, tot * 3u * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bc,  (size_t)stride * hd * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bs,  (size_t)stride * hd * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bo,  tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_upload(c, &bqk, qk, tot * 2u * D * 4, 0);
            pk_vk_buf_upload(c, &bvg, vg, tot * 3u * D * 4, 0);
            pk_vk_buf_upload(c, &bc,  cr, (size_t)stride * hd * 4, 0);
            pk_vk_buf_upload(c, &bs,  sr, (size_t)stride * hd * 4, 0);

            VkBuffer rb[4] = { bqk.buf, bvg.buf, bc.buf, bs.buf };
            pk_vk_pc_ga_qkv pcr = { stride, D, H, dk, cases[ci].Ts[0], cases[ci].Ts[1], cases[ci].Ts[2], cases[ci].Ts[3] };
            run_one(r, &c->pipes.gigaam_qkv_rope, 4, rb, &pcr, H, (stride + 3u) / 4u, B);

            VkBuffer ab[3] = { bqk.buf, bvg.buf, bo.buf };
            pk_vk_pc_ga_attn pca = { stride, D, H, dk, scale, cases[ci].Ts[0], cases[ci].Ts[1], cases[ci].Ts[2], cases[ci].Ts[3] };
            run_one(r, &c->pipes.gigaam_attn, 3, ab, &pca, H, (stride + 31u) / 32u, B);
            pk_vk_buf_download(c, ogot, &bo, tot * D * 4, 0);
            char lbl[64];
            snprintf(lbl, sizeof lbl, "gigaam_qkv_rope+attn B=%u dk=%u", B, dk);
            check_close(lbl, ogot, oref, tot * D, 5e-5f, 5e-5f);

            pk_vk_buf_free(c, &bqk); pk_vk_buf_free(c, &bvg); pk_vk_buf_free(c, &bc);
            pk_vk_buf_free(c, &bs); pk_vk_buf_free(c, &bo);
            free(cr); free(sr); free(qk); free(vg); free(qkr); free(vgr); free(oref); free(ogot); free(sc);
        }
    }

    /* 4. gigaam_conv (B=3 uneven, K=3 and K=5, modes 0/1/2) */
    for (uint32_t K = 3u; K <= 5u; K += 2u) {
        uint32_t B = 3, Ts[4] = { 37, 19, 7, 0 }, stride = 40, D = 64, nb = D / 32u, rad = K / 2u;
        size_t tot = (size_t)B * stride;
        float    *in   = xmalloc(tot * 2u * D * 4);
        float    *par  = xmalloc((size_t)D * (K + 2u) * 4);
        float    *oref = calloc(tot * D, 4);
        float    *ogot = xmalloc(tot * D * 4);
        int8_t   *qgot = xmalloc(tot * D);
        float    *dgot = xmalloc(tot * nb * 4);
        uint16_t *hgot = xmalloc(tot * D * 2);
        for (size_t i = 0; i < tot * 2u * D; i++) in[i] = frand(2.0f);
        for (size_t i = 0; i < (size_t)D * (K + 2u); i++) par[i] = frand(0.5f);
        for (uint32_t b = 0; b < B; b++) {
            uint32_t Tv = Ts[b];
            for (uint32_t ch = 0; ch < D; ch++) {
                float sum = 0.0f;
                for (uint32_t t = 0; t < Tv; t++) sum += in[((size_t)b * stride + t) * 2u * D + ch];
                float wm = (sum / (float)Tv) * par[D * (K + 1u) + ch];
                float db = par[D * K + ch];
                for (uint32_t t = 0; t < Tv; t++) {
                    float acc = 0.0f;
                    for (uint32_t j = 0; j < K; j++) {
                        int tf = (int)t + (int)j - (int)rad;
                        if (tf >= 0 && (uint32_t)tf < Tv)
                            acc = pk_fmaf(par[ch * K + j], in[((size_t)b * stride + (uint32_t)tf) * 2u * D + ch], acc);
                    }
                    float gate = in[((size_t)b * stride + t) * 2u * D + D + ch];
                    oref[((size_t)b * stride + t) * D + ch] = ga_swish_r((acc + db + wm) * pk_sigmoidf(gate));
                }
            }
        }
        pk_vk_buf bi, bp, bof, bou, bod;
        pk_vk_buf_alloc(c, &bi,  tot * 2u * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bp,  (size_t)D * (K + 2u) * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bof, tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bou, tot * D * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bod, tot * nb * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bi, in, tot * 2u * D * 4, 0);
        pk_vk_buf_upload(c, &bp, par, (size_t)D * (K + 2u) * 4, 0);
        VkBuffer bufs[5] = { bi.buf, bp.buf, bof.buf, bou.buf, bod.buf };
        char lbl[64];

        pk_vk_pc_ga_conv pc0 = { stride, D, K, 0, D * K, D * (K + 1u), 0, Ts[0], Ts[1], Ts[2], Ts[3] };
        run_one(r, &c->pipes.gigaam_conv, 5, bufs, &pc0, D / 32u, B, 1);
        pk_vk_buf_download(c, ogot, &bof, tot * D * 4, 0);
        snprintf(lbl, sizeof lbl, "gigaam_conv f32 B=3 K=%u", K);
        check_close(lbl, ogot, oref, tot * D, 1e-4f, 1e-4f);

        pk_vk_pc_ga_conv pc1 = { stride, D, K, 0, D * K, D * (K + 1u), 1, Ts[0], Ts[1], Ts[2], Ts[3] };
        run_one(r, &c->pipes.gigaam_conv, 5, bufs, &pc1, D / 32u, B, 1);
        pk_vk_buf_download(c, qgot, &bou, tot * D, 0);
        pk_vk_buf_download(c, dgot, &bod, tot * nb * 4, 0);
        for (size_t t = 0; t < tot; t++)
            for (uint32_t d = 0; d < D; d++)
                ogot[t * D + d] = (float)qgot[t * D + d] * dgot[t * nb + d / 32u];
        snprintf(lbl, sizeof lbl, "gigaam_conv q8 B=3 K=%u", K);
        check_close(lbl, ogot, oref, tot * D, 5e-2f, 2e-2f);

        pk_vk_pc_ga_conv pc2 = { stride, D, K, 0, D * K, D * (K + 1u), 2, Ts[0], Ts[1], Ts[2], Ts[3] };
        run_one(r, &c->pipes.gigaam_conv, 5, bufs, &pc2, D / 32u, B, 1);
        pk_vk_buf_download(c, hgot, &bou, tot * D * 2, 0);
        for (size_t i = 0; i < tot * D; i++) ogot[i] = pk_f16_to_f32(hgot[i]);
        snprintf(lbl, sizeof lbl, "gigaam_conv f16 B=3 K=%u", K);
        check_close(lbl, ogot, oref, tot * D, 4e-3f, 2e-3f);

        pk_vk_buf_free(c, &bi); pk_vk_buf_free(c, &bp);
        pk_vk_buf_free(c, &bof); pk_vk_buf_free(c, &bou); pk_vk_buf_free(c, &bod);
        free(in); free(par); free(oref); free(ogot); free(qgot); free(dgot); free(hgot);
    }

    /* gigaam_post mode 1 every way the encoder asks for it: with FiLM and
     * without, a next layer's input written as PK_Q8, FP16 or (a stack's last
     * layer) not at all, over a few frames and a whole chunk's. X, Lres and
     * Bypass are each read back: a layer reads the first two, and nothing
     * reads Bypass before the stack ends. */
    for (int k = 0; k < 24; k++) {
        const uint32_t D = (k & 1) ? 1280u : 1024u, film = (k >> 1) & 1, T = (k & 4) ? 256u : 9u, q = (uint32_t)k / 8u;
        const size_t n = (size_t)T * D;
        const float eps = 1e-6f, rs = 0.92f;
        float *x = xmalloc(n * 4), *b = xmalloc(n * 4), *l = xmalloc(n * 4), *par = xmalloc((size_t)3u * D * 4);
        float *xr = xmalloc(n * 4), *br = xmalloc(n * 4), *got = xmalloc(n * 4);
        for (size_t i = 0; i < n; i++) { x[i] = frand(2.0f); b[i] = frand(2.0f); l[i] = frand(2.0f); }
        for (size_t i = 0; i < (size_t)3u * D; i++) par[i] = frand(0.5f) + (i < D ? 1.0f : 0.0f);
        for (uint32_t t = 0; t < T; t++) {
            float ss = 0.0f;
            for (uint32_t d = 0; d < D; d++) {
                const size_t i = (size_t)t * D + d;
                xr[i] = l[i] + 0.25f * (x[i] - l[i]);
                ss += xr[i] * xr[i];
            }
            const float inv = 1.0f / sqrtf(ss / (float)D + eps);
            for (uint32_t d = 0; d < D; d++) {
                const size_t i = (size_t)t * D + d;
                xr[i] = xr[i] * inv * par[d];
                if (film) xr[i] = xr[i] * (1.0f + par[D + d]) + par[2u * D + d];
                br[i] = b[i] + rs * xr[i];
            }
        }
        pk_vk_buf bx, bb, bl, bp, bu, bd;
        pk_vk_buf_alloc(c, &bx, n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bb, n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bl, n * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bp, (size_t)3u * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bu, n * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_alloc(c, &bd, n / 32u * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bx, x, n * 4, 0);
        pk_vk_buf_upload(c, &bb, b, n * 4, 0);
        pk_vk_buf_upload(c, &bl, l, n * 4, 0);
        pk_vk_buf_upload(c, &bp, par, (size_t)3u * D * 4, 0);
        VkBuffer bufs[6] = { bx.buf, bb.buf, bl.buf, bp.buf, bu.buf, bd.buf };
        pk_vk_pc_ga_post pc = { T, D, 0, film ? D : 0xffffffffu, eps, rs, 1u, q, 0, 0, 0, 0 };
        run_one(r, &c->pipes.gigaam_post, 6, bufs, &pc, T, 1, 1);
        struct { const char *name; pk_vk_buf *buf; const float *ref; } out[3] = {
            { "X", &bx, xr }, { "Lres", &bl, xr }, { "Bypass", &bb, br }
        };
        for (int o = 0; o < 3; o++) {
            char lbl[80];
            pk_vk_buf_download(c, got, out[o].buf, n * 4, 0);
            snprintf(lbl, sizeof lbl, "gigaam_post layer %s D=%u T=%u q_out=%u%s", out[o].name, D, T, q, film ? " film" : "");
            check_close(lbl, got, out[o].ref, n, 5e-5f, 5e-5f);
        }
        pk_vk_buf_free(c, &bx); pk_vk_buf_free(c, &bb); pk_vk_buf_free(c, &bl);
        pk_vk_buf_free(c, &bp); pk_vk_buf_free(c, &bu); pk_vk_buf_free(c, &bd);
        free(x); free(b); free(l); free(par); free(xr); free(br); free(got);
    }

    /* 5. gigaam_post modes 0, 1 (D=64, 1024, 1280 with FiLM + Q8/FP16), 2, 3 */
    {
        const uint32_t Ds[3] = { 64, 1024, 1280 };
        for (int di = 0; di < 3; di++) {
            uint32_t T = 9, D = Ds[di], nb = D / 32u;
            float    *x = xmalloc((size_t)T * D * 4), *b = xmalloc((size_t)T * D * 4), *l = xmalloc((size_t)T * D * 4);
            float    *par = xmalloc((size_t)3u * D * 4);
            float    *xr = xmalloc((size_t)T * D * 4), *br = xmalloc((size_t)T * D * 4);
            float    *xg = xmalloc((size_t)T * D * 4), *bg = xmalloc((size_t)T * D * 4);
            int8_t   *gq = xmalloc((size_t)T * D);
            float    *gd = xmalloc((size_t)T * nb * 4);
            uint16_t *gh = xmalloc((size_t)T * D * 2);
            for (size_t i = 0; i < (size_t)T * D; i++) { x[i] = frand(2.0f); b[i] = frand(2.0f); l[i] = frand(2.0f); }
            for (size_t i = 0; i < (size_t)3u * D; i++) par[i] = frand(0.5f) + (i < D ? 1.0f : 0.0f);

            pk_vk_buf bx, bb, bl, bp, bu, bd;
            pk_vk_buf_alloc(c, &bx, (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bb, (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bl, (size_t)T * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bp, (size_t)3u * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bu, (size_t)T * D * 2, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_alloc(c, &bd, (size_t)T * nb * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
            pk_vk_buf_upload(c, &bp, par, (size_t)3u * D * 4, 0);
            VkBuffer bufs[6] = { bx.buf, bb.buf, bl.buf, bp.buf, bu.buf, bd.buf };

            float eps = 1e-5f, rs = 0.35f;
            for (uint32_t t = 0; t < T; t++) {
                float ss = 0.0f;
                for (uint32_t d = 0; d < D; d++) {
                    float v = l[t * D + d] + 0.25f * (x[t * D + d] - l[t * D + d]);
                    xr[t * D + d] = v;
                    ss += v * v;
                }
                float inv = 1.0f / sqrtf(ss / (float)D + eps);
                for (uint32_t d = 0; d < D; d++) {
                    float v = xr[t * D + d] * inv * par[d];
                    v = v * (1.0f + par[D + d]) + par[2u * D + d];
                    xr[t * D + d] = v;
                    br[t * D + d] = b[t * D + d] + rs * v;
                }
            }
            pk_vk_buf_upload(c, &bx, x, (size_t)T * D * 4, 0);
            pk_vk_buf_upload(c, &bb, b, (size_t)T * D * 4, 0);
            pk_vk_buf_upload(c, &bl, l, (size_t)T * D * 4, 0);
            pk_vk_pc_ga_post pc1 = { T, D, 0, D, eps, rs, 1u, 1u, 0, 0, 0, 0 };
            run_one(r, &c->pipes.gigaam_post, 6, bufs, &pc1, T, 1, 1);
            pk_vk_buf_download(c, xg, &bx, (size_t)T * D * 4, 0);
            pk_vk_buf_download(c, bg, &bb, (size_t)T * D * 4, 0);
            pk_vk_buf_download(c, gq, &bu, (size_t)T * D, 0);
            pk_vk_buf_download(c, gd, &bd, (size_t)T * nb * 4, 0);
            char lbl[64];
            snprintf(lbl, sizeof lbl, "gigaam_post mode=1 film X D=%u", D);
            check_close(lbl, xg, xr, (size_t)T * D, 5e-5f, 5e-5f);
            snprintf(lbl, sizeof lbl, "gigaam_post mode=1 film B D=%u", D);
            check_close(lbl, bg, br, (size_t)T * D, 5e-5f, 5e-5f);
            for (uint32_t t = 0; t < T; t++)
                for (uint32_t d = 0; d < D; d++)
                    xg[t * D + d] = (float)gq[t * D + d] * gd[t * nb + d / 32u];
            snprintf(lbl, sizeof lbl, "gigaam_post mode=1 q8 D=%u", D);
            check_close(lbl, xg, xr, (size_t)T * D, 3e-2f, 2e-2f);

            pk_vk_buf_upload(c, &bx, x, (size_t)T * D * 4, 0);
            pk_vk_buf_upload(c, &bb, b, (size_t)T * D * 4, 0);
            pk_vk_buf_upload(c, &bl, l, (size_t)T * D * 4, 0);
            pk_vk_pc_ga_post pc1h = { T, D, 0, D, eps, rs, 1u, 2u, 0, 0, 0, 0 };
            run_one(r, &c->pipes.gigaam_post, 6, bufs, &pc1h, T, 1, 1);
            pk_vk_buf_download(c, gh, &bu, (size_t)T * D * 2, 0);
            for (size_t i = 0; i < (size_t)T * D; i++) xg[i] = pk_f16_to_f32(gh[i]);
            snprintf(lbl, sizeof lbl, "gigaam_post mode=1 f16 D=%u", D);
            check_close(lbl, xg, xr, (size_t)T * D, 4e-3f, 2e-3f);

            if (D == 1024u) {
                float sc0 = 1.7f, eps2 = 1e-10f;
                for (uint32_t t = 0; t < T; t++) {
                    float ss = 0.0f;
                    for (uint32_t d = 0; d < D; d++) ss += x[t * D + d] * x[t * D + d];
                    float s = sc0 / sqrtf(ss / (float)D + eps2);
                    for (uint32_t d = 0; d < D; d++) xr[t * D + d] = x[t * D + d] * s;
                }
                pk_vk_buf_upload(c, &bx, x, (size_t)T * D * 4, 0);
                pk_vk_pc_ga_post pc2 = { T, D, 0, 0xffffffffu, sc0, eps2, 2u, 0u, 0, 0, 0, 0 };
                run_one(r, &c->pipes.gigaam_post, 6, bufs, &pc2, T, 1, 1);
                pk_vk_buf_download(c, xg, &bx, (size_t)T * D * 4, 0);
                check_close("gigaam_post mode=2 outnorm D=1024", xg, xr, (size_t)T * D, 5e-5f, 5e-5f);
            }

            pk_vk_buf_free(c, &bx); pk_vk_buf_free(c, &bb); pk_vk_buf_free(c, &bl);
            pk_vk_buf_free(c, &bp); pk_vk_buf_free(c, &bu); pk_vk_buf_free(c, &bd);
            free(x); free(b); free(l); free(par); free(xr); free(br); free(xg); free(bg);
            free(gq); free(gd); free(gh);
        }

        /* mode 3: tail zeroing B=3 */
        uint32_t B = 3, stride = 32, D = 64, Ts[4] = { 17, 9, 3, 0 };
        size_t tot = (size_t)B * stride;
        float *x = xmalloc(tot * D * 4), *xr = xmalloc(tot * D * 4), *xg = xmalloc(tot * D * 4);
        for (size_t i = 0; i < tot * D; i++) x[i] = xr[i] = frand(2.0f) + 1.0f;
        for (uint32_t b = 0; b < B; b++)
            memset(xr + ((size_t)b * stride + Ts[b]) * D, 0, (size_t)(stride - Ts[b]) * D * 4);
        pk_vk_buf bx;
        pk_vk_buf_alloc(c, &bx, tot * D * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
        pk_vk_buf_upload(c, &bx, x, tot * D * 4, 0);
        VkBuffer bufs[6] = { bx.buf, bx.buf, bx.buf, bx.buf, bx.buf, bx.buf };
        pk_vk_pc_ga_post pc3 = { stride, D, 0, 0xffffffffu, 0.0f, 0.0f, 3u, 0u, Ts[0], Ts[1], Ts[2], Ts[3] };
        run_one(r, &c->pipes.gigaam_post, 6, bufs, &pc3, stride, B, 1);
        pk_vk_buf_download(c, xg, &bx, tot * D * 4, 0);
        check_close("gigaam_post mode=3 tail zero", xg, xr, tot * D, 0.0f, 0.0f);
        pk_vk_buf_free(c, &bx);
        free(x); free(xr); free(xg);
    }
}

/* pk_vk_submit_done's answer is whether a submission reached its last
 * command (gpu/vk_device.c). A driver that stops one early cannot be had
 * on request; a submission recorded without that command can, and is the
 * same to pk_vk_submit_done: refused, where the one that has it passes. */
static void test_submit_done(vk_runner *r) {
    pk_vk_ctx *c = r->c;
    VkCommandBufferBeginInfo bi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, NULL,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, NULL };
    for (int with = 1; with >= 0; with--) {
        c->vkResetCommandBuffer(r->cmd, 0);
        c->vkBeginCommandBuffer(r->cmd, &bi);
        const int recorded = with ? pk_vk_cmd_done(c, r->cmd) : 0;
        c->vkEndCommandBuffer(r->cmd);
        const int rc = recorded == 0 ? pk_vk_submit_done(c, r->cmd, r->fen) : -2;
        g_cases++;
        if (rc != (with ? 0 : -1)) {
            g_fail++;
            printf("FAIL submit_done: a submission %s its last command answered %d\n", with ? "with" : "without", rc);
        }
    }
}

int main(void) {
    kr = &pk_kernels_ref;

    pk_gpu_info info;
    pk_vk_ctx *c = pk_vk_acquire(PK_GPU_MODE_FORCE, &info);
    if (!c) {
        printf("vkcheck: no Vulkan GPU (%s) - skipped\n", info.reason[0] ? info.reason : "none");
        return 0;
    }
    if (pk_vk_ensure_pipes(c) != 0) {
        fprintf(stderr, "vkcheck: failed to create pipelines on %s\n", info.device);
        return 1;
    }

    vk_runner r;
    if (runner_init(&r, c) != 0) {
        fprintf(stderr, "vkcheck: runner_init failed\n");
        return 1;
    }

    test_gemm(&r);
    test_layernorm(&r);
    test_quant_cast(&r);
    test_conv3x3s2(&r);
    test_conv_glu_dw(&r);
    test_pos_emb(&r);
    test_rel_attn(&r);
    test_rope_attn(&r);
    test_diar_ops(&r);
    test_cohere_swiglu(&r);
    test_cohere_attn(&r);
    test_gigaam_ops(&r);
    test_qwen_dec_ops(&r);
    test_submit_done(&r);

    runner_free(&r);
    printf("vkcheck: %s (%s, T1=%d T2=%d T3=%d), %d checks: %s\n",
           info.device, info.driver,
           c->pipes.gemm_t1.pipe != 0, c->pipes.gemm_t2.pipe != 0, c->pipes.gemm_t3.pipe != 0,
           g_cases, g_fail ? "FAIL" : "ok");
    if (g_t2_n)
        printf("vkcheck: tier 2 is not ref's bits on this GPU: %zu of %zu values off, by %.1e at most, held to 1e-4\n",
               g_t2_off, g_t2_n, (double)g_t2_far);
    return g_fail ? 1 : 0;
}
#endif
