/* Sanity and unit checks for core/probe.h:
 *   1. CPU micro-probe runs cleanly at default threads and at 1 thread,
 *      returns all 7 catalog transcribers with positive finite speeds and
 *      consistent relative ordering (nano > Ultra > 2B, Ultra > GigaAM).
 *   2. Hybrid max+caps display bolts (pk_probe_bolts) and absolute 20x/60x
 *      bolts (pk_probe_abs_bolts) match expected ratings from Pi 3B+ through
 *      RTX 5090, and every row of tests/hybrid.tsv (the file named, or that
 *      one from the tree's top), which the apps' editions.rs reads too.
 *   3. pk_probe_apply_gpu matches expected speeds, bolts, low-VRAM fallback
 *      (2 GB GPU -> Cohere 2B on CPU; 0 bytes -> every model on CPU), the
 *      runtime's footprint per API and tier (FP16 on Vulkan Tier 1 and 3,
 *      the Cohere decoder with the encoder on CUDA, Parakeet's 192 MiB of
 *      CUDA headroom), and declined / diarizer-only GPUs
 *      (asr == 0 -> all on CPU).
 *   4. pk_probe_gpu runs cleanly on this host without crashing.
 *   5. pk_probe takes no error buffer (NULL, or a length of 0). */
#include "probe.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void die(const char *msg) {
    fprintf(stderr, "probecheck: FAIL: %s\n", msg);
    exit(1);
}

static const pk_probe_est *find_est(const pk_probe_result *r, const char *name) {
    for (int i = 0; i < r->n; i++)
        if (!strcmp(r->est[i].model, name))
            return &r->est[i];
    return NULL;
}

static void check_hybrid_bolts(void) {
    /* Pi 3B+ (1.8 / 1.3 / 0.7 / 0.4): <20x caps at 2, <1x caps at 1 */
    if (pk_probe_bolts(1.8, 1.8) != 2 || pk_probe_bolts(1.3, 1.8) != 2
        || pk_probe_bolts(0.7, 1.8) != 1 || pk_probe_bolts(0.4, 1.8) != 1)
        die("Pi 3B+ hybrid bolts mismatch");
    /* Pi 5 (21.7 / 15.8 / 8.5 / 5.3): separates nano (3), Ultra/GA (2), 2B (1) */
    if (pk_probe_bolts(21.7, 21.7) != 3 || pk_probe_bolts(15.8, 21.7) != 2
        || pk_probe_bolts(8.5, 21.7) != 2 || pk_probe_bolts(5.3, 21.7) != 1)
        die("Pi 5 hybrid bolts mismatch");
    /* M4 Pro CPU (346 / 246 / 126.5 / 88.4): still differentiates 3 / 3 / 2 / 1 */
    if (pk_probe_bolts(346.0, 346.0) != 3 || pk_probe_bolts(246.0, 346.0) != 3
        || pk_probe_bolts(126.5, 346.0) != 2 || pk_probe_bolts(88.4, 346.0) != 1)
        die("M4 Pro hybrid bolts mismatch");
    /* RTX 5090 (3200 / 2040 / 1200 / 700): >=120x floor keeps 700x at 2 bolts */
    if (pk_probe_bolts(3200.0, 3200.0) != 3 || pk_probe_bolts(2040.0, 3200.0) != 3
        || pk_probe_bolts(1200.0, 3200.0) != 2 || pk_probe_bolts(700.0, 3200.0) != 2)
        die("RTX 5090 hybrid bolts mismatch");
    /* Fallback when max_x <= 0 matches absolute 20x / 60x */
    if (pk_probe_bolts(15.0, 0.0) != 1 || pk_probe_bolts(25.0, 0.0) != 2
        || pk_probe_bolts(75.0, 0.0) != 3 || pk_probe_abs_bolts(20.0) != 2
        || pk_probe_abs_bolts(60.0) != 3)
        die("absolute bolt fallback mismatch");
}

/* tests/hybrid.tsv: x, max_x and the bolts pk_probe_bolts gives x in a
 * list whose fastest is max_x; # comments, then a header line. Returns the
 * rows checked. */
static int check_hybrid_table(const char *path) {
    FILE *in = fopen(path, "r");
    if (!in)
        die("cannot open the hybrid table (tests/hybrid.tsv)");
    char line[256];
    int rows = 0, head = 0;
    while (fgets(line, sizeof line, in)) {
        if (line[0] == '#' || line[0] == '\n')
            continue;
        if (!head++)
            continue;
        double x, max_x;
        int want;
        if (sscanf(line, "%lf\t%lf\t%d", &x, &max_x, &want) != 3)
            die("a hybrid table row is not x, max_x, bolts");
        if (pk_probe_bolts(x, max_x) != want) {
            fprintf(stderr, "probecheck: FAIL: %gx beside %gx shows %d bolts, not %d\n", x, max_x,
                    pk_probe_bolts(x, max_x), want);
            exit(1);
        }
        rows++;
    }
    fclose(in);
    if (!rows)
        die("the hybrid table has no rows");
    return rows;
}

static void check_cpu_result(const pk_probe_result *r) {
    if (r->n != 7)
        die("expected 7 catalog models");
    if (r->threads < 1 || r->lanes < 1)
        die("invalid threads or lanes");
    if (!r->backend[0])
        die("empty backend name");
    if (!(r->cpu_seconds > 0.0 && isfinite(r->cpu_seconds)))
        die("non-positive cpu_seconds");
    if (!(r->rates.q8_gmac_s > 0.0 && r->rates.att_gfmac_s > 0.0 && r->rates.dec_gb_s > 0.0))
        die("non-positive kernel rates");

    double max_x = 0.0;
    for (int i = 0; i < r->n; i++)
        if (r->est[i].x > max_x)
            max_x = r->est[i].x;

    for (int i = 0; i < r->n; i++) {
        const pk_probe_est *e = &r->est[i];
        if (!(e->cpu_x > 0.0 && isfinite(e->cpu_x)))
            die("non-positive cpu_x");
        if (e->x != e->cpu_x || e->gpu_x != 0.0)
            die("cpu-only probe should set x == cpu_x and gpu_x == 0");
        if (e->bolts < 1 || e->bolts > 3 || e->bolts != pk_probe_bolts(e->x, max_x))
            die("bolts mismatch");
        if (e->runs_well != (e->x >= 20.0 ? 1 : 0))
            die("runs_well mismatch");
    }

    const pk_probe_est *u  = find_est(r, "parakeet-ultra");
    const pk_probe_est *v3 = find_est(r, "parakeet-tdt-0.6b-v3");
    const pk_probe_est *v2 = find_est(r, "parakeet-tdt-0.6b-v2");
    const pk_probe_est *ga = find_est(r, "gigaam-multilingual-v2");
    const pk_probe_est *n  = find_est(r, "cohere-transcribe-2.0-nano");
    const pk_probe_est *b2 = find_est(r, "cohere-transcribe-2.0");
    if (!u || !v3 || !v2 || !ga || !n || !b2)
        die("missing expected catalog model");
    if (!(n->cpu_x > u->cpu_x && u->cpu_x > b2->cpu_x))
        die("unexpected ordering: expected nano > Ultra > 2B");
    if (!(u->cpu_x > ga->cpu_x && ga->cpu_x > b2->cpu_x))
        die("unexpected ordering: expected Ultra > GigaAM > 2B");
    if (fabs(u->cpu_x - v3->cpu_x) / u->cpu_x > 0.05 || fabs(u->cpu_x - v2->cpu_x) / u->cpu_x > 0.05)
        die("Parakeet variants should stay within 5% of Ultra");
}

static void check_gpu_models(const pk_probe_result *base) {
    /* 1. High-end CUDA GPU (RTX 5090 on 9950X): Ultra > nano > 2B; all models
     *    abs-3 & runs_well, hybrid bolts separate Ultra/nano (3) from 2B (2) */
    {
        pk_probe_result r = *base;
        memset(&r.rates, 0, sizeof r.rates);
        r.rates.sub_ms_s = 0.10;
        for (int i = 0; i < r.n; i++) {
            if (!strcmp(r.est[i].model, "parakeet-ultra")) r.est[i].cpu_x = 360.0;
            else if (!strcmp(r.est[i].model, "cohere-transcribe-2.0-nano")) r.est[i].cpu_x = 411.0;
            else if (!strcmp(r.est[i].model, "cohere-transcribe-2.0")) r.est[i].cpu_x = 108.0;
            r.est[i].x = r.est[i].cpu_x;
            r.est[i].decoder = 0.0;
        }
        pk_gpu_info gi;
        memset(&gi, 0, sizeof gi);
        gi.status = PK_GPU_ACTIVE;
        gi.asr = 1;
        gi.diar = 1;
        gi.gpu_gmac = 62600.0;
        gi.cpu_gmac = 6500.0;
        snprintf(gi.api, sizeof gi.api, "cuda");
        snprintf(gi.device, sizeof gi.device, "NVIDIA GeForce RTX 5090");
        snprintf(gi.driver, sizeof gi.driver, "CUDA 13.0 (sm_120, discrete)");
        snprintf(gi.tier, sizeof gi.tier, "tier1-q8-tc (mma.sync)");
        pk_probe_apply_gpu(&r, &gi, 32ull << 30);
        if (!r.gpu_active)
            die("RTX 5090 should be active");
        for (int i = 0; i < r.n; i++) {
            if (pk_probe_abs_bolts(r.est[i].x) != 3 || !r.est[i].runs_well)
                die("RTX 5090 should rate every model abs 3 bolts and runs_well");
            if (r.est[i].bolts < 2)
                die("RTX 5090 hybrid bolts must respect >=120x floor");
            if (r.est[i].gpu_x <= 0.0)
                die("RTX 5090 should populate gpu_x");
        }
        const pk_probe_est *u  = find_est(&r, "parakeet-ultra");
        const pk_probe_est *n  = find_est(&r, "cohere-transcribe-2.0-nano");
        const pk_probe_est *b2 = find_est(&r, "cohere-transcribe-2.0");
        if (!(u->x > n->x && n->x > b2->x))
            die("RTX 5090 CUDA should order Ultra > nano > 2B");
        if (u->bolts != 3 || n->bolts != 3 || b2->bolts != 2)
            die("RTX 5090 CUDA hybrid bolts should be Ultra 3, nano 3, 2B 2");
    }

    /* 1b. Discrete Vulkan XMX GPU (Arc Pro B50): Ultra > nano > 2B and 2B = 2 bolts */
    {
        pk_probe_result r = *base;
        memset(&r.rates, 0, sizeof r.rates);
        for (int i = 0; i < r.n; i++) {
            if (!strcmp(r.est[i].model, "parakeet-ultra")) r.est[i].cpu_x = 64.0;
            else if (!strcmp(r.est[i].model, "cohere-transcribe-2.0-nano")) r.est[i].cpu_x = 99.0;
            else if (!strcmp(r.est[i].model, "cohere-transcribe-2.0")) r.est[i].cpu_x = 22.0;
            r.est[i].x = r.est[i].cpu_x;
            r.est[i].decoder = 0.0;
        }
        pk_gpu_info gi;
        memset(&gi, 0, sizeof gi);
        gi.status = PK_GPU_ACTIVE;
        gi.asr = 1;
        gi.gpu_gmac = 31400.0;
        gi.cpu_gmac = 755.0;
        snprintf(gi.api, sizeof gi.api, "vulkan");
        snprintf(gi.device, sizeof gi.device, "Intel Arc Pro B50");
        snprintf(gi.driver, sizeof gi.driver, "Vulkan 1.4.354 (discrete)");
        snprintf(gi.tier, sizeof gi.tier, "tier2-q8 (xmx, exact)");
        pk_probe_apply_gpu(&r, &gi, 16ull << 30);
        const pk_probe_est *u  = find_est(&r, "parakeet-ultra");
        const pk_probe_est *n  = find_est(&r, "cohere-transcribe-2.0-nano");
        const pk_probe_est *b2 = find_est(&r, "cohere-transcribe-2.0");
        if (!(u->x > n->x && n->x > b2->x))
            die("Arc Pro B50 XMX should order Ultra > nano > 2B");
        if (u->bolts != 3 || n->bolts != 3 || b2->bolts != 2)
            die("Arc Pro B50 XMX hybrid bolts should be Ultra 3, nano 3, 2B 2");
    }

    /* 1c. Apple Silicon Metal 4 NAX (Apple M5 Ultra): Ultra > nano > 2B and 2B = 2 bolts */
    {
        pk_probe_result r = *base;
        memset(&r.rates, 0, sizeof r.rates);
        for (int i = 0; i < r.n; i++) {
            if (!strcmp(r.est[i].model, "parakeet-ultra")) r.est[i].cpu_x = 560.0;
            else if (!strcmp(r.est[i].model, "cohere-transcribe-2.0-nano")) r.est[i].cpu_x = 778.0;
            else if (!strcmp(r.est[i].model, "cohere-transcribe-2.0")) r.est[i].cpu_x = 209.0;
            r.est[i].x = r.est[i].cpu_x;
            r.est[i].decoder = 0.0;
        }
        pk_gpu_info gi;
        memset(&gi, 0, sizeof gi);
        gi.status = PK_GPU_ACTIVE;
        gi.asr = 1;
        gi.diar = 1;
        gi.gpu_gmac = 42600.0;
        snprintf(gi.api, sizeof gi.api, "metal");
        snprintf(gi.device, sizeof gi.device, "Apple M5 Ultra");
        snprintf(gi.driver, sizeof gi.driver, "Metal 4 (Apple10 NAX)");
        snprintf(gi.tier, sizeof gi.tier, "tier1-w8-bf16 (Metal 4 NAX)");
        pk_probe_apply_gpu(&r, &gi, 128ull << 30);
        const pk_probe_est *u  = find_est(&r, "parakeet-ultra");
        const pk_probe_est *n  = find_est(&r, "cohere-transcribe-2.0-nano");
        const pk_probe_est *b2 = find_est(&r, "cohere-transcribe-2.0");
        if (!(u->x > n->x && n->x > b2->x))
            die("Apple M5 Ultra Metal 4 should order Ultra > nano > 2B");
        if (u->bolts != 3 || n->bolts != 3 || b2->bolts != 2)
            die("Apple M5 Ultra Metal 4 hybrid bolts should be Ultra 3, nano 3, 2B 2");
    }

    /* 2. Entry-level Vulkan iGPU (Iris Xe on Surface Pro 8 CPU):
     *    Ultra & nano abs-3, GigaAM & 2B abs-2; hybrid separates 3/3/2/1 */
    {
        pk_probe_result r = *base;
        memset(&r.rates, 0, sizeof r.rates);
        for (int i = 0; i < r.n; i++) {
            if (!strcmp(r.est[i].model, "parakeet-ultra")) r.est[i].cpu_x = 51.8;
            else if (!strcmp(r.est[i].model, "cohere-transcribe-2.0-nano")) r.est[i].cpu_x = 80.6;
            else if (!strcmp(r.est[i].model, "cohere-transcribe-2.0")) r.est[i].cpu_x = 18.5;
            r.est[i].x = r.est[i].cpu_x;
            r.est[i].decoder = 0.0;
        }
        pk_gpu_info gi;
        memset(&gi, 0, sizeof gi);
        gi.status = PK_GPU_ACTIVE;
        gi.asr = 1;
        gi.diar = 1;
        gi.gpu_gmac = 1500.0;
        snprintf(gi.api, sizeof gi.api, "vulkan");
        snprintf(gi.device, sizeof gi.device, "Intel Iris Xe Graphics");
        snprintf(gi.driver, sizeof gi.driver, "Vulkan 1.4.323 (unified)");
        snprintf(gi.tier, sizeof gi.tier, "tier2-q8 (dot4x8, exact)");
        pk_probe_apply_gpu(&r, &gi, 8ull << 30);
        if (pk_probe_abs_bolts(find_est(&r, "parakeet-ultra")->x) != 3)
            die("Iris Xe Ultra should be abs 3 bolts");
        if (pk_probe_abs_bolts(find_est(&r, "cohere-transcribe-2.0-nano")->x) != 3)
            die("Iris Xe nano should be abs 3 bolts");
        if (pk_probe_abs_bolts(find_est(&r, "gigaam-multilingual-v2")->x) != 2)
            die("Iris Xe GigaAM should be abs 2 bolts");
        if (pk_probe_abs_bolts(find_est(&r, "cohere-transcribe-2.0")->x) != 2)
            die("Iris Xe 2B should be abs 2 bolts");
        if (find_est(&r, "cohere-transcribe-2.0-nano")->bolts != 3
            || find_est(&r, "gigaam-multilingual-v2")->bolts != 2
            || find_est(&r, "cohere-transcribe-2.0")->bolts != 1)
            die("Iris Xe hybrid bolts should separate nano (3) > GigaAM (2) > 2B (1)");
    }

    /* 3. Small VRAM GPU (2 GB): Ultra/GigaAM/nano fit on GPU, 2B falls back to CPU */
    {
        pk_probe_result r = *base;
        pk_gpu_info gi;
        memset(&gi, 0, sizeof gi);
        gi.status = PK_GPU_ACTIVE;
        gi.asr = 1;
        gi.gpu_gmac = 4000.0;
        snprintf(gi.api, sizeof gi.api, "vulkan");
        snprintf(gi.device, sizeof gi.device, "Small Discrete 2GB");
        snprintf(gi.driver, sizeof gi.driver, "Vulkan 1.4.0 (discrete)");
        snprintf(gi.tier, sizeof gi.tier, "tier2-q8 (dot4x8, exact)");
        pk_probe_apply_gpu(&r, &gi, 2ull << 30);
        if (find_est(&r, "parakeet-ultra")->gpu_x <= 0.0)
            die("2 GB GPU should still fit Parakeet Ultra");
        if (find_est(&r, "cohere-transcribe-2.0-nano")->gpu_x <= 0.0)
            die("2 GB GPU should still fit Cohere nano");
        const pk_probe_est *b2 = find_est(&r, "cohere-transcribe-2.0");
        if (b2->gpu_x != 0.0 || b2->x != b2->cpu_x)
            die("2 GB GPU should fall back to CPU for Cohere 2B");
    }

    /* 3b. No VRAM to be had (0 bytes available: a lost device, a spent
     *     budget): the runtime opens no model there, so every one stays on
     *     its CPU speed, with the GPU still the adopted one */
    {
        pk_probe_result r = *base;
        pk_gpu_info gi;
        memset(&gi, 0, sizeof gi);
        gi.status = PK_GPU_ACTIVE;
        gi.asr = 1;
        gi.gpu_gmac = 62600.0;
        snprintf(gi.api, sizeof gi.api, "cuda");
        snprintf(gi.device, sizeof gi.device, "NVIDIA GeForce RTX 5090");
        snprintf(gi.tier, sizeof gi.tier, "tier1-q8-tc (mma.sync)");
        pk_probe_apply_gpu(&r, &gi, 0);
        if (!r.gpu_active)
            die("a zero cap leaves the GPU adopted");
        for (int i = 0; i < r.n; i++)
            if (r.est[i].gpu_x != 0.0 || r.est[i].x != r.est[i].cpu_x)
                die("a zero VRAM cap must leave every model on cpu_x");
    }

    /* 3c. What fits is what the runtime's open counts, per API and tier
     *     (probe.c's gpu_fits). The 2B is 1880 MiB of encoder and 145 of
     *     decoder; a cap is 85% of the bytes: 2611.2 MiB of 3 GiB, 2176.0 of
     *     2.5 GiB, 807.5 of 950 MiB. */
    {
        static const struct {
            const char *api, *tier;
            uint64_t    vram_mib;
            int         ultra, nano, b2; /* 1: on the GPU */
        } T[] = {
            /* Tier 2 uploads int8: the 2B's 2136 MiB fits 3 GiB and 2.5 GiB */
            { "vulkan", "tier2-q8 (dot4x8, exact)", 3072, 1, 1, 1 },
            { "vulkan", "tier2-q8 (dot4x8, exact)", 2560, 1, 1, 1 },
            /* Tier 1 and Tier 3 upload FP16: the 2B's 4016 MiB fits neither,
             * nano's 938 and Ultra's 1416 fit both */
            { "vulkan", "tier1-w8a16 (coop_matrix)", 3072, 1, 1, 0 },
            { "vulkan", "tier3-w8a16 (fp16)", 2560, 1, 1, 0 },
            /* CUDA and Metal count the 2B's decoder with its encoder: 2281 MiB */
            { "cuda", "tier1-q8-tc (mma.sync)", 3072, 1, 1, 1 },
            { "cuda", "tier1-q8-tc (mma.sync)", 2560, 1, 1, 0 },
            { "metal", "tier1-w8-bf16 (Metal 4 NAX)", 3072, 1, 1, 1 },
            { "metal", "tier1-w8-bf16 (Metal 4 NAX)", 2560, 1, 1, 0 },
            /* Parakeet's and Haas's CUDA and Metal headroom is 192 MiB, Vulkan's 256:
             * Ultra's and Haas's 772 MiB fit 807.5 on CUDA and Metal, 836 does not on Vulkan */
            { "cuda", "tier1-q8-tc (mma.sync)", 950, 1, 1, 0 },
            { "metal", "tier1-w8-bf16 (Metal 4 NAX)", 950, 1, 1, 0 },
            { "vulkan", "tier2-q8 (dot4x8, exact)", 950, 0, 1, 0 },
        };
        for (size_t t = 0; t < sizeof T / sizeof *T; t++) {
            pk_probe_result r = *base;
            pk_gpu_info gi;
            memset(&gi, 0, sizeof gi);
            gi.status = PK_GPU_ACTIVE;
            gi.asr = 1;
            gi.gpu_gmac = 20000.0;
            snprintf(gi.api, sizeof gi.api, "%s", T[t].api);
            snprintf(gi.device, sizeof gi.device, "a discrete GPU");
            snprintf(gi.driver, sizeof gi.driver, "(discrete)");
            snprintf(gi.tier, sizeof gi.tier, "%s", T[t].tier);
            pk_probe_apply_gpu(&r, &gi, T[t].vram_mib << 20);
            const int on[4] = { find_est(&r, "parakeet-ultra")->gpu_x > 0.0,
                                find_est(&r, "haas-ja-v1.5")->gpu_x > 0.0,
                                find_est(&r, "cohere-transcribe-2.0-nano")->gpu_x > 0.0,
                                find_est(&r, "cohere-transcribe-2.0")->gpu_x > 0.0 };
            if (on[0] != T[t].ultra || on[1] != T[t].ultra || on[2] != T[t].nano || on[3] != T[t].b2) {
                fprintf(stderr, "probecheck: %s %s %llu MiB: Ultra %d Haas %d nano %d 2B %d on the GPU\n",
                        T[t].api, T[t].tier, (unsigned long long)T[t].vram_mib, on[0], on[1], on[2], on[3]);
                die("a model's GPU fit differs from the runtime's");
            }
        }

        /* Tier 2 decodes the 2B on the GPU where encoder and decoder fit
         * together (2281 MiB, 3 GiB), and on the CPU, overlapped, where only
         * the encoder does (2.5 GiB): with a slow CPU decoder that is slower */
        double b2_x[2];
        for (int k = 0; k < 2; k++) {
            pk_probe_result r = *base;
            memset(&r.rates, 0, sizeof r.rates);
            for (int i = 0; i < r.n; i++) {
                /* Ultra's too, which the CPU's rate is taken from: a
                 * sanitizer's build measures it at next to nothing */
                if (!strcmp(r.est[i].model, "parakeet-ultra")) r.est[i].cpu_x = 30.0;
                else if (!strcmp(r.est[i].model, "cohere-transcribe-2.0")) r.est[i].cpu_x = 5.0;
                r.est[i].x = r.est[i].cpu_x;
                r.est[i].decoder = 0.0;
            }
            pk_gpu_info gi;
            memset(&gi, 0, sizeof gi);
            gi.status = PK_GPU_ACTIVE;
            gi.asr = 1;
            gi.gpu_gmac = 20000.0;
            gi.cpu_gmac = 1000.0;
            snprintf(gi.api, sizeof gi.api, "vulkan");
            snprintf(gi.driver, sizeof gi.driver, "Vulkan 1.4.0 (discrete)");
            snprintf(gi.tier, sizeof gi.tier, "tier2-q8 (dot4x8, exact)");
            pk_probe_apply_gpu(&r, &gi, (k ? 2560ull : 3072ull) << 20);
            b2_x[k] = find_est(&r, "cohere-transcribe-2.0")->gpu_x;
        }
        if (!(b2_x[0] > 0.0 && b2_x[1] > 0.0 && b2_x[1] < b2_x[0]))
            die("Tier 2 should decode the 2B on the GPU only where its decoder fits too");
    }

    /* 3d. A kept answer fitted again, as a binding that keeps the probe's
     *     answer does with the bytes free at each launch (probe.h): the
     *     result rebuilt in another order fits each model as the library's
     *     own does, by name; fitted again with less free memory the 2B goes
     *     back to the CPU at its CPU speed, and with the first bytes again
     *     every speed is the first fit's, bit for bit. */
    {
        pk_gpu_info gi;
        memset(&gi, 0, sizeof gi);
        gi.status = PK_GPU_ACTIVE;
        gi.asr = 1;
        gi.gpu_gmac = 20000.0;
        snprintf(gi.api, sizeof gi.api, "vulkan");
        snprintf(gi.device, sizeof gi.device, "a discrete GPU");
        snprintf(gi.driver, sizeof gi.driver, "(discrete)");
        snprintf(gi.tier, sizeof gi.tier, "tier2-q8 (dot4x8, exact)");
        pk_probe_result first = *base, back = *base;
        for (int i = 0; i < base->n; i++)
            back.est[i] = base->est[base->n - 1 - i];
        pk_probe_apply_gpu(&first, &gi, 3072ull << 20);
        pk_probe_apply_gpu(&back, &gi, 3072ull << 20);
        for (int i = 0; i < base->n; i++) {
            const pk_probe_est *a = &first.est[i], *b = find_est(&back, a->model);
            if (memcmp(&a->gpu_x, &b->gpu_x, sizeof(double)) || a->bolts != b->bolts)
                die("a result rebuilt in another order should fit each model as the library's own");
        }
        pk_probe_result r = first;
        pk_probe_apply_gpu(&r, &gi, 2048ull << 20);
        const pk_probe_est *b2 = find_est(&r, "cohere-transcribe-2.0");
        if (find_est(&first, "cohere-transcribe-2.0")->gpu_x <= 0.0 || b2->gpu_x != 0.0 || b2->x != b2->cpu_x)
            die("the 2B should go back to the CPU fitted again in 2 GiB of a Tier 2 GPU");
        if (find_est(&r, "parakeet-ultra")->gpu_x <= 0.0 || find_est(&r, "cohere-transcribe-2.0-nano")->gpu_x <= 0.0)
            die("Ultra and nano should stay on the GPU in 2 GiB of a Tier 2 GPU");
        pk_probe_apply_gpu(&r, &gi, 3072ull << 20);
        for (int i = 0; i < r.n; i++)
            if (memcmp(&r.est[i].x, &first.est[i].x, sizeof(double)) || r.est[i].bolts != first.est[i].bolts)
                die("fitted again with the first bytes, every speed should be the first fit's");
    }

    /* 4. Diarizer-only GPU (asr == 0, e.g. Vega 8): all transcribers stay on CPU */
    {
        pk_probe_result r = *base;
        pk_gpu_info gi;
        memset(&gi, 0, sizeof gi);
        gi.status = PK_GPU_ACTIVE;
        gi.asr = 0;
        gi.diar = 1;
        gi.gpu_gmac = 840.0;
        snprintf(gi.api, sizeof gi.api, "vulkan");
        snprintf(gi.device, sizeof gi.device, "AMD Vega 8");
        snprintf(gi.driver, sizeof gi.driver, "Vulkan 1.4.335 (unified)");
        pk_probe_apply_gpu(&r, &gi, 8ull << 30);
        if (r.gpu_active)
            die("asr == 0 GPU must not activate ASR GPU estimates");
        for (int i = 0; i < r.n; i++)
            if (r.est[i].gpu_x != 0.0 || r.est[i].x != r.est[i].cpu_x)
                die("asr == 0 GPU must leave every model on cpu_x");
    }
}

int main(int argc, char **argv) {
    pk_probe_result r_def, r_one;
    char err[256];

    if (pk_probe_result_size() != sizeof(pk_probe_result))
        die("pk_probe_result_size differs from sizeof(pk_probe_result)");
    check_hybrid_bolts();
    const int hybrid_rows = check_hybrid_table(argc > 1 ? argv[1] : "tests/hybrid.tsv");

    if (pk_probe(0, 0, &r_def, err, sizeof err) != 0)
        die(err);
    check_cpu_result(&r_def);

    if (pk_probe(0, 1, &r_one, err, sizeof err) != 0)
        die(err);
    check_cpu_result(&r_one);
    if (r_one.threads != 1 || r_one.lanes != 1)
        die("threads=1 probe should use 1 thread and 1 lane");

    /* The error buffer is optional, as pk_model_load's: NULL with 0 or with
     * a length, and a failure (no result to fill) leaves it unwritten. */
    {
        pk_probe_result r_quiet;
        if (pk_probe(0, 1, &r_quiet, NULL, 0) != 0 || pk_probe(0, 1, &r_quiet, NULL, 64) != 0)
            die("pk_probe with no error buffer should succeed");
        check_cpu_result(&r_quiet);
        if (pk_probe(0, 1, NULL, NULL, 0) != -1 || pk_probe(0, 1, NULL, NULL, 64) != -1)
            die("pk_probe with no result should fail");
        char e0[8] = "x";
        if (pk_probe(0, 1, NULL, e0, 0) != -1 || strcmp(e0, "x"))
            die("pk_probe must not write a zero-length error buffer");
        if (pk_probe(0, 1, NULL, err, sizeof err) != -1 || !err[0])
            die("pk_probe with no result should say why");
    }

    check_gpu_models(&r_def);

    /* Live GPU probe (no-op on CPU-only builds, cached on CUDA/Vulkan), and
     * pk_probe_gpu_info naming the GPU it measured on, or none */
    {
        pk_gpu_info gi;
        uint64_t vram = 1;
        const int on = pk_probe_gpu_info(&gi, &vram);
        const int measured = pk_probe_gpu(&r_def);
        if (on != measured || on != r_def.gpu_active)
            die("pk_probe_gpu_info should say whether pk_probe_gpu measured a GPU");
        if (on && (strcmp(r_def.gpu_tier, gi.tier) || !strstr(r_def.gpu, gi.device)))
            die("pk_probe_gpu_info should name the GPU pk_probe_gpu measured on");
        if (!on && vram != 0)
            die("pk_probe_gpu_info should give 0 free bytes where it gives no GPU");
        if (pk_probe_gpu_info(NULL, NULL) != on)
            die("pk_probe_gpu_info(NULL, NULL) should give the same answer");
        /* pk_probe_gpu's answer fitted again on pk_probe_gpu_info's GPU
         * and the bytes it was fitted against is that answer, bit for bit */
        if (on) {
            pk_probe_result again = r_def;
            pk_probe_apply_gpu(&again, &gi, r_def.gpu_vram);
            for (int i = 0; i < r_def.n; i++)
                if (memcmp(&again.est[i].x, &r_def.est[i].x, sizeof(double)))
                    die("pk_probe_gpu's answer fitted again should be the same");
        }
    }

    printf("probecheck: ok (%d hybrid rows; cpu %.0f ms, %d threads/%d lanes, Ultra %.1fx, GigaAM %.1fx, nano %.1fx, 2B %.1fx)\n",
           hybrid_rows, r_def.cpu_seconds * 1e3, r_def.threads, r_def.lanes,
           find_est(&r_def, "parakeet-ultra")->cpu_x,
           find_est(&r_def, "gigaam-multilingual-v2")->cpu_x,
           find_est(&r_def, "cohere-transcribe-2.0-nano")->cpu_x,
           find_est(&r_def, "cohere-transcribe-2.0")->cpu_x);
    return 0;
}
