/* gpucheck MODEL [DIARIZER]: what a transcriber says of its GPU encoder
 * before it has heard anything (pk_asr_gpu_open, pk_diar_gpu_open) against
 * the machine's probe (pk_gpu_describe) and against what it says once it
 * has (pk_asr_gpu):
 *   - told the CPU (mode 0), it opens nothing and says PK_GPU_OFF;
 *   - left to choose (mode 1), it runs on the GPU exactly where the probe's
 *     asr (the diarizer's: diar) says a run left to choose does, or says
 *     why it does not (a model too large for the GPU's memory is the one
 *     reason the probe cannot know);
 *   - told the GPU (mode 2), it runs there wherever the probe found one;
 *   - the answer is the same asked twice, and pk_asr_gpu's after it, and
 *     the same asked before the machine's probe has run, when the list of
 *     GPUs alone may settle it and nothing is timed (pk_vk_asr_never);
 *   - in a build without a GPU path, or with PIQUITO_GPU=0 (which keeps
 *     every model off the GPU, whatever mode is set), one opens nothing,
 *     left as it was made or told the GPU.
 * tests/check-c.sh runs it as the build is, and again with PIQUITO_GPU=0. */
#include "piquito.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c, what) do { if (!(c)) { printf("gpucheck: FAIL - %s\n", what); fails++; } } while (0)

static const char *name(pk_gpu_status s) {
    return s == PK_GPU_OFF ? "off" : s == PK_GPU_NONE ? "none" : s == PK_GPU_REJECTED ? "rejected" : "active";
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: gpucheck MODEL [DIARIZER]\n");
        return 2;
    }
    char err[256];
    pk_gpu_info mach, gi, gj;
    pk_model *m = pk_model_load(argv[1], err, sizeof err);
    if (!m) {
        fprintf(stderr, "gpucheck: %s: %s\n", argv[1], err);
        return 2;
    }
    pk_asr *first = pk_asr_new(m, 0);
    if (!first) {
        fprintf(stderr, "gpucheck: no transcriber\n");
        return 2;
    }
    const int on_first = pk_asr_gpu_open(first, &gi);   /* before any probe */
    const pk_gpu_status st_first = gi.status;
    pk_asr_free(first);
    pk_gpu_describe(&mach);
    const int found = mach.status == PK_GPU_REJECTED || mach.status == PK_GPU_ACTIVE;
    CHECK(mach.status == PK_GPU_ACTIVE || (!mach.asr && !mach.diar), "asr and diar are 0 where the machine's GPU is not active");
    CHECK(mach.status != PK_GPU_ACTIVE || mach.diar, "an active GPU runs the diarizer");

    pk_asr *a = pk_asr_new(m, 0);
    if (!a) {
        fprintf(stderr, "gpucheck: no transcriber\n");
        return 2;
    }
    if (mach.status == PK_GPU_OFF) {
        CHECK(pk_asr_gpu_open(a, &gi) == 0 && gi.status == PK_GPU_OFF, "off: a transcriber as it was made opens nothing");
        CHECK(on_first == 0 && st_first == PK_GPU_OFF, "off: nor did one asked before the machine's probe");
        CHECK(pk_asr_gpu(a, &gj) == 0 && gj.status == PK_GPU_OFF, "off: pk_asr_gpu says the same");
        CHECK(pk_asr_set_gpu(a, 2) == 0 && pk_asr_gpu_open(a, &gi) == 0 && gi.status == PK_GPU_OFF
              && !strcmp(gi.reason, mach.reason), "off: told the GPU it opens nothing, for the machine's reason");
        printf("gpucheck: machine off (%s)\n", mach.reason);
        pk_asr_free(a);
        pk_model_free(m);
        if (!fails)
            printf("gpucheck: ok\n");
        return fails != 0;
    }
    CHECK(pk_asr_set_gpu(a, 0) == 0 && pk_asr_gpu_open(a, &gi) == 0 && gi.status == PK_GPU_OFF, "mode 0 opens nothing");

    CHECK(pk_asr_set_gpu(a, 1) == 0, "mode 1 is taken");
    int on = pk_asr_gpu_open(a, &gi);
    CHECK(on == (gi.status == PK_GPU_ACTIVE), "auto: the return is the status");
    CHECK(!on || mach.asr, "auto: on the GPU only where the probe says Parakeet runs there");
    CHECK(on || !mach.asr || gi.status == PK_GPU_REJECTED, "auto: on the CPU where the probe says the GPU, with a reason");
    CHECK(pk_asr_gpu_open(a, &gj) == on && gj.status == gi.status, "auto: the same asked twice");
    CHECK(on_first == on && st_first == gi.status, "auto: the same asked before the machine's probe had run");
    CHECK(pk_asr_gpu(a, &gj) == on && gj.status == gi.status && !strcmp(gj.reason, gi.reason), "auto: pk_asr_gpu says the same");
    printf("gpucheck: machine %s (asr %d, diar %d); transcriber auto: %s (%s)", name(mach.status), mach.asr, mach.diar,
           name(gi.status), gi.reason);

    CHECK(pk_asr_set_gpu(a, 2) == 0, "mode 2 is taken");
    int forced = pk_asr_gpu_open(a, &gi);
    CHECK(forced == (gi.status == PK_GPU_ACTIVE), "forced: the return is the status");
    CHECK(forced || !found || gi.status == PK_GPU_REJECTED, "forced: on the GPU wherever the probe found one, or a reason");
    CHECK(!forced || found, "forced: no GPU where the probe found none");
    CHECK(!on || forced, "forced: on the GPU wherever auto is");
    printf("; forced: %s\n", name(gi.status));
    pk_asr_free(a);

    if (argc > 2) {
        pk_model *dm = pk_model_load(argv[2], err, sizeof err);
        pk_diar *d = dm ? pk_diar_new(dm, 0) : NULL;
        if (!d) {
            fprintf(stderr, "gpucheck: %s: %s\n", argv[2], dm ? "no diarizer" : err);
            return 2;
        }
        CHECK(pk_diar_set_gpu(d, 0) == 0 && pk_diar_gpu_open(d, &gi) == 0 && gi.status == PK_GPU_OFF, "diarizer: mode 0 opens nothing");
        CHECK(pk_diar_set_gpu(d, 1) == 0, "diarizer: mode 1 is taken");
        on = pk_diar_gpu_open(d, &gi);
        CHECK(on == (gi.status == PK_GPU_ACTIVE), "diarizer auto: the return is the status");
        CHECK(!on || mach.diar, "diarizer auto: on the GPU only where the probe says it runs there");
        CHECK(on || !mach.diar || gi.status == PK_GPU_REJECTED, "diarizer auto: on the CPU where the probe says the GPU, with a reason");
        CHECK(pk_diar_gpu(d, &gj) == on && gj.status == gi.status, "diarizer auto: pk_diar_gpu says the same");
        printf("gpucheck: diarizer auto: %s (%s)\n", name(gi.status), gi.reason);
        pk_diar_free(d);
        pk_model_free(dm);
    }
    pk_model_free(m);
    if (!fails)
        printf("gpucheck: ok\n");
    return fails != 0;
}
