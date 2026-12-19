#include "env.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Each variable takes a whole number from lo to hi, or the one word beside
 * them. PIQUITO_GPU is the one a user of somebody else's program may need:
 * 0 keeps every model off the GPU whatever the program asks, for a machine
 * whose driver fails. The rest pin what the library would have chosen, or
 * show its working, for a test or a measurement. Of the GPU's: CUDA opens a
 * GPU first, and Vulkan one CUDA does not (gpu/gpu.c), so PIQUITO_GPU_DEV is
 * a number in the list of whichever opens it, PIQUITO_GPU_TIER=1 is CUDA's
 * one tier where CUDA opens the GPU and 2 and 3 are Vulkan's alone, and
 * PIQUITO_GPU_CUDA=0 runs Vulkan on an NVIDIA GPU, as a build without CUDA
 * would.
 *
 * Not here, each refused where it is read by what reads it: PIQUITO_KERNELS
 * (backend/kernels.c, a backend's name), PIQUITO_QNN_TARGET,
 * PIQUITO_QNN_LAYERS and PIQUITO_QNN_SIGMOID (npu/qnn.c, which need the
 * chip and the model). */
static const struct {
    const char *name;
    int lo, hi;
    const char *word;
    const char *takes;
} k_env[] = {
    { "PIQUITO_GPU", 0, 0, NULL, "0, which keeps every model off the GPU" },
    { "PIQUITO_GPU_CUDA", 0, 0, NULL, "0, which leaves every GPU to Vulkan" },
    { "PIQUITO_GPU_DEV", 0, 15, NULL, "a device's number in the list of the API that opens it, CUDA's or Vulkan's, 0 to 15" },
    { "PIQUITO_GPU_TIER", 1, 3, NULL, "a tier of gpu/CLIMB.md, 1 to 3 (2 and 3 Vulkan's)" },
    { "PIQUITO_GPU_BATCH", 1, 4, NULL, "the chunks encoded together, 1 to 4" },
    { "PIQUITO_GPU_CHECK", 1, 1, NULL, "1" },
    { "PIQUITO_GPU_PROFILE", 1, 1, NULL, "1" },
    { "PIQUITO_GPU_STALL", 1, 1000000, NULL, "the wait to give up on, counted from 1" },
    { "PIQUITO_ANE_INFLIGHT", 1, 4, NULL, "the predictions in flight, 1 to 4" },
    { "PIQUITO_ANE_LOG", 1, 1, NULL, "1" },
    { "PIQUITO_ANE_CPU", 1, 1, NULL, "1, which has Core ML run the Neural Engine's encoder on the CPU" },
    { "PIQUITO_COHERE_BATCH", 1, 16, NULL, "the chunks decoded together, 1 to 16" },
    { "PIQUITO_COHERE_LANES", 1, 4, NULL, "the chunks encoded together on CPU, 1 to 4" },
    { "PIQUITO_QWEN_BATCH", 1, 16, NULL, "the chunks decoded together, 1 to 16" },
    { "PIQUITO_QWEN_LANES", 1, 4, NULL, "the chunks encoded or aligned together on CPU, 1 to 4" },
    { "PIQUITO_QNN_CHECK", 1, 1, NULL, "1" },
    { "PIQUITO_QNN_INFLIGHT", 1, 2, NULL, "the NPU's calls in flight for GigaAM, 1 or 2" },
    { "PIQUITO_QNN_LOG", 1, 5, NULL, "a level of QNN's log, 1 (errors) to 5 (debug)" },
    { "PIQUITO_QNN_PROFILE", 1, 1, "optrace", "1 or optrace" },
};
#define N_ENV (sizeof k_env / sizeof k_env[0])

/* A row's value: 1 with the number in *v (a word's is hi + 1), 0 where the
 * variable is unset or empty, -1 where it holds something else */
static int value(size_t i, int *v) {
    const char *s = getenv(k_env[i].name);
    if (!s || !*s)
        return 0;
    if (k_env[i].word && !strcmp(s, k_env[i].word)) {
        *v = k_env[i].hi + 1;
        return 1;
    }
    /* digits alone: strtol would take " 1", "+1" and "1x" */
    long n = 0;
    for (const char *p = s; *p; p++) {
        if (*p < '0' || *p > '9' || p - s > 6)
            return -1;
        n = n * 10 + (*p - '0');
    }
    if (n < k_env[i].lo || n > k_env[i].hi)
        return -1;
    *v = (int)n;
    return 1;
}

int pk_env_int(const char *name, int unset) {
    int v;
    for (size_t i = 0; i < N_ENV; i++)
        if (!strcmp(name, k_env[i].name))
            return value(i, &v) == 1 ? v : unset;
    return unset;
}

int pk_env_on(const char *name) { return pk_env_int(name, 0) >= 1; }

int pk_env_problem(char *why, size_t whylen) {
    int v;
    for (size_t i = 0; i < N_ENV; i++) {
        if (value(i, &v) >= 0)
            continue;
        if (why && whylen)
            snprintf(why, whylen, "%s=%s: it takes %s", k_env[i].name, getenv(k_env[i].name), k_env[i].takes);
        return -1;
    }
    return 0;
}
