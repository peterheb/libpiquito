/* lostcheck MODEL FILE.wav: a GPU that is lost while a program stays up
 * (gpu/vk_device.c, "A device that is lost" and reopen_locked). FILE is one
 * chunk at the model's rate. Told the GPU (mode 2), so that it runs on any
 * machine with one:
 *   - a transcriber whose device is lost as it encodes gives the CPU's
 *     transcript for that chunk, whole;
 *   - the next transcriber made opens on the GPU again and gives the GPU's
 *     transcript, the one from before any loss;
 *   - and so each time, until the device has been lost more often than a
 *     process reopens one, or the GPU has no room beside what the lost
 *     devices still hold, when the next is told why and runs on the CPU;
 *   - or, in a build with CUDA and Vulkan, on Vulkan: past CUDA's last
 *     reopening the GPU is Vulkan's (gpu/gpu.c), and the check ends there,
 *     the next transcriber a whole transcript from Vulkan.
 * The loss is PIQUITO_GPU_STALL's: set to n it gives up on the nth wait the
 * process has made with it set, so set for one run at a time, the nth
 * loss is asked for with n. A build or a machine without a GPU path, and a
 * model its GPU has no room for, are a line and a pass. */
#include "piquito.h"
#include "wav.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c, what) do { if (!(c)) { printf("lostcheck: FAIL - %s\n", what); fails++; } } while (0)

static void stall(int n) {
    char v[16];
    snprintf(v, sizeof v, "%d", n);
#ifdef _WIN32
    _putenv_s("PIQUITO_GPU_STALL", n ? v : "");
#else
    if (n)
        setenv("PIQUITO_GPU_STALL", v, 1);
    else
        unsetenv("PIQUITO_GPU_STALL");
#endif
}

/* x through a new transcriber in `mode`: its text in out, and whether it
 * opened on the GPU; lose > 0 loses the device at the run's first wait */
static int heard(pk_model *m, int mode, const float *x, size_t n, int lose, char *out, size_t cap, pk_gpu_info *gi) {
    pk_asr *a = pk_asr_new(m, 0);
    out[0] = 0;
    memset(gi, 0, sizeof *gi);
    CHECK(a, "transcriber allocated");
    if (!a)
        return 0;
    pk_asr_set_gpu(a, mode);
    const int on = pk_asr_gpu_open(a, gi);
    pk_heard h;
    stall(lose);
    const long nt = pk_asr_run(a, x, n, NULL, &h);
    stall(0);
    CHECK(nt > 0 && h.text && h.text_len && h.text_len < cap, "a complete transcript fits");
    if (nt > 0 && h.text && h.text_len < cap)
        memcpy(out, h.text, h.text_len + 1);
    /* The two transcripts can agree even when the GPU did not run. */
    pk_gpu_info end;
    const int gpu = pk_asr_gpu(a, &end);
    CHECK(gpu == (on && !lose), "the encoder finished on the expected device");
    if (lose && on) {
        CHECK(end.status == PK_GPU_REJECTED && end.reason[0], "the transcriber saw the loss");
        /* the machine's word: the lost device not active, the API it was on
         * not offered; another API's GPU may be (CUDA's past its last
         * reopening, gpu/gpu.c) */
        char api[sizeof gi->api];
        memcpy(api, gi->api, sizeof api);
        pk_gpu_describe(&end);
        CHECK(end.status == PK_GPU_ACTIVE ? strcmp(end.api, api) != 0 : !end.asr && !end.diar,
              "the probe saw the loss");
    }
    pk_asr_free(a);
    return on;
}

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: lostcheck MODEL FILE.wav\n");
        return 2;
    }
    char err[256];
    pk_model *m = pk_model_load(argv[1], err, sizeof err);
    if (!m) {
        fprintf(stderr, "lostcheck: %s: %s\n", argv[1], err);
        return 2;
    }
    pk_wav_info info;
    pk_wav *w = pk_wav_open(argv[2], &info, err, sizeof err);
    if (!w || info.rate != (uint32_t)pk_model_rate(m)) {
        fprintf(stderr, "lostcheck: %s: %s\n", argv[2], w ? "not at the model's rate" : err);
        return 2;
    }
    const size_t cap = (size_t)info.rate * 30;
    float *x = malloc(cap * sizeof *x);
    size_t n = 0, k;
    while (x && n < cap && (k = pk_wav_read(w, x + n, cap - n)) > 0)
        n += k;
    pk_wav_close(w);
    if (!x)
        return 2;

    enum { TEXT = 1 << 15 };
    char *cpu = malloc(TEXT), *gpu = malloc(TEXT), *t = malloc(TEXT);
    if (!cpu || !gpu || !t)
        return 2;
    pk_gpu_info gi;
    stall(0);
    heard(m, 0, x, n, 0, cpu, TEXT, &gi);
    if (!heard(m, 2, x, n, 0, gpu, TEXT, &gi)) {
        printf("lostcheck: no GPU runs this model here (%s) - skipped\n", gi.reason);
        pk_model_free(m);
        free(x); free(cpu); free(gpu); free(t);
        return fails != 0;
    }
    CHECK(cpu[0] && gpu[0], "a transcript on the CPU and on the GPU");

    char api[sizeof gi.api];
    memcpy(api, gi.api, sizeof api);
    int lost = 0, reopened = 0, on = 1, moved = 0;
    while (on && lost < 16) {
        on = heard(m, 2, x, n, lost + 1, t, TEXT, &gi);
        if (!on) {  /* no room: what the lost devices held is still held */
            CHECK(reopened && gi.status == PK_GPU_REJECTED && gi.reason[0], "a transcriber that does not open says why");
            CHECK(!strcmp(t, cpu), "and gives the CPU's transcript");
            break;
        }
        lost++;
        CHECK(!strcmp(t, cpu), "a chunk whose device is lost is the CPU's, whole");
        on = heard(m, 2, x, n, 0, t, TEXT, &gi);
        if (on && strcmp(gi.api, api) != 0) {  /* past CUDA's last reopening, on Vulkan */
            moved = 1;
            CHECK(t[0], "past the last reopening: a whole transcript on the other API");
            break;
        } else if (on) {
            reopened++;
            CHECK(!strcmp(t, gpu), "a transcriber made after a loss gives the GPU's transcript again");
        } else {
            CHECK(gi.status == PK_GPU_REJECTED && gi.reason[0], "past the last reopening: rejected, with a reason");
            CHECK(!strcmp(t, cpu), "past the last reopening: the CPU's transcript");
        }
    }
    CHECK(reopened >= 1, "a lost device was reopened");
    CHECK(!on || moved, "a device lost again and again ends on the CPU, or on the other API");
    if (moved)
        printf("lostcheck: a GPU lost %d times on %s was opened again %d times, the GPU's transcript each time; then %s\n",
               lost, api, reopened, gi.api);
    else
        printf("lostcheck: a GPU lost %d times was opened again %d times, the GPU's transcript each time; then the CPU (%s)\n",
               lost, reopened, gi.reason);
    pk_model_free(m);
    free(x); free(cpu); free(gpu); free(t);
    if (!fails)
        printf("lostcheck: ok\n");
    return fails != 0;
}
