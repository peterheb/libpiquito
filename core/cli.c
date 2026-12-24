/* piquito-c: speech in a WAV or AIFF file to text, from the command line.
 *
 *   piquito-c talk.wav                   the transcript, a sentence a line
 *   piquito-c --json talk.wav            the transcript as JSON (piquito/1), tokens and all
 *   piquito-c --srt talk.wav             subtitles, or --vtt as WebVTT: pk_captions' cues
 *   piquito-c bench talk.wav             how fast this machine transcribes it
 *   piquito-c info                       the model file: where it came from
 *   piquito-c models                     the files for this machine, and where to get them
 *   piquito-c -m DIAR.pkf talk.wav       who said what: each turn's sentences, its speaker named
 *   piquito-c speakers -m DIAR.pkf talk.wav   who speaks when, from the diarizer alone
 *   piquito-c embed -m EMBED.pkf clip.wav     whose voice: the clip's speaker embedding
 *
 * A file is read (mean of the channels; another rate is brought to 16 kHz)
 * and transcribed by pk_asr_transcribe, the library's high-level path: a
 * recording that fits in --max-chunk is heard whole, as NeMo's
 * model.transcribe() hears a file, a longer one is cut at its silences,
 * which Silero's VAD finds, its silence left out, a cut in mid-sentence
 * heard past, and speech the model wrote no word for heard again
 * (AGENT_NOTES.md, "Transcribing a recording"). --no-context and
 * --no-retry leave those out: each chunk NeMo's transcript of it.
 *
 * With --speakers (--diarizer, which names the diarizer's model, says so
 * too) the diarizer (core/diar.c) hears the whole file first, and each
 * word goes to a speaker by NeMo's rule (pk_speakers), the speakers
 * numbered from 1 in the order they first say a word; a change of speaker
 * ends a sentence and a subtitle's cue (pk_sentences, pk_captions).
 * --speakers without --diarizer takes models/'s, as a recognizer is found
 * (find_diarizer).
 */
#include "piquito.h"
#include "asr.h"
#include "cohere.h"
#ifdef PK_ANE
#include "ane.h"
#endif
#ifdef PK_QNN
#include "qnn.h"
#endif
#include "editions.h"
#include "probe.h"
#include "gpu.h"
#include "kernels.h"
#include "os.h"
#include "resample.h"
#include "wav.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#include <shellapi.h>

/* The library takes paths in UTF-8, and Windows' C runtime hands main the
 * command line in the ANSI code page, where a name outside it is already
 * lost; Windows keeps the line itself in UTF-16. One allocation, the
 * pointers and then the strings, sized from the line and kept for the life
 * of the process. Here and not in the library, whose users would all link
 * shell32 for it. NULL if it cannot be had. */
static char **utf8_args(int *argc, char **argv) {
    (void)argv;
    int n;
    wchar_t **w = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!w)
        return NULL;
    size_t bytes = 0;
    for (int i = 0; i < n; i++) {
        int k = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, NULL, 0, NULL, NULL);
        if (k <= 0) {
            LocalFree((HLOCAL)w);
            return NULL;
        }
        bytes += (size_t)k;
    }
    char **out = malloc((size_t)(n + 1) * sizeof *out + bytes);
    if (!out) {
        LocalFree((HLOCAL)w);
        return NULL;
    }
    char *s = (char *)(out + n + 1), *end = s + bytes;
    for (int i = 0; i < n; i++) {
        out[i] = s;
        s += WideCharToMultiByte(CP_UTF8, 0, w[i], -1, s, (int)(end - s), NULL, NULL);
    }
    out[n] = NULL;
    LocalFree((HLOCAL)w);
    *argc = n;
    return out;
}

static void die(const char *fmt, ...);

/* An environment variable in UTF-8, from Windows' own UTF-16 copy: the C
 * runtime's getenv gives it in the ANSI code page, as main's argv, and an
 * older runtime's _wgetenv is made from that. Kept for the life of the
 * process; NULL where it is unset */
static const char *utf8_getenv(const char *name) {
    wchar_t wname[64];
    if (!MultiByteToWideChar(CP_UTF8, 0, name, -1, wname, 64))
        return NULL;
    const DWORD n = GetEnvironmentVariableW(wname, NULL, 0);    /* its length and the NUL; 0 where unset */
    if (!n)
        return NULL;
    wchar_t *w = malloc((size_t)n * sizeof *w);
    char *s = NULL;
    if (w && GetEnvironmentVariableW(wname, w, n) == n - 1) {
        const int k = WideCharToMultiByte(CP_UTF8, 0, w, -1, NULL, 0, NULL, NULL);
        if (k > 0 && (s = malloc((size_t)k)) != NULL)
            WideCharToMultiByte(CP_UTF8, 0, w, -1, s, k, NULL, NULL);
    }
    free(w);
    if (!s)
        die("cannot read $%s", name);
    return s;
}
#else
static char **utf8_args(int *argc, char **argv) {     /* argv is the UTF-8 already */
    (void)argc;
    return argv;
}

static const char *utf8_getenv(const char *name) {    /* the environment is the UTF-8 already */
    return getenv(name);
}
#endif

#define READ_FRAMES 16384

static const char *usage =
    "usage: piquito-c [options] FILE...        transcribe, a sentence a line\n"
    "       piquito-c bench [options] FILE     time a transcription, or with\n"
    "                                          --speakers the diarizer alone\n"
    "       piquito-c segments [options] FILE  speech start and end times (s)\n"
    "       piquito-c probs [options] FILE     the speech probability every 32 ms, or\n"
    "                                          with --speakers, each speaker's\n"
    "                                          every 10 ms\n"
    "       piquito-c speakers [options] FILE  each turn's start, end (s) and speaker\n"
    "       piquito-c embed -m MODEL FILE...   each file's speaker embedding, -m a\n"
    "                                          speaker embedder's model, which bench\n"
    "                                          times and info describes\n"
    "       piquito-c info [options]           describe the model, with --speakers\n"
    "                                          the diarizer's\n"
    "       piquito-c models [--all]           the model files for this machine, and\n"
    "                                          where to get them; --all every one\n"
    "       piquito-c probe [--cpu] [-t N] [-v] each transcriber's speed here, estimated\n"
    "                                          before any is downloaded\n"
    "FILE is WAV or AIFF, or - for stdin; several print a line each: name, tab, text.\n"
    "Past --, every argument is a FILE.\n";

/* the options, a string of their own: together the two pass the 4095
 * characters a C99 compiler has to take in one literal (-Wpedantic) */
static const char *usage_options =
    "\n"
    "  -m, --model FILE    the recognizer's model (default: $PIQUITO_MODEL, else\n"
    "                      the only model in ./models or in models/ beside\n"
    "                      piquito-c, in its edition for this machine where that\n"
    "                      is all there: piquito-c models; a preview runs only\n"
    "                      when named)\n"
    "  -t, --threads N     threads (default: one per core)\n"
    "      --fast          Parakeet on the CPU, up to 7% faster; transcripts may\n"
    "                      differ slightly (not with --gpu or --npu)\n"
    "      --cpu, --gpu, --npu\n"
    "                      where the encoder runs, and nowhere else: piquito-c says\n"
    "                      why and stops where it cannot. Without one it chooses:\n"
    "                      an NPU's edition all here, unless a GPU is faster,\n"
    "                      else a GPU its probe finds faster than the CPU, else\n"
    "                      the CPU (-v says which)\n"
    "                        --cpu  the CPU: the same transcript on every machine\n"
    "                        --gpu  a GPU, through CUDA, Metal or Vulkan\n"
    "                        --npu  the Neural Engine (a build with ANE=1) or a\n"
    "                               Snapdragon's NPU (QNN=1), its encoder the one\n"
    "                               beside the model (piquito-c models); with QNN=1\n"
    "                               and none there, the graph is built here from\n"
    "                               the whole model, in a minute or two, and kept\n"
    "                               in $PIQUITO_QNN_CACHE\n"
    "      --encoder FILE  with --npu (which it implies), the NPU's encoder by\n"
    "                      name: a Core ML model (.mlmodelc) or a QNN graph (.qnn)\n"
    "      --max-chunk S   longest chunk, in seconds (the model's own: 30.72 for\n"
    "                      Parakeet); longer audio is cut at pauses\n"
    "      --language CODE the language spoken, such as en, for a model that is\n"
    "                      told it (piquito-c info); without it the model tells.\n"
    "                      With several models in models/ and no -m, it picks\n"
    "                      the one measured best for it (piquito-c models --all)\n"
    "      --clean         leave out fillers and repeats, for a model that can\n"
    "                      An option a model cannot take is refused.\n"
    "      --no-retry      don't retranscribe speech that gave no words\n"
    "      --no-context    don't extend a cut made mid-sentence\n"
    "                      (with --no-retry: each chunk exactly as NeMo has it)\n"
    "      --speakers      who said what, each turn named, with the diarizer's model\n"
    "                      in models/ (nemotron-3-diarization.pkf)\n"
    "      --diarizer FILE the diarizer's model by name (and says --speakers)\n"
    "      --no-hold       give every voice a speaker's number as it is heard, a\n"
    "                      few seconds of an ad's too (the model as NeMo runs it)\n"
    "      --json          the transcript as JSON (piquito/1): sentences, words,\n"
    "                      captions, and chunks with their tokens\n"
    "      --srt, --vtt    subtitles\n"
    "      --context TEXT  Qwen: words to expect in the audio\n"
    "      --align FILE    Qwen: the forced aligner's .pkf, for word times (default:\n"
    "                      qwen3-fa-0.6b.pkf beside the model, or in models/)\n"
    "      --no-align      Qwen: the text alone, no word times\n"
    "      --stream        transcribe FILE as it arrives, a line per pause\n"
    "      --pause MS      with --stream, the pause that ends a line (1000)\n"
    "      --cosine        with embed, each later file's cosine with the first's\n"
    "      --at S          with embed, or bench of an embedder: the excerpt from S\n"
    "                      seconds in\n"
    "      --seconds S     and its length (the rest of the file)\n"
    "                      The embedder runs on the CPU: besides these it takes -m,\n"
    "                      -t, -v and --cpu, and refuses the rest.\n"
    "  -v, --verbose       report the input and timings on stderr (and in --json)\n"
    "\n"
    "piquito-c ends 0, or 1 where the run failed (a file, a model or a device\n"
    "that is not there), or 2 where the command line cannot be acted on.\n"
    "PIQUITO_GPU=0 in the environment keeps every model off the GPU\n"
    "(AGENT_NOTES.md, \"Environment variables\", has the others).\n";

enum { SUBS_SRT = 1, SUBS_VTT = 2 };

/* Where the encoder runs when the command line says: --cpu, --gpu, --npu.
 * One at most, and it is that or piquito-c stops, never another quietly. */
enum { DEV_CPU = 1, DEV_GPU, DEV_NPU };

typedef struct {
    const char *cmd, *in, *npu;      /* npu: --encoder's file */
    const char *model, *diarizer;    /* -m's file, a recognizer's, and --diarizer's */
    const char **ins;                /* every input file; in is the first */
    const char *heard, *cut;         /* the first option a transcript or a diarizer takes and the embedder
                                      * does not; the first of --at and --seconds, the embedder's alone */
    int nin, threads, json, subs, verbose, stream, fast, no_retry, no_context, no_hold, all;   /* subs: SUBS_SRT or SUBS_VTT */
    int speakers, dev;               /* dev: 0, piquito-c's choice, or DEV_CPU, DEV_GPU, DEV_NPU */
    int cosine;
    const char *language;            /* --language's code, for a model that is told one */
    const char *context, *align;     /* --context's words to expect; --align's forced aligner */
    int no_align;                    /* --no-align */
    int clean;                       /* --clean */
    double max_chunk, pause_ms, at, seconds;
} opts;

/* A device or file can fail to open just after an engine starts.
 * On the Vivobook, leaving its workers to process exit sometimes
 * gave 0xc0000409 instead of 1 (backend/avx2/CLIMB.md, 2026-12-12).
 * Keep only idle engines here, during open. Clear them before a
 * run, where even a callback could report an error. */
static struct {
    pk_asr *asr;
    pk_diar *diar;
    pk_cohere *cohere;
    pk_embed *embed;
} opening;

static void die(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "piquito-c: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    pk_embed_free(opening.embed);
    pk_cohere_free(opening.cohere);
    pk_diar_free(opening.diar);
    pk_asr_free(opening.asr);
    exit(1);
}

/* A command line that cannot be acted on, on any machine: an option not
 * known, a value it does not take, two that contradict, no input. It ends 2,
 * where a run that failed - a file, a model, a device not there - ends 1
 * (die), so that a script can tell a call to correct from one to retry. */
static void bad(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    fprintf(stderr, "piquito-c: ");
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
    exit(2);
}

/* pk_wav_open's reason; on Windows, for a name with a wildcard in it, the
 * real one: cmd and PowerShell leave *.wav to the program, which takes
 * names (README, "Try it"), where _wfopen says only "Invalid argument" */
static void cannot_open(const char *path, const char *err) {
#ifdef _WIN32
    if (strpbrk(path, "*?"))
        die("%s: Windows doesn't expand wildcards; see README", path);
#else
    (void)path;
#endif
    die("%s", err);
}

static double num(const char *flag, const char *s, double lo, double hi) {
    char *end;
    double v = s ? strtod(s, &end) : 0;
    if (!s || end == s || *end || !(v >= lo && v <= hi))
        bad("%s wants a number in [%g, %g], not '%s'", flag, lo, hi, s ? s : "");
    return v;
}

/* An option that is a transcript's or a diarizer's and nothing to the
 * speaker embedder, which hears a clip whole, on the CPU (embedder_takes) */
static int not_embedders(const char *a) {
    static const char *const k[] = { "--diarizer", "--speakers", "--max-chunk", "--pause", "--json", "--srt",
                                     "--vtt", "--stream", "--fast", "--encoder", "--no-retry", "--no-hold",
                                     "--no-context" };
    for (size_t i = 0; i < sizeof k / sizeof k[0]; i++)
        if (!strcmp(a, k[i]))
            return 1;
    return 0;
}

/* The speaker embedder's part of the command line, for `what` (piquito-c
 * embed, or bench once -m's model is seen to be an embedder's): its model,
 * -t, -v, the excerpt and --cpu. Nothing else is taken and dropped: an
 * option it has no use for is refused, and so are --gpu and --npu, the
 * embedder having the CPU's path alone (core/embed.c), where each of them
 * means that device or nothing. */
static void embedder_takes(const opts *o, const char *what) {
    if (o->heard)
        bad("%s takes no %s: the embedder's options are -m, -t, -v, --at, --seconds, --cosine and --cpu", what,
            o->heard);
    if (o->dev > DEV_CPU)
        bad("%s: a speaker embedder runs on the CPU alone: with --cpu or no device named, not %s", what,
            o->dev == DEV_GPU ? "--gpu" : "--npu");
}

static void parse(int argc, char **argv, opts *o) {
    memset(o, 0, sizeof *o);
    o->cmd = "text";
    o->max_chunk = 0;               /* the model's own (max_chunk_of) */
    o->pause_ms = 1000;
    o->ins = calloc((size_t)argc, sizeof *o->ins);
    if (!o->ins)
        die("out of memory");
    int names = 0;                   /* past --, every argument is a file's name */
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i], *v = i + 1 < argc ? argv[i + 1] : NULL;
        if (!names && !o->heard && not_embedders(a)) o->heard = a;
        if (names) o->ins[o->nin++] = a;
        else if (!strcmp(a, "--")) names = 1;
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) { fputs(usage, stdout); fputs(usage_options, stdout); exit(0); }
        else if (!strcmp(a, "--version")) { puts("piquito-c " PIQUITO_VERSION); exit(0); }
        else if (!strcmp(a, "-m") || !strcmp(a, "--model")) {
            if (!v) bad("%s wants a file", a);
            if (o->model) bad("one -m, the recognizer's model; the diarizer's is --diarizer's");
            o->model = v;
            i++;
        }
        else if (!strcmp(a, "--diarizer")) {
            if (!v) bad("%s wants a file", a);
            if (o->diarizer) bad("one --diarizer");
            o->diarizer = v;
            o->speakers = 1;
            i++;
        }
        else if (!strcmp(a, "--speakers")) o->speakers = 1;
        else if (!strcmp(a, "--cosine")) o->cosine = 1;
        else if (!strcmp(a, "--language")) { if (!v) bad("%s wants a code, such as en", a); o->language = v; i++; }
        else if (!strcmp(a, "--clean")) o->clean = 1;
        else if (!strcmp(a, "--at")) { o->at = num(a, v, 0, 1e6); if (!o->cut) o->cut = a; i++; }
        else if (!strcmp(a, "--seconds")) { o->seconds = num(a, v, 0.01, 600); if (!o->cut) o->cut = a; i++; }
        else if (!strcmp(a, "-t") || !strcmp(a, "--threads")) { o->threads = (int)num(a, v, 1, 256); i++; }
        else if (!strcmp(a, "--max-chunk")) { o->max_chunk = num(a, v, 1, 3600); i++; }
        else if (!strcmp(a, "--pause")) { o->pause_ms = num(a, v, 32, 10000); i++; }
        else if (!strcmp(a, "--context")) { if (!v) die("%s wants text", a); o->context = v; i++; }
        else if (!strcmp(a, "--align")) { if (!v) die("%s wants a file", a); o->align = v; i++; }
        else if (!strcmp(a, "--no-align")) o->no_align = 1;
        else if (!strcmp(a, "--json")) o->json = 1;
        else if (!strcmp(a, "--srt")) o->subs = SUBS_SRT;
        else if (!strcmp(a, "--vtt")) o->subs = SUBS_VTT;
        else if (!strcmp(a, "--stream")) o->stream = 1;
        else if (!strcmp(a, "--fast")) o->fast = 1;
        else if (!strcmp(a, "--cpu") || !strcmp(a, "--gpu") || !strcmp(a, "--npu")) {
            const int d = a[2] == 'c' ? DEV_CPU : a[2] == 'g' ? DEV_GPU : DEV_NPU;
            if (o->dev && o->dev != d) bad("one of --cpu, --gpu and --npu");
            o->dev = d;
        }
        else if (!strcmp(a, "--encoder")) { if (!v) bad("%s wants an NPU's encoder: a .mlmodelc or a .qnn", a); o->npu = v; i++; }
        else if (!strcmp(a, "--all")) o->all = 1;
        else if (!strcmp(a, "--qnn")) bad("--qnn is --npu now, which builds the graph where none is beside the model");
        else if (!strcmp(a, "--no-retry")) o->no_retry = 1;
        else if (!strcmp(a, "--no-hold")) o->no_hold = 1;
        else if (!strcmp(a, "--no-context")) o->no_context = 1;
        else if (!strcmp(a, "-v") || !strcmp(a, "--verbose")) o->verbose = 1;
        else if (a[0] == '-' && a[1]) bad("unknown option %s", a);
        else if (!o->nin && !strcmp(o->cmd, "text") && (!strcmp(a, "bench") || !strcmp(a, "info")
                 || !strcmp(a, "segments") || !strcmp(a, "probs") || !strcmp(a, "models")
                 || !strcmp(a, "speakers") || !strcmp(a, "embed") || !strcmp(a, "probe")))
            o->cmd = a;
        else o->ins[o->nin++] = a;
    }
    o->in = o->nin ? o->ins[0] : NULL;
    if (o->npu && o->dev && o->dev != DEV_NPU)
        bad("--encoder names an NPU's encoder: with --npu, not %s", o->dev == DEV_CPU ? "--cpu" : "--gpu");
    if (o->npu)
        o->dev = DEV_NPU;
    /* --fast is how the CPU's encoder adds up (pk_asr_set_fast_mode): with
     * no device named it holds wherever the CPU is the one chosen, and -v
     * says where it did */
    if (o->fast && o->dev > DEV_CPU)
        bad("--fast is the CPU's arithmetic: with --cpu or no device named, not %s",
            o->dev == DEV_GPU ? "--gpu" : "--npu");
    const char *subs = o->subs == SUBS_VTT ? "--vtt" : "--srt";
    if (o->json && o->subs)
        bad("--json or %s, not both", subs);
    /* piquito-c embed's options, held before any file is opened; bench's
     * with an embedder's model once main has seen what -m's is */
    const int emb = !strcmp(o->cmd, "embed");
    if (emb)
        embedder_takes(o, "piquito-c embed");
    if (o->nin > 1 && (o->subs || o->stream || (strcmp(o->cmd, "text") && !emb)))
        bad("one input file for %s", o->subs ? subs : o->stream ? "--stream" : o->cmd);
    if (o->stream && o->subs)
        bad("--stream or %s, not both", subs);
    if (o->all && strcmp(o->cmd, "models"))
        bad("--all is for piquito-c models");
    if (o->cosine && (!emb || o->nin < 2))
        bad("--cosine is for piquito-c embed, with two files or more");
    if (o->cut && !emb && (o->speakers || strcmp(o->cmd, "bench")))
        bad("%s is for piquito-c embed, and bench with a speaker embedder's model; not %s", o->cut,
            o->speakers ? "the diarizer" : strcmp(o->cmd, "text") ? o->cmd : "a transcript");
    if (o->speakers && o->stream)
        bad("--speakers with --stream: not yet");
    /* --speakers (which --diarizer says too) is the diarizer's turn of a
     * command: in a transcript who said what, of probs and bench the
     * diarizer's own, of info its model. There a recognizer has no part
     * but in the transcript, and in info, which describes both. */
    const int text = !strcmp(o->cmd, "text"), spk = !strcmp(o->cmd, "speakers");
    if (o->speakers && (!strcmp(o->cmd, "segments") || !strcmp(o->cmd, "models")))
        bad("--speakers is for a transcript, piquito-c speakers, probs, bench and info; not %s", o->cmd);
    if (o->model && (spk || (o->speakers && !text && strcmp(o->cmd, "info"))))
        bad("-m is a recognizer's model, and %s%s hears the diarizer alone: --diarizer names its model", o->cmd,
            spk ? "" : " --speakers");
    if (!strcmp(o->cmd, "probe") && (o->nin || o->model || o->speakers || o->dev == DEV_NPU))
        bad("piquito-c probe takes no file or model, and --cpu or --gpu alone");
    if (!o->in && strcmp(o->cmd, "info") && strcmp(o->cmd, "models") && strcmp(o->cmd, "probe")) {
        fputs(usage, stderr);
        fputs(usage_options, stderr);
        exit(2);
    }
}

/* -m, $PIQUITO_MODEL, or the one .pkf in ./models/ or models/ beside argv[0] */
/* What this build runs: the CPU's editions always, an NPU's where it was
 * built with that NPU's code (make ANE=1, QNN=1) */
static int can_run(const ed_edition *e) {
#ifdef PK_ANE
    if (e->kind == ED_COREML)
        return 1;
#endif
#ifdef PK_QNN
    if (e->kind == ED_QNN)
        return 1;
#endif
    return e->kind == ED_CPU;
}

static char qnn_why[256];    /* why QNN named no chip, for piquito-c models */

/* Windows on Snapdragon: the FastRPC under QNN's stub writes lines of its
 * own to stderr, past QNN's log, the first time a process reaches the DSP:
 * "DSP_INFO UNSUPPORTED_KEY: 49" to 51, twice, on snappy's X1E78100 and
 * none on the X2E84100 (2026-12-03). A program's stderr is its own, so
 * piquito-c, not the library, turns it to NUL for that first reach, unless
 * PIQUITO_QNN_LOG asks for what QNN says: the descriptor and the process's
 * handle, as the Piquito app's model.rs (hushed) turns them. One thread runs
 * here; the library's reasons come back in err, printed after. */
#if defined(_WIN32) && defined(PK_QNN)
static int npu_reached;    /* the DSP's lines come once a process */
static int hush_fd = -1;   /* descriptor 2 as it was, while hushed */

static void hush_begin(void) {
    const char *log = utf8_getenv("PIQUITO_QNN_LOG");
    if (npu_reached++ || (log && *log))
        return;
    const int nul = _open("NUL", _O_WRONLY);
    if (nul < 0)
        return;
    fflush(stderr);
    hush_fd = _dup(2);
    if (hush_fd < 0) {    /* no descriptor 2 to turn */
        _close(nul);
        return;
    }
    _dup2(nul, 2);
    _close(nul);
    SetStdHandle(STD_ERROR_HANDLE, (HANDLE)_get_osfhandle(2));
}

static void hush_end(void) {
    if (hush_fd < 0)
        return;
    fflush(stderr);
    _dup2(hush_fd, 2);
    _close(hush_fd);
    hush_fd = -1;
    /* turning descriptor 2 closed the handle it stood on: the one to put
     * back is the descriptor's new one */
    SetStdHandle(STD_ERROR_HANDLE, (HANDLE)_get_osfhandle(2));
}
#else
static void hush_begin(void) {}
static void hush_end(void) {}
#endif

static int qnn_chip(char *chip, unsigned cap) {
    return pk_qnn_chip(chip, cap, qnn_why, sizeof qnn_why);
}

/* this machine as models.json's rule sees it, asked once: with QNN=1 QNN
 * loads its library to name the NPU's chip. Its gpu stays 0, whatever is
 * there, so that ed_choose on it gives the NPU's edition where one fits: a
 * GPU that outruns the NPU puts the CPU's first (ed_fit), and what a slim
 * file runs on is still the NPU. device_gpu has the GPU */
static const ed_device *device(void) {
    static ed_device d;
    static int asked;
    if (!asked) {
        hush_begin();
        ed_this_device(&d, qnn_chip), asked = 1;
        hush_end();
    }
    return &d;
}

/* the same in a record of its own, with whether a transcriber runs on its
 * GPU, which sets the class of a CPU edition's speed (ed_class) and, on a
 * Mac whose GPU outruns its Neural Engine, the edition to have: the GPU
 * probe, 0.35-0.39 s on a GB10 (pk_gpu_describe), run once */
static const ed_device *device_gpu(void) {
    static ed_device d;
    static int asked;
    if (!asked) {
        pk_gpu_info g;
        d = *device();
        hush_begin();
        pk_gpu_describe(&g), asked = 1;
        hush_end();
        d.gpu = g.asr;
    }
    return &d;
}

/* Whether a whole model left to choose runs on the GPU before the NPU whose
 * edition is npu: only a Mac's GPU ever does (pk_gpu_info.asr 2), so no
 * other machine's probe is run to know it */
static int gpu_first(const ed_edition *npu) {
    return npu && npu->kind == ED_COREML && device_gpu()->gpu > 1;
}

/* an edition's encoder as it sits in a models folder: a Core ML model
 * unpacked from its archive into the folder it names without .aar, as
 * the Piquito app unpacks it; a graph as it downloads */
static void encoder_name(const ed_edition *e, char *out, size_t cap) {
    const char *f = e->encoder.file;
    size_t n = strlen(f);
    if (e->kind == ED_COREML && n > 4 && !strcmp(f + n - 4, ".aar"))
        n -= 4;
    snprintf(out, cap, "%.*s", (int)n, f);
}

/* path's size, or -1 where it can't be opened or isn't a regular file */
static long long file_size(const char *path) {
    FILE *f = pk_os_fopen(path, "rb");
    if (!f)
        return -1;
    const int64_t n = pk_os_file_size(f);
    fclose(f);
    return (long long)n;
}

/* e's encoder at path: a Core ML model is a folder, there once its
 * model.mil is */
static int encoder_here(const ed_edition *e, const char *path) {
    char mil[4608 + 16];
    if (e->kind != ED_COREML)
        return file_size(path) >= 0;
    snprintf(mil, sizeof mil, "%s/model.mil", path);
    return file_size(mil) >= 0;
}

/* where path's last slash is, Windows' backslash too, or NULL */
static const char *last_slash(const char *path) {
    const char *slash = strrchr(path, '/');
#ifdef _WIN32
    const char *back = strrchr(path, '\\');
    if (back && (!slash || back > slash))
        slash = back;
#endif
    return slash;
}

/* models/ in the working directory, then models/ beside piquito-c */
static void models_dir(int i, const char *argv0, char *out, size_t cap) {
    const char *slash = last_slash(argv0);
    if (i == 0 || !slash)
        snprintf(out, cap, "models/");
    else
        snprintf(out, cap, "%.*s/models/", (int)(slash - argv0), argv0);
}

/* which of m's files dir holds for edition e: 2 its own all, 1 some, 0 none */
static int edition_here(const ed_edition *e, const char *dir) {
    char p[4608], name[512];
    snprintf(p, sizeof p, "%s%s", dir, e->model.file);
    int n = file_size(p) >= 0;
    if (!e->encoder.file)
        return 2 * n;
    encoder_name(e, name, sizeof name);
    snprintf(p, sizeof p, "%s%s", dir, name);
    n += encoder_here(e, p);
    return n == 2 ? 2 : n > 0;
}

static const char *model_path;    /* the model file, as loaded */

/* why piquito-c doesn't take the transcriber m unasked, in why: 1, or 0
 * where it does, m stable and no newer than this piquito-c */
static int named_only(const ed_model *m, char *why, size_t cap) {
    const ed_edition *cpu = ed_cpu(m);
    if (cpu->needs && ed_version_cmp(cpu->needs, PIQUITO_VERSION) > 0)
        snprintf(why, cap, "needs piquito-c %s or later", cpu->needs);
    else if (!ed_may(m, cpu, 0))
        snprintf(why, cap, "is a preview, which runs where -m names it");
    else
        return 0;
    return 1;
}

/* The model where neither -m nor $PIQUITO_MODEL names one: in ./models,
 * else models/ beside piquito-c, each of models.json's transcribers that
 * piquito-c takes unasked in its edition for this machine where that
 * edition is all there (a slim file and its encoder), else its whole .pkf,
 * the CPU's; one model, or -m says which, or --language does: of two or
 * more there, the one ed_best recommends of them for that language (the
 * most accurate of those that run well here, by the units piquito-c
 * models --all prints), each at the speed of what this run gives it (in
 * running and run_device, below) */
static int want_dev;    /* the command line's --cpu, --gpu or --npu, for find_model */
static const char *want_language;   /* its --language, or NULL */
/* --language chose the model, and the model is not told one (Parakeet
 * writes what it hears): the flag has done its work, and is the
 * document's language without being asked of the model, which would
 * refuse it (pk_asr_check) */
static int language_chose, language_unasked;

/* The edition each model find_model found runs from in this run, for
 * ed_best to rank it by, which otherwise takes the best this build has
 * for the machine: an NPU's for a whole .pkf whose encoder is not there,
 * or under --cpu, would rank the 2B by Core ML's 82.6x, which runs well,
 * where a computer's CPU gives it 18.5x (models.json's speed), which does
 * not, and give it Chinese where nano is the CPU's answer. A
 * slim file runs its NPU's encoder; a whole .pkf its NPU's where that sits
 * beside it (asr_device) or --npu asks and QNN builds it here
 * (builds_graph), else the CPU's edition, which under --npu runs nowhere:
 * such a file is chosen only where it is alone (find_model) */
static const ed_edition *running[8];
static int n_running;

static int runs_here(const ed_edition *e) {
    for (int i = 0; i < n_running; i++)
        if (running[i] == e)
            return 1;
    return 0;
}

/* Whether asr_device builds a whole .pkf's QNN graph here under --npu,
 * with its graph not beside it: a build with QNN=1, for a QNN edition or
 * where $PIQUITO_QNN_TARGET or $PIQUITO_QNN_CACHE asks */
static int builds_graph(const ed_edition *e) {
#ifdef PK_QNN
    return (e && e->kind == ED_QNN) || getenv("PIQUITO_QNN_TARGET") || getenv("PIQUITO_QNN_CACHE");
#else
    (void)e;
    return 0;
#endif
}

/* and the machine as that run sees it: a CPU edition is a GPU's speed
 * (ed_class) where --gpu says so or, left to piquito-c, where the probe
 * puts a transcriber on the GPU; never under --cpu, nor --npu */
static ed_device run_device(void) {
    ed_device d = *device();
    d.gpu = want_dev == DEV_GPU ? 1 : want_dev ? 0 : device_gpu()->gpu;
    return d;
}

static const char *find_model(const char *argv0, char *found, size_t cap) {
    char dir[4096], p[4608], slim_alone[4608] = "", npu_alone[4608] = "", skipped[4608 + 64] = "";
    for (int d = 0; d < 2; d++) {
        models_dir(d, argv0, dir, sizeof dir);
        int n = 0;
        static ed_model have[8];        /* the models found, and each one's file */
        static char at[8][4608];
        for (int i = 0; i < ed_n_models; i++) {
            const ed_model *m = &ed_catalog[i];
            char pick[4608] = "", why[64], name[512];
            if (m->task != ED_TRANSCRIBE)
                continue;
            if (named_only(m, why, sizeof why)) {
                snprintf(p, sizeof p, "%s%s.pkf", dir, m->name);
                if (!skipped[0] && file_size(p) >= 0)
                    snprintf(skipped, sizeof skipped, "%s %s", p, why);
                continue;
            }
            /* its NPU's edition for this machine, where this build runs
             * one; --cpu and --gpu run the whole model's encoder, which a
             * slim file has not */
            const ed_edition *npu = ed_choose(m, device(), can_run, 0), *runs = NULL;
            if (npu->kind == ED_CPU || want_dev == DEV_CPU || want_dev == DEV_GPU)
                npu = NULL;
            /* the whole model for a GPU that comes first, where it is here:
             * a slim file beside it, or alone, is the NPU's */
            snprintf(p, sizeof p, "%s%s.pkf", dir, m->name);
            if (npu && !want_dev && file_size(p) >= 0 && gpu_first(npu))
                npu = NULL;
            snprintf(p, sizeof p, "%s%s-slim.pkf", dir, m->name);
            if (file_size(p) >= 0) {
                if (npu && edition_here(npu, dir) == 2) {
                    snprintf(pick, sizeof pick, "%s", p);
                    runs = npu;
                } else
                    snprintf(slim_alone, sizeof slim_alone, "%s", p);
            }
            snprintf(p, sizeof p, "%s%s.pkf", dir, m->name);
            if (!pick[0] && file_size(p) >= 0) {
                snprintf(pick, sizeof pick, "%s", p);
                runs = ed_cpu(m);
                if (npu) {
                    char enc[4608];
                    encoder_name(npu, name, sizeof name);
                    snprintf(enc, sizeof enc, "%s%s", dir, name);
                    if (encoder_here(npu, enc) || (want_dev == DEV_NPU && builds_graph(npu)))
                        runs = npu;
                }
                /* under --npu, one that runs on no NPU here, which
                 * asr_device would stop on, is not chosen from others */
                if (want_dev == DEV_NPU && runs != npu && !builds_graph(npu)) {
                    if (!npu_alone[0])
                        snprintf(npu_alone, sizeof npu_alone, "%s", p);
                    pick[0] = 0;
                }
            }
            if (pick[0] && n < 8) {
                have[n] = *m;
                running[n] = runs;
                snprintf(at[n++], sizeof at[0], "%s", pick);
            }
        }
        n_running = n;
        int k = 0;
        if (n > 1) {
            const ed_model *best = NULL;
            if (want_language) {
                const ed_device here = run_device();
                best = ed_best(have, n, &want_language, 1, &here, runs_here).model;
            }
            if (!best)
                die("two models, %s and %s: say which with -m%s", at[0], at[1],
                    want_language ? "" : ", or the language spoken with --language");
            k = (int)(best - have);
            language_chose = 1;
        }
        if (n) {
            snprintf(found, cap, "%s", at[k]);
            return found;
        }
    }
    /* the one there, under --npu, though it runs on no NPU here: for
     * asr_device to say why */
    if (npu_alone[0]) {
        snprintf(found, cap, "%s", npu_alone);
        return found;
    }
    if (slim_alone[0])
        die("%s runs only with its NPU's encoder beside it, in a build with that NPU: piquito-c models says "
            "what runs here, and where to get it", slim_alone);
    if (skipped[0])
        die("no model piquito-c takes unasked: %s", skipped);
    die("no model: -m FILE.pkf, or one in models/ (piquito-c models says where to get one; README, \"Try it\", "
        "makes one)");
    return NULL;
}

static pk_model *open_model(const char *path) {
    char err[512];
    pk_model *m = pk_model_load(path, err, sizeof err);
    if (!m)
        die("%s%s", err, strstr(err, "slim model file") ? " (piquito-c models says what runs here)" : "");
    return m;
}

/* the recognizer: -m's, $PIQUITO_MODEL, or models/'s */
static pk_model *load_model(const char *flag, const char *argv0) {
    static char found[4608];
    const char *p = flag ? flag : utf8_getenv("PIQUITO_MODEL");
    if (!p)
        p = find_model(argv0, found, sizeof found);
    pk_model *m = open_model(p);
    if (pk_model_speakers(m))
        die("%s is a diarizer's model, which says who speaks when, not what is said: --diarizer takes it", p);
    model_path = p;
    pk_model_caps caps;
    pk_model_caps_get(m, &caps);
    language_unasked = language_chose && !caps.takes_language;
    return m;
}

/* The diarizer where --speakers or piquito-c speakers has no --diarizer: in
 * ./models, else models/ beside piquito-c, the .pkf of each of models.json's
 * diarizers that piquito-c takes unasked (stable, and no newer than it), as
 * find_model finds a recognizer; one, or --diarizer says which. A recording
 * is diarized only where --speakers, or --diarizer, asks. */
static pk_model *find_diarizer(const char *what, const char *argv0) {
    char dir[4096], p[4608], found[4608] = "", why[64];
    for (int d = 0; d < 2 && !found[0]; d++) {
        models_dir(d, argv0, dir, sizeof dir);
        for (int i = 0; i < ed_n_models; i++) {
            const ed_model *m = &ed_catalog[i];
            if (m->task != ED_DIARIZE || named_only(m, why, sizeof why))
                continue;
            snprintf(p, sizeof p, "%s%s.pkf", dir, m->name);
            if (file_size(p) < 0)
                continue;
            if (found[0])
                die("two diarizers' models, %s and %s: say which with --diarizer", found, p);
            snprintf(found, sizeof found, "%s", p);
        }
    }
    if (!found[0])
        die("%s needs a diarizer's model: --diarizer FILE.pkf, or one in models/, such as nemotron-3-diarization.pkf "
            "(piquito-c models says where to get it; AGENT_NOTES.md, \"Who said what\", makes it)", what);
    pk_model *m = open_model(found);
    if (!pk_model_speakers(m))
        die("%s is not a diarizer's model", found);
    return m;
}

/* Where the encoder runs, for -v and bench: NULL for the CPU, else the NPU,
 * and in npu_file the encoder it was given */
static const char *npu_name;
static char npu_file[4608];

/* The NPU's encoder for m beside it, by its edition's name for this
 * machine: 1 and its path in out where it is there, 0 where it is not or
 * this piquito-c runs no NPU here (*e then NULL or the CPU's edition) */
static int edition_encoder(const pk_model *m, char *out, size_t cap, const ed_edition **e) {
    const ed_model *cm = ed_find(pk_model_name(m));
    *e = cm ? ed_choose(cm, device(), can_run, 1) : NULL;
    if (!*e || (*e)->kind == ED_CPU)
        return 0;
    char name[512];
    encoder_name(*e, name, sizeof name);
    const char *slash = last_slash(model_path);
    snprintf(out, cap, "%.*s%s", slash ? (int)(slash - model_path + 1) : 0, model_path, name);
    return encoder_here(*e, out);
}

/* A transcriber for m, its encoder where the command line says (--cpu,
 * --gpu, --npu: there, or piquito-c stops with the reason), else where
 * piquito-c chooses: on the NPU where its edition's encoder for this
 * machine is beside the model, a slim file or a whole one (as the Piquito
 * app leaves a whole model it has added the NPU's encoder to), else on a GPU
 * the library's probe adopts, else on the CPU. The VAD alone (encodes 0)
 * takes none. */
/* --gpu is that device or nothing, to a run's end as at its start (asr_new,
 * diar_new). A GPU that fails partway is dropped and the CPU finishes
 * (pk_asr_drop_gpu), so what the run wrote is whole; what it is not is the
 * run that was asked for, and it ends 1, saying so once. `on` is
 * pk_asr_gpu's or pk_diar_gpu's answer when the work is done. */
static int gpu_left;

static void gpu_held(const opts *o, int on, const pk_gpu_info *gi) {
    if (o->dev != DEV_GPU || on || gpu_left)
        return;
    gpu_left = 1;
    fprintf(stderr, "piquito-c: --gpu: %s: the CPU ran the rest\n", gi->reason[0] ? gi->reason : "the GPU stopped");
}

/* Qwen's forced aligner where --align names none: QW_ALIGNER beside the
 * model's file, else in ./models, else models/ beside piquito-c. Its words'
 * times are what a transcript's words, captions and speakers are built
 * from, as Parakeet's tokens' are, so a Qwen run takes it unasked
 * (pk_asr_use_aligner, in asr_new); --no-align is the text alone. */
#define QW_ALIGNER "qwen3-fa-0.6b.pkf"
static const char *find_aligner(const char *argv0, char *out, size_t cap) {
    const char *slash = last_slash(model_path);
    snprintf(out, cap, "%.*s%s", slash ? (int)(slash - model_path + 1) : 0, model_path, QW_ALIGNER);
    for (int d = 0; d < 2 && file_size(out) < 0; d++) {
        char dir[4096];
        models_dir(d, argv0, dir, sizeof dir);
        snprintf(out, cap, "%s%s", dir, QW_ALIGNER);
    }
    if (file_size(out) < 0)
        die("%s's words are timed by Qwen's forced aligner, and there is no %s beside it or in models/: "
            "--align FILE names one (docs/QWEN.md makes it), --no-align gives the text alone",
            model_path, QW_ALIGNER);
    return out;
}

/* The aligner's model for a recognizer whose words' times are one's
 * (pk_model_caps: word_times 2), loaded once by main, or NULL */
static pk_model *g_aligner;

static void asr_device(pk_asr *a, const opts *o, const pk_model *m, int encodes) {
    pk_asr_set_fast_mode(a, o->fast);
    char err[512], here[4608];
    const int whole = pk_model_has_encoder(m);
    if (o->dev == DEV_CPU || o->dev == DEV_GPU) {
        const char *flag = o->dev == DEV_CPU ? "--cpu" : "--gpu";
        if (encodes && !whole)
            die("%s: %s is a slim model file, whose only encoder is an NPU's: the whole model runs on the CPU "
                "and a GPU (piquito-c models)", flag, model_path);
        pk_asr_set_gpu(a, o->dev == DEV_CPU ? 0 : 2);
        pk_gpu_info gi;
        if (encodes && o->dev == DEV_GPU && !pk_asr_gpu_open(a, &gi))
            die("--gpu: no GPU runs the encoder here: %s", gi.reason[0] ? gi.reason : "none found");
        return;
    }
    if (!encodes)
        return;
    const char *npu = o->npu;
    const ed_edition *e = NULL;
    int build = 0;              /* --npu with QNN=1 and no graph beside the model: built here */
    /* left to choose, a GPU that outruns this machine's NPU runs the whole
     * model though the NPU's encoder is beside it (an M5 Ultra) */
    if (!npu && edition_encoder(m, here, sizeof here, &e) && !(whole && !o->dev && gpu_first(e)))
        npu = here;
    else if (!npu && (o->dev == DEV_NPU || !whole)) {
        if (o->dev == DEV_NPU && whole && builds_graph(e))
            build = 1;
        else if (!e || e->kind == ED_CPU) {
            if (o->dev == DEV_NPU)
                die("--npu: this piquito-c runs no NPU here for %s (a build with ANE=1 on a Mac, QNN=1 on a "
                    "Snapdragon; piquito-c models)", model_path);
            die("%s is a slim model file, which runs only on an NPU, and this piquito-c runs none here: the "
                "whole model runs on the CPU (piquito-c models)", model_path);
        } else
            die("%s runs on %s with its encoder, %s, beside it, or one named with --encoder (piquito-c models "
                "says where to get it)", model_path, e->about, last_slash(here) ? last_slash(here) + 1 : here);
    }
    if (npu) {
        hush_begin();
        const int rc = pk_asr_use_encoder(a, npu, err, sizeof err);
        hush_end();
        if (rc)
            die("%s: %s", npu, err);
        const size_t n = strlen(npu);
        npu_name = n > 4 && !strcmp(npu + n - 4, ".qnn") ? "the Hexagon NPU" : "Apple's Neural Engine";
        snprintf(npu_file, sizeof npu_file, "%s", npu);
    }
    if (build) {
        const char *cache = utf8_getenv("PIQUITO_QNN_CACHE");
        hush_begin();
        const int rc = pk_asr_use_qnn(a, 1, cache, err, sizeof err);
        hush_end();
        if (rc)
            die("--npu: %s", err);
        npu_name = "the Hexagon NPU";
        snprintf(npu_file, sizeof npu_file, "%s", cache ? cache : "the graph built here");
    }
}

static pk_asr *asr_new(const opts *o, const pk_model *m, int encodes) {
    pk_asr *a = pk_asr_new(m, o->threads);
    if (!a)
        die("out of memory");
    char why[256];
    if (g_aligner && pk_asr_use_aligner(a, g_aligner, why, sizeof why))
        die("%s", why);
    opening.asr = a;
    asr_device(a, o, m, encodes);
    opening.asr = NULL;
    return a;
}

/* The diarizer where the command line says: --cpu its CPU, --gpu a GPU or
 * piquito-c stops. It has no NPU's encoder: with --npu it is the CPU's, so
 * that a named device leaves nothing to a probe. */
static pk_diar *diar_new(const opts *o, const pk_model *dm) {
    pk_diar *dz = pk_diar_new(dm, o->threads);
    if (!dz)
        die("out of memory");
    opening.diar = dz;
    if (o->dev == DEV_CPU || o->dev == DEV_NPU)
        pk_diar_set_gpu(dz, 0);
    else if (o->dev == DEV_GPU) {
        pk_gpu_info gi;
        pk_diar_set_gpu(dz, 2);
        if (!pk_diar_gpu_open(dz, &gi))
            die("--gpu: no GPU runs the diarizer here: %s", gi.reason[0] ? gi.reason : "none found");
    }
    opening.diar = NULL;
    return dz;
}

/* A transcription's -1: memory run out, or, in a slim model, which has no
 * encoder of its own to fall back on, the accelerator's failing or taking
 * no chunk that long */
static void run_failed(const pk_model *m) {
    if (!pk_model_has_encoder(m))
        die("the encoder could not run: %s leaves its own out, and the accelerator's failed or takes "
            "no chunk this long (--max-chunk)", pk_model_name(m));
    die("out of memory");
}

/* The rest of an open file, front to back, as 16 kHz mono float, whole:
 * stdin's, or a pipe's, where no scratch file can be made for it */
static float *read_all(pk_wav *w, const pk_wav_info *info, const char *path, int rate, size_t *n) {
    pk_resampler *rs = NULL;
    if (info->rate != (uint32_t)rate && !(rs = pk_resampler_new(info->rate, (uint32_t)rate)))
        die("%s: cannot resample from %u Hz", path, (unsigned)info->rate);
    float *in = malloc(READ_FRAMES * sizeof *in);
    size_t cap = 1 << 20, got = 0;
    float *x = malloc(cap * sizeof *x);
    if (!in || !x)
        die("out of memory");
    for (;;) {
        size_t r = pk_wav_read(w, in, READ_FRAMES);
        size_t room = rs ? pk_resample_room(rs, r) : r;
        if (room > SIZE_MAX - got)
            die("%s: too many samples", path);
        size_t need = got + room;
        while (need > cap) {
            size_t next = cap <= SIZE_MAX / 2 ? cap * 2 : SIZE_MAX;
            if (next < need)
                next = need;
            if (next > SIZE_MAX / sizeof *x)
                die("%s: too many samples", path);
            float *grown = realloc(x, next * sizeof *x);
            if (!grown)
                die("out of memory");
            x = grown;
            cap = next;
        }
        if (rs)
            got += r ? pk_resample(rs, in, r, x + got) : pk_resample_flush(rs, x + got);
        else {
            memcpy(x + got, in, r * sizeof *x);
            got += r;
        }
        if (!r)
            break;
    }
    pk_resampler_free(rs);
    free(in);
    *n = got;
    return x;
}

/* A recording (pk_audio) from a WAV or AIFF file, read a stretch at a time
 * as the library asks for it: a seek and a read (pk_wav_seek), and at
 * another rate the window of input that stretch's outputs need
 * (pk_resampler_seek), so that each stretch has the bits the whole file
 * resampled gives it. stdin, or a pipe, which can't seek, has its samples
 * copied to a scratch file first (pk_wav_spool), on disk where pages can
 * leave memory, and is read whole only where no scratch file can be made. */
typedef struct {
    pk_wav *w;                  /* the file's, or the scratch file's */
    pk_resampler *rs;           /* at another rate */
    float *in, *out;            /* a read's input frames, and their outputs */
    FILE *scratch;              /* stdin's samples, or a pipe's */
    float *all;                 /* the same, whole, without a scratch file */
    int failed;                 /* a read failed */
    /* a pipe transcribed as it comes (growing_wait): its samples at the
     * model's rate so far, `count` of them in scratch, under lock */
    pk_lock *lock;
    int64_t count;
    int ended;
} file_audio;

static int file_read(void *arg, int64_t at, float *out, size_t count) {
    file_audio *f = arg;
    size_t got = 0, skip = 0;
    const uint64_t from = f->rs ? pk_resampler_seek(f->rs, (uint64_t)at, &skip) : (uint64_t)at;
    if (!pk_wav_seek(f->w, from)) {
        if (!f->rs)
            got = pk_wav_read(f->w, out, count);
        while (f->rs && got < count) {
            const size_t r = pk_wav_read(f->w, f->in, READ_FRAMES);
            const size_t made = r ? pk_resample(f->rs, f->in, r, f->out) : pk_resample_flush(f->rs, f->out);
            const size_t before = skip < made ? skip : made;
            const size_t take = made - before < count - got ? made - before : count - got;
            memcpy(out + got, f->out + before, take * sizeof *out);
            skip -= before;
            got += take;
            if (!r)
                break;
        }
    }
    if (got == count)
        return 0;
    f->failed = 1;
    return -1;
}

/* A pipe's samples as they come, for pk_asr_transcribe's recording still
 * being read: wait reads the pipe, through the resampler at another rate,
 * until `want` samples at the model's rate are in the scratch file or the
 * pipe has ended, and read gives back what is there. The lanes' threads
 * call wait while another reads, so both take the lock. */
static int64_t growing_wait(void *arg, int64_t want) {
    file_audio *f = arg;
    pk_lock_take(f->lock);
    while (f->count < want && !f->ended && !f->failed) {
        const size_t r = pk_wav_read(f->w, f->in, READ_FRAMES);
        const float *made = f->in;
        size_t n = r;
        if (f->rs) {
            n = r ? pk_resample(f->rs, f->in, r, f->out) : pk_resample_flush(f->rs, f->out);
            made = f->out;
        }
        if (n && (pk_os_seek(f->scratch, f->count * (int64_t)sizeof *made)
                  || fwrite(made, sizeof *made, n, f->scratch) != n))
            f->failed = 1;
        f->count += (int64_t)n;
        f->ended = !r;
    }
    const int64_t got = f->failed ? -1 : f->count;
    pk_lock_give(f->lock);
    return got;
}

static int growing_read(void *arg, int64_t at, float *out, size_t count) {
    file_audio *f = arg;
    pk_lock_take(f->lock);
    const int ok = at >= 0 && at + (int64_t)count <= f->count && !pk_os_seek(f->scratch, at * (int64_t)sizeof *out)
                   && fread(out, sizeof *out, count, f->scratch) == count;
    if (!ok)
        f->failed = 1;
    pk_lock_give(f->lock);
    return ok ? 0 : -1;
}

/* With `growing`, stdin or a pipe is not read here: its recording has no
 * length yet (n < 0) and is read as pk_asr_transcribe waits for it. */
static pk_audio open_audio(const char *path, int rate, const opts *o, file_audio *f, int growing) {
    char err[256];
    pk_wav_info info;
    memset(f, 0, sizeof *f);
    pk_wav *w = pk_wav_open(path, &info, err, sizeof err);
    if (!w)
        cannot_open(path, err);
    uint64_t frames;
    int seekable = !pk_wav_seekable(w, &frames);
    if (!seekable && growing && (f->scratch = pk_os_temp())) {
        f->w = w;
        if (info.rate != (uint32_t)rate && !(f->rs = pk_resampler_new(info.rate, (uint32_t)rate)))
            die("%s: cannot resample from %u Hz", path, (unsigned)info.rate);
        const size_t room = f->rs ? pk_resample_room(f->rs, READ_FRAMES) : 0, flush = f->rs ? pk_resample_room(f->rs, 0) : 0;
        const size_t most = room > flush ? room : flush;
        f->in = malloc(READ_FRAMES * sizeof *f->in);
        f->out = f->rs && most < SIZE_MAX / sizeof *f->out ? malloc(most * sizeof *f->out) : NULL;
        if (!f->in || (f->rs && !f->out) || !(f->lock = pk_lock_new()))
            die("out of memory");
        if (o->verbose)
            fprintf(stderr, "piquito-c: %s: %u Hz, %u channel%s, transcribed as it is read%s\n", path,
                    (unsigned)info.rate, (unsigned)info.channels, info.channels == 1 ? "" : "s",
                    f->rs ? ", resampled to 16 kHz" : "");
        return (pk_audio){ -1, growing_read, f, growing_wait };
    }
    if (!seekable && (f->scratch || (f->scratch = pk_os_temp()))) {
        if (pk_wav_spool(w, f->scratch, &frames))
            die("%s: its samples could not be copied to a scratch file: %s (TMPDIR names its folder)", path,
                strerror(errno));
        seekable = 1;
    }
    pk_audio x;
    if (!seekable) {
        size_t n;
        f->all = read_all(w, &info, path, rate, &n);
        x = pk_audio_floats(f->all, n);
        if (pk_wav_status(w, err, sizeof err))
            fprintf(stderr, "piquito-c: %s: %s\n", path, err);
        pk_wav_close(w);
    } else {
        if (pk_wav_status(w, err, sizeof err))  /* cut short, as a read to its end would find it */
            fprintf(stderr, "piquito-c: %s: %s\n", path, err);
        f->w = w;
        x = (pk_audio){ (int64_t)frames, file_read, f, NULL };
        if (info.rate != (uint32_t)rate) {
            if (!(f->rs = pk_resampler_new(info.rate, (uint32_t)rate)))
                die("%s: cannot resample from %u Hz", path, (unsigned)info.rate);
            const size_t room = pk_resample_room(f->rs, READ_FRAMES), flush = pk_resample_room(f->rs, 0);
            const size_t most = room > flush ? room : flush;
            f->in = malloc(READ_FRAMES * sizeof *f->in);
            f->out = most < SIZE_MAX / sizeof *f->out ? malloc(most * sizeof *f->out) : NULL;
            if (!f->in || !f->out)
                die("out of memory");
            x.n = (int64_t)pk_resample_total(f->rs, frames);
        }
    }
    if (o->verbose)
        fprintf(stderr, "piquito-c: %s: %u Hz, %u channel%s, %.1f s%s%s\n", path, (unsigned)info.rate,
                (unsigned)info.channels, info.channels == 1 ? "" : "s", (double)x.n / rate,
                info.rate != (uint32_t)rate ? ", resampled to 16 kHz" : "",
                f->scratch ? ", by way of a scratch file" : "");
    return x;
}

static void close_audio(file_audio *f) {
    pk_wav_close(f->w);
    if (f->scratch)
        fclose(f->scratch);
    pk_resampler_free(f->rs);
    free(f->in);
    free(f->out);
    free(f->all);
    pk_lock_free(f->lock);
}

/* A recording's -1 where its read failed: the file, not the memory */
static void read_failed(const file_audio *f, const char *path) {
    if (f->failed)
        die("%s: a read error in its samples", path);
}

/* The recording's chunks (pk_chunks): the whole of it when it fits and has
 * speech, else its speech cut at its silences, and what lies between that
 * is neither silent nor too short to hear. The VAD runs on a's threads, as
 * pk_asr_transcribe's does. */
/* --max-chunk's seconds, or the model's own chunk (pk_transcribe_defaults) */
static double max_chunk_of(const opts *o, const pk_model *m) {
    pk_transcribe_opts d;
    pk_transcribe_defaults(m, &d);
    return o->max_chunk > 0 ? o->max_chunk : d.max_chunk_s;
}

/* --language and --clean, as the library is asked them */
static pk_ask ask_of(const opts *o) {
    return (pk_ask){ language_unasked ? NULL : o->language, o->context,
                     o->clean ? PK_STYLE_CLEAN : PK_STYLE_DEFAULT };
}

/* What pk_asr_transcribe is asked for m: the model's own, less what the
 * options take away */
static void transcribe_opts_of(const opts *o, const pk_model *m, pk_transcribe_opts *to) {
    pk_transcribe_defaults(m, to);
    to->max_chunk_s = max_chunk_of(o, m);
    to->retry = to->retry && !o->no_retry;
    to->context = to->context && !o->no_context;
    to->ask = ask_of(o);
}

static pk_seg *chunks_of(pk_asr *a, const pk_model *m, const pk_audio *x, double max_chunk,
                         size_t *nchunks, double *vad_s) {
    const int rate = pk_model_rate(m);
    const size_t n = (size_t)x->n;
    const int64_t max_len = (int64_t)(max_chunk * rate);
    *vad_s = 0;
    *nchunks = 0;
    if (!n) {
        pk_seg *c = malloc(sizeof *c);
        if (!c)
            die("out of memory");
        return c;
    }
    double t0 = pk_os_now();
    /* segments no longer than a chunk less the padding Silero puts round them */
    pk_seg_params sp;
    pk_seg_defaults(&sp);
    sp.max_speech_s = max_chunk - 2 * sp.speech_pad_ms / 1000 - 0.1;
    const size_t cap = 2 * ((n + PK_VAD_SAMPLES - 1) / PK_VAD_SAMPLES) + 1;
    pk_seg *seg = malloc(cap * sizeof *seg);
    const long ns = seg ? pk_asr_speech(a, x, &sp, seg, cap) : -1;
    pk_seg *c = ns < 0 ? NULL : malloc((2 * (size_t)ns + 2 + n / (size_t)max_len) * sizeof *c);
    const long nc = c ? pk_chunks(x, seg, (size_t)ns, max_len, c) : -1;
    if (nc < 0)
        die("out of memory");
    *nchunks = (size_t)nc;
    free(seg);
    *vad_s = pk_os_now() - t0;
    return c;
}

/* --json's text, built in memory as a file is heard and written once the
 * file is done: the document opens with the file's language and speakers,
 * which only all of its words say */
typedef struct {
    char *s;
    size_t n, cap;
} sbuf;

static void sb_put(sbuf *b, const char *s, size_t n) {
    if (b->n + n + 1 > b->cap) {
        size_t cap = b->cap ? b->cap : 4096;
        while (cap < b->n + n + 1)
            cap *= 2;
        if (!(b->s = realloc(b->s, cap)))
            die("out of memory");
        b->cap = cap;
    }
    memcpy(b->s + b->n, s, n);
    b->n += n;
    b->s[b->n] = 0;
}

static void sb_printf(sbuf *b, const char *fmt, ...) {
    char small[256];
    va_list ap;
    va_start(ap, fmt);
    const int k = vsnprintf(small, sizeof small, fmt, ap);
    va_end(ap);
    if (k < 0)
        die("out of memory");
    if ((size_t)k < sizeof small) {
        sb_put(b, small, (size_t)k);
        return;
    }
    char *big = malloc((size_t)k + 1);
    if (!big)
        die("out of memory");
    va_start(ap, fmt);
    vsnprintf(big, (size_t)k + 1, fmt, ap);
    va_end(ap);
    sb_put(b, big, (size_t)k);
    free(big);
}

/* s as a JSON string, with the escapes serde_json writes, so that piquito-c
 * and the apps' format.rs write the same bytes */
static void sb_str(sbuf *b, const char *s) {
    sb_put(b, "\"", 1);
    for (const char *run = s;; s++) {
        const unsigned char ch = (unsigned char)*s;
        if (ch >= 0x20 && ch != '"' && ch != '\\')
            continue;
        sb_put(b, run, (size_t)(s - run));
        if (!ch)
            break;
        const char *e = ch == '"' ? "\\\"" : ch == '\\' ? "\\\\" : ch == '\n' ? "\\n" : ch == '\r' ? "\\r"
                      : ch == '\t' ? "\\t" : ch == '\b' ? "\\b" : ch == '\f' ? "\\f" : NULL;
        if (e)
            sb_put(b, e, 2);
        else
            sb_printf(b, "\\u%04x", ch);
        run = s + 1;
    }
    sb_put(b, "\"", 1);
}

/* A file's name as a JSON string. A name is bytes, and need not be UTF-8
 * where the system does not ask it to be: each run of bytes that is not
 * becomes U+FFFD, one for each maximal part of a sequence, as Rust's
 * to_string_lossy writes it for piquito-cli, so the document stays JSON. */
static void sb_name(sbuf *b, const char *name) {
    const unsigned char *s = (const unsigned char *)name;
    sbuf t = { 0 };
    sb_put(&t, "", 0);
    while (*s) {
        const unsigned char c = *s;
        /* the bytes after a lead, and the range its first of them must be in */
        const int more = c < 0x80 ? 0 : c >= 0xC2 && c <= 0xDF ? 1 : c >= 0xE0 && c <= 0xEF ? 2
                       : c >= 0xF0 && c <= 0xF4 ? 3 : -1;
        const unsigned char lo = c == 0xE0 ? 0xA0 : c == 0xF0 ? 0x90 : 0x80;
        const unsigned char hi = c == 0xED ? 0x9F : c == 0xF4 ? 0x8F : 0xBF;
        int k = 1;
        if (more > 0 && s[1] >= lo && s[1] <= hi)
            for (k = 2; k <= more && s[k] >= 0x80 && s[k] <= 0xBF; k++)
                ;
        if (more >= 0 && k == more + 1)
            sb_put(&t, (const char *)s, (size_t)k);
        else
            sb_put(&t, "\xEF\xBF\xBD", 3);
        s += k;
    }
    sb_str(b, t.s);
    free(t.s);
}

/* x seconds as the document writes a time: to the millisecond, in the
 * fewest digits that read back the same ("60", "0.5", "21.793"), as
 * format.rs's r3 writes one */
static void sb_time(sbuf *b, double x) {
    long long ms = llround(x * 1000);
    if (ms < 0) {
        sb_put(b, "-", 1);
        ms = -ms;
    }
    sb_printf(b, "%lld", ms / 1000);
    if (ms % 1000) {
        char d[8];
        int k = snprintf(d, sizeof d, ".%03d", (int)(ms % 1000));
        while (d[k - 1] == '0')
            k--;
        sb_put(b, d, (size_t)k);
    }
}

static void json_str(const char *s) {
    sbuf b = { 0 };
    sb_str(&b, s);
    fwrite(b.s, 1, b.n, stdout);
    free(b.s);
}

/* -v's part of the document, "run": the seconds the transcription took,
 * its VAD's with it, and with --speakers the diarizer's (diar_s, else
 * negative); with top, the run's as a whole: its audio, its speed and the
 * machine, what the -v line on stderr says. Without -v the document is the
 * same on every machine and every run, so that a transcript compares byte
 * for byte, as check-c compares test.wav's. */
static const char *gpu_status_str(pk_gpu_status s) {
    switch (s) {
    case PK_GPU_ACTIVE:   return "active";
    case PK_GPU_REJECTED: return "rejected";
    case PK_GPU_NONE:     return "none";
    default:              return "off";
    }
}

static void json_gpu(sbuf *b, const pk_gpu_info *gi) {
    sb_printf(b, ", \"gpu\": {\"status\": ");
    sb_str(b, gpu_status_str(gi->status));
    if (gi->api[0]) {
        sb_printf(b, ", \"api\": ");
        sb_str(b, gi->api);
    }
    if (gi->device[0]) {
        sb_printf(b, ", \"device\": ");
        sb_str(b, gi->device);
    }
    if (gi->driver[0]) {
        sb_printf(b, ", \"driver\": ");
        sb_str(b, gi->driver);
    }
    if (gi->tier[0]) {
        sb_printf(b, ", \"tier\": ");
        sb_str(b, gi->tier);
    }
    if (gi->reason[0]) {
        sb_printf(b, ", \"reason\": ");
        sb_str(b, gi->reason);
    }
    sb_printf(b, "}");
}

/* A model as a document names it: its name, which a newer file may carry
 * too, the digest of this file, and its family */
static void json_model(sbuf *b, const pk_model *m) {
    pk_model_caps c;
    pk_model_caps_get(m, &c);
    sb_printf(b, "{\"name\": ");
    sb_str(b, pk_model_name(m));
    sb_printf(b, ", \"id\": ");
    sb_str(b, c.id);
    sb_printf(b, ", \"family\": ");
    sb_str(b, c.family);
    sb_printf(b, "}");
}

/* What made a document, on lines of their own: the engine, on the one line
 * a release changes (tests/check-c.sh leaves it out of what it compares),
 * and the models, m a recognizer's and dm a diarizer's, either NULL */
static void json_made(sbuf *b, const pk_model *m, const pk_model *dm, const char *sep) {
    sb_printf(b, "\"engine\": {\"version\": ");
    sb_str(b, PIQUITO_VERSION);
    sb_printf(b, "}%s\"models\": {", sep);
    if (m) {
        sb_printf(b, "\"recognizer\": ");
        json_model(b, m);
    }
    if (dm) {
        sb_printf(b, "%s\"diarizer\": ", m ? ", " : "");
        json_model(b, dm);
    }
    sb_printf(b, "}");
}

/* Every option that shaped a transcript, as it was in force: null where
 * the model was left to itself */
static void json_asked(sbuf *b, const opts *o, const pk_model *m, int transcriber) {
    pk_transcribe_opts to;
    transcribe_opts_of(o, m, &to);
    sb_printf(b, "\"asked\": {\"language\": ");
    if (to.ask.language)
        sb_str(b, to.ask.language);
    else
        sb_printf(b, "null");
    sb_printf(b, ", \"style\": %s, \"context\": null, \"max_chunk\": ",
              to.ask.style == PK_STYLE_CLEAN ? "\"clean\"" : to.ask.style == PK_STYLE_VERBATIM ? "\"verbatim\"" : "null");
    sb_time(b, to.max_chunk_s);
    if (transcriber)                /* pk_asr_transcribe's, which --stream and bench do not use */
        sb_printf(b, ", \"retry\": %s, \"context_cut\": %s", to.retry ? "true" : "false", to.context ? "true" : "false");
    sb_printf(b, ", \"fast\": %s}", o->fast ? "true" : "false");
}

static void json_run(sbuf *b, const pk_asr *a, int top, double audio_s, double asr_s, double diar_s) {
    sb_printf(b, "{\"transcription\": %.3f", asr_s);
    if (diar_s >= 0)
        sb_printf(b, ", \"diarization\": %.3f", diar_s);
    if (top) {
        sb_printf(b, ", \"audio\": %.3f, \"speed\": %.1f, \"backend\": ", audio_s, asr_s > 0 ? audio_s / asr_s : 0.0);
        sb_str(b, pk_backend());
        sb_printf(b, ", \"compiler\": ");
        sb_str(b, pk_compiler());
        sb_printf(b, ", \"threads\": %d", pk_asr_threads(a));
        if (npu_name) {
            sb_printf(b, ", \"npu\": ");
            sb_str(b, npu_file);
        }
        pk_gpu_info gi;
        pk_asr_gpu(a, &gi);
        json_gpu(b, &gi);
    }
    sb_printf(b, "}");
}

/* What the held voices that took no number are called (pk_held_others;
 * docs/SHORT_SPEAKERS.md): one name for several voices, at their turns as
 * a speaker's is, "Other: ", in the text, the cues and WebVTT's <v>. */
#define OTHER "Other"

/* --json's "speakers": the heard speakers, numbered from 1, and after them
 * Other where a word was a held voice's that took no number: id 0, which
 * its sentences and cues carry as "speaker", and "other": true, so that a
 * reader tells it from a speaker by neither its name nor its place in the
 * list. [] where no one said a word. */
static void json_speakers(sbuf *b, int heard, int others) {
    sb_printf(b, ",\n  \"speakers\": [%s", heard || others ? "\n" : "]");
    for (int k = 1; k <= heard; k++)
        sb_printf(b, "%s    {\"id\": %d, \"name\": \"Speaker %d\"}", k > 1 ? ",\n" : "", k, k);
    if (others)
        sb_printf(b, "%s    {\"id\": 0, \"name\": \"" OTHER "\", \"other\": true}", heard ? ",\n" : "");
    if (heard || others)
        sb_printf(b, "\n  ]");
}

/* Subtitles: every word of the file with its time, gathered chunk by
 * chunk, then pk_captions' cues of them all at once (core/captions.c), as
 * SRT or WebVTT. The English rules apply when the model's languages are
 * English alone. */
typedef struct {
    pk_tword *w;
    int32_t *spk;                    /* each word's speaker, with --speakers */
    char *text;                      /* the words' texts, each with its NUL */
    size_t n, cap, len, tcap;
} capwords;

static void cap_add(capwords *c, const char *word, int64_t start, int64_t end, int32_t speaker, int glued) {
    size_t l = strlen(word) + 1;
    if (c->n == c->cap) {
        c->cap = c->cap ? 2 * c->cap : 1024;
        if (!(c->w = realloc(c->w, c->cap * sizeof *c->w)) || !(c->spk = realloc(c->spk, c->cap * sizeof *c->spk)))
            die("out of memory");
    }
    c->spk[c->n] = speaker;
    while (c->len + l > c->tcap)
        if (!(c->text = realloc(c->text, c->tcap = c->tcap ? 2 * c->tcap : 16384)))
            die("out of memory");
    memcpy(c->text + c->len, word, l);
    /* where the text is, until the buffer stops moving */
    c->w[c->n++] = (pk_tword){ (const char *)(uintptr_t)c->len, start, end, end, glued };
    c->len += l;
}

static void sub_time(int64_t ms, char sep) {
    printf("%02lld:%02lld:%02lld%c%03lld", (long long)(ms / 3600000), (long long)(ms / 60000 % 60),
           (long long)(ms / 1000 % 60), sep, (long long)(ms % 1000));
}

/* WebVTT reads & < > as markup, so a word's are written as text */
static void vtt_text(const char *t) {
    for (; *t; t++)
        fputs(*t == '&' ? "&amp;" : *t == '<' ? "&lt;" : *t == '>' ? "&gt;" : (char[]){ *t, 0 }, stdout);
}

/* the words' texts as pointers, the buffer done moving */
static void cap_texts(capwords *c) {
    for (size_t i = 0; i < c->n; i++)
        c->w[i].text = c->text + (uintptr_t)c->w[i].text;
}

/* A file's language: the English model's, or what all of its words say
 * (pk_language_guess), NULL when they say too little. The texts are pointers
 * (cap_texts). */
static const char *file_language(const pk_model *m, const capwords *c) {
    const char *langs = pk_model_meta(m, "languages");
    return langs && !strcmp(langs, "en") ? "en" : pk_language_guess(c->w, c->n);
}

/* The cues of c's words (pk_captions), their texts pointers (cap_texts)
 * and lang the words' own. With speakers, a change of speaker ends a cue,
 * and the first word of each turn carries "Speaker N: ", or "Other: " for
 * the held voices that took no number, so that the line counts the name. cap_free frees what this leaves. */
static long cues_of(capwords *c, const char *lang, int64_t media_end, int speakers, pk_cue **cue, char ***named) {
    *named = speakers ? calloc(c->n ? c->n : 1, sizeof **named) : NULL;
    if (speakers && !*named)
        die("out of memory");
    for (size_t i = 0; speakers && i < c->n; i++)
        if (!i || c->spk[i] != c->spk[i - 1]) {
            const size_t l = strlen(c->w[i].text) + 24;
            if (!((*named)[i] = malloc(l)))
                die("out of memory");
            if (c->spk[i] > 0)
                snprintf((*named)[i], l, "Speaker %d: %s", (int)c->spk[i], c->w[i].text);
            else                         /* 0: the held voices that took no number */
                snprintf((*named)[i], l, OTHER ": %s", c->w[i].text);
            c->w[i].text = (*named)[i];
        }
    if (!(*cue = malloc((c->n ? c->n : 1) * sizeof **cue)))
        die("out of memory");
    const long nc = pk_captions(c->w, c->n, speakers ? c->spk : NULL, lang, media_end, *cue);
    if (nc < 0)
        die("out of memory");
    return nc;
}

static void cap_free(capwords *c, pk_cue *cue, char **named) {
    for (size_t i = 0; named && i < c->n; i++)
        free(named[i]);
    free(named);
    free(cue);
    free(c->w);
    free(c->spk);
    free(c->text);
    *c = (capwords){ 0 };
}

/* The subtitles, as SRT or WebVTT; in WebVTT each cue's voice is named as
 * well, <v Speaker N>. lang NULL: the words' own, before any name. */
static void cap_print(capwords *c, int vtt, const char *lang, int64_t media_end, int speakers) {
    cap_texts(c);
    if (!lang)
        lang = pk_language_guess(c->w, c->n);
    pk_cue *cue;
    char **named;
    const long nc = cues_of(c, lang, media_end, speakers, &cue, &named);
    if (vtt)
        printf("WEBVTT\n\n");
    for (long k = 0; k < nc; k++) {
        printf("%ld\n", k + 1);
        sub_time(cue[k].start, vtt ? '.' : ',');
        printf(" --> ");
        sub_time(cue[k].end, vtt ? '.' : ',');
        putchar('\n');
        if (vtt && speakers && c->spk[cue[k].first] > 0)
            printf("<v Speaker %d>", (int)c->spk[cue[k].first]);
        else if (vtt && speakers)
            printf("<v " OTHER ">");
        for (int32_t i = cue[k].first; i < cue[k].first + cue[k].n; i++) {
            if (i > cue[k].first && i == cue[k].line2)
                putchar('\n');
            else if (i > cue[k].first && !c->w[i].glued)
                putchar(' ');
            if (vtt)
                vtt_text(c->w[i].text);
            else
                fputs(c->w[i].text, stdout);
        }
        printf("%s\n\n", cue[k].flags & PK_CUE_PAUSE ? "\xE2\x80\xA6" : "");
    }
    cap_free(c, cue, named);
}

/* The same cues as the document's "captions": their times, their speaker
 * with speakers, and their lines, the SRT's */
static void json_captions(sbuf *b, capwords *c, const char *lang, int64_t media_end, int speakers) {
    pk_cue *cue;
    char **named;
    const long nc = cues_of(c, lang, media_end, speakers, &cue, &named);
    sbuf line = { 0 };
    for (long k = 0; k < nc; k++) {
        sb_printf(b, "%s    {\"start\": ", k ? ",\n" : "");
        sb_time(b, (double)cue[k].start / 1000);
        sb_printf(b, ", \"end\": ");
        sb_time(b, (double)cue[k].end / 1000);
        if (speakers)                    /* 0: Other's (json_speakers) */
            sb_printf(b, ", \"speaker\": %d", (int)c->spk[cue[k].first]);
        sb_printf(b, ", \"lines\": [");
        line.n = 0;
        sb_put(&line, "", 0);
        for (int32_t i = cue[k].first; i < cue[k].first + cue[k].n; i++) {
            if (i > cue[k].first && i == cue[k].line2) {
                sb_str(b, line.s);
                sb_printf(b, ", ");
                line.n = 0;
                line.s[0] = 0;
            } else if (i > cue[k].first && !c->w[i].glued)
                sb_put(&line, " ", 1);
            sb_put(&line, c->w[i].text, strlen(c->w[i].text));
        }
        if (cue[k].flags & PK_CUE_PAUSE)
            sb_put(&line, "\xE2\x80\xA6", 3);
        sb_str(b, line.s);
        sb_printf(b, "]}");
    }
    free(line.s);
    cap_free(c, cue, named);
}

/* Whether s[0, n) is whole characters of UTF-8, as a piece of text is and
 * a byte piece of a character's later bytes is not */
static int utf8_whole(const char *s, size_t n) {
    for (size_t i = 0; i < n;) {
        const unsigned char c = (unsigned char)s[i];
        const size_t k = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : (c & 0xF8) == 0xF0 ? 4 : 0;
        if (!k || k > n - i)
            return 0;
        for (size_t j = 1; j < k; j++)
            if (((unsigned char)s[i + j] & 0xC0) != 0x80)
                return 0;
        i += k;
    }
    return 1;
}

/* A word waiting for its sentence: its text (where in chunk_out.wtext),
 * its times in ms of the recording as pk_twords gives them, which
 * pk_sentences reads; where --json and the subtitles end it (word_ends);
 * its speaker; and whether no space goes before it (pk_tword's glued). */
typedef struct {
    size_t text;
    int64_t start, end, said, wend;
    int32_t spk;
    int glue;
} tailword;

/* A chunk, kept for --json's "chunks": its stretch in samples, its words
 * counted in the file, the stretches of it heard again, and its tokens */
typedef struct {
    int64_t start, end;
    size_t first, n;
    int retried;
    pk_tok *toks;
    long ntok;
} json_chunk;

/* A file's chunks as each comes out of the transcriber (pk_asr_run_chunks'
 * fn): what printing one needs, and the seconds the printing took, which
 * the transcription's time leaves out. */
typedef struct {
    const opts *o;
    const pk_model *m;
    int many, rate;
    double printing;
    char *text;
    size_t cap;
    capwords words;
    /* a sentence a line: the words in none yet and their texts, and the
     * words' language once they say it */
    tailword *tail;
    size_t ntail, tailcap;
    char *wtext;
    size_t wlen, wcap;
    const char *lang;
    /* --speakers: the diarizer's rows of the file */
    const pk_model *dm;
    const float *dp;
    size_t drows;
    pk_held dheld;                   /* what pk_diar_run_held held: for pk_held_others */
    int32_t num[PK_MAX_SPK];         /* each diarizer column's speaker, 0 until it says a word */
    int heard;                       /* speakers numbered so far */
    int others;                      /* a word was Other's (0): a held voice's that took no number */
    int32_t said;                    /* the speaker of the last sentence printed, 0 before the first */
    int lines;                       /* sentences printed */
    /* --json: the sentences so far, as the document has them; the
     * chunks; and the file's words so far */
    sbuf segs;
    size_t nsegs;
    json_chunk *chunks;
    size_t nchunks, chunkcap, nwords;
    pk_seg *speech;                  /* Silero's segments so far, each once: for the marks */
    size_t nspeech, speechcap;
} chunk_out;

/* The language of the words so far (pk_language_guess), their texts where the
 * buffer is now, for a file still being heard */
static const char *words_language(const capwords *c) {
    pk_tword *w = malloc((c->n ? c->n : 1) * sizeof *w);
    if (!w)
        die("out of memory");
    for (size_t i = 0; i < c->n; i++)
        w[i] = (pk_tword){ c->text + (uintptr_t)c->w[i].text, 0, 0, 0, 0 };
    const char *lang = pk_language_guess(w, c->n);
    free(w);
    return lang;
}

/* A sample of the recording in ms, a half rounded up: pk_twords' */
static int64_t ms_of(int64_t sample, int rate) {
    return (sample * 1000 + rate / 2) / rate;
}

/* Tail words [first, first + n) as one text in p->text, a space between
 * two but where the second's chunk had none: its length */
static size_t tail_text(chunk_out *p, size_t first, size_t n) {
    size_t len = 0;
    for (size_t k = first; k < first + n; k++) {
        const char *w = p->wtext + p->tail[k].text;
        const size_t l = strlen(w);
        while (len + l + 2 > p->cap)
            if (!(p->text = realloc(p->text, p->cap *= 2)))
                die("out of memory");
        if (len && l && !p->tail[k].glue)
            p->text[len++] = ' ';
        memcpy(p->text + len, w, l);
        len += l;
    }
    p->text[len] = 0;
    return len;
}

/* Tail words [first, first + n), a sentence, as one of --json's
 * "segments": its times, its speaker with --speakers (who), its text and
 * its words, as format.rs writes a segment */
static void json_segment(chunk_out *p, size_t first, size_t n, int32_t who) {
    const tailword *w = p->tail + first;
    tail_text(p, first, n);
    sbuf *b = &p->segs;
    sb_printf(b, "%s    {\"start\": ", p->nsegs++ ? ",\n" : "");
    sb_time(b, n ? (double)w[0].start / 1000 : 0);
    sb_printf(b, ", \"end\": ");
    sb_time(b, n ? (double)w[n - 1].wend / 1000 : 0);
    if (p->dm)                         /* 0: Other's (json_speakers) */
        sb_printf(b, ", \"speaker\": %d", (int)who);
    sb_printf(b, ", \"text\": ");
    sb_str(b, p->text);
    sb_printf(b, ", \"words\": [\n");
    for (size_t k = 0; k < n; k++) {
        sb_printf(b, "%s      {\"word\": ", k ? ",\n" : "");
        sb_str(b, p->wtext + w[k].text);
        sb_printf(b, ", \"start\": ");
        sb_time(b, (double)w[k].start / 1000);
        sb_printf(b, ", \"end\": ");
        sb_time(b, (double)w[k].wend / 1000);
        sb_printf(b, "}");
    }
    sb_printf(b, "\n    ]}");
}

/* A file's sentences, a line each, as its chunks come: the words in none
 * yet, then the chunk's (tw, pk_twords' of it, with where each ends for
 * --json, wend). A sentence that runs on into the next chunk waits for it,
 * and the last chunk ends the last one. With --speakers (spk, each of the
 * chunk's words' speakers), a change of speaker ends a sentence too, and
 * each turn starts "Speaker N: " (or "Other: ", a held voice's that took
 * no number) after a blank line; with several files, the sentences on the
 * file's line; with --json, each the document's segment. */
static void print_sentences(chunk_out *p, const pk_chunk_out *ch, const pk_tword *tw, const int32_t *spk,
                            const int64_t *wend) {
    const int json = p->o->json;
    const pk_heard *h = &ch->heard;
    const size_t nw = (size_t)h->n_words;
    if (p->ntail + nw > p->tailcap) {
        while (p->ntail + nw > p->tailcap)
            p->tailcap = p->tailcap ? 2 * p->tailcap : 1024;
        if (!(p->tail = realloc(p->tail, p->tailcap * sizeof *p->tail)))
            die("out of memory");
    }
    for (size_t k = 0; k < nw; k++) {
        const pk_word *w = &h->words[k];
        const size_t l = (size_t)w->len + 1;
        while (p->wlen + l > p->wcap)
            if (!(p->wtext = realloc(p->wtext, p->wcap = p->wcap ? 2 * p->wcap : 4096)))
                die("out of memory");
        memcpy(p->wtext + p->wlen, tw[k].text, l);
        p->tail[p->ntail++] = (tailword){ p->wlen, tw[k].start, tw[k].end, tw[k].said, wend ? wend[k] : tw[k].end,
                                          spk ? spk[k] : 0, tw[k].glued };
        p->wlen += l;
    }
    if (!p->lang && nw) {           /* the multilingual model's, until its words say */
        if (!json)                  /* --json's words are there already, with their times */
            for (size_t k = 0; k < nw; k++)
                cap_add(&p->words, tw[k].text, 0, 0, 0, tw[k].glued);
        p->lang = words_language(&p->words);
    }
    const size_t n = p->ntail ? p->ntail : 1;
    pk_sentence *s = malloc(n * sizeof *s);
    pk_tword *all = malloc(n * sizeof *all);
    int32_t *who = malloc(n * sizeof *who);
    if (!s || !all || !who)
        die("out of memory");
    for (size_t k = 0; k < p->ntail; k++) {
        all[k] = (pk_tword){ p->wtext + p->tail[k].text, p->tail[k].start, p->tail[k].end, p->tail[k].said,
                             p->tail[k].glue };
        who[k] = p->tail[k].spk;
    }
    long ns = pk_sentences(all, p->ntail, spk ? who : NULL, p->lang, ch->i + 1 == ch->n, s);
    if (ns < 0)
        die("out of memory");
    for (long k = 0; k < ns; k++) {
        if (json) {
            json_segment(p, (size_t)s[k].first, (size_t)s[k].n, spk ? who[s[k].first] : 0);
            continue;
        }
        if (!tail_text(p, (size_t)s[k].first, (size_t)s[k].n))
            continue;
        if (spk) {
            const int32_t w = who[s[k].first];
            if (w != p->said && w > 0)
                printf("%sSpeaker %d: ", p->lines ? p->many ? " " : "\n" : "", (int)w);
            else if (w != p->said)          /* the held voices that took no number: a turn of their own */
                printf("%s" OTHER ": ", p->lines ? p->many ? " " : "\n" : "");
            else if (p->many)
                putchar(' ');
            p->said = w;
        }
        fputs(p->text, stdout);
        if (!p->many)
            putchar('\n');
        p->lines++;
    }
    if (ns > 0) {
        /* the words left, and their texts, moved down */
        const size_t used = (size_t)(s[ns - 1].first + s[ns - 1].n);
        const size_t from = used < p->ntail ? p->tail[used].text : p->wlen;
        memmove(p->wtext, p->wtext + from, p->wlen - from);
        p->wlen -= from;
        memmove(p->tail, p->tail + used, (p->ntail - used) * sizeof *p->tail);
        p->ntail -= used;
        for (size_t k = 0; k < p->ntail; k++)
            p->tail[k].text -= from;
    }
    free(s);
    free(all);
    free(who);
}

/* With --speakers, each of a chunk's words' speakers (pk_speakers): the
 * speakers numbered from 1 in the order they first say a word */
static void chunk_speakers(chunk_out *p, const pk_chunk_out *ch, int32_t *spk) {
    const pk_heard *h = &ch->heard;
    const size_t nw = (size_t)h->n_words;
    if (!nw)
        return;
    pk_seg *at = malloc(nw * sizeof *at);
    if (!at)
        die("out of memory");
    for (size_t k = 0; k < nw; k++)
        at[k] = (pk_seg){ ch->at.start + h->words[k].start, ch->at.start + h->words[k].end };
    pk_speakers(p->dm, p->dp, p->drows, at, nw, spk);
    pk_held_others(&p->dheld, at, nw, spk);
    free(at);
    for (size_t k = 0; k < nw; k++) {
        if (spk[k] < 0) {                /* a held voice that took no number: 0, Other's */
            spk[k] = 0;
            p->others = 1;
            continue;
        }
        if (!p->num[spk[k]])
            p->num[spk[k]] = ++p->heard;
        spk[k] = p->num[spk[k]];
    }
}

/* Where each of a chunk's words ends, in ms, for --json and the
 * subtitles: at its last token's end, but no later than the chunk's, the
 * audio it was heard in, nor than the next word's start, and no earlier
 * than its own. A token's length is the model's guess, and a chunk's last
 * word often runs past the chunk with it (in 67 of a 37-minute podcast's
 * 89 chunks, 2026-11-16), at a seam into the next chunk's first word. A
 * word's start, where the model wrote it, is kept; so are the tokens' own
 * times under "chunks". */
static void word_ends(const chunk_out *p, const pk_chunk_out *ch, int64_t *end) {
    const pk_word *w = ch->heard.words;
    const size_t nw = (size_t)ch->heard.n_words;
    const int64_t stop = ch->at.end - ch->at.start;
    for (size_t k = 0; k < nw; k++) {
        int64_t e = w[k].end;
        if (e > stop)
            e = stop;
        if (k + 1 < nw && e > w[k + 1].start)
            e = w[k + 1].start;
        end[k] = ms_of(ch->at.start + (e > w[k].start ? e : w[k].start), p->rate);
    }
}

/* A chunk for --json's "chunks", its tokens copied: the transcriber's are
 * its own again once the chunk is printed */
static void keep_chunk(chunk_out *p, const pk_chunk_out *ch) {
    const long nt = ch->heard.n_toks;
    const size_t nw = (size_t)ch->heard.n_words;
    if (p->nchunks == p->chunkcap
        && !(p->chunks = realloc(p->chunks, (p->chunkcap = p->chunkcap ? 2 * p->chunkcap : 64) * sizeof *p->chunks)))
        die("out of memory");
    json_chunk *c = &p->chunks[p->nchunks++];
    *c = (json_chunk){ ch->at.start, ch->at.end, p->nwords, nw, ch->retried, NULL, nt };
    if (nt) {
        if (!(c->toks = malloc((size_t)nt * sizeof *c->toks)))
            die("out of memory");
        memcpy(c->toks, ch->heard.toks, (size_t)nt * sizeof *c->toks);
    }
    p->nwords += nw;
    for (size_t i = 0; i < ch->n_speech; i++) {   /* a segment that meets two chunks comes with both */
        const pk_seg sg = ch->speech[i];
        if (p->nspeech && sg.start < p->speech[p->nspeech - 1].end)
            continue;
        if (p->nspeech == p->speechcap
            && !(p->speech = realloc(p->speech, (p->speechcap = p->speechcap ? 2 * p->speechcap : 256) * sizeof *p->speech)))
            die("out of memory");
        p->speech[p->nspeech++] = sg;
    }
}

/* One chunk, printed as -o asks (pk_asr_transcribe's fn) */
static int print_chunk(void *arg, const pk_chunk_out *ch) {
    chunk_out *p = arg;
    const pk_heard *h = &ch->heard;
    const opts *o = p->o;
    const double t0 = pk_os_now();
    const size_t nw = (size_t)h->n_words, room = nw ? nw : 1;
    if (p->many && !o->json && !o->subs && !p->dm) {
        printf("%s%s", ch->i && h->text_len ? " " : "", h->text);
        fflush(stdout);
        p->printing += pk_os_now() - t0;
        return 0;
    }
    /* the words in the recording's time, each one's speaker, and where
     * each ends */
    pk_tword *tw = malloc(room * sizeof *tw);
    char *texts = malloc(h->text_len + room);
    int32_t *spk = malloc(room * sizeof *spk);
    int64_t *wend = malloc(room * sizeof *wend);
    if (!tw || !texts || !spk || !wend)
        die("out of memory");
    pk_twords(h, ch->at.start, p->rate, texts, h->text_len + room, tw);
    if (p->dm)
        chunk_speakers(p, ch, spk);
    if (o->json || o->subs) {
        /* the words, with their times and speakers, for the captions at the
         * file's end, and --json's language */
        word_ends(p, ch, wend);
        for (size_t k = 0; k < nw; k++)
            cap_add(&p->words, tw[k].text, tw[k].start, wend[k], p->dm ? spk[k] : 0, tw[k].glued);
        if (o->json) {
            keep_chunk(p, ch);
            print_sentences(p, ch, tw, p->dm ? spk : NULL, wend);
        }
    } else {
        print_sentences(p, ch, tw, p->dm ? spk : NULL, NULL);
    }
    free(tw);
    free(texts);
    free(spk);
    free(wend);
    fflush(stdout);
    p->printing += pk_os_now() - t0;
    return 0;
}

/* The chunks of a recording transcribed while it was still being read
 * (pk_audio's wait): a chunk may come twice, the second time, at the
 * recording's end, with the words its retries gave, so each is kept as it
 * last came and all are printed in order once the recording is done. */
typedef struct {
    pk_chunk_out *c;            /* its tokens a copy */
    size_t n, cap;
} late_chunks;

static int keep_late(void *arg, const pk_chunk_out *ch) {
    late_chunks *l = arg;
    if (ch->i >= l->cap) {
        size_t cap = l->cap ? l->cap : 64;
        while (cap <= ch->i)
            cap *= 2;
        if (!(l->c = realloc(l->c, cap * sizeof *l->c)))
            die("out of memory");
        memset(l->c + l->cap, 0, (cap - l->cap) * sizeof *l->c);
        l->cap = cap;
    }
    /* what was heard, copied into one block: its text, words, tokens and
     * the speech that meets it, all of which pk_asr_transcribe frees or
     * writes over before print_late */
    const pk_heard *h = &ch->heard;
    const size_t nw = (size_t)h->n_words, nt = (size_t)h->n_toks, ns = ch->n_speech;
    const size_t tb = (h->text_len + 8) & ~(size_t)7;
    const size_t wb = ((nw + 1) * sizeof(pk_word) + 7) & ~(size_t)7, kb = ((nt + 1) * sizeof(pk_tok) + 7) & ~(size_t)7;
    char *blk = malloc(tb + wb + kb + (ns + 1) * sizeof(pk_seg));
    if (!blk)
        die("out of memory");
    pk_word *w = (pk_word *)(void *)(blk + tb);
    pk_tok *t = (pk_tok *)(void *)(blk + tb + wb);
    pk_seg *sp = (pk_seg *)(void *)(blk + tb + wb + kb);
    memcpy(blk, h->text, h->text_len + 1);
    if (nw)
        memcpy(w, h->words, nw * sizeof *w);
    if (nt)
        memcpy(t, h->toks, nt * sizeof *t);
    if (ns)
        memcpy(sp, ch->speech, ns * sizeof *sp);
    free((void *)(uintptr_t)l->c[ch->i].heard.text);
    l->c[ch->i] = *ch;
    l->c[ch->i].heard.text = blk;
    l->c[ch->i].heard.words = w;
    l->c[ch->i].heard.toks = t;
    l->c[ch->i].speech = ns ? sp : NULL;
    l->n = ch->i + 1 > l->n ? ch->i + 1 : l->n;
    return 0;
}

static void print_late(late_chunks *l, void *out) {
    int64_t done = 0, total = 0;
    for (size_t i = 0; i < l->n; i++)
        total += l->c[i].at.end - l->c[i].at.start;
    for (size_t i = 0; i < l->n; i++) {
        pk_chunk_out *c = &l->c[i];
        c->n = l->n;
        c->done = done += c->at.end - c->at.start;
        c->total = total;
        c->provisional = 0;
        print_chunk(out, c);
        free((void *)(uintptr_t)c->heard.text);
    }
    free(l->c);
}

/* A diarizer's rows, kept as pk_diar_run hands them over; with the hold,
 * what it held */
typedef struct {
    float *p;
    size_t n, cap, S;
    pk_held held;
} rows_buf;

static int keep_rows(void *arg, int64_t row, size_t n, const float *p) {
    rows_buf *b = arg;
    (void)row;                       /* they come in order, each once */
    if (b->n + n > b->cap) {
        size_t cap = b->cap ? b->cap : 4096;
        while (cap < b->n + n)
            cap *= 2;
        float *q = realloc(b->p, cap * b->S * sizeof *q);
        if (!q)
            return 1;
        b->p = q;
        b->cap = cap;
    }
    memcpy(b->p + b->n * b->S, p, n * b->S * sizeof *p);
    b->n += n;
    return 0;
}

/* A recording through the diarizer a stretch at a time (pk_diar_feed, whose
 * rows are the same whatever the pieces' sizes), so that only a stretch of
 * it is held, 4 s: its rows to fn, and the seconds it took, the reading
 * with it. f is the file x reads, or NULL for samples in memory. */
#define HEAR_SAMPLES 64000
static double hear(pk_diar *dz, const pk_audio *x, const file_audio *f, const char *path, pk_diar_fn fn,
                   void *arg) {
    float *piece = malloc(HEAR_SAMPLES * sizeof *piece);
    if (!piece)
        die("out of memory");
    const double t0 = pk_os_now();
    pk_diar_reset(dz);
    int rc = 0;
    for (int64_t at = 0; at < x->n && !rc;) {
        const size_t n = x->n - at < HEAR_SAMPLES ? (size_t)(x->n - at) : HEAR_SAMPLES;
        if (x->read(x->arg, at, piece, n)) {
            if (f)
                read_failed(f, path);
            die("%s: a read error in its samples", path);
        }
        rc = pk_diar_feed(dz, piece, n, fn, arg);
        at += (int64_t)n;
    }
    if (!rc)
        rc = pk_diar_finish(dz, fn, arg);
    if (rc)                          /* fn stopped it (keep_rows, for want of memory), or the diarizer */
        die(rc > 0 ? "out of memory" : "%s: the diarizer could not take its samples", path);
    free(piece);
    return pk_os_now() - t0;
}

/* The same, its rows kept; with `hold`, the rows of pk_diar_run_held,
 * which keeps voices heard for under a minute out of the speakers' numbers
 * and reads the recording again where it goes back */
static double diarize(pk_diar *dz, const pk_model *dm, const pk_audio *x, const file_audio *f, const char *path,
                      rows_buf *rb, int hold) {
    *rb = (rows_buf){ NULL, 0, 0, (size_t)pk_model_speakers(dm), { 0 } };
    if (!hold)
        return hear(dz, x, f, path, keep_rows, rb);
    const double t0 = pk_os_now();
    pk_held h;
    if (pk_diar_run_held(dz, dm, x, &h)) {
        if (f)
            read_failed(f, path);
        die("%s: out of memory, or a read error in its samples", path);
    }
    rb->p = h.p;
    rb->n = rb->cap = h.rows;
    h.p = NULL;
    rb->held = h;
    return pk_os_now() - t0;
}

/* A path's file name, as piquito-cli (Rust's file_name) names a file: what
 * follows its last separator, and on Windows a drive's letter and colon
 * are part of the path too ("C:talk.wav" is talk.wav) */
static const char *base_name(const char *path) {
    const char *b = path;
#ifdef _WIN32
    if (((path[0] | 0x20) >= 'a' && (path[0] | 0x20) <= 'z') && path[1] == ':')
        b = path + 2;
#endif
    for (const char *s = b; *s; s++)
#ifdef _WIN32
        if (*s == '/' || *s == '\\')
#else
        if (*s == '/')
#endif
            b = s + 1;
    return b;
}

/* "marks": the passages where the model likely failed (pk_marks), each
 * its start and end, which signs found it, and the seconds of speech in
 * it that no word was written for */
static void json_marks(sbuf *b, const chunk_out *p, const capwords *c, const char *lang) {
    long n = pk_marks(c->w, c->n, p->speech, p->nspeech, p->rate, lang, NULL, 0);
    pk_mark *mk = n > 0 ? malloc((size_t)n * sizeof *mk) : NULL;
    if (n > 0 && !mk)
        die("out of memory");
    n = n > 0 ? pk_marks(c->w, c->n, p->speech, p->nspeech, p->rate, lang, mk, (size_t)n) : 0;
    sb_printf(b, ",\n  \"marks\": [");
    for (long i = 0; i < n; i++) {
        sb_printf(b, "%s\n    {\"start\": ", i ? "," : "");
        sb_time(b, mk[i].start / 1000.0);
        sb_printf(b, ", \"end\": ");
        sb_time(b, mk[i].end / 1000.0);
        sb_printf(b, ", \"kinds\": [");
        const char *sep = "";
        static const char *const KIND[] = { "gap", "sparse", "loop" };
        for (int k = 0; k < 3; k++)
            if (mk[i].kinds & 1 << k)
                sb_printf(b, "%s\"%s\"", sep, KIND[k]), sep = ", ";
        sb_printf(b, "], \"unheard\": ");
        sb_time(b, mk[i].unheard / 1000.0);
        sb_printf(b, "}");
    }
    sb_printf(b, "%s]", n ? "\n  " : "");
    free(mk);
}

/* A file's transcript as one document, piquito/1 (docs/API-1.0.md; the
 * apps' format.rs writes the same), with what piquito-c
 * adds: each chunk's tokens, and "run" with -v. In it: the engine and the
 * models that made it, each with its file's digest; the file's name and
 * length; what was asked; the language, the one asked for or the words'
 * own, null when they say too little; how fine the times are; with --speakers the diarizer and the speakers
 * heard, numbered from 1 in the order they first speak; the sentences, a
 * speaker's each; the subtitles' cues, each with its lines as the SRT has
 * them; and the chunks the recording was cut into at its pauses, each
 * with its words, counted from the file's first. The words go. */
static void json_doc(const opts *o, chunk_out *p, const pk_asr *a, const char *path, double duration,
                     int64_t media_end, double asr_s, double diar_s, int many) {
    sbuf b = { 0 };
    capwords *c = &p->words;
    cap_texts(c);
    const char *lang = o->language ? o->language : file_language(p->m, c);
    pk_model_caps mc;
    pk_model_caps_get(p->m, &mc);
    sb_printf(&b, "{\n  \"format\": \"piquito/1\",\n  ");
    json_made(&b, p->m, p->dm, ",\n  ");
    sb_printf(&b, ",\n  \"file\": ");
    sb_name(&b, base_name(path));
    sb_printf(&b, ",\n  \"duration\": ");
    sb_time(&b, duration);
    sb_printf(&b, ",\n  ");
    json_asked(&b, o, p->m, 1);
    sb_printf(&b, ",\n  \"language\": ");
    if (lang)
        sb_str(&b, lang);
    else
        sb_printf(&b, "null");
    /* what every time is a multiple of, and whose they are: the
     * recognizer's own, or an aligner's (g_aligner) */
    sb_printf(&b, ",\n  \"times\": {\"step\": ");
    sb_time(&b, mc.time_step_s);
    sb_printf(&b, ", \"from\": %s}", mc.word_times == 1 ? "\"recognizer\"" : mc.word_times == 2 && g_aligner ? "\"aligner\"" : "null");
    if (p->dm)                       /* a diarizer ran: its speakers, none where no one said a word */
        json_speakers(&b, p->heard, p->others);
    /* a list of nothing is [] */
    sbuf caps = { 0 }, marks = { 0 };
    json_marks(&marks, p, c, lang);  /* before the captions, which take the words */
    json_captions(&caps, c, lang, media_end, p->dm != NULL);
    sb_printf(&b, ",\n  \"segments\": [");
    if (p->segs.n) {
        sb_put(&b, "\n", 1);
        sb_put(&b, p->segs.s, p->segs.n);
        sb_put(&b, "\n  ", 3);
    }
    sb_printf(&b, "],\n  \"captions\": [");
    if (caps.n) {
        sb_put(&b, "\n", 1);
        sb_put(&b, caps.s, caps.n);
        sb_put(&b, "\n  ", 3);
    }
    sb_printf(&b, "]");
    free(caps.s);
    sb_put(&b, marks.s, marks.n);
    free(marks.s);
    if (p->nchunks)
        sb_printf(&b, ",\n  \"chunks\": [\n");
    for (size_t k = 0; k < p->nchunks; k++) {
        const json_chunk *ck = &p->chunks[k];
        const double start = (double)ck->start / p->rate, end = (double)ck->end / p->rate;
        sb_printf(&b, "%s    {\"start\": ", k ? ",\n" : "");
        sb_time(&b, start);
        sb_printf(&b, ", \"end\": ");
        sb_time(&b, end);
        sb_printf(&b, ", \"gap\": ");      /* the silence to the next */
        if (k + 1 < p->nchunks)
            sb_time(&b, (double)p->chunks[k + 1].start / p->rate - end);
        else
            sb_printf(&b, "null");
        sb_printf(&b, ", \"first_word\": %zu, \"words\": %zu", ck->first, ck->n);
        if (ck->retried)                 /* stretches heard again (pk_asr_transcribe) */
            sb_printf(&b, ", \"retried\": %d", ck->retried);
        sb_printf(&b, ", \"tokens\": [");
        for (long t = 0; t < ck->ntok; t++) {
            const pk_tok *tk = &ck->toks[t];
            size_t pl;
            const char *piece = pk_piece(p->m, tk->id, &pl);
            char buf[256];
            snprintf(buf, sizeof buf, "%.*s", (int)(pl < 255 ? pl : 255), piece);
            /* a piece that is no text alone, a byte of a character, in hex */
            const int text = utf8_whole(piece, pl);
            if (!text)
                for (size_t k = 0; k < pl && k < 127; k++)
                    snprintf(buf + 2 * k, 3, "%02x", (unsigned char)piece[k]);
            sb_printf(&b, "%s{\"id\": %d, \"%s\": ", t ? ", " : "", tk->id, text ? "piece" : "bytes");
            sb_str(&b, buf);
            sb_printf(&b, ", \"start\": ");
            sb_time(&b, (double)ms_of(ck->start + tk->start, p->rate) / 1000);
            sb_printf(&b, ", \"end\": ");
            sb_time(&b, (double)ms_of(ck->start + tk->end, p->rate) / 1000);
            sb_printf(&b, "}");
        }
        sb_printf(&b, "]}");
    }
    if (p->nchunks)
        sb_printf(&b, "\n  ]");
    if (o->verbose) {
        sb_printf(&b, ",\n  \"run\": ");
        json_run(&b, a, !many, duration, asr_s, diar_s);
    }
    sb_printf(&b, "\n}");
    fwrite(b.s, 1, b.n, stdout);
    free(b.s);
}

/* One file through the transcriber: its chunks, printed as -o asks, by
 * default a sentence a line. With several files a line each, the file's
 * name, a tab and its chunks' text. With --speakers (dm), the diarizer
 * hears the file first, a stretch at a time as the transcriber then reads
 * it, and each word goes to a speaker. --json writes the file's document
 * once the file is done, after those before it (*written). A file with no
 * samples is no recording: it is said, nothing is written for it, and 0
 * comes back, as piquito-cli and the apps refuse one. */
static int transcribe_file(const opts *o, const char *path, pk_model *m, pk_asr *a,
                           const pk_model *dm, int many, double *audio_s, double *asr_total,
                           double *diar_total, int *written) {
    const int rate = pk_model_rate(m);
    file_audio f;
    /* a pipe is transcribed as it comes; with a diarizer, which hears the
     * recording first, it is copied to a scratch file whole as before */
    opening.asr = a;
    const pk_audio x = open_audio(path, rate, o, &f, !dm);
    opening.asr = NULL;
    const int growing = x.n < 0;
    size_t n = growing ? 0 : (size_t)x.n;
    if (!n && !growing) {
        fprintf(stderr, "piquito-c: %s: no audio in it\n", path);
        close_audio(&f);
        return 0;
    }
    const char *langs = pk_model_meta(m, "languages");
    chunk_out out = { .o = o, .m = m, .many = many, .rate = rate,
                      .text = malloc(1 << 16), .cap = 1 << 16, .lang = o->language ? o->language : langs && !strcmp(langs, "en") ? "en" : NULL };
    if (!out.text)
        die("out of memory");
    rows_buf rb = { 0 };
    double diar_s = 0;
    if (dm) {    /* freed before the recognizer runs: 34 MB at -t 4 (x86-64) */
        opening.asr = a;
        pk_diar *dz = diar_new(o, dm);
        opening.asr = NULL;
        diar_s = diarize(dz, dm, &x, &f, path, &rb, !o->no_hold);
        pk_gpu_info dgi;
        gpu_held(o, pk_diar_gpu(dz, &dgi), &dgi);
        pk_diar_free(dz);
        *diar_total += diar_s;
        out.dm = dm;
        out.dp = rb.p;
        out.drows = rb.n;
        out.dheld = rb.held;
    }
    pk_transcribe_opts to;
    transcribe_opts_of(o, m, &to);
    late_chunks lc = { 0 };
    /* what goes before a file's transcript: at once, or for a pipe, whose
     * chunks are printed at its end, once it is known to hold audio */
#define OPEN_FILE() do { \
        if (o->json && many && *written) \
            printf(",\n"); \
        ++*written; \
        if (many && !o->json) \
            printf("%s\t", path); \
    } while (0)
    if (!growing)
        OPEN_FILE();
    const double t0 = pk_os_now();
    if (pk_asr_transcribe(a, &x, &to, growing ? keep_late : print_chunk, growing ? (void *)&lc : (void *)&out) < 0) {
        read_failed(&f, path);
        run_failed(m);
    }
    if (growing) {
        char err[256];
        if (pk_wav_status(f.w, err, sizeof err))
            fprintf(stderr, "piquito-c: %s: %s\n", path, err);
        n = (size_t)f.count;
    }
    if (!n) {
        fprintf(stderr, "piquito-c: %s: no audio in it\n", path);
        free(out.text);
        close_audio(&f);
        return 0;
    }
    if (growing) {
        OPEN_FILE();
        print_late(&lc, &out);
    }
#undef OPEN_FILE
    const double asr_s = pk_os_now() - t0 - out.printing;
    *asr_total += asr_s;
    /* the recording's end in milliseconds, which no cue may pass: rounded,
     * as format.rs rounds it */
    const double duration = (double)n / rate;
    const int64_t media_end = llround(duration * 1000);
    if (o->json)
        json_doc(o, &out, a, path, duration, media_end, asr_s, dm ? diar_s : -1, many);
    else if (many)
        putchar('\n');
    if (o->subs) {
        /* the English model's are English; the multilingual model's say */
        cap_print(&out.words, o->subs == SUBS_VTT, out.lang, media_end, dm != NULL);
    }
    *audio_s += duration;
    if (!o->json && !o->subs) {     /* the words a sentence's language was read from */
        free(out.words.w);
        free(out.words.spk);
        free(out.words.text);
    }
    for (size_t k = 0; k < out.nchunks; k++)
        free(out.chunks[k].toks);
    free(out.chunks);
    free(out.speech);
    free(out.segs.s);
    free(out.tail);
    free(out.wtext);
    free(out.text);
    free(rb.p);
    pk_held_free(&rb.held);
    close_audio(&f);
    return 1;
}

/* dm, a diarizer's model, for --speakers, or NULL */
static int transcribe(const opts *o, pk_model *m, const pk_model *dm) {
    pk_asr *a = asr_new(o, m, 1);
    double audio_s = 0, asr_s = 0, diar_s = 0;
    const int many = o->nin > 1;
    if (o->json && many)            /* several files: their documents in a list */
        printf("{\"files\": [\n");
    int written = 0, refused = 0;
    for (int i = 0; i < o->nin; i++)
        refused += !transcribe_file(o, o->ins[i], m, a, dm, many, &audio_s, &asr_s, &diar_s, &written);
    if (o->json && many) {
        printf("\n]");
        if (o->verbose) {           /* the whole run's */
            sbuf b = { 0 };
            json_run(&b, a, 1, audio_s, asr_s, dm ? diar_s : -1);
            printf(",\n\"run\": %s", b.s);
            free(b.s);
        }
        printf("}\n");
    } else if (o->json && written)
        putchar('\n');
    if (o->verbose) {
        char on[sizeof npu_file + 64] = "", who[96] = "";
        pk_gpu_info gi;
        int on_gpu = 0;
        if (npu_name)
            snprintf(on, sizeof on, ", the encoder on %s (%s)", npu_name, npu_file);
        else if (pk_asr_gpu(a, &gi)) {
            on_gpu = 1;
            snprintf(on, sizeof on, ", GPU %s (%s, %s)", gi.device, gi.driver, gi.tier);
        }
        if (dm)
            snprintf(who, sizeof who, "; who spoke, %.2f s more (%.1fx)", diar_s, diar_s > 0 ? audio_s / diar_s : 0.0);
        fprintf(stderr, "piquito-c: %.1f s of audio: transcribed in %.2f s with its VAD (%.1fx "
                "real time)%s, %s, %d threads%s%s\n", audio_s, asr_s, asr_s > 0 ? audio_s / asr_s : 0.0, who,
                pk_backend(), pk_asr_threads(a), (o->fast && !on_gpu && !npu_name) ? ", fast mode" : "", on);
        if (on_gpu && !strcmp(gi.api, "vulkan")) {
            char note[256];
            if (pk_gpu_note(note, sizeof note))
                fprintf(stderr, "piquito-c: note: %s\n", note);
        }
        double qm, qe, qp, qg, qa;
        size_t qt;
        if (pk_asr_qwen_times(a, &qm, &qe, &qp, &qg, &qt, &qa))
            fprintf(stderr, "piquito-c: stages: mel %.3f, encoder %.3f, prefill %.3f, tokens %.3f s (%zu, %.2f ms a token), align %.3f\n",
                    qm, qe, qp, qg, qt, qt ? 1e3 * qg / (double)qt : 0.0, qa);
    }
    pk_gpu_info agi;
    gpu_held(o, pk_asr_gpu(a, &agi), &agi);
    pk_asr_free(a);
    return refused ? 1 : 0;
}

/* --stream: the recording as it arrives. Silero's VADIterator watches it
 * a frame at a time, and each stretch of speech is transcribed when a pause
 * of --pause ends it, with 30 ms of padding either side. The pause is a
 * trade: a line appears that long after the speaker stops, and a shorter
 * stretch is heard with less context. Over tools/corpus.py's long-form set
 * (12 recordings, 45 minutes) WER fell from 3.10% at Silero's own 100 ms to
 * 1.66% at 1000 ms for v2 (4.02% to 1.89% for v3), and no further at 1500
 * (AGENT_NOTES.md, "Streaming"). Speech that runs past --max-chunk without
 * a pause is cut at the quietest frame of its last third. The audio is kept
 * only from the start of the current stretch, so a stream may run for
 * days. */
static int stream(const opts *o, pk_model *m) {
    char err[256];
    const int rate = pk_model_rate(m);
    pk_wav_info info;
    pk_wav *w = pk_wav_open(o->in, &info, err, sizeof err);
    if (!w)
        cannot_open(o->in, err);
    pk_resampler *rs = NULL;
    if (info.rate != (uint32_t)rate && !(rs = pk_resampler_new(info.rate, (uint32_t)rate)))
        die("%s: cannot resample from %u Hz", o->in, (unsigned)info.rate);
    pk_vad *v = pk_vad_new(m);
    pk_asr *a = asr_new(o, m, 1);
    pk_seg_params sp;
    pk_seg_defaults(&sp);
    sp.min_silence_ms = o->pause_ms;
    pk_vad_iter it;
    pk_vad_iter_init(&it, rate, &sp);
    const int64_t max_len = (int64_t)(max_chunk_of(o, m) * rate);
    /* buf holds the samples from `base` on; probs the frames' probabilities
     * since then, for the cut */
    size_t cap = (size_t)max_len + 4 * rate, have = 0, pcap = cap / PK_VAD_SAMPLES + 2;
    float *buf = malloc(cap * sizeof *buf), *probs = malloc(pcap * sizeof *probs);
    /* in is the next frame at the model's rate; raw, a read at the file's
     * rate on its way to the resampler */
    float *in = malloc(PK_VAD_SAMPLES * sizeof *in), *raw = NULL, *rsout = NULL;
    size_t rsn = 0, rspos = 0;
    if (rs) {
        size_t room = pk_resample_room(rs, PK_VAD_SAMPLES);
        if (room > SIZE_MAX / sizeof *rsout)
            die("%s: resampling needs too many samples", o->in);
        raw = malloc(PK_VAD_SAMPLES * sizeof *raw);
        rsout = malloc(room * sizeof *rsout);
    }
    if (!v || !buf || !probs || !in || (rs && (!raw || !rsout)))
        die("out of memory");
    int64_t base = 0, start = -1, frame_at = 0;
    const pk_ask ask = ask_of(o);

    /* transcribe [s, e) of the stream and drop what is before e */
    #define EMIT(s_, e_) do {                                                        \
        int64_t s0 = (s_) < base ? base : (s_), e0 = (e_);                            \
        pk_heard h;                                                                   \
        /* an end the iterator found before a forced cut is no stretch */             \
        if (e0 <= s0) break;                                                          \
        if (pk_asr_run(a, buf + (s0 - base), (size_t)(e0 - s0), &ask, &h) < 0)        \
            run_failed(m);                                                            \
        const char *text = h.text;                                                    \
        if (h.text_len) {                                                             \
            if (o->json) {                                                            \
                printf("{\"start\": %.3f, \"end\": %.3f, \"text\": ",                  \
                       (double)s0 / rate, (double)e0 / rate);                         \
                json_str(text);                                                       \
                printf("}\n");                                                        \
            } else                                                                    \
                puts(text);                                                           \
            fflush(stdout);                                                           \
        }                                                                             \
    } while (0)

    if (o->json) {                  /* what made the lines that follow, before the first */
        sbuf b = { 0 };
        sb_printf(&b, "{\"format\": \"piquito-stream/1\", ");
        json_made(&b, m, NULL, ", ");
        sb_printf(&b, ", ");
        json_asked(&b, o, m, 0);
        sb_printf(&b, "}\n");
        fwrite(b.s, 1, b.n, stdout);
        fflush(stdout);
        free(b.s);
    }
    for (int done = 0; !done;) {
        /* the next frame at the model's rate */
        size_t got = 0;
        while (got < PK_VAD_SAMPLES) {
            if (rs) {
                if (rspos == rsn) {
                    /* into raw: a refill can come mid-frame, with in part full */
                    size_t r = pk_wav_read(w, raw, PK_VAD_SAMPLES);
                    rsn = r ? pk_resample(rs, raw, r, rsout) : pk_resample_flush(rs, rsout);
                    rspos = 0;
                    if (!r && !rsn) { done = 1; break; }
                }
                size_t k = rsn - rspos < PK_VAD_SAMPLES - got ? rsn - rspos : PK_VAD_SAMPLES - got;
                memcpy(in + got, rsout + rspos, k * sizeof *in);
                rspos += k;
                got += k;
            } else {
                size_t r = pk_wav_read(w, in + got, PK_VAD_SAMPLES - got);
                if (!r) { done = 1; break; }
                got += r;
            }
        }
        if (!got)
            break;
        if (got < PK_VAD_SAMPLES)
            memset(in + got, 0, (PK_VAD_SAMPLES - got) * sizeof *in);
        if (have + PK_VAD_SAMPLES > cap) {                     /* never in speech: drop the old */
            size_t keep = (size_t)rate;
            memmove(buf, buf + have - keep, keep * sizeof *buf);
            base += (int64_t)(have - keep);
            have = keep;
        }
        memcpy(buf + have, in, got * sizeof *in);
        have += got;
        float p = pk_vad_prob(v, in);
        size_t fi = (size_t)((frame_at - base) / PK_VAD_SAMPLES);
        if (fi < pcap) probs[fi] = p;
        frame_at += PK_VAD_SAMPLES;
        int64_t at;
        int e = pk_vad_iter_step(&it, p, &at);
        if (e == PK_VAD_START)
            start = at;
        else if (e == PK_VAD_END && start >= 0) {
            EMIT(start, at);
            start = -1;
        } else if (start >= 0 && frame_at - start >= max_len) {
            /* no pause in max_len: cut at the quietest frame of the last third */
            int64_t from = start + 2 * max_len / 3, best = frame_at;
            float lo = 2;
            for (int64_t f = from; f + PK_VAD_SAMPLES <= frame_at; f += PK_VAD_SAMPLES) {
                size_t k = (size_t)((f - base) / PK_VAD_SAMPLES);
                if (k < pcap && probs[k] < lo) { lo = probs[k]; best = f + PK_VAD_SAMPLES / 2; }
            }
            EMIT(start, best);
            start = best;
        }
        if (start < 0 && have > (size_t)rate) {                /* outside speech keep a second */
            size_t drop = have - (size_t)rate;
            memmove(buf, buf + drop, (size_t)rate * sizeof *buf);
            base += (int64_t)drop;
            have = (size_t)rate;
            size_t df = drop / PK_VAD_SAMPLES;
            if (df < pcap) memmove(probs, probs + df, (pcap - df) * sizeof *probs);
        } else if (start >= 0 && start - base > (int64_t)rate) {
            size_t drop = (size_t)(start - base) - (size_t)rate;
            drop -= drop % PK_VAD_SAMPLES;
            memmove(buf, buf + drop, (have - drop) * sizeof *buf);
            base += (int64_t)drop;
            have -= drop;
            size_t df = drop / PK_VAD_SAMPLES;
            if (df < pcap) memmove(probs, probs + df, (pcap - df) * sizeof *probs);
        }
    }
    if (start >= 0 && base + (int64_t)have > start)
        EMIT(start, base + (int64_t)have);
    #undef EMIT
    pk_wav_close(w);
    pk_resampler_free(rs);
    pk_vad_free(v);
    pk_gpu_info agi;
    gpu_held(o, pk_asr_gpu(a, &agi), &agi);
    pk_asr_free(a);
    free(buf);
    free(probs);
    free(in);
    free(raw);
    free(rsout);
    return 0;
}

/* Transcribe the file five times; the best time is what a quiet machine
 * does. */
/* A recording not at the model's rate, resampled to it as read_all does,
 * READ_FRAMES at a time: the best of five, from its samples in memory. 0 for
 * one at the model's rate. */
static double bench_resample(const char *path, int rate, uint32_t *from) {
    char err[256];
    pk_wav_info info;
    pk_wav *w = pk_wav_open(path, &info, err, sizeof err);
    if (!w)
        cannot_open(path, err);
    *from = info.rate;
    if (info.rate == (uint32_t)rate) {
        pk_wav_close(w);
        return 0;
    }
    size_t n = 0, cap = 1 << 20;
    float *in = malloc(cap * sizeof *in), *out = NULL;
    if (!in)
        die("out of memory");
    for (size_t r; (r = pk_wav_read(w, in + n, cap - n)); )
        if ((n += r) == cap && !(in = realloc(in, (cap *= 2) * sizeof *in)))
            die("out of memory");
    pk_wav_close(w);
    double best = 1e30;
    for (int rep = 0; rep < 5; rep++) {
        pk_resampler *rs = pk_resampler_new(info.rate, (uint32_t)rate);
        if (!rs || !(out = realloc(out, pk_resample_room(rs, READ_FRAMES) * sizeof *out)))
            die("out of memory");
        double t0 = pk_os_now();
        for (size_t at = 0; at < n; at += READ_FRAMES)
            pk_resample(rs, in + at, n - at < READ_FRAMES ? n - at : READ_FRAMES, out);
        pk_resample_flush(rs, out);
        double dt = pk_os_now() - t0;
        best = dt < best ? dt : best;
        pk_resampler_free(rs);
    }
    free(in);
    free(out);
    return best;
}

#ifdef PK_PROFILE
/* make PROFILE=1: each named stage's mean time over bench's runs, and its
 * share of theirs */
typedef struct { int i; const char *name; } prof_row;

static void print_profile(const prof_row *r, int n, int runs) {
    double total = 0;
    for (int k = 0; k < n; k++) total += pk_prof[r[k].i];
    for (int k = 0; k < n; k++)
        printf("  %-16s %7.*f ms a run  %5.1f%%\n", r[k].name, runs > 5 ? 2 : 1, pk_prof[r[k].i] / runs * 1e3,
               100 * pk_prof[r[k].i] / total);
}
#endif

/* A file's samples whole, in memory, for a bench: its time is then the
 * engine's alone */
static float *whole_audio(const char *path, int rate, const opts *o, size_t *n) {
    file_audio f;
    const pk_audio file = open_audio(path, rate, o, &f, 0);
    *n = (size_t)file.n;
    float *all = malloc((*n ? *n : 1) * sizeof *all);
    if (!all)
        die("out of memory");
    if (*n && file.read(file.arg, 0, all, *n))
        die("%s: a read error in its samples", path);
    close_audio(&f);
    return all;
}

static int count_tokens(void *arg, const pk_chunk_out *c) {
    *(long *)arg += c->heard.n_toks;
    return 0;
}

static int bench(const opts *o, pk_model *m) {
    const int rate = pk_model_rate(m);
    uint32_t from;
    const double rs_s = bench_resample(o->in, rate, &from);
    /* the samples in memory, so that the time is the transcription's alone */
    size_t n;
    float *all = whole_audio(o->in, rate, o, &n);
    const pk_audio x = pk_audio_floats(all, n);
    pk_asr *a = asr_new(o, m, 1);
    size_t nc;
    double vad_s;
    pk_seg *c = chunks_of(a, m, &x, max_chunk_of(o, m), &nc, &vad_s);
    double best = 1e30;
    long ntok = 0;
    const pk_ask ask = ask_of(o);
    double qm0, qe0, qp0, qg0, qa0, qm1, qe1, qp1, qg1, qa1;
    double bqm = 0, bqe = 0, bqp = 0, bqg = 0, bqa = 0;
    size_t qt0 = 0, qt1 = 0, bqt = 0;
    int is_qwen = 0;
    for (int rep = 0; rep < 5; rep++) {
        is_qwen = pk_asr_qwen_times(a, &qm0, &qe0, &qp0, &qg0, &qt0, &qa0);
        double t0 = pk_os_now();
        ntok = 0;
        if (pk_asr_run_chunks(a, &x, c, nc, &ask, count_tokens, &ntok))
            run_failed(m);
        double dt = pk_os_now() - t0;
        if (is_qwen)
            pk_asr_qwen_times(a, &qm1, &qe1, &qp1, &qg1, &qt1, &qa1);
        if (dt < best) {
            best = dt;
            if (is_qwen) {
                bqm = qm1 - qm0;
                bqe = qe1 - qe0;
                bqp = qp1 - qp0;
                bqg = qg1 - qg0;
                bqt = qt1 - qt0;
                bqa = qa1 - qa0;
            }
        }
    }
    double audio = (double)n / rate;
#ifdef PK_PROFILE
    static const prof_row stage[] = { { PK_P_MEL, "mel" }, { PK_P_SUB, "subsampling" },
        { PK_P_POS, "positions" }, { PK_P_NORM, "layer norms" }, { PK_P_QUANT, "quantize" },
        { PK_P_FF, "feed-forward" }, { PK_P_QKV, "q k v pos" }, { PK_P_ATT, "attention" },
        { PK_P_ATTO, "attention out" }, { PK_P_CONV, "conv pw1 pw2" }, { PK_P_DW, "glu + depthwise" },
        { PK_P_DEC, "decoder" } };
    print_profile(stage, (int)(sizeof stage / sizeof *stage), 5);
#endif
    printf("model     %s\n", pk_model_name(m));
    printf("backend   %s, %d threads\n", pk_backend(), pk_asr_threads(a));
    pk_gpu_info gi;
    int on_gpu = 0;
    if (npu_name)
        printf("encoder   %s: %s\n", npu_name, npu_file);
    else if (pk_asr_gpu(a, &gi)) {
        on_gpu = 1;
        printf("gpu       %s (%s, %s; %s)\n", gi.device, gi.driver, gi.tier, gi.reason);
        if (!strcmp(gi.api, "vulkan")) {
            char note[256];
            if (pk_gpu_note(note, sizeof note))
                printf("note      %s\n", note);
        }
    }
    if (o->fast && !on_gpu && !npu_name)
        printf("mode      fast: the encoder's activations in blocks of 64\n");
    printf("compiler  %s\n", pk_compiler());
    printf("audio     %.1f s in %zu chunk%s, %ld tokens\n", audio, nc, nc == 1 ? "" : "s", ntok);
    printf("best of 5 %.3f s  %.1fx real time  (VAD %.3f s more)\n", best, audio / best, vad_s);
    if (is_qwen)
        printf("stages    mel %.3f, encoder %.3f, prefill %.3f, tokens %.3f s (%zu, %.2f ms a token), align %.3f\n",
               bqm, bqe, bqp, bqg, bqt, bqt ? 1e3 * bqg / (double)bqt : 0.0, bqa);
    if (rs_s > 0)
        printf("resample  %u Hz to %d, best of 5 %.1f ms\n", (unsigned)from, rate, rs_s * 1e3);
    free(c);
    free(all);
    gpu_held(o, pk_asr_gpu(a, &gi), &gi);
    pk_asr_free(a);
    return 0;
}

/* bench on a diarizer's model: the diarizer alone over the file, best of
 * 5. With -v each run's time too: the first is the one a recording gets,
 * a new diarizer's, with its turns on every core and on fewer in it where
 * it runs them (pk_diar_new). */
static int bench_diar(const opts *o, const pk_model *dm) {
    size_t n;
    const int rate = pk_model_rate(dm);
    float *all = whole_audio(o->in, rate, o, &n);
    const pk_audio x = pk_audio_floats(all, n);
    pk_diar *dz = diar_new(o, dm);
    double best = 1e30, took[5];
    rows_buf rb = { 0 };
    for (int rep = 0; rep < 5; rep++) {
        free(rb.p);
        pk_held_free(&rb.held);
        took[rep] = diarize(dz, dm, &x, NULL, o->in, &rb, 0);
        best = took[rep] < best ? took[rep] : best;
    }
    if (o->verbose)
        fprintf(stderr, "piquito-c: the 5 runs took %.3f %.3f %.3f %.3f %.3f s\n", took[0], took[1], took[2], took[3],
                took[4]);
    const double audio = (double)n / rate;
#ifdef PK_PROFILE
    static const prof_row stage[] = { { PK_P_MEL, "features" }, { PK_P_SUB, "stacking" },
        { PK_P_NORM, "layer norm" }, { PK_P_QUANT, "norm + quantize" }, { PK_P_QKV, "q k v, keys" },
        { PK_P_ATT, "attention" }, { PK_P_ATTO, "attention out" },
        { PK_P_FF, "ff + GELU" }, { PK_P_HEAD, "head" }, { PK_P_CACHE, "cache" } };
    print_profile(stage, (int)(sizeof stage / sizeof *stage), 5);
#endif
    printf("model     %s\n", pk_model_name(dm));
    printf("backend   %s, %d threads\n", pk_backend(), pk_diar_threads(dz));
    pk_gpu_info gi;
    if (pk_diar_gpu(dz, &gi)) {
        printf("gpu       %s (%s, %s; %s)\n", gi.device, gi.driver, gi.tier, gi.reason);
        if (!strcmp(gi.api, "vulkan")) {
            char note[256];
            if (pk_gpu_note(note, sizeof note))
                printf("note      %s\n", note);
        }
    }
    printf("compiler  %s\n", pk_compiler());
    printf("audio     %.1f s, %zu rows of %d speakers\n", audio, rb.n, pk_model_speakers(dm));
    printf("best of 5 %.3f s  %.1fx real time\n", best, audio / best);
    free(rb.p);
    pk_held_free(&rb.held);
    free(all);
    gpu_held(o, pk_diar_gpu(dz, &gi), &gi);
    pk_diar_free(dz);
    return 0;
}

/* piquito-c probs on a diarizer's model: a line a row, its start in seconds
 * and each speaker's probability, as the VAD's are printed (vad, below).
 * The rows --speakers goes by: pk_diar_run_held's, or with --no-hold the
 * model's own, as they come. */
typedef struct {
    size_t S;
    int64_t row;                     /* samples a row */
    int rate;
} row_printer;

static int print_rows(void *arg, int64_t row, size_t n, const float *p) {
    const row_printer *rp = arg;
    for (size_t i = 0; i < n; i++) {
        printf("%.3f", (double)((row + (int64_t)i) * rp->row) / rp->rate);
        for (size_t s = 0; s < rp->S; s++)
            printf(" %.9g", p[i * rp->S + s]);
        putchar('\n');
    }
    return 0;
}

static int diar_probs(const opts *o, const pk_model *dm) {
    const int rate = pk_model_rate(dm);
    file_audio f;
    const pk_audio x = open_audio(o->in, rate, o, &f, 0);
    pk_diar *dz = diar_new(o, dm);
    row_printer rp = { (size_t)pk_model_speakers(dm), llround(pk_model_frame_seconds(dm) * rate), rate };
    if (o->no_hold)
        hear(dz, &x, &f, o->in, print_rows, &rp);
    else {
        rows_buf rb;
        diarize(dz, dm, &x, &f, o->in, &rb, 1);
        print_rows(&rp, 0, rb.n, rb.p);
        free(rb.p);
        pk_held_free(&rb.held);
    }
    close_audio(&f);
    pk_gpu_info gi;
    gpu_held(o, pk_diar_gpu(dz, &gi), &gi);
    pk_diar_free(dz);
    return 0;
}

/* piquito-c speakers: who speaks when, from the diarizer alone. Each
 * speaker's stretches of speech (pk_speaker_segments), a line each, start
 * and end in seconds and the speaker, numbered from 1 in the order they
 * first speak. --json: a piquito-speakers/1 document, no transcript in it, the
 * file, its length, the diarizer and its speakers as --speakers --json
 * writes them, and the stretches as "speech" ("segments" are a
 * transcript's sentences); with -v, "run". */
static int speakers(const opts *o, const pk_model *dm) {
    const int rate = pk_model_rate(dm);
    file_audio f;
    const pk_audio x = open_audio(o->in, rate, o, &f, 0);
    const size_t n = (size_t)x.n;
    if (!n)
        die("%s: no audio in it", o->in);
    pk_diar *dz = diar_new(o, dm);
    rows_buf rb;
    const double secs = diarize(dz, dm, &x, &f, o->in, &rb, !o->no_hold);
    close_audio(&f);
    pk_spk_seg *seg = malloc((rb.S * (rb.n + 1) / 2 + 1) * sizeof *seg);
    if (!seg)
        die("out of memory");
    const size_t ns = pk_speaker_segments(dm, rb.p, rb.n, seg);
    int32_t num[PK_MAX_SPK] = { 0 };
    int heard = 0;
    sbuf sp = { 0 };
    for (size_t i = 0; i < ns; i++) {
        if (!num[seg[i].speaker])
            num[seg[i].speaker] = ++heard;
        const double a = (double)seg[i].start / rate, b = (double)seg[i].end / rate;
        if (o->json) {
            sb_printf(&sp, "%s    {\"start\": ", i ? ",\n" : "");
            sb_time(&sp, a);
            sb_printf(&sp, ", \"end\": ");
            sb_time(&sp, b);
            sb_printf(&sp, ", \"speaker\": %d}", (int)num[seg[i].speaker]);
        } else
            printf("%.3f %.3f %d\n", a, b, (int)num[seg[i].speaker]);
    }
    if (o->json) {
        sbuf b = { 0 };
        sb_printf(&b, "{\n  \"format\": \"piquito-speakers/1\",\n  ");
        json_made(&b, NULL, dm, ",\n  ");
        sb_printf(&b, ",\n  \"file\": ");
        sb_name(&b, base_name(o->in));
        sb_printf(&b, ",\n  \"duration\": ");
        sb_time(&b, (double)n / rate);
        json_speakers(&b, heard, 0);     /* a held voice with no number has no stretch here */
        sb_printf(&b, ",\n  \"speech\": [");
        if (sp.n) {
            sb_put(&b, "\n", 1);
            sb_put(&b, sp.s, sp.n);
            sb_put(&b, "\n  ", 3);
        }
        sb_printf(&b, "]");
        if (o->verbose) {
            sb_printf(&b, ",\n  \"run\": {\"diarization\": %.3f, \"audio\": %.3f, \"speed\": %.1f, \"backend\": ",
                      secs, (double)n / rate, secs > 0 ? (double)n / rate / secs : 0.0);
            sb_str(&b, pk_backend());
            sb_printf(&b, ", \"compiler\": ");
            sb_str(&b, pk_compiler());
            sb_printf(&b, ", \"threads\": %d", pk_diar_threads(dz));
            pk_gpu_info gi;
            pk_diar_gpu(dz, &gi);
            json_gpu(&b, &gi);
            sb_printf(&b, "}");
        }
        sb_printf(&b, "\n}\n");
        fwrite(b.s, 1, b.n, stdout);
        free(b.s);
    }
    if (o->verbose) {
        pk_gpu_info gi;
        char on[320] = "";
        if (pk_diar_gpu(dz, &gi))
            snprintf(on, sizeof on, ", GPU %.127s (%.63s, %.63s)", gi.device, gi.driver, gi.tier);
        fprintf(stderr, "piquito-c: %.1f s of audio: %d speakers heard in %.2f s (%.1fx real time), %s, %d "
                "threads%s\n", (double)n / rate, heard, secs, secs > 0 ? (double)n / rate / secs : 0.0,
                pk_backend(), pk_diar_threads(dz), on);
    }
    free(sp.s);
    free(seg);
    free(rb.p);
    pk_held_free(&rb.held);
    pk_gpu_info gi;
    gpu_held(o, pk_diar_gpu(dz, &gi), &gi);
    pk_diar_free(dz);
    return 0;
}

/* Silero's per-frame probabilities over the whole file, as vadito prints
 * them, or get_speech_timestamps' segments from them with Silero's
 * defaults: the VAD inside the model file, on its own, over -t's threads
 * (pk_asr_vad, pk_asr_speech). */
static int vad(const opts *o, pk_model *m) {
    const int rate = pk_model_rate(m);
    file_audio f;
    const pk_audio x = open_audio(o->in, rate, o, &f, 0);
    const size_t n = (size_t)x.n;
    pk_asr *a = asr_new(o, m, 0);
    const size_t frames = (n + PK_VAD_SAMPLES - 1) / PK_VAD_SAMPLES, cap = 2 * frames + 1;
    if (!strcmp(o->cmd, "probs")) {
        float *probs = malloc((frames + 1) * sizeof *probs);
        if (!probs || pk_asr_vad(a, &x, probs) < 0) {
            read_failed(&f, o->in);
            die("out of memory");
        }
        for (size_t f = 0; f < frames; f++)
            printf("%.3f %.9g\n", (double)f * PK_VAD_SAMPLES / rate, probs[f]);
        free(probs);
    } else {
        pk_seg *seg = malloc(cap * sizeof *seg);
        const long ns = seg ? pk_asr_speech(a, &x, NULL, seg, cap) : -1;
        if (ns < 0) {
            read_failed(&f, o->in);
            die("out of memory");
        }
        for (long i = 0; i < ns; i++)
            printf("%.3f %.3f\n", (double)seg[i].start / rate, (double)seg[i].end / rate);
        free(seg);
    }
    pk_asr_free(a);
    close_audio(&f);
    return 0;
}

/* the command that fetches f into the working directory */
static void fetch(const ed_part *f) {
#ifdef _WIN32
    printf("    curl.exe -fLO %s%.12s/%s\n", ed_base, f->sha256, f->file);    /* PowerShell's curl is another */
#else
    printf("    curl -fLO %s%.12s/%s\n", ed_base, f->sha256, f->file);
#endif
}

static void runs_on(const ed_edition *e) {
    if (e->kind == ED_COREML)
        printf("macOS %d or iOS %d, or later; a build with ANE=1", e->macos[0], e->ios[0]);
    else if (e->kind == ED_QNN) {
        printf("QNN's chip %s, on ", e->chip);
        for (const char *const *s = e->systems; *s; s++)
            printf("%s%s", s == e->systems ? "" : " or ", *s);
        printf("; a build with QNN=1");
    } else
        printf("every build");
}

/* f in dir, where it is there and not the size models.json gives it: an
 * older file, or another */
static void check_size(const char *dir, const ed_part *f) {
    char p[4608];
    snprintf(p, sizeof p, "%s%s", dir, f->file);
    const long long n = file_size(p);
    if (n >= 0 && (unsigned long long)n != f->bytes)
        printf("  %s is %lld bytes, not models.json's %llu: an older file, or another\n", p, n,
               (unsigned long long)f->bytes);
}

/* what --all says of a preview, or of what needs a newer piquito-c */
static void caveats(int preview, const char *needs, const char *named) {
    if (preview)
        printf("; a preview, which runs only where %s", named);
    if (needs && ed_version_cmp(needs, PIQUITO_VERSION) > 0)
        printf("; needs piquito-c %s or later", needs);
}

/* piquito-c models: for each model piquito-c takes unasked, the edition this
 * machine runs with this build (models.json's fit and choose), the
 * commands that fetch it into models/, and how much of it is there; with
 * --all every model and edition, previews too, what each runs on, and its
 * files' SHA-256s */
static int models(const opts *o, const char *argv0) {
    /* a Mac's GPU may be what its edition is for; another machine's edition
     * is the same whatever its GPU, which is not probed to list it */
    const ed_device *d = !strcmp(device()->system, "macos") ? device_gpu() : device();
    int ane = 0, qnn = 0;
#ifdef PK_ANE
    ane = 1;
#endif
#ifdef PK_QNN
    qnn = 1;
#endif
    printf("This machine: %s", d->system);
    if (d->os[0])
        printf(" %d.%d", d->os[0], d->os[1]);
    unsigned arch;
    if (d->qnn[0] && sscanf(d->qnn, "%*u,%u", &arch) == 1)
        printf(", its NPU a Hexagon V%u (QNN's %s)", arch, d->qnn);
    else if (d->qnn[0])
        printf(", its NPU %s to QNN", d->qnn);
    printf(". This piquito-c runs the CPU's editions%s%s.\n", ane ? " and Apple's Neural Engine's (ANE=1)" : "",
           qnn ? " and Snapdragon NPUs' (QNN=1)" : "");
    if (qnn && !d->qnn[0])
        printf("QNN finds no NPU here: %s\n", qnn_why);
    /* what another build would run here, as far as this one can tell */
    const ed_edition *coreml = NULL;
    for (int i = 0; i < ed_catalog[0].n_editions; i++)
        if (ed_catalog[0].editions[i].kind == ED_COREML)
            coreml = &ed_catalog[0].editions[i];
    if (coreml && !strcmp(d->system, "macos") && !ed_fit(coreml, d))
        printf("Apple's Neural Engine's editions need macOS %d or later.\n", coreml->macos[0]);
    else if (coreml && !ane && ed_fit(coreml, d))
        printf("A build with ANE=1 (make ANE=1) runs Apple's Neural Engine's editions here instead.\n");
#if defined(__aarch64__) || defined(_M_ARM64)
    if (!qnn && (!strcmp(d->system, "windows") || !strcmp(d->system, "android")))
        printf("On a Snapdragon, a build with QNN=1 asks QNN for the NPU's chip, and runs its edition\n"
               "(AGENT_NOTES.md, \"The Neural Engine and NPUs\").\n");
#endif
    for (int i = 0; i < ed_n_models; i++) {
        const ed_model *m = &ed_catalog[i];
        if (o->all) {
            printf("\n%s, %s%s", m->name, m->about, m->task == ED_DIARIZE ? "; a diarizer"
                   : m->task == ED_EMBED ? "; a speaker embedder" : m->task == ED_ALIGN ? "; a forced aligner" : "");
            caveats(m->status == ED_PREVIEW, m->needs, "-m names it");
            printf("\n  by %s", m->by);
            if (m->released)
                printf(", released %s", m->released);
            if (m->word_times_from)
                printf("; its word times from %s", m->word_times_from);
            printf("\n");
            /* what it was measured at, a language a line */
            for (int k = 0; k < m->n_measured; k++) {
                const ed_measured *r = &m->measured[k];
                printf("  %s: %.2f%% %s on %s (%s, the %s edition)\n", r->language, 100 * r->rate,
                       r->cer ? "CER" : "WER", r->set, r->at, r->edition);
            }
            /* and on everyday speech, with the units ed_best recommends by */
            for (int k = 0; k < m->n_everyday; k++)
                printf("%s%s %.2f (%d/5)%s", k ? ", " : "  errors in 100 on everyday speech: ",
                       m->everyday[k].language, 100 * m->everyday[k].rate, m->everyday[k].units,
                       k + 1 < m->n_everyday ? "" : "\n");
            if (m->n_everyday)
                printf("    (%s, %s; characters for ja, ko and zh; n/5 its accuracy units)\n", ed_everyday_by,
                       ed_everyday_at);
            for (int k = 0; k < m->n_editions; k++) {
                const ed_edition *e = &m->editions[k];
                printf("  %-13s %s: ", e->id, e->about);
                runs_on(e);
                /* the edition's own: its model's are said above */
                const char *needs = e->needs && (!m->needs || strcmp(e->needs, m->needs)) ? e->needs : NULL;
                caveats(e->status == ED_PREVIEW, needs, "--npu names its encoder");
                printf("%s%s\n", e->note ? "; " : "", e->note ? e->note : "");
                for (int f = 0; f < 1 + !!e->encoder.file; f++) {
                    const ed_part *p = f ? &e->encoder : &e->model;
                    printf("    %s%.12s/%s\n      %.1f MB, SHA-256 %s\n", ed_base, p->sha256, p->file, p->bytes / 1e6,
                           p->sha256);
                }
            }
            continue;
        }
        const ed_edition *e = ed_choose(m, d, can_run, 0);
        if (!e)
            continue;    /* a preview, or newer than this piquito-c: --all lists it */
        const uint64_t bytes = e->model.bytes + (e->encoder.file ? e->encoder.bytes : 0);
        printf("\n%s (%s): the %s edition, for %s, %.0f MB\n", m->name, m->about, e->id, e->about, bytes / 1e6);
        fetch(&e->model);
        if (e->encoder.file)
            fetch(&e->encoder);
        if (e->kind == ED_COREML) {
            char name[512];
            encoder_name(e, name, sizeof name);
            printf("    mkdir %s && aa extract -i %s -d %s && rm %s\n", name, e->encoder.file, name, e->encoder.file);
        }
        /* make models makes NVIDIA's two recognizers (Makefile, models), not
         * Ultra, the diarizer or the embedder */
        if (e->kind == ED_CPU && !strncmp(m->name, "parakeet-tdt-", 13))
            printf("  or make models, which converts NVIDIA's checkpoint to the same file (README, \"Try it\")\n");
        char dir[4096];
        int state = 0, at = 0;
        for (int k = 0; k < 2 && state < 2; k++) {
            models_dir(k, argv0, dir, sizeof dir);
            const int s = edition_here(e, dir);
            if (s > state)
                state = s, at = k;
        }
        models_dir(at, argv0, dir, sizeof dir);
        if (state == 2)
            printf("  all here, in %s\n", dir);
        else
            printf(state ? "  some of it here, in %s\n" : "  not here yet\n", dir);
        check_size(dir, &e->model);
        if (e->kind == ED_QNN)
            check_size(dir, &e->encoder);
    }
    if (!o->all)
        printf("\nRun each model's lines in models/, where you run piquito-c or beside it, and\n"
               "piquito-c finds it there. Every model and edition, previews too, and each file's\n"
               "SHA-256: piquito-c models --all\n");
    return 0;
}

/* --at and --seconds: the excerpt of x[n] they name, n its length */
static const float *excerpt(const opts *o, const float *x, int rate, size_t *n) {
    const size_t at = (size_t)(o->at * rate + 0.5), len = (size_t)(o->seconds * rate + 0.5);
    if (at >= *n)
        die("--at %g is past the end of a %.2f s recording", o->at, (double)*n / rate);
    *n -= at;
    if (len && len < *n)
        *n = len;
    return x + at;
}

/* piquito-c embed: each file's speaker embedding, its numbers on a line
 * (%.9g, a float's every digit), after its name and a tab where there are
 * several; or with --cosine each later file's cosine with the first */
static int embed(const opts *o, const pk_model *em) {
    const int dim = pk_embed_dim(em), rate = pk_model_rate(em);
    pk_embed *e = pk_embed_new(em, o->threads);
    float *v = malloc((size_t)dim * 2 * sizeof *v);
    if (!e || !v)
        die("out of memory");
    for (int i = 0; i < o->nin; i++) {
        size_t n;
        opening.embed = e;
        float *x = whole_audio(o->ins[i], rate, o, &n), *out = v + (i && o->cosine ? dim : 0);
        opening.embed = NULL;
        const float *clip = excerpt(o, x, rate, &n);
        if (pk_embed_run(e, clip, n, out))
            die("%s: %.3f s is not a clip the embedder takes (85 ms to ten minutes)", o->ins[i],
                (double)n / rate);
        free(x);
        if (o->cosine) {
            if (i) {
                double c = 0;
                for (int k = 0; k < dim; k++) c += (double)v[k] * v[dim + k];
                printf("%s\t%.6f\n", o->ins[i], c);
            }
            continue;
        }
        if (o->nin > 1)
            printf("%s\t", o->ins[i]);
        for (int k = 0; k < dim; k++) printf("%s%.9g", k ? " " : "", v[k]);
        putchar('\n');
    }
    free(v);
    pk_embed_free(e);
    return 0;
}

/* piquito-c bench with an embedder's model: the clip's embedding, best of
 * 20 after one to warm */
static int bench_embed(const opts *o, const pk_model *em) {
    size_t n;
    const int rate = pk_model_rate(em);
    float *all = whole_audio(o->in, rate, o, &n);
    const float *x = excerpt(o, all, rate, &n);
    float *v = malloc((size_t)pk_embed_dim(em) * sizeof *v);
    pk_embed *e = pk_embed_new(em, o->threads);
    if (!e || !v)
        die("out of memory");
    double best = 1e30, sum = 0;
    for (int rep = 0; rep < 21; rep++) {
        const double t0 = pk_os_now();
        if (pk_embed_run(e, x, n, v))
            die("%s: %.3f s is not a clip the embedder takes (85 ms to ten minutes)", o->in, (double)n / rate);
        const double dt = pk_os_now() - t0;
        if (rep) {
            best = dt < best ? dt : best;
            sum += dt;
        }
    }
#ifdef PK_PROFILE
    /* the 21 runs' stages, the one that warmed with them; a stage is a
     * kernel's (core/passes.h), the products pk_k_gemm_f32's */
    static const prof_row stage[] = { { PK_P_MEL, "features" }, { PK_P_DW, "depthwise 3x3" },
        { PK_P_LIN, "products" }, { PK_P_SCALE, "batch norms" }, { PK_P_ADD, "sums" }, { PK_P_MIX, "mixes" },
        { PK_P_PATCH, "strided convs" }, { PK_P_NORM, "layer norms" }, { PK_P_CONV, "time convs" },
        { PK_P_ACT, "GELUs, tanh" }, { PK_P_ATT, "attention" }, { PK_P_HEAD, "pooling" } };
    print_profile(stage, (int)(sizeof stage / sizeof *stage), 21);
#endif
    printf("model     %s\n", pk_model_name(em));
    printf("backend   %s, %d threads\n", pk_backend(), pk_embed_threads(e));
    printf("compiler  %s\n", pk_compiler());
    printf("audio     %.2f s\n", (double)n / rate);
    printf("best of 20 %.2f ms (mean %.2f)\n", best * 1e3, sum / 20 * 1e3);
    free(v);
    free(all);
    pk_embed_free(e);
    return 0;
}

static int info(pk_model *m) {
    const int emb = pk_embed_dim(m);
    pk_model_info mi;
    pk_model_caps caps;
    pk_model_describe(m, &mi);
    pk_model_caps_get(m, &caps);
    printf("model     %s, %.1f MB\n", pk_model_name(m), mi.file_bytes / 1e6);
    if (!strcmp(caps.family, "qwen3-asr")) {
        const char *k, *v;
        printf("engine    Qwen3-ASR%s; %u mel bands at %u Hz\n", caps.task == PK_TASK_ALIGN ? " forced aligner" : "",
               mi.n_mels, mi.sample_rate);
        printf("backend   %s, %d threads by default\n", pk_backend(), pk_os_cores());
        for (int i = 0; pk_model_meta_at(m, i, &k, &v) == 0; i++)
            printf("  %-16s %s\n", k, v);
        return 0;
    }
    if (emb) {
        /* the embedder: the CPU's path alone, on its default threads (pk_embed_new) */
        printf("embedder  a speaker embedding of %d from %u mel bands at %u Hz\n", emb, mi.n_mels, mi.sample_rate);
        pk_embed *e = pk_embed_new(m, 0);
        printf("backend   %s, %d threads by default\n", pk_backend(), e ? pk_embed_threads(e) : 0);
        pk_embed_free(e);
    } else {
        printf("encoder   %u layers of %u, %u heads, feed-forward %u; %u mel bands at %u Hz\n",
               mi.n_layers, mi.d_model, mi.n_heads, mi.ff_dim, mi.n_mels, mi.sample_rate);
        if (pk_model_speakers(m)) {
            printf("speakers  %d, a row of probabilities every %g ms\n", pk_model_speakers(m),
                   pk_model_frame_seconds(m) * 1e3);
        } else if (pk_model_cohere(m)) {
            pk_cohere_info ci;
            pk_cohere_describe(m, &ci);
            printf("decoder   %u Transformer layers of %u, %u heads reading %u of keys, feed-forward %u; "
                   "%u tokens, %u a chunk at most\n", ci.layers, ci.hidden, ci.heads, ci.kv_heads, ci.mlp,
                   mi.vocab, ci.max_tokens);
        } else if (caps.family && !strcmp(caps.family, "gigaam-rnnt")) {
            printf("decoder   %u-unit LSTM x %u, joint %u; %u tokens and blank (RNN-T, %g ms frames)\n",
                   mi.pred_hidden, mi.pred_layers, mi.joint_hidden, mi.vocab,
                   pk_model_frame_seconds(m) * 1e3);
        } else {
            const char *kind = (caps.family && !strcmp(caps.family, "haas-tdt")) ? "KDA" : "LSTM";
            printf("decoder   %u-unit %s x %u, joint %u; %u tokens and blank; durations",
                   mi.pred_hidden, kind, mi.pred_layers, mi.joint_hidden, mi.vocab);
            for (uint32_t i = 0; i < mi.n_durations; i++)
                printf(" %u", mi.durations[i]);
            printf("\n");
        }
        printf("backend   %s, %d threads by default\n", pk_backend(), pk_os_cores());
        char picks[256];                        /* what the pick timed, where a backend competed */
        if (pk_k_picks(picks, sizeof picks))
            printf("probe     %s\n", picks);
        pk_gpu_info gi;
        pk_gpu_describe(&gi);
        if (gi.status == PK_GPU_ACTIVE)
            printf("gpu       %s (%s, %s; %s)\n", gi.device, gi.driver, gi.tier, gi.reason);
        else if (gi.status == PK_GPU_REJECTED)
            printf("gpu       %s — not used (%s)\n", gi.device, gi.reason);
        else
            printf("gpu       none (%s)\n", gi.reason);
        if (!strcmp(gi.api, "vulkan")) {
            char note[256];
            if (pk_gpu_note(note, sizeof note))
                printf("note      %s\n", note);
        }
    }
    printf("compiler  %s\n", pk_compiler());
    const char *k, *v;
    for (int i = 0; pk_model_meta_at(m, i, &k, &v) == 0; i++) {
        /* a value of many lines, a licence's text, by its first; the
         * embedder's architecture, a line of JSON, by its length */
        const char *nl = strchr(v, '\n');
        int lines = 1;
        for (const char *c = v; (c = strchr(c, '\n')); c++)
            lines++;
        if (emb && (!strcmp(k, "model_config") || !strcmp(k, "state_layout")))
            printf("  %-16s (%zu bytes of JSON)\n", k, strlen(v));
        else if (nl)
            printf("  %-16s %.*s (and %d lines more)\n", k, (int)(nl - v), v, lines - 1);
        else
            printf("  %-16s %s\n", k, v);
    }
    return 0;
}

/* ------------------------------------------------- Cohere Transcribe 2 --- */

typedef struct {
    const opts *o;
    int quiet;
    size_t tokens, chunks;
    double audio;
    const pk_model *m;
    capwords words;            /* with --srt and --vtt, and no text printed */
} cohere_out;

/* A chunk of the bench's run, counted */
static int cohere_chunk(void *arg, const pk_cohere_chunk *c) {
    cohere_out *out = arg;
    out->tokens += c->n_ids;
    out->chunks++;
    out->audio += (double)(c->at.end - c->at.start) / 16000;
    return 0;
}

/* piquito-c bench with a Cohere Transcribe 2 model: the run's time and its
 * stages' (docs/COHERE.md). Everything else such a model does is the
 * transcriber's, as any recognizer's. */
static int cohere(const opts *o, pk_model *m) {
    const int bench = 1;
    if (o->language && !pk_cohere_language(m, o->language))
        bad("--language %s: this model takes one of %s, or none for it to tell", o->language,
            pk_model_meta(m, "languages"));
    pk_cohere_opts co;
    pk_cohere_defaults(&co);
    co.language = o->language;
    co.clean = o->clean;
    if (o->max_chunk > 0)
        co.max_chunk_s = o->max_chunk > 35 ? 35 : o->max_chunk;
    pk_cohere *c = pk_cohere_new(m, o->threads);
    if (!c)
        die("out of memory");
    opening.cohere = c;
    const char *enc_kind = NULL, *enc_name = NULL;
    pk_gpu_info gi = { 0 };
    int on_gpu = 0;
#ifdef PK_ANE
    pk_ane *ane = NULL;
#endif
#ifdef PK_QNN
    pk_qnn *qnn = NULL;
#endif
    if (o->dev == DEV_CPU || o->dev == DEV_GPU) {
        if (!pk_model_has_encoder(m))
            die("%s: %s is a slim model file, whose only encoder is an NPU's",
                o->dev == DEV_CPU ? "--cpu" : "--gpu", model_path);
        pk_cohere_set_gpu(c, o->dev == DEV_CPU ? 0 : 2);
        if (o->dev == DEV_GPU) {
            on_gpu = pk_cohere_gpu_open(c, &gi);
            if (!on_gpu)
                die("--gpu: no GPU runs the encoder here: %s", gi.reason[0] ? gi.reason : "none found");
        }
    } else {
        char here[4608], err[512];
        const ed_edition *e = NULL;
        const char *npu = o->npu;
        const int whole = pk_model_has_encoder(m);
        int build_qnn = 0;
        if (!npu && edition_encoder(m, here, sizeof here, &e))
            npu = here;
        else if (!npu && (o->dev == DEV_NPU || !whole)) {
#ifdef PK_QNN
            if (o->dev == DEV_NPU && whole
                && ((e && e->kind == ED_QNN) || getenv("PIQUITO_QNN_TARGET") || getenv("PIQUITO_QNN_CACHE")))
                build_qnn = 1;
            else
#endif
            die("%s: --npu needs an encoder (--encoder FILE or beside the model)", model_path);
        }
        if (npu) {
            const size_t nlen = strlen(npu);
            if (nlen > 4 && !strcmp(npu + nlen - 4, ".qnn")) {
#ifdef PK_QNN
                hush_begin();
                qnn = pk_qnn_open(m, 0, npu, err, sizeof err);
                hush_end();
                if (!qnn)
                    die("%s: %s", npu, err);
                pk_cohere_set_qnn(c, qnn);
                enc_kind = "the Hexagon NPU";
                enc_name = npu;
#else
                (void)err;
                die("%s: this piquito-c was built without QNN=1", npu);
#endif
            } else {
#ifdef PK_ANE
                hush_begin();
                ane = pk_ane_open(npu, m, err, sizeof err);
                hush_end();
                if (!ane)
                    die("%s: %s", npu, err);
                pk_cohere_set_ane(c, ane);
                enc_kind = "Apple's Neural Engine";
                enc_name = npu;
#else
                (void)err;
                die("%s: this piquito-c was built without ANE=1", npu);
#endif
            }
        } else if (build_qnn) {
#ifdef PK_QNN
            const char *cache = utf8_getenv("PIQUITO_QNN_CACHE");
            hush_begin();
            qnn = pk_qnn_open(m, 0, cache, err, sizeof err);
            hush_end();
            if (!qnn)
                die("--npu: %s", err);
            pk_cohere_set_qnn(c, qnn);
            enc_kind = "the Hexagon NPU";
            enc_name = cache ? cache : "the graph built here";
#endif
        } else {
            on_gpu = pk_cohere_gpu_open(c, &gi);
        }
    }
    int rc = 0;
    if (bench) {
        size_t n;
        float *all = whole_audio(o->in, pk_model_rate(m), o, &n);
        opening.cohere = NULL;
        const pk_audio x = pk_audio_floats(all, n);
        cohere_out out = { o, 1, 0, 0, 0, m, { 0 } };
        double best = 1e30;
        pk_cohere_times t0, t1, bt = { 0 };
        for (int rep = 0; rep < 3; rep++) {
            out.tokens = out.chunks = 0;
            out.audio = 0;
            pk_cohere_times_get(c, &t0);
            const double s = pk_os_now();
            if (pk_cohere_transcribe(c, &x, &co, cohere_chunk, &out))
                die("the transcription failed");
            const double dt = pk_os_now() - s;
            pk_cohere_times_get(c, &t1);
            if (dt < best) {
                best = dt;
                bt = (pk_cohere_times){ t1.mel - t0.mel, t1.encoder - t0.encoder, t1.cross - t0.cross,
                                        t1.prefill - t0.prefill, t1.generate - t0.generate, t1.align - t0.align, 0 };
            }
        }
        const double audio = (double)n / pk_model_rate(m);
        on_gpu = pk_cohere_gpu(c, &gi);
        gpu_held(o, on_gpu, &gi);
        printf("model     %s\n", pk_model_name(m));
        printf("backend   %s, %d threads\n", pk_backend(), pk_cohere_threads(c));
        if (enc_name)
            printf("encoder   %s (%s)\n", enc_kind, enc_name);
        else if (on_gpu) {
            printf("encoder   %s (%s, %s)\n", gi.device, gi.api, gi.tier);
            char note[256];
            if (pk_gpu_note(note, sizeof note))
                printf("note      %s\n", note);
        }
        printf("audio     %.2f s, %zu chunks of %.2f s in all, %zu tokens\n", audio, out.chunks, out.audio,
               out.tokens);
        printf("time      %.3f s, best of 3: %.1fx real time\n", best, audio / best);
        printf("stages    mel %.3f, encoder %.3f, cross keys %.3f, prompt %.3f, tokens %.3f s (%.2f ms a token), word times %.3f\n",
               bt.mel, bt.encoder, bt.cross, bt.prefill, bt.generate,
               out.tokens ? 1e3 * bt.generate / (double)out.tokens : 0.0, bt.align);
        free(all);
    }
    pk_cohere_free(c);
#ifdef PK_ANE
    pk_ane_free(ane);
#endif
#ifdef PK_QNN
    pk_qnn_free(qnn);
#endif
    return rc;
}

/* piquito-c probe: each transcriber's speed on this machine (CPU, plus GPU
 * when adopted) as core/probe.h estimates it, beside models.json's figure. */
static int probe(const opts *o) {
    pk_probe_result r;
    char err[256];
    const int want_gpu = o->dev != DEV_CPU;
    if (pk_probe(want_gpu, o->threads, &r, err, sizeof err))
        die("the probe failed: %s", err);
    printf("backend   %s, %d threads (%d %s)\n", r.backend, r.threads, r.lanes, r.lanes == 1 ? "lane" : "lanes");
    if (want_gpu && r.gpu_active) {
        if (r.gpu_vram > 0)
            printf("gpu       %s, %s, %.0f GMAC/s, %.1f GB avail (probed in %.3f s)\n",
                   r.gpu, r.gpu_tier, r.gpu_gmac, (double)r.gpu_vram / (1024.0 * 1024.0 * 1024.0), r.gpu_seconds);
        else
            printf("gpu       %s, %s, %.0f GMAC/s (probed in %.3f s)\n",
                   r.gpu, r.gpu_tier, r.gpu_gmac, r.gpu_seconds);
    } else if (want_gpu && r.gpu[0]) {
        printf("gpu       %s (probed in %.3f s; using CPU)\n", r.gpu, r.gpu_seconds);
    }
    if (o->verbose) {
        const pk_probe_rates *rt = &r.rates;
        printf("rates     q8 %.0f GMAC/s, att %.0f GFMAC/s, vec %.2f ms/L, ga %.2f ms/L, sub %.2f ms/s, dec %.1f GB/s (%dt), xatt %.3f ms/L\n",
               rt->q8_gmac_s, rt->att_gfmac_s, rt->vec_ms_l128, rt->ga_ms_l128, rt->sub_ms_s,
               rt->dec_gb_s, rt->dec_threads, rt->dec_xatt_ms);
    }
    ed_device d = *device();
    /* Note NPU editions if this device has one in the catalog (apps use
     * models.json's precalculated NPU ratings rather than probing an NPU). */
    const ed_model *ultra = ed_find("parakeet-ultra");
    const ed_edition *best_ed = ultra ? ed_choose(ultra, &d, NULL, 0) : NULL;
    if (best_ed && best_ed->kind != ED_CPU)
        printf("npu       %s edition available (precalculated in catalog; not probed)\n",
               best_ed->kind == ED_COREML ? "Core ML" : "QNN");

    ed_device dcat = d;
    dcat.gpu = r.gpu_active;
    if (r.gpu_active) {
        double max_cpu = 0.0;
        for (int i = 0; i < r.n; i++)
            if (r.est[i].cpu_x > max_cpu)
                max_cpu = r.est[i].cpu_x;
        printf("%-28s %9s %5s %9s %5s %9s %5s\n", "model", "here", "bolts", "cpu", "bolts", "catalog", "bolts");
        for (int i = 0; i < r.n; i++) {
            const pk_probe_est *e = &r.est[i];
            const ed_model *m = ed_find(e->model);
            const ed_edition *c = m ? ed_cpu(m) : NULL;
            printf("%-28s %8.1fx %5d %8.1fx %5d %8.1fx %5d%s\n",
                   e->model, e->x, e->bolts,
                   e->cpu_x, pk_probe_bolts(e->cpu_x, max_cpu),
                   c ? ed_speed(m, c, &dcat) : 0.0, c ? ed_bolts(m, c, &dcat) : 0,
                   e->gpu_x > 0.0 ? "" : "  (cpu: vram)");
        }
    } else {
        printf("%-28s %9s %5s %9s %5s  %s\n", "model", "here", "bolts", "catalog", "bolts",
               "encoder, decoder (s a minute)");
        for (int i = 0; i < r.n; i++) {
            const pk_probe_est *e = &r.est[i];
            const ed_model *m = ed_find(e->model);
            const ed_edition *c = m ? ed_cpu(m) : NULL;
            printf("%-28s %8.1fx %5d %8.1fx %5d  %.2f, %.2f\n",
                   e->model, e->x, e->bolts,
                   c ? ed_speed(m, c, &dcat) : 0.0, c ? ed_bolts(m, c, &dcat) : 0,
                   e->encoder, e->decoder);
        }
    }
    if (want_gpu)
        printf("time      %.3f s (cpu %.3f s, gpu %.3f s)\n", r.seconds, r.cpu_seconds, r.gpu_seconds);
    else
        printf("time      %.3f s\n", r.seconds);
    return 0;
}

int main(int argc, char **argv) {
    opts o;
    pk_os_stdio();
    /* A program run for its answer, window or none: its thread out of
     * Windows' power throttling for the whole run (core/os.h), where the
     * library takes it out only for the calls that work on it. What the
     * program does on it between them - the audio read and resampled, a
     * stream's VAD a frame at a time, the output - is the run's too. */
    pk_os_unthrottle();
    /* every path the library takes is UTF-8, and on Windows argv is not */
    if (!(argv = utf8_args(&argc, argv)))
        die("cannot read the command line");
    parse(argc, argv, &o);
    want_dev = o.dev;
    want_language = o.language;
    if (!strcmp(o.cmd, "models")) {
        const int rc = models(&o, argv[0]);
        free(o.ins);
        return rc;
    }
    if (!strcmp(o.cmd, "probe")) {
        const int rc = probe(&o);
        free(o.ins);
        return rc;
    }
    /* --diarizer's model, or with --speakers alone models/'s; the
     * recognizer's is opened where a command hears one (load_model) */
    pk_model *m = NULL, *dm = NULL;
    const char *what = !strcmp(o.cmd, "speakers") ? "piquito-c speakers" : "--speakers";
    if (o.diarizer) {
        dm = open_model(o.diarizer);
        if (!pk_model_speakers(dm))
            die("%s is not a diarizer's model: -m takes a recognizer's", o.diarizer);
    } else if (o.speakers || !strcmp(o.cmd, "speakers")) {
        dm = find_diarizer(what, argv[0]);
    }
    int rc;
    if (!strcmp(o.cmd, "embed")) {
        /* the embedder's model by name, -m's or $PIQUITO_MODEL's: models/ is
         * not searched for it */
        const char *p = o.model ? o.model : utf8_getenv("PIQUITO_MODEL");
        if (!p)
            die("piquito-c embed needs a speaker embedder's model: -m FILE.pkf, such as redimnet2-b4-vox2-lm.pkf "
                "(piquito-c models --all says where to get it)");
        m = open_model(p);
        if (!pk_embed_dim(m))
            die("%s is not a speaker embedder's model", p);
        rc = embed(&o, m);
    } else if (!strcmp(o.cmd, "speakers")) {
        rc = speakers(&o, dm);
    } else if (!strcmp(o.cmd, "info")) {
        if (o.model || !dm)
            m = load_model(o.model, argv[0]);
        rc = m ? info(m) : 0;
        if (dm) {
            if (m)
                putchar('\n');
            rc |= info(dm);
        }
    } else if (!strcmp(o.cmd, "probs") && dm) {
        rc = diar_probs(&o, dm);
    } else if (!strcmp(o.cmd, "bench") && dm) {
        rc = bench_diar(&o, dm);
    } else {
        m = load_model(o.model, argv[0]);
        /* a fast mode is Parakeet's: asked of another recognizer, refused
         * before any of the paths below, Cohere's bench among them (an
         * embedder's model has its own words for it, embedder_takes) */
        pk_model_caps fast;
        pk_model_caps_get(m, &fast);
        if (o.fast && !fast.fast_mode && !pk_embed_dim(m))
            bad("%s has no fast mode: --fast is Parakeet's", pk_model_name(m));
        if (pk_model_cohere(m) && !strcmp(o.cmd, "bench")) {
            rc = cohere(&o, m);         /* its own stages' times */
        } else if (pk_embed_dim(m)) {
            /* an embedder's model is told from a recognizer's once it is
             * open: bench times it, and nothing else here hears one */
            if (strcmp(o.cmd, "bench"))
                die("%s is a speaker embedder's model, which says whose voice a clip is, not what is said: "
                    "piquito-c embed takes it", model_path);
            embedder_takes(&o, "piquito-c bench with a speaker embedder's model");
            rc = bench_embed(&o, m);
        } else {
            if (o.cut)
                bad("%s is for piquito-c embed, and bench with a speaker embedder's model; %s is a recognizer's",
                    o.cut, model_path);
            /* what the model cannot do is said, not passed over */
            pk_model_caps caps;
            pk_model_caps_get(m, &caps);
            if (caps.task == PK_TASK_ALIGN)
                bad("%s is a forced aligner's model, which times a recognizer's words: --align takes it", model_path);
            const pk_ask ask = ask_of(&o);
            char why[256];
            if (pk_asr_check(m, &ask, why, sizeof why))
                bad("%s", why);
            /* a recognizer whose words' times are an aligner's takes one
             * unasked, the transcript's words, captions and speakers being
             * built from them */
            static char found[4608];
            if ((o.align || o.no_align) && caps.word_times != 2)
                bad("%s is for a recognizer whose words an aligner times; %s is not one",
                    o.align ? "--align" : "--no-align", pk_model_name(m));
            if (o.align && o.no_align)
                bad("--align and --no-align: one of them");
            if (caps.word_times == 2 && !o.no_align) {
                char err[512];
                const char *path = o.align ? o.align : find_aligner(argv[0], found, sizeof found);
                if (!(g_aligner = pk_model_load(path, err, sizeof err)))
                    die("%s", err);
            }
            if ((o.subs || dm) && (!caps.word_times || (caps.word_times == 2 && !g_aligner)))
                bad("%s has no times for its words%s: --srt, --vtt and --speakers need them", pk_model_name(m),
                    caps.word_times ? " with --no-align" : "");
            if (o.stream && !caps.streams)
                bad("%s does not hear a recording as it arrives: --stream is not for it", pk_model_name(m));
            if (caps.word_times == 2 && (o.dev == DEV_NPU || o.npu))
                bad("%s has no NPU encoder: with --cpu, --gpu or no device named", pk_model_name(m));
            if (caps.max_chunk_s > 0 && o.max_chunk > caps.max_chunk_s)
                bad("--max-chunk %g: %s hears %g s at most", o.max_chunk, pk_model_name(m), caps.max_chunk_s);
            rc = !strcmp(o.cmd, "bench") ? bench(&o, m)
               : !strcmp(o.cmd, "segments") || !strcmp(o.cmd, "probs") ? vad(&o, m)
               : o.stream ? stream(&o, m) : transcribe(&o, m, dm);
        }
    }
    pk_model_free(m);
    pk_model_free(dm);
    free(o.ins);
    return rc ? rc : gpu_left;
}
