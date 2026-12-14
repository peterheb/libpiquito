/* The editions of each model, as models.json catalogs them: the files one
 * kind of hardware runs a model from, and the rule that picks one for a
 * device (fit, choose), the same as the Piquito app's editions.rs. piquito-c's
 * `models` and its slim model's encoder come from here. tests/editions.tsv
 * holds both implementations to the same answers. Not the library's:
 * core/piquito.h has none of it. */
#ifndef PK_EDITIONS_H
#define PK_EDITIONS_H

#include <stdint.h>

/* a file models.piquito.net serves, at its base, the first 12 digits of the
 * SHA-256, a slash and the name */
typedef struct {
    const char *file;
    uint64_t bytes;
    const char *sha256;
} ed_part;

enum { ED_CPU, ED_COREML, ED_QNN };
/* ED_ALIGN: a forced aligner, the word times of a recognizer that names it */
enum { ED_TRANSCRIBE, ED_DIARIZE, ED_EMBED, ED_ALIGN };
/* stable: offered and chosen by default. preview: listed by piquito-c
 * models --all, and run only when named */
enum { ED_STABLE, ED_PREVIEW };

typedef struct {
    const char *id;                   /* "cpu", "coreml", "qnn-sm8650" */
    const char *about;                /* the hardware it runs on, in words */
    int kind;                         /* ED_CPU, ED_COREML or ED_QNN */
    int status;                       /* its own: ED_PREVIEW where models.json says so;
                                         its model's is the model's */
    const char *needs;                /* the lowest libpiquito that runs it, its own or its
                                         model's; NULL: any */
    int macos[2], ios[2];             /* Core ML's: the systems it needs */
    const char *chip;                 /* QNN's name for its chip, as pk_qnn_chip */
    const char *const *systems;       /* QNN's: the systems it runs on, NULL-ended */
    ed_part model;                    /* the whole .pkf for the CPU's, else the slim one */
    ed_part encoder;                  /* the NPU's; file NULL for the CPU's */
    const char *note;                 /* what models.json says of it, or NULL */
    int fast_memory;                  /* the memory, in GiB as the device reports it, below
                                         which ed_best does not count it fast (it runs
                                         there when asked); 0: any */
} ed_edition;

/* The error rate a model was measured at in one language: one row a
 * language, written by tools/catalog.py --measured from a run of the
 * model's files, never by hand. Every model's row for a language is of
 * the same set (tools/catalog.py), so two rows compare. */
typedef struct {
    const char *language;             /* "de" */
    double rate;                      /* errors over the references' words: 0.0192 is 1.92% */
    int cer;                          /* over their characters instead (ja, zh, ko) */
    const char *set;                  /* "librispeech test-clean" */
    const char *at;                   /* the day it was measured, "2026-12-08" */
    const char *edition;              /* the edition it was measured on, "cpu" */
} ed_measured;

/* A transcriber's errors in one language on an internal set of everyday
 * recordings. ed_best recommends by these. */
typedef struct {
    const char *language;
    double rate;                      /* errors over the words, or characters for ja, zh
                                         and ko: 0.1071 is 10.71 in 100 */
} ed_rate;

typedef struct {
    const char *name, *about;
    int task, status;                 /* ED_TRANSCRIBE, ED_DIARIZE, ED_EMBED or ED_ALIGN; ED_STABLE or ED_PREVIEW */
    const char *needs;                /* the lowest libpiquito that loads its files; NULL: any */
    const ed_edition *editions;
    int n_editions;
    const char *word_times_from;      /* the aligner a recognizer's word times are from
                                         (pk_asr_use_aligner), a model of this catalog;
                                         NULL: its own */
    const char *by;                   /* who the model is by: its vendor */
    const char *released;             /* the day or month its checkpoint was published,
                                         "2025-08" or "2025-08-14"; NULL: not written */
    const char *family;               /* its files' architecture, as pk_model_caps.family:
                                         what it can be asked, without loading it; NULL: not written */
    const char *const *languages;     /* a transcriber's, NULL-ended; NULL: not said */
    const char *const *withheld;      /* those of languages it is not offered for: ed_best
                                         never starts on it there (models.json's withheld
                                         says why); NULL-ended, NULL: none */
    const ed_measured *measured;      /* a row a language it was measured in */
    int n_measured;
    const ed_rate *everyday;          /* a transcriber's rate a language, on everyday speech */
    int n_everyday;
} ed_model;

/* core/catalog.c, written from models.json by tools/catalog.py */
extern const char ed_base[];
extern const char ed_everyday_by[], ed_everyday_at[];  /* what measured the everyday rates, and when */
extern const ed_model ed_catalog[];
extern const int ed_n_models;

/* a device as the rule sees it: its system (as Rust's std::env::consts::OS
 * names them), its version, QNN's name for its NPU ("" for none), its
 * logical CPUs (0 for not known), whether a transcriber left to choose
 * runs on its GPU (pk_gpu_info.asr), and its memory in GiB as it reports
 * it, rounded down (0 for not known) */
typedef struct {
    char system[16];
    int os[2];
    char qnn[64];
    int cores;
    int gpu;
    int memory;
} ed_device;

/* A computer with fewer logical CPUs than this and no GPU a transcriber
 * runs on is not fast for a larger model on its CPU (ed_best): the 2B runs
 * on a Pi 5 or a four-core laptop, only slower, so it stays one choice
 * away; a Mac's Neural Engine, a Snapdragon X's QNN or a GPU runs it at
 * 230x and more (gpu/CLIMB.md: RTX 5090 236x, GB10 232x on AliceBench
 * chapter 1), and the 9950X's CPU at 59x. */
#define ED_SMALL_CORES 8

/* How well e fits d: 3 Core ML on a system at its floor or later, or QNN
 * for d's chip exactly; 2 QNN for another chip of the same Hexagon with no
 * more VTCM, on one of e's systems; 1 the CPU's, always; 0 none */
int ed_fit(const ed_edition *e, const ed_device *d);

/* a's order against b's, as versions: "0.9.10" is above "0.9.8". <0, 0 or
 * >0, as strcmp */
int ed_version_cmp(const char *a, const char *b);

/* Whether e may run: never what needs a newer libpiquito than this one
 * (PIQUITO_VERSION), nor an edition that is a preview itself; a preview
 * model's editions only where named, its file given outright (-m). */
int ed_may(const ed_model *m, const ed_edition *e, int named);

/* m's edition for d: of the editions ed_may lets run and can_run takes
 * (NULL for all), the one that fits best. Two at the top is the catalog's
 * mistake (tests/editioncheck looks for one), and the first is taken. NULL
 * when none may: a preview model not named, or one too new. */
const ed_edition *ed_choose(const ed_model *m, const ed_device *d, int (*can_run)(const ed_edition *), int named);

/* Downloads closer than this, as a fraction of the smaller, are one size to
 * ed_best: Parakeet Ultra and v3 are 128 bytes apart (models.json), and
 * the smaller of two otherwise equal files is no reason to start on the
 * one with more errors. */
#define ED_SAME_SIZE 0.01

/* How many fewer errors in 100 words a larger download must make, in one
 * of the languages asked for, for ed_best to recommend it over a smaller
 * one: 1.5. On models.json's everyday rates (2026-12-10) the 2B against nano is 6.06 in Chinese, 3.58 in Portuguese,
 * 2.14 in Greek, 1.80 in Polish and 1.58 in Arabic; then 1.31 in French,
 * 1.13 in Korean and 1.11 in Vietnamese, under it, and 0.82 in English.
 * The line keeps the five that the earlier rule's 20% fewer errors or
 * clearly fewer bad failures gave a computer, and is one sentence a
 * person can check against the table. */
#define ED_STEP_UP 0.015

/* The most languages ed_best is asked about at once: lacks is a bit each */
#define ED_MAX_LANGUAGES 32

/* What ed_best recommends: the model, NULL where no model d may run is
 * offered for any of the languages; the language, as an index into those
 * asked about, whose errors took it to a larger model than the smallest
 * that covers them (-1 for none: the smallest); and those of the
 * languages it is not offered for, bit i for languages[i] (0: it covers
 * them all). The apps say why from these. */
typedef struct {
    const ed_model *model;
    int larger_for;
    unsigned lacks;
} ed_pick;

/* The transcriber to start on for the languages someone speaks, the first
 * the one they speak most, of catalog's n models on d.
 *
 * Of the transcribers that have an edition ed_choose gives unnamed (so no
 * preview and none too new) and are offered for one of the languages
 * (listed and not withheld): those offered for the most of them, and of
 * those, the ones offered for the first language, then the second, and so
 * on, so that every one left covers the same languages.
 *
 * Of those, the smallest download (the chosen edition's files), downloads
 * within ED_SAME_SIZE of it counting as one size: of those the lowest mean
 * everyday rate over the languages both have one for, then the later
 * released (a model with no date before any with one), then the first.
 *
 * Then a larger one, where it makes ED_STEP_UP fewer errors in one of the
 * languages than the model so far and runs fast here: its edition is an
 * NPU's, on a device with fast_memory or more, or it is the CPU's on a
 * computer, not a phone, with ED_SMALL_CORES or a GPU. The smallest such,
 * and again from there. The fast test stands for 20x real time or more:
 * the 2B runs at 54x on the S24's QNN, 67x on the S25's and 96x on the
 * S26's (tools/qnn/CLIMB.md, 2026-12-13), 74x to 106x on the iPhone 16e's
 * Neural Engine and 22x to 23x on the M1 iPad Pro's (AliceBench chapters
 * 12 and 1, 2026-12-13), 59x on the 9950X's CPU, and 7.9x to 17.3x on the
 * phones' CPUs. The 2B's Core ML edition asks 7 GiB: the 8 GB devices,
 * whose oldest chips are the M1 and the A17 Pro, the M1 the slowest
 * measured; on the 16e it peaks at 2,468 MB with 1,173 MB of the app's
 * allowance left, room a 6 GB phone would not have.
 *
 * On models.json that is nano for English, German, Spanish, French,
 * Italian, Dutch, Japanese, Korean and Vietnamese everywhere; the 2B for
 * Chinese, Portuguese, Greek, Polish and Arabic where it runs fast and
 * nano elsewhere; Parakeet Ultra for the sixteen European languages only
 * Parakeet lists (bg cs da et fi hr hu lt lv mt ro ru sk sl sv uk), the
 * size of v3 and 0.8 to 5.5 fewer errors in 100 in each it has a rate for.
 * Parakeet v3 and Ultra are not offered for Greek, at ~35% errors and a
 * bad failure in half the recordings, and that is the model's own: NeMo's
 * v3 drops word-final ς as libpiquito's does, word for word (checked
 * 2026-12-10).
 *
 * n_languages is 1 to ED_MAX_LANGUAGES. */
ed_pick ed_best(const ed_model *catalog, int n, const char *const *languages, int n_languages,
                const ed_device *d, int (*can_run)(const ed_edition *));

/* m's everyday rate for a language, or -1 where it has none */
double ed_everyday(const ed_model *m, const char *language);

/* Whether m is offered for language: listed, and not withheld. 1 or 0 */
int ed_offers(const ed_model *m, const char *language);

/* The aligner m's word times are from, of catalog's n models: NULL where
 * they are its own, or the catalog has none of that name. */
const ed_model *ed_aligner(const ed_model *catalog, int n, const ed_model *m);

/* m's row for a language, or NULL */
const ed_measured *ed_row(const ed_model *m, const char *language);

/* Whether m lists language but is not offered for it (models.json's
 * withheld): 1 or 0 */
int ed_withholds(const ed_model *m, const char *language);

/* m's CPU edition: every model has one (tools/catalog.py) */
const ed_edition *ed_cpu(const ed_model *m);

/* the model of that name, or NULL */
const ed_model *ed_find(const char *name);

/* this machine, as far as it can tell: its system and version, its
 * logical CPUs, its memory, and QNN's chip where qnn_chip is given and finds one. gpu
 * is left 0: core/ does not open Vulkan, so the caller sets it from
 * pk_gpu_describe where it matters (cores under ED_SMALL_CORES) */
void ed_this_device(ed_device *d, int (*qnn_chip)(char *chip, unsigned cap));

#endif
