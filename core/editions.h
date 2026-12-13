/* The editions of each model, as models.json catalogs them: the files one
 * kind of hardware runs a model from, and the rule that picks one for a
 * device (fit, choose), the same as pktito-app's editions.rs. piquito-c's
 * `models` and its slim model's encoder come from here. tests/editions.tsv
 * holds both implementations to the same answers. Not the library's:
 * core/pktito.h has none of it. */
#ifndef PK_EDITIONS_H
#define PK_EDITIONS_H

#include <stdint.h>

/* a file models.pktito.net serves, at its base, the first 12 digits of the
 * SHA-256, a slash and the name */
typedef struct {
    const char *file;
    uint64_t bytes;
    const char *sha256;
} ed_part;

enum { ED_CPU, ED_COREML, ED_QNN };
enum { ED_TRANSCRIBE, ED_DIARIZE, ED_EMBED };
/* stable: offered and chosen by default. preview: listed by piquito-c
 * models --all, and run only when named */
enum { ED_STABLE, ED_PREVIEW };
/* how ed_best may pick a transcriber where models.json's picks name none
 * for the language: default, as any; fill, for a language no default
 * model has, or one where it measures lower than the default models' best;
 * manual, never while another lists the language, only as the person
 * names it */
enum { ED_PICK_DEFAULT, ED_PICK_FILL, ED_PICK_MANUAL };
/* the device classes of models.json's picks: a phone is Android or iOS,
 * a computer anything else */
enum { ED_COMPUTER, ED_PHONE };

typedef struct {
    const char *id;                   /* "cpu", "coreml", "qnn-sm8650" */
    const char *about;                /* the hardware it runs on, in words */
    int kind;                         /* ED_CPU, ED_COREML or ED_QNN */
    int status;                       /* its own: ED_PREVIEW where models.json says so;
                                         its model's is the model's */
    const char *needs;                /* the lowest pktito that runs it, its own or its
                                         model's; NULL: any */
    int macos[2], ios[2];             /* Core ML's: the systems it needs */
    const char *chip;                 /* QNN's name for its chip, as pk_qnn_chip */
    const char *const *systems;       /* QNN's: the systems it runs on, NULL-ended */
    ed_part model;                    /* the whole .pkf for the CPU's, else the slim one */
    ed_part encoder;                  /* the NPU's; file NULL for the CPU's */
    const char *note;                 /* what models.json says of it, or NULL */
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

typedef struct {
    const char *name, *about;
    int task, status;                 /* ED_TRANSCRIBE, ED_DIARIZE or ED_EMBED; ED_STABLE or ED_PREVIEW */
    int pick;                         /* a transcriber's: ED_PICK_DEFAULT, _FILL or _MANUAL */
    const char *needs;                /* the lowest pktito that loads its files; NULL: any */
    const ed_edition *editions;
    int n_editions;
    const char *by;                   /* who the model is by: its vendor */
    const char *released;             /* the day or month its checkpoint was published,
                                         "2025-08" or "2025-08-14"; NULL: not written */
    const char *family;               /* its files' architecture, as pk_model_caps.family:
                                         what it can be asked, without loading it; NULL: not written */
    const char *const *languages;     /* a transcriber's, NULL-ended; NULL: not said */
    const char *const *withheld;      /* those of languages it is not offered for: ed_best
                                         never starts on it there (models.json's withheld
                                         says why); NULL-ended, NULL: none */
    const char *const *picked[2];     /* the languages models.json's picks start a computer
                                         ([ED_COMPUTER]) and a phone ([ED_PHONE]) on it in,
                                         NULL-ended; NULL: none */
    const ed_measured *measured;      /* a row a language it was measured in */
    int n_measured;
} ed_model;

/* core/catalog.c, written from models.json by tools/catalog.py */
extern const char ed_base[];
extern const ed_model ed_catalog[];
extern const int ed_n_models;

/* a device as the rule sees it: its system (as Rust's std::env::consts::OS
 * names them), its version, QNN's name for its NPU ("" for none), its
 * logical CPUs (0 for not known), and whether a transcriber left to choose
 * runs on its GPU (pk_gpu_info.asr) */
typedef struct {
    char system[16];
    int os[2];
    char qnn[64];
    int cores;
    int gpu;
} ed_device;

/* A computer with fewer logical CPUs than this, no GPU a transcriber runs
 * on, and only the CPU edition of its pick starts on a phone's pick: the
 * smaller model, as a phone does. Peter, 2026-12-10: the 2B runs on a Pi 5
 * or a four-core laptop, only slower, so it stays one choice away (and
 * the app says so); a Mac's Neural Engine, a Snapdragon X's QNN or a GPU
 * runs it at 230x and more (gpu/CLIMB.md: RTX 5090 236x, GB10 232x on
 * AliceBench chapter 1), and any of them keeps the computer's pick. */
#define ED_SMALL_CORES 8

/* How well e fits d: 3 Core ML on a system at its floor or later, or QNN
 * for d's chip exactly; 2 QNN for another chip of the same Hexagon with no
 * more VTCM, on one of e's systems; 1 the CPU's, always; 0 none */
int ed_fit(const ed_edition *e, const ed_device *d);

/* a's order against b's, as versions: "0.9.10" is above "0.9.8". <0, 0 or
 * >0, as strcmp */
int ed_version_cmp(const char *a, const char *b);

/* Whether e may run: never what needs a newer pktito than this one
 * (PKTITO_VERSION), nor an edition that is a preview itself; a preview
 * model's editions only where named, its file given outright (-m). */
int ed_may(const ed_model *m, const ed_edition *e, int named);

/* m's edition for d: of the editions ed_may lets run and can_run takes
 * (NULL for all), the one that fits best. Two at the top is the catalog's
 * mistake (tests/editioncheck looks for one), and the first is taken. NULL
 * when none may: a preview model not named, or one too new. */
const ed_edition *ed_choose(const ed_model *m, const ed_device *d, int (*can_run)(const ed_edition *), int named);

/* Error rates closer than this are one rate to ed_best: 0.1 point, where
 * the sampling error of LibriSpeech test-clean's 52,576 words at 2% is
 * 0.06 (sqrt(p (1 - p) / n)). */
#define ED_BEST_SPREAD 0.001

/* The transcriber for a language on d, of catalog's n models.
 *
 * First the measured pick: where models.json's picks name a model for the
 * language and d's class (ED_COMPUTER, ED_PHONE), and that model is one
 * of the n and has an edition ed_choose gives unnamed, that model; a
 * computer small by ED_SMALL_CORES takes the phone's pick instead, where
 * there is one and it can run. The
 * picks are PickBench's (~/pktito-share/pickbench, REPORT-phase1.md and
 * REPORT-phase2.md; Peter, 2026-12-10): each model run on every kind of
 * recording a language has (English nine: read, second-language,
 * meetings, noise, long, phone, songs, numbers, podcasts; German read and
 * parliament), its errors the mean over them, each kind counting equally;
 * the smallest download first, and a model 1.5x larger or more taken over
 * it only for 20% fewer errors, or clearly fewer bad failures (the 95%
 * ranges apart). The mean of each model's rate over the best one's was
 * tried and dropped: one easy read cell decided Japanese with it, the
 * conversation cell a tie.
 *
 * On a phone the 2B runs under 20x real time, so nano for every language
 * it lists. On a computer, the 2B for Greek (6.98% against nano's 9.12%,
 * 23% fewer), Polish (4.58% against 6.38%), Chinese (8.46% CER against
 * 14.52%), and by bad failures Arabic (12.76% of recordings against
 * 16.04%) and Portuguese (11.77% against 17.83%); nano for English (the
 * 2B's 8% fewer under the bar), German, Spanish, French, Italian, Dutch,
 * Japanese, Korean and Vietnamese (4-15% fewer). Parakeet v3 and Ultra
 * are out for Greek, at ~35% errors and a bad failure in half the
 * recordings, and that is the model's own: NeMo's v3 drops word-final ς
 * as pktito's does, word for word (checked 2026-12-10). The fifteen other
 * European languages only Parakeet lists (bg cs da et fi hr hu lt lv mt
 * ro ru sk sl sv): Ultra everywhere, 0.8-5.5 points under v3 in each.
 *
 * Every other language, and one whose pick cannot run here (not among the
 * n, as piquito-c's models found; too new; no edition for d), keeps the
 * rule PickBench replaces until it measures them. Among the models of
 * one pick (ED_PICK_*) that list the language and have an edition
 * ed_choose gives unnamed (so no preview, and none too new): the lowest
 * measured error rate; of those within ED_BEST_SPREAD of it, the smallest
 * download (the chosen edition's files), then the lower rate, then the
 * first. Where none has a row for the language: the one that
 * lists the most languages, then the latest released (a model with no
 * date before any with one), then the smallest download, then the first.
 * The release comes before the size because Parakeet Ultra and v3 list
 * the same 25 languages in files 128 bytes apart (models.json,
 * 2026-12-08), and Ultra, the later, has the lower rate in each of the
 * nine they were measured in.
 *
 * The default models' best, unless no default model lists the language or
 * the fill models' best has a row lower than its; a manual model only
 * where neither lists it. NULL where no model lists it.
 *
 * Peter, 2026-12-09 (PKT-58, PKT-59), for that rule: Parakeet is the
 * default and Cohere's nano the fill. On FLEURS dev (2026-12-08,
 * docs/COHERE.md) nano is lower than Parakeet Ultra in each of the eight
 * other languages both list, from Polish (5.61% against 5.71%) to Greek
 * (8.40% against 33.50%); on LibriSpeech test-clean v2 stays English's at
 * 1.92% against 1.96%. The two run at one speed on the M4 Pro and evo1
 * (AliceBench chapter 1, 2026-12-09: nano 291x and 364x on the CPU, v2
 * 260x and 378x), and a phone's NPU gave v2 the lead: the S24, 207x
 * against 158x. Equal rates leave the default, so a language goes to the
 * fill only on what it measures. */
const ed_model *ed_best(const ed_model *catalog, int n, const char *language, const ed_device *d,
                        int (*can_run)(const ed_edition *));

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
 * logical CPUs, and QNN's chip where qnn_chip is given and finds one. gpu
 * is left 0: core/ does not open Vulkan, so the caller sets it from
 * pk_gpu_describe where it matters (cores under ED_SMALL_CORES) */
void ed_this_device(ed_device *d, int (*qnn_chip)(char *chip, unsigned cap));

#endif
