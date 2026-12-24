/* The editions of each model, as models.json catalogs them: the files one
 * kind of hardware runs a model from, and the rule that picks one for a
 * device (fit, choose), the same as the Piquito app's editions.rs. piquito-c's
 * `models` and its slim model's encoder come from here. tests/editions.tsv
 * holds both implementations to the same answers. Not the library's:
 * core/piquito.h has none of it. */
#ifndef PK_EDITIONS_H
#define PK_EDITIONS_H

#include <stdint.h>

/* the library's bolt thresholds (PK_PROBE_BOLT_3, PK_PROBE_BOLT_2) and the
 * lists' rule, pk_probe_bolts */
#include "probe.h"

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
 * recordings, and its accuracy there as the apps draw it: written by
 * tools/catalog.py --everyday from the set's tools/everyday.py, never by
 * hand. ed_best recommends by the units. */
typedef struct {
    const char *language;
    double rate;                      /* errors over the words, or characters for ja, zh
                                         and ko, each recording's counted up to its words:
                                         0.1071 is 10.71 in 100 */
    double sure;                      /* the part of its gap to the language's most
                                         accurate model the recordings are sure of: the
                                         5th percentile of a paired bootstrap of its rate
                                         less the best's, a fraction; 0 for the best */
    int units;                        /* 5 less the lines of 1, 2.5, 5 and 10 errors in 100
                                         that sure is over: 1 to 5 */
} ed_rate;

/* The classes of device a model's speed is measured on (models.json's
 * speed, by these names): an NPU, Core ML's or QNN's; and for the CPU's
 * edition, a computer whose GPU a transcriber runs on (pk_gpu_info.asr), a
 * computer of ED_SMALL_CORES logical CPUs or more, a smaller one (or an
 * Arm one that is not a Mac and has no NPU QNN runs on), and a phone.
 * ed_class says which a device's edition is of. */
enum { ED_NPU_COREML, ED_NPU_QNN, ED_GPU, ED_CPU_COMPUTER, ED_CPU_SMALL, ED_CPU_PHONE, ED_N_CLASSES };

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
    double speed[ED_N_CLASSES];       /* a transcriber's real-time factor on each class of
                                         device: a CPU class's slowest device measured, an
                                         NPU's reference device (ed_speed), or an estimate
                                         models.json marks as one; 0: none, as for an NPU it
                                         has no edition for */
} ed_model;

/* core/catalog.c, written from models.json by tools/catalog.py */
extern const char ed_base[];
extern const char ed_everyday_by[], ed_everyday_at[];  /* what measured the everyday rates, and when */
extern const ed_model ed_catalog[];
extern const int ed_n_models;

/* A transcriber's speed measured on this device, as times real time: the
 * speed probe's estimate (core/probe.h, pk_probe_est.x: the GPU's where
 * one is adopted and the model fits it, else the CPU's). */
typedef struct {
    const char *model;                /* the catalog's name */
    double x;
} ed_probed;

/* a device as the rule sees it: its system (as Rust's std::env::consts::OS
 * names them), its version, QNN's name for its NPU ("" for none), its
 * logical CPUs (0 for not known), whether they are Arm's (aarch64), whether
 * a transcriber left to choose runs on its GPU (pk_gpu_info.asr: 1 it does,
 * 2 and outruns this machine's NPU), its
 * memory in GiB as it reports it, rounded down (0 for not known), and the
 * speeds the probe measured here (n_probed of them, none where it has not
 * run), which ed_speed takes over models.json's for the CPU's editions */
typedef struct {
    char system[16];
    int os[2];
    char qnn[64];
    int cores;
    int arm;
    int gpu;
    int memory;
    const ed_probed *probed;
    int n_probed;
} ed_device;

/* A computer with this many logical CPUs or more is of the class
 * cpu-computer, one with fewer cpu-small (ED_CPU_COMPUTER, ED_CPU_SMALL).
 * The slowest computer measured of 8 is a Surface Pro 8 (i7-1185G7: 4
 * cores, 8 threads), at 80.6x with nano on AliceBench, and the computer
 * class's figures are its. The small class's are a Pi 5's (nano 21.7x,
 * Ultra 15.8x, the 2B 5.3x), and the estimates the others' measured
 * ratios to them give; a Pi 3B+, at 1.8x with nano, is below what the
 * apps are for. An Arm computer that is not a Mac, with no GPU a
 * transcriber runs on and no NPU QNN runs on, is of the small class
 * whatever its count: the 7c's eight cores are little ones, and no such
 * computer has been measured against the Surface (models.json's speed has
 * each figure's record). */
#define ED_SMALL_CORES 8

/* How well e fits d: 3 Core ML on a system at its floor or later, or QNN
 * for d's chip exactly; 2 QNN for another chip of the same Hexagon with no
 * more VTCM, on one of e's systems; 1 the CPU's, always, and 4 where a GPU
 * that outruns the NPU runs it (d->gpu 2); 0 none */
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
 * ed_best, which then takes the later released: Parakeet Ultra's download
 * is 256 bytes larger than v3's on the CPU and 3,653 smaller on Core ML
 * (models.json), too little to choose between them by. */
#define ED_SAME_SIZE 0.01

/* A model's speed on a device as bolts: 3 at ED_BOLT_3 times real time or
 * more (an hour in a minute), 2 at ED_BOLT_2 or more (an hour in three
 * minutes), else 1: the library's own, which its speed probe counts by.
 * ED_RUNS_WELL bolts or more run well here, which ed_best asks before it
 * asks which is the most accurate. */
#define ED_BOLT_3 PK_PROBE_BOLT_3
#define ED_BOLT_2 PK_PROBE_BOLT_2
#define ED_RUNS_WELL 2

/* The class of device d's edition e is of (ED_NPU_COREML ... ED_CPU_PHONE):
 * an NPU edition's own; the CPU's on Android and iOS a phone's; else a
 * GPU's where d's runs a transcriber; a small one's on an Arm computer
 * that is not a Mac and has no NPU QNN runs on; then a computer's where d
 * has ED_SMALL_CORES or more, or does not say (0), and a small one's. */
int ed_class(const ed_edition *e, const ed_device *d);

/* m's speed on d from e, the edition d runs it from (ed_choose), as times
 * real time. For the CPU's edition, the probe's speed for m where d has
 * one (d->probed): a class's figure is its slowest device's, and the
 * probe tells the devices of a class apart, the M4 Pro's CPU running
 * GigaAM at 146x (piquito-c probe, 2026-12-20) where the computer class's
 * figure is the Surface Pro 8's 27.7x. Else models.json's figure for e's
 * class. An NPU's edition is not probed (docs/PROBE.md, "NPU path"): its
 * class's figure is one reference device's, the iPhone 16e for Core ML
 * and the Galaxy S24 Ultra for QNN, where models.json has it measured
 * there (models.json's speed names each figure's device). 0 where m has
 * none, and where e is an NPU's that asks more memory (fast_memory) than
 * d reports, whose speed there is not known. */
double ed_speed(const ed_model *m, const ed_edition *e, const ed_device *d);

/* m's bolts on d from e: ed_speed as ED_BOLT_3 and ED_BOLT_2 count it, 1
 * where it is 0. Absolute, so that "runs well" (ED_RUNS_WELL) means the
 * same on every device: ed_best asks it, and the lists' "slow". */
int ed_bolts(const ed_model *m, const ed_edition *e, const ed_device *d);

/* The bolts a list shows are the library's pk_probe_bolts (core/probe.h):
 * a model's ed_speed beside the fastest of the list's, the models offered
 * for one of the languages, where the speed probe has run, so that a Pi's
 * list is not all 1 bolt nor an M4 Pro's all 3; ed_bolts' where it has
 * not. */

/* m's accuracy units in a language, 1 to 5 (models.json's meter); 0 where
 * it has none. */
int ed_units(const ed_model *m, const char *language);

/* The most languages ed_best is asked about at once: lacks is a bit each,
 * and so is each model's cover of them. models.json offers 41 and an app
 * lets every one be chosen; 32 bits shifted past their width at the 33rd. */
#define ED_MAX_LANGUAGES 64

/* Why ed_best recommends its model, for an app to say in a sentence:
 * ED_WHY_ONLY, no other model is offered for the languages here;
 * ED_WHY_RUNS_WELL, a more accurate one is slow here and this one runs
 * well; ED_WHY_FASTEST, none runs well here, this one is the fastest, and
 * a more accurate one is slower; ED_WHY_ACCURATE, it is the most accurate
 * of those that run well (where none does, the fastest and the most
 * accurate); ED_WHY_FASTER, it is as accurate as another and faster;
 * ED_WHY_SMALLER, it is as accurate and as fast as another and the
 * smaller download. Faster and as fast are the bolts the list shows,
 * where some run well (ed_best). One the same size (ED_SAME_SIZE), behind it only by
 * its release, adds no reason of its own: Parakeet Ultra's CPU download is
 * 256 bytes larger than v3's, and "the smaller" would be false of it. Where
 * no other sets one, the pick is ED_WHY_ACCURATE, which is true of it: no
 * candidate is more accurate, so the two are the most accurate jointly. */
enum { ED_WHY_ONLY, ED_WHY_RUNS_WELL, ED_WHY_ACCURATE, ED_WHY_FASTER, ED_WHY_SMALLER, ED_WHY_FASTEST };

/* What ed_best recommends: the model, NULL where no model d may run is
 * offered for any of the languages; why (ED_WHY_*); and those of the
 * languages it is not offered for, bit i for languages[i] (0: it covers
 * them all). */
typedef struct {
    const ed_model *model;
    int why;
    uint64_t lacks;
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
 * Of those, the ones that run well here, ED_RUNS_WELL bolts or more
 * (ed_bolts, absolute, so that a recommendation is comfortable on this
 * device). Of those, the most accurate: the most units (ed_units) in
 * the first of the languages they cover, then the most over the others.
 * Then the most bolts the list shows (pk_probe_bolts beside the fastest
 * of the models offered for one of the languages, where the probe has run
 * on d; ed_bolts' where it has not), so that the reason line agrees with
 * the bolts beside it: on an M4 Pro's CPU the 2B at 83.5x has ed_bolts'
 * 3, as nano at 356.5x does, and nano's reason was "the smaller of the
 * fastest" beside the 2B's 1 bolt in the list; counted as the list counts,
 * nano is "the faster", and of 35 languages on four probed devices no
 * pick changed (tests/best.tsv's probed rows). Then the smaller download (the chosen edition's
 * files, ED_SAME_SIZE apart one size), then the later released (a model
 * with no date before any with one), then the first. Where none runs well,
 * the fastest (ed_speed), then the most accurate, then the smaller
 * download, the later released and the first: the most accurate there
 * would put the 2B, at 5.3x on a Pi 5, before nano's 21.7x for Chinese,
 * and an hour of speech at eleven minutes before three.
 *
 * Units count only the part of a model's gap to the language's most
 * accurate model that the everyday recordings are sure of, so equal units
 * perform about the same, and one clip or a redrawn set does not move
 * them: one clip's errors count up to its words (nano's 280 repeated
 * syllables in one Polish clip no longer cost it a unit on their own). On
 * models.json (2026-12-20) German has five models at 5 units, the 2B at
 * 4.76 errors in 100, GigaAM 5.61, nano 5.68 and Ultra 5.88, none surely
 * a point behind (0.59 to 0.87), and v3 at 4 (7.48, surely 2.02 behind);
 * in Chinese nano is 2.93 behind the 2B and surely 2.65, 3 units.
 *
 * Bolts here are ed_bolts': absolute, of ed_speed, which is the probe's
 * where it has run on d (d->probed) for the CPU's editions, so that a
 * strong computer's CPU or GPU runs well what its class's slowest device
 * does not; the figures below are models.json's, what a device the probe
 * has not run on is given, and there the bolts a list shows are these. A
 * CPU class's figure is its slowest device's, and an NPU's its reference
 * device's, the iPhone 16e for Core ML and the S24 for QNN (models.json's
 * speed has each figure's record). The 2B has 3 on Core ML (82.6x on the
 * 16e, Alice's first chapter, 2026-12-20; it was the M1 iPad Pro's 22.7x
 * over the whole book before), 2 on QNN (51.8x on the S24) and a GPU
 * (44.1x on a Surface Pro 8's Iris Xe), and 1 on a
 * computer's CPU (18.5x on the same Surface), a small computer's (5.3x on
 * a Pi 5) and a phone's (8.3x on the S24). GigaAM has 3 on Core ML (146x on
 * an iPhone 16e) and QNN (100.4x on the S24, of the four chips its graphs
 * ran on the X Elite slowest at 77.0x, the S25 131.6x, an X2 Elite 169.4x;
 * tools/qnn/CLIMB.md, 2026-12-19), 2 on a GPU (51.5x on the Surface's Iris
 * Xe) and a computer's CPU (27.7x on the same Surface, its swishes and
 * gates in the kernels: docs/GIGAAM.md), and 1 on a small computer's (8.5x
 * estimated) and a phone's (13.8x on the S24). On a small
 * computer nano has 2 (21.7x on a Pi 5) and every other model 1. An NPU
 * edition below its fast_memory counts 1: the 2B's Core ML edition asks
 * 7 GiB, the 8 GB iPhones and iPads, whose oldest chips are the M1 and the
 * A17 Pro; on the 16e it peaks at 2,468 MB with 1,173 MB of the app's
 * allowance left, room a 6 GB phone would not have.
 *
 * A phone's CPU figures are from cool starts, and a phone that is already
 * warm runs slower: Parakeet Ultra ran the whole book on the S24 at 25.4x
 * from 39.5 C and at 17.9x from 77 C, right after the 2B's 21 minutes
 * (docs/GIGAAM.md, "On a Galaxy S24 Ultra's CPU"). With Ultra at 1 bolt,
 * and v2 and v3, whose figures are its, a phone would be recommended the
 * same models: for Russian, Ultra is the faster of two that do not run
 * well, where now it is the one of two that runs well.
 *
 * On models.json that is nano for English, German, Spanish, French,
 * Italian, Dutch, Korean and Vietnamese everywhere (5 units, and the
 * fastest or smallest of those with 5); Haas for Japanese where it runs
 * well (5 units, as the 2B, and the smaller and faster), and nano on a small
 * computer's CPU, a Raspberry Pi 5's (4 units), where neither does; the 2B
 * for Chinese, Greek, Polish, Portuguese and Arabic where it runs well, and
 * nano elsewhere
 * (GigaAM for Portuguese on a 6 GB iPhone's Core ML and a computer's CPU,
 * 4 units to nano's 3); GigaAM for Russian and Romanian where it runs
 * well, Core ML, QNN, a GPU and a computer's CPU, and Ultra on a phone's
 * CPU and a small computer's; GigaAM alone for its eleven CIS languages;
 * Parakeet Ultra for the European languages only Parakeet lists, the size
 * of v3 and released later. Parakeet v3 and Ultra are not offered for
 * Greek, at ~35% errors and a bad failure in half the recordings, and
 * that is the model's own: NeMo's v3 drops word-final ς as libpiquito's
 * does, word for word (checked 2026-12-10); nor GigaAM for Dutch, where it
 * writes speaker labels no one said (models.json's withheld).
 * tests/best.tsv has the answer for each device.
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
 * logical CPUs, its memory, and QNN's chip where qnn_chip is given and
 * finds one. gpu is left 0: core/ does not open Vulkan, so the caller sets
 * it from pk_gpu_describe, on every computer, since the class of its CPU
 * editions (ed_class) depends on it */
void ed_this_device(ed_device *d, int (*qnn_chip)(char *chip, unsigned cap));

#endif
