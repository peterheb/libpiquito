/* core/editions.h: which edition of a model a device runs, as the Piquito
 * app's editions.rs has it, and this machine as that rule sees it */
#include "editions.h"
#include "piquito.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef __APPLE__
#include <TargetConditionals.h>
#include <sys/sysctl.h>
#endif
#ifdef __ANDROID__
#include <sys/system_properties.h>
#endif
#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

/* a chip's five numbers in QNN's words (soc,arch,vtcm,dlbc,signed): 1, or
 * 0 for anything else */
static int numbers(const char *chip, unsigned long long n[5]) {
    for (int i = 0; i < 5; i++) {
        char *end;
        if (*chip < '0' || *chip > '9')
            return 0;
        n[i] = strtoull(chip, &end, 10);
        if (*end != (i < 4 ? ',' : '\0'))
            return 0;
        chip = end + 1;
    }
    return 1;
}

static int on(const char *const *systems, const char *system) {
    for (; systems && *systems; systems++)
        if (!strcmp(*systems, system))
            return 1;
    return 0;
}

static int at_least(const int os[2], const int floor[2]) {
    return os[0] > floor[0] || (os[0] == floor[0] && os[1] >= floor[1]);
}

int ed_fit(const ed_edition *e, const ed_device *d) {
    switch (e->kind) {
    case ED_CPU:
        return 1;
    case ED_COREML:
        if (!strcmp(d->system, "macos"))
            return at_least(d->os, e->macos) ? 3 : 0;
        if (!strcmp(d->system, "ios"))
            return at_least(d->os, e->ios) ? 3 : 0;
        return 0;
    case ED_QNN: {
        unsigned long long mine[5], its[5];
        if (!d->qnn[0] || !on(e->systems, d->system))
            return 0;
        if (!strcmp(d->qnn, e->chip))
            return 3;
        /* another SoC of the same Hexagon, whose graph needs no more VTCM
         * than this one has: snappy's QNN on Windows names no SoC
         * (2147483647,73,8,1,1) and runs the X1E80100's graph */
        return numbers(d->qnn, mine) && numbers(e->chip, its) && mine[1] == its[1] && its[2] <= mine[2] ? 2 : 0;
    }
    }
    return 0;
}

int ed_version_cmp(const char *a, const char *b) {
    while (*a || *b) {
        char *ea, *eb;
        const unsigned long x = strtoul(a, &ea, 10), y = strtoul(b, &eb, 10);
        if (x != y)
            return x < y ? -1 : 1;
        a = *ea == '.' ? ea + 1 : ea + strlen(ea);   /* "0.9" is "0.9.0", "1.0.0-rc.1" "1.0.0" */
        b = *eb == '.' ? eb + 1 : eb + strlen(eb);
    }
    return 0;
}

int ed_may(const ed_model *m, const ed_edition *e, int named) {
    if (e->needs && ed_version_cmp(e->needs, PIQUITO_VERSION) > 0)
        return 0;
    return e->status == ED_STABLE && (m->status == ED_STABLE || named);
}

const ed_edition *ed_choose(const ed_model *m, const ed_device *d, int (*can_run)(const ed_edition *), int named) {
    const ed_edition *top = NULL, *cpu = NULL;
    int best = 0;
    for (int i = 0; i < m->n_editions; i++) {
        const ed_edition *e = &m->editions[i];
        if (!ed_may(m, e, named))
            continue;
        if (e->kind == ED_CPU)
            cpu = e;
        if (can_run && !can_run(e))
            continue;
        const int f = ed_fit(e, d);
        if (f > best)
            best = f, top = e;
    }
    return top ? top : cpu;
}

const ed_model *ed_aligner(const ed_model *catalog, int n, const ed_model *m) {
    for (int i = 0; m->word_times_from && i < n; i++)
        if (catalog[i].task == ED_ALIGN && !strcmp(catalog[i].name, m->word_times_from))
            return &catalog[i];
    return NULL;
}

const ed_measured *ed_row(const ed_model *m, const char *language) {
    for (int i = 0; i < m->n_measured; i++)
        if (!strcmp(m->measured[i].language, language))
            return &m->measured[i];
    return NULL;
}

int ed_withholds(const ed_model *m, const char *language) {
    for (const char *const *w = m->withheld; w && *w; w++)
        if (!strcmp(*w, language))
            return 1;
    return 0;
}

int ed_offers(const ed_model *m, const char *language) {
    for (const char *const *l = m->languages; l && *l; l++)
        if (!strcmp(*l, language))
            return !ed_withholds(m, language);
    return 0;
}

double ed_everyday(const ed_model *m, const char *language) {
    for (int i = 0; i < m->n_everyday; i++)
        if (!strcmp(m->everyday[i].language, language))
            return m->everyday[i].rate;
    return -1;
}

static uint64_t download(const ed_edition *e) { return e->model.bytes + (e->encoder.file ? e->encoder.bytes : 0); }

/* Whether a was released after b: 1, -1 for before, 0 where they cannot
 * be told apart. A model with no date is before any with one; a month and
 * a day in it ("2025-08", "2025-08-14") are not told apart. */
static int newer(const char *a, const char *b) {
    if (!a || !b)
        return (a != NULL) - (b != NULL);
    const size_t la = strlen(a), lb = strlen(b);
    const int c = strncmp(a, b, la < lb ? la : lb);
    return (c > 0) - (c < 0);
}

/* a candidate of ed_best's: a model, the edition d runs it from, and that
 * edition's download */
typedef struct {
    const ed_model *m;
    const ed_edition *e;
    uint64_t bytes;
} candidate;

/* Whether c runs fast enough on d to be recommended over a smaller model:
 * an NPU's edition with the memory it asks, or the CPU's on a computer
 * that is not small (ED_SMALL_CORES) */
static int fast(const candidate *c, const ed_device *d) {
    if (c->e->kind != ED_CPU)
        return !c->e->fast_memory || !d->memory || d->memory >= c->e->fast_memory;
    if (!strcmp(d->system, "android") || !strcmp(d->system, "ios"))
        return 0;
    return d->gpu || d->cores <= 0 || d->cores >= ED_SMALL_CORES;
}

/* a's mean everyday rate against b's, over the languages both have one
 * for: <0 where a's is lower, 0 where they are equal or share none */
static int fewer(const candidate *a, const candidate *b, const char *const *languages, int n_languages) {
    double sa = 0, sb = 0;
    for (int i = 0; i < n_languages; i++) {
        const double ra = ed_everyday(a->m, languages[i]), rb = ed_everyday(b->m, languages[i]);
        if (ra >= 0 && rb >= 0)
            sa += ra, sb += rb;
    }
    return (sa > sb) - (sa < sb);
}

/* Whether two downloads are one size to ed_best (ED_SAME_SIZE) */
static int same_size(uint64_t a, uint64_t b) {
    const uint64_t lo = a < b ? a : b, hi = a < b ? b : a;
    return (double)(hi - lo) <= ED_SAME_SIZE * (double)lo;
}

/* The language of the n_languages in which big makes ED_STEP_UP fewer
 * errors than small, the most fewer where several do: its index, or -1 */
static int step_up(const candidate *small, const candidate *big, const char *const *languages, int n_languages) {
    int at = -1;
    double most = 0;
    for (int i = 0; i < n_languages; i++) {
        const double rs = ed_everyday(small->m, languages[i]), rb = ed_everyday(big->m, languages[i]);
        /* the rates are fractions written to four places: a step of exactly
         * 1.5 in 100 is 0.015 to within rounding, and counts */
        if (rs >= 0 && rb >= 0 && rs - rb >= ED_STEP_UP - 1e-9 && rs - rb > most)
            most = rs - rb, at = i;
    }
    return at;
}

ed_pick ed_best(const ed_model *catalog, int n, const char *const *languages, int n_languages,
                const ed_device *d, int (*can_run)(const ed_edition *)) {
    ed_pick pick = { NULL, -1, 0 };
    if (n_languages < 1 || n_languages > ED_MAX_LANGUAGES)
        return pick;
    /* the languages each model covers, as bits read from the first: the
     * highest count, then the highest bits, is the set every candidate covers */
    unsigned want = 0;
    int want_count = 0;
    for (int i = 0; i < n; i++) {
        const ed_model *m = &catalog[i];
        if (m->task != ED_TRANSCRIBE || !ed_choose(m, d, can_run, 0))
            continue;
        unsigned has = 0;
        int count = 0;
        for (int k = 0; k < n_languages; k++)
            if (ed_offers(m, languages[k]))
                has |= 1u << (ED_MAX_LANGUAGES - 1 - k), count++;
        if (count > want_count || (count == want_count && has > want))
            want = has, want_count = count;
    }
    if (!want_count)
        return pick;
    /* the smallest of those that cover it, by the rules above */
    candidate best = { 0 };
    for (int i = 0; i < n; i++) {
        const ed_model *m = &catalog[i];
        if (m->task != ED_TRANSCRIBE)
            continue;
        const ed_edition *e = ed_choose(m, d, can_run, 0);
        unsigned has = 0;
        for (int k = 0; e && k < n_languages; k++)
            if (ed_offers(m, languages[k]))
                has |= 1u << (ED_MAX_LANGUAGES - 1 - k);
        if (!e || has != want)
            continue;
        const candidate c = { m, e, download(e) };
        int better;
        if (!best.m)
            better = 1;
        else if (!same_size(c.bytes, best.bytes))
            better = c.bytes < best.bytes;
        else {
            const int f = fewer(&c, &best, languages, n_languages);
            better = f ? f < 0 : newer(m->released, best.m->released) > 0;
        }
        if (better)
            best = c;
    }
    /* then a larger one that makes enough fewer errors and runs fast here,
     * the smallest such, again from there until none does */
    for (;;) {
        candidate next = { 0 };
        int next_for = -1;
        for (int i = 0; i < n; i++) {
            const ed_model *m = &catalog[i];
            if (m->task != ED_TRANSCRIBE || m == best.m)
                continue;
            const ed_edition *e = ed_choose(m, d, can_run, 0);
            unsigned has = 0;
            for (int k = 0; e && k < n_languages; k++)
                if (ed_offers(m, languages[k]))
                    has |= 1u << (ED_MAX_LANGUAGES - 1 - k);
            if (!e || has != want)
                continue;
            const candidate c = { m, e, download(e) };
            if (c.bytes <= best.bytes || same_size(c.bytes, best.bytes) || !fast(&c, d))
                continue;
            const int at = step_up(&best, &c, languages, n_languages);
            if (at < 0)
                continue;
            int better;     /* the smallest, by the same rules as the first */
            if (!next.m)
                better = 1;
            else if (!same_size(c.bytes, next.bytes))
                better = c.bytes < next.bytes;
            else {
                const int f = fewer(&c, &next, languages, n_languages);
                better = f ? f < 0 : newer(m->released, next.m->released) > 0;
            }
            if (better)
                next = c, next_for = at;
        }
        if (!next.m)
            break;
        best = next, pick.larger_for = next_for;
    }
    pick.model = best.m;
    for (int k = 0; k < n_languages; k++)
        if (!ed_offers(best.m, languages[k]))
            pick.lacks |= 1u << k;
    return pick;
}

const ed_edition *ed_cpu(const ed_model *m) {
    for (int i = 0; i < m->n_editions; i++)
        if (m->editions[i].kind == ED_CPU)
            return &m->editions[i];
    return NULL;
}

const ed_model *ed_find(const char *name) {
    for (int i = 0; i < ed_n_models; i++)
        if (!strcmp(ed_catalog[i].name, name))
            return &ed_catalog[i];
    return NULL;
}

void ed_this_device(ed_device *d, int (*qnn_chip)(char *chip, unsigned cap)) {
    memset(d, 0, sizeof *d);
#if defined(__APPLE__) && TARGET_OS_IPHONE
    const char *system = "ios";
#elif defined(__APPLE__)
    const char *system = "macos";
#elif defined(__ANDROID__)
    const char *system = "android";
#elif defined(_WIN32)
    const char *system = "windows";
#elif defined(__linux__)
    const char *system = "linux";
#else
    const char *system = "other";
#endif
    snprintf(d->system, sizeof d->system, "%s", system);
#ifdef __APPLE__
    /* "26.4.1": the major and minor are what Core ML's floors compare */
    char v[32];
    size_t n = sizeof v;
    if (!sysctlbyname("kern.osproductversion", v, &n, NULL, 0))
        sscanf(v, "%d.%d", &d->os[0], &d->os[1]);
#elif defined(__ANDROID__)
    char v[PROP_VALUE_MAX];
    if (__system_property_get("ro.build.version.sdk", v) > 0)
        d->os[0] = atoi(v);
#endif
#ifdef _WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    d->cores = (int)si.dwNumberOfProcessors;
#elif defined(_SC_NPROCESSORS_ONLN)
    const long cores = sysconf(_SC_NPROCESSORS_ONLN);
    d->cores = cores > 0 ? (int)cores : 0;
#endif
    /* the memory the system reports, in GiB rounded down: an 8 GB iPhone
     * or iPad reports a little under 8 (the 16e 8,095 MB, the M1 iPad Pro
     * 7,904), so a floor of 7 holds them and not the 6 GB ones */
    unsigned long long bytes = 0;
#ifdef __APPLE__
    size_t bn = sizeof bytes;
    if (sysctlbyname("hw.memsize", &bytes, &bn, NULL, 0))
        bytes = 0;
#elif defined(_WIN32)
    MEMORYSTATUSEX ms = { .dwLength = sizeof ms };
    if (GlobalMemoryStatusEx(&ms))
        bytes = ms.ullTotalPhys;
#elif defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = sysconf(_SC_PHYS_PAGES), page = sysconf(_SC_PAGESIZE);
    if (pages > 0 && page > 0)
        bytes = (unsigned long long)pages * (unsigned long long)page;
#endif
    d->memory = (int)(bytes >> 30);
    if (qnn_chip && qnn_chip(d->qnn, sizeof d->qnn))
        d->qnn[0] = 0;
}
