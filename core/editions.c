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
        return d->gpu > 1 ? 4 : 1;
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

int ed_units(const ed_model *m, const char *language) {
    for (int i = 0; i < m->n_everyday; i++)
        if (!strcmp(m->everyday[i].language, language))
            return m->everyday[i].units;
    return 0;
}

int ed_class(const ed_edition *e, const ed_device *d) {
    if (e->kind == ED_COREML)
        return ED_NPU_COREML;
    if (e->kind == ED_QNN)
        return ED_NPU_QNN;
    if (!strcmp(d->system, "android") || !strcmp(d->system, "ios"))
        return ED_CPU_PHONE;
    if (d->gpu)
        return ED_GPU;
    if (d->arm && strcmp(d->system, "macos") && !d->qnn[0])
        return ED_CPU_SMALL;
    return d->cores <= 0 || d->cores >= ED_SMALL_CORES ? ED_CPU_COMPUTER : ED_CPU_SMALL;
}

double ed_speed(const ed_model *m, const ed_edition *e, const ed_device *d) {
    if (e->kind != ED_CPU && e->fast_memory && d->memory && d->memory < e->fast_memory)
        return 0;
    if (e->kind == ED_CPU)
        for (int i = 0; i < d->n_probed; i++)
            if (d->probed[i].x > 0 && !strcmp(d->probed[i].model, m->name))
                return d->probed[i].x;
    return m->speed[ed_class(e, d)];
}

int ed_bolts(const ed_model *m, const ed_edition *e, const ed_device *d) {
    const double x = ed_speed(m, e, d);
    return x >= ED_BOLT_3 ? 3 : x >= ED_BOLT_2 ? 2 : 1;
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

/* a candidate of ed_best's: a model, the edition d runs it from, that
 * edition's download, and its speed and bolts here */
typedef struct {
    const ed_model *m;
    const ed_edition *e;
    uint64_t bytes;
    double x;
    int bolts;                        /* ed_bolts', which "runs well" asks */
    int shown;                        /* the bolts the list shows: ed_best's tie-break */
} candidate;

/* the languages of the n_languages m is offered for, as bits read from the
 * first, the first language the highest bit */
static uint64_t covers(const ed_model *m, const char *const *languages, int n_languages) {
    uint64_t has = 0;
    for (int k = 0; k < n_languages; k++)
        if (ed_offers(m, languages[k]))
            has |= (uint64_t)1 << (ED_MAX_LANGUAGES - 1 - k);
    return has;
}

/* The fastest at ed_speed of the transcribers d may run an edition of
 * unasked that are offered for one of the languages, the rows a list draws
 * bolts on, where the probe has run on d (d->probed): what the bolts the
 * list shows are counted beside (pk_probe_bolts). 0 where it has not, and
 * pk_probe_bolts counts as ed_bolts does. */
static double list_max(const ed_model *catalog, int n, const char *const *languages, int n_languages,
                       const ed_device *d, int (*can_run)(const ed_edition *)) {
    double max_x = 0;
    for (int i = 0; d->n_probed && i < n; i++) {
        const ed_model *m = &catalog[i];
        const ed_edition *e = m->task == ED_TRANSCRIBE ? ed_choose(m, d, can_run, 0) : NULL;
        if (e && covers(m, languages, n_languages) && ed_speed(m, e, d) > max_x)
            max_x = ed_speed(m, e, d);
    }
    return max_x;
}

/* m as a candidate of ed_best's, where it transcribes, d may run an edition
 * of it unasked, and it covers want, its bolts in the list counted beside
 * max_x (list_max): 1, or 0 */
static int candidate_of(const ed_model *m, const char *const *languages, int n_languages, uint64_t want,
                        const ed_device *d, int (*can_run)(const ed_edition *), double max_x,
                        candidate *c) {
    if (m->task != ED_TRANSCRIBE)
        return 0;
    const ed_edition *e = ed_choose(m, d, can_run, 0);
    if (!e || covers(m, languages, n_languages) != want)
        return 0;
    const double x = ed_speed(m, e, d);
    *c = (candidate){ m, e, download(e), x, ed_bolts(m, e, d), pk_probe_bolts(x, max_x) };
    return 1;
}

/* a's accuracy against b's in the languages of want: the units in the
 * first of them, then their sum (the mean, the count being the same) over
 * the others. >0 where a is the more accurate, 0 where they are level */
static int accuracy(const ed_model *a, const ed_model *b, const char *const *languages, int n_languages,
                    uint64_t want) {
    int first = 1, sa = 0, sb = 0;
    for (int k = 0; k < n_languages; k++) {
        if (!(want >> (ED_MAX_LANGUAGES - 1 - k) & 1))
            continue;
        const int ua = ed_units(a, languages[k]), ub = ed_units(b, languages[k]);
        if (first && ua != ub)
            return (ua > ub) - (ua < ub);
        if (!first)
            sa += ua, sb += ub;
        first = 0;
    }
    return (sa > sb) - (sa < sb);
}

/* Whether two downloads are one size to ed_best (ED_SAME_SIZE) */
static int same_size(uint64_t a, uint64_t b) {
    const uint64_t lo = a < b ? a : b, hi = a < b ? b : a;
    return (double)(hi - lo) <= ED_SAME_SIZE * (double)lo;
}

/* Whether c comes before b in ed_best's order: where both run well, the
 * more accurate, then the more bolts the list shows; where neither does (well 0), the
 * faster, then the more accurate; then the smaller download, then, one
 * size, the later released. 1, or 0 where b stays */
static int before(const candidate *c, const candidate *b, const char *const *languages, int n_languages,
                  uint64_t want, int well) {
    const int a = accuracy(c->m, b->m, languages, n_languages, want);
    if (!well && c->x != b->x)
        return c->x > b->x;
    if (a)
        return a > 0;
    if (well && c->shown != b->shown)
        return c->shown > b->shown;
    if (!same_size(c->bytes, b->bytes))
        return c->bytes < b->bytes;
    return newer(c->m->released, b->m->released) > 0;
}

ed_pick ed_best(const ed_model *catalog, int n, const char *const *languages, int n_languages,
                const ed_device *d, int (*can_run)(const ed_edition *)) {
    ed_pick pick = { NULL, ED_WHY_ONLY, 0 };
    if (n_languages < 1 || n_languages > ED_MAX_LANGUAGES)
        return pick;
    /* the languages each model covers, as bits read from the first: the
     * highest count, then the highest bits, is the set every candidate covers */
    uint64_t want = 0;
    int want_count = 0;
    for (int i = 0; i < n; i++) {
        const ed_model *m = &catalog[i];
        if (m->task != ED_TRANSCRIBE || !ed_choose(m, d, can_run, 0))
            continue;
        const uint64_t has = covers(m, languages, n_languages);
        int count = 0;
        for (uint64_t b = has; b; b &= b - 1)
            count++;
        if (count > want_count || (count == want_count && has > want))
            want = has, want_count = count;
    }
    if (!want_count)
        return pick;
    /* of those that cover it, the ones that run well here, or all where
     * none does; of those the first in before's order, which where none
     * runs well puts the fastest first */
    const double max_x = list_max(catalog, n, languages, n_languages, d, can_run);
    candidate c, best = { 0 };
    int any_well = 0, count = 0;
    for (int i = 0; i < n; i++)
        if (candidate_of(&catalog[i], languages, n_languages, want, d, can_run, max_x, &c))
            any_well |= c.bolts >= ED_RUNS_WELL, count++;
    for (int i = 0; i < n; i++)
        if (candidate_of(&catalog[i], languages, n_languages, want, d, can_run, max_x, &c)
            && (!any_well || c.bolts >= ED_RUNS_WELL)
            && (!best.m || before(&c, &best, languages, n_languages, want, any_well)))
            best = c;
    /* and why: the only one; one more accurate and slower, left out as
     * slow or, where none runs well, behind it; else what set it before the
     * closest of the others: one as accurate and as fast and larger, one as
     * accurate and slower (left out as slow, or kept), or none, the most
     * accurate: one more accurate would have been best, or slow_better,
     * so one alike but for its release (same_size), which says nothing,
     * leaves the pick the most accurate jointly. Speed is the bolts the
     * list shows where some run well, so that the reason agrees with the
     * bolts beside it, and the times real time where none does. */
    int slow_better = 0, level = 0, level_slower = 0;
    for (int i = 0; count > 1 && i < n; i++) {
        if (&catalog[i] == best.m
            || !candidate_of(&catalog[i], languages, n_languages, want, d, can_run, max_x, &c))
            continue;
        const int a = accuracy(c.m, best.m, languages, n_languages, want);
        const int slower = any_well ? c.shown < best.shown : c.x < best.x;
        if (a > 0)
            slow_better = 1;
        else if (!a && !slower && !same_size(c.bytes, best.bytes))
            level = 1;
        else if (!a && slower)
            level_slower = 1;
    }
    const int why = count == 1     ? ED_WHY_ONLY
                    : slow_better  ? (any_well ? ED_WHY_RUNS_WELL : ED_WHY_FASTEST)
                    : level        ? ED_WHY_SMALLER
                    : level_slower ? ED_WHY_FASTER
                                   : ED_WHY_ACCURATE;
    pick.model = best.m;
    pick.why = why;
    for (int k = 0; k < n_languages; k++)
        if (!ed_offers(best.m, languages[k]))
            pick.lacks |= (uint64_t)1 << k;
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
#if defined(__aarch64__) || defined(_M_ARM64)
    d->arm = 1;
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
