/* tests/editions.tsv's devices through core/editions.c: each gets the
 * edition of each model the file says it does ("-": none), and none has
 * two editions of one model at the top, which would leave the choice to
 * the catalog's order. tests/editions-rules.tsv does the same for the
 * made-up models of tests/editions-rules.json (tests/rules-catalog.c),
 * whose preview and too-new editions hold choose() to its rules. The
 * order of versions, and what naming a model lifts, are checked on
 * literal cases, which no catalog's entries go stale against. The Piquito
 * app's cargo test reads the same files.
 *
 * And ed_best, the transcriber for the languages someone speaks:
 * tests/best.tsv's rows on models.json, tests/best-rules.tsv's on the
 * made-up models, whose rates, sizes, languages and editions hold each
 * clause of the rule.
 *
 *     tests/editioncheck tests/editions.tsv
 *     tests/editioncheck --best tests/best.tsv
 *     tests/editioncheck --best-rules tests/best-rules.tsv */
#include "editions.h"
#include "piquito.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_COLS 16

extern const ed_model ed_rules_catalog[];
extern const int ed_rules_n_models;

/* the model of that name in models.json, else in the rules' catalog */
static const ed_model *model(const char *name) {
    const ed_model *m = ed_find(name);
    for (int i = 0; !m && i < ed_rules_n_models; i++)
        if (!strcmp(ed_rules_catalog[i].name, name))
            m = &ed_rules_catalog[i];
    return m;
}

/* ed_version_cmp on pairs whose order is known: 1, or 0 having said
 * which was wrong */
static int versions(void) {
    static const struct { const char *a, *b; int order; } pairs[] = {
        { "0.9.10", "0.9.8", 1 },  { "0.10.0", "0.9.6", 1 }, { "0.9.6", "0.9.6", 0 },
        { "0.9.8", "0.9.10", -1 }, { "1.0.0", "0.99.99", 1 }, { "0.9", "0.9.0", 0 },
        { "99.0.0", PIQUITO_VERSION, 1 },
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof pairs / sizeof *pairs; i++) {
        const int c = ed_version_cmp(pairs[i].a, pairs[i].b), got = (c > 0) - (c < 0);
        if (got != pairs[i].order) {
            printf("editioncheck: FAIL - %s against %s orders %d, not %d\n", pairs[i].a, pairs[i].b, got,
                   pairs[i].order);
            ok = 0;
        }
    }
    return ok;
}

/* What naming a model lifts, on the rules' catalog: its own preview, and
 * nothing of an edition's, neither a preview nor a newer libpiquito's. piquito-c
 * names a model when -m gives its file; the tables are of the unnamed. 1,
 * or 0 having said which was wrong */
static int named(void) {
    static const struct { const char *model, *qnn, *id[2]; } cases[] = {
        /* the model, the device's NPU, its edition unnamed and named */
        { "rules-preview-model", "", { "-", "cpu" } },
        { "rules-preview-model", "69,79,8,1,0", { "-", "cpu" } },
        { "rules-preview-npu", "57,75,8,1,0", { "cpu", "cpu" } },
        { "rules-too-new-npu", "57,75,8,1,0", { "cpu", "cpu" } },
        { "rules-preview-npu", "69,79,8,1,0", { "qnn-sm8750", "qnn-sm8750" } },
    };
    int ok = 1;
    for (size_t i = 0; i < sizeof cases / sizeof *cases; i++) {
        const ed_model *m = model(cases[i].model);
        ed_device d = { .system = "android", .os = { 36, 0 } };
        snprintf(d.qnn, sizeof d.qnn, "%s", cases[i].qnn);
        for (int n = 0; n < 2; n++) {
            const ed_edition *e = m ? ed_choose(m, &d, NULL, n) : NULL;
            const char *got = !m ? "no such model" : e ? e->id : "-";
            if (strcmp(got, cases[i].id[n])) {
                printf("editioncheck: FAIL - %s %s, on an Android with %s: %s, not %s\n", cases[i].model,
                       n ? "named" : "unnamed", d.qnn[0] ? d.qnn : "no NPU", got, cases[i].id[n]);
                ok = 0;
            }
        }
    }
    return ok;
}

/* ed_aligner on the rules' catalog: a recognizer that names an aligner
 * has it, one that names none has none, and an aligner is never a
 * language's transcriber. 1, or 0 having said which was wrong */
static int aligners(void) {
    const ed_model *asr = model("rules-aligned"), *al = model("rules-aligner"), *plain = model("rules-best-small");
    const ed_device d = { .system = "linux" };
    int ok = asr && al && plain && al->task == ED_ALIGN
             && ed_aligner(ed_rules_catalog, ed_rules_n_models, asr) == al
             && !ed_aligner(ed_rules_catalog, ed_rules_n_models, plain)
             && !ed_aligner(ed_rules_catalog, ed_rules_n_models, al);
    for (int i = 0; ok && al->languages && al->languages[i]; i++)
        ok = ed_best(ed_rules_catalog, ed_rules_n_models, &al->languages[i], 1, &d, NULL).model != al;
    if (!ok)
        printf("editioncheck: FAIL - the rules' aligner: not rules-aligned's, or another's, or a transcriber\n");
    return ok;
}

/* line's tab-separated fields, in place: how many */
static int fields(char *line, char *f[MAX_COLS]) {
    int n = 0;
    line[strcspn(line, "\r\n")] = 0;
    for (char *s = line; n < MAX_COLS; s++) {
        f[n++] = s;
        if (!(s = strchr(s, '\t')))
            break;
        *s = 0;
    }
    return n;
}

/* a table of languages (comma-separated, the first the one spoken most),
 * system, os, qnn, cores ("-" not known), gpu ("gpu" or "-"), memory in
 * GiB ("-" not known), then what ed_best gives over catalog's n models:
 * the model, the language that took it to a larger one and the languages
 * it lacks ("-" for none of each). 0, 1 having said which rows were wrong,
 * or 2 */
static int best(const char *path, const ed_model *catalog, int n) {
    FILE *in = fopen(path, "r");
    char line[1024], *f[MAX_COLS];
    int rows = 0, bad = 0, head = 0;
    while (in && fgets(line, sizeof line, in)) {
        if (line[0] == '#' || line[0] == '\n')
            continue;
        if (fields(line, f) != 10) {
            fprintf(stderr, "editioncheck: %s: a line of the wrong width: %s\n", path, f[0]);
            return 2;
        }
        if (!head++)
            continue;
        ed_device d;
        memset(&d, 0, sizeof d);
        snprintf(d.system, sizeof d.system, "%s", f[1]);
        if (sscanf(f[2], "%d.%d", &d.os[0], &d.os[1]) != 2) {
            fprintf(stderr, "editioncheck: %s: os %s is not major.minor\n", path, f[2]);
            return 2;
        }
        snprintf(d.qnn, sizeof d.qnn, "%s", strcmp(f[3], "-") ? f[3] : "");
        d.cores = strcmp(f[4], "-") ? atoi(f[4]) : 0;
        d.gpu = !strcmp(f[5], "gpu");
        d.memory = strcmp(f[6], "-") ? atoi(f[6]) : 0;
        char list[256], *langs[ED_MAX_LANGUAGES];
        int nl = 0;
        snprintf(list, sizeof list, "%s", f[0]);
        for (char *t = strtok(list, ","); t && nl < ED_MAX_LANGUAGES; t = strtok(NULL, ","))
            langs[nl++] = t;
        const ed_pick p = ed_best(catalog, n, (const char *const *)langs, nl, &d, NULL);
        char lacks[256] = "";
        for (int k = 0; k < nl; k++)
            if (p.lacks >> k & 1)
                snprintf(lacks + strlen(lacks), sizeof lacks - strlen(lacks), "%s%s", lacks[0] ? "," : "", langs[k]);
        const char *got[3] = { p.model ? p.model->name : "-", p.larger_for >= 0 ? langs[p.larger_for] : "-",
                               lacks[0] ? lacks : "-" };
        rows++;
        if (strcmp(got[0], f[7]) || strcmp(got[1], f[8]) || strcmp(got[2], f[9])) {
            printf("editioncheck: FAIL - %s on %s %s (qnn %s, cores %s, %s, memory %s): %s for %s lacking %s, not %s "
                   "for %s lacking %s\n",
                   f[0], f[1], f[2], f[3], f[4], f[5], f[6], got[0], got[1], got[2], f[7], f[8], f[9]);
            bad++;
        }
    }
    if (in)
        fclose(in);
    if (!rows) {
        fprintf(stderr, "editioncheck: %s: no rows\n", path);
        return 2;
    }
    if (!bad)
        printf("editioncheck: %d languages and devices, each one's transcriber as %s says\n", rows, path);
    return bad ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc == 3 && !strcmp(argv[1], "--best"))
        return best(argv[2], ed_catalog, ed_n_models);
    if (argc == 3 && !strcmp(argv[1], "--best-rules")) {
        const int rc = best(argv[2], ed_rules_catalog, ed_rules_n_models);
        return rc ? rc : !aligners();
    }
    FILE *in = argc == 2 ? fopen(argv[1], "r") : NULL;
    if (!in) {
        fprintf(stderr, "usage: editioncheck tests/editions.tsv | --best tests/best.tsv | --best-rules tests/best-rules.tsv\n");
        return 2;
    }
    char line[1024], head[1024], *h[MAX_COLS] = { 0 }, *f[MAX_COLS];
    int nh = 0, devices = 0, bad = 0;
    while (fgets(line, sizeof line, in)) {
        if (line[0] == '#' || line[0] == '\n')
            continue;
        if (!nh) {
            memcpy(head, line, sizeof head);
            nh = fields(head, h);
            if (nh < 5 || strcmp(h[0], "device")) {
                fprintf(stderr, "editioncheck: no header line\n");
                return 2;
            }
            for (int c = 4; c < nh; c++)
                if (!model(h[c])) {
                    fprintf(stderr, "editioncheck: no model %s in models.json or tests/editions-rules.json\n", h[c]);
                    return 2;
                }
            continue;
        }
        if (fields(line, f) != nh) {
            fprintf(stderr, "editioncheck: a line of the wrong width: %s\n", f[0]);
            return 2;
        }
        ed_device d;
        memset(&d, 0, sizeof d);
        snprintf(d.system, sizeof d.system, "%s", f[1]);
        if (sscanf(f[2], "%d.%d", &d.os[0], &d.os[1]) != 2) {
            fprintf(stderr, "editioncheck: %s: os %s is not major.minor\n", f[0], f[2]);
            return 2;
        }
        snprintf(d.qnn, sizeof d.qnn, "%s", strcmp(f[3], "-") ? f[3] : "");
        devices++;
        for (int c = 4; c < nh; c++) {
            const ed_model *m = model(h[c]);
            int top = 0, at_top = 0;
            for (int i = 0; i < m->n_editions; i++) {
                if (!ed_may(m, &m->editions[i], 0))
                    continue;
                const int fit = ed_fit(&m->editions[i], &d);
                if (fit > top)
                    top = fit, at_top = 0;
                at_top += fit && fit == top;
            }
            const ed_edition *e = ed_choose(m, &d, NULL, 0);
            const char *got = e ? e->id : "-";
            if (at_top > 1 || (e && at_top != 1)) {
                printf("editioncheck: FAIL - %s: %d editions of %s fit at %d\n", f[0], at_top, m->name, top);
                bad++;
            } else if (strcmp(got, f[c])) {
                printf("editioncheck: FAIL - %s: %s's %s, not %s\n", f[0], m->name, got, f[c]);
                bad++;
            }
        }
    }
    fclose(in);
    if (!devices) {
        fprintf(stderr, "editioncheck: no devices\n");
        return 2;
    }
    if (!versions())
        bad++;
    if (!named())
        bad++;
    if (!bad)
        printf("editioncheck: %d devices, each model's edition as %s says, no ties; versions in order; "
               "naming a model lifts its preview alone\n",
               devices, argv[1]);
    return bad ? 1 : 0;
}
