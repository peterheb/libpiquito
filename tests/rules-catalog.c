/* tests/editions-rules.json as C, for piquito-c (core/editions.h): written by
 * tools/catalog.py, which make check-python holds this file to. Edit
 * tests/editions-rules.json and run python3 tools/catalog.py, not this. */
#include "editions.h"

#include <stddef.h>

const char ed_rules_base[] = "https://example.invalid/";

static const char *const on_android[] = { "android", NULL };

static const ed_edition model0[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-preview-npu.pkf", 1000u, "0000000000000000000000000000000000000000000000000000000000000001" },
    },
    {
        .id = "qnn-sm8750",
        .about = "the S25's NPU",
        .kind = ED_QNN,
        .status = ED_STABLE,
        .chip = "69,79,8,1,0",
        .systems = on_android,
        .model = { "rules-preview-npu-slim.pkf", 2000u, "0000000000000000000000000000000000000000000000000000000000000002" },
        .encoder = { "rules-preview-npu-sm8750.qnn", 3000u, "0000000000000000000000000000000000000000000000000000000000000003" },
    },
    {
        .id = "qnn-sm8650",
        .about = "the S24's NPU, a preview",
        .kind = ED_QNN,
        .status = ED_PREVIEW,
        .chip = "57,75,8,1,0",
        .systems = on_android,
        .model = { "rules-preview-npu-slim.pkf", 2000u, "0000000000000000000000000000000000000000000000000000000000000002" },
        .encoder = { "rules-preview-npu-sm8650.qnn", 5000u, "0000000000000000000000000000000000000000000000000000000000000005" },
    },
};

static const ed_edition model1[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-too-new-npu.pkf", 6000u, "0000000000000000000000000000000000000000000000000000000000000006" },
    },
    {
        .id = "qnn-sm8750",
        .about = "the S25's NPU",
        .kind = ED_QNN,
        .status = ED_STABLE,
        .chip = "69,79,8,1,0",
        .systems = on_android,
        .model = { "rules-too-new-npu-slim.pkf", 7000u, "0000000000000000000000000000000000000000000000000000000000000007" },
        .encoder = { "rules-too-new-npu-sm8750.qnn", 8000u, "0000000000000000000000000000000000000000000000000000000000000008" },
    },
    {
        .id = "qnn-sm8650",
        .about = "the S24's NPU, for a later pktito",
        .kind = ED_QNN,
        .status = ED_STABLE,
        .needs = "99.0.0",
        .chip = "57,75,8,1,0",
        .systems = on_android,
        .model = { "rules-too-new-npu-slim.pkf", 7000u, "0000000000000000000000000000000000000000000000000000000000000007" },
        .encoder = { "rules-too-new-npu-sm8650.qnn", 10000u, "000000000000000000000000000000000000000000000000000000000000000a" },
    },
};

static const ed_edition model2[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-preview-model.pkf", 11000u, "000000000000000000000000000000000000000000000000000000000000000b" },
    },
};

static const ed_edition model3[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-en.pkf", 600u, "62555147553d48105d787046742233099f3a62c92a0d2c0ada26a1790ee86d19" },
    },
};

static const ed_edition model4[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-many.pkf", 700u, "f8f94a32590a00234f3ad1245fff1488b6509990f1cbccdefda0e4dcd1876e3f" },
    },
};

static const ed_edition model5[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-small.pkf", 300u, "21b7f8a8ee64ba7b9b5faec7c8ce381279b3d051dd8b5cbba0f1922c34648f6a" },
    },
};

static const ed_edition model6[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-norows.pkf", 900u, "27eb27e369df6ad1b6ee8df4b850210fae0b95502417256f81b5e0207690e322" },
    },
};

static const ed_edition model7[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-norows-small.pkf", 100u, "5fc5f09785ff1bf85cd537fefecb7d7003371e5b7d6b14a4a3b5932b9fc2c600" },
    },
};

static const ed_edition model8[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-preview.pkf", 50u, "097fafb1386fbe39cd335ae7c410ba8c332e3628b50eae70470fd7e47408a3a0" },
    },
};

static const ed_edition model9[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .needs = "99.0.0",
        .model = { "rules-best-too-new.pkf", 50u, "ff94c1ccc5399c77d4d41624731e36385b2c32f66d354e552ac808a2ce1a87bb" },
    },
};

static const ed_edition model10[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-fill.pkf", 900u, "d49b4ebccf0208b397991758001109673e250c69a8bcafdb8047a459ef333a18" },
    },
};

static const ed_edition model11[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-manual.pkf", 100u, "6c15f560e3e0623bc941055592c6387e79f3c0701d4e485af3a797f82d77d4ac" },
    },
};

static const ed_edition model12[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-pick-measured.pkf", 800u, "07c50f02acd1005f72cfedc4bd33de5343ddaf172c73102ade741bd90a924da8" },
    },
};

static const ed_edition model13[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-pick-other.pkf", 200u, "6541c5fdba98b9a95fe683e134f1b022d9f79f5c4c53b43d4ada13ab30afc3ba" },
    },
};

static const char *const languages3[] = { "en", NULL };
static const ed_measured measured3[] = {
    { "en", 0.0192, 0, "a made-up set", "2026-12-08", "cpu" },
};
static const char *const languages4[] = { "en", "de", "fr", NULL };
static const ed_measured measured4[] = {
    { "de", 0.0574, 0, "a made-up set", "2026-12-08", "cpu" },
    { "en", 0.0216, 0, "a made-up set", "2026-12-08", "cpu" },
};
static const char *const languages5[] = { "en", "de", "cs", NULL };
static const ed_measured measured5[] = {
    { "de", 0.05, 0, "a made-up set", "2026-12-08", "cpu" },
    { "en", 0.0199, 0, "a made-up set", "2026-12-08", "cpu" },
};
static const char *const languages6[] = { "en", "de", "fr", "it", "et", NULL };
static const char *const withheld6[] = { "et", NULL };
static const char *const languages7[] = { "it", "pl", "cs", NULL };
static const char *const languages8[] = { "de", "it", "pl", "sv", NULL };
static const ed_measured measured8[] = {
    { "de", 0.01, 0, "a made-up set", "2026-12-08", "cpu" },
};
static const char *const languages9[] = { "de", "it", "pl", "sv", "fi", NULL };
static const char *const computer9[] = { "pl", NULL };
static const ed_measured measured9[] = {
    { "de", 0.02, 0, "a made-up set", "2026-12-08", "cpu" },
};
static const char *const languages10[] = { "en", "de", "ja", "ko", NULL };
static const ed_measured measured10[] = {
    { "de", 0.025, 0, "a made-up set", "2026-12-08", "cpu" },
    { "en", 0.0199, 0, "a made-up set", "2026-12-08", "cpu" },
};
static const char *const languages11[] = { "ja", "ru", NULL };
static const ed_measured measured11[] = {
    { "ja", 0.001, 0, "a made-up set", "2026-12-08", "cpu" },
};
static const char *const languages12[] = { "da", "hu", NULL };
static const char *const computer12[] = { "da", NULL };
static const char *const phone12[] = { "hu", NULL };
static const char *const languages13[] = { "da", "hu", "ro", "et", NULL };

const ed_model ed_rules_catalog[] = {
    {
        .name = "rules-preview-npu",
        .about = "a stable model whose S24 edition is preview, not yet run there",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model0,
        .n_editions = 3,
        .by = "no one",
        .released = NULL,
        .family = NULL,
    },
    {
        .name = "rules-too-new-npu",
        .about = "a stable model whose S24 edition needs a pktito no one has",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model1,
        .n_editions = 3,
        .by = "no one",
        .released = NULL,
        .family = NULL,
    },
    {
        .name = "rules-preview-model",
        .about = "a preview model: its CPU edition is never chosen",
        .task = ED_TRANSCRIBE,
        .status = ED_PREVIEW,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model2,
        .n_editions = 1,
        .by = "no one",
        .released = NULL,
        .family = NULL,
    },
    {
        .name = "rules-best-en",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model3,
        .n_editions = 1,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages3,
        .measured = measured3,
        .n_measured = 1,
    },
    {
        .name = "rules-best-many",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model4,
        .n_editions = 1,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages4,
        .measured = measured4,
        .n_measured = 2,
    },
    {
        .name = "rules-best-small",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model5,
        .n_editions = 1,
        .by = "nobody",
        .released = "2026-02",
        .family = "parakeet-tdt",
        .languages = languages5,
        .measured = measured5,
        .n_measured = 2,
    },
    {
        .name = "rules-best-norows",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model6,
        .n_editions = 1,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages6,
        .withheld = withheld6,
    },
    {
        .name = "rules-best-norows-small",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model7,
        .n_editions = 1,
        .by = "nobody",
        .released = "2025-08-14",
        .family = "parakeet-tdt",
        .languages = languages7,
    },
    {
        .name = "rules-best-preview",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_PREVIEW,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model8,
        .n_editions = 1,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages8,
        .measured = measured8,
        .n_measured = 1,
    },
    {
        .name = "rules-best-too-new",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_DEFAULT,
        .needs = "99.0.0",
        .editions = model9,
        .n_editions = 1,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages9,
        .picked = { computer9, NULL },
        .measured = measured9,
        .n_measured = 1,
    },
    {
        .name = "rules-best-fill",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_FILL,
        .needs = NULL,
        .editions = model10,
        .n_editions = 1,
        .by = "nobody",
        .released = "2026-02",
        .family = "parakeet-tdt",
        .languages = languages10,
        .measured = measured10,
        .n_measured = 2,
    },
    {
        .name = "rules-best-manual",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_MANUAL,
        .needs = NULL,
        .editions = model11,
        .n_editions = 1,
        .by = "nobody",
        .released = "2026-02",
        .family = "parakeet-tdt",
        .languages = languages11,
        .measured = measured11,
        .n_measured = 1,
    },
    {
        .name = "rules-pick-measured",
        .about = "a made-up model for ed_best's picks",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model12,
        .n_editions = 1,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages12,
        .picked = { computer12, phone12 },
    },
    {
        .name = "rules-pick-other",
        .about = "a made-up model for ed_best's picks",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .pick = ED_PICK_DEFAULT,
        .needs = NULL,
        .editions = model13,
        .n_editions = 1,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages13,
    },
};
const int ed_rules_n_models = 14;
