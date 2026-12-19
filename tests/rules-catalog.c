/* tests/editions-rules.json as C, for piquito-c (core/editions.h): written by
 * tools/catalog.py, which make check-python holds this file to. Edit
 * tests/editions-rules.json and run python3 tools/catalog.py, not this. */
#include "editions.h"

#include <stddef.h>

const char ed_rules_base[] = "https://example.invalid/";
const char ed_rules_everyday_by[] = "a made-up bench";
const char ed_rules_everyday_at[] = "2026-12-10";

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
        .about = "the S24's NPU, for a later libpiquito",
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
        .model = { "rules-best-small.pkf", 300u, "21b7f8a8ee64ba7b9b5faec7c8ce381279b3d051dd8b5cbba0f1922c34648f6a" },
    },
};

static const ed_edition model4[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-same.pkf", 301u, "5551fcd52fc0f2bdbcf5fb2de85933ee4c11a658c66dc379aaa9bec24f503134" },
    },
};

static const ed_edition model5[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-big.pkf", 1000u, "9c7b63e8f3217fb1d0e59cea4ee9c203f9c7127e642339fe2e43fe6fb04cec37" },
    },
    {
        .id = "coreml",
        .about = "a made-up NPU",
        .kind = ED_COREML,
        .status = ED_STABLE,
        .fast_memory = 7,
        .macos = { 15, 0 },
        .ios = { 18, 0 },
        .model = { "rules-best-big-slim.pkf", 200u, "d08305fcacbd744a5d63021e541c379cf80b361908cf04a05a4354c8820657d4" },
        .encoder = { "rules-best-big.mlmodelc.aar", 900u, "0bbcee9f8d7f5eec7230fc195fcb116e813269a517c6ded8cde3e2ae41d9557b" },
    },
    {
        .id = "qnn-sm8750",
        .about = "a made-up NPU",
        .kind = ED_QNN,
        .status = ED_STABLE,
        .chip = "69,79,8,1,0",
        .systems = on_android,
        .model = { "rules-best-big-slim.pkf", 200u, "d08305fcacbd744a5d63021e541c379cf80b361908cf04a05a4354c8820657d4" },
        .encoder = { "rules-best-big-sm8750.qnn", 900u, "1296c21dea67f68a2493d9dc18f976a1e123f4886fba5bd5f37a180f8425e212" },
    },
};

static const ed_edition model6[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-bigger.pkf", 5000u, "e9c22daec5bdf247587041f0699de06b71e417cd13f8dd97255c220351787ec7" },
    },
};

static const ed_edition model7[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-cs-a.pkf", 200u, "6616d37a05b6cf6e6e7303b3ade977464c28539bbf1e07fb4e69aaa9aff9bf4a" },
    },
};

static const ed_edition model8[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-cs-b.pkf", 100u, "1bd895827f25cbc2e2e94d152e75c1a0d74ed1503e82a51533386b050bbb7bc3" },
    },
};

static const ed_edition model9[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-undated.pkf", 401u, "a5033d9046ad2d5e46ef6fd84f89a45d325fbb3f90ca0316055248532090f792" },
    },
};

static const ed_edition model10[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-older.pkf", 402u, "4be01ec52f47b929531d4d1040b7a79d1e7e180f02ef93b3f62f8cbbf236f8ac" },
    },
};

static const ed_edition model11[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-dated.pkf", 400u, "31774f86d5814c6fc515dfaa0ae82dc9d7a4ba9853c60eb80abd1ee82ff14792" },
    },
};

static const ed_edition model12[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-withholds.pkf", 50u, "104bf57289558b184450b1e0a77f110ac655f98a98f31ce222fb9fee41ad2347" },
    },
};

static const ed_edition model13[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-et.pkf", 900u, "77a5cb99a7257f20733d808e139b6d5bf151c615af302eb7043b27bd800d30be" },
    },
};

static const ed_edition model14[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-preview.pkf", 10u, "097fafb1386fbe39cd335ae7c410ba8c332e3628b50eae70470fd7e47408a3a0" },
    },
};

static const ed_edition model15[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .needs = "99.0.0",
        .model = { "rules-best-too-new.pkf", 10u, "ff94c1ccc5399c77d4d41624731e36385b2c32f66d354e552ac808a2ce1a87bb" },
    },
};

static const ed_edition model16[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-ja.pkf", 500u, "f8ca919ed25a549a15dd30c1fc028d03f2fd74ca179c8778244ee3e45839f453" },
    },
};

static const ed_edition model17[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-slow-a.pkf", 100u, "0000000000000000000000000000000000000000000000000000000000000064" },
    },
};

static const ed_edition model18[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-slow-b.pkf", 900u, "0000000000000000000000000000000000000000000000000000000000000065" },
    },
};

static const ed_edition model19[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-fast-a.pkf", 900u, "0000000000000000000000000000000000000000000000000000000000000066" },
    },
};

static const ed_edition model20[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-best-fast-b.pkf", 100u, "0000000000000000000000000000000000000000000000000000000000000067" },
    },
};

static const ed_edition model21[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-aligner.pkf", 400u, "443f4125f17d75f57eee9f4e86cfed04ee6ea8e149a4bfd3b95bc263716014c4" },
    },
};

static const ed_edition model22[] = {
    {
        .id = "cpu",
        .about = "any CPU",
        .kind = ED_CPU,
        .status = ED_STABLE,
        .model = { "rules-aligned.pkf", 400u, "dfdea674368f6b870b441f56577759561fffa5f85a0402790014179bdac7a663" },
    },
};

static const char *const languages3[] = { "en", "de", "fr", NULL };
static const ed_rate everyday3[] = {
    { "de", 0.08, 0.03, 3 },
    { "en", 0.1, 0.012, 4 },
    { "fr", 0.12, 0.03, 3 },
};
static const char *const languages4[] = { "en", "de", NULL };
static const ed_rate everyday4[] = {
    { "de", 0.079, 0.015, 4 },
    { "en", 0.098, 0.0, 5 },
};
static const char *const languages5[] = { "en", "de", "fr", NULL };
static const ed_rate everyday5[] = {
    { "de", 0.06, 0.005, 5 },
    { "en", 0.09, 0.0, 5 },
    { "fr", 0.105, 0.0, 5 },
};
static const char *const languages6[] = { "en", "de", NULL };
static const ed_rate everyday6[] = {
    { "de", 0.04, 0.0, 5 },
    { "en", 0.089, 0.0, 5 },
};
static const char *const languages7[] = { "cs", "pl", NULL };
static const char *const languages8[] = { "cs", "sv", NULL };
static const char *const languages9[] = { "it", NULL };
static const char *const languages10[] = { "it", NULL };
static const char *const languages11[] = { "it", NULL };
static const char *const languages12[] = { "et", "fi", NULL };
static const char *const withheld12[] = { "et", NULL };
static const char *const languages13[] = { "et", NULL };
static const char *const languages14[] = { "ja", NULL };
static const char *const languages15[] = { "ja", NULL };
static const char *const languages16[] = { "ja", NULL };
static const char *const languages17[] = { "lt", NULL };
static const ed_rate everyday17[] = {
    { "lt", 0.08, 0.03, 3 },
};
static const char *const languages18[] = { "lt", NULL };
static const ed_rate everyday18[] = {
    { "lt", 0.05, 0.0, 5 },
};
static const char *const languages19[] = { "lv", NULL };
static const ed_rate everyday19[] = {
    { "lv", 0.05, 0.0, 5 },
};
static const char *const languages20[] = { "lv", NULL };
static const ed_rate everyday20[] = {
    { "lv", 0.054000000000000006, 0.004, 5 },
};
static const char *const languages21[] = { "en", "de", NULL };
static const char *const languages22[] = { "en", "de", NULL };

const ed_model ed_rules_catalog[] = {
    {
        .name = "rules-preview-npu",
        .about = "a stable model whose S24 edition is preview, not yet run there",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model0,
        .n_editions = 3,
        .word_times_from = NULL,
        .by = "no one",
        .released = NULL,
        .family = NULL,
    },
    {
        .name = "rules-too-new-npu",
        .about = "a stable model whose S24 edition needs a libpiquito no one has",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model1,
        .n_editions = 3,
        .word_times_from = NULL,
        .by = "no one",
        .released = NULL,
        .family = NULL,
    },
    {
        .name = "rules-preview-model",
        .about = "a preview model: its CPU edition is never chosen",
        .task = ED_TRANSCRIBE,
        .status = ED_PREVIEW,
        .needs = NULL,
        .editions = model2,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "no one",
        .released = NULL,
        .family = NULL,
    },
    {
        .name = "rules-best-small",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model3,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = "2026-02",
        .family = "parakeet-tdt",
        .languages = languages3,
        .everyday = everyday3,
        .n_everyday = 3,
        .speed = { 0, 0, 200.0, 100.0, 30.0, 30.0 },
    },
    {
        .name = "rules-best-same",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model4,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages4,
        .everyday = everyday4,
        .n_everyday = 2,
        .speed = { 0, 0, 200.0, 100.0, 30.0, 30.0 },
    },
    {
        .name = "rules-best-big",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model5,
        .n_editions = 3,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages5,
        .everyday = everyday5,
        .n_everyday = 3,
        .speed = { 25.0, 70.0, 50.0, 15.0, 5.0, 5.0 },
    },
    {
        .name = "rules-best-bigger",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model6,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages6,
        .everyday = everyday6,
        .n_everyday = 2,
        .speed = { 0, 0, 25.0, 10.0, 2.0, 1.0 },
    },
    {
        .name = "rules-best-cs-a",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model7,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages7,
    },
    {
        .name = "rules-best-cs-b",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model8,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages8,
    },
    {
        .name = "rules-best-undated",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model9,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages9,
    },
    {
        .name = "rules-best-older",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model10,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = "2025-08-14",
        .family = "parakeet-tdt",
        .languages = languages10,
    },
    {
        .name = "rules-best-dated",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model11,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = "2026-02",
        .family = "parakeet-tdt",
        .languages = languages11,
    },
    {
        .name = "rules-best-withholds",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model12,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages12,
        .withheld = withheld12,
    },
    {
        .name = "rules-best-et",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model13,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages13,
    },
    {
        .name = "rules-best-preview",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_PREVIEW,
        .needs = NULL,
        .editions = model14,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages14,
    },
    {
        .name = "rules-best-too-new",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = "99.0.0",
        .editions = model15,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages15,
    },
    {
        .name = "rules-best-ja",
        .about = "a made-up model for ed_best's rules",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model16,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages16,
    },
    {
        .name = "rules-best-slow-a",
        .about = "a made-up model for ed_best's rules: Lithuanian, slow everywhere, the less accurate",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model17,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages17,
        .everyday = everyday17,
        .n_everyday = 1,
        .speed = { 0, 0, 10.0, 10.0, 10.0, 10.0 },
    },
    {
        .name = "rules-best-slow-b",
        .about = "a made-up model for ed_best's rules: Lithuanian, slow everywhere, the more accurate",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model18,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages18,
        .everyday = everyday18,
        .n_everyday = 1,
        .speed = { 0, 0, 15.0, 15.0, 15.0, 15.0 },
    },
    {
        .name = "rules-best-fast-a",
        .about = "a made-up model for ed_best's rules: Latvian, the faster on a computer",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model19,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages19,
        .everyday = everyday19,
        .n_everyday = 1,
        .speed = { 0, 0, 70.0, 70.0, 25.0, 25.0 },
    },
    {
        .name = "rules-best-fast-b",
        .about = "a made-up model for ed_best's rules: Latvian, the smaller",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model20,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "parakeet-tdt",
        .languages = languages20,
        .everyday = everyday20,
        .n_everyday = 1,
        .speed = { 0, 0, 30.0, 30.0, 25.0, 25.0 },
    },
    {
        .name = "rules-aligner",
        .about = "a made-up model for ed_aligner",
        .task = ED_ALIGN,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model21,
        .n_editions = 1,
        .word_times_from = NULL,
        .by = "nobody",
        .released = NULL,
        .family = "qwen3-asr",
        .languages = languages21,
    },
    {
        .name = "rules-aligned",
        .about = "a made-up model for ed_aligner",
        .task = ED_TRANSCRIBE,
        .status = ED_STABLE,
        .needs = NULL,
        .editions = model22,
        .n_editions = 1,
        .word_times_from = "rules-aligner",
        .by = "nobody",
        .released = NULL,
        .family = "qwen3-asr",
        .languages = languages22,
    },
};
const int ed_rules_n_models = 23;
