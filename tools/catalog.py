"""models.json as core/catalog.c, the table piquito-c reads (core/editions.h).

models.json catalogs the model files models.piquito.net serves, and the
hardware each edition of a model runs on. The Piquito app builds its own
catalog from the same file. This checks the file against the rules both
read it by, and writes it out as C. It does the same for
tests/editions-rules.json, a made-up catalog that tests/editions-rules.tsv
holds choose()'s rules to:

    python3 tools/catalog.py           write core/catalog.c and tests/rules-catalog.c
    python3 tools/catalog.py --check   change nothing; exit 1 if either isn't its
                                       JSON, or a JSON breaks a rule
    python3 tools/catalog.py --measured MODEL LANGUAGE wer|cer RATE SET DATE EDITION
                                       write MODEL's row for LANGUAGE in models.json
                                       (RATE a fraction: 0.0192), then the C; a
                                       measuring tool's to call, with what it measured
    python3 tools/catalog.py --everyday AGGREGATE BY DATE
                                       write each transcriber's everyday rates, sure
                                       gaps and units in models.json from an internal
                                       set's aggregate table (language, model, wer, sure
                                       and units columns, as its tools/everyday.py
                                       writes them; its model ids short: cohere-nano),
                                       with what measured them and the day, then the C

A model has:
- a name;
- its task: transcribe, diarize, embed (a speaker embedder: a voice as
  numbers, piquito-c embed) or align (a forced aligner: the word times of
  a recognizer that names it in word_times.from, pk_asr_use_aligner);
- its status: stable, offered by default, or preview, which piquito-c
  models --all lists and piquito-c runs only when it is named;
- what it needs: the lowest libpiquito that loads its files (absent: any);
- an about line;
- the languages a transcriber writes (absent: any), as its files list them;
- withheld, those of them it is not offered for, each with the measurement
  that says why: a first run never starts on it there and Manage models
  does not list it for them, but it runs on them when named (absent: none);
- announce, for a transcriber a release adds: the app version it came in
  (since), the languages of its offered ones the app's start screen
  names it to, once, where it is more accurate than the model in use in
  the person's first language and they last ran an earlier version, and
  why, the measurement each was chosen by (absent: it is never named
  there). Chosen by hand a release at a time, so that a new model is
  announced only where it is sure to be better;
- released, the day or month its vendor published the checkpoint
  (2025-08 or 2025-08-14; absent: not written), which a converter cannot
  know and a person writes once;
- family, its files' architecture as the .pkf header names it (absent: not
  written), so an app knows what a model can be asked without loading it;
- measured, a row a language: the error rate the model's files were
  measured at (wer, or cer over characters; a fraction), the set, the day
  (at) and the edition it was measured on. --measured writes a row; a
  language with none was not measured;
- everyday, a transcriber's error rate in each language on recordings of
  everyday speech (a fraction), from the measurement the file's everyday
  block names, each recording's errors counted up to its words;
- meter, its accuracy in each of those languages as the apps draw it, from
  the same measurement: sure, the part of its gap to the language's most
  accurate model the recordings are sure of (a fraction: the 5th
  percentile of a paired bootstrap of its rate less the best's, 0 for the
  best), and units, 5 less the lines of 1, 2.5, 5 and 10 errors in 100
  that sure is over. core/editions.c's ed_best recommends by the units;
- speed, a transcriber's real-time factor on each class of device
  (core/editions.h's ed_class: npu-coreml, npu-qnn, gpu, cpu-computer,
  cpu-small, cpu-phone): for a CPU class the slowest device measured in
  it, for an NPU class its reference device, the iPhone 16e for Core ML
  and the Galaxy S24 Ultra for QNN, where the model is measured there
  (the speed probe tells a CPU class's devices apart, docs/PROBE.md, and
  probes no NPU): x, and the
  device (on) and the record (from), or in place of those two, estimated,
  how it was estimated where nothing was measured. The four classes of
  the CPU's edition, and the NPU's class of each NPU edition it has,
  every stable transcriber of models.json has; elsewhere absent is not
  measured, which ed_best counts as slow;
- its credit, which the apps' About shows (the Piquito app, About, Models): who
  it is by, its licence and the licence's page, its source page, what
  Piquito changed of it (absent: nothing; int8: weights rounded to int8),
  and a notice its licence asks to be kept, as MIT's copyright line
  (absent: none);
- the models its files include, each with a name, a task and a credit: the
  voice detector in a transcriber's .pkf (absent: none);
- its editions. An edition may carry a status and needs of its own: less
  stable than its model's, or needing more, never the reverse; and
  fast_memory, the memory in GiB a device must report for ed_best to give
  the edition its class's speed (absent: any): below it the edition counts
  as slow, and runs when asked.

Beside the models, everyday: what measured the models' everyday rates and
the day (an internal set of everyday recordings). --everyday writes
the rates, the meters and the block from the set's aggregate table, never
a hand.

The rules:
- A transcriber has one CPU edition, its whole .pkf named after it. Every
  other edition is the model's slim file and an encoder: a Core ML archive
  (.mlmodelc.aar) or a QNN graph (.qnn). A diarizer, an embedder and an
  aligner have the CPU edition alone.
- A transcriber's word_times.from is an aligner of this catalog, of its
  own family where both say theirs.
- An edition's id appears in its model once.
- A file is its bytes and a SHA-256, the same wherever its name appears.
- A QNN chip is five numbers, with the systems it runs on. A QNN edition
  carries a check: the SHA-256 of piquito-c's transcript of
  tools/qnn/check.wav (its plain output, a sentence a line) with that graph,
  on the chip it was compiled for. Another chip of the same Hexagon (ed_fit
  2) gives that graph's bytes too where it runs it well (tools/qnn/CLIMB.md,
  the V73 and V81 pairs of 2026-12-13); the apps hold such a chip to the
  check before its first run there, and run the CPU's edition where it
  fails, crashes or hangs.
- A language is one core/ knows: core/langwords.h's, or one
  core/language.c tells by its script.
- A measured row is of a language the model lists and an edition it has,
  and every model's row for a language is of the same set, so that two
  rows compare.
- An everyday rate is a transcriber's, of a language it lists, and the
  file's everyday block says what measured it and when. Its meter has the
  same languages, and units that are its sure gap's.
- Where models/ holds one of a model's .pkf files, its metadata must agree:
  its licence and card with license and source, its languages with
  languages, and its header's architecture with family.

Which edition fits which device is core/editions.c's to say, and
tests/editioncheck's to check, against tests/editions.tsv and
tests/editions-rules.tsv. Python's standard library and nothing else."""

import json
import pathlib
import re
import struct
import sys

TOP = pathlib.Path(__file__).resolve().parent.parent
CATALOGS = [  # (source, C file, the C names' prefix)
    (TOP / "models.json", TOP / "core" / "catalog.c", "ed_"),
    (
        TOP / "tests" / "editions-rules.json",
        TOP / "tests" / "rules-catalog.c",
        "ed_rules_",
    ),
]
MODELS = TOP / "models"
SYSTEMS = {"android", "windows", "linux", "macos", "ios"}
TASKS = ("transcribe", "diarize", "embed", "align")
VOICES = {"diarize": "a diarizer", "embed": "an embedder"}  # the tasks that hear voices
CPU_ONLY = {**VOICES, "align": "an aligner"}  # the tasks with the CPU's edition alone
STATUSES = ("stable", "preview")
CHANGES = ("int8",)
# the classes of device a speed is measured on, in core/editions.h's
# order (ed_class), and the edition kind each NPU class is of
CLASSES = ("npu-coreml", "npu-qnn", "gpu", "cpu-computer", "cpu-small", "cpu-phone")
CPU_CLASSES = CLASSES[2:]
NPU_CLASS = {"coreml": "npu-coreml", "qnn": "npu-qnn"}
# the lines of a meter: a sure gap over each, in errors in 100, costs a unit
LINES = (1.0, 2.5, 5.0, 10.0)


def units_of(sure):
    """a meter's units for a sure gap (a fraction written to four places):
    5 less the lines it is over, in points to two places, as tools/everyday.py
    counts them, so that a gap of exactly 0.0100 is not over 1"""
    return 5 - sum(round(sure * 100, 2) > b for b in LINES)


PKF_MAGIC = b"PKF\x01"


def version(v):
    """ "0.9.10" as (0, 9, 10), which orders as versions do; a pre-release,
    "1.0.0-rc.1", as its release (core/piquito.h, PIQUITO_VERSION)"""
    return tuple(int(x) for x in v.split("-")[0].split("."))


def languages_core():
    """the language codes core/ knows: core/langwords.h's PK_LANG_CODES,
    told by their words, those core/language.c tells by their script (ko,
    ar, ja, zh, vi, ka, hy), and those its ALPHABETS tell by their letters
    (be, kk, ky, tt, ba, tg, az, tk, uz)"""
    h = (TOP / "core" / "langwords.h").read_text(encoding="utf-8")
    table = re.search(r"PK_LANG_CODES\[\] = \{([^}]*)\}", h)
    c = (TOP / "core" / "language.c").read_text(encoding="utf-8")
    alphabets = re.search(r"ALPHABETS\[\] = \{(.*?)\n\};", c, re.S)
    return (
        set(re.findall(r'"([a-z]+)"', table.group(1)))
        | set(re.findall(r'(?:return|\?|:) "([a-z]{2})"', c))
        | set(re.findall(r'\{ "([a-z]{2})",', alphabets.group(1)))
    )


def pkf_meta(path):
    """a .pkf's metadata: core/pkf.h's header gives where its key\\0value\\0
    pairs are, and names its architecture, here as the key "arch" """
    with open(path, "rb") as f:
        h = f.read(256)
        if len(h) < 160 or h[:4] != PKF_MAGIC:
            return None
        off, size = struct.unpack_from("<QQ", h, 144)
        f.seek(off)
        raw = f.read(size)
    p = raw.split(b"\0")
    meta = {p[i].decode(): p[i + 1].decode() for i in range(0, len(p) - 1, 2)}
    meta["arch"] = h[8:40].split(b"\0")[0].decode()
    return meta


def check(d, src, langs):
    def fail(why):
        sys.exit(f"{src}: {why}")

    def credit(m, where):
        """m's credit, a model's or an included model's: what About shows."""
        if not m.get("by"):
            fail(f"{where}: no by, who it is by")
        if not re.fullmatch(r"[A-Za-z0-9.-]+", m.get("license", "")):
            fail(f"{where}: license {m.get('license')!r}, a licence's short name")
        for key, what in (
            ("license_url", "the licence's page"),
            ("source", "the checkpoint's page"),
        ):
            if not m.get(key, "").startswith("https://"):
                fail(f"{where}: {key} {m.get(key)!r}, {what}")
        if m.get("changes", "int8") not in CHANGES:
            fail(f"{where}: changes {m.get('changes')!r}, not one of {CHANGES}")

    def part(p, where, suffix):
        if set(p) - {"file", "bytes", "sha256", "made"} or not {
            "file",
            "bytes",
            "sha256",
        } <= set(p):
            fail(f"{where}: a file is file, bytes, sha256 and made")
        if not isinstance(p["bytes"], int) or p["bytes"] <= 0:
            fail(f"{where}: bytes {p['bytes']!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", p["sha256"]):
            fail(f"{where}: sha256 {p['sha256']!r}")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", p["file"]) or not p["file"].endswith(
            suffix
        ):
            fail(f"{where}: {p['file']!r} isn't a {suffix} file")

    def needs(v, where):
        if v is not None and not (
            isinstance(v, str) and re.fullmatch(r"\d+\.\d+\.\d+", v)
        ):
            fail(f"{where}: needs {v!r} isn't a version, major.minor.patch")

    if not d.get("base", "").startswith("https://") or not d["base"].endswith("/"):
        fail(f"base {d.get('base')!r}")
    files = {}  # a file's name is one file wherever it appears
    for m in d["models"]:
        for e in m["editions"]:
            for p in (e.get("model"), e.get("encoder")):
                if p and files.setdefault(p["file"], (p["bytes"], p["sha256"])) != (
                    p["bytes"],
                    p["sha256"],
                ):
                    fail(
                        f"{p['file']}: two files of one name, by their bytes or SHA-256"
                    )
    names = [m["name"] for m in d["models"]]
    if len(set(names)) != len(names):
        fail("a model's name twice")
    sets = {}  # a language's rows are of one set, whichever model's
    for m in d["models"]:
        name = m["name"]
        if not re.fullmatch(r"[a-z0-9.-]+", name):
            fail(f"{name!r}: a name is [a-z0-9.-]")
        if m.get("task") not in TASKS:
            fail(f"{name}: task {m.get('task')!r}, not one of {TASKS}")
        if m.get("status") not in STATUSES:
            fail(f"{name}: status {m.get('status')!r}, not one of {STATUSES}")
        needs(m.get("needs"), name)
        if "pick" in m:
            fail(f"{name}: pick is gone: ed_best recommends by the everyday rates")
        if not m.get("about"):
            fail(f"{name}: no about")
        if "languages" in m and (not m["languages"] or set(m["languages"]) - langs):
            fail(
                f"{name}: languages {m['languages']!r}, not those core/language.c knows"
            )
        withheld = m.get("withheld", {})
        if not isinstance(withheld, dict) or set(withheld) - set(
            m.get("languages", [])
        ):
            fail(f"{name}: withheld {withheld!r}, not some of its languages")
        if any(not isinstance(why, str) or not why for why in withheld.values()):
            fail(f"{name}: a withheld language says why")
        if withheld and set(withheld) == set(m["languages"]):
            fail(f"{name}: every language withheld")
        if "announce" in m:
            a = m["announce"]
            where = f"{name}: announce"
            if not isinstance(a, dict) or set(a) != {"since", "languages", "why"}:
                fail(f"{where}: since, languages and why")
            if m["task"] != "transcribe":
                fail(f"{where}: a transcriber's alone")
            if not (
                isinstance(a["since"], str)
                and re.fullmatch(r"\d+\.\d+\.\d+", a["since"])
            ):
                fail(
                    f"{where}: since {a['since']!r} isn't a version, major.minor.patch"
                )
            offered = set(m.get("languages", [])) - set(withheld)
            if (
                not isinstance(a["languages"], list)
                or not a["languages"]
                or len(set(a["languages"])) != len(a["languages"])
                or set(a["languages"]) - offered
            ):
                fail(
                    f"{where}: languages {a['languages']!r}, not some it is offered for"
                )
            if not isinstance(a["why"], str) or not a["why"]:
                fail(f"{where}: says why")
        if m["task"] in VOICES and "languages" in m:
            fail(f"{name}: {VOICES[m['task']]} hears voices, not words: no languages")
        if "released" in m and not re.fullmatch(
            r"\d{4}-(0[1-9]|1[0-2])(-(0[1-9]|[12]\d|3[01]))?", str(m["released"])
        ):
            fail(f"{name}: released {m['released']!r}, a day or a month, 2025-08-14")
        if "family" in m and not re.fullmatch(r"[a-z0-9-]{1,31}", str(m["family"])):
            fail(f"{name}: family {m['family']!r}, a .pkf header's architecture")
        for lang, row in m.get("measured", {}).items():
            where = f"{name}: measured {lang}"
            if lang not in m.get("languages", []):
                fail(f"{where}: not one of its languages")
            if set(row) not in (
                {"wer", "set", "at", "edition"},
                {"cer", "set", "at", "edition"},
            ):
                fail(f"{where}: a row is wer or cer, set, at and edition")
            rate = row.get("wer", row.get("cer"))
            if (
                isinstance(rate, bool)
                or not isinstance(rate, (int, float))
                or not 0 <= rate <= 10
            ):
                fail(f"{where}: rate {rate!r}, a fraction: 0.0192 is 1.92%")
            if not isinstance(row["set"], str) or not row["set"]:
                fail(f"{where}: no set")
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(row["at"])):
                fail(f"{where}: at {row['at']!r}, the day it was measured")
            if row["edition"] not in [e["id"] for e in m["editions"]]:
                fail(f"{where}: edition {row['edition']!r} isn't one of its editions")
            kind = (row["set"], "cer" in row)
            if sets.setdefault(lang, kind) != kind:
                fail(
                    f"{where}: its set {row['set']!r}, where another model's row is of {sets[lang][0]!r}"
                )
        everyday = m.get("everyday", {})
        if everyday and m["task"] != "transcribe":
            fail(f"{name}: everyday rates are a transcriber's")
        if everyday and not d.get("everyday"):
            fail(
                f"{name}: everyday rates, and no everyday block saying what measured them"
            )
        for lang, rate in everyday.items():
            if lang not in m.get("languages", []):
                fail(f"{name}: everyday {lang}: not one of its languages")
            if (
                isinstance(rate, bool)
                or not isinstance(rate, (int, float))
                or not 0 <= rate <= 10
            ):
                fail(f"{name}: everyday {lang}: {rate!r}, a fraction: 0.1071 is 10.71%")
        meter = m.get("meter", {})
        if set(meter) != set(everyday):
            fail(f"{name}: meter's languages are its everyday rates'")
        for lang, row in meter.items():
            sure, units = (
                (row.get("sure"), row.get("units"))
                if isinstance(row, dict)
                else (None, None)
            )
            if (
                not isinstance(row, dict)
                or set(row) != {"sure", "units"}
                or isinstance(sure, bool)
                or not isinstance(sure, (int, float))
                or not 0 <= sure <= 10
            ):
                fail(f"{name}: meter {lang}: sure, a fraction, and units")
            # a whole number, not true or 1.0, which equal 1 in Python: the
            # C writer below puts the value into ed_meter's int as it is
            if isinstance(units, bool) or not isinstance(units, int):
                fail(f"{name}: meter {lang}: units {units!r}, a whole number")
            if units != units_of(sure):
                fail(
                    f"{name}: meter {lang}: units {units!r}, where sure {sure} gives {units_of(sure)}"
                )
        speed = m.get("speed")
        if speed is not None:
            if m["task"] != "transcribe":
                fail(f"{name}: a speed is a transcriber's")
            want = set(CPU_CLASSES) | {
                NPU_CLASS[e["runtime"]["kind"]]
                for e in m["editions"]
                if e["runtime"]["kind"] in NPU_CLASS
            }
            if not isinstance(speed, dict) or set(speed) != want:
                fail(
                    f"{name}: speed's classes are {sorted(want)}: the CPU's four and its NPU editions'"
                )
            for cls, row in speed.items():
                x = row.get("x") if isinstance(row, dict) else None
                if (
                    isinstance(x, bool)
                    or not isinstance(x, (int, float))
                    or not 0 < x < 100000
                ):
                    fail(f"{name}: speed {cls}: x {x!r}, a real-time factor")
                if set(row) not in ({"x", "on", "from"}, {"x", "estimated"}) or any(
                    not isinstance(v, str) or not v for k, v in row.items() if k != "x"
                ):
                    fail(f"{name}: speed {cls}: x, with on and from, or estimated")
        if not re.fullmatch(r"[A-Za-z0-9.-]+", m.get("license", "")):
            fail(f"{name}: license {m.get('license')!r}, a licence's short name")
        credit(m, name)
        for inc in m.get("includes", []):
            if not inc.get("name") or not inc.get("task"):
                fail(f"{name}: an included model has a name and a task")
            credit(inc, f"{name}: {inc.get('name')}")
        ids = [e["id"] for e in m["editions"]]
        if len(set(ids)) != len(ids):
            fail(f"{name}: an edition id twice")
        kinds = [e["runtime"]["kind"] for e in m["editions"]]
        if kinds.count("cpu") != 1:
            fail(f"{name}: not one CPU edition")
        if m["task"] in CPU_ONLY and kinds != ["cpu"]:
            fail(f"{name}: {CPU_ONLY[m['task']]}'s one edition is the CPU's")
        if "word_times" in m:
            frm = (
                m["word_times"].get("from")
                if isinstance(m["word_times"], dict)
                else None
            )
            al = next((x for x in d["models"] if x["name"] == frm), None)
            if m["task"] != "transcribe" or set(m["word_times"]) != {"from"}:
                fail(
                    f"{name}: word_times is a transcriber's, and is from, an aligner's name"
                )
            if al is None or al.get("task") != "align":
                fail(f"{name}: word_times from {frm!r}, not an aligner of this catalog")
            if "family" in m and "family" in al and m["family"] != al["family"]:
                fail(
                    f"{name}: word_times from {frm}, of family {al['family']!r}, not its own"
                )
        for e in m["editions"]:
            where, rt = f"{name} {e['id']}", e["runtime"]
            if not e.get("about"):
                fail(f"{where}: no about, the hardware it runs on in words")
            if e.get("status", m["status"]) not in STATUSES:
                fail(f"{where}: status {e['status']!r}")
            if m["status"] == "preview" and e.get("status") == "stable":
                fail(f"{where}: an edition stabler than its model")
            needs(e.get("needs"), where)
            if "fast_memory" in e and not (
                isinstance(e["fast_memory"], int)
                and not isinstance(e["fast_memory"], bool)
                and 1 <= e["fast_memory"] <= 64
                and rt["kind"] != "cpu"
            ):
                fail(
                    f"{where}: fast_memory {e['fast_memory']!r}, an NPU edition's whole GiB"
                )
            if (
                m.get("needs")
                and e.get("needs")
                and version(e["needs"]) < version(m["needs"])
            ):
                fail(f"{where}: an edition needing less than its model")
            if rt["kind"] == "cpu":
                if e["id"] != "cpu" or "encoder" in e:
                    fail(f"{where}: the CPU edition is id cpu, with no encoder")
                part(e["model"], where, ".pkf")
                if e["model"]["file"] != f"{name}.pkf":
                    fail(f"{where}: the whole file is {name}.pkf")
                continue
            part(e["model"], where, ".pkf")
            if e["model"]["file"] != f"{name}-slim.pkf":
                fail(f"{where}: an NPU edition loads {name}-slim.pkf")
            if rt["kind"] == "coreml":
                floors = (rt.get("macos"), rt.get("ios"))
                if not all(isinstance(f, list) and len(f) == 2 for f in floors):
                    fail(f"{where}: Core ML's macos and ios floors are [major, minor]")
                part(e["encoder"], where, ".mlmodelc.aar")
            elif rt["kind"] == "qnn":
                if not re.fullmatch(r"\d+(,\d+){4}", rt.get("chip", "")):
                    fail(f"{where}: a QNN chip is five numbers, not {rt.get('chip')!r}")
                if not rt.get("systems") or set(rt["systems"]) - SYSTEMS:
                    fail(f"{where}: systems {rt.get('systems')!r}")
                if not re.fullmatch(r"[0-9a-f]{64}", rt.get("check", "")):
                    fail(
                        f"{where}: a QNN edition's check is a SHA-256, not {rt.get('check')!r}"
                    )
                part(e["encoder"], where, ".qnn")
            else:
                fail(f"{where}: runtime {rt['kind']!r}")
    if "picks" in d:
        fail("picks is gone: ed_best recommends by the models' everyday rates")
    ev = d.get("everyday")
    if ev is not None:
        if (
            set(ev) != {"by", "measured"}
            or not isinstance(ev["by"], str)
            or not ev["by"]
        ):
            fail("everyday: by, what measured the rates, and measured, the day")
        if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(ev["measured"])):
            fail(f"everyday: measured {ev['measured']!r}, the day it was measured")


def check_files(d, src):
    """Each of the catalog's .pkf files models/ holds, against its entry:
    the files it checked, and the models none of whose files is there,
    which go unchecked (make check names them, so that a run without a
    model's file does not read as one that checked it)"""
    seen, absent = [], []
    for m in d["models"]:
        if not any((MODELS / e["model"]["file"]).is_file() for e in m["editions"]):
            absent.append(m["name"])
        for e in m["editions"]:
            path = MODELS / e["model"]["file"]
            if e["model"]["file"] in seen or not path.is_file():
                continue
            meta, rel = pkf_meta(path), path.relative_to(TOP).as_posix()
            if meta is None:
                sys.exit(f"{src}: {rel} isn't a .pkf")
            where = f"{src}: {m['name']}, {rel}"
            if meta.get("license", "").lower() != m["license"].lower():
                sys.exit(
                    f"{where}: its licence {meta.get('license')!r}, not {m['license']!r}"
                )
            if meta.get("card") != m["source"]:
                sys.exit(f"{where}: its card {meta.get('card')!r}, not {m['source']!r}")
            have = set(meta["languages"].split(",")) if meta.get("languages") else None
            want = set(m["languages"]) if "languages" in m else None
            if have != want:
                sys.exit(
                    f"{where}: its languages {meta.get('languages')!r}, not {m.get('languages')!r}"
                )
            if "family" in m and meta["arch"] != m["family"]:
                sys.exit(
                    f"{where}: its architecture {meta['arch']!r}, not {m['family']!r}"
                )
            seen.append(e["model"]["file"])
    return seen, absent


def c_str(s):
    return (
        "NULL" if s is None else json.dumps(s)
    )  # ASCII-safe, and C reads JSON's escapes


def c_part(p):
    return f"{{ {c_str(p['file'])}, {p['bytes']}u, {c_str(p['sha256'])} }}"


def write(d, src, prefix):
    out = [
        f"/* {src} as C, for piquito-c (core/editions.h): written by",
        " * tools/catalog.py, which make check-python holds this file to. Edit",
        f" * {src} and run python3 tools/catalog.py, not this. */",
        '#include "editions.h"',
        "",
        "#include <stddef.h>",
        "",
        f"const char {prefix}base[] = {c_str(d['base'])};",
        f"const char {prefix}everyday_by[] = {c_str(d.get('everyday', {}).get('by', ''))};",
        f"const char {prefix}everyday_at[] = {c_str(d.get('everyday', {}).get('measured', ''))};",
        "",
    ]
    systems = sorted(
        {
            tuple(e["runtime"]["systems"])
            for m in d["models"]
            for e in m["editions"]
            if "systems" in e["runtime"]
        }
    )
    for s in systems:
        out.append(
            f"static const char *const on_{'_'.join(s)}[] = {{ {', '.join(c_str(x) for x in s)}, NULL }};"
        )
    out.append("")
    for i, m in enumerate(d["models"]):
        out.append(f"static const ed_edition model{i}[] = {{")
        for e in m["editions"]:
            rt = e["runtime"]
            # the edition's own status (core/editions.c weighs its model's
            # too), and its needs, else its model's
            status = e.get("status", "stable")
            needs = e.get("needs", m.get("needs"))
            fields = [
                f".id = {c_str(e['id'])}",
                f".about = {c_str(e['about'])}",
                f".kind = ED_{rt['kind'].upper()}",
                f".status = ED_{status.upper()}",
            ]
            if needs:
                fields.append(f".needs = {c_str(needs)}")
            if "fast_memory" in e:
                fields.append(f".fast_memory = {e['fast_memory']}")
            if rt["kind"] == "coreml":
                fields += [
                    f".macos = {{ {rt['macos'][0]}, {rt['macos'][1]} }}",
                    f".ios = {{ {rt['ios'][0]}, {rt['ios'][1]} }}",
                ]
            if rt["kind"] == "qnn":
                fields += [
                    f".chip = {c_str(rt['chip'])}",
                    f".systems = on_{'_'.join(rt['systems'])}",
                ]
            fields.append(f".model = {c_part(e['model'])}")
            if "encoder" in e:
                fields.append(f".encoder = {c_part(e['encoder'])}")
                note = e["encoder"].get("made", {}).get("note")
                if note:
                    fields.append(f".note = {c_str(note)}")
            out.append("    {")
            out += [f"        {f}," for f in fields]
            out.append("    },")
        out.append("};")
        out.append("")
    for i, m in enumerate(d["models"]):
        if "languages" in m:
            out.append(
                f"static const char *const languages{i}[] = {{ {', '.join(c_str(x) for x in m['languages'])}, NULL }};"
            )
        if m.get("withheld"):
            out.append(
                f"static const char *const withheld{i}[] = {{ {', '.join(c_str(x) for x in sorted(m['withheld']))}, NULL }};"
            )
        if m.get("everyday"):
            out.append(f"static const ed_rate everyday{i}[] = {{")
            for lang, rate in sorted(m["everyday"].items()):
                row = m["meter"][lang]
                out.append(
                    f"    {{ {c_str(lang)}, {float(rate)!r}, {float(row['sure'])!r}, {row['units']} }},"
                )
            out.append("};")
        if m.get("measured"):
            out.append(f"static const ed_measured measured{i}[] = {{")
            for lang, row in sorted(m["measured"].items()):
                rate = row.get("wer", row.get("cer"))
                out.append(
                    f"    {{ {c_str(lang)}, {float(rate)!r}, {int('cer' in row)}, {c_str(row['set'])}, "
                    f"{c_str(row['at'])}, {c_str(row['edition'])} }},"
                )
            out.append("};")
    out.append("")
    out.append(f"const ed_model {prefix}catalog[] = {{")
    for i, m in enumerate(d["models"]):
        out.append("    {")
        out += [
            f"        .name = {c_str(m['name'])},",
            f"        .about = {c_str(m['about'])},",
            f"        .task = ED_{m['task'].upper()},",
            f"        .status = ED_{m['status'].upper()},",
            f"        .needs = {c_str(m.get('needs'))},",
            f"        .editions = model{i},",
            f"        .n_editions = {len(m['editions'])},",
            f"        .word_times_from = {c_str(m.get('word_times', {}).get('from'))},",
            f"        .by = {c_str(m['by'])},",
            f"        .released = {c_str(m.get('released'))},",
            f"        .family = {c_str(m.get('family'))},",
        ]
        if "languages" in m:
            out.append(f"        .languages = languages{i},")
        if m.get("withheld"):
            out.append(f"        .withheld = withheld{i},")
        if m.get("everyday"):
            out += [
                f"        .everyday = everyday{i},",
                f"        .n_everyday = {len(m['everyday'])},",
            ]
        if m.get("measured"):
            out += [
                f"        .measured = measured{i},",
                f"        .n_measured = {len(m['measured'])},",
            ]
        if m.get("speed"):
            xs = ", ".join(
                repr(float(m["speed"][c]["x"])) if c in m["speed"] else "0"
                for c in CLASSES
            )
            out.append(f"        .speed = {{ {xs} }},")
        out.append("    },")
    out.append("};")
    out.append(f"const int {prefix}n_models = {len(d['models'])};")
    return "\n".join(out) + "\n"


def measured(args):
    """--measured: MODEL's row for LANGUAGE in models.json. Python's JSON as
    it writes it; scripts/fmt.sh puts the file back in its own form."""
    if len(args) != 7 or args[2] not in ("wer", "cer"):
        sys.exit(__doc__)
    name, lang, unit, rate, the_set, at, edition = args
    source = CATALOGS[0][0]
    d = json.loads(source.read_text(encoding="utf-8"))
    m = next((m for m in d["models"] if m["name"] == name), None)
    if m is None:
        sys.exit(f"models.json: no model {name}")
    m.setdefault("measured", {})[lang] = {
        unit: float(rate),
        "set": the_set,
        "at": at,
        "edition": edition,
    }
    m["measured"] = dict(sorted(m["measured"].items()))
    check(d, "models.json", languages_core())
    source.write_text(
        json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


# the internal set's short names for the catalog's transcribers
EVERYDAY_IDS = {
    "cohere-nano": "cohere-transcribe-2.0-nano",
    "cohere-2b": "cohere-transcribe-2.0",
    "parakeet-ultra": "parakeet-ultra",
    "parakeet-v2": "parakeet-tdt-0.6b-v2",
    "parakeet-v3": "parakeet-tdt-0.6b-v3",
    "gigaam-multilingual-v2": "gigaam-multilingual-v2",
    "haas-ja-v1.5": "haas-ja-v1.5",
}


def everyday(args):
    """--everyday: every transcriber's everyday rates and meter in
    models.json, the languages it lists of the aggregate table (a model the
    set ran that the catalog has not, and a language it does not list, are
    left out), and the block naming what measured them"""
    if len(args) != 3:
        sys.exit(__doc__)
    path, by, at = args
    source = CATALOGS[0][0]
    d = json.loads(source.read_text(encoding="utf-8"))
    names = {m["name"]: m for m in d["models"]}
    rates, meters = {}, {}
    with open(path, encoding="utf-8") as f:
        head = f.readline().rstrip("\n").split("\t")
        if not {"language", "model", "wer", "sure", "units"} <= set(head):
            sys.exit(f"{path}: language, model, wer, sure and units columns")
        for line in f:
            row = dict(zip(head, line.rstrip("\n").split("\t")))
            name = EVERYDAY_IDS.get(row["model"])
            if name in names and row["language"] in names[name].get("languages", []):
                lang = row["language"]
                rates.setdefault(name, {})[lang] = round(float(row["wer"]), 4)
                meters.setdefault(name, {})[lang] = {
                    "sure": round(float(row["sure"]), 4),
                    "units": int(row["units"]),
                }
    for m in d["models"]:
        if m["task"] == "transcribe":
            m["everyday"] = dict(sorted(rates.get(m["name"], {}).items()))
            m["meter"] = dict(sorted(meters.get(m["name"], {}).items()))
    d["everyday"] = {"by": by, "measured": at}
    check(d, "models.json", languages_core())
    source.write_text(
        json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def main():
    if sys.argv[1:2] == ["--measured"]:
        measured(sys.argv[2:])
        del sys.argv[1:]
    if sys.argv[1:2] == ["--everyday"]:
        everyday(sys.argv[2:])
        del sys.argv[1:]
    if sys.argv[1:] not in ([], ["--check"]):
        sys.exit(__doc__)
    langs = languages_core()
    said, skipped = [], []
    for source, out, prefix in CATALOGS:
        src = source.relative_to(TOP).as_posix()
        d = json.loads(source.read_text(encoding="utf-8"))
        check(d, src, langs)
        if prefix == "ed_":
            for m in d["models"]:
                if (
                    m["task"] == "transcribe"
                    and m["status"] == "stable"
                    and "speed" not in m
                ):
                    sys.exit(
                        f"{src}: {m['name']}: no speed, which ed_best's bolts are drawn from"
                    )
        files, absent = check_files(d, src) if prefix == "ed_" else ([], [])
        c = write(d, src, prefix)
        if sys.argv[1:] == ["--check"]:
            if not out.exists() or out.read_text(encoding="utf-8") != c:
                sys.exit(
                    f"{out.relative_to(TOP).as_posix()} isn't {src}: python3 tools/catalog.py writes it"
                )
            said.append(
                f"{src} checked, {len(d['models'])} models"
                + (
                    f", the credit lines of {len(files)} .pkf files in models/"
                    if files
                    else ""
                )
            )
            if absent:
                skipped.append(
                    f"catalog: {src}'s {', '.join(absent)}: no file in models/,"
                    " its metadata unchecked - skipped"
                )
        else:
            out.write_text(c, encoding="utf-8")
    if said:
        print("catalog: " + "; ".join(said) + "; the C current")
    for line in skipped:
        print(line)


main()
