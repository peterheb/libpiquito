"""Measure a Cohere Transcribe 2 accelerated encoder (ANE, QNN, Vulkan) against
the int8 CPU run on the same recordings, through tests/cocheck:

  cohere_anecheck.py MODEL.pkf [--encoder ENC] [--base CPU.json]
                     [--max-sec 30.72] CORPUS_DIR...

Reports (as tools/ane/CLIMB.md and docs/COHERE.md record):
  - transcripts changed against the CPU int8 run;
  - WER against the corpus references (CPU vs accelerated) and WER against CPU;
  - paired dlogp per token and flips (CPU tokens scored through accelerated);
  - word timestamps agreement (exact, within 10 ms, 20-90 ms, >90 ms) on
    CPU's tokens, plus total runtime.
"""

import argparse
import json
import math
import os
import struct
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from piquito_tools import wer  # noqa: E402


def wav_duration(path):
    with open(path, "rb") as f:
        hdr = f.read(12)
        if hdr[:4] != b"RIFF" or hdr[8:12] != b"WAVE":
            raise ValueError(f"not a WAV file: {path}")
        sr = ba = 0
        while True:
            ch = f.read(8)
            if len(ch) < 8:
                break
            cid, csz = ch[:4], struct.unpack("<I", ch[4:8])[0]
            if cid == b"fmt ":
                fmt = f.read(csz)
                _, _, sr, _, ba = struct.unpack("<HHIIH", fmt[:14])
            elif cid == b"data":
                return (csz / ba) / sr if sr and ba else 0.0
            else:
                f.seek(csz + (csz & 1), 1)
    return 0.0


LANG_MAP = {
    "ls200": "en",
    "fleurs-de_de": "de",
    "fleurs-es_419": "es",
    "fleurs-fr_fr": "fr",
    "fleurs-it_it": "it",
    "fleurs-pl_pl": "pl",
}


def load_corpus(dirs, max_sec):
    rows = []
    skipped = 0
    for d in dirs:
        name = os.path.basename(os.path.normpath(d))
        lang = LANG_MAP.get(name, "-")
        with open(os.path.join(d, "refs.tsv"), encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                fn, ref = line.rstrip("\n").split("\t", 1)
                wav = os.path.join(d, fn)
                dur = wav_duration(wav)
                if dur > max_sec:
                    skipped += 1
                    continue
                rows.append(
                    {"set": name, "lang": lang, "wav": wav, "ref": ref, "dur": dur}
                )
    return rows, skipped


def parse_words(s):
    if not s:
        return []
    out = []
    for tok in s.split():
        parts = tok.split(":")
        out.append((int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])))
    return out


def run_cocheck(model, rows, ref_ids_by_wav=None, encoder=None, gpu=False, threads="0"):
    cocheck = os.path.join(HERE, "..", "..", "tests", "cocheck")
    cmd = [cocheck, model, str(threads)]
    if encoder:
        cmd += ["--encoder", encoder]
    if gpu:
        cmd += ["--gpu"]
    manifest = "".join(
        "%s\t%s\t%s\n"
        % (
            r["wav"],
            r["lang"],
            " ".join(map(str, ref_ids_by_wav[r["wav"]])) if ref_ids_by_wav else "",
        )
        for r in rows
    )
    p = subprocess.run(cmd, input=manifest, capture_output=True, text=True, check=True)
    got = {}
    for line in p.stdout.splitlines():
        cols = line.split("\t")
        wav, ids_s, text, logp, flips, n, dt = cols[:7]
        words_s = cols[7] if len(cols) > 7 else ""
        got[wav] = {
            "ids": [int(i) for i in ids_s.split()] if ids_s else [],
            "text": text,
            "logp": float(logp),
            "flips": int(flips),
            "n": int(n),
            "dt": float(dt),
            "words": parse_words(words_s),
        }
    return got


def wav_key(wav):
    return os.path.join(os.path.basename(os.path.dirname(wav)), os.path.basename(wav))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("corpus", nargs="+")
    ap.add_argument("--encoder", default=None)
    ap.add_argument(
        "--gpu", action="store_true", help="run accelerated path via Vulkan --gpu"
    )
    ap.add_argument("--base", default=None, help="cached CPU int8 run JSON")
    ap.add_argument("--max-sec", type=float, default=30.72)
    ap.add_argument("--threads", default="0")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    rows, skipped = load_corpus(args.corpus, args.max_sec)
    audio_s = sum(r["dur"] for r in rows)
    print(
        "corpus: %d recordings (%.0f s), %d skipped (>%.2f s)"
        % (len(rows), audio_s, skipped, args.max_sec),
        flush=True,
    )

    cpu = None
    if args.base and os.path.exists(args.base):
        with open(args.base, encoding="utf-8") as f:
            raw_cpu = json.load(f)
        by_rel = {wav_key(k): v for k, v in raw_cpu.items()}
        if all(r["wav"] in raw_cpu for r in rows):
            cpu = raw_cpu
        elif all(wav_key(r["wav"]) in by_rel for r in rows):
            cpu = {r["wav"]: by_rel[wav_key(r["wav"])] for r in rows}
    if cpu is None:
        print("running CPU int8 baseline...", flush=True)
        # First pass gets CPU tokens; second pass scores CPU tokens against CPU
        # so we have exact CPU logp and CPU word times on CPU's own tokens.
        pass1 = run_cocheck(args.model, rows, None, None, False, args.threads)
        ref_ids = {w: g["ids"] for w, g in pass1.items()}
        cpu = run_cocheck(args.model, rows, ref_ids, None, False, args.threads)
        if args.base:
            with open(args.base, "w", encoding="utf-8") as f:
                json.dump(cpu, f, ensure_ascii=False)
        print(
            "CPU int8 baseline done in %.1f s (%.1fx)"
            % (
                sum(g["dt"] for g in cpu.values()),
                audio_s / sum(g["dt"] for g in cpu.values()),
            ),
            flush=True,
        )

    if not args.encoder and not args.gpu:
        e0, n0 = wer.wer([(r["ref"], cpu[r["wav"]]["text"]) for r in rows])
        print("CPU int8 WER: %.2f%% (%d/%d)" % (100.0 * e0 / n0, e0, n0))
        return

    ref_ids = {r["wav"]: cpu[r["wav"]]["ids"] for r in rows}
    acc = run_cocheck(args.model, rows, ref_ids, args.encoder, args.gpu, args.threads)

    sets = list(dict.fromkeys(r["set"] for r in rows))
    print(
        "%-14s %4s %7s %7s %7s %8s %10s %6s %7s %7s"
        % (
            "set",
            "n",
            "changed",
            "WER_cpu",
            "WER_acc",
            "WER_diff",
            "dlogp/tok",
            "flips",
            "t_same",
            "t<=10ms",
        )
    )
    summary = {}
    for s in sets + ["all"]:
        rs = [r for r in rows if s == "all" or r["set"] == s]
        changed = sum(acc[r["wav"]]["ids"] != cpu[r["wav"]]["ids"] for r in rs)
        e_cpu, n_cpu = wer.wer([(r["ref"], cpu[r["wav"]]["text"]) for r in rs])
        e_acc, n_acc = wer.wer([(r["ref"], acc[r["wav"]]["text"]) for r in rs])
        e_vs, n_vs = wer.wer(
            [(cpu[r["wav"]]["text"], acc[r["wav"]]["text"]) for r in rs]
        )
        dlogps = []
        tot_dlogp = 0.0
        tot_tok = 0
        tot_flips = 0
        w_tot = w_exact = w_10 = w_90 = w_gt = 0
        for r in rs:
            c0, c1 = cpu[r["wav"]], acc[r["wav"]]
            dl = c1["logp"] - c0["logp"]
            tot_dlogp += dl
            tot_tok += c1["n"]
            dlogps.append(dl / max(c1["n"], 1))
            tot_flips += c1["flips"]
            for wc, wa in zip(c0["words"], c1["words"]):
                if wc[2] < 0 and wa[2] < 0:
                    continue
                w_tot += 1
                diff = max(abs(wc[2] - wa[2]), abs(wc[3] - wa[3]))
                if diff == 0:
                    w_exact += 1
                    w_10 += 1
                elif diff <= 1:
                    w_10 += 1
                elif diff <= 9:
                    w_90 += 1
                else:
                    w_gt += 1
        dmean = tot_dlogp / max(tot_tok, 1)
        print(
            "%-14s %4d %7d %6.2f%% %6.2f%% %7.2f%% %+10.5f %6d %6.2f%% %6.2f%%"
            % (
                s,
                len(rs),
                changed,
                100.0 * e_cpu / max(n_cpu, 1),
                100.0 * e_acc / max(n_acc, 1),
                100.0 * e_vs / max(n_vs, 1),
                dmean,
                tot_flips,
                100.0 * w_exact / max(w_tot, 1),
                100.0 * w_10 / max(w_tot, 1),
            )
        )
        if s == "all":
            dt_cpu = sum(cpu[r["wav"]]["dt"] for r in rs)
            dt_acc = sum(acc[r["wav"]]["dt"] for r in rs)
            std = (
                math.sqrt(
                    sum((x - sum(dlogps) / len(dlogps)) ** 2 for x in dlogps)
                    / max(len(dlogps) - 1, 1)
                )
                if len(dlogps) > 1
                else 0.0
            )
            tval = (
                (sum(dlogps) / len(dlogps)) / (std / math.sqrt(len(dlogps)))
                if std > 0
                else 0.0
            )
            print(
                "timing: CPU %.1f s (%.1fx) -> ACC %.1f s (%.1fx); paired t=%.1f; words %d: exact %d, <=10ms %d, 20-90ms %d, >90ms %d"
                % (
                    dt_cpu,
                    audio_s / dt_cpu,
                    dt_acc,
                    audio_s / dt_acc,
                    tval,
                    w_tot,
                    w_exact,
                    w_10,
                    w_90,
                    w_gt,
                )
            )
            summary = {
                "n": len(rs),
                "changed": changed,
                "wer_cpu": 100.0 * e_cpu / max(n_cpu, 1),
                "wer_acc": 100.0 * e_acc / max(n_acc, 1),
                "wer_vs_cpu": 100.0 * e_vs / max(n_vs, 1),
                "dlogp": dmean,
                "flips": tot_flips,
                "tokens": tot_tok,
                "words_tot": w_tot,
                "words_exact": w_exact,
                "words_10ms": w_10,
                "words_90ms": w_90,
                "words_gt90ms": w_gt,
                "dt_cpu": dt_cpu,
                "dt_acc": dt_acc,
            }
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
