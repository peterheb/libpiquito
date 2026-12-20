"""Quantization study for GigaAM Multilingual v2 (.pkf), using tests/gacheck.

    gigaam_quantcheck.py F32.pkf CAND.pkf[:fast] [...]
        --corpus DIR[:LANG] [...] [--limit N] [--threads N] [--json OUT]

For each candidate (and optional `:fast` suffix to enable block-64 activation
quantization), compares against the float32 `.pkf` over the given corpora:

  size        .pkf file size in MB
  WER         word error rate against refs.tsv (piquito_tools.wer)
  WER vs f32  word error rate of candidate transcript against float32's
  changed     recordings whose text differs from float32's (and token-id diffs)
  dlogp       mean paired delta log-prob per RNN-T decision (replaying float32's
              token+frame sequence through the candidate)
  t           paired t-statistic of per-recording dlogp
  flips       number of RNN-T decisions where candidate argmax != float32's
  seconds     wall time for `run` across the corpus

Make tests/gacheck first.
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from piquito_tools import wer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def rate(pairs):
    e, n = wer.wer(pairs)
    return 100.0 * e / max(n, 1), e, n


def load_corpora(specs, limit):
    rows = []
    sets = []
    for spec in specs:
        # DIR or DIR:LANG; a Windows drive's colon (D:\data\fleurs) is
        # the directory's, so the language is looked for past it
        drive, rest = os.path.splitdrive(spec)
        if ":" in rest:
            d, lang = rest.rsplit(":", 1)
            d = drive + d
        else:
            d, lang = spec, "auto"
        label = f"{os.path.basename(os.path.normpath(d))}[{lang}]"
        sets.append(label)
        refs = os.path.join(d, "refs.tsv")
        with open(refs, encoding="utf-8") as f:
            lines = [ln.rstrip("\n").split("\t", 1) for ln in f if ln.strip()]
        if limit:
            lines = lines[:limit]
        for fn, ref in lines:
            rows.append(dict(set=label, wav=os.path.join(d, fn), lang=lang, ref=ref))
    return rows, sets


def gacheck_run(gacheck, pkf, rows, fast=False, threads=0):
    cmd = [gacheck]
    if fast:
        cmd.append("--fast")
    if threads:
        cmd += ["--threads", str(threads)]
    cmd += ["--times", pkf]
    stdin = "".join(f"run\t{r['wav']}\t{r['lang']}\n" for r in rows)
    t0 = time.monotonic()
    p = subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=True)
    dt = time.monotonic() - t0
    out = []
    for line in p.stdout.splitlines():
        parts = line.split("\t")
        wav, ids_s, frs_s = parts[0], parts[1], parts[2]
        text = parts[3] if len(parts) > 3 else ""
        ids = [int(x) for x in ids_s.split(",") if x]
        frs = [int(x) for x in frs_s.split(",") if x]
        out.append(dict(wav=wav, ids=ids, frames=frs, text=text))
    assert len(out) == len(rows), (len(out), len(rows))
    return out, dt, p.stderr.strip()


def gacheck_score(gacheck, pkf, rows, ref_runs, fast=False, threads=0):
    cmd = [gacheck]
    if fast:
        cmd.append("--fast")
    if threads:
        cmd += ["--threads", str(threads)]
    cmd.append(pkf)
    lines = []
    for r, rr in zip(rows, ref_runs):
        pairs = ",".join(f"{i}:{f}" for i, f in zip(rr["ids"], rr["frames"]))
        lines.append(f"score\t{r['wav']}\t{r['lang']}\t{pairs}\n")
    p = subprocess.run(
        cmd, input="".join(lines), capture_output=True, text=True, check=True
    )
    out = []
    for line in p.stdout.splitlines():
        wav, decs, flips, sum_lp = line.split("\t")
        out.append(
            dict(wav=wav, decs=int(decs), flips=int(flips), sum_logp=float(sum_lp))
        )
    assert len(out) == len(rows), (len(out), len(rows))
    return out


def summarize(rows, sets, base_run, base_sc, cand_run, cand_sc):
    out = {}
    for s in sets + ["all"]:
        idx = [i for i, r in enumerate(rows) if s == "all" or r["set"] == s]
        wer_pct, errs, words = rate((rows[i]["ref"], cand_run[i]["text"]) for i in idx)
        wer_f32_pct, _, _ = rate((rows[i]["ref"], base_run[i]["text"]) for i in idx)
        vs_f32_pct, _, _ = rate((base_run[i]["text"], cand_run[i]["text"]) for i in idx)
        changed_txt = sum(cand_run[i]["text"] != base_run[i]["text"] for i in idx)
        changed_tok = sum(cand_run[i]["ids"] != base_run[i]["ids"] for i in idx)
        decs = sum(cand_sc[i]["decs"] for i in idx)
        flips = sum(cand_sc[i]["flips"] for i in idx)
        sum_lp = sum(cand_sc[i]["sum_logp"] for i in idx)
        deltas = [
            (cand_sc[i]["sum_logp"] - base_sc[i]["sum_logp"])
            / max(cand_sc[i]["decs"], 1)
            for i in idx
        ]
        mean_d = sum(deltas) / max(len(deltas), 1)
        if len(deltas) > 1:
            var = sum((x - mean_d) ** 2 for x in deltas) / (len(deltas) - 1)
            sd = math.sqrt(var)
            tstat = mean_d / (sd / math.sqrt(len(deltas))) if sd > 0 else 0.0
        else:
            tstat = 0.0
        out[s] = dict(
            n=len(idx),
            words=words,
            errs=errs,
            wer=wer_pct,
            wer_f32=wer_f32_pct,
            wer_vs_f32=vs_f32_pct,
            changed_txt=changed_txt,
            changed_tok=changed_tok,
            decs=decs,
            flips=flips,
            logp=sum_lp / max(decs, 1),
            dlogp=mean_d,
            t=tstat,
        )
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("f32_pkf")
    ap.add_argument("candidates", nargs="+", help="CAND.pkf or CAND.pkf:fast")
    ap.add_argument("--corpus", nargs="+", required=True, help="DIR[:LANG]")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--gacheck", default=os.path.join(HERE, "..", "tests", "gacheck"))
    ap.add_argument("--json")
    a = ap.parse_args()

    rows, sets = load_corpora(a.corpus, a.limit)
    print(f"Loaded {len(rows)} recordings across {len(sets)} sets", flush=True)

    base_run, base_dt, base_times = gacheck_run(
        a.gacheck, a.f32_pkf, rows, threads=a.threads
    )
    base_sc = gacheck_score(a.gacheck, a.f32_pkf, rows, base_run, threads=a.threads)
    base_sum = summarize(rows, sets, base_run, base_sc, base_run, base_sc)
    base_mb = os.path.getsize(a.f32_pkf) / 1e6
    print(
        f"\n[f32] {os.path.basename(a.f32_pkf)} ({base_mb:.1f} MB)  "
        f"WER={base_sum['all']['wer']:.2f}% ({base_sum['all']['errs']}/{base_sum['all']['words']})  "
        f"logp={base_sum['all']['logp']:.5f}  flips={base_sum['all']['flips']}/{base_sum['all']['decs']}  "
        f"{base_dt:.1f}s  ({base_times})",
        flush=True,
    )

    results = {
        "meta": dict(n=len(rows), sets=sets, f32=a.f32_pkf, f32_mb=base_mb),
        "f32": dict(mb=base_mb, seconds=base_dt, times=base_times, summary=base_sum),
        "candidates": {},
    }

    print(
        f"\n{'candidate':38s} {'MB':>7s} {'WER':>7s} {'vs f32':>7s} "
        f"{'chg_tx':>6s} {'chg_tk':>6s} {'dlogp':>9s} {'t':>7s} {'flips':>10s} {'sec':>6s}",
        flush=True,
    )
    print("-" * 112, flush=True)
    for spec in a.candidates:
        if spec.endswith(":fast"):
            pkf, fast = spec[:-5], True
            label = os.path.basename(pkf) + " (--fast)"
        else:
            pkf, fast = spec, False
            label = os.path.basename(pkf)
        mb = os.path.getsize(pkf) / 1e6
        crun, cdt, ctimes = gacheck_run(
            a.gacheck, pkf, rows, fast=fast, threads=a.threads
        )
        csc = gacheck_score(
            a.gacheck, pkf, rows, base_run, fast=fast, threads=a.threads
        )
        csum = summarize(rows, sets, base_run, base_sc, crun, csc)
        o = csum["all"]
        print(
            f"{label:38s} {mb:7.1f} {o['wer']:6.2f}% {o['wer_vs_f32']:6.2f}% "
            f"{o['changed_txt']:6d} {o['changed_tok']:6d} {o['dlogp']:+9.5f} "
            f"{o['t']:7.1f} {o['flips']:5d}/{o['decs']:<4d} {cdt:6.1f}",
            flush=True,
        )
        # the transcripts that change, float32's and the candidate's, so a
        # record can say what changed (a comma, a capital, a word)
        changed = [
            dict(
                set=r["set"],
                wav=os.path.basename(r["wav"]),
                ref=r["ref"],
                f32=b["text"],
                cand=c["text"],
            )
            for r, b, c in zip(rows, base_run, crun)
            if b["text"] != c["text"]
        ]
        results["candidates"][label] = dict(
            path=pkf,
            fast=fast,
            mb=mb,
            seconds=cdt,
            times=ctimes,
            summary=csum,
            changed=changed,
        )

    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"\nSaved {a.json}", flush=True)


if __name__ == "__main__":
    main()
