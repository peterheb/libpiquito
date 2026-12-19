"""Measure GigaAM Multilingual v2's Neural Engine encoder
(tools/ane/gigaam_encoder.py) against the int8 CPU run on the same
recordings, through tests/gacheck built with ANE=1:

  gigaam_anecheck.py MODEL.pkf ENC.mlmodelc --corpus DIR[:LANG] [...]
                     [--f32 F32.pkf] [--limit N] [--repeat 2] [--json OUT]

Reports, per set and over all (as tools/ane/CLIMB.md records):
  - the encoder's distance: ||ane - cpu|| / ||cpu|| over each recording's
    frames, and the cosine of each frame's (gacheck's enc);
  - transcripts changed against the CPU's (text, and token ids);
  - WER against the references, the CPU's and the Neural Engine's, and the
    Neural Engine's transcripts' WER against the CPU's;
  - paired dlogp per RNN-T decision: the CPU's tokens and frames scored
    through the Neural Engine's encoder, less the CPU's own score of them,
    with its paired t, and the decisions whose argmax flips;
  - stability: --repeat runs the Neural Engine's transcripts that many
    times and counts the recordings whose tokens differ between runs;
  - the wall seconds of each pass (a model's load included);
  - with --f32, the CPU's and the Neural Engine's distance from float32's
    transcripts, as tools/gigaam_quantcheck.py measures int8's: WER against
    float32's, transcripts changed, and float32's tokens scored through
    each (dlogp against float32's own score of them).

A recording longer than the program's frames (30.72 s at 3072) is the CPU's
on both sides, as piquito-c falls back; they are counted.
"""

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from gigaam_quantcheck import load_corpora, rate, summarize  # noqa: E402

sys.path.insert(0, HERE)
from cohere_anecheck import wav_duration  # noqa: E402


def gacheck(args, lines):
    t0 = time.monotonic()
    p = subprocess.run(
        args, input="".join(lines), capture_output=True, text=True, check=True
    )
    return p.stdout.splitlines(), time.monotonic() - t0, p.stderr.strip()


def cmd(a, enc=None, times=False, model=None):
    c = [a.gacheck]
    if a.threads:
        c += ["--threads", str(a.threads)]
    if times:
        c.append("--times")
    if enc:
        c += ["--encoder", enc]
    return c + [model or a.model]


def runs(a, rows, enc=None, model=None):
    out, dt, err = gacheck(
        cmd(a, enc, True, model), [f"run\t{r['wav']}\t{r['lang']}\n" for r in rows]
    )
    got = []
    for line in out:
        parts = line.split("\t")
        got.append(
            dict(
                wav=parts[0],
                ids=[int(x) for x in parts[1].split(",") if x],
                frames=[int(x) for x in parts[2].split(",") if x],
                text=parts[3] if len(parts) > 3 else "",
            )
        )
    assert len(got) == len(rows), (len(got), len(rows))
    return got, dt, err


def scores(a, rows, base, enc=None, model=None):
    lines = []
    for r, b in zip(rows, base):
        pairs = ",".join(f"{i}:{f}" for i, f in zip(b["ids"], b["frames"]))
        lines.append(f"score\t{r['wav']}\t{r['lang']}\t{pairs}\n")
    out, dt, _ = gacheck(cmd(a, enc, model=model), lines)
    got = []
    for line in out:
        wav, decs, flips, s = line.split("\t")
        got.append(dict(wav=wav, decs=int(decs), flips=int(flips), sum_logp=float(s)))
    assert len(got) == len(rows), (len(got), len(rows))
    return got, dt


def encs(a, rows, enc):
    out, dt, _ = gacheck(cmd(a, enc), [f"enc\t{r['wav']}\t{r['lang']}\n" for r in rows])
    got = []
    for line in out:
        wav, frames, rel, cmean, cmin, maxd = line.split("\t")
        got.append(
            dict(
                frames=int(frames),
                rel=float(rel),
                cos_mean=float(cmean),
                cos_min=float(cmin),
                max_abs=float(maxd),
            )
        )
    assert len(got) == len(rows), (len(got), len(rows))
    return got, dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("encoder")
    ap.add_argument("--corpus", nargs="+", required=True, help="DIR[:LANG]")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--frames", type=int, default=3072)
    ap.add_argument(
        "--gacheck", default=os.path.join(HERE, "..", "..", "tests", "gacheck")
    )
    ap.add_argument("--f32", help="the float32 .pkf, to measure both against")
    ap.add_argument("--json")
    a = ap.parse_args()

    rows, sets = load_corpora(a.corpus, a.limit)
    durs = [wav_duration(r["wav"]) for r in rows]
    longer = sum(d * 100 + 1 > a.frames for d in durs)
    print(
        f"{len(rows)} recordings ({sum(durs):.0f} s) in {len(sets)} sets; "
        f"{longer} longer than the program's {a.frames} frames (the CPU's on both sides)",
        flush=True,
    )

    cpu, cpu_dt, cpu_times = runs(a, rows)
    cpu_sc, _ = scores(a, rows, cpu)
    print(f"CPU run {cpu_dt:.1f} s ({cpu_times})", flush=True)
    ane, ane_dt, ane_times = runs(a, rows, a.encoder)
    print(f"Neural Engine run {ane_dt:.1f} s ({ane_times})", flush=True)
    unstable = []
    for k in range(1, a.repeat):
        again, dt, _ = runs(a, rows, a.encoder)
        diff = [r["wav"] for r, x, y in zip(rows, ane, again) if x["ids"] != y["ids"]]
        unstable.append(len(diff))
        print(
            f"Neural Engine run {k + 1}: {len(diff)} recordings' tokens differ "
            f"from run 1 ({dt:.1f} s)",
            flush=True,
        )
    ane_sc, _ = scores(a, rows, cpu, a.encoder)
    dist, _ = encs(a, rows, a.encoder)

    summ = summarize(rows, sets, cpu, cpu_sc, ane, ane_sc)
    print(
        f"\n{'set':24s} {'n':>4s} {'enc rel':>8s} {'cos min':>8s} {'WER cpu':>8s} "
        f"{'WER ane':>8s} {'vs cpu':>7s} {'chg tx':>6s} {'chg tk':>6s} "
        f"{'dlogp':>9s} {'t':>6s} {'flips':>11s}"
    )
    print("-" * 118)
    for s in sets + ["all"]:
        idx = [i for i, r in enumerate(rows) if s == "all" or r["set"] == s]
        o = summ[s]
        rel = sum(dist[i]["rel"] for i in idx) / len(idx)
        cmin = min(dist[i]["cos_min"] for i in idx)
        print(
            f"{s:24s} {o['n']:4d} {100 * rel:7.2f}% {cmin:8.4f} {o['wer_f32']:7.2f}% "
            f"{o['wer']:7.2f}% {o['wer_vs_f32']:6.2f}% {o['changed_txt']:6d} "
            f"{o['changed_tok']:6d} {o['dlogp']:+9.5f} {o['t']:6.1f} "
            f"{o['flips']:5d}/{o['decs']:<5d}"
        )
    f32 = None
    if a.f32:
        frun, fdt, _ = runs(a, rows, model=a.f32)
        fsc, _ = scores(a, rows, frun, model=a.f32)
        f32 = dict(
            cpu=summarize(rows, sets, frun, fsc, cpu, scores(a, rows, frun)[0]),
            ane=summarize(
                rows, sets, frun, fsc, ane, scores(a, rows, frun, a.encoder)[0]
            ),
        )
        print(
            f"\nagainst float32 ({fdt:.1f} s): {'':14s} {'WER':>7s} {'vs f32':>7s} "
            f"{'chg tx':>6s} {'dlogp':>9s} {'t':>6s} {'flips':>12s}"
        )
        o = f32["cpu"]["all"]
        print(f"{'float32':41s} {o['wer_f32']:6.2f}%")
        for k in ("cpu", "ane"):
            o = f32[k]["all"]
            print(
                f"{'int8, ' + ('the CPU' if k == 'cpu' else 'the Neural Engine'):41s} "
                f"{o['wer']:6.2f}% {o['wer_vs_f32']:6.2f}% {o['changed_txt']:6d} "
                f"{o['dlogp']:+9.5f} {o['t']:6.1f} {o['flips']:6d}/{o['decs']:<6d}"
            )
    rels = sorted(d["rel"] for d in dist)
    print(
        f"\nencoder distance: mean {100 * sum(rels) / len(rels):.2f}%, median "
        f"{100 * rels[len(rels) // 2]:.2f}%, worst {100 * rels[-1]:.2f}%; "
        f"stability: {unstable or 'not run'} recordings' tokens differ between runs"
    )
    if a.json:
        changed = [
            dict(
                set=r["set"],
                wav=os.path.basename(r["wav"]),
                ref=r["ref"],
                cpu=c["text"],
                ane=n["text"],
                wer_cpu=rate([(r["ref"], c["text"])])[0],
                wer_ane=rate([(r["ref"], n["text"])])[0],
            )
            for r, c, n in zip(rows, cpu, ane)
            if c["text"] != n["text"]
        ]
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(
                dict(
                    model=a.model,
                    encoder=a.encoder,
                    n=len(rows),
                    sets=sets,
                    seconds=dict(cpu=cpu_dt, ane=ane_dt),
                    times=dict(cpu=cpu_times, ane=ane_times),
                    unstable=unstable,
                    summary=summ,
                    against_f32=f32,
                    encoder_distance=[
                        dict(wav=os.path.basename(r["wav"]), set=r["set"], **d)
                        for r, d in zip(rows, dist)
                    ],
                    changed=changed,
                ),
                f,
                indent=1,
                ensure_ascii=False,
            )
        print(f"saved {a.json}")


if __name__ == "__main__":
    main()
