"""A Cohere Transcribe 2 .pkf against transformers' float32 run of the
checkpoint, over the same recordings (docs/COHERE.md).

  cohere_quantcheck.py GOLDEN.jsonl MODEL.pkf [MODEL.pkf ...] [--json OUT]
                       [--changed-at-most N]
  cohere_quantcheck.py GOLDEN.jsonl --against OTHER.jsonl

GOLDEN is tools/cohere_golden.py's. For each file, by set: how many
transcripts are not the reference's tokens, the word error rate of the
file's text against the reference's and of each against the set's own
transcript, and with the decoder made to follow the reference's tokens, the
log probability a token the file gives the reference's choice (nearer 0
the surer of it) and how many tokens it would have written otherwise
(flips). --against compares two reference runs instead, such as
one made with --dither 0. --changed-at-most N fails where a file writes
other tokens than the reference's on more than N recordings: every
backend computes the same bits, so the count is a build's on any machine,
and `make check` holds the nano file to the one docs/COHERE.md records.

tests/cocheck does the engine's part: make tests/cocheck first.
"""

import argparse
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from piquito_tools import wer  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


def read(golden):
    """A golden's rows, each recording's path read from the golden's folder,
    as cohere_golden.py writes it, and links followed, so that two goldens
    that reach a recording by different links agree on it"""
    at = os.path.dirname(os.path.abspath(golden))
    rows = [json.loads(line) for line in open(golden, encoding="utf-8")]
    for r in rows:
        r["wav"] = os.path.realpath(os.path.join(at, r["wav"]))
    return rows


def rate(pairs):
    """The word error rate over (reference, hypothesis) texts, in percent"""
    e, n = wer.wer(pairs)
    return 100.0 * e / max(n, 1)


def table(rows, sets, get_ids, get_text, extra=None):
    out = {}
    for s in sets + ["all"]:
        rs = [r for r in rows if s == "all" or r["set"] == s]
        o = dict(
            n=len(rs),
            changed=sum(get_ids(r) != r["ids"] for r in rs),
            wer_vs_f32=rate((r["text"], get_text(r)) for r in rs),
            wer_f32=rate((r["ref"], r["text"]) for r in rs),
            wer=rate((r["ref"], get_text(r)) for r in rs),
        )
        if extra:
            o.update(extra(rs))
        out[s] = o
    return out


def show(name, t, scored):
    print(name)
    head = f"  {'set':15} {'n':>4} {'changed':>8} {'WER vs f32':>11} {'WER f32':>8} {'WER':>7}"
    print(
        head
        + (
            f" {'logp/token':>11} {'flips':>6} {'tokens':>7} {'seconds':>8}"
            if scored
            else ""
        )
    )
    for s, o in t.items():
        line = f"  {s:15} {o['n']:4d} {o['changed']:8d} {o['wer_vs_f32']:10.2f}% {o['wer_f32']:7.2f}% {o['wer']:6.2f}%"
        if scored:
            line += f" {o['logp']:11.4f} {o['flips']:6d} {o['tokens']:7d} {o['seconds']:8.1f}"
        print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("golden")
    ap.add_argument("models", nargs="*")
    ap.add_argument("--against")
    ap.add_argument("--json")
    ap.add_argument("--threads", default="0")
    ap.add_argument("--changed-at-most", type=int)
    a = ap.parse_args()
    rows = read(a.golden)
    sets = list(dict.fromkeys(r["set"] for r in rows))
    results = {}
    if a.against:
        other = {r["wav"]: r for r in read(a.against)}
        t = table(
            rows,
            sets,
            lambda r: other[r["wav"]]["ids"],
            lambda r: other[r["wav"]]["text"],
        )
        show(a.against, t, False)
        results[a.against] = t
    for path in a.models:
        manifest = "".join(
            f"{r['wav']}\t{r['lang']}\t{' '.join(map(str, r['ids']))}\n" for r in rows
        )
        p = subprocess.run(
            [os.path.join(HERE, "..", "tests", "cocheck"), path, a.threads],
            input=manifest,
            capture_output=True,
            text=True,
            check=True,
        )
        got = {}
        for line in p.stdout.splitlines():
            wav, ids, text, logp, flips, n, dt = line.split("\t")[:7]
            got[wav] = dict(
                ids=[int(i) for i in ids.split()],
                text=text,
                logp=float(logp),
                flips=int(flips),
                n=int(n),
                dt=float(dt),
            )

        def extra(rs):
            g = [got[r["wav"]] for r in rs]
            n = sum(x["n"] for x in g)
            return dict(
                logp=sum(x["logp"] for x in g) / n,
                flips=sum(x["flips"] for x in g),
                tokens=n,
                seconds=sum(x["dt"] for x in g),
            )

        t = table(
            rows,
            sets,
            lambda r: got[r["wav"]]["ids"],
            lambda r: got[r["wav"]]["text"],
            extra,
        )
        show(f"{path} ({os.path.getsize(path) / 1e6:.1f} MB)", t, True)
        results[path] = dict(table=t, rows={w: g for w, g in got.items()})
        if a.changed_at_most is not None and t["all"]["changed"] > a.changed_at_most:
            sys.exit(
                f"{path}: {t['all']['changed']} transcripts are not the reference's tokens; "
                f"{a.changed_at_most} at most"
            )
    if a.json:
        json.dump(results, open(a.json, "w"), ensure_ascii=False)


if __name__ == "__main__":
    main()
