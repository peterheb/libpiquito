"""How late a recognizer writes a word: the first word after each pause, its
start against the sound's own.

    piquito-c -m MODEL --json RECORDING.wav ... > words.json
    python3 tools/wordtimes.py words.json RECORDING.wav ...

A pause is 0.3 s or more of the recording under a level between its quiet
(the 5th percentile of its 10 ms frames, in dB) and its speech (the 80th),
and the sound starts at the first frame over it that 0.15 s of mostly louder
ones follow. The word is the one that starts nearest, within 0.6 s. No
recognizer has a part in where the sound starts, so any two can be compared.

A model whose words are late by about the same everywhere has it in its file,
to be taken back (core/pkf.h, late_frames; docs/HAAS.md, "Word times"): run
this on several kinds of recordings before choosing it. numpy only.
"""

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from piquito_tools import wavio  # noqa: E402


def sounds(x):
    """The times, in seconds, at which sound starts after a pause."""
    n = len(x) // 160
    if n < 50:
        return []
    db = 10 * np.log10(np.mean(np.square(x[: n * 160].reshape(n, 160)), 1) + 1e-10)
    quiet, speech = np.percentile(db, 5), np.percentile(db, 80)
    loud = db >= quiet + 0.45 * (speech - quiet)
    out, still = [], 0
    for i, on in enumerate(loud):
        if not on:
            still += 1
            continue
        if still >= 30 and i + 15 < n and loud[i : i + 15].mean() > 0.8:
            out.append(i / 100)
        still = 0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("json", help="piquito-c --json's document of the recordings")
    ap.add_argument("wav", nargs="+", help="the recordings, 16 kHz")
    a = ap.parse_args()
    with open(a.json, encoding="utf-8") as f:
        doc = json.load(f)
    docs = {os.path.basename(d["file"]): d for d in doc.get("files", [doc])}
    late = []
    for path in a.wav:
        d = docs.get(os.path.basename(path))
        if d is None:
            sys.exit("%s has no %s" % (a.json, os.path.basename(path)))
        starts = np.array([w["start"] for s in d["segments"] for w in s["words"]])
        for t in sounds(wavio.read(path)[0]) if len(starts) else ():
            by = starts[np.argmin(np.abs(starts - t))] - t
            if abs(by) < 0.6:
                late.append(1000 * by)
    if not late:
        sys.exit("no pause with a word after it")
    lo, mid, hi = np.percentile(late, (25, 50, 75))
    print(
        "%d pauses: the word after one starts %+.0f ms from the sound "
        "(the median; half from %+.0f to %+.0f)" % (len(late), mid, lo, hi)
    )


if __name__ == "__main__":
    main()
