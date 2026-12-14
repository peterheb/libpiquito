#!/usr/bin/env python3
"""A Cohere file against the samples its checkpoint ships.

A Transcribe 2 repository has tests/samples.json and tests/audio: two
FLEURS test recordings in each of the 14 languages, and for each, in both
styles, the transcript and the words' times that transformers gives in
float32 with the language told. This runs piquito-c on each recording the
same way and counts what agrees: the transcripts equal to the character,
and of their words the ones this file also has, with the same times, and
within a frame of 10 ms.

Two things here are not disagreements. Their Chinese and Japanese words
are the tokenizer's pieces without punctuation, a Latin name in pieces and
a character written as bytes left out; libpiquito's keep the punctuation, give
a Latin run as one word and time every character (docs/COHERE.md, "Text
that is not European"), so the count of "the same word" is under theirs by
those. And a recording is heard between its pauses, not whole, which moves
nothing in these 28.

2026-12-09, a 9950X (avx512-vnni), the int8 files, of 56 transcripts and
their words:

    nano  51 exact; 1906 words, 1876 the same, 1826 same times, 1862 in 10 ms
    2B    51 exact; 1883 words, 1871 the same, 1812 same times, 1860 in 10 ms

    python3 tests/samplecheck.py MODEL.pkf CHECKPOINT_DIR [piquito-c]
"""

import collections
import difflib
import json
import os
import subprocess
import sys
import unicodedata


def bare(word):
    return "".join(c for c in word if not unicodedata.category(c).startswith("P"))


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    pkf, checkpoint = sys.argv[1:3]
    cli = sys.argv[3] if len(sys.argv) > 3 else "./piquito-c"
    tests = os.path.join(checkpoint, "tests")
    with open(os.path.join(tests, "samples.json"), encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    # clips, exact, their words, the same word, the same times, within 10 ms
    table = collections.defaultdict(lambda: [0] * 6)
    notes = []
    for s in samples:
        for style, theirs in s["outputs"].items():
            name = "%s %s" % (s["sample_id"], style)
            cmd = [
                cli,
                "-m",
                pkf,
                "--language",
                s["language"],
                "--json",
                "--max-chunk",
                "35",
            ]
            cmd += ["--no-retry", "--no-context"] + (
                ["--clean"] if style == "clean" else []
            )
            run = subprocess.run(
                cmd + [os.path.join(tests, s["audio"])], capture_output=True, text=True
            )
            if run.returncode:
                sys.exit(
                    "%s: piquito-c ended %d: %s"
                    % (name, run.returncode, run.stderr.strip())
                )
            segments = json.loads(run.stdout)["segments"]
            pieces = s["language"] in ("zh", "ja")
            text = ("" if pieces else " ").join(x["text"] for x in segments)
            words = [
                (w["word"], w["start"], w["end"])
                for x in segments
                for w in x.get("words", [])
            ]
            if pieces:
                words = [(bare(w), a, b) for w, a, b in words]
            row = table[s["language"]]
            row[0] += 1
            row[2] += len(theirs["words"])
            if text == theirs["transcript"]:
                row[1] += 1
            else:
                notes.append(
                    "%s:\n  theirs %s\n  ours   %s" % (name, theirs["transcript"], text)
                )
            match = difflib.SequenceMatcher(
                None,
                [w[0] for w in words],
                [w[0] for w in theirs["words"]],
                autojunk=False,
            )
            for a, b, n in match.get_matching_blocks():
                for i in range(n):
                    w, t0, t1 = words[a + i]
                    _, r0, r1 = theirs["words"][b + i]
                    off = max(abs(t0 - r0), abs(t1 - r1))
                    row[3] += 1
                    row[4] += off < 0.005
                    row[5] += off < 0.015
                    if off >= 0.015:
                        notes.append(
                            "%s: %s ours (%.2f, %.2f) theirs (%.2f, %.2f)"
                            % (name, w, t0, t1, r0, r1)
                        )
    print(
        "language  clips  exact  their words  the same word  same times  within 10 ms"
    )
    total = [0] * 6
    for language in sorted(table):
        print("%-8s  %5d  %5d  %11d  %13d  %10d  %12d" % (language, *table[language]))
        total = [a + b for a, b in zip(total, table[language])]
    print("%-8s  %5d  %5d  %11d  %13d  %10d  %12d" % ("all", *total))
    print("\n".join(notes))


if __name__ == "__main__":
    main()
