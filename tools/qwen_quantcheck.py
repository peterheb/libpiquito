"""What rounding did: each engine's transcripts against transformers' float32
on the same recordings, and each one's error rate against the references.

    python tools/qwen_quantcheck.py REFS.tsv FLOAT.tsv NAME=OUT.tsv ...

The columns are the recordings whose text differs from the float32's at all, the
character distance to it, and the character error rate against the reference
(CER, for the English in them too) and the word error rate (WER, for languages
written with spaces): case folded, and everything but letters and
numbers taken out, with no conversion between Simplified and Traditional. numpy
only.
"""

import sys
import unicodedata


def norm(s):
    return "".join(
        c
        for c in unicodedata.normalize("NFKC", s).lower()
        if unicodedata.category(c)[0] in "LN"
    )


def words(s):
    return [w for w in (norm(x) for x in s.split()) if w]


def distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def read(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            k, _, v = line.rstrip("\n").partition("\t")
            out[k.rsplit("/", 1)[-1]] = v
    return out


def main():
    refs, base = read(sys.argv[1]), read(sys.argv[2])
    runs = [("float32", base)]
    for a in sys.argv[3:]:
        name, _, path = a.partition("=")
        runs.append((name, read(path)))
    keys = [k for k in refs if all(k in r for _, r in runs)]
    total = sum(len(norm(refs[k])) for k in keys)
    print("%d recordings, %d reference characters" % (len(keys), total))
    nwords = sum(len(words(refs[k])) for k in keys)
    print("%-22s %10s %10s %8s %8s" % ("", "changed", "distance", "CER %", "WER %"))
    for name, r in runs:
        changed = sum(r[k] != base[k] for k in keys)
        dist = sum(distance(norm(r[k]), norm(base[k])) for k in keys)
        err = sum(distance(norm(r[k]), norm(refs[k])) for k in keys)
        werr = sum(distance(words(r[k]), words(refs[k])) for k in keys)
        print(
            "%-22s %10d %10d %8.2f %8.2f"
            % (name, changed, dist, 100 * err / total, 100 * werr / nwords)
        )


if __name__ == "__main__":
    main()
