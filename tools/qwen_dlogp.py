"""Each variant's opinion of float32's own tokens against float32's, from
tests/qwenscore: mean log probability a token, its paired t over the recordings,
and the tokens where it would have said another.

    python tools/qwen_dlogp.py FLOAT.tsv NAME=SCORES.tsv ...

Numpy only.
"""

import sys

import numpy as np


def read(path):
    rows = [line.split("\t") for line in open(path)]
    return {r[0]: (int(r[1]), float(r[2]), int(r[3])) for r in rows if len(r) == 4}


def main():
    base = read(sys.argv[1])
    print(
        "%-28s %5s %11s %7s %6s  (%d recordings, %d tokens)"
        % (
            "variant",
            "clips",
            "dlogp/token",
            "t",
            "flips",
            len(base),
            sum(v[0] for v in base.values()),
        )
    )
    for a in sys.argv[2:]:
        name, _, path = a.partition("=")
        run = read(path)
        keys = [k for k in base if k in run]
        d = np.array([(run[k][1] - base[k][1]) / base[k][0] for k in keys])
        t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else 0.0
        flips = sum(run[k][2] for k in keys)
        print("%-28s %5d %11.5f %7.1f %6d" % (name, len(keys), d.mean(), t, flips))


if __name__ == "__main__":
    main()
