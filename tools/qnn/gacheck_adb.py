#!/usr/bin/env python3
"""tests/gacheck with its NPU on an Android phone, for
tools/ane/gigaam_anecheck.py's --gacheck: the harness's calls with
--encoder X.qnn run on the phone over adb, a QNN=1 build of gacheck
there with the graph X.qnn beside it; its other calls, the CPU's, run
here, which gives the phone's CPU's bits (every backend computes ref's on
every machine, CLAUDE.md), sooner.

  gigaam_anecheck.py MODEL.pkf X.qnn --corpus DIR ... \\
      --gacheck tools/qnn/gacheck_adb.py

Set in the environment:
  GA_ADB         adb (default: adb on PATH)
  GA_ADB_DIR     the phone's folder with gacheck, X.qnn and env.sh, which
                 sets LD_LIBRARY_PATH and ADSP_LIBRARY_PATH for QNN's
                 libraries and M, the model's path there
  GA_HOST_ROOT   the corpus's folder here, and
  GA_PHONE_ROOT  its copy's on the phone, swapped in the recordings' paths
  GA_LOCAL       this machine's gacheck (default: tests/gacheck)
  GA_PHONE_ENV   assignments for the phone's gacheck, such as
                 PIQUITO_QNN_SIGMOID=tanh for a graph built so

The recordings' paths go to the phone and come back swapped, so the
harness sees its own. A call's lines go over as a file, and its output
comes back as one.
"""

import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))


def remote(args):
    adb = os.environ.get("GA_ADB", "adb")
    pdir = os.environ["GA_ADB_DIR"]
    host, phone = os.environ["GA_HOST_ROOT"], os.environ["GA_PHONE_ROOT"]
    out = []
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--encoder":
            out += [a, os.path.basename(args[i + 1])]
            i += 2
        elif a == "--threads":
            out += [a, args[i + 1]]
            i += 2
        elif a.startswith("--"):
            out.append(a)
            i += 1
        else:
            out.append('"$M"')  # the model: the phone's own copy (env.sh)
            i += 1
    lines = sys.stdin.read().replace(host, phone)
    with tempfile.NamedTemporaryFile("w", suffix=".in", delete=False) as f:
        f.write(lines)
        tmp = f.name
    try:
        subprocess.run(
            [adb, "push", tmp, f"{pdir}/ga.in"], check=True, capture_output=True
        )
    finally:
        os.unlink(tmp)
    cmd = (
        f"cd {pdir} && . ./env.sh && {os.environ.get('GA_PHONE_ENV', '')} ./gacheck {' '.join(out)} "
        f"< ga.in > ga.out 2> ga.err; echo $?"
    )
    rc = subprocess.run(
        [adb, "shell", cmd], check=True, capture_output=True, text=True
    ).stdout.strip()
    got = subprocess.run(
        [adb, "exec-out", f"cat {pdir}/ga.out"], check=True, capture_output=True
    ).stdout.decode("utf-8")
    err = subprocess.run(
        [adb, "exec-out", f"cat {pdir}/ga.err"], check=True, capture_output=True
    ).stdout.decode("utf-8", "replace")
    sys.stdout.write(got.replace(phone, host))
    sys.stderr.write(
        "".join(ln for ln in err.splitlines(True) if "LIBNATIVE" not in ln)
    )
    return int(rc.splitlines()[-1]) if rc else 1


def main():
    args = sys.argv[1:]
    if "--encoder" in args:
        sys.exit(remote(args))
    local = os.environ.get(
        "GA_LOCAL", os.path.join(HERE, "..", "..", "tests", "gacheck")
    )
    os.execv(local, [local] + args)


if __name__ == "__main__":
    main()
