"""piquito-c's speaker embeddings against the official PyTorch ReDimNet2's.

    python tests/embedcheck.py ./piquito-c model.pkf UPSTREAM clip.wav...
        [--save out.npz]

UPSTREAM is a checkout of github.com/PalabraAI/redimnet2 at v1.0.0 (its
redimnet2/ package is imported from there), and the Python has torch. The
reference is ReDimNet2Wrap built from the .pkf's own model_config and
weights (tools/piquito_tools/redimnet2.py, read_state: a q8 kernel expanded
to float32 as the engine expands it), so the two run the same numbers and
differ only in arithmetic: float32 both, in different orders, with
different exp, log and tanh. Each clip is a 16 kHz mono WAV, embedded by
`piquito-c embed` and by PyTorch, the latter's scaled to length 1 as the
engine's is. Prints the least and median cosine between the two, and the
largest difference in any coordinate; --save writes both sets of
embeddings (they are derived from the clips: keep them where the clips
are, not in this tree). Exits 1 if the least cosine is below --min (0.9999).
"""

import argparse
import contextlib
import io
import os
import subprocess
import sys
import wave

import numpy as np

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools")
)
from piquito_tools import redimnet2  # noqa: E402


def read_wav(path):
    with wave.open(path) as w:
        if w.getframerate() != 16000 or w.getnchannels() != 1 or w.getsampwidth() != 2:
            raise ValueError("%s: expected 16 kHz mono 16-bit" % path)
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    return x.astype(np.float32) / 32768


def engine(binary, model, clips):
    out = subprocess.run(
        [binary, "embed", "-m", model] + clips, stdout=subprocess.PIPE, check=True
    ).stdout.decode()
    got = {}
    for line in out.splitlines():
        name, _, nums = (
            line.rpartition("\t") if len(clips) > 1 else (clips[0], "", line)
        )
        got[name] = np.array([float(v) for v in nums.split()], np.float32)
    return np.stack([got[c] for c in clips])


def reference(model, upstream, clips):
    sys.path.insert(0, upstream)
    import torch

    torch.set_num_threads(4)
    from redimnet2.redimnet2 import ReDimNet2Wrap

    config, state = redimnet2.read_state(model)
    with contextlib.redirect_stdout(io.StringIO()):  # it prints out_channels
        net = ReDimNet2Wrap(**config).eval()
    net.load_state_dict({k: torch.from_numpy(np.asarray(v)) for k, v in state.items()})
    out = []
    with torch.no_grad():
        for c in clips:
            e = net(torch.from_numpy(read_wav(c))[None])[0].numpy().astype(np.float64)
            out.append(e / np.linalg.norm(e))
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("binary")
    ap.add_argument("model")
    ap.add_argument("upstream")
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--save")
    ap.add_argument("--min", type=float, default=0.9999)
    a = ap.parse_args()
    c = engine(a.binary, a.model, a.clips).astype(np.float64)
    r = reference(a.model, a.upstream, a.clips)
    cos = (c * r).sum(1) / np.linalg.norm(c, axis=1)
    diff = np.abs(c - r).max()
    print(
        "embedcheck: %d clips, cosine with PyTorch least 1 - %.3g, median 1 - %.3g; "
        "largest coordinate difference %.3g"
        % (len(a.clips), 1 - cos.min(), 1 - np.median(cos), diff)
    )
    worst = np.argsort(cos)[:3]
    for i in worst:
        print("  1 - %.3g  %s" % (1 - cos[i], a.clips[i]))
    if a.save:
        np.savez(a.save, clips=np.array(a.clips), engine=c, torch=r)
    return 0 if cos.min() >= a.min else 1


if __name__ == "__main__":
    sys.exit(main())
