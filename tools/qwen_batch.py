"""Transformers' transcripts of a directory of recordings, each heard whole, as
tools/qwen_quantcheck.py wants them: one line a recording, its name, a tab and
the words.

    python tools/qwen_batch.py models/src/Qwen3-ASR-0.6B-hf DIR OUT.tsv [--language Chinese]

Needs torch and transformers. A recording already in OUT.tsv is skipped, so it
can be stopped and run again.
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration


def read_wav(path):
    """Mono float32 at 16 kHz, from 16-bit PCM or 32-bit float."""
    with open(path, "rb") as f:
        b = f.read()
    at, fmt, data = 12, None, None
    while at + 8 <= len(b):
        n = int.from_bytes(b[at + 4 : at + 8], "little")
        if b[at : at + 4] == b"fmt ":
            fmt = b[at + 8 : at + 8 + n]
        elif b[at : at + 4] == b"data":
            data = b[at + 8 : at + 8 + n]
        at += 8 + n + (n & 1)
    tag, ch, rate = (
        int.from_bytes(fmt[:2], "little"),
        fmt[2],
        int.from_bytes(fmt[4:8], "little"),
    )
    bits = fmt[14]
    if rate != 16000 or ch != 1 or (tag, bits) not in ((1, 16), (3, 32)):
        sys.exit("%s: this tool reads 16 kHz mono 16-bit PCM or 32-bit float" % path)
    if bits == 32:
        return np.frombuffer(data, "<f4").copy()
    return np.frombuffer(data, "<i2").astype(np.float32) / 32768


@torch.inference_mode()
def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("dir")
    a.add_argument("out")
    a.add_argument("--language")
    a = a.parse_args()
    done = set()
    if os.path.exists(a.out):
        with open(a.out, encoding="utf-8") as f:
            done = {line.split("\t", 1)[0] for line in f}
    p = AutoProcessor.from_pretrained(a.model)
    m = Qwen3ASRForConditionalGeneration.from_pretrained(a.model, dtype=torch.float32)
    m.eval()
    names = sorted(glob.glob(os.path.join(a.dir, "*.wav")))
    audio = 0.0
    t0 = time.time()
    with open(a.out, "a", encoding="utf-8") as f:
        for path in names:
            base = os.path.basename(path)
            if base in done:
                continue
            x = read_wav(path)
            i = p.apply_transcription_request(audio=[x], language=a.language, prompt="")
            g = m.generate(**i, max_new_tokens=4096, do_sample=False)
            seq = g.sequences if hasattr(g, "sequences") else g
            gen = seq[0, i["input_ids"].shape[1] :]
            raw = p.decode(gen, skip_special_tokens=True, return_format="raw")
            raw = raw[0] if isinstance(raw, list) else raw
            text = raw if a.language else p.parse_output(raw)["transcription"]
            f.write("%s\t%s\n" % (base, " ".join(text.split("\n"))))
            f.flush()
            audio += len(x) / 16000
            print(
                "%s %.1f s audio in %.1f s: %s" % (base, audio, time.time() - t0, text),
                flush=True,
            )


if __name__ == "__main__":
    main()
