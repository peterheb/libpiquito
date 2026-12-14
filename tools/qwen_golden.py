"""What transformers' own Qwen3-ASR says about a recording: the oracle the C
engine is held to (tests/qwencheck.c).

    python tools/qwen_golden.py models/src/Qwen3-ASR-0.6B-hf audio.wav outdir \
        [--fa models/src/Qwen3-ForcedAligner-0.6B-hf] [--language Chinese]

The recording is one chunk, as pk_qwen_run takes it, at float32 on the CPU.
Needs torch and transformers (5.20 has the model natively), which nothing in
the C path does. outdir gets raw little-endian arrays:

    samples.f32   the 16 kHz input                             [n]
    mel.f32       the features, a frame a row, valid frames    [T][M]
    audio.f32     the encoder's output, a token a row          [A][O]
    prompt.u32    the prompt's ids, audio tokens included      [P]
    ids.u32       the ids generated, EOS included              [N]
    logits0.f32   the logits of the first generated token      [V]
    golden.json   the shapes, the raw text, language and text
    fa.*          the aligner's, with --fa
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from transformers import (
    AutoProcessor,
    Qwen3ASRForConditionalGeneration,
    Qwen3ASRForTokenClassification,
)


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


def save(d, name, a, dt):
    np.asarray(a, dt).tofile(os.path.join(d, name))


@torch.inference_mode()
def asr(path, x, out, language, context, max_new):
    p = AutoProcessor.from_pretrained(path)
    m = Qwen3ASRForConditionalGeneration.from_pretrained(path, dtype=torch.float32)
    m.eval()
    i = p.apply_transcription_request(audio=[x], language=language, prompt=context)
    valid = int(i["input_features_mask"].sum())
    feats = i["input_features"][0, :, :valid].T.numpy()
    audio = m.get_audio_features(i["input_features"], i["input_features_mask"])
    audio = getattr(audio, "pooler_output", audio)
    audio = audio.reshape(-1, audio.shape[-1])
    ids = i["input_ids"][0].numpy()
    logits0 = m(**i).logits[0, -1].numpy()
    g = m.generate(**i, max_new_tokens=max_new, do_sample=False)
    gen = (g.sequences if hasattr(g, "sequences") else g)[0, len(ids) :].numpy()
    raw = p.decode(gen, skip_special_tokens=True, return_format="raw")
    raw = raw[0] if isinstance(raw, list) else raw
    parsed = (
        p.parse_output(raw)
        if not language
        else {"language": language, "transcription": raw}
    )
    save(out, "samples.f32", x, np.float32)
    save(out, "mel.f32", feats, np.float32)
    save(out, "audio.f32", audio.numpy(), np.float32)
    save(out, "prompt.u32", ids, np.uint32)
    save(out, "ids.u32", gen, np.uint32)
    save(out, "logits0.f32", logits0, np.float32)
    j = {
        "samples": len(x),
        "mel": list(feats.shape),
        "audio": list(audio.shape),
        "prompt": len(ids),
        "ids": len(gen),
        "vocab": len(logits0),
        "raw": raw,
        "parsed": parsed,
        "prompt_text": p.decode(ids[ids != p.audio_token_id], return_format="raw"),
        "context": context,
        "forced_language": language,
    }
    with open(os.path.join(out, "golden.json"), "w") as f:
        json.dump(j, f, ensure_ascii=False, indent=1, default=str)
    print(raw)
    return parsed


@torch.inference_mode()
def fa(path, x, text, lang, out):
    p = AutoProcessor.from_pretrained(path)
    m = Qwen3ASRForTokenClassification.from_pretrained(path, dtype=torch.float32)
    m.eval()
    i, words = p.prepare_forced_aligner_inputs(
        audio=[x], transcript=[text], language=lang
    )
    audio = m.model.get_audio_features(i["input_features"], i["input_features_mask"])
    audio = getattr(audio, "pooler_output", audio)
    audio = audio.reshape(-1, audio.shape[-1])
    ids = i["input_ids"][0].numpy()
    logits = m(**i).logits
    tok = int(m.config.timestamp_token_id)
    seg = float(m.config.timestamp_segment_time)
    items = p.decode_forced_alignment(logits, i["input_ids"], words, tok, seg)[0]
    raw = (logits[0].argmax(-1).numpy()[ids == tok] * seg).tolist()
    save(out, "fa.audio.f32", audio.numpy(), np.float32)
    save(out, "fa.prompt.u32", ids, np.uint32)
    save(out, "fa.pred.u32", logits[0].argmax(-1).numpy(), np.uint32)
    with open(os.path.join(out, "fa.json"), "w") as f:
        json.dump(
            {
                "words": words[0],
                "prompt": len(ids),
                "audio": list(audio.shape),
                "classes": logits.shape[-1],
                "raw_ms": raw,
                "items": items,
                "prompt_text": p.decode(
                    ids[ids != p.audio_token_id], return_format="raw"
                ),
            },
            f,
            ensure_ascii=False,
            indent=1,
        )
    print(
        " ".join(
            "%s[%.2f-%.2f]" % (w["text"], w["start_time"], w["end_time"]) for w in items
        )
    )


def main():
    a = argparse.ArgumentParser()
    a.add_argument("model")
    a.add_argument("wav")
    a.add_argument("out")
    a.add_argument("--fa")
    a.add_argument("--language")
    a.add_argument("--context", default="")
    a.add_argument("--max-new", type=int, default=4096)
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    x = read_wav(a.wav)
    parsed = asr(a.model, x, a.out, a.language, a.context, a.max_new)
    if a.fa:
        lang = a.language or parsed.get("language")
        fa(a.fa, x, parsed["transcription"], lang, a.out)


if __name__ == "__main__":
    main()
