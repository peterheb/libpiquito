"""What transformers' float32 run of a Cohere Transcribe 2 checkpoint writes
for a corpus: the reference tools/cohere_quantcheck.py measures a .pkf
against (docs/COHERE.md).

  cohere_golden.py CHECKPOINT_DIR OUT.jsonl SET_DIR:LANG [SET_DIR:LANG ...]
                   [--dither 0] [--times] [--device cuda]

Each SET_DIR is one of tools/corpus.py's: 16 kHz WAVs with refs.tsv beside
them. A line of OUT is a recording: its set, file (its path from OUT's
folder, so that a golden in models/corpus serves any machine with the sets
beside it), language, the tokens the
model wrote (the prompt and the end token left off), their text, and the
set's own transcript; a recording the processor cuts in two, one over 35 s,
is left out. --dither 0 turns off the feature extractor's noise,
which libpiquito does not make. --times adds each recording's words with their
times, from the processor's align_word_timestamps (which needs torchaudio).

Needs torch, transformers (a version with cohere_asr_v2) and soundfile:
measurement tools may; conversion needs numpy alone.
"""

import argparse
import json
import os

import soundfile as sf
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--dither", type=float)
    ap.add_argument("--times", action="store_true")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    proc = AutoProcessor.from_pretrained(a.checkpoint)
    if a.dither is not None:
        proc.feature_extractor.dither = a.dither
    model = AutoModelForSpeechSeq2Seq.from_pretrained(a.checkpoint, dtype=torch.float32)
    model = model.to(a.device).eval()
    eos = model.generation_config.eos_token_id
    with open(a.out, "w") as out:
        for spec in a.sets:
            d, lang = spec.rsplit(":", 1)
            for line in open(os.path.join(d, "refs.tsv"), encoding="utf-8"):
                name, ref = line.rstrip("\n").split("\t", 1)
                x, sr = sf.read(os.path.join(d, name), dtype="float32")
                assert sr == 16000 and x.ndim == 1
                inp = proc.apply_transcription_request(
                    x, language=None if lang == "-" else lang
                )
                inp = inp.to(a.device, dtype=model.dtype)
                if (
                    inp["input_features"].shape[0] != 1
                ):  # over 35 s: the processor cut it
                    print(f"left out, more than one chunk: {name}")
                    continue
                with torch.no_grad():
                    gen = model.generate(**inp, return_alignment_logits=a.times)
                seq = getattr(gen, "sequences", gen)[0].tolist()
                ids = seq[inp["decoder_input_ids"].shape[1] :]
                ids = ids[: ids.index(eos)] if eos in ids else ids
                text = proc.tokenizer.decode(ids, skip_special_tokens=True).strip()
                rec = dict(
                    set=os.path.basename(d),
                    wav=os.path.relpath(
                        os.path.join(d, name), os.path.dirname(os.path.abspath(a.out))
                    ),
                    lang=lang,
                    ids=ids,
                    text=text,
                    ref=ref,
                )
                if a.times:
                    al = proc.align_word_timestamps(
                        [text],
                        gen.alignment_logits,
                        inp["attention_mask"],
                        language=None if lang == "-" else lang,
                    )[0]
                    rec["words"] = [
                        [c["text"], c["timestamp"][0], c["timestamp"][1]]
                        for c in al["chunks"]
                    ]
                    rec["alignment_error"] = al["alignment_error"]
                    rec["frames"] = [
                        int(inp["attention_mask"].sum()),
                        int(inp["input_features"].shape[1]),
                    ]
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()


if __name__ == "__main__":
    main()
