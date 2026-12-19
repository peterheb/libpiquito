"""A tiny Qwen3 checkpoint and its two .pkf files, for the C checks: every
tensor and param a real one has, seeded random weights, about a megabyte.

    piquito-tools qwen-tiny tests/data/qwen-tiny.pkf tests/data/qwen-tiny-fa.pkf

It writes a checkpoint in a scratch directory, safetensors and config and
tokenizer, and hands it to qwen.convert, so the converter is the one the real
models take, with Silero's VAD of random weights as tests/data/tiny.pkf has. It
hears nothing: tests/qwencheck runs the engine on it under the sanitizers (-t),
and corrupts it, and check-qwen runs piquito-c on it, speakers too. The vocabulary is the 256 bytes, a few merges,
the special tokens, and empty ids up to a multiple of 16.
"""

import json
import os
import struct
import tempfile

import numpy as np

from . import qwen, tiny

SEED = 20261105
MERGES = [("h", "e"), ("he", "l"), ("l", "o"), ("hel", "lo"), ("Ġ", "t")]
SPECIAL = [
    "<|endoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<|audio_pad|>",
    "<timestamp>",
]


def write_checkpoint(d, aligner):
    r = np.random.default_rng(SEED + aligner)
    M, C, D, F, O = 16, 32, 32, 32, 32
    H, P, HD, QH, KH, EL, DL = 32, 32, 16, 4, 2, 2, 2
    enc = {b: c for c, b in qwen.byte_decoder().items()}
    vocab = {enc[b]: b for b in range(256)}
    for a, b in MERGES:
        vocab[a + b] = len(vocab)
    n = len(vocab)
    added = {str(n + i): {"content": s, "special": True} for i, s in enumerate(SPECIAL)}
    n += len(SPECIAL)
    added[str(n)] = {"content": "<asr_text>", "special": False}
    n += 1
    V = (n + 15) // 16 * 16
    sp = {v["content"]: int(k) for k, v in added.items()}

    t = {}

    def w(name, *shape):
        t[name] = np.round(r.normal(0, 0.1, shape) * 64).astype(np.float32) / 64

    A, B = "thinker.audio_tower.", "thinker.model."
    w(A + "conv2d1.weight", C, 1, 3, 3)
    w(A + "conv2d1.bias", C)
    for i in (2, 3):
        w(A + "conv2d%d.weight" % i, C, C, 3, 3)
        w(A + "conv2d%d.bias" % i, C)
    w(A + "conv_out.weight", D, C * (M // 8))
    for i in range(EL):
        p = A + "layers.%d." % i
        for s in ("self_attn_layer_norm", "final_layer_norm"):
            w(p + s + ".weight", D)
            w(p + s + ".bias", D)
        for s in ("q_proj", "k_proj", "v_proj", "out_proj"):
            w(p + "self_attn." + s + ".weight", D, D)
            w(p + "self_attn." + s + ".bias", D)
        w(p + "fc1.weight", F, D)
        w(p + "fc1.bias", F)
        w(p + "fc2.weight", D, F)
        w(p + "fc2.bias", D)
    w(A + "ln_post.weight", D)
    w(A + "ln_post.bias", D)
    w(A + "proj1.weight", D, D)
    w(A + "proj1.bias", D)
    w(A + "proj2.weight", O, D)
    w(A + "proj2.bias", O)
    w(B + "embed_tokens.weight", V, H)
    for i in range(DL):
        p = B + "layers.%d." % i
        w(p + "input_layernorm.weight", H)
        w(p + "post_attention_layernorm.weight", H)
        w(p + "self_attn.q_norm.weight", HD)
        w(p + "self_attn.k_norm.weight", HD)
        w(p + "self_attn.q_proj.weight", QH * HD, H)
        w(p + "self_attn.k_proj.weight", KH * HD, H)
        w(p + "self_attn.v_proj.weight", KH * HD, H)
        w(p + "self_attn.o_proj.weight", H, QH * HD)
        w(p + "mlp.gate_proj.weight", P, H)
        w(p + "mlp.up_proj.weight", P, H)
        w(p + "mlp.down_proj.weight", H, P)
    w(B + "norm.weight", H)
    classes = 50
    if aligner:
        w("thinker.lm_head.weight", classes, H)
    else:
        t["thinker.lm_head.weight"] = t[B + "embed_tokens.weight"]

    head, blob = {}, bytearray()
    for k, a in t.items():
        raw = a.astype("<f4").tobytes()
        head[k] = {
            "dtype": "F32",
            "shape": list(a.shape),
            "data_offsets": [len(blob), len(blob) + len(raw)],
        }
        blob += raw
    hb = json.dumps(head).encode()
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + bytes(blob))
    th = {
        "audio_config": {
            "num_mel_bins": M,
            "downsample_hidden_size": C,
            "d_model": D,
            "encoder_ffn_dim": F,
            "output_dim": O,
            "encoder_layers": EL,
            "encoder_attention_heads": 2,
            "n_window": 50,
            "n_window_infer": 200,
        },
        "text_config": {
            "hidden_size": H,
            "intermediate_size": P,
            "vocab_size": V,
            "head_dim": HD,
            "num_attention_heads": QH,
            "num_key_value_heads": KH,
            "num_hidden_layers": DL,
            "rms_norm_eps": 1e-6,
            "rope_scaling": {"rope_theta": 1000000.0},
        },
    }
    cfg = {"thinker_config": th, "support_languages": ["Chinese", "English"]}
    if aligner:
        cfg["timestamp_token_id"] = sp["<timestamp>"]
        cfg["timestamp_segment_time"] = 80
        th["classify_num"] = classes

    def dump(name, o):
        with open(os.path.join(d, name), "w", encoding="utf-8") as f:
            json.dump(o, f, ensure_ascii=False)

    dump("config.json", cfg)
    dump("preprocessor_config.json", {"n_fft": 400, "hop_length": 160})
    dump(
        "generation_config.json",
        {"eos_token_id": [sp["<|endoftext|>"], sp["<|im_end|>"]]},
    )
    dump("vocab.json", vocab)
    dump("tokenizer_config.json", {"added_tokens_decoder": added})
    with open(os.path.join(d, "merges.txt"), "w", encoding="utf-8") as f:
        f.write("#version: 0.2\n")
        for a, b in MERGES:
            f.write("%s %s\n" % (a, b))


# float32 matrices beside int8 ones that read the same activations, the embedding
# float32 too, and some of two int8 planes: what a file can say, and tests/qwencheck runs it
MIXED = (
    "enc[.]l0[.]k",
    "dec[.]l0[.]k",
    "dec[.]l1[.]q",
    "dec[.]l0[.]up",
    "dec[.]l1[.]gate",
    "embed",
    "2:enc[.]l1[.]fc1",
    "2:dec[.]l0[.]down",
    "2:dec[.]l1[.]o",
)


def write(asr, fa, mixed=None):
    for path, aligner, f32 in ((asr, 0, ()), (fa, 1, ()), (mixed, 0, MIXED)):
        if path is None:
            continue
        with tempfile.TemporaryDirectory() as d:
            d2 = os.path.join(d, "qwen-tiny-fa" if aligner else "qwen-tiny")
            os.makedirs(d2)
            write_checkpoint(d2, aligner)
            # Silero's shapes, random, so that piquito-c can cut a recording
            # at its segments (the aligner's VAD is never run, but is kept
            # so the two files are made alike)
            vad = tiny.vad_tensors(np.random.default_rng(SEED + 2))
            qwen.convert(d2, vad, path, f32)
