"""A Qwen3-ASR or Qwen3-ForcedAligner checkpoint to a .pkf.

    piquito-tools qwen models/src/Qwen3-ASR-0.6B silero_vad.onnx out.pkf
    piquito-tools qwen models/src/Qwen3-ForcedAligner-0.6B - out.pkf

An experiment beside Parakeet's converter (convert.py). The numbers keep the
checkpoint's meaning and core/qwen_encoder.c and core/qwen_decoder.c say what
is done with them; this lays them out as core/pkf.h says, and rounds:

  - by default every matrix is PK_Q8, int8 with a float32 scale a row. --f32
    keeps a class of them float32 in pk_k_gemm_f32's panels, to measure what
    int8 does to a class (CLASSES below);
  - the norms, biases, the first convolution, the mel tables, the positions
    and the VAD stay float32.

The checkpoint holds lm_head and embed_tokens as two copies of one matrix on
the two recognizers. They are compared here, whole, and one int8 copy serves
both, a saving of 155 MB on 0.6B and 311 MB on 1.7B; a mismatch is an error.
The aligner's head is its own [5000][H], with its 5000 classes zero-padded to
a multiple of 16 rows.

A piece of the vocabulary is written as raw bytes, as the tokens mean them:
byte-level BPE splits a character across tokens, so 1,448 pieces of the
151,643 are not UTF-8 on their own (core/qwen_text.c joins them first).
"""

import datetime
import hashlib
import json
import os
import re
import time

import numpy as np

from . import __version__, pkf, silero
from .convert import git_sha, revision
from .safetensors import Checkpoint

ARCH = "qwen3-asr"
CLASSES = ("conv", "enc", "qkv", "att", "mlp", "lm", "embed")


def byte_decoder():
    """GPT-2's bytes_to_unicode, inverted: the character each byte is spelt
    with in vocab.json and merges.txt, to the byte."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(0xA1, 0xAD))
        + list(range(0xAE, 0x100))
    )
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def tokenizer(src, n_vocab):
    """(pieces as bytes, types, merges [M][3] of (left, right, merged) ids,
    {special token: id})."""
    dec = byte_decoder()

    def raw(s):
        return bytes(dec[c] for c in s)

    with open(os.path.join(src, "vocab.json"), encoding="utf-8") as f:
        vocab = json.load(f)
    with open(os.path.join(src, "tokenizer_config.json"), encoding="utf-8") as f:
        added = json.load(f)["added_tokens_decoder"]
    pieces, types = [b""] * n_vocab, [5] * n_vocab
    for s, i in vocab.items():
        pieces[i], types[i] = raw(s), 1
    specials = {}
    for i, t in added.items():
        i = int(i)
        pieces[i], types[i] = t["content"].encode("utf-8"), 3 if t["special"] else 4
        specials[t["content"]] = i
    merges = []
    with open(os.path.join(src, "merges.txt"), encoding="utf-8") as f:
        for line in f:
            if line.startswith("#version") or not line.strip():
                continue
            a, b = line.rstrip("\n").split(" ")
            merges.append((vocab[a], vocab[b], vocab[a + b]))
    return pieces, types, np.array(merges, np.uint32), specials


def mel_filterbank(n_mels, n_fft, rate):
    """transformers' mel_filter_bank with slaney's scale and norm over
    [0, rate/2], [M][n_fft/2 + 1], in float64."""

    def to_mel(f):
        f = np.asarray(f, np.float64)
        return np.where(
            f < 1000,
            3 * f / 200,
            15 + 27 * np.log(np.maximum(f, 1e-30) / 1000) / np.log(6.4),
        )

    def to_hz(m):
        m = np.asarray(m, np.float64)
        return np.where(m < 15, 200 * m / 3, 1000 * 6.4 ** ((m - 15) / 27))

    fft = np.linspace(0, rate // 2, n_fft // 2 + 1)
    edges = to_hz(np.linspace(to_mel(0.0), to_mel(rate / 2), n_mels + 2))
    diff = np.diff(edges)
    slopes = edges[None, :] - fft[:, None]
    down = -slopes[:, :-2] / diff[:-1]
    up = slopes[:, 2:] / diff[1:]
    fb = np.maximum(0, np.minimum(down, up))
    fb = fb * (2 / (edges[2 : n_mels + 2] - edges[:n_mels]))
    return fb.T


def panels_f32(m):
    """A matrix [rows][cols] in pk_k_gemm_f32's layout: W(k, r) at
    ((r / 16) cols + k) 16 + r % 16. rows is a multiple of 16."""
    m = np.asarray(m, np.float32)
    rows, cols = m.shape
    p = m.reshape(rows // 16, 16, cols).transpose(0, 2, 1)
    return np.ascontiguousarray(p).reshape(rows, cols)


def dft_matrix(n_fft, bins):
    """The windowed DFT as one matrix, [2 bins, up to 16][n_fft]: row r is
    the Hann window times cos 2 pi r k / N and row bins + r times -sin. n_fft
    is 400, which the radix-2 FFT kernel cannot do, and a matrix product is
    16.6 M multiply-adds a second of audio on a kernel every backend already
    has; the rows past 2 bins are zeros."""
    k = np.arange(n_fft)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * k / n_fft)  # torch.hann_window, periodic
    rows = (2 * bins + 15) // 16 * 16
    m = np.zeros((rows, n_fft), np.float64)
    for r in range(bins):
        m[r] = w * np.cos(2 * np.pi * r * k / n_fft)
        m[bins + r] = -w * np.sin(2 * np.pi * r * k / n_fft)
    return m


def sinusoids(length, d):
    """transformers' SinusoidsPositionEmbedding, in its float32."""
    inc = np.log(10000) / (d // 2 - 1)
    inv = np.exp(np.float32(-inc) * np.arange(d // 2, dtype=np.float32))
    t = np.arange(length, dtype=np.float32)[:, None] * inv[None, :]
    return np.concatenate([np.sin(t), np.cos(t)], 1).astype(np.float32)


def rope_freqs(head_dim, theta):
    """1 / theta^(i / head_dim) for even i: the rotary embedding's rates."""
    e = np.arange(0, head_dim, 2, dtype=np.float32) / np.float32(head_dim)
    return (1.0 / np.power(np.float32(theta), e)).astype(np.float32)


# Qwen's name for each language its checkpoints list (support_languages),
# and the code a caller tells one with: core/qwen.c's QW_LANG, the same
# table. A file's `languages` are the codes, as every recognizer's are.
LANGUAGES = {
    "Chinese": "zh", "English": "en", "Cantonese": "yue", "Arabic": "ar",
    "German": "de", "French": "fr", "Spanish": "es", "Portuguese": "pt",
    "Indonesian": "id", "Italian": "it", "Korean": "ko", "Russian": "ru",
    "Thai": "th", "Vietnamese": "vi", "Japanese": "ja", "Turkish": "tr",
    "Hindi": "hi", "Malay": "ms", "Dutch": "nl", "Swedish": "sv",
    "Danish": "da", "Finnish": "fi", "Polish": "pl", "Czech": "cs",
    "Filipino": "fil", "Persian": "fa", "Greek": "el", "Hungarian": "hu",
    "Macedonian": "mk", "Romanian": "ro",
}  # fmt: skip


def language_codes(names):
    unknown = [n for n in names if n not in LANGUAGES]
    if unknown:
        raise SystemExit(
            "support_languages has %s, which core/qwen.c's QW_LANG has no code for"
            % ", ".join(unknown)
        )
    return [LANGUAGES[n] for n in names]


def convert(src, vad_src, dst, f32_classes=(), log=print):
    t0 = time.time()
    with open(os.path.join(src, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    th = cfg["thinker_config"]
    ac, tc = th["audio_config"], th["text_config"]
    with open(os.path.join(src, "preprocessor_config.json"), encoding="utf-8") as f:
        pc = json.load(f)
    rate = pc.get("sampling_rate", 16000)
    aligner = "timestamp_token_id" in cfg
    ck = Checkpoint(src)
    AT, DT = "thinker.audio_tower.", "thinker.model."

    M, C, D = ac["num_mel_bins"], ac["downsample_hidden_size"], ac["d_model"]
    F, O = ac["encoder_ffn_dim"], ac["output_dim"]
    H, MLP, V = tc["hidden_size"], tc["intermediate_size"], tc["vocab_size"]
    HD, QH, KH = tc["head_dim"], tc["num_attention_heads"], tc["num_key_value_heads"]
    NFFT, HOP = pc.get("n_fft", 400), pc.get("hop_length", 160)
    F3 = M // 8
    # a class, or a regular expression over the tensors' names ("dec\\.l[0-3]\\.gate")
    # with "2:" in front, the same choice for two int8 planes in place of float32
    two = [k[2:] for k in f32_classes if k.startswith("2:")]
    f32_classes = [k for k in f32_classes if not k.startswith("2:")]
    # the convolutions and the tied embedding read their int8 directly, and would ignore a plane
    for bad in {"conv", "lm", "embed"} & set(two):
        raise ValueError("--f32 2:%s: two planes are for enc, qkv, att and mlp" % bad)
    names = [re.compile(k) for k in f32_classes if k not in CLASSES]
    names2 = [re.compile(k) for k in two if k not in CLASSES]
    for bad in names2:
        if "." not in bad.pattern:
            raise ValueError(
                "--f32 2:%s: the classes are %s" % (bad.pattern, ", ".join(CLASSES))
            )
    for bad in names:
        if "." not in bad.pattern:
            raise ValueError(
                "--f32 %s: the classes are %s" % (bad.pattern, ", ".join(CLASSES))
            )

    pieces, types, merges, sp = tokenizer(src, V)
    tensors = []

    def f32(name, a):
        a = np.asarray(a, np.float32)
        tensors.append((name, pkf.F32, a.shape, a))

    def mat(name, m, klass):
        if klass in f32_classes or any(r.fullmatch(name) for r in names):
            p = panels_f32(m)
            tensors.append((name, pkf.F32, p.shape, p))
        else:
            q, s = pkf.quantize_q8(m)
            tensors.append((name, pkf.Q8, q.shape, q))
            tensors.append((name + ".scale", pkf.F32, s.shape, s))
            if klass in two or any(r.fullmatch(name) for r in names2):
                low = np.asarray(m, np.float64) - pkf.dequantize_q8(q, s)
                q2, s2 = pkf.quantize_q8(low.astype(np.float32))
                tensors.append((name + ".lo", pkf.Q8, q2.shape, q2))
                tensors.append((name + ".lo.scale", pkf.F32, s2.shape, s2))

    def lin(dst_name, src_name, klass):
        mat(dst_name, ck.get(src_name + ".weight"), klass)
        f32(dst_name + ".b", ck.get(src_name + ".bias"))

    # the features
    bins = NFFT // 2 + 1
    f32("mel.fb", mel_filterbank(M, NFFT, rate))
    f32("mel.dft", panels_f32(dft_matrix(NFFT, bins)))

    # the subsampling: torch's image is [freq][time], libpiquito's [time][freq]
    w = ck.get(AT + "conv2d1.weight")[:, 0]  # [C][freq][time]
    f32("enc.conv0.w", w.transpose(0, 2, 1).reshape(C, 9))
    f32("enc.conv0.b", ck.get(AT + "conv2d1.bias"))
    for i in (2, 3):
        w = ck.get(AT + "conv2d%d.weight" % i)  # [C][C][freq][time]
        # one 9 C-input matrix: taps time-major, then channels
        w = w.transpose(0, 3, 2, 1).reshape(C, 9 * C)
        mat("enc.conv%d.w" % (i - 1), w, "conv")
        f32("enc.conv%d.b" % (i - 1), ck.get(AT + "conv2d%d.bias" % i))
    # torch's column c F3 + f becomes f C + c: activations stay channel-last
    w = ck.get(AT + "conv_out.weight").reshape(D, C, F3).transpose(0, 2, 1)
    mat("enc.out", w.reshape(D, F3 * C), "conv")
    f32("enc.pos", sinusoids(13, D))

    # the encoder's layers
    for i in range(ac["encoder_layers"]):
        p, q = AT + "layers.%d." % i, "enc.l%d." % i
        f32(q + "n1.w", ck.get(p + "self_attn_layer_norm.weight"))
        f32(q + "n1.b", ck.get(p + "self_attn_layer_norm.bias"))
        for a, b in (
            ("q", "q_proj"),
            ("k", "k_proj"),
            ("v", "v_proj"),
            ("o", "out_proj"),
        ):
            lin(q + a, p + "self_attn." + b, "enc")
        f32(q + "n2.w", ck.get(p + "final_layer_norm.weight"))
        f32(q + "n2.b", ck.get(p + "final_layer_norm.bias"))
        lin(q + "fc1", p + "fc1", "enc")
        lin(q + "fc2", p + "fc2", "enc")
    f32("enc.post.w", ck.get(AT + "ln_post.weight"))
    f32("enc.post.b", ck.get(AT + "ln_post.bias"))
    lin("enc.proj1", AT + "proj1", "enc")
    lin("enc.proj2", AT + "proj2", "enc")

    # the decoder
    embed = ck.get(DT + "embed_tokens.weight")
    lm = ck.get("thinker.lm_head.weight")
    q, s = pkf.quantize_q8(embed)
    tensors.append(("dec.embed", pkf.Q8, q.shape, q))
    tensors.append(("dec.embed.scale", pkf.F32, s.shape, s))
    if "embed" in f32_classes:
        f32("dec.embedf", embed)
    if aligner:
        pad = (-lm.shape[0]) % 16
        mat("dec.lm", np.concatenate([lm, np.zeros((pad, H), np.float32)]), "lm")
    elif lm.shape != embed.shape or not np.array_equal(lm, embed):
        raise ValueError(
            "lm_head and embed_tokens differ: tied weights are assumed here"
        )
    elif "lm" in f32_classes:
        mat("dec.lm", lm, "lm")
    del embed, lm, q, s
    for i in range(tc["num_hidden_layers"]):
        p, q = DT + "layers.%d." % i, "dec.l%d." % i
        f32(q + "in", ck.get(p + "input_layernorm.weight"))
        f32(q + "post", ck.get(p + "post_attention_layernorm.weight"))
        f32(q + "qn", ck.get(p + "self_attn.q_norm.weight"))
        f32(q + "kn", ck.get(p + "self_attn.k_norm.weight"))
        for a, b in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj")):
            mat(q + a, ck.get(p + "self_attn.%s.weight" % b), "qkv")
        mat(q + "o", ck.get(p + "self_attn.o_proj.weight"), "att")
        mat(q + "gate", ck.get(p + "mlp.gate_proj.weight"), "mlp")
        mat(q + "up", ck.get(p + "mlp.up_proj.weight"), "mlp")
        mat(q + "down", ck.get(p + "mlp.down_proj.weight"), "mlp")
    f32("dec.norm", ck.get(DT + "norm.weight"))
    rs = tc.get("rope_scaling") or {}
    f32("dec.rope", rope_freqs(HD, tc.get("rope_theta", rs.get("rope_theta", 1e6))))
    tensors.append(("tok.merges", pkf.U32, merges.shape, merges))

    # vad_src: Silero's ONNX file, "-" for none, or [(name, array)] already
    # (qwen_tiny's random ones)
    has_vad = vad_src not in (None, "-")
    vad_sha = ""
    if isinstance(vad_src, list):
        vad = [(n, np.asarray(a, np.float32)) for n, a in vad_src]
    elif has_vad:
        vad, vad_sha = silero.tensors(vad_src)
    if has_vad:
        tensors += [(n, pkf.F32, a.shape, a) for n, a in vad]

    with open(os.path.join(src, "generation_config.json"), encoding="utf-8") as f:
        eos = json.load(f)["eos_token_id"]
    eos = eos if isinstance(eos, list) else [eos]
    params = [
        ("aligner", int(aligner)),
        ("sample_rate", rate),
        ("n_fft", NFFT),
        ("hop_length", HOP),
        ("n_mels", M),
        ("n_samples_min", int(0.5 * rate)),
        ("enc_layers", ac["encoder_layers"]),
        ("enc_d", D),
        ("enc_heads", ac["encoder_attention_heads"]),
        ("enc_ff", F),
        ("enc_out", O),
        ("sub_channels", C),
        ("chunk_mels", ac["n_window"] * 2),
        ("window_mels", ac["n_window_infer"]),
        ("ln_eps", float(1e-5)),
        ("dec_layers", tc["num_hidden_layers"]),
        ("dec_hidden", H),
        ("dec_mlp", MLP),
        ("dec_heads", QH),
        ("dec_kv_heads", KH),
        ("dec_head_dim", HD),
        ("rms_eps", float(tc["rms_norm_eps"])),
        ("vocab", V),
        ("n_merges", int(merges.shape[0])),
        ("tok_eos0", int(eos[0])),
        ("tok_eos1", int(eos[-1])),
        ("tok_im_start", sp["<|im_start|>"]),
        ("tok_im_end", sp["<|im_end|>"]),
        ("tok_audio_start", sp["<|audio_start|>"]),
        ("tok_audio_pad", sp["<|audio_pad|>"]),
        ("tok_audio_end", sp["<|audio_end|>"]),
        ("tok_asr_text", sp.get("<asr_text>", 0)),
    ]
    if aligner:
        params += [
            ("tok_timestamp", int(cfg["timestamp_token_id"])),
            ("timestamp_ms", int(cfg["timestamp_segment_time"])),
            ("fa_classes", int(th["classify_num"])),
        ]

    name = os.path.basename(os.path.normpath(src))
    h = hashlib.sha256()
    for p in ck.paths:
        with open(p, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
    n_params = sum(int(np.prod(ck.shape(k))) for k in ck.names())
    meta = {
        "family": "Qwen3-ASR",
        "params": "%.0fM" % (n_params / 1e6),
        "source": "Qwen/" + name,
        "source_sha256": h.hexdigest(),
        "card": "https://huggingface.co/Qwen/" + name,
        "license": "apache-2.0",
        "credit": "Alibaba Qwen team",
        "notice": (
            "%s by the Alibaba Qwen team, https://huggingface.co/Qwen/%s, licensed "
            "Apache-2.0. This file holds its weights rounded to int8 and "
            "rearranged by piquito-tools." % (name, name)
        ),
        "languages": ",".join(language_codes(cfg.get("support_languages", []))),
    }
    rev = revision(ck.paths[0])
    if rev:
        meta["revision"] = rev
    if has_vad and vad_sha:
        meta["vad"] = (
            "Silero VAD (github.com/snakers4/silero-vad), MIT, "
            "Copyright (c) 2020-present Silero Team"
        )
        meta["vad_sha256"] = vad_sha
    elif has_vad:
        meta["vad"] = "Silero VAD's shapes, random weights, for the checks"
    meta["recipe"] = "qwen: matrices q8; float32: %s" % (
        ",".join(f32_classes) or "none"
    )
    sha = git_sha()
    meta["converter"] = "piquito-tools %s%s" % (__version__, " " + sha if sha else "")
    meta["converted"] = datetime.date.today().isoformat()
    # the first release that reads the file as written here: tok.merges is
    # type 3 (core/pkf.h), and the loader asks a "qwen3-asr" file its
    # languages, licence and source (core/model.c, validate_meta)
    meta["pktito_min"] = __version__

    size = pkf.write(
        dst, ARCH, name, params, tensors, pkf.vocab_blob(pieces, types, ""), meta
    )
    log(
        "  wrote %s: %d tensors, %.1f MB, in %.0f s"
        % (dst, len(tensors), size / 1e6, time.time() - t0)
    )
    return dst
