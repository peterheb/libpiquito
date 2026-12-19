"""Cohere Transcribe 2's checkpoint and Silero's silero_vad.onnx to one .pkf.

    piquito-tools cohere cohere-transcribe-2.0-nano/ silero_vad.onnx out.pkf

The directory is the HuggingFace repository's: model.safetensors (bfloat16,
under the names of Cohere's own training code, which transformers' loader
renames), config.json, processor_config.json and tokenizer.json. This reads
them with numpy alone and lays the numbers out as core/pkf.h's "cohere-asr"
says (docs/COHERE.md):

  - a matrix is PK_Q8, int8 with a float32 scale a row, or with --f32 its
    class float32 in pk_k_gemm_f32's panels, or with "2:class" two int8
    planes, the second the first's rounding error (about 14 bits a weight
    through the same kernel). Which of them a release holds is a
    measurement, tools/cohere_quantcheck.py's. The alignment's CTC head is
    the checkpoint's own bfloat16, in the same panels (PK_BF16);
  - the folds are exact in float64 and rounded once: the convolution
    module's BatchNorm into its depthwise convolution, and the Conformer's
    0.5 on each feed-forward into its last matrix and bias;
  - the features are NeMo's, the ones Parakeet's file carries, with the
    filterbank and window transformers' extractor makes (slaney_filters):
    the checkpoint's own are bfloat16.

The alignment heads (aux_ctc.*, word times) are in the file as float32 but
for the CTC head's matrix, with the alignment tokenizer as tables over the
transcript's pieces (align_tables).
"""

import datetime
import json
import os
import time
import unicodedata

import numpy as np

from . import __version__, pkf, safetensors, silero
from .convert import front_matter, git_sha, revision, sha256_file

ARCH = "cohere-asr"

# The classes --f32 names, and the matrices of each
CLASSES = (
    "sub",  # the subsampling's pointwise convolutions and its projection
    "ff",  # the encoder's feed-forwards
    "att",  # the encoder's q, k, v
    "atto",  # the encoder's attention output
    "conv",  # the convolution module's pointwise convolutions
    "bridge",  # the encoder's output to the decoder's width
    "self",  # the decoder's self-attention
    "cross",  # the decoder's cross-attention
    "mlp",  # the decoder's feed-forward
    "head",  # the output head, the embedding's matrix as a product
    "embed",  # the embedding's rows as the decoder reads them
    "align",  # the alignment's CTC head
)

BN_EPS = 1e-5  # torch.nn.BatchNorm1d's default, which the checkpoint keeps


def panels_f32(m):
    """A matrix [rows][cols] in pk_k_gemm_f32's panels: W(k, r) at
    ((r / 16) cols + k) 16 + r % 16."""
    rows, cols = m.shape
    assert rows % 16 == 0
    p = np.asarray(m, np.float32).reshape(rows // 16, 16, cols).transpose(0, 2, 1)
    return np.ascontiguousarray(p).reshape(rows, cols)


class Layout:
    """core/pkf.h's tensors, in file order."""

    def __init__(self, f32=()):
        self.out = []
        # Every matrix int8 (docs/COHERE.md, "The quantization") but the
        # alignment's CTC head: in int8 it moves 109 of 2239 Japanese words
        # by an 80 ms frame or more where float32 moves 20 ("Word times",
        # 2026-12-07). It is kept as the checkpoint has it, bfloat16, whose
        # float32 would be the same numbers and 23 MB of zeros in nano
        self.mode = {"align": "h"}
        for c in f32:
            how = c[0] if c[:2] in ("2:", "8:") else "f"
            c = c[2:] if how != "f" else c
            if c not in CLASSES:
                raise ValueError("--f32: %r is none of %s" % (c, ", ".join(CLASSES)))
            self.mode[c] = how

    def f32(self, name, arr):
        arr = np.asarray(arr, np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("%s is not finite" % name)
        self.out.append((name, pkf.F32, arr.shape, arr))

    def i32(self, name, arr):
        arr = np.ascontiguousarray(arr, dtype="<i4")
        self.out.append((name, pkf.I32, arr.shape, arr))

    def q8(self, name, m):
        q, s = pkf.quantize_q8(m)
        self.out.append((name, pkf.Q8, q.shape, q))
        self.out.append((name + ".scale", pkf.F32, s.shape, s))

    def mat(self, name, m, cls):
        """A matrix of class cls as the file holds it"""
        m = np.asarray(m, np.float64)
        mode = self.mode.get(cls, "8")
        if mode == "f":
            self.out.append((name, pkf.F32, m.shape, panels_f32(m)))
            return
        if mode == "h":
            try:
                h = pkf.f32_bf16(panels_f32(m))
            except ValueError as e:
                raise ValueError("%s: %s" % (name, e)) from None
            self.out.append((name, pkf.BF16, m.shape, h))
            return
        self.q8(name, m)
        if mode == "2":
            q, s = self.out[-2][3], self.out[-1][3]
            self.q8(name + ".lo", m - pkf.dequantize_q8(q, s).astype(np.float64))


def pieces(tok):
    """The tokenizer's pieces by id, and each one's type: a byte piece
    "<0xNN>" is PIECE_BYTE, a token transformers adds (the prompt's) a
    control piece, which writes nothing."""
    vocab = tok["model"]["vocab"]
    out = [None] * len(vocab)
    for t, i in vocab.items():
        out[i] = t
    if None in out:
        raise ValueError("the tokenizer's ids are not 0 .. n-1")
    types = [1] * len(out)
    for a in tok["added_tokens"]:
        if out[a["id"]] != a["content"]:
            raise ValueError("added token %r is not piece %d" % (a["content"], a["id"]))
        types[a["id"]] = 2 if a["content"] == "<unk>" else 3
    for i, t in enumerate(out):
        if len(t) == 6 and t.startswith("<0x") and t.endswith(">") and types[i] == 1:
            int(t[3:5], 16)
            types[i] = 6
    return out, types


def file_pieces(pcs, types):
    """The pieces as the file holds them: a byte piece "<0xNN>" is its one
    byte, which may be part of a character and is no text alone."""
    return [bytes([int(p[3:5], 16)]) if t == 6 else p for p, t in zip(pcs, types)]


def slaney_filters(n_mels, n_fft, rate):
    """transformers' mel_filter_bank(norm="slaney", mel_scale="slaney") from
    0 to rate / 2, [n_mels][n_fft / 2 + 1], as CohereAsrFeatureExtractor
    makes it: triangles on Slaney's mel scale (linear to 1 kHz, then
    logarithmic), each of unit area, float32 before its scale as there."""

    def to_hz(mel):
        hz = 200.0 * mel / 3.0
        log = mel >= 15.0
        hz[log] = 1000.0 * np.exp(np.log(6.4) / 27.0 * (mel[log] - 15.0))
        return hz

    top = rate / 2
    mel_top = (
        15.0 + np.log(top / 1000.0) * (27.0 / np.log(6.4))
        if top >= 1000
        else 3.0 * top / 200.0
    )
    edges = to_hz(np.linspace(0.0, mel_top, n_mels + 2))
    bins = np.linspace(0, rate // 2, n_fft // 2 + 1)
    width = np.diff(edges)
    slopes = edges[None, :] - bins[:, None]
    down = -slopes[:, :-2] / width[:-1]
    up = slopes[:, 2:] / width[1:]
    fb = np.maximum(0.0, np.minimum(down, up)).astype(np.float32)
    fb *= (2.0 / (edges[2:] - edges[:-2]))[None, :]
    return fb.T


def char_class(ch):
    """What the alignment tokenizer's normalizer does with a character
    (CLASS_* in core/cohere_align.c), and whether it is a letter"""
    cat = unicodedata.category(ch)
    if ch == ".":
        c = 3
    elif ch == "\u066b":
        c = 4
    elif ch.isspace() or "\x1c" <= ch <= "\x1f":
        c = 5
    elif cat[0] in "CPS":
        c = 1
    elif cat in ("Nd", "No"):
        c = 2
    else:
        c = 0
    return c | (8 if cat[0] == "L" else 0)


def align_tables(L, pcs, types, atok):
    """The tables core/cohere_align.c turns a word into the alignment
    head's labels with (core/pkf.h, "cohere-asr").

    The alignment tokenizer is the transcript's own BPE with fewer pieces
    and fewer merges, over text that is NFKC, case-folded and without
    punctuation. So a label is told by its piece in the transcript's
    vocabulary, a merge by the pieces it joins, and the text's folding and
    its characters' classes are tables made here from Python's unicodedata,
    so that the engine needs no Unicode tables of its own.
    """
    ids = {t: i for i, t in enumerate(pcs)}
    avocab = atok["model"]["vocab"]
    labels = max(avocab.values()) + 1
    piece = np.full(len(pcs), -1, np.int64)
    for t, i in avocab.items():
        if t == "<unk>":
            continue
        if t not in ids:
            raise ValueError(
                "the alignment tokenizer's piece %r is not one of the transcript's" % t
            )
        piece[ids[t]] = i
    blank = avocab["\u2581"]
    if blank != labels - 1:
        raise ValueError("the alignment head's blank is not its last label")
    merges = []
    for rank, (a, b) in enumerate(atok["model"]["merges"]):
        if a not in avocab or b not in avocab or a + b not in avocab:
            raise ValueError("an alignment merge of pieces it has not: %r %r" % (a, b))
        merges.append((ids[a], ids[b], ids[a + b], rank))
    merges.sort()
    # The characters: every one Unicode folds to something else, and the
    # vocabulary's, with the piece that is the character alone. A
    # character the vocabulary cannot write reaches a transcript through
    # byte pieces, so the folding is all of Unicode's, not the vocabulary's.
    vocab_chars = set(ch for t, ty in zip(pcs, types) if ty == 1 for ch in t)
    rows, folds, klass = [], [], []
    for cp in range(0x110000):
        ch = chr(cp)
        cat = unicodedata.category(ch)
        c = char_class(ch)
        if c and klass and klass[-1][1] == cp - 1 and klass[-1][2] == c:
            klass[-1][1] = cp
        elif c:
            klass.append([cp, cp, c])
        if cat in ("Cn", "Cs", "Co"):
            continue
        f = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", ch).casefold())
        if f == ch and ch not in vocab_chars:
            continue
        one = ids.get(ch, -1)
        rows.append(
            (
                cp,
                one if one >= 0 and piece[one] >= 0 else -1,
                len(folds),
                len(f) if f != ch else 0,
            )
        )
        if f != ch:
            folds += [ord(x) for x in f]
    # what a combining mark of the vocabulary's makes with a character
    # before it: NFC's part of NFKC, for the marks a transcript can hold
    compose = []
    for mark in sorted(ch for ch in vocab_chars if unicodedata.category(ch)[0] == "M"):
        for base in sorted(vocab_chars):
            c = unicodedata.normalize("NFC", base + mark)
            if len(c) == 1:
                compose.append((ord(base), ord(mark), ord(c)))
    compose = sorted(set(compose))
    L.i32("align.piece", piece)
    L.i32("align.merge", np.array(merges, np.int64).reshape(-1, 4))
    L.i32("align.char", np.array(rows, np.int64).reshape(-1, 4))
    L.i32("align.fold", np.array(folds + [0], np.int64))
    L.i32("align.class", np.array(klass, np.int64).reshape(-1, 3))
    L.i32("align.compose", np.array(compose + [(0, 0, 0)], np.int64).reshape(-1, 3))
    return labels


def align_tensors(L, g, cfg, tok, atok):
    """The alignment heads (transformers' CohereAsrV2AlignmentHead): the
    CTC head over one block's output, and the word boundary head over
    another's and the features, a frame of 10 ms."""
    ac, D, M = (
        cfg["alignment_head_config"],
        cfg["encoder_config"]["hidden_size"],
        cfg["encoder_config"]["num_mel_bins"],
    )
    pcs, types = pieces(tok)
    labels = align_tables(L, pcs, types, atok)
    Hh, Kk = ac["hidden_size"], ac["kernel_size"]
    if (
        labels != ac["vocab_size"]
        or Hh % 32
        or Kk % 2 == 0
        or ac.get("hidden_act", "gelu") != "gelu"
    ):
        raise ValueError("an alignment head this does not know")
    pre = "aux_ctc.heads.%d.net.1." % ac["word_timestamp_layer"]
    # the CTC head, its rows made whole panels: the rows past the labels are 0
    rows = -(-labels // 16) * 16
    w = np.zeros((rows, D))
    w[:labels] = g(pre + "weight")[:, :, 0]
    b = np.zeros(rows)
    b[:labels] = g(pre + "bias")
    L.mat("align.ctc", w, "align")
    L.f32("align.ctc.b", b)
    bh = "aux_ctc.boundary_head."
    L.f32("align.enc", panels_f32(g(bh + "enc_proj.weight")))
    L.f32("align.enc.b", g(bh + "enc_proj.bias"))
    L.f32("align.sub", g(bh + "sub"))
    # a convolution's input at a frame is its taps' frames end to end: [k][c]
    mel = g(bh + "mel_proj.weight")
    if mel.shape != (Hh, M, 5):
        raise ValueError("a mel projection this does not know")
    L.f32("align.mel", panels_f32(mel.transpose(0, 2, 1).reshape(Hh, 5 * M)))
    L.f32("align.mel.b", g(bh + "mel_proj.bias"))
    dil = ac["word_boundary_dilations"]
    for i, d in enumerate(dil):
        p, o = bh + "blocks.%d." % i, "align.b%d." % i
        L.f32(o + "norm.w", g(p + "norm.weight"))
        L.f32(o + "norm.b", g(p + "norm.bias"))
        L.f32(
            o + "conv",
            panels_f32(g(p + "conv.weight").transpose(0, 2, 1).reshape(Hh, Kk * Hh)),
        )
        L.f32(o + "conv.b", g(p + "conv.bias"))
        L.f32(o + "pw", panels_f32(g(p + "pw.weight")[:, :, 0]))
        L.f32(o + "pw.b", g(p + "pw.bias"))
    L.f32("align.out.w", g(bh + "out.weight")[:, :, 0])
    L.f32("align.out.b", g(bh + "out.bias"))
    L.i32("align.dil", np.array(dil, np.int64))
    return dict(
        labels=labels,
        ctc_layer=ac["word_timestamp_layer"],
        boundary_layer=ac["word_boundary_layer"],
        hidden=Hh,
        kernel=Kk,
        blocks=len(dil),
    )


def pack(ck, cfg, fe, tok, gen, pc, atok, f32=()):
    """A checkpoint's tensors (ck: names(), get(name), shape(name)) and its
    configuration, the JSON files' contents, as the file's: the Layout with
    its tensors, the params, the pieces and their types, and the names of
    the checkpoint's tensors that were read. tools/piquito_tools/tiny.py
    calls this with a checkpoint of its own making."""
    ec, dc = cfg["encoder_config"], cfg["decoder_config"]
    used = set()

    def g(name):
        used.add(name)
        return ck.get(name).astype(np.float64)

    D, F, C, M = (
        ec["hidden_size"],
        ec["intermediate_size"],
        ec["subsampling_conv_channels"],
        ec["num_mel_bins"],
    )
    K, EH = ec["conv_kernel_size"], ec["num_attention_heads"]
    H, P, HD = dc["hidden_size"], dc["intermediate_size"], dc["head_dim"]
    QH, KH, V = dc["num_attention_heads"], dc["num_key_value_heads"], dc["vocab_size"]
    N = fe["n_fft"]
    if ec["subsampling_factor"] != 8 or ec["subsampling_conv_kernel_size"] != 3:
        raise ValueError("a subsampling other than three 3x3 stride-2 stages")
    if ec["hidden_act"] != "silu" or ec.get("subsampling_act", "silu") != "silu":
        raise ValueError("an activation other than SiLU")
    if not ec["qk_norm"] or ec["feed_forward_residual_scale"] != 0.5:
        raise ValueError("an encoder block this does not fold")
    if ec["rope_parameters"]["rope_type"] != "default":
        raise ValueError("a RoPE other than the default")
    if not cfg["tie_word_embeddings"]:
        raise ValueError("an output head that is not the embedding")

    L = Layout(f32)
    k = np.arange(N // 2)
    # The checkpoint's own filterbank and window are there in bfloat16, as
    # its weights are: 0.3% of a filter's peak and 0.002 of the window off
    # the ones transformers' extractor makes, which are the reference's.
    used.update(("preprocessor.featurizer.fb", "preprocessor.featurizer.window"))
    if ck.get("preprocessor.featurizer.fb").shape != (1, M, N // 2 + 1):
        raise ValueError("a filterbank this does not know")
    L.f32("mel.fb", slaney_filters(M, N, fe["sampling_rate"]))
    n = np.arange(fe["win_length"], dtype=np.float64)
    L.f32("mel.window", 0.5 - 0.5 * np.cos(2 * np.pi * n / (fe["win_length"] - 1)))
    L.f32("mel.fft.cos", np.cos(2 * np.pi * k / N))
    L.f32("mel.fft.sin", np.sin(2 * np.pi * k / N))

    # the subsampling: conv.0 from one channel, then (depthwise, pointwise)
    # at conv.2/3 and conv.5/6, the activations between having no weights
    pre = "encoder.pre_encode."
    L.f32("sub.conv0.w", g(pre + "conv.0.weight").reshape(C, 9))
    L.f32("sub.conv0.b", g(pre + "conv.0.bias"))
    for i, (dw, pw) in enumerate(((2, 3), (5, 6)), 1):
        L.f32("sub.dw%d.w" % i, g(pre + "conv.%d.weight" % dw).reshape(C, 9))
        L.f32("sub.dw%d.b" % i, g(pre + "conv.%d.bias" % dw))
        L.mat("sub.pw%d.w" % i, g(pre + "conv.%d.weight" % pw).reshape(C, C), "sub")
        L.f32("sub.pw%d.b" % i, g(pre + "conv.%d.bias" % pw))
    # the checkpoint's column c*Fq + f, Fq = M/8 frequencies, becomes f*C + c:
    # libpiquito keeps the subsampling's activations channel-last
    Fq = M // 8
    w = g(pre + "out.weight").reshape(D, C, Fq).transpose(0, 2, 1).reshape(D, Fq * C)
    L.mat("sub.out.w", w, "sub")
    L.f32("sub.out.b", g(pre + "out.bias"))

    def rope(dim, theta):
        # theta ** (-2i / dim), rounded once from float64: what core/model.c
        # holds the file to. torch forms it in float32, a few ulp from this
        # in places (element 26 of the encoder's 48 is 3), which moves an
        # angle by less than a float32's rounding of the angle itself.
        return (float(theta) ** (-np.arange(0, dim, 2, dtype=np.float64) / dim)).astype(
            np.float32
        )

    L.f32("enc.rope", rope(D // EH, ec["rope_parameters"]["rope_theta"]))
    for i in range(ec["num_hidden_layers"]):
        p, o = "encoder.layers.%d." % i, "l%d." % i
        for ff, src_ff in (("ff1", "feed_forward1"), ("ff2", "feed_forward2")):
            L.f32(o + ff + ".norm", g(p + "norm_" + src_ff + ".weight"))
            for part, scale in (("gate", 1.0), ("up", 1.0), ("down", 0.5)):
                L.mat(
                    o + ff + "." + part,
                    scale * g(p + src_ff + "." + part + "_proj.weight"),
                    "ff",
                )
                L.f32(
                    o + ff + "." + part + ".b",
                    scale * g(p + src_ff + "." + part + "_proj.bias"),
                )
        L.f32(o + "att.norm", g(p + "norm_self_att.weight"))
        for part in "qkv":
            L.mat(
                o + "att." + part, g(p + "self_attn.linear_" + part + ".weight"), "att"
            )
        L.f32(o + "att.qn", g(p + "self_attn.q_norm.weight"))
        L.f32(o + "att.kn", g(p + "self_attn.k_norm.weight"))
        L.mat(o + "att.o", g(p + "self_attn.linear_out.weight"), "atto")
        L.f32(o + "att.o.b", g(p + "self_attn.linear_out.bias"))
        L.f32(o + "conv.norm", g(p + "norm_conv.weight"))
        L.mat(o + "conv.pw1", g(p + "conv.pointwise_conv1.weight")[:, :, 0], "conv")
        L.f32(o + "conv.pw1.b", g(p + "conv.pointwise_conv1.bias"))
        # BatchNorm (inference) after the depthwise convolution, folded in:
        # y = (conv(x) + b - mean) * gamma / sqrt(var + eps) + beta
        bn = p + "conv.batch_norm."
        a = g(bn + "weight") / np.sqrt(g(bn + "running_var") + BN_EPS)
        L.f32(o + "conv.dw", g(p + "conv.depthwise_conv.weight")[:, 0, :] * a[:, None])
        L.f32(
            o + "conv.dw.b",
            (g(p + "conv.depthwise_conv.bias") - g(bn + "running_mean")) * a
            + g(bn + "bias"),
        )
        used.add(bn + "num_batches_tracked")
        L.mat(o + "conv.pw2", g(p + "conv.pointwise_conv2.weight")[:, :, 0], "conv")
        L.f32(o + "conv.pw2.b", g(p + "conv.pointwise_conv2.bias"))
    L.f32("enc.norm", g("encoder.final_norm.weight"))

    dec = "transf_decoder._decoder."
    L.mat("bridge", g(dec + "encoder_bridge.weight"), "bridge")
    emb = g(dec + "embedding.token_embedding.weight")
    if emb.shape != (V, H) or V % 16:
        raise ValueError("an embedding of %s" % (emb.shape,))
    if L.mode.get("embed") == "f":
        L.f32("dec.embed", emb)
    else:
        L.q8("dec.embed", emb)
    if L.mode.get("head") or L.mode.get("embed") == "f":
        # the head as a matrix of its own where it is not dec.embed's int8
        L.mode.setdefault("head", "f")
        L.mat("dec.head", emb, "head")
    L.f32("dec.rope", rope(HD, dc["rope_parameters"]["rope_theta"]))
    for i in range(dc["num_hidden_layers"]):
        p, o = dec + "layers.%d." % i, "dec.l%d." % i
        for att, src_att, norm, cls in (
            ("self", "self_attention", "self_norm", "self"),
            ("cross", "cross_attention", "cross_norm", "cross"),
        ):
            L.f32(o + att + ".norm", g(p + norm + ".weight"))
            for part in "qkvo":
                L.mat(
                    o + att + "." + part,
                    g(p + src_att + "." + part + "_proj.weight"),
                    cls,
                )
            L.f32(o + att + ".qn", g(p + src_att + ".q_norm.weight"))
            L.f32(o + att + ".kn", g(p + src_att + ".k_norm.weight"))
        L.f32(o + "mlp.norm", g(p + "ffn_norm.weight"))
        for part in ("gate", "up", "down"):
            L.mat(o + "mlp." + part, g(p + "ffn." + part + "_proj.weight"), "mlp")
    L.f32("dec.norm", g(dec + "final_norm.weight"))

    al = align_tensors(L, g, cfg, tok, atok)
    left = sorted(n for n in ck.names() if n not in used)
    if left:
        raise ValueError("tensors this does not know: %s" % ", ".join(left))

    pcs, types = pieces(tok)
    if len(pcs) != V:
        raise ValueError(
            "the tokenizer has %d pieces and the decoder %d" % (len(pcs), V)
        )
    ids = {t: i for i, t in enumerate(pcs)}
    params = [
        ("sample_rate", fe["sampling_rate"]),
        ("n_fft", N),
        ("win_length", fe["win_length"]),
        ("hop_length", fe["hop_length"]),
        ("n_mels", M),
        ("preemph", float(fe["preemphasis"])),
        ("log_guard", float(2**-24)),  # LOG_ZERO_GUARD_VALUE
        ("norm_eps", 1e-5),  # EPSILON
        ("n_layers", ec["num_hidden_layers"]),
        ("d_model", D),
        ("n_heads", EH),
        ("ff_dim", F),
        ("conv_kernel", K),
        ("sub_channels", C),
        ("rms_eps", float(ec["rms_norm_eps"])),
        ("rope_theta", float(ec["rope_parameters"]["rope_theta"])),
        ("vocab", V),
        ("dec_layers", dc["num_hidden_layers"]),
        ("dec_hidden", H),
        ("dec_mlp", P),
        ("dec_heads", QH),
        ("dec_kv_heads", KH),
        ("dec_head_dim", HD),
        ("dec_rms_eps", float(dc["rms_norm_eps"])),
        ("dec_rope_theta", float(dc["rope_parameters"]["rope_theta"])),
        ("max_tokens", gen["max_length"]),
        ("tok_start", cfg["decoder_start_token_id"]),
        ("tok_eos", cfg["eos_token_id"]),
        ("tok_context", ids["<|startofcontext|>"]),
        ("tok_transcript", ids["<|startoftranscript|>"]),
        ("tok_pnc", ids["<|pnc|>"]),
        ("tok_verbatim", ids["<|verbatim|>"]),
        ("tok_clean", ids["<|clean|>"]),
        ("tok_unklang", ids["<|unklang|>"]),
        ("align_labels", al["labels"]),
        ("align_ctc_layer", al["ctc_layer"]),
        ("align_boundary_layer", al["boundary_layer"]),
        ("align_hidden", al["hidden"]),
        ("align_kernel", al["kernel"]),
        ("align_blocks", al["blocks"]),
        ("align_gn_eps", 1e-5),  # torch.nn.GroupNorm's
        ("align_window", int(pc.get("word_boundary_window_frames", 48))),
        ("align_penalty", float(pc.get("word_boundary_penalty", 0.05))),
        ("align_min_frames", int(pc.get("word_boundary_min_duration_frames", 6))),
    ]
    return L, params, pcs, types, used


def convert(src, vad_src, dst, f32=(), log=print):
    t0 = time.time()
    ck = safetensors.Checkpoint(src)

    def load(*path):
        with open(os.path.join(src, *path), encoding="utf-8") as f:
            return json.load(f)

    pc = load("processor_config.json")
    L, params, pcs, types, used = pack(
        ck,
        load("config.json"),
        pc["feature_extractor"],
        load("tokenizer.json"),
        load("generation_config.json"),
        pc,
        load("alignment_tokenizer", "tokenizer.json"),
        f32,
    )
    log("  read %s: %d tensors" % (src, len(used)))

    tensors = L.out
    vad, vad_sha = silero.tensors(vad_src)
    tensors += [(n, pkf.F32, arr.shape, arr) for n, arr in vad]

    # the directory is the repository's clone, under its name
    repo = "CohereLabs/" + os.path.basename(os.path.normpath(os.path.abspath(src)))
    if not repo.startswith("CohereLabs/cohere-transcribe-"):
        raise ValueError(
            "%s: name the directory as the repository, cohere-transcribe-2.0-nano" % src
        )
    name = repo.split("/")[1]
    card = os.path.join(src, "README.md")
    fm = front_matter(card)
    weights = os.path.join(src, "model.safetensors")
    n_params = sum(int(np.prod(ck.shape(n))) for n in used if "num_batches" not in n)
    meta = {
        "family": "Cohere Transcribe",
        "params": "%.0fM" % (n_params / 1e6),
        "source": repo,
        "source_file": "model.safetensors",
    }
    rev = revision(weights)
    if rev:
        meta["revision"] = rev
    meta["source_sha256"] = sha256_file(weights)
    meta["card"] = "https://huggingface.co/" + repo
    meta["license"] = fm.get("license", "apache-2.0")
    meta["credit"] = "Cohere"
    meta["notice"] = (
        "%s by Cohere and Cohere Labs, https://huggingface.co/%s, licensed "
        "Apache-2.0 (www.apache.org/licenses/LICENSE-2.0). This file holds its "
        "weights rounded to int8 and rearranged by piquito-tools, a change to "
        "the original under section 4(b) of that licence." % (name, repo)
    )
    meta["languages"] = ",".join(pc["prompt_slots"]["language"]["values"])
    meta["vad"] = (
        "Silero VAD (github.com/snakers4/silero-vad), MIT, Copyright (c) 2020-present Silero Team"
    )
    meta["vad_source_file"] = os.path.basename(vad_src)
    meta["vad_sha256"] = vad_sha
    kept = ", ".join(
        "%s %s" % (c, "float32" if m == "f" else "two planes")
        for c, m in L.mode.items()
    )
    meta["recipe"] = (
        "cohere: matrices q8 (int8, a scale a row)%s; activations int8 in blocks of 32"
        % ("; " + kept if kept else "")
    )
    sha = git_sha()
    meta["converter"] = "piquito-tools %s%s" % (__version__, " " + sha if sha else "")
    meta["converted"] = datetime.date.today().isoformat()
    # the first release that reads the file as it is written here: this
    # one, a pre-release as its release (core/piquito.h, PIQUITO_VERSION)
    meta["pktito_min"] = __version__.split("-")[0]

    vocab = pkf.vocab_blob(file_pieces(pcs, types), types, "")
    size = pkf.write(dst, ARCH, name, params, tensors, vocab, meta)
    log(
        "  wrote %s: %d tensors, %.1f MB, in %.0f s"
        % (dst, len(tensors), size / 1e6, time.time() - t0)
    )
    return dst
