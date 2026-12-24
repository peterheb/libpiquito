"""A tiny .pkf: every tensor, param and piece type a real one has, at sizes
that make it a megabyte, with seeded random weights.

    piquito-tools tiny tests/data/tiny.pkf
    piquito-tools tiny --diarizer tests/data/tiny-diar.pkf

It is not a speech recognizer; it is what the C side's checks run on when
they want a model whose every byte they can afford to touch. tests/pkfcheck
builds its malformed corpus from it and runs the whole engine on it under
the sanitizers, and its odd widths (a head of 16, two layers, a 16-band
filterbank with an empty band, 32 subsampling channels) reach shapes the
real models never call the kernels with.

The diarizer's ("sortformer", core/diar.c) is the same idea: Nemotron 3
Diarization's tensors at a tenth of a megabyte, with a speaker cache small
enough that a few seconds go through many chunks and cuts, and shapes the
real model does not have: five speakers, a row every two stacked frames of
four, a chunk with left context.

The bytes are a function of the seed alone - no date, no git stamp - so
the committed file is reproducible. Float values sit on a grid of 1/64,
which keeps git's copy of the file small.
"""

import hashlib

import numpy as np

from . import canon, convert, pkf, spm

SEED = 20261020

PIECES = (
    [
        ("<unk>", spm.UNKNOWN),
        ("<s>", spm.CONTROL),
        ("<|en|>", spm.USER_DEFINED),
        ("<unused>", spm.UNUSED),
        (spm.SPACE, spm.NORMAL),
        (spm.SPACE + "the", spm.NORMAL),
        (spm.SPACE + "a", spm.NORMAL),
        ("s", spm.NORMAL),
        ("ing", spm.NORMAL),
        (",", spm.NORMAL),
        (".", spm.NORMAL),
        ("?", spm.NORMAL),
        ("!", spm.NORMAL),
        ("'", spm.NORMAL),
        ("-", spm.NORMAL),
        ("¿", spm.NORMAL),
        ("¡", spm.NORMAL),
        (spm.SPACE + "été", spm.NORMAL),
        ("€", spm.NORMAL),
        ("日本", spm.NORMAL),
        (spm.SPACE + "Ü", spm.NORMAL),
        (spm.SPACE + "\U0001f600", spm.NORMAL),
    ]
    + [(c, spm.NORMAL) for c in "xyzkqwvb"]
    + [(spm.SPACE + c, spm.NORMAL) for c in "dfghjlmnpr"]
)

ARCH = [
    ("sample_rate", 16000),
    ("n_fft", 512),
    ("win_length", 400),
    ("hop_length", 160),
    ("n_mels", 16),
    ("preemph", 0.97),
    ("log_guard", 2.0**-24),
    ("norm_eps", 1e-5),
    ("n_layers", 2),
    ("d_model", 64),
    ("n_heads", 4),
    ("ff_dim", 128),
    ("conv_kernel", 9),
    ("sub_channels", 32),
    ("ln_eps", 1e-5),
    ("vocab", len(PIECES)),
    ("pred_hidden", 32),
    ("pred_layers", 2),
    ("joint_hidden", 32),
    ("max_symbols", 10),
]
DURATIONS = [0, 1, 2, 3, 4]


def _grid(a):
    return np.round(np.asarray(a, np.float64) * 64) / 64


def vad_tensors(rng):
    """Silero VAD's 16 kHz shapes, random weights, its exact window and
    twiddles: [(name, float64 array)], for this file and tiny Qwen's
    (qwen_tiny), whose CLI runs cut a recording at its segments too."""
    out = []

    def f32(name, arr):
        out.append((name, np.asarray(arr, np.float64)))

    n = 256
    f32("vad.stft.window", 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n))
    j = np.arange(n // 2)
    f32("vad.fft.cos", np.cos(2 * np.pi * j / n))
    f32("vad.fft.sin", np.sin(2 * np.pi * j / n))
    for i, (cin, cout) in enumerate([(129, 128), (128, 64), (64, 64), (64, 128)]):
        f32(
            "vad.conv%d.w" % (i + 1),
            _grid(rng.standard_normal((3 * cin, cout)) / np.sqrt(3 * cin)),
        )
        f32("vad.conv%d.b" % (i + 1), _grid(0.1 * rng.standard_normal(cout)))
    f32("vad.lstm.wx", _grid(rng.standard_normal((128, 512)) / np.sqrt(128)))
    f32("vad.lstm.wh", _grid(rng.standard_normal((128, 512)) / np.sqrt(128)))
    f32("vad.lstm.b", _grid(0.1 * rng.standard_normal(512)))
    f32("vad.head.w", _grid(rng.standard_normal(128) / np.sqrt(128)))
    # a head that leans to speech, so that a long recording has segments for
    # the CLI to cut into chunks
    f32("vad.head.b", np.array([2.0]))
    return out


def tensors(rng):
    """[(name, type, dims, array)] in file order."""
    a = dict(ARCH)
    D, F, C, M = a["d_model"], a["ff_dim"], a["sub_channels"], a["n_mels"]
    K, V, P, J, N = (
        a["conv_kernel"],
        a["vocab"],
        a["pred_hidden"],
        a["joint_hidden"],
        a["n_fft"],
    )
    out = []

    def f32(name, arr):
        arr = np.asarray(arr, np.float32)
        out.append((name, pkf.F32, arr.shape, arr))

    def q8(name, rows, cols, rows_used=None):
        m = rng.standard_normal((rows, cols)) / np.sqrt(cols)
        if rows_used is not None:
            m[rows_used:] = 0
        q, s = pkf.quantize_q8(m)
        out.append((name, pkf.Q8, q.shape, q))
        out.append((name + ".scale", pkf.F32, s.shape, s))

    def norm(name):
        f32(name + ".w", _grid(1 + 0.1 * rng.standard_normal(D)))
        f32(name + ".b", _grid(0.1 * rng.standard_normal(D)))

    # a triangular filterbank over the bins, band 0 left empty: the engine
    # must read a band with no nonzero bin
    bins = N // 2 + 1
    fb = np.zeros((M, bins))
    edges = np.linspace(1, bins - 1, M + 2)
    k = np.arange(bins)
    for b in range(1, M):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        fb[b] = np.maximum(0, np.minimum((k - lo) / (mid - lo), (hi - k) / (hi - mid)))
    f32("mel.fb", _grid(fb))
    f32("mel.window", np.hanning(a["win_length"]))
    j = np.arange(N // 2)
    f32("mel.fft.cos", np.cos(2 * np.pi * j / N))
    f32("mel.fft.sin", np.sin(2 * np.pi * j / N))
    f32("pos.freq", canon.pos_freq(D))

    for s in ("conv0", "dw1", "pw1", "dw2", "pw2"):
        if s.startswith("pw"):
            q8("sub.%s.w" % s, C, C)
        else:
            f32("sub.%s.w" % s, _grid(rng.standard_normal((C, 9)) / 3))
        f32("sub.%s.b" % s, _grid(0.1 * rng.standard_normal(C)))
    q8("sub.out.w", D, C * M // 8)
    f32("sub.out.b", _grid(0.1 * rng.standard_normal(D)))

    for i in range(a["n_layers"]):
        p = "l%d." % i
        norm(p + "ff1.norm")
        q8(p + "ff1.up", F, D)
        q8(p + "ff1.down", D, F)
        norm(p + "att.norm")
        for m in ("q", "k", "v", "pos", "o"):
            q8(p + "att." + m, D, D)
        f32(p + "att.bias_u", _grid(0.1 * rng.standard_normal(D)))
        f32(p + "att.bias_v", _grid(0.1 * rng.standard_normal(D)))
        norm(p + "conv.norm")
        q8(p + "conv.pw1", 2 * D, D)
        f32(p + "conv.dw", _grid(rng.standard_normal((D, K)) / 3))
        f32(p + "conv.dw_b", _grid(0.1 * rng.standard_normal(D)))
        q8(p + "conv.pw2", D, D)
        norm(p + "ff2.norm")
        q8(p + "ff2.up", F, D)
        q8(p + "ff2.down", D, F)
        norm(p + "out.norm")

    emb = _grid(rng.standard_normal((V + 1, P)))
    emb[V] = 0  # the blank is zeros
    f32("dec.embed", emb)
    for i in range(a["pred_layers"]):
        q8("dec.l%d.wx" % i, 4 * P, P)
        q8("dec.l%d.wh" % i, 4 * P, P)
        f32("dec.l%d.b" % i, _grid(0.1 * rng.standard_normal(4 * P)))
    q8("joint.enc.w", J, D)
    f32("joint.enc.b", _grid(0.1 * rng.standard_normal(J)))
    q8("joint.pred.w", J, P)
    f32("joint.pred.b", _grid(0.1 * rng.standard_normal(J)))
    rows = V + 1 + len(DURATIONS)
    pad = (-rows) % 16
    q8("joint.out.w", rows + pad, J, rows_used=rows)
    f32(
        "joint.out.b",
        np.concatenate([_grid(0.1 * rng.standard_normal(rows)), np.zeros(pad)]),
    )

    for name, arr in vad_tensors(rng):
        f32(name, arr)
    return out


DIAR_ARCH = [
    ("sample_rate", 16000),
    ("n_fft", 512),
    ("win_length", 400),
    ("hop_length", 160),
    ("n_mels", 16),
    ("preemph", 0.97),
    ("log_guard", 2.0**-24),
    ("n_layers", 2),
    ("d_model", 64),
    ("n_heads", 2),
    ("ff_dim", 128),
    ("ln_eps", 1e-5),
    ("rope_theta", 10000.0),
    ("stack", 4),
    ("proj_dim", 32),
    ("upsample", 2),
    ("n_spk", 5),
    ("chunk_len", 6),
    ("chunk_left", 1),
    ("chunk_right", 2),
    ("fifo_len", 3),
    ("cache_len", 20),
    ("update_period", 4),
    ("sil_frames", 1),
    ("score_threshold", 0.25),
    ("boost_latest", 0.05),
    ("strong_boost", 0.75),
    ("weak_boost", 1.5),
    ("min_pos_scores", 0.5),
]


def diar_tensors(rng):
    """The diarizer's [(name, type, dims, array)] in file order
    (diarconvert.layout's)."""
    from . import diarconvert

    a = dict(DIAR_ARCH)
    D, F, M, N = a["d_model"], a["ff_dim"], a["n_mels"], a["n_fft"]
    P, U, S = a["proj_dim"], a["upsample"], a["n_spk"]
    out = []

    def f32(name, arr):
        arr = np.asarray(arr, np.float32)
        out.append((name, pkf.F32, arr.shape, arr))

    def q8(name, rows, cols, rows_used=None):
        m = rng.standard_normal((rows, cols)) / np.sqrt(cols)
        if rows_used is not None:
            m[rows_used:] = 0
        q, s = pkf.quantize_q8(m)
        out.append((name, pkf.Q8, q.shape, q))
        out.append((name + ".scale", pkf.F32, s.shape, s))

    def norm(name, n=D):
        f32(name + ".w", _grid(1 + 0.1 * rng.standard_normal(n)))
        f32(name + ".b", _grid(0.1 * rng.standard_normal(n)))

    bins = N // 2 + 1
    fb = np.zeros((M, bins))
    edges = np.linspace(1, bins - 1, M + 2)
    k = np.arange(bins)
    for b in range(1, M):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        fb[b] = np.maximum(0, np.minimum((k - lo) / (mid - lo), (hi - k) / (hi - mid)))
    f32("mel.fb", _grid(fb))
    f32("mel.window", np.hanning(a["win_length"]))
    j = np.arange(N // 2)
    f32("mel.fft.cos", np.cos(2 * np.pi * j / N))
    f32("mel.fft.sin", np.sin(2 * np.pi * j / N))
    f32("rope.freq", diarconvert.rope_freq(dict(a, rope_base=a["rope_theta"])))
    q8("stack", D, a["stack"] * M)
    norm("embed_norm")
    for i in range(a["n_layers"]):
        p = "l%d." % i
        norm(p + "att.norm")
        for m in ("q", "k", "v", "o"):
            q8(p + "att." + m, D, D)
        f32(p + "att.o.b", _grid(0.1 * rng.standard_normal(D)))
        norm(p + "ff.norm")
        q8(p + "ff.up", F, D)
        f32(p + "ff.up.b", _grid(0.1 * rng.standard_normal(F)))
        q8(p + "ff.down", D, F)
        f32(p + "ff.down.b", _grid(0.1 * rng.standard_normal(D)))
    norm("final_norm")
    q8("proj", P, D)
    f32("proj.b", _grid(0.1 * rng.standard_normal(P)))
    q8("up", U * P, 3 * P)
    f32("up.b", _grid(0.1 * rng.standard_normal(U * P)))
    q8("head.hidden", P, P)
    f32("head.hidden.b", _grid(0.1 * rng.standard_normal(P)))
    pad = (-S) % 16
    q8("head.out", S + pad, P, rows_used=S)
    f32(
        "head.out.b",
        np.concatenate([_grid(0.1 * rng.standard_normal(S)), np.zeros(pad)]),
    )
    f32("sil", _grid(rng.standard_normal(D)))
    return out


def write_diarizer(path):
    rng = np.random.default_rng(SEED)
    ts = diar_tensors(rng)
    meta = {
        "family": "tiny",
        "params": "%.0fK" % (sum(int(np.prod(d)) for _, _, d, _ in ts) / 1e3),
        "source": "piquito-tools tiny --diarizer, seed %d" % SEED,
        "license": "MIT",
        "notice": "Synthetic weights for libpiquito's checks: seeded random, not a diarizer.",
    }
    return pkf.write(path, "sortformer", "piquito-tiny-diar", DIAR_ARCH, ts, b"", meta)


def write(path):
    rng = np.random.default_rng(SEED)
    params = list(ARCH) + [("n_durations", len(DURATIONS))]
    params += [("dur%d" % i, d) for i, d in enumerate(DURATIONS)]
    pieces = [p for p, _ in PIECES]
    vocab = pkf.vocab_blob(pieces, [t for _, t in PIECES], convert.punctuation(pieces))
    ts = tensors(rng)
    meta = {
        "family": "tiny",
        "params": "%.0fK" % (sum(int(np.prod(d)) for _, _, d, _ in ts) / 1e3),
        "source": "piquito-tools tiny, seed %d" % SEED,
        "license": "MIT",
        "notice": "Synthetic weights for libpiquito's checks: seeded random, not a speech recognizer.",
    }
    return pkf.write(path, "parakeet-tdt", "piquito-tiny", params, ts, vocab, meta)


# A speaker embedder's ("redimnet2", core/embed.c): every kind of tensor
# ReDimNet2 has at a few hundred kilobytes, and shapes B0 to B6 do not: 4
# channels by 12 bands, a frequency stride of 3, a stage with no time
# context, an expansion of 3, a time stride of 2, a 64-point FFT over 48
# samples every 16
EMBED_CONFIG = {
    "C": 4,
    "F": 12,
    "block_1d_type": "conv+att",
    "block_2d_type": "basic_resnet",
    "causal": "none",
    "compress_tconvs": True,
    "emb_bn": False,
    "embed_dim": 24,
    "feat_type": "tf",
    "fm_weigthing_type": "NC",
    "global_context_att": True,
    "group_divisor": 1,
    "hop_length": 16,
    "pooling_func": "ASTP",
    "return_2d_output": True,
    "spec_in_channels": 1,
    "spec_params": {
        "do_preemph": True,
        "do_spec_aug": False,
        "norm_signal": True,
        "n_fft": 64,
        "win_length": 48,
    },
    "stages_setup": [
        [[1, 1], 1, 2, [[3, 3]], 4],
        [[3, 1], 1, 1, [[3, 3]], None],
        [[1, 2], 2, 1, [[3, 3]], 6],
        [[2, 1], 1, 3, [[3, 3]], 12],
    ],
}


def embed_frontend(a):
    """The features' tensors as upstream's SpectralFeaturesTF builds them
    (layers/features_tf.py): the DFT's cos and sin kernels [bins][win],
    windowed by a symmetric Hamming window, and the mel filterbank [F][bins]
    from 20 to 7600 Hz."""
    n, win, F, rate = a["n_fft"], a["win"], a["F"], a["sample_rate"]
    w = (0.54 - 0.46 * np.cos(2 * np.pi * np.arange(win) / (win - 1))).astype(
        np.float32
    )
    k = np.arange(n)
    re = np.cos(2 * np.pi * np.outer(k, k) / n).astype(np.float32)[:win, : n // 2]
    im = np.sin(2 * np.pi * np.outer(k, k) / n).astype(np.float32)[:win, : n // 2]

    def hz2mel(hz):
        return 2595 * np.log10(1 + hz / 700.0)

    mel = np.linspace(hz2mel(20), hz2mel(7600), F + 2)
    at = hz2mel(np.linspace(0, rate // 2, n // 2))[1:].reshape(-1, 1)
    lo = (at - mel[:-2]) / (mel[1:-1] - mel[:-2])
    hi = (mel[2:] - at) / (mel[2:] - mel[1:-1])
    fb = np.vstack([np.zeros((1, F)), np.maximum(0, np.minimum(lo, hi))])
    return (re * w[:, None]).T, (im * w[:, None]).T, fb.astype(np.float32).T


def embed_state(rng, a):
    """A state dict for EMBED_CONFIG: every entry redimnet2.names lists, at
    its 2-D shape, seeded random on the grid but for the frontend's"""
    from . import redimnet2

    re, im, fb = embed_frontend(a)
    fixed = {
        "spec.torchfbank.1.flipped_filter": np.array([-0.97, 1.0], np.float32),
        "spec.torchfbank.2.real_kernel_pt": re,
        "spec.torchfbank.2.image_kernel_pt": im,
        "spec.torchfbank.2.melbanks_pt": fb,
    }
    state = {}
    for logical, pk, shape in redimnet2.names(a):
        if pk is None:
            x = np.array(7, np.int64)
        elif logical in fixed:
            x = fixed[logical]
        elif logical.endswith("running_var"):
            x = _grid(0.5 + rng.random(shape))
        elif len(shape) == 1 and logical.endswith(".weight"):
            x = _grid(1 + 0.1 * rng.standard_normal(shape))
        elif len(shape) == 2:
            x = _grid(rng.standard_normal(shape) / np.sqrt(shape[1]))
        else:
            x = _grid(0.1 * rng.standard_normal(shape))
        state[logical] = x if pk is None else np.asarray(x, np.float32)
    return state


def write_embedder(path):
    import json

    from . import redimnet2

    rng = np.random.default_rng(SEED)
    a = redimnet2.arch(EMBED_CONFIG)
    ts, layout = redimnet2.pack(embed_state(rng, a), a, "q8")
    meta = {
        "family": "tiny",
        "task": "embed",
        "source": "piquito-tools tiny --embedder, seed %d" % SEED,
        "license": "MIT",
        "notice": "Synthetic weights for libpiquito's checks: seeded random, not a speaker embedder.",
        "model_config": json.dumps(redimnet2.config_json(EMBED_CONFIG)),
        "state_layout": json.dumps(layout, separators=(",", ":")),
    }
    return pkf.write(
        path, "redimnet2", "piquito-tiny-embed", redimnet2.params(a), ts, b"", meta
    )


# A Cohere Transcribe 2 file's ("cohere-asr", core/cohere.h): a checkpoint
# of seeded random tensors under the names the real one has, through the
# converter's own pack, so that the tiny file has every tensor, param and
# table a real one has, the word times' among them. Its vocabulary has the
# prompt's tokens, byte pieces, and pieces enough for words in two scripts;
# its alignment tokenizer a few merges, a fold (É to é) and a character
# with no piece of its own.
COHERE = dict(
    D=64,
    heads=4,
    F=96,
    C=32,
    M=16,
    K=9,
    layers=2,
    H=64,
    P=96,
    QH=4,
    KH=2,
    HD=16,
    dec_layers=2,
    A=32,
    AK=5,
)
COHERE_DILATIONS = [1, 2]
COHERE_CONTROL = [
    "<unk>",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|endoftext|>",
    "<|pnc|>",
    "<|verbatim|>",
    "<|clean|>",
    "<|unklang|>",
    "<|en|>",
    "<|ja|>",
]
COHERE_TEXT = (
    [spm.SPACE]
    + list("abcdefghijklmnopqrstuvwxyz")
    + [spm.SPACE + "a", spm.SPACE + "the", "th", "he", "the", "in", "ing"]
    + list(".,?'35")
    + ["日", "本", "é", "É", "ü", "€", spm.SPACE + "é", spm.SPACE + "\U0001f600"]
)
COHERE_MERGES = [
    ("t", "h"),
    ("th", "e"),
    (spm.SPACE, "the"),
    (spm.SPACE, "a"),
    ("i", "n"),
    ("in", "g"),
    ("h", "e"),
]


class _Checkpoint:
    def __init__(self):
        self.t = {}

    def names(self):
        return list(self.t)

    def get(self, name):
        return self.t[name]

    def shape(self, name):
        return self.t[name].shape


def cohere_tokenizers():
    """The transcript's tokenizer and the alignment's, as tokenizer.json has them"""
    pieces = COHERE_CONTROL + COHERE_TEXT + ["<0x%02X>" % b for b in range(256)]
    pieces += [spm.SPACE + c for c in "bcdefghijklmnop"][: -len(pieces) % 16]
    tok = {
        "model": {"vocab": {p: i for i, p in enumerate(pieces)}},
        "added_tokens": [{"id": i, "content": p} for i, p in enumerate(COHERE_CONTROL)],
    }
    # the alignment's: the bytes, the text's pieces but the capital, the
    # symbol and the punctuation, and the word mark last, its blank
    kept = [
        p
        for p in COHERE_TEXT[1:]
        if p not in ("É", "€", ".", ",", "?", "'") and "\U0001f600" not in p
    ]
    avocab = ["<unk>"] + ["<0x%02X>" % b for b in range(256)] + kept + [spm.SPACE]
    atok = {
        "model": {
            "vocab": {p: i for i, p in enumerate(avocab)},
            "merges": [list(m) for m in COHERE_MERGES],
        }
    }
    return pieces, tok, atok


def cohere_checkpoint(rng, n_pieces, n_labels):
    c = COHERE
    D, F, C, M, K, H, P, A = (
        c["D"],
        c["F"],
        c["C"],
        c["M"],
        c["K"],
        c["H"],
        c["P"],
        c["A"],
    )
    Q, KV, dk = c["QH"] * c["HD"], c["KH"] * c["HD"], c["D"] // c["heads"]
    ck = _Checkpoint()

    def w(name, *shape):
        fan = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        scale = 1 / np.sqrt(fan) if len(shape) > 1 else 0.1
        ck.t[name] = _grid(scale * rng.standard_normal(shape)).astype(np.float32)

    def one(name, n):
        ck.t[name] = _grid(1 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    ck.t["preprocessor.featurizer.fb"] = np.zeros((1, M, 257), np.float32)
    ck.t["preprocessor.featurizer.window"] = np.zeros(400, np.float32)
    pre = "encoder.pre_encode."
    for i in (0, 2, 5):
        w(pre + "conv.%d.weight" % i, C, 1, 3, 3)
        w(pre + "conv.%d.bias" % i, C)
    for i in (3, 6):
        w(pre + "conv.%d.weight" % i, C, C, 1, 1)
        w(pre + "conv.%d.bias" % i, C)
    w(pre + "out.weight", D, C * (M // 8))
    w(pre + "out.bias", D)
    for i in range(c["layers"]):
        p = "encoder.layers.%d." % i
        for ff in ("feed_forward1", "feed_forward2"):
            one(p + "norm_" + ff + ".weight", D)
            for part, rows, cols in (("gate", F, D), ("up", F, D), ("down", D, F)):
                w(p + ff + "." + part + "_proj.weight", rows, cols)
                w(p + ff + "." + part + "_proj.bias", rows)
        one(p + "norm_self_att.weight", D)
        for part in ("q", "k", "v", "out"):
            w(p + "self_attn.linear_" + part + ".weight", D, D)
        one(p + "self_attn.q_norm.weight", dk)
        one(p + "self_attn.k_norm.weight", dk)
        w(p + "self_attn.linear_out.bias", D)
        one(p + "norm_conv.weight", D)
        w(p + "conv.pointwise_conv1.weight", 2 * D, D, 1)
        w(p + "conv.pointwise_conv1.bias", 2 * D)
        w(p + "conv.depthwise_conv.weight", D, 1, K)
        w(p + "conv.depthwise_conv.bias", D)
        one(p + "conv.batch_norm.weight", D)
        w(p + "conv.batch_norm.bias", D)
        w(p + "conv.batch_norm.running_mean", D)
        ck.t[p + "conv.batch_norm.running_var"] = _grid(0.5 + rng.random(D)).astype(
            np.float32
        )
        w(p + "conv.pointwise_conv2.weight", D, D, 1)
        w(p + "conv.pointwise_conv2.bias", D)
    one("encoder.final_norm.weight", D)
    dec = "transf_decoder._decoder."
    w(dec + "encoder_bridge.weight", H, D)
    w(dec + "embedding.token_embedding.weight", n_pieces, H)
    for i in range(c["dec_layers"]):
        p = dec + "layers.%d." % i
        for att, norm, kv_rows in (
            ("self_attention", "self_norm", KV),
            ("cross_attention", "cross_norm", Q),
        ):
            one(p + norm + ".weight", H)
            w(p + att + ".q_proj.weight", Q, H)
            w(p + att + ".k_proj.weight", kv_rows, H)
            w(p + att + ".v_proj.weight", kv_rows, H)
            w(p + att + ".o_proj.weight", H, Q)
            one(p + att + ".q_norm.weight", c["HD"])
            one(p + att + ".k_norm.weight", c["HD"])
        one(p + "ffn_norm.weight", H)
        w(p + "ffn.gate_proj.weight", P, H)
        w(p + "ffn.up_proj.weight", P, H)
        w(p + "ffn.down_proj.weight", H, P)
    one(dec + "final_norm.weight", H)
    w("aux_ctc.heads.0.net.1.weight", n_labels, D, 1)
    w("aux_ctc.heads.0.net.1.bias", n_labels)
    bh = "aux_ctc.boundary_head."
    w(bh + "enc_proj.weight", A, D)
    w(bh + "enc_proj.bias", A)
    w(bh + "sub", 8, A)
    w(bh + "mel_proj.weight", A, M, 5)
    w(bh + "mel_proj.bias", A)
    for i in range(len(COHERE_DILATIONS)):
        one(bh + "blocks.%d.norm.weight" % i, A)
        w(bh + "blocks.%d.norm.bias" % i, A)
        w(bh + "blocks.%d.conv.weight" % i, A, A, c["AK"])
        w(bh + "blocks.%d.conv.bias" % i, A)
        w(bh + "blocks.%d.pw.weight" % i, A, A, 1)
        w(bh + "blocks.%d.pw.bias" % i, A)
    w(bh + "out.weight", 2, A, 1)
    w(bh + "out.bias", 2)
    return ck


def write_cohere(path):
    from . import cohere

    rng = np.random.default_rng(SEED)
    c = COHERE
    pieces, tok, atok = cohere_tokenizers()
    n_labels = len(atok["model"]["vocab"])
    rope = {"rope_type": "default", "rope_theta": 10000.0}
    cfg = {
        "encoder_config": {
            "hidden_size": c["D"],
            "intermediate_size": c["F"],
            "subsampling_conv_channels": c["C"],
            "num_mel_bins": c["M"],
            "conv_kernel_size": c["K"],
            "num_attention_heads": c["heads"],
            "num_hidden_layers": c["layers"],
            "subsampling_factor": 8,
            "subsampling_conv_kernel_size": 3,
            "hidden_act": "silu",
            "qk_norm": True,
            "feed_forward_residual_scale": 0.5,
            "rope_parameters": rope,
            "rms_norm_eps": 1e-6,
        },
        "decoder_config": {
            "hidden_size": c["H"],
            "intermediate_size": c["P"],
            "head_dim": c["HD"],
            "num_attention_heads": c["QH"],
            "num_key_value_heads": c["KH"],
            "num_hidden_layers": c["dec_layers"],
            "vocab_size": len(pieces),
            "rope_parameters": rope,
            "rms_norm_eps": 1e-6,
        },
        "alignment_head_config": {
            "word_timestamp_layer": 0,
            "word_boundary_layer": 1,
            "vocab_size": n_labels,
            "hidden_size": c["A"],
            "kernel_size": c["AK"],
            "word_boundary_dilations": COHERE_DILATIONS,
        },
        "tie_word_embeddings": True,
        "decoder_start_token_id": pieces.index(spm.SPACE),
        "eos_token_id": pieces.index("<|endoftext|>"),
    }
    fe = {
        "sampling_rate": 16000,
        "n_fft": 512,
        "win_length": 400,
        "hop_length": 160,
        "preemphasis": 0.97,
    }
    # a reach and a shortest word of a few frames, so that a few seconds
    # of random scores meet the placement's limits
    pc = {
        "word_boundary_window_frames": 12,
        "word_boundary_penalty": 0.05,
        "word_boundary_min_duration_frames": 2,
    }
    L, params, pcs, types, _ = cohere.pack(
        cohere_checkpoint(rng, len(pieces), n_labels),
        cfg,
        fe,
        tok,
        {"max_length": 32},
        pc,
        atok,
        (),
    )
    ts = L.out + [
        t for t in tensors(np.random.default_rng(SEED)) if t[0].startswith("vad.")
    ]
    meta = {
        "family": "tiny",
        "params": "%.0fK" % (sum(int(np.prod(d)) for _, _, d, _ in ts) / 1e3),
        "source": "piquito-tools tiny --cohere, seed %d" % SEED,
        # there is no checkpoint: what a real file's digest of one stands for
        "source_sha256": hashlib.sha256(
            b"piquito-tools tiny --cohere, seed %d" % SEED
        ).hexdigest(),
        "license": "MIT",
        "notice": "Synthetic weights for libpiquito's checks: seeded random, not a speech recognizer.",
        "languages": "en,ja",
        "pktito_min": "0.9.9",
    }
    vocab = pkf.vocab_blob(cohere.file_pieces(pcs, types), types, "")
    return pkf.write(path, cohere.ARCH, "piquito-tiny-cohere", params, ts, vocab, meta)


def _htk_mel_fb(n_mels, n_fft, rate):
    def hz_to_mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel_to_hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    all_freqs = np.linspace(0.0, rate / 2.0, n_fft // 2 + 1)
    m_pts = np.linspace(hz_to_mel(0.0), hz_to_mel(rate / 2.0), n_mels + 2)
    f_pts = mel_to_hz(m_pts)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / f_diff[:-1]
    up = slopes[:, 2:] / f_diff[1:]
    return np.maximum(0.0, np.minimum(down, up)).astype(np.float32)  # [bins, n_mels]


def write_gigaam(path):
    """Tiny deterministic GigaAM Multilingual v2 (`gigaam-rnnt`) .pkf for C checks."""
    from . import gigaam

    rng = np.random.default_rng(SEED)
    M, N = 16, 320
    C1, C2, C3 = 16, 16, 32
    F3 = ((M - 1) // 2 - 1) // 2  # 3 -> fe_in = 96
    D, qd, vd = 32, 16, 16
    ds_list = (1, 2)
    dims = (32, 64)
    layers_list = (2, 2)
    heads_list = (2, 4)
    ff_mults = (2, 1)
    kernels = (3, 3)
    langs = ["en", "ru"]
    lang_dim = 16
    fusion_h = 32
    V, P, J = 32, 32, 32
    film_layers = [0, 2]

    ck = _Checkpoint()

    def w(name, *shape):
        fan = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        scale = 1.0 / np.sqrt(fan) if len(shape) > 1 else 0.1
        ck.t[name] = _grid(scale * rng.standard_normal(shape)).astype(np.float32)

    def one(name, n):
        ck.t[name] = _grid(1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    ck.t["model.preprocessor.featurizer.0.mel_scale.fb"] = _htk_mel_fb(M, N, 16000)
    n = np.arange(N, dtype=np.float64)
    ck.t["model.preprocessor.featurizer.0.spectrogram.window"] = (
        0.5 - 0.5 * np.cos(2.0 * np.pi * n / N)
    ).astype(np.float32)

    fe = "model.encoder.encoder_embed."
    w(fe + "conv1.weight", C1, 1, 3, 3)
    w(fe + "conv1.bias", C1)
    w(fe + "conv2.weight", C2, C1, 3, 3)
    w(fe + "conv2.bias", C2)
    w(fe + "conv3.weight", C3, C2, 3, 3)
    w(fe + "conv3.bias", C3)
    w(fe + "convnext.depthwise_conv.weight", C3, 1, 3, 3)
    w(fe + "convnext.depthwise_conv.bias", C3)
    w(fe + "convnext.pointwise_conv1.weight", 3 * C3, C3, 1, 1)
    w(fe + "convnext.pointwise_conv1.bias", 3 * C3)
    w(fe + "convnext.pointwise_conv2.weight", C3, 3 * C3, 1, 1)
    w(fe + "convnext.pointwise_conv2.bias", C3)
    w(fe + "out.weight", D, C3 * F3)
    w(fe + "out.bias", D)

    gidx = 0
    for s, (ds, Ds, Ls, Hs, fm, Ks) in enumerate(
        zip(ds_list, dims, layers_list, heads_list, ff_mults, kernels)
    ):
        Fs = Ds * fm
        sp = "model.encoder.encoder.encoders.%d." % s
        w(sp + "proj.weight", Ds, ds * D)
        ck.t[sp + "input_scale"] = np.array([1.0], dtype=np.float32)
        ck.t[sp + "residual_scales"] = _grid(np.array([-1.0] + [1.0 / Ls] * Ls)).astype(
            np.float32
        )
        for l in range(Ls):
            lp = "%slayers.%d." % (sp, l)
            for ff in ("feed_forward1", "feed_forward2"):
                w(lp + ff + ".in_proj.weight", Fs, Ds)
                w(lp + ff + ".in_proj.bias", Fs)
                w(lp + ff + ".out_proj.weight", Ds, Fs)
                w(lp + ff + ".out_proj.bias", Ds)
            one(lp + "self_attn.in_norm.weight", Ds)
            w(lp + "self_attn.qk_in_proj.weight", 2 * Ds, Ds)
            w(lp + "self_attn.qk_in_proj.bias", 2 * Ds)
            w(lp + "self_attn.vg_in_proj.weight", 3 * Ds, Ds)
            w(lp + "self_attn.vg_in_proj.bias", 3 * Ds)
            w(lp + "self_attn.out_proj.weight", Ds, Ds)
            w(lp + "self_attn.out_proj.bias", Ds)
            w(lp + "conv_module.in_proj.weight", 2 * Ds, Ds)
            w(lp + "conv_module.in_proj.bias", 2 * Ds)
            w(lp + "conv_module.depthwise_conv.weight", Ds, 1, Ks)
            w(lp + "conv_module.depthwise_conv.bias", Ds)
            w(lp + "conv_module.weighted_mean.weights", Ds)
            w(lp + "conv_module.out_proj.weight", Ds, Ds)
            w(lp + "conv_module.out_proj.bias", Ds)
            one(lp + "norm.weight", Ds)
            if gidx in film_layers:
                fp = "model.encoder.language_film.projections.%d." % gidx
                w(fp + "weight", 2 * Ds, lang_dim)
                w(fp + "bias", 2 * Ds)
            gidx += 1

    ck.t["model.encoder.encoder.out_norm.scale"] = np.array(0.2, dtype=np.float32)
    ck.t["model.encoder.encoder.out_norm.eps"] = np.array(0.1, dtype=np.float32)
    w("model.language_embedding.weight", len(langs) + 1, lang_dim)
    w("model.language_fusion.kernel.0.weight", fusion_h, D + lang_dim)
    w("model.language_fusion.kernel.0.bias", fusion_h)
    w("model.language_fusion.kernel.3.weight", D, fusion_h)
    w("model.language_fusion.kernel.3.bias", D)

    w("model.heads.e2e.decoder.embed.weight", V + 1, P)
    ck.t["model.heads.e2e.decoder.embed.weight"][V] = 0.0
    w("model.heads.e2e.decoder.lstm.weight_ih_l0", 4 * P, P)
    w("model.heads.e2e.decoder.lstm.weight_hh_l0", 4 * P, P)
    w("model.heads.e2e.decoder.lstm.bias_ih_l0", 4 * P)
    w("model.heads.e2e.decoder.lstm.bias_hh_l0", 4 * P)
    w("model.heads.e2e.joint.enc.weight", J, D)
    w("model.heads.e2e.joint.enc.bias", J)
    w("model.heads.e2e.joint.pred.weight", J, P)
    w("model.heads.e2e.joint.pred.bias", J)
    w("model.heads.e2e.joint.joint_net.1.weight", V + 1, J)
    w("model.heads.e2e.joint.joint_net.1.bias", V + 1)
    # Bias blank slightly so random weights emit a handful of words without looping
    ck.t["model.heads.e2e.joint.joint_net.1.bias"][V] = 0.45

    pieces = (
        ["<unk>", spm.SPACE]
        + [spm.SPACE + c for c in "abcdefghij"]
        + list("klmnopqrstuvwxyz")
        + ["€", spm.SPACE + "é", spm.SPACE + "\U0001f600", "."]
    )
    assert len(pieces) == V
    types = [spm.UNKNOWN] + [spm.NORMAL] * (V - 1)
    sp_model = spm.Model.__new__(spm.Model)
    sp_model.pieces, sp_model.types = pieces, types
    sp_model.byte_fallback = False

    cfg = {
        "cfg": {
            "preprocessor": {
                "sample_rate": 16000,
                "n_fft": N,
                "win_length": N,
                "hop_length": 160,
                "features": M,
                "center": False,
            },
            "encoder": {
                "causal_frontend": True,
                "frontend_channels": "%d,%d,%d" % (C1, C2, C3),
                "downsampling_factor": ",".join(map(str, ds_list)),
                "encoder_dim": ",".join(map(str, dims)),
                "num_encoder_layers": ",".join(map(str, layers_list)),
                "num_heads": ",".join(map(str, heads_list)),
                "query_head_dim": ",".join([str(qd)] * len(ds_list)),
                "value_head_dim": ",".join([str(vd)] * len(ds_list)),
                "feedforward_multiple": ",".join(map(str, ff_mults)),
                "conv_params": ",".join(map(str, kernels)),
            },
            "heads": {
                "e2e": {
                    "decoder": {
                        "num_classes": V + 1,
                        "pred_hidden": P,
                        "pred_rnn_layers": 1,
                    },
                    "joint": {
                        "enc_hidden": D,
                        "pred_hidden": P,
                        "joint_hidden": J,
                        "num_classes": V + 1,
                    },
                }
            },
            "decodings": {"e2e": {"max_symbols_per_step": 3}},
            "language_conditioning": {
                "embedding_dim": lang_dim,
                "languages": langs,
                "film": {"enabled": True, "placement": "custom", "layers": film_layers},
                "late_fusion": {"enabled": True, "hidden": fusion_h},
            },
        }
    }

    L, params, _ = gigaam.pack(ck, cfg, sp_model)
    ts = L.out + [
        t for t in tensors(np.random.default_rng(SEED)) if t[0].startswith("vad.")
    ]
    meta = {
        "family": "tiny",
        "params": "%.0fK" % (sum(int(np.prod(d)) for _, _, d, _ in ts) / 1e3),
        "source": "piquito-tools tiny --gigaam, seed %d" % SEED,
        "source_sha256": hashlib.sha256(
            b"piquito-tools tiny --gigaam, seed %d" % SEED
        ).hexdigest(),
        "license": "MIT",
        "notice": "Synthetic weights for libpiquito's checks: seeded random, not a speech recognizer.",
        "languages": ",".join(langs),
        "pktito_min": "1.0.0",
    }
    vocab = pkf.vocab_blob(pieces, types, "")
    return pkf.write(path, gigaam.ARCH, "piquito-tiny-gigaam", params, ts, vocab, meta)


def write_haas(path):
    """Tiny deterministic Haas TDT (`haas-tdt`) .pkf for C checks: xscaling
    Conformer encoder, 2-layer KDA prediction network, verbatim + intended
    (--clean) mode vector, and byte-fallback SentencePiece vocabulary."""
    from . import cohere, haas

    rng = np.random.default_rng(SEED)
    M, N = 16, 512
    D, heads, ff_mult, K, C = 64, 4, 2, 9, 32
    F = D * ff_mult
    P, L_dec = 64, 2
    H_kda, kh, W = 2, 32, 4
    K_kda = H_kda * kh
    J = 32
    durs = [0, 1, 2, 3, 4]

    normal_pieces = [
        spm.SPACE,
        spm.SPACE + "日",
        "本",
        "語",
        "です",
        "ます",
        "の",
        "は",
        "を",
        "に",
        "て",
        "た",
        "、",
        "。",
        "？",
        "！",
        ".",
        ",",
        "?",
        "a",
        "b",
        "c",
        spm.SPACE + "test",
        "€",
        spm.SPACE + "é",
        spm.SPACE + "\U0001f600",
    ]
    pieces = ["<unk>"] + normal_pieces + ["<0x%02X>" % b for b in range(256)]
    types = [spm.UNKNOWN] + [spm.NORMAL] * len(normal_pieces) + [spm.BYTE] * 256
    V = len(pieces)
    sp_model = spm.Model.__new__(spm.Model)
    sp_model.pieces, sp_model.types = pieces, types
    sp_model.byte_fallback = True
    sp_model.unk_surface = " ⁇ "
    sp_model.add_dummy_prefix, sp_model.remove_extra_whitespaces = True, False

    state = {}

    def w(name, *shape):
        fan = int(np.prod(shape[1:])) if len(shape) > 1 else 1
        scale = 1.0 / np.sqrt(fan) if len(shape) > 1 else 0.1
        state[name] = _grid(scale * rng.standard_normal(shape)).astype(np.float32)

    def one(name, n):
        state[name] = _grid(1.0 + 0.1 * rng.standard_normal(n)).astype(np.float32)

    bins = N // 2 + 1
    fb = np.zeros((M, bins), dtype=np.float64)
    edges = np.linspace(1, bins - 1, M + 2)
    k = np.arange(bins)
    for b in range(1, M):
        lo, mid, hi = edges[b], edges[b + 1], edges[b + 2]
        fb[b] = np.maximum(0, np.minimum((k - lo) / (mid - lo), (hi - k) / (hi - mid)))
    state["preprocessor.featurizer.fb"] = _grid(fb)[None].astype(np.float32)
    state["preprocessor.featurizer.window"] = np.hanning(400).astype(np.float32)

    pre = "encoder.pre_encode."
    for idx in (0, 2, 5):
        w(pre + "conv.%d.weight" % idx, C, 1, 3, 3)
        w(pre + "conv.%d.bias" % idx, C)
    for idx in (3, 6):
        w(pre + "conv.%d.weight" % idx, C, C, 1, 1)
        w(pre + "conv.%d.bias" % idx, C)
    w(pre + "out.weight", D, C * (M // 8))
    w(pre + "out.bias", D)

    for i in range(2):
        lp = "encoder.layers.%d." % i
        for ff in ("feed_forward1", "feed_forward2"):
            one(lp + "norm_" + ff + ".weight", D)
            w(lp + "norm_" + ff + ".bias", D)
            w(lp + ff + ".linear1.weight", F, D)
            w(lp + ff + ".linear2.weight", D, F)
        one(lp + "norm_self_att.weight", D)
        w(lp + "norm_self_att.bias", D)
        for part in ("q", "k", "v", "pos", "out"):
            w(lp + "self_attn.linear_" + part + ".weight", D, D)
        w(lp + "self_attn.pos_bias_u", heads, D // heads)
        w(lp + "self_attn.pos_bias_v", heads, D // heads)
        one(lp + "norm_conv.weight", D)
        w(lp + "norm_conv.bias", D)
        w(lp + "conv.pointwise_conv1.weight", 2 * D, D, 1)
        w(lp + "conv.depthwise_conv.weight", D, 1, K)
        one(lp + "conv.batch_norm.weight", D)
        w(lp + "conv.batch_norm.bias", D)
        w(lp + "conv.batch_norm.running_mean", D)
        state[lp + "conv.batch_norm.running_var"] = _grid(0.5 + rng.random(D)).astype(
            np.float32
        )
        w(lp + "conv.pointwise_conv2.weight", D, D, 1)
        one(lp + "norm_out.weight", D)
        w(lp + "norm_out.bias", D)

    w("decoder.prediction.embed.weight", V + 1, P)
    state["decoder.prediction.embed.weight"][V] = 0.0
    w("mode_tags.prednet_term", 1, P)
    dp = "decoder.prediction.dec_rnn."
    for i in range(L_dec):
        one(dp + "norms.%d.weight" % i, P)
        w(dp + "norms.%d.bias" % i, P)
        lp = dp + "layers.%d." % i
        w(lp + "q_proj.weight", K_kda, P)
        w(lp + "k_proj.weight", K_kda, P)
        w(lp + "v_proj.weight", K_kda, P)
        w(lp + "q_conv1d.weight", K_kda, 1, W)
        w(lp + "k_conv1d.weight", K_kda, 1, W)
        w(lp + "v_conv1d.weight", K_kda, 1, W)
        w(lp + "f_proj.0.weight", kh, P)
        w(lp + "f_proj.1.weight", K_kda, kh)
        w(lp + "b_proj.weight", H_kda, P)
        state[lp + "A_log"] = _grid(1.5 + 0.5 * rng.random(H_kda)).astype(np.float32)
        w(lp + "dt_bias", K_kda)
        w(lp + "g_proj.0.weight", kh, P)
        w(lp + "g_proj.1.weight", K_kda, kh)
        w(lp + "g_proj.1.bias", K_kda)
        one(lp + "o_norm.weight", kh)
        w(lp + "o_proj.weight", P, K_kda)
    one(dp + "final_norm.weight", P)
    w(dp + "final_norm.bias", P)

    n_out = V + 1 + len(durs)
    w("joint.enc.weight", J, D)
    w("joint.enc.bias", J)
    w("joint.pred.weight", J, P)
    w("joint.pred.bias", J)
    w("joint.joint_net.2.weight", n_out, J)
    w("joint.joint_net.2.bias", n_out)
    state["joint.joint_net.2.bias"][V] = 0.45
    state["joint.joint_net.2.bias"][V + 2] = 0.25  # prefer advancing 1 frame on silence

    cfg = {
        "preprocessor": {
            "_target_": "nemo.collections.asr.modules.AudioToMelSpectrogramPreprocessor",
            "sample_rate": 16000,
            "normalize": "per_feature",
            "window_size": 0.025,
            "window_stride": 0.01,
            "window": "hann",
            "features": M,
            "n_fft": N,
            "log": True,
        },
        "encoder": {
            "_target_": "nemo.collections.asr.modules.ConformerEncoder",
            "n_layers": 2,
            "d_model": D,
            "subsampling": "dw_striding",
            "subsampling_factor": 8,
            "subsampling_conv_channels": C,
            "causal_downsampling": False,
            "ff_expansion_factor": ff_mult,
            "self_attention_model": "rel_pos",
            "n_heads": heads,
            "att_context_size": [-1, -1],
            "xscaling": True,
            "untie_biases": True,
            "conv_kernel_size": K,
            "conv_norm_type": "batch_norm",
            "use_bias": False,
        },
        "decoder": {
            "_target_": "haas_asr.prednet.KDATransducerDecoder",
            "normalization_mode": None,
            "blank_as_pad": True,
            "vocab_size": V,
            "prednet": {
                "pred_hidden": P,
                "pred_rnn_layers": L_dec,
                "kda_num_heads": H_kda,
                "kda_head_dim": kh,
                "kda_expand_v": 1.0,
                "kda_conv_size": W,
                "kda_final_norm": True,
            },
        },
        "joint": {
            "jointnet": {
                "joint_hidden": J,
                "activation": "relu",
            }
        },
        "decoding": {
            "model_type": "tdt",
            "durations": durs,
            "greedy": {"max_symbols": 10},
        },
        "mode_tags": {
            "default": "verbatim",
            "tags": ["intended"],
        },
    }

    _, ts, params, _ = haas.pack(state, cfg, sp_model)
    ts = list(ts) + [
        t for t in tensors(np.random.default_rng(SEED)) if t[0].startswith("vad.")
    ]
    meta = {
        "family": "tiny",
        "params": "%.0fK" % (sum(int(np.prod(d)) for _, _, d, _ in ts) / 1e3),
        "source": "piquito-tools tiny --haas, seed %d" % SEED,
        "source_sha256": hashlib.sha256(
            b"piquito-tools tiny --haas, seed %d" % SEED
        ).hexdigest(),
        "license": "MIT",
        "notice": "Synthetic weights for libpiquito's checks: seeded random, not a speech recognizer.",
        "languages": "ja",
        "pktito_min": "1.1.0",
    }
    vocab = pkf.vocab_blob(
        cohere.file_pieces(pieces, types), types, convert.punctuation(pieces)
    )
    return pkf.write(path, haas.ARCH, "piquito-tiny-haas", params, ts, vocab, meta)
