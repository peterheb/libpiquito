"""PalabraAI's ReDimNet2 speaker embedder, a v1.0.0 checkpoint to a .pkf.

    piquito-tools convert b4-vox2-lm.pt out.pkf [--precision q8|f32]

A ReDimNet2 hears a clip and gives a speaker embedding, 192 floats, whose
cosine with another clip's says how alike the two voices are
(github.com/PalabraAI/redimnet2, MIT; core/embed.c runs it). The release's
seven VoxCeleb2 large-margin checkpoints, B0 to B6, are one network at
seven sizes, and a checkpoint carries its constructor's arguments
(model_config) beside its state dict. This reads both with numpy alone
(torchzip.py) and writes core/pkf.h's "redimnet2" architecture: the
architecture as params, which is all the engine reads of it, so that B2
and B4 are a file swap, and every tensor under a name of its place in the
network (core/pkf.h lists them).

Nothing is folded or reordered: each tensor is the checkpoint's own, a
convolution's kernel [out][in x taps] as PyTorch flattens it, and the
engine derives what it computes with (the BatchNorms' affine, the stage
mixes' softmax) as it loads. With --precision q8 (the default) a kernel is
PK_Q8, int8 with a float32 scale a row, where its panels and scales are
smaller than its float32 - every matrix of any size, never a 3x3 or the
frontend - and the engine expands it to float32 when it loads: the
research that chose B2 measured exactly that, and it changed none of 270
track decisions (~/voiceprints/EMBEDDING_BENCHMARK.md, "Direct B2, B3 and
B4 replay"). Everything else is float32, and with --precision f32 so is
every kernel.

The metadata keeps what a Python reader needs to give the checkpoint back
to PyTorch (read_state): model_config as JSON, and state_layout, each state
dict entry's tensor, shape and dtype (an integer counter's value itself).
The file is written beside its destination, read back and checked tensor
by tensor (verify), and only then moved into place.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import __version__, convert, pkf, torchzip

ARCH = "redimnet2"
RELEASE = "https://github.com/PalabraAI/redimnet2/releases/tag/v1.0.0"
SHA256 = {
    "b0": "4b5a8c00f813ab0d92fc81ea7c504475d8201bed608fb2c6aaba65be723e9c61",
    "b1": "9f5b2364524c3ce42f4852b8d9e6c8eb0c14a5a8878dba27f0c93ca500ee37f3",
    "b2": "0545a29679a87fe1c662d2bbd05e3b3fe0d1b392832729abaa135e4079a2f77a",
    "b3": "02d14efdc184573873b5c3f62bea847fcdb6919fbba19a8da7af7c1ba36b76a2",
    "b4": "4f0b1e8bc6bcc10406705996b41a8ed0c71bfcfb7af6fbccd751c2d6a226ef6a",
    "b5": "65d478edc0ad9c386401a52d80d8a46ee1984625525fdfb2ee82ed069aa67359",
    "b6": "bc45f032099f3c9f0fb6ad756bca23daeeba456d00c515056e388824ef36f41b",
}
LICENSE_TEXT = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "licenses",
    "ReDimNet2-MIT.txt",
)

# ReDimNet2Wrap's arguments at v1.0.0 (redimnet2/redimnet2.py), for what a
# checkpoint's model_config leaves out: B3's has no stages_setup, and runs
# on these six stages
DEFAULTS = {
    "F": 72,
    "C": 24,
    "spec_in_channels": 1,
    "out_channels": None,
    "block_1d_type": "conv+att",
    "block_2d_type": "basic_resnet",
    "compress_tconvs": True,
    "return_2d_output": False,
    "use_freq_pos_enc": False,
    "fm_weigthing_type": "NC",
    "stages_setup": [
        [[1, 1], 2, 4, [[3, 3]], 24],
        [[2, 1], 3, 3, [[3, 3]], 24],
        [[1, 2], 4, 2, [[3, 3]], 24],
        [[2, 1], 5, 1, [[3, 3]], 24],
        [[1, 2], 4, 1, [[3, 3]], 24],
        [[2, 1], 3, 1, [[3, 3]], 24],
    ],
    "group_divisor": 1,
    "embed_dim": 192,
    "hop_length": 160,
    "pooling_func": "ASTP",
    "pad_right_samples": None,
    "before_pool_offset": None,
    "feat_type": "pt",
    "global_context_att": True,
    "emb_bn": False,
    "spec_params": {},
}
# TFMelBanks' arguments (layers/features_tf.py) that spec_params may set
FEATURES = {
    "sample_rate": 16000,
    "n_fft": 512,
    "win_length": 400,
    "f_min": 20,
    "f_max": 7600,
    "norm_signal": False,
    "do_preemph": True,
    "eps": 1e-8,
}
HEADS = 4  # TimeContextBlock1d's attention, a constant of the code
CONVNEXT_TAPS = (7, 19, 31, 59)  # its 'conv+att' blocks' kernels, in order
BOTTLENECK = 128  # ASTP's


def arch(config):
    """The network a model_config describes, with ReDimNet2Wrap's defaults
    filled in, checked to be one core/embed.c runs: a dict of the numbers
    the engine needs, and each stage's derived shapes."""
    cfg = dict(DEFAULTS)
    cfg.update(config)
    want = {
        "causal": "none",
        "spec_in_channels": 1,
        "out_channels": None,
        "block_1d_type": "conv+att",
        "block_2d_type": "basic_resnet",
        "compress_tconvs": True,
        "use_freq_pos_enc": False,
        "fm_weigthing_type": "NC",
        "group_divisor": 1,
        "pooling_func": "ASTP",
        "pad_right_samples": None,
        "before_pool_offset": None,
        "feat_type": "tf",
        "global_context_att": True,
        "emb_bn": False,
    }
    for k, v in want.items():
        if cfg.get(k) != v:
            raise ValueError(
                "%s is %r; libpiquito's ReDimNet2 runs %r" % (k, cfg.get(k), v)
            )
    feat = dict(FEATURES)
    for k, v in cfg["spec_params"].items():
        if k in feat:
            feat[k] = v
    C, F = int(cfg["C"]), int(cfg["F"])
    a = {
        "C": C,
        "F": F,
        "CF": C * F,
        "embed_dim": int(cfg["embed_dim"]),
        "hop": int(cfg["hop_length"]),
        "pool_2d": bool(cfg["return_2d_output"]),
        "sample_rate": int(feat["sample_rate"]),
        "n_fft": int(feat["n_fft"]),
        "win": int(feat["win_length"]),
        "eps": float(feat["eps"]),
        "norm_signal": bool(feat["norm_signal"]),
        "preemph": bool(feat["do_preemph"]),
        "stages": [],
    }
    if a["sample_rate"] != 16000:
        raise ValueError("a model of %d Hz; libpiquito hears 16 kHz" % a["sample_rate"])
    c, f, stt = C, F, 1
    for i, s in enumerate(cfg["stages_setup"]):
        (sf, st), nb, exp, _, red = s  # the kernel sizes: basic_resnet's are 3x3
        if f % sf:
            raise ValueError("stage %d: %d bands do not divide by %d" % (i, f, sf))
        stt *= st
        st_ = {"sf": sf, "st": st, "stt": stt, "blocks": nb, "exp": exp}
        st_["red"] = 0 if red is None else int(red)
        st_["c_in"], st_["f_in"] = c, f
        c, f = c * sf, f // sf
        st_["c"], st_["f"], st_["cexp"] = c, f, c * exp
        if red is not None:
            hC = C * F // red
            if hC % HEADS:
                raise ValueError("stage %d: %d channels in %d heads" % (i, hC, HEADS))
            st_["hC"] = hC
        a["stages"].append(st_)
    a["c_last"], a["f_last"], a["time_stride"] = c, f, stt
    return a


def names(a):
    """Every state dict entry and the .pkf name it is stored under, and the
    2-D shape the engine binds it with (rows, inputs), or None for one not
    stored: a BatchNorm's batch counter, which only training reads."""
    C, CF = a["C"], a["CF"]
    out = []

    def add(logical, pk, shape):
        out.append((logical, pk, shape))

    def bn(logical, pk, n):
        for x, y in (
            ("weight", "w"),
            ("bias", "b"),
            ("running_mean", "mean"),
            ("running_var", "var"),
        ):
            add("%s.%s" % (logical, x), "%s.%s" % (pk, y), (n,))
        add(logical + ".num_batches_tracked", None, None)

    def ln(logical, pk, n):
        add(logical + ".weight", pk + ".w", (n,))
        add(logical + ".bias", pk + ".b", (n,))

    def lin(logical, pk, rows, cols):
        add(logical + ".weight", pk + ".w", (rows, cols))
        add(logical + ".bias", pk + ".b", (rows,))

    add("backbone.stem.0.weight", "stem.w", (C, 9))
    add("backbone.stem.0.bias", "stem.b", (C,))
    ln("backbone.stem.1", "stem.ln", C)
    for i, s in enumerate(a["stages"]):
        L, P = "backbone.stage%d." % i, "s%d." % i
        nb, cexp, c = s["blocks"], s["cexp"], s["c"]
        add(L + "0.w", P + "mix", (i + 1, CF))
        lin(L + "2", P + "down", cexp, s["sf"] * s["stt"])
        for j in range(nb):
            B, Q = L + "%d.conv_block." % (3 + j), P + "b%d." % j
            add(B + "conv1.weight", Q + "dw1", (cexp, 9))
            lin(B + "conv1pw", Q + "pw1", cexp, cexp)
            bn(B + "bn1", Q + "bn1", cexp)
            add(B + "conv2.weight", Q + "dw2", (cexp, 9))
            lin(B + "conv2pw", Q + "pw2", cexp, cexp)
            bn(B + "bn2", Q + "bn2", cexp)
        k = 3 + nb
        if s["exp"] != 1:
            lin(L + "%d.0" % k, P + "proj", c, cexp)
            bn(L + "%d.1" % k, P + "proj.bn", c)
            k += 1
        if s["red"]:
            T, Q, hC = L + "%d." % (k + 1), P + "t.", s["hC"]
            lin(T + "red_dim_conv.0", Q + "red", hC, CF)
            ln(T + "red_dim_conv.1", Q + "red.ln", hC)
            for m, K in enumerate(CONVNEXT_TAPS):
                X, Y = T + "tcm.%d." % m, Q + "c%d." % m
                lin(X + "dwconvs.0", Y + "dw", hC, K)
                bn(X + "norm", Y + "bn", hC)
                lin(X + "pwconv1", Y + "pw", hC, hC)
            A = T + "tcm.%d." % len(CONVNEXT_TAPS)
            for x, y in (("q", "q"), ("k", "k"), ("v", "v"), ("out", "o")):
                lin(A + "attention.%s_proj" % x, Q + "att." + y, hC, hC)
            ln(A + "layer_norm", Q + "ln1", hC)
            lin(A + "feed_forward.intermediate_dense", Q + "up", hC, hC)
            lin(A + "feed_forward.output_dense", Q + "down", hC, hC)
            ln(A + "final_layer_norm", Q + "ln2", hC)
            lin(T + "exp_dim_conv", Q + "exp", CF, hC)
    add("backbone.fin_wght1d.w", "fin.mix", (len(a["stages"]) + 1, CF))
    bins, win = a["n_fft"] // 2, a["win"]
    if a["preemph"]:
        add("spec.torchfbank.1.flipped_filter", "spec.preemph", (2,))
    add("spec.torchfbank.2.real_kernel_pt", "spec.re", (bins, win))
    add("spec.torchfbank.2.image_kernel_pt", "spec.im", (bins, win))
    add("spec.torchfbank.2.melbanks_pt", "spec.mel", (a["F"], bins))
    lin("pool.linear1", "pool.l1", BOTTLENECK, 3 * CF)
    lin("pool.linear2", "pool.l2", CF, BOTTLENECK)
    bn("bn", "head.bn", 2 * CF)
    lin("linear", "head", a["embed_dim"], 2 * CF)
    return out


def params(a):
    """core/pkf.h's "redimnet2" params: the architecture, as the engine
    reads it."""
    p = [
        ("sample_rate", a["sample_rate"]),
        ("n_fft", a["n_fft"]),
        ("win_length", a["win"]),
        ("hop_length", a["hop"]),
        ("n_mels", a["F"]),
        ("feat_eps", float(a["eps"])),
        ("norm_signal", int(a["norm_signal"])),
        ("preemph", int(a["preemph"])),
        ("channels", a["C"]),
        ("n_stages", len(a["stages"])),
    ]
    for i, s in enumerate(a["stages"]):
        p += [
            ("s%d.sf" % i, s["sf"]),
            ("s%d.st" % i, s["st"]),
            ("s%d.blocks" % i, s["blocks"]),
            ("s%d.exp" % i, s["exp"]),
            ("s%d.red" % i, s["red"]),
        ]
    p += [
        ("pool_2d", int(a["pool_2d"])),
        ("bottleneck", BOTTLENECK),
        ("embed_dim", a["embed_dim"]),
    ]
    return p


def q8_panels(logical, shape):
    """The padded q8 shape of a kernel worth storing as int8, or None: a
    convolution's or a linear's weight, outside the frontend, whose 16-row
    panels of 32-input groups and row scales are smaller than its float32
    (the prototype converter's rule, which the research measured)."""
    if (
        logical.startswith("spec.")
        or not logical.endswith(".weight")
        or len(shape) != 2
    ):
        return None
    rows, cols = shape
    padded_rows = (rows + pkf.QR - 1) // pkf.QR * pkf.QR
    padded_cols = (cols + 31) // 32 * 32
    if padded_rows * (padded_cols + 4) >= rows * cols * 4:
        return None
    return padded_rows, padded_cols


def pack(state, a, precision):
    """The .pkf's tensors and state_layout from a state dict."""
    if precision not in ("f32", "q8"):
        raise ValueError("expected f32 or q8")
    table = names(a)
    known = {logical for logical, _, _ in table}
    extra = sorted(set(state) - known)
    missing = sorted(known - set(state))
    if extra or missing:
        raise ValueError(
            "the state dict is not this network's: %s"
            % "; ".join(
                ["%d unknown, first %s" % (len(extra), extra[0])] * bool(extra)
                + ["%d missing, first %s" % (len(missing), missing[0])] * bool(missing)
            )
        )
    tensors, layout = [], {}
    for logical, pk, shape in table:
        src = np.asarray(state[logical])
        entry = {"shape": list(src.shape), "dtype": src.dtype.name}
        layout[logical] = entry
        if pk is None:
            if src.dtype.kind not in "iu":
                raise ValueError("%s: expected an integer counter" % logical)
            entry["value"] = src.tolist()
            continue
        if src.dtype not in (np.float16, np.float32) or not np.isfinite(src).all():
            raise ValueError("%s: expected finite float weights" % logical)
        if src.size != math.prod(shape):
            raise ValueError(
                "%s: %s, where this network's is %s" % (logical, src.shape, shape)
            )
        entry["tensor"] = pk
        m = np.asarray(src, np.float32).reshape(shape)
        panels = q8_panels(logical, shape) if precision == "q8" else None
        if panels is None:
            tensors.append((pk, pkf.F32, shape, m))
        else:
            block = np.zeros(panels, np.float32)
            block[: shape[0], : shape[1]] = m
            q, scale = pkf.quantize_q8(block)
            tensors.append((pk, pkf.Q8, panels, q))
            tensors.append((pk + ".scale", pkf.F32, scale.shape, scale))
    return tensors, layout


def config_json(value):
    """model_config as JSON, a tuple kept apart from a list as {"$tuple": [...]}"""
    if isinstance(value, tuple):
        return {"$tuple": [config_json(x) for x in value]}
    if isinstance(value, list):
        return [config_json(x) for x in value]
    if isinstance(value, dict):
        if "$tuple" in value or any(not isinstance(k, str) for k in value):
            raise ValueError("unsupported key in model_config")
        return {k: config_json(v) for k, v in value.items()}
    return value


def _config_object(obj):
    return tuple(obj["$tuple"]) if "$tuple" in obj else obj


def _restored(model, entry):
    shape, dtype = entry["shape"], np.dtype(entry["dtype"])
    if "value" in entry:
        return np.asarray(entry["value"], dtype=dtype).reshape(shape)
    x = model.tensor(entry["tensor"])
    if model.descs[entry["tensor"]][0] == pkf.Q8:  # its panels' padding cropped
        x = x[: shape[0], : math.prod(shape[1:])]
    return x.reshape(shape).astype(dtype, copy=False)


def read_state(path):
    """The checkpoint a .pkf holds, its q8 kernels expanded to float32 as the
    engine expands them: model_config and a state dict, for
    ReDimNet2Wrap(**config).load_state_dict(...)."""
    model = pkf.File(path)
    if model.arch != ARCH:
        raise ValueError("%s is a %s file, not ReDimNet2's" % (path, model.arch))
    config = json.loads(model.meta["model_config"], object_hook=_config_object)
    layout = json.loads(model.meta["state_layout"])
    return config, {k: _restored(model, e) for k, e in layout.items()}


def verify(path, checkpoint):
    """Read the file back: its digest, configuration, every tensor's shape
    and dtype, each float32 one to the bit and each q8 one within half a
    step of its row's scale."""
    model = pkf.File(path)
    head = pkf.HEADER.unpack_from(model.buf)
    data_off, size = head[12:14]
    if (
        size != model.buf.size
        or hashlib.sha256(model.buf[data_off:]).hexdigest() != model.digest
    ):
        raise ValueError("PKF payload size or SHA-256 failed readback")
    config, restored = read_state(path)
    state = checkpoint["state_dict"]
    if config != checkpoint["model_config"] or restored.keys() != state.keys():
        raise ValueError("model configuration or tensor names changed in conversion")
    layout = json.loads(model.meta["state_layout"])
    for name, original in state.items():
        original = np.asarray(original)
        got = restored[name]
        if got.shape != original.shape or got.dtype != original.dtype:
            raise ValueError("%s: tensor shape or dtype failed readback" % name)
        key = layout[name].get("tensor")
        if key is None or model.descs[key][0] == pkf.F32:
            if got.tobytes() != original.tobytes():
                raise ValueError("%s: lossless tensor failed readback" % name)
            continue
        rows = original.shape[0]
        ref = original.astype(np.float64).reshape(rows, -1)
        error = np.abs(ref - got.reshape(rows, -1)).max(axis=1)
        peak = np.abs(ref).max(axis=1)
        # rounding to an integer is at most half a step; allow the float
        # rounding of the product and of the cast back
        bound = peak / 254 + peak * (2 * np.finfo(got.dtype).eps)
        if np.any(error > bound):
            raise ValueError("%s: q8 error exceeds half a quantization step" % name)


def write_checkpoint(
    checkpoint, target, *, name, source, digest, precision, source_file=""
):
    """The .pkf of a checkpoint {"model_config", "state_dict"}, verified
    before it replaces target: (bytes, q8 tensors)."""
    config = checkpoint.get("model_config")
    if not isinstance(config, dict) or not config:
        raise ValueError("expected upstream model_config dictionary")
    state = checkpoint.get("state_dict")
    if not isinstance(state, dict) or not state:
        raise ValueError("expected a nonempty state_dict")
    a = arch(config)
    tensors, layout = pack(state, a, precision)
    with open(LICENSE_TEXT, encoding="utf-8") as f:
        license_text = f.read()
    sha = convert.git_sha()
    meta = {
        "family": "redimnet2",
        "task": "embed",
        "source": source,
        "source_file": source_file,
        "checkpoint_sha256": digest,
        # the page models.json's source names, which tools/catalog.py holds
        # a file's card to, as for the other converters' files
        "card": RELEASE,
        "license": "MIT",
        "credit": "Palabra.ai",
        "license_text": license_text,
        "notice": "ReDimNet2 by Palabra.ai (github.com/PalabraAI/redimnet2), "
        "under the MIT License, whose text is license_text. This file holds "
        "its weights%s, renamed by piquito-tools."
        % (" with the larger kernels rounded to int8" if precision == "q8" else ""),
        "weight_storage": precision,
        "params": "%.1fM"
        % (sum(int(np.asarray(v).size) for v in state.values()) / 1e6),
        "model_config": json.dumps(config_json(config), allow_nan=False),
        "state_layout": json.dumps(layout, separators=(",", ":")),
        "converter": "piquito-tools %s%s" % (__version__, " " + sha if sha else ""),
    }
    with TemporaryDirectory(dir=target.parent) as temp:
        path = Path(temp) / "model.pkf"
        size = pkf.write(path, ARCH, name, params(a), tensors, b"", meta)
        verify(path, checkpoint)
        os.replace(path, target)
    return size, sum(t[1] == pkf.Q8 for t in tensors)


def convert_file(source, target, precision="q8", expected_sha256=None):
    """A v1.0.0 checkpoint, recognized by its SHA-256 (or the digest given),
    to a .pkf: (bytes, q8 tensors)."""
    source, target = Path(source), Path(target)
    if source.resolve() == target.resolve():
        raise ValueError("source and output paths must differ")
    with source.open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
        stream.seek(0)
        digest = sha.hexdigest()
        variant = next((k for k, v in SHA256.items() if v == digest), None)
        if expected_sha256 is not None and digest != expected_sha256.lower():
            raise ValueError(
                "%s: SHA-256 is %s, expected %s" % (source, digest, expected_sha256)
            )
        if variant is None and expected_sha256 is None:
            raise ValueError(
                "%s: SHA-256 %s is none of the seven Vox2-LM releases'"
                % (source, digest)
            )
        name = "redimnet2-%s-vox2-lm" % variant if variant else source.stem
        if len(name.encode()) >= 64:
            raise ValueError("model name exceeds the PKF header field: %s" % name)
        checkpoint = torchzip.load(stream)
    origin = RELEASE if variant else "local checkpoint %s" % source.name
    return write_checkpoint(
        checkpoint,
        target,
        name=name,
        source=origin,
        digest=digest,
        precision=precision,
        source_file=source.name,
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("source")
    ap.add_argument("output")
    ap.add_argument("--precision", choices=("f32", "q8"), default="q8")
    ap.add_argument("--expected-sha256", metavar="HEX")
    a = ap.parse_args(argv)
    try:
        size, count = convert_file(a.source, a.output, a.precision, a.expected_sha256)
    except (OSError, TypeError, ValueError) as e:
        sys.exit("%s" % e)
    print("%s: %d bytes, %d q8 kernels, read back" % (a.output, size, count))
    return 0
