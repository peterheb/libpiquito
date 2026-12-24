"""Haas TDT (.nemo) and Silero's silero_vad.onnx to one .pkf.

    piquito-tools haas Haas-ja-v1.5.nemo silero_vad.onnx haas-ja-v1.5.pkf

Haas-ja-v1.5 (third-intelligence/Haas-ja-v1.5, Apache-2.0) pairs a 24-layer
FastConformer encoder (identical to Parakeet TDT's, with RelPositionalEncoding
xscaling = sqrt(d_model) = 32 folded into sub.out.{w,b}) with a 2-layer Kimi
Delta Attention (KDA) prediction network, a learned `intended` (`--clean`)
mode vector, a ReLU TDT joint, and a 3,072-piece byte-fallback SentencePiece
vocabulary (`docs/HAAS.md`).

Focus mode's enrollment speaker embedder (`speaker_embedder.*`) and layer-0
FiLM projection (`speaker_modulation.*`) are omitted: unconditioned offline
transcription adds nothing there.
"""

import collections
import datetime
import math
import os
import time

import numpy as np

from . import __version__, canon, cohere, convert, nemo, pkf, silero, spm

ARCH = "haas-tdt"

# The encoder frames, of 80 ms, that Haas-ja-v1.5's tokens come after their
# sound: tools/wordtimes.py has the first word after a pause 126 to 150 ms
# after it in talk and formal speech and 240 ms in read speech (docs/HAAS.md,
# "Word times"). Measure it again for other weights.
LATE_FRAMES = 2


def arch(cfg):
    """Architecture parameters for core/pkf.h's 'haas-tdt' from a NeMo config."""
    pre, enc, dec, joint = (
        cfg["preprocessor"],
        cfg["encoder"],
        cfg["decoder"],
        cfg["joint"],
    )
    dec_cfg = cfg.get("decoding", {})
    dur = dec_cfg.get("durations") or cfg.get("model_defaults", {}).get("tdt_durations")
    p = dec.get("prednet", {})
    modes = cfg.get("mode_tags")

    want = [
        (
            pre.get("_target_", "").endswith("AudioToMelSpectrogramPreprocessor"),
            "the preprocessor",
        ),
        (pre.get("normalize") == "per_feature", "per_feature normalization"),
        (pre.get("window") == "hann", "a Hann window"),
        (pre.get("log", True) is True, "log features"),
        (pre.get("frame_splicing", 1) == 1, "no frame splicing"),
        (pre.get("log_zero_guard_type", "add") == "add", "an additive log guard"),
        (pre.get("mag_power", 2.0) == 2.0, "a power spectrum"),
        (pre.get("exact_pad", False) is False, "a centred STFT"),
        (enc.get("_target_", "").endswith("ConformerEncoder"), "a ConformerEncoder"),
        (enc.get("subsampling") == "dw_striding", "dw_striding subsampling"),
        (enc.get("subsampling_factor") == 8, "subsampling by 8"),
        (enc.get("self_attention_model") == "rel_pos", "rel_pos attention"),
        (list(enc.get("att_context_size", [-1, -1])) == [-1, -1], "full attention"),
        (isinstance(enc.get("xscaling"), bool), "boolean xscaling"),
        (enc.get("untie_biases") is True, "per-layer position biases"),
        (enc.get("use_bias") is False, "bias-free encoder matrices"),
        (
            enc.get("conv_norm_type") == "batch_norm",
            "batch norm in the convolution module",
        ),
        (enc.get("causal_downsampling", False) is False, "non-causal subsampling"),
        (enc.get("reduction") is None, "no reduction layer"),
        (
            dec.get("_target_", "").endswith("KDATransducerDecoder"),
            "a KDATransducerDecoder",
        ),
        (dec.get("blank_as_pad") is True, "blank_as_pad"),
        (dec.get("normalization_mode") is None, "no decoder normalization"),
        (joint["jointnet"].get("activation") == "relu", "a ReLU joint"),
        (dec_cfg.get("model_type") == "tdt" and bool(dur), "a TDT model"),
    ]
    for ok, what in want:
        if not ok:
            raise ValueError(
                "libpiquito implements Haas TDT with %s; this checkpoint differs" % what
            )

    kda_heads = int(p["kda_num_heads"])
    kda_head_dim = int(p["kda_head_dim"])
    expand_v = float(p["kda_expand_v"])
    kda_v_dim = round(kda_head_dim * expand_v)
    if abs(kda_head_dim * expand_v - kda_v_dim) > 1e-9 or kda_v_dim <= 0:
        raise ValueError(
            "non-integer kda head_v_dim: %r * %r" % (kda_head_dim, expand_v)
        )
    kda_conv = int(p["kda_conv_size"])
    kda_final_norm = 1 if p.get("kda_final_norm", True) else 0

    has_clean_mode = 0
    if modes is not None:
        tags = [str(t) for t in (modes.get("tags") or [])]
        if str(modes.get("default")) != "verbatim" or tags != ["intended"]:
            raise ValueError(
                "unsupported mode_tags %r (expected verbatim + intended)" % (modes,)
            )
        has_clean_mode = 1

    greedy = dec_cfg.get("greedy") or {}
    max_sym = int(greedy.get("max_symbols") or greedy.get("max_symbols_per_step") or 10)
    sr = int(pre["sample_rate"])
    win, hop = round(pre["window_size"] * sr), round(pre["window_stride"] * sr)
    return collections.OrderedDict(
        [
            ("sample_rate", sr),
            ("n_fft", int(pre.get("n_fft") or 2 ** math.ceil(math.log2(win)))),
            ("win_length", win),
            ("hop_length", hop),
            ("n_mels", int(pre["features"])),
            ("preemph", float(pre.get("preemph", 0.97))),
            ("log_guard", float(pre.get("log_zero_guard_value", 2**-24))),
            ("norm_eps", 1e-5),
            ("n_layers", int(enc["n_layers"])),
            ("d_model", int(enc["d_model"])),
            ("n_heads", int(enc["n_heads"])),
            ("ff_dim", int(enc["d_model"] * enc["ff_expansion_factor"])),
            ("conv_kernel", int(enc["conv_kernel_size"])),
            ("sub_channels", int(enc["subsampling_conv_channels"])),
            ("ln_eps", 1e-5),
            ("xscaling", 1 if enc.get("xscaling") else 0),
            ("vocab", int(dec["vocab_size"])),
            ("pred_hidden", int(p["pred_hidden"])),
            ("pred_layers", int(p["pred_rnn_layers"])),
            ("kda_heads", kda_heads),
            ("kda_head_dim", kda_head_dim),
            ("kda_v_dim", kda_v_dim),
            ("kda_conv", kda_conv),
            ("kda_final_norm", kda_final_norm),
            ("has_clean_mode", has_clean_mode),
            ("late_frames", LATE_FRAMES),
            ("joint_hidden", int(joint["jointnet"]["joint_hidden"])),
            ("durations", [int(d) for d in dur]),
            ("max_symbols", max_sym),
        ]
    )


def canon_tensors(state, a, allow_speaker_unused=True):
    """[(name, float64 array)] in canonical layout (xscale folded into sub.out)."""
    s = {
        k: np.asarray(v, np.float64)
        for k, v in state.items()
        if not k.endswith("num_batches_tracked")
    }
    used = set()

    def g(name):
        used.add(name)
        return s[name]

    D, H_enc, C = a["d_model"], a["n_heads"], a["sub_channels"]
    assert H_enc * (D // H_enc) == D
    xscale = math.sqrt(D) if a.get("xscaling") else 1.0

    out = [
        ("mel.fb", g("preprocessor.featurizer.fb")[0]),
        ("mel.window", g("preprocessor.featurizer.window")),
        ("pos.freq", canon.pos_freq(D).astype(np.float64)),
    ]
    p = "encoder.pre_encode."
    out += [
        ("sub.conv0.w", g(p + "conv.0.weight").reshape(C, 9)),
        ("sub.conv0.b", g(p + "conv.0.bias")),
        ("sub.dw1.w", g(p + "conv.2.weight").reshape(C, 9)),
        ("sub.dw1.b", g(p + "conv.2.bias")),
        ("sub.pw1.w", g(p + "conv.3.weight").reshape(C, C)),
        ("sub.pw1.b", g(p + "conv.3.bias")),
        ("sub.dw2.w", g(p + "conv.5.weight").reshape(C, 9)),
        ("sub.dw2.b", g(p + "conv.5.bias")),
        ("sub.pw2.w", g(p + "conv.6.weight").reshape(C, C)),
        ("sub.pw2.b", g(p + "conv.6.bias")),
        ("sub.out.w", xscale * g(p + "out.weight")),
        ("sub.out.b", xscale * g(p + "out.bias")),
    ]
    for i in range(a["n_layers"]):
        p, q = "encoder.layers.%d." % i, "l%d." % i
        bn = p + "conv.batch_norm."
        scale = g(bn + "weight") / np.sqrt(g(bn + "running_var") + canon.BN_EPS)
        dw = g(p + "conv.depthwise_conv.weight")[:, 0, :]
        out += [
            (q + "ff1.norm.w", g(p + "norm_feed_forward1.weight")),
            (q + "ff1.norm.b", g(p + "norm_feed_forward1.bias")),
            (q + "ff1.up", g(p + "feed_forward1.linear1.weight")),
            (q + "ff1.down", 0.5 * g(p + "feed_forward1.linear2.weight")),
            (q + "att.norm.w", g(p + "norm_self_att.weight")),
            (q + "att.norm.b", g(p + "norm_self_att.bias")),
            (q + "att.q", g(p + "self_attn.linear_q.weight")),
            (q + "att.k", g(p + "self_attn.linear_k.weight")),
            (q + "att.v", g(p + "self_attn.linear_v.weight")),
            (q + "att.pos", g(p + "self_attn.linear_pos.weight")),
            (q + "att.o", g(p + "self_attn.linear_out.weight")),
            (q + "att.bias_u", g(p + "self_attn.pos_bias_u").reshape(D)),
            (q + "att.bias_v", g(p + "self_attn.pos_bias_v").reshape(D)),
            (q + "conv.norm.w", g(p + "norm_conv.weight")),
            (q + "conv.norm.b", g(p + "norm_conv.bias")),
            (q + "conv.pw1", g(p + "conv.pointwise_conv1.weight")[:, :, 0]),
            (q + "conv.dw", dw * scale[:, None]),
            (q + "conv.dw_b", g(bn + "bias") - g(bn + "running_mean") * scale),
            (q + "conv.pw2", g(p + "conv.pointwise_conv2.weight")[:, :, 0]),
            (q + "ff2.norm.w", g(p + "norm_feed_forward2.weight")),
            (q + "ff2.norm.b", g(p + "norm_feed_forward2.bias")),
            (q + "ff2.up", g(p + "feed_forward2.linear1.weight")),
            (q + "ff2.down", 0.5 * g(p + "feed_forward2.linear2.weight")),
            (q + "out.norm.w", g(p + "norm_out.weight")),
            (q + "out.norm.b", g(p + "norm_out.bias")),
        ]

    P = a["pred_hidden"]
    H, kh, vh, W = a["kda_heads"], a["kda_head_dim"], a["kda_v_dim"], a["kda_conv"]
    K, V_d = H * kh, H * vh
    in_rows = 2 * K + V_d + 2 * vh + H
    in_pad = (in_rows + 15) // 16 * 16

    emb = g("decoder.prediction.embed.weight").copy()
    emb[a["vocab"]] = 0.0
    out.append(("dec.embed", emb))
    if a["has_clean_mode"]:
        term = g("mode_tags.prednet_term")
        if term.shape != (1, P):
            raise ValueError(
                "unexpected mode_tags.prednet_term shape %s" % (term.shape,)
            )
        out.append(("dec.mode.clean", term[0]))

    dp = "decoder.prediction.dec_rnn."
    for i in range(a["pred_layers"]):
        lp = dp + "layers.%d." % i
        np_ = dp + "norms.%d." % i
        in_w = np.zeros((in_pad, P), dtype=np.float64)
        wq = g(lp + "q_proj.weight")
        wk = g(lp + "k_proj.weight")
        wv = g(lp + "v_proj.weight")
        wf0 = g(lp + "f_proj.0.weight")
        wg0 = g(lp + "g_proj.0.weight")
        wb = g(lp + "b_proj.weight")
        in_w[:in_rows] = np.concatenate([wq, wk, wv, wf0, wg0, wb], axis=0)
        conv_w = np.concatenate(
            [
                g(lp + "q_conv1d.weight")[:, 0, :],
                g(lp + "k_conv1d.weight")[:, 0, :],
                g(lp + "v_conv1d.weight")[:, 0, :],
            ],
            axis=0,
        )
        out += [
            ("dec.l%d.norm.w" % i, g(np_ + "weight")),
            ("dec.l%d.norm.b" % i, g(np_ + "bias")),
            ("dec.l%d.in" % i, in_w),
            ("dec.l%d.conv" % i, conv_w),
            ("dec.l%d.f1" % i, g(lp + "f_proj.1.weight")),
            ("dec.l%d.g1" % i, g(lp + "g_proj.1.weight")),
            ("dec.l%d.g1.b" % i, g(lp + "g_proj.1.bias")),
            ("dec.l%d.a" % i, np.exp(g(lp + "A_log"))),
            ("dec.l%d.dt_bias" % i, g(lp + "dt_bias")),
            ("dec.l%d.o_norm" % i, g(lp + "o_norm.weight")),
            ("dec.l%d.o_proj" % i, g(lp + "o_proj.weight")),
        ]
    if a["kda_final_norm"]:
        out += [
            ("dec.norm.w", g(dp + "final_norm.weight")),
            ("dec.norm.b", g(dp + "final_norm.bias")),
        ]

    out += [
        ("joint.enc.w", g("joint.enc.weight")),
        ("joint.enc.b", g("joint.enc.bias")),
        ("joint.pred.w", g("joint.pred.weight")),
        ("joint.pred.b", g("joint.pred.bias")),
        ("joint.out.w", g("joint.joint_net.2.weight")),
        ("joint.out.b", g("joint.joint_net.2.bias")),
    ]

    left = sorted(set(s) - used)
    if allow_speaker_unused:
        left = [
            k
            for k in left
            if not k.startswith(("speaker_embedder.", "speaker_modulation."))
        ]
    if left:
        raise ValueError(
            "tensors libpiquito does not know what to do with: %s" % left[:8]
        )
    return out


class Layout:
    """core/pkf.h's tensors for 'haas-tdt', in file order."""

    def __init__(self):
        self.out = []

    def f32(self, name, arr):
        arr = np.asarray(arr, np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("%s is not finite" % name)
        self.out.append((name, pkf.F32, arr.shape, arr))

    def q8(self, name, m):
        q, s = pkf.quantize_q8(m)
        self.out.append((name, pkf.Q8, q.shape, q))
        self.out.append((name + ".scale", pkf.F32, s.shape, s))


def layout(canonical, a):
    """[(name, type, dims, array)] in file order."""
    C, D, M = a["sub_channels"], a["d_model"], a["n_mels"]
    V, ndur, N = a["vocab"], len(a["durations"]), a["n_fft"]
    L = Layout()
    k = np.arange(N // 2)
    for name, arr in canonical:
        if name == "mel.window":
            L.f32(name, arr)
            L.f32("mel.fft.cos", np.cos(2 * np.pi * k / N))
            L.f32("mel.fft.sin", np.sin(2 * np.pi * k / N))
        elif name == "sub.out.w":
            F = M // 8
            L.q8(name, arr.reshape(D, C, F).transpose(0, 2, 1).reshape(D, F * C))
        elif name == "joint.out.w" or name == "joint.out.b":
            rows = V + 1 + ndur
            pad = (-rows) % 16
            if arr.ndim == 2:
                L.q8(name, np.concatenate([arr, np.zeros((pad, arr.shape[1]))]))
            else:
                L.f32(name, np.concatenate([arr, np.zeros(pad)]))
        elif (
            arr.ndim == 2
            and name not in ("mel.fb", "dec.embed")
            and not name.endswith((".conv0.w", ".dw1.w", ".dw2.w", "conv.dw", ".conv"))
        ):
            L.q8(name, arr)
        else:
            L.f32(name, arr)
    return L.out


def pack(state, cfg, sp_model):
    """Pack a Haas state dict, config and SentencePiece model into .pkf parts."""
    a = arch(cfg)
    if len(sp_model.pieces) != a["vocab"]:
        raise ValueError(
            "the tokenizer has %d pieces and the decoder %d"
            % (len(sp_model.pieces), a["vocab"])
        )
    canonical = canon_tensors(state, a)
    tensors = layout(canonical, a)
    params = [(k, v) for k, v in a.items() if k != "durations"]
    params += [("n_durations", len(a["durations"]))]
    params += [("dur%d" % i, d) for i, d in enumerate(a["durations"])]
    return canonical, tensors, params, a


def pkf_weights(path):
    """Read a 'haas-tdt' .pkf back into canonical float64 weights for haas_ref.py."""
    f = pkf.File(path)
    if f.arch != ARCH:
        raise ValueError("%s is %s, expected %s" % (path, f.arch, ARCH))
    a = dict(f.params)
    a["durations"] = [f.params["dur%d" % i] for i in range(f.params["n_durations"])]
    # sub.out already carries xscaling in a .pkf, so conformer() must not scale twice
    a_ref = dict(a, xscale=None)
    w = {}
    for name in f.descs:
        if not name.endswith(".scale") and not name.startswith(("vad.", "mel.fft")):
            w[name] = f.tensor(name).astype(np.float64)
    if "sub.out.w" in w:
        C, D, F = a["sub_channels"], a["d_model"], a["n_mels"] // 8
        w["sub.out.w"] = (
            w["sub.out.w"].reshape(D, F, C).transpose(0, 2, 1).reshape(D, C * F)
        )
    n_out = a["vocab"] + 1 + a["n_durations"]
    w["joint.out.w"] = w["joint.out.w"][:n_out]
    w["joint.out.b"] = w["joint.out.b"][:n_out]
    return w, a_ref, f


def convert_file(src, vad_src, dst, repo=None, log=print):
    t0 = time.time()
    nm = nemo.Nemo(src)
    sp = spm.Model(nm.tokenizer_model())
    log("  read %s: %d tensors" % (os.path.basename(src), len(nm.state)))
    canonical, tensors, params, a = pack(nm.state, nm.config, sp)
    vad, vad_sha = silero.tensors(vad_src)
    tensors = list(tensors) + [(n, pkf.F32, arr.shape, arr) for n, arr in vad]

    stem = os.path.splitext(os.path.basename(src))[0]
    repo = repo or ("third-intelligence/" + stem)
    name = repo.split("/")[1].lower()
    card = os.path.join(os.path.dirname(src), "README.md")
    fm = convert.front_matter(card)
    langs = convert.card_languages(card) or "ja"
    lic = fm.get("license", "Apache-2.0")
    if lic.lower() == "apache-2.0":
        lic = "Apache-2.0"

    n_params = sum(
        int(np.prod(arr.shape))
        for tname, arr in canonical
        if not tname.startswith(("mel.", "pos."))
    )
    meta = {
        "family": "Haas TDT",
        "params": "%.0fM" % (n_params / 1e6),
        "source": repo,
        "source_file": os.path.basename(src),
    }
    rev = convert.revision(src)
    if rev:
        meta["revision"] = rev
    meta["source_sha256"] = convert.sha256_file(src)
    meta["card"] = "https://huggingface.co/" + repo
    meta["license"] = lic
    meta["credit"] = "Third Intelligence"
    meta["notice"] = (
        "%s by Third Intelligence, https://huggingface.co/%s, licensed %s "
        "(apache.org/licenses/LICENSE-2.0). This file holds its offline "
        "Conformer encoder, KDA prediction network, TDT joint, and verbatim/"
        "intended mode weights rearranged by piquito-tools (Focus-mode speaker "
        "enrollment weights omitted)." % (stem, repo, lic)
    )
    meta["languages"] = langs
    if nm.config.get("nemo_version"):
        meta["nemo_version"] = str(nm.config["nemo_version"])
    meta["vad"] = (
        "Silero VAD (github.com/snakers4/silero-vad), MIT, Copyright (c) 2020-present Silero Team"
    )
    meta["vad_source_file"] = os.path.basename(vad_src)
    meta["vad_sha256"] = vad_sha
    meta["recipe"] = (
        "haas: matrices q8 (int8, a scale a row; xscale=sqrt(d_model) folded into "
        "sub.out); activations int8 in blocks of 32 (encoder) or a row (KDA, joint)"
    )
    sha = convert.git_sha()
    meta["converter"] = "piquito-tools %s%s" % (__version__, " " + sha if sha else "")
    meta["converted"] = datetime.date.today().isoformat()
    meta["pktito_min"] = __version__.split("-")[0]

    vocab = pkf.vocab_blob(
        cohere.file_pieces(sp.pieces, sp.types),
        sp.types,
        convert.punctuation(sp.pieces),
    )
    size = pkf.write(dst, ARCH, name, params, tensors, vocab, meta)
    f = pkf.File(dst)
    assert f.arch == ARCH and len(f.descs) == len(tensors)
    log(
        "  wrote %s: %d tensors, %.1f MB, in %.1f s"
        % (dst, len(tensors), size / 1e6, time.time() - t0)
    )
    return dst
