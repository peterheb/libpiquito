"""GigaAM Multilingual v2 checkpoint and Silero's silero_vad.onnx to one .pkf.

    piquito-tools gigaam GigaAM-Multilingual-v2/ silero_vad.onnx out.pkf

The directory is the HuggingFace repository's (`ai-sage/GigaAM-Multilingual-v2`,
revision `rnnt`): `model.safetensors`, `config.json`, `e2e_tokenizer.model` and
`README.md`. This reads them with numpy alone and lays the numbers out as
`core/pkf.h`'s `"gigaam-rnnt"` says (`docs/GIGAAM.md`):

  - a matrix is `PK_Q8`, int8 with a float32 scale a row, or with `--f32` its
    class float32 in `pk_k_gemm_f32`'s panels, or with `2:class` two int8
    planes, the second the first's rounding error;
  - `OrthogonalLinear`'s `in_channels^(-0.5) / 0.3` scale is folded in float64
    into both `s<i>.proj` and its explicit transpose `s<i>.proj_t`;
  - frontend `conv2` and `conv3` are stored in `pk_k_gemm_f32` panels over
    channel-last 3x3 patches (`[kt][kf][in_c]`), and `fe.out.w` has its columns
    permuted frequency-major (`[F3][C3]`) to match the engine's channel-last
    activations;
  - `language_fusion`'s first linear layer is split into its frame columns
    (`fusion.w0_x`) and its language-embedding columns (`fusion.w0_l`), so the
    language term is folded into the bias once per recording;
  - only the formatted `e2e` RNN-T head and its SentencePiece tokenizer are
    packed (`raw` is lowercase/unpunctuated and unused by Piquito).
"""

import datetime
import json
import os
import time

import numpy as np

from . import __version__, pkf, safetensors, silero, spm
from .cohere import panels_f32
from .convert import front_matter, git_sha, revision, sha256_file

ARCH = "gigaam-rnnt"

CLASSES = (
    "fe",  # frontend ConvNeXt pointwise convs and output projection
    "proj",  # per-stack OrthogonalLinear forward and transposed projections
    "ff",  # Zapformer feed_forward1 and feed_forward2
    "att",  # Zapformer self_attn qk_in_proj and vg_in_proj
    "atto",  # Zapformer self_attn out_proj
    "conv",  # Zapformer conv_module in_proj and out_proj
    "fusion",  # LanguageLateFusion MLP
    "dec",  # RNN-T prediction network LSTM
    "joint",  # RNN-T joint network (enc, pred, out)
)

RMS_EPS = 1e-6
ROPE_THETA = 10000.0
ORTHO_RMS = 0.3
LOG_GUARD = 1e-9
LOG_CAP = 1e9


def _parse_tuple(v, count=None):
    if isinstance(v, str):
        vals = tuple(int(x) for x in v.split(","))
    elif isinstance(v, int):
        vals = (v,)
    else:
        vals = tuple(int(x) for x in v)
    if count is not None and len(vals) == 1:
        vals = vals * count
    return vals


class Layout:
    """core/pkf.h's tensors, in file order."""

    def __init__(self, f32=()):
        self.out = []
        self.mode = {}
        for c in f32:
            if c == "all":
                for cls in CLASSES:
                    self.mode[cls] = "f"
                continue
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

    def q8(self, name, m):
        q, s = pkf.quantize_q8(m)
        self.out.append((name, pkf.Q8, q.shape, q))
        self.out.append((name + ".scale", pkf.F32, s.shape, s))

    def mat(self, name, m, cls):
        """A matrix of class cls as the file holds it."""
        m = np.asarray(m, np.float64)
        mode = self.mode.get(cls, "8")
        if mode == "f":
            self.out.append((name, pkf.F32, m.shape, panels_f32(m)))
            return
        self.q8(name, m)
        if mode == "2":
            q, s = self.out[-2][3], self.out[-1][3]
            self.q8(name + ".lo", m - pkf.dequantize_q8(q, s).astype(np.float64))


def pack(ck, cfg, sp_model, f32=()):
    """A checkpoint's tensors, config, and SentencePiece model as .pkf parts."""
    c = cfg["cfg"]
    pre = c["preprocessor"]
    enc = c["encoder"]
    head_cfg = c["heads"]["e2e"]
    dec_cfg = head_cfg["decoder"]
    jnt_cfg = head_cfg["joint"]
    dec_search = c["decodings"]["e2e"]
    lang_cfg = c.get("language_conditioning")

    used = set()

    def g(name):
        used.add(name)
        return ck.get(name).astype(np.float64)

    sr = int(pre["sample_rate"])
    n_fft = int(pre["n_fft"])
    win_len = int(pre["win_length"])
    hop_len = int(pre["hop_length"])
    n_mels = int(pre["features"])
    if pre.get("center", False):
        raise ValueError("center=True feature extractor is not supported")
    if n_fft != 320 or win_len != 320:
        raise ValueError("expected n_fft=win_length=320, got %d/%d" % (n_fft, win_len))

    fe_c1, fe_c2, fe_c3 = _parse_tuple(enc["frontend_channels"], 3)
    fe_causal = 1 if enc.get("causal_frontend", False) else 0
    if not fe_causal:
        raise ValueError("non-causal ZapformerFrontend is not supported")
    ds_list = _parse_tuple(enc["downsampling_factor"])
    n_stacks = len(ds_list)
    dims = _parse_tuple(enc["encoder_dim"], n_stacks)
    layers_list = _parse_tuple(enc["num_encoder_layers"], n_stacks)
    heads_list = _parse_tuple(enc["num_heads"], n_stacks)
    qdims = _parse_tuple(enc["query_head_dim"], n_stacks)
    vdims = _parse_tuple(enc["value_head_dim"], n_stacks)
    ff_mults = _parse_tuple(enc["feedforward_multiple"], n_stacks)
    kernels = _parse_tuple(enc["conv_params"], n_stacks)
    if len(set(qdims)) != 1 or len(set(vdims)) != 1 or qdims[0] != vdims[0]:
        raise ValueError("expected uniform q_dim == v_dim across stacks")
    q_dim = qdims[0]
    v_dim = vdims[0]
    D = int(enc.get("embed_dim") or dims[0])
    total_layers = sum(layers_list)
    if n_stacks < 1 or n_stacks > 4 or total_layers > 32:
        raise ValueError(
            "unsupported stack/layer count: %d stacks, %d layers"
            % (n_stacks, total_layers)
        )

    V = len(sp_model.pieces)
    num_classes = int(dec_cfg["num_classes"])
    if num_classes != V + 1:
        raise ValueError("num_classes %d != vocab + 1 (%d)" % (num_classes, V + 1))
    P = int(dec_cfg["pred_hidden"])
    pred_layers = int(dec_cfg["pred_rnn_layers"])
    if pred_layers != 1:
        raise ValueError("expected 1-layer RNN-T LSTM, got %d" % pred_layers)
    J = int(jnt_cfg["joint_hidden"])
    max_symbols = int(dec_search.get("max_symbols_per_step", 3))
    n_out_pad = (num_classes + 15) // 16 * 16

    langs = list(lang_cfg["languages"]) if lang_cfg else []
    n_langs = len(langs)
    lang_dim = int(lang_cfg["embedding_dim"]) if lang_cfg else 0
    film_cfg = lang_cfg.get("film", {}) if lang_cfg else {}
    fusion_cfg = lang_cfg.get("late_fusion", {}) if lang_cfg else {}
    film_mask = 0
    if film_cfg.get("enabled", False):
        placement = film_cfg.get("placement", "every_n")
        if placement == "custom":
            flayers = list(film_cfg["layers"])
        elif placement == "all":
            flayers = list(range(total_layers))
        else:
            every = int(film_cfg.get("every_n", 4))
            flayers = list(range(every - 1, total_layers, every))
        for idx in flayers:
            film_mask |= 1 << idx
    fusion_hidden = (
        int(fusion_cfg.get("hidden", 2048)) if fusion_cfg.get("enabled", False) else 0
    )

    L = Layout(f32)

    # Features: checkpoint's mel filterbank [n_mels][n_fft/2+1] and window [win_length]
    L.f32("mel.fb", g("model.preprocessor.featurizer.0.mel_scale.fb").T)
    L.f32("mel.window", g("model.preprocessor.featurizer.0.spectrogram.window"))

    # Frontend
    c1_w = g("model.encoder.encoder_embed.conv1.weight").reshape(fe_c1, 9)
    L.f32("fe.c1.w", c1_w)
    L.f32("fe.c1.b", g("model.encoder.encoder_embed.conv1.bias"))
    # conv2/conv3: [out_c, in_c, 3, 3] -> [out_c, 3, 3, in_c] -> panels_f32([out_c, 9*in_c])
    c2_w = (
        g("model.encoder.encoder_embed.conv2.weight")
        .transpose(0, 2, 3, 1)
        .reshape(fe_c2, 9 * fe_c1)
    )
    L.f32("fe.c2.w", panels_f32(c2_w))
    L.f32("fe.c2.b", g("model.encoder.encoder_embed.conv2.bias"))
    c3_w = (
        g("model.encoder.encoder_embed.conv3.weight")
        .transpose(0, 2, 3, 1)
        .reshape(fe_c3, 9 * fe_c2)
    )
    L.f32("fe.c3.w", panels_f32(c3_w))
    L.f32("fe.c3.b", g("model.encoder.encoder_embed.conv3.bias"))
    # ConvNeXt depthwise 3x3 + pointwise 1x1s
    dw_w = g("model.encoder.encoder_embed.convnext.depthwise_conv.weight").reshape(
        fe_c3, 9
    )
    L.f32("fe.dw.w", dw_w)
    L.f32("fe.dw.b", g("model.encoder.encoder_embed.convnext.depthwise_conv.bias"))
    pw1_w = g("model.encoder.encoder_embed.convnext.pointwise_conv1.weight").reshape(
        3 * fe_c3, fe_c3
    )
    L.mat("fe.pw1.w", pw1_w, "fe")
    L.f32("fe.pw1.b", g("model.encoder.encoder_embed.convnext.pointwise_conv1.bias"))
    pw2_w = g("model.encoder.encoder_embed.convnext.pointwise_conv2.weight").reshape(
        fe_c3, 3 * fe_c3
    )
    L.mat("fe.pw2.w", pw2_w, "fe")
    L.f32("fe.pw2.b", g("model.encoder.encoder_embed.convnext.pointwise_conv2.bias"))
    # Output projection: permute [D, C3, F3] -> [D, F3, C3] for channel-last frontend output
    F3 = ((n_mels - 1) // 2 - 1) // 2
    out_w = (
        g("model.encoder.encoder_embed.out.weight")
        .reshape(D, fe_c3, F3)
        .transpose(0, 2, 1)
        .reshape(D, F3 * fe_c3)
    )
    L.mat("fe.out.w", out_w, "fe")
    L.f32("fe.out.b", g("model.encoder.encoder_embed.out.bias"))

    # RoPE inverse frequencies (computed in float64, rounded once to float32)
    inv_freq = 1.0 / (ROPE_THETA ** (np.arange(0, q_dim, 2, dtype=np.float64) / q_dim))
    L.f32("enc.rope", inv_freq)

    # Zapformer stacks
    gidx = 0
    for s in range(n_stacks):
        ds = ds_list[s]
        Ds = dims[s]
        Ls = layers_list[s]
        Hs = heads_list[s]
        Fs = Ds * ff_mults[s]
        Ks = kernels[s]
        in_dim = ds * D
        sp = "model.encoder.encoder.encoders.%d." % s

        # OrthogonalLinear scale folded in float64 into both forward and transposed projections
        scale = (in_dim**-0.5) / ORTHO_RMS
        pw = g(sp + "proj.weight") * scale
        L.mat("s%d.proj" % s, pw, "proj")
        L.mat("s%d.proj_t" % s, pw.T, "proj")
        L.f32("s%d.in_scale" % s, g(sp + "input_scale"))
        L.f32("s%d.res_scale" % s, g(sp + "residual_scales"))

        for l in range(Ls):
            lp = "%slayers.%d." % (sp, l)
            outp = "l%d." % gidx
            L.mat(outp + "ff1.up", g(lp + "feed_forward1.in_proj.weight"), "ff")
            L.f32(outp + "ff1.up.b", g(lp + "feed_forward1.in_proj.bias"))
            L.mat(outp + "ff1.dn", g(lp + "feed_forward1.out_proj.weight"), "ff")
            L.f32(outp + "ff1.dn.b", g(lp + "feed_forward1.out_proj.bias"))

            L.f32(outp + "att.norm", g(lp + "self_attn.in_norm.weight"))
            L.mat(outp + "att.qk", g(lp + "self_attn.qk_in_proj.weight"), "att")
            L.f32(outp + "att.qk.b", g(lp + "self_attn.qk_in_proj.bias"))
            L.mat(outp + "att.vg", g(lp + "self_attn.vg_in_proj.weight"), "att")
            L.f32(outp + "att.vg.b", g(lp + "self_attn.vg_in_proj.bias"))
            L.mat(outp + "att.o", g(lp + "self_attn.out_proj.weight"), "atto")
            L.f32(outp + "att.o.b", g(lp + "self_attn.out_proj.bias"))

            L.mat(outp + "conv.in", g(lp + "conv_module.in_proj.weight"), "conv")
            L.f32(outp + "conv.in.b", g(lp + "conv_module.in_proj.bias"))
            L.f32(
                outp + "conv.dw",
                g(lp + "conv_module.depthwise_conv.weight").reshape(Ds, Ks),
            )
            L.f32(outp + "conv.dw.b", g(lp + "conv_module.depthwise_conv.bias"))
            L.f32(outp + "conv.wm", g(lp + "conv_module.weighted_mean.weights"))
            L.mat(outp + "conv.out", g(lp + "conv_module.out_proj.weight"), "conv")
            L.f32(outp + "conv.out.b", g(lp + "conv_module.out_proj.bias"))

            L.mat(outp + "ff2.up", g(lp + "feed_forward2.in_proj.weight"), "ff")
            L.f32(outp + "ff2.up.b", g(lp + "feed_forward2.in_proj.bias"))
            L.mat(outp + "ff2.dn", g(lp + "feed_forward2.out_proj.weight"), "ff")
            L.f32(outp + "ff2.dn.b", g(lp + "feed_forward2.out_proj.bias"))

            L.f32(outp + "norm", g(lp + "norm.weight"))

            if film_mask & (1 << gidx):
                fp = "model.encoder.language_film.projections.%d." % gidx
                L.f32(outp + "film.w", g(fp + "weight"))
                L.f32(outp + "film.b", g(fp + "bias"))
            gidx += 1

    # Output RmsNorm (scalar scale and eps)
    out_scale = float(g("model.encoder.encoder.out_norm.scale").reshape(()))
    out_eps = float(g("model.encoder.encoder.out_norm.eps").reshape(()))
    L.f32("enc.out_norm", np.array([out_scale, out_eps], dtype=np.float32))

    # Language embedding & late fusion
    if n_langs > 0:
        emb = g("model.language_embedding.weight")[: n_langs + 1]
        L.f32("lang.embed", emb)
    if fusion_hidden > 0:
        fw0 = g("model.language_fusion.kernel.0.weight")
        L.mat("fusion.w0_x", fw0[:, :D], "fusion")
        L.f32("fusion.w0_l", fw0[:, D:])
        L.f32("fusion.b0", g("model.language_fusion.kernel.0.bias"))
        L.mat("fusion.w1", g("model.language_fusion.kernel.3.weight"), "fusion")
        L.f32("fusion.b1", g("model.language_fusion.kernel.3.bias"))

    # e2e RNN-T decoder & joint
    dec_emb = g("model.heads.e2e.decoder.embed.weight").copy()
    dec_emb[V] = 0.0
    L.f32("dec.embed", dec_emb)
    L.mat("dec.l0.wx", g("model.heads.e2e.decoder.lstm.weight_ih_l0"), "dec")
    L.mat("dec.l0.wh", g("model.heads.e2e.decoder.lstm.weight_hh_l0"), "dec")
    L.f32(
        "dec.l0.b",
        g("model.heads.e2e.decoder.lstm.bias_ih_l0")
        + g("model.heads.e2e.decoder.lstm.bias_hh_l0"),
    )
    L.mat("joint.enc.w", g("model.heads.e2e.joint.enc.weight"), "joint")
    L.f32("joint.enc.b", g("model.heads.e2e.joint.enc.bias"))
    L.mat("joint.pred.w", g("model.heads.e2e.joint.pred.weight"), "joint")
    L.f32("joint.pred.b", g("model.heads.e2e.joint.pred.bias"))

    jw = np.zeros((n_out_pad, J), dtype=np.float64)
    jb = np.zeros(n_out_pad, dtype=np.float64)
    jw[:num_classes] = g("model.heads.e2e.joint.joint_net.1.weight")
    jb[:num_classes] = g("model.heads.e2e.joint.joint_net.1.bias")
    L.mat("joint.out.w", jw, "joint")
    L.f32("joint.out.b", jb)

    # Verify only expected ignored keys remain (raw head + duplicated rope_bank tables)
    ignored = set(ck.names()) - used
    bad = [
        k
        for k in sorted(ignored)
        if not k.startswith("model.heads.raw.") and ".rope_bank.tables." not in k
    ]
    if bad:
        raise ValueError("unhandled checkpoint tensors: %s" % ", ".join(bad[:10]))

    params = [
        ("sample_rate", sr),
        ("n_fft", n_fft),
        ("win_length", win_len),
        ("hop_length", hop_len),
        ("n_mels", n_mels),
        ("log_guard", LOG_GUARD),
        ("log_cap", LOG_CAP),
        ("fe_c1", fe_c1),
        ("fe_c2", fe_c2),
        ("fe_c3", fe_c3),
        ("fe_causal", fe_causal),
        ("n_stacks", n_stacks),
        ("d_model", D),
        ("q_dim", q_dim),
        ("v_dim", v_dim),
        ("rms_eps", RMS_EPS),
        ("rope_theta", ROPE_THETA),
    ]
    for s in range(n_stacks):
        params += [
            ("s%d.ds" % s, ds_list[s]),
            ("s%d.dim" % s, dims[s]),
            ("s%d.layers" % s, layers_list[s]),
            ("s%d.heads" % s, heads_list[s]),
            ("s%d.ff_dim" % s, dims[s] * ff_mults[s]),
            ("s%d.kernel" % s, kernels[s]),
        ]
    params += [
        ("n_langs", n_langs),
        ("lang_dim", lang_dim),
        ("film_mask", film_mask),
        ("fusion_hidden", fusion_hidden),
        ("vocab", V),
        ("pred_hidden", P),
        ("pred_layers", pred_layers),
        ("joint_hidden", J),
        ("max_symbols", max_symbols),
    ]
    return L, params, langs


def convert(src_dir, vad_path, dst_path, f32=()):
    t0 = time.time()
    with open(os.path.join(src_dir, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    tok_name = cfg["cfg"]["decodings"]["e2e"]["model_path"]
    with open(os.path.join(src_dir, tok_name), "rb") as f:
        sp_model = spm.Model(f.read())
    if sp_model.byte_fallback or any(t == spm.BYTE for t in sp_model.types):
        raise ValueError("unexpected byte pieces in GigaAM SentencePiece model")

    ck = safetensors.Checkpoint(src_dir)
    L, params, langs = pack(ck, cfg, sp_model, f32)

    vad, vad_sha = silero.tensors(vad_path)
    tensors = list(L.out) + [(n, pkf.F32, arr.shape, arr) for n, arr in vad]

    # No NeMo space-before-punctuation stripping: GigaAM uses plain SentencePiece decode.
    vocab = pkf.vocab_blob(sp_model.pieces, sp_model.types, "")

    fm = front_matter(os.path.join(src_dir, "README.md"))
    lic = fm.get("license", "mit").upper()
    if lic == "MIT":
        lic = "MIT"
    meta = {
        "source": "ai-sage/GigaAM-Multilingual-v2",
        "card": "https://huggingface.co/ai-sage/GigaAM-Multilingual-v2",
        "source_file": "model.safetensors",
        "source_revision": revision(os.path.join(src_dir, "model.safetensors"))
        or "rnnt",
        "source_sha256": sha256_file(os.path.join(src_dir, "model.safetensors")),
        "license": lic,
        "languages": ",".join(langs),
        "vad": "Silero VAD (github.com/snakers4/silero-vad), MIT, Copyright (c) 2020-present Silero Team",
        "vad_source_file": os.path.basename(vad_path),
        "vad_sha256": vad_sha,
        "converter": "piquito-tools %s %s" % (__version__, git_sha() or "unknown"),
        "converted": datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        ),
        "pktito_min": __version__.split("-")[0],
    }
    name = "gigaam-multilingual-v2"
    size = pkf.write(dst_path, ARCH, name, params, tensors, vocab, meta)
    f = pkf.File(dst_path)
    assert f.arch == ARCH and len(f.descs) == len(tensors)
    print(
        "%s: %.1f MB, %d tensors, %d vocab, %d languages (%.1fs)"
        % (
            dst_path,
            size / 1e6,
            len(tensors),
            len(f.pieces),
            len(langs),
            time.time() - t0,
        )
    )
    return size
