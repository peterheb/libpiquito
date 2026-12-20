"""Float64 numpy reference for GigaAM Multilingual v2 (`gigaam-rnnt` .pkf).

Runs directly from a `.pkf` file (both float32 and int8) so we can verify
1) converter + reference parity against PyTorch float32, and
2) C engine parity against float64 reference on exact `.pkf` weights.
"""

import numpy as np

from . import pkf, spm


def unpanels_f32(arr):
    """Inverse of cohere.panels_f32: [rows][cols] panels -> row-major [rows][cols]."""
    rows, cols = arr.shape
    return (
        arr.reshape(rows // 16, cols, 16)
        .transpose(0, 2, 1)
        .reshape(rows, cols)
        .astype(np.float64)
    )


def load_pkf(path):
    f = pkf.File(path)
    if f.arch != "gigaam-rnnt":
        raise ValueError("%s: arch is %r, not 'gigaam-rnnt'" % (path, f.arch))
    p = dict(f.params)
    w = {}
    for name, (typ, ndim, dims, off, nbytes) in f.descs.items():
        if name.endswith(".scale") or name.endswith(".lo") or name.startswith("vad."):
            continue
        if typ == pkf.Q8:
            arr = f.tensor(name).astype(np.float64)
            if name + ".lo" in f.descs:
                arr = arr + f.tensor(name + ".lo").astype(np.float64)
            w[name] = arr
        elif typ == pkf.F32:
            raw = f.raw(name)
            # Matrices stored as panels_f32 when --f32 is used, plus fe.c2.w and fe.c3.w
            if name in ("fe.c2.w", "fe.c3.w") or (
                ndim == 2
                and not name.startswith("mel.")
                and not name.endswith(".dw")
                and not name.endswith(".film.w")
                and name
                not in ("fe.c1.w", "fe.dw.w", "lang.embed", "fusion.w0_l", "dec.embed")
            ):
                w[name] = unpanels_f32(raw)
            else:
                w[name] = raw.astype(np.float64)
    langs = [s for s in f.meta.get("languages", "").split(",") if s]
    return w, p, f, langs


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -87.0, 88.0)))


def silu(x):
    return x * sigmoid(x)


def swish_l(x):
    return (
        silu(0.639521598815918 * x - 2.087040662765503)
        - 0.021007252857089043 * x
        + 0.2303316444158554
    )


def swish_r(x):
    return (
        silu(0.683202862739563 * x - 0.31602001190185547)
        - 0.012898006476461887 * x
        + 0.133248575988922
    )


def rmsnorm(x, weight, eps):
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return x / np.sqrt(ms + eps) * weight


def features(wav, w, p):
    """FeatureExtractor: center=False, n_fft=win=320, hop=160, 64 HTK mels, log clamp."""
    wav = np.asarray(wav, dtype=np.float64)
    n_fft = p["n_fft"]
    hop = p["hop_length"]
    if len(wav) < n_fft:
        return np.zeros((0, p["n_mels"]), dtype=np.float64)
    T0 = (len(wav) - n_fft) // hop + 1
    idx = np.arange(T0)[:, None] * hop + np.arange(n_fft)[None, :]
    frames = wav[idx] * w["mel.window"][None, :]
    spec = np.fft.rfft(frames, n=n_fft, axis=-1)
    power = spec.real * spec.real + spec.imag * spec.imag
    mel = power @ w["mel.fb"].T
    mel = np.clip(mel, float(p["log_guard"]), float(p["log_cap"]))
    return np.log(mel)


def conv2d_cl(x, weight, bias, stride=(1, 1), pad_t=(0, 0), pad_f=(0, 0)):
    """Channel-last Conv2d: x [T, F, Cin], weight [Cout, 9*Cin] (kt, kf, ic)."""
    T, F, Cin = x.shape
    st, sf = stride
    xp = np.pad(
        x, ((pad_t[0], pad_t[1]), (pad_f[0], pad_f[1]), (0, 0)), mode="constant"
    )
    Tp, Fp, _ = xp.shape
    To = (Tp - 3) // st + 1
    Fo = (Fp - 3) // sf + 1
    patches = np.empty((To, Fo, 9 * Cin), dtype=np.float64)
    k = 0
    for dt in range(3):
        for df in range(3):
            patches[:, :, k * Cin : (k + 1) * Cin] = xp[
                dt : dt + To * st : st, df : df + Fo * sf : sf, :
            ]
            k += 1
    return patches @ weight.T + bias


def dwconv2d_cl(x, weight, bias, pad_t=(2, 0), pad_f=(1, 1)):
    """Channel-last depthwise 3x3 Conv2d: x [T, F, C], weight [C, 9]."""
    T, F, C = x.shape
    xp = np.pad(
        x, ((pad_t[0], pad_t[1]), (pad_f[0], pad_f[1]), (0, 0)), mode="constant"
    )
    out = np.broadcast_to(bias, (T, F, C)).copy()
    k = 0
    for dt in range(3):
        for df in range(3):
            out += xp[dt : dt + T, df : df + F, :] * weight[:, k]
            k += 1
    return out


def frontend(feat, w, p):
    """ZapformerFrontend (causal=True): feat [T0, M] -> [T2, D]."""
    T0, M = feat.shape
    if T0 == 0:
        return np.zeros((0, p["d_model"]), dtype=np.float64)
    x = feat[:, :, None]  # [T0, M, 1]
    x = swish_r(
        conv2d_cl(
            x, w["fe.c1.w"], w["fe.c1.b"], stride=(1, 1), pad_t=(2, 0), pad_f=(1, 1)
        )
    )
    x = swish_r(
        conv2d_cl(
            x, w["fe.c2.w"], w["fe.c2.b"], stride=(2, 2), pad_t=(1, 1), pad_f=(0, 0)
        )
    )
    x = swish_r(
        conv2d_cl(
            x, w["fe.c3.w"], w["fe.c3.b"], stride=(2, 2), pad_t=(1, 1), pad_f=(0, 0)
        )
    )
    # ConvNeXt
    res = x
    y = dwconv2d_cl(x, w["fe.dw.w"], w["fe.dw.b"], pad_t=(2, 0), pad_f=(1, 1))
    y = swish_l(y @ w["fe.pw1.w"].T + w["fe.pw1.b"])
    x = res + (y @ w["fe.pw2.w"].T + w["fe.pw2.b"])
    T2 = x.shape[0]
    return x.reshape(T2, -1) @ w["fe.out.w"].T + w["fe.out.b"]


def apply_rope(x, cos, sin):
    """Interleaved-pair RoPE: x [T, H, D], cos/sin [T, 1, D/2]."""
    T, H, D = x.shape
    xp = x.reshape(T, H, D // 2, 2)
    x0, x1 = xp[..., 0], xp[..., 1]
    y0 = x0 * cos - x1 * sin
    y1 = x0 * sin + x1 * cos
    return np.stack((y0, y1), axis=-1).reshape(T, H, D)


def encode(feat, w, p, lang_slot=0):
    x = frontend(feat, w, p)
    T_orig = x.shape[0]
    if T_orig == 0:
        return x
    n_stacks = p["n_stacks"]
    max_ds = max(p["s%d.ds" % s] for s in range(n_stacks))
    pad = (-T_orig) % max_ds
    if pad:
        x = np.pad(x, ((0, pad), (0, 0)), mode="constant")
    T_pad = x.shape[0]
    valid_full = np.arange(T_pad) < T_orig
    rms_eps = float(p["rms_eps"])
    q_dim = p["q_dim"]
    v_dim = p["v_dim"]
    inv_freq = w["enc.rope"]
    film_mask = p["film_mask"]
    lang_emb = w["lang.embed"][lang_slot] if p["n_langs"] > 0 else None

    gidx = 0
    for s in range(n_stacks):
        ds = p["s%d.ds" % s]
        Ds = p["s%d.dim" % s]
        Ls = p["s%d.layers" % s]
        Hs = p["s%d.heads" % s]
        Ks = p["s%d.kernel" % s]
        if ds > 1:
            x = x * valid_full[:, None]
        T_s = T_pad // ds
        x = x.reshape(T_s, ds * p["d_model"])
        valid = valid_full[::ds]
        T_valid = int(valid.sum())
        pos = np.arange(T_s, dtype=np.float64)[:, None] * inv_freq[None, :]
        cos = np.cos(pos)[:, None, :]
        sin = np.sin(pos)[:, None, :]

        stack_res = x
        x = x @ w["s%d.proj" % s].T
        res_scales = w["s%d.res_scale" % s]
        bypass = res_scales[0] * x
        x = w["s%d.in_scale" % s][0] * x

        for l in range(Ls):
            lp = "l%d." % gidx
            layer_res = x
            qk_in = x

            # ff1
            x = x + (
                swish_r(x @ w[lp + "ff1.up"].T + w[lp + "ff1.up.b"])
                @ w[lp + "ff1.dn"].T
                + w[lp + "ff1.dn.b"]
            )

            # self_attn
            qn = rmsnorm(qk_in, w[lp + "att.norm"], rms_eps)
            qk = qn @ w[lp + "att.qk"].T + w[lp + "att.qk.b"]
            q, k = np.split(qk, 2, axis=-1)
            q = apply_rope(q.reshape(T_s, Hs, q_dim), cos, sin)
            k = apply_rope(k.reshape(T_s, Hs, q_dim), cos, sin)
            vg = x @ w[lp + "att.vg"].T + w[lp + "att.vg.b"]
            v, gi, go = np.split(vg, 3, axis=-1)
            v = (v * sigmoid(gi)).reshape(T_s, Hs, v_dim)
            # Attention over valid keys [0 .. T_valid)
            qh = q.transpose(1, 0, 2)  # [H, T_s, q_dim]
            kh = k[:T_valid].transpose(1, 0, 2)  # [H, T_valid, q_dim]
            vh = v[:T_valid].transpose(1, 0, 2)  # [H, T_valid, v_dim]
            scores = (qh @ kh.transpose(0, 2, 1)) * (q_dim**-0.5)
            scores -= scores.max(axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= probs.sum(axis=-1, keepdims=True)
            ao = (probs @ vh).transpose(1, 0, 2).reshape(T_s, Hs * v_dim)
            x = x + ((ao * sigmoid(go)) @ w[lp + "att.o"].T + w[lp + "att.o.b"])

            # conv_module
            cg = x @ w[lp + "conv.in"].T + w[lp + "conv.in.b"]
            xc, gate = np.split(cg, 2, axis=-1)
            xc = xc * valid[:, None]
            mean = (xc[:T_valid].sum(axis=0, keepdims=True) / max(1, T_valid)) * w[
                lp + "conv.wm"
            ][None, :]
            pad_k = Ks // 2
            xcp = np.pad(xc, ((pad_k, pad_k), (0, 0)), mode="constant")
            dw = w[lp + "conv.dw"]  # [Ds, Ks]
            yc = np.broadcast_to(w[lp + "conv.dw.b"], (T_s, Ds)).copy()
            for j in range(Ks):
                yc += xcp[j : j + T_s] * dw[:, j]
            x = x + (
                swish_r((yc + mean) * sigmoid(gate)) @ w[lp + "conv.out"].T
                + w[lp + "conv.out.b"]
            )

            # ff2
            x = x + (
                swish_r(x @ w[lp + "ff2.up"].T + w[lp + "ff2.up.b"])
                @ w[lp + "ff2.dn"].T
                + w[lp + "ff2.dn.b"]
            )

            # layer norm + 0.25 residual
            x = rmsnorm(layer_res + 0.25 * (x - layer_res), w[lp + "norm"], rms_eps)

            # language FiLM
            if film_mask & (1 << gidx):
                gb = w[lp + "film.w"] @ lang_emb + w[lp + "film.b"]
                gamma, beta = gb[:Ds], gb[Ds:]
                x = x * (1.0 + gamma[None, :]) + beta[None, :]

            bypass = bypass + res_scales[l + 1] * x
            gidx += 1

        x = stack_res + bypass @ w["s%d.proj_t" % s].T
        x = x.reshape(T_pad, p["d_model"])

    x = x[:T_orig]
    scale, eps = w["enc.out_norm"][0], w["enc.out_norm"][1]
    x = x * (scale / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps * eps))

    if p["fusion_hidden"] > 0:
        b0 = w["fusion.w0_l"] @ lang_emb + w["fusion.b0"]
        h = np.maximum(0.0, x @ w["fusion.w0_x"].T + b0[None, :])
        x = x + (h @ w["fusion.w1"].T + w["fusion.b1"])

    return x


def decode(enc, w, p):
    """RNN-T greedy search: returns [(token_id, frame), ...]."""
    T = enc.shape[0]
    if T == 0:
        return []
    V = p["vocab"]
    blank = V
    P = p["pred_hidden"]
    max_sym = p["max_symbols"]

    fproj = enc @ w["joint.enc.w"].T + w["joint.enc.b"]
    emb = w["dec.embed"]
    wx, wh, lb = w["dec.l0.wx"], w["dec.l0.wh"], w["dec.l0.b"]
    jp_w, jp_b = w["joint.pred.w"], w["joint.pred.b"]
    jo_w, jo_b = w["joint.out.w"][: V + 1], w["joint.out.b"][: V + 1]

    h = np.zeros(P, dtype=np.float64)
    c = np.zeros(P, dtype=np.float64)

    def predict(label):
        nonlocal h, c
        g = wx @ emb[label] + wh @ h + lb
        gi, gf, gg, go = np.split(g, 4)
        c = sigmoid(gf) * c + sigmoid(gi) * np.tanh(gg)
        h = sigmoid(go) * np.tanh(c)
        return jp_w @ h + jp_b

    gp = predict(blank)
    toks = []
    t = 0
    rep = 0
    while t < T:
        z = np.maximum(0.0, fproj[t] + gp)
        logits = jo_w @ z + jo_b
        k = int(np.argmax(logits))
        if k == blank:
            t += 1
            rep = 0
        else:
            toks.append((k, t))
            gp = predict(k)
            rep += 1
            if rep >= max_sym:
                t += 1
                rep = 0
    return toks


def decode_text(f, ids):
    m = spm.Model.__new__(spm.Model)
    m.pieces, m.types = f.pieces, f.types
    m.unk_surface, m.add_dummy_prefix, m.remove_extra_whitespaces = " ⁇ ", True, False
    return m.decode(ids)


def transcribe(wav, w, p, f, language=None, langs=()):
    slot = 0
    if language and language != "auto":
        code = "kk" if language.lower() == "kz" else language.lower()
        slot = langs.index(code) + 1
    feat = features(wav, w, p)
    enc = encode(feat, w, p, lang_slot=slot)
    toks = decode(enc, w, p)
    text = decode_text(f, [k for k, _ in toks])
    return toks, text, enc
