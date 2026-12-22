"""Haas TDT in float64 numpy: features, Conformer encoder (with xscaling folded
into sub.out), 2-layer Kimi Delta Attention (KDA) prediction network with
verbatim / intended (--clean) modes, and label-looping TDT greedy search.
"""

import numpy as np

from . import reference
from .reference import _ln, _sigmoid, _silu, encode, features, mm

QK_L2NORM_EPS = 1e-6
NORM_EPS = 1e-5


def _softplus(x):
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


class KDADecoder:
    """2-layer pre-norm residual KDA prediction network + TDT joint."""

    def __init__(self, w, a, clean=False):
        self.w, self.a = w, a
        self.L = a["pred_layers"]
        self.P = a["pred_hidden"]
        self.H = a["kda_heads"]
        self.kh = a["kda_head_dim"]
        self.vh = a["kda_v_dim"]
        self.W = a["kda_conv"]
        self.K = self.H * self.kh
        self.V_d = self.H * self.vh
        self.final_norm = bool(a.get("kda_final_norm", 1))
        if clean:
            if not a.get("has_clean_mode") or "dec.mode.clean" not in w:
                raise ValueError("this Haas model has no intended (--clean) mode")
            self.mode_vec = w["dec.mode.clean"]
        else:
            self.mode_vec = None

    def start(self):
        return [
            (
                np.zeros((2 * self.K + self.V_d, self.W), dtype=np.float64),
                np.zeros((self.H, self.kh, self.vh), dtype=np.float64),
            )
            for _ in range(self.L)
        ]

    def step(self, label, state):
        x = self.w["dec.embed"][label]
        if self.mode_vec is not None:
            x = x + self.mode_vec
        H, kh, vh, K, V_d = self.H, self.kh, self.vh, self.K, self.V_d
        q_scale = kh**-0.5
        next_state = []
        for i in range(self.L):
            conv, S = state[i]
            p = "dec.l%d." % i
            u = _ln(x, self.w[p + "norm.w"], self.w[p + "norm.b"], NORM_EPS)
            proj = mm(u, self.w, p + "in")
            c_end = 2 * K + V_d
            qkv_in = proj[:c_end]
            f0 = proj[c_end : c_end + vh]
            g0 = proj[c_end + vh : c_end + 2 * vh]
            b_raw = proj[c_end + 2 * vh : c_end + 2 * vh + H]

            conv2 = np.concatenate([conv[:, 1:], qkv_in[:, None]], axis=1)
            qkv = _silu((conv2 * self.w[p + "conv"]).sum(-1))
            q = qkv[:K].reshape(H, kh)
            k = qkv[K : 2 * K].reshape(H, kh)
            v = qkv[2 * K :].reshape(H, vh)

            g_raw = (mm(f0, self.w, p + "f1") + self.w[p + "dt_bias"]).reshape(H, kh)
            decay = np.exp(-self.w[p + "a"][:, None] * _softplus(g_raw))
            beta = _sigmoid(b_raw)

            q = q / np.sqrt((q * q).sum(-1, keepdims=True) + QK_L2NORM_EPS) * q_scale
            k = k / np.sqrt((k * k).sum(-1, keepdims=True) + QK_L2NORM_EPS)

            S2 = S * decay[:, :, None]
            delta = (v - np.einsum("hk,hkv->hv", k, S2)) * beta[:, None]
            S2 = S2 + k[:, :, None] * delta[:, None, :]
            o = np.einsum("hk,hkv->hv", q, S2)

            gate = (mm(g0, self.w, p + "g1") + self.w[p + "g1.b"]).reshape(H, vh)
            o = o / np.sqrt((o * o).mean(-1, keepdims=True) + NORM_EPS)
            o = o * self.w[p + "o_norm"][None, :] * _sigmoid(gate)

            x = x + mm(o.reshape(-1), self.w, p + "o_proj")
            next_state.append((conv2, S2))

        if self.final_norm:
            x = _ln(x, self.w["dec.norm.w"], self.w["dec.norm.b"], NORM_EPS)
        return x, next_state

    def joint(self, fproj, gp):
        return (
            mm(np.maximum(fproj + gp, 0.0), self.w, "joint.out.w")
            + self.w["joint.out.b"]
        )


def greedy(enc, w, a, clean=False, trace=None):
    """Label-looping TDT greedy search at batch size 1: [(token, frame, dur)]."""
    dec = KDADecoder(w, a, clean=clean)
    V, durs = a["vocab"], a["durations"]
    blank = V
    T = enc.shape[0]
    fproj = mm(enc, w, "joint.enc.w") + w["joint.enc.b"]
    state = dec.start()
    g, state = dec.step(blank, state)
    gp = mm(g, w, "joint.pred.w") + w["joint.pred.b"]
    out = []
    t, last_t, lasts = 0, -1, 0
    while t < T:
        while True:
            t_label = t
            z = dec.joint(fproj[t], gp)
            k = int(np.argmax(z[: V + 1]))
            di = int(np.argmax(z[V + 1 :]))
            d = durs[di]
            if trace is not None:
                trace.append((t, k, di))
            if k == blank and d == 0:
                d = 1
            t += d
            if k != blank or t >= T:
                break
        if k == blank:
            break
        out.append((k, t_label, d))
        lasts = lasts + 1 if last_t == t_label else 1
        last_t = t_label
        g, state = dec.step(k, state)
        gp = mm(g, w, "joint.pred.w") + w["joint.pred.b"]
        if lasts >= a["max_symbols"] and last_t == t:
            t += 1
    return out


def transcribe(audio, w, a, clean=False):
    feat = features(audio, w, a)
    enc = encode(feat, w, a)
    return greedy(enc, w, a, clean=clean), feat, enc
