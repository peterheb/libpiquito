"""GigaAM Multilingual v2's encoder as a Core ML program, for Apple's Neural
Engine.

  gigaam_encoder.py MODEL.pkf OUT.mlmodelc [--frames 3072]
                    [--act exp|mix|native] [--rms direct|maxmean]
                    [--fp16] [--f32] [--layers N] [--parts K,...]

The arithmetic is core/gigaam.c's ga_frontend and ga_encode (and
tools/piquito_tools/gigaam_ref.py's encode), on a GigaAM .pkf's tensors,
written as a Core ML MLProgram in the Neural Engine's layout: activations
[1][C][1][T], channels then time, so that every matrix is a 1x1 convolution
and each RMS norm reduces over channels. The frontend's 2-D convolutions
run on [1][C][F][T], frequency then time.

One function a stack, run one after another ("f3072p0", "f3072p1",
"f3072p2"): the frontend and stack 0 (7 layers at 40 ms), stack 1 (12 at
80 ms), and stack 2 (6 at 40 ms) with the output norm and the language late
fusion. Between them the outer stream "x" [1][d_model][1][T/4], the only
state a stack hands the next. Each takes the features' mask [1][1][1][T]
(1 on the recording's frames, 0 on the padding) and "cond".

The language conditioning is an input, "cond" [1][N][1][1], not part of
the program: each FiLM layer's gamma and beta ([Ds] each, in layer order)
and then the late fusion's bias with the language's columns folded in
([fusion_hidden]), the very vectors core/gigaam.c's update_lang_vectors
computes in float32 once a language is set. One program serves `auto` and
all 21 tags, and the vectors are the CPU's own, rounded once to fp16, where
computing them from the 128-wide embedding in the program would round
through fp16 products as well (cond_layout gives the offsets; core/gigaam.c
fills it).

Padding: the runtime fills the features past the recording with zeros and
the mask with zeros there. The program zeroes what core/gigaam.c treats as
absent: the frontend's first two convolutions' outputs past their valid
frames (the third and the ConvNeXt are causal, and nothing valid reads past
them), the outer stream past the recording before the 80 ms stack (as
ga_encode does), the convolution module's input past the valid frames (its
mean and its depthwise taps), and the attention's padded keys (-10000 on
their scores).

Exact rewrites (the same function, fewer ops on the Neural Engine):
  - SwishR / SwishL (u sigmoid(u) - a x + b, u = alpha x - beta): alpha and
    beta folded into the matrix before them, so the program computes
    u (sigmoid(u) - a / alpha) and the constant b - a beta / alpha goes into
    the next matrix's bias (row sums of its int8 weights times it), where
    that matrix is a 1x1 convolution; added where it isn't (the frontend);
  - RoPE's interleaved pairs: q's and k's rows of att.qk put in the order
    (even components, then odd) within each head, so the rotation is two
    halves, as the scores are the same under one permutation of both;
  - the scores' 1/sqrt(64) folded into q's rows (a power of two);
  - the layer's RMSNorm(res + 0.25 (x - res)) as RMSNorm(3 res + x) with
    its eps times 16, the norm being scale invariant;
  - the 80 ms stack's frame pairs: its down projection a convolution of
    kernel 2 and stride 2 over time, its up projection a 1x1 convolution to
    the pairs' channels and a reshape to the frames.

Sigmoids: every one as y / (1 + exp(-x)) by default (--act exp), Core ML's
sigmoid in none. The Neural Engine's sigmoid is off by an amount that
does not average out over a feed-forward's 3,840 to 4,096 hidden units: in
the feed-forwards alone (--act mix) the encoder was 17.2% from float64 on a
2.7 s recording and 2.8% on a 27 s one, the exp form everywhere 0.90% and
0.29%, for 128 ms a 30.72 s chunk where mix took 123 (tools/ane/CLIMB.md,
2026-12-19).

Weights: every q8 matrix of the .pkf is int8 here as it is there, the same
int8 values and a scale an output channel (its row's, rounded to fp16),
through Core ML's constexpr_blockwise_shift_scale; the frontend's 3x3
convolutions, the depthwise ones and the vectors stay float (fp16), as the
.pkf keeps them float32. --fp16 makes every matrix fp16 (dequantized),
--f32 every weight and op float32 (for checking the program on the CPU).
"""

import argparse
import gc
import os
import subprocess
import sys
import tempfile

import numpy as np
import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from piquito_tools import pkf  # noqa: E402

# SwishR and SwishL (core/gigaam.c): u sigmoid(u) - a x + b, u = alpha x - beta
SWISH_R = (
    0.683202862739563,
    0.31602001190185547,
    0.012898006476461887,
    0.133248575988922,
)
SWISH_L = (
    0.639521598815918,
    2.087040662765503,
    0.021007252857089043,
    0.2303316444158554,
)

# f32 tensors of a .pkf that are not panels (gigaam_ref.load_pkf's rule)
RAW_F32 = ("fe.c1.w", "fe.dw.w", "lang.embed", "fusion.w0_l", "dec.embed")


def swish_fold(k):
    """alpha, beta, c1 and c0 of a swish k: u = alpha x - beta and
    swish(x) = u (sigmoid(u) - c1) + c0"""
    alpha, beta, a, b = k
    return alpha, beta, a / alpha, b - a * beta / alpha


class LazyWeights:
    """A GigaAM .pkf's tensors read when asked for: a q8 matrix as its int8
    values (row-major) and a scale a row, any tensor as float64 (a q8 one
    de-quantized), so that a build reads one matrix at a time."""

    def __init__(self, path):
        self.f = pkf.File(path)
        if self.f.arch != "gigaam-rnnt":
            raise ValueError(
                "%s: architecture is %r, not 'gigaam-rnnt'" % (path, self.f.arch)
            )
        if self.f.params.get("encoder_coreml"):
            raise ValueError("%s: slim model has no encoder weights" % path)
        self.p = dict(self.f.params)

    def is_q8(self, name):
        return self.f.descs[name][0] == pkf.Q8

    def q8(self, name):
        data = self.f.raw(name)
        rows, cols = data.shape
        q = (
            data.reshape(rows // pkf.QR, cols // pkf.QG, pkf.QR, pkf.QG)
            .transpose(0, 2, 1, 3)
            .reshape(rows, cols)
        )
        return np.ascontiguousarray(q), self.f.raw(name + ".scale").astype(np.float64)

    def __getitem__(self, name):
        typ, ndim = self.f.descs[name][:2]
        if typ == pkf.Q8:
            return self.f.tensor(name).astype(np.float64)
        raw = self.f.raw(name)
        if (
            ndim == 2
            and name not in RAW_F32
            and not name.startswith("mel.")
            and not name.endswith(".dw")
            and not name.endswith(".film.w")
        ):
            rows, cols = raw.shape  # panels of 16 rows (cohere.panels_f32)
            return (
                raw.reshape(rows // 16, cols, 16)
                .transpose(0, 2, 1)
                .reshape(rows, cols)
                .astype(np.float64)
            )
        return raw.astype(np.float64)


def film_layers(p):
    """The global indices of the layers with a language FiLM"""
    n = sum(p["s%d.layers" % s] for s in range(p["n_stacks"]))
    return [g for g in range(n) if p.get("n_langs", 0) and p["film_mask"] >> g & 1]


def stack_of(p, g):
    """(stack, its first layer) of global layer g"""
    first = 0
    for s in range(p["n_stacks"]):
        if g < first + p["s%d.layers" % s]:
            return s, first
        first += p["s%d.layers" % s]
    raise ValueError("no layer %d" % g)


def cond_layout(p):
    """{layer: offset of its gamma; its beta follows, Ds on} and the fusion
    bias's offset, and the vector's length: the order core/gigaam.c fills
    "cond" in. Empty (length 0) for a model without languages."""
    off, at = {}, 0
    for g in film_layers(p):
        off[g] = at
        at += 2 * p["s%d.dim" % stack_of(p, g)[0]]
    fusion = None
    if p.get("n_langs", 0) and p.get("fusion_hidden", 0):
        fusion = at
        at += p["fusion_hidden"]
    return off, fusion, at


def build(w, T, dt, part, act="exp", rms="direct", fp16_weights=False, layers=None):
    """The program for stack `part` (0, 1 or 2) at T feature frames (a
    multiple of 512 recommended; 3072 = 30.72 s, T/4 encoder frames).
    `layers` caps the stack's layers (a timing or debugging build)."""
    p = w.p
    D, M = p["d_model"], p["n_mels"]
    T1 = (T + 1) // 2
    T2 = (T1 + 1) // 2
    mtype = types.fp16 if dt == np.float16 else types.fp32
    dq = dt != np.float16 or fp16_weights  # matrices as float, not int8
    eps = float(p["rms_eps"])
    film_off, fusion_off, n_cond = cond_layout(p)
    first = sum(p["s%d.layers" % s] for s in range(part))
    n_layers = (
        p["s%d.layers" % part]
        if layers is None
        else min(layers, p["s%d.layers" % part])
    )
    last = part == p["n_stacks"] - 1

    def c(x):
        arr = np.asarray(x, np.float64).astype(dt)
        if not np.isfinite(arr).all():
            raise ValueError("non-finite constant after casting to %s" % dt)
        return arr

    def weight(name, rows=None, row_scale=None, shape=None):
        """matrix name's weights for a convolution: rows (a permutation or
        selection of its rows), each row times row_scale, reshaped by
        shape (from [rows][cols] to the op's weight; default 1x1): int8
        with a scale a row where the .pkf has it int8"""
        q, s = w.q8(name) if w.is_q8(name) else (w[name], None)
        if rows is not None:
            q = q[rows]
            s = None if s is None else s[rows]
        k = (
            np.ones(q.shape[0])
            if row_scale is None
            else np.broadcast_to(row_scale, q.shape[:1])
        )
        if shape is None:

            def shape(m):
                return m[:, :, None, None]

        if s is None or dq:
            return c(
                shape(q.astype(np.float64) * ((1.0 if s is None else s) * k)[:, None])
            )
        # the output channel is axis 0 of every shape here: a scale each
        sc = (s * k).astype(dt).reshape(-1, 1, 1, 1)
        if dt == np.float16 and (np.abs(sc[sc != 0]) < 6.2e-5).any():
            raise ValueError("%s: a scale below fp16's normal range" % name)
        return mb.constexpr_blockwise_shift_scale(data=shape(q), scale=sc)

    def rowsum(name, rows=None):
        """The row sums of matrix name as the program has it (its int8
        values times their scale), in float64"""
        m = w[name]
        return (m if rows is None else m[rows]).sum(axis=1)

    def lin(x, name, bias=None, rows=None, row_scale=None, op_name=None):
        kw = {"name": op_name} if op_name else {}
        return mb.conv(
            x=x,
            weight=weight(name, rows, row_scale),
            bias=None if bias is None else c(bias),
            **kw,
        )

    def sigmoid_mul(g, y):
        """y sigmoid(g): y / (1 + exp(-g)) in --act exp and mix, Core ML's
        sigmoid in native (tools/ane/CLIMB.md, 2026-10-31 and 2026-12-19:
        the Neural Engine's sigmoid is the less accurate)"""
        if act == "native":
            return mb.mul(x=y, y=mb.sigmoid(x=g))
        return mb.real_div(x=y, y=mb.add(x=mb.exp(x=mb.mul(x=g, y=dt(-1))), y=dt(1)))

    def swish_u(u, c1, exact):
        """u (sigmoid(u) - c1), the folded swish less its constant"""
        if exact:
            e = mb.add(x=mb.exp(x=mb.mul(x=u, y=dt(-1))), y=dt(1))
            return mb.sub(x=mb.real_div(x=u, y=e), y=mb.mul(x=u, y=dt(c1)))
        return mb.mul(x=u, y=mb.sub(x=mb.sigmoid(x=u), y=dt(c1)))

    ff_exact = act == "exp"
    other_exact = act in ("exp", "mix")

    def rms_norm(x, wv, eps_val, dim, name=None):
        """RMSNorm over channels of [1][C][1][T]"""
        kw = {"name": name} if name else {}
        wv = c(np.asarray(wv).reshape(1, -1, 1, 1))
        if rms == "direct":
            ms = mb.reduce_mean(x=mb.mul(x=x, y=x), axes=[1], keep_dims=True)
            e = dt(eps_val) if dt == np.float32 else np.float16(max(eps_val, 6.1035e-5))
            return mb.mul(x=mb.mul(x=x, y=mb.rsqrt(x=mb.add(x=ms, y=e))), y=wv, **kw)
        # maxmean (cohere_encoder.py): each frame divided by its largest
        # magnitude first, so that the squares neither overflow nor vanish
        mx = mb.maximum(
            x=mb.reduce_max(x=mb.abs(x=x), axes=[1], keep_dims=True),
            y=dt(1e-4) if dt == np.float16 else dt(1e-12),
        )
        xs = mb.real_div(x=x, y=mx)
        ms = mb.reduce_mean(x=mb.mul(x=xs, y=xs), axes=[1], keep_dims=True)
        if dt == np.float32:
            inv = mb.rsqrt(
                x=mb.add(x=ms, y=mb.real_div(x=dt(eps_val), y=mb.mul(x=mx, y=mx)))
            )
        else:
            inv = mb.rsqrt(x=mb.add(x=ms, y=np.float16(6.1035e-5)))
        return mb.mul(x=mb.mul(x=xs, y=inv), y=wv, **kw)

    def every_other(m, n):
        return mb.slice_by_index(
            x=m, begin=[0, 0, 0, 0], end=[1, 1, 1, n], stride=[1, 1, 1, 2]
        )

    def kernel3(wk, cin):
        """[O][9 cin] taps ((3 dt + df) cin + ic, core/gigaam.c's im2col) as
        [O][cin][3 freq][3 time] for the [F][T] layout"""
        return wk.reshape(-1, 3, 3, cin).transpose(0, 3, 2, 1)

    def rope_tables(Ts):
        freq = w["enc.rope"]
        ang = np.arange(Ts, dtype=np.float64)[None, :] * freq[:, None]  # [dk/2][Ts]
        return c(np.cos(ang)[None, None]), c(np.sin(ang)[None, None])

    def cond_slice(cond, off, n):
        return mb.slice_by_index(x=cond, begin=[0, off, 0, 0], end=[1, off + n, 1, 1])

    # ------------------------------------------------------------ frontend

    def frontend(mel, m0, m1):
        aR, bR, c1R, c0R = swish_fold(SWISH_R)
        x = mel
        for i, (name, cin, stride, pad, m) in enumerate(
            (
                ("fe.c1", 1, [1, 1], [1, 1, 2, 0], m0),
                ("fe.c2", p["fe_c1"], [2, 2], [0, 0, 1, 1], m1),
                ("fe.c3", p["fe_c2"], [2, 2], [0, 0, 1, 1], None),
            )
        ):
            x = mb.conv(
                x=x,
                weight=c(kernel3(w[name + ".w"], cin) * aR),
                bias=c(w[name + ".b"] * aR - bR),
                strides=stride,
                pad_type="custom",
                pad=pad,
            )
            x = mb.add(x=swish_u(x, c1R, other_exact), y=dt(c0R))
            if m is not None:
                x = mb.mul(x=x, y=m)
        C3 = p["fe_c3"]
        r = x
        y = mb.conv(
            x=x,
            weight=c(kernel3(w["fe.dw.w"], 1)),
            bias=c(w["fe.dw.b"]),
            pad_type="custom",
            pad=[1, 1, 2, 0],
            groups=C3,
        )
        aL, bL, c1L, c0L = swish_fold(SWISH_L)
        y = lin(y, "fe.pw1.w", w["fe.pw1.b"] * aL - bL, row_scale=aL)
        y = swish_u(y, c1L, other_exact)
        y = lin(y, "fe.pw2.w", w["fe.pw2.b"] + c0L * rowsum("fe.pw2.w"))
        x = mb.add(x=r, y=y)
        F3 = ((M - 1) // 2 - 1) // 2
        x = mb.reshape(x=x, shape=[1, C3 * F3, 1, T2])
        # fe.out's columns are f C3 + c ([T][F3][C3]); here c F3 + f
        perm = np.arange(F3 * C3).reshape(F3, C3).T.reshape(-1)
        wt = weight("fe.out.w", shape=lambda a: a[:, perm][:, :, None, None])
        return mb.conv(x=x, weight=wt, bias=c(w["fe.out.b"]))

    # --------------------------------------------------------------- layer

    def ff(x, q, which):
        aR, bR, c1R, c0R = swish_fold(SWISH_R)
        u = lin(x, q + which + ".up", w[q + which + ".up.b"] * aR - bR, row_scale=aR)
        h = swish_u(u, c1R, ff_exact)
        return mb.add(
            x=x,
            y=lin(
                h,
                q + which + ".dn",
                w[q + which + ".dn.b"] + c0R * rowsum(q + which + ".dn"),
            ),
        )

    def layer(x, bypass, g, Ds, H, K, Ts, m, kbias, tv_scale, rc, rs, res_scale, cond):
        q = "l%d." % g
        dk = p["q_dim"]
        lres = x
        x = ff(x, q, "ff1")

        # attention: q and k from RMSNorm(the layer's input), v and the
        # gates from x after ff1
        n = rms_norm(lres, w[q + "att.norm"], eps, Ds)
        heads = np.arange(Ds).reshape(H, dk)
        order = np.concatenate([heads[:, 0::2], heads[:, 1::2]], axis=1).reshape(-1)
        qk_rows = np.concatenate([order, Ds + order])
        qk_scale = np.concatenate([np.full(Ds, dk**-0.5), np.ones(Ds)])
        qk = lin(
            n,
            q + "att.qk",
            w[q + "att.qk.b"][qk_rows] * qk_scale,
            rows=qk_rows,
            row_scale=qk_scale,
        )
        Q, Kt = mb.split(x=qk, num_splits=2, axis=1)
        vg = lin(x, q + "att.vg", w[q + "att.vg.b"])
        v, gi, go = mb.split(x=vg, num_splits=3, axis=1)
        v = sigmoid_mul(gi, v)

        def rope(z):
            z = mb.reshape(x=z, shape=[1, H, dk, Ts])
            z1, z2 = mb.split(x=z, num_splits=2, axis=2)
            return mb.concat(
                values=[
                    mb.sub(x=mb.mul(x=z1, y=rc), y=mb.mul(x=z2, y=rs)),
                    mb.add(x=mb.mul(x=z1, y=rs), y=mb.mul(x=z2, y=rc)),
                ],
                axis=2,
            )

        sc = mb.matmul(x=rope(Q), y=rope(Kt), transpose_x=True)  # [1][H][Ts][Ts]
        pr = mb.softmax(x=mb.add(x=sc, y=kbias), axis=-1)
        o = mb.matmul(x=mb.reshape(x=v, shape=[1, H, dk, Ts]), y=pr, transpose_y=True)
        o = sigmoid_mul(go, mb.reshape(x=o, shape=[1, Ds, 1, Ts]))
        x = mb.add(x=x, y=lin(o, q + "att.o", w[q + "att.o.b"]))

        # the convolution module: the valid frames' mean, a depthwise
        # convolution over them, the gate, SwishR
        cg = lin(x, q + "conv.in", w[q + "conv.in.b"])
        xc, gate = mb.split(x=cg, num_splits=2, axis=1)
        xc = mb.mul(x=xc, y=m)
        mean = mb.mul(x=mb.reduce_mean(x=xc, axes=[3], keep_dims=True), y=tv_scale)
        mean = mb.mul(x=mean, y=c(w[q + "conv.wm"].reshape(1, Ds, 1, 1)))
        y = mb.conv(
            x=xc,
            weight=c(w[q + "conv.dw"][:, None, None, :]),
            bias=c(w[q + "conv.dw.b"]),
            pad_type="custom",
            pad=[0, 0, K // 2, K // 2],
            groups=Ds,
        )
        y = sigmoid_mul(gate, mb.add(x=y, y=mean))
        aR, bR, c1R, c0R = swish_fold(SWISH_R)
        u = mb.sub(x=mb.mul(x=y, y=dt(aR)), y=dt(bR))
        y = swish_u(u, c1R, other_exact)
        x = mb.add(
            x=x,
            y=lin(
                y, q + "conv.out", w[q + "conv.out.b"] + c0R * rowsum(q + "conv.out")
            ),
        )

        x = ff(x, q, "ff2")

        # RMSNorm(res + 0.25 (x - res)) = RMSNorm(3 res + x), eps x 16
        x = rms_norm(
            mb.add(x=mb.mul(x=lres, y=dt(3)), y=x), w[q + "norm"], 16 * eps, Ds
        )
        if g in film_off:
            o0 = film_off[g]
            gamma, beta = cond_slice(cond, o0, Ds), cond_slice(cond, o0 + Ds, Ds)
            x = mb.add(x=mb.add(x=x, y=mb.mul(x=x, y=gamma)), y=beta)
        bypass = mb.add(x=bypass, y=mb.mul(x=x, y=dt(res_scale)))
        return x, bypass

    # --------------------------------------------------------------- stack

    def stack(x, s, masks, cond):
        ds, Ds, H, K = (p["s%d.%s" % (s, k)] for k in ("ds", "dim", "heads", "kernel"))
        Ts = T2 // ds
        m = masks[ds]
        kbias = mb.mul(x=mb.sub(x=m, y=dt(1)), y=dt(10000))
        # the mean over the valid frames as the mean over all Ts times
        # Ts / Tv: a sum over 768 frames reaches 8,929 on LibriSpeech's
        # 2961-960-0000 (float64), where fp16's steps are 8
        tv_scale = mb.real_div(x=dt(Ts), y=mb.reduce_sum(x=m, axes=[3], keep_dims=True))
        rc, rs = rope_tables(Ts)
        r = w["s%d.res_scale" % s]
        if ds == 1:
            sres = x
            h = lin(x, "s%d.proj" % s)
        elif ds == 2:
            x = mb.mul(x=x, y=masks[1])
            sres = x
            # [T][2D] frame pairs: proj's column j D + d takes frame 2t + j
            wt = weight(
                "s%d.proj" % s,
                shape=lambda a: a.reshape(a.shape[0], 2, D).transpose(0, 2, 1)[
                    :, :, None, :
                ],
            )
            h = mb.conv(x=x, weight=wt, strides=[1, 2])
        else:
            raise ValueError("stack %d: ds %d" % (s, ds))
        bypass = mb.mul(x=h, y=dt(r[0]))
        x = mb.mul(x=h, y=dt(w["s%d.in_scale" % s][0]))
        f = sum(p["s%d.layers" % k] for k in range(s))
        for j in range(n_layers):
            x, bypass = layer(
                x,
                bypass,
                f + j,
                Ds,
                H,
                K,
                Ts,
                m,
                kbias,
                tv_scale,
                rc,
                rs,
                r[j + 1],
                cond,
            )
        y = lin(bypass, "s%d.proj_t" % s)
        if ds == 2:
            # proj_t's row j D + d is frame 2t + j's channel d: [1][2D][1][Ts]
            # to [1][D][T2]. (A transposed convolution of kernel 2, stride 2
            # is the same and ran on the CPU: tools/ane/CLIMB.md.)
            y = mb.reshape(x=y, shape=[1, 2, D, Ts])
            y = mb.transpose(x=y, perm=[0, 2, 3, 1])  # [1][D][Ts][2]
            y = mb.reshape(x=y, shape=[1, D, 1, T2])
        return mb.add(x=sres, y=y)

    def tail(x, cond):
        """the output RmsNorm (a scalar weight) and the language late fusion"""
        scale, e = w["enc.out_norm"]
        ms = mb.reduce_mean(x=mb.mul(x=x, y=x), axes=[1], keep_dims=True)
        x = mb.mul(x=x, y=mb.mul(x=mb.rsqrt(x=mb.add(x=ms, y=dt(e * e))), y=dt(scale)))
        FH = p.get("fusion_hidden", 0)
        if not FH:
            return mb.identity(x=x, name="enc")
        if fusion_off is not None:
            h = mb.add(x=lin(x, "fusion.w0_x"), y=cond_slice(cond, fusion_off, FH))
        else:
            h = lin(x, "fusion.w0_x", w["fusion.b0"])
        h = mb.relu(x=h)
        return mb.add(x=x, y=lin(h, "fusion.w1", w["fusion.b1"]), name="enc")

    def body(x, mask, cond):
        masks = {}
        m1 = every_other(mask, T)
        m2 = every_other(m1, T1)
        masks[1] = m2  # 40 ms frames
        masks[2] = every_other(m2, T2)  # 80 ms frames
        if part == 0:
            x = frontend(x, mask, m1)
        x = stack(x, part, masks, cond)
        if last:
            return tail(x, cond)
        return mb.identity(x=x, name="y")

    first_in = (
        mb.TensorSpec(shape=(1, 1, M, T), dtype=mtype)
        if part == 0
        else mb.TensorSpec(shape=(1, D, 1, T2), dtype=mtype)
    )
    specs = [first_in, mb.TensorSpec(shape=(1, 1, 1, T), dtype=mtype)]
    uses_cond = n_cond and (
        any(first <= g < first + n_layers for g in film_off)
        or (last and fusion_off is not None)
    )
    if uses_cond:
        specs.append(mb.TensorSpec(shape=(1, n_cond, 1, 1), dtype=mtype))

    if part == 0 and uses_cond:

        @mb.program(input_specs=specs, opset_version=ct.target.iOS18)
        def prog(mel, mask, cond):
            return body(mel, mask, cond)
    elif part == 0:

        @mb.program(input_specs=specs, opset_version=ct.target.iOS18)
        def prog(mel, mask):
            return body(mel, mask, None)
    elif uses_cond:

        @mb.program(input_specs=specs, opset_version=ct.target.iOS18)
        def prog(x, mask, cond):
            return body(x, mask, cond)
    else:

        @mb.program(input_specs=specs, opset_version=ct.target.iOS18)
        def prog(x, mask):
            return body(x, mask, None)

    return prog


def convert(prog, f32):
    return ct.convert(
        prog,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT32 if f32 else ct.precision.FLOAT16,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkf", help="GigaAM .pkf file (full, not slim)")
    ap.add_argument(
        "out", help="destination .mlmodelc directory (or .mlpackage with --package)"
    )
    ap.add_argument(
        "--frames",
        type=int,
        default=3072,
        help="feature frames (multiple of 512, default 3072 = 30.72 s)",
    )
    ap.add_argument(
        "--act",
        choices=("exp", "mix", "native"),
        default="exp",
        help="sigmoids: exp form everywhere (exp), exp form in the gates, the "
        "convolution module and the frontend and Core ML's in the "
        "feed-forwards (mix), or Core ML's everywhere (native)",
    )
    ap.add_argument(
        "--rms",
        choices=("direct", "maxmean"),
        default="direct",
        help="RMSNorm: direct, or each frame divided by its largest magnitude first",
    )
    ap.add_argument("--fp16", action="store_true", help="every matrix fp16, not int8")
    ap.add_argument(
        "--f32", action="store_true", help="float32 weights and ops (CPU checking)"
    )
    ap.add_argument(
        "--layers", type=int, default=None, help="at most N layers a stack (timing)"
    )
    ap.add_argument(
        "--parts", default=None, help="build only these stacks, e.g. 0 or 0,1"
    )
    ap.add_argument(
        "--package",
        action="store_true",
        help="write one .mlpackage a part (OUT_p0.mlpackage ...) and no .mlmodelc",
    )
    args = ap.parse_args()

    w = LazyWeights(args.pkf)
    p = w.p
    dt = np.float32 if args.f32 else np.float16
    T = args.frames
    nparts = p["n_stacks"]
    parts = (
        [int(k) for k in args.parts.split(",")] if args.parts else list(range(nparts))
    )
    source = {k: w.f.meta[k] for k in ("source_sha256", "source_file") if k in w.f.meta}
    _, _, n_cond = cond_layout(p)

    def make(k):
        prog = build(
            w,
            T,
            dt,
            k,
            act=args.act,
            rms=args.rms,
            fp16_weights=args.fp16,
            layers=args.layers,
        )
        m = convert(prog, args.f32)
        del prog
        gc.collect()
        return m

    if args.package:
        base = (
            args.out[: -len(".mlpackage")]
            if args.out.endswith(".mlpackage")
            else args.out
        )
        for k in parts:
            m = make(k)
            m.save("%s_p%d.mlpackage" % (base, k))
            print("part %d: %s_p%d.mlpackage" % (k, base, k), flush=True)
        return

    if not args.out.endswith(".mlmodelc"):
        sys.exit("out must end in .mlmodelc")
    out_dir = os.path.dirname(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        d = ct.utils.MultiFunctionDescriptor()
        name = None
        for k in parts:
            m = make(k)
            name = "f%dp%d" % (T, k)
            path = os.path.join(tmp, name + ".mlpackage")
            m.save(path)
            del m
            gc.collect()
            d.add_function(path, src_function_name="main", target_function_name=name)
            s = "s%d" % k
            print(
                "%s: %.2f s, stack %d (%d layers at %d ms)%s"
                % (
                    name,
                    T / 100.0,
                    k,
                    p[s + ".layers"]
                    if args.layers is None
                    else min(args.layers, p[s + ".layers"]),
                    40 * p[s + ".ds"],
                    ", the frontend"
                    if k == 0
                    else ", the output norm and fusion"
                    if k == nparts - 1
                    else "",
                ),
                flush=True,
            )
        d.default_function_name = name
        pkg = os.path.join(
            tmp, os.path.basename(args.out)[: -len(".mlmodelc")] + ".mlpackage"
        )
        ct.utils.save_multifunction(d, pkg)
        spec_path = os.path.join(pkg, "Data", "com.apple.CoreML", "model.mlmodel")
        spec = ct.proto.Model_pb2.Model()
        with open(spec_path, "rb") as f:
            spec.ParseFromString(f.read())
        spec.description.metadata.userDefined.update(source)
        spec.description.metadata.userDefined["cond"] = str(n_cond)
        with open(spec_path, "wb") as f:
            f.write(spec.SerializeToString())
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", pkg, out_dir],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    print("%d functions in %s" % (len(parts), args.out))


if __name__ == "__main__":
    main()
