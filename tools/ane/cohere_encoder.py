"""Cohere Transcribe 2's encoder as a Core ML program, for Apple's Neural Engine.

  cohere_encoder.py MODEL.pkf OUT.mlmodelc [--frames 3072] [--parts 2]
                    [--scale 4] [--ff-scale 16] [--qk-scale 32]
                    [--fp16] [--f32] [--silu-mode mix|exp|native]
                    [--rms-mode maxsum|maxmean|direct] [--fuse-qkv] [--fuse-ff]

The arithmetic is core/cohere_encoder.c's encode, on a Cohere .pkf's tensors
(BatchNorm and the feed-forwards' 0.5 already folded in, in float64 when the
.pkf was converted), written as a Core ML MLProgram in the Neural Engine's
layout: activations [1][C][1][T], channels then time, so that every matrix is
a 1x1 convolution and each RMS norm reduces over channels.

Four differences from Parakeet's encoder (tools/ane/encoder.py):
  - SiLU after each subsampling stage (where Parakeet has ReLU);
  - RMSNorm instead of LayerNorm, with rms_eps = 2.44e-10 and massive
    residual-stream outlier activations (|x| up to 733 in nano and 6428 in 2B,
    while quiet frames have rms ~0.15, a 42,000x dynamic range);
  - SwiGLU feed-forward (down(silu(gate(x)) * up(x)), where silu(g)*u reaches
    2501 in nano and 17033 in 2B);
  - QK-Norm (RMSNorm per head over dk, with pre-norm Q/K rms down to 1.7e-4)
    and RoPE (rotary positions on Q and K) in place of relative positions.

And two alignment taps (core/cohere_align.c): the un-normed residual stream
after align_ctc_layer ("hc", layer 8) and align_boundary_layer ("hb", layer
18 in nano, layer 24 in 2B) are emitted alongside "x"/"enc" by the parts that
contain those layers.

Scaling for fp16 (exact powers of two, zero extra ops):
  - residual stream carried divided by --scale (4 for nano, 8 for 2B) so
    outliers stay well below 65504 while quiet frames stay above fp16 normal;
    "hc" and "hb" are multiplied back by --scale on output;
  - SwiGLU up projection divided by --ff-scale (16) and down weights
    multiplied by --ff-scale so silu(g)*u never overflows fp16;
  - Q and K projections multiplied by --qk-scale (32) before QK-Norm so
    small pre-norm Q/K vectors stay well above fp16 subnormals;
  - RMSNorm pre-scales each frame/head by max(|x|) (maxsum / maxmean) so
    squaring never overflows on outlier frames and never underflows on quiet
    ones, even with rms_eps = 2.44e-10.
"""

import argparse
import gc
import math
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


def sub_lengths(T):
    """Frames after each of the subsampling's three stride-2 stages."""
    out = []
    for _ in range(3):
        T = (T - 1) // 2 + 1
        out.append(T)
    return out


class LazyWeights:
    """De-quantize .pkf encoder tensors on demand so 2B conversion stays under
    ~3 GB RAM instead of materializing 16 GB of float64 weights at once."""

    def __init__(self, f, a):
        self.f = f
        self.a = a

    def __getitem__(self, name):
        arr = self.f.tensor(name).astype(np.float64)
        if name == "sub.out.w":
            # In .pkf, sub.out.w columns are f*C + c ([D, F3, C]).
            # In Core ML [1, C, F3, T3] -> [1, C*F3, 1, T3], columns are c*F3 + f.
            C, D, F3 = self.a["sub_channels"], self.a["d_model"], self.a["n_mels"] // 8
            arr = arr.reshape(D, F3, C).transpose(0, 2, 1).reshape(D, C * F3)
        return arr


def load_pkf(path):
    """Open a Cohere .pkf lazily and return (weights, params, source_meta)."""
    f = pkf.File(path)
    if f.arch != "cohere-asr":
        raise ValueError("%s: architecture is %r, not 'cohere-asr'" % (path, f.arch))
    if f.params.get("encoder_coreml"):
        raise ValueError("%s: slim model has no encoder weights" % path)
    a = dict(f.params)
    source = {}
    for k in ("source_sha256", "source_file"):
        if k in f.meta:
            source[k] = f.meta[k]
    return LazyWeights(f, a), a, source


def build(
    w,
    a,
    T,
    dt,
    scale,
    ff_scale,
    qk_scale,
    lo=0,
    hi=None,
    silu_mode="mix",
    rms_mode="maxmean",
    fuse_qkv=False,
    fuse_ff=False,
    fold_att_scale=False,
):
    """Core ML MIL program for layers [lo, hi) of Cohere's encoder at fixed
    feature length T (multiple of 512 recommended, e.g. 3072 -> T3 = 384).

    Part 0 (lo == 0) takes mel [1, 1, n_mels, T] and mask [1, 1, 1, T];
    later parts take x [1, D, 1, T3] and mask [1, 1, 1, T].
    Returns (main_out, [hc], [hb]) where main_out is "enc" (if hi == n_layers)
    or "y" (otherwise), plus "hc" if align_ctc_layer is in [lo, hi) and "hb"
    if align_boundary_layer is in [lo, hi)."""
    L = a["n_layers"]
    hi = L if hi is None else hi
    D, H, C, K, M = (
        a["d_model"],
        a["n_heads"],
        a["sub_channels"],
        a["conv_kernel"],
        a["n_mels"],
    )
    dk = D // H
    T1, T2, T3 = sub_lengths(T)
    s = 1.0 / scale
    mtype = types.fp16 if dt == np.float16 else types.fp32
    has_align = "align_ctc_layer" in a and "align_boundary_layer" in a
    ctc_layer = a.get("align_ctc_layer", -1) if has_align else -1
    bnd_layer = a.get("align_boundary_layer", -1) if has_align else -1

    def c(x):
        arr = np.asarray(x, np.float64).astype(dt)
        if not np.isfinite(arr).all():
            raise ValueError("non-finite constant after casting to %s" % dt)
        return arr

    def lin(x, W, name, bias=None):
        """W [out][in] applied to x [1][in][1][T]: a 1x1 convolution."""
        return mb.conv(
            x=x,
            weight=c(W[:, :, None, None]),
            bias=None if bias is None else c(bias),
            name=name,
        )

    def sigmoid_div(x, y):
        """y * sigmoid(x) as y / (1 + exp(-x)): more accurate on ANE than
        mb.sigmoid/mb.silu approximations (tools/ane/CLIMB.md, 2026-10-31)."""
        return mb.real_div(x=y, y=mb.add(x=mb.exp(x=mb.mul(x=x, y=dt(-1))), y=dt(1)))

    def silu_op(x, exact=False):
        if exact:
            return sigmoid_div(x, x)
        return mb.silu(x=x)

    def rms_norm(x, weight_arr, axis, dim, eps_val, name=None):
        """RMSNorm along `axis` (size `dim`), immune to fp16 overflow and
        underflow when rms_mode is 'maxmean' or 'maxsum'."""
        if rms_mode == "direct":
            sq = mb.mul(x=x, y=x)
            ms = mb.reduce_mean(x=sq, axes=[axis], keep_dims=True)
            eps_c = (
                dt(eps_val) if dt == np.float32 else np.float16(max(eps_val, 6.1035e-5))
            )
            inv = mb.rsqrt(x=mb.add(x=ms, y=eps_c))
            kw = {"name": name} if name else {}
            return mb.mul(x=mb.mul(x=x, y=inv), y=c(weight_arr), **kw)

        # Pre-scale each frame/head by m = max(max(|x|), floor) so xs in [-1, 1].
        # For any non-zero vector, max(|xs|) == 1, so:
        #   - sum(xs^2) in [1, dim]       (never overflows, never subnormal)
        #   - mean(xs^2) in [1/dim, 1]    (for dim <= 1280, >= 7.8e-4 >> 6.1e-5)
        floor = dt(1e-12) if dt == np.float32 else np.float16(1e-4)
        ax = mb.abs(x=x)
        mx = mb.reduce_max(x=ax, axes=[axis], keep_dims=True)
        m = mb.maximum(x=mx, y=floor)
        xs = mb.real_div(x=x, y=m)
        sq = mb.mul(x=xs, y=xs)
        kw = {"name": name} if name else {}
        if rms_mode == "maxsum":
            # s2 in [1, dim]; rsqrt(s2) * sqrt(dim) folded into weight if safe,
            # or multiplied by sqrt(dim) before weight.
            s2 = mb.reduce_sum(x=sq, axes=[axis], keep_dims=True)
            if dt == np.float32:
                eps_s = mb.real_div(x=dt(eps_val * dim), y=mb.mul(x=m, y=m))
                inv = mb.rsqrt(x=mb.add(x=s2, y=eps_s))
            else:
                inv = mb.rsqrt(x=mb.add(x=s2, y=np.float16(1e-4)))
            xn = mb.mul(x=xs, y=mb.mul(x=inv, y=dt(math.sqrt(dim))))
            return mb.mul(x=xn, y=c(weight_arr), **kw)
        else:
            # maxmean: ms in [1/dim, 1]
            ms = mb.reduce_mean(x=sq, axes=[axis], keep_dims=True)
            if dt == np.float32:
                eps_s = mb.real_div(x=dt(eps_val), y=mb.mul(x=m, y=m))
                inv = mb.rsqrt(x=mb.add(x=ms, y=eps_s))
            else:
                # For real frames ms >= 1/1280 = 7.8e-4; floor 6.1e-5 only
                # protects exact-zero padded frames from 0/0.
                inv = mb.rsqrt(x=mb.add(x=ms, y=np.float16(6.1035e-5)))
            xn = mb.mul(x=xs, y=inv)
            return mb.mul(x=xn, y=c(weight_arr), **kw)

    def kernel3(wk):
        """[O][9] taps (3 * dt + df) -> [O][1][3 freq][3 time] for [F][T] layout."""
        return c(wk.reshape(-1, 3, 3).transpose(0, 2, 1)[:, None])

    def every_other(m, n):
        return mb.slice_by_index(
            x=m, begin=[0, 0, 0, 0], end=[1, 1, 1, n], stride=[1, 1, 1, 2]
        )

    def masks(mask):
        m1 = every_other(mask, T)
        m2 = every_other(m1, T1)
        m3 = every_other(m2, T2)
        return m1, m2, m3, mb.mul(x=mb.sub(x=m3, y=dt(1)), y=dt(10000))

    # RoPE cosine and sine tables: [1, 1, dk/2, T3]
    rope_freq = w["enc.rope"].astype(np.float64)
    ang = rope_freq[:, None] * np.arange(T3, dtype=np.float64)[None, :]  # [dk/2, T3]
    rc_const = c(np.cos(ang)[None, None, :, :])
    rs_const = c(np.sin(ang)[None, None, :, :])

    def apply_rope(z):
        # z: [1, H, dk, T3]
        z1, z2 = mb.split(x=z, num_splits=2, axis=2)
        o1 = mb.sub(x=mb.mul(x=z1, y=rc_const), y=mb.mul(x=z2, y=rs_const))
        o2 = mb.add(x=mb.mul(x=z2, y=rc_const), y=mb.mul(x=z1, y=rs_const))
        return mb.concat(values=[o1, o2], axis=2)

    sub_exact = silu_mode == "exp"
    ff_exact = silu_mode == "exp"
    conv_exact = silu_mode in ("mix", "exp")

    def subsample(mel, mask, m1, m2):
        x = mb.mul(x=mel, y=mask)
        x = mb.conv(
            x=x,
            weight=kernel3(w["sub.conv0.w"]),
            bias=c(w["sub.conv0.b"]),
            strides=[2, 2],
            pad_type="custom",
            pad=[1, 1, 1, 1],
        )
        x = mb.mul(x=silu_op(x, exact=sub_exact), y=m1)
        x = mb.conv(
            x=x,
            weight=kernel3(w["sub.dw1.w"]),
            bias=c(w["sub.dw1.b"]),
            strides=[2, 2],
            pad_type="custom",
            pad=[1, 1, 1, 1],
            groups=C,
        )
        x = mb.conv(
            x=x,
            weight=c(w["sub.pw1.w"][:, :, None, None]),
            bias=c(w["sub.pw1.b"]),
            name="sub_pw1",
        )
        x = mb.mul(x=silu_op(x, exact=sub_exact), y=m2)
        x = mb.conv(
            x=x,
            weight=kernel3(w["sub.dw2.w"]),
            bias=c(w["sub.dw2.b"]),
            strides=[2, 2],
            pad_type="custom",
            pad=[1, 1, 1, 1],
            groups=C,
        )
        x = mb.conv(
            x=x,
            weight=c(w["sub.pw2.w"][:, :, None, None]),
            bias=c(w["sub.pw2.b"]),
            name="sub_pw2",
        )
        x = silu_op(x, exact=sub_exact)
        F3 = M // 8
        x = mb.reshape(x=x, shape=[1, C * F3, 1, T3])
        x = lin(x, w["sub.out.w"] * s, "sub_out", w["sub.out.b"] * s)
        return x

    def ff_block(x, p):
        xn = rms_norm(x, w[p + ".norm"].reshape(1, D, 1, 1), 1, D, a["rms_eps"])
        if fuse_ff:
            Wgu = np.concatenate([w[p + ".gate"], w[p + ".up"] / ff_scale], axis=0)
            bgu = np.concatenate([w[p + ".gate.b"], w[p + ".up.b"] / ff_scale], axis=0)
            gu = lin(xn, Wgu, p.replace(".", "_") + "_gu", bgu)
            g, u = mb.split(x=gu, num_splits=2, axis=1)
        else:
            g = lin(xn, w[p + ".gate"], p.replace(".", "_") + "_gate", w[p + ".gate.b"])
            u = lin(
                xn,
                w[p + ".up"] / ff_scale,
                p.replace(".", "_") + "_up",
                w[p + ".up.b"] / ff_scale,
            )
        h = mb.mul(x=silu_op(g, exact=ff_exact), y=u)
        h = lin(
            h,
            w[p + ".down"] * (ff_scale * s),
            p.replace(".", "_") + "_down",
            w[p + ".down.b"] * s,
        )
        return mb.add(x=x, y=h)

    def layer(x, i, m3, kbias):
        q = "l%d." % i
        # 1. Feed-forward 1 (SwiGLU, 0.5 already folded into down)
        x = ff_block(x, q + "ff1")

        # 2. Multi-head self-attention with QK-Norm and RoPE
        xn = rms_norm(x, w[q + "att.norm"].reshape(1, D, 1, 1), 1, D, a["rms_eps"])
        if fuse_qkv:
            Wqkv = np.concatenate(
                [w[q + "att.q"] * qk_scale, w[q + "att.k"] * qk_scale, w[q + "att.v"]],
                axis=0,
            )
            qkv = lin(xn, Wqkv, q + "qkv")
            Q, K_, V = mb.split(x=qkv, num_splits=3, axis=1)
        else:
            Q = lin(xn, w[q + "att.q"] * qk_scale, q + "q")
            K_ = lin(xn, w[q + "att.k"] * qk_scale, q + "k")
            V = lin(xn, w[q + "att.v"], q + "v")
        Q = mb.reshape(x=Q, shape=[1, H, dk, T3])
        K_ = mb.reshape(x=K_, shape=[1, H, dk, T3])
        V = mb.reshape(x=V, shape=[1, H, dk, T3])
        q_scale_fold = 1.0 / (dk**0.25) if fold_att_scale else 1.0
        Q = rms_norm(
            Q,
            (w[q + "att.qn"] * q_scale_fold).reshape(1, 1, dk, 1),
            2,
            dk,
            a["rms_eps"] * qk_scale * qk_scale,
        )
        K_ = rms_norm(
            K_,
            (w[q + "att.kn"] * q_scale_fold).reshape(1, 1, dk, 1),
            2,
            dk,
            a["rms_eps"] * qk_scale * qk_scale,
        )
        Q = apply_rope(Q)
        K_ = apply_rope(K_)
        sc = mb.matmul(x=Q, y=K_, transpose_x=True)  # [1, H, T3, T3]
        if not fold_att_scale:
            sc = mb.mul(x=sc, y=dt(1.0 / math.sqrt(dk)))
        sc = mb.add(x=sc, y=kbias)
        pr = mb.softmax(x=sc, axis=-1)
        o = mb.matmul(x=V, y=pr, transpose_y=True)  # [1, H, dk, T3]
        o = lin(
            mb.reshape(x=o, shape=[1, D, 1, T3]),
            w[q + "att.o"] * s,
            q + "o",
            w[q + "att.o.b"] * s,
        )
        x = mb.add(x=x, y=o)

        # 3. Convolution module (GLU, depthwise conv with folded BN, SiLU)
        xn = rms_norm(x, w[q + "conv.norm"].reshape(1, D, 1, 1), 1, D, a["rms_eps"])
        h = lin(xn, w[q + "conv.pw1"], q + "pw1", w[q + "conv.pw1.b"])
        ha, hb = mb.split(x=h, num_splits=2, axis=1)
        g_glu = sigmoid_div(hb, ha) if conv_exact else mb.mul(x=ha, y=mb.sigmoid(x=hb))
        h = mb.mul(x=g_glu, y=m3)
        h = mb.conv(
            x=h,
            weight=c(w[q + "conv.dw"][:, None, None, :]),
            bias=c(w[q + "conv.dw.b"]),
            pad_type="custom",
            pad=[0, 0, K // 2, K // 2],
            groups=D,
        )
        h = lin(
            silu_op(h, exact=conv_exact),
            w[q + "conv.pw2"] * s,
            q + "pw2",
            w[q + "conv.pw2.b"] * s,
        )
        x = mb.add(x=x, y=h)

        # 4. Feed-forward 2
        x = ff_block(x, q + "ff2")
        return x

    def body(x, mask):
        m1, m2, m3, kbias = masks(mask)
        if lo == 0:
            x = subsample(x, mask, m1, m2)
        hc_out = None
        hb_out = None
        for i in range(lo, hi):
            x = layer(x, i, m3, kbias)
            if i == ctc_layer:
                hc_out = (
                    mb.mul(x=x, y=dt(scale), name="hc")
                    if scale != 1.0
                    else mb.identity(x=x, name="hc")
                )
            if i == bnd_layer:
                hb_out = (
                    mb.mul(x=x, y=dt(scale), name="hb")
                    if scale != 1.0
                    else mb.identity(x=x, name="hb")
                )
        if hi == L:
            main_out = rms_norm(
                x, w["enc.norm"].reshape(1, D, 1, 1), 1, D, a["rms_eps"], name="enc"
            )
        else:
            main_out = mb.identity(x=x, name="y")
        outs = [main_out]
        if hc_out is not None:
            outs.append(hc_out)
        if hb_out is not None:
            outs.append(hb_out)
        return tuple(outs) if len(outs) > 1 else outs[0]

    if lo == 0:

        @mb.program(
            input_specs=[
                mb.TensorSpec(shape=(1, 1, M, T), dtype=mtype),
                mb.TensorSpec(shape=(1, 1, 1, T), dtype=mtype),
            ],
            opset_version=ct.target.iOS18,
        )
        def prog(mel, mask):
            return body(mel, mask)

        return prog

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, D, 1, T3), dtype=mtype),
            mb.TensorSpec(shape=(1, 1, 1, T), dtype=mtype),
        ],
        opset_version=ct.target.iOS18,
    )
    def prog(x, mask):
        return body(x, mask)

    return prog


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkf", help="Cohere Transcribe 2 .pkf file (full, not slim)")
    ap.add_argument("out", help="destination .mlmodelc directory")
    ap.add_argument(
        "--frames",
        type=int,
        default=3072,
        help="feature frames (multiple of 512, default 3072 = 30.72 s)",
    )
    ap.add_argument(
        "--parts",
        type=int,
        default=0,
        help="encoder parts (0: 2 for <=24 layers, 4 for >24 layers)",
    )
    ap.add_argument(
        "--scale",
        type=float,
        default=0.0,
        help="residual stream divisor (0: 4 for <=24 layers, 8 for >24 layers)",
    )
    ap.add_argument(
        "--ff-scale",
        type=float,
        default=16.0,
        help="SwiGLU up divisor / down multiplier (default 16)",
    )
    ap.add_argument(
        "--qk-scale",
        type=float,
        default=32.0,
        help="pre-QK-Norm multiplier for Q and K projections (default 32)",
    )
    ap.add_argument(
        "--fp16",
        action="store_true",
        help="keep weights fp16 instead of per-channel int8",
    )
    ap.add_argument(
        "--f32",
        action="store_true",
        help="float32 compute and weights (CPU verification)",
    )
    ap.add_argument(
        "--silu-mode",
        choices=("mix", "exp", "native"),
        default="mix",
        help="SiLU/sigmoid op: mix (exact exp in conv, native elsewhere), exp (all), native (all)",
    )
    ap.add_argument(
        "--rms-mode",
        choices=("maxmean", "maxsum", "direct"),
        default="maxmean",
        help="RMSNorm implementation",
    )
    ap.add_argument(
        "--fuse-qkv",
        action="store_true",
        help="fuse Q, K, V projections into one 1x1 conv",
    )
    ap.add_argument(
        "--fuse-ff",
        action="store_true",
        help="fuse SwiGLU gate and up projections into one 1x1 conv",
    )
    ap.add_argument(
        "--fold-att-scale",
        action="store_true",
        help="fold 1/sqrt(dk) into Q and K RMSNorm weights",
    )
    args = ap.parse_args()
    if not args.out.endswith(".mlmodelc"):
        sys.exit("out must end in .mlmodelc")

    w, a, source = load_pkf(args.pkf)
    L = a["n_layers"]
    nparts = args.parts if args.parts > 0 else (2 if L <= 24 else 4)
    scale = args.scale if args.scale > 0 else (4.0 if L <= 24 else 8.0)
    dt = np.float32 if args.f32 else np.float16
    T = args.frames

    with tempfile.TemporaryDirectory() as tmp:
        d = ct.utils.MultiFunctionDescriptor()
        for k in range(nparts):
            lo = k * L // nparts
            hi = (k + 1) * L // nparts
            prog = build(
                w,
                a,
                T,
                dt,
                scale,
                args.ff_scale,
                args.qk_scale,
                lo=lo,
                hi=hi,
                silu_mode=args.silu_mode,
                rms_mode=args.rms_mode,
                fuse_qkv=args.fuse_qkv,
                fuse_ff=args.fuse_ff,
                fold_att_scale=args.fold_att_scale,
            )
            m = ct.convert(
                prog,
                convert_to="mlprogram",
                minimum_deployment_target=ct.target.iOS18,
                compute_precision=(
                    ct.precision.FLOAT32 if args.f32 else ct.precision.FLOAT16
                ),
            )
            if not (args.fp16 or args.f32):
                q8 = ct.optimize.coreml.OpLinearQuantizerConfig(
                    mode="linear_symmetric",
                    dtype="int8",
                    granularity="per_channel",
                    weight_threshold=16384,
                )
                m = ct.optimize.coreml.linear_quantize_weights(
                    m,
                    config=ct.optimize.coreml.OptimizationConfig(
                        op_type_configs={"conv": q8}
                    ),
                )
            name = "f%d" % T if nparts == 1 else "f%dp%d" % (T, k)
            p = os.path.join(tmp, name + ".mlpackage")
            m.save(p)
            del prog, m
            gc.collect()
            d.add_function(p, src_function_name="main", target_function_name=name)
            taps = []
            if lo <= a.get("align_ctc_layer", -1) < hi:
                taps.append("hc@l%d" % a["align_ctc_layer"])
            if lo <= a.get("align_boundary_layer", -1) < hi:
                taps.append("hb@l%d" % a["align_boundary_layer"])
            print(
                "%s: %.2f s, layers %d..%d%s"
                % (
                    name,
                    T / 100.0,
                    lo,
                    hi - 1,
                    (" (" + ", ".join(taps) + ")") if taps else "",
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
        with open(spec_path, "wb") as f:
            f.write(spec.SerializeToString())
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        subprocess.run(
            ["xcrun", "coremlcompiler", "compile", pkg, out_dir],
            check=True,
            stdout=subprocess.DEVNULL,
        )
    print("%d functions in %s" % (nparts, args.out))


if __name__ == "__main__":
    main()
