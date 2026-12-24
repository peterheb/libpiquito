"""piquito-tools convert | cohere | gigaam | haas | qwen | qwen-tiny | tiny | info | slim | ref | diar"""

import argparse
import sys

import numpy as np

from . import __version__


def read_wav(path):
    """Mono float64 at 16 kHz (wavio.py)."""
    from . import wavio

    a, rate = wavio.read(path)
    if rate != 16000:
        sys.exit("%s: %d Hz; the reference reads 16000 only" % (path, rate))
    return a


def pkf_weights(path):
    """A .pkf's model as the reference takes it: canonical names, float64,
    q8 matrices dequantized, and NeMo's layouts restored."""
    from . import pkf

    f = pkf.File(path)
    a = dict(f.params)
    a["durations"] = [f.params["dur%d" % i] for i in range(f.params["n_durations"])]
    w = {}
    for name in f.descs:
        if (
            name.endswith(".scale")
            or name.startswith("vad.")
            or name.startswith("mel.fft")
        ):
            continue
        w[name] = f.tensor(name).astype(np.float64)
    C, D, F = a["sub_channels"], a["d_model"], a["n_mels"] // 8
    w["sub.out.w"] = (
        w["sub.out.w"].reshape(D, F, C).transpose(0, 2, 1).reshape(D, C * F)
    )
    n_out = a["vocab"] + 1 + a["n_durations"]
    w["joint.out.w"], w["joint.out.b"] = (
        w["joint.out.w"][:n_out],
        w["joint.out.b"][:n_out],
    )
    return w, a, f


def main(argv=None):
    ap = argparse.ArgumentParser(prog="piquito-tools")
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser(
        "convert",
        help="model.nemo silero_vad.onnx -> .pkf (a recognizer), "
        "Nemotron-3-Diarization.nemo -> .pkf (the diarizer), or a ReDimNet2 "
        "b4-vox2-lm.pt -> .pkf (the speaker embedder)",
    )
    c.add_argument("files", nargs="+", metavar="FILE")
    c.add_argument(
        "--nemo-base",
        help="a transformers model.safetensors' base .nemo, for what transformers drops",
    )
    c.add_argument(
        "--repo", help="a transformers checkpoint's HuggingFace repo, owner/name"
    )
    c.add_argument(
        "--precision",
        choices=("q8", "f32"),
        default="q8",
        help="a ReDimNet2 checkpoint's kernels as int8 (q8) or float32",
    )
    c.add_argument(
        "--expected-sha256",
        metavar="HEX",
        help="a ReDimNet2 checkpoint outside the v1.0.0 release, by its digest",
    )
    co = sub.add_parser(
        "cohere",
        help="a Cohere Transcribe 2 repository and silero_vad.onnx -> .pkf (docs/COHERE.md)",
    )
    co.add_argument("src", help="the HuggingFace repository's directory")
    co.add_argument("vad", help="silero_vad.onnx")
    co.add_argument("dst")
    co.add_argument(
        "--f32",
        default="",
        metavar="CLASSES",
        help="classes of matrices kept float32, with 2: in two int8 planes, or with 8: "
        "in int8 (all are but align, kept bfloat16): "
        "sub,ff,att,atto,conv,bridge,self,cross,mlp,head,embed,align",
    )
    ga = sub.add_parser(
        "gigaam",
        help="GigaAM Multilingual v2 repository and silero_vad.onnx -> .pkf (docs/GIGAAM.md)",
    )
    ga.add_argument("src", help="the HuggingFace repository's directory")
    ga.add_argument("vad", help="silero_vad.onnx")
    ga.add_argument("dst")
    ga.add_argument(
        "--f32",
        default="",
        metavar="CLASSES",
        help="classes of matrices kept float32, with 2: in two int8 planes, or with 8: "
        "in int8: fe,proj,ff,att,atto,conv,fusion,dec,joint,all",
    )
    ha = sub.add_parser(
        "haas",
        help="a Haas TDT .nemo and silero_vad.onnx -> .pkf (docs/HAAS.md)",
    )
    ha.add_argument("src", help="Haas-ja-v1.5.nemo")
    ha.add_argument("vad", help="silero_vad.onnx")
    ha.add_argument("dst")
    ha.add_argument("--repo", help="HuggingFace repo, owner/name")
    t = sub.add_parser("tiny", help="a tiny .pkf with random weights, for the C checks")
    t.add_argument(
        "--diarizer", action="store_true", help="a diarizer's, not a recognizer's"
    )
    t.add_argument(
        "--cohere", action="store_true", help="a Cohere Transcribe 2 model's"
    )
    t.add_argument(
        "--gigaam", action="store_true", help="a GigaAM Multilingual v2 model's"
    )
    t.add_argument("--haas", action="store_true", help="a Haas TDT model's")
    t.add_argument(
        "--embedder",
        action="store_true",
        help="a speaker embedder's, not a recognizer's",
    )
    t.add_argument("dst")
    i = sub.add_parser("info", help="a .pkf's metadata, params and tensors")
    i.add_argument("file")
    s = sub.add_parser(
        "slim",
        help="a .pkf without its encoder, for an NPU's: a Core ML model "
        "(tools/ane/), or the graph QNN compiles ahead of time (npu/qnn.h)",
    )
    s.add_argument("file")
    s.add_argument("dst")
    r = sub.add_parser("ref", help="transcribe a 16 kHz WAV with the float64 reference")
    r.add_argument(
        "--clean",
        action="store_true",
        help="intended (--clean) transcription style for a Haas model",
    )
    r.add_argument(
        "model", help="a .nemo (the checkpoint itself) or a .pkf (its rounded weights)"
    )
    r.add_argument("wav", nargs="+")
    d = sub.add_parser(
        "diar",
        help="who speaks when in a 16 kHz WAV, as RTTM, with the float64 "
        "Streaming Sortformer reference (docs/DIARIZATION.md)",
    )
    d.add_argument(
        "model",
        help="Nemotron-3-Diarization.nemo or diar_streaming_sortformer_4spk-v2.nemo",
    )
    d.add_argument("wav", nargs="+")
    q = sub.add_parser(
        "qwen", help="convert a Qwen3-ASR or Qwen3-ForcedAligner checkpoint to a .pkf"
    )
    q.add_argument("src", help="the checkpoint's directory")
    q.add_argument(
        "vad", help="silero_vad.onnx, or - for none (the aligner needs none)"
    )
    q.add_argument("dst")
    q.add_argument(
        "--f32",
        default="",
        help="classes of matrix to keep float32, comma-separated: "
        "conv,enc,qkv,att,mlp,lm,embed, or a regular expression over tensor names; "
        "2: in front keeps two int8 planes instead (not conv, lm or embed)",
    )
    qt = sub.add_parser("qwen-tiny", help="write tiny Qwen .pkfs for the C checks")
    qt.add_argument("asr")
    qt.add_argument("fa")
    qt.add_argument("mixed", nargs="?", help="and one of float32 and int8 side by side")
    a = ap.parse_args(argv)

    if a.cmd == "convert":
        from . import convert, diarconvert

        if len(a.files) == 2 and a.files[0].endswith(".pt"):
            from . import redimnet2

            size, count = redimnet2.convert_file(
                a.files[0], a.files[1], a.precision, a.expected_sha256
            )
            print("%s: %d bytes, %d q8 kernels, read back" % (a.files[1], size, count))
        elif len(a.files) == 2:
            diarconvert.convert_file(a.files[0], a.files[1])
        elif len(a.files) == 3:
            convert.convert(*a.files, base=a.nemo_base, repo=a.repo)
        else:
            sys.exit(
                "piquito-tools convert: model.nemo silero_vad.onnx out.pkf, "
                "Nemotron-3-Diarization.nemo out.pkf, or b4-vox2-lm.pt out.pkf"
            )
    elif a.cmd == "cohere":
        from . import cohere

        cohere.convert(a.src, a.vad, a.dst, [c for c in a.f32.split(",") if c])
    elif a.cmd == "gigaam":
        from . import gigaam

        gigaam.convert(a.src, a.vad, a.dst, [c for c in a.f32.split(",") if c])
    elif a.cmd == "haas":
        from . import haas

        haas.convert_file(a.src, a.vad, a.dst, repo=a.repo)
    elif a.cmd == "qwen":
        from . import qwen

        qwen.convert(a.src, a.vad, a.dst, [k for k in a.f32.split(",") if k])
    elif a.cmd == "qwen-tiny":
        from . import qwen_tiny

        qwen_tiny.write(a.asr, a.fa, a.mixed)
    elif a.cmd == "tiny":
        from . import tiny

        size = (
            tiny.write_diarizer
            if a.diarizer
            else tiny.write_cohere
            if a.cohere
            else tiny.write_gigaam
            if a.gigaam
            else tiny.write_haas
            if a.haas
            else tiny.write_embedder
            if a.embedder
            else tiny.write
        )(a.dst)
        print("%s: %d bytes" % (a.dst, size))
    elif a.cmd == "info":
        from . import pkf

        f = pkf.File(a.file)
        print(
            "%s: %s (%s), version %d, digest %s"
            % (a.file, f.name, f.arch, f.version, f.digest)
        )
        for k, v in f.meta.items():
            print("  %-16s %s" % (k, v))
        print("params")
        for k, v in f.params.items():
            print("  %-16s %s" % (k, v))
        total = 0
        for k, (typ, ndim, dims, off, nbytes) in f.descs.items():
            total += nbytes
        print(
            "%d tensors, %.1f MB; vocabulary of %d, punctuation %r"
            % (len(f.descs), total / 1e6, len(f.pieces), f.punct)
        )
    elif a.cmd == "slim":
        from . import pkf

        size = pkf.slim(a.file, a.dst)
        print("%s: %d bytes" % (a.dst, size))
    elif a.cmd == "ref":
        from . import haas, haas_ref, pkf, reference, spm

        is_haas = False
        if a.model.endswith(".pkf"):
            pf = pkf.File(a.model)
            is_haas = pf.arch == haas.ARCH
            if is_haas:
                w, arch, f = haas.pkf_weights(a.model)
            else:
                w, arch, f = pkf_weights(a.model)
            m = spm.Model.__new__(spm.Model)
            m.pieces, m.types = f.pieces, f.types
            m.unk_surface, m.add_dummy_prefix, m.remove_extra_whitespaces = (
                " ⁇ ",
                True,
                False,
            )
            punct = f.punct
        else:
            from . import canon, convert, nemo

            nm = nemo.Nemo(a.model)
            is_haas = (
                nm.config.get("decoder", {})
                .get("_target_", "")
                .endswith("KDATransducerDecoder")
            )
            if is_haas:
                arch = haas.arch(nm.config)
                w = dict(haas.canon_tensors(nm.state, arch))
            else:
                arch = canon.arch(nm.config)
                w = dict(canon.tensors(nm.state, arch))
            m = spm.Model(nm.tokenizer_model())
            punct = convert.punctuation(m.pieces)
        for path in a.wav:
            if is_haas:
                toks, _, _ = haas_ref.transcribe(read_wav(path), w, arch, clean=a.clean)
            else:
                toks, _, _ = reference.transcribe(read_wav(path), w, arch)
            text = m.decode([k for k, _, _ in toks])
            for p in punct:
                text = text.replace(" " + p, p)
            print(text.strip() if is_haas else text)
    elif a.cmd == "diar":
        import os
        from . import nemo, nemotron3, sortformer

        nm = nemo.Nemo(a.model)
        # Nemotron 3's encoder is NeMo's TransformerEncoder, v2's a ConformerEncoder
        rotary = (
            nm.config["encoder"]
            .get("_target_", "")
            .endswith("modules.TransformerEncoder")
        )
        net = nemotron3 if rotary else sortformer
        arch = net.arch(nm.config, net.OFFLINE)
        w = net.tensors(nm.state, arch)
        for path in a.wav:
            p, _ = net.diarize(read_wav(path), w, arch)
            name = os.path.splitext(os.path.basename(path))[0]
            for start, end, s in sortformer.segments(p, arch["frame"]):
                print(
                    "SPEAKER %s 1 %.2f %.2f <NA> <NA> speaker_%d <NA> <NA>"
                    % (name, start, end - start, s)
                )
    return 0
