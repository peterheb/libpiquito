#!/usr/bin/env python3
"""Derive and verify core/probe.c's MODELS[] table from .pkf headers and models.json.

Reads only the 256-byte header, params table, and tensor directory of each .pkf
(no weight data read) to compute the exact analytical work counts per second of
encoder input:
  - q8_gmac    encoder int8 GEMM GMAC/s (at AliceBench ~28.6 s chunks)
  - att_gfmac  encoder FP32 attention GFMAC/s
  - vec_l128   Conformer vectorized non-GEMM work (128-frame D=1024 layer units/s)
  - ga_l128    GigaAM scalar non-GEMM work (128-frame D=1024 layer units/s)
  - enc_work   n_layers * d_model^2 (for pk_cohere_dec_threads)
  - dec_layers Cohere decoder layer count
  - dec_w_gb   Cohere decoder + head Q8 weight GB per step
  - enc_mb     MiB of int8 weights a GPU encoder uploads (Tier 2; FP16 tiers
               twice), the tensors gpu/'s estimate_weight_elems counts
  - dec_mb     MiB of int8 weights a Cohere decoder adds on the GPU (bridge,
               head, decoder layers: vk_cohere.c's estimate_dec_weight_elems)

Usage:
    python3 tools/probe_models.py --check              # check MODELS[] vs models.json & models/*.pkf
    python3 tools/probe_models.py path/to/model.pkf    # print a ready-to-paste MODELS[] row
"""

from __future__ import annotations

import json
import pathlib
import re
import struct
import sys

TOP = pathlib.Path(__file__).resolve().parent.parent
PROBE_C = TOP / "core" / "probe.c"
MODELS_JSON = TOP / "models.json"
MODELS_DIR = TOP / "models"

PK_MAGIC = 0x01464B50
PK_Q8 = 1
PK_PARAM_U32 = 0
PK_PARAM_I32 = 1
PK_PARAM_F32 = 2

# Average AliceBench chunk duration (s) for O(T^2) attention and rel-pos counts.
CHUNK_S = 28.6


def read_pkf_header(
    path: pathlib.Path,
) -> tuple[str, str, dict[str, int | float], list[dict]]:
    with open(path, "rb") as f:
        hdr = f.read(256)
        if len(hdr) < 256:
            raise ValueError(f"{path}: truncated header")
        magic, version = struct.unpack_from("<II", hdr, 0)
        if magic != PK_MAGIC or version != 1:
            raise ValueError(f"{path}: not a PKF v1 file")
        arch = hdr[8:40].split(b"\0", 1)[0].decode("utf-8")
        name = hdr[40:104].split(b"\0", 1)[0].decode("utf-8")
        n_params, n_tensors = struct.unpack_from("<II", hdr, 104)
        params_off, tensors_off = struct.unpack_from("<QQ", hdr, 112)

        f.seek(params_off)
        params: dict[str, int | float] = {}
        for _ in range(n_params):
            rec = f.read(40)
            key = rec[:32].split(b"\0", 1)[0].decode("utf-8")
            kind = struct.unpack_from("<I", rec, 32)[0]
            if kind == PK_PARAM_U32:
                val: int | float = struct.unpack_from("<I", rec, 36)[0]
            elif kind == PK_PARAM_I32:
                val = struct.unpack_from("<i", rec, 36)[0]
            else:
                val = struct.unpack_from("<f", rec, 36)[0]
            params[key] = val

        f.seek(tensors_off)
        tensors: list[dict] = []
        for _ in range(n_tensors):
            rec = f.read(96)
            tname = rec[:48].split(b"\0", 1)[0].decode("utf-8")
            ttype, ndim, d0, d1 = struct.unpack_from("<IIII", rec, 48)
            off, nbytes = struct.unpack_from("<QQ", rec, 64)
            tensors.append(
                {
                    "name": tname,
                    "type": ttype,
                    "ndim": ndim,
                    "rows": d0,
                    "cols": d1 if ndim > 1 else 1,
                    "bytes": nbytes,
                }
            )
    return arch, name, params, tensors


def analyze_pkf(path: pathlib.Path) -> dict:
    arch, name, p, tensors = read_pkf_header(path)
    sr = float(p.get("sample_rate", 16000))
    hop = float(p.get("hop_length", 160))
    mel_fps = sr / hop  # 100 fps at 16 kHz / 160

    if arch in ("parakeet-tdt", "haas-tdt"):
        L = int(p["n_layers"])
        D = int(p["d_model"])
        fps = mel_fps / 8.0  # 8x subsampling -> 12.5 fps
        T = fps * CHUNK_S

        # Encoder Q8 GEMMs: layer projections run at fps, except l*.att.pos
        # which runs over R = 2*T - 1 relative positions per chunk.
        enc_macs_s = 0.0
        gpu_q8_bytes = 0
        for t in tensors:
            if t["type"] != PK_Q8:
                continue
            tn = t["name"]
            if tn.startswith(("l", "sub.")):
                gpu_q8_bytes += t["bytes"]
                macs = float(t["rows"]) * float(t["cols"])
                if tn.endswith(".att.pos"):
                    enc_macs_s += macs * (2.0 * T - 1.0) / CHUNK_S
                elif tn == "sub.pw1.w":
                    enc_macs_s += macs * (mel_fps / 4.0) * (float(p["n_mels"]) / 4.0)
                elif tn == "sub.pw2.w":
                    enc_macs_s += macs * (mel_fps / 8.0) * (float(p["n_mels"]) / 8.0)
                else:
                    enc_macs_s += macs * fps

        # Rel-pos attention: Q*K^T, Q*P^T, P*V -> 3 * T^2 * D * L / CHUNK_S
        att_gfmac = (3.0 * T * T * D * L / CHUNK_S) * 1e-9
        vec_l128 = L * (fps / 128.0) * (D / 1024.0)
        return {
            "arch": arch,
            "name": name,
            "q8_gmac": enc_macs_s * 1e-9,
            "att_gfmac": att_gfmac,
            "vec_l128": vec_l128,
            "ga_l128": 0.0,
            "sub_mul": 1.00,
            "is_cohere": 0,
            "enc_work": 0,
            "dec_layers": 0,
            "dec_w_gb": 0.0,
            "enc_mb": round(gpu_q8_bytes / (1024 * 1024)),
            "dec_mb": 0,
        }

    if arch == "cohere-asr":
        L = int(p["n_layers"])
        D = int(p["d_model"])
        dec_L = int(p.get("dec_layers", 0))
        fps = mel_fps / 8.0  # 12.5 fps
        T = fps * CHUNK_S

        enc_macs_s = 0.0
        dec_q8_bytes = 0
        gpu_q8_bytes = 0
        gpu_dec_bytes = 0
        for t in tensors:
            if t["type"] != PK_Q8:
                continue
            tn = t["name"]
            if tn.startswith(("l", "sub.", "enc.")) or tn == "bridge":
                # the bridge runs per encoder frame, but the GPU uploads it
                # with the decoder (estimate_dec_weight_elems)
                if tn == "bridge":
                    gpu_dec_bytes += t["bytes"]
                else:
                    gpu_q8_bytes += t["bytes"]
                macs = float(t["rows"]) * float(t["cols"])
                if tn.endswith(".att.pos"):
                    enc_macs_s += macs * (2.0 * T - 1.0) / CHUNK_S
                elif tn == "sub.pw1.w":
                    enc_macs_s += macs * (mel_fps / 4.0) * (float(p["n_mels"]) / 4.0)
                elif tn == "sub.pw2.w":
                    enc_macs_s += macs * (mel_fps / 8.0) * (float(p["n_mels"]) / 8.0)
                else:
                    enc_macs_s += macs * fps
            elif tn.startswith(("dec.", "head.")):
                gpu_dec_bytes += t["bytes"]
                if tn.endswith((".cross.k", ".cross.v")):
                    enc_macs_s += float(t["rows"]) * float(t["cols"]) * fps
                else:
                    dec_q8_bytes += t["bytes"]

        # Cohere attention: Q*K^T, Q*P^T, P*V (rel-pos) or Q*K^T + P*V
        has_pos = any(t["name"].endswith(".att.pos") for t in tensors)
        att_terms = 3.0 if has_pos else 2.0
        att_gfmac = (att_terms * T * T * D * L / CHUNK_S) * 1e-9
        vec_l128 = L * (fps / 128.0) * (D / 1024.0)
        return {
            "arch": arch,
            "name": name,
            "q8_gmac": enc_macs_s * 1e-9,
            "att_gfmac": att_gfmac,
            "vec_l128": vec_l128,
            "ga_l128": 0.0,
            "sub_mul": 1.45,
            "is_cohere": 1,
            "enc_work": L * D * D,
            "dec_layers": dec_L,
            "dec_w_gb": dec_q8_bytes * 1e-9,
            "enc_mb": round(gpu_q8_bytes / (1024 * 1024)),
            "dec_mb": round(gpu_dec_bytes / (1024 * 1024)),
        }

    if arch == "gigaam-rnnt":
        n_stacks = int(p["n_stacks"])
        base_fps = mel_fps / 4.0  # 40 ms frames = 25 fps
        layer_info: dict[int, tuple[float, int]] = {}
        gid = 0
        for s in range(n_stacks):
            ds = int(p[f"s{s}.ds"])
            dim = int(p[f"s{s}.dim"])
            nl = int(p[f"s{s}.layers"])
            sfps = base_fps / ds
            for _ in range(nl):
                layer_info[gid] = (sfps, dim)
                gid += 1

        enc_macs_s = 0.0
        gpu_q8_bytes = 0
        for t in tensors:
            if t["type"] != PK_Q8:
                continue
            tn = t["name"]
            if tn.startswith(("dec.", "joint.", "vad.")):
                continue
            gpu_q8_bytes += t["bytes"]
            macs = float(t["rows"]) * float(t["cols"])
            m = re.match(r"l(\d+)\.", tn)
            if m:
                lfps, _ = layer_info[int(m.group(1))]
                enc_macs_s += macs * lfps
            elif tn.startswith("s"):
                sm = re.match(r"s(\d+)\.", tn)
                ds = int(p[f"s{sm.group(1)}.ds"]) if sm else 1
                enc_macs_s += macs * (base_fps / ds)
            elif tn.startswith(("fe.pw1", "fe.pw2")):
                f3 = ((int(p["n_mels"]) - 3) // 2 + 1 - 3) // 2 + 1
                enc_macs_s += macs * base_fps * f3
            else:
                enc_macs_s += macs * base_fps

        att_gfmac = 0.0
        ga_l128 = 0.0
        for lfps, dim in layer_info.values():
            T = lfps * CHUNK_S
            att_gfmac += (2.0 * T * T * dim / CHUNK_S) * 1e-9
            ga_l128 += (lfps / 128.0) * (dim / 1024.0)
        return {
            "arch": arch,
            "name": name,
            "q8_gmac": enc_macs_s * 1e-9,
            "att_gfmac": att_gfmac,
            "vec_l128": 0.0,
            "ga_l128": ga_l128,
            "sub_mul": 1.15,
            "is_cohere": 0,
            "enc_work": 0,
            "dec_layers": 0,
            "dec_w_gb": 0.0,
            "enc_mb": round(gpu_q8_bytes / (1024 * 1024)),
            "dec_mb": 0,
        }

    raise ValueError(f"{path}: unsupported transcriber arch {arch!r}")


def parse_probe_models() -> dict[str, dict]:
    src = PROBE_C.read_text(encoding="utf-8")
    m = re.search(r"static const model_spec MODELS\[\] = \{(.*?)\n\};", src, re.S)
    if not m:
        sys.exit(f"{PROBE_C}: MODELS[] table not found")
    rows: dict[str, dict] = {}
    for line in m.group(1).splitlines():
        rm = re.match(
            r'\s*\{\s*"([^"]+)",\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^,]+),\s*([^}]+)\},',
            line,
        )
        if not rm:
            continue
        name = rm.group(1)
        vals = [rm.group(i).strip().rstrip("uUL") for i in range(2, 15)]
        rows[name] = {
            "speech": float(vals[0]),
            "q8_gmac": float(vals[1]),
            "att_gfmac": float(vals[2]),
            "vec_l128": float(vals[3]),
            "ga_l128": float(vals[4]),
            "sub_mul": float(vals[5]),
            "is_cohere": int(vals[6]),
            "enc_work": int(vals[7]),
            "dec_layers": int(vals[8]),
            "dec_w_gb": float(vals[9]),
            "dec_tok_s": float(vals[10]),
            "enc_mb": int(vals[11]),
            "dec_mb": int(vals[12]),
        }
    return rows


def check() -> int:
    probe_rows = parse_probe_models()
    cat = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    stable_transcribers = [
        m["name"]
        for m in cat["models"]
        if m.get("task") == "transcribe" and m.get("status") == "stable"
    ]
    missing = [n for n in stable_transcribers if n not in probe_rows]
    if missing:
        sys.exit(
            f"{PROBE_C}: MODELS[] is missing stable transcribers from models.json: {missing}\n"
            "Run: python3 tools/probe_models.py models/<name>.pkf"
        )

    checked_pkfs = 0
    for name in stable_transcribers:
        p = MODELS_DIR / f"{name}.pkf"
        if not p.is_file():
            continue
        info = analyze_pkf(p)
        row = probe_rows[name]
        checked_pkfs += 1
        checks = [
            ("q8_gmac", info["q8_gmac"], row["q8_gmac"], 0.12),
            ("att_gfmac", info["att_gfmac"], row["att_gfmac"], 0.12),
            ("vec_l128", info["vec_l128"], row["vec_l128"], 0.05),
            ("ga_l128", info["ga_l128"], row["ga_l128"], 0.05),
            ("dec_w_gb", info["dec_w_gb"], row["dec_w_gb"], 0.10),
        ]
        for field, calc, cur, tol in checks:
            denom = max(abs(calc), 1e-6)
            if abs(calc - cur) / denom > tol and abs(calc - cur) > 0.02:
                sys.exit(
                    f"{PROBE_C}: {name}.{field} = {cur} differs from {p.name} ({calc:.4f})"
                )
        if (
            info["enc_work"] != row["enc_work"]
            or info["dec_layers"] != row["dec_layers"]
        ):
            sys.exit(
                f"{PROBE_C}: {name} enc_work/dec_layers ({row['enc_work']}/{row['dec_layers']}) "
                f"!= {p.name} ({info['enc_work']}/{info['dec_layers']})"
            )
        # The footprints decide, as the runtime's opens do, whether a model
        # fits a GPU at all, so they hold to the MiB.
        for field in ("enc_mb", "dec_mb"):
            if abs(info[field] - row[field]) > 1:
                sys.exit(
                    f"{PROBE_C}: {name}.{field} = {row[field]} differs from {p.name} ({info[field]})"
                )

    print(
        f"probe_models: OK ({len(stable_transcribers)} catalog transcribers present, "
        f"{checked_pkfs} local .pkf headers verified)"
    )
    return 0


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] == "--check":
        return check()
    for arg in sys.argv[1:]:
        info = analyze_pkf(pathlib.Path(arg))
        print(
            f'    {{ "{info["name"]}", 1.0000, {info["q8_gmac"]:.2f}, '
            f"{info['att_gfmac']:.3f}, {info['vec_l128']:.3f}, {info['ga_l128']:.3f}, "
            f"{info['sub_mul']:.2f}, {info['is_cohere']}, {info['enc_work']}u, "
            f"{info['dec_layers']}, {info['dec_w_gb']:.4f}, 0.000, {info['enc_mb']}u, {info['dec_mb']}u }},"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
