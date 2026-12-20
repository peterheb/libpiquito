#!/usr/bin/env python3
"""Compile gpu/cuda/*.cu to PTX 7.0 via clang + llc and emit gpu/kernels_ptx.h.

No CUDA toolkit is needed to compile or check: clang (with -nocudainc
-nocudalib) and llc emit one PTX ISA 7.0 bundle for sm_80, which the driver
compiles for the GPU it runs on (Ampere and every later NVIDIA GPU; older
ones are left to Vulkan, gpu/cu_device.c). The bundle is stored as an LZ4
block and decompressed at run time by the bounds-checked C11 decoder in
gpu/cu_device.c; its size is in the generated header's comment. --check
compares bytes, so it holds only for the clang that wrote the header (named
in its first line).

Usage:
  python3 gpu/gen_ptx.py            # write gpu/kernels_ptx.h
  python3 gpu/gen_ptx.py --check    # verify gpu/kernels_ptx.h matches gpu/cuda/*.cu
"""

import argparse
import os
import re
import shutil
import subprocess

BUNDLES = [
    (
        "sm80",
        "sm_80",
        [
            "enc_ops.cu",
            "enc_attn.cu",
            "cohere_dec.cu",
            "gemm_q8_mma.cu",
            "qwen_dec.cu",
            "qwen_enc.cu",
            "gigaam_ops.cu",
        ],
    ),
]


def clang_version():
    out = subprocess.check_output(
        ["clang", "--version"], text=True, stderr=subprocess.STDOUT
    )
    return out.splitlines()[0].strip() if out.strip() else "unknown"


def strip_ptx(text):
    """Strip PTX comments and excess whitespace without altering semantics."""
    out = []
    for line in text.splitlines():
        idx = line.find("//")
        if idx >= 0:
            line = line[:idx]
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"[ \t]+", " ", line)
        out.append(line)
    return "\n".join(out) + "\n"


def lz4_block_compress(src: bytes) -> bytes:
    """Minimal pure-Python LZ4 raw-block compressor (standard LZ4 block format)."""
    n = len(src)
    out = bytearray()
    if n < 13:
        tok = min(n, 15) << 4
        out.append(tok)
        if n >= 15:
            rem = n - 15
            while rem >= 255:
                out.append(255)
                rem -= 255
            out.append(rem)
        out.extend(src)
        return bytes(out)

    # 16-entry chain per 4-byte hash bucket for high compression on PTX text
    table = {}
    anchor = 0
    i = 0
    limit = n - 5
    while i <= limit - 4:
        key = src[i : i + 4]
        cands = table.get(key)
        best_len = 0
        best_off = 0
        if cands:
            for pos in reversed(cands):
                off = i - pos
                if off > 65535:
                    break
                # Extend match
                ml = 4
                max_ml = limit - i
                while ml < max_ml and src[pos + ml] == src[i + ml]:
                    ml += 1
                if ml > best_len:
                    best_len = ml
                    best_off = off
                    if ml >= 128:
                        break
            cands.append(i)
            if len(cands) > 16:
                del cands[0]
        else:
            table[key] = [i]

        if best_len >= 4:
            lit_len = i - anchor
            m_len = best_len - 4
            out.append((min(lit_len, 15) << 4) | min(m_len, 15))
            if lit_len >= 15:
                rem = lit_len - 15
                while rem >= 255:
                    out.append(255)
                    rem -= 255
                out.append(rem)
            out.extend(src[anchor:i])
            out.append(best_off & 0xFF)
            out.append((best_off >> 8) & 0xFF)
            if m_len >= 15:
                rem = m_len - 15
                while rem >= 255:
                    out.append(255)
                    rem -= 255
                out.append(rem)
            # Populate hash entries inside matched run for better subsequent matches
            end_i = i + best_len
            i += 1
            while i < end_i and i <= limit - 4:
                k2 = src[i : i + 4]
                c2 = table.get(k2)
                if c2 is None:
                    table[k2] = [i]
                else:
                    c2.append(i)
                    if len(c2) > 16:
                        del c2[0]
                i += 1
            i = end_i
            anchor = i
        else:
            i += 1

    # Emit final literal run (mandatory LZ4 end-of-block rule)
    lit_len = n - anchor
    out.append(min(lit_len, 15) << 4)
    if lit_len >= 15:
        rem = lit_len - 15
        while rem >= 255:
            out.append(255)
            rem -= 255
        out.append(rem)
    out.extend(src[anchor:])
    return bytes(out)


def lz4_block_decompress(src: bytes, raw_len: int) -> bytes:
    """Reference decoder matching cu_device.c to verify every bundle on emit."""
    out = bytearray()
    i = 0
    n = len(src)
    while i < n:
        tok = src[i]
        i += 1
        lit = tok >> 4
        if lit == 15:
            while True:
                b = src[i]
                i += 1
                lit += b
                if b != 255:
                    break
        out.extend(src[i : i + lit])
        i += lit
        if i >= n:
            break
        off = src[i] | (src[i + 1] << 8)
        i += 2
        if off == 0 or off > len(out):
            raise ValueError(f"bad lz4 offset {off}")
        ml = (tok & 0xF) + 4
        if (tok & 0xF) == 15:
            while True:
                b = src[i]
                i += 1
                ml += b
                if b != 255:
                    break
        for _ in range(ml):
            out.append(out[-off])
    if len(out) != raw_len:
        raise ValueError(f"lz4 length mismatch {len(out)} != {raw_len}")
    return bytes(out)


def compile_bundle(cuda_dir, arch, files):
    tu = "".join(f'#include "{f}"\n' for f in files)
    p1 = subprocess.run(
        [
            "clang",
            "-x",
            "cuda",
            "--cuda-device-only",
            f"--cuda-gpu-arch={arch}",
            "-nocudainc",
            "-nocudalib",
            "-ffp-contract=off",
            f"-I{cuda_dir}",
            "-emit-llvm",
            "-S",
            "-O3",
            "-",
            "-o",
            "-",
        ],
        input=tu.encode("utf-8"),
        capture_output=True,
    )
    if p1.returncode != 0:
        raise RuntimeError(
            f"clang failed for {arch}:\n{p1.stderr.decode('utf-8', 'replace')}"
        )

    clang_bin = shutil.which("clang") or "clang"
    llc_bin = shutil.which("llc")
    if not llc_bin:
        cand = os.path.join(os.path.dirname(os.path.realpath(clang_bin)), "llc")
        llc_bin = cand if os.path.exists(cand) else "llc"

    p2 = subprocess.run(
        [llc_bin, "-march=nvptx64", f"-mcpu={arch}", "-mattr=+ptx70", "-o", "-"],
        input=p1.stdout,
        capture_output=True,
    )
    if p2.returncode != 0:
        raise RuntimeError(
            f"llc failed for {arch}:\n{p2.stderr.decode('utf-8', 'replace')}"
        )

    ptx = strip_ptx(p2.stdout.decode("utf-8"))

    # Optional sanity check via ptxas if installed on the developer's machine.
    ptxas = shutil.which("ptxas") or (
        "/usr/local/cuda/bin/ptxas"
        if os.path.exists("/usr/local/cuda/bin/ptxas")
        else None
    )
    if ptxas:
        p3 = subprocess.run(
            [ptxas, f"-arch={arch}", "-", "-o", "/dev/null"],
            input=ptx.encode("utf-8"),
            capture_output=True,
        )
        if p3.returncode != 0:
            raise RuntimeError(
                f"ptxas verification failed for {arch}:\n{p3.stderr.decode('utf-8', 'replace')}"
            )
    return ptx.encode("utf-8")


def parse_header(text):
    ver = re.search(r"from gpu/cuda \((.*?)\) ", text)
    arrays = {
        m.group(1): m.group(2)
        for m in re.finditer(
            r"static const unsigned char pk_ptx_(\w+)_lz4\[\] = \{(.*?)\};", text, re.S
        )
    }
    return (ver.group(1) if ver else "unknown"), arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="gpu/kernels_ptx.h")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cuda_dir = os.path.join(root, "gpu", "cuda")

    bundles = BUNDLES

    ver = clang_version()
    lines = [
        f"/* Generated by gpu/gen_ptx.py from gpu/cuda ({ver}) — do not edit by hand. */",
        "#ifndef PK_CU_KERNELS_PTX_H",
        "#define PK_CU_KERNELS_PTX_H",
        "",
        "#include <stddef.h>",
        "",
    ]

    total_raw = 0
    total_lz4 = 0
    for name, arch, files in bundles:
        raw = compile_bundle(cuda_dir, arch, files)
        comp = lz4_block_compress(raw)
        assert lz4_block_decompress(comp, len(raw)) == raw
        total_raw += len(raw)
        total_lz4 += len(comp)
        lines.append(
            f"/* {name} ({arch}, PTX 7.0, {len(comp)} bytes LZ4 / {len(raw)} bytes raw, {', '.join(files)}) */"
        )
        lines.append(f"static const size_t pk_ptx_{name}_raw_len = {len(raw)}u;")
        lines.append(f"static const unsigned char pk_ptx_{name}_lz4[] = {{")
        for i in range(0, len(comp), 16):
            chunk = ", ".join(f"0x{b:02x}" for b in comp[i : i + 16])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

    lines.append("#endif /* PK_CU_KERNELS_PTX_H */")
    lines.append("")

    rendered = "\n".join(lines)
    out_path = os.path.join(root, args.out)
    if args.check:
        with open(out_path, encoding="utf-8") as f:
            existing = f.read()
        if existing == rendered:
            print(
                f"OK: {args.out} matches {len(bundles)} PTX bundles "
                f"({total_lz4} B LZ4 / {total_raw} B raw, {ver})"
            )
            return
        was, old = parse_header(existing)
        new = parse_header(rendered)[1]
        differ = sorted(k for k in old.keys() | new.keys() if old.get(k) != new.get(k))
        if not differ:
            print(
                f"OK: {args.out} matches ({total_lz4} B LZ4 / {total_raw} B raw), "
                f"built with {ver}; written by {was}"
            )
            return
        if was != ver:
            print(
                f"CANNOT CHECK: {args.out} written by {was}; differs under {ver}: {', '.join(differ)}"
            )
            raise SystemExit(2)
        raise SystemExit(
            f"FAIL: {args.out} out of date ({', '.join(differ)}); rerun gpu/gen_ptx.py"
        )

    with open(out_path, "w", encoding="utf-8") as f:
        f.write(rendered)
    print(
        f"Wrote {args.out}: {len(bundles)} PTX 7.0 bundles, "
        f"{total_lz4} bytes LZ4 ({total_raw} bytes raw) ({ver})"
    )


if __name__ == "__main__":
    main()
