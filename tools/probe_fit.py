#!/usr/bin/env python3
"""Fit and cross-validate core/probe.c's 3-constant GPU speed model.

Every GPU row below is transcribed from libpiquito's benchmark records (with
exact line citations for both model speeds and pk_gpu_info.gpu_gmac rates):
  - AGENT_NOTES.md (AliceBench 1.0.0 / CUDA e977e80, 2026-12-13)
  - gpu/CLIMB.md   (CUDA climb & AliceBench 2026-12-13; Vulkan T1/T2/WMMA/XMX 2026-12-16)
  - docs/GIGAAM.md (GigaAM CUDA & Vulkan, 2026-12-18..19)

Model (3 global fitted constants: PR_GPU_EFF, PR_GPU_TFIX, PR_GPU_DEC):

    t_enc  = (speech * q8_gmac) / (PR_GPU_EFF * gpu_gmac) + PR_GPU_TFIX + t_cpu_ov
    t_wall = t_enc                                         (transducers)
           = t_enc + PR_GPU_DEC * (dec_w_gb / 0.0744)      (Cohere on CUDA / Vk GPU dec)
           = max(t_enc, t_dec_cpu) + PR_GPU_DEC * (dec_w_gb / 0.0744)
                                                           (Cohere Vk overlapped CPU dec)

where t_cpu_ov is host CPU mel/VAD/search overhead, t_dec_cpu is the CPU
probe's overlapped decoder rate, and dec_w_gb / 0.0744 scales Cohere's
non-encoder decode+align cost by decoder weight size (1.0x nano, 1.77x 2B).

The fit minimizes combined squared error in log(x) and log(x / max_x) so both
absolute guardrails (1x, 20x, 120x) and relative within-device shares (hybrid
bolts and pairwise model order) stay accurate.

Usage:
    python3 tools/probe_fit.py           # print fit, LOO-CV, LOVO-CV, and table
    python3 tools/probe_fit.py --check   # verify core/probe.c constants match
"""

from __future__ import annotations

import math
import pathlib
import re
import sys

TOP = pathlib.Path(__file__).resolve().parent.parent
PROBE_C = TOP / "core" / "probe.c"

# Effective encoder GMAC/s (speech * q8_gmac) and Cohere decoder weight GB
# matching core/probe.c MODELS[].
MODEL_GMAC = {
    "ultra": 1.0438 * 7.94,
    "gigaam": 1.0536 * 14.00,
    "nano": 0.9970 * 4.67,
    "2b": 0.9970 * 25.03,
}
MODEL_DEC_W = {
    "ultra": 0.0,
    "gigaam": 0.0,
    "nano": 0.0744,
    "2b": 0.1320,
}

# Measured GPU rows:
#   (name, vendor, api, gpu_gmac, unified, is_t2, (cpu_ultra, cpu_nano, cpu_2b),
#    {model: measured_x}, source)
ROWS = [
    # --- NVIDIA CUDA (AGENT_NOTES.md:182-186, gpu/CLIMB.md:1638,1777-1788, docs/GIGAAM.md:781) ---
    (
        "RTX 5090 (CUDA)",
        "nvidia",
        "cuda",
        62600.0,
        False,
        False,
        (360.0, 411.0, 108.0),
        {"ultra": 1937.0, "nano": 1739.0, "2b": 925.0},
        "speeds CLIMB.md:1777 (AliceBench); probe 62.6 TMAC/s CLIMB.md:1638",
    ),
    (
        "RTX Spark N1X (CUDA)",
        "nvidia",
        "cuda",
        36000.0,
        True,
        False,
        (207.0, 269.0, 72.8),
        {"ultra": 661.0, "nano": 765.0, "2b": 378.0},
        "speeds CLIMB.md:1784 (AliceBench); probe 36,000 GMAC/s CLIMB.md:1709",
    ),
    (
        "DGX Spark GB10 (CUDA)",
        "nvidia",
        "cuda",
        32700.0,
        True,
        False,
        (219.0, 282.0, 76.1),
        {"ultra": 983.0, "gigaam": 716.5, "nano": 861.0, "2b": 379.0},
        "speeds CLIMB.md:1781, GIGAAM.md:781; probe 32,700 GMAC/s CLIMB.md:1708",
    ),
    (
        "RTX A4000 (CUDA)",
        "nvidia",
        "cuda",
        24600.0,
        False,
        False,
        (110.0, 140.0, 38.0),
        {"ultra": 618.0, "nano": 540.0, "2b": 306.0},
        "speeds CLIMB.md:1786 (AliceBench); probe 24.6 TMAC/s CLIMB.md:1638",
    ),
    (
        "RTX 3060 Laptop (CUDA)",
        "nvidia",
        "cuda",
        13400.0,
        False,
        False,
        (100.0, 130.0, 35.0),
        {"ultra": 414.0, "nano": 505.0, "2b": 173.0},
        "speeds CLIMB.md:1788 (AliceBench); probe 13.4 TMAC/s CLIMB.md:1638",
    ),
    # --- NVIDIA Vulkan (AGENT_NOTES.md:140-146, gpu/CLIMB.md:123,1661,1778-1789, docs/GIGAAM.md:779) ---
    (
        "RTX 5090 (Vk T1)",
        "nvidia",
        "vulkan",
        47828.0,
        False,
        False,
        (360.0, 411.0, 108.0),
        {"ultra": 1307.0, "nano": 895.0, "2b": 457.0},
        "speeds AGENT_NOTES.md:140 (AliceBench); probe 47,828 GMAC/s CLIMB.md:123",
    ),
    (
        "RTX Spark N1X (Vk T1)",
        "nvidia",
        "vulkan",
        14800.0,
        True,
        False,
        (207.0, 269.0, 72.8),
        {"ultra": 561.0, "nano": 593.0, "2b": 228.0},
        "speeds AGENT_NOTES.md:146 (AliceBench); probe 14,800 GMAC/s vk_device.c:1819",
    ),
    (
        "DGX Spark GB10 (Vk T1)",
        "nvidia",
        "vulkan",
        14000.0,
        True,
        False,
        (219.0, 282.0, 76.1),
        {"ultra": 642.0, "gigaam": 448.1, "nano": 767.0, "2b": 282.0},
        "speeds AGENT_NOTES.md:142, GIGAAM.md:779; probe 14,000 GMAC/s vk_device.c:1817",
    ),
    (
        "RTX A4000 (Vk T1)",
        "nvidia",
        "vulkan",
        7859.0,
        False,
        False,
        (110.0, 140.0, 38.0),
        {"ultra": 366.0, "nano": 341.0, "2b": 147.0},
        "speeds CLIMB.md:1787 (AliceBench); probe 7,859 GMAC/s CLIMB.md:123",
    ),
    (
        "RTX 3060 Laptop (Vk T1)",
        "nvidia",
        "vulkan",
        3900.0,
        False,
        False,
        (100.0, 130.0, 35.0),
        {"ultra": 229.0, "nano": 258.0, "2b": 81.3},
        "speeds CLIMB.md:1789 (AliceBench); probe 3.9 TMAC/s CLIMB.md:1661",
    ),
    # --- AMD Vulkan (gpu/CLIMB.md:54,2237,2272,2339,2401-2407, vk_device.c:1821-1828) ---
    (
        "Strix Halo 8060S (Vk WMMA)",
        "amd",
        "vulkan",
        19500.0,
        True,
        True,
        (280.0, 380.0, 94.8),
        {"ultra": 520.0, "nano": 713.0, "2b": 242.5},
        "speeds CLIMB.md:54,2405,2407; probe 19,500 GMAC/s vk_device.c:1821",
    ),
    (
        "Radeon 880M vivobook (Vk WMMA)",
        "amd",
        "vulkan",
        3600.0,
        True,
        True,
        (126.0, 183.0, 45.4),
        {"ultra": 251.6, "nano": 277.0, "2b": 58.5},
        "speeds CLIMB.md:2272,2401 (ch01); probe 3,600 GMAC/s vk_device.c:1823",
    ),
    (
        "Radeon 780M lenny (Vk WMMA)",
        "amd",
        "vulkan",
        2800.0,
        True,
        True,
        (113.0, 128.2, 38.0),
        {"ultra": 238.1, "nano": 269.0},
        "speeds CLIMB.md:2237,2403 (ch01); probe 2,800 GMAC/s vk_device.c:1825",
    ),
    (
        "Radeon 680M orbot1 (Vk T2)",
        "amd",
        "vulkan",
        2150.0,
        True,
        True,
        (58.5, 84.2, 22.0),
        {"ultra": 147.1, "nano": 191.0},
        "speeds CLIMB.md:2339,2404 (ch01); probe 2,150 GMAC/s vk_device.c:1827",
    ),
    # --- Intel Vulkan (gpu/CLIMB.md:2397,2441,2475,2568,2602, docs/GIGAAM.md:755,787-789,825) ---
    (
        "Arc Pro B50 (Vk XMX)",
        "intel",
        "vulkan",
        31400.0,
        False,
        True,
        (64.0, 99.0, 22.0),
        {"ultra": 606.5, "nano": 394.9, "2b": 207.5},
        "speeds CLIMB.md:2568 (ch01); probe 31,285-31,596 GMAC/s CLIMB.md:2475",
    ),
    (
        "Arc Pro B50 (Vk T2 scalar)",
        "intel",
        "vulkan",
        5643.0,
        False,
        True,
        (64.0, 99.0, 22.0),
        {"ultra": 362.0, "gigaam": 184.9, "nano": 331.9, "2b": 110.9},
        "speeds CLIMB.md:2568, GIGAAM.md:787; probe 5,643 GMAC/s GIGAAM.md:755",
    ),
    (
        "Iris Xe i9-12900HK (Vk T2)",
        "intel",
        "vulkan",
        1500.0,
        True,
        True,
        (73.3, 112.0, 25.7),
        {"ultra": 115.0, "gigaam": 64.6, "nano": 152.1, "2b": 42.6},
        "speeds CLIMB.md:2602,2397, GIGAAM.md:789; probe 1,500 GMAC/s vk_device.c:1836",
    ),
    (
        "Iris Xe Surface Pro 8 (Vk T2)",
        "intel",
        "vulkan",
        1500.0,
        True,
        True,
        (51.8, 80.6, 18.5),
        {"ultra": 98.4, "gigaam": 51.5, "nano": 161.5, "2b": 44.1},
        "speeds GIGAAM.md:825, models.json; probe 1,500 GMAC/s vk_device.c:1836",
    ),
    (
        "Intel N97 UHD 24EU (Vk T2)",
        "intel",
        "vulkan",
        185.0,
        True,
        True,
        (14.4, 18.9, 5.0),
        {"ultra": 17.2, "nano": 26.3},
        "speeds CLIMB.md:2441 (test/ch01); probe 185 GMAC/s CLIMB.md:2441",
    ),
]


def abs_bolts(x: float) -> int:
    return 3 if x >= 60.0 else (2 if x >= 20.0 else 1)


def hybrid_bolts(x: float, max_x: float) -> int:
    if max_x <= 0.0:
        return abs_bolts(x)
    b = 3 if x >= 0.60 * max_x else (2 if x >= 0.30 * max_x else 1)
    if x < 1.0:
        b = 1
    elif x < 20.0 and b == 3:
        b = 2
    if x >= 120.0 and b == 1:
        b = 2
    return b


def predict_x(row, model: str, eff: float, t_fix: float, c_dec: float) -> float:
    _, _, api, gpu_gmac, unified, is_t2, (cpu_ultra, cpu_nano, cpu_2b), _, _ = row
    t_cpu_ov = 0.05 / max(cpu_ultra, 1.0)
    t_enc = MODEL_GMAC[model] / (eff * gpu_gmac) + t_fix + t_cpu_ov
    t_wall = t_enc
    if MODEL_DEC_W[model] > 0.0:
        dec_scale = MODEL_DEC_W[model] / 0.0744
        vk_gpu_dec = (api == "cuda") or (
            is_t2 and ((not unified) or (gpu_gmac >= 4000.0 and model == "2b"))
        )
        if not vk_gpu_dec:
            t_dec = (
                (0.30 / max(cpu_nano, 1.0))
                if model == "nano"
                else (0.25 / max(cpu_2b, 1.0))
            )
            t_wall = max(t_enc, t_dec) + c_dec * dec_scale
        else:
            t_wall = t_enc + c_dec * dec_scale
    return 1.0 / t_wall


def loss(rows, eff: float, t_fix: float, c_dec: float) -> float:
    """Combined mean squared log-error in absolute speed and share of max."""
    l_abs = 0.0
    l_sh = 0.0
    n = 0
    for row in rows:
        mm = row[7]
        pm = {m: predict_x(row, m, eff, t_fix, c_dec) for m in mm}
        mmax = max(mm.values())
        pmax = max(pm.values())
        for m, meas in mm.items():
            pred = pm[m]
            da = math.log(pred / meas)
            ds = math.log((pred / pmax) / (meas / mmax))
            l_abs += da * da
            l_sh += ds * ds
            n += 1
    return (l_abs + l_sh) / max(n, 1)


def fit_params(rows) -> tuple[float, float, float]:
    """Grid search + local coordinate refinement in (eff, t_fix, c_dec)."""
    best = (1e9, 0.64, 0.00045, 0.00035)
    for ie in range(30, 85, 2):
        eff = ie * 0.01
        for it in range(0, 20):
            tf = it * 0.00005
            for ic in range(0, 20):
                cd = ic * 0.00005
                v = loss(rows, eff, tf, cd)
                if v < best[0]:
                    best = (v, eff, tf, cd)
    _, eff0, tf0, cd0 = best
    for de in range(-5, 6):
        eff = max(0.10, eff0 + de * 0.005)
        for dt in range(-5, 6):
            tf = max(0.0, tf0 + dt * 0.00001)
            for dc in range(-5, 6):
                cd = max(0.0, cd0 + dc * 0.00001)
                v = loss(rows, eff, tf, cd)
                if v < best[0]:
                    best = (v, eff, tf, cd)
    return round(best[1], 2), round(best[2], 5), round(best[3], 5)


def evaluate(rows, eff: float, t_fix: float, c_dec: float):
    abs_errs = []
    sh_errs = []
    pairs_ok = pairs_tot = 0
    abs_ok = abs_tot = 0
    hyb_ok = hyb_tot = 0
    misses = []
    for row in rows:
        meas_map = row[7]
        pred_map = {m: predict_x(row, m, eff, t_fix, c_dec) for m in meas_map}
        max_meas = max(meas_map.values())
        max_pred = max(pred_map.values())
        keys = list(meas_map.keys())
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                a, b = keys[i], keys[j]
                pairs_tot += 1
                if (meas_map[a] > meas_map[b]) == (pred_map[a] > pred_map[b]):
                    pairs_ok += 1
                else:
                    misses.append(
                        (
                            row[0],
                            f"pair {a}/{b}",
                            f"meas {meas_map[a]:.0f}/{meas_map[b]:.0f}x vs pred {pred_map[a]:.0f}/{pred_map[b]:.0f}x",
                        )
                    )
        for m, meas in meas_map.items():
            pred = pred_map[m]
            abs_errs.append(abs(pred - meas) / meas)
            sh_errs.append(abs((pred / max_pred) - (meas / max_meas)))
            am, ap = abs_bolts(meas), abs_bolts(pred)
            abs_tot += 1
            if am == ap:
                abs_ok += 1
            else:
                misses.append(
                    (
                        row[0],
                        f"abs {m}",
                        f"meas {meas:.1f}x ({am}) vs pred {pred:.1f}x ({ap})",
                    )
                )
            hm, hp = hybrid_bolts(meas, max_meas), hybrid_bolts(pred, max_pred)
            hyb_tot += 1
            if hm == hp:
                hyb_ok += 1
            else:
                misses.append(
                    (
                        row[0],
                        f"hyb {m}",
                        f"share {meas / max_meas:.2f} ({hm}) vs {pred / max_pred:.2f} ({hp})",
                    )
                )
    abs_errs.sort()
    sh_errs.sort()
    med_abs = abs_errs[len(abs_errs) // 2] if abs_errs else 0.0
    med_sh = sh_errs[len(sh_errs) // 2] if sh_errs else 0.0
    return (
        pairs_ok,
        pairs_tot,
        hyb_ok,
        hyb_tot,
        abs_ok,
        abs_tot,
        med_sh,
        med_abs,
        misses,
    )


def check_probe_c(eff: float, t_fix: float, c_dec: float) -> int:
    src = PROBE_C.read_text(encoding="utf-8")
    me = re.search(r"#define\s+PR_GPU_EFF\s+([0-9.]+)", src)
    mt = re.search(r"#define\s+PR_GPU_TFIX\s+([0-9.]+)", src)
    md = re.search(r"#define\s+PR_GPU_DEC\s+([0-9.]+)", src)
    if not me or not mt or not md:
        sys.exit(f"{PROBE_C}: missing PR_GPU_EFF / PR_GPU_TFIX / PR_GPU_DEC defines")
    ce, ct, cd = float(me.group(1)), float(mt.group(1)), float(md.group(1))
    if abs(ce - eff) > 0.02 or abs(ct - t_fix) > 0.0001 or abs(cd - c_dec) > 0.0001:
        sys.exit(
            f"{PROBE_C}: constants ({ce}, {ct}, {cd}) drift from fit "
            f"({eff}, {t_fix}, {c_dec}); run python3 tools/probe_fit.py"
        )
    print(
        f"probe_fit: OK (PR_GPU_EFF={ce}, PR_GPU_TFIX={ct}, PR_GPU_DEC={cd}, {len(ROWS)} GPUs)"
    )
    return 0


def main() -> int:
    eff, t_fix, c_dec = fit_params(ROWS)
    if "--check" in sys.argv:
        return check_probe_c(eff, t_fix, c_dec)

    po, pt, ho, ht, ao, at, med_sh, med_abs, misses = evaluate(ROWS, eff, t_fix, c_dec)
    print(f"Fitted 3 constants on {len(ROWS)} GPUs ({at} measurements, {pt} pairs):")
    print(f"  PR_GPU_EFF  = {eff:.2f}")
    print(f"  PR_GPU_TFIX = {t_fix:.5f} s/s ({t_fix * 1e3:.2f} ms/audio-s)")
    print(f"  PR_GPU_DEC  = {c_dec:.5f} s/s ({c_dec * 1e3:.2f} ms/audio-s per 74.4 MB)")
    print(
        f"  In-sample: pairs {po}/{pt} ({100 * po / pt:.1f}%), "
        f"hybrid {ho}/{ht} ({100 * ho / ht:.1f}%), "
        f"abs {ao}/{at} ({100 * ao / at:.1f}%), "
        f"med share err {med_sh:.3f}, med rel err {100 * med_abs:.1f}%"
    )
    for gname, kind, desc in misses:
        print(f"    miss: {gname} [{kind}]: {desc}")

    # Leave-one-GPU-out CV
    lpo = lpt = lho = lht = lao = lat = 0
    loo_abs = []
    loo_sh = []
    for i in range(len(ROWS)):
        tr = ROWS[:i] + ROWS[i + 1 :]
        fe, ft, fc = fit_params(tr)
        p1, p2, h1, h2, a1, a2, _, _, _ = evaluate([ROWS[i]], fe, ft, fc)
        lpo += p1
        lpt += p2
        lho += h1
        lht += h2
        lao += a1
        lat += a2
        mm = ROWS[i][7]
        pm = {m: predict_x(ROWS[i], m, fe, ft, fc) for m in mm}
        mmax, pmax = max(mm.values()), max(pm.values())
        for m, meas in mm.items():
            loo_abs.append(abs(pm[m] - meas) / meas)
            loo_sh.append(abs((pm[m] / pmax) - (meas / mmax)))
    loo_abs.sort()
    loo_sh.sort()
    print(
        f"  LOO-CV:    pairs {lpo}/{lpt} ({100 * lpo / lpt:.1f}%), "
        f"hybrid {lho}/{lht} ({100 * lho / lht:.1f}%), "
        f"abs {lao}/{lat} ({100 * lao / lat:.1f}%), "
        f"med share err {loo_sh[len(loo_sh) // 2]:.3f}, "
        f"med rel err {100 * loo_abs[len(loo_abs) // 2]:.1f}%"
    )

    # Leave-one-vendor-out CV
    print("  LOVO-CV (hold out entire GPU vendor):")
    for v in ("nvidia", "amd", "intel"):
        tr = [r for r in ROWS if r[1] != v]
        te = [r for r in ROWS if r[1] == v]
        fe, ft, fc = fit_params(tr)
        p1, p2, h1, h2, a1, a2, vsh, vabs, _ = evaluate(te, fe, ft, fc)
        print(
            f"    hold out {v:<6s}: fit=({fe:.2f}, {ft:.5f}, {fc:.5f}) -> "
            f"pairs {p1}/{p2} ({100 * p1 / p2:.1f}%), "
            f"hybrid {h1}/{h2} ({100 * h1 / h2:.1f}%), "
            f"abs {a1}/{a2} ({100 * a1 / a2:.1f}%), "
            f"med share {vsh:.3f}, med err {100 * vabs:.1f}%"
        )

    print("\nPer-GPU predictions (meas->pred, hybrid bolts meas/pred):")
    for row in ROWS:
        mm = row[7]
        pm = {m: predict_x(row, m, eff, t_fix, c_dec) for m in mm}
        mmax, pmax = max(mm.values()), max(pm.values())
        parts = []
        for m in ("nano", "ultra", "gigaam", "2b"):
            if m in mm:
                hm = hybrid_bolts(mm[m], mmax)
                hp = hybrid_bolts(pm[m], pmax)
                parts.append(f"{m} {mm[m]:.0f}->{pm[m]:.0f}x ({hm}/{hp})")
        print(f"  {row[0]:<32s}  " + ", ".join(parts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
