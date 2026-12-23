"""Quantization study for Haas TDT (.pkf) against PyTorch float32 RefModel
(or a float32/reference .pkf), using tests/haascheck and jacer.

    # Step 1 (with .venv-nemo): generate PyTorch float32 golden decisions + log-probs
    PYTHONPATH=.../Haas-ASR:.../Haas-ASR/src python tools/haas_quantcheck.py \
        --make-golden Haas-ja-v1.5.nemo --manifest MANIFEST.jsonl \
        --wav-dir WAV_DIR [--clean] --out GOLDEN.jsonl

    # Step 2 (with .venv-jacer or .venv): score C11 .pkf candidates via tests/haascheck
    python tools/haas_quantcheck.py --golden GOLDEN.jsonl \
        --haascheck ./tests/haascheck \
        CAND1.pkf [CAND2.pkf:fast ...] [--clean] [--threads N] [--json OUT.json]

For each candidate it reports:
  size        .pkf file size in MB
  CER         jacer strict / flex / kana when jacer is installed,
              plus character edit rate vs PyTorch float32
  changed     recordings whose transcript text (or token-ID list) differs from float32
  dlogp       mean paired delta log-prob per TDT decision (token + duration log-softmax)
              replaying float32's exact (frame, token, dur_idx) trace through C11
  t           paired t-statistic of per-recording dlogp
  flips       TDT decisions where candidate (token, dur) argmax != float32's
  RTFx        audio seconds / C11 wall seconds
"""

import argparse
import json
import math
import os
import subprocess
import sys
import time


def _edit_dist(a, b):
    if a == b:
        return 0
    la, lb = len(a), len(b)
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = cur
    return prev[lb]


def make_golden(nemo_path, manifests, wav_dirs, out_path, clean=False, limit=0):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from ondevice.reference import load as load_ref

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from piquito_tools import wavio

    torch.manual_seed(0)
    ref = load_ref(nemo_path)
    ref.preprocessor.featurizer.dither = 0.0
    mode = "intended" if clean else "verbatim"
    mode_vec = ref.mode_vector(mode)
    V = ref.blank_id
    durs = ref.durations

    rows = []
    for mf, wd in zip(manifests, wav_dirs):
        cell = os.path.splitext(os.path.basename(mf))[0]
        cnt = 0
        with open(mf, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                cid = rec["id"]
                wp = os.path.join(wd, cid + ".wav")
                rows.append((cell, cid, wp, rec["text"]))
                cnt += 1
                if limit and cnt >= limit:
                    break

    t0 = time.monotonic()
    with open(out_path, "w", encoding="utf-8") as out:
        for idx, (cell, cid, wp, gt) in enumerate(rows):
            audio, sr = wavio.read(wp)
            assert sr == 16000, (wp, sr)
            audio_f32 = audio.astype(np.float32)
            with torch.no_grad():
                mel = ref.features(audio_f32)
                enc = ref.encode(mel)
                T = int(enc.shape[0])
                fproj = ref.joint_enc(enc)
                state = ref.initial_state()
                g, state = ref.prednet.step(
                    ref.prednet.embed.weight[V] + mode_vec, state
                )
                gp = ref.joint_pred(g)

                trace = []
                ids, frames = [], []
                sum_lp = 0.0
                t, last_t, lasts = 0, -1, 0
                while t < T:
                    while True:
                        t_label = t
                        z = ref.joint_out(torch.relu(fproj[t] + gp))
                        zt = z[: V + 1].double()
                        zd = z[V + 1 :].double()
                        k = int(torch.argmax(z[: V + 1]).item())
                        di = int(torch.argmax(z[V + 1 :]).item())
                        lp = float(
                            F.log_softmax(zt, dim=0)[k].item()
                            + F.log_softmax(zd, dim=0)[di].item()
                        )
                        sum_lp += lp
                        trace.append((t, k, di))
                        d = durs[di]
                        if k == V and d == 0:
                            d = 1
                        t += d
                        if k != V or t >= T:
                            break
                    if k == V:
                        break
                    ids.append(k)
                    frames.append(t_label)
                    lasts = lasts + 1 if last_t == t_label else 1
                    last_t = t_label
                    g, state = ref.prednet.step(
                        ref.prednet.embed.weight[k] + mode_vec, state
                    )
                    gp = ref.joint_pred(g)
                    if ref.max_symbols and lasts >= ref.max_symbols and last_t == t:
                        t += 1

                txt = ref.detokenize(ids)
            rec = dict(
                set=cell,
                id=cid,
                wav=wp,
                audio_s=len(audio) / 16000.0,
                ref=gt,
                text=txt,
                ids=ids,
                frames=frames,
                decs=len(trace),
                sum_logp=sum_lp,
                trace=",".join(f"{fr}:{tok}:{di}" for fr, tok, di in trace),
            )
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if (idx + 1) % 50 == 0 or idx + 1 == len(rows):
                print(
                    f"  golden [{mode}]: {idx + 1}/{len(rows)} ({time.monotonic() - t0:.1f}s)",
                    file=sys.stderr,
                )


def parse_cand(spec):
    fast = False
    gpu = False
    enc = None
    label = None
    parts = spec.split(":")
    pkf_path = parts[0]
    for p in parts[1:]:
        if p == "fast":
            fast = True
        elif p == "gpu":
            gpu = True
        elif p.startswith("enc="):
            enc = p[4:]
        elif p.startswith("name="):
            label = p[5:]
    if not label:
        label = os.path.basename(pkf_path)
        if fast:
            label += ":fast"
        if gpu:
            label += ":gpu"
        if enc:
            label += ":npu"
    return dict(label=label, pkf=pkf_path, fast=fast, gpu=gpu, enc=enc)


def run_cand(haascheck, cand, golden, clean=False, threads=0):
    if cand["enc"]:
        base_cmd = [haascheck]
    elif cand["gpu"]:
        base_cmd = [haascheck, "--gpu"]
    else:
        base_cmd = [haascheck, "--cpu"]
    if clean:
        base_cmd.append("--clean")
    if cand["fast"]:
        base_cmd.append("--fast")
    if threads:
        base_cmd += ["--threads", str(threads)]
    if cand["enc"]:
        base_cmd += ["--encoder", cand["enc"]]
    base_cmd.append(cand["pkf"])

    run_in = "".join(f"run\t{g['wav']}\n" for g in golden)
    t0 = time.monotonic()
    pr = subprocess.run(
        base_cmd, input=run_in, capture_output=True, text=True, check=True
    )
    dt = time.monotonic() - t0
    runs = []
    for line in pr.stdout.splitlines():
        parts = line.split("\t")
        wav = parts[0]
        ids = [int(x) for x in parts[1].split(",") if x] if len(parts) > 1 else []
        frs = [int(x) for x in parts[2].split(",") if x] if len(parts) > 2 else []
        txt = parts[3] if len(parts) > 3 else ""
        runs.append(dict(wav=wav, ids=ids, frames=frs, text=txt))
    assert len(runs) == len(golden), (len(runs), len(golden))

    sc_in = "".join(f"score\t{g['wav']}\t{g['trace']}\n" for g in golden)
    ps = subprocess.run(
        base_cmd, input=sc_in, capture_output=True, text=True, check=True
    )
    scores = []
    for line in ps.stdout.splitlines():
        wav, decs, flips, sum_lp = line.split("\t")
        scores.append(
            dict(wav=wav, decs=int(decs), flips=int(flips), sum_logp=float(sum_lp))
        )
    assert len(scores) == len(golden), (len(scores), len(golden))
    return runs, scores, dt


def jacer_rates(refs, hyps):
    try:
        import jacer
    except ImportError:
        return None
    out = {}
    for m in ("strict", "flex", "kana"):
        key = "cer_" + m
        err = 0
        n = 0
        for r, h in zip(refs, hyps):
            c = jacer.error_counts(r, h, key)
            err += c.errors
            n += c.reference_chars
        out[m] = 100.0 * err / max(n, 1)
    return out


def evaluate_all(
    golden_path, haascheck, cand_specs, clean=False, threads=0, json_out=None
):
    with open(golden_path, encoding="utf-8") as f:
        golden = [json.loads(ln) for ln in f if ln.strip()]
    sets = sorted({g["set"] for g in golden})
    total_audio = sum(g["audio_s"] for g in golden)
    refs_all = [g["ref"] for g in golden]
    pt_hyps = [g["text"] for g in golden]
    pt_jacer = jacer_rates(refs_all, pt_hyps)

    report = dict(
        mode="intended (--clean)" if clean else "verbatim",
        n_clips=len(golden),
        audio_s=total_audio,
        sets=sets,
        pytorch_f32=dict(
            decs=sum(g["decs"] for g in golden),
            jacer=pt_jacer,
        ),
        candidates=[],
    )

    hdr = f"{'Candidate':<34} {'MB':>6} {'dlogp':>9} {'t':>6} {'flips':>11} {'chg_txt':>9} {'vs_f32':>7}"
    if pt_jacer:
        hdr += f" {'strict':>7} {'flex':>7} {'kana':>7}"
    hdr += f" {'RTFx':>7}"
    print(
        f"=== Haas Quantcheck ({report['mode']}, {len(golden)} clips, {total_audio / 60:.1f} min) ==="
    )
    if pt_jacer:
        print(
            f"{'PyTorch float32 (RefModel)':<34} {'1285.4':>6} {'0.00000':>9} {'0.0':>6} "
            f"{'0/' + str(report['pytorch_f32']['decs']):>11} {'0/' + str(len(golden)):>9} {'0.00%':>7} "
            f"{pt_jacer['strict']:>6.2f}% {pt_jacer['flex']:>6.2f}% {pt_jacer['kana']:>6.2f}% {'-':>7}"
        )
    print(hdr)
    print("-" * len(hdr))

    for spec in cand_specs:
        cand = parse_cand(spec)
        mb = os.path.getsize(cand["pkf"]) / 1e6
        if cand["enc"] and os.path.isdir(cand["enc"]):
            for root, _, files in os.walk(cand["enc"]):
                mb += sum(os.path.getsize(os.path.join(root, fn)) for fn in files) / 1e6
        runs, scores, dt = run_cand(
            haascheck, cand, golden, clean=clean, threads=threads
        )
        hyps = [r["text"] for r in runs]
        decs = sum(s["decs"] for s in scores)
        flips = sum(s["flips"] for s in scores)
        chg_txt = sum(r["text"] != g["text"] for r, g in zip(runs, golden))
        chg_tok = sum(r["ids"] != g["ids"] for r, g in zip(runs, golden))
        ed_f32 = sum(_edit_dist(g["text"], r["text"]) for g, r in zip(golden, runs))
        ch_f32 = sum(len(g["text"]) for g in golden)
        vs_f32 = 100.0 * ed_f32 / max(ch_f32, 1)

        deltas = [
            (s["sum_logp"] - g["sum_logp"]) / max(s["decs"], 1)
            for s, g in zip(scores, golden)
        ]
        mean_d = sum(deltas) / max(len(deltas), 1)
        if len(deltas) > 1:
            var = sum((x - mean_d) ** 2 for x in deltas) / (len(deltas) - 1)
            sd = math.sqrt(var)
            tstat = mean_d / (sd / math.sqrt(len(deltas))) if sd > 0 else 0.0
        else:
            tstat = 0.0

        jc = jacer_rates(refs_all, hyps)
        rtfx = total_audio / max(dt, 1e-9)

        per_set = {}
        if len(sets) > 1 and jc:
            for st in sets:
                idx = [i for i, g in enumerate(golden) if g["set"] == st]
                per_set[st] = jacer_rates(
                    [golden[i]["ref"] for i in idx], [hyps[i] for i in idx]
                )

        row = dict(
            label=cand["label"],
            pkf=cand["pkf"],
            fast=cand["fast"],
            enc=cand["enc"],
            size_mb=round(mb, 2),
            decs=decs,
            flips=flips,
            flip_pct=round(100.0 * flips / max(decs, 1), 4),
            changed_text=chg_txt,
            changed_tokens=chg_tok,
            cer_vs_f32=round(vs_f32, 4),
            dlogp=mean_d,
            t_stat=round(tstat, 2),
            jacer=jc,
            per_set_jacer=per_set,
            wall_s=round(dt, 3),
            rtfx=round(rtfx, 1),
        )
        report["candidates"].append(row)

        line = (
            f"{cand['label']:<34} {mb:>6.1f} {mean_d:>+9.5f} {tstat:>+6.1f} "
            f"{f'{flips}/{decs}':>11} {f'{chg_txt}/{len(golden)}':>9} {vs_f32:>6.2f}%"
        )
        if jc:
            line += f" {jc['strict']:>6.2f}% {jc['flex']:>6.2f}% {jc['kana']:>6.2f}%"
        line += f" {rtfx:>6.1f}x"
        print(line)

    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--make-golden", metavar="NEMO", help="write PyTorch float32 golden JSONL"
    )
    ap.add_argument(
        "--manifest",
        action="append",
        default=[],
        help="JSONL of recordings: id, wav, ref",
    )
    ap.add_argument(
        "--wav-dir",
        action="append",
        default=[],
        help="16 kHz WAV directory for manifest",
    )
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", help="output golden JSONL path")
    ap.add_argument("--golden", help="golden JSONL path from --make-golden")
    ap.add_argument("--haascheck", default="./tests/haascheck")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--json", help="write JSON report")
    ap.add_argument("candidates", nargs="*")
    a = ap.parse_args()

    if a.make_golden:
        if not a.manifest or len(a.manifest) != len(a.wav_dir) or not a.out:
            sys.exit("--make-golden requires matching --manifest, --wav-dir, and --out")
        make_golden(
            a.make_golden, a.manifest, a.wav_dir, a.out, clean=a.clean, limit=a.limit
        )
        return
    if not a.golden or not a.candidates:
        sys.exit("pass --golden GOLDEN.jsonl and one or more CAND.pkf[:fast]")
    evaluate_all(
        a.golden,
        a.haascheck,
        a.candidates,
        clean=a.clean,
        threads=a.threads,
        json_out=a.json,
    )


if __name__ == "__main__":
    main()
