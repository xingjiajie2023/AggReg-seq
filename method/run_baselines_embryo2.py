#!/usr/bin/env python
"""External-specimen (embryo2) native-correspondence run for PASTE and SLAT.

Same adapters, preprocessing, seeds and budgets as the development-cohort run
(baselines/run_method.py). Only the cohort manifest changes, so the two
evaluated native outputs are directly comparable across cohorts.

Writes one result.json per (method, pair) under
outputs/baselines_embryo2/per_pair/<method>/<pair_id>/ and a flat
per_pair.csv. Truth is opened only inside run_method.py's scoring block.

  python -u run_baselines_embryo2.py --methods PASTE,SLAT
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
MANIFEST = "outputs/embryo2_frozen/inputs/manifest.jsonl"
OUTROOT = "outputs/baselines_embryo2/per_pair"

XJJ = os.environ.get("AGGREG_XJJ", "")
if not XJJ:
    sys.exit("set AGGREG_XJJ to the directory holding aggsweep_work/ and Xing-v26/")
V26 = os.environ.get("AGGREG_V26", XJJ + "/Xing-v26")
ENV = {
    "PASTE": ("aggreg_venv", XJJ + "/aggsweep_work/venv/bin/python",
              [V26 + "/3d-OT-main/Benchmarking"]),
    "SLAT": ("env_slat", XJJ + "/aggsweep_work/env_slat/bin/python",
             [V26 + "/experiments/baseline_extension_pre_v30/vendor/slat"]),
}
NITER = 200
EPOCHS = 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default="PASTE,SLAT")
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--outroot", default=OUTROOT)
    ap.add_argument("--pairs", default="all")
    args = ap.parse_args()

    entries = [json.loads(l) for l in open(args.manifest, encoding="utf-8")
               if l.strip()]
    if args.pairs != "all":
        want = set(args.pairs.split(","))
        entries = [e for e in entries if e["pair_id"] in want]

    rows = []
    for meth in [m.strip() for m in args.methods.split(",") if m.strip()]:
        env_name, py, path_extra = ENV[meth]
        for e in entries:
            pid = e["pair_id"]
            out = os.path.join(args.outroot, meth, pid)
            if os.path.isfile(os.path.join(out, "result.json")):
                print(f"[{meth}/{pid}] cached", flush=True)
                res = json.load(open(os.path.join(out, "result.json")))
                rows.append(res)
                continue
            env = dict(os.environ)
            env["AGG_MANIFEST"] = args.manifest
            env["AGG_BASE_OUTROOT"] = args.outroot
            env["PYTHONPATH"] = os.pathsep.join(list(path_extra) + [ROOT,
                                                 env.get("PYTHONPATH", "")])
            t0 = time.perf_counter()
            p = subprocess.run(
                [py, "-u", os.path.join(ROOT, "baselines/run_method.py"),
                 "--method", meth, "--pair-id", pid, "--out", out,
                 "--env-name", env_name, "--niter", str(NITER),
                 "--epochs", str(EPOCHS)],
                cwd=CWD, env=env, capture_output=True, text=True)
            tail = (p.stdout or "").strip().splitlines()[-2:]
            print(f"[{meth}/{pid}] rc={p.returncode} {time.perf_counter()-t0:.1f}s "
                  f"{' | '.join(tail)}", flush=True)
            rj = os.path.join(out, "result.json")
            if os.path.isfile(rj):
                rows.append(json.load(open(rj)))
            else:
                rows.append({"method": meth, "pair_id": pid,
                             "status": "run_failed",
                             "reason": (p.stderr or "")[-300:]})

    cols = ["method", "pair_id", "status", "reason", "output_type",
            "output_type_declared", "N", "M", "G", "f_fine", "diag",
            "adapter_derived", "warp_ntre", "warp_median", "warp_p90",
            "pck_0.01", "correspondence_acc", "plan_acc", "train_or_fit_s",
            "inference_s", "end_to_end_s", "end_to_end_wall_s", "env_name",
            "seed", "niter_budget", "epochs_budget", "native_output"]
    os.makedirs(os.path.join("outputs", "baselines_embryo2"), exist_ok=True)
    out_csv = os.path.join("outputs", "baselines_embryo2", "per_pair.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k))
                        for k in cols})
    print(f"wrote {out_csv} ({len(rows)} rows)")


CWD = os.environ.get("AGGREG_ROOT", ROOT)

if __name__ == "__main__":
    main()
