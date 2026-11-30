#!/usr/bin/env python
"""Stage C/D driver: run every baseline on every dev pair in its OWN env.

Hard rules from AggReg_8_Baselines_and_Code.txt:
  * every method is attempted on every pair; no method may be dropped because
    its score looks bad;
  * the exchange passed to all methods is identical (observables only);
  * truth is opened only inside run_method.py's final scoring block;
  * missing/failed/incompatible cases are recorded with an explicit status.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

HOME = os.environ.get("AGGREG_HOME", "")
# Set AGGREG_HOME to the directory holding the conda envs and the vendor
# checkouts (see method/README.md); AGGREG_XJJ overrides the sub-path.
XJJ = HOME + "/xjj"
ROOT = XJJ + "/agg_consistent_reg"
V26 = XJJ + "/Xing-v26"

SMALL_PAIR = "shift_n256_f8-16_k1_p0012"

# (env label, python interpreter, extra PYTHONPATH entries)
ENV = {
    # env_slat (py3.11) is the only pre-existing isolated env with scanpy +
    # torch + torch_geometric together. aggreg_venv (py3.12) has NO scanpy.
    "3d-OT": ("env_slat", XJJ + "/aggsweep_work/env_slat/bin/python",
              [V26 + "/3d-OT-main"]),
    "SLAT": ("env_slat", XJJ + "/aggsweep_work/env_slat/bin/python",
             [V26 + "/experiments/baseline_extension_pre_v30/vendor/slat"]),
    "Spateo": ("env_spateo", ROOT + "/baselines/env_spateo/bin/python",
               [ROOT + "/baselines/vendor/Spateo"]),
    "STalign": ("aggreg_venv", XJJ + "/aggsweep_work/venv/bin/python",
                [V26 + "/experiments/benchmark_expansion_v26/vendor/stalign"]),
    "STAIR": ("env_slat", XJJ + "/aggsweep_work/env_slat/bin/python",
              [ROOT + "/baselines/vendor/STAIR"]),
    "GPSA": ("env_slat", XJJ + "/aggsweep_work/env_slat/bin/python",
             [V26 + "/experiments/baseline_extension_pre_v30/vendor/gpsa"]),
    "STAligner": ("env_staligner", ROOT + "/baselines/env_staligner/bin/python",
                  [ROOT + "/baselines/vendor/STAligner"]),
    "SPIRAL": ("spapath", HOME + "/miniconda3/envs/spapath/bin/python",
               [ROOT + "/baselines/vendor/SPIRAL"]),
    # controls: do NOT count against the 8 baseline slots
    "PASTE": ("aggreg_venv", XJJ + "/aggsweep_work/venv/bin/python",
              [V26 + "/3d-OT-main/Benchmarking"]),
}

EIGHT = ["3d-OT", "SLAT", "Spateo", "STalign",
         "STAIR", "GPSA", "STAligner", "SPIRAL"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=EIGHT + ["PASTE"])
    ap.add_argument("--smoke", action="store_true",
                    help="only the smallest dev pair")
    ap.add_argument("--pair-ids", nargs="+", default=None)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--niter", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--stalign-niter", type=int, default=None,
                    help="STalign LDDMM iterations (default: --niter)")
    ap.add_argument("--timeout", type=int, default=1800)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--tag", default="run")
    a = ap.parse_args()

    entries = C.read_manifest()
    if a.smoke:
        entries = [e for e in entries if e["pair_id"] == SMALL_PAIR]
    elif a.pair_ids:
        entries = [e for e in entries if e["pair_id"] in a.pair_ids]

    logdir = os.path.join(C.ROOT, "outputs/baselines", "logs_" + a.tag)
    os.makedirs(logdir, exist_ok=True)
    cmdlog = open(os.path.join(logdir, "commands.txt"), "a")
    receipts = []
    t_all = time.perf_counter()
    for method in a.methods:
        if method not in ENV:
            print(f"[{method}] SKIPPED: no env mapping", flush=True)
            continue
        ename, py, extra = ENV[method]
        if not os.path.exists(py):
            print(f"[{method}] SKIPPED: env missing {py}", flush=True)
            continue
        env = os.environ.copy()
        env["PYTHONPATH"] = ":".join(extra + [HERE]) + ":" + env.get("PYTHONPATH", "")
        env["PYTHONNOUSERSITE"] = "1"
        env["MPLBACKEND"] = "Agg"
        for e in entries:
            pid = e["pair_id"]
            outdir = os.path.join(C.ROOT, "outputs/baselines/per_pair", method, pid)
            rpath = os.path.join(outdir, "result.json")
            if a.resume and os.path.exists(rpath):
                r = json.load(open(rpath))
                if r.get("status") == "ok":
                    print(f"[{method}/{pid}] reuse ok", flush=True)
                    continue
            cmd = [py, os.path.join(HERE, "run_method.py"),
                   "--method", method, "--pair-id", pid,
                   "--seed", str(a.seed), "--device", a.device,
                   "--env-name", ename, "--niter", str(a.niter),
                   "--epochs", str(a.epochs)]
            if a.stalign_niter is not None:
                cmd += ["--stalign-niter", str(a.stalign_niter)]
            logpath = os.path.join(logdir, f"{method}__{pid}.log")
            cmdline = "PYTHONPATH=" + env["PYTHONPATH"] + " " + " ".join(cmd)
            cmdlog.write(cmdline + "\n")
            cmdlog.flush()
            t0 = time.perf_counter()
            status, why = "ok", ""
            with open(logpath, "w") as lf:
                try:
                    r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                       timeout=a.timeout, env=env, cwd=ROOT)
                    if r.returncode != 0:
                        status = "failed_or_timeout"
                        why = f"exit={r.returncode}"
                except subprocess.TimeoutExpired:
                    status = "failed_or_timeout"
                    why = f"timeout={a.timeout}s"
            # read back the machine-written status (more specific than exit code)
            if os.path.exists(rpath):
                rj = json.load(open(rpath))
                if rj.get("status") in C.STATUS:
                    status = rj["status"]
                why = rj.get("reason") or why
            dt = time.perf_counter() - t0
            rec = {"method": method, "pair_id": pid, "status": status,
                   "reason": why, "seconds": dt, "env": ename, "log": logpath}
            receipts.append(rec)
            print(f"[{method}/{pid}] {status} {dt:.1f}s {why[:110]}", flush=True)
        # flush per-method receipts so an interrupted run keeps its history
        json.dump(receipts, open(os.path.join(logdir, "receipts.json"), "w"),
                  indent=1, default=str)
    cmdlog.close()
    json.dump({"tag": a.tag, "elapsed_s": time.perf_counter() - t_all,
               "methods": a.methods,
               "pairs": [e["pair_id"] for e in entries],
               "niter": a.niter, "epochs": a.epochs,
               "stalign_niter": a.stalign_niter, "device": a.device,
               "seed": a.seed, "receipts": receipts},
              open(os.path.join(logdir, "receipts.json"), "w"), indent=1,
              default=str)
    print("written:", os.path.join(logdir, "receipts.json"), flush=True)


if __name__ == "__main__":
    main()
