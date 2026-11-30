#!/usr/bin/env python
"""Run ONE method on ONE pair, in the method's own isolated environment.

Invoked by run_all.py with the correct interpreter. Writes result.json with the
declared output type, native/derived flags, timing, resources and unified scores.
Truth is loaded ONLY in the final scoring block.
"""
from __future__ import annotations

import argparse
import inspect
import json
import os
import platform
import resource
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
import methods as M

BASE = os.path.dirname(os.path.abspath(__file__))
# AGG_BASE_OUTROOT keeps the external-specimen reruns out of the dev table.
OUTROOT = os.environ.get("AGG_BASE_OUTROOT",
                         os.path.join(C.ROOT, "outputs/baselines/per_pair"))


def peak_gpu_mb():
    try:
        import torch
        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated() / (1024 ** 2))
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True)
    ap.add_argument("--pair-id", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--env-name", default="")
    ap.add_argument("--out", default=None)
    # Small-run iteration/epoch budgets. Explicitly recorded in result.json and
    # README_REPRODUCE.txt; these are NOT the authors' full training schedules.
    ap.add_argument("--niter", type=int, default=200,
                    help="iteration budget for iterative methods")
    ap.add_argument("--epochs", type=int, default=100,
                    help="training epoch budget for learned methods")
    ap.add_argument("--stalign-niter", type=int, default=None,
                    help="deprecated alias for --niter (STalign only)")
    a = ap.parse_args()

    entry = next(x for x in C.read_manifest() if x["pair_id"] == a.pair_id)
    pair = C.load_pair(entry)
    out = a.out or os.path.join(OUTROOT, a.method, a.pair_id)
    os.makedirs(out, exist_ok=True)

    row = C.blank_row(a.method, a.pair_id, "run_failed", "", None)
    row.update({
        "N": pair.N, "M": pair.M, "G": pair.G, "f_fine": pair.meta["f_fine"],
        "diag": pair.diag, "coord_unit": pair.coord_unit,
        "seed": a.seed, "device_requested": a.device,
        "env_name": a.env_name, "python": platform.python_version(),
        "niter_budget": a.niter, "epochs_budget": a.epochs,
        "truth_used_for_scoring_only": True,
    })
    wall0 = time.perf_counter()
    try:
        if a.method not in M.METHODS:
            raise NotImplementedError(
                f"adapter for {a.method} not implemented yet")
        fn = M.METHODS[a.method]
        params = inspect.signature(fn).parameters
        kw = {}
        if "niter" in params:
            kw["niter"] = (a.stalign_niter if a.stalign_niter is not None
                           else a.niter)
        if "epochs" in params:
            kw["epochs"] = a.epochs
        res = fn(pair, out, seed=a.seed, device=a.device, **kw)
        row.update(res)
        row["status"] = "ok"
        row["reason"] = ""
    except Exception as e:
        if isinstance(e, C.InputIncompatible):
            row["status"] = "input_incompatible"
        elif isinstance(e, C.DependencyMissing):
            row["status"] = "install_failed"
        else:
            row["status"] = "run_failed"
        row["reason"] = f"{type(e).__name__}: {e}"
        row["traceback"] = traceback.format_exc()[-3000:]
        row["end_to_end_wall_s"] = time.perf_counter() - wall0
        json.dump(row, open(os.path.join(out, "result.json"), "w"), indent=1,
                  default=str)
        print(f"[{a.method}/{a.pair_id}] {row['status'].upper()}: "
              f"{row['reason']}", flush=True)
        return 1

    # ---- unified scoring (truth opened ONLY here) -------------------------
    truth = C.load_truth(pair)
    cs = C.score_coords(row.get("pred_xy"), truth, pair.diag)
    row.update({
        "warp_ntre": cs["ntre_mean"], "warp_median": cs["ntre_med"],
        "warp_p90": cs["p90"], "pck_0.01": cs["pck_0.01"],
        "correspondence_acc": C.score_correspondence(row.get("hard"), truth),
    })
    if row.get("plan") is not None:
        ps = C.score_plan(row["plan"], truth)
        row.update({"plan_acc": ps["acc_from_plan"],
                    "plan_row_err": ps["plan_row_err"],
                    "plan_eff_cols": ps["plan_eff_cols"]})
    # embedding_only is explicitly NOT a completed registration
    if row.get("output_type") == "embedding_only":
        row["registration_completed"] = False
    else:
        row["registration_completed"] = bool(row.get("pred_xy") is not None or
                                             row.get("hard") is not None or
                                             row.get("plan") is not None)
    row["end_to_end_wall_s"] = time.perf_counter() - wall0
    row["peak_cpu_mb"] = float(resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss / 1024)
    row["peak_gpu_mb"] = peak_gpu_mb()
    # numpy arrays are not JSON serialisable -> drop, keep only paths
    for k in ("pred_xy", "hard", "plan"):
        row.pop(k, None)
    json.dump(row, open(os.path.join(out, "result.json"), "w"), indent=1,
              default=str)
    print(f"[{a.method}/{a.pair_id}] OK out_type={row.get('output_type')} "
          f"warp={row.get('warp_ntre')} acc={row.get('correspondence_acc')} "
          f"wall={row['end_to_end_wall_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
