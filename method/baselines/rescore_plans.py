#!/usr/bin/env python
"""Recompute plan_* fields from the SAVED plan arrays, no method re-run.

Background: common.score_plan originally computed effective columns from the
raw Pi (row sum 1/N), while eval_p3.py::metrics / eval_p5.py (which produced
the frozen A0+P3+B2 table) use cond = N*Pi (row sum 1).  After score_plan was
aligned to the official definition, this script refreshes the already-written
derived scoring fields in result.json from the persisted plan .npy files.

The method outputs, coordinates, timings and statuses are NOT touched.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

OUT = os.path.join(C.ROOT, "outputs/baselines")
PERPAIR = os.path.join(OUT, "per_pair")


def main():
    entries = {e["pair_id"]: e for e in C.read_manifest()}
    changed, skipped = [], []
    for rp in sorted(glob.glob(os.path.join(PERPAIR, "*", "*", "result.json"))):
        r = json.load(open(rp))
        if r.get("status") != "ok" or r.get("plan_eff_cols") is None:
            continue
        d = os.path.dirname(rp)
        cand = sorted(glob.glob(os.path.join(d, "*plan*.npy")))
        if not cand:
            skipped.append(f"{rp}: no saved *plan*.npy")
            continue
        plan = np.load(cand[0])
        entry = entries.get(r.get("pair_id"))
        if entry is None:
            skipped.append(f"{rp}: pair_id not in manifest")
            continue
        pair = C.load_pair(entry)
        truth = C.load_truth(pair)          # scoring only, never a method input
        ps = C.score_plan(plan, truth)
        old = {k: r.get(k) for k in
               ("plan_acc", "plan_row_err", "plan_eff_cols")}
        r.update({"plan_acc": ps["acc_from_plan"],
                  "plan_row_err": ps["plan_row_err"],
                  "plan_eff_cols": ps["plan_eff_cols"]})
        r["plan_rescore_note"] = (
            "plan_eff_cols recomputed from saved plan with "
            "eval_p3.py::metrics cond=N*Pi; method NOT re-run")
        r["plan_rescore_source"] = os.path.basename(cand[0])
        json.dump(r, open(rp, "w"), indent=1, default=str)
        changed.append({"method": r.get("method"), "pair_id": r.get("pair_id"),
                        "source": os.path.basename(cand[0]),
                        "old": old,
                        "new": {k: r[k] for k in
                                ("plan_acc", "plan_row_err", "plan_eff_cols")}})
    rep = {"n_changed": len(changed), "n_skipped": len(skipped),
           "changed": changed, "skipped": skipped,
           "definition": "cond = N*Pi, eff_cols = mean exp(-sum cond*log cond); "
                         "identical to eval_p3.py::metrics / eval_p5.py"}
    json.dump(rep, open(os.path.join(OUT, "plan_rescore_audit.json"), "w"),
              indent=1, ensure_ascii=False)
    print(f"rescore: {len(changed)} result.json updated, {len(skipped)} skipped")
    for c in changed[:4]:
        print(" ", c["method"], c["pair_id"],
              "old_eff=", c["old"]["plan_eff_cols"],
              "new_eff=", c["new"]["plan_eff_cols"])
    for s in skipped:
        print("  SKIP", s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
