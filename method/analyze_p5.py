#!/usr/bin/env python
"""Local analysis of the P5 stage-C pilot (reads fetched per_pair.csv files).

Reports paired per-task deltas vs B0, the pre-declared continuation rule, and
the B3-vs-B1/B2 comparison. Does not run any model.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
from scipy import stats as st

METRICS = ("val_member_nll", "warp_ntre", "transport_ntre",
           "correspondence_acc", "capacity_mae_frozen",
           "capacity_mae_from_plan", "plan_eff_cols")


def read(root, arm):
    for sub in (f"{arm}/eval_best", f"{arm}/eval_last", arm):
        p = os.path.join(root, sub, "per_pair.csv")
        if os.path.exists(p):
            rows = list(csv.DictReader(open(p, encoding="utf-8")))
            return rows, sub
    raise FileNotFoundError(f"no per_pair.csv for {arm} under {root}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/p5_cost/pilot/seed0")
    ap.add_argument("--out", default="p5_pilot_analysis.json")
    args = ap.parse_args()
    data, subs = {}, {}
    for arm in ("b0", "b1", "b2", "b3"):
        data[arm], subs[arm] = read(args.root, arm)
    idx = {a: {(r["pair_id"], r["checkpoint_seed"]): r for r in rows}
           for a, rows in data.items()}
    keys = sorted(set.intersection(*[set(idx[a]) for a in idx]))

    out = {"root": args.root, "sources": subs, "n_pairs": len(keys),
           "arms": {}, "comparisons": {}, "per_task": {}}
    for a, rows in data.items():
        out["arms"][a] = {m: float(np.mean([float(r[m]) for r in rows]))
                          for m in METRICS}
        out["arms"][a]["delta_C_pooled_edge_std"] = None
        for sub in (subs[a],):
            sp = os.path.join(args.root, sub, "summary.json")
            if os.path.exists(sp):
                d = json.load(open(sp))
                ag = d.get("aggregate", {})
                for k in ("delta_C_pooled_edge_mean", "delta_C_pooled_edge_std",
                          "delta_C_pooled_edge_sat_frac", "delta_C_pooled_edge_absmax",
                          "ot_calls", "n_iterations", "backtracks", "walltime_s"):
                    out["arms"][a][k] = ag.get(k)
                out["arms"][a]["head_step"] = d.get("head_step")
                out["arms"][a]["which"] = d.get("which")

    for a in ("b1", "b2", "b3"):
        d = {}
        for m in METRICS:
            v = np.array([float(idx[a][k][m]) - float(idx["b0"][k][m])
                          for k in keys])
            t = st.ttest_rel(v, np.zeros_like(v)) if v.std() > 0 else None
            d[m] = {"mean_delta": float(v.mean()),
                    "wins_lower_better": int((v < 0).sum()),
                    "wins_higher_better": int((v > 0).sum()),
                    "ties": int((v == 0).sum()), "n": len(v),
                    "t": float(t.statistic) if t else None,
                    "p": float(t.pvalue) if t else None,
                    "per_task": [float(x) for x in v]}
        out["comparisons"][f"{a}_vs_b0"] = d
    for a in ("b1", "b2"):
        d = {}
        for m in ("val_member_nll", "warp_ntre", "transport_ntre",
                  "correspondence_acc"):
            v = np.array([float(idx["b3"][k][m]) - float(idx[a][k][m])
                          for k in keys])
            d[m] = {"mean_delta": float(v.mean()),
                    "wins_lower_better": int((v < 0).sum()),
                    "ties": int((v == 0).sum()), "n": len(v)}
        out["comparisons"][f"b3_vs_{a}"] = d

    a0, a3 = out["arms"]["b0"], out["arms"]["b3"]
    acc_gain = a3["correspondence_acc"] - a0["correspondence_acc"]
    transp_rel = ((a3["transport_ntre"] - a0["transport_ntre"])
                  / a0["transport_ntre"])
    warp_rel = ((a3["warp_ntre"] - a0["warp_ntre"]) / a0["warp_ntre"])
    out["continue_rule"] = {
        "acc_abs_gain": acc_gain, "acc_threshold": 0.01,
        "transport_relative_gain": -transp_rel,
        "transport_threshold": 0.03,
        "warp_relative_worsening": warp_rel, "warp_limit": 0.02,
        "acc_or_transport_met": bool(acc_gain >= 0.01 or transp_rel <= -0.03),
        "warp_guard_met": bool(warp_rel <= 0.02),
        "continue_to_stage_D": bool((acc_gain >= 0.01 or transp_rel <= -0.03)
                                    and warp_rel <= 0.02),
        "b3_better_than_b1": (out["comparisons"]["b3_vs_b1"]
                              ["val_member_nll"]["mean_delta"] < 0),
        "b3_better_than_b2": (out["comparisons"]["b3_vs_b2"]
                              ["val_member_nll"]["mean_delta"] < 0),
    }
    out["per_task"]["pair_ids"] = [k[0] for k in keys]
    for a in ("b1", "b2", "b3"):
        out["per_task"][f"{a}_warp_delta_vs_b0"] = [
            float(idx[a][k]["warp_ntre"]) - float(idx["b0"][k]["warp_ntre"])
            for k in keys]
        out["per_task"][f"{a}_acc_delta_vs_b0"] = [
            float(idx[a][k]["correspondence_acc"])
            - float(idx["b0"][k]["correspondence_acc"]) for k in keys]
    json.dump(out, open(args.out, "w"), indent=1, default=str)

    print(f"pairs={len(keys)} sources={subs}")
    for a in ("b0", "b1", "b2", "b3"):
        r = out["arms"][a]
        print(f"{a}: nll={r['val_member_nll']:.5f} warp={r['warp_ntre']:.5f} "
              f"transp={r['transport_ntre']:.5f} acc={r['correspondence_acc']:.4f} "
              f"dc_std={r.get('delta_C_pooled_edge_std')} step={r.get('head_step')}")
    for a in ("b1", "b2", "b3"):
        d = out["comparisons"][f"{a}_vs_b0"]
        print(f"{a}-b0: nll={d['val_member_nll']['mean_delta']:+.5f} "
              f"warp={d['warp_ntre']['mean_delta']:+.5f} "
              f"transp={d['transport_ntre']['mean_delta']:+.5f} "
              f"acc={d['correspondence_acc']['mean_delta']:+.5f}")
    print("continue:", json.dumps(out["continue_rule"], indent=1))


if __name__ == "__main__":
    main()
