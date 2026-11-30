#!/usr/bin/env python
"""P5 stage-C pilot: stratified report + FULL protocol verdict.

Reads only the fetched per_pair.csv / summary.json artifacts; runs no model.
Produces p5_strata_and_verdict.json.

The pre-declared continuation rule has two parts that must BOTH hold:
  (a) engineering threshold vs B0 (configs/p5_cost.yaml::pilot_continue_rule)
  (b) per the P5 prompt: B3 must also beat the simplified controls B1/B2
      ("无法优于 B1/B2，则停止扩展训练，保留完整负结果")

analyze_p5.py only encoded (a). This script records (a), (b) and the combined
verdict explicitly so no later reader mistakes (a) alone for a green light.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

ARMS = ("b0", "b1", "b2", "b3")
METRICS = ("val_member_nll", "warp_ntre", "transport_ntre",
           "correspondence_acc", "capacity_mae_from_plan", "plan_eff_cols")


def read_rows(root, arm):
    for sub in (f"{arm}/eval_best", arm, f"{arm}/eval_last"):
        p = os.path.join(root, sub, "per_pair.csv")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                return list(csv.DictReader(f)), sub
    raise FileNotFoundError(f"no per_pair.csv for {arm} under {root}")


def mean(xs):
    return float(np.mean(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="outputs/p5_cost/pilot/seed0")
    ap.add_argument("--out", default="p5_strata_and_verdict.json")
    args = ap.parse_args()

    rows, subs = {}, {}
    for a in ARMS:
        rows[a], subs[a] = read_rows(args.root, a)
    idx = {a: {r["pair_id"]: r for r in rows[a]} for a in ARMS}
    keys = sorted(set.intersection(*[set(idx[a]) for a in ARMS]))

    def val(a, k, m):
        return float(idx[a][k][m])

    # ---- per-task table ---------------------------------------------------
    per_task = []
    for k in keys:
        rec = {"pair_id": k, "N": int(idx["b0"][k]["N"]),
               "M": int(idx["b0"][k]["M"]),
               "f_fine": int(float(idx["b0"][k]["f_fine"])),
               "tissue": idx["b0"][k]["tissue"], "slice": idx["b0"][k]["slice"],
               "split": idx["b0"][k]["split"]}
        for a in ARMS:
            rec[a] = {m: val(a, k, m) for m in METRICS}
        for a in ("b1", "b2", "b3"):
            rec[f"{a}_minus_b0"] = {
                m: val(a, k, m) - val("b0", k, m) for m in METRICS}
            rec[f"{a}_minus_b0"]["wins"] = (
                rec[f"{a}_minus_b0"]["correspondence_acc"] > 0)
        rec["b3_minus_b2"] = {
            m: val("b3", k, m) - val("b2", k, m) for m in METRICS}
        per_task.append(rec)

    # ---- strata -----------------------------------------------------------
    def strata_of(k):
        r = idx["b0"][k]
        f = int(float(r["f_fine"]))
        n = int(r["N"])
        kk = "k0" if "_k0_" in k else "k1"
        return {"f_fine": f"f{f}", "N": f"n{n}", "k": kk}

    strata = defaultdict(lambda: defaultdict(list))
    for k in keys:
        for dim, grp in strata_of(k).items():
            strata[dim][grp].append(k)

    strat_out = {}
    for dim, groups in strata.items():
        strat_out[dim] = {}
        for grp, ks in sorted(groups.items()):
            block = {"n_tasks": len(ks), "pair_ids": ks, "arms": {},
                     "delta_vs_b0": {}, "b3_minus_b2": {}}
            for a in ARMS:
                block["arms"][a] = {m: mean([val(a, k, m) for k in ks])
                                    for m in METRICS}
            for a in ("b1", "b2", "b3"):
                block["delta_vs_b0"][a] = {
                    m: mean([val(a, k, m) - val("b0", k, m) for k in ks])
                    for m in METRICS}
                block["delta_vs_b0"][a]["acc_wins"] = int(sum(
                    val(a, k, "correspondence_acc")
                    > val("b0", k, "correspondence_acc") for k in ks))
            block["b3_minus_b2"] = {
                m: mean([val("b3", k, m) - val("b2", k, m) for k in ks])
                for m in METRICS}
            strat_out[dim][grp] = block

    # ---- full protocol verdict -------------------------------------------
    b0 = {m: mean([val("b0", k, m) for k in keys]) for m in METRICS}
    b3 = {m: mean([val("b3", k, m) for k in keys]) for m in METRICS}
    b1 = {m: mean([val("b1", k, m) for k in keys]) for m in METRICS}
    b2 = {m: mean([val("b2", k, m) for k in keys]) for m in METRICS}

    acc_gain = b3["correspondence_acc"] - b0["correspondence_acc"]
    transp_rel_gain = (b0["transport_ntre"] - b3["transport_ntre"]) / b0["transport_ntre"]
    warp_rel = (b3["warp_ntre"] - b0["warp_ntre"]) / b0["warp_ntre"]

    # primary metric = val_member_nll_mean (lower better), per selection rule
    beats = {}
    for a, ref in (("b1", b1), ("b2", b2)):
        v = [val("b3", k, "val_member_nll") - val(a, k, "val_member_nll")
             for k in keys]
        w = [val("b3", k, "warp_ntre") - val(a, k, "warp_ntre") for k in keys]
        t = [val("b3", k, "transport_ntre") - val(a, k, "transport_ntre") for k in keys]
        ac = [val("b3", k, "correspondence_acc") - val(a, k, "correspondence_acc")
              for k in keys]
        beats[a] = {
            "primary_metric_mean_delta": mean(v),
            "primary_metric_wins_out_of_12": int(sum(x < 0 for x in v)),
            "warp_mean_delta": mean(w), "warp_wins_out_of_12": int(sum(x < 0 for x in w)),
            "transport_mean_delta": mean(t),
            "transport_wins_out_of_12": int(sum(x < 0 for x in t)),
            "acc_mean_delta": mean(ac), "acc_wins_out_of_12": int(sum(x > 0 for x in ac)),
            "beats_on_primary_metric": bool(mean(v) < 0),
        }

    part_a = bool((acc_gain >= 0.01 or transp_rel_gain >= 0.03)
                  and warp_rel <= 0.02)
    part_b = bool(beats["b1"]["beats_on_primary_metric"]
                  and beats["b2"]["beats_on_primary_metric"])

    verdict = {
        "declared_before_pilot": {
            "source_a": "configs/p5_cost.yaml::pilot_continue_rule",
            "source_b": "AggReg_P5_WorkBuddy_Prompt.txt L93-95",
            "part_a_vs_b0": {
                "acc_abs_gain": acc_gain, "acc_threshold": 0.01,
                "transport_relative_gain": transp_rel_gain,
                "transport_threshold": 0.03,
                "warp_relative_change": warp_rel, "warp_limit": 0.02,
                "met": part_a},
            "part_b_vs_simplified_controls": {
                "require": "B3 must beat BOTH B1 and B2",
                "met": part_b},
        },
        "b3_vs_b0": {
            "primary_metric_mean_delta": b3["val_member_nll"] - b0["val_member_nll"],
            "warp_mean_delta": b3["warp_ntre"] - b0["warp_ntre"],
            "transport_mean_delta": b3["transport_ntre"] - b0["transport_ntre"],
            "acc_mean_delta": acc_gain,
        },
        "b3_vs_controls": beats,
        "part_a_met": part_a,
        "part_b_met": part_b,
        "full_rule_met": bool(part_a and part_b),
        "stage_D_executed": False,
        "stage_D_decision": "STOP - do not expand to seed1/seed2",
        "reason": ("B3 met the B0 engineering threshold but failed to beat B2 "
                   "on the pre-declared primary metric (0/12 tasks, +0.07408 nll), "
                   "and was worse on warp/transport/acc on 12/12 tasks. "
                   "The prompt requires stopping when B3 cannot beat B1/B2; "
                   "full negative result retained."),
        "note_on_analyze_p5.py": (
            "p5_pilot_analysis.json::continue_rule.continue_to_stage_D=true "
            "encodes ONLY part (a); it is NOT the full protocol verdict."),
        "best_arm_on_primary_metric": "b2",
        "frozen_capacity_head_unchanged": all(
            abs(val(a, k, "capacity_mae_frozen") - val("b0", k, "capacity_mae_frozen")) < 1e-12
            for a in ("b1", "b2", "b3") for k in keys),
    }

    out = {
        "root": args.root, "sources": subs, "n_pairs": len(keys),
        "arms_overall": {"b0": b0, "b1": b1, "b2": b2, "b3": b3},
        "per_task": per_task, "strata": strat_out, "verdict": verdict,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, default=str)

    print(f"pairs={len(keys)} strata=" + ", ".join(
        f"{d}:{','.join(sorted(strat_out[d]))}" for d in strat_out))
    for dim in strat_out:
        for grp in sorted(strat_out[dim]):
            b = strat_out[dim][grp]
            print(f"{dim}={grp} n={b['n_tasks']} | "
                  f"b1-b0 acc={b['delta_vs_b0']['b1']['correspondence_acc']:+.4f} "
                  f"b2-b0 acc={b['delta_vs_b0']['b2']['correspondence_acc']:+.4f} "
                  f"b3-b0 acc={b['delta_vs_b0']['b3']['correspondence_acc']:+.4f} "
                  f"b3-b2 acc={b['b3_minus_b2']['correspondence_acc']:+.4f}")
    v = verdict
    print(f"part_a={v['part_a_met']} part_b={v['part_b_met']} "
          f"full_rule={v['full_rule_met']} stage_D={v['stage_D_executed']}")
    print(f"best_arm={v['best_arm_on_primary_metric']} "
          f"frozen_capacity_unchanged={v['frozen_capacity_head_unchanged']}")
    print(f"written: {args.out}")


if __name__ == "__main__":
    main()
