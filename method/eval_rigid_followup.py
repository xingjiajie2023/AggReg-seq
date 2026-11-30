#!/usr/bin/env python
"""Unified scorer for the R2 / C0 rigid follow-up (ONLY script reading truth).

Reads G0 / G3 / R1 from outputs/ntre_geometry (read-only, not recomputed) and
R2 / C0 from outputs/rigid_followup, scores all five under the SAME nTRE
definition (eval_p3.py::ntre, D = meta.diag) and writes:

  per_pair.csv     5 groups x 12 pairs
  summary.csv      5 rows
  deltas.csv       R2 vs G3, C0 vs R1, both vs G0
  summary.md       markdown table (same numbers as the report)
  fig_rigid_followup.png
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_ntre_geometry import score_group

GROUPS = ("G0", "G3", "R1", "R2", "C0")


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/rigid_followup")
    ap.add_argument("--geometry-root", default="outputs/ntre_geometry")
    ap.add_argument("--manifest",
                    default="outputs/manifests_shift_v0/shift_val.jsonl")
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--p3-cache-root",
                    default="outputs/p3/main/a0_capacity/seed0/"
                            "shared_transform_multiview")
    args = ap.parse_args()
    out, gro = args.out, args.geometry_root

    entries = [json.loads(l) for l in open(args.manifest, encoding="utf-8")
               if l.strip()]
    if args.pairs != "all":
        want = set(args.pairs.split(","))
        entries = [e for e in entries if e["pair_id"] in want]
    rows, missing = [], []
    for e in entries:
        pid, d = e["pair_id"], e["dir"]
        sup = dict(np.load(os.path.join(d, "supervision.npz")))
        obs = np.load(os.path.join(d, "observation.npz"))
        spot_xy = np.asarray(obs["fine_xy"], dtype=float)
        for g in GROUPS:
            root = gro if g in ("G0", "G3", "R1") else out
            p = os.path.join(root, "predictions", g, pid, "predictions.npz")
            if not os.path.isfile(p):
                missing.append((g, pid))
                continue
            rows.append(score_group(dict(np.load(p, allow_pickle=False)),
                                    sup, spot_xy, pid, g))
    if missing:
        raise SystemExit(f"missing predictions: {missing}")

    idx = {(r["group"], r["pair_id"]): r for r in rows}

    def val(g, pid, k):
        return idx[(g, pid)].get(k)

    # ---- per-pair deltas -------------------------------------------------
    for r in rows:
        pid = r["pair_id"]
        for ref in ("G0", "G3", "R1"):
            v = val(ref, pid, "warp_ntre")
            r[f"delta_vs_{ref}"] = (r["warp_ntre"] - v) if v is not None else None
        r["delta_planacc_vs_G3"] = (r["plan_acc"] - val("G3", pid, "plan_acc")
                                    if r["plan_acc"] is not None else None)
        r["delta_planacc_vs_R1"] = (r["plan_acc"] - val("R1", pid, "plan_acc")
                                    if r["plan_acc"] is not None else None)

    pp_fields = ["group", "pair_id", "N", "warp_ntre", "warp_median", "warp_p90",
                 "pck_0.01", "transport_ntre", "plan_acc", "geom_acc",
                 "ot_calls", "ot_calls_cumulative", "geometry_updates",
                 "backtracks", "walltime_s", "end_to_end_s", "lambda_anchor",
                 "delta_vs_G0", "delta_vs_G3", "delta_vs_R1",
                 "delta_planacc_vs_G3", "delta_planacc_vs_R1"]
    write_csv(os.path.join(out, "per_pair.csv"),
              sorted(rows, key=lambda r: (GROUPS.index(r["group"]), r["pair_id"])),
              pp_fields)

    # ---- plan-freeze audit: R2 must carry G3's plan, C0 P3's plan --------
    audit = []
    for e in entries:
        pid = e["pair_id"]
        g3 = dict(np.load(os.path.join(gro, "predictions", "G3", pid,
                                       "predictions.npz"), allow_pickle=False))
        r2 = dict(np.load(os.path.join(out, "predictions", "R2", pid,
                                       "predictions.npz"), allow_pickle=False))
        p3p = os.path.join(args.p3_cache_root, pid, "predictions.npz")
        p3 = dict(np.load(p3p, allow_pickle=False))
        c0 = dict(np.load(os.path.join(out, "predictions", "C0", pid,
                                       "predictions.npz"), allow_pickle=False))
        audit.append({
            "pair_id": pid,
            "R2_pi_identical_to_G3": bool(np.array_equal(r2["pi"], g3["pi"])),
            "R2_pi_coarse_identical_to_G3":
                bool(np.array_equal(r2["pi_coarse"], g3["pi_coarse"])),
            "R2_transport_identical_to_G3":
                bool(np.array_equal(r2["pred_xy_transport"],
                                    g3["pred_xy_transport"])),
            "C0_pi_identical_to_P3": bool(np.array_equal(c0["pi"], p3["pi"])),
            "C0_pi_coarse_identical_to_P3":
                bool(np.array_equal(c0["pi_coarse"], p3["pi_coarse"])),
            "C0_transport_identical_to_P3":
                bool(np.array_equal(c0["pred_xy_transport"],
                                    p3["pred_xy_transport"])),
            "R2_new_ot_calls": int(np.asarray(r2["ot_calls"]).reshape(-1)[0]),
            "C0_new_ot_calls": int(np.asarray(c0["ot_calls"]).reshape(-1)[0]),
        })
    audit_ok = all(all(v for k, v in a.items() if isinstance(v, bool))
                   for a in audit)
    json.dump({"all_pass": audit_ok, "pairs": audit},
              open(os.path.join(out, "plan_freeze_audit.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)

    # ---- summary ---------------------------------------------------------
    num = ("warp_ntre", "warp_median", "warp_p90", "pck_0.01",
           "transport_ntre", "plan_acc", "geom_acc", "ot_calls",
           "ot_calls_cumulative", "geometry_updates", "backtracks",
           "walltime_s", "end_to_end_s")
    summary = []
    for g in GROUPS:
        rr = [r for r in rows if r["group"] == g]
        s = {"group": g, "n_pairs": len(rr)}
        for k in num:
            v = [r[k] for r in rr if r.get(k) is not None]
            s[k] = float(np.mean(v)) if v else None
        s["n_below_0.01"] = int(sum(1 for r in rr if r["warp_ntre"] < 0.01))
        for ref in ("G0", "G3", "R1"):
            d = [r[f"delta_vs_{ref}"] for r in rr
                 if r.get(f"delta_vs_{ref}") is not None]
            s[f"mean_delta_vs_{ref}"] = float(np.mean(d)) if d else None
            s[f"n_better_vs_{ref}"] = int(sum(1 for x in d if x < 0)) if d else None
        summary.append(s)
    su_fields = ["group", "n_pairs", *num, "n_below_0.01",
                 "mean_delta_vs_G0", "n_better_vs_G0",
                 "mean_delta_vs_G3", "n_better_vs_G3",
                 "mean_delta_vs_R1", "n_better_vs_R1"]
    write_csv(os.path.join(out, "summary.csv"), summary, su_fields)

    # ---- explicit chain deltas ------------------------------------------
    deltas = []
    for pid in sorted({r["pair_id"] for r in rows}):
        deltas.append({
            "pair_id": pid,
            "G0": val("G0", pid, "warp_ntre"), "G3": val("G3", pid, "warp_ntre"),
            "R1": val("R1", pid, "warp_ntre"), "R2": val("R2", pid, "warp_ntre"),
            "C0": val("C0", pid, "warp_ntre"),
            "R2_minus_G3": val("R2", pid, "warp_ntre") - val("G3", pid, "warp_ntre"),
            "C0_minus_R1": val("C0", pid, "warp_ntre") - val("R1", pid, "warp_ntre"),
            "G3_plan_acc": val("G3", pid, "plan_acc"),
            "R2_plan_acc": val("R2", pid, "plan_acc"),
            "R1_plan_acc": val("R1", pid, "plan_acc"),
            "C0_plan_acc": val("C0", pid, "plan_acc"),
            "R2_geom_acc": val("R2", pid, "geom_acc"),
            "C0_geom_acc": val("C0", pid, "geom_acc"),
        })
    d_fields = ["pair_id", "G0", "G3", "R1", "R2", "C0", "R2_minus_G3",
                "C0_minus_R1", "G3_plan_acc", "R2_plan_acc", "R1_plan_acc",
                "C0_plan_acc", "R2_geom_acc", "C0_geom_acc"]
    write_csv(os.path.join(out, "deltas.csv"), deltas, d_fields)

    # ---- markdown --------------------------------------------------------
    def f4(x):
        return "NA" if x is None else f"{x:.6f}"

    def f3(x):
        return "NA" if x is None else f"{x:.4f}"

    md = ["| 组 | 状态 | warp nTRE | median | p90 | PCK@1% | transport | plan acc | geom acc | OT | 几何更新 | 端到端(s) | <0.01 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    note = {"G0": "baseline", "G3": "前轮最佳", "R1": "G0 计划 + 刚体",
            "R2": "G3 计划 + 刚体", "C0": "P3(无B2) 计划 + 刚体"}
    for s in summary:
        md.append(
            f"| {s['group']} | {note[s['group']]} | {f4(s['warp_ntre'])} | "
            f"{f4(s['warp_median'])} | {f4(s['warp_p90'])} | {f3(s['pck_0.01'])} | "
            f"{f4(s['transport_ntre'])} | {f3(s['plan_acc'])} | "
            f"{f3(s['geom_acc'])} | {s['ot_calls']:.0f} | "
            f"{s['geometry_updates']:.0f} | {s['end_to_end_s']:.3f} | "
            f"{s['n_below_0.01']}/12 |")
    md += ["", "| 组 | vs G0 | 更好/12 | vs G3 | 更好/12 | vs R1 | 更好/12 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for s in summary:
        md.append(
            f"| {s['group']} | {f4(s['mean_delta_vs_G0'])} | {s['n_better_vs_G0']} | "
            f"{f4(s['mean_delta_vs_G3'])} | {s['n_better_vs_G3']} | "
            f"{f4(s['mean_delta_vs_R1'])} | {s['n_better_vs_R1']} |")
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write(
        "\n".join(md) + "\n")

    # ---- figure ----------------------------------------------------------
    pairs = sorted({r["pair_id"] for r in rows})
    colors = {"G0": "#d62728", "G3": "#5b2ca8", "R1": "#ff7f0e",
              "R2": "#2ca02c", "C0": "#1f77b4"}
    xs = np.arange(len(pairs))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2),
                             gridspec_kw={"width_ratios": [2.15, 1]})
    ax = axes[0]
    wid = 0.16
    for j, g in enumerate(GROUPS):
        vals = [val(g, pid, "warp_ntre") for pid in pairs]
        ax.bar(xs + (j - 2) * wid, vals, wid, label=g, color=colors[g], alpha=0.9)
    ax.axhline(0.01, color="black", ls="--", lw=1.2, label="target 0.01")
    ax.set_xticks(xs)
    ax.set_xticklabels([p.replace("shift_", "") for p in pairs],
                       rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("warp nTRE (lower is better)")
    ax.set_title("Per-pair warp nTRE: G0 / G3 / R1 / R2 / C0")
    ax.legend(ncol=6, fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    means = [next(s["warp_ntre"] for s in summary if s["group"] == g)
             for g in GROUPS]
    ax.bar(range(len(GROUPS)), means, color=[colors[g] for g in GROUPS], alpha=0.9)
    ax.axhline(0.01, color="black", ls="--", lw=1.2)
    for i, m in enumerate(means):
        ax.text(i, m, f"{m:.5f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(GROUPS)
    ax.set_ylabel("mean warp nTRE")
    ax.set_title("Dev-set mean (12 pairs)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_rigid_followup.png"), dpi=150)
    plt.close(fig)

    rep = {"groups": summary, "n_pairs": len(entries),
           "plan_freeze_audit_all_pass": audit_ok,
           "rigid_chain": {"R2_minus_G3_mean":
                           next(s["mean_delta_vs_G3"] for s in summary
                                if s["group"] == "R2"),
                           "C0_minus_R1_mean":
                           next(s["mean_delta_vs_R1"] for s in summary
                                if s["group"] == "C0")},
           "truth_read_here_only": True}
    json.dump(rep, open(os.path.join(out, "eval_summary.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1,
              default=str)
    print(open(os.path.join(out, "summary.md"), encoding="utf-8").read())
    print("EVAL_RIGID_DONE", flush=True)


if __name__ == "__main__":
    main()
