#!/usr/bin/env python
"""Unified scorer for the nTRE G0-G3 experiment.

This is the ONLY script that opens supervision.npz. All acceptance / update
decisions in run_ntre_geometry.py used observable objectives only. The step
curve is diagnostic; final results are the pre-specified pipeline outputs.

  python -u eval_ntre_geometry.py --out outputs/ntre_geometry
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_p3 import ntre

GROUPS = ("I0", "G0", "G1", "G2", "G3", "R1")
MAIN = ("G0", "G1", "G2", "G3")
NUM_FIELDS = ("warp_ntre", "warp_median", "warp_p90", "pck_0.01",
              "transport_ntre", "plan_acc", "geom_acc", "plan_row_err",
              "plan_eff_cols", "ot_calls", "ot_calls_cumulative",
              "geometry_updates", "backtracks", "walltime_s",
              "end_to_end_s", "init_compute_s", "lambda_anchor")


def _arr(p, key, default=None):
    if key not in p:
        return default
    return np.asarray(p[key])


def score_group(p, sup, spot_xy, pair_id, group):
    xy = np.asarray(p["pred_xy_warp"], dtype=np.float64)
    gt = np.asarray(sup["gt"], dtype=np.float64)
    D = float(np.asarray(p["coord_diag"]).reshape(-1)[0])
    mask = np.asarray(p["mask"]).astype(bool)
    row = {"pair_id": pair_id, "group": group, "N": int(mask.sum()),
           "D": D, "n_scored": int(mask.sum())}
    r = ntre(xy, gt, D)
    row.update({"warp_ntre": r["ntre_mean"], "warp_median": r["ntre_med"],
                "warp_p90": r["p90"], "pck_0.01": r["pck_0.01"]})
    tp = np.asarray(p["pred_xy_transport"], dtype=np.float64)
    row["transport_ntre"] = (float(ntre(tp, gt, D)["ntre_mean"])
                             if np.isfinite(tp).all() else None)
    pi = np.asarray(p["pi"], dtype=np.float64)
    if pi.shape[0] == row["N"] and np.isfinite(pi).all():
        cond = pi * row["N"]
        row["plan_acc"] = float((cond.argmax(1) ==
                                 np.asarray(sup["spot_of_cell_fine"])).mean())
        row["plan_row_err"] = float(np.abs(pi.sum(1) - 1.0 / row["N"]).max())
        ent = -(np.where(cond > 0, cond * np.log(cond + 1e-30), 0.0)).sum(1)
        row["plan_eff_cols"] = float(np.exp(ent).mean())
    else:
        row["plan_acc"] = row["plan_row_err"] = row["plan_eff_cols"] = None
    # Geometry-derived correspondence: nearest OBSERVABLE fine spot centre.
    # Explicitly a DIFFERENT quantity from the plan argmax; never mixed.
    d2 = ((xy[:, None, :] - spot_xy[None]) ** 2).sum(-1)
    row["geom_acc"] = float((d2.argmin(1) ==
                             np.asarray(sup["spot_of_cell_fine"])).mean())
    for k in ("ot_calls", "ot_calls_cumulative", "geometry_updates",
              "backtracks", "walltime_s", "end_to_end_s",
              "init_compute_s", "lambda_anchor"):
        v = _arr(p, k)
        row[k] = (float(v.reshape(-1)[0]) if v is not None and
                  np.issubdtype(v.dtype, np.number) else None)
    return row


def score_trajectory(p, sup, pair_id, group):
    gt = np.asarray(sup["gt"], dtype=np.float64)
    D = float(np.asarray(p["coord_diag"]).reshape(-1)[0])
    steps = json.loads(str(np.asarray(p["steps_json"]).item()))
    out = []
    for s in steps:
        key = f"traj_{s['index']:03d}"
        if key not in p:
            continue
        xy = np.asarray(p[key], dtype=np.float64)
        r = ntre(xy, gt, D)
        out.append({"pair_id": pair_id, "group": group,
                    "step_index": s["index"], "kind": s["kind"],
                    "nTRE": r["ntre_mean"], "pck_0.01": r["pck_0.01"],
                    "accepted": s.get("accepted"),
                    "E": s.get("E"), "E_pose": s.get("E_pose"),
                    "round": s.get("round")})
    return out


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k))
                        for k in fields})


def fig_paired(rows, out):
    pairs = sorted({r["pair_id"] for r in rows})
    xs = np.arange(len(pairs))
    colors = {"I0": "#8c8c8c", "G0": "#d62728", "G1": "#1f77b4",
              "G2": "#2ca02c", "G3": "#9467bd", "R1": "#ff7f0e"}
    fig, ax = plt.subplots(figsize=(13, 5.2))
    wid = 0.15
    for j, g in enumerate(GROUPS):
        vals = []
        for pid in pairs:
            v = [r["warp_ntre"] for r in rows
                 if r["group"] == g and r["pair_id"] == pid]
            vals.append(v[0] if v else np.nan)
        ax.bar(xs + (j - 2.5) * wid, vals, wid, label=g,
               color=colors.get(g, "#333333"), alpha=0.9)
    ax.axhline(0.01, color="black", ls="--", lw=1.2, label="target 0.01")
    ax.set_xticks(xs)
    ax.set_xticklabels([p.replace("shift_", "") for p in pairs],
                       rotation=60, ha="right", fontsize=7)
    ax.set_ylabel("warp nTRE (lower is better)")
    ax.set_title("Per-pair warp nTRE: I0 / G0 / G1 / G2 / G3 / R1")
    ax.legend(ncol=7, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig1_paired_ntre.png"), dpi=150)
    plt.close(fig)


def fig_trajectory(traj, out):
    by = defaultdict(list)
    for r in traj:
        by[(r["group"], r["step_index"])].append(r["nTRE"])
    by_kind = defaultdict(list)
    for r in traj:
        by_kind[(r["group"], r["kind"])].append(r["nTRE"])
    colors = {"I0": "#8c8c8c", "G0": "#d62728", "G1": "#1f77b4",
              "G2": "#2ca02c", "G3": "#9467bd", "R1": "#ff7f0e"}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    ax = axes[0]
    for g in GROUPS:
        pts = sorted((i, float(np.mean(v))) for (gg, i), v in by.items()
                     if gg == g)
        if not pts:
            continue
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", ms=3.5,
                label=g, color=colors.get(g), lw=1.6)
    ax.axhline(0.01, color="black", ls="--", lw=1.0, label="target 0.01")
    ax.set_xlabel("raw update step index (groups have different step counts)")
    ax.set_ylabel("mean warp nTRE over 12 dev pairs")
    ax.set_title("(a) raw step trace")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    # Semantically aligned checkpoints: this is the panel that answers
    # "at which step does a good initial pose get pulled away?".
    ax = axes[1]
    stages = [("orig", "I_orig"), ("I0", "I0"), ("native", "G0_start"),
              ("r1_fit", "r1_fit"), ("r1_post", "r1_accepted"),
              ("r2_fit", "r2_fit"), ("r2_post", "r2_accepted"),
              ("r3_fit", "r3_fit"), ("r3_post", "r3_accepted"),
              ("robust_last", "robust_5")]
    for g in ("G0", "G2", "G3"):
        xs, ys = [], []
        for i, (_, kind) in enumerate(stages):
            v = by_kind.get((g, kind))
            if v:
                xs.append(i)
                ys.append(float(np.mean(v)))
        if xs:
            ax.plot(xs, ys, "-o", ms=4.5, lw=1.9, label=g,
                    color=colors.get(g))
    i0v = by_kind.get(("G3", "I0"))
    if i0v:
        ax.axhline(float(np.mean(i0v)), color="#8c8c8c", ls=":",
                   lw=1.4, label="I0 reference")
    ax.axhline(0.01, color="black", ls="--", lw=1.0, label="target 0.01")
    ax.set_xticks(range(len(stages)))
    ax.set_xticklabels([s[0] for s in stages], rotation=45, ha="right",
                       fontsize=8)
    ax.set_ylabel("mean warp nTRE over 12 dev pairs")
    ax.set_title("(b) semantic checkpoints: the r1_fit jump")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.suptitle("nTRE vs update step (mean over all 12 pairs)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig2_trajectory_ntre.png"), dpi=150)
    plt.close(fig)


def fig_overlay(rows, preds, sups, spot_xys, out):
    """3 representatives fixed by G0 per-pair nTRE: min / median / max."""
    g0 = sorted([r for r in rows if r["group"] == "G0"],
                key=lambda r: r["warp_ntre"])
    if len(g0) < 3:
        return
    picks = [g0[0], g0[len(g0) // 2], g0[-1]]
    labels = ["G0 best", "G0 median", "G0 worst"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, r, lab in zip(axes, picks, labels):
        pid = r["pair_id"]
        gt = sups[pid]["gt"]
        sx = np.asarray(preds[("G0", pid)]["source_xy"], dtype=float)
        sp = spot_xys[pid]
        ax.scatter(sp[:, 0], sp[:, 1], s=7, c="#e6e6e6", label="fine spots")
        ax.scatter(gt[:, 0], gt[:, 1], s=2.5, c="#8a8a8a", alpha=0.45,
                   label="gt (truth, scoring only)")
        for g, c, mk, sz in (("I0", "#7a7a7a", "x", 14),
                             ("G0", "#d62728", "^", 13),
                             ("G3", "#5b2ca8", "+", 22)):
            key = (g, pid)
            if key not in preds:
                continue
            xy = np.asarray(preds[key]["pred_xy_warp"], dtype=float)
            sub = xy[::max(1, len(xy) // 400)]
            ax.scatter(sub[:, 0], sub[:, 1], s=sz, marker=mk, c=c,
                       linewidths=0.8, alpha=0.85, label=g)
        ax.set_title(f"{lab}: {pid.replace('shift_','')}\nG0 nTRE={r['warp_ntre']:.4f}")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=6, loc="best")
        ax.grid(alpha=0.2)
    fig.suptitle("Registration overlay (representatives fixed by G0 error min/median/max)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig3_overlay.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/ntre_geometry")
    ap.add_argument("--manifest", default="outputs/manifests_shift_v0/shift_val.jsonl")
    args = ap.parse_args()
    out = args.out
    entries = [json.loads(l) for l in open(args.manifest, encoding="utf-8")
               if l.strip()]
    preds, sups, spot_xys, rows, traj = {}, {}, {}, [], []
    plan_frozen = {}
    for e in entries:
        pid, d = e["pair_id"], e["dir"]
        sups[pid] = dict(np.load(os.path.join(d, "supervision.npz")))
        z = np.load(os.path.join(d, "observation.npz"))
        spot_xys[pid] = np.asarray(z["fine_xy"], dtype=float)
        for g in GROUPS:
            p = os.path.join(out, "predictions", g, pid, "predictions.npz")
            if not os.path.isfile(p):
                continue
            z2 = dict(np.load(p, allow_pickle=False))
            preds[(g, pid)] = z2
            rows.append(score_group(z2, sups[pid], spot_xys[pid], pid, g))
            traj += score_trajectory(z2, sups[pid], pid, g)
        lp = os.path.join(out, "logs", f"G1__{pid}.json")
        if os.path.isfile(lp):
            j = json.load(open(lp, encoding="utf-8"))
            plan_frozen[pid] = (j.get("plan_identical_to_G0"),
                                j.get("plan_coarse_identical_to_G0"))

    g0 = {r["pair_id"]: r["warp_ntre"] for r in rows if r["group"] == "G0"}
    i0 = {r["pair_id"]: r["warp_ntre"] for r in rows if r["group"] == "I0"}
    for r in rows:
        r["delta_vs_G0"] = (r["warp_ntre"] - g0[r["pair_id"]]
                            if r["pair_id"] in g0 else None)
        r["rel_change_vs_G0"] = (r["delta_vs_G0"] / g0[r["pair_id"]]
                                 if r["pair_id"] in g0 and g0[r["pair_id"]] else None)
        r["delta_vs_I0"] = (r["warp_ntre"] - i0[r["pair_id"]]
                            if r["pair_id"] in i0 else None)
        r["improved_vs_G0"] = (bool(r["delta_vs_G0"] < 0)
                               if r["delta_vs_G0"] is not None else None)

    pp_fields = ["group", "pair_id", "N", "D", "warp_ntre", "warp_median",
                 "warp_p90", "pck_0.01", "transport_ntre", "plan_acc",
                 "geom_acc", "plan_row_err", "plan_eff_cols", "ot_calls",
                 "ot_calls_cumulative", "geometry_updates", "backtracks",
                 "walltime_s", "end_to_end_s", "init_compute_s",
                 "lambda_anchor", "delta_vs_G0", "rel_change_vs_G0", "delta_vs_I0",
                 "improved_vs_G0"]
    write_csv(os.path.join(out, "per_pair.csv"),
              sorted(rows, key=lambda r: (GROUPS.index(r["group"]), r["pair_id"])),
              pp_fields)

    summary = []
    for g in GROUPS:
        rr = [r for r in rows if r["group"] == g]
        if not rr:
            continue
        s = {"group": g, "n_pairs": len(rr)}
        for k in NUM_FIELDS:
            v = [r[k] for r in rr if r.get(k) is not None]
            s[k] = float(np.mean(v)) if v else None
        d = [r["delta_vs_G0"] for r in rr if r["delta_vs_G0"] is not None]
        s["mean_delta_vs_G0"] = float(np.mean(d)) if d else None
        s["n_improved_vs_G0"] = int(sum(1 for x in d if x < 0))
        s["n_worse_vs_G0"] = int(sum(1 for x in d if x > 0))
        di = [r["delta_vs_I0"] for r in rr if r["delta_vs_I0"] is not None]
        s["mean_delta_vs_I0"] = float(np.mean(di)) if di else None
        summary.append(s)
    su_fields = ["group", "n_pairs", *NUM_FIELDS, "mean_delta_vs_G0",
                 "n_improved_vs_G0", "n_worse_vs_G0", "mean_delta_vs_I0"]
    write_csv(os.path.join(out, "summary.csv"), summary, su_fields)

    traj_fields = ["group", "pair_id", "step_index", "kind", "nTRE",
                   "pck_0.01", "accepted", "E", "E_pose", "round"]
    write_csv(os.path.join(out, "trajectory.csv"),
              sorted(traj, key=lambda r: (GROUPS.index(r["group"]),
                                          r["pair_id"], r["step_index"])),
              traj_fields)

    fig_paired(rows, out)
    fig_trajectory(traj, out)
    fig_overlay(rows, preds, sups, spot_xys, out)

    # ---- attribution: where does a good initial pose get worse? ----------
    by_kind = defaultdict(list)
    for r in traj:
        by_kind[(r["group"], r["kind"])].append(r["nTRE"])
    attribution = {}
    for g in ("G2", "G3"):
        kinds = []
        for (gg, k), v in by_kind.items():
            if gg == g:
                kinds.append((k, float(np.mean(v))))
        attribution[g] = sorted(kinds, key=lambda x: x[0])

    rep = {"groups": summary, "plan_frozen_check": plan_frozen,
           "attribution_mean_nTRE_by_kind": attribution,
           "n_pairs": len(entries), "out": out,
           "truth_read_here_only": True}
    json.dump(rep, open(os.path.join(out, "eval_summary.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1,
              default=str)
    print(json.dumps({"groups": {s["group"]: {
        "warp": s["warp_ntre"], "pck": s["pck_0.01"],
        "plan_acc": s["plan_acc"], "transport": s["transport_ntre"],
        "n_improved": s["n_improved_vs_G0"],
        "walltime": s["end_to_end_s"]} for s in summary},
        "plan_frozen_all_ok": all(a and b for a, b in plan_frozen.values())
        if plan_frozen else None}, indent=1))
    print("EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
