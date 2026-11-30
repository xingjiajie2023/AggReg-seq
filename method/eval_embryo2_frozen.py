#!/usr/bin/env python
"""Unified scorer for the embryo2-frozen five-group test (ONLY truth reader).

Same nTRE definition and normaliser as the dev evaluation
(`eval_p3.py::ntre`, D = the NEW pair's meta.json::diag), same effective cell
set (all N source cells), same per-task averaging.

  R2 / R1 / C0 / I0 come from run_embryo2_frozen.py payloads.
  Spateo comes from its own env run (coordinates + its own correspondence);
  its plan_* metrics are NA by contract (morpho_align matrix is not a Pi plan).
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
from eval_ntre_geometry import score_group

GROUPS = ("R2", "R1", "C0", "I0", "Spateo")
COLORS = {"R2": "#2ca02c", "R1": "#ff7f0e", "C0": "#1f77b4",
          "I0": "#8c8c8c", "Spateo": "#d62728"}


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})


def spateo_payload(pid, base_dir, obs):
    """Wrap Spateo outputs in the same payload schema as the other groups."""
    npz = os.path.join(base_dir, pid, "spateo_align_spatial.npy")
    res_p = os.path.join(base_dir, pid, "result.json")
    res = json.load(open(res_p, encoding="utf-8")) if os.path.isfile(res_p) else {}
    p = {"pred_xy_warp": np.load(npz).astype(np.float64),
         "pred_xy_transport": np.full((np.load(npz).shape[0], 2), np.nan),
         "pi": np.array([[np.nan]]), "coord_diag": obs["coord_diag"],
         "mask": np.ones(np.load(npz).shape[0], dtype=bool),
         "ot_calls": np.array([np.nan]),
         "geometry_updates": np.array([np.nan]),
         "walltime_s": np.array([res.get("end_to_end_wall_s", np.nan)]),
         "end_to_end_s": np.array([res.get("end_to_end_wall_s", np.nan)]),
         "backtracks": np.array([0]),
         "lambda_anchor": np.array([np.nan])}
    return p, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/embryo2_frozen.yaml")
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    inputs = cfg["out_inputs"]
    # run_embryo2_frozen writes <out_root>/predictions/<group>/<pair>/...,
    # and <out_root> is cfg["out_predictions"], so payloads live one level deeper.
    pred_root = os.path.join(cfg["out_predictions"], "predictions")
    sp_root = cfg["spateo_out"]
    out = cfg["out_root"]

    entries = [json.loads(l) for l in open(os.path.join(inputs, "manifest.jsonl"),
                                          encoding="utf-8") if l.strip()]
    rows, traj, missing = [], [], []
    for e in entries:
        pid, d = e["pair_id"], e["dir"]
        sup = dict(np.load(os.path.join(d, "supervision.npz")))
        obs = dict(np.load(os.path.join(d, "observation.npz")))
        spot_xy = np.asarray(obs["fine_xy"], dtype=float)
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        for g in ("R2", "R1", "C0", "I0"):
            p = os.path.join(pred_root, g, pid, "predictions.npz")
            if not os.path.isfile(p):
                missing.append((g, pid))
                continue
            z = dict(np.load(p, allow_pickle=False))
            rows.append(score_group(z, sup, spot_xy, pid, g))
        p = os.path.join(sp_root, pid, "spateo_align_spatial.npy")
        if not os.path.isfile(p):
            missing.append(("Spateo", pid))
        else:
            z, res = spateo_payload(pid, sp_root,
                                    {"coord_diag": np.array([meta["diag"]])})
            r = score_group(z, sup, spot_xy, pid, "Spateo")
            r["spateo_corr_acc"] = res.get("correspondence_acc")
            r["spateo_status"] = res.get("status")
            # no Pi-convention plan and no OT/geometry counters for this method
            r["ot_calls"] = r["geometry_updates"] = None
            rows.append(r)
    if missing:
        raise SystemExit(f"missing predictions: {missing}")

    idx = {(r["group"], r["pair_id"]): r for r in rows}
    v = lambda g, p, k: idx[(g, p)].get(k)

    # strata tags
    for r in rows:
        pid = r["pair_id"]
        r["N_tag"] = "N" + pid.split("_n")[1].split("_")[0]
        r["f_tag"] = "f" + pid.split("_f")[1].split("-")[0] + "-" + \
            pid.split("-")[1].split("_")[0]
        for ref in ("R2", "R1", "C0", "I0", "Spateo"):
            vv = v(ref, pid, "warp_ntre")
            r[f"delta_vs_{ref}"] = (r["warp_ntre"] - vv) if vv is not None else None

    pp_fields = ["group", "pair_id", "N_tag", "f_tag", "N", "warp_ntre",
                 "warp_median", "warp_p90", "pck_0.01", "transport_ntre",
                 "plan_acc", "geom_acc", "ot_calls", "ot_calls_cumulative",
                 "geometry_updates", "walltime_s", "end_to_end_s",
                 "spateo_corr_acc",
                 "delta_vs_R2", "delta_vs_R1", "delta_vs_C0", "delta_vs_I0",
                 "delta_vs_Spateo"]
    write_csv(os.path.join(out, "per_pair.csv"),
              sorted(rows, key=lambda r: (GROUPS.index(r["group"]), r["pair_id"])),
              pp_fields)

    num = ("warp_ntre", "warp_median", "warp_p90", "pck_0.01",
           "transport_ntre", "plan_acc", "geom_acc", "ot_calls",
           "ot_calls_cumulative", "geometry_updates", "end_to_end_s")
    summary, strata = [], []
    for g in GROUPS:
        rr = [r for r in rows if r["group"] == g]
        s = {"group": g, "n_pairs": len(rr)}
        for k in num:
            vv = [r[k] for r in rr if r.get(k) is not None]
            s[k] = float(np.mean(vv)) if vv else None
            s[k + "_sd"] = float(np.std(vv, ddof=1)) if len(vv) > 1 else None
        s["n_below_0.01"] = int(sum(1 for r in rr if r["warp_ntre"] < 0.01))
        summary.append(s)
        for key in ("N1024", "N512", "N256", "f4-8", "f8-16"):
            sub = [r for r in rr if key in (r["N_tag"], r["f_tag"])]
            if not sub:
                continue
            strata.append({"group": g, "stratum": key, "n": len(sub),
                           "warp_ntre": float(np.mean([r["warp_ntre"] for r in sub])),
                           "pck_0.01": float(np.mean([r["pck_0.01"] for r in sub])),
                           "plan_acc": (float(np.mean([r["plan_acc"] for r in sub
                                                       if r["plan_acc"] is not None]))
                                        if any(r["plan_acc"] is not None for r in sub)
                                        else None),
                           "geom_acc": float(np.mean([r["geom_acc"] for r in sub]))})
    su_fields = ["group", "n_pairs"]
    for k in num:
        su_fields += [k, k + "_sd"]
    su_fields += ["n_below_0.01"]
    write_csv(os.path.join(out, "summary.csv"), summary, su_fields)
    write_csv(os.path.join(out, "strata.csv"), strata,
              ["group", "stratum", "n", "warp_ntre", "pck_0.01", "plan_acc",
               "geom_acc"])

    # ---------------- markdown -------------------------------------------
    def f4(x):
        return "NA" if x is None else f"{x:.6f}"

    def f3(x):
        return "NA" if x is None else f"{x:.4f}"

    md = ["| 组 | warp nTRE | median | p90 | PCK@1% | geom_acc | plan acc | transport nTRE | 端到端(s) | <0.01 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for s in summary:
        md.append(f"| {s['group']} | {f4(s['warp_ntre'])} | {f4(s['warp_median'])} | "
                  f"{f4(s['warp_p90'])} | {f3(s['pck_0.01'])} | {f3(s['geom_acc'])} | "
                  f"{f3(s['plan_acc'])} | {f4(s['transport_ntre'])} | "
                  f"{f3(s['end_to_end_s'])} | {s['n_below_0.01']}/12 |")
    open(os.path.join(out, "summary.md"), "w", encoding="utf-8").write(
        "\n".join(md) + "\n")

    # ---------------- figures --------------------------------------------
    pairs = [e["pair_id"] for e in entries]
    xs = np.arange(len(pairs))
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4),
                             gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    wid = 0.16
    for j, g in enumerate(GROUPS):
        ax.bar(xs + (j - 2) * wid, [v(g, p, "warp_ntre") for p in pairs], wid,
               label=g, color=COLORS[g], alpha=0.9)
    ax.axhline(0.01, color="black", ls="--", lw=1.2, label="0.01")
    ax.set_xticks(xs)
    ax.set_xticklabels([p.replace("emb2_", "") for p in pairs], rotation=60,
                       ha="right", fontsize=7)
    ax.set_ylabel("warp nTRE (lower is better)")
    ax.set_title("embryo2 frozen test: per-pair warp nTRE (12 new tasks)")
    ax.legend(ncol=5, fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    ax = axes[1]
    means = [next(s["warp_ntre"] for s in summary if s["group"] == g) for g in GROUPS]
    ax.bar(range(len(GROUPS)), means, color=[COLORS[g] for g in GROUPS], alpha=0.9)
    ax.axhline(0.01, color="black", ls="--", lw=1.2)
    for i, m in enumerate(means):
        ax.text(i, m, f"{m:.5f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(GROUPS)
    ax.set_ylabel("mean warp nTRE")
    ax.set_title("mean over 12 tasks")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "fig1_embryo2_ntre.png"), dpi=150)
    plt.close(fig)

    # PCK / correspondence panel
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    metrics = [("pck_0.01", "PCK@1%"), ("geom_acc", "geom_acc"),
               ("plan_acc", "plan acc")]
    wid = 0.25
    for j, (k, lab) in enumerate(metrics):
        vals = []
        for g in GROUPS:
            vv = [r[k] for r in rows if r["group"] == g and r.get(k) is not None]
            vals.append(float(np.mean(vv)) if vv else np.nan)
        ax.bar(np.arange(len(GROUPS)) + (j - 1) * wid, vals, wid, label=lab)
    ax.set_xticks(range(len(GROUPS)))
    ax.set_xticklabels(GROUPS)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("score")
    ax.set_title("embryo2: position / correspondence metrics (plan acc NA for I0 & Spateo)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "fig2_embryo2_pck.png"), dpi=150)
    plt.close(fig)

    # overlay: representatives fixed by R2 error min / median / max
    r2 = sorted([r for r in rows if r["group"] == "R2"],
                key=lambda r: r["warp_ntre"])
    picks = [r2[0], r2[len(r2) // 2], r2[-1]]
    labels = ["R2 best", "R2 median", "R2 worst"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    for ax, r, lab in zip(axes, picks, labels):
        pid, d = r["pair_id"], next(e["dir"] for e in entries if e["pair_id"] == pid)
        sup = dict(np.load(os.path.join(d, "supervision.npz")))
        obs = dict(np.load(os.path.join(d, "observation.npz")))
        sp = np.asarray(obs["fine_xy"], dtype=float)
        gt = sup["gt"]
        ax.scatter(sp[:, 0], sp[:, 1], s=10, c="#e6e6e6", label="fine spots")
        ax.scatter(gt[:, 0], gt[:, 1], s=2.5, c="#8a8a8a", alpha=0.45,
                   label="gt (scoring only)")
        for g, mk, sz in (("I0", "x", 14), ("R1", "s", 10), ("R2", "+", 22)):
            z = dict(np.load(os.path.join(pred_root, g, pid, "predictions.npz"),
                             allow_pickle=False))
            xy = np.asarray(z["pred_xy_warp"], dtype=float)
            sub = xy[::max(1, len(xy) // 400)]
            ax.scatter(sub[:, 0], sub[:, 1], s=sz, marker=mk, c=COLORS[g],
                       linewidths=0.8, alpha=0.85, label=g)
        sp_p = os.path.join(sp_root, pid, "spateo_align_spatial.npy")
        if os.path.isfile(sp_p):
            xy = np.load(sp_p).astype(float)
            ax.scatter(xy[::max(1, len(xy) // 400), 0],
                       xy[::max(1, len(xy) // 400), 1], s=13, marker="^",
                       c=COLORS["Spateo"], linewidths=0.8, alpha=0.85)
        ax.set_title(f"{lab}: {pid.replace('emb2_', '')}\n"
                     f"R2 nTRE={r['warp_ntre']:.4f}")
        ax.set_aspect("equal", adjustable="datalim")
        ax.legend(fontsize=6)
        ax.grid(alpha=0.2)
    fig.suptitle("Registration overlay (representatives fixed by R2 error min/median/max)")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "figures", "fig3_embryo2_overlay.png"), dpi=150)
    plt.close(fig)

    rep = {"groups": summary, "n_pairs": len(entries), "strata": strata,
           "truth_read_here_only": True}
    json.dump(rep, open(os.path.join(out, "eval_summary.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1,
              default=str)
    print(open(os.path.join(out, "summary.md"), encoding="utf-8").read())
    print("EMBRYO2_EVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
