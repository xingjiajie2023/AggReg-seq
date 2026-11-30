#!/usr/bin/env python
"""Scoring, tables and figures for the one-factor-at-a-time C3 scan.

This is the ONLY script in this round that opens supervision.npz. Metric
definitions are the project-locked ones:

  err_i    = ||pred_i - gt_i|| / D,   D = meta.json::diag
  plan_acc = (argmax(N*Pi, 1) == spot_of_cell_fine).mean()
  geom_acc = (nearest observable fine spot == spot_of_cell_fine).mean()

dev and embryo2 are always summarised separately. mean+-sd describes the 12
tasks of one dataset; it is NOT a training-seed or embryo replicate.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import statistics as st

import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_p3 import ntre

PARAM_ORDER = ["beta_feedback", "alpha_B2", "lam_trust", "huber_scale",
               "p3_rounds"]
LABEL = {"beta_feedback": r"$\beta_{feedback}$", "alpha_B2": r"$\alpha_{B2}$",
         "lam_trust": r"$\lambda_{trust}$", "huber_scale": r"$s_{huber}$",
         "p3_rounds": "P3 rounds"}
DS_COLOUR = {"dev": "#1f77b4", "embryo2": "#d62728"}


def load_npz(p):
    return dict(np.load(p, allow_pickle=False))


def rval(r):
    """Numeric value of a per-pair row; -1 when absent (never `or`-defaulted)."""
    v = r.get("value")
    if v is None or v == "":
        return -1.0
    return float(v)


def score_one(z, sup, meta, obs):
    pred = np.asarray(z["pred_xy_warp"], dtype=np.float64)
    gt = np.asarray(sup["gt"], dtype=np.float64)
    D = float(meta["diag"])
    err = np.linalg.norm(pred - gt, axis=1) / D
    r = ntre(pred, gt, D)
    tr = np.asarray(z.get("pred_xy_transport", np.full_like(pred, np.nan)),
                    dtype=np.float64)
    trans = (ntre(tr, gt, D)["ntre_mean"]
             if tr.shape == pred.shape and np.isfinite(tr).all() else None)
    pi = np.asarray(z.get("pi", np.array([[np.nan]])), dtype=np.float64)
    spm = np.asarray(sup["spot_of_cell_fine"])
    n_spot = int(spm.max()) + 1
    if pi.ndim == 2 and pi.shape[0] == pred.shape[0] and pi.shape[1] >= n_spot:
        plan = float(((pi * pi.shape[0]).argmax(1) == spm).mean())
    else:
        plan = None
    spot_xy = np.asarray(obs["fine_xy"], dtype=np.float64)
    d2 = ((pred[:, None, :] - spot_xy[None]) ** 2).sum(-1)
    geom = float((d2.argmin(1) == spm).mean())

    def fnum(key, default=None):
        if key not in z:
            return default
        a = np.asarray(z[key])
        if a.size == 0:
            return default
        try:
            return float(a.reshape(-1)[0])
        except Exception:
            return default

    return {"warp_ntre": r["ntre_mean"], "warp_median": r["ntre_med"],
            "warp_p90": r["p90"], "pck_0.01": r["pck_0.01"],
            "pck_0.005": float((err < 0.005).mean()),
            "plan_acc": plan, "geom_acc": geom, "transport_ntre": trans,
            "ot_calls": fnum("ot_calls"),
            "geometry_updates": fnum("geometry_updates"),
            "walltime_s": fnum("walltime_s"),
            "tail_wall_s": fnum("tail_wall_s"),
            "init_compute_s": fnum("init_compute_s"),
            "end_to_end_s": fnum("end_to_end_s"),
            "incremental_wall_s": fnum("incremental_wall_s"),
            "cache_read_s": fnum("cache_read_s"),
            "reused": bool(np.asarray(z.get("reused",
                                            np.array(False))).reshape(-1)[0])}


def read_ref(path, key, value, cols):
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if (r.get("group") or r.get("method")) != value:
                continue

            def g(k):
                try:
                    return float(r.get(k, ""))
                except Exception:
                    return None
            out[r["pair_id"]] = {c: g(c) for c in cols}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/param_case_v1.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--params-root", default=None)
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = args.out or gcfg["out"]
    proot = args.params_root or os.path.join(root, "parameters")
    fig_dir = os.path.join(root, "figures")
    pd_dir = os.path.join(root, "plot_data")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(pd_dir, exist_ok=True)

    params = gcfg["params"]
    defaults = {p: float(params[p]["default"]) for p in PARAM_ORDER}
    grids = {p: [float(v) for v in params[p]["grid"]] for p in PARAM_ORDER}

    # ---- config manifest ------------------------------------------------
    cfg_rows = list(csv.DictReader(open(os.path.join(root, "configs.csv"),
                                        encoding="utf-8")))
    cfg_meta = {r["config_id"]: r for r in cfg_rows}
    cid_param = {c: (r["param"] if r["param"] != "none" else None,
                     float(r["value"]) if r["value"] else None)
                 for c, r in cfg_meta.items()}

    # ---- score every config-task payload --------------------------------
    rows, status = [], []
    refs = {}
    for ds_name, ds_cfg in gcfg["datasets"].items():
        entries = [json.loads(l) for l in open(ds_cfg["manifest"],
                                              encoding="utf-8") if l.strip()]
        refs[ds_name] = {
            "I0": read_ref(os.path.join(
                "outputs/ntre_geometry/per_pair.csv"), "group", "I0",
                ["warp_ntre", "warp_median", "warp_p90", "pck_0.01",
                 "plan_acc", "geom_acc"]),
            "Spateo": read_ref(ds_cfg["spateo_per_pair"],
                               "group" if ds_name == "embryo2" else "method",
                               "Spateo",
                               ["warp_ntre", "warp_median", "warp_p90",
                                "pck_0.01", "plan_acc", "geom_acc"]),
        }
        for e in entries:
            pid = e["pair_id"]
            sup = dict(np.load(os.path.join(e["dir"], "supervision.npz"),
                               allow_pickle=False))
            meta = json.load(open(os.path.join(e["dir"], "meta.json")))
            obs = dict(np.load(os.path.join(e["dir"], "observation.npz")))
            for c in cfg_rows:
                cid = c["config_id"]
                p = os.path.join(proot, "predictions", cid, ds_name, pid,
                                 "predictions.npz")
                if not os.path.isfile(p):
                    status.append({"dataset": ds_name, "pair_id": pid,
                                   "config_id": cid, "state": "missing"})
                    continue
                z = load_npz(p)
                try:
                    m = score_one(z, sup, meta, obs)
                except Exception as ex:
                    status.append({"dataset": ds_name, "pair_id": pid,
                                   "config_id": cid, "state": "score_error",
                                   "note": str(ex)[:120]})
                    continue
                m.update({"dataset": ds_name, "pair_id": pid,
                          "config_id": cid, "param": c["param"],
                          "value": (float(c["value"]) if c["value"] else None),
                          "is_default": int(cid == "default"),
                          "f_tag": f"f{meta['f_fine']}-{meta['f_coarse']}",
                          "N": int(meta["n_source"]),
                          "N_tag": f"N{meta['n_source']}"})
                rows.append(m)
                status.append({"dataset": ds_name, "pair_id": pid,
                               "config_id": cid, "state": "ok"})

    if not rows:
        raise SystemExit("no scored rows")

    # ---- per-pair deltas vs default -------------------------------------
    base = {(r["dataset"], r["pair_id"]): r for r in rows if r["is_default"]}
    for r in rows:
        b = base.get((r["dataset"], r["pair_id"]))
        if not b or r["is_default"]:
            r["d_ntre"] = 0.0
            r["rel_pct"] = 0.0
            r["d_plan"] = 0.0
            r["d_geom"] = 0.0
            r["d_transport"] = 0.0
            r["verdict"] = "default"
            continue
        r["d_ntre"] = r["warp_ntre"] - b["warp_ntre"]
        r["rel_pct"] = 100.0 * r["d_ntre"] / b["warp_ntre"]
        r["d_plan"] = ((r["plan_acc"] - b["plan_acc"])
                       if None not in (r["plan_acc"], b["plan_acc"]) else None)
        r["d_geom"] = r["geom_acc"] - b["geom_acc"]
        r["d_transport"] = ((r["transport_ntre"] - b["transport_ntre"])
                            if None not in (r["transport_ntre"],
                                            b["transport_ntre"]) else None)
        r["verdict"] = ("better" if r["d_ntre"] < -1e-9
                        else ("worse" if r["d_ntre"] > 1e-9 else "same"))

    fields = ["dataset", "pair_id", "config_id", "param", "value", "is_default",
              "f_tag", "N", "N_tag", "warp_ntre", "warp_median", "warp_p90",
              "pck_0.01", "pck_0.005", "plan_acc", "geom_acc",
              "transport_ntre", "d_ntre", "rel_pct", "d_plan", "d_geom",
              "d_transport", "verdict", "ot_calls", "geometry_updates",
              "walltime_s", "tail_wall_s", "init_compute_s", "end_to_end_s",
              "incremental_wall_s", "cache_read_s", "reused"]
    with open(os.path.join(proot, "per_pair.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k))
                        for k in fields})

    with open(os.path.join(root, "status.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "pair_id", "config_id",
                                          "state", "note"])
        w.writeheader()
        for s in status:
            w.writerow({k: s.get(k, "") for k in w.fieldnames})

    # ---- reference per-pair table (never re-scored here) ----------------
    with open(os.path.join(proot, "reference_per_pair.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "pair_id", "method", "warp_ntre", "warp_median",
                    "warp_p90", "pck_0.01", "plan_acc", "geom_acc"])
        for ds_name in gcfg["datasets"]:
            pids = sorted({r["pair_id"] for r in rows if r["dataset"] == ds_name})
            for pid in pids:
                for meth in ("I0", "Spateo"):
                    v = refs[ds_name][meth].get(pid)
                    if not v:
                        continue
                    w.writerow([ds_name, pid, meth] +
                               ["" if v.get(c) is None else v.get(c)
                                for c in ("warp_ntre", "warp_median",
                                          "warp_p90", "pck_0.01", "plan_acc",
                                          "geom_acc")])

    # ---- summary --------------------------------------------------------
    def mean(vals):
        v = [x for x in vals if x is not None]
        return float(np.mean(v)) if v else None

    def sd(vals):
        v = [x for x in vals if x is not None]
        return float(np.std(v, ddof=1)) if len(v) > 1 else None

    summary = []
    for ds_name in gcfg["datasets"]:
        for c in cfg_rows:
            sub = [r for r in rows if r["dataset"] == ds_name
                   and r["config_id"] == c["config_id"]]
            if not sub:
                continue
            d = {"dataset": ds_name, "config_id": c["config_id"],
                 "param": c["param"], "value": c["value"],
                 "is_default": int(c["config_id"] == "default"),
                 "n_pairs": len(sub),
                 "n_below_0.01": sum(1 for r in sub if r["warp_ntre"] < 0.01),
                 "n_better": sum(1 for r in sub if r["verdict"] == "better"),
                 "n_worse": sum(1 for r in sub if r["verdict"] == "worse"),
                 "n_same": sum(1 for r in sub if r["verdict"] == "same")}
            for k in ("warp_ntre", "warp_median", "warp_p90", "pck_0.01",
                      "pck_0.005", "plan_acc", "geom_acc", "transport_ntre",
                      "d_ntre", "rel_pct", "d_plan", "d_geom", "d_transport",
                      "ot_calls", "geometry_updates", "walltime_s",
                      "tail_wall_s", "init_compute_s", "end_to_end_s",
                      "incremental_wall_s", "cache_read_s"):
                d[k] = mean([r[k] for r in sub])
                if k in ("warp_ntre", "plan_acc", "geom_acc",
                         "transport_ntre"):
                    d[k + "_sd"] = sd([r[k] for r in sub])
            d["n_reused"] = sum(1 for r in sub if r["reused"])
            summary.append(d)

    sfields = (["dataset", "config_id", "param", "value", "is_default",
                "n_pairs", "n_reused", "warp_ntre", "warp_ntre_sd",
                "warp_median", "warp_p90", "pck_0.01", "pck_0.005",
                "plan_acc", "plan_acc_sd", "geom_acc", "geom_acc_sd",
                "transport_ntre", "transport_ntre_sd", "d_ntre", "rel_pct",
                "d_plan", "d_geom", "d_transport", "n_better", "n_worse",
                "n_same", "n_below_0.01", "ot_calls", "geometry_updates",
                "walltime_s", "tail_wall_s", "init_compute_s", "end_to_end_s",
                "incremental_wall_s", "cache_read_s"])
    with open(os.path.join(proot, "summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sfields, extrasaction="ignore")
        w.writeheader()
        for d in summary:
            w.writerow({k: ("" if d.get(k) is None else d.get(k))
                        for k in sfields})

    # ---- strata: f-tag and N -------------------------------------------
    strata = []
    for ds_name in gcfg["datasets"]:
        for c in cfg_rows:
            sub = [r for r in rows if r["dataset"] == ds_name
                   and r["config_id"] == c["config_id"]]
            for key in ("f_tag", "N_tag"):
                for lvl in sorted({r[key] for r in sub}):
                    ss = [r for r in sub if r[key] == lvl]
                    strata.append({
                        "dataset": ds_name, "config_id": c["config_id"],
                        "stratum_kind": key, "stratum": lvl, "n_pairs": len(ss),
                        "warp_ntre": mean([r["warp_ntre"] for r in ss]),
                        "plan_acc": mean([r["plan_acc"] for r in ss]),
                        "geom_acc": mean([r["geom_acc"] for r in ss]),
                        "transport_ntre": mean([r["transport_ntre"]
                                                for r in ss]),
                        "d_ntre": mean([r["d_ntre"] for r in ss]),
                    })
    with open(os.path.join(proot, "strata.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(strata[0]))
        w.writeheader()
        w.writerows(strata)

    # ---- paired effects per factor/value --------------------------------
    pairs_out = []
    for ds_name in gcfg["datasets"]:
        for p in PARAM_ORDER:
            for v in grids[p]:
                sub = [r for r in rows if r["dataset"] == ds_name
                       and r["param"] == p and abs(rval(r) - v) < 1e-12]
                is_def = abs(v - defaults[p]) < 1e-12
                if is_def:
                    bid = "default"
                    sub = [r for r in rows if r["dataset"] == ds_name
                           and r["config_id"] == bid]
                else:
                    bid = f"{p}__{v:g}".replace(".", "p").replace("-", "m")
                if not sub:
                    continue
                dd = [r["d_ntre"] for r in sub if r["d_ntre"] is not None]
                pairs_out.append({
                    "dataset": ds_name, "param": p, "value": v,
                    "config_id": bid, "is_default": int(is_def),
                    "n_pairs": len(sub),
                    "mean_d_ntre": mean(dd),
                    "median_d_ntre": (float(np.median(dd)) if dd else None),
                    "sd_d_ntre": sd(dd),
                    "n_better": sum(1 for x in dd if x < -1e-9),
                    "n_worse": sum(1 for x in dd if x > 1e-9),
                    "n_same": sum(1 for x in dd if abs(x) <= 1e-9),
                    "mean_d_plan": mean([r["d_plan"] for r in sub
                                         if r["d_plan"] is not None]),
                    "mean_d_geom": mean([r["d_geom"] for r in sub
                                         if r["d_geom"] is not None]),
                    "mean_d_transport": mean([r["d_transport"] for r in sub
                                              if r["d_transport"] is not None]),
                    "warp_ntre": mean([r["warp_ntre"] for r in sub]),
                    "plan_acc": mean([r["plan_acc"] for r in sub
                                      if r["plan_acc"] is not None]),
                    "geom_acc": mean([r["geom_acc"] for r in sub]),
                    "transport_ntre": mean([r["transport_ntre"] for r in sub
                                            if r["transport_ntre"] is not None]),
                    "ot_calls": mean([r["ot_calls"] for r in sub]),
                    "end_to_end_s": mean([r["end_to_end_s"] for r in sub]),
                })
    with open(os.path.join(root, "paired_effects.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs_out[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(pairs_out)

    # ---- plotting data -------------------------------------------------
    curv = []
    for ds_name in gcfg["datasets"]:
        for p in PARAM_ORDER:
            for v in grids[p]:
                is_def_v = abs(v - defaults[p]) < 1e-12
                sub = [r for r in rows if r["dataset"] == ds_name and
                       ((r["is_default"] if is_def_v else
                         (r["param"] == p
                          and abs(rval(r) - v) < 1e-12)))]
                if not sub:
                    continue
                curv.append({
                    "dataset": ds_name, "param": p, "value": v,
                    "is_default": int(is_def_v),
                    "warp_ntre": mean([r["warp_ntre"] for r in sub]),
                    "warp_sd": sd([r["warp_ntre"] for r in sub]),
                    "plan_acc": mean([r["plan_acc"] for r in sub
                                      if r["plan_acc"] is not None]),
                    "plan_acc_sd": sd([r["plan_acc"] for r in sub
                                       if r["plan_acc"] is not None]),
                    "geom_acc": mean([r["geom_acc"] for r in sub]),
                    "transport_ntre": mean([r["transport_ntre"] for r in sub
                                            if r["transport_ntre"] is not None]),
                    "ot_calls": mean([r["ot_calls"] for r in sub]),
                    "end_to_end_s": mean([r["end_to_end_s"] for r in sub]),
                })
    with open(os.path.join(pd_dir, "curves.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(curv[0]))
        w.writeheader()
        w.writerows(curv)

    # ---- FIGURE 1: 5 x 2 sensitivity ------------------------------------
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5,
                         "axes.labelsize": 8})
    fig, axes = plt.subplots(2, len(PARAM_ORDER), figsize=(13.2, 5.4),
                             squeeze=False)
    for j, p in enumerate(PARAM_ORDER):
        for i, key in enumerate(("warp_ntre", "plan_acc")):
            ax = axes[i][j]
            for ds_name in gcfg["datasets"]:
                sub = sorted([c for c in curv
                              if c["dataset"] == ds_name
                              and c["param"] == p],
                             key=lambda c: c["value"])
                xs = [c["value"] for c in sub]
                ys = [c[key] for c in sub]
                es = [c["warp_sd" if key == "warp_ntre" else "plan_acc_sd"]
                      for c in sub]
                ax.plot(xs, ys, "-o", ms=4, lw=1.5,
                        color=DS_COLOUR[ds_name], label=ds_name)
                lo = [y - (e or 0) for y, e in zip(ys, es)]
                hi = [y + (e or 0) for y, e in zip(ys, es)]
                ax.fill_between(xs, lo, hi, color=DS_COLOUR[ds_name],
                                alpha=0.10, lw=0, zorder=0)
                ax.axvline(defaults[p], color=DS_COLOUR[ds_name], ls=":",
                           lw=0.9, alpha=0.8)
            if p == "lam_trust":
                ax.set_xscale("log")
            if p == "p3_rounds":
                ax.set_xticks(sorted({c["value"] for c in curv
                                      if c["param"] == p}))
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(LABEL[p])
            if j == 0:
                ax.set_ylabel("warp nTRE" if i == 0 else "plan accuracy")
            else:
                ax.tick_params(labelleft=True)
            if i == 1:
                vals = [c[key] for c in curv
                        if c["param"] == p and c[key] is not None]
                if vals:
                    lo_, hi_ = min(vals), max(vals)
                    m_ = 0.06 * max(hi_ - lo_, 0.02)
                    ax.set_ylim(lo_ - m_, hi_ + m_)
    axes[0][0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("One-factor-at-a-time sensitivity around the frozen C3 "
                 "(shaded = +-1 sd over 12 tasks; dotted = default)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {}), ("svg", {})):
        fig.savefig(os.path.join(fig_dir, f"fig1_sensitivity.{ext}"), **kw)
    plt.close(fig)

    # ---- FIGURE 2: transport + cost -------------------------------------
    fig, axes = plt.subplots(2, len(PARAM_ORDER), figsize=(13.2, 5.0),
                             squeeze=False)
    for j, p in enumerate(PARAM_ORDER):
        for ds_name in gcfg["datasets"]:
            sub = sorted([c for c in curv if c["dataset"] == ds_name
                          and c["param"] == p], key=lambda c: c["value"])
            xs = [c["value"] for c in sub]
            axes[0][j].plot(xs, [c["transport_ntre"] for c in sub], "-o", ms=3.5,
                            color=DS_COLOUR[ds_name], label=ds_name)
            # the default row is a CACHE REUSE, so its wall-clock is not
            # comparable with the freshly inferred scan points: cost is drawn
            # on the non-default points only, with the level marked.
            xs2 = [c["value"] for c in sub if not c["is_default"]]
            ys2 = [c["end_to_end_s"] for c in sub if not c["is_default"]]
            axes[1][j].plot(xs2, ys2, "-s", ms=3.5,
                            color=DS_COLOUR[ds_name], label=ds_name)
            if ys2:
                axes[1][j].axhline(float(np.median(ys2)),
                                   color=DS_COLOUR[ds_name], ls=":", lw=0.8,
                                   alpha=0.7)
        for i in (0, 1):
            if p == "lam_trust":
                axes[i][j].set_xscale("log")
            if p == "p3_rounds":
                axes[i][j].set_xticks(sorted({c["value"] for c in curv
                                              if c["param"] == p}))
            axes[i][j].axvline(defaults[p], color="k", ls=":", lw=0.8)
            axes[i][j].grid(alpha=0.25)
        axes[0][j].set_title(LABEL[p])
        if j == 0:
            axes[0][j].set_ylabel("transport nTRE")
            axes[1][j].set_ylabel("end-to-end s (fresh runs)")
    axes[0][0].legend(fontsize=7, frameon=False)
    fig.suptitle("Supplementary: transport error and cost under the same scan")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {}), ("svg", {})):
        fig.savefig(os.path.join(fig_dir, f"fig2_transport_cost.{ext}"), **kw)
    plt.close(fig)

    # ---- FIGURE 3: rounds vs actual OT count ---------------------------
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
    for ds_name in gcfg["datasets"]:
        sub = sorted([c for c in curv if c["dataset"] == ds_name
                      and c["param"] == "p3_rounds"], key=lambda c: c["value"])
        ot = [c["ot_calls"] for c in sub]
        ax[0].plot(ot, [c["warp_ntre"] for c in sub], "-o", ms=4,
                   color=DS_COLOUR[ds_name], label=ds_name)
        ax[1].plot(ot, [c["plan_acc"] for c in sub], "-o", ms=4,
                   color=DS_COLOUR[ds_name], label=ds_name)
        for a in ax:
            a.grid(alpha=0.25)
    ax[0].set_xlabel("actual OT calls (3 warm start + p3_rounds)")
    ax[0].set_ylabel("warp nTRE")
    ax[1].set_xlabel("actual OT calls")
    ax[1].set_ylabel("plan accuracy")
    ax[0].legend(fontsize=7, frameon=False)
    fig.suptitle("Rounds: accuracy against measured OT budget")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext, kw in (("png", {"dpi": 300}), ("pdf", {}), ("svg", {})):
        fig.savefig(os.path.join(fig_dir, f"fig3_rounds_ot.{ext}"), **kw)
    plt.close(fig)

    # ---- console -------------------------------------------------------
    for ds_name in gcfg["datasets"]:
        print(f"== {ds_name}")
        for d in [s for s in summary if s["dataset"] == ds_name]:
            print("  %-18s ntre=%.6f (sd %.6f) plan=%.4f geom=%.4f "
                  "tr=%.6f ot=%s e2e=%.2f rel=%s b/w=%d/%d"
                  % (d["config_id"], d["warp_ntre"], d["warp_ntre_sd"] or 0,
                     d["plan_acc"] or 0, d["geom_acc"] or 0,
                     d["transport_ntre"] or 0, d["ot_calls"],
                     d["end_to_end_s"] or 0,
                     "NA" if d["rel_pct"] is None else "%+.2f" % d["rel_pct"],
                     d["n_better"], d["n_worse"]))
    print("rows", len(rows), "status", len(status))


if __name__ == "__main__":
    main()
