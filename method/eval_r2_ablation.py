#!/usr/bin/env python
"""Scoring / tables / figures for the R2 component ablation.

This is the ONLY script in the ablation that opens `supervision.npz` (truth).
The runner never does. Metric definitions are the project-locked ones:

  err_i   = ||pred_i - gt_i|| / D,  D = meta.json::diag
  warp_*  from `pred_xy_warp`
  plan_acc = (argmax(N*Pi, 1) == spot_of_cell_fine).mean()
  geom_acc = (nearest observable fine spot == spot_of_cell_fine).mean()

dev and embryo2 are summarised SEPARATELY; they are never pooled.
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

ARM_ORDER = ["Full_R2", "wo_B2", "wo_multiview", "wo_molecular_cost_feedback",
             "wo_MNN_init", "wo_robust_weights", "wo_pose_anchor",
             "wo_rigid_tail", "center_geometry"]
NICE = {"Full_R2": "Full R2", "wo_B2": "w/o B2",
        "wo_multiview": "w/o multi-view",
        "wo_molecular_cost_feedback": "w/o molecular\ncost feedback",
        "wo_MNN_init": "w/o MNN init", "wo_robust_weights": "w/o robust\nweights",
        "wo_pose_anchor": "w/o pose anchor",
        "wo_rigid_tail": "w/o rigid tail",
        "center_geometry": "centre-point\ngeometry", "I0": "I0 (init only)"}


def load_npz(path):
    return dict(np.load(path, allow_pickle=False))


def jsonish(v):
    if isinstance(v, np.ndarray):
        v = v.item() if v.ndim == 0 else v.tolist()
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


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
    geom = float((d2.argmin(1) == np.asarray(sup["spot_of_cell_fine"])).mean())

    def fnum(key, default=None):
        if key not in z:
            return default
        a = np.asarray(z[key])
        if a.size == 0:
            return default
        v = a.reshape(-1)[0]
        try:
            return float(v)
        except Exception:
            return default

    return {"warp_ntre": r["ntre_mean"], "warp_median": r["ntre_med"],
            "warp_p90": r["p90"], "pck_0.01": r["pck_0.01"],
            "pck_0.005": float((err < 0.005).mean()),
            "plan_acc": plan, "geom_acc": geom, "transport_ntre": trans,
            "ot_calls": fnum("ot_calls"),
            "geometry_updates": fnum("geometry_updates"),
            "walltime_s": fnum("walltime_s"),
            "end_to_end_s": fnum("end_to_end_s"),
            "init_compute_s": fnum("init_compute_s"),
            "reused": bool(np.asarray(z.get("reused",
                                            np.array(False))).reshape(-1)[0])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/r2_ablation.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--arms", default="all")
    args = ap.parse_args()
    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = args.out or gcfg["out"]
    os.makedirs(os.path.join(root, "figures"), exist_ok=True)

    arms = ARM_ORDER if args.arms == "all" else [a.strip() for a in
                                                 args.arms.split(",") if a.strip()]
    rows, audits, status = [], {}, []
    for ds_name, ds_cfg in gcfg["datasets"].items():
        entries = [json.loads(l) for l in open(ds_cfg["manifest"],
                                              encoding="utf-8") if l.strip()]
        arm_list = arms + ["I0"]
        for e in entries:
            pid, d = e["pair_id"], e["dir"]
            sup = dict(np.load(os.path.join(d, "supervision.npz")))
            meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
            obs = dict(np.load(os.path.join(d, "observation.npz")))
            for arm in arm_list:
                p = os.path.join(root, "predictions", arm, ds_name, pid,
                                 "predictions.npz")
                if not os.path.isfile(p):
                    status.append({"dataset": ds_name, "arm": arm, "pair_id": pid,
                                   "state": "missing_payload"})
                    continue
                z = load_npz(p)
                m = score_one(z, sup, meta, obs)
                m.update(dataset=ds_name, arm=arm, pair_id=pid,
                         is_reference=int(arm == "I0"),
                         f_group=("f4-8" if "_f4-8_" in pid else "f8-16"),
                         n_group=("n1024" if "_n1024_" in pid else
                                  "n512" if "_n512_" in pid else "n256"))
                rows.append(m)
                if arm != "I0":
                    audit = jsonish(z.get("audit_json", "{}"))
                    audits.setdefault((ds_name, arm), []).append(audit)
                status.append({"dataset": ds_name, "arm": arm, "pair_id": pid,
                               "state": "ok"})

    # ---- relative-to-Full columns --------------------------------------
    idx = {(r["dataset"], r["arm"], r["pair_id"]): r for r in rows}
    for r in rows:
        base = idx.get((r["dataset"], "Full_R2", r["pair_id"]))
        if base and r["arm"] not in ("Full_R2", "I0"):
            r["delta_ntre"] = r["warp_ntre"] - base["warp_ntre"]
            r["rel_pct"] = 100.0 * r["delta_ntre"] / base["warp_ntre"]
            r["plan_acc_delta"] = (None if r["plan_acc"] is None or
                                   base["plan_acc"] is None
                                   else r["plan_acc"] - base["plan_acc"])
            r["transport_delta"] = (None if r["transport_ntre"] is None or
                                    base["transport_ntre"] is None
                                    else r["transport_ntre"] - base["transport_ntre"])
        else:
            r["delta_ntre"] = 0.0 if r["arm"] == "Full_R2" else None
            r["rel_pct"] = 0.0 if r["arm"] == "Full_R2" else None
            r["plan_acc_delta"] = 0.0 if r["arm"] == "Full_R2" else None
            r["transport_delta"] = 0.0 if r["arm"] == "Full_R2" else None

    fields = ["dataset", "arm", "pair_id", "is_reference", "f_group", "n_group",
              "warp_ntre", "warp_median", "warp_p90", "pck_0.01", "pck_0.005",
              "plan_acc", "geom_acc", "transport_ntre", "ot_calls",
              "geometry_updates", "walltime_s", "end_to_end_s",
              "delta_ntre", "rel_pct", "plan_acc_delta", "transport_delta",
              "reused"]
    with open(os.path.join(root, "per_pair.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["dataset"], r["arm"], r["pair_id"])):
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})

    # ---- summary --------------------------------------------------------
    def mean(v):
        v = [x for x in v if x is not None]
        return st.mean(v) if v else None

    summary = []
    for ds_name in gcfg["datasets"]:
        for arm in (["I0"] + arms):
            sub = [r for r in rows if r["dataset"] == ds_name and r["arm"] == arm]
            if not sub:
                continue
            full = {r["pair_id"]: r for r in rows
                    if r["dataset"] == ds_name and r["arm"] == "Full_R2"}
            better = sum(1 for r in sub if r["pair_id"] in full and
                         r["warp_ntre"] < full[r["pair_id"]]["warp_ntre"])
            worse = sum(1 for r in sub if r["pair_id"] in full and
                        r["warp_ntre"] > full[r["pair_id"]]["warp_ntre"])
            tie = len(sub) - better - worse if arm != "Full_R2" else 0
            summary.append({
                "dataset": ds_name, "arm": arm, "n_pairs": len(sub),
                "warp_ntre": mean([r["warp_ntre"] for r in sub]),
                "warp_ntre_sd": float(np.std([r["warp_ntre"] for r in sub],
                                             ddof=1)),
                "warp_median": mean([r["warp_median"] for r in sub]),
                "warp_p90": mean([r["warp_p90"] for r in sub]),
                "pck_0.01": mean([r["pck_0.01"] for r in sub]),
                "pck_0.005": mean([r["pck_0.005"] for r in sub]),
                "plan_acc": mean([r["plan_acc"] for r in sub]),
                "geom_acc": mean([r["geom_acc"] for r in sub]),
                "transport_ntre": mean([r["transport_ntre"] for r in sub]),
                "ot_calls": mean([r["ot_calls"] for r in sub]),
                "geometry_updates": mean([r["geometry_updates"] for r in sub]),
                "end_to_end_s": mean([r["end_to_end_s"] for r in sub]),
                "n_below_0.01": sum(1 for r in sub if r["warp_ntre"] < 0.01),
                "n_better_than_full": better, "n_worse_than_full": worse,
                "n_tied": tie,
                "delta_ntre": mean([r["delta_ntre"] for r in sub
                                    if r["delta_ntre"] is not None]),
                "rel_pct": mean([r["rel_pct"] for r in sub
                                 if r["rel_pct"] is not None]),
                "plan_acc_delta": mean([r["plan_acc_delta"] for r in sub
                                        if r["plan_acc_delta"] is not None]),
                "transport_delta": mean([r["transport_delta"] for r in sub
                                         if r["transport_delta"] is not None]),
                "is_reference": int(arm == "I0")})
    with open(os.path.join(root, "summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        for s in summary:
            w.writerow({k: ("" if v is None else v) for k, v in s.items()})

    # ---- strata ---------------------------------------------------------
    strata = []
    for ds_name in gcfg["datasets"]:
        for arm in (["I0"] + arms):
            for key, vals in (("f_group", ["f4-8", "f8-16"]),
                              ("n_group", ["n1024", "n512", "n256"])):
                for v in vals:
                    sub = [r["warp_ntre"] for r in rows
                           if r["dataset"] == ds_name and r["arm"] == arm
                           and r[key] == v]
                    if sub:
                        strata.append(dict(dataset=ds_name, arm=arm,
                                           stratum=f"{key}:{v}",
                                           n=len(sub), warp_ntre=st.mean(sub)))
    with open(os.path.join(root, "strata.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "arm", "stratum", "n",
                                          "warp_ntre"])
        w.writeheader()
        w.writerows(strata)

    # ---- switch audit ---------------------------------------------------
    def checks_for(arm, a):
        sw = a.get("switches", {})
        so = a.get("solver", {})
        tl = a.get("tail", {})
        if arm == "Full_R2":
            return {"reused_full_r2": a.get("reused") is True}
        if arm == "wo_B2":
            return {"delta_C_absmax_eq_0": so.get("delta_C_absmax") == 0.0,
                    "delta_obj_absmax_eq_0": so.get("delta_obj_absmax") == 0.0,
                    "b2_calls_eq_0": so.get("b2_calls") == 0,
                    "b2_used_false": so.get("b2_used") is False}
        if arm == "wo_multiview":
            return {"coarse_ot_calls_eq_0": so.get("coarse_ot_calls") == 0,
                    "coarse_used_false": so.get("coarse_used") is False,
                    "fine_ot_only": so.get("ot_calls") == 6}
        if arm == "wo_molecular_cost_feedback":
            return {"feedback_used_false": so.get("molecular_feedback_used") is False,
                    "feedback_term_eq_0": so.get("feedback_term_absmax") == 0.0}
        if arm == "wo_MNN_init":
            return {"no_init_transform": a.get("init_transform_applied") is False,
                    "pose_ref_native": a.get("pose_reference") == "native_initial_pose",
                    "pose_term_active": (so.get("pose_term_max") or 0) > 0}
        if arm == "wo_robust_weights":
            return {"robust_weights_false": so.get("robust_weights") is False,
                    "huber_min_eq_1": abs((so.get("huber_min") or 0) - 1.0) < 1e-6,
                    "tail_huber_eq_1": abs((tl.get("tail_huber_min") or 0) - 1.0) < 1e-6}
        if arm == "wo_pose_anchor":
            return {"lambda_anchor_eq_0": so.get("lambda_anchor") == 0.0,
                    "pose_term_eq_0": so.get("pose_term_max") == 0.0}
        if arm == "wo_rigid_tail":
            return {"reused_g3_pose": a.get("reused") is True,
                    "no_tail_switch": sw.get("rigid_tail") is False,
                    "tail_steps_eq_0": tl.get("tail_steps") == 0}
        if arm == "center_geometry":
            return {"center_geometry_true": so.get("center_geometry") is True,
                    "backend_center": a.get("switches", {}).get(
                        "geometry_backend") == "CenterGeometry"}
        return {}

    for (ds_name, arm), lst in sorted(audits.items()):
        keys = set()
        for a in lst:
            keys |= set(checks_for(arm, a).keys())
        agg = {}
        for k in sorted(keys):
            vals = [checks_for(arm, a).get(k) for a in lst]
            agg[k] = {"n_true": sum(1 for v in vals if v is True),
                      "n_total": len(vals)}
        status.append({"dataset": ds_name, "arm": arm,
                       "pair_id": "__audit__",
                       "state": ("audit_pass" if all(
                           v["n_true"] == v["n_total"] for v in agg.values())
                           else "audit_fail")})
        audits[(ds_name, arm)] = agg

    with open(os.path.join(root, "status.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "arm", "pair_id", "state"])
        w.writeheader()
        w.writerows(status)
    with open(os.path.join(root, "switch_audit.json"), "w", encoding="utf-8") as f:
        json.dump({f"{k[0]}|{k[1]}": v for k, v in audits.items()}, f,
                  ensure_ascii=False, indent=1, default=str)

    # ---- figures --------------------------------------------------------
    palette = plt.cm.tab10(np.linspace(0, 1, 10))[:9]
    colours = {a: palette[i % len(palette)] for i, a in enumerate(ARM_ORDER)}
    for i, a in enumerate(x for x in arms if x not in colours):
        colours[a] = palette[i % len(palette)]
    colours["I0"] = (0.15, 0.15, 0.15)
    dss = list(gcfg["datasets"])
    fig, axes = plt.subplots(1, len(dss), figsize=(6.4 * len(dss), 4.2))
    axes = np.atleast_1d(axes)
    for ax, ds_name in zip(axes, dss):
        pids = sorted({r["pair_id"] for r in rows if r["dataset"] == ds_name})
        xs = np.arange(len(pids))
        for arm in arms:
            ys = [next((r["warp_ntre"] for r in rows if r["dataset"] == ds_name
                        and r["arm"] == arm and r["pair_id"] == p), np.nan)
                  for p in pids]
            ax.plot(xs, ys, "-o", ms=3.5, lw=(2.4 if arm == "Full_R2" else 1.0),
                    color=colours[arm], alpha=(1.0 if arm == "Full_R2" else 0.8),
                    label=NICE.get(arm, arm).replace("\n", " "))
        ax.set_xticks(xs)
        ax.set_xticklabels([p.replace("shift_", "").replace("emb2_", "")
                            for p in pids], rotation=90, fontsize=6)
        ax.set_ylabel("warp nTRE")
        ax.set_title(ds_name)
        ax.grid(alpha=0.25, axis="y")
        ax.axhline(0.01, color="r", ls="--", lw=0.8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Ablation vs Full R2, per task (paired); red dashed = 0.01")
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    fig.savefig(os.path.join(root, "figures", "fig1_ablation_paired_ntre.png"),
                dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(dss), figsize=(6.0 * len(dss), 6.4))
    axes = np.atleast_2d(axes)
    short = [a for a in arms if a != "Full_R2"]
    for j, ds_name in enumerate(dss):
        for i, (metric, ttl) in enumerate((("plan_acc_delta", "plan accuracy Δ"),
                                           ("transport_delta", "transport nTRE Δ"))):
            ax = axes[i, j]
            vals = []
            for arm in short:
                v = [r[metric] for r in rows if r["dataset"] == ds_name
                     and r["arm"] == arm and r[metric] is not None]
                vals.append(st.mean(v) if v else 0.0)
            ax.barh(np.arange(len(short)), vals,
                    color=[colours[a] for a in short])
            ax.set_yticks(np.arange(len(short)))
            ax.set_yticklabels([NICE.get(a, a).replace("\n", " ") for a in short],
                               fontsize=7)
            ax.axvline(0.0, color="k", lw=0.8)
            ax.set_title(f"{ds_name}: {ttl}", fontsize=9)
            ax.grid(alpha=0.25, axis="x")
    fig.suptitle("Correspondence change vs Full R2 (0 = identical)")
    fig.tight_layout()
    fig.savefig(os.path.join(root, "figures", "fig2_ablation_correspondence.png"),
                dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(dss), figsize=(5.6 * len(dss), 3.8),
                             sharey=True)
    axes = np.atleast_1d(axes)
    stages = ["I0", "wo_rigid_tail", "Full_R2"]
    labels = ["I0", "G3 (= w/o rigid tail)", "R2 (Full)"]
    for ax, ds_name in zip(axes, dss):
        w = 0.36
        for k, fg in enumerate(("f4-8", "f8-16")):
            vals = []
            for s in stages:
                sub = [r["warp_ntre"] for r in rows if r["dataset"] == ds_name
                       and r["arm"] == s and r["f_group"] == fg]
                vals.append(st.mean(sub) if sub else np.nan)
            ax.bar(np.arange(len(stages)) + (k - 0.5) * w, vals, width=w,
                   label=fg, alpha=0.85)
        ax.set_xticks(np.arange(len(stages)))
        ax.set_xticklabels(labels, fontsize=7, rotation=12)
        ax.axhline(0.01, color="r", ls="--", lw=0.8)
        ax.set_title(ds_name)
        ax.set_ylabel("warp nTRE")
        ax.legend(fontsize=7)
    fig.suptitle("I0 -> G3 -> R2 by aggregation granularity")
    fig.tight_layout()
    fig.savefig(os.path.join(root, "figures", "fig3_stage_by_stratum.png"),
                dpi=180)
    plt.close(fig)

    print(f"rows={len(rows)} summary={len(summary)} strata={len(strata)}")
    for s in summary:
        print(f"{s['dataset']:8s} {s['arm']:28s} ntre={s['warp_ntre']:.6f} "
              f"pck={s['pck_0.01']:.4f} plan={s['plan_acc'] if s['plan_acc'] is None else round(s['plan_acc'],4)} "
              f"tr={s['transport_ntre'] if s['transport_ntre'] is None else round(s['transport_ntre'],6)} "
              f"better/worse={s['n_better_than_full']}/{s['n_worse_than_full']}")
    print("ABLATION_EVAL_DONE")


if __name__ == "__main__":
    main()
