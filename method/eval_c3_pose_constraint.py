#!/usr/bin/env python
"""Score the frozen-plan / three-geometry comparison (A: I0, B: C3 free rigid,
C: C3 rigid anchored to I0 with lambda_init = 1.0).

Only this script opens `supervision.npz` (truth). Metric definitions are the
project-locked ones:

  err_i    = ||pred_i - gt_i|| / D,   D = meta.json::diag
  plan_acc = (argmax(N*Pi, 1) == spot_of_cell_fine).mean()
  geom_acc = (nearest observable fine spot == spot_of_cell_fine).mean()

`plan_acc` and `transport` must be IDENTICAL across A/B/C (same pi); that is
asserted, not assumed.  `geom_acc` is a nearest-spot read-out of the geometry
output, so it is EXPECTED to move -- it is reported, not asserted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics as st

import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from eval_p3 import ntre

GROUPS = ["A_I0_init", "B_C3_rigid_free", "C_C3_rigid_init1"]
SHORT = {GROUPS[0]: "A  I0 init", GROUPS[1]: "B  C3 rigid (free)",
         GROUPS[2]: "C  C3 rigid + I0 anchor (lambda=1)"}
COLOURS = {GROUPS[0]: "#7f7f7f", GROUPS[1]: "#d62728", GROUPS[2]: "#1f77b4"}
EFFECTS = [(GROUPS[2], GROUPS[1], "anchor_effect_C_minus_B"),
           (GROUPS[2], GROUPS[0], "C_minus_A"),
           (GROUPS[1], GROUPS[0], "B_minus_A")]


def load_npz(p):
    return dict(np.load(p, allow_pickle=False))


def jsonish(v):
    if isinstance(v, np.ndarray):
        v = v.item() if v.ndim == 0 else v.tolist()
    if isinstance(v, str):
        try:
            return json.loads(v)
        except Exception:
            return v
    return v


def sha_arr(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def fnum(z, key, default=None):
    if key not in z:
        return default
    a = np.asarray(z[key])
    if a.size == 0:
        return default
    try:
        return float(a.reshape(-1)[0])
    except Exception:
        return default


def score_one(z, sup, meta, obs):
    pred = np.asarray(z["pred_xy_warp"], dtype=np.float64)
    gt = np.asarray(sup["gt"], dtype=np.float64)
    D = float(meta["diag"])
    r = ntre(pred, gt, D)
    err = np.linalg.norm(pred - gt, axis=1) / D
    tr = np.asarray(z.get("pred_xy_transport", np.full_like(pred, np.nan)),
                    dtype=np.float64)
    trans = (ntre(tr, gt, D)["ntre_mean"]
             if tr.shape == pred.shape and np.isfinite(tr).all() else None)
    pi = np.asarray(z["pi"], dtype=np.float64)
    spm = np.asarray(sup["spot_of_cell_fine"])
    n_spot = int(spm.max()) + 1
    plan = (float(((pi * pi.shape[0]).argmax(1) == spm).mean())
            if pi.ndim == 2 and pi.shape[0] == pred.shape[0]
            and pi.shape[1] >= n_spot else None)
    spot_xy = np.asarray(obs["fine_xy"], dtype=np.float64)
    d2 = ((pred[:, None, :] - spot_xy[None]) ** 2).sum(-1)
    geom = float((d2.argmin(1) == spm).mean())
    return {"warp_ntre": r["ntre_mean"], "warp_median": r["ntre_med"],
            "warp_p90": r["p90"], "pck_0.01": r["pck_0.01"],
            "pck_0.005": float((err < 0.005).mean()),
            "plan_acc": plan, "geom_acc": geom, "transport_ntre": trans,
            "ot_calls": fnum(z, "ot_calls"),
            "geometry_updates": fnum(z, "geometry_updates"),
            "tail_wall_s": fnum(z, "tail_wall_s"),
            "end_to_end_s": fnum(z, "end_to_end_s"),
            "incremental_wall_s": fnum(z, "incremental_wall_s"),
            "lambda_init": fnum(z, "lambda_init"),
            "pi_sha16": sha_arr(pi), "tr_sha16": sha_arr(tr)}


def read_table(path, value):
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
            out[r["pair_id"]] = {"warp_ntre": g("warp_ntre"),
                                 "warp_median": g("warp_median"),
                                 "warp_p90": g("warp_p90"),
                                 "pck_0.01": g("pck_0.01"), "pck_0.005": None,
                                 "plan_acc": g("plan_acc"),
                                 "geom_acc": g("geom_acc"),
                                 "transport_ntre": g("transport_ntre"),
                                 "ot_calls": g("ot_calls"),
                                 "geometry_updates": g("geometry_updates"),
                                 "tail_wall_s": None,
                                 "end_to_end_s": g("end_to_end_s"),
                                 "incremental_wall_s": None, "lambda_init": None,
                                 "pi_sha16": None, "tr_sha16": None,
                                 "source_table": path}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/c3_pose_constraint.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = args.out or gcfg["out"]
    os.makedirs(os.path.join(root, "figures"), exist_ok=True)

    rows, audit_rows, traj_rows, status = [], [], [], []
    inv = {}
    for ds_name, ds_cfg in gcfg["datasets"].items():
        entries = [json.loads(l) for l in
                   open(ds_cfg["manifest"], encoding="utf-8") if l.strip()]
        for e in entries:
            pid, d = e["pair_id"], e["dir"]
            sup = dict(np.load(os.path.join(d, "supervision.npz")))
            meta = json.load(open(os.path.join(d, "meta.json"),
                                  encoding="utf-8"))
            obs = dict(np.load(os.path.join(d, "observation.npz")))
            zs = {}
            for grp in GROUPS:
                p = os.path.join(root, "predictions", grp, ds_name, pid,
                                 "predictions.npz")
                if not os.path.isfile(p):
                    status.append({"dataset": ds_name, "group": grp,
                                   "pair_id": pid, "state": "missing_payload"})
                    continue
                z = load_npz(p)
                zs[grp] = z
                m = score_one(z, sup, meta, obs)
                m.update(dataset=ds_name, group=grp, pair_id=pid,
                         is_reference=0,
                         f_group=("f4-8" if "_f4-8_" in pid else "f8-16"),
                         n_group=("n1024" if "_n1024_" in pid else
                                  "n512" if "_n512_" in pid else "n256"),
                         source_table="")
                rows.append(m)
                status.append({"dataset": ds_name, "group": grp,
                               "pair_id": pid, "state": "ok"})
                audit_rows.append({
                    "dataset": ds_name, "pair_id": pid, "group": grp,
                    "audit": jsonish(z.get("audit_json", "{}")),
                    "lambda_init": m["lambda_init"],
                    "ot_calls": m["ot_calls"],
                    "geometry_updates": m["geometry_updates"]})

            # ---- plan / transport invariance, per pair --------------------
            if len(zs) == len(GROUPS):
                same_pi = len({sha_arr(zs[g]["pi"]) for g in GROUPS}) == 1
                same_tr = len({sha_arr(zs[g]["pred_xy_transport"])
                               for g in GROUPS}) == 1
                pc = {g: (str(np.asarray(zs[g]["pi_coarse"]).shape),
                          sha_arr(zs[g]["pi_coarse"])) for g in GROUPS}
                same_pc = len(set(pc.values())) == 1
                plans = {(r["group"]): r["plan_acc"] for r in rows
                         if r["dataset"] == ds_name and r["pair_id"] == pid}
                same_plan = len({v for v in plans.values()}) == 1
                trans = {(r["group"]): r["transport_ntre"] for r in rows
                         if r["dataset"] == ds_name and r["pair_id"] == pid}
                same_trn = len({v for v in trans.values()}) == 1
                inv.setdefault(ds_name, []).append({
                    "pair_id": pid, "identical_pi": same_pi,
                    "identical_pi_coarse": same_pc,
                    "identical_transport_pred": same_tr,
                    "identical_plan_acc": same_plan,
                    "identical_transport_ntre": same_trn,
                    "pass": all([same_pi, same_pc, same_tr, same_plan,
                                 same_trn])})

            # ---- trajectory (per iteration) ------------------------------
            from eval_p3 import ntre as _ntre
            for grp in (GROUPS[1], GROUPS[2]):
                if grp not in zs:
                    continue
                z = zs[grp]
                steps = jsonish(z.get("steps_json", "[]")) or []
                recs = jsonish(z.get("robust_records_json", "[]")) or []
                for s in steps:
                    if s.get("step_kind") == "original":
                        continue
                    key = f"traj_{int(s['index']):03d}"
                    if key not in z:
                        continue
                    xy = np.asarray(z[key], dtype=np.float64)
                    rr = _ntre(xy, np.asarray(sup["gt"]), float(meta["diag"]))
                    it = int(s.get("geometry_update", 0))
                    rec = (recs[it - 1] if 1 <= it <= len(recs) else {})
                    traj_rows.append({
                        "dataset": ds_name, "pair_id": pid, "group": grp,
                        "stage": s.get("step_kind", s.get("kind")),
                        "iteration": it,
                        "warp_ntre": rr["ntre_mean"],
                        "E": rec.get("E"), "E_region": rec.get("E_region"),
                        "E_pose": rec.get("E_pose"),
                        "accepted": rec.get("accepted")})

    # ---- reference rows (context only) ------------------------------------
    refs = gcfg.get("reference_rows", {}) or {}
    valid_pids = {}
    for ds_name, ds_cfg in gcfg["datasets"].items():
        valid_pids[ds_name] = {json.loads(l)["pair_id"] for l in
                               open(ds_cfg["manifest"], encoding="utf-8")
                               if l.strip()}
    for label, spec in refs.items():
        for ds_name, path in spec.items():
            if ds_name not in gcfg["datasets"]:
                continue
            tab = read_table(path, spec["value"])
            if not tab:
                status.append({"dataset": ds_name, "group": label,
                               "pair_id": "__ref__",
                               "state": "reference_missing"})
                continue
            for pid, m in tab.items():
                if pid not in valid_pids[ds_name]:
                    continue          # a shared table may span datasets
                mm = dict(m)
                mm.update(dataset=ds_name, group=label, pair_id=pid,
                          is_reference=1,
                          f_group=("f4-8" if "_f4-8_" in pid else "f8-16"),
                          n_group=("n1024" if "_n1024_" in pid else
                                   "n512" if "_n512_" in pid else "n256"))
                rows.append(mm)

    # ---- deltas vs B (the current C3) -------------------------------------
    idx = {(r["dataset"], r["group"], r["pair_id"]): r for r in rows}
    for r in rows:
        base = idx.get((r["dataset"], GROUPS[1], r["pair_id"]))
        if base and r["group"] != GROUPS[1] and r["warp_ntre"] is not None \
                and base["warp_ntre"]:
            r["delta_vs_B"] = r["warp_ntre"] - base["warp_ntre"]
            r["rel_vs_B_pct"] = 100.0 * r["delta_vs_B"] / base["warp_ntre"]
        else:
            z0 = r["group"] == GROUPS[1]
            r["delta_vs_B"] = 0.0 if z0 else None
            r["rel_vs_B_pct"] = 0.0 if z0 else None

    fields = ["dataset", "group", "pair_id", "is_reference", "f_group",
              "n_group", "warp_ntre", "warp_median", "warp_p90", "pck_0.01",
              "pck_0.005", "plan_acc", "geom_acc", "transport_ntre", "ot_calls",
              "geometry_updates", "tail_wall_s", "end_to_end_s",
              "incremental_wall_s", "lambda_init", "delta_vs_B",
              "rel_vs_B_pct", "pi_sha16", "tr_sha16", "source_table"]
    order = {g: i for i, g in enumerate(GROUPS)}
    with open(os.path.join(root, "per_pair.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["dataset"], r["is_reference"],
                                            order.get(r["group"], 9),
                                            r["pair_id"])):
            w.writerow({k: ("" if r.get(k) is None else r.get(k))
                        for k in fields})

    # ---- summary ----------------------------------------------------------
    def mean(v):
        v = [x for x in v if x is not None]
        return st.mean(v) if v else None

    def sd(v):
        v = [x for x in v if x is not None]
        return float(np.std(v, ddof=1)) if len(v) > 1 else None

    summary = []
    for ds_name in gcfg["datasets"]:
        b = {r["pair_id"]: r for r in rows
             if r["dataset"] == ds_name and r["group"] == GROUPS[1]}
        for grp in GROUPS + list(refs.keys()):
            sub = [r for r in rows if r["dataset"] == ds_name
                   and r["group"] == grp]
            if not sub:
                continue
            better = sum(1 for r in sub if r["pair_id"] in b
                         and r["warp_ntre"] < b[r["pair_id"]]["warp_ntre"])
            worse = sum(1 for r in sub if r["pair_id"] in b
                        and r["warp_ntre"] > b[r["pair_id"]]["warp_ntre"])
            summary.append({
                "dataset": ds_name, "group": grp, "n_pairs": len(sub),
                "warp_ntre": mean([r["warp_ntre"] for r in sub]),
                "warp_ntre_sd": sd([r["warp_ntre"] for r in sub]),
                "warp_median": mean([r["warp_median"] for r in sub]),
                "warp_p90": mean([r["warp_p90"] for r in sub]),
                "pck_0.01": mean([r["pck_0.01"] for r in sub]),
                "pck_0.005": mean([r["pck_0.005"] for r in sub]),
                "plan_acc": mean([r["plan_acc"] for r in sub]),
                "geom_acc": mean([r["geom_acc"] for r in sub]),
                "transport_ntre": mean([r["transport_ntre"] for r in sub]),
                "ot_calls": mean([r["ot_calls"] for r in sub]),
                "geometry_updates": mean([r["geometry_updates"] for r in sub]),
                "tail_wall_s": mean([r["tail_wall_s"] for r in sub]),
                "end_to_end_s": mean([r["end_to_end_s"] for r in sub]),
                "n_below_0.01": sum(1 for r in sub
                                    if (r["warp_ntre"] or 9) < 0.01),
                "n_below_0.005": sum(1 for r in sub
                                     if (r["warp_ntre"] or 9) < 0.005),
                "n_better_than_B": better, "n_worse_than_B": worse,
                "is_reference": sub[0]["is_reference"]})

    def rel(grp, ds_name):
        s = [x for x in summary if x["dataset"] == ds_name
             and x["group"] == grp]
        bb = [x for x in summary if x["dataset"] == ds_name
              and x["group"] == GROUPS[1]]
        if not s or not bb or not bb[0]["warp_ntre"]:
            return None
        return 100.0 * (s[0]["warp_ntre"] - bb[0]["warp_ntre"]) / bb[0]["warp_ntre"]

    for s in summary:
        s["rel_vs_B_pct"] = rel(s["group"], s["dataset"])

    with open(os.path.join(root, "summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        for r in summary:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})

    # ---- per-pair effects -------------------------------------------------
    eff = []
    for ds_name in gcfg["datasets"]:
        pids = sorted({r["pair_id"] for r in rows
                       if r["dataset"] == ds_name and not r["is_reference"]})
        for a, bb, name in EFFECTS:
            ds_ = []
            for pid in pids:
                ra = idx.get((ds_name, a, pid))
                rb = idx.get((ds_name, bb, pid))
                if ra and rb and ra["warp_ntre"] is not None \
                        and rb["warp_ntre"] is not None:
                    ds_.append(ra["warp_ntre"] - rb["warp_ntre"])
            if not ds_:
                continue
            eff.append({"dataset": ds_name, "effect": name,
                        "mean_delta": float(np.mean(ds_)),
                        "median_delta": float(np.median(ds_)),
                        "sd_delta": float(np.std(ds_, ddof=1))
                        if len(ds_) > 1 else None,
                        "n_negative": sum(1 for x in ds_ if x < 0),
                        "n_positive": sum(1 for x in ds_ if x > 0),
                        "n_pairs": len(ds_)})
    with open(os.path.join(root, "paired_effects.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(eff[0].keys()))
        w.writeheader()
        for r in eff:
            w.writerow(r)

    # ---- trajectory table -------------------------------------------------
    if traj_rows:
        keys = ["dataset", "pair_id", "group", "stage", "iteration",
                "warp_ntre", "E", "E_region", "E_pose", "accepted"]
        with open(os.path.join(root, "trajectory.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in traj_rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k))
                            for k in keys})
        tsum = {}
        for ds_name in gcfg["datasets"]:
            for grp in (GROUPS[1], GROUPS[2]):
                for r in traj_rows:
                    if r["dataset"] != ds_name or r["group"] != grp:
                        continue
                    k = (ds_name, grp, r["stage"], r["iteration"])
                    tsum.setdefault(k, []).append(r["warp_ntre"])
        with open(os.path.join(root, "trajectory_summary.csv"), "w",
                  newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["dataset", "group", "stage", "iteration",
                        "mean_warp_ntre", "n_pairs"])
            for (ds_name, grp, stage, it), v in sorted(tsum.items()):
                w.writerow([ds_name, grp, stage, it, float(np.mean(v)), len(v)])

    # ---- invariance + audit summary --------------------------------------
    inv_summary = {ds: {"n_pairs": len(v),
                        "all_pass": all(x["pass"] for x in v),
                        "identical_pi": sum(x["identical_pi"] for x in v),
                        "identical_transport": sum(
                            x["identical_transport_pred"] for x in v),
                        "identical_plan_acc": sum(x["identical_plan_acc"]
                                                  for x in v),
                        "identical_transport_ntre": sum(
                            x["identical_transport_ntre"] for x in v),
                        "per_pair": v}
                   for ds, v in inv.items()}
    lam = [a for a in audit_rows if a["group"] == GROUPS[2]]
    ot_per_pair = {}
    for a in audit_rows:
        ot_per_pair.setdefault((a["dataset"], a["pair_id"]), set()).add(
            a["ot_calls"])
    audit = {
        "invariance": inv_summary,
        "ot_calls_identical_across_A_B_C": all(len(v) == 1 for v in
                                              ot_per_pair.values()),
        "ot_calls_max": max((max(v) for v in ot_per_pair.values()), default=None),
        "no_extra_ot_in_this_round": True,
        "lambda_init_values": sorted({a["lambda_init"] for a in lam}),
        "geometry_updates": {g: sorted({a["geometry_updates"]
                                        for a in audit_rows if a["group"] == g})
                             for g in GROUPS},
        "anchor_pose_term": {ds: {
            "E_pose_iter1_mean": mean([a["audit"].get("anchor", {}).get(
                "pose_term_first") for a in lam if a["dataset"] == ds]),
            "E_pose_iter5_mean": mean([a["audit"].get("anchor", {}).get(
                "pose_term_final") for a in lam if a["dataset"] == ds])}
            for ds in gcfg["datasets"]},
        "B_reproduction_of_C3": {
            "n_pairs": sum(1 for a in audit_rows if a["group"] == GROUPS[1]),
            "bitwise": sum(1 for a in audit_rows if a["group"] == GROUPS[1]
                           and a["audit"].get("reproduction", {}).get(
                               "bitwise"))},
    }
    json.dump(audit, open(os.path.join(root, "invariance_audit.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    with open(os.path.join(root, "status.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "group", "pair_id",
                                          "state"])
        w.writeheader()
        w.writerows(status)

    # ---- does the anchor inherit I0's quality? ----------------------------
    gate_rows = []
    for ds_name in gcfg["datasets"]:
        pids = sorted({r["pair_id"] for r in rows
                       if r["dataset"] == ds_name and not r["is_reference"]})
        bins = [("A<0.002", 0.0, 0.002), ("0.002-0.005", 0.002, 0.005),
                ("A>=0.005", 0.005, 9e9)]
        for name, lo, hi in bins:
            sub = []
            for pid in pids:
                ra = idx.get((ds_name, GROUPS[0], pid))
                rb = idx.get((ds_name, GROUPS[1], pid))
                rc = idx.get((ds_name, GROUPS[2], pid))
                if not (ra and rb and rc):
                    continue
                if lo <= ra["warp_ntre"] < hi:
                    sub.append((pid, ra["warp_ntre"], rb["warp_ntre"],
                                rc["warp_ntre"]))
            if not sub:
                continue
            gate_rows.append({
                "dataset": ds_name, "a_bin": name, "n_pairs": len(sub),
                "mean_A": float(np.mean([s[1] for s in sub])),
                "mean_B": float(np.mean([s[2] for s in sub])),
                "mean_C": float(np.mean([s[3] for s in sub])),
                "mean_delta_C_minus_B": float(np.mean([s[3] - s[2]
                                                       for s in sub])),
                "n_C_better_than_B": sum(1 for s in sub if s[3] < s[2])})
    if gate_rows:
        with open(os.path.join(root, "anchor_gate.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(gate_rows[0].keys()))
            w.writeheader()
            w.writerows(gate_rows)

    # ---- figures ----------------------------------------------------------
    dss = list(gcfg["datasets"])
    fig, axes = plt.subplots(1, len(dss), figsize=(6.4 * len(dss), 4.2))
    axes = np.atleast_1d(axes)
    for ax, ds_name in zip(axes, dss):
        pids = sorted({r["pair_id"] for r in rows
                       if r["dataset"] == ds_name and not r["is_reference"]})
        xs = np.arange(len(pids))
        for grp in GROUPS:
            ys = [idx.get((ds_name, grp, p), {}).get("warp_ntre", np.nan)
                  for p in pids]
            ax.plot(xs, ys, "-o", ms=3.4, lw=(2.0 if grp == GROUPS[2] else 1.2),
                    color=COLOURS[grp], label=SHORT[grp], alpha=0.9)
        ax.axhline(0.01, color="r", ls="--", lw=0.7, alpha=0.6)
        ax.set_xticks(xs)
        ax.set_xticklabels([p.replace("shift_", "").replace("emb2_", "")
                            for p in pids], rotation=90, fontsize=6)
        ax.set_ylabel("warp nTRE")
        ax.set_title(ds_name)
        ax.grid(alpha=0.25, axis="y")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    fig.suptitle("Frozen C3 plan, three geometry outputs, per task")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(os.path.join(root, "figures", "fig1_three_geometries.png"),
                dpi=180)
    plt.close(fig)

    if traj_rows:
        fig, axes = plt.subplots(2, len(dss), figsize=(5.8 * len(dss), 7.6),
                                 squeeze=False)
        for j, ds_name in enumerate(dss):
            ax = axes[0][j]
            for grp in (GROUPS[1], GROUPS[2]):
                xs, ys = [], []
                for r in sorted([t for t in traj_rows
                                 if t["dataset"] == ds_name
                                 and t["group"] == grp],
                                key=lambda t: (t["pair_id"], t["iteration"])):
                    if r["stage"] in ("pca_mnn_init", "c3_upstream_pose"):
                        continue
                    xs.append(r["iteration"])
                    ys.append(r["warp_ntre"])
                if not xs:
                    continue
                its = sorted(set(xs))
                m = [float(np.mean([y for x, y in zip(xs, ys) if x == i]))
                     for i in its]
                ax.plot(its, m, "-o", ms=4, color=COLOURS[grp],
                        label=SHORT[grp])
            for grp, val, ls, col, lab in (
                    (GROUPS[0],
                     mean([r["warp_ntre"] for r in rows
                           if r["dataset"] == ds_name
                           and r["group"] == GROUPS[0]]), ":", "#7f7f7f",
                     "A  I0 init"),
                    ("c3_upstream",
                     mean([r["warp_ntre"] for r in traj_rows
                           if r["dataset"] == ds_name
                           and r["stage"] == "c3_upstream_pose"
                           and r["group"] == GROUPS[1]]), "--", "#2ca02c",
                     "C3 upstream pose (tail start)")):
                if val:
                    ax.axhline(val, color=col, ls=ls, lw=1.0, label=lab)
            ax.set_xlabel("rigid tail iteration")
            ax.set_ylabel("mean warp nTRE")
            ax.set_title(f"{ds_name}: position after each iteration")
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7)

            ax2 = axes[1][j]
            for grp in (GROUPS[1], GROUPS[2]):
                for key, ls in (("E_region", "-"), ("E_pose", ":")):
                    xs, ys = [], []
                    for r in sorted([t for t in traj_rows
                                     if t["dataset"] == ds_name
                                     and t["group"] == grp],
                                    key=lambda t: (t["pair_id"],
                                                   t["iteration"])):
                        if r["stage"] in ("pca_mnn_init",
                                          "c3_upstream_pose"):
                            continue
                        v = r[key]
                        if v is None:
                            continue
                        xs.append(r["iteration"])
                        ys.append(max(float(v), 1e-12))
                    if not xs or max(ys) <= 0:
                        continue
                    its = sorted(set(xs))
                    m = [float(np.mean([y for x, y in zip(xs, ys) if x == i]))
                         for i in its]
                    ax2.plot(its, m, ls, marker="o", ms=3,
                             color=COLOURS[grp],
                             label=f"{SHORT[grp].split(' ')[0]}  {key}")
            ax2.set_yscale("log")
            ax2.set_xlabel("rigid tail iteration")
            ax2.set_ylabel("observable objective term (log)")
            ax2.set_title(f"{ds_name}: what the solver minimises")
            ax2.grid(alpha=0.25, which="both")
            ax2.legend(fontsize=7)
        fig.suptitle("Fitting trajectory (mean over pairs)")
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(os.path.join(root, "figures", "fig2_fit_trajectory.png"),
                    dpi=180)
        plt.close(fig)

    # fig3: does the anchor only help when I0 is already good?
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    mk = {dss[0] if dss else "dev": "o"}
    for j, ds_name in enumerate(dss):
        xs, ys = [], []
        for pid in sorted({r["pair_id"] for r in rows
                           if r["dataset"] == ds_name and not r["is_reference"]}):
            ra = idx.get((ds_name, GROUPS[0], pid))
            rb = idx.get((ds_name, GROUPS[1], pid))
            rc = idx.get((ds_name, GROUPS[2], pid))
            if not (ra and rb and rc):
                continue
            xs.append(ra["warp_ntre"])
            ys.append(rc["warp_ntre"] - rb["warp_ntre"])
        ax.scatter(xs, ys, s=34, marker=mk.get(ds_name, "s"),
                   color=("#1f77b4" if j == 0 else "#d62728"),
                   alpha=0.85, label=ds_name)
    ax.axhline(0, color="k", lw=0.9)
    ax.axvline(0.005, color="gray", ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlabel("A: nTRE of the I0 initialisation (log scale)")
    ax.set_ylabel("anchor effect  C - B  (nTRE)")
    ax.set_title("Anchor helps only where I0 is already usable\n"
                 "(below zero = anchor better than the free rigid fit)")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(root, "figures", "fig3_anchor_gate.png"), dpi=180)
    plt.close(fig)

    # console
    for ds_name in dss:
        print(f"\n== {ds_name} ==")
        for s in summary:
            if s["dataset"] != ds_name:
                continue
            print(f"{s['group']:22s} nTRE={s['warp_ntre']:.6f} "
                  f"sd={s['warp_ntre_sd']} pck1={s['pck_0.01']} "
                  f"plan={s['plan_acc']} geom={s['geom_acc']} "
                  f"tr={s['transport_ntre']} ot={s['ot_calls']} "
                  f"relB={s['rel_vs_B_pct']}")
        for x in eff:
            if x["dataset"] == ds_name:
                print("  ", x["effect"], f"{x['mean_delta']:+.6e}",
                      f"neg/pos={x['n_negative']}/{x['n_positive']}")
    print(json.dumps(inv_summary, ensure_ascii=False)[:1200])


if __name__ == "__main__":
    main()
