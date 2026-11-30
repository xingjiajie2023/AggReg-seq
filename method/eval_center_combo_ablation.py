#!/usr/bin/env python
"""Scoring / tables / figures for the centre-point 2x2 combination ablation.

This is the ONLY script here that opens `supervision.npz` (truth).  Metric
definitions are the project-locked ones (identical to eval_r2_ablation.py):

  err_i    = ||pred_i - gt_i|| / D,   D = meta.json::diag
  plan_acc = (argmax(N*Pi, 1) == spot_of_cell_fine).mean()
  geom_acc = (nearest observable fine spot == spot_of_cell_fine).mean()

dev and embryo2 are summarised SEPARATELY; they are never pooled.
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

GROUPS = ["C1_center_multi_tail", "C2_center_multi_no_tail",
          "C3_center_fine_tail", "C4_center_fine_no_tail"]
SHORT = {GROUPS[0]: "C1 multi+tail", GROUPS[1]: "C2 multi, no tail",
         GROUPS[2]: "C3 fine+tail", GROUPS[3]: "C4 fine, no tail"}
COLOURS = {GROUPS[0]: "#1f77b4", GROUPS[1]: "#7fb3d5",
           GROUPS[2]: "#d62728", GROUPS[3]: "#e59a9a"}
PAIRS = [(GROUPS[0], GROUPS[1], "tail_effect_multi"),
         (GROUPS[2], GROUPS[3], "tail_effect_fine"),
         (GROUPS[0], GROUPS[2], "coarse_effect_tail"),
         (GROUPS[1], GROUPS[3], "coarse_effect_notail")]
EXPECT_SAME_PLAN = [(GROUPS[0], GROUPS[1]), (GROUPS[2], GROUPS[3])]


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


def sha_arr(a):
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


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
            "upstream_wall_s": fnum("upstream_wall_s"),
            "tail_wall_s": fnum("tail_wall_s"),
            "init_compute_s": fnum("init_compute_s"),
            "walltime_s": fnum("walltime_s"),
            "end_to_end_s": fnum("end_to_end_s"),
            "incremental_wall_s": fnum("incremental_wall_s"),
            "reused": bool(np.asarray(z.get("reused",
                                            np.array(False))).reshape(-1)[0]),
            "pi_sha16": sha_arr(pi)}


def read_table(path, value):
    """Reference rows from an existing, already-scored per-pair table."""
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = r.get("group") or r.get("method")
            if key != value:
                continue

            def g(k):
                v = r.get(k, "")
                try:
                    return float(v)
                except Exception:
                    return None
            out[r["pair_id"]] = {
                "warp_ntre": g("warp_ntre"), "warp_median": g("warp_median"),
                "warp_p90": g("warp_p90"), "pck_0.01": g("pck_0.01"),
                "pck_0.005": None, "plan_acc": g("plan_acc"),
                "geom_acc": g("geom_acc"), "transport_ntre": g("transport_ntre"),
                "ot_calls": g("ot_calls"),
                "geometry_updates": g("geometry_updates"),
                "upstream_wall_s": None, "tail_wall_s": None,
                "init_compute_s": None, "walltime_s": g("walltime_s"),
                "end_to_end_s": g("end_to_end_s"),
                "incremental_wall_s": None, "reused": True,
                "pi_sha16": None}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/center_combo_ablation.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = args.out or gcfg["out"]
    os.makedirs(os.path.join(root, "figures"), exist_ok=True)

    rows, audits, status = [], {}, []
    for ds_name, ds_cfg in gcfg["datasets"].items():
        entries = [json.loads(l) for l in open(ds_cfg["manifest"],
                                              encoding="utf-8") if l.strip()]
        for e in entries:
            pid, d = e["pair_id"], e["dir"]
            sup = dict(np.load(os.path.join(d, "supervision.npz")))
            meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
            obs = dict(np.load(os.path.join(d, "observation.npz")))
            for grp in GROUPS:
                p = os.path.join(root, "predictions", grp, ds_name, pid,
                                 "predictions.npz")
                if not os.path.isfile(p):
                    status.append({"dataset": ds_name, "group": grp,
                                   "pair_id": pid, "state": "missing_payload"})
                    continue
                z = load_npz(p)
                m = score_one(z, sup, meta, obs)
                m.update(dataset=ds_name, group=grp, pair_id=pid,
                         is_reference=0,
                         f_group=("f4-8" if "_f4-8_" in pid else "f8-16"),
                         n_group=("n1024" if "_n1024_" in pid else
                                  "n512" if "_n512_" in pid else "n256"))
                rows.append(m)
                audits.setdefault((ds_name, grp), []).append(
                    jsonish(z.get("audit_json", "{}")))
                status.append({"dataset": ds_name, "group": grp,
                               "pair_id": pid, "state": "ok"})

    # ---- reference rows (reused; never re-run) ---------------------------
    refs = gcfg.get("reference_rows", {}) or {}
    for label, spec in refs.items():
        for ds_name, path in spec.items():
            if ds_name not in gcfg["datasets"]:
                continue
            tab = read_table(path, spec["value"])
            if not tab:
                status.append({"dataset": ds_name, "group": label,
                               "pair_id": "__ref__", "state": "reference_missing"})
                continue
            for pid, m in tab.items():
                mm = dict(m)
                mm.update(dataset=ds_name, group=label, pair_id=pid,
                          is_reference=1,
                          f_group=("f4-8" if "_f4-8_" in pid else "f8-16"),
                          n_group=("n1024" if "_n1024_" in pid else
                                   "n512" if "_n512_" in pid else "n256"),
                          source_table=path)
                rows.append(mm)

    # ---- delta vs C1 ----------------------------------------------------
    idx = {(r["dataset"], r["group"], r["pair_id"]): r for r in rows}
    for r in rows:
        base = idx.get((r["dataset"], GROUPS[0], r["pair_id"]))
        if base and r["group"] != GROUPS[0] and r["warp_ntre"] is not None \
                and base["warp_ntre"]:
            r["delta_ntre"] = r["warp_ntre"] - base["warp_ntre"]
            r["rel_pct"] = 100.0 * r["delta_ntre"] / base["warp_ntre"]
            r["plan_acc_delta"] = (None if r["plan_acc"] is None or
                                   base["plan_acc"] is None
                                   else r["plan_acc"] - base["plan_acc"])
            r["transport_delta"] = (None if r["transport_ntre"] is None or
                                    base["transport_ntre"] is None
                                    else r["transport_ntre"] - base["transport_ntre"])
        else:
            z = r["group"] == GROUPS[0]
            r["delta_ntre"] = 0.0 if z else None
            r["rel_pct"] = 0.0 if z else None
            r["plan_acc_delta"] = 0.0 if z else None
            r["transport_delta"] = 0.0 if z else None

    fields = ["dataset", "group", "pair_id", "is_reference", "f_group",
              "n_group", "warp_ntre", "warp_median", "warp_p90", "pck_0.01",
              "pck_0.005", "plan_acc", "geom_acc", "transport_ntre",
              "ot_calls", "geometry_updates", "upstream_wall_s", "tail_wall_s",
              "init_compute_s", "end_to_end_s", "incremental_wall_s",
              "delta_ntre", "rel_pct", "plan_acc_delta", "transport_delta",
              "reused", "pi_sha16", "source_table"]
    order = {g: i for i, g in enumerate(GROUPS)}
    with open(os.path.join(root, "per_pair.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in sorted(rows, key=lambda r: (r["dataset"],
                                             r["is_reference"],
                                             order.get(r["group"], 9),
                                             r["pair_id"])):
            w.writerow({k: ("" if r.get(k) is None else r.get(k))
                        for k in fields})

    # ---- summary --------------------------------------------------------
    def mean(v):
        v = [x for x in v if x is not None]
        return st.mean(v) if v else None

    def sd(v):
        v = [x for x in v if x is not None]
        return float(np.std(v, ddof=1)) if len(v) > 1 else None

    summary = []
    for ds_name in gcfg["datasets"]:
        c1 = {r["pair_id"]: r for r in rows
              if r["dataset"] == ds_name and r["group"] == GROUPS[0]}
        for grp in GROUPS + list(refs.keys()):
            sub = [r for r in rows if r["dataset"] == ds_name and
                   r["group"] == grp]
            if not sub:
                continue
            better = sum(1 for r in sub if r["pair_id"] in c1 and
                         r["warp_ntre"] < c1[r["pair_id"]]["warp_ntre"])
            worse = sum(1 for r in sub if r["pair_id"] in c1 and
                        r["warp_ntre"] > c1[r["pair_id"]]["warp_ntre"])
            tie = (len([r for r in sub if r["pair_id"] in c1]) - better - worse
                   if grp != GROUPS[0] else 0)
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
                "upstream_wall_s": mean([r["upstream_wall_s"] for r in sub]),
                "tail_wall_s": mean([r["tail_wall_s"] for r in sub]),
                "init_compute_s": mean([r["init_compute_s"] for r in sub]),
                "end_to_end_s": mean([r["end_to_end_s"] for r in sub]),
                "incremental_wall_s": mean([r["incremental_wall_s"]
                                            for r in sub]),
                "n_below_0.01": sum(1 for r in sub
                                    if (r["warp_ntre"] or 9) < 0.01),
                "n_better_than_C1": better, "n_worse_than_C1": worse,
                "n_tied": tie,
                "delta_ntre": mean([r["delta_ntre"] for r in sub
                                    if r["delta_ntre"] is not None]),
                "rel_pct": mean([r["rel_pct"] for r in sub
                                 if r["rel_pct"] is not None]),
                "plan_acc_delta": mean([r["plan_acc_delta"] for r in sub
                                        if r["plan_acc_delta"] is not None]),
                "transport_delta": mean([r["transport_delta"] for r in sub
                                         if r["transport_delta"] is not None]),
                "is_reference": int(grp in refs)})
    with open(os.path.join(root, "summary.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        for s in summary:
            w.writerow({k: ("" if v is None else v) for k, v in s.items()})

    # ---- strata ---------------------------------------------------------
    strata = []
    for ds_name in gcfg["datasets"]:
        for grp in GROUPS + list(refs.keys()):
            for key, vals in (("f_group", ["f4-8", "f8-16"]),
                              ("n_group", ["n1024", "n512", "n256"])):
                for v in vals:
                    sub = [r["warp_ntre"] for r in rows
                           if r["dataset"] == ds_name and r["group"] == grp
                           and r[key] == v and r["warp_ntre"] is not None]
                    if sub:
                        strata.append(dict(dataset=ds_name, group=grp,
                                           stratum=f"{key}:{v}", n=len(sub),
                                           warp_ntre=st.mean(sub)))
    with open(os.path.join(root, "strata.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "group", "stratum", "n",
                                          "warp_ntre"])
        w.writeheader()
        w.writerows(strata)

    # ---- paired effects (paired at the level of a task, then summarised) --
    effects = []
    for ds_name in gcfg["datasets"]:
        pids = sorted({r["pair_id"] for r in rows
                       if r["dataset"] == ds_name and not r["is_reference"]})
        for a, b, name in PAIRS:
            d = []
            for p in pids:
                ra = idx.get((ds_name, a, p))
                rb = idx.get((ds_name, b, p))
                if ra and rb and ra["warp_ntre"] is not None and \
                        rb["warp_ntre"] is not None:
                    d.append(ra["warp_ntre"] - rb["warp_ntre"])
            if d:
                effects.append({"dataset": ds_name, "effect": name,
                                "minus": a, "plus": b, "n": len(d),
                                "mean": st.mean(d), "median": st.median(d),
                                "sd": float(np.std(d, ddof=1)) if len(d) > 1 else None,
                                "n_neg": sum(1 for x in d if x < 0),
                                "n_pos": sum(1 for x in d if x > 0),
                                "n_zero": sum(1 for x in d if x == 0)})
        d = []
        for p in pids:
            v = [idx.get((ds_name, g, p)) for g in GROUPS]
            if all(x and x["warp_ntre"] is not None for x in v):
                d.append((v[0]["warp_ntre"] - v[1]["warp_ntre"])
                         - (v[2]["warp_ntre"] - v[3]["warp_ntre"]))
        if d:
            effects.append({"dataset": ds_name, "effect": "interaction",
                            "minus": "C1-C2", "plus": "C3-C4", "n": len(d),
                            "mean": st.mean(d), "median": st.median(d),
                            "sd": float(np.std(d, ddof=1)) if len(d) > 1 else None,
                            "n_neg": sum(1 for x in d if x < 0),
                            "n_pos": sum(1 for x in d if x > 0),
                            "n_zero": sum(1 for x in d if x == 0)})
    with open(os.path.join(root, "paired_effects.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "effect", "minus", "plus",
                                          "n", "mean", "median", "sd", "n_neg",
                                          "n_pos", "n_zero"])
        w.writeheader()
        for e in effects:
            w.writerow({k: ("" if v is None else v) for k, v in e.items()})

    # ---- plan / transport invariance, and switch audit ------------------
    inv = {}
    for a, b in EXPECT_SAME_PLAN:
        for ds_name in gcfg["datasets"]:
            pids = sorted({r["pair_id"] for r in rows
                           if r["dataset"] == ds_name and not r["is_reference"]})
            same_plan, same_tr, same_pi = 0, 0, 0
            tot = 0
            for p in pids:
                ra, rb = idx.get((ds_name, a, p)), idx.get((ds_name, b, p))
                if not ra or not rb:
                    continue
                tot += 1
                same_pi += int(ra["pi_sha16"] == rb["pi_sha16"])
                same_plan += int(ra["plan_acc"] is not None and
                                 ra["plan_acc"] == rb["plan_acc"])
                same_tr += int(ra["transport_ntre"] is not None and
                               ra["transport_ntre"] == rb["transport_ntre"])
            inv[f"{ds_name}|{a}|{b}"] = {"n_pairs": tot,
                                        "identical_pi": same_pi,
                                        "identical_plan_acc": same_plan,
                                        "identical_transport_ntre": same_tr,
                                        "pass": same_pi == same_plan ==
                                                same_tr == tot and tot > 0}

    def checks_for(grp, a):
        sw = a.get("switches", {})
        so = a.get("solver", {})
        tl = a.get("tail", {})
        coarse_on = grp in (GROUPS[0], GROUPS[1])
        tail_on = grp in (GROUPS[0], GROUPS[2])
        if coarse_on:
            uc = so.get("coarse_used") is True
        else:
            uc = (so.get("coarse_used") is False and
                  so.get("coarse_ot_calls") == 0)
        c = {"center_geometry_true": sw.get("center_geometry") is True,
             "backend_center": sw.get("geometry_backend") == "CenterGeometry",
             "b2_used": so.get("b2_used") is True,
             "molecular_feedback_used": so.get("molecular_feedback_used") is True,
             "use_coarse_matches_group": uc,
             "tail_steps_matches_group": (tl.get("tail_steps") == 5
                                          if tail_on else
                                          tl.get("tail_steps") == 0),
             "tail_switch_matches_group": (tl.get("rigid_tail") is True
                                           if tail_on else
                                           tl.get("rigid_tail") is False),
             "upstream_lambda_anchor_0p1": abs(float(
                 sw.get("lambda_anchor_upstream", -1)) - 0.1) < 1e-12}
        return c

    for (ds_name, grp), lst in sorted(audits.items()):
        keys = set()
        for a in lst:
            keys |= set(checks_for(grp, a).keys())
        agg = {}
        for k in sorted(keys):
            vals = [checks_for(grp, a).get(k) for a in lst]
            agg[k] = {"n_true": sum(1 for v in vals if v is True),
                      "n_total": len(vals)}
        audits[(ds_name, grp)] = agg
        status.append({"dataset": ds_name, "group": grp,
                       "pair_id": "__audit__",
                       "state": ("audit_pass" if all(v["n_true"] == v["n_total"]
                                                     for v in agg.values())
                                 else "audit_fail")})
    with open(os.path.join(root, "switch_audit.json"), "w",
              encoding="utf-8") as f:
        json.dump({"per_group": {f"{k[0]}|{k[1]}": v for k, v in audits.items()},
                   "plan_transport_invariance": inv}, f, ensure_ascii=False,
                  indent=1, default=str)
    with open(os.path.join(root, "status.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["dataset", "group", "pair_id", "state"])
        w.writeheader()
        w.writerows(status)

    # ---- figures --------------------------------------------------------
    dss = list(gcfg["datasets"])
    fig, axes = plt.subplots(1, len(dss), figsize=(6.6 * len(dss), 5.0))
    axes = np.atleast_1d(axes)
    for ax, ds_name in zip(axes, dss):
        pids = sorted({r["pair_id"] for r in rows
                       if r["dataset"] == ds_name and not r["is_reference"]})
        xs = np.arange(len(pids))
        for grp in GROUPS:
            ys = [idx.get((ds_name, grp, p), {}).get("warp_ntre", np.nan)
                  for p in pids]
            tail_on = grp in (GROUPS[0], GROUPS[2])
            ax.plot(xs, ys, "-o" if tail_on else "--s",
                    ms=(4.2 if tail_on else 3.2),
                    lw=(2.2 if tail_on else 1.1),
                    color=COLOURS[grp], label=SHORT[grp],
                    alpha=(0.95 if tail_on else 0.85))
        for lab, col, ls in (("I0", "#444444", ":"), ("Spateo", "#2ca02c", "--")):
            vals = [idx.get((ds_name, lab, p), {}).get("warp_ntre") for p in pids]
            vals = [v for v in vals if v is not None]
            if vals:
                ax.axhline(st.mean(vals), color=col, ls=ls, lw=1.1,
                           label=f"{lab} (mean {st.mean(vals):.5f})")
        ax.set_xticks(xs)
        ax.set_xticklabels([p.replace("shift_", "").replace("emb2_", "")
                            for p in pids], rotation=90, fontsize=6)
        ax.set_ylabel("warp nTRE")
        ax.set_title(ds_name)
        ax.grid(alpha=0.25, axis="y")
        ax.axhline(0.01, color="r", ls="--", lw=0.7, alpha=0.6)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("Centre-point 2x2 (multi-view x rigid tail), per task; "
                 "solid = rigid tail on, dashed = tail off")
    fig.tight_layout(rect=(0, 0.16, 1, 0.97))
    fig.savefig(os.path.join(root, "figures", "fig1_center_combo_paired.png"),
                dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, len(dss), figsize=(6.0 * len(dss), 6.6))
    axes = np.atleast_2d(axes)
    for j, ds_name in enumerate(dss):
        def val(grp, m):
            return mean([r[m] for r in rows if r["dataset"] == ds_name and
                         r["group"] == grp])
        x = np.arange(len(GROUPS))
        ax = axes[0, j]
        ax.bar(x - 0.19, [val(g, "plan_acc") or 0 for g in GROUPS], width=0.36,
               color=[COLOURS[g] for g in GROUPS], alpha=0.9, label="plan acc")
        ax.bar(x + 0.19, [val(g, "geom_acc") or 0 for g in GROUPS], width=0.36,
               color=[COLOURS[g] for g in GROUPS], alpha=0.45, hatch="//",
               label="geom acc")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[g].replace(" ", "\n") for g in GROUPS],
                           fontsize=6.5)
        pmax = max([0.5] + [val(g, "plan_acc") or 0 for g in GROUPS]
                   + [val(g, "geom_acc") or 0 for g in GROUPS])
        ax.set_ylim(min(0.35, pmax * 0.6), 1.28)
        for i, g in enumerate(GROUPS):
            p, q = val(g, "plan_acc"), val(g, "geom_acc")
            if p:
                ax.text(i - 0.19, p + 0.01, f"{p:.3f}", ha="center",
                        fontsize=6.2)
            if q:
                ax.text(i + 0.19, q + 0.01, f"{q:.3f}", ha="center",
                        fontsize=6.2, alpha=0.75)
        ax.set_title(f"{ds_name}: correspondence", fontsize=9)
        ax.legend(fontsize=6.5, loc="upper center", ncol=2, frameon=False,
                  bbox_to_anchor=(0.5, 1.02))
        ax.grid(alpha=0.25, axis="y")
        ax = axes[1, j]
        tr = [val(g, "transport_ntre") for g in GROUPS]
        ax.bar(x, [v or 0 for v in tr], color=[COLOURS[g] for g in GROUPS],
               alpha=0.9)
        for i, v in enumerate(tr):
            if v:
                ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[g].replace(" ", "\n") for g in GROUPS],
                           fontsize=6.5)
        ax.set_ylabel("transport nTRE")
        ax.set_title(f"{ds_name}: transport (identical within a pair)",
                     fontsize=9)
        ax.grid(alpha=0.25, axis="y")
    fig.suptitle("Correspondence & transport: the tail does not move the plan")
    fig.tight_layout()
    fig.savefig(os.path.join(root, "figures", "fig2_center_combo_corr.png"),
                dpi=180)
    plt.close(fig)

    # ---- console + machine-readable dump --------------------------------
    out_json = {"n_rows": len(rows), "n_pairs_scored": len([r for r in rows
                                                           if not r["is_reference"]]),
                "summary": summary, "paired_effects": effects,
                "plan_transport_invariance": inv,
                "switch_audit": {f"{k[0]}|{k[1]}": v for k, v in audits.items()}}
    with open(os.path.join(root, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out_json, f, ensure_ascii=False, indent=1, default=str)

    print(f"rows={len(rows)} summary={len(summary)} strata={len(strata)} "
          f"effects={len(effects)}")
    for s in summary:
        print(f"{s['dataset']:8s} {s['group']:26s} ntre={s['warp_ntre']:.6f} "
              f"plan={'-' if s['plan_acc'] is None else round(s['plan_acc'],4)} "
              f"geom={'-' if s['geom_acc'] is None else round(s['geom_acc'],4)} "
              f"tr={'-' if s['transport_ntre'] is None else round(s['transport_ntre'],6)} "
              f"ot={s['ot_calls']} gu={s['geometry_updates']} "
              f"e2e={'-' if s['end_to_end_s'] is None else round(s['end_to_end_s'],2)}")
    print("invariance:", json.dumps(inv, ensure_ascii=False))
    print("CENTER_COMBO_EVAL_DONE")


if __name__ == "__main__":
    main()
