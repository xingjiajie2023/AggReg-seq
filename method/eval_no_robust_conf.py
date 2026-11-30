#!/usr/bin/env python
"""Scoring for the P0 no-robust-conf ablation (24 tasks, dev and embryo2).

This is the ONLY script in this round that opens supervision.npz.
Metric definitions are the project-locked ones (eval_p3.py::ntre):

  err_i    = ||pred_i - gt_i|| / D,   D = meta.json::diag
  plan_acc = (argmax(N*Pi, 1) == spot_of_cell_fine).mean()
  geom_acc = (nearest observable fine spot == spot_of_cell_fine).mean()

The default C3 rows are READ from the frozen centre-combo table (never
re-scored here), so the paired differences use one common scoring rule.
dev and embryo2 are always summarised separately.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import numpy as np
import yaml

from eval_p3 import ntre

ARM = "C3_no_robust_conf"
DEFAULT_TABLE = "outputs/center_combo_ablation_v1/per_pair.csv"
DEFAULT_GROUP = "C3_center_fine_tail"


def load_npz(p):
    return dict(np.load(p, allow_pickle=False))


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
    plan = (float(((pi * pi.shape[0]).argmax(1) == spm).mean())
            if pi.ndim == 2 and pi.shape[0] == pred.shape[0]
            and pi.shape[1] >= n_spot else None)
    spot_xy = np.asarray(obs["fine_xy"], dtype=np.float64)
    d2 = ((pred[:, None, :] - spot_xy[None]) ** 2).sum(-1)
    geom = float((d2.argmin(1) == spm).mean())

    def fnum(key):
        if key not in z:
            return None
        a = np.asarray(z[key])
        if a.size == 0:
            return None
        try:
            return float(a.reshape(-1)[0])
        except Exception:
            return None

    i0 = np.asarray(z["pred_I0"], dtype=np.float64) if "pred_I0" in z else None
    i0_ntre = ntre(i0, gt, D)["ntre_mean"] if i0 is not None else None
    return {"warp_ntre": r["ntre_mean"], "warp_median": r["ntre_med"],
            "warp_p90": r["p90"], "pck_0.01": r["pck_0.01"],
            "pck_0.005": float((err < 0.005).mean()),
            "plan_acc": plan, "geom_acc": geom, "transport_ntre": trans,
            "i0_ntre": i0_ntre,
            "ot_calls": fnum("ot_calls"),
            "geometry_updates": fnum("geometry_updates"),
            "end_to_end_s": fnum("end_to_end_s"),
            "walltime_s": fnum("walltime_s")}


def read_defaults(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["group"] != DEFAULT_GROUP:
                continue
            def g(k):
                try:
                    return float(r[k])
                except Exception:
                    return None
            out[(r["dataset"], r["pair_id"])] = {
                "warp_ntre": g("warp_ntre"), "warp_median": g("warp_median"),
                "warp_p90": g("warp_p90"), "pck_0.01": g("pck_0.01"),
                "pck_0.005": g("pck_0.005"), "plan_acc": g("plan_acc"),
                "geom_acc": g("geom_acc"),
                "transport_ntre": g("transport_ntre"),
                "ot_calls": g("ot_calls"),
                "geometry_updates": g("geometry_updates"),
                "end_to_end_s": g("end_to_end_s")}
    return out


def mean(vals):
    v = [x for x in vals if x is not None]
    return float(np.mean(v)) if v else None


def sd(vals):
    v = [x for x in vals if x is not None]
    return float(np.std(v, ddof=1)) if len(v) > 1 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/no_robust_conf.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--default-table", default=DEFAULT_TABLE)
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = args.out or gcfg["out"]
    defaults = read_defaults(args.default_table)

    rows = []
    for ds_name, ds_cfg in gcfg["datasets"].items():
        entries = [json.loads(l) for l in open(ds_cfg["manifest"],
                                              encoding="utf-8") if l.strip()]
        for e in entries:
            pid = e["pair_id"]
            p = os.path.join(root, "predictions", ARM, ds_name, pid,
                             "predictions.npz")
            if not os.path.isfile(p):
                rows.append({"dataset": ds_name, "pair_id": pid,
                             "state": "missing"})
                continue
            sup = dict(np.load(os.path.join(e["dir"], "supervision.npz"),
                               allow_pickle=False))
            meta = json.load(open(os.path.join(e["dir"], "meta.json")))
            obs = dict(np.load(os.path.join(e["dir"], "observation.npz")))
            m = score_one(load_npz(p), sup, meta, obs)
            d = defaults.get((ds_name, pid), {})
            m.update({"dataset": ds_name, "pair_id": pid, "state": "ok",
                      "N": int(meta["n_source"]),
                      "f_tag": f"f{meta['f_fine']}-{meta['f_coarse']}",
                      "def_ntre": d.get("warp_ntre"),
                      "def_plan_acc": d.get("plan_acc"),
                      "def_geom_acc": d.get("geom_acc"),
                      "def_transport": d.get("transport_ntre")})
            for a, b, k in (("warp_ntre", "def_ntre", "d_ntre"),
                            ("plan_acc", "def_plan_acc", "d_plan"),
                            ("geom_acc", "def_geom_acc", "d_geom"),
                            ("transport_ntre", "def_transport", "d_transport")):
                m[k] = (m[a] - m[b]) if (m.get(a) is not None
                                         and m.get(b) is not None) else None
            m["rel_pct"] = (100.0 * m["d_ntre"] / m["def_ntre"]
                            if m.get("d_ntre") is not None and m["def_ntre"]
                            else None)
            m["verdict"] = ("better" if (m.get("d_ntre") or 0) < -1e-9
                            else ("worse" if (m.get("d_ntre") or 0) > 1e-9
                                  else "same"))
            rows.append(m)

    fields = ["dataset", "pair_id", "state", "N", "f_tag", "warp_ntre",
              "warp_median", "warp_p90", "pck_0.01", "pck_0.005", "plan_acc",
              "geom_acc", "transport_ntre", "i0_ntre", "def_ntre",
              "def_plan_acc", "def_geom_acc", "def_transport", "d_ntre",
              "rel_pct", "d_plan", "d_geom", "d_transport", "verdict",
              "ot_calls", "geometry_updates", "end_to_end_s"]
    os.makedirs(root, exist_ok=True)
    with open(os.path.join(root, "per_pair.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k))
                        for k in fields})

    summary = []
    for ds_name in gcfg["datasets"]:
        ok = [r for r in rows if r["dataset"] == ds_name and r["state"] == "ok"]
        if not ok:
            continue
        d = {"dataset": ds_name, "n_pairs": len(ok), "arm": ARM}
        for k in ("warp_ntre", "warp_median", "warp_p90", "pck_0.01",
                  "pck_0.005", "plan_acc", "geom_acc", "transport_ntre",
                  "def_ntre", "def_plan_acc", "def_geom_acc", "def_transport",
                  "d_ntre", "rel_pct", "d_plan", "d_geom", "d_transport",
                  "ot_calls", "geometry_updates", "end_to_end_s"):
            d[k] = mean([r.get(k) for r in ok])
            if k in ("warp_ntre", "plan_acc", "geom_acc", "transport_ntre",
                     "d_ntre"):
                d[k + "_sd"] = sd([r.get(k) for r in ok])
        d["n_better"] = sum(1 for r in ok if r["verdict"] == "better")
        d["n_worse"] = sum(1 for r in ok if r["verdict"] == "worse")
        d["n_same"] = sum(1 for r in ok if r["verdict"] == "same")
        d["n_plan_better"] = sum(1 for r in ok if (r.get("d_plan") or 0) > 1e-9)
        d["n_plan_worse"] = sum(1 for r in ok if (r.get("d_plan") or 0) < -1e-9)
        summary.append(d)
    if summary:
        with open(os.path.join(root, "summary.csv"), "w", newline="",
                  encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0]),
                              extrasaction="ignore")
            w.writeheader()
            for s in summary:
                w.writerow({k: ("" if s.get(k) is None else s.get(k))
                            for k in w.fieldnames})

    for s in summary:
        print("== %s  n=%d  ntre %.6f (def %.6f, %+.2f%%)  plan %.4f "
              "(def %.4f)  transport %.6f (def %.6f)  b/w/s %d/%d/%d"
              % (s["dataset"], s["n_pairs"], s["warp_ntre"], s["def_ntre"],
                 s["rel_pct"] or 0, s["plan_acc"] or 0, s["def_plan_acc"] or 0,
                 s["transport_ntre"] or 0, s["def_transport"] or 0,
                 s["n_better"], s["n_worse"], s["n_same"]))
    print("rows", len(rows), "ok", sum(1 for r in rows if r["state"] == "ok"))


if __name__ == "__main__":
    main()
