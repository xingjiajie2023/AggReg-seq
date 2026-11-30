#!/usr/bin/env python
"""Six case studies: geometry (fig A) and correspondence + type composition
(fig B). Default C3 only for selection; the composition contrast reuses the
`beta_feedback=0` and `alpha_B2=0` scan payloads (no new inference).

Truth is read HERE, in the evaluation stage only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os

import numpy as np
import yaml

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle

from eval_p3 import ntre

METHOD_COLOUR = {"I0": "#7f7f7f", "C3": "#1f77b4", "Spateo": "#2ca02c"}
CONF_COLOUR = {"default": "#1f77b4", "beta_feedback=0": "#d62728",
               "alpha_B2=0": "#ff7f0e"}
CONF_LABEL = {"default": "C3 default", "beta_feedback=0": r"$\beta_{fb}=0$",
              "alpha_B2=0": r"$\alpha_{B2}=0$"}


def load_npz(p):
    return dict(np.load(p, allow_pickle=False))


def conf_dir(conf):
    """Registry label -> payload directory name."""
    if conf == "default":
        return "default"
    return conf.replace("=", "__").replace(".", "p")


def sha_int(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def metrics(pred, gt, D, spot_xy, spm):
    r = ntre(pred, gt, D)
    d2 = ((pred[:, None, :] - spot_xy[None]) ** 2).sum(-1)
    geom = float((d2.argmin(1) == spm).mean())
    return {"warp_ntre": r["ntre_mean"], "pck_0.01": r["pck_0.01"],
            "geom_acc": geom, "warp_median": r["ntre_med"],
            "warp_p90": r["p90"]}


def plan_entropy(pi, m):
    """Row-conditional entropy of N*Pi, normalised by log(M)."""
    p = pi[:, :m] * pi.shape[0]
    p = p.clip(1e-30)
    return -(p * np.log(p)).sum(1) / np.log(m)


def composition(pi, labels, spm, m, types):
    """n_hat[j,t] = sum_i p_ij 1[l_i=t], normalised per target spot."""
    p = pi[:, :m] * pi.shape[0]
    idx = np.searchsorted(types, labels)
    nh = np.zeros((m, len(types)), dtype=np.float64)
    # accumulate: for each type, column sums of p over cells of that type
    for t in range(len(types)):
        sel = idx == t
        if sel.any():
            nh[:, t] = p[sel].sum(0)
    tot = nh.sum(1, keepdims=True)
    prop = np.where(tot > 0, nh / np.maximum(tot, 1e-30), 0.0)
    unassigned = (tot.squeeze(1) <= 0)
    prop[unassigned] = 0.0
    return prop, unassigned, tot.squeeze(1)


def truth_composition(labels, spm, m, types):
    idx = np.searchsorted(types, labels)
    nt = np.zeros((m, len(types)), dtype=np.float64)
    for t in range(len(types)):
        sel = idx == t
        if sel.any():
            nt[:, t] = np.bincount(spm[sel], minlength=m)
    tot = nt.sum(1, keepdims=True)
    prop = np.where(tot > 0, nt / np.maximum(tot, 1e-30), 0.0)
    return prop, tot.squeeze(1)


def js_div(p, q):
    p = np.asarray(p, dtype=np.float64).clip(1e-12)
    q = np.asarray(q, dtype=np.float64).clip(1e-12)
    m = 0.5 * (p + q)
    return float(0.5 * np.sum(p * np.log2(p / m))
                 + 0.5 * np.sum(q * np.log2(q / m)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/param_case_v1.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = args.out or gcfg["out"]
    proot = os.path.join(root, "parameters")
    cdir = os.path.join(root, "cases")
    fig_dir = os.path.join(root, "figures")
    pd_dir = os.path.join(root, "plot_data")
    for d in (fig_dir, pd_dir):
        os.makedirs(d, exist_ok=True)

    reg = json.load(open(os.path.join(cdir, "case_registry.json"),
                         encoding="utf-8"))
    entries = {}
    for ds_name, ds_cfg in gcfg["datasets"].items():
        entries[ds_name] = {json.loads(l)["pair_id"]: json.loads(l)
                             for l in open(ds_cfg["manifest"],
                                           encoding="utf-8") if l.strip()}

    case_metrics, comp_rows = [], []
    dist_rows = []
    for ds_name, dsdata in reg["datasets"].items():
        sp_root = gcfg["datasets"][ds_name]["spateo_pred_root"]
        for case in dsdata["cases"]:
            pid = case["pair_id"]
            e = entries[ds_name][pid]
            sup = dict(np.load(os.path.join(e["dir"], "supervision.npz"),
                               allow_pickle=False))
            obs = dict(np.load(os.path.join(e["dir"], "observation.npz")))
            meta = json.load(open(os.path.join(e["dir"], "meta.json")))
            D = float(meta["diag"])
            gt = np.asarray(sup["gt"], dtype=np.float64)
            spm = np.asarray(sup["spot_of_cell_fine"])
            spot_xy = np.asarray(obs["fine_xy"], dtype=np.float64)
            hw = np.asarray(obs["fine_halfwidth"], dtype=np.float64)
            labels = np.asarray(sup["labels_source"]).astype(str)

            z = load_npz(os.path.join(proot, "predictions", "default", ds_name,
                                      pid, "predictions.npz"))
            src = np.asarray(z["source_xy"], dtype=np.float64)
            if "pred_I0" not in z:
                raise SystemExit(f"{pid}: pred_I0 missing from payload")
            i0_pred = np.asarray(z["pred_I0"], dtype=np.float64)
            c3_pred = np.asarray(z["pred_xy_warp"], dtype=np.float64)
            m = int(min(z["pi"].shape[1], spot_xy.shape[0]))

            sp_path = os.path.join(sp_root, pid, "spateo_align_spatial.npy")
            sp_pred = (np.load(sp_path).astype(np.float64)
                       if os.path.isfile(sp_path) else None)
            if sp_pred is not None and sp_pred.shape != gt.shape:
                sp_pred = None

            preds = {"I0": i0_pred, "C3": c3_pred}
            if sp_pred is not None:
                preds["Spateo"] = sp_pred

            errs = {k: np.linalg.norm(v - gt, axis=1) / D for k, v in preds.items()}
            vmax = float(np.quantile(np.concatenate(list(errs.values())), 0.99))

            # ---- fig A: geometry overlay per dataset -------------------
            if case["role"] == "K1_typical":
                pass  # geometry panels are drawn per dataset below
            for k, v in preds.items():
                mtr = metrics(v, gt, D, spot_xy, spm)
                case_metrics.append({
                    "dataset": ds_name, "case_role": case["role"],
                    "pair_id": pid, "method": k,
                    "warp_ntre": mtr["warp_ntre"],
                    "warp_median": mtr["warp_median"],
                    "warp_p90": mtr["warp_p90"],
                    "pck_0.01": mtr["pck_0.01"], "geom_acc": mtr["geom_acc"],
                    "plan_acc": (float(((z["pi"][:, :m] * z["pi"].shape[0])
                                        .argmax(1) == spm).mean())
                                 if k == "C3" else None),
                    "transport_ntre": (float(np.linalg.norm(
                        np.asarray(z["pred_xy_transport"]) - gt, axis=1).mean() / D)
                        if k == "C3" else None),
                    "note": ("native plan" if k == "C3"
                             else "no legal native plan in this pipeline"),
                    "n_cells": len(gt)})
                for i, ev in enumerate(errs[k]):
                    dist_rows.append({"dataset": ds_name, "case_role": case["role"],
                                      "pair_id": pid, "method": k,
                                      "cell_index": i, "err": float(ev)})

            # ---- fig B: correspondence contrast ------------------------
            for conf in reg["contrast_configs"]:
                cid = conf_dir(conf)
                p = os.path.join(proot, "predictions", cid, ds_name, pid,
                                 "predictions.npz")
                if not os.path.isfile(p):
                    continue
                zz = load_npz(p)
                pi = np.asarray(zz["pi"], dtype=np.float64)
                mc = int(min(pi.shape[1], spot_xy.shape[0]))
                pred_arg = (pi[:, :mc] * pi.shape[0]).argmax(1)
                ent = plan_entropy(pi, mc)
                plan_acc = float((pred_arg == spm).mean())
                c3p = np.asarray(zz["pred_xy_warp"], dtype=np.float64)
                mtr = metrics(c3p, gt, D, spot_xy, spm)
                tr = float(np.linalg.norm(
                    np.asarray(zz["pred_xy_transport"]) - gt, axis=1).mean() / D)

                types = np.array(sorted(set(labels.tolist())))
                prop, unass, tot = composition(pi, labels, spm, mc, types)
                tprop, ttot = truth_composition(labels, spm, mc, types)
                sup_mask = ttot > 0
                mae = np.full(mc, np.nan)
                jsd = np.full(mc, np.nan)
                for j in np.where(sup_mask)[0]:
                    mae[j] = float(np.abs(prop[j] - tprop[j]).mean())
                    jsd[j] = (1.0 if unass[j] else js_div(prop[j], tprop[j]))
                case_metrics.append({
                    "dataset": ds_name, "case_role": case["role"],
                    "pair_id": pid, "method": f"cfg:{conf}",
                    "warp_ntre": mtr["warp_ntre"],
                    "warp_median": mtr["warp_median"],
                    "warp_p90": mtr["warp_p90"],
                    "pck_0.01": mtr["pck_0.01"], "geom_acc": mtr["geom_acc"],
                    "plan_acc": plan_acc, "transport_ntre": tr,
                    "note": f"mean plan entropy {ent.mean():.4f}, "
                            f"unsupported spots {int((~sup_mask).sum())}, "
                            f"unassigned pred spots {int(unass[sup_mask].sum())}",
                    "n_cells": len(gt),
                    "composition_mae": float(np.nanmean(mae[sup_mask])),
                    "composition_js": float(np.nanmean(jsd[sup_mask])),
                    "annotation_coverage": float(sup_mask.mean())})
                for j in range(mc):
                    if not sup_mask[j]:
                        continue
                    comp_rows.append({
                        "dataset": ds_name, "case_role": case["role"],
                        "pair_id": pid, "config_id": conf, "spot_id": j,
                        "n_true_cells": float(ttot[j]), "mae": mae[j],
                        "js": jsd[j], "pred_total_mass": float(tot[j]),
                        "unassigned": int(unass[j]),
                        "true_entropy": float(-(tprop[j] * np.log2(
                            np.clip(tprop[j], 1e-12, 1))).sum())})

    # ---- write tables ---------------------------------------------------
    keys = ["dataset", "case_role", "pair_id", "method", "warp_ntre",
            "warp_median", "warp_p90", "pck_0.01", "geom_acc", "plan_acc",
            "transport_ntre", "composition_mae", "composition_js",
            "annotation_coverage", "n_cells", "note"]
    with open(os.path.join(cdir, "case_metrics.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in case_metrics:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})
    with open(os.path.join(cdir, "type_composition.csv"), "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0]), extrasaction="ignore")
        w.writeheader()
        w.writerows(comp_rows)
    with open(os.path.join(pd_dir, "case_error_distribution.csv"), "w",
              newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dist_rows[0]))
        w.writeheader()
        w.writerows(dist_rows)

    # =====================================================================
    # FIGURE A : geometry, one document per dataset
    # =====================================================================
    plt.rcParams.update({"font.size": 7.2, "axes.titlesize": 7.6,
                         "axes.labelsize": 7.2})
    for ds_name, dsdata in reg["datasets"].items():
        sp_root = gcfg["datasets"][ds_name]["spateo_pred_root"]
        cases = dsdata["cases"]
        data = []
        for case in cases:
            pid = case["pair_id"]
            e = entries[ds_name][pid]
            sup = dict(np.load(os.path.join(e["dir"], "supervision.npz"),
                               allow_pickle=False))
            obs = dict(np.load(os.path.join(e["dir"], "observation.npz")))
            meta = json.load(open(os.path.join(e["dir"], "meta.json")))
            D = float(meta["diag"])
            gt = np.asarray(sup["gt"], dtype=np.float64)
            spm = np.asarray(sup["spot_of_cell_fine"])
            spot_xy = np.asarray(obs["fine_xy"], dtype=np.float64)
            hw = np.asarray(obs["fine_halfwidth"], dtype=np.float64)
            z = load_npz(os.path.join(proot, "predictions", "default", ds_name,
                                      pid, "predictions.npz"))
            preds = {"I0": np.asarray(z["pred_I0"], dtype=np.float64),
                     "C3": np.asarray(z["pred_xy_warp"], dtype=np.float64)}
            sp = os.path.join(sp_root, pid, "spateo_align_spatial.npy")
            if os.path.isfile(sp):
                a = np.load(sp).astype(np.float64)
                if a.shape == gt.shape:
                    preds["Spateo"] = a
            data.append({"case": case, "gt": gt, "spot_xy": spot_xy, "hw": hw,
                         "D": D, "spm": spm, "preds": preds})
        allerr = np.concatenate([np.linalg.norm(v - d["gt"], axis=1) / d["D"]
                                 for d in data for v in d["preds"].values()])
        vmax = float(np.quantile(allerr, 0.985))
        methods = [k for k in ("I0", "C3", "Spateo")
                   if all(k in d["preds"] for d in data)]

        fig, axes = plt.subplots(len(cases), len(methods),
                                 figsize=(3.05 * len(methods),
                                          2.55 * len(cases)), squeeze=False)
        for i, d in enumerate(data):
            lo = np.minimum(d["gt"].min(0), d["spot_xy"].min(0))
            hi = np.maximum(d["gt"].max(0), d["spot_xy"].max(0))
            pad = 0.05 * float(np.max(hi - lo))
            lo, hi = lo - pad, hi + pad
            for j, meth in enumerate(methods):
                ax = axes[i][j]
                for k in range(len(d["spot_xy"])):
                    ax.add_patch(Rectangle(
                        (d["spot_xy"][k, 0] - d["hw"][k, 0],
                         d["spot_xy"][k, 1] - d["hw"][k, 1]),
                        2 * d["hw"][k, 0], 2 * d["hw"][k, 1],
                        fill=False, lw=0.3, ec="#b0b0b0", zorder=0))
                ax.scatter(d["gt"][:, 0], d["gt"][:, 1], s=1.6, c="#cccccc",
                           lw=0, zorder=1, label="truth (cells)")
                p = d["preds"][meth]
                err = np.linalg.norm(p - d["gt"], axis=1) / d["D"]
                sc = ax.scatter(p[:, 0], p[:, 1], s=3.0, c=err,
                                cmap="viridis", vmin=0, vmax=vmax, lw=0,
                                zorder=2, label=f"{meth} (cells)")
                ax.set_xlim(lo[0], hi[0])
                ax.set_ylim(lo[1], hi[1])
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                mtr = metrics(p, d["gt"], d["D"], d["spot_xy"], d["spm"])
                ax.set_title(f"{meth}  nTRE={mtr['warp_ntre']:.5f}  "
                             f"PCK@1%={mtr['pck_0.01']:.3f}\n"
                             f"geom_acc={mtr['geom_acc']:.3f}", fontsize=6.8)
            pos = axes[i][0].get_position()
            fig.text(0.008, 0.5 * (pos.y0 + pos.y1),
                     f"{d['case']['role']}\n"
                     f"{d['case']['pair_id'].replace('shift_', '').replace('emb2_', '')}",
                     rotation=0, ha="left", va="center", fontsize=6.2)
        cb = fig.colorbar(sc, ax=axes, fraction=0.015, pad=0.02)
        cb.set_label("per-cell error / D (shared scale)", fontsize=6.8)
        fig.suptitle(f"{ds_name}: geometry on the frozen C3 plan — spot boxes "
                     f"(grey outline), truth cells (grey dots), predictions "
                     f"(colour = error/D)", fontsize=8.2)
        fig.subplots_adjust(left=0.16, right=0.88, top=0.90, hspace=0.45)
        fig.savefig(os.path.join(fig_dir, f"figA_geometry_{ds_name}.png"),
                    dpi=300, bbox_inches="tight")
        fig.savefig(os.path.join(fig_dir, f"figA_geometry_{ds_name}.pdf"),
                    bbox_inches="tight")
        plt.close(fig)

        # ---- error distribution (all cells, not just pretty links) ------
        fig, ax = plt.subplots(1, len(methods), figsize=(3.1 * len(methods), 2.5),
                               squeeze=False)
        for j, meth in enumerate(methods):
            a = ax[0][j]
            for i, d in enumerate(data):
                err = np.sort(np.linalg.norm(d["preds"][meth] - d["gt"], axis=1)
                              / d["D"])
                a.plot(err, np.linspace(0, 1, len(err)), lw=1.1,
                       label=d["case"]["role"])
            a.axvline(0.01, color="r", ls="--", lw=0.7)
            a.set_xlabel("error / D")
            a.set_ylabel("cumulative fraction" if j == 0 else "")
            a.set_title(meth)
            a.grid(alpha=0.25)
        ax[0][0].legend(fontsize=6.2, frameon=False)
        fig.suptitle(f"{ds_name}: full error distribution of the three cases "
                     f"(all cells)", fontsize=8)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(os.path.join(fig_dir, f"figA2_cdf_{ds_name}.png"), dpi=300)
        fig.savefig(os.path.join(fig_dir, f"figA2_cdf_{ds_name}.pdf"))
        plt.close(fig)

        # ---- deterministic <=80 cell link figure ------------------------
        fig, axes = plt.subplots(len(cases), len(methods),
                                 figsize=(3.05 * len(methods),
                                          3.05 * len(cases)), squeeze=False)
        for i, d in enumerate(data):
            rng = np.random.default_rng(sha_int(d["case"]["pair_id"]))
            sel = rng.choice(len(d["gt"]), size=min(80, len(d["gt"])),
                             replace=False)
            lo = np.minimum(d["gt"].min(0), d["spot_xy"].min(0))
            hi = np.maximum(d["gt"].max(0), d["spot_xy"].max(0))
            pad = 0.05 * float(np.max(hi - lo))
            for j, meth in enumerate(methods):
                ax = axes[i][j]
                p = d["preds"][meth]
                for k in sel:
                    ax.plot([d["gt"][k, 0], p[k, 0]], [d["gt"][k, 1], p[k, 1]],
                            "-", lw=0.35, color=METHOD_COLOUR.get(meth, "k"),
                            alpha=0.45)
                ax.scatter(d["gt"][sel, 0], d["gt"][sel, 1], s=4, c="k", lw=0,
                           zorder=3)
                ax.scatter(p[sel, 0], p[sel, 1], s=4,
                           c=METHOD_COLOUR.get(meth, "k"), lw=0, zorder=2)
                ax.set_xlim(lo[0] - pad, hi[0] + pad)
                ax.set_ylim(lo[1] - pad, hi[1] + pad)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(meth, fontsize=7)
                if j == 0:
                    ax.set_ylabel(d["case"]["role"], fontsize=6.6)
        fig.suptitle(f"{ds_name}: same 80 hash-selected cells in every panel "
                     f"(black = truth, colour = prediction)", fontsize=8.2)
        fig.savefig(os.path.join(fig_dir, f"figA3_links_{ds_name}.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)

    # =====================================================================
    # FIGURE B : correspondence + type composition
    # =====================================================================
    for ds_name, dsdata in reg["datasets"].items():
        cases = dsdata["cases"]
        confs = reg["contrast_configs"]
        fig, axes = plt.subplots(len(cases), len(confs),
                                 figsize=(2.9 * len(confs),
                                          2.5 * len(cases)), squeeze=False)
        for i, case in enumerate(cases):
            pid = case["pair_id"]
            e = entries[ds_name][pid]
            sup = dict(np.load(os.path.join(e["dir"], "supervision.npz"),
                               allow_pickle=False))
            obs = dict(np.load(os.path.join(e["dir"], "observation.npz")))
            gt = np.asarray(sup["gt"], dtype=np.float64)
            spm = np.asarray(sup["spot_of_cell_fine"])
            spot_xy = np.asarray(obs["fine_xy"], dtype=np.float64)
            for j, conf in enumerate(confs):
                p = os.path.join(proot, "predictions", conf_dir(conf), ds_name,
                                 pid, "predictions.npz")
                if not os.path.isfile(p):
                    axes[i][j].axis("off")
                    continue
                zz = load_npz(p)
                pi = np.asarray(zz["pi"], dtype=np.float64)
                mm = int(min(pi.shape[1], len(spot_xy)))
                arg = (pi[:, :mm] * pi.shape[0]).argmax(1)
                ok = arg == spm
                ent = plan_entropy(pi, mm)
                ax = axes[i][j]
                ax.scatter(spot_xy[:, 0], spot_xy[:, 1], s=5, c="#dddddd",
                           lw=0, zorder=0)
                ax.scatter(gt[ok, 0], gt[ok, 1], s=4.5,
                           c=CONF_COLOUR.get(conf, "#1f77b4"), lw=0,
                           label=f"correct ({ok.mean():.1%})", zorder=2)
                ax.scatter(gt[~ok, 0], gt[~ok, 1], s=5.5, c="#d62728", lw=0,
                           marker="x", label="wrong", zorder=3)
                ax.set_aspect("equal")
                ax.set_xticks([])
                ax.set_yticks([])
                ax.set_title(f"{CONF_LABEL.get(conf, conf)}  "
                             f"plan={ok.mean():.4f}\n"
                             f"mean H={ent.mean():.3f}", fontsize=6.8)
                if i == 0 and j == 0:
                    ax.legend(fontsize=5.6, loc="lower right", frameon=True,
                              framealpha=0.85, edgecolor="none")
            pos = axes[i][0].get_position()
            fig.text(0.008, 0.5 * (pos.y0 + pos.y1),
                     f"{case['role']}\n"
                     f"{pid.replace('shift_', '').replace('emb2_', '')}",
                     rotation=0, ha="left", va="center", fontsize=6.2)
        fig.suptitle(f"{ds_name}: cell→spot correspondence (truth location of "
                     f"each cell, correct vs wrong argmax)", fontsize=8.2)
        fig.subplots_adjust(left=0.16, right=0.99, top=0.90, hspace=0.45)
        fig.savefig(os.path.join(fig_dir, f"figB1_correspondence_{ds_name}.png"),
                    dpi=300)
        fig.savefig(os.path.join(fig_dir, f"figB1_correspondence_{ds_name}.pdf"))
        plt.close(fig)

        # ---- composition heatmaps --------------------------------------
        for ci, case in enumerate(cases):
            pid = case["pair_id"]
            e = entries[ds_name][pid]
            sup = dict(np.load(os.path.join(e["dir"], "supervision.npz"),
                               allow_pickle=False))
            obs = dict(np.load(os.path.join(e["dir"], "observation.npz")))
            labels = np.asarray(sup["labels_source"]).astype(str)
            spm = np.asarray(sup["spot_of_cell_fine"])
            m_all = len(np.asarray(obs["fine_xy"]))
            zdef = load_npz(os.path.join(proot, "predictions", "default",
                                         ds_name, pid, "predictions.npz"))
            m_use = int(min(np.asarray(zdef["pi"]).shape[1], m_all))
            types = np.array(sorted(set(labels.tolist())))
            tprop, ttot = truth_composition(labels, spm, m_use, types)
            keep = np.where(ttot > 0)[0]
            lab_idx = np.searchsorted(types, labels)
            freq = np.bincount(lab_idx, minlength=len(types))
            top = np.argsort(-freq)[:int(gcfg["cases"]["type_composition"]
                                         ["top_k_types"])]
            cols, names = list(top), [str(types[t]) for t in top]
            rest = [t for t in range(len(types)) if t not in set(top)]
            def reduce_prop(prop):
                arr = [prop[:, t] for t in cols]
                if rest:
                    arr.append(prop[:, rest].sum(1))
                return np.stack(arr, 1)
            mats = [("truth", reduce_prop(tprop))]
            for conf in reg["contrast_configs"]:
                p = os.path.join(proot, "predictions", conf_dir(conf), ds_name,
                                 pid, "predictions.npz")
                if not os.path.isfile(p):
                    continue
                zz = load_npz(p)
                pi = np.asarray(zz["pi"], dtype=np.float64)
                if pi.shape[1] < m_use:
                    continue
                prop, unass, _ = composition(pi, labels, spm, m_use, types)
                mats.append((CONF_LABEL.get(conf, conf), reduce_prop(prop)))
            names = names + (["Other"] if rest else [])
            fig, axes = plt.subplots(1, len(mats),
                                     figsize=(2.45 * len(mats), 3.4),
                                     squeeze=False)
            vmax = max(float(np.max(mm)) for _, mm in mats)
            for j, (name, mat) in enumerate(mats):
                ax = axes[0][j]
                im = ax.imshow(mat[keep][:, :], aspect="auto", cmap="magma",
                               vmin=0, vmax=vmax, interpolation="nearest")
                ax.set_yticks([])
                ax.set_xticks(range(len(names)))
                ax.set_xticklabels(names, rotation=90, fontsize=5.4)
                ax.set_title(name, fontsize=7)
                if j == 0:
                    ax.set_ylabel(f"spots with truth ({len(keep)})", fontsize=6.4)
            fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01).set_label(
                "predicted / true cell-type proportion", fontsize=6)
            fig.suptitle(f"{ds_name} {case['role']} {pid}: cell-type "
                         f"composition per target spot", fontsize=8)
            fig.savefig(os.path.join(
                fig_dir, f"figB2_composition_{ds_name}_{case['role']}.png"),
                dpi=300, bbox_inches="tight")
            plt.close(fig)

    print("case_metrics rows", len(case_metrics), "composition rows",
          len(comp_rows))
    print("wrote figures to", fig_dir)


if __name__ == "__main__":
    main()
