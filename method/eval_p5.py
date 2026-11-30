#!/usr/bin/env python
"""P5 evaluator + shared helpers for train_p5_cost.py.

Only this module (and the trainer's loss) opens supervision.npz. The P5
solver never receives truth. Records every field required by the P5 protocol,
including per-pair and POOLED (edge-level) delta_C statistics.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os

import numpy as np
import torch
import yaml

from aggreg.data.feature_pca import load_extractor
from aggreg.p5_inference import DEFAULT_P5, prepare_frozen, solve_pair_p5
from aggreg.predict import checkpoint_uses_feedback, load_checkpoint
from aggreg.residual_cost import (ResidualCostHead, STATE_SCHEMA,
                                 delta_stats)
from run_p3 import build_observation

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)

ARM_MODE = {"b0": "none", "b1": "bias", "b2": "edge_zerores", "b3": "edge"}
TISSUE = "seqFISH embryo1 s1"
SLICE = {"shift_val": "z5 optical plane (identity-shifted, SAME physical slice)",
         "test_locked": "z2 (locked test; NOT used for selection)",
         "train": "z2 (training region)"}


def sha16_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def sha16_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True,
                                     default=str).encode()).hexdigest()[:16]


def load_config(path="configs/p5_cost.yaml"):
    with open(path) as f:
        c = yaml.safe_load(f)
    cfg = dict(DEFAULT_P5)
    cfg.update(c["p3_locked"])
    cfg["w_delta_obj"] = float(c["cost"]["w_delta_obj"])
    cfg["residual_clip"] = float(c["cost"]["residual_clip"])
    return c, cfg


def load_model(ckpt_path):
    ck_raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    flags = {"use_feedback_trained": bool(checkpoint_uses_feedback(ck_raw)),
             "use_feedback_inference": True,
             "source": "checkpoint_uses_feedback(ablation=a0_capacity)",
             "checkpoint_model_flags_present": "model_flags" in ck_raw}
    model, _ = load_checkpoint(ckpt_path, use_feedback=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, flags


def build_caches(model, manifest_path, extractor_path, cfg):
    """Precompute frozen contexts + truth (truth stays OUT of the solver)."""
    ex = load_extractor(extractor_path)
    entries = [json.loads(l) for l in open(manifest_path)]
    caches = []
    for e in entries:
        o, cv, fc, meta, clat = build_observation(e["dir"], ex)
        frozen = prepare_frozen(model, o, fc, clat, cfg)
        sup = dict(np.load(os.path.join(e["dir"], "supervision.npz")))
        caches.append({
            "entry": e, "o": o, "fc": fc, "clat": clat, "meta": meta,
            "frozen": frozen, "sup": sup,
            "true_spot": torch.tensor(np.asarray(sup["spot_of_cell_fine"]),
                                      dtype=torch.long, device=o.source_counts.device),
            "gt": torch.tensor(np.asarray(sup["gt"]), dtype=torch.float64,
                               device=o.source_counts.device),
            "n_true": np.asarray(sup["n_cells_fine"], dtype=np.float64),
        })
    return caches


def load_head(ckpt_path, expected_mode, eps_ot, g_dim, device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    required = ("state_dict", "head_mode", "state_schema", "model_flags",
                "config", "config_hash", "checkpoint_hash",
                "train_manifest_hash", "val_manifest_hash",
                "code_version", "trainable_params", "optimizer_state", "step",
                "selection_rule", "best_metric")
    missing = [k for k in required if k not in ck]
    if missing:
        raise ValueError(f"P5 checkpoint missing fields {missing}; refusing to guess")
    if ck["head_mode"] != expected_mode:
        raise ValueError(f"head_mode {ck['head_mode']!r} != arm {expected_mode!r}")
    if dict(ck["state_schema"]) != dict(STATE_SCHEMA):
        raise ValueError("state_schema mismatch; refusing to load")
    if not ck["model_flags"].get("use_feedback_inference"):
        raise ValueError("model_flags.use_feedback_inference must be explicit True")
    if sha16_obj(ck["config"]) != ck["config_hash"]:
        raise ValueError("config_hash mismatch; refusing to load")
    head = ResidualCostHead(g_dim=g_dim, eps_ot=eps_ot,
                            head_mode=ck["head_mode"])
    head.load_state_dict(ck["state_dict"])
    head.to(device).eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head, ck


def evaluate_arm(model, head, caches, cfg, arm, seed, tag, eps_ot,
                 split="shift_val"):
    """Returns (rows, aggregate dict). Truth used only here."""
    rows = []
    pooled = {"sum": 0.0, "sumsq": 0.0, "sat": 0.0, "n": 0, "absmax": 0.0}
    for c in caches:
        o, e, meta = c["o"], c["entry"], c["meta"]
        out = solve_pair_p5(model, o, c["fc"], head, cfg,
                            coarse_lattice=c["clat"], frozen=c["frozen"],
                            diff_last_round=False)
        pi = out["pi"].detach()
        n, m = pi.shape
        cond = pi * n
        true_spot = c["true_spot"]
        nll = float((-torch.log(cond[torch.arange(n, device=pi.device),
                                        true_spot].clamp_min(1e-30))).mean())
        D = float(meta["diag"])
        warp = out["pred_xy_warp"].detach().to(torch.float64)
        transp = out["pred_xy_transport"].detach().to(torch.float64)
        gt = c["gt"]
        warp_ntre = float((torch.linalg.norm(warp - gt, dim=1) / D).mean())
        transp_ntre = float((torch.linalg.norm(transp - gt, dim=1) / D).mean())
        acc = float((cond.argmax(1) == true_spot).float().mean())
        ent = -(torch.where(cond > 0, cond * torch.log(cond + 1e-30),
                            torch.zeros_like(cond))).sum(1)
        eff_cols = float(torch.exp(ent).mean())
        n_hat = out["n_hat"].detach().cpu().numpy().astype(np.float64)
        n_from_plan = (n * pi.sum(0)).detach().cpu().numpy().astype(np.float64)
        dc = out["delta_C_fixed"].detach()
        st = delta_stats(dc, eps_ot=eps_ot)
        pooled["sum"] += float(dc.sum())
        pooled["sumsq"] += float((dc * dc).sum())
        pooled["sat"] += st["sat_frac"] * st["n_edges"]
        pooled["n"] += st["n_edges"]
        pooled["absmax"] = max(pooled["absmax"], st["delta_absmax"])
        row = {
            "arm": arm, "checkpoint_seed": seed, "tag": tag,
            "pair_id": e["pair_id"], "tissue": TISSUE,
            "slice": SLICE.get(split, split),
            "split": split, "N": n, "M": m, "G": o.source_counts.shape[1],
            "f_fine": meta["f_fine"], "n_source": meta["n_source"],
            "val_member_nll": nll,
            "warp_ntre": warp_ntre, "transport_ntre": transp_ntre,
            "correspondence_acc": acc,
            "plan_row_err": float((pi.sum(1) - 1.0 / n).abs().max()),
            "plan_eff_cols": eff_cols,
            "capacity_mae_frozen": float(np.abs(n_hat - c["n_true"]).mean()),
            "capacity_mae_from_plan": float(np.abs(n_from_plan - c["n_true"]).mean()),
            "delta_C_mean": st["delta_mean"], "delta_C_std": st["delta_std"],
            "delta_C_absmax": st["delta_absmax"], "delta_C_sat_frac": st["sat_frac"],
            "ot_calls": int(out["ot_calls"]),
            "n_iterations": int(out["n_iterations"]),
            "backtracks": int(sum(r["backtracks"] for r in out["rounds"])),
            "walltime_s": float(out["walltime"]),
        }
        rows.append(row)
    num = ["val_member_nll", "warp_ntre", "transport_ntre",
           "correspondence_acc", "plan_row_err", "plan_eff_cols",
           "capacity_mae_frozen", "capacity_mae_from_plan",
           "delta_C_mean", "delta_C_std", "delta_C_sat_frac",
           "ot_calls", "n_iterations", "backtracks", "walltime_s"]
    agg = {k: float(np.mean([r[k] for r in rows])) for k in num}
    mean = pooled["sum"] / max(pooled["n"], 1)
    agg["delta_C_pooled_edge_mean"] = float(mean)
    agg["delta_C_pooled_edge_std"] = float(math.sqrt(max(
        pooled["sumsq"] / max(pooled["n"], 1) - mean ** 2, 0.0)))
    agg["delta_C_pooled_edge_sat_frac"] = float(pooled["sat"] / max(pooled["n"], 1))
    agg["delta_C_pooled_edge_absmax"] = float(pooled["absmax"])
    agg["n_pairs"] = len(rows)
    return rows, agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/p5_cost.yaml")
    ap.add_argument("--arm", required=True, choices=["b0", "b1", "b2", "b3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ckpt", default=None,
                    help="P5 head checkpoint (required unless arm=b0)")
    ap.add_argument("--which", default="best")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="shift_val")
    ap.add_argument("--val-manifest", default=None)
    ap.add_argument("--val-pca", default=None)
    args = ap.parse_args()
    conf, cfg = load_config(args.config)
    os.makedirs(args.out, exist_ok=True)
    manifest = args.val_manifest or os.path.join(
        os.path.dirname(conf["training"]["val_manifest"]),
        args.split + ".jsonl")
    pca = args.val_pca or conf["training"]["val_feature_pca"]
    model_path = f"outputs/{conf['base_checkpoint_arm']}/seed{args.seed}/best.pt"
    model, flags = load_model(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    caches = build_caches(model, manifest, pca, cfg)
    g_dim = caches[0]["o"].source_counts.shape[1]
    eps = model.eps
    if args.arm == "b0":
        head = ResidualCostHead(g_dim=g_dim, eps_ot=eps,
                                head_mode="none").to(device)
        head_ck = None
    else:
        if not args.ckpt:
            raise SystemExit("trained arms require --ckpt")
        head, head_ck = load_head(args.ckpt, ARM_MODE[args.arm], eps,
                                  g_dim, device)
    tag = f"{args.arm}_s{args.seed}_{args.which}"
    rows, agg = evaluate_arm(model, head, caches, cfg, args.arm, args.seed,
                             tag, eps, split=args.split)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(args.out, "per_pair.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    json.dump({"arm": args.arm, "seed": args.seed, "which": args.which,
               "tag": tag, "split": args.split, "model_flags": flags,
               "head_checkpoint": args.ckpt,
               "head_step": head_ck["step"] if head_ck else None,
               "head_best_metric": head_ck.get("best_metric") if head_ck else None,
               "config_hash": sha16_obj(cfg), "config": cfg,
               "aggregate": agg},
              open(os.path.join(args.out, "summary.json"), "w"),
              indent=1, default=str)
    print(json.dumps({"arm": args.arm, "which": args.which, "aggregate": agg},
                     indent=1))


if __name__ == "__main__":
    main()
