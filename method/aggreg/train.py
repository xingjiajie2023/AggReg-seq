"""Training entry: A0-A3 ablations over nested pairs, capacity warmup, val selection."""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random

import numpy as np
import torch
import torch.nn.functional as F

from aggreg.data.feature_pca import load_extractor, transform_features
from aggreg.data.nested_builder import load_pair
from aggreg.losses import ABLATION_FLAGS, count_consistency, plan_consistency, supervised_losses
from aggreg.models.model import AggRegModel
from aggreg.data.contracts import Observation

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def obs_to_tensors(obs, feats, device, with_coarse=True):
    """Build Observation (model-visible only) from saved arrays + frozen features."""
    X = torch.tensor(np.asarray(obs["source_counts"].todense()), dtype=torch.float32)
    Yf = torch.tensor(np.asarray(obs["fine_counts"].todense()), dtype=torch.float32)
    o = Observation(
        source_xy=torch.tensor(np.asarray(obs["source_xy"]), dtype=torch.float32),
        target_xy=torch.tensor(np.asarray(obs["fine_xy"]), dtype=torch.float32),
        source_counts=X, target_counts=Yf,
        source_features=torch.tensor(feats["source"], dtype=torch.float32),
        target_features=torch.tensor(feats["fine"], dtype=torch.float32),
        target_halfwidth=torch.tensor(np.asarray(obs["fine_halfwidth"]), dtype=torch.float32),
        gene_ids=[str(g) for g in np.asarray(obs["gene_ids"])],
        observation_relation=str(np.asarray(obs["observation_relation"])),
        source_ids=[str(s) for s in np.asarray(obs["source_ids"])],
        target_ids=[f"spot{i}" for i in range(Yf.shape[0])],
    )
    o.audit_for_prediction()
    out = {"fine": o.to(device)}
    if with_coarse and "coarse_counts" in obs:
        Yc = torch.tensor(np.asarray(obs["coarse_counts"].todense()), dtype=torch.float32)
        oc = Observation(
            source_xy=o.source_xy, target_xy=torch.tensor(np.asarray(obs["coarse_xy"]), dtype=torch.float32),
            source_counts=X, target_counts=Yc,
            source_features=o.source_features,
            target_features=torch.tensor(feats["coarse"], dtype=torch.float32),
            target_halfwidth=torch.tensor(np.asarray(obs["coarse_halfwidth"]), dtype=torch.float32),
            gene_ids=o.gene_ids, observation_relation=o.observation_relation,
            source_ids=o.source_ids,
        )
        oc.audit_for_prediction()
        out["coarse"] = oc.to(device)
        out["parent"] = torch.tensor(np.asarray(obs["parent"]), dtype=torch.long, device=device)
    return out


def sup_to_tensors(sup, device):
    return {
        "cell_to_spot": torch.tensor(np.asarray(sup["spot_of_cell_fine"]), dtype=torch.long, device=device),
        "n_cells_b": torch.tensor(np.asarray(sup["n_cells_fine"]), dtype=torch.float32, device=device),
        "true_target_xy": torch.tensor(np.asarray(sup["gt"]), dtype=torch.float32, device=device),
    }


def load_features(pair_dir, extractor):
    obs, sup, meta = load_pair(pair_dir)
    feats = {
        "source": transform_features(obs["source_counts"], extractor),
        "fine": transform_features(obs["fine_counts"], extractor),
    }
    if "coarse_counts" in obs:
        feats["coarse"] = transform_features(obs["coarse_counts"], extractor)
    return obs, sup, meta, feats


def run_validation(model, val_entries, extractor, ablation):
    model.eval()
    ntres = []
    with torch.no_grad():
        for e in val_entries:
            obs, sup, meta, feats = load_features(e["dir"], extractor)
            t = obs_to_tensors(obs, feats, DEV, with_coarse=False)
            pred = model(t["fine"])
            gt = torch.tensor(np.asarray(sup["gt"]), dtype=torch.float32, device=DEV)
            D = float(meta["diag"])
            ntre = ((pred["pred_xy_warp"] - gt).norm(dim=1) / D).mean().item()
            ntres.append(ntre)
    model.train()
    return float(np.mean(ntres))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--train-seed", type=int, default=0)
    args = ap.parse_args()
    import yaml
    cfg = yaml.safe_load(open(args.config))
    ablation = cfg["ablation"]
    flags = dict(ABLATION_FLAGS[ablation])
    use_nested = ablation == "a3_full"
    model_flags = {"use_feedback": ablation in ("a2_feedback", "a3_full")}

    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)
    random.seed(args.train_seed)

    root = os.path.expanduser(cfg.get("manifest_root") or cfg["data"]["manifest_root"])
    train = [json.loads(l) for l in open(os.path.join(root, "train.jsonl"))]
    val = [json.loads(l) for l in open(os.path.join(root, "val.jsonl"))]
    extractor = load_extractor(os.path.join(root, "feature_pca.npz"))

    model = AggRegModel(
        frozen_dim=extractor["n_components"],
        adapter_hidden=cfg["model"]["adapter_hidden_dim"],
        matching_dim=cfg["model"]["matching_dim"],
        refinement_rounds=cfg["model"]["refinement_rounds"],
        epsilon=cfg["transport"]["epsilon"], tau_target=cfg["transport"]["tau_target"],
        train_iterations=cfg["transport"]["train_iterations"],
        **model_flags).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["warmup_lr"],
                            weight_decay=cfg["training"]["weight_decay"])

    out_root = os.path.expanduser(cfg.get("output_root") or cfg["data"].get("output_root", "outputs"))
    out_dir = os.path.join(out_root, f"{ablation}", f"seed{args.train_seed}")
    os.makedirs(out_dir, exist_ok=True)
    log = open(os.path.join(out_dir, "training_log.jsonl"), "w")
    w = cfg["loss_weights"]
    best_val, best_state = math.inf, None
    joint_lr = cfg["training"]["joint_lr"]
    max_steps = cfg["training"]["max_joint_steps"]
    warmup = cfg["training"]["capacity_warmup_steps"]

    for step in range(max_steps):
        e = train[np.random.randint(len(train))]
        obs, sup, meta, feats = load_features(e["dir"], extractor)
        t = obs_to_tensors(obs, feats, DEV, with_coarse=use_nested)
        st = sup_to_tensors(sup, DEV)
        pred_f = model(t["fine"])
        D = float(meta["diag"])

        phase_flags = dict(flags)
        if step < warmup:  # capacity warmup: supervision anchors only
            phase_flags = {"correspondence": True, "capacity": True,
                           "coordinate": False, "reconstruction": False}
        loss_out = supervised_losses(pred_f, st, D, w, phase_flags)
        loss = loss_out["total"]
        branch_names = [k for k in loss_out if k != "total"]
        if use_nested and step >= warmup:
            pred_c = model(t["coarse"])
            st_c = {"cell_to_spot": None, "n_cells_b": torch.tensor(
                np.asarray(sup["n_cells_coarse"]), dtype=torch.float32, device=DEV),
                "true_target_xy": None}
            # coarse view: capacity + reconstruction only (no cell-level truth in coarse frame)
            loss_c = w["count"] * F.smooth_l1_loss(
                torch.log1p(pred_c["n_hat"]),
                torch.log1p(st_c["n_cells_b"]))
            loss_c = loss_c + w["reconstruction"] * pred_c["deviance"] if flags.get("reconstruction") else loss_c
            loss = loss + loss_c
            loss = loss + w["scale_plan"] * plan_consistency(pred_f, pred_c, t["parent"])
            loss = loss + w["scale_count"] * count_consistency(pred_f, pred_c, t["parent"])
            branch_names += ["coarse_total", "scale_plan", "scale_count"]

        opt.zero_grad()
        loss.backward()
        gnorms = {n_: p_.grad.norm().item() for n_, p_ in model.named_parameters()
                  if p_.grad is not None}
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip_norm"])
        opt.step()
        if step == warmup:
            for g in opt.param_groups:
                g["lr"] = joint_lr

        if step % 20 == 0 or step == max_steps - 1:
            rec = {"step": step, "loss": float(loss.detach()), "lr": opt.param_groups[0]["lr"],
                   **{k: float(v.detach()) for k, v in loss_out.items() if k != "total"},
                   "grad_norm_total": float(sum(gnorms.values()))}
            log.write(json.dumps(rec) + "\n")
            log.flush()
        if (step + 1) % cfg["training"]["validation_interval"] == 0 or step == max_steps - 1:
            v = run_validation(model, val, extractor, ablation)
            log.write(json.dumps({"step": step, "val_ntre_warp": v}) + "\n")
            log.flush()
            if v < best_val:
                best_val = v
                best_state = copy.deepcopy(model.state_dict())
                torch.save({"state_dict": best_state, "config": args.config,
                            "ablation": ablation, "train_seed": args.train_seed,
                            "val_ntre_warp": v, "step": step},
                           os.path.join(out_dir, "best.pt"))
    log.close()
    json.dump({"ablation": ablation, "train_seed": args.train_seed,
               "best_val_ntre_warp": best_val, "steps": max_steps,
               "flags": flags, "model_flags": model_flags},
              open(os.path.join(out_dir, "run_summary.json"), "w"), indent=1)
    print(json.dumps({"ablation": ablation, "seed": args.train_seed,
                      "best_val_ntre_warp": best_val}))


if __name__ == "__main__":
    main()
