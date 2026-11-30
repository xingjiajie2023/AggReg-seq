"""Prediction entry: Observation-only inference; saves plans, capacities, coords."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from aggreg.data.feature_pca import load_extractor, transform_features
from aggreg.data.nested_builder import load_pair
from aggreg.models.model import AggRegModel

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def checkpoint_uses_feedback(ck):
    """Resolve the feedback switch for a checkpoint.

    P2 checkpoints written before this fix do not carry ``model_flags``; the
    previous default of True silently evaluated A0/A1 with feedback enabled,
    which changes the arm semantics (val nTRE 0.0934 -> 0.0249 on the same
    A0 weights). Fall back to the recorded ablation name instead.
    """
    flags = ck.get("model_flags") or {}
    if "use_feedback" in flags:
        return bool(flags["use_feedback"])
    ablation = str(ck.get("ablation", ""))
    if ablation:
        return ablation.startswith(("a2", "a3"))
    raise ValueError("checkpoint has neither model_flags nor ablation name")


def _config_from_checkpoint(ck):
    """Checkpoints store the config *path* (older runs) or a dict; normalise it."""
    import yaml
    cfg = ck.get("config")
    if isinstance(cfg, str):
        p = os.path.expanduser(cfg)
        if os.path.exists(p):
            try:
                return yaml.safe_load(open(p)) or {}
            except Exception:
                return {}
        return {}
    return cfg if isinstance(cfg, dict) else {}


def load_checkpoint(path, use_feedback=None, inference_iterations=None):
    ck = torch.load(path, map_location=DEV, weights_only=False)
    # reconstruct dims from state dict
    sd = ck["state_dict"]
    frozen = sd["adapter.residual.0.weight"].shape[1]
    match = sd["adapter.proj.weight"].shape[0]
    if use_feedback is None:
        use_feedback = checkpoint_uses_feedback(ck)
    cfg = _config_from_checkpoint(ck)
    tr = cfg.get("transport") or {}
    md = cfg.get("model") or {}
    # inference budget comes from the config (200), not the training budget (80)
    iters = inference_iterations or tr.get("inference_iterations") or 80
    model = AggRegModel(frozen_dim=frozen, matching_dim=match,
                        refinement_rounds=md.get("refinement_rounds", 3),
                        epsilon=tr.get("epsilon", 0.05),
                        tau_target=tr.get("tau_target", 1.0),
                        train_iterations=int(iters),
                        use_feedback=use_feedback,
                        ridge=(cfg.get("geometry") or {}).get("ridge", 1e-5))
    model.load_state_dict(sd)
    model.to(DEV).eval()
    return model, ck


def predict_pair(model, pair_dir, extractor, inference_iterations=None):
    obs, sup, meta = load_pair(pair_dir)
    X = obs["source_counts"]
    Y = obs["fine_counts"]
    feats = {
        "source": transform_features(X, extractor),
        "fine": transform_features(Y, extractor),
    }
    from aggreg.data.contracts import Observation
    o = Observation(
        source_xy=torch.tensor(np.asarray(obs["source_xy"]), dtype=torch.float32),
        target_xy=torch.tensor(np.asarray(obs["fine_xy"]), dtype=torch.float32),
        source_counts=torch.tensor(np.asarray(X.todense()), dtype=torch.float32),
        target_counts=torch.tensor(np.asarray(Y.todense()), dtype=torch.float32),
        source_features=torch.tensor(feats["source"], dtype=torch.float32),
        target_features=torch.tensor(feats["fine"], dtype=torch.float32),
        target_halfwidth=torch.tensor(np.asarray(obs["fine_halfwidth"]), dtype=torch.float32),
        gene_ids=[str(g) for g in np.asarray(obs["gene_ids"])],
        observation_relation=str(np.asarray(obs["observation_relation"])),
        source_ids=[str(s) for s in np.asarray(obs["source_ids"])],
    )
    o.audit_for_prediction()   # hard stop if truth leaked
    n = o.source_counts.shape[0]
    m = o.target_counts.shape[0]
    pi0 = torch.full((n, m), 1.0 / (n * m), device=DEV)
    with torch.no_grad():
        pred = model(o)
    return obs, sup, meta, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--feature-pca", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    args.output = os.path.expanduser(args.output)
    if os.path.exists(args.output):
        raise SystemExit(f"refusing to overwrite existing prediction dir: {args.output}")
    os.makedirs(args.output, exist_ok=True)
    model, ck = load_checkpoint(args.checkpoint)
    extractor = load_extractor(args.feature_pca)
    entries = [json.loads(l) for l in open(args.manifest)]
    for e in entries:
        obs, sup, meta, pred = predict_pair(model, e["dir"], extractor)
        pd = os.path.join(args.output, e["pair_id"])
        os.makedirs(pd, exist_ok=True)
        np.savez_compressed(
            os.path.join(pd, "predictions.npz"),
            pi=pred["pi"].cpu().numpy().astype(np.float32),
            pred_xy_warp=pred["pred_xy_warp"].cpu().numpy(),
            pred_xy_transport=pred["pred_xy_transport"].cpu().numpy(),
            theta=pred["theta"].cpu().numpy(),
            source_xy=np.asarray(obs["source_xy"]),
            coord_diag=np.array([meta["diag"]]),
            pair_id=np.array(e["pair_id"]))
        np.savez_compressed(
            os.path.join(pd, "capacity_predictions.npz"),
            n_hat=pred["n_hat"].cpu().numpy(),
            n_from_plan=pred["n_from_plan"].cpu().numpy(),
            libsize_proxy=(obs["fine_counts"].sum(1) /
                           max(obs["source_counts"].sum(), 1e-9)))
    json.dump({"checkpoint": args.checkpoint, "manifest": args.manifest,
               "ablation": ck.get("ablation"), "n_pairs": len(entries)},
              open(os.path.join(args.output, "run_manifest.json"), "w"), indent=1)
    print("predicted", len(entries), "pairs ->", args.output)


if __name__ == "__main__":
    main()
