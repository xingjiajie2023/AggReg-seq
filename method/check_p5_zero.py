#!/usr/bin/env python
"""Stage B: P5 minimum correctness checks (new directory, no P0-P4 writes).

  1. zero correction reproduces P3 bit-for-bit (plan / transform / metrics)
  2. row mass, finiteness, coarse parent alignment
  3. differentiable OT forward == no-grad forward
  4. L_corr -> OT -> delta_C -> head gradient is finite and nonzero
  5. frozen A0 parameters have no grad and do not change
  6. zero-init first step: only the output layer receives grad; front layers
     receive grad after several optimisation steps
  7. changing one spot's observable residual changes that spot's edge cost
  8. checkpoint save/reload with explicit model_flags / head_mode / state_schema
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os

import numpy as np
import torch

from aggreg.data.feature_pca import load_extractor
from aggreg.p3_inference import DEFAULT_CFG, solve_pair
from aggreg.p5_inference import DEFAULT_P5, prepare_frozen, solve_pair_p5
from aggreg.predict import checkpoint_uses_feedback, load_checkpoint
from aggreg.residual_cost import ResidualCostHead, build_edge_state
from run_p3 import build_observation

# CUDA index_add_ is atomic and otherwise non-reproducible across calls;
# P3 and P5 each build the coarse view independently, so pin determinism.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)

LOCKED = dict(DEFAULT_CFG, rounds=3, w_fine=1.0, w_coarse=0.1,
              lam_geo=1.0, lam_consistency=0.0, lam_trust=0.01,
              lam_reg=0.01, merge_factor=2)


def _arr(t):
    return t.detach().cpu().numpy().astype(np.float64)


def _hash_state(model):
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(np.ascontiguousarray(v.detach().cpu().numpy()).tobytes())
    return h.hexdigest()[:16]


def _file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/p5_cost/checks")
    ap.add_argument("--train-root", default="outputs/manifests_v0")
    ap.add_argument("--val-root", default="outputs/manifests_shift_v0")
    ap.add_argument("--ckpt", default="outputs/a0_capacity/seed0/best.pt")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    R = {}

    ck_raw = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    trained_fb = checkpoint_uses_feedback(ck_raw)
    model_flags = {"use_feedback_trained": bool(trained_fb),
                   "use_feedback_inference": True,
                   "source": "checkpoint_uses_feedback(ablation=a0_capacity)",
                   "checkpoint_model_flags_present": "model_flags" in ck_raw}
    R["model_flags"] = model_flags
    model, _ = load_checkpoint(args.ckpt, use_feedback=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    R["frozen_param_hash_before"] = _hash_state(model)

    ex_t = load_extractor(os.path.join(args.train_root, "feature_pca.npz"))
    ex_v = load_extractor(os.path.join(args.val_root, "feature_pca.npz"))
    te = json.loads(open(os.path.join(args.train_root, "train.jsonl")).readline())
    ve = json.loads(open(os.path.join(args.val_root, "shift_val.jsonl")).readline())

    # ---------- check 1: zero correction == P3 ----------
    diffs, checks = {}, []
    for tag, e, ex in (("train", te, ex_t), ("val", ve, ex_v)):
        o, cv, fc, meta, clat = build_observation(e["dir"], ex)
        f = prepare_frozen(model, o, fc, clat, LOCKED)
        p3 = solve_pair(model, o, fc, dict(LOCKED), coarse_lattice=clat)
        zero = ResidualCostHead(g_dim=o.target_counts.shape[1],
                                h_dim=64, eps_ot=model.eps, head_mode="none")
        p5 = solve_pair_p5(model, o, fc, zero, dict(DEFAULT_P5),
                           coarse_lattice=clat, frozen=f)
        for k in ("pi", "pi_coarse", "theta", "pred_xy_warp",
                  "pred_xy_transport", "n_hat", "n_hat_coarse"):
            d = np.abs(_arr(p3[k]) - _arr(p5[k]))
            diffs[f"{tag}.{k}.max_abs"] = float(d.max())
            diffs[f"{tag}.{k}.n_bitwise_neq"] = int((d != 0).sum())
        checks.append({"tag": tag, "p3_rounds": p3["rounds"],
                       "p5_rounds": p5["rounds"],
                       "p3_ot": p3["ot_calls"], "p5_ot": p5["ot_calls"]})
        R[f"zero_{tag}_delta_zero"] = bool(np.all(p5["delta_C"].detach().cpu().numpy() == 0))
        R[f"zero_{tag}_parent_matches_observation"] = bool(
            np.array_equal(f["coarse_view"]["parent"],
                           np.asarray(dict(np.load(os.path.join(
                               e["dir"], "observation.npz")))["parent"])))
        # final metrics (truth used ONLY here, for the reproduction check)
        sup = dict(np.load(os.path.join(e["dir"], "supervision.npz")))
        gt = np.asarray(sup["gt"], dtype=np.float64)
        true_spot = np.asarray(sup["spot_of_cell_fine"])
        n_true = np.asarray(sup["n_cells_fine"], dtype=np.float64)
        D = float(meta["diag"])
        met = {}
        for name, res in (("p3", p3), ("p5", p5)):
            w = _arr(res["pred_xy_warp"])
            t = _arr(res["pred_xy_transport"])
            pi_ = _arr(res["pi"])
            nh = _arr(res["n_hat"])
            met[name] = {
                "warp_ntre": float((np.linalg.norm(w - gt, axis=1) / D).mean()),
                "transport_ntre": float((np.linalg.norm(t - gt, axis=1) / D).mean()),
                "correspondence_acc": float((pi_.argmax(1) == true_spot).mean()),
                "capacity_mae": float(np.abs(nh - n_true).mean()),
            }
        R[f"zero_{tag}_metrics"] = met
        R[f"zero_{tag}_metrics_max_abs_diff"] = float(max(
            abs(met["p3"][k] - met["p5"][k]) for k in met["p3"]))
    R["zero_correction_diffs"] = diffs
    R["zero_max_abs_overall"] = float(max(diffs.values()))
    R["zero_bitwise_total_neq"] = int(sum(v for k, v in diffs.items()
                                          if k.endswith("n_bitwise_neq")))
    R["zero_round_records"] = checks

    # ---------- check 2: plan validity ----------
    o, cv, fc, meta, clat = build_observation(te["dir"], ex_t)
    f = prepare_frozen(model, o, fc, clat, LOCKED)
    p5 = solve_pair_p5(model, o, fc,
                       ResidualCostHead(g_dim=351, eps_ot=model.eps,
                                        head_mode="none"),
                       dict(DEFAULT_P5), coarse_lattice=clat, frozen=f)
    pi = p5["pi"].detach()
    n = pi.shape[0]
    R["plan_row_err_max"] = float((pi.sum(1) - 1.0 / n).abs().max())
    R["plan_colsum_err_mean"] = float((pi.sum(0) - f["n_hat"] / n).abs().mean())
    R["plan_finite"] = bool(torch.isfinite(pi).all())
    R["delta_finite"] = bool(torch.isfinite(p5["delta_C"]).all())

    # ---------- check 3: differentiable OT forward == no-grad forward ------
    from aggreg.ops import semi_uot
    c = f["c_feat_f"].clone()
    with torch.no_grad():
        pi_ng = semi_uot(c, f["n_hat"], epsilon=model.eps, tau_b=model.tau,
                         iterations=model.iters)[0]
    c_g = c.clone().requires_grad_(True)
    pi_g = semi_uot(c_g, f["n_hat"], epsilon=model.eps, tau_b=model.tau,
                    iterations=model.iters)[0]
    R["diff_ot_forward_max_abs"] = float((pi_ng - pi_g.detach()).abs().max())

    # ---------- checks 4-6: gradient path ----------
    sup = dict(np.load(os.path.join(te["dir"], "supervision.npz")))
    true_spot = torch.tensor(np.asarray(sup["spot_of_cell_fine"]),
                             dtype=torch.long, device=o.source_counts.device)
    head = ResidualCostHead(g_dim=351, eps_ot=model.eps,
                            head_mode="edge").to(o.source_counts.device)
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],
                            lr=1e-4, weight_decay=1e-4)
    first = None
    front_after = None
    for step in range(6):
        out = solve_pair_p5(model, o, fc, head, dict(DEFAULT_P5),
                            coarse_lattice=clat, frozen=f,
                            diff_last_round=True)
        P = out["pi"] * n
        nll = -torch.log(P[torch.arange(n, device=P.device), true_spot]
                         .clamp_min(1e-30)).mean()
        opt.zero_grad()
        nll.backward()
        gn = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        if step == 0:
            first = {
                "nll": float(nll.detach()),
                "grad_norm": float(gn),
                "last_weight_grad_absmax": float(head.edge_mlp[-1].weight.grad.abs().max()),
                "last_bias_grad": float(head.edge_mlp[-1].bias.grad.abs().max()),
                "first_layer_grad_absmax": float(head.edge_mlp[0].weight.grad.abs().max())
                    if head.edge_mlp[0].weight.grad is not None else 0.0,
                "residual_proj_grad_absmax": float(head.residual_proj.weight.grad.abs().max())
                    if head.residual_proj.weight.grad is not None else 0.0,
                "grads_all_finite": all(
                    p.grad is None or bool(torch.isfinite(p.grad).all())
                    for p in head.parameters()),
            }
        opt.step()
        if step == 5:
            front_after = {
                "first_layer_grad_absmax": float(head.edge_mlp[0].weight.grad.abs().max()),
                "residual_proj_grad_absmax": float(head.residual_proj.weight.grad.abs().max()),
                "last_weight_grad_absmax": float(head.edge_mlp[-1].weight.grad.abs().max()),
            }
    R["gradient_first_step"] = first
    R["gradient_front_layers_after_6_steps"] = front_after
    R["frozen_param_hash_after"] = _hash_state(model)
    R["frozen_params_unchanged"] = (R["frozen_param_hash_before"]
                                    == R["frozen_param_hash_after"])
    R["frozen_grads_all_none_or_zero"] = all(
        p.grad is None or float(p.grad.abs().max()) == 0.0
        for p in model.parameters())

    # ---------- check 7: one-spot residual perturbation (interface only) ----
    state = build_edge_state(model, o, f["pi0"], f["theta0"], f["n_hat"],
                             f["za"], f["zb_f"], residual_clip=5.0)
    d0 = head(state)
    state2 = dict(state)
    j = 3
    state2["e"] = state["e"].clone()
    state2["e"][j] = state2["e"][j] + 1.0
    d1 = head(state2)
    diff = (d1 - d0).abs()
    R["residual_perturb"] = {
        "spot_index": j,
        "changed_col_absmax": float(diff[:, j].max()),
        "other_cols_absmax": float(torch.cat([diff[:, :j], diff[:, j + 1:]], 1).max()),
        "note": "interface check only, not scientific evidence",
    }

    # ---------- check 8: checkpoint save/reload ----------
    ckpt_path = os.path.join(args.out, "stage_b_checkpoint.pt")
    payload = {
        "state_dict": head.state_dict(),
        "head_mode": head.head_mode,
        "state_schema": head.state_schema,
        "model_flags": model_flags,
        "arm": "b3_edge", "seed": 0, "step": 6,
        "config": dict(DEFAULT_P5),
        "config_hash": hashlib.sha256(json.dumps(dict(DEFAULT_P5),
                                                 sort_keys=True).encode()).hexdigest()[:16],
        "checkpoint_hash": _file_hash(args.ckpt),
        "manifest_hash": _file_hash(os.path.join(args.train_root, "train.jsonl")),
        "code_version": {"residual_cost.py": _file_hash("aggreg/residual_cost.py"),
                         "p5_inference.py": _file_hash("aggreg/p5_inference.py")},
        "trainable_params": head.trainable_parameter_count,
        "optimizer_state": opt.state_dict(),
        "selection_rule": {"primary_metric": "val_member_nll_mean",
                           "warp_guard_relative_to_B0": 0.02},
    }
    torch.save(payload, ckpt_path)
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    required = ("state_dict", "head_mode", "state_schema", "model_flags",
                "config", "optimizer_state", "step", "selection_rule")
    R["checkpoint_required_fields_present"] = all(k in loaded for k in required)
    h2 = ResidualCostHead(g_dim=351, eps_ot=model.eps,
                          head_mode=loaded["head_mode"])
    h2.load_state_dict(loaded["state_dict"])
    R["checkpoint_reload_state_equal"] = all(
        torch.equal(a, b) for a, b in zip(h2.state_dict().values(),
                                          loaded["state_dict"].values()))
    try:
        ResidualCostHead(g_dim=351, head_mode="unknown_mode")
        R["checkpoint_bad_head_mode_rejected"] = False
    except ValueError:
        R["checkpoint_bad_head_mode_rejected"] = True

    R["zero_tolerance"] = {"bitwise_exact": True, "max_abs_allowed": 0.0,
                           "metric_max_abs_allowed": 0.0}
    R["summary"] = {
        "zero_reproduces_p3": (R["zero_bitwise_total_neq"] == 0
                               and max(R["zero_train_metrics_max_abs_diff"],
                                       R["zero_val_metrics_max_abs_diff"]) == 0.0),
        "gradient_chain_ok": (first["grads_all_finite"]
                              and first["last_bias_grad"] > 0
                              and front_after["first_layer_grad_absmax"] > 0),
        "frozen_ok": R["frozen_params_unchanged"] and R["frozen_grads_all_none_or_zero"],
        "checkpoint_ok": (R["checkpoint_required_fields_present"]
                          and R["checkpoint_reload_state_equal"]
                          and R["checkpoint_bad_head_mode_rejected"]),
        "residual_interface_ok": R["residual_perturb"]["changed_col_absmax"] > 0,
    }
    json.dump(R, open(os.path.join(args.out, "stage_b.json"), "w"),
              indent=1, default=str)
    print(json.dumps({k: v for k, v in R.items()
                      if k in ("summary", "zero_max_abs_overall",
                               "zero_bitwise_total_neq", "plan_row_err_max",
                               "diff_ot_forward_max_abs", "gradient_first_step",
                               "gradient_front_layers_after_6_steps",
                               "residual_perturb", "frozen_params_unchanged")},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
