#!/usr/bin/env python
"""Stage C: one-seed four-arm pilot trainer for the P5 cost head.

B0 is not trained here (eval_p5.py --arm b0 produces it). B1/B2/B3 share the
same 12 train pairs, sample order, loss, optimiser and step cap. Model
selection is fixed BEFORE the pilot: shift_val mean member NLL primary, with a
hard guard that warp nTRE may not worsen >2% relative to B0. best + last are
saved with full provenance.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from aggreg.ops import count_observation
from aggreg.p5_inference import solve_pair_p5
from aggreg.residual_cost import ResidualCostHead
from eval_p5 import (ARM_MODE, build_caches, evaluate_arm, load_config,
                     load_model, sha16_file, sha16_obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["b1", "b2", "b3"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="configs/p5_cost.yaml")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    args = ap.parse_args()
    conf, cfg = load_config(args.config)
    tr = conf["training"]
    sel = conf["selection"]
    steps = args.steps or int(tr["max_steps"])
    lr = args.lr or float(tr["learning_rate"])
    os.makedirs(args.out, exist_ok=True)

    model_path = f"outputs/{conf['base_checkpoint_arm']}/seed{args.seed}/best.pt"
    model, flags = load_model(model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    eps = model.eps
    train_manifest = tr["train_manifest"]
    val_manifest = tr["val_manifest"]
    train_caches = build_caches(model, train_manifest, tr["train_feature_pca"], cfg)
    val_caches = build_caches(model, val_manifest, tr["val_feature_pca"], cfg)
    g_dim = train_caches[0]["o"].source_counts.shape[1]

    # --- B0 reference for the fixed warp guard (same solver, zero head) -----
    b0_head = ResidualCostHead(g_dim=g_dim, eps_ot=eps,
                               head_mode="none").to(device)
    _, b0agg = evaluate_arm(model, b0_head, val_caches, cfg, "b0", args.seed,
                            "b0_reference", eps, split="shift_val")
    warp_guard = b0agg["warp_ntre"] * (1.0 + float(sel["warp_guard_relative_to_B0"]))
    print(f"[pilot] arm={args.arm} seed={args.seed} B0 warp="
          f"{b0agg['warp_ntre']:.5f} guard<={warp_guard:.5f} "
          f"train_pairs={len(train_caches)} val_pairs={len(val_caches)}", flush=True)
    del b0_head

    head = ResidualCostHead(g_dim=g_dim, eps_ot=eps,
                            head_mode=ARM_MODE[args.arm]).to(device)
    opt = torch.optim.AdamW([p for p in head.parameters() if p.requires_grad],
                            lr=lr, weight_decay=float(tr["weight_decay"]))
    lam_agg = float(tr["lambda_agg"])
    lam_delta = float(tr["lambda_delta"])

    provenance = {
        "config": cfg,
        "config_hash": sha16_obj(cfg),
        "checkpoint_hash": sha16_file(model_path),
        "train_manifest_hash": sha16_file(train_manifest),
        "val_manifest_hash": sha16_file(val_manifest),
        "code_version": {
            "aggreg/residual_cost.py": sha16_file("aggreg/residual_cost.py"),
            "aggreg/p5_inference.py": sha16_file("aggreg/p5_inference.py"),
            "train_p5_cost.py": sha16_file("train_p5_cost.py"),
            "eval_p5.py": sha16_file("eval_p5.py"),
        },
        "model_flags": flags,
        "state_schema": head.state_schema,
        "head_mode": head.head_mode,
        "arm": args.arm, "seed": args.seed,
        "trainable_params": head.trainable_parameter_count,
        "selection_rule": sel,
        "b0_warp_ntre": b0agg["warp_ntre"],
        "warp_guard": warp_guard,
        "loss_weights": {"corr": 1.0, "agg": lam_agg, "delta": lam_delta},
        "optimizer": {"name": "AdamW", "lr": lr,
                      "weight_decay": float(tr["weight_decay"])},
        "steps_cap": steps,
        "command": " ".join(["python", "train_p5_cost.py",
                             "--arm", args.arm, "--seed", str(args.seed),
                             "--config", args.config, "--out", args.out,
                             "--steps", str(steps)]),
    }

    log_path = os.path.join(args.out, "training_log.jsonl")
    open(log_path, "w").close()
    evals = []
    best = {"val_member_nll": float("inf")}
    no_improve = 0
    actual_steps = 0
    stop_reason = "reached step cap"
    t0 = time.time()
    for step in range(1, steps + 1):
        c = train_caches[(step * 7 + args.seed) % len(train_caches)]
        o = c["o"]
        n = o.source_counts.shape[0]
        out = solve_pair_p5(model, o, c["fc"], head, cfg,
                            coarse_lattice=c["clat"], frozen=c["frozen"],
                            diff_last_round=True)
        cond = out["pi"] * n
        nll = -torch.log(cond[torch.arange(n, device=cond.device),
                              c["true_spot"]].clamp_min(1e-30)).mean()
        l_agg = count_observation(out["pi"], o.source_counts,
                                  o.target_counts)[1]
        l_delta = (out["delta_C"] / eps).square().mean()
        total = nll + lam_agg * l_agg + lam_delta * l_delta
        opt.zero_grad()
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(head.parameters(),
                                            float(tr["gradient_clip_norm"]))
        opt.step()
        actual_steps = step
        rec = {"step": step, "pair_id": c["entry"]["pair_id"],
               "nll": float(nll.detach()), "l_agg": float(l_agg.detach()),
               "l_delta": float(l_delta.detach()), "total": float(total.detach()),
               "grad_norm": float(gn),
               "delta_mean": float(out["delta_C"].detach().mean()),
               "delta_absmax": float(out["delta_C"].detach().abs().max()),
               "walltime_s": float(out["walltime"])}
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

        if step % int(tr["validation_interval"]) == 0 or step == 1:
            head.eval()
            _, agg = evaluate_arm(model, head, val_caches, cfg, args.arm,
                                  args.seed, f"val_step{step}", eps,
                                  split="shift_val")
            head.train()
            warp_ok = agg["warp_ntre"] <= warp_guard
            improved = agg["val_member_nll"] < best["val_member_nll"] - 1e-12
            eligible = warp_ok and improved
            ev = {"step": step, "val_member_nll": agg["val_member_nll"],
                  "warp_ntre": agg["warp_ntre"],
                  "transport_ntre": agg["transport_ntre"],
                  "correspondence_acc": agg["correspondence_acc"],
                  "warp_guard": warp_guard, "warp_ok": warp_ok,
                  "improved": improved, "eligible": eligible,
                  "delta_C_pooled_edge_std": agg["delta_C_pooled_edge_std"]}
            evals.append(ev)
            if eligible:
                best = {"val_member_nll": agg["val_member_nll"],
                        "step": step, "warp_ntre": agg["warp_ntre"],
                        "reason": "val member NLL improved and warp guard satisfied"}
                torch.save(provenance | {
                    "state_dict": head.state_dict(),
                    "optimizer_state": opt.state_dict(),
                    "step": step, "best_metric": best,
                    "selection_reason": best["reason"],
                }, os.path.join(args.out, "best.pt"))
            no_improve = 0 if improved else no_improve + 1
            print(f"  step {step:4d} nll={agg['val_member_nll']:.5f} "
                  f"warp={agg['warp_ntre']:.5f} acc={agg['correspondence_acc']:.3f} "
                  f"warp_ok={warp_ok} eligible={eligible} "
                  f"loss={float(total.detach()):.4f} t={time.time()-t0:.0f}s",
                  flush=True)
            if no_improve >= int(tr["early_stop_patience_evals"]):
                stop_reason = (f"early stop: {no_improve} consecutive evals "
                               "without primary-metric improvement")
                break

    torch.save(provenance | {
        "state_dict": head.state_dict(),
        "optimizer_state": opt.state_dict(),
        "step": actual_steps,
        "best_metric": best,
        "selection_reason": (best.get("reason")
                             or "no eligible improvement; last checkpoint only"),
    }, os.path.join(args.out, "last.pt"))
    summary = {
        "arm": args.arm, "seed": args.seed, "actual_steps": actual_steps,
        "steps_cap": steps, "stop_reason": stop_reason,
        "best": best, "evals": evals,
        "walltime_total_s": time.time() - t0,
        "b0_warp_ntre": b0agg["warp_ntre"], "warp_guard": warp_guard,
        "selection_rule": sel, "provenance": provenance,
    }
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"),
              indent=1, default=str)
    print(f"[pilot] done {args.arm}: steps={actual_steps} best={best} "
          f"stop={stop_reason}", flush=True)


if __name__ == "__main__":
    main()
