#!/usr/bin/env python
"""P4 step 2: train the reliability gate only (backbone frozen).

Only `ReliabilityGatedUpdate` parameters receive gradients. Encoder, matcher,
capacity head and the geometry backend stay frozen. The student always runs on
its OWN rollout (never on teacher intermediate plans), with full and compressed
schedules mixed during training so one gate serves both budgets.

Model selection uses the identity-shifted validation set (z5), never test.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time

import numpy as np
import torch

from aggreg.data.feature_pca import load_extractor
from aggreg.p4_student import DEFAULT_P4, prepare_state, rollout, distillation_losses
from aggreg.predict import load_checkpoint
from aggreg.reliability_gate import ReliabilityGatedUpdate
from run_p3 import build_observation

LOSS_W = {"gt": 1.0, "warp": 1.0, "plan": 0.5, "agg": 0.3, "reg": 0.1}


def load_gt(pair_dir):
    sup = dict(np.load(os.path.join(pair_dir, "supervision.npz")))
    return torch.tensor(np.asarray(sup["gt"]), dtype=torch.float32)


def build_cache(entries, ex):
    cache = []
    for e in entries:
        o, cv, fc, meta, clat = build_observation(e["dir"], ex)
        cache.append({"entry": e, "obs": o, "fc": fc, "clat": clat,
                      "meta": meta, "gt": load_gt(e["dir"])})
    return cache


def ntre(pred, gt, D):
    return float((torch.linalg.norm(pred - gt, dim=1) / D).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="a0_capacity")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--manifest-root", default="outputs/manifests_v0")
    ap.add_argument("--val-root", default="outputs/manifests_shift_v0")
    ap.add_argument("--val-split", default="shift_val")
    ap.add_argument("--teacher-root", default="outputs/p4/teachers")
    ap.add_argument("--out", default="outputs/p4/gates")
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--train-schedule", default="mix")
    ap.add_argument("--gate-init-coarse", type=float, default=0.1)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    ex = load_extractor(os.path.join(args.manifest_root, "feature_pca.npz"))
    train_entries = [json.loads(l) for l in
                     open(os.path.join(args.manifest_root, "train.jsonl"))]
    val_entries = [json.loads(l) for l in
                   open(os.path.join(args.val_root, args.val_split + ".jsonl"))]
    ck = f"outputs/{args.arm}/seed{args.seed}/best.pt"
    model, _ = load_checkpoint(ck, use_feedback=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    print(f"[train] {args.arm} s{args.seed}: caching {len(train_entries)} train pairs")
    t0 = time.time()
    cache = build_cache(train_entries, ex)
    val_cache = build_cache(val_entries, ex)
    print(f"[train] cache done in {time.time()-t0:.1f}s")

    # pre-compute teacher theta / plan for train pairs (frozen, no grad)
    teachers = {}
    for c in cache:
        f = os.path.join(args.teacher_root, args.arm, f"seed{args.seed}",
                         f"{c['entry']['pair_id']}.npz")
        d = np.load(f)
        teachers[c["entry"]["pair_id"]] = {
            "theta": torch.tensor(d["theta"], dtype=torch.float32),
            "pi_f": torch.tensor(d["pi_final"], dtype=torch.float32),
            "config_hash": str(d["config_hash"]),
            "checkpoint_hash": str(d["checkpoint_hash"]),
        }
    if len({t["checkpoint_hash"] for t in teachers.values()}) != 1:
        raise RuntimeError("teacher checkpoints are inconsistent")
    ck_hash = next(iter(teachers.values()))["checkpoint_hash"]
    cfg_hash = next(iter(teachers.values()))["config_hash"]
    print(f"[train] teacher ckpt={ck_hash} cfg={cfg_hash} pairs={len(teachers)}")

    gate = ReliabilityGatedUpdate(coarse_init=args.gate_init_coarse)
    gate.train()
    opt = torch.optim.AdamW([p for p in gate.parameters() if p.requires_grad],
                            lr=args.lr, weight_decay=1e-4)
    os.makedirs(os.path.join(args.out, args.arm, f"seed{args.seed}"), exist_ok=True)
    outdir = os.path.join(args.out, args.arm, f"seed{args.seed}")
    log_path = os.path.join(outdir, "train_log.jsonl")
    open(log_path, "w").close()

    state_cache = {}
    for c in cache + val_cache:
        state_cache[c["entry"]["pair_id"]] = None

    def ctx_for(c):
        k = c["entry"]["pair_id"]
        st = state_cache.get(k)
        if st is None:
            st = prepare_state(model, c["obs"], c["fc"], c["clat"],
                               diag=c["meta"].get("diag"))
            state_cache[k] = st
        return st

    def evaluate():
        gate.eval()
        warp, transp = [], []
        with torch.no_grad():
            for c in val_cache:
                ctx = ctx_for(c)
                out = rollout(model, ctx, gate, schedule="full", record=False)
                warp.append(ntre(out["pred_xy_warp"], c["gt"], out["D"]))
                transp.append(ntre(out["pred_xy_transport"], c["gt"], out["D"]))
        gate.train()
        return float(np.mean(warp)), float(np.mean(transp))

    best = {"val_warp": float("inf"), "step": -1}
    for step in range(1, args.steps + 1):
        c = cache[(step * 7 + args.seed) % len(cache)]
        ctx = ctx_for(c)
        if args.train_schedule == "mix":
            sched = "full" if (step % 3 == 0) else "compressed"
        else:
            sched = args.train_schedule
        out = rollout(model, ctx, gate, schedule=sched)
        L = distillation_losses(out, {"gt": c["gt"]}, teachers[c["entry"]["pair_id"]],
                                ctx)
        m_f = max(ctx["m_f"], 2)
        total = (LOSS_W["gt"] * L["L_gt"]
                 + LOSS_W["warp"] * L["L_teacher_warp"]
                 + LOSS_W["plan"] * L["L_teacher_plan"] / np.log(m_f)
                 + LOSS_W["agg"] * L["L_agg"]
                 + LOSS_W["reg"] * L["L_reg"])
        opt.zero_grad()
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(
            [p for p in gate.parameters() if p.requires_grad], 1.0)
        opt.step()

        rec = {"step": step, "schedule": sched, "loss": float(total),
               "L_gt": float(L["L_gt"]), "L_warp": float(L["L_teacher_warp"]),
               "L_plan": float(L["L_teacher_plan"]), "L_agg": float(L["L_agg"]),
               "grad_norm": float(gn),
               "g_mean": float(out["rounds"][-1]["g_mean"]),
               "eta_mean": float(out["rounds"][-1]["eta_mean"]),
               "ot_calls": out["ot_calls"]}
        if step % args.eval_every == 0 or step == 1:
            vw, vt = evaluate()
            rec |= {"val_warp": vw, "val_transp": vt}
            if vw < best["val_warp"]:
                best = {"val_warp": vw, "val_transp": vt, "step": step}
                torch.save({"state_dict": gate.state_dict(),
                            "state_dim": gate.state_dim,
                            "coarse_init": args.gate_init_coarse,
                            "step": step, "val": best,
                            "arm": args.arm, "seed": args.seed,
                            "checkpoint_hash": ck_hash,
                            "teacher_config_hash": cfg_hash,
                            "trainable_params": sum(p.numel() for p in gate.parameters()),
                            "loss_weights": LOSS_W}, os.path.join(outdir, "best.pt"))
                print(f"  step {step:4d} val_warp={vw:.5f} (new best) "
                      f"loss={float(total):.4f} g={rec['g_mean']:.3f} "
                      f"eta={rec['eta_mean']:.2f}")
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if step % 100 == 0:
            print(f"  step {step:4d} loss={float(total):.4f} "
                  f"gt={float(L['L_gt']):.4f} warp={float(L['L_teacher_warp']):.4f} "
                  f"plan={float(L['L_teacher_plan']):.4f}")

    print(f"[train] best {best}")
    json.dump(best | {"arm": args.arm, "seed": args.seed, "steps": args.steps},
              open(os.path.join(outdir, "summary.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
