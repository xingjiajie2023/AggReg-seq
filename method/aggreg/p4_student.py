"""P4 student: frozen backbone + gated shared-geometry rollout.

The student never imposes coordinates. Each round it (1) updates the two plans
with the frozen matching head, (2) computes the fine/coarse projection targets
of the current transform, (3) asks the gate for a per-source coarse weight and
step size, (4) hands the resulting target/weight to the SAME analytic affine
fit, (5) accepts the candidate with the observation-only objective.

Schedules
  full        3 rounds x 2 views + native warmstart 3 + coarse init 1 = 10 OT
  compressed  native 3 + coarse init 1 + 2 fine-only rounds          =  6 OT

Truth only enters through the loss helpers at the bottom (training targets).
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from aggreg.ops import (apply_affine, box_geometry, count_observation,
                        normalize_aggregation_gradient, semi_uot)
from aggreg.p3_inference import _kl_grad, construct_coarse_view, native_loop
from aggreg.reliability_gate import STATE_DIM, STATE_SCHEMA, FixedGate

DEFAULT_P4 = {
    "lam_geo": 1.0,
    "lam_trust": 0.01,
    "lam_reg": 0.01,
    "lam_consistency": 0.0,     # locked to zero by P3 evidence
    "max_backtracks": 3,
    "feedback_clip": 5.0,
    "merge_factor": 2,
    "w_coarse": 0.1,          # fixed-gate control weight
    "full_rounds": 3,
    "compressed_rounds": 2,
}

SCHEDULES = {"full": {"rounds": 3, "update_coarse": True},
             "compressed": {"rounds": 2, "update_coarse": False}}


# --------------------------------------------------------------------------
# observation-only state (mirrors solve_pair's setup; no truth anywhere)
# --------------------------------------------------------------------------
def prepare_state(model, obs, coarse_features, coarse_lattice=None, cfg=None,
                  diag=None):
    cfg = dict(DEFAULT_P4, **(cfg or {}))
    dev = obs.target_xy.device
    n = obs.source_counts.shape[0]
    cl = coarse_lattice or (None, None)
    cv = construct_coarse_view(obs.target_xy.cpu().numpy(),
                               obs.target_halfwidth.cpu().numpy(),
                               obs.target_counts.cpu().numpy(),
                               merge=cfg["merge_factor"],
                               coarse_xy=cl[0], coarse_halfwidth=cl[1])
    c_xy = torch.tensor(cv["xy"], dtype=torch.float32, device=dev)
    c_hw = torch.tensor(cv["halfwidth"], dtype=torch.float32, device=dev)
    c_counts = torch.tensor(cv["counts"], dtype=torch.float32, device=dev)
    parent = torch.tensor(cv["parent"], dtype=torch.long, device=dev)
    c_feats = torch.tensor(coarse_features, dtype=torch.float32, device=dev)
    m_c = c_xy.shape[0]
    m_f = obs.target_counts.shape[0]

    span = obs.source_xy.max(dim=0).values - obs.source_xy.min(dim=0).values
    ls = float(span.norm().detach())

    with torch.no_grad():
        za = model.adapter(obs.source_features)
        zb_f = model.adapter(obs.target_features)
        zb_c = model.adapter(c_feats)
        n_hat = model.capacity(zb_f, obs.target_counts, obs.source_counts)
    c_feat_f = model.feature_cost(za, zb_f)
    c_feat_c = model.feature_cost(za, zb_c)
    n_hat_c = torch.zeros(m_c, dtype=n_hat.dtype, device=n_hat.device)
    n_hat_c.index_add_(0, parent, n_hat)             # R^T n_hat

    native = native_loop(model, obs, n_rounds=model.n_rounds,
                         iterations=model.iters)
    pi_f = native["pi"].detach().clone()
    pi_c = semi_uot(c_feat_c + cfg["lam_geo"] * model.geometry.cost(
        native["theta"], obs.source_xy, c_xy, c_hw, length_scale=ls),
        n_hat_c / n, epsilon=model.eps, tau_b=model.tau,
        iterations=model.iters)[0].detach()
    theta = native["theta"].detach().clone()

    return {
        "obs": obs, "c_xy": c_xy, "c_hw": c_hw, "c_counts": c_counts,
        "parent": parent, "m_f": m_f, "m_c": m_c,
        "c_feat_f": c_feat_f.detach(), "c_feat_c": c_feat_c.detach(),
        "n_hat": n_hat.detach(), "n_hat_c": n_hat_c.detach(),
        "b_f": (n_hat / n).detach(), "b_c": (n_hat_c / n).detach(),
        "ls": ls, "D": float(diag) if diag else ls,
        "theta0": theta.clone(), "theta": theta,
        "pi_f": pi_f, "pi_c": pi_c, "P0_plan": pi_f.clone(),
        "n": n, "cv": cv, "native": native,
        "ot_calls": native["ot_calls"] + 1,
        "D2": max(ls ** 2, 1e-12),
    }


# --------------------------------------------------------------------------
# gate state features (all observable)
# --------------------------------------------------------------------------
def state_features(ctx, pi_f, pi_c, theta, g_agg, stage, n_stages):
    obs = ctx["obs"]
    warped = apply_affine(obs.source_xy, theta)
    tgt_f, _ = box_geometry(warped, obs.target_xy, obs.target_halfwidth,
                            pi_f.detach(), length_scale=ctx["ls"])
    tgt_c, _ = box_geometry(warped, ctx["c_xy"], ctx["c_hw"],
                            pi_c.detach(), length_scale=ctx["ls"])
    r_f = (tgt_f - warped).detach()
    r_c = (tgt_c - warped).detach()
    s = r_f.norm(dim=1).median().clamp_min(1e-8)
    mf = pi_f.sum(1)
    mc = pi_c.sum(1)
    with torch.no_grad():
        eff_f = torch.exp(-(pi_f.clamp_min(1e-30) * pi_f.clamp_min(1e-30).log()).sum(1)
                          ) / max(ctx["m_f"], 1)
        eff_c = torch.exp(-(pi_c.clamp_min(1e-30) * pi_c.clamp_min(1e-30).log()).sum(1)
                          ) / max(ctx["m_c"], 1)
    cos = (r_f * r_c).sum(1) / (r_f.norm(dim=1) * r_c.norm(dim=1)).clamp_min(1e-12)
    feats = torch.stack([
        r_f[:, 0] / s, r_f[:, 1] / s,
        r_c[:, 0] / s, r_c[:, 1] / s,
        cos,
        0.2 * (mf / mc.clamp_min(1e-12)).log().clamp(-5, 5),
        eff_f, eff_c,
        g_agg.norm(dim=1).clamp(max=5.0),
        torch.full_like(mf, float(stage) / max(n_stages - 1, 1)),
        torch.full_like(mf, float(2.0 * obs.target_halfwidth.median()) / ctx["D"] * 100.0),
    ], dim=1)
    return feats, tgt_f, tgt_c, warped


# --------------------------------------------------------------------------
# rollout
# --------------------------------------------------------------------------
def _objective(ctx, model, cfg, pi_f, pi_c, theta):
    obs = ctx["obs"]
    _, dev_f, _ = count_observation(pi_f, obs.source_counts, obs.target_counts)
    _, dev_c, _ = count_observation(pi_c, obs.source_counts, ctx["c_counts"])
    geo_f = (pi_f * model.geometry.cost(theta, obs.source_xy, obs.target_xy,
                                       obs.target_halfwidth, length_scale=ctx["ls"])
             ).sum()
    geo_c = (pi_c * model.geometry.cost(theta, obs.source_xy, ctx["c_xy"],
                                       ctx["c_hw"], length_scale=ctx["ls"])).sum()
    P = pi_f.clamp_min(1e-30)
    kl = (P * (P / ctx["P0_plan"].clamp_min(1e-30)).log()).sum()
    reg = float(((theta - ctx["theta0"]) ** 2).sum()) / ctx["D2"]
    e = (dev_f + cfg["lam_geo"] * geo_f
         + cfg["w_coarse"] * (dev_c + cfg["lam_geo"] * geo_c)
         + cfg["lam_trust"] * kl + cfg["lam_reg"] * reg)
    return {"E": e, "dev_fine": float(dev_f.detach()),
            "dev_coarse": float(dev_c.detach())}


def rollout(model, ctx, gate=None, schedule="full", cfg=None, record=True):
    cfg = dict(DEFAULT_P4, **(cfg or {}))
    sched = SCHEDULES[schedule]
    rounds = sched["rounds"]
    update_coarse = sched["update_coarse"]
    if gate is None:
        gate = FixedGate(cfg.get("w_coarse", 0.1), 1.0)
    obs = ctx["obs"]
    n, ls = ctx["n"], ctx["ls"]
    pi_f, pi_c = ctx["pi_f"], ctx["pi_c"]
    theta = ctx["theta"]
    g_f = torch.zeros_like(ctx["c_feat_f"])
    g_c = torch.zeros_like(ctx["c_feat_c"])
    ot_calls = ctx["ot_calls"]
    recs = []
    t0 = time.time()
    for t in range(rounds):
        alpha = float(torch.nn.functional.softplus(
            model.alpha_raw[min(t, len(model.alpha_raw) - 1)]))
        c_geo_f = model.geometry.cost(theta, obs.source_xy, obs.target_xy,
                                     obs.target_halfwidth, length_scale=ls)
        trust = _kl_grad(pi_f.detach(), ctx["P0_plan"],
                         clip=cfg["feedback_clip"])
        cost_f = (ctx["c_feat_f"] + cfg["lam_geo"] * c_geo_f
                  + cfg["lam_trust"] * trust
                  + (alpha * g_f if t > 0 else 0.0))
        pi_f_new = semi_uot(cost_f, ctx["b_f"], epsilon=model.eps,
                            tau_b=model.tau, iterations=model.iters)[0]
        ot_calls += 1
        if update_coarse:
            c_geo_c = model.geometry.cost(theta, obs.source_xy, ctx["c_xy"],
                                         ctx["c_hw"], length_scale=ls)
            cost_c = ctx["c_feat_c"] + cfg["lam_geo"] * c_geo_c + (
                alpha * g_c if t > 0 else 0.0)
            pi_c_new = semi_uot(cost_c, ctx["b_c"], epsilon=model.eps,
                                tau_b=model.tau, iterations=model.iters)[0]
            ot_calls += 1
        else:
            pi_c_new = pi_c       # coarse plan held fixed within the student steps
        _, _, raw_f = count_observation(pi_f_new, obs.source_counts,
                                        obs.target_counts)
        g_f = normalize_aggregation_gradient(raw_f, first_order=True,
                                             clip=cfg["feedback_clip"])
        if update_coarse:
            _, _, raw_c = count_observation(pi_c_new, obs.source_counts,
                                            ctx["c_counts"])
            g_c = normalize_aggregation_gradient(raw_c, first_order=True,
                                                 clip=cfg["feedback_clip"])

        feats, tgt_f, tgt_c, warped = state_features(ctx, pi_f_new, pi_c_new,
                                                     theta, g_f, t, rounds)
        act = gate(feats, warped, tgt_f, tgt_c,
                   pi_f_new.sum(1), pi_c_new.sum(1))
        theta_fit = model.geometry.fit(obs.source_xy, act["proposed_target"],
                                       act["fit_weight"], prior=ctx["theta0"])

        cur = _objective(ctx, model, cfg, pi_f, pi_c, theta)
        eta = 1.0
        bt = 0
        while True:
            theta_c = (1 - eta) * theta + eta * theta_fit
            pi_f_c = (1 - eta) * pi_f + eta * pi_f_new
            pi_c_c = (1 - eta) * pi_c + eta * pi_c_new
            cand = _objective(ctx, model, cfg, pi_f_c, pi_c_c, theta_c)
            if float(cand["E"]) <= float(cur["E"]) or bt >= cfg["max_backtracks"]:
                break
            bt += 1
            eta *= 0.5
        accepted = float(cand["E"]) <= float(cur["E"])
        theta, pi_f, pi_c = theta_c, pi_f_c, pi_c_c
        if record:
            recs.append({"round": t + 1, "accepted": bool(accepted), "eta": eta,
                         "backtracks": int(bt),
                         "E_prev": float(cur["E"].detach()),
                         "E": float(cand["E"].detach()),
                         "dev_fine": cand["dev_fine"],
                         "dev_coarse": cand["dev_coarse"],
                         "g_mean": float(act["coarse_weight"].detach().mean()),
                         "eta_mean": float(act["step_size"].detach().mean()),
                         "trainable": bool(any(p.requires_grad
                                               for p in gate.parameters()))})
    pred_xy_warp = apply_affine(obs.source_xy, theta)
    pred_xy_transport = (pi_f @ obs.target_xy) / pi_f.sum(1, keepdim=True).clamp_min(1e-12)
    return {"theta": theta, "pi_f": pi_f, "pi_c": pi_c,
            "pred_xy_warp": pred_xy_warp, "pred_xy_transport": pred_xy_transport,
            "n_hat": ctx["n_hat"], "n_hat_coarse": ctx["n_hat_c"],
            "rounds": recs, "ot_calls": ot_calls, "schedule": schedule,
            "walltime": time.time() - t0, "ls": ls, "D": ctx["D"],
            "n_iterations": model.iters,
            "matrix_sizes": {"fine": [n, ctx["m_f"]], "coarse": [n, ctx["m_c"]],
                             "solves": ot_calls}}


# --------------------------------------------------------------------------
# losses (training only; truth is read here and nowhere above)
# --------------------------------------------------------------------------
def _ntre(pred_xy, gt, D):
    return (torch.linalg.norm(pred_xy - gt, dim=1) / D).mean()


def _cond(plan, n):
    return plan * n


def distillation_losses(out, sup, teacher, ctx, cfg=None):
    """L_gt + L_teacher_warp + L_teacher_plan + L_agg + L_reg."""
    cfg = dict(DEFAULT_P4, **(cfg or {}))
    obs = ctx["obs"]
    D = ctx["D"]
    gt = sup["gt"]
    L_gt = _ntre(out["pred_xy_warp"], gt, D)

    # teacher warp: compare transforms on the observed source frame (no truth)
    tgt_teacher = apply_affine(obs.source_xy, teacher["theta"])
    L_warp = (out["pred_xy_warp"] - tgt_teacher).norm(dim=1).mean() / D

    n = ctx["n"]
    q_s = _cond(out["pi_f"], n).clamp_min(1e-12)
    q_t = _cond(teacher["pi_f"].detach(), n).clamp_min(1e-12)
    L_plan = (q_t * (q_t.log() - q_s.log())).sum(1).mean()

    _, dev, _ = count_observation(out["pi_f"], obs.source_counts,
                                  obs.target_counts)
    reg = ((out["theta"] - ctx["theta0"]) ** 2).sum() / ctx["D2"]
    return {"L_gt": L_gt, "L_teacher_warp": L_warp, "L_teacher_plan": L_plan,
            "L_agg": dev, "L_reg": reg}
