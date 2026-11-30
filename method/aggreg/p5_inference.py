"""P5 inference path: P3 loop + a fixed-at-each-step correspondence cost correction.

The original ``aggreg/p3_inference.py::solve_pair`` is NOT modified. This module
re-implements that loop with exactly one addition:

    cost_f = (P3 cost_f) + delta_C_t

inserted immediately before each of the 3 existing FINE-view OT calls. Warm
start (3 OT), coarse initialisation (1 OT) and coarse plans (3 OT) are
unchanged: total stays 10 OT calls / pair.

Acceptance / backtracking uses a P5-specific objective:

    E_p5(pi_f,pi_c,theta; delta_fixed) =
        E_p3(pi_f,pi_c,theta) + w_delta_obj * <delta_fixed, pi_f>

where ``delta_fixed`` is the current round's correction, detached (so the
optimisation target is FIXED for that step). It is observation-only: no truth,
no oracle capacity, no real nTRE. With delta_fixed == 0, E_p5 == E_p3 and all
branches/interpolations coincide with P3 bit-for-bit. We never claim P3's
global objective decreases monotonically across changed states.

Training uses truncated backpropagation: rounds 0..rounds-2 run entirely under
no_grad (corrections still change the student's own state), and only the LAST
round's fine OT keeps a graph. Geometry fitting and backtracking use detached
plans, so the only gradient path is

    L_corr -> final pi_f -> last fine semi_uot -> delta_C -> head params.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from aggreg.ops import (apply_affine, count_observation,
                        normalize_aggregation_gradient, semi_uot)
from aggreg.p3_inference import (DEFAULT_CFG, _js_joint, _js_joint_grad,
                                 _kl_grad, _expected_geo, construct_coarse_view,
                                 native_loop)

# P3 locked configuration (REPORT_P3.md / run_p3.py), NOT DEFAULT_CFG's
# w_coarse=0.5 / lam_consistency=0.1 defaults.
DEFAULT_P5 = dict(
    DEFAULT_CFG,
    rounds=3, w_fine=1.0, w_coarse=0.1, lam_geo=1.0,
    lam_consistency=0.0, lam_trust=0.01, lam_reg=0.01,
    max_backtracks=3, merge_factor=2, eta_init=1.0, feedback_clip=5.0,
    # P5-only constants
    w_delta_obj=1.0,           # fixed cost enters acceptance with w_fine weight
    residual_clip=5.0,         # fixed preprocessing (no fitted statistics)
)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def prepare_frozen(model, obs, coarse_features, coarse_lattice, cfg):
    """All frozen / warm-start quantities, detached. Mirrors P3 exactly."""
    cl = coarse_lattice or (None, None)
    cv = construct_coarse_view(obs.target_xy.cpu().numpy(),
                               obs.target_halfwidth.cpu().numpy(),
                               obs.target_counts.cpu().numpy(),
                               merge=cfg["merge_factor"],
                               coarse_xy=cl[0], coarse_halfwidth=cl[1])
    dev = obs.target_xy.device
    c_xy = torch.tensor(cv["xy"], dtype=torch.float32, device=dev)
    c_hw = torch.tensor(cv["halfwidth"], dtype=torch.float32, device=dev)
    c_counts = torch.tensor(cv["counts"], dtype=torch.float32, device=dev)
    parent = torch.tensor(cv["parent"], dtype=torch.long, device=dev)
    c_feats = torch.tensor(coarse_features, dtype=torch.float32, device=dev)
    n = obs.source_counts.shape[0]
    span = obs.source_xy.max(dim=0).values - obs.source_xy.min(dim=0).values
    ls = float(span.norm().detach())
    with torch.no_grad():
        za = model.adapter(obs.source_features)
        zb_f = model.adapter(obs.target_features)
        zb_c = model.adapter(c_feats)
        n_hat = model.capacity(zb_f, obs.target_counts, obs.source_counts)
    c_feat_f = model.feature_cost(za, zb_f)
    c_feat_c = model.feature_cost(za, zb_c)
    n_hat_c = torch.zeros(c_xy.shape[0], dtype=n_hat.dtype, device=n_hat.device)
    n_hat_c.index_add_(0, parent, n_hat)                    # R^T n_hat
    native = native_loop(model, obs, n_rounds=model.n_rounds,
                         iterations=model.iters)
    pi0 = native["pi"].detach().clone()
    theta0 = native["theta"].detach().clone()
    c_geo_f = model.geometry.cost(theta0, obs.source_xy, obs.target_xy,
                                  obs.target_halfwidth, length_scale=ls)
    c_geo_c = model.geometry.cost(theta0, obs.source_xy, c_xy, c_hw,
                                  length_scale=ls)
    pi_c0 = semi_uot(c_feat_c + cfg["lam_geo"] * c_geo_c, n_hat_c,
                     epsilon=model.eps, tau_b=model.tau,
                     iterations=model.iters)[0]
    return {
        "za": za.detach(), "zb_f": zb_f.detach(), "n_hat": n_hat.detach(),
        "c_feat_f": c_feat_f.detach(), "c_feat_c": c_feat_c.detach(),
        "n_hat_c": n_hat_c.detach(), "c_xy": c_xy, "c_hw": c_hw,
        "c_counts": c_counts, "parent": parent, "pi0": pi0, "theta0": theta0,
        "c_geo_f0": c_geo_f.detach(), "c_geo_c0": c_geo_c.detach(),
        "pi_c0": pi_c0.detach(), "ls": ls, "D2": max(ls ** 2, 1e-12),
        "P0_plan": pi0.clone(), "native_ot_calls": native["ot_calls"],
        "coarse_view": {"parent": cv["parent"], "xy": cv["xy"],
                        "n_spots": len(cv["xy"]), "merge": cfg["merge_factor"]},
        "n": n, "m_f": obs.target_counts.shape[0],
    }


def solve_pair_p5(model, obs, coarse_features, head, cfg=None,
                  coarse_lattice=None, frozen=None, diff_last_round=False):
    """P3 + residual cost correction. Truth-free.

    diff_last_round=True: only the last round's fine OT is differentiable
    (truncated backprop). All earlier rounds are under torch.no_grad().
    """
    cfg = dict(DEFAULT_P5, **(cfg or {}))
    f = frozen if frozen is not None else prepare_frozen(
        model, obs, coarse_features, coarse_lattice, cfg)
    dev = obs.target_xy.device
    _sync()
    t_start = time.time()

    za, zb_f, n_hat = f["za"], f["zb_f"], f["n_hat"]
    c_feat_f, c_feat_c, n_hat_c = f["c_feat_f"], f["c_feat_c"], f["n_hat_c"]
    c_xy, c_hw, c_counts, parent = f["c_xy"], f["c_hw"], f["c_counts"], f["parent"]
    P0_plan, theta0, ls, D2 = f["P0_plan"], f["theta0"], f["ls"], f["D2"]

    pi_f = f["pi0"].clone()
    pi_c = f["pi_c0"].clone()
    theta = f["theta0"].clone()
    c_geo_f = f["c_geo_f0"].clone()
    c_geo_c = f["c_geo_c0"].clone()
    g_f = torch.zeros_like(c_feat_f)
    g_c = torch.zeros_like(c_feat_c)
    ot_calls = f["native_ot_calls"] + 1

    def plan_objective_p5(pi_f_, pi_c_, th_, delta_fixed):
        """Observation-only energy; delta_fixed is the CURRENT step's fixed cost."""
        lam_f, dev_f, _ = count_observation(pi_f_, obs.source_counts,
                                            obs.target_counts)
        lam_c, dev_c, _ = count_observation(pi_c_, obs.source_counts, c_counts)
        cg_f = model.geometry.cost(th_, obs.source_xy, obs.target_xy,
                                   obs.target_halfwidth, length_scale=ls)
        cg_c = model.geometry.cost(th_, obs.source_xy, c_xy, c_hw,
                                   length_scale=ls)
        geo_f = _expected_geo(pi_f_, cg_f, 1.0)
        geo_c = _expected_geo(pi_c_, cg_c, 1.0)
        p_merged = torch.zeros_like(pi_c_)
        p_merged.index_add_(1, parent, pi_f_)
        js = _js_joint(pi_c_, p_merged)
        P = pi_f_.clamp_min(1e-30)
        kl = (P * (P / P0_plan.clamp_min(1e-30)).log()).sum()
        reg = float(((th_ - theta0) ** 2).sum()) / D2
        e = (cfg["w_fine"] * (dev_f + cfg["lam_geo"] * geo_f)
             + cfg["w_coarse"] * (dev_c + cfg["lam_geo"] * geo_c)
             + cfg["lam_consistency"] * js + cfg["lam_trust"] * kl
             + cfg["lam_reg"] * reg
             + cfg["w_delta_obj"] * (delta_fixed * pi_f_).sum())
        return {"E": float(e.detach()), "dev_fine": float(dev_f.detach()),
                "dev_coarse": float(dev_c.detach()),
                "geo_fine": float(geo_f.detach()), "geo_coarse": float(geo_c.detach()),
                "js": float(js.detach()), "kl_trust": float(kl.detach()),
                "reg": float(reg),
                "delta_obj": float(cfg["w_delta_obj"] *
                                   (delta_fixed * pi_f_).sum().detach())}

    from aggreg.residual_cost import build_edge_state, delta_stats

    rounds = []
    delta_last = None            # last round's raw delta_C (may carry graph)
    delta_fixed_last = None      # last round's detached, fixed cost
    for t in range(cfg["rounds"]):
        last = (t == cfg["rounds"] - 1)
        cm = torch.enable_grad() if (diff_last_round and last) else torch.no_grad()
        with cm:
            alpha = float(torch.nn.functional.softplus(
                model.alpha_raw[min(t, len(model.alpha_raw) - 1)]))
            p_merged = torch.zeros_like(pi_c)
            p_merged.index_add_(1, parent, pi_f)
            mix = 0.5 * (pi_c.detach() + p_merged.detach()).clamp_min(1e-30)
            js_grad_c = _js_joint_grad(pi_c.detach(), mix).detach()
            js_grad_m = _js_joint_grad(p_merged.detach(), mix).detach()
            js_grad_f = js_grad_m[:, parent]
            trust = _kl_grad(pi_f.detach(), P0_plan, clip=cfg["feedback_clip"])

            # ---- P5: observable state from the CURRENT student state --------
            state = build_edge_state(model, obs, pi_f, theta, n_hat, za, zb_f,
                                     residual_clip=cfg["residual_clip"])
            delta_C = head(state)                       # [N,M], graph only on last
            delta_fixed = delta_C.detach()              # fixed for this step's acceptance
            delta_last = delta_C
            delta_fixed_last = delta_fixed

            cost_f = (c_feat_f + cfg["lam_geo"] * c_geo_f
                      + (alpha * g_f if t > 0 else 0.0)
                      + cfg["lam_trust"] * trust
                      + cfg["lam_consistency"] * js_grad_f
                      + delta_C)
            cost_c = (c_feat_c + cfg["lam_geo"] * c_geo_c
                      + (alpha * g_c if t > 0 else 0.0)
                      + cfg["lam_consistency"] * js_grad_c)
            pi_f_new = semi_uot(cost_f, n_hat, epsilon=model.eps,
                                tau_b=model.tau, iterations=model.iters)[0]
            pi_c_new = semi_uot(cost_c, n_hat_c, epsilon=model.eps,
                                tau_b=model.tau, iterations=model.iters)[0]
            ot_calls += 2
            _, _, raw_f = count_observation(pi_f_new.detach(), obs.source_counts,
                                            obs.target_counts)
            _, _, raw_c = count_observation(pi_c_new.detach(), obs.source_counts,
                                            c_counts)
            g_f = normalize_aggregation_gradient(raw_f, first_order=True,
                                                 clip=cfg["feedback_clip"])
            g_c = normalize_aggregation_gradient(raw_c, first_order=True,
                                                 clip=cfg["feedback_clip"])

            # shared T from both views; detached plans (P3 geometry path)
            tgt_f, _ = model.geometry.projection_targets(pi_f_new.detach(), theta,
                                                         obs.source_xy,
                                                         obs.target_xy,
                                                         obs.target_halfwidth,
                                                         length_scale=ls)
            tgt_c, _ = model.geometry.projection_targets(pi_c_new.detach(), theta,
                                                         obs.source_xy, c_xy, c_hw,
                                                         length_scale=ls)
            src_stack = torch.cat([obs.source_xy, obs.source_xy], 0)
            tgt_stack = torch.cat([tgt_f, tgt_c], 0)
            w_f = cfg["w_fine"] * pi_f_new.detach().sum(1)
            w_c = cfg["w_coarse"] * pi_c_new.detach().sum(1)
            theta_fit = model.geometry.fit(src_stack, tgt_stack,
                                           torch.cat([w_f, w_c], 0),
                                           prior=theta0)

            cur, _, _ = None, None, None
            cur = plan_objective_p5(pi_f.detach(), pi_c.detach(), theta.detach(),
                                    delta_fixed)
            eta = cfg["eta_init"]
            backtracks = 0
            best = None
            while True:
                theta_cand = (1 - eta) * theta + eta * theta_fit
                pi_f_cand = (1 - eta) * pi_f + eta * pi_f_new      # graph on last round
                pi_c_cand = (1 - eta) * pi_c + eta * pi_c_new
                cand = plan_objective_p5(pi_f_cand.detach(), pi_c_cand.detach(),
                                         theta_cand.detach(), delta_fixed)
                if cand["E"] <= cur["E"] or backtracks >= cfg["max_backtracks"]:
                    best = (theta_cand, pi_f_cand, pi_c_cand, cand, eta)
                    break
                backtracks += 1
                eta *= 0.5
            theta, pi_f, pi_c, new, eta = best
            theta = theta.detach()
            pi_c = pi_c.detach()
            c_geo_f = model.geometry.cost(theta, obs.source_xy, obs.target_xy,
                                          obs.target_halfwidth, length_scale=ls)
            c_geo_c = model.geometry.cost(theta, obs.source_xy, c_xy, c_hw,
                                          length_scale=ls)
            rec = {"round": t + 1, "eta": float(eta), "backtracks": int(backtracks),
                   "accepted": bool(new["E"] <= cur["E"]), "E_prev": cur["E"]}
            rec |= {k: new[k] for k in ("E", "dev_fine", "dev_coarse",
                                        "geo_fine", "geo_coarse", "js",
                                        "kl_trust", "reg", "delta_obj")}
            rec |= delta_stats(delta_fixed, eps_ot=model.eps)
            rec["theta"] = theta.detach().cpu().numpy().tolist()
            rec["colsum_fine_err"] = float((pi_f.detach().sum(0) - n_hat / f["n"]).abs().mean())
            rec["colsum_coarse_err"] = float((pi_c.sum(0) - n_hat_c / f["n"]).abs().mean())
            rounds.append(rec)

    _sync()
    pi_f = pi_f
    pred_xy_transport = (pi_f @ obs.target_xy) / pi_f.sum(1, keepdim=True).clamp_min(1e-12)
    return {
        "pi": pi_f, "pi_coarse": pi_c.detach(), "n_hat": n_hat,
        "n_hat_coarse": n_hat_c, "theta": theta, "ls": ls,
        "rounds": rounds, "ot_calls": ot_calls,
        "walltime": time.time() - t_start, "n_iterations": model.iters,
        "pred_xy_warp": apply_affine(obs.source_xy, theta),
        "pred_xy_transport": pred_xy_transport,
        "delta_C": delta_last,                 # raw (grad on last round when training)
        "delta_C_fixed": delta_fixed_last,     # detached, used for acceptance
        "coarse_view": f["coarse_view"],
    }
