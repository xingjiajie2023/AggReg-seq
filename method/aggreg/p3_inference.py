"""P3 inference-only solver: shared transform + independent multi-view plans.

Frozen checkpoints (encoder / matcher / capacity head are never updated). Only
the inference procedure changes. Three modes are compared under an equal OT
budget:

  native_feedback              current model forward (baseline)
  native_feedback_matched      same loop, 2x Sinkhorn budget (matches the two
                               views of the multi-view mode: 6 plan solves)
  shared_transform_multiview   the P3 mechanism

Multi-view construction uses OBSERVED fine spots only: adjacent observed spots
are merged 2x2, parent indices stored, coarse counts = R^T fine counts, and the
coarse reference mass is the pushforward of the base capacity prediction
(b_c = R^T b_f). No truth, no oracle cell counts, no true members anywhere.

Energy (per pair, evaluated only for backtracking / logging):
  E = sum_s w_s [L_agg(P^s) + lam_g L_geo(P^s, T)]
      + lam_s JS(P^c, P^f R) + lam_t KL(P^f || P0^f) + lam_r ||T - T0||^2 / D^2

The solver never sees supervision: `solve_pair` only accepts the observation
dict produced by `load_pair`'s first return value.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from aggreg.ops import (apply_affine, box_geometry, count_observation,
                        normalize_aggregation_gradient, semi_uot)

MODES = ("native_feedback", "native_feedback_matched", "shared_transform_multiview")

DEFAULT_CFG = {
    "rounds": 3,
    "w_fine": 1.0,
    "w_coarse": 0.5,
    "lam_geo": 1.0,
    "lam_consistency": 0.1,
    "lam_trust": 0.01,
    "lam_reg": 0.01,
    "max_backtracks": 3,
    "eta_init": 1.0,
    "feedback_clip": 5.0,
    "merge_factor": 2,          # extra coarse view = 2x2 merge of observed spots
}


# --------------------------------------------------------------------------
# observed-view construction
# --------------------------------------------------------------------------
def construct_coarse_view(fine_xy, fine_halfwidth, fine_counts, merge=2,
                          coarse_xy=None, coarse_halfwidth=None):
    """Merge OBSERVED fine spots into a coarse view (no truth used).

    Two equivalent, purely-observable ways to get the coarse lattice:

    1. ``coarse_xy`` supplied (it lives in ``observation.npz`` and is derived
       from the platform grid, never from truth): assign each fine spot to the
       nearest coarse center. This is exact for the generated data and is the
       route used by the runner.
    2. otherwise recover the tile lattice from the observable half-width and
       group merge x merge tiles. Grid origin is anchored on the lattice
       itself (the modal fractional offset), NOT on min(observed xy), which
       shifted the grid and changed the number of coarse columns.

    Note (measured): reconstructing the lattice from fine spots alone does not
    reproduce the generator's coarse grid, because the generator tiles the
    whole source bbox and keeps only occupied tiles, while fine spots only
    reveal the fine-level occupancy. Supplying coarse_xy removes that mismatch
    (54 vs 53, 21 vs 18, 46 vs 56 -> exact).
    """
    xy = np.asarray(fine_xy, dtype=np.float64)
    hw = np.asarray(fine_halfwidth, dtype=np.float64)
    Yf = fine_counts.toarray() if hasattr(fine_counts, "toarray") else np.asarray(fine_counts)
    Yf = Yf.astype(np.float32, copy=False)

    if coarse_xy is not None:
        cxy = np.asarray(coarse_xy, dtype=np.float64)
        tile = float(2.0 * np.median(np.asarray(coarse_halfwidth, dtype=np.float64)))
        # nearest coarse centre (exact assignment on the generator lattice)
        from scipy.spatial import cKDTree
        d, parent = cKDTree(cxy).query(xy, k=1)
        if d.max() > tile * 0.75:
            raise ValueError("fine spot not close to any coarse centre; "
                             "coarse view construction is inconsistent")
        m = len(cxy)
        parent = parent.astype(np.int64)
        Yc = np.zeros((m, Yf.shape[1]), dtype=np.float32)
        np.add.at(Yc, parent, Yf)
        chw = np.asarray(coarse_halfwidth, dtype=np.float64)
        return {
            "parent": parent, "xy": cxy, "halfwidth": chw,
            "counts": Yc, "n_spots": m, "tile": tile, "merge": int(merge),
        }

    tile = 2.0 * np.median(hw, axis=0)              # observable tile edge
    frac = xy / tile
    off = np.median(frac - np.rint(frac), axis=0)
    ij = np.rint(frac - off).astype(np.int64)
    ij = ij - ij.min(0)
    cij = ij // merge
    w_c = int(cij[:, 0].max()) + 1
    key = cij[:, 0] * w_c + cij[:, 1]
    uniq, inv = np.unique(key, return_inverse=True)
    m = len(uniq)
    cxy = np.zeros((m, 2), dtype=np.float64)
    np.add.at(cxy, inv, xy)
    cxy /= np.bincount(inv, minlength=m)[:, None]
    parent = inv.astype(np.int64)
    Yf = fine_counts.toarray() if hasattr(fine_counts, "toarray") else np.asarray(fine_counts)
    Yf = Yf.astype(np.float32, copy=False)
    # R^T Y_f  (exact, integer-preserving; dense add is fine for M<=~2k)
    Yc = np.zeros((m, Yf.shape[1]), dtype=np.float32)
    np.add.at(Yc, parent, Yf)
    return {
        "parent": parent, "xy": cxy,
        "halfwidth": np.full((m, 2), tile * merge / 2.0),
        "counts": Yc, "n_spots": m,
        "tile": tile * merge, "merge": int(merge),
    }


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _js_joint(pc, pm):
    """JS (base 2) between two joint plans over cells x coarse spots.

    Both plans have identical row masses (1/N); the divergence measures how
    differently they *route* mass across coarse spots, which is not pinned by
    the consistent marginals b_c = R^T b_f.
    """
    eps = 1e-30
    pc = pc.clamp_min(eps)
    pm = pm.clamp_min(eps)
    m = 0.5 * (pc + pm)
    return (0.5 * (pc * (pc / m).log()).sum()
            + 0.5 * (pm * (pm / m).log()).sum()) / math.log(2.0)


def _js_joint_grad(p, m):
    """d JS / d p_ij for the joint plan (base 2), clipped."""
    eps = 1e-30
    return 0.5 * (p.clamp_min(eps) / m.clamp_min(eps)).log() / math.log(2.0)


def _kl_grad(p, p0, clip=5.0):
    """d KL(p||p0)/dp = log(p/p0)+1, clipped and centred (linearisation only)."""
    g = (p.clamp_min(1e-30) / p0.clamp_min(1e-30)).log() + 1.0
    return (g - g.mean()).clamp(-clip, clip)


def _expected_geo(plan, geo_cost, plan_mass):
    return (plan * geo_cost).sum() / max(float(plan_mass), 1e-12)


# --------------------------------------------------------------------------
# native loop (re-implemented so the budget can be scaled without touching
# the frozen module; mirrors AggRegModel.forward exactly at equal settings)
# --------------------------------------------------------------------------
def native_loop(model, obs, n_rounds=None, iterations=None, init_transform=None,
                molecular_feedback=True, beta_feedback=1.0):
    """Frozen model's native feedback loop.

    ``init_transform`` (optional, [3,2]) is an EXPLICIT external initial pose.
    When supplied it REPLACES the internal uniform-plan affine initialisation,
    so a caller-provided warm start cannot be silently overwritten. The rest of
    the loop is unchanged; default ``None`` is bit-for-bit the original path.

    ``molecular_feedback=False`` zeroes ONLY the aggregation-reconstruction
    gradient term that is added to the matching cost from round 2 on (A3 arm).
    The expression-cost term, the geometric feedback and the transform fitting
    are untouched; ``False`` is NOT the same as "no aggregation modelling".

    ``beta_feedback`` (default 1.0) is a MULTIPLIER on that same injection
    term, applied identically here and in the P5 loop. 1.0 is bit-for-bit the
    original path; 0.0 equals ``molecular_feedback=False`` for this term only.
    It does not touch the expression cost, B2 or the geometry cost.
    """
    n_rounds = n_rounds or model.n_rounds
    iterations = iterations or model.iters
    za = model.adapter(obs.source_features)
    zb = model.adapter(obs.target_features)
    n_hat = model.capacity(zb, obs.target_counts, obs.source_counts)
    c_feat = model.feature_cost(za, zb)
    n = obs.source_counts.shape[0]
    span = obs.source_xy.max(dim=0).values - obs.source_xy.min(dim=0).values
    ls = float(span.norm().detach())
    pi0 = torch.full_like(c_feat, 1.0 / (n * c_feat.shape[1]))
    if init_transform is None:
        theta = model.geometry.fit(obs.source_xy, pi0 @ obs.target_xy, pi0.sum(1))
    else:
        theta = torch.as_tensor(init_transform, dtype=obs.source_xy.dtype,
                                device=obs.source_xy.device).clone()
    c_geo = model.geometry.cost(theta, obs.source_xy, obs.target_xy,
                                obs.target_halfwidth, length_scale=ls)
    g_agg = torch.zeros_like(c_feat)
    plan = None
    rounds, ot_calls = [], 0
    t0 = time.time()
    for t in range(n_rounds):
        cost = c_feat + c_geo + (float(beta_feedback) * torch.nn.functional.softplus(model.alpha_raw[min(t, len(model.alpha_raw) - 1)]) * g_agg
                                 if (model.use_feedback and t > 0 and molecular_feedback) else 0.0)
        plan, _ = semi_uot(cost, n_hat, epsilon=model.eps, tau_b=model.tau,
                           iterations=iterations)
        ot_calls += 1
        lam, dev, raw_grad = count_observation(plan, obs.source_counts, obs.target_counts)
        if model.use_feedback and t < n_rounds - 1:
            g_agg = normalize_aggregation_gradient(raw_grad, first_order=True,
                                                   clip=5.0)
        targets, _ = model.geometry.projection_targets(plan, theta, obs.source_xy,
                                                       obs.target_xy, obs.target_halfwidth,
                                                       length_scale=ls)
        theta = model.geometry.fit(obs.source_xy, targets, plan.sum(1))
        c_geo = model.geometry.cost(theta, obs.source_xy, obs.target_xy,
                                    obs.target_halfwidth, length_scale=ls)
        rounds.append({"round": t + 1, "deviance": float(dev.detach()),
                       "eta": 1.0, "backtracks": 0,
                       "theta": theta.detach().cpu().numpy().tolist()})
    return {
        "pi": plan, "n_hat": n_hat, "theta": theta, "ls": ls,
        "rounds": rounds, "ot_calls": ot_calls,
        "walltime": time.time() - t0, "n_iterations": iterations,
        "pred_xy_warp": apply_affine(obs.source_xy, theta),
        "pred_xy_transport": (plan @ obs.target_xy) /
                             plan.sum(1, keepdim=True).clamp_min(1e-12),
    }


# --------------------------------------------------------------------------
# multi-view solver
# --------------------------------------------------------------------------
def solve_pair(model, obs, coarse_features, cfg=None, coarse_lattice=None):
    """Shared-transform multi-view inference. Observation-only; no truth.

    coarse_features: frozen-PCA features of the constructed coarse view counts
    (transform_features applied by the caller with the same extractor).
    coarse_lattice: (coarse_xy, coarse_halfwidth) from observation.npz. Both
    are pure platform geometry, so passing them keeps the solver truth-free.
    """
    cfg = dict(DEFAULT_CFG, **(cfg or {}))
    n = obs.source_counts.shape[0]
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
    m_c = c_xy.shape[0]

    span = obs.source_xy.max(dim=0).values - obs.source_xy.min(dim=0).values
    ls = float(span.norm().detach())

    # ---- frozen heads ----
    with torch.no_grad():
        za = model.adapter(obs.source_features)
        zb_f = model.adapter(obs.target_features)
        zb_c = model.adapter(c_feats)
        n_hat = model.capacity(zb_f, obs.target_counts, obs.source_counts)
    c_feat_f = model.feature_cost(za, zb_f)
    c_feat_c = model.feature_cost(za, zb_c)
    b_f = (n_hat / n).clamp_min(1e-8)
    n_hat_c = torch.zeros(m_c, dtype=b_f.dtype, device=b_f.device)
    n_hat_c.index_add_(0, parent, n_hat)          # R^T n_hat  (pushforward)
    b_c = (n_hat_c / n).clamp_min(1e-8)

    # ---- P0 / theta0 from the frozen model's native feedback result -------
    # The plan spec says P0 "comes from the current frozen model, not truth".
    # Starting from the uniform plan made KL explode once feedback sharpened
    # the plan (first-round plan is diffuse, effective cols ~200), so E rose
    # monotonically and every step was rejected. The native feedback output is
    # the correct reference: the solver then only has to *improve* on it, and
    # the matched-budget baseline is the same starting point.
    native = native_loop(model, obs, n_rounds=model.n_rounds, iterations=model.iters)
    pi_f = native["pi"].detach().clone()
    theta = native["theta"].detach().clone()
    theta0 = theta.clone()
    m_f = obs.target_counts.shape[0]
    # Trust-region reference in PLAN units (rows sum to 1/N). Keeping P0 as a
    # conditional-assignment matrix (rows sum to 1) while pi is a plan scales
    # the per-element ratio by N and made KL ~1e2, swamping every other term.
    P0_plan = pi_f.detach().clone()
    c_geo_f = model.geometry.cost(theta, obs.source_xy, obs.target_xy,
                                  obs.target_halfwidth, length_scale=ls)
    c_geo_c = model.geometry.cost(theta, obs.source_xy, c_xy, c_hw,
                                  length_scale=ls)
    g_f = torch.zeros_like(c_feat_f)
    g_c = torch.zeros_like(c_feat_c)
    pi_c = semi_uot(c_feat_c + cfg["lam_geo"] * c_geo_c, n_hat_c, epsilon=model.eps,
                    tau_b=model.tau, iterations=model.iters)[0]
    ot_calls = native["ot_calls"] + 1
    D2 = max(ls ** 2, 1e-12)

    def plan_objective(pi_f_, pi_c_, th_):
        """Observation-only energy (truth never enters)."""
        lam_f, dev_f, raw_f = count_observation(pi_f_, obs.source_counts,
                                                obs.target_counts)
        lam_c, dev_c, raw_c = count_observation(pi_c_, obs.source_counts, c_counts)
        cg_f = model.geometry.cost(th_, obs.source_xy, obs.target_xy,
                                   obs.target_halfwidth, length_scale=ls)
        cg_c = model.geometry.cost(th_, obs.source_xy, c_xy, c_hw, length_scale=ls)
        geo_f = _expected_geo(pi_f_, cg_f, 1.0)
        geo_c = _expected_geo(pi_c_, cg_c, 1.0)
        # joint-plan consistency: JS(P^c, P^f R). Marginal-only JS is identically
        # zero here because b_c = R^T b_f already ties the column masses.
        p_merged = torch.zeros_like(pi_c_)
        p_merged.index_add_(1, parent, pi_f_)
        js = _js_joint(pi_c_, p_merged)
        P = pi_f_.clamp_min(1e-30)                     # plan units
        kl = (P * (P / P0_plan.clamp_min(1e-30)).log()).sum()   # KL(pi || P0)
        reg = float(((th_ - theta0) ** 2).sum()) / D2
        e = (cfg["w_fine"] * (dev_f + cfg["lam_geo"] * geo_f)
             + cfg["w_coarse"] * (dev_c + cfg["lam_geo"] * geo_c)
             + cfg["lam_consistency"] * js + cfg["lam_trust"] * kl
             + cfg["lam_reg"] * reg)
        return {"E": float(e.detach()), "dev_fine": float(dev_f.detach()),
                "dev_coarse": float(dev_c.detach()),
                "geo_fine": float(geo_f.detach()), "geo_coarse": float(geo_c.detach()),
                "js": float(js.detach()), "kl_trust": float(kl.detach()),
                "reg": float(reg)}, raw_f, raw_c

    rounds = []
    t_start = time.time()
    for t in range(cfg["rounds"]):
        alpha = float(torch.nn.functional.softplus(
            model.alpha_raw[min(t, len(model.alpha_raw) - 1)]))
        # joint-plan consistency enters as an additive cost on both plans
        p_merged = torch.zeros_like(pi_c)
        p_merged.index_add_(1, parent, pi_f)
        mix = 0.5 * (pi_c.detach() + p_merged.detach()).clamp_min(1e-30)
        js_grad_c = _js_joint_grad(pi_c.detach(), mix).detach()
        js_grad_m = _js_joint_grad(p_merged.detach(), mix).detach()
        # each fine spot inherits its parent's coarse-column gradient
        js_grad_f = js_grad_m[:, parent]        # [N, m_c] -> [N, m_f], one-hot copy
        trust = _kl_grad(pi_f.detach(), P0_plan, clip=cfg["feedback_clip"])

        cost_f = (c_feat_f + cfg["lam_geo"] * c_geo_f
                  + (alpha * g_f if t > 0 else 0.0)
                  + cfg["lam_trust"] * trust
                  + cfg["lam_consistency"] * js_grad_f)
        cost_c = (c_feat_c + cfg["lam_geo"] * c_geo_c
                  + (alpha * g_c if t > 0 else 0.0)
                  + cfg["lam_consistency"] * js_grad_c)
        pi_f_new = semi_uot(cost_f, n_hat, epsilon=model.eps, tau_b=model.tau,
                            iterations=model.iters)[0]
        pi_c_new = semi_uot(cost_c, n_hat_c, epsilon=model.eps, tau_b=model.tau,
                            iterations=model.iters)[0]
        ot_calls += 2
        _, _, raw_f = count_observation(pi_f_new, obs.source_counts, obs.target_counts)
        _, _, raw_c = count_observation(pi_c_new, obs.source_counts, c_counts)
        g_f = normalize_aggregation_gradient(raw_f, first_order=True,
                                             clip=cfg["feedback_clip"])
        g_c = normalize_aggregation_gradient(raw_c, first_order=True,
                                             clip=cfg["feedback_clip"])

        # ---- shared T from BOTH views (joint projection targets) ----
        tgt_f, _ = model.geometry.projection_targets(pi_f_new, theta, obs.source_xy,
                                                     obs.target_xy,
                                                     obs.target_halfwidth,
                                                     length_scale=ls)
        tgt_c, _ = model.geometry.projection_targets(pi_c_new, theta, obs.source_xy,
                                                     c_xy, c_hw, length_scale=ls)
        src_stack = torch.cat([obs.source_xy, obs.source_xy], 0)
        tgt_stack = torch.cat([tgt_f, tgt_c], 0)
        w_f = cfg["w_fine"] * pi_f_new.sum(1)
        w_c = cfg["w_coarse"] * pi_c_new.sum(1)
        theta_fit = model.geometry.fit(src_stack, tgt_stack,
                                       torch.cat([w_f, w_c], 0),
                                       prior=theta0)

        cur, _, _ = plan_objective(pi_f, pi_c, theta)
        eta = cfg["eta_init"]
        backtracks = 0
        best = None
        while True:
            theta_cand = (1 - eta) * theta + eta * theta_fit
            pi_f_cand = (1 - eta) * pi_f + eta * pi_f_new
            pi_c_cand = (1 - eta) * pi_c + eta * pi_c_new
            cand, _, _ = plan_objective(pi_f_cand, pi_c_cand, theta_cand)
            if cand["E"] <= cur["E"] or backtracks >= cfg["max_backtracks"]:
                best = (theta_cand, pi_f_cand, pi_c_cand, cand, eta)
                break
            backtracks += 1
            eta *= 0.5
        theta, pi_f, pi_c, new, eta = best
        c_geo_f = model.geometry.cost(theta, obs.source_xy, obs.target_xy,
                                      obs.target_halfwidth, length_scale=ls)
        c_geo_c = model.geometry.cost(theta, obs.source_xy, c_xy, c_hw,
                                      length_scale=ls)
        rec = {"round": t + 1, "eta": float(eta), "backtracks": int(backtracks),
               "accepted": bool(new["E"] <= cur["E"]),
               "E_prev": cur["E"]}
        rec |= {k: new[k] for k in ("E", "dev_fine", "dev_coarse", "geo_fine",
                                    "geo_coarse", "js", "kl_trust", "reg")}
        rec["theta"] = theta.detach().cpu().numpy().tolist()
        rec["colsum_fine_err"] = float((pi_f.sum(0) - n_hat / n).abs().mean())
        rec["colsum_coarse_err"] = float((pi_c.sum(0) - n_hat_c / n).abs().mean())
        rounds.append(rec)

    pred_xy_transport = (pi_f @ obs.target_xy) / pi_f.sum(1, keepdim=True).clamp_min(1e-12)
    return {
        "pi": pi_f, "pi_coarse": pi_c, "n_hat": n_hat, "n_hat_coarse": n_hat_c,
        "theta": theta, "ls": ls, "rounds": rounds, "ot_calls": ot_calls,
        "walltime": time.time() - t_start, "n_iterations": model.iters,
        "pred_xy_warp": apply_affine(obs.source_xy, theta),
        "pred_xy_transport": pred_xy_transport,
        "coarse_view": {"parent": parent.cpu().numpy(), "xy": cv["xy"],
                        "n_spots": m_c, "merge": cfg["merge_factor"],
                        "counts_sum": float(cv["counts"].sum())},
    }
