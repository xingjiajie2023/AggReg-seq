"""Inference-time geometry refinement for the frozen A0+P3+B2 model.

This module NEVER trains anything. It adds three observation-only capabilities
on top of ``aggreg/p5_inference.py``:

1. ``pca_mnn_init``  -- joint-PCA -> MNN -> best_fit_transform initial pose.
   This is the SAME minimal initialisation chain used by the STAIR baseline
   adapter of this project (CP10K+log1p, joint PCA(30), cosine MNN, rigid
   Kabsch). It is NOT the full STAIR model (no HGAT embedding, no fine align)
   and is always labelled "PCA-MNN I0".

2. ``robust_refit``  -- Huber/IRLS weighted affine (or optional rigid) fit of a
   GLOBAL T from fine+coarse observed-rectangle projection targets, with an
   optional pose anchor. No OT, no B2 call, no truth.

3. ``solve_pair_geometry`` -- a faithful copy of ``solve_pair_p5`` with three
   explicit hooks: ``init_transform`` (initial T), ``robust`` (replace the
   shared geometry fit) and ``lambda_anchor`` (pose term in the acceptance
   objective). With all hooks off it is numerically identical to P5; the runner
   verifies this against the untouched ``solve_pair_p5`` (G0).

Units / contracts (do not change):
  Pi rows sum to 1/N; conditional assignment p = N*Pi (rows sum to 1).
  T(x) = [1,x] @ theta, theta [3,2] in PHYSICAL source coordinates.
  All fitting uses ORIGINAL source coordinates; transform composition is done
  by re-fitting theta, never by multiplying an already-applied transform.
  D_fit is the OBSERVABLE source-span length scale (model length_scale ls);
  the SCORING normaliser D = meta["diag"] is never touched here.
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass, field

import numpy as np
import torch

from aggreg.ops import (apply_affine, count_observation,
                        normalize_aggregation_gradient, semi_uot)
from aggreg.p3_inference import (_expected_geo, _js_joint, _js_joint_grad,
                                 _kl_grad, construct_coarse_view, native_loop)
from aggreg.p5_inference import DEFAULT_P5

# --------------------------------------------------------------------------
# 1. PCA-MNN initial pose (I0)
# --------------------------------------------------------------------------
def _lognorm(X):
    """Identical to baselines/methods.py::_lognorm (CP10K + log1p)."""
    X = np.asarray(X, dtype=np.float32)
    tot = X.sum(1, keepdims=True)
    tot[tot == 0] = 1.0
    return np.log1p(X / tot * 1e4).astype(np.float32)


def pca_mnn_init(source_xy, source_counts, target_xy, target_counts,
                 gene_ids, seed=0, pca_k=30, num_mnn=1,
                 stair_vendor=None):
    """Return the PCA-MNN initial pose. Observation-only, truth-free.

    Reuses the AUTHOR's ``STAIR.location.align_init.initial_alignment`` and
    ``STAIR.location.transformation.best_fit_transform`` from the pinned vendor
    copy, so the MNN code path is not re-implemented. Only the STAIR *initial*
    alignment stage runs; the full STAIR workflow is NOT executed.
    """
    import anndata as ad
    import scipy.sparse as sp
    from sklearn.decomposition import PCA

    sx = np.asarray(source_xy, dtype=np.float64)
    tx = np.asarray(target_xy, dtype=np.float64)
    XA = np.asarray(source_counts, dtype=np.float32)
    XB = np.asarray(target_counts, dtype=np.float32)
    n, m, g = XA.shape[0], XB.shape[0], XA.shape[1]
    k = int(min(pca_k, g - 1, n - 1, m - 1))
    emb = PCA(n_components=k, random_state=int(seed)).fit_transform(
        np.vstack([_lognorm(XB), _lognorm(XA)])).astype(np.float32)

    genes = [str(v) for v in gene_ids]

    def _mk(X, xy, tag):
        a = ad.AnnData(X=sp.csr_matrix(np.asarray(X, dtype=np.float32)))
        a.var_names = genes
        a.obs_names = [f"{tag}_{i}" for i in range(a.n_obs)]
        a.obsm["spatial"] = np.asarray(xy, dtype=np.float64)
        a.obs["batch_name"] = tag
        return a

    A = _mk(XA, sx, "A")
    B = _mk(XB, tx, "B")
    concat = ad.concat([B, A], join="inner", index_unique=None)
    concat.obsm["spatial"] = np.vstack([tx, sx])
    concat.obsm["STAIR"] = emb
    adatas = [concat[concat.obs["batch_name"] == key].copy()
              for key in ("B", "A")]

    if stair_vendor:
        p = os.path.abspath(stair_vendor)
        if p not in sys.path:
            sys.path.insert(0, p)
    from STAIR.location.align_init import initial_alignment

    aligned, anchors, Ts, scales = initial_alignment(
        adatas, spatial_key="spatial", emb_key="STAIR", num_mnn=num_mnn,
        key_added="transform_init", use_scale=False,
        batch_order=["B", "A"])
    pred = np.asarray(aligned[1].obsm["transform_init"], dtype=np.float64)
    if pred.shape != sx.shape:
        raise ValueError(f"PCA-MNN transform_init shape {pred.shape} != {sx.shape}")

    # theta_init is the affine (in fact rigid) [3,2] fit of ORIGINAL source
    # coordinates -> I0 positions. This is the ONLY transform we pass on; the
    # initial pose is never applied twice.
    design = np.hstack([np.ones((n, 1)), sx])
    theta_init = np.linalg.lstsq(design, pred, rcond=None)[0].astype(np.float64)
    fit_resid = float(np.abs(design @ theta_init - pred).max())
    return {
        "theta_init": theta_init,                    # [3,2] physical
        "pred_I0": pred,                            # [N,2] physical
        "T_homogeneous": np.asarray(Ts[0]),         # author's 3x3 rigid
        "anchors": np.asarray(anchors[0]),          # [n_anchors,2] (B_idx,A_idx)
        "n_anchors": int(np.asarray(anchors[0]).shape[0]),
        "pca_k": k, "num_mnn": num_mnn, "seed": int(seed),
        "rigid_fit_residual": fit_resid,
        "expression": "CP10K+log1p, joint PCA(30), cosine MNN(1), rigid best_fit_transform",
        "workflow": "STAIR initial alignment ONLY (NOT the full STAIR model)",
    }


# --------------------------------------------------------------------------
# 2. observed-rectangle projection, Huber weights, weighted affine
# --------------------------------------------------------------------------
def region_projection(warped, spot_xy, half_width, p_cond, huber_scale=1.5,
                      center_geometry=False):
    """Pi-weighted clamp projection and Huber scale. Observation-only.

    p_cond = N*Pi (rows sum to 1); NO softmax is applied to the OT output.
    delta_i = huber_scale * sum_j p_ij * ||half_width_j||  (observable spot
    half-diagonal; never derived from truth errors).

    center_geometry=True replaces the observed RECTANGLE by the spot CENTRE
    (q = spot_xy) in the projection target only. ``half_width`` is still used
    for the Huber scale and for every residual normalisation, so this arm is
    named "centre-point geometry", not "no extent information at all".
    """
    lo = spot_xy - half_width
    hi = spot_xy + half_width
    if center_geometry:
        q = spot_xy[None].expand(warped.shape[0], -1, -1)
    else:
        q = torch.minimum(torch.maximum(warped[:, None, :], lo[None]), hi[None])
    wsum = p_cond.sum(1, keepdim=True).clamp_min(1e-12)
    z = (p_cond[:, :, None] * q).sum(1) / wsum
    d = (warped - z).square().sum(1).sqrt()
    half_diag = half_width.square().sum(1).sqrt()
    delta = huber_scale * ((p_cond @ half_diag) /
                           wsum.squeeze(1)).clamp_min(1e-12)
    mcols = p_cond.shape[1]
    if mcols == 1:
        conf = torch.ones_like(d)
    else:
        pc = p_cond.clamp_min(1e-30)
        ent = -(pc * pc.log()).sum(1)
        conf = (1.0 - ent / math.log(mcols)).clamp(0.1, 1.0)
    box_d2 = (warped[:, None, :] - q).square().sum(-1)
    return {"z": z, "d": d, "delta": delta, "conf": conf,
            "box_d2": box_d2, "q": q}


def huber_weight(d, delta):
    return torch.minimum(torch.ones_like(d),
                         delta / d.clamp_min(1e-12))


def huber_rho(d, delta):
    return torch.where(d <= delta, 0.5 * d.square(),
                       delta * (d - 0.5 * delta))


def weighted_affine_normalized(x, y, w, D_fit, center=None, ridge=1e-6,
                               rigid=False):
    """WLS affine (or rigid) in centred/D_scaled coordinates -> physical theta.

    Returns theta [3,2] such that [1,x] @ theta == y in PHYSICAL coordinates.
    Only a tiny numerical ridge on the two slope columns is used.
    """
    x = x.to(torch.float64)
    y = y.to(torch.float64)
    w = w.to(torch.float64).clamp_min(0.0)
    c = (x.mean(0) if center is None else center.to(torch.float64))
    xs = (x - c) / D_fit
    ys = (y - c) / D_fit
    if not rigid:
        design = torch.cat([torch.ones_like(xs[:, :1]), xs], dim=1)
        pen = torch.diag(xs.new_tensor([0.0, ridge, ridge]))
        lhs = design.T @ (w[:, None] * design) + pen
        rhs = design.T @ (w[:, None] * ys)
        tc = torch.linalg.solve(lhs, rhs)          # [3,2]
        A, t = tc[1:], tc[0]
    else:
        wm = w.sum().clamp_min(1e-30)
        mx = (w[:, None] * xs).sum(0) / wm
        my = (w[:, None] * ys).sum(0) / wm
        H = (xs - mx).T @ (w[:, None] * (ys - my))
        U, _, Vt = torch.linalg.svd(H)
        R = Vt.T @ U.T
        if float(torch.linalg.det(R)) < 0:
            Vt = Vt.clone()
            Vt[-1, :] *= -1.0
            R = Vt.T @ U.T
        A = R.T
        t = my - mx @ A
    theta = torch.zeros(3, 2, dtype=torch.float64, device=x.device)
    theta[1:] = A
    theta[0] = c + D_fit * t - c @ A
    return theta


# --------------------------------------------------------------------------
# 3. robust (Huber/IRLS) geometry refit
# --------------------------------------------------------------------------
@dataclass
class Trajectory:
    """Ordered prediction snapshots. Truth is NEVER stored here."""
    steps: list = field(default_factory=list)

    def add(self, kind, coords, **meta):
        c = (coords.detach().cpu().numpy().astype(np.float64)
             if torch.is_tensor(coords) else np.asarray(coords, dtype=np.float64))
        rec = {"index": len(self.steps), "kind": str(kind), "coords": c}
        rec.update(meta)
        self.steps.append(rec)
        return len(self.steps) - 1

    def as_payload(self):
        payload = {}
        meta = []
        for s in self.steps:
            i = s["index"]
            payload[f"traj_{i:03d}"] = s["coords"]
            r = {k: v for k, v in s.items() if k != "coords"}
            meta.append(r)
        payload["steps_json"] = np.array(__import__("json").dumps(
            meta, ensure_ascii=False, default=str))
        return payload


def robust_refit(source_xy, theta_start, pi_f, pi_c, fine_xy, fine_hw,
                 c_xy, c_hw, cfg, D_fit, theta_init=None,
                 lambda_anchor=0.0, n_iter=5, huber_scale=1.5,
                 ridge=1e-6, max_backtracks=3, rigid=False,
                 eta_init=1.0, traj=None, step_prefix="robust",
                 theta_ref=None, robust_weights=True,
                 center_geometry=False):
    """IRLS/Huber refit of a GLOBAL affine. No OT / no B2 / no truth.

    Each iteration recomputes the projection targets at the CURRENT T, derives
    Huber weights from the residual to those targets, and solves one weighted
    least-squares. Backtracking accepts only on an OBSERVABLE objective:
      E = mean_k w_k * rho_delta(d_k)/D_fit^2 + lambda_anchor * pose_loss
    with pose_loss = mean_i ||T(x_i)-T_init(x_i)||^2 / D_fit^2.

    Ablation switches (all default = the frozen R2 behaviour):
      pi_c=None            -> coarse view takes no part (fine-only arm).
      robust_weights=False -> extra Huber + entropy-confidence weights = 1;
                              plan mass, view weights and the pose term stay.
      center_geometry=True -> projection target is the spot CENTRE instead of
                              the observed rectangle (Huber scale unchanged).
    """
    dev = source_xy.device
    n = source_xy.shape[0]
    has_coarse = pi_c is not None
    k_rows = n * (2 if has_coarse else 1)
    theta = theta_start.clone().detach().to(dtype=source_xy.dtype)
    if theta_init is not None:
        ti = torch.as_tensor(theta_init, dtype=source_xy.dtype, device=dev)
        init_xy = apply_affine(source_xy, ti)
    else:
        ti, init_xy = None, None
    p_f = (pi_f.detach() * n)
    p_c = (pi_c.detach() * n) if has_coarse else None
    lam = float(lambda_anchor)
    records = []

    # Within ONE IRLS iteration the projection targets z and the Huber /
    # confidence weights are FIXED at the current T. The acceptance objective
    # is exactly the normalised weighted-least-squares objective that
    # theta_fit minimises, plus the pose term -- all observation-only.
    def make_objective(zf, zc, wd_data):
        def objective(th):
            w2 = apply_affine(source_xy, th)
            df = (w2 - zf).square().sum(1)
            if zc is None:
                e_region = float((wd_data * df).sum()) / D_fit ** 2
            else:
                dc = (w2 - zc).square().sum(1)
                e_region = float((wd_data * torch.cat([df, dc], 0)).sum()) / D_fit ** 2
            e_pose = 0.0
            if lam > 0.0 and init_xy is not None:
                e_pose = lam * float((w2 - init_xy).square().sum(1).mean()) / D_fit ** 2
            return float(e_region + e_pose), float(e_region), float(e_pose)
        return objective

    for it in range(n_iter):
        warped = apply_affine(source_xy, theta)
        vf = region_projection(warped, fine_xy, fine_hw, p_f, huber_scale,
                               center_geometry=center_geometry)
        vc = (region_projection(warped, c_xy, c_hw, p_c, huber_scale,
                                center_geometry=center_geometry)
              if has_coarse else None)
        if robust_weights:
            hf, cf = huber_weight(vf["d"], vf["delta"]), vf["conf"]
            hc, cc = ((huber_weight(vc["d"], vc["delta"]), vc["conf"])
                      if has_coarse else (None, None))
        else:
            hf, cf = torch.ones_like(vf["d"]), torch.ones_like(vf["d"])
            hc, cc = ((torch.ones_like(vc["d"]), torch.ones_like(vc["d"]))
                      if has_coarse else (None, None))
        wf = float(cfg["w_fine"]) * hf * cf
        wc = (float(cfg["w_coarse"]) * hc * cc) if has_coarse else None
        if has_coarse:
            xd = torch.cat([source_xy, source_xy], 0)
            yd = torch.cat([vf["z"], vc["z"]], 0)
            wd_data = torch.cat([wf, wc], 0) / k_rows
        else:
            xd, yd = source_xy, vf["z"]
            wd_data = wf / k_rows
        wd = wd_data
        if lam > 0.0 and init_xy is not None:
            xd = torch.cat([xd, source_xy], 0)
            yd = torch.cat([yd, init_xy], 0)
            wd = torch.cat([wd, source_xy.new_full((n,), lam / n)], 0)
        theta_fit = weighted_affine_normalized(
            xd, yd, wd, D_fit, ridge=ridge, rigid=rigid).to(
                dtype=source_xy.dtype, device=dev)

        objective = make_objective(vf["z"], (vc["z"] if has_coarse else None),
                                   wd_data)
        cur = objective(theta)
        if rigid:
            # RIGID CONTROL ONLY: the affine starting pose lies OUTSIDE the
            # rigid feasible set, so interpolation backtracking can never
            # improve the observable objective. Accept the constrained WLS
            # minimiser directly and record that E may rise relative to the
            # (infeasible) affine start. Main G1/G3 always use backtracking.
            cand, new, accepted = theta_fit, objective(theta_fit), True
            eta, bt = float(eta_init), 0
            accept_rule = "constrained_rigid_WLS_minimizer_no_backtrack"
        else:
            eta, bt = float(eta_init), 0
            cand, new, accepted = theta, cur, False
            while True:
                trial = (1 - eta) * theta + eta * theta_fit
                trial_E = objective(trial)
                if trial_E[0] <= cur[0]:
                    cand, new, accepted = trial, trial_E, True
                    break
                bt += 1
                if bt >= max_backtracks:
                    # REJECT: keep the last accepted pose, never apply a
                    # candidate that increases the observable objective.
                    cand, new, accepted = theta, cur, False
                    break
                eta *= 0.5
            accept_rule = "observable_objective_backtracking"
        theta = cand.detach()
        coords = apply_affine(source_xy, theta)
        rec = {
            "iter": it + 1, "accepted": accepted, "backtracks": bt,
            "acceptance_rule": accept_rule,
            "eta": eta, "E_prev": cur[0], "E": new[0],
            "E_region": new[1], "E_pose": new[2],
            "huber_fine_mean": float(hf.mean()), "huber_fine_min": float(hf.min()),
            "huber_coarse_mean": float(hc.mean()) if has_coarse else 1.0,
            "huber_coarse_min": float(hc.min()) if has_coarse else 1.0,
            "conf_fine_mean": float(cf.mean()),
            "conf_coarse_mean": float(cc.mean()) if has_coarse else 1.0,
            "resid_fine_mean": float(vf["d"].mean()),
            "resid_coarse_mean": float(vc["d"].mean()) if has_coarse else 0.0,
            "theta": theta.detach().cpu().numpy().tolist(),
        }
        records.append(rec)
        if traj is not None:
            key = f"{step_prefix}_{it + 1}"
            traj.add(key, coords, geometry_update=it + 1, accepted=accepted,
                     backtracks=bt, E=new[0], E_region=new[1], E_pose=new[2],
                     theta=rec["theta"])
        # Full weight arrays are kept for audit on the final iteration only.
    aux = {
        "huber_fine": hf.detach().cpu().numpy().astype(np.float32),
        "huber_coarse": (hc.detach().cpu().numpy().astype(np.float32)
                         if has_coarse else np.ones(1, dtype=np.float32)),
        "conf_fine": cf.detach().cpu().numpy().astype(np.float32),
        "conf_coarse": (cc.detach().cpu().numpy().astype(np.float32)
                        if has_coarse else np.ones(1, dtype=np.float32)),
    }
    return theta, records, aux


# --------------------------------------------------------------------------
# 4. frozen cache with an explicit init_transform entry
# --------------------------------------------------------------------------
def prepare_frozen_init(model, obs, coarse_features, coarse_lattice, cfg,
                        theta_init=None, molecular_feedback=True,
                        use_coarse=True, beta_feedback=1.0):
    """Mirror of p5_inference.prepare_frozen with extra optional hooks.

    theta_init=None reproduces prepare_frozen exactly. When supplied, the
    native warm-start loop receives it via native_loop(init_transform=...), so
    P0 / pi0 are produced by THIS group's own loop, and theta0 (the prior /
    trust-region reference) is the supplied pose rather than the native fit.

    molecular_feedback=False zeroes the aggregation-reconstruction gradient in
    the native warm-start loop (A3 arm).
    beta_feedback (default 1.0) scales that same injection in the warm start;
    the warm-start round count is model.n_rounds and is NOT p3_rounds.
    use_coarse=False skips the coarse initial OT solve entirely and returns
    pi_c0=None (A2 arm); no coarse quantity is produced for downstream use.
    """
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
    n_hat_c.index_add_(0, parent, n_hat)
    native = native_loop(model, obs, n_rounds=model.n_rounds,
                         iterations=model.iters, init_transform=theta_init,
                         molecular_feedback=molecular_feedback,
                         beta_feedback=beta_feedback)
    pi0 = native["pi"].detach().clone()
    if theta_init is None:
        theta0 = native["theta"].detach().clone()
    else:
        theta0 = torch.as_tensor(theta_init, dtype=obs.source_xy.dtype,
                                 device=dev).clone()
    c_geo_f = model.geometry.cost(theta0, obs.source_xy, obs.target_xy,
                                  obs.target_halfwidth, length_scale=ls)
    if use_coarse:
        c_geo_c = model.geometry.cost(theta0, obs.source_xy, c_xy, c_hw,
                                      length_scale=ls)
        pi_c0 = semi_uot(c_feat_c + cfg["lam_geo"] * c_geo_c, n_hat_c,
                         epsilon=model.eps, tau_b=model.tau,
                         iterations=model.iters)[0]
    else:
        c_geo_c, pi_c0 = None, None
    return {
        "za": za.detach(), "zb_f": zb_f.detach(), "n_hat": n_hat.detach(),
        "c_feat_f": c_feat_f.detach(), "c_feat_c": c_feat_c.detach(),
        "n_hat_c": n_hat_c.detach(), "c_xy": c_xy, "c_hw": c_hw,
        "c_counts": c_counts, "parent": parent, "pi0": pi0, "theta0": theta0,
        "c_geo_f0": c_geo_f.detach(),
        "c_geo_c0": c_geo_c.detach() if c_geo_c is not None else None,
        "pi_c0": pi_c0.detach() if pi_c0 is not None else None,
        "ls": ls, "D2": max(ls ** 2, 1e-12),
        "P0_plan": pi0.clone(), "native_ot_calls": native["ot_calls"],
        "native_theta": native["theta"].detach().clone(),
        "init_transform_applied": theta_init is not None,
        "coarse_used_in_prepare": bool(use_coarse),
        "coarse_view": {"parent": cv["parent"], "xy": cv["xy"],
                        "n_spots": len(cv["xy"]), "merge": cfg["merge_factor"]},
        "n": n, "m_f": obs.target_counts.shape[0],
    }


# --------------------------------------------------------------------------
# 5. generalised P5 loop (G0-equivalent by default; G2/G3 with hooks)
# --------------------------------------------------------------------------
def pose_loss(source_xy, theta, theta_init, D_fit):
    if theta_init is None:
        return 0.0
    ti = torch.as_tensor(theta_init, dtype=source_xy.dtype,
                         device=source_xy.device)
    d = apply_affine(source_xy, theta) - apply_affine(source_xy, ti)
    return float(d.square().sum(1).mean()) / (D_fit ** 2)


def solve_pair_geometry(model, obs, coarse_features, head, cfg=None,
                        coarse_lattice=None, frozen=None, init_transform=None,
                        robust=False, lambda_anchor=0.0, n_robust=5,
                        huber_scale=1.5, ridge=1e-6, rigid_control=False,
                        traj=None, D_fit=None, use_b2=True, use_coarse=True,
                        molecular_feedback=True, pose_ref_native=False,
                        robust_weights=True, center_geometry=False,
                        beta_feedback=1.0, alpha_b2=1.0):
    """P5 loop + explicit init / robust-fit / pose-anchor hooks.

    Identical to solve_pair_p5 when init_transform=None, robust=False,
    lambda_anchor=0. Truth is never read.

    Ablation switches (defaults = frozen R2 behaviour), one per arm:
      use_b2=False              A1: head output identically 0 in BOTH the
                                matching cost and the acceptance objective;
                                capacity head / A0 untouched.
      use_coarse=False          A2: no coarse plan solve, no coarse objective
                                term, no coarse contribution to the shared
                                fit. Fine OT count is unchanged.
      molecular_feedback=False  A3: aggregation-reconstruction gradient set to
                                0 in the native loop and in the P5 loop.
      pose_ref_native=True      A4: pose anchor refers to the group's OWN
                                native initial pose (no MNN injection).
      robust_weights=False      A5: Huber and entropy-confidence weights = 1.
      center_geometry=True      A8: projection targets use spot centres.
      beta_feedback (float, 1.0) multiplier on the molecular-feedback injection
                                term, applied in the warm start AND every fine
                                round (same factor, not a training-loss weight).
      alpha_b2 (float, 1.0)     multiplier on delta_C, applied to the matching
                                cost and to the linear acceptance term with the
                                SAME factor; the capacity head is untouched.
    """
    cfg = dict(DEFAULT_P5, **(cfg or {}))
    beta_feedback = float(beta_feedback)
    alpha_b2 = float(alpha_b2)
    f = frozen if frozen is not None else prepare_frozen_init(
        model, obs, coarse_features, coarse_lattice, cfg,
        theta_init=init_transform, molecular_feedback=molecular_feedback,
        use_coarse=use_coarse, beta_feedback=beta_feedback)
    dev = obs.target_xy.device
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t_start = time.time()

    za, zb_f, n_hat = f["za"], f["zb_f"], f["n_hat"]
    c_feat_f, n_hat_c = f["c_feat_f"], f["n_hat_c"]
    c_xy, c_hw, c_counts, parent = f["c_xy"], f["c_hw"], f["c_counts"], f["parent"]
    P0_plan, theta0, ls = f["P0_plan"], f["theta0"], f["ls"]
    D_fit = float(D_fit or ls)
    lam_anchor = float(lambda_anchor)
    pose_ref = theta0 if pose_ref_native else init_transform
    c_feat_c = f["c_feat_c"] if use_coarse else None

    pi_f = f["pi0"].clone()
    pi_c = f["pi_c0"].clone() if use_coarse else None
    theta = f["theta0"].clone()
    c_geo_f = f["c_geo_f0"].clone()
    c_geo_c = f["c_geo_c0"].clone() if use_coarse else None
    g_f = torch.zeros_like(c_feat_f)
    g_c = torch.zeros_like(c_feat_c) if use_coarse else None
    ot_calls = f["native_ot_calls"] + (1 if use_coarse else 0)
    coarse_ot_calls = 1 if use_coarse else 0
    geom_updates = 0
    b2_calls = 0
    delta_absmax = 0.0
    feedback_absmax = 0.0
    robust_records = []
    aux_weights = {}

    def plan_objective(pi_f_, pi_c_, th_, delta_fixed):
        lam_f, dev_f, _ = count_observation(pi_f_, obs.source_counts,
                                            obs.target_counts)
        cg_f = model.geometry.cost(th_, obs.source_xy, obs.target_xy,
                                   obs.target_halfwidth, length_scale=ls)
        geo_f = _expected_geo(pi_f_, cg_f, 1.0)
        e = cfg["w_fine"] * (dev_f + cfg["lam_geo"] * geo_f)
        out = {"dev_fine": float(dev_f.detach()), "geo_fine": float(geo_f.detach())}
        if use_coarse:
            lam_c, dev_c, _ = count_observation(pi_c_, obs.source_counts, c_counts)
            cg_c = model.geometry.cost(th_, obs.source_xy, c_xy, c_hw,
                                       length_scale=ls)
            geo_c = _expected_geo(pi_c_, cg_c, 1.0)
            p_merged = torch.zeros_like(pi_c_)
            p_merged.index_add_(1, parent, pi_f_)
            js = _js_joint(pi_c_, p_merged)
            e = (e + cfg["w_coarse"] * (dev_c + cfg["lam_geo"] * geo_c)
                 + cfg["lam_consistency"] * js)
            out |= {"dev_coarse": float(dev_c.detach()),
                    "geo_coarse": float(geo_c.detach()), "js": float(js.detach())}
        else:
            out |= {"dev_coarse": 0.0, "geo_coarse": 0.0, "js": 0.0}
        P = pi_f_.clamp_min(1e-30)
        kl = (P * (P / P0_plan.clamp_min(1e-30)).log()).sum()
        reg = float(((th_ - theta0) ** 2).sum()) / f["D2"]
        delt = float(cfg["w_delta_obj"] * (delta_fixed * pi_f_).sum())
        e = e + cfg["lam_trust"] * kl + cfg["lam_reg"] * reg + delt
        ep = (lam_anchor * pose_loss(obs.source_xy, th_, pose_ref, D_fit)
              if pose_ref is not None else 0.0)
        out |= {"E": float(e.detach()) + ep, "E_p3_delta_free": float(e.detach()),
                "E_pose": float(ep), "kl_trust": float(kl.detach()),
                "reg": float(reg), "delta_obj": delt}
        return out

    from aggreg.residual_cost import build_edge_state, delta_stats

    rounds = []
    delta_fixed_last = None
    with torch.no_grad():
        for t in range(cfg["rounds"]):
            alpha = float(torch.nn.functional.softplus(
                model.alpha_raw[min(t, len(model.alpha_raw) - 1)]))
            if use_coarse:
                p_merged = torch.zeros_like(pi_c)
                p_merged.index_add_(1, parent, pi_f)
                mix = 0.5 * (pi_c + p_merged).clamp_min(1e-30)
                js_grad_c = _js_joint_grad(pi_c, mix)
                js_grad_m = _js_joint_grad(p_merged, mix)
                js_grad_f = js_grad_m[:, parent]
            trust = _kl_grad(pi_f, P0_plan, clip=cfg["feedback_clip"])

            state = build_edge_state(model, obs, pi_f, theta, n_hat, za, zb_f,
                                     residual_clip=cfg["residual_clip"],
                                     center_geometry=center_geometry)
            if use_b2:
                delta_C = alpha_b2 * head(state)
                b2_calls += 1
            else:
                delta_C = torch.zeros_like(c_feat_f)
            delta_fixed = delta_C.detach()
            delta_fixed_last = delta_fixed
            delta_absmax = max(delta_absmax, float(delta_fixed.abs().max()))

            fb_f = (beta_feedback * alpha * g_f
                    if (t > 0 and molecular_feedback) else 0.0)
            cost_f = (c_feat_f + cfg["lam_geo"] * c_geo_f + fb_f
                      + cfg["lam_trust"] * trust
                      + (cfg["lam_consistency"] * js_grad_f if use_coarse else 0.0)
                      + delta_C)
            if t > 0 and molecular_feedback:
                feedback_absmax = max(feedback_absmax, float(fb_f.abs().max()))
            pi_f_new = semi_uot(cost_f, n_hat, epsilon=model.eps,
                                tau_b=model.tau, iterations=model.iters)[0]
            ot_calls += 1
            if use_coarse:
                fb_c = (beta_feedback * alpha * g_c
                        if (t > 0 and molecular_feedback) else 0.0)
                cost_c = (c_feat_c + cfg["lam_geo"] * c_geo_c + fb_c
                          + cfg["lam_consistency"] * js_grad_c)
                pi_c_new = semi_uot(cost_c, n_hat_c, epsilon=model.eps,
                                    tau_b=model.tau, iterations=model.iters)[0]
                ot_calls += 1
                coarse_ot_calls += 1
                _, _, raw_c = count_observation(pi_c_new, obs.source_counts,
                                                c_counts)
                g_c = normalize_aggregation_gradient(raw_c, first_order=True,
                                                     clip=cfg["feedback_clip"])
            else:
                pi_c_new = None
            _, _, raw_f = count_observation(pi_f_new, obs.source_counts,
                                            obs.target_counts)
            g_f = normalize_aggregation_gradient(raw_f, first_order=True,
                                                 clip=cfg["feedback_clip"])

            if traj is not None:
                traj.add(f"r{t+1}_after_ot", apply_affine(obs.source_xy, theta),
                         round=t + 1, ot_calls=ot_calls,
                         theta=theta.detach().cpu().numpy().tolist())

            if robust:
                theta_fit, recs, aux = robust_refit(
                    obs.source_xy, theta, pi_f_new, pi_c_new,
                    obs.target_xy, obs.target_halfwidth, c_xy, c_hw,
                    cfg, D_fit, theta_init=pose_ref,
                    lambda_anchor=lam_anchor, n_iter=n_robust,
                    huber_scale=huber_scale, ridge=ridge,
                    max_backtracks=cfg["max_backtracks"],
                    rigid=rigid_control, traj=traj,
                    step_prefix=f"r{t+1}_robust",
                    robust_weights=robust_weights,
                    center_geometry=center_geometry)
                geom_updates += len(recs)
                robust_records.append({"round": t + 1, "steps": recs})
                for k, v in aux.items():
                    aux_weights[f"r{t+1}_{k}"] = v
                if traj is not None:
                    traj.add(f"r{t+1}_fit", apply_affine(obs.source_xy, theta_fit),
                             round=t + 1, geometry_updates=geom_updates,
                             theta=theta_fit.detach().cpu().numpy().tolist())
            else:
                tgt_f, _ = model.geometry.projection_targets(
                    pi_f_new, theta, obs.source_xy, obs.target_xy,
                    obs.target_halfwidth, length_scale=ls)
                if use_coarse:
                    tgt_c, _ = model.geometry.projection_targets(
                        pi_c_new, theta, obs.source_xy, c_xy, c_hw,
                        length_scale=ls)
                    src_stack = torch.cat([obs.source_xy, obs.source_xy], 0)
                    tgt_stack = torch.cat([tgt_f, tgt_c], 0)
                    w_f = cfg["w_fine"] * pi_f_new.sum(1)
                    w_c = cfg["w_coarse"] * pi_c_new.sum(1)
                    theta_fit = model.geometry.fit(src_stack, tgt_stack,
                                                   torch.cat([w_f, w_c], 0),
                                                   prior=theta0)
                else:
                    theta_fit = model.geometry.fit(
                        obs.source_xy, tgt_f,
                        cfg["w_fine"] * pi_f_new.sum(1), prior=theta0)
                geom_updates += 1
                if traj is not None:
                    traj.add(f"r{t+1}_fit", apply_affine(obs.source_xy, theta_fit),
                             round=t + 1, geometry_updates=geom_updates,
                             theta=theta_fit.detach().cpu().numpy().tolist())

            cur = plan_objective(pi_f, pi_c, theta, delta_fixed)
            eta = cfg["eta_init"]
            backtracks = 0
            while True:
                theta_cand = (1 - eta) * theta + eta * theta_fit
                pi_f_cand = (1 - eta) * pi_f + eta * pi_f_new
                pi_c_cand = ((1 - eta) * pi_c + eta * pi_c_new
                             if use_coarse else None)
                cand = plan_objective(pi_f_cand, pi_c_cand, theta_cand,
                                      delta_fixed)
                if cand["E"] <= cur["E"] or backtracks >= cfg["max_backtracks"]:
                    break
                backtracks += 1
                eta *= 0.5
            theta, pi_f = theta_cand, pi_f_cand
            if use_coarse:
                pi_c = pi_c_cand
            c_geo_f = model.geometry.cost(theta, obs.source_xy, obs.target_xy,
                                          obs.target_halfwidth,
                                          length_scale=ls)
            if use_coarse:
                c_geo_c = model.geometry.cost(theta, obs.source_xy, c_xy, c_hw,
                                              length_scale=ls)
            rec = {"round": t + 1, "eta": float(eta),
                   "backtracks": int(backtracks),
                   "accepted": bool(cand["E"] <= cur["E"]),
                   "E_prev": cur["E"]}
            rec |= {k: cand[k] for k in ("E", "E_p3_delta_free", "E_pose",
                                         "dev_fine", "dev_coarse",
                                         "geo_fine", "geo_coarse", "js",
                                         "kl_trust", "reg", "delta_obj")}
            rec |= delta_stats(delta_fixed, eps_ot=model.eps)
            rec["theta"] = theta.detach().cpu().numpy().tolist()
            rounds.append(rec)
            if traj is not None:
                traj.add(f"r{t+1}_accepted", apply_affine(obs.source_xy, theta),
                         round=t + 1, accepted=rec["accepted"],
                         backtracks=backtracks, E=rec["E"],
                         E_pose=rec["E_pose"],
                         theta=rec["theta"])

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    pred_xy_transport = ((pi_f @ obs.target_xy) /
                         pi_f.sum(1, keepdim=True).clamp_min(1e-12))
    audit = {
        "b2_used": bool(use_b2), "b2_calls": int(b2_calls),
        "delta_C_absmax": float(delta_absmax),
        "delta_obj_absmax": float(max(abs(r["delta_obj"]) for r in rounds)),
        "coarse_used": bool(use_coarse), "coarse_ot_calls": int(coarse_ot_calls),
        "molecular_feedback_used": bool(molecular_feedback),
        "feedback_term_absmax": float(feedback_absmax),
        "pose_reference": ("native_initial_pose" if pose_ref_native
                           else ("mnn_init_pose" if pose_ref is not None
                                 else "none")),
        "lambda_anchor": lam_anchor,
        "pose_term_max": float(max(abs(r["E_pose"]) for r in rounds)),
        "robust_weights": bool(robust_weights),
        "huber_min": float(min(min(s["huber_fine_min"] for s in rr["steps"])
                               for rr in robust_records)) if robust_records else None,
        "conf_min": float(min(min(s["conf_fine_mean"] for s in rr["steps"])
                              for rr in robust_records)) if robust_records else None,
        "center_geometry": bool(center_geometry),
        "beta_feedback": beta_feedback, "alpha_b2": alpha_b2,
        "p3_rounds": int(cfg["rounds"]),
        "lam_trust": float(cfg["lam_trust"]),
        "huber_scale": float(huber_scale),
        "ot_calls": int(ot_calls),
    }
    return {
        "pi": pi_f,
        "pi_coarse": pi_c.detach() if use_coarse else None,
        "n_hat": n_hat,
        "n_hat_coarse": n_hat_c, "theta": theta, "ls": ls,
        "rounds": rounds, "ot_calls": ot_calls,
        "geometry_updates": geom_updates,
        "robust_records": robust_records, "aux_weights": aux_weights,
        "walltime": time.time() - t_start, "n_iterations": model.iters,
        "pred_xy_warp": apply_affine(obs.source_xy, theta),
        "pred_xy_transport": pred_xy_transport,
        "delta_C_fixed": delta_fixed_last,
        "coarse_view": f["coarse_view"], "D_fit": D_fit,
        "frozen": f, "audit": audit,
    }
