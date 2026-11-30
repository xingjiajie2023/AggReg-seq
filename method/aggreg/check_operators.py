"""P0 acceptance checks: units, identities, independent numerics, no-truth inference.

Run: python -m aggreg.check_operators --slice <h5ad> [--full-data]
Exits nonzero on any failure. Prints a JSON summary.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import scipy
import torch

from aggreg.data.aggsweep_adapter import read_raw_slice
from aggreg.data.contracts import Observation, Supervision, ids_hash
from aggreg.data.feature_pca import fit_feature_extractor, transform_features
from aggreg.data.nested_builder import base_pitch, build_nested_pair
from aggreg.data.split_registry import assert_disjoint, spatial_split
from aggreg.ops import (apply_affine, box_geometry, count_observation,
                        merge_plan, merge_spot_values, normalize_aggregation_gradient,
                        plan_from_assignment, semi_uot, weighted_affine)

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def check_semi_uot_objective():
    """Torch float64 plan vs generic optimizer on row logits (independent check)."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp as lse_np, softmax

    cost = np.array([[0.1, 1.3], [0.8, 0.3], [0.4, 0.6]])
    b = np.array([0.18, 0.72])          # deliberately not summing to 1
    eps, tau, iters = 0.2, 0.7, 2000
    pi_t, _ = semi_uot(torch.tensor(cost, dtype=torch.float64),
                       torch.tensor(b * 12.0, dtype=torch.float64),
                       epsilon=eps, tau_b=tau, iterations=iters)
    plan = pi_t.numpy()
    n = cost.shape[0]

    def objective(p):
        q = p.sum(0)
        ent = np.sum(p * (np.log(np.maximum(p, 1e-300)) - 1))
        kl = np.sum(q * np.log(q) - q * np.log(b) - q + b)
        return float((p * cost).sum() + eps * ent + tau * kl)

    def unpack(z):
        return softmax(np.column_stack([z, np.zeros(n)]), axis=1) / n

    res = minimize(lambda z: objective(unpack(z)), np.zeros(n),
                   method="BFGS", options={"gtol": 1e-9})
    gap = abs(objective(plan) - res.fun)
    row_err = float(np.abs(plan.sum(1) - 1 / n).max())
    assert gap < 1e-8, f"semi_uot objective gap {gap}"
    assert row_err < 1e-10, f"row mass error {row_err}"
    return {"semi_uot_objective_gap": gap, "semi_uot_row_mass_error": row_err}


def check_units_and_marginals():
    """Pi/P/n_from_plan units; target marginals are SOFT (record residuals)."""
    torch.manual_seed(0)
    n, m = 12, 5
    cost = torch.rand(n, m, dtype=torch.float64)
    n_hat = torch.tensor([1.0, 3.0, 2.0, 0.5, 1.5], dtype=torch.float64)  # cells
    pi, logpi = semi_uot(cost, n_hat, epsilon=0.05, tau_b=1.0, iterations=300)
    P = n * pi
    n_from_plan = n * pi.sum(0)
    row_err = float((pi.sum(1) - 1 / n).abs().max())
    col_rel = float((n_from_plan / n_hat.clamp_min(1e-8) - 1).abs().max())
    assert row_err < 1e-10, row_err
    # soft column constraint: residual must be finite; record magnitude
    assert np.isfinite(col_rel)
    assert float((P.sum(1) - 1).abs().max()) < 1e-8
    return {"pi_row_err": row_err, "soft_col_rel_residual_max": col_rel,
            "p_row_sum_err": float((P.sum(1) - 1).abs().max())}


def check_truth_plan_reconstruction(obs, sup):
    """True assignment plan reconstructs clean aggregated counts exactly; N factor."""
    X = torch.tensor(np.asarray(obs["source_counts"].todense()), dtype=torch.float64)
    Yf = torch.tensor(np.asarray(obs["fine_counts"].todense()), dtype=torch.float64)
    Yc = torch.tensor(np.asarray(obs["coarse_counts"].todense()), dtype=torch.float64)
    n = X.shape[0]
    soc = torch.tensor(sup["spot_of_cell_fine"], dtype=torch.long)
    parent = torch.tensor(obs["parent"], dtype=torch.long)
    m_f = Yf.shape[0]
    m_c = Yc.shape[0]

    p_f = plan_from_assignment(soc, n, m_f)          # Pi_gt = P_gt/N
    rec_f = (n * p_f).T @ X
    assert torch.equal(rec_f, Yf), "P_gt^T X != Y_fine"
    # plan merge identity: Pi_f merged == Pi_c built from merged one-hot
    p_c_direct = plan_from_assignment(parent[soc], n, m_c)
    p_c_merged = merge_plan(p_f, parent, m_c)
    assert torch.allclose(p_c_direct, p_c_merged, atol=1e-12)
    rec_c = (n * p_c_merged).T @ X
    assert torch.equal(rec_c, Yc), "merged P^T X != Y_coarse"
    # capacity units: n_from_plan == true per-spot cell counts
    n_true_f = torch.bincount(soc, minlength=m_f).double()
    n_from_plan = n * p_f.sum(0)
    assert torch.allclose(n_from_plan, n_true_f, atol=1e-9)
    n_c = merge_spot_values(n_true_f, parent, m_c)
    assert torch.equal(n_c, torch.bincount(parent[soc], minlength=m_c).double())
    return {"truth_plan_reconstruction": "exact", "n_factor_ok": True,
            "n_fine_spots": m_f, "n_coarse_spots": m_c}


def check_poisson_gradient():
    """Analytic dL/dPi vs autograd AND central finite differences."""
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    n, m, g = 6, 4, 7
    pi0 = torch.tensor(rng.uniform(0.01, 0.1, (n, m)), dtype=torch.float64,
                       requires_grad=True)
    x = torch.tensor(rng.integers(1, 8, (n, g)).astype(float), dtype=torch.float64)
    y = torch.tensor(rng.integers(1, 20, (m, g)).astype(float), dtype=torch.float64)
    eta = torch.tensor(rng.uniform(0.7, 1.3, m), dtype=torch.float64)
    beta = torch.tensor(rng.uniform(1, 3, m), dtype=torch.float64)
    h = torch.tensor(rng.uniform(0.1, 1, g), dtype=torch.float64)
    h = h / h.sum()

    _, dev, grad_analytic = count_observation(pi0, x, y, eta, beta, h)
    dev.backward()
    grad_auto = pi0.grad.clone()
    err_auto = float((grad_analytic - grad_auto).norm() / grad_auto.norm())
    assert err_auto < 1e-12, err_auto

    delta = 1e-6
    numeric = torch.empty_like(pi0)
    with torch.no_grad():
        for i in range(n):
            for j in range(m):
                pp, pm = pi0.detach().clone(), pi0.detach().clone()
                pp[i, j] += delta
                pm[i, j] -= delta
                lp = count_observation(pp, x, y, eta, beta, h)[1]
                lm = count_observation(pm, x, y, eta, beta, h)[1]
                numeric[i, j] = (lp - lm) / (2 * delta)
    err_fd = float((grad_analytic - numeric).norm() / numeric.norm())
    assert err_fd < 1e-7, err_fd
    return {"poisson_grad_vs_autograd_relerr": err_auto,
            "poisson_grad_vs_finite_diff_relerr": err_fd}


def check_region_projection_identity():
    """Points already inside their true region stay fixed under projection+fit."""
    torch.manual_seed(2)
    rng = np.random.default_rng(2)
    labels = np.repeat(np.arange(4), 9)
    centers = torch.tensor([[0., 0.], [2., 0.], [0., 2.], [2., 2.]])
    source = centers[torch.tensor(labels)] + \
        torch.tensor(rng.uniform(-0.45, 0.45, (36, 2)), dtype=torch.float64)
    assigned = centers[torch.tensor(labels)]
    proj = torch.minimum(torch.maximum(source, assigned - 0.5), assigned + 0.5)
    theta = weighted_affine(source, proj, torch.ones(36, dtype=torch.float64))
    pred = apply_affine(source, theta)
    err = float((pred - source).abs().max())
    assert err < 1e-10, err
    return {"region_projection_identity_max_err": err}


def check_gradcheck():
    """float64 gradcheck on small semi_uot + box_geometry + weighted_affine."""
    torch.manual_seed(3)
    cost = (torch.rand(6, 4, dtype=torch.float64) * 0.5).requires_grad_(True)
    n_hat = (torch.rand(4, dtype=torch.float64) + 0.5).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda c, b: semi_uot(c, b, epsilon=0.05, tau_b=1.0, iterations=5)[0],
        (cost, n_hat))
    spot_xy = torch.rand(4, 2, dtype=torch.float64).requires_grad_(True)
    hw = torch.full((4, 2), 0.5, dtype=torch.float64)
    pi = torch.softmax(torch.rand(6, 4, dtype=torch.float64), 1) / 6
    warped = torch.rand(6, 2, dtype=torch.float64).requires_grad_(True)

    def geo(w, s):
        t, c = box_geometry(w, s, hw, pi, length_scale=1.0)
        return t, c

    assert torch.autograd.gradcheck(geo, (warped, spot_xy))
    src = torch.rand(8, 2, dtype=torch.float64).requires_grad_(True)
    tgt = torch.rand(8, 2, dtype=torch.float64).requires_grad_(True)
    w = torch.rand(8, dtype=torch.float64).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda s, t, ww: weighted_affine(s, t, ww, ridge=1e-6), (src, tgt, w))
    return {"gradcheck": "pass (semi_uot, box_geometry, weighted_affine)"}


def check_no_truth_inference(obs_extractor_params=None):
    """Forward smoke test consuming ONLY an Observation; audit rejects truth."""
    torch.manual_seed(4)
    rng = np.random.default_rng(4)
    n, m, g, d = 48, 9, 12, 16
    obs = Observation(
        source_xy=torch.tensor(rng.uniform(0, 10, (n, 2))),
        target_xy=torch.tensor(rng.uniform(0, 10, (m, 2))),
        source_counts=torch.tensor(rng.integers(0, 20, (n, g)).astype(float)),
        target_counts=torch.tensor(rng.integers(0, 60, (m, g)).astype(float)),
        source_features=torch.randn(n, d), target_features=torch.randn(m, d),
        target_halfwidth=torch.full((m, 2), 0.5),
        gene_ids=[f"gene{i}" for i in range(g)],
        observation_relation="shared_cells_sum",
        source_ids=[f"c{i}" for i in range(n)], target_ids=[f"s{i}" for i in range(m)],
    )
    # MVP main dtype is float32; coordinates, counts, features aligned.
    for k in ("source_xy", "target_xy", "source_counts", "target_counts",
              "source_features", "target_features", "target_halfwidth"):
        setattr(obs, k, getattr(obs, k).float())
    obs.audit_for_prediction()
    sup = Supervision(cell_to_spot=torch.tensor(rng.integers(0, m, n)))
    # supervision object exists but is NOT passed below
    c_feat = torch.nn.functional.normalize(
        obs.source_features @ obs.target_features.T, dim=1) * -1.0
    lib = obs.source_counts.sum(1).mean()
    n_hat = obs.target_counts.sum(1) / lib.clamp_min(1e-9)  # mass-blind libsize proxy
    pi, _ = semi_uot(c_feat, n_hat, epsilon=0.05, tau_b=1.0, iterations=30)
    _, dev, gpi = count_observation(pi, obs.source_counts, obs.target_counts)
    g_agg = normalize_aggregation_gradient(gpi, first_order=True)
    cost2 = c_feat + 0.5 * g_agg
    pi2, _ = semi_uot(cost2, n_hat, epsilon=0.05, tau_b=1.0, iterations=30)
    tgt, cgeo = box_geometry(pi2 @ obs.target_xy, obs.target_xy,
                             obs.target_halfwidth, pi2)
    theta = weighted_affine(obs.source_xy, tgt, pi2.sum(1))
    warped = apply_affine(obs.source_xy, theta)
    assert warped.shape == (n, 2) and torch.isfinite(warped).all()
    assert torch.isfinite(dev) and float(dev) >= 0
    # audit must REJECT truth fields on observation
    bad = Observation(**{**obs.__dict__, "n_cells_b": n_hat})
    try:
        bad.audit_for_prediction()
        raise AssertionError("audit failed to reject truth field")
    except AssertionError as e:
        assert "Truth field" in str(e)
    return {"no_truth_inference": "pass", "deviance_round1": round(float(dev), 6),
            "plan_row_err": float((pi2.sum(1) - 1 / n).abs().max())}


def check_nested_identity_full_data(slice_path: str):
    """End-to-end on real slice: split -> nested pair -> identity checks."""
    cells = read_raw_slice(slice_path, "celltype_mapped_refined")
    cells["pitch"] = base_pitch(cells["xy"])
    cells["diag"] = float(np.linalg.norm(cells["xy"].max(0) - cells["xy"].min(0)))
    splits, registry = spatial_split(cells["xy"], buffer=8 * cells["pitch"])
    assert_disjoint(splits)
    rng = np.random.default_rng(0)
    from scipy.spatial import cKDTree
    idx = splits["train"]
    anchor = int(rng.choice(idx))
    d, _ = cKDTree(cells["xy"][idx]).query(cells["xy"][anchor], k=512)
    block = np.sort(np.asarray(idx)[np.argsort(np.atleast_1d(d))[:512]])
    pair = build_nested_pair(cells, block, f_fine=2, f_coarse=4, sim_seed=42)
    obs = {"source_counts": pair["source_counts"], "fine_counts": pair["fine_counts"],
           "coarse_counts": pair["coarse_counts"], "parent": pair["parent"]}
    sup = {"spot_of_cell_fine": pair["spot_of_cell_fine"]}
    res = check_truth_plan_reconstruction(obs, sup)
    res["split_sizes"] = registry["sizes"]
    res["split_dropped"] = registry["dropped_cells"]
    res["cells_per_spot_fine_cv"] = round(pair["meta"]["cells_per_spot_fine"]["cv"], 3)
    res["cells_per_spot_coarse_cv"] = round(pair["meta"]["cells_per_spot_coarse"]["cv"], 3)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slice", required=True)
    ap.add_argument("--full-data", action="store_true")
    args = ap.parse_args()
    out = {"torch": torch.__version__, "cuda": torch.cuda.is_available(),
           "numpy": np.__version__, "scipy": scipy.__version__, "device": DEV}
    out |= check_semi_uot_objective()
    out |= check_units_and_marginals()
    out |= check_poisson_gradient()
    out |= check_region_projection_identity()
    out |= check_gradcheck()
    out |= check_no_truth_inference()
    if args.full_data:
        out["real_data"] = check_nested_identity_full_data(args.slice)
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
