"""Core differentiable operators (dense single-pair, full-overlap MVP).

Units contract (see AggReg_implementation_plan.md):
  a_i = 1/N                source cell transport mass
  Pi_ij                    OT plan, rows sum to a
  P_ij = N * Pi_ij         cell assignment probability (rows sum to 1)
  n_hat_j                  predicted physical cell count
  b_hat_j = n_hat_j / N    OT target reference mass
  n_from_plan_j = N * Pi.sum(0)
"""
import math

import torch


def semi_uot(cost, n_hat, epsilon=0.05, tau_b=1.0, iterations=80):
    """Log-domain Semi UOT: hard source rows (1/N), soft target columns.

    min <C,Pi> + eps*sum Pi(log Pi-1) + tau_b * KL(Pi^T 1 || b_hat)
    with non-normalized generalized KL. Returns (Pi, logPi).
    """
    if cost.ndim != 2 or n_hat.shape != (cost.shape[1],):
        raise ValueError("Expected cost[N,M] and n_hat[M]")
    if epsilon <= 0 or tau_b <= 0 or iterations < 1:
        raise ValueError("epsilon, tau_b and iterations must be positive")
    dtype = torch.float64 if cost.dtype == torch.float64 else torch.float32
    c = cost.to(dtype=dtype)
    n = c.shape[0]
    loga = c.new_full((n,), -math.log(n))
    logb = (n_hat.to(device=c.device, dtype=dtype).clamp_min(1e-8) / n).log()
    logk = -c / epsilon
    logv = c.new_zeros(c.shape[1])
    rho = tau_b / (tau_b + epsilon)
    for _ in range(iterations):
        logu = loga - torch.logsumexp(logk + logv[None, :], dim=1)
        logv = rho * (logb - torch.logsumexp(logk + logu[:, None], dim=0))
    # Finish with the HARD source marginal; never renormalize the plan.
    logu = loga - torch.logsumexp(logk + logv[None, :], dim=1)
    logpi = logk + logu[:, None] + logv[None, :]
    return logpi.exp(), logpi


def plan_from_assignment(spot_of_cell, n_cells, n_spots, dtype=torch.float64):
    """Ground-truth plan: P_gt one-hot, Pi_gt = P_gt / N (unit check helper)."""
    n = int(n_cells)
    idx = torch.as_tensor(spot_of_cell, dtype=torch.long)
    if idx.min() < 0 or idx.max() >= n_spots:
        raise ValueError("spot_of_cell out of range")
    p = torch.zeros((n, int(n_spots)), dtype=dtype)
    p[torch.arange(n), idx] = 1.0
    return p / n


def merge_plan(plan, parent, n_coarse):
    """P_f R without constructing dense R."""
    parent = parent.to(device=plan.device, dtype=torch.long)
    out = plan.new_zeros(plan.shape[0], n_coarse)
    return out.index_add(1, parent, plan)


def merge_spot_values(fine_values, parent, n_coarse):
    """R^T @ values for [M_f] or [M_f, ...] values."""
    parent = parent.to(device=fine_values.device, dtype=torch.long)
    out = fine_values.new_zeros((n_coarse,) + fine_values.shape[1:])
    return out.index_add(0, parent, fine_values)


def count_observation(pi, source_counts, target_counts, eta=None, beta=None, h=None):
    """Raw-count reconstruction: expected counts, normalized Poisson deviance, dL/dPi.

    lambda_jg = eta_j (P^T mu)_{jg} + beta_j h_g with P = N*Pi.
    The returned gradient includes the N factor. MVP: eta=1, beta=0.
    """
    n, m = pi.shape
    x = source_counts.to(device=pi.device, dtype=pi.dtype)
    y = target_counts.to(device=pi.device, dtype=pi.dtype)
    if x.ndim != 2 or x.shape[0] != n or y.shape != (m, x.shape[1]):
        raise ValueError("Counts and plan shapes disagree")
    if eta is None:
        eta = pi.new_ones(m)
    if beta is None:
        beta = pi.new_zeros(m)
    if h is None:
        h = x.sum(dim=0)
        h = h / h.sum().clamp_min(1e-12)
    eta, beta, h = (z.to(device=pi.device, dtype=pi.dtype) for z in (eta, beta, h))
    expected = eta[:, None] * ((n * pi).T @ x) + beta[:, None] * h[None, :]
    expected = expected.clamp_min(1e-8)
    z = y.sum().clamp_min(1.0)
    ylog = torch.where(
        y > 0,
        y * (y.clamp_min(1e-12).log() - expected.log()),
        torch.zeros_like(y),
    )
    deviance = (expected - y + ylog).sum() / z
    residual = eta[:, None] * (1.0 - y / expected) / z
    gradient_pi = n * (x @ residual.T)
    return expected, deviance, gradient_pi


def normalize_aggregation_gradient(gradient, first_order=True, clip=5.0):
    """Detached RMS normalization to [-clip, clip]; scale only, not the loss."""
    g = gradient.detach() if first_order else gradient
    scale = g.square().mean().sqrt().detach().clamp_min(1e-8)
    return (g / scale).clamp(-clip, clip)


def box_geometry(warped_xy, spot_xy, half_width, pi, length_scale=1.0, chunk=256):
    """Point-to-observed-rectangle cost and Pi-weighted projection targets.

    half_width[M,2] must come from observable grid/platform geometry.
    Points already inside their region are left in place by the projection.
    """
    if half_width.shape != spot_xy.shape or spot_xy.shape[1] != 2:
        raise ValueError("Expected spot_xy and half_width with shape [M,2]")
    lo, hi = spot_xy - half_width, spot_xy + half_width
    targets, costs = [], []
    for start in range(0, len(warped_xy), chunk):
        stop = min(start + chunk, len(warped_xy))
        x = warped_xy[start:stop, None, :]
        projection = torch.minimum(torch.maximum(x, lo[None]), hi[None])
        cost = (x - projection).square().sum(dim=-1) / (length_scale ** 2)
        weight = pi[start:stop]
        target = (weight[:, :, None] * projection).sum(dim=1)
        target = target / weight.sum(dim=1, keepdim=True).clamp_min(1e-12)
        targets.append(target)
        costs.append(cost)
    return torch.cat(targets), torch.cat(costs)


def weighted_affine(source_xy, target_xy, weight, ridge=1e-5, prior=None):
    """Weighted affine least squares with optional prior; float64 solve, autograd-safe."""
    dtype = source_xy.dtype
    x, y, w = (z.to(torch.float64) for z in (source_xy, target_xy, weight))
    design = torch.cat([torch.ones_like(x[:, :1]), x], dim=1)
    penalty = torch.diag(x.new_tensor([0.0, ridge, ridge]))
    if prior is None:
        prior = x.new_tensor([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    else:
        prior = prior.to(device=x.device, dtype=x.dtype)
    lhs = design.T @ (w[:, None] * design) + penalty
    rhs = design.T @ (w[:, None] * y) + penalty @ prior
    return torch.linalg.solve(lhs, rhs).to(dtype)


def apply_affine(source_xy, theta):
    return torch.cat([torch.ones_like(source_xy[:, :1]), source_xy], dim=1) @ theta
