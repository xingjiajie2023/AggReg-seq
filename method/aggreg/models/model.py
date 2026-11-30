"""AggReg model: capacity + unfolded semi-UOT rounds + affine geometry.

Ablation switches:
  use_reconstruction_loss  (A1+): terminal aggregation deviance in the loss
  use_feedback             (A2+): aggregation residual enters next-round cost
  (A0 = neither). Nested-consistency losses are handled in train.py (A3).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..ops import apply_affine
from .capacity_head import CapacityHead
from .feature_adapter import FeatureAdapter
from .geometry import AffineGeometry
from .transport import feedback_gradient, observation_model, run_semi_uot


class AggRegModel(nn.Module):
    def __init__(self, frozen_dim=256, adapter_hidden=128, matching_dim=64,
                 refinement_rounds=3, epsilon=0.05, tau_target=1.0,
                 train_iterations=80, use_feedback=True, comp_stats=8,
                 ridge=1e-5):
        super().__init__()
        self.adapter = FeatureAdapter(frozen_dim, adapter_hidden, matching_dim)
        self.capacity = CapacityHead(matching_dim, comp_stats=comp_stats)
        self.geometry = AffineGeometry(ridge=ridge)
        self.n_rounds = refinement_rounds
        self.eps, self.tau, self.iters = epsilon, tau_target, train_iterations
        self.use_feedback = use_feedback
        self.alpha_raw = nn.Parameter(torch.full((refinement_rounds,),
                                                 math.log(math.expm1(0.1))))
        self.scale = 1.0 / math.sqrt(matching_dim)

    def feature_cost(self, za, zb):
        return -(za @ zb.T) * self.scale

    def forward(self, obs, n_rounds=None):
        """obs: contracts.Observation (tensors on device). Returns prediction dict."""
        n_rounds = n_rounds or self.n_rounds
        za = self.adapter(obs.source_features)
        zb = self.adapter(obs.target_features)
        n_hat = self.capacity(zb, obs.target_counts, obs.source_counts)
        c_feat = self.feature_cost(za, zb)
        n = obs.source_counts.shape[0]

        # Geometry length scale = observable spot edge, so C_geo = d^2 / ell^2
        # is O(1) and comparable to c_feat (plan spec; unnormalized pixel^2
        # costs overwhelm the feature cost by orders of magnitude).
        # Fixed task scale D = bbox diagonal of the observable source block
        # (plan spec: geometry errors divided by the SAME fixed D as metrics).
        # Tile-edge scaling made far-pair costs ~1e3 and NLL explode.
        span = obs.source_xy.max(dim=0).values - obs.source_xy.min(dim=0).values
        ls = float(span.norm().detach())

        # mass-blind shared initialization: uniform plan row masses = 1/N
        pi0 = torch.full_like(c_feat, 1.0 / (n * c_feat.shape[1]))
        theta = self.geometry.fit(obs.source_xy, pi0 @ obs.target_xy, pi0.sum(1))
        c_geo = self.geometry.cost(theta, obs.source_xy, obs.target_xy,
                                   obs.target_halfwidth, length_scale=ls)
        g_agg = torch.zeros_like(c_feat)
        pi = logpi = None
        deviance = lam = raw_grad = None
        rounds = []
        for t in range(n_rounds):
            cost = c_feat + c_geo + (F.softplus(self.alpha_raw[t]) * g_agg
                                     if (self.use_feedback and t > 0) else 0.0)
            pi, logpi = run_semi_uot(cost, n_hat, self.eps, self.tau, self.iters)
            lam, deviance, raw_grad = observation_model(
                pi, obs.source_counts, obs.target_counts)
            if self.use_feedback and t < n_rounds - 1:
                g_agg = feedback_gradient(raw_grad, first_order=True)
            targets, _ = self.geometry.projection_targets(pi, theta, obs.source_xy,
                                                          obs.target_xy,
                                                          obs.target_halfwidth,
                                                          length_scale=ls)
            theta = self.geometry.fit(obs.source_xy, targets, pi.sum(1))
            c_geo = self.geometry.cost(theta, obs.source_xy, obs.target_xy,
                                       obs.target_halfwidth, length_scale=ls)
            rounds.append({"deviance": float(deviance.detach()),
                           "plan_row_err": float((pi.sum(1) - 1 / n).abs().max())})

        pred_xy_warp = apply_affine(obs.source_xy, theta)
        row_p = pi.sum(1, keepdim=True).clamp_min(1e-12)
        pred_xy_transport = (pi @ obs.target_xy) / row_p
        return {
            "pi": pi, "logpi": logpi, "n_hat": n_hat,
            "n_from_plan": n * pi.sum(0),
            "pred_xy_warp": pred_xy_warp, "pred_xy_transport": pred_xy_transport,
            "expected_counts": lam, "deviance": deviance,
            "theta": theta, "rounds": rounds,
        }
