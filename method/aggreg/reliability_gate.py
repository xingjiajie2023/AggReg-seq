"""P4 reliability gate: learned local coarse weight + step size.

The gate does NOT output per-cell coordinates. It builds the target and weight
for the SAME analytic shared geometry fit used by P3 (weighted affine here),
so the geometry layer is unchanged and the fixed-gate limit reproduces P3.

Everything consumed here is observable at inference time: projection targets of
the two views, plan row masses, plan entropies, aggregation feedback gradient,
the stage index and the observable spot scale. No truth, no capacity error,
no nTRE.
"""
from __future__ import annotations

import math

import torch
from torch import nn

STATE_SCHEMA = (
    "residual_fine_x", "residual_fine_y",
    "residual_coarse_x", "residual_coarse_y",
    "residual_cos",
    "log_row_mass_ratio",
    "eff_cols_fine_frac",
    "eff_cols_coarse_frac",
    "agg_grad_norm",
    "stage_frac",
    "spot_scale",
)
STATE_DIM = len(STATE_SCHEMA)


class ReliabilityGatedUpdate(nn.Module):
    """Reference implementation of the P4 gate (ported from the spec).

    coarse_weight = coarse_max * sigmoid(f_g + log(c0/(cmax-c0)))  -> c0 at init
    step_size     = step_max  * sigmoid(f_eta)                      -> step_max/2
    Last layer zero-initialised, so both heads start at their nominal values.
    """

    def __init__(self, state_dim=STATE_DIM, hidden_dim=64,
                 coarse_init=0.1, coarse_max=0.3, step_max=2.0):
        super().__init__()
        if not 0 < coarse_init < coarse_max:
            raise ValueError("Require 0 < coarse_init < coarse_max")
        if step_max <= 0:
            raise ValueError("step_max must be positive")
        self.state_dim = state_dim
        self.coarse_max = float(coarse_max)
        self.step_max = float(step_max)
        self.body = nn.Sequential(
            nn.Linear(state_dim, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim), nn.SiLU(),
        )
        self.head = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.register_buffer(
            "coarse_bias",
            torch.tensor(math.log(coarse_init / (coarse_max - coarse_init))),
        )

    def forward(self, features, warped_xy, target_fine, target_coarse,
                row_mass_fine, row_mass_coarse, coarse_available=None):
        if features.ndim != 2 or features.shape[1] != self.state_dim:
            raise ValueError("Unexpected state feature schema")
        n = features.shape[0]
        for name, t in (("warped_xy", warped_xy), ("target_fine", target_fine),
                        ("target_coarse", target_coarse)):
            if t.shape != (n, 2):
                raise ValueError(f"{name} must be [N,2]")
        if row_mass_fine.numel() != n or row_mass_coarse.numel() != n:
            raise ValueError("Plan row masses must contain N entries")
        dtype, dev = warped_xy.dtype, warped_xy.device
        raw = self.head(self.body(features))
        g = self.coarse_max * torch.sigmoid(raw[:, 0] + self.coarse_bias)
        eta = self.step_max * torch.sigmoid(raw[:, 1])
        g = g.to(dtype=dtype)
        eta = eta.to(dtype=dtype)
        if coarse_available is not None:
            g = g * coarse_available.reshape(n).to(device=dev, dtype=dtype)
        mf = row_mass_fine.reshape(n).to(device=dev, dtype=dtype).clamp_min(0)
        mc = row_mass_coarse.reshape(n).to(device=dev, dtype=dtype).clamp_min(0)
        gmc = g * mc
        w = mf + gmc
        mixed = (mf[:, None] * (target_fine - warped_xy)
                 + gmc[:, None] * (target_coarse - warped_xy)) \
            / w[:, None].clamp_min(1e-12)
        z = warped_xy + eta[:, None] * mixed
        return {"proposed_target": z, "fit_weight": w,
                "coarse_weight": g, "step_size": eta}


class FixedGate(nn.Module):
    """Fixed-gate control: constant coarse weight / step size, no parameters.

    At (g=w_coarse, eta=1) the produced target and weight are algebraically
    identical to P3's stacked two-view weighted affine fit, so this class is
    the equivalence harness as well as the "fixed gate" ablation arm.
    """

    def __init__(self, coarse_weight=0.1, step_size=1.0, state_dim=STATE_DIM):
        super().__init__()
        self.state_dim = state_dim
        self.coarse_weight = float(coarse_weight)
        self.step_size = float(step_size)

    def forward(self, features, warped_xy, target_fine, target_coarse,
                row_mass_fine, row_mass_coarse, coarse_available=None):
        n = warped_xy.shape[0]
        dtype, dev = warped_xy.dtype, warped_xy.device
        g = torch.full((n,), self.coarse_weight, dtype=dtype, device=dev)
        eta = torch.full((n,), self.step_size, dtype=dtype, device=dev)
        if coarse_available is not None:
            g = g * coarse_available.reshape(n).to(dtype=dtype)
        mf = row_mass_fine.reshape(n).to(dtype=dtype).clamp_min(0)
        mc = row_mass_coarse.reshape(n).to(dtype=dtype).clamp_min(0)
        gmc = g * mc
        w = mf + gmc
        mixed = (mf[:, None] * (target_fine - warped_xy)
                 + gmc[:, None] * (target_coarse - warped_xy)) \
            / w[:, None].clamp_min(1e-12)
        z = warped_xy + eta[:, None] * mixed
        return {"proposed_target": z, "fit_weight": w,
                "coarse_weight": g, "step_size": eta}
