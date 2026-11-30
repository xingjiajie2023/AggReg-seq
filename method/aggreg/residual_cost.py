"""P5: aggregation-residual-driven correspondence cost correction.

Only the NEW cost network lives here. A0 (encoder / matcher / capacity head /
geometry) stays frozen; the P3 loop itself is NOT modified -- the P5 solver
lives in ``p5_inference.py`` and inserts ``delta_C`` immediately before the
existing fine-view OT calls.

Units follow ``aggreg/ops.py``: Pi has rows summing to 1/N, P = N*Pi. The
aggregation residual is built from the SAME forward model as
``count_observation`` (eta=1, beta=0, raw integer counts), so no second,
inconsistent reconstruction formula is introduced.

Every state input is observable at inference time: frozen adapted source/target
features, the plan-weighted feature mean of each spot, the projected
aggregation residual, the frozen predicted capacity, and the distance from the
warped cell to the observed spot rectangle divided by the spot scale. Truth
positions, true members and true cell counts never enter this module.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from aggreg.ops import apply_affine, count_observation

# explicit, versioned state schema (saved in every P5 checkpoint)
STATE_SCHEMA = {
    "h_i": 64,             # frozen adapted source features
    "h_j": 64,             # frozen adapted target (fine spot) features
    "h_bar": 64,           # plan-weighted mean of h_i per spot
    "residual_proj": 16,   # Linear(G,16) of clipped Poisson-scaled residual
    "log_capacity": 1,     # log(n_hat_j + 1e-3)
    "box_distance": 1,     # distance to observed spot rectangle / spot scale
}
EDGE_STATE_DIM = sum(STATE_SCHEMA.values())          # 210
SPOT_STATE_DIM = 64 + 64 + 16 + 1 + 1               # 146 (h_i and per-cell d excluded)
MODES = ("none", "bias", "edge_zerores", "edge")


class ResidualCostHead(nn.Module):
    """Small shared network; one set of parameters for all tasks.

    head_mode
      none          delta_C = 0                         (B0, P3 reproduction)
      bias          spot-only state -> per-column b_j  (B1)
      edge_zerores  full edge state, residual zeroed  (B2)
      edge          full edge state                    (B3)

    All output layers are zero-initialised, hence delta_C = 0 at step 0 and
    the P5 solver collapses back to P3 bit-for-bit. alpha is fixed at 1.0 so
    it is not simultaneously zero with the last layer.
    """

    def __init__(self, g_dim=351, h_dim=64, residual_dim=16, hidden=64,
                 head_mode="edge", alpha=1.0, eps_ot=0.05, residual_clip=5.0):
        super().__init__()
        if head_mode not in MODES:
            raise ValueError(f"unknown head_mode {head_mode!r}; expected one of {MODES}")
        if g_dim < 1 or h_dim < 1 or hidden < 1:
            raise ValueError("invalid dimensions")
        self.head_mode = str(head_mode)
        self.g_dim = int(g_dim)
        self.h_dim = int(h_dim)
        self.residual_dim = int(residual_dim)
        self.hidden = int(hidden)
        self.alpha = float(alpha)
        self.eps_ot = float(eps_ot)
        self.residual_clip = float(residual_clip)
        self.state_schema = dict(STATE_SCHEMA)
        self.edge_state_dim = EDGE_STATE_DIM
        self.spot_state_dim = SPOT_STATE_DIM

        # residual G -> 16 (kept in every mode so B2/B3 have identical params)
        self.residual_proj = nn.Linear(g_dim, residual_dim)
        nn.init.xavier_uniform_(self.residual_proj.weight)
        nn.init.zeros_(self.residual_proj.bias)

        self.edge_mlp = nn.Sequential(
            nn.Linear(EDGE_STATE_DIM, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1))
        self.spot_mlp = nn.Sequential(
            nn.Linear(SPOT_STATE_DIM, hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
            nn.Linear(hidden, 1))
        for mlp in (self.edge_mlp, self.spot_mlp):
            nn.init.zeros_(mlp[-1].weight)
            nn.init.zeros_(mlp[-1].bias)

    @property
    def trainable_parameter_count(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward(self, state):
        """state -> delta_C [N,M] (same units as the OT cost)."""
        n, m = state["d"].shape
        dev = state["d"].device
        if self.head_mode == "none":
            return torch.zeros((n, m), device=dev, dtype=state["d"].dtype)

        e = state["e"].clamp(-self.residual_clip, self.residual_clip)
        e_proj = self.residual_proj(e)                       # [M,16]
        if self.head_mode == "edge_zerores":
            e_proj = torch.zeros_like(e_proj)                # B2: exact same params
        hi, hj, hbar = state["h_i"], state["h_j"], state["h_bar"]
        logcap, d = state["logcap"], state["d"]

        if self.head_mode in ("edge", "edge_zerores"):
            x = torch.cat([
                hi[:, None, :].expand(n, m, -1),
                hj[None, :, :].expand(n, m, -1),
                hbar[None, :, :].expand(n, m, -1),
                e_proj[None, :, :].expand(n, m, -1),
                logcap[None, :, :].expand(n, m, -1),
                d[:, :, None],
            ], dim=-1)
            if x.shape[-1] != self.edge_state_dim:
                raise ValueError("edge state schema mismatch")
            raw = self.edge_mlp(x).squeeze(-1)               # [N,M]
        else:  # bias: spot-level only, broadcast to a column bias
            spot = torch.cat([
                hj, hbar, e_proj, logcap,
                d.mean(dim=0, keepdim=True).T,
            ], dim=-1)
            if spot.shape[-1] != self.spot_state_dim:
                raise ValueError("spot state schema mismatch")
            raw = self.spot_mlp(spot).squeeze(-1)[None, :].expand(n, m)
        return self.alpha * self.eps_ot * torch.tanh(raw)


def build_edge_state(model, obs, pi, theta, n_hat, za, zb, residual_clip=5.0,
                     center_geometry=False):
    """Observation-only edge state. Everything here is detached (no truth).

    ``pi`` is the current plan (detached); ``theta`` the current transform
    (detached); ``za``/``zb`` are the frozen adapted features (no grad);
    ``n_hat`` is the frozen capacity prediction (no grad).

    ``center_geometry=True`` replaces the observed-rectangle distance by the
    distance to the spot CENTRE (A8 arm). The spot scale normalisation is
    unchanged, so the state keeps its dimensions and its scale convention.
    """
    with torch.no_grad():
        x = obs.source_counts
        y = obs.target_counts
        pi_d = pi.detach()
        p_cond = pi_d * pi_d.shape[0]                       # P = N*Pi
        col_mass = p_cond.sum(0, keepdim=True).T.clamp_min(1e-12)
        h_bar = (p_cond.T @ za) / col_mass                  # [M,64]
        # SAME forward model as count_observation (eta=1, beta=0), no second formula
        y_hat = count_observation(pi_d, x, y)[0]            # [M,G]
        e = (y - y_hat) / (y_hat + 1.0).sqrt()
        e = e.clamp(-residual_clip, residual_clip)
        logcap = torch.log(n_hat.detach().clamp_min(0.0) + 1e-3)[:, None]
        warped = apply_affine(obs.source_xy, theta.detach())
        if center_geometry:
            proj = obs.target_xy[None].expand(warped.shape[0], -1, -1)
        else:
            lo = obs.target_xy - obs.target_halfwidth
            hi_ = obs.target_xy + obs.target_halfwidth
            proj = torch.minimum(torch.maximum(warped[:, None, :], lo[None]), hi_[None])
        spot_scale = float((2.0 * obs.target_halfwidth).median().clamp_min(1e-12))
        d = ((warped[:, None, :] - proj).square().sum(-1).sqrt()) / spot_scale
        return {"h_i": za.detach(), "h_j": zb.detach(), "h_bar": h_bar,
                "e": e, "logcap": logcap, "d": d,
                "spot_scale": spot_scale, "y_hat": y_hat}


def delta_stats(delta, eps_ot=0.05):
    """Per-POINT (edge) statistics; never report these as per-task averages."""
    d = delta.detach()
    r = d / max(float(eps_ot), 1e-12)
    return {"delta_mean": float(d.mean()), "delta_std": float(d.std(unbiased=False)),
            "delta_absmax": float(d.abs().max()),
            "sat_frac": float((r.abs() > 0.9).float().mean()),
            "n_edges": int(d.numel())}
