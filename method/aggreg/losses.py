"""Losses and ablation switches (A0-A3). All normalized per plan."""
import torch
import torch.nn.functional as F

from .ops import merge_plan, merge_spot_values


def correspondence_loss(logpi, cell_to_spot, n_source):
    """Mean negative log-probability of true spot under P = N*Pi."""
    logp = logpi + math.log(n_source)
    return F.nll_loss(logp, cell_to_spot)


def capacity_loss(n_hat, n_true):
    return F.smooth_l1_loss(torch.log1p(n_hat), torch.log1p(n_true))


def coordinate_loss(pred_xy_warp, true_xy, diag):
    return ((pred_xy_warp - true_xy) / diag).square().sum(dim=1).mean()


def plan_consistency(pred_f, pred_c, parent):
    """KL(sg(P_f R) || P_c), row-averaged. P = N*Pi."""
    n = pred_f["pi"].shape[0]
    p_f = (n * pred_f["pi"]).detach()
    p_f_merged = merge_plan(p_f, parent, pred_c["pi"].shape[1])
    p_c = n * pred_c["pi"]
    kl = (p_f_merged * (torch.log(p_f_merged.clamp_min(1e-12))
                        - torch.log(p_c.clamp_min(1e-12)))).sum(1)
    return kl.mean()


def count_consistency(pred_f, pred_c, parent):
    """SmoothL1(log1p(n_c_hat), log1p(R^T sg(n_f_hat)))."""
    n_c = merge_spot_values(pred_f["n_hat"].detach(), parent,
                            pred_c["n_hat"].shape[0])
    return F.smooth_l1_loss(torch.log1p(pred_c["n_hat"].clamp_min(0)),
                            torch.log1p(n_c.clamp_min(0)))


import math  # noqa: E402  (kept at top-level use)


def supervised_losses(pred, sup, diag, weights, flags):
    """weights: dict; flags: which branches are active (ablation A0-A3)."""
    dev = torch.device(pred["pi"].device)
    out = {}
    total = torch.zeros((), device=dev)
    if flags.get("correspondence", True):
        out["correspondence"] = correspondence_loss(
            pred["logpi"], sup["cell_to_spot"], pred["pi"].shape[0])
        total = total + weights["correspondence"] * out["correspondence"]
    if flags.get("capacity", True):
        out["capacity"] = capacity_loss(pred["n_hat"], sup["n_cells_b"])
        total = total + weights["count"] * out["capacity"]
    if flags.get("coordinate", True):
        out["coordinate"] = coordinate_loss(pred["pred_xy_warp"],
                                            sup["true_target_xy"], diag)
        total = total + weights["coordinate"] * out["coordinate"]
    if flags.get("reconstruction", False) and "deviance" in pred:
        out["reconstruction"] = pred["deviance"]
        total = total + weights["reconstruction"] * out["reconstruction"]
    out["total"] = total
    return out


ABLATION_FLAGS = {
    "a0_capacity": {"correspondence": True, "capacity": True,
                    "coordinate": True, "reconstruction": False},
    "a1_reconstruction": {"correspondence": True, "capacity": True,
                          "coordinate": True, "reconstruction": True},
    "a2_feedback": {"correspondence": True, "capacity": True,
                    "coordinate": True, "reconstruction": True},
    "a3_full": {"correspondence": True, "capacity": True,
                "coordinate": True, "reconstruction": True},
}
