"""Geometry layer: observed-rectangle cost, Pi-weighted projection, weighted affine.

halfwidth comes from observable grid geometry only (never truth members).
"""
import torch
import torch.nn as nn

from ..ops import apply_affine, box_geometry, weighted_affine


class AffineGeometry(nn.Module):
    """Weighted affine backend (MVP, rigid data). theta maps source_xy -> target frame."""

    def __init__(self, ridge=1e-5):
        super().__init__()
        self.ridge = ridge

    @staticmethod
    def projection_targets(pi, theta, source_xy, target_xy, half_width, length_scale=1.0):
        with torch.no_grad():
            warped = apply_affine(source_xy, theta)
        targets, cost = box_geometry(warped, target_xy, half_width, pi.detach(),
                                     length_scale=length_scale)
        return targets, cost

    def fit(self, source_xy, targets, row_mass, prior=None):
        return weighted_affine(source_xy, targets, row_mass, ridge=self.ridge,
                               prior=prior)

    @staticmethod
    def cost(theta, source_xy, target_xy, half_width, length_scale=1.0):
        warped = apply_affine(source_xy, theta)
        _, cost = box_geometry(warped, target_xy, half_width,
                               torch.full((len(warped), len(target_xy)),
                                          1.0 / max(len(warped), 1),
                                          dtype=warped.dtype, device=warped.device),
                               length_scale=length_scale)
        return cost


class CenterGeometry(AffineGeometry):
    """Same additive geometry with the observed RECTANGLE replaced by its CENTRE.

    Used ONLY by the ``center_geometry`` ablation arm. Implemented by passing a
    zero half-width into ``box_geometry``: the clamp then returns the spot
    centre, so the projection target is the Pi-weighted mean of spot centres and
    the cost is ``||T(x)-centre||^2 / length_scale^2``. ``length_scale`` and the
    separately supplied half-widths used for Huber thresholds and residual
    normalisation are NOT changed, so this arm keeps all extent-based scaling.
    """

    @staticmethod
    def projection_targets(pi, theta, source_xy, target_xy, half_width,
                           length_scale=1.0):
        with torch.no_grad():
            warped = apply_affine(source_xy, theta)
        targets, cost = box_geometry(warped, target_xy, torch.zeros_like(half_width),
                                     pi.detach(), length_scale=length_scale)
        return targets, cost

    @staticmethod
    def cost(theta, source_xy, target_xy, half_width, length_scale=1.0):
        warped = apply_affine(source_xy, theta)
        _, cost = box_geometry(warped, target_xy, torch.zeros_like(half_width),
                               torch.full((len(warped), len(target_xy)),
                                          1.0 / max(len(warped), 1),
                                          dtype=warped.dtype, device=warped.device),
                               length_scale=length_scale)
        return cost
