"""Data contracts: Observation / Supervision / NestedViews.

The model and predict pipeline only ever receive Observation. Truth fields live
exclusively in Supervision. An audit function rejects any Observation that
carries forbidden truth fields (used by predict and by CI checks).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, fields
from typing import Optional, Sequence

import numpy as np
import torch

# Fields that must never appear on an Observation handed to a model.
FORBIDDEN_TRUTH_FIELDS = {
    "cell_to_spot", "n_cells_b", "true_target_xy", "matchable_source",
    "bg_eps_true", "deform_params_true", "spot_support_from_truth",
}


def ids_hash(ids: Sequence) -> str:
    h = hashlib.sha256()
    for i in ids:
        h.update(str(i).encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


@dataclass
class Observation:
    """Everything the model may see. Counts are raw nonnegative counts."""
    source_xy: torch.Tensor                 # [N,2] observed coordinates
    target_xy: torch.Tensor                 # [M,2] observed coordinates
    source_counts: torch.Tensor             # [N,G] dense float after load (sparse on disk)
    target_counts: torch.Tensor             # [M,G]
    source_features: Optional[torch.Tensor] = None   # [N,D] frozen
    target_features: Optional[torch.Tensor] = None   # [M,D] frozen
    target_halfwidth: Optional[torch.Tensor] = None  # [M,2] observable grid geometry
    gene_ids: Sequence[str] = ()
    observation_relation: str = "unknown"   # shared_cells_sum / independent_slice / unknown
    # --- identity / bookkeeping (not consumed by the model) ---
    source_ids: Sequence = ()
    target_ids: Sequence = ()
    base_cell_ids: Sequence = ()
    coord_frame: str = "pixel"
    coord_unit: str = "pixel"
    normalization: str = "none"
    # --- forbidden truth slots: must stay None on any Observation (audit) ---
    n_cells_b: Optional[torch.Tensor] = None
    cell_to_spot: Optional[torch.Tensor] = None
    true_target_xy: Optional[torch.Tensor] = None

    def to(self, device):
        """Device move for tensor fields (returns a shallow copy)."""
        import copy as _copy
        new = _copy.copy(self)
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                setattr(new, f.name, v.to(device))
        return new

    def audit_for_prediction(self) -> None:
        """Fail loudly if truth leaked into the observation."""
        for f in fields(self):
            if f.name in FORBIDDEN_TRUTH_FIELDS and getattr(self, f.name, None) is not None:
                raise AssertionError(f"Truth field '{f.name}' present in Observation")
        if self.observation_relation not in {"shared_cells_sum", "independent_slice", "unknown"}:
            raise ValueError(f"unknown observation_relation: {self.observation_relation}")


@dataclass
class Supervision:
    """Training/eval truth only. Never passed to the model."""
    cell_to_spot: Optional[torch.Tensor] = None      # [N] integer target indices (fine view)
    n_cells_b: Optional[torch.Tensor] = None         # [M] physical cell counts
    true_target_xy: Optional[torch.Tensor] = None    # [N,2] target frame positions
    matchable_source: Optional[torch.Tensor] = None  # [N] 0/1 for partial-overlap
    loss_masks: dict = field(default_factory=dict)   # e.g. {"correspondence": True, ...}
    bg_eps_true: Optional[float] = None              # diagnostic only


@dataclass
class NestedViews:
    fine: Observation
    coarse: Observation
    fine_truth: Supervision
    coarse_truth: Supervision
    parent: torch.Tensor             # [M_f] fine spot -> coarse spot
    pair_id: str = ""
    meta: dict = field(default_factory=dict)


def stable_gene_hash(gene_ids: Sequence[str]) -> str:
    return ids_hash(list(gene_ids))


def counts_to_dense_float(sparse_mx) -> torch.Tensor:
    """Sparse integer counts -> dense float32 tensor (call on small blocks only)."""
    import scipy.sparse as sp
    if sp.issparse(sparse_mx):
        sparse_mx = sparse_mx.tocsr()
    else:
        sparse_mx = sp.csr_matrix(np.asarray(sparse_mx))
    arr = np.asarray(sparse_mx.todense(), dtype=np.float32)
    if arr.min() < 0:
        raise ValueError("negative counts encountered")
    return torch.from_numpy(arr)
