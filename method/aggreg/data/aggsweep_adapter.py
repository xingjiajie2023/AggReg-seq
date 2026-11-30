"""Read-only adapters for aggsweep data and raw slices.

Existing runs/preds are never written. The raw slice reader keeps original
cell and gene order; ids_hash pins identity for the split registry.
"""
from __future__ import annotations

import json
import os

import numpy as np
import scipy.sparse as sp

from .contracts import ids_hash


def read_raw_slice(h5ad_path: str, label_key: str = "celltype_mapped_refined"):
    """Read a single-cell slice: raw integer counts, observed xy, labels, genes."""
    import anndata as ad
    a = ad.read_h5ad(h5ad_path)
    X = a.X if sp.issparse(a.X) else sp.csr_matrix(a.X)
    X = X.tocsr().astype(np.float32)
    if X.nnz and not np.allclose(X.data, np.round(X.data)):
        raise ValueError("X is not integer counts; raw counts required")
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)[:, :2]
    labels = a.obs[label_key].astype(str).to_numpy()
    genes = [str(g) for g in a.var_names.to_numpy()]
    cell_ids = [str(c) for c in a.obs_names.to_numpy()]
    return {
        "counts": X, "xy": xy, "labels": labels, "genes": genes,
        "cell_ids": cell_ids, "cell_ids_hash": ids_hash(cell_ids),
        "gene_ids_hash": ids_hash(genes),
        "path": os.path.abspath(h5ad_path),
    }


def read_existing_run(run_dir: str):
    """Read an existing aggsweep run (B.h5ad + truth.npz + meta.json) read-only.

    Used only for extrapolation evaluation against legacy baselines; not for
    nested-consistency training (no true parent relation is stored there).
    """
    import anndata as ad
    meta = json.load(open(os.path.join(run_dir, "meta.json")))
    truth = np.load(os.path.join(run_dir, "truth.npz"))
    B = ad.read_h5ad(os.path.join(run_dir, "B.h5ad"))
    Xb = B.X if sp.issparse(B.X) else sp.csr_matrix(B.X)
    return {
        "meta": meta,
        "target_counts": Xb.tocsr().astype(np.float32),
        "target_xy": np.asarray(B.obsm["spatial"], dtype=np.float64),
        "spot_ids": [str(s) for s in B.obs_names.to_numpy()],
        "truth": {k: truth[k] for k in truth.files},
        "diag": float(truth["diag"]), "tile": float(truth["tile"]),
        "pitch": float(truth["pitch"]),
    }
