#!/usr/bin/env python
"""Shared I/O and scoring for the 8-baseline comparison.

HARD CONTRACT (AggReg_8_Baselines_and_Code.txt items 1, 5, 7, 93):
  * A = source cells (`source_xy` [N,2] + `source_counts` CSR [N,G])
  * B = count-summed fine spots (`fine_xy` [M,2] + `fine_counts` CSR [M,G])
  * N != M, M << N; `f_fine` label is NOT cells-per-spot
  * ONLY observables enter any method input. `supervision.npz` is NEVER loaded
    here; it is opened only by score_* functions at final evaluation time.
  * empty spots are detected from observable counts only (row sum == 0)
  * output types are declared explicitly; embedding-only is NOT registration
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# AGG_MANIFEST lets the SAME adapters run on another cohort's pair manifest
# (used for the external-specimen PASTE/SLAT evaluation). Default unchanged.
MANIFEST = os.environ.get(
    "AGG_MANIFEST",
    os.path.join(ROOT, "outputs/manifests_shift_v0/shift_val.jsonl"))

OUTPUT_TYPES = (
    "continuous_transform",   # a deformation field / affine that maps A->B
    "predicted_coords",       # [N,2] predicted positions for A in B frame
    "soft_plan",              # [N,M] soft correspondence plan
    "hard_correspondence",    # [N] argmax spot index for each source cell
    "embedding_only",         # no coordinate output -> NOT registration
)

STATUS = (
    "not_installed", "install_failed", "input_incompatible",
    "run_failed", "ok_poor", "ok",
)


class InputIncompatible(Exception):
    """Author method cannot consume the A(cells)->B(aggregated spots) contract.

    Distinct from a runtime crash: the method's own preconditions (equal slice
    cardinality, per-spot labels, 3D z-stacks, R/vegan, ...) are not satisfiable
    from observables alone.
    """


class DependencyMissing(Exception):
    """A required third-party dependency is absent in the isolated env."""


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_manifest(path=MANIFEST):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def _csr(npz_path):
    with np.load(npz_path, allow_pickle=False) as z:
        shape = tuple(int(x) for x in z["shape"])
        return sparse.csr_matrix((z["data"], z["indices"], z["indptr"]), shape=shape)


@dataclass
class PairData:
    pair_id: str
    dir: str
    A_xy: np.ndarray                 # [N,2] source cells
    A_X: np.ndarray                  # [N,G] raw counts
    B_xy: np.ndarray                 # [M,2] fine spot centres
    B_Y: np.ndarray                  # [M,G] summed raw counts
    gene_ids: np.ndarray
    diag: float
    pitch: float
    tile_fine: float
    fine_halfwidth: np.ndarray
    coord_unit: str
    coord_frame: str
    normalization: str
    observation_relation: str
    parent: np.ndarray
    coarse_xy: np.ndarray
    coarse_halfwidth: np.ndarray
    observable_empty: np.ndarray     # [M] bool, from counts ONLY
    meta: dict = field(default_factory=dict)
    file_hashes: dict = field(default_factory=dict)

    @property
    def N(self):
        return self.A_xy.shape[0]

    @property
    def M(self):
        return self.B_xy.shape[0]

    @property
    def G(self):
        return self.A_X.shape[1]


def load_pair(entry, root=ROOT):
    """Load ONE pair using observables only. Never touches supervision.npz."""
    d = os.path.join(root, entry["dir"])
    op = os.path.join(d, "observation.npz")
    with np.load(op, allow_pickle=False) as z:
        A_xy = z["source_xy"].astype(np.float64)
        B_xy = z["fine_xy"].astype(np.float64)
        gene_ids = z["gene_ids"]
        fh = z["fine_halfwidth"].astype(np.float64)
        parent = z["parent"].astype(np.int64)
        cxy = z["coarse_xy"].astype(np.float64)
        chw = z["coarse_halfwidth"].astype(np.float64)
        unit = str(z["coord_unit"])
        frame = str(z["coord_frame"])
        norm = str(z["normalization"])
        rel = str(z["observation_relation"])
    A_X = _csr(os.path.join(d, "source_counts.npz")).toarray().astype(np.float32)
    B_Y = _csr(os.path.join(d, "fine_counts.npz")).toarray().astype(np.float32)
    assert A_X.shape[1] == B_Y.shape[1] == len(gene_ids)
    assert A_xy.shape[0] == A_X.shape[0] and B_xy.shape[0] == B_Y.shape[0]
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    # empty-spot detection uses ONLY observable counts, never n_cells_fine
    empty = B_Y.sum(axis=1) <= 0
    hashes = {fn: sha256_file(os.path.join(d, fn)) for fn in
              ("observation.npz", "source_counts.npz", "fine_counts.npz",
               "coarse_counts.npz", "meta.json")}
    return PairData(
        pair_id=entry["pair_id"], dir=d, A_xy=A_xy, A_X=A_X, B_xy=B_xy, B_Y=B_Y,
        gene_ids=gene_ids, diag=float(meta["diag"]), pitch=float(meta["pitch"]),
        tile_fine=float(meta["tile_fine"]), fine_halfwidth=fh,
        coord_unit=unit, coord_frame=frame, normalization=norm,
        observation_relation=rel, parent=parent, coarse_xy=cxy,
        coarse_halfwidth=chw, observable_empty=empty, meta=meta,
        file_hashes=hashes,
    )


def to_anndata(pair, side, normalized=False):
    """Build an AnnData for official preprocessors. Only observable fields."""
    import anndata as ad
    if side == "A":
        X, xy, tag = pair.A_X.copy(), pair.A_xy.copy(), "A"
    elif side == "B":
        X, xy, tag = pair.B_X if hasattr(pair, "B_X") else pair.B_Y.copy(), \
                     pair.B_xy.copy(), "B"
    else:
        raise ValueError(side)
    if normalized:
        # library-size normalize + log1p, the standard official preprocessing.
        # Applied identically to both sides; no truth involved.
        rs = X.sum(1, keepdims=True)
        X = np.log1p(X / np.maximum(rs, 1) * 1e4)
    a = ad.AnnData(X=X.astype(np.float32))
    a.obsm["spatial"] = xy
    a.var_names = [str(g) for g in pair.gene_ids]
    a.obs["batch_name"] = tag
    a.obs["side"] = tag
    a.obs["observable_count"] = X.sum(1) if not normalized else pair.A_X.sum(1) if side == "A" else pair.B_Y.sum(1)
    a.obs_names = [f"{tag}_{i}" for i in range(a.n_obs)]
    return a


def export_exchange(pair, out_dir, normalized=True):
    """Write a common exchange directory, observables only."""
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "A.npz"),
                        xy=pair.A_xy, X=pair.A_X, gene_ids=pair.gene_ids)
    np.savez_compressed(os.path.join(out_dir, "B.npz"),
                        xy=pair.B_xy, Y=pair.B_Y,
                        observable_empty=pair.observable_empty,
                        halfwidth=pair.fine_halfwidth)
    info = {
        "pair_id": pair.pair_id, "N": pair.N, "M": pair.M, "G": pair.G,
        "diag": pair.diag, "pitch": pair.pitch, "tile_fine": pair.tile_fine,
        "coord_unit": pair.coord_unit, "coord_frame": pair.coord_frame,
        "normalization": pair.normalization,
        "observation_relation": pair.observation_relation,
        "n_observable_empty_spots": int(pair.observable_empty.sum()),
        "direction": "A->B",
        "truth_used": False,
        "file_hashes": pair.file_hashes,
    }
    json.dump(info, open(os.path.join(out_dir, "exchange_info.json"), "w"), indent=1)
    # h5ad for methods that require AnnData
    try:
        for side in ("A", "B"):
            a = to_anndata(pair, side, normalized=normalized)
            a.write_h5ad(os.path.join(out_dir, f"{side}.h5ad"))
        info["h5ad_written"] = True
    except Exception as e:
        info["h5ad_written"] = False
        info["h5ad_error"] = repr(e)
    json.dump(info, open(os.path.join(out_dir, "exchange_info.json"), "w"), indent=1)
    return info


# ---------------------------------------------------------------------------
# Scoring: SAME truth definition and SAME normalisation scale as eval_p3.py.
# supervision.npz is opened ONLY here, at final evaluation time.
# ---------------------------------------------------------------------------

def load_truth(pair):
    with np.load(os.path.join(pair.dir, "supervision.npz"), allow_pickle=False) as z:
        return {"gt": z["gt"].astype(np.float64),
                "spot_of_cell_fine": z["spot_of_cell_fine"].astype(np.int64)}


def score_coords(pred_xy, truth, diag):
    """warp nTRE / median / p90 / PCK@1% (identical to eval_p3.py::ntre)."""
    if pred_xy is None:
        return {k: None for k in ("ntre_mean", "ntre_med", "p90", "pck_0.01")}
    p = np.asarray(pred_xy, dtype=np.float64)
    if p.shape != truth["gt"].shape:
        raise ValueError(f"pred shape {p.shape} != gt {truth['gt'].shape}")
    err = np.linalg.norm(p - truth["gt"], axis=1) / float(diag)
    return {"ntre_mean": float(err.mean()), "ntre_med": float(np.median(err)),
            "p90": float(np.quantile(err, 0.9)),
            "pck_0.01": float((err < 0.01).mean())}


def score_correspondence(hard, truth):
    """Correspondence accuracy; only for methods with a LEGAL correspondence."""
    if hard is None:
        return None
    h = np.asarray(hard, dtype=np.int64).reshape(-1)
    t = truth["spot_of_cell_fine"]
    if h.shape != t.shape:
        raise ValueError(f"hard shape {h.shape} != truth {t.shape}")
    return float((h == t).mean())


def score_plan(plan, truth):
    """Plan-derived stats only when the method natively emits a soft plan."""
    if plan is None:
        return {"acc_from_plan": None, "plan_row_err": None,
                "plan_eff_cols": None}
    p = np.asarray(plan, dtype=np.float64)
    n = p.shape[0]
    # EXACTLY eval_p3.py::metrics: Pi has row sum 1/N, so the row-conditional
    # distribution is cond = N * Pi.  Using Pi itself here would give a
    # different effective-column count (off by N**(-1/N)) and break the
    # unified scoring contract with the frozen A0+P3+B2 table.
    cond = p * n
    row = np.abs(p.sum(1) - 1.0 / n).max()
    eff = np.exp(-(np.where(cond > 0, cond * np.log(np.maximum(cond, 1e-300)),
                            0.0)).sum(1)).mean()
    return {"acc_from_plan": float((p.argmax(1) == truth["spot_of_cell_fine"]).mean()),
            "plan_row_err": float(row), "plan_eff_cols": float(eff)}


def blank_row(method, pair_id, status, reason, output_type=None):
    return {
        "method": method, "pair_id": pair_id, "status": status,
        "reason": reason, "output_type": output_type,
        "native_output": None, "adapter_derived": False,
        "warp_ntre": None, "warp_median": None, "warp_p90": None,
        "pck_0.01": None, "correspondence_acc": None,
        "plan_acc": None, "plan_row_err": None, "plan_eff_cols": None,
        "train_or_fit_s": None, "inference_s": None, "end_to_end_s": None,
        "peak_gpu_mb": None, "peak_cpu_mb": None,
        "init": None, "commands": [], "seed_scope": None,
    }
