"""Nested aggregation builder: fine/coarse views sharing ONE parent relation.

Grid design (observable, not truth-derived):
  tile_f = f_fine * pitch, tile_c = f_coarse * pitch, tile_c = r * tile_f (r integer)
  One shared grid origin mn = region_min - off, off ~ U(0, tile_c).
  Fine spots = non-empty fine tiles; coarse spots = non-empty coarse tiles;
  parent[j] = coarse spot containing fine spot j (index array, no dense R).
Counts: Y_c = R^T Y_f exactly (clean MVP); both views share the same source
cells, source order, deformation T and grid origin. Truth fields go only into
Supervision files, saved separately from observation files.
"""
from __future__ import annotations

import json
import os

import numpy as np
import scipy.sparse as sp

from .contracts import ids_hash


def base_pitch(xy: np.ndarray) -> float:
    from scipy.spatial import cKDTree
    d, _ = cKDTree(xy).query(xy, k=2)
    d = d[:, 1]
    return float(np.median(d[d > 0]))


def make_rigid_deform(xy: np.ndarray, rng: np.random.Generator):
    """Rigid deformation identical to aggsweep.simulate.make_deform('rigid')."""
    mn = xy.min(0)
    c = xy.mean(0)
    th = np.deg2rad(rng.uniform(-20, 20))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    t = rng.uniform(-0.05, 0.05, 2) * max(float((xy.max(0) - mn).max()), 1e-9)

    def T(p):
        return (p - c) @ R.T + c + t

    return T, {"theta_deg": float(np.rad2deg(th)), "t": t.tolist(), "amp": 0.0}


def _grid_assign(xy, mn, tile):
    ij = np.floor((xy - mn) / tile).astype(np.int64)
    w = int(ij[:, 1].max()) + 1
    key = ij[:, 0] * w + ij[:, 1]
    uniq, inv = np.unique(key, return_inverse=True)
    cen = mn + (np.stack([uniq // w, uniq % w], 1) + 0.5) * tile
    return uniq, inv, cen, w


def build_nested_pair(cells: dict, cell_idx: np.ndarray, f_fine: int,
                      f_coarse: int | None, sim_seed: int, deform: str = "rigid"):
    """Build one nested (or standalone when f_coarse is None) pair from cells.

    cells: dict from aggsweep_adapter.read_raw_slice (needs extra keys pitch/diag).
    cell_idx: original cell indices forming the source block (within one split).
    """
    if f_coarse is not None:
        r, rem = divmod(int(f_coarse), int(f_fine))
        if rem or r < 1:
            raise ValueError("f_coarse must be an integer multiple of f_fine")
    rng = np.random.default_rng(sim_seed)
    X = cells["counts"][cell_idx]
    xy = cells["xy"][cell_idx]
    n = len(cell_idx)
    pitch = cells["pitch"]

    tile_f = f_fine * pitch
    tile_c = (f_coarse * pitch) if f_coarse else tile_f
    off = rng.uniform(0, tile_c, 2)
    mn = xy.min(0) - off

    uniq_f, spot_f, cen_f, w_f = _grid_assign(xy, mn, tile_f)
    ns_f = len(cen_f)
    cnt_f = np.bincount(spot_f, minlength=ns_f)

    S_c = cen_c = cnt_c = parent = Y_c = None
    ns_c = 0
    if f_coarse is not None:
        ij_c = np.floor((xy - mn) / tile_c).astype(np.int64)
        w_c = int(ij_c[:, 1].max()) + 1
        key_c = ij_c[:, 0] * w_c + ij_c[:, 1]
        uniq_c, inv_c = np.unique(key_c, return_inverse=True)
        ns_c = len(uniq_c)
        cen_c = mn + (np.stack([uniq_c // w_c, uniq_c % w_c], 1) + 0.5) * tile_c
        S_c = sp.csr_matrix((np.ones(n, np.float32), (inv_c, np.arange(n))),
                            shape=(ns_c, n))
        Y_c = (S_c @ X).tocsr().astype(np.float32)
        cnt_c = np.bincount(inv_c, minlength=ns_c).astype(np.int64)
        # parent of each fine spot: coarse tile containing it (exact integer map)
        pf_key = (uniq_f // w_f) // r * w_c + (uniq_f % w_f) // r
        row_of_key = {int(k): i for i, k in enumerate(uniq_c)}
        parent = np.array([row_of_key[int(k)] for k in pf_key], dtype=np.int64)
        if parent.min() < 0 or parent.max() >= ns_c:
            raise AssertionError("parent mapping out of range")

    S_f = sp.csr_matrix((np.ones(n, np.float32), (spot_f, np.arange(n))),
                        shape=(ns_f, n))
    Y_f = (S_f @ X).tocsr().astype(np.float32)

    T, dparams = make_rigid_deform(cells["xy"], np.random.default_rng(sim_seed + 7))
    gt = T(xy)
    b_xy_f = T(cen_f)
    b_xy_c = T(cen_c) if f_coarse is not None else np.zeros((0, 2))

    ij_f_all = np.floor((xy - mn) / tile_f).astype(np.int64)
    tot_tiles_f = int((ij_f_all.max(0)[0] + 1) * (ij_f_all.max(0)[1] + 1))
    meta = {
        "sim_seed": int(sim_seed), "deform": deform, "deform_params": dparams,
        "f_fine": int(f_fine), "f_coarse": (None if f_coarse is None else int(f_coarse)),
        "pitch": pitch, "diag": cells.get("diag"), "n_source": int(n),
        "tile_fine": tile_f, "tile_coarse": (None if f_coarse is None else tile_c),
        "n_spots_fine": int(ns_f), "n_spots_coarse": int(ns_c),
        "cells_per_spot_fine": {"mean": float(cnt_f.mean()), "median": float(np.median(cnt_f)),
                                 "cv": float(cnt_f.std() / max(cnt_f.mean(), 1e-9))},
        "cells_per_spot_coarse": ({"mean": float(cnt_c.mean()), "median": float(np.median(cnt_c)),
                                   "cv": float(cnt_c.std() / max(cnt_c.mean(), 1e-9))}
                                  if f_coarse is not None else None),
        "empty_tile_ratio_fine": float(1.0 - ns_f / max(tot_tiles_f, 1)),
        "base_cell_ids_hash": ids_hash(cells["cell_ids"][i] for i in cell_idx),
        "gene_ids_hash": cells["gene_ids_hash"],
        "slice_path": cells["path"],
    }
    pair = {
        "source_counts": X.tocsr(), "source_xy": xy, "gt": gt,
        "fine_counts": Y_f, "fine_xy": b_xy_f,
        "fine_halfwidth": np.full((ns_f, 2), tile_f / 2),
        "spot_of_cell_fine": spot_f.astype(np.int64),
        "n_cells_fine": cnt_f.astype(np.int64),
        "parent": parent,
        "coarse_counts": Y_c, "coarse_xy": b_xy_c,
        "coarse_halfwidth": (np.full((ns_c, 2), tile_c / 2)
                             if f_coarse is not None else None),
        "n_cells_coarse": cnt_c,
        "labels_source": cells["labels"][cell_idx],
        "genes": cells["genes"], "base_cell_idx": cell_idx.astype(np.int64),
        "meta": meta,
    }
    # Exactness assertion: Y_c must equal R^T Y_f (fail loudly, never silently fix).
    if f_coarse is not None:
        Ym = np.zeros((ns_c, Y_f.shape[1]), dtype=np.float32)
        np.add.at(Ym, parent, Y_f.toarray())
        if not np.array_equal(Ym, Y_c.toarray()):
            raise AssertionError("Y_c != R^T Y_f — nested aggregation broken")
        if not np.array_equal(
                np.bincount(parent, weights=cnt_f.astype(float),
                            minlength=ns_c).astype(np.int64), cnt_c):
            raise AssertionError("coarse cell counts inconsistent with parent")
    return pair


def save_pair(pair: dict, out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    sp.save_npz(os.path.join(out_dir, "source_counts.npz"),
                sp.csr_matrix(pair["source_counts"]))
    sp.save_npz(os.path.join(out_dir, "fine_counts.npz"),
                sp.csr_matrix(pair["fine_counts"]))
    obs = dict(
        source_xy=pair["source_xy"],
        source_ids=np.array([f"cell{i}" for i in pair["base_cell_idx"]]),
        fine_xy=pair["fine_xy"], fine_halfwidth=pair["fine_halfwidth"],
        gene_ids=np.asarray(list(pair["genes"]), dtype=str),
        base_cell_idx=pair["base_cell_idx"],
        observation_relation=np.array("shared_cells_sum"),
        coord_frame=np.array("pixel"), coord_unit=np.array("pixel"),
        normalization=np.array("none"),
    )
    if pair["coarse_counts"] is not None:
        sp.save_npz(os.path.join(out_dir, "coarse_counts.npz"),
                    sp.csr_matrix(pair["coarse_counts"]))
        obs |= dict(coarse_xy=pair["coarse_xy"],
                    coarse_halfwidth=pair["coarse_halfwidth"],
                    parent=pair["parent"])
    np.savez_compressed(os.path.join(out_dir, "observation.npz"), **obs)
    np.savez_compressed(
        os.path.join(out_dir, "supervision.npz"),
        gt=pair["gt"], spot_of_cell_fine=pair["spot_of_cell_fine"],
        n_cells_fine=pair["n_cells_fine"], n_cells_coarse=pair["n_cells_coarse"],
        labels_source=np.asarray(pair["labels_source"], dtype=str))
    json.dump(pair["meta"], open(os.path.join(out_dir, "meta.json"), "w"), indent=1)


def load_pair(pair_dir: str):
    """Load saved pair -> (observation_arrays, supervision_arrays, meta)."""
    obs = dict(np.load(os.path.join(pair_dir, "observation.npz")))
    sup = dict(np.load(os.path.join(pair_dir, "supervision.npz")))
    meta = json.load(open(os.path.join(pair_dir, "meta.json")))
    obs["source_counts"] = sp.load_npz(os.path.join(pair_dir, "source_counts.npz"))
    obs["fine_counts"] = sp.load_npz(os.path.join(pair_dir, "fine_counts.npz"))
    p = os.path.join(pair_dir, "coarse_counts.npz")
    if os.path.exists(p):
        obs["coarse_counts"] = sp.load_npz(p)
    return obs, sup, meta
