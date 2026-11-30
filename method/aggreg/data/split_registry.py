"""Split registry: spatial region split of ONE slice with an exclusion buffer.

Split unit is the original cell identity (base_cell_ids), never generated
file names. Buffer width >= max coarse tile edge, so no aggregation grid can
place cells from two splits into the same spot.
"""
from __future__ import annotations

import json

import numpy as np


def spatial_split(xy: np.ndarray, buffer: float, axis: int = 0):
    """Three bands along `axis` with cells within `buffer` of a boundary dropped.

    Returns dict split -> sorted cell indices (into the original array) and a
    registry dict with quantiles/buffer/ids hash for leakage auditing.
    """
    v = xy[:, axis]
    q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
    order = np.argsort(v)
    keep = (np.abs(v - q1) > buffer) & (np.abs(v - q2) > buffer)
    splits = {
        "train": np.sort(order[(v <= q1) & keep]),
        "val": np.sort(order[(v > q1) & (v <= q2) & keep]),
        "test": np.sort(order[(v > q2) & keep]),
    }
    dropped = int((~keep).sum())
    for k, idx in splits.items():
        if len(idx) == 0:
            raise ValueError(f"empty split '{k}' — buffer too large")
    registry = {
        "split_unit": "base_tissue_region",
        "axis": int(axis),
        "q1": float(q1), "q2": float(q2), "buffer": float(buffer),
        "dropped_cells": dropped,
        "sizes": {k: int(len(v_)) for k, v_ in splits.items()},
    }
    return splits, registry


def assert_disjoint(splits: dict) -> None:
    """Hard leakage check on original cell identities."""
    seen = {}
    for name, idx in splits.items():
        arr = np.asarray(idx)
        if len(np.unique(arr)) != len(arr):
            raise AssertionError(f"duplicate cells within split '{name}'")
        for c in arr.tolist():
            if c in seen:
                raise AssertionError(
                    f"cell {c} appears in '{seen[c]}' and '{name}' — leakage")
            seen[c] = name


def registry_to_json(registry: dict, cell_ids_hash: str) -> str:
    return json.dumps({"cell_ids_hash": cell_ids_hash, **registry}, indent=1)
