"""Build train/val/test manifests of nested pairs from ONE raw slice.

Split by original coordinates with a buffer >= max coarse tile edge; PCA
fitted on train cells only. Existing aggsweep runs/preds are never touched.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import numpy as np

from .aggsweep_adapter import read_raw_slice
from .contracts import ids_hash
from .feature_pca import fit_feature_extractor, save_extractor
from .nested_builder import base_pitch, build_nested_pair, save_pair
from .split_registry import assert_disjoint, registry_to_json, spatial_split


def sample_block(xy, allowed_idx, n_cells, rng):
    """Contiguous spatial block: anchor cell + nearest `n_cells` within split."""
    from scipy.spatial import cKDTree
    anchor = int(rng.choice(allowed_idx))
    k = min(n_cells, len(allowed_idx))
    d, _ = cKDTree(xy[allowed_idx]).query(xy[anchor], k=k)
    d = np.atleast_1d(d)
    order = np.argsort(d)[:n_cells]
    return np.sort(np.asarray(allowed_idx)[order])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--label-key", default="celltype_mapped_refined")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--factor-pairs", nargs="+", default=["1-2", "2-4"],
                    help="nested factor pairs fine-coarse for train/val")
    ap.add_argument("--test-factor-pairs", nargs="+", default=["4-8", "8-16"])
    ap.add_argument("--n-cells", nargs="+", type=int, default=[256, 512, 1024])
    ap.add_argument("--pairs-per-cell-count", type=int, default=2,
                    help="pairs per n_cells per split (val/test use same count)")
    ap.add_argument("--pca-dim", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cells = read_raw_slice(args.input, args.label_key)
    pitch = base_pitch(cells["xy"])
    cells["pitch"] = pitch
    cells["diag"] = float(np.linalg.norm(cells["xy"].max(0) - cells["xy"].min(0)))
    max_f = max(int(p.split("-")[1]) for p in (list(args.factor_pairs)
                                               + list(args.test_factor_pairs)))
    buffer = max_f * pitch
    splits, registry = spatial_split(cells["xy"], buffer=buffer)
    assert_disjoint(splits)
    # cap requested block size by available cells per split (never cross splits)
    caps = {k: max(min(args.n_cells), min(args.n_cells)) for k in splits}
    caps = {k: [n for n in args.n_cells if n <= len(v)] or [len(v)] for k, v in splits.items()}
    print("split sizes:", registry["sizes"], "| dropped:", registry["dropped_cells"],
          "| buffer(px):", round(buffer, 4), "| n_cells caps:", caps)

    if os.path.exists(args.out_root):
        raise SystemExit(f"refusing to overwrite existing manifest root: {args.out_root}")
    os.makedirs(args.out_root, exist_ok=True)
    os.makedirs(os.path.join(args.out_root, "pairs"), exist_ok=True)

    # Frozen PCA: train cells only, full gene panel, original gene order.
    feats = fit_feature_extractor(cells["counts"][splits["train"]],
                                  n_components=args.pca_dim, seed=args.seed)
    save_extractor(feats, cells["genes"],
                   os.path.join(args.out_root, "feature_pca.npz"))
    print("PCA fitted on train cells:", feats["n_components"], "dims")

    rng = np.random.default_rng(args.seed)
    manifest = {"train": [], "val": [], "test": []}
    pair_counter = 0
    for split, factor_pairs in (("train", args.factor_pairs),
                                ("val", args.factor_pairs),
                                ("test", args.test_factor_pairs)):
        for n_cells in caps[split]:
            for k in range(args.pairs_per_cell_count):
                cell_idx = sample_block(cells["xy"], splits[split], n_cells,
                                        np.random.default_rng([args.seed, hash(split) % 2**31, n_cells, k]))
                for fp in factor_pairs:
                    f_fine, f_coarse = (int(x) for x in fp.split("-"))
                    sim_seed = int(rng.integers(0, 2**31))
                    pair_counter += 1
                    pid = f"{split}_n{n_cells}_f{f_fine}-{f_coarse}_k{k}_p{pair_counter:04d}"
                    pair = build_nested_pair(cells, cell_idx, f_fine, f_coarse, sim_seed)
                    pair["meta"].update({
                        "pair_id": pid, "split": split, "n_cells_requested": int(n_cells),
                        "observation_relation": "shared_cells_sum",
                        "train_seed_scope": "pair-level", "split": split})
                    out_dir = os.path.join(args.out_root, "pairs", pid)
                    save_pair(pair, out_dir)
                    entry = {
                        "pair_id": pid, "split": split, "dir": out_dir,
                        "n_cells": int(pair["meta"]["n_source"]),
                        "f_fine": f_fine, "f_coarse": f_coarse,
                        "sim_seed": sim_seed,
                        "base_cell_ids_hash": pair["meta"]["base_cell_ids_hash"],
                        "observation_relation": "shared_cells_sum",
                    }
                    manifest[split].append(entry)
        print(f"{split}: {len(manifest[split])} pairs")

    # split registry + slice bookkeeping
    json.loads(registry_to_json(registry, cells["cell_ids_hash"]))
    json.dump({"cell_ids_hash": cells["cell_ids_hash"],
               "gene_ids_hash": cells["gene_ids_hash"],
               "slice_path": cells["path"], "pitch": pitch, **registry},
              open(os.path.join(args.out_root, "split_registry.json"), "w"), indent=1)
    for name in ("train", "val", "test_locked"):
        key = "test" if name == "test_locked" else name
        with open(os.path.join(args.out_root, f"{name}.jsonl"), "w") as f:
            for e in manifest[key]:
                f.write(json.dumps(e) + "\n")
    print("pairs:", pair_counter, "->", args.out_root)


if __name__ == "__main__":
    main()
