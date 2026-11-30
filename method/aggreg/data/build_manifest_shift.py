"""Build the P3 shift validation manifest from the z5 optical plane.

Cell identities are strictly disjoint from manifests_v0 (built on z2): the
builder loads z2 and asserts an empty obs_names intersection. The frozen PCA
from manifests_v0 is reused verbatim (gene order must match exactly), so all
features live in the same space the checkpoints were trained on.

Honest scope note recorded in the registry: z5 is the same tissue slice as
z2, a different optical plane. It is an identity-independent cell set but NOT
an independent tissue region.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .aggsweep_adapter import read_raw_slice
from .contracts import ids_hash
from .feature_pca import load_extractor
from .nested_builder import base_pitch, build_nested_pair, save_pair


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="z5 h5ad path")
    ap.add_argument("--reference-h5ad", required=True,
                    help="z2 h5ad path, used only for the disjointness audit")
    ap.add_argument("--manifest-root", required=True,
                    help="existing manifests_v0 root (for the frozen PCA)")
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--factor-pairs", nargs="+", default=["4-8", "8-16"])
    ap.add_argument("--n-cells", nargs="+", type=int, default=[1024, 512, 256])
    ap.add_argument("--pairs-per-cell-count", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    if os.path.exists(args.out_root):
        raise SystemExit(f"refusing to overwrite existing manifest root: {args.out_root}")

    # --- audit: identity disjointness vs the z2-based manifest (loud failure) ---
    import anndata as ad
    a_ref = ad.read_h5ad(args.reference_h5ad, backed="r")
    ref_ids = set(map(str, a_ref.obs_names))
    a_ref.file.close()
    cells = read_raw_slice(args.input)
    z5_ids = set(cells["cell_ids"])
    inter = ref_ids & z5_ids
    if inter:
        raise SystemExit(f"FATAL: {len(inter)} cell identities shared with "
                         f"{args.reference_h5ad}; shift set is not identity-disjoint")
    print(f"disjointness OK: 0 shared ids, z5 n={len(z5_ids)}")

    # --- audit: gene order must match the frozen PCA exactly ---
    ex_path = os.path.join(args.manifest_root, "feature_pca.npz")
    ex = load_extractor(ex_path)
    ex_genes = [str(g) for g in ex["genes"]] if "genes" in ex else None
    if ex_genes is not None:
        if ex_genes != cells["genes"]:
            raise SystemExit("FATAL: gene order mismatch between z5 and frozen PCA")
        print("gene panel matches frozen PCA:", len(ex_genes), "genes")
    if cells["gene_ids_hash"] != json.load(
            open(os.path.join(args.manifest_root, "split_registry.json")))["gene_ids_hash"]:
        raise SystemExit("FATAL: gene_ids_hash differs from manifests_v0")

    pitch = base_pitch(cells["xy"])
    cells["pitch"] = pitch
    cells["diag"] = float(np.linalg.norm(cells["xy"].max(0) - cells["xy"].min(0)))

    os.makedirs(args.out_root, exist_ok=True)
    os.makedirs(os.path.join(args.out_root, "pairs"), exist_ok=True)

    # --- sample contiguous blocks without cell reuse (largest blocks first) ---
    used = np.zeros(len(cells["cell_ids"]), dtype=bool)
    all_idx = np.arange(len(cells["cell_ids"]))
    entries = []
    pair_counter = 0
    for n_cells in sorted(args.n_cells, reverse=True):
        for k in range(args.pairs_per_cell_count):
            allowed = all_idx[~used]
            if len(allowed) < n_cells:
                print(f"skip n={n_cells} k={k}: only {len(allowed)} unused cells left")
                continue
            from scipy.spatial import cKDTree
            rng = np.random.default_rng([args.seed, n_cells, k])
            anchor = int(rng.choice(allowed))
            kk = min(n_cells, len(allowed))
            d, _ = cKDTree(cells["xy"][allowed]).query(cells["xy"][anchor], k=kk)
            d = np.atleast_1d(d)
            order = np.argsort(d)[:n_cells]
            cell_idx = np.sort(np.asarray(allowed)[order])
            used[cell_idx] = True
            for fp in args.factor_pairs:
                f_fine, f_coarse = (int(x) for x in fp.split("-"))
                sim_seed = int(np.random.default_rng(
                    [args.seed, pair_counter]).integers(0, 2**31))
                pair_counter += 1
                pid = f"shift_n{n_cells}_f{f_fine}-{f_coarse}_k{k}_p{pair_counter:04d}"
                pair = build_nested_pair(cells, cell_idx, f_fine, f_coarse, sim_seed)
                pair["meta"].update({
                    "pair_id": pid, "split": "shift_val",
                    "n_cells_requested": int(n_cells),
                    "observation_relation": "shared_cells_sum",
                    "train_seed_scope": "pair-level"})
                out_dir = os.path.join(args.out_root, "pairs", pid)
                save_pair(pair, out_dir)
                entries.append({
                    "pair_id": pid, "split": "shift_val", "dir": out_dir,
                    "n_cells": int(pair["meta"]["n_source"]),
                    "f_fine": f_fine, "f_coarse": f_coarse,
                    "sim_seed": sim_seed,
                    "base_cell_ids_hash": pair["meta"]["base_cell_ids_hash"],
                    "observation_relation": "shared_cells_sum"})
            print(f"n={n_cells} k={k}: block of {len(cell_idx)} cells, "
                  f"{len(args.factor_pairs)} pairs built")
    if not entries:
        raise SystemExit("FATAL: no pairs built")

    with open(os.path.join(args.out_root, "shift_val.jsonl"), "w") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")

    json.dump({
        "cell_ids_hash": cells["cell_ids_hash"],
        "gene_ids_hash": cells["gene_ids_hash"],
        "slice_path": cells["path"], "pitch": pitch,
        "relation_to_manifests_v0": (
            "same seqFISH slice 1, different optical z-plane (z5 vs z2); "
            "cell identity strictly disjoint (audited 0 shared obs_names); "
            "NOT an independent tissue region — describe as 'identity-shifted "
            "validation set' in the paper"),
        "reference_h5ad": os.path.abspath(args.reference_h5ad),
        "frozen_pca_from": os.path.abspath(ex_path),
        "factors": args.factor_pairs,
        "n_pairs": len(entries),
        "cells_used": int(used.sum()),
    }, open(os.path.join(args.out_root, "split_registry.json"), "w"), indent=1)
    print(f"pairs: {len(entries)} -> {args.out_root}")


if __name__ == "__main__":
    main()
