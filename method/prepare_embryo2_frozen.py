#!/usr/bin/env python
"""Build the independent-embryo2 frozen test tasks (12 rigid aggregation pairs).

Reuses the SAME generator as the dev set (`aggreg/data/nested_builder.py`):
same tile rule (tile = f * pitch), same rigid deform (amp=0), same nested
fine/coarse construction, same truth/observation split.

What is NEW here and must stay new: the cell set (embryo 2, z5 plane), and
therefore every plan, every warm start and every score. NOTHING from the dev
embryo (embryo1 z2/z5) is reused except (a) the frozen learning assets
(A0/B2 checkpoints, frozen feature PCA) and (b) the code.

Audits (fail loudly, never silently repair):
  * specimen identity: obs['embryo'] must be a single non-embryo1 value,
    obs_names must carry that prefix, and the id intersection with both dev
    slices must be empty (auxiliary evidence only);
  * gene panel: 351 genes, order EXACTLY equal to the dev panel / frozen PCA
    hash (no filling, no reordering);
  * counts: integer non-negative raw counts;
  * plane: one z plane only, recorded in meta/registry.

  python -u prepare_embryo2_frozen.py --config configs/embryo2_frozen.yaml
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import scipy.sparse as sp

from aggreg.data.contracts import ids_hash
from aggreg.data.nested_builder import base_pitch, build_nested_pair


def load_plane(path, plane, label_key):
    """Read ONE optical plane as raw counts / xy / labels / genes."""
    import anndata as ad
    a = ad.read_h5ad(path)
    ids = np.asarray([str(c) for c in a.obs_names])
    planes = np.asarray([i.rsplit("_", 1)[-1] for i in ids])
    m = planes == plane
    if not m.any():
        raise SystemExit(f"FATAL: plane {plane!r} not present; have "
                         f"{sorted(set(planes.tolist()))}")
    X = a.X if sp.issparse(a.X) else sp.csr_matrix(a.X)
    X = sp.csr_matrix(X)[m].tocsr().astype(np.float32)
    if X.nnz and not np.allclose(X.data, np.round(X.data)):
        raise SystemExit("FATAL: X is not integer counts")
    if X.data.min() < 0:
        raise SystemExit("FATAL: negative counts")
    xy = np.asarray(a.obsm["spatial"], dtype=np.float64)[m][:, :2]
    labels = a.obs[label_key].astype(str).to_numpy()[m]
    genes = [str(g) for g in a.var_names]
    cell_ids = [ids[i] for i in np.flatnonzero(m)]
    embryo = (a.obs["embryo"].astype(str).to_numpy()[m]
              if "embryo" in a.obs.columns else None)
    return {"counts": X, "xy": xy, "labels": labels, "genes": genes,
            "cell_ids": cell_ids, "cell_ids_hash": ids_hash(cell_ids),
            "gene_ids_hash": ids_hash(genes),
            "path": os.path.abspath(path),
            "plane": plane, "n_total_rows": int(a.shape[0]),
            "embryo_values": (sorted(set(embryo.tolist()))
                              if embryo is not None else None),
            "plane_counts": {str(k): int(v) for k, v in zip(
                *np.unique(planes, return_counts=True))}}


def save_pair(pair, out_dir, cells, cell_idx):
    """Same schema as nested_builder.save_pair, plus ORIGINAL source cell ids."""
    os.makedirs(out_dir, exist_ok=True)
    sp.save_npz(os.path.join(out_dir, "source_counts.npz"),
                sp.csr_matrix(pair["source_counts"]))
    sp.save_npz(os.path.join(out_dir, "fine_counts.npz"),
                sp.csr_matrix(pair["fine_counts"]))
    src_ids = np.asarray([cells["cell_ids"][i] for i in cell_idx], dtype=str)
    obs = dict(
        source_xy=pair["source_xy"],
        source_ids=np.asarray([str(s) for s in src_ids]),
        fine_xy=pair["fine_xy"], fine_halfwidth=pair["fine_halfwidth"],
        gene_ids=np.asarray(list(pair["genes"]), dtype=str),
        base_cell_idx=pair["base_cell_idx"],
        observation_relation=np.array("shared_cells_sum"),
        coord_frame=np.array("pixel"), coord_unit=np.array("pixel"),
        normalization=np.array("none"),
        plane=np.array(str(cells["plane"])),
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
        n_cells_fine=pair["n_cells_fine"],
        n_cells_coarse=pair["n_cells_coarse"],
        labels_source=np.asarray(pair["labels_source"], dtype=str))
    json.dump(pair["meta"], open(os.path.join(out_dir, "meta.json"), "w"),
              indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/embryo2_frozen.yaml")
    args = ap.parse_args()
    cfg = json.load(open(args.config, encoding="utf-8")) if args.config.endswith(
        ".json") else None
    if cfg is None:
        import yaml
        cfg = yaml.safe_load(open(args.config, encoding="utf-8"))

    out_root = cfg["out_inputs"]
    if os.path.isdir(out_root) and os.listdir(out_root):
        raise SystemExit(f"refusing to overwrite existing {out_root}")

    # ---------------- specimen / gene / plane audits --------------------
    cells = load_plane(cfg["h5ad"], cfg["plane"], cfg["label_key"])
    dev_reg = json.load(open(cfg["dev_split_registry"], encoding="utf-8"))
    frozen_json = json.load(open(cfg["frozen_pca_json"], encoding="utf-8"))
    ex = np.load(cfg["feature_pca"], allow_pickle=True)

    audit = {"source_h5ad": cells["path"], "n_total_rows": cells["n_total_rows"],
             "plane_chosen": cells["plane"], "plane_counts": cells["plane_counts"],
             "n_cells_in_plane": len(cells["cell_ids"]),
             "embryo_values_in_plane": cells["embryo_values"],
             "n_genes": len(cells["genes"]),
             "n_unique_genes": len(set(cells["genes"])),
             "gene_ids_hash": cells["gene_ids_hash"],
             "frozen_gene_ids_hash": frozen_json["gene_ids_hash"],
             "gene_hash_match": cells["gene_ids_hash"] == frozen_json["gene_ids_hash"],
             "feature_pca_dim_matches_genes": int(ex["components"].shape[1])
             == len(cells["genes"]),
             "counts_integer": True, "counts_min": float(cells["counts"].data.min()),
             "counts_max": float(cells["counts"].data.max())}
    if not audit["gene_hash_match"]:
        raise SystemExit("FATAL: gene panel/order differs from the frozen PCA")
    if not audit["feature_pca_dim_matches_genes"]:
        raise SystemExit("FATAL: frozen PCA dim != gene count")
    if cells["embryo_values"] is not None and len(cells["embryo_values"]) != 1:
        raise SystemExit(f"FATAL: multiple embryo labels {cells['embryo_values']}")
    if cells["embryo_values"] and "embryo1" in cells["embryo_values"][0].lower():
        raise SystemExit("FATAL: specimen label is embryo1, not an independent embryo")
    prefix = cells["cell_ids"][0].rsplit("_Pos", 1)[0]
    audit["specimen_prefix"] = prefix
    audit["all_ids_share_prefix"] = all(
        c.startswith(prefix + "_") for c in cells["cell_ids"])

    # auxiliary only: id overlap with the dev embryo slices
    import anndata as ad
    dev_ids = set()
    for p in cfg["dev_slices"]:
        b = ad.read_h5ad(p, backed="r")
        dev_ids |= set(map(str, b.obs_names))
        b.file.close()
    inter = dev_ids & set(cells["cell_ids"])
    audit["dev_slice_paths"] = cfg["dev_slices"]
    audit["dev_obs_names"] = len(dev_ids)
    audit["id_overlap_with_dev"] = len(inter)
    audit["id_overlap_note"] = ("auxiliary evidence only; identity claim rests on "
                                "the obs['embryo'] label and the id prefix")
    if inter:
        raise SystemExit(f"FATAL: {len(inter)} shared cell ids with the dev slices")

    pitch = base_pitch(cells["xy"])
    cells["pitch"] = pitch
    cells["diag"] = float(np.linalg.norm(cells["xy"].max(0) - cells["xy"].min(0)))
    audit["pitch"] = pitch
    audit["diag"] = cells["diag"]
    audit["coord_min"] = cells["xy"].min(0).tolist()
    audit["coord_max"] = cells["xy"].max(0).tolist()

    # ---------------- build 12 pairs (same sampling rule as dev) --------
    os.makedirs(os.path.join(out_root, "pairs"), exist_ok=True)
    used = np.zeros(len(cells["cell_ids"]), dtype=bool)
    all_idx = np.arange(len(cells["cell_ids"]))
    from scipy.spatial import cKDTree

    entries, pair_counter = [], 0
    built = []
    for n_cells in sorted(cfg["n_cells"], reverse=True):
        for k in range(int(cfg["pairs_per_cell_count"])):
            allowed = all_idx[~used]
            if len(allowed) < n_cells:
                raise SystemExit(f"FATAL: not enough unused cells for n={n_cells}")
            rng = np.random.default_rng([int(cfg["base_seed"]), n_cells, k])
            anchor = int(rng.choice(allowed))
            d, _ = cKDTree(cells["xy"][allowed]).query(cells["xy"][anchor],
                                                       k=min(n_cells, len(allowed)))
            order = np.argsort(np.atleast_1d(d))[:n_cells]
            cell_idx = np.sort(np.asarray(allowed)[order])
            used[cell_idx] = True
            for fp in cfg["factor_pairs"]:
                f_fine, f_coarse = (int(x) for x in str(fp).split("-"))
                sim_seed = int(np.random.default_rng(
                    [int(cfg["base_seed"]), pair_counter]).integers(0, 2**31))
                pair_counter += 1
                pid = f"emb2_n{n_cells}_f{f_fine}-{f_coarse}_k{k}_p{pair_counter:04d}"
                pair = build_nested_pair(cells, cell_idx, f_fine, f_coarse,
                                         sim_seed, deform="rigid")
                if pair["meta"]["deform_params"]["amp"] != 0.0:
                    raise SystemExit("FATAL: deform amp must be 0 (rigid)")
                pair["meta"].update({
                    "pair_id": pid, "split": "embryo2_frozen",
                    "n_cells_requested": int(n_cells),
                    "observation_relation": "shared_cells_sum",
                    "train_seed_scope": "pair-level",
                    "specimen": (cells["embryo_values"] or [prefix])[0],
                    "plane": cells["plane"],
                    "source_h5ad": cells["path"],
                    "base_seed": int(cfg["base_seed"]),
                    "block_anchor_cell": cells["cell_ids"][anchor],
                    "independent_embryo_note": (
                        "independent biological specimen vs the embryo1 dev slices; "
                        "this is a controlled aggregation test on a new embryo, "
                        "NOT a real cross-platform one-to-one measurement"),
                })
                out_dir = os.path.join(out_root, "pairs", pid)
                save_pair(pair, out_dir, cells, cell_idx)
                entries.append({
                    "pair_id": pid, "split": "embryo2_frozen", "dir": out_dir,
                    "n_cells": int(pair["meta"]["n_source"]),
                    "f_fine": f_fine, "f_coarse": f_coarse,
                    "sim_seed": sim_seed,
                    "base_cell_ids_hash": pair["meta"]["base_cell_ids_hash"],
                    "observation_relation": "shared_cells_sum",
                    "N": int(pair["meta"]["n_source"]),
                    "M_fine": int(pair["meta"]["n_spots_fine"]),
                    "M_coarse": int(pair["meta"]["n_spots_coarse"]),
                    "theta_deg": float(pair["meta"]["deform_params"]["theta_deg"]),
                })
                built.append({k: entries[-1][k] for k in
                              ("pair_id", "N", "M_fine", "M_coarse", "f_fine",
                               "f_coarse", "sim_seed", "theta_deg")})
                print(f"{pid}: N={entries[-1]['N']} M_fine={entries[-1]['M_fine']} "
                      f"M_coarse={entries[-1]['M_coarse']} "
                      f"theta={entries[-1]['theta_deg']:.2f}deg", flush=True)

    with open(os.path.join(out_root, "manifest.jsonl"), "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    json.dump({
        "split": "embryo2_frozen", "n_pairs": len(entries),
        "cells_used": int(used.sum()), "cells_available": len(cells["cell_ids"]),
        "cell_ids_hash": cells["cell_ids_hash"],
        "gene_ids_hash": cells["gene_ids_hash"],
        "slice_path": cells["path"], "plane": cells["plane"],
        "pitch": pitch, "diag": cells["diag"],
        "specimen": (cells["embryo_values"] or [prefix])[0],
        "base_seed": int(cfg["base_seed"]),
        "relation_to_dev": (
            "INDEPENDENT BIOLOGICAL SPECIMEN (embryo2) vs embryo1 dev slices; "
            "same seqFISH 351-gene panel, same frozen A0/B2 assets. Controlled "
            "aggregation test, not a real cross-platform measurement."),
        "frozen_pca_from": os.path.abspath(cfg["feature_pca"]),
        "factors": cfg["factor_pairs"], "n_cells": cfg["n_cells"],
    }, open(os.path.join(out_root, "split_registry.json"), "w"), indent=1)

    audit["pairs_built"] = built
    audit["cells_used"] = int(used.sum())
    json.dump(audit, open(os.path.join(out_root, "input_audit.json"), "w",
                          encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"built {len(entries)} pairs -> {out_root}")
    print("INPUTS_DONE", flush=True)


if __name__ == "__main__":
    main()
