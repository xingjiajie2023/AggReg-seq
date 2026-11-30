#!/usr/bin/env python
"""Write outputs/embryo2_frozen/lock_record.json BEFORE any model is run.

Freezes: the 12 new tasks, their seeds, the learning-asset hashes, the five
group configurations, the Spateo output contract, the scoring rule and the
code hashes. Must be written and left untouched once the runs start.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys

import yaml


def sha16(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()[:16]


def main():
    cfg = yaml.safe_load(open("configs/embryo2_frozen.yaml", encoding="utf-8"))
    inputs = cfg["out_inputs"]
    man = os.path.join(inputs, "manifest.jsonl")
    entries = [json.loads(l) for l in open(man, encoding="utf-8") if l.strip()]
    audit = json.load(open(os.path.join(inputs, "input_audit.json"),
                           encoding="utf-8"))
    reg = json.load(open(os.path.join(inputs, "split_registry.json"),
                         encoding="utf-8"))
    rec = {
        "protocol": cfg["protocol"], "frozen": True,
        "created_for": "independent embryo2 frozen test (5 groups)",
        "device": "cuda:0 (aggreg_venv)" if os.environ.get("CUDA_VISIBLE_DEVICES")
                  is None else os.environ["CUDA_VISIBLE_DEVICES"],
        "python": platform.python_version(),
        "specimen": {"source_h5ad": audit["source_h5ad"],
                     "plane": audit["plane_chosen"],
                     "embryo_label": audit["embryo_values_in_plane"],
                     "n_cells_in_plane": audit["n_cells_in_plane"],
                     "id_overlap_with_dev": audit["id_overlap_with_dev"],
                     "gene_hash_match": audit["gene_hash_match"],
                     "gene_ids_hash": audit["gene_ids_hash"]},
        "generator": {"code": "aggreg/data/nested_builder.py (unchanged)",
                      "deform": "rigid", "deform_amp": 0.0,
                      "base_seed": cfg["base_seed"],
                      "n_cells": cfg["n_cells"],
                      "pairs_per_cell_count": cfg["pairs_per_cell_count"],
                      "factor_pairs": cfg["factor_pairs"],
                      "pitch": reg["pitch"], "diag": reg["diag"],
                      "cells_used": reg["cells_used"]},
        "tasks": entries,
        "frozen_assets": {
            "model_ckpt": cfg["model_ckpt"], "model_sha16": sha16(cfg["model_ckpt"]),
            "head_ckpt": cfg["head_ckpt"], "head_sha16": sha16(cfg["head_ckpt"]),
            "head_mode": cfg["head_mode"],
            "feature_pca": cfg["feature_pca"],
            "feature_pca_sha16": sha16(cfg["feature_pca"]),
            "p5_config": cfg["p5_config"],
            "p5_config_sha16": sha16(cfg["p5_config"]),
            "retrained_this_round": False},
        "groups": {
            "R2": {"chain": "PCA-MNN I0 -> G3 upstream (B2 + robust affine + "
                            "pose anchor 0.1) -> freeze plan -> 5-step rigid refit",
                   "g3_lambda_anchor": cfg["g3_upstream"]["lambda_anchor"],
                   "rigid_lambda_anchor": cfg["robust"]["lambda_anchor"],
                   "rigid_iter": cfg["robust"]["n_iter"]},
            "R1": {"chain": "A0+P3+B2 (G0 path) -> freeze plan -> same rigid refit",
                   "rigid_lambda_anchor": cfg["robust"]["lambda_anchor"]},
            "C0": {"chain": "A0+P3 with B2 residual forced to 0 -> freeze plan -> "
                            "same rigid refit",
                   "b2_used": False},
            "I0": {"chain": "CP10K+log1p -> joint PCA(30) -> cosine MNN(1) -> "
                            "rigid best_fit_transform",
                   "plan": None},
            "Spateo": {"chain": cfg["spateo"]["entry"],
                       "driver": "run_spateo_embryo2.py (unmodified run_method.py)",
                       "mode": cfg["spateo"]["mode"],
                       "dissimilarity": cfg["spateo"]["dissimilarity"],
                       "max_iter": cfg["spateo"]["max_iter"],
                       "env": cfg["spateo"]["env"],
                       "output_fields": ["spateo_align_spatial.npy (A->B coords)",
                                         "spateo_morpho_plan.npy (native matrix, "
                                         "kept but NOT treated as a Pi plan)",
                                         "result.json (status, scores, timing)"],
                       "plan_metrics": "NA (matrix is not a Pi-convention plan)"}},
        "scoring": {"reference": "eval_p3.py::ntre",
                    "D": "NEW pair meta.json::diag (per pair)",
                    "cells": "all N source cells",
                    "per_task_average": "unweighted mean over the 12 tasks",
                    "plan_acc": "only for groups with a legal Pi plan "
                                "(R1/C0/R2); NA for I0 and Spateo",
                    "geom_acc": "nearest observable fine-spot centre, identical "
                                "rule for all five groups",
                    "truth_access": "eval_embryo2_frozen.py only"},
        "code_sha16": {f: sha16(f) for f in
                       ["prepare_embryo2_frozen.py", "run_embryo2_frozen.py",
                        "eval_embryo2_frozen.py", "run_spateo_embryo2.py",
                        "configs/embryo2_frozen.yaml",
                        "aggreg/geometry_refine.py", "aggreg/p5_inference.py",
                        "aggreg/p3_inference.py", "aggreg/data/nested_builder.py"]},
        "not_done_this_round": ["retraining", "parameter search", "seed1/2",
                                "new ablations", "reuse of dev plans"],
        "python_executable": sys.executable,
    }
    p = os.path.join(cfg["out_root"], "lock_record.json")
    json.dump(rec, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"lock written -> {p} ({len(entries)} tasks)")


if __name__ == "__main__":
    main()
