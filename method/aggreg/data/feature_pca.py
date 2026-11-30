"""Frozen feature extractor: shared gene preprocessing + PCA (fallback base).

Fit ONCE on train-split source cells only; frozen params are saved with the
manifest and reused unchanged for every view (cells AND aggregated spots),
satisfying 'coarse features recomputed by the same frozen extractor'.
"""
from __future__ import annotations

import json
import os

import numpy as np
import scipy.sparse as sp

from .contracts import ids_hash


def fit_feature_extractor(counts_csr, n_components: int = 256, seed: int = 0):
    """library-normalize -> log1p -> center -> PCA. Returns frozen param dict."""
    X = np.asarray(counts_csr.todense(), dtype=np.float64)
    lib = X.sum(1)
    lib_t = float(np.median(lib[lib > 0])) if (lib > 0).any() else 1.0
    Xn = np.log1p(X / np.maximum(lib[:, None], 1e-9) * lib_t)
    mean = Xn.mean(0)
    Xc = Xn - mean
    try:
        from sklearn.decomposition import PCA
        pca = PCA(n_components=n_components, svd_solver="randomized",
                  random_state=seed).fit(Xc)
        components = pca.components_            # [D,G]
        mean_pca = pca.mean_
        # reconstruct from sklearn: features = (Xc - mean_pca) @ components.T
    except Exception:
        # deterministic SVD fallback (economy)
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        components = Vt[:n_components]
        mean_pca = np.zeros(Xc.shape[1])
    return {
        "lib_target": lib_t, "mean": mean, "mean_pca": mean_pca,
        "components": components, "n_components": int(components.shape[0]),
        "seed": int(seed),
    }


def transform_features(counts_csr, params) -> np.ndarray:
    """Apply the frozen extractor to any counts matrix (cells or spots)."""
    X = np.asarray(counts_csr.todense(), dtype=np.float64)
    lib = X.sum(1)
    Xn = np.log1p(X / np.maximum(lib[:, None], 1e-9) * params["lib_target"])
    Xc = Xn - params["mean"] - params["mean_pca"]
    Z = Xc @ params["components"].T
    return Z.astype(np.float32)


def save_extractor(params, genes, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path,
                        mean=params["mean"], mean_pca=params["mean_pca"],
                        components=params["components"],
                        lib_target=np.array([params["lib_target"]]))
    json.dump({"n_components": params["n_components"], "seed": params["seed"],
               "gene_ids_hash": ids_hash(genes), "n_genes_fit": int(len(genes))},
              open(path.replace(".npz", ".json"), "w"), indent=1)


def load_extractor(path: str):
    d = np.load(path)
    meta = json.load(open(path.replace(".npz", ".json")))
    return {
        "mean": d["mean"], "mean_pca": d["mean_pca"],
        "components": d["components"], "lib_target": float(d["lib_target"][0]),
        "n_components": meta["n_components"], "seed": meta["seed"],
        "gene_ids_hash": meta["gene_ids_hash"],
    }
