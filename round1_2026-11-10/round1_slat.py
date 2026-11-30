#!/usr/bin/env python
"""Round 1 (2026-11-10): SLAT quality-prior wrapper -- answers Question 1.

Spec-fixed scope: seqFISH z2, factors {1,4,8}, rigid only, seeds {0,1,2},
mass settings U (q uniform) / O (q prop. n_cells) / R (same-resolution control,
q uniform), main criterion = no-smooth.  Third-party source NOT modified: the
quality prior is injected through a wrapper matcher

    score_ij = cos_ij + lam * log(q_j),   match(A cell i) = argmax_j score_ij

where cos_ij is computed exactly like the official spatial_match (faiss Flat
inner product on L2-normalised float32 embeddings).  With lam=0 and q uniform
this reduces to the official no-smooth matcher (unit test (a) verifies
bit-identity).

Outputs: preds/round1_2026-11-10/<set>/<run>/pred_slat_<setting>.npy
         + pred_meta_slat_<setting>.json sidecar + embd cache npz.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

import anndata as ad
import faiss
import numpy as np
import scipy.sparse as sp
import torch

from scSLAT.model import Cal_Spatial_Net, load_anndatas, run_SLAT, spatial_match

# ---------------------------------------------------------------- wrapper ----


def official_cosine_ranks(embdA, embdB):
    """Exactly the official spatial_match retrieval step (scSLAT.model.utils,
    smooth=False path): faiss Flat IP on L2-normalised float32 embeddings.
    Returns (s, o): s[i, r] = r-th largest cosine for A cell i (DESCENDING),
    o[i, r] = the B-spot index achieving it.  NB: s is rank-ordered, NOT
    indexed by spot id."""
    embd0_np = embdA.detach().cpu().numpy() if torch.is_tensor(embdA) else np.asarray(embdA)
    embd1_np = embdB.detach().cpu().numpy() if torch.is_tensor(embdB) else np.asarray(embdB)
    embd0_np = embd0_np.copy().astype("float32")
    embd1_np = embd1_np.copy().astype("float32")
    faiss.normalize_L2(embd0_np)
    faiss.normalize_L2(embd1_np)
    index = faiss.index_factory(embd1_np.shape[1], "Flat", faiss.METRIC_INNER_PRODUCT)
    index.add(embd1_np)
    s, o = index.search(embd0_np, embd1_np.shape[0])
    s = np.where(np.isfinite(s), s, -np.inf)
    return s, o


def quality_match(embdA, embdB, q, lam):
    """Wrapper matcher: score_ij = cos_ij + lam*log(q_j); argmax per A cell.
    Implemented in faiss rank space: score[i, r] = s[i, r] + lam*log(q[o[i, r]]),
    best = o[i, argmax_r].  lam=0 with any q reduces exactly to the official
    no-smooth matcher (best = o[:, 0]).
    q must be a normalised positive probability vector over B spots."""
    q = np.asarray(q, dtype=np.float64)
    assert abs(q.sum() - 1.0) < 1e-9, "q must sum to 1"
    assert np.all(q > 0) and np.all(np.isfinite(q)), "q must be positive/finite"
    s, o = official_cosine_ranks(embdA, embdB)
    score = s + lam * np.log(q)[o]
    r = score.argmax(1)
    nA = s.shape[0]
    return o[np.arange(nA), r].astype(int)


def mass_q(B, setting):
    """B-side quality vector q (sums to 1)."""
    nB = B.n_obs
    if setting == "U":
        q = np.full(nB, 1.0 / nB)
    elif setting == "O":
        nc = np.asarray(B.obs["n_cells"], dtype=np.float64)
        assert np.all(nc > 0)
        q = nc / nc.sum()
    else:
        raise ValueError(setting)
    return q


# ------------------------------------------------------------- unit tests ----


def unit_tests():
    ok = {}
    # (b) random small sample: score ordering matches hand computation
    rng = np.random.default_rng(7)
    EA = rng.normal(size=(5, 8)).astype(np.float32)
    EB = rng.normal(size=(4, 8)).astype(np.float32)
    q = np.array([0.1, 0.2, 0.3, 0.4])
    lam = 0.7
    na = EA / np.linalg.norm(EA, axis=1, keepdims=True)
    nb = EB / np.linalg.norm(EB, axis=1, keepdims=True)
    manual = (na @ nb.T).astype(np.float64) + lam * np.log(q)[None, :]
    got = quality_match(torch.tensor(EA), torch.tensor(EB), q, lam)
    ok["b_manual_argmax"] = bool(np.array_equal(got, manual.argmax(1)))
    # hand-computed first row, fully explicit
    e0 = EA[0] / np.linalg.norm(EA[0])
    hand = []
    for j in range(4):
        e1 = EB[j] / np.linalg.norm(EB[j])
        hand.append(float(e0 @ e1) + lam * np.log(q[j]))
    ok["b_hand_row0"] = bool(int(np.argmax(hand)) == got[0])
    # (c) q normalised, no NaN/inf
    qO = mass_q(ad.AnnData(obs={"n_cells": [3.0, 1.0, 6.0]}), "O")
    ok["c_sum1"] = bool(abs(qO.sum() - 1.0) < 1e-12)
    ok["c_finite"] = bool(np.all(np.isfinite(qO)) and np.all(qO > 0))
    ok["all"] = all(ok.values())
    return ok


# ------------------------------------------------------------------ data -----


def load_pair(run_dir, input_path):
    B0 = ad.read_h5ad(os.path.join(run_dir, "B.h5ad"))
    a_path = os.path.join(run_dir, "A.h5ad")
    src = "A.h5ad" if os.path.exists(a_path) else "--input"
    AA = ad.read_h5ad(a_path) if os.path.exists(a_path) else ad.read_h5ad(input_path)
    common, ia, ib = np.intersect1d(np.asarray(AA.var_names), np.asarray(B0.var_names),
                                    assume_unique=False, return_indices=True)
    A = ad.AnnData(X=sp.csr_matrix(AA.X, dtype=np.float32)[:, ia])
    A.var_names = common
    A.obsm["spatial"] = np.asarray(AA.obsm["spatial"], dtype=np.float64)
    B = ad.AnnData(X=sp.csr_matrix(B0.X, dtype=np.float32)[:, ib])
    B.var_names = common
    B.obsm["spatial"] = np.asarray(B0.obsm["spatial"], dtype=np.float64)
    B.obs["n_cells"] = np.asarray(B0.obs["n_cells"], dtype=np.float64)
    return A, B, src


def embeddings(A, B, seed, cache_path):
    if os.path.exists(cache_path):
        z = np.load(cache_path)
        return z["eA"], z["eB"], "cached"
    np.random.seed(seed)
    torch.manual_seed(seed)
    Cal_Spatial_Net(A, k_cutoff=10, model="KNN")
    Cal_Spatial_Net(B, k_cutoff=10, model="KNN")
    edges, features = load_anndatas([A, B], feature="DPCA", check_order=False)
    eA, eB, _t = run_SLAT(features, edges)
    eA = (eA.detach().cpu().numpy() if torch.is_tensor(eA) else np.asarray(eA)).astype(np.float32)
    eB = (eB.detach().cpu().numpy() if torch.is_tensor(eB) else np.asarray(eB)).astype(np.float32)
    np.savez_compressed(cache_path, eA=eA, eB=eB)
    return eA, eB, "computed"


# ------------------------------------------------------------------ main -----


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", required=True,
                   choices=["f1", "f4", "f8", "same_f4", "same_f8"])
    p.add_argument("--runs-root", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--pred-dir", required=True)
    p.add_argument("--lam", type=float, default=0.3)
    p.add_argument("--seed-suffix", default="")
    a = p.parse_args()

    script_sha = hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:16]
    cmdline = " ".join(sys.argv)

    if a.group == "f1":
        runs = [f"f1_rigid_s{s}" for s in (0, 1, 2)]
        settings = ["U"]                      # q uniform: lam-independent
    elif a.group == "f4":
        runs = [f"f4_rigid_s{s}" for s in (0, 1, 2)]
        settings = ["U", "O"]
    elif a.group == "f8":
        runs = [f"f8_rigid_s{s}" for s in (0, 1, 2)]
        settings = ["U", "O", "O_lam1"]
    else:  # same-resolution controls
        f = a.group.split("_")[1]
        runs = [f"{f}_rigid_s{s}" for s in (0, 1, 2)]
        settings = ["U"]

    # unit tests (b), (c) first -- hard stop on failure
    ut = unit_tests()
    print("UNIT_TESTS", json.dumps(ut), flush=True)
    if not ut["all"]:
        raise SystemExit("STOP: unit tests failed")

    unit_a_done = False
    for run in runs:
        d = os.path.join(a.runs_root, run)
        out_dir = os.path.join(a.pred_dir, run)
        os.makedirs(out_dir, exist_ok=True)
        meta = json.load(open(os.path.join(d, "meta.json")))
        seed = int(meta["seed"])
        T = np.load(os.path.join(d, "truth.npz"))
        gt, diag = T["gt"], float(T["diag"])

        t0 = time.time()
        A, B, src = load_pair(d, a.input)
        eA, eB, emb_src = embeddings(A, B, seed, os.path.join(out_dir, "embd_cache.npz"))
        t_emb = time.time() - t0
        bxy = np.asarray(B.obsm["spatial"], dtype=np.float64)
        b_std = float(np.linalg.norm(bxy.std(0)))

        # unit test (a): lam=0, q uniform must equal official no-smooth matcher
        if not unit_a_done:
            n_zeroB = int((np.linalg.norm(eB, axis=1) == 0).sum())
            n_zeroA = int((np.linalg.norm(eA, axis=1) == 0).sum())
            official_best, _, _ = spatial_match([torch.tensor(eB), torch.tensor(eA)],
                                                adatas=[B, A], reorder=False, smooth=False)
            official_best = np.asarray(official_best).astype(int)
            ours = quality_match(torch.tensor(eA), torch.tensor(eB),
                                 np.full(B.n_obs, 1.0 / B.n_obs), 0.0)
            n_mismatch = int((official_best != ours).sum())
            print(f"UNIT_TEST_A {run} mismatches={n_mismatch}/{A.n_obs} "
                  f"zero_norm_A={n_zeroA} zero_norm_B={n_zeroB}", flush=True)
            if n_mismatch > 0:
                raise SystemExit("STOP: unit test (a) failed")
            unit_a_done = True

        for setting in settings:
            lam = 1.0 if setting == "O_lam1" else a.lam
            q = mass_q(B, "O" if setting.startswith("O") else "U")
            name = "slat_R" if a.group.startswith("same_") else "slat_" + setting
            out = os.path.join(out_dir, f"pred_{name}.npy")
            if os.path.exists(out):
                print(f"skip {run}/{name} (exists)", flush=True)
                continue
            tm = time.time()
            best = quality_match(torch.tensor(eA), torch.tensor(eB), q, lam)
            pred = bxy[best]
            np.save(out, pred.astype(np.float64))
            # collapse check + inline metrics
            std_ratio = float(np.linalg.norm(pred.std(0)) / b_std)
            n_unique = int(len(np.unique(pred, axis=0)))
            err = np.linalg.norm(pred - gt, axis=1) / diag
            met = dict(nTRE=float(err.mean()), nTRE_med=float(np.median(err)),
                       PCKabs=float((err < 0.01).mean()),
                       std_ratio=std_ratio, n_unique=n_unique,
                       collapsed=bool(std_ratio < 0.1 or n_unique < 5))
            sidecar = dict(method=name, setting=setting, lam=lam,
                           q=("uniform 1/N" if setting == "U" else "n_cells/sum(n_cells)"),
                           mass=("uniform" if setting == "U" else "oracle n_cells"),
                           coord_scale="n/a (SLAT uses raw coordinates, no rescaling)",
                           alpha=None, n_hvg=None,
                           input=os.path.abspath(a.input), run=run, src=src,
                           factor=meta.get("factor"), deform=meta.get("deform"),
                           seed=seed, slat_training_seed=seed,
                           group=a.group, embd_src=emb_src, embd_time_s=round(t_emb, 1),
                           match_time_s=round(time.time() - tm, 2),
                           nA=int(A.n_obs), nB=int(B.n_obs),
                           wrapper="quality_match: argmax_j(cos_ij + lam*log(q_j)), "
                                   "cosine via faiss Flat IP on L2-normed float32 "
                                   "(identical to scSLAT.model.utils.spatial_match "
                                   "smooth=False path)",
                           metrics=met,
                           script_sha256_16=script_sha, argv=cmdline,
                           written_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
            with open(os.path.join(out_dir, f"pred_meta_{name}.json"), "w") as fh:
                json.dump(sidecar, fh, indent=1)
            print(f"{run:>16s} {setting:>7s} f={meta['factor']} s={seed} "
                  f"nTRE={met['nTRE']:.4f} med={met['nTRE_med']:.4f} "
                  f"ratio={std_ratio:.3f} uniq={n_unique} "
                  f"emb={t_emb:.0f}s match={time.time()-tm:.1f}s", flush=True)


if __name__ == "__main__":
    main()
