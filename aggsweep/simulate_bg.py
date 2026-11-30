#!/usr/bin/env python
"""simulate.py + background counts (epsilon sweep).

Identical to simulate.py except: after B's counts are aggregated (and thinned),
each B spot receives background counts

    n_bg_s = round(eps * sum_g Xb[s,g])          (eps in [0,1))
    bg_s   ~ Multinomial(n_bg_s, p_gene)          p_gene = A's global gene frequency

Integer counts only; the original counts are untouched (bg is added on top).
eps = 0 skips the block entirely and uses a separate RNG, so eps=0 output is
bitwise identical to simulate.py.

meta.json additionally records: bg_eps, bg_seed (component list), bg_total_counts.
"""
import argparse, json, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
from scipy.spatial import cKDTree

BG_SEED = 424242


def load(path, label_key, n_cells):
    a = ad.read_h5ad(path)
    X = a.X if sp.issparse(a.X) else sp.csr_matrix(a.X)
    X = X.tocsr().astype(np.float32)
    if X.nnz and not np.allclose(X.data, np.round(X.data)):
        sys.exit("X is not integer counts. Aggregation is a SUM, so raw counts are required.")
    xy = np.asarray(a.obsm["spatial"], dtype=float)[:, :2]
    labels = a.obs[label_key].astype(str).to_numpy()
    if n_cells and n_cells < len(xy):  # spatial crop around the centre: keeps density
        c = np.median(xy, axis=0)
        keep = np.argsort(((xy - c) ** 2).sum(1))[:n_cells]
        keep.sort()
        X, xy, labels = X[keep], xy[keep], labels[keep]
        print(f"spatial crop: kept {n_cells} cells nearest to the centre (density preserved)")
    return X, xy, labels, a.var_names.to_numpy()


def base_pitch(xy):
    d, _ = cKDTree(xy).query(xy, k=2)
    d = d[:, 1]
    return float(np.median(d[d > 0]))


def aggregate(xy, tile, rng):
    off = rng.uniform(0, tile, 2)
    mn = xy.min(0) - off
    ij = np.floor((xy - mn) / tile).astype(np.int64)
    w = ij[:, 1].max() + 1
    uniq, spot = np.unique(ij[:, 0] * w + ij[:, 1], return_inverse=True)
    cen = mn + (np.stack([uniq // w, uniq % w], 1) + 0.5) * tile
    return spot, cen


def majority(spot, labels, ns):
    m = (pd.DataFrame({"s": spot, "l": labels}).groupby(["s", "l"]).size()
         .reset_index(name="n").sort_values(["s", "n"], ascending=[True, False])
         .drop_duplicates("s").sort_values("s"))
    assert len(m) == ns
    return m["l"].to_numpy()


def make_deform(kind, xy, rng):
    mn = xy.min(0)
    L = float((xy.max(0) - mn).max())
    c = xy.mean(0)
    th = np.deg2rad(rng.uniform(-20, 20))
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    t = rng.uniform(-0.05, 0.05, 2) * L
    ph = rng.uniform(0, 2 * np.pi, 2)
    amp = 0.03 * L

    def T(p):
        q = (p - c) @ R.T + c + t
        if kind == "mild":
            u = (q - mn) / L
            q = q + amp * np.stack([np.sin(2 * np.pi * u[:, 1] + ph[0]),
                                    np.sin(2 * np.pi * u[:, 0] + ph[1])], 1)
        return q
    return T, dict(theta_deg=float(np.rad2deg(th)), t=t.tolist(), amp=amp if kind == "mild" else 0.0)


def background(n_bg, p_gene, rng):
    """Sparse (n_spots x n_genes) integer background drawn from Multinomial(n_bg_s, p_gene)."""
    ns, ng = len(n_bg), len(p_gene)
    tot = int(n_bg.sum())
    if tot == 0:
        return sp.csr_matrix((ns, ng), dtype=np.float32)
    cs = np.cumsum(p_gene)
    cs /= cs[-1]
    u = rng.random(tot)
    g = np.searchsorted(cs, u, side="right")
    g = np.minimum(g, ng - 1)
    s = np.repeat(np.arange(ns, dtype=np.int64), n_bg)
    M = sp.coo_matrix((np.ones(tot, np.float32), (s, g)), shape=(ns, ng)).tocsr()
    return M


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label-key", required=True)
    p.add_argument("--n-cells", type=int, default=0, help="0 = all cells; otherwise spatial crop")
    p.add_argument("--factors", type=float, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--deforms", nargs="+", default=["rigid", "mild"], choices=["rigid", "mild"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--same-res", action="store_true")
    p.add_argument("--thin", type=float, default=1.0)
    p.add_argument("--bg-eps", type=float, default=0.0,
                   help="background mass = eps * spot's true total counts; eps=0 -> bitwise identical to simulate.py")
    p.add_argument("--bg-seed", type=int, default=BG_SEED)
    a = p.parse_args()
    if a.bg_eps < 0:
        sys.exit("--bg-eps must be >= 0")

    X, xy, labels, genes = load(a.input, a.label_key, a.n_cells)
    n = len(xy)
    pitch = base_pitch(xy)
    diag = float(np.linalg.norm(xy.max(0) - xy.min(0)))
    p_gene = np.asarray(X.sum(0)).ravel().astype(np.float64)
    p_gene = p_gene / p_gene.sum()
    print(f"{n} cells x {X.shape[1]} genes | base pitch = {pitch:.5g} | bbox diag = {diag:.5g} | eps = {a.bg_eps}")
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for f in a.factors:
        tile = f * pitch
        for s in a.seeds:
            rng = np.random.default_rng([s, int(f * 1000)])
            spot, cen = aggregate(xy, tile, rng)
            ns = len(cen)
            S = sp.csr_matrix((np.ones(n, np.float32), (spot, np.arange(n))), shape=(ns, n))
            Xb = (S @ X).tocsr().astype(np.float32)
            if a.thin < 1.0:
                Xb.data = rng.binomial(Xb.data.astype(np.int64), a.thin).astype(np.float32)
                Xb.eliminate_zeros()
            bg_tot = 0
            if a.bg_eps > 0:
                rng_bg = np.random.default_rng([s, int(f * 1000), int(a.bg_seed)])
                T_s = np.asarray(Xb.sum(1)).ravel().astype(np.float64)
                n_bg = np.round(a.bg_eps * T_s).astype(np.int64)
                bg = background(n_bg, p_gene, rng_bg)
                Xb = (Xb + bg).tocsr().astype(np.float32)
                bg_tot = int(n_bg.sum())
                print(f"   bg: eps={a.bg_eps} total={bg_tot} mean/spot={n_bg.mean():.1f}")
            cnt = np.bincount(spot, minlength=ns)
            maj = majority(spot, labels, ns)
            if a.same_res:
                spotA, cenA = aggregate(xy, tile, np.random.default_rng([s, int(f * 1000), 99]))
                nsA = len(cenA)
                SA = sp.csr_matrix((np.ones(n, np.float32), (spotA, np.arange(n))), shape=(nsA, n))
                XA = (SA @ X).tocsr().astype(np.float32)
                cntA = np.bincount(spotA, minlength=nsA)
                majA = majority(spotA, labels, nsA)
                a_xy, a_lab = cenA, majA
                spot_of_a = cKDTree(cen).query(cenA)[1]
                print(f"   same-res control: A has {nsA} spots ({cntA.mean():.1f} cells/spot)")
            else:
                a_xy, a_lab, spot_of_a = xy, labels, spot
            print(f"factor {f:g} seed {s}: tile {tile:.4g} -> {ns} spots, "
                  f"{cnt.mean():.1f} cells/spot (median {np.median(cnt):.0f})")
            for kind in a.deforms:
                T, dp = make_deform(kind, xy, np.random.default_rng([s, int(f * 1000), 7]))
                gt, b_xy = T(a_xy), T(cen)
                d = os.path.join(a.out, f"f{f:g}_{kind}_s{s}")
                os.makedirs(d, exist_ok=True)
                B = ad.AnnData(X=Xb.copy(),
                               obs=pd.DataFrame({"n_cells": cnt, "label": pd.Categorical(maj)},
                                                index=[f"spot{i}" for i in range(ns)]),
                               var=pd.DataFrame(index=genes))
                B.obsm["spatial"] = b_xy
                B.write_h5ad(os.path.join(d, "B.h5ad"), compression="lzf")
                if a.same_res:
                    A = ad.AnnData(X=XA.copy(),
                                   obs=pd.DataFrame({"n_cells": cntA, "label": pd.Categorical(majA)},
                                                    index=[f"aspot{i}" for i in range(nsA)]),
                                   var=pd.DataFrame(index=genes))
                    A.obsm["spatial"] = cenA
                    A.write_h5ad(os.path.join(d, "A.h5ad"), compression="lzf")
                np.savez(os.path.join(d, "truth.npz"), a_xy=a_xy, a_label=np.asarray(a_lab).astype(str), gt=gt,
                         spot_of_cell=spot_of_a, b_xy=b_xy, b_label=np.asarray(maj).astype(str), tile=tile,
                         diag=diag, pitch=pitch)
                meta = dict(input=os.path.abspath(a.input), label_key=a.label_key, factor=f, deform=kind,
                            seed=s, same_res=a.same_res, tile=tile, pitch=pitch, diag=diag, n_cells=n, n_spots=ns,
                            cells_per_spot_mean=float(cnt.mean()),
                            cells_per_spot_median=float(np.median(cnt)), thin=a.thin, deform_params=dp,
                            bg_eps=a.bg_eps,
                            bg_seed=[s, int(f * 1000), int(a.bg_seed)],
                            bg_total_counts=bg_tot)
                json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
                rows.append({k: meta[k] for k in ["factor", "deform", "seed", "tile", "n_spots",
                                                  "cells_per_spot_mean", "cells_per_spot_median",
                                                  "bg_eps", "bg_total_counts"]} | {"dir": d})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "manifest.csv"), index=False)
    print("wrote", len(rows), "runs ->", a.out)


if __name__ == "__main__":
    main()
