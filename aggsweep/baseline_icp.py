#!/usr/bin/env python
"""Coordinate-only rigid ICP (floor reference; ignores expression entirely).

Multi-start (rotations every 15 deg) trimmed ICP from A's cells to B's spot centres.
Writes <run>/pred_icp.npy : (n_cells, 2) predicted position of every A cell in B's frame.
"""
import argparse, glob, os
import numpy as np
from scipy.spatial import cKDTree


def kabsch(P, Q):
    cp, cq = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cp).T @ (Q - cq))
    D = np.diag([1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, cq - R @ cp


def run_icp(A, B, tree, R, t, iters=40, trim=0.8):
    k = int(trim * len(A))
    for _ in range(iters):
        d, idx = tree.query(A @ R.T + t)
        sel = np.argsort(d)[:k]
        R, t = kabsch(A[sel], B[idx[sel]])
    d, _ = tree.query(A @ R.T + t)
    return R, t, np.sort(d)[:k].mean()


def align(A, B, n_sub=3000):
    rng = np.random.default_rng(0)
    As = A[rng.choice(len(A), min(n_sub, len(A)), replace=False)]
    tree = cKDTree(B)
    cA, cB = As.mean(0), B.mean(0)
    best = None
    for deg in range(0, 360, 15):
        th = np.deg2rad(deg)
        R0 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        R, t, sc = run_icp(As, B, tree, R0, cB - R0 @ cA)
        if best is None or sc < best[2]:
            best = (R, t, sc)
    return best[0], best[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", required=True, help="output dir of simulate.py")
    a = p.parse_args()
    dirs = sorted(os.path.dirname(f) for f in glob.glob(os.path.join(a.runs, "*", "truth.npz")))
    for d in dirs:
        T = np.load(os.path.join(d, "truth.npz"))
        R, t = align(T["a_xy"], T["b_xy"])
        np.save(os.path.join(d, "pred_icp.npy"), T["a_xy"] @ R.T + t)
        print("icp", os.path.basename(d))


if __name__ == "__main__":
    main()
