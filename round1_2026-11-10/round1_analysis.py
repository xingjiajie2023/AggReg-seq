#!/usr/bin/env python
"""Round 1 analysis: metrics, collapse checks, recovery + bootstrap CIs.

recovery uses the nTRE (mean) metric, per spec 1d/2c.
Question 1: recovery(f) = (nTRE_U - nTRE_O) / (nTRE_U - nTRE_R), f in {4,8}
Question 2: E1 accuracy (round1_e1.py output) + recovery_E1(f) = (nTRE_U - nTRE_E1) / (nTRE_U - nTRE_O)
CIs (spec 7): 1000-replicate bootstrap, both by-seed (flagged: only 3 seeds) and by-cell.
"""
import json
import os

import numpy as np
import pandas as pd

R1 = "round1_2026-11-10"
Z2 = os.path.join(R1, "preds", "seqfish_z2")
SAME = os.path.join(R1, "preds", "seqfish_z2_same")
P_Z2 = os.path.join(R1, "paste", "seqfish_z2")
P_SAME = os.path.join(R1, "paste", "seqfish_z2_same")
TRUTH_Z2 = "runs/seqfish_z2"
TRUTH_SAME = "runs/seqfish_z2_same"
RNG = np.random.default_rng(20261110)
NBOOT = 1000
SEEDS = [0, 1, 2]
FACTORS = [4, 8]


def truth(run, same=False):
    root = TRUTH_SAME if same else TRUTH_Z2
    T = np.load(os.path.join(root, run, "truth.npz"))
    return T["gt"], T["b_xy"], float(T["diag"])


def load_err(pred_dir, method, run, same=False):
    gt, bxy, diag = truth(run, same)
    pred = np.load(os.path.join(pred_dir, run, f"pred_{method}.npy"))
    std_ratio = float(np.linalg.norm(pred.std(0)) / np.linalg.norm(bxy.std(0)))
    n_unique = int(len(np.unique(pred, axis=0)))
    err = np.linalg.norm(pred - gt, axis=1) / diag
    qc = dict(method=method, run=run, std_ratio=std_ratio, n_unique=n_unique,
              collapsed=bool(std_ratio < 0.1 or n_unique < 5),
              nTRE=float(err.mean()), nTRE_med=float(np.median(err)),
              PCKabs=float((err < 0.01).mean()))
    return err, qc


def collect(pred_dir, methods, seeds, factor, same):
    runs = [f"f{factor}_rigid_s{s}" for s in seeds]
    E, qc = {}, []
    for m in methods:
        E[m] = {}
        for s, r in zip(seeds, runs):
            err, q = load_err(pred_dir, m, r, same)
            E[m][s] = err
            qc.append(q)
    return E, qc


def rec_series(E, U, num, den):
    """per-seed recovery from nTRE (mean): (U - num)/(U - den)."""
    return np.array([(E[U][s].mean() - E[num][s].mean()) /
                     (E[U][s].mean() - E[den][s].mean()) for s in SEEDS])


def seed_boot(rec):
    boots = np.array([rec[RNG.integers(0, 3, 3)].mean() for _ in range(NBOOT)])
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cell_boot(E, U, num, den):
    """Cell-level bootstrap: within each seed, resample that run's cells with
    replacement (same indices shared across settings -> paired), recompute the
    per-seed recovery from nTRE means, then average over seeds."""
    out = np.empty(NBOOT)
    nU = len(E[U][SEEDS[0]])
    nN = len(E[num][SEEDS[0]])
    paired = nU == nN          # U and num share the same cell population
    for b in range(NBOOT):
        recs = []
        for i in range(3):
            idxU = RNG.integers(0, nU, nU)
            idxN = idxU if paired else RNG.integers(0, nN, nN)
            u = np.asarray(E[U][i])[idxU].mean()
            a = np.asarray(E[num][i])[idxN].mean()
            nD = len(E[den][i])
            idxD = RNG.integers(0, nD, nD)   # R is a different population
            d = np.asarray(E[den][i])[idxD].mean()
            recs.append((u - a) / (u - d))
        out[b] = np.mean(recs)
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def main():
    report, qc_all, rec_rows = {}, [], []

    # ---------- Question 1: SLAT + PASTE ----------
    for label, pc, ps, mu, mo, mr in [
            ("SLAT", Z2, SAME, "slat_U", "slat_O", "slat_R"),
            ("PASTE", P_Z2, P_SAME, "paste_U", "paste_O", "paste_R")]:
        for f in FACTORS:
            E, qc = collect(pc, [mu, mo], SEEDS, f, same=False)
            ER, qcr = collect(ps, [mr], SEEDS, f, same=True)
            E[mr] = ER[mr]
            qc_all += qc + qcr
            rec = rec_series(E, mu, mo, mr)
            ci_s = seed_boot(rec)
            ci_c = cell_boot(E, mu, mo, mr)
            for s, r in zip(SEEDS, rec):
                rec_rows.append(dict(question="Q1", method=label, factor=f, seed=s,
                                     recovery=float(r)))
            k = f"{label}_f{f}"
            report[k] = dict(recovery_mean=float(rec.mean()),
                             recovery_sd=float(rec.std(ddof=1)),
                             ci95_seed=ci_s, ci95_cell=ci_c)
            print(f"{k}: rec/seeds={np.round(rec, 4)} mean={rec.mean():.4f} "
                  f"sd={rec.std(ddof=1):.4f} CI_seed={ci_s} CI_cell={ci_c}")

    # ---------- Question 2: PASTE recovery_E1 ----------
    for f in FACTORS:
        E, qc = collect(P_Z2, ["paste_U", "paste_O", "paste_E1"], SEEDS, f, same=False)
        qc_all += qc
        rec = rec_series(E, "paste_U", "paste_E1", "paste_O")
        ci_s = seed_boot(rec)
        ci_c = cell_boot(E, "paste_U", "paste_E1", "paste_O")
        for s, r in zip(SEEDS, rec):
            rec_rows.append(dict(question="Q2", method="PASTE_E1", factor=f, seed=s,
                                 recovery=float(r)))
        k = f"PASTE_recE1_f{f}"
        report[k] = dict(recovery_mean=float(rec.mean()),
                         recovery_sd=float(rec.std(ddof=1)),
                         ci95_seed=ci_s, ci95_cell=ci_c)
        print(f"{k}: rec/seeds={np.round(rec, 4)} mean={rec.mean():.4f} "
              f"sd={rec.std(ddof=1):.4f} CI_seed={ci_s} CI_cell={ci_c}")

    pd.DataFrame(rec_rows).to_csv(os.path.join(R1, "recovery_per_seed.csv"), index=False)
    pd.DataFrame(qc_all).to_csv(os.path.join(R1, "qc_round1.csv"), index=False)
    collapsed = [q for q in qc_all if q["collapsed"]]
    print("COLLAPSED:", collapsed if collapsed else "none")
    with open(os.path.join(R1, "recovery_report.json"), "w") as fh:
        json.dump(report, fh, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
