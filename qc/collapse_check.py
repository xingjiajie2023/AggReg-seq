"""Stage 0: collapse / uniform-transport QC for every pred_*.npy.

For each run dir (identified by truth.npz) and each pred_<method>.npy:
  std_ratio  = ||std(pred, axis=0)|| / ||std(b_xy, axis=0)||
  n_unique   = number of distinct predicted coordinates (exact)
  COLLAPSED  if std_ratio < 0.1 or n_unique < 5
  pi_dev     = max|pi - 1/(nA*nB)| / (1/(nA*nB)) if pi_<method>.npy exists
  UNIFORM    if pi_dev < 1e-3

Usage:
  python qc/collapse_check.py --runs runs/seqfish_z2 --runs runs/mosta_crop --out qc/collapse_report.csv
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

STD_RATIO_MIN = 0.1
N_UNIQUE_MIN = 5
PI_DEV_MIN = 1e-3


def check_run(run_dir, dataset, truth_root=None):
    troot = os.path.join(truth_root, os.path.basename(run_dir)) if truth_root else run_dir
    T = np.load(os.path.join(troot, "truth.npz"))
    bxy = T["b_xy"].astype(np.float64)
    b_std = np.linalg.norm(bxy.std(0))
    meta = json.load(open(os.path.join(troot, "meta.json")))
    rows = []
    for f in sorted(glob.glob(os.path.join(run_dir, "pred_*.npy"))):
        method = os.path.basename(f)[5:-4]
        pred = np.load(f).astype(np.float64)
        if pred.ndim != 2 or pred.shape[1] != 2:
            continue
        p_std = np.linalg.norm(pred.std(0))
        ratio = p_std / b_std if b_std > 0 else np.nan
        n_unique = len(np.unique(pred, axis=0))
        collapsed = (ratio < STD_RATIO_MIN) or (n_unique < N_UNIQUE_MIN)
        pi_path = os.path.join(run_dir, f"pi_{method}.npy")
        if os.path.exists(pi_path):
            pi = np.load(pi_path)
            u = 1.0 / (pi.shape[0] * pi.shape[1])
            pi_dev = float(np.abs(pi - u).max() / u)
            pi_status = "UNIFORM" if pi_dev < PI_DEV_MIN else "ok"
        else:
            pi_dev, pi_status = np.nan, "not_saved"
        rows.append(dict(dataset=dataset, run=os.path.basename(run_dir), method=method,
                         deform=meta.get("deform"), factor=meta.get("factor"),
                         seed=meta.get("seed"), nA=pred.shape[0], nB=bxy.shape[0],
                         std_ratio=ratio, n_unique=n_unique, collapsed=bool(collapsed),
                         pi_dev=pi_dev, pi_status=pi_status))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", action="append", required=True)
    p.add_argument("--truth-root", default=None,
                   help="if --runs points at a preds tree, read truth.npz/meta.json from here")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    rows = []
    for root in a.runs:
        dataset = os.path.basename(os.path.normpath(root))
        tdirs = glob.glob(os.path.join(root, "*", "truth.npz"))
        if tdirs:
            for d in sorted(tdirs):
                rows.extend(check_run(os.path.dirname(d), dataset, a.truth_root))
        else:
            pdirs = sorted({os.path.dirname(f)
                            for f in glob.glob(os.path.join(root, "*", "pred_*.npy"))})
            for d in pdirs:
                rows.extend(check_run(d, dataset, a.truth_root))
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)

    pd.set_option("display.width", 220)
    if len(df):
        print(df.groupby("dataset").apply(
            lambda g: pd.Series({"runs": g.run.nunique(), "preds": len(g),
                                 "collapsed": int(g.collapsed.sum()),
                                 "uniform": int((g.pi_status == "UNIFORM").sum()),
                                 "pi_not_saved": int((g.pi_status == "not_saved").sum())}),
            include_groups=False).to_string())
        bad = df[df.collapsed]
        if len(bad):
            print("\nCOLLAPSED:")
            print(bad[["dataset", "run", "method", "factor", "std_ratio", "n_unique"]]
                  .to_string(index=False))


if __name__ == "__main__":
    main()
