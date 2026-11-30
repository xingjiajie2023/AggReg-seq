"""Stage 2: gap recovery on seqFISH z2 with PASTE (canonical 2026-11-09 runs).

U = uniform mass, T = total counts, O = oracle n_cells (pred_paste_*),
R = same-resolution control at the same factor (paste_R on runs/seqfish_z2_same).

recovery_X = (nTRE_U - nTRE_X) / (nTRE_U - nTRE_R)

Two readings of R are reported because the spec text is ambiguous:
  R_same : same-resolution control at the same factor   (primary, matches "factor 4/8")
  R_f1   : same-resolution control at factor 1          (literal text: both single-cell)
"""
import numpy as np
import pandas as pd

Z2 = "preds/2026-11-09/seqfish_z2/results_summary.csv"
SAME = "preds/2026-11-09/seqfish_z2_same/results_summary.csv"


def table(path, metric):
    d = pd.read_csv(path)
    p = d.pivot_table(index=["deform", "factor"], columns="method", values=metric,
                      aggfunc="mean")
    return {(k[0], float(k[1]), m): p.loc[k, m]
            for k in p.index for m in p.columns}


def main():
    rows = []
    for metric in ["nTRE", "nTRE_med", "PCKabs"]:
        M = table(Z2, metric)
        S = table(SAME, metric)
        for deform in ["rigid", "mild"]:
            for factor in [4.0, 8.0]:
                U = M.get((deform, factor, "paste_U"), np.nan)
                T = M.get((deform, factor, "paste_T"), np.nan)
                O = M.get((deform, factor, "paste_O"), np.nan)
                R = S.get((deform, factor, "paste_R"), np.nan)
                R1 = S.get((deform, 1.0, "paste_R"), np.nan)
                den = U - R
                den1 = U - R1
                rows.append(dict(
                    metric=metric, deform=deform, factor=int(factor),
                    U=round(U, 5), T=round(T, 5), O=round(O, 5),
                    R_same=round(R, 5), R_f1=round(R1, 5),
                    recovery_O=round((U - O) / den, 3) if den else np.nan,
                    recovery_T=round((U - T) / den, 3) if den else np.nan,
                    recovery_O_f1=round((U - O) / den1, 3) if den1 else np.nan,
                    recovery_T_f1=round((U - T) / den1, 3) if den1 else np.nan))
    out = pd.DataFrame(rows)
    out.to_csv("results/2026-11-09/stage2_paste_recovery_v2.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
