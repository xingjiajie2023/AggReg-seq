"""Stage 2 (PASTE branch): gap recovery with four B-side mass settings on seqFISH z2.

U = uniform (pred_paste)
T = total counts (pred_paste_massc)
O = oracle n_cells (pred_paste_mass)
R = same-resolution control (runs/seqfish_z2_same pred_paste at the same factor)

recovery = (nTRE_U - nTRE_X) / (nTRE_U - nTRE_R), reported for X in {O, T},
factors 4 and 8, both nTRE and nTRE_med (seeds averaged).

Also reports the literal reading of the spec (R = same-res at factor 1) as recovery_lit.
"""
import numpy as np
import pandas as pd

MAIN = "results/2026-11-09/seqfish_z2_results.csv"
SAME = "results/2026-11-09/seqfish_z2_same_results.csv"


def pivot(df, metric):
    m = df.pivot_table(index=["deform", "factor"], columns="method", values=metric,
                       aggfunc="mean")
    return m


def main():
    df = pd.read_csv(MAIN)
    same = pd.read_csv(SAME)
    rows = []
    for metric in ["nTRE", "nTRE_med"]:
        M = pivot(df, metric)
        S = pivot(same, metric)
        r1 = S.loc[(slice(None), 1.0), "paste"].groupby(level=0).mean() if 1.0 in \
            S.index.get_level_values(1) else None
        for deform in ["rigid", "mild"]:
            for factor in [4.0, 8.0]:
                U = M.loc[(deform, factor), "paste"]
                O = M.loc[(deform, factor), "paste_mass"]
                T = M.loc[(deform, factor), "paste_massc"]
                R = S.loc[(deform, factor), "paste"]
                rec_O = (U - O) / (U - R) if (U - R) != 0 else np.nan
                rec_T = (U - T) / (U - R) if (U - R) != 0 else np.nan
                R_lit = r1[deform] if r1 is not None else np.nan
                rec_lit = (U - O) / (U - R_lit) if (U - R_lit) != 0 else np.nan
                rows.append(dict(metric=metric, deform=deform, factor=int(factor),
                                 U=U, T=T, O=O, R_same_res=R,
                                 recovery_O=rec_O, recovery_T=rec_T,
                                 R_factor1=R_lit, recovery_O_lit=rec_lit))
    out = pd.DataFrame(rows)
    out.to_csv("results/2026-11-09/stage2_paste_recovery.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
