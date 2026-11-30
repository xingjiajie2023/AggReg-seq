#!/usr/bin/env python
"""Summarise the background-count sweep.

Inputs (produced by run_bg_sweep.sh):
  runs/bg_sweep_2026-11-10/e0XX/results_main_{per_run,summary}.csv
  runs/bg_sweep_2026-11-10/e0XX/results_same_{per_run,summary}.csv

Outputs (in runs/bg_sweep_2026-11-10/):
  table_nTRE.csv        eps x factor x setting: nTRE / nTRE_med / PCKabs mean +- sd
  table_recovery.csv    eps x seed: recovery(f8) and components
  qc_collapse.csv       per-run pred sanity (std_ratio, unique positions, pi row max)
  bg_sweep_tables.md    human-readable tables + verdict

recovery(f8) = (nTRE_U - nTRE_O) / (nTRE_U - nTRE_R), per seed, then mean +- sd.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

BASE = "runs/bg_sweep_2026-11-10"
EPS = [0.0, 0.1, 0.3, 0.6]
TAGS = {0.0: "e000", 0.1: "e010", 0.3: "e030", 0.6: "e060"}
SEEDS = [0, 1, 2]


def load(kind):
    frames = []
    for eps in EPS:
        f = os.path.join(BASE, TAGS[eps], f"results_{kind}_per_run.csv")
        df = pd.read_csv(f)
        df["eps"] = eps
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


main = load("main")
same = load("same")


def ms(g):
    return pd.Series({"nTRE_mean": g["nTRE"].mean(), "nTRE_sd": g["nTRE"].std(ddof=1),
                      "nTRE_med_mean": g["nTRE_med"].mean(), "nTRE_med_sd": g["nTRE_med"].std(ddof=1),
                      "PCKabs_mean": g["PCKabs"].mean(), "PCKabs_sd": g["PCKabs"].std(ddof=1),
                      "n_seeds": len(g)})


tab = (main[main.method.isin(["icp", "paste_U", "paste_O", "ceiling", "identity"])]
       .groupby(["eps", "method", "factor"]).apply(ms, include_groups=False).reset_index())
tab.to_csv(os.path.join(BASE, "table_nTRE.csv"), index=False)

# ---------- recovery(f8) ----------
rows = []
for eps in EPS:
    U = main[(main.eps == eps) & (main.method == "paste_U") & (main.factor == 8)].set_index("seed")
    O = main[(main.eps == eps) & (main.method == "paste_O") & (main.factor == 8)].set_index("seed")
    R = same[(same.eps == eps) & (same.method == "paste_R") & (same.factor == 8)].set_index("seed")
    for s in SEEDS:
        u, o, r = U.loc[s, "nTRE"], O.loc[s, "nTRE"], R.loc[s, "nTRE"]
        rec = (u - o) / (u - r) if (u - r) != 0 else np.nan
        rec4 = np.nan
        U4 = main[(main.eps == eps) & (main.method == "paste_U") & (main.factor == 4) & (main.seed == s)]
        O4 = main[(main.eps == eps) & (main.method == "paste_O") & (main.factor == 4) & (main.seed == s)]
        if len(U4) and len(O4):
            u4, o4 = U4.nTRE.iloc[0], O4.nTRE.iloc[0]
            R4 = same[(same.eps == eps) & (same.method == "paste_R") & (same.factor == 4) & (same.seed == s)]
            if len(R4):
                r4 = R4.nTRE.iloc[0]
                rec4 = (u4 - o4) / (u4 - r4) if (u4 - r4) != 0 else np.nan
        rows.append(dict(eps=eps, seed=s, nTRE_U=u, nTRE_O=o, nTRE_R=r,
                         recovery_f8=rec, recovery_f4=rec4))
rec_df = pd.DataFrame(rows)
rec_df.to_csv(os.path.join(BASE, "table_recovery.csv"), index=False)
rec_sum = rec_df.groupby("eps")[["recovery_f8", "recovery_f4"]].agg(["mean", "std"])
rec_sum.columns = ["_".join(c) for c in rec_sum.columns]
rec_sum = rec_sum.reset_index()

# ---------- collapse QC ----------
qc = []
for eps in EPS:
    for kind, root in [("main", os.path.join(BASE, TAGS[eps], "main")),
                       ("same", os.path.join(BASE, TAGS[eps], "same"))]:
        for d in sorted(glob.glob(os.path.join(root, "f*_rigid_s*"))):
            T = np.load(os.path.join(d, "truth.npz"))
            for f in sorted(glob.glob(os.path.join(d, "pred_*.npy"))):
                m = os.path.basename(f)[5:-4]
                pr = np.load(f)
                if pr.shape != T["gt"].shape:
                    qc.append(dict(eps=eps, kind=kind, run=os.path.basename(d), method=m,
                                   std_ratio=np.nan, n_unique=0, collapsed=True, note="shape"))
                    continue
                sr = float(np.linalg.norm(pr.std(0)) / np.linalg.norm(T["b_xy"].std(0)))
                nu = int(len(np.unique(pr, axis=0)))
                qc.append(dict(eps=eps, kind=kind, run=os.path.basename(d), method=m,
                               std_ratio=sr, n_unique=nu, collapsed=bool(sr < 0.1 or nu < 5), note=""))
qc_df = pd.DataFrame(qc)
qc_df.to_csv(os.path.join(BASE, "qc_collapse.csv"), index=False)

# ---------- markdown tables ----------
def fmt(x, s=None):
    return f"{x:.4f}" if s is None or np.isnan(s) else f"{x:.4f}±{s:.4f}"


lines = ["# 背景计数敏感性扫描 — 表格", ""]
lines.append("## 表 1　nTRE（均值±sd，A bbox 对角归一）")
lines.append("")
lines.append("| ε | factor | ICP | PASTE-U | PASTE-O | ceiling | identity |")
lines.append("|---|---|---|---|---|---|---|")
for eps in EPS:
    for f in [1, 4, 8]:
        row = [f"{eps:g}", f"{f}"]
        for m in ["icp", "paste_U", "paste_O", "ceiling", "identity"]:
            sel = tab[(tab.eps == eps) & (tab.method == m) & (tab.factor == f)]
            row.append(fmt(sel.nTRE_mean.iloc[0], sel.nTRE_sd.iloc[0]) if len(sel) else "—")
        lines.append("| " + " | ".join(row) + " |")
lines.append("")
lines.append("## 表 2　nTRE_med / PCKabs（均值±sd）")
lines.append("")
lines.append("| ε | factor | 设定 | nTRE_med | PCKabs |")
lines.append("|---|---|---|---|---|")
for eps in EPS:
    for f in [1, 4, 8]:
        for m in ["icp", "paste_U", "paste_O"]:
            sel = tab[(tab.eps == eps) & (tab.method == m) & (tab.factor == f)]
            if len(sel):
                lines.append(f"| {eps:g} | {f} | {m} | "
                             f"{fmt(sel.nTRE_med_mean.iloc[0], sel.nTRE_med_sd.iloc[0])} | "
                             f"{fmt(sel.PCKabs_mean.iloc[0], sel.PCKabs_sd.iloc[0])} |")
lines.append("")
lines.append("## 表 3　recovery 与 ICP 倍数趋势")
lines.append("")
lines.append("| ε | recovery(f8) | ICP nTRE f1→f8 | ICP 倍数比 (f8/f1) | PASTE-U nTRE f1→f8 | PASTE-U 倍数比 (f8/f1) |")
lines.append("|---|---|---|---|---|---|")
for eps in EPS:
    rs = rec_sum[rec_sum.eps == eps].iloc[0]
    def g(m, f, col="nTRE_mean"):
        sel = tab[(tab.eps == eps) & (tab.method == m) & (tab.factor == f)]
        return sel[col].iloc[0] if len(sel) else np.nan
    lines.append(f"| {eps:g} | {rs.recovery_f8_mean:.3f}±{rs.recovery_f8_std:.3f} | "
                 f"{g('icp',1):.4f}→{g('icp',8):.4f} | "
                 f"{g('icp',8)/g('icp',1):.2f}× | "
                 f"{g('paste_U',1):.4f}→{g('paste_U',8):.4f} | "
                 f"{g('paste_U',8)/g('paste_U',1):.2f}× |")
lines.append("")
lines.append(f"- collapsed preds: {int(qc_df.collapsed.sum())} / {len(qc_df)}")
with open(os.path.join(BASE, "bg_sweep_tables.md"), "w") as fh:
    fh.write("\n".join(lines) + "\n")

print("\n".join(lines))
print("\nrecovery per seed:")
print(rec_df.round(4).to_string(index=False))
print("\ncollapsed:", int(qc_df.collapsed.sum()), "/", len(qc_df))
if qc_df.collapsed.any():
    print(qc_df[qc_df.collapsed].to_string(index=False))
