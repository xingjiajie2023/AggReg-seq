"""Interface check: the rigid fitter used for R2/C0 must be bitwise the R1 one.

Feeds the G0 plan (exactly what R1 consumed) through run_rigid_followup's own
code path and compares theta with the saved R1 theta.
"""
import numpy as np
import torch
import yaml

from aggreg.geometry_refine import robust_refit
from eval_p5 import load_config
from run_rigid_followup import geometry_arrays, load_npz

DEV = "cuda" if torch.cuda.is_available() else "cpu"
gcfg = yaml.safe_load(open("configs/rigid_followup.yaml"))
_, cfg = load_config(gcfg["p5_config"])

diffs = []
for pid in ["shift_n256_f8-16_k1_p0012", "shift_n512_f4-8_k0_p0005",
            "shift_n1024_f8-16_k0_p0002"]:
    g = geometry_arrays(gcfg, pid)
    src = torch.tensor(g["source_xy"], dtype=torch.float32, device=DEV)
    fxy = torch.tensor(g["target_xy"], dtype=torch.float32, device=DEV)
    fhw = torch.tensor(g["target_halfwidth"], dtype=torch.float32, device=DEV)
    cxy = torch.tensor(g["coarse_xy"], dtype=torch.float32, device=DEV)
    chw = torch.tensor(g["coarse_halfwidth"], dtype=torch.float32, device=DEV)
    D = float((src.max(0).values - src.min(0).values).norm())
    g0 = load_npz(f"outputs/ntre_geometry/predictions/G0/{pid}/predictions.npz")
    r1 = load_npz(f"outputs/ntre_geometry/predictions/R1/{pid}/predictions.npz")
    th0 = torch.tensor(np.asarray(g0["theta"], dtype=np.float32),
                       dtype=torch.float32, device=DEV)
    pi = torch.tensor(np.asarray(g0["pi"], dtype=np.float32),
                      dtype=torch.float32, device=DEV)
    pic = torch.tensor(np.asarray(g0["pi_coarse"], dtype=np.float32),
                       dtype=torch.float32, device=DEV)
    thn, recs, _ = robust_refit(src, th0, pi, pic, fxy, fhw, cxy, chw, cfg, D,
                                theta_init=None, lambda_anchor=0.0, n_iter=5,
                                huber_scale=1.5, ridge=1e-6, max_backtracks=3,
                                eta_init=1.0, rigid=True)
    d = float(np.abs(thn.detach().cpu().numpy() - np.asarray(r1["theta"])).max())
    print(pid, "max|theta_ours - theta_R1| =", d)
    diffs.append(d)
print("ALL_EQUAL", all(x == 0.0 for x in diffs))
