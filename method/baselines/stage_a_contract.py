#!/usr/bin/env python
"""Stage A (read-only): verify the REAL data contract of shift_val pairs.

Per AggReg_8_Baselines_and_Code.txt item 1:
  - A = source cells, B = count-summed spots
  - raw counts / coordinates / gene order / units / mask
  - do NOT assume N == M
  - do NOT equate the aggregation factor label with cells-per-spot

Reads only observation.npz / counts / meta.json (no truth used for modelling).
supervision.npz is inspected for FIELD NAMES and shape only; its values are
never used to construct inputs or select any configuration.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, "outputs/manifests_shift_v0/shift_val.jsonl")
OUT = os.path.join(ROOT, "baselines/stage_a_contract.json")


def describe(z, prefix=""):
    out = {}
    for k in z.files:
        a = z[k]
        rec = {
            "shape": list(a.shape),
            "dtype": str(a.dtype),
        }
        if a.dtype.kind in "fiu" and a.size:
            finite = np.isfinite(a).all() if a.dtype.kind == "f" else True
            rec.update({
                "min": float(np.nanmin(a)),
                "max": float(np.nanmax(a)),
                "mean": float(np.nanmean(a)),
                "all_finite": bool(finite),
                "n_zero": int((a == 0).sum()),
                "n_unique": int(np.unique(a).size) if a.size <= 200000 else None,
            })
            if a.dtype.kind in "iu":
                rec["head"] = a.reshape(-1)[:12].tolist()
        out[prefix + k] = rec
    return out


def main():
    entries = [json.loads(l) for l in open(MANIFEST, encoding="utf-8") if l.strip()]
    report = {
        "manifest": MANIFEST,
        "n_pairs": len(entries),
        "pairs": [],
        "contract_checks": {},
    }
    for e in entries:
        d = os.path.join(ROOT, e["dir"])
        rec = {"pair_id": e["pair_id"], "manifest_entry": e, "files": {}}
        for fn in ("observation.npz", "source_counts.npz", "fine_counts.npz",
                   "coarse_counts.npz", "supervision.npz", "meta.json"):
            p = os.path.join(d, fn)
            rec["files"][fn] = {"exists": os.path.exists(p),
                                "bytes": os.path.getsize(p) if os.path.exists(p) else None}
        with open(os.path.join(d, "meta.json"), encoding="utf-8") as f:
            rec["meta"] = json.load(f)
        for fn in ("observation.npz", "source_counts.npz", "fine_counts.npz",
                   "coarse_counts.npz", "supervision.npz"):
            with np.load(os.path.join(d, fn), allow_pickle=False) as z:
                rec["files"][fn]["fields"] = describe(z)
        report["pairs"].append(rec)

    # ---- derive the contract from the FIRST pair -------------------------
    p0 = report["pairs"][0]
    obs = p0["files"]["observation.npz"]["fields"]
    sup = p0["files"]["supervision.npz"]["fields"]
    src = p0["files"]["source_counts.npz"]["fields"]
    fine = p0["files"]["fine_counts.npz"]["fields"]
    report["contract_checks"] = {
        "observation_keys": sorted(obs),
        "supervision_keys": sorted(sup),
        "source_count_keys": sorted(src),
        "fine_count_keys": sorted(fine),
        "note": ("supervision values are NOT used for model input, initialization, "
                 "acceptance, or configuration selection in this baseline round"),
    }
    with open(OUT, "w") as f:
        json.dump(report, f, indent=1, default=str)
    print("written:", OUT)
    print("n_pairs:", len(entries))
    print("observation keys:", sorted(obs))
    print("supervision keys:", sorted(sup))
    print("source_counts keys:", sorted(src))
    print("fine_counts keys:", sorted(fine))
    print("coarse_counts keys:", sorted(p0["files"]["coarse_counts.npz"]["fields"]))
    print("meta:", json.dumps(p0["meta"], indent=1)[:1500])


if __name__ == "__main__":
    main()
