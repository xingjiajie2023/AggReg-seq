#!/usr/bin/env python
"""Invalidate Spateo's plan_* metrics in already-written result.json rows.

Reason (measured, not guessed): morpho_align's alignment matrix has row sums
from ~1e-11 to ~1.0, mean ~0.14, whereas the unified scoring contract requires
Pi row sums = 1/N (~0.001 for N=1024).  With cond = N*Pi the "effective
column count" came out < 1, which is impossible for a probability row.
PASTE and SPIRAL plans were verified to have row sums exactly 1/N and stay.

Only the three derived plan_* fields are set to NA.  Coordinates, warp,
correspondence_acc (a legal A->B hard mapping from the argmax), status,
timings and output_type are untouched.  The raw matrix .npy is kept for audit.
"""
from __future__ import annotations

import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import common as C

OUT = os.path.join(C.ROOT, "outputs/baselines")
REASON = ("morpho_align alignment matrix is NOT a Pi-convention plan "
          "(row sums ~1e-11..1.0, not 1/N); plan_* metrics invalid -> NA")


def main():
    changed = []
    for rp in sorted(glob.glob(os.path.join(OUT, "per_pair", "Spateo", "*",
                                            "result.json"))):
        r = json.load(open(rp))
        if r.get("status") != "ok":
            continue
        old = {k: r.get(k) for k in
               ("plan_acc", "plan_row_err", "plan_eff_cols")}
        for k in ("plan_acc", "plan_row_err", "plan_eff_cols"):
            r[k] = None
        r["plan_contract_status"] = REASON
        ini = dict(r.get("init") or {})
        ini["plan_contract_status"] = REASON
        ini["hard_correspondence"] = (
            "adapter-derived argmax of morpho_align matrix; legal A->B hard "
            "mapping, correspondence_acc retained")
        r["init"] = ini
        r.pop("plan_rescore_note", None)
        r.pop("plan_rescore_source", None)
        json.dump(r, open(rp, "w"), indent=1, default=str)
        changed.append({"pair_id": r.get("pair_id"), "old": old,
                        "correspondence_acc_kept": r.get("correspondence_acc"),
                        "warp_ntre_kept": r.get("warp_ntre")})
    rep = {"n_changed": len(changed), "reason": REASON, "changed": changed,
           "verification": "PASTE / SPIRAL plan row sums are exactly 1/N and "
                           "were left unchanged"}
    json.dump(rep, open(os.path.join(OUT, "spateo_plan_scope_audit.json"),
                        "w"), indent=1, ensure_ascii=False)
    print(f"Spateo plan_* -> NA on {len(changed)} rows")
    for c in changed[:2]:
        print(" ", c["pair_id"], "old=", c["old"],
              "kept corr_acc=", c["correspondence_acc_kept"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
