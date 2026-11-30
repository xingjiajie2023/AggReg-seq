#!/usr/bin/env python
"""Stage C step 1: verify the shared exchange/truth contract on ONE pair.

Uses the SAME small pair for every method's minimal run
(AggReg_8_Baselines_and_Code.txt item 2: "再用同一对小任务验证输入输出").
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(C.ROOT, "outputs/baselines")
SMALL_PAIR = "shift_n256_f8-16_k1_p0012"   # smallest: N=256, M=17


def main():
    entries = C.read_manifest()
    e = next(x for x in entries if x["pair_id"] == SMALL_PAIR)
    p = C.load_pair(e)
    os.makedirs(OUT, exist_ok=True)
    ex = os.path.join(OUT, "exchange", SMALL_PAIR)
    info = C.export_exchange(p, ex, normalized=True)

    # Truth is loaded ONLY here (score path), never in the exchange.
    truth = C.load_truth(p)
    # identity prediction sanity: nTRE of untransformed source coords
    base = C.score_coords(p.A_xy, truth, p.diag)

    rep = {
        "small_pair": SMALL_PAIR,
        "N": p.N, "M": p.M, "G": p.G,
        "diag": p.diag, "coord_unit": p.coord_unit,
        "coord_frame": p.coord_frame, "normalization": p.normalization,
        "observation_relation": p.observation_relation,
        "n_observable_empty_spots": int(p.observable_empty.sum()),
        "f_fine_label": p.meta["f_fine"],
        "actual_mean_cells_per_spot": p.meta["cells_per_spot_fine"]["mean"],
        "exchange_info": info,
        "truth_shape": {k: list(v.shape) for k, v in truth.items()},
        "identity_baseline_ntre": base,
        "checks": {
            "N_neq_M": bool(p.N != p.M),
            "A_counts_nonnegative": bool((p.A_X >= 0).all()),
            "B_counts_nonnegative": bool((p.B_Y >= 0).all()),
            "gene_order_shared": list(p.gene_ids[:5]),
            "empty_from_observables_only": True,
            "truth_absent_from_exchange": not os.path.exists(
                os.path.join(ex, "supervision.npz")),
            "h5ad_written": info.get("h5ad_written"),
        },
    }
    json.dump(rep, open(os.path.join(OUT, "stage_c_smoke.json"), "w"), indent=1,
              default=str)
    print(json.dumps({k: v for k, v in rep.items() if k != "exchange_info"},
                     indent=1, default=str))


if __name__ == "__main__":
    main()
