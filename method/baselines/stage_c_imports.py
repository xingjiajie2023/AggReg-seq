#!/usr/bin/env python
"""Stage C: verify the DEEP author entry-point imports in each pinned env.

stage_b_probe.py only did `import <package>`. Here we import the exact symbols
adapters will call, so import-time dependency gaps are found before fitting.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_all as R

CHECKS = {
    "3d-OT": "from lib_3d_OT.threeDrecon import pairwise_dpca_and_train, pairwise_align_reverse\n"
             "from lib_3d_OT.single_modialty import UnifiedModel, train as train_flow\n"
             "from lib_3d_OT.utils import set_seed\n",
    "SLAT": "from scSLAT.model import Cal_Spatial_Net, load_anndatas, run_SLAT, spatial_match\n",
    "Spateo": "from spateo.alignment.paste_alignment import paste_align\n"
              "from spateo.alignment.morpho_alignment import morpho_align\n",
    "STalign": "import STalign\n",
    "STAIR": "from STAIR.loc_alignment import Loc_Align\n"
             "from STAIR.location.align_init import initial_alignment\n",
    "GPSA": "from gpsa import VariationalGPSA, rbf_kernel\n",
    "STAligner": "from STAligner.train_STAligner import train_STAligner\n"
                 "from STAligner.ST_utils import Cal_Spatial_Net, ICP_align, best_fit_transform\n"
                 "from STAligner.mnn_utils import create_dictionary_mnn\n",
    "SPIRAL": "from spiral.main import SPIRAL_integration\n"
              "from spiral.CoordAlignment import CoordAlignment\n"
              "import pytorch_revgrad\n",
    "PASTE": "from paste import pairwise_align\n",
}


def main():
    rep = {}
    for name, code in CHECKS.items():
        ename, py, extra = R.ENV[name]
        probe = os.path.join(HERE, "_deep_import_probe.py")
        open(probe, "w").write(code + "print('DEEP_OK')\n")
        env = os.environ.copy()
        env["PYTHONPATH"] = ":".join(extra + [HERE]) + ":" + env.get("PYTHONPATH", "")
        env["PYTHONNOUSERSITE"] = "1"
        env["MPLBACKEND"] = "Agg"
        try:
            r = subprocess.run([py, probe], capture_output=True, text=True,
                               timeout=180, env=env, cwd=R.ROOT)
            ok = r.returncode == 0 and "DEEP_OK" in r.stdout
            rep[name] = {"env": ename, "ok": ok,
                         "error": "" if ok else (r.stderr.strip().splitlines()[-1]
                                                 if r.stderr.strip() else
                                                 r.stdout.strip().splitlines()[-1])[:300]}
        except subprocess.TimeoutExpired:
            rep[name] = {"env": ename, "ok": False, "error": "timeout 180s"}
        print(f"{name:10s} {'OK' if rep[name]['ok'] else 'FAIL'} "
              f"{rep[name]['error'][:140]}", flush=True)
    out = os.path.join(HERE, "stage_c_imports.json")
    json.dump(rep, open(out, "w"), indent=1)
    print("written:", out)


if __name__ == "__main__":
    main()
