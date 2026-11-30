#!/usr/bin/env python
"""Stage B (read-only probe): find an importable environment per baseline.

For each of the 8 methods, try every candidate python environment with the
official source directory on PYTHONPATH. Records the FIRST working environment
and, if none works, the exact failure reason. No installs are performed here.
"""
from __future__ import annotations

import json
import os
import subprocess

HOME = os.environ.get("AGGREG_HOME", "")
# Set AGGREG_HOME to the directory holding the conda envs and the vendor
# checkouts (see method/README.md); AGGREG_XJJ overrides the sub-path.
XJJ = HOME + "/xjj"
ROOT = XJJ + "/agg_consistent_reg"
OUT = ROOT + "/baselines/stage_b_probe.json"

ENVS = {
    "aggreg_venv": XJJ + "/aggsweep_work/venv/bin/python",
    "env_slat": XJJ + "/aggsweep_work/env_slat/bin/python",
    "spapath": HOME + "/miniconda3/envs/spapath/bin/python",
    "spasda": HOME + "/miniconda3/envs/spasda/bin/python",
    "stagate": HOME + "/miniconda3/envs/stagate/bin/python",
    "jwd": HOME + "/miniconda3/envs/jwd/bin/python",
    "base": HOME + "/miniconda3/bin/python",
}

# (module to import, source dir to put on PYTHONPATH, optional attribute check)
METHODS = {
    "3d-OT": {
        "module": "lib_3d_OT",
        "paths": [XJJ + "/Xing-v26/3d-OT-main"],
        "attrs": [],
    },
    "SLAT": {
        "module": "scSLAT",
        "paths": [XJJ + "/Xing-v26/experiments/baseline_extension_pre_v30/vendor/slat"],
        "attrs": ["model"],
    },
    "Spateo": {
        "module": "spateo",
        "paths": [ROOT + "/baselines/vendor/Spateo"],
        "attrs": [],
    },
    "STalign": {
        "module": "STalign",
        "paths": [XJJ + "/Xing-v26/experiments/benchmark_expansion_v26/vendor/stalign"],
        "attrs": [],
    },
    "STAIR": {
        "module": "STAIR",
        "paths": [ROOT + "/baselines/vendor/STAIR"],
        "attrs": [],
    },
    "GPSA": {
        "module": "gpsa",
        "paths": [XJJ + "/Xing-v26/experiments/baseline_extension_pre_v30/vendor/gpsa"],
        "attrs": ["models"],
    },
    "STAligner": {
        "module": "STAligner",
        "paths": [ROOT + "/baselines/vendor/STAligner"],
        "attrs": [],
    },
    "SPIRAL": {
        "module": "spiral",
        "paths": [ROOT + "/baselines/vendor/SPIRAL"],
        "attrs": [],
    },
    # existing controls (do not count against the 8 slots)
    "PASTE": {
        "module": "paste",
        "paths": [XJJ + "/Xing-v26/3d-OT-main/Benchmarking"],
        "attrs": [],
    },
}


def main():
    rep = {"methods": {}}
    for name, spec in METHODS.items():
        rec = {"module": spec["module"], "paths": spec["paths"],
               "tried": [], "working_env": None, "status": "not_importable"}
        code = "import " + spec["module"] + "\n"
        if spec["attrs"]:
            code += "m=" + spec["module"] + "\n"
            for a in spec["attrs"]:
                code += f"assert hasattr(m, '{a}')\n"
        code += "print('OK')\n"
        probe = OUT + "_import.py"
        with open(probe, "w") as f:
            f.write(code)
        for ename, py in ENVS.items():
            if not os.path.exists(py):
                rec["tried"].append({"env": ename, "status": "env_missing"})
                continue
            env = os.environ.copy()
            env["PYTHONPATH"] = ":".join(spec["paths"]) + ":" + env.get("PYTHONPATH", "")
            env["PYTHONNOUSERSITE"] = "1"
            try:
                r = subprocess.run([py, probe], capture_output=True, text=True,
                                   timeout=120, env=env, cwd=ROOT)
                ok = r.returncode == 0 and "OK" in r.stdout
                err = (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "")[:300]
                rec["tried"].append({"env": ename, "status": "ok" if ok else "fail",
                                     "error": err if not ok else None})
                if ok:
                    rec["working_env"] = ename
                    rec["status"] = "importable"
                    break
            except subprocess.TimeoutExpired:
                rec["tried"].append({"env": ename, "status": "timeout"})
        rep["methods"][name] = rec
        with open(OUT, "w") as f:
            json.dump(rep, f, indent=1)
        print(f"{name:10s} {rec['status']:16s} env={rec['working_env']}", flush=True)

    print("\n=== failure summary ===", flush=True)
    for name, rec in rep["methods"].items():
        if rec["working_env"]:
            continue
        reasons = {}
        for t in rec["tried"]:
            e = (t.get("error") or t["status"])
            reasons.setdefault(e.split(":")[0][:90], []).append(t["env"])
        print(f"{name}: {reasons}", flush=True)
    print("written:", OUT, flush=True)


if __name__ == "__main__":
    main()
