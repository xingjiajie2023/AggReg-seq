#!/usr/bin/env python
"""Stage A (read-only): inventory baseline code, environments and network.

No installs, no model runs. Records:
  - known code paths + git commit (or sources.json when no .git)
  - python version + module availability for each candidate environment
  - whether GitHub / PyPI are reachable (decides "download if missing")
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
OUT = ROOT + "/baselines/stage_a_methods.json"

CODE_PATHS = {
    "3d-OT": [XJJ + "/Xing-v26/3d-OT-main"],
    "SLAT": [XJJ + "/Xing-v26/experiments/baseline_extension_pre_v30/vendor/slat",
             XJJ + "/Xing-v26/experiments/baseline_extension_pre_v30/vendor/slat/scSLAT"],
    "GPSA": [XJJ + "/Xing-v26/experiments/baseline_extension_pre_v30/vendor/gpsa"],
    "STalign": [XJJ + "/Xing-v26/experiments/benchmark_expansion_v26/vendor/stalign",
                XJJ + "/spatial_atlas/downloads/stalign/landmarks/STalign"],
    "PASTE": [XJJ + "/Xing-v26/3d-OT-main/Benchmarking/paste"],
    "PASTE2": [XJJ + "/Xing-v26/3d-OT-main/Benchmarking/paste2"],
    "CAST": [XJJ + "/Xing-v26/experiments/benchmark_expansion_v26/vendor/cast"],
    "STAIR": [],
    "Spateo": [],
    "STAligner": [],
    "SPIRAL": [],
}

ENVS = {
    "aggreg_venv": XJJ + "/aggsweep_work/venv/bin/python",
    "aggreg_venv_slat": XJJ + "/aggsweep_work/venv_slat/bin/python",
    "aggreg_env_slat": XJJ + "/aggsweep_work/env_slat/bin/python",
    "spapath": HOME + "/miniconda3/envs/spapath/bin/python",
    "spasda": HOME + "/miniconda3/envs/spasda/bin/python",
    "stagate": HOME + "/miniconda3/envs/stagate/bin/python",
    "jwd": HOME + "/miniconda3/envs/jwd/bin/python",
    "base": HOME + "/miniconda3/bin/python",
}

MODULES = [
    "torch", "numpy", "scipy", "scanpy", "anndata", "sklearn", "pandas",
    "paste", "paste2", "scSLAT", "gpsa", "spateo", "STalign", "STAligner",
    "SPIRAL", "stair", "torch_geometric", "torch_scatter", "torch_cluster",
    "ot", "pot", "jax", "tensorflow", "matplotlib", "skimage", "numba",
]


def sh(cmd, timeout=45):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout)
        return {"rc": r.returncode,
                "out": r.stdout.strip()[:2000],
                "err": r.stderr.strip()[:800]}
    except subprocess.TimeoutExpired:
        return {"rc": -1, "out": "", "err": "TIMEOUT"}


def main():
    rep = {"code_paths": {}, "environments": {}, "network": {}, "modules": MODULES}

    for name, paths in CODE_PATHS.items():
        entries = []
        for p in paths:
            e = {"path": p, "exists": os.path.isdir(p)}
            if e["exists"]:
                e["top_files"] = sorted(os.listdir(p))[:25]
                g = sh(f"cd {p} && git rev-parse HEAD 2>/dev/null")
                e["git_head"] = g["out"] if g["rc"] == 0 and g["out"] else None
                sp = os.path.join(p, "sources.json")
                e["sources_json"] = json.load(open(sp)) if os.path.exists(sp) else None
            entries.append(e)
        rep["code_paths"][name] = entries

    # Self-contained probe file avoids nested shell-quoting problems.
    probe_path = OUT + "_probe.py"
    with open(probe_path, "w") as f:
        f.write("import importlib.util as u, json, sys\n")
        f.write("m = " + json.dumps(MODULES) + "\n")
        f.write("spec = {}\n")
        f.write("for x in m:\n")
        f.write("    try: spec[x] = bool(u.find_spec(x))\n")
        f.write("    except Exception: spec[x] = False\n")
        f.write("print(json.dumps({'py': sys.version.split()[0], 'spec': spec}))\n")
    for name, py in ENVS.items():
        e = {"python": py, "exists": os.path.exists(py)}
        if e["exists"]:
            r = sh(f"{py} {probe_path} 2>/dev/null", timeout=90)
            e["probe_rc"] = r["rc"]
            try:
                e.update(json.loads(r["out"].strip().splitlines()[-1]))
            except Exception:
                e["probe_raw"] = (r["out"] + r["err"])[:500]
        rep["environments"][name] = e

    rep["network"]["github_ls_remote"] = sh(
        "timeout 20 git ls-remote https://github.com/gao-lab/SLAT.git HEAD 2>&1",
        timeout=30)
    rep["network"]["tsinghua_pypi_mirror"] = sh(
        "timeout 20 curl -sS -o /dev/null -w '%{http_code}' "
        "https://pypi.tuna.tsinghua.edu.cn/simple/numpy/", timeout=30)
    rep["network"]["pip_config"] = sh(
        "~/xjj/aggsweep_work/venv/bin/pip config list 2>&1", timeout=30)

    with open(OUT, "w") as f:
        json.dump(rep, f, indent=1, default=str)
    print("written:", OUT)
    for name, entries in rep["code_paths"].items():
        found = [e["path"] for e in entries if e["exists"]]
        print(f"CODE {name:10s}: {'FOUND ' + str(len(found)) if found else 'MISSING'}")
    for name, e in rep["environments"].items():
        if not e.get("exists"):
            print(f"ENV  {name:20s}: missing python")
            continue
        spec = e.get("spec", {})
        have = [m for m in ("torch", "scanpy", "paste", "scSLAT", "gpsa",
                            "spateo", "STalign", "STAligner", "SPIRAL",
                            "torch_geometric") if spec.get(m)]
        print(f"ENV  {name:20s}: py={e.get('py')} key_modules={have}")
    print("NET github :", rep["network"]["github_ls_remote"])
    print("NET mirror :", rep["network"]["tsinghua_pypi_mirror"])
    print("NET pipcfg :", rep["network"]["pip_config"])


if __name__ == "__main__":
    main()
