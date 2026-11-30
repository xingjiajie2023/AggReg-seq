#!/usr/bin/env python
"""Install Spateo's missing import-time deps into the ISOLATED env_spateo.

Only the pinned author entry points are imported; each round installs exactly
the one missing module reported by Python. The AggReg main env is never touched.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = os.environ.get("AGGREG_HOME", "")
# Set AGGREG_HOME to the directory holding the conda envs and the vendor
# checkouts (see method/README.md); AGGREG_XJJ overrides the sub-path.
XJJ = HOME + "/xjj"
PY = HERE + "/env_spateo/bin/python"
SRC = HERE + "/vendor/Spateo"
INDEX = "https://pypi.tuna.tsinghua.edu.cn/simple"
CODE = ("from spateo.alignment.paste_alignment import paste_align\n"
        "from spateo.alignment.morpho_alignment import morpho_align\n"
        "print('SPATEO_DEEP_OK')\n")
ALIAS = {"cv2": "opencv-python-headless", "sklearn": "scikit-learn",
         "PIL": "pillow", "yaml": "pyyaml", "skimage": "scikit-image",
         "matplotlib": "matplotlib", "h5py": "h5py"}


def main():
    env = os.environ.copy()
    env["PYTHONPATH"] = SRC + ":" + env.get("PYTHONPATH", "")
    env["PYTHONNOUSERSITE"] = "1"
    env["MPLBACKEND"] = "Agg"
    # Pin the two ABI-sensitive wheels: spapath is numpy 1.26.4 (h5py/scipy
    # compiled against numpy 1.x). opencv 5.x would force numpy 2 and break
    # every system-site extension, so use the last 1.x-compatible opencv.
    for pkg in ("numpy==1.26.4", "opencv-python-headless==4.10.0.84"):
        subprocess.run([PY, "-m", "pip", "install", "-q", "--no-deps",
                        "-i", INDEX, pkg], capture_output=True, text=True,
                       timeout=600)
    log = []
    for rnd in range(10):
        r = subprocess.run([PY, "-c", CODE], capture_output=True, text=True,
                           timeout=300, env=env, cwd=HERE)
        if "SPATEO_DEEP_OK" in r.stdout:
            log.append({"round": rnd, "result": "ok"})
            print(f"round {rnd}: SPATEO_DEEP_OK", flush=True)
            break
        missing = re.findall(r"No module named '([^']+)'", r.stderr)
        tail = (r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "")
        if not missing:
            log.append({"round": rnd, "result": "unresolved", "error": tail[:400],
                        "stderr_tail": r.stderr[-1200:]})
            print(f"round {rnd}: UNRESOLVED {tail[:160]}", flush=True)
            break
        mod = missing[0].split(".")[0]
        pkg = ALIAS.get(mod, mod)
        # --no-deps: never let a plotting helper pull a new numpy/scipy ABI.
        p = subprocess.run([PY, "-m", "pip", "install", "-q", "--no-deps",
                            "-i", INDEX, pkg],
                           capture_output=True, text=True, timeout=600)
        ok = p.returncode == 0
        log.append({"round": rnd, "missing_module": mod, "pip_package": pkg,
                    "install_ok": ok, "pip_error": p.stderr[-400:] if not ok else ""})
        print(f"round {rnd}: missing {mod} -> install {pkg} "
              f"{'OK' if ok else 'FAIL'}", flush=True)
        if not ok:
            break
    json.dump(log, open(HERE + "/stage_c_install_spateo.json", "w"), indent=1)
    r = subprocess.run([PY, "-c", CODE], capture_output=True, text=True,
                       timeout=300, env=env, cwd=HERE)
    print("FINAL:", "OK" if "SPATEO_DEEP_OK" in r.stdout else "FAIL",
          r.stderr.strip().splitlines()[-1] if r.stderr.strip() else "", flush=True)


if __name__ == "__main__":
    main()
