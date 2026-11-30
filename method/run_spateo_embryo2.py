#!/usr/bin/env python
"""Run the Spateo adapter on the embryo2-frozen pairs in the ORIGINAL env.

This is a thin driver, not a re-implementation: it patches the manifest that
`baselines/common.read_manifest` reads and then executes the untouched
`baselines/run_method.py`, so the adapter, budgets, output fields and scoring
are byte-identical to the dev-run baseline.

  ~/xjj/baselines/env_spateo/bin/python run_spateo_embryo2.py --pairs all
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "baselines"))
import common as C  # noqa: E402  (same module object run_method will import)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest",
                    default=os.path.join(HERE, "outputs/embryo2_frozen/inputs/manifest.jsonl"))
    ap.add_argument("--out-root",
                    default=os.path.join(HERE, "outputs/embryo2_frozen/spateo"))
    ap.add_argument("--pairs", default="all")
    ap.add_argument("--niter", type=int, default=200)
    args = ap.parse_args()

    entries = [json.loads(l) for l in open(args.manifest, encoding="utf-8")
               if l.strip()]
    if args.pairs != "all":
        want = set(args.pairs.split(","))
        entries = [e for e in entries if e["pair_id"] in want]

    # same manifest for C.read_manifest() inside run_method.py
    C.read_manifest = lambda path=None: entries
    os.makedirs(args.out_root, exist_ok=True)

    for e in entries:
        out = os.path.join(args.out_root, e["pair_id"])
        sys.argv = ["run_method.py", "--method", "Spateo",
                    "--pair-id", e["pair_id"], "--seed", "0",
                    "--device", "cpu", "--env-name", "env_spateo",
                    "--out", out, "--niter", str(args.niter)]
        try:
            runpy.run_path(os.path.join(HERE, "baselines", "run_method.py"),
                           run_name="__main__")
        except SystemExit as ex:
            if ex.code not in (0, None):
                print(f"[spateo] {e['pair_id']} exited {ex.code}", flush=True)
    print("SPATEO_EMBRYO2_DONE", flush=True)


if __name__ == "__main__":
    main()
