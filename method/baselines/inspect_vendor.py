#!/usr/bin/env python
"""Read-only inspection of the pinned baseline vendor entry-point signatures.

Prints, for each requested file, the top-level def/class signatures and the
full source of a small set of target functions so adapters can be written
against the REAL author API (no guessing).
"""
from __future__ import annotations

import ast
import os
import sys

HOME = os.environ.get("AGGREG_HOME", "")
# Set AGGREG_HOME to the directory holding the conda envs and the vendor
# checkouts (see method/README.md); AGGREG_XJJ overrides the sub-path.
XJJ = HOME + "/xjj"
ROOT = XJJ + "/agg_consistent_reg"
V26 = XJJ + "/Xing-v26"

TARGETS = {
    "3d-OT": [
        (V26 + "/3d-OT-main/lib_3d_OT/threeDrecon.py",
         ["pairwise_dpca_and_train", "pairwise_align_reverse"]),
    ],
    "Spateo": [
        (ROOT + "/baselines/vendor/Spateo/spateo/alignment/morpho_alignment.py",
         ["morpho_align"]),
        (ROOT + "/baselines/vendor/Spateo/spateo/alignment/paste_alignment.py",
         ["paste_align"]),
    ],
    "STAIR": [
        (ROOT + "/baselines/vendor/STAIR/STAIR/loc_alignment.py",
         ["Loc_Align"]),
        (ROOT + "/baselines/vendor/STAIR/STAIR/emb_alignment.py",
         ["Emb_Align"]),
        (ROOT + "/baselines/vendor/STAIR/STAIR/loc_prediction.py",
         ["Loc_Pred"]),
    ],
    "GPSA": [
        (V26 + "/experiments/baseline_extension_pre_v30/vendor/gpsa/gpsa/models/gpsa.py",
         ["GPSA"]),
        (V26 + "/experiments/baseline_extension_pre_v30/vendor/gpsa/gpsa/models/vgpsa.py",
         ["VariationalGPSA"]),
    ],
    "STAligner": [
        (ROOT + "/baselines/vendor/STAligner/STAligner/train_STAligner.py",
         ["train_STAligner"]),
        (ROOT + "/baselines/vendor/STAligner/STAligner/ST_utils.py",
         ["ICP_align", "best_fit_transform"]),
    ],
    "SPIRAL": [
        (ROOT + "/baselines/vendor/SPIRAL/spiral/main.py",
         ["SPIRAL_integration"]),
        (ROOT + "/baselines/vendor/SPIRAL/spiral/CoordAlignment.py",
         ["CoordAlignment"]),
    ],
}


def sig(node):
    try:
        return ast.unparse(node.args)
    except Exception:
        return "?"


def main():
    for method, files in TARGETS.items():
        print("\n" + "=" * 78)
        print("METHOD:", method)
        print("=" * 78)
        for path, want in files:
            print("\n--- FILE:", path)
            if not os.path.exists(path):
                print("    MISSING")
                continue
            src = open(path, encoding="utf-8", errors="replace").read()
            try:
                tree = ast.parse(src)
            except SyntaxError as e:
                print("    AST ERROR:", e)
                continue
            print("    top-level defs:",
                  ", ".join(f"{n.name}({sig(n)})" for n in tree.body
                            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))[:1500])
            print("    top-level classes:",
                  ", ".join(n.name for n in tree.body
                            if isinstance(n, ast.ClassDef))[:800])
            lines = src.splitlines()
            for n in ast.walk(tree):
                if isinstance(n, ast.ClassDef) and n.name in want:
                    print(f"\n    >>> CLASS {n.name}")
                    for m in n.body:
                        if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            print(f"        def {m.name}({sig(m)})")
                    for m in n.body:
                        if isinstance(m, ast.FunctionDef) and m.name == "__init__":
                            print("        __init__ body:")
                            print("\n".join("        " + l for l in
                                            lines[m.lineno - 1:m.end_lineno][:60]))
                elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in want:
                    print(f"\n    >>> DEF {n.name}({sig(n)})  line {n.lineno}")
                    body = "\n".join("    " + l for l in
                                     lines[n.lineno - 1:min(n.end_lineno, n.lineno + 45)])
                    print(body[:4000])
    sys.stdout.flush()


if __name__ == "__main__":
    main()
