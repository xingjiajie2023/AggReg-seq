#!/usr/bin/env python
"""Pick the six case studies with the rules pre-registered in the config.

Rules (fixed before any scan value exists; default C3 only):
  K1 typical      sort default nTRE ascending, tie by pair_id, take index 5
                  (the lower median of the 12 tasks)
  K2 high aggr.   among f_fine == 8: largest N, tie by pair_id asc, first not
                  already selected
  K3 limitation   among the rest: max (default nTRE - Spateo nTRE), tie by
                  pair_id; if that max is negative the case is labelled
                  `relative_gap` instead of `failure`

No parameter-scan value is used for selection. Selection is descriptive only.
"""
from __future__ import annotations

import argparse
import csv
import json
import os

import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/param_case_v1.yaml")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    gcfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    root = args.out or gcfg["out"]
    proot = os.path.join(root, "parameters")
    cdir = os.path.join(root, "cases")
    os.makedirs(cdir, exist_ok=True)

    rows = list(csv.DictReader(open(os.path.join(proot, "per_pair.csv"),
                                    encoding="utf-8")))
    refs = list(csv.DictReader(open(os.path.join(
        proot, "reference_per_pair.csv"), encoding="utf-8")))
    spateo = {(r["dataset"], r["pair_id"]): float(r["warp_ntre"])
              for r in refs if r["method"] == "Spateo"}

    registry = {"created": str(gcfg["created"]), "protocol": gcfg["protocol"],
                "main_method": gcfg["main_method"],
                "selection_uses_default_only": True,
                "uses_scan_values": False,
                "rules": gcfg["cases"], "datasets": {}}
    notes = ["# Case selection notes", "",
             f"Protocol `{gcfg['protocol']}`, main method `{gcfg['main_method']}`.",
             "Selection uses the DEFAULT C3 rows only; no scan value is used.",
             "The rules below were frozen in `configs/param_case_v1.yaml` "
             "before the scan ran.", ""]

    for ds_name in gcfg["datasets"]:
        sub = [r for r in rows if r["dataset"] == ds_name
               and r["is_default"] == "1"]
        missing_sp = [r["pair_id"] for r in sub
                      if (ds_name, r["pair_id"]) not in spateo]
        scored = sorted(sub, key=lambda r: (float(r["warp_ntre"]), r["pair_id"]))
        chosen, used = [], set()

        # K1 ---------------------------------------------------------------
        k1 = scored[5] if len(scored) >= 6 else scored[-1]
        chosen.append({"role": "K1_typical", "pair_id": k1["pair_id"],
                       "rule": "6th lowest default nTRE (index 5 of 12)",
                       "default_ntre": float(k1["warp_ntre"]),
                       "rank_ascending": [r["pair_id"] for r in scored].index(
                           k1["pair_id"]) + 1,
                       "f_tag": k1["f_tag"], "N": int(k1["N"]),
                       "spateo_ntre": spateo.get((ds_name, k1["pair_id"]))})
        used.add(k1["pair_id"])

        # K2 ---------------------------------------------------------------
        f8 = [r for r in sub if r["f_tag"].startswith("f8")]
        f8 = sorted(f8, key=lambda r: (-int(r["N"]), r["pair_id"]))
        k2 = next((r for r in f8 if r["pair_id"] not in used), None)
        if k2 is None:
            k2 = next(r for r in sorted(sub, key=lambda r: (-int(r["N"]),
                                                            r["pair_id"]))
                      if r["pair_id"] not in used)
            rule2 = ("no unused f_fine=8 task: largest N in the dataset")
        else:
            rule2 = "f_fine=8, largest N, first unused by pair_id"
        chosen.append({"role": "K2_high_aggregation", "pair_id": k2["pair_id"],
                       "rule": rule2,
                       "default_ntre": float(k2["warp_ntre"]),
                       "f_tag": k2["f_tag"], "N": int(k2["N"]),
                       "spateo_ntre": spateo.get((ds_name, k2["pair_id"]))})
        used.add(k2["pair_id"])

        # K3 ---------------------------------------------------------------
        rest = [r for r in sub if r["pair_id"] not in used
                and (ds_name, r["pair_id"]) in spateo]
        rest.sort(key=lambda r: (-(float(r["warp_ntre"])
                                   - spateo[(ds_name, r["pair_id"])]),
                                 r["pair_id"]))
        k3 = rest[0]
        gap = float(k3["warp_ntre"]) - spateo[(ds_name, k3["pair_id"])]
        chosen.append({"role": "K3_limitation", "pair_id": k3["pair_id"],
                       "rule": "max (default nTRE - Spateo nTRE) among the rest",
                       "default_ntre": float(k3["warp_ntre"]),
                       "spateo_ntre": spateo[(ds_name, k3["pair_id"])],
                       "gap_vs_spateo": gap,
                       "label": "failure_like" if gap > 0 else "relative_gap",
                       "f_tag": k3["f_tag"], "N": int(k3["N"])})

        for c in chosen:
            c["relative_to_i0_pct"] = None
        registry["datasets"][ds_name] = {
            "n_pairs_considered": len(sub), "cases": chosen,
            "spateo_missing_pairs": missing_sp,
            "all_pairs_default": [{"pair_id": r["pair_id"],
                                   "default_ntre": float(r["warp_ntre"]),
                                   "plan_acc": float(r["plan_acc"]),
                                   "geom_acc": float(r["geom_acc"])}
                                  for r in sorted(sub,
                                                  key=lambda r: r["pair_id"])]}
        notes.append(f"## {ds_name}")
        notes.append("")
        for c in chosen:
            extra = (f", gap vs Spateo {c['gap_vs_spateo']:+.6f} "
                     f"({c['label']})" if "gap_vs_spateo" in c else "")
            notes.append(f"- **{c['role']}** `{c['pair_id']}` — {c['rule']}; "
                         f"default nTRE {c['default_ntre']:.6f}, "
                         f"{c['f_tag']}, N={c['N']}{extra}")
        if missing_sp:
            notes.append(f"- Spateo missing for {missing_sp}; those pairs were "
                         f"excluded from the K3 ranking only.")
        notes.append("")

    registry["contrast_configs"] = gcfg["cases"][
        "correspondence_contrast_configs"]
    with open(os.path.join(cdir, "case_registry.json"), "w",
              encoding="utf-8") as f:
        json.dump(registry, f, ensure_ascii=False, indent=1)
    with open(os.path.join(cdir, "selection_notes.md"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(notes) + "\n")

    for ds_name, d in registry["datasets"].items():
        print(f"== {ds_name}")
        for c in d["cases"]:
            print("  %-20s %s ntre=%.6f %s" % (c["role"], c["pair_id"],
                                               c["default_ntre"], c["f_tag"]))
    print("wrote", os.path.join(cdir, "case_registry.json"))


if __name__ == "__main__":
    main()
