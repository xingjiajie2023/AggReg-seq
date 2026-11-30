#!/usr/bin/env python
"""Stage D -> E finalizer (server side).

Runs ONLY after both full-run drivers have exited. Steps:

  1. Re-run the four Stage-C-smoke rows on the smallest pair
     (shift_n256_f8-16_k1_p0012) under the LOCKED Stage-D config.  Their
     smoke result.json files were archived to outputs/baselines/smoke_archive/
     because they carried epochs_budget=100 instead of 30.
  2. Audit all 9 methods x 12 pairs = 108 result.json files.
  3. Only then run summarize_baselines.py into outputs/baselines/ (the 5
     final deliverables).  Nothing here selects or drops a method by score.

The STAligner / SPIRAL p0012 smoke rows were archived too, but those two are
recomputed by the still-running main driver itself (no result.json -> no
--resume reuse), so they are NOT re-run here.
"""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import common as C

PY = os.environ.get("AGGREG_PYTHON", sys.executable)
OUT = os.path.join(C.ROOT, "outputs/baselines")
PAIR = "shift_n256_f8-16_k1_p0012"
REDO = ["PASTE", "SLAT", "STalign", "STAIR"]
METHODS = ["3d-OT", "SLAT", "Spateo", "STalign", "STAIR",
           "GPSA", "STAligner", "SPIRAL", "PASTE"]
MAX_WAIT_S = 3000


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def drivers_alive():
    try:
        out = subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True,
                             text=True, timeout=30).stdout
    except Exception:
        return ["<ps failed>"]
    alive = []
    for line in out.splitlines():
        if "baselines/run_all.py" in line and "--methods" in line \
                and "grep" not in line and "ps -eo" not in line:
            alive.append(line.strip())
    return alive


def wait_for_drivers():
    t0 = time.perf_counter()
    while True:
        a = drivers_alive()
        if not a:
            log("both full-run drivers have exited")
            return True
        dt = time.perf_counter() - t0
        if dt > MAX_WAIT_S:
            log(f"TIMEOUT after {dt:.0f}s; drivers still alive: {a}")
            return False
        if int(dt) % 120 < 5:
            log(f"waiting {dt:.0f}s; {len(a)} driver(s) alive")
        time.sleep(20)


def redo_smoke_rows():
    cmd = [PY, "-u", os.path.join(HERE, "run_all.py"),
           "--methods", *REDO, "--pair-ids", PAIR,
           "--tag", "full_v1_p0012_locked",
           "--seed", "0", "--device", "cpu",
           "--niter", "200", "--epochs", "30", "--stalign-niter", "200",
           "--timeout", "3600"]
    log("RE-RUN p0012 locked config: " + " ".join(cmd))
    with open(os.path.join(OUT, "final_p0012_rerun.log"), "w") as lf:
        r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                           cwd=ROOT, timeout=1800)
    log(f"p0012 re-run exit={r.returncode}")
    return r.returncode


def audit():
    pair_ids = [e["pair_id"] for e in C.read_manifest()]
    rows, problems = [], []
    for m in METHODS:
        for pid in pair_ids:
            p = os.path.join(OUT, "per_pair", m, pid, "result.json")
            if not os.path.isfile(p):
                problems.append(f"{m}/{pid}: MISSING result.json")
                continue
            d = json.load(open(p))
            rows.append(d)
            if d.get("status") != "ok":
                problems.append(f"{m}/{pid}: status={d.get('status')} "
                                f"reason={str(d.get('reason'))[:120]}")
            if d.get("epochs_budget") != 30:
                problems.append(f"{m}/{pid}: epochs_budget={d.get('epochs_budget')}")
            if d.get("niter_budget") != 200:
                problems.append(f"{m}/{pid}: niter_budget={d.get('niter_budget')}")
            if d.get("seed") != 0:
                problems.append(f"{m}/{pid}: seed={d.get('seed')}")
            if d.get("output_type") == "embedding_only":
                problems.append(f"{m}/{pid}: embedding_only (registration incomplete)")
            elif not d.get("registration_completed"):
                problems.append(f"{m}/{pid}: registration_completed=False")
            if d.get("warp_ntre") is None:
                problems.append(f"{m}/{pid}: warp_ntre is None")
    rep = {"n_result_json": len(rows), "n_expected": len(METHODS) * len(pair_ids),
           "n_problems": len(problems), "problems": problems,
           "status_counts": {s: sum(1 for r in rows if r.get("status") == s)
                             for s in C.STATUS},
           "output_types": {m: sorted({r.get("output_type")
                                       for r in rows if r.get("method") == m})
                            for m in METHODS}}
    json.dump(rep, open(os.path.join(OUT, "final_audit.json"), "w"),
              indent=1, ensure_ascii=False)
    log(f"AUDIT: {rep['n_result_json']}/{rep['n_expected']} result.json, "
        f"{rep['n_problems']} problems, status={rep['status_counts']}")
    for p in problems[:30]:
        log("  PROBLEM " + p)
    return rep


def main():
    os.makedirs(OUT, exist_ok=True)
    ok = wait_for_drivers()
    if not ok:
        log("ABORT: drivers did not finish; NOT generating final deliverables")
        return 2
    rc = redo_smoke_rows()
    # Align plan_eff_cols with eval_p3.py::metrics (cond = N*Pi) using the
    # saved plan arrays; no method is re-run for this scoring-only fix.
    log("rescore_plans.py: refresh plan_* from saved plan .npy")
    with open(os.path.join(OUT, "plan_rescore.log"), "w") as lf:
        rr = subprocess.run([PY, "-u", os.path.join(HERE, "rescore_plans.py")],
                            stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT,
                            timeout=600)
    log(f"rescore exit={rr.returncode}")
    rep = audit()
    if rc != 0:
        log("WARNING: p0012 re-run returned non-zero; audit above is authoritative")
    log("running summarize_baselines.py -> final deliverables")
    with open(os.path.join(OUT, "summarize_final.log"), "w") as lf:
        r = subprocess.run([PY, "-u", os.path.join(HERE, "summarize_baselines.py")],
                           stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT,
                           timeout=600)
    log(f"summarize exit={r.returncode}")
    log("FINALIZER_DONE audit_problems=%d" % rep["n_problems"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
