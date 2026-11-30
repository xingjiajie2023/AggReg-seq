#!/usr/bin/env python
"""Pack the 4 newly downloaded official repos for upload to the server.

Excludes .git, notebooks/demo data and large bundled DB backups (not needed to
run the alignment entry points). Writes a MANIFEST with commit SHAs, exclusion
rules and per-file sha256 so provenance survives the transfer.
"""
from __future__ import annotations

import hashlib
import json
import os
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "vendor")
CLONE = json.load(open(os.path.join(HERE, "vendor_clone.json"), encoding="utf-8"))
COMMITS = {r["name"]: r.get("commit") for r in CLONE}

EXCLUDE_DIRS = {".git", "__pycache__", "build", "dist", "Demo", "docs",
                "tests", "Tutorials", "Comparison", "Downstream", "Process",
                "backup", ".github", "STAIR_tools.egg-info"}
EXCLUDE_SUFFIX = (".ipynb", ".Rhistory", ".DS_Store", ".h5ad", ".npz", ".rds",
                  ".RDS", ".h5", ".png", ".jpg", ".pdf", ".whl", ".zip", ".gz")
MAX_BYTES = 8 * 1024 * 1024


def keep(path, rel):
    parts = rel.split(os.sep)
    if any(p in EXCLUDE_DIRS for p in parts[:-1]):
        return False
    if rel.endswith(EXCLUDE_SUFFIX):
        return False
    try:
        if os.path.getsize(path) > MAX_BYTES:
            return False
    except OSError:
        return False
    return True


manifest = {
    "purpose": "official baseline source snapshots for AggReg 8-method comparison",
    "download_method": "local GitHub codeload ZIP / shallow clone; uploaded to server (no git on server)",
    "excluded": {"dirs": sorted(EXCLUDE_DIRS), "suffixes": list(EXCLUDE_SUFFIX),
                 "max_file_bytes": MAX_BYTES},
    "repos": {},
}

out = os.path.join(HERE, "vendor_upload.tar.gz")
with tarfile.open(out, "w:gz") as tar:
    for name in ("STAIR", "Spateo", "STAligner", "SPIRAL"):
        src = os.path.join(VENDOR, name)
        if not os.path.isdir(src):
            manifest["repos"][name] = {"status": "MISSING_LOCAL"}
            continue
        files = []
        for d, dirs, fs in os.walk(src):
            dirs[:] = [x for x in dirs if x not in EXCLUDE_DIRS]
            for f in fs:
                p = os.path.join(d, f)
                # POSIX separators inside the tar: a Windows backslash would
                # become part of the filename on the Linux server and break imports.
                rel = os.path.relpath(p, src).replace(os.sep, "/")
                if not keep(p, rel):
                    continue
                arc = f"vendor/{name}/{rel}"
                tar.add(p, arcname=arc)
                with open(p, "rb") as fh:
                    h = hashlib.sha256(fh.read()).hexdigest()
                files.append({"path": f"{name}/{rel}", "bytes": os.path.getsize(p),
                              "sha256": h})
        manifest["repos"][name] = {
            "status": "packed", "commit": COMMITS.get(name),
            "n_files": len(files), "bytes": sum(f["bytes"] for f in files),
            "files": files,
        }
        print(f"{name:10s} files={len(files):4d} "
              f"bytes={manifest['repos'][name]['bytes']/1e6:.2f} MB "
              f"commit={COMMITS.get(name)}")

json.dump(manifest, open(os.path.join(HERE, "vendor_manifest.json"), "w"), indent=1)
print("archive:", out, os.path.getsize(out) / 1e6, "MB")
