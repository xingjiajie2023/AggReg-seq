#!/usr/bin/env python
"""Fetch missing official baseline repos as ZIP snapshots (local machine).

GitHub git protocol is blocked/limited by the proxy here, so we use the
codeload ZIP endpoint with retries, then record the exact commit SHA from the
GitHub API. No .git directory is shipped; the SHA is the provenance record.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import time
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
VENDOR = os.path.join(HERE, "vendor")
ZIPS = os.path.join(HERE, "vendor_zips")
OUT = os.path.join(HERE, "vendor_clone.json")
os.makedirs(VENDOR, exist_ok=True)
os.makedirs(ZIPS, exist_ok=True)

REPOS = [
    {"name": "STAIR", "repo": "yuyuanyuana/STAIR", "branch": "main"},
    {"name": "Spateo", "repo": "aristoteleo/spateo-release", "branch": "main"},
    {"name": "STAligner", "repo": "zhoux85/STAligner", "branch": "main"},
    {"name": "SPIRAL", "repo": "guott15/SPIRAL", "branch": "main"},
]

UA = {"User-Agent": "WorkBuddy-baseline-fetch"}


def http(url, timeout=180):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def get_sha(repo, branch):
    for _ in range(5):
        try:
            d = json.loads(http(f"https://api.github.com/repos/{repo}/commits/{branch}",
                                timeout=40).decode())
            return d["sha"]
        except Exception as e:
            print(f"  api sha retry: {e}", flush=True)
            time.sleep(3)
    return None


def fetch(r):
    name, repo, branch = r["name"], r["repo"], r["branch"]
    dst = os.path.join(VENDOR, name)
    # keep a valid git clone if it already exists
    head = None
    if os.path.isdir(os.path.join(dst, ".git")):
        try:
            import subprocess
            head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=dst,
                                  capture_output=True, text=True).stdout.strip()
            if head and len(head) == 40:
                return {"name": name, "url": f"https://github.com/{repo}",
                        "commit": head, "source": "existing git clone", "rc": 0}
        except Exception:
            pass
    sha = get_sha(repo, branch)
    print(f"[{name}] commit={sha}", flush=True)
    zp = os.path.join(ZIPS, name + ".zip")
    data = None
    url = f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}"
    for attempt in range(6):
        try:
            print(f"[{name}] download attempt {attempt+1} ...", flush=True)
            data = http(url, timeout=600)
            print(f"[{name}] got {len(data)/1e6:.1f} MB", flush=True)
            break
        except Exception as e:
            print(f"[{name}] attempt {attempt+1} failed: {e}", flush=True)
            time.sleep(5)
    if data is None:
        return {"name": name, "url": f"https://github.com/{repo}",
                "commit": sha, "rc": 1, "error": "ZIP download failed after 6 attempts"}
    with open(zp, "wb") as f:
        f.write(data)
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(dst)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        z.extractall(os.path.join(VENDOR, name + "_unzip"))
    uz = os.path.join(VENDOR, name + "_unzip")
    roots = os.listdir(uz)
    inner = os.path.join(uz, roots[0]) if len(roots) == 1 else uz
    for item in os.listdir(inner):
        shutil.move(os.path.join(inner, item), os.path.join(dst, item))
    shutil.rmtree(uz)
    nfiles = sum(len(f) for _, _, f in os.walk(dst))
    nbytes = sum(os.path.getsize(os.path.join(d, f))
                 for d, _, fs in os.walk(dst) for f in fs)
    return {"name": name, "url": f"https://github.com/{repo}",
            "commit": sha, "branch": branch, "source": "codeload zip",
            "rc": 0, "files": nfiles, "bytes": nbytes,
            "top": sorted(os.listdir(dst))[:30]}


if __name__ == "__main__":
    res = []
    for r in REPOS:
        try:
            res.append(fetch(r))
        except Exception as e:
            res.append({"name": r["name"], "rc": 1, "error": repr(e)})
        json.dump(res, open(OUT, "w"), indent=1)
        print(f"[{r['name']}] done: {res[-1].get('rc')}", flush=True)
    print("ALL DONE", flush=True)
    for x in res:
        print(x["name"], "rc", x["rc"], "commit", x.get("commit"),
              "files", x.get("files"), flush=True)
