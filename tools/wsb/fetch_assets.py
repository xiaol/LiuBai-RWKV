#!/usr/bin/env python3
"""Fetch the pinned WildSongBench evaluator weights (wsb_metrics/assets.lock.json + bundle_manifest.json rows) into the exact
bundle paths, verifying size + sha256. Source order per file: (1) a local file with the same size and sha256 (hardlink or
copy; e.g. /models/rwkv-music/models/Qwen3-ASR-1.7B), (2) ModelScope (fast here), (3) hf-mirror at the pinned revision.
A file is only accepted if its sha256 equals the lock, so a source serving a different revision is rejected.

usage: python tools/wsb/fetch_assets.py [--bundle /models/rwkv-music/evalers/wsb_metrics] [--metrics per,songbench,mulan,allmusiccaps]
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, urllib.parse
from pathlib import Path

HF = "https://hf-mirror.com"
MS = "https://www.modelscope.cn/api/v1/models/{repo}/repo?Revision=master&FilePath={f}"
MS_REPO = {"Qwen/Qwen3-ASR-1.7B": "Qwen/Qwen3-ASR-1.7B", "xlm-roberta-base": "FacebookAI/xlm-roberta-base",
           "sentence-transformers/all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2"}
LOCAL_ROOTS = ["/models/rwkv-music/models", "/models/msvae", "/models/rwkv-music/evalers/src", "/root/x/models",
               os.path.expanduser("~/.cache/huggingface/hub"), "/models/rwkv-music/evalers/wsb_metrics/.cache"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(8 << 20): h.update(b)
    return h.hexdigest()


def good(p, r): return p.is_file() and p.stat().st_size == r["bytes"] and sha256(p) == r["sha256"]


def local_candidates(name, size):
    out = []
    for root in LOCAL_ROOTS:
        if not os.path.isdir(root): continue
        res = subprocess.run(["find", "-L", root, "-type", "f", "-name", name, "-size", f"{size}c"], capture_output=True, text=True)
        out += [Path(x) for x in res.stdout.split()]
    return out


def aria(url, dst, tries=3, conns=8, small=False):
    """small files: plain curl (aria2c with several connections left empty files for sub-KB downloads here)"""
    if small:
        for _ in range(tries):
            if subprocess.run(["curl", "-s", "-L", "-f", "-m", "120", "-A", "curl/8.5", "-o", str(dst), url]).returncode == 0: return True
        return False
    for _ in range(tries):
        rc = subprocess.run(["aria2c", f"-x{conns}", f"-s{conns}", "-c", "--console-log-level=error", "--summary-interval=0",
                             "--download-result=hide", "--allow-overwrite=true", "--auto-file-renaming=false", "--max-tries=5",
                             "--retry-wait=5", "--timeout=60", "--lowest-speed-limit=50K", "-U", "curl/8.5",
                             "-d", str(dst.parent), "-o", dst.name, url]).returncode
        if rc == 0: return True
    return False


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bundle", default="/models/rwkv-music/evalers/wsb_metrics")
    ap.add_argument("--metrics", default="per,songbench,mulan,allmusiccaps"); args = ap.parse_args()
    root = Path(args.bundle).resolve(); sys.path[:0] = [str(root / "src")]
    from mot_infer.eval_assets import asset_rows
    rows = asset_rows(root, args.metrics.split(","))
    bad = []
    for r in rows:
        dst = root / r["path"]
        if good(dst, r): continue
        dst.parent.mkdir(parents=True, exist_ok=True); src = "?"
        if "content" in r: dst.write_text(r["content"]); src = "inline"
        if not good(dst, r):
            for c in local_candidates(Path(r["path"]).name, r["bytes"]):
                if c.resolve() != dst.resolve() and sha256(c) == r["sha256"]:
                    tmp = dst.with_name(dst.name + ".tmp"); tmp.unlink(missing_ok=True)
                    try: os.link(c, tmp)
                    except OSError: shutil.copyfile(c, tmp)
                    os.replace(tmp, dst); src = f"local {c}"; break
        if not good(dst, r) and r.get("repo_id") in MS_REPO:
            dst.unlink(missing_ok=True); (dst.parent / (dst.name + ".aria2")).unlink(missing_ok=True)
            aria(MS.format(repo=MS_REPO[r["repo_id"]], f=urllib.parse.quote(r["filename"])), dst, small=r["bytes"] < 50e6); src = "modelscope"
        if not good(dst, r) and "repo_id" in r:
            if dst.exists() and not (dst.parent / (dst.name + ".aria2")).exists(): dst.unlink()
            aria(f"{HF}/{r['repo_id']}/resolve/{r['revision']}/{urllib.parse.quote(r['filename'])}", dst, tries=6,
                 small=r["bytes"] < 50e6); src = "hf-mirror"
        ok = good(dst, r)
        print(("ok " if ok else "BAD ") + r["path"], r["bytes"], src, flush=True)
        if not ok: bad.append(r["path"])
    print(json.dumps({"files": len(rows), "bad": bad}), flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
