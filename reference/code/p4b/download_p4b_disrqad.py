"""Download ONLY the 8,400 public MOS images of DISRQAD (2,400 Classic SR + 6,000 Diffusion SR) for P4-B.

Strictly obeys P4_FINAL_CONTRACT_v2.1.json (SHA256 verified before download):
  - Maps exact filenames from mos_classic_SR.csv & mos_diffusion_SR.csv via HuggingFace tree API (hf-mirror.com).
  - ZERO private challenge images touched.
  - Resume-safe 24-worker atomic downloader with PIL decode verification.
"""

from fgrestore.paths import location, artifact_path
import concurrent.futures
import csv
import datetime
import hashlib
import json
import os
import sys
import threading
import time
import urllib.parse
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from PIL import Image

sys.dont_write_bytecode = True

T02_HOME = location('home')
T02_DATA = location('data')
CONTRACT_V21_PATH = T02_HOME / "configs/P4_FINAL_CONTRACT_v2.1.json"
META_DIR = T02_DATA / "datasets/disrqad_meta"
IMG_ROOT = T02_DATA / "datasets/disrqad_public"
RUN_DIR = T02_DATA / "runs/p4b"
META_DIR.mkdir(parents=True, exist_ok=True)
IMG_ROOT.mkdir(parents=True, exist_ok=True)
RUN_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_V21_SHA = "af76cd342f2f80bdded58f478679a6d5cdce0c0b727e4490e5b704d994d70ab5"
MIRROR_BASE = "https://huggingface.co/datasets/visualprior/DISRQAD/resolve/main/"
API_BASE = "https://huggingface.co/api/datasets/visualprior/DISRQAD/tree/main/"
MAX_WORKERS = 24
MAX_RETRIES = 4
_LOCAL = threading.local()


def canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def get_session():
    sess = getattr(_LOCAL, "sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=12, pool_maxsize=12)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": "Mozilla/5.0 (FGRestore_T02 P4-B)"})
        _LOCAL.sess = sess
    return sess


def verify_image(path: Path):
    try:
        if not path.exists() or path.stat().st_size == 0:
            return None
        with Image.open(path) as im:
            w, h = im.size
            im.load()
        return (w, h, path.stat().st_size)
    except Exception:
        return None


def list_shard_files(split_name: str):
    """List all image paths under images/sr/{split_name}/{shard}/ via hf-mirror API."""
    sess = get_session()
    r = sess.get(API_BASE + f"images/sr/{split_name}", timeout=30)
    r.raise_for_status()
    shards = [x["path"] for x in r.json() if x.get("type") == "directory"]

    def fetch_shard(sh_path):
        s = get_session()
        for attempt in range(4):
            try:
                resp = s.get(API_BASE + sh_path, timeout=30)
                resp.raise_for_status()
                return [x["path"] for x in resp.json() if x.get("type") == "file"]
            except Exception:
                time.sleep(1.5 * (attempt + 1))
        raise RuntimeError(f"Failed listing {sh_path}")

    name_to_rel = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        for flist in ex.map(fetch_shard, shards):
            for p in flist:
                name_to_rel[os.path.basename(p)] = p
    return name_to_rel


def download_one(rel_path: str):
    dst = IMG_ROOT / rel_path
    info = verify_image(dst)
    if info is not None:
        return rel_path, "cached", info

    dst.parent.mkdir(parents=True, exist_ok=True)
    url = MIRROR_BASE + urllib.parse.quote(rel_path, safe="/")
    tmp = dst.with_suffix(dst.suffix + f".tmp.{threading.get_ident()}")
    sess = get_session()

    last_err = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = sess.get(url, timeout=(15, 45))
            if resp.status_code == 404:
                return rel_path, "HTTP_404", None
            if resp.status_code != 200:
                raise IOError(f"HTTP {resp.status_code}")
            data = resp.content
            if len(data) == 0:
                raise IOError("Empty response")
            with tmp.open("wb") as f:
                f.write(data)
            info = verify_image(tmp)
            if info is None:
                raise IOError("Corrupt image payload")
            os.replace(tmp, dst)
            return rel_path, "downloaded", info
        except Exception as e:
            last_err = str(e)
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass
            time.sleep(min(1.5 * attempt, 6.0))
    return rel_path, f"FAILED: {last_err}", None


def main():
    v21 = json.loads(CONTRACT_V21_PATH.read_text())
    v21_c = dict(v21)
    sha = v21_c.pop("contract_sha256_excluding_self")
    assert sha == canonical_sha(v21_c) == EXPECTED_V21_SHA, "Contract v2.1 SHA256 mismatch!"

    # Ensure metadata CSVs exist on server
    for fn in ("hr_source_links.csv", "mos_classic_SR.csv", "mos_diffusion_SR.csv"):
        p = META_DIR / fn
        if not p.exists() or p.stat().st_size < 100:
            r = get_session().get(MIRROR_BASE + f"metadata/{fn}", timeout=30)
            r.raise_for_status()
            p.write_bytes(r.content)

    classic_names = [r["img_name"].strip() for r in csv.DictReader((META_DIR / "mos_classic_SR.csv").open())]
    diff_names = [r["img_name"].strip() for r in csv.DictReader((META_DIR / "mos_diffusion_SR.csv").open())]
    assert len(classic_names) == 2400 and len(diff_names) == 6000

    map_cache = RUN_DIR / "P4B_PATH_MAP.json"
    if map_cache.exists():
        path_map = json.loads(map_cache.read_text())
    else:
        print("Listing DISRQAD shard directories on hf-mirror...", flush=True)
        c_map = list_shard_files("classic")
        d_map = list_shard_files("diffusion")
        path_map = {}
        for nm in classic_names:
            path_map[nm] = c_map[nm]
        for nm in diff_names:
            path_map[nm] = d_map[nm]
        map_cache.write_text(json.dumps(path_map, indent=2))

    all_paths = sorted(path_map.values())
    print(json.dumps({"event": "p4b_download_start", "n_images": len(all_paths), "workers": MAX_WORKERS}), flush=True)

    t0 = time.monotonic()
    done, downloaded, cached, total_bytes = 0, 0, 0, 0
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(download_one, p) for p in all_paths]
        for fut in concurrent.futures.as_completed(futs):
            rel, st, info = fut.result()
            done += 1
            if info is None:
                failed.append({"path": rel, "error": st})
            else:
                total_bytes += info[2]
                if st == "downloaded":
                    downloaded += 1
                else:
                    cached += 1
            if done % 500 == 0 or done == len(all_paths):
                print(json.dumps({"done": done, "total": len(all_paths), "downloaded": downloaded, "cached": cached, "failed": len(failed), "total_GB": round(total_bytes / (1024 ** 3), 2), "elapsed_sec": round(time.monotonic() - t0, 1)}), flush=True)

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "contract_v21_sha256": sha,
        "n_expected": len(all_paths),
        "n_valid": len(all_paths) - len(failed),
        "n_downloaded_new": downloaded,
        "n_cached": cached,
        "n_failed": len(failed),
        "total_GB": round(total_bytes / (1024 ** 3), 3),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "failed_items": failed,
    }
    (RUN_DIR / "P4B_DOWNLOAD_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    (RUN_DIR / "P4B_DOWNLOAD_DONE.flag").write_text(manifest["created_utc"] + "\n")
    print("=== P4-B DOWNLOAD COMPLETE ===", json.dumps({k: v for k, v in manifest.items() if k != "failed_items"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
