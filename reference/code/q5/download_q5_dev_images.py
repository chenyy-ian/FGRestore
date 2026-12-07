"""Download ONLY the frozen Q5_DEV (450 trials, 5,694 images) from LL-Bench via hf-mirror.com.

Strictly enforces ZERO access to SEALED_FINAL_TEST (1,776 trials) or EXCLUDED_OVERLAP_FLAGGED (193 trials).
Resume-safe with atomic writes, retries, PIL integrity check, and resolution audit.
"""

from fgrestore.paths import location, artifact_path
import concurrent.futures
import csv
import datetime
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
CONTRACT_PATH = T02_HOME / "configs/Q5_CONTRACT.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
IMG_ROOT = T02_DATA / "datasets/llbench_q5_dev"
RUN_DIR = T02_DATA / "runs/gate_q5"
RUN_DIR.mkdir(parents=True, exist_ok=True)
IMG_ROOT.mkdir(parents=True, exist_ok=True)

MIRROR_BASE = "https://huggingface.co/datasets/llbench/llbench-dataset/resolve/main/"
MAX_WORKERS = 24
MAX_RETRIES = 6
_LOCAL = threading.local()


def get_session():
    sess = getattr(_LOCAL, "sess", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
        sess.mount("https://", adapter)
        sess.mount("http://", adapter)
        sess.headers.update({"User-Agent": "Mozilla/5.0 (FGRestore_T02 Gate Q5)"})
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
            time.sleep(min(1.5 * attempt, 8.0))
    return rel_path, f"FAILED: {last_err}", None


def main():
    contract = json.loads(CONTRACT_PATH.read_text())
    q5_dev_set = set(contract["trial_partitions"]["Q5_DEV_TRAIN"]) | set(
        contract["trial_partitions"]["Q5_DEV_EVAL"]
    )
    sealed_set = set(contract["trial_partitions"]["SEALED_FINAL_TEST"])
    excluded_set = set(contract["trial_partitions"]["EXCLUDED_OVERLAP_FLAGGED"])
    assert len(q5_dev_set) == 450
    assert len(q5_dev_set & sealed_set) == 0
    assert len(q5_dev_set & excluded_set) == 0

    lq_paths = set()
    rest_paths = set()
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid in q5_dev_set:
                lq_paths.add(r["degraded_image_path"])
                rest_paths.add(r["restored_image_path"])

    all_paths = sorted(lq_paths | rest_paths)
    assert len(lq_paths) == contract["q5_dev_download_manifest_counts"]["n_lq_images"]
    assert len(rest_paths) == contract["q5_dev_download_manifest_counts"]["n_restored_images"]
    assert len(all_paths) == contract["q5_dev_download_manifest_counts"]["n_total_unique_images"]

    print(
        json.dumps(
            {
                "event": "download_start",
                "n_lq": len(lq_paths),
                "n_restored": len(rest_paths),
                "n_total": len(all_paths),
                "workers": MAX_WORKERS,
            }
        ),
        flush=True,
    )

    t0 = time.monotonic()
    done = 0
    downloaded = 0
    cached = 0
    failed = []
    sizes = {}
    total_bytes = 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(download_one, p) for p in all_paths]
        for fut in concurrent.futures.as_completed(futs):
            rel, status, info = fut.result()
            done += 1
            if info is None:
                failed.append({"path": rel, "error": status})
            else:
                w, h, nbytes = info
                sizes[rel] = [w, h, nbytes]
                total_bytes += nbytes
                if status == "downloaded":
                    downloaded += 1
                else:
                    cached += 1
            if done % 100 == 0 or done == len(all_paths):
                elapsed = time.monotonic() - t0
                rate = done / max(elapsed, 1e-6)
                mb = total_bytes / (1024 * 1024)
                print(
                    json.dumps(
                        {
                            "done": done,
                            "total": len(all_paths),
                            "downloaded": downloaded,
                            "cached": cached,
                            "failed": len(failed),
                            "total_MB": round(mb, 1),
                            "img_per_sec": round(rate, 2),
                            "elapsed_sec": round(elapsed, 1),
                        }
                    ),
                    flush=True,
                )

    def res_stats(path_set):
        ws = sorted(sizes[p][0] for p in path_set if p in sizes)
        hs = sorted(sizes[p][1] for p in path_set if p in sizes)
        mps = sorted((sizes[p][0] * sizes[p][1]) / 1e6 for p in path_set if p in sizes)
        if not ws:
            return {}
        n = len(ws)
        return {
            "count": n,
            "width_min_med_p95_max": [ws[0], ws[n // 2], ws[int(0.95 * (n - 1))], ws[-1]],
            "height_min_med_p95_max": [hs[0], hs[n // 2], hs[int(0.95 * (n - 1))], hs[-1]],
            "mp_min_med_p95_max": [
                round(mps[0], 3),
                round(mps[n // 2], 3),
                round(mps[int(0.95 * (n - 1))], 3),
                round(mps[-1], 3),
            ],
        }

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "contract_sha256": contract["contract_sha256_excluding_self"],
        "n_expected": len(all_paths),
        "n_valid": len(sizes),
        "n_downloaded_new": downloaded,
        "n_cached": cached,
        "n_failed": len(failed),
        "failed_items": failed,
        "total_bytes": total_bytes,
        "total_GB": round(total_bytes / (1024 ** 3), 3),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "lq_resolution_stats": res_stats(lq_paths),
        "restored_resolution_stats": res_stats(rest_paths),
    }
    (RUN_DIR / "Q5_DOWNLOAD_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print("=== DOWNLOAD COMPLETE ===", json.dumps({k: v for k, v in manifest.items() if k != "failed_items"}, indent=2), flush=True)
    if failed:
        print("FAILED COUNT:", len(failed), "sample:", failed[:5], flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
