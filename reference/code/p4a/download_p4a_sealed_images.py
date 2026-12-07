"""Download ONLY the 1,513 metadata-verified intact LL-Bench SEALED_FINAL_TEST trials for P4-A.

Strictly obeys P4_FINAL_CONTRACT_v2.1.json (SHA256 verified before download):
  - Asserts ZERO overlap with Q5_DEV (450) and EXCLUDED_OVERLAP_FLAGGED (193).
  - Resume-safe 24-worker hf-mirror.com downloader with atomic temp writes & PIL decode verification.
  - Logs EVERY upstream HTTP 404 / decode error without crashing; computes exact pre- vs post-download
    trial/pair counts and task/model-combo proportions per pre-registered hygiene rules.
"""

from fgrestore.paths import location, artifact_path
import collections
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
Q5_CONTRACT_PATH = T02_HOME / "configs/Q5_CONTRACT.json"
SEALED_AVAIL_PATH = T02_DATA / "runs/p3/SEALED_METADATA_AVAILABILITY.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
IMG_ROOT = T02_DATA / "datasets/llbench_p4a_sealed"
RUN_DIR = T02_DATA / "runs/p4a"
RUN_DIR.mkdir(parents=True, exist_ok=True)
IMG_ROOT.mkdir(parents=True, exist_ok=True)

EXPECTED_V21_SHA = "af76cd342f2f80bdded58f478679a6d5cdce0c0b727e4490e5b704d994d70ab5"
MIRROR_BASE = "https://huggingface.co/datasets/llbench/llbench-dataset/resolve/main/"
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
        sess.headers.update({"User-Agent": "Mozilla/5.0 (FGRestore_T02 P4-A)"})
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
    # Pre-execution automatic contract SHA256 integrity check!
    v21 = json.loads(CONTRACT_V21_PATH.read_text())
    v21_copy = dict(v21)
    claimed_sha = v21_copy.pop("contract_sha256_excluding_self")
    actual_sha = canonical_sha(v21_copy)
    assert claimed_sha == actual_sha == EXPECTED_V21_SHA, f"CONTRACT SHA MISMATCH: {actual_sha} != {EXPECTED_V21_SHA}"

    q5_c = json.loads(Q5_CONTRACT_PATH.read_text())
    q5_dev_set = set(q5_c["trial_partitions"]["Q5_DEV_TRAIN"]) | set(q5_c["trial_partitions"]["Q5_DEV_EVAL"])
    excl_set = set(q5_c["trial_partitions"]["EXCLUDED_OVERLAP_FLAGGED"])
    sealed_avail = json.loads(SEALED_AVAIL_PATH.read_text())
    intact_sealed = set(sealed_avail["intact_sealed_trial_ids"])
    assert len(intact_sealed) == 1513
    assert len(intact_sealed & q5_dev_set) == 0
    assert len(intact_sealed & excl_set) == 0

    lq_paths = set()
    rest_paths = set()
    trial_lq = {}
    trial_task = {}
    tm_rest = {}
    tm_type = {}
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid in intact_sealed:
                lq_p = r["degraded_image_path"]
                rs_p = r["restored_image_path"]
                lq_paths.add(lq_p)
                rest_paths.add(rs_p)
                trial_lq[tid] = lq_p
                trial_task[tid] = r["task"]
                tm_rest[(tid, r["model"])] = rs_p
                tm_type[(tid, r["model"])] = "LGM" if r["model_type"] == "large_generative_model" else "Spec"

    all_paths = sorted(lq_paths | rest_paths)
    print(
        json.dumps(
            {
                "event": "p4a_download_start",
                "contract_v21_sha256": actual_sha,
                "n_trials": len(intact_sealed),
                "n_lq": len(lq_paths),
                "n_restored": len(rest_paths),
                "n_total_images": len(all_paths),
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
            if done % 500 == 0 or done == len(all_paths):
                elapsed = time.monotonic() - t0
                rate = done / max(elapsed, 1e-6)
                gb = total_bytes / (1024 ** 3)
                print(
                    json.dumps(
                        {
                            "done": done,
                            "total": len(all_paths),
                            "downloaded": downloaded,
                            "cached": cached,
                            "failed": len(failed),
                            "total_GB": round(gb, 2),
                            "img_per_sec": round(rate, 2),
                            "elapsed_sec": round(elapsed, 1),
                        }
                    ),
                    flush=True,
                )

    # Audit pre- vs post-download trials, partial-candidate trials, pairs, task & combo proportions
    valid_set = set(sizes.keys())
    intact_lq_trials = [tid for tid in sorted(intact_sealed) if trial_lq[tid] in valid_set]
    missing_lq_trials = [tid for tid in sorted(intact_sealed) if trial_lq[tid] not in valid_set]

    trial_cand_counts = collections.defaultdict(lambda: [0, 0])  # [valid, total]
    for (tid, m), rp in tm_rest.items():
        trial_cand_counts[tid][1] += 1
        if rp in valid_set:
            trial_cand_counts[tid][0] += 1

    retained_trials = [tid for tid in intact_lq_trials if trial_cand_counts[tid][0] >= 2]
    partial_cand_trials = [tid for tid in retained_trials if trial_cand_counts[tid][0] < trial_cand_counts[tid][1]]
    dropped_lt2_trials = [tid for tid in intact_lq_trials if trial_cand_counts[tid][0] < 2]
    retained_set = set(retained_trials)

    pre_task_pairs, post_task_pairs = collections.Counter(), collections.Counter()
    pre_combo_pairs, post_combo_pairs = collections.Counter(), collections.Counter()
    pre_total_pairs, post_total_pairs = 0, 0
    with (META_DIR / "pairwise_quality_preferences.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in intact_sealed or r["final_preference"] == "tie":
                continue
            m1, m2 = r["model1"], r["model2"]
            if (tid, m1) not in tm_rest or (tid, m2) not in tm_rest:
                continue
            combo = "+".join(sorted([tm_type[(tid, m1)], tm_type[(tid, m2)]]))
            pre_total_pairs += 1
            pre_task_pairs[trial_task[tid]] += 1
            pre_combo_pairs[combo] += 1
            if tid in retained_set and tm_rest[(tid, m1)] in valid_set and tm_rest[(tid, m2)] in valid_set:
                post_total_pairs += 1
                post_task_pairs[trial_task[tid]] += 1
                post_combo_pairs[combo] += 1

    manifest = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "contract_v21_sha256": actual_sha,
        "n_expected_images": len(all_paths),
        "n_valid_images": len(sizes),
        "n_downloaded_new": downloaded,
        "n_cached": cached,
        "n_failed_images": len(failed),
        "failed_by_reason": dict(collections.Counter(x["error"] for x in failed)),
        "total_bytes": total_bytes,
        "total_GB": round(total_bytes / (1024 ** 3), 3),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
        "trial_accounting": {
            "expected_metadata_intact_trials": len(intact_sealed),
            "downloaded_intact_lq_trials": len(intact_lq_trials),
            "missing_lq_trials_excluded": len(missing_lq_trials),
            "dropped_lt2_candidates_trials": len(dropped_lt2_trials),
            "retained_trials_ge2_cands": len(retained_trials),
            "partial_candidate_trials_retained": len(partial_cand_trials),
        },
        "pair_accounting": {
            "pre_download_nontie_pairs": pre_total_pairs,
            "post_download_nontie_pairs": post_total_pairs,
            "excluded_pairs_missing_files": pre_total_pairs - post_total_pairs,
            "pre_combo_counts": dict(pre_combo_pairs),
            "post_combo_counts": dict(post_combo_pairs),
            "pre_task_counts": dict(pre_task_pairs),
            "post_task_counts": dict(post_task_pairs),
        },
        "retained_trial_ids": retained_trials,
        "failed_items": failed,
    }
    (RUN_DIR / "P4A_DOWNLOAD_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    (RUN_DIR / "P4A_DOWNLOAD_DONE.flag").write_text(manifest["created_utc"] + "\n")
    print(
        "=== P4-A DOWNLOAD COMPLETE ===",
        json.dumps({k: v for k, v in manifest.items() if k not in ("retained_trial_ids", "failed_items")}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
