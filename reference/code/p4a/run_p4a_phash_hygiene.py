"""P4-A Pre-Evaluation Image-Level Perceptual Hash Hygiene & Burst Clustering.

Strictly enforces P4_FINAL_CONTRACT_v2.1.json pre-eval hygiene rules:
  1. Computes exact 64-bit DCT pHash (identical to Q5 check_phash_overlap.py) for ALL retained P4-A sealed I_LQ.
  2. Compares against:
       - ALL 256 intact Q5_DEV_TRAIN I_LQ -> HARD EXCLUDE any sealed trial with pHash <= 6!
       - ALL 125 intact Q5_DEV_EVAL I_LQ  -> FLAG any sealed trial with pHash <= 6 for sensitivity audit!
       - ALL 523 FGRestore refs + 100 SRIQA contents -> Audit cross-corpus pHash <= 6 & <= 10!
  3. Builds connected components of retained post-clean sealed trials with internal pHash <= 6
     (especially LoLv2 consecutive frames) -> assigns `cluster_id` as the Bootstrap resampling unit!
"""

from fgrestore.paths import location, artifact_path
import collections
import concurrent.futures
import csv
import datetime
import json
import os
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image

sys.dont_write_bytecode = True
for k in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[k] = "4"

T02_HOME = location('home')
T02_DATA = location('data')
F01_DATA = location('fgrestore')
SRIQA_ROOT = location('sriqa')
SRIQA_PAIRS = location('sriqa_pairs')

Q55_CONTRACT_PATH = T02_HOME / "configs/Q55_CONTRACT.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
DEV_IMG_ROOT = T02_DATA / "datasets/llbench_q5_dev"
SEALED_IMG_ROOT = T02_DATA / "datasets/llbench_p4a_sealed"
RUN_DIR = T02_DATA / "runs/p4a"

_N = 32
_K = np.arange(_N)[:, None]
_I = np.arange(_N)[None, :]
_DCT = np.cos(np.pi * (2 * _I + 1) * _K / (2 * _N))
_DCT[0] *= 1.0 / np.sqrt(2.0)
_DCT *= np.sqrt(2.0 / _N)


def compute_phash(path: Path):
    with Image.open(path) as im:
        g = im.convert("L")
        arr32 = np.asarray(g.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
        dct2 = _DCT @ arr32 @ _DCT.T
        low = dct2[:8, :8].flatten()
        med = np.median(low[1:])
        return (low > med).astype(np.uint8)


def main():
    dl_m = json.loads((RUN_DIR / "P4A_DOWNLOAD_MANIFEST.json").read_text())
    q55_c = json.loads(Q55_CONTRACT_PATH.read_text())
    retained_sealed = sorted(dl_m["retained_trial_ids"])
    dev_train_tids = sorted(q55_c["trial_partitions_intact"]["Q5_DEV_TRAIN"])
    dev_eval_tids = sorted(q55_c["trial_partitions_intact"]["Q5_DEV_EVAL_FULL_125"])
    dev_all_set = set(dev_train_tids) | set(dev_eval_tids)
    sealed_set = set(retained_sealed)

    trial_lq = {}
    trial_meta = {}
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid in sealed_set and tid not in trial_lq:
                trial_lq[tid] = SEALED_IMG_ROOT / r["degraded_image_path"]
                trial_meta[tid] = (r["task"], r["dataset"])
            elif tid in dev_all_set and tid not in trial_lq:
                trial_lq[tid] = DEV_IMG_ROOT / r["degraded_image_path"]
                trial_meta[tid] = (r["task"], r["dataset"])

    def hash_many(label, paths):
        t0 = time.monotonic()
        res = [None] * len(paths)
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
            fut_to_i = {ex.submit(compute_phash, p): i for i, p in enumerate(paths)}
            for fut in concurrent.futures.as_completed(fut_to_i):
                res[fut_to_i[fut]] = fut.result()
                done += 1
                if done % 300 == 0 or done == len(paths):
                    print(f"  [{label}] {done}/{len(paths)} ({time.monotonic()-t0:.1f}s)", flush=True)
        return np.stack(res)

    print(f"Computing pHash (12 threads) for sealed={len(retained_sealed)}, dev_train={len(dev_train_tids)}, dev_eval={len(dev_eval_tids)}...", flush=True)
    sealed_ph = hash_many("sealed", [trial_lq[t] for t in retained_sealed])
    tr_ph = hash_many("dev_train", [trial_lq[t] for t in dev_train_tids])
    ev_ph = hash_many("dev_eval", [trial_lq[t] for t in dev_eval_tids])

    # Cross-corpus refs (FGRestore + SRIQA)
    fg_rows = json.loads((F01_DATA / "annotations/IR_train.json").read_text())
    fg_refs = sorted({r["ref_image"] for r in fg_rows})
    ext_items = []
    for ref in fg_refs:
        p = F01_DATA / ref
        if p.exists():
            ext_items.append(("FGRestore", ref, p))
        else:
            for r in fg_rows:
                if r["ref_image"] == ref and (F01_DATA / r["image_nameA"]).exists():
                    ext_items.append(("FGRestore_candA", ref, F01_DATA / r["image_nameA"]))
                    break
    sriqa_rows = [r for r in json.loads(SRIQA_PAIRS.read_text()) if r.get("restoration_only") and r.get("eligible")]
    s_seen = {}
    for r in sriqa_rows:
        cid = r.get("content_id") or r.get("ref") or r["a"].split("/")[0]
        if cid not in s_seen and (SRIQA_ROOT / r["a"]).exists():
            s_seen[cid] = SRIQA_ROOT / r["a"]
    for cid, p in sorted(s_seen.items()):
        ext_items.append(("SRIQA_Bench", cid, p))
    ext_ph = hash_many("fg_sriqa", [p for _, _, p in ext_items])

    # Distances: chunked for speed & low RAM
    def min_dist_matches(a_ph, b_ph, a_ids, b_ids, thresh=6):
        matches = []
        min_all = 99
        for i in range(len(a_ids)):
            d = np.bitwise_xor(a_ph[i : i + 1], b_ph).sum(axis=-1)
            j = int(np.argmin(d))
            dv = int(d[j])
            if dv < min_all:
                min_all = dv
            if dv <= thresh:
                matches.append({"sealed_trial": a_ids[i], "matched_id": b_ids[j], "phash_hamming": dv, "task": trial_meta[a_ids[i]][0], "dataset": trial_meta[a_ids[i]][1]})
        return min_all, matches

    min_tr, tr_matches = min_dist_matches(sealed_ph, tr_ph, retained_sealed, dev_train_tids, thresh=6)
    min_ev, ev_matches = min_dist_matches(sealed_ph, ev_ph, retained_sealed, dev_eval_tids, thresh=6)
    min_ext, ext_matches_le6 = min_dist_matches(sealed_ph, ext_ph, retained_sealed, [f"{c}:{rid}" for c, rid, _ in ext_items], thresh=6)
    _, ext_matches_le10 = min_dist_matches(sealed_ph, ext_ph, retained_sealed, [f"{c}:{rid}" for c, rid, _ in ext_items], thresh=10)

    excl_train_set = {m["sealed_trial"] for m in tr_matches}
    flag_eval_set = {m["sealed_trial"] for m in ev_matches if m["sealed_trial"] not in excl_train_set}
    clean_sealed = [t for t in retained_sealed if t not in excl_train_set]

    # Internal sealed burst connected components (pHash <= 6) among clean_sealed!
    clean_idx = [retained_sealed.index(t) for t in clean_sealed]
    c_ph = sealed_ph[clean_idx]
    n_c = len(clean_sealed)
    parent = list(range(n_c))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    internal_edges = []
    for i in range(n_c):
        if i + 1 < n_c:
            d = np.bitwise_xor(c_ph[i : i + 1], c_ph[i + 1 :]).sum(axis=-1)
            hits = np.where(d <= 6)[0]
            for h in hits:
                j = i + 1 + int(h)
                union(i, j)
                internal_edges.append({"trial_1": clean_sealed[i], "trial_2": clean_sealed[j], "phash_hamming": int(d[h]), "dataset": trial_meta[clean_sealed[i]][1]})

    comp_map = collections.defaultdict(list)
    for i, tid in enumerate(clean_sealed):
        comp_map[find(i)].append(tid)

    trial_to_cluster = {}
    multi_clusters = []
    for cid_num, (_, members) in enumerate(sorted(comp_map.items(), key=lambda x: x[1][0])):
        cname = f"cl_{cid_num:04d}"
        for m in members:
            trial_to_cluster[m] = cname
        if len(members) > 1:
            multi_clusters.append({"cluster_id": cname, "size": len(members), "members": members})

    out = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_retained_pre_phash": len(retained_sealed),
        "cross_split_train_phash_le6": {"min_hamming": min_tr, "n_excluded": len(excl_train_set), "matches": tr_matches},
        "cross_split_eval_phash_le6": {"min_hamming": min_ev, "n_flagged_for_sensitivity": len(flag_eval_set), "matches": ev_matches},
        "cross_corpus_fg_sriqa": {"min_hamming": min_ext, "n_le6": len(ext_matches_le6), "n_le10": len(ext_matches_le10), "matches_le6": ext_matches_le6},
        "n_clean_sealed_trials": len(clean_sealed),
        "n_clean_sealed_excluding_eval_neardups": len(clean_sealed) - len(flag_eval_set),
        "internal_burst_clustering_phash_le6": {
            "n_edges": len(internal_edges),
            "n_unique_bootstrap_clusters": len(comp_map),
            "n_multi_trial_clusters": len(multi_clusters),
            "max_cluster_size": max((len(v) for v in comp_map.values()), default=0),
            "multi_clusters_sample": multi_clusters[:20],
        },
        "clean_sealed_trial_ids": clean_sealed,
        "flagged_eval_neardup_trial_ids": sorted(flag_eval_set),
        "trial_to_cluster": trial_to_cluster,
    }
    (RUN_DIR / "P4A_PHASH_HYGIENE.json").write_text(json.dumps(out, indent=2))
    print(
        "=== P4-A PHASH HYGIENE COMPLETE ===",
        json.dumps({k: v for k, v in out.items() if k not in ("clean_sealed_trial_ids", "trial_to_cluster")}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
