"""Image-level perceptual hash (64-bit DCT pHash + 64-bit dHash) overlap audit.

Compares all 450 Q5_DEV degraded source images (I_LQ) against:
  - All 523 FGRestore reference images (TRAIN_INNER + DEV + VAL; read-only hash check only!)
  - All 100 SRIQA-Bench restoration reference images

Flags any pair with pHash Hamming <= 10 OR dHash Hamming <= 10 for conservative inspection/exclusion.
"""

from fgrestore.paths import location, artifact_path
import csv
import datetime
import json
import os
import sys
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

CONTRACT_PATH = T02_HOME / "configs/Q5_CONTRACT.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
IMG_ROOT = T02_DATA / "datasets/llbench_q5_dev"
RUN_DIR = T02_DATA / "runs/gate_q5"

# Precompute 32x32 1D DCT-II matrix for fast exact pHash without extra deps
_N = 32
_K = np.arange(_N)[:, None]
_I = np.arange(_N)[None, :]
_DCT = np.cos(np.pi * (2 * _I + 1) * _K / (2 * _N))
_DCT[0] *= 1.0 / np.sqrt(2.0)
_DCT *= np.sqrt(2.0 / _N)


def compute_hashes(path: Path):
    with Image.open(path) as im:
        g = im.convert("L")
        # 64-bit DCT pHash
        arr32 = np.asarray(g.resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
        dct2 = _DCT @ arr32 @ _DCT.T
        low = dct2[:8, :8].flatten()
        med = np.median(low[1:])  # exclude DC term
        ph = (low > med).astype(np.uint8)
        # 64-bit dHash
        arr9 = np.asarray(g.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.float32)
        dh = (arr9[:, 1:] > arr9[:, :-1]).flatten().astype(np.uint8)
    return ph, dh


def main():
    contract = json.loads(CONTRACT_PATH.read_text())
    q5_dev_set = set(contract["trial_partitions"]["Q5_DEV_TRAIN"]) | set(
        contract["trial_partitions"]["Q5_DEV_EVAL"]
    )
    q5_items = {}
    missing_lq = []
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid in q5_dev_set and tid not in q5_items:
                p = IMG_ROOT / r["degraded_image_path"]
                if p.exists():
                    q5_items[tid] = (r["task"], r["dataset"], p)
                else:
                    missing_lq.append(tid)
    missing_lq = sorted(set(missing_lq))
    print(f"Intact Q5_DEV LQ={len(q5_items)}, Upstream-404 missing LQ={len(missing_lq)}", flush=True)

    # Collect FGRestore refs (all refs from IR_train.json)
    fg_rows = json.loads((F01_DATA / "annotations/IR_train.json").read_text())
    fg_refs = sorted({r["ref_image"] for r in fg_rows})
    fg_items = []
    for ref in fg_refs:
        p = F01_DATA / ref
        if p.exists():
            fg_items.append(("FGRestore", ref, p))
        else:
            # Find first image_nameA with this ref
            for r in fg_rows:
                if r["ref_image"] == ref and (F01_DATA / r["image_nameA"]).exists():
                    fg_items.append(("FGRestore_candA", ref, F01_DATA / r["image_nameA"]))
                    break

    # Collect SRIQA 100 unique contents (first restoration image per ref/content)
    sriqa_rows = [
        r for r in json.loads(SRIQA_PAIRS.read_text())
        if r.get("restoration_only") and r.get("eligible")
    ]
    sriqa_seen = {}
    for r in sriqa_rows:
        cid = r.get("content_id") or r.get("ref") or r["a"].split("/")[0]
        if cid not in sriqa_seen:
            p = SRIQA_ROOT / r["a"]
            if p.exists():
                sriqa_seen[cid] = p
    sriqa_items = [("SRIQA_Bench", cid, p) for cid, p in sorted(sriqa_seen.items())]

    print(f"Hashing Q5_DEV={len(q5_items)}, FGRestore={len(fg_items)}, SRIQA={len(sriqa_items)}...", flush=True)

    q5_tids = sorted(q5_items.keys())
    q5_ph = np.stack([compute_hashes(q5_items[t][2])[0] for t in q5_tids])
    q5_dh = np.stack([compute_hashes(q5_items[t][2])[1] for t in q5_tids])

    ref_items = fg_items + sriqa_items
    ref_ph = np.stack([compute_hashes(p)[0] for _, _, p in ref_items])
    ref_dh = np.stack([compute_hashes(p)[1] for _, _, p in ref_items])

    # Pairwise Hamming distance matrices: (N_q5, N_ref) using XOR on uint8 (0/1)
    ph_dist = np.bitwise_xor(q5_ph[:, None, :], ref_ph[None, :, :]).sum(axis=-1)
    dh_dist = np.bitwise_xor(q5_dh[:, None, :], ref_dh[None, :, :]).sum(axis=-1)

    flagged = []
    for i, tid in enumerate(q5_tids):
        min_ph_j = int(np.argmin(ph_dist[i]))
        min_dh_j = int(np.argmin(dh_dist[i]))
        d_ph = int(ph_dist[i, min_ph_j])
        d_dh = int(dh_dist[i, min_dh_j])
        if d_ph <= 10 or d_dh <= 10:
            j = min_ph_j if d_ph <= d_dh else min_dh_j
            flagged.append(
                {
                    "trial_id": tid,
                    "task": q5_items[tid][0],
                    "dataset": q5_items[tid][1],
                    "matched_corpus": ref_items[j][0],
                    "matched_ref": ref_items[j][1],
                    "phash_hamming": int(ph_dist[i, j]),
                    "dhash_hamming": int(dh_dist[i, j]),
                }
            )

    # Also check internal duplicate LQ inside Q5_DEV
    self_ph = np.bitwise_xor(q5_ph[:, None, :], q5_ph[None, :, :]).sum(axis=-1)
    np.fill_diagonal(self_ph, 99)
    internal_near_dups = []
    for i in range(len(q5_tids)):
        j = int(np.argmin(self_ph[i]))
        if j > i and int(self_ph[i, j]) <= 6:
            internal_near_dups.append(
                {
                    "trial_1": q5_tids[i],
                    "trial_2": q5_tids[j],
                    "phash_hamming": int(self_ph[i, j]),
                }
            )

    audit = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "n_q5_dev_lq_checked": len(q5_tids),
        "n_fgrestore_refs_checked": len(fg_items),
        "n_sriqa_contents_checked": len(sriqa_items),
        "threshold_hamming_le": 10,
        "min_phash_hamming_overall": int(ph_dist.min()),
        "min_dhash_hamming_overall": int(dh_dist.min()),
        "n_cross_corpus_flagged": len(flagged),
        "cross_corpus_flagged": flagged,
        "n_internal_near_dups_phash_le_6": len(internal_near_dups),
        "internal_near_dups": internal_near_dups,
    }
    out = RUN_DIR / "Q5_PHASH_AUDIT.json"
    out.write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
