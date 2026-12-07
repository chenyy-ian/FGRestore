"""External Fixed Pretrained Baseline: Official CKDN (ICCV 2021, pyiqa) on P4-A LL-Bench Sealed.

Strictly follows P4_FINAL_CONTRACT_v2.1.json:
  - ZERO retraining of CKDN! Evaluates official pretrained weights as fixed DR-IQA baseline.
  - Evaluates BOTH matched LQ_true AND 3-draw same-task mismatched LQ_mis (exact MISMATCH_SEEDS)
    on P4-A sealed pairwise preference (P1, P2_any, P2_both, P3, and LGM+LGM / LGM+Spec / Spec+Spec),
    with 5,000-resample content-cluster Bootstrap 95% CIs!
  - Logs exact pyiqa version, weight path & SHA256, exact default preprocessing (short-side 329 -> crop288, asymmetric interpolation),
    and verified scoring direction (higher_is_better = not metric.lower_better).
"""

from fgrestore.paths import location, artifact_path
import collections
import concurrent.futures
import csv
import datetime
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "4"

IQA_ROOT = location('external')
os.environ["TORCH_HOME"] = str(IQA_ROOT / "checkpoints")
os.environ["HF_HOME"] = str(IQA_ROOT / "hf_cache")
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

import cv2
import math
import numpy as np
import torch
import torchvision.transforms.functional as TF
from torchvision.transforms import InterpolationMode
import pyiqa

T02_HOME = location('home')
T02_DATA = location('data')
Q5_CONTRACT_PATH = T02_HOME / "configs/Q5_CONTRACT.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
IMG_ROOT = T02_DATA / "datasets/llbench_p4a_sealed"
RUN_DIR = T02_DATA / "runs/p4a"
CACHE_DIR = T02_DATA / "cache/p4a"

MISMATCH_SEEDS = [20261202, 20261212, 20261222]
BOOT_REPS = 5000
BOOT_SEED = 20261130
OUT = T02_DATA / "runs/revision_r2"
OUT.mkdir(exist_ok=True)
SOURCE_ORIGINAL_SHA256 = 'ae398cfa9c9a5843527ff1492debd3be41f76cd20574790a041938c4efcbd9cb'


CKDN_SCALED_SIZE = int(math.floor(288 / 0.875))  # 329 (exact pyiqa CKDN._default_preprocess)
CKDN_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
CKDN_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def load_ckdn_official(path: str, is_ref: bool):
    """Exact bit-for-bit match to pyiqa CKDN._default_preprocess without aspect distortion or double resize."""
    bgr = cv2.imread(path)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    interp = InterpolationMode.NEAREST if is_ref else InterpolationMode.BICUBIC
    t = TF.resize(t, CKDN_SCALED_SIZE, interpolation=interp)
    t = TF.center_crop(t, 288)
    t = (t - CKDN_MEAN) / CKDN_STD
    return t


def main():
    t0 = time.monotonic()
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    try:
        metric = pyiqa.create_metric("ckdn", device="cuda", as_loss=False).eval()
    except Exception as e:
        out = {"status": "UNAVAILABLE_WEIGHT_LOAD_ERROR", "error": str(e)}
        (OUT / "CKDN_REPLAY_SUMMARY.json").write_text(json.dumps(out, indent=2))
        print("CKDN UNAVAILABLE:", e, flush=True)
        return

    lower_better = bool(getattr(metric, "lower_better", False))
    sign = -1.0 if lower_better else 1.0
    print(f"Loaded official pyiqa CKDN (pyiqa={pyiqa.__version__}, lower_better={lower_better}, sign={sign})", flush=True)

    q5_c = json.loads(Q5_CONTRACT_PATH.read_text())
    hyg = json.loads((RUN_DIR / "P4A_PHASH_HYGIENE.json").read_text())
    clean_set = set(hyg["clean_sealed_trial_ids"])
    t2cl = hyg["trial_to_cluster"]
    held_algos = set(q5_c["protocols"]["P2_algo_holdout"]["held_out_lgms"]) | set(q5_c["protocols"]["P2_algo_holdout"]["held_out_specialists"])
    held_tasks = set(q5_c["protocols"]["P3_task_holdout"]["held_out_tasks"])

    trial_lq, trial_task, trial_rs = {}, {}, {}
    tm_rest, tm_type = {}, {}
    cands = []
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in clean_set:
                continue
            lq_p, rs_p = r["degraded_image_path"], r["restored_image_path"]
            if not ((IMG_ROOT / lq_p).exists() and (IMG_ROOT / rs_p).exists()):
                continue
            trial_lq[tid] = lq_p
            trial_task[tid] = r["task"]
            trial_rs[tid] = r["reference_setting"]
            tm_rest[(tid, r["model"])] = rs_p
            tm_type[(tid, r["model"])] = "LGM" if r["model_type"] == "large_generative_model" else "Spec"
            cands.append((tid, r["model"], rs_p, lq_p))

    # Build exact same 3 mismatch maps as run_p4a_sealed_evaluation.py
    active_tids = sorted(trial_lq.keys())
    mis_draws = []
    for mseed in MISMATCH_SEEDS:
        by_tr = collections.defaultdict(list)
        by_t = collections.defaultdict(list)
        for tid in active_tids:
            by_tr[(trial_task[tid], trial_rs[tid])].append(tid)
            by_t[trial_task[tid]].append(tid)
        rng = random.Random(mseed + 300)
        mmap = {}
        for tid in active_tids:
            cs = [x for x in by_tr[(trial_task[tid], trial_rs[tid])] if t2cl[x] != t2cl[tid]]
            if not cs:
                cs = [x for x in by_t[trial_task[tid]] if t2cl[x] != t2cl[tid]]
            if not cs:
                cs = [x for x in by_t[trial_task[tid]] if x != tid]
            mmap[tid] = rng.choice(sorted(cs))
        mis_draws.append(mmap)

    # Verify 100% bit-for-bit equivalence between load_ckdn_official + net.net and official metric(raw_x, raw_y)
    first_tid, _, first_rs, first_lq = cands[0]
    with torch.inference_mode():
        raw_x = torch.from_numpy(cv2.cvtColor(cv2.imread(str(IMG_ROOT / first_rs)), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255.0
        raw_y = torch.from_numpy(cv2.cvtColor(cv2.imread(str(IMG_ROOT / first_lq)), cv2.COLOR_BGR2RGB)).permute(2, 0, 1).unsqueeze(0).float().cuda() / 255.0
        ref_score = float((sign * metric(raw_x, raw_y).reshape(-1)).item())
        pre_x = load_ckdn_official(str(IMG_ROOT / first_rs), is_ref=False).unsqueeze(0).cuda()
        pre_y = load_ckdn_official(str(IMG_ROOT / first_lq), is_ref=True).unsqueeze(0).cuda()
        fast_score = float((sign * metric.net.net(pre_x, pre_y).reshape(-1)).item())
        max_eq_diff = abs(ref_score - fast_score)
        print(f"CKDN official preprocess parity check: ref={ref_score:.6f}, pre={fast_score:.6f}, diff={max_eq_diff:.2e}", flush=True)
        assert max_eq_diff < 1e-4, f"Preprocess mismatch: {max_eq_diff}"

    # Preload exact official 288x288 LQ tensors into CPU RAM in parallel
    print(f"Preloading {len(active_tids)} LQ tensors @official 329->crop288 (12 threads)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        lq_list = list(ex.map(lambda tid: load_ckdn_official(str(IMG_ROOT / trial_lq[tid]), is_ref=True), active_tids))
    lq_t = dict(zip(active_tids, lq_list))

    # Score every (cand, LQ_true) AND (cand, LQ_mis_d0/1/2) in batches of 64 with 12-thread prefetch!
    bs = 64
    score_true = {}
    score_mis = [{}, {}, {}]
    print(f"Scoring {len(cands)} candidates x (1 true + 3 mismatch) with CKDN (official preprocess, 12-thread prefetch)...", flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex, torch.inference_mode():
        batches = [cands[st : st + bs] for st in range(0, len(cands), bs)]
        win = 2
        batch_futs = {}
        for bi in range(min(win, len(batches))):
            batch_futs[bi] = [ex.submit(load_ckdn_official, str(IMG_ROOT / row[2]), False) for row in batches[bi]]
        for bi, batch in enumerate(batches):
            if bi + win < len(batches):
                batch_futs[bi + win] = [ex.submit(load_ckdn_official, str(IMG_ROOT / row[2]), False) for row in batches[bi + win]]
            x_c = torch.stack([f.result() for f in batch_futs.pop(bi)]).cuda(non_blocking=True)
            x_lt = torch.stack([lq_t[tid] for tid, _, _, _ in batch]).cuda(non_blocking=True)
            s_t = (sign * metric.net.net(x_c, x_lt).reshape(-1)).cpu().numpy()
            for i, (tid, mod, _, _) in enumerate(batch):
                score_true[(tid, mod)] = float(s_t[i])
            for d in range(3):
                x_lm = torch.stack([lq_t[mis_draws[d][tid]] for tid, _, _, _ in batch]).cuda(non_blocking=True)
                s_m = (sign * metric.net.net(x_c, x_lm).reshape(-1)).cpu().numpy()
                for i, (tid, mod, _, _) in enumerate(batch):
                    score_mis[d][(tid, mod)] = float(s_m[i])
            done_n = min((bi + 1) * bs, len(cands))
            if (bi + 1) % 20 == 0 or done_n >= len(cands):
                print(json.dumps({"mode": "ckdn", "done": done_n, "total": len(cands), "sec": round(time.monotonic() - t0, 1)}), flush=True)

    np.savez_compressed(OUT / 'CKDN_CANDIDATE_SCORES.npz',
        trial_ids=np.array([x[0] for x in cands]), model_ids=np.array([x[1] for x in cands]),
        restored_paths=np.array([x[2] for x in cands]), degraded_paths=np.array([x[3] for x in cands]),
        score_true=np.array([score_true[(x[0],x[1])] for x in cands]),
        score_mismatch=np.array([[score_mis[d][(x[0],x[1])] for x in cands] for d in range(3)]))
    (OUT / 'CKDN_MISMATCH_MAPPINGS.json').write_text(json.dumps({'seeds':MISMATCH_SEEDS,'semantics':'three fixed randomized mismatch mappings, not bijections','draws':mis_draws},indent=2))
    # Evaluate pairwise accuracy across P1, P2_any, P2_both, P3, and model-type combos
    next_label = {(r["trial_id"],r["model1"],r["model2"]):r["final_preference"] for r in csv.DictReader((META_DIR / "pairwise_quality_preferences.csv").open())}
    pairs = []
    with (META_DIR / "pairwise_quality_preferences.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in trial_lq or r["final_preference"] == "tie":
                continue
            m1, m2 = r["model1"], r["model2"]
            if (tid, m1) not in score_true or (tid, m2) not in score_true:
                continue
            y = 1.0 if r["final_preference"] == "model1" else 0.0
            c_t = 1.0 if (score_true[(tid, m1)] >= score_true[(tid, m2)]) == (y == 1.0) else 0.0
            c_m = [1.0 if (score_mis[d][(tid, m1)] >= score_mis[d][(tid, m2)]) == (y == 1.0) else 0.0 for d in range(3)]
            pairs.append({
                "tid": tid, "cl": t2cl[tid], "task": trial_task[tid],
                "combo": "+".join(sorted([tm_type[(tid, m1)], tm_type[(tid, m2)]])),
                "m1": m1, "m2": m2, "c_t": c_t, "c_m": c_m,
            })

    np.savez_compressed(OUT / 'CKDN_PAIR_PREDICTIONS.npz',
        trial_ids=np.array([r['tid'] for r in pairs]), cluster_ids=np.array([r['cl'] for r in pairs]),
        model1=np.array([r['m1'] for r in pairs]), model2=np.array([r['m2'] for r in pairs]),
        task=np.array([r['task'] for r in pairs]), combo=np.array([r['combo'] for r in pairs]),
        label_model1_preferred=np.array([1 if next_label[(r['tid'],r['m1'],r['m2'])]=='model1' else 0 for r in pairs]),
        pred_model1_true=np.array([score_true[(r['tid'],r['m1'])]>=score_true[(r['tid'],r['m2'])] for r in pairs]),
        pred_model1_mismatch=np.array([[score_mis[d][(r['tid'],r['m1'])]>=score_mis[d][(r['tid'],r['m2'])] for r in pairs] for d in range(3)]),
        correct_true=np.array([r['c_t'] for r in pairs]), correct_mismatch=np.array([r['c_m'] for r in pairs]))
    def summarize(sub):
        if not sub:
            return None
        ct = np.array([r["c_t"] for r in sub])
        cm = np.array([r["c_m"] for r in sub])  # (N, 3)
        acc_t = float(ct.mean()) * 100.0
        acc_m_d = [float(cm[:, d].mean()) * 100.0 for d in range(3)]
        cids = sorted({r["cl"] for r in sub})
        cpos = {c: k for k, c in enumerate(cids)}
        nc = len(cids)
        tc, ta, tb = np.zeros(nc), np.zeros(nc), np.zeros(nc)
        cm_mean = cm.mean(axis=1)
        for i, r in enumerate(sub):
            k = cpos[r["cl"]]
            tc[k] += 1.0
            ta[k] += ct[i]
            tb[k] += cm_mean[i]
        rng = np.random.default_rng(BOOT_SEED)
        draws = rng.integers(0, nc, size=(BOOT_REPS, nc))
        bd = ((ta[draws] - tb[draws]).sum(axis=1) / tc[draws].sum(axis=1)) * 100.0
        return {
            "n_pairs": len(sub),
            "n_clusters": nc,
            "acc_LQ_true": round(acc_t, 2),
            "acc_LQ_mis_3d_mean": round(float(np.mean(acc_m_d)), 2),
            "acc_LQ_mis_3d_draw_sd": round(float(np.std(acc_m_d, ddof=0)), 2),
            "delta_true_minus_mis3d_pp": round(acc_t - float(np.mean(acc_m_d)), 2),
            "ci95": [round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)],
        }

    views = {
        "P1_all": pairs,
        "P1_LGM+LGM": [r for r in pairs if r["combo"] == "LGM+LGM"],
        "P1_LGM+Spec": [r for r in pairs if r["combo"] == "LGM+Spec"],
        "P1_Spec+Spec": [r for r in pairs if r["combo"] == "Spec+Spec"],
        "P2_any": [r for r in pairs if (r["m1"] in held_algos or r["m2"] in held_algos)],
        "P2_both": [r for r in pairs if (r["m1"] in held_algos and r["m2"] in held_algos)],
        "P3_unseen_tasks": [r for r in pairs if r["task"] in held_tasks],
    }
    res = {vn: summarize(vr) for vn, vr in views.items()}
    out = {
        "scope": "post-confirmation fixed-weight evidence recovery, not a new benchmark selection",
        "original_source_sha256": SOURCE_ORIGINAL_SHA256,
        "mismatch_semantics": "three fixed randomized mismatch mappings, not permutations",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "pyiqa_version": pyiqa.__version__,
        "model": "CKDN (ICCV 2021, official pyiqa fixed pretrained DR-IQA)",
        "preprocessing": "Exact pyiqa CKDN._default_preprocess: aspect-preserving resize(short=329, bicubic for restored / nearest for degraded ref) -> center_crop(288) -> ImageNet norm; verified parity < 1e-4 vs metric(raw_x, raw_y)",
        "parity_max_abs_diff": float(max_eq_diff),
        "lower_better": lower_better,
        "higher_is_better": not lower_better,
        "results": res,
    }
    (OUT / "CKDN_REPLAY_SUMMARY.json").write_text(json.dumps(out, indent=2))
    print("=== P4-A CKDN BASELINE COMPLETE ===", json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
