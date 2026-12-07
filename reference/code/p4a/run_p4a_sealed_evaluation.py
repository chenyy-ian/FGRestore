"""P4-A LL-Bench Sealed One-Shot Confirmatory Evaluation (Strict Contract v2.1 Execution).

Implements EVERY mandatory verification & statistical rule in P4_FINAL_CONTRACT_v2.1.json:
  1. Automatic pre-execution integrity check: verifies Contract v2.1 SHA256 (af76cd34...) AND all 387
     frozen P4-A checkpoint .pt files byte-for-byte against P4_FROZEN_CHECKPOINT_MANIFEST.json.
  2. Strict per-protocol frozen checkpoint loading (ZERO training on sealed!):
       - P1 sealed -> ONLY P1_content_dedup122 checkpoints (256t all)
       - P2 sealed -> ONLY P2_algo_dedup122 checkpoints (256t excl 13 held-out algos)
       - P3 sealed -> ONLY P3_task_unseen96 checkpoints (191t excl 4 held-out tasks)
  3. Exact 6 single-scalar Holm-Bonferroni Primary Confirmatory Tests (T1..T6, m=6, FWER alpha=0.05)
     with content-cluster Bootstrap (cluster_id from pHash hygiene, B=5,000, +1/(B+1) p-value floor),
     reporting BOTH raw & Holm-adjusted p-values AND 95% CIs:
       - T1 (H1a): P1 CLIP_ML_NR - HiRQA_NR Pairwise ACC (one-sided > 0)
       - T2 (H1b): P3 CLIP_ML_NR - HiRQA_NR Pairwise ACC (one-sided > 0)
       - T3 (H2a): P2_any CLIP_ML LQ_true - mis_eval_3d Pairwise ACC (two-sided != 0; separate +1.5pp check)
       - T4 (H2b): P2 CLIP_ML LQ_true - mis_eval_3d Hallucination Pooled AUPRC (one-sided > 0)
       - T5 (H3a): P3 CLIP_ML Pooled AUPRC(LQ_true) - Pooled AUPRC(NR) (one-sided < 0)
       - T6 (H3b): P3 QualiCLIP Pooled AUPRC(LQ_true) - Pooled AUPRC(NR) (one-sided < 0)
  4. Mandatory sensitivity check excluding Q5_DEV_EVAL pHash <= 6 near-duplicates alongside primary results.
  5. Full secondary matrices (Table I Panel A incl. Spec+Spec, Table II Panel A/B across all 3 backbones,
     Table III Panel A Fix/Break + SoftOracle & Panel B P3 4-task breakdown + Brier/LogLoss/ECE + TaskZ/TrialZ)
     and saves P3 risk scores for Figure 1.
"""

from fgrestore.paths import location, artifact_path
import collections
import concurrent.futures
import csv
import datetime
import hashlib
import json
import math
import multiprocessing
import os
import random
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch

T02_HOME = location('home')
T02_DATA = location('data')
sys.path.insert(0, str(T02_HOME / "code/p3"))
import run_p3_unified_audit as p3u

CONTRACT_V21_PATH = T02_HOME / "configs/P4_FINAL_CONTRACT_v2.1.json"
Q5_CONTRACT_PATH = T02_HOME / "configs/Q5_CONTRACT.json"
CKPT_MANIFEST_PATH = T02_DATA / "runs/p3/P4_FROZEN_CHECKPOINT_MANIFEST.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
CACHE_P4A = T02_DATA / "cache/p4a"
RUN_DIR = T02_DATA / "runs/p4a"
RUN_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_V21_SHA = "af76cd342f2f80bdded58f478679a6d5cdce0c0b727e4490e5b704d994d70ab5"
EXPECTED_CKPT_MANIFEST_SHA = "6886025125de2cecc1bebee561ae41798ed128ea4d774b8d37822137a01ade88"
SEEDS = [20261130, 20261131, 20261132]
MISMATCH_SEEDS = [20261202, 20261212, 20261222]
BOOT_REPS = 5000
BOOT_SEED = 20261130


def canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_pre_execution_integrity():
    """Contract v2.1 Rule 4: automatic verification of contract & all 387 P4-A frozen checkpoints."""
    v21 = json.loads(CONTRACT_V21_PATH.read_text())
    v21_c = dict(v21)
    v21_sha = v21_c.pop("contract_sha256_excluding_self")
    assert v21_sha == canonical_sha(v21_c) == EXPECTED_V21_SHA, "Contract v2.1 SHA256 verification FAILED!"

    mf = json.loads(CKPT_MANIFEST_PATH.read_text())
    mf_c = dict(mf)
    mf_sha = mf_c.pop("manifest_sha256_excluding_self")
    assert mf_sha == canonical_sha(mf_c) == EXPECTED_CKPT_MANIFEST_SHA, "Checkpoint manifest SHA256 FAILED!"

    checked = 0
    for pname, pv in mf["p4a_pairwise"].items():
        for arm, seeds in pv["checkpoints"].items():
            for s, info in seeds.items():
                p = artifact_path(info["path"])
                assert p.exists() and p.stat().st_size == info["bytes"] and file_sha256(p) == info["sha256"], f"CORRUPT CKPT: {p}"
                checked += 1
    for bb, bv in mf["p4a_probes"].items():
        for pname, pv in bv.items():
            for arm, seeds in pv["checkpoints"].items():
                for s, info in seeds.items():
                    p = artifact_path(info["path"])
                    assert p.exists() and p.stat().st_size == info["bytes"] and file_sha256(p) == info["sha256"], f"CORRUPT CKPT: {p}"
                    checked += 1
    assert checked == 387, f"Expected 387 P4-A checkpoints, verified {checked}"
    print(f"=== PRE-EXECUTION INTEGRITY PASS: Contract v2.1 OK + {checked}/387 P4-A checkpoints SHA256 OK ===", flush=True)
    return v21, mf


def compute_brier_logloss_ece(y_true, y_prob, n_bins=10):
    y = y_true.astype(np.float64)
    p = np.clip(y_prob.astype(np.float64), 1e-6, 1.0 - 1e-6)
    brier = float(np.mean((p - y) ** 2))
    logloss = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        m = (p >= lo) & (p <= hi if b == n_bins - 1 else p < hi)
        cnt = int(m.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y[m].mean()) - float(p[m].mean()))
    return {"brier": round(brier, 4), "logloss": round(logloss, 4), "ece_10bin": round(ece, 4)}


def _auroc_fast(y, s):
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ys, ss = y[order], s[order]
    if np.any(ss[1:] == ss[:-1]):
        return p3u.compute_auroc(y, s)
    ranks_pos = np.nonzero(ys == 1)[0].astype(np.float64) + 1.0
    return float((ranks_pos.sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _auprc_fast(y, s):
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    ys = y[order]
    pos_idx = np.nonzero(ys == 1)[0]
    tp = np.arange(1, n_pos + 1, dtype=np.float64)
    return float((tp / (pos_idx.astype(np.float64) + 1.0)).sum() / n_pos)


def boot_pvalue(bd, alt):
    """Exact bootstrap hypothesis test p-value with +1/(B+1) floor."""
    B = len(bd)
    if alt == "greater":
        return float((np.sum(bd <= 0.0) + 1.0) / (B + 1.0))
    if alt == "less":
        return float((np.sum(bd >= 0.0) + 1.0) / (B + 1.0))
    if alt == "two-sided":
        p_lo = float((np.sum(bd <= 0.0) + 1.0) / (B + 1.0))
        p_hi = float((np.sum(bd >= 0.0) + 1.0) / (B + 1.0))
        return min(1.0, 2.0 * min(p_lo, p_hi))
    raise ValueError(alt)


def holm_bonferroni(test_results, alpha=0.05):
    """Apply Holm-Bonferroni step-down adjustment across m primary tests."""
    m = len(test_results)
    order = sorted(range(m), key=lambda i: test_results[i]["p_raw"])
    adj = [0.0] * m
    rej = [False] * m
    running_max = 0.0
    stopped = False
    for rank, idx in enumerate(order):
        mult = m - rank
        p_raw = test_results[idx]["p_raw"]
        p_adj = min(1.0, max(running_max, p_raw * mult))
        running_max = p_adj
        adj[idx] = p_adj
        thr = alpha / mult
        if not stopped and p_raw <= thr:
            rej[idx] = True
        else:
            stopped = True
    out = []
    for i, tr in enumerate(test_results):
        row = dict(tr)
        row["p_holm"] = round(adj[i], 6)
        row["p_raw"] = round(tr["p_raw"], 6)
        row["holm_reject_H0_alpha05"] = rej[i]
        out.append(row)
    return out


def pair_boot_cluster(rows, pa_seeds, pb_draws_seeds, is_multidraw=False, alt="two-sided"):
    """Paired content-cluster Bootstrap (cluster_id) for pairwise ACC difference."""
    pb_ds = pb_draws_seeds if is_multidraw else [pb_draws_seeds]
    S, D = len(pa_seeds), len(pb_ds)
    y = np.array([r["y"] for r in rows], dtype=np.float64)

    acc_a_s = [float(((p >= 0.5) == y).mean()) * 100.0 for p in pa_seeds]
    acc_b_ds = [[float(((pb_ds[d][s] >= 0.5) == y).mean()) * 100.0 for s in range(S)] for d in range(D)]
    acc_b_dm = [float(np.mean(acc_b_ds[d])) for d in range(D)]
    delta_s = [acc_a_s[s] - float(np.mean([acc_b_ds[d][s] for d in range(D)])) for s in range(S)]

    ens_a = float(((np.mean(pa_seeds, axis=0) >= 0.5) == y).mean()) * 100.0
    ens_b = float(np.mean([float(((np.mean(pb_ds[d], axis=0) >= 0.5) == y).mean()) * 100.0 for d in range(D)]))

    ca = np.mean([((p >= 0.5).astype(np.float64) == y).astype(np.float64) for p in pa_seeds], axis=0)
    cb = np.mean([((pb_ds[d][s] >= 0.5).astype(np.float64) == y).astype(np.float64) for d in range(D) for s in range(S)], axis=0)

    cids = sorted({r["cluster_id"] for r in rows})
    cpos = {c: k for k, c in enumerate(cids)}
    nc = len(cids)
    tc, ta, tb = np.zeros(nc), np.zeros(nc), np.zeros(nc)
    for i, r in enumerate(rows):
        k = cpos[r["cluster_id"]]
        tc[k] += 1.0
        ta[k] += ca[i]
        tb[k] += cb[i]

    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, nc, size=(BOOT_REPS, nc))
    bd = ((ta[draws] - tb[draws]).sum(axis=1) / tc[draws].sum(axis=1)) * 100.0
    return {
        "n_clusters": nc,
        "n_pairs": len(rows),
        "a_seed_mean": round(float(np.mean(acc_a_s)), 2),
        "a_seed_sd": round(float(np.std(acc_a_s, ddof=0)), 2),
        "b_mean": round(float(np.mean(acc_b_dm)), 2),
        "b_draw_sd": round(float(np.std(acc_b_dm, ddof=0)), 2) if is_multidraw else 0.0,
        "delta_seed_mean_pp": round(float(np.mean(delta_s)), 2),
        "delta_seed_sd": round(float(np.std(delta_s, ddof=0)), 2),
        "delta_ensemble_pp": round(ens_a - ens_b, 2),
        "ci95": [round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)],
        "p_raw": boot_pvalue(bd, alt),
    }


def _probe_boot_worker(args):
    return probe_boot_cluster(*args)


def probe_boot_cluster(cand_rows, sa_seeds, sb_draws_seeds, is_multidraw=False, norm_a="raw", norm_b="raw", compute_macro=False, alt_prc="two-sided"):
    sb_ds = sb_draws_seeds if is_multidraw else [sb_draws_seeds]
    S, D = len(sa_seeds), len(sb_ds)
    y = np.array([r["halluc"] for r in cand_rows], dtype=np.int64)
    tasks = np.array([r["task"] for r in cand_rows])
    tids = np.array([r["trial_id"] for r in cand_rows])
    uniq_tasks = sorted(set(tasks))

    def apply_norm(p, ntype, tk_arr, tid_arr):
        if ntype == "raw":
            return p
        if ntype == "task_z":
            return p3u.zscore_per_task(p, tk_arr)
        if ntype == "trial_z":
            return p3u.zscore_per_trial(p, tid_arr)
        raise ValueError(ntype)

    def macro_ap(yv, sv, tv):
        vals = []
        for tk in uniq_tasks:
            m = (tv == tk)
            if m.sum() > 0 and (yv[m] == 1).sum() > 0:
                vals.append(_auprc_fast(yv[m], sv[m]) * 100.0)
        return float(np.mean(vals)) if vals else float("nan")

    pa_s = [apply_norm(p, norm_a, tasks, tids) for p in sa_seeds]
    pb_ds = [[apply_norm(sb_ds[d][s], norm_b, tasks, tids) for s in range(S)] for d in range(D)]

    roc_a_s = [_auroc_fast(y, p) * 100.0 for p in pa_s]
    prc_a_s = [_auprc_fast(y, p) * 100.0 for p in pa_s]
    roc_b_ds = [[_auroc_fast(y, pb_ds[d][s]) * 100.0 for s in range(S)] for d in range(D)]
    prc_b_ds = [[_auprc_fast(y, pb_ds[d][s]) * 100.0 for s in range(S)] for d in range(D)]

    roc_b_dm = [float(np.mean(roc_b_ds[d])) for d in range(D)]
    prc_b_dm = [float(np.mean(prc_b_ds[d])) for d in range(D)]
    roc_d_s = [roc_a_s[s] - float(np.mean([roc_b_ds[d][s] for d in range(D)])) for s in range(S)]
    prc_d_s = [prc_a_s[s] - float(np.mean([prc_b_ds[d][s] for d in range(D)])) for s in range(S)]

    pa_ens = apply_norm(np.mean(sa_seeds, axis=0), norm_a, tasks, tids)
    pb_ens_d = [apply_norm(np.mean(sb_ds[d], axis=0), norm_b, tasks, tids) for d in range(D)]
    roc_ens_d = _auroc_fast(y, pa_ens) * 100.0 - float(np.mean([_auroc_fast(y, p) * 100.0 for p in pb_ens_d]))
    prc_ens_d = _auprc_fast(y, pa_ens) * 100.0 - float(np.mean([_auprc_fast(y, p) * 100.0 for p in pb_ens_d]))

    if compute_macro:
        mac_a_s = [macro_ap(y, p, tasks) for p in pa_s]
        mac_b_ds = [[macro_ap(y, pb_ds[d][s], tasks) for s in range(S)] for d in range(D)]
        mac_b_dm = [float(np.mean(mac_b_ds[d])) for d in range(D)]
        mac_d_s = [mac_a_s[s] - float(np.mean([mac_b_ds[d][s] for d in range(D)])) for s in range(S)]
        mac_ens_d = macro_ap(y, pa_ens, tasks) - float(np.mean([macro_ap(y, p, tasks) for p in pb_ens_d]))

    # Content-cluster resampling (cluster_id!)
    by_c = collections.defaultdict(list)
    for i, r in enumerate(cand_rows):
        by_c[r["cluster_id"]].append(i)
    uniq_c = sorted(by_c.keys())
    nc = len(uniq_c)
    c_y = [y[by_c[c]] for c in uniq_c]
    c_tk = [tasks[by_c[c]] for c in uniq_c]

    def prep_slices(vec_list, ntype):
        out = []
        for v in vec_list:
            if ntype == "trial_z":
                # Precompute per-trial zscore BEFORE slicing by cluster (invariant to cluster resampling!)
                zv = p3u.zscore_per_trial(v, tids)
                out.append([zv[by_c[c]] for c in uniq_c])
            else:
                out.append([v[by_c[c]] for c in uniq_c])
        return out

    ca_s = prep_slices(sa_seeds, norm_a)
    cb_ds = [prep_slices(sb_ds[d], norm_b) for d in range(D)]

    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, nc, size=(BOOT_REPS, nc))
    b_roc = np.empty(BOOT_REPS, dtype=np.float64)
    b_prc = np.empty(BOOT_REPS, dtype=np.float64)
    b_mac = np.empty(BOOT_REPS, dtype=np.float64) if compute_macro else None

    for b in range(BOOT_REPS):
        d_idx = draws[b]
        yb = np.concatenate([c_y[k] for k in d_idx])
        tkb = np.concatenate([c_tk[k] for k in d_idx]) if (norm_a == "task_z" or norm_b == "task_z" or compute_macro) else None
        r_sum, p_sum, m_sum = 0.0, 0.0, 0.0
        for s in range(S):
            sa_b = np.concatenate([ca_s[s][k] for k in d_idx])
            if norm_a == "task_z":
                sa_b = p3u.zscore_per_task(sa_b, tkb)
            ra = _auroc_fast(yb, sa_b) * 100.0
            pa = _auprc_fast(yb, sa_b) * 100.0
            ma = macro_ap(yb, sa_b, tkb) if compute_macro else 0.0
            rb_acc, pb_acc, mb_acc = 0.0, 0.0, 0.0
            for d in range(D):
                sb_b = np.concatenate([cb_ds[d][s][k] for k in d_idx])
                if norm_b == "task_z":
                    sb_b = p3u.zscore_per_task(sb_b, tkb)
                rb_acc += _auroc_fast(yb, sb_b) * 100.0
                pb_acc += _auprc_fast(yb, sb_b) * 100.0
                if compute_macro:
                    mb_acc += macro_ap(yb, sb_b, tkb)
            r_sum += ra - rb_acc / D
            p_sum += pa - pb_acc / D
            if compute_macro:
                m_sum += ma - mb_acc / D
        b_roc[b] = r_sum / S
        b_prc[b] = p_sum / S
        if compute_macro:
            b_mac[b] = m_sum / S

    res = {
        "n_clusters": nc,
        "auroc": {
            "a_seed_mean": round(float(np.mean(roc_a_s)), 2),
            "b_mean": round(float(np.mean(roc_b_dm)), 2),
            "b_draw_sd": round(float(np.std(roc_b_dm, ddof=0)), 2) if is_multidraw else 0.0,
            "delta_seed_mean_pp": round(float(np.mean(roc_d_s)), 2),
            "delta_seed_sd": round(float(np.std(roc_d_s, ddof=0)), 2),
            "delta_ensemble_pp": round(roc_ens_d, 2),
            "ci95": [round(float(np.nanpercentile(b_roc, 2.5)), 2), round(float(np.nanpercentile(b_roc, 97.5)), 2)],
            "p_raw": boot_pvalue(b_roc, alt_prc),
        },
        "pooled_auprc": {
            "a_seed_mean": round(float(np.mean(prc_a_s)), 2),
            "b_mean": round(float(np.mean(prc_b_dm)), 2),
            "b_draw_sd": round(float(np.std(prc_b_dm, ddof=0)), 2) if is_multidraw else 0.0,
            "delta_seed_mean_pp": round(float(np.mean(prc_d_s)), 2),
            "delta_seed_sd": round(float(np.std(prc_d_s, ddof=0)), 2),
            "delta_ensemble_pp": round(prc_ens_d, 2),
            "ci95": [round(float(np.nanpercentile(b_prc, 2.5)), 2), round(float(np.nanpercentile(b_prc, 97.5)), 2)],
            "p_raw": boot_pvalue(b_prc, alt_prc),
        },
    }
    if compute_macro:
        ci_m = [round(float(np.nanpercentile(b_mac, 2.5)), 2), round(float(np.nanpercentile(b_mac, 97.5)), 2)]
        res["task_macro_auprc"] = {
            "a_seed_mean": round(float(np.mean(mac_a_s)), 2),
            "b_mean": round(float(np.mean(mac_b_dm)), 2),
            "b_draw_sd": round(float(np.std(mac_b_dm, ddof=0)), 2) if is_multidraw else 0.0,
            "delta_seed_mean_pp": round(float(np.mean(mac_d_s)), 2),
            "delta_seed_sd": round(float(np.std(mac_d_s, ddof=0)), 2),
            "delta_ensemble_pp": round(mac_ens_d, 2),
            "ci95": ci_m,
            "descriptive_non_inferiority_gt_minus2pp": bool(ci_m[0] > -2.0),
        }
    return res


def compute_conflict_table(rows, probs_seeds, lam=1.5):
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    h1 = np.array([r["h1"] for r in rows], dtype=np.int64)
    h2 = np.array([r["h2"] for r in rows], dtype=np.int64)
    p_ens = np.mean(probs_seeds, axis=0)

    def soft_probs(p):
        pc = np.clip(p, 1e-6, 1.0 - 1e-6)
        return 1.0 / (1.0 + np.exp(-(np.log(pc / (1.0 - pc)) + lam * (h2 - h1))))

    p_soft_s = [soft_probs(p) for p in probs_seeds]
    p_soft_e = soft_probs(p_ens)

    def summarize(idxs):
        if not idxs:
            return None
        sub = [rows[i] for i in idxs]
        ys, pe, h1s, h2s = y[idxs], p_ens[idxs], h1[idxs], h2[idxs]
        pred_e = (pe >= 0.5).astype(np.float64)
        wrong = pred_e != ys
        g1 = (h1s == 0) & (h2s == 0)
        g2 = (h1s == 1) & (h2s == 0)
        g3 = (h1s == 0) & (h2s == 1)
        g4 = (h1s == 1) & (h2s == 1)
        asym = g2 | g3
        hp = pred_e.copy()
        hp[g2] = 0.0
        hp[g3] = 1.0
        fixable = int((wrong & asym & (hp == ys)).sum())
        brk = int(((~wrong) & asym & (hp != ys)).sum())
        n = len(idxs)
        bs = [float(((p[idxs] >= 0.5) == ys).mean()) * 100.0 for p in probs_seeds]
        ss = [float(((p[idxs] >= 0.5) == ys).mean()) * 100.0 for p in p_soft_s]
        be = float((pred_e == ys).mean()) * 100.0
        se = float(((p_soft_e[idxs] >= 0.5) == ys).mean()) * 100.0

        c_bm = np.mean([((p[idxs] >= 0.5).astype(np.float64) == ys).astype(np.float64) for p in probs_seeds], axis=0)
        c_sm = np.mean([((p[idxs] >= 0.5).astype(np.float64) == ys).astype(np.float64) for p in p_soft_s], axis=0)
        cids = sorted({r["cluster_id"] for r in sub})
        cpos = {c: k for k, c in enumerate(cids)}
        nc = len(cids)
        tc, dm = np.zeros(nc), np.zeros(nc)
        for li, r in enumerate(sub):
            k = cpos[r["cluster_id"]]
            tc[k] += 1.0
            dm[k] += c_sm[li] - c_bm[li]
        rng = np.random.default_rng(BOOT_SEED)
        draws = rng.integers(0, nc, size=(BOOT_REPS, nc))
        bd = (dm[draws].sum(axis=1) / tc[draws].sum(axis=1)) * 100.0
        return {
            "n_pairs": n,
            "n_clusters": nc,
            "baseline_seed_mean": round(float(np.mean(bs)), 2),
            "baseline_ensemble": round(be, 2),
            "ensemble_total_errors": int(wrong.sum()),
            "ensemble_G1_errors": int((wrong & g1).sum()),
            "ensemble_G1_share_pct": round(100.0 * float((wrong & g1).sum()) / max(int(wrong.sum()), 1), 1),
            "ensemble_G4_errors": int((wrong & g4).sum()),
            "fixable_G2G3": fixable,
            "break_risk_G2G3": brk,
            "hard_oracle_delta_pp": round(100.0 * (fixable - brk) / n, 2),
            "zero_break_opp_pp": round(100.0 * fixable / n, 2),
            "soft_oracle_lam15_seed_mean_pp": round(float(np.mean(ss) - np.mean(bs)), 2),
            "soft_oracle_lam15_ensemble_pp": round(se - be, 2),
            "soft_oracle_lam15_ci95_seed_mean": [round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)],
        }

    by_c = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_c[r["combo"]].append(i)
    return {
        "ALL": summarize(list(range(len(rows)))),
        "LGM+LGM": summarize(by_c["LGM+LGM"]),
        "LGM+Spec": summarize(by_c["LGM+Spec"]),
        "Spec+Spec": summarize(by_c["Spec+Spec"]),
    }


def load_p4a_data():
    q5_c = json.loads(Q5_CONTRACT_PATH.read_text())
    hyg = json.loads((RUN_DIR / "P4A_PHASH_HYGIENE.json").read_text())
    clean_tids = sorted(hyg["clean_sealed_trial_ids"])
    clean_set = set(clean_tids)
    eval_nd_set = set(hyg["flagged_eval_neardup_trial_ids"])
    t2cl = hyg["trial_to_cluster"]

    clip_obj = torch.load(CACHE_P4A / "p4a_clip_ml.pt", map_location="cpu", weights_only=False)
    hirqa_obj = torch.load(CACHE_P4A / "p4a_hirqa.pt", map_location="cpu", weights_only=False)
    quali_obj = torch.load(CACHE_P4A / "p4a_qualiclip.pt", map_location="cpu", weights_only=False)
    pix_obj = torch.load(CACHE_P4A / "p4a_pix_sim.pt", map_location="cpu", weights_only=False)
    deg_obj = torch.load(CACHE_P4A / "p4a_lq_deg_stats.pt", map_location="cpu", weights_only=False)

    assert clip_obj["keys"] == hirqa_obj["keys"] == quali_obj["keys"]
    img_idx = {k: i for i, k in enumerate(clip_obj["keys"])}
    pix_idx = {k: i for i, k in enumerate(pix_obj["keys"])}

    hall = {(r["trial_id"], r["model"]): (1 if r["hallucination"] == "yes" else 0) for r in csv.DictReader((META_DIR / "hallucination_labels.csv").open())}
    clean_tasks = q5_c["clean_tasks_ordered"]
    task_to_idx = {t: i for i, t in enumerate(clean_tasks)}

    trial_lq, trial_task, trial_rs, trial_wg = {}, {}, {}, {}
    tm_rest, tm_type = {}, {}
    cand_rows = []
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in clean_set:
                continue
            lq_p, rs_p = r["degraded_image_path"], r["restored_image_path"]
            if lq_p not in img_idx or rs_p not in img_idx or rs_p not in pix_idx:
                continue
            trial_lq[tid] = lq_p
            trial_task[tid] = r["task"]
            trial_rs[tid] = r["reference_setting"]
            trial_wg[tid] = 1.0 if r["reference_setting"] == "with_gt" else 0.0
            tm_rest[(tid, r["model"])] = rs_p
            tm_type[(tid, r["model"])] = "LGM" if r["model_type"] == "large_generative_model" else "Spec"
            cand_rows.append({
                "trial_id": tid,
                "cluster_id": t2cl[tid],
                "is_eval_neardup": tid in eval_nd_set,
                "task": r["task"],
                "task_idx": task_to_idx[r["task"]],
                "with_gt": trial_wg[tid],
                "model": r["model"],
                "model_type": tm_type[(tid, r["model"])],
                "cand_idx": img_idx[rs_p],
                "lq_true_idx": img_idx[lq_p],
                "lq_mis_idxs": None,
                "pix_idx": pix_idx[rs_p],
                "halluc": hall[(tid, r["model"])],
            })

    # Build 3 deterministic same-(task, ref_setting) mismatch draws across clean sealed trials (preferring diff cluster_id!)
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
            cands = [x for x in by_tr[(trial_task[tid], trial_rs[tid])] if t2cl[x] != t2cl[tid]]
            if not cands:
                cands = [x for x in by_t[trial_task[tid]] if t2cl[x] != t2cl[tid]]
            if not cands:
                cands = [x for x in by_t[trial_task[tid]] if x != tid]
            mmap[tid] = rng.choice(sorted(cands))
        mis_draws.append(mmap)

    for cr in cand_rows:
        cr["lq_mis_idxs"] = [img_idx[trial_lq[md[cr["trial_id"]]]] for md in mis_draws]

    pair_rows = []
    with (META_DIR / "pairwise_quality_preferences.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in trial_lq or r["final_preference"] == "tie":
                continue
            m1, m2 = r["model1"], r["model2"]
            if (tid, m1) not in tm_rest or (tid, m2) not in tm_rest:
                continue
            h1, h2 = hall[(tid, m1)], hall[(tid, m2)]
            grp = "G4_both_halluc" if (h1 and h2) else "G2_only_A_halluc" if h1 else "G3_only_B_halluc" if h2 else "G1_both_clean"
            pair_rows.append({
                "trial_id": tid,
                "cluster_id": t2cl[tid],
                "is_eval_neardup": tid in eval_nd_set,
                "task": trial_task[tid],
                "task_idx": task_to_idx[trial_task[tid]],
                "with_gt": trial_wg[tid],
                "combo": "+".join(sorted([tm_type[(tid, m1)], tm_type[(tid, m2)]])),
                "model1": m1,
                "model2": m2,
                "y": 1.0 if r["final_preference"] == "model1" else 0.0,
                "h1": h1,
                "h2": h2,
                "group": grp,
                "idx_A": img_idx[tm_rest[(tid, m1)]],
                "idx_B": img_idx[tm_rest[(tid, m2)]],
                "idx_LQ": img_idx[trial_lq[tid]],
                "idx_LQ_mis": [img_idx[trial_lq[md[tid]]] for md in mis_draws],
                "pix_idx_A": pix_idx[tm_rest[(tid, m1)]],
                "pix_idx_B": pix_idx[tm_rest[(tid, m2)]],
            })

    feats = {
        "CLIP_ML": clip_obj["feats"].float(),
        "CLIP_L12": clip_obj["feats"].float()[:, -768:].contiguous(),
        "HiRQA": hirqa_obj["feats"].float(),
        "QualiCLIP": quali_obj["feats"].float(),
    }
    native_q = {"HiRQA": hirqa_obj["native_scores"].float(), "QualiCLIP": quali_obj["native_scores"].float()}
    return {
        "q5_c": q5_c,
        "hyg": hyg,
        "feats": feats,
        "native_q": native_q,
        "pix_v": pix_obj["vals"].float(),
        "deg_t": {tid: torch.tensor(v, dtype=torch.float32) for tid, v in deg_obj["stats"].items()},
        "pair_rows": pair_rows,
        "cand_rows": cand_rows,
        "n_tasks": len(clean_tasks),
    }


def eval_pairwise_protocol(pname, ckpt_group, views, data, device):
    print(f"\n--- P4-A PAIRWISE: {pname} (frozen manifest {ckpt_group['train_manifest_sha256'][:12]}) ---", flush=True)
    z_unseen = pname.startswith("P3")
    preds = {vn: {} for vn in views}

    for bb in ("HiRQA", "QualiCLIP"):
        for vn, er in views.items():
            qA = data["native_q"][bb][torch.tensor([r["idx_A"] for r in er])].numpy()
            qB = data["native_q"][bb][torch.tensor([r["idx_B"] for r in er])].numpy()
            pz = (qA >= qB).astype(np.float64)
            preds[vn][f"{bb}__ZeroShot"] = [pz, pz, pz]

    for arm_key, seed_map in ckpt_group["checkpoints"].items():
        # Load seed0 metadata to know backbone/mode/stats
        ck0 = torch.load(artifact_path(seed_map[str(SEEDS[0])]["path"]), map_location="cpu", weights_only=False)
        bb, mode, md = ck0["backbone"], ck0["mode"], ck0["mis_draw"]
        seen_t = set(ck0["seen_tasks"])
        deg_stats = tuple(ck0["deg_stats"]) if ck0["deg_stats"] is not None else None
        sim_stats = tuple(ck0["sim_stats"]) if ck0["sim_stats"] is not None else None

        ev_t = {
            vn: p3u.build_pair_x(er, bb, mode, data, mis_draw=md, sim_stats=sim_stats, deg_stats=deg_stats, zero_unseen=z_unseen, seen_tasks=seen_t)
            for vn, er in views.items()
        }
        ev_mis_t = {}
        if mode == "LQ_true":
            for d in range(3):
                for vn, er in views.items():
                    ev_mis_t[(vn, d)] = p3u.build_pair_x(er, bb, "LQ_mis", data, mis_draw=d)
                    preds[vn][f"{bb}__LQ_mis_eval_d{d}"] = []
        for vn in views:
            preds[vn][arm_key] = []

        for seed in SEEDS:
            ck = torch.load(artifact_path(seed_map[str(seed)]["path"]), map_location="cpu", weights_only=False)
            m = p3u.EqualCapPairMLP(ck["d_vis"], ck["d_extra"]).to(device)
            m.load_state_dict(ck["state_dict"])
            m.eval()
            for vn in views:
                vxa, vea, vxb, veb, _ = ev_t[vn]
                preds[vn][arm_key].append(p3u.pred_pair(m, vxa, vea, vxb, veb, device))
                if mode == "LQ_true":
                    for d in range(3):
                        mxa, mea, mxb, meb, _ = ev_mis_t[(vn, d)]
                        preds[vn][f"{bb}__LQ_mis_eval_d{d}"].append(p3u.pred_pair(m, mxa, mea, mxb, meb, device))
            del m

    for vn in views:
        preds[vn]["Fusion_NR__HiRQA_CLIP"] = [0.5 * (a + b) for a, b in zip(preds[vn]["HiRQA__NR"], preds[vn]["CLIP_ML__NR"])]
        preds[vn]["Fusion_NR__QualiCLIP_CLIP"] = [0.5 * (a + b) for a, b in zip(preds[vn]["QualiCLIP__NR"], preds[vn]["CLIP_ML__NR"])]

    p_out = {}
    for vn, er in views.items():
        arms_s = {k: p3u.dual_pair_summary(er, v) for k, v in preds[vn].items()}
        bb_contrasts = {
            "CLIP_ML_vs_HiRQA_NR": pair_boot_cluster(er, preds[vn]["CLIP_ML__NR"], preds[vn]["HiRQA__NR"], alt="greater"),
            "CLIP_ML_vs_QualiCLIP_NR": pair_boot_cluster(er, preds[vn]["CLIP_ML__NR"], preds[vn]["QualiCLIP__NR"], alt="greater"),
            "CLIP_ML_vs_CLIP_L12_NR": pair_boot_cluster(er, preds[vn]["CLIP_ML__NR"], preds[vn]["CLIP_L12__NR"], alt="greater"),
            "Fusion_Quali_CLIP_vs_CLIP_ML": pair_boot_cluster(er, preds[vn]["Fusion_NR__QualiCLIP_CLIP"], preds[vn]["CLIP_ML__NR"], alt="two-sided"),
            "Fusion_HiRQA_CLIP_vs_CLIP_ML": pair_boot_cluster(er, preds[vn]["Fusion_NR__HiRQA_CLIP"], preds[vn]["CLIP_ML__NR"], alt="two-sided"),
        }
        src_contrasts = {}
        for bb in ("CLIP_ML", "HiRQA", "QualiCLIP"):
            src_contrasts[bb] = {
                "LQ_true_vs_NR": pair_boot_cluster(er, preds[vn][f"{bb}__LQ_true"], preds[vn][f"{bb}__NR"], alt="two-sided"),
                "LQ_true_vs_mis_eval_3d": pair_boot_cluster(er, preds[vn][f"{bb}__LQ_true"], [preds[vn][f"{bb}__LQ_mis_eval_d{d}"] for d in range(3)], is_multidraw=True, alt="two-sided"),
                "LQ_true_vs_mis_trev_3d": pair_boot_cluster(er, preds[vn][f"{bb}__LQ_true"], [preds[vn][f"{bb}__LQ_mis_tr_ev_d{d}"] for d in range(3)], is_multidraw=True, alt="two-sided"),
                "ScalarSim_vs_NR": pair_boot_cluster(er, preds[vn][f"{bb}__ScalarSim"], preds[vn][f"{bb}__NR"], alt="two-sided"),
                "TaskDeg_vs_NR": pair_boot_cluster(er, preds[vn][f"{bb}__TaskDeg"], preds[vn][f"{bb}__NR"], alt="two-sided"),
            }
        conflict = compute_conflict_table(er, preds[vn]["CLIP_ML__NR"], lam=1.5)
        p_out[vn] = {
            "n_pairs": len(er),
            "n_trials": len({r["trial_id"] for r in er}),
            "n_clusters": len({r["cluster_id"] for r in er}),
            "arms": arms_s,
            "backbone_contrasts": bb_contrasts,
            "source_contrasts": src_contrasts,
            "conflict_table": conflict,
        }
        print(
            f"  View={vn} (clusters={p_out[vn]['n_clusters']}, pairs={len(er)}): "
            f"CLIP_ML={arms_s['CLIP_ML__NR']['all']['seed_mean']:.2f} | HiRQA={arms_s['HiRQA__NR']['all']['seed_mean']:.2f} | "
            f"QualiCLIP={arms_s['QualiCLIP__NR']['all']['seed_mean']:.2f} | CLIP-HiRQA={bb_contrasts['CLIP_ML_vs_HiRQA_NR']['delta_seed_mean_pp']:+5.2f} {bb_contrasts['CLIP_ML_vs_HiRQA_NR']['ci95']} | "
            f"CLIP LQ-misEv3d={src_contrasts['CLIP_ML']['LQ_true_vs_mis_eval_3d']['delta_seed_mean_pp']:+5.2f} {src_contrasts['CLIP_ML']['LQ_true_vs_mis_eval_3d']['ci95']}",
            flush=True,
        )
    return p_out, preds


def eval_probes_all(mf_probes, cand_views, data, device):
    print("\n=== P4-A HALLUCINATION PROBES (3 BACKBONES x P1/P2/P3 SEALED) ===", flush=True)
    out = {}
    fig1_arrays = {}

    # Record P3 sealed denominator
    ev_p3 = cand_views["P3_unseen_tasks96"]
    p3_den = {}
    for tk in sorted({r["task"] for r in ev_p3}):
        sub = [r for r in ev_p3 if r["task"] == tk]
        np_ = sum(r["halluc"] for r in sub)
        p3_den[tk] = {"n_trials": len({r["trial_id"] for r in sub}), "n_clusters": len({r["cluster_id"] for r in sub}), "n_candidates": len(sub), "n_pos": np_, "pos_rate_pct": round(100.0 * np_ / len(sub), 2)}
    out["P3_sealed_denominator"] = {"total_trials": len({r["trial_id"] for r in ev_p3}), "total_clusters": len({r["cluster_id"] for r in ev_p3}), "total_candidates": len(ev_p3), "total_pos": sum(r["halluc"] for r in ev_p3), "per_task": p3_den}

    raw_preds_store = {}
    for bb in ("CLIP_ML", "HiRQA", "QualiCLIP"):
        out[bb] = {}
        raw_preds_store[bb] = {}
        for pname in ("P1_dedup122", "P2_unseen_algos", "P3_unseen_tasks96"):
            ev_c = cand_views[pname]
            z_un = pname.startswith("P3")
            is_p3 = z_un
            cgrp = mf_probes[bb][pname]
            preds = {}

            def build_c(rows, mode, s_stats, deg_stats, mis_draw=0, seen_t=None):
                f = data["feats"][bb]
                ic = torch.tensor([r["cand_idx"] for r in rows], dtype=torch.long)
                if mode == "NR":
                    return f[ic], None
                if mode == "LQ_true":
                    il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
                    return torch.cat([f[ic], f[il], f[ic] - f[il]], -1), None
                if mode == "LQ_mis":
                    il = torch.tensor([r["lq_mis_idxs"][mis_draw] for r in rows], dtype=torch.long)
                    return torch.cat([f[ic], f[il], f[ic] - f[il]], -1), None
                if mode == "TaskDeg":
                    oh = torch.zeros(len(rows), data["n_tasks"])
                    wg = torch.tensor([[r["with_gt"]] for r in rows], dtype=torch.float32)
                    dv = ((torch.stack([data["deg_t"][r["trial_id"]] for r in rows], 0) - deg_stats[0]) / deg_stats[1]).clamp(-5, 5)
                    for i, r in enumerate(rows):
                        if not (z_un and seen_t is not None and r["task"] not in seen_t):
                            oh[i, r["task_idx"]] = 1.0
                    return f[ic], torch.cat([oh, wg, dv], -1)
                if mode == "ScalarSim":
                    il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
                    pi = torch.tensor([r["pix_idx"] for r in rows], dtype=torch.long)
                    s = p3u.build_scalar_sim_single(ic, il, pi, bb, data)
                    return f[ic], ((s - s_stats[0]) / s_stats[1]).clamp(-5, 5)
                raise ValueError(mode)

            for arm_key, seed_map in cgrp["checkpoints"].items():
                ck0 = torch.load(artifact_path(seed_map[str(SEEDS[0])]["path"]), map_location="cpu", weights_only=False)
                mode, md = ck0["mode"], ck0["mis_draw"]
                seen_t = set(ck0["seen_tasks"])
                deg_s = tuple(ck0["deg_stats"]) if ck0["deg_stats"] is not None else None
                sim_s = tuple(ck0["s_stats"]) if ck0["s_stats"] is not None else None
                vx, ve = build_c(ev_c, mode, sim_s, deg_s, mis_draw=md, seen_t=seen_t)
                preds[arm_key] = []
                if mode == "LQ_true":
                    for d in range(3):
                        preds[f"LQ_mis_eval_d{d}"] = []
                for seed in SEEDS:
                    ck = torch.load(artifact_path(seed_map[str(seed)]["path"]), map_location="cpu", weights_only=False)
                    mp = p3u.EqualCapProbeMLP(ck["d_vis"], ck["d_extra"]).to(device)
                    mp.load_state_dict(ck["state_dict"])
                    mp.eval()
                    preds[arm_key].append(p3u.pred_probe(mp, vx, ve, device))
                    if mode == "LQ_true":
                        for d in range(3):
                            mx, me = build_c(ev_c, "LQ_mis", sim_s, deg_s, mis_draw=d, seen_t=seen_t)
                            preds[f"LQ_mis_eval_d{d}"].append(p3u.pred_probe(mp, mx, me, device))
                    del mp

            raw_preds_store[bb][pname] = preds
            y_ev = np.array([r["halluc"] for r in ev_c], dtype=np.int64)
            tasks_ev = np.array([r["task"] for r in ev_c])
            tids_ev = np.array([r["trial_id"] for r in ev_c])
            uniq_t = sorted(set(tasks_ev))

            if is_p3:
                fig1_arrays[f"{bb}__NR"] = np.mean(preds["NR"], axis=0)
                fig1_arrays[f"{bb}__LQ_true"] = np.mean(preds["LQ_true"], axis=0)
                fig1_arrays[f"{bb}__ScalarSim"] = np.mean(preds["ScalarSim"], axis=0)

            arms = {}
            for k, plist in preds.items():
                ens = np.mean(plist, axis=0)
                rocs = [_auroc_fast(y_ev, p) * 100.0 for p in plist]
                prcs = [_auprc_fast(y_ev, p) * 100.0 for p in plist]
                entry = {
                    "auroc_seed_mean": round(float(np.mean(rocs)), 2),
                    "auroc_seed_std": round(float(np.std(rocs, ddof=0)), 2),
                    "auroc_ensemble": round(_auroc_fast(y_ev, ens) * 100.0, 2),
                    "auprc_seed_mean": round(float(np.mean(prcs)), 2),
                    "auprc_seed_std": round(float(np.std(prcs, ddof=0)), 2),
                    "auprc_ensemble": round(_auprc_fast(y_ev, ens) * 100.0, 2),
                }
                if is_p3:
                    tm_s = [float(np.mean([_auprc_fast(y_ev[tasks_ev == tk], p[tasks_ev == tk]) * 100.0 for tk in uniq_t])) for p in plist]
                    tz_s = [_auprc_fast(y_ev, p3u.zscore_per_task(p, tasks_ev)) * 100.0 for p in plist]
                    trz_s = [_auprc_fast(y_ev, p3u.zscore_per_trial(p, tids_ev)) * 100.0 for p in plist]
                    entry.update({
                        "task_macro_auprc_seed_mean": round(float(np.mean(tm_s)), 2),
                        "task_macro_auprc_seed_std": round(float(np.std(tm_s, ddof=0)), 2),
                        "transductive_taskz_auprc_seed_mean": round(float(np.mean(tz_s)), 2),
                        "candgroup_trialz_auprc_seed_mean": round(float(np.mean(trz_s)), 2),
                        "calibration_pooled_ensemble": compute_brier_logloss_ece(y_ev, ens),
                    })
                    if k in ("NR", "LQ_true", "TaskDeg", "ScalarSim"):
                        pt = {}
                        for tk in uniq_t:
                            m = tasks_ev == tk
                            neg = m & (y_ev == 0)
                            ap_s = [_auprc_fast(y_ev[m], p[m]) * 100.0 for p in plist]
                            pt[tk] = {
                                "ap_seed_mean": round(float(np.mean(ap_s)), 2),
                                "prob_mean": round(float(ens[m].mean()), 3),
                                "prob_std": round(float(ens[m].std()), 3),
                                "clean_fpr_at_0.50_pct": round(100.0 * float((ens[neg] >= 0.50).mean()), 1),
                                "calibration": compute_brier_logloss_ece(y_ev[m], ens[m]),
                            }
                        entry["per_task_diagnostics"] = pt
                arms[k] = entry

            mis_sum = {}
            for mtype in ("eval", "trev"):
                dks = [f"LQ_mis_{mtype}_d{d}" for d in range(3)]
                ms = {
                    "auroc_3d_mean": round(float(np.mean([arms[k]["auroc_seed_mean"] for k in dks])), 2),
                    "auroc_3d_draw_sd": round(float(np.std([arms[k]["auroc_seed_mean"] for k in dks], ddof=0)), 2),
                    "auprc_3d_mean": round(float(np.mean([arms[k]["auprc_seed_mean"] for k in dks])), 2),
                    "auprc_3d_draw_sd": round(float(np.std([arms[k]["auprc_seed_mean"] for k in dks], ddof=0)), 2),
                }
                if is_p3:
                    ms.update({
                        "task_macro_3d_mean": round(float(np.mean([arms[k]["task_macro_auprc_seed_mean"] for k in dks])), 2),
                        "taskz_3d_mean": round(float(np.mean([arms[k]["transductive_taskz_auprc_seed_mean"] for k in dks])), 2),
                        "trialz_3d_mean": round(float(np.mean([arms[k]["candgroup_trialz_auprc_seed_mean"] for k in dks])), 2),
                    })
                mis_sum[mtype] = ms

            c_specs = [
                ("LQ_true_vs_NR", (ev_c, preds["LQ_true"], preds["NR"], False, "raw", "raw", is_p3, "less" if is_p3 else "greater")),
                ("LQ_true_vs_mis_eval_3d", (ev_c, preds["LQ_true"], [preds[f"LQ_mis_eval_d{d}"] for d in range(3)], True, "raw", "raw", is_p3, "greater")),
                ("LQ_true_vs_mis_trev_3d", (ev_c, preds["LQ_true"], [preds[f"LQ_mis_trev_d{d}"] for d in range(3)], True, "raw", "raw", is_p3, "greater")),
                ("ScalarSim_vs_NR", (ev_c, preds["ScalarSim"], preds["NR"], False, "raw", "raw", is_p3, "two-sided")),
            ]
            if is_p3:
                c_specs.extend([
                    ("LQ_TaskZ_vs_LQ_raw", (ev_c, preds["LQ_true"], preds["LQ_true"], False, "task_z", "raw", True, "greater")),
                    ("LQ_TrialZ_vs_LQ_raw", (ev_c, preds["LQ_true"], preds["LQ_true"], False, "trial_z", "raw", True, "greater")),
                    ("LQ_TaskZ_vs_NR_raw", (ev_c, preds["LQ_true"], preds["NR"], False, "task_z", "raw", True, "two-sided")),
                    ("LQ_TrialZ_vs_NR_TrialZ", (ev_c, preds["LQ_true"], preds["NR"], False, "trial_z", "trial_z", True, "greater")),
                    ("LQ_TrialZ_vs_mis_eval_3d_TrialZ", (ev_c, preds["LQ_true"], [preds[f"LQ_mis_eval_d{d}"] for d in range(3)], True, "trial_z", "trial_z", True, "greater")),
                    ("ScalarSim_TaskZ_vs_ScalarSim_raw", (ev_c, preds["ScalarSim"], preds["ScalarSim"], False, "task_z", "raw", True, "greater")),
                ])
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(10, len(c_specs)), mp_context=multiprocessing.get_context("spawn")) as ex:
                futs = {cn: ex.submit(_probe_boot_worker, ca) for cn, ca in c_specs}
                contrasts = {cn: futs[cn].result() for cn, _ in c_specs}

            out[bb][pname] = {
                "n_trials": len({r["trial_id"] for r in ev_c}),
                "n_clusters": len({r["cluster_id"] for r in ev_c}),
                "n_candidates": len(ev_c),
                "n_pos": int(y_ev.sum()),
                "arms": arms,
                "mismatch_3draw_summary": mis_sum,
                "contrasts": contrasts,
            }
            c_nr = contrasts["LQ_true_vs_NR"]["pooled_auprc"]
            c_ev = contrasts["LQ_true_vs_mis_eval_3d"]["pooled_auprc"]
            print(
                f"  [{bb:9s} {pname:17s}] NR={arms['NR']['auroc_seed_mean']:.2f}/{arms['NR']['auprc_seed_mean']:.2f} | "
                f"LQ={arms['LQ_true']['auroc_seed_mean']:.2f}/{arms['LQ_true']['auprc_seed_mean']:.2f} | "
                f"LQ-NR PRC={c_nr['delta_seed_mean_pp']:+5.2f} {c_nr['ci95']} (p={c_nr['p_raw']:.4f}) | "
                f"LQ-misEv3d PRC={c_ev['delta_seed_mean_pp']:+5.2f} {c_ev['ci95']} (p={c_ev['p_raw']:.4f})",
                flush=True,
            )

    # Save P3 risk scores for Figure 1!
    fig1_arrays["y_halluc"] = np.array([r["halluc"] for r in ev_p3], dtype=np.int64)
    fig1_arrays["tasks"] = np.array([r["task"] for r in ev_p3])
    fig1_arrays["trial_ids"] = np.array([r["trial_id"] for r in ev_p3])
    np.savez_compressed(RUN_DIR / "P4A_P3_RISK_SCORES_FOR_FIG1.npz", **fig1_arrays)
    return out, raw_preds_store


def main():
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    v21, mf = verify_pre_execution_integrity()
    data = load_p4a_data()
    q5_c = data["q5_c"]
    held_algos = set(q5_c["protocols"]["P2_algo_holdout"]["held_out_lgms"]) | set(q5_c["protocols"]["P2_algo_holdout"]["held_out_specialists"])
    held_tasks = set(q5_c["protocols"]["P3_task_holdout"]["held_out_tasks"])

    all_p = data["pair_rows"]
    p1_ev = all_p
    p2_any = [r for r in all_p if (r["model1"] in held_algos or r["model2"] in held_algos)]
    p2_both = [r for r in all_p if (r["model1"] in held_algos and r["model2"] in held_algos)]
    p3_ev = [r for r in all_p if r["task"] in held_tasks]

    all_c = data["cand_rows"]
    c_views = {
        "P1_dedup122": all_c,
        "P2_unseen_algos": [c for c in all_c if c["model"] in held_algos],
        "P3_unseen_tasks96": [c for c in all_c if c["task"] in held_tasks],
    }

    p1_res, p1_preds = eval_pairwise_protocol("P1_content_dedup122", mf["p4a_pairwise"]["P1_content_dedup122"], {"sealed_all": p1_ev}, data, device)
    p2_res, p2_preds = eval_pairwise_protocol("P2_algo_dedup122", mf["p4a_pairwise"]["P2_algo_dedup122"], {"sealed_any": p2_any, "sealed_both": p2_both}, data, device)
    p3_res, p3_preds = eval_pairwise_protocol("P3_task_unseen96", mf["p4a_pairwise"]["P3_task_unseen96"], {"sealed_p3": p3_ev}, data, device)

    probe_res, probe_preds = eval_probes_all(mf["p4a_probes"], c_views, data, device)

    # Assemble Exact 6 Primary Confirmatory Tests T1..T6 with Holm-Bonferroni!
    def build_6_tests(p1_r, p2_r, p3_r, pr_r, label="primary_full_clean_sealed"):
        t1 = p1_r["sealed_all"]["backbone_contrasts"]["CLIP_ML_vs_HiRQA_NR"]
        t2 = p3_r["sealed_p3"]["backbone_contrasts"]["CLIP_ML_vs_HiRQA_NR"]
        t3 = p2_r["sealed_any"]["source_contrasts"]["CLIP_ML"]["LQ_true_vs_mis_eval_3d"]
        t4 = pr_r["CLIP_ML"]["P2_unseen_algos"]["contrasts"]["LQ_true_vs_mis_eval_3d"]["pooled_auprc"]
        t5 = pr_r["CLIP_ML"]["P3_unseen_tasks96"]["contrasts"]["LQ_true_vs_NR"]["pooled_auprc"]
        t6 = pr_r["QualiCLIP"]["P3_unseen_tasks96"]["contrasts"]["LQ_true_vs_NR"]["pooled_auprc"]
        raw_tests = [
            {"id": "T1", "hypothesis": "H1a", "endpoint": "P1 CLIP_ML_NR - HiRQA_NR ACC", "delta_pp": t1["delta_seed_mean_pp"], "ci95": t1["ci95"], "p_raw": t1["p_raw"]},
            {"id": "T2", "hypothesis": "H1b", "endpoint": "P3 CLIP_ML_NR - HiRQA_NR ACC", "delta_pp": t2["delta_seed_mean_pp"], "ci95": t2["ci95"], "p_raw": t2["p_raw"]},
            {
                "id": "T3", "hypothesis": "H2a", "endpoint": "P2_any CLIP_ML LQ_true - mis_eval_3d ACC",
                "delta_pp": t3["delta_seed_mean_pp"], "ci95": t3["ci95"], "p_raw": t3["p_raw"],
                "ci_upper_below_1.5pp_project_threshold": bool(t3["ci95"][1] < 1.5),
                "ci_lower_above_1.5pp_project_threshold": bool(t3["ci95"][0] > 1.5),
            },
            {"id": "T4", "hypothesis": "H2b", "endpoint": "P2 CLIP_ML LQ_true - mis_eval_3d Hallucination Pooled AUPRC", "delta_pp": t4["delta_seed_mean_pp"], "ci95": t4["ci95"], "p_raw": t4["p_raw"]},
            {
                "id": "T5", "hypothesis": "H3a", "endpoint": "P3 CLIP_ML Pooled AUPRC(LQ_true) - Pooled AUPRC(NR)",
                "delta_pp": t5["delta_seed_mean_pp"], "ci95": t5["ci95"], "p_raw": t5["p_raw"],
                "co_reported_task_macro_diagnostic": pr_r["CLIP_ML"]["P3_unseen_tasks96"]["contrasts"]["LQ_true_vs_NR"]["task_macro_auprc"],
            },
            {
                "id": "T6", "hypothesis": "H3b", "endpoint": "P3 QualiCLIP Pooled AUPRC(LQ_true) - Pooled AUPRC(NR)",
                "delta_pp": t6["delta_seed_mean_pp"], "ci95": t6["ci95"], "p_raw": t6["p_raw"],
                "co_reported_task_macro_diagnostic": pr_r["QualiCLIP"]["P3_unseen_tasks96"]["contrasts"]["LQ_true_vs_NR"]["task_macro_auprc"],
            },
        ]
        return {"setting": label, "holm_bonferroni_results": holm_bonferroni(raw_tests, alpha=0.05)}

    primary_tests = build_6_tests(p1_res, p2_res, p3_res, probe_res, "primary_full_clean_sealed")

    # Mandatory Sensitivity Check: Exclude Q5_DEV_EVAL pHash <= 6 near-duplicates for all 6 primary tests!
    def filt_pair(rows, plist_dict):
        idx = [i for i, r in enumerate(rows) if not r["is_eval_neardup"]]
        return [rows[i] for i in idx], {k: [p[idx] for p in v] for k, v in plist_dict.items()}

    def filt_cand(rows, plist_dict):
        idx = [i for i, r in enumerate(rows) if not r["is_eval_neardup"]]
        return [rows[i] for i in idx], {k: [p[idx] for p in v] for k, v in plist_dict.items()}

    p1_ev_s, p1_pr_s = filt_pair(p1_ev, p1_preds["sealed_all"])
    p2_any_s, p2_pr_s = filt_pair(p2_any, p2_preds["sealed_any"])
    p3_ev_s, p3_pr_s = filt_pair(p3_ev, p3_preds["sealed_p3"])
    c2_s, c2_pr_s = filt_cand(c_views["P2_unseen_algos"], probe_preds["CLIP_ML"]["P2_unseen_algos"])
    c3_s, c3_clip_s = filt_cand(c_views["P3_unseen_tasks96"], probe_preds["CLIP_ML"]["P3_unseen_tasks96"])
    _, c3_quali_s = filt_cand(c_views["P3_unseen_tasks96"], probe_preds["QualiCLIP"]["P3_unseen_tasks96"])

    sens_t1 = pair_boot_cluster(p1_ev_s, p1_pr_s["CLIP_ML__NR"], p1_pr_s["HiRQA__NR"], alt="greater")
    sens_t2 = pair_boot_cluster(p3_ev_s, p3_pr_s["CLIP_ML__NR"], p3_pr_s["HiRQA__NR"], alt="greater")
    sens_t3 = pair_boot_cluster(p2_any_s, p2_pr_s["CLIP_ML__LQ_true"], [p2_pr_s[f"CLIP_ML__LQ_mis_eval_d{d}"] for d in range(3)], is_multidraw=True, alt="two-sided")
    sens_t4 = probe_boot_cluster(c2_s, c2_pr_s["LQ_true"], [c2_pr_s[f"LQ_mis_eval_d{d}"] for d in range(3)], is_multidraw=True, alt_prc="greater")["pooled_auprc"]
    sens_t5_full = probe_boot_cluster(c3_s, c3_clip_s["LQ_true"], c3_clip_s["NR"], is_multidraw=False, compute_macro=True, alt_prc="less")
    sens_t6_full = probe_boot_cluster(c3_s, c3_quali_s["LQ_true"], c3_quali_s["NR"], is_multidraw=False, compute_macro=True, alt_prc="less")

    sens_tests = {
        "setting": "sensitivity_excluding_Q5_DEV_EVAL_phash_le6",
        "n_excluded_eval_neardup_trials": len(data["hyg"]["flagged_eval_neardup_trial_ids"]),
        "holm_bonferroni_results": holm_bonferroni([
            {"id": "T1", "hypothesis": "H1a", "delta_pp": sens_t1["delta_seed_mean_pp"], "ci95": sens_t1["ci95"], "p_raw": sens_t1["p_raw"]},
            {"id": "T2", "hypothesis": "H1b", "delta_pp": sens_t2["delta_seed_mean_pp"], "ci95": sens_t2["ci95"], "p_raw": sens_t2["p_raw"]},
            {"id": "T3", "hypothesis": "H2a", "delta_pp": sens_t3["delta_seed_mean_pp"], "ci95": sens_t3["ci95"], "p_raw": sens_t3["p_raw"]},
            {"id": "T4", "hypothesis": "H2b", "delta_pp": sens_t4["delta_seed_mean_pp"], "ci95": sens_t4["ci95"], "p_raw": sens_t4["p_raw"]},
            {"id": "T5", "hypothesis": "H3a", "delta_pp": sens_t5_full["pooled_auprc"]["delta_seed_mean_pp"], "ci95": sens_t5_full["pooled_auprc"]["ci95"], "p_raw": sens_t5_full["pooled_auprc"]["p_raw"], "task_macro": sens_t5_full["task_macro_auprc"]},
            {"id": "T6", "hypothesis": "H3b", "delta_pp": sens_t6_full["pooled_auprc"]["delta_seed_mean_pp"], "ci95": sens_t6_full["pooled_auprc"]["ci95"], "p_raw": sens_t6_full["pooled_auprc"]["p_raw"], "task_macro": sens_t6_full["task_macro_auprc"]},
        ], alpha=0.05),
    }

    summary = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "contract_v21_sha256_verified": EXPECTED_V21_SHA,
        "checkpoint_manifest_sha256_verified": EXPECTED_CKPT_MANIFEST_SHA,
        "n_p4a_checkpoints_verified": 387,
        "primary_confirmatory_6_tests_holm": primary_tests,
        "sensitivity_excl_dev_eval_neardups_6_tests_holm": sens_tests,
        "pairwise_P1": p1_res,
        "pairwise_P2": p2_res,
        "pairwise_P3": p3_res,
        "probes_all": probe_res,
    }
    (RUN_DIR / "P4A_SEALED_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    (RUN_DIR / "P4A_EVAL_DONE.flag").write_text(summary["created_utc"] + "\n")
    print("\n=== PRIMARY 6 HOLM-BONFERRONI CONFIRMATORY TESTS (P4-A SEALED) ===")
    for r in primary_tests["holm_bonferroni_results"]:
        print(" ", json.dumps(r), flush=True)
    print(f"\n=== P4-A SEALED EVALUATION COMPLETE in {summary['elapsed_seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
