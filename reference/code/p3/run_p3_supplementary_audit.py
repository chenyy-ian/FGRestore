"""Minimal P3 Supplementary Statistical Audit & P4 Checkpoint Freeze (ZERO sealed-set image access!).

Addresses EVERY statistical, accounting, and pre-unsealing contract item from the independent P3 review:
  1. Direct 3-draw paired cluster-bootstrap 95% CIs (B=5000, trial_id cluster) over:
       Delta = (1/S) * sum_s [ M(true, s) - (1/D) * sum_d M(mis, s, d) ]
     jointly resampling trial_id across true & all 3 mismatch draws, reporting:
       - seed SD (model initialization uncertainty)
       - mismatch-draw SD (mismatch sampling uncertainty)
       - paired cluster-bootstrap 95% CI (test content uncertainty)
     for CLIP_ML, HiRQA, and QualiCLIP across P1/P2/P3 for BOTH pairwise preference AND hallucination probes.
  2. Fixes CLIP_ML P3 probe d0-only gap (runs full 3-draw mismatch for all 3 backbones across P1/P2/P3),
     and fills missing Dev cells: QualiCLIP ScalarSim/TaskDeg/3-draw mismatch pairwise preference,
     HiRQA & QualiCLIP P3 Task-Macro AUPRC & paired cluster-bootstrap CIs, and 3-draw Table 5 summary.
  3. Computes P3 4-unseen-task per-task sample size, positive rate, within-task AP, raw prob mean/std,
     clean-image FPR, AND proper calibration diagnostics (Brier score, Binary Log-Loss, 10-bin ECE,
     plus exact training pos_weight disclosure) alongside cross-task score comparability diagnostics.
  4. Verifies Table 4 directly from raw predictions incl. Spec+Spec (76 pairs) and subgroup SoftOracle
     with explicit dual accounting (seed_mean vs ensemble_prob).
  5. Freezes & SHA256-hashes SEPARATE per-protocol checkpoints BEFORE unsealing P4-A / P4-B:
       - P4-A pairwise & probes: distinct P1 (256t all), P2 (256t excl 13 held-out algos),
         P3 (191t excl 4 held-out tasks) checkpoints.
       - P4-B FGRestore TRAIN_INNER C3 scalar scorer & C0_sym checkpoints for all 8 decoupling backbones.
  6. Metadata-only audits (ZERO sealed image downloads):
       - P4-A SEALED_FINAL_TEST Spec+Spec (1,006 pairs) unique-trial / task / model-pair concentration.
       - P4-B DISRQAD same-LR+same-scale vs same-HR+diff-LR pair counts, unique HR/LR counts, and HR sources.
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
import urllib.request
from pathlib import Path

sys.dont_write_bytecode = True
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

T02_HOME = location('home')
T02_DATA = location('data')
sys.path.insert(0, str(T02_HOME / "code/p3"))
sys.path.insert(0, str(T02_HOME / "code"))
import run_p3_unified_audit as p3u
import train_eval_q0_q3 as tq

OUT_DIR = T02_DATA / "runs/p3"
CKPT_ROOT = T02_DATA / "checkpoints/p4_frozen"
(CKPT_ROOT / "p4a_pairwise").mkdir(parents=True, exist_ok=True)
(CKPT_ROOT / "p4a_probes").mkdir(parents=True, exist_ok=True)
(CKPT_ROOT / "p4b_fgrestore").mkdir(parents=True, exist_ok=True)

SEEDS = p3u.SEEDS
BOOT_REPS = p3u.BOOT_REPS
BOOT_SEED = p3u.BOOT_SEED


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_ckpt_with_hash(path: Path, payload: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return {
        "path": str(path),
        "sha256": file_sha256(path),
        "bytes": path.stat().st_size,
    }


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
    return {
        "brier": round(brier, 4),
        "logloss": round(logloss, 4),
        "ece_10bin": round(ece, 4),
    }


def pair_boot_3draw_direct(rows, p_true_seeds, p_mis_draws_seeds):
    """Direct 3-draw paired cluster-bootstrap 95% CI:
      Delta = (1/S) * sum_s [ M(true, s) - (1/D) * sum_d M(mis, s, d) ]
    p_true_seeds: list[S] of arrays[N]
    p_mis_draws_seeds: list[D] of list[S] of arrays[N]
    Reports seed SD, mismatch-draw SD, and paired cluster-bootstrap 95% CI separately!
    """
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    S = len(p_true_seeds)
    D = len(p_mis_draws_seeds)

    # Per-seed accuracy for true & each mismatch draw
    acc_true_s = [float(((p >= 0.5) == y).mean()) * 100.0 for p in p_true_seeds]
    acc_mis_ds = [[float(((p_mis_draws_seeds[d][s] >= 0.5) == y).mean()) * 100.0 for s in range(S)] for d in range(D)]
    acc_mis_draw_means = [float(np.mean(acc_mis_ds[d])) for d in range(D)]
    acc_mis_avg_per_seed = [float(np.mean([acc_mis_ds[d][s] for d in range(D)])) for s in range(S)]
    delta_per_seed = [acc_true_s[s] - acc_mis_avg_per_seed[s] for s in range(S)]

    # Ensemble-prob point estimates
    ens_true = float(((np.mean(p_true_seeds, axis=0) >= 0.5) == y).mean()) * 100.0
    ens_mis_d = [float(((np.mean(p_mis_draws_seeds[d], axis=0) >= 0.5) == y).mean()) * 100.0 for d in range(D)]
    ens_delta = ens_true - float(np.mean(ens_mis_d))

    # Per-pair correctness averaged over S (true) and over S x D (mis) -> exact algebraic identity with Delta!
    c_true_mean = np.mean([((p >= 0.5).astype(np.float64) == y).astype(np.float64) for p in p_true_seeds], axis=0)
    c_mis_mean = np.mean(
        [
            ((p_mis_draws_seeds[d][s] >= 0.5).astype(np.float64) == y).astype(np.float64)
            for d in range(D)
            for s in range(S)
        ],
        axis=0,
    )

    tids = sorted({r["trial_id"] for r in rows})
    tpos = {t: k for k, t in enumerate(tids)}
    nt = len(tids)
    tc = np.zeros(nt, dtype=np.float64)
    ta = np.zeros(nt, dtype=np.float64)
    tb = np.zeros(nt, dtype=np.float64)
    for i, r in enumerate(rows):
        k = tpos[r["trial_id"]]
        tc[k] += 1.0
        ta[k] += c_true_mean[i]
        tb[k] += c_mis_mean[i]

    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, nt, size=(BOOT_REPS, nt))
    bd = ((ta[draws] - tb[draws]).sum(axis=1) / tc[draws].sum(axis=1)) * 100.0

    return {
        "true_seed_mean": round(float(np.mean(acc_true_s)), 2),
        "true_seed_sd": round(float(np.std(acc_true_s, ddof=0)), 2),
        "mis_3draw_seed_mean": round(float(np.mean(acc_mis_draw_means)), 2),
        "mis_3draw_per_draw_means": [round(x, 2) for x in acc_mis_draw_means],
        "mis_draw_sd": round(float(np.std(acc_mis_draw_means, ddof=0)), 2),
        "mis_avg_seed_sd": round(float(np.std(acc_mis_avg_per_seed, ddof=0)), 2),
        "delta_seed_mean_pp": round(float(np.mean(delta_per_seed)), 2),
        "delta_seed_sd": round(float(np.std(delta_per_seed, ddof=0)), 2),
        "delta_ensemble_pp": round(ens_delta, 2),
        "ci95_cluster_bootstrap": [round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)],
    }


def _auroc_fast(y, s):
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ys = y[order]
    ss = s[order]
    # Handle ties cleanly only when ties exist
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


def _probe_boot_worker(args):
    return probe_boot_contrast(*args)


def probe_boot_contrast(cand_rows, sa_seeds, sb_draws_seeds, is_multidraw=False, norm_a="raw", norm_b="raw", compute_macro=False):
    """Paired trial_id-cluster bootstrap 95% CI for hallucination probes (AUROC, Pooled AUPRC, optional Task-Macro AUPRC).
    When is_multidraw=True, sb_draws_seeds is list[D] of list[S] of arrays[N], computing:
      Delta = (1/S) * sum_s [ M(true, s) - (1/D) * sum_d M(mis, s, d) ]
    When is_multidraw=False, sb_draws_seeds is list[S] of arrays[N] (wrapped as D=1).
    """
    sb_ds = sb_draws_seeds if is_multidraw else [sb_draws_seeds]
    S = len(sa_seeds)
    D = len(sb_ds)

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

    # Point estimates: seed-level & ensemble-prob
    pa_s = [apply_norm(p, norm_a, tasks, tids) for p in sa_seeds]
    pb_ds = [[apply_norm(sb_ds[d][s], norm_b, tasks, tids) for s in range(S)] for d in range(D)]

    roc_a_s = [_auroc_fast(y, p) * 100.0 for p in pa_s]
    prc_a_s = [_auprc_fast(y, p) * 100.0 for p in pa_s]
    roc_b_ds = [[_auroc_fast(y, pb_ds[d][s]) * 100.0 for s in range(S)] for d in range(D)]
    prc_b_ds = [[_auprc_fast(y, pb_ds[d][s]) * 100.0 for s in range(S)] for d in range(D)]

    roc_b_draw_m = [float(np.mean(roc_b_ds[d])) for d in range(D)]
    prc_b_draw_m = [float(np.mean(prc_b_ds[d])) for d in range(D)]
    roc_d_s = [roc_a_s[s] - float(np.mean([roc_b_ds[d][s] for d in range(D)])) for s in range(S)]
    prc_d_s = [prc_a_s[s] - float(np.mean([prc_b_ds[d][s] for d in range(D)])) for s in range(S)]

    pa_ens = apply_norm(np.mean(sa_seeds, axis=0), norm_a, tasks, tids)
    pb_ens_d = [apply_norm(np.mean(sb_ds[d], axis=0), norm_b, tasks, tids) for d in range(D)]
    roc_ens_d = _auroc_fast(y, pa_ens) * 100.0 - float(np.mean([_auroc_fast(y, p) * 100.0 for p in pb_ens_d]))
    prc_ens_d = _auprc_fast(y, pa_ens) * 100.0 - float(np.mean([_auprc_fast(y, p) * 100.0 for p in pb_ens_d]))

    if compute_macro:
        mac_a_s = [macro_ap(y, p, tasks) for p in pa_s]
        mac_b_ds = [[macro_ap(y, pb_ds[d][s], tasks) for s in range(S)] for d in range(D)]
        mac_b_draw_m = [float(np.mean(mac_b_ds[d])) for d in range(D)]
        mac_d_s = [mac_a_s[s] - float(np.mean([mac_b_ds[d][s] for d in range(D)])) for s in range(S)]
        mac_ens_d = macro_ap(y, pa_ens, tasks) - float(np.mean([macro_ap(y, p, tasks) for p in pb_ens_d]))

    # Trial-cluster bootstrap jointly resampling trial_id across true & all mismatch draws
    # Uses exact per-seed average inside every replicate for exact alignment with Delta formula!
    by_t = collections.defaultdict(list)
    for i, r in enumerate(cand_rows):
        by_t[r["trial_id"]].append(i)
    uniq_t = sorted(by_t.keys())
    nt = len(uniq_t)
    t_y = [y[by_t[t]] for t in uniq_t]
    t_tk = [tasks[by_t[t]] for t in uniq_t]

    # Pre-slice raw & per-trial-z arrays per trial for speed (per-trial z-score is invariant to trial resampling!)
    def prep_slices(vec_list, ntype):
        out = []
        for v in vec_list:
            if ntype == "trial_z":
                out.append([((v[by_t[t]] - v[by_t[t]].mean()) / max(v[by_t[t]].std(), 1e-6)) for t in uniq_t])
            else:
                out.append([v[by_t[t]] for t in uniq_t])
        return out

    ta_s = prep_slices(sa_seeds, norm_a)
    tb_ds = [prep_slices(sb_ds[d], norm_b) for d in range(D)]

    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, nt, size=(BOOT_REPS, nt))
    b_roc = np.empty(BOOT_REPS, dtype=np.float64)
    b_prc = np.empty(BOOT_REPS, dtype=np.float64)
    b_mac = np.empty(BOOT_REPS, dtype=np.float64) if compute_macro else None

    # Use ensemble-prob vectors inside bootstrap when norm is raw/trial_z? No — compute exact S-seed mean
    # across all S=3 seeds and D draws so the bootstrap distribution matches the exact Delta formula!
    for b in range(BOOT_REPS):
        d_idx = draws[b]
        yb = np.concatenate([t_y[k] for k in d_idx])
        tkb = np.concatenate([t_tk[k] for k in d_idx]) if (norm_a == "task_z" or norm_b == "task_z" or compute_macro) else None
        r_sum, p_sum, m_sum = 0.0, 0.0, 0.0
        for s in range(S):
            sa_b = np.concatenate([ta_s[s][k] for k in d_idx])
            if norm_a == "task_z":
                sa_b = p3u.zscore_per_task(sa_b, tkb)
            ra = _auroc_fast(yb, sa_b) * 100.0
            pa = _auprc_fast(yb, sa_b) * 100.0
            ma = macro_ap(yb, sa_b, tkb) if compute_macro else 0.0
            rb_acc, pb_acc, mb_acc = 0.0, 0.0, 0.0
            for d in range(D):
                sb_b = np.concatenate([tb_ds[d][s][k] for k in d_idx])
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
        "auroc": {
            "a_seed_mean": round(float(np.mean(roc_a_s)), 2),
            "a_seed_sd": round(float(np.std(roc_a_s, ddof=0)), 2),
            "b_mean": round(float(np.mean(roc_b_draw_m)), 2),
            "b_draw_sd": round(float(np.std(roc_b_draw_m, ddof=0)), 2) if is_multidraw else 0.0,
            "delta_seed_mean_pp": round(float(np.mean(roc_d_s)), 2),
            "delta_seed_sd": round(float(np.std(roc_d_s, ddof=0)), 2),
            "delta_ensemble_pp": round(roc_ens_d, 2),
            "ci95_cluster_bootstrap": [round(float(np.nanpercentile(b_roc, 2.5)), 2), round(float(np.nanpercentile(b_roc, 97.5)), 2)],
        },
        "pooled_auprc": {
            "a_seed_mean": round(float(np.mean(prc_a_s)), 2),
            "a_seed_sd": round(float(np.std(prc_a_s, ddof=0)), 2),
            "b_mean": round(float(np.mean(prc_b_draw_m)), 2),
            "b_draw_sd": round(float(np.std(prc_b_draw_m, ddof=0)), 2) if is_multidraw else 0.0,
            "delta_seed_mean_pp": round(float(np.mean(prc_d_s)), 2),
            "delta_seed_sd": round(float(np.std(prc_d_s, ddof=0)), 2),
            "delta_ensemble_pp": round(prc_ens_d, 2),
            "ci95_cluster_bootstrap": [round(float(np.nanpercentile(b_prc, 2.5)), 2), round(float(np.nanpercentile(b_prc, 97.5)), 2)],
        },
    }
    if compute_macro:
        res["task_macro_auprc"] = {
            "a_seed_mean": round(float(np.mean(mac_a_s)), 2),
            "a_seed_sd": round(float(np.std(mac_a_s, ddof=0)), 2),
            "b_mean": round(float(np.mean(mac_b_draw_m)), 2),
            "b_draw_sd": round(float(np.std(mac_b_draw_m, ddof=0)), 2) if is_multidraw else 0.0,
            "delta_seed_mean_pp": round(float(np.mean(mac_d_s)), 2),
            "delta_seed_sd": round(float(np.std(mac_d_s, ddof=0)), 2),
            "delta_ensemble_pp": round(mac_ens_d, 2),
            "ci95_cluster_bootstrap": [round(float(np.nanpercentile(b_mac, 2.5)), 2), round(float(np.nanpercentile(b_mac, 97.5)), 2)],
        }
    return res


def compute_table4_verification(rows, probs_seeds, lam=1.5):
    """Directly verifies Table 4 counts, Hard Oracle, Zero-Break Opportunity, AND SoftOracle (both seed_mean & ensemble_prob)."""
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    h1 = np.array([r["h1"] for r in rows], dtype=np.int64)
    h2 = np.array([r["h2"] for r in rows], dtype=np.int64)
    p_ens = np.mean(probs_seeds, axis=0)

    def soft_probs(p):
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        logit = np.log(p_clip / (1.0 - p_clip))
        # Penalty pushes toward non-hallucinating model: if h1=1,h2=0 -> -lam; if h1=0,h2=1 -> +lam
        adj = logit + lam * (h2 - h1)
        return 1.0 / (1.0 + np.exp(-adj))

    p_soft_seeds = [soft_probs(p) for p in probs_seeds]
    p_soft_ens = soft_probs(p_ens)

    def summarize_slice(idxs):
        if not idxs:
            return None
        sub_r = [rows[i] for i in idxs]
        ys = y[idxs]
        pe = p_ens[idxs]
        h1s, h2s = h1[idxs], h2[idxs]
        pred_e = (pe >= 0.5).astype(np.float64)
        wrong_e = (pred_e != ys)
        g1 = (h1s == 0) & (h2s == 0)
        g2 = (h1s == 1) & (h2s == 0)
        g3 = (h1s == 0) & (h2s == 1)
        g4 = (h1s == 1) & (h2s == 1)
        asym = g2 | g3

        # Hard oracle chooses non-hallucinating model on G2/G3: y_hard = 0 on G2 (prefer B), 1 on G3 (prefer A)
        hard_pred = pred_e.copy()
        hard_pred[g2] = 0.0
        hard_pred[g3] = 1.0
        fixable = int((wrong_e & asym & (hard_pred == ys)).sum())
        break_risk = int(((~wrong_e) & asym & (hard_pred != ys)).sum())
        n = len(idxs)

        # Dual accounting for baseline & SoftOracle (lambda=1.5)
        base_s = [float(((p[idxs] >= 0.5) == ys).mean()) * 100.0 for p in probs_seeds]
        soft_s = [float(((p[idxs] >= 0.5) == ys).mean()) * 100.0 for p in p_soft_seeds]
        base_ens = float((pred_e == ys).mean()) * 100.0
        soft_ens = float(((p_soft_ens[idxs] >= 0.5) == ys).mean()) * 100.0

        # Paired cluster bootstrap 95% CI for SoftOracle vs Baseline (both seed_mean AND ensemble_prob)
        c_base_m = np.mean([((p[idxs] >= 0.5).astype(np.float64) == ys).astype(np.float64) for p in probs_seeds], axis=0)
        c_soft_m = np.mean([((p[idxs] >= 0.5).astype(np.float64) == ys).astype(np.float64) for p in p_soft_seeds], axis=0)
        c_base_e = (pred_e == ys).astype(np.float64)
        c_soft_e = ((p_soft_ens[idxs] >= 0.5).astype(np.float64) == ys).astype(np.float64)

        tids = sorted({r["trial_id"] for r in sub_r})
        tpos = {t: k for k, t in enumerate(tids)}
        nt = len(tids)
        tc, d_sm, d_en = np.zeros(nt), np.zeros(nt), np.zeros(nt)
        for li, r in enumerate(sub_r):
            k = tpos[r["trial_id"]]
            tc[k] += 1.0
            d_sm[k] += c_soft_m[li] - c_base_m[li]
            d_en[k] += c_soft_e[li] - c_base_e[li]
        rng = np.random.default_rng(BOOT_SEED)
        draws = rng.integers(0, nt, size=(BOOT_REPS, nt))
        bd_sm = (d_sm[draws].sum(axis=1) / tc[draws].sum(axis=1)) * 100.0
        bd_en = (d_en[draws].sum(axis=1) / tc[draws].sum(axis=1)) * 100.0

        return {
            "n_pairs": n,
            "n_trials": nt,
            "baseline_seed_mean": round(float(np.mean(base_s)), 2),
            "baseline_ensemble_prob": round(base_ens, 2),
            "ensemble_total_errors": int(wrong_e.sum()),
            "ensemble_G1_errors": int((wrong_e & g1).sum()),
            "ensemble_G1_error_share_pct": round(100.0 * float((wrong_e & g1).sum()) / max(int(wrong_e.sum()), 1), 1),
            "ensemble_G4_errors": int((wrong_e & g4).sum()),
            "ensemble_fixable_G2G3": fixable,
            "ensemble_break_risk_G2G3": break_risk,
            "hard_oracle_delta_ensemble_pp": round(100.0 * (fixable - break_risk) / n, 2),
            "zero_break_opportunity_ensemble_pp": round(100.0 * fixable / n, 2),
            "soft_oracle_lam15_delta_seed_mean_pp": round(float(np.mean(soft_s) - np.mean(base_s)), 2),
            "soft_oracle_lam15_ci95_seed_mean": [round(float(np.percentile(bd_sm, 2.5)), 2), round(float(np.percentile(bd_sm, 97.5)), 2)],
            "soft_oracle_lam15_delta_ensemble_pp": round(soft_ens - base_ens, 2),
            "soft_oracle_lam15_ci95_ensemble": [round(float(np.percentile(bd_en, 2.5)), 2), round(float(np.percentile(bd_en, 97.5)), 2)],
        }

    all_idx = list(range(len(rows)))
    by_c = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_c[r["combo"]].append(i)
    return {
        "ALL": summarize_slice(all_idx),
        "LGM+LGM": summarize_slice(by_c["LGM+LGM"]),
        "LGM+Spec": summarize_slice(by_c["LGM+Spec"]),
        "Spec+Spec": summarize_slice(by_c["Spec+Spec"]),
    }


def run_part1_pairwise(data, device):
    print("\n=== PART 1: PAIRWISE 3-DRAW DIRECT CLUSTER-BOOTSTRAP CIs + TABLE 4 + P4-A CHECKPOINT FREEZE ===", flush=True)
    q5_c = data["q5_c"]
    held_algos = set(q5_c["protocols"]["P2_algo_holdout"]["held_out_lgms"]) | set(
        q5_c["protocols"]["P2_algo_holdout"]["held_out_specialists"]
    )
    held_tasks = set(q5_c["protocols"]["P3_task_holdout"]["held_out_tasks"])

    all_p = data["pair_rows"]
    p1_tr = [r for r in all_p if r["trial_id"] in data["train_set"]]
    p1_ev = [r for r in all_p if r["trial_id"] in data["eval_122_set"]]
    p2_tr = [r for r in p1_tr if r["model1"] not in held_algos and r["model2"] not in held_algos]
    p2_any = [r for r in p1_ev if (r["model1"] in held_algos or r["model2"] in held_algos)]
    p2_both = [r for r in p1_ev if (r["model1"] in held_algos and r["model2"] in held_algos)]
    p3_tr = [r for r in p1_tr if r["task"] not in held_tasks]
    p3_ev = [r for r in all_p if r["task"] in held_tasks]

    out = {}
    table4 = {}
    ckpt_manifest = {}

    for pname, tr_r, ev_views, z_unseen in [
        ("P1_content_dedup122", p1_tr, {"eval_122": p1_ev}, False),
        ("P2_algo_dedup122", p2_tr, {"eval_any": p2_any, "eval_both": p2_both}, False),
        ("P3_task_unseen96", p3_tr, {"eval_96": p3_ev}, True),
    ]:
        tr_tids = sorted({r["trial_id"] for r in tr_r})
        tr_manifest_sha = p3u.canonical_sha({"protocol": pname, "n_pairs": len(tr_r), "train_tids": tr_tids})
        print(f"\n--- {pname}: train={len(tr_tids)} trials / {len(tr_r)} pairs (manifest {tr_manifest_sha[:12]}) ---", flush=True)

        seen_tasks = {r["task"] for r in tr_r}
        dv_tr = torch.stack([data["deg_t"][r["trial_id"]] for r in tr_r], 0)
        deg_stats = (dv_tr.mean(0), dv_tr.std(0).clamp_min(1e-6))

        sim_cache = {bb: p3u.fit_sym_std(p3u.build_scalar_sim_pair(tr_r, bb, data)) for bb in ("CLIP_ML", "HiRQA", "QualiCLIP")}
        preds = {vn: {} for vn in ev_views}
        ckpt_manifest[pname] = {
            "train_n_trials": len(tr_tids),
            "train_n_pairs": len(tr_r),
            "train_manifest_sha256": tr_manifest_sha,
            "excluded_algos": sorted(held_algos) if pname.startswith("P2") else [],
            "excluded_tasks": sorted(held_tasks) if pname.startswith("P3") else [],
            "checkpoints": {},
        }

        run_specs = [("CLIP_L12", "NR", 0)]
        for bb in ("CLIP_ML", "HiRQA", "QualiCLIP"):
            run_specs.extend([
                (bb, "NR", 0),
                (bb, "LQ_true", 0),
                (bb, "LQ_mis", 0),
                (bb, "LQ_mis", 1),
                (bb, "LQ_mis", 2),
                (bb, "TaskDeg", 0),
                (bb, "ScalarSim", 0),
            ])

        for bb, mode, md in run_specs:
            arm_key = f"{bb}__{mode}" if mode != "LQ_mis" else f"{bb}__LQ_mis_tr_ev_d{md}"
            ss = sim_cache.get(bb)
            xa, ea, xb, eb, ytr = p3u.build_pair_x(tr_r, bb, mode, data, mis_draw=md, sim_stats=ss, deg_stats=deg_stats)
            ev_t = {
                vn: p3u.build_pair_x(er, bb, mode, data, mis_draw=md, sim_stats=ss, deg_stats=deg_stats, zero_unseen=z_unseen, seen_tasks=seen_tasks)
                for vn, er in ev_views.items()
            }
            for vn in ev_views:
                preds[vn][arm_key] = []
            ev_mis_t = {}
            if mode == "LQ_true":
                for d_i in range(3):
                    for vn, er in ev_views.items():
                        ev_mis_t[(vn, d_i)] = p3u.build_pair_x(er, bb, "LQ_mis", data, mis_draw=d_i)
                        preds[vn][f"{bb}__LQ_mis_eval_d{d_i}"] = []

            ckpt_manifest[pname]["checkpoints"][arm_key] = {}
            for seed in SEEDS:
                cpath = CKPT_ROOT / "p4a_pairwise" / pname / f"{arm_key}__seed{seed}.pt"
                if cpath.exists():
                    ck = torch.load(cpath, map_location="cpu", weights_only=False)
                    m = p3u.EqualCapPairMLP(int(xa.shape[1]), 0 if ea is None else int(ea.shape[1])).to(device)
                    m.load_state_dict(ck["state_dict"])
                    m.eval()
                    ckpt_manifest[pname]["checkpoints"][arm_key][str(seed)] = {
                        "path": str(cpath),
                        "sha256": file_sha256(cpath),
                        "bytes": cpath.stat().st_size,
                    }
                else:
                    m = p3u.train_pair(xa, ea, xb, eb, ytr, seed, device)
                    payload = {
                        "protocol": pname,
                        "arm": arm_key,
                        "backbone": bb,
                        "mode": mode,
                        "mis_draw": md,
                        "seed": seed,
                        "d_vis": int(xa.shape[1]),
                        "d_extra": 0 if ea is None else int(ea.shape[1]),
                        "state_dict": {k: v.cpu() for k, v in m.state_dict().items()},
                        "deg_stats": [deg_stats[0].cpu(), deg_stats[1].cpu()] if mode == "TaskDeg" else None,
                        "sim_stats": [ss[0].cpu(), ss[1].cpu()] if mode == "ScalarSim" else None,
                        "seen_tasks": sorted(seen_tasks),
                        "train_manifest_sha256": tr_manifest_sha,
                        "train_n_trials": len(tr_tids),
                        "train_n_pairs": len(tr_r),
                    }
                    ckpt_manifest[pname]["checkpoints"][arm_key][str(seed)] = save_ckpt_with_hash(cpath, payload)

                for vn in ev_views:
                    vxa, vea, vxb, veb, _ = ev_t[vn]
                    preds[vn][arm_key].append(p3u.pred_pair(m, vxa, vea, vxb, veb, device))
                    if mode == "LQ_true":
                        for d_i in range(3):
                            mxa, mea, mxb, meb, _ = ev_mis_t[(vn, d_i)]
                            preds[vn][f"{bb}__LQ_mis_eval_d{d_i}"].append(p3u.pred_pair(m, mxa, mea, mxb, meb, device))
                del m

        for vn in ev_views:
            preds[vn]["Fusion_NR__HiRQA_CLIP"] = [0.5 * (a + b) for a, b in zip(preds[vn]["HiRQA__NR"], preds[vn]["CLIP_ML__NR"])]
            preds[vn]["Fusion_NR__QualiCLIP_CLIP"] = [0.5 * (a + b) for a, b in zip(preds[vn]["QualiCLIP__NR"], preds[vn]["CLIP_ML__NR"])]

        p_out = {}
        for vn, er in ev_views.items():
            arms_s = {k: p3u.dual_pair_summary(er, v) for k, v in preds[vn].items()}
            direct_3draw = {}
            for bb in ("CLIP_ML", "HiRQA", "QualiCLIP"):
                direct_3draw[bb] = {
                    "LQ_true_vs_NR": p3u.pair_boot(er, preds[vn][f"{bb}__LQ_true"], preds[vn][f"{bb}__NR"]),
                    "LQ_true_vs_mis_eval_3d": pair_boot_3draw_direct(
                        er, preds[vn][f"{bb}__LQ_true"], [preds[vn][f"{bb}__LQ_mis_eval_d{d}"] for d in range(3)]
                    ),
                    "LQ_true_vs_mis_trev_3d": pair_boot_3draw_direct(
                        er, preds[vn][f"{bb}__LQ_true"], [preds[vn][f"{bb}__LQ_mis_tr_ev_d{d}"] for d in range(3)]
                    ),
                    "ScalarSim_vs_NR": p3u.pair_boot(er, preds[vn][f"{bb}__ScalarSim"], preds[vn][f"{bb}__NR"]),
                    "TaskDeg_vs_NR": p3u.pair_boot(er, preds[vn][f"{bb}__TaskDeg"], preds[vn][f"{bb}__NR"]),
                }
            fusions = {
                "Fusion_QualiCLIP_CLIP_vs_CLIP_ML": p3u.pair_boot(er, preds[vn]["Fusion_NR__QualiCLIP_CLIP"], preds[vn]["CLIP_ML__NR"]),
                "Fusion_HiRQA_CLIP_vs_CLIP_ML": p3u.pair_boot(er, preds[vn]["Fusion_NR__HiRQA_CLIP"], preds[vn]["CLIP_ML__NR"]),
            }
            p_out[vn] = {
                "n_pairs": len(er),
                "n_trials": len({r["trial_id"] for r in er}),
                "arms": arms_s,
                "direct_3draw_contrasts": direct_3draw,
                "fusion_contrasts": fusions,
            }
            # Table 4 verification for CLIP_ML__NR
            table4[f"{pname}__{vn}"] = compute_table4_verification(er, preds[vn]["CLIP_ML__NR"], lam=1.5)

            print(f"  View={vn} (n_trials={p_out[vn]['n_trials']}, n_pairs={len(er)}):", flush=True)
            for bb in ("CLIP_ML", "HiRQA", "QualiCLIP"):
                d_ev = direct_3draw[bb]["LQ_true_vs_mis_eval_3d"]
                d_tr = direct_3draw[bb]["LQ_true_vs_mis_trev_3d"]
                s_acc = arms_s[f"{bb}__ScalarSim"]["all"]
                print(
                    f"    {bb:9s}: LQ-misEval3d={d_ev['delta_seed_mean_pp']:+5.2f} {d_ev['ci95_cluster_bootstrap']} "
                    f"(seedSD={d_ev['delta_seed_sd']:.2f}, drawSD={d_ev['mis_draw_sd']:.2f}) | "
                    f"LQ-misTrEv3d={d_tr['delta_seed_mean_pp']:+5.2f} {d_tr['ci95_cluster_bootstrap']} | "
                    f"ScalarSim={s_acc['seed_mean']:.2f}±{s_acc['seed_std']:.2f}",
                    flush=True,
                )
        out[pname] = p_out

    print("\n  Table 4 Verification (P1 ALL & Subgroups incl. Spec+Spec 76p):")
    for sk, sv in table4["P1_content_dedup122__eval_122"].items():
        print(f"    P1 {sk:10s}: {json.dumps(sv)}", flush=True)
    return out, table4, ckpt_manifest


def run_part2_probes(data, device):
    print("\n=== PART 2: 3-BACKBONE PROBES + 3-DRAW DIRECT CIs + P3 CALIBRATION/PER-TASK + CHECKPOINT FREEZE ===", flush=True)
    held_tasks = set(data["q5_c"]["protocols"]["P3_task_holdout"]["held_out_tasks"])
    held_algos = set(data["q5_c"]["protocols"]["P2_algo_holdout"]["held_out_lgms"]) | set(
        data["q5_c"]["protocols"]["P2_algo_holdout"]["held_out_specialists"]
    )
    all_c = data["cand_rows"]
    splits = {
        "P1_dedup122": (
            [c for c in all_c if c["trial_id"] in data["train_set"]],
            [c for c in all_c if c["trial_id"] in data["eval_122_set"]],
            False,
        ),
        "P2_unseen_algos": (
            [c for c in all_c if c["trial_id"] in data["train_set"] and c["model"] not in held_algos],
            [c for c in all_c if c["trial_id"] in data["eval_122_set"] and c["model"] in held_algos],
            False,
        ),
        "P3_unseen_tasks96": (
            [c for c in all_c if c["trial_id"] in data["train_set"] and c["task"] not in held_tasks],
            [c for c in all_c if c["task"] in held_tasks],
            True,
        ),
    }

    def build_c(bb, rows, mode, s_stats, deg_stats, mis_draw=0, zero_unseen=False, seen_t=None):
        f = data["feats"][bb]
        ic = torch.tensor([r["cand_idx"] for r in rows], dtype=torch.long)
        y = torch.tensor([r["halluc"] for r in rows], dtype=torch.float32)
        if mode == "NR":
            return f[ic], None, y
        if mode == "LQ_true":
            il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
            return torch.cat([f[ic], f[il], f[ic] - f[il]], -1), None, y
        if mode == "LQ_mis":
            il = torch.tensor([r["lq_mis_idxs"][mis_draw] for r in rows], dtype=torch.long)
            return torch.cat([f[ic], f[il], f[ic] - f[il]], -1), None, y
        if mode == "TaskDeg":
            oh = torch.zeros(len(rows), data["n_tasks"])
            wg = torch.tensor([[r["with_gt"]] for r in rows], dtype=torch.float32)
            dv = ((torch.stack([data["deg_t"][r["trial_id"]] for r in rows], 0) - deg_stats[0]) / deg_stats[1]).clamp(-5, 5)
            for i, r in enumerate(rows):
                if not (zero_unseen and seen_t is not None and r["task"] not in seen_t):
                    oh[i, r["task_idx"]] = 1.0
            return f[ic], torch.cat([oh, wg, dv], -1), y
        if mode == "ScalarSim":
            il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
            pi = torch.tensor([r["pix_idx"] for r in rows], dtype=torch.long)
            s = p3u.build_scalar_sim_single(ic, il, pi, bb, data)
            return f[ic], ((s - s_stats[0]) / s_stats[1]).clamp(-5, 5), y
        raise ValueError(mode)

    out = {}
    ckpt_manifest = {}

    # First record P3 per-task sample size & positive rate once (shared denominator across all backbones!)
    ev_p3 = splits["P3_unseen_tasks96"][1]
    p3_task_denom = {}
    for tk in sorted({r["task"] for r in ev_p3}):
        sub = [r for r in ev_p3 if r["task"] == tk]
        n_pos = sum(r["halluc"] for r in sub)
        p3_task_denom[tk] = {
            "n_trials": len({r["trial_id"] for r in sub}),
            "n_candidates": len(sub),
            "n_pos": n_pos,
            "n_neg": len(sub) - n_pos,
            "pos_rate_pct": round(100.0 * n_pos / len(sub), 2),
        }
    out["P3_unseen_tasks_denominator"] = {
        "total_trials": len({r["trial_id"] for r in ev_p3}),
        "total_candidates": len(ev_p3),
        "total_pos": sum(r["halluc"] for r in ev_p3),
        "total_pos_rate_pct": round(100.0 * sum(r["halluc"] for r in ev_p3) / len(ev_p3), 2),
        "per_task": p3_task_denom,
    }
    print("  P3 Denominator:", json.dumps(out["P3_unseen_tasks_denominator"]), flush=True)

    for bb in ("CLIP_ML", "HiRQA", "QualiCLIP"):
        out[bb] = {}
        ckpt_manifest[bb] = {}
        for pname, (tr_c, ev_c, z_un) in splits.items():
            tr_tids = sorted({r["trial_id"] for r in tr_c})
            tr_manifest_sha = p3u.canonical_sha({"protocol": pname, "n_cands": len(tr_c), "train_tids": tr_tids})
            y_tr_np = np.array([r["halluc"] for r in tr_c], dtype=np.int64)
            pos_weight = float((y_tr_np == 0).sum()) / max(float((y_tr_np == 1).sum()), 1.0)

            dv = torch.stack([data["deg_t"][r["trial_id"]] for r in tr_c], 0)
            deg_stats = (dv.mean(0), dv.std(0).clamp_min(1e-6))
            ic = torch.tensor([r["cand_idx"] for r in tr_c], dtype=torch.long)
            il = torch.tensor([r["lq_true_idx"] for r in tr_c], dtype=torch.long)
            pi = torch.tensor([r["pix_idx"] for r in tr_c], dtype=torch.long)
            s_tr = p3u.build_scalar_sim_single(ic, il, pi, bb, data)
            s_stats = (s_tr.mean(0), s_tr.std(0).clamp_min(1e-6))
            seen_t = {r["task"] for r in tr_c}

            preds, tr_preds = {}, {}
            ckpt_manifest[bb][pname] = {
                "train_n_trials": len(tr_tids),
                "train_n_cands": len(tr_c),
                "train_pos_weight": round(pos_weight, 4),
                "train_manifest_sha256": tr_manifest_sha,
                "checkpoints": {},
            }

            modes = [("NR", 0), ("LQ_true", 0), ("TaskDeg", 0), ("ScalarSim", 0), ("LQ_mis", 0), ("LQ_mis", 1), ("LQ_mis", 2)]
            for mode, md in modes:
                arm_key = mode if mode != "LQ_mis" else f"LQ_mis_trev_d{md}"
                tx, te, ty = build_c(bb, tr_c, mode, s_stats, deg_stats, mis_draw=md)
                vx, ve, _ = build_c(bb, ev_c, mode, s_stats, deg_stats, mis_draw=md, zero_unseen=z_un, seen_t=seen_t)
                preds[arm_key], tr_preds[arm_key] = [], []
                if mode == "LQ_true":
                    for d in range(3):
                        preds[f"LQ_mis_eval_d{d}"] = []
                ckpt_manifest[bb][pname]["checkpoints"][arm_key] = {}
                for seed in SEEDS:
                    cpath = CKPT_ROOT / "p4a_probes" / pname / f"{bb}__{arm_key}__seed{seed}.pt"
                    if cpath.exists():
                        ck = torch.load(cpath, map_location="cpu", weights_only=False)
                        mp = p3u.EqualCapProbeMLP(int(tx.shape[1]), 0 if te is None else int(te.shape[1])).to(device)
                        mp.load_state_dict(ck["state_dict"])
                        mp.eval()
                        ckpt_manifest[bb][pname]["checkpoints"][arm_key][str(seed)] = {
                            "path": str(cpath),
                            "sha256": file_sha256(cpath),
                            "bytes": cpath.stat().st_size,
                        }
                    else:
                        mp = p3u.train_probe(tx, te, ty, seed, device)
                        payload = {
                            "protocol": pname,
                            "backbone": bb,
                            "arm": arm_key,
                            "mode": mode,
                            "mis_draw": md,
                            "seed": seed,
                            "d_vis": int(tx.shape[1]),
                            "d_extra": 0 if te is None else int(te.shape[1]),
                            "train_pos_weight": pos_weight,
                            "state_dict": {k: v.cpu() for k, v in mp.state_dict().items()},
                            "deg_stats": [deg_stats[0].cpu(), deg_stats[1].cpu()] if mode == "TaskDeg" else None,
                            "s_stats": [s_stats[0].cpu(), s_stats[1].cpu()] if mode == "ScalarSim" else None,
                            "seen_tasks": sorted(seen_t),
                            "train_manifest_sha256": tr_manifest_sha,
                        }
                        ckpt_manifest[bb][pname]["checkpoints"][arm_key][str(seed)] = save_ckpt_with_hash(cpath, payload)

                    tr_preds[arm_key].append(p3u.pred_probe(mp, tx, te, device))
                    preds[arm_key].append(p3u.pred_probe(mp, vx, ve, device))
                    if mode == "LQ_true":
                        for d in range(3):
                            mx, me, _ = build_c(bb, ev_c, "LQ_mis", s_stats, deg_stats, mis_draw=d)
                            preds[f"LQ_mis_eval_d{d}"].append(p3u.pred_probe(mp, mx, me, device))
                    del mp

            y_ev = np.array([r["halluc"] for r in ev_c], dtype=np.int64)
            tasks_ev = np.array([r["task"] for r in ev_c])
            tids_ev = np.array([r["trial_id"] for r in ev_c])
            uniq_t = sorted(set(tasks_ev))
            is_p3 = (pname == "P3_unseen_tasks96")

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
                    tm_e = float(np.mean([_auprc_fast(y_ev[tasks_ev == tk], ens[tasks_ev == tk]) * 100.0 for tk in uniq_t]))
                    tz_s = [_auprc_fast(y_ev, p3u.zscore_per_task(p, tasks_ev)) * 100.0 for p in plist]
                    tz_e = _auprc_fast(y_ev, p3u.zscore_per_task(ens, tasks_ev)) * 100.0
                    trz_s = [_auprc_fast(y_ev, p3u.zscore_per_trial(p, tids_ev)) * 100.0 for p in plist]
                    trz_e = _auprc_fast(y_ev, p3u.zscore_per_trial(ens, tids_ev)) * 100.0
                    trz_m_s = [float(np.mean([_auprc_fast(y_ev[tasks_ev == tk], p3u.zscore_per_trial(p, tids_ev)[tasks_ev == tk]) * 100.0 for tk in uniq_t])) for p in plist]
                    entry.update({
                        "task_macro_auprc_seed_mean": round(float(np.mean(tm_s)), 2),
                        "task_macro_auprc_seed_std": round(float(np.std(tm_s, ddof=0)), 2),
                        "task_macro_auprc_ensemble": round(tm_e, 2),
                        "transductive_taskz_auprc_seed_mean": round(float(np.mean(tz_s)), 2),
                        "transductive_taskz_auprc_ensemble": round(tz_e, 2),
                        "candgroup_trialz_auprc_seed_mean": round(float(np.mean(trz_s)), 2),
                        "candgroup_trialz_auprc_ensemble": round(trz_e, 2),
                        "candgroup_trialz_macro_seed_mean": round(float(np.mean(trz_m_s)), 2),
                        "calibration_pooled_ensemble": compute_brier_logloss_ece(y_ev, ens),
                    })
                    # Per-task breakdown for key arms (NR, LQ_true, TaskDeg, ScalarSim)
                    if k in ("NR", "LQ_true", "TaskDeg", "ScalarSim"):
                        tr_ens = np.mean(tr_preds[k], axis=0)
                        tr_neg = tr_ens[y_tr_np == 0]
                        thr_fpr10 = float(np.quantile(tr_neg, 0.90))
                        pt = {}
                        for tk in uniq_t:
                            m = (tasks_ev == tk)
                            neg_m = m & (y_ev == 0)
                            ap_s = [_auprc_fast(y_ev[m], p[m]) * 100.0 for p in plist]
                            pt[tk] = {
                                "ap_seed_mean": round(float(np.mean(ap_s)), 2),
                                "ap_ensemble": round(_auprc_fast(y_ev[m], ens[m]) * 100.0, 2),
                                "prob_mean": round(float(ens[m].mean()), 3),
                                "prob_std": round(float(ens[m].std()), 3),
                                "clean_fpr_at_0.50_pct": round(100.0 * float((ens[neg_m] >= 0.50).mean()), 1),
                                "clean_fpr_at_train10_pct": round(100.0 * float((ens[neg_m] >= thr_fpr10).mean()), 1),
                                "calibration": compute_brier_logloss_ece(y_ev[m], ens[m]),
                            }
                        entry["per_task_diagnostics"] = pt
                arms[k] = entry

            # 3-draw mismatch summary (including TaskZ/TrialZ & Task-Macro on P3!)
            mis_sum = {}
            for mtype in ("eval", "trev"):
                d_keys = [f"LQ_mis_{mtype}_d{d}" for d in range(3)]
                ms = {
                    "auroc_3d_mean": round(float(np.mean([arms[k]["auroc_seed_mean"] for k in d_keys])), 2),
                    "auroc_3d_draw_sd": round(float(np.std([arms[k]["auroc_seed_mean"] for k in d_keys], ddof=0)), 2),
                    "auprc_3d_mean": round(float(np.mean([arms[k]["auprc_seed_mean"] for k in d_keys])), 2),
                    "auprc_3d_draw_sd": round(float(np.std([arms[k]["auprc_seed_mean"] for k in d_keys], ddof=0)), 2),
                }
                if is_p3:
                    ms.update({
                        "task_macro_3d_mean": round(float(np.mean([arms[k]["task_macro_auprc_seed_mean"] for k in d_keys])), 2),
                        "task_macro_3d_draw_sd": round(float(np.std([arms[k]["task_macro_auprc_seed_mean"] for k in d_keys], ddof=0)), 2),
                        "taskz_3d_mean": round(float(np.mean([arms[k]["transductive_taskz_auprc_seed_mean"] for k in d_keys])), 2),
                        "taskz_3d_draw_sd": round(float(np.std([arms[k]["transductive_taskz_auprc_seed_mean"] for k in d_keys], ddof=0)), 2),
                        "trialz_3d_mean": round(float(np.mean([arms[k]["candgroup_trialz_auprc_seed_mean"] for k in d_keys])), 2),
                        "trialz_3d_draw_sd": round(float(np.std([arms[k]["candgroup_trialz_auprc_seed_mean"] for k in d_keys], ddof=0)), 2),
                    })
                mis_sum[mtype] = ms

            # Direct paired cluster-bootstrap 95% CIs (true multi-core ProcessPoolExecutor!)
            c_specs = [
                ("LQ_true_vs_NR", (ev_c, preds["LQ_true"], preds["NR"], False, "raw", "raw", is_p3)),
                ("LQ_true_vs_mis_eval_3d", (ev_c, preds["LQ_true"], [preds[f"LQ_mis_eval_d{d}"] for d in range(3)], True, "raw", "raw", is_p3)),
                ("LQ_true_vs_mis_trev_3d", (ev_c, preds["LQ_true"], [preds[f"LQ_mis_trev_d{d}"] for d in range(3)], True, "raw", "raw", is_p3)),
                ("ScalarSim_vs_NR", (ev_c, preds["ScalarSim"], preds["NR"], False, "raw", "raw", is_p3)),
                ("TaskDeg_vs_NR", (ev_c, preds["TaskDeg"], preds["NR"], False, "raw", "raw", is_p3)),
            ]
            if is_p3:
                c_specs.extend([
                    ("LQ_TaskZ_vs_LQ_raw", (ev_c, preds["LQ_true"], preds["LQ_true"], False, "task_z", "raw", True)),
                    ("LQ_TrialZ_vs_LQ_raw", (ev_c, preds["LQ_true"], preds["LQ_true"], False, "trial_z", "raw", True)),
                    ("LQ_TaskZ_vs_NR_raw", (ev_c, preds["LQ_true"], preds["NR"], False, "task_z", "raw", True)),
                    ("LQ_TrialZ_vs_NR_TrialZ", (ev_c, preds["LQ_true"], preds["NR"], False, "trial_z", "trial_z", True)),
                    ("LQ_TrialZ_vs_mis_eval_3d_TrialZ", (ev_c, preds["LQ_true"], [preds[f"LQ_mis_eval_d{d}"] for d in range(3)], True, "trial_z", "trial_z", True)),
                    ("ScalarSim_TaskZ_vs_ScalarSim_raw", (ev_c, preds["ScalarSim"], preds["ScalarSim"], False, "task_z", "raw", True)),
                    ("ScalarSim_TrialZ_vs_ScalarSim_raw", (ev_c, preds["ScalarSim"], preds["ScalarSim"], False, "trial_z", "raw", True)),
                ])
            with concurrent.futures.ProcessPoolExecutor(max_workers=min(12, len(c_specs)), mp_context=multiprocessing.get_context("spawn")) as ex:
                futs = {cname: ex.submit(_probe_boot_worker, cargs) for cname, cargs in c_specs}
                contrasts = {cname: futs[cname].result() for cname, _ in c_specs}

            out[bb][pname] = {
                "n_trials": len({r["trial_id"] for r in ev_c}),
                "n_candidates": len(ev_c),
                "n_pos": int(y_ev.sum()),
                "train_pos_weight": round(pos_weight, 4),
                "arms": arms,
                "mismatch_3draw_summary": mis_sum,
                "direct_contrasts": contrasts,
            }
            c_ev = contrasts["LQ_true_vs_mis_eval_3d"]
            c_tr = contrasts["LQ_true_vs_mis_trev_3d"]
            c_nr = contrasts["LQ_true_vs_NR"]
            print(
                f"  [{bb:9s} {pname:17s}] LQ-NR PRC={c_nr['pooled_auprc']['delta_seed_mean_pp']:+5.2f} {c_nr['pooled_auprc']['ci95_cluster_bootstrap']} | "
                f"LQ-misEval3d ROC={c_ev['auroc']['delta_seed_mean_pp']:+5.2f} {c_ev['auroc']['ci95_cluster_bootstrap']} PRC={c_ev['pooled_auprc']['delta_seed_mean_pp']:+5.2f} {c_ev['pooled_auprc']['ci95_cluster_bootstrap']} | "
                f"LQ-misTrEv3d PRC={c_tr['pooled_auprc']['delta_seed_mean_pp']:+5.2f} {c_tr['pooled_auprc']['ci95_cluster_bootstrap']}",
                flush=True,
            )
            if is_p3:
                c_tz = contrasts["LQ_TaskZ_vs_LQ_raw"]
                print(
                    f"     P3 TaskZ-Raw: Pool={c_tz['pooled_auprc']['delta_seed_mean_pp']:+5.2f} {c_tz['pooled_auprc']['ci95_cluster_bootstrap']} | "
                    f"Macro={c_tz['task_macro_auprc']['delta_seed_mean_pp']:+5.2f} {c_tz['task_macro_auprc']['ci95_cluster_bootstrap']} | "
                    f"Calib(NR/LQ) Brier={arms['NR']['calibration_pooled_ensemble']['brier']:.4f}/{arms['LQ_true']['calibration_pooled_ensemble']['brier']:.4f} "
                    f"ECE={arms['NR']['calibration_pooled_ensemble']['ece_10bin']:.4f}/{arms['LQ_true']['calibration_pooled_ensemble']['ece_10bin']:.4f}",
                    flush=True,
                )
    return out, ckpt_manifest


def run_part3_p4b_fgrestore_checkpoints(device):
    print("\n=== PART 3: FREEZE FGRestore TRAIN_INNER C3 & C0_sym CHECKPOINTS FOR P4-B (ZERO DISRQAD ACCESS!) ===", flush=True)
    train_rows, dev_rows, _ = tq.load_data()
    tr_manifest_sha = p3u.canonical_sha({"dataset": "FGRestore_TRAIN_INNER", "n_pairs": len(train_rows), "n_refs": len({r["ref_image"] for r in train_rows})})
    cache_dir = T02_DATA / "cache"

    specs = [
        ("CLIP_L12", "q0_clip.pt", True),
        ("CLIP_ML", "q0_clip.pt", False),
        ("QualiCLIP_native", "q1_qualiclip.pt", False),
        ("QualiCLIP_224", "q1_qualiclip_224.pt", False),
        ("HiRQA_native", "q2_hirqa.pt", False),
        ("HiRQA_224", "q2_hirqa_224.pt", False),
        ("RN50_IMNET_native", "q2_rn50_imnet_native.pt", False),
        ("RN50_IMNET_224", "q2_rn50_imnet_224.pt", False),
    ]
    manifest = {"train_manifest_sha256": tr_manifest_sha, "n_train_pairs": len(train_rows), "models": {}}

    for name, fn, last768 in specs:
        obj = torch.load(cache_dir / fn, map_location="cpu", weights_only=False)
        k2i = {k: i for i, k in enumerate(obj["keys"])}
        feats = obj["feats"].float()
        if last768:
            feats = feats[:, -768:].contiguous()
        d = int(feats.shape[1])
        X_dev = feats.to(device)
        manifest["models"][name] = {"feature_dim": d, "C3": {}, "C0_sym": {}}

        for head_type in ("C3", "C0_sym"):
            dev_accs = []
            for seed in SEEDS:
                head, n_params, hidden = tq.train_frozen_head(X_dev, train_rows, k2i, head_type, seed, device)
                # Quick historical FGRestore DEV sanity check
                head.eval()
                with torch.inference_mode():
                    ia = torch.tensor([k2i[f"fg::{r['image_nameA']}"] for r in dev_rows], dtype=torch.long, device=device)
                    ib = torch.tensor([k2i[f"fg::{r['image_nameB']}"] for r in dev_rows], dtype=torch.long, device=device)
                    lgs = []
                    for st in range(0, len(dev_rows), 512):
                        a, b = X_dev[ia[st : st + 512]], X_dev[ib[st : st + 512]]
                        lg = head(a, b) if head_type == "C3" else 0.5 * (head(a, b) + head(b, a)[:, [1, 0, 2]])
                        lgs.append(lg.cpu())
                    preds = torch.cat(lgs, 0).argmax(-1).numpy()
                    y_dev = np.array([r["label"] for r in dev_rows])
                    dev_accs.append(float((preds == y_dev).mean()) * 100.0)

                cpath = CKPT_ROOT / "p4b_fgrestore" / f"{name}__{head_type}__seed{seed}.pt"
                info = save_ckpt_with_hash(cpath, {
                    "model_name": name,
                    "head_type": head_type,
                    "feature_dim": d,
                    "hidden": hidden,
                    "n_params": n_params,
                    "seed": seed,
                    "train_manifest_sha256": tr_manifest_sha,
                    "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
                })
                manifest["models"][name][head_type][str(seed)] = info
                del head
            manifest["models"][name][f"{head_type}_fg_dev_sanity_acc"] = round(float(np.mean(dev_accs)), 2)
        del X_dev
        print(
            f"  Frozen {name:18s} (d={d:4d}) | FG DEV sanity: C3={manifest['models'][name]['C3_fg_dev_sanity_acc']:.2f}%, "
            f"C0_sym={manifest['models'][name]['C0_sym_fg_dev_sanity_acc']:.2f}%",
            flush=True,
        )
    return manifest


def run_part4_metadata_audits():
    print("\n=== PART 4: METADATA-ONLY P4-A (Spec+Spec 1,006p) & P4-B (DISRQAD LR/HR/Sources) AUDITS ===", flush=True)
    q5_c = json.loads((T02_HOME / "configs/Q5_CONTRACT.json").read_text())
    sealed_avail = json.loads((OUT_DIR / "SEALED_METADATA_AVAILABILITY.json").read_text()) if (OUT_DIR / "SEALED_METADATA_AVAILABILITY.json").exists() else None
    meta_dir = T02_DATA / "datasets/llbench_meta"

    # Reconstruct intact sealed trial list from Q5_CONTRACT if SEALED_METADATA_AVAILABILITY is local-only
    # Wait: we will copy SEALED_METADATA_AVAILABILITY.json to server before running!
    intact_sealed = set(sealed_avail["intact_sealed_trial_ids"])
    held_algos = set(q5_c["protocols"]["P2_algo_holdout"]["held_out_lgms"]) | set(q5_c["protocols"]["P2_algo_holdout"]["held_out_specialists"])
    held_tasks = set(q5_c["protocols"]["P3_task_holdout"]["held_out_tasks"])

    hall = {(r["trial_id"], r["model"]): (1 if r["hallucination"] == "yes" else 0) for r in csv.DictReader((meta_dir / "hallucination_labels.csv").open())}
    tm_type, trial_task, trial_ds = {}, {}, {}
    sealed_cands = []
    for r in csv.DictReader((meta_dir / "images.csv").open()):
        tid = r["trial_id"]
        if tid in intact_sealed:
            tm_type[(tid, r["model"])] = "LGM" if r["model_type"] == "large_generative_model" else "Spec"
            trial_task[tid] = r["task"]
            trial_ds[tid] = r["dataset"]
            sealed_cands.append(r)

    spec_spec_tids = set()
    spec_spec_tasks = collections.Counter()
    spec_spec_model_pairs = collections.Counter()
    spec_spec_datasets = collections.Counter()
    p2_any_tids, p2_both_tids, p3_tids = set(), set(), set()
    p3_pairs_by_task = collections.Counter()

    for r in csv.DictReader((meta_dir / "pairwise_quality_preferences.csv").open()):
        tid = r["trial_id"]
        if tid not in intact_sealed or r["final_preference"] == "tie":
            continue
        m1, m2 = r["model1"], r["model2"]
        combo = "+".join(sorted([tm_type[(tid, m1)], tm_type[(tid, m2)]]))
        if combo == "Spec+Spec":
            spec_spec_tids.add(tid)
            spec_spec_tasks[trial_task[tid]] += 1
            spec_spec_datasets[trial_ds[tid]] += 1
            spec_spec_model_pairs["__vs__".join(sorted([m1, m2]))] += 1
        if m1 in held_algos or m2 in held_algos:
            p2_any_tids.add(tid)
        if m1 in held_algos and m2 in held_algos:
            p2_both_tids.add(tid)
        if trial_task[tid] in held_tasks:
            p3_tids.add(tid)
            p3_pairs_by_task[trial_task[tid]] += 1

    # P3 sealed candidates per task (for hallucination probe evaluation!)
    p3_cands_by_task = {}
    for tk in sorted(held_tasks):
        sub = [c for c in sealed_cands if c["task"] == tk]
        n_pos = sum(hall[(c["trial_id"], c["model"])] for c in sub)
        p3_cands_by_task[tk] = {
            "n_trials": len({c["trial_id"] for c in sub}),
            "n_candidates": len(sub),
            "n_pos": n_pos,
            "pos_rate_pct": round(100.0 * n_pos / max(len(sub), 1), 2),
            "n_pairs": p3_pairs_by_task[tk],
        }

    p4a_audit = {
        "intact_sealed_trials": len(intact_sealed),
        "P2_any_unique_trials": len(p2_any_tids),
        "P2_both_unique_trials": len(p2_both_tids),
        "P3_unique_trials": len(p3_tids),
        "P3_sealed_per_task": p3_cands_by_task,
        "Spec_plus_Spec_1006_concentration": {
            "total_pairs": sum(spec_spec_tasks.values()),
            "unique_trials": len(spec_spec_tids),
            "n_tasks_represented": len(spec_spec_tasks),
            "by_task": dict(spec_spec_tasks.most_common()),
            "by_source_dataset": dict(spec_spec_datasets.most_common()),
            "n_unique_model_pairs": len(spec_spec_model_pairs),
            "top_15_model_pairs": spec_spec_model_pairs.most_common(15),
        },
    }
    print("  P4-A Sealed Spec+Spec Concentration:", json.dumps(p4a_audit["Spec_plus_Spec_1006_concentration"]), flush=True)

    # DISRQAD metadata CSV audit (tiny CSVs only — ZERO images!)
    p4b_audit = {}
    dis_dir = T02_DATA / "datasets/disrqad_meta"
    dis_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("mos_classic_SR.csv", "mos_diffusion_SR.csv"):
        lp = dis_dir / fn
        if not lp.exists():
            p4b_audit[fn] = {"status": "local_audit_on_mac"}
            continue
        rows = list(csv.DictReader(lp.open()))
        cols = list(rows[0].keys()) if rows else []
        # Parse columns cleanly
        hr_col = next((c for c in cols if "hr" in c.lower() or "ref" in c.lower()), None)
        lr_col = next((c for c in cols if "lr" in c.lower()), None)
        mos_col = next((c for c in cols if "mos" in c.lower()), None)
        scale_col = next((c for c in cols if "scale" in c.lower()), None)
        src_col = next((c for c in cols if "source" in c.lower() or "dataset" in c.lower()), None)

        # Infer HR source prefixes & exact grouping keys
        by_lr_scale = collections.defaultdict(list)
        by_hr = collections.defaultdict(list)
        src_counts = collections.Counter()
        scale_counts = collections.Counter()
        for r in rows:
            mos = float(r[mos_col])
            name = r.get("img_name") or r.get("image") or r.get("filename") or r.get(cols[0])
            # Extract hr_id and lr_id from columns or filename
            hr_id = r[hr_col] if hr_col else name.split("_")[0]
            lr_id = r[lr_col] if lr_col else "_".join(name.split("_")[:-1])
            sc = r[scale_col] if scale_col else "unknown"
            scale_counts[sc] += 1
            if src_col:
                src_counts[r[src_col]] += 1
            else:
                # Inspect hr_id prefix
                src_counts[hr_id.split("/")[0].split("_")[0][:12]] += 1
            by_lr_scale[(lr_id, sc)].append((hr_id, lr_id, sc, mos, name))
            by_hr[hr_id].append((hr_id, lr_id, sc, mos, name))

        def count_pairs(groups, require_diff_lr=False):
            p_all, p_25, p_50 = 0, 0, 0
            hr_all, lr_all = set(), set()
            hr_25, lr_25 = set(), set()
            hr_50, lr_50 = set(), set()
            for g in groups.values():
                m = len(g)
                if m < 2:
                    continue
                for i in range(m):
                    for j in range(i + 1, m):
                        if require_diff_lr and (g[i][1] == g[j][1] and g[i][2] == g[j][2]):
                            continue
                        dm = abs(g[i][3] - g[j][3])
                        p_all += 1
                        hr_all.add(g[i][0]); lr_all.add(g[i][1]); lr_all.add(g[j][1])
                        if dm >= 0.25:
                            p_25 += 1
                            hr_25.add(g[i][0]); lr_25.add(g[i][1]); lr_25.add(g[j][1])
                        if dm >= 0.50:
                            p_50 += 1
                            hr_50.add(g[i][0]); lr_50.add(g[i][1]); lr_50.add(g[j][1])
            return {
                "pairs_all": p_all, "uniq_hr_all": len(hr_all), "uniq_lr_all": len(lr_all),
                "pairs_ge_0.25": p_25, "uniq_hr_ge_0.25": len(hr_25), "uniq_lr_ge_0.25": len(lr_25),
                "pairs_ge_0.50": p_50, "uniq_hr_ge_0.50": len(hr_50), "uniq_lr_ge_0.50": len(lr_50),
            }

        p4b_audit[fn] = {
            "columns": cols,
            "sample_row": rows[0] if rows else None,
            "n_images": len(rows),
            "uniq_hr_total": len(by_hr),
            "uniq_lr_scale_total": len(by_lr_scale),
            "scales": dict(scale_counts),
            "hr_source_distribution_top10": src_counts.most_common(10),
            "same_lr_same_scale": count_pairs(by_lr_scale, require_diff_lr=False),
            "same_hr_all": count_pairs(by_hr, require_diff_lr=False),
            "same_hr_diff_lr_or_scale": count_pairs(by_hr, require_diff_lr=True),
        }
        print(f"  P4-B DISRQAD {fn}: cols={cols}", flush=True)
        print(f"    same_lr_same_scale={p4b_audit[fn]['same_lr_same_scale']}", flush=True)
        print(f"    same_hr_diff_lr   ={p4b_audit[fn]['same_hr_diff_lr_or_scale']}", flush=True)

    return {"P4A_sealed_metadata_audit": p4a_audit, "P4B_disrqad_metadata_audit": p4b_audit}


def main():
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    data = p3u.load_p3_data()
    part1, table4, ckpt_p4a_pair = run_part1_pairwise(data, device)
    part2, ckpt_p4a_probe = run_part2_probes(data, device)
    ckpt_p4b = run_part3_p4b_fgrestore_checkpoints(device)
    part4 = run_part4_metadata_audits()

    summary = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "sealed_images_downloaded": 0,
        "sealed_predictions_run": 0,
        "part1_pairwise_3draw_direct_CIs": part1,
        "table4_raw_verification": table4,
        "part2_probes_3draw_direct_CIs_and_calibration": part2,
        "part4_metadata_only_audits": part4,
    }
    (OUT_DIR / "P3_SUPP_AUDIT_SUMMARY.json").write_text(json.dumps(summary, indent=2))

    ckpt_manifest = {
        "created_utc": summary["created_utc"],
        "sealed_images_touched": 0,
        "p4a_pairwise": ckpt_p4a_pair,
        "p4a_probes": ckpt_p4a_probe,
        "p4b_fgrestore": ckpt_p4b,
    }
    ckpt_manifest["manifest_sha256_excluding_self"] = p3u.canonical_sha(ckpt_manifest)
    (OUT_DIR / "P4_FROZEN_CHECKPOINT_MANIFEST.json").write_text(json.dumps(ckpt_manifest, indent=2))
    (OUT_DIR / "P3_SUPP_DONE.flag").write_text(summary["created_utc"] + "\n")
    print(f"\n=== P3 SUPPLEMENTARY AUDIT & CHECKPOINT FREEZE COMPLETE in {summary['elapsed_seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
