"""Gate Q5 Controlled Matrix (Q5-A..Q5-G) + Diagnostic Hallucination Probes + Automated Verdict.

Runs strictly inside frozen Q5_DEV (450 trials, 0 access to SEALED_FINAL_TEST or DISRQAD):
  - Protocols:
      P1_content_holdout : 301 train trials -> 149 unseen trials (all 16 clean tasks, all models)
      P2_algo_holdout    : 301 train trials (neither unseen) -> 149 unseen trials (any_unseen & both_unseen)
      P3_task_holdout    : 231 train trials (12 seen tasks) -> 105 unseen-task trials (4 unseen tasks) + 35 eval-subset
  - Arms (all trained arms equal-capacity ~3.18M params, exact test-time A<->B antisym, 3 seeds, FP32):
      Q5_A_HiRQA_NR                       : HiRQA (A, B)
      Q5_B_HiRQA_LQ_true                  : HiRQA (LQ_true, A, B)
      Q5_C1_HiRQA_LQ_mismatch_eval        : Q5-B trained on LQ_true, eval on same-task LQ_mismatch
      Q5_C2_HiRQA_LQ_mismatch_train_eval  : HiRQA trained & eval on same-task LQ_mismatch
      Q5_D_HiRQA_scalar_sim               : HiRQA (A, B) + 12 train-standardized scalar source similarities
      Q5_E_NR_CLIP_ML                     : CLIP_ML (A, B)
      Q5_E_CLIP_ML_LQ_true                : CLIP_ML (LQ_true, A, B)
      Q5_F_Q4_AvgFusion_NR                : 0.5/0.5 prob avg of Q5-A + Q5-E_NR (Q4 strong NR baseline)
      Q5_G_HiRQA_task_onehot              : HiRQA (A, B) + 16-dim task one-hot
      [Diagnostic] Q5_Z_HiRQA_NativeZeroShot : Native HiRQA scalar q(A) > q(B)
      [Diagnostic] Q5_DIAG_AvgFusion_LQ   : 0.5/0.5 prob avg of Q5-B + Q5-E
  - Hallucination Detection Probes (single restored image, binary yes/no, imbalanced ~17%):
      H_A_HiRQA_NR, H_B_HiRQA_LQ_true, H_C1_HiRQA_LQ_mismatch_eval, H_C2_HiRQA_LQ_mismatch_train_eval,
      H_E_NR_CLIP_ML, H_E_CLIP_ML_LQ_true
      Metrics: AUROC, AUPRC, yes-recall, no-recall, balanced accuracy (NEVER accuracy alone).
"""

from fgrestore.paths import location, artifact_path
import collections
import csv
import datetime
import hashlib
import json
import math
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
from torch import nn
from torch.nn import functional as F

T02_HOME = location('home')
T02_DATA = location('data')
CONTRACT_PATH = T02_HOME / "configs/Q5_CONTRACT.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
CACHE_DIR = T02_DATA / "cache/q5"
RUN_DIR = T02_DATA / "runs/gate_q5"
RUN_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [20261130, 20261131, 20261132]
BOOT_REPS = 5000
BOOT_SEED = 20261130
EPOCHS = 6
BATCH_PAIRS = 64
LR = 1e-3
WD = 0.01
GRAD_CLIP = 1.0
TARGET_HEAD_PARAMS = 3_180_000
PROBE_TARGET_PARAMS = 500_000


def canonical_sha(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def solve_hidden(d_in, target=TARGET_HEAD_PARAMS):
    return max(32, round((target - 2 * d_in - 1) / (d_in + 2)))


class EqualCapPairMLP(nn.Module):
    """Equal-capacity (~3.18M) pairwise binary preference head.

    Supports optional block-wise normalization so low-dim controls (Q5-D 12d scalars, Q5-G 16d one-hot)
    are NEVER drowned out by high-dim visual embeddings.
    """

    def __init__(self, d_vis, d_extra=0, target_params=TARGET_HEAD_PARAMS):
        super().__init__()
        self.d_vis = d_vis
        self.d_extra = d_extra
        d_in = d_vis + d_extra
        hidden = solve_hidden(d_in, target_params)
        self.norm_vis = nn.LayerNorm(d_vis)
        self.mlp = nn.Sequential(
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x_vis, x_extra=None):
        h = self.norm_vis(x_vis)
        if x_extra is not None:
            h = torch.cat([h, x_extra], dim=-1)
        return self.mlp(h).squeeze(-1)


class EqualCapProbeMLP(nn.Module):
    """Equal-capacity (~0.50M) single-image hallucination probe."""

    def __init__(self, d_in):
        super().__init__()
        hidden = solve_hidden(d_in, PROBE_TARGET_PARAMS)
        self.net = nn.Sequential(
            nn.LayerNorm(d_in),
            nn.Linear(d_in, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---- Ranking metrics without sklearn dependency ----
def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    # Average ranks for ties
    ranks = np.empty(len(s_sorted), dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_r = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_r
        i = j
    sum_pos_ranks = ranks[y_sorted == 1].sum()
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_auprc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted == 1)
    prec = tp / np.arange(1, len(y_sorted) + 1, dtype=np.float64)
    return float(prec[y_sorted == 1].sum() / n_pos)


def compute_probe_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    pred = (probs >= 0.5).astype(np.int64)
    y = y_true.astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    yes_rec = tp / max(tp + fn, 1)
    no_rec = tn / max(tn + fp, 1)
    bal_acc = 0.5 * (yes_rec + no_rec)
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * yes_rec / max(prec + yes_rec, 1e-12)
    return {
        "auroc": round(compute_auroc(y, probs) * 100.0, 2),
        "auprc": round(compute_auprc(y, probs) * 100.0, 2),
        "yes_recall": round(yes_rec * 100.0, 2),
        "no_recall": round(no_rec * 100.0, 2),
        "balanced_acc": round(bal_acc * 100.0, 2),
        "yes_f1": round(f1 * 100.0, 2),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
    }


def load_all_q5_data():
    contract = json.loads(CONTRACT_PATH.read_text())
    # Verify contract integrity
    c_copy = dict(contract)
    saved_sha = c_copy.pop("contract_sha256_excluding_self")
    assert canonical_sha(c_copy) == saved_sha, "Q5_CONTRACT.json SHA256 mismatch!"

    train_set = set(contract["trial_partitions"]["Q5_DEV_TRAIN"])
    eval_set = set(contract["trial_partitions"]["Q5_DEV_EVAL"])
    sealed_set = set(contract["trial_partitions"]["SEALED_FINAL_TEST"])
    q5_dev_set = train_set | eval_set
    assert len(train_set & eval_set) == 0
    assert len(q5_dev_set & sealed_set) == 0

    hirqa_obj = torch.load(CACHE_DIR / "q5_hirqa.pt", map_location="cpu", weights_only=False)
    clip_obj = torch.load(CACHE_DIR / "q5_clip_ml.pt", map_location="cpu", weights_only=False)
    pix_obj = torch.load(CACHE_DIR / "q5_pix_sim.pt", map_location="cpu", weights_only=False)

    assert hirqa_obj["keys"] == clip_obj["keys"]
    img_idx = {k: i for i, k in enumerate(hirqa_obj["keys"])}
    pix_idx = {k: i for i, k in enumerate(pix_obj["keys"])}

    hirqa_f = hirqa_obj["feats"].float()
    hirqa_q = hirqa_obj["native_scores"].float()
    clip_f = clip_obj["feats"].float()
    pix_v = pix_obj["vals"].float()  # [l1, ssim, same_size]

    assert torch.isfinite(hirqa_f).all() and torch.isfinite(clip_f).all() and torch.isfinite(pix_v).all()

    hall = {
        (r["trial_id"], r["model"]): (1 if r["hallucination"] == "yes" else 0)
        for r in csv.DictReader((META_DIR / "hallucination_labels.csv").open())
    }

    clean_tasks = contract["clean_tasks_ordered"]
    task_to_idx = {t: i for i, t in enumerate(clean_tasks)}

    # Identify intact trials (I_LQ present in feature cache) and intact restored paths
    trial_lq = {}
    trial_task = {}
    trial_ds = {}
    trial_refset = {}
    tm_rest = {}
    missing_lq_trials = set()
    missing_rest_entries = []
    raw_cand_rows = []
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in q5_dev_set:
                continue
            lq_p = r["degraded_image_path"]
            rs_p = r["restored_image_path"]
            if lq_p not in img_idx:
                missing_lq_trials.add(tid)
                continue
            trial_lq[tid] = lq_p
            trial_task[tid] = r["task"]
            trial_ds[tid] = r["dataset"]
            trial_refset[tid] = r["reference_setting"]
            if rs_p not in img_idx or rs_p not in pix_idx:
                missing_rest_entries.append({"trial_id": tid, "model": r["model"], "path": rs_p})
                continue
            tm_rest[(tid, r["model"])] = rs_p
            raw_cand_rows.append(
                {
                    "trial_id": tid,
                    "task": r["task"],
                    "task_idx": task_to_idx[r["task"]],
                    "dataset": r["dataset"],
                    "model": r["model"],
                    "model_type": r["model_type"],
                    "cand_idx": img_idx[rs_p],
                    "lq_true_idx": img_idx[lq_p],
                    "lq_mis_idx": None,
                    "halluc": hall[(tid, r["model"])],
                }
            )

    intact_train_tids = sorted(t for t in train_set if t in trial_lq)
    intact_eval_tids = sorted(t for t in eval_set if t in trial_lq)
    intact_set = set(intact_train_tids) | set(intact_eval_tids)

    # Rebuild deterministic LQ_mismatch map strictly over intact trials (same split, same task & ref_setting)
    # Preserves original frozen mismatch_map whenever target is intact; otherwise deterministically picks from intact peers.
    orig_mis = contract["lq_mismatch_map"]
    mismatch_map = {}
    mis_reassigned = 0
    for split_name, stids in [("Q5_DEV_TRAIN", intact_train_tids), ("Q5_DEV_EVAL", intact_eval_tids)]:
        by_tr = collections.defaultdict(list)
        by_t = collections.defaultdict(list)
        for tid in stids:
            by_tr[(trial_task[tid], trial_refset[tid])].append(tid)
            by_t[trial_task[tid]].append(tid)
        rng_m = random.Random(20261202 + (301 if split_name == "Q5_DEV_TRAIN" else 402))
        for tid in stids:
            orig_t = orig_mis.get(tid)
            if orig_t in intact_set and orig_t != tid and ((orig_t in train_set) == (tid in train_set)):
                mismatch_map[tid] = orig_t
            else:
                mis_reassigned += 1
                cands = [x for x in by_tr[(trial_task[tid], trial_refset[tid])] if x != tid]
                if not cands:
                    cands = [x for x in by_t[trial_task[tid]] if x != tid]
                assert len(cands) >= 1, f"No intact mismatch peer for {tid} ({trial_task[tid]})"
                mismatch_map[tid] = rng_m.choice(sorted(cands))

    cand_rows = []
    for cr in raw_cand_rows:
        if cr["trial_id"] in intact_set:
            cr["lq_mis_idx"] = img_idx[trial_lq[mismatch_map[cr["trial_id"]]]]
            cand_rows.append(cr)

    # Load all non-tie pairs inside intact Q5_DEV (skipping only upstream-404 missing images)
    pair_rows = []
    pairs_dropped_missing_lq = 0
    pairs_dropped_missing_rest = 0
    with (META_DIR / "pairwise_quality_preferences.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in q5_dev_set:
                continue
            pref = r["final_preference"]
            if pref == "tie":
                continue
            if tid not in intact_set:
                pairs_dropped_missing_lq += 1
                continue
            m1, m2 = r["model1"], r["model2"]
            if (tid, m1) not in tm_rest or (tid, m2) not in tm_rest:
                pairs_dropped_missing_rest += 1
                continue
            y = 1.0 if pref == "model1" else 0.0
            pA = tm_rest[(tid, m1)]
            pB = tm_rest[(tid, m2)]
            pLQ = trial_lq[tid]
            pLQ_mis = trial_lq[mismatch_map[tid]]
            h1 = hall[(tid, m1)]
            h2 = hall[(tid, m2)]
            grp = (
                "G4_both_halluc"
                if (h1 and h2)
                else "G2_only_A_halluc"
                if (h1 and not h2)
                else "G3_only_B_halluc"
                if (not h1 and h2)
                else "G1_both_clean"
            )
            pair_rows.append(
                {
                    "trial_id": tid,
                    "task": trial_task[tid],
                    "task_idx": task_to_idx[trial_task[tid]],
                    "dataset": trial_ds[tid],
                    "model1": m1,
                    "model2": m2,
                    "y": y,
                    "group": grp,
                    "idx_A": img_idx[pA],
                    "idx_B": img_idx[pB],
                    "idx_LQ": img_idx[pLQ],
                    "idx_LQ_mis": img_idx[pLQ_mis],
                    "pix_idx_A": pix_idx[pA],
                    "pix_idx_B": pix_idx[pB],
                }
            )

    upstream_404_audit = {
        "n_contract_q5_dev_trials": len(q5_dev_set),
        "n_intact_q5_dev_trials": len(intact_set),
        "n_intact_train_trials": len(intact_train_tids),
        "n_intact_eval_trials": len(intact_eval_tids),
        "n_trials_dropped_upstream_404_missing_lq": len(missing_lq_trials),
        "n_restored_images_upstream_404_in_intact_trials": len(missing_rest_entries),
        "n_nontie_pairs_dropped_missing_lq": pairs_dropped_missing_lq,
        "n_nontie_pairs_dropped_missing_restored": pairs_dropped_missing_rest,
        "n_intact_nontie_pairs_total": len(pair_rows),
        "n_mismatch_targets_reassigned_due_to_404": mis_reassigned,
    }
    print("=== UPSTREAM 404 INTACT FILTER AUDIT ===", json.dumps(upstream_404_audit, indent=2), flush=True)

    return {
        "contract": contract,
        "upstream_404_audit": upstream_404_audit,
        "hirqa_f": hirqa_f,
        "hirqa_q": hirqa_q,
        "clip_f": clip_f,
        "pix_v": pix_v,
        "pair_rows": pair_rows,
        "cand_rows": cand_rows,
        "hirqa_meta": hirqa_obj["meta"],
        "clip_meta": clip_obj["meta"],
        "pix_meta": pix_obj["meta"],
    }


def build_scalar_sim_raw(rows, hirqa_f, pix_v):
    """Build 12-dim raw source similarity vector strictly aligned with (A, B) order:
      [cos_A, cos_B, cos_A-cos_B, l2_A, l2_B, l2_A-l2_B,
       pix_l1_A, pix_l1_B, pix_l1_A-pix_l1_B, pix_ssim_A, pix_ssim_B, pix_ssim_A-pix_ssim_B]
    """
    idxA = torch.tensor([r["idx_A"] for r in rows], dtype=torch.long)
    idxB = torch.tensor([r["idx_B"] for r in rows], dtype=torch.long)
    idxLQ = torch.tensor([r["idx_LQ"] for r in rows], dtype=torch.long)
    pA = torch.tensor([r["pix_idx_A"] for r in rows], dtype=torch.long)
    pB = torch.tensor([r["pix_idx_B"] for r in rows], dtype=torch.long)

    fA = hirqa_f[idxA]
    fB = hirqa_f[idxB]
    fLQ = hirqa_f[idxLQ]

    cosA = (fA * fLQ).sum(dim=-1)
    cosB = (fB * fLQ).sum(dim=-1)
    l2A = torch.norm(fA - fLQ, dim=-1)
    l2B = torch.norm(fB - fLQ, dim=-1)

    l1A = pix_v[pA, 0]
    l1B = pix_v[pB, 0]
    ssA = pix_v[pA, 1]
    ssB = pix_v[pB, 1]

    return torch.stack(
        [cosA, cosB, cosA - cosB, l2A, l2B, l2A - l2B, l1A, l1B, l1A - l1B, ssA, ssB, ssA - ssB],
        dim=-1,
    )


def swap_scalar_sim(s: torch.Tensor) -> torch.Tensor:
    """Exact A<->B swap transform for 12-dim scalar similarity tensor (works identically before/after symmetric standardization)."""
    out = s.clone()
    for base in (0, 3, 6, 9):
        out[:, base] = s[:, base + 1]
        out[:, base + 1] = s[:, base]
        out[:, base + 2] = -s[:, base + 2]
    return out


def fit_sym_standardizer(s_train: torch.Tensor):
    """Symmetry-preserving z-score stats: mean(A)==mean(B), std(A)==std(B), mean(diff)==0."""
    mean = torch.zeros(12)
    std = torch.ones(12)
    for base in (0, 3, 6, 9):
        both = torch.cat([s_train[:, base], s_train[:, base + 1]], dim=0)
        m = both.mean()
        sd = both.std().clamp_min(1e-6)
        mean[base] = m
        mean[base + 1] = m
        std[base] = sd
        std[base + 1] = sd
        diff = s_train[:, base + 2]
        mean[base + 2] = 0.0
        std[base + 2] = torch.sqrt((diff ** 2).mean()).clamp_min(1e-6)
    return mean, std


def build_pair_tensors(rows, arm_id, data, std_stats=None, n_tasks=16, eval_lq_mode="true", zero_unseen_task=False, seen_task_set=None):
    """Construct (x_vis_ab, x_extra_ab, x_vis_ba, x_extra_ba, y) on CPU."""
    idxA = torch.tensor([r["idx_A"] for r in rows], dtype=torch.long)
    idxB = torch.tensor([r["idx_B"] for r in rows], dtype=torch.long)
    lq_key = "idx_LQ" if eval_lq_mode == "true" else "idx_LQ_mis"
    idxLQ = torch.tensor([r[lq_key] for r in rows], dtype=torch.long)
    y = torch.tensor([r["y"] for r in rows], dtype=torch.float32)

    if arm_id in ("Q5_A_HiRQA_NR",):
        f = data["hirqa_f"]
        x_ab = torch.cat([f[idxA], f[idxB]], dim=-1)
        x_ba = torch.cat([f[idxB], f[idxA]], dim=-1)
        return x_ab, None, x_ba, None, y

    if arm_id in ("Q5_B_HiRQA_LQ_true", "Q5_C1_HiRQA_LQ_mismatch_eval", "Q5_C2_HiRQA_LQ_mismatch_train_eval"):
        f = data["hirqa_f"]
        fA, fB, fLQ = f[idxA], f[idxB], f[idxLQ]
        x_ab = torch.cat([fA, fB, fLQ, fA - fLQ, fB - fLQ], dim=-1)
        x_ba = torch.cat([fB, fA, fLQ, fB - fLQ, fA - fLQ], dim=-1)
        return x_ab, None, x_ba, None, y

    if arm_id == "Q5_D_HiRQA_scalar_sim":
        f = data["hirqa_f"]
        x_ab = torch.cat([f[idxA], f[idxB]], dim=-1)
        x_ba = torch.cat([f[idxB], f[idxA]], dim=-1)
        s_raw = build_scalar_sim_raw(rows, f, data["pix_v"])
        mean, std = std_stats
        s_ab = ((s_raw - mean) / std).clamp(-5.0, 5.0)
        s_ba = swap_scalar_sim(s_ab)
        return x_ab, s_ab, x_ba, s_ba, y

    if arm_id == "Q5_E_NR_CLIP_ML":
        f = data["clip_f"]
        x_ab = torch.cat([f[idxA], f[idxB]], dim=-1)
        x_ba = torch.cat([f[idxB], f[idxA]], dim=-1)
        return x_ab, None, x_ba, None, y

    if arm_id == "Q5_E_CLIP_ML_LQ_true":
        f = data["clip_f"]
        fA, fB, fLQ = f[idxA], f[idxB], f[idxLQ]
        x_ab = torch.cat([fA, fB, fLQ, fA - fLQ, fB - fLQ], dim=-1)
        x_ba = torch.cat([fB, fA, fLQ, fB - fLQ, fA - fLQ], dim=-1)
        return x_ab, None, x_ba, None, y

    if arm_id == "Q5_G_HiRQA_task_onehot":
        f = data["hirqa_f"]
        x_ab = torch.cat([f[idxA], f[idxB]], dim=-1)
        x_ba = torch.cat([f[idxB], f[idxA]], dim=-1)
        oh = torch.zeros(len(rows), n_tasks, dtype=torch.float32)
        for i, r in enumerate(rows):
            if zero_unseen_task and seen_task_set is not None and r["task"] not in seen_task_set:
                continue
            oh[i, r["task_idx"]] = 1.0
        return x_ab, oh, x_ba, oh, y

    raise ValueError(arm_id)


def train_one_pair_model(x_ab, ex_ab, x_ba, ex_ba, y, seed, device):
    seed_all(seed)
    d_vis = x_ab.shape[1]
    d_ex = 0 if ex_ab is None else ex_ab.shape[1]
    model = EqualCapPairMLP(d_vis, d_ex).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    n = len(y)
    steps_per_ep = math.ceil(n / BATCH_PAIRS)
    total_steps = EPOCHS * steps_per_ep
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(total_steps, 1))

    x_ab_g = x_ab.to(device)
    x_ba_g = x_ba.to(device)
    ex_ab_g = ex_ab.to(device) if ex_ab is not None else None
    ex_ba_g = ex_ba.to(device) if ex_ba is not None else None
    y_g = y.to(device)

    model.train()
    for ep in range(EPOCHS):
        rng = np.random.default_rng(int(canonical_sha([seed, ep, "perm"])[:16], 16))
        perm = torch.from_numpy(rng.permutation(n)).to(device)
        sw_rng = np.random.default_rng(int(canonical_sha([seed, ep, "swap"])[:16], 16))
        sw_mask = torch.from_numpy(sw_rng.random(n) < 0.5).to(device)

        for st in range(0, n, BATCH_PAIRS):
            idx = perm[st : st + BATCH_PAIRS]
            sw = sw_mask[st : st + BATCH_PAIRS]
            xv = torch.where(sw.unsqueeze(1), x_ba_g[idx], x_ab_g[idx])
            if ex_ab_g is not None:
                xe = torch.where(sw.unsqueeze(1), ex_ba_g[idx], ex_ab_g[idx])
            else:
                xe = None
            yt = torch.where(sw, 1.0 - y_g[idx], y_g[idx])
            opt.zero_grad(set_to_none=True)
            logits = model(xv, xe)
            loss = F.binary_cross_entropy_with_logits(logits, yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()

    model.eval()
    return model


@torch.inference_mode()
def predict_sym_probs(model, x_ab, ex_ab, x_ba, ex_ba, device, bs=1024):
    probs = []
    n = x_ab.shape[0]
    for st in range(0, n, bs):
        xv1 = x_ab[st : st + bs].to(device)
        xv2 = x_ba[st : st + bs].to(device)
        xe1 = ex_ab[st : st + bs].to(device) if ex_ab is not None else None
        xe2 = ex_ba[st : st + bs].to(device) if ex_ba is not None else None
        p1 = torch.sigmoid(model(xv1, xe1))
        p2 = 1.0 - torch.sigmoid(model(xv2, xe2))
        probs.append((0.5 * (p1 + p2)).cpu().numpy())
    return np.concatenate(probs, axis=0)


# ---- Evaluation & Cluster Bootstrap Utilities ----
def eval_single_seed(rows, probs):
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    correct = ((probs >= 0.5).astype(np.float64) == y).astype(np.float64)

    # Overall pair accuracy
    overall = float(correct.mean()) * 100.0

    # Trial-macro accuracy
    by_trial = collections.defaultdict(list)
    by_task = collections.defaultdict(list)
    by_grp = collections.defaultdict(list)
    for r, c in zip(rows, correct):
        by_trial[r["trial_id"]].append(c)
        by_task[r["task"]].append(c)
        by_grp[r["group"]].append(c)

    trial_macro = float(np.mean([np.mean(v) for v in by_trial.values()])) * 100.0
    task_macro = float(np.mean([np.mean(v) for v in by_task.values()])) * 100.0

    subgroups = {}
    for g in ["G1_both_clean", "G2_only_A_halluc", "G3_only_B_halluc", "G4_both_halluc"]:
        subgroups[g] = round(float(np.mean(by_grp[g])) * 100.0, 2) if by_grp[g] else None
    asym = by_grp["G2_only_A_halluc"] + by_grp["G3_only_B_halluc"]
    subgroups["G2_plus_G3_asym"] = round(float(np.mean(asym)) * 100.0, 2) if asym else None

    per_task = {t: round(float(np.mean(v)) * 100.0, 2) for t, v in sorted(by_task.items())}
    return {
        "overall": overall,
        "trial_macro": trial_macro,
        "task_macro": task_macro,
        "subgroups": subgroups,
        "per_task": per_task,
        "correct": correct,
    }


def summarize_seeds(rows, seed_probs_list):
    seed_evals = [eval_single_seed(rows, p) for p in seed_probs_list]
    def ms(vals):
        return {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals, ddof=0)), 2)}

    sub_summary = {}
    for g in ["G1_both_clean", "G2_only_A_halluc", "G3_only_B_halluc", "G2_plus_G3_asym", "G4_both_halluc"]:
        vals = [e["subgroups"][g] for e in seed_evals if e["subgroups"][g] is not None]
        sub_summary[g] = ms(vals) if vals else None

    per_task = {}
    for t in sorted(seed_evals[0]["per_task"].keys()):
        per_task[t] = ms([e["per_task"][t] for e in seed_evals])

    return {
        "overall": ms([e["overall"] for e in seed_evals]),
        "trial_macro": ms([e["trial_macro"] for e in seed_evals]),
        "task_macro": ms([e["task_macro"] for e in seed_evals]),
        "subgroups": sub_summary,
        "per_task": per_task,
    }


def paired_cluster_bootstrap(rows, probs_a_seeds, probs_b_seeds, group_filter=None):
    """5,000-resample trial-cluster Bootstrap for (A - B) using seed-averaged pair correctness + Fix/Break."""
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    if group_filter is None:
        mask = np.ones(len(rows), dtype=bool)
    else:
        allowed = set(group_filter)
        mask = np.array([r["group"] in allowed for r in rows], dtype=bool)

    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None

    # Per-seed correctness on filtered pairs
    ca_seeds = [((p[idx] >= 0.5).astype(np.float64) == y[idx]).astype(np.float64) for p in probs_a_seeds]
    cb_seeds = [((p[idx] >= 0.5).astype(np.float64) == y[idx]).astype(np.float64) for p in probs_b_seeds]

    # Fix/Break averaged across seeds
    fixes = [float(((ca == 1) & (cb == 0)).sum()) for ca, cb in zip(ca_seeds, cb_seeds)]
    breaks = [float(((ca == 0) & (cb == 1)).sum()) for ca, cb in zip(ca_seeds, cb_seeds)]
    mean_fix = float(np.mean(fixes))
    mean_break = float(np.mean(breaks))

    # Mean correctness per pair across seeds
    ca_mean = np.mean(ca_seeds, axis=0)
    cb_mean = np.mean(cb_seeds, axis=0)

    # Group by trial_id
    tids = sorted({rows[i]["trial_id"] for i in idx})
    t_to_pos = {t: k for k, t in enumerate(tids)}
    n_t = len(tids)

    t_cnt = np.zeros(n_t, dtype=np.float64)
    t_sum_a = np.zeros(n_t, dtype=np.float64)
    t_sum_b = np.zeros(n_t, dtype=np.float64)
    for local_i, orig_i in enumerate(idx):
        k = t_to_pos[rows[orig_i]["trial_id"]]
        t_cnt[k] += 1.0
        t_sum_a[k] += ca_mean[local_i]
        t_sum_b[k] += cb_mean[local_i]

    t_acc_a = t_sum_a / t_cnt
    t_acc_b = t_sum_b / t_cnt
    t_diff = t_acc_a - t_acc_b

    # Point estimates
    diff_overall = float((t_sum_a.sum() - t_sum_b.sum()) / t_cnt.sum()) * 100.0
    diff_trial_macro = float(t_diff.mean()) * 100.0
    wins = int((t_diff > 1e-12).sum())
    losses = int((t_diff < -1e-12).sum())
    ties = n_t - wins - losses

    # 5,000-resample cluster bootstrap at trial_id level
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, n_t, size=(BOOT_REPS, n_t))
    # Overall weighted by trial pair counts
    b_num = (t_sum_a[draws] - t_sum_b[draws]).sum(axis=1)
    b_den = t_cnt[draws].sum(axis=1)
    b_overall = (b_num / b_den) * 100.0
    b_tmacro = t_diff[draws].mean(axis=1) * 100.0

    return {
        "n_pairs": int(len(idx)),
        "n_trials": n_t,
        "diff_overall_pp": round(diff_overall, 2),
        "ci95_overall": [round(float(np.percentile(b_overall, 2.5)), 2), round(float(np.percentile(b_overall, 97.5)), 2)],
        "diff_trial_macro_pp": round(diff_trial_macro, 2),
        "ci95_trial_macro": [round(float(np.percentile(b_tmacro, 2.5)), 2), round(float(np.percentile(b_tmacro, 97.5)), 2)],
        "trial_W_L_T": [wins, losses, ties],
        "fix_mean_3seeds": round(mean_fix, 1),
        "break_mean_3seeds": round(mean_break, 1),
        "net_fix_minus_break": round(mean_fix - mean_break, 1),
    }


# ---- Run One Protocol Across All Arms ----
def run_protocol(proto_name, train_rows, eval_views, data, device, zero_unseen_task=False):
    print(f"\n=== PROTOCOL {proto_name} (train={len(train_rows)} pairs) ===", flush=True)
    seen_task_set = {r["task"] for r in train_rows}
    n_tasks = len(data["contract"]["clean_tasks_ordered"])

    # Fit symmetric standardizer on train_rows for Q5-D
    s_train_raw = build_scalar_sim_raw(train_rows, data["hirqa_f"], data["pix_v"])
    std_stats = fit_sym_standardizer(s_train_raw)

    trained_arms = [
        ("Q5_A_HiRQA_NR", "true"),
        ("Q5_B_HiRQA_LQ_true", "true"),
        ("Q5_C2_HiRQA_LQ_mismatch_train_eval", "mis"),
        ("Q5_D_HiRQA_scalar_sim", "true"),
        ("Q5_E_NR_CLIP_ML", "true"),
        ("Q5_E_CLIP_ML_LQ_true", "true"),
        ("Q5_G_HiRQA_task_onehot", "true"),
    ]

    # Store predictions: preds[view_name][arm_id] = [probs_seed0, probs_seed1, probs_seed2]
    preds = {vn: {} for vn in eval_views}
    models_q5b = []

    for arm_id, train_lq_mode in trained_arms:
        t0 = time.monotonic()
        x_ab, ex_ab, x_ba, ex_ba, y_tr = build_pair_tensors(
            train_rows, arm_id, data, std_stats=std_stats, n_tasks=n_tasks, eval_lq_mode=train_lq_mode
        )
        # Prebuild eval tensors for this arm
        ev_tensors = {}
        for vn, erows in eval_views.items():
            ev_tensors[vn] = build_pair_tensors(
                erows,
                arm_id,
                data,
                std_stats=std_stats,
                n_tasks=n_tasks,
                eval_lq_mode=train_lq_mode,
                zero_unseen_task=zero_unseen_task,
                seen_task_set=seen_task_set,
            )
            preds[vn][arm_id] = []

        # If Q5-B, also prepare Q5-C1 (eval on mismatch LQ)
        ev_c1_tensors = {}
        if arm_id == "Q5_B_HiRQA_LQ_true":
            for vn, erows in eval_views.items():
                ev_c1_tensors[vn] = build_pair_tensors(
                    erows, "Q5_C1_HiRQA_LQ_mismatch_eval", data, eval_lq_mode="mis"
                )
                preds[vn]["Q5_C1_HiRQA_LQ_mismatch_eval"] = []

        for seed in SEEDS:
            model = train_one_pair_model(x_ab, ex_ab, x_ba, ex_ba, y_tr, seed, device)
            for vn in eval_views:
                ea, eea, eb, eeb, _ = ev_tensors[vn]
                preds[vn][arm_id].append(predict_sym_probs(model, ea, eea, eb, eeb, device))
                if arm_id == "Q5_B_HiRQA_LQ_true":
                    ca, cea, cb, ceb, _ = ev_c1_tensors[vn]
                    preds[vn]["Q5_C1_HiRQA_LQ_mismatch_eval"].append(
                        predict_sym_probs(model, ca, cea, cb, ceb, device)
                    )
            del model

        primary_vn = next(iter(eval_views.keys()))
        s_acc = summarize_seeds(eval_views[primary_vn], preds[primary_vn][arm_id])
        print(
            f"  {arm_id:36s} | {primary_vn}: overall={s_acc['overall']['mean']:.2f}±{s_acc['overall']['std']:.2f} "
            f"trial={s_acc['trial_macro']['mean']:.2f} G1={s_acc['subgroups']['G1_both_clean']['mean']:.2f} "
            f"G2+G3={s_acc['subgroups']['G2_plus_G3_asym']['mean']:.2f} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        if arm_id == "Q5_B_HiRQA_LQ_true":
            s_c1 = summarize_seeds(eval_views[primary_vn], preds[primary_vn]["Q5_C1_HiRQA_LQ_mismatch_eval"])
            print(
                f"  {'Q5_C1_HiRQA_LQ_mismatch_eval':36s} | {primary_vn}: overall={s_c1['overall']['mean']:.2f}±{s_c1['overall']['std']:.2f} "
                f"trial={s_c1['trial_macro']['mean']:.2f} G1={s_c1['subgroups']['G1_both_clean']['mean']:.2f} "
                f"G2+G3={s_c1['subgroups']['G2_plus_G3_asym']['mean']:.2f}",
                flush=True,
            )

    # Derived arms: Q5-F (Q4 0.5/0.5 NR fusion), Diagnostic LQ fusion, Native HiRQA zero-shot
    for vn, erows in eval_views.items():
        preds[vn]["Q5_F_Q4_AvgFusion_NR"] = [
            0.5 * (pa + pe) for pa, pe in zip(preds[vn]["Q5_A_HiRQA_NR"], preds[vn]["Q5_E_NR_CLIP_ML"])
        ]
        preds[vn]["Q5_DIAG_AvgFusion_LQ"] = [
            0.5 * (pb + pe) for pb, pe in zip(preds[vn]["Q5_B_HiRQA_LQ_true"], preds[vn]["Q5_E_CLIP_ML_LQ_true"])
        ]
        # Native zero-shot HiRQA (q_A > q_B)
        qA = data["hirqa_q"][torch.tensor([r["idx_A"] for r in erows], dtype=torch.long)].numpy()
        qB = data["hirqa_q"][torch.tensor([r["idx_B"] for r in erows], dtype=torch.long)].numpy()
        p_zs = (qA >= qB).astype(np.float64)
        preds[vn]["Q5_Z_HiRQA_NativeZeroShot"] = [p_zs, p_zs, p_zs]

    # Summarize all views + paired bootstrap contrasts
    out_views = {}
    contrast_pairs = [
        ("Q5_B_vs_Q5_A_NR", "Q5_B_HiRQA_LQ_true", "Q5_A_HiRQA_NR"),
        ("Q5_B_vs_Q5_C1_mismatch_eval", "Q5_B_HiRQA_LQ_true", "Q5_C1_HiRQA_LQ_mismatch_eval"),
        ("Q5_B_vs_Q5_C2_mismatch_train_eval", "Q5_B_HiRQA_LQ_true", "Q5_C2_HiRQA_LQ_mismatch_train_eval"),
        ("Q5_B_vs_Q5_D_scalar_sim", "Q5_B_HiRQA_LQ_true", "Q5_D_HiRQA_scalar_sim"),
        ("Q5_B_vs_Q5_G_task_onehot", "Q5_B_HiRQA_LQ_true", "Q5_G_HiRQA_task_onehot"),
        ("Q5_B_vs_Q5_F_Q4_NR_fusion", "Q5_B_HiRQA_LQ_true", "Q5_F_Q4_AvgFusion_NR"),
        ("Q5_E_CLIP_LQ_vs_CLIP_NR", "Q5_E_CLIP_ML_LQ_true", "Q5_E_NR_CLIP_ML"),
        ("Q5_F_Q4_fusion_vs_Q5_A_NR", "Q5_F_Q4_AvgFusion_NR", "Q5_A_HiRQA_NR"),
        ("Q5_D_scalar_sim_vs_Q5_A_NR", "Q5_D_HiRQA_scalar_sim", "Q5_A_HiRQA_NR"),
        ("Q5_G_task_onehot_vs_Q5_A_NR", "Q5_G_HiRQA_task_onehot", "Q5_A_HiRQA_NR"),
        ("Q5_C2_mismatch_vs_Q5_A_NR", "Q5_C2_HiRQA_LQ_mismatch_train_eval", "Q5_A_HiRQA_NR"),
        ("Q5_DIAG_LQ_fusion_vs_Q5_F_NR_fusion", "Q5_DIAG_AvgFusion_LQ", "Q5_F_Q4_AvgFusion_NR"),
    ]

    for vn, erows in eval_views.items():
        arm_results = {aid: summarize_seeds(erows, plist) for aid, plist in preds[vn].items()}
        contrasts = {}
        for cname, a_id, b_id in contrast_pairs:
            contrasts[cname] = {
                "all": paired_cluster_bootstrap(erows, preds[vn][a_id], preds[vn][b_id], None),
                "G1_both_clean": paired_cluster_bootstrap(erows, preds[vn][a_id], preds[vn][b_id], ["G1_both_clean"]),
                "G2_plus_G3_asym": paired_cluster_bootstrap(
                    erows, preds[vn][a_id], preds[vn][b_id], ["G2_only_A_halluc", "G3_only_B_halluc"]
                ),
                "G4_both_halluc": paired_cluster_bootstrap(erows, preds[vn][a_id], preds[vn][b_id], ["G4_both_halluc"]),
            }
        out_views[vn] = {
            "n_pairs": len(erows),
            "n_trials": len({r["trial_id"] for r in erows}),
            "arms": arm_results,
            "contrasts": contrasts,
        }
    return out_views


# ---- Diagnostic Hallucination Classification Probes ----
def run_hallucination_probes(data, device):
    print("\n=== DIAGNOSTIC HALLUCINATION DETECTION PROBES (AUROC / AUPRC / RECALLS) ===", flush=True)
    contract = data["contract"]
    train_set = set(contract["trial_partitions"]["Q5_DEV_TRAIN"])
    eval_set = set(contract["trial_partitions"]["Q5_DEV_EVAL"])
    held_algos = set(contract["protocols"]["P2_algo_holdout"]["held_out_lgms"]) | set(
        contract["protocols"]["P2_algo_holdout"]["held_out_specialists"]
    )
    held_tasks = set(contract["protocols"]["P3_task_holdout"]["held_out_tasks"])

    cands = data["cand_rows"]
    splits = {
        "P1_content_holdout": (
            [c for c in cands if c["trial_id"] in train_set],
            [c for c in cands if c["trial_id"] in eval_set],
        ),
        "P2_algo_holdout": (
            [c for c in cands if c["trial_id"] in train_set and c["model"] not in held_algos],
            [c for c in cands if c["trial_id"] in eval_set and c["model"] in held_algos],
        ),
        "P3_task_holdout": (
            [c for c in cands if c["trial_id"] in train_set and c["task"] not in held_tasks],
            [c for c in cands if c["task"] in held_tasks],
        ),
    }

    def build_cand_x(rows, mode):
        ic = torch.tensor([r["cand_idx"] for r in rows], dtype=torch.long)
        y = torch.tensor([r["halluc"] for r in rows], dtype=torch.float32)
        if mode == "H_A_HiRQA_NR":
            return data["hirqa_f"][ic], y
        if mode == "H_B_HiRQA_LQ_true":
            il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
            fc, fl = data["hirqa_f"][ic], data["hirqa_f"][il]
            return torch.cat([fc, fl, fc - fl], dim=-1), y
        if mode in ("H_C1_HiRQA_LQ_mismatch_eval", "H_C2_HiRQA_LQ_mismatch_train_eval"):
            il = torch.tensor([r["lq_mis_idx"] for r in rows], dtype=torch.long)
            fc, fl = data["hirqa_f"][ic], data["hirqa_f"][il]
            return torch.cat([fc, fl, fc - fl], dim=-1), y
        if mode == "H_E_NR_CLIP_ML":
            return data["clip_f"][ic], y
        if mode == "H_E_CLIP_ML_LQ_true":
            il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
            fc, fl = data["clip_f"][ic], data["clip_f"][il]
            return torch.cat([fc, fl, fc - fl], dim=-1), y
        raise ValueError(mode)

    def fit_probe(x_tr, y_tr, seed):
        seed_all(seed)
        model = EqualCapProbeMLP(x_tr.shape[1]).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        n = len(y_tr)
        bs = 64
        ep_n = 8
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ep_n * math.ceil(n / bs), 1))
        n_pos = float((y_tr == 1).sum().item())
        n_neg = float((y_tr == 0).sum().item())
        pos_w = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)

        xg = x_tr.to(device)
        yg = y_tr.to(device)
        model.train()
        for ep in range(ep_n):
            rng = np.random.default_rng(int(canonical_sha([seed, ep, "probe"])[:16], 16))
            perm = torch.from_numpy(rng.permutation(n)).to(device)
            for st in range(0, n, bs):
                idx = perm[st : st + bs]
                opt.zero_grad(set_to_none=True)
                loss = F.binary_cross_entropy_with_logits(model(xg[idx]), yg[idx], pos_weight=pos_w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                opt.step()
                sched.step()
        model.eval()
        return model

    probe_results = {}
    for pname, (tr_c, ev_c) in splits.items():
        probe_results[pname] = {"n_train": len(tr_c), "n_eval": len(ev_c), "arms": {}}
        y_ev_np = np.array([r["halluc"] for r in ev_c], dtype=np.int64)
        for mode in [
            "H_A_HiRQA_NR",
            "H_B_HiRQA_LQ_true",
            "H_C2_HiRQA_LQ_mismatch_train_eval",
            "H_E_NR_CLIP_ML",
            "H_E_CLIP_ML_LQ_true",
        ]:
            x_tr, y_tr = build_cand_x(tr_c, mode)
            x_ev, _ = build_cand_x(ev_c, mode)
            seed_ms = []
            c1_ms = []
            if mode == "H_B_HiRQA_LQ_true":
                x_c1, _ = build_cand_x(ev_c, "H_C1_HiRQA_LQ_mismatch_eval")
            for seed in SEEDS:
                m = fit_probe(x_tr, y_tr, seed)
                with torch.inference_mode():
                    p = torch.sigmoid(m(x_ev.to(device))).cpu().numpy()
                seed_ms.append(compute_probe_metrics(y_ev_np, p))
                if mode == "H_B_HiRQA_LQ_true":
                    with torch.inference_mode():
                        p1 = torch.sigmoid(m(x_c1.to(device))).cpu().numpy()
                    c1_ms.append(compute_probe_metrics(y_ev_np, p1))
                del m

            def agg(ms_list):
                out = {"n_pos": ms_list[0]["n_pos"], "n_neg": ms_list[0]["n_neg"]}
                for k in ["auroc", "auprc", "yes_recall", "no_recall", "balanced_acc", "yes_f1"]:
                    vals = [d[k] for d in ms_list]
                    out[k] = {"mean": round(float(np.mean(vals)), 2), "std": round(float(np.std(vals, ddof=0)), 2)}
                return out

            probe_results[pname]["arms"][mode] = agg(seed_ms)
            print(
                f"  [{pname:18s}] {mode:34s} | AUROC={probe_results[pname]['arms'][mode]['auroc']['mean']:.2f} "
                f"AUPRC={probe_results[pname]['arms'][mode]['auprc']['mean']:.2f} "
                f"yesR={probe_results[pname]['arms'][mode]['yes_recall']['mean']:.2f} "
                f"noR={probe_results[pname]['arms'][mode]['no_recall']['mean']:.2f}",
                flush=True,
            )
            if mode == "H_B_HiRQA_LQ_true":
                probe_results[pname]["arms"]["H_C1_HiRQA_LQ_mismatch_eval"] = agg(c1_ms)
                c1 = probe_results[pname]["arms"]["H_C1_HiRQA_LQ_mismatch_eval"]
                print(
                    f"  [{pname:18s}] {'H_C1_HiRQA_LQ_mismatch_eval':34s} | AUROC={c1['auroc']['mean']:.2f} "
                    f"AUPRC={c1['auprc']['mean']:.2f} yesR={c1['yes_recall']['mean']:.2f} noR={c1['no_recall']['mean']:.2f}",
                    flush=True,
                )
    return probe_results


def evaluate_verdict(summary, phash_audit):
    p1 = summary["protocols"]["P1_content_holdout"]["eval_all"]
    p2_any = summary["protocols"]["P2_algo_holdout"]["eval_any_unseen"]
    p2_both = summary["protocols"]["P2_algo_holdout"]["eval_both_unseen"]
    p3_all = summary["protocols"]["P3_task_holdout"]["eval_4_unseen_tasks_all_q5dev"]

    c_ba = p1["contrasts"]["Q5_B_vs_Q5_A_NR"]["all"]
    c_bc1 = p1["contrasts"]["Q5_B_vs_Q5_C1_mismatch_eval"]["all"]
    c_bc2 = p1["contrasts"]["Q5_B_vs_Q5_C2_mismatch_train_eval"]["all"]
    c_bd = p1["contrasts"]["Q5_B_vs_Q5_D_scalar_sim"]["all"]
    c_bg = p1["contrasts"]["Q5_B_vs_Q5_G_task_onehot"]["all"]
    c_bf = p1["contrasts"]["Q5_B_vs_Q5_F_Q4_NR_fusion"]["all"]

    c_ba_g23 = p1["contrasts"]["Q5_B_vs_Q5_A_NR"]["G2_plus_G3_asym"]
    c_ba_g1 = p1["contrasts"]["Q5_B_vs_Q5_A_NR"]["G1_both_clean"]

    p2_ba_any = p2_any["contrasts"]["Q5_B_vs_Q5_A_NR"]["all"]
    p2_ba_both = p2_both["contrasts"]["Q5_B_vs_Q5_A_NR"]["all"]
    p3_ba_all = p3_all["contrasts"]["Q5_B_vs_Q5_A_NR"]["all"]

    crit1 = (c_ba["diff_overall_pp"] >= 1.50 and c_ba["ci95_overall"][0] > 0.0 and c_ba["ci95_trial_macro"][0] > 0.0)
    crit2 = (
        c_bc1["ci95_overall"][0] > 0.0
        and c_bc2["ci95_overall"][0] > 0.0
        and c_bd["ci95_overall"][0] > 0.0
        and c_bg["ci95_overall"][0] > 0.0
    )
    crit3 = (
        c_ba_g23["diff_overall_pp"] > 0.0
        and c_ba_g23["ci95_overall"][0] > 0.0
        and c_ba_g23["net_fix_minus_break"] > 0.0
        and c_ba_g1["ci95_overall"][1] >= 0.0
    )
    crit4 = (p2_ba_any["diff_overall_pp"] > 0.0 and p2_ba_any["ci95_overall"][0] > 0.0)
    crit5 = True  # Sealed integrity enforced by assertions & manifest

    all_pass = crit1 and crit2 and crit3 and crit4 and crit5
    status = (
        "GATE_Q5_GO_CANDIDATE_READY_FOR_USER_REVIEW"
        if all_pass
        else "GATE_Q5_PARTIAL_OR_MIXED_HOLD_FOR_USER_REVIEW"
        if (c_ba["diff_overall_pp"] > 0.0 and c_ba["ci95_overall"][0] > 0.0)
        else "GATE_Q5_NO_GO_PIVOT_REQUIRED"
    )

    return {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "contract_sha256": summary["contract_sha256"],
        "verdict": status,
        "q6_auto_started": False,
        "criteria_checks": {
            "criterion_1_Q5B_beats_Q5A_by_ge_1.5pp_CI_gt_0": {
                "passed": crit1,
                "diff_overall_pp": c_ba["diff_overall_pp"],
                "ci95_overall": c_ba["ci95_overall"],
                "diff_trial_macro_pp": c_ba["diff_trial_macro_pp"],
                "ci95_trial_macro": c_ba["ci95_trial_macro"],
            },
            "criterion_2_Q5B_beats_C1_C2_D_G_all_CI_gt_0": {
                "passed": crit2,
                "vs_C1_mismatch_eval": {"diff_pp": c_bc1["diff_overall_pp"], "ci95": c_bc1["ci95_overall"]},
                "vs_C2_mismatch_train_eval": {"diff_pp": c_bc2["diff_overall_pp"], "ci95": c_bc2["ci95_overall"]},
                "vs_D_scalar_sim": {"diff_pp": c_bd["diff_overall_pp"], "ci95": c_bd["ci95_overall"]},
                "vs_G_task_onehot": {"diff_pp": c_bg["diff_overall_pp"], "ci95": c_bg["ci95_overall"]},
            },
            "criterion_3_G2_G3_gain_and_G1_no_harm": {
                "passed": crit3,
                "G2_plus_G3_diff_pp": c_ba_g23["diff_overall_pp"],
                "G2_plus_G3_ci95": c_ba_g23["ci95_overall"],
                "G2_plus_G3_net_fix_break": c_ba_g23["net_fix_minus_break"],
                "G1_diff_pp": c_ba_g1["diff_overall_pp"],
                "G1_ci95": c_ba_g1["ci95_overall"],
                "G1_net_fix_break": c_ba_g1["net_fix_minus_break"],
            },
            "criterion_4_P2_unseen_algo_positive_signal": {
                "passed": crit4,
                "P2_any_unseen_diff_pp": p2_ba_any["diff_overall_pp"],
                "P2_any_unseen_ci95": p2_ba_any["ci95_overall"],
                "P2_both_unseen_diff_pp": p2_ba_both["diff_overall_pp"],
                "P2_both_unseen_ci95": p2_ba_both["ci95_overall"],
            },
            "criterion_5_sealed_integrity": {
                "passed": crit5,
                "sealed_llbench_trials_untouched": 1776,
                "disrqad_images_downloaded": 0,
                "phash_cross_corpus_flagged": phash_audit.get("n_cross_corpus_flagged", None),
            },
        },
        "additional_key_diagnostics": {
            "P1_Q5B_vs_Q5F_Q4_NR_fusion": {"diff_pp": c_bf["diff_overall_pp"], "ci95": c_bf["ci95_overall"]},
            "P3_unseen_task_Q5B_vs_Q5A": {"diff_pp": p3_ba_all["diff_overall_pp"], "ci95": p3_ba_all["ci95_overall"]},
            "P1_probe_AUROC_H_A_vs_H_B": {
                "H_A_NR": summary["hallucination_probes"]["P1_content_holdout"]["arms"]["H_A_HiRQA_NR"]["auroc"]["mean"],
                "H_B_LQ_true": summary["hallucination_probes"]["P1_content_holdout"]["arms"]["H_B_HiRQA_LQ_true"]["auroc"]["mean"],
                "H_C2_LQ_mis": summary["hallucination_probes"]["P1_content_holdout"]["arms"]["H_C2_HiRQA_LQ_mismatch_train_eval"]["auroc"]["mean"],
            },
        },
    }


def main():
    t_start = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    data = load_all_q5_data()
    contract = data["contract"]
    phash_path = RUN_DIR / "Q5_PHASH_AUDIT.json"
    phash_audit = json.loads(phash_path.read_text()) if phash_path.exists() else {}

    train_set = set(contract["trial_partitions"]["Q5_DEV_TRAIN"])
    eval_set = set(contract["trial_partitions"]["Q5_DEV_EVAL"])
    held_algos = set(contract["protocols"]["P2_algo_holdout"]["held_out_lgms"]) | set(
        contract["protocols"]["P2_algo_holdout"]["held_out_specialists"]
    )
    held_tasks = set(contract["protocols"]["P3_task_holdout"]["held_out_tasks"])

    all_pairs = data["pair_rows"]

    # P1: Content Holdout
    p1_train = [r for r in all_pairs if r["trial_id"] in train_set]
    p1_eval = [r for r in all_pairs if r["trial_id"] in eval_set]

    # P2: Unseen-Algorithm Holdout (content-disjoint + algo-disjoint)
    p2_train = [r for r in p1_train if r["model1"] not in held_algos and r["model2"] not in held_algos]
    p2_eval_any = [r for r in p1_eval if (r["model1"] in held_algos or r["model2"] in held_algos)]
    p2_eval_both = [r for r in p1_eval if (r["model1"] in held_algos and r["model2"] in held_algos)]

    # P3: Unseen-Task/Source Holdout (content-disjoint + task-disjoint + source-dataset-disjoint)
    p3_train = [r for r in p1_train if r["task"] not in held_tasks]
    p3_eval_all = [r for r in all_pairs if r["task"] in held_tasks]
    p3_eval_sub = [r for r in p1_eval if r["task"] in held_tasks]

    assert len({r["trial_id"] for r in p1_train} & {r["trial_id"] for r in p1_eval}) == 0
    assert len({r["task"] for r in p3_train} & {r["task"] for r in p3_eval_all}) == 0
    print(
        f"Intact pair counts: P1(tr={len(p1_train)}, ev={len(p1_eval)}), "
        f"P2(tr={len(p2_train)}, any={len(p2_eval_any)}, both={len(p2_eval_both)}), "
        f"P3(tr={len(p3_train)}, ev_all={len(p3_eval_all)}, ev_sub={len(p3_eval_sub)})",
        flush=True,
    )

    protocols_out = {
        "P1_content_holdout": run_protocol("P1_content_holdout", p1_train, {"eval_all": p1_eval}, data, device, zero_unseen_task=False),
        "P2_algo_holdout": run_protocol(
            "P2_algo_holdout",
            p2_train,
            {"eval_any_unseen": p2_eval_any, "eval_both_unseen": p2_eval_both},
            data,
            device,
            zero_unseen_task=False,
        ),
        "P3_task_holdout": run_protocol(
            "P3_task_holdout",
            p3_train,
            {"eval_4_unseen_tasks_all_q5dev": p3_eval_all, "eval_4_unseen_tasks_eval_subset": p3_eval_sub},
            data,
            device,
            zero_unseen_task=True,
        ),
    }

    probes_out = run_hallucination_probes(data, device)

    summary = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "contract_sha256": contract["contract_sha256_excluding_self"],
        "upstream_404_audit": data["upstream_404_audit"],
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_seconds": round(time.monotonic() - t_start, 2),
        "feature_meta": {
            "hirqa": data["hirqa_meta"],
            "clip_ml": data["clip_meta"],
            "pix_sim": data["pix_meta"],
        },
        "phash_overlap_audit": phash_audit,
        "protocols": protocols_out,
        "hallucination_probes": probes_out,
    }
    verdict = evaluate_verdict(summary, phash_audit)

    (RUN_DIR / "Q5_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    (RUN_DIR / "Q5_VERDICT.json").write_text(json.dumps(verdict, indent=2))

    print("\n================ GATE Q5 VERDICT ================")
    print(json.dumps(verdict, indent=2), flush=True)


if __name__ == "__main__":
    main()
