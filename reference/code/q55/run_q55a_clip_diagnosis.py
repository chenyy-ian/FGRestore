"""Phase Q5.5-A: Low-Cost Mechanism Diagnosis on Frozen CLIP_ML Cache.

Strictly obeys Q55_CONTRACT.json:
  - Reuses existing q5_clip_ml.pt + q5_pix_sim.pt (ZERO backbone re-extraction, ZERO LoRA).
  - Computes 5-dim LQ pixel degradation/resolution stats for the 381 intact I_LQ images only.
  - Selects ALL new parameters (A6 lambda, calibrated oracle lambda) strictly inside 3-fold
    content-disjoint INNER_CV of Q5_DEV_TRAIN (256 trials) — ZERO peeking at Q5_DEV_EVAL.
  - Runs A0..A6 pairwise preference controls + H-A0..H-A5 hallucination probes across:
      * INNER_CV (256 train trials, out-of-fold)
      * P1_content_holdout (122 LoLv2-deduped eval trials)
      * P2_algo_holdout (any_unseen & both_unseen on 122 deduped eval trials)
      * P3_task_holdout (4 unseen tasks, 96 intact trials + 28 deduped eval subset)
  - Computes 5,000-resample trial_id-cluster paired Bootstrap 95% CIs for:
      * Pairwise accuracy (All, G1, G2+G3, G4) + Fix/Break
      * Hallucination probe ΔAUROC AND ΔAUPRC across P1, P2, P3 + P3 per-task forensics
  - Computes Offline Hallucination-Preference Conflict & Oracle Upper-Bound Analysis.
  - Evaluates pre-registered Q5.5-A -> Q5.5-B eligibility gate.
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

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

cv2.setNumThreads(2)

T02_HOME = location('home')
T02_DATA = location('data')
Q5_CONTRACT_PATH = T02_HOME / "configs/Q5_CONTRACT.json"
Q55_CONTRACT_PATH = T02_HOME / "configs/Q55_CONTRACT.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
IMG_ROOT = T02_DATA / "datasets/llbench_q5_dev"
CACHE_Q5 = T02_DATA / "cache/q5"
CACHE_Q55 = T02_DATA / "cache/q55"
RUN_DIR = T02_DATA / "runs/gate_q55"
CACHE_Q55.mkdir(parents=True, exist_ok=True)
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
    def __init__(self, d_vis, d_extra=0, target_params=TARGET_HEAD_PARAMS):
        super().__init__()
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
    def __init__(self, d_vis, d_extra=0):
        super().__init__()
        d_in = d_vis + d_extra
        hidden = solve_hidden(d_in, PROBE_TARGET_PARAMS)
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


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = y_score[order]
    ranks = np.empty(len(s_sorted), dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y_sorted == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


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
    prec = tp / max(tp + fp, 1)
    f1 = 2 * prec * yes_rec / max(prec + yes_rec, 1e-12)
    return {
        "auroc": round(compute_auroc(y, probs) * 100.0, 2),
        "auprc": round(compute_auprc(y, probs) * 100.0, 2),
        "yes_recall": round(yes_rec * 100.0, 2),
        "no_recall": round(no_rec * 100.0, 2),
        "balanced_acc": round(0.5 * (yes_rec + no_rec) * 100.0, 2),
        "yes_f1": round(f1 * 100.0, 2),
        "mean_prob": round(float(probs.mean()), 4),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
    }


def compute_or_load_lq_deg_stats(trial_lq_map):
    cache_path = CACHE_Q55 / "q55_lq_deg_stats.pt"
    if cache_path.exists():
        obj = torch.load(cache_path, map_location="cpu", weights_only=False)
        if set(obj["stats"].keys()) >= set(trial_lq_map.keys()):
            return obj["stats"]

    stats = {}
    t0 = time.monotonic()
    for tid, rel in sorted(trial_lq_map.items()):
        bgr = cv2.imread(str(IMG_ROOT / rel))
        if bgr is None:
            raise FileNotFoundError(rel)
        h, w = bgr.shape[:2]
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
        # Resize very large images to <= 1024 max side for fast consistent Laplacian sharpness proxy
        scale = min(1.0, 1024.0 / max(h, w))
        g_s = cv2.resize(gray, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1.0 else gray
        lap_var = float(cv2.Laplacian(g_s, cv2.CV_32F).var())
        stats[tid] = [
            math.log(max(w * h, 1) / 1e6),      # log megapixels
            math.log(max(w, 1) / max(h, 1)),    # log aspect ratio
            float(gray.mean()),                 # mean luma
            float(gray.std()),                  # contrast std
            math.log(lap_var + 1e-6),           # log sharpness/noise energy
        ]
    torch.save({"stats": stats, "elapsed_sec": round(time.monotonic() - t0, 2)}, cache_path)
    print(f"Computed 5-dim LQ pixel deg stats for {len(stats)} trials in {time.monotonic()-t0:.1f}s", flush=True)
    return stats


def load_q55a_data():
    q5_c = json.loads(Q5_CONTRACT_PATH.read_text())
    q55_c = json.loads(Q55_CONTRACT_PATH.read_text())
    c_copy = dict(q55_c)
    saved_sha = c_copy.pop("contract_sha256_excluding_self")
    assert canonical_sha(c_copy) == saved_sha, "Q55_CONTRACT.json SHA256 mismatch!"

    clip_obj = torch.load(CACHE_Q5 / "q5_clip_ml.pt", map_location="cpu", weights_only=False)
    pix_obj = torch.load(CACHE_Q5 / "q5_pix_sim.pt", map_location="cpu", weights_only=False)

    img_idx = {k: i for i, k in enumerate(clip_obj["keys"])}
    pix_idx = {k: i for i, k in enumerate(pix_obj["keys"])}
    clip_f = clip_obj["feats"].float()  # (N, 3072) = 4 x 768 per-layer L2 normalized
    pix_v = pix_obj["vals"].float()     # (M, 3) = [l1, ssim, same_size]

    train_set = set(q55_c["trial_partitions_intact"]["Q5_DEV_TRAIN"])
    eval_125_set = set(q55_c["trial_partitions_intact"]["Q5_DEV_EVAL_FULL_125"])
    eval_122_set = set(q55_c["trial_partitions_intact"]["Q5_DEV_EVAL_DEDUP_122"])
    intact_set = train_set | eval_125_set

    hall = {
        (r["trial_id"], r["model"]): (1 if r["hallucination"] == "yes" else 0)
        for r in csv.DictReader((META_DIR / "hallucination_labels.csv").open())
    }
    clean_tasks = q5_c["clean_tasks_ordered"]
    task_to_idx = {t: i for i, t in enumerate(clean_tasks)}
    mismatch_map = q55_c["intact_lq_mismatch_map"]

    trial_lq = {}
    trial_task = {}
    trial_refset = {}
    tm_rest = {}
    cand_rows = []
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in intact_set:
                continue
            lq_p = r["degraded_image_path"]
            rs_p = r["restored_image_path"]
            if lq_p not in img_idx or rs_p not in img_idx or rs_p not in pix_idx:
                continue
            trial_lq[tid] = lq_p
            trial_task[tid] = r["task"]
            trial_refset[tid] = 1.0 if r["reference_setting"] == "with_gt" else 0.0
            tm_rest[(tid, r["model"])] = rs_p
            cand_rows.append(
                {
                    "trial_id": tid,
                    "task": r["task"],
                    "task_idx": task_to_idx[r["task"]],
                    "with_gt": trial_refset[tid],
                    "model": r["model"],
                    "model_type": r["model_type"],
                    "cand_idx": img_idx[rs_p],
                    "lq_true_idx": img_idx[lq_p],
                    "lq_mis_idx": None,
                    "pix_idx": pix_idx[rs_p],
                    "halluc": hall[(tid, r["model"])],
                }
            )
    for cr in cand_rows:
        cr["lq_mis_idx"] = img_idx[trial_lq[mismatch_map[cr["trial_id"]]]]

    lq_deg_stats = compute_or_load_lq_deg_stats(trial_lq)
    deg_t = {tid: torch.tensor(v, dtype=torch.float32) for tid, v in lq_deg_stats.items()}

    pair_rows = []
    with (META_DIR / "pairwise_quality_preferences.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in intact_set or r["final_preference"] == "tie":
                continue
            m1, m2 = r["model1"], r["model2"]
            if (tid, m1) not in tm_rest or (tid, m2) not in tm_rest:
                continue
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
                    "with_gt": trial_refset[tid],
                    "model1": m1,
                    "model2": m2,
                    "y": 1.0 if r["final_preference"] == "model1" else 0.0,
                    "h1": h1,
                    "h2": h2,
                    "group": grp,
                    "idx_A": img_idx[pA],
                    "idx_B": img_idx[pB],
                    "idx_LQ": img_idx[pLQ],
                    "idx_LQ_mis": img_idx[pLQ_mis],
                    "pix_idx_A": pix_idx[pA],
                    "pix_idx_B": pix_idx[pB],
                }
            )

    return {
        "q5_c": q5_c,
        "q55_c": q55_c,
        "clip_f": clip_f,
        "pix_v": pix_v,
        "deg_t": deg_t,
        "pair_rows": pair_rows,
        "cand_rows": cand_rows,
        "n_tasks": len(clean_tasks),
        "train_set": train_set,
        "eval_122_set": eval_122_set,
        "eval_125_set": eval_125_set,
    }


# ---- Feature Builders (CLIP_ML) ----
def clip_scalar_sim_single(idx_cand, idx_lq, pix_idx, clip_f, pix_v):
    """7-dim per-candidate source similarity: [cos_L3, cos_L6, cos_L9, cos_L12, full_L2, pix_L1, pix_SSIM]."""
    fc = clip_f[idx_cand].view(-1, 4, 768)
    fl = clip_f[idx_lq].view(-1, 4, 768)
    cos_layers = (fc * fl).sum(dim=-1)  # (N, 4) since each layer is L2-normalized
    l2_full = torch.norm(clip_f[idx_cand] - clip_f[idx_lq], dim=-1, keepdim=True)
    pv = pix_v[pix_idx, :2]  # [l1, ssim]
    return torch.cat([cos_layers, l2_full, pv], dim=-1)  # (N, 7)


def clip_scalar_sim_pair(rows, clip_f, pix_v):
    """21-dim symmetric-slot pairwise source similarity: 7 triples of (s_A, s_B, s_A - s_B)."""
    iA = torch.tensor([r["idx_A"] for r in rows], dtype=torch.long)
    iB = torch.tensor([r["idx_B"] for r in rows], dtype=torch.long)
    iL = torch.tensor([r["idx_LQ"] for r in rows], dtype=torch.long)
    pA = torch.tensor([r["pix_idx_A"] for r in rows], dtype=torch.long)
    pB = torch.tensor([r["pix_idx_B"] for r in rows], dtype=torch.long)
    sA = clip_scalar_sim_single(iA, iL, pA, clip_f, pix_v)  # (N, 7)
    sB = clip_scalar_sim_single(iB, iL, pB, clip_f, pix_v)  # (N, 7)
    cols = []
    for k in range(7):
        cols.extend([sA[:, k], sB[:, k], sA[:, k] - sB[:, k]])
    return torch.stack(cols, dim=-1)  # (N, 21)


def swap_pair_sim21(s: torch.Tensor) -> torch.Tensor:
    out = s.clone()
    for base in range(0, 21, 3):
        out[:, base] = s[:, base + 1]
        out[:, base + 1] = s[:, base]
        out[:, base + 2] = -s[:, base + 2]
    return out


def fit_sym_std21(s_train: torch.Tensor):
    mean = torch.zeros(21)
    std = torch.ones(21)
    for base in range(0, 21, 3):
        both = torch.cat([s_train[:, base], s_train[:, base + 1]], dim=0)
        m = both.mean()
        sd = both.std().clamp_min(1e-6)
        mean[base] = mean[base + 1] = m
        std[base] = std[base + 1] = sd
        mean[base + 2] = 0.0
        std[base + 2] = torch.sqrt((s_train[:, base + 2] ** 2).mean()).clamp_min(1e-6)
    return mean, std


def build_deg_extra(rows, deg_t, n_tasks, deg_stats, zero_unseen_task=False, seen_tasks=None):
    """22-dim extra: 16d task one-hot + 1d with_gt + 5d train-standardized LQ pixel stats."""
    oh = torch.zeros(len(rows), n_tasks, dtype=torch.float32)
    wg = torch.zeros(len(rows), 1, dtype=torch.float32)
    dv = torch.stack([deg_t[r["trial_id"]] for r in rows], dim=0)
    mean, std = deg_stats
    dv_z = ((dv - mean) / std).clamp(-5.0, 5.0)
    for i, r in enumerate(rows):
        wg[i, 0] = r["with_gt"]
        if not (zero_unseen_task and seen_tasks is not None and r["task"] not in seen_tasks):
            oh[i, r["task_idx"]] = 1.0
    return torch.cat([oh, wg, dv_z], dim=-1)


def build_pair_tensors(rows, arm_id, data, sim_stats, deg_stats, lq_mode="true", zero_unseen_task=False, seen_tasks=None):
    f = data["clip_f"]
    iA = torch.tensor([r["idx_A"] for r in rows], dtype=torch.long)
    iB = torch.tensor([r["idx_B"] for r in rows], dtype=torch.long)
    lq_k = "idx_LQ" if lq_mode == "true" else "idx_LQ_mis"
    iL = torch.tensor([r[lq_k] for r in rows], dtype=torch.long)
    y = torch.tensor([r["y"] for r in rows], dtype=torch.float32)

    if arm_id == "A0_CLIP_ML_NR":
        return torch.cat([f[iA], f[iB]], -1), None, torch.cat([f[iB], f[iA]], -1), None, y
    if arm_id in ("A1_CLIP_ML_LQ_true", "A2_CLIP_ML_LQ_mis_eval", "A3_CLIP_ML_LQ_mis_train_eval"):
        fA, fB, fL = f[iA], f[iB], f[iL]
        return (
            torch.cat([fA, fB, fL, fA - fL, fB - fL], -1),
            None,
            torch.cat([fB, fA, fL, fB - fL, fA - fL], -1),
            None,
            y,
        )
    if arm_id == "A4_CLIP_ML_task_deg_stats":
        ex = build_deg_extra(rows, data["deg_t"], data["n_tasks"], deg_stats, zero_unseen_task, seen_tasks)
        return torch.cat([f[iA], f[iB]], -1), ex, torch.cat([f[iB], f[iA]], -1), ex, y
    if arm_id == "A5_CLIP_ML_scalar_sim":
        s_raw = clip_scalar_sim_pair(rows, f, data["pix_v"])
        m, sd = sim_stats
        s_ab = ((s_raw - m) / sd).clamp(-5.0, 5.0)
        s_ba = swap_pair_sim21(s_ab)
        return torch.cat([f[iA], f[iB]], -1), s_ab, torch.cat([f[iB], f[iA]], -1), s_ba, y
    raise ValueError(arm_id)


def build_cand_tensors(rows, mode, data, sim7_stats, deg_stats, zero_unseen_task=False, seen_tasks=None):
    f = data["clip_f"]
    ic = torch.tensor([r["cand_idx"] for r in rows], dtype=torch.long)
    y = torch.tensor([r["halluc"] for r in rows], dtype=torch.float32)
    if mode == "H_A0_CLIP_ML_NR":
        return f[ic], None, y
    if mode == "H_A1_CLIP_ML_LQ_true":
        il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
        fc, fl = f[ic], f[il]
        return torch.cat([fc, fl, fc - fl], -1), None, y
    if mode in ("H_A2_CLIP_ML_LQ_mis_eval", "H_A3_CLIP_ML_LQ_mis_train_eval"):
        il = torch.tensor([r["lq_mis_idx"] for r in rows], dtype=torch.long)
        fc, fl = f[ic], f[il]
        return torch.cat([fc, fl, fc - fl], -1), None, y
    if mode == "H_A4_CLIP_ML_task_deg_stats":
        ex = build_deg_extra(rows, data["deg_t"], data["n_tasks"], deg_stats, zero_unseen_task, seen_tasks)
        return f[ic], ex, y
    if mode == "H_A5_CLIP_ML_scalar_sim":
        il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
        pi = torch.tensor([r["pix_idx"] for r in rows], dtype=torch.long)
        s_raw = clip_scalar_sim_single(ic, il, pi, f, data["pix_v"])
        m, sd = sim7_stats
        ex = ((s_raw - m) / sd).clamp(-5.0, 5.0)
        return f[ic], ex, y
    raise ValueError(mode)


# ---- Train & Predict Helpers ----
def train_pair_model(x_ab, ex_ab, x_ba, ex_ba, y, seed, device):
    seed_all(seed)
    model = EqualCapPairMLP(x_ab.shape[1], 0 if ex_ab is None else ex_ab.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    n = len(y)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(EPOCHS * math.ceil(n / BATCH_PAIRS), 1))
    xa_g, xb_g, y_g = x_ab.to(device), x_ba.to(device), y.to(device)
    ea_g = ex_ab.to(device) if ex_ab is not None else None
    eb_g = ex_ba.to(device) if ex_ba is not None else None

    model.train()
    for ep in range(EPOCHS):
        rng = np.random.default_rng(int(canonical_sha([seed, ep, "perm"])[:16], 16))
        perm = torch.from_numpy(rng.permutation(n)).to(device)
        sw = torch.from_numpy(np.random.default_rng(int(canonical_sha([seed, ep, "swap"])[:16], 16)).random(n) < 0.5).to(device)
        for st in range(0, n, BATCH_PAIRS):
            idx = perm[st : st + BATCH_PAIRS]
            s = sw[st : st + BATCH_PAIRS]
            xv = torch.where(s.unsqueeze(1), xb_g[idx], xa_g[idx])
            xe = torch.where(s.unsqueeze(1), eb_g[idx], ea_g[idx]) if ea_g is not None else None
            yt = torch.where(s, 1.0 - y_g[idx], y_g[idx])
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xv, xe), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
    model.eval()
    return model


@torch.inference_mode()
def predict_sym_logits_and_probs(model, x_ab, ex_ab, x_ba, ex_ba, device, bs=1024):
    """Return exact antisymmetric logit 0.5*(z(A,B)-z(B,A)) and sym prob 0.5*(sig(z_ab)+(1-sig(z_ba)))."""
    logits, probs = [], []
    for st in range(0, x_ab.shape[0], bs):
        xv1, xv2 = x_ab[st : st + bs].to(device), x_ba[st : st + bs].to(device)
        xe1 = ex_ab[st : st + bs].to(device) if ex_ab is not None else None
        xe2 = ex_ba[st : st + bs].to(device) if ex_ba is not None else None
        z1 = model(xv1, xe1)
        z2 = model(xv2, xe2)
        logits.append((0.5 * (z1 - z2)).cpu().numpy())
        probs.append((0.5 * (torch.sigmoid(z1) + (1.0 - torch.sigmoid(z2)))).cpu().numpy())
    return np.concatenate(logits, 0), np.concatenate(probs, 0)


def train_probe_model(xv, ex, y, seed, device):
    seed_all(seed)
    model = EqualCapProbeMLP(xv.shape[1], 0 if ex is None else ex.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    n = len(y)
    ep_n = 8
    bs = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ep_n * math.ceil(n / bs), 1))
    n_pos = float((y == 1).sum().item())
    n_neg = float((y == 0).sum().item())
    pos_w = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)

    xv_g, y_g = xv.to(device), y.to(device)
    ex_g = ex.to(device) if ex is not None else None
    model.train()
    for ep in range(ep_n):
        perm = torch.from_numpy(
            np.random.default_rng(int(canonical_sha([seed, ep, "probe"])[:16], 16)).permutation(n)
        ).to(device)
        for st in range(0, n, bs):
            idx = perm[st : st + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(
                model(xv_g[idx], ex_g[idx] if ex_g is not None else None), y_g[idx], pos_weight=pos_w
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
    model.eval()
    return model


@torch.inference_mode()
def predict_probe_probs(model, xv, ex, device):
    z = model(xv.to(device), ex.to(device) if ex is not None else None)
    return torch.sigmoid(z).cpu().numpy()


# ---- Bootstrap & Summary Utilities ----
def eval_pair_seed(rows, probs):
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    c = ((probs >= 0.5).astype(np.float64) == y).astype(np.float64)
    by_t = collections.defaultdict(list)
    by_k = collections.defaultdict(list)
    by_g = collections.defaultdict(list)
    for r, v in zip(rows, c):
        by_t[r["trial_id"]].append(v)
        by_k[r["task"]].append(v)
        by_g[r["group"]].append(v)
    asym = by_g["G2_only_A_halluc"] + by_g["G3_only_B_halluc"]
    return {
        "overall": float(c.mean()) * 100.0,
        "trial_macro": float(np.mean([np.mean(v) for v in by_t.values()])) * 100.0,
        "task_macro": float(np.mean([np.mean(v) for v in by_k.values()])) * 100.0,
        "subgroups": {
            "G1_both_clean": round(float(np.mean(by_g["G1_both_clean"])) * 100.0, 2) if by_g["G1_both_clean"] else None,
            "G2_plus_G3_asym": round(float(np.mean(asym)) * 100.0, 2) if asym else None,
            "G4_both_halluc": round(float(np.mean(by_g["G4_both_halluc"])) * 100.0, 2) if by_g["G4_both_halluc"] else None,
        },
    }


def summarize_pair_seeds(rows, probs_seeds):
    es = [eval_pair_seed(rows, p) for p in probs_seeds]
    def ms(vs):
        return {"mean": round(float(np.mean(vs)), 2), "std": round(float(np.std(vs, ddof=0)), 2)}
    subs = {}
    for g in ["G1_both_clean", "G2_plus_G3_asym", "G4_both_halluc"]:
        vs = [e["subgroups"][g] for e in es if e["subgroups"][g] is not None]
        subs[g] = ms(vs) if vs else None
    return {
        "overall": ms([e["overall"] for e in es]),
        "trial_macro": ms([e["trial_macro"] for e in es]),
        "task_macro": ms([e["task_macro"] for e in es]),
        "subgroups": subs,
    }


def paired_pair_bootstrap(rows, probs_a_seeds, probs_b_seeds, group_filter=None):
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    if group_filter is None:
        idx = np.arange(len(rows))
    else:
        allowed = set(group_filter)
        idx = np.where([r["group"] in allowed for r in rows])[0]
    if len(idx) == 0:
        return None
    ca_s = [((p[idx] >= 0.5).astype(np.float64) == y[idx]).astype(np.float64) for p in probs_a_seeds]
    cb_s = [((p[idx] >= 0.5).astype(np.float64) == y[idx]).astype(np.float64) for p in probs_b_seeds]
    fix_m = float(np.mean([((a == 1) & (b == 0)).sum() for a, b in zip(ca_s, cb_s)]))
    brk_m = float(np.mean([((a == 0) & (b == 1)).sum() for a, b in zip(ca_s, cb_s)]))
    ca_m = np.mean(ca_s, axis=0)
    cb_m = np.mean(cb_s, axis=0)

    tids = sorted({rows[i]["trial_id"] for i in idx})
    t_pos = {t: k for k, t in enumerate(tids)}
    n_t = len(tids)
    t_cnt = np.zeros(n_t)
    t_a = np.zeros(n_t)
    t_b = np.zeros(n_t)
    for li, oi in enumerate(idx):
        k = t_pos[rows[oi]["trial_id"]]
        t_cnt[k] += 1.0
        t_a[k] += ca_m[li]
        t_b[k] += cb_m[li]
    t_diff = (t_a - t_b) / t_cnt
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, n_t, size=(BOOT_REPS, n_t))
    b_all = ((t_a[draws] - t_b[draws]).sum(axis=1) / t_cnt[draws].sum(axis=1)) * 100.0
    b_tm = t_diff[draws].mean(axis=1) * 100.0
    return {
        "n_pairs": int(len(idx)),
        "n_trials": n_t,
        "diff_overall_pp": round(float((t_a.sum() - t_b.sum()) / t_cnt.sum()) * 100.0, 2),
        "ci95_overall": [round(float(np.percentile(b_all, 2.5)), 2), round(float(np.percentile(b_all, 97.5)), 2)],
        "diff_trial_macro_pp": round(float(t_diff.mean()) * 100.0, 2),
        "ci95_trial_macro": [round(float(np.percentile(b_tm, 2.5)), 2), round(float(np.percentile(b_tm, 97.5)), 2)],
        "fix_mean": round(fix_m, 1),
        "break_mean": round(brk_m, 1),
        "net_fix_break": round(fix_m - brk_m, 1),
    }


def paired_probe_bootstrap(cand_rows, probs_a_seeds, probs_b_seeds):
    """5,000-resample trial_id-cluster paired Bootstrap for ΔAUROC and ΔAUPRC (using seed-averaged probabilities)."""
    y = np.array([r["halluc"] for r in cand_rows], dtype=np.int64)
    pa = np.mean(probs_a_seeds, axis=0)
    pb = np.mean(probs_b_seeds, axis=0)

    # Also compute exact mean of per-seed metrics for point reference
    auroc_a_mean = float(np.mean([compute_auroc(y, p) * 100.0 for p in probs_a_seeds]))
    auroc_b_mean = float(np.mean([compute_auroc(y, p) * 100.0 for p in probs_b_seeds]))
    auprc_a_mean = float(np.mean([compute_auprc(y, p) * 100.0 for p in probs_a_seeds]))
    auprc_b_mean = float(np.mean([compute_auprc(y, p) * 100.0 for p in probs_b_seeds]))

    # Group candidate indices by trial_id
    by_t = collections.defaultdict(list)
    for i, r in enumerate(cand_rows):
        by_t[r["trial_id"]].append(i)
    tids = sorted(by_t.keys())
    n_t = len(tids)
    # Pre-extract per-trial arrays for fast cluster resampling
    t_y = [y[by_t[t]] for t in tids]
    t_pa = [pa[by_t[t]] for t in tids]
    t_pb = [pb[by_t[t]] for t in tids]

    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, n_t, size=(BOOT_REPS, n_t))
    d_auroc = np.empty(BOOT_REPS, dtype=np.float64)
    d_auprc = np.empty(BOOT_REPS, dtype=np.float64)
    for b in range(BOOT_REPS):
        d = draws[b]
        yb = np.concatenate([t_y[k] for k in d])
        pab = np.concatenate([t_pa[k] for k in d])
        pbb = np.concatenate([t_pb[k] for k in d])
        d_auroc[b] = (compute_auroc(yb, pab) - compute_auroc(yb, pbb)) * 100.0
        d_auprc[b] = (compute_auprc(yb, pab) - compute_auprc(yb, pbb)) * 100.0

    # Ensemble-prob point diff & seed-mean point diff (both reported for transparency)
    ens_d_auroc = (compute_auroc(y, pa) - compute_auroc(y, pb)) * 100.0
    ens_d_auprc = (compute_auprc(y, pa) - compute_auprc(y, pb)) * 100.0
    return {
        "n_cands": len(cand_rows),
        "n_trials": n_t,
        "seed_mean_diff_auroc_pp": round(auroc_a_mean - auroc_b_mean, 2),
        "ens_prob_diff_auroc_pp": round(ens_d_auroc, 2),
        "ci95_delta_auroc": [round(float(np.nanpercentile(d_auroc, 2.5)), 2), round(float(np.nanpercentile(d_auroc, 97.5)), 2)],
        "seed_mean_diff_auprc_pp": round(auprc_a_mean - auprc_b_mean, 2),
        "ens_prob_diff_auprc_pp": round(ens_d_auprc, 2),
        "ci95_delta_auprc": [round(float(np.nanpercentile(d_auprc, 2.5)), 2), round(float(np.nanpercentile(d_auprc, 97.5)), 2)],
    }


def apply_a6_correction(rows, a0_logits_seeds, cand_prob_maps_seeds, lam):
    """logit_A6(A,B) = logit_A0(A,B) - lam * (h_hat(A) - h_hat(B)); returns list of prob arrays per seed."""
    out = []
    for z0, cmap in zip(a0_logits_seeds, cand_prob_maps_seeds):
        h_diff = np.array([cmap[(r["trial_id"], r["model1"])] - cmap[(r["trial_id"], r["model2"])] for r in rows], dtype=np.float64)
        z_new = z0 - lam * h_diff
        out.append(1.0 / (1.0 + np.exp(-np.clip(z_new, -30.0, 30.0))))
    return out


def compute_oracle_analysis(rows, a0_logits_seeds, a0_probs_seeds, lam_oracle_cv):
    """Offline Hallucination-Preference Conflict & Hard/Calibrated Oracle Upper-Bound Analysis."""
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    p0_ens = np.mean(a0_probs_seeds, axis=0)
    z0_ens = np.mean(a0_logits_seeds, axis=0)
    pred0 = (p0_ens >= 0.5).astype(np.float64)
    err0 = (pred0 != y)

    n_total = len(rows)
    n_err = int(err0.sum())
    err_by_grp = collections.Counter()
    g23_err_human_clean = 0
    g23_err_human_halluc = 0
    g23_ok_human_clean = 0
    g23_ok_human_halluc = 0
    for r, e in zip(rows, err0):
        g = r["group"]
        if e:
            err_by_grp[g] += 1
        if g in ("G2_only_A_halluc", "G3_only_B_halluc"):
            # If G2 (A halluc, B clean): clean preferred iff y == 0
            # If G3 (A clean, B halluc): clean preferred iff y == 1
            clean_pref = (r["y"] == 0.0) if g == "G2_only_A_halluc" else (r["y"] == 1.0)
            if e:
                if clean_pref:
                    g23_err_human_clean += 1
                else:
                    g23_err_human_halluc += 1
            else:
                if clean_pref:
                    g23_ok_human_clean += 1
                else:
                    g23_ok_human_halluc += 1

    # Hard oracle: on G2/G3 always pick clean; on G1/G4 keep A0
    hard_fix = g23_err_human_clean
    hard_break = g23_ok_human_halluc
    hard_net = hard_fix - hard_break
    hard_delta_pp = (hard_net / n_total) * 100.0

    # Calibrated Soft Oracle: logit_A0 - lam_oracle_cv * (h_true(A) - h_true(B))
    h_true_diff = np.array([float(r["h1"] - r["h2"]) for r in rows], dtype=np.float64)
    soft_probs_seeds = [1.0 / (1.0 + np.exp(-np.clip(z0 - lam_oracle_cv * h_true_diff, -30.0, 30.0))) for z0 in a0_logits_seeds]
    soft_boot = paired_pair_bootstrap(rows, soft_probs_seeds, a0_probs_seeds, None)
    soft_g23 = paired_pair_bootstrap(rows, soft_probs_seeds, a0_probs_seeds, ["G2_only_A_halluc", "G3_only_B_halluc"])

    # Also inspect theoretical omniscient oracle IF we only flipped G2/G3 errors where human prefers clean (strict upper bound)
    max_possible_g23_clean_pp = (g23_err_human_clean / n_total) * 100.0

    return {
        "n_pairs": n_total,
        "a0_ens_acc": round(float((~err0).mean()) * 100.0, 2),
        "a0_total_errors": n_err,
        "a0_errors_by_group": {
            "G1_both_clean": err_by_grp["G1_both_clean"],
            "G2_plus_G3_asym": err_by_grp["G2_only_A_halluc"] + err_by_grp["G3_only_B_halluc"],
            "G4_both_halluc": err_by_grp["G4_both_halluc"],
        },
        "g23_breakdown": {
            "a0_err_and_human_prefers_clean_fixable": g23_err_human_clean,
            "a0_err_and_human_prefers_halluc_conflict": g23_err_human_halluc,
            "a0_correct_and_human_prefers_clean": g23_ok_human_clean,
            "a0_correct_and_human_prefers_halluc_break_risk": g23_ok_human_halluc,
        },
        "hard_clean_wins_oracle": {
            "fix": hard_fix,
            "break": hard_break,
            "net": hard_net,
            "delta_pp": round(hard_delta_pp, 2),
            "oracle_acc": round(float((~err0).mean()) * 100.0 + hard_delta_pp, 2),
        },
        "calibrated_soft_oracle_cv_lambda": {
            "lambda_from_inner_cv": lam_oracle_cv,
            "all_contrast_vs_A0": soft_boot,
            "G2_plus_G3_contrast_vs_A0": soft_g23,
        },
        "upper_bound_if_zero_break_on_clean_pref_G23_pp": round(max_possible_g23_clean_pp, 2),
    }


# ---- Inner-CV Runner (strictly inside 256 train trials!) ----
def run_inner_cv_select_lambdas(data, device, pair_filter_fn, cand_filter_fn, tag, zero_unseen_task=False):
    """3-fold content-disjoint inner CV strictly inside Q5_DEV_TRAIN (256 trials).
    Returns optimal lambdas for A6_trueLQ, A6_NR, A6_misLQ, and calibrated oracle, PLUS OOF metrics."""
    folds = data["q55_c"]["inner_cv_inside_train"]["folds"]
    fold_sets = [set(folds[f"fold_{k}"]) for k in range(3)]
    lam_grid = data["q55_c"]["a6_lambda_grid"]

    all_tr_pairs = [r for r in data["pair_rows"] if r["trial_id"] in data["train_set"] and pair_filter_fn(r)]
    all_tr_cands = [r for r in data["cand_rows"] if r["trial_id"] in data["train_set"] and cand_filter_fn(r)]

    oof_pairs = []
    oof_a0_logits = [[] for _ in SEEDS]
    oof_a0_probs = [[] for _ in SEEDS]
    oof_cmap_true = [{} for _ in SEEDS]
    oof_cmap_nr = [{} for _ in SEEDS]
    oof_cmap_mis = [{} for _ in SEEDS]

    for fk in range(3):
        val_t = fold_sets[fk]
        tr_t = data["train_set"] - val_t
        tr_p = [r for r in all_tr_pairs if r["trial_id"] in tr_t]
        va_p = [r for r in all_tr_pairs if r["trial_id"] in val_t]
        tr_c = [r for r in all_tr_cands if r["trial_id"] in tr_t]
        va_c = [r for r in all_tr_cands if r["trial_id"] in val_t]
        if not va_p or not tr_p:
            continue

        # Standardizers fit strictly on inner-train
        dv_tr = torch.stack([data["deg_t"][r["trial_id"]] for r in tr_p], 0)
        deg_stats = (dv_tr.mean(0), dv_tr.std(0).clamp_min(1e-6))
        sim_stats = fit_sym_std21(clip_scalar_sim_pair(tr_p, data["clip_f"], data["pix_v"]))
        ic_tr = torch.tensor([r["cand_idx"] for r in tr_c], dtype=torch.long)
        il_tr = torch.tensor([r["lq_true_idx"] for r in tr_c], dtype=torch.long)
        pi_tr = torch.tensor([r["pix_idx"] for r in tr_c], dtype=torch.long)
        s7_tr = clip_scalar_sim_single(ic_tr, il_tr, pi_tr, data["clip_f"], data["pix_v"])
        sim7_stats = (s7_tr.mean(0), s7_tr.std(0).clamp_min(1e-6))

        # Train A0 on inner fold
        xa, ea, xb, eb, ytr = build_pair_tensors(tr_p, "A0_CLIP_ML_NR", data, sim_stats, deg_stats)
        vxa, vea, vxb, veb, _ = build_pair_tensors(va_p, "A0_CLIP_ML_NR", data, sim_stats, deg_stats)

        # Train H-A0, H-A1, H-A3 on inner fold
        probe_specs = [
            ("H_A0_CLIP_ML_NR", oof_cmap_nr),
            ("H_A1_CLIP_ML_LQ_true", oof_cmap_true),
            ("H_A3_CLIP_ML_LQ_mis_train_eval", oof_cmap_mis),
        ]
        p_tensors = {}
        for pm, _ in probe_specs:
            p_tensors[pm] = (
                build_cand_tensors(tr_c, pm, data, sim7_stats, deg_stats),
                build_cand_tensors(va_c, pm, data, sim7_stats, deg_stats),
            )

        for si, seed in enumerate(SEEDS):
            m0 = train_pair_model(xa, ea, xb, eb, ytr, seed, device)
            z0, p0 = predict_sym_logits_and_probs(m0, vxa, vea, vxb, veb, device)
            oof_a0_logits[si].append(z0)
            oof_a0_probs[si].append(p0)
            del m0

            for pm, target_maps in probe_specs:
                (cx, ce, cy), (vx, ve, _) = p_tensors[pm]
                mp = train_probe_model(cx, ce, cy, seed, device)
                pp = predict_probe_probs(mp, vx, ve, device)
                for cr, pv in zip(va_c, pp):
                    target_maps[si][(cr["trial_id"], cr["model"])] = float(pv)
                del mp

        oof_pairs.extend(va_p)

    oof_a0_logits = [np.concatenate(x, 0) for x in oof_a0_logits]
    oof_a0_probs = [np.concatenate(x, 0) for x in oof_a0_probs]
    y_oof = np.array([r["y"] for r in oof_pairs], dtype=np.float64)

    def pick_best_lam(cmaps):
        best_l, best_acc = 0.0, -1.0
        curve = {}
        for lam in lam_grid:
            ps = apply_a6_correction(oof_pairs, oof_a0_logits, cmaps, lam)
            acc = float(np.mean([((p >= 0.5) == y_oof).mean() for p in ps])) * 100.0
            curve[str(lam)] = round(acc, 2)
            if acc > best_acc + 1e-9:
                best_acc = acc
                best_l = lam
        return best_l, round(best_acc, 2), curve

    l_true, acc_true, curve_true = pick_best_lam(oof_cmap_true)
    l_nr, acc_nr, curve_nr = pick_best_lam(oof_cmap_nr)
    l_mis, acc_mis, curve_mis = pick_best_lam(oof_cmap_mis)

    # Also select calibrated soft-oracle lambda strictly on OOF inner CV
    h_true_diff = np.array([float(r["h1"] - r["h2"]) for r in oof_pairs], dtype=np.float64)
    best_lo, best_ao = 0.0, -1.0
    oracle_curve = {}
    for lam in lam_grid:
        ps = [1.0 / (1.0 + np.exp(-np.clip(z0 - lam * h_true_diff, -30.0, 30.0))) for z0 in oof_a0_logits]
        acc = float(np.mean([((p >= 0.5) == y_oof).mean() for p in ps])) * 100.0
        oracle_curve[str(lam)] = round(acc, 2)
        if acc > best_ao + 1e-9:
            best_ao = acc
            best_lo = lam

    a0_oof_acc = round(float(np.mean([((p >= 0.5) == y_oof).mean() for p in oof_a0_probs])) * 100.0, 2)
    res = {
        "tag": tag,
        "n_oof_pairs": len(oof_pairs),
        "a0_oof_acc": a0_oof_acc,
        "lambda_A6_trueLQ": l_true,
        "oof_acc_A6_trueLQ": acc_true,
        "curve_A6_trueLQ": curve_true,
        "lambda_A6_NR": l_nr,
        "oof_acc_A6_NR": acc_nr,
        "curve_A6_NR": curve_nr,
        "lambda_A6_misLQ": l_mis,
        "oof_acc_A6_misLQ": acc_mis,
        "curve_A6_misLQ": curve_mis,
        "lambda_soft_oracle": best_lo,
        "oof_acc_soft_oracle": round(best_ao, 2),
        "curve_soft_oracle": oracle_curve,
    }
    print(
        f"  [INNER_CV {tag:10s}] A0={a0_oof_acc:.2f} | A6_true(λ={l_true})={acc_true:.2f} "
        f"| A6_NR(λ={l_nr})={acc_nr:.2f} | A6_mis(λ={l_mis})={acc_mis:.2f} | SoftOracle(λ={best_lo})={best_ao:.2f}",
        flush=True,
    )
    return res


def run_protocol_full(proto_name, train_pairs, eval_pair_views, train_cands, eval_cand_views, cv_lambdas, data, device, zero_unseen_task=False, a6_score_cands=None):
    print(f"\n================ {proto_name} (tr_p={len(train_pairs)}, tr_c={len(train_cands)}) ================", flush=True)
    seen_tasks = {r["task"] for r in train_pairs}

    # Standardizers fit strictly on train split
    dv_tr = torch.stack([data["deg_t"][r["trial_id"]] for r in train_pairs], 0)
    deg_stats = (dv_tr.mean(0), dv_tr.std(0).clamp_min(1e-6))
    sim_stats = fit_sym_std21(clip_scalar_sim_pair(train_pairs, data["clip_f"], data["pix_v"]))
    ic_tr = torch.tensor([r["cand_idx"] for r in train_cands], dtype=torch.long)
    il_tr = torch.tensor([r["lq_true_idx"] for r in train_cands], dtype=torch.long)
    pi_tr = torch.tensor([r["pix_idx"] for r in train_cands], dtype=torch.long)
    s7_tr = clip_scalar_sim_single(ic_tr, il_tr, pi_tr, data["clip_f"], data["pix_v"])
    sim7_stats = (s7_tr.mean(0), s7_tr.std(0).clamp_min(1e-6))

    # 1. Train & Evaluate Hallucination Probes H-A0..H-A5 (needed for both probe metrics AND A6!)
    probe_modes = [
        "H_A0_CLIP_ML_NR",
        "H_A1_CLIP_ML_LQ_true",
        "H_A3_CLIP_ML_LQ_mis_train_eval",
        "H_A4_CLIP_ML_task_deg_stats",
        "H_A5_CLIP_ML_scalar_sim",
    ]
    probe_preds = {vn: {} for vn in eval_cand_views}
    # Map (trial_id, model) -> prob per seed across all candidates needed by eval_pair_views
    all_ev_cands = []
    seen_ck = set()
    source_cand_lists = list(eval_cand_views.values()) + ([a6_score_cands] if a6_score_cands is not None else [])
    for er in source_cand_lists:
        for cr in er:
            k = (cr["trial_id"], cr["model"])
            if k not in seen_ck:
                seen_ck.add(k)
                all_ev_cands.append(cr)
    a6_cmaps = {pm: [{} for _ in SEEDS] for pm in ("H_A0_CLIP_ML_NR", "H_A1_CLIP_ML_LQ_true", "H_A3_CLIP_ML_LQ_mis_train_eval")}

    for pm in probe_modes:
        tx, te, ty = build_cand_tensors(train_cands, pm, data, sim7_stats, deg_stats)
        ev_t = {
            vn: build_cand_tensors(er, pm, data, sim7_stats, deg_stats, zero_unseen_task, seen_tasks)
            for vn, er in eval_cand_views.items()
        }
        all_vx, all_ve, _ = build_cand_tensors(all_ev_cands, pm, data, sim7_stats, deg_stats, zero_unseen_task, seen_tasks)
        for vn in eval_cand_views:
            probe_preds[vn][pm] = []
        if pm == "H_A1_CLIP_ML_LQ_true":
            ev_t_c1 = {
                vn: build_cand_tensors(er, "H_A2_CLIP_ML_LQ_mis_eval", data, sim7_stats, deg_stats, zero_unseen_task, seen_tasks)
                for vn, er in eval_cand_views.items()
            }
            for vn in eval_cand_views:
                probe_preds[vn]["H_A2_CLIP_ML_LQ_mis_eval"] = []

        for si, seed in enumerate(SEEDS):
            mp = train_probe_model(tx, te, ty, seed, device)
            for vn in eval_cand_views:
                vx, ve, _ = ev_t[vn]
                probe_preds[vn][pm].append(predict_probe_probs(mp, vx, ve, device))
                if pm == "H_A1_CLIP_ML_LQ_true":
                    cx, ce, _ = ev_t_c1[vn]
                    probe_preds[vn]["H_A2_CLIP_ML_LQ_mis_eval"].append(predict_probe_probs(mp, cx, ce, device))
            if pm in a6_cmaps:
                pp_all = predict_probe_probs(mp, all_vx, all_ve, device)
                for cr, pv in zip(all_ev_cands, pp_all):
                    a6_cmaps[pm][si][(cr["trial_id"], cr["model"])] = float(pv)
            del mp

    # Summarize probes + paired cluster bootstrap on AUROC & AUPRC
    probe_out = {}
    probe_contrasts_list = [
        ("H_A1_vs_H_A0_NR", "H_A1_CLIP_ML_LQ_true", "H_A0_CLIP_ML_NR"),
        ("H_A1_vs_H_A2_mis_eval", "H_A1_CLIP_ML_LQ_true", "H_A2_CLIP_ML_LQ_mis_eval"),
        ("H_A1_vs_H_A3_mis_train_eval", "H_A1_CLIP_ML_LQ_true", "H_A3_CLIP_ML_LQ_mis_train_eval"),
        ("H_A1_vs_H_A4_task_deg", "H_A1_CLIP_ML_LQ_true", "H_A4_CLIP_ML_task_deg_stats"),
        ("H_A1_vs_H_A5_scalar_sim", "H_A1_CLIP_ML_LQ_true", "H_A5_CLIP_ML_scalar_sim"),
        ("H_A5_scalar_sim_vs_H_A0_NR", "H_A5_CLIP_ML_scalar_sim", "H_A0_CLIP_ML_NR"),
        ("H_A4_task_deg_vs_H_A0_NR", "H_A4_CLIP_ML_task_deg_stats", "H_A0_CLIP_ML_NR"),
        ("H_A3_mis_vs_H_A0_NR", "H_A3_CLIP_ML_LQ_mis_train_eval", "H_A0_CLIP_ML_NR"),
    ]
    for vn, er in eval_cand_views.items():
        y_ev = np.array([r["halluc"] for r in er], dtype=np.int64)
        arm_sum = {}
        per_task_sum = {}
        for pm in [
            "H_A0_CLIP_ML_NR",
            "H_A1_CLIP_ML_LQ_true",
            "H_A2_CLIP_ML_LQ_mis_eval",
            "H_A3_CLIP_ML_LQ_mis_train_eval",
            "H_A4_CLIP_ML_task_deg_stats",
            "H_A5_CLIP_ML_scalar_sim",
        ]:
            ms_list = [compute_probe_metrics(y_ev, p) for p in probe_preds[vn][pm]]
            agg = {"n_pos": ms_list[0]["n_pos"], "n_neg": ms_list[0]["n_neg"]}
            for k in ["auroc", "auprc", "yes_recall", "no_recall", "balanced_acc", "yes_f1", "mean_prob"]:
                vs = [d[k] for d in ms_list]
                agg[k] = {"mean": round(float(np.mean(vs)), 2 if k != "mean_prob" else 4), "std": round(float(np.std(vs, ddof=0)), 2 if k != "mean_prob" else 4)}
            arm_sum[pm] = agg
            print(
                f"  [PROBE {vn:18s}] {pm:32s} | AUROC={agg['auroc']['mean']:5.2f} AUPRC={agg['auprc']['mean']:5.2f} "
                f"yesR={agg['yes_recall']['mean']:5.2f} noR={agg['no_recall']['mean']:5.2f} meanP={agg['mean_prob']['mean']:.3f}",
                flush=True,
            )
            # Per-task breakdown for P3 forensics
            if proto_name == "P3_task_holdout":
                per_task_sum[pm] = {}
                p_ens = np.mean(probe_preds[vn][pm], axis=0)
                for task in sorted({r["task"] for r in er}):
                    t_idx = [i for i, r in enumerate(er) if r["task"] == task]
                    per_task_sum[pm][task] = compute_probe_metrics(y_ev[t_idx], p_ens[t_idx])

        p_cons = {}
        for cname, a_id, b_id in probe_contrasts_list:
            p_cons[cname] = paired_probe_bootstrap(er, probe_preds[vn][a_id], probe_preds[vn][b_id])
        probe_out[vn] = {
            "n_cands": len(er),
            "n_trials": len({r["trial_id"] for r in er}),
            "arms": arm_sum,
            "contrasts": p_cons,
            "per_task_forensics": per_task_sum if per_task_sum else None,
        }

    # 2. Train & Evaluate Pairwise Preference Arms A0..A5 + A6
    pair_arms = [
        ("A0_CLIP_ML_NR", "true"),
        ("A1_CLIP_ML_LQ_true", "true"),
        ("A3_CLIP_ML_LQ_mis_train_eval", "mis"),
        ("A4_CLIP_ML_task_deg_stats", "true"),
        ("A5_CLIP_ML_scalar_sim", "true"),
    ]
    pair_preds = {vn: {} for vn in eval_pair_views}
    a0_logits_views = {vn: [] for vn in eval_pair_views}

    for aid, tr_lq in pair_arms:
        xa, ea, xb, eb, ytr = build_pair_tensors(train_pairs, aid, data, sim_stats, deg_stats, lq_mode=tr_lq)
        ev_t = {
            vn: build_pair_tensors(er, aid, data, sim_stats, deg_stats, lq_mode=tr_lq, zero_unseen_task=zero_unseen_task, seen_tasks=seen_tasks)
            for vn, er in eval_pair_views.items()
        }
        for vn in eval_pair_views:
            pair_preds[vn][aid] = []
        if aid == "A1_CLIP_ML_LQ_true":
            ev_t_a2 = {
                vn: build_pair_tensors(er, "A2_CLIP_ML_LQ_mis_eval", data, sim_stats, deg_stats, lq_mode="mis", zero_unseen_task=zero_unseen_task, seen_tasks=seen_tasks)
                for vn, er in eval_pair_views.items()
            }
            for vn in eval_pair_views:
                pair_preds[vn]["A2_CLIP_ML_LQ_mis_eval"] = []

        for seed in SEEDS:
            m = train_pair_model(xa, ea, xb, eb, ytr, seed, device)
            for vn in eval_pair_views:
                vxa, vea, vxb, veb, _ = ev_t[vn]
                z, p = predict_sym_logits_and_probs(m, vxa, vea, vxb, veb, device)
                pair_preds[vn][aid].append(p)
                if aid == "A0_CLIP_ML_NR":
                    a0_logits_views[vn].append(z)
                if aid == "A1_CLIP_ML_LQ_true":
                    cxa, cea, cxb, ceb, _ = ev_t_a2[vn]
                    _, p2 = predict_sym_logits_and_probs(m, cxa, cea, cxb, ceb, device)
                    pair_preds[vn]["A2_CLIP_ML_LQ_mis_eval"].append(p2)
            del m

    # Apply A6 using strictly INNER_CV selected lambdas!
    for vn, er in eval_pair_views.items():
        pair_preds[vn]["A6_CLIP_NR_plus_halluc_trueLQ"] = apply_a6_correction(
            er, a0_logits_views[vn], a6_cmaps["H_A1_CLIP_ML_LQ_true"], cv_lambdas["lambda_A6_trueLQ"]
        )
        pair_preds[vn]["A6_ctrl_NR_probe"] = apply_a6_correction(
            er, a0_logits_views[vn], a6_cmaps["H_A0_CLIP_ML_NR"], cv_lambdas["lambda_A6_NR"]
        )
        pair_preds[vn]["A6_ctrl_misLQ_probe"] = apply_a6_correction(
            er, a0_logits_views[vn], a6_cmaps["H_A3_CLIP_ML_LQ_mis_train_eval"], cv_lambdas["lambda_A6_misLQ"]
        )

    pair_contrasts_list = [
        ("A1_vs_A0_NR", "A1_CLIP_ML_LQ_true", "A0_CLIP_ML_NR"),
        ("A1_vs_A2_mis_eval", "A1_CLIP_ML_LQ_true", "A2_CLIP_ML_LQ_mis_eval"),
        ("A1_vs_A3_mis_train_eval", "A1_CLIP_ML_LQ_true", "A3_CLIP_ML_LQ_mis_train_eval"),
        ("A1_vs_A4_task_deg", "A1_CLIP_ML_LQ_true", "A4_CLIP_ML_task_deg_stats"),
        ("A1_vs_A5_scalar_sim", "A1_CLIP_ML_LQ_true", "A5_CLIP_ML_scalar_sim"),
        ("A5_scalar_sim_vs_A0_NR", "A5_CLIP_ML_scalar_sim", "A0_CLIP_ML_NR"),
        ("A4_task_deg_vs_A0_NR", "A4_CLIP_ML_task_deg_stats", "A0_CLIP_ML_NR"),
        ("A6_trueLQ_vs_A0_NR", "A6_CLIP_NR_plus_halluc_trueLQ", "A0_CLIP_ML_NR"),
        ("A6_trueLQ_vs_A6_NR_probe", "A6_CLIP_NR_plus_halluc_trueLQ", "A6_ctrl_NR_probe"),
        ("A6_trueLQ_vs_A6_misLQ_probe", "A6_CLIP_NR_plus_halluc_trueLQ", "A6_ctrl_misLQ_probe"),
        ("A6_trueLQ_vs_A1_global_LQ", "A6_CLIP_NR_plus_halluc_trueLQ", "A1_CLIP_ML_LQ_true"),
    ]

    pair_out = {}
    for vn, er in eval_pair_views.items():
        arms_sum = {}
        for aid in [
            "A0_CLIP_ML_NR",
            "A1_CLIP_ML_LQ_true",
            "A2_CLIP_ML_LQ_mis_eval",
            "A3_CLIP_ML_LQ_mis_train_eval",
            "A4_CLIP_ML_task_deg_stats",
            "A5_CLIP_ML_scalar_sim",
            "A6_CLIP_NR_plus_halluc_trueLQ",
            "A6_ctrl_NR_probe",
            "A6_ctrl_misLQ_probe",
        ]:
            arms_sum[aid] = summarize_pair_seeds(er, pair_preds[vn][aid])
            s = arms_sum[aid]
            print(
                f"  [PAIR  {vn:18s}] {aid:32s} | all={s['overall']['mean']:5.2f}±{s['overall']['std']:4.2f} "
                f"trial={s['trial_macro']['mean']:5.2f} G1={s['subgroups']['G1_both_clean']['mean']:5.2f} "
                f"G2+G3={s['subgroups']['G2_plus_G3_asym']['mean']:5.2f}",
                flush=True,
            )
        cons = {}
        for cname, a_id, b_id in pair_contrasts_list:
            cons[cname] = {
                "all": paired_pair_bootstrap(er, pair_preds[vn][a_id], pair_preds[vn][b_id], None),
                "G1_both_clean": paired_pair_bootstrap(er, pair_preds[vn][a_id], pair_preds[vn][b_id], ["G1_both_clean"]),
                "G2_plus_G3_asym": paired_pair_bootstrap(
                    er, pair_preds[vn][a_id], pair_preds[vn][b_id], ["G2_only_A_halluc", "G3_only_B_halluc"]
                ),
            }
        oracle = compute_oracle_analysis(er, a0_logits_views[vn], pair_preds[vn]["A0_CLIP_ML_NR"], cv_lambdas["lambda_soft_oracle"])
        pair_out[vn] = {
            "n_pairs": len(er),
            "n_trials": len({r["trial_id"] for r in er}),
            "arms": arms_sum,
            "contrasts": cons,
            "offline_oracle_analysis": oracle,
        }
    return {"probes": probe_out, "pairs": pair_out, "inner_cv_selection": cv_lambdas}


def main():
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    data = load_q55a_data()
    q5_c = data["q5_c"]
    tr_set = data["train_set"]
    ev122 = data["eval_122_set"]
    held_algos = set(q5_c["protocols"]["P2_algo_holdout"]["held_out_lgms"]) | set(
        q5_c["protocols"]["P2_algo_holdout"]["held_out_specialists"]
    )
    held_tasks = set(q5_c["protocols"]["P3_task_holdout"]["held_out_tasks"])

    print("=== STEP 1: STRICT INNER-CV LAMBDA SELECTION INSIDE 256 TRAIN TRIALS ===", flush=True)
    cv_p1 = run_inner_cv_select_lambdas(data, device, lambda r: True, lambda r: True, "P1")
    cv_p2 = run_inner_cv_select_lambdas(
        data,
        device,
        lambda r: (r["model1"] not in held_algos and r["model2"] not in held_algos),
        lambda r: (r["model"] not in held_algos),
        "P2",
    )
    cv_p3 = run_inner_cv_select_lambdas(
        data,
        device,
        lambda r: (r["task"] not in held_tasks),
        lambda r: (r["task"] not in held_tasks),
        "P3",
    )

    all_p = data["pair_rows"]
    all_c = data["cand_rows"]

    # P1: 256 train -> 122 LoLv2-deduped primary eval (plus 125 parity check)
    p1_tr_p = [r for r in all_p if r["trial_id"] in tr_set]
    p1_ev_p122 = [r for r in all_p if r["trial_id"] in ev122]
    p1_tr_c = [r for r in all_c if r["trial_id"] in tr_set]
    p1_ev_c122 = [r for r in all_c if r["trial_id"] in ev122]

    # P2: Content-disjoint + Algorithm-disjoint on 122 deduped eval
    p2_tr_p = [r for r in p1_tr_p if r["model1"] not in held_algos and r["model2"] not in held_algos]
    p2_ev_any = [r for r in p1_ev_p122 if (r["model1"] in held_algos or r["model2"] in held_algos)]
    p2_ev_both = [r for r in p1_ev_p122 if (r["model1"] in held_algos and r["model2"] in held_algos)]
    p2_tr_c = [r for r in p1_tr_c if r["model"] not in held_algos]
    p2_ev_c = [r for r in p1_ev_c122 if r["model"] in held_algos]

    # P3: Content-disjoint + Task/Source-disjoint (note: Low_Light_Enhancement is held out -> zero LoLv2 cross-split in P3!)
    p3_tr_p = [r for r in p1_tr_p if r["task"] not in held_tasks]
    p3_ev_all = [r for r in all_p if r["task"] in held_tasks]
    p3_tr_c = [r for r in p1_tr_c if r["task"] not in held_tasks]
    p3_ev_c = [r for r in all_c if r["task"] in held_tasks]

    results = {
        "P1_content_holdout": run_protocol_full(
            "P1_content_holdout", p1_tr_p, {"eval_dedup_122": p1_ev_p122}, p1_tr_c, {"eval_dedup_122": p1_ev_c122}, cv_p1, data, device
        ),
        "P2_algo_holdout": run_protocol_full(
            "P2_algo_holdout",
            p2_tr_p,
            {"eval_any_unseen": p2_ev_any, "eval_both_unseen": p2_ev_both},
            p2_tr_c,
            {"eval_unseen_algos": p2_ev_c},
            cv_p2,
            data,
            device,
            a6_score_cands=p1_ev_c122,
        ),
        "P3_task_holdout": run_protocol_full(
            "P3_task_holdout",
            p3_tr_p,
            {"eval_4_unseen_tasks_all": p3_ev_all},
            p3_tr_c,
            {"eval_4_unseen_tasks_all": p3_ev_c},
            cv_p3,
            data,
            device,
            zero_unseen_task=True,
        ),
    }

    # Evaluate Q5.5-A -> Q5.5-B Eligibility Gate
    p2_pr = results["P2_algo_holdout"]["probes"]["eval_unseen_algos"]["contrasts"]
    p1_pa = results["P1_content_holdout"]["pairs"]["eval_dedup_122"]
    p2_pa_any = results["P2_algo_holdout"]["pairs"]["eval_any_unseen"]
    p2_pa_both = results["P2_algo_holdout"]["pairs"]["eval_both_unseen"]

    rule1_probe_p2 = (
        (p2_pr["H_A1_vs_H_A2_mis_eval"]["ci95_delta_auroc"][0] > 0 or p2_pr["H_A1_vs_H_A2_mis_eval"]["ci95_delta_auprc"][0] > 0)
        and (p2_pr["H_A1_vs_H_A3_mis_train_eval"]["ci95_delta_auroc"][0] > 0 or p2_pr["H_A1_vs_H_A3_mis_train_eval"]["ci95_delta_auprc"][0] > 0)
    )
    rule1_pair_p1 = (
        p1_pa["contrasts"]["A1_vs_A2_mis_eval"]["all"]["ci95_overall"][0] > 0
        and p1_pa["contrasts"]["A1_vs_A3_mis_train_eval"]["all"]["ci95_overall"][0] > 0
    )
    rule1_pass = bool(rule1_probe_p2 or rule1_pair_p1)

    p1_soft_or = p1_pa["offline_oracle_analysis"]["calibrated_soft_oracle_cv_lambda"]["all_contrast_vs_A0"]["diff_overall_pp"]
    p1_hard_or = p1_pa["offline_oracle_analysis"]["hard_clean_wins_oracle"]["delta_pp"]
    p2_soft_or = p2_pa_any["offline_oracle_analysis"]["calibrated_soft_oracle_cv_lambda"]["all_contrast_vs_A0"]["diff_overall_pp"]
    p2_hard_or = p2_pa_any["offline_oracle_analysis"]["hard_clean_wins_oracle"]["delta_pp"]
    rule2_pass = bool(max(p1_soft_or, p1_hard_or, p2_soft_or, p2_hard_or) >= 1.50)

    gate_eval = {
        "eligible_for_Q55B": bool(rule1_pass and rule2_pass),
        "rule_1_independent_trueLQ_correspondence": {
            "passed": rule1_pass,
            "probe_P2_A1_vs_A2_auroc_ci": p2_pr["H_A1_vs_H_A2_mis_eval"]["ci95_delta_auroc"],
            "probe_P2_A1_vs_A2_auprc_ci": p2_pr["H_A1_vs_H_A2_mis_eval"]["ci95_delta_auprc"],
            "probe_P2_A1_vs_A3_auroc_ci": p2_pr["H_A1_vs_H_A3_mis_train_eval"]["ci95_delta_auroc"],
            "probe_P2_A1_vs_A3_auprc_ci": p2_pr["H_A1_vs_H_A3_mis_train_eval"]["ci95_delta_auprc"],
            "pair_P1_A1_vs_A2_ci": p1_pa["contrasts"]["A1_vs_A2_mis_eval"]["all"]["ci95_overall"],
            "pair_P1_A1_vs_A3_ci": p1_pa["contrasts"]["A1_vs_A3_mis_train_eval"]["all"]["ci95_overall"],
        },
        "rule_2_sufficient_ranking_opportunity_ge_1.5pp": {
            "passed": rule2_pass,
            "P1_hard_oracle_delta_pp": p1_hard_or,
            "P1_soft_oracle_delta_pp": p1_soft_or,
            "P2_any_hard_oracle_delta_pp": p2_hard_or,
            "P2_any_soft_oracle_delta_pp": p2_soft_or,
            "P2_both_soft_oracle_delta_pp": p2_pa_both["offline_oracle_analysis"]["calibrated_soft_oracle_cv_lambda"]["all_contrast_vs_A0"]["diff_overall_pp"],
        },
    }

    out = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "q55_contract_sha256": data["q55_c"]["contract_sha256_excluding_self"],
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "results": results,
        "q55a_to_q55b_gate": gate_eval,
    }
    (RUN_DIR / "Q55A_SUMMARY.json").write_text(json.dumps(out, indent=2))
    print("\n================ Q5.5-A -> Q5.5-B ELIGIBILITY GATE ================")
    print(json.dumps(gate_eval, indent=2), flush=True)


if __name__ == "__main__":
    main()
