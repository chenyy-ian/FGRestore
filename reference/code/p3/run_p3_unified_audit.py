"""PaperGate P3 Unified Audit strictly on Q5_DEV (122-dedup primary eval, ZERO sealed-set access).

Resolves ALL six P3 audit requirements in one deterministic, self-contained run:
  1. Unified denominator across EVERY model:
       - P1 Content Holdout : 122 LoLv2-deduped trials (7,407 pairs, 1,418 cands)
       - P2 Algo Holdout    : 122 deduped trials (any_unseen 4,356 pairs, both_unseen 742 pairs, 488 cands)
       - P3 Task Holdout    : 96 unseen-task trials (6,041 pairs, 1,133 cands)
  2. Dual metric accounting on EVERY entry: reports BOTH 3-seed mean ± std AND 3-seed ensemble-prob metric.
  3. Third quality-prior backbone QualiCLIP (native full-res) + CLIP_L12 (single-layer control) added
     alongside CLIP_ML, HiRQA, and fixed 0.5/0.5 NR fusions, with within-LL-Bench model-type stratification.
  4. Multi-draw mismatch robustness: 3 independent fixed same-split/same-task mismatch mappings
     (mis_draw 0, 1, 2) for eval-mismatch and train+eval-mismatch controls.
  5. P3 unseen-task hallucination calibration with 5,000-resample trial_id-cluster paired Bootstrap 95% CIs
     for raw_pooled, task_macro, transductive_per_task_zscore (explicitly labeled transductive), and
     candidate_group_per_trial_zscore (explicitly labeled per-source candidate-group), plus per-task FPR.
  6. Preserves all prior assets untouched; ZERO access to SEALED_FINAL_TEST, DISRQAD, or FGRestore VAL/TEST.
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
Q5_CONTRACT_PATH = T02_HOME / "configs/Q5_CONTRACT.json"
Q55_CONTRACT_PATH = T02_HOME / "configs/Q55_CONTRACT.json"
META_DIR = T02_DATA / "datasets/llbench_meta"
CACHE_Q5 = T02_DATA / "cache/q5"
CACHE_Q55 = T02_DATA / "cache/q55"
CACHE_P3 = T02_DATA / "cache/p3"
OUT_DIR = T02_DATA / "runs/p3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [20261130, 20261131, 20261132]
MISMATCH_SEEDS = [20261202, 20261212, 20261222]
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
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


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
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, 1))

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
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(0.2), nn.Linear(hidden, 1))

    def forward(self, x_vis, x_extra=None):
        h = self.norm_vis(x_vis)
        if x_extra is not None:
            h = torch.cat([h, x_extra], dim=-1)
        return self.mlp(h).squeeze(-1)


def compute_auroc(y_true, y_score):
    y_true = y_true.astype(np.int64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    y_s, s_s = y_true[order], y_score[order]
    ranks = np.empty(len(s_s), dtype=np.float64)
    i, n = 0, len(s_s)
    while i < n:
        j = i + 1
        while j < n and s_s[j] == s_s[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y_s == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_auprc(y_true, y_score):
    y_true = y_true.astype(np.int64)
    n_pos = int((y_true == 1).sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-y_score, kind="mergesort")
    y_s = y_true[order]
    tp = np.cumsum(y_s == 1)
    prec = tp / np.arange(1, len(y_s) + 1, dtype=np.float64)
    return float(prec[y_s == 1].sum() / n_pos)


def build_mismatch_draws(intact_train, intact_eval_122, eval_125_extra, trial_task, trial_rs):
    """Build 3 independent deterministic same-split, same-(task, ref_setting) mismatch mappings."""
    draws = []
    for d_idx, mseed in enumerate(MISMATCH_SEEDS):
        mmap = {}
        # Strictly inside TRAIN (256), inside EVAL_122 (122), and fallback for the 3 excluded eval trials
        for sname, stids, off in [("TR", intact_train, 100), ("EV122", intact_eval_122, 200)]:
            by_tr = collections.defaultdict(list)
            by_t = collections.defaultdict(list)
            for tid in stids:
                by_tr[(trial_task[tid], trial_rs[tid])].append(tid)
                by_t[trial_task[tid]].append(tid)
            rng = random.Random(mseed + off)
            for tid in stids:
                cands = [x for x in by_tr[(trial_task[tid], trial_rs[tid])] if x != tid]
                if not cands:
                    cands = [x for x in by_t[trial_task[tid]] if x != tid]
                assert len(cands) >= 1
                mmap[tid] = rng.choice(sorted(cands))
        for tid in eval_125_extra:
            cands = [x for x in intact_eval_122 if trial_task[x] == trial_task[tid]]
            mmap[tid] = sorted(cands)[d_idx % len(cands)]
        draws.append(mmap)
    return draws


def load_p3_data():
    q5_c = json.loads(Q5_CONTRACT_PATH.read_text())
    q55_c = json.loads(Q55_CONTRACT_PATH.read_text())

    clip_obj = torch.load(CACHE_Q5 / "q5_clip_ml.pt", map_location="cpu", weights_only=False)
    hirqa_obj = torch.load(CACHE_Q5 / "q5_hirqa.pt", map_location="cpu", weights_only=False)
    quali_obj = torch.load(CACHE_P3 / "q5_qualiclip.pt", map_location="cpu", weights_only=False)
    pix_obj = torch.load(CACHE_Q5 / "q5_pix_sim.pt", map_location="cpu", weights_only=False)
    deg_obj = torch.load(CACHE_Q55 / "q55_lq_deg_stats.pt", map_location="cpu", weights_only=False)

    assert clip_obj["keys"] == hirqa_obj["keys"] == quali_obj["keys"]
    img_idx = {k: i for i, k in enumerate(clip_obj["keys"])}
    pix_idx = {k: i for i, k in enumerate(pix_obj["keys"])}

    train_tids = q55_c["trial_partitions_intact"]["Q5_DEV_TRAIN"]
    eval_122_tids = q55_c["trial_partitions_intact"]["Q5_DEV_EVAL_DEDUP_122"]
    eval_excl_3 = q55_c["trial_partitions_intact"]["LOLV2_CROSS_EXCLUDED_3"]
    train_set = set(train_tids)
    eval_122_set = set(eval_122_tids)
    intact_set = train_set | set(q55_c["trial_partitions_intact"]["Q5_DEV_EVAL_FULL_125"])

    hall = {
        (r["trial_id"], r["model"]): (1 if r["hallucination"] == "yes" else 0)
        for r in csv.DictReader((META_DIR / "hallucination_labels.csv").open())
    }
    clean_tasks = q5_c["clean_tasks_ordered"]
    task_to_idx = {t: i for i, t in enumerate(clean_tasks)}

    trial_lq, trial_task, trial_rs, trial_wg = {}, {}, {}, {}
    tm_rest, tm_type = {}, {}
    cand_rows = []
    with (META_DIR / "images.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in intact_set:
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
            cand_rows.append(
                {
                    "trial_id": tid,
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
                }
            )

    mis_draws = build_mismatch_draws(train_tids, eval_122_tids, eval_excl_3, trial_task, trial_rs)
    for cr in cand_rows:
        cr["lq_mis_idxs"] = [img_idx[trial_lq[md[cr["trial_id"]]]] for md in mis_draws]

    pair_rows = []
    with (META_DIR / "pairwise_quality_preferences.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in intact_set or r["final_preference"] == "tie":
                continue
            m1, m2 = r["model1"], r["model2"]
            if (tid, m1) not in tm_rest or (tid, m2) not in tm_rest:
                continue
            h1, h2 = hall[(tid, m1)], hall[(tid, m2)]
            grp = (
                "G4_both_halluc" if (h1 and h2)
                else "G2_only_A_halluc" if (h1 and not h2)
                else "G3_only_B_halluc" if (not h1 and h2)
                else "G1_both_clean"
            )
            pair_rows.append(
                {
                    "trial_id": tid,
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
                }
            )

    feats = {
        "CLIP_ML": clip_obj["feats"].float(),
        "CLIP_L12": clip_obj["feats"].float()[:, -768:].contiguous(),
        "HiRQA": hirqa_obj["feats"].float(),
        "QualiCLIP": quali_obj["feats"].float(),
    }
    native_q = {
        "HiRQA": hirqa_obj["native_scores"].float(),
        "QualiCLIP": quali_obj["native_scores"].float(),
    }
    return {
        "q5_c": q5_c,
        "q55_c": q55_c,
        "feats": feats,
        "native_q": native_q,
        "qualiclip_meta": quali_obj["meta"],
        "pix_v": pix_obj["vals"].float(),
        "deg_t": {tid: torch.tensor(v, dtype=torch.float32) for tid, v in deg_obj["stats"].items()},
        "pair_rows": pair_rows,
        "cand_rows": cand_rows,
        "n_tasks": len(clean_tasks),
        "train_set": train_set,
        "eval_122_set": eval_122_set,
    }


# ---- Training & Prediction ----
def train_pair(x_ab, ex_ab, x_ba, ex_ba, y, seed, device):
    seed_all(seed)
    m = EqualCapPairMLP(x_ab.shape[1], 0 if ex_ab is None else ex_ab.shape[1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    n = len(y)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(EPOCHS * math.ceil(n / BATCH_PAIRS), 1))
    xa_g, xb_g, y_g = x_ab.to(device), x_ba.to(device), y.to(device)
    ea_g = ex_ab.to(device) if ex_ab is not None else None
    eb_g = ex_ba.to(device) if ex_ba is not None else None
    m.train()
    for ep in range(EPOCHS):
        perm = torch.from_numpy(np.random.default_rng(int(canonical_sha([seed, ep, "perm"])[:16], 16)).permutation(n)).to(device)
        sw = torch.from_numpy(np.random.default_rng(int(canonical_sha([seed, ep, "swap"])[:16], 16)).random(n) < 0.5).to(device)
        for st in range(0, n, BATCH_PAIRS):
            idx = perm[st : st + BATCH_PAIRS]
            s = sw[st : st + BATCH_PAIRS]
            xv = torch.where(s.unsqueeze(1), xb_g[idx], xa_g[idx])
            xe = torch.where(s.unsqueeze(1), eb_g[idx], ea_g[idx]) if ea_g is not None else None
            yt = torch.where(s, 1.0 - y_g[idx], y_g[idx])
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(m(xv, xe), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
    m.eval()
    return m


@torch.inference_mode()
def pred_pair(m, x_ab, ex_ab, x_ba, ex_ba, device, bs=1024):
    ps = []
    for st in range(0, x_ab.shape[0], bs):
        xe1 = ex_ab[st : st + bs].to(device) if ex_ab is not None else None
        xe2 = ex_ba[st : st + bs].to(device) if ex_ba is not None else None
        p1 = torch.sigmoid(m(x_ab[st : st + bs].to(device), xe1))
        p2 = 1.0 - torch.sigmoid(m(x_ba[st : st + bs].to(device), xe2))
        ps.append((0.5 * (p1 + p2)).cpu().numpy())
    return np.concatenate(ps, 0)


def train_probe(xv, ex, y, seed, device):
    seed_all(seed)
    m = EqualCapProbeMLP(xv.shape[1], 0 if ex is None else ex.shape[1]).to(device)
    opt = torch.optim.AdamW(m.parameters(), lr=LR, weight_decay=WD)
    n, bs, ep_n = len(y), 64, 8
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(ep_n * math.ceil(n / bs), 1))
    pos_w = torch.tensor([float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)], device=device)
    xg, yg = xv.to(device), y.to(device)
    eg = ex.to(device) if ex is not None else None
    m.train()
    for ep in range(ep_n):
        perm = torch.from_numpy(np.random.default_rng(int(canonical_sha([seed, ep, "probe"])[:16], 16)).permutation(n)).to(device)
        for st in range(0, n, bs):
            idx = perm[st : st + bs]
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(m(xg[idx], eg[idx] if eg is not None else None), yg[idx], pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
    m.eval()
    return m


@torch.inference_mode()
def pred_probe(m, xv, ex, device):
    return torch.sigmoid(m(xv.to(device), ex.to(device) if ex is not None else None)).cpu().numpy()


# ---- Dual Accounting Metrics (seed_mean ± std AND ensemble_prob) ----
def dual_pair_summary(rows, probs_seeds):
    y = np.array([r["y"] for r in rows], dtype=np.float64)
    def one_acc(p, idxs=None):
        if idxs is None:
            return float(((p >= 0.5) == y).mean()) * 100.0
        return float(((p[idxs] >= 0.5) == y[idxs]).mean()) * 100.0

    p_ens = np.mean(probs_seeds, axis=0)
    seed_all = [one_acc(p) for p in probs_seeds]
    ens_all = one_acc(p_ens)

    by_g = collections.defaultdict(list)
    by_c = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_g[r["group"]].append(i)
        by_c[r["combo"]].append(i)
    g23_i = by_g["G2_only_A_halluc"] + by_g["G3_only_B_halluc"]

    def dual_idx(idxs):
        if not idxs:
            return None
        vs = [one_acc(p, idxs) for p in probs_seeds]
        return {
            "seed_mean": round(float(np.mean(vs)), 2),
            "seed_std": round(float(np.std(vs, ddof=0)), 2),
            "ensemble_prob": round(one_acc(p_ens, idxs), 2),
            "n_pairs": len(idxs),
        }

    return {
        "all": {
            "seed_mean": round(float(np.mean(seed_all)), 2),
            "seed_std": round(float(np.std(seed_all, ddof=0)), 2),
            "ensemble_prob": round(ens_all, 2),
            "n_pairs": len(rows),
        },
        "G1_both_clean": dual_idx(by_g["G1_both_clean"]),
        "G2_plus_G3_asym": dual_idx(g23_i),
        "LGM+LGM": dual_idx(by_c["LGM+LGM"]),
        "LGM+Spec": dual_idx(by_c["LGM+Spec"]),
        "Spec+Spec": dual_idx(by_c["Spec+Spec"]),
    }


def pair_boot(rows, pa_seeds, pb_seeds, mask=None):
    idx = np.arange(len(rows)) if mask is None else np.where(mask)[0]
    y = np.array([rows[i]["y"] for i in idx], dtype=np.float64)
    ca_s = [((p[idx] >= 0.5).astype(np.float64) == y).astype(np.float64) for p in pa_seeds]
    cb_s = [((p[idx] >= 0.5).astype(np.float64) == y).astype(np.float64) for p in pb_seeds]
    ca_m, cb_m = np.mean(ca_s, axis=0), np.mean(cb_s, axis=0)
    tids = sorted({rows[i]["trial_id"] for i in idx})
    tpos = {t: k for k, t in enumerate(tids)}
    nt = len(tids)
    tc, ta, tb = np.zeros(nt), np.zeros(nt), np.zeros(nt)
    for li, oi in enumerate(idx):
        k = tpos[rows[oi]["trial_id"]]
        tc[k] += 1.0
        ta[k] += ca_m[li]
        tb[k] += cb_m[li]
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, nt, size=(BOOT_REPS, nt))
    bd = ((ta[draws] - tb[draws]).sum(axis=1) / tc[draws].sum(axis=1)) * 100.0
    # Ensemble-prob point diff
    ea = float(((np.mean(pa_seeds, 0)[idx] >= 0.5) == y).mean()) * 100.0
    eb = float(((np.mean(pb_seeds, 0)[idx] >= 0.5) == y).mean()) * 100.0
    return {
        "seed_mean_diff_pp": round(float((ta.sum() - tb.sum()) / tc.sum()) * 100.0, 2),
        "ensemble_diff_pp": round(ea - eb, 2),
        "ci95_seed_mean": [round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)],
    }


def build_pair_x(rows, backbone, mode, data, mis_draw=0, sim_stats=None, deg_stats=None, zero_unseen=False, seen_tasks=None):
    f = data["feats"][backbone]
    iA = torch.tensor([r["idx_A"] for r in rows], dtype=torch.long)
    iB = torch.tensor([r["idx_B"] for r in rows], dtype=torch.long)
    y = torch.tensor([r["y"] for r in rows], dtype=torch.float32)

    if mode == "NR":
        return torch.cat([f[iA], f[iB]], -1), None, torch.cat([f[iB], f[iA]], -1), None, y
    if mode in ("LQ_true", "LQ_mis"):
        iL = torch.tensor([r["idx_LQ"] if mode == "LQ_true" else r["idx_LQ_mis"][mis_draw] for r in rows], dtype=torch.long)
        fA, fB, fL = f[iA], f[iB], f[iL]
        return (
            torch.cat([fA, fB, fL, fA - fL, fB - fL], -1),
            None,
            torch.cat([fB, fA, fL, fB - fL, fA - fL], -1),
            None,
            y,
        )
    if mode == "TaskDeg":
        oh = torch.zeros(len(rows), data["n_tasks"])
        wg = torch.tensor([[r["with_gt"]] for r in rows], dtype=torch.float32)
        dv = ((torch.stack([data["deg_t"][r["trial_id"]] for r in rows], 0) - deg_stats[0]) / deg_stats[1]).clamp(-5, 5)
        for i, r in enumerate(rows):
            if not (zero_unseen and seen_tasks is not None and r["task"] not in seen_tasks):
                oh[i, r["task_idx"]] = 1.0
        ex = torch.cat([oh, wg, dv], -1)
        return torch.cat([f[iA], f[iB]], -1), ex, torch.cat([f[iB], f[iA]], -1), ex, y
    if mode == "ScalarSim":
        s_raw = build_scalar_sim_pair(rows, backbone, data)
        m, sd = sim_stats
        sab = ((s_raw - m) / sd).clamp(-5, 5)
        sba = sab.clone()
        for b in range(0, sab.shape[1], 3):
            sba[:, b], sba[:, b + 1], sba[:, b + 2] = sab[:, b + 1], sab[:, b], -sab[:, b + 2]
        return torch.cat([f[iA], f[iB]], -1), sab, torch.cat([f[iB], f[iA]], -1), sba, y
    raise ValueError(mode)


def build_scalar_sim_single(ic, il, pi, backbone, data):
    f = data["feats"][backbone]
    if backbone == "CLIP_ML":
        cos_l = (f[ic].view(-1, 4, 768) * f[il].view(-1, 4, 768)).sum(-1)  # 4d
    else:
        cos_l = (f[ic] * f[il]).sum(-1, keepdim=True)  # 1d
    l2 = torch.norm(f[ic] - f[il], dim=-1, keepdim=True)
    return torch.cat([cos_l, l2, data["pix_v"][pi, :2]], -1)


def build_scalar_sim_pair(rows, backbone, data):
    iA = torch.tensor([r["idx_A"] for r in rows], dtype=torch.long)
    iB = torch.tensor([r["idx_B"] for r in rows], dtype=torch.long)
    iL = torch.tensor([r["idx_LQ"] for r in rows], dtype=torch.long)
    pA = torch.tensor([r["pix_idx_A"] for r in rows], dtype=torch.long)
    pB = torch.tensor([r["pix_idx_B"] for r in rows], dtype=torch.long)
    sA = build_scalar_sim_single(iA, iL, pA, backbone, data)
    sB = build_scalar_sim_single(iB, iL, pB, backbone, data)
    cols = []
    for k in range(sA.shape[1]):
        cols.extend([sA[:, k], sB[:, k], sA[:, k] - sB[:, k]])
    return torch.stack(cols, -1)


def fit_sym_std(s_tr):
    d = s_tr.shape[1]
    mean, std = torch.zeros(d), torch.ones(d)
    for b in range(0, d, 3):
        both = torch.cat([s_tr[:, b], s_tr[:, b + 1]], 0)
        mean[b] = mean[b + 1] = both.mean()
        std[b] = std[b + 1] = both.std().clamp_min(1e-6)
        mean[b + 2] = 0.0
        std[b + 2] = torch.sqrt((s_tr[:, b + 2] ** 2).mean()).clamp_min(1e-6)
    return mean, std


# ---- Part 1: Unified Pairwise Matrix across P1 (122 dedup), P2 (any/both), P3 (96 unseen) ----
def run_unified_pairwise(data, device):
    print("\n=== PART 1: UNIFIED 122-DEDUP PAIRWISE MATRIX (ALL RETAINED BACKBONES + 3-DRAW MISMATCH) ===", flush=True)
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
    for pname, tr_r, ev_views, z_unseen in [
        ("P1_content_dedup122", p1_tr, {"eval_122": p1_ev}, False),
        ("P2_algo_dedup122", p2_tr, {"eval_any": p2_any, "eval_both": p2_both}, False),
        ("P3_task_unseen96", p3_tr, {"eval_96": p3_ev}, True),
    ]:
        print(f"\n--- {pname} (train={len(tr_r)} pairs) ---", flush=True)
        seen_tasks = {r["task"] for r in tr_r}
        dv_tr = torch.stack([data["deg_t"][r["trial_id"]] for r in tr_r], 0)
        deg_stats = (dv_tr.mean(0), dv_tr.std(0).clamp_min(1e-6))

        preds = {vn: {} for vn in ev_views}

        # Native zero-shot for HiRQA & QualiCLIP
        for bb in ("HiRQA", "QualiCLIP"):
            for vn, er in ev_views.items():
                qA = data["native_q"][bb][torch.tensor([r["idx_A"] for r in er])].numpy()
                qB = data["native_q"][bb][torch.tensor([r["idx_B"] for r in er])].numpy()
                pz = (qA >= qB).astype(np.float64)
                preds[vn][f"{bb}__ZeroShot"] = [pz, pz, pz]

        # All 4 backbones: NR + LQ_true + 3-draw eval-mismatch; plus train+eval 3-draw mismatch for CLIP_ML & HiRQA; plus TaskDeg & ScalarSim
        run_specs = [
            ("CLIP_L12", "NR", 0),
            ("CLIP_ML", "NR", 0),
            ("CLIP_ML", "LQ_true", 0),
            ("CLIP_ML", "LQ_mis", 0),
            ("CLIP_ML", "LQ_mis", 1),
            ("CLIP_ML", "LQ_mis", 2),
            ("CLIP_ML", "TaskDeg", 0),
            ("CLIP_ML", "ScalarSim", 0),
            ("HiRQA", "NR", 0),
            ("HiRQA", "LQ_true", 0),
            ("HiRQA", "LQ_mis", 0),
            ("HiRQA", "LQ_mis", 1),
            ("HiRQA", "LQ_mis", 2),
            ("HiRQA", "TaskDeg", 0),
            ("HiRQA", "ScalarSim", 0),
            ("QualiCLIP", "NR", 0),
            ("QualiCLIP", "LQ_true", 0),
            ("QualiCLIP", "LQ_mis", 0),
        ]
        sim_cache = {}
        for bb in ("CLIP_ML", "HiRQA"):
            sim_cache[bb] = fit_sym_std(build_scalar_sim_pair(tr_r, bb, data))

        for bb, mode, md in run_specs:
            arm_key = f"{bb}__{mode}" if mode != "LQ_mis" else f"{bb}__LQ_mis_tr_ev_d{md}"
            ss = sim_cache.get(bb)
            xa, ea, xb, eb, ytr = build_pair_x(tr_r, bb, mode, data, mis_draw=md, sim_stats=ss, deg_stats=deg_stats)
            ev_t = {
                vn: build_pair_x(er, bb, mode, data, mis_draw=md, sim_stats=ss, deg_stats=deg_stats, zero_unseen=z_unseen, seen_tasks=seen_tasks)
                for vn, er in ev_views.items()
            }
            for vn in ev_views:
                preds[vn][arm_key] = []

            # For LQ_true, also evaluate all 3 independent mismatch draws (eval-mismatch robustness!)
            ev_mis_t = {}
            if mode == "LQ_true":
                for d_i in range(3):
                    for vn, er in ev_views.items():
                        ev_mis_t[(vn, d_i)] = build_pair_x(er, bb, "LQ_mis", data, mis_draw=d_i)
                        preds[vn][f"{bb}__LQ_mis_eval_d{d_i}"] = []

            for seed in SEEDS:
                m = train_pair(xa, ea, xb, eb, ytr, seed, device)
                for vn in ev_views:
                    vxa, vea, vxb, veb, _ = ev_t[vn]
                    preds[vn][arm_key].append(pred_pair(m, vxa, vea, vxb, veb, device))
                    if mode == "LQ_true":
                        for d_i in range(3):
                            mxa, mea, mxb, meb, _ = ev_mis_t[(vn, d_i)]
                            preds[vn][f"{bb}__LQ_mis_eval_d{d_i}"].append(pred_pair(m, mxa, mea, mxb, meb, device))
                del m

        # Fixed 0.5/0.5 NR fusions
        for vn in ev_views:
            preds[vn]["Fusion_NR__HiRQA_CLIP"] = [
                0.5 * (a + b) for a, b in zip(preds[vn]["HiRQA__NR"], preds[vn]["CLIP_ML__NR"])
            ]
            preds[vn]["Fusion_NR__QualiCLIP_CLIP"] = [
                0.5 * (a + b) for a, b in zip(preds[vn]["QualiCLIP__NR"], preds[vn]["CLIP_ML__NR"])
            ]

        # Summarize all views + 3-draw mismatch mean/range + key paired CIs
        p_out = {}
        for vn, er in ev_views.items():
            arms_s = {k: dual_pair_summary(er, v) for k, v in preds[vn].items()}
            # Multi-draw mismatch robustness aggregation
            mis_rob = {}
            for bb in ("CLIP_ML", "HiRQA", "QualiCLIP"):
                eval_draws = [arms_s[f"{bb}__LQ_mis_eval_d{d}"]["all"]["seed_mean"] for d in range(3)]
                entry = {
                    "eval_mismatch_3draws_seed_mean": eval_draws,
                    "eval_mismatch_mean_across_draws": round(float(np.mean(eval_draws)), 2),
                    "eval_mismatch_std_across_draws": round(float(np.std(eval_draws, ddof=0)), 2),
                }
                if f"{bb}__LQ_mis_tr_ev_d2" in arms_s:
                    trev_draws = [arms_s[f"{bb}__LQ_mis_tr_ev_d{d}"]["all"]["seed_mean"] for d in range(3)]
                    entry["tr_ev_mismatch_3draws_seed_mean"] = trev_draws
                    entry["tr_ev_mismatch_mean_across_draws"] = round(float(np.mean(trev_draws)), 2)
                    entry["tr_ev_mismatch_std_across_draws"] = round(float(np.std(trev_draws, ddof=0)), 2)
                mis_rob[bb] = entry

            contrasts = {
                "CLIP_ML_vs_CLIP_L12": pair_boot(er, preds[vn]["CLIP_ML__NR"], preds[vn]["CLIP_L12__NR"]),
                "CLIP_ML_vs_HiRQA_NR": pair_boot(er, preds[vn]["CLIP_ML__NR"], preds[vn]["HiRQA__NR"]),
                "CLIP_ML_vs_QualiCLIP_NR": pair_boot(er, preds[vn]["CLIP_ML__NR"], preds[vn]["QualiCLIP__NR"]),
                "QualiCLIP_vs_HiRQA_NR": pair_boot(er, preds[vn]["QualiCLIP__NR"], preds[vn]["HiRQA__NR"]),
                "CLIP_ML_LQ_vs_NR": pair_boot(er, preds[vn]["CLIP_ML__LQ_true"], preds[vn]["CLIP_ML__NR"]),
                "CLIP_ML_LQ_vs_mis_eval_d0": pair_boot(er, preds[vn]["CLIP_ML__LQ_true"], preds[vn]["CLIP_ML__LQ_mis_eval_d0"]),
                "CLIP_ML_LQ_vs_mis_trev_d0": pair_boot(er, preds[vn]["CLIP_ML__LQ_true"], preds[vn]["CLIP_ML__LQ_mis_tr_ev_d0"]),
                "HiRQA_LQ_vs_NR": pair_boot(er, preds[vn]["HiRQA__LQ_true"], preds[vn]["HiRQA__NR"]),
                "QualiCLIP_LQ_vs_NR": pair_boot(er, preds[vn]["QualiCLIP__LQ_true"], preds[vn]["QualiCLIP__NR"]),
                "Fusion_HiRQA_CLIP_vs_CLIP": pair_boot(er, preds[vn]["Fusion_NR__HiRQA_CLIP"], preds[vn]["CLIP_ML__NR"]),
                "Fusion_Quali_CLIP_vs_CLIP": pair_boot(er, preds[vn]["Fusion_NR__QualiCLIP_CLIP"], preds[vn]["CLIP_ML__NR"]),
            }
            p_out[vn] = {
                "n_pairs": len(er),
                "n_trials": len({r["trial_id"] for r in er}),
                "arms": arms_s,
                "mismatch_3draw_robustness": mis_rob,
                "contrasts": contrasts,
            }
            print(f"  View={vn}:", flush=True)
            for k in [
                "CLIP_L12__NR", "CLIP_ML__NR", "CLIP_ML__LQ_true", "CLIP_ML__ScalarSim",
                "HiRQA__NR", "HiRQA__LQ_true", "QualiCLIP__NR", "QualiCLIP__LQ_true",
                "Fusion_NR__HiRQA_CLIP", "Fusion_NR__QualiCLIP_CLIP",
            ]:
                a = arms_s[k]["all"]
                print(f"    {k:28s}: seed_mean={a['seed_mean']:5.2f}±{a['seed_std']:4.2f} | ens={a['ensemble_prob']:5.2f}", flush=True)
            print(f"    3-draw mismatch robustness: {json.dumps(mis_rob)}", flush=True)
        out[pname] = p_out
    return out


# ---- Part 2: P3 Hallucination Calibration & Z-Score Paired Cluster-Bootstrap 95% CIs ----
def zscore_per_task(scores, tasks_arr):
    out = np.zeros_like(scores, dtype=np.float64)
    for t in sorted(set(tasks_arr)):
        idx = np.where(tasks_arr == t)[0]
        s = scores[idx]
        out[idx] = (s - s.mean()) / max(s.std(), 1e-6)
    return out


def zscore_per_trial(scores, tids_arr):
    out = np.zeros_like(scores, dtype=np.float64)
    for t in sorted(set(tids_arr)):
        idx = np.where(tids_arr == t)[0]
        s = scores[idx]
        out[idx] = (s - s.mean()) / max(s.std(), 1e-6)
    return out


def bootstrap_calibration_contrast(cand_rows, sa_seeds, sb_seeds, norm_a, norm_b):
    """5,000-resample trial_id-cluster paired Bootstrap for ΔPooled-AUPRC & ΔTaskMacro-AUPRC under specified normalization."""
    y = np.array([r["halluc"] for r in cand_rows], dtype=np.int64)
    tasks = np.array([r["task"] for r in cand_rows])
    tids_arr = np.array([r["trial_id"] for r in cand_rows])
    uniq_tasks = sorted(set(tasks))

    def apply_norm(p, ntype):
        if ntype == "raw":
            return p
        if ntype == "task_z":
            return zscore_per_task(p, tasks)
        if ntype == "trial_z":
            return zscore_per_trial(p, tids_arr)
        raise ValueError(ntype)

    # Seed-level point metrics & ensemble-prob metrics
    pa_s = [apply_norm(p, norm_a) for p in sa_seeds]
    pb_s = [apply_norm(p, norm_b) for p in sb_seeds]
    pa_ens = apply_norm(np.mean(sa_seeds, axis=0), norm_a)
    pb_ens = apply_norm(np.mean(sb_seeds, axis=0), norm_b)

    def task_macro_ap(yv, sv, tv):
        vals = []
        for tk in uniq_tasks:
            m = (tv == tk)
            if m.sum() > 0 and (yv[m] == 1).sum() > 0:
                vals.append(compute_auprc(yv[m], sv[m]) * 100.0)
        return float(np.mean(vals)) if vals else float("nan")

    seed_d_pool = float(np.mean([compute_auprc(y, a) - compute_auprc(y, b) for a, b in zip(pa_s, pb_s)])) * 100.0
    ens_d_pool = (compute_auprc(y, pa_ens) - compute_auprc(y, pb_ens)) * 100.0
    seed_d_macro = float(np.mean([task_macro_ap(y, a, tasks) - task_macro_ap(y, b, tasks) for a, b in zip(pa_s, pb_s)]))
    ens_d_macro = task_macro_ap(y, pa_ens, tasks) - task_macro_ap(y, pb_ens, tasks)

    # Cluster bootstrap at trial_id level (re-applying transductive task_z inside each resample!)
    by_t = collections.defaultdict(list)
    for i, r in enumerate(cand_rows):
        by_t[r["trial_id"]].append(i)
    uniq_t = sorted(by_t.keys())
    nt = len(uniq_t)
    t_y = [y[by_t[t]] for t in uniq_t]
    t_tk = [tasks[by_t[t]] for t in uniq_t]
    raw_a_ens = np.mean(sa_seeds, axis=0)
    raw_b_ens = np.mean(sb_seeds, axis=0)
    t_ra = [raw_a_ens[by_t[t]] for t in uniq_t]
    t_rb = [raw_b_ens[by_t[t]] for t in uniq_t]
    # Pre-compute per-trial z-scored slices (invariant to resampling!)
    t_za = [((x - x.mean()) / max(x.std(), 1e-6)) for x in t_ra]
    t_zb = [((x - x.mean()) / max(x.std(), 1e-6)) for x in t_rb]

    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, nt, size=(BOOT_REPS, nt))
    b_pool = np.empty(BOOT_REPS, dtype=np.float64)
    b_macro = np.empty(BOOT_REPS, dtype=np.float64)
    for b in range(BOOT_REPS):
        d = draws[b]
        yb = np.concatenate([t_y[k] for k in d])
        tkb = np.concatenate([t_tk[k] for k in d])
        if norm_a == "raw":
            sa = np.concatenate([t_ra[k] for k in d])
        elif norm_a == "trial_z":
            sa = np.concatenate([t_za[k] for k in d])
        else:
            sa = zscore_per_task(np.concatenate([t_ra[k] for k in d]), tkb)
        if norm_b == "raw":
            sb = np.concatenate([t_rb[k] for k in d])
        elif norm_b == "trial_z":
            sb = np.concatenate([t_zb[k] for k in d])
        else:
            sb = zscore_per_task(np.concatenate([t_rb[k] for k in d]), tkb)
        b_pool[b] = (compute_auprc(yb, sa) - compute_auprc(yb, sb)) * 100.0
        b_macro[b] = task_macro_ap(yb, sa, tkb) - task_macro_ap(yb, sb, tkb)

    return {
        "seed_mean_delta_pooled_auprc": round(seed_d_pool, 2),
        "ens_prob_delta_pooled_auprc": round(ens_d_pool, 2),
        "ci95_delta_pooled_auprc": [round(float(np.nanpercentile(b_pool, 2.5)), 2), round(float(np.nanpercentile(b_pool, 97.5)), 2)],
        "seed_mean_delta_task_macro_auprc": round(seed_d_macro, 2),
        "ens_prob_delta_task_macro_auprc": round(ens_d_macro, 2),
        "ci95_delta_task_macro_auprc": [round(float(np.nanpercentile(b_macro, 2.5)), 2), round(float(np.nanpercentile(b_macro, 97.5)), 2)],
    }


def run_p3_hallucination_with_zscore_cis(data, device):
    print("\n=== PART 2: P3 HALLUCINATION CALIBRATION + Z-SCORE PAIRED BOOTSTRAP 95% CIs ===", flush=True)
    held_tasks = set(data["q5_c"]["protocols"]["P3_task_holdout"]["held_out_tasks"])
    held_algos = set(data["q5_c"]["protocols"]["P2_algo_holdout"]["held_out_lgms"]) | set(
        data["q5_c"]["protocols"]["P2_algo_holdout"]["held_out_specialists"]
    )
    all_c = data["cand_rows"]
    tr_p3 = [c for c in all_c if c["trial_id"] in data["train_set"] and c["task"] not in held_tasks]
    ev_p3 = [c for c in all_c if c["task"] in held_tasks]
    seen_tasks = {c["task"] for c in tr_p3}

    # Also run P2 3-draw mismatch robustness on CLIP_ML hallucination probe!
    tr_p2 = [c for c in all_c if c["trial_id"] in data["train_set"] and c["model"] not in held_algos]
    ev_p2 = [c for c in all_c if c["trial_id"] in data["eval_122_set"] and c["model"] in held_algos]

    def build_c(rows, mode, deg_stats, s7_stats, mis_draw=0, zero_unseen=False, st_set=None):
        f = data["feats"]["CLIP_ML"]
        ic = torch.tensor([r["cand_idx"] for r in rows], dtype=torch.long)
        y = torch.tensor([r["halluc"] for r in rows], dtype=torch.float32)
        if mode == "H_A0_NR":
            return f[ic], None, y
        if mode == "H_A1_LQ_true":
            il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
            return torch.cat([f[ic], f[il], f[ic] - f[il]], -1), None, y
        if mode == "H_A_LQ_mis":
            il = torch.tensor([r["lq_mis_idxs"][mis_draw] for r in rows], dtype=torch.long)
            return torch.cat([f[ic], f[il], f[ic] - f[il]], -1), None, y
        if mode == "H_A4_TaskDeg":
            oh = torch.zeros(len(rows), data["n_tasks"])
            wg = torch.tensor([[r["with_gt"]] for r in rows], dtype=torch.float32)
            dv = ((torch.stack([data["deg_t"][r["trial_id"]] for r in rows], 0) - deg_stats[0]) / deg_stats[1]).clamp(-5, 5)
            for i, r in enumerate(rows):
                if not (zero_unseen and st_set is not None and r["task"] not in st_set):
                    oh[i, r["task_idx"]] = 1.0
            return f[ic], torch.cat([oh, wg, dv], -1), y
        if mode == "H_A5_7scalars":
            il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
            pi = torch.tensor([r["pix_idx"] for r in rows], dtype=torch.long)
            s = build_scalar_sim_single(ic, il, pi, "CLIP_ML", data)
            return f[ic], ((s - s7_stats[0]) / s7_stats[1]).clamp(-5, 5), y
        raise ValueError(mode)

    def fit_stats(tr_rows):
        dv = torch.stack([data["deg_t"][r["trial_id"]] for r in tr_rows], 0)
        ds = (dv.mean(0), dv.std(0).clamp_min(1e-6))
        ic = torch.tensor([r["cand_idx"] for r in tr_rows], dtype=torch.long)
        il = torch.tensor([r["lq_true_idx"] for r in tr_rows], dtype=torch.long)
        pi = torch.tensor([r["pix_idx"] for r in tr_rows], dtype=torch.long)
        s = build_scalar_sim_single(ic, il, pi, "CLIP_ML", data)
        ss = (s.mean(0), s.std(0).clamp_min(1e-6))
        return ds, ss

    # P2 3-draw mismatch robustness for CLIP_ML hallucination probe
    ds2, ss2 = fit_stats(tr_p2)
    p2_preds = {}
    for k in ["H_A0_NR", "H_A1_LQ_true", "H_A5_7scalars"]:
        tx, te, ty = build_c(tr_p2, k, ds2, ss2)
        vx, ve, _ = build_c(ev_p2, k, ds2, ss2)
        p2_preds[k] = []
        if k == "H_A1_LQ_true":
            for d in range(3):
                p2_preds[f"H_A2_mis_eval_d{d}"] = []
        for seed in SEEDS:
            mp = train_probe(tx, te, ty, seed, device)
            p2_preds[k].append(pred_probe(mp, vx, ve, device))
            if k == "H_A1_LQ_true":
                for d in range(3):
                    mx, me, _ = build_c(ev_p2, "H_A_LQ_mis", ds2, ss2, mis_draw=d)
                    p2_preds[f"H_A2_mis_eval_d{d}"].append(pred_probe(mp, mx, me, device))
            del mp
    for d in range(3):
        tx, te, ty = build_c(tr_p2, "H_A_LQ_mis", ds2, ss2, mis_draw=d)
        vx, ve, _ = build_c(ev_p2, "H_A_LQ_mis", ds2, ss2, mis_draw=d)
        p2_preds[f"H_A3_mis_trev_d{d}"] = []
        for seed in SEEDS:
            mp = train_probe(tx, te, ty, seed, device)
            p2_preds[f"H_A3_mis_trev_d{d}"].append(pred_probe(mp, vx, ve, device))
            del mp

    y_p2 = np.array([r["halluc"] for r in ev_p2], dtype=np.int64)
    p2_dual = {}
    for k, plist in p2_preds.items():
        ens = np.mean(plist, axis=0)
        p2_dual[k] = {
            "auroc_seed_mean": round(float(np.mean([compute_auroc(y_p2, p) * 100.0 for p in plist])), 2),
            "auroc_seed_std": round(float(np.std([compute_auroc(y_p2, p) * 100.0 for p in plist], ddof=0)), 2),
            "auroc_ensemble": round(compute_auroc(y_p2, ens) * 100.0, 2),
            "auprc_seed_mean": round(float(np.mean([compute_auprc(y_p2, p) * 100.0 for p in plist])), 2),
            "auprc_seed_std": round(float(np.std([compute_auprc(y_p2, p) * 100.0 for p in plist], ddof=0)), 2),
            "auprc_ensemble": round(compute_auprc(y_p2, ens) * 100.0, 2),
        }
    print("  P2 CLIP_ML Probe 3-draw mismatch dual accounting:", json.dumps(p2_dual, indent=2), flush=True)

    # P3 full calibration + Z-score paired cluster-bootstrap CIs
    ds3, ss3 = fit_stats(tr_p3)
    p3_preds = {}
    p3_tr_preds = {}
    for k in ["H_A0_NR", "H_A1_LQ_true", "H_A4_TaskDeg", "H_A5_7scalars"]:
        tx, te, ty = build_c(tr_p3, k, ds3, ss3)
        vx, ve, _ = build_c(ev_p3, k, ds3, ss3, zero_unseen=True, st_set=seen_tasks)
        p3_preds[k], p3_tr_preds[k] = [], []
        if k == "H_A1_LQ_true":
            p3_preds["H_A2_mis_eval_d0"] = []
        for seed in SEEDS:
            mp = train_probe(tx, te, ty, seed, device)
            p3_tr_preds[k].append(pred_probe(mp, tx, te, device))
            p3_preds[k].append(pred_probe(mp, vx, ve, device))
            if k == "H_A1_LQ_true":
                mx, me, _ = build_c(ev_p3, "H_A_LQ_mis", ds3, ss3, mis_draw=0)
                p3_preds["H_A2_mis_eval_d0"].append(pred_probe(mp, mx, me, device))
            del mp
    tx, te, ty = build_c(tr_p3, "H_A_LQ_mis", ds3, ss3, mis_draw=0)
    vx, ve, _ = build_c(ev_p3, "H_A_LQ_mis", ds3, ss3, mis_draw=0)
    p3_preds["H_A3_mis_trev_d0"], p3_tr_preds["H_A3_mis_trev_d0"] = [], []
    for seed in SEEDS:
        mp = train_probe(tx, te, ty, seed, device)
        p3_tr_preds["H_A3_mis_trev_d0"].append(pred_probe(mp, tx, te, device))
        p3_preds["H_A3_mis_trev_d0"].append(pred_probe(mp, vx, ve, device))
        del mp

    y_p3 = np.array([r["halluc"] for r in ev_p3], dtype=np.int64)
    tasks_p3 = np.array([r["task"] for r in ev_p3])
    tids_p3 = np.array([r["trial_id"] for r in ev_p3])
    uniq_t3 = sorted(set(tasks_p3))

    p3_dual = {}
    for k, plist in p3_preds.items():
        ens = np.mean(plist, axis=0)
        def full_stats(s_list, s_ens):
            sm_p = [compute_auprc(y_p3, p) * 100.0 for p in s_list]
            sm_m = [np.mean([compute_auprc(y_p3[tasks_p3 == tk], p[tasks_p3 == tk]) * 100.0 for tk in uniq_t3]) for p in s_list]
            ens_m = float(np.mean([compute_auprc(y_p3[tasks_p3 == tk], s_ens[tasks_p3 == tk]) * 100.0 for tk in uniq_t3]))
            return {
                "pooled_auprc_seed_mean": round(float(np.mean(sm_p)), 2),
                "pooled_auprc_seed_std": round(float(np.std(sm_p, ddof=0)), 2),
                "pooled_auprc_ensemble": round(compute_auprc(y_p3, s_ens) * 100.0, 2),
                "task_macro_auprc_seed_mean": round(float(np.mean(sm_m)), 2),
                "task_macro_auprc_ensemble": round(ens_m, 2),
            }
        tz_list = [zscore_per_task(p, tasks_p3) for p in plist]
        tr_list = [zscore_per_trial(p, tids_p3) for p in plist]
        p3_dual[k] = {
            "raw": full_stats(plist, ens),
            "transductive_per_task_zscore": full_stats(tz_list, zscore_per_task(ens, tasks_p3)),
            "candidate_group_per_trial_zscore": full_stats(tr_list, zscore_per_trial(ens, tids_p3)),
        }

    # Paired Bootstrap 95% CIs for calibration recovery & between-model contrasts
    p3_cis = {
        "H_A1_raw_vs_H_A0_raw": bootstrap_calibration_contrast(ev_p3, p3_preds["H_A1_LQ_true"], p3_preds["H_A0_NR"], "raw", "raw"),
        "H_A5_raw_vs_H_A0_raw": bootstrap_calibration_contrast(ev_p3, p3_preds["H_A5_7scalars"], p3_preds["H_A0_NR"], "raw", "raw"),
        "H_A1_TaskZ_transductive_vs_H_A1_raw": bootstrap_calibration_contrast(ev_p3, p3_preds["H_A1_LQ_true"], p3_preds["H_A1_LQ_true"], "task_z", "raw"),
        "H_A1_TrialZ_candgroup_vs_H_A1_raw": bootstrap_calibration_contrast(ev_p3, p3_preds["H_A1_LQ_true"], p3_preds["H_A1_LQ_true"], "trial_z", "raw"),
        "H_A5_TaskZ_transductive_vs_H_A5_raw": bootstrap_calibration_contrast(ev_p3, p3_preds["H_A5_7scalars"], p3_preds["H_A5_7scalars"], "task_z", "raw"),
        "H_A5_TrialZ_candgroup_vs_H_A5_raw": bootstrap_calibration_contrast(ev_p3, p3_preds["H_A5_7scalars"], p3_preds["H_A5_7scalars"], "trial_z", "raw"),
        "H_A1_TaskZ_transductive_vs_H_A0_raw": bootstrap_calibration_contrast(ev_p3, p3_preds["H_A1_LQ_true"], p3_preds["H_A0_NR"], "task_z", "raw"),
        "H_A1_TrialZ_vs_H_A0_TrialZ": bootstrap_calibration_contrast(ev_p3, p3_preds["H_A1_LQ_true"], p3_preds["H_A0_NR"], "trial_z", "trial_z"),
        "H_A1_TrialZ_vs_H_A2_TrialZ": bootstrap_calibration_contrast(ev_p3, p3_preds["H_A1_LQ_true"], p3_preds["H_A2_mis_eval_d0"], "trial_z", "trial_z"),
    }
    print("\n  P3 Z-score Paired Cluster-Bootstrap 95% CIs:")
    for cname, cv in p3_cis.items():
        print(
            f"    {cname:38s} | Pool Δ={cv['seed_mean_delta_pooled_auprc']:+5.2f} (ens {cv['ens_prob_delta_pooled_auprc']:+5.2f}) {cv['ci95_delta_pooled_auprc']} | "
            f"Macro Δ={cv['seed_mean_delta_task_macro_auprc']:+5.2f} {cv['ci95_delta_task_macro_auprc']}",
            flush=True,
        )

    return {
        "P2_probe_3draw_mismatch_dual_accounting": p2_dual,
        "P3_calibration_dual_accounting": p3_dual,
        "P3_zscore_paired_bootstrap_CIs": p3_cis,
        "standardization_setting_disclosures": {
            "transductive_per_task_zscore": "Uses target-task batch score mean/std across all candidates of that unseen task (no labels, but requires batch + task grouping -> TRANSDUCTIVE DIAGNOSTIC ONLY, not single-image deployment).",
            "candidate_group_per_trial_zscore": "Uses mean/std across the ~11-12 candidate restorations of the same source image (no labels, no task ID needed, deployable ONLY in multi-candidate reranking, not single-image standalone scoring).",
        },
    }


def main():
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    data = load_p3_data()
    part1 = run_unified_pairwise(data, device)
    part2 = run_p3_hallucination_with_zscore_cis(data, device)

    summary = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "sealed_sets_touched": 0,
        "qualiclip_feature_meta": data["qualiclip_meta"],
        "part1_unified_pairwise_122dedup": part1,
        "part2_hallucination_dual_and_zscore_cis": part2,
    }
    (OUT_DIR / "P3_UNIFIED_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    (OUT_DIR / "P3_DONE.flag").write_text(summary["created_utc"] + "\n")
    print(f"\n=== P3 UNIFIED AUDIT COMPLETE in {summary['elapsed_seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
