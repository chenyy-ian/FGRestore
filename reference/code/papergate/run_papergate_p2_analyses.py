"""PaperGate P1-P2 Diagnostic Analyses strictly on existing Q5_DEV caches (ZERO sealed-set access).

Runs three analyses strictly reusing cached q5_hirqa.pt, q5_clip_ml.pt, q5_pix_sim.pt, q55_lq_deg_stats.pt:
  P2-A: Within-LL-Bench model-type (LGM+LGM vs LGM+Spec vs Spec+Spec) & task-family stratification
        for HiRQA NR, HiRQA+LQ, CLIP_ML NR, CLIP_ML+LQ, and 0.5/0.5 NR Fusion across P1 (122 dedup),
        P2 (any/both), and P3 (96 unseen tasks) — eliminates cross-dataset confounding for RQ1.
  P2-B: P3 unseen-task hallucination calibration forensics for H-A0..H-A5:
        per-task AUPRC/AUROC, task-macro AUPRC vs pooled AUPRC, clean-image risk score distribution
        (mean/median/p75/p90), fixed-threshold FPR (p>=0.5 & train-calibrated 15% global FPR threshold),
        AND zero-parameter per-trial / per-task z-score standardization recovery check!
  P2-C: Hallucination-preference conflict breakdown (fixable vs break-risk) by model-type combo and task.

Strictly ZERO access to SEALED_FINAL_TEST, DISRQAD, or FGRestore VAL/OFFICIAL_TEST.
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
OUT_DIR = T02_DATA / "runs/papergate"
OUT_DIR.mkdir(parents=True, exist_ok=True)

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

LOW_LEVEL_LOCAL_TASKS = {
    "Compression_Artifact_Removal",
    "Defocus_Deblurring",
    "Denoise",
    "Motion_Deblurring",
    "Super_Resolution_wogt",
}
GLOBAL_PHOTOMETRIC_REMOVAL_TASKS = {
    "Dehaze",
    "Derain",
    "Desnow",
    "Flare_Removal",
    "HDR_Imaging",
    "Low_Light_Enhancement",
    "Raindrop_Removal",
    "Reflection_Removal",
    "Shadow_Removal",
    "Uncompleted",
    "Underwater_Enhancement",
}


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
    y_s = y_true[order]
    s_s = y_score[order]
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


def load_all():
    q5_c = json.loads(Q5_CONTRACT_PATH.read_text())
    q55_c = json.loads(Q55_CONTRACT_PATH.read_text())
    hirqa_obj = torch.load(CACHE_Q5 / "q5_hirqa.pt", map_location="cpu", weights_only=False)
    clip_obj = torch.load(CACHE_Q5 / "q5_clip_ml.pt", map_location="cpu", weights_only=False)
    pix_obj = torch.load(CACHE_Q5 / "q5_pix_sim.pt", map_location="cpu", weights_only=False)
    deg_obj = torch.load(CACHE_Q55 / "q55_lq_deg_stats.pt", map_location="cpu", weights_only=False)

    assert hirqa_obj["keys"] == clip_obj["keys"]
    img_idx = {k: i for i, k in enumerate(clip_obj["keys"])}
    pix_idx = {k: i for i, k in enumerate(pix_obj["keys"])}
    deg_t = {tid: torch.tensor(v, dtype=torch.float32) for tid, v in deg_obj["stats"].items()}

    train_set = set(q55_c["trial_partitions_intact"]["Q5_DEV_TRAIN"])
    eval_122_set = set(q55_c["trial_partitions_intact"]["Q5_DEV_EVAL_DEDUP_122"])
    eval_125_set = set(q55_c["trial_partitions_intact"]["Q5_DEV_EVAL_FULL_125"])
    intact_set = train_set | eval_125_set

    hall = {
        (r["trial_id"], r["model"]): (1 if r["hallucination"] == "yes" else 0)
        for r in csv.DictReader((META_DIR / "hallucination_labels.csv").open())
    }
    clean_tasks = q5_c["clean_tasks_ordered"]
    task_to_idx = {t: i for i, t in enumerate(clean_tasks)}
    mismatch_map = q55_c["intact_lq_mismatch_map"]

    trial_lq, trial_task, trial_wg = {}, {}, {}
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
                    "lq_mis_idx": None,
                    "pix_idx": pix_idx[rs_p],
                    "halluc": hall[(tid, r["model"])],
                }
            )
    for cr in cand_rows:
        cr["lq_mis_idx"] = img_idx[trial_lq[mismatch_map[cr["trial_id"]]]]

    pair_rows = []
    with (META_DIR / "pairwise_quality_preferences.csv").open() as f:
        for r in csv.DictReader(f):
            tid = r["trial_id"]
            if tid not in intact_set or r["final_preference"] == "tie":
                continue
            m1, m2 = r["model1"], r["model2"]
            if (tid, m1) not in tm_rest or (tid, m2) not in tm_rest:
                continue
            t1, t2 = tm_type[(tid, m1)], tm_type[(tid, m2)]
            combo = "+".join(sorted([t1, t2]))  # LGM+LGM, LGM+Spec, Spec+Spec
            h1, h2 = hall[(tid, m1)], hall[(tid, m2)]
            grp = (
                "G4_both_halluc" if (h1 and h2)
                else "G2_only_A_halluc" if (h1 and not h2)
                else "G3_only_B_halluc" if (not h1 and h2)
                else "G1_both_clean"
            )
            task = trial_task[tid]
            pair_rows.append(
                {
                    "trial_id": tid,
                    "task": task,
                    "task_idx": task_to_idx[task],
                    "task_family": "low_level_local" if task in LOW_LEVEL_LOCAL_TASKS else "global_photometric_removal",
                    "combo": combo,
                    "model1": m1,
                    "model2": m2,
                    "y": 1.0 if r["final_preference"] == "model1" else 0.0,
                    "h1": h1,
                    "h2": h2,
                    "group": grp,
                    "idx_A": img_idx[tm_rest[(tid, m1)]],
                    "idx_B": img_idx[tm_rest[(tid, m2)]],
                    "idx_LQ": img_idx[trial_lq[tid]],
                }
            )

    return {
        "q5_c": q5_c,
        "q55_c": q55_c,
        "hirqa_f": hirqa_obj["feats"].float(),
        "clip_f": clip_obj["feats"].float(),
        "pix_v": pix_obj["vals"].float(),
        "deg_t": deg_t,
        "pair_rows": pair_rows,
        "cand_rows": cand_rows,
        "n_tasks": len(clean_tasks),
        "train_set": train_set,
        "eval_122_set": eval_122_set,
    }


def train_pair(x_ab, x_ba, y, seed, device):
    seed_all(seed)
    model = EqualCapPairMLP(x_ab.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    n = len(y)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(EPOCHS * math.ceil(n / BATCH_PAIRS), 1))
    xa_g, xb_g, y_g = x_ab.to(device), x_ba.to(device), y.to(device)
    model.train()
    for ep in range(EPOCHS):
        perm = torch.from_numpy(np.random.default_rng(int(canonical_sha([seed, ep, "perm"])[:16], 16)).permutation(n)).to(device)
        sw = torch.from_numpy(np.random.default_rng(int(canonical_sha([seed, ep, "swap"])[:16], 16)).random(n) < 0.5).to(device)
        for st in range(0, n, BATCH_PAIRS):
            idx = perm[st : st + BATCH_PAIRS]
            s = sw[st : st + BATCH_PAIRS]
            xv = torch.where(s.unsqueeze(1), xb_g[idx], xa_g[idx])
            yt = torch.where(s, 1.0 - y_g[idx], y_g[idx])
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(xv), yt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
    model.eval()
    return model


@torch.inference_mode()
def pred_pair(model, x_ab, x_ba, device, bs=1024):
    ps = []
    for st in range(0, x_ab.shape[0], bs):
        p1 = torch.sigmoid(model(x_ab[st : st + bs].to(device)))
        p2 = 1.0 - torch.sigmoid(model(x_ba[st : st + bs].to(device)))
        ps.append((0.5 * (p1 + p2)).cpu().numpy())
    return np.concatenate(ps, 0)


def pair_boot(rows, pa_seeds, pb_seeds, mask):
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None
    y = np.array([rows[i]["y"] for i in idx], dtype=np.float64)
    ca_s = [((p[idx] >= 0.5).astype(np.float64) == y).astype(np.float64) for p in pa_seeds]
    cb_s = [((p[idx] >= 0.5).astype(np.float64) == y).astype(np.float64) for p in pb_seeds]
    acc_a = round(float(np.mean([c.mean() for c in ca_s])) * 100.0, 2)
    acc_b = round(float(np.mean([c.mean() for c in cb_s])) * 100.0, 2)
    ca_m = np.mean(ca_s, axis=0)
    cb_m = np.mean(cb_s, axis=0)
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
    return {
        "n_pairs": int(len(idx)),
        "n_trials": nt,
        "acc_A": acc_a,
        "acc_B": acc_b,
        "diff_A_minus_B_pp": round(acc_a - acc_b, 2),
        "ci95": [round(float(np.percentile(bd, 2.5)), 2), round(float(np.percentile(bd, 97.5)), 2)],
    }


def run_p2a_stratification(data, device):
    print("\n=== P2-A: WITHIN-LL-BENCH MODEL-TYPE & TASK-FAMILY STRATIFICATION ===", flush=True)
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
    p3_tr = [r for r in p1_tr if r["task"] not in held_tasks]
    p3_ev = [r for r in all_p if r["task"] in held_tasks]

    def build_xy(rows, kind):
        iA = torch.tensor([r["idx_A"] for r in rows], dtype=torch.long)
        iB = torch.tensor([r["idx_B"] for r in rows], dtype=torch.long)
        iL = torch.tensor([r["idx_LQ"] for r in rows], dtype=torch.long)
        y = torch.tensor([r["y"] for r in rows], dtype=torch.float32)
        f = data["hirqa_f"] if "HiRQA" in kind else data["clip_f"]
        if "NR" in kind:
            return torch.cat([f[iA], f[iB]], -1), torch.cat([f[iB], f[iA]], -1), y
        fA, fB, fL = f[iA], f[iB], f[iL]
        return torch.cat([fA, fB, fL, fA - fL, fB - fL], -1), torch.cat([fB, fA, fL, fB - fL, fA - fL], -1), y

    out = {}
    for pname, tr_r, ev_r in [
        ("P1_content_dedup122", p1_tr, p1_ev),
        ("P2_algo_any_unseen", p2_tr, p2_any),
        ("P3_task_unseen96", p3_tr, p3_ev),
    ]:
        preds = {}
        for kind in ["HiRQA_NR", "HiRQA_LQ", "CLIP_ML_NR", "CLIP_ML_LQ"]:
            xa, xb, ytr = build_xy(tr_r, kind)
            ea, eb, _ = build_xy(ev_r, kind)
            preds[kind] = []
            for s in SEEDS:
                m = train_pair(xa, xb, ytr, s, device)
                preds[kind].append(pred_pair(m, ea, eb, device))
                del m
        preds["Fusion_NR"] = [0.5 * (a + b) for a, b in zip(preds["HiRQA_NR"], preds["CLIP_ML_NR"])]

        strata = {
            "ALL": np.ones(len(ev_r), dtype=bool),
            "combo::LGM+LGM": np.array([r["combo"] == "LGM+LGM" for r in ev_r]),
            "combo::LGM+Spec": np.array([r["combo"] == "LGM+Spec" for r in ev_r]),
            "combo::Spec+Spec": np.array([r["combo"] == "Spec+Spec" for r in ev_r]),
            "family::low_level_local": np.array([r["task_family"] == "low_level_local" for r in ev_r]),
            "family::global_photometric_removal": np.array([r["task_family"] == "global_photometric_removal" for r in ev_r]),
        }
        p_out = {}
        print(f"\n  [{pname}] (n_pairs={len(ev_r)}):")
        for sname, mask in strata.items():
            if mask.sum() == 0:
                continue
            c_vs_h = pair_boot(ev_r, preds["CLIP_ML_NR"], preds["HiRQA_NR"], mask)
            f_vs_c = pair_boot(ev_r, preds["Fusion_NR"], preds["CLIP_ML_NR"], mask)
            clq_vs_cnr = pair_boot(ev_r, preds["CLIP_ML_LQ"], preds["CLIP_ML_NR"], mask)
            hlq_vs_hnr = pair_boot(ev_r, preds["HiRQA_LQ"], preds["HiRQA_NR"], mask)
            p_out[sname] = {
                "n_pairs": c_vs_h["n_pairs"],
                "n_trials": c_vs_h["n_trials"],
                "CLIP_ML_NR": c_vs_h["acc_A"],
                "HiRQA_NR": c_vs_h["acc_B"],
                "CLIP_minus_HiRQA_NR": {"diff_pp": c_vs_h["diff_A_minus_B_pp"], "ci95": c_vs_h["ci95"]},
                "Fusion_NR": f_vs_c["acc_A"],
                "Fusion_minus_CLIP_NR": {"diff_pp": f_vs_c["diff_A_minus_B_pp"], "ci95": f_vs_c["ci95"]},
                "CLIP_LQ_minus_NR": {"diff_pp": clq_vs_cnr["diff_A_minus_B_pp"], "ci95": clq_vs_cnr["ci95"]},
                "HiRQA_LQ_minus_NR": {"diff_pp": hlq_vs_hnr["diff_A_minus_B_pp"], "ci95": hlq_vs_hnr["ci95"]},
            }
            print(
                f"    {sname:34s} (n={c_vs_h['n_pairs']:4d}, t={c_vs_h['n_trials']:3d}) | "
                f"CLIP={c_vs_h['acc_A']:5.2f} HiRQA={c_vs_h['acc_B']:5.2f} Δ(C-H)={c_vs_h['diff_A_minus_B_pp']:+5.2f} {c_vs_h['ci95']} | "
                f"Fuse={f_vs_c['acc_A']:5.2f} Δ(F-C)={f_vs_c['diff_A_minus_B_pp']:+5.2f} {f_vs_c['ci95']}",
                flush=True,
            )

        # Also P2-C: Hallucination conflict breakdown on P1_content_dedup122 by combo and task
        if pname == "P1_content_dedup122":
            p_ens = np.mean(preds["CLIP_ML_NR"], axis=0)
            y_ev = np.array([r["y"] for r in ev_r], dtype=np.float64)
            err = ((p_ens >= 0.5).astype(np.float64) != y_ev)
            conflict_by_combo = {}
            for cname in ["LGM+LGM", "LGM+Spec", "Spec+Spec"]:
                sub_i = [i for i, r in enumerate(ev_r) if r["combo"] == cname]
                fix, brk, g1e, g23e = 0, 0, 0, 0
                for i in sub_i:
                    r = ev_r[i]
                    if err[i] and r["group"] == "G1_both_clean":
                        g1e += 1
                    if r["group"] in ("G2_only_A_halluc", "G3_only_B_halluc"):
                        clean_pref = (r["y"] == 0.0) if r["group"] == "G2_only_A_halluc" else (r["y"] == 1.0)
                        if err[i]:
                            g23e += 1
                            if clean_pref:
                                fix += 1
                        else:
                            if not clean_pref:
                                brk += 1
                conflict_by_combo[cname] = {
                    "n_pairs": len(sub_i),
                    "total_errors": int(err[sub_i].sum()),
                    "G1_errors": g1e,
                    "G23_errors": g23e,
                    "G23_fixable_clean_pref": fix,
                    "G23_break_risk_halluc_pref": brk,
                    "hard_oracle_net": fix - brk,
                }
            p_out["P2C_conflict_by_combo"] = conflict_by_combo
            print("    P2-C Conflict by combo:", json.dumps(conflict_by_combo), flush=True)

        out[pname] = p_out
    return out


def run_p2b_p3_calibration(data, device):
    print("\n=== P2-B: P3 UNSEEN-TASK HALLUCINATION CALIBRATION & CLEAN-IMAGE FPR FORENSICS ===", flush=True)
    held_tasks = set(data["q5_c"]["protocols"]["P3_task_holdout"]["held_out_tasks"])
    tr_c = [c for c in data["cand_rows"] if c["trial_id"] in data["train_set"] and c["task"] not in held_tasks]
    ev_c = [c for c in data["cand_rows"] if c["task"] in held_tasks]
    seen_tasks = {c["task"] for c in tr_c}

    # Standardizers fit strictly on tr_c
    dv_tr = torch.stack([data["deg_t"][r["trial_id"]] for r in tr_c], 0)
    deg_stats = (dv_tr.mean(0), dv_tr.std(0).clamp_min(1e-6))

    def s7_fn(rows):
        ic = torch.tensor([r["cand_idx"] for r in rows], dtype=torch.long)
        il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
        pi = torch.tensor([r["pix_idx"] for r in rows], dtype=torch.long)
        fc = data["clip_f"][ic].view(-1, 4, 768)
        fl = data["clip_f"][il].view(-1, 4, 768)
        cos4 = (fc * fl).sum(-1)
        l2 = torch.norm(data["clip_f"][ic] - data["clip_f"][il], dim=-1, keepdim=True)
        return torch.cat([cos4, l2, data["pix_v"][pi, :2]], -1)

    s7_tr = s7_fn(tr_c)
    s7_stats = (s7_tr.mean(0), s7_tr.std(0).clamp_min(1e-6))

    def build_c(rows, mode, zero_unseen=False):
        f = data["clip_f"]
        ic = torch.tensor([r["cand_idx"] for r in rows], dtype=torch.long)
        y = torch.tensor([r["halluc"] for r in rows], dtype=torch.float32)
        if mode == "H_A0_NR":
            return f[ic], None, y
        if mode == "H_A1_LQ_true":
            il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
            return torch.cat([f[ic], f[il], f[ic] - f[il]], -1), None, y
        if mode in ("H_A2_LQ_mis_eval", "H_A3_LQ_mis_tr_ev"):
            il = torch.tensor([r["lq_mis_idx"] for r in rows], dtype=torch.long)
            return torch.cat([f[ic], f[il], f[ic] - f[il]], -1), None, y
        if mode == "H_A4_task_deg":
            oh = torch.zeros(len(rows), data["n_tasks"])
            wg = torch.tensor([[r["with_gt"]] for r in rows], dtype=torch.float32)
            dv = ((torch.stack([data["deg_t"][r["trial_id"]] for r in rows], 0) - deg_stats[0]) / deg_stats[1]).clamp(-5, 5)
            for i, r in enumerate(rows):
                if not (zero_unseen and r["task"] not in seen_tasks):
                    oh[i, r["task_idx"]] = 1.0
            return f[ic], torch.cat([oh, wg, dv], -1), y
        if mode == "H_A5_7scalars":
            ex = ((s7_fn(rows) - s7_stats[0]) / s7_stats[1]).clamp(-5, 5)
            return f[ic], ex, y
        raise ValueError(mode)

    def fit_p(xv, ex, y, seed):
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

    y_tr = np.array([r["halluc"] for r in tr_c], dtype=np.int64)
    y_ev = np.array([r["halluc"] for r in ev_c], dtype=np.int64)
    ev_tasks = sorted({r["task"] for r in ev_c})

    modes_train = ["H_A0_NR", "H_A1_LQ_true", "H_A3_LQ_mis_tr_ev", "H_A4_task_deg", "H_A5_7scalars"]
    preds_ev = {}
    preds_tr = {}
    for mode in modes_train:
        tx, te, ty = build_c(tr_c, mode, False)
        vx, ve, _ = build_c(ev_c, mode, True)
        preds_ev[mode] = []
        preds_tr[mode] = []
        if mode == "H_A1_LQ_true":
            cx, ce, _ = build_c(ev_c, "H_A2_LQ_mis_eval", True)
            preds_ev["H_A2_LQ_mis_eval"] = []
            preds_tr["H_A2_LQ_mis_eval"] = []
        for s in SEEDS:
            mp = fit_p(tx, te, ty, s)
            with torch.inference_mode():
                pt = torch.sigmoid(mp(tx.to(device), te.to(device) if te is not None else None)).cpu().numpy()
                pe = torch.sigmoid(mp(vx.to(device), ve.to(device) if ve is not None else None)).cpu().numpy()
                preds_tr[mode].append(pt)
                preds_ev[mode].append(pe)
                if mode == "H_A1_LQ_true":
                    p2 = torch.sigmoid(mp(cx.to(device), ce.to(device) if ce is not None else None)).cpu().numpy()
                    preds_ev["H_A2_LQ_mis_eval"].append(p2)
                    preds_tr["H_A2_LQ_mis_eval"].append(pt)
            del mp

    out = {}
    for mode in ["H_A0_NR", "H_A1_LQ_true", "H_A2_LQ_mis_eval", "H_A3_LQ_mis_tr_ev", "H_A4_task_deg", "H_A5_7scalars"]:
        pe = np.mean(preds_ev[mode], axis=0)
        pt = np.mean(preds_tr[mode], axis=0)
        # Calibrate a threshold on TRAIN clean images (y_tr==0) for 15% FPR
        thr_fpr15 = float(np.percentile(pt[y_tr == 0], 85.0))

        pooled_auroc = round(compute_auroc(y_ev, pe) * 100.0, 2)
        pooled_auprc = round(compute_auprc(y_ev, pe) * 100.0, 2)

        # Per-task metrics + clean-image distribution + FPR at 0.5 and at train-FPR15 threshold
        per_task = {}
        task_auprcs, task_aurocs = [], []
        for task in ev_tasks:
            idx = np.array([i for i, r in enumerate(ev_c) if r["task"] == task])
            yt = y_ev[idx]
            st = pe[idx]
            clean_s = st[yt == 0]
            pos_s = st[yt == 1]
            ap = compute_auprc(yt, st) * 100.0
            ar = compute_auroc(yt, st) * 100.0
            task_auprcs.append(ap)
            task_aurocs.append(ar)
            per_task[task] = {
                "n_pos": int((yt == 1).sum()),
                "n_clean": int((yt == 0).sum()),
                "pos_rate_pct": round(float((yt == 1).mean()) * 100.0, 1),
                "auroc": round(ar, 2),
                "auprc": round(ap, 2),
                "clean_score_mean": round(float(clean_s.mean()), 3),
                "clean_score_median": round(float(np.median(clean_s)), 3),
                "clean_score_p75": round(float(np.percentile(clean_s, 75)), 3),
                "clean_score_p90": round(float(np.percentile(clean_s, 90)), 3),
                "pos_score_mean": round(float(pos_s.mean()), 3),
                "fpr_at_0.50_pct": round(float((clean_s >= 0.50).mean()) * 100.0, 1),
                "fpr_at_train_fpr15_thr_pct": round(float((clean_s >= thr_fpr15).mean()) * 100.0, 1),
            }

        # Zero-parameter recovery checks:
        # (1) Per-task z-score standardization (removes task-level mean/scale shift without labels)
        z_task = np.zeros_like(pe)
        for task in ev_tasks:
            idx = np.array([i for i, r in enumerate(ev_c) if r["task"] == task])
            z_task[idx] = (pe[idx] - pe[idx].mean()) / max(pe[idx].std(), 1e-6)
        # (2) Per-trial z-score standardization (removes per-source-image shift across its ~11-12 candidates, deployable!)
        z_trial = np.zeros_like(pe)
        by_tid = collections.defaultdict(list)
        for i, r in enumerate(ev_c):
            by_tid[r["trial_id"]].append(i)
        for tid, idxs in by_tid.items():
            arr = pe[idxs]
            z_trial[idxs] = (arr - arr.mean()) / max(arr.std(), 1e-6)

        out[mode] = {
            "pooled_auroc": pooled_auroc,
            "pooled_auprc": pooled_auprc,
            "task_macro_auroc": round(float(np.mean(task_aurocs)), 2),
            "task_macro_auprc": round(float(np.mean(task_auprcs)), 2),
            "pooled_auprc_after_per_task_zscore": round(compute_auprc(y_ev, z_task) * 100.0, 2),
            "pooled_auprc_after_per_trial_zscore": round(compute_auprc(y_ev, z_trial) * 100.0, 2),
            "pooled_auroc_after_per_trial_zscore": round(compute_auroc(y_ev, z_trial) * 100.0, 2),
            "train_fpr15_threshold": round(thr_fpr15, 4),
            "per_task": per_task,
        }
        print(
            f"  {mode:18s} | Pool AUPRC={pooled_auprc:5.2f} | TaskMacro AUPRC={out[mode]['task_macro_auprc']:5.2f} | "
            f"+TaskZ={out[mode]['pooled_auprc_after_per_task_zscore']:5.2f} | +TrialZ={out[mode]['pooled_auprc_after_per_trial_zscore']:5.2f} "
            f"(TrialZ AUROC={out[mode]['pooled_auroc_after_per_trial_zscore']:5.2f})",
            flush=True,
        )
        for task in ev_tasks:
            ptk = per_task[task]
            print(
                f"      {task:22s}: AUPRC={ptk['auprc']:5.2f} clean_mean={ptk['clean_score_mean']:.3f} "
                f"(p90={ptk['clean_score_p90']:.3f}) FPR@0.5={ptk['fpr_at_0.50_pct']:4.1f}% FPR@tr15={ptk['fpr_at_train_fpr15_thr_pct']:4.1f}%",
                flush=True,
            )
    return out


def main():
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    data = load_all()
    p2a = run_p2a_stratification(data, device)
    p2b = run_p2b_p3_calibration(data, device)

    summary = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "sealed_sets_touched": 0,
        "P2A_within_llbench_stratification": p2a,
        "P2B_p3_cross_task_calibration": p2b,
    }
    (OUT_DIR / "PAPERGATE_P2_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    print(f"\n=== PAPERGATE P2 COMPLETE in {summary['elapsed_seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
