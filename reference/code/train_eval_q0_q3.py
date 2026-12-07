"""Controlled frozen-backbone qualification benchmark: Q0 (CLIP) vs Q1 (QualiCLIP) vs Q2 (HiRQA) vs Q3 (ReLIQS).

Evaluates:
  1) Native zero-shot pairwise accuracy (Q1/Q2/Q3) on FGRestore DEV and historical SRIQA-Bench.
  2) Equal-capacity (~3.18M params) frozen-feature heads (C3 SharedScalarScorerDiff & C0_sym UnconstrainedMLPConcat)
     trained strictly on FGRestore TRAIN_INNER (315 refs, 15,054 pairs), 3 seeds, fixed Epoch 6 (exact T01 schedule):
       - Track A: FGRestore DEV (104 refs, 4,873 pairs)
       - Track B: Historical SRIQA-Bench diagnostic (100 contents, 4,500 restoration-only pairs)
       - Track C: 6-fold Leave-One-Task-Out (LOTO: train on 5 tasks in TRAIN_INNER -> unseen 6th task in DEV, 3 seeds)
  3) Paired cluster Bootstrap 95% CIs (5,000 resamples, globally unique content unit) vs Q0_CLIP_ML.

Strictly ZERO access to FGRestore VAL, OFFICIAL_TEST, or LL-Bench.
"""

from fgrestore.paths import location, artifact_path
import argparse
import collections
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

F01_DATA = location('fgrestore')
SRIQA_PAIRS_PATH = location('sriqa_pairs')
SPLIT_PATH = location('content_split')
T02_OUT = location('data')

TASKS = ["Deblurring", "Dehazing", "Denoising", "Deraining", "MixtureRestoration", "SuperResolution"]
SEEDS = [20261130, 20261131, 20261132]
BOOT_REPS = 5000
BOOT_SEED = 20261130
TARGET_HEAD_PARAMS = 3_180_000


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pair_stream(rows, seed, epoch):
    rng = np.random.default_rng(int(canonical_sha([seed, epoch, "pair-stream"])[:16], 16))
    indices = rng.permutation(len(rows)).tolist()
    swap_rng = np.random.default_rng(int(canonical_sha([seed, epoch, "swap-stream"])[:16], 16))
    return indices, swap_rng.random(len(rows)) < 0.5


class SharedScalarScorerDiff(nn.Module):
    """Equal-capacity (~3.18M) single-image scalar scorer (exact C3 architecture)."""

    def __init__(self, d, hidden):
        super().__init__()
        self.scorer = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 1),
        )
        self.tie_bias = nn.Parameter(torch.tensor(-1.0))
        self.tie_slope = nn.Parameter(torch.tensor(1.0))

    def score_diff(self, a, b):
        return (self.scorer(a) - self.scorer(b)).squeeze(-1)

    def forward(self, a, b):
        diff = self.scorer(a) - self.scorer(b)
        tie = self.tie_bias - F.softplus(self.tie_slope) * torch.abs(diff)
        return torch.cat([-diff, diff, tie], dim=-1)


class UnconstrainedMLPConcat(nn.Module):
    """Equal-capacity (~3.18M) pairwise concat MLP (exact C0 architecture, test-time symmetrized)."""

    def __init__(self, d, hidden):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, hidden),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden, 3),
        )

    def forward(self, a, b):
        return self.net(torch.cat([a, b], dim=-1))


def build_equal_cap_head(head_type, d):
    if head_type == "C3":
        hidden = max(32, round((TARGET_HEAD_PARAMS - 2 * d - 3) / (d + 2)))
        return SharedScalarScorerDiff(d, hidden), hidden
    if head_type == "C0_sym":
        hidden = max(32, round((TARGET_HEAD_PARAMS - 4 * d - 3) / (2 * d + 4)))
        return UnconstrainedMLPConcat(d, hidden), hidden
    raise ValueError(head_type)


def load_data():
    rows = json.loads((F01_DATA / "annotations/IR_train.json").read_text())
    split = json.loads(SPLIT_PATH.read_text())["ref_to_split"]
    for i, r in enumerate(rows):
        r["row_id"] = i
        v = r["human_preference_for_A"]
        r["label"] = 1 if v == 1 else 0 if v == 0 else 2
    train_rows = [r for r in rows if split[r["ref_image"]] == "TRAIN_INNER"]
    dev_rows = [r for r in rows if split[r["ref_image"]] == "DEV"]
    assert len({r["ref_image"] for r in train_rows}) == 315
    assert len({r["ref_image"] for r in dev_rows}) == 104

    sriqa_all = json.loads(SRIQA_PAIRS_PATH.read_text())
    sriqa_rows = [r for r in sriqa_all if r.get("restoration_only") and r.get("eligible")]
    assert len(sriqa_rows) == 4500
    return train_rows, dev_rows, sriqa_rows


def load_feature_packs(cache_dir):
    packs = {}
    for name in ["q0_clip", "q1_qualiclip", "q2_hirqa", "q3_reliqs"]:
        obj = torch.load(cache_dir / f"{name}.pt", map_location="cpu", weights_only=False)
        key_to_idx = {k: i for i, k in enumerate(obj["keys"])}
        feats = obj["feats"].float()
        scores = obj["native_scores"].float() if obj["native_scores"] is not None else None
        if name == "q0_clip":
            packs["Q0_CLIP_ML"] = {
                "key_to_idx": key_to_idx,
                "feats": feats,
                "native_scores": None,
                "meta": obj["meta"],
            }
            # Also create single-layer L12 control (last 768 dims)
            meta_l12 = dict(obj["meta"])
            meta_l12["backbone"] = "q0_clip_l12"
            meta_l12["arch"] = "OpenAI CLIP ViT-B/16 (L12 pooler only, 768-dim control)"
            meta_l12["feature_dim"] = 768
            packs["Q0_CLIP_L12"] = {
                "key_to_idx": key_to_idx,
                "feats": feats[:, -768:].contiguous(),
                "native_scores": None,
                "meta": meta_l12,
            }
        else:
            label_map = {
                "q1_qualiclip": "Q1_QualiCLIP",
                "q2_hirqa": "Q2_HiRQA",
                "q3_reliqs": "Q3_ReLIQS",
            }
            packs[label_map[name]] = {
                "key_to_idx": key_to_idx,
                "feats": feats,
                "native_scores": scores,
                "meta": obj["meta"],
            }
    return packs


def train_frozen_head(X_dev, train_rows, key_to_idx, head_type, seed, device, epochs=6, batch_pairs=32):
    seed_all(seed)
    d = X_dev.shape[1]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 202)
        head, hidden = build_equal_cap_head(head_type, d)
    head = head.to(device)
    n_params = sum(p.numel() for p in head.parameters() if p.requires_grad)

    ia_all = torch.tensor([key_to_idx[f"fg::{r['image_nameA']}"] for r in train_rows], dtype=torch.long, device=device)
    ib_all = torch.tensor([key_to_idx[f"fg::{r['image_nameB']}"] for r in train_rows], dtype=torch.long, device=device)
    y_all = torch.tensor([r["label"] for r in train_rows], dtype=torch.long, device=device)

    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=0.01)
    steps_per_epoch = math.ceil(len(train_rows) / batch_pairs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)

    for epoch in range(epochs):
        indices, swaps = pair_stream(train_rows, seed, epoch)
        idx_t = torch.tensor(indices, dtype=torch.long, device=device)
        swp_t = torch.tensor(swaps, dtype=torch.bool, device=device)
        head.train()
        for start in range(0, len(indices), batch_pairs):
            b_idx = idx_t[start : start + batch_pairs]
            flips = swp_t[start : start + len(b_idx)]
            ia = torch.where(flips, ib_all[b_idx], ia_all[b_idx])
            ib = torch.where(flips, ia_all[b_idx], ib_all[b_idx])
            y = torch.where(flips & (y_all[b_idx] != 2), 1 - y_all[b_idx], y_all[b_idx])
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(X_dev[ia], X_dev[ib]), y)
            loss.backward()
            nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            sched.step()
    head.eval()
    return head, n_params, hidden


@torch.no_grad()
def predict_head(head, head_type, X_dev, rows, key_to_idx, prefix, key_a, key_b, device):
    head.eval()
    ia = torch.tensor([key_to_idx[f"{prefix}::{r[key_a]}"] for r in rows], dtype=torch.long, device=device)
    ib = torch.tensor([key_to_idx[f"{prefix}::{r[key_b]}"] for r in rows], dtype=torch.long, device=device)
    preds = []
    for st in range(0, len(rows), 512):
        a = X_dev[ia[st : st + 512]]
        b = X_dev[ib[st : st + 512]]
        if head_type == "C3":
            pr = head(a, b).argmax(-1).cpu().tolist()
        elif head_type == "C0_sym":
            ab = head(a, b)
            ba = head(b, a)[:, [1, 0, 2]]
            pr = (0.5 * (ab + ba)).argmax(-1).cpu().tolist()
        preds.extend(pr)
    return preds


@torch.no_grad()
def predict_c3_tau0(head, X_dev, rows, key_to_idx, prefix, key_a, key_b, device):
    head.eval()
    ia = torch.tensor([key_to_idx[f"{prefix}::{r[key_a]}"] for r in rows], dtype=torch.long, device=device)
    ib = torch.tensor([key_to_idx[f"{prefix}::{r[key_b]}"] for r in rows], dtype=torch.long, device=device)
    preds = []
    for st in range(0, len(rows), 512):
        sd = head.score_diff(X_dev[ia[st : st + 512]], X_dev[ib[st : st + 512]]).cpu().numpy()
        preds.extend(np.where(sd > 0.0, 1, 0).tolist())
    return preds


def summarize_fg(rows, preds):
    correct = np.array([int(p == r["label"]) for r, p in zip(rows, preds)], dtype=float)
    by_task = {t: float(correct[[i for i, r in enumerate(rows) if r["task"] == t]].mean()) for t in TASKS if any(r["task"] == t for r in rows)}
    by_ref = collections.defaultdict(list)
    for r, c in zip(rows, correct):
        by_ref[r["ref_image"]].append(float(c))
    y = np.array([r["label"] for r in rows])
    return {
        "macro_6task": float(np.mean(list(by_task.values()))),
        "ref_macro": float(np.mean([np.mean(v) for v in by_ref.values()])),
        "micro": float(correct.mean()),
        "non_tie": float(correct[y != 2].mean()),
        "by_task": by_task,
    }


def summarize_sriqa(sriqa_rows, preds):
    votes = np.array([r["votes"] for r in sriqa_rows], dtype=float)
    nv = np.array([r["n_votes"] for r in sriqa_rows], dtype=float)
    p = np.array(preds, dtype=int)
    agree = votes[np.arange(len(sriqa_rows)), p] / nv
    by_ref = collections.defaultdict(list)
    for r, a in zip(sriqa_rows, agree):
        by_ref[r["ref"]].append(float(a))
    refs = sorted(by_ref)
    ref_vec = np.array([np.mean(by_ref[ref]) for ref in refs], dtype=float)
    return {
        "content_ballot_agreement": float(ref_vec.mean()),
        "micro_ballot_agreement": float(agree.mean()),
        "ref_vec": ref_vec,
        "refs": refs,
    }


def bootstrap_fg_contrast(rows, preds_a_seeds, preds_b_seeds):
    refs = sorted({r["ref_image"] for r in rows})
    ref_idx = {ref: i for i, ref in enumerate(refs)}
    n_refs = len(refs)
    task_idx = {t: i for i, t in enumerate(TASKS)}
    n_tasks = len(TASKS)

    cnt_all = np.zeros(n_refs)
    ha_all = np.zeros(n_refs)
    hb_all = np.zeros(n_refs)
    cnt_t = np.zeros((n_refs, n_tasks))
    ha_t = np.zeros((n_refs, n_tasks))
    hb_t = np.zeros((n_refs, n_tasks))

    for i, r in enumerate(rows):
        ri = ref_idx[r["ref_image"]]
        ti = task_idx[r["task"]]
        y = r["label"]
        ca = float(np.mean([int(ps[i] == y) for ps in preds_a_seeds]))
        cb = float(np.mean([int(ps[i] == y) for ps in preds_b_seeds]))
        cnt_all[ri] += 1.0
        ha_all[ri] += ca
        hb_all[ri] += cb
        cnt_t[ri, ti] += 1.0
        ha_t[ri, ti] += ca
        hb_t[ri, ti] += cb

    ref_diff = ha_all / cnt_all - hb_all / cnt_all
    ta = ha_t.sum(0) / cnt_t.sum(0)
    tb = hb_t.sum(0) / cnt_t.sum(0)
    pt_6t = float(np.mean(ta - tb))
    pt_ref = float(ref_diff.mean())
    pt_by_task = {TASKS[ti]: float(ta[ti] - tb[ti]) for ti in range(n_tasks)}

    rng = np.random.default_rng(BOOT_SEED)
    b6 = np.empty(BOOT_REPS)
    br = np.empty(BOOT_REPS)
    bt = np.empty((BOOT_REPS, n_tasks))
    for b in range(BOOT_REPS):
        ix = rng.integers(0, n_refs, size=n_refs)
        br[b] = ref_diff[ix].mean()
        ct = cnt_t[ix].sum(0)
        dt = ha_t[ix].sum(0) / np.maximum(ct, 1.0) - hb_t[ix].sum(0) / np.maximum(ct, 1.0)
        bt[b] = dt
        b6[b] = dt[ct > 0].mean()

    def pack(pt, arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"diff_pp": round(100 * pt, 3), "ci_low_pp": round(100 * float(lo), 3), "ci_high_pp": round(100 * float(hi), 3)}

    return {
        "macro_6task": pack(pt_6t, b6),
        "ref_macro": pack(pt_ref, br),
        "by_task": {TASKS[ti]: pack(pt_by_task[TASKS[ti]], bt[:, ti]) for ti in range(n_tasks)},
        "ref_wtl": {
            "wins": int(np.sum(ref_diff > 1e-12)),
            "ties": int(np.sum(np.abs(ref_diff) <= 1e-12)),
            "losses": int(np.sum(ref_diff < -1e-12)),
        },
    }


def bootstrap_sriqa_contrast(vec_a, vec_b):
    diff = vec_a - vec_b
    rng = np.random.default_rng(BOOT_SEED)
    ix = rng.integers(0, len(diff), size=(BOOT_REPS, len(diff)))
    boot = diff[ix].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "diff_pp": round(100 * float(diff.mean()), 3),
        "ci_low_pp": round(100 * float(lo), 3),
        "ci_high_pp": round(100 * float(hi), 3),
        "content_wtl": {
            "wins": int(np.sum(diff > 1e-12)),
            "ties": int(np.sum(np.abs(diff) <= 1e-12)),
            "losses": int(np.sum(diff < -1e-12)),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=-1)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--threads", type=int, default=16)
    args = parser.parse_args()

    if args.device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        device = torch.device("cuda")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    else:
        device = torch.device("cpu")
        torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)

    train_rows, dev_rows, sriqa_rows = load_data()
    packs = load_feature_packs(T02_OUT / "cache")
    backbone_order = ["Q0_CLIP_L12", "Q0_CLIP_ML", "Q1_QualiCLIP", "Q2_HiRQA", "Q3_ReLIQS"]

    out_dir = T02_OUT / "runs/q0_q3_qualification"
    out_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "protocol": {
            "device": str(device),
            "train_split": "FGRestore TRAIN_INNER (315 refs, 15,054 pairs)",
            "dev_split": "FGRestore DEV (104 refs, 4,873 pairs)",
            "loto_split": "6-fold Leave-One-Task-Out: train on 5 tasks in TRAIN_INNER -> eval on unseen 6th task in DEV",
            "sriqa_diag": "SRIQA-Bench restoration-only (100 contents, 4,500 pairs; historical diagnostic only)",
            "val_test_llbench_untouched": True,
            "seeds": SEEDS,
            "epochs": 6,
            "batch_pairs": 32,
            "lr": 1e-3,
            "weight_decay": 0.01,
            "target_head_params": TARGET_HEAD_PARAMS,
        },
        "backbone_metadata": {k: packs[k]["meta"] for k in backbone_order},
        "native_zero_shot": {},
        "dev_and_sriqa": {},
        "loto_unseen_task": {},
        "contrasts_vs_Q0_CLIP_ML": {"dev": {}, "sriqa": {}, "loto": {}},
    }

    # 1. Native Zero-Shot evaluation for Q1, Q2, Q3
    native_sriqa_vecs = {}
    native_dev_preds = {}
    for bname in ["Q1_QualiCLIP", "Q2_HiRQA", "Q3_ReLIQS"]:
        pk = packs[bname]
        sc = pk["native_scores"].numpy()
        k2i = pk["key_to_idx"]
        dev_pr = [1 if sc[k2i[f"fg::{r['image_nameA']}"]] > sc[k2i[f"fg::{r['image_nameB']}"]] else 0 for r in dev_rows]
        sriqa_pr = [1 if sc[k2i[f"sriqa::{r['a']}"]] > sc[k2i[f"sriqa::{r['b']}"]] else 0 for r in sriqa_rows]
        fg_m = summarize_fg(dev_rows, dev_pr)
        sq_m = summarize_sriqa(sriqa_rows, sriqa_pr)
        native_sriqa_vecs[bname] = sq_m["ref_vec"]
        native_dev_preds[bname] = [dev_pr]
        report["native_zero_shot"][bname] = {
            "dev_macro_6task_pct": round(100 * fg_m["macro_6task"], 3),
            "dev_ref_macro_pct": round(100 * fg_m["ref_macro"], 3),
            "dev_non_tie_pct": round(100 * fg_m["non_tie"], 3),
            "dev_by_task_pct": {t: round(100 * fg_m["by_task"][t], 3) for t in TASKS},
            "sriqa_ballot_agreement_pct": round(100 * sq_m["content_ballot_agreement"], 3),
        }
        print(
            f"[NATIVE ZERO-SHOT] {bname:13s}: DEV_6t={100*fg_m['macro_6task']:.2f}% (nt={100*fg_m['non_tie']:.2f}%) | "
            f"SRIQA_ballot={100*sq_m['content_ballot_agreement']:.2f}%",
            flush=True,
        )

    # 2. Frozen head training on TRAIN_INNER -> DEV + SRIQA + 6-fold LOTO
    dev_preds_store = {}
    sriqa_vec_store = {}
    loto_preds_store = {}

    for bname in backbone_order:
        pk = packs[bname]
        X_dev = pk["feats"].to(device)
        k2i = pk["key_to_idx"]

        for head_type in ["C3", "C0_sym"]:
            arm_key = f"{bname}__{head_type}"
            dev_seed_preds = []
            dev_seed_metrics = []
            sriqa_seed_vecs = []
            sriqa_seed_tau0_vecs = []
            t0 = time.monotonic()

            for seed in SEEDS:
                head, n_params, hidden = train_frozen_head(X_dev, train_rows, k2i, head_type, seed, device)
                pr_dev = predict_head(head, head_type, X_dev, dev_rows, k2i, "fg", "image_nameA", "image_nameB", device)
                dev_seed_preds.append(pr_dev)
                dev_seed_metrics.append(summarize_fg(dev_rows, pr_dev))

                pr_sq = predict_head(head, head_type, X_dev, sriqa_rows, k2i, "sriqa", "a", "b", device)
                sriqa_seed_vecs.append(summarize_sriqa(sriqa_rows, pr_sq)["ref_vec"])
                if head_type == "C3":
                    pr_sq_t0 = predict_c3_tau0(head, X_dev, sriqa_rows, k2i, "sriqa", "a", "b", device)
                    sriqa_seed_tau0_vecs.append(summarize_sriqa(sriqa_rows, pr_sq_t0)["ref_vec"])

            dev_preds_store[arm_key] = dev_seed_preds
            mean_sq_vec = np.mean(sriqa_seed_vecs, axis=0)
            sriqa_vec_store[arm_key] = mean_sq_vec
            sq_seed_means = [float(v.mean()) for v in sriqa_seed_vecs]

            arm_entry = {
                "backbone": bname,
                "head": head_type,
                "feature_dim": int(X_dev.shape[1]),
                "head_hidden": hidden,
                "head_trainable_params": n_params,
                "dev_macro_6task_mean_pct": round(100 * float(np.mean([m["macro_6task"] for m in dev_seed_metrics])), 3),
                "dev_macro_6task_sd_pp": round(100 * float(np.std([m["macro_6task"] for m in dev_seed_metrics], ddof=1)), 3),
                "dev_ref_macro_mean_pct": round(100 * float(np.mean([m["ref_macro"] for m in dev_seed_metrics])), 3),
                "dev_ref_macro_sd_pp": round(100 * float(np.std([m["ref_macro"] for m in dev_seed_metrics], ddof=1)), 3),
                "dev_micro_mean_pct": round(100 * float(np.mean([m["micro"] for m in dev_seed_metrics])), 3),
                "dev_non_tie_mean_pct": round(100 * float(np.mean([m["non_tie"] for m in dev_seed_metrics])), 3),
                "dev_by_task_pct": {
                    t: round(100 * float(np.mean([m["by_task"][t] for m in dev_seed_metrics])), 3) for t in TASKS
                },
                "sriqa_ballot_mean_pct": round(100 * float(np.mean(sq_seed_means)), 3),
                "sriqa_ballot_sd_pp": round(100 * float(np.std(sq_seed_means, ddof=1)), 3),
                "elapsed_seconds": round(time.monotonic() - t0, 1),
            }
            if head_type == "C3":
                t0_means = [float(v.mean()) for v in sriqa_seed_tau0_vecs]
                arm_entry["sriqa_ballot_tau0_mean_pct"] = round(100 * float(np.mean(t0_means)), 3)
                sriqa_vec_store[f"{arm_key}__tau0"] = np.mean(sriqa_seed_tau0_vecs, axis=0)
            report["dev_and_sriqa"][arm_key] = arm_entry
            print(
                f"[DEV+SRIQA] {arm_key:22s} (d={X_dev.shape[1]:4d}, params={n_params/1e6:.3f}M): "
                f"DEV_6t={arm_entry['dev_macro_6task_mean_pct']:.2f}±{arm_entry['dev_macro_6task_sd_pp']:.2f}% | "
                f"DEV_ref={arm_entry['dev_ref_macro_mean_pct']:.2f}% | "
                f"SRIQA={arm_entry['sriqa_ballot_mean_pct']:.2f}% ({arm_entry['elapsed_seconds']}s)",
                flush=True,
            )

            # Track C: 6-fold LOTO (train on 5 tasks in TRAIN_INNER -> unseen 6th task in DEV)
            t1 = time.monotonic()
            loto_seed_full_preds = [[None] * len(dev_rows) for _ in SEEDS]
            for held_task in TASKS:
                tr_sub = [r for r in train_rows if r["task"] != held_task]
                dev_idx = [i for i, r in enumerate(dev_rows) if r["task"] == held_task]
                dev_sub = [dev_rows[i] for i in dev_idx]
                for si, seed in enumerate(SEEDS):
                    head, _, _ = train_frozen_head(X_dev, tr_sub, k2i, head_type, seed, device)
                    pr_sub = predict_head(head, head_type, X_dev, dev_sub, k2i, "fg", "image_nameA", "image_nameB", device)
                    for idx_pos, pred_val in zip(dev_idx, pr_sub):
                        loto_seed_full_preds[si][idx_pos] = pred_val

            loto_preds_store[arm_key] = loto_seed_full_preds
            loto_seed_metrics = [summarize_fg(dev_rows, ps) for ps in loto_seed_full_preds]
            loto_entry = {
                "loto_macro_6task_mean_pct": round(100 * float(np.mean([m["macro_6task"] for m in loto_seed_metrics])), 3),
                "loto_macro_6task_sd_pp": round(100 * float(np.std([m["macro_6task"] for m in loto_seed_metrics], ddof=1)), 3),
                "loto_ref_macro_mean_pct": round(100 * float(np.mean([m["ref_macro"] for m in loto_seed_metrics])), 3),
                "loto_by_task_pct": {
                    t: round(100 * float(np.mean([m["by_task"][t] for m in loto_seed_metrics])), 3) for t in TASKS
                },
                "elapsed_seconds": round(time.monotonic() - t1, 1),
            }
            report["loto_unseen_task"][arm_key] = loto_entry
            print(
                f"[LOTO 6-F]  {arm_key:22s}: LOTO_6t={loto_entry['loto_macro_6task_mean_pct']:.2f}±{loto_entry['loto_macro_6task_sd_pp']:.2f}% | "
                f"LOTO_ref={loto_entry['loto_ref_macro_mean_pct']:.2f}% ({loto_entry['elapsed_seconds']}s)",
                flush=True,
            )

        del X_dev
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # 3. Paired cluster Bootstrap 95% CIs vs Q0_CLIP_ML (within each head) + trained vs native zero-shot on SRIQA
    for head_type in ["C3", "C0_sym"]:
        base_key = f"Q0_CLIP_ML__{head_type}"
        for bname in ["Q0_CLIP_L12", "Q1_QualiCLIP", "Q2_HiRQA", "Q3_ReLIQS"]:
            key = f"{bname}__{head_type}"
            cname = f"{key}_vs_{base_key}"
            report["contrasts_vs_Q0_CLIP_ML"]["dev"][cname] = bootstrap_fg_contrast(
                dev_rows, dev_preds_store[key], dev_preds_store[base_key]
            )
            report["contrasts_vs_Q0_CLIP_ML"]["loto"][cname] = bootstrap_fg_contrast(
                dev_rows, loto_preds_store[key], loto_preds_store[base_key]
            )
            report["contrasts_vs_Q0_CLIP_ML"]["sriqa"][cname] = bootstrap_sriqa_contrast(
                sriqa_vec_store[key], sriqa_vec_store[base_key]
            )
            if bname in native_sriqa_vecs:
                report["contrasts_vs_Q0_CLIP_ML"]["sriqa"][f"{key}_vs_native_{bname}"] = bootstrap_sriqa_contrast(
                    sriqa_vec_store[key], native_sriqa_vecs[bname]
                )

    out_path = out_dir / "Q0_Q3_SUMMARY.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"saved": str(out_path)}), flush=True)


if __name__ == "__main__":
    main()
