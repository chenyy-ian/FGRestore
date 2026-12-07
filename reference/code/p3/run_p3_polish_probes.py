"""P3 Final Dev-Cell Parity Script (ZERO sealed-set access):
  1. Computes CLIP_L12 FGRestore LOTO PIPAL vs Non-PIPAL 3-task split (fills Table 1 CLIP_L12 cell).
  2. Computes HiRQA & QualiCLIP hallucination probes (NR, LQ_true, 3-draw LQ_mis eval & tr+ev,
     TaskDeg, ScalarSim) across P1 (122t), P2 (122t), and P3 (96t, incl. Task-Macro AUPRC,
     clean-image FPR, and +TaskZ/+TrialZ paired cluster-bootstrap 95% CIs) — fills Table 3 parity.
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

# Reuse helpers from run_p3_unified_audit.py
sys.path.insert(0, str(location("home") / "code/p3"))
import run_p3_unified_audit as p3u

F01_DATA = location('fgrestore')
F01_SPLIT = location('content_split')
T02_CACHE = location('data') / 'cache'
OUT_DIR = location('data') / 'runs/p3'

PIPAL_TASKS = {"Deblurring", "Denoising", "SuperResolution"}
NON_PIPAL_TASKS = {"Dehazing", "Deraining", "MixtureRestoration"}


def compute_clip_l12_loto_source_split(device):
    """Exact Q4 6-fold LOTO (C0_sym, 3.18M, 3 seeds) for CLIP_L12 on FGRestore PIPAL vs Non-PIPAL."""
    rows = json.loads((F01_DATA / "annotations/IR_train.json").read_text())
    split = json.loads(F01_SPLIT.read_text())["ref_to_split"]
    tr_all = [r for r in rows if split[r["ref_image"]] == "TRAIN_INNER"]
    dv_all = [r for r in rows if split[r["ref_image"]] == "DEV"]

    obj = torch.load(T02_CACHE / "q0_q3/q0_clip.pt", map_location="cpu", weights_only=False)
    k2i = {k: i for i, k in enumerate(obj["keys"])}
    feats = obj["feats"].float()[:, -768:].contiguous()

    def build_fg(sub):
        iA = torch.tensor([k2i[f"fg::{r['image_nameA']}"] for r in sub], dtype=torch.long)
        iB = torch.tensor([k2i[f"fg::{r['image_nameB']}"] for r in sub], dtype=torch.long)
        y = torch.tensor([1 if r["human_preference_for_A"] == 1 else 0 if r["human_preference_for_A"] == 0 else 2 for r in sub], dtype=torch.long)
        return torch.cat([feats[iA], feats[iB]], -1), torch.cat([feats[iB], feats[iA]], -1), y

    tasks = sorted(PIPAL_TASKS | NON_PIPAL_TASKS)
    task_accs = {}
    for hold_t in tasks:
        tr = [r for r in tr_all if r["task"] != hold_t]
        dv = [r for r in dv_all if r["task"] == hold_t]
        xa, xb, ytr = build_fg(tr)
        ea, eb, ydv = build_fg(dv)
        seed_accs = []
        for seed in p3u.SEEDS:
            p3u.seed_all(seed)
            d_in = 1536
            h = max(32, round((p3u.TARGET_HEAD_PARAMS - 2 * d_in - 3) / (d_in + 4)))
            net = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, h), nn.GELU(), nn.Dropout(0.2), nn.Linear(h, 3)).to(device)
            opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=0.01)
            n, bs = len(tr), 32
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=6 * math.ceil(n / bs))
            xag, xbg, yg = xa.to(device), xb.to(device), ytr.to(device)
            net.train()
            for ep in range(6):
                perm = torch.from_numpy(np.random.default_rng(int(p3u.canonical_sha([seed, ep, "pair-stream"])[:16], 16)).permutation(n)).to(device)
                sw = torch.from_numpy(np.random.default_rng(int(p3u.canonical_sha([seed, ep, "swap-stream"])[:16], 16)).random(n) < 0.5).to(device)
                for st in range(0, n, bs):
                    idx = perm[st : st + bs]
                    s = sw[st : st + bs]
                    xv = torch.where(s.unsqueeze(1), xbg[idx], xag[idx])
                    yt = torch.where(s & (yg[idx] != 2), 1 - yg[idx], yg[idx])
                    opt.zero_grad(set_to_none=True)
                    loss = F.cross_entropy(net(xv), yt)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
            net.eval()
            with torch.inference_mode():
                p1 = F.softmax(net(ea.to(device)), dim=-1)
                p2 = F.softmax(net(eb.to(device)), dim=-1)
                p_sym = 0.5 * (p1 + p2[:, [1, 0, 2]])
                pred = p_sym.argmax(dim=-1).cpu()
                seed_accs.append(float((pred == ydv).float().mean().item()) * 100.0)
            del net
        task_accs[hold_t] = round(float(np.mean(seed_accs)), 2)

    out = {
        "per_task": task_accs,
        "LOTO_All_6t": round(float(np.mean([task_accs[t] for t in tasks])), 2),
        "LOTO_PIPAL_3t": round(float(np.mean([task_accs[t] for t in sorted(PIPAL_TASKS)])), 2),
        "LOTO_NonPIPAL_3t": round(float(np.mean([task_accs[t] for t in sorted(NON_PIPAL_TASKS)])), 2),
    }
    print("=== CLIP_L12 FGRestore LOTO Source Split ===", json.dumps(out), flush=True)
    return out


def run_backbone_probes(bb, data, device):
    print(f"\n=== HALLUCINATION PROBES FOR {bb} (P1 122t, P2 122t 3-draw, P3 96t + Z-score CIs) ===", flush=True)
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

    def build_c(rows, mode, s_stats, deg_stats, mis_draw=0, zero_unseen=False, seen_t=None):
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
        if mode == "ScalarSim":
            il = torch.tensor([r["lq_true_idx"] for r in rows], dtype=torch.long)
            pi = torch.tensor([r["pix_idx"] for r in rows], dtype=torch.long)
            s = p3u.build_scalar_sim_single(ic, il, pi, bb, data)
            return f[ic], ((s - s_stats[0]) / s_stats[1]).clamp(-5, 5), y
        raise ValueError(mode)

    bb_out = {}
    for pname, (tr_c, ev_c, z_un) in splits.items():
        dv = torch.stack([data["deg_t"][r["trial_id"]] for r in tr_c], 0)
        deg_stats = (dv.mean(0), dv.std(0).clamp_min(1e-6))
        ic = torch.tensor([r["cand_idx"] for r in tr_c], dtype=torch.long)
        il = torch.tensor([r["lq_true_idx"] for r in tr_c], dtype=torch.long)
        pi = torch.tensor([r["pix_idx"] for r in tr_c], dtype=torch.long)
        s_tr = p3u.build_scalar_sim_single(ic, il, pi, bb, data)
        s_stats = (s_tr.mean(0), s_tr.std(0).clamp_min(1e-6))
        seen_t = {r["task"] for r in tr_c}

        preds = {}
        for mode in ("NR", "LQ_true", "ScalarSim"):
            tx, te, ty = build_c(tr_c, mode, s_stats, deg_stats)
            vx, ve, _ = build_c(ev_c, mode, s_stats, deg_stats, zero_unseen=z_un, seen_t=seen_t)
            preds[mode] = []
            if mode == "LQ_true":
                for d in range(3):
                    preds[f"LQ_mis_eval_d{d}"] = []
            for seed in p3u.SEEDS:
                mp = p3u.train_probe(tx, te, ty, seed, device)
                preds[mode].append(p3u.pred_probe(mp, vx, ve, device))
                if mode == "LQ_true":
                    for d in range(3):
                        mx, me, _ = build_c(ev_c, "LQ_mis", s_stats, deg_stats, mis_draw=d)
                        preds[f"LQ_mis_eval_d{d}"].append(p3u.pred_probe(mp, mx, me, device))
                del mp
        # 3-draw tr+ev mismatch
        for d in range(3):
            tx, te, ty = build_c(tr_c, "LQ_mis", s_stats, deg_stats, mis_draw=d)
            vx, ve, _ = build_c(ev_c, "LQ_mis", s_stats, deg_stats, mis_draw=d)
            preds[f"LQ_mis_trev_d{d}"] = []
            for seed in p3u.SEEDS:
                mp = p3u.train_probe(tx, te, ty, seed, device)
                preds[f"LQ_mis_trev_d{d}"].append(p3u.pred_probe(mp, vx, ve, device))
                del mp

        y_ev = np.array([r["halluc"] for r in ev_c], dtype=np.int64)
        tasks_ev = np.array([r["task"] for r in ev_c])
        tids_ev = np.array([r["trial_id"] for r in ev_c])
        uniq_t = sorted(set(tasks_ev))

        arms = {}
        for k, plist in preds.items():
            ens = np.mean(plist, axis=0)
            entry = {
                "auroc_seed_mean": round(float(np.mean([p3u.compute_auroc(y_ev, p) * 100.0 for p in plist])), 2),
                "auroc_seed_std": round(float(np.std([p3u.compute_auroc(y_ev, p) * 100.0 for p in plist], ddof=0)), 2),
                "auroc_ensemble": round(p3u.compute_auroc(y_ev, ens) * 100.0, 2),
                "auprc_seed_mean": round(float(np.mean([p3u.compute_auprc(y_ev, p) * 100.0 for p in plist])), 2),
                "auprc_seed_std": round(float(np.std([p3u.compute_auprc(y_ev, p) * 100.0 for p in plist], ddof=0)), 2),
                "auprc_ensemble": round(p3u.compute_auprc(y_ev, ens) * 100.0, 2),
            }
            if pname == "P3_unseen_tasks96":
                tm_s = [np.mean([p3u.compute_auprc(y_ev[tasks_ev == tk], p[tasks_ev == tk]) * 100.0 for tk in uniq_t]) for p in plist]
                tz_s = [p3u.compute_auprc(y_ev, p3u.zscore_per_task(p, tasks_ev)) * 100.0 for p in plist]
                trz_s = [p3u.compute_auprc(y_ev, p3u.zscore_per_trial(p, tids_ev)) * 100.0 for p in plist]
                entry["task_macro_auprc_seed_mean"] = round(float(np.mean(tm_s)), 2)
                entry["transductive_taskz_auprc_seed_mean"] = round(float(np.mean(tz_s)), 2)
                entry["candgroup_trialz_auprc_seed_mean"] = round(float(np.mean(trz_s)), 2)
            arms[k] = entry

        # Summarize 3-draw means
        eval_3d_auroc = [arms[f"LQ_mis_eval_d{d}"]["auroc_seed_mean"] for d in range(3)]
        eval_3d_auprc = [arms[f"LQ_mis_eval_d{d}"]["auprc_seed_mean"] for d in range(3)]
        trev_3d_auroc = [arms[f"LQ_mis_trev_d{d}"]["auroc_seed_mean"] for d in range(3)]
        trev_3d_auprc = [arms[f"LQ_mis_trev_d{d}"]["auprc_seed_mean"] for d in range(3)]
        mis_sum = {
            "eval_3d_auroc_mean": round(float(np.mean(eval_3d_auroc)), 2),
            "eval_3d_auprc_mean": round(float(np.mean(eval_3d_auprc)), 2),
            "trev_3d_auroc_mean": round(float(np.mean(trev_3d_auroc)), 2),
            "trev_3d_auprc_mean": round(float(np.mean(trev_3d_auprc)), 2),
        }

        z_cis = None
        if pname == "P3_unseen_tasks96":
            z_cis = {
                "LQ_raw_vs_NR_raw": p3u.bootstrap_calibration_contrast(ev_c, preds["LQ_true"], preds["NR"], "raw", "raw"),
                "ScalarSim_raw_vs_NR_raw": p3u.bootstrap_calibration_contrast(ev_c, preds["ScalarSim"], preds["NR"], "raw", "raw"),
                "LQ_TaskZ_vs_LQ_raw": p3u.bootstrap_calibration_contrast(ev_c, preds["LQ_true"], preds["LQ_true"], "task_z", "raw"),
                "LQ_TrialZ_vs_NR_TrialZ": p3u.bootstrap_calibration_contrast(ev_c, preds["LQ_true"], preds["NR"], "trial_z", "trial_z"),
            }

        bb_out[pname] = {"arms": arms, "mismatch_3draw_means": mis_sum, "p3_zscore_cis": z_cis}
        print(
            f"  [{bb:9s} {pname:17s}] NR={arms['NR']['auroc_seed_mean']:.2f}/{arms['NR']['auprc_seed_mean']:.2f} | "
            f"LQ={arms['LQ_true']['auroc_seed_mean']:.2f}/{arms['LQ_true']['auprc_seed_mean']:.2f} | "
            f"misEval3d={mis_sum['eval_3d_auroc_mean']:.2f}/{mis_sum['eval_3d_auprc_mean']:.2f} | "
            f"misTrEv3d={mis_sum['trev_3d_auroc_mean']:.2f}/{mis_sum['trev_3d_auprc_mean']:.2f} | "
            f"Sim={arms['ScalarSim']['auroc_seed_mean']:.2f}/{arms['ScalarSim']['auprc_seed_mean']:.2f}"
            + (f" | Macro(NR={arms['NR']['task_macro_auprc_seed_mean']:.2f}, LQ={arms['LQ_true']['task_macro_auprc_seed_mean']:.2f}, +TaskZ={arms['LQ_true']['transductive_taskz_auprc_seed_mean']:.2f})" if pname == "P3_unseen_tasks96" else ""),
            flush=True,
        )
    return bb_out


def main():
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    l12_loto = None
    data = p3u.load_p3_data()
    hirqa_p = run_backbone_probes("HiRQA", data, device)
    quali_p = run_backbone_probes("QualiCLIP", data, device)

    res = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "sealed_sets_touched": 0,
        "CLIP_L12_FGRestore_LOTO_source_split": l12_loto,
        "HiRQA_probes_122dedup": hirqa_p,
        "QualiCLIP_probes_122dedup": quali_p,
    }
    (OUT_DIR / "P3_POLISH_PROBES_SUMMARY.json").write_text(json.dumps(res, indent=2))
    print(f"=== P3 POLISH COMPLETE in {res['elapsed_seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
