"""Gate Q4 Comprehensive Statistical Qualification & Decoupling Suite.

Runs on 1 RTX 5090 GPU (~4-5 min) using pre-cached features in ${DATA}/cache/:
  Part 1: Direct paired 100-content Bootstrap 95% CIs on SRIQA-Bench vs Step 4D baselines
          (FGResQ_v1_raw, FGResQ_v1_sym, ReLIQS native, RQI_direct_sym).
  Part 2: Pair-level error complementarity (Q0_CLIP_ML vs Q2_HiRQA / Q1_QualiCLIP) on DEV & SRIQA,
          PLUS strong simple fixed-weight 0.5/0.5 probability/logit fusion (zero extra training)
          AND equal-capacity (3.18M) concatenated feature fusion ([Q0+Q2], [Q0+Q1]).
  Part 3: LOTO source-disjoint decomposition with exact 104-ref Cluster Bootstrap 95% CIs:
          PIPAL-overlap 3 tasks (Denoising, MixtureRestoration, SuperResolution) vs
          Non-PIPAL unseen-source 3 tasks (Deblurring, Dehazing, Deraining).
  Part 4: Resolution (native vs 224) & Quality-Pretraining (HiRQA vs ImageNet-1K ResNet-50) decoupling.

Strictly ZERO access to FGRestore VAL, OFFICIAL_TEST, or LL-Bench.
"""

from fgrestore.paths import location, artifact_path
import argparse
import collections
import datetime
import json
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "4"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import numpy as np
import torch
from torch.nn import functional as F
import train_eval_q0_q3 as tq

T02_OUT = location('data')
STEP4D_PREDS_PATH = location('f01_scores')
SRIQA_PAIRS_PATH = location('sriqa_pairs')

PIPAL_TASKS = ["Denoising", "MixtureRestoration", "SuperResolution"]
NON_PIPAL_TASKS = ["Deblurring", "Dehazing", "Deraining"]
SEEDS = tq.SEEDS


@torch.no_grad()
def predict_logits_and_preds(head, head_type, X_dev, rows, key_to_idx, prefix, key_a, key_b, device):
    head.eval()
    ia = torch.tensor([key_to_idx[f"{prefix}::{r[key_a]}"] for r in rows], dtype=torch.long, device=device)
    ib = torch.tensor([key_to_idx[f"{prefix}::{r[key_b]}"] for r in rows], dtype=torch.long, device=device)
    logits_all = []
    for st in range(0, len(rows), 512):
        a = X_dev[ia[st : st + 512]]
        b = X_dev[ib[st : st + 512]]
        if head_type == "C3":
            lg = head(a, b)
        elif head_type == "C0_sym":
            ab = head(a, b)
            ba = head(b, a)[:, [1, 0, 2]]
            lg = 0.5 * (ab + ba)
        logits_all.append(lg.cpu())
    logits = torch.cat(logits_all, dim=0)
    probs = F.softmax(logits, dim=-1).numpy()
    preds = logits.argmax(-1).tolist()
    return probs, preds


def load_all_packs(cache_dir):
    files = {
        "Q0_CLIP_ML": "q0_clip.pt",
        "Q1_QualiCLIP": "q1_qualiclip.pt",
        "Q1_QualiCLIP_224": "q1_qualiclip_224.pt",
        "Q2_HiRQA": "q2_hirqa.pt",
        "Q2_HiRQA_224": "q2_hirqa_224.pt",
        "Q2_RN50_IMNET_native": "q2_rn50_imnet_native.pt",
        "Q2_RN50_IMNET_224": "q2_rn50_imnet_224.pt",
    }
    packs = {}
    for label, fn in files.items():
        obj = torch.load(cache_dir / fn, map_location="cpu", weights_only=False)
        packs[label] = {
            "key_to_idx": {k: i for i, k in enumerate(obj["keys"])},
            "feats": obj["feats"].float(),
            "native_scores": obj["native_scores"].float() if obj["native_scores"] is not None else None,
            "meta": obj["meta"],
        }
    # Concatenated feature packs (each block already unit-normed -> equal L2 contribution!)
    k2i_ref = packs["Q0_CLIP_ML"]["key_to_idx"]
    for cname, a_name, b_name in [
        ("CONCAT_Q0_Q2", "Q0_CLIP_ML", "Q2_HiRQA"),
        ("CONCAT_Q0_Q1", "Q0_CLIP_ML", "Q1_QualiCLIP"),
    ]:
        assert packs[a_name]["key_to_idx"] == packs[b_name]["key_to_idx"]
        # Scale blocks so each backbone contributes equal total L2 norm (Q0 has 4 unit blocks -> norm 2.0; Q1/Q2 has 1 unit block -> norm 1.0 -> normalize each backbone to unit norm!)
        fa = F.normalize(packs[a_name]["feats"], dim=-1)
        fb = F.normalize(packs[b_name]["feats"], dim=-1)
        packs[cname] = {
            "key_to_idx": k2i_ref,
            "feats": torch.cat([fa, fb], dim=-1).contiguous(),
            "native_scores": None,
            "meta": {"arch": f"Equal-norm concat [{a_name} (unit L2), {b_name} (unit L2)]", "feature_dim": int(fa.shape[1] + fb.shape[1])},
        }
    return packs


def bootstrap_fg_subset_contrast(rows, preds_a_seeds, preds_b_seeds, task_subset):
    sub_idx = [i for i, r in enumerate(rows) if r["task"] in task_subset]
    sub_rows = [rows[i] for i in sub_idx]
    sub_a = [[ps[i] for i in sub_idx] for ps in preds_a_seeds]
    sub_b = [[ps[i] for i in sub_idx] for ps in preds_b_seeds]

    refs = sorted({r["ref_image"] for r in sub_rows})
    ref_idx = {ref: i for i, ref in enumerate(refs)}
    n_refs = len(refs)
    t_list = list(task_subset)
    t_idx = {t: i for i, t in enumerate(t_list)}
    n_t = len(t_list)

    cnt_all = np.zeros(n_refs)
    ha_all = np.zeros(n_refs)
    hb_all = np.zeros(n_refs)
    cnt_t = np.zeros((n_refs, n_t))
    ha_t = np.zeros((n_refs, n_t))
    hb_t = np.zeros((n_refs, n_t))

    for i, r in enumerate(sub_rows):
        ri = ref_idx[r["ref_image"]]
        ti = t_idx[r["task"]]
        y = r["label"]
        ca = float(np.mean([int(ps[i] == y) for ps in sub_a]))
        cb = float(np.mean([int(ps[i] == y) for ps in sub_b]))
        cnt_all[ri] += 1.0
        ha_all[ri] += ca
        hb_all[ri] += cb
        cnt_t[ri, ti] += 1.0
        ha_t[ri, ti] += ca
        hb_t[ri, ti] += cb

    ref_diff = ha_all / cnt_all - hb_all / cnt_all
    ta = ha_t.sum(0) / cnt_t.sum(0)
    tb = hb_t.sum(0) / cnt_t.sum(0)
    pt_t = float(np.mean(ta - tb))
    pt_r = float(ref_diff.mean())

    rng = np.random.default_rng(tq.BOOT_SEED)
    bt = np.empty(tq.BOOT_REPS)
    br = np.empty(tq.BOOT_REPS)
    for b in range(tq.BOOT_REPS):
        ix = rng.integers(0, n_refs, size=n_refs)
        br[b] = ref_diff[ix].mean()
        ct = cnt_t[ix].sum(0)
        dt = ha_t[ix].sum(0) / np.maximum(ct, 1.0) - hb_t[ix].sum(0) / np.maximum(ct, 1.0)
        bt[b] = dt[ct > 0].mean()

    def pack(pt, arr):
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"diff_pp": round(100 * pt, 3), "ci_low_pp": round(100 * float(lo), 3), "ci_high_pp": round(100 * float(hi), 3)}

    return {
        "n_refs": n_refs,
        "n_pairs": len(sub_rows),
        "macro_subset_mean_A_pct": round(100 * float(np.mean(ta)), 3),
        "macro_subset_mean_B_pct": round(100 * float(np.mean(tb)), 3),
        "macro_subset_diff": pack(pt_t, bt),
        "ref_macro_diff": pack(pt_r, br),
        "ref_wtl": {
            "wins": int(np.sum(ref_diff > 1e-12)),
            "ties": int(np.sum(np.abs(ref_diff) <= 1e-12)),
            "losses": int(np.sum(ref_diff < -1e-12)),
        },
    }


def complementarity_fg(rows, preds_a_seeds, preds_b_seeds):
    """Exact 2x2 seed-averaged complementarity on FGRestore pairs."""
    br = ao = bo = bw = 0.0
    n = len(rows)
    ns = len(preds_a_seeds)
    for i, r in enumerate(rows):
        y = r["label"]
        for pa, pb in zip(preds_a_seeds, preds_b_seeds):
            ca = int(pa[i] == y)
            cb = int(pb[i] == y)
            if ca and cb:
                br += 1.0 / ns
            elif ca and not cb:
                ao += 1.0 / ns
            elif not ca and cb:
                bo += 1.0 / ns
            else:
                bw += 1.0 / ns
    return {
        "n_pairs": n,
        "both_right_pct": round(100 * br / n, 3),
        "A_only_right_pct": round(100 * ao / n, 3),
        "B_only_right_pct": round(100 * bo / n, 3),
        "both_wrong_pct": round(100 * bw / n, 3),
        "oracle_union_pct": round(100 * (br + ao + bo) / n, 3),
        "A_acc_pct": round(100 * (br + ao) / n, 3),
        "B_acc_pct": round(100 * (br + bo) / n, 3),
    }


def complementarity_sriqa(sriqa_rows, preds_a_seeds, preds_b_seeds):
    """Complementarity on SRIQA pairs using plurality consensus pairs & ballot-agreement oracle."""
    votes = np.array([r["votes"] for r in sriqa_rows], dtype=float)
    nv = np.array([r["n_votes"] for r in sriqa_rows], dtype=float)
    n = len(sriqa_rows)
    ns = len(preds_a_seeds)

    # Consensus 2x2 (pairs with unique plurality consensus)
    cons_idx = [i for i, r in enumerate(sriqa_rows) if r.get("consensus") is not None]
    br = ao = bo = bw = 0.0
    for i in cons_idx:
        y = sriqa_rows[i]["consensus"]
        for pa, pb in zip(preds_a_seeds, preds_b_seeds):
            ca = int(pa[i] == y)
            cb = int(pb[i] == y)
            if ca and cb:
                br += 1.0 / ns
            elif ca and not cb:
                ao += 1.0 / ns
            elif not ca and cb:
                bo += 1.0 / ns
            else:
                bw += 1.0 / ns
    nc = len(cons_idx)

    # Ballot agreement oracle (max of A, B ballot agreement per pair)
    ag_a_list, ag_b_list, ag_or_list = [], [], []
    for pa, pb in zip(preds_a_seeds, preds_b_seeds):
        aa = votes[np.arange(n), np.array(pa)] / nv
        ab = votes[np.arange(n), np.array(pb)] / nv
        ag_a_list.append(float(aa.mean()))
        ag_b_list.append(float(ab.mean()))
        ag_or_list.append(float(np.maximum(aa, ab).mean()))

    return {
        "n_consensus_pairs": nc,
        "both_right_cons_pct": round(100 * br / nc, 3),
        "A_only_right_cons_pct": round(100 * ao / nc, 3),
        "B_only_right_cons_pct": round(100 * bo / nc, 3),
        "both_wrong_cons_pct": round(100 * bw / nc, 3),
        "oracle_union_cons_pct": round(100 * (br + ao + bo) / nc, 3),
        "ballot_A_pct": round(100 * float(np.mean(ag_a_list)), 3),
        "ballot_B_pct": round(100 * float(np.mean(ag_b_list)), 3),
        "ballot_oracle_max_pct": round(100 * float(np.mean(ag_or_list)), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)

    train_rows, dev_rows, sriqa_rows = tq.load_data()
    packs = load_all_packs(T02_OUT / "cache")

    # Load Step 4D published baselines on restoration-only 4,500 pairs
    sriqa_all = json.loads(SRIQA_PAIRS_PATH.read_text())
    rest_mask = [i for i, r in enumerate(sriqa_all) if r.get("restoration_only") and r.get("eligible")]
    assert len(rest_mask) == 4500
    step4d = json.loads(STEP4D_PREDS_PATH.read_text())
    step4d_vecs = {}
    for mname in ["FGResQ_v1_raw", "FGResQ_v1_sym", "ReLIQS", "RQI_direct_sym", "HiRQA"]:
        raw_preds = step4d[mname]["official"]
        pr = [raw_preds[i] for i in rest_mask]
        sm = tq.summarize_sriqa(sriqa_rows, pr)
        step4d_vecs[mname] = sm["ref_vec"]
        print(f"[STEP4D PARITY] {mname:16s}: SRIQA ballot={100*sm['content_ballot_agreement']:.2f}%", flush=True)
    assert abs(100 * step4d_vecs["FGResQ_v1_raw"].mean() - 70.90) < 0.05
    assert abs(100 * step4d_vecs["ReLIQS"].mean() - 71.90) < 0.05

    backbone_list = [
        "Q0_CLIP_ML",
        "Q1_QualiCLIP",
        "Q1_QualiCLIP_224",
        "Q2_HiRQA",
        "Q2_HiRQA_224",
        "Q2_RN50_IMNET_native",
        "Q2_RN50_IMNET_224",
        "CONCAT_Q0_Q2",
        "CONCAT_Q0_Q1",
    ]

    out_dir = T02_OUT / "runs/gate_q4"
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_probs, dev_preds = {}, {}
    sriqa_probs, sriqa_preds, sriqa_vecs = {}, {}, {}
    loto_probs, loto_preds = {}, {}

    summary = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "step4d_sriqa_baselines_pct": {k: round(100 * float(v.mean()), 3) for k, v in step4d_vecs.items()},
        "models": {},
        "fixed_fusion": {},
        "part1_sriqa_vs_step4d_baselines": {},
        "part2_complementarity": {"dev": {}, "sriqa": {}},
        "part2_fusion_contrasts": {"dev": {}, "loto": {}, "sriqa": {}},
        "part3_loto_source_split": {},
        "part4_decoupling_contrasts": {"dev": {}, "loto_all": {}, "loto_non_pipal": {}, "loto_pipal": {}, "sriqa": {}},
    }

    for bname in backbone_list:
        pk = packs[bname]
        X_dev = pk["feats"].to(device)
        k2i = pk["key_to_idx"]
        for head_type in ["C3", "C0_sym"]:
            key = f"{bname}__{head_type}"
            t0 = time.monotonic()
            dp_s, dpr_s, dm_s = [], [], []
            sp_s, spr_s, sv_s = [], [], []
            for seed in SEEDS:
                head, n_params, hidden = tq.train_frozen_head(X_dev, train_rows, k2i, head_type, seed, device)
                prb_d, prd_d = predict_logits_and_preds(head, head_type, X_dev, dev_rows, k2i, "fg", "image_nameA", "image_nameB", device)
                dp_s.append(prb_d)
                dpr_s.append(prd_d)
                dm_s.append(tq.summarize_fg(dev_rows, prd_d))

                prb_s, prd_s = predict_logits_and_preds(head, head_type, X_dev, sriqa_rows, k2i, "sriqa", "a", "b", device)
                sp_s.append(prb_s)
                spr_s.append(prd_s)
                sv_s.append(tq.summarize_sriqa(sriqa_rows, prd_s)["ref_vec"])

            dev_probs[key] = dp_s
            dev_preds[key] = dpr_s
            sriqa_probs[key] = sp_s
            sriqa_preds[key] = spr_s
            sriqa_vecs[key] = np.mean(sv_s, axis=0)

            # 6-fold LOTO
            lp_s = [np.zeros((len(dev_rows), 3), dtype=float) for _ in SEEDS]
            lpr_s = [[None] * len(dev_rows) for _ in SEEDS]
            for held_task in tq.TASKS:
                tr_sub = [r for r in train_rows if r["task"] != held_task]
                dev_idx = [i for i, r in enumerate(dev_rows) if r["task"] == held_task]
                dev_sub = [dev_rows[i] for i in dev_idx]
                for si, seed in enumerate(SEEDS):
                    head, _, _ = tq.train_frozen_head(X_dev, tr_sub, k2i, head_type, seed, device)
                    prb_sub, prd_sub = predict_logits_and_preds(head, head_type, X_dev, dev_sub, k2i, "fg", "image_nameA", "image_nameB", device)
                    for row_i, p_vec, pr_val in zip(dev_idx, prb_sub, prd_sub):
                        lp_s[si][row_i] = p_vec
                        lpr_s[si][row_i] = pr_val

            loto_probs[key] = lp_s
            loto_preds[key] = lpr_s
            lm_s = [tq.summarize_fg(dev_rows, ps) for ps in lpr_s]
            loto_pipal = [float(np.mean([m["by_task"][t] for t in PIPAL_TASKS])) for m in lm_s]
            loto_non_pipal = [float(np.mean([m["by_task"][t] for t in NON_PIPAL_TASKS])) for m in lm_s]

            entry = {
                "backbone": bname,
                "head": head_type,
                "dim": int(X_dev.shape[1]),
                "params": n_params,
                "dev_6t_pct": round(100 * float(np.mean([m["macro_6task"] for m in dm_s])), 3),
                "dev_6t_sd": round(100 * float(np.std([m["macro_6task"] for m in dm_s], ddof=1)), 3),
                "dev_ref_pct": round(100 * float(np.mean([m["ref_macro"] for m in dm_s])), 3),
                "loto_6t_pct": round(100 * float(np.mean([m["macro_6task"] for m in lm_s])), 3),
                "loto_ref_pct": round(100 * float(np.mean([m["ref_macro"] for m in lm_s])), 3),
                "loto_pipal_3t_pct": round(100 * float(np.mean(loto_pipal)), 3),
                "loto_non_pipal_3t_pct": round(100 * float(np.mean(loto_non_pipal)), 3),
                "loto_by_task_pct": {t: round(100 * float(np.mean([m["by_task"][t] for m in lm_s])), 3) for t in tq.TASKS},
                "sriqa_ballot_pct": round(100 * float(sriqa_vecs[key].mean()), 3),
                "sriqa_ballot_sd": round(100 * float(np.std([v.mean() for v in sv_s], ddof=1)), 3),
                "sec": round(time.monotonic() - t0, 1),
            }
            summary["models"][key] = entry
            print(
                f"[MODEL] {key:30s}: DEV={entry['dev_6t_pct']:.2f}% (ref {entry['dev_ref_pct']:.2f}%) | "
                f"LOTO={entry['loto_6t_pct']:.2f}% (PIPAL={entry['loto_pipal_3t_pct']:.2f}%, NonP={entry['loto_non_pipal_3t_pct']:.2f}%) | "
                f"SRIQA={entry['sriqa_ballot_pct']:.2f}% ({entry['sec']}s)",
                flush=True,
            )
        del X_dev
        torch.cuda.empty_cache()

    # Fixed-weight probability fusion (0.5/0.5 and 1/3 equal weight; zero training/tuning!)
    for head_type in ["C3", "C0_sym"]:
        combos = [
            (f"FUSE_AVG_Q0_Q2__{head_type}", [f"Q0_CLIP_ML__{head_type}", f"Q2_HiRQA__{head_type}"]),
            (f"FUSE_AVG_Q0_Q1__{head_type}", [f"Q0_CLIP_ML__{head_type}", f"Q1_QualiCLIP__{head_type}"]),
            (f"FUSE_AVG_Q0_Q1_Q2__{head_type}", [f"Q0_CLIP_ML__{head_type}", f"Q1_QualiCLIP__{head_type}", f"Q2_HiRQA__{head_type}"]),
        ]
        for fname, members in combos:
            d_pr, l_pr, s_pr, s_vecs = [], [], [], []
            for si in range(len(SEEDS)):
                dp = np.mean([dev_probs[m][si] for m in members], axis=0).argmax(-1).tolist()
                lp = np.mean([loto_probs[m][si] for m in members], axis=0).argmax(-1).tolist()
                sp = np.mean([sriqa_probs[m][si] for m in members], axis=0).argmax(-1).tolist()
                d_pr.append(dp)
                l_pr.append(lp)
                s_pr.append(sp)
                s_vecs.append(tq.summarize_sriqa(sriqa_rows, sp)["ref_vec"])
            dev_preds[fname] = d_pr
            loto_preds[fname] = l_pr
            sriqa_preds[fname] = s_pr
            sriqa_vecs[fname] = np.mean(s_vecs, axis=0)
            dm = [tq.summarize_fg(dev_rows, p) for p in d_pr]
            lm = [tq.summarize_fg(dev_rows, p) for p in l_pr]
            f_entry = {
                "members": members,
                "dev_6t_pct": round(100 * float(np.mean([m["macro_6task"] for m in dm])), 3),
                "dev_ref_pct": round(100 * float(np.mean([m["ref_macro"] for m in dm])), 3),
                "loto_6t_pct": round(100 * float(np.mean([m["macro_6task"] for m in lm])), 3),
                "loto_ref_pct": round(100 * float(np.mean([m["ref_macro"] for m in lm])), 3),
                "loto_pipal_3t_pct": round(100 * float(np.mean([np.mean([m["by_task"][t] for t in PIPAL_TASKS]) for m in lm])), 3),
                "loto_non_pipal_3t_pct": round(100 * float(np.mean([np.mean([m["by_task"][t] for t in NON_PIPAL_TASKS]) for m in lm])), 3),
                "sriqa_ballot_pct": round(100 * float(sriqa_vecs[fname].mean()), 3),
            }
            summary["fixed_fusion"][fname] = f_entry
            print(
                f"[FUSE]  {fname:30s}: DEV={f_entry['dev_6t_pct']:.2f}% (ref {f_entry['dev_ref_pct']:.2f}%) | "
                f"LOTO={f_entry['loto_6t_pct']:.2f}% (PIPAL={f_entry['loto_pipal_3t_pct']:.2f}%, NonP={f_entry['loto_non_pipal_3t_pct']:.2f}%) | "
                f"SRIQA={f_entry['sriqa_ballot_pct']:.2f}%",
                flush=True,
            )

    # Part 1: Direct paired SRIQA CIs vs Step 4D baselines
    for mkey in [
        "Q2_HiRQA__C3", "Q2_HiRQA__C0_sym",
        "Q1_QualiCLIP__C3", "Q1_QualiCLIP__C0_sym",
        "FUSE_AVG_Q0_Q2__C3", "FUSE_AVG_Q0_Q2__C0_sym",
        "FUSE_AVG_Q0_Q1_Q2__C0_sym",
        "CONCAT_Q0_Q2__C3", "CONCAT_Q0_Q2__C0_sym",
    ]:
        summary["part1_sriqa_vs_step4d_baselines"][mkey] = {
            f"vs_{b}": tq.bootstrap_sriqa_contrast(sriqa_vecs[mkey], step4d_vecs[b])
            for b in ["FGResQ_v1_raw", "FGResQ_v1_sym", "ReLIQS", "RQI_direct_sym"]
        }

    # Part 2: Error complementarity & fusion contrasts
    for head_type in ["C3", "C0_sym"]:
        q0, q1, q2 = f"Q0_CLIP_ML__{head_type}", f"Q1_QualiCLIP__{head_type}", f"Q2_HiRQA__{head_type}"
        summary["part2_complementarity"]["dev"][f"Q0_vs_Q2__{head_type}"] = complementarity_fg(dev_rows, dev_preds[q0], dev_preds[q2])
        summary["part2_complementarity"]["dev"][f"Q0_vs_Q1__{head_type}"] = complementarity_fg(dev_rows, dev_preds[q0], dev_preds[q1])
        summary["part2_complementarity"]["sriqa"][f"Q0_vs_Q2__{head_type}"] = complementarity_sriqa(sriqa_rows, sriqa_preds[q0], sriqa_preds[q2])
        summary["part2_complementarity"]["sriqa"][f"Q0_vs_Q1__{head_type}"] = complementarity_sriqa(sriqa_rows, sriqa_preds[q0], sriqa_preds[q1])

        for cand, ref in [
            (f"FUSE_AVG_Q0_Q2__{head_type}", q0),
            (f"FUSE_AVG_Q0_Q2__{head_type}", q2),
            (f"CONCAT_Q0_Q2__{head_type}", q0),
            (f"CONCAT_Q0_Q2__{head_type}", q2),
            (f"CONCAT_Q0_Q2__{head_type}", f"FUSE_AVG_Q0_Q2__{head_type}"),
            (f"FUSE_AVG_Q0_Q1__{head_type}", q0),
            (f"FUSE_AVG_Q0_Q1__{head_type}", q1),
            (f"FUSE_AVG_Q0_Q1_Q2__{head_type}", q0),
            (f"FUSE_AVG_Q0_Q1_Q2__{head_type}", q2),
        ]:
            tag = f"{cand}__vs__{ref}"
            summary["part2_fusion_contrasts"]["dev"][tag] = tq.bootstrap_fg_contrast(dev_rows, dev_preds[cand], dev_preds[ref])
            summary["part2_fusion_contrasts"]["loto"][tag] = tq.bootstrap_fg_contrast(dev_rows, loto_preds[cand], loto_preds[ref])
            summary["part2_fusion_contrasts"]["sriqa"][tag] = tq.bootstrap_sriqa_contrast(sriqa_vecs[cand], sriqa_vecs[ref])

    # Part 3: LOTO source-disjoint split (PIPAL 3 tasks vs Non-PIPAL 3 tasks)
    for head_type in ["C3", "C0_sym"]:
        q0 = f"Q0_CLIP_ML__{head_type}"
        for cand in [f"Q2_HiRQA__{head_type}", f"Q1_QualiCLIP__{head_type}", f"FUSE_AVG_Q0_Q2__{head_type}", f"CONCAT_Q0_Q2__{head_type}"]:
            summary["part3_loto_source_split"][f"{cand}__vs__{q0}"] = {
                "pipal_seen_source_3tasks": bootstrap_fg_subset_contrast(dev_rows, loto_preds[cand], loto_preds[q0], PIPAL_TASKS),
                "non_pipal_unseen_source_3tasks": bootstrap_fg_subset_contrast(dev_rows, loto_preds[cand], loto_preds[q0], NON_PIPAL_TASKS),
            }

    # Part 4: Resolution & Quality-Pretraining decoupling contrasts
    for head_type in ["C3", "C0_sym"]:
        dec_pairs = [
            # Pure resolution effect (same weights!)
            (f"RES_HiRQA_native_vs_224__{head_type}", f"Q2_HiRQA__{head_type}", f"Q2_HiRQA_224__{head_type}"),
            (f"RES_QualiCLIP_native_vs_224__{head_type}", f"Q1_QualiCLIP__{head_type}", f"Q1_QualiCLIP_224__{head_type}"),
            (f"RES_RN50_IMNET_native_vs_224__{head_type}", f"Q2_RN50_IMNET_native__{head_type}", f"Q2_RN50_IMNET_224__{head_type}"),
            # Pure quality-pretraining effect (same ResNet-50 arch & same resolution!)
            (f"QPRE_HiRQA_vs_RN50_IMNET_native__{head_type}", f"Q2_HiRQA__{head_type}", f"Q2_RN50_IMNET_native__{head_type}"),
            (f"QPRE_HiRQA_vs_RN50_IMNET_224__{head_type}", f"Q2_HiRQA_224__{head_type}", f"Q2_RN50_IMNET_224__{head_type}"),
            # Same-224 comparison vs Q0_CLIP_ML
            (f"AT224_HiRQA_vs_CLIP_ML__{head_type}", f"Q2_HiRQA_224__{head_type}", f"Q0_CLIP_ML__{head_type}"),
            (f"AT224_QualiCLIP_vs_CLIP_ML__{head_type}", f"Q1_QualiCLIP_224__{head_type}", f"Q0_CLIP_ML__{head_type}"),
            (f"AT224_RN50_IMNET_vs_CLIP_ML__{head_type}", f"Q2_RN50_IMNET_224__{head_type}", f"Q0_CLIP_ML__{head_type}"),
        ]
        for tag, a, b in dec_pairs:
            summary["part4_decoupling_contrasts"]["dev"][tag] = tq.bootstrap_fg_contrast(dev_rows, dev_preds[a], dev_preds[b])
            summary["part4_decoupling_contrasts"]["loto_all"][tag] = tq.bootstrap_fg_contrast(dev_rows, loto_preds[a], loto_preds[b])
            summary["part4_decoupling_contrasts"]["loto_non_pipal"][tag] = bootstrap_fg_subset_contrast(dev_rows, loto_preds[a], loto_preds[b], NON_PIPAL_TASKS)
            summary["part4_decoupling_contrasts"]["loto_pipal"][tag] = bootstrap_fg_subset_contrast(dev_rows, loto_preds[a], loto_preds[b], PIPAL_TASKS)
            summary["part4_decoupling_contrasts"]["sriqa"][tag] = tq.bootstrap_sriqa_contrast(sriqa_vecs[a], sriqa_vecs[b])

    out_path = out_dir / "GATE_Q4_SUMMARY.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"saved": str(out_path)}), flush=True)


if __name__ == "__main__":
    main()
