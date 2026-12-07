"""P4-B DISRQAD External RQ1 Validation (Strict Contract v2.1 Execution — ZERO target-label fitting!).

Strictly scoped to RQ1 ONLY (Table 1b):
  1. Verifies P4_FINAL_CONTRACT_v2.1.json SHA256 + ALL 48 frozen FGRestore TRAIN_INNER C3/C0_sym checkpoints.
  2. Evaluates Classic SR (2,400 imgs / 1,918 HRs) and Diffusion SR (6,000 imgs / 3,796 HRs), PLUS
     mandatory COCO-only sensitivity subset (reducing known KonIQ-10k/FLIVE/AVA IQA pretraining overlap risk):
       - Primary Single-Image MOS: Spearman SRCC, Kendall KRCC, RAW linear Pearson PLCC (ZERO target-label
         logistic fitting!) with 5,000-resample HR-content-cluster Bootstrap 95% CIs.
       - Key Controlled Contrasts: Native vs @224 (HiRQA, QualiCLIP, RN50_IMNET), Quality-Pretraining
         (HiRQA/QualiCLIP vs RN50_IMNET), CLIP_ML vs HiRQA/QualiCLIP/CLIP_L12, Fixed 0.5/0.5 Fusions.
       - Secondary MOS-Derived Pairwise Accuracy (strictly separated!):
           * same-LR + same-scale (true algorithm selection; Classic 28p explicitly flagged small-N secondary!)
           * same-HR + diff-LR (same content, different degradation/scale)
         for BOTH C3 scalar scorer AND C0_sym pairwise head at |ΔMOS| >= 0.25 and >= 0.50.
"""

from fgrestore.paths import location, artifact_path
import collections
import csv
import datetime
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
for key in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"]:
    os.environ[key] = "4"

import numpy as np
import torch
from scipy.stats import spearmanr, kendalltau, pearsonr

T02_HOME = location('home')
T02_DATA = location('data')
sys.path.insert(0, str(T02_HOME / "code"))
import train_eval_q0_q3 as tq

CONTRACT_V21_PATH = T02_HOME / "configs/P4_FINAL_CONTRACT_v2.1.json"
CKPT_MANIFEST_PATH = T02_DATA / "runs/p3/P4_FROZEN_CHECKPOINT_MANIFEST.json"
META_DIR = T02_DATA / "datasets/disrqad_meta"
CACHE_P4B = T02_DATA / "cache/p4b"
RUN_DIR = T02_DATA / "runs/p4b"
RUN_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_V21_SHA = "af76cd342f2f80bdded58f478679a6d5cdce0c0b727e4490e5b704d994d70ab5"
EXPECTED_CKPT_MANIFEST_SHA = "6886025125de2cecc1bebee561ae41798ed128ea4d774b8d37822137a01ade88"
SEEDS = [20261130, 20261131, 20261132]
BOOT_REPS = 5000
BOOT_SEED = 20261130
PAT = re.compile(r"^(.+?)_(x\d+)_(\d{5}_vg_dsr)_(.*)\.(png|jpg|jpeg)$", re.I)


def canonical_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_p4b_integrity():
    v21 = json.loads(CONTRACT_V21_PATH.read_text())
    v21_c = dict(v21)
    sha = v21_c.pop("contract_sha256_excluding_self")
    assert sha == canonical_sha(v21_c) == EXPECTED_V21_SHA, "Contract v2.1 SHA256 mismatch!"
    mf = json.loads(CKPT_MANIFEST_PATH.read_text())
    mf_c = dict(mf)
    msha = mf_c.pop("manifest_sha256_excluding_self")
    assert msha == canonical_sha(mf_c) == EXPECTED_CKPT_MANIFEST_SHA, "Manifest SHA256 mismatch!"
    checked = 0
    for name, nv in mf["p4b_fgrestore"]["models"].items():
        for ht in ("C3", "C0_sym"):
            for s, info in nv[ht].items():
                p = artifact_path(info["path"])
                assert p.exists() and p.stat().st_size == info["bytes"] and file_sha256(p) == info["sha256"], f"CORRUPT: {p}"
                checked += 1
    assert checked == 48, f"Expected 48 P4-B checkpoints, verified {checked}"
    print(f"=== P4-B PRE-EXECUTION INTEGRITY PASS: Contract v2.1 OK + {checked}/48 FGRestore checkpoints SHA256 OK ===", flush=True)
    return mf["p4b_fgrestore"]["models"]


def fast_spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    den = np.sqrt((rx * rx).sum() * (ry * ry).sum())
    return float((rx * ry).sum() / max(den, 1e-12))


def fast_pearson(x, y):
    xm = x - x.mean()
    ym = y - y.mean()
    den = np.sqrt((xm * xm).sum() * (ym * ym).sum())
    return float((xm * ym).sum() / max(den, 1e-12))


def single_image_metrics(scores_seeds, mos):
    """Exact SRCC, KRCC, raw linear PLCC (zero target-label fitting!), 3-seed mean & ensemble."""
    srccs = [float(spearmanr(s, mos).statistic) for s in scores_seeds]
    krccs = [float(kendalltau(s, mos).statistic) for s in scores_seeds]
    plccs = [float(pearsonr(s, mos).statistic) for s in scores_seeds]
    ens = np.mean(scores_seeds, axis=0)
    return {
        "srcc_seed_mean": round(float(np.mean(srccs)), 4),
        "srcc_seed_sd": round(float(np.std(srccs, ddof=0)), 4),
        "srcc_ensemble": round(float(spearmanr(ens, mos).statistic), 4),
        "krcc_seed_mean": round(float(np.mean(krccs)), 4),
        "krcc_ensemble": round(float(kendalltau(ens, mos).statistic), 4),
        "plcc_raw_linear_seed_mean": round(float(np.mean(plccs)), 4),
        "plcc_raw_linear_ensemble": round(float(pearsonr(ens, mos).statistic), 4),
    }


def boot_srcc_contrast(hr_ids, mos, sa_seeds, sb_seeds):
    """5,000-resample HR-cluster paired Bootstrap 95% CI for delta SRCC (3-seed mean)."""
    by_hr = collections.defaultdict(list)
    for i, h in enumerate(hr_ids):
        by_hr[h].append(i)
    uniq_h = sorted(by_hr.keys())
    nh = len(uniq_h)
    hm = [mos[by_hr[h]] for h in uniq_h]
    ha_s = [[s[by_hr[h]] for h in uniq_h] for s in sa_seeds]
    hb_s = [[s[by_hr[h]] for h in uniq_h] for s in sb_seeds]
    S = len(sa_seeds)

    pt_d = float(np.mean([float(spearmanr(a, mos).statistic) - float(spearmanr(b, mos).statistic) for a, b in zip(sa_seeds, sb_seeds)]))
    rng = np.random.default_rng(BOOT_SEED)
    draws = rng.integers(0, nh, size=(BOOT_REPS, nh))
    bd = np.empty(BOOT_REPS, dtype=np.float64)
    for b in range(BOOT_REPS):
        d = draws[b]
        yb = np.concatenate([hm[k] for k in d])
        acc = 0.0
        for s in range(S):
            sa = np.concatenate([ha_s[s][k] for k in d])
            sb = np.concatenate([hb_s[s][k] for k in d])
            acc += fast_spearman(sa, yb) - fast_spearman(sb, yb)
        bd[b] = acc / S
    return {
        "n_unique_hr": nh,
        "delta_srcc": round(pt_d, 4),
        "ci95": [round(float(np.percentile(bd, 2.5)), 4), round(float(np.percentile(bd, 97.5)), 4)],
    }


def build_pairs_from_rows(rows):
    by_lr = collections.defaultdict(list)
    by_hr = collections.defaultdict(list)
    for idx, r in enumerate(rows):
        by_lr[r["lr_key"]].append(idx)
        by_hr[r["hr_id"]].append(idx)

    def make(groups, diff_lr_only=False):
        out = {"ge_0.25": [], "ge_0.50": []}
        for g in groups.values():
            m = len(g)
            if m < 2:
                continue
            for i in range(m):
                for j in range(i + 1, m):
                    a, b = g[i], g[j]
                    if diff_lr_only and rows[a]["lr_key"] == rows[b]["lr_key"]:
                        continue
                    dm = rows[a]["mos"] - rows[b]["mos"]
                    adm = abs(dm)
                    y = 1.0 if dm > 0 else 0.0
                    rec = (a, b, y, rows[a]["hr_id"])
                    if adm >= 0.25:
                        out["ge_0.25"].append(rec)
                    if adm >= 0.50:
                        out["ge_0.50"].append(rec)
        return out

    return {
        "same_lr_same_scale": make(by_lr, diff_lr_only=False),
        "same_hr_diff_lr": make(by_hr, diff_lr_only=True),
    }


def eval_pairs_scalar(pairs, scores_seeds):
    if not pairs:
        return None
    ia = np.array([p[0] for p in pairs])
    ib = np.array([p[1] for p in pairs])
    y = np.array([p[2] for p in pairs])
    accs = [float(((s[ia] >= s[ib]) == (y == 1.0)).mean()) * 100.0 for s in scores_seeds]
    ens = np.mean(scores_seeds, axis=0)
    return {
        "n_pairs": len(pairs),
        "n_unique_hr": len({p[3] for p in pairs}),
        "acc_seed_mean": round(float(np.mean(accs)), 2),
        "acc_seed_sd": round(float(np.std(accs, ddof=0)), 2),
        "acc_ensemble": round(float(((ens[ia] >= ens[ib]) == (y == 1.0)).mean()) * 100.0, 2),
    }


@torch.inference_mode()
def eval_pairs_c0(pairs, feats_t, ckpt_seeds, device):
    if not pairs:
        return None
    ia = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    ib = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    y = np.array([p[2] for p in pairs])
    probs_s = []
    for seed in SEEDS:
        ck = torch.load(artifact_path(ckpt_seeds[str(seed)]["path"]), map_location="cpu", weights_only=False)
        head, _ = tq.build_equal_cap_head("C0_sym", ck["feature_dim"])
        head.load_state_dict(ck["state_dict"])
        head = head.to(device).eval()
        p_all = []
        for st in range(0, len(pairs), 512):
            a = feats_t[ia[st : st + 512]].to(device)
            b = feats_t[ib[st : st + 512]].to(device)
            lg = 0.5 * (head(a, b) + head(b, a)[:, [1, 0, 2]])
            # Class 1 = A>B, Class 0 = B>A (exact train_eval_q0_q3 convention!)
            p_a_better = (lg[:, 1] - lg[:, 0]).cpu().numpy()
            p_all.append(p_a_better)
        probs_s.append(np.concatenate(p_all, 0))
        del head
    accs = [float(((p >= 0.0) == (y == 1.0)).mean()) * 100.0 for p in probs_s]
    ens = np.mean(probs_s, axis=0)
    return {
        "n_pairs": len(pairs),
        "n_unique_hr": len({p[3] for p in pairs}),
        "acc_seed_mean": round(float(np.mean(accs)), 2),
        "acc_seed_sd": round(float(np.std(accs, ddof=0)), 2),
        "acc_ensemble": round(float(((ens >= 0.0) == (y == 1.0)).mean()) * 100.0, 2),
    }


def main():
    t0 = time.monotonic()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    mf_models = verify_p4b_integrity()

    # Load HR source map
    hr_src = {r["source_id"]: r["source_collection"] for r in csv.DictReader((META_DIR / "hr_source_links.csv").open())}

    # Load all cached P4-B features & native scores
    pack_files = {
        "CLIP_ML": ("p4b_clip_ml.pt", False),
        "CLIP_L12": ("p4b_clip_ml.pt", True),
        "HiRQA_native": ("p4b_hirqa_native.pt", False),
        "HiRQA_224": ("p4b_hirqa_224.pt", False),
        "QualiCLIP_native": ("p4b_qualiclip_native.pt", False),
        "QualiCLIP_224": ("p4b_qualiclip_224.pt", False),
        "RN50_IMNET_native": ("p4b_rn50_native.pt", False),
        "RN50_IMNET_224": ("p4b_rn50_224.pt", False),
    }
    feats_by_model = {}
    native_by_model = {}
    k2i = None
    for mname, (fn, last768) in pack_files.items():
        obj = torch.load(CACHE_P4B / fn, map_location="cpu", weights_only=False)
        if k2i is None:
            k2i = {k: i for i, k in enumerate(obj["keys"])}
        else:
            assert obj["keys"] == list(k2i.keys())
        f = obj["feats"].float()
        feats_by_model[mname] = f[:, -768:].contiguous() if last768 else f
        if obj.get("native_scores") is not None:
            native_by_model[mname] = obj["native_scores"].float().numpy()

    for ext_name, fn in [("ReLIQS_native_zeroshot", "p4b_reliqs.pt"), ("DSR_IQA_external", "p4b_dsr_iqa.pt")]:
        ep = CACHE_P4B / fn
        if ep.exists():
            eo = torch.load(ep, map_location="cpu", weights_only=False)
            if "native_scores" in eo:
                assert eo["keys"] == list(k2i.keys())
                native_by_model[ext_name] = eo["native_scores"].float().numpy()

    # Compute C3 single-image scalar scores across ALL 8,400 images (3 seeds each, ZERO target fitting!)
    c3_scores_all = {}
    for mname in pack_files.keys():
        f_all = feats_by_model[mname]
        c3_scores_all[mname] = []
        for seed in SEEDS:
            ck = torch.load(artifact_path(mf_models[mname]["C3"][str(seed)]["path"]), map_location="cpu", weights_only=False)
            head, _ = tq.build_equal_cap_head("C3", ck["feature_dim"])
            head.load_state_dict(ck["state_dict"])
            head = head.to(device).eval()
            sc = []
            with torch.inference_mode():
                for st in range(0, len(f_all), 512):
                    sc.append(head.scorer(f_all[st : st + 512].to(device)).squeeze(-1).cpu().numpy())
            c3_scores_all[mname].append(np.concatenate(sc, 0))
            del head

    # Fixed 0.5/0.5 z-standardized fusions (zero target fitting: z-score within each split? No — raw mean of C3 scalar scores,
    # since C3 heads share identical cross-entropy logit scale on FGRestore TRAIN_INNER!)
    c3_scores_all["Fusion_C3__HiRQA_CLIP"] = [0.5 * (a + b) for a, b in zip(c3_scores_all["HiRQA_native"], c3_scores_all["CLIP_ML"])]
    c3_scores_all["Fusion_C3__QualiCLIP_CLIP"] = [0.5 * (a + b) for a, b in zip(c3_scores_all["QualiCLIP_native"], c3_scores_all["CLIP_ML"])]

    results = {}
    for split_name, csv_fn in [("Classic_SR", "mos_classic_SR.csv"), ("Diffusion_SR", "mos_diffusion_SR.csv")]:
        raw_rows = []
        for r in csv.DictReader((META_DIR / csv_fn).open()):
            nm = r["img_name"].strip()
            if nm not in k2i:
                continue
            m = PAT.match(nm)
            model, scale, hr_stem, deg_tail, _ = m.groups()
            sid = hr_stem.split("_")[0]
            raw_rows.append({
                "img_name": nm,
                "gidx": k2i[nm],
                "mos": float(r["mos"]),
                "hr_id": sid,
                "lr_key": f"{hr_stem}__{scale}__{deg_tail}",
                "hr_source": hr_src.get(sid, "UNKNOWN"),
            })

        split_out = {}
        for sub_name, sub_rows in [
            ("ALL", raw_rows),
            ("COCO_only_sensitivity", [r for r in raw_rows if r["hr_source"] == "COCO"]),
        ]:
            gidxs = np.array([r["gidx"] for r in sub_rows])
            mos = np.array([r["mos"] for r in sub_rows], dtype=np.float64)
            hr_ids = [r["hr_id"] for r in sub_rows]

            single_res = {}
            sub_scores = {}
            for mname, slist in c3_scores_all.items():
                ss = [s[gidxs] for s in slist]
                sub_scores[f"C3__{mname}"] = ss
                single_res[f"C3__{mname}"] = single_image_metrics(ss, mos)
            for nname, vec in native_by_model.items():
                sv = vec[gidxs]
                sub_scores[f"Native__{nname}"] = [sv, sv, sv]
                single_res[f"Native__{nname}"] = single_image_metrics([sv, sv, sv], mos)

            contrasts = {
                "HiRQA_Native_vs_224_C3": boot_srcc_contrast(hr_ids, mos, sub_scores["C3__HiRQA_native"], sub_scores["C3__HiRQA_224"]),
                "QualiCLIP_Native_vs_224_C3": boot_srcc_contrast(hr_ids, mos, sub_scores["C3__QualiCLIP_native"], sub_scores["C3__QualiCLIP_224"]),
                "RN50_Native_vs_224_C3": boot_srcc_contrast(hr_ids, mos, sub_scores["C3__RN50_IMNET_native"], sub_scores["C3__RN50_IMNET_224"]),
                "HiRQA_vs_RN50_Native_C3": boot_srcc_contrast(hr_ids, mos, sub_scores["C3__HiRQA_native"], sub_scores["C3__RN50_IMNET_native"]),
                "QualiCLIP_vs_RN50_Native_C3": boot_srcc_contrast(hr_ids, mos, sub_scores["C3__QualiCLIP_native"], sub_scores["C3__RN50_IMNET_native"]),
                "CLIP_ML_vs_HiRQA_Native_C3": boot_srcc_contrast(hr_ids, mos, sub_scores["C3__CLIP_ML"], sub_scores["C3__HiRQA_native"]),
                "CLIP_ML_vs_QualiCLIP_Native_C3": boot_srcc_contrast(hr_ids, mos, sub_scores["C3__CLIP_ML"], sub_scores["C3__QualiCLIP_native"]),
                "CLIP_ML_vs_CLIP_L12_C3": boot_srcc_contrast(hr_ids, mos, sub_scores["C3__CLIP_ML"], sub_scores["C3__CLIP_L12"]),
                "Fusion_HiRQA_CLIP_vs_HiRQA_C3": boot_srcc_contrast(hr_ids, mos, sub_scores["C3__Fusion_C3__HiRQA_CLIP"], sub_scores["C3__HiRQA_native"]),
                "Fusion_HiRQA_CLIP_vs_CLIP_C3": boot_srcc_contrast(hr_ids, mos, sub_scores["C3__Fusion_C3__HiRQA_CLIP"], sub_scores["C3__CLIP_ML"]),
            }

            pair_out = {}
            if sub_name == "ALL":
                pair_sets = build_pairs_from_rows(sub_rows)
                for ptype, th_dict in pair_sets.items():
                    pair_out[ptype] = {}
                    for th, plist in th_dict.items():
                        pair_out[ptype][th] = {}
                        for mk, ss in sub_scores.items():
                            pair_out[ptype][th][mk] = eval_pairs_scalar(plist, ss)
                        # Also evaluate C0_sym pairwise heads directly!
                        g_plist = [(sub_rows[a]["gidx"], sub_rows[b]["gidx"], y, hid) for a, b, y, hid in plist]
                        for mname in pack_files.keys():
                            pair_out[ptype][th][f"C0_sym__{mname}"] = eval_pairs_c0(g_plist, feats_by_model[mname], mf_models[mname]["C0_sym"], device)

            split_out[sub_name] = {
                "n_images": len(sub_rows),
                "n_unique_hr": len(set(hr_ids)),
                "single_image_mos_zero_target_fitting": single_res,
                "paired_hr_cluster_bootstrap_srcc_contrasts": contrasts,
                "secondary_pairwise_mos_derived": pair_out if sub_name == "ALL" else "see_ALL",
            }
            print(f"\n=== P4-B DISRQAD {split_name} [{sub_name}] (n={len(sub_rows)}, uniq_HR={len(set(hr_ids))}) ===", flush=True)
            for mk, mv in single_res.items():
                print(f"  {mk:34s}: SRCC={mv['srcc_seed_mean']:.4f} | KRCC={mv['krcc_seed_mean']:.4f} | PLCC_raw={mv['plcc_raw_linear_seed_mean']:.4f}", flush=True)
            for ck, cv in contrasts.items():
                print(f"  Contrast {ck:32s}: ΔSRCC={cv['delta_srcc']:+.4f} {cv['ci95']}", flush=True)

        results[split_name] = split_out

    summary = {
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "contract_v21_sha256_verified": EXPECTED_V21_SHA,
        "checkpoint_manifest_sha256_verified": EXPECTED_CKPT_MANIFEST_SHA,
        "n_p4b_checkpoints_verified": 48,
        "scope_disclosure": "STRICTLY RQ1 ONLY (zero hallucination/LQ-fidelity claims; raw linear PLCC with ZERO target-label logistic fitting; COCO-only reduces known KonIQ-10k/FLIVE/AVA overlap risk without guaranteeing zero overlap with general vision pretraining).",
        "results": results,
    }
    (RUN_DIR / "P4B_DISRQAD_SUMMARY.json").write_text(json.dumps(summary, indent=2))
    (RUN_DIR / "P4B_EVAL_DONE.flag").write_text(summary["created_utc"] + "\n")
    print(f"\n=== P4-B DISRQAD EXTERNAL RQ1 VALIDATION COMPLETE in {summary['elapsed_seconds']}s ===", flush=True)


if __name__ == "__main__":
    main()
