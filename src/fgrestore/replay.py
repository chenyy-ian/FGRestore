"""Read-only prediction-level reconstruction of the six v7 primary endpoints."""
from pathlib import Path
import json
import numpy as np
from .statistics import accuracy_contrast, ap_contrast, holm
from .oracles import soft_oracle, hard_oracle, fix_break


def _subset(z, key, mask):
    return z[key][:, mask]


def run(data_root, *, replicates=5000, sensitivity=False, progress=None):
    root = Path(data_root).expanduser().resolve()
    pair_file = root / "runs/revision_r2/PAIRWISE_PER_SEED_SCORES.npz"
    probe_file = root / "runs/revision_r2/PAPER_PROBE_SCORES.npz"
    missing = [str(p) for p in [pair_file, probe_file] if not p.is_file()]
    if missing:
        raise FileNotFoundError("Required user-provided prediction artifacts: " + ", ".join(missing))
    rows, distributions = [], {}
    pair_specs = [
        ("T1", "P1", "CLIP_ML__NR", ["HiRQA__NR"], "greater"),
        ("T2", "P3", "CLIP_ML__NR", ["HiRQA__NR"], "greater"),
        ("T3", "P2", "CLIP_ML__LQ_true", [f"CLIP_ML__LQ_mis_eval_d{d}" for d in range(3)], "two-sided"),
    ]
    with np.load(pair_file, allow_pickle=False) as z:
        for test, view, a, bs, alt in pair_specs:
            mask = (~z[view + "__is_eval_neardup"].astype(bool) if sensitivity else
                    np.ones(len(z[view + "__y"]), dtype=bool))
            r, b = accuracy_contrast(z[view + "__y"][mask], z[view + "__cluster_id"][mask],
                                     _subset(z, view + "__" + a, mask),
                                     [_subset(z, view + "__" + k, mask) for k in bs],
                                     replicates=replicates, alternative=alt)
            rows.append(dict(id=test, **r)); distributions[test] = b
            if progress:
                progress(test)
        if not sensitivity:
            p, y = z["P1__CLIP_ML__NR"], z["P1__y"]
            a, b = z["P1__h1"], z["P1__h2"]
            ens = np.mean(p, axis=0)
            soft = soft_oracle(p, a, b)
            soft_ens = soft_oracle(ens, a, b)
            hard = hard_oracle(ens, a, b)
            oracle = {
                "scope": "P1 true-label, fixed policy diagnostics; not universal ceilings",
                "hard_ensemble": fix_break(y, ens, hard),
                "soft_lambda": 1.5,
                "soft_seed_mean_gain_pp": float(100 * (np.mean((soft >= .5) == y) - np.mean((p >= .5) == y))),
                "soft_ensemble": fix_break(y, ens, soft_ens),
            }
        else:
            oracle = None
    excluded = set()
    if sensitivity:
        hygiene = root / "runs/p4a/P4A_PHASH_HYGIENE.json"
        excluded = set(json.loads(hygiene.read_text())["flagged_eval_neardup_trial_ids"])
    with np.load(probe_file, allow_pickle=False) as z:
        for test, view, backbone, bs, alt in [
            ("T4", "P2_unseen_algos", "CLIP_ML", ["mis0", "mis1", "mis2"], "greater"),
            ("T5", "P3_unseen_tasks96", "CLIP_ML", ["NR"], "less"),
            ("T6", "P3_unseen_tasks96", "QualiCLIP", ["NR"], "less"),
        ]:
            mask = np.array([tid not in excluded for tid in z[view + "__trial_ids"]])
            prefix = view + "__" + backbone + "__"
            r, b = ap_contrast(z[view + "__y"][mask], z[view + "__clusters"][mask],
                               _subset(z, prefix + "LQ_true", mask),
                               [_subset(z, prefix + k, mask) for k in bs],
                               replicates=replicates, alternative=alt)
            rows.append(dict(id=test, **r)); distributions[test] = b
            if progress:
                progress(test)
    return {"scope": "existing-prediction statistical replay, no model or image access",
            "aggregation": "seed-mean; mismatch draw metrics averaged after evaluation",
            "bootstrap_replicates": replicates, "bootstrap_seed": 20261130,
            "sensitivity_exclude_dev_eval_neardups": sensitivity,
            "primary": holm(rows), "oracle": oracle}, distributions


def compare(result, expected, tolerance=1e-8):
    key = "sensitivity_exclude_dev_eval_neardups" if result["sensitivity_exclude_dev_eval_neardups"] else "primary"
    target = {row["id"]: row for row in expected[key]}
    checks = []
    for row in result["primary"]:
        original = target[row["id"]]
        errors = {k: float(np.max(np.abs(np.asarray(row[k]) - np.asarray(original[k]))))
                  for k in ["delta_pp", "ci95", "p_raw", "p_holm"]}
        checks.append({"id": row["id"], "max_abs_errors": errors,
                       "pass": all(x <= tolerance for x in errors.values()) and
                       row["reject_alpha05"] == original["reject_alpha05"]})
    return {"all_pass": all(row["pass"] for row in checks), "tolerance": tolerance, "checks": checks}
