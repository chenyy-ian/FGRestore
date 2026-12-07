"""Fixed true-label policy diagnostics, not deployable hallucination predictors."""
import numpy as np


def soft_oracle(probabilities, hallucination_a, hallucination_b, strength=1.5):
    p = np.clip(np.asarray(probabilities, dtype=float), 1e-6, 1 - 1e-6)
    logit = np.log(p / (1 - p)) + strength * (np.asarray(hallucination_b) - np.asarray(hallucination_a))
    return 1 / (1 + np.exp(-logit))


def hard_oracle(probabilities, hallucination_a, hallucination_b):
    a, b = np.asarray(hallucination_a), np.asarray(hallucination_b)
    return np.where(a < b, 1., np.where(a > b, 0., np.asarray(probabilities)))


def fix_break(labels, before, after):
    baseline = (np.asarray(before) >= .5) == np.asarray(labels)
    changed = (np.asarray(after) >= .5) == np.asarray(labels)
    fix = int((~baseline & changed).sum())
    broken = int((baseline & ~changed).sum())
    return {"fix": fix, "break": broken, "net": fix - broken,
            "delta_ensemble_acc_pp": 100 * (fix - broken) / len(baseline)}
