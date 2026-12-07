"""R1/R2-compatible statistics. All reported scores are percentage points.

AP groups equal scores at a common threshold. Bootstrap draws resample content
clusters, retaining their multiplicity. Seeds and mismatch draws are fixed, not
extra independent observations. Tail proportions are not exact hypothesis tests.
"""
import numpy as np


def ap_plan(labels, scores):
    y = np.asarray(labels, dtype=np.float64)
    s = np.asarray(scores, dtype=np.float64)
    if y.ndim != 1 or s.shape != y.shape or not len(y):
        raise ValueError("Expected nonempty, equal-length 1D labels and scores")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("Binary labels and finite scores are required")
    order = np.argsort(-s, kind="mergesort")
    yy, ss = y[order], s[order]
    ends = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]

    def evaluate(weights=None):
        w = np.ones(len(y)) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != y.shape or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("Weights must be finite, nonnegative and aligned")
        ww = w[order]
        tp, total = np.cumsum(ww * yy)[ends], np.cumsum(ww)[ends]
        if tp[-1] == 0:
            return float("nan")
        precision = np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)
        return float(np.sum(np.diff(np.r_[0., tp]) * precision) / tp[-1]) * 100

    return evaluate


def grouped_ap(labels, scores, weights=None):
    return ap_plan(labels, scores)(weights)


def tail_probability(deltas, alternative):
    b = np.asarray(deltas)
    if b.ndim != 1 or not len(b) or not np.isfinite(b).all():
        raise ValueError("All bootstrap replicates must be finite; do not silently drop draws")
    lo = (np.count_nonzero(b <= 0) + 1) / (len(b) + 1)
    hi = (np.count_nonzero(b >= 0) + 1) / (len(b) + 1)
    if alternative == "greater":
        return float(lo)
    if alternative == "less":
        return float(hi)
    if alternative == "two-sided":
        return float(min(1., 2 * min(lo, hi)))
    raise ValueError(f"Unknown alternative: {alternative}")


def holm(rows, alpha=.05):
    result = [dict(row) for row in rows]
    if not all(np.isfinite(r["p_raw"]) and 0 <= r["p_raw"] <= 1 for r in result):
        raise ValueError("Invalid p-value")
    running = 0.
    for rank, i in enumerate(sorted(range(len(result)), key=lambda j: result[j]["p_raw"])):
        running = max(running, min(1., result[i]["p_raw"] * (len(result) - rank)))
        result[i].update(p_holm=running, reject_alpha05=bool(running <= alpha))
    return result


def cluster_indices(clusters):
    c = np.asarray(clusters)
    if c.ndim != 1 or not len(c):
        raise ValueError("Expected nonempty cluster IDs")
    unique, inverse = np.unique(c, return_inverse=True)
    return len(unique), inverse


def summarize(deltas, point, alternative):
    # A nonfinite replicate is a data/protocol error, not permission to shrink B.
    p = tail_probability(deltas, alternative)
    return {"delta_pp": float(point), "ci95": np.percentile(deltas, [2.5, 97.5]).tolist(),
            "p_raw": p, "alternative": alternative}


def accuracy_contrast(labels, clusters, a, comparisons, *, replicates=5000,
                      seed=20261130, alternative="greater"):
    y = np.asarray(labels)
    aa = np.atleast_2d(a)
    bb = [np.atleast_2d(x) for x in comparisons]
    if not np.isin(y, [0, 1]).all() or any(x.shape[1] != len(y) for x in [aa, *bb]):
        raise ValueError("Misaligned binary preference data")
    if not bb or any(not np.isfinite(x).all() for x in [aa, *bb]):
        raise ValueError("Finite probabilities and a comparator are required")
    correct_a = np.mean((aa >= .5) == y[None, :], axis=0)
    correct_b = np.mean([(b >= .5) == y[None, :] for b in bb], axis=(0, 1))
    n, ci = cluster_indices(clusters)
    if len(ci) != len(y):
        raise ValueError("Misaligned clusters")
    totals = np.bincount(ci, minlength=n)
    differences = np.bincount(ci, weights=correct_a - correct_b, minlength=n)
    draws = np.random.default_rng(seed).integers(0, n, size=(replicates, n))
    delta = 100 * differences[draws].sum(axis=1) / totals[draws].sum(axis=1)
    result = summarize(delta, 100 * np.mean(correct_a - correct_b), alternative)
    result.update(n_rows=len(y), n_clusters=n)
    return result, delta


def ap_contrast(labels, clusters, a, comparisons, *, replicates=5000,
                seed=20261130, alternative="greater"):
    y = np.asarray(labels)
    aa = np.atleast_2d(a)
    bb = [np.atleast_2d(x) for x in comparisons]
    plans_a = [ap_plan(y, row) for row in aa]
    plans_b = [ap_plan(y, row) for b in bb for row in b]
    if not plans_b:
        raise ValueError("A comparator is required")
    n, ci = cluster_indices(clusters)
    if len(ci) != len(y):
        raise ValueError("Misaligned clusters")
    point = np.mean([fn() for fn in plans_a]) - np.mean([fn() for fn in plans_b])
    deltas = []
    for draw in np.random.default_rng(seed).integers(0, n, size=(replicates, n)):
        weights = np.bincount(draw, minlength=n)[ci]
        deltas.append(np.mean([fn(weights) for fn in plans_a]) -
                      np.mean([fn(weights) for fn in plans_b]))
    deltas = np.asarray(deltas)
    result = summarize(deltas, point, alternative)
    result.update(n_rows=len(y), n_clusters=n, n_positive=int(y.sum()))
    return result, deltas
