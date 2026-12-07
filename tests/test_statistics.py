import unittest
import numpy as np
from fgrestore.statistics import grouped_ap, accuracy_contrast, ap_contrast, holm
from fgrestore.oracles import soft_oracle, hard_oracle


class StatisticsTests(unittest.TestCase):
    def test_threshold_grouped_ap_and_bootstrap_multiplicity(self):
        y, s = np.array([1, 0, 1, 0, 1]), np.array([.9, .9, .4, .1, .1])
        w = np.array([2, 0, 3, 1, 4])
        expected = grouped_ap(np.repeat(y, w), np.repeat(s, w))
        self.assertAlmostEqual(grouped_ap(y, s, w), expected, places=12)
        # Explicit per-threshold precision/recall calculation, independent of sorting.
        direct = sum(w[(s == t) & (y == 1)].sum() *
                     (w[s >= t] * y[s >= t]).sum() / w[s >= t].sum()
                     for t in np.unique(s[w > 0])) / (w * y).sum() * 100
        self.assertAlmostEqual(expected, direct, places=12)

    def test_sklearn_reference_when_available(self):
        try:
            from sklearn.metrics import average_precision_score
        except ImportError:
            self.skipTest("optional scikit-learn reference check")
        rng = np.random.default_rng(32)
        for _ in range(20):
            y = rng.integers(0, 2, 61); y[0] = 1
            s = rng.integers(0, 7, 61)
            w = rng.integers(0, 4, 61); w[0] = 1
            self.assertAlmostEqual(grouped_ap(y, s, w),
                                   100 * average_precision_score(y, s, sample_weight=w), places=10)

    def test_cluster_accuracy_uses_whole_cluster_and_fixed_seeds(self):
        y = np.array([1, 1, 0, 0, 1])
        clusters = np.array(["a", "a", "a", "b", "b"])
        a, b = np.array([[.9, .8, .7, .2, .1]]), np.array([[.1, .2, .3, .8, .9]])
        result, actual = accuracy_contrast(y, clusters, a, [b], replicates=41)
        draws = np.random.default_rng(20261130).integers(0, 2, size=(41, 2))
        expected = []
        for draw in draws:
            rows = np.concatenate([np.flatnonzero(clusters == ["a", "b"][i]) for i in draw])
            expected.append(100 * np.mean(((a[0, rows] >= .5) == y[rows]).astype(float) -
                                         ((b[0, rows] >= .5) == y[rows]).astype(float)))
        np.testing.assert_allclose(actual, expected, atol=1e-12)
        self.assertEqual(result["n_clusters"], 2)

    def test_zero_weight_rows_and_no_positive_policy(self):
        self.assertAlmostEqual(grouped_ap([1, 0], [.2, .8], [1, 0]), 100.)
        self.assertTrue(np.isnan(grouped_ap([0, 0], [.2, .8])))
        with self.assertRaises(ValueError):
            ap_contrast([0, 0], ["a", "b"], [[.1, .2]], [[[.4, .5]]], replicates=2)

    def test_holm_and_oracle_aggregation_order(self):
        rows = holm([{"p_raw": .04}, {"p_raw": .001}, {"p_raw": .02}])
        np.testing.assert_allclose([r["p_holm"] for r in rows], [.04, .003, .04])
        p = np.array([[.9], [.2], [.4]])
        per_seed = soft_oracle(p, [0], [1])
        ensemble = soft_oracle(p.mean(axis=0), [0], [1])
        self.assertGreater(abs(per_seed.mean() - ensemble[0]), 1e-3)
        self.assertEqual(float(hard_oracle([.1], [0], [1])[0]), 1.)
        self.assertEqual(float(hard_oracle([.9], [1], [0])[0]), 0.)


if __name__ == "__main__":
    unittest.main()
