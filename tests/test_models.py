import unittest
import importlib.util


@unittest.skipUnless(importlib.util.find_spec("torch"), "optional torch model tests")
class ModelTests(unittest.TestCase):
    def test_pair_symmetry_and_probe_global_normalization(self):
        import numpy as np
        import torch
        from fgrestore.models import EqualCapPairMLP, EqualCapProbeMLP, pred_pair
        torch.set_num_threads(1)
        torch.manual_seed(72)
        pair = EqualCapPairMLP(12, target_params=1000).eval()
        a, b = torch.randn(5, 12), torch.randn(5, 12)
        ab = pred_pair(pair, a, None, b, None, torch.device("cpu"))
        ba = pred_pair(pair, b, None, a, None, torch.device("cpu"))
        np.testing.assert_allclose(ab + ba, 1., atol=1e-7)
        probe = EqualCapProbeMLP(24).eval()
        self.assertEqual(probe.norm_vis.normalized_shape, (24,))
        with torch.inference_mode():
            self.assertEqual(probe(torch.randn(3, 24)).shape, (3,))


if __name__ == "__main__":
    unittest.main()
