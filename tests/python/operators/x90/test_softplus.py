"""CPU reference checks for softplus."""
import unittest

import torch
import torch.nn.functional as F

from operators.x90.softplus import reference as candidate


class SoftplusReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(90)

    def test_softplus_threshold_and_extremes(self):
        for dtype in (torch.float16, torch.float32):
            for beta in (0.5, 1.0, 2.0):
                for threshold in (-2.0, 0.0, 20.0):
                    x = torch.tensor([-1000, -80, -1, 0, 1, 9.999, 10, 10.001, 1000], dtype=dtype)
                    actual = candidate.softplus(x, beta, threshold)
                    expected = F.softplus(x.float(), beta, threshold).to(dtype)
                    self.assertTrue(torch.isfinite(actual).all())
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_unsupported_contract_fails(self):
        with self.assertRaises(ValueError):
            candidate.softplus(torch.zeros(1), beta=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
