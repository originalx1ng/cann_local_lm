"""CPU reference checks for l2_normalize."""
import unittest

import torch

from operators.x90.l2_normalize import reference as candidate
from cann_local_lm.models.qwen3_5.modeling_qwen3_5 import l2norm


class L2NormalizeReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(90)

    def test_l2_epsilon_and_fp32_accumulation(self):
        for magnitude in (0.0, 1e-5, 1.0, 100.0):
            x = (torch.randn(64, 16, 128) * magnitude).half()
            expected = l2norm(x.float()).half()
            torch.testing.assert_close(candidate.l2_normalize(x), expected)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
