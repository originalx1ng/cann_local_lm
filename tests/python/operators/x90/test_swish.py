"""CPU reference checks for swish."""
import unittest

import torch
import torch.nn.functional as F

from operators.x90.swish import reference as candidate


class SwishReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(90)

    def test_swish_extremes(self):
        for dtype in (torch.float16, torch.float32):
            x = torch.tensor([-1000, -80, -10, -1, 0, 1, 10, 80, 1000], dtype=dtype)
            torch.testing.assert_close(candidate.swish(x), F.silu(x), rtol=1e-3, atol=1e-6)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
