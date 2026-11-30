"""CPU reference checks for depthwise_conv1d."""
import unittest

import torch
import torch.nn.functional as F

from operators.x90.depthwise_conv1d import reference as candidate


class DepthwiseConv1DReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(90)

    def test_depthwise_prefill_decode_and_bias(self):
        weight = torch.randn(32, 1, 4).half()
        for length, padding in ((5, 0), (64, 3), (67, 0)):
            for bias in (None, torch.randn(32).half()):
                x = torch.randn(1, 32, length).half()
                actual = candidate.depthwise_conv1d_k4(x, weight, bias, padding)
                expected = F.conv1d(x.float(), weight.float(), None if bias is None else bias.float(),
                                    padding=padding, groups=32).half()
                torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-3)

    def test_unsupported_contract_fails(self):
        with self.assertRaises(ValueError):
            candidate.depthwise_conv1d_k4(torch.zeros(1, 2, 5), torch.zeros(2, 1, 3))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
