"""CPU reference checks for gated_delta_rule."""
import unittest

import torch
import torch.nn.functional as F

from operators.x90.gated_delta_rule import reference as candidate
from cann_local_lm.models.qwen3_5.modeling_qwen3_5 import (
    torch_chunk_gated_delta_rule, torch_recurrent_gated_delta_rule,
)


class GatedDeltaRuleReferenceTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(90)

    def inputs(self, tokens, dtype=torch.float32):
        q = F.normalize(torch.randn(tokens, 16, 128), dim=-1).to(dtype)
        k = F.normalize(torch.randn_like(q.float()), dim=-1).to(dtype)
        v = torch.randn(tokens, 16, 128).to(dtype)
        beta = torch.rand(tokens, 16).to(dtype)
        g = -torch.rand(tokens, 16) * 0.1
        state = (torch.randn(1, 16, 128, 128) * 0.1).to(dtype)
        return q, k, v, beta, g, state

    def test_gdn_decode_prefill_and_chunk_boundary(self):
        for tokens in (1, 64, 129):
            q, k, v, beta, g, state = self.inputs(tokens)
            before = state.clone()
            actual, final = candidate.gated_delta_rule(q, k, v, beta=beta, g=g,
                                                       initial_state=state, scale=128 ** -0.5)
            for oracle in (torch_recurrent_gated_delta_rule, torch_chunk_gated_delta_rule):
                expected, expected_state = oracle(q[None], k[None], v[None], g[None], beta[None],
                                                  initial_state=state.transpose(-1, -2), output_final_state=True)
                torch.testing.assert_close(actual, expected[0], rtol=2e-4, atol=2e-6)
                torch.testing.assert_close(final, expected_state.transpose(-1, -2), rtol=2e-4, atol=2e-6)
            torch.testing.assert_close(state, before, rtol=0, atol=0)

    def test_gdn_fp16_state_rounding_over_64_decode_calls(self):
        q, k, v, beta, g, state = self.inputs(64, torch.float16)
        expected_state = state.transpose(-1, -2).clone()
        for i in range(64):
            actual, state = candidate.gated_delta_rule(q[i:i+1], k[i:i+1], v[i:i+1],
                beta=beta[i:i+1], g=g[i:i+1], initial_state=state, scale=128 ** -0.5)
            expected, expected_state = torch_recurrent_gated_delta_rule(
                q[None, i:i+1], k[None, i:i+1], v[None, i:i+1], g[None, i:i+1], beta[None, i:i+1],
                initial_state=expected_state, output_final_state=True)
            expected_state = expected_state.half()
            self.assertEqual(state.dtype, torch.float16)
            torch.testing.assert_close(actual, expected[0], rtol=2e-3, atol=1e-4)
            # Matmul vs elementwise reduction can round opposite sides of an FP16
            # midpoint. Track both maximum error and aggregate drift over calls.
            error = state.float() - expected_state.transpose(-1, -2).float()
            self.assertLessEqual(error.abs().max().item(), 1e-3)
            self.assertLess((error.norm() / expected_state.float().norm()).item(), 1e-3)

    def test_gdn_scale_zero_and_state_orientation(self):
        q, k, v, beta, g, state = self.inputs(1)
        # Rectangular Dv prevents an accidental transpose from hiding behind 128x128.
        v, state = v[..., :32], state[..., :32, :]
        output, final = candidate.gated_delta_rule(q, k, v, beta=beta, g=g,
                                                   initial_state=state, scale=0.0)
        self.assertEqual(final.shape, (1, 16, 32, 128))
        self.assertEqual(torch.count_nonzero(output), 0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
