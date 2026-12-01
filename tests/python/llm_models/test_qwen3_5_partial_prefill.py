"""A padded prefill must leave exactly the state of its real token prefix."""
import unittest

import torch

from cann_local_lm.converter.saver import _rename_runtime_inputs

from cann_local_lm.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from cann_local_lm.models.qwen3_5.export_wrapper import Qwen3_5ExportWrapper
from cann_local_lm.models.qwen3_5.modeling_qwen3_5 import (
    Qwen3_5ForCausalLM,
    Qwen3_5GatedDeltaNet,
)


def small_config():
    return Qwen3_5TextConfig(
        hidden_size=16, intermediate_size=32, vocab_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, max_position_embeddings=128, full_attention_interval=2,
        linear_num_key_heads=2, linear_num_value_heads=2,
        linear_key_head_dim=8, linear_value_head_dim=8,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.,
                         "partial_rotary_factor": 0.5, "mrope_section": [2, 2, 2]},
    )


class PartialPrefillTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(2)

    @torch.no_grad()
    def test_export_uses_physical_state_layer_names(self):
        config = small_config()
        config.num_hidden_layers = 16
        config.layer_types = ["linear_attention"] * 16
        for index in (3, 7, 11, 15):
            config.layer_types[index] = "full_attention"
        model = Qwen3_5ForCausalLM(config).eval()
        wrapper = Qwen3_5ExportWrapper(model, kv_cache_max_len=128).eval()
        for seq in (1, 8):
            with self.subTest(seq=seq):
                inputs = wrapper.get_sample_inputs(seq, use_embeddings=True)
                ep = torch.export.export(wrapper, inputs, strict=False)
                expected = ep.module()(*inputs)
                _rename_runtime_inputs(ep, wrapper)
                names = {name for name in ep.graph_signature.user_inputs if isinstance(name, str)}
                self.assertIn("past_key_values_3_0", names)
                self.assertIn("past_key_values_7_1", names)
                self.assertIn("past_key_values_15_0", names)
                self.assertNotIn("past_key_values_0_0", names)
                self.assertFalse(any(name.startswith("delta_states_") for name in names))
                self.assertIn("conv_state_in_layer_6", names)
                self.assertIn("rstate_in_layer_6", names)
                torch.testing.assert_close(ep.module()(*inputs), expected)

    @torch.no_grad()
    def test_gdn_prefix_state_and_following_decode(self):
        layer = Qwen3_5GatedDeltaNet(small_config(), 0).eval()
        for count in (1, 3, 17, 63, 64):
            with self.subTest(tokens=count):
                conv = torch.randn(1, 48, 4)
                state = torch.randn(1, 2, 8, 8) * .1
                inputs = torch.randn(1, 64, 16)
                expected = layer(inputs[:, :count], conv_state=conv, recurrent_state=state)
                actual = layer(inputs, conv_state=conv, recurrent_state=state,
                               actual_seq_lengths=torch.tensor([count], dtype=torch.int32))
                torch.testing.assert_close(actual[0][:, :count], expected[0], atol=2e-6, rtol=2e-5)
                for got, ref in zip(actual[1:], expected[1:]):
                    torch.testing.assert_close(got, ref, atol=2e-6, rtol=2e-5)
                for _ in range(3):
                    token = torch.randn(1, 1, 16)
                    actual = layer(token, conv_state=actual[1], recurrent_state=actual[2])
                    expected = layer(token, conv_state=expected[1], recurrent_state=expected[2])
                    torch.testing.assert_close(actual[0], expected[0], atol=2e-6, rtol=2e-5)

    @torch.no_grad()
    def test_first_prefill_without_history(self):
        layer = Qwen3_5GatedDeltaNet(small_config(), 0).eval()
        inputs = torch.randn(1, 64, 16)
        expected = layer(inputs[:, :3])
        actual = layer(inputs, actual_seq_lengths=torch.tensor([3], dtype=torch.int32))
        for got, ref in zip(actual[1:], expected[1:]):
            torch.testing.assert_close(got, ref, atol=2e-6, rtol=2e-5)

    @torch.no_grad()
    def test_per_batch_lengths(self):
        layer = Qwen3_5GatedDeltaNet(small_config(), 0).eval()
        inputs, conv, state = torch.randn(2, 64, 16), torch.randn(2, 48, 4), torch.randn(2, 2, 8, 8)
        lengths = torch.tensor([3, 17], dtype=torch.int32)
        actual = layer(inputs, conv_state=conv, recurrent_state=state, actual_seq_lengths=lengths)
        for batch, count in enumerate(lengths.tolist()):
            expected = layer(inputs[batch:batch + 1, :count], conv_state=conv[batch:batch + 1],
                             recurrent_state=state[batch:batch + 1])
            for got, ref in zip(actual[1:], expected[1:]):
                torch.testing.assert_close(got[batch:batch + 1], ref, atol=2e-6, rtol=2e-5)

    @torch.no_grad()
    def test_export_keeps_output_position_dynamic(self):
        model = Qwen3_5ForCausalLM(small_config()).eval()
        wrapper = Qwen3_5ExportWrapper(model, kv_cache_max_len=128).eval()
        padded = list(wrapper.get_sample_inputs(64, use_embeddings=True))
        exported = torch.export.export(wrapper, tuple(padded), strict=False).module()
        for count in (3, 17, 64):
            with self.subTest(tokens=count):
                padded[6] = torch.tensor([count - 1], dtype=torch.int32)
                short = list(padded)
                short[1] = padded[1][:, :, :count]
                short[2] = padded[2][:, :count]
                short[4] = padded[4][:count]
                short[5] = padded[5][:, :count]
                reference = wrapper(*short)
                actual = exported(*padded)
                # Compare selected logits and the convolution/recurrent states.
                for index in (0, 3, 4):
                    torch.testing.assert_close(actual[index], reference[index], atol=3e-6, rtol=3e-5)


if __name__ == "__main__":
    unittest.main()
