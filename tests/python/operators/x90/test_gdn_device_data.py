"""Test GDN acceptance data and reject corrupted output/state evidence."""
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
import torch

from examples.x90_operators.gated_delta_rule.data import Case, generate, verify
from operators.x90.gated_delta_rule.reference import gated_delta_rule


class GdnDeviceDataTests(unittest.TestCase):
    def test_device_verifier_rejects_corruption_nonfinite_and_truncation(self):
        with tempfile.TemporaryDirectory() as temporary:
            data, actual = Path(temporary) / "data", Path(temporary) / "synthetic-output"
            generate(data, Case())
            actual.mkdir()
            for name, source in (("output", "expected_output"), ("final_state", "expected_state")):
                shutil.copyfile(data / f"{source}.bin", actual / f"{name}.bin")
            self.assertEqual(verify(data, actual)["final_state"]["max_abs_error"], 0)
            for name in ("output", "final_state"):
                path = actual / f"{name}.bin"
                values = np.fromfile(path, dtype=np.float16)
                for bad in (np.full_like(values, np.nan), values + 1, values[:-1]):
                    bad.tofile(path)
                    with self.assertRaises((ValueError, AssertionError)):
                        verify(data, actual)
                values.tofile(path)

    def test_prefill_data_matches_exported_state_layout_and_fp16_call_rounding(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            generate(data, Case(tokens=64, steps=2, active=37))
            def read(name, shape, dtype=np.float16):
                return torch.from_numpy(np.fromfile(data / f"{name}.bin", dtype=dtype).reshape(shape))
            state = read("initial_state", (1, 16, 128, 128))
            q, k, v = [read(name, (2, 64, 16, 128)) for name in ("query", "key", "value")]
            beta = read("beta", (2, 64, 16))
            g = read("g", (2, 64, 16), np.float32)
            expected = read("expected_output", (2, 64, 16, 128))
            for step in range(2):
                out, state = gated_delta_rule(q[step, :37], k[step, :37], v[step, :37],
                    beta=beta[step, :37], g=g[step, :37], initial_state=state, scale=128 ** -0.5)
                torch.testing.assert_close(out, expected[step, :37], rtol=2e-3, atol=1e-4)
                self.assertEqual(torch.count_nonzero(expected[step, 37:]), 0)
            torch.testing.assert_close(state, read("expected_state", state.shape), rtol=2e-3, atol=1e-3)

    def test_empty_length_preserves_state_and_rejects_out_of_range_length(self):
        with tempfile.TemporaryDirectory() as temporary:
            data = Path(temporary)
            generate(data, Case(active=0))
            self.assertEqual((data / "initial_state.bin").read_bytes(), (data / "expected_state.bin").read_bytes())
            self.assertFalse(np.fromfile(data / "expected_output.bin", dtype=np.float16).any())
            with self.assertRaises(ValueError):
                generate(data, Case(active=2))

    def test_changing_lengths_match_prefix_recurrence_and_reject_nonzero_padding(self):
        with tempfile.TemporaryDirectory() as temporary:
            data, actual = Path(temporary) / "data", Path(temporary) / "actual"
            lengths = (64, 17, 0, 1, 53)
            generate(data, Case(tokens=64, steps=5, active_lengths=lengths))
            actual.mkdir()
            np.testing.assert_array_equal(np.fromfile(data / "lengths.bin", np.int32), lengths)
            state = torch.from_numpy(np.fromfile(data / "initial_state.bin", np.float16).reshape(1, 16, 128, 128))
            inputs = {name: torch.from_numpy(np.fromfile(data / f"{name}.bin", dtype).reshape(shape))
                      for name, dtype, shape in [(n, np.float16, (5, 64, 16, 128)) for n in ("query", "key", "value")]
                      + [("beta", np.float16, (5, 64, 16)), ("g", np.float32, (5, 64, 16))]}
            expected = np.fromfile(data / "expected_output.bin", np.float16).reshape(5, 64, 16, 128)
            for step, length in enumerate(lengths):
                self.assertFalse(expected[step, length:].any())
                if length:
                    out, state = gated_delta_rule(*(inputs[n][step, :length] for n in ("query", "key", "value")),
                        beta=inputs["beta"][step, :length], g=inputs["g"][step, :length], initial_state=state, scale=128 ** -0.5)
                    torch.testing.assert_close(out, torch.from_numpy(expected[step, :length]), rtol=2e-3, atol=1e-4)
            torch.testing.assert_close(state, torch.from_numpy(np.fromfile(data / "expected_state.bin", np.float16).reshape(state.shape)), rtol=2e-3, atol=1e-3)
            for target, source in (("output", "expected_output"), ("final_state", "expected_state")):
                shutil.copyfile(data / f"{source}.bin", actual / f"{target}.bin")
            verify(data, actual)
            expected[2, 0, 0, 0] = np.float16(1e-7)
            expected.tofile(actual / "output.bin")
            with self.assertRaisesRegex(AssertionError, "Inactive token"):
                verify(data, actual)
            for invalid in ((64,), (64, 17, -1, 1, 53), (64, 17, 0, 1, 65)):
                with self.assertRaises(ValueError):
                    generate(data, Case(tokens=64, steps=5, active_lengths=invalid))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
