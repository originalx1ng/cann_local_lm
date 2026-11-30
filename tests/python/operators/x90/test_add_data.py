import tempfile
import unittest
from pathlib import Path

import numpy as np

from examples.x90_operators.add.add_data import generate, verify


class AddDataTests(unittest.TestCase):
    def test_verifier_rejects_corruption_nonfinite_and_truncation(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            generate(directory)
            expected = np.fromfile(directory / "expected.bin", dtype=np.float16)
            actual_path = directory / "synthetic-test-output.bin"
            expected.tofile(actual_path)
            self.assertEqual(verify(directory, actual_path)["mismatches"], 0)
            corrupt = expected.copy()
            corrupt[0] += 1
            corrupt.tofile(actual_path)
            with self.assertRaises(AssertionError):
                verify(directory, actual_path)
            corrupt[0] = np.nan
            corrupt.tofile(actual_path)
            with self.assertRaises(ValueError):
                verify(directory, actual_path)
            expected[:-1].tofile(actual_path)
            with self.assertRaises(ValueError):
                verify(directory, actual_path)


if __name__ == "__main__":
    unittest.main()
