import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
SPEC = importlib.util.spec_from_file_location(
    "simple_ops_data", ROOT / "examples/x90_operators/common/simple_ops_data.py"
)
DATA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DATA)


class SimpleOpsDataTests(unittest.TestCase):
    def test_verifier_rejects_corruption_and_nonfinite_outputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data, results = root / "data", root / "results"
            (data / "case").mkdir(parents=True)
            (results / "case").mkdir(parents=True)
            (data / "cases.json").write_text(json.dumps([
                dict(name="case", op="softplus", dtype="float32")
            ]))
            expected = np.array([0., .01, 1., 20.], dtype=np.float32)
            expected.tofile(data / "case/expected.bin")
            output = results / "case/output.bin"
            expected.tofile(output)
            with contextlib.redirect_stdout(io.StringIO()):
                DATA.compare(data, results)
                for bad in [expected + 1, np.full(4, np.nan, np.float32), expected[:-1]]:
                    bad.tofile(output)
                    with self.assertRaises(ValueError):
                        DATA.compare(data, results)

    def test_case_dimensions_and_padding_contract(self):
        for case in DATA.cases():
            with self.subTest(name=case["name"]):
                values = DATA.inputs(case)
                expected = DATA.oracle(case, values)
                self.assertTrue(np.isfinite(expected.numpy()).all())
                if case["op"] == "depthwise_conv1d":
                    self.assertEqual(expected.shape[-1], case["shape"][-1] +
                                     2 * case["attrs"]["padding"] - 3)
                else:
                    self.assertEqual(list(expected.shape), case["shape"])


if __name__ == "__main__":
    unittest.main()
