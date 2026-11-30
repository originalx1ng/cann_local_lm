"""Generate deterministic Add inputs or verify a raw FP16 device output."""
import argparse
import json
from pathlib import Path

import numpy as np


def generate(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(90)
    x = rng.uniform(-4, 4, (8, 2048)).astype(np.float16)
    y = rng.uniform(-4, 4, (8, 2048)).astype(np.float16)
    expected = (x.astype(np.float32) + y.astype(np.float32)).astype(np.float16)
    for name, data in (("x", x), ("y", y), ("expected", expected)):
        data.tofile(output / f"{name}.bin")


def verify(directory: Path, actual_path: Path) -> dict:
    expected = np.fromfile(directory / "expected.bin", dtype=np.float16)
    actual = np.fromfile(actual_path, dtype=np.float16)
    if actual.shape != expected.shape or expected.size != 8 * 2048:
        raise ValueError("Expected exactly 16384 FP16 elements")
    if not np.isfinite(actual).all():
        raise ValueError("Nonfinite device output")
    error = np.abs(actual.astype(np.float32) - expected.astype(np.float32))
    # FP16 Add has one correctly rounded addition, so exact equality is required.
    result = {"elements": actual.size, "max_abs_error": float(error.max()),
              "mismatches": int(np.count_nonzero(actual != expected))}
    if result["mismatches"]:
        raise AssertionError(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--actual", type=Path)
    args = parser.parse_args()
    if args.actual:
        print(json.dumps(verify(args.data_dir, args.actual), indent=2))
    else:
        generate(args.data_dir)
