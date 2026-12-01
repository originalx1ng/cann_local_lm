"""Deterministic GDN cases and comparison of actual NPU output/state to a CPU oracle."""
import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from cann_local_lm.models.qwen3_5.modeling_qwen3_5 import torch_recurrent_gated_delta_rule


@dataclass
class Case:
    tokens: int = 1
    steps: int = 1
    seed: int = 90
    zero_state: bool = False
    scale: float = 128 ** -0.5
    active: int | None = None
    gate: str = "normal"
    active_lengths: tuple[int, ...] | None = None


CASES = {
    "decode_zero_state": Case(zero_state=True),
    "decode_nonzero": Case(seed=91),
    "decode_chain": Case(steps=64, seed=92),
    "prefill": Case(tokens=64, seed=93),
    "prefill_chain": Case(tokens=64, steps=2, seed=94),
    "prefill_short": Case(tokens=64, active=37, seed=95),
    "empty": Case(active=0, seed=96),
    "zero_scale": Case(scale=0.0, seed=97),
    "no_g": Case(gate="none", seed=98),
    "gate_extremes": Case(gate="extreme", seed=99),
    "prefill_decode": Case(seed=100),
    "prefill_varying_lengths": Case(tokens=64, steps=5, seed=101,
                                     active_lengths=(64, 17, 0, 1, 53)),
}


def active_lengths(case: Case) -> tuple[int, ...]:
    lengths = (tuple(case.active_lengths) if case.active_lengths is not None else
               (case.tokens if case.active is None else case.active,) * case.steps)
    if (case.tokens not in (1, 64) or case.steps < 1 or len(lengths) != case.steps
            or any(not isinstance(n, int) or not 0 <= n <= case.tokens for n in lengths)):
        raise ValueError("Expected T=1/64, positive steps, and one valid length per step")
    return lengths


def oracle(inputs: dict[str, torch.Tensor], case: Case) -> tuple[torch.Tensor, torch.Tensor]:
    state = inputs["initial_state"].transpose(-1, -2).contiguous()
    outputs = []
    for step, active in enumerate(active_lengths(case)):
        out = torch.zeros(case.tokens, 16, 128, dtype=torch.float16)
        if active:
            q = inputs["query"][step, :active].float() * (case.scale * 128 ** 0.5)
            result, state = torch_recurrent_gated_delta_rule(
                q[None], inputs["key"][step, :active].float()[None],
                inputs["value"][step, :active].float()[None], inputs["g"][step, :active][None],
                inputs["beta"][step, :active].float()[None],
                initial_state=state, output_final_state=True)
            out[:active] = result[0].half()
            state = state.half()
        outputs.append(out)
    return torch.stack(outputs), state.transpose(-1, -2).contiguous()


def generate(directory: Path, case: Case, initial_state: torch.Tensor | None = None) -> None:
    lengths = active_lengths(case)
    directory.mkdir(parents=True, exist_ok=True)
    rng = torch.Generator().manual_seed(case.seed)
    shape = (case.steps, case.tokens, 16, 128)
    inputs = {name: F.normalize(torch.randn(shape, generator=rng), dim=-1).half()
              for name in ("query", "key")}
    inputs["value"] = torch.randn(shape, generator=rng).half()
    inputs["beta"] = torch.rand(shape[:-1], generator=rng).half()
    inputs["g"] = -torch.rand(shape[:-1], generator=rng) * 0.1
    state = torch.randn(1, 16, 128, 128, generator=rng) * 0.1
    inputs["initial_state"] = (state * (not case.zero_state)).half()
    if initial_state is not None:
        if initial_state.shape != (1, 16, 128, 128) or initial_state.dtype != torch.float16:
            raise ValueError("Override state must be FP16 [1,16,128,128]")
        inputs["initial_state"] = initial_state
    inputs["lengths"] = torch.tensor(lengths, dtype=torch.int32)
    if case.gate == "none":
        inputs["g"].zero_()
    elif case.gate == "extreme":
        inputs["g"][..., ::3] = -80
        inputs["g"][..., 1::3] = -10
        inputs["g"][..., 2::3] = 0
        inputs["beta"][..., ::2] = 0
        inputs["beta"][..., 1::2] = 1
    expected, final = oracle(inputs, case)
    for name, tensor in {**inputs, "expected_output": expected, "expected_state": final}.items():
        tensor.contiguous().numpy().tofile(directory / f"{name}.bin")
    (directory / "case.json").write_text(json.dumps(asdict(case), indent=2) + "\n")


def compare(actual: np.ndarray, expected: np.ndarray, atol: float) -> dict:
    if actual.shape != expected.shape or not np.isfinite(actual).all():
        raise ValueError("Wrong output length or nonfinite values")
    a, e = actual.astype(np.float64), expected.astype(np.float64)
    difference = a - e
    norm = float(np.linalg.norm(e))
    metrics = {"elements": int(a.size), "max_abs_error": float(np.abs(difference).max()),
               "relative_l2_error": float(np.linalg.norm(difference) / norm) if norm else float(np.linalg.norm(difference))}
    if not np.allclose(a, e, rtol=2e-3, atol=atol) or metrics["relative_l2_error"] > 1e-3:
        raise AssertionError(metrics)
    if norm == 0 and np.count_nonzero(a):
        raise AssertionError("Expected exactly zero output")
    return metrics


def generate_suite(directory: Path) -> None:
    for name, case in CASES.items():
        state = None
        if name == "prefill_decode":
            values = np.fromfile(directory / "prefill/expected_state.bin", dtype=np.float16)
            state = torch.from_numpy(values.reshape(1, 16, 128, 128))
        generate(directory / name, case, state)


def verify(directory: Path, actual: Path) -> dict:
    case = Case(**json.loads((directory / "case.json").read_text()))
    result = {}
    for name, expected_name, atol, size in (
        ("output", "expected_output", 1e-4, case.steps * case.tokens * 16 * 128),
        ("final_state", "expected_state", 1e-3, 16 * 128 * 128),
    ):
        expected = np.fromfile(directory / f"{expected_name}.bin", dtype=np.float16)
        path = actual / f"{name}.bin"
        if expected.size != size or path.stat().st_size != size * 2:
            raise ValueError(f"Incorrect {name} byte count")
        values = np.fromfile(path, dtype=np.float16)
        result[name] = compare(values, expected, atol)
        if name == "output":
            steps = values.reshape(case.steps, case.tokens, 16, 128)
            for step, active in enumerate(active_lengths(case)):
                if np.count_nonzero(steps[step, active:]):
                    raise AssertionError("Inactive token output must be exactly zero")
    return result


def verify_suite(directory: Path, actual: Path) -> dict:
    if (actual / "suite.exit").read_text().strip() != "0":
        raise AssertionError("Device suite did not complete successfully")
    result = {}
    for name in CASES:
        if (actual / name / "run.exit").read_text().strip() != "0":
            raise AssertionError(f"Device run failed: {name}")
        result[name] = verify(directory / name, actual / name)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--case", choices=CASES, default="decode_nonzero")
    parser.add_argument("--actual", type=Path)
    parser.add_argument("--all", action="store_true", help="Generate or verify the complete acceptance suite")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.actual:
        validate = verify_suite if args.all else verify
        print(json.dumps(validate(args.directory, args.actual), indent=2))
    else:
        if args.all:
            generate_suite(args.directory)
        else:
            generate(args.directory, CASES[args.case])
