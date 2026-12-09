"""Generate custom operator graphs and independent PyTorch device-test oracles."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def cases():
    result = []
    for tokens in (1, 64):
        result.extend([
            dict(name=f"swish_t{tokens}", op="swish", shape=[1, tokens, 6144]),
            dict(name=f"softplus_t{tokens}", op="softplus", shape=[1, tokens, 16], dtype="float32"),
            dict(name=f"l2_t{tokens}", op="l2_normalize", shape=[1, tokens, 16, 128]),
        ])
    result.extend([
        dict(name="swish_tail", op="swish", shape=[257]),
        dict(name="swish_fp32", op="swish", shape=[1, 64, 2048], dtype="float32"),
        dict(name="softplus_beta", op="softplus", shape=[257], attrs=dict(beta=2.5, threshold=3.)),
        dict(name="softplus_negative_threshold", op="softplus", shape=[257],
             dtype="float32", attrs=dict(beta=.5, threshold=-2.)),
        dict(name="l2_tiny", op="l2_normalize", shape=[2, 3, 128], mode="tiny"),
        dict(name="l2_large", op="l2_normalize", shape=[1, 64, 16, 128], mode="large"),
        dict(name="l2_axis", op="l2_normalize", shape=[2, 7, 3], dtype="float32",
             attrs=dict(dim=1, eps=1e-4)),
    ])
    for length, padding, bias in [(5, 0, False), (64, 3, False), (68, 3, False),
                                  (4, 0, True), (1, 3, True), (67, 0, True)]:
        result.append(dict(name=f"conv_l{length}_p{padding}_b{int(bias)}",
                           op="depthwise_conv1d", shape=[1, 6144 if not bias else 17, length],
                           bias=bias, attrs=dict(padding=padding)))
    return result


def inputs(case):
    generator = torch.Generator().manual_seed(20261130)
    dtype = getattr(torch, case.get("dtype", "float16"))
    x = torch.randn(case["shape"], generator=generator).to(dtype)
    if case["op"] in ("swish", "softplus"):
        values = [-1000., -100., -20., -16., -12., -1., -0., 0., 1., 12., 20., 100., 1000.]
        x.flatten()[:len(values)] = torch.tensor(values, dtype=dtype)
        if case["op"] == "softplus":
            attrs = case.get("attrs", {})
            boundary = attrs.get("threshold", 20.) / attrs.get("beta", 1.)
            x.flatten()[-3:] = torch.tensor([boundary - .01, boundary, boundary + .01], dtype=dtype)
    if case["op"] == "l2_normalize":
        x.reshape(-1, x.shape[-1])[0].zero_()
        if case.get("mode") == "tiny":
            x *= 1e-5
        elif case.get("mode") == "large":
            x *= 1000
    values = [x]
    if case["op"] == "depthwise_conv1d":
        values.append(torch.randn((x.shape[1], 1, 4), generator=generator).to(dtype))
        if case["bias"]:
            values.append(torch.randn(x.shape[1], generator=generator).to(dtype))
    return values


def oracle(case, values):
    x = values[0].float()
    attrs = case.get("attrs", {})
    if case["op"] == "swish":
        y = F.silu(x)
    elif case["op"] == "softplus":
        y = F.softplus(x, **attrs)
    elif case["op"] == "l2_normalize":
        dim, eps = attrs.get("dim", -1), attrs.get("eps", 1e-6)
        y = x * torch.rsqrt(torch.sum(x.square(), dim=dim, keepdim=True) + eps)
    else:
        bias = values[2].float() if len(values) == 3 else None
        y = F.conv1d(x, values[1].float(), bias, groups=x.shape[1], **attrs)
    return y.to(values[0].dtype)


def load_recipes():
    path = REPO / "cann_local_lm/converter/export/ge_converters/_x90_simple_ops.py"
    spec = importlib.util.spec_from_file_location("x90_recipes", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def export_graph(case, values, expected, directory):
    from torchair._ge_concrete_graph import ge_apis as ge
    from torchair.ge._ge_graph import DataType, GeGraph

    recipes = load_recipes()
    with GeGraph(name=case["name"]) as graph:
        tensors = []
        for i, value in enumerate(values):
            dtype = DataType.DT_FLOAT16 if value.dtype == torch.float16 else DataType.DT_FLOAT
            tensor = ge.Data(index=i, dtype=dtype, shape=list(value.shape), placement="NPU")
            tensor.set_meta(value)
            tensors.append(tensor)
        attrs = dict(case.get("attrs", {}))
        if case["op"] == "depthwise_conv1d":
            attrs["groups"] = values[0].shape[1]
        y = getattr(recipes, case["op"])(*tensors, **attrs)
        y.set_meta(expected)
        ge.NetOutput([y])
        (directory / "model.pb").write_bytes(graph.SerializeToString())
        (directory / "graph.txt").write_text(str(graph._proto), encoding="utf-8")


def generate(output, export=False):
    output.mkdir(parents=True, exist_ok=True)
    manifest = []
    for case in cases():
        directory = output / case["name"]
        directory.mkdir(exist_ok=True)
        values = inputs(case)
        expected = oracle(case, values)
        for i, value in enumerate(values):
            value.numpy().tofile(directory / f"input{i}.bin")
        expected.numpy().tofile(directory / "expected.bin")
        item = dict(case, input_bytes=[v.numel() * v.element_size() for v in values],
                    output_bytes=expected.numel() * expected.element_size(),
                    output_shape=list(expected.shape), dtype=str(expected.numpy().dtype))
        (directory / "case.json").write_text(json.dumps(item, indent=2) + "\n", encoding="utf-8")
        manifest.append(item)
        if export:
            export_graph(case, values, expected, directory)
    (output / "cases.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    lines = ['#!/bin/sh', 'set -eu', 'cd "$(dirname "$0")"', 'test -x ./run_graph || chmod +x ./run_graph',
             'mkdir -p results']
    for item in manifest:
        name = item["name"]
        sizes = " ".join(str(n) for n in item["input_bytes"] + [item["output_bytes"]])
        lines.append(f'./run_graph {name}/model.omc {name} results/{name} {item["dtype"]} {sizes}')
    lines.append('echo "ALL SIMPLE OP CASES PASSED"')
    (output / "run_suite.sh").write_bytes(("\n".join(lines) + "\n").encode("utf-8"))
    print(f"Prepared {len(manifest)} cases in {output}")


def compare(data, results):
    report = []
    for case in json.loads((data / "cases.json").read_text()):
        expected = np.fromfile(data / case["name"] / "expected.bin", dtype=case["dtype"]).astype(np.float64)
        actual = np.fromfile(results / case["name"] / "output.bin", dtype=case["dtype"]).astype(np.float64)
        if actual.shape != expected.shape or not np.isfinite(actual).all():
            raise ValueError(f"Invalid output: {case['name']}")
        atol, rtol = (2e-7, 2e-3) if case["dtype"] == "float16" else (1e-7, 2e-5)
        if case["op"] == "depthwise_conv1d":
            atol = 2e-5
        error = np.abs(actual - expected)
        passed = bool(np.all(error <= atol + rtol * np.abs(expected)))
        report.append(dict(name=case["name"], passed=passed, elements=actual.size,
                           max_abs=float(error.max()), atol=atol, rtol=rtol))
    (results / "precision.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all(c["passed"] for c in report):
        raise ValueError("Device precision check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["generate", "export", "compare"])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.action == "compare":
        if args.results is None:
            parser.error("compare requires --results")
        compare(args.data, args.results)
    elif args.action == "export":
        import torch_delegate as td
        from torch_delegate.lite_context import prepare_lite_torchair
        with td.lite_export_context(td.LiteConfig(target_soc="KirinX90")):
            prepare_lite_torchair()
            generate(args.data, export=True)
    else:
        generate(args.data)


if __name__ == "__main__":
    main()
