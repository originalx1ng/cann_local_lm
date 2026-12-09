"""Integration/contract checks using actual TorchAir converter registration.

Run each target in a fresh process (Lite mode is process-scoped).
"""

import argparse
from pathlib import Path
import sys

import torch

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))


def check(target):
    import torch_delegate as td
    from cann_local_lm.converter.export.ge_converters import register_ge_converters

    with td.lite_export_context(td.LiteConfig(target_soc=target)):
        register_ge_converters()
        from torchair._ge_concrete_graph.fx2ge_converter import get_or_auto_gen_converter
        from torchair._ge_concrete_graph import ge_apis as ge
        from torchair.ge._ge_graph import DataType, GeGraph
        from cann_local_lm.converter.export.ge_converters import _x90_simple_ops as ops

        with GeGraph(name="registration") as graph:
            def tensor(index, dims):
                t = ge.Data(index=index, dtype=DataType.DT_FLOAT16, shape=dims, placement="NPU")
                t.set_meta(torch.empty(dims, dtype=torch.float16))
                return t

            x, w, bias = tensor(0, [1, 17, 5]), tensor(1, [17, 1, 4]), tensor(2, [17])
            get_or_auto_gen_converter(torch.ops.aten.silu.default)(x)
            get_or_auto_gen_converter(torch.ops.aten.softplus.default)(x, 2.5, 3.)
            get_or_auto_gen_converter(torch.ops.cann_local_lm.l2norm.default)(x, -1, 1e-6)
            get_or_auto_gen_converter(torch.ops.aten.conv1d.default)(x, w, bias, 1, 0, 1, 17)
            types = {op.type for op in graph._proto.op}
            missing = {"Swish", "SoftplusV2", "L2Normalize", "Conv2DV2"}
            if target.lower() == "kirinx90":
                assert not types & missing, types & missing
                assert {"X90Swish", "X90Softplus", "X90L2Normalize", "X90DepthwiseConv1D"} <= types
                invalid = [lambda: ops.softplus(x, beta=0), lambda: ops.softplus(x, threshold=float("nan")),
                           lambda: ops.l2_normalize(x, eps=0), lambda: ops.l2_normalize(x, dim=3),
                           lambda: ops.depthwise_conv1d(x, w, groups=17, stride=2),
                           lambda: ops.depthwise_conv1d(x, w, groups=17, padding=1),
                           lambda: ops.depthwise_conv1d(x, w, groups=1)]
                for call in invalid:
                    try:
                        call()
                    except ValueError:
                        continue
                    raise AssertionError("Invalid contract accepted")
            else:
                assert missing <= types, missing - types
        print(f"PASS {target}: registration, target isolation and contracts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="KirinX90")
    check(parser.parse_args().target)
