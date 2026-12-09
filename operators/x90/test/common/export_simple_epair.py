"""Exercise the production torch.export -> EPAIR path for the X90 cases."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from simple_ops_data import cases, inputs
from cann_local_lm.converter.export.ge_converters import register_ge_converters


class OperatorModel(torch.nn.Module):
    def __init__(self, case):
        super().__init__()
        self.case = case

    def forward(self, x, weight=None, bias=None):
        attrs = self.case.get("attrs", {})
        op = self.case["op"]
        if op == "swish":
            return F.silu(x)
        if op == "softplus":
            return F.softplus(x, **attrs)
        if op == "l2_normalize":
            return torch.ops.cann_local_lm.l2norm.default(x, attrs.get("dim", -1), attrs.get("eps", 1e-6))
        return F.conv1d(x, weight, bias, groups=x.shape[1], **attrs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--case")
    args = parser.parse_args()
    import torch_delegate as td

    with td.lite_export_context(td.LiteConfig(target_soc="KirinX90")):
        register_ge_converters()
        for case in cases():
            if args.case and case["name"] != args.case:
                continue
            directory = args.output / case["name"]
            directory.mkdir(parents=True, exist_ok=True)
            ep = torch.export.export(OperatorModel(case).eval(), tuple(inputs(case)))
            content = td.export_to_epair(ep)
            assert content.manifest.cpu_nodes == 0
            assert content.manifest.total_nodes == content.manifest.converted_nodes
            (directory / "model.json").write_text(json.dumps(content.ep_json), encoding="utf-8")
            (directory / "weight_info.json").write_text(
                json.dumps({"graphs": {"single": {}}, "blobs": {}}), encoding="utf-8")
            print(f"EPAIR PASS {case['name']}: {content.manifest.converted_nodes} nodes")


if __name__ == "__main__":
    main()
