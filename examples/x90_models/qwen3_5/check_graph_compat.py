"""Export X90 fallback and unaligned data-movement regression graphs.

Each test has one input/output so operators/x90/test/common/run_graph can execute it.
"""
import argparse
import json
from pathlib import Path

import torch


class GraphCase(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind

    def forward(self, x):
        if self.kind == "concat_history":
            history = torch.zeros((1, 6144, 4), dtype=x.dtype, device=x.device)
            return torch.cat([history, x], dim=-1)
        if self.kind == "slice_prefill":
            return x[:, :, :68][:, :, -64:]
        if self.kind == "slice_decode":
            return x[:, :, -4:]
        if self.kind == "sigmoid":
            return torch.sigmoid(x)
        if self.kind == "split_sizes":
            a, b, c = torch.split(x, [2048, 2048, 2048], dim=-1)
            return a + b * 2 + c * 3
        a, b = torch.chunk(x, 2, dim=-1)
        return a + b * 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import torch_delegate as td
    from cann_local_lm.converter.export.ge_converters import register_ge_converters

    cases = [(f"sigmoid_{n}", "sigmoid", (1, 1, n)) for n in (16, 2048)]
    cases += [("split_sizes", "split_sizes", (1, 1, 6144)),
              ("split_chunk", "split_chunk", (1, 1, 8, 512))]
    cases += [(f"concat_history_t{n}", "concat_history", (1, 6144, n)) for n in (1, 64)]
    cases += [("slice_conv_prefill", "slice_prefill", (1, 6144, 71)),
              ("slice_conv_decode", "slice_decode", (1, 6144, 5))]
    torch.manual_seed(90)
    with td.lite_export_context(td.LiteConfig(target_soc="KirinX90")):
        register_ge_converters()
        for name, kind, shape in cases:
            directory = args.output / name
            directory.mkdir(parents=True)
            x = (torch.randn(shape) * 3).half()
            if kind == "sigmoid":
                x.flatten()[:7] = torch.tensor([-100, -20, -1, 0, 1, 20, 100]).half()
            module = GraphCase(kind).eval()
            expected = module(x)
            ep = torch.export.export(module, (x,))
            content = td.export_to_epair(ep)
            assert content.manifest.cpu_nodes == 0
            (directory / "model.json").write_text(json.dumps(content.ep_json), encoding="utf-8")
            (directory / "weight_info.json").write_text(json.dumps({"graphs": {"single": {}}, "blobs": {}}))
            x.numpy().tofile(directory / "input0.bin")
            expected.numpy().tofile(directory / "expected.bin")
            (directory / "case.json").write_text(json.dumps({
                "input_bytes": x.numel() * 2, "output_bytes": expected.numel() * 2,
                "shape": shape, "kind": kind}))
            print(f"EXPORTED {name}", flush=True)


if __name__ == "__main__":
    main()
