"""Require the real GE/Host path to reject malformed custom operator attributes."""
import argparse
from pathlib import Path
import subprocess


def check(build):
    import torch_delegate as td
    from torch_delegate.lite_context import prepare_lite_torchair

    destination = build / "contract-checks"
    destination.mkdir()
    cases = [
        ("beta_zero", "softplus_beta", "X90Softplus", "beta", "f", 0.),
        ("threshold_nan", "softplus_t1", "X90Softplus", "threshold", "f", float("nan")),
        ("axis_invalid", "l2_t1", "X90L2Normalize", "axis", "i", 99),
        ("epsilon_zero", "l2_t1", "X90L2Normalize", "eps", "f", 0.),
        ("padding_invalid", "conv_l5_p0_b0", "X90DepthwiseConv1D", "padding", "i", 1),
    ]
    with td.lite_export_context(td.LiteConfig(target_soc="KirinX90")):
        prepare_lite_torchair()
        from torchair.ge._ge_graph import GeGraph
        for name, source, kind, attr, field, value in cases:
            graph = GeGraph(serialized_model_def=(build / "package" / source / "model.pb").read_bytes())
            node = next(n for n in graph._proto.op if n.type == kind)
            setattr(node.attr[attr], field, value)
            directory = destination / name
            directory.mkdir()
            (directory / "invalid.pb").write_bytes(graph.SerializeToString())
            with (directory / "build.log").open("w") as log:
                result = subprocess.run([str(build / "compile_graph"), "invalid.pb", "invalid"],
                                        cwd=directory, stdout=log, stderr=subprocess.STDOUT, check=False)
            log = (directory / "build.log").read_text(errors="replace")
            if result.returncode != 1 or "GE graph compilation status=" not in log or (directory / "invalid.omc").exists():
                raise RuntimeError(f"Contract rejection failed or environment error: {name}")
            print(f"REJECTED {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    check(parser.parse_args().build.resolve())
