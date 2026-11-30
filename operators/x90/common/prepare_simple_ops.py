"""Assemble the four separately maintained operators into one X90 OPP package."""
import argparse
import json
from pathlib import Path
import shutil


def prepare(toolkit, output):
    templates = toolkit / "tools/op_project_templates/ascendc"
    if output.exists():
        raise FileExistsError(f"Use a fresh directory: {output}")
    shutil.copytree(templates / "customize", output)
    shutil.copytree(templates / "common/util", output / "cmake/util", dirs_exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    for name in ("swish", "softplus", "l2_normalize", "depthwise_conv1d"):
        for section in ("op_host", "op_kernel"):
            shutil.copytree(root / name / section, output / section, dirs_exist_ok=True)
    for name in ("simple_host.h", "simple_tiling.h"):
        shutil.copy2(root / "common" / name, output / "op_host" / name)
    # Make each packaged entry self-contained, including the current shared
    # implementation. GE disk caching must also be disabled when compiling it.
    shared_kernel = (root / "common/simple_kernel.h").read_text().replace("#pragma once\n", "", 1)
    for entry in (output / "op_kernel").glob("x90_*.cpp"):
        source = entry.read_text().replace('#include "simple_kernel.h"', shared_kernel)
        entry.write_text(source)
    preset = output / "CMakePresets.json"
    config = json.loads(preset.read_text())
    values = config["configurePresets"][0]["cacheVariables"]
    for name, value in dict(ASCEND_COMPUTE_UNIT="kirinx90", ASCEND_CANN_PACKAGE_PATH=str(toolkit.resolve()),
                            vendor_name="cann_local_lm_x90_simple", ENABLE_SOURCE_PACKAGE="True",
                            ENABLE_BINARY_PACKAGE="False", ENABLE_TEST="False").items():
        values[name]["value"] = value
    preset.write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolkit", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.toolkit, args.output)
