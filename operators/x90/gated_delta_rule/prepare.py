"""Prepare an X90 source package using the templates in the installed CANN SDK."""
import argparse
import json
from pathlib import Path
import shutil


def prepare(toolkit: Path, output: Path) -> None:
    templates = toolkit / "tools/op_project_templates/ascendc"
    if not (templates / "customize/CMakeLists.txt").is_file():
        raise FileNotFoundError(f"CANN Ascend C customize template missing: {templates}")
    if output.exists():
        raise FileExistsError(f"Use a fresh build directory: {output}")
    shutil.copytree(templates / "customize", output)
    shutil.copytree(templates / "common/util", output / "cmake/util", dirs_exist_ok=True)
    source = Path(__file__).resolve().parent
    for name in ("op_host", "op_kernel"):
        shutil.copytree(source / name, output / name, dirs_exist_ok=True)
    presets_path = output / "CMakePresets.json"
    presets = json.loads(presets_path.read_text())
    config = presets["configurePresets"][0]["cacheVariables"]
    settings = {
        "ASCEND_COMPUTE_UNIT": "kirinx90",
        "ASCEND_CANN_PACKAGE_PATH": str(toolkit.resolve()),
        "vendor_name": "cann_local_lm_x90_gdn",
        "ENABLE_SOURCE_PACKAGE": "True",
        "ENABLE_BINARY_PACKAGE": "False",
        "ENABLE_TEST": "False",
    }
    for name, value in settings.items():
        config[name]["value"] = value
    presets_path.write_text(json.dumps(presets, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toolkit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.toolkit, args.output)
