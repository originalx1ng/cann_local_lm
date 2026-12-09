"""A mobile runtime must include weights beyond the GE FileConstant index."""
import json
import runpy
import sys
import tarfile
from pathlib import Path

import pytest


def package_fixture(tmp_path):
    root = tmp_path / "runtime"
    root.mkdir()
    for name in ("bbit", "libcann_lm_engine.so", "libc++_shared.so", "tokenizer.json",
                 "runtime_model.json", "host_weights_0.bin", "host_weights_info.json",
                 "testcase_short.json", "run_short.sh", "run_with_debug.sh"):
        (root / name).write_bytes(name.encode())
    (root / "cases.json").write_text(json.dumps({"short": {}}))
    for phase in ("prefill", "decode"):
        weight = root / phase / "weight"
        weight.mkdir(parents=True)
        (root / phase / f"{phase}.omc").write_bytes(b"graph")
        (weight / "meta.json").write_text(json.dumps({
            "hash_to_weight_file": {"hash": "weight/delegate_graph_weight_combined"}}))
        for name in ("delegate_graph_weight_combined", "weight_0.weight", "SubGraph_test.weight"):
            (weight / name).write_bytes(name.encode())
    return root


def invoke(root, archive, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pack_runtime.py", "--runtime", str(root),
                                     "--archive", str(archive), "--name", "Model"])
    script = Path(__file__).resolve().parents[3] / "examples/x90_models/qwen3_5/pack_runtime.py"
    runpy.run_path(str(script), run_name="__main__")


def test_includes_mobile_weights_and_executable_modes(tmp_path, monkeypatch):
    root = package_fixture(tmp_path)
    archive = tmp_path / "model.tar"
    invoke(root, archive, monkeypatch)
    with tarfile.open(archive) as packed:
        for phase in ("prefill", "decode"):
            for name in ("delegate_graph_weight_combined", "weight_0.weight", "SubGraph_test.weight"):
                assert packed.extractfile(f"Model/{phase}/weight/{name}").read() == name.encode()
        assert packed.getmember("Model/bbit").mode == 0o755
        assert packed.getmember("Model/run_short.sh").mode == 0o755
        assert packed.getmember("Model/run_with_debug.sh").mode == 0o755


@pytest.mark.parametrize("missing", ["weight_0.weight", "SubGraph_test.weight"])
def test_rejects_incomplete_mobile_weights(tmp_path, monkeypatch, missing):
    root = package_fixture(tmp_path)
    (root / "prefill/weight" / missing).unlink()
    with pytest.raises(FileNotFoundError, match="Missing mobile OMC weights"):
        invoke(root, tmp_path / "model.tar", monkeypatch)
