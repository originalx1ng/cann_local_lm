"""Exercise launch behavior without a device, including compile/run mismatches."""
import os
from pathlib import Path
import shutil
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / "examples/x90_models/profiling/run_with_debug.sh"
pytestmark = pytest.mark.skipif(shutil.which("sh") is None, reason="requires POSIX sh")


def launch(tmp_path, flags=(), compiled=False, inherited=False):
    (tmp_path / "libcann_lm_engine.so").write_bytes(b"\x7fELF\0prefix\0CANN_LM_PERF_TRACE\0" if compiled else b"release")
    env = os.environ.copy()
    for key in ("CANN_LM_DEBUG", "CANN_LM_DEBUG_OUTPUT_DIR", "CANN_LM_DUMP_TENSORS"):
        env.pop(key, None)
    if inherited:
        env.update(CANN_LM_PERF_TRACE="stale", CANN_LM_MEMORY_TRACE="stale",
                   CANN_LM_DEBUG_DUMP_TENSORS="1", CANN_LM_MEMORY_QUERY_WEIGHTS="1")
    return subprocess.run(["sh", str(SCRIPT), *flags, "--", "sh", "-c",
                           'printf "%s|%s|%s|%s" "${CANN_LM_PERF_TRACE-unset}" '
                           '"${CANN_LM_MEMORY_TRACE-unset}" "${CANN_LM_DEBUG_DUMP_TENSORS-unset}" '
                           '"${CANN_LM_MEMORY_QUERY_WEIGHTS-unset}"; exit 7'],
                          cwd=tmp_path, env=env, capture_output=True, text=True)


def test_default_off_clears_inherited_debug_and_preserves_exit(tmp_path):
    result = launch(tmp_path, inherited=True)
    assert result.returncode == 7
    assert result.stdout == "unset|unset|unset|unset"
    assert not (tmp_path / "debug").exists()


def test_debug_rejects_release_library(tmp_path):
    result = launch(tmp_path, ("--debug",))
    assert result.returncode == 2
    assert "-DCANN_LM_DEBUG=ON" in result.stderr


def test_debug_sets_trace_paths_without_enabling_expensive_dumps(tmp_path):
    result = launch(tmp_path, ("--debug",), compiled=True)
    assert result.returncode == 7
    assert result.stdout == f"{tmp_path}/debug/events.csv|{tmp_path}/debug/memory.csv|unset|unset"


def test_explicit_off_overrides_debug_argument(tmp_path):
    result = launch(tmp_path, ("--debug", "--no-debug"), compiled=True)
    assert result.returncode == 7
    assert result.stdout == "unset|unset|unset|unset"
