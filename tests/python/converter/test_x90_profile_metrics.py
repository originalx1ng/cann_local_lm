"""Request-level timing must not silently include loading or accept failed requests."""
import csv
import importlib.util
import json
from pathlib import Path
import sys

import pytest

PROFILE = Path(__file__).resolve().parents[3] / 'examples/x90_models/profiling'
sys.path.insert(0, str(PROFILE))
spec = importlib.util.spec_from_file_location('x90_profile_capture', PROFILE / 'capture.py')
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)
sys.path.remove(str(PROFILE))


def fixture(out, **override):
    row = dict(case='short_single', repeat=0, status=0, ttft_us=2000, visible_tokens=4,
               start_us=100000, end_us=110000, request_us=10000, prepare_start_us=90000, finish_reason=1)
    row.update(override)
    with (out / 'memory-metrics.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    (out / 'build.json').write_text(json.dumps(dict(model='gemma', engine_compile_link_s=3.5, build_kind='clean')), encoding='utf-8')


def test_separates_build_context_and_request_times(tmp_path):
    fixture(tmp_path)
    summary = capture.summarize(tmp_path, 1)
    row = summary['requests'][0]
    assert row['ttft_ms'] == 2
    assert row['e2e_ms'] == 10
    assert row['with_context_prepare_ms'] == 20
    assert 'Engine compile+link: 3.500 s' in (tmp_path / 'summary.txt').read_text()


@pytest.mark.parametrize('override', [dict(ttft_us=-1), dict(status=1), dict(visible_tokens=0),
                                     dict(end_us=109999), dict(ttft_us=10001)])
def test_rejects_failed_or_invalid_timing(tmp_path, override):
    fixture(tmp_path, **override)
    with pytest.raises(RuntimeError):
        capture.summarize(tmp_path, 1)


def test_rejects_incomplete_suite(tmp_path):
    fixture(tmp_path)
    with pytest.raises(RuntimeError, match='Expected 16 requests'):
        capture.summarize(tmp_path, 16)


def test_restores_screen_timeout_on_failure(monkeypatch):
    calls = []
    monkeypatch.setattr(capture.device, 'shell', calls.append)
    with pytest.raises(RuntimeError, match='test failure'):
        with capture.keep_awake():
            raise RuntimeError('test failure')
    assert calls == ['power-shell timeout -o 2100000', 'power-shell timeout -r']
