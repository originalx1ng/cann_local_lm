"""Diagnostic accounting must not invent residency or accept an unverified reset."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from memory_components import ledger, driver_data, clock_alignment, allocation_window_peak
from isolated import reset_check
from common import write_json
from test_cli import plan


def event(seq, action, category, obj, size):
    return dict(sequence=seq, time_us=100+seq, context=1, object=obj, bytes=size,
                action=action, category=category, detail='fixture')


def test_kv_lifetimes_and_address_reuse_are_not_added_together():
    data = ledger([event(0, 'alloc', 'kv.buffer', 1, 1024), event(1, 'free', 'tensor', 1, 0),
                   event(2, 'alloc', 'kv.buffer', 1, 2048), event(3, 'free', 'tensor', 1, 0),
                   event(4, 'unknown', 'backend.workspace', 2, -1)])
    assert data['category_peak_bytes']['kv.buffer'] == 2048
    assert data['live_at_exit'] == []
    assert len(data['unknown']) == 1
    assert data['timeline'][-1]['bytes'] == 0
    with pytest.raises(ValueError, match='Duplicate'):
        ledger([event(0, 'alloc', 'kv.buffer', 1, 1024), event(1, 'alloc', 'kv.buffer', 1, 1024)])


def test_unreadable_dma_and_pss_are_unknown_not_zero(tmp_path):
    (tmp_path/'dma_before.txt').write_text('Permission denied')
    (tmp_path/'dma_after.txt').write_text('Permission denied')
    (tmp_path/'driver-samples.raw').write_text('@@SAMPLE\t0\t10.0\t42\n@@PSS\nPermission denied\n@@DMA\t10.1\nPermission denied\n@@END\t10.2\n')
    result, rows = driver_data(tmp_path)
    assert not result['lifecycle_observable']
    assert all(value is None for value in result['peak_bytes'].values())
    assert rows[0]['process_pss_bytes'] is None


def test_isolated_memory_mode_is_explicit():
    with pytest.raises(ValueError, match='requires'):
        plan('--memory-components')
    assert plan('--memory-components', '--isolate-cases')['mode'] == 'memory_diagnostic'


def test_clock_domain_is_inferred_only_when_unambiguous():
    samples = [dict(uptime_s=100, read_end_s=101), dict(uptime_s=200, read_end_s=201)]
    assert clock_alignment(dict(monotonic_us=150_000_000, boottime_us=22_150_000_000), samples)['offset_to_monotonic_us'] == 0
    assert clock_alignment(dict(monotonic_us=50_000_000, boottime_us=150_000_000), samples)['offset_to_monotonic_us'] == -100_000_000
    with pytest.raises(ValueError, match='Cannot uniquely'):
        clock_alignment(dict(monotonic_us=150_000_000, boottime_us=170_000_000), samples)


def test_context_transition_peak_outside_request_is_excluded():
    rows = [dict(time_us=t, category='kv.buffer', bytes=n) for t, n in [(1, 100), (2, 50), (20, 0)]]
    assert allocation_window_peak(rows, 'kv.buffer', 3, 19) == 50
    assert allocation_window_peak(rows, 'kv.buffer', 0, 19) == 100
    assert allocation_window_peak(rows, 'kv.buffer', 21, 30) == 0
    assert allocation_window_peak(rows, 'missing', 3, 19) is None


@pytest.mark.parametrize('pid_present,observable,remaining,safe', [
    (False, True, [], True), (True, True, [], False), (False, False, [], False),
    (False, True, [{'bytes': 300_000_000, 'name': 'NULL'}], False),
    (False, True, [{'bytes': 1024, 'name': 'default_test:[fm]'}], True)])
def test_reset_requires_exit_and_driver_release(tmp_path, pid_present, observable, remaining, safe):
    class Device:
        def shell(self, command):
            return ('PID_PRESENT' if pid_present else 'PID_GONE') if 'test -d' in command else 'fixture'
    write_json(tmp_path/'capture.json', dict(exit_code=0))
    (tmp_path/'runner.pid').write_text('42')
    result = reset_check(tmp_path, Device(), dict(driver=dict(lifecycle_observable=observable,
        named_model_buffers_after=[], new_service_buffers_after=remaining)))
    assert result['safe_to_continue'] == safe
