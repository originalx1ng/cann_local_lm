"""Only type profiling commands into a newly opened, still-focused HiShell."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace


SCRIPT = Path(__file__).resolve().parents[3] / 'examples/x90_models/profiling/device.py'
spec = importlib.util.spec_from_file_location('x90_profile_device', SCRIPT)
device = importlib.util.module_from_spec(spec)
spec.loader.exec_module(device)


def setup(monkeypatch, states, clock=None):
    commands = []
    windows = iter(states)
    monkeypatch.setattr(device, 'unlocked', lambda: True)
    monkeypatch.setattr(device, 'windows', lambda: next(windows))
    monkeypatch.setattr(device, 'shell', commands.append)
    monkeypatch.setattr(device, 'time', SimpleNamespace(monotonic=clock or (lambda: 0), sleep=lambda _: None))
    return commands


def test_returns_owned_window_after_successful_launch(monkeypatch):
    initial = ('1', {'1'}, set())
    opened = ('2', {'1', '2'}, set())
    commands = setup(monkeypatch, [initial, opened, opened, opened])
    assert device.launch('sh job/run_device.sh') == '2'
    assert commands[-2:] == ["uitest uiInput text 'sh job/run_device.sh'", 'uitest uiInput keyEvent 2054']


def test_never_types_into_an_existing_terminal(monkeypatch):
    initial = ('1', {'1'}, set())
    ticks = iter([0, 1, 10])
    commands = setup(monkeypatch, [initial, initial], lambda: next(ticks))
    assert device.launch('sh job/run_device.sh') is False
    assert commands == ['aa start -a EntryAbility -b com.huawei.hmos.hishell']


def test_does_not_press_enter_after_focus_changes(monkeypatch):
    initial = ('1', {'1'}, set())
    opened = ('2', {'1', '2'}, set())
    changed = ('other-app', {'1', '2'}, set())
    commands = setup(monkeypatch, [initial, opened, opened, changed])
    assert device.launch('sh job/run_device.sh') is False
    assert 'uitest uiInput keyEvent 2054' not in commands


def test_locked_screen_launches_nothing(monkeypatch):
    commands = setup(monkeypatch, [])
    monkeypatch.setattr(device, 'unlocked', lambda: False)
    assert device.launch('sh job/run_device.sh') is False
    assert commands == []
