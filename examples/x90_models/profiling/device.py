"""HDC helpers used by the historical X90 profiler; launch only into a fresh HiShell."""
from pathlib import Path
import re
import shutil
import subprocess
import time

TARGET = ""
HDC = "hdc"


def hdc(*args, cwd=None):
    exe = HDC
    result = subprocess.run([exe, "-t", TARGET, *args], cwd=cwd,
                            capture_output=True, timeout=25)
    output = (result.stdout + result.stderr).decode("utf-8", errors="replace")
    if result.returncode or re.search(r"(?im)^\s*\[(?:Fail|Error)\]", output):
        raise RuntimeError(output.strip() or f"hdc 退出码 {result.returncode}")
    return output


def shell(command):
    return hdc("shell", command)


def unlocked():
    dump = shell('hidumper -s ScreenlockService -a "-all"')
    return all(re.findall(rf"(?m)^[ \t]*\*?[ \t]*{field}\s+(true|false)\b", dump) == ["false"]
               for field in ("screenLocked", "deviceLocked"))


def windows():
    dump = shell('hidumper -s WindowManagerService -a "-a"')
    def ids(name):
        return set(re.findall(rf"(?m)^{name}\s+\d+\s+\d+\s+(\d+)\s", dump))
    focus = re.findall(r"(?m)^Focus window: (\d+)\b", dump)
    if len(focus) != 1 or not re.search(r"(?m)^\S+\s+\d+\s+\d+\s+\d+\s", dump):
        raise RuntimeError("无法确认设备的前台窗口")
    return focus[0], ids(r"hishell\S*"), ids("SCBSystemMomentXPane")


def launch(command):
    if not unlocked():
        return False
    focus, old, screensaver = windows()
    if focus in screensaver:
        shell("power-shell wakeup")
        if not unlocked():
            return False
        if windows()[0] == focus:
            shell("uitest uiInput keyEvent 2047")
            time.sleep(.5)
        _, current, _ = windows()
        old |= current
    shell("aa start -a EntryAbility -b com.huawei.hmos.hishell")
    deadline = time.monotonic() + 9
    while time.monotonic() < deadline:
        focus, current, _ = windows()
        if focus in current - old:
            break
        time.sleep(.4)
    else:
        return False
    def ready():
        if not unlocked():
            return False
        active, current, _ = windows()
        return active == focus and active in current - old
    if not ready():
        return False
    shell(f"uitest uiInput text '{command}'")
    if not ready():
        return False
    shell("uitest uiInput keyEvent 2054")
    return focus
