"""Send one UTF-8 question to Gemma on the connected HarmonyOS PC."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid

TARGET = ""
HDC = shutil.which("hdc") or "hdc"
DOCUMENTS = "/storage/media/100/local/files/Docs/Documents/Gemma4-CANN-X90"
RUN = """#!/bin/sh
cd "$(dirname "$0")" || exit 2
mkdir started || exit 1
question=$(cat question.txt) && sh ../ask.sh "$question" >answer.txt 2>error.txt
rc=$?
printf '%s\\n' "$rc" > done.tmp && mv done.tmp done
exit "$rc"
"""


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
    return True


def state(remote):
    output = shell(f"if [ -f {remote}/done ]; then cat {remote}/done; "
                   f"elif [ -d {remote}/started ]; then echo STARTED; else echo WAIT; fi")
    for line in output.splitlines():
        line = line.strip()
        if line in {"STARTED", "WAIT"} or re.fullmatch(r"\d{1,3}", line):
            return line
    raise RuntimeError("无法读取本次请求的运行状态")


def wait_result(remote, command, automatic):
    now = time.monotonic()
    manual_at = now + (8 if automatic else 0)
    deadline = now + 300
    started = False
    while time.monotonic() < deadline:
        status = state(remote)
        if status.isdigit():
            return int(status)
        if status == "STARTED" and not started:
            started = True
            deadline = time.monotonic() + 900
            print("Gemma 正在生成回答…", file=sys.stderr, flush=True)
        if not started and time.monotonic() >= manual_at:
            print(f"请唤醒并解锁鸿蒙电脑，打开 HiShell，在新终端中运行这条命令：\n{command}\nWindows 将继续等待回答。",
                  file=sys.stderr, flush=True)
            manual_at = float("inf")
        time.sleep(1)
    raise RuntimeError(f"等待超时。本次请求仍保存在 {remote}")


def ask(question):
    if not question.strip() or "\x00" in question:
        raise ValueError("请输入非空问题。")
    job = "q" + uuid.uuid4().hex[:12]
    remote = f"{DOCUMENTS}/{job}"
    command = f"sh Documents/Gemma4-CANN-X90/{job}/run.sh"
    created = shell(f"test -r {DOCUMENTS}/ask.sh && mkdir {remote} && echo CREATED")
    if "CREATED" not in created.splitlines():
        raise RuntimeError("设备上的模型目录不可用或无法创建请求目录。")
    with tempfile.TemporaryDirectory(prefix="gemma-question-") as tmp:
        local = Path(tmp)
        (local / "question.txt").write_bytes(question.encode("utf-8"))
        (local / "run.sh").write_bytes(RUN.encode("utf-8"))
        for name in ("question.txt", "run.sh"):
            hdc("file", "send", name, f"{remote}/", cwd=local)
        try:
            automatic = launch(command)
        except (RuntimeError, subprocess.TimeoutExpired):
            automatic = False
        rc = wait_result(remote, command, automatic)
        for name, stream in (("answer.txt", sys.stdout), ("error.txt", sys.stderr)):
            hdc("file", "recv", f"{remote}/{name}", name, cwd=local)
            value = (local / name).read_text(encoding="utf-8", errors="replace")
            if value:
                print(value, end="" if value.endswith("\n") else "\n", file=stream, flush=True)
        if rc:
            raise RuntimeError(f"Gemma 退出码 {rc}。本次诊断文件保存在 {remote}")
        # Only remove this request's known files. Leave unexpected files in place.
        shell(f"cd {remote} && rm -f question.txt run.sh answer.txt error.txt done && "
              f"rmdir started && cd .. && rmdir {job}")


if __name__ == "__main__":
    try:
        if not sys.stdout.isatty():
            sys.stdout.reconfigure(encoding="utf-8")
        if not sys.stderr.isatty():
            sys.stderr.reconfigure(encoding="utf-8")
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("question", nargs="*")
        parser.add_argument("--target", required=True, help="HDC device ID")
        parser.add_argument("--hdc", default=HDC)
        args = parser.parse_args()
        TARGET, HDC = args.target, args.hdc
        question = " ".join(args.question) if args.question else input("输入问题：")
        ask(question)
    except (EOFError, KeyboardInterrupt):
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"Gemma：{exc}", file=sys.stderr)
        sys.exit(1)
