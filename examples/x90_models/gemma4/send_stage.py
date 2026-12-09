"""Deploy one completed OMC stage to the specified MateBook and verify every byte."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import shutil

p = argparse.ArgumentParser()
p.add_argument("stage", choices=("prefill", "decode"))
p.add_argument("--target", required=True, help="HDC device ID")
p.add_argument("--hdc", default=shutil.which("hdc") or "hdc")
p.add_argument("--device-root", default="/storage/media/100/local/files/Docs/Documents/Gemma4-CANN-X90")
args = p.parse_args()
stage = args.stage
device = args.target
base = Path(__file__).resolve().parent
root = base / "output" / "compiled" / stage
remote = args.device_root.rstrip("/") + "/e2e"
hdc = [args.hdc, "-t", device]
q = shlex.quote


def run(args, cwd=None):
    result = subprocess.run(hdc + args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    output = result.stdout.decode("utf8", errors="replace").strip()
    if result.returncode or "[Fail]" in output:
        raise RuntimeError(f"HDC failed: {output}")
    return output


def verify(path, expected):
    result = run(["shell", f"stat -c %s {q(path)} && sha256sum {q(path)}"])
    lines = result.splitlines()
    if len(lines) != 2 or lines[0].strip() != str(expected["size"]) or lines[1].split()[0] != expected["sha256"]:
        raise RuntimeError(f"Device verification failed for {path}: {result}")


def manifest_file(name):
    return base / "output" / f"device-{name}-sha256.json"


prior = {}
if stage == "decode" and manifest_file("prefill").is_file():
    old = json.loads(manifest_file("prefill").read_text())
    assert old["device"] == device and old["root"] == remote
    prior = {(e["sha256"], e["size"]): f"{remote}/prefill/{e['name']}" for e in old["files"]}

omc = root / f"{stage}.omc"
assert omc.is_file() and omc.stat().st_size
weights = sorted(f for f in (root / "weight").rglob("*") if f.is_file() and not f.name.startswith(".") and not f.name.endswith((".tmp", ".part", "~")))
assert weights
files = [omc, *weights]
entries = []
for local in files:
    relative = local.relative_to(root).as_posix()
    if not re.fullmatch(r"[a-zA-Z0-9_.\-/]+", relative):
        raise ValueError(relative)
    destination = f"{remote}/{stage}/{relative}"
    directory = destination.rsplit("/", 1)[0]
    print(f"{stage}: hashing {relative} ({local.stat().st_size} bytes)", flush=True)
    with local.open("rb") as stream:
        entry = {"name": relative, "size": local.stat().st_size, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}
    run(["shell", f"mkdir -p {q(directory)} && test -d {q(directory)} && echo ready"])
    previous = prior.get((entry["sha256"], entry["size"]))
    if previous is None:
        print(f"{stage}: sending {relative}", flush=True)
        output = run(["file", "send", local.name, directory + "/"], cwd=local.parent)
        print(output[-240:], flush=True)
    else:
        print(f"{stage}: copying verified matching prefill file for {relative}", flush=True)
        result = run(["shell", f"cp {q(previous)} {q(destination)} && echo copied"])
        if "copied" not in result:
            raise RuntimeError(result)
    verify(destination, entry)
    entries.append(entry)
    print(f"{stage}: verified {relative} {entry['sha256']}", flush=True)
paths = run(["shell", f"find {q(remote+'/'+stage)} -type f"]).splitlines()
listed = sorted(path.strip().removeprefix(f"{remote}/{stage}/") for path in paths)
if listed != sorted(e["name"] for e in entries):
    raise RuntimeError(f"Unexpected device file inventory: {listed}")
target = manifest_file(stage)
target.write_text(json.dumps({"device": device, "root": remote, "files": entries}, indent=2) + "\n")
print(f"{stage}: verified {len(entries)} files {sum(e['size'] for e in entries)} bytes", flush=True)
