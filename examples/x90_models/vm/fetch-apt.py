"""Stage only the Ubuntu packages requested by the isolated build guest."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, unquote
import hashlib
import lzma
import re
import shlex
import subprocess

here = Path(__file__).resolve().parent
work = here / "local"
repo = here.parent / "tools" / "local" / "build-assets" / "apt-repo"
needed = {}
for line in (work / "output/apt-download-plan.txt").read_text("utf-8").splitlines():
    if not line.startswith("'file:"):
        continue
    uri, _, size, _ = shlex.split(line)
    prefix = "file:/mnt/hgfs/assets/apt-repo/"
    assert uri.startswith(prefix)
    name = unquote(uri[len(prefix):])
    assert re.fullmatch(r"pool/(main|universe)/[a-z0-9+./_~:-]+\.deb", name)
    assert ".." not in name.split("/")
    needed[name] = int(size)

digests = {}
for index in repo.glob("dists/*/*/binary-amd64/Packages.xz"):
    with lzma.open(index, "rt", encoding="utf-8") as stream:
        filename = ""
        for line in stream:
            if line.startswith("Filename: "):
                filename = line[10:].strip()
            elif filename in needed and line.startswith("SHA256: "):
                digests[filename] = line[8:].strip()
            elif line == "\n":
                filename = ""
assert needed and needed.keys() == digests.keys(), set(needed) - set(digests)

def fetch(name):
    dest = repo / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        with dest.open("rb") as opened:
            if hashlib.file_digest(opened, "sha256").hexdigest() == digests[name]:
                return
    temp = dest.with_name(dest.name + ".partial")
    if temp.exists():
        with temp.open("rb") as opened:
            complete = hashlib.file_digest(opened, "sha256").hexdigest() == digests[name]
        if complete:
            temp.replace(dest)
            return
    for base in ["https://repo.huaweicloud.com/ubuntu/", "https://mirrors.aliyun.com/ubuntu/"]:
        uri = base + quote(name, safe="/~._-+")
        result = subprocess.run(["curl.exe", "-fsSL", "--retry", "1", "--connect-timeout", "10",
                                 "--max-time", "240", "-o", str(temp), uri])
        if result.returncode == 0 and temp.stat().st_size == needed[name]:
            with temp.open("rb") as opened:
                complete = hashlib.file_digest(opened, "sha256").hexdigest() == digests[name]
            if complete:
                temp.replace(dest)
                return
    raise RuntimeError("Could not verify " + name)

print(f"{len(needed)} packages, {sum(needed.values()) / 1e6:.1f} MB", flush=True)
with ThreadPoolExecutor(max_workers=6) as pool:
    list(pool.map(fetch, sorted(needed)))
(repo / ".pool-ready").write_text(f"{len(needed)} packages verified\n")
print("Offline apt pool verified.", flush=True)
