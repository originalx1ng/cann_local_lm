"""Archive a prepared runtime with executable modes preserved for HiShell."""
import argparse
import json
import tarfile
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--name", required=True, help="Directory name under HiShell Documents")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in (".", ".."):
        raise ValueError("--name must be a directory basename")
    files = ["bbit", "libcann_lm_engine.so", "libc++_shared.so", "tokenizer.json", "run_with_debug.sh",
             "runtime_model.json", "host_weights_0.bin", "host_weights_info.json", "cases.json"]
    cases = json.loads((args.runtime / "cases.json").read_text(encoding="utf-8"))
    for case in cases:
        if not case or not all(c.isascii() and (c.isalnum() or c == "_") for c in case):
            raise ValueError("Case names must contain only ASCII letters, digits or underscores")
        files.extend([f"testcase_{case}.json", f"run_{case}.sh"])
    for phase in ("prefill", "decode"):
        files.extend([f"{phase}/{phase}.omc", f"{phase}/weight/meta.json"])
        # Mobile OMC also loads its compiled weight archive and subgraph
        # constants. GE's FileConstant meta.json does not enumerate these.
        mobile_weights = sorted((args.runtime / phase / "weight").glob("*.weight"))
        if (not any(path.name.startswith("SubGraph_") for path in mobile_weights)
                or not (args.runtime / phase / "weight/weight_0.weight").is_file()):
            raise FileNotFoundError(f"Missing mobile OMC weights in {phase}/weight")
        files.extend(path.relative_to(args.runtime).as_posix() for path in mobile_weights)
        meta = json.loads((args.runtime / phase / "weight/meta.json").read_text())
        for relative in sorted(set(meta["hash_to_weight_file"].values())):
            path = Path(relative)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError("Weight index contains a path outside the model")
            files.append(f"{phase}/{path.as_posix()}")
    for file in files:
        if not (args.runtime / file).is_file():
            raise FileNotFoundError(args.runtime / file)
    args.archive.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(args.archive, "w") as archive:
        for file in files:
            source = args.runtime / file
            info = archive.gettarinfo(str(source), arcname=f"{args.name}/{file}")
            info.mode = 0o755 if file == "bbit" or file.endswith((".so", ".sh")) else 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            with source.open("rb") as stream:
                archive.addfile(info, stream)
    print(f"{args.archive}: {args.archive.stat().st_size} bytes, {len(files)} files")


if __name__ == "__main__":
    main()
