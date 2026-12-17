"""Verify an extracted AIPC benchmark handoff and its fixed dataset."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


DATASET_SHA = "fe8f84cf895d5ba1b3efe981e73c1a496d13a75351164ce170b3a7c5f41c1b7d"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(root):
    expected = {}
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path in expected:
            raise ValueError(f"Invalid or duplicate manifest entry: {relative}")
        expected[path] = digest
    if not expected:
        raise ValueError("The package manifest is empty")
    for path, digest in expected.items():
        if not path.is_file() or checksum(path) != digest:
            raise ValueError(f"Missing or changed file: {path.relative_to(root)}")
    dataset = root / "复跑材料/modelbenchmark/dataset/testset.jsonl"
    if checksum(dataset) != DATASET_SHA:
        raise ValueError("The pinned benchmark dataset differs")
    with dataset.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if len({row["id"] for row in rows}) != 240 or Counter(row["tokens"] for row in rows) != {
        1024: 80, 4096: 80, 32768: 80,
    }:
        raise ValueError("The dataset does not contain the expected 240 unique cases")
    print(f"已校验 {len(expected)} 个文件，固定数据集 240 条（每档 80 条）。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Extracted ZIP root")
    verify(parser.parse_args().folder.resolve())
