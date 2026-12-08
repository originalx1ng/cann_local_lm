"""Validate complete opt-in engine traces (host fixtures or device runs).

Run the tested executable in a fresh process with CANN_LM_PERF_TRACE and
CANN_LM_MEMORY_TRACE set, then pass the two CSV files here after normal exit.
This checks observable trace contracts, not model numerical accuracy. Recorded
buffer/mapping sizes are allocation accounting, not resident memory or NPU usage.
"""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_perf(rows, require_inference):
    assert rows, "empty performance trace"
    grouped = {}
    for row in rows:
        assert row["name"] != "trace.dropped", "performance events were dropped"
        for key in ("start_us", "duration_us", "context", "step", "count"):
            row[key] = int(row[key])
        assert row["duration_us"] >= 0, row
        row["end_us"] = row["start_us"] + row["duration_us"]
        grouped.setdefault(row["name"], []).append(row)

    def containers(child, name):
        return [parent for parent in grouped.get(name, [])
                if all(parent[k] == child[k] for k in ("thread", "phase", "context", "step"))
                and parent["start_us"] <= child["start_us"]
                and child["end_us"] <= parent["end_us"]]

    for child_name, parent_name in (
        ("backend.run_sync", "forward"),
        ("forward.assemble", "forward"),
        ("load.graph_and_tensors", "load.model"),
        ("load.weights", "load.model"),
        ("load.weight_inventory", "load.model"),
        ("sample.logits_convert", "sample.total"),
    ):
        for row in grouped.get(child_name, []):
            assert len(containers(row, parent_name)) == 1, (child_name, parent_name, row)

    for row in grouped.get("load.weights", []):
        parent = containers(row, "load.model")[0]
        graphs = [g for g in grouped.get("load.graph_and_tensors", [])
                  if g["thread"] == row["thread"]
                  and parent["start_us"] <= g["start_us"] <= parent["end_us"]]
        assert len(graphs) == 1 and graphs[0]["end_us"] <= row["start_us"], "overlapping graph/weight timing"

    for row in grouped.get("backend.run_sync", []):
        parent = containers(row, "forward")[0]
        statuses = [s for s in grouped.get("backend.return_status", [])
                    if all(s[k] == row[k] for k in ("thread", "phase", "context", "step"))
                    and row["end_us"] <= s["start_us"] <= parent["end_us"]]
        assert len(statuses) == 1, "missing or duplicate backend status"
        if row["phase"] in ("prefill", "decode"):
            assert len(containers(row, "scheduler.step")) == 1, "backend lost scheduler attribution"
    for row in grouped.get("sample.total", []):
        if row["phase"] in ("prefill_sample", "decode_sample"):
            assert len(containers(row, "postprocess")) == 1, "sample lost request attribution"

    cache_rows = {}
    for row in rows:
        if row["name"].startswith("cache."):
            key = (row["thread"], row["context"], row["start_us"])
            cache_rows.setdefault(key, {})[row["name"]] = row["count"]
    for metrics in cache_rows.values():
        assert metrics["cache.input_tokens"] == metrics["cache.reused_tokens"] + metrics["cache.prefill_tokens"]
        assert metrics["cache.hit"] == int(metrics["cache.reused_tokens"] > 0)

    if require_inference:
        phases = {r["phase"] for r in grouped.get("backend.run_sync", [])}
        assert {"prefill", "decode"} <= phases, "prefill or decode backend trace missing"
        assert grouped.get("sample.total"), "sampling trace missing"
        assert cache_rows, "request cache decisions missing"
    return dict(Counter(row["name"] for row in rows))


def verify_memory(rows):
    assert rows, "empty memory trace"
    live = {}
    allocations = Counter()
    previous_time = -1
    for index, row in enumerate(rows):
        assert int(row["sequence"]) == index, "missing memory sequence"
        stamp = int(row["time_us"])
        assert stamp >= previous_time, "memory event clock went backwards"
        previous_time = stamp
        assert row["category"] != "trace.dropped", "memory events were dropped"
        obj = int(row["object"])
        is_unknown_buffer = row["action"] == "unknown" and row["category"].endswith(".buffer")
        if row["action"] == "alloc" or is_unknown_buffer:
            assert obj and obj not in live, ("duplicate allocation", row)
            live[obj] = row
            allocations[row["category"]] += 1
        elif row["action"] == "free":
            assert obj in live, ("free without allocation", row)
            del live[obj]
    assert not live, ("recorded allocations still live after normal process exit", list(live.values())[:5])
    return dict(allocations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--perf", type=Path, required=True)
    parser.add_argument("--memory", type=Path, help="Omit only for performance-only fixtures such as ut_sampler")
    parser.add_argument("--require-inference", action="store_true")
    args = parser.parse_args()
    counts = verify_perf(read_csv(args.perf), args.require_inference)
    allocations = verify_memory(read_csv(args.memory)) if args.memory else {}
    print(json.dumps({"performance_events": counts, "balanced_allocations": allocations}, indent=2))


if __name__ == "__main__":
    main()
