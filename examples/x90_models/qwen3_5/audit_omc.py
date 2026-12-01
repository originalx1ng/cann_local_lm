"""Reject X90 OMCs with AICPU fallback tasks after atc --mode=1 inspection."""
import argparse
import collections
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dump_json", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, help="Validate hybrid state input names against exported model.json")
    args = parser.parse_args()
    model = json.loads(args.dump_json.read_text(encoding="utf-8"))
    if not isinstance(model.get("graph"), list) or not model["graph"]:
        raise ValueError("Expected a nonempty atc OMC JSON graph list")
    engines, types, cpu_nodes = collections.Counter(), collections.Counter(), []
    input_names = set()
    for graph in model["graph"]:
        for op in graph.get("op", []):
            if op["type"] == "Data":
                input_names.add(op["name"])
            attrs = {item["key"]: item.get("value") or {} for item in op.get("attr", [])}
            engine = attrs.get("_ge_attr_op_kernel_lib_name", {}).get("s", "")
            engines[engine] += 1
            types[op["type"]] += 1
            if "cpu" in engine.lower():
                cpu_nodes.append({"name": op["name"], "type": op["type"], "engine": engine})
    attrs = {item["key"]: item.get("value") or {} for item in model.get("attr", [])}
    missing_inputs = []
    if args.model_config:
        config = json.loads(args.model_config.read_text(encoding="utf-8"))["model_config"]
        layer_types = config.get("layer_types", [])
        if "linear_attention" in layer_types:
            required = set()
            for layer, kind in enumerate(layer_types):
                if kind == "linear_attention":
                    required.update((f"conv_state_in_layer_{layer}", f"rstate_in_layer_{layer}"))
                else:
                    required.update(f"past_key_values_{layer}_{kv}" for kv in (0, 1))
            missing_inputs = sorted(required - input_names)
    report = {"model": model.get("name"), "engines": dict(engines), "op_types": dict(types),
              "stream_count": attrs.get("stream_num", {}).get("i"),
              "event_count": attrs.get("event_num", {}).get("i"), "cpu_nodes": cpu_nodes,
              "input_names": sorted(input_names), "missing_runtime_inputs": missing_inputs,
              "passed": not cpu_nodes and not missing_inputs}
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"OMC audit: {len(cpu_nodes)} CPU tasks, {len(missing_inputs)} missing runtime inputs, streams={report['stream_count']}")
    if not report["passed"]:
        raise SystemExit("X90 model failed engine/task compatibility audit; see report")


if __name__ == "__main__":
    main()
