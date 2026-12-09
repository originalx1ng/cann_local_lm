"""Prepare text-only Qwen3.5 runtime configuration from exported artifacts.

Run after copying the compiled prefill/decode graphs and their weight directories
into --runtime. Signed bbit and engine libraries are supplied separately.
"""
import argparse
import json
import shlex
import shutil
from pathlib import Path

def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    from transformers import AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--device-root", required=True)
    args = parser.parse_args()
    root = args.runtime
    shutil.copyfile(Path(__file__).resolve().parents[1] / "profiling/run_with_debug.sh", root / "run_with_debug.sh")
    device = args.device_root.rstrip("/")
    tokenizer = AutoTokenizer.from_pretrained(args.hf, local_files_only=True)
    meta = json.loads((root / "model.json").read_text(encoding="utf-8"))
    host = json.loads((root / "host_weights_info.json").read_text(encoding="utf-8"))
    entries = [(name, item) for name, items in host.items() for item in items
               if item["name"].endswith("embed_tokens.weight")]
    if len(entries) != 1:
        raise ValueError("Expected one exported embedding table")
    embedding, entry = entries[0]
    if entry["dtype"] != "float16" or entry["offset"] != 0:
        raise ValueError("Runtime requires a standalone FP16 embedding table")
    if (root / embedding).stat().st_size != entry["size"]:
        raise ValueError("Embedding file size differs from metadata")
    meta["model_config"]["max_io_tokens"] = meta["model_config"]["kv_cache_max_len"]
    meta["embedding_config"].update(
        embedding_weights=f"{device}/{embedding}", embedding_type="fp16",
        embedding_scale_type="none", token_identity_type="fp16",
        token_identity_scale_type="fp16")
    meta["tokenizer_config"]["tokenizer_file"] = f"{device}/tokenizer.json"
    write_json(root / "runtime_model.json", meta)

    def chat(content):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False,
            add_generation_prompt=True, enable_thinking=False)

    # A complete 64-token block isolates graph execution from partial-block
    # recurrent-state handling; the short case exercises that separately.
    request = ("Please introduce yourself in one short English sentence. "
               "Describe what you can help with. Keep your answer clear, friendly, "
               "and factual. Do not add a list, a heading, or a follow-up question. "
               "Please avoid unnecessary detail and use simple language. Thanks.")
    full_prompt = None
    for length in range(len(request), 30, -1):
        candidate = chat(request[:length])
        if len(tokenizer.encode(candidate, add_special_tokens=False)) == 64:
            full_prompt = candidate
            break
    if full_prompt is None:
        raise ValueError("Could not construct a 64-token smoke prompt")
    prompts = {"full64": full_prompt, "short": chat("请用一句话介绍你自己。"),
               "multi": chat(request + "\n" + request)}
    if not 64 < len(tokenizer.encode(prompts["multi"], add_special_tokens=False)) < 128:
        raise ValueError("Multi-block case must cover one full and one partial block")
    cases = {}
    for name, prompt in prompts.items():
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        cases[name] = {"prompt": prompt, "input_ids": ids, "input_tokens": len(ids)}
        testcase = {
            "tokenizer_type": "Qwen", "tokenizer_path": f"{device}/tokenizer.json",
            "model_path_prefill": f"{device}/prefill/prefill.omc",
            "model_path_decode": f"{device}/decode/decode.omc",
            "model_meta_config": f"{device}/runtime_model.json",
            "model_weight_dir_prefill": f"{device}/prefill/weight",
            "model_weight_dir_decode": f"{device}/decode/weight",
            "sentences": [{"prompt": prompt, "maxGenTokens": 16, "topK": 1,
                           "topP": 1.0, "temperature": 1.0, "seed": 99,
                           "repetitionPenalty": 1.0, "stopSeq": ["<|im_end|>"]}],
        }
        write_json(root / f"testcase_{name}.json", testcase)
        script = (f"#!/bin/sh\ncd {shlex.quote(device)} || exit 1\n"
                  f"export CANN_LM_DEBUG_OUTPUT_DIR={shlex.quote(device + '/debug_' + name)}\n"
                  f'sh ./run_with_debug.sh "$@" -- ./bbit --config testcase_{name}.json > run_{name}.log 2>&1\n'
                  "rc=$?\n"
                  f"printf '%s\\n' \"$rc\" > run_{name}.exit\n"
                  "exit \"$rc\"\n")
        (root / f"run_{name}.sh").write_text(script, encoding="utf-8", newline="\n")
    write_json(root / "cases.json", cases)
    print(json.dumps({name: case["input_tokens"] for name, case in cases.items()}))


if __name__ == "__main__":
    main()
