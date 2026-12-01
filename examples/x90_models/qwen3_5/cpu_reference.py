"""Greedy CPU reference for the exact chat prompts used by the X90 smoke run."""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from cann_local_lm.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
from cann_local_lm.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM, load_qwen3_5_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--logits-dir", type=Path, help="Save each last-row logit vector as FP32")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    cfg = Qwen3_5TextConfig.from_pretrained(str(args.hf))
    model = Qwen3_5ForCausalLM(cfg).to(dtype=torch.float16)
    load_qwen3_5_weights(model, str(args.hf), dtype=torch.float16)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(args.hf, local_files_only=True)
    results = {"dtype": "float16", "torch": torch.__version__, "cases": {}}
    for name, case in json.loads(args.cases.read_text(encoding="utf-8")).items():
        start = time.perf_counter()
        ids = torch.tensor([case["input_ids"]], dtype=torch.long)
        logit_files = []
        hook = None
        if args.logits_dir:
            args.logits_dir.mkdir(parents=True, exist_ok=True)

            def save_logits(_module, _inputs, output):
                filename = f"{name}_logits_{len(logit_files):03d}.bin"
                output[0, -1].detach().float().cpu().numpy().tofile(args.logits_dir / filename)
                logit_files.append(filename)

            hook = model.lm_head.register_forward_hook(save_logits)
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=args.tokens, do_sample=False,
                                 eos_token_id=[248044, 248046])
        if hook is not None:
            hook.remove()
        generated = out[0, ids.shape[1]:].tolist()
        results["cases"][name] = {
            "input_ids": case["input_ids"], "generated_ids": generated,
            "text": tokenizer.decode(generated, skip_special_tokens=False),
            "elapsed_seconds": time.perf_counter() - start,
            "logits_fp32": logit_files,
        }
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(name, generated, flush=True)


if __name__ == "__main__":
    main()
