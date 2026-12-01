"""Compare bbit's synchronous greedy run and tensor dumps with CPU reference.

The comparison deliberately requires successful generation as well as finite
logits and token agreement; bbit's ABI-only exit status is insufficient.
"""
import argparse
import json
import math
import re
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device-results", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--cpu-logits", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=248320)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    reports = {}
    for name, case in reference["cases"].items():
        root = args.device_results
        log = (root / f"run_{name}.log").read_text(encoding="utf-8")
        dumps = root / f"dumps_{name}"
        vectors = {"prefill": {}, "decode": {}}
        for path in dumps.glob("*_out_*.bin"):
            if path.stat().st_size != args.vocab_size * 2:
                continue
            match = re.fullmatch(r"(prefill|decode)_out_(\d+)_.+\.bin", path.name)
            if not match:
                continue
            mode, step = match.group(1), int(match.group(2))
            if step in vectors[mode]:
                raise ValueError(f"Ambiguous logits at {mode} step {step}")
            vectors[mode][step] = path
        ids = np.fromfile(dumps / "prefill_tokenizer_ids.bin", dtype=np.int32).tolist()
        # Prefill runs in 64-token blocks; only the final block supplies the
        # first generated token. Subsequent vectors are decode steps 0..N-2.
        blocks = math.ceil(len(case["input_ids"]) / 64)
        first = blocks - 1
        paths = [vectors["prefill"][first]] + [
            vectors["decode"][step] for step in range(len(case["generated_ids"]) - 1)
        ]
        steps, generated, finite = [], [], True
        for step, path in enumerate(paths):
            got = np.fromfile(path, dtype=np.float16).astype(np.float32)
            expected = np.fromfile(args.cpu_logits / case["logits_fp32"][step], dtype=np.float32)
            if got.shape != expected.shape:
                raise ValueError(f"Logit shape differs: {path}")
            is_finite = bool(np.isfinite(got).all())
            finite &= is_finite
            token = int(got.argmax())
            generated.append(token)
            error = got - expected
            steps.append({"step": step, "finite": is_finite, "token": token,
                          "cpu_token": int(expected.argmax()),
                          "max_abs": float(np.max(np.abs(error))) if is_finite else None,
                          "rmse": float(np.sqrt(np.mean(error ** 2))) if is_finite else None,
                          "cosine": float(np.dot(got, expected) /
                                          (np.linalg.norm(got) * np.linalg.norm(expected))) if is_finite else None})
        # bbit prints failures only; successful check labels are not logged.
        sync_success = (bool(re.search(r'-> status 0\s', log))
                        and bool(re.search(r'bbit: sentence\[0\] generated: .+', log)))
        async_success = ("async submit -> status 0" in log
                         and "FAIL:" not in log and "bbit flow: 22/22 passed" in log)
        # The engine disables prompt-cache reuse for linear attention. The
        # second request must replay all blocks after clearing recurrent state.
        async_paths = [vectors["prefill"][2 * blocks - 1]] + [
            vectors["decode"][len(paths) - 1 + step] for step in range(len(paths) - 1)
        ]
        async_tokens, async_finite, repeat_max_abs = [], True, 0.0
        for sync_path, async_path in zip(paths, async_paths):
            sync = np.fromfile(sync_path, dtype=np.float16).astype(np.float32)
            repeated = np.fromfile(async_path, dtype=np.float16).astype(np.float32)
            async_tokens.append(int(repeated.argmax()))
            async_finite &= bool(np.isfinite(repeated).all())
            repeat_max_abs = max(repeat_max_abs, float(np.max(np.abs(sync - repeated))))
        async_matches = async_finite and async_tokens == generated
        tokenizer_match = ids == case["input_ids"]
        tokens_match = generated == case["generated_ids"]
        text_match = f"generated: {case['text']}\n" in log
        exit_code = int((root / f"run_{name}.exit").read_text())
        reports[name] = {"exit": exit_code, "sync_success": sync_success,
                         "async_success": async_success, "tokenizer_match": tokenizer_match,
                         "async_matches_sync": async_matches, "async_generated_ids": async_tokens,
                         "repeat_logits_max_abs": repeat_max_abs if async_finite else None,
                         "finite": finite, "generated_ids": generated,
                         "tokens_match": tokens_match, "text_match": text_match, "steps": steps,
                         "passed": exit_code == 0 and sync_success and async_success and tokenizer_match
                                   and finite and tokens_match and text_match and async_matches}
    result = {"cases": reports, "passed": all(case["passed"] for case in reports.values()),
              "note": "Logit errors after a token divergence also reflect different input histories."}
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, case in reports.items():
        print(name, "PASS" if case["passed"] else "FAIL", case["generated_ids"])
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
