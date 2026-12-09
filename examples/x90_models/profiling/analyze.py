"""Analyze a historical dialogue capture using its model's validated rules.

Derived CSV/JSON/figures are written into the given capture directory. The raw
CSV files are read only. Use a copy if the existing derived reports must stay frozen.
"""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--model", choices=("gemma", "qwen3.5"), required=True)
    parser.add_argument("--allow-irregular-sampling", action="store_true")
    parser.add_argument("--allow-failed-requests", action="store_true")
    parser.add_argument("--allow-slow-sampling", action="store_true")
    args = parser.parse_args()
    if args.model == "gemma" and (args.allow_failed_requests or args.allow_slow_sampling):
        parser.error("The historical Gemma analyzer requires a complete run at the requested mean sampling rate.")
    here = Path(__file__).resolve().parent
    model = here.parent / {"gemma": "gemma4", "qwen3.5": "qwen3_5"}[args.model]
    root = str(args.results.resolve(strict=True))

    def run(script, *options):
        subprocess.run([sys.executable, "-X", "utf8", str(script), root, *options], check=True)

    run(here / "export_memory.py")
    run(here / "analyze_driver_memory.py")
    options = []
    for flag in ("allow_irregular_sampling", "allow_failed_requests", "allow_slow_sampling"):
        if getattr(args, flag):
            options.append("--" + flag.replace("_", "-"))
    run(model / "plot_memory_composition.py", *options)
    run(model / "analyze_dialogue.py", *(["--allow-failed-requests"] if args.allow_failed_requests else []))
    run(model / "report.py")


if __name__ == "__main__":
    main()
