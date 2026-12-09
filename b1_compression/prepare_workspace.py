#!/usr/bin/env python3
"""Copy a verified frozen snapshot into a new reproduction workspace.

This only copies archived source/data and evaluation inputs. It does not fetch
assets, load checkpoints, train, or run inference. Python standard library only.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import sys

sys.dont_write_bytecode = True
from verify_bundle import verify_bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path,
                        help="A new, nonexistent directory outside the archived bundle")
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Refusing to overwrite an existing path: {output}")
    if output.is_relative_to(bundle):
        parser.error("The reproduction workspace must be outside the archived bundle.")
    report = verify_bundle(bundle)
    if not report["ok"]:
        print(f"Bundle verification failed; nothing copied: {report['error']}", file=sys.stderr)
        return 1
    # copytree without dirs_exist_ok ensures a concurrent/existing output is
    # never silently merged or overwritten. Parent directories may be created.
    shutil.copytree(bundle / "source_snapshot", output)
    for source, target in [("data", "e3/data"),
                           ("results/b1/validation", "baseline_tuning_runs/b1_validation"),
                           ("results/early_exit/validation200", "latent_exit_runs/validation200")]:
        shutil.copytree(bundle / source, output / target)
    print(f"Prepared new workspace: {output}")
    print("Copied frozen source, fixed train/validation data, B1 validation archive, and early-exit validation archive.")
    print("External files still required before GPU reproduction:")
    print("  assets/gpt2/ model and tokenizer assets, matching assets/manifest.json (see REPRODUCE.md).")
    print("  e3_runs/shared_init.pt, matching the archived training contract.")
    print("  B1 and two-step final checkpoints if reproducing archived evaluations (see checkpoints/manifest.json in the bundle).")
    print("No model weights were copied; no training or inference was started.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
