"""
merge_eval_results.py — Merge per-seed eval JSONs into one combined file.

Each seed job writes to eval_results_<seed>.json to avoid race conditions
when running parallel SLURM jobs.  This script combines them.

Structure of each JSON:
    {train_sce: {test_sce: {model_name: {seed: {sample: auc_float}}}}}

Usage:
    python merge_eval_results.py \
        --results_dir /path/to/results \
        --output      /path/to/results/eval_results.json
"""

import argparse
import glob
import json
import os


def deep_merge(base, update):
    """Recursively merge `update` dict into `base` dict (in-place)."""
    for key, value in update.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_dir", required=True,
                        help="Directory containing eval_results_<seed>.json files")
    parser.add_argument("--output", required=True,
                        help="Path to write the merged eval_results.json")
    args = parser.parse_args()

    pattern = os.path.join(args.results_dir, "eval_results_*.json")
    seed_files = sorted(glob.glob(pattern))

    if not seed_files:
        print(f"No seed result files found matching: {pattern}")
        return

    merged = {}
    for path in seed_files:
        print(f"Merging: {path}")
        with open(path) as f:
            data = json.load(f)
        deep_merge(merged, data)

    with open(args.output, "w") as f:
        json.dump(merged, f, indent=4)

    # Summary
    total_entries = 0
    for train_sce in merged:
        for test_sce in merged[train_sce]:
            for model_name in merged[train_sce][test_sce]:
                for seed in merged[train_sce][test_sce][model_name]:
                    total_entries += len(merged[train_sce][test_sce][model_name][seed])

    print(f"\nMerged {len(seed_files)} seed file(s) → {total_entries} AUC entries")
    print(f"Written to: {args.output}")


if __name__ == "__main__":
    main()
