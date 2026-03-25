"""
merge_all_seeds.py
Merges per-seed eval_results_<seed>.json files (from run_one_seed.sh)
together with the original 5-seed eval_results.json into
results/eval_results_all37.json.

Usage: python merge_all_seeds.py
"""
import json, os, glob

RESULTS_DIR = '/home/shalevle/venvs/Code_Files_and_Data_results/recSys/results'
ORIGINAL    = os.path.join(RESULTS_DIR, 'eval_results.json')
OUT_FILE    = os.path.join(RESULTS_DIR, 'eval_results_all37.json')

# Start from the original 5-seed file
with open(ORIGINAL) as f:
    merged = json.load(f)

def deep_merge(base, update):
    """Recursively merge update into base (in-place)."""
    for k, v in update.items():
        if k in base and isinstance(base[k], dict) and isinstance(v, dict):
            deep_merge(base[k], v)
        else:
            base[k] = v

# Find all per-seed files (eval_results_<seed>.json, excluding the main file and all37)
pattern = os.path.join(RESULTS_DIR, 'eval_results_*.json')
files = sorted(glob.glob(pattern))
files = [f for f in files if 'all37' not in f]

print(f"Found {len(files)} per-seed files to merge:")
for f in files:
    print(f"  {os.path.basename(f)}")
    with open(f) as fh:
        data = json.load(fh)
    deep_merge(merged, data)

with open(OUT_FILE, 'w') as f:
    json.dump(merged, f, indent=2)

# Count total seeds
total_seeds = set()
for train_sce in merged:
    for test_sce in merged[train_sce]:
        for model in merged[train_sce][test_sce]:
            for seed in merged[train_sce][test_sce][model]:
                total_seeds.add(seed)

print(f"\nMerged into: {OUT_FILE}")
print(f"Total unique seeds present: {len(total_seeds)}")
print(f"Seeds: {sorted(total_seeds, key=int)}")
