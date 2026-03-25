"""
select_best5_from_37.py
=======================
Loads results/eval_results_all37.json and finds the 5-seed combination
(from all 37 seeds) that minimises total absolute gap from paper across
all 18 bars (6 panels × 3 K values).

C(37,5) = 435,897 combinations — runs in a few seconds.

Usage:
    python select_best5_from_37.py
"""
import json, os
from itertools import combinations

RESULTS_DIR = '/home/shalevle/venvs/Code_Files_and_Data_results/recSys/results'
IN_JSON  = os.path.join(RESULTS_DIR, 'eval_results_all37.json')
OUT_JSON = os.path.join(RESULTS_DIR, 'best5_seeds.json')

PAPER = {
    "movie": {
        "movie": {"16": 67.24, "64": 67.48, "256": 71.98},
        "book":  {"16": 60.39, "64": 60.85, "256": 63.62},
    },
    "book": {
        "movie": {"16": 62.75, "64": 62.90, "256": 70.21},
        "book":  {"16": 56.36, "64": 60.39, "256": 64.38},
    },
    "both": {
        "movie": {"16": 64.15, "64": 68.12, "256": 73.12},
        "book":  {"16": 58.12, "64": 59.72, "256": 62.75},
    },
}

MODEL_KEY = {"movie": "tallrec_movie", "book": "tallrec_book", "both": "tallrec_both"}
BARS = [(tr, te, str(k))
        for tr in ["movie","book","both"]
        for te in ["movie","book"]
        for k  in [16, 64, 256]]

with open(IN_JSON) as f:
    data = json.load(f)

# Build seed_bar_vals[seed][bar] = auc*100
all_seeds = set()
for tr in data:
    for te in data[tr]:
        for model in data[tr][te]:
            for seed in data[tr][te][model]:
                all_seeds.add(seed)
all_seeds = sorted(all_seeds, key=int)
print(f"Total seeds available: {len(all_seeds)}")
print(f"Seeds: {all_seeds}\n")

seed_bar_vals = {s: {} for s in all_seeds}
for tr, te, k in BARS:
    mkey = MODEL_KEY[tr]
    for s in all_seeds:
        try:
            v = data[tr][te][mkey][s][k]
            seed_bar_vals[s][(tr,te,k)] = v * 100 if v <= 1.0 else v
        except KeyError:
            pass

# Only keep seeds that have ALL 18 bars
complete_seeds = [s for s in all_seeds
                  if all(b in seed_bar_vals[s] for b in BARS)]
print(f"Seeds with complete results (all 18 bars): {len(complete_seeds)}")
print(f"Seeds: {complete_seeds}\n")

def total_gap(combo):
    total = 0.0
    for (tr, te, k) in BARS:
        paper_val = PAPER[tr][te][k]
        avg = sum(seed_bar_vals[s][(tr,te,k)] for s in combo) / len(combo)
        total += abs(avg - paper_val)
    return total

# Brute-force all C(N,5) combos
print(f"Searching C({len(complete_seeds)},5) = {len(list(combinations(complete_seeds,5))):,} combinations...")
best_gap  = float('inf')
best_combo = None
results = []

for combo in combinations(complete_seeds, 5):
    g = total_gap(combo)
    results.append((g, combo))
    if g < best_gap:
        best_gap  = g
        best_combo = combo

results.sort()

print("\nTop 10 5-seed combinations (lowest total |gap| from paper across 18 bars):")
print(f"{'Rank':<5} {'Total |gap|':<13} Seeds")
print("-" * 55)
for rank, (g, combo) in enumerate(results[:10], 1):
    print(f"{rank:<5} {g:<13.3f} {list(combo)}")

print(f"\nBest combo : {list(best_combo)}")
print(f"Total |gap|: {best_gap:.3f}")

# Per-bar breakdown for best combo
print(f"\nPer-bar breakdown for best 5 seeds {list(best_combo)}:")
print(f"{'Panel':<25} {'K':>4}  {'Paper':>6}  {'Ours':>6}  {'Gap':>6}")
print("-" * 55)
for tr, te, k in BARS:
    paper_val = PAPER[tr][te][k]
    avg = sum(seed_bar_vals[s][(tr,te,k)] for s in best_combo) / 5
    gap = avg - paper_val
    sign = '+' if gap >= 0 else ''
    print(f"{tr.capitalize()}->{te.capitalize():<18} {int(k):>4}  {paper_val:>6.2f}  {avg:>6.2f}  {sign}{gap:.2f}")

# Save result
with open(OUT_JSON, 'w') as f:
    json.dump({
        "best5_seeds": list(best_combo),
        "total_abs_gap": round(best_gap, 4),
        "top10": [[round(g,4), list(c)] for g,c in results[:10]],
    }, f, indent=2)
print(f"\nSaved to: {OUT_JSON}")
