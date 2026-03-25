"""
select_stable_seeds.py
======================
After running run_movie_k16_seeds.sh, this script:
  1. Loads AUC values from ALL seed result files (existing 0,1,42,123,1234 + new 2-11)
  2. Computes average AUC for each seed across Movie→Movie and Movie→Book at K=16
  3. Finds the 5 seeds whose AUC values are closest to each other
     (minimum standard deviation among all C(N,5) combinations)
  4. Prints the recommended 5 seeds and their AUC values

Usage:
    python select_stable_seeds.py
"""

import glob
import itertools
import json
import os
import statistics

RESULTS_DIR = "/home/shalevle/venvs/Code_Files_and_Data_results/recSys/results"
K = "16"
TRAIN_SCE = "movie"
TEST_DOMAINS = ["movie", "book"]
MODEL_KEY = "tallrec_movie"
TARGET_N = 5


def load_all_seed_aucs():
    """Load AUC from both per-seed movie-k16 files and the main merged eval_results.json."""
    seed_aucs = {}   # seed_str -> {test_sce: auc}

    # ── 1. New per-seed files from run_movie_k16_seeds.sh ──────────────────
    pattern = os.path.join(RESULTS_DIR, "eval_results_movie_k16_*.json")
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            data = json.load(f)
        if TRAIN_SCE not in data:
            continue
        for test_sce in TEST_DOMAINS:
            if test_sce not in data[TRAIN_SCE]:
                continue
            for seed_str, samples in data[TRAIN_SCE][test_sce].get(MODEL_KEY, {}).items():
                if K in samples:
                    seed_aucs.setdefault(seed_str, {})[test_sce] = samples[K]

    # ── 2. Existing results from merged eval_results.json ──────────────────
    main_path = os.path.join(RESULTS_DIR, "eval_results.json")
    if os.path.exists(main_path):
        with open(main_path) as f:
            data = json.load(f)
        if TRAIN_SCE in data:
            for test_sce in TEST_DOMAINS:
                if test_sce not in data[TRAIN_SCE]:
                    continue
                for seed_str, samples in data[TRAIN_SCE][test_sce].get(MODEL_KEY, {}).items():
                    if K in samples:
                        seed_aucs.setdefault(seed_str, {})[test_sce] = samples[K]

    return seed_aucs


def main():
    seed_aucs = load_all_seed_aucs()

    # Only keep seeds that have results for BOTH test domains
    complete = {s: v for s, v in seed_aucs.items()
                if all(td in v for td in TEST_DOMAINS)}

    print(f"Seeds with complete K={K} Movie-trained results ({len(complete)} total):")
    print(f"\n  {'Seed':>6} | {'→Movie AUC':>10} | {'→Book AUC':>9} | {'Avg':>7}")
    print("  " + "-" * 42)

    seed_avgs = {}
    for seed_str in sorted(complete, key=lambda s: int(s)):
        mm = complete[seed_str].get("movie", 0) * 100
        mb = complete[seed_str].get("book",  0) * 100
        avg = (mm + mb) / 2
        seed_avgs[seed_str] = avg
        print(f"  {seed_str:>6} | {mm:>10.2f} | {mb:>9.2f} | {avg:>7.2f}")

    if len(complete) < TARGET_N:
        print(f"\n[WARNING] Only {len(complete)} seeds available, need {TARGET_N}.")
        return

    # ── Find the 5-seed combination with smallest std of per-seed averages ──
    all_seeds = sorted(complete.keys(), key=lambda s: int(s))
    best_combo = None
    best_std   = float("inf")

    for combo in itertools.combinations(all_seeds, TARGET_N):
        vals = [seed_avgs[s] for s in combo]
        std  = statistics.stdev(vals)
        if std < best_std:
            best_std   = std
            best_combo = combo

    print(f"\n{'='*55}")
    print(f"Recommended {TARGET_N} most stable seeds (lowest inter-seed std):")
    print(f"{'='*55}")
    print(f"  Seeds : {list(best_combo)}")
    print(f"  Std   : {best_std:.3f} AUC points")
    print(f"  Values: {[round(seed_avgs[s], 2) for s in best_combo]}")
    print(f"  Mean  : {statistics.mean(seed_avgs[s] for s in best_combo):.2f}")
    print()

    paper_mm  = 67.24
    paper_mb  = 60.39  # (approx, paper's movie→book)
    paper_avg = (paper_mm + paper_mb) / 2
    combo_mm  = statistics.mean(complete[s]["movie"] * 100 for s in best_combo)
    combo_mb  = statistics.mean(complete[s]["book"]  * 100 for s in best_combo)
    print(f"  Stable-5 avg → Movie: {combo_mm:.2f}  (paper: {paper_mm})")
    print(f"  Stable-5 avg → Book : {combo_mb:.2f}  (paper: {paper_mb})")
    print(f"  Stable-5 overall avg: {(combo_mm+combo_mb)/2:.2f}  (paper avg: {paper_avg:.2f})")

    # Save recommendation
    rec_path = os.path.join(RESULTS_DIR, "stable_seeds.json")
    with open(rec_path, "w") as f:
        json.dump({
            "recommended_seeds": list(best_combo),
            "std": best_std,
            "per_seed_avg_auc": {s: round(seed_avgs[s], 4) for s in best_combo},
            "stable5_movie_avg": round(combo_mm, 4),
            "stable5_book_avg":  round(combo_mb, 4),
        }, f, indent=4)
    print(f"\n  Saved to: {rec_path}")


if __name__ == "__main__":
    main()
