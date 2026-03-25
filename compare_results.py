"""
compare_results.py — Compare TALLRec run results against paper-reported numbers.

Parses the evaluation output JSON from evaluate.py and prints a side-by-side
comparison table. Generates bar chart PNG files saved to the output directory.

Usage:
    python compare_results.py --results_json results/eval_results.json \
                              --output_dir results/ \
                              --csv_path tallrec_results.csv
"""

import argparse
import csv
import json
import os


def parse_args():
    parser = argparse.ArgumentParser(description="Compare TALLRec results against paper")
    parser.add_argument("--results_json", type=str, required=True,
                        help="Path to eval_results.json from evaluate.py")
    parser.add_argument("--output_dir", type=str, default="results/",
                        help="Directory to save comparison plots")
    parser.add_argument("--csv_path", type=str, default=None,
                        help="Path to tallrec_results.csv with paper-reported AUC values")
    return parser.parse_args()


def load_paper_results_from_csv(csv_path):
    """Load paper results from tallrec_results.csv.

    CSV columns: Scenario, Training Samples, TALLRec (Book), TALLRec (Movie), TALLRec (Both)
    - "TALLRec (Book)"  = trained on book,  tested on Scenario domain
    - "TALLRec (Movie)" = trained on movie, tested on Scenario domain

    Returns nested dict: {train_sce: {test_sce: {sample_str: auc_float}}}
    """
    # Maps (test_scenario_string, csv_column) -> (train_sce, test_sce)
    scenario_map = {
        ("Testing on Movie", "TALLRec (Movie)"): ("movie", "movie"),
        ("Testing on Movie", "TALLRec (Book)"):  ("book",  "movie"),
        ("Testing on Movie", "TALLRec (Both)"):  ("both",  "movie"),
        ("Testing on Book",  "TALLRec (Book)"):  ("book",  "book"),
        ("Testing on Book",  "TALLRec (Movie)"): ("movie", "book"),
        ("Testing on Book",  "TALLRec (Both)"):  ("both",  "book"),
    }

    results = {}
    with open(csv_path, newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            scenario = row["Scenario"].strip()
            sample = str(int(row["Training Samples"].strip()))
            for col in ["TALLRec (Book)", "TALLRec (Movie)", "TALLRec (Both)"]:
                key = (scenario, col)
                if key not in scenario_map or col not in row:
                    continue
                train_sce, test_sce = scenario_map[key]
                auc = float(row[col].strip().rstrip('%'))
                results.setdefault(train_sce, {}).setdefault(test_sce, {})[sample] = auc

    return results


# Fallback hardcoded values if no CSV is provided
_HARDCODED_PAPER_RESULTS = {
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


def extract_run_results(data):
    """Extract AUC values from the nested evaluate.py output JSON.

    Structure: data[train_sce][test_sce][model_name][seed][sample] = auc
    Returns a flat dict: {(train_sce, test_sce, sample): avg_auc_times_100}
    """
    results = {}
    for train_sce in data:
        for test_sce in data[train_sce]:
            for model_name in data[train_sce][test_sce]:
                for seed in data[train_sce][test_sce][model_name]:
                    for sample, auc in data[train_sce][test_sce][model_name][seed].items():
                        key = (train_sce, test_sce, sample)
                        results.setdefault(key, []).append(auc)
    avg_results = {}
    for key, auc_list in results.items():
        avg_auc = sum(auc_list) / len(auc_list)
        avg_results[key] = avg_auc * 100 if avg_auc <= 1.0 else avg_auc
    return avg_results


def print_comparison_table(run_results, paper_results):
    """Print side-by-side comparison table to stdout."""
    print("\n" + "=" * 70)
    print("TALLRec Results Comparison: My Run vs Paper")
    print("=" * 70)
    print(f"{'Train':<10} {'Test':<8} {'K-shot':<8} {'My AUC':<12} {'Paper AUC':<12} {'Diff':<10}")
    print("-" * 70)

    for train_sce in sorted(paper_results):
        for test_sce in sorted(paper_results[train_sce]):
            for sample in sorted(paper_results[train_sce][test_sce], key=int):
                paper_auc = paper_results[train_sce][test_sce][sample]
                key = (train_sce, test_sce, sample)
                if key in run_results:
                    my_auc = run_results[key]
                    diff = my_auc - paper_auc
                    sign = "+" if diff >= 0 else ""
                    print(f"{train_sce:<10} {test_sce:<8} {sample:<8} "
                          f"{my_auc:<12.2f} {paper_auc:<12.2f} {sign}{diff:<10.2f}")
                else:
                    print(f"{train_sce:<10} {test_sce:<8} {sample:<8} "
                          f"{'N/A':<12} {paper_auc:<12.2f} {'N/A':<10}")
    print("=" * 70)


def generate_plots(run_results, paper_results, output_dir):
    """Generate bar chart comparison plots as PNG files."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("WARNING: matplotlib not installed. Skipping plot generation.")
        return

    os.makedirs(output_dir, exist_ok=True)

    # One plot per domain (same-domain training only)
    for domain in ["movie", "book"]:
        train_sce = domain
        test_sce = domain
        if train_sce not in paper_results or test_sce not in paper_results[train_sce]:
            continue

        samples = sorted(paper_results[train_sce][test_sce].keys(), key=int)
        labels = [f"{s}-shot" for s in samples]
        paper_vals = [paper_results[train_sce][test_sce][s] for s in samples]
        my_vals = [run_results.get((train_sce, test_sce, s), 0) for s in samples]

        x = np.arange(len(labels))
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 5))
        bars1 = ax.bar(x - width / 2, paper_vals, width, label='Paper', color='steelblue', alpha=0.8)
        bars2 = ax.bar(x + width / 2, my_vals, width, label='My Run', color='coral', alpha=0.8)

        ax.set_xlabel('Few-shot Setting')
        ax.set_ylabel('AUC (x100)')
        ax.set_title(f'TALLRec {domain.capitalize()} Domain: My Results vs Paper')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.set_ylim(40, 85)

        for bar in bars1 + bars2:
            h = bar.get_height()
            if h > 0:
                ax.annotate(f'{h:.1f}',
                            xy=(bar.get_x() + bar.get_width() / 2, h),
                            xytext=(0, 3), textcoords="offset points",
                            ha='center', va='bottom', fontsize=9)

        plt.tight_layout()
        plot_path = os.path.join(output_dir, f"comparison_{domain}.png")
        plt.savefig(plot_path, dpi=150)
        plt.close()
        print(f"Saved comparison plot: {plot_path}")

    # Combined summary plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for idx, domain in enumerate(["movie", "book"]):
        ax = axes[idx]
        train_sce = domain
        test_sce = domain
        if train_sce not in paper_results or test_sce not in paper_results[train_sce]:
            continue

        samples = sorted(paper_results[train_sce][test_sce].keys(), key=int)
        labels = [f"{s}-shot" for s in samples]
        paper_vals = [paper_results[train_sce][test_sce][s] for s in samples]
        my_vals = [run_results.get((train_sce, test_sce, s), 0) for s in samples]

        x = np.arange(len(labels))
        width = 0.35
        ax.bar(x - width / 2, paper_vals, width, label='Paper', color='steelblue', alpha=0.8)
        ax.bar(x + width / 2, my_vals, width, label='My Run', color='coral', alpha=0.8)
        ax.set_xlabel('Few-shot Setting')
        ax.set_ylabel('AUC (x100)')
        ax.set_title(f'{domain.capitalize()} Domain')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.legend()
        ax.set_ylim(40, 85)

    plt.suptitle('TALLRec: My Results vs Paper Results', fontsize=14, fontweight='bold')
    plt.tight_layout()
    combined_path = os.path.join(output_dir, "comparison_combined.png")
    plt.savefig(combined_path, dpi=150)
    plt.close()
    print(f"Saved combined comparison plot: {combined_path}")

    # ------------------------------------------------------------------
    # Cross-domain plots — the full Figure 4 picture: all 6 train/test pairs
    # Rows = test domain (movie, book); Columns = train domain (movie, book, both)
    # ------------------------------------------------------------------
    TRAIN_MODELS = [
        ("movie", "TALLRec (Movie)", "steelblue"),
        ("book",  "TALLRec (Book)",  "seagreen"),
        ("both",  "TALLRec (Both)",  "darkorange"),
    ]
    TEST_DOMAINS = ["movie", "book"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=False)
    fig.suptitle('TALLRec Cross-Domain: My Results vs Paper (all 6 train/test combos)',
                 fontsize=13, fontweight='bold')

    for row, test_sce in enumerate(TEST_DOMAINS):
        for col, (train_sce, model_label, color) in enumerate(TRAIN_MODELS):
            ax = axes[row][col]
            if train_sce not in paper_results or test_sce not in paper_results.get(train_sce, {}):
                ax.set_visible(False)
                continue

            samples = sorted(paper_results[train_sce][test_sce].keys(), key=int)
            labels = [f"{s}-shot" for s in samples]
            paper_vals = [paper_results[train_sce][test_sce][s] for s in samples]
            my_vals    = [run_results.get((train_sce, test_sce, s), None) for s in samples]

            x = np.arange(len(labels))
            width = 0.35
            ax.bar(x - width / 2, paper_vals, width, label='Paper', color=color, alpha=0.75)
            my_plot = [v if v is not None else 0 for v in my_vals]
            bars_my = ax.bar(x + width / 2, my_plot, width, label='My Run', color=color, alpha=0.4)

            # Mark missing bars with an X
            for xi, v in zip(x, my_vals):
                if v is None:
                    ax.text(xi + width / 2, 2, 'N/A', ha='center', va='bottom',
                            fontsize=8, color='red')

            # Annotate heights
            for bi, (pv, mv) in enumerate(zip(paper_vals, my_vals)):
                ax.annotate(f'{pv:.1f}', xy=(x[bi] - width/2, pv),
                            xytext=(0, 3), textcoords='offset points',
                            ha='center', va='bottom', fontsize=7, color='black')
                if mv is not None:
                    diff = mv - pv
                    sign = '+' if diff >= 0 else ''
                    ax.annotate(f'{mv:.1f}\n({sign}{diff:.1f})',
                                xy=(x[bi] + width/2, mv),
                                xytext=(0, 3), textcoords='offset points',
                                ha='center', va='bottom', fontsize=7, color='dimgray')

            ax.set_title(f'Train={model_label}\nTest={test_sce.capitalize()}', fontsize=9)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_ylim(40, 85)
            ax.set_ylabel('AUC (x100)' if col == 0 else '', fontsize=9)
            ax.legend(fontsize=7)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    cross_path = os.path.join(output_dir, "comparison_cross_domain.png")
    plt.savefig(cross_path, dpi=150)
    plt.close()
    print(f"Saved cross-domain comparison plot: {cross_path}")


def main():
    args = parse_args()

    # Load paper results from CSV or fall back to hardcoded values
    if args.csv_path and os.path.exists(args.csv_path):
        paper_results = load_paper_results_from_csv(args.csv_path)
        print(f"Loaded paper results from: {args.csv_path}")
    else:
        if args.csv_path:
            print(f"WARNING: CSV not found at {args.csv_path}, using hardcoded paper results.")
        paper_results = _HARDCODED_PAPER_RESULTS

    if not os.path.exists(args.results_json):
        print(f"ERROR: Results file not found: {args.results_json}")
        print("The evaluation step may not have completed. Showing paper results only.")
        run_results = {}
    else:
        with open(args.results_json, 'r') as f:
            data = json.load(f)
        run_results = extract_run_results(data)

    print_comparison_table(run_results, paper_results)
    generate_plots(run_results, paper_results, args.output_dir)


if __name__ == "__main__":
    main()
