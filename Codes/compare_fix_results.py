"""
compare_fix_results.py — Three-way AUC comparison: Paper vs Original vs Fix.

For K=64, automatically prefers fix2 (corrected warmup) over fix if available.

Usage:
    python compare_fix_results.py
"""

import json, glob, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "results"
SEEDS = [0, 123, 1234, 19650]
KS = [16, 64, 256]

PAPER = {
    ("movie", "movie"): {16: 67.24, 64: 67.48, 256: 71.98},
    ("movie", "book"):  {16: 60.39, 64: 60.85, 256: 63.62},
    ("book",  "movie"): {16: 62.75, 64: 62.90, 256: 70.21},
    ("book",  "book"):  {16: 56.36, 64: 60.39, 256: 64.38},
    ("both",  "movie"): {16: 64.15, 64: 68.12, 256: 73.12},
    ("both",  "book"):  {16: 58.12, 64: 59.72, 256: 62.75},
}

PAIRS = [
    ("movie", "movie"), ("movie", "book"),
    ("book",  "movie"), ("book",  "book"),
    ("both",  "movie"), ("both",  "book"),
]


def load_original(seeds):
    collected = {}
    for seed in seeds:
        f = os.path.join(RESULTS_DIR, f"eval_results_{seed}.json")
        if not os.path.exists(f):
            continue
        with open(f) as fh:
            data = json.load(fh)
        for train_d, td in data.items():
            for test_d, md in td.items():
                for model_name, sd in md.items():
                    for s, kd in sd.items():
                        for k_str, auc in kd.items():
                            key = (train_d, test_d, int(k_str))
                            collected.setdefault(key, []).append(float(auc) * 100)
    return collected


def load_fix(seeds, ks):
    """Load fix results, preferring fix2 over fix for any K where fix2 exists."""
    collected = {}
    for seed in seeds:
        for K in ks:
            f2 = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_fix2.json")
            f1 = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_fix.json")
            path, suffix = (f2, "fix2") if os.path.exists(f2) else (f1, "fix")
            if not os.path.exists(path):
                continue
            with open(path) as fh:
                data = json.load(fh)
            for train_d, td in data.items():
                for test_d, md in td.items():
                    for model_name, kd in md.items():
                        for k_str, sd in kd.items():
                            auc = sd.get(suffix) or list(sd.values())[0]
                            key = (train_d, test_d, int(k_str))
                            collected.setdefault(key, []).append(float(auc) * 100)
    return collected


def avg(d, key):
    vals = d.get(key, [])
    return sum(vals) / len(vals) if vals else None


def print_table(orig, fix):
    lines = []
    lines.append("=" * 75)
    lines.append("TALLRec: Paper vs Original vs Fix (avg over seeds)")
    lines.append("=" * 75)
    lines.append(f"{'Train->Test':<18} {'K':>4}  {'Paper':>7}  {'Original':>8}  {'Fix':>7}  {'Fix-Paper':>9}  {'Fix-Orig':>8}")
    lines.append("-" * 75)

    for train_d, test_d in PAIRS:
        for K in KS:
            key = (train_d, test_d, K)
            paper = PAPER.get((train_d, test_d), {}).get(K, float("nan"))
            o = avg(orig, key)
            f = avg(fix, key)
            o_str  = f"{o:.2f}" if o is not None else "N/A"
            f_str  = f"{f:.2f}" if f is not None else "N/A"
            fp_str = f"{f - paper:+.2f}" if f is not None else "N/A"
            fo_str = f"{f - o:+.2f}" if (f is not None and o is not None) else "N/A"
            lines.append(
                f"{train_d}->{test_d:<10} {K:>4}  {paper:>7.2f}  {o_str:>8}  {f_str:>7}  {fp_str:>9}  {fo_str:>8}"
            )
        lines.append("")

    lines.append("=" * 75)
    text = "\n".join(lines)
    print(text)
    out = os.path.join(RESULTS_DIR, "comparison_fix_table.txt")
    with open(out, "w") as fh:
        fh.write(text + "\n")
    print(f"\nSaved table: {out}")


def make_figure(orig, fix):
    TRAIN_MODELS = [("movie", "steelblue"), ("book", "seagreen"), ("both", "darkorange")]
    TEST_DOMAINS = ["movie", "book"]

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharey=False)
    fig.suptitle(
        "TALLRec Cross-Domain AUC: Paper vs Original vs Fix\n"
        f"(averaged over seeds {SEEDS})",
        fontsize=13, fontweight="bold"
    )

    labels = [f"K={k}" for k in KS]
    x = np.arange(len(KS))
    w = 0.22
    offsets = [-w, 0, w]
    colors = ["steelblue", "coral", "mediumseagreen"]
    run_labels = ["Paper", "Original", "Fix"]

    for row, test_d in enumerate(TEST_DOMAINS):
        for col, (train_d, _) in enumerate(TRAIN_MODELS):
            ax = axes[row][col]
            paper_vals = [PAPER.get((train_d, test_d), {}).get(K, 0) for K in KS]
            orig_vals  = [avg(orig, (train_d, test_d, K)) or 0 for K in KS]
            fix_vals   = [avg(fix,  (train_d, test_d, K)) or 0 for K in KS]

            for vals, off, clr, lbl in zip(
                [paper_vals, orig_vals, fix_vals], offsets, colors, run_labels
            ):
                bars = ax.bar(x + off, vals, w * 0.9, label=lbl, color=clr, alpha=0.85)
                for bar, v in zip(bars, vals):
                    if v > 0:
                        ax.annotate(f"{v:.1f}",
                                    xy=(bar.get_x() + bar.get_width() / 2, v),
                                    xytext=(0, 2), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=6.5, rotation=90)

            title_map = {"movie": "Movie", "book": "Book", "both": "Both"}
            ax.set_title(f"Train={title_map[train_d]}  Test={title_map[test_d]}", fontsize=9)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_ylim(40, 82)
            ax.set_ylabel("AUC (%)" if col == 0 else "", fontsize=9)
            ax.legend(fontsize=7)
            ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(RESULTS_DIR, "comparison_fix.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {out}")


if __name__ == "__main__":
    orig = load_original(SEEDS)
    fix  = load_fix(SEEDS, KS)  # auto-prefers fix2 for K=64 when available
    print_table(orig, fix)
    make_figure(orig, fix)
