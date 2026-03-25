"""
compare_dynlora_contra_results.py — Four-way AUC comparison:
    Paper vs Fix2 vs DynLora vs Contra

Usage:
    python compare_dynlora_contra_results.py

Output:
    results/comparison_dynlora_contra.png
    results/comparison_dynlora_contra_table.txt
"""

import json, os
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


def load_suffix(seeds, ks, suffix):
    """Generic loader for any suffix (fix2, dynlora, contra)."""
    collected = {}
    for seed in seeds:
        for K in ks:
            # fix2 may fall back to fix
            if suffix == "fix2":
                f2 = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_fix2.json")
                f1 = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_fix.json")
                path = f2 if os.path.exists(f2) else f1
                actual_suffix = "fix2" if os.path.exists(f2) else "fix"
            else:
                path = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_{suffix}.json")
                actual_suffix = suffix

            if not os.path.exists(path):
                continue
            with open(path) as fh:
                data = json.load(fh)
            for train_d, td in data.items():
                for test_d, md in td.items():
                    for model_name, kd in md.items():
                        for k_str, sd in kd.items():
                            auc = sd.get(actual_suffix) or list(sd.values())[0]
                            key = (train_d, test_d, int(k_str))
                            collected.setdefault(key, []).append(float(auc) * 100)
    return collected


def avg(d, key):
    vals = d.get(key, [])
    return sum(vals) / len(vals) if vals else None


def print_table(fix2, dynlora, contra):
    lines = []
    lines.append("=" * 90)
    lines.append("TALLRec: Paper vs Fix2 vs DynLora vs Contra  (avg over seeds)")
    lines.append("Early Stopping + LoRA Dynamic/Contrastive Learning")
    lines.append("=" * 90)
    hdr = f"{'Train->Test':<18} {'K':>4}  {'Paper':>7}  {'Fix2':>7}  {'DynLora':>8}  {'Contra':>7}  {'Dyn-Pap':>8}  {'Con-Pap':>8}"
    lines.append(hdr)
    lines.append("-" * 90)

    for train_d, test_d in PAIRS:
        for K in KS:
            key = (train_d, test_d, K)
            paper = PAPER.get((train_d, test_d), {}).get(K, float("nan"))
            f2  = avg(fix2,    key)
            d   = avg(dynlora, key)
            c   = avg(contra,  key)
            f2s = f"{f2:.2f}"  if f2 is not None else "N/A"
            ds  = f"{d:.2f}"   if d  is not None else "N/A"
            cs  = f"{c:.2f}"   if c  is not None else "N/A"
            dp  = f"{d-paper:+.2f}" if d is not None else "N/A"
            cp  = f"{c-paper:+.2f}" if c is not None else "N/A"
            lines.append(
                f"{train_d}->{test_d:<10} {K:>4}  {paper:>7.2f}  {f2s:>7}  {ds:>8}  {cs:>7}  {dp:>8}  {cp:>8}"
            )
        lines.append("")

    lines.append("=" * 90)
    text = "\n".join(lines)
    print(text)
    out = os.path.join(RESULTS_DIR, "comparison_dynlora_contra_table.txt")
    with open(out, "w") as fh:
        fh.write(text + "\n")
    print(f"\nSaved table: {out}")


def make_figure(fix2, dynlora, contra):
    TRAIN_MODELS = [("movie", "steelblue"), ("book", "seagreen"), ("both", "darkorange")]
    TEST_DOMAINS = ["movie", "book"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
    fig.suptitle(
        "TALLRec Cross-Domain AUC — Early Stopping + LoRA Dynamic/Contrastive Learning\n"
        f"(averaged over seeds {SEEDS})",
        fontsize=13, fontweight="bold"
    )

    labels = [f"K={k}" for k in KS]
    x = np.arange(len(KS))
    w = 0.18
    offsets = [-1.5*w, -0.5*w, 0.5*w, 1.5*w]
    colors = ["steelblue", "mediumseagreen", "mediumpurple", "tomato"]
    run_labels = ["Paper", "Fix2 (ES only)", "DynLora (ES+r6→10)", "Contra (ES+α=0.15)"]

    for row, test_d in enumerate(TEST_DOMAINS):
        for col, (train_d, _) in enumerate(TRAIN_MODELS):
            ax = axes[row][col]
            paper_vals   = [PAPER.get((train_d, test_d), {}).get(K, 0)  for K in KS]
            fix2_vals    = [avg(fix2,    (train_d, test_d, K)) or 0      for K in KS]
            dynlora_vals = [avg(dynlora, (train_d, test_d, K)) or 0      for K in KS]
            contra_vals  = [avg(contra,  (train_d, test_d, K)) or 0      for K in KS]

            all_vals = [paper_vals, fix2_vals, dynlora_vals, contra_vals]
            for vals, off, clr, lbl in zip(all_vals, offsets, colors, run_labels):
                bars = ax.bar(x + off, vals, w * 0.92, label=lbl, color=clr, alpha=0.85)
                for bar, v in zip(bars, vals):
                    if v > 0:
                        ax.annotate(f"{v:.1f}",
                                    xy=(bar.get_x() + bar.get_width() / 2, v),
                                    xytext=(0, 2), textcoords="offset points",
                                    ha="center", va="bottom", fontsize=6, rotation=90)

            title_map = {"movie": "Movie", "book": "Book", "both": "Both"}
            ax.set_title(f"Train={title_map[train_d]}  Test={title_map[test_d]}", fontsize=9)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, fontsize=8)
            ax.set_ylim(40, 84)
            ax.set_ylabel("AUC (%)" if col == 0 else "", fontsize=9)
            ax.legend(fontsize=6.5)
            ax.grid(axis="y", alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = os.path.join(RESULTS_DIR, "comparison_dynlora_contra.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved figure: {out}")


if __name__ == "__main__":
    fix2    = load_suffix(SEEDS, KS, "fix2")
    dynlora = load_suffix(SEEDS, KS, "dynlora")
    contra  = load_suffix(SEEDS, KS, "contra")
    print_table(fix2, dynlora, contra)
    make_figure(fix2, dynlora, contra)
