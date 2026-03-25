"""
compare_all_versions.py

One PNG: Paper vs Original vs DynLora vs Contra
6 panels (2 rows x 3 cols): train/test domain pairs
3 groups per panel (K=16, 64, 256), 4 bars each

Output: results/comparison_all_versions.png
"""

import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "results"
SEEDS = [0, 123, 1234, 19650]
KS    = [16, 64, 256]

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


def load_suffix(seeds, ks, suffix):
    collected = {}
    for seed in seeds:
        for K in ks:
            path = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_{suffix}.json")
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


original = load_original(SEEDS)
dynlora  = load_suffix(SEEDS, KS, "dynlora")
contra   = load_suffix(SEEDS, KS, "contra")

# ---------- figure ----------
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
fig.suptitle(
    "TALLRec Cross-Domain AUC — Paper vs Original vs DynLora vs Contra\n"
    "Early Stopping + LoRA Dynamic / Contrastive Learning"
    f"  (avg over seeds {SEEDS})",
    fontsize=12, fontweight="bold"
)

TRAIN_MODELS = ["movie", "book", "both"]
TEST_DOMAINS = ["movie", "book"]
LABELS  = ["Paper", "Original", "DynLora", "Contra"]
COLORS  = ["steelblue", "coral", "mediumpurple", "tomato"]

x = np.arange(len(KS))
w = 0.18
offsets = [-1.5*w, -0.5*w, 0.5*w, 1.5*w]

for row, test_d in enumerate(TEST_DOMAINS):
    for col, train_d in enumerate(TRAIN_MODELS):
        ax = axes[row][col]

        paper_vals   = [PAPER.get((train_d, test_d), {}).get(K, 0)  for K in KS]
        orig_vals    = [avg(original, (train_d, test_d, K)) or 0    for K in KS]
        dynlora_vals = [avg(dynlora,  (train_d, test_d, K)) or 0    for K in KS]
        contra_vals  = [avg(contra,   (train_d, test_d, K)) or 0    for K in KS]

        all_vals = [paper_vals, orig_vals, dynlora_vals, contra_vals]

        for vals, off, clr, lbl in zip(all_vals, offsets, COLORS, LABELS):
            bars = ax.bar(x + off, vals, w * 0.92, label=lbl, color=clr, alpha=0.85)
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.annotate(f"{v:.1f}",
                                xy=(bar.get_x() + bar.get_width()/2, v),
                                xytext=(0, 2), textcoords="offset points",
                                ha="center", va="bottom", fontsize=6, rotation=90)

        ax.set_title(
            f"Train={train_d.capitalize()}  →  Test={test_d.capitalize()}",
            fontsize=9, fontweight="bold"
        )
        ax.set_xticks(x)
        ax.set_xticklabels([f"K={k}" for k in KS], fontsize=8)
        ax.set_ylim(40, 84)
        ax.set_ylabel("AUC (%)" if col == 0 else "", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.93])
out = os.path.join(RESULTS_DIR, "comparison_all_versions.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
