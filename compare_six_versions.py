"""
compare_six_versions.py

One PNG: Paper | Original | DynLora-maxAUC | DynLora-minLoss | Contra-maxAUC | Contra-minLoss
6 panels (2 rows × 3 cols): train→test domain pairs
3 K groups per panel, 6 bars each.

maxAUC versions  → TEST AUC from eval_results json (actual held-out test)
minLoss versions → VAL AUC at min-val-loss epoch from trainer_state (proxy, labeled)

Table: 4 rows × 4 cols (name | avg_gap | std | sum) vs paper baselines.

Output:
    results/comparison_six_versions.png
    results/comparison_six_versions_table.txt
"""

import json, glob, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "results"
SEEDS = [0, 123, 1234, 19650]
KS    = [16, 64, 256]
TRAIN_DOMAINS = ["movie", "book", "both"]
TEST_DOMAINS  = ["movie", "book"]

PAIRS = [
    ("movie", "movie"), ("movie", "book"),
    ("book",  "movie"), ("book",  "book"),
    ("both",  "movie"), ("both",  "book"),
]

PAPER = {
    ("movie", "movie"): {16: 67.24, 64: 67.48, 256: 71.98},
    ("movie", "book"):  {16: 60.39, 64: 60.85, 256: 63.62},
    ("book",  "movie"): {16: 62.75, 64: 62.90, 256: 70.21},
    ("book",  "book"):  {16: 56.36, 64: 60.39, 256: 64.38},
    ("both",  "movie"): {16: 64.15, 64: 68.12, 256: 73.12},
    ("both",  "book"):  {16: 58.12, 64: 59.72, 256: 62.75},
}


# ── loaders ────────────────────────────────────────────────────────────────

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
                for _, sd in md.items():
                    for _, kd in sd.items():
                        for k_str, auc in kd.items():
                            key = (train_d, test_d, int(k_str))
                            collected.setdefault(key, []).append(float(auc) * 100)
    return collected


def load_test_auc(seeds, ks, suffix):
    """Test AUC from eval_results json — actual held-out test."""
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
                    for _, kd in md.items():
                        for k_str, sd in kd.items():
                            auc = sd.get(suffix) or list(sd.values())[0]
                            key = (train_d, test_d, int(k_str))
                            collected.setdefault(key, []).append(float(auc) * 100)
    return collected


def load_minloss_val_auc(seeds, ks, suffix):
    """
    Val AUC at the min-val-loss epoch, from trainer_state.json.
    Keyed by (train_domain, test_domain, K) — same val AUC applies to both
    test domains since the checkpoint selection was on the training domain's val set.
    """
    collected = {}
    for seed in seeds:
        for K in ks:
            for train_d in TRAIN_DOMAINS:
                d = os.path.join(RESULTS_DIR,
                                 f"tallrec_{train_d}_{seed}_{K}_{suffix}")
                ckpts = sorted(glob.glob(d + "/checkpoint-*"),
                               key=lambda p: int(p.split("-")[-1]))
                state = None
                for ckpt in reversed(ckpts):
                    sp = os.path.join(ckpt, "trainer_state.json")
                    if os.path.exists(sp):
                        with open(sp) as f:
                            state = json.load(f)
                        break
                if state is None:
                    continue

                evals = [
                    (e["epoch"], e["eval_loss"], e["eval_auc"])
                    for e in state["log_history"]
                    if "eval_auc" in e and "eval_loss" in e
                ]
                if not evals:
                    continue

                # pick the row with minimum val loss
                _, _, auc_at_minloss = min(evals, key=lambda x: x[1])

                # store under both test domains (same model, same checkpoint)
                for test_d in TEST_DOMAINS:
                    key = (train_d, test_d, K)
                    collected.setdefault(key, []).append(auc_at_minloss * 100)

    return collected


def avg(d, key):
    vals = d.get(key, [])
    return sum(vals) / len(vals) if vals else None


# ── build all datasets ─────────────────────────────────────────────────────

original          = load_original(SEEDS)
dynlora_maxauc    = load_test_auc(SEEDS, KS, "dynlora")
contra_maxauc     = load_test_auc(SEEDS, KS, "contra")
dynlora_minloss   = load_minloss_val_auc(SEEDS, KS, "dynlora")
contra_minloss    = load_minloss_val_auc(SEEDS, KS, "contra")


# ── figure ─────────────────────────────────────────────────────────────────

VERSIONS = [
    ("Paper",                "paper",           "steelblue",    None),
    ("Original",             "original",        "coral",        original),
    ("DynLora (max AUC)",    "dynlora_maxauc",  "mediumpurple", dynlora_maxauc),
    ("DynLora (min Loss)*",  "dynlora_minloss", "plum",         dynlora_minloss),
    ("Contra (max AUC)",     "contra_maxauc",   "tomato",       contra_maxauc),
    ("Contra (min Loss)*",   "contra_minloss",  "lightsalmon",  contra_minloss),
]

x  = np.arange(len(KS))
n  = len(VERSIONS)
w  = 0.12
offsets = np.linspace(-(n-1)*w/2, (n-1)*w/2, n)

fig, axes = plt.subplots(2, 3, figsize=(22, 11), sharey=False)
fig.suptitle(
    "TALLRec Cross-Domain AUC — All Versions\n"
    "Paper | Original | DynLora (max AUC) | DynLora (min Loss)* | "
    "Contra (max AUC) | Contra (min Loss)*\n"
    "* min Loss bars use VAL AUC (proxy) — test checkpoints not available",
    fontsize=10, fontweight="bold"
)

for row, test_d in enumerate(TEST_DOMAINS):
    for col, train_d in enumerate(TRAIN_DOMAINS):
        ax = axes[row][col]

        for i, (label, key, color, dset) in enumerate(VERSIONS):
            if key == "paper":
                vals = [PAPER.get((train_d, test_d), {}).get(K, 0) for K in KS]
            else:
                vals = [avg(dset, (train_d, test_d, K)) or 0 for K in KS]

            bars = ax.bar(x + offsets[i], vals, w * 0.90,
                          label=label, color=color, alpha=0.88)
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.annotate(f"{v:.1f}",
                                xy=(bar.get_x() + bar.get_width()/2, v),
                                xytext=(0, 1), textcoords="offset points",
                                ha="center", va="bottom", fontsize=5.2, rotation=90)

        ax.set_title(f"Train={train_d.capitalize()} → Test={test_d.capitalize()}",
                     fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"K={k}" for k in KS], fontsize=8)
        ax.set_ylim(40, 87)
        ax.set_ylabel("AUC (%)" if col == 0 else "", fontsize=9)
        ax.legend(fontsize=6.5, loc="lower right")
        ax.grid(axis="y", alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.91])
out = os.path.join(RESULTS_DIR, "comparison_six_versions.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")


# ── summary table ──────────────────────────────────────────────────────────

rows_for_table = [
    ("DynLora (max AUC)",   dynlora_maxauc),
    ("DynLora (min Loss)*", dynlora_minloss),
    ("Contra  (max AUC)",   contra_maxauc),
    ("Contra  (min Loss)*", contra_minloss),
]

lines = []
lines.append("=" * 65)
lines.append("Gap vs Paper — avg | std | sum  (18 conditions: 6 pairs × 3 K)")
lines.append("* min Loss rows use VAL AUC as proxy (test checkpoints deleted)")
lines.append("=" * 65)
lines.append(f"{'Method':<26}  {'Avg gap':>8}  {'Std':>8}  {'Sum':>8}")
lines.append("-" * 65)

for name, dset in rows_for_table:
    gaps = []
    for train_d, test_d in PAIRS:
        for K in KS:
            paper = PAPER.get((train_d, test_d), {}).get(K)
            ours  = avg(dset, (train_d, test_d, K))
            if paper is not None and ours is not None:
                gaps.append(ours - paper)
    if gaps:
        g = np.array(gaps)
        lines.append(f"{name:<26}  {g.mean():>+8.3f}  {g.std():>8.3f}  {g.sum():>+8.3f}")

lines.append("=" * 65)
table_text = "\n".join(lines)
print("\n" + table_text)

out_t = os.path.join(RESULTS_DIR, "comparison_six_versions_table.txt")
with open(out_t, "w") as f:
    f.write(table_text + "\n")
print(f"\nSaved table: {out_t}")
