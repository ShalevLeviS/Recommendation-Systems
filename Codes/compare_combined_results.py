"""
compare_combined_results.py

Bar plot: Paper | Original | Combined(AUC) | Combined(Loss)
6 panels (2 rows × 3 cols), 3 K groups each, 4 bars.

Also prints summary table: avg gap / std / sum vs paper for both combined versions.

Output:
    results/comparison_combined.png
    results/comparison_combined_table.txt
"""

import json, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "results"
SEEDS = [0, 123, 1234, 19650]
KS    = [16, 64, 256]
TEST_DOMAINS  = ["movie", "book"]
TRAIN_DOMAINS = ["movie", "book", "both"]

PAIRS = [
    ("movie","movie"),("movie","book"),
    ("book","movie"), ("book","book"),
    ("both","movie"), ("both","book"),
]

PAPER = {
    ("movie","movie"): {16:67.24,64:67.48,256:71.98},
    ("movie","book"):  {16:60.39,64:60.85,256:63.62},
    ("book","movie"):  {16:62.75,64:62.90,256:70.21},
    ("book","book"):   {16:56.36,64:60.39,256:64.38},
    ("both","movie"):  {16:64.15,64:68.12,256:73.12},
    ("both","book"):   {16:58.12,64:59.72,256:62.75},
}


def load_original(seeds):
    col = {}
    for seed in seeds:
        f = os.path.join(RESULTS_DIR, f"eval_results_{seed}.json")
        if not os.path.exists(f): continue
        with open(f) as fh: data = json.load(fh)
        for tr,td in data.items():
            for te,md in td.items():
                for _,sd in md.items():
                    for _,kd in sd.items():
                        for k,auc in kd.items():
                            col.setdefault((tr,te,int(k)),[]).append(float(auc)*100)
    return col


def load_combined_auc(seeds, ks):
    """
    Structure: data[train][test][model_name][str(K)]["combined"] = auc
    evaluate.py parsed: seed=temp[-2]=K, sample=temp[-1]="combined"
    """
    col = {}
    for seed in seeds:
        for K in ks:
            path = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_combined_auc.json")
            if not os.path.exists(path): continue
            with open(path) as fh: data = json.load(fh)
            for tr,td in data.items():
                for te,md in td.items():
                    for model_name, kd in md.items():
                        # kd = {str(K): {"combined": auc}}
                        for k_str, sd in kd.items():
                            auc = sd.get("combined") or list(sd.values())[0]
                            col.setdefault((tr,te,int(k_str)),[]).append(float(auc)*100)
    return col


def load_combined_loss(seeds, ks):
    """
    Structure: data[train][test][model_name]["combined"]["loss"] = auc
    evaluate.py parsed: seed=temp[-2]="combined", sample=temp[-1]="loss"
    K is only in the filename, not in the JSON — use filename K.
    """
    col = {}
    for seed in seeds:
        for K in ks:
            path = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_combined_loss.json")
            if not os.path.exists(path): continue
            with open(path) as fh: data = json.load(fh)
            for tr,td in data.items():
                for te,md in td.items():
                    for model_name, outer in md.items():
                        # outer = {"combined": {"loss": auc}}
                        inner = outer.get("combined") or list(outer.values())[0]
                        auc = inner.get("loss") or list(inner.values())[0]
                        col.setdefault((tr,te,K),[]).append(float(auc)*100)
    return col


def avg(d, key):
    v = d.get(key, [])
    return sum(v)/len(v) if v else None


original     = load_original(SEEDS)
combined_auc  = load_combined_auc(SEEDS, KS)
combined_loss = load_combined_loss(SEEDS, KS)

# ── bar figure ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(18, 10), sharey=False)
fig.suptitle(
    "TALLRec Cross-Domain AUC — Paper vs Original vs Combined(AUC) vs Combined(Loss)\n"
    "Combined = DynLora r=6→10 + SimCSE α=0.05 (no T-correction) + Early Stopping\n"
    f"(avg over seeds {SEEDS})",
    fontsize=11, fontweight="bold"
)

LABELS  = ["Paper", "Original", "Combined (max AUC)", "Combined (min Loss)"]
COLORS  = ["steelblue", "coral", "mediumpurple", "darkorange"]
x = np.arange(len(KS))
w = 0.18
offsets = [-1.5*w, -0.5*w, 0.5*w, 1.5*w]

for row, test_d in enumerate(TEST_DOMAINS):
    for col, train_d in enumerate(TRAIN_DOMAINS):
        ax = axes[row][col]
        paper_v = [PAPER.get((train_d,test_d),{}).get(K,0) for K in KS]
        orig_v  = [avg(original,     (train_d,test_d,K)) or 0 for K in KS]
        auc_v   = [avg(combined_auc, (train_d,test_d,K)) or 0 for K in KS]
        loss_v  = [avg(combined_loss,(train_d,test_d,K)) or 0 for K in KS]

        for vals, off, clr, lbl in zip(
            [paper_v, orig_v, auc_v, loss_v], offsets, COLORS, LABELS
        ):
            bars = ax.bar(x+off, vals, w*0.92, label=lbl, color=clr, alpha=0.85)
            for bar, v in zip(bars, vals):
                if v > 0:
                    ax.annotate(f"{v:.1f}",
                        xy=(bar.get_x()+bar.get_width()/2, v),
                        xytext=(0,2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=6, rotation=90)

        ax.set_title(f"Train={train_d.capitalize()} → Test={test_d.capitalize()}",
                     fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"K={k}" for k in KS], fontsize=8)
        ax.set_ylim(40, 84)
        ax.set_ylabel("AUC (%)" if col==0 else "", fontsize=9)
        ax.legend(fontsize=7)
        ax.grid(axis="y", alpha=0.3)

plt.tight_layout(rect=[0,0,1,0.91])
out = os.path.join(RESULTS_DIR, "comparison_combined.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ── summary table ──────────────────────────────────────────────────────────
rows = [
    ("Combined (max AUC)", combined_auc),
    ("Combined (min Loss)", combined_loss),
]

lines = ["="*65,
         "Gap vs Paper — avg | std | sum  (18 conditions: 6 pairs × 3 K)",
         "Combined = DynLora r=6→10 + SimCSE α=0.05 no-T-correct",
         "="*65,
         f"{'Method':<24}  {'Avg gap':>8}  {'Std':>8}  {'Sum':>8}",
         "-"*65]

import numpy as np
for name, dset in rows:
    gaps = []
    for tr,te in PAIRS:
        for K in KS:
            paper = PAPER.get((tr,te),{}).get(K)
            ours  = avg(dset, (tr,te,K))
            if paper and ours: gaps.append(ours - paper)
    g = np.array(gaps)
    lines.append(f"{name:<24}  {g.mean():>+8.3f}  {g.std():>8.3f}  {g.sum():>+8.3f}")

lines.append("="*65)
table = "\n".join(lines)
print("\n"+table)

out_t = os.path.join(RESULTS_DIR, "comparison_combined_table.txt")
with open(out_t,"w") as f: f.write(table+"\n")
print(f"Saved table: {out_t}")
