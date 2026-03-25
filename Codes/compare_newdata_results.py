"""
compare_newdata_results.py

Final comparison including Amazon augmented data variants:
  Paper | Original | Fix | Fix+NewData | DynLora | DynLora+NewData

Gap table is vs Original (not Paper), to isolate improvement from our changes.

Output:
    results/comparison_newdata.png
    results/comparison_newdata_table.txt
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


def avg(d, key):
    v = d.get(key, [])
    return sum(v)/len(v) if v else None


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


def load_fix(seeds, ks):
    """Prefer fix2 over fix."""
    col = {}
    for seed in seeds:
        for K in ks:
            f2 = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_fix2.json")
            f1 = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_fix.json")
            path = f2 if os.path.exists(f2) else f1
            suffix = "fix2" if os.path.exists(f2) else "fix"
            if not os.path.exists(path): continue
            with open(path) as fh: data = json.load(fh)
            for tr,td in data.items():
                for te,md in td.items():
                    for _,kd in md.items():
                        for k,sd in kd.items():
                            auc = sd.get(suffix) or list(sd.values())[0]
                            col.setdefault((tr,te,int(k)),[]).append(float(auc)*100)
    return col


def load_simple_suffix(seeds, ks, suffix):
    """Load per-(seed,K) files. Handles two JSON structures:
    - Old (dynlora/contra): data[tr][te][model][str(K)][suffix] = auc
    - New (_new variants):  data[tr][te][model][part1][part2] = auc
      where suffix = "part1_part2" and K comes from the filename loop.
    """
    col = {}
    parts = suffix.split("_", 1)  # e.g. "fix_new" -> ["fix", "new"]
    for seed in seeds:
        for K in ks:
            path = os.path.join(RESULTS_DIR, f"eval_results_{seed}_{K}_{suffix}.json")
            if not os.path.exists(path): continue
            with open(path) as fh: data = json.load(fh)
            for tr,td in data.items():
                for te,md in td.items():
                    for _,kd in md.items():
                        auc = None
                        # Try new structure: kd[part1][part2]
                        if len(parts) == 2 and parts[0] in kd:
                            inner = kd[parts[0]]
                            if isinstance(inner, dict):
                                auc = inner.get(parts[1]) or list(inner.values())[0]
                            else:
                                auc = inner
                        else:
                            # Old structure: kd[str(K)][suffix]
                            sd = kd.get(str(K))
                            if sd is not None:
                                auc = sd.get(suffix) or list(sd.values())[0]
                        if auc is not None:
                            col.setdefault((tr,te,K),[]).append(float(auc)*100)
    return col


# ── load all datasets ─────────────────────────────────────────────
original   = load_original(SEEDS)
fix        = load_fix(SEEDS, KS)
fix_new    = load_simple_suffix(SEEDS, KS, "fix_new")
dynlora    = load_simple_suffix(SEEDS, KS, "dynlora")
dynlora_new = load_simple_suffix(SEEDS, KS, "dynlora_new")

VERSIONS = [
    ("Paper",            None,        "steelblue"),
    ("Original",         original,    "coral"),
    ("Fix",              fix,         "mediumseagreen"),
    ("Fix+NewData",      fix_new,     "limegreen"),
    ("DynLora",          dynlora,     "mediumpurple"),
    ("DynLora+NewData",  dynlora_new, "darkorchid"),
]

# ── figure ────────────────────────────────────────────────────────
x = np.arange(len(KS))
n = len(VERSIONS)
w = 0.11
offsets = np.linspace(-(n-1)*w/2, (n-1)*w/2, n)

fig, axes = plt.subplots(2, 3, figsize=(24, 11), sharey=False)
fig.suptitle(
    "TALLRec — New Data Comparison: Paper | Original | Fix | Fix+NewData | DynLora | DynLora+NewData\n"
    "All versions: max val AUC checkpoint  •  avg over seeds [0, 123, 1234, 19650]",
    fontsize=11, fontweight="bold"
)

for row, test_d in enumerate(TEST_DOMAINS):
    for col, train_d in enumerate(TRAIN_DOMAINS):
        ax = axes[row][col]
        for i, (lbl, dset, clr) in enumerate(VERSIONS):
            if dset is None:
                vals = [PAPER.get((train_d,test_d),{}).get(K,0) for K in KS]
            else:
                vals = [avg(dset,(train_d,test_d,K)) or 0 for K in KS]
            bars = ax.bar(x+offsets[i], vals, w*0.92, label=lbl, color=clr, alpha=0.85)
            for bar,v in zip(bars,vals):
                if v > 0:
                    ax.annotate(f"{v:.1f}",
                        xy=(bar.get_x()+bar.get_width()/2, v),
                        xytext=(0,1), textcoords="offset points",
                        ha="center", va="bottom", fontsize=4.5, rotation=90)
        ax.set_title(f"Train={train_d.capitalize()} → Test={test_d.capitalize()}",
                     fontsize=9, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"K={k}" for k in KS], fontsize=8)
        ax.set_ylim(40, 88)
        ax.set_ylabel("AUC (%)" if col==0 else "", fontsize=9)
        ax.legend(fontsize=6, loc="lower right")
        ax.grid(axis="y", alpha=0.3)

plt.tight_layout(rect=[0,0,1,0.92])
out = os.path.join(RESULTS_DIR, "comparison_newdata.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")

# ── summary table — gap vs Original ───────────────────────────────
table_versions = [
    ("Fix",             fix),
    ("Fix+NewData",     fix_new),
    ("DynLora",         dynlora),
    ("DynLora+NewData", dynlora_new),
]

lines = [
    "="*72,
    "New Data Comparison — Gap vs Original (18 conditions: 6 pairs × 3 K)",
    "All versions: max val AUC checkpoint  |  avg over seeds [0,123,1234,19650]",
    "="*72,
    f"{'Method':<18}  {'Avg gap':>8}  {'Std':>8}  {'Sum':>8}  {'N':>4}",
    "-"*72,
]

for name, dset in table_versions:
    gaps = []
    for tr,te in PAIRS:
        for K in KS:
            orig = avg(original,(tr,te,K))
            ours = avg(dset,(tr,te,K))
            if orig and ours:
                gaps.append(ours - orig)
    if gaps:
        g = np.array(gaps)
        lines.append(f"{name:<18}  {g.mean():>+8.3f}  {g.std():>8.3f}  {g.sum():>+8.3f}  {len(g):>4}")
    else:
        lines.append(f"{name:<18}  {'N/A':>8}  {'N/A':>8}  {'N/A':>8}  {'0':>4}")

lines.append("="*72)

# Also print gap vs paper for reference
lines.append("")
lines.append("="*72)
lines.append("Gap vs Paper (for reference)")
lines.append("="*72)
lines.append(f"{'Method':<18}  {'Avg gap':>8}  {'Std':>8}  {'Sum':>8}  {'N':>4}")
lines.append("-"*72)

all_versions_for_paper = [("Original", original)] + table_versions
for name, dset in all_versions_for_paper:
    gaps = []
    for tr,te in PAIRS:
        for K in KS:
            paper = PAPER.get((tr,te),{}).get(K)
            ours  = avg(dset,(tr,te,K))
            if paper and ours:
                gaps.append(ours - paper)
    if gaps:
        g = np.array(gaps)
        lines.append(f"{name:<18}  {g.mean():>+8.3f}  {g.std():>8.3f}  {g.sum():>+8.3f}  {len(g):>4}")
    else:
        lines.append(f"{name:<18}  {'N/A':>8}  {'N/A':>8}  {'N/A':>8}  {'0':>4}")

lines.append("="*72)

table = "\n".join(lines)
print("\n"+table)

out_t = os.path.join(RESULTS_DIR, "comparison_newdata_table.txt")
with open(out_t,"w") as f: f.write(table+"\n")
print(f"Saved table: {out_t}")
