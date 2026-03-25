"""
compare_auc_vs_loss_selection.py

For every run (dynlora + contra, all seeds, all K):
  - Reads trainer_state.json log_history
  - Extracts:
      VAL_AUC @ max-val-AUC epoch  (= what was used for test)
      VAL_AUC @ min-val-loss epoch (= what should have been used)
  - Averages over seeds
  - Plots side-by-side bars so the overfitting gap is visible

NOTE: This uses VALIDATION AUC only (no re-evaluation on test set).
      The gap shows how much val AUC the current selection "gained" by
      staying in the overfitting regime.

Output:
    results/selection_gap_dynlora.png
    results/selection_gap_contra.png
    results/selection_gap_table.txt
"""

import json, glob, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = "results"
SEEDS       = [0, 123, 1234, 19650]
KS          = [16, 64, 256]
DOMAINS     = ["movie", "book", "both"]
TEST_DOMAINS = ["movie", "book"]

PAIRS = [
    ("movie", "movie"), ("movie", "book"),
    ("book",  "movie"), ("book",  "book"),
    ("both",  "movie"), ("both",  "book"),
]


def load_state(domain, seed, K, version):
    d = os.path.join(RESULTS_DIR, f"tallrec_{domain}_{seed}_{K}_{version}")
    ckpts = sorted(glob.glob(d + "/checkpoint-*"), key=lambda p: int(p.split("-")[-1]))
    for ckpt in reversed(ckpts):
        path = os.path.join(ckpt, "trainer_state.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


def extract_both_aucs(state):
    """
    Returns:
        auc_at_max_auc   : val AUC at the epoch with highest val AUC
        auc_at_min_loss  : val AUC at the epoch with lowest val loss
        epoch_max_auc    : epoch number of max AUC
        epoch_min_loss   : epoch number of min val loss
    """
    evals = [
        (e["epoch"], e["eval_loss"], e["eval_auc"])
        for e in state["log_history"]
        if "eval_auc" in e and "eval_loss" in e
    ]
    if not evals:
        return None, None, None, None

    ep_max_auc, _, auc_at_max_auc = max(evals, key=lambda x: x[2])
    ep_min_loss, _, auc_at_min_loss = min(evals, key=lambda x: x[1])  # min loss row, take its AUC
    return auc_at_max_auc, auc_at_min_loss, ep_max_auc, ep_min_loss


def collect(version):
    """Returns dict: (train_d, test_d, K) -> list of (auc_max_auc, auc_min_loss)"""
    data = {}
    for train_d in DOMAINS:
        for seed in SEEDS:
            for K in KS:
                state = load_state(train_d, seed, K, version)
                if state is None:
                    continue
                auc_max, auc_min_l, ep_max, ep_min_l = extract_both_aucs(state)
                if auc_max is None:
                    continue
                # The train domain model is evaluated on both test domains
                # We don't have per-test-domain val AUC in trainer_state —
                # val set is the domain's own val set.
                # So we store under (train_d, train_d, K) as the val signal,
                # but we'll present it grouped by train domain.
                key = (train_d, K)
                data.setdefault(key, []).append({
                    "auc_max":    auc_max  * 100,
                    "auc_minloss": auc_min_l * 100,
                    "ep_max":     ep_max,
                    "ep_minloss": ep_min_l,
                    "gap":        (auc_max - auc_min_l) * 100,
                })
    return data


def avg_field(rows, field):
    vals = [r[field] for r in rows]
    return sum(vals) / len(vals) if vals else None


def make_figure(version, data):
    train_domains = ["movie", "book", "both"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=False)

    version_label = {
        "dynlora": "Dynamic LoRA (r=6→10)",
        "contra":  "Contrastive Learning (α=0.15)",
    }
    fig.suptitle(
        f"Val AUC: Max-AUC Selection vs Min-Loss Selection\n"
        f"Early Stopping + {version_label[version]}  (avg over seeds {SEEDS})",
        fontsize=12, fontweight="bold"
    )

    x = np.arange(len(KS))
    w = 0.32
    colors_max  = "steelblue"
    colors_loss = "tomato"

    for col, train_d in enumerate(train_domains):
        ax = axes[col]
        max_vals  = [avg_field(data.get((train_d, K), []), "auc_max")    or 0 for K in KS]
        loss_vals = [avg_field(data.get((train_d, K), []), "auc_minloss") or 0 for K in KS]
        gaps      = [avg_field(data.get((train_d, K), []), "gap")         or 0 for K in KS]
        ep_max    = [avg_field(data.get((train_d, K), []), "ep_max")      or 0 for K in KS]
        ep_loss   = [avg_field(data.get((train_d, K), []), "ep_minloss")  or 0 for K in KS]

        b1 = ax.bar(x - w/2, max_vals,  w, label="Max-AUC epoch (used for test)", color=colors_max,  alpha=0.85)
        b2 = ax.bar(x + w/2, loss_vals, w, label="Min-Loss epoch (better gen.)",  color=colors_loss, alpha=0.85)

        for bar, v, ep in zip(b1, max_vals, ep_max):
            if v > 0:
                ax.annotate(f"{v:.1f}\n(ep{int(ep)})",
                            xy=(bar.get_x() + bar.get_width()/2, v),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.5)

        for bar, v, ep in zip(b2, loss_vals, ep_loss):
            if v > 0:
                ax.annotate(f"{v:.1f}\n(ep{int(ep)})",
                            xy=(bar.get_x() + bar.get_width()/2, v),
                            xytext=(0, 3), textcoords="offset points",
                            ha="center", va="bottom", fontsize=6.5, color="darkred")

        # Gap annotation between bars
        for i, (mv, lv, g) in enumerate(zip(max_vals, loss_vals, gaps)):
            if mv > 0 and lv > 0 and abs(g) > 0.1:
                mid = (mv + lv) / 2
                ax.annotate(f"Δ={g:+.1f}",
                            xy=(x[i], mid),
                            xytext=(18, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=6, color="purple",
                            arrowprops=dict(arrowstyle="-", color="purple", lw=0.7))

        domain_label = {"movie": "Movie", "book": "Book", "both": "Both"}
        ax.set_title(f"Train = {domain_label[train_d]}", fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([f"K={k}" for k in KS], fontsize=9)
        ax.set_ylim(40, 85)
        ax.set_ylabel("Val AUC (%)" if col == 0 else "", fontsize=9)
        ax.legend(fontsize=7.5)
        ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    out = os.path.join(RESULTS_DIR, f"selection_gap_{version}.png")
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out}")


def print_table(version, data):
    lines = []
    lines.append("=" * 75)
    lines.append(f"Selection Gap Table — {version}")
    lines.append("Max-AUC epoch (used for test) vs Min-Loss epoch")
    lines.append("Metric: Validation AUC (averaged over seeds)")
    lines.append("=" * 75)
    lines.append(f"{'Train domain':<14} {'K':>4}  {'MaxAUC ep':>10}  {'MinLoss ep':>11}  {'ValAUC@MaxAUC':>13}  {'ValAUC@MinLoss':>14}  {'Gap':>6}")
    lines.append("-" * 75)

    for train_d in ["movie", "book", "both"]:
        for K in KS:
            rows = data.get((train_d, K), [])
            if not rows:
                continue
            ep_max   = avg_field(rows, "ep_max")
            ep_loss  = avg_field(rows, "ep_minloss")
            auc_max  = avg_field(rows, "auc_max")
            auc_loss = avg_field(rows, "auc_minloss")
            gap      = avg_field(rows, "gap")
            lines.append(
                f"{train_d:<14} {K:>4}  {ep_max:>10.0f}  {ep_loss:>11.0f}  "
                f"{auc_max:>13.2f}  {auc_loss:>14.2f}  {gap:>+6.2f}"
            )
        lines.append("")

    text = "\n".join(lines)
    print(text)
    return text


if __name__ == "__main__":
    table_lines = []
    for version in ["dynlora", "contra"]:
        data = collect(version)
        make_figure(version, data)
        table_lines.append(print_table(version, data))
        table_lines.append("")

    out = os.path.join(RESULTS_DIR, "selection_gap_table.txt")
    with open(out, "w") as f:
        f.write("\n".join(table_lines))
    print(f"Saved table: {out}")
