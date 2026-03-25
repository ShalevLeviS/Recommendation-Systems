"""
plot_dynlora_contra_curves.py — Training curves for _dynlora and _contra runs (seed=0).

Layout: 6 rows (dynlora: movie/book/both, then contra: movie/book/both) x 3 cols (K=16/64/256).
Each cell:
  - Blue solid   : train loss (left axis)
  - Orange dashed: val loss   (left axis)
  - Green        : val AUC    (right axis)
  - Red vertical : best epoch used for test evaluation

Output: results/training_curves_dynlora_contra.png
"""

import json, glob, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np

RESULTS_DIR = "results"
SEED = 0
KS = [16, 64, 256]
DOMAINS = ["movie", "book", "both"]
VERSIONS = ["dynlora", "contra"]


def load_state(domain, seed, K, version):
    adapter_dir = os.path.join(RESULTS_DIR, f"tallrec_{domain}_{seed}_{K}_{version}")
    ckpt_dirs = sorted(glob.glob(os.path.join(adapter_dir, "checkpoint-*")),
                       key=lambda p: int(p.split("-")[-1]))
    for ckpt in reversed(ckpt_dirs):
        path = os.path.join(ckpt, "trainer_state.json")
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
    return None


def parse_state(state):
    train, evals, step_to_epoch = [], [], {}
    for e in state["log_history"]:
        ep   = e.get("epoch", 0)
        step = e.get("step")
        if step is not None:
            step_to_epoch[step] = ep
        if "eval_auc" in e:
            evals.append((ep, e.get("eval_loss"), e["eval_auc"]))
        elif "loss" in e:
            train.append((ep, e["loss"]))

    best_step  = state.get("best_global_step")
    best_epoch = step_to_epoch.get(best_step)
    if best_epoch is None and evals:
        best_epoch = max(evals, key=lambda x: x[2])[0]
    return train, evals, best_epoch


def plot_cell(ax, ax_auc, domain, K, seed, version):
    state = load_state(domain, seed, K, version)
    if state is None:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", color="gray", fontsize=9)
        return

    train, evals, best_epoch = parse_state(state)
    n_epochs = state.get("epoch", 0)

    if train:
        ep, loss = zip(*train)
        ax.plot(ep, loss, color="steelblue", lw=1.4, label="Train loss")

    if evals:
        e_ep  = [e[0] for e in evals]
        e_los = [e[1] for e in evals if e[1] is not None]
        e_ep2 = [e[0] for e in evals if e[1] is not None]
        e_auc = [e[2] for e in evals]
        ax.plot(e_ep2, e_los, color="darkorange", lw=1.4, ls="--", label="Val loss")
        ax_auc.plot(e_ep, e_auc, color="seagreen", lw=1.4)
        if best_epoch is not None:
            best_auc = max(e_auc)
            ax_auc.scatter([best_epoch], [best_auc], color="seagreen", s=35, zorder=5)
            ax_auc.annotate(f"{best_auc*100:.1f}%",
                            xy=(best_epoch, best_auc),
                            xytext=(4, 0), textcoords="offset points",
                            fontsize=6.5, color="seagreen", va="center")

    if best_epoch is not None:
        ax.axvline(best_epoch, color="red", lw=1.5, alpha=0.9)
        ax_auc.axvline(best_epoch, color="red", lw=1.5, alpha=0.9)

    ax_auc.axhline(0.5, color="gray", ls=":", lw=0.7, alpha=0.5)
    ax_auc.set_ylim(0.35, 0.85)
    ax.set_xlim(0, max(n_epochs, 1))
    ax.tick_params(labelsize=6)
    ax_auc.tick_params(labelsize=6)


N_ROWS = len(VERSIONS) * len(DOMAINS)  # 6
N_COLS = len(KS)                        # 3

fig, axes = plt.subplots(N_ROWS, N_COLS,
                         figsize=(5 * N_COLS, 3.2 * N_ROWS), squeeze=False)

VERSION_LABELS = {"dynlora": "DynLoRA (r=6→10)", "contra": "Contra (α=0.15)"}
DOMAIN_LABELS  = {"movie": "Movie", "book": "Book", "both": "Both"}

for vi, version in enumerate(VERSIONS):
    for di, domain in enumerate(DOMAINS):
        row = vi * len(DOMAINS) + di
        for ci, K in enumerate(KS):
            ax = axes[row][ci]
            ax_auc = ax.twinx()
            plot_cell(ax, ax_auc, domain, K, SEED, version)

            # Column headers (K values) on top row only
            if row == 0:
                ax.set_title(f"K = {K}", fontsize=10, fontweight="bold")

            # Row labels
            if ci == 0:
                ax.set_ylabel(
                    f"[{VERSION_LABELS[version]}]\n{DOMAIN_LABELS[domain]}\nLoss",
                    fontsize=7.5, color="steelblue"
                )
            if ci == N_COLS - 1:
                ax_auc.set_ylabel("Val AUC", fontsize=8, color="seagreen")
            else:
                ax_auc.set_yticklabels([])

            if row == N_ROWS - 1:
                ax.set_xlabel("Epoch", fontsize=8)

# Horizontal divider between dynlora and contra sections
# Draw a line between row 2 and row 3
for ci in range(N_COLS):
    ax_top = axes[len(DOMAINS) - 1][ci]
    ax_bot = axes[len(DOMAINS)][ci]
    line = plt.Line2D(
        [ax_top.get_position().x0, ax_top.get_position().x1],
        [(ax_top.get_position().y0 + ax_bot.get_position().y1) / 2] * 2,
        transform=fig.transFigure,
        color="black", lw=1.2, ls="--", alpha=0.4
    )
    fig.add_artist(line)

leg_handles = [
    mlines.Line2D([], [], color="steelblue",  lw=1.4,          label="Train loss"),
    mlines.Line2D([], [], color="darkorange", lw=1.4, ls="--", label="Val loss"),
    mlines.Line2D([], [], color="seagreen",   lw=1.4,          label="Val AUC (right axis)"),
    mlines.Line2D([], [], color="red",        lw=1.5,          label="Best epoch (used for test)"),
]
fig.legend(handles=leg_handles, loc="upper right", fontsize=8,
           bbox_to_anchor=(1.13, 1.0), framealpha=0.9)

fig.suptitle(
    f"Training Curves — Early Stopping + LoRA Dynamic/Contrastive Learning (seed={SEED})",
    fontsize=12, fontweight="bold", y=1.01
)
plt.tight_layout()
out = os.path.join(RESULTS_DIR, "training_curves_dynlora_contra.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
