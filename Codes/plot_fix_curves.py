"""
plot_fix_curves.py — Training curves for the _fix runs (seed=0).

3 rows (movie/book/both) x 3 cols (K=16/64/256).
Each cell:
  - Blue solid   : train loss (left axis)
  - Orange dashed: val loss   (left axis)
  - Green        : val AUC    (right axis)
  - Red vertical : best epoch = checkpoint actually used for test evaluation

Output: results/training_curves_fix.png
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


def load_state(domain, seed, K):
    """Prefer fix2 over fix (fix2 = corrected epoch-warmup, used for K=64)."""
    for suffix in ("fix2", "fix"):
        adapter_dir = os.path.join(RESULTS_DIR, f"tallrec_{domain}_{seed}_{K}_{suffix}")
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


def plot_cell(ax, ax_auc, domain, K, seed):
    state = load_state(domain, seed, K)  # auto-prefers fix2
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
        best_auc = max(e_auc)
        ax_auc.scatter([best_epoch], [best_auc], color="seagreen", s=35, zorder=5)
        ax_auc.annotate(f"{best_auc*100:.1f}%",
                        xy=(best_epoch, best_auc),
                        xytext=(4, 0), textcoords="offset points",
                        fontsize=6.5, color="seagreen", va="center")

    # Red vertical line = epoch used for test
    if best_epoch is not None:
        ax.axvline(best_epoch, color="red", lw=1.5, alpha=0.9)
        ax_auc.axvline(best_epoch, color="red", lw=1.5, alpha=0.9)

    ax_auc.axhline(0.5, color="gray", ls=":", lw=0.7, alpha=0.5)
    ax_auc.set_ylim(0.35, 0.85)
    ax.set_xlim(0, max(n_epochs, 1))
    ax.tick_params(labelsize=6)
    ax_auc.tick_params(labelsize=6)


fig, axes = plt.subplots(len(DOMAINS), len(KS),
                         figsize=(5 * len(KS), 3.5 * len(DOMAINS)), squeeze=False)

for ri, domain in enumerate(DOMAINS):
    for ci, K in enumerate(KS):
        ax = axes[ri][ci]
        ax_auc = ax.twinx()
        plot_cell(ax, ax_auc, domain, K, SEED)

        if ri == 0:
            ax.set_title(f"K = {K}", fontsize=10, fontweight="bold")
        if ci == 0:
            ax.set_ylabel(f"{domain.capitalize()}\nLoss", fontsize=8, color="steelblue")
        if ci == len(KS) - 1:
            ax_auc.set_ylabel("Val AUC", fontsize=8, color="seagreen")
        else:
            ax_auc.set_yticklabels([])
        if ri == len(DOMAINS) - 1:
            ax.set_xlabel("Epoch", fontsize=8)

leg_handles = [
    mlines.Line2D([], [], color="steelblue",  lw=1.4,               label="Train loss"),
    mlines.Line2D([], [], color="darkorange", lw=1.4, ls="--",      label="Val loss"),
    mlines.Line2D([], [], color="seagreen",   lw=1.4,               label="Val AUC (right axis)"),
    mlines.Line2D([], [], color="red",        lw=1.5,               label="Best epoch (used for test)"),
]
fig.legend(handles=leg_handles, loc="upper right", fontsize=8,
           bbox_to_anchor=(1.13, 1.0), framealpha=0.9)

fig.suptitle(f"Fix Training Curves (seed={SEED})", fontsize=12, fontweight="bold", y=1.01)
plt.tight_layout()
out = os.path.join(RESULTS_DIR, "training_curves_fix.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")
