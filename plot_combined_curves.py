"""
plot_combined_curves.py

Training curves for the _combined runs (seed=0).
3 rows (movie/book/both) × 3 cols (K=16/64/256).

  Blue solid    : train loss
  Orange dashed : val loss
  Seagreen solid vertical   : max val AUC epoch (used for AUC checkpoint test)
  Darkorange dashed vertical: min val loss epoch (used for loss checkpoint test)

Output: results/training_curves_combined.png
"""

import json, glob, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

RESULTS_DIR = "results"
SEED = 0
KS = [16, 64, 256]
DOMAINS = ["movie", "book", "both"]
DOMAIN_LABELS = {"movie":"Movie","book":"Book","both":"Both"}


def load_state(domain, seed, K):
    d = os.path.join(RESULTS_DIR, f"tallrec_{domain}_{seed}_{K}_combined")
    ckpts = sorted(glob.glob(d+"/checkpoint-*"), key=lambda p: int(p.split("-")[-1]))
    for ckpt in reversed(ckpts):
        path = os.path.join(ckpt, "trainer_state.json")
        if os.path.exists(path):
            with open(path) as f: return json.load(f)
    return None


def parse_state(state):
    train, evals, step_to_epoch = [], [], {}
    for e in state["log_history"]:
        ep   = e.get("epoch", 0)
        step = e.get("step")
        if step is not None: step_to_epoch[step] = ep
        if "eval_auc" in e and "eval_loss" in e:
            evals.append((ep, e["eval_loss"], e["eval_auc"]))
        elif "loss" in e:
            train.append((ep, e["loss"]))
    best_step  = state.get("best_global_step")
    ep_max_auc = step_to_epoch.get(best_step)
    if ep_max_auc is None and evals:
        ep_max_auc = max(evals, key=lambda x: x[2])[0]
    ep_min_loss = min(evals, key=lambda x: x[1])[0] if evals else None
    return train, evals, ep_max_auc, ep_min_loss


def plot_cell(ax, ax_auc, domain, K, seed):
    state = load_state(domain, seed, K)
    if state is None:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes,
                ha="center", va="center", color="gray", fontsize=9)
        return
    train, evals, ep_max_auc, ep_min_loss = parse_state(state)
    n_epochs = state.get("epoch", 0)

    if train:
        ep, loss = zip(*train)
        ax.plot(ep, loss, color="steelblue", lw=1.4)
    if evals:
        e_ep  = [e[0] for e in evals]
        e_los = [e[1] for e in evals]
        e_auc = [e[2] for e in evals]
        ax.plot(e_ep, e_los, color="darkorange", lw=1.4, ls="--")
        ax_auc.plot(e_ep, e_auc, color="seagreen", lw=1.4)

    x_max = n_epochs * 1.08 if n_epochs > 0 else 10
    ax.set_xlim(0, x_max)
    ax_auc.set_xlim(0, x_max)

    if ep_min_loss is not None:
        ax.axvline(ep_min_loss, color="darkorange", lw=2.2, ls="--", alpha=0.95, zorder=9)
        ax_auc.axvline(ep_min_loss, color="darkorange", lw=2.2, ls="--", alpha=0.95, zorder=9)
        ax.text(ep_min_loss, 0.99, "ep"+str(int(ep_min_loss)),
                transform=ax.get_xaxis_transform(),
                color="darkorange", fontsize=6, ha="right", va="top", rotation=90)

    if ep_max_auc is not None:
        ax.axvline(ep_max_auc, color="seagreen", lw=2.2, ls="-", alpha=0.95, zorder=10)
        ax_auc.axvline(ep_max_auc, color="seagreen", lw=2.2, ls="-", alpha=0.95, zorder=10)
        ax.text(ep_max_auc, 0.99, "ep"+str(int(ep_max_auc)),
                transform=ax.get_xaxis_transform(),
                color="seagreen", fontsize=6, ha="left", va="top", rotation=90)

    ax_auc.axhline(0.5, color="gray", ls=":", lw=0.7, alpha=0.5)
    ax_auc.set_ylim(0.35, 0.85)
    ax.tick_params(labelsize=6)
    ax_auc.tick_params(labelsize=6)


leg_handles = [
    mlines.Line2D([],[],color="steelblue", lw=1.4,          label="Train loss"),
    mlines.Line2D([],[],color="darkorange",lw=1.4,ls="--",  label="Val loss"),
    mlines.Line2D([],[],color="seagreen",  lw=1.4,          label="Val AUC (right axis)"),
    mlines.Line2D([],[],color="seagreen",  lw=2.2,ls="-",   label="Max val AUC epoch → AUC checkpoint"),
    mlines.Line2D([],[],color="darkorange",lw=2.2,ls="--",  label="Min val loss epoch → Loss checkpoint"),
]

fig, axes = plt.subplots(len(DOMAINS), len(KS), figsize=(15, 10.5), squeeze=False)
fig.suptitle(
    f"Training Curves — Combined: DynLora r=6→10 + SimCSE α=0.05 + Early Stopping (seed={SEED})",
    fontsize=11, fontweight="bold"
)

for ri, domain in enumerate(DOMAINS):
    for ci, K in enumerate(KS):
        ax = axes[ri][ci]
        ax_auc = ax.twinx()
        plot_cell(ax, ax_auc, domain, K, SEED)
        if ri==0: ax.set_title(f"K = {K}", fontsize=10, fontweight="bold")
        if ci==0: ax.set_ylabel(DOMAIN_LABELS[domain]+" / Loss", fontsize=8, color="steelblue")
        if ci==len(KS)-1: ax_auc.set_ylabel("Val AUC", fontsize=8, color="seagreen")
        else: ax_auc.set_yticklabels([])
        if ri==len(DOMAINS)-1: ax.set_xlabel("Epoch", fontsize=8)

fig.legend(handles=leg_handles, loc="lower center", ncol=5, fontsize=7.5,
           bbox_to_anchor=(0.5,-0.02), framealpha=0.9)
plt.tight_layout(rect=[0,0.04,1,0.97])
out = os.path.join(RESULTS_DIR, "training_curves_combined.png")
plt.savefig(out, dpi=150, bbox_inches="tight")
plt.close()
print(f"Saved: {out}")


if __name__ == "__main__":
    pass
