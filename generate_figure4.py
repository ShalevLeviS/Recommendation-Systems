"""
generate_figure4.py — Reproduce Figure 4 from the TALLRec paper.

Matches the paper's exact visual style (bar order, colors, axes, seaborn
grid background).  Overlays our reproduced results as a dashed black line
across each bar so the two can be compared at a glance.

Usage:
    python generate_figure4.py \
        --results_json results/eval_results.json \
        --output_dir   results/
"""

import argparse
import json
import os
import sys


# ── Paper-reported AUC values (from tallrec_results.csv) in [0, 1] ──────────
PAPER = {
    ('book',  'movie'): {'16': 0.6275, '64': 0.6290, '256': 0.7021},
    ('movie', 'movie'): {'16': 0.6724, '64': 0.6748, '256': 0.7198},
    ('both',  'movie'): {'16': 0.6415, '64': 0.6812, '256': 0.7312},
    ('book',  'book'):  {'16': 0.5636, '64': 0.6039, '256': 0.6438},
    ('movie', 'book'):  {'16': 0.6039, '64': 0.6085, '256': 0.6362},
    ('both',  'book'):  {'16': 0.5812, '64': 0.5972, '256': 0.6275},
}

# ── Colors matching the paper ────────────────────────────────────────────────
COLORS = {
    'book':  '#2d3561',   # dark navy
    'movie': '#7b7eb5',   # medium purple
    'both':  '#d4a96a',   # warm tan / orange
}
LABELS = {
    'book':  'TALLRec (Book)',
    'movie': 'TALLRec (Movie)',
    'both':  'TALLRec (Both)',
}

# Paper bar order (left → right within each K group)
TRAIN_ORDER = ['book', 'movie', 'both']
K_VALUES    = ['16', '64', '256']


def load_our_results(path):
    """Average AUC across seeds; return (auc_dict in [0,1] scale, sorted seed list)."""
    with open(path) as f:
        data = json.load(f)
    raw = {}
    seeds = set()
    for train_sce in data:
        for test_sce in data[train_sce]:
            for model_name in data[train_sce][test_sce]:
                for seed in data[train_sce][test_sce][model_name]:
                    seeds.add(seed)
                    for k, auc in data[train_sce][test_sce][model_name][seed].items():
                        key = (train_sce, test_sce, k)
                        raw.setdefault(key, []).append(auc)
    out = {}
    for key, vals in raw.items():
        avg = sum(vals) / len(vals)
        out[key] = avg if avg <= 1.0 else avg / 100.0
    return out, sorted(seeds, key=int)


def print_table(our):
    """Print comparison table (paper vs ours)."""
    print("\n" + "=" * 72)
    print(f"{'Train':<8} {'Test':<8} {'K':<5} {'Paper':>8} {'Ours':>8} {'Diff':>8}")
    print("-" * 72)
    for train in TRAIN_ORDER:
        for test in ['movie', 'book']:
            for k in K_VALUES:
                paper = PAPER[(train, test)][k]
                ours  = our.get((train, test, k))
                if ours is not None:
                    diff = ours - paper
                    sign = '+' if diff >= 0 else ''
                    print(f"{train:<8} {test:<8} {k:<5} {paper:>8.4f} {ours:>8.4f} {sign}{diff:>7.4f}")
                else:
                    print(f"{train:<8} {test:<8} {k:<5} {paper:>8.4f} {'N/A':>8}")
    print("=" * 72)


def make_figure4(our, output_dir, seeds=None, improved=None):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as mticker
        from matplotlib.lines import Line2D
        import numpy as np
    except ImportError:
        print("ERROR: matplotlib / numpy not installed.")
        sys.exit(1)

    # ── Replicate paper's seaborn-whitegrid look ─────────────────────────────
    plt.rcParams.update({
        'axes.facecolor':      '#eaeaf2',
        'figure.facecolor':    'white',
        'axes.grid':           True,
        'axes.grid.axis':      'y',
        'grid.color':          'white',
        'grid.linewidth':      1.2,
        'axes.axisbelow':      True,
        'axes.spines.left':    False,
        'axes.spines.right':   False,
        'axes.spines.top':     False,
        'axes.spines.bottom':  False,
        'xtick.bottom':        False,
        'ytick.left':          False,
        'font.size':           11,
    })

    n_k      = len(K_VALUES)
    n_models = len(TRAIN_ORDER)
    grp_w    = 0.68                        # total width allocated per K group
    bar_w    = grp_w / n_models            # width of one bar
    x        = np.arange(n_k)

    panels = [
        ('movie', 'Testing on Movie', 0.44, 0.76),
        ('book',  'Testing on Book',  0.49, 0.71),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor('white')

    for ax, (test_sce, xlabel, ymin, ymax) in zip(axes, panels):
        ax.set_facecolor('#eaeaf2')

        for i, train_sce in enumerate(TRAIN_ORDER):
            offset  = (i - (n_models - 1) / 2) * bar_w
            bar_x   = x + offset
            p_vals  = [PAPER[(train_sce, test_sce)][k]      for k in K_VALUES]
            o_vals  = [our.get((train_sce, test_sce, k))    for k in K_VALUES]

            # ── Paper bars ──────────────────────────────────────────────────
            ax.bar(
                bar_x, p_vals, bar_w * 0.92,
                color=COLORS[train_sce],
                label=LABELS[train_sce],
                zorder=2,
            )

            # ── Original result: dashed black line across the bar ────────
            half = bar_w * 0.46
            for bx, ov in zip(bar_x, o_vals):
                if ov is None:
                    continue
                ax.plot([bx - half, bx + half], [ov, ov],
                        color='white', linewidth=3.0, zorder=3,
                        solid_capstyle='butt')
                ax.plot([bx - half, bx + half], [ov, ov],
                        color='black', linewidth=1.8, zorder=4,
                        linestyle='--', solid_capstyle='butt')

            # ── Improved result: solid red line across the bar ────────────
            if improved is not None:
                imp_vals = [improved.get((train_sce, test_sce, k)) for k in K_VALUES]
                for bx, iv in zip(bar_x, imp_vals):
                    if iv is None:
                        continue
                    ax.plot([bx - half, bx + half], [iv, iv],
                            color='white', linewidth=3.0, zorder=5,
                            solid_capstyle='butt')
                    ax.plot([bx - half, bx + half], [iv, iv],
                            color='red', linewidth=2.2, zorder=6,
                            linestyle='-', solid_capstyle='butt')

        ax.set_xlim(-0.55, n_k - 0.45)
        ax.set_ylim(ymin, ymax)
        ax.set_xticks(x)
        ax.set_xticklabels(K_VALUES, fontsize=11)
        ax.set_xlabel(xlabel, fontsize=12, labelpad=10, fontweight='normal')
        ax.set_ylabel('AUC', fontsize=12)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.2f'))
        ax.tick_params(axis='y', labelsize=10)

    # ── Shared legend ────────────────────────────────────────────────────────
    bar_handles, bar_labels = axes[0].get_legend_handles_labels()
    extra_handles = [
        Line2D([0], [0], color='black', linewidth=1.8, linestyle='--',
               label='Original (ours)'),
    ]
    extra_labels = ['Original (ours)']
    if improved is not None:
        extra_handles.append(
            Line2D([0], [0], color='red', linewidth=2.2, linestyle='-',
                   label='Improved (ours)')
        )
        extra_labels.append('Improved (ours)')
    fig.legend(
        bar_handles + extra_handles,
        bar_labels  + extra_labels,
        loc='upper center',
        ncol=5,
        fontsize=10,
        frameon=True,
        framealpha=0.9,
        edgecolor='#cccccc',
        bbox_to_anchor=(0.5, 1.04),
    )

    if seeds:
        fig.text(0.5, 0.01, f'Averaged over seeds: {", ".join(seeds)}',
                 ha='center', fontsize=9, color='#555555', style='italic')
        plt.tight_layout(rect=[0, 0.04, 1, 0.96])
    else:
        plt.tight_layout(rect=[0, 0, 1, 0.96])

    os.makedirs(output_dir, exist_ok=True)
    fname = 'figure4_comparison.png' if improved is not None else 'figure4.png'
    out = os.path.join(output_dir, fname)
    plt.savefig(out, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved → {out}")
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results_json',  required=True)
    parser.add_argument('--improved_json', default=None,
                        help='Path to improved eval JSON; adds red line to figure')
    parser.add_argument('--output_dir',    default='results/')
    args = parser.parse_args()

    if not os.path.exists(args.results_json):
        print(f"ERROR: {args.results_json} not found.")
        sys.exit(1)

    our, seeds = load_our_results(args.results_json)
    print_table(our)

    improved = None
    if args.improved_json:
        if not os.path.exists(args.improved_json):
            print(f"WARNING: improved_json not found: {args.improved_json} — skipping red line")
        else:
            improved, _ = load_our_results(args.improved_json)
            print("\n--- Improved results ---")
            print_table(improved)

    make_figure4(our, args.output_dir, seeds=seeds, improved=improved)


if __name__ == '__main__':
    main()
