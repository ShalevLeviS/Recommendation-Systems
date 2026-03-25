"""
plot_training_history.py
------------------------
Generates 3 PNGs (one per version: original, v1 improve, v2 improve).

Each PNG: 3 rows (movie / book / both) x 3 cols (K=16 / 64 / 256)
Each cell: train loss (blue, left axis) | val loss (orange, left axis)
           | val AUC (green, right axis)

Data sources
  Original  : trainer_state.json in checkpoint dirs, seed=0
  v1 improve: parse SLURM log tallrec_seed_15295945.out,  seed=0
  v2 improve: trainer_state.json in checkpoint dirs, seed=123
              (seed=123 is the only seed with all 9 combos complete for v2)

Output
  results/training_history_original.png
  results/training_history_v1.png
  results/training_history_v2.png
"""

import re
import os
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.lines as mlines

RESULTS = '/home/shalevle/venvs/Code_Files_and_Data_results/recSys/results'
LOGS    = '/home/shalevle/venvs/Code_Files_and_Data_results/recSys/logs'

MODELS = ['movie', 'book', 'both']
KS     = [16, 64, 256]

# ── Helpers ───────────────────────────────────────────────────────────────────

def _empty():
    return dict(train=[], evals=[])


def _find_checkpoint(model_dir):
    """Return path to the checkpoint dir inside model_dir (there is exactly 1)."""
    if not os.path.isdir(model_dir):
        return None
    for entry in sorted(os.listdir(model_dir)):
        if entry.startswith('checkpoint-'):
            return os.path.join(model_dir, entry)
    return None


# ── Loader: trainer_state.json ────────────────────────────────────────────────

def load_trainer_state(model_dir):
    """Parse trainer_state.json from the checkpoint inside model_dir.

    Returns:
        train      : list of (epoch, train_loss)
        evals      : list of (epoch, eval_loss, eval_auc)
        best_epoch : epoch of the best checkpoint (used for test eval), or None
    """
    ckpt = _find_checkpoint(model_dir)
    if ckpt is None:
        return [], [], None
    path = os.path.join(ckpt, 'trainer_state.json')
    if not os.path.exists(path):
        return [], [], None
    with open(path) as f:
        state = json.load(f)
    train, evals = [], []
    step_to_epoch = {}
    for entry in state['log_history']:
        step = entry.get('step')
        epoch = entry.get('epoch')
        if step is not None and epoch is not None:
            step_to_epoch[step] = epoch
        if 'eval_auc' in entry:
            evals.append((entry['epoch'], entry['eval_loss'], entry['eval_auc']))
        elif 'loss' in entry:
            train.append((entry['epoch'], entry['loss']))

    best_step = state.get('best_global_step')
    best_epoch = step_to_epoch.get(best_step)
    # Fallback: find epoch of max eval_auc in log_history
    if best_epoch is None and evals:
        best_epoch = max(evals, key=lambda e: e[2])[0]
    return train, evals, best_epoch


def load_from_dirs(seed, suffix=''):
    """Load all 9 (model x K) training histories from trainer_state.json files.

    suffix: '' for original, '_improve' for v2.
    Returns: {model: {k: {train, evals, best_epoch}}}
    """
    data = {m: {} for m in MODELS}
    for model in MODELS:
        for k in KS:
            name = f'tallrec_{model}_{seed}_{k}{suffix}'
            model_dir = os.path.join(RESULTS, name)
            train, evals, best_epoch = load_trainer_state(model_dir)
            data[model][k] = dict(train=train, evals=evals, best_epoch=best_epoch)
    return data


# ── Loader: v1 SLURM log ──────────────────────────────────────────────────────

def load_v1_from_log(log_path):
    """Parse v1 training metrics from a SLURM .out log file.

    Log format:
        ===== SEED=0 | K=64 =====
        ===== Training Movie (seed=0, K=64) =====
        {'loss': 1.23, ..., 'epoch': 8.0}
        {'eval_loss': 0.9, 'eval_auc': 0.57, ..., 'epoch': 10.0}
        ...

    Returns: {model: {k: {train, evals}}}
    """
    data = {m: {k: _empty() for k in KS} for m in MODELS}
    if not os.path.exists(log_path):
        print(f'  WARNING: v1 log not found: {log_path}')
        return data

    current_k = None
    current_model = None

    with open(log_path) as f:
        for line in f:
            # Detect K from section headers
            if 'K=' in line and ('SEED=' in line or 'Training ' in line):
                m = re.search(r'K=(\d+)', line)
                if m:
                    k = int(m.group(1))
                    if k in KS:
                        current_k = k

            # Detect model (only "Training X" headers, not "X training done")
            if re.search(r'Training Movie', line) and 'done' not in line and 'SKIP' not in line:
                current_model = 'movie'
            elif re.search(r'Training Book', line) and 'done' not in line and 'SKIP' not in line:
                current_model = 'book'
            elif re.search(r'Training Both', line) and 'done' not in line and 'SKIP' not in line:
                current_model = 'both'

            if current_k is None or current_model is None:
                continue
            store = data[current_model][current_k]

            # Train loss line: {'loss': X, ..., 'epoch': Y}
            m = re.search(r"'loss':\s*([\d.]+).*?'epoch':\s*([\d.]+)", line)
            if m and 'eval_loss' not in line:
                store['train'].append((float(m.group(2)), float(m.group(1))))

            # Eval line: {'eval_loss': X, 'eval_auc': Y, ..., 'epoch': Z}
            m = re.search(
                r"'eval_loss':\s*([\d.]+).*?'eval_auc':\s*([\d.]+).*?'epoch':\s*([\d.]+)", line)
            if m:
                store['evals'].append((float(m.group(3)), float(m.group(1)), float(m.group(2))))

    # For v1: best_epoch = epoch of peak val AUC (no trainer_state.json available)
    for model in MODELS:
        for k in KS:
            evals = data[model][k]['evals']
            if evals:
                data[model][k]['best_epoch'] = max(evals, key=lambda e: e[2])[0]
            else:
                data[model][k]['best_epoch'] = None

    return data


# ── Plotting ──────────────────────────────────────────────────────────────────

TRAIN_COLOR = 'steelblue'
VAL_LOSS_COLOR = 'darkorange'
VAL_AUC_COLOR = 'forestgreen'


def _plot_cell(ax, train, evals, best_epoch=None):
    """Populate one subplot cell with train/val curves.

    best_epoch: if provided, draws a red vertical line marking the checkpoint
                actually used for test evaluation (load_best_model_at_end).
    """
    ax2 = ax.twinx()

    if train:
        epochs, losses = zip(*train)
        ax.plot(epochs, losses, color=TRAIN_COLOR, lw=1.3, alpha=0.85)

    if evals:
        epochs, val_losses, val_aucs = zip(*evals)
        ax.plot(epochs, val_losses, color=VAL_LOSS_COLOR, lw=1.4,
                ls='--', alpha=0.9)
        ax2.plot(epochs, val_aucs, color=VAL_AUC_COLOR, lw=1.4,
                 alpha=0.9)
        ax2.axhline(0.5, color='gray', ls=':', lw=0.7, alpha=0.5)
        ax2.set_ylim(0.3, 0.88)

    # Red vertical line = epoch used for test (best checkpoint)
    if best_epoch is not None:
        ax.axvline(best_epoch, color='red', lw=1.4, ls='-', alpha=0.85,
                   label=f'Test epoch ({best_epoch:.0f})')
        ax2.axvline(best_epoch, color='red', lw=1.4, ls='-', alpha=0.85)

    if not train and not evals:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                transform=ax.transAxes, fontsize=8, color='gray')

    ax.tick_params(axis='y', labelsize=5, colors=TRAIN_COLOR)
    ax.tick_params(axis='x', labelsize=5)
    ax2.tick_params(labelsize=5, colors=VAL_AUC_COLOR)
    ax2.spines['right'].set_edgecolor(VAL_AUC_COLOR)

    return ax2


def make_figure(data, title, seed_label, out_path):
    """Create and save a 3x3 training-history figure.

    data: {model: {k: {train: [...], evals: [...]}}}
    """
    fig, axes = plt.subplots(3, 3, figsize=(14, 10))
    fig.suptitle(title, fontsize=11, fontweight='bold', y=1.02)

    # Column headers (K values)
    for ci, k in enumerate(KS):
        axes[0, ci].set_title(f'K = {k}', fontsize=9, fontweight='bold',
                               color='#333333', pad=8)

    for ri, model in enumerate(MODELS):
        for ci, k in enumerate(KS):
            ax = axes[ri, ci]
            d = data[model][k]
            ax2 = _plot_cell(ax, d['train'], d['evals'], d.get('best_epoch'))

            # Row label
            if ci == 0:
                ax.set_ylabel(f'{model}\nLoss', fontsize=7,
                              color=TRAIN_COLOR, labelpad=3)
            # Right axis label only on last column
            if ci == 2:
                ax2.set_ylabel('Val AUC', fontsize=7,
                               color=VAL_AUC_COLOR, labelpad=3)
            else:
                ax2.set_yticklabels([])

            if ri == 2:
                ax.set_xlabel('Epoch', fontsize=7)

    # Global legend
    leg_handles = [
        mlines.Line2D([], [], color=TRAIN_COLOR,   lw=1.3, label='Train loss'),
        mlines.Line2D([], [], color=VAL_LOSS_COLOR, lw=1.4, ls='--', label='Val loss'),
        mlines.Line2D([], [], color=VAL_AUC_COLOR,  lw=1.4, label='Val AUC (right axis)'),
        mlines.Line2D([], [], color='red',          lw=1.4, label='Best epoch (used for test)'),
    ]
    fig.legend(handles=leg_handles, loc='upper right', fontsize=9,
               bbox_to_anchor=(1.13, 1.01), framealpha=0.9)

    fig.text(0.5, -0.01, seed_label, ha='center', fontsize=9,
             style='italic', color='#555555')

    plt.tight_layout(rect=[0, 0, 1, 1])
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'Saved: {out_path}')


# ── Main ──────────────────────────────────────────────────────────────────────

def print_summary(name, data):
    print(f'\n  {name}:')
    for model in MODELS:
        for k in KS:
            d = data[model][k]
            print(f'    {model:5s} K={k:3d}: {len(d["train"]):3d} train pts, '
                  f'{len(d["evals"]):3d} eval pts')


def main():
    print('Loading original (seed=0) from trainer_state.json...')
    orig_data = load_from_dirs(seed=0, suffix='')

    print('Loading v1 (seed=0) from SLURM log...')
    v1_data = load_v1_from_log(
        os.path.join(LOGS, 'tallrec_seed_15295945.out'))

    print('Loading v2 (seed=123) from trainer_state.json...')
    v2_data = load_from_dirs(seed=123, suffix='_improve')

    make_figure(
        orig_data,
        title='Training History — Original baseline',
        seed_label='Seed = 0  |  Blue: train loss  |  Orange dashed: val loss  |  Green: val AUC (right axis)',
        out_path=os.path.join(RESULTS, 'training_history_original.png'),
    )

    make_figure(
        v1_data,
        title='Training History — v1 Improve: Supervised NT-Xent contrastive loss',
        seed_label='Seed = 0  |  Blue: train loss  |  Orange dashed: val loss  |  Green: val AUC (right axis)',
        out_path=os.path.join(RESULTS, 'training_history_v1.png'),
    )

    make_figure(
        v2_data,
        title='Training History — v2 Improve: SimCSE (dropout augmentation) + layer-varying LoRA',
        seed_label='Seed = 123  |  Blue: train loss  |  Orange dashed: val loss  |  Green: val AUC (right axis)',
        out_path=os.path.join(RESULTS, 'training_history_v2.png'),
    )

    print('\nData availability summary:')
    print_summary('Original (seed=0)', orig_data)
    print_summary('v1 (seed=0)',        v1_data)
    print_summary('v2 (seed=123)',      v2_data)


if __name__ == '__main__':
    main()
