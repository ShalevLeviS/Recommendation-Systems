"""
plot_training_curves.py
-----------------------
Training curves (train loss, val loss, val AUC) for seed=0, all K values
and models, comparing Original vs v1 improve vs v2 improve.

Layout: rows = versions (Original, v1, v2)
        cols = K values (16, 64, 256)
Each cell = 3x3 mini-grid of models (movie, book, both)
→ produces one 3×3 figure where each subplot covers one version × K,
  with 3 curves per model overlaid.

Actually simpler: 3 rows (model) × 3 cols (K), 3 line styles per version.
"""
import re, os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np

LOGS = '/home/shalevle/venvs/Code_Files_and_Data_results/recSys/logs'
OUT  = '/home/shalevle/venvs/Code_Files_and_Data_results/recSys/results/training_curves_v1v2.png'

# Log sources — (label, log_file, is_per_k_format)
# is_per_k_format=False  → run_one_seed.sh style: one file has all K values
# is_per_k_format=True   → run_seed_k.sh style: one file per K
SOURCES = {
    'original': {
        'log': f'{LOGS}/tallrec_seed_15207508.out',   # full scratch run, all K, seed=0
        'per_k': False,
    },
    'v1': {
        'log': f'{LOGS}/tallrec_seed_15295945.out',   # v1 improve, all K, seed=0
        'per_k': False,
    },
    'v2': {
        'logs': {
            16:  f'{LOGS}/tallrec_sk_15309305.out',   # v2 K=16 seed=0 done
            64:  f'{LOGS}/tallrec_sk_15309306.out',   # v2 K=64 seed=0 done
            256: f'{LOGS}/tallrec_sk_15313328.out',   # v2 K=256 seed=0 (running)
        },
        'per_k': True,
    },
}

MODELS = ['movie', 'book', 'both']
KS     = [16, 64, 256]

def parse_log_file(path):
    """
    Parse one log file. Returns:
      {k: {model: {train_epoch, train_loss, eval_epoch, eval_loss, eval_auc}}}
    For per_k files, k is inferred from the filename content.
    """
    if not os.path.exists(path):
        return {}

    result = {}
    current_k = None
    current_model = None

    with open(path) as f:
        for line in f:
            # Detect K value from section headers like "===== SEED=0 | K=64 ====="
            # or "===== Training Movie (seed=0, K=64) ====="
            if 'K=' in line and ('SEED=' in line or 'Training ' in line or 'K=16' in line or 'K=64' in line or 'K=256' in line):
                m = re.search(r'K=(\d+)', line)
                if m:
                    new_k = int(m.group(1))
                    if new_k in (16, 64, 256):
                        current_k = new_k
                        if current_k not in result:
                            result[current_k] = {}

            # Detect model
            if re.search(r'Training Movie', line) and 'done' not in line and 'SKIP' not in line:
                current_model = 'movie'
                if current_k is not None:
                    result.setdefault(current_k, {})[current_model] = \
                        dict(train_epoch=[], train_loss=[], eval_epoch=[], eval_loss=[], eval_auc=[])
            elif re.search(r'Training Book', line) and 'done' not in line and 'SKIP' not in line:
                current_model = 'book'
                if current_k is not None:
                    result.setdefault(current_k, {})[current_model] = \
                        dict(train_epoch=[], train_loss=[], eval_epoch=[], eval_loss=[], eval_auc=[])
            elif re.search(r'Training Both', line) and 'done' not in line and 'SKIP' not in line:
                current_model = 'both'
                if current_k is not None:
                    result.setdefault(current_k, {})[current_model] = \
                        dict(train_epoch=[], train_loss=[], eval_epoch=[], eval_loss=[], eval_auc=[])

            if current_k is None or current_model is None:
                continue
            store = result[current_k].get(current_model)
            if store is None:
                continue

            # Training step loss
            m = re.search(r"'loss':\s*([\d.]+).*?'epoch':\s*([\d.]+)", line)
            if m and 'eval_loss' not in line:
                store['train_loss'].append(float(m.group(1)))
                store['train_epoch'].append(float(m.group(2)))

            # Eval metrics
            m = re.search(r"'eval_loss':\s*([\d.]+).*?'eval_auc':\s*([\d.]+).*?'epoch':\s*([\d.]+)", line)
            if m:
                store['eval_loss'].append(float(m.group(1)))
                store['eval_auc'].append(float(m.group(2)))
                store['eval_epoch'].append(float(m.group(3)))

    return result


def load_all():
    data = {}
    for version, cfg in SOURCES.items():
        data[version] = {}
        if not cfg['per_k']:
            parsed = parse_log_file(cfg['log'])
            data[version] = parsed
        else:
            for k, logpath in cfg['logs'].items():
                parsed = parse_log_file(logpath)
                # per-K file: k is either directly keyed or embedded
                if k in parsed:
                    data[version][k] = parsed[k]
                elif parsed:
                    # take first key (should be the right K)
                    data[version][k] = list(parsed.values())[0]
    return data


VERSION_STYLE = {
    'original': dict(color='steelblue',   ls='-',  lw=1.6, label='Original'),
    'v1':       dict(color='darkorange',  ls='--', lw=1.4, label='v1 (sup. NT-Xent)'),
    'v2':       dict(color='green',       ls='-',  lw=1.4, label='v2 (SimCSE)'),
}

def smooth(arr, window=5):
    if len(arr) < window:
        return arr
    w = np.ones(window) / window
    return np.convolve(arr, w, mode='valid')


def plot_cell(ax, all_data, model, k, metric):
    """metric: 'eval_auc' or 'eval_loss' or 'train_loss'"""
    ax.set_title(f'K={k} | {model}', fontsize=8, fontweight='bold', pad=3)
    has_data = False
    for version, style in VERSION_STYLE.items():
        store = all_data.get(version, {}).get(k, {}).get(model)
        if not store:
            continue
        if metric == 'train_loss':
            x = store['train_epoch']
            y = store['train_loss']
        elif metric == 'eval_loss':
            x = store['eval_epoch']
            y = store['eval_loss']
        else:  # eval_auc
            x = store['eval_epoch']
            y = store['eval_auc']
        if not x:
            continue
        has_data = True
        sx = x[4:] if len(x) > 8 else x
        sy = smooth(y, 5) if len(y) > 8 else y
        ax.plot(sx, sy, color=style['color'], linestyle=style['ls'],
                linewidth=style['lw'], label=style['label'], alpha=0.9)

    if not has_data:
        ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                transform=ax.transAxes, fontsize=7, color='gray')
    ax.tick_params(labelsize=6)
    if metric == 'eval_auc':
        ax.axhline(0.5, color='gray', ls=':', lw=0.7, alpha=0.5)
        ax.set_ylim(0.38, 0.82)


def main():
    all_data = load_all()

    # Figure: 3 rows × 3 cols per metric panel, stacked vertically
    # Panel 1: Eval AUC (most important)
    # Panel 2: Eval loss (overfitting check)
    # Panel 3: Train loss
    metrics = [
        ('eval_auc',   'Val AUC',        True),
        ('eval_loss',  'Val Loss',        False),
        ('train_loss', 'Train Loss',      False),
    ]

    fig = plt.figure(figsize=(14, 13))
    fig.suptitle('Training curves — Seed=0 | Original vs v1 vs v2 Improve\n'
                 'Row groups: Val AUC / Val Loss / Train Loss',
                 fontsize=11, fontweight='bold', y=0.99)

    n_metrics = len(metrics)
    outer = gridspec.GridSpec(n_metrics, 1, figure=fig, hspace=0.55)

    for mi, (metric, metric_label, add_legend) in enumerate(metrics):
        inner = gridspec.GridSpecFromSubplotSpec(
            3, 3, subplot_spec=outer[mi], hspace=0.5, wspace=0.35)

        # Panel label on left
        fig.text(0.005, 1 - (mi + 0.5) / n_metrics,
                 metric_label, va='center', ha='left', fontsize=9,
                 fontweight='bold', rotation=90)

        for row, model in enumerate(MODELS):
            for col, k in enumerate(KS):
                ax = fig.add_subplot(inner[row, col])
                plot_cell(ax, all_data, model, k, metric)

                if col == 0:
                    ax.set_ylabel(f'{model}\n{metric_label}', fontsize=7)
                if row == 2:
                    ax.set_xlabel('Epoch', fontsize=7)
                if add_legend and row == 0 and col == 2:
                    ax.legend(fontsize=6, loc='lower right')

    # Column headers (K values)
    for col, k in enumerate(KS):
        fig.text(0.19 + col * 0.27, 0.975, f'K = {k}',
                 ha='center', fontsize=10, fontweight='bold',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='#dde8f5'))

    plt.savefig(OUT, dpi=150, bbox_inches='tight')
    print(f'Saved: {OUT}')
    # Print data availability summary
    print('\nData availability:')
    for version in ['original', 'v1', 'v2']:
        for k in KS:
            for model in MODELS:
                store = all_data.get(version, {}).get(k, {}).get(model, {})
                n_eval = len(store.get('eval_auc', []))
                print(f'  {version:8s} K={k:3d} {model:5s}: {n_eval} eval points')


if __name__ == '__main__':
    main()
