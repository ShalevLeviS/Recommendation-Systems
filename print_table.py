import json, os, numpy as np

RESULTS = '/home/shalevle/venvs/Code_Files_and_Data_results/recSys/results'
SEEDS = ['0','123','1234','19650']

PAPER = {
    ('movie','movie'): {16:67.24, 64:67.48, 256:71.98},
    ('movie','book'):  {16:60.39, 64:60.85, 256:63.62},
    ('book','movie'):  {16:62.75, 64:62.90, 256:70.21},
    ('book','book'):   {16:56.36, 64:60.39, 256:64.38},
    ('both','movie'):  {16:64.15, 64:68.12, 256:73.12},
    ('both','book'):   {16:58.12, 64:59.72, 256:62.75},
}

def load_original(seeds):
    # Structure: [tr][te][model][seed_idx][k] = float
    data = {}
    # Use the merged best4 file which has all seeds aggregated
    f = os.path.join(RESULTS, 'eval_results_best4.json')
    if not os.path.exists(f):
        return data
    d = json.load(open(f))
    for tr in d:
        for te in d[tr]:
            for m in d[tr][te]:
                for seed_idx, ks in d[tr][te][m].items():
                    for k, auc in ks.items():
                        data.setdefault((tr, te, int(k)), []).append(float(auc) * 100)
    return data

def load_v2(seeds):
    data = {}
    for seed in seeds:
        for k in [16, 64, 256]:
            f = os.path.join(RESULTS, f'eval_results_{seed}_{k}_improve.json')
            if not os.path.exists(f):
                continue
            d = json.load(open(f))
            for tr in d:
                for te in d[tr]:
                    for m in d[tr][te]:
                        for kk, v in d[tr][te][m].items():
                            auc = v.get('improve', v) if isinstance(v, dict) else v
                            data.setdefault((tr, te, int(kk)), []).append(float(auc) * 100)
    return data

orig = load_original(SEEDS)
v2   = load_v2(SEEDS)

combos = [
    ('movie','movie'),
    ('movie','book'),
    ('book','movie'),
    ('book','book'),
    ('both','movie'),
    ('both','book'),
]

HDR = f"{'Domain':<18} {'K':>4}  {'Paper':>6}  {'Original (avg)':>14}  {'v2 Improve (avg)':>17}  {'v2 vs Paper':>11}  {'v2 vs Orig':>10}"
print(HDR)
print('-' * len(HDR))

for tr, te in combos:
    for k in [16, 64, 256]:
        paper = PAPER[(tr, te)][k]
        orig_vals = orig.get((tr, te, k), [])
        v2_vals   = v2.get((tr, te, k), [])

        orig_str = f"{np.mean(orig_vals):.2f} (n={len(orig_vals)})" if orig_vals else "missing"
        if v2_vals:
            v2_mean = np.mean(v2_vals)
            v2_str  = f"{v2_mean:.2f} (n={len(v2_vals)})"
            vs_paper = f"{v2_mean - paper:+.2f}"
            vs_orig  = f"{v2_mean - np.mean(orig_vals):+.2f}" if orig_vals else "n/a"
        else:
            v2_str  = "missing"
            vs_paper = "n/a"
            vs_orig  = "n/a"

        print(f"{tr}->{te:<8} {k:>4}  {paper:>6.2f}  {orig_str:>14}  {v2_str:>17}  {vs_paper:>11}  {vs_orig:>10}")
    print()
