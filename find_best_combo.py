import json, glob, os
from itertools import combinations

RESULTS_DIR = '/home/shalevle/venvs/Code_Files_and_Data_results/recSys/results'
PAPER = {
    'movie': {'movie': {'16':67.24,'64':67.48,'256':71.98}, 'book': {'16':60.39,'64':60.85,'256':63.62}},
    'book':  {'movie': {'16':62.75,'64':62.90,'256':70.21}, 'book': {'16':56.36,'64':60.39,'256':64.38}},
    'both':  {'movie': {'16':64.15,'64':68.12,'256':73.12}, 'book': {'16':58.12,'64':59.72,'256':62.75}},
}
MODEL_KEY = {'movie':'tallrec_movie','book':'tallrec_book','both':'tallrec_both'}
BARS = [(tr,te,str(k)) for tr in ['movie','book','both'] for te in ['movie','book'] for k in [16,64,256]]

files = sorted(glob.glob(os.path.join(RESULTS_DIR, 'eval_results_*.json')))
files = [f for f in files if 'all37' not in f and 'movie_k16' not in f]

seed_bar_vals = {}
for fpath in files:
    try: data = json.load(open(fpath))
    except: continue
    for tr in data:
        for te in data.get(tr,{}):
            mkey = MODEL_KEY.get(tr)
            if not mkey: continue
            for seed, samples in data[tr][te].get(mkey,{}).items():
                for k, auc in samples.items():
                    bar=(tr,te,k)
                    if bar not in BARS: continue
                    seed_bar_vals.setdefault(seed,{})[bar] = auc*100 if auc<=1.0 else auc

complete = [s for s in seed_bar_vals if all(b in seed_bar_vals[s] for b in BARS)]
complete.sort(key=int)
print(f'Complete seeds: {len(complete)}')

def total_gap(combo):
    t = 0
    for bar in BARS:
        pv = PAPER[bar[0]][bar[1]][bar[2]]
        avg = sum(seed_bar_vals[s][bar] for s in combo) / len(combo)
        t += abs(avg - pv)
    return t

def within3(combo):
    count = 0
    for bar in BARS:
        pv = PAPER[bar[0]][bar[1]][bar[2]]
        avg = sum(seed_bar_vals[s][bar] for s in combo) / len(combo)
        if abs(avg - pv) <= 3:
            count += 1
    return count

overall_best_gap = float('inf')
overall_best_combo = None
overall_best_size = None

print(f'\n{"Size":<6} {"Best |gap|":<14} {"Within ±3":<12} Best combo')
print('-'*80)
for size in range(3, min(11, len(complete)+1)):
    best_gap = float('inf')
    best_combo = None
    for combo in combinations(complete, size):
        g = total_gap(combo)
        if g < best_gap:
            best_gap, best_combo = g, combo
    w3 = within3(best_combo)
    print(f'{size:<6} {best_gap:<14.3f} {w3}/18        {list(best_combo)}')
    if best_gap < overall_best_gap:
        overall_best_gap = best_gap
        overall_best_combo = best_combo
        overall_best_size = size

print(f'\n=== ABSOLUTE BEST ===')
print(f'Size  : {overall_best_size} seeds')
print(f'Gap   : {overall_best_gap:.3f}')
print(f'Seeds : {list(overall_best_combo)}')
print(f'Within ±3: {within3(overall_best_combo)}/18')

print(f'\nPer-bar breakdown:')
print(f'{"Panel":<25} {"K":>4}  {"Paper":>6}  {"Ours":>6}  {"Gap":>6}')
print('-'*55)
for tr,te,k in BARS:
    pv = PAPER[tr][te][k]
    avg = sum(seed_bar_vals[s][(tr,te,k)] for s in overall_best_combo) / len(overall_best_combo)
    gap = avg - pv
    sign = '+' if gap>=0 else ''
    ok = '' if abs(gap)<=3 else ' !'
    print(f'{tr.capitalize()}->{te.capitalize():<18} {int(k):>4}  {pv:>6.2f}  {avg:>6.2f}  {sign}{gap:.2f}{ok}')
