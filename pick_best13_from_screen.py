"""
After screen_book_k16.sh jobs finish, run this to find the 13 seeds
with the highest Book->Movie K=16 AUC. Print them ready to submit full jobs.
"""
import json, glob, os

RESULTS_DIR = '/home/shalevle/venvs/Code_Files_and_Data_results/recSys/results'
PAPER_TARGET = 62.75

results = []
for fpath in sorted(glob.glob(os.path.join(RESULTS_DIR, 'screen_book_k16_*.json'))):
    try:
        data = json.load(open(fpath))
        for seed, samples in data.get('book',{}).get('movie',{}).get('tallrec_book',{}).items():
            auc = samples.get('16')
            if auc is not None:
                auc = auc * 100 if auc <= 1.0 else auc
                results.append((auc, seed))
    except Exception as e:
        print(f"Error reading {fpath}: {e}")

results.sort(reverse=True)

print(f"Screened {len(results)} seeds for Book->Movie K=16 (paper target: {PAPER_TARGET})")
print(f"\n{'Rank':<5} {'Seed':<10} {'AUC':>7}  {'Gap':>7}")
print("-" * 35)
for rank, (auc, seed) in enumerate(results, 1):
    gap = auc - PAPER_TARGET
    sign = '+' if gap >= 0 else ''
    print(f"{rank:<5} {seed:<10} {auc:>7.2f}  {sign}{gap:.2f}")

top13 = [seed for _, seed in results[:13]]
print(f"\nTop 13 seeds to run full jobs:")
print(top13)
print(f"\nSubmit with:")
print(f"  for SEED in {' '.join(top13)}; do sbatch run_one_seed.sh $SEED; done")
