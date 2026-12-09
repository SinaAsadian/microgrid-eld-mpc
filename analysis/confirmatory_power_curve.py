import numpy as np, pandas as pd, json
from scipy import stats
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

df = pd.read_csv(os.path.join(PROJECT_ROOT, 'results/confirmatory_original_budget.csv'))
pivot = df.groupby(['hour','algorithm'])['best_cost'].agg(list).unstack()

rng = np.random.default_rng(2026081299)  # fresh seed for bootstrap resampling itself
power_results = {}
for N in [5, 10, 15, 20, 25, 30]:
    sig_count = 0
    n_boot = 300
    for b in range(n_boot):
        means = {'GWO': [], 'PSO': [], 'CSA': []}
        for h in range(1, 25):
            for algo in ['GWO','PSO','CSA']:
                vals = np.array(pivot.loc[h, algo])
                sample = rng.choice(vals, size=N, replace=False)
                means[algo].append(sample.mean())
        stat, p = stats.friedmanchisquare(means['GWO'], means['PSO'], means['CSA'])
        if p < 0.05:
            sig_count += 1
    power = sig_count/n_boot
    power_results[N] = power
    print(f'N={N:2d}: CONFIRMATORY empirical power = {power:.3f}')

with open(os.path.join(PROJECT_ROOT, 'results/confirmatory_power_curve.json'),'w') as f:
    json.dump(power_results, f, indent=2)
