import numpy as np, json
from scipy import stats
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

with open(os.path.join(PROJECT_ROOT, 'results/scenario_C_full_n100.json')) as f:
    data = json.load(f)

for level in ["1","2"]:
    arr = np.array([r['total_cost'] for r in data[level]])
    mismatch = np.array([r['max_mismatch'] for r in data[level]])
    mean = arr.mean(); sd = arr.std(ddof=1)
    ci = stats.t.interval(0.95, len(arr)-1, loc=mean, scale=stats.sem(arr))
    halfwidth = (ci[1]-ci[0])/2
    print(f"Level {level}: mean=${mean:.2f}, 95% CI=({ci[0]:.2f},{ci[1]:.2f}), half-width=${halfwidth:.2f}")
    print(f"  Max hourly mismatch across draws: mean={mismatch.mean():.4f} MW, max={mismatch.max():.4f} MW")
    print(f"  Fraction of draws with total_cost < 2x baseline (954.6): {(arr < 2*954.6).mean():.2%}")
    print(f"  Fraction of draws with total_cost < baseline+50 (~1000): {(arr < 1004.6).mean():.2%}")

# perfect foresight baseline for comparison
with open(os.path.join(PROJECT_ROOT, 'results/scenario_B_mpc_perfect_foresight.json')) as f:
    b = json.load(f)
print(f"\nPerfect-foresight MPC baseline (Scenario B): mean=${b['mean']:.4f}")

# Static ELD confirmatory baseline (GWO best, original budget)
import pandas as pd
df = pd.read_csv(os.path.join(PROJECT_ROOT, 'results/confirmatory_original_budget.csv'))
gwo_best_total = df[df.algorithm=='GWO'].groupby('hour')['best_cost'].min().sum()
print(f"Static ELD (GWO, confirmatory, best-of-30 per hour) total: ${gwo_best_total:.4f}")
