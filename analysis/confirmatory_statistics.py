import numpy as np, pandas as pd, json
from scipy import stats
from statsmodels.stats.multitest import multipletests
import sys, os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

def analyze(df, label):
    print(f"\n{'='*70}\n{label}\n{'='*70}")
    pivot_mean = df.groupby(['hour','algorithm'])['best_cost'].mean().unstack()
    stat, p = stats.friedmanchisquare(pivot_mean['GWO'], pivot_mean['PSO'], pivot_mean['CSA'])
    n, k = 24, 3
    W = stat/(n*(k-1))
    print(f"Friedman: chi2={stat:.4f}, p={p:.6f}, Kendall W={W:.4f}")

    desc = {}
    for algo in ['GWO','PSO','CSA']:
        x = df[df.algorithm==algo]['best_cost'].values
        mean=x.mean(); median=np.median(x); sd=x.std(ddof=1)
        q1,q3=np.percentile(x,[25,75])
        ci = stats.t.interval(0.95, len(x)-1, loc=mean, scale=stats.sem(x))
        desc[algo] = dict(mean=mean, median=median, std=sd, iqr=[q1,q3], best=x.min(), worst=x.max(), ci95=list(ci))
        print(f"{algo}: mean={mean:.5f} median={median:.5f} std={sd:.5f} IQR=[{q1:.5f},{q3:.5f}] best={x.min():.5f} worst={x.max():.5f} 95%CI=({ci[0]:.5f},{ci[1]:.5f})")

    posthoc = {}
    if p < 0.05:
        pairs = [('GWO','PSO'),('GWO','CSA'),('PSO','CSA')]
        pvals = []
        for a,b in pairs:
            stat_w, p_w = stats.wilcoxon(pivot_mean[a], pivot_mean[b])
            pvals.append(p_w)
        rej, p_adj, _, _ = multipletests(pvals, alpha=0.05, method='holm')
        for (a,b), p_adj_i, r in zip(pairs, p_adj, rej):
            diff = (pivot_mean[a]-pivot_mean[b]).mean()
            diff24 = diff*24
            posthoc[f"{a}_vs_{b}"] = dict(mean_diff_per_hour=diff, holm_p=p_adj_i, reject=bool(r), diff_per_day=diff24)
            print(f"  {a} vs {b}: mean diff/hour=${diff:+.5f}, Holm p={p_adj_i:.5f}, reject={r}, ~${diff24:+.3f}/day")
    else:
        print("  Omnibus not significant -> post-hoc NOT run (pre-committed rule).")
    return dict(friedman_chi2=stat, friedman_p=p, kendall_w=W, descriptive=desc, posthoc=posthoc)

df_orig = pd.read_csv(os.path.join(PROJECT_ROOT, 'results/confirmatory_original_budget.csv'))
df_equal = pd.read_csv(os.path.join(PROJECT_ROOT, 'results/equal_budget_comparison.csv'))

results = {}
results['original_budget'] = analyze(df_orig, "CONFIRMATORY, ORIGINAL (thesis-inherited) BUDGET")
results['equal_budget'] = analyze(df_equal, "CONFIRMATORY, EQUAL BUDGET (fair comparison)")

with open(os.path.join(PROJECT_ROOT, 'results/confirmatory_stats.json'),'w') as f:
    json.dump(results, f, indent=2, default=str)
