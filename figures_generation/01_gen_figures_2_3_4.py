import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, pandas as pd, json
import sys, os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

plt.rcParams.update({'font.size': 10, 'figure.dpi': 150})
OUT = os.path.join(PROJECT_ROOT, 'figures_output')
os.makedirs(OUT, exist_ok=True)

# ---------- Figure 2: Algorithm cost distributions under N=30 (confirmatory, original budget) ----------
df = pd.read_csv(os.path.join(PROJECT_ROOT, 'results', 'confirmatory_original_budget.csv'))
fig, ax = plt.subplots(figsize=(6,4))
data = [df[df.algorithm==a]['best_cost'].values for a in ['GWO','PSO','CSA']]
bp = ax.boxplot(data, tick_labels=['GWO','PSO','CSA'], patch_artist=True, showmeans=True)
for patch, color in zip(bp['boxes'], ['#6699CC','#66CC99','#CC6666']):
    patch.set_facecolor(color); patch.set_alpha(0.7)
ax.set_ylabel('Hourly best cost ($)')
ax.set_title('Fig. 2 — Per-hour cost distributions, N=30 confirmatory runs\n(original evaluation budget, pooled across 24 hours x 30 runs)')
plt.tight_layout()
plt.savefig(f'{OUT}/fig2_cost_distributions.png')
plt.close()

# ---------- Figure 3: Power vs number of runs ----------
with open(os.path.join(PROJECT_ROOT, 'results', 'confirmatory_power_curve.json')) as f:
    conf_power = json.load(f)
# exploratory power values (from exploratory-phase, hardcoded from the exploratory run's printed output)
explor_power = {5:0.207, 10:0.717, 15:0.947, 20:0.997, 25:1.000, 30:1.000}
Ns = sorted(int(k) for k in conf_power.keys())
fig, ax = plt.subplots(figsize=(6,4))
ax.plot(Ns, [explor_power[n] for n in Ns], 'o--', label='Exploratory (exploratory-phase, W=0.349)', color='gray')
ax.plot(Ns, [conf_power[str(n)] for n in Ns], 's-', label='Confirmatory (this study, W=0.465)', color='#CC6666')
ax.axhline(0.8, color='black', linestyle=':', linewidth=1, label='Conventional 80% power threshold')
ax.set_xlabel('N (independent runs per hour)')
ax.set_ylabel('Empirical statistical power')
ax.set_title('Fig. 3 — Bootstrap power curve: Friedman test detecting\nthe algorithm ranking, by sample size')
ax.legend(fontsize=8)
ax.set_ylim(0,1.05)
plt.tight_layout()
plt.savefig(f'{OUT}/fig3_power_curve.png')
plt.close()

# ---------- Figure 4: Original-budget vs near-equalized-budget comparison ----------
df_eq = pd.read_csv(os.path.join(PROJECT_ROOT, 'results', 'equal_budget_comparison.csv'))
with open(os.path.join(PROJECT_ROOT, 'results', 'confirmatory_stats.json')) as f:
    stats_j = json.load(f)
algos = ['GWO','PSO','CSA']
orig_means = [stats_j['original_budget']['descriptive'][a]['mean'] for a in algos]
orig_ci = [stats_j['original_budget']['descriptive'][a]['ci95'] for a in algos]
eq_means = [stats_j['equal_budget']['descriptive'][a]['mean'] for a in algos]
eq_ci = [stats_j['equal_budget']['descriptive'][a]['ci95'] for a in algos]

fig, ax = plt.subplots(figsize=(6.5,4))
x = np.arange(3)
w = 0.35
orig_err = [[m-c[0] for m,c in zip(orig_means,orig_ci)], [c[1]-m for m,c in zip(orig_means,orig_ci)]]
eq_err = [[m-c[0] for m,c in zip(eq_means,eq_ci)], [c[1]-m for m,c in zip(eq_means,eq_ci)]]
ax.bar(x-w/2, orig_means, w, yerr=orig_err, label='Original budget (20,100/20,100/12,450 evals)', color='#6699CC', capsize=4)
ax.bar(x+w/2, eq_means, w, yerr=eq_err, label='Near-equalized budget (~12,500/12,500/12,450 evals)', color='#CC6666', capsize=4)
ax.set_xticks(x); ax.set_xticklabels(algos)
ax.set_ylabel('Mean per-hour cost ($), 95% CI')
ax.set_ylim(39.70, 39.80)
ax.set_title('Fig. 4 — Original vs. near-equalized evaluation-budget comparison\n(GWO-vs-PSO distinction changes; CSA advantage persists)')
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f'{OUT}/fig4_budget_comparison.png')
plt.close()

print("Figures 2,3,4 done")
