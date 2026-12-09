import matplotlib
import os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, json

plt.rcParams.update({'font.size': 10, 'figure.dpi': 150})
OUT = os.path.join(PROJECT_ROOT, 'figures_output')
os.makedirs(OUT, exist_ok=True)

with open(os.path.join(PROJECT_ROOT, 'results/scenario_C_full_n100.json')) as f:
    orig = json.load(f)
with open(os.path.join(PROJECT_ROOT, 'results/scenario_C_corrected_recourse_n100.json')) as f:
    corr = json.load(f)
with open(os.path.join(PROJECT_ROOT, 'results/scenario_B_mpc_perfect_foresight.json')) as f:
    baseline = json.load(f)

fig, ax = plt.subplots(figsize=(7,4.5))
positions = [1,2,4,5]
data = [
    [r['total_cost'] for r in orig['1']],
    [r['total_cost'] for r in orig['2']],
    [r['total_cost'] for r in corr['1']],
    [r['total_cost'] for r in corr['2']],
]
bp = ax.boxplot(data, positions=positions, widths=0.7, patch_artist=True, showmeans=True)
colors = ['#CC6666','#994444','#66AACC','#4488AA']
for patch,c in zip(bp['boxes'], colors):
    patch.set_facecolor(c); patch.set_alpha(0.75)
ax.axhline(baseline['mean'], color='black', linestyle='--', linewidth=1,
           label=f"Perfect-foresight MPC baseline (${baseline['mean']:.2f})")
ax.set_xticks(positions)
ax.set_xticklabels(['Penalty\nLevel 1', 'Penalty\nLevel 2', 'Recourse\nLevel 1', 'Recourse\nLevel 2'])
ax.set_ylabel('Total 24h realized cost ($)')
ax.set_title('Fig. 7 — Numerical-Penalty Sensitivity Experiment vs.\nCorrected Physical-Recourse result (n=100 draws/level)')
ax.legend(fontsize=8)
ax.text(0.02, 0.98, 'Penalty results: NOT an economic finding\n(see Numerical-Penalty Sensitivity Experiment label)',
        transform=ax.transAxes, fontsize=7, va='top', style='italic', color='#883333')
plt.tight_layout()
plt.savefig(f'{OUT}/fig7_penalty_vs_recourse.png')
plt.close()
print("Figure 7 done")

# Figure 1: simple system schematic (block diagram)
fig, ax = plt.subplots(figsize=(7,4.5))
ax.axis('off')
boxes = {
    'Load\n(Table 3.2)': (0.05, 0.6, 0.18, 0.15),
    'Solar PV\n(Table 3.3)': (0.05, 0.4, 0.18, 0.15),
    'Wind\n(Table 3.4)': (0.05, 0.2, 0.18, 0.15),
    'Battery\n(fixed schedule,\nTable 3.5)': (0.05, 0.0, 0.18, 0.15),
    'Net demand\nD(t)': (0.38, 0.35, 0.2, 0.25),
    'CHP (P1)': (0.72, 0.7, 0.2, 0.13),
    'Diesel (P2)': (0.72, 0.45, 0.2, 0.13),
    'Gas (P3)': (0.72, 0.2, 0.2, 0.13),
}
for label,(x,y,w,h) in boxes.items():
    ax.add_patch(plt.Rectangle((x,y), w, h, fill=True, facecolor='#DDEEFF', edgecolor='black'))
    ax.text(x+w/2, y+h/2, label, ha='center', va='center', fontsize=8)
for src in ['Load\n(Table 3.2)','Solar PV\n(Table 3.3)','Wind\n(Table 3.4)','Battery\n(fixed schedule,\nTable 3.5)']:
    sx,sy,sw,sh = boxes[src]
    tx,ty,tw,th = boxes['Net demand\nD(t)']
    ax.annotate('', xy=(tx, ty+th/2), xytext=(sx+sw, sy+sh/2),
                arrowprops=dict(arrowstyle='->', color='gray'))
tx,ty,tw,th = boxes['Net demand\nD(t)']
for dst in ['CHP (P1)','Diesel (P2)','Gas (P3)']:
    dx,dy,dw,dh = boxes[dst]
    ax.annotate('', xy=(dx, dy+dh/2), xytext=(tx+tw, ty+th/2),
                arrowprops=dict(arrowstyle='->', color='black'))
ax.text(0.5, 0.95, 'Fig. 1 — Reconstructed islanded microgrid: exogenous load/renewables/battery\ndetermine net demand D(t), met each hour by three dispatchable thermal units',
        ha='center', fontsize=9)
ax.set_xlim(0,1); ax.set_ylim(-0.05,1)
plt.tight_layout()
plt.savefig(f'{OUT}/fig1_system_schematic.png')
plt.close()
print("Figure 1 done")
