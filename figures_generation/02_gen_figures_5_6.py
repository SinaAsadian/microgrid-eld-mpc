import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np, json
import sys, os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from src import model as M
from src.algorithms.gwo import gwo
from src.algorithms.pso import pso
from src.algorithms.csa import csa
from src.mpc import mpc_dispatch
from src.mpc_recourse import _slsqp_recourse

plt.rcParams.update({'font.size': 10, 'figure.dpi': 150})
OUT = os.path.join(PROJECT_ROOT, 'figures_output')
os.makedirs(OUT, exist_ok=True)

# ---------- Figure 5: Convergence behavior (representative single run, hour 1, illustrative only) ----------
bnds = M.bounds()
def fb(Ps): return M.penalized_fitness_batch(Ps, 0, variant='B', penalty_factor=10000.0)
_, _, info_g = gwo(fb, bnds, n_agents=100, max_iter=200, seed=42)
_, _, info_p = pso(fb, bnds, n_agents=100, max_iter=200, seed=42)
_, _, info_c = csa(fb, bnds, n_agents=50, max_iter=200, seed=42)

fig, ax = plt.subplots(figsize=(6,4))
ax.plot(info_g['history'], label='GWO', color='#6699CC')
ax.plot(info_p['history'], label='PSO', color='#66CC99')
ax.plot(info_c['history'], label='CSA', color='#CC6666')
ax.set_xlabel('Iteration')
ax.set_ylabel('Best fitness (hour 1, illustrative single run)')
ax.set_title('Fig. 5 — Representative convergence behavior\n(single seeded run per algorithm, hour 1; not a statistical claim)')
ax.legend()
plt.tight_layout()
plt.savefig(f'{OUT}/fig5_convergence.png')
plt.close()

# ---------- Figure 6: Perfect-foresight static vs MPC dispatch profiles ----------
# Static: exact SLSQP optimum per hour (deterministic reference)
static_dispatch = np.array([_slsqp_recourse(M.net_demand(h))[0] for h in range(24)])
# MPC: one representative seeded perfect-foresight run
mpc_disp, mpc_hourly_cost, mpc_total = mpc_dispatch(Np=3, pop=150, max_iter=250, variant='B', seed=123456)

hours = np.arange(1,25)
fig, axes = plt.subplots(2,1, figsize=(7,6), sharex=True)
labels = ['CHP','Diesel','Gas']
colors = ['#6699CC','#66CC99','#CC6666']
bottom = np.zeros(24)
for i,(lab,col) in enumerate(zip(labels,colors)):
    axes[0].bar(hours, static_dispatch[:,i], bottom=bottom, label=lab, color=col)
    bottom += static_dispatch[:,i]
axes[0].set_title('Static optimal dispatch (SLSQP reference, deterministic)')
axes[0].set_ylabel('MW')
axes[0].legend(fontsize=8, loc='upper right')

bottom = np.zeros(24)
for i,(lab,col) in enumerate(zip(labels,colors)):
    axes[1].bar(hours, mpc_disp[:,i], bottom=bottom, label=lab, color=col)
    bottom += mpc_disp[:,i]
axes[1].set_title('MPC dispatch, perfect foresight (representative seeded run)')
axes[1].set_ylabel('MW'); axes[1].set_xlabel('Hour')
fig.suptitle('Fig. 6 — Static vs. perfect-foresight MPC dispatch profiles', y=1.00)
plt.tight_layout()
plt.savefig(f'{OUT}/fig6_dispatch_profiles.png')
plt.close()

print("Figures 5,6 done. MPC total cost (this run):", mpc_total)
