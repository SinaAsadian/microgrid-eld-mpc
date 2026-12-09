import numpy as np, json, time
import sys, os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from src.mpc_recourse import mpc_dispatch_recourse
from src.ledger import log_entry

MASTER_SEED = 20260812
CORRECTED_SEED_BASE = MASTER_SEED + 3_000_000  # new, documented, distinct block
rng = np.random.default_rng(CORRECTED_SEED_BASE)

N_PILOT = 10  # small pilot first, given the strong prior that variance will be ~0
pilot = {1: [], 2: []}
t0 = time.time()
for level in [1, 2]:
    for i in range(N_PILOT):
        seed = int(rng.integers(0, 2**31-1))
        res = mpc_dispatch_recourse(level=level, Np=3, pop=150, max_iter=250, seed=seed)
        pilot[level].append(dict(seed=seed, total_cost=res['total_realized_cost'],
                                  all_feasible=res['all_feasible'],
                                  max_imbalance_before_recourse=res['max_abs_imbalance_before_recourse']))
    elapsed = time.time()-t0
    arr = np.array([r['total_cost'] for r in pilot[level]])
    imb = np.array([r['max_imbalance_before_recourse'] for r in pilot[level]])
    print(f"Level {level} pilot (n={N_PILOT}): mean=${arr.mean():.6f}, std=${arr.std(ddof=1):.6f}, "
          f"min=${arr.min():.6f}, max=${arr.max():.6f}")
    print(f"   imbalance-before-recourse (max/hour): mean={imb.mean():.4f} MW, max={imb.max():.4f} MW, "
          f"all_feasible={all(r['all_feasible'] for r in pilot[level])}, elapsed_so_far={elapsed:.1f}s")
