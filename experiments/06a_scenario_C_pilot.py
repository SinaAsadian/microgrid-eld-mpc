import numpy as np, json, time
import sys, os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from src.mpc_imperfect import mpc_dispatch_imperfect
from src.ledger import log_entry

MASTER_SEED = 20260812
SCENARIO_C_SEED_BASE = MASTER_SEED + 2_000_000
rng = np.random.default_rng(SCENARIO_C_SEED_BASE)

N_PILOT = 20
pilot_results = {1: [], 2: []}
t0 = time.time()
for level in [1, 2]:
    for i in range(N_PILOT):
        seed = int(rng.integers(0, 2**31-1))
        res = mpc_dispatch_imperfect(level=level, Np=3, pop=150, max_iter=250, seed=seed)
        pilot_results[level].append(dict(seed=seed, total_cost=res['total_realized_cost'],
                                          max_mismatch=res['max_abs_mismatch']))
    elapsed = time.time()-t0
    arr = np.array([r['total_cost'] for r in pilot_results[level]])
    print(f"Level {level} pilot (n={N_PILOT}): mean={arr.mean():.4f}, std={arr.std(ddof=1):.4f}, elapsed_so_far={elapsed:.1f}s")

with open(os.path.join(PROJECT_ROOT, 'results/scenario_C_pilot.json'),'w') as f:
    json.dump(pilot_results, f, indent=2)
