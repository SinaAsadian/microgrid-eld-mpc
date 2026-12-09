import numpy as np, json, time
import sys, os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from src.mpc import mpc_dispatch
from src.ledger import log_entry

# Continuing the master seed derivation: documented offset from 20260812
MASTER_SEED = 20260812
SCENARIO_B_SEED_BASE = MASTER_SEED + 1_000_000
rng = np.random.default_rng(SCENARIO_B_SEED_BASE)
N_SEEDS = 30  # extended from N=5 to N=30, matching the standard used elsewhere in the confirmatory protocol

rows = []
t0 = time.time()
for i in range(N_SEEDS):
    seed = int(rng.integers(0, 2**31-1))
    _, _, total = mpc_dispatch(Np=3, pop=150, max_iter=250, variant='B', seed=seed)
    rows.append(dict(seed=seed, total_cost=total))
    print(f"Scenario B seed={seed} total={total:.4f}")
elapsed = time.time()-t0

arr = np.array([r['total_cost'] for r in rows])
result = dict(rows=rows, mean=float(arr.mean()), std=float(arr.std(ddof=1)), min=float(arr.min()), max=float(arr.max()))
with open(os.path.join(PROJECT_ROOT, 'results/scenario_B_mpc_perfect_foresight.json'),'w') as f:
    json.dump(result, f, indent=2)

log_entry(experiment_id="GroupF_ScenarioB_MPC_perfect_foresight", master_seed=SCENARIO_B_SEED_BASE,
          n_seeds=N_SEEDS, objective_variant='B', total_runtime_s=elapsed, status="completed",
          result_mean=result['mean'], result_std=result['std'])
print(f"\nMean={result['mean']:.4f}, std={result['std']:.4f}, elapsed={elapsed:.1f}s")
