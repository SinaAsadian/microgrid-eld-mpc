import numpy as np, json, time
import sys, os
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
from src.mpc_imperfect import mpc_dispatch_imperfect
from src.ledger import log_entry

MASTER_SEED = 20260812
SCENARIO_C_CONTINUATION_SEED = MASTER_SEED + 2_500_000  # documented continuation, disclosed
rng = np.random.default_rng(SCENARIO_C_CONTINUATION_SEED)

with open(os.path.join(PROJECT_ROOT, 'results/scenario_C_pilot.json')) as f:
    pilot = json.load(f)

N_ADDITIONAL = 80  # to reach N=100 total per level (20 pilot + 80 continuation)
full_results = {"1": list(pilot["1"]), "2": list(pilot["2"])}

t0 = time.time()
for level in [1, 2]:
    for i in range(N_ADDITIONAL):
        seed = int(rng.integers(0, 2**31-1))
        res = mpc_dispatch_imperfect(level=level, Np=3, pop=150, max_iter=250, seed=seed)
        full_results[str(level)].append(dict(seed=seed, total_cost=res['total_realized_cost'],
                                              max_mismatch=res['max_abs_mismatch']))
    elapsed = time.time()-t0
    arr = np.array([r['total_cost'] for r in full_results[str(level)]])
    print(f"Level {level} FULL (n={len(arr)}): mean={arr.mean():.4f}, std={arr.std(ddof=1):.4f}, "
          f"median={np.median(arr):.4f}, min={arr.min():.4f}, max={arr.max():.4f}, elapsed={elapsed:.1f}s")

with open(os.path.join(PROJECT_ROOT, 'results/scenario_C_full_n100.json'),'w') as f:
    json.dump(full_results, f, indent=2)

log_entry(experiment_id="GroupF_ScenarioC_MPC_imperfect_foresight", 
          pilot_seed_base=MASTER_SEED+2_000_000, continuation_seed_base=SCENARIO_C_CONTINUATION_SEED,
          n_per_level=100, levels=[1,2], objective_variant='B', total_runtime_s=elapsed,
          note="N=100 achieved as pilot(20)+continuation(80), two documented seed bases",
          status="completed")
print(f"Total elapsed: {elapsed:.1f}s")
