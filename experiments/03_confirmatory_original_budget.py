"""
Experiment Groups 1 & 2 — Confirmatory stochastic optimization, original budget.

Frozen protocol compliance:
- Master seed: 20260812 (fresh, independent of all exploratory-phase exploratory seeds)
- Seed generation order: algorithm (GWO,PSO,CSA) -> hour (1..24) -> run (0..29), fixed
- N = 30 independent runs per algorithm per hourly problem
- Objective: LOCKED to Variant B (dispatchable-only) for every method, per protocol Sec 12
- Parameters: thesis-inherited (Table 3.6): GWO/PSO 100 agents x 200 iter (20,000 evals),
  CSA 50 agents x 200 iter (~10,000-12,500 evals, exact count logged)
- No parameter changes after seeing results.
"""
import json
import time
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import data as D, model as M
from src.algorithms.gwo import gwo
from src.algorithms.pso import pso
from src.algorithms.csa import csa
from src.ledger import log_entry

MASTER_SEED = 20260812          # [FROZEN] fresh, independent of exploratory-phase
N_RUNS = 30                     # [FROZEN]
MAX_ITER = 200                  # [FROZEN, thesis Table 3.6, original budget]
POP = {"GWO": 100, "PSO": 100, "CSA": 50}   # [FROZEN, thesis Table 3.6]
PENALTY = 10_000.0              # [FROZEN, thesis Table 3.6]
OBJECTIVE_VARIANT = "B"         # [FROZEN, protocol Sec 12]

ALGOS = {"GWO": gwo, "PSO": pso, "CSA": csa}
bnds = M.bounds()

# Instrumented fitness counter (per run) to record exact evaluation budget.
class CountedBatchFitness:
    def __init__(self, hour):
        self.hour = hour
        self.n_calls = 0
        self.n_evals = 0

    def __call__(self, Ps):
        self.n_calls += 1
        self.n_evals += Ps.shape[0]
        return M.penalized_fitness_batch(Ps, self.hour, variant=OBJECTIVE_VARIANT,
                                          penalty_factor=PENALTY)


def run():
    rng_master = np.random.default_rng(MASTER_SEED)
    seed_table = {}

    def get_seed(algo, hour, run):
        key = f"{algo}_h{hour}_r{run}"
        if key not in seed_table:
            seed_table[key] = int(rng_master.integers(0, 2**31 - 1))
        return seed_table[key]

    rows = []
    t_start_all = time.time()
    for algo_name in ["GWO", "PSO", "CSA"]:   # [FROZEN order]
        algo_fn = ALGOS[algo_name]
        for h in range(24):                    # [FROZEN order]
            for run_idx in range(N_RUNS):       # [FROZEN order]
                seed = get_seed(algo_name, h + 1, run_idx)
                fb = CountedBatchFitness(h)
                t0 = time.time()
                best_P, best_fit, info = algo_fn(fb, bnds, n_agents=POP[algo_name],
                                                  max_iter=MAX_ITER, seed=seed)
                runtime = time.time() - t0

                mismatch = M.power_balance_violation(best_P, h)
                bviol = M.bound_violation(best_P)
                rows.append(dict(
                    algorithm=algo_name, hour=h + 1, run=run_idx, seed=seed,
                    best_cost=best_fit, dispatch=list(np.round(best_P, 6)),
                    n_fitness_evals=fb.n_evals, n_iterations=MAX_ITER,
                    convergence_iter=info["convergence_iter"],
                    runtime_s=runtime, mismatch=mismatch, bound_violation=bviol,
                    feasible=bool(abs(mismatch) < 1e-3 and bviol < 1e-6),
                ))

    elapsed = time.time() - t_start_all
    df = pd.DataFrame(rows)
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "confirmatory_original_budget.csv"), index=False)
    with open(os.path.join(out_dir, "confirmatory_seed_table.json"), "w") as f:
        json.dump(seed_table, f, indent=2)

    log_entry(
        experiment_id="GroupA_confirmatory_original_budget",
        master_seed=MASTER_SEED, n_runs=N_RUNS,
        algorithms=list(ALGOS.keys()), algorithm_params=POP,
        max_iter=MAX_ITER, penalty_factor=PENALTY,
        objective_variant=OBJECTIVE_VARIANT,
        dataset_version="thesis_tables_2.1_3.1-3.5_v1",
        total_runtime_s=elapsed, n_total_optimizer_calls=len(rows),
        status="completed",
    )
    print(f"Done. {len(rows)} runs, elapsed {elapsed:.1f}s")
    print(df.groupby("algorithm")["n_fitness_evals"].mean())
    return df


if __name__ == "__main__":
    run()
