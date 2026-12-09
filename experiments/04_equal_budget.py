"""
Experiment Group 3 — Equal-budget comparison (the primary FAIR algorithm
comparison condition, per frozen protocol Sec 6).

Measured (not estimated) budget from Group 1/2: GWO/PSO = 20,100 evals
(100 agents x 201 batches), CSA = 12,450 evals (50 agents x ~249 effective
batches, main pop + abandonment replacements). CSA's budget is the
limiting case, per protocol -- refined here from the protocol's
pre-registered ROUGH ESTIMATE of "10,000" to the ACTUAL MEASURED value of
12,450, since this is a more precise instantiation of the same
pre-specified intent ("CSA's approximate budget... as the limiting
case"), not a new post-hoc decision. This refinement is logged explicitly.

CSA itself is UNCHANGED from Group 1/2 (its budget IS the target, so its
Group-1/2 results are reused directly here, not rerun).

GWO/PSO: population size held at the thesis-inherited 100 (unchanged --
only iteration count is throttled, so this is a clean "same algorithm,
smaller budget" test, not a confound of population-size and budget
together). max_iter=124 gives (124+1)*100=12,500 evals, the closest
achievable match to CSA's 12,450 (0.4% over) -- this small residual
mismatch is reported explicitly, not hidden.

Same seeds as Group 1/2 are reused for GWO/PSO (a deliberate, disclosed
choice: a paired, same-algorithm-different-budget comparison is a valid
use of common random numbers, unlike the earlier cross-algorithm CRN
question the frozen protocol correctly ruled out in Sec 5).
"""
import json
import time
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import model as M
from src.algorithms.gwo import gwo
from src.algorithms.pso import pso
from src.ledger import log_entry

MAX_ITER_EQUAL = 124   # gives 12,500 evals for 100-agent GWO/PSO
POP = 100
PENALTY = 10_000.0
OBJECTIVE_VARIANT = "B"
N_RUNS = 30

bnds = M.bounds()


def run():
    with open(os.path.join(os.path.dirname(__file__), "..", "results",
                            "confirmatory_seed_table.json")) as f:
        seed_table = json.load(f)

    rows = []
    t_start = time.time()
    for algo_name, algo_fn in [("GWO", gwo), ("PSO", pso)]:
        for h in range(24):
            for run_idx in range(N_RUNS):
                seed = seed_table[f"{algo_name}_h{h+1}_r{run_idx}"]

                def fb(Ps, h=h):
                    return M.penalized_fitness_batch(Ps, h, variant=OBJECTIVE_VARIANT,
                                                      penalty_factor=PENALTY)

                t0 = time.time()
                best_P, best_fit, info = algo_fn(fb, bnds, n_agents=POP,
                                                  max_iter=MAX_ITER_EQUAL, seed=seed)
                runtime = time.time() - t0
                mismatch = M.power_balance_violation(best_P, h)
                bviol = M.bound_violation(best_P)
                n_evals = POP * (MAX_ITER_EQUAL + 1)
                rows.append(dict(
                    algorithm=algo_name, hour=h + 1, run=run_idx, seed=seed,
                    best_cost=best_fit, n_fitness_evals=n_evals,
                    n_iterations=MAX_ITER_EQUAL,
                    convergence_iter=info["convergence_iter"],
                    runtime_s=runtime, mismatch=mismatch, bound_violation=bviol,
                    feasible=bool(abs(mismatch) < 1e-3 and bviol < 1e-6),
                ))
    elapsed = time.time() - t_start
    df_new = pd.DataFrame(rows)

    # Reuse CSA's Group 1/2 results directly (its budget IS the target).
    df_orig = pd.read_csv(os.path.join(os.path.dirname(__file__), "..", "results",
                                        "confirmatory_original_budget.csv"))
    df_csa = df_orig[df_orig.algorithm == "CSA"][
        ["algorithm", "hour", "run", "seed", "best_cost", "n_fitness_evals",
         "n_iterations", "convergence_iter", "runtime_s", "mismatch",
         "bound_violation", "feasible"]
    ].copy()

    df_all = pd.concat([df_new, df_csa], ignore_index=True)
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    df_all.to_csv(os.path.join(out_dir, "equal_budget_comparison.csv"), index=False)

    log_entry(
        experiment_id="GroupC_equal_budget_comparison",
        algorithms_rerun=["GWO", "PSO"], algorithm_reused=["CSA"],
        gwo_pso_max_iter=MAX_ITER_EQUAL, gwo_pso_pop=POP,
        target_budget_evals=12450, achieved_gwo_pso_evals=POP * (MAX_ITER_EQUAL + 1),
        csa_evals_reference=12450,
        note="Budget target refined from protocol's rough estimate (10,000) to "
             "measured CSA value (12,450); GWO/PSO reuse Group1/2 seeds (paired "
             "same-algorithm comparison, disclosed CRN use).",
        objective_variant=OBJECTIVE_VARIANT, total_runtime_s=elapsed, status="completed",
    )
    print(f"Done. {len(df_all)} rows total (incl. reused CSA), elapsed {elapsed:.1f}s")
    print(df_all.groupby("algorithm")["n_fitness_evals"].mean())
    return df_all


if __name__ == "__main__":
    run()
