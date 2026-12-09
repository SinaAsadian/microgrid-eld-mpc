"""
Experiment 1 — Static 24h ELD, reproducing thesis Tables 3.8-3.13.

Runs GWO/PSO/CSA with the EXACT hyperparameters from Table 3.6 (100/100/50
agents, 200 iterations, penalty=10,000), 10 independent runs each (matching
what Table 3.6 actually specifies, not the "30-50" mentioned in Sec 2.5.6),
for BOTH objective variants
A (full cost) and B (dispatchable-only), with EXPLICIT, RECORDED seeds.

Output: results/static_eld_variantA.csv, results/static_eld_variantB.csv,
        results/static_eld_summary.json
"""
import json
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import data as D, model as M
from src.algorithms.gwo import gwo
from src.algorithms.pso import pso
from src.algorithms.csa import csa

N_RUNS = 10          # Table 3.6 — [ORIGINAL]
MAX_ITER = 200       # Table 3.6 — [ORIGINAL]
POP = {"GWO": 100, "PSO": 100, "CSA": 50}  # Table 3.6 — [ORIGINAL]
PENALTY = 10_000.0   # Table 3.6 — [ORIGINAL]
MASTER_SEED = 20250725  # [ASSUMPTION -- not specified anywhere in thesis;
                          # recorded here explicitly for reproducibility]

ALGOS = {"GWO": gwo, "PSO": pso, "CSA": csa}
bnds = M.bounds()

rng_master = np.random.default_rng(MASTER_SEED)
# Draw a distinct, recorded seed for every (algo, hour, run) combination so
# runs are independent but fully reproducible.
seed_table = {}


def get_seed(algo, hour, run):
    key = (algo, hour, run)
    if key not in seed_table:
        seed_table[key] = int(rng_master.integers(0, 2**31 - 1))
    return seed_table[key]


def run_variant(variant: str):
    rows = []
    for algo_name, algo_fn in ALGOS.items():
        for h in range(24):
            costs = []
            for run in range(N_RUNS):
                seed = get_seed(algo_name, h, run)

                def fitness_batch(Ps, h=h, variant=variant):
                    return M.penalized_fitness_batch(Ps, h, variant=variant,
                                                      penalty_factor=PENALTY)

                _, best_fit, _ = algo_fn(fitness_batch, bnds, n_agents=POP[algo_name],
                                          max_iter=MAX_ITER, seed=seed)
                costs.append(best_fit)
            costs = np.array(costs)
            rows.append(dict(
                algorithm=algo_name, hour=h + 1, variant=variant,
                best=costs.min(), average=costs.mean(), worst=costs.max(),
                std=costs.std(ddof=0),
            ))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    os.makedirs(os.path.join(os.path.dirname(__file__), "..", "results"), exist_ok=True)
    summary = {}
    for variant in ["A", "B"]:
        print(f"\n=== Running static ELD, objective Variant {variant} ===")
        df = run_variant(variant)
        out_path = os.path.join(os.path.dirname(__file__), "..", "results",
                                 f"static_eld_variant{variant}.csv")
        df.to_csv(out_path, index=False)

        totals = df.groupby("algorithm").agg(
            total_best=("best", "sum"),
            total_average=("average", "sum"),
            total_worst=("worst", "sum"),
        ).reset_index()
        print(totals.to_string(index=False))
        summary[variant] = totals.set_index("algorithm").to_dict(orient="index")

    with open(os.path.join(os.path.dirname(__file__), "..", "results",
                            "static_eld_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(os.path.dirname(__file__), "..", "results",
                            "seed_table.json"), "w") as f:
        json.dump({f"{k[0]}_h{k[1]}_r{k[2]}": v for k, v in seed_table.items()},
                   f, indent=2)

    print("\nSaved: results/static_eld_variantA.csv, static_eld_variantB.csv,")
    print("       static_eld_summary.json, seed_table.json")
