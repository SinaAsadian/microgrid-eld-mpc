import json
import numpy as np
import pandas as pd
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.mpc import mpc_dispatch

MASTER_SEED = 20250726
N_SEEDS = 5  # kept small: MPC is much more expensive per run than static ELD

if __name__ == "__main__":
    rng = np.random.default_rng(MASTER_SEED)
    rows = []
    for variant in ["A", "B"]:
        for i in range(N_SEEDS):
            seed = int(rng.integers(0, 2**31 - 1))
            _, _, total = mpc_dispatch(Np=3, pop=150, max_iter=250,
                                        variant=variant, seed=seed)
            rows.append(dict(variant=variant, seed=seed, total_cost=total))
            print(f"variant={variant} seed={seed} total_cost={total:.4f}")

    df = pd.DataFrame(rows)
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    df.to_csv(os.path.join(out_dir, "mpc_results.csv"), index=False)

    summary = df.groupby("variant")["total_cost"].agg(
        ["min", "mean", "max", "std"]).to_dict(orient="index")
    print("\nSummary:")
    print(json.dumps(summary, indent=2))
    with open(os.path.join(out_dir, "mpc_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
