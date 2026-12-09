"""
Experiment 08 — MPC+SLSQP vs Static SLSQP vs MPC+PSO.

Confirmatory experiment to resolve a solver-choice confound:
the original MPC reconstruction used PSO internally while the static
deterministic reference used SLSQP, conflating "static vs MPC" with
"SLSQP vs PSO." This experiment isolates the two by running the SAME
3-hour receding-horizon MPC formulation with SLSQP as the internal
solver (matching the static reference's own method), under perfect
foresight, same data, same objective convention (B), same horizon.

No stochastic component: SLSQP is deterministic, so no seed is needed
for the MPC+SLSQP condition. MPC+PSO results are the existing,
already-validated confirmatory Scenario B data (5 seeds, master seed
offset 20260812+1,000,000) -- reused, not rerun, to
preserve valid existing results.
"""
import json
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.mpc_slsqp import mpc_dispatch_slsqp
from src.mpc_recourse import _slsqp_recourse
from src import model as M
from src.ledger import log_entry

if __name__ == "__main__":
    # Static SLSQP reference (deterministic, exact)
    static_total = 0.0
    static_hourly = []
    for h in range(24):
        _, cost, _ = _slsqp_recourse(M.net_demand(h))
        static_hourly.append(cost)
        static_total += cost

    # MPC + SLSQP, Np=3, perfect foresight (deterministic, exact)
    res_slsqp = mpc_dispatch_slsqp(Np=3, variant="B")

    # MPC + PSO, existing confirmatory data (Scenario B, 5 seeds) -- reused
    with open(os.path.join(os.path.dirname(__file__), "..", "results",
                            "scenario_B_mpc_perfect_foresight.json")) as f:
        pso_data = json.load(f)

    result = dict(
        static_slsqp_total=static_total,
        static_slsqp_hourly=static_hourly,
        mpc_slsqp_total=res_slsqp["total_cost"],
        mpc_slsqp_hourly=list(res_slsqp["hourly_cost"]),
        mpc_slsqp_max_violation=res_slsqp["max_abs_violation"],
        mpc_slsqp_dispatch=res_slsqp["dispatch"].tolist(),
        mpc_pso_seeds=pso_data["rows"],
        mpc_pso_mean=pso_data["mean"],
        mpc_pso_std=pso_data["std"],
        diff_mpc_slsqp_minus_static=res_slsqp["total_cost"] - static_total,
        diff_mpc_pso_minus_static=pso_data["mean"] - static_total,
        optimality_gap_pct_mpc_slsqp=100 * (res_slsqp["total_cost"] - static_total) / static_total,
        optimality_gap_pct_mpc_pso=100 * (pso_data["mean"] - static_total) / static_total,
    )

    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    with open(os.path.join(out_dir, "experiment_08_mpc_solver_comparison.json"), "w") as f:
        json.dump(result, f, indent=2)

    log_entry(
        experiment_id="Experiment08_MPC_solver_comparison",
        purpose="Isolate solver-choice (SLSQP vs PSO) confound from horizon-length effect",
        static_slsqp_total=static_total,
        mpc_slsqp_total=res_slsqp["total_cost"],
        mpc_pso_mean=pso_data["mean"], mpc_pso_std=pso_data["std"],
        diff_mpc_slsqp_minus_static=res_slsqp["total_cost"] - static_total,
        max_violation=res_slsqp["max_abs_violation"],
        status="completed",
    )

    print(f"Static SLSQP total:        ${static_total:.6f}")
    print(f"MPC+SLSQP total (Np=3):    ${res_slsqp['total_cost']:.6f}")
    print(f"MPC+PSO total (mean, n=5): ${pso_data['mean']:.6f} (std ${pso_data['std']:.6f})")
    print(f"MPC+SLSQP - static:        ${res_slsqp['total_cost'] - static_total:.10f}")
    print(f"MPC+PSO - static:          ${pso_data['mean'] - static_total:.6f}")
    print(f"Max power-balance violation (MPC+SLSQP): {res_slsqp['max_abs_violation']:.2e} MW")
