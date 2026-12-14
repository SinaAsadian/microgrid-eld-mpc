"""
Case B, experiment 2 - solver inside the MPC (perfect foresight, Np = 3).
Exact convex solver vs PSO with the study's quadratic penalty, 30 seeds,
PSO budgets of 250 (thesis setting) and 1000 iterations, 150 particles.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ded import caseB as B, mpc_pso as M

ROOT = os.path.join(os.path.dirname(__file__), "..")
NO_BAT = dict(PB=0.0, EB=0.0, Emin=0.0, Emax=0.0, E0=0.0)
MASTER = 20261209
NP = 3
out = {}
ss = np.random.SeedSequence(MASTER)
for (pb, eb) in [(0, 0), (100, 400)]:
    key = f"{pb}MW_{eb}MWh"
    bat = NO_BAT if pb == 0 else B.battery(pb, eb)
    exact = B.mpc_exact(bat, NP)["cost"]
    static = B.static_optimum(bat)["cost"]
    out[key] = dict(static=static, mpc_exact=exact, pso={})
    for iters in [250, 1000]:
        seeds = [int(s.generate_state(1)[0]) for s in ss.spawn(30)]
        runs = []
        for sd in seeds:
            r = M.mpc_pso(bat, NP, seed=sd, pop=150, iters=iters)
            runs.append(dict(seed=sd, cost=r["cost"], max_abs_mismatch=r["max_abs_mismatch"],
                             max_ramp_violation=r["max_ramp_violation"], final_E_error=r["final_E_error"]))
        c = np.array([x["cost"] for x in runs]); rv = np.array([x["max_ramp_violation"] for x in runs])
        out[key]["pso"][str(iters)] = dict(runs=runs, mean_cost=float(c.mean()), std_cost=float(c.std(ddof=1)),
                                           min_cost=float(c.min()), max_cost=float(c.max()),
                                           runs_with_ramp_violation_over_1MW=int((rv > 1).sum()),
                                           max_ramp_violation=float(rv.max()),
                                           max_abs_mismatch=float(max(x["max_abs_mismatch"] for x in runs)))
        print(key, iters, "mean gap vs exact MPC:", round(c.mean() - exact, 1), "runs with ramp viol>1MW:", int((rv > 1).sum()), flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "B2_mpc_solver.json"), "w"), indent=2)
print("exact MPC3 minus static:", {k: round(v["mpc_exact"] - v["static"], 2) for k, v in out.items()})
