"""
Three-way gap decomposition under demand forecast error (Case B, Np = 3),
with both orders of the information and solver terms.
Realizations: the 100 sigma = 3% draws of experiment B3 (master seed
20261210). For each realization and battery size:
  J_opt  : perfect-foresight full-day optimum on the true demand
  J_H    : exact MPC, perfect foresight of the true demand
  J_HI   : exact MPC, forecasts (benchmark demand) for future hours
  J_S    : PSO-with-repair MPC (250 it.), same information as J_HI
  J_SPF  : the same PSO MPC (same seed) with perfect foresight
Order 1 (horizon, information, solver): info = J_HI - J_H,   solver = J_S - J_HI
Order 2 (horizon, solver, information): solver = J_SPF - J_H, info = J_S - J_SPF
Unserved/spilled energy priced at VOLL = $1,000/MWh in all five.
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ded import decomposition as G, caseB as B, data10 as D

ROOT = os.path.join(os.path.dirname(__file__), "..")
NO_BAT = dict(PB=0.0, EB=0.0, Emin=0.0, Emax=0.0, E0=0.0)
BATS = {"0MW_0MWh": NO_BAT, "100MW_400MWh": B.battery(100, 400)}
N_REAL = 100
rng = np.random.default_rng(20261210)
eps_all = {s: np.clip(rng.normal(0, s, (100, 24)), -3 * s, 3 * s) for s in (0.02, 0.03)}
EPS = eps_all[0.03][:N_REAL]
SEEDS = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(20261213).spawn(N_REAL)]

def job(args):
    bkey, k = args
    bat = BATS[bkey]; Dt = D.DEMAND * (1 + EPS[k])
    ref = B.solve_window(Dt, bat, E_end_eq=bat["E0"], voll=B.VOLL)
    J_opt = ref["cost"] + B.VOLL * float(ref["unserved"].sum() + ref["spill"].sum())
    J_H = G.run_mpc(bat, 3, "exact", Dt, record_local=False)["cost"]
    hi = G.run_mpc(bat, 3, "exact", Dt, demand_forecast=D.DEMAND, record_local=False)
    s = G.run_mpc(bat, 3, "pso_repair", Dt, demand_forecast=D.DEMAND, seed=SEEDS[k])
    spf = G.run_mpc(bat, 3, "pso_repair", Dt, seed=SEEDS[k], record_local=False)
    return bkey, dict(k=k, J_opt=J_opt, J_H=J_H, J_HI=hi["cost"], J_S=s["cost"], J_SPF=spf["cost"],
                      unserved_HI=hi["unserved"], unserved_S=s["unserved"], spill_S=s["spill"],
                      ramp_S=s["max_ramp_violation"], local_gap_mean_S=float(np.nanmean(s["local_gaps"])))

if __name__ == "__main__":
    part = os.path.join(ROOT, "results", "D2_partial.jsonl")
    done = set()
    if os.path.exists(part):
        for l in open(part):
            d = json.loads(l); done.add((d["b"], d["r"]["k"]))
    tasks = [(b, k) for b in BATS for k in range(N_REAL) if (b, k) not in done]
    with Pool(2) as pool, open(part, "a") as fh:
        for b, r in pool.imap_unordered(job, tasks, chunksize=1):
            fh.write(json.dumps(dict(b=b, r=r)) + "\n"); fh.flush()
    out = {}
    for l in open(part):
        d = json.loads(l); out.setdefault(d["b"], []).append(d["r"])
    for b in out:
        out[b].sort(key=lambda r: r["k"])
    json.dump(out, open(os.path.join(ROOT, "results", "D2_gap_decomposition_forecast.json"), "w"), indent=1)
