"""
Case B, experiment 3 - operation under demand forecast error.
True demand = benchmark demand x (1 + eps_t), eps_t ~ N(0, sigma^2) clipped at
+-3 sigma, independent across hours; sigma = 2% and 3% (the load levels of
Table 3). 100 realizations per level. Strategies: day-ahead plan with
balancing re-dispatch, and exact MPC with Np = 3, 6, 12, 24. Battery sizes 0
and 100 MW / 400 MWh. Reference: perfect-foresight optimum on the true demand.
Also reported: the 'penalty pricing' of the day-ahead mismatch, i.e. planned
fuel cost + lambda * sum(mismatch^2) with lambda = 10,000, as in Case A.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ded import caseB as B, data10 as D

ROOT = os.path.join(os.path.dirname(__file__), "..")
NO_BAT = dict(PB=0.0, EB=0.0, Emin=0.0, Emax=0.0, E0=0.0)
MASTER = 20261210
N_REAL = 100
LAM = 10_000.0
STRATS = [("dayahead", None), ("mpc", 3), ("mpc", 6), ("mpc", 12), ("mpc", 24)]
rng = np.random.default_rng(MASTER)
eps_all = {s: np.clip(rng.normal(0, s, (N_REAL, 24)), -3 * s, 3 * s) for s in (0.02, 0.03)}
out = dict(master_seed=MASTER, voll=B.VOLL, results={})
for (pb, eb) in [(0, 0), (100, 400)]:
    key = f"{pb}MW_{eb}MWh"
    bat = NO_BAT if pb == 0 else B.battery(pb, eb)
    plan = B.static_optimum(bat)
    out["results"][key] = {}
    for sigma, eps in eps_all.items():
        rows = []
        for k in range(N_REAL):
            Dt = D.DEMAND * (1 + eps[k])
            ref = B.solve_window(Dt, bat, E_end_eq=bat["E0"], voll=B.VOLL)
            ref_total = ref["cost"] + B.VOLL * float(ref["unserved"].sum() + ref["spill"].sum())
            row = dict(k=k, ref_total=ref_total, ref_unserved=float(ref["unserved"].sum()),
                       penalty_priced=plan["cost"] + LAM * float(((Dt - D.DEMAND) ** 2).sum()))
            for s, Np in STRATS:
                r = B.operate(bat, Dt, D.DEMAND, s, Np)
                row[f"{s}{Np or ''}"] = dict(total=r["total"], fuel=r["fuel"], unserved=r["unserved"],
                                            spill=r["spill"], final_E_error=r["final_E_error"])
            rows.append(row)
        out["results"][key][str(sigma)] = rows
        summ = {f"{s}{Np or ''}": round(float(np.mean([r[f'{s}{Np or ""}']["total"] - r["ref_total"] for r in rows])), 1) for s, Np in STRATS}
        print(key, sigma, "mean excess over perfect-foresight optimum:", summ,
              "| ref unserved mean:", round(float(np.mean([r["ref_unserved"] for r in rows])), 2), flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "B3_forecast_error.json"), "w"))
