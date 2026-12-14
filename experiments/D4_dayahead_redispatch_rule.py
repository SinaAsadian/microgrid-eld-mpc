"""
Sensitivity of the Case B day-ahead strategy to its re-dispatch rule:
'directional' (units move only in the direction of the imbalance, as in B3)
versus 'free' (unrestricted least-cost single-hour re-dispatch from the
actual previous outputs). Same 100 realizations per level as B3.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ded import caseB as B, data10 as D
from src.ded.caseB import solve_window, ETA_C, ETA_D, VOLL
ROOT = os.path.join(os.path.dirname(__file__), "..")
NO_BAT = dict(PB=0.0, EB=0.0, Emin=0.0, Emax=0.0, E0=0.0)

def dayahead_free(bat, Dt, Df):
    plan = solve_window(Df, bat, E_end_eq=bat["E0"]); P_prev = None; E = bat["E0"]; fuel = us = sp = 0.0
    for t in range(24):
        net = float(plan["dis"][t] - plan["ch"][t])
        net = float(np.clip(net, -max(0, min(bat["PB"], (bat["Emax"] - E) / ETA_C)), max(0, min(bat["PB"], (E - bat["Emin"]) * ETA_D))))
        r = solve_window(np.array([Dt[t]]), bat, P_prev=P_prev, E_start=E, voll=VOLL, fixed_net_battery=np.array([net]))
        P_prev = r["P"][0]; E = float(r["E"][1]); fuel += float(D.smooth_cost(r["P"][0]))
        us += float(r["unserved"][0]); sp += float(r["spill"][0])
    return dict(fuel=fuel, unserved=us, spill=sp, total=fuel + VOLL * (us + sp))

rng = np.random.default_rng(20261210)
eps_all = {s: np.clip(rng.normal(0, s, (100, 24)), -3 * s, 3 * s) for s in (0.02, 0.03)}
b3 = json.load(open(os.path.join(ROOT, "results", "B3_forecast_error.json")))
out = {}
for bkey, bat in [("0MW_0MWh", NO_BAT), ("100MW_400MWh", B.battery(100, 400))]:
    out[bkey] = {}
    for sig, eps in eps_all.items():
        rows = []
        for k in range(100):
            r = dayahead_free(bat, D.DEMAND * (1 + eps[k]), D.DEMAND)
            r["ref_total"] = b3["results"][bkey][str(sig)][k]["ref_total"]; rows.append(r)
        out[bkey][str(sig)] = rows
        b3rows = b3["results"][bkey][str(sig)]
        print(bkey, sig, "free: unserved %.1f spill %.1f excess %.0f | directional (B3): unserved %.1f spill %.1f excess %.0f" % (
            np.mean([r["unserved"] for r in rows]), np.mean([r["spill"] for r in rows]), np.mean([r["total"] - r["ref_total"] for r in rows]),
            np.mean([r["dayahead"]["unserved"] for r in b3rows]), np.mean([r["dayahead"]["spill"] for r in b3rows]),
            np.mean([r["dayahead"]["total"] - r["ref_total"] for r in b3rows])), flush=True)
json.dump(out, open(os.path.join(ROOT, "results", "D4_dayahead_redispatch_rule.json"), "w"))
