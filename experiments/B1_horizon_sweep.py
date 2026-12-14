"""
Case B, experiment 1 - horizon effect under perfect foresight (exact solver).
Static full-day optimum and exact receding-horizon MPC for several horizons,
for battery sizes 0, 50/200, 100/400 and 200/800 MW/MWh.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ded import caseB as B, data10 as D

ROOT = os.path.join(os.path.dirname(__file__), "..")
NO_BAT = dict(PB=0.0, EB=0.0, Emin=0.0, Emax=0.0, E0=0.0)
SIZES = [(0, 0), (50, 200), (100, 400), (200, 800)]
HORIZONS = [1, 2, 3, 4, 6, 8, 12, 24]

out = {"static": {}, "mpc": {}, "separable_no_ramp_no_battery": None}
sep = sum(B.solve_window(D.DEMAND[t:t + 1], NO_BAT)["cost"] for t in range(24))
out["separable_no_ramp_no_battery"] = sep
for pb, eb in SIZES:
    key = f"{pb}MW_{eb}MWh"
    bat = NO_BAT if pb == 0 else B.battery(pb, eb)
    st = B.static_optimum(bat)
    chk = D.check_schedule(st["P"], D.DEMAND - st["dis"] + st["ch"], tol=1e-5)
    out["static"][key] = dict(cost=st["cost"], check=chk,
                              simultaneous_ch_dis_MW=float((st["ch"] * 0 + __import__("numpy").minimum(st["ch"], st["dis"])).max()))
    out["mpc"][key] = {}
    for Np in HORIZONS:
        r = B.mpc_exact(bat, Np)
        out["mpc"][key][str(Np)] = dict(status=r["status"], cost=r.get("cost"),
                                        gap=(r["cost"] - st["cost"]) if r["status"] == "optimal" else None)
    print(key, round(st["cost"], 2), {k: (None if v["gap"] is None else round(v["gap"], 2)) for k, v in out["mpc"][key].items()})
print("hourly-separable cost (ramps ignored, no battery):", round(sep, 2))
json.dump(out, open(os.path.join(ROOT, "results", "B1_horizon_sweep.json"), "w"), indent=2)
