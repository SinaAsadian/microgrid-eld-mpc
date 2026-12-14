"""
Sensitivity of the Case B horizon effect to the terminal energy condition:
exact MPC under perfect foresight with (a) battery energy at each window end
>= its initial value (the condition used in B1) and (b) no terminal condition
except at the end of the day.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ded import caseB as B
ROOT = os.path.join(os.path.dirname(__file__), "..")
out = {}
for pb, eb in [(50, 200), (100, 400), (200, 800)]:
    bat = B.battery(pb, eb); opt = B.static_optimum(bat)["cost"]; key = f"{pb}MW_{eb}MWh"
    out[key] = {}
    for term in ("min", "none"):
        row = {}
        for Np in [2, 3, 4, 6, 8, 12, 24]:
            r = B.mpc_exact(bat, Np, terminal=term)
            row[str(Np)] = None if r["status"] != "optimal" else r["cost"] - opt
        out[key][term] = row
        print(key, term, {k: (None if v is None else round(v, 2)) for k, v in row.items()})
json.dump(out, open(os.path.join(ROOT, "results", "D3_terminal_condition.json"), "w"), indent=1)
