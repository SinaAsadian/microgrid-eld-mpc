"""
Validation 9 - Case A structure.
(1) The fixed (no-load) cost sum(w_i) x 24 that no dispatch decision can change.
(2) Merit-order dispatch (CHP to its limit, then diesel, then gas) reproduces
    the SLSQP optimum, showing that the static Case A problem is solved
    exactly by a simple rule.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import data as D, model as M
from src.mpc_slsqp import _slsqp_horizon_solve

nd = np.array([M.net_demand(h) for h in range(24)])
fixed = 24 * sum(g["w"] for g in D.GENERATORS.values())
slsqp = sum(M.dispatchable_cost(_slsqp_horizon_solve([h], nd)[0]) for h in range(24))
mo = 0.0
for h in range(24):
    d = nd[h]; q1 = min(1.5, d); q2 = min(1.0, d - q1); q3 = d - q1 - q2
    mo += M.dispatchable_cost(np.array([q1, q2, q3]))
print(f"Fixed no-load cost over 24 h:        ${fixed:.4f}")
print(f"Optimal daily cost (SLSQP):          ${slsqp:.6f}")
print(f"Controllable part (optimum - fixed): ${slsqp - fixed:.6f}")
print(f"Merit-order daily cost:              ${mo:.6f}  (difference {mo - slsqp:.2e})")
print("[PASS]" if abs(mo - slsqp) < 1e-6 else "[FAIL]", "merit order reproduces the optimum")
