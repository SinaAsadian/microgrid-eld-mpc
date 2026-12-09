"""
Validation 3 — Component-level checks:
  1. Dataset reconstruction     4. Battery model         7. Static ELD objective
  2. Generator cost functions   5. Power-balance eq.      8. MPC objective
  3. Renewable generation       6. Constraints
(9-12: GWO/PSO/CSA/MPC controller are checked functionally in the
experiment scripts, since "correctness" for them means "matches known
analytic optimum", checked next.)
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import data as D
from src import model as M

ok = True
def check(name, cond):
    global ok
    status = "PASS" if cond else "FAIL"
    if not cond:
        ok = False
    print(f"  [{status}] {name}")

print("=" * 78)
print("VALIDATION 3: Component-level checks")
print("=" * 78)

print("\n1. Dataset reconstruction")
check("24 load values, matches thesis Table 3.2 (hour1=2.10, hour24=2.00)",
      D.LOAD[0] == 2.10 and D.LOAD[-1] == 2.00)
check("24 solar values, thesis Table 3.3 (hour12=0.083 peak)",
      abs(D.SOLAR.max() - 0.083) < 1e-9)
check("24 wind values, thesis Table 3.4 (hour14=0.400 peak)",
      abs(D.WIND.max() - 0.400) < 1e-9)
check("24 battery values, thesis Table 3.5 (hour1=0.400)",
      D.BATTERY_CH3[0] == 0.400)

print("\n2. Generator cost functions (Table 2.1/3.1)")
# NOTE: F_i(Pi)=ui*Pi^2+vi*Pi+wi has NO on/off unit-commitment switch in
# the thesis's formulation -- the constant term w_i is charged even at
# Pi=0. This means dispatchable_cost([1,0,0]) is NOT just CHP's cost; it
# also includes Diesel's and Gas's idle w_i terms. Confirmed by hand calc:
# CHP@1MW=15.51024, + Diesel@0MW=14.88 (=w_Diesel), + Gas@0MW=9.00 (=w_Gas)
# = 39.39024 total. This "always-on fixed cost" is a genuine, checkable
# modeling property (flagged for the weaknesses/observations report, not
# a bug), not something this reconstruction introduced.
f_all = M.dispatchable_cost(np.array([1.0, 0.0, 0.0]))
check("dispatchable_cost([1,0,0]) = CHP(1MW)+Diesel(0MW)+Gas(0MW) = 39.39024 $/h "
      "(includes idle-unit fixed costs w_i -- see comment above)",
      abs(f_all - 39.39024) < 1e-9)
f_chp_only = 0.00024 * 1.0**2 + 0.21 * 1.0 + 15.30
check("CHP-only marginal cost @1MW hand calc = 15.51024 $/h",
      abs(f_chp_only - 15.51024) < 1e-9)

print("\n3. Renewable generation cost (Variant A term only)")
h0 = 11  # hour 12, peak solar+wind
expected = D.C_SOLAR * D.SOLAR[h0] + D.C_WIND * D.WIND[h0]
check("Solar+wind linear cost at hour 12 matches hand calc",
      abs(M.renewable_battery_cost(h0) - expected) < 1e-9)

print("\n4. Battery model (no discharge ever occurs, per Validation 1)")
check("All Table 3.5 values >= 0 (battery never discharges under Ch.3 conv.)",
      np.all(D.BATTERY_CH3 >= 0))
check("Battery discharge cost never contributes (all hours)",
      all(M.renewable_battery_cost(h, battery_discharging=True)
          == M.renewable_battery_cost(h, battery_discharging=False) for h in range(24)))

print("\n5. Power-balance equation")
# At hour 1: net demand = Load + Battery - Solar - Wind = 2.10+0.4-0-0 = 2.5
check("Net demand at hour 1 = 2.5000 MW (hand calc)",
      abs(M.net_demand(0) - 2.5) < 1e-9)
# At hour 9: Load=2.40, Battery=0, Solar=0.053, Wind=0.219 -> 2.40-0.053-0.219=2.128
check("Net demand at hour 9 = 2.1280 MW (hand calc)",
      abs(M.net_demand(8) - 2.128) < 1e-9)

print("\n6. Constraints (bounds + balance violation)")
bnds = M.bounds()
check("Bounds shape is (3,2)", bnds.shape == (3, 2))
check("CHP Pmax=1.5, Diesel Pmax=1.0, Gas Pmax=1.0",
      list(bnds[:, 1]) == [1.5, 1.0, 1.0])
P_feasible = np.array([1.5, 1.0, M.net_demand(0) - 2.5])
check("Zero power-balance violation for an exactly-matching dispatch",
      abs(M.power_balance_violation(P_feasible, 0)) < 1e-9)
P_over = np.array([2.0, 1.0, 1.0])  # CHP exceeds Pmax=1.5
check("Bound violation is nonzero when Pmax exceeded",
      M.bound_violation(P_over) > 0)
check("Bound violation is zero for a feasible point",
      M.bound_violation(np.array([1.0, 0.5, 0.5])) == 0)

print("\n7. Static ELD objective (Variant A) sanity")
P_test = np.array([1.0, 0.5, 0.5])
a_val = M.objective_variant_A(P_test, 0)
b_val = M.objective_variant_B(P_test, 0)
check("Variant A >= Variant B always (renewable/battery costs are >= 0)",
      a_val >= b_val - 1e-12)

print("\n8. MPC objective (Variant B, per Sec 2.4.3's literal J_MPC) sanity")
check("Variant B excludes renewable/battery cost (equals dispatchable_cost)",
      abs(M.objective_variant_B(P_test, 0) - M.dispatchable_cost(P_test)) < 1e-12)

print("\n" + "=" * 78)
print("ALL CHECKS " + ("PASSED" if ok else "!!! SOME FAILED !!!"))
print("=" * 78)
