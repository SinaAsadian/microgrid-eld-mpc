"""
Validation 2 — Objective Variant A (full cost) vs Variant B (dispatchable-only).

KEY QUESTION: does the choice of variant change WHICH dispatch (P1,P2,P3) an
optimizer finds, or only the REPORTED total-cost number?

Because Psol(t), Pwind(t), Pbat(t) are exogenous, fixed profiles (NOT
decision variables) at every hour, the renewable/battery cost term in
Variant A is a CONSTANT with respect to P1,P2,P3 for a given hour. Adding a
constant to an objective function never changes its argmin. So:

    argmin_P objective_A(P,t)  ==  argmin_P objective_B(P,t)   for every t

and

    objective_A(P*,t) - objective_B(P*,t) = Csol*Psol(t) + Cwind*Pwind(t) + Cbat*Pbat(t)

This is checked both symbolically (above) and numerically below, by summing
the exact constant offset implied by the thesis's own cost coefficients
across all 24 hours, and confirming it is IDENTICAL regardless of which
dispatch P* is plugged in.
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import data as D
from src import model as M

print("=" * 78)
print("VALIDATION 2: Objective Variant A vs Variant B -- offset analysis")
print("=" * 78)

# Per-hour offset = Csol*Psol(t) + Cwind*Pwind(t) + Cbat*Pbat_discharge(t)
offsets = np.array([
    M.renewable_battery_cost(h) for h in range(24)
])
print("\nPer-hour offset  Csol*Psol(t) + Cwind*Pwind(t) + Cbat*Pbat_discharge(t):")
for h in range(24):
    print(f"  hour {h+1:2d}: Solar={D.SOLAR[h]:.3f} MW -> "
          f"${D.C_SOLAR*D.SOLAR[h]:7.3f} | "
          f"Wind={D.WIND[h]:.3f} MW -> ${D.C_WIND*D.WIND[h]:7.3f} | "
          f"offset=${offsets[h]:7.3f}")

total_offset = offsets.sum()
print(f"\nTOTAL 24-hour offset (Variant A total) - (Variant B total) "
      f"= ${total_offset:.4f}")

# Confirm the offset is independent of the chosen dispatch P by testing
# three arbitrary, DIFFERENT feasible dispatch vectors for a sample hour.
print("\n" + "-" * 78)
print("Confirming offset is dispatch-independent (test at hour 12, index 11):")
print("-" * 78)
h = 11
target = M.net_demand(h)
print(f"Net demand at hour 12: {target:.4f} MW")
test_dispatches = [
    np.array([1.0, 0.5, target - 1.5]),
    np.array([1.5, 1.0, target - 2.5]),
    np.array([0.5, 0.3, target - 0.8]),
]
for P in test_dispatches:
    a = M.objective_variant_A(P, h)
    b = M.objective_variant_B(P, h)
    print(f"  P={np.round(P,4)} -> Variant A={a:.4f}, Variant B={b:.4f}, "
          f"diff={a-b:.4f} (should equal offset[{h}]={offsets[h]:.4f})")

print("\nVERDICT:")
print("  1. Variant A and Variant B ALWAYS produce the identical optimal")
print("     dispatch (P1,P2,P3) for a given hour, because the terms that")
print("     differ between them do not depend on the decision variables.")
print("  2. They differ ONLY in the reported total-cost NUMBER, by a fixed,")
print(f"     precomputable constant of ${total_offset:.2f} over 24 hours.")
print("  3. Therefore: IF the thesis's static-ELD result ($2291.26) used")
print("     Variant A, and the MPC result ($2292.22) used Variant B (as the")
print("     literal text of Sec 2.2.1 vs Sec 2.4.3 suggests), the reported")
print(f"     $0.96 static-vs-MPC 'gap' would be off by up to ${total_offset:.2f}")
print("     -- potentially reversing which strategy actually costs more,")
print("     once both are put on the same accounting basis.")
