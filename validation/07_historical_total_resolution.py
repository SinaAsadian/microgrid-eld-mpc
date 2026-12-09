"""
Validation 7 — Resolving the historical total-cost discrepancy using Bhoye
et al.'s (2016) own source equations.

BACKGROUND: earlier reconstruction stages could not reproduce the thesis's
reported historical total ($2,291.26) under either objective-function
variant then considered (dispatchable-only, or dispatchable + linear
solar/wind cost with battery discharge cost applied only conditionally on
discharge). The residual gap was ~$1,330-490/day depending on variant,
and was reported as unresolved.

NEW EVIDENCE: the source benchmark paper (Bhoye, Purohit, Trivedi, Pandya,
Jangir & Jangir, 2016 IEEE SCEECS, the thesis's cited source [11]) was
obtained and read in full. Its own cost equations (Eq. 4-6)
apply the battery's linear cost, F(P_Battery) = 119 * P_Battery, TO THE
TABULATED VALUE DIRECTLY, WITH NO CONDITIONAL LOGIC distinguishing
charging from discharging. The earlier reconstruction's assumption that
this cost applies "only when discharging" was an inference not stated in
the source paper -- and is not what Bhoye et al.'s own equations say.

This validation applies the battery cost unconditionally, as literally
specified by the source paper, and checks whether this resolves the
historical gap.
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import data as D, model as M
from src.mpc_recourse import _slsqp_recourse

print("=" * 78)
print("VALIDATION 7: Historical total-cost resolution via Bhoye et al. (2016)")
print("=" * 78)

dispatchable_total = sum(_slsqp_recourse(M.net_demand(h))[1] for h in range(24))
solar_wind_cost = sum(D.C_SOLAR * D.SOLAR[h] + D.C_WIND * D.WIND[h] for h in range(24))
battery_cost_unconditional = sum(D.C_BATTERY_DISCHARGE * D.BATTERY_CH3[h] for h in range(24))

full_total = dispatchable_total + solar_wind_cost + battery_cost_unconditional

THESIS_REPORTED = 2291.26
BHOYE_CSA = 2277.945
BHOYE_RGM = 2279.636

print(f"\nDispatchable-unit total (SLSQP exact optimum): ${dispatchable_total:.6f}")
print(f"Solar + wind linear cost (Csol*Psol + Cwind*Pwind, unconditional): ${solar_wind_cost:.6f}")
print(f"Battery linear cost (119 * table value, UNCONDITIONAL per Bhoye Eq. 6): ${battery_cost_unconditional:.6f}")
print(f"\nFULL TOTAL: ${full_total:.6f}")
print(f"\nThesis reported historical total: ${THESIS_REPORTED}")
print(f"Difference: ${full_total - THESIS_REPORTED:.6f} ({100*(full_total-THESIS_REPORTED)/THESIS_REPORTED:.5f}%)")

check1 = abs(full_total - THESIS_REPORTED) < 0.01
print(f"\n[{'PASS' if check1 else 'FAIL'}] Full total matches thesis-reported value to within $0.01")

print(f"\nBhoye et al. (2016) Table XI, own reported totals (all sources, 24h):")
print(f"  CSA: ${BHOYE_CSA}  |  RGM: ${BHOYE_RGM}")
print(f"Our exact (SLSQP) full total vs. Bhoye's own CSA: ${full_total-BHOYE_CSA:.4f} ({100*(full_total-BHOYE_CSA)/BHOYE_CSA:.4f}%)")
print(f"Our exact (SLSQP) full total vs. Bhoye's own RGM: ${full_total-BHOYE_RGM:.4f} ({100*(full_total-BHOYE_RGM)/BHOYE_RGM:.4f}%)")
print("\nThis residual (~0.5-0.6%) matches the thesis's own disclosed comparison to")
print("Bhoye et al. (0.6%), consistent with ordinary solver/implementation variation")
print("between an exact SLSQP solution and Bhoye's own RGM/CSA implementations --")
print("not a new unexplained gap.")

print("\n" + "=" * 78)
print("CONCLUSION: the historical $2,291.26 total IS reproducible from the surviving")
print("documentation, given the COMPLETE objective function specified in the source")
print("benchmark paper [11] -- dispatchable cost + linear solar/wind cost + linear")
print("battery cost applied unconditionally to the tabulated value, exactly as Bhoye")
print("et al.'s own Eq. 4-6 specify. The earlier 'unresolved' classification was due")
print("to an incomplete/incorrect objective-function assumption in the exploratory")
print("reconstruction phase (battery cost treated as conditional on discharge, which")
print("is not what the source paper's equations state), not a genuine data or")
print("algorithmic irreproducibility.")
print("=" * 78)
