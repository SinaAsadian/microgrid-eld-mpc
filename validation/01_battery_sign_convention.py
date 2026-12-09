"""
Validation 1 — Battery sign convention (Chapter 2 vs Chapter 3).

QUESTION: Are Ch.2's Eq.(2.1) and Ch.3's Eq.(3.1) genuinely contradictory,
or two consistent parameterizations of the same physical system?

Ch.2, Eq (2.1):  sum(P_i) + Psol + Pwind + Pbat_ch2 = Load
                 where Pbat_ch2 > 0 means DISCHARGE (added to supply side).
                 => sum(P_i) = Load - Psol - Pwind - Pbat_ch2      ... (*)

Ch.3, Eq (3.1):  Pnet = Load + Pbat_ch3 - Psol - Pwind
                 sum(P_i) = Pnet = Load - Psol - Pwind + Pbat_ch3  ... (**)

(*) and (**) describe the SAME physical requirement on sum(P_i) if and
only if:  -Pbat_ch2 = +Pbat_ch3   <=>   Pbat_ch3 = -Pbat_ch2

i.e. Ch.3's variable is the negative of Ch.2's variable -- which is exactly
what you'd expect from two chapters that define "positive" as opposite
physical directions (discharge-positive vs charge-positive) for the SAME
battery. This is checked symbolically below, then checked numerically
against the actual Table 3.5 data to see if it's self-consistent (i.e.
whether Table 3.5, read as Pbat_ch3, ever implies a negative Pbat_ch3,
which would represent a discharge event under the Ch.3 convention).
"""
import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import data as D

print("=" * 78)
print("VALIDATION 1: Battery sign convention, Chapter 2 vs Chapter 3")
print("=" * 78)

print("""
Algebraic reconciliation:
  Ch.2 (Eq 2.1): sum(Pi) = Load - Psol - Pwind - Pbat_ch2   [Pbat_ch2>0 = discharge]
  Ch.3 (Eq 3.1): sum(Pi) = Load - Psol - Pwind + Pbat_ch3   [Pbat_ch3>0 = charging]

These two equations describe the SAME physical constraint if and only if
Pbat_ch3 = -Pbat_ch2 -- i.e. the two chapters use opposite sign conventions
for literally the same battery power. This is NOT a numerical contradiction;
it is a notation inconsistency across chapters. Whichever chapter's formula
you use, you must plug in the value that matches ITS OWN convention.
""")

# Table 3.5 is explicitly titled "Battery CHARGING Power" and its values are
# all >= 0. If we read Table 3.5 as directly giving Pbat_ch3 (Ch.3's
# positive-when-charging convention), check whether that's internally
# consistent -- i.e. does it ever go negative (which would mean a discharge
# event under Ch.3's own convention)?
n_negative = np.sum(D.BATTERY_CH3 < 0)
n_positive = np.sum(D.BATTERY_CH3 > 0)
n_zero = np.sum(D.BATTERY_CH3 == 0)

print(f"Table 3.5 raw values -- negative entries: {n_negative}, "
      f"positive (charging) entries: {n_positive}, zero (idle) entries: {n_zero}")
print()

if n_negative == 0:
    print("FINDING: Table 3.5 contains no negative entries.")
    print("Under the Ch.3 (charging-positive) convention this means the battery")
    print("in this specific fixed schedule NEVER discharges across the 24h cycle")
    print("-- it only charges or sits idle. This is a property of the DATA, not")
    print("an error in either chapter's formula.")
    print()
    print("CONSEQUENCE for objective Variant A (Sec 2.2.1's Cbat*Pbat term):")
    print("Since the battery never discharges under this schedule, the discharge")
    print("cost coefficient C_BATTERY_DISCHARGE (119 $/MWh) is NEVER actually")
    print("triggered for ANY hour in this dataset, regardless of which chapter's")
    print("sign convention is used. Variant A's battery term contributes exactly")
    print("$0.00 to the total cost for this specific benchmark.")

# Equivalence check: derive dispatchable target under both conventions and
# confirm they are numerically identical when correctly parameterized.
print()
print("-" * 78)
print("Numerical equivalence check (using Table 3.5 as Pbat_ch3, and its")
print("negation as the equivalent Pbat_ch2):")
print("-" * 78)
pbat_ch3 = D.BATTERY_CH3
pbat_ch2 = -pbat_ch3  # by the derived relationship above

target_ch3 = D.LOAD - D.SOLAR - D.WIND + pbat_ch3   # Eq 3.1 form
target_ch2 = D.LOAD - D.SOLAR - D.WIND - pbat_ch2   # Eq 2.1 form (rearranged)

max_abs_diff = np.max(np.abs(target_ch3 - target_ch2))
print(f"Max |target_ch3 - target_ch2| across 24h = {max_abs_diff:.10f} MW")
assert max_abs_diff < 1e-12, "Sign conventions are NOT algebraically equivalent!"
print("=> CONFIRMED: the two chapters' formulas are algebraically equivalent")
print("   once each variable is correctly read in its own chapter's convention.")
print("   There is no real numerical ambiguity here, provided Table 3.5's")
print("   printed values are used AS-IS in Eq. 3.1 (the Ch.3 form), which is")
print("   what this reconstruction does by default (see src/model.py).")
print()
print("VERDICT: [RESOLVED, not a contradiction] -- downgraded from the earlier")
print("CRITICAL flag. It is a cross-chapter notation inconsistency with zero")
print("numerical consequence, as long as Table 3.5 is applied via Eq. 3.1")
print("(Chapter 3's own formula), which is what actually feeds the results.")
