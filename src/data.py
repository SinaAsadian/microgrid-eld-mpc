"""
data.py — Verbatim transcription of the thesis's system/data tables.

SOURCE: Sina Asadian, MSc Thesis (Politecnico di Milano, 2025),
        Tables 2.1, 3.1, 3.2, 3.3, 3.4, 3.5.
        Ultimately these values are themselves copied by the thesis from
        Bhoye et al. (2016), IEEE SCEECS.

STATUS: [ORIGINAL] — every number below is transcribed directly from the
thesis PDF, not invented, not adjusted, not rounded further than the
thesis itself rounds them. Where a value could not be found anywhere in
the thesis, it is set to None with a comment, never guessed.
"""

import numpy as np

HOURS = np.arange(1, 25)  # hour 1..24, matching the thesis's 1-indexed tables

# ---------------------------------------------------------------------------
# Table 2.1 / 3.1 — Dispatchable generator technical & cost parameters
# Fi(Pi) = u_i * Pi^2 + v_i * Pi + w_i   ($/h)
# ---------------------------------------------------------------------------
GENERATORS = {
    "CHP":   dict(u=0.00024,  v=0.21,  w=15.30, Pmin=0.0, Pmax=1.5),
    "Diesel":dict(u=0.000435, v=0.30,  w=14.88, Pmin=0.0, Pmax=1.0),
    "Gas":   dict(u=0.000315, v=0.306, w=9.00,  Pmin=0.0, Pmax=1.0),
}
GEN_ORDER = ["CHP", "Diesel", "Gas"]  # fixes vector ordering [P1, P2, P3]

# ---------------------------------------------------------------------------
# Table 2.1 — non-dispatchable unit cost coefficients ($/MWh) and limits
# [ORIGINAL] — used only in Objective Variant A (full cost function).
# ---------------------------------------------------------------------------
C_SOLAR = 545.016   # $/MWh
C_WIND = 152.616    # $/MWh
C_BATTERY_DISCHARGE = 119.0  # $/MWh, applies only when the battery discharges

BATTERY_LIMITS = dict(Pmin=0.1, Pmax=0.4)  # MW, Table 2.1 (discharge limits)

# ---------------------------------------------------------------------------
# Table 3.2 — Hourly Load Demand (MW)
# ---------------------------------------------------------------------------
LOAD = np.array([
    2.10, 2.10, 2.20, 2.25, 2.30, 2.35, 2.35, 2.40,
    2.40, 2.45, 2.50, 2.50, 2.50, 2.40, 2.40, 2.30,
    2.30, 2.25, 2.20, 2.15, 2.14, 2.10, 2.10, 2.00,
])

# ---------------------------------------------------------------------------
# Table 3.3 — Hourly Solar Generation (MW)
# ---------------------------------------------------------------------------
SOLAR = np.array([
    0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.013, 0.033,
    0.053, 0.070, 0.077, 0.083, 0.082, 0.080, 0.073, 0.059,
    0.040, 0.016, 0.020, 0.000, 0.000, 0.000, 0.000, 0.000,
])

# ---------------------------------------------------------------------------
# Table 3.4 — Hourly Wind Generation (MW)
# ---------------------------------------------------------------------------
WIND = np.array([
    0.000, 0.000, 0.004, 0.009, 0.011, 0.056, 0.094, 0.151,
    0.219, 0.286, 0.339, 0.362, 0.375, 0.400, 0.350, 0.267,
    0.099, 0.030, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000,
])

# ---------------------------------------------------------------------------
# Table 3.5 — Hourly Battery "Charging Power" (MW), as literally titled.
#
# [ORIGINAL, with a flagged interpretive choice]
# The thesis titles this table "Battery Charging Power" and Chapter 3's
# Eq. 3.1 uses it as P_net(t) = Load(t) + P_Battery(t) - Solar(t) - Wind(t),
# i.e. positive values here INCREASE the burden on dispatchable generators
# (consistent with "positive = charging = an extra load").
#
# All values in this table are >= 0, meaning that under this fixed schedule
# the battery is ONLY ever charging or idle -- it never discharges. See
# validation/battery_sign_convention.py for the full derivation showing
# this is mathematically consistent with (not contradictory to) Chapter 2's
# opposite-sign definition, and for the consequence that C_BATTERY_DISCHARGE
# is never actually triggered by this specific 24h schedule.
# ---------------------------------------------------------------------------
BATTERY_CH3 = np.array([
    0.400, 0.275, 0.150, 0.000, 0.000, 0.400, 0.275, 0.150,
    0.000, 0.000, 0.400, 0.275, 0.150, 0.000, 0.000, 0.400,
    0.275, 0.150, 0.000, 0.000, 0.400, 0.275, 0.150, 0.000,
])

assert len(LOAD) == len(SOLAR) == len(WIND) == len(BATTERY_CH3) == 24, \
    "All 24h profiles must have exactly 24 entries, per Tables 3.2-3.5."
