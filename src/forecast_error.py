"""
forecast_error.py — Literature-informed forecast-error STRESS-TEST levels,
per the pre-specified protocol (Section 8):

These are NOT claimed as universally "realistic forecast errors." They are
literature-informed stress-test magnitudes. Actual forecast error in any
real system depends on: forecasting horizon, geographic location, weather
conditions, forecasting methodology, spatial/temporal aggregation, and
installed capacity/penetration level -- none of which this small,
2016-vintage synthetic benchmark specifies, so no single "correct" error
level exists for it. Two literature-informed levels are used as a
controlled stress test, not a claim about this specific (unspecified)
site's true forecast accuracy.

Sources and exactly what each motivates:
- Load: ~2-3% short-horizon error, from a microgrid-scheduling study citing
  day-ahead demand prediction error of 2-3% (arXiv 2205.12168, Sec 9.4).
  Motivates the LOAD row of both levels.
- Wind: ~20-40% next-hour forecast error, same source (arXiv 2205.12168,
  Sec 9.4, citing real-world U.S. wind forecast error statistics), and
  independently consistent with a Bonneville Power Administration
  hour-ahead wind RMSE of ~23% reported in a related utility forecast-
  accuracy patent filing. Motivates the WIND row of both levels
  (Level 1 near the low end, Level 2 near the high end of the cited range).
- Solar: ~10-20% MAE for hour-ahead NWP-based solar power/irradiance
  forecasts (NOAA satellite/model coupling report, comparing HRRR/ECMWF/GFS
  models). Motivates the SOLAR row of both levels.

Distributional form -- explicitly a controlled simplification, not a
forecasting-accuracy claim: zero-mean Gaussian, multiplicative (chosen
over additive because renewable output spans ~0 to a few hundred kW in
this system, so a fixed additive error would be trivial at peak output and
would swamp near-zero-output hours -- multiplicative/percentage error is
also what the cited MAPE-style literature reports directly), clipped to
[0, Pmax] per source. Errors are drawn i.i.d. across the 3-hour MPC
horizon and across hours -- real forecast errors are known to be
temporally correlated (persistence); this is NOT modeled here, and this
is a disclosed limitation of the controlled demonstration, not an
oversight.
"""
import numpy as np
from . import data as D

LEVELS = {
    1: dict(load_pct=0.02, solar_pct=0.10, wind_pct=0.20),  # "optimistic" stress level
    2: dict(load_pct=0.03, solar_pct=0.20, wind_pct=0.40),  # "literature-typical" stress level
}


def perturbed_profiles(level: int, rng: np.random.Generator):
    """
    Returns (load, solar, wind) arrays (24,), each the TRUE profile
    perturbed by one i.i.d. multiplicative Gaussian draw per hour, clipped
    to physical bounds. A fresh draw each call (pass a seeded rng for
    reproducibility of a specific Monte Carlo realization).
    """
    p = LEVELS[level]
    load = D.LOAD * (1 + rng.normal(0, p["load_pct"], size=24))
    load = np.clip(load, 0, None)

    solar = D.SOLAR * (1 + rng.normal(0, p["solar_pct"], size=24))
    solar = np.clip(solar, 0, 0.5)  # Table 2.1 Pmax for solar

    wind = D.WIND * (1 + rng.normal(0, p["wind_pct"], size=24))
    wind = np.clip(wind, 0, 0.5)  # Table 2.1 Pmax for wind

    return load, solar, wind
