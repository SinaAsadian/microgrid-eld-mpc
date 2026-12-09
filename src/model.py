"""
model.py — The static ELD problem, in both objective-function variants.

Every function is explicitly labeled with which thesis section it
reconstructs, and which parts are RECONSTRUCTED vs an explicit ASSUMPTION.
"""

import numpy as np
from . import data as D

GEN_ORDER = D.GEN_ORDER  # ["CHP", "Diesel", "Gas"]


def net_demand(hour_idx: int) -> float:
    """
    [RECONSTRUCTED from Sec 3.2, Eq. 3.1 — the formula actually adjacent to
    the results chapter]

    P_net(t) = Load(t) + P_Battery(t) - Solar(t) - Wind(t)

    P_Battery(t) is taken directly from Table 3.5 ("charging power"), i.e.
    positive = charging = additional load on the dispatchable units.
    This is the amount the three dispatchable generators (CHP, Diesel, Gas)
    must jointly supply at hour `hour_idx` (0-indexed, 0..23).
    """
    return (D.LOAD[hour_idx] + D.BATTERY_CH3[hour_idx]
            - D.SOLAR[hour_idx] - D.WIND[hour_idx])


def dispatchable_cost(P: np.ndarray) -> float:
    """
    [ORIGINAL — Sec 2.2.1, the u_i P_i^2 + v_i P_i + w_i term, summed over
    the three dispatchable units only]
    P: array-like of length 3, [P_CHP, P_Diesel, P_Gas], MW.
    """
    total = 0.0
    for name, p in zip(GEN_ORDER, P):
        g = D.GENERATORS[name]
        total += g["u"] * p ** 2 + g["v"] * p + g["w"]
    return total


def renewable_battery_cost(hour_idx: int, battery_discharging: bool = False) -> float:
    """
    [ORIGINAL — Sec 2.2.1, the + Csol*Psol + Cwind*Pwind + Cbat*Pbat term]

    Costed strictly per the thesis's own description:
      - Solar and wind are charged their linear cost whenever they generate
        (Csol * Psol(t), Cwind * Pwind(t)) -- this holds regardless of the
        battery's state, since solar/wind cost is not conditional on
        anything else in the thesis text.
      - Battery: "The battery also has an associated linear cost function
        WHEN DISCHARGING... When charging, the battery acts as a load
        component" (Sec 2.2). Under Chapter 3's fixed schedule (Table 3.5,
        all values >= 0, i.e. the battery only ever charges or is idle in
        this specific 24h profile -- see validation/battery_sign_convention.py)
        the battery NEVER discharges, so Cbat is never actually triggered
        for this dataset. `battery_discharging` is exposed as a parameter
        purely so this claim is falsifiable/checkable, not assumed silently.
    """
    cost = D.C_SOLAR * D.SOLAR[hour_idx] + D.C_WIND * D.WIND[hour_idx]
    if battery_discharging:
        # Only relevant if some hour's BATTERY_CH3 value were negative
        # (i.e. actually a discharge under the Ch.3 sign convention).
        # As documented in data.py, this never happens for this dataset.
        discharge_amount = max(0.0, -D.BATTERY_CH3[hour_idx])
        cost += D.C_BATTERY_DISCHARGE * discharge_amount
    return cost


def objective_variant_A(P: np.ndarray, hour_idx: int) -> float:
    """
    VARIANT A — "Full" objective, per thesis Sec 2.2.1 (static ELD chapter).
    F_total(t) = dispatchable_cost(P) + Csol*Psol(t) + Cwind*Pwind(t) + Cbat*Pbat(t)
    """
    return dispatchable_cost(P) + renewable_battery_cost(hour_idx)


def objective_variant_B(P: np.ndarray, hour_idx: int) -> float:
    """
    VARIANT B — "Dispatchable-only" objective, per thesis Sec 2.4.3 (MPC
    chapter's own stated objective function J_MPC).
    F_total(t) = dispatchable_cost(P)   [renewable/battery terms excluded]
    """
    return dispatchable_cost(P)


OBJECTIVES = {"A": objective_variant_A, "B": objective_variant_B}


def power_balance_violation(P: np.ndarray, hour_idx: int) -> float:
    """[RECONSTRUCTED — Eq. 2.1 / 3.1] Signed mismatch: sum(P) - required."""
    return float(np.sum(P) - net_demand(hour_idx))


def bound_violation(P: np.ndarray) -> float:
    """[ORIGINAL — Eq. 2.2] Sum of squared out-of-bound excursions."""
    total = 0.0
    for name, p in zip(GEN_ORDER, P):
        g = D.GENERATORS[name]
        total += max(0.0, p - g["Pmax"]) ** 2 + max(0.0, g["Pmin"] - p) ** 2
    return total


def penalized_fitness(P: np.ndarray, hour_idx: int, variant: str = "A",
                       penalty_factor: float = 10_000.0) -> float:
    """
    [ORIGINAL structure — Sec 2.3 penalty description; ASSUMPTION on the
    exact k and on a single shared penalty_factor per Table 3.6, since the
    thesis gives only one number ("Penalty Factor: 10,000") for what
    Sec 2.3 describes as two conceptually separate penalties.]

    fitness = objective(P) + penalty_factor * (balance_mismatch^2 + bound_violation)
    """
    obj = OBJECTIVES[variant](P, hour_idx)
    mismatch = power_balance_violation(P, hour_idx)
    penalty = penalty_factor * (mismatch ** 2) + penalty_factor * bound_violation(P)
    return obj + penalty


def bounds() -> np.ndarray:
    """[ORIGINAL — Table 2.1/3.1] Returns (3,2) array of [Pmin, Pmax] per unit."""
    return np.array([[D.GENERATORS[n]["Pmin"], D.GENERATORS[n]["Pmax"]]
                      for n in GEN_ORDER])


# ---------------------------------------------------------------------------
# Vectorized (population-batch) versions, used by the optimizers for speed.
# Mathematically identical to the scalar versions above (validated in
# validation/05_vectorization_check.py) -- these exist purely for
# performance, evaluating an entire (n_agents, 3) population in one call
# instead of looping in Python per agent.
# ---------------------------------------------------------------------------
_U = np.array([D.GENERATORS[n]["u"] for n in GEN_ORDER])
_V = np.array([D.GENERATORS[n]["v"] for n in GEN_ORDER])
_W = np.array([D.GENERATORS[n]["w"] for n in GEN_ORDER])
_PMIN = np.array([D.GENERATORS[n]["Pmin"] for n in GEN_ORDER])
_PMAX = np.array([D.GENERATORS[n]["Pmax"] for n in GEN_ORDER])


def dispatchable_cost_batch(Ps: np.ndarray) -> np.ndarray:
    """Ps: (n_agents, 3). Returns (n_agents,) cost array."""
    return np.sum(_U * Ps ** 2 + _V * Ps + _W, axis=1)


def bound_violation_batch(Ps: np.ndarray) -> np.ndarray:
    over = np.maximum(0.0, Ps - _PMAX)
    under = np.maximum(0.0, _PMIN - Ps)
    return np.sum(over ** 2 + under ** 2, axis=1)


def penalized_fitness_batch(Ps: np.ndarray, hour_idx: int, variant: str = "A",
                             penalty_factor: float = 10_000.0) -> np.ndarray:
    disp_cost = dispatchable_cost_batch(Ps)
    if variant == "A":
        offset = renewable_battery_cost(hour_idx)  # scalar, same for all agents
        obj = disp_cost + offset
    else:
        obj = disp_cost
    mismatch = np.sum(Ps, axis=1) - net_demand(hour_idx)
    penalty = penalty_factor * mismatch ** 2 + penalty_factor * bound_violation_batch(Ps)
    return obj + penalty
