"""
mpc_slsqp.py — Receding-horizon MPC, perfect foresight, using SLSQP as the
internal per-step solver instead of PSO.

RATIONALE (confirmatory experiment to resolve a
potential confound): the originally reconstructed MPC (src/mpc.py) uses
PSO internally, while the static reference uses SLSQP. Because the
reconstructed system has NO intertemporal coupling (no ramp limits, no
unit commitment, no battery decision variable, no storage state, no
startup/shutdown costs), the Np=3 joint horizon objective
    sum_{k=0}^{Np-1} dispatchable_cost(P_k)
subject to hourly-separable equality constraints sum(P_k) = D(t+k) and
per-hour box bounds, is itself SEPARABLE across k: the joint minimizer's
first-hour component P_0* is mathematically identical to the single-hour
static optimum for that hour, PROVIDED the horizon optimization is solved
exactly. This module tests that prediction directly by replacing PSO with
SLSQP (the same solver used for the static deterministic reference) as
the internal per-step optimizer, with EXACT (not penalized) equality
constraints -- i.e. matching the static reference's own solution method,
not the metaheuristics' penalized formulation.

If MPC+SLSQP reproduces the static SLSQP total exactly (as the separability
argument predicts), this demonstrates that the previously observed MPC-vs-
static gap under PSO was a solver-precision artifact, not a structural
consequence of the 3-hour horizon. This is checked empirically here, not
assumed.
"""
import numpy as np
from scipy.optimize import minimize
from . import data as D, model as M


def _slsqp_horizon_solve(horizon_hours, forecast_net_demand):
    """
    Jointly solve the Np-hour horizon problem exactly via SLSQP:
      minimize sum_k dispatchable_cost(P_k)
      s.t. sum(P_k) = forecast_net_demand[k] for each k in horizon
           P_min <= P_k <= P_max for each k
    Returns the full (n_h, 3) solution array.
    """
    us = np.array([D.GENERATORS[n]["u"] for n in D.GEN_ORDER])
    vs = np.array([D.GENERATORS[n]["v"] for n in D.GEN_ORDER])
    ws = np.array([D.GENERATORS[n]["w"] for n in D.GEN_ORDER])
    n_h = len(horizon_hours)
    bnds_scipy = [(D.GENERATORS[n]["Pmin"], D.GENERATORS[n]["Pmax"])
                  for _ in range(n_h) for n in D.GEN_ORDER]

    def obj(x):
        P = x.reshape(n_h, 3)
        return np.sum(us * P ** 2 + vs * P + ws)

    cons = []
    for k, h in enumerate(horizon_hours):
        target = forecast_net_demand[h]
        cons.append({
            "type": "eq",
            "fun": (lambda x, k=k, target=target:
                    np.sum(x.reshape(n_h, 3)[k]) - target)
        })

    x0 = np.tile(np.array([forecast_net_demand[h] / 3 for h in horizon_hours])
                 .reshape(n_h, 1), (1, 3)).flatten()
    res = minimize(obj, x0, method="SLSQP", bounds=bnds_scipy,
                    constraints=cons, options={"ftol": 1e-12, "maxiter": 500})
    return res.x.reshape(n_h, 3)


def mpc_dispatch_slsqp(Np=3, variant="B"):
    """
    Deterministic (no randomness, no seed needed) receding-horizon MPC
    under perfect foresight, using SLSQP for the joint horizon solve at
    every step. variant='B' matches the dispatchable-only convention used
    throughout the confirmatory experiments (Section 5/6.1 of the paper).
    """
    assert variant == "B", "Only the locked dispatchable-only convention is supported here."
    forecast_net_demand = np.array([M.net_demand(h) for h in range(24)])  # perfect foresight

    dispatch = np.zeros((24, 3))
    hourly_cost = np.zeros(24)
    max_abs_violation = 0.0

    for t in range(24):
        horizon_hours = [min(t + k, 23) for k in range(Np)]
        P_seq = _slsqp_horizon_solve(horizon_hours, forecast_net_demand)
        P_t = P_seq[0]
        dispatch[t] = P_t
        hourly_cost[t] = M.dispatchable_cost(P_t)
        violation = abs(np.sum(P_t) - forecast_net_demand[t])
        max_abs_violation = max(max_abs_violation, violation)

    return dict(
        dispatch=dispatch, hourly_cost=hourly_cost, total_cost=hourly_cost.sum(),
        max_abs_violation=max_abs_violation,
    )
