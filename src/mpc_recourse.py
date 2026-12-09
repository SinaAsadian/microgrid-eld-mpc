"""
mpc_recourse.py — CORRECTED, physically/economically defensible imperfect-
foresight MPC (Option A: real-time recourse via dispatchable generation).

Distinguished explicitly from mpc_imperfect.py (the ORIGINAL, penalty-based
experiment), which is PRESERVED UNCHANGED and relabeled a
"numerical-penalty sensitivity experiment" -- not an economic result.

=== Model audit ===
Decision variables: P1(t),P2(t),P3(t) -- the three dispatchable thermal
  units' hourly output (MW), both at the planning stage and the recourse
  stage.
Predicted inputs: forecasted Load(t), Solar(t), Wind(t) (perturbed per
  src/forecast_error.py), used ONLY to compute the MPC's planned dispatch
  P_planned(t) over the Np=3h horizon.
Realized inputs: the TRUE (unperturbed) Load(t), Solar(t), Wind(t) from
  src/data.py Tables 3.2-3.4 -- these determine what the system actually
  needs, independent of what was forecast.
Battery: fixed, exogenous schedule (Table 3.5), UNCHANGED by forecast
  error in either the original or the corrected model -- confirmed
  consistent with the thesis's own statement that the battery follows a
  predetermined schedule regardless of MPC/forecast state.
Power-balance constraint: P1+P2+P3 + battery_contribution - solar - wind
  = Load, evaluated against the TRUE profiles at realization time.
Horizon: Np=3h, receding, PSO as the internal forecast-stage optimizer
  (unchanged from the original MPC).
Where forecast error enters: only in the PLANNING objective (what net
  demand the controller THINKS it needs to meet over the horizon).
Where mismatch currently occurs (ORIGINAL model): the planned P_t is
  implemented as-is; the gap between P_t and the TRUE required demand is
  charged a quadratic penalty (lambda=10,000) -- a numerical
  constraint-handling device, not a real cost.

=== Why lambda=10,000 is inappropriate here ===
lambda=10,000 was calibrated (inherited from the thesis, Table 3.6) to
drive a DETERMINISTIC optimizer's residual numerical mismatch to ~1e-9 MW
-- i.e. to make "not exactly balanced" prohibitively expensive so the
solver never settles for an infeasible point. Under forecast error, a
mismatch of ~0.15-0.25 MW is not solver imprecision -- it is the REAL,
physically unavoidable planning error. Charging it at the SAME
astronomical per-MW-squared rate designed to suppress numerical noise
produces costs (~$225 for a single hour's 0.15 MW gap) with no
relationship to what a real system would actually pay to correct that gap.

=== Corrected mechanism: Option A, real-time recourse ===
1. MPC plans P_planned(t) using the forecast (unchanged from the original
   MPC code, src/mpc_imperfect.py's planning stage).
2. The TRUE net demand D_true(t) is realized (independent of the
   forecast).
3. RECOURSE: the three dispatchable units are re-dispatched, in real
   time, to exactly meet D_true(t), subject to their existing [Pmin,Pmax]
   bounds (no new capacity is invented -- this is the same headroom
   already used for planning). The recourse dispatch is chosen to
   MINIMIZE the true generation cost (a real, physically meaningful
   objective -- not a penalty), using SLSQP (the validated, provably-
   global deterministic reference for this convex problem; see
   validation/04_algorithm_checks.py).
4. If D_true(t) cannot be met within [Pmin,Pmax] (total capacity
   exceeded), this is recorded as a genuine INFEASIBILITY EVENT (unserved
   load or curtailment), not hidden behind a penalty number. Confirmed
   analytically and numerically that D_true(t) in
   [1.92, 2.694] MW is always within total capacity [0, 3.5] MW for this
   specific 24h benchmark, so infeasibility is not expected to occur --
   but the check is performed explicitly on every hour, not assumed.

=== Mathematical note on what this predicts, stated BEFORE running ===
Because (a) there are no ramp-rate limits, unit-commitment costs, or
start-up costs anywhere in the surviving thesis specification, and
(b) the recourse feasible region [Pmin,Pmax] is identical to the planning
feasible region, minimizing "additional cost from P_planned" and freshly
re-optimizing against D_true(t) are PROVABLY THE SAME optimization problem
(the sunk cost of P_planned(t) is a constant that does not affect the
argmin -- same algebraic argument as the exploratory-phase Objective Variant A/B
offset proof). Therefore the corrected recourse dispatch is expected,
before running, to equal the STATIC-OPTIMAL dispatch for D_true(t) at
every hour, REGARDLESS of forecast error level -- meaning this system's
own documented (lack of) frictions may make the "economic cost of
imperfect foresight" close to zero once correctly formulated. This
prediction is stated here, before execution, precisely so the Monte Carlo
run below is a genuine empirical check of it, not a foregone conclusion
dressed up after the fact.
"""
import numpy as np
from scipy.optimize import minimize
from . import data as D, model as M
from .algorithms.pso import pso
from .forecast_error import perturbed_profiles


def _slsqp_recourse(target_demand):
    """Re-dispatch the 3 dispatchable units to exactly meet target_demand,
    minimizing true generation cost, subject to existing [Pmin,Pmax]
    bounds. Returns (P*, cost*, feasible: bool)."""
    us = np.array([D.GENERATORS[n]["u"] for n in D.GEN_ORDER])
    vs = np.array([D.GENERATORS[n]["v"] for n in D.GEN_ORDER])
    ws = np.array([D.GENERATORS[n]["w"] for n in D.GEN_ORDER])
    bnds_scipy = [(D.GENERATORS[n]["Pmin"], D.GENERATORS[n]["Pmax"]) for n in D.GEN_ORDER]
    pmax_total = sum(D.GENERATORS[n]["Pmax"] for n in D.GEN_ORDER)
    pmin_total = sum(D.GENERATORS[n]["Pmin"] for n in D.GEN_ORDER)

    feasible = (pmin_total - 1e-9) <= target_demand <= (pmax_total + 1e-9)

    def obj(P):
        return np.sum(us * P ** 2 + vs * P + ws)

    cons = {"type": "eq", "fun": lambda P: np.sum(P) - target_demand}
    x0 = np.clip(np.array([target_demand / 3] * 3), 0, None)
    res = minimize(obj, x0, method="SLSQP", bounds=bnds_scipy,
                    constraints=[cons], options={"ftol": 1e-12, "maxiter": 500})
    return res.x, res.fun, feasible


def mpc_dispatch_recourse(level, Np=3, pop=150, max_iter=250, seed=None):
    """
    CORRECTED imperfect-foresight MPC with physical recourse.
    Returns per-hour realized cost (true economic cost, no penalty
    artifact), planned dispatch, recourse dispatch, imbalance-before-
    recourse, and feasibility flags.
    """
    rng = np.random.default_rng(seed)
    load_f, solar_f, wind_f = perturbed_profiles(level, rng)
    net_demand_forecast = load_f + D.BATTERY_CH3 - solar_f - wind_f

    bnds3 = M.bounds()
    planned_dispatch = np.zeros((24, 3))
    recourse_dispatch = np.zeros((24, 3))
    realized_cost = np.zeros(24)
    imbalance_before_recourse = np.zeros(24)
    feasible_flags = np.ones(24, dtype=bool)

    for t in range(24):
        horizon_hours = [min(t + k, 23) for k in range(Np)]
        n_h = len(horizon_hours)
        bnds_h = np.tile(bnds3, (n_h, 1))

        def fitness_batch(flat_Ps, horizon_hours=horizon_hours):
            n_agents = flat_Ps.shape[0]
            Ps = flat_Ps.reshape(n_agents, len(horizon_hours), 3)
            total = np.zeros(n_agents)
            for k, h in enumerate(horizon_hours):
                Pk = Ps[:, k, :]
                disp = M.dispatchable_cost_batch(Pk)
                mismatch = np.sum(Pk, axis=1) - net_demand_forecast[h]  # PLAN on forecast
                bviol = M.bound_violation_batch(Pk)
                total += disp + 10_000.0 * mismatch ** 2 + 10_000.0 * bviol
            return total

        seed_t = int(rng.integers(0, 2**31 - 1))
        best_flat, _, _ = pso(fitness_batch, bnds_h, n_agents=pop,
                               max_iter=max_iter, seed=seed_t)
        P_planned = best_flat.reshape(n_h, 3)[0]
        planned_dispatch[t] = P_planned

        D_true = M.net_demand(t)  # TRUE realized net demand, independent of forecast
        imbalance_before_recourse[t] = D_true - np.sum(P_planned)

        # RECOURSE: re-dispatch to meet D_true, minimizing true cost, within bounds.
        P_recourse, cost_t, feasible = _slsqp_recourse(D_true)
        recourse_dispatch[t] = P_recourse
        realized_cost[t] = cost_t
        feasible_flags[t] = feasible

    return dict(
        planned_dispatch=planned_dispatch, recourse_dispatch=recourse_dispatch,
        realized_cost=realized_cost, total_realized_cost=realized_cost.sum(),
        imbalance_before_recourse=imbalance_before_recourse,
        max_abs_imbalance_before_recourse=np.max(np.abs(imbalance_before_recourse)),
        mean_abs_imbalance_before_recourse=np.mean(np.abs(imbalance_before_recourse)),
        feasible_flags=feasible_flags, all_feasible=bool(np.all(feasible_flags)),
    )
