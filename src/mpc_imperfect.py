"""
mpc_imperfect.py — MPC under imperfect foresight (frozen protocol Scenario C).

Design (standard practice for evaluating imperfect-information MPC):
- The controller PLANS each hour's horizon using a forecasted (perturbed)
  net-demand profile.
- Only the first hour of each plan is implemented (as in perfect-foresight
  MPC).
- The REALIZED cost/feasibility at each implemented hour is evaluated
  against the TRUE (unperturbed) net demand -- i.e., if the forecast was
  wrong, the implemented dispatch may leave a real power-balance mismatch,
  which is penalized exactly as any other constraint violation would be.
  This mismatch represents the real-world imbalance/reserve cost of
  having planned on an inaccurate forecast.
"""
import numpy as np
from . import data as D, model as M
from .algorithms.pso import pso
from .forecast_error import perturbed_profiles


def mpc_dispatch_imperfect(level, Np=3, pop=150, max_iter=250,
                            penalty=10_000.0, variant="B", seed=None):
    rng = np.random.default_rng(seed)
    load_f, solar_f, wind_f = perturbed_profiles(level, rng)
    net_demand_forecast = load_f + D.BATTERY_CH3 - solar_f - wind_f  # forecasted

    bnds3 = M.bounds()
    dispatch = np.zeros((24, 3))
    realized_cost = np.zeros(24)
    realized_mismatch = np.zeros(24)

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
                total += disp + penalty * mismatch ** 2 + penalty * bviol
            return total

        seed_t = int(rng.integers(0, 2**31 - 1))
        best_flat, _, _ = pso(fitness_batch, bnds_h, n_agents=pop,
                               max_iter=max_iter, seed=seed_t)
        best_seq = best_flat.reshape(n_h, 3)
        P_t = best_seq[0]
        dispatch[t] = P_t

        # REALIZE against the TRUE net demand (protocol Sec 8/9 design)
        realized_cost[t] = M.dispatchable_cost(P_t)  # fuel cost depends only on P_t
        true_mismatch = np.sum(P_t) - M.net_demand(t)  # vs TRUE profile, not forecast
        realized_mismatch[t] = true_mismatch
        realized_cost[t] += penalty * true_mismatch ** 2  # real imbalance penalty

    return dict(
        dispatch=dispatch, realized_cost=realized_cost,
        realized_mismatch=realized_mismatch,
        total_realized_cost=realized_cost.sum(),
        max_abs_mismatch=np.max(np.abs(realized_mismatch)),
        mean_abs_mismatch=np.mean(np.abs(realized_mismatch)),
        forecast_load=load_f, forecast_solar=solar_f, forecast_wind=wind_f,
    )
