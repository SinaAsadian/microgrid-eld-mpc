"""
mpc.py — Simplified MPC per thesis Sec 2.4 and Table 3.7.

[ORIGINAL parameters, Table 3.7]: prediction horizon Np=3h (not the
"4/6/12" range in the methodology-chapter Table 2.3), internal optimizer = PSO with 150
particles / 250 iterations, perfect foresight, fixed battery schedule.

Objective: [ORIGINAL, Sec 2.4.3] sums dispatchable-unit cost ONLY over the
horizon -- i.e. this is Variant B by construction, per the thesis's own
J_MPC formula. We ALSO run a Variant-A MPC (adding the renewable/battery
cost terms over the horizon) purely as an apples-to-apples check
against the static Variant-A results -- flagged clearly as an extension beyond what the
thesis itself specifies for MPC.
"""
import numpy as np
from . import data as D, model as M
from .algorithms.pso import pso


def mpc_dispatch(Np=3, pop=150, max_iter=250, penalty=10_000.0,
                  variant="B", seed=None):
    """
    Runs the receding-horizon MPC over the full 24h cycle.
    Returns: dispatch (24,3) array, hourly_cost (24,) array, total_cost.
    """
    rng = np.random.default_rng(seed)
    bnds3 = M.bounds()
    dispatch = np.zeros((24, 3))
    hourly_cost = np.zeros(24)

    for t in range(24):
        horizon_hours = [min(t + k, 23) for k in range(Np)]  # truncate at day end
        # [ASSUMPTION, flagged]: thesis Sec 2.4.5 allows "truncated horizon or
        # periodic extension" for the final hours without specifying which;
        # we use truncation (repeat the last hour's data) as the simpler,
        # explicitly-flagged choice.
        n_h = len(horizon_hours)
        bnds_h = np.tile(bnds3, (n_h, 1))  # (3*n_h, 2)

        def fitness_batch(flat_Ps, horizon_hours=horizon_hours, variant=variant):
            n_agents = flat_Ps.shape[0]
            Ps = flat_Ps.reshape(n_agents, len(horizon_hours), 3)
            total = np.zeros(n_agents)
            for k, h in enumerate(horizon_hours):
                Pk = Ps[:, k, :]
                disp = M.dispatchable_cost_batch(Pk)
                if variant == "A":
                    disp = disp + M.renewable_battery_cost(h)
                mismatch = np.sum(Pk, axis=1) - M.net_demand(h)
                bviol = M.bound_violation_batch(Pk)
                total += disp + penalty * mismatch ** 2 + penalty * bviol
            return total

        seed_t = None if seed is None else int(rng.integers(0, 2**31 - 1))
        best_flat, best_fit, _ = pso(fitness_batch, bnds_h, n_agents=pop,
                                      max_iter=max_iter, seed=seed_t)
        best_seq = best_flat.reshape(len(horizon_hours), 3)
        P_t = best_seq[0]  # implement only the first hour, Sec 2.4.5 step 3
        dispatch[t] = P_t
        hourly_cost[t] = M.OBJECTIVES[variant](P_t, t)

    return dispatch, hourly_cost, hourly_cost.sum()
