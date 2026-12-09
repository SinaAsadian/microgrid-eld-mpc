"""
pso.py — Particle Swarm Optimization, per thesis Sec 2.3.2 (equations) and
Table 3.6 (w=0.729, c1=c2=1.494). Population/iterations passed by caller
(100/200 for static ELD per Table 3.6; 150/250 for the MPC internal
optimizer per Table 3.7).

[ASSUMPTION, flagged]: Vmax (velocity clamp) is never given a concrete
number anywhere in the thesis (only "10-20% of variable range", Sec 2.3.2).
We use 15% of each dimension's [Pmin,Pmax] range (midpoint of that stated
range), and this choice is explicitly logged as an assumption.
"""
import numpy as np


def pso(fitness_batch_fn, bounds, n_agents=100, max_iter=200, seed=None,
        w=0.729, c1=1.494, c2=1.494, vmax_fraction=0.15):
    rng = np.random.default_rng(seed)
    dim = bounds.shape[0]
    lo, hi = bounds[:, 0], bounds[:, 1]
    vmax = vmax_fraction * (hi - lo)  # [ASSUMPTION] -- see module docstring

    pos = rng.uniform(lo, hi, size=(n_agents, dim))
    vel = rng.uniform(-vmax, vmax, size=(n_agents, dim))
    fit = fitness_batch_fn(pos)

    pbest_pos = pos.copy()
    pbest_fit = fit.copy()
    g_idx = np.argmin(pbest_fit)
    gbest_pos, gbest_fit = pbest_pos[g_idx].copy(), pbest_fit[g_idx]

    history = [gbest_fit]
    conv_iter = 0
    for t in range(max_iter):
        r1, r2 = rng.random((n_agents, dim)), rng.random((n_agents, dim))
        vel = (w * vel + c1 * r1 * (pbest_pos - pos)
               + c2 * r2 * (gbest_pos - pos))
        vel = np.clip(vel, -vmax, vmax)
        pos = pos + vel
        pos = np.clip(pos, lo, hi)  # repair mechanism, Sec 2.3

        fit = fitness_batch_fn(pos)
        improved = fit < pbest_fit
        pbest_pos[improved] = pos[improved]
        pbest_fit[improved] = fit[improved]

        g_idx = np.argmin(pbest_fit)
        if pbest_fit[g_idx] < gbest_fit:
            conv_iter = t + 1
            gbest_fit = pbest_fit[g_idx]
            gbest_pos = pbest_pos[g_idx].copy()
        history.append(gbest_fit)

    return gbest_pos, gbest_fit, {"history": history, "convergence_iter": conv_iter}
