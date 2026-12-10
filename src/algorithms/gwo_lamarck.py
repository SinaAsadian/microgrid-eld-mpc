"""
gwo_lamarck.py - GWO (current-population leaders) and GWO-elitist with
LAMARCKIAN repair: after every position update the repaired candidate is
written back into the population before evaluation (in the Baldwinian
scheme used elsewhere, only the evaluation uses the repaired schedule).
repair_fn maps a population (n, dim) to repaired positions (n, dim).
"""
import numpy as np

def gwo_lamarck(cost_fn, repair_fn, bounds, n_agents=100, max_iter=1000, seed=None, elitist=False):
    rng = np.random.default_rng(seed)
    dim = bounds.shape[0]; lo, hi = bounds[:, 0], bounds[:, 1]
    pos = repair_fn(rng.uniform(lo, hi, (n_agents, dim)))
    fit = cost_fn(pos)
    o = np.argsort(fit); L = pos[o[:3]].copy(); Lf = fit[o[:3]].copy()
    for t in range(max_iter):
        a = 2 - t * (2.0 / max_iter)
        X = np.zeros_like(pos)
        for Lk in L:
            r1 = rng.random((n_agents, dim)); r2 = rng.random((n_agents, dim))
            A, Cc = 2 * a * r1 - a, 2 * r2
            X += Lk - A * np.abs(Cc * Lk - pos)
        pos = repair_fn(np.clip(X / 3.0, lo, hi))
        fit = cost_fn(pos)
        if elitist:
            cand = np.vstack([L, pos]); cf = np.concatenate([Lf, fit]); idx = np.argsort(cf)[:3]
            L, Lf = cand[idx].copy(), cf[idx].copy()
        else:
            idx = np.argsort(fit)[:3]; L, Lf = pos[idx].copy(), fit[idx].copy()
    return L[0], float(Lf[0]), {}
