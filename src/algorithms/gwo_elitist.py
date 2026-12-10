"""
gwo_elitist.py - Grey Wolf Optimizer in the reference formulation of
Mirjalili et al. (2014): alpha, beta and delta are the three best solutions
found so far (they are replaced only by better solutions), not merely the
three best of the current population. Used in Case C to test the effect of
this implementation detail; src/algorithms/gwo.py (current-population
leaders) is kept unchanged for Case A.
"""
import numpy as np

def gwo_elitist(fitness_batch_fn, bounds, n_agents=100, max_iter=200, seed=None):
    rng = np.random.default_rng(seed)
    dim = bounds.shape[0]
    lo, hi = bounds[:, 0], bounds[:, 1]
    pos = rng.uniform(lo, hi, size=(n_agents, dim))
    fit = fitness_batch_fn(pos)
    order = np.argsort(fit)
    leaders = pos[order[:3]].copy(); lfit = fit[order[:3]].copy()
    history = [lfit[0]]; conv_iter = 0
    for t in range(max_iter):
        a = 2 - t * (2.0 / max_iter)
        X = np.zeros_like(pos)
        for L in leaders:
            r1 = rng.random((n_agents, dim)); r2 = rng.random((n_agents, dim))
            A, C = 2 * a * r1 - a, 2 * r2
            X += L - A * np.abs(C * L - pos)
        pos = np.clip(X / 3.0, lo, hi)
        fit = fitness_batch_fn(pos)
        # merge current population with the archived leaders and keep the best three
        cand = np.vstack([leaders, pos]); cfit = np.concatenate([lfit, fit])
        idx = np.argsort(cfit)[:3]
        if cfit[idx[0]] < lfit[0]:
            conv_iter = t + 1
        leaders, lfit = cand[idx].copy(), cfit[idx].copy()
        history.append(lfit[0])
    return leaders[0], lfit[0], {"history": history, "convergence_iter": conv_iter}
