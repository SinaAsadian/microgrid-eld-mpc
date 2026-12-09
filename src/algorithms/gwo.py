"""
gwo.py — Grey Wolf Optimizer, per thesis Sec 2.3.1 (equations) and
Table 3.6 (hyperparameters as actually used: 100 wolves, 200 iterations).
[RECONSTRUCTED implementation of ORIGINAL equations]

Vectorized across the whole population per iteration (not per-agent Python
loops) for performance; mathematically identical update rule to the
per-agent form (see validation/05_vectorization_check.py).
"""
import numpy as np


def gwo(fitness_batch_fn, bounds, n_agents=100, max_iter=200, seed=None):
    """
    fitness_batch_fn: callable(P: np.ndarray[n_agents,3]) -> np.ndarray[n_agents]
    bounds: (3,2) array of [Pmin, Pmax] per dimension
    """
    rng = np.random.default_rng(seed)
    dim = bounds.shape[0]
    lo, hi = bounds[:, 0], bounds[:, 1]

    pos = rng.uniform(lo, hi, size=(n_agents, dim))
    fit = fitness_batch_fn(pos)

    order = np.argsort(fit)
    alpha, beta, delta = pos[order[0]].copy(), pos[order[1]].copy(), pos[order[2]].copy()
    f_alpha = fit[order[0]]

    history = [f_alpha]
    conv_iter = 0
    for t in range(max_iter):
        a = 2 - t * (2.0 / max_iter)

        r1 = rng.random((n_agents, dim)); r2 = rng.random((n_agents, dim))
        A1, C1 = 2 * a * r1 - a, 2 * r2
        X1 = alpha - A1 * np.abs(C1 * alpha - pos)

        r1 = rng.random((n_agents, dim)); r2 = rng.random((n_agents, dim))
        A2, C2 = 2 * a * r1 - a, 2 * r2
        X2 = beta - A2 * np.abs(C2 * beta - pos)

        r1 = rng.random((n_agents, dim)); r2 = rng.random((n_agents, dim))
        A3, C3 = 2 * a * r1 - a, 2 * r2
        X3 = delta - A3 * np.abs(C3 * delta - pos)

        pos = (X1 + X2 + X3) / 3.0
        pos = np.clip(pos, lo, hi)  # repair mechanism, Sec 2.3

        fit = fitness_batch_fn(pos)
        order = np.argsort(fit)
        if fit[order[0]] < f_alpha:
            conv_iter = t + 1
        alpha, beta, delta = pos[order[0]].copy(), pos[order[1]].copy(), pos[order[2]].copy()
        f_alpha = fit[order[0]]
        history.append(f_alpha)

    return alpha, f_alpha, {"history": history, "convergence_iter": conv_iter}
