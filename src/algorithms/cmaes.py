"""
cmaes.py - wrapper around the reference CMA-ES implementation of N. Hansen
(python package 'cma'), used with default strategy parameters. Variables are
scaled to [0, 1]; the initial mean is uniform at random, sigma0 = 0.3; box
constraints are handled by the package's BoundTransform; the run stops before
the evaluation budget would be exceeded. With the default population size (4 + 3 ln D) the runs use
IPOP-style restarts (at most 9, population doubled each time) when the package's internal
termination criteria fire before the budget is exhausted.
"""
import numpy as np
import cma

def cmaes(fitness_batch_fn, bounds, max_evals, seed=None, sigma0=0.3, restarts=True):
    rng = np.random.default_rng(seed)
    lo, hi = bounds[:, 0].astype(float), bounds[:, 1].astype(float)
    span = np.where(hi > lo, hi - lo, 1.0)
    D = len(lo); nfe = 0; best_x, best_f = None, np.inf; popsize = None; hist = []; n_restart = 0
    while max_evals - nfe >= 4 + int(3 * np.log(D)):
        opts = {"bounds": [0, 1], "seed": int(rng.integers(1, 2**31 - 1)), "verbose": -9,
                "maxfevals": max_evals - nfe, "tolfun": 1e-11}
        if popsize is not None:
            opts["popsize"] = popsize
        es = cma.CMAEvolutionStrategy(rng.uniform(0, 1, D), sigma0, opts)
        while not es.stop() and nfe + es.popsize <= max_evals:
            Z = np.array(es.ask())
            X = lo + np.clip(Z, 0, 1) * span
            f = fitness_batch_fn(X)
            nfe += len(Z)
            es.tell(list(Z), list(f))
            i = int(np.argmin(f))
            if f[i] < best_f:
                best_f, best_x = float(f[i]), X[i].copy()
            hist.append(best_f)
        if not restarts or n_restart >= 9:
            break
        n_restart += 1
        popsize = 2 * (es.popsize)
        if popsize > (max_evals - nfe) // 10:
            break  # too little budget left for a meaningful restart
    return best_x, best_f, {"history": hist, "evals": nfe}
