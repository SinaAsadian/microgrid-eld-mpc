"""
csa.py — Cuckoo Search Algorithm, per thesis Sec 2.3.3 (equations) and
Table 3.6 (50 nests, pa=0.25, Levy exponent beta=1.5, step alpha=0.01).
[RECONSTRUCTED implementation of ORIGINAL equations, using the standard
Mantegna algorithm for Levy-stable step generation.]
"""
import math
import numpy as np


def _levy_steps(rng, n_agents, dim, beta=1.5):
    num = math.gamma(1 + beta) * math.sin(math.pi * beta / 2)
    den = math.gamma((1 + beta) / 2) * beta * (2 ** ((beta - 1) / 2))
    sigma_u = (num / den) ** (1 / beta)
    u = rng.normal(0, sigma_u, size=(n_agents, dim))
    v = rng.normal(0, 1, size=(n_agents, dim))
    return u / (np.abs(v) ** (1 / beta))


def csa(fitness_batch_fn, bounds, n_agents=50, max_iter=200, seed=None,
        pa=0.25, beta=1.5, alpha=0.01):
    rng = np.random.default_rng(seed)
    dim = bounds.shape[0]
    lo, hi = bounds[:, 0], bounds[:, 1]

    nests = rng.uniform(lo, hi, size=(n_agents, dim))
    fit = fitness_batch_fn(nests)
    best_idx = np.argmin(fit)
    best_pos, best_fit = nests[best_idx].copy(), fit[best_idx]

    history = [best_fit]
    conv_iter = 0
    for t in range(max_iter):
        steps = _levy_steps(rng, n_agents, dim, beta)
        new_nests = nests + alpha * steps * (nests - best_pos)
        new_nests = np.clip(new_nests, lo, hi)
        new_fit = fitness_batch_fn(new_nests)

        improved = new_fit < fit
        nests[improved] = new_nests[improved]
        fit[improved] = new_fit[improved]

        n_abandon = int(pa * n_agents)
        if n_abandon > 0:
            worst_idx = np.argsort(fit)[-n_abandon:]
            replacement = rng.uniform(lo, hi, size=(n_abandon, dim))
            nests[worst_idx] = replacement
            fit[worst_idx] = fitness_batch_fn(replacement)

        cur_best_idx = np.argmin(fit)
        if fit[cur_best_idx] < best_fit:
            conv_iter = t + 1
            best_fit = fit[cur_best_idx]
            best_pos = nests[cur_best_idx].copy()
        history.append(best_fit)

    return best_pos, best_fit, {"history": history, "convergence_iter": conv_iter}
