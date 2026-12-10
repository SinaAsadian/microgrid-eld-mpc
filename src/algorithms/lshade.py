"""
lshade.py - L-SHADE (Tanabe & Fukunaga, 2014, IEEE CEC), implemented from
the published description:
  * current-to-pbest/1/bin mutation with an external archive,
  * success-history parameter adaptation (memory size H = 6, initial
    M_CR = M_F = 0.5; CR ~ N(M_CR, 0.1), F ~ Cauchy(M_F, 0.1)),
  * weighted Lehmer-mean memory updates (weights = fitness improvements),
    with the 'terminal' value for M_CR when all successful CR are zero,
  * linear population size reduction from 18*D to 4,
  * archive rate 2.6, p = 0.11, bound handling by midpoint to the parent.
Interface: lshade(f, bounds, max_evals, seed) -> (x_best, f_best, info).
"""
import numpy as np

def lshade(fitness_batch_fn, bounds, max_evals, seed=None, r_ninit=18, n_min=4, H=6, p=0.11, arc_rate=2.6,
           n_init=None):
    rng = np.random.default_rng(seed)
    lo, hi = bounds[:, 0].astype(float), bounds[:, 1].astype(float)
    D = len(lo)
    NP0 = n_init if n_init is not None else int(round(r_ninit * D))
    NP = NP0
    X = rng.uniform(lo, hi, (NP, D)); fx = fitness_batch_fn(X); nfe = NP
    M_CR = np.full(H, 0.5); M_F = np.full(H, 0.5); TERM = -1.0; k = 0
    A = np.empty((0, D)); hist = [float(fx.min())]
    while nfe < max_evals:
        r = rng.integers(0, H, NP)
        mcr = M_CR[r]
        CR = np.where(mcr == TERM, 0.0, np.clip(rng.normal(mcr, 0.1), 0, 1))
        F = np.empty(NP)
        for i in range(NP):
            f = -1.0
            while f <= 0:
                f = M_F[r[i]] + 0.1 * np.tan(np.pi * (rng.random() - 0.5))
            F[i] = min(f, 1.0)
        order = np.argsort(fx)
        npb = max(2, int(round(p * NP)))
        pbest = X[order[rng.integers(0, npb, NP)]]
        r1 = np.empty(NP, int); r2 = np.empty(NP, int)
        PA = np.vstack([X, A]) if len(A) else X
        for i in range(NP):
            a = i
            while a == i:
                a = rng.integers(0, NP)
            b = i
            while b == i or b == a:
                b = rng.integers(0, len(PA))
            r1[i], r2[i] = a, b
        V = X + F[:, None] * (pbest - X) + F[:, None] * (X[r1] - PA[r2])
        V = np.where(V < lo, (lo + X) / 2, V); V = np.where(V > hi, (hi + X) / 2, V)
        jr = rng.integers(0, D, NP)
        mask = rng.random((NP, D)) < CR[:, None]
        mask[np.arange(NP), jr] = True
        U = np.where(mask, V, X)
        fu = fitness_batch_fn(U); nfe += NP
        better = fu < fx; ok = fu <= fx
        if better.any():
            A = np.vstack([A, X[better]])
            df = np.abs(fx[better] - fu[better]); w = df / df.sum()
            SF, SCR = F[better], CR[better]
            M_F[k] = np.sum(w * SF ** 2) / np.sum(w * SF)
            if M_CR[k] == TERM or SCR.max() == 0:
                M_CR[k] = TERM
            else:
                M_CR[k] = np.sum(w * SCR ** 2) / np.sum(w * SCR)
            k = (k + 1) % H
        X = np.where(ok[:, None], U, X); fx = np.where(ok, fu, fx)
        # linear population size reduction
        new_NP = int(round(((n_min - NP0) / max_evals) * nfe + NP0)); new_NP = max(n_min, new_NP)
        if new_NP < NP:
            keep = np.argsort(fx)[:new_NP]; X, fx = X[keep], fx[keep]; NP = new_NP
        amax = int(round(arc_rate * NP))
        if len(A) > amax:
            A = A[rng.choice(len(A), amax, replace=False)]
        hist.append(float(fx.min()))
    b = int(np.argmin(fx))
    return X[b], float(fx[b]), {"history": hist, "evals": nfe}
