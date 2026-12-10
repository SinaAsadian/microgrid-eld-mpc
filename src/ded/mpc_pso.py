"""
Case B - receding-horizon MPC whose window problem is solved by PSO with the
quadratic penalty used throughout this study (lambda = 10,000 per MW^2 of
violation). Decision variables per hour: 10 unit outputs and the battery's
net power pb (positive = discharge). Battery energy update:
  E(t+1) = E(t) - pb/ETA_D   if pb >= 0,   E(t) - ETA_C*pb   if pb < 0.
The implemented first-hour decision is applied as proposed; any residual
power-balance mismatch is reported, not hidden.
"""
import numpy as np
from . import data10 as D
from .caseB import ETA_C, ETA_D
from ..algorithms.pso import pso

LAM = 10_000.0

def _window_fitness(demand, bat, P_prev, E_start, E_end_min, E_end_eq):
    T = len(demand); nv = D.N_UNITS + 1
    def f(X):
        n = X.shape[0]
        Y = X.reshape(n, T, nv)
        P, pb = Y[:, :, :D.N_UNITS], Y[:, :, D.N_UNITS]
        cost = D.smooth_cost(P).sum(axis=1)
        mism = P.sum(axis=2) + pb - demand
        pen = (mism ** 2).sum(axis=1)
        if P_prev is not None:
            d0 = P[:, 0, :] - P_prev
            pen += (np.maximum(0, d0 - D.UR) ** 2 + np.maximum(0, -d0 - D.DR) ** 2).sum(axis=1)
        if T > 1:
            dP = np.diff(P, axis=1)
            pen += (np.maximum(0, dP - D.UR) ** 2 + np.maximum(0, -dP - D.DR) ** 2).sum(axis=(1, 2))
        dE = np.where(pb >= 0, -pb / ETA_D, -ETA_C * pb)
        E = E_start + np.cumsum(dE, axis=1)
        pen += (np.maximum(0, bat["Emin"] - E) ** 2 + np.maximum(0, E - bat["Emax"]) ** 2).sum(axis=1)
        if E_end_eq is not None:
            pen += (E[:, -1] - E_end_eq) ** 2
        elif E_end_min is not None:
            pen += np.maximum(0, E_end_min - E[:, -1]) ** 2
        return cost + LAM * pen
    lo = np.tile(np.append(D.PMIN, -bat["PB"]), T); hi = np.tile(np.append(D.PMAX, bat["PB"]), T)
    return f, np.column_stack([lo, hi])

def mpc_pso(bat, Np, seed, pop=150, iters=250, demand_true=D.DEMAND):
    rng = np.random.default_rng(seed)
    P_prev, E_now = None, bat["E0"]
    Ps, pbs, Es, mism, rampv = [], [], [bat["E0"]], [], []
    for t in range(D.N_HOURS):
        end = min(t + Np, D.N_HOURS)
        window = demand_true[t:end]
        kw = dict(E_end_eq=bat["E0"], E_end_min=None) if end == D.N_HOURS else dict(E_end_eq=None, E_end_min=bat["E0"])
        f, bnds = _window_fitness(window, bat, P_prev, E_now, **kw)
        x, _, _ = pso(f, bnds, n_agents=pop, max_iter=iters, seed=int(rng.integers(0, 2**31 - 1)))
        y = x.reshape(len(window), D.N_UNITS + 1)[0]
        P, pb = y[:D.N_UNITS], y[D.N_UNITS]
        if P_prev is not None:
            d0 = P - P_prev
            rampv.append(float(max(np.max(d0 - D.UR), np.max(-d0 - D.DR), 0)))
        E_now = E_now + (-pb / ETA_D if pb >= 0 else -ETA_C * pb)
        mism.append(float(P.sum() + pb - demand_true[t]))
        P_prev = P; Ps.append(P); pbs.append(pb); Es.append(E_now)
    P = np.array(Ps)
    return dict(P=P, pb=np.array(pbs), E=np.array(Es), cost=float(D.smooth_cost(P).sum()),
                max_abs_mismatch=float(np.max(np.abs(mism))), sum_abs_mismatch=float(np.sum(np.abs(mism))),
                max_ramp_violation=float(max(rampv) if rampv else 0.0),
                final_E_error=float(E_now - bat["E0"]))
