"""
Case C - ten-unit DED with valve-point effects (non-convex, non-smooth).

Constraint handling (identical for all algorithms):
  'repair'  : each candidate is repaired hour by hour before evaluation
              (Baldwinian: the repaired schedule is evaluated, the candidate
              itself is not overwritten). In hour t, outputs are clipped to the
              unit limits intersected with the ramp window around the repaired
              hour t-1, and the remaining power-balance mismatch is shared among
              units in proportion to their remaining room, for up to 20 passes.
              Any mismatch left (no feasible point in the window) is penalized.
  'penalty' : no repair; quadratic penalties on balance and ramp violations.
Penalty factor lambda = 10,000 per MW^2 in both cases (as in Cases A and B).
"""
import numpy as np
from . import data10 as D

LAM = 10_000.0
DIM = D.N_HOURS * D.N_UNITS

def bounds():
    return np.column_stack([np.tile(D.PMIN, D.N_HOURS), np.tile(D.PMAX, D.N_HOURS)])

def repair(X, passes=20):
    n = X.shape[0]
    P = X.reshape(n, D.N_HOURS, D.N_UNITS).copy()
    resid = np.zeros((n, D.N_HOURS))
    for t in range(D.N_HOURS):
        lo = np.broadcast_to(D.PMIN, (n, D.N_UNITS)).copy(); hi = np.broadcast_to(D.PMAX, (n, D.N_UNITS)).copy()
        if t > 0:
            lo = np.maximum(lo, P[:, t - 1] - D.DR); hi = np.minimum(hi, P[:, t - 1] + D.UR)
        hi = np.maximum(hi, lo)  # guard (cannot happen with these data)
        Pt = np.clip(P[:, t], lo, hi)
        for _ in range(passes):
            m = D.DEMAND[t] - Pt.sum(1)
            if np.all(np.abs(m) < 1e-9):
                break
            room = np.where(m[:, None] > 0, hi - Pt, Pt - lo)
            tot = room.sum(1)
            share = np.divide(room, tot[:, None], out=np.zeros_like(room), where=tot[:, None] > 0)
            Pt = np.clip(Pt + m[:, None] * share, lo, hi)
        P[:, t] = Pt
        resid[:, t] = D.DEMAND[t] - Pt.sum(1)
    return P, resid

def fitness_repair(X):
    P, resid = repair(X)
    return D.vpe_cost(P).sum(1) + LAM * (resid ** 2).sum(1)

def fitness_penalty(X):
    n = X.shape[0]
    P = X.reshape(n, D.N_HOURS, D.N_UNITS)
    mism = P.sum(2) - D.DEMAND
    dP = np.diff(P, axis=1)
    ramp = (np.maximum(0, dP - D.UR) ** 2 + np.maximum(0, -dP - D.DR) ** 2).sum((1, 2))
    return D.vpe_cost(P).sum(1) + LAM * ((mism ** 2).sum(1) + ramp)

def evaluate_final(x, mode):
    """Cost and constraint check of the schedule an algorithm returns."""
    if mode == "repair":
        P, _ = repair(x[None, :]); P = P[0]
    else:
        P = x.reshape(D.N_HOURS, D.N_UNITS)
    return float(D.vpe_cost(P).sum()), D.check_schedule(P, tol=1e-3), P
