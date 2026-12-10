"""
Gap decomposition for receding-horizon controllers (Case B).

For one realization of the true demand d, let
  J_opt   = full-day optimum with perfect foresight of d (exact),
  J_H     = closed-loop cost of the MPC of horizon Np with an EXACT window
            solver and perfect foresight of d,
  J_HI    = same exact MPC, but with forecasts for future hours,
  J_S     = same MPC (same horizon, same information) with solver S.
Then, exactly (telescoping),
  J_S - J_opt = (J_H - J_opt) + (J_HI - J_H) + (J_S - J_HI)
              =  horizon gap  + information gap + solver gap.
Under perfect foresight the information gap is zero. The horizon gap is >= 0
whenever the exact MPC is feasible, because its closed-loop trajectory is a
feasible schedule of the full-day problem. The solver gap has no sign
guarantee; it is only meaningful when the solver's trajectory is feasible,
so constraint violations are reported alongside it.

In addition, along the solver's own trajectory the LOCAL window gap
  g_t = W_t(solver's window plan) - W_t*(exact window optimum from the same state)
is recorded at every step, where W_t is the window objective (fuel cost plus
VOLL x unserved/spilled energy). It measures how well each window problem was
solved, independently of how errors propagate in closed loop.
"""
import numpy as np
from . import data10 as D
from .caseB import solve_window, ETA_C, ETA_D, VOLL
from ..algorithms.pso import pso
from ..algorithms.cmaes import cmaes

LAM = 10_000.0

def _bounds(T, bat):
    lo = np.tile(np.append(D.PMIN, -bat["PB"]), T); hi = np.tile(np.append(D.PMAX, bat["PB"]), T)
    return np.column_stack([lo, hi])

def _energy_step(E, pb):
    return E + np.where(pb >= 0, -pb / ETA_D, -ETA_C * pb)

def _terminal_pen(E, E_end_min, E_end_eq):
    if E_end_eq is not None:
        return (E - E_end_eq) ** 2
    if E_end_min is not None:
        return np.maximum(0, E_end_min - E) ** 2
    return np.zeros_like(E)

def _penalty_window(demand, bat, P_prev, E_start, E_end_min, E_end_eq):
    """Penalty-only formulation (as in the thesis): decoded as proposed."""
    T = len(demand)
    def decode(X):
        n = X.shape[0]; Y = X.reshape(n, T, 11)
        return Y[:, :, :10], Y[:, :, 10]
    def f(X):
        P, pb = decode(X)
        mism = P.sum(2) + pb - demand
        pen = (mism ** 2).sum(1)
        if P_prev is not None:
            d0 = P[:, 0] - P_prev
            pen += (np.maximum(0, d0 - D.UR) ** 2 + np.maximum(0, -d0 - D.DR) ** 2).sum(1)
        if T > 1:
            dP = np.diff(P, axis=1)
            pen += (np.maximum(0, dP - D.UR) ** 2 + np.maximum(0, -dP - D.DR) ** 2).sum((1, 2))
        E = E_start + np.cumsum(np.where(pb >= 0, -pb / ETA_D, -ETA_C * pb), axis=1)
        pen += (np.maximum(0, bat["Emin"] - E) ** 2 + np.maximum(0, E - bat["Emax"]) ** 2).sum(1)
        pen += _terminal_pen(E[:, -1], E_end_min, E_end_eq)
        return D.smooth_cost(P).sum(1) + LAM * pen
    return f, decode

def _repair_window(demand, bat, P_prev, E_start, E_end_min, E_end_eq):
    """Repair formulation (as in Case C): battery power clipped to its energy
    limits, unit outputs clipped to limits within the ramp window and the
    remaining mismatch shared in proportion to available room. A residual
    mismatch (no feasible point) is treated as unserved (+) or spilled (-)
    energy and priced at VOLL, as in the exact controller."""
    T = len(demand)
    def decode(X):
        n = X.shape[0]; Y = X.reshape(n, T, 11).copy()
        P, pb = Y[:, :, :10], Y[:, :, 10]
        E = np.full(n, float(E_start)); resid = np.zeros((n, T))
        prev = None if P_prev is None else np.tile(P_prev, (n, 1))
        for t in range(T):
            mx_d = np.clip((E - bat["Emin"]) * ETA_D, 0, bat["PB"])
            mx_c = np.clip((bat["Emax"] - E) / ETA_C, 0, bat["PB"])
            pb[:, t] = np.clip(pb[:, t], -mx_c, mx_d)
            lo = np.tile(D.PMIN, (n, 1)); hi = np.tile(D.PMAX, (n, 1))
            if prev is not None:
                lo = np.maximum(lo, prev - D.DR); hi = np.minimum(hi, prev + D.UR)
            hi = np.maximum(hi, lo)
            Pt = np.clip(P[:, t], lo, hi)
            for _ in range(20):
                m = demand[t] - pb[:, t] - Pt.sum(1)
                room = np.where(m[:, None] > 0, hi - Pt, Pt - lo); tot = room.sum(1)
                sh = np.divide(room, tot[:, None], out=np.zeros_like(room), where=tot[:, None] > 0)
                Pt = np.clip(Pt + m[:, None] * sh, lo, hi)
            P[:, t] = Pt; resid[:, t] = demand[t] - pb[:, t] - Pt.sum(1); prev = Pt
            E = _energy_step(E, pb[:, t])
        return P, pb, resid, E
    def f(X):
        P, pb, resid, E = decode(X)
        return (D.smooth_cost(P).sum(1) + VOLL * np.abs(resid).sum(1)
                + LAM * _terminal_pen(E, E_end_min, E_end_eq))
    return f, decode

def run_mpc(bat, Np, solver, demand_true, demand_forecast=None, seed=0,
            pop=150, iters=250, terminal="min", record_local=True, cma_evals=None):
    """
    Closed-loop MPC with solver in {'exact', 'pso_penalty', 'pso_repair',
    'cmaes_repair'}. CMA-ES uses the repair formulation and, unless cma_evals is
    given, the same number of evaluations per window as PSO, pop*(iters+1).
    The current hour's true demand is known at dispatch; later hours use
    demand_forecast (perfect foresight if None). Unserved/spilled energy is
    priced at VOLL in the realized cost.
    """
    fc = demand_true if demand_forecast is None else demand_forecast
    rng = np.random.default_rng(seed)
    P_prev, E = None, bat["E0"]
    fuel = us = sp = 0.0; local = []; ramp_v = 0.0; bal_v = 0.0
    for t in range(D.N_HOURS):
        end = min(t + Np, D.N_HOURS)
        window = np.concatenate([[demand_true[t]], fc[t + 1:end]])
        if end == D.N_HOURS:
            kw = dict(E_end_eq=bat["E0"], E_end_min=None)
        elif terminal == "min":
            kw = dict(E_end_eq=None, E_end_min=bat["E0"])
        else:
            kw = dict(E_end_eq=None, E_end_min=None)
        ex = None
        if solver == "exact" or record_local:
            ex = solve_window(window, bat, P_prev=P_prev, E_start=E, voll=VOLL,
                              E_end_eq=kw["E_end_eq"], E_end_min=kw["E_end_min"])
            if ex["status"] not in ("optimal", "optimal_inaccurate"):
                ex = solve_window(window, bat, P_prev=P_prev, E_start=E, voll=VOLL)
            if ex["status"] in ("optimal", "optimal_inaccurate"):
                W_star = ex["cost"] + VOLL * float(ex["unserved"].sum() + ex["spill"].sum())
            else:
                # the state reached by the solver violates the battery energy limits,
                # so no feasible window exists from it: the local gap is undefined
                if solver == "exact":
                    raise RuntimeError(f"exact MPC infeasible at hour {t+1}")
                W_star = np.nan
        if solver == "exact":
            P0 = ex["P"][0]; p0 = float(ex["dis"][0] - ex["ch"][0])
            u0, s0 = float(ex["unserved"][0]), float(ex["spill"][0])
        else:
            maker = _penalty_window if solver == "pso_penalty" else _repair_window
            f, decode = maker(window, bat, P_prev, E, kw["E_end_min"], kw["E_end_eq"])
            sd = int(rng.integers(0, 2**31 - 1))
            if solver == "cmaes_repair":
                x, _, _ = cmaes(f, _bounds(len(window), bat), cma_evals or pop * (iters + 1), seed=sd)
            else:
                x, _, _ = pso(f, _bounds(len(window), bat), n_agents=pop, max_iter=iters, seed=sd)
            if solver == "pso_penalty":
                P, pb = decode(x[None, :]); P0 = P[0, 0]; p0 = float(pb[0, 0])
                r0 = demand_true[t] - p0 - P0.sum()
                Wp = float(D.smooth_cost(P[0]).sum())  # window fuel cost of the plan (violations reported separately)
            else:
                P, pb, resid, _ = decode(x[None, :]); P0 = P[0, 0]; p0 = float(pb[0, 0])
                r0 = float(resid[0, 0])
                Wp = float(D.smooth_cost(P[0]).sum() + VOLL * np.abs(resid[0]).sum())
            u0, s0 = max(r0, 0.0), max(-r0, 0.0)
            if solver == "pso_penalty":
                bal_v = max(bal_v, abs(r0)); u0 = s0 = 0.0  # mismatch is a violation, not priced
            if record_local:
                local.append(Wp - W_star)
        if P_prev is not None:
            ramp_v = max(ramp_v, float(np.max(P0 - P_prev - D.UR)), float(np.max(P_prev - P0 - D.DR)), 0.0)
        fuel += float(D.smooth_cost(P0)); us += u0; sp += s0
        E = float(_energy_step(np.array(E), np.array(p0))); P_prev = P0
    return dict(cost=fuel + VOLL * (us + sp), fuel=fuel, unserved=us, spill=sp,
                max_ramp_violation=ramp_v, max_balance_violation=bal_v,
                final_E_error=E - bat["E0"], local_gaps=local)
