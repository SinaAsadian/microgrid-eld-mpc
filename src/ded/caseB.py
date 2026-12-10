"""
Case B - ten-unit DED with smooth quadratic costs, ramp limits and a battery
whose charge/discharge is a decision variable. The problem is a convex QP, so
its global optimum is computed exactly (cvxpy + Clarabel).

Battery parameters are NOT part of the published test system. They are design
assumptions of this study, stated here and varied in a sensitivity analysis:
  power rating PB (MW), energy capacity EB (MWh), one-way efficiencies
  ETA_C = ETA_D = 0.95 (about 90% round trip), state of charge kept within
  10-90% of EB, initial and final state of charge 50% of EB, no degradation cost.
"""
import numpy as np
import cvxpy as cp
from . import data10 as D

ETA_C = 0.95
ETA_D = 0.95
SOC_MIN, SOC_MAX, SOC_0 = 0.10, 0.90, 0.50

def battery(pb=100.0, eb=400.0):
    return dict(PB=pb, EB=eb, Emin=SOC_MIN * eb, Emax=SOC_MAX * eb, E0=SOC_0 * eb)

def solve_window(demand, bat, P_prev=None, E_start=None, E_end_min=None, E_end_eq=None,
                 solver="CLARABEL", voll=None, fixed_net_battery=None, adjust_from=None):
    """
    Exact solution of the convex dispatch problem over len(demand) hours.
    P_prev: unit outputs in the hour before the window (ramp reference) or None.
    E_start: battery energy at the start of the window (defaults to E0).
    E_end_min / E_end_eq: terminal energy constraint (>= or =).
    Returns dict with P (T,10), ch, dis, E (T+1), cost (smooth fuel cost), status.
    """
    T = len(demand)
    P = cp.Variable((T, D.N_UNITS))
    ch = cp.Variable(T, nonneg=True)
    dis = cp.Variable(T, nonneg=True)
    E = cp.Variable(T + 1)
    E0 = bat["E0"] if E_start is None else E_start
    if voll is not None:
        us = cp.Variable(T, nonneg=True)   # unserved demand (MW)
        sp = cp.Variable(T, nonneg=True)   # surplus generation that must be spilled (MW)
        balance = cp.sum(P, axis=1) + dis - ch + us - sp == demand
    else:
        balance = cp.sum(P, axis=1) + dis - ch == demand
    cons = [P >= np.tile(D.PMIN, (T, 1)), P <= np.tile(D.PMAX, (T, 1)), balance,
            ch <= bat["PB"], dis <= bat["PB"],
            E[0] == E0, E[1:] == E[:-1] + ETA_C * ch - dis / ETA_D,
            E >= bat["Emin"], E <= bat["Emax"]]
    if T > 1:
        cons += [P[1:] - P[:-1] <= np.tile(D.UR, (T - 1, 1)),
                 P[:-1] - P[1:] <= np.tile(D.DR, (T - 1, 1))]
    if P_prev is not None:
        cons += [P[0] - P_prev <= D.UR, P_prev - P[0] <= D.DR]
    if E_end_eq is not None:
        cons += [E[T] == E_end_eq]
    elif E_end_min is not None:
        cons += [E[T] >= E_end_min]
    if fixed_net_battery is not None:
        fnb = np.asarray(fixed_net_battery, float)
        cons += [dis == np.maximum(fnb, 0), ch == np.maximum(-fnb, 0)]
    if adjust_from is not None:
        # balancing re-dispatch: units move only in the direction of the imbalance
        base, direction = adjust_from
        if direction > 0:
            cons += [P >= base]
        elif direction < 0:
            cons += [P <= base]
        else:
            cons += [P == base]
    obj = cp.sum(cp.multiply(np.tile(D.A, (T, 1)), cp.square(P))) + cp.sum(P @ D.B) + T * D.C.sum()
    if voll is not None:
        obj = obj + voll * cp.sum(us + sp)
    prob = cp.Problem(cp.Minimize(obj), cons)
    prob.solve(solver=solver)
    if prob.status not in ("optimal", "optimal_inaccurate"):
        return dict(status=prob.status)
    Pv = P.value
    out = dict(P=Pv, ch=ch.value, dis=dis.value, E=E.value,
               cost=float(D.smooth_cost(Pv).sum()), status=prob.status)
    if voll is not None:
        out.update(unserved=us.value, spill=sp.value)
    return out

def static_optimum(bat, demand=D.DEMAND):
    """Full-day optimum with final energy equal to the initial energy."""
    return solve_window(demand, bat, E_end_eq=bat["E0"])

def mpc_exact(bat, Np, demand_true=D.DEMAND, demand_forecast=None, terminal="min"):
    """
    Receding-horizon MPC with the exact convex solver.
    At hour t the actual demand of hour t is known; later hours use
    demand_forecast (perfect foresight if None). Windows are truncated at the
    end of the day. Terminal condition: battery energy at the end of each
    window >= E0 ('min'), and = E0 when the window reaches hour 24.
    Returns realized schedule and cost (evaluated on the true demand).
    """
    fc = demand_true if demand_forecast is None else demand_forecast
    P_prev, E_now = None, bat["E0"]
    Ps, chs, dis_, Es, status = [], [], [], [E_now], []
    for t in range(D.N_HOURS):
        end = min(t + Np, D.N_HOURS)
        window = np.concatenate([[demand_true[t]], fc[t + 1:end]])
        kw = dict(E_end_eq=bat["E0"]) if end == D.N_HOURS else (dict(E_end_min=bat["E0"]) if terminal == "min" else {})
        r = solve_window(window, bat, P_prev=P_prev, E_start=E_now, **kw)
        if r["status"] not in ("optimal", "optimal_inaccurate"):
            return dict(status=f"infeasible at hour {t+1}")
        P_prev = r["P"][0]; E_now = float(r["E"][1])
        Ps.append(r["P"][0]); chs.append(r["ch"][0]); dis_.append(r["dis"][0]); Es.append(E_now); status.append(r["status"])
    P = np.array(Ps)
    return dict(P=P, ch=np.array(chs), dis=np.array(dis_), E=np.array(Es),
                cost=float(D.smooth_cost(P).sum()), status="optimal")

# ---------------------------------------------------------------------------
# Operation under demand forecast error
# ---------------------------------------------------------------------------
VOLL = 1000.0  # $/MWh, price of unserved demand or spilled surplus (assumption)

def operate(bat, demand_true, demand_forecast, strategy, Np=None):
    """
    Realized operation over 24 h when only the current hour's demand is known.
    strategy 'dayahead': the full-day plan is computed once on the forecast and
        followed; in each hour the imbalance between true demand and planned
        supply is covered by a least-cost balancing re-dispatch in which units
        move only in the direction of the imbalance, within their limits and
        ramp rates from their actual previous outputs. The battery follows its
        planned power (clipped to its energy limits).
    strategy 'mpc': exact receding-horizon MPC of horizon Np, re-planned every
        hour with the true current demand and forecasts for later hours.
    Unserved demand / spilled surplus are allowed at VOLL so that every
    realization has a defined cost; their amounts are reported.
    """
    P_prev, E_now = None, bat["E0"]
    plan = solve_window(demand_forecast, bat, E_end_eq=bat["E0"]) if strategy == "dayahead" else None
    fuel = 0.0; us_tot = 0.0; sp_tot = 0.0
    for t in range(D.N_HOURS):
        if strategy == "dayahead":
            net = float(plan["dis"][t] - plan["ch"][t])
            max_dis = max(0.0, min(bat["PB"], (E_now - bat["Emin"]) * ETA_D))
            max_ch = max(0.0, min(bat["PB"], (bat["Emax"] - E_now) / ETA_C))
            net = float(np.clip(net, -max_ch, max_dis))
            base = plan["P"][t]
            imbalance = demand_true[t] - (base.sum() + net)
            direction = 0 if abs(imbalance) < 1e-9 else np.sign(imbalance)
            r = solve_window(np.array([demand_true[t]]), bat, P_prev=P_prev, E_start=E_now,
                             voll=VOLL, fixed_net_battery=np.array([net]),
                             adjust_from=(base[None, :], direction))
            if r["status"] not in ("optimal", "optimal_inaccurate"):
                # planned point itself outside the ramp window from the actual state:
                # fall back to an unrestricted single-hour re-dispatch
                r = solve_window(np.array([demand_true[t]]), bat, P_prev=P_prev, E_start=E_now,
                                 voll=VOLL, fixed_net_battery=np.array([net]))
        else:
            end = min(t + Np, D.N_HOURS)
            window = np.concatenate([[demand_true[t]], demand_forecast[t + 1:end]])
            kw = dict(E_end_eq=bat["E0"]) if end == D.N_HOURS else dict(E_end_min=bat["E0"])
            r = solve_window(window, bat, P_prev=P_prev, E_start=E_now, voll=VOLL, **kw)
            if r["status"] not in ("optimal", "optimal_inaccurate"):
                r = solve_window(window, bat, P_prev=P_prev, E_start=E_now, voll=VOLL)
        if r["status"] not in ("optimal", "optimal_inaccurate"):
            raise RuntimeError(f"recourse problem infeasible at hour {t+1}: {r['status']}")
        P_prev = r["P"][0]; E_now = float(r["E"][1])
        fuel += float(D.smooth_cost(r["P"][0]))
        us_tot += float(r["unserved"][0]); sp_tot += float(r["spill"][0])
    return dict(fuel=fuel, unserved=us_tot, spill=sp_tot, total=fuel + VOLL * (us_tot + sp_tot),
                final_E_error=E_now - bat["E0"])
