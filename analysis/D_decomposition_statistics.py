"""
Statistics for the gap decomposition experiments.
D1 + D5 (perfect foresight): horizon gap, solver gap (mean, t-based 95% CI),
local window gap, violations, for PSO (penalty/repair, 250/1,000 it.) and
CMA-ES (repair) window solvers.
D2 (forecast error, 100 realizations): three-way decomposition in both orders
(info first / solver first) and the two-factor Shapley split.
"""
import json, os
import numpy as np
from scipy import stats

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = lambda f: json.load(open(os.path.join(ROOT, "results", f)))

def ci(x):
    x = np.asarray(x, float); n = len(x); m = x.mean()
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    return dict(n=n, mean=float(m), lo=float(m - h), hi=float(m + h), median=float(np.median(x)),
                negative=int((x < 0).sum()))

out = {"perfect_foresight": {}, "forecast": {}}
d1 = R("D1_gap_decomposition_pf.json")
b2 = R("B2_mpc_solver.json")
FIRST10 = {b: set(x["seed"] for x in b2[b]["pso"]["250"]["runs"][:10]) for b in ("0MW_0MWh", "100MW_400MWh")}
blocks = {}
for src in ("D1_partial.jsonl", "D5_partial.jsonl"):
    p = os.path.join(ROOT, "results", src)
    if not os.path.exists(p): continue
    for l in open(p):
        d = json.loads(l)
        if src.startswith("D5") and d["r"]["seed"] not in FIRST10[d["key"][0]]: continue
        blocks.setdefault(tuple(d["key"]), []).append(d["r"])
exact = d1.get("exact", {})
for key in sorted(blocks, key=str):
    rows = blocks[key]; bkey, Np = key[0], key[1]
    J_star = d1["reference"][bkey]["J_opt"]
    J_H = d1["reference"][bkey][f"J_H_Np{Np}"]
    cost = np.array([r["cost"] for r in rows])
    sg = cost - J_H
    lg = [r["local_gap_mean"] for r in rows if r.get("local_gap_mean") is not None]
    viol = sum(r["max_ramp_violation"] > 1.0 for r in rows)
    res = dict(horizon_gap=J_H - J_star, solver_gap=ci(sg), local_gap=float(np.mean(lg)) if lg else None,
               ramp_violations=int(viol), max_ramp=float(max(r["max_ramp_violation"] for r in rows)),
               max_balance=float(max(r["max_balance_violation"] for r in rows)),
               undefined_local_steps=int(sum(r.get("local_gap_undefined_steps", 0) for r in rows)),
               total_gap_mean=float((cost - J_star).mean()),
               mean_seconds=float(np.mean([r.get("seconds", np.nan) for r in rows])))
    res["solver_gap_first10"] = ci([r["cost"] - J_H for r in rows if r["seed"] in FIRST10[bkey]])
    out["perfect_foresight"]["|".join(map(str, key))] = res
    s = res["solver_gap"]
    print(f"{bkey:13s} Np={Np} {key[2]:13s} it={key[3]:>4} n={s['n']:2d} horizon {res['horizon_gap']:8.1f} "
          f"solver {s['mean']:9.0f} [{s['lo']:.0f}, {s['hi']:.0f}] local {res['local_gap'] or float('nan'):7.0f} "
          f"viol {viol}/{len(rows)} total {res['total_gap_mean']:9.0f}")

p2 = os.path.join(ROOT, "results", "D2_gap_decomposition_forecast.json")
if os.path.exists(p2):
    d2 = R("D2_gap_decomposition_forecast.json")
    for b, rows in d2.items():
        if not rows or "J_SPF" not in rows[0]: continue
        g = {k: np.array([r[k] for r in rows]) for k in ("J_opt", "J_H", "J_HI", "J_S", "J_SPF")}
        hor = g["J_H"] - g["J_opt"]
        info1, solv1 = g["J_HI"] - g["J_H"], g["J_S"] - g["J_HI"]
        solv2, info2 = g["J_SPF"] - g["J_H"], g["J_S"] - g["J_SPF"]
        sh_info, sh_solv = (info1 + info2) / 2, (solv1 + solv2) / 2
        inter = info2 - info1
        res = dict(n=len(rows), horizon=ci(hor), info_order1=ci(info1), solver_order1=ci(solv1),
                   solver_order2=ci(solv2), info_order2=ci(info2), shapley_info=ci(sh_info),
                   shapley_solver=ci(sh_solv), interaction=ci(inter), total=ci(g["J_S"] - g["J_opt"]),
                   realizations_with_unserved_S=int(sum(r["unserved_S"] > 1e-6 for r in rows)),
                   realizations_with_unserved_HI=int(sum(r["unserved_HI"] > 1e-6 for r in rows)),
                   max_ramp_S=float(max(r["ramp_S"] for r in rows)))
        out["forecast"][b] = res
        print(f"\nD2 {b} (n={len(rows)})")
        for k in ("horizon", "info_order1", "solver_order1", "solver_order2", "info_order2",
                  "shapley_info", "shapley_solver", "interaction", "total"):
            v = res[k]; print(f"  {k:15s} {v['mean']:10.0f} [{v['lo']:.0f}, {v['hi']:.0f}] median {v['median']:8.0f} neg {v['negative']}/{v['n']}")
        print("  unserved realizations S/HI:", res["realizations_with_unserved_S"], res["realizations_with_unserved_HI"])
json.dump(out, open(os.path.join(ROOT, "results", "D_statistics.json"), "w"), indent=2)
