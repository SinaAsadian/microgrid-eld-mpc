"""
Case C - Baldwinian vs Lamarckian repair for the two GWO variants
(original budget: 100 wolves, 1,000 iterations; 30 runs, the same seeds as C1).
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
from scipy.stats import mannwhitneyu
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ded import caseC as C, data10 as D
from src.algorithms.gwo_lamarck import gwo_lamarck

ROOT = os.path.join(os.path.dirname(__file__), "..")
c1 = json.load(open(os.path.join(ROOT, "results", "C1_ded_vpe.json")))
def repair_fn(X):
    P, _ = C.repair(X); return P.reshape(X.shape[0], -1)
def cost_fn(X):
    P = X.reshape(X.shape[0], D.N_HOURS, D.N_UNITS)
    resid = D.DEMAND - P.sum(2)
    return D.vpe_cost(P).sum(1) + C.LAM * (resid ** 2).sum(1)
def job(args):
    name, el, sd = args
    x, f, _ = gwo_lamarck(cost_fn, repair_fn, C.bounds(), 100, 1000, seed=sd, elitist=el)
    P = x.reshape(D.N_HOURS, D.N_UNITS); chk = D.check_schedule(P, tol=1e-3)
    return name, dict(seed=sd, cost=float(D.vpe_cost(P).sum()), feasible=chk["feasible"])

if __name__ == "__main__":
    out = {"GWO": [], "GWO-elitist": []}
    tasks = [(name, el, r["seed"]) for name, el in [("GWO", False), ("GWO-elitist", True)]
             for r in c1["runs"]["original"][name]]
    with Pool(2) as pool:
        for name, row in pool.imap(job, tasks):
            out[name].append(row)
    for name in ("GWO", "GWO-elitist"):
        c = np.array([r["cost"] for r in out[name]]); print(name, "Lamarckian mean", round(c.mean()), "sd", round(c.std(ddof=1)), "feasible", sum(r["feasible"] for r in out[name]), flush=True)
    g, e = [np.array([r["cost"] for r in out[k]]) for k in ("GWO", "GWO-elitist")]
    out["test_GWO_vs_elitist"] = dict(p=float(mannwhitneyu(g, e, alternative="two-sided").pvalue), mean_diff=float(g.mean() - e.mean()))
    print(out["test_GWO_vs_elitist"])
    json.dump(out, open(os.path.join(ROOT, "results", "C3_lamarckian_repair.json"), "w"), indent=1)
