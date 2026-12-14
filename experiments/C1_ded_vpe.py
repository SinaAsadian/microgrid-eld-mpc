"""
Case C - ten-unit DED with valve-point effects: GWO (current-population
leaders, as in Case A), GWO (reference elitist formulation), PSO and CSA.
Conditions:
  original budget : population 100/100/100/50, 1000 iterations
  near-equalized  : GWO/PSO limited to 620 iterations (about 62,100
                    evaluations, matching CSA's measured count)
  penalty-only    : original budget, no repair (constraint-handling check)
30 independent runs per algorithm and condition. Best-known cost of this
benchmark: $1,016,311 (MILP-IPM, Pan et al., arXiv:1703.03685).
"""
import json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ded import caseC as C
from src.algorithms.pso import pso
from src.algorithms.gwo import gwo
from src.algorithms.gwo_elitist import gwo_elitist
from src.algorithms.csa import csa

ROOT = os.path.join(os.path.dirname(__file__), "..")
MASTER = 20261211
N_RUNS = 30
ALGS = {"GWO": (gwo, 100), "GWO-elitist": (gwo_elitist, 100), "PSO": (pso, 100), "CSA": (csa, 50)}
CONDS = {"original": ("repair", {"GWO": 1000, "GWO-elitist": 1000, "PSO": 1000, "CSA": 1000}),
         "near_equalized": ("repair", {"GWO": 620, "GWO-elitist": 620, "PSO": 620, "CSA": 1000}),
         "penalty_only": ("penalty", {"GWO": 1000, "GWO-elitist": 1000, "PSO": 1000, "CSA": 1000})}

class Counter:
    def __init__(self, f): self.f, self.n = f, 0
    def __call__(self, X): self.n += X.shape[0]; return self.f(X)

out = dict(master_seed=MASTER, best_known=1016311.0, runs={})
root = np.random.SeedSequence(MASTER)
alg_seqs = dict(zip(ALGS, root.spawn(len(ALGS))))
seeds = {a: [int(s.generate_state(1)[0]) for s in alg_seqs[a].spawn(N_RUNS)] for a in ALGS}
for cond, (mode, iters) in CONDS.items():
    out["runs"][cond] = {}
    for a, (fn, pop) in ALGS.items():
        rows = []
        t0 = time.time()
        for k, sd in enumerate(seeds[a]):          # same seeds across conditions (paired)
            fit = Counter(C.fitness_repair if mode == "repair" else C.fitness_penalty)
            x, fbest, info = fn(fit, C.bounds(), n_agents=pop, max_iter=iters[a], seed=sd)
            cost, chk, P = C.evaluate_final(x, mode)
            h = info["history"]
            rows.append(dict(seed=sd, cost=cost, feasible=chk["feasible"], max_balance=chk["balance"],
                             max_ramp=chk["ramp"], evals=fit.n,
                             history=[float(h[i]) for i in range(0, len(h), 10)]))
        c = np.array([r["cost"] for r in rows]); feas = sum(r["feasible"] for r in rows)
        out["runs"][cond][a] = rows
        print(f"{cond:15s} {a:12s} mean {c.mean():,.0f} sd {c.std(ddof=1):,.0f} best {c.min():,.0f} feasible {feas}/{N_RUNS} evals {rows[0]['evals']} ({time.time()-t0:.0f}s)", flush=True)
        json.dump(out, open(os.path.join(ROOT, "results", "C1_ded_vpe.json"), "w"))
