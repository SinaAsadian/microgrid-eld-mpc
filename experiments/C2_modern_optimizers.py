"""
Case C - modern optimizers: L-SHADE (Tanabe & Fukunaga 2014; default initial
population 18*D = 4,320, and a variant with initial population 100 to match
GWO/PSO) and CMA-ES (reference implementation 'cma', default parameters,
IPOP-style restarts). Same repair scheme and evaluation budgets as C1
(100,100 and 62,100 evaluations), 30 runs each.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ded import caseC as C
from src.algorithms.lshade import lshade
from src.algorithms.cmaes import cmaes

ROOT = os.path.join(os.path.dirname(__file__), "..")
MASTER = 20261214
ALGS = {"L-SHADE": lambda f, b, ev, sd: lshade(f, b, ev, seed=sd),
        "L-SHADE (NP0=100)": lambda f, b, ev, sd: lshade(f, b, ev, seed=sd, n_init=100),
        "CMA-ES": lambda f, b, ev, sd: cmaes(f, b, ev, seed=sd)}
BUDGETS = {"original": 100_100, "near_equalized": 62_100}

class Counter:
    def __init__(self, f): self.f, self.n = f, 0
    def __call__(self, X): self.n += X.shape[0]; return self.f(X)

seq = dict(zip(ALGS, np.random.SeedSequence(MASTER).spawn(len(ALGS))))
SEEDS = {a: [int(s.generate_state(1)[0]) for s in seq[a].spawn(30)] for a in ALGS}

def job(args):
    a, cond, sd = args
    fit = Counter(C.fitness_repair); t0 = time.time()
    x, fb, info = ALGS[a](fit, C.bounds(), BUDGETS[cond], sd)
    cost, chk, P = C.evaluate_final(x, "repair")
    h = info["history"]
    return a, cond, dict(seed=sd, cost=cost, feasible=chk["feasible"], max_balance=chk["balance"], max_ramp=chk["ramp"],
                         evals=fit.n, seconds=time.time() - t0, history=[float(h[i]) for i in range(0, len(h), max(1, len(h) // 100))])

if __name__ == "__main__":
    tasks = [(a, c, sd) for c in BUDGETS for a in ALGS for sd in SEEDS[a]]
    out = dict(master_seed=MASTER, best_known=1016311.0, runs={})
    part = os.path.join(ROOT, "results", "C2_partial.jsonl")
    done = set()
    if os.path.exists(part):
        for l in open(part):
            d = json.loads(l); done.add((d["a"], d["c"], d["r"]["seed"]))
    with Pool(2) as pool, open(part, "a") as fh:
        for a, c, r in pool.imap_unordered(job, [t for t in tasks if t not in done], chunksize=1):
            fh.write(json.dumps(dict(a=a, c=c, r=r)) + "\n"); fh.flush()
    for l in open(part):
        d = json.loads(l); out["runs"].setdefault(d["c"], {}).setdefault(d["a"], []).append(d["r"])
    json.dump(out, open(os.path.join(ROOT, "results", "C2_modern_optimizers.json"), "w"))
    for c, algs in out["runs"].items():
        for a, rows in algs.items():
            x = np.array([r["cost"] for r in rows])
            print(f"{c:15s} {a:18s} mean {x.mean():,.0f} sd {x.std(ddof=1):,.0f} best {x.min():,.0f} gap {100*(x.mean()-1016311)/1016311:.2f}% feasible {sum(r['feasible'] for r in rows)}/30 evals {max(r['evals'] for r in rows)}")
