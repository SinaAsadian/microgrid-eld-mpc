"""
Gap decomposition under perfect foresight - additional solver conditions
(reviewer comments): PSO with repair at Np = 6 with 1,000 iterations, and
CMA-ES with repair at Np = 3 and 6 with the same per-window evaluation budget
as PSO with 250 iterations (37,650). The first 10 of the 30 D1 seeds of each block are used for both
solvers, to keep the computing time manageable.
"""
import json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.ded import decomposition as G, caseB as B, data10 as D

ROOT = os.path.join(os.path.dirname(__file__), "..")
NO_BAT = dict(PB=0.0, EB=0.0, Emin=0.0, Emax=0.0, E0=0.0)
BATS = {"0MW_0MWh": NO_BAT, "100MW_400MWh": B.battery(100, 400)}
b2 = json.load(open(os.path.join(ROOT, "results", "B2_mpc_solver.json")))
CONDS = [(6, "pso_repair", 1000), (3, "cmaes_repair", 250), (6, "cmaes_repair", 250)]

def job(args):
    bkey, Np, solver, iters, seed = args
    r = G.run_mpc(BATS[bkey], Np, solver, D.DEMAND, seed=seed, iters=iters)
    lg = np.array(r.pop("local_gaps"), dtype=float); ok = lg[~np.isnan(lg)]
    r.update(seed=seed, local_gap_mean=float(ok.mean()) if ok.size else None, local_gap_undefined_steps=int(np.isnan(lg).sum()))
    return [bkey, Np, solver, iters], r

if __name__ == "__main__":
    part = os.path.join(ROOT, "results", "D5_partial.jsonl")
    done = set()
    if os.path.exists(part):
        for l in open(part):
            d = json.loads(l); done.add((*d["key"], d["r"]["seed"]))
    tasks = []
    for bkey in BATS:
        seeds = [x["seed"] for x in b2[bkey]["pso"]["250"]["runs"]]
        for Np, solver, iters in CONDS:
            tasks += [(bkey, Np, solver, iters, s) for s in seeds[:10]]
    with Pool(2) as pool, open(part, "a") as fh:
        for key, r in pool.imap_unordered(job, [t for t in tasks if t not in done], chunksize=1):
            fh.write(json.dumps({"key": key, "r": r}) + "\n"); fh.flush()
    out = {}
    for l in open(part):
        d = json.loads(l); out.setdefault("|".join(map(str, d["key"])), []).append(d["r"])
    json.dump(out, open(os.path.join(ROOT, "results", "D5_more_solvers_pf.json"), "w"), indent=1)
