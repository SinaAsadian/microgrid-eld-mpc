"""
Gap decomposition under perfect foresight (Case B).
For battery sizes 0 and 100 MW/400 MWh and horizons 3 and 6 h:
  J_opt (full-day optimum), J_H (exact MPC) and J_S for
  S = PSO with penalties (250 it.), PSO with repair (250 it.),
  and, for Np = 3, PSO with repair (1,000 it.); 30 seeds each.
Seeds for each (battery, horizon) block are the 30 seeds of experiment B2
for the 250-iteration condition, so the penalty runs at Np = 3 reproduce B2.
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
CONDS = [(3, "pso_penalty", 250), (3, "pso_repair", 250), (3, "pso_repair", 1000),
         (6, "pso_penalty", 250), (6, "pso_repair", 250)]

def job(args):
    bkey, Np, solver, iters, seed = args
    r = G.run_mpc(BATS[bkey], Np, solver, D.DEMAND, seed=seed, iters=iters)
    lg = np.array(r.pop("local_gaps"), dtype=float)
    ok = lg[~np.isnan(lg)]
    r.update(seed=seed, local_gap_mean=float(ok.mean()) if ok.size else None,
             local_gap_max=float(ok.max()) if ok.size else None,
             local_gap_undefined_steps=int(np.isnan(lg).sum()))
    return (bkey, Np, solver, iters), r

if __name__ == "__main__":
    tasks = []
    for bkey in BATS:
        seeds = [x["seed"] for x in b2[bkey]["pso"]["250"]["runs"]]
        for Np, solver, iters in CONDS:
            tasks += [(bkey, Np, solver, iters, s) for s in seeds]
    part = os.path.join(ROOT, "results", "D1_partial.jsonl")
    done = set()
    if os.path.exists(part):
        for line in open(part):
            d = json.loads(line); done.add((d["key"][0], d["key"][1], d["key"][2], d["key"][3], d["r"]["seed"]))
    todo = [t for t in tasks if t not in done]
    with Pool(2) as pool, open(part, "a") as fh:
        for key, r in pool.imap_unordered(job, todo, chunksize=1):
            fh.write(json.dumps({"key": list(key), "r": r}) + "\n"); fh.flush()
    res = [(tuple(d["key"]), d["r"]) for d in map(json.loads, open(part))]
    out = {"reference": {}, "runs": {}}
    for bkey, bat in BATS.items():
        opt = B.static_optimum(bat)["cost"]
        out["reference"][bkey] = {"J_opt": opt}
        for Np in (3, 6):
            out["reference"][bkey][f"J_H_Np{Np}"] = G.run_mpc(bat, Np, "exact", D.DEMAND, record_local=False)["cost"]
    for (bkey, Np, solver, iters), r in res:
        out["runs"].setdefault(f"{bkey}|Np{Np}|{solver}|{iters}", []).append(r)
    json.dump(out, open(os.path.join(ROOT, "results", "D1_gap_decomposition_pf.json"), "w"), indent=1)
    for k, rows in out["runs"].items():
        bkey, npk = k.split("|")[0], k.split("|")[1]
        ref = out["reference"][bkey]; JH = ref[f"J_H_{npk}"]
        c = np.array([r["cost"] for r in rows])
        print(f"{k:38s} horizon gap {JH-ref['J_opt']:8.1f}  solver gap {c.mean()-JH:9.1f} (sd {c.std(ddof=1):7.1f})  "
              f"local gap mean {np.mean([r['local_gap_mean'] for r in rows if r['local_gap_mean'] is not None]):8.1f} (undef steps {sum(r['local_gap_undefined_steps'] for r in rows)})  "
              f"runs ramp>1MW {sum(r['max_ramp_violation']>1 for r in rows)}/30  max bal {max(r['max_balance_violation'] for r in rows):.2f}  "
              f"unserved {np.mean([r['unserved'] for r in rows]):.3f}", flush=True)
