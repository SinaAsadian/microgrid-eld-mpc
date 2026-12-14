"""
Case C statistics: Kruskal-Wallis across algorithms, pairwise two-sided
Mann-Whitney U tests with Holm correction, Vargha-Delaney A12 effect sizes,
and a bootstrap run-count analysis (probability that a study with N runs per
algorithm finds a significant GWO-PSO difference, and that it reproduces the
N = 30 ranking by mean).
"""
import json, os, itertools
import numpy as np
from scipy.stats import kruskal, mannwhitneyu

ROOT = os.path.join(os.path.dirname(__file__), "..")
d = json.load(open(os.path.join(ROOT, "results", "C1_ded_vpe.json")))
BK = d["best_known"]

def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj

def a12(x, y):
    x, y = np.asarray(x), np.asarray(y)
    gt = (x[:, None] > y[None, :]).sum(); eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))

out = {}
for cond, algs in d["runs"].items():
    costs = {a: np.array([r["cost"] for r in rows]) for a, rows in algs.items()}
    feas = {a: int(sum(r["feasible"] for r in rows)) for a, rows in algs.items()}
    H, pk = kruskal(*costs.values())
    pairs = list(itertools.combinations(costs, 2))
    raw = np.array([mannwhitneyu(costs[a], costs[b], alternative="two-sided").pvalue for a, b in pairs])
    adj = holm(raw)
    desc = {a: dict(mean=float(c.mean()), sd=float(c.std(ddof=1)), median=float(np.median(c)), best=float(c.min()),
                    worst=float(c.max()), gap_to_best_known_pct=float(100 * (c.mean() - BK) / BK),
                    best_gap_pct=float(100 * (c.min() - BK) / BK), feasible=feas[a], evals=algs[a][0]["evals"])
            for a, c in costs.items()}
    out[cond] = dict(kruskal_H=float(H), kruskal_p=float(pk), descriptive=desc,
                     pairwise={f"{a} vs {b}": dict(mean_diff=float(costs[a].mean() - costs[b].mean()),
                                                   p_raw=float(p), p_holm=float(q), A12=float(a12(costs[a], costs[b])))
                               for (a, b), p, q in zip(pairs, raw, adj)})
    print(f"\n== {cond}: Kruskal-Wallis H={H:.2f}, p={pk:.2e}")
    for a, v in sorted(desc.items(), key=lambda kv: kv[1]["mean"]):
        print(f"  {a:12s} mean {v['mean']:>12,.0f}  sd {v['sd']:>7,.0f}  best {v['best']:>12,.0f}  +{v['gap_to_best_known_pct']:.2f}% vs best known  feasible {v['feasible']}/30")
    for k, v in out[cond]["pairwise"].items():
        print(f"  {k:26s} diff {v['mean_diff']:>9,.0f}  Holm p {v['p_holm']:.2e}  A12 {v['A12']:.2f}")

# bootstrap run-count analysis (original budget, repair)
rng = np.random.default_rng(20261212)
costs = {a: np.array([r["cost"] for r in rows]) for a, rows in d["runs"]["original"].items()}
full_rank = sorted(costs, key=lambda a: costs[a].mean())
boot = {}
for N in [3, 5, 10, 15, 20, 30]:
    sig, same_rank = 0, 0
    B = 2000
    for _ in range(B):
        s = {a: rng.choice(c, N, replace=True) for a, c in costs.items()}
        if mannwhitneyu(s["GWO"], s["PSO"], alternative="two-sided").pvalue < 0.05: sig += 1
        if sorted(s, key=lambda a: s[a].mean()) == full_rank: same_rank += 1
    boot[N] = dict(p_detect_GWO_vs_PSO=sig / B, p_same_ranking=same_rank / B)
    print(f"N={N:2d}: P(significant GWO vs PSO)={sig/B:.3f}   P(same 4-algorithm ranking as N=30)={same_rank/B:.3f}")
out["bootstrap_original"] = dict(ranking_N30=full_rank, resamples=2000, results=boot)
json.dump(out, open(os.path.join(ROOT, "results", "C_statistics.json"), "w"), indent=2)
