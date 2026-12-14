"""
Case C with the modern optimizers: the 30 runs of L-SHADE (two initial
population sizes) and CMA-ES (experiment C2) are pooled with the four
algorithms of C1 (repair scheme) for each budget condition, and compared with
the Kruskal-Wallis test, Holm-corrected two-sided Mann-Whitney tests (one
family per budget condition) and the Vargha-Delaney A12. Also reports
Baldwinian vs Lamarckian repair for the two GWO variants (experiment C3).
"""
import json, os, itertools
import numpy as np
from scipy.stats import kruskal, mannwhitneyu

ROOT = os.path.join(os.path.dirname(__file__), "..")
R = lambda f: json.load(open(os.path.join(ROOT, "results", f)))
c1, c2 = R("C1_ded_vpe.json"), R("C2_modern_optimizers.json")
BK = 1016311.0

def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i])); adj[i] = run
    return adj

def a12(x, y):
    gt = (x[:, None] > y[None, :]).sum(); eq = (x[:, None] == y[None, :]).sum()
    return (gt + 0.5 * eq) / (len(x) * len(y))

out = {}
for cond in ("original", "near_equalized"):
    rows = {a: v for a, v in c1["runs"][cond].items()}
    rows.update(c2["runs"][cond])
    costs = {a: np.array([r["cost"] for r in v]) for a, v in rows.items()}
    H, pk = kruskal(*costs.values())
    pairs = list(itertools.combinations(costs, 2))
    raw = np.array([mannwhitneyu(costs[a], costs[b], alternative="two-sided").pvalue for a, b in pairs])
    adj = holm(raw)
    desc = {}
    for a, c in costs.items():
        se = c.std(ddof=1) / np.sqrt(len(c))
        desc[a] = dict(n=len(c), mean=float(c.mean()), sd=float(c.std(ddof=1)), median=float(np.median(c)),
                       best=float(c.min()), worst=float(c.max()), gap_pct=float(100 * (c.mean() - BK) / BK),
                       best_gap_pct=float(100 * (c.min() - BK) / BK),
                       feasible=int(sum(r["feasible"] for r in rows[a])), evals=int(max(r["evals"] for r in rows[a])),
                       mean_seconds=float(np.mean([r.get("seconds", np.nan) for r in rows[a]])))
    out[cond] = dict(kruskal_H=float(H), kruskal_p=float(pk), descriptive=desc,
                     pairwise={f"{a} vs {b}": dict(mean_diff=float(costs[a].mean() - costs[b].mean()),
                                                   p_raw=float(p), p_holm=float(q), A12=float(a12(costs[a], costs[b])))
                               for (a, b), p, q in zip(pairs, raw, adj)})
    print(f"\n== {cond}: KW H={H:.1f} p={pk:.1e}  (family of {len(pairs)} pairs)")
    for a, v in sorted(desc.items(), key=lambda kv: kv[1]["mean"]):
        print(f"  {a:18s} n={v['n']} mean {v['mean']:>12,.0f} sd {v['sd']:>6,.0f} best {v['best']:>12,.0f} "
              f"gap {v['gap_pct']:.2f}% bestgap {v['best_gap_pct']:.2f}% feas {v['feasible']} evals {v['evals']} t {v['mean_seconds']:.0f}s")
    for k, v in out[cond]["pairwise"].items():
        print(f"  {k:40s} diff {v['mean_diff']:>9,.0f} Holm p {v['p_holm']:.2e} A12 {v['A12']:.2f}")

# bootstrap: probability of detecting the best-vs-second difference with N runs
cond = "original"
costs = {a: np.array([r["cost"] for r in v]) for a, v in {**c1["runs"][cond], **c2["runs"][cond]}.items()}
rank = sorted(costs, key=lambda a: costs[a].mean())
a1, a2 = rank[0], rank[1]
rng = np.random.default_rng(20261215)
boot = {}
for N in [5, 10, 20, 30]:
    sig = sum(mannwhitneyu(rng.choice(costs[a1], N), rng.choice(costs[a2], N), alternative="two-sided").pvalue < 0.05
              for _ in range(2000))
    boot[N] = sig / 2000
print(f"\nbootstrap P(detect {a1} vs {a2}):", boot)
out["bootstrap_best_two"] = dict(pair=[a1, a2], results=boot)

# Lamarckian repair
p3 = os.path.join(ROOT, "results", "C3_lamarckian_repair.json")
if os.path.exists(p3):
    c3 = json.load(open(p3)); lam = {}
    for a in ("GWO", "GWO-elitist"):
        b = np.array([r["cost"] for r in c1["runs"]["original"][a]]); l = np.array([r["cost"] for r in c3[a]])
        lam[a] = dict(baldwin_mean=float(b.mean()), lamarck_mean=float(l.mean()), lamarck_sd=float(l.std(ddof=1)),
                      lamarck_best=float(l.min()), lamarck_gap_pct=float(100 * (l.mean() - BK) / BK),
                      lamarck_feasible=int(sum(r["feasible"] for r in c3[a])),
                      p_baldwin_vs_lamarck=float(mannwhitneyu(b, l, alternative="two-sided").pvalue),
                      A12_lamarck_vs_baldwin=float(a12(l, b)))
        print(a, lam[a])
    lam["GWO_vs_elitist_lamarck"] = c3["test_GWO_vs_elitist"]
    g = np.array([r["cost"] for r in c3["GWO"]]); e = np.array([r["cost"] for r in c3["GWO-elitist"]])
    lam["GWO_vs_elitist_lamarck"]["A12"] = float(a12(g, e))
    print(lam["GWO_vs_elitist_lamarck"])
    out["lamarckian"] = lam
json.dump(out, open(os.path.join(ROOT, "results", "C2_statistics.json"), "w"), indent=2)
