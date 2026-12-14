import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures_output"); os.makedirs(OUT, exist_ok=True)
R = lambda f: json.load(open(os.path.join(ROOT, "results", f)))
plt.rcParams.update({"font.size": 10, "figure.dpi": 150, "savefig.dpi": 300})

# ---- Fig B1: horizon gap vs Np ----
b1 = R("B1_horizon_sweep.json")
fig, ax = plt.subplots(figsize=(6.2, 4))
labels = {"0MW_0MWh": "No battery", "50MW_200MWh": "50 MW / 200 MWh", "100MW_400MWh": "100 MW / 400 MWh", "200MW_800MWh": "200 MW / 800 MWh"}
for (k, lab), mk in zip(labels.items(), "osD^"):
    Np = [int(n) for n, v in b1["mpc"][k].items() if v["gap"] is not None]
    gap = [max(b1["mpc"][k][str(n)]["gap"], 0) for n in Np]
    ax.plot(Np, gap, marker=mk, label=lab)
ax.set_xscale("log", base=2); ax.set_xticks([2, 3, 4, 6, 8, 12, 24]); ax.set_xticklabels(["2", "3", "4", "6", "8", "12", "24"])
ax.set_xlabel("Prediction horizon $N_p$ (h)"); ax.set_ylabel("MPC cost minus full-day optimum ($/day)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
ax.text(0.98, 0.95, "$N_p$ = 1: infeasible (ramp limits)", transform=ax.transAxes, ha="right", va="top", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/figB1_horizon_sweep.png"); plt.close()

# ---- Fig B2: forecast error, unserved energy and fuel by strategy ----
b3 = R("B3_forecast_error.json")
strats = ["dayahead", "mpc3", "mpc6", "mpc12", "mpc24"]; names = ["Day-ahead", "MPC 3 h", "MPC 6 h", "MPC 12 h", "MPC 24 h"]
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, sig in zip(axes, ["0.02", "0.03"]):
    x = np.arange(len(strats)); w = 0.38
    for j, (k, lab, col) in enumerate([("0MW_0MWh", "No battery", "#7F8FA6"), ("100MW_400MWh", "100 MW / 400 MWh", "#C0504D")]):
        rows = b3["results"][k][sig]
        us = [np.mean([r[s]["unserved"] + r[s]["spill"] for r in rows]) for s in strats]
        ax.bar(x + (j - 0.5) * w, us, w, label=lab, color=col)
    ax.set_xticks(x); ax.set_xticklabels(names, rotation=20); ax.set_title(f"Forecast error $\\sigma$ = {int(float(sig)*100)}%", fontsize=10)
    ax.set_ylabel("Unserved + spilled energy (MWh/day)"); ax.grid(axis="y", alpha=0.3)
axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/figB2_forecast_error.png"); plt.close()

# ---- Fig C1: final costs per algorithm and condition (incl. modern optimizers, C2) ----
c1 = R("C1_ded_vpe.json"); BK = c1["best_known"]
c2p = os.path.join(ROOT, "results", "C2_modern_optimizers.json")
c2 = json.load(open(c2p)) if os.path.exists(c2p) else {"runs": {}}
base = ["GWO", "GWO-elitist", "PSO", "CSA"]; modern = ["L-SHADE", "L-SHADE (NP0=100)", "CMA-ES"]
lab = {"L-SHADE (NP0=100)": "L-SHADE\n(NP$_0$=100)"}
cols = {"GWO": "#4F81BD", "GWO-elitist": "#9BBB59", "PSO": "#F79646", "CSA": "#8064A2",
        "L-SHADE": "#4BACC6", "L-SHADE (NP0=100)": "#2C7FB8", "CMA-ES": "#C0504D"}
conds = [("original", "Repair, 100,100 evaluations"), ("near_equalized", "Repair, about 62,100 evaluations"), ("penalty_only", "Penalty only (all infeasible)")]
fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True, gridspec_kw={"width_ratios": [7, 7, 4]})
for ax, (c, title) in zip(axes, conds):
    algs = base + ([a for a in modern if a in c2["runs"].get(c, {})])
    src = lambda a: (c1["runs"][c][a] if a in base else c2["runs"][c][a])
    data = [np.array([r["cost"] for r in src(a)]) / 1e6 for a in algs]
    bp = ax.boxplot(data, tick_labels=[lab.get(a, a) for a in algs], patch_artist=True, showmeans=True, widths=0.6)
    for p, a in zip(bp["boxes"], algs):
        p.set_facecolor(cols[a]); p.set_alpha(0.7)
    ax.axhline(BK / 1e6, color="k", ls="--", lw=1, label="Best known ($1,016,311)")
    ax.set_title(title, fontsize=9.5); ax.tick_params(axis="x", rotation=35, labelsize=8); ax.grid(axis="y", alpha=0.3)
axes[0].set_ylabel("24-hour cost (million $)"); axes[0].legend(fontsize=8, loc="upper left")
plt.tight_layout(); plt.savefig(f"{OUT}/figC1_ded_costs.png"); plt.close()

# ---- Fig C2: run-count bootstrap ----
cs = R("C_statistics.json")["bootstrap_original"]["results"]
N = sorted(int(n) for n in cs)
fig, ax = plt.subplots(figsize=(6, 3.8))
ax.plot(N, [cs[str(n)]["p_detect_GWO_vs_PSO"] for n in N], "s-", label="Significant GWO vs PSO difference")
ax.plot(N, [cs[str(n)]["p_same_ranking"] for n in N], "o--", label="Same four-algorithm ranking as N = 30")
ax.axhline(0.8, color="k", ls=":", lw=1)
ax.set_xlabel("Runs per algorithm, N"); ax.set_ylabel("Probability (bootstrap)"); ax.set_ylim(0, 1.05)
ax.legend(fontsize=8, loc="lower right"); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(f"{OUT}/figC2_runcount.png"); plt.close()
print("Figures B1, B2, C1, C2 done")
