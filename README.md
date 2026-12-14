# Evaluation Choices in Metaheuristic Economic Dispatch and Predictive Control — Code and Data

Code, data, seeds and results for the paper *How Evaluation Choices Shape Conclusions in Metaheuristic Economic Dispatch and Predictive Control: Evidence from Three Benchmark Cases* (S. Asadian). The study started from my MSc thesis at Politecnico di Milano (*Economic Dispatch and Sensitivity Analysis of an Islanded Microgrid using Metaheuristic Optimization and Model Predictive Control*, 2025), originally done in MATLAB and re-implemented here in Python, and extends it to two harder benchmark cases.

## Test cases

| Case | System | Problem class | Exact reference |
|:--|:--|:--|:--|
| A | Islanded microgrid of the thesis (3 units, PV, wind, fixed battery) | Separable, convex | SLSQP / merit order |
| B | Ten-unit dynamic economic dispatch with ramp limits and a battery (assumed parameters) | Convex QP | CVXPY + Clarabel |
| C | Ten-unit dynamic economic dispatch with valve-point effects | Non-convex | Best known $1,016,311 (Pan, Jian & Yang, arXiv:1703.03685) |

The ten-unit data are taken from the CEC 2011 benchmark code and validated by re-evaluating the published optimal schedule (`validation/08_ded10_data_check.py`).

## Repository layout

- `src/` — Case A model, MPC variants and data (`model.py`, `data.py`, `mpc*.py`); Case B/C model, exact MPC, PSO-based MPC, repair operator and the gap decomposition (`src/ded/`).
- `src/algorithms/` — PSO, GWO (thesis variant), GWO-elitist (reference formulation), GWO with Lamarckian repair, cuckoo search, L-SHADE (own implementation following Tanabe & Fukunaga 2014) and a CMA-ES wrapper around `pycma` with IPOP restarts.
- `experiments/` — `01`–`08`: Case A (static dispatch, MPC, confirmatory protocol with master seed 20260812, equal-budget comparison, forecast error, MPC solver comparison); `B1`–`B3`: Case B horizon sweep, MPC solver comparison and forecast error; `C1`–`C3`: Case C thesis algorithms, modern optimizers, Lamarckian repair; `D1`–`D5`: gap decomposition under perfect foresight and forecast error, terminal-condition and re-dispatch sensitivity analyses, additional window solvers.
- `analysis/` — statistics (Friedman/Kendall W/Wilcoxon for Case A; Kruskal–Wallis, Holm-corrected Mann–Whitney and Vargha–Delaney A12 for Case C; t-based confidence intervals and the order-dependent and Shapley decompositions for Case B).
- `validation/` — independent checks (sign conventions, cost components, algorithm behaviour, vectorization, recourse model, historical totals, ten-unit data, Case A merit order, modern optimizers on sphere/Rastrigin).
- `results/` — all result files, including per-run seeds; `*_partial.jsonl` files are the incremental logs from which the JSON summaries are built.
- `figures_generation/` — scripts for all figures (written to `figures_output/`).

## Main findings

1. **Runs and budgets.** Significance of algorithm differences depended on the number of runs and on budget parity; equalizing evaluation budgets removed the GWO–PSO difference in both Case A and Case C.
2. **Solver inside MPC.** In Case A the whole apparent MPC premium came from the PSO solver. In Case B the solver gap of PSO-based MPC was 13–25 (repair) or 80–210 (penalty) times the genuine horizon gap and reversed the ranking of horizons; the reversal persisted with 1,000 PSO iterations and with CMA-ES as window solver (solver gap still 4–41 times the horizon gap).
3. **Forecast error.** Under forecast error the split between information and solver effects depends on the order of evaluation; with a battery the solver term was the largest component in either order.
4. **Constraint handling.** Penalty-only handling gave no feasible schedule in Case C and reversed the algorithm ranking.
5. **Modern optimizers.** CMA-ES and L-SHADE (initial population 100) were the best algorithms in Case C, about 1.6–1.7% above the best known cost; L-SHADE with its default initial population (18D) was no better than GWO.

## Running

```bash
pip install -r requirements.txt
python validation/03_component_checks.py      # quick sanity checks
python experiments/01_static_eld.py           # static dispatch, all methods
python experiments/08_mpc_solver_comparison.py
python validation/08_ded10_data_check.py      # ten-unit data against the published optimum
python experiments/B1_horizon_sweep.py        # Case B, exact MPC
python experiments/C1_ded_vpe.py              # Case C (long run)
python analysis/C2_modern_statistics.py
python analysis/D_decomposition_statistics.py
python figures_generation/04_gen_figures_cases_B_C.py
python figures_generation/01_gen_figures_2_3_4.py   # figures are written to figures_output/
```

Scripts resolve paths from their own location and can be run from the repository root. Results are written to `results/` (the stored results are included for reference).

## Data source

Case A: system data follow Bhoye et al. (2016), *IEEE SCEECS*, doi:10.1109/SCEECS.2016.7509294, as used in the thesis. Cases B and C: ten-unit system of Attaviriyanupap et al. (2002), *IEEE Trans. Power Syst.* 17, 411–416, as distributed in the CEC 2011 benchmark suite; the battery of Case B is an assumption of this study.

Tested with Python 3.13, NumPy 2.5, SciPy 1.18, CVXPY 1.9 (Clarabel 0.11) and pycma 4.6.0.

## License

MIT
