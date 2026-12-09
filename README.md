# Economic Dispatch and MPC of an Islanded Microgrid — Reproducible Python Implementation

Python implementation of the economic load dispatch (ELD) and model predictive control (MPC) study from my MSc thesis at Politecnico di Milano (*Economic Dispatch and Sensitivity Analysis of an Islanded Microgrid using Metaheuristic Optimization and Model Predictive Control*, 2025). The original study was done in MATLAB; this repository re-implements it in Python and re-examines its conclusions under a pre-specified experimental protocol.

## What the code does

- **System model** (`src/model.py`, `src/data.py`): 24-hour islanded microgrid with dispatchable generators (quadratic cost curves, operating limits), PV, wind and a battery, with an hourly power-balance constraint.
- **Optimizers** (`src/algorithms/`): particle swarm optimization (PSO), grey wolf optimizer (GWO) and cuckoo search (CSA), plus a gradient-based SLSQP reference (SciPy).
- **MPC** (`src/mpc*.py`): receding-horizon dispatch with PSO or SLSQP as the internal solver, perfect-foresight and forecast-error variants, and a physical-recourse formulation.
- **Experiments** (`experiments/`): static ELD, MPC, confirmatory runs (N = 30 seeded runs per method, master seed 20260812), equal-evaluation-budget comparison, forecast-error scenarios and an MPC solver comparison.
- **Statistics** (`analysis/`): Friedman test, Kendall's W, confidence intervals and power analysis.
- **Validation** (`validation/`): independent checks of sign conventions, cost components, algorithm behaviour and vectorization.

## Main findings

1. With 30 seeded runs per method, the three metaheuristics differ by less than one cent per hour (under $0.20 per day). The ranking is statistically detectable (Friedman test) but practically negligible. Under the original settings cuckoo search used about 40% fewer function evaluations than PSO and GWO; equalizing the budget leaves the ranking unchanged.
2. The cost gap originally attributed to MPC came from the stochastic solver running inside it. With SLSQP inside the MPC loop, MPC reproduces the static optimum exactly ($953.635/day for the dispatchable units), because this system has no coupling between hours (no ramp limits, storage state or start-up costs), so the horizon problem separates in time.
3. Treating the constraint-penalty term as an economic cost of forecast error inflates the daily cost substantially. With a physical-recourse formulation, where the generators re-balance after the true demand is known, forecast error adds no extra cost for this system, again because nothing links one hour to the next.

## Running

```bash
pip install -r requirements.txt
python validation/03_component_checks.py      # quick sanity checks
python experiments/01_static_eld.py           # static dispatch, all methods
python experiments/08_mpc_solver_comparison.py
python figures_generation/01_gen_figures_2_3_4.py   # figures are written to figures_output/
```

Scripts resolve paths from their own location and can be run from the repository root. Results are written to `results/` (the stored results are included for reference).

## Data source

System data follow Bhoye & Purohit (2016), *IEEE SCEECS*, doi:10.1109/SCEECS.2016.7509294, as used in the thesis.

## License

MIT
