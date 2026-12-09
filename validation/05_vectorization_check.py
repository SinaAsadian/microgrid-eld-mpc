import numpy as np
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src import model as M

rng = np.random.default_rng(0)
Ps = rng.uniform(0, 1.5, size=(25, 3))
for variant in ["A", "B"]:
    scalar_vals = np.array([M.penalized_fitness(Ps[i], 5, variant=variant) for i in range(25)])
    batch_vals = M.penalized_fitness_batch(Ps, 5, variant=variant)
    max_diff = np.max(np.abs(scalar_vals - batch_vals))
    status = "PASS" if max_diff < 1e-9 else "FAIL"
    print(f"[{status}] Variant {variant}: scalar vs batch fitness, max diff = {max_diff:.2e}")
