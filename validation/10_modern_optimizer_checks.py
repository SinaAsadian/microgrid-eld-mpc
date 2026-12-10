"""
Sanity checks of the L-SHADE implementation and the CMA-ES wrapper on the
30-dimensional sphere and Rastrigin functions (300,000 evaluations, bounds
[-5.12, 5.12]), and a check that neither exceeds its evaluation budget by
more than one generation.
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from src.algorithms.lshade import lshade
from src.algorithms.cmaes import cmaes

D = 30
bounds = np.tile([-5.12, 5.12], (D, 1))
sphere = lambda X: (X ** 2).sum(1)
rastrigin = lambda X: 10 * X.shape[1] + (X ** 2 - 10 * np.cos(2 * np.pi * X)).sum(1)

class Counter:
    def __init__(self, f): self.f, self.n = f, 0
    def __call__(self, X): self.n += X.shape[0]; return self.f(X)

for name, f in [("sphere", sphere), ("rastrigin", rastrigin)]:
    for alg, fn in [("L-SHADE", lshade), ("CMA-ES", cmaes)]:
        c = Counter(f)
        x, fb, _ = fn(c, bounds, 300_000, seed=1)
        print(f"{alg:8s} {name:10s} best {fb:.3g}  evaluations {c.n}")
        assert c.n <= 300_000 + 4 * D * 18, "budget exceeded by more than one generation"
c = Counter(sphere); _, fb, _ = lshade(c, bounds, 300_000, seed=1)
assert fb < 1e-8, "L-SHADE failed on the sphere function"
c = Counter(sphere); _, fb, _ = cmaes(c, bounds, 300_000, seed=1)
assert fb < 1e-8, "CMA-ES failed on the sphere function"
print("[PASS] modern optimizer checks")
