import numpy as np
sigma_planning = 0.10
for N in [30, 50, 100, 150, 200]:
    se = sigma_planning/np.sqrt(N)
    ci_halfwidth = 1.96*se
    print(f"N={N:4d}: SE={se:.4f}, 95% CI half-width=${ci_halfwidth:.4f}")
