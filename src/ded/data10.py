"""
Ten-unit dynamic economic dispatch test system.

Source: Attaviriyanupap, Kita, Tanaka, Hasegawa (2002), "A hybrid EP and SQP
for dynamic economic dispatch with nonsmooth fuel cost function",
IEEE Trans. Power Syst. 17(2), 411-416, as distributed in the official
CEC 2011 real-world benchmark code (problem 11.2, fn_DED_10.m).

Validation (see validation/08_ded10_data_check.py): evaluating the published
MILP-IPM schedule of Pan, Jian & Yang (arXiv:1703.03685, Table IV) with these
data gives $1,016,310.98, matching the reported $1,016,311.

Cost of unit i:  a_i P^2 + b_i P + c_i + |e_i sin(f_i (Pmin_i - P))|
(the CEC 2011 code labels the quadratic coefficient 'a' and the constant 'c').
No transmission losses. Initial unit outputs are not specified, so ramp
limits apply from hour 2 onward.
"""
import numpy as np

DEMAND = np.array([1036, 1110, 1258, 1406, 1480, 1628, 1702, 1776, 1924, 2072,
                   2146, 2220, 2072, 1924, 1776, 1554, 1480, 1628, 1776, 2072,
                   1924, 1628, 1332, 1184], dtype=float)  # MW, hours 1..24

#            Pmin   Pmax   a(quad)   b       c(const)  e     f
_UNITS = np.array([
    [150,  470, 0.00043, 21.60,  958.20, 450, 0.041],
    [135,  460, 0.00063, 21.05, 1313.60, 600, 0.036],
    [ 73,  340, 0.00039, 20.81,  604.97, 320, 0.028],
    [ 60,  300, 0.00070, 23.90,  471.60, 260, 0.052],
    [ 73,  243, 0.00079, 21.62,  480.29, 280, 0.063],
    [ 57,  160, 0.00056, 17.87,  601.75, 310, 0.048],
    [ 20,  130, 0.00211, 16.51,  502.70, 300, 0.086],
    [ 47,  120, 0.00480, 23.23,  639.40, 340, 0.082],
    [ 20,   80, 0.10908, 19.58,  455.60, 270, 0.098],
    [ 55,   55, 0.00951, 22.54,  692.40, 380, 0.094],
])
PMIN, PMAX, A, B, C, E, F = (_UNITS[:, k].copy() for k in range(7))
UR = np.array([80, 80, 80, 50, 50, 50, 30, 30, 30, 30], dtype=float)  # MW/h
DR = UR.copy()
N_UNITS, N_HOURS = 10, 24

def smooth_cost(P):
    """Quadratic fuel cost (no valve-point term). P: (..., 10)."""
    return np.sum(A * P**2 + B * P + C, axis=-1)

def vpe_cost(P):
    """Fuel cost with valve-point effect. P: (..., 10)."""
    return np.sum(A * P**2 + B * P + C + np.abs(E * np.sin(F * (PMIN - P))), axis=-1)

def check_schedule(P, demand=DEMAND, tol=1e-4):
    """Return dict of maximum constraint violations for a (24,10) schedule."""
    P = np.asarray(P, float)
    bal = np.abs(P.sum(1) - demand).max()
    bnd = max(np.max(PMIN - P), np.max(P - PMAX), 0.0)
    dP = np.diff(P, axis=0)
    rmp = max(np.max(dP - UR), np.max(-dP - DR), 0.0)
    return dict(balance=float(bal), bounds=float(bnd), ramp=float(rmp), feasible=bool(bal <= tol and bnd <= tol and rmp <= tol))
