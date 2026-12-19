"""Plain normal GARCH(1,1) used in the Excel workbook: same recursion and likelihood as the spreadsheet, fitted with scipy."""
import math

import numpy as np
from scipy.optimize import minimize


def filter_var(r, omega, alpha, beta):
    """sigma2[0] = sample variance; sigma2[t] = omega + alpha r[t-1]^2 + beta sigma2[t-1]."""
    s = np.empty(len(r))
    s[0] = r.var(ddof=1)
    for t in range(1, len(r)):
        s[t] = omega + alpha * r[t - 1] ** 2 + beta * s[t - 1]
    return s


def loglik(r, omega, alpha, beta):
    s = filter_var(r, omega, alpha, beta)
    return float(-0.5 * np.sum(np.log(2 * math.pi) + np.log(s) + r ** 2 / s))


def fit(r):
    v = r.var()
    obj = lambda p: -loglik(r, *p) if p[0] > 0 and p[1] >= 0 and p[2] >= 0 and p[1] + p[2] < 0.9999 else 1e10  # noqa: E731
    best = None
    for a0, b0 in ((0.1, 0.85), (0.05, 0.9), (0.15, 0.8)):
        res = minimize(obj, [v * (1 - a0 - b0), a0, b0], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-10, "maxiter": 20000, "maxfev": 40000})
        if best is None or res.fun < best.fun:
            best = res
    return [float(x) for x in best.x], -float(best.fun)
