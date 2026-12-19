"""Volatility targeting (mirrored in app/voltarget.js) and evaluation statistics."""
import math

import numpy as np
from scipy import stats


def weights(var_fc, target=0.15, cap=1.5, band=0.0):
    """Daily weight in SPY decided at the close: min(cap, target daily vol / forecast daily vol); move only if the change exceeds `band`."""
    td = target / math.sqrt(252)
    raw = np.minimum(cap, td / np.sqrt(var_fc))
    w = np.empty(len(raw))
    cur = raw[0]
    for i, x in enumerate(raw):
        if abs(x - cur) > band:
            cur = x
        w[i] = cur
    return w


def backtest(w, spy, rf, cost_bps=2.0):
    """w[t] is held over day t+1. Returns daily net returns for days 1..n-1 and turnover."""
    n = len(w)
    ret = np.zeros(n - 1)
    for t in range(1, n):
        prev = w[t - 2] if t >= 2 else w[0]
        ret[t - 1] = w[t - 1] * spy[t] + (1 - w[t - 1]) * rf[t] - cost_bps / 1e4 * abs(w[t - 1] - prev)
    return ret


def perf(ret, rf, days=252):
    ex = ret - rf
    eq = np.cumprod(1 + ret)
    dd = eq / np.maximum.accumulate(eq) - 1
    r5 = np.array([np.prod(1 + ret[i:i + 5]) - 1 for i in range(0, len(ret) - 4)])
    q = np.quantile(ret, 0.01)
    return {"cagr": float(eq[-1] ** (days / len(ret)) - 1), "vol": float(ret.std(ddof=1) * math.sqrt(days)), "sharpe": float(ex.mean() / ex.std(ddof=1) * math.sqrt(days)),
            "max_dd": float(dd.min()), "worst_day": float(ret.min()), "worst_5d": float(r5.min()), "cvar_1": float(ret[ret <= q].mean()), "total": float(eq[-1] - 1)}


def sharpe_test(a, b):
    """Jobson-Korkmaz test with Memmel's correction for two Sharpe ratios on the same days (daily units)."""
    s1, s2 = a.mean() / a.std(ddof=1), b.mean() / b.std(ddof=1)
    rho = np.corrcoef(a, b)[0, 1]
    T = len(a)
    v = (2 - 2 * rho + 0.5 * (s1 ** 2 + s2 ** 2 - 2 * s1 * s2 * rho ** 2)) / T
    z = (s1 - s2) / math.sqrt(v)
    return float(z), float(2 * stats.norm.sf(abs(z)))


def qlike(rv, fc):
    x = rv / fc
    return x - np.log(x) - 1


def diebold_mariano(l1, l2, lag=4):
    """DM test on loss differentials d = l1 - l2 with a Newey-West variance (lag for the overlapping 5-day targets)."""
    d = l1 - l2
    n = len(d)
    dc = d - d.mean()
    v = dc @ dc / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    z = d.mean() / math.sqrt(v / n)
    return float(z), float(2 * stats.norm.sf(abs(z)))


def mincer_zarnowitz(y, x):
    """Regress log realized on log forecast: unbiased forecasts give intercept 0 and slope 1."""
    X = np.column_stack([np.ones(len(x)), x])
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    r2 = 1 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return float(b[0]), float(b[1]), float(r2)
