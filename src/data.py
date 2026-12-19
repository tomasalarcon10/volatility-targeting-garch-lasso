"""Daily panel: S&P 500 log returns, realized-variance features, VIX features, the 5-day-ahead realized-variance target and SPY/cash returns."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
H = 5
FEATURES = ["lrv1", "lrv5", "lrv22", "lrv66", "lvix", "vix_slope", "neg_r", "r5"]
HAR = ["lrv1", "lrv5", "lrv22"]
LABELS = {"lrv1": "log r² today", "lrv5": "log mean r², 5 days", "lrv22": "log mean r², 22 days", "lrv66": "log mean r², 66 days", "lvix": "log VIX² (daily units)",
          "vix_slope": "VIX / VIX3M", "neg_r": "Return if negative", "r5": "5-day return"}
EPS = 1e-8


def load():
    d = pd.read_csv(ROOT / "data" / "raw" / "daily.csv", index_col=0, parse_dates=True)
    d["^IRX"] = d["^IRX"].ffill()
    r = np.log(d["^GSPC"]).diff()
    r2 = r ** 2
    f = pd.DataFrame(index=d.index)
    f["r"] = r
    f["lrv1"] = np.log(r2 + EPS)
    for k in (5, 22, 66):
        f[f"lrv{k}"] = np.log(r2.rolling(k).mean() + EPS)
    f["lvix"] = np.log((d["^VIX"] / 100) ** 2 / 252)
    f["vix_slope"] = d["^VIX"] / d["^VIX3M"]
    f["neg_r"] = r.clip(upper=0)
    f["r5"] = r.rolling(5).sum()
    f["rv_fwd"] = sum(r2.shift(-k) for k in range(1, H + 1))
    f["y"] = np.log(f["rv_fwd"] / H + EPS)
    f["spy_ret"] = d["SPY"].pct_change()
    f["rf_daily"] = (d["^IRX"] / 100 / 252).shift(1)
    return f.iloc[67:]
