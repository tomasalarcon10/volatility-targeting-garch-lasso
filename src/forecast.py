"""Walk-forward forecasts of the average daily variance over the next 5 days: GARCH(1,1)-t, HAR (OLS), Ridge, Lasso and a naive 22-day estimate."""
import warnings

import numpy as np
import pandas as pd
from arch import arch_model
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data import FEATURES, H, HAR

OOS_START = "2015-01-01"


def regression_forecasts(f):
    """Refit each January on all data with a known target (the last H days before the refit are dropped to avoid peeking)."""
    out = {k: pd.Series(np.nan, index=f.index) for k in ("har", "ridge", "lasso")}
    coefs = []
    years = sorted(set(f.loc[OOS_START:].index.year))
    for yr in years:
        start = pd.Timestamp(f"{yr}-01-01")
        train = f.loc[:start - pd.Timedelta(days=1)].iloc[:-H].dropna(subset=["y"])
        test = f.loc[start:pd.Timestamp(f"{yr}-12-31")]
        X, y = train[FEATURES].values, train["y"].values
        cv = TimeSeriesSplit(n_splits=5)
        models = {"har": make_pipeline(StandardScaler(), LinearRegression()),
                  "ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 4, 60), cv=cv)),
                  "lasso": make_pipeline(StandardScaler(), LassoCV(alphas=np.logspace(-5, 0, 60), cv=cv, max_iter=50000))}
        for k, mdl in models.items():
            cols = HAR if k == "har" else FEATURES
            Xk = train[cols].values
            mdl.fit(Xk, y)
            s2 = float(np.var(y - mdl.predict(Xk)))
            out[k].loc[test.index] = np.exp(mdl.predict(test[cols].values) + s2 / 2)
            est = mdl[-1]
            coefs.append({"year": yr, "model": k, "alpha": float(getattr(est, "alpha_", 0.0)), "coef": dict(zip(cols, map(float, est.coef_))), "resid_var": s2})
    return out, coefs


def garch_forecasts(f, step=21):
    """GARCH(1,1) with Student-t errors on returns in percent, refit every `step` days on an expanding window."""
    r = f["r"] * 100
    idx = f.index
    oos = np.where(idx >= pd.Timestamp(OOS_START))[0]
    fc = pd.Series(np.nan, index=idx)
    params = []
    for b0 in range(oos[0], len(idx), step):
        b1 = min(b0 + step, len(idx))
        am = arch_model(r.iloc[:b0], mean="Constant", vol="GARCH", p=1, q=1, dist="t")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = am.fit(disp="off")
        fixed = arch_model(r.iloc[:b1], mean="Constant", vol="GARCH", p=1, q=1, dist="t").fix(res.params)
        v = fixed.forecast(horizon=H, start=b0, reindex=False).variance
        fc.iloc[b0:b1] = v.mean(axis=1).values / 1e4
        params.append({"date": str(idx[b0].date()), **{k: float(v_) for k, v_ in res.params.items()}})
    return fc, params


def naive_forecast(f):
    return np.exp(f["lrv22"])
