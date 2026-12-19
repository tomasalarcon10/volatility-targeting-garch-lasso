"""Run forecasts, evaluate them out of sample and backtest volatility targeting.
Writes outputs/metrics.json, outputs/forecasts.csv, outputs/parity.json, outputs/app_data.json and the app."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import forecast as F
import strategy as S
from data import FEATURES, LABELS, load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
TARGET, CAP, COST = 0.15, 1.5, 2.0
MODELS = ["garch", "har", "ridge", "lasso", "naive"]
NAMES = {"garch": "GARCH(1,1)-t", "har": "HAR (OLS)", "ridge": "Ridge", "lasso": "Lasso", "naive": "Naive 22-day", "bh": "Buy and hold SPY"}
STRESS = {"COVID crash": ("2020-02-19", "2020-03-23"), "2022 bear market": ("2022-01-03", "2022-10-12"), "Aug 2024 carry unwind": ("2024-07-16", "2024-08-05"),
          "Apr 2025 tariff shock": ("2025-02-19", "2025-04-08"), "Q4 2018 selloff": ("2018-09-20", "2018-12-24")}


def main():
    OUT.mkdir(exist_ok=True)
    f = load()
    reg, coefs = F.regression_forecasts(f)
    g, gparams = F.garch_forecasts(f)
    fc = pd.DataFrame({"garch": g, **reg, "naive": F.naive_forecast(f)})
    oos = f.loc[F.OOS_START:].copy()
    fc = fc.loc[oos.index]
    ev = oos.dropna(subset=["y"])
    rv = (ev["rv_fwd"] / 5).values
    lrv = np.log(rv + 1e-8)
    fcast = {}
    loss = {}
    for k in MODELS:
        x = fc.loc[ev.index, k].values
        loss[k] = S.qlike(rv + 1e-10, x)
        a, b, r2 = S.mincer_zarnowitz(lrv, np.log(x))
        fcast[k] = {"qlike": float(loss[k].mean()), "mse_log": float(((np.log(x) - lrv) ** 2).mean()), "mz_a": a, "mz_b": b, "mz_r2": r2, "mean_ratio": float(x.mean() / rv.mean())}
    dm = {k: dict(zip(("z", "p"), S.diebold_mariano(loss[k], loss["lasso"]))) for k in MODELS if k != "lasso"}
    spy, rf = oos["spy_ret"].values, oos["rf_daily"].values
    rets, wts = {}, {}
    for k in MODELS:
        w = S.weights(fc[k].values, TARGET, CAP)
        wts[k] = w
        rets[k] = S.backtest(w, spy, rf, COST)
    rets["bh"] = spy[1:].copy()
    wts["bh"] = np.ones(len(spy))
    days = oos.index[1:]
    rf1 = rf[1:]
    perf = {k: {**S.perf(v, rf1), "turnover": float(np.abs(np.diff(wts[k])).sum() / (len(v) / 252)), "avg_w": float(wts[k][:-1].mean())} for k, v in rets.items()}
    sharpe_tests = {k: dict(zip(("z", "p"), S.sharpe_test(rets[k] - rf1, rets["bh"] - rf1))) for k in MODELS}
    r5 = pd.Series(spy[1:], index=days).rolling(5).apply(lambda x: np.prod(1 + x) - 1, raw=True)
    worst = []
    s = r5.copy()
    while len(worst) < 10:
        d = s.idxmin()
        worst.append(d)
        i = s.index.get_loc(d)
        s.iloc[max(0, i - 10):i + 11] = np.nan
    pre = {}
    for k in ["garch", "lasso", "naive"]:
        wser = pd.Series(wts[k][:-1], index=days)
        pre[k] = float(np.mean([wser.iloc[days.get_loc(d) - 5] for d in worst]))
    worst_tab = []
    for d in worst:
        i = days.get_loc(d)
        worst_tab.append({"end": str(d.date()), "spy_5d": float(r5.loc[d]), **{k: float(np.prod(1 + rets[k][i - 4:i + 1]) - 1) for k in ("garch", "lasso", "bh")},
                          "w_before_lasso": float(wts["lasso"][i - 5]), "vix_before": None})
    stress = {}
    for name, (a, b) in STRESS.items():
        sl = (days >= pd.Timestamp(a)) & (days <= pd.Timestamp(b))
        stress[name] = {"from": a, "to": b, **{k: float(np.prod(1 + rets[k][sl]) - 1) for k in ("bh", "garch", "lasso", "naive")},
                        "w_start_lasso": float(wts["lasso"][np.argmax(sl)]), "w_start_garch": float(wts["garch"][np.argmax(sl)])}
    yr = pd.DataFrame({k: rets[k] for k in ("bh", "lasso", "garch")}, index=days)
    yearly_vol = (yr.groupby(yr.index.year).std() * np.sqrt(252)).round(6)
    gp = gparams[-1]
    m = {"oos": [str(oos.index[0].date()), str(oos.index[-1].date())], "days": len(days), "target": TARGET, "cap": CAP, "cost_bps": COST, "names": NAMES, "labels": LABELS,
         "forecast": fcast, "dm_vs_lasso": dm, "perf": perf, "sharpe_vs_bh": sharpe_tests, "worst_weeks": worst_tab, "exposure_before_worst": pre, "stress": stress,
         "yearly_vol": {str(k): v for k, v in yearly_vol.to_dict(orient="index").items()},
         "garch_last": {**gp, "persistence": gp["alpha[1]"] + gp["beta[1]"], "half_life": float(np.log(0.5) / np.log(gp["alpha[1]"] + gp["beta[1]"])),
                        "long_run_vol": float(np.sqrt(gp["omega"] / (1 - gp["alpha[1]"] - gp["beta[1]"]) * 252) / 100)},
         "coefs": coefs, "garch_params": gparams, "features": FEATURES}
    (OUT / "metrics.json").write_text(json.dumps(m, indent=1))
    out = fc.copy()
    out["rv_fwd_daily"] = oos["rv_fwd"] / 5
    out["spy_ret"], out["rf_daily"], out["vix"] = spy, rf, np.sqrt(np.exp(oos["lvix"]) * 252) * 100
    out.to_csv(OUT / "forecasts.csv")
    eq = pd.DataFrame({k: np.cumprod(1 + v) for k, v in rets.items()}, index=days)
    eq.round(6).to_csv(OUT / "equity.csv")
    cases = [(0.15, 1.5, 2.0, 0.0, "lasso"), (0.10, 1.0, 5.0, 0.1, "garch"), (0.20, 2.0, 0.0, 0.05, "naive")]
    par = []
    for t, c, cb, band, k in cases:
        w = S.weights(fc[k].values, t, c, band)
        r = S.backtest(w, spy, rf, cb)
        par.append({"t": t, "cap": c, "cost": cb, "band": band, "model": k, "ret": r.tolist(), "perf": S.perf(r, rf1)})
    (OUT / "parity.json").write_text(json.dumps(par))
    app = {"dates": [str(d.date()) for d in oos.index], "fc": {k: [float(x) for x in fc[k].values] for k in MODELS}, "spy": [float(x) for x in spy], "rf": [float(x) for x in rf],
           "names": NAMES, "defaults": {"t": TARGET, "cap": CAP, "cost": COST, "band": 0.0, "model": "lasso"}}
    (OUT / "app_data.json").write_text(json.dumps(app, separators=(",", ":")))
    html = (ROOT / "app" / "index.html").read_text().replace("/*DATA*/", "const DATA = " + json.dumps(app, separators=(",", ":")) + ";").replace("/*VT*/", (ROOT / "app" / "voltarget.js").read_text())
    (OUT / "vol_targeting.html").write_text(html)
    for k in MODELS:
        print(k, {a: round(b, 4) for a, b in fcast[k].items()}, dm.get(k))
    for k, v in perf.items():
        print(k, {a: round(b, 4) for a, b in v.items()}, sharpe_tests.get(k))
    print(pre)
    for w_ in worst_tab:
        print(w_)
    for k, v in stress.items():
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items()})
    print(m["garch_last"])
    print(yearly_vol)


if __name__ == "__main__":
    main()
