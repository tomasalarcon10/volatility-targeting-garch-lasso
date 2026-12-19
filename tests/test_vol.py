import json
import math
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import garch_excel as G  # noqa: E402
import strategy as S  # noqa: E402

MET = json.loads((ROOT / "outputs" / "metrics.json").read_text())


def simulate_garch(n, omega, alpha, beta, seed=0):
    rng = np.random.default_rng(seed)
    r, s = np.zeros(n), omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = math.sqrt(s) * rng.standard_normal()
        s = omega + alpha * r[t] ** 2 + beta * s
    return r


def test_garch_mle_recovers_true_parameters():
    r = simulate_garch(6000, 0.05, 0.10, 0.85)
    (om, al, be), _ = G.fit(r)
    assert abs(al - 0.10) < 0.03 and abs(be - 0.85) < 0.05 and abs(om / (1 - al - be) - 1.0) < 0.25


def test_weights_cap_and_band():
    fc = np.array([0.0001, 0.0004, 0.00041, 0.0016]) / 1
    w = S.weights(fc, 0.15, 1.5)
    td = 0.15 / math.sqrt(252)
    assert np.isclose(w[0], min(1.5, td / 0.01)) and np.isclose(w[1], td / 0.02) and np.isclose(w[3], td / 0.04)
    wb = S.weights(fc, 0.15, 1.5, band=0.05)
    assert wb[2] == wb[1]


def test_backtest_by_hand():
    w = np.array([1.0, 0.5, 0.5])
    spy = np.array([0, 0.02, -0.04])
    rf = np.array([0, 0.0001, 0.0001])
    r = S.backtest(w, spy, rf, cost_bps=10)
    assert np.isclose(r[0], 0.02) and np.isclose(r[1], 0.5 * -0.04 + 0.5 * 0.0001 - 0.001 * 0.5)


def test_qlike_and_dm():
    assert np.isclose(S.qlike(np.array([2.0]), np.array([1.0]))[0], 2 - math.log(2) - 1)
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 3000)
    z, p = S.diebold_mariano(a + 0.2, a)
    assert z > 10
    z, p = S.diebold_mariano(rng.normal(0, 1, 3000), rng.normal(0, 1, 3000))
    assert p > 0.001


def test_sharpe_test_is_antisymmetric_and_detects_a_gap():
    rng = np.random.default_rng(2)
    x, y = rng.normal(0.0005, 0.01, 5000), rng.normal(0.0, 0.01, 5000)
    assert np.isclose(S.sharpe_test(x, y)[0], -S.sharpe_test(y, x)[0])
    assert S.sharpe_test(x + 0.002, x)[1] < 0.01


def test_excel_matches_python():
    import excel as X
    w = X.window()
    (om, al, be), ll = X.garch_params(w)
    wb = load_workbook(ROOT / "excel" / "90_Esqueleto_GARCH_VolTarget.xlsx", data_only=True)
    g = wb["GARCH"]
    assert abs(g["B12"].value - ll) < 1e-6
    s = G.filter_var(w["r_pct"].values, om, al, be)
    assert max(abs(g[f"F{6 + i}"].value - s[i]) for i in range(len(s))) < 1e-10
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(w[X.RIDGE].values)
    b = Ridge(alpha=X.LAMBDA, fit_intercept=False).fit(Z, w["y"].values - w["y"].mean()).coef_
    assert np.allclose([wb["Ridge"][f"J{19 + i}"].value for i in range(4)], b, atol=1e-9)
    s_next = om + al * w["r_pct"].values ** 2 + be * s
    wts = np.minimum(1.5, (0.15 / math.sqrt(252)) / (np.sqrt(s_next) / 100))
    ret = S.backtest(wts, w["spy_ret"].values, w["rf_daily"].values, 2.0)
    assert abs(wb["VolTarget"]["M12"].value - S.perf(ret, w["rf_daily"].values[1:])["max_dd"]) < 1e-9


def test_readme_numbers_match_metrics():
    t = (ROOT / "README.md").read_text()
    f, p, dm, st = MET["forecast"], MET["perf"], MET["dm_vs_lasso"], MET["stress"]
    ww = MET["worst_weeks"]
    for x in (f"{f['lasso']['qlike']:.3f}", f"{f['ridge']['qlike']:.3f}", f"{f['garch']['qlike']:.3f}", f"{f['har']['qlike']:.3f}", f"{f['naive']['qlike']:.3f}",
              f"{f['lasso']['mz_r2']:.2f}", f"{f['garch']['mz_r2']:.2f}", f"{dm['garch']['z']:.1f}", f"{dm['ridge']['p']:.2f}",
              f"{p['bh']['sharpe']:.2f}", f"{p['garch']['sharpe']:.2f}", f"{p['lasso']['sharpe']:.2f}", f"{p['bh']['max_dd']:.1%}", f"{p['garch']['max_dd']:.1%}", f"{p['lasso']['max_dd']:.1%}",
              f"{p['bh']['worst_day']:.1%}", f"{p['garch']['worst_day']:.1%}", f"{p['bh']['vol']:.1%}", f"{p['garch']['vol']:.1%}", f"{p['bh']['cagr']:.1%}", f"{p['garch']['cagr']:.1%}",
              f"{st['COVID crash']['bh']:.1%}", f"{st['COVID crash']['lasso']:.1%}", f"{st['2022 bear market']['lasso']:.1%}", f"{np.mean([r['bh'] for r in ww]):.1%}",
              f"{np.mean([r['lasso'] for r in ww]):.1%}", f"{MET['exposure_before_worst']['lasso']:.2f}", f"{MET['sharpe_vs_bh']['garch']['p']:.2f}",
              f"{MET['garch_last']['persistence']:.3f}", f"{MET['garch_last']['half_life']:.0f}"):
        assert x in t, x
