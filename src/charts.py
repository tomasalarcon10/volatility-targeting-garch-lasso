"""Charts for volatility forecasting and targeting: outputs/charts/*.png and *.html."""
import json
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go

sys.path.insert(0, str(Path(__file__).resolve().parent))
import strategy as S  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "charts"
INK, MUTED, GRID = "#1F2430", "#5B6475", "#E3E7EE"
TEAL, ORANGE, RED, LIGHT = "#00798C", "#D9822B", "#B3412E", "#7FB8C2"


def style(fig, title, subtitle=None, h=500, w=1000):
    t = f"<b>{title}</b>" + (f"<br><span style='font-size:13px;color:{MUTED}'>{subtitle}</span>" if subtitle else "")
    fig.update_layout(title=dict(text=t, x=0.01, xanchor="left", y=0.96), font=dict(family="Calibri, Carlito, Arial", size=14, color=INK),
                      paper_bgcolor="white", plot_bgcolor="white", height=h, width=w, margin=dict(l=70, r=30, t=100, b=60))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor="#9AA3B2", linecolor=GRID)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor="#9AA3B2", linecolor=GRID)
    return fig


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.write_html(OUT / f"{name}.html", include_plotlyjs="cdn")
    fig.write_image(OUT / f"{name}.png", scale=2)


import math  # noqa: E402

from plotly.subplots import make_subplots  # noqa: E402
from scipy import stats  # noqa: E402


import pandas as pd  # noqa: E402

m = json.loads((ROOT / "outputs" / "metrics.json").read_text())
fc = pd.read_csv(ROOT / "outputs" / "forecasts.csv", index_col=0, parse_dates=True)
eq = pd.read_csv(ROOT / "outputs" / "equity.csv", index_col=0, parse_dates=True)
N = m["names"]


def forecast_chart():
    d = fc.dropna(subset=["rv_fwd_daily"])
    ann = lambda v: np.sqrt(v * 252)  # noqa: E731
    fig = go.Figure()
    fig.add_scatter(x=d.index, y=ann(d["rv_fwd_daily"]), name="Realized next 5 days", line=dict(color="#C9CED8", width=1))
    fig.add_scatter(x=d.index, y=ann(d["garch"]), name="GARCH(1,1)-t forecast", line=dict(color=ORANGE, width=1.5))
    fig.add_scatter(x=d.index, y=ann(d["lasso"]), name="Lasso forecast", line=dict(color=TEAL, width=1.5))
    f = m["forecast"]
    style(fig, "Forecasting next week's volatility: Lasso with the VIX beats GARCH",
          f"Annualized volatility, out of sample 2015-2026 (log scale). Mincer-Zarnowitz R²: Lasso {f['lasso']['mz_r2']:.2f}, GARCH {f['garch']['mz_r2']:.2f}", 500, 1000)
    fig.update_layout(yaxis=dict(type="log", title="Volatility", tickvals=[0.02, 0.05, 0.1, 0.2, 0.5, 1, 2], ticktext=["2%", "5%", "10%", "20%", "50%", "100%", "200%"]), legend=dict(orientation="h", y=1.08, x=0))
    save(fig, "forecasts_vs_realized")


def qlike_chart():
    f, dm = m["forecast"], m["dm_vs_lasso"]
    ks = sorted(f, key=lambda k: f[k]["qlike"])
    fig = go.Figure(go.Bar(x=[N[k] for k in ks], y=[f[k]["qlike"] for k in ks], marker_color=[TEAL if k == "lasso" else LIGHT for k in ks],
                           text=[f"{f[k]['qlike']:.3f}" + ("" if k == "lasso" else f"<br>DM p = {dm[k]['p']:.2g}") for k in ks], textposition="outside"))
    style(fig, "Regularized regression wins the forecasting contest",
          "Average QLIKE loss of the 5-day variance forecast, 2015-2026 (lower is better); Diebold-Mariano test vs Lasso with Newey-West errors", 460, 1000)
    fig.update_layout(yaxis=dict(title="QLIKE", range=[0, max(f[k]["qlike"] for k in f) * 1.3]))
    save(fig, "forecast_loss")


def lasso_coefs():
    rows = [c for c in m["coefs"] if c["model"] == "lasso"]
    feats = m["features"]
    z = [[r["coef"][k] for r in rows] for k in feats]
    fig = go.Figure(go.Heatmap(z=z, x=[str(r["year"]) for r in rows], y=[m["labels"][k] for k in feats], zmid=0, colorscale=[[0, RED], [0.5, "#F5F6F8"], [1, TEAL]],
                               text=[[("0" if v == 0 else f"{v:.2f}") for v in row] for row in z], texttemplate="%{text}", colorbar=dict(title="coef")))
    style(fig, "Lasso keeps the VIX and drops most of the rest",
          "Standardized Lasso coefficients refit every January (penalty chosen by time-series cross-validation); 0 = dropped by the penalty", 480, 1000)
    fig.update_layout(yaxis=dict(autorange="reversed"), margin=dict(l=200))
    save(fig, "lasso_coefficients")


def drawdowns():
    fig = go.Figure()
    for k, col, w in (("bh", LIGHT, 1.4), ("lasso", TEAL, 1.8), ("garch", ORANGE, 1.8)):
        e = eq[k]
        fig.add_scatter(x=e.index, y=e / e.cummax() - 1, name=f"{N[k]} (max {m['perf'][k]['max_dd']:.1%})", line=dict(color=col, width=w), fill="tozeroy" if k == "bh" else None,
                        fillcolor="rgba(127,184,194,0.25)")
    style(fig, "Volatility targeting halves the worst drawdown", f"Drawdown from the previous peak; target {m['target']:.0%} annual volatility, cap {m['cap']}×, {m['cost_bps']:.0f} bps per unit traded", 460, 1000)
    fig.update_layout(yaxis=dict(tickformat=".0%", title="Drawdown"), legend=dict(orientation="h", y=1.08, x=0))
    save(fig, "drawdowns")


def stress_chart():
    st = m["stress"]
    names = list(st)
    fig = go.Figure()
    for k, col in (("bh", LIGHT), ("garch", ORANGE), ("lasso", TEAL)):
        fig.add_bar(x=names, y=[st[n][k] for n in names], name=N[k], marker_color=col, text=[f"{st[n][k]:.0%}" for n in names], textposition="outside")
    style(fig, "Stress episodes: big help in fast crashes, little in slow ones",
          "Return over each episode (peak to trough of the S&P 500)", 480, 1000)
    fig.update_layout(barmode="group", yaxis=dict(tickformat=".0%", title="Return over the episode"), legend=dict(orientation="h", y=1.08, x=0))
    save(fig, "stress_episodes")


def yearly():
    yv = m["yearly_vol"]
    yrs = list(yv)
    fig = go.Figure()
    fig.add_bar(x=yrs, y=[yv[y]["bh"] for y in yrs], name=N["bh"], marker_color=LIGHT)
    fig.add_bar(x=yrs, y=[yv[y]["lasso"] for y in yrs], name="Volatility target (Lasso)", marker_color=TEAL)
    fig.add_hline(y=m["target"], line=dict(color=RED, dash="dash"), annotation_text=f"target {m['target']:.0%}", annotation_position="top left")
    style(fig, "The risk you take becomes predictable", "Realized annual volatility by calendar year", 440, 1000)
    fig.update_layout(barmode="group", yaxis=dict(tickformat=".0%", title="Realized volatility"), legend=dict(orientation="h", y=1.08, x=0))
    save(fig, "yearly_volatility")


def worst_weeks():
    w = m["worst_weeks"]
    x = [r["end"] for r in w]
    fig = go.Figure()
    fig.add_bar(x=x, y=[r["bh"] for r in w], name=N["bh"], marker_color=LIGHT)
    fig.add_bar(x=x, y=[r["lasso"] for r in w], name="Volatility target (Lasso)", marker_color=TEAL)
    fig.add_bar(x=x, y=[r["garch"] for r in w], name="Volatility target (GARCH)", marker_color=ORANGE)
    pre = m["exposure_before_worst"]
    style(fig, "In the ten worst weeks the strategy lost about 40% less",
          f"5-day return ending on each date. Average weight a week before: Lasso {pre['lasso']:.2f}, GARCH {pre['garch']:.2f}: most of the protection comes from cutting during the fall, not before it", 480, 1000)
    fig.update_layout(barmode="group", xaxis=dict(type="category", title="Week ending"), yaxis=dict(tickformat=".0%"), legend=dict(orientation="h", y=1.08, x=0))
    save(fig, "worst_weeks")


def surface():
    targets = np.round(np.arange(0.08, 0.2501, 0.02), 2)
    caps = np.round(np.arange(0.75, 2.501, 0.25), 2)
    spy, rf = fc["spy_ret"].values, fc["rf_daily"].values
    Z = [[S.perf(S.backtest(S.weights(fc["garch"].values, t, c), spy, rf, m["cost_bps"]), rf[1:])["sharpe"] for t in targets] for c in caps]
    fig = go.Figure(go.Surface(x=targets, y=caps, z=np.array(Z), colorscale=[[0, LIGHT], [1, TEAL]], colorbar=dict(title="Sharpe")))
    style(fig, "The Sharpe ratio barely depends on the settings", f"Sharpe of GARCH-based volatility targeting by target volatility and leverage cap (buy and hold: {m['perf']['bh']['sharpe']:.2f})", 680, 1000)
    fig.update_layout(scene=dict(xaxis=dict(title="Target volatility", tickformat=".0%"), yaxis=dict(title="Leverage cap"), zaxis=dict(title="Sharpe"), camera=dict(eye=dict(x=1.6, y=-1.6, z=0.9))),
                      margin=dict(l=10, r=10, t=100, b=10))
    save(fig, "sharpe_surface_3d")


if __name__ == "__main__":
    for fn in (forecast_chart, qlike_chart, lasso_coefs, drawdowns, stress_chart, yearly, worst_weeks, surface):
        fn()
