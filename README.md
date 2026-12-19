# Volatility Forecasting and Volatility Targeting on the S&P 500: GARCH vs Ridge and Lasso

**Can you anticipate volatility spikes well enough to shrink a position before a sharp fall?** This project forecasts the S&P 500's average daily variance over the next five trading days, out of sample from 2015 to 2026, with five models:
- **GARCH(1,1)** with Student-t errors, refit every month;
- **HAR**, the classic regression on 1-, 5- and 22-day realized variance, by OLS;
- **Ridge** and **Lasso** on eight predictors (realized variance over 1, 5, 22 and 66 days, the VIX, the VIX term slope, a leverage term for negative returns and the 5-day return), with penalties chosen by time-series cross-validation and refit every January;
- **a naive 22-day average**.

It then sizes a position in SPY to target 15% annual volatility (weight = 15% ÷ forecast volatility, capped at 1.5, the rest in T-bills, 2 bps per unit of weight traded). It measures what that does to returns, drawdowns and stress episodes.

All numbers come from `outputs/metrics.json`.

![Drawdowns](outputs/charts/drawdowns.png)

## Answer

1. **Regularized regression forecasts volatility best.**
   - Average QLIKE loss (lower is better):

     | Model | QLIKE |
     |---|---|
     | Lasso | 0.387 |
     | Ridge | 0.390 |
     | GARCH | 0.477 |
     | HAR | 0.510 |
     | Naive 22-day | 0.640 |

   - The Diebold-Mariano test says Lasso beats GARCH (z = 5.5), HAR and the naive forecast decisively; Lasso and Ridge are indistinguishable (p = 0.11).
   - The reason is the VIX: Lasso keeps the VIX and its term slope every year and drops most realized-variance lags.
   - Mincer-Zarnowitz R² on log variance is 0.52 for Lasso against 0.41 for GARCH.
2. **A better forecast did not make a better strategy.**
   - Volatility targeting cuts the S&P's volatility from 17.7% to 14.3% (GARCH). The Sharpe ratio barely moves: 0.66 for buy and hold, 0.67 with GARCH, 0.60 with Lasso.
   - No difference is significant (Jobson-Korkmaz-Memmel test, p = 0.94 for GARCH).
   - Lower risk means lower return: 11.3% a year with GARCH against 13.0% for buy and hold.
3. **What it buys is protection from the tails.**
   - Maximum drawdown falls from -33.7% (buy and hold) to -17.9% with GARCH, or -23.9% with Lasso.
   - The worst day falls from -10.9% to -4.8%.
   - In the COVID crash the strategy returned -13.9% (Lasso) against -33.4%.
   - Over the ten worst weeks of the period it returned -5.8% on average against -9.8% for the index.
4. **It reacts more than it anticipates.**
   - A week before those ten worst weeks the average weight was still 0.92 (Lasso): most of the protection comes from cutting exposure as volatility rises during the fall.
   - That is why it helps in fast crashes (COVID, April 2025) and much less in slow ones. In the 2022 bear market Lasso returned -23.2%, close to the index, because calm months had levered it up at the start.
   - GARCH, which reacts to returns rather than to the VIX, did better there.
5. **Volatility is persistent but mean-reverting.** The last GARCH fit has α + β = 0.987: a volatility shock loses half its effect in about 55 trading days.
6. **The risk you carry becomes predictable.** Year by year, the strategy's realized volatility stays between 10% and 18% around the 15% target. Buy and hold swings from under 7% (2017) to 33% (2020).

![Forecasts](outputs/charts/forecasts_vs_realized.png)

![Forecast loss](outputs/charts/forecast_loss.png)

![Lasso coefficients](outputs/charts/lasso_coefficients.png)

![Stress episodes](outputs/charts/stress_episodes.png)

![Worst weeks](outputs/charts/worst_weeks.png)

![Yearly volatility](outputs/charts/yearly_volatility.png)

![Sharpe surface](outputs/charts/sharpe_surface_3d.png)

## Method

- **Data.** Daily S&P 500 (^GSPC) log returns for the forecasts; SPY (dividends included) and the 13-week T-bill for the strategy. VIX and VIX3M. June 2010 to December 2026, with forecasts and trading from January 2015.
- **Target.** The mean of r² over the next five days, an average daily variance. Regressions model its logarithm and convert back with the log-normal correction exp(ŷ + s²/2).
- **Walk-forward fitting.**
  - The regressions are refit every January on all earlier data (dropping the last five days, whose targets were not yet known).
  - Ridge and Lasso penalties come from 5-fold `TimeSeriesSplit` cross-validation.
  - GARCH(1,1)-t is refit every 21 trading days on an expanding window with the `arch` package. Between refits its parameters are held fixed and the variance is filtered day by day.
- **Forecast evaluation.**
  - QLIKE = RV/F - ln(RV/F) - 1.
  - MSE of log variance.
  - Mincer-Zarnowitz regressions.
  - Diebold-Mariano tests with Newey-West errors (4 lags, for the overlapping 5-day targets).
- **Strategy.**
  - The weight, decided at the close, is min(1.5, σ*/σ̂) and earns the next day's SPY return, plus T-bills on the remainder.
  - Costs are 2 bps per unit of weight traded.
  - Sharpe ratios are compared with the Jobson-Korkmaz test with Memmel's correction.
  - Stress windows run from peak to trough of the index.

## Excel workbooks (Spanish, `excel/`)

- **`90_Esqueleto_GARCH_VolTarget.xlsx`**, the worked model on the last 1,000 trading days.
  - A normal GARCH(1,1) by hand: the variance recursion, each day's log-likelihood, and the total set up for Solver (the starting values are already the optimum Python found).
  - Persistence, half-life, long-run volatility, the 5-day forecast and diagnostics of the standardized residuals.
  - OLS vs Ridge with the closed form (Z'Z + λI)⁻¹Z'y using MMULT and MINVERSE, checked against LINEST, with a λ to play with.
  - Volatility targeting with the workbook's own GARCH, against buy and hold.
  - Six exam-style exercises.
  - The workbook reproduces Python to 1e-10.
- **`90_Teoria_Volatilidad_GARCH_Ridge.xlsx`**, the theory:
  - volatility clustering, GARCH, persistence and half-life, maximum likelihood, Ridge and Lasso, time-series cross-validation, QLIKE, Diebold-Mariano and volatility targeting;
  - the exam traps, a translator and the Spanish function names.

## App

`outputs/vol_targeting.html` holds the out-of-sample forecasts of all five models. Choose the forecast, target volatility, leverage cap, cost and a rebalancing band. It recomputes the strategy's return, volatility, Sharpe, drawdown, worst day and week, tail loss and turnover against buy and hold, with the equity curve and the daily weight.

## Checks

- **`tests/test_vol.py` (pytest, 7 tests):**
  - the GARCH likelihood fit recovers the parameters of a simulated GARCH;
  - the weights respect the cap and the band;
  - a backtest by hand;
  - QLIKE and the Diebold-Mariano test;
  - the Sharpe test on identical series;
  - the recalculated Excel workbook (GARCH, Ridge and strategy) matches Python;
  - the README's numbers match `metrics.json`.
- **`tests/parity_test.js` (Node and Playwright).** The JavaScript twin (`app/voltarget.js`) reproduces three Python backtests day by day (gap 2e-15), and the page shows the same Sharpe.

## Limitations

- **Daily data only.** Realized variance comes from daily returns; intraday data would sharpen every model.
- **Simplified trading costs.** Leverage is financed at the T-bill rate, and the cost model ignores the market impact of trading into falling markets.
- **One market, one period.** The decade includes several fast crashes, which favor volatility targeting; a long, slow bear market would favor it less.

## Development process and use of AI

I chose the question, the models, the predictors, the evaluation and the strategy design, and decided what the workbooks should drill for the course's exams. I built the project with Claude (Anthropic) as a coding assistant. It helped write the forecasting pipeline, the tests, the browser twin, the workbooks, the charts and this README. I ran the data download on my own computer. Every number here is produced by the code and checked by the tests.

## Run

```bash
pip install -r requirements.txt
python src/fetch.py      # Yahoo Finance daily data
python src/run.py        # forecasts, evaluation, strategy; outputs/metrics.json and the app (about 15 seconds)
python src/excel.py      # excel/*.xlsx
python src/charts.py
pytest -q
```

## Sources

- Price data: Yahoo Finance, through the `yfinance` package: ^GSPC, SPY, ^VIX, ^VIX3M, ^IRX.
- Bollerslev, T. (1986). Generalized autoregressive conditional heteroskedasticity. *Journal of Econometrics*, 31(3), 307-327.
- Corsi, F. (2009). A simple approximate long-memory model of realized volatility. *Journal of Financial Econometrics*, 7(2), 174-196.
- Tibshirani, R. (1996). Regression shrinkage and selection via the lasso. *Journal of the Royal Statistical Society B*, 58(1), 267-288.
- Patton, A. J. (2011). Volatility forecast comparison using imperfect volatility proxies. *Journal of Econometrics*, 160(1), 246-256.
- Diebold, F. X., and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*, 13(3), 253-263.
- Moreira, A., and Muir, T. (2017). Volatility-managed portfolios. *Journal of Finance*, 72(4), 1611-1644.
- Memmel, C. (2003). Performance hypothesis testing with the Sharpe ratio. *Finance Letters*, 1, 21-23.
