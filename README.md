# Multi-Asset Portfolio Value-at-Risk (VaR) & Crisis Stress Testing

**Core Question:** *How accurately do standard Value-at-Risk models forecast multi-asset tail losses out-of-sample, and how fast do they adapt when historical crises break normal diversification?*

Python framework and FastAPI service that evaluate **Historical Simulation**, **Static Parametric (Normal)**, **GARCH(1,1)-t**, and **Monte Carlo Simulation** across two multi-asset ETF portfolios—**Growth (70/30)** and **Conservative (25/75)**—from **2007 to 2026**.

> **Sign & Status Convention:** Losses are reported as positive values (e.g., `0.025` = 2.5% loss); a breach occurs when realized loss exceeds forecasted VaR. Status is **`PASS`** when Christoffersen Conditional Coverage **`p ≥ 0.05`**, and **`FAIL`** otherwise.

### 5-Year Out-of-Sample Backtest Snapshot (1,260 trading days, 99% VaR)
*Expected breaches: **12.6** (1.00% of 1,260 days). Full 95% and 99% metrics live in `reports/backtest_summary.csv` and are served at `GET /backtest`.*

| Portfolio | Model | Breaches (Rate) | Kupiec *p* | Indep *p* | CondCov *p* | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Growth (70/30) | Historical | 24 (1.90%) | 0.004 | 0.478 | 0.013 | **FAIL** |
| Growth (70/30) | Parametric | 29 (2.30%) | 0.000 | 0.174 | 0.000 | **FAIL** |
| Growth (70/30) | GARCH(1,1)-t | **20 (1.59%)** | **0.054** | **0.323** | **0.095** | **PASS** |
| Growth (70/30) | Monte Carlo | 30 (2.38%) | 0.000 | 0.197 | 0.000 | **FAIL** |
| Conservative (25/75) | Historical | 20 (1.59%) | 0.054 | 0.038 | 0.018 | **FAIL** |
| Conservative (25/75) | Parametric | 26 (2.06%) | 0.001 | 0.113 | 0.001 | **FAIL** |
| Conservative (25/75) | GARCH(1,1)-t | **19 (1.51%)** | **0.092** | 0.031 | 0.023 | **FAIL** |
| Conservative (25/75) | Monte Carlo | 29 (2.30%) | 0.000 | 0.029 | 0.000 | **FAIL** |

**Key Takeaway:** On **Growth (70/30)**, equal-weighted 250-day models lag volatility shifts and fail 99% VaR coverage, leaving **GARCH(1,1)-t as the only passing model** (`CondCov p = 0.095`). On **Conservative (25/75)**, **every model fails**—even though GARCH and Historical have acceptable total breach counts (`Kupiec p ≥ 0.05`), they fail independence (`Indep p < 0.05`) due to **clustered bond and credit breaches**.

---

## Key Findings

1. **Dynamic vs. Rolling-Window Volatility Trade-off:**
   * **Equal-weighted 250-day models** (`Historical`, `Parametric`, `Monte Carlo`) weight past shocks equally ($1/250$). This keeps a steady buffer during calm periods, but reacts too slowly when volatility clusters.
   * **GARCH(1,1)-t** downweights older calm days quickly. It produces tighter VaR estimates on Day 1 of an unexpected shock, but scales up immediately once turbulence begins—**cutting 2022 crisis breaches roughly in half** (`6–7` breaches vs. `11–15` for Parametric and Monte Carlo).
2. **Pre-Crisis Models Miss Sudden Shocks:**
   * Across all four price-based models, actual worst-day and 10-day losses during the **2008 Financial Crisis**, **2020 COVID Crash**, and **2022 Rate Shock** reached **2.3× to 10.7×** pre-crisis 99% VaR forecasts. Backward-looking VaR must be paired with historical stress testing.
3. **Portfolio Risk Drivers Shift by Crisis Type:**
   * **Growth (70/30)** tail risk comes primarily from equities (`SPY`, `IWM`).
   * **Conservative (25/75)** is cushioned by Treasuries (`IEF`) during deflationary crashes (`2008`, `2020`), but takes heavy losses from rate and credit spread selloffs during inflationary rate-hike cycles (`2022`).

---

## Data & Portfolio Construction

* **Source & Date Range:** Daily dividend-adjusted closing prices pulled via `yfinance` from **April 2007 to 2026** (starting at `HYG`'s inception to cover three distinct market crises).
* **Return Calculation:** Simple daily returns ($R_t = P_t / P_{t-1} - 1$) so asset returns sum linearly across the portfolio ($R_{p,t} = \sum w_i R_{i,t}$).
* **ETFs Used:**
  * **Equities:** `SPY` (US Large-Cap), `IWM` (US Small-Cap)
  * **Corporate Credit:** `LQD` (Investment-Grade), `HYG` (High-Yield)
  * **Rates & Gold:** `IEF` (7–10 Year US Treasuries), `GLD` (Gold)
* **Reference Portfolios (`src/constants.py`):**
  * **Growth (70/30):** `40% SPY`, `20% IWM`, `10% LQD`, `10% HYG`, `10% IEF`, `10% GLD`
  * **Conservative (25/75):** `15% SPY`, `10% IWM`, `25% LQD`, `5% HYG`, `30% IEF`, `15% GLD`

---

## Methodology & Design Decisions

### 1. Why 1-Day & 10-Day Horizons?
VaR is estimated over **1-day** and **10-day** horizons (the Basel regulatory standard) rather than multi-year horizons because it measures **short-term liquidity and solvency risk**—estimating potential losses before margin calls or over a two-week window needed to hedge or exit positions.

### 2. Four VaR Estimators (`src/var_models.py`)
| Model | How It Works | Strength | Limitation |
| :--- | :--- | :--- | :--- |
| **Historical Simulation** | Non-parametric empirical quantile over the trailing 250 days | Captures empirical skewness and fat tails without assuming a distribution | Suffers from a 250-day "ghost effect" when large shocks enter or drop out of the window |
| **Static Parametric** | Variance-covariance normal quantile ($\mu - z_\alpha \sigma$) | Fast, closed-form baseline | Underestimates fat tails and ignores volatility clustering |
| **GARCH(1,1)-t** | Conditional variance ($\sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2$) with Student-*t* innovations | Adapts quickly to volatility spikes and models heavy tails | Tightens quickly during long calm periods, increasing Day-1 shock multiples |
| **Monte Carlo** | 10,000 correlated multivariate GBM draws from trailing $\mu, \Sigma$ (seeded for reproducibility) | Can be extended to non-linear instruments (e.g., options) | Produces nearly identical results to Parametric VaR under multivariate normality |

### 3. Walk-Forward Rolling Backtest (`src/backtesting.py`)
* **Setup:** 250-day rolling estimation window evaluated out-of-sample over **1,260 trading days (~5 years)** using daily constant-weight returns so weight drift does not distort model accuracy.
* **Statistical Tests:**
  * **Kupiec POF Test:** Tests unconditional coverage (whether realized breach frequency matches the expected 1% or 5% tail rate: **63.0** expected breaches at 95% confidence and **12.6** expected breaches at 99% confidence over 1,260 trading days).
  * **Christoffersen Independence & Conditional Coverage Tests:** Tests whether VaR breaches occur independently over time rather than clustering during volatile weeks.

![Growth 99% Rolling Backtest](reports/figures/backtest_growth_99.png)

### 4. Historical Crisis Stress Testing (`src/stress_testing.py`)
Evaluates model behavior across three historical crisis windows (**2008 GFC**, **2020 COVID Crash**, and **2022 Inflation & Rate Shock**) along two dimensions:
* **Pre-Crisis VaR Multiples:** Compares 1-day and 10-day 99% VaR estimated on the eve of the crisis against realized worst 1-day and 10-day crisis losses.
* **In-Crisis Adaptation:** Tracks rolling 99% VaR breaches and peak crisis VaR inside each shock window (expected 99% VaR breaches: **1.30** over 130 trading days for 2008 GFC, **0.24** over 24 trading days for 2020 COVID Crash, and **1.98** over 198 trading days for 2022 Inflation & Rate Shock).

![2008 GFC VaR Adaptation](reports/figures/stress_var_2008_growth.png)

---

## Limitations & Next Steps

* **Blindness to Sudden Regime Shifts:** All four models rely solely on past ETF prices, leaving them unprepared on Day 1 of a sudden shock after a calm market. Adding forward-looking implied volatility (`VIX`, `MOVE`) or credit spreads (`HY OAS`) via **GARCH-X** or regime-switching models would give earlier warning.
* **No Trading Costs:** Daily constant-weight returns ignore bid-ask spreads, slippage, and taxes incurred when rebalancing during volatile markets.

---

## Repository Structure & Quickstart

```text
portfolio-var-stress-testing/
├── api/
│   └── main.py                   # FastAPI wrapper (/health, /predict, /backtest)
├── src/
│   ├── constants.py              # ETF tickers, portfolio weights, and crisis date windows
│   ├── data_loader.py            # yfinance download, caching, and return calculation
│   ├── inspect_data.py           # Exploratory price and return checks
│   ├── var_models.py             # Historical, Parametric, GARCH(1,1)-t, and Monte Carlo VaR
│   ├── run_var.py                # Point-in-time 1d & 10d VaR comparison script
│   ├── backtesting.py            # Rolling backtest engine + Kupiec & Christoffersen tests
│   ├── run_rolling_backtest.py   # 5-year out-of-sample backtest and plot script
│   ├── stress_testing.py         # Pre-crisis VaR multiple and in-crisis breach evaluator
│   └── run_stress_test.py        # Historical crisis stress-test script and charts
├── tests/
│   └── test_var_api.py           # 16 pytest checks (data hygiene, math invariants, parity, API)
├── reports/
│   ├── figures/                  # Generated backtest, stress-test, and distribution plots
│   ├── backtest_summary.csv      # Exported rolling backtest metrics
│   └── stress_var_summary.csv    # Exported crisis stress-test metrics
├── requirements.txt
└── README.md