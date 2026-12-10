# Multi-Asset Portfolio Value-at-Risk (VaR) & Crisis Stress Testing

**Core Question:** *How accurately do standard Value-at-Risk models forecast multi-asset tail losses out-of-sample, and how fast do they adapt when historical crises break normal diversification?*

An end-to-end quantitative market risk framework evaluating **Historical Simulation**, **Static Parametric (Normal)**, **GARCH(1,1)-t**, and **Monte Carlo Simulation** across two multi-asset ETF portfolios—**Growth (70/30)** and **Conservative (25/75)**—from **2007 to 2026**.

---

## Executive Findings

1. **Dynamic vs. Rolling-Window Volatility Trade-off:**
   * **Equal-weighted 250-day models** (`Historical`, `Parametric`, `Monte Carlo`) retain past spikes with equal weight ($1/250$), maintaining a persistent baseline buffer during calm markets but reacting too slowly when volatility clusters.
   * **GARCH(1,1)-t** forgets tranquil regimes quickly—producing tighter pre-crisis VaR estimates on Day 1 of an unexpected shock—but scales up immediately once turbulence begins, **cutting 2022 crisis breaches roughly in half** (`6–7` breaches vs. `11–15` for Parametric/Monte Carlo).
2. **Pre-Crisis Blindness Requires Stress Testing:**
   * Across all four price-based models, realized worst-day and 10-day losses during the **2008 GFC**, **2020 COVID Crash**, and **2022 Inflation & Rate Shock** reached **2.3× to 10.7×** pre-crisis 99% VaR forecasts—demonstrating why backward-looking VaR must be paired with historical stress testing.
3. **Portfolio Risk Driver Asymmetry:**
   * **Growth (70/30)** tail risk is dominated by equity beta (`SPY`, `IWM`), whereas **Conservative (25/75)** is cushioned by Treasuries (`IEF`) during deflationary crashes (`2008`, `2020`) but exposed to duration and credit spread selloffs during inflationary rate-hike regimes (`2022`).

---

## Data & Portfolio Construction

* **Source & Horizon:** Daily dividend-adjusted closing prices pulled via `yfinance` from **April 2007 to 2026** (aligned to `HYG`'s inception, capturing three distinct macro crises).
* **Return Convention:** Simple daily returns ($R_t = P_t / P_{t-1} - 1$) so cross-asset returns aggregate linearly ($R_{p,t} = \sum w_i R_{i,t}$).
* **Asset Universe (6 Liquid ETFs):**
  * **Equities:** `SPY` (US Large-Cap), `IWM` (US Small-Cap)
  * **Corporate Credit:** `LQD` (Investment-Grade), `HYG` (High-Yield)
  * **Rates & Real Assets:** `IEF` (7–10 Year US Treasuries), `GLD` (Gold)
* **Testbed Portfolios:**
  * **Growth (70/30):** `45% SPY`, `25% IWM`, `10% LQD`, `10% HYG`, `5% IEF`, `5% GLD`
  * **Conservative (25/75):** `15% SPY`, `10% IWM`, `25% LQD`, `10% HYG`, `30% IEF`, `10% GLD`

---

## Methodology & Design Decisions

### 1. Why 1-Day & 10-Day Horizons?
VaR is modeled over **1-day** and **10-day** horizons (the Basel regulatory standard) rather than multi-year horizons because it measures **short-term liquidity and solvency risk**—estimating potential losses before margin calls or over a two-week window required to hedge or unwind positions.

### 2. Four VaR Estimators (`src/var_models.py`)
| Model | Mechanism | Key Strength | Key Limitation |
| :--- | :--- | :--- | :--- |
| **Historical Simulation** | Non-parametric empirical quantile over trailing 250 days | Captures empirical skewness and fat tails without distributional assumptions | Suffers from the 250-day "ghost effect" after large shocks enter/exit the window |
| **Static Parametric** | Variance-covariance normal quantile ($\mu - z_\alpha \sigma$) | Fast, closed-form analytical baseline | Underestimates fat tails and ignores volatility clustering |
| **GARCH(1,1)-t** | Conditional variance ($\sigma_t^2 = \omega + \alpha r_{t-1}^2 + \beta \sigma_{t-1}^2$) with Student-*t* innovations | Adapts rapidly to volatility spikes and models heavy tails | Tightens quickly in prolonged calm periods, increasing Day-1 shock multiples |
| **Monte Carlo** | 10,000 correlated multivariate normal draws from trailing $\mu, \Sigma$ | Flexible framework extensible to non-linear instruments | Converges to Parametric VaR under multivariate normality |

### 3. Walk-Forward Rolling Backtest (`src/backtesting.py`)
* **Setup:** 250-day rolling estimation window evaluated out-of-sample over **1,260 trading days (~5 years)** using daily constant-weight returns to isolate model calibration from portfolio weight drift.
* **Statistical Tests:**
  * **Kupiec POF Test:** Tests unconditional coverage (whether realized breach frequency matches the expected 1% or 5% tail rate).
  * **Christoffersen Independence & Conditional Coverage Tests:** Tests whether VaR breaches occur independently over time rather than clustering during volatile weeks.

![Growth 99% Rolling Backtest](reports/figures/backtest_growth_99.png)

### 4. Historical Crisis Stress Testing (`src/stress_testing.py`)
Evaluates model behavior across three historical crisis windows (**2008 GFC**, **2020 COVID Crash**, and **2022 Inflation & Rate Shock**) along two dimensions:
* **Pre-Crisis VaR Multiples:** Compares 1-day and 10-day 99% VaR estimated on the eve of the crisis against realized worst 1-day and 10-day crisis losses.
* **In-Crisis Adaptation:** Tracks rolling 99% VaR breaches and peak crisis VaR inside each shock window.

![2008 GFC VaR Adaptation](reports/figures/stress_var_2008_growth.png)

---

## Limitations & Future Improvements

* **Backward-Looking Price-Only Blindness:** All four models rely solely on realized historical ETF returns, leaving them blind on Day 1 of sudden regime shifts after tranquil periods. Incorporating forward-looking implied volatility (`VIX`, `MOVE`) or credit spreads (`HY OAS`) via **GARCH-X** or regime-switching models would improve early warning.
* **Tail Severity Beyond VaR:** VaR measures the threshold of loss at a given confidence level, not the average magnitude of losses once breached. Extending the backtest to **Expected Shortfall (CVaR)** aligns with Basel III / FRTB standards.
* **Frictionless Rebalancing Assumption:** Daily constant-weight returns abstract away bid-ask spreads, slippage, and tax drag incurred during crisis volatility.

---

## Repository Structure & Quickstart

```text
portfolio-var-stress-testing/
├── src/
│   ├── constants.py              # ETF tickers, portfolio weights, and crisis date windows
│   ├── data_loader.py            # yfinance ingestion, caching, and return calculation
│   ├── inspect_data.py           # Exploratory price/return diagnostics
│   ├── var_models.py             # Historical, Parametric, GARCH(1,1)-t, and Monte Carlo VaR
│   ├── run_var.py                # Point-in-time 1d & 10d VaR comparison runner
│   ├── backtesting.py            # Rolling backtest engine + Kupiec & Christoffersen tests
│   ├── run_rolling_backtest.py   # 5-year out-of-sample backtest & visualization runner
│   ├── stress_testing.py         # Pre-crisis VaR multiple & in-crisis breach evaluator
│   └── run_stress_test.py        # Historical crisis stress-test runner & charts
├── reports/
│   ├── figures/                  # Generated backtest, stress-test, and distribution plots
│   └── stress_var_summary.csv    # Exported crisis stress-test metrics
├── requirements.txt
└── README.md