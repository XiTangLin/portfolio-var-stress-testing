# Multi-Asset Portfolio Value-at-Risk (VaR) & Crisis Stress Testing

**Core Question:** *How accurately do standard Value-at-Risk models forecast multi-asset tail losses out-of-sample, and how fast do they adapt when historical crises break normal diversification?*

Python market-risk framework and FastAPI service benchmarking **Historical Simulation**, **Static Parametric (Normal)**, **GARCH(1,1)-t**, and **Monte Carlo Simulation** across two multi-asset ETF portfolios—**Growth (70/30)** and **Conservative (25/75)**—from **April 2007 to 2026**.

> **Governance Documentation:** Full SR 11-7–aligned mathematical specifications, data lineage, 95%/99% backtest tables, 24-row crisis stress results, limitations register, API contract, and control-to-test traceability live in **[`docs/MODEL_DOCUMENTATION.md`](docs/MODEL_DOCUMENTATION.md)**.

> **Sign & Status Convention:** Losses are reported as positive values (`0.025` = 2.5% loss); a breach occurs when realized loss exceeds forecasted VaR. Status is **`PASS`** when Christoffersen Conditional Coverage **`p > 0.05`**, and **`FAIL`** otherwise.

---

### 5-Year Out-of-Sample Backtest Snapshot (1,260 trading days, 99% 1-Day VaR)
*Expected breaches: **12.6** (1.00% of 1,260 days). Rolling backtests use a 250-day window (`2,000` MC paths/day vs. `10,000` in `/predict`). Full 95% and 99% metrics live in `reports/backtest_summary.csv` and are served at `GET /backtest`.*

| Portfolio | Model | Breaches (Rate) | Kupiec *p* | Indep *p* | CondCov *p* | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Growth (70/30) | Historical | 24 (1.90%) | 0.004 | 0.478 | 0.013 | **FAIL** |
| Growth (70/30) | Parametric | 29 (2.30%) | 0.000 | 0.174 | 0.000 | **FAIL** |
| Growth (70/30) | GARCH(1,1)-t | **20 (1.59%)** | **0.054** | **0.323** | **0.095** | **PASS** |
| Growth (70/30) | Monte Carlo | 30 (2.38%) | 0.000 | 0.197 | 0.000 | **FAIL** |
| Conservative (25/75) | Historical | 20 (1.59%) | 0.054 | 0.038 | 0.018 | **FAIL** |
| Conservative (25/75) | Parametric | 26 (2.06%) | 0.001 | 0.113 | 0.001 | **FAIL** |
| Conservative (25/75) | GARCH(1,1)-t | **19 (1.51%)** | **0.092** | **0.031** | **0.023** | **FAIL** |
| Conservative (25/75) | Monte Carlo | 29 (2.30%) | 0.000 | 0.029 | 0.000 | **FAIL** |

**Key Takeaway:** On **Growth (70/30)**, equal-weighted 250-day models lag volatility spikes and fail 99% coverage, leaving **GARCH(1,1)-t as the sole passing model** (`CondCov p = 0.095`). On **Conservative (25/75)**, **every model fails 99% Conditional Coverage**—even when GARCH and Historical achieve acceptable total breach counts (`Kupiec p >= 0.05`), they fail independence (`Indep p < 0.05`) due to **clustered rate and credit selloffs**.

---

## Key Findings

1. **Dynamic Adaptation vs. Pre-Crisis Compression Trade-Off:**
   - **GARCH(1,1)-t** delivered the lowest breach count in **all 6** historical crisis-portfolio tests—cutting 2022 Rate Shock breaches roughly in half (`6–7/198` vs. `11–15/198` for Parametric and Monte Carlo) and holding 2020 COVID Growth breaches to `2/24` vs. `9/24`.
   - The trade-off is aggressive tightening during calm regimes: entering the 2020 COVID crash, GARCH compressed Conservative 99% VaR to `0.26%` (1-day) and `0.40%` (10-day), resulting in **`17.23×`** (1-day) and **`37.24×`** (10-day) shock multiples before immediately spiking to `7.15%` peak 1-day VaR.
2. **Backward-Looking Models Require a Stress Overlay:**
   - Across the **2008 GFC**, **2020 COVID Crash**, and **2022 Inflation & Rate Shock**, realized worst 1-day and 10-day losses reached **`2.23×` to `37.24×`** pre-crisis 99% VaR overall (`2.23×` to `10.69×` for Parametric and Monte Carlo).
3. **Joint Backtest Coverage Can Mask Unconditional Drift (95% VaR):**
   - At 95% confidence, `Growth GARCH` (`80` breaches, `Kupiec p = 0.035`) and `Conservative Parametric` (`81` breaches, `Kupiec p = 0.026`) pass `CondCov p > 0.05` solely because strong independence offsets a marginal frequency failure—underscoring why governance monitoring tracks Kupiec and Christoffersen separately.

![Growth 99% Rolling Backtest](reports/figures/backtest_growth_99.png)
![2008 GFC VaR Adaptation](reports/figures/stress_var_2008_growth.png)

---

## Data & Portfolio Construction

- **Universe (`src/constants.py`):** Daily dividend-adjusted closes (`yfinance`, `2007-04-11` to present) across `SPY`, `IWM`, `LQD`, `HYG`, `IEF`, and `GLD` using simple daily returns ($R_{p,t} = \sum w_i R_{i,t}$).
- **Growth (70/30):** `40% SPY`, `20% IWM`, `10% HYG` (70% equity + high-yield risk sleeve) | `10% LQD`, `10% IEF`, `10% GLD` (30% IG bonds, Treasuries, gold).
- **Conservative (25/75):** `15% SPY`, `10% IWM` (25% equities) | `25% LQD`, `5% HYG`, `30% IEF`, `15% GLD` (75% fixed income & gold).

---

## Repository Structure & Quickstart

```text
portfolio-var-stress-testing/
├── api/
│   └── main.py                   # FastAPI service (/health, /predict, /backtest)
├── docs/
│   └── MODEL_DOCUMENTATION.md    # SR 11-7 governance documentation, math specs & risk register
├── src/
│   ├── constants.py              # ETF tickers, portfolio weights, and crisis windows
│   ├── data_loader.py            # yfinance download, caching, and return calculation
│   ├── inspect_data.py           # Exploratory price and return checks
│   ├── var_models.py             # Historical, Parametric, GARCH(1,1)-t, and Monte Carlo VaR/ES
│   ├── run_var.py                # Point-in-time 1d & 10d VaR comparison script
│   ├── backtesting.py            # Walk-forward rolling backtest + Kupiec & Christoffersen tests
│   ├── run_rolling_backtest.py   # 5-year out-of-sample backtest and chart runner
│   ├── stress_testing.py         # Pre-crisis VaR multiple and in-crisis breach evaluator
│   └── run_stress_test.py        # Historical crisis stress-test runner and charts
├── tests/
│   └── test_var_api.py           # 16 pytest cases (data hygiene, math invariants, parity, API)
├── reports/
│   ├── figures/                  # Backtest and crisis adaptation PNGs
│   ├── backtest_summary.csv      # 95% and 99% out-of-sample backtest metrics
│   └── stress_var_summary.csv    # 99% historical crisis stress-test metrics
├── requirements.txt
└── README.md