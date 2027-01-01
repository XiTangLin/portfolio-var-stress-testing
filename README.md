# Multi-Asset Portfolio Value-at-Risk (VaR) & Crisis Stress Testing

**Core Question:** *How accurately do standard Value-at-Risk models forecast multi-asset tail losses out-of-sample, and how fast do they adapt when historical crises break normal diversification?*

Python (`3.14.2`) market-risk framework and FastAPI service benchmarking **Historical Simulation**, **Static Parametric (Normal)**, **GARCH(1,1)-t**, and **Correlated Multi-Step (GBM) Monte Carlo** across **Growth (70/30)** and **Conservative (25/75)** ETF portfolios (`2007-04-11` to `2026-12-10`).

> **Scope & Governance:** Educational **Tier 3 analytical benchmark** (not approved for live trading, margin sizing, or regulatory capital). Voluntary **SR 26-2**–aligned mathematical specifications, data lineage, full 95%/99% backtest tables, 24-row crisis stress results, risk register, API contract, and control-to-test traceability live in **[`docs/MODEL_DOCUMENTATION.md`](docs/MODEL_DOCUMENTATION.md)**.

> **Sign & Status Convention:** Losses are reported as positive values (`0.025` = 2.5% loss); a breach occurs when realized loss exceeds forecasted VaR. Status is **`PASS`** when Christoffersen Conditional Coverage **`p > 0.05`**, and **`FAIL`** otherwise (`Kupiec` and `Indep` p-values are monitored separately).

---

### Evaluation Windows

| Component | Window | Purpose |
| :--- | :--- | :--- |
| **Point-in-Time Baseline** (`run_var.py`) | 1,260 days (`2021-12-03`–`2026-12-10`, incl. 2022) | Through-the-cycle 1D/10D VaR & `Hist ES` |
| **Rolling Backtest** (`backtesting.py`) | 250-day trailing fit, stepped 1 day ahead (1,260 days) | Out-of-sample coverage & independence |
| **Crisis Stress Tests** (`stress_testing.py`) | 2008 GFC (130d), 2020 COVID (24d), 2022 Rate Shock (198d) | Pre-crisis shock multiples & adaptation |

---

### 5-Year Out-of-Sample Backtest Snapshot (1,260 Trading Days, 99% 1-Day VaR)
*Expected breaches: **12.6** (1.00%). Rolling Monte Carlo uses `2,000` paths/day (`seed=t`) vs. `10,000` in `/predict` (`seed=42`). Full 95% and 99% results live in `reports/backtest_summary.csv` and `GET /backtest`.*

| Portfolio | Model | Breaches (Rate) | Kupiec *p* | Indep *p* | CondCov *p* | Status |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Growth (70/30) | Historical | 24 (1.90%) | 0.004 | 0.478 | 0.013 | **FAIL** |
| Growth (70/30) | Parametric | 29 (2.30%) | < 0.001 | 0.174 | < 0.001 | **FAIL** |
| Growth (70/30) | GARCH(1,1)-t | **20 (1.59%)** | **0.054** | **0.323** | **0.095** | **PASS** |
| Growth (70/30) | Monte Carlo | 30 (2.38%) | < 0.001 | 0.197 | < 0.001 | **FAIL** |
| Conservative (25/75) | Historical | 20 (1.59%) | 0.054 | 0.038 | 0.018 | **FAIL** |
| Conservative (25/75) | Parametric | 26 (2.06%) | 0.001 | 0.113 | 0.001 | **FAIL** |
| Conservative (25/75) | GARCH(1,1)-t | **19 (1.51%)** | **0.092** | **0.031** | **0.023** | **FAIL** |
| Conservative (25/75) | Monte Carlo | 29 (2.30%) | < 0.001 | 0.029 | < 0.001 | **FAIL** |

**Key Takeaway:** On **Growth (70/30)**, equal-weighted 250-day models fail 99% coverage, leaving **GARCH(1,1)-t** as the sole—and borderline—passing model (`20` vs. `12.6` expected, `Kupiec p = 0.054`). On **Conservative (25/75)**, **all four models fail 99% Conditional Coverage**; GARCH and Historical pass breach frequency (`Kupiec p >= 0.05`) but fail independence (`Indep p < 0.05`) due to clustered rate and credit selloffs.

---

### Key Findings

* **Adaptation vs. Calm-Regime Compression:** **GARCH(1,1)-t** recorded the lowest breach count in all 6 crisis-portfolio tests (`5/130` & `3/130` in 2008; `2/24` & `4/24` in 2020; `7/198` & `6/198` in 2022). However, pre-COVID calm compressed Conservative 99% VaR to `0.26%` (1D) and `0.40%` (10D), producing `17.23×` and `37.24×` shock multiples before ramping up to `7.15%` peak 1D VaR.
* **Stress Overlays & Fat Tails:** Across all three crises, worst realized losses reached `2.23×–37.24×` pre-crisis 99% VaR (`2.23×–10.69×` for Parametric/MC). The 1,260-day baseline retains 2022 to capture stock–bond correlation breaks and leptokurtosis (e.g., Growth 1D 99% Parametric `1.85%` vs. Historical `2.27%`, GARCH-t `2.15%`, and `Hist ES` `2.73%`), while separate 2008/2020 stress tests cover earlier extremes.
* **Joint-Test Masking (95% VaR):** At 95% confidence, `Growth GARCH` (`80` breaches, `Kupiec p = 0.035`) and `Conservative Parametric` (`81`, `Kupiec p = 0.026`) pass `CondCov p > 0.05` via strong independence—reinforcing separate monitoring of Kupiec and Christoffersen.

![Growth 99% Rolling Backtest](reports/figures/backtest_growth_99.png)
![2008 GFC VaR Adaptation](reports/figures/stress_var_2008_growth.png)

---

### Data & Portfolios

* **Source (`src/data_loader.py`):** Daily dividend- and split-adjusted closes via `yfinance` (`auto_adjust=True`, `2007-04-11` through `2026-12-10` via `DEFAULT_END_DATE = "2026-12-11"`) across `SPY`, `IWM`, `LQD`, `HYG`, `IEF`, and `GLD` using simple returns ($R_{p,t} = \sum w_i R_{i,t}$).
* **Growth (70/30):** `40% SPY`, `20% IWM`, `10% HYG` | `10% LQD`, `10% IEF`, `10% GLD`
* **Conservative (25/75):** `15% SPY`, `10% IWM` | `25% LQD`, `5% HYG`, `30% IEF`, `15% GLD`

---

### Core Limitations
- **Data lineage (`yfinance`):** Uncontracted retail feed without an enterprise SLA; historical adjusted closes can rescale retroactively.
- **Univariate GARCH aggregation:** Fitting portfolio-level returns masks dynamic cross-asset correlation breaks (e.g., 2022 stock–bond flip). *Potential upgrade:* DCC-GARCH for dynamic linear correlations, or Copula-GARCH to capture tail dependence.
- **Gaussian Monte Carlo & ES scope:** Cholesky GBM simulation uses static normal shocks (no fat tails or volatility clustering). *Potential upgrade:* GARCH-scaled Student-t Monte Carlo or Filtered Historical Simulation (FHS). Separately, Hist ES is printed in `run_var.py` and closed-form ES is implemented in `var_models.py`, but ES is not backtested or stress-tested.
- **Linear, frictionless assumptions:** Excludes trading costs, liquidity shocks, and derivatives.
- **Equal-weighted baseline (window cliff):** Equal-weighted 1,260-day baselines drop old shocks abruptly as 2022 rolls off. *Potential upgrade:* EWMA for parametric variance or Age-Weighted Historical Simulation (AWHS) for empirical quantiles.
- **No independent validation:** Developer-tested only; self-testing and AI reviews do not constitute independent validation or effective challenge under SR 26-2.

---

### Repository Structure & Quickstart

```text
portfolio-var-stress-testing/
├── api/main.py                   # FastAPI service (/health, /predict, /backtest)
├── docs/MODEL_DOCUMENTATION.md   # Voluntary Tier 3 SR 26-2 math specs & risk register
├── src/
│   ├── constants.py              # Tickers, portfolio weights, dates, and crisis windows
│   ├── data_loader.py            # yfinance download, caching, and alignment
│   ├── inspect_data.py           # Exploratory price and return checks
│   ├── var_models.py             # Historical, Parametric, GARCH(1,1)-t, and GBM MC VaR/ES
│   ├── run_var.py                # Point-in-time 1D/10D VaR & Hist ES baseline
│   ├── backtesting.py            # Walk-forward rolling backtest + Kupiec/Christoffersen
│   ├── run_rolling_backtest.py   # 5-year out-of-sample backtest & chart runner
│   ├── stress_testing.py         # Pre-crisis multiples & in-crisis breach evaluator
│   └── run_stress_test.py        # Historical crisis stress-test runner & charts
├── tests/test_var_api.py         # 16 pytest cases (implementation & operational controls)
├── reports/                      # CSV summaries and figures/
├── requirements.txt              # Pinned direct dependencies (+ requirements.lock)
└── README.md
```

```bash
pip install -r requirements.lock
python -m src.run_var
python -m src.run_rolling_backtest
python -m src.run_stress_test
uvicorn api.main:app --reload
pytest -q   # Implementation & operational controls (not model validation)
```
