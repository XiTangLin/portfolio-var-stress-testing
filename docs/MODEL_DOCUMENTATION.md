# Model Documentation: Multi-Asset Portfolio VaR & Crisis Stress-Testing Framework

## 1. Document Control & Model Governance

| Field | Specification |
| :--- | :--- |
| **Model ID** | `MRM-VAR-ETF-001` |
| **Model Name** | Multi-Asset Portfolio Value-at-Risk (VaR), Expected Shortfall (ES) & Crisis Stress-Testing Engine |
| **Governance Framing** | Voluntary Tier 3 **SR 26-2**–aligned (proportional to low materiality) |
| **Version** | Runtime-tagged via `GIT_SHA[:7]` (fallback: `git rev-parse --short HEAD`, else `"dev"`) |
| **Lifecycle Status** | Development / Analytical Benchmark *(not approved for regulatory capital or live margining)* |
| **Model Owner** | Xi Tang Lin |
| **Independent Validator** | Pending Independent Review *(Developer-Tested Only; Not Independently Validated)* |
| **Materiality Tier** | Tier 3 / Low — offline analytical benchmark and non-transactional FastAPI service |
| **Last Review Date** | 2026-12-30 |
| **Next Scheduled Review** | Annual or upon escalation-trigger breach (Section 6.2) |

### 1.1 Intended Use
- Comparative estimation of short-term ($1$-day to $30$-day; benchmarked at $1$-day and $10$-day) tail-loss risk (VaR and ES) for liquid, linear, multi-asset ETF portfolios.
- Out-of-sample walk-forward backtesting of unconditional coverage and breach independence across rolling market regimes.
- Historical crisis replay stress testing to quantify pre-crisis VaR underestimation and in-crisis model adaptation speed.

### 1.2 Prohibited & Out-of-Scope Uses
- **Regulatory Capital Reporting:** Not validated or approved for Basel III / FRTB market-risk capital calculations.
- **Non-Linear Instruments:** Excluded for portfolios containing options, convex derivatives, or structured products; pricing is strictly linear in underlying ETF returns.
- **Live Execution or Margin Sizing:** Excludes bid-ask spreads, slippage, market impact, taxes, and liquidity-horizon adjustments.
- **Standalone Conservative 99% VaR:** All four estimators fail 99% Conditional Coverage on `Conservative (25/75)`; outputs must not be used standalone without a historical stress-testing overlay.
- **Independence Disclaimer:** Developer unit tests (`pytest`) and AI-assisted documentation reviews do **not** constitute independent validation or effective challenge under SR 26-2.

---

## 2. Conceptual Soundness & Mathematical Specification

### 2.1 Conventions & Input Controls
- **External Sign Convention (`src/var_models.py`, `api/main.py`):** Losses are reported as positive scalars (`loss_sign_convention = "positive_loss"`). A VaR breach occurs on day $t$ when realized loss $-R_{p,t} > \widehat{\text{VaR}}_{t|t-1}$.
- **Internal Backtest Sign Convention (`src/backtesting.py`):** Rolling backtest DataFrames store negated thresholds (`-VaR`) and flag violations via `actual_return < -VaR` (mathematically equivalent to $-R_{p,t} > \text{VaR}$).
- **Asset & Portfolio Returns:** Simple daily total returns computed from dividend- and split-adjusted closing prices, aggregated under frictionless daily rebalancing to constant target weights $w$:
  $$R_{i,t} = \frac{P_{i,t}}{P_{i,t-1}} - 1, \qquad R_{p,t} = \sum_{i=1}^{N} w_i R_{i,t} = w^\top R_t$$
- **Input Guards (`src/var_models.py::_align_weights`):**
  1. Weight-sum check: $\sum_i w_i \approx 1.0$ via `np.isclose(w.sum(), 1.0)` (`rtol=1e-5, atol=1e-8`). Negative weights (shorting) are mathematically permitted.
  2. Missing-data check: Raises `ValueError` if any return cell is `NaN`.
  3. Domain check: Raises `ValueError` if any $R_{i,t} \le -1.0$.

### 2.2 Reference Portfolios (`src/constants.py`)
| Ticker | Asset Class | Growth (70/30) | Conservative (25/75) |
| :--- | :--- | ---: | ---: |
| `SPY` | US Large-Cap Equities | 40% | 15% |
| `IWM` | US Small-Cap Equities | 20% | 10% |
| `HYG` | US High-Yield Corporate Credit | 10% | 5% |
| `LQD` | US Investment-Grade Corporate Credit | 10% | 25% |
| `IEF` | 7–10 Year US Treasuries | 10% | 30% |
| `GLD` | Physical Gold | 10% | 15% |
| **Total** | | **100%** | **100%** |

> **Sleeve Classification Note:** In `Growth (70/30)`, equity plus high-yield credit (`SPY` + `IWM` + `HYG`) sums to 70%, while investment-grade bonds, Treasuries, and gold (`LQD` + `IEF` + `GLD`) sum to 30%. In `Conservative (25/75)`, equities (`SPY` + `IWM`) sum to 25% and fixed income plus gold sum to 75%.

### 2.3 Estimator Specifications (`src/var_models.py`)
Let $c \in (0, 1)$ denote confidence level, $\alpha = 1 - c$ denote lower-tail probability, and $h \in \{1, \dots, 30\}$ denote horizon in trading days.

#### A. Historical Simulation (`historical_var`)
- **Horizon Aggregation:**
  - $h = 1$: $R_{p,t}^{(1)} = R_{p,t}$.
  - $h > 1$: Overlapping rolling compounded returns on the daily-rebalanced portfolio series:
    $$R_{p,t}^{(h)} = \prod_{k=0}^{h-1} (1 + R_{p,t-k}) - 1$$
- **VaR & ES:** Empirical lower-tail quantile via `np.percentile(..., alpha * 100)` (NumPy default linear interpolation) and sample mean of tail observations at or below $-\text{VaR}$:
  $$\text{VaR}_\alpha = -Q_\alpha\!\left(R_p^{(h)}\right), \qquad \text{ES}_\alpha = -\frac{1}{|\mathcal{T}|}\sum_{r \in \mathcal{T}} r, \quad \mathcal{T} = \left\{r \in R_p^{(h)} : r \le -\text{VaR}_\alpha\right\}$$

#### B. Static Parametric Normal (`parametric_var`)
- **Calibration:** Daily sample mean $\mu_d = w^\top \bar{R}$ and daily volatility $\sigma_d = \sqrt{w^\top \Sigma w}$ using the unbiased sample covariance matrix $\Sigma$ (`DataFrame.cov()`, `ddof=1`).
- **Horizon Scaling (i.i.d. Normal Assumption):** $\mu_h = h\mu_d$, $\sigma_h = \sqrt{h}\,\sigma_d$.
- **Closed-Form VaR & ES:** With $z_\alpha = \Phi^{-1}(\alpha) < 0$ and standard normal density $\phi(\cdot)$:
  $$\text{VaR}_\alpha = -(\mu_h + z_\alpha \sigma_h), \qquad \text{ES}_\alpha = -\mu_h + \sigma_h \frac{\phi(z_\alpha)}{\alpha}$$

#### C. Correlated Multi-Step Monte Carlo (`monte_carlo_var`)
- **Calibration:** Transforms simple asset returns to log returns $r_{i,t}^{\log} = \ln(1 + R_{i,t})$ (`np.log1p`), computes sample mean $\mu_{\log}$ and covariance $\Sigma_{\log}$ (`np.cov(..., rowvar=False)`), and factors $\Sigma_{\log} = L L^\top$ via `np.linalg.cholesky`.
- **Simulation:** Draws $N_{\text{sim}}$ paths (`10,000` default in `var_models.py` and `/predict`; `2,000` default in `backtesting.py` and `stress_testing.py`) via `np.random.default_rng(seed)` (PCG64; default `seed=42`):
  $$r_{s,k}^{\log} = \mu_{\log} + L Z_{s,k}, \qquad Z_{s,k} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I_N), \quad k = 1, \dots, h$$
- **Buy-and-Hold Horizon Return:** Sums log returns per asset across $h$ steps, exponentiates back to simple asset returns, and applies initial portfolio weights $w$:
  $$R_{p,s}^{(h)} = \sum_{i=1}^{N} w_i \left[\exp\!\left(\sum_{k=1}^{h} r_{i,s,k}^{\log}\right) - 1\right]$$
- **VaR & ES:** Computed via linear empirical quantile and tail mean across simulated portfolio returns.

#### D. Univariate GARCH(1,1)-*t* (`garch_var`)
- **Specification:** Fits `arch_model` (`mean="Constant"`, `vol="Garch"`, $p=1, q=1$, default `dist="t"`) to percentage-scaled portfolio returns $r_t^* = 100 R_{p,t}$ for MLE numerical stability (SLSQP optimizer with `arch` stationarity/positivity constraints):
  $$r_t^* = \mu + \epsilon_t, \qquad \epsilon_t = \sigma_t \eta_t, \qquad \sigma_t^2 = \omega + \alpha \epsilon_{t-1}^2 + \beta \sigma_{t-1}^2$$
  where $\eta_t$ follows a standardized Student-*t* distribution with $\nu$ degrees of freedom and unit variance ($c_\nu = \sqrt{(\nu - 2)/\nu}$).
- **Multi-Step Forecasting:** Sums analytical $h$-step conditional mean and variance forecasts from `res.forecast(horizon=h, reindex=False)` and rescales to decimal units:
  $$\mu_h = \frac{1}{100}\sum_{k=1}^{h} \hat{\mu}_{t+k|t}, \qquad \sigma_h = \frac{1}{100}\sqrt{\sum_{k=1}^{h} \hat{\sigma}_{t+k|t}^2}$$
- **Closed-Form VaR & ES (`dist="t"`):** With $q_\nu = t_\nu^{-1}(\alpha) < 0$ and Student-*t* density $f_\nu(\cdot)$:
  $$\text{VaR}_\alpha = -(\mu_h + c_\nu q_\nu \sigma_h), \qquad \text{ES}_\alpha = -\mu_h + \sigma_h \cdot \frac{f_\nu(q_\nu)}{\alpha} \cdot \frac{\nu + q_\nu^2}{\nu - 1} \cdot c_\nu$$
  *(If `dist="normal"` is passed programmatically, standard Normal closed-form equations apply.)*

### 2.4 Cross-Model Multi-Day ($h > 1$) Methodological Divergence
| Model | Multi-Day Mechanism | Rebalancing Assumption | Key Conceptual Trade-Off |
| :--- | :--- | :--- | :--- |
| **Historical** | Rolling compounded $h$-day returns | Daily constant-weight | Overlapping windows induce autocorrelation; reduces sample to $T - h + 1$ |
| **Parametric** | Linear $\mu_h = h\mu_d$, $\sigma_h = \sqrt{h}\sigma_d$ | Daily constant-weight | Assumes i.i.d. normality; ignores compounding and volatility clustering |
| **Monte Carlo** | $h$-step multivariate log-normal paths | Buy-and-hold over $h$ days | Captures asset-level compounding/drift; ignores volatility clustering & fat tails |
| **GARCH(1,1)-*t*** | Sum of $h$-step forecast variances + 1-day $t_\nu$ quantile | Daily constant-weight | Captures mean-reverting volatility; applying 1-day $\nu$ to $h$-day sum is an approximation |

---

## 3. Data Governance & Lineage

- **Source & Extraction (`src/data_loader.py::fetch_adjusted_closes`):** Downloads daily dividend- and split-adjusted closing prices via `yf.download(..., auto_adjust=True)` for `DEFAULT_TICKERS` from `DEFAULT_START_DATE = "2007-04-11"` (bounded by `HYG` inception) through `DEFAULT_END_DATE = "2026-12-11"` (exclusive in `yfinance`, yielding completed closes through `2026-12-10`). Handles both flat and `MultiIndex` column returns; raises `ValueError` on empty downloads.
- **Alignment & Missing-Data Policy:** Enforces explicit ticker column ordering, chronological sorting (`sort_index()`), and complete-case inner-join deletion (`dropna(how="any")`) so all 6 ETFs share identical trading dates with zero `NaN` entries.
- **Caching & Service Loading:** Persists aligned prices to `data/adjusted_closes.csv`. Offline scripts reuse the cache when the file exists, `force_refresh=False`, and requested tickers are a subset of cached columns. `api/main.py` loads `data/adjusted_closes.csv` directly during FastAPI `lifespan` startup and applies `prices.pct_change().dropna()` (bypassing `compute_returns`).
- **Look-Ahead & Survivorship Controls:**
  - Walk-forward backtesting fits strictly on `eval_slice.iloc[t - window : t]` ($t-250 \dots t-1$) and evaluates against realized return at day $t$.
  - Broad-index ETF universe is fixed at `HYG` inception (`2007-04-11`); constituent turnover is embedded in ETF NAVs.
- **Vendor Risk:** `yfinance` is an uncontracted retail feed without an enterprise SLA and retroactively rescales historical adjusted closes on corporate actions. Reproducibility requires pinning the dataset snapshot (`data/adjusted_closes.csv`) and logging `data_end` from `GET /health`.

---

## 4. Validation Methodology & Outcomes

### 4.1 Out-of-Sample Walk-Forward Backtest Configuration
- **Execution Command:** `python -m src.run_rolling_backtest`
- **Parameters (`src/constants.py`, `src/backtesting.py`):** `BACKTEST_WINDOW = 250` trading days, `BACKTEST_TEST_DAYS = 1,260` trading days (`2021-12-03` to `2026-12-10`, ~5 years), `BACKTEST_CONFIDENCE_LEVELS = (0.95, 0.99)`, `horizon = 1`, and Monte Carlo `n_sims = 2,000` with day-indexed `seed = t`. *(Note: `LOOKBACK_DAYS = 1,260` in `src/constants.py` is the point-in-time baseline in `run_var.py`, separate from the 250-day rolling backtest window; it intentionally retains the 2022 rate shock to avoid censoring stock–bond correlation breaks.)*
- **Statistical Tests (`src/backtesting.py`):** With breach indicator $I_t = \mathbf{1}\{R_{p,t} < -\widehat{\text{VaR}}_{t|t-1}\}$, $x = \sum_{t=1}^n I_t$, and target tail rate $p = 1 - c$:
  - **Kupiec POF (`kupiec_pof_testing`):**
    $$LR_{\text{POF}} = -2\left[(n - x)\ln(1 - p) + x\ln(p) - (n - x)\ln(1 - \hat{p}) - x\ln(\hat{p})\right] \sim \chi^2_1$$
    *Boundary guards:* $x = 0 \Rightarrow -2n\ln(1 - p)$; $x = n \Rightarrow -2n\ln(p)$.
  - **Christoffersen Independence (`christoffersen_independence_test`):** Counts transitions $(n_{00}, n_{01}, n_{10}, n_{11})$ across $n - 1$ adjacent pairs with $\pi_0 = \frac{n_{01}}{n_{00}+n_{01}}$, $\pi_1 = \frac{n_{11}}{n_{10}+n_{11}}$, $\pi = \frac{n_{01}+n_{11}}{n-1}$:
    $$LR_{\text{IND}} = -2\left(\ell_{\text{null}}(\pi) - \ell_{\text{alt}}(\pi_0, \pi_1)\right) \sim \chi^2_1$$
    *Boundary guards:* Defines $0\ln(0) := 0$; returns `(NaN, NaN)` if either state is unvisited ($n_{00} + n_{01} = 0$ or $n_{10} + n_{11} = 0$).
  - **Christoffersen Conditional Coverage (`christoffersen_conditional_coverage`):** $LR_{\text{CC}} = LR_{\text{POF}} + LR_{\text{IND}} \sim \chi^2_2$; propagates `NaN` if either component is `NaN`.
- **Acceptance Rule:** Code evaluates `Pass (5%)` as `(not isnan(p_cc)) and (p_cc > 0.05)` (strict inequality; `GET /backtest` metadata states `FAIL/ALERT when p < 0.05`).
- **Exported Artifacts:** `reports/backtest_summary.csv` (16 rows; raw `LR` statistics and `Days` dropped on export) and 4 charts `reports/figures/backtest_{portfolio}_{conf}.png` (150 DPI, plotting `Daily Return`, `Parametric`, and `GARCH(1,1)-t` curves only).

### 4.2 Complete Out-of-Sample Backtest Results (`reports/backtest_summary.csv`)
*Evaluation horizon: 1,260 trading days (`2021-12-03` to `2026-12-10`; expected breaches: **63.0** at 95% confidence; **12.6** at 99% confidence).*

| Portfolio | Conf | Model | Breaches | Expected | Rate | Kupiec *p* | Indep *p* | CondCov *p* | Status | Governance Disposition |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| Growth (70/30) | 95% | Hist | 75 | 63.0 | 5.95% | 0.132 | 0.235 | 0.158 | **PASS** | Acceptable |
| Growth (70/30) | 95% | Param | 70 | 63.0 | 5.56% | 0.374 | 0.129 | 0.212 | **PASS** | Acceptable |
| Growth (70/30) | 95% | GARCH | 80 | 63.0 | 6.35% | **0.035** | 0.672 | 0.098 | **PASS** | **Watch** — Fails standalone Kupiec ($p < 0.05$); masked by joint $\chi^2_2$ test |
| Growth (70/30) | 95% | MC | 68 | 63.0 | 5.40% | 0.523 | 0.098 | 0.208 | **PASS** | Acceptable |
| Growth (70/30) | 99% | Hist | 24 | 12.6 | 1.90% | 0.004 | 0.478 | 0.013 | **FAIL** | Unconditional under-coverage |
| Growth (70/30) | 99% | Param | 29 | 12.6 | 2.30% | < 0.001 | 0.174 | < 0.001 | **FAIL** | Severe fat-tail & vol-lag under-coverage |
| Growth (70/30) | 99% | GARCH | **20** | 12.6 | **1.59%** | **0.054** | **0.323** | **0.095** | **PASS** | **Borderline Pass** — Sole passing 99% Growth model (~59% above expected) |
| Growth (70/30) | 99% | MC | 30 | 12.6 | 2.38% | < 0.001 | 0.197 | < 0.001 | **FAIL** | Mirrors Parametric under normality |
| Conservative (25/75) | 95% | Hist | 84 | 63.0 | 6.67% | 0.010 | 0.541 | 0.029 | **FAIL** | Unconditional under-coverage |
| Conservative (25/75) | 95% | Param | 81 | 63.0 | 6.43% | **0.026** | 0.423 | 0.060 | **PASS** | **Watch** — Fails standalone Kupiec ($p < 0.05$); 1 breach below MC failure |
| Conservative (25/75) | 95% | GARCH | 76 | 63.0 | 6.03% | 0.103 | 0.766 | 0.253 | **PASS** | Strongest 95% Conservative calibration |
| Conservative (25/75) | 95% | MC | 82 | 63.0 | 6.51% | 0.019 | 0.461 | 0.048 | **FAIL** | Boundary failure (+1 breach vs. Param; `n_sims=2,000` noise sensitivity) |
| Conservative (25/75) | 99% | Hist | 20 | 12.6 | 1.59% | 0.054 | 0.038 | 0.018 | **FAIL** | Clustered bond/credit breaches |
| Conservative (25/75) | 99% | Param | 26 | 12.6 | 2.06% | 0.001 | 0.113 | 0.001 | **FAIL** | Unconditional under-coverage |
| Conservative (25/75) | 99% | GARCH | **19** | 12.6 | **1.51%** | **0.092** | **0.031** | **0.023** | **FAIL** | Passes frequency; fails independence (clustered rate/credit shocks) |
| Conservative (25/75) | 99% | MC | 29 | 12.6 | 2.30% | < 0.001 | 0.029 | < 0.001 | **FAIL** | Frequency & clustering failure |

### 4.3 Historical Crisis Stress Testing (`src/stress_testing.py`, `src/run_stress_test.py`)
- **Execution Command:** `python -m src.run_stress_test`
- **Method:** Extracts the trailing `250` trading days prior to `start_date` (`train_pre`) to compute pre-crisis 1-day and 10-day 99% VaR (`n_sims = 2,000, seed = 42`), compares them against realized worst 1-day and rolling compounded 10-day constant-weight losses inside `[start_date, end_date]`, and runs `run_rolling_backtest` (`n_sims = 2,000, seed = t`) across `[train_pre, crisis_rets]` to record in-crisis breaches and peak 1-day VaR.
- **Windows (`src/constants.py`):**
  - **2008 Global Financial Crisis:** `2008-09-02` to `2009-03-09` (130 trading days; expected 99% breaches: `1.30`)
  - **2020 COVID Liquidity Crash:** `2020-02-19` to `2020-03-23` (24 trading days; expected 99% breaches: `0.24`)
  - **2022 Inflation & Rate Shock:** `2022-01-03` to `2022-10-14` (198 trading days; expected 99% breaches: `1.98`)
- **Exported Artifacts:** `reports/stress_var_summary.csv` (24 rows, display-formatted strings) and 6 charts `reports/figures/stress_var_{year}_{portfolio}.png` (150 DPI, plotting `Daily Return`, `Historical`, `Parametric`, and `GARCH(1,1)-t`; `Monte Carlo` omitted from plots due to collinearity with `Parametric`).

#### Complete Crisis Stress-Test Results (`reports/stress_var_summary.csv`, 99% VaR)
| Scenario | Portfolio | Model | Pre-1d VaR | 1d Loss Mult | Pre-10d VaR | 10d Loss Mult | Peak 1d VaR | Breaches | Expected |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2008 GFC | Growth (70/30) | Hist | 1.71% | 3.68x | 3.94% | 4.94x | 5.48% | 11/130 | 1.30 |
| 2008 GFC | Growth (70/30) | Param | 1.79% | 3.51x | 5.72% | 3.41x | 4.31% | 14/130 | 1.30 |
| 2008 GFC | Growth (70/30) | GARCH | 1.83% | 3.44x | 5.90% | 3.30x | 10.64% | **5/130** | 1.30 |
| 2008 GFC | Growth (70/30) | MC | 1.74% | 3.61x | 5.88% | 3.31x | 4.36% | 13/130 | 1.30 |
| 2008 GFC | Conservative (25/75) | Hist | 0.81% | 4.62x | 1.62% | 6.70x | 2.75% | 8/130 | 1.30 |
| 2008 GFC | Conservative (25/75) | Param | 0.77% | 4.82x | 2.31% | 4.70x | 2.13% | 10/130 | 1.30 |
| 2008 GFC | Conservative (25/75) | GARCH | 0.79% | 4.69x | 2.36% | 4.60x | 6.31% | **3/130** | 1.30 |
| 2008 GFC | Conservative (25/75) | MC | 0.78% | 4.80x | 2.28% | 4.77x | 2.12% | 10/130 | 1.30 |
| 2020 COVID | Growth (70/30) | Hist | 1.48% | 5.10x | 2.43% | 8.54x | 5.25% | 9/24 | 0.24 |
| 2020 COVID | Growth (70/30) | Param | 1.03% | 7.34x | 2.83% | 7.31x | 2.63% | 9/24 | 0.24 |
| 2020 COVID | Growth (70/30) | GARCH | 0.84% | 9.07x | 2.35% | 8.81x | 15.13% | **2/24** | 0.24 |
| 2020 COVID | Growth (70/30) | MC | 0.97% | 7.79x | 2.99% | 6.93x | 2.74% | 9/24 | 0.24 |
| 2020 COVID | Conservative (25/75) | Hist | 0.57% | 7.88x | 0.91% | **16.29x** | 2.83% | 7/24 | 0.24 |
| 2020 COVID | Conservative (25/75) | Param | 0.56% | 8.06x | 1.38% | 10.69x | 1.38% | 7/24 | 0.24 |
| 2020 COVID | Conservative (25/75) | GARCH | 0.26% | **17.23x** | 0.40% | **37.24x** | 7.15% | **4/24** | 0.24 |
| 2020 COVID | Conservative (25/75) | MC | 0.55% | 8.28x | 1.39% | 10.66x | 1.44% | 7/24 | 0.24 |
| 2022 Rate Shock | Growth (70/30) | Hist | 1.54% | 2.26x | 3.13% | 2.92x | 2.54% | 11/198 | 1.98 |
| 2022 Rate Shock | Growth (70/30) | Param | 1.38% | 2.52x | 3.99% | 2.29x | 2.41% | 15/198 | 1.98 |
| 2022 Rate Shock | Growth (70/30) | GARCH | 1.11% | 3.12x | 3.76% | 2.43x | 3.39% | **7/198** | 1.98 |
| 2022 Rate Shock | Growth (70/30) | MC | 1.28% | 2.70x | 4.11% | 2.23x | 2.47% | 15/198 | 1.98 |
| 2022 Rate Shock | Conservative (25/75) | Hist | 1.03% | 2.63x | 2.79% | 2.38x | 1.58% | 8/198 | 1.98 |
| 2022 Rate Shock | Conservative (25/75) | Param | 0.88% | 3.08x | 2.68% | 2.48x | 1.58% | 11/198 | 1.98 |
| 2022 Rate Shock | Conservative (25/75) | GARCH | 0.87% | 3.11x | 2.59% | 2.56x | 2.06% | **6/198** | 1.98 |
| 2022 Rate Shock | Conservative (25/75) | MC | 0.87% | 3.13x | 2.77% | 2.39x | 1.64% | 12/198 | 1.98 |

- **Key Stress-Testing Conclusion:** Pre-crisis realized shock multiples spanned **2.23× to 37.24×** overall (**2.23× to 10.69×** for Parametric/MC; **16.29×** for Historical 2020 Conservative 10-day; **17.23×** 1-day and **37.24×** 10-day for GARCH 2020 Conservative). GARCH(1,1)-*t* exhibits the sharpest pre-crisis compression after calm regimes—making Day-1 stress overlays mandatory—yet delivered the lowest breach count in **all 6** scenario-portfolio combinations (e.g., `2/24` vs. `9/24` in 2020 Growth; `5/130` vs. `11–14/130` in 2008 Growth; `6–7/198` vs. `11–15/198` in 2022).

---

## 5. Known Limitations, Risk Register & Compensating Controls

| ID | Severity | Limitation / Model Risk | Impact | Compensating Control / Remediation |
| :--- | :--- | :--- | :--- | :--- |
| **LIM-01** | **High** | **Backward-looking regime blindness** | Realized crisis losses reach 2.23×–37.24× pre-crisis VaR; GARCH tightens fastest during calm regimes (`0.26%` pre-COVID Conservative VaR) | Mandatory historical crisis stress-test overlay; roadmap: evaluate GARCH-X (`VIX`, `MOVE`, `HY OAS`) or regime-switching |
| **LIM-02** | **High** | **Univariate portfolio GARCH** | Ignores dynamic cross-asset correlation breakdowns (e.g., 2022 stock-bond correlation flip); `Conservative (25/75)` fails 99% independence (`Indep p = 0.031`) | Prohibit standalone 99% VaR approval on fixed-income-heavy portfolios; evaluate DCC-GARCH |
| **LIM-03** | **Closed** *(was High)* | **Packaging defect & unpinned math libraries (`requirements.txt`)** | Concatenated `arch`/`fastapi` line broke fresh installs; open-ended floors threatened reproducibility | **Remediated:** Split and exact-pinned 11 direct dependencies in `requirements.txt`, froze 56 transitive packages in `requirements.lock`, and pinned `3.14.2` in `.python-version` |
| **LIM-04** | **Medium** | **Joint-test dilution at 95% confidence** | `CondCov p > 0.05` marks `Growth 95% GARCH` (`Kupiec p = 0.035`) and `Conservative 95% Param` (`Kupiec p = 0.026`) as `PASS` | Require both `Kupiec p >= 0.05` and `CondCov p >= 0.05` for unconditional approval (Section 6.2) |
| **LIM-05** | **Medium** | **Backtest/stress MC draw reduction (`n_sims=2,000`)** | Validation runs use 2,000 paths vs. 10,000 in `/predict`, increasing quantile noise (~20 tail draws/day at 99%) and contributing to the 1-breach Conservative 95% MC failure | Align backtest/stress runs to 10,000 draws or vectorize shared draws across confidence levels |
| **LIM-06** | **Medium** | **Multi-step GARCH-*t* quantile approximation** | Applying 1-day estimated $\nu$ to aggregated $h$-day variance is an approximation for $h > 1$; estimators diverge on multi-day rebalancing assumptions | Restrict formal validation claims to 1-day VaR until filtered historical simulation (FHS) is benchmarked |
| **LIM-07** | **Medium** | **API/Engine weight tolerance mismatch & unprotected Cholesky** | API allows sum drift `1e-4` while `_align_weights` enforces `1e-5` (HTTP 500 risk); singular $\Sigma_{\log}$ on short windows raises unhandled `LinAlgError` | Tighten Pydantic tolerance to `1e-6`, catch `ValueError`/`LinAlgError` as HTTP 422, or add covariance shrinkage |
| **LIM-08** | **Medium** | **Warm-cache bypass & retroactive `yfinance` drift** | Cache hits ignore custom `start_date`/`end_date`; non-default tickers overwrite `adjusted_closes.csv`; `dropna(how="any")` can mask multi-day gaps; `auto_adjust=True` restates history | Slice cached frames by date, log dropped rows/max calendar gaps, pin CSV SHA-256 per release |
| **LIM-09** | **Medium** | **Partial automated test coverage** | `pytest` covers only `var_models.py` ($h=1$) and `/predict` on i.i.d. Normal data; backtesting, stress testing, data loader, $h=10$, `/health`, `/backtest`, and `lifespan` are uncovered | Expand `pytest` to cover Kupiec/Christoffersen reference values, $h=10$ invariants, all API routes, and crisis slices |
| **LIM-10** | **Low** | **Display-formatted CSVs & `"N/A"` JSON serialization risk** | Summary CSVs store strings, omit `LR` stats, and write `"N/A"` (parsed as `NaN` by pandas, crashing `GET /backtest` JSON encoding if triggered) | Persist raw numeric floats + `LR` columns; sanitize `NaN` to `None` before FastAPI JSON response |
| **LIM-11** | **Low** | **Stress-test date-slicing & boundary conventions** | `.loc[:start_date].iloc[:-1]` drops an extra day if `start_date` is a non-trading day; windows under 10 days return `NaN`; Day-1 MC seed (`250`) differs from pre-crisis seed (`42`); `Pass (5%)` uses `>` while `/backtest` documents `<` | Filter strictly via timestamp `< start_date`, guard 10-day minimum length, align `>= 0.05` rule and seeds |
| **LIM-12** | **Low** | **Zero trading costs & static `/backtest` artifact** | Constant-weight returns ignore slippage/rebalancing costs; `/backtest` serves a startup-loaded static CSV | Enforce out-of-scope boundary (Section 1.2) and couple CSV regeneration with CI/CD releases |
| **LIM-13** | **Low** | **Expected Shortfall (ES) backtesting scope gap** | `Hist ES` is printed in `run_var.py` and closed-form ES is implemented in `var_models.py`, but ES is not backtested or evaluated in crisis stress tests | Disclose point-in-time ES scope; add Acerbi–Szekely or exceedance-residual ES backtesting in future work |

---

## 6. Operational Controls, API Contract, Testing & Monitoring

### 6.1 FastAPI Service Contract (`api/main.py`)
| Endpoint | Method | Purpose | Request Parameters & Guards | Response / Status Codes |
| :--- | :--- | :--- | :--- | :--- |
| `/health` | `GET` | Liveness, git version, and cached data span | None | `200`: `status`, `model_version`, `data_start`, `data_end` |
| `/predict` | `POST` | On-demand VaR & ES (GARCH refits MLE per call) | `weights` (exact match to cached 6 tickers; non-empty; sum within `1e-4` of `1.0`), `model` (`historical` \| `parametric` \| `garch` \| `monte_carlo`; default `garch`), `confidence` in `(0, 1)` (default `0.99`), `horizon` in `[1, 30]` (default `1`), `lookback_days >= 60` (default `250`; silently capped at available history), `seed` (default `42`, `monte_carlo` only) | `200`: `PredictResponse` (`model`, `var`, `es`, `loss_sign_convention`, `model_version`, `lookback_days`, `horizon`, `confidence`)<br>`422`: Ticker mismatch or invalid schema<br>`503`: Returns data not loaded |
| `/backtest` | `GET` | Serves pre-computed governance backtest table | None | `200`: `as_of`, `model_version`, `alert_rule`, `reference_portfolios`, `results`<br>`404`: `backtest_summary.csv` missing |

*Fixed internal defaults not exposed on `/predict`: `n_sims = 10,000` (`monte_carlo_var`) and `dist = "t"` (`garch_var`).*

### 6.2 Ongoing Monitoring & Escalation Triggers
> **Policy target only — not automated in code or CI/CD.**

| Monitoring Metric | Green (Normal) | Amber (Watch / Review) | Red (Escalation / Halt) |
| :--- | :--- | :--- | :--- |
| **Christoffersen CondCov *p*** | $p \ge 0.05$ | $0.01 \le p < 0.05$ | $p < 0.01$ or 2 consecutive quarterly failures |
| **Standalone Kupiec *p* & Indep *p*** | Both $p \ge 0.05$ | Either $0.01 \le p < 0.05$ *(flags dilution)* | Either $p < 0.01$ |
| **Basel Rolling 250-Day 99% Breaches** | $0\text{–}4$ breaches | $5\text{–}9$ breaches | $\ge 10$ breaches |
| **GARCH Persistence ($\hat{\alpha} + \hat{\beta}$)** | $< 0.99$ | $0.99 \le \hat{\alpha} + \hat{\beta} < 0.999$ | $\ge 0.999$ or MLE non-convergence warning |
| **Data Staleness (`data_end` lag)** | $\le 1$ trading day | $2\text{–}5$ trading days | $> 5$ trading days |

### 6.3 Implementation & Operational Controls Matrix (`tests/test_var_api.py`)
*Note: These tests verify software implementation and operational controls only; they do not constitute independent model validation.*

*Synthetic fixture:* 260 business days of i.i.d. $\mathcal{N}(0.0003, 0.012^2)$ returns across the 6 ETF tickers (`default_rng(123)`) with test weights (`SPY` 45%, `IWM` 25%, `LQD` 10%, `HYG` 10%, `IEF` 5%, `GLD` 5%). `TestClient(app)` bypasses FastAPI `lifespan` by injecting directly into `STATE["returns"]`.

| Control ID | Control Domain | Test Function | Cases | Pass Criterion |
| :--- | :--- | :--- | ---: | :--- |
| **CTL-01** | Data Hygiene (`NaN` Guard) | `test_nan_returns_raise_value_error` | 1 | `NaN` return raises `ValueError` (`historical_var` via `_align_weights`) |
| **CTL-02** | Domain Validity (Price Floor) | `test_non_positive_price_return_raises_value_error` | 1 | Return $\le -1.0$ raises `ValueError` (`monte_carlo_var` via `_align_weights`) |
| **CTL-03** | Tail Monotonicity | `test_var_confidence_monotonicity` | 4 | $\text{VaR}_{0.99} > \text{VaR}_{0.95}$ strictly across all 4 models ($h = 1$) |
| **CTL-04** | Coherence (ES vs. VaR) | `test_es_at_least_var` | 4 | $\text{ES}_{0.99} \ge \text{VaR}_{0.99}$ across all 4 models ($h = 1$) |
| **CTL-05** | Production Parity (`api/` vs. `src/`) | `test_api_parity_with_src` | 4 | `POST /predict` matches `src/var_models.py` VaR & ES within `atol=1e-9` ($c=0.99, h=1, T=250$, `seed=42`) |
| **CTL-06** | API Contract (Happy Path) | `test_predict_happy_path` | 1 | `POST /predict` returns HTTP `200` with `model`, `var`, `es`, `loss_sign_convention`, `model_version` |
| **CTL-07** | Input Validation Guard | `test_predict_bad_weights_returns_422` | 1 | Weights summing to `1.20` rejected with HTTP `422` |
| **Total** | | **7 test functions** | **16** | |

### 6.4 Runtime Environment & Reproducibility (`requirements.txt`, `requirements.lock`)
- **Python Runtime:** `Python 3.14.2` (pinned via `.python-version`)
- **Direct Quantitative & Data Dependencies (Exact-Pinned):** `arch==9.0.0`, `matplotlib==3.11.2`, `numpy==2.5.5`, `pandas==3.1.2`, `scipy==1.18.1`, `yfinance==1.8.0`
- **Direct API & Test Dependencies (Exact-Pinned):** `fastapi==0.168.5`, `httpx==0.29.0`, `pydantic==2.14.4`, `pytest==9.2.0`, `uvicorn==0.58.0`
- **Full Transitive Lockfile:** `requirements.lock` pins all 56 resolved packages (`pip install -r requirements.lock` for bit-for-bit rebuilds).
- **Pre-Release Disclosure:** Transitive dependency `wrapt==2.6.0.dev1` is a development build resolved under Python 3.14.2; upgrade to a stable release on the next scheduled environment refresh.
- **Determinism:** Monte Carlo uses explicit PCG64 seeds (`seed=42` in API/pre-crisis; `seed=t` in rolling walk-forward). Historical, Parametric, and GARCH estimators are deterministic for a fixed `data/adjusted_closes.csv` snapshot.