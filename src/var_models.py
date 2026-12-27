import numpy as np
import pandas as pd
from arch import arch_model
from scipy.stats import norm, t as student_t


# Check Portfolio Weights
def _align_weights(returns: pd.DataFrame, weights: dict[str, float]) -> np.ndarray:
    """Align dictionary weights to DataFrame columns and validate they sum to 1."""
    w = np.array([weights[col] for col in returns.columns], dtype=float)
    if not np.isclose(w.sum(), 1.0):
        raise ValueError(f"Weights must sum to 1.0, got {w.sum():.4f}")
    if returns.isna().any().any():
        raise ValueError("Returns contain NaN values")
    if (returns.to_numpy() <= -1.0).any():
        raise ValueError("Returns must be > -1.0 (implies non-positive prices)")
    return w

# Non-Parametric / Historical VaR
def historical_var(
    returns: pd.DataFrame,
    weights: dict[str, float],
    confidence: float = 0.99,
    horizon: int = 1,
) -> dict[str, float]:
    """Historical Simulation VaR and Expected Shortfall using rolling compounded returns."""
    w = _align_weights(returns, weights)
    port_daily = returns.to_numpy() @ w
    alpha = 1.0 - confidence

    if horizon == 1:
        horizon_returns = port_daily
    else:
        # Compound rolling h-day returns to preserve multi-day arithmetic asymmetry
        s = pd.Series(port_daily)
        horizon_returns = (
            (1.0 + s).rolling(horizon).apply(np.prod, raw=True).dropna().to_numpy() - 1.0
        )

    var = -np.percentile(horizon_returns, alpha * 100)
    es = -horizon_returns[horizon_returns <= -var].mean()
    return {"VaR": float(var), "ES": float(es)}
    
# Parametric VaR with Normal
def parametric_var(
    returns: pd.DataFrame,
    weights: dict[str, float],
    confidence: float = 0.99,
    horizon: int = 1,
) -> dict[str, float]:
    """Variance-Covariance (Normal) VaR and Expected Shortfall with sqrt(T) scaling."""
    w = _align_weights(returns, weights)
    mu_daily = float(returns.mean().to_numpy() @ w)
    cov_daily = returns.cov().to_numpy()
    sigma_daily = float(np.sqrt(w.T @ cov_daily @ w))

    mu_h = mu_daily * horizon
    sigma_h = sigma_daily * np.sqrt(horizon)

    alpha = 1.0 - confidence
    z = norm.ppf(alpha)  # negative number, e.g. -2.326 at 99%

    var = -(mu_h + z * sigma_h)
    es = -mu_h + sigma_h * (norm.pdf(z) / alpha)
    return {"VaR": float(var), "ES": float(es)}

# Monte Carlo VaR
def monte_carlo_var(
    returns: pd.DataFrame,
    weights: dict[str, float],
    confidence: float = 0.99,
    horizon: int = 1,
    n_sims: int = 10_000,
    seed: int = 42,
) -> dict[str, float]:
    """Correlated multi-step GBM Monte Carlo VaR and Expected Shortfall."""
    w = _align_weights(returns, weights)
    rng = np.random.default_rng(seed)

    # Convert simple returns to log returns for multi-step GBM path simulation
    log_rets = np.log1p(returns.to_numpy())
    mu = log_rets.mean(axis=0)
    cov = np.cov(log_rets, rowvar=False)
    chol = np.linalg.cholesky(cov)

    # Simulate (n_sims, horizon, n_assets) standard normal shocks
    z = rng.standard_normal(size=(n_sims, horizon, len(w)))
    correlated_log_steps = z @ chol.T + mu  # shape: (n_sims, horizon, n_assets)

    # Sum log returns over horizon and convert back to simple asset returns
    cum_asset_returns = np.exp(correlated_log_steps.sum(axis=1)) - 1.0
    port_returns = cum_asset_returns @ w

    alpha = 1.0 - confidence
    var = -np.percentile(port_returns, alpha * 100)
    es = -port_returns[port_returns <= -var].mean()
    return {"VaR": float(var), "ES": float(es)}

# GARCH Parametric VaR
def garch_var(
    returns: pd.DataFrame,
    weights: dict[str, float],
    confidence: float = 0.99,
    horizon: int = 1,
    dist: str = "t",
) -> dict[str, float]:
    """Univariate GARCH(1,1) VaR and Expected Shortfall on portfolio returns."""
    w = _align_weights(returns, weights)
    port_daily = returns.to_numpy() @ w

    # Scale by 100 for numerical stability during MLE fitting, then rescale back
    scaled_returns = port_daily * 100.0
    model = arch_model(scaled_returns, mean="Constant", vol="Garch", p=1, q=1, dist=dist)
    res = model.fit(disp="off")

    # Forecast conditional mean and variance over the requested horizon
    forecast = res.forecast(horizon=horizon, reindex=False)
    mu_h = float(forecast.mean.iloc[-1].sum()) / 100.0
    sigma_h = float(np.sqrt(forecast.variance.iloc[-1].sum())) / 100.0

    alpha = 1.0 - confidence

    if dist == "t":
        nu = float(res.params["nu"])
        # Standardized Student-t has unit variance: scale = sqrt((nu - 2) / nu)
        scale = np.sqrt((nu - 2.0) / nu)
        q = float(student_t.ppf(alpha, df=nu)) * scale
        var = -(mu_h + q * sigma_h)
        # Closed-form Student-t Expected Shortfall
        raw_q = q / scale
        es_mult = (student_t.pdf(raw_q, df=nu) / alpha) * ((nu + raw_q**2) / (nu - 1.0)) * scale
        es = -mu_h + sigma_h * float(es_mult)
    else:
        z = float(norm.ppf(alpha))
        var = -(mu_h + z * sigma_h)
        es = -mu_h + sigma_h * float(norm.pdf(z) / alpha)

    return {"VaR": float(var), "ES": float(es)}
