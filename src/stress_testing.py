"""Stress-testing VaR model effectiveness across historical crisis regimes.

Evaluates pre-crisis VaR underestimation (VaR multiples) and in-crisis
dynamic breach counts across Historical, Parametric, GARCH(1,1)-t, and
Monte Carlo VaR models.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtesting import run_rolling_backtest
from src.var_models import garch_var, historical_var, monte_carlo_var, parametric_var

MODELS: tuple[str, ...] = ("Hist", "Param", "GARCH", "MC")


def evaluate_var_under_stress(
    returns: pd.DataFrame,
    weights: dict[str, float],
    start_date: str,
    end_date: str,
    window: int = 250,
    confidence: float = 0.99,
    n_sims: int = 2_000,
) -> dict[str, object]:
    """Compare pre-crisis VaR forecasts and in-crisis rolling breaches for all 4 models."""
    w = np.array([weights[col] for col in returns.columns], dtype=float)
    if not np.isclose(w.sum(), 1.0):
        raise ValueError(f"Portfolio weights must sum to 1.0, got {w.sum():.4f}")

    # 1. Pre-crisis 250-day estimation window strictly before start_date
    pre_crisis = returns.loc[:start_date].iloc[:-1]
    if len(pre_crisis) < window:
        raise ValueError(f"Need at least {window} pre-crisis days before {start_date}")
    train_pre = pre_crisis.iloc[-window:]

    # 2. Realized crisis daily & 10-day rolling losses (constant-weight portfolio returns)
    crisis_rets = returns.loc[start_date:end_date]
    if crisis_rets.empty:
        raise ValueError(f"No return data found between {start_date} and {end_date}")

    trading_days = len(crisis_rets)
    expected_breaches = round((1.0 - confidence) * trading_days, 2)

    port_daily = pd.Series(crisis_rets.to_numpy() @ w, index=crisis_rets.index)
    worst_1d_loss = float(-port_daily.min())

    rolling_10d_ret = (1.0 + port_daily).rolling(10).apply(np.prod, raw=True) - 1.0
    worst_10d_loss = float(-rolling_10d_ret.dropna().min())

    # 3. Pre-crisis 1-day and 10-day VaR forecasts across all 4 models
    pre_1d = {
        "Hist": historical_var(train_pre, weights, confidence=confidence, horizon=1)["VaR"],
        "Param": parametric_var(train_pre, weights, confidence=confidence, horizon=1)["VaR"],
        "GARCH": garch_var(train_pre, weights, confidence=confidence, horizon=1)["VaR"],
        "MC": monte_carlo_var(train_pre, weights, confidence=confidence, horizon=1, n_sims=n_sims, seed=42)["VaR"],
    }
    pre_10d = {
        "Hist": historical_var(train_pre, weights, confidence=confidence, horizon=10)["VaR"],
        "Param": parametric_var(train_pre, weights, confidence=confidence, horizon=10)["VaR"],
        "GARCH": garch_var(train_pre, weights, confidence=confidence, horizon=10)["VaR"],
        "MC": monte_carlo_var(train_pre, weights, confidence=confidence, horizon=10, n_sims=n_sims, seed=42)["VaR"],
    }

    # 4. Walk-forward 1-day VaR inside the crisis window (with 250-day warm-up before start_date)
    combined_slice = pd.concat([train_pre, crisis_rets])
    bt_df = run_rolling_backtest(
        combined_slice,
        weights,
        window=window,
        test_days=trading_days,
        confidence_levels=(confidence,),
        n_sims=n_sims,
    )

    pct = int(round(confidence * 100))
    model_stats: dict[str, dict[str, float | int]] = {}
    for model in MODELS:
        v1 = float(pre_1d[model])
        v10 = float(pre_10d[model])
        breaches = int(bt_df[f"{model}_{pct}_violation"].sum())
        peak_var_1d = float(-bt_df[f"{model}_{pct}_VaR"].min())
        model_stats[model] = {
            "pre_1d_var": v1,
            "worst_1d_multiple": worst_1d_loss / v1,
            "pre_10d_var": v10,
            "worst_10d_multiple": worst_10d_loss / v10,
            "crisis_breaches": breaches,
            "peak_1d_var": peak_var_1d,
        }

    return {
        "trading_days": trading_days,
        "expected_breaches": expected_breaches,
        "worst_1d_loss": worst_1d_loss,
        "worst_10d_loss": worst_10d_loss,
        "model_stats": model_stats,
        "bt_df": bt_df,
    }