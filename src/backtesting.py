import math
import pandas as pd
import numpy as np
from scipy.stats import chi2
from collections.abc import Sequence
from src.var_models import garch_var, historical_var, monte_carlo_var, parametric_var


def kupiec_pof_testing(
    violations: pd.Series,
    confidence: float,
) -> tuple[float, float]:
    n = len(violations)
    x = int(violations.sum())
    p = 1.0 - confidence  # Expected violation rate (e.g., 0.01 for 99% VaR)

    if x == 0:
        lr_pof = -2.0 * n * math.log(1.0 - p)
    elif x == n:
        lr_pof = -2.0 * n * math.log(p)
    else:
        p_hat = x / n
        log_null = (n - x) * math.log(1.0 - p) + x * math.log(p)
        log_alt = (n - x) * math.log(1.0 - p_hat) + x * math.log(p_hat)
        lr_pof = -2.0 * (log_null - log_alt)

    p_value = float(1.0 - chi2.cdf(lr_pof, df=1))
    return (lr_pof, p_value)

def _xlogx(count: int, prob: float) -> float:
    """Safely evaluate count * ln(prob), treating 0 * ln(0) as 0."""
    if count == 0:
        return 0.0
    if prob <= 0.0:
        return float("-inf")
    return count * math.log(prob)


def christoffersen_independence_test(
    violations: pd.Series,
) -> tuple[float, float]:
    """Christoffersen (1998) Markov test for violation independence (clustering)."""
    v = violations.astype(int).to_numpy()
    v_prev, v_curr = v[:-1], v[1:]

    n00 = int(np.sum((v_prev == 0) & (v_curr == 0)))
    n01 = int(np.sum((v_prev == 0) & (v_curr == 1)))
    n10 = int(np.sum((v_prev == 1) & (v_curr == 0)))
    n11 = int(np.sum((v_prev == 1) & (v_curr == 1)))

    # Guard edge cases where a state is never visited
    if (n00 + n01) == 0 or (n10 + n11) == 0:
        return (float("nan"), float("nan"))

    pi0 = n01 / (n00 + n01)
    pi1 = n11 / (n10 + n11)
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)

    log_null = _xlogx(n00 + n10, 1.0 - pi) + _xlogx(n01 + n11, pi)
    log_alt = (
        _xlogx(n00, 1.0 - pi0)
        + _xlogx(n01, pi0)
        + _xlogx(n10, 1.0 - pi1)
        + _xlogx(n11, pi1)
    )

    lr_ind = -2.0 * (log_null - log_alt)
    p_value = float(1.0 - chi2.cdf(lr_ind, df=1))
    return (lr_ind, p_value)


def christoffersen_conditional_coverage(
    lr_pof: float,
    lr_ind: float,
) -> tuple[float, float]:
    """Joint test combining Kupiec POF (coverage) and Christoffersen (independence)."""
    if math.isnan(lr_pof) or math.isnan(lr_ind):
        return (float("nan"), float("nan"))

    lr_cc = lr_pof + lr_ind
    p_value = float(1.0 - chi2.cdf(lr_cc, df=2))
    return (lr_cc, p_value)

def run_all_backtest_metrics(
    violations: pd.Series,
    confidence: float,
) -> dict[str, int | float | bool]:
    """Run Kupiec POF, Christoffersen Independence, and Conditional Coverage tests together."""
    n = len(violations)
    x = int(violations.sum())
    expected = n * (1.0 - confidence)
    actual_rate = x / n

    lr_pof, p_pof = kupiec_pof_testing(violations, confidence=confidence)
    lr_ind, p_ind = christoffersen_independence_test(violations)
    lr_cc, p_cc = christoffersen_conditional_coverage(lr_pof, lr_ind)

    passed = (not math.isnan(p_cc)) and (p_cc > 0.05)

    return {
        "Days": n,
        "Breaches": x,
        "Expected": round(expected, 1),
        "Actual Rate": actual_rate,
        "Kupiec LR": lr_pof,
        "Kupiec p": p_pof,
        "Indep LR": lr_ind,
        "Indep p": p_ind,
        "CondCov LR": lr_cc,
        "CondCov p": p_cc,
        "Pass (5%)": passed,
    }

def run_rolling_backtest(
    returns: pd.DataFrame,
    weights: dict[str, float],
    window: int = 250,
    test_days: int = 252 * 5,
    confidence_levels: Sequence[float] = (0.95, 0.99),
    n_sims: int = 2_000,
) -> pd.DataFrame:
    """Walk forward day-by-day to compare out-of-sample 1-day VaR vs. realized returns."""
    w = np.array([weights[col] for col in returns.columns], dtype=float)
    if not np.isclose(w.sum(), 1.0):
        raise ValueError(f"Portfolio weights must sum to 1.0, got {w.sum():.4f}")

    eval_slice = returns.iloc[-(test_days + window) :]
    if len(eval_slice) <= window:
        raise ValueError(f"Need more than {window} rows of returns, got {len(eval_slice)}")

    records: list[dict[str, object]] = []
    for t in range(window, len(eval_slice)):
        train_window = eval_slice.iloc[t - window : t]
        realized_ret = float(eval_slice.iloc[t].to_numpy() @ w)
        row: dict[str, object] = {
            "date": eval_slice.index[t],
            "actual_return": realized_ret,
        }

        for conf in confidence_levels:
            pct = int(round(conf * 100))
            hist_v = historical_var(train_window, weights, confidence=conf, horizon=1)["VaR"]
            param_v = parametric_var(train_window, weights, confidence=conf, horizon=1)["VaR"]
            garch_v = garch_var(train_window, weights, confidence=conf, horizon=1)["VaR"]
            mc_v = monte_carlo_var(
                train_window,
                weights,
                confidence=conf,
                horizon=1,
                n_sims=n_sims,
                seed=t,
            )["VaR"]

            row[f"Hist_{pct}_VaR"] = -hist_v
            row[f"Param_{pct}_VaR"] = -param_v
            row[f"GARCH_{pct}_VaR"] = -garch_v
            row[f"MC_{pct}_VaR"] = -mc_v

        records.append(row)

    bt_df = pd.DataFrame(records).set_index("date")
    for conf in confidence_levels:
        pct = int(round(conf * 100))
        for model in ("Hist", "Param", "GARCH", "MC"):
            bt_df[f"{model}_{pct}_violation"] = bt_df["actual_return"] < bt_df[f"{model}_{pct}_VaR"]

    return bt_df