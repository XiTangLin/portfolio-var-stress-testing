"""Run rolling 250-day out-of-sample VaR backtest across portfolios and models.

Usage:
    python -m src.run_rolling_backtest
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


from src.backtesting import run_all_backtest_metrics, run_rolling_backtest
from src.constants import (
    BACKTEST_CONFIDENCE_LEVELS,
    BACKTEST_TEST_DAYS,
    BACKTEST_WINDOW,
    OUTPUT_DIR,
    PORTFOLIOS,
)
from src.data_loader import compute_returns, fetch_adjusted_closes

MODELS: tuple[str, ...] = ("Hist", "Param", "GARCH", "MC")


def plot_backtest(bt_df: pd.DataFrame, portfolio_name: str, confidence: float = 0.99) -> Path:
    """Save a diagnostic chart of realized daily returns vs. Static & GARCH VaR."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pct = int(round(confidence * 100))
    slug = portfolio_name.lower().split()[0]
    out_path = OUTPUT_DIR / f"backtest_{slug}_{pct}.png"

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(bt_df.index, bt_df["actual_return"], color="steelblue", alpha=0.45, lw=0.8, label="Daily Return")
    ax.plot(bt_df.index, bt_df[f"Param_{pct}_VaR"], color="purple", lw=1.1, linestyle="--", label="Static Parametric VaR")
    ax.plot(bt_df.index, bt_df[f"GARCH_{pct}_VaR"], color="darkgreen", lw=1.2, label="GARCH(1,1)-t VaR")

    param_breaches = bt_df[bt_df[f"Param_{pct}_violation"]]
    garch_breaches = bt_df[bt_df[f"GARCH_{pct}_violation"]]

    ax.scatter(param_breaches.index, param_breaches["actual_return"], color="crimson", s=24, zorder=5, label="Param Breaches")
    ax.scatter(garch_breaches.index, garch_breaches["actual_return"], color="darkorange", marker="x", s=34, zorder=6, label="GARCH Breaches")

    ax.set_title(f"{portfolio_name} — Rolling {pct}% 1-Day VaR Backtest ({BACKTEST_WINDOW}d Window)")
    ax.set_ylabel("Daily Return")
    ax.legend(loc="lower left", ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    prices = fetch_adjusted_closes()
    returns = compute_returns(prices, method="simple")

    summary_rows: list[dict[str, object]] = []

    for port_name, weights in PORTFOLIOS.items():
        print(f"Running {BACKTEST_WINDOW}-day rolling backtest for {port_name}...")
        bt_df = run_rolling_backtest(
            returns,
            weights,
            window=BACKTEST_WINDOW,
            test_days=BACKTEST_TEST_DAYS,
            confidence_levels=BACKTEST_CONFIDENCE_LEVELS,
        )

        for conf in BACKTEST_CONFIDENCE_LEVELS:
            pct = int(round(conf * 100))
            chart_path = plot_backtest(bt_df, port_name, confidence=conf)
            print(f"Saved chart -> {chart_path}")

            for model in MODELS:
                metrics = run_all_backtest_metrics(bt_df[f"{model}_{pct}_violation"], confidence=conf)
                summary_rows.append({
                    "Portfolio": port_name,
                    "Conf": f"{pct}%",
                    "Model": model,
                    "Breaches": metrics["Breaches"],
                    "Expected": metrics["Expected"],
                    "Rate": f"{metrics['Actual Rate']:.2%}",
                    "Kupiec p": f"{metrics['Kupiec p']:.3f}" if pd.notna(metrics["Kupiec p"]) else "N/A",
                    "Indep p": f"{metrics['Indep p']:.3f}" if pd.notna(metrics["Indep p"]) else "N/A",
                    "CondCov p": f"{metrics['CondCov p']:.3f}" if pd.notna(metrics["CondCov p"]) else "N/A",
                    "Pass": "PASS" if metrics["Pass (5%)"] else "FAIL",
                })

    summary_df = pd.DataFrame(summary_rows)
    print(f"\nOut-of-Sample Backtest Summary ({BACKTEST_TEST_DAYS} days, {BACKTEST_WINDOW}d rolling window):")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(OUTPUT_DIR.parent / "backtest_summary.csv", index=False)


if __name__ == "__main__":
    main()