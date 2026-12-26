"""Stress-test VaR model effectiveness across historical crisis windows.

Usage:
    python -m src.run_stress_test
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from src.constants import BACKTEST_WINDOW, OUTPUT_DIR, PORTFOLIOS, STRESS_SCENARIOS
from src.data_loader import compute_returns, fetch_adjusted_closes
from src.stress_testing import MODELS, evaluate_var_under_stress


def plot_crisis_var_adaptation(
    bt_df: pd.DataFrame,
    scenario_name: str,
    portfolio_name: str,
    confidence: float = 0.99,
) -> None:
    """Plot realized crisis returns against Static Parametric vs. GARCH 99% VaR."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pct = int(round(confidence * 100))
    scen_slug = scenario_name.lower().split()[0]
    port_slug = portfolio_name.lower().split()[0]
    out_path = OUTPUT_DIR / f"stress_var_{scen_slug}_{port_slug}.png"

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(bt_df.index, bt_df["actual_return"], color="steelblue", lw=1.0, alpha=0.75, label="Daily Return")
    ax.plot(bt_df.index, bt_df[f"Param_{pct}_VaR"], color="purple", lw=1.3, linestyle="--", label="Static Parametric VaR")
    ax.plot(bt_df.index, bt_df[f"Hist_{pct}_VaR"], color="gray", lw=1.2, linestyle=":", label="Historical VaR")
    ax.plot(bt_df.index, bt_df[f"GARCH_{pct}_VaR"], color="darkgreen", lw=1.6, label="GARCH(1,1)-t VaR")

    garch_breaches = bt_df[bt_df[f"GARCH_{pct}_violation"]]
    param_breaches = bt_df[bt_df[f"Param_{pct}_violation"]]
    ax.scatter(param_breaches.index, param_breaches["actual_return"], color="crimson", s=26, zorder=5, label="Param Breaches")
    ax.scatter(garch_breaches.index, garch_breaches["actual_return"], color="darkorange", marker="x", s=38, zorder=6, label="GARCH Breaches")

    ax.set_title(f"{scenario_name} ({portfolio_name}) — {pct}% 1-Day VaR Adaptation")
    ax.set_ylabel("Daily Return")
    ax.legend(loc="lower left", ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved chart -> {out_path}")


def main() -> None:
    prices = fetch_adjusted_closes()
    returns = compute_returns(prices, method="simple")

    rows: list[dict[str, object]] = []

    for scenario_name, (start_date, end_date) in STRESS_SCENARIOS.items():
        for port_name, weights in PORTFOLIOS.items():
            res = evaluate_var_under_stress(
                returns,
                weights,
                start_date=start_date,
                end_date=end_date,
                window=BACKTEST_WINDOW,
                confidence=0.99,
            )
            plot_crisis_var_adaptation(res["bt_df"], scenario_name, port_name, confidence=0.99)  # type: ignore[arg-type]

            model_stats: dict[str, dict[str, float | int]] = res["model_stats"]  # type: ignore[assignment]
            for model in MODELS:
                st = model_stats[model]
                rows.append({
                    "Scenario": scenario_name,
                    "Portfolio": port_name,
                    "Model": model,
                    "Pre-1d VaR": f"{st['pre_1d_var']:.2%}",
                    "1d Loss Mult": f"{st['worst_1d_multiple']:.2f}x",
                    "Pre-10d VaR": f"{st['pre_10d_var']:.2%}",
                    "10d Loss Mult": f"{st['worst_10d_multiple']:.2f}x",
                    "Peak 1d VaR": f"{st['peak_1d_var']:.2%}",
                    "Breaches": f"{st['crisis_breaches']}/{res['trading_days']}",
                    "Expected": f"{res['expected_breaches']:.2f}",
                })

    summary_df = pd.DataFrame(rows)
    print("\n=== VaR Model Stress Test (99% Confidence Across Historical Crises) ===")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(OUTPUT_DIR.parent / "stress_var_summary.csv", index=False)


if __name__ == "__main__":
    main()