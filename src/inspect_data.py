import sys
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import fetch_adjusted_closes, compute_returns

# Get Constants
from src.constants import OUTPUT_DIR

def inspect_data(prices: pd.DataFrame, returns: pd.DataFrame) -> None:
    print("=" * 60)
    print("1. SHAPE & DATE RANGE")
    print("=" * 60)
    print(f"Prices shape : {prices.shape}")
    print(f"Returns shape: {returns.shape}")
    print(f"Date range   : {prices.index.min().date()} to {prices.index.max().date()}\n")

    print("=" * 60)
    print("2. MISSING VALUES & FIRST VALID DATE")
    print("=" * 60)
    missing_summary = pd.DataFrame({
        "missing_prices": prices.isna().sum(),
        "missing_returns": returns.isna().sum(),
        "first_valid_date": prices.apply(lambda s: s.first_valid_index().date()),
    })
    print(missing_summary, "\n")

    print("=" * 60)
    print("3. RETURN SUMMARY STATS (WITH SKEWNESS & EXCESS KURTOSIS)")
    print("=" * 60)
    stats = returns.describe().T[["mean", "std", "min", "50%", "max"]]
    stats["skew"] = returns.skew()
    stats["excess_kurtosis"] = returns.kurt()  # > 0 indicates heavier tails than Normal
    print(stats.round(4), "\n")

    print("=" * 60)
    print("4. WORST SINGLE-DAY RETURN PER ASSET")
    print("=" * 60)
    worst_days = pd.DataFrame({
        "worst_date": returns.idxmin().dt.date,
        "worst_return": returns.min(),
    })
    print(worst_days.round(4), "\n")

    print("=" * 60)
    print("5. RETURN CORRELATION MATRIX")
    print("=" * 60)
    print(returns.corr().round(3), "\n")


def save_plots(prices: pd.DataFrame, returns: pd.DataFrame) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Plot 1: Normalized prices (rebased to 100) for visual trend & shock inspection
    normalized = prices.div(prices.bfill().iloc[0]).mul(100)
    ax = normalized.plot(figsize=(11, 5), linewidth=1.2, title="Normalized Adjusted Close Prices (Start = 100)")
    ax.set_ylabel("Normalized Price")
    ax.set_xlabel("")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    price_plot_path = OUTPUT_DIR / "normalized_prices.png"
    plt.savefig(price_plot_path, dpi=150)
    plt.close()

    # Plot 2: Return histograms to inspect symmetry and tail thickness
    axes = returns.hist(bins=50, figsize=(11, 7), edgecolor="black", alpha=0.75)
    for ax in axes.flatten():
        ax.axvline(0, color="red", linestyle="--", linewidth=0.9)
    plt.suptitle("Daily Return Distributions", y=1.02)
    plt.tight_layout()
    hist_plot_path = OUTPUT_DIR / "return_histograms.png"
    plt.savefig(hist_plot_path, dpi=150)
    plt.close()

    print(f"Saved plots to:\n  - {price_plot_path}\n  - {hist_plot_path}")


if __name__ == "__main__":
    prices = fetch_adjusted_closes()
    returns = compute_returns(prices)

    inspect_data(prices, returns)
    save_plots(prices, returns)