from pathlib import Path
import numpy as np
import pandas as pd

TICKERS = ["SPY", "IWM", "LQD", "HYG", "IEF", "GLD"]
OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "adjusted_closes.csv"


def main() -> None:
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-05-01", periods=400)
    # Daily drift & vol roughly scaled to each ETF class
    mu = np.array([0.0004, 0.0004, 0.0002, 0.0003, 0.00015, 0.00025])
    sigma = np.array([0.011, 0.014, 0.005, 0.007, 0.005, 0.009])

    rets = rng.normal(loc=mu, scale=sigma, size=(len(dates), len(TICKERS)))
    prices = 100.0 * np.cumprod(1.0 + rets, axis=0)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(prices, index=dates, columns=TICKERS)
    df.index.name = "Date"
    df.to_csv(OUT_PATH)
    print(f"Wrote synthetic sample data ({len(df)} rows) to {OUT_PATH}")


if __name__ == "__main__":
    main()