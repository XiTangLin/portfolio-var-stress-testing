from datetime import date
from pathlib import Path
from typing import Literal, Optional, Sequence

import numpy as np
import pandas as pd
import yfinance as yf

# Get Constants
from src.constants import DEFAULT_CACHE_PATH, DEFAULT_START_DATE, DEFAULT_END_DATE, DEFAULT_TICKERS

# Function to Get Data
def fetch_adjusted_closes(
    tickers: Sequence[str] = DEFAULT_TICKERS,
    start_date: str = DEFAULT_START_DATE,
    end_date: Optional[str] = DEFAULT_END_DATE,
    cache_path: Path | str = DEFAULT_CACHE_PATH,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """
    Fetch adjusted close prices for the given tickers, loading from a local CSV
    cache when available unless force_refresh=True.
    """
    cache_file = Path(cache_path)

    if cache_file.exists() and not force_refresh:
        prices = pd.read_csv(cache_file, index_col=0, parse_dates=True)
        # Ensure requested tickers match cached columns
        if set(tickers).issubset(prices.columns):
            return prices[list(tickers)]

    raw = yf.download(
        tickers=list(tickers),
        start=start_date,
        end=end_date,
        auto_adjust=True,
        progress=False,
    )

    if raw.empty:
        raise ValueError(f"No price data returned for tickers: {list(tickers)}")

    # yfinance returns a MultiIndex when multiple tickers are passed
    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"].copy()
    else:
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})

    prices = prices[list(tickers)].sort_index().dropna(how="any")

    # Save to data/ directory
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache_file)

    return prices

def compute_returns(
    prices: pd.DataFrame,
    method: Literal["simple", "log"] = "simple",
) -> pd.DataFrame:
    """
    Compute daily simple or log returns from a DataFrame of asset prices.
    """
    if method == "simple":
        returns = prices.pct_change()
    elif method == "log":
        returns = np.log(prices / prices.shift(1))
    else:
        raise ValueError(f"Unknown return method '{method}'. Use 'simple' or 'log'.")

    return returns.dropna(how="any")


if __name__ == "__main__":
    prices_df = fetch_adjusted_closes()
    simple_rets = compute_returns(prices_df, method="simple")
    log_rets = compute_returns(prices_df, method="log")

    print(f"Cached prices shape: {prices_df.shape}")
    print(f"Date range: {prices_df.index.min().date()} to {prices_df.index.max().date()}\n")
    print("Latest 5 simple returns:")
    print(simple_rets.tail())