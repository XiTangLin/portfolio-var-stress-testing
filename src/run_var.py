import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data_loader import fetch_adjusted_closes, compute_returns
from src.var_models import historical_var, parametric_var, monte_carlo_var, garch_var

# Get Constants
from src.constants import LOOKBACK_DAYS, PORTFOLIOS

def run_comparison() -> pd.DataFrame:
    prices = fetch_adjusted_closes()
    returns = compute_returns(prices, method="simple").tail(LOOKBACK_DAYS)

    print(
        f"5-Year Lookback Window: {returns.index.min().date()} to "
        f"{returns.index.max().date()} ({len(returns)} trading days)\n"
    )

    rows = []
    for port_name, weights in PORTFOLIOS.items():
        for horizon in (1, 10):
            for conf in (0.95, 0.99):
                hist = historical_var(returns, weights, confidence=conf, horizon=horizon)
                param = parametric_var(returns, weights, confidence=conf, horizon=horizon)
                garch = garch_var(returns, weights, confidence=conf, horizon=horizon)
                mc = monte_carlo_var(returns, weights, confidence=conf, horizon=horizon)

                rows.append({
                    "Portfolio": port_name,
                    "Horizon": f"{horizon}D",
                    "Conf": f"{int(conf * 100)}%",
                    "Hist VaR": f"{hist['VaR']:.2%}",
                    "Param VaR": f"{param['VaR']:.2%}",
                    "GARCH VaR": f"{garch['VaR']:.2%}",
                    "MC VaR": f"{mc['VaR']:.2%}",
                    "Hist ES": f"{hist['ES']:.2%}",
                })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    summary_df = run_comparison()
    print(summary_df.to_string(index=False))