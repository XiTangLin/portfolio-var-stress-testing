from pathlib import Path

# Data Downloading
DEFAULT_TICKERS: list[str] = ["SPY", "IWM", "LQD", "HYG", "IEF", "GLD"]
DEFAULT_START_DATE: str = "2007-04-11"
DEFAULT_END_DATE: str = "2026-12-11"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CACHE_PATH = PROJECT_ROOT / "data" / "adjusted_closes.csv"

# Data Inspection
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures"

# VaR Calculation
LOOKBACK_DAYS = 252 * 5  # ~5 years (1,260 trading days)

PORTFOLIOS: dict[str, dict[str, float]] = {
    "Growth (70/30)": {
        "SPY": 0.40,
        "IWM": 0.20,
        "HYG": 0.10,
        "LQD": 0.10,
        "IEF": 0.10,
        "GLD": 0.10,
    },
    "Conservative (25/75)": {
        "SPY": 0.15,
        "IWM": 0.10,
        "HYG": 0.05,
        "LQD": 0.25,
        "IEF": 0.30,
        "GLD": 0.15,
    },
}

# Backtesting
BACKTEST_WINDOW = 250
BACKTEST_TEST_DAYS = 252 * 5
BACKTEST_CONFIDENCE_LEVELS: tuple[float, ...] = (0.95, 0.99)

# Stress Testing (Historical Replay Windows)
STRESS_SCENARIOS: dict[str, tuple[str, str]] = {
    "2008 Global Financial Crisis": ("2008-09-02", "2009-03-09"),
    "2020 COVID Liquidity Crash": ("2020-02-19", "2020-03-23"),
    "2022 Inflation & Rate Shock": ("2022-01-03", "2022-10-14"),
}