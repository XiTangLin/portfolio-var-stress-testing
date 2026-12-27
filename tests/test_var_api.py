import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.main import STATE, app
from src.var_models import (
    garch_var,
    historical_var,
    monte_carlo_var,
    parametric_var,
)

TICKERS = ["SPY", "IWM", "LQD", "HYG", "IEF", "GLD"]
WEIGHTS = {
    "SPY": 0.45,
    "IWM": 0.25,
    "LQD": 0.10,
    "HYG": 0.10,
    "IEF": 0.05,
    "GLD": 0.05,
}


@pytest.fixture
def sample_returns() -> pd.DataFrame:
    rng = np.random.default_rng(123)
    dates = pd.bdate_range("2024-01-01", periods=260)
    data = rng.normal(loc=0.0003, scale=0.012, size=(260, len(TICKERS)))
    return pd.DataFrame(data, index=dates, columns=TICKERS)


@pytest.fixture
def client(sample_returns: pd.DataFrame) -> TestClient:
    STATE["returns"] = sample_returns
    return TestClient(app)


# 1. NaN returns raise ValueError
def test_nan_returns_raise_value_error(sample_returns: pd.DataFrame):
    bad = sample_returns.copy()
    bad.iloc[10, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        historical_var(bad, WEIGHTS)


# 2. Returns <= -1.0 (zero/negative price implication) raise ValueError
def test_non_positive_price_return_raises_value_error(sample_returns: pd.DataFrame):
    bad = sample_returns.copy()
    bad.iloc[5, 1] = -1.0
    with pytest.raises(ValueError, match="-1.0"):
        monte_carlo_var(bad, WEIGHTS)


# 3. 99% VaR is strictly more extreme than 95% VaR (positive-loss convention)
@pytest.mark.parametrize("fn", [historical_var, parametric_var, monte_carlo_var, garch_var])
def test_var_confidence_monotonicity(sample_returns: pd.DataFrame, fn):
    var_95 = fn(sample_returns, WEIGHTS, confidence=0.95)["VaR"]
    var_99 = fn(sample_returns, WEIGHTS, confidence=0.99)["VaR"]
    assert var_99 > var_95


# 4. ES >= VaR across all 4 models (positive-loss convention)
@pytest.mark.parametrize("fn", [historical_var, parametric_var, monte_carlo_var, garch_var])
def test_es_at_least_var(sample_returns: pd.DataFrame, fn):
    res = fn(sample_returns, WEIGHTS, confidence=0.99)
    assert res["ES"] >= res["VaR"]


# 5. Parity test: API returns exact same VaR & ES as calling src/ directly
@pytest.mark.parametrize(
    "model_name,fn",
    [
        ("historical", historical_var),
        ("parametric", parametric_var),
        ("monte_carlo", monte_carlo_var),
        ("garch", garch_var),
    ],
)
def test_api_parity_with_src(client: TestClient, sample_returns: pd.DataFrame, model_name, fn):
    lookback = 250
    window = sample_returns.tail(lookback)
    expected = (
        fn(window, WEIGHTS, confidence=0.99, horizon=1, seed=42)
        if model_name == "monte_carlo"
        else fn(window, WEIGHTS, confidence=0.99, horizon=1)
    )

    resp = client.post(
        "/predict",
        json={
            "weights": WEIGHTS,
            "model": model_name,
            "confidence": 0.99,
            "horizon": 1,
            "lookback_days": lookback,
            "seed": 42,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert np.isclose(body["var"], expected["VaR"], atol=1e-9)
    assert np.isclose(body["es"], expected["ES"], atol=1e-9)


# 6. Happy-path API response schema
def test_predict_happy_path(client: TestClient):
    resp = client.post(
        "/predict",
        json={"weights": WEIGHTS, "model": "parametric", "confidence": 0.95},
    )
    assert resp.status_code == 200
    data = resp.json()
    for key in ("model", "var", "es", "loss_sign_convention", "model_version"):
        assert key in data


# 7. Validation guard: bad weights return HTTP 422
def test_predict_bad_weights_returns_422(client: TestClient):
    bad_weights = dict(WEIGHTS)
    bad_weights["SPY"] = 0.65  # sums to 1.20
    resp = client.post("/predict", json={"weights": bad_weights, "model": "historical"})
    assert resp.status_code == 422