import math
import os
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.constants import PORTFOLIOS
from src.var_models import (
    garch_var,
    historical_var,
    monte_carlo_var,
    parametric_var,
)

ROOT = Path(__file__).resolve().parent.parent
BACKTEST_CSV = ROOT / "reports" / "backtest_summary.csv"

MODEL_DISPATCH = {
    "historical": historical_var,
    "parametric": parametric_var,
    "garch": garch_var,
    "monte_carlo": monte_carlo_var,
}


def _get_model_version() -> str:
    env_sha = os.getenv("GIT_SHA")
    if env_sha:
        return env_sha[:7]
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT
            )
            .decode()
            .strip()
        )
    except Exception:
        return "dev"


STATE: dict = {
    "returns": None,
    "backtest": None,
    "model_version": _get_model_version(),
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    prices = pd.read_csv(ROOT / "data" / "adjusted_closes.csv", index_col=0, parse_dates=True)
    STATE["returns"] = prices.pct_change().dropna()
    if BACKTEST_CSV.exists():
        STATE["backtest"] = pd.read_csv(BACKTEST_CSV)
    yield


app = FastAPI(
    title="Portfolio VaR & Stress Testing API",
    version=STATE["model_version"],
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    weights: dict[str, float]
    model: Literal["historical", "parametric", "garch", "monte_carlo"] = "garch"
    confidence: float = Field(default=0.99, gt=0.0, lt=1.0)
    horizon: int = Field(default=1, ge=1, le=30)
    lookback_days: int = Field(default=250, ge=60)
    seed: int = 42

    @field_validator("weights")
    @classmethod
    def check_weights_sum(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            raise ValueError("weights cannot be empty")
        total = sum(v.values())
        if not math.isfinite(total) or abs(total - 1.0) > 1e-6:
            raise ValueError(f"Weights must sum to 1.0 (tolerance 1e-6), got {total}")
        return v


class PredictResponse(BaseModel):
    model: str
    var: float
    es: float
    loss_sign_convention: str = "positive_loss"
    model_version: str
    lookback_days: int
    horizon: int
    confidence: float


@app.get("/health")
def health():
    rets: pd.DataFrame | None = STATE["returns"]
    return {
        "status": "ok",
        "model_version": STATE["model_version"],
        "data_start": str(rets.index.min().date()) if rets is not None else None,
        "data_end": str(rets.index.max().date()) if rets is not None else None,
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    rets: pd.DataFrame = STATE["returns"]
    if rets is None:
        raise HTTPException(status_code=503, detail="Returns data not loaded")

    missing = set(rets.columns) - set(req.weights.keys())
    unknown = set(req.weights.keys()) - set(rets.columns)
    if missing or unknown:
        raise HTTPException(
            status_code=422,
            detail=f"Tickers must match {list(rets.columns)}. Missing={list(missing)}, Unknown={list(unknown)}",
        )

    window = rets.tail(req.lookback_days)
    fn = MODEL_DISPATCH[req.model]

    try:
        if req.model == "monte_carlo":
            out = fn(
                window,
                req.weights,
                confidence=req.confidence,
                horizon=req.horizon,
                seed=req.seed,
            )
        else:
            # Note: GARCH refits per request on the trailing lookback window
            out = fn(
                window,
                req.weights,
                confidence=req.confidence,
                horizon=req.horizon,
            )
    except (ValueError, np.linalg.LinAlgError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return PredictResponse(
        model=req.model,
        var=out["VaR"],
        es=out["ES"],
        model_version=STATE["model_version"],
        lookback_days=len(window),
        horizon=req.horizon,
        confidence=req.confidence,
    )


@app.get("/backtest")
def backtest():
    df: pd.DataFrame | None = STATE["backtest"]
    if df is None:
        raise HTTPException(status_code=404, detail="backtest_summary.csv not found")

    rets: pd.DataFrame | None = STATE["returns"]
    return {
        "as_of": str(rets.index.max().date()) if rets is not None else None,
        "model_version": STATE["model_version"],
        "alert_rule": "FAIL/ALERT when Christoffersen CondCov p < 0.05",
        "reference_portfolios": PORTFOLIOS,
        "results": df.to_dict(orient="records"),
    }