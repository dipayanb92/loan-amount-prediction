"""Production API for the loan_amount regression model.

Serves the Ridge pipeline trained in
01_Machine_Learning/Regression/regression_final.ipynb as a small,
self-contained HTTP service. This folder is deliberately independent of
the notebook, the uv learning environment, and any path specific to one
machine — the model file travels with this folder (./model/), and the
only configuration needed is the MODEL_PATH environment variable, which
already defaults to the right place.

Run it locally:
    pip install -r requirements.txt
    uvicorn api:app --reload --port 8000

Then open http://127.0.0.1:8000/docs for interactive API docs, or:

    curl -X POST http://127.0.0.1:8000/predict \\
      -H "Content-Type: application/json" \\
      -d '{"age": 36, "annual_income": 472500, "employment_years": 0.6,
           "credit_utilisation": 0.291, "debt_to_income": 0.128,
           "enquiries_6m": 2, "past_due_30_count": 0, "home_status": "Own"}'
"""
import csv
import os
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Resolved relative to THIS file, not the current working directory or the
# user's home folder — so this folder can be copied anywhere (another
# machine, a Docker image, a cloud server) and still find its model.
DEFAULT_MODEL_PATH = Path(__file__).parent / "model" / "loan_amount_ridge_pipeline.joblib"
MODEL_PATH = Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))

# Every served prediction is appended here: timestamp, inputs, and the
# prediction itself. monitor.py reads this file to check for feature
# drift against the training-time reference distribution. In a real
# deployment this would go to a database or a logging service instead of
# a local file, but the shape of what gets recorded is the same.
DEFAULT_LOG_PATH = Path(__file__).parent / "logs" / "predictions_log.csv"
LOG_PATH = Path(os.environ.get("PREDICTION_LOG_PATH", DEFAULT_LOG_PATH))

model_bundle: dict = {}


def _log_predictions(applicants_df: pd.DataFrame, predictions: list[float]) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    is_new_file = not LOG_PATH.exists()
    with open(LOG_PATH, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new_file:
            writer.writerow(["timestamp", *applicants_df.columns, "predicted_loan_amount"])
        now = datetime.now(timezone.utc).isoformat()
        for (_, row), pred in zip(applicants_df.iterrows(), predictions):
            writer.writerow([now, *row.tolist(), pred])


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not MODEL_PATH.exists():
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. "
            "Make sure model/loan_amount_ridge_pipeline.joblib is present "
            "in this folder, or set the MODEL_PATH environment variable."
        )
    model_bundle["data"] = joblib.load(MODEL_PATH)
    yield
    model_bundle.clear()


app = FastAPI(
    title="Loan Amount Prediction API",
    description="Predicts the likely loan amount for a credit application, "
    "using only information available at the time of application.",
    version="1.0.0",
    lifespan=lifespan,
)


class LoanApplication(BaseModel):
    """One applicant's details, exactly as available at application time."""

    age: int = Field(..., ge=18, le=100, description="Applicant age in years")
    annual_income: float | None = Field(None, ge=0, description="Annual income; omit/null if unknown")
    employment_years: float | None = Field(
        None, ge=0, le=60, description="Years in current employment; omit/null if unknown"
    )
    credit_utilisation: float = Field(..., ge=0, le=1.5, description="Fraction of available credit in use")
    debt_to_income: float = Field(..., ge=0, le=2.0, description="Existing debt payments as a fraction of income")
    enquiries_6m: int = Field(..., ge=0, le=50, description="Credit enquiries in the last 6 months")
    past_due_30_count: int = Field(..., ge=0, le=50, description="Number of 30+ day past-due events on record")
    home_status: Literal["Own", "Rent", "Mortgage", "Family"] = Field(
        ..., description="Applicant's home ownership status"
    )

    model_config = {
        "json_schema_extra": {
            "example": {
                "age": 36,
                "annual_income": 472500.0,
                "employment_years": 0.6,
                "credit_utilisation": 0.291,
                "debt_to_income": 0.128,
                "enquiries_6m": 2,
                "past_due_30_count": 0,
                "home_status": "Own",
            }
        }
    }


class LoanPrediction(BaseModel):
    predicted_loan_amount: float


class LoanBatchRequest(BaseModel):
    applicants: list[LoanApplication]


class LoanBatchPrediction(BaseModel):
    predictions: list[float]


def _predict(applicants_df: pd.DataFrame) -> list[float]:
    bundle = model_bundle["data"]
    pipeline = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]
    preds = pipeline.predict(applicants_df[feature_cols])
    return [max(0.0, float(p)) for p in preds]  # loan amounts are never negative


@app.get("/health")
def health() -> dict:
    """Liveness/readiness check — also reports what the model was trained on."""
    if "data" not in model_bundle:
        raise HTTPException(status_code=503, detail="Model not loaded")
    bundle = model_bundle["data"]
    return {
        "status": "ok",
        "trained_on": bundle["trained_on"],
        "feature_cols": bundle["feature_cols"],
        "leaky_cols_excluded": bundle["leaky_cols_excluded"],
    }


@app.post("/predict", response_model=LoanPrediction)
def predict(applicant: LoanApplication) -> LoanPrediction:
    """Predict the loan amount for a single applicant."""
    df = pd.DataFrame([applicant.model_dump()])
    predictions = _predict(df)
    _log_predictions(df, predictions)
    return LoanPrediction(predicted_loan_amount=predictions[0])


@app.post("/predict/batch", response_model=LoanBatchPrediction)
def predict_batch(request: LoanBatchRequest) -> LoanBatchPrediction:
    """Predict loan amounts for a list of applicants in one call."""
    if not request.applicants:
        raise HTTPException(status_code=400, detail="applicants list is empty")
    df = pd.DataFrame([a.model_dump() for a in request.applicants])
    predictions = _predict(df)
    _log_predictions(df, predictions)
    return LoanBatchPrediction(predictions=predictions)
