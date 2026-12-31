"""Production inference script for the loan_amount regression model.

Loads the fitted Ridge pipeline (trained in regression_final.ipynb on all
in-time data, Jan-Nov 2025, evaluated on the Dec 2025 out-of-time sample)
and exposes a single function, predict_loan_amount(), for use by a
production service without needing the notebook.

Usage:
    from predict_loan_amount import predict_loan_amount
    import pandas as pd

    applicants = pd.DataFrame([{
        "age": 36,
        "annual_income": 472500.0,
        "employment_years": 0.6,
        "credit_utilisation": 0.291,
        "debt_to_income": 0.128,
        "enquiries_6m": 2,
        "past_due_30_count": 0,
        "home_status": "Own",
    }])
    predictions = predict_loan_amount(applicants)
"""
from pathlib import Path

import joblib
import pandas as pd

MODEL_PATH = Path.home() / "AI_Development/06_Models/Trained/loan_amount_ridge_pipeline.joblib"

_bundle = None  # lazy-loaded on first call, so importing this file is cheap


def _load_bundle():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def predict_loan_amount(applicants: pd.DataFrame) -> pd.Series:
    """Predict loan_amount for one or more applicants.

    Parameters
    ----------
    applicants : pd.DataFrame
        Must contain the feature columns the model was trained on (see
        bundle["feature_cols"]) — every column EXCEPT loan_amount,
        application_id, app_month, default_12m and collection_calls.
        Missing values in annual_income / employment_years are fine, the
        pipeline imputes them the same way it did during training.

    Returns
    -------
    pd.Series of predicted loan amounts, same index as `applicants`.
    """
    bundle = _load_bundle()
    pipeline = bundle["pipeline"]
    feature_cols = bundle["feature_cols"]

    missing = [c for c in feature_cols if c not in applicants.columns]
    if missing:
        raise ValueError(f"Missing required feature column(s): {missing}")

    preds = pipeline.predict(applicants[feature_cols])
    return pd.Series(preds, index=applicants.index, name="predicted_loan_amount")


if __name__ == "__main__":
    # Quick smoke test using the model's own bundled metadata.
    bundle = _load_bundle()
    print("Loaded model trained on:", bundle["trained_on"])
    print("Expected feature columns:", bundle["feature_cols"])
