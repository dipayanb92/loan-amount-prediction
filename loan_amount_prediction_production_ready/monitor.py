"""Model monitoring: checks the API's served traffic for feature drift
against the distribution the model was trained on.

This is the "is my model still trustworthy?" check a real deployment
needs, run periodically (daily/weekly) against logs/predictions_log.csv,
which api.py appends to on every /predict and /predict/batch call.

Core idea — Population Stability Index (PSI):
  1. At training time, split each feature's training values into bins
     (deciles here) and record what fraction of training rows fell into
     each bin. That's model/reference_stats.json, already saved.
  2. Take the feature's values from recent live traffic, and sort them
     into those SAME bin edges.
  3. Compare the two proportions, bin by bin. If live traffic is landing
     in very different bins than training data did, the input
     distribution has drifted, the model is now seeing data unlike what
     it learned from, and its accuracy may be silently degrading even
     though nothing "broke."

PSI thresholds (industry convention, the same ones used for credit
scorecards): < 0.1 no meaningful shift, 0.1-0.25 moderate shift (watch
it), > 0.25 significant shift (investigate / consider retraining).

Usage:
    python monitor.py                     # check the real log file
    python monitor.py --simulate-drift    # see what a real alert looks like
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
REFERENCE_PATH = HERE / "model" / "reference_stats.json"
LOG_PATH = HERE / "logs" / "predictions_log.csv"

PSI_MODERATE = 0.10
PSI_SIGNIFICANT = 0.25


def compute_psi(reference_proportions: list[float], bin_edges: list[float], live_values: pd.Series) -> float:
    """PSI = sum over bins of (live% - reference%) * ln(live% / reference%)."""
    live_values = live_values.dropna()
    if len(live_values) == 0:
        return 0.0

    # clip to the training range so points shouldn't fall outside the
    # outer edges; extreme outliers still land in the first/last bin
    edges = np.array(bin_edges)
    counts, _ = np.histogram(live_values.clip(edges[0], edges[-1]), bins=edges)
    live_props = counts / counts.sum()

    ref_props = np.array(reference_proportions)
    # avoid divide-by-zero / log(0): floor tiny proportions
    eps = 1e-4
    ref_props = np.clip(ref_props, eps, None)
    live_props = np.clip(live_props, eps, None)

    psi = np.sum((live_props - ref_props) * np.log(live_props / ref_props))
    return float(psi)


def verdict(psi: float) -> str:
    if psi < PSI_MODERATE:
        return "stable"
    elif psi < PSI_SIGNIFICANT:
        return "MODERATE SHIFT"
    else:
        return "SIGNIFICANT SHIFT"


def run_report(log_df: pd.DataFrame, reference: dict) -> None:
    print(f"Reference period: {reference['meta']['reference_period']} ({reference['meta']['n_rows']} rows)")
    print(f"Live traffic checked: {len(log_df)} logged predictions\n")

    print(f"{'feature':<22}{'PSI':>8}   verdict")
    print("-" * 50)
    any_drift = False
    for col, ref in reference["numeric"].items():
        psi = compute_psi(ref["proportions"], ref["bin_edges"], log_df[col])
        v = verdict(psi)
        if v != "stable":
            any_drift = True
        print(f"{col:<22}{psi:>8.3f}   {v}")

    for col, ref_freqs in reference["categorical"].items():
        live_freqs = log_df[col].value_counts(normalize=True).to_dict()
        categories = sorted(set(ref_freqs) | set(live_freqs))
        ref_props = [ref_freqs.get(c, 1e-4) for c in categories]
        live_props = [live_freqs.get(c, 1e-4) for c in categories]
        eps = 1e-4
        ref_arr = np.clip(ref_props, eps, None)
        live_arr = np.clip(live_props, eps, None)
        psi = float(np.sum((live_arr - ref_arr) * np.log(live_arr / ref_arr)))
        v = verdict(psi)
        if v != "stable":
            any_drift = True
        print(f"{col:<22}{psi:>8.3f}   {v}")

    print()
    predicted = log_df["predicted_loan_amount"]
    ref_target = reference["target"]["loan_amount"]
    print(
        f"Predicted loan_amount: mean={predicted.mean():,.0f} "
        f"(training mean was {ref_target['mean']:,.0f}), "
        f"std={predicted.std():,.0f} (training std was {ref_target['std']:,.0f})"
    )

    print()
    if any_drift:
        print("RESULT: at least one feature has drifted beyond the 'stable' threshold.")
        print("Next step: investigate that feature's recent values, and consider")
        print("retraining once enough new labeled data (actual loan_amount outcomes) exists.")
    else:
        print("RESULT: no feature shows meaningful drift. Model inputs still look like training data.")


def simulate_drift_log(reference: dict, n: int = 500) -> pd.DataFrame:
    """Builds a fake log where annual_income has shifted sharply upward,
    to show what monitor.py reports when drift is real."""
    rng = np.random.default_rng(42)
    ref = reference["numeric"]
    rows = {
        "age": rng.integers(18, 70, n),
        "annual_income": rng.normal(1_400_000, 300_000, n).clip(0),  # shifted far above training range
        "employment_years": rng.uniform(0, 20, n),
        "credit_utilisation": rng.uniform(0, 1, n),
        "debt_to_income": rng.uniform(0, 1, n),
        "enquiries_6m": rng.integers(0, 10, n),
        "past_due_30_count": rng.integers(0, 5, n),
        "home_status": rng.choice(["Own", "Rent", "Mortgage", "Family"], n),
    }
    df = pd.DataFrame(rows)
    df["predicted_loan_amount"] = rng.normal(600_000, 100_000, n)
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--simulate-drift", action="store_true",
        help="Run the report on a synthetic log with a deliberately shifted "
        "annual_income, to see what a real drift alert looks like.",
    )
    args = parser.parse_args()

    with open(REFERENCE_PATH) as f:
        reference = json.load(f)

    if args.simulate_drift:
        print("(Using a SIMULATED log with artificially shifted annual_income, not real traffic)\n")
        log_df = simulate_drift_log(reference)
    else:
        if not LOG_PATH.exists():
            print(f"No prediction log found at {LOG_PATH} yet.")
            print("Send some requests to the API first (POST /predict), then re-run this.")
            print("Or try: python monitor.py --simulate-drift")
            raise SystemExit(0)
        log_df = pd.read_csv(LOG_PATH)

    run_report(log_df, reference)
