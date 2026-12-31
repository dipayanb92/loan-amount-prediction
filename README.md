# Loan Amount Prediction

## Problem

Predict `loan_amount`, the amount a loan applicant will be approved for,
from the information available in their credit application. A lender
could use this to sanity-check manually underwritten amounts, flag
applications where the requested amount looks out of line with the
applicant's profile, or pre-fill an expected amount before a human
underwriter reviews the file. Getting this wrong in either direction has a
real cost: underestimating pushes good customers to a competitor;
overestimating approves more than the lender's risk appetite allows.

## Data

`credit_applications.csv`: 30,000 credit applications, Jan 2025 to Dec
2025, 13 columns (applicant demographics, credit history, loan outcome).
Missing values only in `annual_income` (907 rows) and `employment_years`
(1,830 rows); no duplicates.

Two columns, `default_12m` and `collection_calls`, are excluded from the
inputs even though they correlate with the target almost identically with
or without them (R² moves from ~0.514 to ~0.516). They are excluded
anyway because they are only known **after** the loan is granted and the
applicant has had a chance to default, so a real application-time model
can never see them. Using them would be leakage regardless of whether the
score visibly jumps.

## Approach

- **Split**: three ways, not just train/test. The last calendar month
  (Dec 2025) is held out entirely as an out-of-time (OOT) sample, the
  remaining 11 months are split 80/20 into train/test. This mirrors how
  the model will actually be used, scored on applications it has never
  seen, from a month it has never seen.
- **Baseline**: predict the training-set mean loan amount for every row,
  as a sanity floor every real model must beat.
- **Models tried**: plain Linear Regression, Ridge and Lasso (both with
  cross-validated alpha), Random Forest, and XGBoost (small, RAM-conscious
  grids on both tree models).
- **Model chosen**: **Ridge regression**. It ties with plain Linear and
  Lasso on every metric, and beats both tree models, while being the
  simplest and most interpretable of the three. `annual_income` is, by a
  wide margin, the dominant signal; every other feature contributes very
  little.
- **Rejected**: a log-transformed target. It looked reasonable on paper
  but produced catastrophic over-predictions (up to ~8.7M vs. a real max
  loan of 3.2M) on the highest-income applicants, a textbook case of
  `expm1` amplifying errors asymmetrically in log space. Documented as a
  deliberate negative finding, not silently dropped.

## Result

Final production pipeline (Ridge, refit on all in-time data: train+test
combined), evaluated on three samples:

| Sample                              | n      | MAE      | RMSE     | R²    |
|---------------------------------------|-------:|---------:|---------:|------:|
| Train (fit data)                       | 27,469 | 118,754  | 157,163  | 0.513 |
| Test (held out, same 11 months)        | 5,494  | 119,303  | 157,539  | 0.497 |
| Out-of-time (entire unseen Dec 2025)   | 2,531  | 117,051  | 153,078  | 0.498 |

Test and OOT land close together, OOT is even marginally better, which is
a reassuring sign: no evidence of performance dropping on genuinely future
data.

Error is not uniform across applicants: relative error stays flat at
roughly 38-40% across every income band, but since loan amounts scale
with income, the *absolute* dollar error is far larger for high-income
applicants. The worst individual errors are concentrated in the
"Highest" income band specifically.

## Limits

- ~38-40% relative error is informative, not precise, this model should
  support a human underwriter's decision, not replace it.
- Accuracy is worst exactly where dollar amounts are largest (high-income
  applicants), which is also where a wrong prediction costs the most.
- Only 12 months of data and one calendar year; genuine seasonal or
  macroeconomic drift beyond that window is untested.
- `annual_income` and `employment_years` have real missingness (3-6% of
  rows); the pipeline imputes with the training median, which is simple
  but not necessarily realistic for every applicant.

## Next step

- Monitor live relative error by income band after deployment, and
  re-validate the OOT gap monthly as new months of data arrive, a growing
  gap would be the first sign of drift.
- Investigate whether a model that predicts percentage of requested
  amount approved, rather than the raw dollar amount, better separates
  the signal from income scale.
- Revisit tree models with a larger, better-tuned grid if more memory
  becomes available; the small RAM-conscious grids used here may be
  under-selling Random Forest/XGBoost's real ceiling.

## Where things are

- `regression_v1.ipynb` — my own hands-on working notebook, built step by
  step while learning each concept.
- `regression_final.ipynb` — the same project, consolidated into one
  clean, well-structured, fully-executed notebook with every test and
  interpretation.
- `loan_amount_prediction_production_ready/` — the deployable version:
  a FastAPI service, the saved model, tests, and a Dockerfile. See its
  own README for how to run and deploy it.
