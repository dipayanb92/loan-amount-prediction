# Loan Amount Prediction — Production Ready

A small, self-contained HTTP service that serves the Ridge regression model
trained in `../regression_final.ipynb`. This folder has everything it
needs to run on its own: the fitted model, the serving code, its minimal
dependencies, and a container definition. It does not need the notebook,
the `uv`/learning environment, or any path specific to this Mac.

## What's in here

| File                   | What it's for |
|-------------------------|---------------|
| `api.py`                 | The FastAPI service: loads the model once at startup, exposes `/health`, `/predict`, `/predict/batch`. |
| `model/loan_amount_ridge_pipeline.joblib` | The trained model (preprocessing + Ridge regression) as one file. |
| `model/reference_stats.json` | The training data's feature distribution (decile bins per numeric feature, category frequencies), used by `monitor.py` to detect drift. |
| `requirements.txt`        | Exact package versions needed to **run** the API. |
| `requirements-dev.txt`    | The above, plus one extra package needed only to **run the tests**. |
| `test_api.py`             | Automated checks: health check, a normal prediction, missing-income handling, invalid input rejected, batch predictions. |
| `monitor.py`              | Model monitoring: computes PSI (Population Stability Index) per feature between training data and live traffic, to catch drift before accuracy silently degrades. |
| `logs/predictions_log.csv` | Every request the API has served (inputs + prediction + timestamp), created automatically the first time `/predict` or `/predict/batch` is called. This is what `monitor.py` reads. |
| `Dockerfile`              | Builds a container image that runs the API, so it can deploy the same way on any machine or cloud provider. |
| `.dockerignore`           | Files Docker shouldn't copy into the image. |

## Monitoring for drift

```bash
python monitor.py                  # checks logs/predictions_log.csv against training data
python monitor.py --simulate-drift # see what a real drift alert looks like, no live traffic needed
```

Every served prediction's inputs get logged. `monitor.py` bins each numeric
feature into the same deciles the training data was split into, compares
live traffic's bin proportions to training's, and reports a PSI (Population
Stability Index) per feature:
- **PSI < 0.10** — stable, no action needed.
- **0.10 to 0.25** — moderate shift, worth watching.
- **PSI > 0.25** — significant shift, investigate and consider retraining.

This is the same PSI concept used for credit scorecard monitoring in
industry. Run it on a schedule (daily/weekly cron) against real traffic
once this is actually deployed.

## Run it directly on your Mac (no Docker)

```bash
cd loan_amount_prediction_production_ready
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn api:app --reload --port 8000
```

Then open `http://127.0.0.1:8000/docs` in a browser for interactive docs,
or send a request from another terminal:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"age": 36, "annual_income": 472500, "employment_years": 0.6,
       "credit_utilisation": 0.291, "debt_to_income": 0.128,
       "enquiries_6m": 2, "past_due_30_count": 0, "home_status": "Own"}'
```

Stop the server with **Ctrl+C**. Leave the virtual environment with `deactivate`.

## Run the automated tests

```bash
source .venv/bin/activate
pip install -r requirements-dev.txt
python test_api.py
```

## Run it in Docker (closer to how a real deployment works)

```bash
docker build -t loan-amount-api .
docker run -d --name loan-api -p 8000:8000 loan-amount-api
curl http://127.0.0.1:8000/health
docker stop loan-api && docker rm loan-api
```

`docker build` packages the API, its dependencies, and the model file into
one image. `docker run` starts a container from that image, with
`-p 8000:8000` mapping the container's port 8000 to your Mac's port 8000.
`docker stop`/`docker rm` shut it down and remove the container
afterward (the image itself stays, so starting it again is instant).

## Deploying this to a real server

Any host that can run a Docker container can run this folder as-is:
build the image, push it to a registry (e.g. Docker Hub), and point a
cloud provider (Render, Railway, Fly.io, an EC2/VM instance, etc.) at
that image. None of them need access to this Mac, the notebook, or the
`uv` environment, only this folder's contents.
