# MP125 – City Bus Delay Prediction (Patna)

> An end-to-end Machine Learning and MLOps project for predicting bus arrival delays, covering data quality, model development, experiment tracking, API serving, deployment configuration, monitoring and retraining.

## Group Details

| Item | Details |
|---|---|
| Course | SCSE3040 – MLOps |
| Group ID | G263 |
| Problem ID | MP125 |
| Faculty | Yadit Kumar |
| Batch | 6 |

| Team member | Enrolment number |
|---|---|
| Subham Kumar | S24CSEU0623 |
| Suhani Vij | S24CSEU0567 |
| Karanveer | S24CSEU0644 |
| Mudit Punetha | S24CSEU0597 |

## Project Overview

Patna City Bus Service (a fictional client) wants to estimate how late a bus will reach its final stop using information available when the trip starts. Reliable delay predictions can help passengers plan their journeys and assist depots in managing bus operations.

This project demonstrates the complete machine learning lifecycle through four stages, rather than only training a regression model.

## Problem Statement

Predict **`delay_min`**, the delay in minutes at the final bus stop. The task is regression, evaluated using Mean Absolute Error (MAE).

| Input feature | Description |
|---|---|
| `route_km` | Route length in kilometres |
| `stops` | Number of stops |
| `passengers` | Passengers on board at departure |
| `hour` | Departure hour (24-hour format) |
| `temp_c` | Temperature in Celsius |
| `driver_exp_yr` | Driver experience in years |
| `weather` | clear, rain or fog |
| `depot_zone` | North, South or East |

`record_id` identifies each record and `date` provides temporal information. Neither is among the eight prediction inputs.

## Project Highlights

- Data quality checks covering seven possible data issues.
- DVC dataset versioning and SHA-256 fingerprint verification.
- Reproducible cleaning and regression model evaluation.
- MLflow experiment tracking and registered champion model.
- FastAPI prediction service with Pydantic validation.
- Docker and Kubernetes deployment configuration.
- Automated tests and GitHub Actions CI with pip caching.
- Structured JSON prediction logs.
- PSI drift monitoring and depot-wise performance analysis.
- Retraining and performance-based model promotion.
- Holdout predictions and monitoring visualizations.

## Dataset

| Dataset | Rows | Period | Purpose |
|---|---:|---|---|
| `data/train.csv` | 1,000 | Jan–Jun 2026 | Training and data quality investigation |
| `data/later.csv` | 300 | Jul–Aug 2026 | Monitoring and retraining |
| `data/holdout_features.csv` | 250 | Sep 2026 | Final predictions (unlabelled) |

Training and later-period datasets are tracked through DVC metadata rather than committed as raw CSV files. Holdout features are committed separately. The original training data is fingerprinted to maintain traceability.

**Training SHA-256:** `bd0f491c45e2a1685d72d951309615bf0642b6dac6f1462fe9bb9640b5ca7063`

---

## Stage 1 – Data Investigation and Versioning

### Goal

Identify data quality issues before model development and preserve the original dataset identity.

### Audit findings

| Data issue | Present | Recorded finding |
|---|---|---|
| Leaking column | No | No leaking feature identified |
| Unit mix-up | No | No unit inconsistency identified |
| Sentinel value | Yes | `hour = 9999`, 55 records |
| Duplicate rows | No | No exact duplicate rows identified |
| Stuck sensor | Yes | `driver_exp_yr`, 29 March–19 April 2026 |
| Target typos | Yes | 12 affected target values |
| Category spelling | Yes | Weather labels representing three actual categories |

The structured findings are recorded in `reports/findings.yaml`. Additional verification is documented in `reports/stage1_verification.md`.

### Data versioning

DVC metadata records the original dataset versions. SHA-256 and MD5 checks were used to verify dataset integrity against the recorded fingerprints.

## Stage 2 – Data Cleaning, Model Development and MLflow

### Goal

Prepare reliable training data, evaluate regression models and register the selected model.

### Data preparation

The cleaning workflow addresses invalid sentinel values, the identified stuck-sensor interval, target typos and inconsistent categorical labels. Tests cover text normalization, median handling with missing values and preservation of the input dataframe. A separate column-validation utility checks required dataset fields.

### Model evaluation

Three initial experiment runs recorded the following MAE values (minutes), listed in order of validation performance:

| Experiment run ID (prefix) | Validation MAE | Later-period MAE |
|---|---:|---:|
| `ddd75823` | **1.3891** | **4.5008** |
| `f9779776` | 1.6777 | 4.6287 |
| `d6cd686a` | 1.9970 | 4.9035 |

The best recorded initial run has the lowest validation MAE. These metrics are not final holdout scores.

### MLflow configuration

| Item | Value |
|---|---|
| Experiment | `mp125-bus-delay` |
| Registered model | `mp125-delay-model` |
| Tracking database | `mlflow.db` (SQLite) |
| Best initial run | `ddd75823c6de4e35b3d718883e5d01fd` |
| Model versions | v1 and v2 |
| Current champion | v2 |
| Data tracking | `data_sha256` tag |
| Evaluation metric | MAE |

The recorded MLflow runs include the dataset fingerprint and MAE metrics. Model version 2 was promoted after the Stage 4 comparison.

---

## Stage 3 – API, Containerization, CI and Deployment Configuration

### FastAPI service

The prediction service is implemented in `app/main.py` and loads the saved model at startup.

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | Service and model health status |
| `/predict` | POST | Predict bus delay in minutes |
| `/docs` | GET | Interactive Swagger API documentation |

### Request validation

Pydantic validates numeric ranges and categorical values before inference. The client-specific rules reject stops above 65 and routes shorter than 1.5 km. Invalid requests return HTTP 422.

### Docker and Kubernetes

| Configuration | Value |
|---|---|
| Base image | `python:3.12-slim` |
| Docker image | `mp125-api:1.0` |
| Kubernetes Deployment | `mp125-api` |
| Kubernetes Service | `mp125-svc` |
| Replicas | 2 |
| Container port | 8000 |
| Service port | 80 |
| Readiness probe | `/health`, initial delay 5 seconds |
| Liveness probe | `/health`, initial delay 20 seconds |

### Automated testing and CI

The GitHub Actions workflow installs pinned dependencies using Python 3.12 and runs pytest on pushes and pull requests. Pip caching is enabled.

The final verified local test result was **34 passed**. Tests cover API behavior, invalid inputs, cleaning, required dataset columns and saved-model prediction sanity. GitHub CI also passed.

### Structured logging

Prediction requests produce JSON logs on standard output containing timestamp, inputs, prediction, model version and inference latency in milliseconds.

---

## Stage 4 – Monitoring, Retraining and Holdout Predictions

### Feature drift monitoring

Population Stability Index (PSI) compares cleaned training data against later-period data using numeric feature distributions. The project specification requires ten bins.

| Numeric feature | Recorded PSI |
|---|---:|
| `route_km` | 0.0185 |
| `stops` | **3.3675** |
| `passengers` | 0.0491 |
| `hour` | 0.0481 |
| `temp_c` | 0.0346 |
| `driver_exp_yr` | 0.0213 |

The number of stops shows the greatest recorded distribution shift.

![PSI by numeric feature](reports/figures/psi_by_feature.png)

### Depot-wise performance monitoring

| Depot zone | v1 MAE (minutes) |
|---|---:|
| East | 3.8219 |
| North | **8.9449** |
| South | 3.1934 |

North has the highest recorded prediction error and is therefore the worst-served depot in this evaluation.

![MAE by depot](reports/figures/mae_by_depot.png)

### Retraining and champion promotion

Later-period data is divided chronologically into a 70% retraining portion (210 records) and a 30% evaluation portion (90 records), according to the problem specification. The v2 model uses cleaned training data together with the retraining portion.

| Model | MAE on final evaluation portion |
|---|---:|
| v1 | 4.3113 |
| v2 | **1.8757** |

- Required MAE improvement: 15%.
- Recorded MAE improvement: **56.49%**.
- Promotion decision: **Promote v2**.
- Current MLflow champion: **Version 2**.

Monitoring results are stored in `reports/monitoring.json`.

### Holdout predictions

The champion model produces predictions for all 250 unlabelled holdout records. Output: `predictions/holdout_predictions.csv`.

The file contains exactly `record_id,prediction`, with matching record IDs and no missing predictions. Actual holdout MAE is not available because the true targets are withheld.

---

## Project Architecture

```mermaid
flowchart TD
    A[Original datasets] --> B[Data audit and DVC]
    B --> C[Data cleaning]
    C --> D[Model training and evaluation]
    D --> E[MLflow registry: v1]
    E --> F[Monitoring on later data]
    F --> G[Candidate retraining: v2]
    G --> H{MAE improvement at least 15%?}
    H -->|Yes| I[Promote v2]
    H -->|No| J[Retain v1]
    I --> K[Champion model]
    J --> K
    K --> L[FastAPI prediction service]
    K --> M[Holdout predictions]
    L --> N[Structured JSON logs]
    L --> O[Docker and Kubernetes configuration]
```

## Repository Structure

Selected key files and directories:

```text
mlops-g263-mp125/
├── .dvc/
├── .github/workflows/ci.yml
├── app/
│   ├── main.py
│   └── logging_config.py
├── data/
│   ├── train.csv.dvc
│   ├── later.csv.dvc
│   └── holdout_features.csv
├── k8s/
├── models/
│   ├── model.joblib
│   └── model_v1.joblib
├── predictions/holdout_predictions.csv
├── reports/
│   ├── findings.yaml
│   ├── monitoring.json
│   ├── stage1_verification.md
│   └── figures/
│       ├── psi_by_feature.png
│       └── mae_by_depot.png
├── scripts/run_all.ps1
├── src/mp125/
│   ├── plots.py
│   └── validate.py
├── tests/
├── Dockerfile
├── .dockerignore
├── params.yaml
├── requirements.txt
├── mlflow.db
├── GROUP.md
├── PROBLEM.md
├── STUDENT_HANDBOOK.md
└── README.md
```

## Technology Stack

| Category | Technology |
|---|---|
| Language | Python 3.12 |
| Data processing | Pandas, NumPy |
| Machine learning | Scikit-learn, Joblib |
| Data versioning | DVC |
| Experiment tracking | MLflow, SQLite |
| API | FastAPI, Pydantic, Uvicorn |
| Testing | Pytest, FastAPI TestClient |
| Visualization | Matplotlib |
| Containerization | Docker |
| CI | GitHub Actions |
| Deployment configuration | Kubernetes |
| Configuration and reports | YAML, JSON |
| Version control | Git, GitHub |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/suhani059/mlops-g263-mp125.git
cd mlops-g263-mp125
```

### 2. Create a virtual environment

Windows Command Prompt:

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

### 3. Run the tests

```bash
python -m pytest -q
```

### 4. Start the prediction API

The committed model artifact allows serving without retraining.

```bash
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) or [Health Check](http://127.0.0.1:8000/health).

### Example prediction

Send the following JSON to `POST /predict`:

```json
{
  "route_km": 15.0,
  "stops": 20,
  "passengers": 45,
  "hour": 9,
  "temp_c": 32.0,
  "driver_exp_yr": 5,
  "weather": "rain",
  "depot_zone": "North"
}
```

Recorded response from the live API test:

```json
{
  "prediction": 16.85018140760765,
  "model_version": 2
}
```

The predicted delay is approximately 16.85 minutes.

## Run with Docker

```bash
docker build -t mp125-api:1.0 .
docker run --rm -p 8000:8000 mp125-api:1.0
```

Open `http://127.0.0.1:8000/docs` after the container starts.

## Monitoring Visualizations

To regenerate the plots from the existing monitoring report (Windows CMD):

```bat
set PYTHONPATH=src
python -m mp125.plots
```

## Reproducibility Notes

Raw training and later-period data must be available locally to rerun the training pipeline. The original project datasets should be used; do not substitute unrelated data. The PowerShell script `scripts/run_all.ps1` includes safety checks to avoid overwriting existing outputs and is intended for a fresh workspace. Its full end-to-end execution has not been verified.

## Limitations

- Recorded validation and later-period MAE values are not hidden holdout scores.
- PSI identifies distribution changes but does not by itself establish performance degradation.
- Depot-wise MAE is a group-level diagnostic, not a complete fairness assessment.
- Docker and Kubernetes configuration files are included; live container and cluster deployment have not been verified here.
- Dataset column validation is a standalone utility, not an assertion that every pipeline stage automatically invokes it.

## Future Scope

- Automate scheduled drift checks and alerts.
- Evaluate performance using future labelled trip data.
- Add a graphical monitoring dashboard.
- Validate deployment in a live Kubernetes cluster.
- Investigate the causes of the high North depot prediction error.

## Acknowledgement

This repository was developed as an academic MLOps mini project for SCSE3040, demonstrating an end-to-end machine learning lifecycle for the assigned City Bus Delay problem.
