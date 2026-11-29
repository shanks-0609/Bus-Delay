# Bhopal City Bus Delay Prediction (MP094) — Group G025

[![CI](https://github.com/placeholder/G025_MP094/actions/workflows/ci.yml/badge.svg)](https://github.com/placeholder/G025_MP094/actions)

## 1. Project Overview

This repository implements the end-to-end MLOps pipeline for **MP094 City Bus Delay (Bhopal)** for **Group G025**.
The client, **Bhopal City Bus Service**, requires predicting the total trip delay in minutes (`delay_min`) at trip departure time to enhance commuter visibility and depot resource scheduling.
This is a regression task evaluated via Mean Absolute Error (MAE).

The complete production lifecycle is built modularly:
- **Version Control & Data Management**: Git, DVC with remote storage, and SHA-256 data validation.
- **Data Quality & Auditing**: Code-driven detection of the 7 data issues and findings generation.
- **Experiment Tracking & Registry**: SQLite-backed MLflow with candidate evaluation and `@champion` alias assignment.
- **Inference Service & Validation**: FastAPI REST API with Pydantic contract checks and stdout structured JSON logging.
- **Containerization & Orchestration**: Reproducible Docker images and Kubernetes manifests with probes.
- **Continuous Monitoring & Retraining**: Population Stability Index (PSI) drift monitoring, subgroup MAE analysis, automated v1/v2 promotion evaluation, and holdout batch prediction.

## 2. Team Members & Module Responsibilities

- **Course**: SCSE3040 MLOps Mini Project
- **Group ID**: G025
- **Problem ID**: MP094
- **Faculty**: Amit Soni
- **Batch**: 68

| Enrolment Number | Name | Primary Role & Contributions | Owned Modules / Components |
|---|---|---|---|
| **S24CSEU2692** | **Shashank Solaiappan** | **Data Engineering, Quality Audits & Pipeline Architecture** | • `src/bus_delay/data_checks.py` (7 Data Issues Auditing)<br>• `src/bus_delay/write_findings.py` (Findings Automation Engine)<br>• `src/bus_delay/config.py` & `params.yaml`<br>• `reports/findings.yaml` (Data Issues Section) |
| **S24CSEU2546** | **Pranjal Raj** | **Data Version Control (DVC) & Cleaning Pipeline** | • DVC setup & local remote caching (`.dvc/`, `*.dvc`)<br>• `src/bus_delay/cleaning.py` (Data sanitization pipeline)<br>• `data/processed/train_clean.csv` generation |
| **S24CSEU2560** | **Yudhishthir Garg** | **Model Engineering, Feature Pipeline & MLflow Registry** | • `src/bus_delay/features.py` (Sklearn ColumnTransformer Pipeline)<br>• `src/bus_delay/train.py` (Candidate model training & evaluation)<br>• MLflow experiment tracking & `@champion` registration (`mlflow.db`) |
| **S24CSEU2543** | **Brajraj Mahajan** | **Quality Assurance, Unit Testing & Stage Documentation** | • `tests/test_data_checks.py` (In-memory verification tests)<br>• `docs/stage_1_summary.md` & `docs/stage_1_evidence.txt`<br>• `PROJECT_PROGRESS.md` & requirements specification |

## 3. Repository Layout

```text
G025_MP094/
├── .github/workflows/ci.yml     # Automated testing workflow
├── .dvc/                        # DVC configuration
├── app/
│   └── main.py                  # FastAPI service with /health and /predict
├── data/
│   ├── raw/                     # Original CSVs (train.csv, later.csv under DVC)
│   └── processed/               # Cleaned data (train_clean.csv)
├── docs/                        # Stage summaries and viva preparation notes
├── k8s/
│   ├── deployment.yaml          # Kubernetes Deployment (2 replicas, probes)
│   └── service.yaml             # Kubernetes Service (port 80 -> 8000)
├── models/
│   └── model.joblib             # Champion model export
├── predictions/
│   └── holdout_predictions.csv  # 250 holdout inferences
├── reports/
│   ├── findings.yaml            # Audited findings and evaluation report
│   ├── psi.csv                  # Drift analysis (PSI per feature)
│   └── mae_by_group.csv         # Group-wise error breakdown
├── src/
│   └── bus_delay/               # Modular Python package
│       ├── __init__.py
│       ├── config.py
│       ├── data_checks.py
│       ├── cleaning.py
│       ├── features.py
│       ├── train.py
│       ├── monitoring.py
│       ├── predict_holdout.py
│       ├── write_findings.py
│       └── selfcheck.py
├── tests/                       # Unit and integration test suite
├── Dockerfile                   # Production container definition
├── params.yaml                  # Project parameters and configuration
├── requirements.txt             # Pinned project dependencies
└── README.md
```

## 4. How to Run

### 4.1 Environment Setup
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 4.2 Data Version Control (DVC)
```bash
# Pull raw data from storage if needed
python -m dvc pull
```

### 4.3 Stage 1: Data Checks & Auditing
```bash
python -m bus_delay.write_findings
```

### 4.4 Stage 2: Data Cleaning & MLflow Training
```bash
python -m bus_delay.train
```

### 4.5 Stage 3: Local API Execution & Verification
```bash
# Run server
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Health check
curl http://localhost:8000/health

# Prediction sample
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"route_km": 15.2, "stops": 20, "passengers": 35, "hour": 8, "temp_c": 28.5, "driver_exp_yr": 5, "weather": "clear", "depot_zone": "North"}'

# Invalid temperature rejection (Rule 1 test: temp_c > 70 -> 422)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"route_km": 15.2, "stops": 20, "passengers": 35, "hour": 8, "temp_c": 75.0, "driver_exp_yr": 5, "weather": "clear", "depot_zone": "North"}'
```

### 4.6 Stage 4: Monitoring, Retraining & Holdout Inference
```bash
python -m bus_delay.monitoring
python -m bus_delay.predict_holdout
python -m bus_delay.selfcheck
```

### 4.7 Running the Test Suite
```bash
pytest -q
```
