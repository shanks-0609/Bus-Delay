# Project Execution Progress Tracker — Bhopal City Bus Delay (G025 / MP094)

## Overview Status Table

| Stage | Description | Status | Verification Summary |
|---|---|---|---|
| **Stage 1** | Repository Setup, DVC, 7 Data Checks, findings.yaml | **COMPLETED** | Verified SHA-256 (`ee525da2...`), DVC tracked, 7 checks audited by code, findings.yaml updated, 7 tests passed. |
| **Stage 2** | Data Cleaning, Pipeline, MLflow Tracking & Model Registry | **COMPLETED** | 28 duplicates dropped, unit/sentinel/stuck sensor handled. 3 MLflow runs logged, Ridge selected champion (val MAE 1.1107 min), registered v1 with alias `champion`, model.joblib exported, 13 tests passed. |
| **Stage 3** | FastAPI Service, Dockerfile, CI/CD Workflow & Kubernetes YAML | **NOT STARTED** | Assigned to Pranjal Raj (`S24CSEU2546`). |
| **Stage 4** | Monitoring (PSI), Retraining, Promotion Decision & Holdout Preds | **NOT STARTED** | Assigned to Yudhishthir Garg (`S24CSEU2560`). |

---

## Stage 2 Details
- **Owner**: Brajraj Mahajan (`S24CSEU2543` / `Braj252`)
- **Status**: COMPLETED
- **Completed Tasks**:
  - `src/bus_delay/cleaning.py`: implemented `clean_train`, `save_clean_train`, `load_clean_train`, and `load_later`.
  - Cleaned data written to `data/processed/train_clean.csv` (1000 clean rows, 28 duplicates dropped, unit mixup corrected, sentinels imputed).
  - `src/bus_delay/features.py`: built unified Scikit-learn Pipeline with `ColumnTransformer` (median imputer, standard scaler, one-hot encoder).
  - `src/bus_delay/train.py`: time-aware chronological validation, tracked 3 candidate models in `mlflow.db` (`sqlite:///mlflow.db`), logged parameters (`data_sha256`, model hyper-parameters) and metrics (`mae_valid`, `mae_later`).
  - Registered model `mp094-bus-delay-model` Version 1 with alias `champion`.
  - Exported champion model to `models/model.joblib`.
  - Updated `reports/findings.yaml` tracking section.
  - Added unit tests in `tests/test_cleaning_and_training.py` (all 13 tests in suite passing).
  - Documentation created in `docs/stage_2_summary.md`.
- **Files Created/Modified**:
  - `src/bus_delay/cleaning.py`
  - `src/bus_delay/features.py`
  - `src/bus_delay/train.py`
  - `tests/test_cleaning_and_training.py`
  - `models/model.joblib`
  - `mlflow.db`
  - `reports/findings.yaml`
  - `docs/stage_2_summary.md`
- **Next Stage**: Stage 3 (FastAPI Service, Dockerfile, CI/CD Workflow & Kubernetes YAML) - Assigned to Pranjal Raj (`S24CSEU2546`).

---

## Stage 1 Details
- **Status**: COMPLETED
- **Completed Tasks**:
  - Directory skeleton created (`data/raw`, `data/processed`, `src/bus_delay`, `app`, `tests`, `models`, `reports`, `predictions`, `docs`, `k8s`, `.github/workflows`).
  - Byte-for-byte SHA-256 verification of `train.csv` (`ee525da2766543884562f343f5dd105c4e2665fc24399e1a249da2e6f39fc8db`).
  - DVC initialized, `data/raw/train.csv.dvc` and `data/raw/later.csv.dvc` generated, local storage configured, `dvc push` completed.
  - Dependencies pinned in `requirements.txt`, configurations loaded via `yaml.safe_load` in `src/bus_delay/config.py`.
  - All 7 checks implemented in `src/bus_delay/data_checks.py`.
  - `reports/findings.yaml` populated directly from code execution.
  - Unit tests in `tests/test_data_checks.py` verified with pytest (7 passing).
  - Detailed evidence documented in `docs/stage_1_evidence.txt` and architectural report written in `docs/stage_1_summary.md`.
- **Files Created/Modified**:
  - `.dvc/`
  - `.gitignore`
  - `params.yaml`
  - `pyproject.toml`
  - `pytest.ini`
  - `requirements.txt`
  - `README.md`
  - `data/raw/train.csv.dvc`
  - `data/raw/later.csv.dvc`
  - `data/raw/holdout_features.csv`
  - `reports/findings.yaml`
  - `src/bus_delay/__init__.py`
  - `src/bus_delay/config.py`
  - `src/bus_delay/data_checks.py`
  - `src/bus_delay/write_findings.py`
  - `tests/test_data_checks.py`
  - `docs/stage_1_evidence.txt`
  - `docs/stage_1_summary.md`
- **Next Stage**: Stage 2 (Data Cleaning, Model Training and MLflow)
