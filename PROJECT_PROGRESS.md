# Project Execution Progress Tracker — Bhopal City Bus Delay (G025 / MP094)

## Overview Status Table

| Stage | Description | Status | Verification Summary |
|---|---|---|---|
| **Stage 1** | Repository Setup, DVC, 7 Data Checks, findings.yaml | **COMPLETED** | Verified SHA-256 (`ee525da2...`), DVC tracked, 7 checks audited by code, findings.yaml updated, 7 tests passed. |
| **Stage 2** | Data Cleaning, Pipeline, MLflow Tracking & Model Registry | **COMPLETED** | 28 duplicates dropped, unit/sentinel/stuck sensor handled. 3 MLflow runs logged, Ridge selected champion (val MAE 1.1107 min), registered v1 with alias `champion`, model.joblib exported, 13 tests passed. |
| **Stage 3** | FastAPI Service, Dockerfile, CI/CD Workflow & Kubernetes YAML | **NOT STARTED** | Assigned to Pranjal Raj (`S24CSEU2546`). |
| **Stage 4** | Monitoring (PSI), Retraining, Promotion Decision & Holdout Preds | **COMPLETED** | PSI computed for 6 numeric features (temp_c most drifted at 3.4924). Group MAE audited (South worst at 11.21 min). v2 retrained on train+later70 (MAE 3.37 min vs 4.97 min v1, 32.09% improvement), promoted to @champion, 250 holdout predictions generated, findings.yaml finalized, 24 tests passed. |

---

## Stage 4 Details
- **Owner**: Yudhishthir Garg (`S24CSEU2560`)
- **Status**: COMPLETED
- **Completed Tasks**:
  - `src/bus_delay/monitoring.py`: Implemented 10-bin quantile Population Stability Index (PSI) with epsilon smoothing; computed drift for all 6 numeric columns (`route_km`, `stops`, `passengers`, `hour`, `temp_c`, `driver_exp_yr`).
  - Identified `temp_c` as `most_drifted_feature` (PSI = 3.4924) due to monsoon seasonal variation.
  - Audited group MAE on `later.csv` across depot zones (`North`: 1.9562 min, `East`: 1.9177 min, `South`: 11.2115 min); identified `South` as `worst_served_group`.
  - Saved monitoring tables to `reports/psi.csv` and `reports/mae_by_group.csv`.
  - `src/bus_delay/retrain.py`: Implemented stable chronological split on `later.csv` (first 70% `later_train` = 210 rows, last 30% `later_check` = 90 rows).
  - Retrained model v2 on pooled `clean_train + later_train` (1210 records).
  - Evaluated on `later_check`: `mae_v1_on_check = 4.9676 min`, `mae_v2_on_check = 3.3736 min` (32.09% improvement, exceeding the >= 10% threshold).
  - Applied promotion rule by code: `decision = promote`; registered v2 in MLflow as Version 2; assigned alias `champion` to Version 2.
  - Exported champion model (v2) to `models/model.joblib`.
  - `src/bus_delay/predict_holdout.py`: Generated 250 predictions without target leakage on `data/raw/holdout_features.csv` saved to `predictions/holdout_predictions.csv`.
  - `src/bus_delay/selfcheck.py`: Automated 12-rubric compliance audit verifying all section A-L deliverables pass.
  - `src/bus_delay/write_findings.py`: Populated `reports/findings.yaml` with genuine, code-derived monitoring metrics, zero unexpected nulls.
  - Added unit test suite in `tests/test_monitoring_and_retraining.py` (all 24 tests in repository passing).
  - Documentation created in `docs/stage_4_summary.md` and `docs/FINAL_VIVA_NOTES.md`.
- **Files Created/Modified**:
  - `src/bus_delay/monitoring.py`
  - `src/bus_delay/retrain.py`
  - `src/bus_delay/predict_holdout.py`
  - `src/bus_delay/selfcheck.py`
  - `src/bus_delay/write_findings.py`
  - `tests/test_monitoring_and_retraining.py`
  - `reports/findings.yaml`
  - `reports/psi.csv`
  - `reports/mae_by_group.csv`
  - `predictions/holdout_predictions.csv`
  - `models/model.joblib`
  - `mlflow.db`
  - `docs/stage_4_summary.md`
  - `docs/FINAL_VIVA_NOTES.md`
  - `PROJECT_PROGRESS.md`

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
