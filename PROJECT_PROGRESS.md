# Project Execution Progress Tracker — Bhopal City Bus Delay (G025 / MP094)

## Overview Status Table

| Stage | Description | Status | Verification Summary |
|---|---|---|---|
| **Stage 1** | Repository Setup, DVC, 7 Data Checks, findings.yaml | **COMPLETED** | Verified SHA-256 (`ee525da2...`), DVC tracked, 7 checks audited by code, findings.yaml updated, 7 tests passed. |
| **Stage 2** | Data Cleaning, Pipeline, MLflow Tracking & Model Registry | **NOT STARTED** | Prepared in `stage_2_handover/` for Brajraj Mahajan (`S24CSEU2543`) to execute and commit from his GitHub account. |
| **Stage 3** | FastAPI Service, Dockerfile, CI/CD Workflow & Kubernetes YAML | **NOT STARTED** | Assigned to Pranjal Raj (`S24CSEU2546`). |
| **Stage 4** | Monitoring (PSI), Retraining, Promotion Decision & Holdout Preds | **NOT STARTED** | Assigned to Yudhishthir Garg (`S24CSEU2560`). |

---

## Stage 2 Details
- **Owner**: Brajraj Mahajan (`S24CSEU2543`)
- **Status**: NOT STARTED (Ready in `stage_2_handover/`)
- **Assigned Tasks**:
  - Run data cleaning script (`python -m bus_delay.cleaning`).
  - Implement and run MLflow training (`python -m bus_delay.train`).
  - Register model version 1 with `@champion` alias and export `models/model.joblib`.
  - Run unit tests in `tests/test_cleaning_and_training.py`.
  - Commit all Stage 2 files under own GitHub identity.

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
