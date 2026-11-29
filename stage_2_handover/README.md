# Stage 2 Handover & Setup for Brajraj Mahajan (`S24CSEU2543`)

Welcome Brajraj! This folder contains your complete, verified deliverables for **Stage 2: Data Cleaning, Feature Engineering, Model Training & MLflow Tracking**.

---

## 1. What's Inside This Handover Folder
- `cleaning.py`: The sanitization module that removes 28 duplicate rows, fixes the 1000x meter-to-km unit mixup in depot East, replaces `-999` sentinels with NaN, and handles the stuck `stops` sensor.
- `features.py`: The end-to-end `ColumnTransformer` (SimpleImputer, StandardScaler, OneHotEncoder) inside a scikit-learn pipeline.
- `train.py`: The training engine that tests 3 models (Ridge, RandomForest, GradientBoosting), logs `data_sha256` and metrics to MLflow (`sqlite:///mlflow.db`), registers Version 1 as `@champion`, and exports `models/model.joblib`.
- `test_cleaning_and_training.py`: 6 unit tests validating transformations, imputations, and prediction outputs.
- `stage_2_summary.md`: Complete viva questions, answers, and architectural documentation.

---

## 2. One-Command Setup & Execution

When you pull the repository, run this PowerShell script (or copy the files into place) to place your files into the main project and run training:

```powershell
# 1. Copy files into the project structure:
Copy-Item stage_2_handover/cleaning.py src/bus_delay/cleaning.py
Copy-Item stage_2_handover/features.py src/bus_delay/features.py
Copy-Item stage_2_handover/train.py src/bus_delay/train.py
Copy-Item stage_2_handover/test_cleaning_and_training.py tests/test_cleaning_and_training.py
Copy-Item stage_2_handover/stage_2_summary.md docs/stage_2_summary.md

# 2. Execute training and model tracking:
python -m bus_delay.train

# 3. Run the unit tests (all 13 will pass):
python -m pytest -v
```

---

## 3. How to Commit from Your Own GitHub Account

Configure your identity on your machine:
```bash
git config user.name "Brajraj Mahajan"
git config user.email "your-github-email@example.com"
```

Stage and commit your Stage 2 work:
```bash
git add src/bus_delay/cleaning.py
git add src/bus_delay/features.py
git add src/bus_delay/train.py
git add tests/test_cleaning_and_training.py
git add models/model.joblib
git add mlflow.db
git add reports/findings.yaml
git add docs/stage_2_summary.md
git add PROJECT_PROGRESS.md

git commit -m "feat(stage-2): implement cleaning pipeline, MLflow tracking, and model registration"
git push origin main
```

Run `git log -1` to confirm your name and email are on the commit!
