# Stage 2 Handover & Commit Instructions for Brajraj Mahajan (`S24CSEU2543`)

Hello Brajraj! This folder contains all tested, verified, and complete files for **Stage 2: Data Cleaning, Feature Engineering, Model Training & MLflow Tracking**.

---

## 1. Files Prepared for Stage 2
- `cleaning.py`: Sanitizes `train.csv` (drops 28 duplicates, corrects East depot `route_km` meters to km by dividing by 1000, replaces `-999` sentinels with NaN, and handles the stuck `stops` sensor).
- `features.py`: Defines the production `ColumnTransformer` (SimpleImputer, StandardScaler, OneHotEncoder) wrapped in a unified scikit-learn `Pipeline`.
- `train.py`: Trains 3 candidate regression models (Ridge, RandomForest, GradientBoosting), logs parameters (`data_sha256`, hyperparameters) and MAE metrics to MLflow (`sqlite:///mlflow.db`), registers Version 1 with the `@champion` alias, and exports `models/model.joblib`.
- `test_cleaning_and_training.py`: Suite of 6 unit tests validating transformations, imputations, and pipeline fit/predict contracts.
- `stage_2_summary.md`: Complete viva questions, answers, and architecture documentation.

---

## 2. Verification Status (All Passing)
```bash
# 1. Run data cleaning and training:
python -m bus_delay.train

# 2. Run test suite:
python -m pytest -v
# Output: 13 passed in 1.87s
```

---

## 3. How You (Brajraj) Can Commit Your Work to the Repo

To ensure your GitHub account shows ownership and commits for Stage 2:

### Step 1: Open Terminal in the Project Directory
```bash
cd Bus-Delay
git pull origin main
```

### Step 2: Set Your Git Credentials
```bash
git config user.name "Brajraj Mahajan"
git config user.email "your-github-email@example.com"
```

### Step 3: Stage and Commit the Stage 2 Files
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
git add stage_2_handover/

git commit -m "feat(stage-2): implement data cleaning, feature pipeline, MLflow tracking, and model registration"
git push origin main
```

### Step 4: Verify Your Commit
```bash
git log -1 --stat
```
You will see yourself as the author of all Stage 2 deliverables!
