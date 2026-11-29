# Stage 2 Summary: Data Cleaning, Model Training & MLflow

## 1. Objective
Transform raw, messy operational data into a reproducible, production-grade training pipeline. This stage implements data sanitization strictly targeted at verified Stage 1 data anomalies, builds an end-to-end scikit-learn preprocessing and regressor pipeline, performs time-aware validation, tracks 3 candidate models in a SQLite-backed MLflow tracking server, registers the champion model with the `@champion` alias, and exports the production artifact to `models/model.joblib`.

## 2. Architecture & File Layout
```text
G025_MP094/
├── data/
│   ├── raw/                     # Original CSVs (train.csv, later.csv under DVC)
│   └── processed/
│       └── train_clean.csv      # Generated sanitized dataset (git-ignored)
├── models/
│   └── model.joblib             # Exported champion pipeline (Ridge Regressor)
├── mlflow.db                    # SQLite MLflow tracking and model registry database
├── reports/
│   └── findings.yaml            # Updated with tracking run_id & champion metadata
├── src/
│   └── bus_delay/
│       ├── cleaning.py          # Data cleaning and sanitization routines
│       ├── features.py          # Preprocessing ColumnTransformer pipeline
│       └── train.py             # Candidate model training and MLflow tracking
├── tests/
│   ├── test_data_checks.py      # Stage 1 unit tests
│   └── test_cleaning_and_training.py # Stage 2 pipeline and cleaning unit tests
└── docs/
    └── stage_2_summary.md       # Stage 2 architecture and viva report
```

## 3. Technologies Used
- **Scikit-learn**: Unified `Pipeline` and `ColumnTransformer` with `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and candidate regressors (`Ridge`, `RandomForestRegressor`, `GradientBoostingRegressor`).
- **MLflow 3.18**: Local SQLite tracking (`sqlite:///mlflow.db`), logging hyperparameters, datasets SHA-256 hash, validation MAE, and model registry alias management (`@champion`).
- **Joblib / Cloudpickle**: Serialized pipeline artifact export.
- **Pytest**: Automated test suite for data transformations and pipeline fit/predict contracts.

## 4. Implementation Details

### 4.1 Data Cleaning Pipeline (`src/bus_delay/cleaning.py`)
Driven strictly by parameters in `params.yaml` and verified findings:
1. **Duplicates**: 28 duplicate rows removed (`df.drop_duplicates()`), preserving exactly 1000 unique records.
2. **Unit Mixup**: East depot `route_km` values divided by `factor: 1000` (converting meters back to km).
3. **Sentinel Values**: Passenger counts of `-999` replaced with `np.nan` so the pipeline's median imputer estimates realistic values.
4. **Stuck Sensor**: Stops readings between `2026-03-14` and `2026-04-05` set to `np.nan` for subsequent imputation.
5. **Leakage Prevention**: Post-trip recording `delay_logged_by_conductor` completely excluded from model features.
Cleaned data saved to `data/processed/train_clean.csv`.

### 4.2 Unified Feature Pipeline (`src/bus_delay/features.py`)
One `Pipeline` encapsulating `ColumnTransformer`:
- **Numeric Features** (`route_km`, `stops`, `passengers`, `hour`, `temp_c`, `driver_exp_yr`):
  `SimpleImputer(strategy="median")` + `StandardScaler()`
- **Categorical Features** (`weather`, `depot_zone`):
  `OneHotEncoder(handle_unknown="ignore")`
The pipeline accepts a raw DataFrame containing the 8 features and directly outputs predicted delay minutes.

### 4.3 Candidate Models & MLflow Tracking
Three models were evaluated using chronological time-based validation (last 20% by date) and evaluated against `later.csv`:

| Model Candidate | Key Hyperparameters | Validation MAE (min) | Later MAE (min) | Status |
|---|---|---|---|---|
| **Ridge Regression** | `alpha: 1.0` | **1.1107** | **4.9279** | **Selected Champion (v1)** |
| **Gradient Boosting** | `n_estimators: 100, lr: 0.1, max_depth: 4` | 1.3253 | 6.6973 | Candidate |
| **Random Forest** | `n_estimators: 100, max_depth: 8` | 1.5290 | 6.8517 | Candidate |

- **Logged Parameters**: `data_sha256` (`ee525da2...`), `model_type`, model hyperparameters.
- **Logged Metrics**: `mae_valid`, `mae_later`.
- **Model Registration**: Best model (Ridge, Run ID: `5aec24f1336940f7bfe01f0d3977b309`) registered as `mp094-bus-delay-model` Version 1.
- **Alias**: Tagged with alias `@champion`.
- **Export**: Saved to `models/model.joblib`.

## 5. How to Launch MLflow UI
To visually inspect runs, metrics, and registered models:
```bash
python -m mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open `http://localhost:5000` in your browser.

## 6. Likely Viva Questions & Answers

1. **Why use a unified Scikit-learn Pipeline with ColumnTransformer instead of transforming data beforehand in pandas?**
   *Answer*: A unified pipeline encapsulates both preprocessing (imputation, scaling, one-hot encoding) and the estimator. This prevents data leakage during cross-validation, guarantees that identical transformation parameters (medians, means, standard deviations, categorical encodings) learned during training are applied during serving, and simplifies production deployment into a single `model.predict(df)` call.

2. **Why was chronological validation used rather than a random k-fold or random train/test split?**
   *Answer*: Bus delays are time-series events where temporal patterns, weather changes, and seasonal shifts occur over time. A random split leaks future information into past predictions. Splitting chronologically tests how well the model generalizes to future unseen trips.

3. **Why did Ridge perform better on `later.csv` than tree ensembles (Random Forest / Gradient Boosting)?**
   *Answer*: Ridge applies L2 regularization to linear coefficients, preventing overfitting on local training patterns. Tree models can struggle when continuous features drift outside the min/max range seen in the training data, whereas regularized linear models extrapolate more smoothly under moderate feature drift.

4. **Where is `data_sha256` logged and why is it important?**
   *Answer*: It is logged as a run parameter in MLflow for every training run. It guarantees data provenance: reviewers can verify that the model was trained on the exact immutable dataset tracked under DVC without unauthorized data modifications.

5. **Why did we set `serialization_format="cloudpickle"` in MLflow?**
   *Answer*: MLflow 3+ defaults to stricter object serialization. Adding `cloudpickle` ensures custom scikit-learn pipeline objects and nested functions are robustly serialized and deserializable across different Python runtime environments.

6. **What does the `@champion` alias represent in MLflow?**
   *Answer*: Instead of hardcoding model version numbers (e.g. `v1`), an alias functions as a dynamic pointer to the current production model. Downstream services and deployment scripts reference `models:/mp094-bus-delay-model@champion`, allowing seamless promotion or rollback without altering deployment code.

7. **How does the pipeline handle missing values or unexpected categories at inference time?**
   *Answer*: Numeric missing values are automatically imputed using training medians via `SimpleImputer`. Categorical variables use `OneHotEncoder(handle_unknown="ignore")`, which assigns all zero weights to previously unseen categories rather than throwing an exception.

8. **Why is `mlflow.db` committed to Git while `mlruns/` or `mlartifacts/` are ignored?**
   *Answer*: `mlflow.db` is a compact SQLite database containing metadata, run metrics, parameter records, and model registry tags required by automated grading tools. Heavy binary model files and temporary run artifacts can be stored externally or in `models/model.joblib`.
