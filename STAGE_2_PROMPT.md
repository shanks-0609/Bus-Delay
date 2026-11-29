# STAGE 2: Cleaning code, MLflow tracking + registry, tests

(Context: `00_MASTER_PROMPT.md`. Stage 1 is finished. Work on Stage 2 ONLY.)

**Goal:** a cleaning pipeline, a trained **v1** model tracked in MLflow, registered with alias `champion`.
**Done when:** `mlflow.db` holds 3+ runs and a registered model `mp094-bus-delay-model` version 1 with alias `champion`,
and `models/model.joblib` exists.

## Tasks

### 2.1 Cleaning code: `src/bus_delay/cleaning.py`
One function `clean_train(df)` (plus small helpers) that fixes **only what Stage 1 proved is present**, driven by the findings and `params.yaml`
(not by hard-coded magic numbers scattered in code):

| Problem | Fix |
|---|---|
| leaking column | drop it from the features (never use it as input) |
| unit mixup | divide the affected group's column by the exact `factor` |
| sentinel value | replace with NaN, then impute (median from the training data, stored in the pipeline) |
| duplicate rows | drop the extra copies (`drop_duplicates`) |
| stuck sensor | set that column to NaN for the stuck date range, then impute (state in a comment why) |
| target typos | divide the typo'd targets by 10 (or drop them; pick one, justify it in a comment and in `docs`) |
| spelling variants | normalise (strip, lowercase, map typos) to the true levels using a map in `params.yaml` |

Also:
- `clean_train` must NOT touch the raw file; write the result to `data/processed/train_clean.csv` (git-ignored).
- Add `load_clean_train()`, `load_later()` helpers. `later.csv` is already clean, do not "fix" it.
- Print a before/after report (rows, duplicates removed, values replaced) and assert that the cleaned data has: no sentinel, no duplicates,
  only the true category levels, route_km in a sensible range for every depot, no target above a sane maximum.

### 2.2 Features and model: `src/bus_delay/features.py` and `src/bus_delay/train.py`
- Features (exactly the API fields): `route_km, stops, passengers, hour, temp_c, driver_exp_yr, weather, depot_zone`. Target: `delay_min`.
  `date`, `record_id` and `delay_logged_by_conductor` are NOT features.
- Build ONE scikit-learn `Pipeline`: `ColumnTransformer` (numeric: `SimpleImputer(median)` + optional scaler; categorical: `OneHotEncoder(handle_unknown="ignore")`)
  followed by a regressor. The pipeline takes the raw 8 fields as a DataFrame and returns minutes. That means the API will not need any separate preprocessing.
- Time-aware validation: use a validation slice from the END of the cleaned train by date (not a random split), or cross-validation; report MAE.
  Also report MAE on `later.csv` as `mae_later` (v1 must not be trained on `later`).

### 2.3 MLflow tracking (follow the handbook exactly)
- `mlflow.set_tracking_uri("sqlite:///mlflow.db")`, experiment `mp094-bus-delay`.
- **3 or more runs** with different settings. Example: `Ridge(alpha=…)`, `RandomForestRegressor(n_estimators, max_depth)`, `GradientBoostingRegressor(...)`.
  Settings come from `params.yaml` (a list of candidate configs).
- In EVERY run log: param `data_sha256` (SHA-256 of the ORIGINAL `data/raw/train.csv` bytes), param `model_type` and the hyper-parameters,
  metrics `mae_valid` and `mae_later` (names contain "mae"), and the model with `mlflow.sklearn.log_model(...)`.
  If `log_model` fails with "untrusted types", add `serialization_format="cloudpickle"` (this is MLflow 3 behaviour, not a bug).
- Pick the best run (lowest `mae_valid`; say the rule in the code). Save its `run_id`.
- Register it: `mlflow.register_model(f"runs:/{run_id}/model", "mp094-bus-delay-model")` → this must be **version 1**.
  Set the alias: `MlflowClient().set_registered_model_alias("mp094-bus-delay-model", "champion", 1)`.
- Export the champion to `models/model.joblib` with `joblib.dump` (load via the alias, not by a path guess).
- Fill `reports/findings.yaml` `tracking:` block: `experiment_name`, `best_run_id`, `registered_model_name`, `champion_version` (1). Do it by code in
  `src/bus_delay/write_findings.py` (extend it, keep the data_issues values).
- Verify by code: print the registered versions and the alias, load `models/{alias}` and predict 3 rows.
- `mlflow.db` must be at the repo root and NOT git-ignored. `mlruns/` or `mlartifacts/` may be ignored.

### 2.4 Tests
Add to `tests/` (total 3+ new tests, all built with small in-test DataFrames, no CSV reads):
- cleaning: sentinel replaced, duplicates dropped, spelling normalised, unit fixed.
- pipeline: fit on a tiny DataFrame, predict returns the right length with no NaN.
- feature list: the training feature list equals the 8 API fields.
`pytest -q` must be green.

## Stage 2 checklist
- [ ] `src/bus_delay/cleaning.py`, `features.py`, `train.py` exist and run with `python -m bus_delay.train`
- [ ] Cleaned data passes all assertions
- [ ] 3+ MLflow runs, each with `data_sha256`, `mae_valid`, `mae_later`
- [ ] Registered model version 1, alias `champion`
- [ ] `models/model.joblib` exists and predicts
- [ ] `reports/findings.yaml` `tracking` filled, `best_run_id` equals the registered run
- [ ] `mlflow.db` present at root, not ignored
- [ ] New tests pass
- [ ] `docs/stage_2_summary.md` (cleaning choices and why, model comparison table with MAEs, how to open `mlflow ui --backend-store-uri sqlite:///mlflow.db`, 8 viva questions)

## Hand-off
Commit plan for the 4 members (suggest: member A cleaning, B training/MLflow, C tests, D params/requirements/docs). Remind the team to commit `mlflow.db`
and `reports/findings.yaml`. End with: **"Stage 2 complete. Waiting for: Proceed to Stage 3."**
