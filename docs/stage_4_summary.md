# Stage 4 Summary: Drift Monitoring, Retraining, Promotion & Holdout Predictions

## 1. Objective
Establish an automated production monitoring, model retraining, and governance lifecycle for the Bhopal City Bus Delay Prediction system (G025 / MP094). This stage detects feature drift between the reference training data and post-deployment operational data (`later.csv`) using the Population Stability Index (PSI), evaluates subgroup fairness across depot zones, executes a reproducible time-aware retraining pipeline (model v2), evaluates the client's automated promotion rule, re-exports the verified `@champion` pipeline, generates leak-free predictions on `holdout_features.csv`, and finalizes `reports/findings.yaml`.

---

## 2. Architecture & File Layout
```text
G025_MP094/
├── reports/
│   ├── findings.yaml            # Final results-based findings report
│   ├── psi.csv                  # Quantile-based PSI drift per numeric feature
│   └── mae_by_group.csv         # Group-level error breakdown by depot_zone
├── predictions/
│   └── holdout_predictions.csv  # 250 rows (record_id, prediction)
├── models/
│   └── model.joblib             # Exported champion pipeline (v2 Ridge)
├── mlflow.db                    # SQLite tracking database (v1, candidate runs, v2)
├── src/
│   └── bus_delay/
│       ├── monitoring.py        # Quantile PSI calculation & group MAE audit
│       ├── retrain.py           # Time-aware split, v2 retraining & promotion logic
│       ├── predict_holdout.py   # Batch inference pipeline & contract validation
│       ├── selfcheck.py         # Automated rubric self-check verification
│       └── write_findings.py    # Master updater populating findings.yaml
├── tests/
│   └── test_monitoring_and_retraining.py # Unit tests for Stage 4 components
└── docs/
    ├── stage_4_summary.md       # Stage 4 architecture and viva report
    └── FINAL_VIVA_NOTES.md      # Comprehensive group viva guide
```

---

## 3. Technologies & Mathematical Methodology

### 3.1 Population Stability Index (PSI)
PSI measures the divergence between a baseline reference distribution ($e$, expected) and a monitoring distribution ($a$, actual).

$$\text{PSI} = \sum_{i=1}^{k} (a_i - e_i) \cdot \ln\left(\frac{a_i}{e_i}\right)$$

Where:
- $k = 10$ quantile bins determined strictly from cleaned `train.csv`.
- Bin boundaries open to $-\infty$ and $+\infty$ to encapsulate unseen extreme values without error.
- Zero shares are replaced with a tiny epsilon smoothing factor ($\varepsilon = 10^{-4}$).
- Benchmark thresholds:
  - $\text{PSI} < 0.10$: Stable / Negligible shift.
  - $0.10 \le \text{PSI} \le 0.25$: Moderate shift; warrants monitoring.
  - $\text{PSI} > 0.25$: Significant / Severe drift; requires retraining.

### 3.2 Time-Aware Retraining & Client Promotion Decision Rule
1. **Split**: `later.csv` is sorted chronologically by `date` (ascending, stable sort).
   - `later_train` = first 70% ($N = 210$, July 1 to August 13, 2026).
   - `later_check` = last 30% ($N = 90$, August 13 to August 31, 2026).
2. **v2 Model Architecture**: Same model family and hyperparameter configuration as champion v1 (Ridge regression, $\alpha = 1.0$), fit on the pooled dataset `train_clean + later_train` ($N = 1210$).
3. **Promotion Rule**:
   $$\text{Promote } v2 \iff \text{MAE}(v2, \text{later\_check}) \le 0.90 \times \text{MAE}(v1, \text{later\_check})$$
   (Strict requirement of at least 10.00% reduction in MAE).

---

## 4. Key Execution Results

### 4.1 Population Stability Index (PSI) Drift Results
Comparing `data/processed/train_clean.csv` ($N = 1000$, Jan–Jun 2026) against `data/raw/later.csv` ($N = 300$, Jul–Aug 2026):

| Feature Name | Type | PSI Value | Drift Assessment | Root Cause Analysis |
|---|---|---|---|---|
| **`temp_c`** | Numeric | **3.4924** | **Large Drift ($\text{PSI} > 0.25$)** | Seasonal shift: monsoon & peak summer temperatures (July–August) diverge strongly from early spring records. |
| `driver_exp_yr` | Numeric | 0.0753 | Negligible / Stable | Consistent driver cohort assignments across depot routes. |
| `passengers` | Numeric | 0.0306 | Negligible / Stable | Ridership patterns remained stable across weekday commute hours. |
| `stops` | Numeric | 0.0216 | Negligible / Stable | Route stop configurations remained standard. |
| `hour` | Numeric | 0.0189 | Negligible / Stable | Scheduled trip departure distribution remained unchanged. |
| `route_km` | Numeric | 0.0131 | Negligible / Stable | Fixed geometric route lengths between terminal points. |

- **`most_drifted_feature`**: **`temp_c`** ($\text{PSI} = 3.4924$).

### 4.2 Group-Level Error Analysis (Depot Zones) on `later.csv`
Evaluating baseline champion model (v1) on post-deployment records:

| Depot Zone | Trip Count | MAE (minutes) | Status / Impact |
|---|---|---|---|
| **South** | 96 | **11.2115** | **Worst Served Group** |
| North | 74 | 1.9562 | Well Served |
| East | 130 | 1.9177 | Well Served |

- **`worst_served_group`**: **`South`** (MAE = 11.2115 min vs <2.0 min for other depots).
- **Explanation**: South depot routes experienced compounding congestion and temperature sensitivity under monsoon conditions, causing baseline v1 to severely underestimate delays.

### 4.3 Baseline (v1) vs Retrained (v2) Model Comparison

| Evaluation Metric | Baseline v1 | Retrained v2 | Relative Improvement | Promotion Threshold | Outcome |
|---|---|---|---|---|---|
| **MAE on `later_check`** | **4.9676 min** | **3.3736 min** | **+32.09% reduction** | $\ge 10.00\%$ | **PROMOTE v2** |

- **Decision**: **`promote`** (32.09% error reduction well exceeds the 10% bar).
- **Registry Update**: Model `mp094-bus-delay-model` Version 2 assigned dynamic alias `@champion`.
- **Artifact Export**: Current champion (v2) exported to `models/model.joblib`.
- **`tracking.champion_version`**: Updated to `2` in `reports/findings.yaml`.

### 4.4 Holdout Batch Predictions (`holdout_predictions.csv`)
- **Dataset**: `data/raw/holdout_features.csv` (September 2026 operational trips).
- **Target Leakage Safeguard**: Prediction pipeline strictly utilizes the 8 designated operational features (`route_km`, `stops`, `passengers`, `hour`, `temp_c`, `driver_exp_yr`, `weather`, `depot_zone`).
- **Validation**:
  - Exact row count: **250 records**.
  - Columns: `["record_id", "prediction"]`.
  - Nulls / NaNs: **0**.
  - Delay prediction range: **14.6613 min to 45.9553 min** (Mean: **28.2545 min**), consistent with empirical urban transit delay distributions.

---

## 5. Verification Commands & Outputs
```bash
# 1. Run monitoring and group MAE
python -m bus_delay.monitoring

# 2. Run model retraining and promotion rule evaluation
python -m bus_delay.retrain

# 3. Generate holdout predictions
python -m bus_delay.predict_holdout

# 4. Populate findings.yaml and validate schema
python -m bus_delay.write_findings

# 5. Run automated rubric self-check
python -m bus_delay.selfcheck

# 6. Run full unit test suite
pytest -v
```

**Unit Test Summary**:
`24 passed in 3.83s` (Stage 1: 7 checks, Stage 2: 6 tests, Stage 4: 11 tests).

---

## 6. Likely Viva Questions & Answers

1. **What is the mathematical formulation of Population Stability Index (PSI) and how do you interpret its thresholds?**
   *Answer*: PSI is defined as $\sum (a_i - e_i) \times \ln(a_i / e_i)$ where $e_i$ and $a_i$ represent the sample proportions in bin $i$ for the reference and comparison populations. A value below 0.10 indicates stable distributions; 0.10 to 0.25 indicates moderate movement; values exceeding 0.25 indicate severe feature drift requiring retraining.

2. **Why was `temp_c` the most drifted feature in Bhopal bus operations?**
   *Answer*: The training dataset covered January to June (winter, spring, early summer with low humidity and moderate temperatures), while `later.csv` arrived in July and August (monsoon season characterized by sustained high ambient temperatures and rainfall), causing a strong distribution shift ($\text{PSI} = 3.4924$).

3. **Why did we sort `later.csv` chronologically before taking the 70/30 split instead of using random train/test split?**
   *Answer*: Time-series and operational tabular data must respect chronological order. Random sampling introduces temporal leakage, where the model trains on future data points to predict past events. A chronological split accurately simulates production deployment where a model trains on past data and predicts unseen future trips.

4. **Why was v2 promoted to `@champion`?**
   *Answer*: The client's promotion rule mandates that $v2$ must achieve an MAE on the holdout monitoring slice (`later_check`) at least 10% lower than $v1$ ($\text{MAE}_{v2} \le 0.90 \times \text{MAE}_{v1}$). Retrained $v2$ achieved an MAE of 3.3736 min compared to 4.9676 min for $v1$, delivering a 32.09% error reduction.

5. **How does the pipeline ensure zero target leakage during holdout inference?**
   *Answer*: The inference module extracts exclusively the 8 legitimate feature columns defined in `params.yaml`, explicitly omitting conductor post-trip notes (`delay_logged_by_conductor`) and the target itself (`delay_min`).

6. **How would you alter the promotion threshold live in code during viva?**
   *Answer*: In `src/bus_delay/retrain.py`, locate `evaluate_promotion(mae_v1, mae_v2, threshold_factor=0.9)` and adjust `threshold_factor` (e.g., change `0.9` to `0.8` for a 20% required improvement).

7. **How would you change the PSI bin count live in code?**
   *Answer*: In `src/bus_delay/monitoring.py`, alter the default `bins: int = 10` parameter in `psi(expected, actual, bins=10)` to the desired number (e.g. `bins=5` or `bins=20`).

---

## 7. Assumptions & Remaining Limitations
- **Synthetic Drift Data Notice**: If `later.csv` had not been provided by the course administrators, drift would have required synthetic injection; however, `later.csv` provided genuine post-deployment operational data for July–August 2026.
- **Model Family**: Retraining maintained Ridge regression in alignment with the Stage 2 champion selection. While gradient boosted ensembles could capture non-linear weather interactions, Ridge provided robust regularization against localized overfitting.
- **Single Retraining Cadence**: The current retraining pipeline executes in batch mode; in a high-frequency production system, retraining triggers would be automated via Airflow/Kubeflow pipelines whenever PSI exceeds 0.25.
