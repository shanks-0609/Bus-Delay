# Group G025 — Final Viva Preparation Guide & Live Coding Cheat Sheet

**Problem ID**: MP094 (Bhopal City Bus Delay Prediction)  
**Group ID**: G025  
**Course**: SCSE3040 MLOps Mini Project  
**Faculty**: Amit Soni | **Batch**: 68  

---

## 1. Member-wise Viva Strategy

### Member 1: Shashank Solaiappan (`S24CSEU2692`) — Stage 1 (Setup, DVC & Data Quality)
- **Role**: Infrastructure, DVC remote configuration, and 7 automated data anomaly checks.
- **Key Concepts to Explain**:
  - DVC content-addressable storage using MD5 hashes (`train.csv.dvc`).
  - SHA-256 byte-level immutable data integrity (`ee525da2...`).
  - Target leakage detection in `delay_logged_by_conductor` (0.9988 correlation with target).
  - Depot East unit mixup (meters to kilometers, factor 1000).
  - Sentinel value `-999` in passengers (32 instances) and frozen sensor in stops (144 rows).
- **Live Coding Demonstration**:
  - *Task*: "Show how you proved target typos or spelling variants are absent."
  - *Action*: Run `python -m bus_delay.write_findings` and inspect `src/bus_delay/data_checks.py`.

---

### Member 2: Brajraj Mahajan (`S24CSEU2543`) — Stage 2 (Cleaning, Pipeline & MLflow)
- **Role**: Data sanitization, Scikit-learn Pipeline with `ColumnTransformer`, candidate model evaluation, MLflow registry.
- **Key Concepts to Explain**:
  - Encapsulating preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) inside a single pipeline to prevent data leakage.
  - Chronological time-aware train/val split (last 20% by date) vs random k-fold.
  - Why Ridge regression outperformed tree ensembles under moderate extrapolation.
  - Logging parameters (`data_sha256`, hyperparameters) and registering Version 1 with `@champion`.
- **Live Coding Demonstration**:
  - *Task*: "Change the Ridge regularization alpha."
  - *Action*: In `params.yaml`, change `alpha: 1.0` to `alpha: 2.0` and re-run training.

---

### Member 3: Pranjal Raj (`S24CSEU2546`) — Stage 3 (FastAPI, Docker & Kubernetes)
- **Role**: REST inference service, Pydantic input contract checks, containerization, and Kubernetes manifests.
- **Key Concepts to Explain**:
  - Pydantic schema validation: rejecting `temp_c > 70` and `route_km < 1.5` with HTTP 422.
  - Structured stdout JSON logging with request latency and trip metadata.
  - Multi-stage Docker build targeting `mp094-api:1.0`.
  - Kubernetes Deployment (`mp094-api`, 2 replicas) and Service (`mp094-svc`, port 80 -> 8000).
  - Liveness and readiness probes on `/health`.

---

### Member 4: Yudhishthir Garg (`S24CSEU2560`) — Stage 4 (Drift, Retraining & Holdout)
- **Role**: Population Stability Index (PSI) monitoring, subgroup error analysis, model retraining (v2), automated promotion rule, holdout batch inference, and rubric self-check.
- **Key Concepts to Explain**:
  - Mathematical formulation of PSI:
    $$\text{PSI} = \sum (a_i - e_i) \cdot \ln(a_i / e_i)$$
    with 10 quantile bins from reference train data and epsilon smoothing ($10^{-4}$).
  - Why `temp_c` drifted significantly ($\text{PSI} = 3.4924$) due to monsoon season shift (July–August).
  - Subgroup error: South depot had MAE of 11.21 min vs <2.0 min for North and East.
  - Retraining on pooled `train_clean + later_train` (first 70% by date).
  - Client promotion rule: v2 achieved 3.3736 min vs 4.9676 min for v1 (32.09% reduction $\ge 10\%$), successfully promoting v2 to `@champion`.
  - Holdout batch inference: 250 predictions generated with zero target leakage.
- **Live Coding Demonstration**:
  - *Task 1*: "Change the PSI bin count live."
    - *Action*: In `src/bus_delay/monitoring.py`, change `bins: int = 10` to `bins: int = 5` in `psi(expected, actual, bins=5)`.
  - *Task 2*: "Change the promotion threshold to require 20% improvement."
    - *Action*: In `src/bus_delay/retrain.py`, change `threshold_factor: float = 0.9` to `0.8` in `evaluate_promotion`.
  - *Task 3*: "Run the self-check."
    - *Action*: `python -m bus_delay.selfcheck`.

---

## 2. Top 10 Common Viva Questions

1. **Why is data drift monitoring essential in production MLOps systems?**
   *Answer*: Production data distributions inevitably diverge from training data due to seasonality, behavioral changes, or environmental factors (concept and covariate drift). Without monitoring, model performance degrades silently while API endpoints continue returning HTTP 200.

2. **Why use quantile-based binning for PSI rather than equal-width binning?**
   *Answer*: Quantile binning ensures that approximately 10% of the reference data falls into each bin, preventing empty or sparse bins that destabilize logarithm calculations.

3. **What is the significance of the epsilon ($10^{-4}$) smoothing parameter in PSI?**
   *Answer*: If a bin has zero observations in either the expected or actual dataset, the ratio $a_i / e_i$ would either cause division by zero or $\ln(0)$ (undefined). Epsilon smoothing prevents numeric exceptions while still penalizing unrepresented bins.

4. **Why was South depot served so much worse than North and East on `later.csv`?**
   *Answer*: South depot routes cover areas with high traffic variability that interacted strongly with monsoon rainfall in July/August. Model v1, trained without monsoon data, failed to adjust delay predictions for these conditions.

5. **How does MLflow alias management simplify continuous deployment?**
   *Answer*: Downstream services load models via dynamic pointers (`models:/mp094-bus-delay-model@champion`). When a retrained model is promoted, only the alias is updated; the serving code requires no modifications or restarts.

6. **What is data provenance and how is it maintained here?**
   *Answer*: Provenance tracks the exact raw data used to train every model artifact. In our pipeline, `data_sha256` (`ee525da2...`) is logged into MLflow for every candidate run, ensuring full cryptographic lineage.

7. **Why was stable sort used when splitting `later.csv`?**
   *Answer*: Several trips share identical timestamps. A standard unstable sort can reorder trips arbitrarily across runs, breaking reproducibility. A stable sort preserves original record sequence.

8. **Why did we evaluate v2 strictly on `later_check` (the last 30%)?**
   *Answer*: `later_check` was held out during v2 training. Evaluating v2 on data it trained on would give optimistic, overfitted error estimates. Testing on `later_check` provides an unbiased estimate of future generalization.

9. **What guarantees that holdout predictions have zero target leakage?**
   *Answer*: The holdout pipeline reads exclusively the 8 operational feature columns (`route_km`, `stops`, `passengers`, `hour`, `temp_c`, `driver_exp_yr`, `weather`, `depot_zone`) and runs them through the fitted `Pipeline` without looking at any target or conductor logs.

10. **How does the repository ensure reproducibility across different machines?**
    *Answer*: Dependencies are strictly pinned in `requirements.txt`, random seeds are locked (`seed: 42`), configurations are centralized in `params.yaml`, and unit tests run on in-memory synthetic DataFrames without relying on local file paths.
