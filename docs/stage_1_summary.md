# Stage 1 Summary: Repository Setup, DVC & Data Auditing

## 1. Objective
Establish the foundational infrastructure for the Bhopal City Bus Delay Prediction project (G025 / MP094). This includes standardizing the repository architecture, locking dependencies, initializing version control for both code (Git) and data (DVC with local storage), auditing all 7 candidate data quality issues on `train.csv` via automated code, and populating the official findings in `reports/findings.yaml`.

## 2. Architecture & File Layout
The repository structure established for Stage 1:
```text
G025_MP094/
├── .dvc/                        # DVC initialization files and configuration
├── data/
│   ├── raw/
│   │   ├── train.csv.dvc        # DVC pointer file (tracked by git)
│   │   ├── later.csv.dvc        # DVC pointer file (tracked by git)
│   │   └── holdout_features.csv # Directly committed (no DVC)
│   └── processed/               # Directory for stage 2 cleaned data
├── docs/
│   ├── stage_1_evidence.txt     # Raw evidence table printouts for viva
│   └── stage_1_summary.md       # Stage 1 architectural summary
├── reports/
│   └── findings.yaml            # Audited findings report
├── src/
│   └── bus_delay/
│       ├── __init__.py
│       ├── config.py            # YAML configuration loader
│       ├── data_checks.py       # Detection functions for the 7 data issues
│       └── write_findings.py    # Code-driven updater for findings.yaml
├── tests/
│   └── test_data_checks.py      # Isolated unit tests on synthetic data
├── .gitignore                   # Excludes raw CSVs, venv, caches, keeps mlflow.db
├── params.yaml                  # Declarative project parameters
├── pyproject.toml               # Package build configuration
├── pytest.ini                   # Pytest test discovery and warning filters
├── README.md                    # Project description, members, and run guide
└── requirements.txt             # Pinned project dependencies
```

## 3. Technologies Used
- **Python 3.14 / 3.12 compatible**: Implementation language.
- **Git**: Distributed code version control.
- **DVC (Data Version Control)**: Manages large immutable CSV data files with content hashing (md5 in `.dvc` files) and local remote caching (`../dvc-storage`).
- **Pandas & NumPy**: High-performance tabular data inspection and anomaly detection.
- **PyYAML**: Structured configuration reading (`params.yaml`) and safe report dumping.
- **Pytest**: Unit testing framework for data validation functions.

## 4. Implementation Details

### 4.1 Data Version Control & Immutability Check
- The original training file `data/raw/train.csv` was verified using SHA-256 against the source archive:
  - Hash: `ee525da2766543884562f343f5dd105c4e2665fc24399e1a249da2e6f39fc8db`.
  - Both byte streams matched identically.
- DVC was initialized (`dvc init`), and a local remote `local_storage` (`../dvc-storage`) was configured.
- `train.csv` and `later.csv` were tracked via DVC (`train.csv.dvc` and `later.csv.dvc`), while `holdout_features.csv` is committed directly to Git.
- `data/raw/train.csv` and `data/raw/later.csv` are safely ignored by Git via `.gitignore`.

### 4.2 The Seven Data Issues Audit

| # | Anomaly Kind | Present? | Details / Code Evidence |
|---|---|---|---|
| 1 | `leaking_column` | **True** | `delay_logged_by_conductor` is absent from `holdout_features.csv` and exhibits a 0.9988 Pearson correlation with `delay_min` (mean absolute difference = 0.2456 min). It represents post-trip conductor records. |
| 2 | `unit_mixup` | **True** | `route_km` in depot `East` has a mean of 15,779.13 (min 3000, max 27900), whereas `North` has a mean of 15.63 km and `South` 15.02 km. East depot measured in meters instead of kilometers (`factor: 1000`). |
| 3 | `sentinel_value` | **True** | `passengers` column contains value `-999` repeated in exactly 32 rows as an impossible placeholder for missing sensor readings. |
| 4 | `duplicate_rows` | **True** | `train.duplicated().sum()` detected 28 exact duplicate rows (1028 total rows vs 1000 unique records). |
| 5 | `stuck_sensor` | **True** | The `stops` sensor reported a frozen constant value of `8` for 144 consecutive trips between `2026-03-14` and `2026-04-05`. |
| 6 | `target_typos` | **False** | `delay_min` values range continuously from 2.7 to 36.5 minutes with no 10x cluster separated by a large void (`count: null`). |
| 7 | `spelling_variants` | **False** | `weather` contains exactly three clean categories (`clear`: 486, `rain`: 334, `fog`: 208) with zero leading/trailing spaces or casing anomalies (`true_levels: null`). |

## 5. Commands Executed & Verification
```bash
# Verify hashes
python -c "import hashlib; assert hashlib.sha256(open('data/raw/train.csv','rb').read()).hexdigest() == 'ee525da2766543884562f343f5dd105c4e2665fc24399e1a249da2e6f39fc8db'"

# DVC setup and remote push
python -m dvc init
python -m dvc add data/raw/train.csv data/raw/later.csv
python -m dvc remote add -d local_storage ../dvc-storage
python -m dvc push

# Run data checks and generate findings
python -m bus_delay.write_findings

# Run unit tests
python -m pytest -q
```
Test results:
`7 passed in 0.58s`

## 6. Likely Viva Questions & Answers

1. **Why do we use DVC instead of committing large CSVs directly to Git?**
   *Answer*: Git is designed for tracking lightweight line-by-line code diffs and becomes slow when storing binary or large dataset files. DVC stores small `.dvc` metadata pointer files containing file content hashes in Git, while the actual data blobs are stored in separate local or remote object storage.

2. **How did you detect the leaking column, and why must it be dropped?**
   *Answer*: We compared column headers between `train.csv` and `holdout_features.csv`. The column `delay_logged_by_conductor` was absent in the holdout set and showed a 0.9988 correlation with the target `delay_min`. Using it would cause target leakage: the model would rely on information unavailable at prediction time (departure time) and fail in production.

3. **How was the unit mixup detected without hardcoding?**
   *Answer*: We grouped `route_km` by `depot_zone` and compared group means. Depot East's mean was ~15,779 compared to ~15.5 for North and South. The ratio `15779 / 15.6 ≈ 1000` matches the standard metric conversion from meters to kilometers.

4. **What is a sentinel value and how should it be handled?**
   *Answer*: A sentinel value is an artificial number (such as `-999` or `-1`) inserted by legacy systems to signify missing data. If fed directly to an ML model, it introduces extreme numerical bias. It must be converted to `np.nan` and imputed using a robust central measure like median.

5. **How did you identify the stuck sensor anomaly?**
   *Answer*: We sorted `train.csv` chronologically by `date` and evaluated contiguous runs of identical values across numeric sensor columns. The `stops` sensor had 144 consecutive records frozen at value `8` from March 14 to April 5, 2026.

6. **Why did we conclude that `target_typos` and `spelling_variants` are absent?**
   *Answer*: A target typo presents as an isolated cluster of values ~10x larger than the normal distribution with an empty gap below. In `train.csv`, delays vary smoothly between 2.7 and 36.5. For spelling variants, inspecting the unique values of categorical fields showed strictly normalized lowercase strings matching `later.csv`.

7. **Why must unit tests avoid reading raw CSV files from disk?**
   *Answer*: Because raw data files are managed by DVC and excluded from Git via `.gitignore`. In a CI/CD environment (e.g. GitHub Actions runner), tests must run self-contained on in-memory synthetic DataFrames without requiring a live DVC remote connection.

8. **Where is the SHA-256 hash of `train.csv` stored and why?**
   *Answer*: It is stored in `params.yaml` as `data_sha256`. In Stage 2, every MLflow experiment run logs this hash as a parameter to ensure full lineage tracking between the dataset version and the trained model artifact.
