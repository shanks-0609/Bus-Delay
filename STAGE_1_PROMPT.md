# STAGE 1: Repository, DVC, and the seven data problems

(Context: `00_MASTER_PROMPT.md`. Work on Stage 1 ONLY.)

**Goal:** a clean public-ready repository with DVC set up, and the data part of `reports/findings.yaml` filled in by code.
**Done when:** the `.dvc` files exist, the data checks run from `src/`, and `findings.yaml` `data_issues` has no `null`
except where a problem is absent.

## Tasks

### 1.1 Repository skeleton
- Create the folder layout from master prompt section 3 (empty folders get a `.gitkeep`).
- `git init` (if the repo does not exist), create `.gitignore` as described in section 3.
- Copy from the zip, **unchanged**: `data/train.csv` to `data/raw/train.csv`, `data/later.csv` to `data/raw/later.csv`,
  `data/holdout_features.csv` to `data/raw/holdout_features.csv`. Use `cp` (byte-for-byte). Do not open and re-save.
- Copy `findings.yaml` to `reports/findings.yaml`. Keep every key. Fill `group_id: "G025"` and `problem_id: "MP094"`.
- `README.md`: group id G025, problem id MP094, project description (3-4 lines), all 4 members with enrolment numbers
  (table), faculty and batch, a "How to run" section (to be extended in later stages), and the repository layout.
- `requirements.txt` (pinned): start with pandas, numpy, scikit-learn, pyyaml, pytest, dvc, mlflow, joblib, fastapi, uvicorn, httpx, pydantic.
  Install them in a virtual environment (`.venv`) and pin the versions that actually installed.
- `params.yaml` with: raw/processed paths, `seed`, target name, feature lists, spelling map placeholder, model settings placeholder.

### 1.2 DVC
- `dvc init`, commit `.dvc/` and `.dvcignore`.
- `dvc add data/raw/train.csv data/raw/later.csv` (creates `train.csv.dvc` and `later.csv.dvc`; DVC also updates `.gitignore`).
- Do NOT dvc-add `holdout_features.csv` (it is committed directly).
- Configure a **local** DVC remote (for example `../dvc-storage`) so `dvc push` works offline, and show the `.dvc/config`.
- Verify: run `sha256sum` on the zip's original `train.csv` and on `data/raw/train.csv`; the two must be identical. Show both.
  Then compute the SHA-256 of `data/raw/train.csv` in code (`hashlib.sha256(open(path, "rb").read()).hexdigest()`),
  and store it in `params.yaml` as `data_sha256`. MLflow logs this in every run in Stage 2.
  (DVC's `.dvc` file holds an md5; that is normal. The marking tool checks it against your original file.)

### 1.3 Data-check code in `src/bus_delay/`
Create at least these modules:
- `config.py`: `load_params()` using `yaml.safe_load`.
- `data_checks.py`: ONE function per problem kind, each takes a DataFrame (and what it needs) and returns a dict
  already in the `findings.yaml` shape:
  - `check_leaking_column(train, holdout)` – columns missing from holdout, then correlation / absolute-difference with target;
    explain why `delay_logged_by_conductor` is (or is not) the leak.
  - `check_unit_mixup(train)` – per `depot_zone` min/mean/max for each numeric column; flag a group whose mean is a clean multiple
    of the others; return the exact `factor` snapped to a clean unit-conversion number (10, 12, 60, 100, 1000...).
    Hint to verify (not to hard-code): look at `route_km` for the East depot.
  - `check_sentinel_value(train)` – impossible repeated values (-1, -999, 999, 9999, 0 where impossible); return column, value, count.
  - `check_duplicates(train)` – `train.duplicated().sum()` = number of EXTRA copies.
  - `check_stuck_sensor(train)` – sort by date, find a column with the same value on a long run of consecutive dates; return first/last date.
  - `check_target_typos(train)` – sort `delay_min`, find the cluster far above with a gap; count rows (about 10x too big).
  - `check_spelling_variants(train, later)` – `value_counts()` for text columns; normalise (strip, lower, fix typos); compare with the clean levels in `later.csv`; return column and `true_levels`.
  - `run_all_checks()` that calls them all on the real files and returns the full `data_issues` dict.
- `write_findings.py`: loads `reports/findings.yaml`, writes the `data_issues` values from `run_all_checks()`, saves it back.
  **Preserve the key order and keep the file as plain YAML** (use `yaml.safe_load` / `yaml.safe_dump(sort_keys=False)`).
  Leave `tracking` and `monitoring` as `null` for now.

Rules: every function has a docstring in plain English; print the evidence tables (group stats, value counts, gap in the sorted target,
the run of equal values) so the team can SHOW them in the viva. Save the evidence printout to `docs/stage_1_evidence.txt`.

### 1.4 Tests for Stage 1
In `tests/test_data_checks.py`, write 3+ tiny pytest tests with small DataFrames built inside the test (the CSVs are NOT in git, so tests must not read them):
sentinel detection, duplicate counting, spelling-variant level counting, and unit-mixup factor detection.

### 1.5 Run and verify
- `python -m bus_delay.write_findings` and show the final `data_issues` block.
- `pytest -q` green.
- Confirm `train.csv` SHA-256 is unchanged compared with the zip's copy.

## Stage 1 checklist (tick with evidence)
- [ ] Folder layout created, `.gitignore` correct, `mlflow.db` not ignored
- [ ] Raw CSVs copied byte-for-byte (hash matches the zip)
- [ ] `dvc init` done, `train.csv.dvc` and `later.csv.dvc` exist, local remote configured
- [ ] README has G025, MP094 and all 4 enrolment numbers
- [ ] `requirements.txt` fully pinned, `params.yaml` read through `yaml.safe_load`
- [ ] All 7 checks implemented in `src/bus_delay/data_checks.py`
- [ ] `reports/findings.yaml` `data_issues` complete (no null unless absent), values come from code
- [ ] 3+ tests pass
- [ ] `docs/stage_1_summary.md` written (includes how each problem was spotted, in plain words, and 8 likely viva questions with answers)

## Hand-off
Give the commit plan (who commits which files), the exact git commands, and `dvc push`.
Remind the team: create the public GitHub repo, add all members, each member commits from their own account.
End with: **"Stage 1 complete. Waiting for: Proceed to Stage 2."**
