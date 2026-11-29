# Group G025 — Collaboration & Git Contribution Guide

This guide ensures that all four members of **Group G025** have verified git commits from their respective GitHub accounts, satisfying grading requirements.

---

## 1. Stage-wise Member Ownership

| Stage | Member | Enrolment | Assigned Components & Deliverables |
|---|---|---|---|
| **Stage 1** | **Shashank Solaiappan** | `S24CSEU2692` | Repository architecture, DVC data setup, 7 data quality checks (`data_checks.py`), `write_findings.py`, `params.yaml`, `reports/findings.yaml` |
| **Stage 2** | **Brajraj Mahajan** | `S24CSEU2543` | Cleaning pipeline (`cleaning.py`), Sklearn feature pipeline (`features.py`), MLflow candidate model tracking (`train.py`), model registry `@champion` in `mlflow.db`, `models/model.joblib`, `tests/test_cleaning.py`, `tests/test_training.py` |
| **Stage 3** | **Pranjal Raj** | `S24CSEU2546` | FastAPI service (`app/main.py`), stdout JSON logging (`logging_utils.py`), `Dockerfile`, GitHub Actions (`.github/workflows/ci.yml`), Kubernetes Deployment & Service (`k8s/`), `tests/test_api.py`, `tests/test_k8s_files.py` |
| **Stage 4** | **Yudhishthir Garg** | `S24CSEU2560` | Population Stability Index (PSI) drift monitoring (`monitoring.py`), group-wise MAE, model retraining (v2), promotion decision rule, holdout batch inference (`predict_holdout.py`), self-check verification (`selfcheck.py`) |

---

## 2. How Each Teammate Adds Their Work & Commits

### Step 1: Clone Repository
```bash
git clone https://github.com/shanks-0609/Bus-Delay.git
cd Bus-Delay
```

### Step 2: Set Your Git Identity (On Your Own Computer)
```bash
# Example for Pranjal:
git config user.name "Pranjal Raj"
git config user.email "your-github-registered-email@example.com"

# Example for Yudhishthir:
git config user.name "Yudhishthir Garg"
git config user.email "your-github-registered-email@example.com"

# Example for Brajraj:
git config user.name "Brajraj Mahajan"
git config user.email "your-github-registered-email@example.com"
```

### Step 3: Create a Branch or Work on Main
```bash
git pull origin main
```

### Step 4: Stage, Commit, and Push Your Files
```bash
# Example: Adding your component
git add src/bus_delay/your_module.py
git commit -m "feat(module_name): implement assigned component for Stage N"
git push origin main
```

---

## 3. Verify Member Contributions
Run this command anytime in your terminal to see the commit count per member:
```bash
git log --format="%an <%ae>" | sort | uniq -c
```
Every member must show at least one commit in the output.
