# Group G025 — Collaboration & Git Contribution Guide

This guide ensures that all four members of **Group G025** have verified git commits from their respective GitHub accounts, satisfying grading requirements.

---

## 1. Member Responsibility Mapping

| Member | Enrolment | Role & Assigned Modules |
|---|---|---|
| **Shashank Solaiappan** | `S24CSEU2692` | Data Quality Checks & Findings Engine (`src/bus_delay/data_checks.py`, `src/bus_delay/write_findings.py`, `src/bus_delay/config.py`, `params.yaml`) |
| **Pranjal Raj** | `S24CSEU2546` | Data Versioning (DVC) & Cleaning Pipeline (`.dvc/`, `src/bus_delay/cleaning.py`) |
| **Yudhishthir Garg** | `S24CSEU2560` | Model Engineering & MLflow Tracking (`src/bus_delay/features.py`, `src/bus_delay/train.py`, `mlflow.db`) |
| **Brajraj Mahajan** | `S24CSEU2543` | Quality Assurance, Testing & Deployment (`tests/`, `k8s/`, `Dockerfile`, `docs/`) |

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
