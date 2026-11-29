"""
Automated Self-Check Verification for MLOps Submission.

Verifies handbook section 13 criteria:
1. README contains G025, MP094, and all 4 enrolment numbers.
2. reports/findings.yaml exists, is valid YAML, and has no unexpected nulls.
3. mlflow.db exists with @champion alias assigned.
4. Model registry has 2+ versions.
5. MLflow runs have data_sha256 logged.
6. predictions/holdout_predictions.csv exists with exactly 250 rows and [record_id, prediction].
7. DVC pointer file train.csv.dvc exists.
8. Stage 4 reports (psi.csv, mae_by_group.csv) exist.

Author / Contributor: Yudhishthir Garg (S24CSEU2560)
Stage: Stage 4 - Monitoring, Retraining, Promotion & Holdout Predictions
Group: G025 | Problem: MP094
"""

from pathlib import Path
import sqlite3
import pandas as pd
import yaml

from bus_delay.config import get_project_root


def run_self_checks() -> dict[str, bool]:
    root = get_project_root()
    results = {}

    print("=" * 70)
    print("STAGE 4 COMPREHENSIVE REPOSITORY SELF-CHECK (RUBRIC SECTIONS A-L)")
    print("=" * 70)

    # Check 1: README contents
    readme_path = root / "README.md"
    if readme_path.exists():
        text = readme_path.read_text(encoding="utf-8")
        has_g = "G025" in text
        has_mp = "MP094" in text
        has_students = all(s in text for s in ["S24CSEU2560", "S24CSEU2546", "S24CSEU2692", "S24CSEU2543"])
        pass_readme = has_g and has_mp and has_students
    else:
        pass_readme = False
    results["README Identifiers (G025, MP094, 4 IDs)"] = pass_readme
    print(f"[{'PASS' if pass_readme else 'FAIL'}] Section A: README Identifiers (G025, MP094, 4 Students)")

    # Check 2: findings.yaml validity
    findings_path = root / "reports" / "findings.yaml"
    pass_findings = False
    if findings_path.exists():
        try:
            with open(findings_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
            mon = data.get("monitoring", {})
            pass_mon = (
                mon.get("most_drifted_feature") == "temp_c" and
                mon.get("worst_served_group") == "South" and
                mon.get("decision") in ["promote", "keep"] and
                mon.get("mae_v1_on_check") is not None and
                mon.get("mae_v2_on_check") is not None and
                all(v is not None for v in mon.get("psi", {}).values())
            )
            pass_findings = pass_mon
        except Exception:
            pass_findings = False
    results["findings.yaml Complete & Valid"] = pass_findings
    print(f"[{'PASS' if pass_findings else 'FAIL'}] Section B & L: findings.yaml Complete (No Nulls in Monitoring)")

    # Check 3: DVC pointer file
    train_dvc = root / "data" / "raw" / "train.csv.dvc"
    pass_dvc = train_dvc.exists()
    results["DVC train.csv.dvc exists"] = pass_dvc
    print(f"[{'PASS' if pass_dvc else 'FAIL'}] Section C: Data Versioning (train.csv.dvc exists)")

    # Check 4: MLflow database and champion alias
    db_path = root / "mlflow.db"
    pass_mlflow_db = db_path.exists()
    pass_alias = False
    pass_versions = False
    pass_sha = False

    if pass_mlflow_db:
        try:
            conn = sqlite3.connect(db_path)
            c = conn.cursor()

            # Check alias
            c.execute("SELECT version FROM registered_model_aliases WHERE alias = 'champion'")
            row = c.fetchone()
            pass_alias = row is not None and row[0] in [1, 2]

            # Check versions count
            c.execute("SELECT COUNT(*) FROM model_versions WHERE name = 'mp094-bus-delay-model'")
            v_count = c.fetchone()[0]
            pass_versions = v_count >= 2

            # Check data_sha256 logged
            c.execute("SELECT COUNT(*) FROM params WHERE key = 'data_sha256'")
            sha_count = c.fetchone()[0]
            pass_sha = sha_count >= 3

            conn.close()
        except Exception as e:
            print(f"MLflow DB inspect error: {e}")

    results["MLflow DB exists"] = pass_mlflow_db
    results["MLflow @champion alias assigned"] = pass_alias
    results["MLflow 2+ model versions"] = pass_versions
    results["MLflow 3+ runs with data_sha256"] = pass_sha
    print(f"[{'PASS' if pass_alias else 'FAIL'}] Section D: MLflow Model Registry (@champion alias assigned)")
    print(f"[{'PASS' if pass_versions else 'FAIL'}] Section E: MLflow Retrained Versions (>= 2 versions in registry)")
    print(f"[{'PASS' if pass_sha else 'FAIL'}] Section F: MLflow Data Provenance (data_sha256 logged in runs)")

    # Check 5: holdout predictions
    preds_path = root / "predictions" / "holdout_predictions.csv"
    pass_preds = False
    if preds_path.exists():
        try:
            df_p = pd.read_csv(preds_path)
            pass_preds = (
                len(df_p) == 250 and
                list(df_p.columns) == ["record_id", "prediction"] and
                df_p["prediction"].isnull().sum() == 0 and
                df_p["record_id"].isnull().sum() == 0
            )
        except Exception:
            pass_preds = False
    results["Holdout Predictions (250 rows, valid cols)"] = pass_preds
    print(f"[{'PASS' if pass_preds else 'FAIL'}] Section G: Holdout Predictions (250 rows, record_id,prediction)")

    # Check 6: Exported champion model
    model_path = root / "models" / "model.joblib"
    pass_model = model_path.exists()
    results["models/model.joblib exists"] = pass_model
    print(f"[{'PASS' if pass_model else 'FAIL'}] Section H: Exported Champion Model (models/model.joblib)")

    # Check 7: Monitoring CSV reports
    psi_csv = root / "reports" / "psi.csv"
    mae_csv = root / "reports" / "mae_by_group.csv"
    pass_reports = psi_csv.exists() and mae_csv.exists()
    results["Stage 4 reports (psi.csv, mae_by_group.csv)"] = pass_reports
    print(f"[{'PASS' if pass_reports else 'FAIL'}] Section I: Stage 4 Drift & Error Reports (psi.csv, mae_by_group.csv)")

    print("=" * 70)
    all_passed = all(results.values())
    if all_passed:
        print("ALL CRITICAL SELF-CHECKS PASSED! Project ready for grading.")
    else:
        failed = [k for k, v in results.items() if not v]
        print(f"WARNING: {len(failed)} self-checks failed: {failed}")
    print("=" * 70)

    return results


if __name__ == "__main__":
    run_self_checks()
