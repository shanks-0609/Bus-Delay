"""
Model retraining pipeline, MLflow tracking for v2, and promotion decision.

Author / Contributor: Yudhishthir Garg (S24CSEU2560)
Stage: Stage 4 - Monitoring, Retraining, Promotion & Holdout Predictions
Group: G025 | Problem: MP094
"""

from pathlib import Path
import sqlite3
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from bus_delay.cleaning import load_clean_train, load_later
from bus_delay.config import get_project_root, load_params
from bus_delay.features import create_pipeline, get_feature_names
from bus_delay.monitoring import get_v1_model


def split_later(
    df_later: pd.DataFrame | None = None,
    train_ratio: float = 0.7
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Sort later.csv chronologically and perform stable chronological split:
    first 70% as later_train, remaining 30% as later_check.

    Args:
        df_later: Raw later DataFrame (loads if None).
        train_ratio: Fraction to assign to later_train (default: 0.7).

    Returns:
        tuple of (later_train, later_check).
    """
    if df_later is None:
        df_later = load_later()

    # Stable sort by date ascending to prevent temporal leakage
    df_sorted = df_later.sort_values("date", kind="stable").reset_index(drop=True)
    n = len(df_sorted)
    n_train = int(round(train_ratio * n))

    later_train = df_sorted.iloc[:n_train].copy()
    later_check = df_sorted.iloc[n_train:].copy()

    print(f"Total later records: {n}")
    print(f"later_train: {len(later_train)} records (dates: {later_train['date'].min()} to {later_train['date'].max()})")
    print(f"later_check: {len(later_check)} records (dates: {later_check['date'].min()} to {later_check['date'].max()})")

    return later_train, later_check


def evaluate_promotion(mae_v1: float, mae_v2: float, threshold_factor: float = 0.9) -> tuple[bool, str, float]:
    """
    Evaluate the client's promotion rule:
    Promote v2 only if mae_v2 is at least 10% lower than mae_v1:
        mae_v2 <= 0.9 * mae_v1

    Args:
        mae_v1: Error of v1 champion on later_check.
        mae_v2: Error of retrained v2 on later_check.
        threshold_factor: Required factor of v1 MAE (default: 0.9 for 10% improvement).

    Returns:
        tuple of (is_promoted: bool, decision_str: str, improvement_percentage: float).
    """
    improvement_pct = ((mae_v1 - mae_v2) / mae_v1) * 100.0 if mae_v1 > 0 else 0.0
    is_promoted = mae_v2 <= (threshold_factor * mae_v1)
    decision = "promote" if is_promoted else "keep"
    return is_promoted, decision, improvement_pct


def ensure_local_artifact_location(db_path: Path, experiment_name: str, fallback_dir: Path):
    """
    Ensure the MLflow experiment's artifact location points to a valid local directory
    instead of an absolute path from another machine.
    """
    try:
        conn = sqlite3.connect(db_path)
        c = conn.cursor()
        c.execute("SELECT experiment_id, artifact_location FROM experiments WHERE name = ?", (experiment_name,))
        row = c.fetchone()
        if row:
            exp_id, art_loc = row
            fallback_dir.mkdir(parents=True, exist_ok=True)
            local_uri = (fallback_dir / str(exp_id)).resolve().as_uri()
            if not art_loc or not art_loc.startswith("file:"):
                c.execute("UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?", (local_uri, exp_id))
                conn.commit()
            else:
                path_str = art_loc.replace("file:///", "").replace("file:", "")
                if not Path(path_str).exists():
                    c.execute("UPDATE experiments SET artifact_location = ? WHERE experiment_id = ?", (local_uri, exp_id))
                    conn.commit()
        conn.close()
    except Exception as e:
        print(f"Note: artifact location check warning: {e}")


def retrain_and_evaluate(
    df_train: pd.DataFrame | None = None,
    df_later: pd.DataFrame | None = None,
    register_model: bool = True
) -> dict:
    """
    Retrain v2 model on (cleaned train + first 70% of later), evaluate against
    v1 baseline on the last 30% of later (later_check), log to MLflow, and
    apply the client promotion decision rule.

    Returns:
        dict containing:
            - mae_v1_on_check: float
            - mae_v2_on_check: float
            - improvement_pct: float
            - decision: str ('promote' or 'keep')
            - champion_version: int
            - run_id: str
    """
    params = load_params()
    root = get_project_root()

    if df_train is None:
        df_train = load_clean_train()
    if df_later is None:
        df_later = load_later()

    features = get_feature_names()["all"]
    target = params.get("target", "delay_min")
    alpha = params["model_candidates"]["ridge"]["alpha"]
    model_name = params["tracking"]["registered_model_name"]
    exp_name = params["tracking"]["experiment_name"]
    tracking_uri = params["tracking"]["tracking_uri"]
    data_sha = params["data_sha256"]

    # Ensure artifact directory is valid for local SQLite
    db_file = root / "mlflow.db"
    if db_file.exists():
        ensure_local_artifact_location(db_file, exp_name, root / "mlruns")

    # 1. Split later data into training and evaluation slices
    later_train, later_check = split_later(df_later)

    # 2. Combine cleaned train + later_train (v2 training data)
    df_combined = pd.concat([df_train, later_train], ignore_index=True)
    print(f"Combined training set size: {len(df_combined)} records (1000 train + 210 later_train).")

    # 3. Load baseline v1 model (strictly fitted on clean train)
    model_v1 = get_v1_model(df_train)

    # 4. Compute baseline v1 MAE on later_check
    y_check = later_check[target]
    pred_v1_check = model_v1.predict(later_check[features])
    mae_v1_on_check = float(mean_absolute_error(y_check, pred_v1_check))

    # 5. Build and fit v2 model using identical pipeline architecture
    pipe_v2 = create_pipeline(Ridge(alpha=alpha))
    pipe_v2.fit(df_combined[features], df_combined[target])

    # 6. Compute v2 MAE on later_check
    pred_v2_check = pipe_v2.predict(later_check[features])
    mae_v2_on_check = float(mean_absolute_error(y_check, pred_v2_check))

    # 7. Evaluate promotion decision rule
    is_promoted, decision, improvement_pct = evaluate_promotion(mae_v1_on_check, mae_v2_on_check)

    print("\n--- Model Retraining & Evaluation on later_check (30% split) ---")
    print(f"mae_v1_on_check: {mae_v1_on_check:.4f} min")
    print(f"mae_v2_on_check: {mae_v2_on_check:.4f} min")
    print(f"MAE Improvement: {improvement_pct:.2f}% (Promotion threshold: >= 10.00%)")
    print(f"Promotion Decision: '{decision}'")

    # 8. MLflow Tracking & Model Registration
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(exp_name)
    client = MlflowClient(tracking_uri=tracking_uri)

    # Check if version 2 is already registered
    existing_versions = []
    try:
        reg = client.get_registered_model(model_name)
        existing_versions = [int(v.version) for v in reg.latest_versions]
    except Exception:
        pass

    run_id = None
    v2_version = 2

    # Only create a new MLflow run if Version 2 is not yet present
    if 2 not in existing_versions:
        with mlflow.start_run(run_name="v2_retrained_Ridge") as run:
            run_id = run.info.run_id
            print(f"\nLogged retrained model run in MLflow (Run ID: {run_id})")

            mlflow.log_param("data_sha256", data_sha)
            mlflow.log_param("model_type", "Ridge")
            mlflow.log_param("alpha", alpha)
            mlflow.log_param("trained_on", "train+later70")
            mlflow.log_param("train_rows", len(df_combined))
            mlflow.log_param("check_rows", len(later_check))
            mlflow.log_param("promotion_decision", decision)

            mlflow.log_metric("mae_check", round(mae_v2_on_check, 4))
            mlflow.log_metric("mae_v1_check", round(mae_v1_on_check, 4))
            mlflow.log_metric("improvement_pct", round(improvement_pct, 2))

            mlflow.sklearn.log_model(
                sk_model=pipe_v2,
                artifact_path="model",
                serialization_format="cloudpickle"
            )

            if register_model:
                model_uri = f"runs:/{run_id}/model"
                reg_model = mlflow.register_model(model_uri, model_name)
                v2_version = int(reg_model.version)
                print(f"Registered model '{model_name}' Version {v2_version}.")
    else:
        v2_version = 2
        print(f"Found existing registered model '{model_name}' Version 2 in registry.")

    # 9. Update champion alias according to the promotion rule
    if is_promoted:
        champion_version = v2_version
        champion_model = pipe_v2
        client.set_registered_model_alias(model_name, "champion", v2_version)
        print(f"Assigned alias 'champion' -> Version {v2_version} (Promoted).")
    else:
        champion_version = 1
        champion_model = model_v1
        client.set_registered_model_alias(model_name, "champion", 1)
        print("Retained alias 'champion' -> Version 1 (Kept).")

    # 10. Re-export champion model to models/model.joblib
    export_path = root / params.get("export", {}).get("model_path", "models/model.joblib")
    export_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(champion_model, export_path)
    print(f"Exported champion model (v{champion_version}) to {export_path}")

    return {
        "mae_v1_on_check": round(mae_v1_on_check, 4),
        "mae_v2_on_check": round(mae_v2_on_check, 4),
        "improvement_pct": round(improvement_pct, 2),
        "decision": decision,
        "champion_version": champion_version,
        "run_id": run_id
    }


if __name__ == "__main__":
    retrain_and_evaluate()
