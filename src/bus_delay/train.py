"""
Model training, evaluation, and MLflow experiment tracking.

Author / Contributor: Brajraj Mahajan (S24CSEU2543)
Stage: Stage 2 - Data Cleaning, Model Training & MLflow
Group: G025 | Problem: MP094
"""

from pathlib import Path
import joblib
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from bus_delay.cleaning import load_clean_train, load_later
from bus_delay.config import get_project_root, load_params
from bus_delay.features import create_pipeline, get_feature_names
from bus_delay.write_findings import update_findings


def prepare_train_val_data(val_ratio: float = 0.2):
    """
    Load cleaned training data and split into time-aware train/val sets.
    Uses the latest dates for validation.
    """
    df = load_clean_train()
    df = df.sort_values("date").reset_index(drop=True)
    
    n_val = int(len(df) * val_ratio)
    train_slice = df.iloc[:-n_val].copy()
    val_slice = df.iloc[-n_val:].copy()
    
    features = get_feature_names()["all"]
    target = "delay_min"
    
    X_train = train_slice[features]
    y_train = train_slice[target]
    X_val = val_slice[features]
    y_val = val_slice[target]
    
    df_later = load_later()
    X_later = df_later[features]
    y_later = df_later[target]
    
    return X_train, y_train, X_val, y_val, X_later, y_later


def train_and_track_models():
    """
    Train 3 candidate models, log parameters and MAE metrics to MLflow,
    select best model, register version 1 with alias champion, and export model.joblib.
    """
    params = load_params()
    root = get_project_root()
    
    tracking_uri = params["tracking"]["tracking_uri"]
    exp_name = params["tracking"]["experiment_name"]
    model_name = params["tracking"]["registered_model_name"]
    data_sha = params["data_sha256"]
    
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(exp_name)
    
    X_train, y_train, X_val, y_val, X_later, y_later = prepare_train_val_data()
    
    candidates = [
        (
            "Ridge",
            Ridge(alpha=params["model_candidates"]["ridge"]["alpha"]),
            {"alpha": params["model_candidates"]["ridge"]["alpha"]}
        ),
        (
            "RandomForest",
            RandomForestRegressor(
                n_estimators=params["model_candidates"]["random_forest"]["n_estimators"],
                max_depth=params["model_candidates"]["random_forest"]["max_depth"],
                random_state=params["seed"]
            ),
            {
                "n_estimators": params["model_candidates"]["random_forest"]["n_estimators"],
                "max_depth": params["model_candidates"]["random_forest"]["max_depth"]
            }
        ),
        (
            "GradientBoosting",
            GradientBoostingRegressor(
                n_estimators=params["model_candidates"]["gradient_boosting"]["n_estimators"],
                learning_rate=params["model_candidates"]["gradient_boosting"]["learning_rate"],
                max_depth=params["model_candidates"]["gradient_boosting"]["max_depth"],
                random_state=params["seed"]
            ),
            {
                "n_estimators": params["model_candidates"]["gradient_boosting"]["n_estimators"],
                "learning_rate": params["model_candidates"]["gradient_boosting"]["learning_rate"],
                "max_depth": params["model_candidates"]["gradient_boosting"]["max_depth"]
            }
        )
    ]
    
    best_run_id = None
    best_mae = float("inf")
    best_pipe = None
    
    print("Beginning MLflow Experiment Tracking...")
    for model_type, regressor, hp in candidates:
        pipeline = create_pipeline(regressor)
        
        with mlflow.start_run(run_name=f"v1_{model_type}") as run:
            run_id = run.info.run_id
            print(f"\n--- Training {model_type} (Run ID: {run_id}) ---")
            
            pipeline.fit(X_train, y_train)
            
            y_val_pred = pipeline.predict(X_val)
            y_later_pred = pipeline.predict(X_later)
            
            mae_valid = float(mean_absolute_error(y_val, y_val_pred))
            mae_later = float(mean_absolute_error(y_later, y_later_pred))
            
            print(f"Validation MAE: {mae_valid:.4f} min | Later MAE: {mae_later:.4f} min")
            
            mlflow.log_param("data_sha256", data_sha)
            mlflow.log_param("model_type", model_type)
            for k, v in hp.items():
                mlflow.log_param(k, v)
                
            mlflow.log_metric("mae_valid", round(mae_valid, 4))
            mlflow.log_metric("mae_later", round(mae_later, 4))
            
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                serialization_format="cloudpickle"
            )
            
            if mae_valid < best_mae:
                best_mae = mae_valid
                best_run_id = run_id
                best_pipe = pipeline
                best_model_type = model_type
                
    print(f"\nBest Model: {best_model_type} with Validation MAE {best_mae:.4f} (Run ID: {best_run_id})")
    
    # Register the best model as Version 1
    model_uri = f"runs:/{best_run_id}/model"
    reg_model = mlflow.register_model(model_uri, model_name)
    version = int(reg_model.version)
    
    client = MlflowClient(tracking_uri=tracking_uri)
    client.set_registered_model_alias(model_name, "champion", version)
    print(f"Registered model '{model_name}' Version {version} with alias 'champion'.")
    
    # Export champion to models/model.joblib
    export_path = root / params["export"]["model_path"]
    export_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, export_path)
    print(f"Exported champion model to {export_path}")
    
    # Update findings.yaml tracking block
    tracking_info = {
        "experiment_name": exp_name,
        "best_run_id": best_run_id,
        "registered_model_name": model_name,
        "champion_version": version
    }
    update_findings(tracking_info=tracking_info)
    print("Updated reports/findings.yaml with tracking metadata.")
    
    return best_run_id, best_mae


if __name__ == "__main__":
    train_and_track_models()
