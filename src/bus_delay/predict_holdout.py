"""
Batch inference pipeline for holdout dataset using champion model.

Author / Contributor: Yudhishthir Garg (S24CSEU2560)
Stage: Stage 4 - Monitoring, Retraining, Promotion & Holdout Predictions
Group: G025 | Problem: MP094
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from bus_delay.config import get_project_root, load_params
from bus_delay.features import get_feature_names


def validate_holdout_predictions(
    df_preds: pd.DataFrame,
    df_holdout_raw: pd.DataFrame | None = None,
    expected_rows: int = 250
) -> bool:
    """
    Validate that holdout predictions comply with strict submission criteria:
    1. Exactly 250 rows.
    2. Exactly 2 columns: ['record_id', 'prediction'].
    3. No NaN, null, or infinite values.
    4. All record IDs match holdout_features.csv exactly in identical order.
    5. Predictions are finite and fall within plausible numerical ranges.

    Args:
        df_preds: Prediction DataFrame to validate.
        df_holdout_raw: Original holdout features DataFrame (loads if None).
        expected_rows: Expected row count (default: 250).

    Returns:
        bool: True if all checks pass, raises AssertionError otherwise.
    """
    if df_preds is None:
        raise ValueError("df_preds cannot be None")

    # 1. Check exact columns
    expected_cols = ["record_id", "prediction"]
    assert list(df_preds.columns) == expected_cols, (
        f"Columns mismatch: expected {expected_cols}, got {list(df_preds.columns)}"
    )

    # 2. Check row count
    assert len(df_preds) == expected_rows, (
        f"Row count mismatch: expected {expected_rows}, got {len(df_preds)}"
    )

    # 3. Check nulls / NaNs
    assert df_preds["record_id"].isnull().sum() == 0, "Null record_id detected in predictions!"
    assert df_preds["prediction"].isnull().sum() == 0, "NaN predictions detected!"
    assert np.all(np.isfinite(df_preds["prediction"])), "Non-finite values detected in predictions!"

    # 4. Check IDs match reference holdout
    if df_holdout_raw is not None:
        assert list(df_preds["record_id"]) == list(df_holdout_raw["record_id"]), (
            "record_id sequence does not match holdout features exactly!"
        )

    # 5. Check plausible range (delay in minutes: between 0 and 120 min)
    min_pred = float(df_preds["prediction"].min())
    max_pred = float(df_preds["prediction"].max())
    assert 0.0 <= min_pred <= 100.0, f"Minimum prediction {min_pred} is out of plausible range [0, 100]"
    assert 0.0 <= max_pred <= 120.0, f"Maximum prediction {max_pred} is out of plausible range [0, 120]"

    return True


def predict_holdout(
    holdout_path: str | Path | None = None,
    output_path: str | Path | None = None,
    model=None
) -> pd.DataFrame:
    """
    Load the champion model and generate predictions on holdout_features.csv.

    Args:
        holdout_path: Path to holdout_features.csv (loads from params if None).
        output_path: Destination path for holdout_predictions.csv.
        model: Loaded model pipeline (loads models/model.joblib if None).

    Returns:
        pd.DataFrame: Validated DataFrame of predictions.
    """
    params = load_params()
    root = get_project_root()

    if holdout_path is None:
        holdout_path = root / params["raw_data"]["holdout_path"]
    else:
        holdout_path = Path(holdout_path)

    if output_path is None:
        output_path = root / "predictions" / "holdout_predictions.csv"
    else:
        output_path = Path(output_path)

    if model is None:
        model_path = root / params.get("export", {}).get("model_path", "models/model.joblib")
        model = joblib.load(model_path)

    # Load holdout features
    df_holdout = pd.read_csv(holdout_path)
    features = get_feature_names()["all"]

    # Generate predictions using ONLY the 8 standard features
    X_holdout = df_holdout[features]
    preds = model.predict(X_holdout)

    df_out = pd.DataFrame({
        "record_id": df_holdout["record_id"],
        "prediction": np.round(preds, 4)
    })

    # Validate output
    validate_holdout_predictions(df_out, df_holdout_raw=df_holdout, expected_rows=250)

    # Save to file
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_path, index=False)
    print(f"Generated {len(df_out)} predictions saved to {output_path}")
    print(f"Prediction summary: min={df_out['prediction'].min():.4f}, max={df_out['prediction'].max():.4f}, mean={df_out['prediction'].mean():.4f}")

    return df_out


if __name__ == "__main__":
    predict_holdout()
