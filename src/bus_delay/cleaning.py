"""
Data cleaning pipeline for Bhopal City Bus Delay dataset.

Author / Contributor: Brajraj Mahajan (S24CSEU2543)
Stage: Stage 2 - Data Cleaning, Model Training & MLflow
Group: G025 | Problem: MP094
"""

from pathlib import Path
import numpy as np
import pandas as pd
from bus_delay.config import get_project_root, load_params


def clean_train(df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """
    Sanitize and clean raw training data based on Stage 1 findings.
    
    Fixes applied (strictly based on proved anomalies):
    1. Leaking column: Excluded from feature set.
    2. Unit mixup: East depot recorded route_km in meters; divide by factor 1000.
    3. Sentinel value: passengers == -999 replaced with np.nan (imputed downstream).
    4. Duplicate rows: Extra copies dropped via drop_duplicates.
    5. Stuck sensor: stops frozen at 8 between 2026-03-14 and 2026-04-05 set to np.nan.
    
    Args:
        df: Raw training DataFrame.
        params: Configuration dictionary (loads from params.yaml if None).
        
    Returns:
        pd.DataFrame: Sanitized training dataset.
    """
    if params is None:
        params = load_params()
        
    cleaned = df.copy()
    
    # 1. Drop duplicate rows
    initial_rows = len(cleaned)
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    duplicates_removed = initial_rows - len(cleaned)
    
    # 2. Fix unit mixup in route_km for East depot
    unit_cfg = params.get("cleaning", {}).get("unit_mixup", {})
    mixup_col = unit_cfg.get("column", "route_km")
    group_val = unit_cfg.get("group_value", "East")
    factor = unit_cfg.get("factor", 1000)
    
    if mixup_col in cleaned.columns and "depot_zone" in cleaned.columns:
        east_mask = cleaned["depot_zone"] == group_val
        cleaned.loc[east_mask, mixup_col] = cleaned.loc[east_mask, mixup_col] / factor
        
    # 3. Replace sentinel values in passengers with NaN
    sentinel_cfg = params.get("cleaning", {}).get("sentinel", {})
    sentinel_col = sentinel_cfg.get("column", "passengers")
    sentinel_val = sentinel_cfg.get("value", -999)
    if sentinel_col in cleaned.columns:
        cleaned.loc[cleaned[sentinel_col] == sentinel_val, sentinel_col] = np.nan
        
    # 4. Handle stuck sensor on stops: replace stuck period values with NaN
    stuck_cfg = params.get("cleaning", {}).get("stuck_sensor", {})
    stuck_col = stuck_cfg.get("column", "stops")
    start_d = stuck_cfg.get("start_date", "2026-03-14")
    end_d = stuck_cfg.get("end_date", "2026-04-05")
    
    if stuck_col in cleaned.columns and "date" in cleaned.columns:
        date_series = pd.to_datetime(cleaned["date"])
        stuck_mask = (date_series >= pd.to_datetime(start_d)) & (date_series <= pd.to_datetime(end_d))
        cleaned.loc[stuck_mask, stuck_col] = np.nan
        
    # Assertions to ensure sanitization integrity
    assert cleaned.duplicated().sum() == 0, "Cleaned dataset contains residual duplicates!"
    assert (cleaned["passengers"] == sentinel_val).sum() == 0, "Sentinel values still present!"
    assert cleaned["route_km"].max() <= 50.0, f"route_km contains unnormalized values: max is {cleaned['route_km'].max()}"
    assert cleaned["delay_min"].max() <= 100.0, "delay_min contains anomalous targets!"
    
    print(f"Cleaning complete: {duplicates_removed} duplicates dropped, final shape {cleaned.shape}.")
    return cleaned


def save_clean_train(
    raw_path: str | None = None, 
    out_path: str | None = None
) -> pd.DataFrame:
    """
    Load raw train, apply clean_train, and save to data/processed/train_clean.csv.
    """
    params = load_params()
    root = get_project_root()
    
    if raw_path is None:
        raw_path = params["raw_data"]["train_path"]
    if out_path is None:
        out_path = params["processed_data"]["train_clean_path"]
        
    raw_full = root / raw_path if not Path(raw_path).is_absolute() else Path(raw_path)
    out_full = root / out_path if not Path(out_path).is_absolute() else Path(out_path)
    
    out_full.parent.mkdir(parents=True, exist_ok=True)
    
    df_raw = pd.read_csv(raw_full)
    df_clean = clean_train(df_raw, params=params)
    df_clean.to_csv(out_full, index=False)
    print(f"Saved cleaned train data to {out_full}")
    return df_clean


def load_clean_train() -> pd.DataFrame:
    """Load cleaned training data (generating it if missing)."""
    params = load_params()
    root = get_project_root()
    clean_path = root / params["processed_data"]["train_clean_path"]
    if not clean_path.exists():
        return save_clean_train()
    return pd.read_csv(clean_path)


def load_later() -> pd.DataFrame:
    """Load raw later.csv (which is already clean)."""
    params = load_params()
    root = get_project_root()
    later_path = root / params["raw_data"]["later_path"]
    return pd.read_csv(later_path)


if __name__ == "__main__":
    save_clean_train()
