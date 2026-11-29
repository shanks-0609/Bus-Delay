"""
Population Stability Index (PSI) drift monitoring and group-wise error analysis.

Author / Contributor: Yudhishthir Garg (S24CSEU2560)
Stage: Stage 4 - Monitoring, Retraining, Promotion & Holdout Predictions
Group: G025 | Problem: MP094
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error

from bus_delay.cleaning import load_clean_train, load_later
from bus_delay.config import get_project_root, load_params
from bus_delay.features import create_pipeline


def psi(expected: np.ndarray | pd.Series | list, actual: np.ndarray | pd.Series | list, bins: int = 10) -> float:
    """
    Calculate the Population Stability Index (PSI) between a reference (expected)
    distribution and a monitoring (actual) distribution.

    Mathematical Formula:
        PSI = \\sum_{i=1}^{k} (a_i - e_i) \\times \\ln\\left(\\frac{a_i}{e_i}\\right)

    Where:
        - k is the number of quantile-based bins derived from the reference distribution.
        - e_i is the proportion of observations in bin i for the reference (expected) distribution.
        - a_i is the proportion of observations in bin i for the monitoring (actual) distribution.
        - Zero proportions are smoothed with a tiny epsilon (1e-4) to prevent division by zero or undefined logarithms.

    Standard Interpretation:
        - PSI < 0.10: Insignificant drift; distributions are stable.
        - 0.10 <= PSI <= 0.25: Moderate drift; slight changes detected.
        - PSI > 0.25: Significant / Large drift; action or model retraining warranted.

    Args:
        expected: Baseline / reference distribution (e.g., cleaned training set).
        actual: Production / monitoring distribution (e.g., later.csv).
        bins: Target number of quantile bins (default: 10).

    Returns:
        float: Calculated PSI value rounded to float precision.
    """
    exp = np.asarray(expected, dtype=float)
    act = np.asarray(actual, dtype=float)

    # Filter out NaNs for clean quantile evaluation
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]

    if len(exp) == 0 or len(act) == 0:
        return 0.0

    # Build quantile-based bin edges from the expected distribution
    quantiles = np.linspace(0, 1, bins + 1)
    edges = np.percentile(exp, quantiles * 100)
    edges = np.unique(edges)

    # Edge case: feature is constant or has fewer than 2 distinct quantiles
    if len(edges) < 2:
        return 0.0

    # Open first and last edges to cover all possible outlier ranges
    edges[0] = -np.inf
    edges[-1] = np.inf

    # Calculate frequency counts in each bin
    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    # Compute empirical probability distributions
    e = exp_counts / len(exp)
    a = act_counts / len(act)

    # Handle zero shares using epsilon smoothing
    eps = 1e-4
    e = np.where(e == 0, eps, e)
    a = np.where(a == 0, eps, a)

    # Compute PSI using the formula
    psi_value = float(np.sum((a - e) * np.log(a / e)))
    return max(0.0, psi_value)


def get_v1_model(df_train: pd.DataFrame | None = None):
    """
    Return the deterministic baseline v1 model (Ridge) fitted strictly on cleaned train.csv.
    """
    if df_train is None:
        df_train = load_clean_train()
    params = load_params()
    features = params["features"]["all"]
    target = params["target"]
    alpha = params["model_candidates"]["ridge"]["alpha"]

    pipe_v1 = create_pipeline(Ridge(alpha=alpha))
    pipe_v1.fit(df_train[features], df_train[target])
    return pipe_v1


def compute_psi_all(
    df_train: pd.DataFrame | None = None,
    df_later: pd.DataFrame | None = None,
    save_report: bool = True
) -> tuple[dict[str, float], str, pd.DataFrame]:
    """
    Compute PSI for all numeric features comparing cleaned train against later.csv.

    Args:
        df_train: Cleaned training DataFrame (loads if None).
        df_later: Monitoring DataFrame (loads if None).
        save_report: Whether to write reports/psi.csv.

    Returns:
        tuple containing:
            - dict of {feature_name: psi_value} rounded to 4 decimals
            - name of most drifted feature
            - summary DataFrame with columns [feature, psi, drift_level]
    """
    params = load_params()
    root = get_project_root()

    if df_train is None:
        df_train = load_clean_train()
    if df_later is None:
        df_later = load_later()

    numeric_cols = params.get("features", {}).get("numeric", [
        "route_km", "stops", "passengers", "hour", "temp_c", "driver_exp_yr"
    ])

    results = []
    psi_dict = {}

    for col in numeric_cols:
        val = psi(df_train[col], df_later[col], bins=10)
        rounded_val = round(val, 4)
        psi_dict[col] = rounded_val

        if rounded_val < 0.10:
            level = "small (stable)"
        elif rounded_val <= 0.25:
            level = "moderate"
        else:
            level = "large (drifted)"

        results.append({
            "feature": col,
            "psi": rounded_val,
            "drift_level": level
        })

    df_report = pd.DataFrame(results).sort_values("psi", ascending=False).reset_index(drop=True)
    most_drifted = df_report.iloc[0]["feature"]

    if save_report:
        out_path = root / "reports" / "psi.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_report.to_csv(out_path, index=False)
        print(f"Saved drift analysis to {out_path}")

    print("\n--- Population Stability Index (PSI) Drift Results ---")
    print(df_report.to_string(index=False))
    print(f"Most Drifted Feature: '{most_drifted}' (PSI = {psi_dict[most_drifted]})\n")

    return psi_dict, most_drifted, df_report


def compute_group_mae(
    model=None,
    df_later: pd.DataFrame | None = None,
    save_report: bool = True
) -> tuple[dict[str, float], str, pd.DataFrame]:
    """
    Evaluate baseline model (v1) error across operational groups (depot zones) on later.csv.

    Args:
        model: Trained v1 pipeline model (trains/loads v1 if None).
        df_later: Monitoring DataFrame (loads if None).
        save_report: Whether to write reports/mae_by_group.csv.

    Returns:
        tuple containing:
            - dict of {depot_zone: mae} with exact keys 'North', 'South', 'East'
            - name of worst served group
            - summary DataFrame
    """
    params = load_params()
    root = get_project_root()

    if df_later is None:
        df_later = load_later()

    if model is None:
        model = get_v1_model()

    features = params.get("features", {}).get("all")
    target = params.get("target", "delay_min")

    df_eval = df_later.copy()
    df_eval["prediction"] = model.predict(df_eval[features])

    zones = ["North", "South", "East"]
    group_results = []
    mae_dict = {}

    for zone in zones:
        sub = df_eval[df_eval["depot_zone"] == zone]
        if len(sub) > 0:
            err = float(mean_absolute_error(sub[target], sub["prediction"]))
            rounded_err = round(err, 4)
        else:
            rounded_err = 0.0

        mae_dict[zone] = rounded_err
        group_results.append({
            "depot_zone": zone,
            "row_count": len(sub),
            "mae": rounded_err
        })

    df_group = pd.DataFrame(group_results).sort_values("mae", ascending=False).reset_index(drop=True)
    worst_group = df_group.iloc[0]["depot_zone"]

    if save_report:
        out_path = root / "reports" / "mae_by_group.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df_group.to_csv(out_path, index=False)
        print(f"Saved group error analysis to {out_path}")

    print("\n--- Model v1 MAE by Depot Zone on later.csv ---")
    print(df_group.to_string(index=False))
    print(f"Worst Served Depot Group: '{worst_group}' (MAE = {mae_dict[worst_group]:.4f} min)\n")

    return mae_dict, worst_group, df_group


if __name__ == "__main__":
    compute_psi_all()
    compute_group_mae()
