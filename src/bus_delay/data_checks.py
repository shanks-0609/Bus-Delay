"""
Data quality checks for Bhopal City Bus Delay dataset.
Identifies seven potential data problems and outputs findings in dictionary format.

Author / Contributor: Shashank Solaiappan (S24CSEU2692)
Group: G025 | Problem: MP094
"""

from typing import Any

import numpy as np
import pandas as pd


def check_leaking_column(
    train: pd.DataFrame, holdout: pd.DataFrame, target_col: str = "delay_min"
) -> dict[str, Any]:
    """
    Check for leaking columns present in train but absent from holdout
    that correlate heavily with the target.

    Args:
        train: Training DataFrame.
        holdout: Holdout DataFrame.
        target_col: Name of target column.

    Returns:
        Dict formatted for findings.yaml data_issues.leaking_column.
    """
    missing_cols = [
        c for c in train.columns if c not in holdout.columns and c != target_col
    ]
    leaking_col = None

    for col in missing_cols:
        if pd.api.types.is_numeric_dtype(train[col]) and target_col in train.columns:
            corr = train[[col, target_col]].dropna().corr().iloc[0, 1]
            diff = (train[col] - train[target_col]).abs().mean()
            # If correlation > 0.98 or mean abs diff < 1.0, it's a data leak
            if corr > 0.98 or diff < 1.0:
                leaking_col = col
                break

    if leaking_col:
        return {"present": True, "column": leaking_col}
    return {"present": False, "column": None}


def check_unit_mixup(
    train: pd.DataFrame,
    group_col: str = "depot_zone",
    standard_factors: list[int] | None = None,
) -> dict[str, Any]:
    """
    Check if one depot_zone recorded a numeric column in a different unit
    (e.g., meters instead of kilometers, factor 1000).

    Args:
        train: Training DataFrame.
        group_col: Categorical group column to check across.
        standard_factors: Recognized standard conversion factors.

    Returns:
        Dict formatted for findings.yaml data_issues.unit_mixup.
    """
    if standard_factors is None:
        standard_factors = [10, 12, 60, 100, 1000]

    numeric_cols = train.select_dtypes(include=[np.number]).columns
    if group_col not in train.columns:
        return {"present": False, "column": None, "group_value": None, "factor": None}

    groups = train[group_col].dropna().unique()
    if len(groups) < 2:
        return {"present": False, "column": None, "group_value": None, "factor": None}

    for col in numeric_cols:
        if col in ["record_id", "delay_min", "delay_logged_by_conductor"]:
            continue

        group_means = train.groupby(group_col)[col].mean()
        if len(group_means) < 2:
            continue

        # Compare pairwise between groups or find outlier group compared to the minimum mean
        min_grp_mean = group_means.min()
        if min_grp_mean <= 0:
            continue

        for grp, val in group_means.items():
            ratio = val / min_grp_mean
            for f in standard_factors:
                if 0.8 * f <= ratio <= 1.2 * f:
                    return {
                        "present": True,
                        "column": col,
                        "group_value": str(grp),
                        "factor": int(f),
                    }

    return {"present": False, "column": None, "group_value": None, "factor": None}


def check_sentinel_value(
    train: pd.DataFrame, candidate_sentinels: list[int] | None = None
) -> dict[str, Any]:
    """
    Check for impossible sentinel numbers used in place of blank/missing entries
    (e.g., -1, -999, 999, 9999).

    Args:
        train: Training DataFrame.
        candidate_sentinels: List of sentinel values to inspect.

    Returns:
        Dict formatted for findings.yaml data_issues.sentinel_value.
    """
    if candidate_sentinels is None:
        candidate_sentinels = [-999, -1, 999, 9999]

    numeric_cols = train.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col in ["delay_min", "delay_logged_by_conductor"]:
            continue
        val_counts = train[col].value_counts()
        for sentinel in candidate_sentinels:
            if sentinel in val_counts.index:
                cnt = int(val_counts[sentinel])
                if cnt >= 5:
                    return {
                        "present": True,
                        "column": col,
                        "value": sentinel,
                        "count": cnt,
                    }

    return {"present": False, "column": None, "value": None, "count": None}


def check_duplicates(train: pd.DataFrame) -> dict[str, Any]:
    """
    Check for duplicate rows in training data.

    Args:
        train: Training DataFrame.

    Returns:
        Dict formatted for findings.yaml data_issues.duplicate_rows.
    """
    extra_copies = int(train.duplicated().sum())
    if extra_copies > 0:
        return {"present": True, "count": extra_copies}
    return {"present": False, "count": 0}


def check_stuck_sensor(
    train: pd.DataFrame, date_col: str = "date", min_run_length: int = 20
) -> dict[str, Any]:
    """
    Check for sensors reporting the exact same repeated value for an extended run of dates.

    Args:
        train: Training DataFrame.
        date_col: Date column name.
        min_run_length: Minimum number of consecutive rows to consider stuck.

    Returns:
        Dict formatted for findings.yaml data_issues.stuck_sensor.
    """
    if date_col not in train.columns:
        return {"present": False, "column": None, "start_date": None, "end_date": None}

    df_sorted = train.sort_values(date_col).copy()
    numeric_cols = df_sorted.select_dtypes(include=[np.number]).columns

    for col in numeric_cols:
        if col in ["delay_min", "delay_logged_by_conductor"]:
            continue

        runs = (df_sorted[col] != df_sorted[col].shift()).cumsum()
        counts = df_sorted.groupby(runs).size()
        max_run = counts.max()

        if max_run >= min_run_length:
            max_id = counts.idxmax()
            sub = df_sorted[runs == max_id]
            start_d = str(sub[date_col].iloc[0])
            end_d = str(sub[date_col].iloc[-1])
            # Return dates formatted YYYY-MM-DD
            start_date_str = pd.to_datetime(start_d).strftime("%Y-%m-%d")
            end_date_str = pd.to_datetime(end_d).strftime("%Y-%m-%d")
            return {
                "present": True,
                "column": col,
                "start_date": start_date_str,
                "end_date": end_date_str,
            }

    return {"present": False, "column": None, "start_date": None, "end_date": None}


def check_target_typos(
    train: pd.DataFrame, target_col: str = "delay_min", gap_threshold: float = 3.0
) -> dict[str, Any]:
    """
    Check if a cluster of target values was typed 10x too big,
    separated by an empty gap from the normal distribution.

    Args:
        train: Training DataFrame.
        target_col: Name of target column.
        gap_threshold: Multiplier threshold or empty gap indicator.

    Returns:
        Dict formatted for findings.yaml data_issues.target_typos.
    """
    if target_col not in train.columns:
        return {"present": False, "count": None}

    sorted_delays = train[target_col].dropna().sort_values().reset_index(drop=True)
    if len(sorted_delays) < 20:
        return {"present": False, "count": None}

    sorted_delays.diff()
    # A 10x typo group will leave a large gap relative to standard variance (e.g. diff > 100 or huge jump)
    q75 = sorted_delays.quantile(0.75)
    q25 = sorted_delays.quantile(0.25)
    iqr = q75 - q25

    outliers = sorted_delays[sorted_delays > q75 + 10 * iqr]
    if len(outliers) > 0 and len(outliers) < 0.05 * len(sorted_delays):
        return {"present": True, "count": len(outliers)}

    return {"present": False, "count": None}


def check_spelling_variants(
    train: pd.DataFrame, clean_reference: pd.DataFrame | None = None
) -> dict[str, Any]:
    """
    Check for text columns with spelling variants (e.g. typos, casing, trailing spaces).

    Args:
        train: Training DataFrame.
        clean_reference: Clean reference DataFrame (later.csv).

    Returns:
        Dict formatted for findings.yaml data_issues.spelling_variants.
    """
    text_cols = train.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        if col in ["record_id", "date"]:
            continue

        raw_vals = train[col].dropna().unique()
        norm_vals = train[col].dropna().astype(str).str.strip().str.lower().unique()

        if len(raw_vals) > len(norm_vals):
            return {"present": True, "column": col, "true_levels": len(norm_vals)}

        if clean_reference is not None and col in clean_reference.columns:
            ref_levels = clean_reference[col].dropna().unique()
            if len(raw_vals) > len(ref_levels):
                return {"present": True, "column": col, "true_levels": len(ref_levels)}

    return {"present": False, "column": None, "true_levels": None}


def run_all_checks(
    train_path: str = "data/raw/train.csv",
    later_path: str = "data/raw/later.csv",
    holdout_path: str = "data/raw/holdout_features.csv",
) -> dict[str, Any]:
    """
    Execute all 7 data checks and return the complete data_issues dictionary.

    Args:
        train_path: Path to raw train.csv.
        later_path: Path to raw later.csv.
        holdout_path: Path to raw holdout_features.csv.

    Returns:
        Dict containing all 7 issues.
    """
    train = pd.read_csv(train_path)
    later = pd.read_csv(later_path)
    holdout = pd.read_csv(holdout_path)

    issues = {
        "leaking_column": check_leaking_column(train, holdout),
        "unit_mixup": check_unit_mixup(train),
        "sentinel_value": check_sentinel_value(train),
        "duplicate_rows": check_duplicates(train),
        "stuck_sensor": check_stuck_sensor(train),
        "target_typos": check_target_typos(train),
        "spelling_variants": check_spelling_variants(train, later),
    }
    return issues
