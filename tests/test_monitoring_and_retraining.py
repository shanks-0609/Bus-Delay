"""
Unit tests for Stage 4: Population Stability Index (PSI), Retraining Promotion Rule, and Holdout Predictions Validation.

All tests operate strictly on synthetic in-memory DataFrames without touching raw disk CSVs.

Author / Contributor: Yudhishthir Garg (S24CSEU2560)
Stage: Stage 4 - Monitoring, Retraining, Promotion & Holdout Predictions
Group: G025 | Problem: MP094
"""

import numpy as np
import pandas as pd
import pytest

from bus_delay.monitoring import psi
from bus_delay.predict_holdout import validate_holdout_predictions
from bus_delay.retrain import evaluate_promotion, split_later


def test_psi_identical_distributions_is_zero():
    """
    Test that PSI between identical distributions is exactly zero.
    """
    np.random.seed(42)
    data = np.random.normal(loc=25.0, scale=5.0, size=500)
    score = psi(data, data, bins=10)
    assert score == pytest.approx(0.0, abs=1e-6), f"Expected 0.0 for identical distributions, got {score}"


def test_psi_shifted_distribution_is_positive():
    """
    Test that PSI between shifted distributions is strictly positive and indicates drift.
    """
    np.random.seed(42)
    reference = np.random.normal(loc=20.0, scale=3.0, size=500)
    shifted = np.random.normal(loc=35.0, scale=3.0, size=500)  # Significant shift

    score = psi(reference, shifted, bins=10)
    assert score > 0.25, f"Expected large drift (PSI > 0.25) for heavily shifted distribution, got {score}"


def test_psi_constant_or_empty_edge_cases():
    """
    Test PSI handling of degenerate inputs (single value or empty arrays).
    """
    assert psi([], []) == 0.0
    assert psi([5.0] * 100, [5.0] * 100) == 0.0


def test_promotion_rule_at_exact_ten_percent_boundary():
    """
    Test promotion rule at the exact 10% lower boundary (mae_v2 = 0.9 * mae_v1):
    Must result in 'promote'.
    """
    mae_v1 = 5.0
    mae_v2_exact = 0.9 * mae_v1  # 4.5

    is_promoted, decision, imp = evaluate_promotion(mae_v1, mae_v2_exact, threshold_factor=0.9)
    assert is_promoted is True, "Expected True when mae_v2 is exactly 10% lower (0.9 * mae_v1)"
    assert decision == "promote"
    assert imp == pytest.approx(10.0, abs=1e-4)


def test_promotion_rule_insufficient_improvement_keeps_v1():
    """
    Test promotion rule when improvement is less than 10% (e.g. 5% improvement):
    Must result in 'keep'.
    """
    mae_v1 = 5.0
    mae_v2_small_imp = 4.75  # 5% lower

    is_promoted, decision, imp = evaluate_promotion(mae_v1, mae_v2_small_imp, threshold_factor=0.9)
    assert is_promoted is False, "Expected False when improvement is only 5% (< 10%)"
    assert decision == "keep"
    assert imp == pytest.approx(5.0, abs=1e-4)


def test_promotion_rule_substantial_improvement_promotes_v2():
    """
    Test promotion rule with substantial improvement (e.g. 30% lower):
    Must result in 'promote'.
    """
    mae_v1 = 5.0
    mae_v2_great = 3.5  # 30% lower

    is_promoted, decision, imp = evaluate_promotion(mae_v1, mae_v2_great, threshold_factor=0.9)
    assert is_promoted is True
    assert decision == "promote"
    assert imp == pytest.approx(30.0, abs=1e-4)


def test_holdout_validator_accepts_valid_predictions():
    """
    Test that validate_holdout_predictions passes for properly formatted synthetic DataFrame.
    """
    synthetic_holdout = pd.DataFrame({
        "record_id": [f"R{i:05d}" for i in range(250)],
        "prediction": np.linspace(15.0, 45.0, 250)
    })
    synthetic_raw = pd.DataFrame({
        "record_id": [f"R{i:05d}" for i in range(250)]
    })

    assert validate_holdout_predictions(synthetic_holdout, df_holdout_raw=synthetic_raw, expected_rows=250) is True


def test_holdout_validator_rejects_wrong_column_names():
    """
    Test that validate_holdout_predictions catches wrong or misspelled column names.
    """
    bad_cols_df = pd.DataFrame({
        "trip_id": [f"R{i:05d}" for i in range(250)],
        "prediction": np.linspace(15.0, 45.0, 250)
    })

    with pytest.raises(AssertionError, match="Columns mismatch"):
        validate_holdout_predictions(bad_cols_df, expected_rows=250)


def test_holdout_validator_rejects_wrong_row_count():
    """
    Test that validate_holdout_predictions catches truncated or extra rows.
    """
    truncated_df = pd.DataFrame({
        "record_id": [f"R{i:05d}" for i in range(100)],
        "prediction": np.linspace(15.0, 45.0, 100)
    })

    with pytest.raises(AssertionError, match="Row count mismatch"):
        validate_holdout_predictions(truncated_df, expected_rows=250)


def test_holdout_validator_rejects_nans():
    """
    Test that validate_holdout_predictions catches NaN predictions.
    """
    nan_df = pd.DataFrame({
        "record_id": [f"R{i:05d}" for i in range(250)],
        "prediction": [np.nan if i == 5 else 25.0 for i in range(250)]
    })

    with pytest.raises(AssertionError, match="NaN predictions detected"):
        validate_holdout_predictions(nan_df, expected_rows=250)


def test_stable_chronological_split():
    """
    Test that split_later sorts chronologically and preserves stable ordering.
    """
    synthetic_later = pd.DataFrame({
        "record_id": ["R3", "R1", "R2", "R4", "R5", "R6", "R7", "R8", "R9", "R10"],
        "date": [
            "2026-07-02", "2026-07-01", "2026-07-01", "2026-07-03", "2026-07-04",
            "2026-07-05", "2026-07-06", "2026-07-07", "2026-07-08", "2026-07-09"
        ]
    })
    train_slice, check_slice = split_later(synthetic_later, train_ratio=0.7)
    assert len(train_slice) == 7
    assert len(check_slice) == 3
    # Check that R1 precedes R2 (stable sort on date 2026-07-01)
    assert list(train_slice["record_id"][:2]) == ["R1", "R2"]
    assert train_slice["date"].max() <= check_slice["date"].min()
