"""
Unit tests for Stage 1 data checks.
Uses synthetic in-memory DataFrames without touching raw disk CSVs.
"""

import pandas as pd

from bus_delay.data_checks import (
    check_duplicates,
    check_leaking_column,
    check_sentinel_value,
    check_spelling_variants,
    check_stuck_sensor,
    check_target_typos,
    check_unit_mixup,
)


def test_check_leaking_column():
    train_df = pd.DataFrame(
        {
            "route_km": [10.0, 15.0, 20.0],
            "delay_logged_by_conductor": [12.1, 14.9, 19.8],
            "delay_min": [12.0, 15.0, 20.0],
        }
    )
    holdout_df = pd.DataFrame({"route_km": [10.0, 15.0, 20.0]})

    res = check_leaking_column(train_df, holdout_df, target_col="delay_min")
    assert res["present"] is True
    assert res["column"] == "delay_logged_by_conductor"


def test_check_unit_mixup():
    train_df = pd.DataFrame(
        {
            "depot_zone": ["North", "North", "East", "East"],
            "route_km": [15.0, 16.0, 15000.0, 16000.0],
        }
    )
    res = check_unit_mixup(train_df, group_col="depot_zone")
    assert res["present"] is True
    assert res["column"] == "route_km"
    assert res["group_value"] == "East"
    assert res["factor"] == 1000


def test_check_sentinel_value():
    train_df = pd.DataFrame({"passengers": [25, 30, -999, -999, -999, -999, -999, 40]})
    res = check_sentinel_value(train_df, candidate_sentinels=[-999, -1])
    assert res["present"] is True
    assert res["column"] == "passengers"
    assert res["value"] == -999
    assert res["count"] == 5


def test_check_duplicates():
    train_df = pd.DataFrame({"id": [1, 2, 2, 3, 3, 3]})
    res = check_duplicates(train_df)
    assert res["present"] is True
    assert res["count"] == 3


def test_check_stuck_sensor():
    train_df = pd.DataFrame(
        {"date": [f"2026-03-{i:02d}" for i in range(1, 25)], "stops": [8] * 24}
    )
    res = check_stuck_sensor(train_df, date_col="date", min_run_length=20)
    assert res["present"] is True
    assert res["column"] == "stops"
    assert res["start_date"] == "2026-03-01"
    assert res["end_date"] == "2026-03-24"


def test_check_target_typos_absent():
    train_df = pd.DataFrame({"delay_min": [10.0, 12.0, 14.5, 15.0, 18.2, 20.1, 22.0]})
    res = check_target_typos(train_df)
    assert res["present"] is False
    assert res["count"] is None


def test_check_spelling_variants_absent():
    train_df = pd.DataFrame({"weather": ["clear", "rain", "fog", "clear"]})
    res = check_spelling_variants(train_df)
    assert res["present"] is False
    assert res["column"] is None
