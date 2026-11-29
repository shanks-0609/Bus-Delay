"""
Unit tests for Stage 2: Data Cleaning, Feature Pipeline, and Model Training.
Tests execute entirely on synthetic in-memory DataFrames without touching raw disk CSVs.

Author / Contributor: Brajraj Mahajan (S24CSEU2543)
Stage: Stage 2
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from bus_delay.cleaning import clean_train
from bus_delay.features import create_pipeline, get_feature_names


def test_cleaning_drops_duplicates():
    df = pd.DataFrame({
        "record_id": ["R1", "R1", "R2"],
        "date": ["2026-01-01", "2026-01-01", "2026-01-02"],
        "route_km": [15.0, 15.0, 20.0],
        "stops": [10, 10, 12],
        "passengers": [25, 25, 30],
        "hour": [8, 8, 9],
        "temp_c": [25.0, 25.0, 26.0],
        "driver_exp_yr": [5, 5, 6],
        "weather": ["clear", "clear", "fog"],
        "depot_zone": ["North", "North", "South"],
        "delay_min": [10.0, 10.0, 12.0]
    })
    cleaned = clean_train(df)
    assert len(cleaned) == 2
    assert cleaned.duplicated().sum() == 0


def test_cleaning_fixes_unit_mixup():
    df = pd.DataFrame({
        "record_id": ["R1", "R2"],
        "date": ["2026-01-01", "2026-01-02"],
        "route_km": [15.0, 15000.0],
        "stops": [10, 12],
        "passengers": [25, 30],
        "hour": [8, 9],
        "temp_c": [25.0, 26.0],
        "driver_exp_yr": [5, 6],
        "weather": ["clear", "fog"],
        "depot_zone": ["North", "East"],
        "delay_min": [10.0, 12.0]
    })
    cleaned = clean_train(df)
    east_km = cleaned.loc[cleaned["depot_zone"] == "East", "route_km"].iloc[0]
    assert east_km == 15.0


def test_cleaning_replaces_sentinel_with_nan():
    df = pd.DataFrame({
        "record_id": ["R1", "R2"],
        "date": ["2026-01-01", "2026-01-02"],
        "route_km": [15.0, 18.0],
        "stops": [10, 12],
        "passengers": [-999, 40],
        "hour": [8, 9],
        "temp_c": [25.0, 26.0],
        "driver_exp_yr": [5, 6],
        "weather": ["clear", "fog"],
        "depot_zone": ["North", "South"],
        "delay_min": [10.0, 12.0]
    })
    cleaned = clean_train(df)
    assert pd.isna(cleaned.loc[cleaned["record_id"] == "R1", "passengers"].iloc[0])


def test_cleaning_handles_stuck_sensor():
    df = pd.DataFrame({
        "record_id": ["R1", "R2"],
        "date": ["2026-03-20", "2026-05-01"],
        "route_km": [15.0, 18.0],
        "stops": [8, 14],
        "passengers": [30, 40],
        "hour": [8, 9],
        "temp_c": [25.0, 26.0],
        "driver_exp_yr": [5, 6],
        "weather": ["clear", "fog"],
        "depot_zone": ["North", "South"],
        "delay_min": [10.0, 12.0]
    })
    cleaned = clean_train(df)
    assert pd.isna(cleaned.loc[cleaned["record_id"] == "R1", "stops"].iloc[0])
    assert cleaned.loc[cleaned["record_id"] == "R2", "stops"].iloc[0] == 14


def test_feature_list_matches_api_contract():
    features = get_feature_names()
    expected_8_features = [
        "route_km", "stops", "passengers", "hour",
        "temp_c", "driver_exp_yr", "weather", "depot_zone"
    ]
    assert features["all"] == expected_8_features


def test_pipeline_fit_and_predict():
    X = pd.DataFrame({
        "route_km": [10.5, 15.0, 22.0, np.nan],
        "stops": [12, 15, np.nan, 20],
        "passengers": [np.nan, 35, 50, 42],
        "hour": [8, 12, 17, 21],
        "temp_c": [24.0, 31.5, 29.0, 22.0],
        "driver_exp_yr": [3, 8, 12, 5],
        "weather": ["clear", "rain", "fog", "clear"],
        "depot_zone": ["North", "South", "East", "North"]
    })
    y = pd.Series([12.0, 16.5, 24.0, 19.5])
    
    pipeline = create_pipeline(Ridge(alpha=1.0))
    pipeline.fit(X, y)
    
    preds = pipeline.predict(X)
    assert len(preds) == len(X)
    assert not np.isnan(preds).any()
