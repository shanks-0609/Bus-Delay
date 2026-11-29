"""
Tests for FastAPI application, validation rules, and structured JSON logging.
Uses Starlette TestClient with in-memory pipeline mock so no CSVs are required.

Author / Contributor: Pranjal Raj (S24CSEU2546)
Stage: Stage 3
"""

import json
import logging
from unittest.mock import MagicMock
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app, PredictRequest
import app.main as app_main


@pytest.fixture
def client():
    # Provide a simple mock predictor if model is unloaded in CI
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([18.55])
    original_model = app_main.model
    app_main.model = mock_model
    
    with TestClient(app) as test_client:
        yield test_client
        
    app_main.model = original_model


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_predict_valid_payload(client):
    payload = {
        "route_km": 15.2,
        "stops": 20,
        "passengers": 35,
        "hour": 8,
        "temp_c": 28.5,
        "driver_exp_yr": 5,
        "weather": "clear",
        "depot_zone": "North"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "prediction" in data
    assert isinstance(data["prediction"], float)
    assert data["prediction"] > 0


def test_rule_1_temp_c_rejection(client):
    # Rule 1: temp_c > 70 must return 422
    payload = {
        "route_km": 15.2,
        "stops": 20,
        "passengers": 35,
        "hour": 8,
        "temp_c": 75.0,  # Invalid: > 70
        "driver_exp_yr": 5,
        "weather": "clear",
        "depot_zone": "North"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_rule_2_route_km_rejection(client):
    # Rule 2: route_km < 1.5 must return 422
    payload = {
        "route_km": 1.0,  # Invalid: < 1.5
        "stops": 20,
        "passengers": 35,
        "hour": 8,
        "temp_c": 25.0,
        "driver_exp_yr": 5,
        "weather": "clear",
        "depot_zone": "North"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422


def test_missing_or_invalid_categorical_fields(client):
    # Missing required field
    payload = {
        "route_km": 15.2,
        "stops": 20
    }
    assert client.post("/predict", json=payload).status_code == 422

    # Invalid weather option
    payload_bad_weather = {
        "route_km": 15.2,
        "stops": 20,
        "passengers": 35,
        "hour": 8,
        "temp_c": 25.0,
        "driver_exp_yr": 5,
        "weather": "snowy",  # Invalid
        "depot_zone": "North"
    }
    assert client.post("/predict", json=payload_bad_weather).status_code == 422


def test_json_logging_format(client, caplog):
    import io
    import logging
    from bus_delay.logging_utils import JSONFormatter
    
    # Test formatter directly and with caplog
    formatter = JSONFormatter()
    record = logging.LogRecord(
        name="mp094-api",
        level=logging.INFO,
        pathname="app/main.py",
        lineno=100,
        msg="Prediction generated successfully",
        args=(),
        exc_info=None
    )
    record.event = "prediction"
    record.inputs = {"route_km": 15.2}
    record.prediction = 19.85
    record.latency_ms = 4.5
    
    formatted = formatter.format(record)
    parsed = json.loads(formatted)
    assert parsed["service"] == "mp094-api"
    assert parsed["event"] == "prediction"
    assert parsed["prediction"] == 19.85
    assert parsed["inputs"]["route_km"] == 15.2
    
    # And verify endpoint executes successfully
    payload = {
        "route_km": 15.2,
        "stops": 20,
        "passengers": 35,
        "hour": 8,
        "temp_c": 28.5,
        "driver_exp_yr": 5,
        "weather": "clear",
        "depot_zone": "North"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
