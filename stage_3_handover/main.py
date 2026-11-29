"""
FastAPI application for Bhopal City Bus Delay Prediction Service.

Author / Contributor: Pranjal Raj (S24CSEU2546)
Stage: Stage 3 - FastAPI, Docker, CI/CD and Kubernetes
Group: G025 | Problem: MP094
"""

import os
import time
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from bus_delay.config import get_project_root, load_params
from bus_delay.logging_utils import setup_logger

app = FastAPI(
    title="Bhopal City Bus Delay Prediction Service",
    description="MP094 inference API for predicting bus delay minutes at departure.",
    version="1.0.0"
)

logger = setup_logger("mp094-api")

# Global model holder
model = None


class PredictRequest(BaseModel):
    """
    Inference request schema with strict client validation rules.
    1. route_km >= 1.5 (below 1.5 is rejected as typo)
    2. temp_c <= 70.0 (above 70 is rejected as impossible)
    3. hour in 0..23
    4. weather and depot_zone strictly restricted to known categories
    """
    route_km: float = Field(..., ge=1.5, description="Route length in km (ge=1.5)")
    stops: int = Field(..., ge=1, description="Number of stops on route")
    passengers: int = Field(..., ge=0, description="Passenger count at start")
    hour: int = Field(..., ge=0, le=23, description="Departure hour (0-23)")
    temp_c: float = Field(..., le=70.0, description="Ambient temperature (le=70)")
    driver_exp_yr: int = Field(..., ge=0, description="Driver experience in years")
    weather: Literal["clear", "rain", "fog"] = Field(..., description="Weather condition")
    depot_zone: Literal["North", "South", "East"] = Field(..., description="Depot zone")


class PredictResponse(BaseModel):
    prediction: float
    model_version: str = "1.0"


def load_champion_model():
    """Load model artifact from models/model.joblib or configured path."""
    global model
    try:
        params = load_params()
        root = get_project_root()
        model_rel_path = os.getenv("MODEL_PATH", params.get("export", {}).get("model_path", "models/model.joblib"))
        model_path = root / model_rel_path if not Path(model_rel_path).is_absolute() else Path(model_rel_path)
        if model_path.exists():
            model = joblib.load(model_path)
            logger.info("Loaded champion model artifact successfully.")
        else:
            logger.warning(f"Model path {model_path} not found at startup.")
    except Exception as e:
        logger.error(f"Failed to load model artifact: {e}")


@app.on_event("startup")
def startup_event():
    load_champion_model()


@app.get("/health")
def health_check():
    """Liveness and readiness probe endpoint."""
    return {
        "status": "ok",
        "model_loaded": model is not None
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    """
    Generate predicted delay in minutes for the given trip departure inputs.
    Logs structured JSON line to stdout.
    """
    global model
    if model is None:
        load_champion_model()
        if model is None:
            raise HTTPException(status_code=503, detail="Model artifact is not loaded.")

    start_time = time.perf_counter()

    # Build input DataFrame in exact training feature order
    features = [
        "route_km", "stops", "passengers", "hour",
        "temp_c", "driver_exp_yr", "weather", "depot_zone"
    ]
    input_dict = request.model_dump()
    df_input = pd.DataFrame([[input_dict[f] for f in features]], columns=features)

    # Perform inference
    try:
        raw_pred = model.predict(df_input)[0]
        prediction_val = round(float(raw_pred), 2)
    except Exception as e:
        logger.error(f"Inference error: {e}")
        raise HTTPException(status_code=500, detail="Inference calculation failed.")

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    # Structured stdout JSON logging (no PII)
    extra_log = {
        "event": "prediction",
        "inputs": input_dict,
        "prediction": prediction_val,
        "latency_ms": latency_ms
    }
    logger.info("Prediction generated successfully", extra=extra_log)

    return PredictResponse(prediction=prediction_val, model_version="1.0")
