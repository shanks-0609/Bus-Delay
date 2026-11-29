"""
JSON logging utilities for Bhopal City Bus Delay prediction service.

Author / Contributor: Pranjal Raj (S24CSEU2546)
Stage: Stage 3 - FastAPI, Docker, CI/CD and Kubernetes
Group: G025 | Problem: MP094
"""

import json
import logging
import sys
import time
from typing import Any, Dict


class JSONFormatter(logging.Formatter):
    """
    Standard library logging formatter that outputs structured JSON log lines to stdout.
    Omits personal identifiable information.
    """

    def format(self, record: logging.LogRecord) -> str:
        log_data: Dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "service": "mp094-api",
            "message": record.getMessage()
        }

        # Attach custom extra fields if provided
        if hasattr(record, "event"):
            log_data["event"] = record.event
        if hasattr(record, "inputs"):
            log_data["inputs"] = record.inputs
        if hasattr(record, "prediction"):
            log_data["prediction"] = record.prediction
        if hasattr(record, "latency_ms"):
            log_data["latency_ms"] = record.latency_ms

        return json.dumps(log_data)


def setup_logger(name: str = "mp094-api") -> logging.Logger:
    """Configure and return logger with standard stdout JSON handler."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if reloaded
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(JSONFormatter())
        logger.addHandler(handler)

    logger.propagate = False
    return logger
