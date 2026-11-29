FROM python:3.12-slim

WORKDIR /app

# Install dependencies before copying application code for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application, package source, and exported champion model
COPY app/ app/
COPY src/ src/
COPY models/ models/
COPY params.yaml .

# Set Python module search path
ENV PYTHONPATH=/app/src
ENV MODEL_PATH=/app/models/model.joblib

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
