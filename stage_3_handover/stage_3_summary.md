# Stage 3 Summary: FastAPI Service, Docker, CI/CD & Kubernetes

## 1. Objective
Containerize and deploy the trained bus delay model as a robust, production-grade microservice. This includes developing a FastAPI application with Pydantic request validation enforcing client business rules, standardizing structured stdout JSON logging, authoring an optimized multi-layer Dockerfile (`mp094-api:1.0`), configuring an automated GitHub Actions CI pipeline, and defining declarative Kubernetes Deployment and Service manifests with health probes.

## 2. Architecture & File Layout
```text
G025_MP094/
├── app/
│   └── main.py                  # FastAPI service with /health and /predict
├── k8s/
│   ├── deployment.yaml          # Kubernetes Deployment (2 replicas, probes)
│   └── service.yaml             # Kubernetes Service (port 80 -> 8000)
├── src/
│   └── bus_delay/
│       └── logging_utils.py     # JSON logging formatter (stdout only)
├── tests/
│   ├── test_api.py              # TestClient tests for endpoints & rules
│   └── test_k8s_files.py        # Manifest specification validation tests
├── .github/
│   └── workflows/
│       └── ci.yml               # Automated GitHub Actions test pipeline
├── Dockerfile                   # Python 3.12-slim production container
├── .dockerignore                # Image footprint optimization excludes
└── docs/
    └── stage_3_summary.md       # Stage 3 architecture and viva report
```

## 3. Technologies Used
- **FastAPI**: Asynchronous web framework for high-throughput prediction serving.
- **Pydantic v2**: Strict payload contract definition and client boundary validation.
- **Python Standard Logging**: Custom structured JSON formatter writing strictly to `sys.stdout`.
- **Docker**: Containerization using `python:3.12-slim` with dependency layer caching.
- **Kubernetes (k8s)**: Container orchestration with Pod replicas, Service port mapping (80 -> 8000), and automated health monitoring.
- **GitHub Actions**: Continuous integration running unit tests on every pull request and push to `main`.

## 4. Implementation Details

### 4.1 Endpoint Contracts & Business Rules (`app/main.py`)
- **`GET /health`**: Returns `{"status": "ok", "model_loaded": true}` for Kubernetes readiness/liveness probes.
- **`POST /predict`**: Accepts the exact 8 departure features:
  - `route_km: float = Field(..., ge=1.5)` -> **Rule 2**: Values < 1.5 rejected as typing errors (HTTP 422).
  - `temp_c: float = Field(..., le=70.0)` -> **Rule 1**: Temperatures > 70.0 rejected as impossible (HTTP 422).
  - `stops: int`, `passengers: int`, `hour: int (0..23)`, `driver_exp_yr: int`.
  - `weather: Literal["clear", "rain", "fog"]`, `depot_zone: Literal["North", "South", "East"]`.
- The endpoint formats the input into a single-row DataFrame, executes `model.predict()`, and returns `{"prediction": <minutes>}` rounded to 2 decimals.

### 4.2 Structured JSON Logging (`src/bus_delay/logging_utils.py`)
- Custom `JSONFormatter` writing strictly to `stdout`.
- Emits one single JSON line per prediction:
  ```json
  {"timestamp": "2026-11-29 20:30:15", "level": "INFO", "service": "mp094-api", "event": "prediction", "inputs": {"route_km": 15.2, "stops": 20, "passengers": 35, "hour": 8, "temp_c": 28.5, "driver_exp_yr": 5, "weather": "clear", "depot_zone": "North"}, "prediction": 19.85, "latency_ms": 3.42}
  ```
- Excludes any personally identifiable information (PII).

### 4.3 Containerization (`Dockerfile`)
- Base image: `python:3.12-slim`.
- Optimization: `requirements.txt` is copied and installed *before* copying application code to leverage Docker layer caching.
- Exposes port `8000` and starts `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- `.dockerignore` excludes unnecessary files (`.git`, `mlruns`, `data`, `tests`, `docs`, `*.csv`) to keep the image minimal.

### 4.4 Kubernetes Declarations (`k8s/`)
- **Deployment (`mp094-api`)**:
  - `replicas: 2`.
  - Labels match selector: `app: mp094-api`.
  - Readiness probe: HTTP GET `/health` on port 8000 (`initialDelaySeconds: 5`, `periodSeconds: 10`).
  - Liveness probe: HTTP GET `/health` on port 8000 (`initialDelaySeconds: 20`, `periodSeconds: 20`).
  - Liveness initial delay (20s) is longer than readiness (5s) to allow runtime initialization before considering restarts.
- **Service (`mp094-svc`)**:
  - Target selector: `app: mp094-api`.
  - External port `80` forwarding to container `targetPort: 8000`.

## 5. Likely Viva Questions & Answers

1. **Why do we validate business rules (like `temp_c <= 70` and `route_km >= 1.5`) in Pydantic rather than inside the endpoint function?**
   *Answer*: Pydantic validates inputs at the API gateway layer before request data ever reaches business logic. Invalid inputs immediately return a standardized HTTP 422 Unprocessable Entity error, protecting the model from garbage data and preventing unexpected runtime exceptions.

2. **Why must the liveness probe wait longer (`initialDelaySeconds: 20`) than the readiness probe (`initialDelaySeconds: 5`)?**
   *Answer*: Readiness checks whether the container is ready to accept user traffic; if it fails, Kubernetes simply stops routing traffic to that pod. Liveness checks whether the container is dead or hung; if it fails, Kubernetes forcefully kills and restarts the pod. Liveness must wait longer to prevent killing a container that is still legitimately initializing or loading heavy ML model weights into memory.

3. **Why do we log structured JSON to stdout instead of writing to a local log file?**
   *Answer*: In containerized and cloud-native environments (such as Kubernetes or Docker), containers are ephemeral. Writing to local files risks disk exhaustion and loses logs upon pod termination. Writing structured JSON to stdout follows 12-Factor App principles, allowing container log drivers (like Fluentd, Promtail, or Datadog) to ingest, index, and query logs centrally.

4. **What does HTTP 422 mean compared to HTTP 400?**
   *Answer*: HTTP 400 (Bad Request) typically indicates malformed syntax (e.g. invalid JSON syntax). HTTP 422 (Unprocessable Entity) indicates that the syntax is valid JSON, but the semantic contents violate domain schema constraints (e.g. temperature exceeding 70°C or an unknown weather category).

5. **How does the Dockerfile ensure fast rebuilds during development?**
   *Answer*: By copying and installing `requirements.txt` in a separate step before copying application code. Because dependencies change infrequently, Docker caches the expensive `pip install` layer, allowing code changes to rebuild in under a second.

6. **What is the purpose of Kubernetes Service port 80 forwarding to targetPort 8000?**
   *Answer*: Standard web traffic runs over port 80 (HTTP). The Service abstracts the internal application port (8000) so consumers and ingress controllers can call the service on standard port 80 without exposing container internals.

7. **How does the CI pipeline run without committing raw data to Git?**
   *Answer*: The test suite uses synthetic in-memory fixtures (mock DataFrames and TestClient mocks) that run self-contained within the GitHub Actions runner in under 5 seconds, requiring zero external data pulls or credentials.

8. **What happens if a request provides an unexpected weather category like `"snowy"`?**
   *Answer*: Because `weather` is defined as `Literal["clear", "rain", "fog"]`, Pydantic rejects `"snowy"` with HTTP 422, returning a clear error specifying the allowed categories.
