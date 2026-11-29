# STAGE 3: FastAPI service, Dockerfile, green GitHub Actions, Kubernetes, JSON logging

(Context: `00_MASTER_PROMPT.md`. Stages 1 and 2 are finished. Work on Stage 3 ONLY.)

**Goal:** a working prediction service that validates input, logs in JSON, is containerised, tested by CI and described by Kubernetes YAML.
**Done when:** `pytest` is green locally and in GitHub Actions, the container image `mp094-api:1.0` builds (if Docker is available), and the k8s files are correct.

## Tasks

### 3.1 FastAPI app: `app/main.py`
- Load `models/model.joblib` once at startup (path from `params.yaml` or an environment variable with a default).
- Pydantic request model `PredictRequest` with EXACTLY these fields:
  `route_km: float = Field(..., ge=1.5)`, `stops: int`, `passengers: int`, `hour: int = Field(..., ge=0, le=23)`,
  `temp_c: float = Field(..., le=70)`, `driver_exp_yr: int`, `weather: Literal["clear","rain","fog"]`,
  `depot_zone: Literal["North","South","East"]`.
  The two client rules (`temp_c` ≤ 70, `route_km` ≥ 1.5) must live in the `Field(...)` so a violation returns **422**. Do not check them with `if` inside the endpoint.
  Sensible extra limits are fine (for example `stops >= 1`, `passengers >= 0`, `driver_exp_yr >= 0`), but do not make them so tight that normal data fails.
- `POST /predict` → build a one-row DataFrame in the training column order, call `model.predict`, return `{"prediction": <float minutes>}`
  (round to 2 decimals). Add `model_version` to the response if easy.
- `GET /health` → `{"status": "ok"}` (you may add `"model_loaded": true`).
- Keep `app/main.py` small and readable. Put shared helpers (JSON formatter) in `src/bus_delay/logging_utils.py`.

### 3.2 JSON logging
- `logging` module with a custom JSON formatter (use only the standard library: `json`, `logging`).
- Write to **stdout** only (a `StreamHandler(sys.stdout)`), never to a file.
- One JSON line per prediction with keys like: `timestamp`, `level`, `event: "prediction"`, `inputs` (the 8 request fields only), `prediction`, `latency_ms`.
  No personal data. Include the name `mp094-api` as `service`.
- A test must capture the log output (`caplog` or `capsys`) and assert it parses as JSON.

### 3.3 Tests (3+ in total across the repo, at least one with `TestClient`)
`tests/test_api.py`, with the model replaced by a tiny dummy pipeline trained inside the test (or monkeypatch the loaded model) so tests do NOT need the CSVs
or MLflow:
- `/health` returns 200 and `{"status": "ok"}`.
- valid `/predict` returns 200 and a numeric `prediction`.
- `temp_c = 71` returns **422**.
- `route_km = 1.0` returns **422**.
- a missing field returns 422; a bad `weather` value returns 422.
- the JSON log test from 3.2.
Run `pytest -q`; everything green.

### 3.4 Dockerfile and `.dockerignore`
`Dockerfile` (follow the handbook exactly):
```
FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt     # BEFORE copying the code (layer cache)
COPY app/ app/
COPY src/ src/
COPY models/ models/
ENV PYTHONPATH=/app/src
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```
- To keep the image small, make a **serving-only requirement set** if useful (for example `requirements.txt` stays complete and pinned; do not break CI).
  If you do keep a single file, make sure it still installs on python 3.12 and includes everything the tests and the app need.
- `.dockerignore`: `.git`, `.venv`, `__pycache__`, `mlruns`, `mlartifacts`, `data`, `tests`, `docs`, `*.csv`, `.dvc`, `mlflow.db` (the model file is copied explicitly).
- Image name and tag EXACTLY `mp094-api:1.0`: `docker build -t mp094-api:1.0 .` and `docker run -p 8000:8000 mp094-api:1.0` then `curl` /health and /predict.
  If Docker is not available in your environment, say so clearly, do NOT claim it was built, and give the exact commands for the team to run.
- `models/model.joblib` must be committed (the service loads it), so make sure `.gitignore` does not ignore it. Check its size; if it is large, prefer a smaller model.

### 3.5 GitHub Actions: `.github/workflows/ci.yml`
- The file must START with the key `on:` (NOT `true:`). Do not write it with `yaml.safe_dump`; write the text by hand.
```yaml
name: CI
on:
  push:
  pull_request:
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
      - run: pip install -r requirements.txt
      - run: pytest -q
```
- Tests must run without data CSVs, without DVC pull and without network. Run exactly what CI runs on a clean venv locally first (`pip install -r requirements.txt && pytest -q`).
- Make sure `PYTHONPATH`/package import works in CI (add `pip install -e .` via a minimal `pyproject.toml`, or set `PYTHONPATH=src` in `pytest.ini`; choose one and keep it consistent with the Dockerfile).
- The green GitHub run is a human step: tell the team to push and open the Actions tab, and if it is red, to paste the log to you to fix.

### 3.6 Kubernetes: `k8s/deployment.yaml` and `k8s/service.yaml`
Deployment (all names exact):
- `metadata.name: mp094-api`, `spec.replicas: 2`
- labels `app: mp094-api` in `selector.matchLabels` AND `template.metadata.labels` (identical)
- container name `mp094-api`, `image: mp094-api:1.0`, `imagePullPolicy: IfNotPresent`, `containerPort: 8000`
- `readinessProbe`: httpGet `/health` port 8000, `initialDelaySeconds: 5`, `periodSeconds: 10`
- `livenessProbe`: httpGet `/health` port 8000, `initialDelaySeconds: 20` (**longer than readiness**), `periodSeconds: 20`
- small `resources` requests/limits

Service:
- `metadata.name: mp094-svc`, `type: ClusterIP` (or NodePort), `selector: {app: mp094-api}` (must match the pod labels)
- port `80`, `targetPort: 8000`

Validate both files with `yaml.safe_load` in a test (names, replicas, image, ports, selector equality, probes on `/health`, liveness delay > readiness delay).
Keep this as a real test file `tests/test_k8s_files.py` so CI checks it too. (No cluster is needed; the files are what is marked.)

### 3.7 README
Extend the "How to run" section: install, `pytest`, run the API (`uvicorn app.main:app --port 8000`), curl examples (one valid, one 422), docker build/run, kubectl apply.

## Stage 3 checklist
- [ ] `/health` and `/predict` work locally (show a real curl or TestClient output)
- [ ] Both client rules return 422 (shown)
- [ ] JSON log line printed to stdout for a prediction (shown)
- [ ] Dockerfile and `.dockerignore` follow the handbook; image `mp094-api:1.0` built, or the commands are given with an honest note
- [ ] `ci.yml` begins with `on:`, runs on push, installs requirements and runs pytest; local clean-venv run is green
- [ ] k8s YAML names, image, replicas 2, ports 8000/80, selectors, probes all correct and tested
- [ ] `docs/stage_3_summary.md` (request flow diagram in text, what 422 means, why liveness waits longer, 8 viva questions)

## Hand-off
Commit plan for the 4 members, push instructions, and the reminder to check the **green tick** on GitHub Actions
(and the repo must be public). End with: **"Stage 3 complete. Waiting for: Proceed to Stage 4."**
