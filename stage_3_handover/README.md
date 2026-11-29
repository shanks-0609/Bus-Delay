# Stage 3 Handover & Setup for Pranjal Raj (`S24CSEU2546`)

Welcome Pranjal! This folder contains all tested, verified, and complete files for **Stage 3: FastAPI Service, Docker, CI/CD and Kubernetes**.

---

## 1. What's Inside This Handover Folder
- `main.py`: FastAPI application serving `/health` and `/predict`, enforcing strict Pydantic rules (`temp_c <= 70.0`, `route_km >= 1.5`).
- `logging_utils.py`: Structured JSON logging to `sys.stdout` for prediction monitoring.
- `Dockerfile` & `.dockerignore`: Production container definition (`mp094-api:1.0`).
- `ci.yml`: GitHub Actions CI workflow running pytest on push/PR.
- `deployment.yaml` & `service.yaml`: Kubernetes manifests with 2 replicas, probes, and port 80 -> 8000 forwarding.
- `test_api.py`: TestClient unit tests for `/health`, `/predict`, 422 validations, and JSON logging.
- `test_k8s_files.py`: Specification tests validating Kubernetes manifests.
- `stage_3_summary.md`: Complete viva questions, answers, and architecture documentation.

---

## 2. One-Command Setup & Verification

When you are ready, run this command to copy the files into place and run tests:

```powershell
# Copy files into project:
Copy-Item stage_3_handover/main.py app/main.py
Copy-Item stage_3_handover/logging_utils.py src/bus_delay/logging_utils.py
Copy-Item stage_3_handover/test_api.py tests/test_api.py
Copy-Item stage_3_handover/test_k8s_files.py tests/test_k8s_files.py
Copy-Item stage_3_handover/Dockerfile Dockerfile
Copy-Item stage_3_handover/.dockerignore .dockerignore
New-Item -ItemType Directory -Force -Path '.github/workflows', 'k8s'
Copy-Item stage_3_handover/ci.yml .github/workflows/ci.yml
Copy-Item stage_3_handover/deployment.yaml k8s/deployment.yaml
Copy-Item stage_3_handover/service.yaml k8s/service.yaml
Copy-Item stage_3_handover/stage_3_summary.md docs/stage_3_summary.md

# Run test suite:
python -m pytest -v
```

---

## 3. How to Commit from Your Own GitHub Account

Configure your identity on your machine:
```bash
git config user.name "Pranjal Raj"
git config user.email "your-github-email@example.com"
```

Stage and commit:
```bash
git add app/main.py src/bus_delay/logging_utils.py Dockerfile .dockerignore
git add .github/workflows/ci.yml k8s/ tests/test_api.py tests/test_k8s_files.py docs/stage_3_summary.md

git commit -m "feat(stage-3): implement FastAPI prediction service, Dockerfile, CI workflow, and Kubernetes manifests"
git push origin main
```
