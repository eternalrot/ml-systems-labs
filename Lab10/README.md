# Lab 10: Deployment and MLOps

![python](https://img.shields.io/badge/python-3.11-blue) ![fastapi](https://img.shields.io/badge/FastAPI-0.111-009688) ![onnxruntime](https://img.shields.io/badge/ONNX_Runtime-1.18-green) [![Lab 10 CI](https://github.com/eternalrot/ml-systems-labs/actions/workflows/lab10-ci.yml/badge.svg)](https://github.com/eternalrot/ml-systems-labs/actions/workflows/lab10-ci.yml)

REST service for the distilled Fashion-MNIST student (ONNX Runtime), with tests, CI, a load test and drift monitoring.
Pavlo Budko, ID 72591, ML Systems, Vistula University. Write-up: `report.md`.

## Layout
```
Lab10/
  service/            FastAPI app (app.py), input schema + preprocessing, request logger, drift + retraining policy
  model/              distilled_student_fp32.onnx (415 KB, Lab 8 accuracy 0.9043)
  tests/              unit, API and regression tests (+ 1000 fixed test images, one deliberately broken model)
  loadtest/           Locust file and the runner for 1, 10, 50, 100 users
  monitoring/         check_drift.py, simulate_drift.py
  reference/          training reference for drift (per-image mean/std of 5000 training images)
  logs/drift_demo/    request log and alerts of the drift demonstration
  results/            load-test table and plots, drift demo output
.github/workflows/lab10-ci.yml   (repo root) installs dependencies and runs pytest on every push
```

## Run the service
```bash
cd Lab10
pip install -r requirements.txt
python -m uvicorn service.main:app --port 8000
```
```bash
curl localhost:8000/health
python - <<'PY'
import json, numpy as np, urllib.request
d = np.load("tests/data/regression_1000.npz")
x = ((d["images"][0] / 255 - 0.2860) / 0.3530).tolist()           # 28x28 normalised float32
req = urllib.request.Request("http://localhost:8000/predict", json.dumps({"image": x}).encode(), {"content-type": "application/json"})
print(urllib.request.urlopen(req).read().decode())
PY
```
Input: `{"image": [[...28 floats...] x 28]}`, normalised as `(pixel/255 - 0.2860) / 0.3530`, so each value is in `[-0.810, 2.023]`.
Output: `prediction`, `label`, `confidence` and the 10 class `probabilities`. Wrong shape, non-numbers, NaN or out-of-range values give HTTP 400 with a message.
Every request is appended to `logs/requests.jsonl`.

## Tests, load test, drift
```bash
python -m pytest -v                                   # 32 tests (unit, API, regression on 1000 images)
pip install -r requirements-loadtest.txt
python loadtest/run_loadtest.py                       # 1, 10, 50, 100 users -> results/loadtest.csv / .png (about 3 min)
python monitoring/simulate_drift.py                   # 5 simulated days, days 3-5 shifted -> logs/drift_demo, results/drift_demo.*
python monitoring/check_drift.py                      # check the live logs/requests.jsonl
```
