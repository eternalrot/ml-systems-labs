# Project: Adult income classifier (baseline milestone)

![python](https://img.shields.io/badge/python-3.11-blue) ![pytorch](https://img.shields.io/badge/PyTorch-2.3.1-orange) ![status](https://img.shields.io/badge/status-deployed_prototype-green)

Baseline model and data pipeline for the individual project of the ML Systems course (Vistula University, Pavlo Budko, ID 72591).

## Layout
```
Project/
  data_pipeline/   Lab 4 pipeline (ingest, validation, leakage-free cleaning, hash, data card)
  src/train_baseline.py
  models/baseline.pt        trained baseline (MLP 107-128-64-1)
  metrics.json              accuracy, F1, AUC, size, latency, data hashes, environment
  src/export_onnx.py        baseline.pt -> models/baseline.onnx (checked against PyTorch)
  service/app.py            FastAPI prototype: raw Adult record in, probability of income > 50K out
  tests/test_service.py     API tests
```

## Run
```bash
cd Project
python data_pipeline/src/run_pipeline.py     # writes data/processed/*.csv (not committed)
python src/train_baseline.py                 # writes models/baseline.pt and metrics.json
```

## Constraints (from the proposal)
Latency at most 50 ms and model size at most 5 MB; `metrics.json` records both and whether they are met.

## Deployed prototype (Lab 10 milestone)
```bash
cd Project
python src/export_onnx.py                                   # once, writes models/baseline.onnx
python -m pytest -q tests                                   # 8 API tests
python -m uvicorn service.app:app --port 8001
curl -X POST localhost:8001/predict -H "content-type: application/json" -d @service/example_request.json
```
The service takes the 14 raw UCI Adult fields, applies the fitted Lab 4 preprocessing pipeline (`data_pipeline/results/preprocessor.joblib`)
and the ONNX model (test accuracy 0.863, same as `metrics.json`), and returns the probability of income > 50K. Unknown categories,
out-of-range numbers and missing fields give HTTP 400.
