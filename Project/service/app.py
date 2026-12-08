"""Deployed prototype of the project model: Adult income (>50K) classifier behind a REST API.

    cd Project
    python src/export_onnx.py                              # once: models/baseline.pt -> models/baseline.onnx
    python -m uvicorn service.app:app --port 8001
    curl -X POST localhost:8001/predict -H "content-type: application/json" -d @service/example_request.json

The request is a raw record (the 14 UCI Adult fields). The service applies the SAME fitted preprocessing pipeline as
training (data_pipeline/results/preprocessor.joblib), runs the ONNX model and returns the probability of income > 50K.
"""
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data_pipeline" / "src"))          # the pickled preprocessor needs these modules
from schema import CATEGORIES, FEATURES, INT_COLS, RANGES  # noqa: E402

THRESHOLD = 0.5


class PredictRequest(BaseModel):
    record: dict


def validate(record):
    missing = [f for f in FEATURES if f not in record]
    if missing:
        raise ValueError(f"missing fields: {missing}")
    for c in INT_COLS:
        v = record[c]
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{c} must be a number, got {v!r}")
        if c in RANGES and not RANGES[c][0] <= v <= RANGES[c][1]:
            raise ValueError(f"{c}={v} is outside the allowed range {RANGES[c]}")
    for c, allowed in CATEGORIES.items():
        if c in record and record[c] not in allowed:
            raise ValueError(f"{c}={record[c]!r} is not one of the known values")
    return pd.DataFrame([{f: record[f] for f in FEATURES}])


@asynccontextmanager
async def lifespan(app):
    app.state.pre = joblib.load(ROOT / "data_pipeline" / "results" / "preprocessor.joblib")     # loaded once
    app.state.session = ort.InferenceSession(str(ROOT / "models" / "baseline.onnx"), providers=["CPUExecutionProvider"])
    yield


app = FastAPI(title="Adult income service (project prototype)", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def on_bad_body(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"error": "invalid_input", "detail": "body must be {\"record\": {...14 fields...}}"})


@app.get("/health")
def health():
    return {"status": "ok", "model": "MLP 107-128-64-1 (ONNX)"}


@app.post("/predict")
def predict(req: PredictRequest):
    t0 = time.perf_counter()
    try:
        df = validate(req.record)
    except ValueError as e:
        return JSONResponse(status_code=400, content={"error": "invalid_input", "detail": str(e)})
    x = app.state.pre.transform(df).astype(np.float32)
    logit = float(app.state.session.run(None, {"features": x})[0][0, 0])
    p = 1.0 / (1.0 + np.exp(-logit))
    return {"probability_over_50k": p, "prediction": ">50K" if p > THRESHOLD else "<=50K",
            "latency_ms": (time.perf_counter() - t0) * 1e3}
