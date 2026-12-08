"""FastAPI inference service for the distilled Fashion-MNIST student (ONNX Runtime).

    cd Lab10
    python -m uvicorn service.main:app --port 8000
"""
import hashlib
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from .monitoring import RequestLogger
from .preprocessing import InputError, image_features, softmax, validate_image

ROOT = Path(__file__).resolve().parent.parent
CFG = yaml.safe_load(open(ROOT / "config.yaml"))


class PredictRequest(BaseModel):
    image: list          # 28 x 28 floats, normalised (see service/preprocessing.py)


def _hash(b):
    return hashlib.sha256(b).hexdigest()[:16]


def create_app(model_path=None, log_path=None, clock=None):
    model_path = Path(model_path or os.environ.get("LAB10_MODEL_PATH") or ROOT / CFG["model"]["path"])
    log_path = Path(log_path or os.environ.get("LAB10_LOG_PATH") or ROOT / CFG["logging"]["path"])
    classes = CFG["model"]["classes"]
    request_log = RequestLogger(log_path, clock)

    @asynccontextmanager
    async def lifespan(app):
        # the model is loaded once, when the server starts, and shared by all requests
        so = ort.SessionOptions()
        so.intra_op_num_threads = CFG["model"]["ort_threads"]
        so.inter_op_num_threads = 1
        app.state.session = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])
        app.state.input_name = app.state.session.get_inputs()[0].name
        app.state.model_sha256 = _hash(model_path.read_bytes())
        app.state.model_loads = getattr(app.state, "model_loads", 0) + 1
        app.state.requests_served = 0
        yield

    app = FastAPI(title="Fashion-MNIST inference service", lifespan=lifespan)
    app.state.model_loads = 0

    def bad_request(message, started, raw=b""):
        request_log.log(status=400, input_hash=_hash(raw), prediction=None, confidence=None,
                        latency_ms=round((time.perf_counter() - started) * 1e3, 3), error=message)
        return JSONResponse(status_code=400, content={"error": "invalid_input", "detail": message})

    @app.exception_handler(RequestValidationError)
    async def on_validation_error(request: Request, exc: RequestValidationError):
        raw = await request.body()
        first = exc.errors()[0] if exc.errors() else {}
        message = f"request body must be JSON like {{\"image\": [[...28 numbers...] x 28]}} ({first.get('msg', 'invalid body')})"
        return bad_request(message, time.perf_counter(), raw)

    @app.get("/health")
    def health():
        return {"status": "ok", "model": CFG["model"]["name"], "model_sha256": app.state.model_sha256,
                "model_loads": app.state.model_loads, "requests_served": app.state.requests_served}

    @app.post("/predict")
    def predict(req: PredictRequest):
        t0 = time.perf_counter()
        try:
            x = validate_image(req.image)
        except InputError as e:
            return bad_request(str(e), t0, str(req.image)[:2000].encode())
        logits = app.state.session.run(None, {app.state.input_name: x})[0][0]
        probs = softmax(logits)
        pred = int(probs.argmax())
        conf = float(probs[pred])
        latency = (time.perf_counter() - t0) * 1e3
        mean, std = image_features(x)
        app.state.requests_served += 1
        request_log.log(status=200, input_hash=_hash(x.tobytes()), prediction=pred, confidence=round(conf, 6),
                        latency_ms=round(latency, 3), mean=round(mean, 6), std=round(std, 6))
        return {"prediction": pred, "label": classes[pred], "confidence": conf,
                "probabilities": [float(p) for p in probs], "latency_ms": latency}

    return app
