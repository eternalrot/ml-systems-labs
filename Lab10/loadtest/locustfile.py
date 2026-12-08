"""Locust user: posts normalised fixed test images to /predict with no think time (closed loop).
Every request's exact latency is also written to the CSV named in LOCUST_RAW_CSV (Locust's own CSV rounds to whole ms)."""
import csv
import os
from pathlib import Path

import numpy as np
from locust import HttpUser, constant, events, task

ROOT = Path(__file__).resolve().parent.parent
d = np.load(ROOT / "tests/data/regression_1000.npz")
BODIES = [{"image": (((img.astype(np.float32) / 255.0 - 0.2860) / 0.3530)).tolist()} for img in d["images"][:50]]
RAW = []


class Client(HttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.i = 0

    @task
    def predict(self):
        self.i += 1
        self.client.post("/predict", json=BODIES[self.i % len(BODIES)], name="POST /predict")


@events.request.add_listener
def collect(request_type, name, response_time, response_length, exception, **kw):
    RAW.append((response_time, 0 if exception is None else 1))


@events.quitting.add_listener
def dump(environment, **kw):
    path = os.environ.get("LOCUST_RAW_CSV")
    if path:
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["latency_ms", "failed"])
            w.writerows(RAW)
