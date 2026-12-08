"""Drift demonstration: 5 simulated days of traffic through the real service (in-process), days 3-5 are shifted
(brightness +0.6, clipped to the valid range). Writes logs/drift_demo/{requests,alerts}.jsonl, results/drift_demo.txt
and results/drift_demo.png.

    cd Lab10
    python monitoring/simulate_drift.py
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "monitoring"))
from check_drift import describe, load_reference, run  # noqa: E402
from service.app import create_app  # noqa: E402
from service.drift import read_requests, retrain_decision  # noqa: E402
from service.preprocessing import HIGH, LOW, normalize_uint8  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "config.yaml"))
DEMO = ROOT / "logs" / "drift_demo"
DEMO.mkdir(parents=True, exist_ok=True)
for f in ["requests.jsonl", "alerts.jsonl"]:
    (DEMO / f).unlink(missing_ok=True)

SHIFT, PER_DAY, DAYS, SHIFTED_FROM = 0.6, 300, 5, 3
START = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc)
rng = np.random.default_rng(42)
RAW = ROOT.parent / "data" / "FashionMNIST" / "raw"      # full Fashion-MNIST test set (10 000 images) from Lab 8
images = np.frombuffer((RAW / "t10k-images-idx3-ubyte").read_bytes(), np.uint8, offset=16).reshape(-1, 28, 28)
labels = np.frombuffer((RAW / "t10k-labels-idx1-ubyte").read_bytes(), np.uint8, offset=8)
day = {"i": 0}
tick = {"n": 0}


def clock():
    tick["n"] += 1
    return START + timedelta(days=day["i"], seconds=10 * (tick["n"] % PER_DAY))
app = create_app(log_path=DEMO / "requests.jsonl", clock=clock)

base_acc = CFG["lab8"]["test_accuracy"]
daily, out = [], []
with TestClient(app) as client:
    for day["i"] in range(DAYS):
        shifted = day["i"] + 1 >= SHIFTED_FROM
        idx = rng.choice(len(images), PER_DAY, replace=False)
        correct = 0
        for i in idx:
            x = normalize_uint8(images[i])
            if shifted:
                x = np.clip(x + SHIFT, LOW, HIGH).astype(np.float32)
            r = client.post("/predict", json={"image": x.tolist()})
            correct += int(r.json()["prediction"] == int(labels[i]))
        acc = correct / PER_DAY
        recs = [r for r in read_requests(DEMO / "requests.jsonl") if r["ts"].startswith((START + timedelta(days=day["i"])).strftime("%Y-%m-%d"))]
        res = run(recs, DEMO / "alerts.jsonl", f"day {day['i'] + 1}")
        daily.append(res)
        dec = retrain_decision([r["alert"] for r in daily], acc, base_acc, CFG["retraining"]["consecutive_alert_days"],
                               CFG["retraining"]["max_accuracy_drop"])
        dec_drift = retrain_decision([r["alert"] for r in daily], consecutive_days=CFG["retraining"]["consecutive_alert_days"])
        out.append(f"day {day['i'] + 1} ({'SHIFTED +%.1f' % SHIFT if shifted else 'normal'}), {len(recs)} requests, "
                   f"labelled accuracy {acc:.3f}\n{describe(res)}\n  drift alert: {res['alert']}\n"
                   f"  retraining (drift rule only, 3 consecutive days): {'TRIGGER' if dec_drift['retrain'] else 'no'}\n"
                   f"  retraining (drift rule + accuracy rule): "
                   f"{'TRIGGER - ' + '; '.join(dec['reasons']) if dec['retrain'] else 'no'}")
text = "\n".join(out)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "drift_demo.txt").write_text(text + "\n", encoding="utf-8")
print(text)

ref = load_reference()
all_recs = read_requests(DEMO / "requests.jsonl")
by_day = lambda k: np.array([r["mean"] for r in all_recs if r["ts"].startswith((START + timedelta(days=k)).strftime("%Y-%m-%d"))])    # noqa: E731
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
bins = np.linspace(-0.9, 1.6, 40)
ax[0].hist(ref["mean"], bins, density=True, alpha=0.5, label="training reference")
ax[0].hist(by_day(0), bins, density=True, histtype="step", lw=2, label="day 1 (normal)")
ax[0].hist(by_day(DAYS - 1), bins, density=True, histtype="step", lw=2, label="day 5 (shifted)")
ax[0].set_xlabel("per-image mean of normalised pixels"); ax[0].set_ylabel("density"); ax[0].legend(fontsize=8)
x = np.arange(1, DAYS + 1)
ax[1].bar(x, [r["features"]["mean"]["psi"] for r in daily], color=["#4c78a8" if i + 1 < SHIFTED_FROM else "#d62728" for i in range(DAYS)])
ax[1].axhline(CFG["drift"]["psi_threshold"], color="k", ls="--", label="PSI alert threshold 0.2")
ax[1].set_xlabel("day"); ax[1].set_ylabel("PSI of the mean feature"); ax[1].legend()
fig.tight_layout(); fig.savefig(ROOT / "results" / "drift_demo.png", dpi=150)
