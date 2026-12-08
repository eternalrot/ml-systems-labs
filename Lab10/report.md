# Lab 10: Deployment and MLOps

**Student:** Pavlo Budko (72591) · seed 42 · Windows 10, i5-14400F, Python 3.11.8, FastAPI 0.111, ONNX Runtime 1.18, Locust 2.28

## 1. Goal
Put a model behind a validated REST API, test it in CI, measure its online latency under concurrency and monitor it for drift.

## 2. Model artifact and schema
I deploy the **distilled student, fp32, ONNX** (`model/distilled_student_fp32.onnx`, 415 KB). In Lab 8 it had test accuracy 0.9043, only 1.1 points below the baseline (0.9152), and it was the chosen variant for Edge and Mobile (0.049 ms per image in ONNX Runtime). A small file is also easy to keep in git, so CI tests the exact artifact that is deployed.
- Input: `{"image": 28 rows x 28 floats}`, float32, normalised with `(pixel/255 - 0.2860) / 0.3530`, so every value is in [-0.810, 2.023].
- Output: `prediction`, `label`, `confidence` and 10 class `probabilities` that sum to 1.

## 3. Service
`POST /predict` and `GET /health`. The ONNX session is created once at startup (`/health` reports `model_loads: 1` and a test checks it). Wrong shape, non-numbers, NaN and out-of-range values return HTTP 400 with a clear message, for example `values must be normalised and lie in [-0.8102, 2.0227], found min ... max ...`. Every request is written to `logs/requests.jsonl` with time, input hash, prediction, confidence and latency (plus the image mean and std, which I use for drift).

## 4. Tests and CI
32 tests: preprocessing (normalisation, validation, softmax), API (`TestClient`: health, 10 probabilities, 400 errors, logging, model loaded once) and drift/policy. The regression test sends 1000 fixed test images through the API and requires accuracy of at least 0.9043 - 0.02 = **0.8843**; the deployed model gets 0.910.

GitHub Actions (`.github/workflows/lab10-ci.yml`) installs `requirements.txt` and runs pytest on every push.
- **Passing run:** push `e3683f9`, "Lab 10 CI #1", green, 32 s, 32 tests passed.
- **Deliberately failing run:** manual run with `broken_model=true`, which deploys an untrained network. The API tests still pass, but the regression test fails: `accuracy 0.0890 is below the threshold 0.8843` (1 failed, 31 passed, job failed in 24 s). So CI catches a bad model artifact, not only code errors. Run: github.com/eternalrot/ml-systems-labs/actions/runs/48141249196.

## 5. Load test
Locust, closed loop (no think time), 30 s per level, a fresh server for each level, 1 uvicorn worker, Locust on the same PC (`results/loadtest.csv`, `results/loadtest.png`). Latency is measured per request in the client (end to end).

| users | requests | failures | req/s | p50 ms | p95 ms | p99 ms | server handler p50 ms |
|---|---|---|---|---|---|---|---|
| 1 | 15540 | 0 | 518 | 1.80 | 2.29 | 2.59 | 0.20 |
| 10 | 28039 | 0 | 935 | 10.4 | 11.8 | 13.0 | 0.45 |
| 50 | 26367 | 0 | 879 | 54.8 | 63.9 | 82.8 | 0.40 |
| 100 | 26282 | 0 | 876 | 111.6 | 119.2 | 143.6 | 0.41 |

**Comparison with offline numbers.** Offline, the distilled model needs 0.049 ms per image in ONNX Runtime (Lab 8) and the bigger baseline 0.107 ms p50 (Lab 9). Inside the service, the handler (validation of 784 JSON numbers, inference, softmax, logging) takes about 0.2 ms, around 4x the bare model. With one user the whole HTTP request takes 1.8 ms, so the model itself is only about 3% of what the client waits for; the rest is JSON parsing, HTTP and the log write. Throughput stops at about 880-930 req/s after 10 users, and then latency grows linearly with users (100 users / 876 req/s = 114 ms, matches the p50). So the single Python process is the bottleneck, not the model.

## 6. Monitoring
**Drift detection.** The reference is the per-image mean and std of 5000 training images. The last window of 300 requests is compared with it using the KS test (`scipy.stats.ks_2samp`) and PSI (10 quantile bins). Alert if p < 0.01 or PSI > 0.2 on any feature.

**Demonstration** (`monitoring/simulate_drift.py`, logs in `logs/drift_demo/`, plot `results/drift_demo.png`): 5 simulated days, 300 requests per day, days 3-5 shifted by +0.6 in brightness (clipped to the valid range).

| day | inputs | KS p (mean) | PSI (mean) | alert | labelled accuracy |
|---|---|---|---|---|---|
| 1 | normal | 0.98 | 0.02 | no | 0.910 |
| 2 | normal | 0.11 | 0.02 | no | 0.890 |
| 3 | shifted | 7e-83 | 4.2 | **yes** | 0.680 |
| 4 | shifted | 7e-98 | 3.9 | **yes** | 0.743 |
| 5 | shifted | 5e-82 | 3.8 | **yes** | 0.707 |

The alerts are in `logs/drift_demo/alerts.jsonl`. The retraining trigger fires on day 5 by the drift rule, and already on day 3 by the accuracy rule.

**Retraining policy.** Retrain when (a) a drift alert is raised on 3 consecutive days, or (b) accuracy on labelled recent data is more than 5 percentage points below the Lab 8 accuracy (below 0.854). A single alert day only creates a ticket to look at the data, because a normal day can give a false alert (about 1 in 100 for p < 0.01; one happened in a first test when I sampled from a pool of only 1000 images). After retraining the new model must pass the regression test and the reference is rebuilt from the new training data.

**Two sources of hidden technical debt.**
1. *Duplicated preprocessing constants (training-serving skew).* The normalisation mean 0.2860 and std 0.3530 are written separately in the training code (Labs 6-8), in the service, in the tests and in the drift reference. If someone changes training normalisation and forgets one copy, the API still returns valid-looking probabilities and no test fails, only accuracy quietly drops. It should be one shared preprocessing package or a value stored inside the model artifact.
2. *Manual, untracked model artifact.* The ONNX file was copied by hand from Lab 8 into `Lab10/model`, and the "expected accuracy" 0.9043 is typed in `config.yaml`. Nothing links the file to the training run, data version or seed, there is no model registry and no automatic retraining pipeline, so a retrain means repeating copy steps by hand (glue code) and the threshold can become stale. The accuracy rule also needs true labels, but the service does not collect any.

## 7. Project milestone
`Project/service/app.py` is a deployed prototype of the project model (Adult income MLP exported to ONNX, accuracy 0.863 as in `metrics.json`). It takes the 14 raw fields, applies the saved Lab 4 preprocessing pipeline, returns the probability of income > 50K, and returns 400 for missing fields, unknown categories and out-of-range numbers. 8 tests in `Project/tests`.

## 8. Conclusions
1. The model is not the slow part of a deployed service. The distilled model needs 0.05 ms, the handler 0.2 ms, but the client waits 1.8 ms with one user, because JSON, HTTP and logging cost much more than inference. So offline numbers from Lab 8 and Lab 9 are only a lower bound for what users see.
2. Under load one worker saturates at about 900 requests per second and then every extra user just waits in the queue: latency is almost exactly users divided by throughput (111 ms at 100 users). There were no errors, but to serve more I would need more workers or machines, not a faster model.
3. CI and monitoring catch different failures. The regression test in CI stopped a bad model from being deployed (accuracy 0.089 vs threshold 0.884), and drift detection noticed a shift in the inputs on the first shifted day, before labels were available. But both need care: the thresholds are hand-set, a normal day can raise a false drift alert, and the preprocessing copies and the manual model copy are debt that no test sees.

## 9. Limits
Server and Locust ran on the same PC, so they share CPU; numbers for 50 and 100 users partly show this competition. One worker only. The drift is simulated (a brightness shift), and the labelled accuracy in the demo assumes labels arrive the same day, which a real service would not have. Latencies are for a closed loop without think time, which is the harshest case.
