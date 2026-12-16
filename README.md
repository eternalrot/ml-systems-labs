# ML Systems Labs

Individual lab work for the ML Systems course (textbook: Reddi, *Introduction to Machine Learning Systems*).

## Structure
```
ml-labs/
  README.md
  requirements.txt
  .gitignore
  Lab1/  report.md  src/  results/
  Lab2/  ...
  ...
  Lab11/ ...
  Project/ ...
```

## Setup
```bash
python3.11 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Lab 1
```bash
cd Lab1
python src/print_versions.py > results/versions.txt
python src/measure.py
```
See `Lab1/report.md`.

## Lab 2
```bash
cd Lab2
python src/lab2.py
```
See `Lab2/report.md`.

## Lab 3
```bash
cd Lab3
python src/lab3.py
```
See `Lab3/report.md`.

## Lab 4
```bash
cd Lab4
python src/run_pipeline.py
```
See `Lab4/report.md` and `Lab4/data_card.md`.

## Lab 5
```bash
cd Lab5
python src/lab5.py        # about 5 minutes: the scalar engine is slow on purpose (it is timed 6 times)
```
Scalar autograd engine (`src/engine.py`), gradient checks, make_moons training vs PyTorch, eager vs traced vs compiled, non-contiguous tensors. Results in `Lab5/results/`, write-up in `Lab5/report.md`.

## Lab 6
```bash
cd Lab6
python src/train.py --config config.yaml --name base       # one pipeline run (YAML-driven, MLflow, checkpoints)
python src/studies.py all                                    # profile, workers, batch size, schedules, accumulation, resume (about 30 min)
mlflow ui --backend-store-uri mlruns                         # browse the runs
```
Pipeline, studies and results in `Lab6/`, write-up in `Lab6/report.md`, project proposal in `Lab6/proposal.md`.

## Lab 7
```bash
cd Lab7
python src/lab7.py        # baseline, pruning, latency/size, distillation, summary table (about 20-30 min)
```
Baseline CNN (1.03 M parameters), global / layer-wise / structured pruning, sparse-format size and kernel test, distillation into a 106 k-parameter student. Results in `Lab7/results/`, write-up in `Lab7/report.md`.

## Lab 8
```bash
cd Lab8
python src/lab8.py        # manual quantization, dynamic + static quantization, ONNX export, variant table (about 10 min)
```
Results in `Lab8/results/`, write-up in `Lab8/report.md`.

## Lab 9
```bash
cd Lab9
python src/lab9.py        # protocol.md steps: latency, throughput, threads, roofline, energy, PyTorch vs ONNX Runtime (about 10-15 min)
```
Close other apps and plug the laptop in first (see `Lab9/protocol.md`). Needs `Lab8/checkpoints/float_models.pt` from Lab 8. Results in `Lab9/results/`, write-up in `Lab9/report.md`.

## Lab 10
```bash
cd Lab10
python -m pytest -v                         # unit, API and regression tests (also run by GitHub Actions on every push)
python -m uvicorn service.main:app          # FastAPI service for the distilled student (ONNX Runtime)
python loadtest/run_loadtest.py             # Locust, 1/10/50/100 users (needs requirements-loadtest.txt)
python monitoring/simulate_drift.py         # drift detection and retraining-policy demo
```
Service, tests, CI, load test and monitoring in `Lab10/`, write-up in `Lab10/report.md`. The workflow is `.github/workflows/lab10-ci.yml`.

## Project
Individual project: data pipeline (from Lab 4), trained baseline model, `metrics.json` and a deployed prototype (`Project/service`); see `Project/README.md`.

## Lab 11
```bash
cd Lab11
python src/vision.py      # corruption curves, FGSM, adversarial training, bit-flip stretch
python src/fairness.py    # Adult fairness audit + reweighing
cd ../Project
python src/harden.py analyse && python src/harden.py fix   # project hardening
```
Robustness, fairness and the model card are in `Lab11/` (write-up `Lab11/report.md`, `Lab11/model_card.md`); project hardening notes are in `Project/HARDENING.md`.
