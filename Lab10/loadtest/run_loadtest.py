"""Load test: for each concurrency level start a fresh server, run Locust headless, collect p50/p95/p99.

    cd Lab10
    pip install -r requirements-loadtest.txt
    python loadtest/run_loadtest.py                      # 1, 10, 50, 100 users, 30 s each (about 3 minutes)
    python loadtest/run_loadtest.py --seconds 60
The server and Locust run on the same machine, so they compete for CPU; this is stated in report.md.
"""
import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "loadtest"
PORT = 8765
LEVELS = [1, 10, 50, 100]


def wait_health(timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1).read()
            return
        except Exception:
            time.sleep(0.3)
    raise SystemExit("server did not start")


def warmup(n=50):
    body = json.dumps({"image": [[0.0] * 28 for _ in range(28)]}).encode()
    for _ in range(n):
        req = urllib.request.Request(f"http://127.0.0.1:{PORT}/predict", body, {"content-type": "application/json"})
        urllib.request.urlopen(req).read()


def main(seconds):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for users in LEVELS:
        raw, server_log = OUT / f"raw_{users}.csv", OUT / f"server_{users}.jsonl"
        server_log.unlink(missing_ok=True)
        env = {**os.environ, "LAB10_LOG_PATH": str(server_log), "LOCUST_RAW_CSV": str(raw)}
        srv = subprocess.Popen([sys.executable, "-m", "uvicorn", "service.main:app", "--port", str(PORT), "--log-level", "warning",
                                "--no-access-log"], cwd=ROOT, env=env)
        try:
            wait_health()
            warmup()
            server_log.unlink(missing_ok=True)                 # keep only the load-test requests in the server log
            print(f"--- {users} users, {seconds} s", flush=True)
            subprocess.run([sys.executable, "-m", "locust", "-f", str(ROOT / "loadtest/locustfile.py"), "--headless",
                            "-u", str(users), "-r", str(users), "--run-time", f"{seconds}s", "--host", f"http://127.0.0.1:{PORT}",
                            "--csv", str(OUT / f"locust_{users}"), "--only-summary"], cwd=ROOT, env=env, check=True)
        finally:
            srv.terminate()
            srv.wait()
        lat = pd.read_csv(raw)
        ok = lat[lat.failed == 0].latency_ms.values
        srv_ms = [json.loads(l)["latency_ms"] for l in server_log.read_text().splitlines() if '"status":200' in l]
        rows.append({"users": users, "requests": len(lat), "failures": int(lat.failed.sum()), "throughput_rps": len(lat) / seconds,
                     "p50_ms": np.percentile(ok, 50), "p95_ms": np.percentile(ok, 95), "p99_ms": np.percentile(ok, 99),
                     "max_ms": ok.max(), "server_handler_p50_ms": np.percentile(srv_ms, 50) if srv_ms else np.nan})
    df = pd.DataFrame(rows).round(3)
    df.to_csv(ROOT / "results" / "loadtest.csv", index=False)
    print(df.to_string(index=False))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for c in ["p50_ms", "p95_ms", "p99_ms"]:
        ax[0].plot(df.users, df[c], "o-", label=c[:3])
    ax[0].set_xscale("log"); ax[0].set_yscale("log"); ax[0].set_xlabel("concurrent users"); ax[0].set_ylabel("latency (ms)")
    ax[0].legend(); ax[0].set_title("End-to-end latency")
    ax[1].plot(df.users, df.throughput_rps, "o-", color="#2ca02c")
    ax[1].set_xscale("log"); ax[1].set_xlabel("concurrent users"); ax[1].set_ylabel("requests / s"); ax[1].set_title("Throughput")
    fig.tight_layout(); fig.savefig(ROOT / "results" / "loadtest.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=30)
    main(ap.parse_args().seconds)
