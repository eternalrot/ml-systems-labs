"""Compare the most recent requests in a log with the training reference and write an alert if inputs drifted.

    python monitoring/check_drift.py                              # last 300 requests of logs/requests.jsonl
    python monitoring/check_drift.py --log logs/drift_demo/requests.jsonl --window 500
Alert rule: KS test p < 0.01 or PSI > 0.2 on any monitored feature. Exit code 1 means ALERT.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from service.drift import check_drift, features_from, read_requests  # noqa: E402

CFG = yaml.safe_load(open(ROOT / "config.yaml"))["drift"]


def load_reference():
    ref = np.load(ROOT / "reference/reference_features.npz")
    return {n: ref[n] for n in CFG["features"]}


def run(records, alerts_path=None, label=""):
    res = check_drift(load_reference(), features_from(records, CFG["features"]), CFG["ks_p_threshold"],
                      CFG["psi_threshold"], CFG["psi_bins"])
    res["n_requests"] = len([r for r in records if r.get("status") == 200])
    if res["alert"] and alerts_path:
        rec = {"ts": records[-1]["ts"], "type": "DRIFT_ALERT", "window": label,
               "n_requests": res["n_requests"], "features": {k: v for k, v in res["features"].items() if v["alert"]}}
        with open(alerts_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    return res


def describe(res):
    lines = []
    for n, v in res["features"].items():
        lines.append(f"  {n:5s} KS={v['ks_stat']:.3f} p={v['p_value']:.2e} PSI={v['psi']:.3f} "
                     f"(mean ref {v['reference_mean']:+.3f} -> recent {v['recent_mean']:+.3f}) {'ALERT' if v['alert'] else 'ok'}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(ROOT / CFG.get("log", "logs/requests.jsonl")))
    ap.add_argument("--window", type=int, default=CFG["window_requests"])
    ap.add_argument("--alerts", default=str(ROOT / "logs/alerts.jsonl"))
    a = ap.parse_args()
    recs = [r for r in read_requests(a.log) if r.get("status") == 200][-a.window:]
    if len(recs) < 30:
        sys.exit(f"only {len(recs)} successful requests in {a.log}, need at least 30")
    res = run(recs, a.alerts, f"last {len(recs)} requests")
    print(f"{len(recs)} recent requests vs training reference\n{describe(res)}\n{'DRIFT ALERT' if res['alert'] else 'no drift'}")
    sys.exit(1 if res["alert"] else 0)
