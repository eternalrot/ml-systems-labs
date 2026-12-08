"""Drift detection (KS test and PSI) and the retraining trigger policy."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp


def psi(reference, recent, bins=10, eps=1e-4):
    """Population stability index with quantile bins taken from the reference sample."""
    reference, recent = np.asarray(reference, float), np.asarray(recent, float)
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    ref = np.histogram(reference, edges)[0] / len(reference)
    rec = np.histogram(recent, edges)[0] / len(recent)
    ref, rec = np.clip(ref, eps, None), np.clip(rec, eps, None)
    return float(np.sum((rec - ref) * np.log(rec / ref)))


def check_drift(reference, recent, p_threshold=0.01, psi_threshold=0.2, bins=10):
    """reference, recent: dict feature -> 1-D array. Alert if p < p_threshold or PSI > psi_threshold for any feature."""
    out = {"features": {}, "alert": False}
    for name in reference:
        ks = ks_2samp(reference[name], recent[name])
        p = psi(reference[name], recent[name], bins)
        alert = bool(ks.pvalue < p_threshold or p > psi_threshold)
        out["features"][name] = {"ks_stat": float(ks.statistic), "p_value": float(ks.pvalue), "psi": p, "alert": alert,
                                 "reference_mean": float(np.mean(reference[name])), "recent_mean": float(np.mean(recent[name]))}
        out["alert"] = out["alert"] or alert
    return out


def read_requests(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def features_from(records, names=("mean", "std")):
    ok = [r for r in records if r.get("status") == 200]
    return {n: np.array([r[n] for r in ok], float) for n in names}


def retrain_decision(daily_alerts, recent_accuracy=None, baseline_accuracy=None, consecutive_days=3, max_accuracy_drop=0.05):
    """Retrain if drift alerts on the last `consecutive_days` days in a row, or accuracy dropped by more than
    max_accuracy_drop (absolute) below the baseline. daily_alerts: list of bool, oldest first."""
    reasons = []
    tail = list(daily_alerts)[-consecutive_days:]
    if len(tail) == consecutive_days and all(tail):
        reasons.append(f"drift alert on {consecutive_days} consecutive days")
    if recent_accuracy is not None and baseline_accuracy is not None and baseline_accuracy - recent_accuracy > max_accuracy_drop:
        reasons.append(f"accuracy dropped {100 * (baseline_accuracy - recent_accuracy):.1f} points "
                       f"(> {100 * max_accuracy_drop:.0f}) below baseline")
    return {"retrain": bool(reasons), "reasons": reasons}
