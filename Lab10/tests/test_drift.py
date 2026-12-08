import numpy as np

from service.app import ROOT
from service.drift import check_drift, features_from, psi, retrain_decision

REF = np.load(ROOT / "reference/reference_features.npz")
REFERENCE = {"mean": REF["mean"], "std": REF["std"]}


def sample(shift=0.0, n=300, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(REF["mean"]), n)
    return {"mean": REF["mean"][idx] + shift, "std": REF["std"][idx]}


def test_no_alert_on_same_distribution():
    for seed in range(5):
        assert not check_drift(REFERENCE, sample(0.0, seed=seed))["alert"]


def test_alert_on_shifted_inputs():
    res = check_drift(REFERENCE, sample(0.3))
    assert res["alert"] and res["features"]["mean"]["p_value"] < 0.01 and res["features"]["mean"]["psi"] > 0.2


def test_psi_is_small_without_drift_and_large_with_it():
    assert psi(REF["mean"], sample(0.0)["mean"]) < 0.1
    assert psi(REF["mean"], sample(0.5)["mean"]) > 0.2


def test_features_from_ignores_rejected_requests():
    recs = [{"status": 200, "mean": 0.1, "std": 0.9}, {"status": 400, "prediction": None}]
    f = features_from(recs)
    assert len(f["mean"]) == 1 and f["mean"][0] == 0.1


def test_retraining_policy():
    assert not retrain_decision([True, True])["retrain"]
    assert not retrain_decision([True, False, True])["retrain"]
    assert retrain_decision([False, True, True, True])["retrain"]
    d = retrain_decision([False], recent_accuracy=0.80, baseline_accuracy=0.9043)
    assert d["retrain"] and "accuracy" in d["reasons"][0]
    assert not retrain_decision([False], recent_accuracy=0.87, baseline_accuracy=0.9043)["retrain"]
