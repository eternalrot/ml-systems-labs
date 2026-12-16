"""Lab 11 project hardening: corruption test and error-slice analysis of the Adult income model, then a fix.

    cd Project
    python src/harden.py analyse      # corruption curves + error slices of models/baseline.pt  -> hardening/
    python src/harden.py fix          # train the hardened model and compare it with the baseline -> hardening/
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
OUT = ROOT / "hardening"
OUT.mkdir(exist_ok=True)
SEED, EPOCHS, BATCH, LR = 42, 20, 256, 1e-3


def seed_all(s):
    np.random.seed(s)
    torch.manual_seed(s)


def make_model(n_in):
    return nn.Sequential(nn.Linear(n_in, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))


def load_data():
    tr, te = pd.read_csv(PROC / "adult_train_processed.csv"), pd.read_csv(PROC / "adult_test_processed.csv")
    feats = [c for c in tr.columns if c != "income"]
    return tr, te, feats


def load_baseline(n_in):
    m = make_model(n_in)
    m.load_state_dict(torch.load(ROOT / "models" / "baseline.pt"))
    return m.eval()


@torch.no_grad()
def proba(model, X):
    return torch.sigmoid(model(torch.as_tensor(X, dtype=torch.float32)).squeeze(1)).numpy()


def scores(y, p, thr=0.5):
    pred = (p > thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "f1": f1_score(y, pred), "recall": recall_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "auc": roc_auc_score(y, p)}


# ------------------------------------------------------------------ corruptions (applied to the processed features)
def groups(feats):
    num = [i for i, c in enumerate(feats) if c.startswith("num__")]
    cat = {}
    for i, c in enumerate(feats):
        if c.startswith("cat__"):
            cat.setdefault(c[len("cat__"):].rsplit("_", 1)[0], []).append(i)
    return num, cat


def c_noise(X, s, num, cat, rng):
    X = X.copy()
    X[:, num] += rng.normal(0, s, (len(X), len(num))).astype(np.float32)
    return X


def c_missing_num(X, p, num, cat, rng):          # a numeric value is missing and filled with the training mean (0 after scaling)
    X = X.copy()
    X[:, num] *= (rng.random((len(X), len(num))) >= p)
    return X


def c_unseen_cat(X, p, num, cat, rng):           # a category the encoder never saw: the whole one-hot group is 0
    X = X.copy()
    for idx in cat.values():
        X[np.ix_(rng.random(len(X)) < p, idx)] = 0
    return X


def c_swap_cat(X, p, num, cat, rng):             # a wrong category value (data entry error)
    X = X.copy()
    for idx in cat.values():
        rows = np.where(rng.random(len(X)) < p)[0]
        X[np.ix_(rows, idx)] = 0
        X[rows, rng.choice(idx, len(rows))] = 1
    return X


CORRUPTIONS = {"Gaussian noise on numeric features (sigma)": (c_noise, [0, 0.1, 0.25, 0.5, 1.0]),
               "Missing numeric values, mean-imputed (share)": (c_missing_num, [0, 0.1, 0.25, 0.5]),
               "Unseen category in every categorical feature (share of rows)": (c_unseen_cat, [0, 0.1, 0.25, 0.5]),
               "Wrong category value (share of rows)": (c_swap_cat, [0, 0.1, 0.25, 0.5])}


def corruption_table(model, Xte, yte, feats, thr=0.5, seeds=(42, 43, 44)):
    num, cat = groups(feats)
    rows = []
    for name, (fn, levels) in CORRUPTIONS.items():
        for lv in levels:
            res = []
            for sd in seeds:
                Xc = fn(Xte, lv, num, cat, np.random.default_rng(sd))
                res.append(scores(yte, proba(model, Xc), thr))
            m = {k: float(np.mean([r[k] for r in res])) for k in res[0]}
            rows.append({"corruption": name, "severity": lv, **m})
    return pd.DataFrame(rows)


def plot_corruptions(tables, path):
    names = list(CORRUPTIONS)
    fig, ax = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.6), sharey=True)
    for a, n in zip(ax, names):
        for label, df in tables.items():
            d = df[df.corruption == n]
            a.plot(d.severity, d.f1, "o-", label=f"{label} F1")
        a.set_title(n, fontsize=8)
        a.set_xlabel("severity")
    ax[0].set_ylabel("F1 (>50K class)")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ error slices
def slice_masks(te):
    sys.path.insert(0, str(ROOT / "data_pipeline" / "src"))        # the pickled preprocessor needs these modules
    pre = joblib.load(ROOT / "data_pipeline" / "results" / "preprocessor.joblib")
    sc = pre.named_steps["encode"].named_transformers_["num"]
    num_cols = pre.named_steps["encode"].transformers_[0][2]
    raw = lambda c: te["num__" + c] * sc.scale_[num_cols.index(c)] + sc.mean_[num_cols.index(c)]    # noqa: E731
    age, hours, edu = raw("age"), raw("hours-per-week"), raw("education-num")
    m = {}
    for c in te.columns:
        if c.startswith("cat__") and not c.startswith("cat__native-country") and not c.startswith("cat__education_"):
            m[c[len("cat__"):].replace("_", " = ", 1)] = te[c] == 1
    m["native-country = United-States"] = te["cat__native-country_United-States"] == 1
    m["native-country = other"] = te["cat__native-country_United-States"] == 0
    for lo, hi, n in [(0, 25, "<25"), (25, 35, "25-34"), (35, 45, "35-44"), (45, 55, "45-54"), (55, 200, "55+")]:
        m[f"age {n}"] = (age >= lo - 0.5) & (age < hi - 0.5)
    for lo, hi, n in [(0, 35, "<35"), (35, 45, "35-44 (full time)"), (45, 200, "45+")]:
        m[f"hours per week {n}"] = (hours >= lo - 0.5) & (hours < hi - 0.5)
    for lo, hi, n in [(0, 9, "up to 8 (below HS grad)"), (9, 10, "9 (HS grad)"), (10, 13, "10-12 (some college / assoc.)"),
                      (13, 14, "13 (bachelors)"), (14, 20, "14+ (masters, prof., doctorate)")]:
        m[f"education-num {n}"] = (edu >= lo - 0.5) & (edu < hi - 0.5)
    return m


def slice_table(te, y, p, thr=0.5, min_n=200):
    pred = (p > thr).astype(int)
    rows = []
    for name, mask in slice_masks(te).items():
        k = mask.values
        if k.sum() < min_n:
            continue
        yy, pp = y[k], pred[k]
        tp, fn = ((pp == 1) & (yy == 1)).sum(), ((pp == 0) & (yy == 1)).sum()
        fp, tn = ((pp == 1) & (yy == 0)).sum(), ((pp == 0) & (yy == 0)).sum()
        rows.append({"slice": name, "n": int(k.sum()), "share_positive": float(yy.mean()), "accuracy": float((pp == yy).mean()),
                     "recall": tp / max(tp + fn, 1) if tp + fn else np.nan, "false_positive_rate": fp / max(fp + tn, 1),
                     "f1": f1_score(yy, pp, zero_division=0) if yy.sum() else np.nan, "false_negatives": int(fn)})
    return pd.DataFrame(rows).sort_values("f1")


def analyse():
    seed_all(SEED)
    tr, te, feats = load_data()
    Xte, yte = te[feats].values.astype(np.float32), te["income"].values
    model = load_baseline(len(feats))
    p = proba(model, Xte)
    base = scores(yte, p)
    print("baseline", {k: round(v, 4) for k, v in base.items()})
    ct = corruption_table(model, Xte, yte, feats)
    ct.round(4).to_csv(OUT / "corruption_baseline.csv", index=False)
    print(ct.round(3).to_string(index=False))
    plot_corruptions({"baseline": ct}, OUT / "corruption_baseline.png")
    st = slice_table(te, yte, p)
    st.round(4).to_csv(OUT / "slices_baseline.csv", index=False)
    print(st.round(3).to_string(index=False))
    (OUT / "baseline_scores.json").write_text(json.dumps(base, indent=2))


# ------------------------------------------------------------------ the fix
def train_model(Xtr, ytr, Xva, yva, feats, seed=SEED, pos_weight=1.0, aug=0.0):
    """Same recipe as src/train_baseline.py (Adam 1e-3, batch 256, 20 epochs, best validation-loss epoch), plus
    optional class weight for the >50K class and optional corruption augmentation (wrong category values and
    missing numeric values in a share `aug` of the cells of every batch)."""
    seed_all(seed)
    num, cat = groups(feats)
    rng = np.random.default_rng(seed)
    model = make_model(len(feats))
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)))
    g = torch.Generator().manual_seed(seed)
    Xt, yt = torch.tensor(Xtr), torch.tensor(ytr, dtype=torch.float32)
    Xv, yv = torch.tensor(Xva), torch.tensor(yva, dtype=torch.float32)
    best = (1e9, None)
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(Xt), generator=g)
        for i in range(0, len(Xt), BATCH):
            idx = perm[i:i + BATCH]
            xb = Xt[idx].numpy()
            if aug > 0:
                xb = c_missing_num(c_swap_cat(xb, aug, num, cat, rng), aug, num, cat, rng)
            loss = lf(model(torch.tensor(xb)).squeeze(1), yt[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = nn.BCEWithLogitsLoss()(model(Xv).squeeze(1), yv).item()      # unweighted, so epochs are comparable
        if vl < best[0]:
            best = (vl, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[1])
    return model.eval()


def tune_threshold(model, Xva, yva):
    p = proba(model, Xva)
    ts = np.linspace(0.1, 0.9, 81)
    return float(ts[int(np.argmax([f1_score(yva, p > t) for t in ts]))])


def summary_row(name, model, thr, te, feats, Xte, yte):
    p = proba(model, Xte)
    s = scores(yte, p, thr)
    st = slice_table(te, yte, p, thr)
    st = st[(st.n >= 200) & (st.share_positive * st.n >= 30)]          # slices with enough people and enough positives
    ct = corruption_table(model, Xte, yte, feats, thr, seeds=(42,))
    f = lambda c, v: float(ct[(ct.corruption.str.startswith(c)) & (ct.severity == v)].f1.item())      # noqa: E731
    return {"variant": name, "threshold": thr, **s, "worst_slice_f1": st.f1.min(), "mean_f1_of_5_worst_slices": st.f1.head(5).mean(),
            "min_slice_recall": st.recall.min(), "f1_wrong_category_25pct": f("Wrong", 0.25),
            "f1_missing_numeric_25pct": f("Missing", 0.25), "f1_noise_sigma_0.5": f("Gaussian", 0.5)}


VARIANTS = [("plain (retrained)", {}, False), ("+ validation threshold", {}, True), ("+ class weight 2", {"pos_weight": 2.0}, False),
            ("+ corruption augmentation 15%", {"aug": 0.15}, False),
            ("hardened: class weight 2 + augmentation 15% + validation threshold", {"pos_weight": 2.0, "aug": 0.15}, True)]


def fix():
    tr, te, feats = load_data()
    X, y = tr[feats].values.astype(np.float32), tr["income"].values
    Xte, yte = te[feats].values.astype(np.float32), te["income"].values
    Xtr, Xva, ytr, yva = train_test_split(X, y, test_size=0.1, random_state=SEED, stratify=y)
    rows, final = [], None
    for seed in (42, 43, 44):
        for name, kw, tune in VARIANTS:
            m = train_model(Xtr, ytr, Xva, yva, feats, seed=seed, **kw)
            thr = tune_threshold(m, Xva, yva) if tune else 0.5
            r = summary_row(name, m, thr, te, feats, Xte, yte)
            r["seed"] = seed
            rows.append(r)
            print(seed, name, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, flush=True)
            if seed == SEED and name.startswith("hardened"):
                final = (m, thr)
    df = pd.DataFrame(rows)
    df.round(4).to_csv(OUT / "fix_runs.csv", index=False)
    cols = [c for c in df.columns if c not in ("variant", "seed")]
    mean = df.groupby("variant", sort=False)[cols].mean()
    std = df.groupby("variant", sort=False)[cols].std()
    mean.round(4).to_csv(OUT / "fix_comparison_mean.csv")
    std.round(4).to_csv(OUT / "fix_comparison_std.csv")
    print(mean.round(3).T.to_string())
    model, thr = final
    torch.save(model.state_dict(), ROOT / "models" / "hardened.pt")
    (OUT / "hardened_config.json").write_text(json.dumps({"model": "models/hardened.pt", "threshold": thr, "pos_weight": 2.0,
                                                          "augmentation": 0.15, "seed": SEED}, indent=2))
    base = load_baseline(len(feats))
    cb = corruption_table(base, Xte, yte, feats, 0.5)
    ch = corruption_table(model, Xte, yte, feats, thr)
    ch.round(4).to_csv(OUT / "corruption_hardened.csv", index=False)
    plot_corruptions({"baseline": cb, "hardened": ch}, OUT / "corruption_comparison.png")
    sb = slice_table(te, yte, proba(base, Xte), 0.5).rename(columns=lambda c: c if c == "slice" else c + "_baseline")
    sh = slice_table(te, yte, proba(model, Xte), thr).rename(columns=lambda c: c if c == "slice" else c + "_hardened")
    sl = sb.merge(sh, on="slice")
    sl.round(4).to_csv(OUT / "slices_before_after.csv", index=False)
    print(sl[["slice", "n_baseline", "recall_baseline", "recall_hardened", "f1_baseline", "f1_hardened"]].head(12).round(3).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["analyse", "fix"])
    a = ap.parse_args()
    {"analyse": analyse, "fix": fix}[a.step]()
