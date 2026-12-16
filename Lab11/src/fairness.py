"""Lab 11, task 3: fairness audit on Adult (sensitive attributes: sex, race) and one mitigation (reweighing).

Sex and race are NOT inputs of the model here (their one-hot columns are dropped); they are used only to
split the test set into groups for evaluation, and (for sex) to compute training weights in the mitigation.

    cd Lab11
    python src/fairness.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CFG, ROOT, seed_all  # noqa: E402

RES = ROOT / "results"
RES.mkdir(exist_ok=True)
A = CFG["adult"]


def load():
    tr = pd.read_csv((ROOT / A["train_csv"]).resolve())
    te = pd.read_csv((ROOT / A["test_csv"]).resolve())
    sens = [c for c in tr.columns if c.startswith(("cat__sex_", "cat__race_"))]
    feats = [c for c in tr.columns if c != "income" and c not in sens]

    def groups(df, prefix):
        cols = [c for c in df.columns if c.startswith(prefix)]
        return pd.Series(df[cols].values.argmax(1), index=df.index).map(dict(enumerate(c[len(prefix):] for c in cols)))

    g_tr = {"sex": groups(tr, "cat__sex_"), "race": groups(tr, "cat__race_")}
    g_te = {"sex": groups(te, "cat__sex_"), "race": groups(te, "cat__race_")}
    return tr, te, feats, g_tr, g_te


def make_model(n):
    return nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))


def train(X, y, w, seed, Xva, yva):
    """Same MLP/recipe as the project (Adam 1e-3, batch 256, 20 epochs, best validation loss).
    w = per-example loss weight (all ones = no mitigation)."""
    seed_all(seed)
    m = make_model(X.shape[1])
    opt = torch.optim.Adam(m.parameters(), lr=A["lr"])
    X, y, w = (torch.tensor(a, dtype=torch.float32) for a in (X, y, w))
    Xva, yva = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    best, state = 1e9, None
    for _ in range(A["epochs"]):
        m.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), A["batch_size"]):
            idx = perm[i:i + A["batch_size"]]
            loss = (F.binary_cross_entropy_with_logits(m(X[idx]).squeeze(1), y[idx], reduction="none") * w[idx]).sum() / w[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            v = F.binary_cross_entropy_with_logits(m(Xva).squeeze(1), yva).item()
        if v < best:
            best, state = v, {k: t.clone() for k, t in m.state_dict().items()}
    m.load_state_dict(state)
    return m.eval()


def reweigh(y, s):
    """Reweighing (Kamiran and Calders): w(s, y) = P(s) P(y) / P(s, y), so that sex and label look independent."""
    df = pd.DataFrame({"s": s.values, "y": y})
    p_s, p_y = df.s.value_counts(normalize=True), df.y.value_counts(normalize=True)
    p_sy = df.groupby(["s", "y"]).size() / len(df)
    return np.array([p_s[a] * p_y[b] / p_sy[(a, b)] for a, b in zip(df.s, df.y)])


def group_table(y, pred, g, attr):
    rows = []
    for name in sorted(g.unique()):
        m = (g == name).values
        yy, pp = y[m], pred[m]
        pos, neg = yy == 1, yy == 0
        rows.append({"attribute": attr, "group": name, "n": int(m.sum()), "base_rate": yy.mean(),
                     "accuracy": (yy == pp).mean(), "positive_rate": pp.mean(),
                     "TPR": pp[pos].mean() if pos.any() else np.nan, "FPR": pp[neg].mean() if neg.any() else np.nan})
    return pd.DataFrame(rows)


def gaps(t, min_n=0):
    t = t[t.n >= min_n]
    dp = t.positive_rate.max() - t.positive_rate.min()
    eo = max(t.TPR.max() - t.TPR.min(), t.FPR.max() - t.FPR.min())
    return dp, eo


def main():
    tr, te, feats, g_tr, g_te = load()
    seeds = A["seeds"]
    # validation split from the training set (10%, stratified like the project)
    from sklearn.model_selection import train_test_split
    idx_tr, idx_va = train_test_split(np.arange(len(tr)), test_size=0.1, random_state=CFG["seed"], stratify=tr.income)
    Xtr, ytr = tr[feats].values[idx_tr], tr.income.values[idx_tr]
    Xva, yva = tr[feats].values[idx_va], tr.income.values[idx_va]
    Xte, yte = te[feats].values, te.income.values
    s_tr = g_tr["sex"].iloc[idx_tr]
    w_rw = reweigh(ytr, s_tr)

    methods = {"baseline (no mitigation)": np.ones(len(ytr)), "reweighing on sex": w_rw}
    per_group, summary = [], []
    for name, w in methods.items():
        for sd in seeds:
            m = train(Xtr, ytr, w, sd, Xva, yva)
            with torch.no_grad():
                pred = (torch.sigmoid(m(torch.tensor(Xte, dtype=torch.float32)).squeeze(1)).numpy() > 0.5).astype(int)
            row = {"method": name, "seed": sd, "accuracy": accuracy_score(yte, pred)}
            for attr in ("sex", "race"):
                t = group_table(yte, pred, g_te[attr], attr)
                t.insert(0, "seed", sd)
                t.insert(0, "method", name)
                per_group.append(t)
                dp, eo = gaps(t, A["min_group_for_headline"] if attr == "race" else 0)
                row[f"{attr}_DP_diff"], row[f"{attr}_EO_diff"] = dp, eo
            summary.append(row)
            print(name, sd, {k: round(v, 4) for k, v in row.items() if isinstance(v, float)}, flush=True)

    pg = pd.concat(per_group)
    pg.round(4).to_csv(RES / "fairness_per_seed_groups.csv", index=False)
    sm = pd.DataFrame(summary)
    sm.round(4).to_csv(RES / "fairness_per_seed.csv", index=False)

    # headline tables: mean +- std over seeds
    num = ["n", "base_rate", "accuracy", "positive_rate", "TPR", "FPR"]
    gm = pg.groupby(["method", "attribute", "group"])[num].mean().reset_index()
    gm["n"] = gm["n"].astype(int)
    gm.round(4).to_csv(RES / "fairness_groups.csv", index=False)
    cols = [c for c in sm.columns if c not in ("method", "seed")]
    agg = sm.groupby("method")[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg.round(4).to_csv(RES / "fairness_summary.csv")
    print("\nPer-group metrics (mean over seeds):")
    print(gm.round(3).to_string(index=False))
    print("\nGaps (mean +- std over seeds):")
    for meth, r in agg.iterrows():
        print(meth, " ".join(f"{c}={r[c + '_mean']:.3f}+-{r[c + '_std']:.3f}" for c in cols))

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for a, attr in zip(ax, ("sex", "race")):
        d = gm[gm.attribute == attr]
        groups = list(d.group.unique())
        x = np.arange(len(groups))
        for j, meth in enumerate(methods):
            dd = d[d.method == meth].set_index("group").loc[groups]
            a.bar(x + (j - 0.5) * 0.38, dd.positive_rate, 0.38, label=meth)
        a.set_xticks(x)
        a.set_xticklabels(groups, rotation=30, ha="right", fontsize=8)
        a.set_title(f"positive prediction rate by {attr}")
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES / "fairness_positive_rates.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
