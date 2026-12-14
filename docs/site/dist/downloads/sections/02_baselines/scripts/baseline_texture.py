#!/usr/bin/env python3
"""Baseline classification on splits/baseline_audit/manifest.csv: LBP + GLCM texture features -> LogisticRegression / RandomForest.

Protocols (no hyper-parameter tuning, so val is only reported, never used for selection):
  cv    - leave-one-fold-out over `fold`: Kylberg / KTH-TIPS2-b (4 folds: a-d = unseen source image / physical sample),
          Leather (5 folds, grouped by md5). DTD has no folds -> not in this table.
  fixed - train -> test of the manifest `split` column (DTD: official split1).
Feature sets: lbp, glcm_raw (brightness-dependent), glcm_norm (per-image z-score), lbp+glcm_norm (main),
              lbp+glcm_raw, bright (mean/std only: the shortcut reference). Rows with exclude=True are dropped.
Outputs: reports/baselines/handcrafted/{results_cv.csv, results_fixed.csv, predictions.csv}. Features: artifacts/features/baselines/handcrafted/features.npz.
"""
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))
import texture_features as tf  # noqa: E402

warnings.filterwarnings("ignore")
DATA, OUT = ROOT / "data", ROOT / "reports" / "baselines" / "handcrafted"
SEED = 0
FEATURE_SETS = {
    "bright (mean,std)": ["bright"],
    "lbp": ["lbp"],
    "glcm_raw": ["glcm_raw"],
    "glcm_norm": ["glcm_norm"],
    "lbp+glcm_raw": ["lbp", "glcm_raw"],
    "lbp+glcm_norm": ["lbp", "glcm_norm"],
}
MAIN = "lbp+glcm_norm"
MODELS = {
    "LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0)),
    "RF": lambda: RandomForestClassifier(300, n_jobs=-1, random_state=SEED),
}


def features(m):
    f = ROOT / "artifacts" / "features" / "baselines" / "handcrafted" / "features.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if list(z["path"]) == list(m.path):
            return {k: z[k] for k in ("lbp", "glcm_raw", "glcm_norm", "bright")}
    res = Parallel(n_jobs=-1, batch_size=64)(delayed(tf.extract)(str(DATA / p)) for p in m.path)
    X = {k: np.stack([r[k] for r in res]) for k in res[0]}
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, path=np.array(m.path), **X)
    return X


def metrics(y, p):
    return dict(acc=accuracy_score(y, p), bal_acc=balanced_accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"))


def run():
    m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv")
    m = m[~m.exclude].reset_index(drop=True)
    X = features(m)
    assert all(np.isfinite(v).all() for v in X.values()), "non-finite features"
    cv_rows, fx_rows, preds = [], [], []
    for ds, d in m.groupby("dataset"):
        idx = d.index.values
        y = d.label_id.values
        chance = 1 / d.label_id.nunique()
        major = d.label_id.value_counts(normalize=True).max()
        for fs, blocks in FEATURE_SETS.items():
            Xd = np.hstack([X[b] for b in blocks])[idx]
            for mn, mk in MODELS.items():
                if ds != "DTD":                                                   # leave-one-fold-out
                    for k in sorted(d.fold.unique()):
                        tr, te = (d.fold != k).values, (d.fold == k).values
                        p = mk().fit(Xd[tr], y[tr]).predict(Xd[te])
                        cv_rows.append(dict(dataset=ds, features=fs, model=mn, fold=k, n_test=int(te.sum()),
                                            chance=chance, **metrics(y[te], p)))
                        preds.append(pd.DataFrame(dict(dataset=ds, features=fs, model=mn, protocol="cv", fold=k,
                                                       path=d.path.values[te], y=y[te], pred=p)))
                tr, te = (d.split == "train").values, (d.split == "test").values   # fixed train -> val / test
                clf = mk().fit(Xd[tr], y[tr])
                for part in ("val", "test"):
                    s = (d.split == part).values
                    p = clf.predict(Xd[s])
                    fx_rows.append(dict(dataset=ds, features=fs, model=mn, part=part, n=int(s.sum()), chance=chance,
                                        majority=major, **metrics(y[s], p)))
                    if part == "test":
                        preds.append(pd.DataFrame(dict(dataset=ds, features=fs, model=mn, protocol="fixed", fold=-1,
                                                       path=d.path.values[s], y=y[s], pred=p)))
        print("done", ds, flush=True)
    cv = pd.DataFrame(cv_rows)
    fx = pd.DataFrame(fx_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUT / "results_cv_folds.csv", index=False)
    fx.to_csv(OUT / "results_fixed.csv", index=False)
    pd.concat(preds).to_csv(OUT / "predictions.csv", index=False)
    summ = (cv.groupby(["dataset", "features", "model"])[["acc", "bal_acc", "macro_f1"]]
              .agg(["mean", "std"]).round(3))
    summ.to_csv(OUT / "results_cv.csv")
    return cv, fx


if __name__ == "__main__":
    cv, fx = run()
    pd.set_option("display.width", 200)
    print("\n== CV (leave-one-fold-out), mean accuracy / macro-F1 ==")
    print(cv.groupby(["dataset", "features", "model"])[["acc", "macro_f1"]].mean().round(3).unstack("model").to_string())
    print("\n== fixed split, TEST ==")
    print(fx[fx.part == "test"].pivot_table(index=["dataset", "features"], columns="model", values="acc").round(3).to_string())
