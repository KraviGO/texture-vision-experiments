#!/usr/bin/env python3
"""Shortcut check for Leather (6 classes): which non-defect cues predict the class, and does texture survive controls?

A. Cue-only probes (5-fold grouped CV from splits/baseline_audit/manifest.csv, LR and RF; chance = 1/6):
   colour (mean RGB/HSV, channel std) | brightness+contrast (gray mean,std) | low-frequency illumination (4x4 blurred gray)
   | noise/sharpness (high-pass residual std, Laplacian var, gradient energy) | JPEG/file (size, quant tables, subsampling, ...)
   | all cues together | texture (lbp+glcm_norm from artifacts/features/baselines/handcrafted/features.npz).
B. Brightness-tercile transfer: inside every class split images by gray mean into terciles; train on the darkest tercile,
   test on the brightest (and the reverse). A brightness shortcut collapses, a texture signal should survive.
C. Brightness-matched class pairs: for each pair of classes with overlapping brightness, evaluate only inside the overlap.
Outputs: reports/data_audit/shortcut/*.csv, reports/data_audit/figures/14_leather_shortcut.png
"""
import sys, warnings
from itertools import combinations
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from PIL import Image, JpegImagePlugin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
DATA, OUT, FIG = ROOT / "data", ROOT / "reports" / "data_audit" / "shortcut", ROOT / "reports" / "data_audit" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")
SEED = 0
MODELS = {"LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
          "RF": lambda: RandomForestClassifier(300, n_jobs=-1, random_state=SEED)}


def cues(path):
    p = DATA / path
    with Image.open(p) as im:
        im.load()
        rgb = np.asarray(im.convert("RGB"), np.float32)
        q = im.quantization if hasattr(im, "quantization") else {}
        meta = dict(file_kb=p.stat().st_size / 1024, q_luma=sum(q.get(0, [0])), q_chroma=sum(q.get(1, [0])),
                    subsamp=JpegImagePlugin.get_sampling(im), progressive=int(bool(im.info.get("progressive"))),
                    has_icc=int("icc_profile" in im.info), has_exif=int(len(im.getexif()) > 0),
                    dpi=float((im.info.get("dpi") or (0, 0))[0]), w=im.size[0], h=im.size[1])
    g = rgb.mean(2)
    gs = cv2.resize(g, (227, 227), interpolation=cv2.INTER_AREA)           # same scale for noise/sharpness
    hsv = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV).reshape(-1, 3).mean(0)
    low = cv2.resize(cv2.GaussianBlur(gs, (0, 0), 6), (4, 4), interpolation=cv2.INTER_AREA).ravel()
    hp = gs - cv2.GaussianBlur(gs, (0, 0), 1.5)
    gx, gy = cv2.Sobel(gs, cv2.CV_32F, 1, 0), cv2.Sobel(gs, cv2.CV_32F, 0, 1)
    return dict(
        colour=np.r_[rgb.reshape(-1, 3).mean(0), rgb.reshape(-1, 3).std(0), hsv],
        bright=np.r_[g.mean(), g.std()],
        illum=low,
        noise=np.r_[hp.std(), cv2.Laplacian(gs, cv2.CV_32F).var(), np.hypot(gx, gy).mean()],
        file=np.array([meta["file_kb"], meta["q_luma"], meta["q_chroma"], meta["subsamp"], meta["progressive"],
                       meta["has_icc"], meta["has_exif"], meta["dpi"], meta["w"], meta["h"]], np.float64)), meta


def cv_acc(X, y, folds, mk):
    return [(mk().fit(X[folds != k], y[folds != k]).predict(X[folds == k]) == y[folds == k]).mean() for k in sorted(set(folds))]


if __name__ == "__main__":
    m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv")
    m = m[~m.exclude].reset_index(drop=True)
    d = m[m.dataset == "Leather"]
    ids = d.index.values
    y, folds = d.label_id.values, d.fold.values
    names = d.drop_duplicates("label_id").set_index("label_id").cls.sort_index()
    res = Parallel(n_jobs=-1, batch_size=32)(delayed(cues)(p) for p in d.path)
    C = {k: np.stack([r[0][k] for r in res]) for k in res[0][0]}
    meta = pd.DataFrame([r[1] for r in res]).assign(cls=d.cls.values)
    # JPEG/file metadata per class (is any of it class-specific?)
    jt = meta.groupby("cls").agg(file_kb=("file_kb", "mean"), q_luma=("q_luma", "nunique"), subsamp=("subsamp", "nunique"),
                                 progressive=("progressive", "mean"), has_icc=("has_icc", "mean"), has_exif=("has_exif", "mean"),
                                 dpi=("dpi", "mean"), n_sizes=("w", "nunique"))
    print("== JPEG / file metadata per class ==\n", jt.round(2).to_string(), "\n")
    jt.round(3).to_csv(OUT / "leather_file_meta_by_class.csv")
    z = np.load(ROOT / "artifacts" / "features" / "baselines" / "handcrafted" / "features.npz", allow_pickle=True)
    assert list(z["path"]) == list(m.path), "run sections/02_baselines/scripts/baseline_texture.py first (features out of sync with manifest)"
    C["texture (lbp+glcm_norm)"] = np.hstack([z["lbp"], z["glcm_norm"]])[ids]
    C["all non-texture cues"] = np.hstack([C[k] for k in ("colour", "bright", "illum", "noise", "file")])
    C["all cues + texture"] = np.hstack([C["all non-texture cues"], C["texture (lbp+glcm_norm)"]])
    C["mean only (matched on this)"] = C["bright"][:, :1]
    order = ["colour", "bright", "illum", "noise", "file", "all non-texture cues", "texture (lbp+glcm_norm)", "all cues + texture"]

    # ---- A. cue-only probes ----
    rows = []
    for k in order:
        for mn, mk in MODELS.items():
            a = cv_acc(C[k], y, folds, mk)
            rows.append(dict(cue=k, model=mn, acc=np.mean(a), sd=np.std(a, ddof=1), n_features=C[k].shape[1]))
    A = pd.DataFrame(rows).round(3); A.to_csv(OUT / "A_cue_probes.csv", index=False)
    print("== A. accuracy using only one cue (chance 0.167) ==\n", A.pivot(index="cue", columns="model", values="acc").loc[order].to_string(), "\n")

    # ---- B. brightness-tercile transfer inside each class ----
    gm = C["bright"][:, 0]
    terc = d.assign(g=gm).groupby("cls").g.transform(lambda s: pd.qcut(s, 3, labels=False, duplicates="drop")).values
    rows = []
    for k in ("bright", "illum", "texture (lbp+glcm_norm)", "all cues + texture"):
        for mn, mk in MODELS.items():
            for a_, b_, lab in ((0, 2, "dark->bright"), (2, 0, "bright->dark")):
                tr, te = terc == a_, terc == b_
                rows.append(dict(features=k, model=mn, direction=lab, acc=(mk().fit(C[k][tr], y[tr]).predict(C[k][te]) == y[te]).mean()))
            tr, te = terc != 1, terc == 1                       # control: train on both extremes, test on the middle
            rows.append(dict(features=k, model=mn, direction="extremes->middle", acc=(mk().fit(C[k][tr], y[tr]).predict(C[k][te]) == y[te]).mean()))
    B = pd.DataFrame(rows).round(3); B.to_csv(OUT / "B_tercile_transfer.csv", index=False)
    print("== B. train on one brightness tercile of each class, test on another ==\n",
          B.pivot_table(index=["features", "model"], columns="direction", values="acc").to_string(), "\n")

    # ---- C. brightness-matched class pairs ----
    pr = []
    for c1, c2 in combinations(sorted(d.label_id.unique()), 2):
        a, b = gm[y == c1], gm[y == c2]
        lo, hi = max(np.percentile(a, 10), np.percentile(b, 10)), min(np.percentile(a, 90), np.percentile(b, 90))
        if hi - lo < 3:
            continue
        sel = np.isin(y, [c1, c2]) & (gm >= lo) & (gm <= hi)
        n1, n2 = (sel & (y == c1)).sum(), (sel & (y == c2)).sum()
        if min(n1, n2) < 40:
            continue
        keep = np.flatnonzero(sel)
        # balance + equalise the brightness distribution: sample the smaller class's brightness bins from the larger one
        bins = np.linspace(lo, hi, 7)
        bi = np.digitize(gm, bins)
        rng = np.random.default_rng(SEED)
        chosen = []
        for bb in np.unique(bi[keep]):
            i1, i2 = keep[(y[keep] == c1) & (bi[keep] == bb)], keep[(y[keep] == c2) & (bi[keep] == bb)]
            n = min(len(i1), len(i2))
            if n:
                chosen += list(rng.choice(i1, n, replace=False)) + list(rng.choice(i2, n, replace=False))
        chosen = np.array(chosen)
        if len(chosen) < 60:
            continue
        for fs in ("mean only (matched on this)", "bright", "texture (lbp+glcm_norm)"):
            f = folds[chosen]
            accs = []
            for k in sorted(set(f)):
                tr, te = chosen[f != k], chosen[f == k]
                if len(set(y[te])) < 2 or len(set(y[tr])) < 2:
                    continue
                accs.append((MODELS["RF"]().fit(C[fs][tr], y[tr]).predict(C[fs][te]) == y[te]).mean())
            pr.append(dict(pair=f"{names[c1]} vs {names[c2]}", n=len(chosen), band=f"{lo:.0f}-{hi:.0f}", features=fs, acc=np.mean(accs)))
    Cdf = pd.DataFrame(pr).round(3)
    Cdf.to_csv(OUT / "C_matched_pairs.csv", index=False)
    if len(Cdf):
        print("== C. class pairs with overlapping brightness, brightness distribution equalised, RF, chance 0.5 ==")
        print(Cdf.pivot_table(index=["pair", "n", "band"], columns="features", values="acc").to_string())
        print("mean:", Cdf.groupby("features").acc.mean().round(3).to_dict())
    else:
        print("== C. no class pair has enough brightness overlap ==")

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6))
    sns.barplot(data=A, y="cue", x="acc", hue="model", order=order, ax=axes[0])
    axes[0].axvline(1 / 6, color="k", ls="--", lw=1); axes[0].set_title("Leather: accuracy by a single cue (пунктир — случайный)")
    axes[0].set_xlim(0, 1); axes[0].set_ylabel("")
    sns.barplot(data=B[B.model == "RF"], x="features", y="acc", hue="direction", ax=axes[1])
    axes[1].axhline(1 / 6, color="k", ls="--", lw=1); axes[1].tick_params(axis="x", rotation=15)
    axes[1].set_title("Перенос между тёмными/яркими снимками внутри класса (RF)"); axes[1].set_ylim(0, 1)
    plt.tight_layout(); plt.savefig(FIG / "14_leather_shortcut.png", dpi=130, bbox_inches="tight")
    print("saved", FIG / "14_leather_shortcut.png")
