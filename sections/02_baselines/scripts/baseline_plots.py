#!/usr/bin/env python3
"""Figures and per-class tables from reports/baselines/handcrafted/*.csv (run sections/02_baselines/scripts/baseline_texture.py first)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parents[3]
B, FIG = ROOT / "reports" / "baselines" / "handcrafted", ROOT / "reports" / "baselines" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
ORDER = ["Kylberg", "KTH-TIPS2-b", "DTD", "Leather"]
FS = ["bright (mean,std)", "lbp", "glcm_norm", "lbp+glcm_norm"]

cv = pd.read_csv(B / "results_cv_folds.csv")
fx = pd.read_csv(B / "results_fixed.csv")
fx_test = fx[fx.part == "test"]
man = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv").drop_duplicates(["dataset", "path"])
names = man.drop_duplicates(["dataset", "label_id"]).set_index(["dataset", "label_id"]).cls

# ---- 1. accuracy by feature set (cv mean +- std over folds; DTD: fixed official test split) ----
rows = []
for ds in ORDER:
    for fs in FS:
        for mn in ("LR", "RF"):
            if ds == "DTD":
                r = fx_test[(fx_test.dataset == ds) & (fx_test.features == fs) & (fx_test.model == mn)].acc
                rows.append(dict(dataset=ds, features=fs, model=mn, acc=r.iloc[0], sd=0.0))
            else:
                r = cv[(cv.dataset == ds) & (cv.features == fs) & (cv.model == mn)].acc
                rows.append(dict(dataset=ds, features=fs, model=mn, acc=r.mean(), sd=r.std()))
bar = pd.DataFrame(rows)
fig, axes = plt.subplots(1, 2, figsize=(15, 4.8), sharey=True)
for ax, mn in zip(axes, ("LR", "RF")):
    d = bar[bar.model == mn]
    sns.barplot(data=d, x="dataset", y="acc", hue="features", order=ORDER, hue_order=FS, ax=ax)
    for i, ds in enumerate(ORDER):
        ax.hlines(1 / man[man.dataset == ds].cls.nunique(), i - .4, i + .4, colors="k", linestyles="--", lw=1)
    ax.set_title(f"{mn}: accuracy (пунктир — случайный уровень)"); ax.set_ylim(0, 1.02); ax.set_xlabel("")
axes[1].legend(fontsize=8, loc="upper right"); axes[0].legend_.remove()
plt.tight_layout(); plt.savefig(FIG / "12_baseline_accuracy.png", dpi=130, bbox_inches="tight"); plt.close()

# ---- 2. confusion matrices of the main feature set (LR), cv for datasets with folds, fixed test for DTD ----
pr = pd.read_csv(B / "predictions.csv")
fig, axes = plt.subplots(1, 4, figsize=(26, 6.4))
pc = []
for ax, ds in zip(axes, ORDER):
    d = pr[(pr.dataset == ds) & (pr.model == "LR") & (pr.features == "lbp+glcm_norm") & (pr.protocol == ("fixed" if ds == "DTD" else "cv"))]
    labels = sorted(d.y.unique())
    cm = confusion_matrix(d.y, d.pred, labels=labels, normalize="true")
    tick = [names[(ds, l)][:12] for l in labels]
    sns.heatmap(cm, ax=ax, cmap="Blues", vmin=0, vmax=1, cbar=False, xticklabels=tick if len(labels) <= 28 else False,
                yticklabels=tick if len(labels) <= 28 else False)
    ax.tick_params(labelsize=6 if len(labels) > 12 else 9)
    ax.set_title(f"{ds}: acc={np.mean(d.y == d.pred):.3f}")
    f1 = f1_score(d.y, d.pred, labels=labels, average=None)
    pc += [dict(dataset=ds, cls=names[(ds, l)], f1=round(v, 3), n=int((d.y == l).sum())) for l, v in zip(labels, f1)]
plt.tight_layout(); plt.savefig(FIG / "13_baseline_confusion.png", dpi=110, bbox_inches="tight"); plt.close()
pcdf = pd.DataFrame(pc); pcdf.to_csv(B / "per_class_f1_main_LR.csv", index=False)
for ds in ORDER:
    d = pcdf[pcdf.dataset == ds].sort_values("f1")
    print(f"{ds}: worst", dict(zip(d.cls.head(4), d.f1.head(4))), "| best", dict(zip(d.cls.tail(3), d.f1.tail(3))))

# ---- 3. KTH: accuracy by held-out sample (the hard part of the protocol) ----
k = cv[(cv.dataset == "KTH-TIPS2-b") & (cv.features == "lbp+glcm_norm")].pivot(index="fold", columns="model", values="acc")
k.index = [f"held-out {chr(97 + int(i))}" for i in k.index]; print("\nKTH per held-out sample:\n", k.round(3).to_string())
l = cv[(cv.dataset == "Leather") & (cv.features == "lbp+glcm_norm")].pivot(index="fold", columns="model", values="acc")
print("\nLeather per fold:\n", l.round(3).to_string())
print("\nsaved figures 12_baseline_accuracy.png, 13_baseline_confusion.png")
