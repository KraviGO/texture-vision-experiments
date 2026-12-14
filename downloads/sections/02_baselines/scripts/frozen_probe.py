#!/usr/bin/env python3
"""Frozen backbones -> linear probe, all models of the plan in one framework.

Backbones (shared/src/backbones.py): resnet18, resnet50, mobilenet_v3_large, efficientnet_b0 (ImageNet), dinov2_s14, dinov2_b14 (LVD-142M).
Features: `final` (pooled last stage; DINOv2: CLS + mean patch) and `multi` (pooled last three stages / last 4 blocks).
Classifier: StandardScaler + L2 logistic regression, C = 0.1 for every model (no tuning).
Inputs: rgb and gray_norm everywhere; Leather additionally gray, rgb_gw, rgb_chnorm (colour decomposition).
Protocols as in sections/02_baselines/scripts/baseline_texture.py: cv (leave-one-fold-out; Kylberg/KTH 4 folds, Leather 5) and fixed (train -> val/test; DTD official).
Outputs: reports/baselines/frozen_probe/{results_cv_folds,results_fixed,predictions,extraction_speed}.csv, embeddings artifacts/features/baselines/frozen_probe/emb_*.npy
"""
import sys, time, warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))
import backbones as bb  # noqa: E402
import vision_common as vc  # noqa: E402

warnings.filterwarnings("ignore")
OUT = ROOT / "reports" / "baselines" / "frozen_probe"
OUT.mkdir(parents=True, exist_ok=True)
EMBEDDINGS = ROOT / "artifacts" / "features" / "baselines" / "frozen_probe"
DEV = vc.get_device()
VARIANTS = {"default": ["rgb", "gray_norm"], "Leather": ["rgb", "rgb_gw", "rgb_chnorm", "gray", "gray_norm"]}
C_MAIN = 0.1


def variants_for(b, ds):
    """Leather colour decomposition (gray, rgb_gw, rgb_chnorm) is skipped for dinov2_b14 (slow on MPS); rgb and gray_norm stay."""
    return VARIANTS["default"] if (b == "dinov2_b14" and ds == "Leather") else VARIANTS.get(ds, VARIANTS["default"])


def emb_file(b, ds, v, kind):
    return EMBEDDINGS / f"emb_{b}_{ds}_{v}_{kind}.npy"


@torch.no_grad()
def extract(m):
    speed = []
    imgs = {ds: vc.get_images(ds, d.path.values) for ds, d in m.groupby("dataset")}
    for b in bb.ALL:
        need = [(ds, v) for ds in imgs for v in variants_for(b, ds) if not (emb_file(b, ds, v, "final").exists() and emb_file(b, ds, v, "multi").exists())]
        if not need:
            continue
        net = bb.load(b).to(DEV)
        f = bb.feature_fn(b, net)
        n_img, t0 = 0, time.time()
        for ds, v in need:
            A = imgs[ds]
            fin, mul = [], []
            for i in range(0, len(A), 64):
                x = torch.from_numpy(np.ascontiguousarray(A[i:i + 64])).to(DEV).permute(0, 3, 1, 2).float() / 255
                a, c = f(vc.make_variant(x, v))
                fin.append(a.float().cpu().numpy()); mul.append(c.float().cpu().numpy())
            fin, mul = np.concatenate(fin), np.concatenate(mul)
            assert np.isfinite(fin).all() and np.isfinite(mul).all()
            EMBEDDINGS.mkdir(parents=True, exist_ok=True)
            np.save(emb_file(b, ds, v, "final"), fin.astype(np.float32)); np.save(emb_file(b, ds, v, "multi"), mul.astype(np.float32))
            n_img += len(A)
            print(f"embedded {b} {ds} {v} ({time.time() - t0:.0f}s)", flush=True)
        speed.append(dict(backbone=b, images=n_img, seconds=time.time() - t0, img_per_s=n_img / (time.time() - t0), params_M=bb.n_params(net)))
        del net
        vc.empty_cache(DEV)
    return speed


def clf():
    return make_pipeline(StandardScaler(), LogisticRegression(C=C_MAIN, max_iter=3000))


def metrics(y, p):
    return dict(acc=accuracy_score(y, p), bal_acc=balanced_accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"))


def evaluate(m):
    cv, fx, preds = [], [], []
    for b in bb.ALL:
        for ds, d in m.groupby("dataset"):
            y = d.label_id.values
            chance = 1 / d.label_id.nunique()
            for v in variants_for(b, ds):
                for kind in ("final", "multi"):
                    X = np.load(emb_file(b, ds, v, kind))
                    if ds != "DTD":
                        for k in sorted(d.fold.unique()):
                            tr, te = (d.fold != k).values, (d.fold == k).values
                            p = clf().fit(X[tr], y[tr]).predict(X[te])
                            cv.append(dict(dataset=ds, backbone=b, variant=v, layer=kind, fold=k, n_test=int(te.sum()), chance=chance, **metrics(y[te], p)))
                            preds.append(pd.DataFrame(dict(dataset=ds, backbone=b, variant=v, layer=kind, protocol="cv", fold=k, path=d.path.values[te], y=y[te], pred=p)))
                    tr = (d.split == "train").values
                    c = clf().fit(X[tr], y[tr])
                    for part in ("val", "test"):
                        s = (d.split == part).values
                        p = c.predict(X[s])
                        fx.append(dict(dataset=ds, backbone=b, variant=v, layer=kind, part=part, n=int(s.sum()), chance=chance, **metrics(y[s], p)))
                        if part == "test":
                            preds.append(pd.DataFrame(dict(dataset=ds, backbone=b, variant=v, layer=kind, protocol="fixed", fold=-1, path=d.path.values[s], y=y[s], pred=p)))
            print("evaluated", b, ds, flush=True)
    return pd.DataFrame(cv), pd.DataFrame(fx), pd.concat(preds)


if __name__ == "__main__":
    m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv")
    m = m[~m.exclude].reset_index(drop=True)
    speed = extract(m)
    if speed:
        old = OUT / "extraction_speed.csv"
        pd.concat([pd.read_csv(old), pd.DataFrame(speed)]).drop_duplicates("backbone", keep="last").to_csv(old, index=False) if old.exists() else pd.DataFrame(speed).to_csv(old, index=False)
    cv, fx, preds = evaluate(m)
    cv.to_csv(OUT / "results_cv_folds.csv", index=False); fx.to_csv(OUT / "results_fixed.csv", index=False); preds.to_csv(OUT / "predictions.csv", index=False)
    pd.set_option("display.width", 220)
    g = cv.groupby(["dataset", "backbone", "variant", "layer"]).acc.mean().unstack(["variant", "layer"])
    print("\n== CV accuracy (Kylberg, KTH, Leather) ==\n", g.round(3).to_string())
    t = fx[(fx.part == "test") & (fx.dataset == "DTD")].pivot_table(index="backbone", columns=["variant", "layer"], values="acc")
    print("\n== DTD official test accuracy ==\n", t.round(3).to_string())
    # sanity: ResNet-50 here == earlier sections/02_baselines/scripts/cnn_baseline.py (l4 = final, l234 = multi)
    old = pd.read_csv(ROOT / "reports" / "baselines" / "cnn_probe" / "results_cv_folds.csv").assign(layer=lambda d: d.layer.map({"l4": "final", "l234": "multi"}))
    a = old.groupby(["dataset", "variant", "layer"]).acc.mean()
    b = cv[cv.backbone == "resnet50"].groupby(["dataset", "variant", "layer"]).acc.mean()
    j = pd.concat([a.rename("old"), b.rename("new")], axis=1).dropna()
    print(f"\nresnet50 vs earlier cnn_baseline: {len(j)} configs, max |diff| = {(j.old - j.new).abs().max():.5f}")
