#!/usr/bin/env python3
"""CNN baseline: frozen ImageNet ResNet-50 -> global-average-pooled features -> linear probe (standardize + L2 logistic regression).

Same protocols as sections/02_baselines/scripts/baseline_texture.py (splits/baseline_audit/manifest.csv, rows with exclude=True dropped):
  cv    - leave-one-fold-out over `fold` (Kylberg/KTH: 4 folds a-d, Leather: 5 folds of near-copy clusters); DTD: not in cv
  fixed - train -> val/test of the manifest `split` column (DTD: official split1)
Input variants (center square crop -> 224x224):
  rgb       - RGB as is (ImageNet normalisation)                       [all datasets]
  gray_norm - luminance, per-image z-score, replicated to 3 channels   [all datasets]: no colour, no brightness/contrast level
  Leather only, to split the colour contribution apart:
  gray      - luminance (brightness kept, colour removed)
  rgb_gw    - gray-world colour constancy (channel means equalised: global colour cast removed, brightness kept)
  rgb_chnorm- per-channel per-image z-score (colour cast, brightness and contrast removed, relative colour kept)
Features: l4 = GAP(layer4) 2048-d (main); l234 = concat GAP(layer2,3,4) 3584-d (mid-level features suit textures).
Fixed C = 0.1 (no tuning); sensitivity to C is reported on the fixed split.
Weights: checkpoints/pretrained/resnet50-11ad3fa6.pth (https://download.pytorch.org/models/resnet50-11ad3fa6.pth, IMAGENET1K_V1).
Outputs: reports/baselines/cnn_probe/*.csv, artifacts/features/baselines/cnn_probe/emb_*.npz (cache), reports/baselines/figures/15_cnn_baseline.png
"""
import sys, warnings
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torchvision.models import resnet50

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))
DATA, OUT, FIG = ROOT / "data", ROOT / "reports" / "baselines" / "cnn_probe", ROOT / "reports" / "baselines" / "figures"
EMBEDDINGS = ROOT / "artifacts" / "features" / "baselines" / "cnn_probe"
WEIGHTS = ROOT / "checkpoints" / "pretrained" / "resnet50-11ad3fa6.pth"
SIZE, BATCH, C_MAIN, SEED = 224, 64, 0.1, 0
VARIANTS = {"default": ["rgb", "gray_norm"], "Leather": ["rgb", "rgb_gw", "rgb_chnorm", "gray", "gray_norm"]}
warnings.filterwarnings("ignore")
torch.manual_seed(SEED)
IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Imgs(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(DATA / self.paths[i]) as im:
            a = np.asarray(im.convert("RGB"))
        h, w = a.shape[:2]
        s = min(h, w)
        a = a[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
        a = cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_AREA if s > SIZE else cv2.INTER_CUBIC)
        return torch.from_numpy(a).permute(2, 0, 1)                     # uint8 3xHxW


def make_variant(x, name):
    """x: float B x 3 x H x W in [0,1] -> network input."""
    lum = (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])
    if name == "rgb":
        return (x - IM_MEAN.to(x.device)) / IM_STD.to(x.device)
    if name == "gray":
        return (lum.repeat(1, 3, 1, 1) - IM_MEAN.to(x.device)) / IM_STD.to(x.device)
    if name == "gray_norm":
        z = (lum - lum.mean((2, 3), keepdim=True)) / (lum.std((2, 3), keepdim=True) + 1e-6)
        return z.repeat(1, 3, 1, 1)
    if name == "rgb_gw":
        m = x.mean((2, 3), keepdim=True)
        x = (x * (m.mean(1, keepdim=True) / (m + 1e-6))).clamp(0, 1)
        return (x - IM_MEAN.to(x.device)) / IM_STD.to(x.device)
    if name == "rgb_chnorm":
        return (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-6)
    raise ValueError(name)


def load_model(dev):
    net = resnet50()
    net.load_state_dict(torch.load(WEIGHTS, map_location="cpu"))
    return net.eval().to(dev)


@torch.no_grad()
def embed(net, dev, paths, variants):
    out = {v: [] for v in variants}
    dl = torch.utils.data.DataLoader(Imgs(paths), batch_size=BATCH, num_workers=4, shuffle=False)
    for xb in dl:
        x = xb.to(dev).float() / 255
        for v in variants:
            h = net.maxpool(net.relu(net.bn1(net.conv1(make_variant(x, v)))))
            f2 = net.layer2(net.layer1(h)); f3 = net.layer3(f2); f4 = net.layer4(f3)
            out[v].append(torch.cat([f2.mean((2, 3)), f3.mean((2, 3)), f4.mean((2, 3))], 1).float().cpu().numpy())
    return {v: np.concatenate(a) for v, a in out.items()}


def get_embeddings(m, dev):
    EMBEDDINGS.mkdir(parents=True, exist_ok=True)
    net = None
    E = {}
    for ds, d in m.groupby("dataset"):
        variants = VARIANTS.get(ds, VARIANTS["default"])
        files = {v: EMBEDDINGS / f"emb_{ds}_{v}.npz" for v in variants}
        ok = all(f.exists() and list(np.load(f, allow_pickle=True)["path"]) == list(d.path) for f in files.values())
        if not ok:
            net = net or load_model(dev)
            res = embed(net, dev, d.path.values, variants)
            for v in variants:
                np.savez_compressed(files[v], path=np.array(d.path), X=res[v].astype(np.float32))
            print("embedded", ds, variants, flush=True)
        for v in variants:
            E[(ds, v)] = np.load(files[v], allow_pickle=True)["X"]
            assert np.isfinite(E[(ds, v)]).all()
    return E


def clf(C=C_MAIN):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def metrics(y, p):
    return dict(acc=accuracy_score(y, p), bal_acc=balanced_accuracy_score(y, p), macro_f1=f1_score(y, p, average="macro"))


def evaluate(m, E):
    cv, fx, sweep, preds = [], [], [], []
    for ds, d in m.groupby("dataset"):
        y = d.label_id.values
        chance = 1 / d.label_id.nunique()
        for v in VARIANTS.get(ds, VARIANTS["default"]):
            for layer, cols in (("l4", slice(-2048, None)), ("l234", slice(None))):
                X = E[(ds, v)][:, cols]
                if ds != "DTD":
                    for k in sorted(d.fold.unique()):
                        tr, te = (d.fold != k).values, (d.fold == k).values
                        p = clf().fit(X[tr], y[tr]).predict(X[te])
                        cv.append(dict(dataset=ds, variant=v, layer=layer, fold=k, n_test=int(te.sum()), chance=chance, **metrics(y[te], p)))
                        preds.append(pd.DataFrame(dict(dataset=ds, variant=v, layer=layer, protocol="cv", fold=k,
                                                       path=d.path.values[te], y=y[te], pred=p)))
                tr = (d.split == "train").values
                c = clf().fit(X[tr], y[tr])
                for part in ("val", "test"):
                    s = (d.split == part).values
                    p = c.predict(X[s])
                    fx.append(dict(dataset=ds, variant=v, layer=layer, part=part, n=int(s.sum()), chance=chance, **metrics(y[s], p)))
                    if part == "test":
                        preds.append(pd.DataFrame(dict(dataset=ds, variant=v, layer=layer, protocol="fixed", fold=-1,
                                                       path=d.path.values[s], y=y[s], pred=p)))
            for C in (0.01, 0.1, 1.0):                                            # sensitivity to C, l4, fixed split
                X = E[(ds, v)][:, -2048:]
                tr, te = (d.split == "train").values, (d.split == "test").values
                sweep.append(dict(dataset=ds, variant=v, C=C, test_acc=accuracy_score(y[te], clf(C).fit(X[tr], y[tr]).predict(X[te]))))
        print("done", ds, flush=True)
    return pd.DataFrame(cv), pd.DataFrame(fx), pd.DataFrame(sweep), pd.concat(preds)


def leather_transfer(m, E):
    """Leather: inside every class split images by mean gray level into terciles; train on one tercile, test on another.
    Brightness taken from the LBP/GLCM feature cache (mean gray of the 128px crop)."""
    z = np.load(ROOT / "artifacts" / "features" / "baselines" / "handcrafted" / "features.npz", allow_pickle=True)
    assert list(z["path"]) == list(m.path)
    d = m[m.dataset == "Leather"]
    g = z["bright"][d.index.values, 0]
    terc = d.assign(g=g).groupby("cls").g.transform(lambda x: pd.qcut(x, 3, labels=False, duplicates="drop")).values
    y = d.label_id.values
    rows = []
    for v in VARIANTS["Leather"]:
        for layer, cols in (("l4", slice(-2048, None)), ("l234", slice(None))):
            X = E[("Leather", v)][:, cols]
            for lab, (a, b) in {"dark->bright": (0, 2), "bright->dark": (2, 0)}.items():
                tr, te = terc == a, terc == b
                rows.append(dict(variant=v, layer=layer, direction=lab, acc=accuracy_score(y[te], clf().fit(X[tr], y[tr]).predict(X[te]))))
            tr, te = terc != 1, terc == 1
            rows.append(dict(variant=v, layer=layer, direction="extremes->middle", acc=accuracy_score(y[te], clf().fit(X[tr], y[tr]).predict(X[te]))))
    return pd.DataFrame(rows)


def figure(cv, fx):
    FIG.mkdir(parents=True, exist_ok=True)
    rows = []
    for (ds, v, layer), g in cv.groupby(["dataset", "variant", "layer"]):
        rows.append(dict(dataset=ds, variant=v, layer=layer, acc=g.acc.mean(), sd=g.acc.std()))
    for (ds, v, layer), g in fx[(fx.part == "test") & (fx.dataset == "DTD")].groupby(["dataset", "variant", "layer"]):
        rows.append(dict(dataset=ds, variant=v, layer=layer, acc=g.acc.iloc[0], sd=0.0))
    bar = pd.DataFrame(rows)
    order = ["Kylberg", "KTH-TIPS2-b", "DTD", "Leather"]
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.6), sharey=True)
    for ax, layer in zip(axes, ("l4", "l234")):
        sns.barplot(data=bar[bar.layer == layer], x="dataset", y="acc", hue="variant", order=order,
                    hue_order=["rgb", "rgb_gw", "rgb_chnorm", "gray", "gray_norm"], ax=ax)
        ax.set_title({"l4": "ResNet-50 layer4 (2048-d), linear probe", "l234": "layers 2+3+4 (3584-d), linear probe"}[layer])
        ax.set_ylim(0, 1.02); ax.set_xlabel("")
    axes[0].legend_.remove(); axes[1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), title="вход")
    plt.tight_layout(); plt.savefig(FIG / "15_cnn_baseline.png", dpi=130, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv")
    m = m[~m.exclude].reset_index(drop=True)
    E = get_embeddings(m, dev)
    E = {k: v for k, v in E.items()}
    cv, fx, sweep, preds = evaluate(m, E)
    OUT.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUT / "results_cv_folds.csv", index=False); fx.to_csv(OUT / "results_fixed.csv", index=False)
    sweep.to_csv(OUT / "results_C_sweep.csv", index=False); preds.to_csv(OUT / "predictions.csv", index=False)
    figure(cv, fx)
    tr_ = leather_transfer(m, E); tr_.to_csv(OUT / "results_leather_transfer.csv", index=False)
    names = m[m.dataset == "Leather"].drop_duplicates("label_id").set_index("label_id").cls.sort_index()
    pl = preds[(preds.dataset == "Leather") & (preds.layer == "l4") & (preds.protocol == "cv")].groupby("variant").apply(
        lambda g: pd.Series(f1_score(g.y, g.pred, average=None), index=names.values)).round(3)
    pl.to_csv(OUT / "leather_per_class_f1_l4.csv")
    pd.set_option("display.width", 200)
    print("\n== CV leave-one-fold-out, accuracy mean (sd) ==")
    g = cv.groupby(["dataset", "variant", "layer"]).acc.agg(["mean", "std"]).round(3)
    print(g.unstack("layer").to_string())
    print("\n== fixed split, TEST accuracy ==")
    print(fx[fx.part == "test"].pivot_table(index=["dataset", "variant"], columns="layer", values="acc").round(3).to_string())
    print("\n== Leather: brightness-tercile transfer inside classes (chance 0.167) ==")
    print(tr_.pivot_table(index=["variant", "layer"], columns="direction", values="acc").round(3).to_string())
    print("\n== Leather: per-class F1 (CV, l4) ==\n", pl.to_string())
    print("\n== sensitivity to C (l4, fixed split test) ==")
    print(sweep.pivot_table(index=["dataset", "variant"], columns="C", values="test_acc").round(3).to_string())
