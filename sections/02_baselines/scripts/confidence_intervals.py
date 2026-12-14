#!/usr/bin/env python3
"""95% confidence intervals for every method (LBP+GLCM x LR/RF, ResNet-50 linear probe) and paired differences.

Method: cluster (group) bootstrap over the leakage groups of splits/baseline_audit/manifest.csv, B = 2000 resamples of whole groups
(Kylberg: class+source image, KTH-TIPS2-b: physical sample, Leather: near-copy cluster, DTD: image). Images of one group are
strongly correlated, so a plain per-image bootstrap would give intervals that are too narrow (design effect `deff` below).
The very same resamples are used for all methods of a dataset, hence differences are *paired*.
Protocols: `cv` = pooled leave-one-fold-out predictions (Kylberg, KTH, Leather); `fixed` = manifest test split (all; DTD official).
Also reported: between-fold mean +- sd and a t-interval over folds (captures training-set variation, wide for 4-5 folds).
What it does NOT cover: variation of the data collection itself (e.g. only 4 physical samples per KTH material, unknown leather pieces),
random-forest seeds, hyper-parameter choice.
Outputs: reports/baselines/confidence_intervals/intervals.csv, reports/baselines/confidence_intervals/paired_differences.csv, reports/baselines/figures/16_confidence_intervals.png
"""
import sys, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[3]
OUT, FIG = ROOT / "reports" / "baselines" / "confidence_intervals", ROOT / "reports" / "baselines" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")
B, SEED, ALPHA = 2000, 0, 0.05


def load():
    hand = pd.read_csv(ROOT / "reports" / "baselines" / "handcrafted" / "predictions.csv")
    hand = hand.assign(family="LBP+GLCM", method=hand.features, layer="")
    cnn = pd.read_csv(ROOT / "reports" / "baselines" / "cnn_probe" / "predictions.csv")
    cnn = cnn.assign(family="ResNet-50 probe", method=cnn.variant, model="LR")
    cols = ["dataset", "family", "method", "layer", "model", "protocol", "path", "y", "pred"]
    return pd.concat([hand[cols], cnn[cols]], ignore_index=True)


def metrics_from_conf(C):
    """C: (..., K, K) confusion counts (rows = true). Returns accuracy and macro-F1 over classes that occur."""
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    row, col = C.sum(-1), C.sum(-2)
    acc = tp.sum(-1) / np.maximum(row.sum(-1), 1)
    den = row + col
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), np.nan)
    return acc, np.nanmean(f1, axis=-1)


def label(k):
    fam, meth, layer, model = k
    return f"{fam} | {meth}{' ' + layer if layer else ''} | {model}"


def main():
    P = load()
    m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv")
    grp = m.set_index(["dataset", "path"]).group
    cvf = pd.concat([pd.read_csv(ROOT / "reports" / "baselines" / "handcrafted" / "results_cv_folds.csv").assign(family="LBP+GLCM", method=lambda d: d.features, layer=""),
                     pd.read_csv(ROOT / "reports" / "baselines" / "cnn_probe" / "results_cv_folds.csv").assign(family="ResNet-50 probe", method=lambda d: d.variant, model="LR")])
    rng = np.random.default_rng(SEED)
    rows, diffs = [], []
    for (ds, proto), d in P.groupby(["dataset", "protocol"]):
        keys = sorted(set(map(tuple, d[["family", "method", "layer", "model"]].values)))
        paths = np.sort(d[(d.family == keys[0][0]) & (d.method == keys[0][1]) & (d.layer == keys[0][2]) & (d.model == keys[0][3])].path.unique())
        gid = pd.factorize(pd.Series([grp[(ds, p)] for p in paths]))[0]
        G, n = gid.max() + 1, len(paths)
        K = int(d.y.max()) + 1
        W = rng.multinomial(G, np.full(G, 1 / G), size=B).astype(np.float32)        # same resamples for all methods
        acc_b = {}
        for key in keys:
            q = d[(d.family == key[0]) & (d.method == key[1]) & (d.layer == key[2]) & (d.model == key[3])].set_index("path").loc[paths]
            assert len(q) == n and q.index.is_unique
            y, pr = q.y.values, q.pred.values
            Cg = np.bincount(gid * K * K + y * K + pr, minlength=G * K * K).reshape(G, K * K).astype(np.float32)
            a0, f0 = metrics_from_conf(Cg.sum(0).reshape(K, K))
            assert abs(a0 - (y == pr).mean()) < 1e-6 and abs(f0 - f1_score(y, pr, average="macro")) < 1e-6
            ab, fb = metrics_from_conf((W @ Cg).reshape(B, K, K))
            acc_b[key] = ab
            lo, hi = np.percentile(ab, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
            flo, fhi = np.percentile(fb, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
            se_binom = np.sqrt(a0 * (1 - a0) / n)
            row = dict(dataset=ds, protocol=proto, family=key[0], method=key[1], layer=key[2], model=key[3], n=n, groups=int(G),
                       acc=a0, acc_lo=lo, acc_hi=hi, f1=f0, f1_lo=flo, f1_hi=fhi, se_boot=ab.std(ddof=1), se_binom=se_binom,
                       deff=(ab.std(ddof=1) / se_binom) ** 2 if se_binom > 0 else np.nan)
            if proto == "cv":
                f = cvf[(cvf.dataset == ds) & (cvf.family == key[0]) & (cvf.method == key[1]) & (cvf.layer == key[2]) & (cvf.model == key[3])].acc.values
                t = stats.t.ppf(1 - ALPHA / 2, len(f) - 1)
                row.update(n_folds=len(f), fold_mean=f.mean(), fold_sd=f.std(ddof=1),
                           fold_ci_lo=f.mean() - t * f.std(ddof=1) / np.sqrt(len(f)), fold_ci_hi=f.mean() + t * f.std(ddof=1) / np.sqrt(len(f)))
            rows.append(row)

        def pair(name, a, b):
            if a in acc_b and b in acc_b:
                dd = acc_b[a] - acc_b[b]
                lo, hi = np.percentile(dd, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
                pa = next(r["acc"] for r in rows if (r["dataset"], r["protocol"]) == (ds, proto) and (r["family"], r["method"], r["layer"], r["model"]) == a)
                pb = next(r["acc"] for r in rows if (r["dataset"], r["protocol"]) == (ds, proto) and (r["family"], r["method"], r["layer"], r["model"]) == b)
                diffs.append(dict(dataset=ds, protocol=proto, comparison=name, diff=pa - pb, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))

        H, N = "LBP+GLCM", "ResNet-50 probe"
        for model in ("LR", "RF"):
            pair(f"LBP+GLCM_norm - brightness ({model})", (H, "lbp+glcm_norm", "", model), (H, "bright (mean,std)", "", model))
            pair(f"CNN rgb l234 - LBP+GLCM_norm ({model})", (N, "rgb", "l234", "LR"), (H, "lbp+glcm_norm", "", model))
        pair("CNN rgb l4 - LBP+GLCM_norm (LR)", (N, "rgb", "l4", "LR"), (H, "lbp+glcm_norm", "", "LR"))
        pair("CNN l234 - l4 (rgb)", (N, "rgb", "l234", "LR"), (N, "rgb", "l4", "LR"))
        pair("CNN gray_norm l234 - LBP+GLCM_norm (RF)", (N, "gray_norm", "l234", "LR"), (H, "lbp+glcm_norm", "", "RF"))
        for layer in ("l4", "l234"):
            for v in ("gray_norm", "gray", "rgb_gw", "rgb_chnorm"):
                pair(f"colour effect {layer}: rgb - {v}", (N, "rgb", layer, "LR"), (N, v, layer, "LR"))
        pair("brightness RF - LBP+GLCM_norm RF", (H, "bright (mean,std)", "", "RF"), (H, "lbp+glcm_norm", "", "RF"))
        pair("glcm_raw - glcm_norm (RF)", (H, "glcm_raw", "", "RF"), (H, "glcm_norm", "", "RF"))
        print("done", ds, proto, f"(n={n}, groups={G})", flush=True)

    R = pd.DataFrame(rows)
    D = pd.DataFrame(diffs)
    R.round(4).to_csv(OUT / "intervals.csv", index=False)
    D.round(4).to_csv(OUT / "paired_differences.csv", index=False)
    return R, D


def figure(R):
    show = [("LBP+GLCM", "bright (mean,std)", "", "RF"), ("LBP+GLCM", "lbp+glcm_norm", "", "LR"), ("LBP+GLCM", "lbp+glcm_norm", "", "RF"),
            ("ResNet-50 probe", "rgb", "l4", "LR"), ("ResNet-50 probe", "rgb", "l234", "LR"),
            ("ResNet-50 probe", "gray", "l234", "LR"), ("ResNet-50 probe", "rgb_chnorm", "l234", "LR"), ("ResNet-50 probe", "gray_norm", "l4", "LR"),
            ("ResNet-50 probe", "gray_norm", "l234", "LR")]
    order = ["Kylberg", "KTH-TIPS2-b", "DTD", "Leather"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    for ax, ds in zip(axes.ravel(), order):
        proto = "fixed" if ds == "DTD" else "cv"
        d = R[(R.dataset == ds) & (R.protocol == proto)]
        items = []
        for k in show:
            r = d[(d.family == k[0]) & (d.method == k[1]) & (d.layer == k[2]) & (d.model == k[3])]
            if len(r):
                items.append((label(k).replace("LBP+GLCM | ", "").replace("ResNet-50 probe | ", "CNN "), r.iloc[0]))
        for i, (name, r) in enumerate(items[::-1]):
            col = "#4C78A8" if name.startswith("CNN") else "#E45756"
            ax.plot([r.acc_lo, r.acc_hi], [i, i], color=col, lw=3.5, solid_capstyle="butt")
            ax.plot(r.acc, i, "o", color="k", ms=4)
            if proto == "cv":
                ax.plot([r.fold_ci_lo, r.fold_ci_hi], [i - .22, i - .22], color="gray", lw=1.2)
        ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _ in items][::-1], fontsize=8)
        ax.set_xlim(0, 1.02); ax.set_title(f"{ds} ({'CV pooled' if proto == 'cv' else 'official test'}, n={int(d.n.iloc[0])}, групп={int(d.groups.iloc[0])})")
        ax.set_xlabel("accuracy: толстая линия — 95% group-bootstrap CI; серая — t-интервал по fold")
        ax.grid(axis="x", alpha=.4)
    plt.tight_layout(); plt.savefig(FIG / "16_confidence_intervals.png", dpi=130, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    R, D = main()
    figure(R)
    pd.set_option("display.width", 220, "display.max_rows", 300)
    for ds in ("Kylberg", "KTH-TIPS2-b", "DTD", "Leather"):
        proto = "fixed" if ds == "DTD" else "cv"
        d = R[(R.dataset == ds) & (R.protocol == proto) & (((R.method == "lbp+glcm_norm")) | (R.method == "bright (mean,std)") | (R.method.isin(["rgb", "gray_norm"])))]
        print(f"\n== {ds} [{proto}] accuracy with 95% group-bootstrap CI ==")
        print(d.assign(ci=lambda x: x.apply(lambda r: f"[{r.acc_lo:.3f}, {r.acc_hi:.3f}]", axis=1))[["family", "method", "layer", "model", "acc", "ci", "f1", "deff"]].round(3).to_string(index=False))
    print("\n== paired differences (cv; DTD fixed) ==")
    print(D[(D.protocol == "cv") | (D.dataset == "DTD")].round(3).to_string(index=False))
