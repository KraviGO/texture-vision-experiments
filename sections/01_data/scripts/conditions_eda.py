#!/usr/bin/env python3
"""EDA of the capture conditions (what a model could use instead of texture structure).

A. KTH-TIPS2-b: data-driven structure of `im` (1..12) and `scale` (2..10): illumination direction proxies, similarity of
   frames inside a sample, spectral centroid vs scale, size anomalies per scale.
B. Condition predictability + variance partition: how much of the ResNet-50 embedding (and of simple statistics) is explained by
   class vs capture condition (KTH: sample/scale/im, Kylberg: source image a-d, Leather: class only).
C. DTD: joint (multi-attribute) annotations, label ambiguity vs. per-class CNN F1, image sizes.
D. Kylberg: patch correlation (same source image vs other source vs other class).
Outputs: reports/data_audit/conditions/*.csv and reports/data_audit/figures/2*_*.png
"""
import sys, warnings
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from joblib import Parallel, delayed
from PIL import Image
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))
import eda_utils as eu  # noqa: E402

warnings.filterwarnings("ignore")
DATA, OUT, FIG = ROOT / "data", ROOT / "reports" / "data_audit" / "conditions", ROOT / "reports" / "data_audit" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
sns.set_theme(style="whitegrid", context="notebook")
SEED = 0


# ---------------------------------------------------------------- A. KTH structure
def kth_desc(path):
    with Image.open(path) as im:
        g = eu.to_gray(im)
    h, w = g.shape
    s = min(h, w)
    g = cv2.resize(g[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s], (64, 64), interpolation=cv2.INTER_AREA)
    m = g.mean()
    lr = (g[:, 32:].mean() - g[:, :32].mean()) / m
    tb = (g[:32].mean() - g[32:].mean()) / m
    low = cv2.resize(cv2.GaussianBlur(g, (0, 0), 4), (8, 8), interpolation=cv2.INTER_AREA).ravel()
    low = (low - low.mean()) / (low.std() + 1e-6)
    p = np.abs(np.fft.fftshift(np.fft.fft2(g - m))) ** 2
    yy, xx = np.indices(p.shape); r = np.hypot(yy - 32, xx - 32)
    sel = (r > 1) & (r < 32)
    centroid = (r[sel] * p[sel]).sum() / p[sel].sum()
    hpf = g - cv2.GaussianBlur(g, (0, 0), 2.0)
    hpf = cv2.resize(hpf, (48, 48), interpolation=cv2.INTER_AREA).ravel()
    hpf = (hpf - hpf.mean()) / (hpf.std() + 1e-6)
    return dict(mean=m, std=g.std(), lr=lr, tb=tb, centroid=centroid), low, hpf


def part_a():
    k = eu.kth_meta(DATA / "KTH-TIPS2-b")
    res = Parallel(n_jobs=-1, batch_size=32)(delayed(kth_desc)(p) for p in k.path)
    d = pd.concat([k.reset_index(drop=True), pd.DataFrame([r[0] for r in res])], axis=1)
    L = np.stack([r[1] for r in res])
    Hf = np.stack([r[2] for r in res])
    d["sid"] = d.material + "/" + d.sample_id
    # relative brightness of every frame vs the mean of the 12 frames of its (sample, scale)
    d["rel_mean"] = d["mean"] / d.groupby(["sid", "scale"])["mean"].transform("mean")
    d["rel_std"] = d["std"] / d.groupby(["sid", "scale"])["std"].transform("mean")
    byim = d.groupby("im")[["rel_mean", "rel_std", "lr", "tb"]].agg(["mean", "std"]).round(3)
    byim.to_csv(OUT / "kth_by_im.csv")
    print("== KTH: frame-level cues by `im` (relative to the 12 frames of the same sample & scale) ==")
    print(byim.to_string(), "\n")
    # similarity of low-frequency illumination fields between the 12 frames of one (sample, scale)
    M = np.zeros((12, 12)); n = 0
    for (sid, sc), g in d.groupby(["sid", "scale"]):
        if len(g) != 12:
            continue
        idx = g.sort_values("im").index.values
        M += np.corrcoef(L[idx]); n += 1
    M /= n
    pd.DataFrame(M, index=range(1, 13), columns=range(1, 13)).round(3).to_csv(OUT / "kth_im_similarity.csv")
    Z = linkage(squareform(1 - M, checks=False), "average")
    for kk in (3, 4):
        lab = fcluster(Z, kk, "maxclust")
        print(f"im groups for k={kk} (average-linkage on illumination-field correlation):",
              {c: [i + 1 for i in np.flatnonzero(lab == c)] for c in sorted(set(lab))})
    # second, stronger test: correlation of the high-pass texture. Frames of the same viewpoint are (almost) registered.
    M2 = np.zeros((12, 12)); n2 = 0; nearest = []
    POSE = {1: 0, 2: 0, 3: 0, 10: 0, 4: 1, 5: 1, 6: 1, 11: 1, 7: 2, 8: 2, 9: 2, 12: 2}
    for (sid, sc), g in d.groupby(["sid", "scale"]):
        if len(g) != 12:
            continue
        idx = g.sort_values("im").index.values
        C = np.corrcoef(Hf[idx]); M2 += C; n2 += 1
        np.fill_diagonal(C, -9)
        nearest += [POSE[j + 1] == POSE[C[j].argmax() + 1] for j in range(12)]
    M2 /= n2
    pd.DataFrame(M2, index=range(1, 13), columns=range(1, 13)).round(3).to_csv(OUT / "kth_im_texture_similarity.csv")
    Z2 = linkage(squareform(1 - M2, checks=False), "average")
    print("im groups from high-pass texture correlation (k=3):", {int(c): [int(i + 1) for i in np.flatnonzero(fcluster(Z2, 3, "maxclust") == c)] for c in (1, 2, 3)})
    print(f"nearest frame (by high-pass correlation) lies in the same hypothesised pose group {{1,2,3,10}},{{4,5,6,11}},{{7,8,9,12}}: "
          f"{np.mean(nearest):.3f} of {len(nearest)} frames (chance 3/11 = 0.273)")
    blk = lambda a: M[np.ix_(a, a)][np.triu_indices(len(a), 1)].mean()
    claimed = [list(range(0, 3)), list(range(3, 6)), list(range(6, 9)), list(range(9, 12))]
    within = np.mean([blk(c) for c in claimed])
    allpairs = M[np.triu_indices(12, 1)].mean()
    cross = np.mean([M[np.ix_(a, b)].mean() for i, a in enumerate(claimed) for b in claimed[i + 1:]])
    print(f"mean corr: within {{1-3,4-6,7-9,10-12}} = {within:.3f} | across those groups = {cross:.3f} | all pairs = {allpairs:.3f}\n")
    # scale
    bys = d.groupby("scale").agg(centroid=("centroid", "mean"), centroid_sd=("centroid", "std"), lap=("std", "mean"),
                                 n_non200=("path", lambda s: sum(Image.open(p).size != (200, 200) for p in s)))
    bys["share_non200"] = (bys.n_non200 / d.groupby("scale").size()).round(3)
    bys.round(3).to_csv(OUT / "kth_by_scale.csv")
    print("== KTH by scale ==\n", bys.round(3).to_string())
    print("Spearman(scale, spectral centroid) =", round(spearmanr(d.scale, d.centroid)[0], 3), "\n")
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.4))
    sns.heatmap(M2, ax=axes[0], cmap="viridis", xticklabels=range(1, 13), yticklabels=range(1, 13), square=True, cbar_kws=dict(label="corr"))
    axes[0].set_title("Корреляция высокочастотной текстуры между im")
    axes[1].errorbar(range(1, 13), byim[("rel_mean", "mean")], byim[("rel_mean", "std")], fmt="o-", capsize=3)
    axes[1].set_title("Относительная яркость кадра по im"); axes[1].set_xlabel("im"); axes[1].axhline(1, color="gray", lw=.8)
    axes[2].errorbar(byim.index - .1, byim[("lr", "mean")], byim[("lr", "std")], fmt="o", label="лево–право", capsize=3)
    axes[2].errorbar(byim.index + .1, byim[("tb", "mean")], byim[("tb", "std")], fmt="s", label="верх–низ", capsize=3)
    axes[2].legend(); axes[2].set_title("Градиент яркости (отн.) по im"); axes[2].set_xlabel("im"); axes[2].axhline(0, color="gray", lw=.8)
    axes[3].errorbar(bys.index, bys.centroid, bys.centroid_sd, fmt="o-", capsize=3)
    axes[3].set_title("Центроид спектра vs масштаб"); axes[3].set_xlabel("scale")
    plt.tight_layout(); plt.savefig(FIG / "20_kth_im_scale_structure.png", dpi=130, bbox_inches="tight"); plt.close()
    return d


# ---------------------------------------------------------------- B. condition predictability / variance partition
def eta2(Zs, labels):
    """share of total variance of Zs (n x d) explained by one-way grouping `labels`."""
    labels = pd.factorize(labels)[0]
    tot = ((Zs - Zs.mean(0)) ** 2).sum()
    mu = np.stack([Zs[labels == c].mean(0) for c in range(labels.max() + 1)])
    cnt = np.bincount(labels)
    between = (cnt[:, None] * (mu - Zs.mean(0)) ** 2).sum()
    return between / tot


def part_b():
    m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv"); m = m[~m.exclude].reset_index(drop=True)
    rows, pred_rows = [], []
    cfg = {"Kylberg": ["cls", "src"], "KTH-TIPS2-b": ["cls", "sid", "sample", "scale", "im"], "Leather": ["cls"], "DTD": ["cls"]}
    for ds, factors in cfg.items():
        d = m[m.dataset == ds].copy()
        if ds == "Kylberg":
            d["src"] = d.path.str.extract(r"-([a-d])-p\d+")[0].values
        if ds == "KTH-TIPS2-b":
            kk = eu.kth_meta(DATA / "KTH-TIPS2-b"); kk["path"] = kk.path.map(lambda p: str(Path(p).relative_to(DATA)))
            d = d.merge(kk[["path", "sample_id", "sample", "scale", "im"]], on="path"); d["sid"] = d.cls + "/" + d.sample_id
        for v in ("rgb", "gray_norm"):
            f = ROOT / "artifacts" / "features" / "baselines" / "cnn_probe" / f"emb_{ds}_{v}.npz"
            full = np.load(f, allow_pickle=True); order = {p: i for i, p in enumerate(full["path"])}
            X = full["X"][[order[p] for p in d.path]][:, -2048:]
            Zs = PCA(50, random_state=SEED).fit_transform(StandardScaler().fit_transform(X))
            for fac in factors:
                rows.append(dict(dataset=ds, input=v, factor=fac, eta2=eta2(Zs, d[fac].values), n_levels=d[fac].nunique()))
            # which condition can be recovered from the embedding, across *unseen classes* (leave-class-out)?
            if ds in ("KTH-TIPS2-b", "Kylberg") and v == "rgb":
                for tgt in [f for f in factors if f in ("src", "sample", "scale", "im")]:
                    y = pd.factorize(d[tgt])[0]
                    g = pd.factorize(d.cls)[0]
                    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=500))
                    p = cross_val_predict(clf, Zs, y, groups=g, cv=GroupKFold(min(5, len(set(g)))))
                    pred_rows.append(dict(dataset=ds, condition=tgt, levels=len(set(y)), chance=1 / len(set(y)),
                                          acc_unseen_classes=(p == y).mean(), macro_f1=f1_score(y, p, average="macro")))
    E = pd.DataFrame(rows).round(4)
    E.to_csv(OUT / "variance_partition.csv", index=False)
    P = pd.DataFrame(pred_rows).round(3); P.to_csv(OUT / "condition_predictability.csv", index=False)
    print("== share of ResNet-50 embedding variance (PCA-50) explained by each factor (marginal eta^2) ==")
    print(E.pivot_table(index=["dataset", "factor"], columns="input", values="eta2").round(3).to_string(), "\n")
    print("== predicting a capture condition from the embedding on classes never seen in training (leave-class-out) ==")
    print(P.to_string(index=False), "\n")
    return E, P


# ---------------------------------------------------------------- C. DTD labels
def part_c():
    base = DATA / "dtd" / "dtd"
    ja = {}
    for line in (base / "labels" / "labels_joint_anno.txt").read_text().splitlines():
        parts = line.split()
        ja[parts[0]] = parts[1:]
    df = pd.DataFrame([dict(rel=k, cls=k.split("/")[0], n_attr=len(v), attr_list=v) for k, v in ja.items()])
    print("== DTD joint annotations ==")
    print("images:", len(df), "| with >1 attribute:", f"{(df.n_attr > 1).mean():.1%}", "| attribute-count distribution:", dict(sorted(Counter(df.n_attr).items())))
    multi = df.groupby("cls").n_attr.apply(lambda s: (s > 1).mean()).rename("multi_share")
    co = Counter()
    for a, c in zip(df["attr_list"], df["cls"]):
        for o in a:
            if o != c:
                co[(c, o)] += 1
    top = pd.DataFrame([dict(primary=a, also=b, n=n) for (a, b), n in co.most_common(12)])
    print("most frequent (primary class, extra attribute) pairs:\n", top.to_string(index=False))
    # per-class CNN F1 (ResNet-50 rgb l4, official test) vs ambiguity
    P = pd.read_csv(ROOT / "reports" / "baselines" / "cnn_probe" / "predictions.csv")
    P = P[(P.dataset == "DTD") & (P.variant == "rgb") & (P.layer == "l4") & (P.protocol == "fixed")]
    names = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv").query("dataset == 'DTD'").drop_duplicates("label_id").set_index("label_id").cls
    f1 = pd.Series(f1_score(P.y, P.pred, average=None), index=[names[i] for i in sorted(P.y.unique())], name="f1")
    j = pd.concat([multi, f1], axis=1).dropna()
    rho, pval = spearmanr(j.multi_share, j.f1)
    print(f"Spearman(per-class multi-attribute share, CNN F1) = {rho:.3f} (p={pval:.3f}, 47 classes)")
    sizes = []
    for p in (base / "images").rglob("*.jpg"):
        with Image.open(p) as im:
            sizes.append((im.size[0], im.size[1], p.stat().st_size / 1024))
    s = pd.DataFrame(sizes, columns=["w", "h", "kb"])
    s["min_side"] = s[["w", "h"]].min(1); s["aspect"] = s[["w", "h"]].max(1) / s.min_side
    print(f"sizes: min side {s.min_side.min()}-{s.min_side.max()} (median {s.min_side.median():.0f}), max side up to {s[['w','h']].max(1).max()}, "
          f"aspect median {s.aspect.median():.2f}, >1.5: {(s.aspect > 1.5).mean():.1%}, file size median {s.kb.median():.0f} KB\n")
    out = pd.concat([multi, f1], axis=1).round(3); out.to_csv(OUT / "dtd_ambiguity_vs_f1.csv")
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.scatter(j.multi_share, j.f1, s=22)
    for n_, r in j.iterrows():
        if r.f1 < .35 or r.multi_share > .55:
            ax.annotate(n_, (r.multi_share, r.f1), fontsize=7)
    ax.set_xlabel("доля изображений класса с >1 атрибутом"); ax.set_ylabel("F1 (ResNet-50 probe, official test)")
    ax.set_title(f"DTD: неоднозначность меток vs F1 (rho={rho:.2f})")
    plt.tight_layout(); plt.savefig(FIG / "21_dtd_label_ambiguity.png", dpi=130, bbox_inches="tight"); plt.close()
    return out


# ---------------------------------------------------------------- D. Kylberg patch correlation
def part_d():
    import leakage_check as lc
    ky = eu.kylberg_meta(next(p for p in (DATA / "kylberg", DATA / "archive") if p.exists()))
    T = np.stack(Parallel(n_jobs=-1, batch_size=32)(delayed(lc.thumb)(p) for p in ky.path))
    D = lc.all_pairs_min(T)
    np.fill_diagonal(D, np.inf)
    cls, src = np.asarray(ky.cls, dtype=object), np.asarray(ky.src, dtype=object)
    patch = ky.patch.values
    same_src = (cls[:, None] == cls[None]) & (src[:, None] == src[None])
    same_cls_other_src = (cls[:, None] == cls[None]) & (src[:, None] != src[None])
    other_cls = cls[:, None] != cls[None]
    nn = lambda mask: np.where(mask, D, np.inf).min(1)
    r = pd.DataFrame(dict(same_source_image=nn(same_src), same_class_other_source=nn(same_cls_other_src), other_class=nn(other_cls)))
    q = r.describe(percentiles=[.05, .5]).loc[["5%", "50%"]].round(3)
    print("== Kylberg: distance to the nearest patch (high-pass descriptor, min over rotations/flips) ==\n", q.to_string())
    # adjacent patches (|dp| = 1) vs random pairs of the same source
    adj = []
    for (c, s_), g in ky.groupby(["cls", "src"]):
        idx = g.sort_values("patch").index.values
        adj += [D[a, b] for a, b in zip(idx[:-1], idx[1:])]
    print(f"adjacent patch index within a source: median distance {np.median(adj):.3f} | random same-source pair: median "
          f"{np.median(D[same_src][np.isfinite(D[same_src])]):.3f}\n")
    r.describe().round(3).to_csv(OUT / "kylberg_patch_correlation.csv")
    return q


# ---------------------------------------------------------------- E. how much do naive splits inflate accuracy?
def part_e():
    from sklearn.model_selection import StratifiedKFold
    m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv"); m = m[~m.exclude].reset_index(drop=True)
    z = np.load(ROOT / "artifacts" / "features" / "baselines" / "handcrafted" / "features.npz", allow_pickle=True)
    assert list(z["path"]) == list(m.path)
    rows = []
    for ds in ("Kylberg", "KTH-TIPS2-b", "Leather"):
        d = m[m.dataset == ds]
        y = d.label_id.values
        feats = {"LBP+GLCM LR": np.hstack([z["lbp"], z["glcm_norm"]])[d.index.values]}
        e = np.load(ROOT / "artifacts" / "features" / "baselines" / "cnn_probe" / f"emb_{ds}_rgb.npz", allow_pickle=True)
        order = {p: i for i, p in enumerate(e["path"])}
        feats["ResNet-50 l4 probe"] = e["X"][[order[p] for p in d.path]][:, -2048:]
        for name, X in feats.items():
            mk = (lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000))) if "GLCM" in name else \
                 (lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)))
            naive = np.mean([(mk().fit(X[tr], y[tr]).predict(X[te]) == y[te]).mean()
                             for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)])
            honest = np.mean([(mk().fit(X[(d.fold != k).values], y[(d.fold != k).values]).predict(X[(d.fold == k).values]) == y[(d.fold == k).values]).mean()
                              for k in sorted(d.fold.unique())])
            rows.append(dict(dataset=ds, model=name, naive_random_cv=naive, group_cv=honest, inflation_pp=(naive - honest) * 100))
    R = pd.DataFrame(rows).round(3); R.to_csv(OUT / "split_inflation.csv", index=False)
    print("== accuracy of a naive random image-level CV vs the leakage-safe protocol ==\n", R.to_string(index=False), "\n")
    return R


if __name__ == "__main__":
    which = sys.argv[1:] or ["a", "b", "c", "d", "e"]
    pd.set_option("display.width", 200)
    if "a" in which: part_a()
    if "b" in which: part_b()
    if "c" in which: part_c()
    if "d" in which: part_d()
    if "e" in which: part_e()
