#!/usr/bin/env python3
"""Careful leakage check of splits/baseline_audit/manifest.csv (beyond exact md5): near-duplicates incl. flips/rotations.

1. Descriptor: center square crop -> 48x48 -> minus Gaussian blur (sigma 2: removes illumination, which makes smooth
   low-contrast images such as Leather look alike) -> per-image z-score. Distance = min over the 8 dihedral transforms
   (flip/rot90 copies of one photo are the typical augmentation artefact). NOT shift/crop invariant (known limitation).
2. Calibration of the "same photo" threshold on Leather: perturb real images (jpeg, noise, shift, zoom, gain/offset)
   and see how far the perturbed copy lies from its original; compare with the cross-class null.
3. Cross-fold nearest neighbour for every dataset: share of test images with a near-copy in the training folds.
4. Leather: cluster near-duplicates (connected components) and re-run the baseline with cluster-level folds.
   DTD: drop val/test images that have a near-copy in train and re-score.
Outputs: reports/data_audit/leakage/*.csv
"""
import io, sys, warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from joblib import Parallel, delayed
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))
import eda_utils as eu  # noqa: E402
import texture_features as tf  # noqa: E402

warnings.filterwarnings("ignore")
DATA, OUT = ROOT / "data", ROOT / "reports" / "data_audit" / "leakage"
OUT.mkdir(parents=True, exist_ok=True)
S = 48
TIGHT, LOOSE = 0.15, 0.40   # from calibration: copies (flip/rot, jpeg q85, gain) < 0.15..0.3; unrelated images: 5% quantile 0.6-0.87
SEED = 0


def thumb_from_gray(g):
    h, w = g.shape
    s = min(h, w)
    g = g[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]
    g = cv2.resize(g, (S, S), interpolation=cv2.INTER_AREA)
    g = g - cv2.GaussianBlur(g, (0, 0), 2.0)
    g = (g - g.mean()) / (g.std() + 1e-6)
    return (g / S).ravel().astype(np.float32)           # ||t|| = 1


def thumb(path):
    with Image.open(path) as im:
        return thumb_from_gray(eu.to_gray(im))


def dihedral(T):
    """(n, S*S) -> list of 8 arrays: the 8 flips/rotations of every thumbnail."""
    A = T.reshape(-1, S, S)
    out = []
    for k in range(4):
        r = np.rot90(A, k, axes=(1, 2))
        out += [r.reshape(len(A), -1), r[:, :, ::-1].reshape(len(A), -1)]
    return out


def nn_dihedral(Q, R, chunk=500):
    """For every query: min over 8 dihedral variants of distance to nearest reference. Returns (dist, index)."""
    variants = dihedral(Q)
    Rn = R.astype(np.float32)
    best = np.full(len(Q), np.inf, np.float32)
    idx = np.zeros(len(Q), int)
    for V in variants:
        for i in range(0, len(Q), chunk):
            d2 = 2 - 2 * V[i:i + chunk] @ Rn.T          # unit vectors
            j = d2.argmin(1)
            v = d2[np.arange(len(j)), j]
            upd = v < best[i:i + chunk]
            best[i:i + chunk][upd] = v[upd]; idx[i:i + chunk][upd] = j[upd]
    return np.sqrt(np.maximum(best, 0)), idx


def all_pairs_min(T, chunk=500):
    """Dense min-over-dihedral distance matrix (n x n)."""
    n = len(T)
    D = np.full((n, n), np.inf, np.float32)
    for V in dihedral(T):
        for i in range(0, n, chunk):
            D[i:i + chunk] = np.minimum(D[i:i + chunk], 2 - 2 * V[i:i + chunk] @ T.T)
    return np.sqrt(np.maximum(D, 0))


def load_all(m):
    f = ROOT / "artifacts" / "features" / "baselines" / "leakage" / "desc48.npz"
    if f.exists():
        z = np.load(f, allow_pickle=True)
        if list(z["path"]) == list(m.path):
            return z["T"]
    T = np.stack(Parallel(n_jobs=-1, batch_size=64)(delayed(thumb)(str(DATA / p)) for p in m.path))
    f.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(f, path=np.array(m.path), T=T)
    return T


def calibrate(m, n=150):
    """Distance between an image and perturbed copies of it, per dataset (150 random images each)."""
    rng = np.random.default_rng(SEED)
    rows = []
    for ds, d in m.groupby("dataset"):
        res = {}
        for i in rng.choice(d.index.values, n, replace=False):
            im = Image.open(DATA / m.path[i]); g = eu.to_gray(im); rgb = im.convert("RGB"); t0 = thumb_from_gray(g)
            v = {}
            for q in (60, 85):
                buf = io.BytesIO(); rgb.save(buf, "JPEG", quality=q); buf.seek(0); v[f"jpeg q{q}"] = eu.to_gray(Image.open(buf))
            v["noise s=3"] = g + rng.normal(0, 3, g.shape).astype(np.float32)
            v["gain x1.2 +10"] = np.clip(g * 1.2 + 10, 0, 255)
            v["flip+rot90"] = np.rot90(g[:, ::-1]).copy()
            v["shift 3px (not detected)"] = np.roll(g, 3, axis=1)
            for k, x in v.items():
                res.setdefault(k, []).append(float(nn_dihedral(thumb_from_gray(x)[None], t0[None])[0][0]))
        rows += [dict(dataset=ds, perturbation=k, median=np.median(v), p99=np.quantile(v, .99)) for k, v in res.items()]
    return pd.DataFrame(rows).round(3)


def null_nn(m, T, n=600):
    """Distance to the nearest image with DIFFERENT content (md5): how close unrelated images naturally are."""
    rng = np.random.default_rng(SEED)
    rows = []
    for ds, d in m.groupby("dataset"):
        idx = d.index.values
        sel = rng.choice(idx, min(n, len(idx)), replace=False)
        dd = []
        for i in sel:
            ref = idx[m.md5.values[idx] != m.md5.values[i]]
            dd.append(nn_dihedral(T[i][None], T[ref])[0][0])
        rows.append(dict(dataset=ds, p1=np.quantile(dd, .01), p5=np.quantile(dd, .05), median=np.median(dd)))
    return pd.DataFrame(rows).round(3)


def feats_main(m):
    z = np.load(ROOT / "artifacts" / "features" / "baselines" / "handcrafted" / "features.npz", allow_pickle=True)
    assert list(z["path"]) == list(m.path)
    return z


def score_leather(m, T, cluster, label):
    """Baseline with cluster-level stratified group folds (feature sets: bright, lbp, lbp+glcm_norm)."""
    z = feats_main(m)
    d = m[m.dataset == "Leather"]
    idx = d.index.values
    y = d.label_id.values
    rows = []
    folds = np.full(len(d), -1)
    skf = StratifiedGroupKFold(5, shuffle=True, random_state=SEED)
    for k, (_, te) in enumerate(skf.split(np.zeros(len(d)), y, cluster)):
        folds[te] = k
    sets = {"bright": ["bright"], "lbp": ["lbp"], "lbp+glcm_norm": ["lbp", "glcm_norm"]}
    mk = {"LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
          "RF": lambda: RandomForestClassifier(300, n_jobs=-1, random_state=SEED)}
    for fs, bl in sets.items():
        X = np.hstack([z[b] for b in bl])[idx]
        for mn, f in mk.items():
            acc = [(f().fit(X[folds != k], y[folds != k]).predict(X[folds == k]) == y[folds == k]).mean() for k in range(5)]
            rows.append(dict(grouping=label, features=fs, model=mn, acc=np.mean(acc), sd=np.std(acc, ddof=1), n_groups=len(set(cluster))))
    return rows


if __name__ == "__main__":
    m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv")
    m = m[~m.exclude].reset_index(drop=True)
    T = load_all(m)
    print("thumbnails", T.shape, flush=True)

    # ---- 2. calibration ----
    cal = calibrate(m)
    print("\n== calibration: distance(perturbed copy, original); median / 99% ==")
    print(cal.pivot(index="perturbation", columns="dataset", values="median").to_string())
    print(cal.pivot(index="perturbation", columns="dataset", values="p99").to_string())
    null = null_nn(m, T)
    print("\n== null: nearest image with different content ==\n", null.to_string(index=False))
    cal.to_csv(OUT / "calibration.csv", index=False); null.to_csv(OUT / "null_nn.csv", index=False)
    thr_strict, thr_loose = TIGHT, LOOSE

    # ---- 3. cross-fold NN per dataset ----
    rows = []
    near = {}
    for ds, d in m.groupby("dataset"):
        code = d.fold.values if ds != "DTD" else d.split.map({"train": 0, "val": 1, "test": 2}).values
        Td = T[d.index.values]; y = d.label_id.values
        dist = np.zeros(len(d)); nn_y = np.zeros(len(d), int)
        for k in np.unique(code):
            te, tr = code == k, code != k
            dd, j = nn_dihedral(Td[te], Td[tr])
            dist[te] = dd; nn_y[te] = y[tr][j]
        near[ds] = (d.index.values, dist)
        rows.append(dict(dataset=ds, n=len(d), median=np.median(dist), p5=np.quantile(dist, .05),
                         share_strict=(dist < thr_strict).mean(), share_loose=(dist < thr_loose).mean(),
                         nn_class_agree=(nn_y == y).mean(), nn_agree_if_strict=(nn_y == y)[dist < thr_strict].mean() if (dist < thr_strict).any() else np.nan))
    nn = pd.DataFrame(rows).set_index("dataset").round(3)
    print("\n== cross-fold nearest-neighbour (min over dihedral) ==\n", nn.to_string())
    nn.to_csv(OUT / "cross_fold_nn.csv")

    lm = m[m.dataset == "Leather"]
    TL = T[lm.index.values]
    # ---- 4a. Leather: cluster near-duplicates -> re-run baseline with cluster-level folds ----
    D = all_pairs_min(TL)
    results = []
    for label, thr in (("md5 (original)", None), (f"cluster tau={TIGHT}", thr_strict), (f"cluster tau={LOOSE}", thr_loose)):
        if thr is None:
            g = pd.factorize(lm.md5.values)[0]
        else:
            r, c = np.where(D < thr)
            _, g = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=D.shape), directed=False)
        sizes = pd.Series(g).value_counts()
        print(f"\n[{label}] groups: {len(sizes)} | largest {sizes.iloc[0]} | images in groups>1: {int(sizes[sizes > 1].sum())}", flush=True)
        results += score_leather(m, T, g, label)
    res = pd.DataFrame(results).round(3)
    res.to_csv(OUT / "leather_regrouped.csv", index=False)
    print("\n== Leather, accuracy by grouping (5-fold, cluster-level folds) ==")
    print(res.pivot_table(index=["features", "model"], columns="grouping", values="acc").round(3).to_string())
    # near-duplicate clusters at TIGHT threshold (consumed by sections/01_data/scripts/build_manifest.py)
    r, c = np.where(D < TIGHT)
    _, gl = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=D.shape), directed=False)
    nd = [pd.DataFrame(dict(dataset="Leather", path=lm.path.values, cluster=[f"L{g}" for g in gl], near_copy_in_train=False))]
    # ---- 4b. DTD: re-score after dropping val/test items with a near-copy in train ----
    idxs, dist = near["DTD"]
    d = m.loc[idxs]
    z = feats_main(m)
    X = np.hstack([z["lbp"], z["glcm_norm"]])[idxs]
    y = d.label_id.values
    tr = (d.split == "train").values
    out = []
    for mn, f in {"LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
                  "RF": lambda: RandomForestClassifier(300, n_jobs=-1, random_state=SEED)}.items():
        clf = f().fit(X[tr], y[tr])
        for part in ("val", "test"):
            s = (d.split == part).values
            keep = s & (dist >= thr_strict)
            out.append(dict(model=mn, part=part, n_all=int(s.sum()), n_clean=int(keep.sum()),
                            acc_all=(clf.predict(X[s]) == y[s]).mean(), acc_clean=(clf.predict(X[keep]) == y[keep]).mean()))
    dd_ = d.assign(near_copy_in_train=(d.split != "train").values & (dist < TIGHT))
    nd.append(pd.DataFrame(dict(dataset="DTD", path=dd_.path.values, cluster=dd_.path.values, near_copy_in_train=dd_.near_copy_in_train.values)))
    pd.concat(nd).to_csv(ROOT / "splits" / "baseline_audit" / "near_dup.csv", index=False)
    dtd = pd.DataFrame(out).round(3); dtd.to_csv(OUT / "dtd_cleaned.csv", index=False)
    print("\n== DTD: official split, before/after dropping val/test images with a near-copy in train (tight) ==\n", dtd.to_string(index=False))
