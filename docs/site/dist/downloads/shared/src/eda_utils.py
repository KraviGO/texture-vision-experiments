"""Metadata loaders and image statistics for texture-dataset EDA."""
import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

# ---------- metadata ----------

KYL_RE = re.compile(r"^(?P<cls>[a-z]+\d*)-(?P<src>[a-z])(?:-p(?P<patch>\d+))?(?:-r(?P<rot>\d+))?$", re.I)


def kylberg_meta(root):
    """Parses blanket1-d-p011-r180.png; if names differ (e.g. Kaggle mirror), class = parent folder."""
    rows = []
    for p in sorted(f for ext in ("png", "jpg", "jpeg", "bmp", "tif") for f in Path(root).rglob(f"*.{ext}")):
        m = KYL_RE.match(p.stem)
        if m:
            rows.append(dict(path=str(p), cls=m["cls"], src=m["src"],
                             patch=int(m["patch"]) if m["patch"] else -1,
                             rot=int(m["rot"]) if m["rot"] else 0))
        else:
            rows.append(dict(path=str(p), cls=p.parent.name, src="?", patch=-1, rot=0))
    df = pd.DataFrame(rows)
    if len(df):  # group = one source patch (all rotations of it must stay in one fold)
        df["group"] = df.cls + "-" + df.src + "-p" + df.patch.astype(str)
        df["fold_group"] = df.src  # a-d: "train on 3 source images, test on the 4th"
        if (df.src == "?").all():
            print("WARNING: Kylberg file names don't follow class-src-patch-rot; group = per file, "
                  "so leakage-safe splits are NOT possible with this copy.")
            df["group"] = df.path
        elif (df.rot == 0).all():
            print("NOTE: Kylberg copy has no rotations -> group (class-src-patch) is unique per file; "
                  "patches of one source image are still correlated, use fold_group (a-d) for honest splits.")
    return df


KTH_RE = re.compile(r"scale_(?P<scale>\d+)_im_(?P<im>\d+)", re.I)
POSE_GROUP = {1: 0, 2: 0, 3: 0, 10: 0, 4: 1, 5: 1, 6: 1, 11: 1, 7: 2, 8: 2, 9: 2, 12: 2}


def kth_meta(root):
    """KTH-TIPS2-b: .../<material>/sample_<a-d>/<name>scale_<n>_im_<k>... (Kaggle copy: parts parsed leniently)."""
    rows = []
    files = sorted(f for ext in ("png", "jpg", "jpeg", "bmp") for f in Path(root).rglob(f"*.{ext}"))
    for p in files:
        sm = next((x for x in p.parts if x.lower().startswith("sample")), None)
        sample_id = sm.split("_")[-1] if sm else "?"          # e.g. "54a" (physical sample) or "a"
        sample = sample_id[-1] if sm else "?"                 # a-d: the letter shared by the 11 materials
        material = p.parent.parent.name if sm else p.parent.name
        m = KTH_RE.search(p.stem)
        scale = int(m["scale"]) if m else -1
        im = int(m["im"]) if m else -1
        # HYPOTHESES from the data (sections/01_data/scripts/conditions_eda.py, not from a readme): the 12 frames of a (sample, scale) split into three
        # registered viewpoints {1,2,3,10},{4,5,6,11},{7,8,9,12} (pose_group); illum_idx = (im-1)%3 for im<=9, 3 for im>=10 (weak evidence)
        rows.append(dict(path=str(p), material=material, sample=sample, sample_id=sample_id, scale=scale, im=im,
                         pose_group=POSE_GROUP.get(im, -1), illum_idx=((im - 1) % 3 if im <= 9 else 3) if 1 <= im <= 12 else -1))
    df = pd.DataFrame(rows)
    if len(df):
        df["cls"] = df.material
        df["group"] = df.material + "/" + df["sample_id"]  # one physical sample (108 images)
        df["fold_group"] = df["sample"]                    # a-d: train on 3 samples of every material, test on the 4th
        if (df["sample"] == "?").all():
            print("WARNING: KTH copy has no sample_a..d folders -> no sample-held-out split possible.")
        if (df.scale < 0).all():
            print("WARNING: KTH file names have no scale_N_im_K -> scale/illumination analysis unavailable.")
    return df


def dtd_meta(root):
    root = Path(root)
    img_dir = next(root.rglob("images"), None)
    if img_dir is None:
        return pd.DataFrame()
    rows = [dict(path=str(p), cls=p.parent.name, rel=f"{p.parent.name}/{p.name}")
            for p in sorted(img_dir.rglob("*.jpg"))]
    df = pd.DataFrame(rows)
    lab = img_dir.parent / "labels"
    for k in range(1, 11):  # official 10 splits
        for part in ("train", "val", "test"):
            f = lab / f"{part}{k}.txt"
            if f.exists():
                s = set(f.read_text().split())
                df.loc[df.rel.isin(s), f"split{k}"] = part
    return df


def leather_meta(root):
    """Leather defect classification: <class>/<name> (n).jpg. group = md5 of file (exact duplicates share a group)."""
    rows = [dict(path=str(p), cls=p.parent.name, group=hashlib.md5(p.read_bytes()).hexdigest())
            for p in sorted(Path(root).rglob("*.jpg"))]
    return pd.DataFrame(rows)


def pyafbf_meta(root):
    """PyAFBF synthetic textures: all-images/image-NNNNNN.png + features.csv (row i <-> image-i, checked in the notebook).
    No classes: the labels are continuous (hurst_index, argmin_len, argmin_center, hurst_range)."""
    root = Path(root)
    f = pd.read_csv(root / "features.csv", skipinitialspace=True)
    f.columns = ["hurst_index", "argmin_len", "argmin_center", "hurst_range"]
    f.insert(0, "path", [str(root / "all-images" / f"image-{i:06d}.png") for i in range(len(f))])
    return f


# ---------- image stats ----------

def to_gray(im):
    """PIL image -> float32 grayscale in 0..255. 16-bit PNGs (mode I;16) are scaled, not clipped by convert('L')."""
    if im.mode.startswith("I"):
        return np.asarray(im, dtype=np.float32) / 257.0
    return np.asarray(im.convert("L"), dtype=np.float32)


def image_stats(path, size=None):
    """Grayscale statistics of one image. size: optional (w, h) resize before stats."""
    with Image.open(path) as im:
        w, h = im.size
        mode = im.mode
        g = to_gray(im)
    if size:
        g = cv2.resize(g, size, interpolation=cv2.INTER_AREA)
    p1, p99 = np.percentile(g, [1, 99])
    hist = np.bincount(g.astype(np.uint8).ravel(), minlength=256) / g.size
    ent = -(hist[hist > 0] * np.log2(hist[hist > 0])).sum()
    lap = cv2.Laplacian(g, cv2.CV_32F).var()
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    ang = np.arctan2(gy, gx)
    mag = np.hypot(gx, gy)
    # gradient orientation anisotropy in [0,1]: 0 = isotropic, 1 = single direction
    c, s = (mag * np.cos(2 * ang)).sum(), (mag * np.sin(2 * ang)).sum()
    aniso = float(np.hypot(c, s) / (mag.sum() + 1e-9))
    return dict(width=w, height=h, mode=mode, mean=float(g.mean()), std=float(g.std()),
                p1=float(p1), p99=float(p99), contrast_rng=float(p99 - p1),
                entropy=float(ent), lap_var=float(lap), aniso=aniso)


def compute_stats(df, n_max=None, seed=0, size=None, group_cols=("cls",)):
    """Image stats for (a stratified sample of) df rows."""
    if n_max and len(df) > n_max:
        per = max(1, n_max // max(1, df[list(group_cols)].drop_duplicates().shape[0]))
        # not groupby.apply: pandas>=3 drops the grouping columns from the result
        df = pd.concat([x.sample(min(len(x), per), random_state=seed) for _, x in df.groupby(list(group_cols))])
    out = [image_stats(p, size) for p in df.path]
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(out)], axis=1)


def load_gray(path, size=None):
    with Image.open(path) as im:
        g = to_gray(im)
    if size:
        g = cv2.resize(g, size, interpolation=cv2.INTER_AREA)
    return np.clip(np.rint(g), 0, 255).astype(np.uint8)
