"""Handcrafted texture features: multi-scale uniform LBP histograms and GLCM statistics."""
import cv2
import numpy as np
from PIL import Image
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern

import eda_utils as eu

SIZE = 128                                   # every image: center square crop -> SIZE x SIZE
LBP_CFG = ((8, 1), (16, 2), (24, 3))         # (P, R): uniform LBP -> P + 2 bins each
GLCM_LEVELS = 32
GLCM_DIST = (1, 2, 4)
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_PROPS = ("contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM")


def load_square(path, size=SIZE):
    """Gray float32 0..255, center square crop (no aspect distortion), INTER_AREA resize to size x size."""
    with Image.open(path) as im:
        g = eu.to_gray(im)
    h, w = g.shape
    s = min(h, w)
    y0, x0 = (h - s) // 2, (w - s) // 2
    g = g[y0:y0 + s, x0:x0 + s]
    return cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA)


def lbp_hist(g):
    out = []
    gi = np.rint(g * 4).astype(np.int32)  # quarter-gray-level grid: float noise must not create fake LBP bits in flat areas
    for p, r in LBP_CFG:
        code = local_binary_pattern(gi, p, r, method="uniform")
        out.append(np.bincount(code.astype(np.int64).ravel(), minlength=p + 2) / code.size)
    return np.concatenate(out)


def quantize(g, normalize):
    """-> uint8 in [0, GLCM_LEVELS). normalize=True: per-image z-score (clip +-3 sigma) removes brightness/contrast level."""
    if normalize:
        z = np.clip((g - g.mean()) / (g.std() + 1e-6), -3, 3)
        q = (z + 3) / 6 * GLCM_LEVELS
    else:
        q = g / 256 * GLCM_LEVELS
    return np.clip(q, 0, GLCM_LEVELS - 1).astype(np.uint8)


def glcm_feats(q):
    m = graycomatrix(q, GLCM_DIST, GLCM_ANGLES, levels=GLCM_LEVELS, symmetric=True, normed=True)
    # properties averaged over the 4 angles -> roughly rotation-invariant; one value per distance
    return np.concatenate([graycoprops(m, pr).mean(axis=1) for pr in GLCM_PROPS])


def extract(path):
    """dict of feature blocks for one image."""
    g = load_square(path)
    return dict(lbp=lbp_hist(g),
                glcm_raw=glcm_feats(quantize(g, False)),
                glcm_norm=glcm_feats(quantize(g, True)),
                bright=np.array([g.mean(), g.std()], dtype=np.float64))
