"""Shared image pipeline for the deep baselines: uint8 224x224 cache of the manifest images and the input variants."""
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
DATA, CACHE = ROOT / "data", ROOT / "artifacts" / "images" / "224px"
SIZE = 224
IM_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IM_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class _Imgs(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with Image.open(DATA / self.paths[i]) as im:
            a = np.asarray(im.convert("RGB"))
        h, w = a.shape[:2]
        s = min(h, w)
        a = a[(h - s) // 2:(h - s) // 2 + s, (w - s) // 2:(w - s) // 2 + s]          # center square, no aspect distortion
        a = cv2.resize(a, (SIZE, SIZE), interpolation=cv2.INTER_AREA if s > SIZE else cv2.INTER_CUBIC)
        return torch.from_numpy(a)                                                   # uint8 HxWx3


def get_device():
    """cuda (NVIDIA PC) > mps (Apple silicon) > cpu."""
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sync(dev):
    {"cuda": torch.cuda.synchronize, "mps": getattr(getattr(torch, "mps", None), "synchronize", lambda: None)}.get(dev, lambda: None)()


def empty_cache(dev):
    if dev == "cuda":
        torch.cuda.empty_cache()
    elif dev == "mps":
        torch.mps.empty_cache()


def get_images(dataset, paths):
    """uint8 array (n, 224, 224, 3) of the manifest rows of `dataset`, cached in artifacts/images/224px/<dataset>_224.npy (aligned with `paths`)."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f, fp = CACHE / f"{dataset}_224.npy", CACHE / f"{dataset}_224_paths.npy"
    if f.exists() and fp.exists() and list(np.load(fp, allow_pickle=True)) == list(paths):
        return np.load(f, mmap_mode="r")
    dl = torch.utils.data.DataLoader(_Imgs(paths), batch_size=128, num_workers=4, shuffle=False)
    arr = np.concatenate([b.numpy() for b in dl])
    np.save(f, arr); np.save(fp, np.array(list(paths), dtype=object), allow_pickle=True)
    return np.load(f, mmap_mode="r")


def make_variant(x, name):
    """x: float B x 3 x H x W in [0,1] -> network input (see sections/02_baselines/scripts/cnn_baseline.py for the meaning of the variants)."""
    dev = x.device
    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    if name == "rgb":
        return (x - IM_MEAN.to(dev)) / IM_STD.to(dev)
    if name == "gray":
        return (lum.repeat(1, 3, 1, 1) - IM_MEAN.to(dev)) / IM_STD.to(dev)
    if name == "gray_norm":
        z = (lum - lum.mean((2, 3), keepdim=True)) / (lum.std((2, 3), keepdim=True) + 1e-6)
        return z.repeat(1, 3, 1, 1)
    if name == "rgb_gw":
        m = x.mean((2, 3), keepdim=True)
        return ((x * (m.mean(1, keepdim=True) / (m + 1e-6))).clamp(0, 1) - IM_MEAN.to(dev)) / IM_STD.to(dev)
    if name == "rgb_chnorm":
        return (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-6)
    raise ValueError(name)
