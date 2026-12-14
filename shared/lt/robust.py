"""Test-time perturbations (R4) and the KTH-TIPS2-b -> KTH-TIPS transfer test (R6). All ops work on float B x 3 x H x W in [0,1] on the GPU."""
import math

import numpy as np
import torch
import torch.nn.functional as F


def _gauss(x, sigma):
    k = int(2 * math.ceil(3 * sigma) + 1); t = torch.arange(k, device=x.device).float() - k // 2
    w = torch.exp(-t ** 2 / (2 * sigma ** 2)); w = w / w.sum()
    x = F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode="reflect"), w.view(1, 1, 1, k).repeat(3, 1, 1, 1), groups=3)
    return F.conv2d(F.pad(x, (0, 0, k // 2, k // 2), mode="reflect"), w.view(1, 1, k, 1).repeat(3, 1, 1, 1), groups=3)


def _affine(x, ang_deg=0.0, zoom=1.0):
    B = x.shape[0]; a = math.radians(ang_deg) if True else 0
    th = torch.tensor([[math.cos(a) / zoom, -math.sin(a) / zoom, 0], [math.sin(a) / zoom, math.cos(a) / zoom, 0]], device=x.device).expand(B, 2, 3)
    return F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)


def _mean(x): return x.mean((1, 2, 3), keepdim=True)


CORRUPTIONS = {
    "bright_dn": lambda x: x * 0.5,
    "bright_up": lambda x: (x * 1.6).clamp(0, 1),
    "contrast_dn": lambda x: (x - _mean(x)) * 0.4 + _mean(x),
    "contrast_up": lambda x: ((x - _mean(x)) * 2.0 + _mean(x)).clamp(0, 1),
    "gamma_dn": lambda x: x.clamp(0, 1) ** 0.5,
    "gamma_up": lambda x: x.clamp(0, 1) ** 2.0,
    "colorshift": lambda x: (x * torch.tensor([1.25, 1.0, 0.75], device=x.device).view(1, 3, 1, 1)).clamp(0, 1),
    "blur": lambda x: _gauss(x, 2.0),
    "noise": lambda x: (x + 0.08 * torch.randn_like(x)).clamp(0, 1),
    "rot30": lambda x: _affine(x, 30.0),
    "zoom1.5": lambda x: _affine(x, 0.0, 1.5),
    "down0.5": lambda x: F.interpolate(F.interpolate(x, scale_factor=0.5, mode="bilinear", antialias=True), size=x.shape[-2:], mode="bilinear"),
}
SEED = 12345


def corrupt(x, name):
    g = torch.get_rng_state(); torch.manual_seed(SEED)
    try:
        return CORRUPTIONS[name](x)
    finally:
        torch.set_rng_state(g)


COMMON = ["aluminium_foil", "brown_bread", "corduroy", "cotton", "cracker", "linen"]


# Corruptions NOT used for training-time degradation (I9): strength outside the train range, so they check generalisation of the degrade aug beyond the tested values.
EXTRA = {
    "blur4": lambda x: _gauss(x, 4.0),
    "noise0.15": lambda x: (x + 0.15 * torch.randn_like(x)).clamp(0, 1),
    "down0.3": lambda x: F.interpolate(F.interpolate(x, scale_factor=0.3, mode="bilinear", antialias=True), size=x.shape[-2:], mode="bilinear"),
    "blur2+noise0.05": lambda x: (_gauss(x, 2.0) + 0.05 * torch.randn_like(x)).clamp(0, 1),
}


def corrupt_extra(x, name):
    g = torch.get_rng_state(); torch.manual_seed(SEED)
    try:
        return EXTRA[name](x)
    finally:
        torch.set_rng_state(g)


def degrade(x, u):
    """Training-time degradation (I9). x: float B x 3 x H x W in [0,1] on the GPU, u: callable(*shape) -> CPU uniform tensor.
    Each op is applied independently to ~half of the batch: blur sigma in [0.5, 3] (4 levels), downscale factor in [0.4, 0.8] (3 levels), noise std in [0.02, 0.12]."""
    B = x.shape[0]

    def sub(x, mask, fn):
        idx = mask.nonzero().flatten().to(x.device)
        if len(idx): x = x.index_copy(0, idx, fn(x[idx]))
        return x
    lv = (u(B) * 4).long(); on = u(B) < 0.5
    for i, s in enumerate((0.7, 1.2, 2.0, 3.0)): x = sub(x, on & (lv == i), lambda z, s=s: _gauss(z, s))
    lv = (u(B) * 3).long(); on = u(B) < 0.5
    for i, f in enumerate((0.4, 0.55, 0.8)):
        x = sub(x, on & (lv == i), lambda z, f=f: F.interpolate(F.interpolate(z, scale_factor=f, mode="bilinear", antialias=True), size=z.shape[-2:], mode="bilinear"))
    sd = ((0.02 + 0.10 * u(B, 1, 1, 1)) * (u(B, 1, 1, 1) < 0.5)).to(x.device)
    return (x + sd * torch.randn_like(x)).clamp(0, 1)
