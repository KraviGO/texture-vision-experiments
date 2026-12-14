"""Procedural texture generator (GPU, torch) for unlabeled domain pre-training (H5/H8): returns uint8 N x S x S x 3.
Families: anisotropic 1/f^beta noise with random palettes / sin / threshold nonlinearities, Gabor-stripe mixtures, Voronoi cells,
Gray-Scott-like blobs (thresholded band-passed noise), woven grids. Each image gets random colours, so colour carries no class information."""
import math
from pathlib import Path

import numpy as np
import torch

DEV = "cuda"


def _palette(n, g):
    """random smooth 1-D colormap: (n, 256, 3)."""
    k = torch.rand(n, 4, 3, generator=g, device="cpu")
    t = torch.linspace(0, 1, 256).view(1, 256, 1, 1)
    knots = torch.linspace(0, 1, 4).view(1, 1, 4, 1)
    w = torch.relu(1 - (t - knots).abs() * 3)                    # hat functions
    pal = (w * k.view(n, 1, 4, 3)).sum(2) / w.sum(2).clamp_min(1e-6)
    return pal.to(DEV)


def _apply_pal(v, pal):   # v: n x S x S in [0,1]
    idx = (v.clamp(0, 1) * 255).long().flatten(1)
    return torch.gather(pal, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).view(*v.shape, 3)


def noise_field(n, S, g, beta=None, aniso=True):
    f = torch.fft.fftfreq(S, device=DEV)
    fy, fx = torch.meshgrid(f, f, indexing="ij")
    ang = torch.rand(n, 1, 1, generator=g) * math.pi; ang = ang.to(DEV)
    el = (1 + 3 * torch.rand(n, 1, 1, generator=g) * float(aniso)).to(DEV)
    u = fx * torch.cos(ang) + fy * torch.sin(ang); v = -fx * torch.sin(ang) + fy * torch.cos(ang)
    r = torch.sqrt((u * el) ** 2 + v ** 2).clamp_min(1.0 / S)
    b = (1.0 + 2.5 * torch.rand(n, 1, 1, generator=g)).to(DEV) if beta is None else beta
    lo = (torch.rand(n, 1, 1, generator=g) * 0.02).to(DEV)
    spec = r ** (-b) * (r > lo)
    w = torch.randn(n, S, S, generator=torch.Generator(device=DEV).manual_seed(int(torch.randint(0, 2**31, (1,), generator=g))), device=DEV)
    x = torch.fft.ifft2(torch.fft.fft2(w) * spec).real
    x = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-6)
    return x


def make(n, S=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(n, S, S, 3, dtype=torch.uint8)
    fam = torch.randint(0, 5, (n,), generator=g)
    for k in range(5):
        ii = (fam == k).nonzero().flatten()
        if not len(ii): continue
        m = len(ii)
        x = noise_field(m, S, g)
        if k == 0:       # smooth fractal field, mapped through a palette
            v = torch.sigmoid(x * (0.8 + 1.5 * torch.rand(m, 1, 1, generator=g).to(DEV)))
        elif k == 1:     # periodic bands warped by noise (wood / fabric like)
            fx = (4 + 40 * torch.rand(m, 1, 1, generator=g)).to(DEV); yy = torch.linspace(0, 1, S, device=DEV).view(1, S, 1).expand(m, S, S)
            xx = torch.linspace(0, 1, S, device=DEV).view(1, 1, S).expand(m, S, S)
            th = (torch.rand(m, 1, 1, generator=g) * math.pi).to(DEV)
            v = 0.5 + 0.5 * torch.sin(2 * math.pi * fx * (xx * torch.cos(th) + yy * torch.sin(th)) + (1 + 3 * torch.rand(m, 1, 1, generator=g).to(DEV)) * x)
        elif k == 2:     # thresholded band-passed noise (cells / blobs / cracks)
            xb = x - noise_field(m, S, g, beta=torch.full((m, 1, 1), 3.0, device=DEV), aniso=False) * 0.0
            thr = (torch.rand(m, 1, 1, generator=g) * 1.6 - 0.8).to(DEV); sh = (3 + 12 * torch.rand(m, 1, 1, generator=g)).to(DEV)
            v = torch.sigmoid((xb - thr) * sh)
        elif k == 3:     # voronoi (processed in small chunks: S*S*npts distances per image)
            npts = int(torch.randint(20, 300, (1,), generator=g))
            pts = torch.rand(m, npts, 2, generator=g).to(DEV); cellv = torch.rand(m, npts, generator=g).to(DEV)
            mix = torch.rand(m, 1, 1, generator=g).to(DEV)
            ys = torch.linspace(0, 1, S, device=DEV); grid = torch.stack(torch.meshgrid(ys, ys, indexing="ij"), -1).view(1, S * S, 1, 2)
            vs = []
            for j in range(0, m, 2):
                d = ((grid - pts[j:j + 2].view(-1, 1, npts, 2)) ** 2).sum(-1)
                d2 = d.topk(2, dim=-1, largest=False).values
                edge = (d2[..., 1].sqrt() - d2[..., 0].sqrt()).view(-1, S, S)
                cell = cellv[j:j + 2].gather(1, d.argmin(-1)).view(-1, S, S)
                vs.append(mix[j:j + 2] * cell + (1 - mix[j:j + 2]) * torch.sigmoid((edge - 0.01) * 80) * (0.5 + 0.1 * x[j:j + 2]))
                del d, d2
            v = torch.cat(vs)
        else:            # woven grid modulated by noise
            fq = (6 + 30 * torch.rand(m, 1, 1, generator=g)).to(DEV); xx = torch.linspace(0, 1, S, device=DEV).view(1, 1, S); yy = xx.view(1, S, 1)
            v = 0.5 + 0.25 * torch.sin(2 * math.pi * fq * xx + x) * torch.sin(2 * math.pi * fq * yy + x.flip(1)) + 0.15 * x
        pal = _palette(m, g)
        gray = (torch.rand(m, 1, 1, 1, generator=g) < 0.25).to(DEV)
        img = _apply_pal(v, pal)
        img = torch.where(gray, v.unsqueeze(-1).expand(-1, -1, -1, 3), img)
        out[ii] = (img.clamp(0, 1) * 255).byte().cpu()
    return out.numpy()


def build(n=24000, S=256, seed=0, path=None):
    path = Path(path) if path is not None else (
        Path(__file__).resolve().parents[2] / "artifacts" / "images" / f"{S}px" / f"SYNTH_{S}.u8"
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(str(path) + ".tmp.npy", mode="w+", dtype=np.uint8, shape=(n, S, S, 3))
    for i in range(0, n, 100):
        mm[i:i + 100] = make(min(100, n - i), S, seed + i)
    mm.flush(); del mm
    Path(str(path) + ".tmp.npy").rename(path)


if __name__ == "__main__":
    import sys
    build(int(sys.argv[1]) if len(sys.argv) > 1 else 24000)
