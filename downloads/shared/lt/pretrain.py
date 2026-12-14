"""Domain pre-training of a light student on an UNLABELED texture pool (H5 + H8).

Loss = w_cov * L_cov + w_sta * L_sta
  L_cov (distillation of texture statistics, H8): at every level the student's 1x1-projected feature map -> iSQRT covariance + mean must equal the
        same statistic of a frozen DINOv2-B teacher (tokens projected by a fixed PCA basis). Statistics are orderless, so grids of different resolution/stride are comparable.
  L_sta (stationarity SSL, H5): two non-overlapping crops (left / right half of the image) of the SAME texture are positives, their covariance signatures go through
        an MLP projector and InfoNCE against all other images of the batch (other datasets / synthetic textures act as negatives).
Pools are group-disjoint from the evaluation datasets: poolA = {DTD, FMD, Leather} (evaluate on B), poolB = {KTH-TIPS2-b, KTH-TIPS, GTOS-Mobile, MINC-2500} (evaluate on A);
Kylberg (sanity dataset) and SYNTH (procedural textures) are in both.
"""
import argparse, math, queue, threading, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import data as D
from . import models as M
from .checkpoints import E4, checkpoint_path

ROOT = Path(__file__).resolve().parents[2]
DEV = "cuda"
POOLS = {"poolA": ["DTD", "FMD", "Leather", "Kylberg", "SYNTH"], "poolB": ["KTH-TIPS2-b", "KTH-TIPS", "GTOS-Mobile", "MINC-2500", "Kylberg", "SYNTH"]}
MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)


def open_source(name):
    return D.images(name)


class PoolLoader:
    def __init__(self, names, bs, seed, cap=30000):
        self.src = [open_source(n) for n in names]; self.names = names
        self.n = [min(len(s), cap) for s in self.src]
        r = np.random.default_rng(seed); self.idx = [r.choice(len(s), n, replace=False) for s, n in zip(self.src, self.n)]
        w = np.sqrt(np.array(self.n, float)); self.p = w / w.sum(); self.bs, self.rng = bs, np.random.default_rng(seed + 1)

    def batch(self):
        k = self.rng.choice(len(self.src), self.bs, p=self.p); out = np.empty((self.bs, 256, 256, 3), np.uint8)
        for j in range(len(self.src)):
            pos = np.flatnonzero(k == j)
            if len(pos):
                ii = np.sort(self.rng.choice(self.idx[j], len(pos), replace=False)); out[pos] = self.src[j][ii]
        return torch.from_numpy(out)

    def __iter__(self):
        q = queue.Queue(maxsize=6)
        def work():
            while True: q.put(self.batch().pin_memory())
        threading.Thread(target=work, daemon=True).start()
        while True: yield q.get().to(DEV, non_blocking=True)


def two_views(x, g):
    """x: uint8 B x 256 x 256 x 3 (cuda) -> two float views B x 3 x 224 x 224 cut from the left / right half of a randomly rotated/flipped image."""
    B = x.shape[0]
    x = x.permute(0, 3, 1, 2).float() / 255
    k = int(torch.randint(0, 4, (1,), generator=g)); x = torch.rot90(x, k, dims=(2, 3))
    if torch.rand(1, generator=g) < 0.5: x = x.flip(3)
    u = lambda *s: torch.rand(*s, generator=g)
    outs = []
    for half in (0, 1):
        c = 0.40 + 0.10 * u(B)                                       # window side as a fraction of 256 (102..128 px, fits into a half)
        cx = (half * 0.5 + 0.25 + (u(B) - 0.5) * (0.5 - c) * 2 * 0.5) * 2 - 1   # centre inside its half, in [-1, 1]
        cy = (u(B) * 2 - 1) * (1 - c)
        th = torch.zeros(B, 2, 3); th[:, 0, 0] = c * (0.5 / 0.5) * 0.5 * 2 * 0.5 * 2; th[:, 1, 1] = c
        th[:, 0, 0] = c; th[:, 0, 2], th[:, 1, 2] = cx, cy
        grid = F.affine_grid(th.to(DEV), (B, 3, 224, 224), align_corners=False)
        outs.append(F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False))
    return [photo(o, g) for o in outs]


def photo(x, g):
    B = x.shape[0]; r = lambda lo, hi: (lo + (hi - lo) * torch.rand(B, 1, 1, 1, generator=g)).to(DEV)
    lum = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = x * r(0.6, 1.4); m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * r(0.6, 1.4) + m
    x = (x - lum) * r(0.3, 1.6) + lum
    x = x.clamp(0, 1) ** r(0.7, 1.4)
    gray = (torch.rand(B, 1, 1, 1, generator=g) < 0.2).to(DEV)
    x = torch.where(gray, (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]).expand_as(x), x)
    return x.clamp(0, 1)


class Student(nn.Module):
    def __init__(self, name, d=48):
        super().__init__()
        self.bb = M.Backbone(name); self.d = d
        self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(c, d, 1, bias=False), nn.BatchNorm2d(d)) for c in self.bb.dims])
        iu = torch.triu_indices(d, d); self.register_buffer("iu0", iu[0], persistent=False); self.register_buffer("iu1", iu[1], persistent=False)
        n = len(self.bb.dims) * d * (d + 1) // 2
        self.projector = nn.Sequential(nn.Linear(n, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 128))

    def forward(self, x):
        maps, _ = self.bb(x)
        S, mu = [], []
        for m, p in zip(maps, self.proj):
            z = p(m).flatten(2).float()
            with torch.autocast("cuda", enabled=False):
                S.append(M.isqrt_cov(z)); mu.append(z.mean(2))
        return S, mu


class Teacher(nn.Module):
    """frozen DINOv2-B; per level a fixed PCA basis (fitted on the pool) maps tokens to d coordinates."""

    def __init__(self, d, n_levels):
        super().__init__()
        self.bb = M.Backbone("dinov2_b14").eval(); self.d, self.nl = d, n_levels
        for p in self.parameters(): p.requires_grad = False
        self.register_buffer("mu", torch.zeros(4, 768)); self.register_buffer("P", torch.zeros(4, 768, d)); self.register_buffer("scale", torch.ones(4))

    @torch.no_grad()
    def tokens(self, x):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            maps, _ = self.bb((x - MEAN) / STD)
        return [m.float() for m in maps]

    @torch.no_grad()
    def fit_pca(self, batches):
        n = 0; s = torch.zeros(4, 768, device=DEV); ss = torch.zeros(4, 768, 768, device=DEV)
        for x in batches:
            for l, t in enumerate(self.tokens(x)):
                t = t.flatten(2).transpose(1, 2).reshape(-1, 768); s[l] += t.sum(0); ss[l] += t.T @ t
            n += x.shape[0] * 256
        for l in range(4):
            mu = s[l] / n; C = ss[l] / n - mu[:, None] * mu[None]
            ev, V = torch.linalg.eigh(C); ev, V = ev.flip(0)[: self.d], V.flip(1)[:, : self.d]
            self.mu[l], self.P[l], self.scale[l] = mu, V, ev.mean().sqrt()

    @torch.no_grad()
    def stats(self, x):
        toks = self.tokens(x)[-self.nl:]; S, mu = [], []
        for l, t in zip(range(4 - self.nl, 4), toks):
            u = torch.einsum("bcn,cd->bdn", (t.flatten(2) - self.mu[l][None, :, None]), self.P[l]) / self.scale[l]
            S.append(M.isqrt_cov(u)); mu.append(u.mean(2))
        return S, mu


def info_nce(a, b, t=0.1):
    a, b = F.normalize(a, dim=1), F.normalize(b, dim=1)
    lg = a @ b.T / t; y = torch.arange(len(a), device=a.device)
    return 0.5 * (F.cross_entropy(lg, y) + F.cross_entropy(lg.T, y))


def sig(S, st):
    return torch.cat([s[:, st.iu0, st.iu1] for s in S], 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=list(POOLS)); ap.add_argument("--student", required=True)
    ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=48)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--d", type=int, default=48)
    ap.add_argument("--w_cov", type=float, default=1.0); ap.add_argument("--w_sta", type=float, default=0.5)
    ap.add_argument("--no_synth", action="store_true"); ap.add_argument("--name", default=None); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    name = a.name or f"{a.pool}__{a.student}__cov{a.w_cov}_sta{a.w_sta}" + ("_nosynth" if a.no_synth else "")
    E4.mkdir(parents=True, exist_ok=True)
    out = E4 / f"{name}.pt"
    torch.manual_seed(a.seed); g = torch.Generator().manual_seed(a.seed)
    names = [n for n in POOLS[a.pool] if not (a.no_synth and n == "SYNTH")]
    loader = PoolLoader(names, a.bs, a.seed); it = iter(loader)
    st = Student(a.student, a.d).to(DEV).to(memory_format=torch.channels_last)
    nl = len(st.bb.dims)
    te = Teacher(a.d, nl).to(DEV) if a.w_cov > 0 else None
    if te is not None:
        pca = E4 / f"pca_{a.pool}_{'nosynth' if a.no_synth else 'synth'}_d{a.d}.pt"
        saved_pca = checkpoint_path(E4, pca.name)
        if saved_pca.exists():
            te.load_state_dict(torch.load(saved_pca), strict=False)
        else:
            te.fit_pca((photo(two_views(next(it), g)[0], g) for _ in range(24))); torch.save({k: v for k, v in te.state_dict().items() if k in ("mu", "P", "scale")}, pca)
    params = list(st.parameters()); opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
    warm = 300; t0 = time.time(); log = []
    for step in range(a.steps):
        f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / (a.steps - warm)))
        for gr in opt.param_groups: gr["lr"] = a.lr * f
        v1, v2 = two_views(next(it), g)
        x = torch.cat([v1, v2])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            S, mu = st(((x - MEAN) / STD).contiguous(memory_format=torch.channels_last))
        loss = torch.zeros((), device=DEV); l_cov = l_sta = torch.zeros((), device=DEV)
        if a.w_cov > 0:
            St, mt = te.stats(x)
            l_cov = sum(F.mse_loss(s, t) + F.mse_loss(m, mm_) for s, t, m, mm_ in zip(S, St, mu, mt)) / nl
            loss = loss + a.w_cov * l_cov
        if a.w_sta > 0:
            z = st.projector(sig(S, st)); l_sta = info_nce(z[:len(v1)], z[len(v1):]); loss = loss + a.w_sta * l_sta
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step % 100 == 0 or step == a.steps - 1:
            print(f"step {step} loss {loss.item():.4f} cov {l_cov.item():.4f} sta {l_sta.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if (step + 1) % 1000 == 0 or step == a.steps - 1:
            torch.save(dict(bb=st.bb.state_dict(), proj=st.proj.state_dict(), args=vars(a), step=step + 1), out)
    print("saved", out)


if __name__ == "__main__":
    main()
