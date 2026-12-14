"""T2: feature distillation of a large frozen teacher into a light student on an UNLABELED texture pool (fixed version of E4; docs/reference/research-log.md section 14/15).

What E4 got wrong (section 9.2): lr 3e-4 on the whole backbone, no anchor, losses without a link to the features we classify with -> features destroyed.
Here: (1) small backbone lr (default 2e-5) with warm-up + cosine; (2) the loss matches the student's token maps at 4 depths to the teacher's
token maps at the same relative depths (cosine + smooth-L1 after a per-layer linear projector, the projector is dropped after training);
(3) an anchor term keeps the student close to its own frozen initial features (L2 on the same layers), weight `w_anchor`;
(4) leave-group-out pools exactly as in E4: poolA = {DTD, FMD, Leather, Kylberg, SYNTH} (evaluate on KTH-TIPS2-b, MINC, GTOS),
poolB = {KTH-TIPS2-b, KTH-TIPS, GTOS-Mobile, MINC-2500, Kylberg, SYNTH} (evaluate on DTD, FMD, Leather). No labels are used anywhere.
Checkpoints: checkpoints/t2_distill/<name>_s<step>.pt (student state_dict) + checkpoints/t2_distill/<name>.json; the frozen bench reads them as 'D_<name>_s<step>'.

  python -m shared.lt.distill --pool poolB --student dinov3_s16 --teacher REF_dinov3_l16 --steps 3000 --name dB_d3s_l16
"""
import argparse, json, math, time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import fbench as B
from . import data as D
from .checkpoints import T2
from .pretrain import POOLS, PoolLoader


class SubsetPool(PoolLoader):
    """Pool given as 'DS[:protocol:part]@weight,...' e.g. 'KTH-TIPS2-b:f0:train@0.5,DTD,FMD,SYNTH': a protocol part restricts a dataset to those images
    (in-domain UNLABELED train images of one protocol); @w fixes that source's share of the batch (the rest is split by sqrt(size))."""
    def __init__(self, spec, bs, seed):
        parts = [t.split("@") for t in spec.split(",")]; names = [p[0].split(":")[0] for p in parts]
        super().__init__(names, bs, seed)
        r = np.random.default_rng(seed); fixed = {}
        for j, p in enumerate(parts):
            f = p[0].split(":")
            if len(f) == 3:
                self.idx[j] = np.asarray(D.load(f[0])[1][f[1]][f[2]]); self.n[j] = len(self.idx[j])
            if len(p) == 2: fixed[j] = float(p[1])
        w = np.sqrt(np.array(self.n, float)); free = [j for j in range(len(w)) if j not in fixed]
        w[free] = w[free] / w[free].sum() * (1 - sum(fixed.values()))
        for j, v in fixed.items(): w[j] = v
        self.p = w / w.sum()

OUT = T2
DEV = "cuda"


def views(x, g, size=224, photo=True):
    """uint8 B x 256 x 256 x 3 -> float B x 3 x size x size in [0,1]: random crop 160-256 px resized to `size`, flip, rot90, mild photometric jitter.
    Student and teacher see the SAME view (feature distillation, not a two-view SSL loss)."""
    Bn = x.shape[0]; x = x.permute(0, 3, 1, 2).float() / 255
    k = int(torch.randint(0, 4, (1,), generator=g)); x = torch.rot90(x, k, dims=(2, 3))
    if torch.rand(1, generator=g) < 0.5: x = x.flip(3)
    c = 0.625 + 0.375 * torch.rand(Bn, generator=g); cx = (torch.rand(Bn, generator=g) * 2 - 1) * (1 - c); cy = (torch.rand(Bn, generator=g) * 2 - 1) * (1 - c)
    th = torch.zeros(Bn, 2, 3); th[:, 0, 0] = c; th[:, 1, 1] = c; th[:, 0, 2] = cx; th[:, 1, 2] = cy
    x = F.grid_sample(x, F.affine_grid(th.to(DEV), (Bn, 3, size, size), align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)
    if photo:
        r = lambda lo, hi: (lo + (hi - lo) * torch.rand(Bn, 1, 1, 1, generator=g)).to(DEV)
        x = x * r(0.8, 1.2); m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * r(0.8, 1.2) + m
    return x.clamp(0, 1)


class Model:
    """timm backbone with its own normalisation and 4 distillation layers (the last 4 layers of the bench's selection = the features we classify)."""
    def __init__(self, bb, train):
        self.m, self.mean, self.std, idx = B.load_model(bb); self.idx = idx[-4:]
        self.m.train(train); self.m.requires_grad_(train)

    def maps(self, x):
        # B.forward is wrapped in torch.no_grad (bench); the student needs gradients -> call the undecorated function
        _, layers = B.forward.__wrapped__(self.m, (x - self.mean) / self.std, self.idx)
        return [mp for mp, _ in layers]


def match(s, t):
    """s: B x Cs x h x w (projected to Ct already), t: B x Ct x H x W -> loss on a common grid (adaptive average pooling to the smaller one)."""
    hs, ht = s.shape[-1], t.shape[-1]
    if hs != ht:
        g = min(hs, ht); s = F.adaptive_avg_pool2d(s, g); t = F.adaptive_avg_pool2d(t, g)
    s = F.layer_norm(s.permute(0, 2, 3, 1), s.shape[1:2]); t = F.layer_norm(t.permute(0, 2, 3, 1), t.shape[1:2])
    return (1 - F.cosine_similarity(s, t, dim=-1)).mean() + F.smooth_l1_loss(s, t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="poolA | poolB | subset spec, see SubsetPool"); ap.add_argument("--student", required=True); ap.add_argument("--teacher", default="REF_dinov3_l16")
    ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--bs", type=int, default=48); ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lr_proj", type=float, default=1e-3); ap.add_argument("--w_anchor", type=float, default=1.0); ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--save_every", type=int, default=1000); ap.add_argument("--name", required=True); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--size", type=int, default=224)
    a = ap.parse_args(); torch.manual_seed(a.seed); OUT.mkdir(parents=True, exist_ok=True)
    stu, tea, anc = Model(a.student, True), Model(a.teacher, False), Model(a.student, False)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        z = torch.zeros(2, 3, a.size, a.size, device=DEV); cs = [m.shape[1] for m in stu.maps(z)]; ct = [m.shape[1] for m in tea.maps(z)]
    proj = nn.ModuleList([nn.Conv2d(c1, c2, 1) for c1, c2 in zip(cs, ct)]).to(DEV)
    opt = torch.optim.AdamW([dict(params=[p for p in stu.m.parameters()], lr=a.lr, weight_decay=a.wd), dict(params=proj.parameters(), lr=a.lr_proj, weight_decay=1e-4)])
    base = [gr["lr"] for gr in opt.param_groups]; warm = max(1, a.steps // 20)
    loader = iter(PoolLoader(POOLS[a.pool], a.bs, a.seed) if a.pool in POOLS else SubsetPool(a.pool, a.bs, a.seed)); g = torch.Generator().manual_seed(a.seed)
    json.dump(dict(vars(a), base_bb=a.student, timm=B.ZOO[a.student]), open(OUT / f"{a.name}.json", "w"))
    t0 = time.time(); log = []
    for step in range(1, a.steps + 1):
        f = step / warm if step <= warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, a.steps - warm)))
        for gr, bl in zip(opt.param_groups, base): gr["lr"] = bl * f
        x = views(next(loader), g, a.size)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            with torch.no_grad():
                tm = tea.maps(x); am = anc.maps(x) if a.w_anchor else None
            sm = stu.maps(x)
            l_kd = sum(match(p(s.float()), t.float()) for p, s, t in zip(proj, sm, tm)) / len(sm)
            l_an = sum(F.mse_loss(F.layer_norm(s.float().permute(0, 2, 3, 1), s.shape[1:2]), F.layer_norm(t.float().permute(0, 2, 3, 1), t.shape[1:2]))
                       for s, t in zip(sm, am)) / len(sm) if a.w_anchor else torch.zeros((), device=DEV)
            loss = l_kd + a.w_anchor * l_an
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(list(stu.m.parameters()) + list(proj.parameters()), 1.0); opt.step()
        if step % 100 == 0:
            log.append(dict(step=step, kd=l_kd.item(), anchor=l_an.item(), secs=time.time() - t0))
            print(f"step {step} kd {l_kd.item():.4f} anchor {l_an.item():.2e} {time.time() - t0:.0f}s", flush=True)
        if step % a.save_every == 0 or step == a.steps:
            torch.save(stu.m.state_dict(), OUT / f"{a.name}_s{step}.pt")
            json.dump(dict(vars(a), base_bb=a.student, timm=B.ZOO[a.student], log=log), open(OUT / f"{a.name}.json", "w"))


if __name__ == "__main__":
    main()
