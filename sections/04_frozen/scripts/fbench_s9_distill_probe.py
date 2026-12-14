#!/usr/bin/env python3
"""S9: cheap distillation probe on frozen features (docs/reference/research-log.md section 14/15). No backbone is trained.

Question: is the teacher's (large model) advantage already *contained* in the light student's frozen features (only not linearly accessible),
or does the backbone itself have to change?  Test: an MLP maps student features -> teacher features (PCA-512), trained on the images of the
OTHER datasets only (leave-one-dataset-out, no labels); the target dataset is then classified with ridge on [student, MLP(student)].
If [S, MLP(S)] >> S, a distilled head would suffice; if not, distillation has to update the backbone.

  python sections/04_frozen/scripts/fbench_s9_distill_probe.py --student eupe_cnxt --s_spec last4:cls+mean --teacher REF_dinov3_l16 --t_spec all:mean+std --res 224
"""
import argparse, sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B  # noqa: E402

DS = ["DTD", "FMD", "KTH-TIPS2-b", "Leather", "MINC-2500", "GTOS-Mobile"]


def zs(X, mu=None, sd=None):
    mu = X.mean(0, keepdims=True) if mu is None else mu; sd = X.std(0, keepdims=True) + 1e-6 if sd is None else sd
    return (X - mu) / sd, mu, sd


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--student"); ap.add_argument("--s_spec"); ap.add_argument("--teacher"); ap.add_argument("--t_spec")
    ap.add_argument("--res", type=int, default=224); ap.add_argument("--t_res", type=int, default=224); ap.add_argument("--pca", type=int, default=512)
    ap.add_argument("--hidden", type=int, default=2048); ap.add_argument("--epochs", type=int, default=60)
    a = ap.parse_args()
    S = {ds: B.load_feats(a.student, ds, a.res, keys=B.keysel(a.s_spec)) for ds in DS}
    T = {ds: B.load_feats(a.teacher, ds, a.t_res, keys=B.keysel(a.t_spec)) for ds in DS}
    for tgt in DS:
        pool = [d for d in DS if d != tgt]
        Xs = np.concatenate([S[d][0] for d in pool]); Xt = np.concatenate([T[d][0] for d in pool])
        Xs, smu, ssd = zs(Xs); Xt, _, _ = zs(Xt)
        Xt_t = torch.from_numpy(Xt).cuda(); U, Sv, V = torch.pca_lowrank(Xt_t, q=a.pca, center=False); Yt = (Xt_t @ V).float(); ysd = Yt.std(0, keepdim=True); Yt = Yt / ysd
        net = nn.Sequential(nn.Linear(Xs.shape[1], a.hidden), nn.GELU(), nn.Dropout(0.1), nn.Linear(a.hidden, a.pca)).cuda()
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2); Xs_t = torch.from_numpy(Xs).cuda(); n = len(Xs_t)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.epochs * ((n + 255) // 256))
        for ep in range(a.epochs):
            perm = torch.randperm(n, device="cuda")
            for i in range(0, n, 256):
                b = perm[i:i + 256]; loss = F.mse_loss(net(Xs_t[b]), Yt[b]); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        net.eval()
        Xg, sel, _ = S[tgt]; Xg_z = (Xg - smu) / ssd
        with torch.no_grad(): M = net(torch.from_numpy(Xg_z).cuda().float()).cpu().numpy()
        y = B.labels_for(tgt); r = {}
        for name, X in [("S", Xg), ("MLP(S)", M), ("S+MLP(S)", np.concatenate([Xg_z, M], 1)), ("T", T[tgt][0])]:
            r[name] = 100 * np.mean(list(B.evaluate(X.astype(np.float32), y, sel, tgt, "ridge").values()))
        print(f"{tgt:12s} fit-mse {loss.item():.3f} | " + " | ".join(f"{k} {v:.1f}" for k, v in r.items()), flush=True)


if __name__ == "__main__":
    main()
