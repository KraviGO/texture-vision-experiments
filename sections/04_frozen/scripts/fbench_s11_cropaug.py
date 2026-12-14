#!/usr/bin/env python3
"""S11: crop-level training for the closed-form classifier. Texture is stationary, so every view of a training image (whole image, its flip,
its 4 quadrants at 2x zoom) is used as a separate training sample (6x more rows for ridge); at test the decision scores of the same views are averaged.
Compared with (a) whole image only and (b) feature averaging over views (c+q, S5). Ridge, lambda by LOO on the augmented train (rows of one image are not
independent -> LOO is optimistic; it only picks lambda, accuracy is measured on val).
  python sections/04_frozen/scripts/fbench_s11_cropaug.py <bb> <spec> [ds ...]"""
import sys
from pathlib import Path
import numpy as np, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B  # noqa: E402

VIEWS = ["c", "f", "q0", "q1", "q2", "q3"]


def ridge_fit(X, y, K, lams=(1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100), n_sel=20000):
    mu, sd = X.mean(0, keepdim=True), X.std(0, keepdim=True) + 1e-6; Z = (X - mu) / sd; m2 = Z.mean(0, keepdim=True); Z = Z - m2
    Y = F.one_hot(y, K).float(); Y = Y - Y.mean(0, keepdim=True)
    sub = torch.randperm(len(Z), generator=torch.Generator().manual_seed(0))[:n_sel].to(Z.device) if len(Z) > n_sel else torch.arange(len(Z), device=Z.device)
    bl = B._ridge_loo(Z[sub], y[sub], Y[sub] - Y[sub].mean(0, keepdim=True), lams)[0]
    G = Z.T @ Z; d = G.shape[0]; W = torch.linalg.solve(G + bl * torch.trace(G) / d * torch.eye(d, device=Z.device), Z.T @ Y)
    return lambda Xt: ((Xt - mu) / sd - m2) @ W


def main():
    bb, spec, dss = sys.argv[1], sys.argv[2], sys.argv[3:] or ["DTD", "FMD", "KTH-TIPS2-b", "Leather"]
    for ds in dss:
        B.extract(bb, ds, 224, VIEWS); y = torch.from_numpy(B.labels_for(ds)).long().to(B.DEV); K = int(y.max()) + 1
        Xv = {v: torch.from_numpy(B.load_feats(bb, ds, 224, (v,), keys=B.keysel(spec))[0]).to(B.DEV) for v in VIEWS}
        Xavg = 0.5 * Xv["c"] + 0.5 * torch.stack([Xv[v] for v in ["q0", "q1", "q2", "q3"]]).mean(0)   # = c+q feature average of S5
        res = {"c": [], "c+q avg": [], "crop-train": []}
        for p, (tr, va) in B.protocols(ds).items():
            tr, va = torch.from_numpy(tr).to(B.DEV), torch.from_numpy(va).to(B.DEV)
            for name, Xtr, ytr, tests in [("c", Xv["c"][tr], y[tr], [Xv["c"][va]]), ("c+q avg", Xavg[tr], y[tr], [Xavg[va]]),
                                          ("crop-train", torch.cat([Xv[v][tr] for v in VIEWS]), y[tr].repeat(len(VIEWS)), [Xv[v][va] for v in VIEWS])]:
                f = ridge_fit(Xtr, ytr, K); s = sum(F.softmax(f(t) * 10, 1) for t in tests)
                res[name].append((s.argmax(1) == y[va]).float().mean().item())
        print(f"{bb} {ds}: " + " | ".join(f"{k} {100 * np.mean(v):.1f}" for k, v in res.items()), flush=True)


if __name__ == "__main__":
    main()
