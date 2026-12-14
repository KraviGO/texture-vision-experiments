#!/usr/bin/env python3
"""S13 (VAL, full data): is the linear ridge head capacity-limited on the large datasets?
On test, concatenating the c and q views (16.8k dims) gave +7.5 pp on full MINC-2500 over averaging them (8.4k dims), while on the
100-per-class val subsets (S12) the same change gave +2.7. Hypothesis: with ~49k training images a linear head on 8.4k dims under-fits, so extra
dimensions help by themselves, not only through multi-scale information.
Per (backbone, dataset, features) and ridge:
  lam_hold  lambda chosen on a held-out 10 % of train (whole groups), then refit on all of train   <- the honest number
  val(lam)  val accuracy over the whole grid (diagnostic curve; shows whether the grid floor binds), train accuracy at lam_hold
Features: c | q | c+q (avg) | c&q (concat) | c&rf (c + 8.4k random ReLU features of c: extra capacity, no new information).
Protocols: MINC-2500 split1 and GTOS-Mobile official, train -> val.   Writes reports/validation/s13_capacity.csv
  python sections/06_open_checks/scripts/fbench_s13_capacity.py dinov3_sp16 eupe_cnxt [--spec all:cls+mean+std+cov] [--feats c,c+q,c&q,c&rf]"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B, data as D  # noqa: E402

DEV = B.DEV; LAMS = tuple(float(10.0 ** e) for e in np.arange(-5, 2.01, 0.5)); CH = 8192


def rows(X, idx):
    for i in range(0, len(idx), CH): yield i, torch.from_numpy(np.ascontiguousarray(X[idx[i:i + CH]])).to(DEV)


def moments(X, idx):
    s1 = torch.zeros(X.shape[1], device=DEV, dtype=torch.float64); s2 = torch.zeros_like(s1)
    for _, Z in rows(X, idx): s1 += Z.double().sum(0); s2 += (Z.double() ** 2).sum(0)
    mu = s1 / len(idx); return mu.float(), ((s2 / len(idx) - mu ** 2).clamp(min=0).sqrt() + 1e-6).float()


class Ridge:
    """One-hot ridge as lt/fbench.ridge (per-feature z-score on train, centred targets, lambda relative to trace(G)/d), solved for all lambdas
    from one eigendecomposition of the Gram matrix accumulated chunk by chunk (X stays on the CPU)."""
    def __init__(self, X, y, idx, K):
        self.X = X; self.mu, self.sd = moments(X, idx); d = X.shape[1]
        Y = F.one_hot(torch.from_numpy(y[idx]).long().to(DEV), K).float(); Y -= Y.mean(0, keepdim=True)
        G = torch.zeros(d, d, device=DEV); XY = torch.zeros(d, K, device=DEV)
        for i, Z in rows(X, idx): Z = (Z - self.mu) / self.sd; G += Z.T @ Z; XY += Z.T @ Y[i:i + len(Z)]
        self.scale = float(torch.trace(G)) / d; e, self.V = torch.linalg.eigh(G); del G
        self.e = e.clamp(min=0); self.P = self.V.T @ XY

    def W(self, lam): return self.V @ (self.P / (self.e + lam * self.scale)[:, None])

    def acc(self, idx, y, lams):
        Ws = {l: self.W(l) for l in lams}; hit = {l: 0 for l in lams}; yt = torch.from_numpy(y).long().to(DEV)
        for i, Z in rows(self.X, idx):
            Z = (Z - self.mu) / self.sd; t = yt[torch.from_numpy(idx[i:i + len(Z)]).to(DEV)]
            for l in lams: hit[l] += int(((Z @ Ws[l]).argmax(1) == t).sum())
        return {l: hit[l] / len(idx) for l in lams}


def block(X):
    X -= X.mean(0); X /= X.std(0) * np.sqrt(X.shape[1]) + 1e-6; return X


def random_relu(Xc, tr, d_out, seed=0):
    """relu(z @ R / sqrt(d)) with z the train-standardised c features and R ~ N(0, 1): random-feature expansion (Rahimi & Recht 2007)."""
    mu, sd = moments(Xc, tr); R = torch.randn(Xc.shape[1], d_out, generator=torch.Generator().manual_seed(seed)).to(DEV) / np.sqrt(Xc.shape[1])
    out = np.empty((len(Xc), d_out), np.float32); all_ = np.arange(len(Xc))
    for i, Z in rows(Xc, all_): out[i:i + len(Z)] = torch.relu(((Z - mu) / sd) @ R).cpu().numpy()
    return out


def features(bb, ds, spec, name, tr):
    ks = B.keysel(spec); L = lambda v: B.load_feats(bb, ds, 224, v, keys=ks)[0].astype(np.float32, copy=False)
    if name in ("c", "q", "c+q"): return L(tuple(name.split("+")))
    if name == "c&q": return np.concatenate([block(L(("c",))), block(L(("q",)))], 1)
    if name == "c&rf": Xc = L(("c",)); rf = random_relu(Xc, tr, Xc.shape[1]); return np.concatenate([block(Xc), block(rf)], 1)
    raise ValueError(name)


def hold_split(groups, tr, frac=0.1, seed=0):
    g = groups[tr]; ug = np.unique(g); pick = set(np.random.default_rng(seed).permutation(ug)[:max(1, int(round(frac * len(ug))))])
    h = np.array([x in pick for x in g]); return tr[~h], tr[h]


def main():
    global DEV
    args = sys.argv[1:]; spec = "all:cls+mean+std+cov"; feats = ["c", "q", "c+q", "c&q", "c&rf"]; dss = ["MINC-2500", "GTOS-Mobile"]
    if "--spec" in args: i = args.index("--spec"); spec = args[i + 1]; args = args[:i] + args[i + 2:]
    if "--feats" in args: i = args.index("--feats"); feats = args[i + 1].split(","); args = args[:i] + args[i + 2:]
    if "--ds" in args: i = args.index("--ds"); dss = args[i + 1].split(","); args = args[:i] + args[i + 2:]
    if "--cpu" in args: args.remove("--cpu"); DEV = "cpu"; torch.set_num_threads(12)   # GPU unavailable (docs/reference/research-log.md section 16.8): same maths on the CPU
    f = ROOT / "reports" / "validation" / "s13_capacity.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["bb", "ds", "spec", "feats"])
    done = set(map(tuple, old[["bb", "ds", "spec", "feats"]].values))
    for bb in args or ["dinov3_sp16", "eupe_cnxt"]:
        for ds, p in [(d, {"MINC-2500": "split1", "GTOS-Mobile": "official"}[d]) for d in dss]:
            it, pr = D.load(ds); y = it.label.values.astype(int); K = int(y.max()) + 1; groups = it.group.values
            tr, va = np.asarray(pr[p]["train"]), np.asarray(pr[p]["val"]); fit, hold = hold_split(groups, tr)
            for name in feats:
                if (bb, ds, spec, name) in done:
                    print(f"exists {bb} {ds} {name}", flush=True); continue
                t0 = time.time(); X = features(bb, f"{ds}@full", spec, name, tr)
                h = Ridge(X, y, fit, K).acc(hold, y, LAMS); lam = max(LAMS, key=lambda l: (h[l], l))
                m = Ridge(X, y, tr, K); v = m.acc(va, y, LAMS); tra = m.acc(tr, y, [lam])[lam]; del m
                best = max(LAMS, key=lambda l: v[l]); row = dict(bb=bb, ds=ds, protocol=p, spec=spec, feats=name, dim=X.shape[1], n_train=len(tr), device=DEV,
                                                             lam_hold=lam, val=v[lam], train_acc=tra, lam_oracle=best, val_oracle=v[best], sec=time.time() - t0,
                                                             **{f"val@{l:.0e}": v[l] for l in LAMS})
                pd.concat([pd.read_csv(f) if f.exists() else pd.DataFrame(), pd.DataFrame([row])]).to_csv(f, index=False); del X
                done.add((bb, ds, spec, name))
                print(f"{bb} {ds} {name:5s} d={row['dim']:5d}: val {100 * v[lam]:.1f} (λ {lam:.0e}, train {100 * tra:.1f}) | oracle {100 * v[best]:.1f} (λ {best:.0e}) | "
                      + " ".join(f"{l:.0e}:{100 * v[l]:.1f}" for l in LAMS) + f"  ({row['sec']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
