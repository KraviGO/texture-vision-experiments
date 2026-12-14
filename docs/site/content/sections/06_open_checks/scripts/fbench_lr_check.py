#!/usr/bin/env python3
"""Is the logistic-regression probe a fair (well-tuned) baseline, and why does ridge beat it? VAL only, same features (CLS + mean of the last 4 blocks, view c, 224).
The ablation on test (docs/reference/research-log.md section 16) showed that swapping LR for ridge on identical features gives most of the gain over the probe.
Run 1 (logs/fbench/lr_check_run1.log) showed L-BFGS converges and matches scikit-learn, but the lambda grid of the final LR (1e-4..1e-2) is too narrow on Leather.
Variants (lambda chosen on train only):
  lr          as in the final: grid 1e-4..1e-2, random 3-fold CV
  lr_wide     grid 1e-7..1e-1 (half decades), random 3-fold CV, 400 / 1500 L-BFGS iterations
  lr_wide_g   same, but 3-fold CV by GROUPS (physical sample / video sequence / duplicate cluster): frames of one group never in both parts
  ridge       as in the final: closed-form LOO, grid 1e-2..1e2 (relative to the mean squared singular value)
  ridge_wide  LOO, grid 1e-4..1e2
  ridge_g     grid 1e-4..1e2, 3-fold CV by groups
Protocols: the bench ones (2 per dataset; MINC / GTOS = 100-per-class subsets) and FULL MINC split1 / GTOS-Mobile official (train -> val).
Writes reports/validation/lr_check.csv.   python sections/06_open_checks/scripts/fbench_lr_check.py dinov3_sp16 eupe_cnxt"""
import math, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn.functional as F
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B, data as D  # noqa: E402

DEV = B.DEV; INFO = {}
LR_NARROW = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2); LR_WIDE = tuple(float(10.0 ** e) for e in np.arange(-7, -0.9, 0.5))
R_NARROW = (1e-2, 3e-2, 1e-1, 3e-1, 1, 3, 10, 30, 100); R_WIDE = (1e-4, 3e-4, 1e-3, 3e-3) + R_NARROW


def folds_of(n, groups):
    """3 folds over rows; with groups, whole groups go to one fold."""
    g = np.arange(n) if groups is None else np.unique(groups, return_inverse=True)[1]
    perm = np.random.default_rng(0).permutation(g.max() + 1); fold_of_group = np.empty_like(perm); fold_of_group[perm] = np.arange(len(perm)) % 3
    f = fold_of_group[g]; return [torch.from_numpy(np.where(f == i)[0]).to(DEV) for i in range(3)]


def lr(Xtr, ytr, Xte, K, lams, it_cv, it_fin, groups=None):
    Xtr, Xte = B._std(Xtr, Xte); Xtr, Xte = Xtr / math.sqrt(Xtr.shape[1]), Xte / math.sqrt(Xtr.shape[1])
    fo = folds_of(len(ytr), groups); best, bl = -1, lams[0]
    for lam in lams:
        acc = 0
        for i in range(3):
            te = fo[i]; tr = torch.cat([fo[j] for j in range(3) if j != i])
            W, b = B._lr_fit(Xtr[tr], ytr[tr], K, lam, iters=it_cv); acc += ((Xtr[te] @ W + b).argmax(1) == ytr[te]).float().mean().item()
        if acc > best: best, bl = acc, lam
    W, b = B._lr_fit(Xtr, ytr, K, bl, iters=it_fin)
    INFO.update(lam=bl, train_acc=float(((Xtr @ W + b).argmax(1) == ytr).float().mean()))
    return (Xte @ W + b).argmax(1)


def _prep_ridge(Xtr, ytr, Xte, K):
    Xtr, Xte = B._std(Xtr, Xte); mu = Xtr.mean(0, keepdim=True); Y = F.one_hot(ytr, K).float()
    return Xtr - mu, Xte - mu, Y - Y.mean(0, keepdim=True)


def _ridge_solver(X, Y):
    """W(lam) for all lambdas from one eigendecomposition of the Gram matrix (primal; d = 3072 at most here)."""
    G = X.T @ X; e, V = torch.linalg.eigh(G); P = V.T @ (X.T @ Y); scale = e.clamp(min=0).sum() / min(X.shape)
    return lambda lam: V @ (P / (e + lam * scale)[:, None])


def ridge_loo(Xtr, ytr, Xte, K, lams):
    Xtr, Xte, Y = _prep_ridge(Xtr, ytr, Xte, K)
    if len(Xtr) > 20000:   # as in lt/fbench.ridge: lambda on a 20k subset, solve on all of train
        sub = torch.randperm(len(Xtr), generator=torch.Generator().manual_seed(0))[:20000].to(DEV)
        bl = B._ridge_loo(Xtr[sub], ytr[sub], Y[sub] - Y[sub].mean(0, keepdim=True), lams)[0]
    else: bl = B._ridge_loo(Xtr, ytr, Y, lams)[0]
    W = _ridge_solver(Xtr, Y)(bl); INFO.update(lam=bl, train_acc=float(((Xtr @ W).argmax(1) == ytr).float().mean()))
    return (Xte @ W).argmax(1)


def ridge_cv(Xtr, ytr, Xte, K, lams, groups):
    Xtr, Xte, Y = _prep_ridge(Xtr, ytr, Xte, K); fo = folds_of(len(ytr), groups); acc = np.zeros(len(lams))
    for i in range(3):
        te = fo[i]; tr = torch.cat([fo[j] for j in range(3) if j != i]); solve = _ridge_solver(Xtr[tr], Y[tr])
        for k, lam in enumerate(lams): acc[k] += ((Xtr[te] @ solve(lam)).argmax(1) == ytr[te]).float().mean().item()
    bl = lams[int(acc.argmax())]; W = _ridge_solver(Xtr, Y)(bl); INFO.update(lam=bl, train_acc=float(((Xtr @ W).argmax(1) == ytr).float().mean()))
    return (Xte @ W).argmax(1)


V = {"lr": lambda X, y, Xt, K, g: lr(X, y, Xt, K, LR_NARROW, 80, 150),
     "lr_wide": lambda X, y, Xt, K, g: lr(X, y, Xt, K, LR_WIDE, 400, 1500),
     "lr_wide_g": lambda X, y, Xt, K, g: lr(X, y, Xt, K, LR_WIDE, 400, 1500, groups=g),
     "ridge": lambda X, y, Xt, K, g: ridge_loo(X, y, Xt, K, R_NARROW),
     "ridge_wide": lambda X, y, Xt, K, g: ridge_loo(X, y, Xt, K, R_WIDE),
     "ridge_g": lambda X, y, Xt, K, g: ridge_cv(X, y, Xt, K, R_WIDE, g)}


def run(bb, name, X, y, groups, prots, rows):
    yy = torch.from_numpy(y).long().to(DEV); Xg = torch.from_numpy(X).to(DEV); K = int(y.max()) + 1; out = []
    for p, (tr, va) in prots.items():
        g = groups[tr]; grouped = len(np.unique(g)) < len(g)
        trt, vat = torch.as_tensor(tr, device=DEV), torch.as_tensor(va, device=DEV)
        for v, f in V.items():
            if v.endswith("_g") and not grouped: continue    # every image is its own group: identical to the random-CV variant
            INFO.clear(); t0 = time.time(); pred = f(Xg[trt], yy[trt], Xg[vat], K, g)
            rows.append(dict(bb=bb, ds=name, protocol=p, clf=v, acc=float((pred == yy[vat]).float().mean()), sec=time.time() - t0, n_groups=len(np.unique(g)), **INFO))
            out.append(f"{v} {100 * rows[-1]['acc']:.1f} (λ {INFO['lam']:.0e}, tr {100 * INFO['train_acc']:.0f})")
        print(f"{bb} {name} {p}: " + " | ".join(out), flush=True); out = []


def main():
    spec = B.keysel("last4:cls+mean"); f = ROOT / "reports" / "validation" / "lr_check.csv"
    args = sys.argv[1:]; full_only = "--full-only" in args; args = [a for a in args if a != "--full-only"]
    for bb in args or ["dinov3_sp16", "eupe_cnxt"]:
        rows = []
        for ds in ([] if full_only else ["DTD", "FMD", "KTH-TIPS2-b", "Leather", "MINC-2500", "GTOS-Mobile"]):     # bench protocols (MINC / GTOS: 100-per-class subsets)
            X, sel, _ = B.load_feats(bb, ds, 224, ("c",), keys=spec); y = B.labels_for(ds); it, _ = D.load(ds); items = B.source(ds)[1]
            pos = {int(s): i for i, s in enumerate(sel)}; groups = it.group.values[np.asarray(items)[np.asarray(sel)]]
            prots = {p: (np.array([pos[i] for i in tr]), np.array([pos[i] for i in va])) for p, (tr, va) in list(B.protocols(ds).items())[:2]}
            run(bb, ds, X, y, groups, prots, rows)
        for ds, p in [("MINC-2500", "split1"), ("GTOS-Mobile", "official")]:                # full data: train -> val of the final protocol
            X, sel, _ = B.load_feats(bb, f"{ds}@full", 224, ("c",), keys=spec); it, pr = D.load(ds)
            run(bb, f"{ds}@full", X, it.label.values, it.group.values, {p: (np.asarray(pr[p]["train"]), np.asarray(pr[p]["val"]))}, rows)
        pd.concat([pd.read_csv(f) if f.exists() else pd.DataFrame(), pd.DataFrame(rows)]).to_csv(f, index=False)


if __name__ == "__main__":
    main()
