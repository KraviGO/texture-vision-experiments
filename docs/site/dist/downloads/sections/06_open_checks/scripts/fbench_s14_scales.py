#!/usr/bin/env python3
"""S14 (VAL): which scales to concatenate, and can the gain from concatenation be had cheaper?
S13 (docs/reference/research-log.md section 16.9) showed the c&q gain on full MINC-2500 is information, not head capacity: c 79.6, c&q 84.7, c & random features 79.8.
Blocks are (view, res): c = whole image, q = mean over 4 quadrants at 2x zoom, z = central crop at 2x zoom (1 view), o = 3x3 grid at 3x zoom (9 views),
qs = std over the 4 quadrant feature vectors (spatial heterogeneity, needs q0..q3). Every block is z-scored and scaled by 1/sqrt(dim), then ridge.
Cost = forward passes in units of one 224 view (n_views * (res / 224)^2; a ViT's attention adds a little more at higher res).
Phase 'bench': the 6 bench datasets (MINC / GTOS = 100-per-class subsets), ridge with LOO lambda, mean over the bench protocols.
Phase 'full' (--full): MINC-2500 split1 / GTOS-Mobile official on all data, train -> val, lambda on a held-out 10 % of train (as S13).
  python sections/06_open_checks/scripts/fbench_s14_scales.py dinov3_sp16 eupe_cnxt [--combos c,c&q,c&z] [--full]      -> reports/validation/s14_scales.csv"""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B, data as D  # noqa: E402
import fbench_s13_capacity as S13  # noqa: E402

SPEC = "all:cls+mean+std+cov"; DS = ["DTD", "FMD", "KTH-TIPS2-b", "Leather", "MINC-2500", "GTOS-Mobile"]
COMBOS = {"c": [("c", 224)], "c&q": [("c", 224), ("q", 224)], "c&z": [("c", 224), ("z", 224)], "c&c320": [("c", 224), ("c", 320)],
          "c&q160": [("c", 224), ("q", 160)], "c&q&qs": [("c", 224), ("q", 224), ("qs", 224)], "c&q&o": [("c", 224), ("q", 224), ("o", 224)]}
NV = {"q": 4, "o": 9, "qs": 0}


def cost(blocks):
    vs = {(v if v != "qs" else "q", r) for v, r in blocks}   # qs reuses the 4 quadrant passes of q
    return sum({"q": 4, "o": 9}.get(v, 1) * (r / 224) ** 2 for v, r in vs)


def block(bb, ds, view, res):
    ks = B.keysel(SPEC)
    if view == "qs":
        # Online variance avoids holding four full GTOS feature matrices and
        # their stack in RAM at once.
        mean = m2 = None
        for i in range(4):
            q = B.load_feats(bb, ds, res, (f"q{i}",), keys=ks)[0].astype(np.float32, copy=False)
            if mean is None:
                mean = q.copy(); m2 = np.zeros_like(q)
            else:
                delta = q - mean; mean += delta / (i + 1); m2 += delta * (q - mean)
            del q
        X = np.sqrt(m2 / 4); del mean, m2
    else: X = B.load_feats(bb, ds, res, (view,), keys=ks)[0].astype(np.float32, copy=False)
    return S13.block(X)


def build(bb, ds, blocks):
    for v, r in blocks:
        for vv in ([f"q{i}" for i in range(4)] if v == "qs" else [v]):
            if not all((B.FEATS / bb / f"{ds}_{r}_{vv}{s}.npz").exists() for s in ("", "_enc")): B.extract(bb, ds, r, (vv,), enc="both")   # loads the model: GPU
    Xs = [block(bb, ds, v, r) for v, r in blocks]
    if len(Xs) == 1: return Xs[0]
    out = np.empty((len(Xs[0]), sum(x.shape[1] for x in Xs)), np.float32); c = 0
    for i in range(len(Xs)): w = Xs[i].shape[1]; out[:, c:c + w] = Xs[i]; Xs[i] = None; c += w
    return out


def main():
    args = sys.argv[1:]; combos = list(COMBOS); full = "--full" in args; args = [a for a in args if a != "--full"]
    if "--combos" in args: i = args.index("--combos"); combos = args[i + 1].split(","); args = args[:i] + args[i + 2:]
    if "--cpu" in args: args.remove("--cpu"); B.DEV = S13.DEV = "cpu"   # only for combos whose features are already cached
    elif full:
        # Keep feature extraction on the GPU, but solve the large full-data
        # eigensystems on the CPU to stay within the 12 GB GPU memory budget.
        S13.DEV = "cpu"; torch.set_num_threads(12)
    f = ROOT / "reports" / "validation" / "s14_scales.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=["phase", "bb", "ds", "combo"])
    done = set(map(tuple, old[["phase", "bb", "ds", "combo"]].values))
    for bb in args or ["dinov3_sp16", "eupe_cnxt"]:
        for ds in (["MINC-2500", "GTOS-Mobile"] if full else DS):
            for name in combos:
                key = ("full" if full else "bench", bb, ds, name)
                if key in done:
                    print(f"exists {' '.join(key)}", flush=True); continue
                t0 = time.time(); bl = COMBOS[name]
                cache_dir = B.FEATS / bb
                existing = set(cache_dir.glob(f"{ds}@full_*.npz")) if full else set()
                try:
                    if full:
                        p = {"MINC-2500": "split1", "GTOS-Mobile": "official"}[ds]; it, pr = D.load(ds); y = it.label.values.astype(int); K = int(y.max()) + 1
                        tr, va = np.asarray(pr[p]["train"]), np.asarray(pr[p]["val"]); fit, hold = S13.hold_split(it.group.values, tr)
                        X = build(bb, f"{ds}@full", bl); h = S13.Ridge(X, y, fit, K).acc(hold, y, S13.LAMS); lam = max(S13.LAMS, key=lambda l: (h[l], l))
                        m = S13.Ridge(X, y, tr, K); acc = m.acc(va, y, [lam])[lam]; del m; row = dict(phase="full", lam=lam)
                    else:
                        X = build(bb, ds, bl); sel = np.load(B.FEATS / bb / f"{ds}_224_c.npz")["sel"]
                        acc = float(np.mean(list(B.evaluate(X, B.labels_for(ds), sel, ds, "ridge").values()))); row = dict(phase="bench")
                    row.update(bb=bb, ds=ds, combo=name, cost=cost(bl), dim=X.shape[1], acc=acc, sec=time.time() - t0); del X
                    pd.concat([pd.read_csv(f) if f.exists() else pd.DataFrame(), pd.DataFrame([row])]).to_csv(f, index=False)
                    done.add(key)
                    print(f"{bb} {row['phase']} {ds:12s} {name:8s} cost {row['cost']:4.1f} d={row['dim']:6d}: {100 * acc:.1f}  ({row['sec']:.0f}s)", flush=True)
                finally:
                    if full:
                        # Full-data views are reproducible from the 448 px image cache and can use
                        # >30 GB together. Retain every pre-existing feature file.
                        for path in set(cache_dir.glob(f"{ds}@full_*.npz")) - existing:
                            path.unlink()
    r = pd.read_csv(f); r = r[r.phase == ("full" if full else "bench")].drop_duplicates(["bb", "ds", "combo"], keep="last")
    t = r.pivot_table(index=["bb", "combo"], columns="ds", values="acc") * 100
    if not full: t["mean6"] = t[[c for c in DS if c in t.columns]].mean(axis=1)
    print(t.round(1).to_string())


if __name__ == "__main__":
    main()
