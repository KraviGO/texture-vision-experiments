#!/usr/bin/env python3
"""S6: complementarity of two frozen backbones - ridge on the concatenation of their (separately z-scored, block-normalised) features vs each alone.
  python sections/04_frozen/scripts/fbench_s6_concat.py A:spec B:spec [res]"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B  # noqa: E402

DS = ["DTD", "FMD", "KTH-TIPS2-b", "Leather", "MINC-2500", "GTOS-Mobile"]


def block(X):
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); return X / np.sqrt(X.shape[1])   # equal total weight per backbone


def main():
    a, b = [s.split(":", 1) for s in sys.argv[1:3]]; res = int(sys.argv[3]) if len(sys.argv) > 3 else 224
    out = {}
    for ds in DS:
        y = B.labels_for(ds)
        Xa, sel, _ = B.load_feats(a[0], ds, res, keys=B.keysel(a[1])); Xb, selb, _ = B.load_feats(b[0], ds, res, keys=B.keysel(b[1]))
        assert (sel == selb).all()
        r = [100 * np.mean(list(B.evaluate(X.astype(np.float32), y, sel, ds, "ridge").values())) for X in (Xa, Xb, np.concatenate([block(Xa), block(Xb)], 1))]
        out[ds] = r; print(f"{ds:12s} A {r[0]:.1f}  B {r[1]:.1f}  A+B {r[2]:.1f}", flush=True)
    m = np.mean(list(out.values()), 0); print(f"{'mean':12s} A {m[0]:.1f}  B {m[1]:.1f}  A+B {m[2]:.1f}")


if __name__ == "__main__":
    main()
