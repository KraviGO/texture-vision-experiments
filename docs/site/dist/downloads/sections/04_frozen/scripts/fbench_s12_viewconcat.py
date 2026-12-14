#!/usr/bin/env python3
"""S12 (VAL): combine the whole-image view c and the 2x-zoom quadrant view q by CONCATENATION (block-normalised, the classifier weighs the scales)
instead of averaging their features (c+q of the final pipeline). Motivation: on test, averaging helps DTD / FMD but hurts MINC-2500 (context lost).
Same feature spec and ridge as the final pipeline. Prints c | q | c+q (avg) | c (+) q (concat) per dataset and the mean.
  python sections/04_frozen/scripts/fbench_s12_viewconcat.py dinov3_sp16 eupe_cnxt [--spec all:cls+mean+std+cov]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B  # noqa: E402

DS = ["DTD", "FMD", "KTH-TIPS2-b", "Leather", "MINC-2500", "GTOS-Mobile"]


def block(X):
    X = (X - X.mean(0)) / (X.std(0) + 1e-6); return (X / np.sqrt(X.shape[1])).astype(np.float32)


def main():
    args = sys.argv[1:]; spec = "all:cls+mean+std+cov"
    if "--spec" in args: i = args.index("--spec"); spec = args[i + 1]; args = args[:i] + args[i + 2:]
    rows = []
    for bb in args or ["dinov3_sp16", "eupe_cnxt"]:
        for ds in DS:
            y = B.labels_for(ds); ks = B.keysel(spec)
            Xc, sel, _ = B.load_feats(bb, ds, 224, ("c",), keys=ks); Xq, selq, _ = B.load_feats(bb, ds, 224, ("q",), keys=ks); assert (sel == selq).all()
            for name, X in [("c", Xc), ("q", Xq), ("c+q avg", 0.5 * (Xc + Xq)), ("c(+)q concat", np.concatenate([block(Xc), block(Xq)], 1))]:
                rows.append(dict(bb=bb, ds=ds, spec=spec, combo=name, acc=100 * np.mean(list(B.evaluate(X.astype(np.float32), y, sel, ds, "ridge").values()))))
            r = pd.DataFrame(rows); r = r[(r.bb == bb) & (r.ds == ds)]
            print(f"{bb} {ds:12s} " + " | ".join(f"{c} {a:.1f}" for c, a in r[["combo", "acc"]].values), flush=True)
    r = pd.DataFrame(rows); t = r.pivot_table(index=["bb", "combo"], columns="ds", values="acc")[DS]; t["mean6"] = t.mean(axis=1)
    print(t.round(1).to_string())
    f = ROOT / "reports" / "validation" / "s12_viewconcat.csv"; r.to_csv(f, index=False); print("->", f)


if __name__ == "__main__":
    main()
