#!/usr/bin/env python3
"""S8: robustness of frozen-feature pipelines to the 12 R4 test-time perturbations (shared/lt/robust.py), on VAL only.
The classifier is fitted on clean train features and applied to features of perturbed val images.
  python sections/06_open_checks/scripts/fbench_s8_robust.py --bb dinov3_sp16 eupe_cnxt --specs all:mean+std,all:mean+std+cov [--views c,q]   -> reports/validation/robust.csv
--views c,q averages the features of the whole image and of its 4 quadrants (multi-crop of the final pipeline) for clean and perturbed images alike."""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B, robust as R  # noqa: E402

DS = ["DTD", "FMD", "KTH-TIPS2-b", "Leather"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--bb", nargs="+"); ap.add_argument("--specs", default="all:mean+std"); ap.add_argument("--res", type=int, default=224)
    ap.add_argument("--clf", default="ridge"); ap.add_argument("--enc", action="store_true")
    ap.add_argument("--views", default="c")
    a = ap.parse_args(); f = ROOT / "reports" / "validation" / "robust.csv"; rows = []; views = tuple(a.views.split(","))
    enc = "both" if (a.enc or "cov" in a.specs or "rae" in a.specs) else False
    for bb in a.bb:
        for ds in DS:
            for v in views:
                B.extract(bb, ds, a.res, (v,), enc=enc)
                for c in R.CORRUPTIONS: B.extract(bb, ds, a.res, (v,), corrupt=c, enc=enc)
            y = B.labels_for(ds)
            for spec in a.specs.split(","):
                X, sel, ks = B.load_feats(bb, ds, a.res, views, keys=B.keysel(spec))
                clean = B.evaluate(X, y, sel, ds, a.clf)
                rows.append(dict(bb=bb, ds=ds, spec=spec, views=a.views, corruption="clean", acc=np.mean(list(clean.values()))))
                for c in R.CORRUPTIONS:
                    Xc, _, _ = B.load_feats(bb, ds, a.res, views, keys=B.keysel(spec), corrupt=c)
                    acc = B.evaluate(X, y, sel, ds, a.clf, Xval=Xc)
                    rows.append(dict(bb=bb, ds=ds, spec=spec, views=a.views, corruption=c, acc=np.mean(list(acc.values()))))
                r = pd.DataFrame(rows); r = r[(r.bb == bb) & (r.ds == ds) & (r.spec == spec)]
                print(f"{bb} {ds} {a.views} {spec}: clean {100 * r[r.corruption == 'clean'].acc.iloc[0]:.1f} mca {100 * r[r.corruption != 'clean'].acc.mean():.1f}", flush=True)
        pd.concat([pd.read_csv(f) if f.exists() else pd.DataFrame(), pd.DataFrame(rows)]).to_csv(f, index=False); rows = []


if __name__ == "__main__":
    main()
