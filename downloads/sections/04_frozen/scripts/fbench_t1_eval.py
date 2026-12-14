#!/usr/bin/env python3
"""T1: evaluate a backbone tuned with labels on ONE protocol (shared/lt/train.py --save_bb) through the frozen bench, on that protocol's val only
(other protocols' val may overlap its train). Compares with the untuned backbone on the same protocol. Appends to reports/validation/t1.csv.
  python sections/04_frozen/scripts/fbench_t1_eval.py <tag> <base_bb> <dataset> <protocol>"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B  # noqa: E402

tag, base, ds, p = sys.argv[1:5]; bb = f"D_T{tag}_s0"
B.extract(bb, ds, 224, ("c",)); B.extract(bb, ds, 224, ("c",), enc=True); y = B.labels_for(ds); rows = []
for name in (bb, base):
    for spec in ("last4:cls+mean", "all:mean+std", "all:mean+std+cov"):
        X, sel, ks = B.load_feats(name, ds, 224, keys=B.keysel(spec))
        if not ks: continue
        acc = B.evaluate(X, y, sel, ds, "ridge")[p]
        rows.append(dict(tag=tag, bb=name, base=base, ds=ds, protocol=p, spec=spec, acc=acc)); print(name, spec, round(100 * acc, 1), flush=True)
f = ROOT / "reports" / "validation" / "t1.csv"
pd.concat([pd.read_csv(f) if f.exists() else pd.DataFrame(), pd.DataFrame(rows)]).to_csv(f, index=False)
