#!/usr/bin/env python3
"""Ridge val accuracy of several backbones on ONE protocol (for models adapted with that protocol's train images, e.g. in-domain distillation).
  python sections/04_frozen/scripts/fbench_proto_eval.py <dataset> <protocol> <bb> [<bb> ...]   -> reports/validation/proto.csv"""
import sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B  # noqa: E402

ds, p, bbs = sys.argv[1], sys.argv[2], sys.argv[3:]; y = B.labels_for(ds); rows = []
for bb in bbs:
    for spec in ("last4:cls+mean", "all:mean+std", "all:cls+mean+std"):
        X, sel, ks = B.load_feats(bb, ds, 224, keys=B.keysel(spec)); acc = B.evaluate(X, y, sel, ds, "ridge")[p]
        rows.append(dict(bb=bb, ds=ds, protocol=p, spec=spec, acc=acc)); print(bb, ds, p, spec, round(100 * acc, 1), flush=True)
f = ROOT / "reports" / "validation" / "proto.csv"
pd.concat([pd.read_csv(f) if f.exists() else pd.DataFrame(), pd.DataFrame(rows)]).to_csv(f, index=False)
