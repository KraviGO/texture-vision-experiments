#!/usr/bin/env python3
"""WiSE-FT on top of T1: weights = a * tuned + (1 - a) * pre-trained (one model, no extra cost), evaluated through the frozen bench (ridge) on the
protocol the tuned model was trained for. Appends to reports/validation/t1.csv (bb = D_W<a>_<tag>_s0).
  python sections/06_open_checks/scripts/fbench_wise.py <tag> <base_bb> <dataset> <protocol> [a ...]"""
import json, sys
from pathlib import Path
import pandas as pd, torch
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import fbench as B  # noqa: E402
from shared.lt.checkpoints import T1, WISE, checkpoint_path  # noqa: E402

tag, base, ds, p = sys.argv[1:5]; alphas = [float(x) for x in sys.argv[5:]] or [0.5]
name = f"T{tag}_s0.pt"
tuned_path = checkpoint_path(T1, name)
tuned = torch.load(tuned_path, map_location="cpu")
WISE.mkdir(parents=True, exist_ok=True)
m0, *_ = B.load_model(base); pre = {k: v.detach().cpu() for k, v in m0.state_dict().items()}; del m0
import re
tuned = {re.sub(r"^(stem|stages)_(\d+)", r"\1.\2", k): v for k, v in tuned.items()}
y = B.labels_for(ds); rows = []
for a in alphas:
    name = f"W{a:g}_{tag}"
    sd = {k: (a * tuned[k].float() + (1 - a) * v.float()).to(v.dtype) if k in tuned and v.is_floating_point() else v for k, v in pre.items()}
    torch.save(sd, WISE / f"{name}_s0.pt"); json.dump(dict(base_bb=base, wise=a, tag=tag), open(WISE / f"{name}.json", "w"))
    bb = f"D_{name}_s0"; B.extract(bb, ds, 224, ("c",)); B.extract(bb, ds, 224, ("c",), enc=True)
    for spec in ("last4:cls+mean", "all:mean+std", "all:mean+std+cov"):
        X, sel, ks = B.load_feats(bb, ds, 224, keys=B.keysel(spec)); acc = B.evaluate(X, y, sel, ds, "ridge")[p]
        rows.append(dict(tag=tag, bb=bb, base=base, ds=ds, protocol=p, spec=spec, acc=acc, wise=a)); print(bb, spec, round(100 * acc, 1), flush=True)
f = ROOT / "reports" / "validation" / "t1.csv"
pd.concat([pd.read_csv(f) if f.exists() else pd.DataFrame(), pd.DataFrame(rows)]).to_csv(f, index=False)
