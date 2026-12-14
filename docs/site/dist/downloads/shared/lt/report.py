"""Aggregation of runs/*/metrics.jsonl. Tuning tables use VAL accuracy only; test columns are exposed with split='test' for the final reports."""
import json

import numpy as np
import pandas as pd

from .run_paths import run_log


def load(exp):
    rows = []
    for l in open(run_log(exp)):
        r = json.loads(l); a = r["args"]
        rows.append(dict(tag=r["tag"], dataset=r["dataset"], protocol=r["protocol"], backbone=r["backbone"], head=r["head"], mode=r["mode"], seed=r["seed"],
                         lr_bb=a["lr_bb"], lr_lora=a["lr_lora"], epochs=a["epochs"], photo=a["photo"], scale=tuple(a["scale"]), smooth=a["smooth"], cov_d=a["cov_d"],
                         params_m=r["params_m"], trainable_m=r["trainable_m"], secs=r["secs"],
                         **{k: v for k, v in r.items() if k.startswith(("val_", "test", "rob", "xdomain"))}))
    return pd.DataFrame(rows)


def table(df, by, split="val", metric="acc", datasets=None):
    """mean over protocols per dataset, then mean over datasets; rows = `by` columns."""
    col = f"{split}_{metric}"
    t = df.groupby(by + ["dataset"])[col].mean().unstack("dataset")
    if datasets: t = t[[d for d in datasets if d in t.columns]]
    t["mean"] = t.mean(1)
    return t.sort_values("mean", ascending=False)
