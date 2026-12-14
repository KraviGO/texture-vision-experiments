#!/usr/bin/env python3
"""Summaries of reports/validation/results.csv (frozen-feature bench, val only).

  python sections/04_frozen/scripts/fbench_summary.py --res 224 --views c                 # S1 table: every backbone, its best single (spec, clf) by the mean over datasets
  python sections/04_frozen/scripts/fbench_summary.py --bb dinov3_s16 --pivot spec        # one backbone: all specs x datasets

For each backbone ONE (spec, classifier) is chosen by the mean over datasets (no per-dataset choice -> no per-dataset tuning on val).
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DS = ["DTD", "FMD", "KTH-TIPS2-b", "Leather", "MINC-2500", "GTOS-Mobile"]


def table(d, by):
    t = d.groupby(by + ["ds"]).acc.mean().unstack("ds") * 100
    t = t[[c for c in DS if c in t.columns]]; t["mean"] = t.mean(axis=1); t["mean4"] = t[[c for c in DS[:4] if c in t.columns]].mean(axis=1)
    return t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--res", type=int, nargs="*"); ap.add_argument("--views", nargs="*"); ap.add_argument("--bb", nargs="*")
    ap.add_argument("--pivot", default=None); ap.add_argument("--clf", nargs="*"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    d = pd.read_csv(ROOT / "reports" / "validation" / "results.csv")
    if a.res: d = d[d.res.isin(a.res)]
    if a.views: d = d[d.views.isin(a.views)]
    if a.bb: d = d[d.bb.isin(a.bb)]
    if a.clf: d = d[d.clf.isin(a.clf)]
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    if a.pivot:
        t = table(d, ["bb", "res", "views", a.pivot] + (["clf"] if a.pivot != "clf" else ["spec"]))
        print(t.round(1).sort_values("mean", ascending=False).to_string()); return
    t = table(d, ["bb", "res", "views", "spec", "clf"]); full = t.dropna(subset=[c for c in DS if c in t.columns])
    best = full.loc[full.groupby(level=["bb", "res", "views"])["mean"].idxmax()].sort_values("mean", ascending=False)
    cost = ROOT / "reports" / "validation" / "fbench_cost.csv"
    if cost.exists():
        c = pd.read_csv(cost).set_index(["bb", "res"])
        best = best.join(c[["params_m", "gflops", "img_s"]], on=["bb", "res"])
    print(best.round(1).to_string())
    if a.out:
        b = best.reset_index().round(1)
        md = "| " + " | ".join(b.columns) + " |\n|" + "---|" * len(b.columns) + "\n" + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in b.values)
        Path(a.out).write_text(md + "\n"); print("written", a.out)


if __name__ == "__main__":
    main()
