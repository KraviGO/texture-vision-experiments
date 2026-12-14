#!/usr/bin/env python3
"""Per-class test accuracy of two final pipelines (saved predictions of sections/05_final/scripts/final.py), averaged over protocols -> the classes where the gain comes from.
  python sections/05_final/scripts/final_perclass.py ours_dinov3_sp16 probe_dinov3_sp16   -> reports/final_test/analysis/perclass_<A>_vs_<B>.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
from shared.lt import data as D, final as Fi  # noqa: E402

A, Bp = sys.argv[1:3]; P = ROOT / "reports" / "final_test" / "preds"; rows = []
for ds, prots in Fi.FINAL.items():
    it, _ = D.load(ds); y = it.label.values; names = it.groupby("label").cls.first()
    for p, (_, te) in Fi.final_protocols(ds).items():
        fa, fb = P / f"{A}__{ds}__{p}.npy", P / f"{Bp}__{ds}__{p}.npy"
        if not (fa.exists() and fb.exists()) or p.startswith("std"): continue
        pa, pb, yt = np.load(fa), np.load(fb), y[te]
        for k in np.unique(yt):
            m = yt == k; rows.append(dict(ds=ds, protocol=p, cls=names[k], n=int(m.sum()), acc_a=(pa[m] == k).mean(), acc_b=(pb[m] == k).mean()))
r = pd.DataFrame(rows).groupby(["ds", "cls"]).agg(n=("n", "sum"), acc_a=("acc_a", "mean"), acc_b=("acc_b", "mean")).reset_index()
r["gain_pp"] = (r.acc_a - r.acc_b) * 100; r[["acc_a", "acc_b"]] *= 100
out = ROOT / "reports" / "final_test" / "analysis" / f"perclass_{A}_vs_{Bp}.csv"; r.round(2).to_csv(out, index=False)
for ds, g in r.groupby("ds"):
    g = g.sort_values("gain_pp"); print(f"\n{ds}: mean class gain {g.gain_pp.mean():+.1f}; classes better {int((g.gain_pp > 0.5).sum())} / worse {int((g.gain_pp < -0.5).sum())} of {len(g)}")
    print("  top+: " + ", ".join(f"{c} {v:+.1f} ({b:.0f}->{a:.0f})" for c, v, a, b in g.tail(5)[::-1][["cls", "gain_pp", "acc_a", "acc_b"]].values))
    print("  top-: " + ", ".join(f"{c} {v:+.1f} ({b:.0f}->{a:.0f})" for c, v, a, b in g.head(3)[["cls", "gain_pp", "acc_a", "acc_b"]].values))
print("->", out)
