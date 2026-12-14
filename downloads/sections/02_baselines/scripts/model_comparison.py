#!/usr/bin/env python3
"""Comparison of all baselines with 95% group-bootstrap confidence intervals and paired differences.

Families: LBP+GLCM (LR/RF), Frozen probe (6 backbones x final/multi x rgb/gray_norm/... + LR), Fine-tuned (3 CNNs x rgb/gray_norm).
Headline protocol per dataset: cv (pooled leave-one-fold-out) for Kylberg/KTH/Leather, official test for DTD.
Bootstrap: B = 2000 resamples of whole leakage groups (same resamples for every method of a dataset -> paired differences).
Outputs: reports/baselines/comparison/{all_methods,paired_differences,model_cards}.csv, reports/baselines/figures/30_model_comparison.png
"""
import json, sys, warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "shared" / "src"))
OUT, FIG = ROOT / "reports" / "baselines" / "comparison", ROOT / "reports" / "baselines" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
warnings.filterwarnings("ignore")
B, SEED, ALPHA = 2000, 0, 0.05
HEAD = {"Kylberg": "cv", "KTH-TIPS2-b": "cv", "DTD": "fixed", "Leather": "cv"}
ORDER = list(HEAD)
COLS = ["dataset", "family", "method", "layer", "model", "protocol", "path", "y", "pred"]


def load():
    P = []
    h = pd.read_csv(ROOT / "reports" / "baselines" / "handcrafted" / "predictions.csv")
    P.append(h.assign(family="LBP+GLCM", method=h.features, layer="")[COLS])
    f = pd.read_csv(ROOT / "reports" / "baselines" / "frozen_probe" / "predictions.csv")
    P.append(f.assign(family="Frozen probe", method=f.backbone + " | " + f.variant, model="LR")[COLS])
    ft = OUT.parent / "finetune" / "predictions.csv"
    if ft.exists():
        t = pd.read_csv(ft)
        P.append(t.assign(family="Fine-tuned", method=t.model + " | " + t.variant, layer="", model="FT")[COLS])
    return pd.concat(P, ignore_index=True)


def conf_metrics(C):
    tp = np.diagonal(C, axis1=-2, axis2=-1)
    row, col = C.sum(-1), C.sum(-2)
    den = row + col
    f1 = np.where(den > 0, 2 * tp / np.maximum(den, 1), np.nan)
    return tp.sum(-1) / np.maximum(row.sum(-1), 1), np.nanmean(f1, axis=-1)


def main():
    P = load()
    grp = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv").set_index(["dataset", "path"]).group
    rng = np.random.default_rng(SEED)
    rows, accb, diffs = [], {}, []
    for ds in ORDER:
        d = P[(P.dataset == ds) & (P.protocol == HEAD[ds])]
        keys = d[["family", "method", "layer", "model"]].drop_duplicates().itertuples(index=False, name=None)
        keys = sorted(keys)
        paths = np.sort(d[(d.family == keys[0][0]) & (d.method == keys[0][1]) & (d.layer == keys[0][2]) & (d.model == keys[0][3])].path.unique())
        gid = pd.factorize(pd.Series([grp[(ds, p)] for p in paths]))[0]
        G, n, K = gid.max() + 1, len(paths), int(d.y.max()) + 1
        W = rng.multinomial(G, np.full(G, 1 / G), size=B).astype(np.float32)
        for key in keys:
            q = d[(d.family == key[0]) & (d.method == key[1]) & (d.layer == key[2]) & (d.model == key[3])].set_index("path")
            if len(q) != n:
                print("skip (incomplete)", ds, key, len(q), "of", n)
                continue
            q = q.loc[paths]
            y, pr = q.y.values, q.pred.values
            Cg = np.bincount(gid * K * K + y * K + pr, minlength=G * K * K).reshape(G, K * K).astype(np.float32)
            a0, f0 = conf_metrics(Cg.sum(0).reshape(K, K))
            assert abs(a0 - (y == pr).mean()) < 1e-6 and abs(f0 - f1_score(y, pr, average="macro")) < 1e-6
            ab, fb = conf_metrics((W @ Cg).reshape(B, K, K))
            accb[(ds, key)] = ab
            lo, hi = np.percentile(ab, [2.5, 97.5]); flo, fhi = np.percentile(fb, [2.5, 97.5])
            rows.append(dict(dataset=ds, protocol=HEAD[ds], family=key[0], method=key[1], layer=key[2], model=key[3], n=n, groups=int(G),
                             acc=a0, acc_lo=lo, acc_hi=hi, f1=f0, f1_lo=flo, f1_hi=fhi))
        print("bootstrapped", ds, f"(n={n}, groups={G}, methods={sum(1 for r in rows if r['dataset'] == ds)})", flush=True)
    R = pd.DataFrame(rows)
    R.round(4).to_csv(OUT / "all_methods.csv", index=False)

    def pair(ds, name, a, b):
        if (ds, a) in accb and (ds, b) in accb:
            dd = accb[(ds, a)] - accb[(ds, b)]
            lo, hi = np.percentile(dd, [2.5, 97.5])
            pa = R[(R.dataset == ds) & (R.family == a[0]) & (R.method == a[1]) & (R.layer == a[2]) & (R.model == a[3])].acc.iloc[0]
            pb = R[(R.dataset == ds) & (R.family == b[0]) & (R.method == b[1]) & (R.layer == b[2]) & (R.model == b[3])].acc.iloc[0]
            diffs.append(dict(dataset=ds, comparison=name, diff=pa - pb, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))

    FP = lambda bk, v="rgb", l="multi": ("Frozen probe", f"{bk} | {v}", l, "LR")
    FT = lambda bk, v="rgb": ("Fine-tuned", f"{bk} | {v}", "", "FT")
    HD = ("LBP+GLCM", "lbp+glcm_norm", "", "RF")
    cnns = ["resnet18", "mobilenet_v3_large", "efficientnet_b0"]
    for ds in ORDER:
        for bk in cnns:
            pair(ds, f"fine-tuned - frozen multi, {bk} (rgb)", FT(bk), FP(bk))
            pair(ds, f"fine-tuned rgb - gray_norm, {bk}", FT(bk), FT(bk, "gray_norm"))
        for bk in bb_all():
            pair(ds, f"frozen {bk}: multi - final (rgb)", FP(bk), FP(bk, l="final"))
            pair(ds, f"frozen {bk}: rgb - gray_norm (multi)", FP(bk), FP(bk, "gray_norm"))
            pair(ds, f"frozen {bk} multi - LBP+GLCM_norm RF", FP(bk), HD)
        pair(ds, "dinov2_b14 - resnet50 (frozen multi, rgb)", FP("dinov2_b14"), FP("resnet50"))
        pair(ds, "dinov2_b14 - dinov2_s14 (frozen multi, rgb)", FP("dinov2_b14"), FP("dinov2_s14"))
        pair(ds, "dinov2_s14 - resnet18 (frozen multi, rgb)", FP("dinov2_s14"), FP("resnet18"))
        pair(ds, "efficientnet_b0 - resnet18 (fine-tuned rgb)", FT("efficientnet_b0"), FT("resnet18"))
        pair(ds, "mobilenet_v3_large - resnet18 (fine-tuned rgb)", FT("mobilenet_v3_large"), FT("resnet18"))
    D = pd.DataFrame(diffs)
    D.round(4).to_csv(OUT / "paired_differences.csv", index=False)
    return R, D


def bb_all():
    import backbones as bb
    return bb.ALL


def model_cards():
    import backbones as bb
    sp = pd.read_csv(ROOT / "reports" / "baselines" / "frozen_probe" / "extraction_speed.csv").set_index("backbone") if (ROOT / "reports" / "baselines" / "frozen_probe" / "extraction_speed.csv").exists() else None
    runs = ROOT / "reports" / "baselines" / "finetune" / "runs.jsonl"
    rt = pd.DataFrame(map(json.loads, runs.read_text().splitlines())).groupby("model").seconds.mean() if runs.exists() else pd.Series(dtype=float)
    rows = []
    for b in bb.ALL:
        net = bb.load(b)
        rows.append(dict(backbone=b, params_M=round(bb.n_params(net), 1), extraction_img_per_s=round(sp.img_per_s[b], 1) if sp is not None and b in sp.index else np.nan,
                         finetune_s_per_run=round(rt[b], 0) if b in rt.index else np.nan))
    C = pd.DataFrame(rows); C.to_csv(OUT / "model_cards.csv", index=False)
    return C


def figure(R):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    for ax, ds in zip(axes.ravel(), ORDER):
        d = R[(R.dataset == ds)]
        items = []
        hd = d[(d.family == "LBP+GLCM") & (d.method == "lbp+glcm_norm") & (d.model == "RF")]
        if len(hd): items.append(("LBP+GLCM RF", hd.iloc[0], "#999999"))
        for bk in ["resnet18", "mobilenet_v3_large", "efficientnet_b0", "resnet50", "dinov2_s14", "dinov2_b14"]:
            fp = d[(d.family == "Frozen probe") & (d.method == f"{bk} | rgb") & (d.layer == "multi")]
            if len(fp): items.append((f"{bk} frozen", fp.iloc[0], "#4C78A8"))
            ft = d[(d.family == "Fine-tuned") & (d.method == f"{bk} | rgb")]
            if len(ft): items.append((f"{bk} fine-tuned", ft.iloc[0], "#E45756"))
        for i, (name, r, col) in enumerate(items[::-1]):
            ax.plot([r.acc_lo, r.acc_hi], [i, i], color=col, lw=3.5, solid_capstyle="butt"); ax.plot(r.acc, i, "ko", ms=4)
        ax.set_yticks(range(len(items))); ax.set_yticklabels([n for n, _, _ in items][::-1], fontsize=8)
        lo = min(r.acc_lo for _, r, _ in items)
        ax.set_xlim(max(0, lo - 0.05), 1.005); ax.grid(axis="x", alpha=.4)
        ax.set_title(f"{ds} ({'CV pooled' if HEAD[ds] == 'cv' else 'official test'}, rgb): accuracy и 95% CI")
    plt.tight_layout(); plt.savefig(FIG / "30_model_comparison.png", dpi=130, bbox_inches="tight"); plt.close()


if __name__ == "__main__":
    R, D = main()
    figure(R)
    C = model_cards()
    pd.set_option("display.width", 220, "display.max_rows", 400)
    best = R[R.model.isin(["LR", "RF", "FT"])]
    print("\n== model cards ==\n", C.to_string(index=False))
    for ds in ORDER:
        d = best[best.dataset == ds].sort_values("acc", ascending=False).head(10)
        print(f"\n== {ds} [{HEAD[ds]}] top-10 ==")
        print(d.assign(ci=lambda x: x.apply(lambda r: f"[{r.acc_lo:.3f}, {r.acc_hi:.3f}]", axis=1))[["family", "method", "layer", "model", "acc", "ci", "f1"]].round(3).to_string(index=False))
