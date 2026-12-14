#!/usr/bin/env python3
"""Why do the variants differ? Paired per-image analysis of the E1-E5 runs (VAL predictions only, test stays sealed) -> reports/training/EFFECTS.md.

  python sections/03_training/scripts/analyze_effects.py

For every contrast A vs B (same backbone / dataset / protocol, different one factor) the same validation images are classified by both models, so
  * delta = acc(B) - acc(A) on identical images;  b = images A got wrong and B right, c = the opposite;  exact McNemar p-value (two-sided binomial on b+c);
  * `prot+` = in how many protocols B beats A (sign consistency);
  * the per-class breakdown shows WHERE the gain comes from, and whether it is just "classes that were weak get better" (regression towards the mean:
    correlation of the class gain with the class baseline recall) or related to a texture property of the class (class mean of Laplacian variance, anisotropy, entropy).
Needs numpy, pandas, scipy; runs/<exp>/predictions/*.npz and splits/dataset_protocols/*/items.csv are the inputs (no images, no GPU).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from shared.lt import report as R  # noqa: E402
from shared.lt.run_paths import predictions_dir  # noqa: E402

_cache = {}


def preds(exp, tag):
    key = (exp, tag)
    if key not in _cache:
        path = predictions_dir(exp) / f"{tag}.npz"
        if path.is_file():
            with np.load(path) as data:
                _cache[key] = (data["val_idx"], data["val"])
        else:
            _cache[key] = None
    return _cache[key]


_labels = {}


def labels(ds):
    if ds not in _labels:
        it = pd.read_csv(ROOT / "splits" / "dataset_protocols" / ds / "items.csv"); _labels[ds] = (it.label.values, it.cls.values)
    return _labels[ds]


def contrast(df, experiments, a, b, name, key=("backbone", "dataset", "protocol")):
    """df has a column `name`; compare rows with name == a and name == b that agree on `key` (+ other fixed columns)."""
    A = df[df[name] == a].set_index(list(key)); B = df[df[name] == b].set_index(list(key))
    exp_a, exp_b = experiments
    rows, perclass = [], []
    for k in A.index.intersection(B.index):
        ta, tb = A.loc[k, "tag"], B.loc[k, "tag"]
        pa, pb = preds(exp_a, ta), preds(exp_b, tb)
        if pa is None or pb is None or not np.array_equal(pa[0], pb[0]): continue
        y, cls = labels(k[1]); idx = pa[0]
        ca, cb = pa[1] == y[idx], pb[1] == y[idx]
        rows.append(dict(zip(key, k), n=len(idx), accA=ca.mean(), accB=cb.mean(), b=int((~ca & cb).sum()), c=int((ca & ~cb).sum())))
        perclass.append(pd.DataFrame(dict(backbone=k[0], dataset=k[1], protocol=k[2], cls=cls[idx], ca=ca, cb=cb)))
    return pd.DataFrame(rows), (pd.concat(perclass) if perclass else pd.DataFrame())


def summarize(r):
    g = r.groupby(["backbone", "dataset"]).apply(lambda d: pd.Series(dict(
        n_prot=len(d), n_img=int(d.n.sum()), accA=(d.accA * d.n).sum() / d.n.sum(), accB=(d.accB * d.n).sum() / d.n.sum(),
        b=int(d.b.sum()), c=int(d.c.sum()), prot_plus=int((d.accB > d.accA).sum()),
        p=binomtest(int(d.b.sum()), int(d.b.sum() + d.c.sum()), 0.5).pvalue if d.b.sum() + d.c.sum() else 1.0)), include_groups=False)
    g["delta_pp"] = (g.accB - g.accA) * 100
    return g[["n_prot", "n_img", "accA", "accB", "delta_pp", "b", "c", "prot_plus", "p"]]


INTS = {"n_prot", "n_img", "b", "c", "prot_plus", "n_cls", "classes_better", "classes_worse"}


def md(df, nd=3):
    d = df.reset_index().copy()
    for c in d.columns:
        if d[c].dtype.kind == "f" and c in INTS: d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.0f}")
        elif d[c].dtype.kind == "f": d[c] = d[c].map(lambda x: "" if pd.isna(x) else (f"{x:.1e}" if c == "p" and x < 1e-3 else f"{x:.{nd}f}"))
    d = d.fillna("").astype(str)
    return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] + ["| " + " | ".join(r) + " |" for r in d.values])


def class_covariates():
    s = pd.read_csv(ROOT / "reports" / "data_audit" / "image_stats_all.csv", usecols=["dataset", "cls", "lap_var", "aniso", "entropy", "std"])
    s["log_lap"] = np.log1p(s.lap_var)
    return s.groupby(["dataset", "cls"])[["log_lap", "aniso", "entropy", "std"]].mean()


def perclass_report(pc, cov, title):
    out = []
    for (bb, ds), d in pc.groupby(["backbone", "dataset"]):
        t = d.groupby("cls")[["ca", "cb"]].mean().rename(columns={"ca": "A", "cb": "B"}); t["gain_pp"] = (t.B - t.A) * 100
        if len(t) < 10: continue   # rank correlations over fewer than 10 classes mean nothing
        row = dict(backbone=bb, dataset=ds, n_cls=len(t), mean_gain_pp=t.gain_pp.mean(), classes_better=int((t.gain_pp > 0).sum()), classes_worse=int((t.gain_pp < 0).sum()),
                   rho_gain_vs_baseline=spearmanr(t.A, t.gain_pp)[0])
        if (ds, t.index[0]) in cov.index:
            c = cov.loc[ds].reindex(t.index)
            for col in ("log_lap", "aniso", "entropy"): row[f"rho_{col}"] = spearmanr(c[col], t.gain_pp, nan_policy="omit")[0]
        out.append(row)
    return pd.DataFrame(out).set_index(["backbone", "dataset"]) if out else pd.DataFrame()


def top_classes(pc, ds, bb, k=5):
    d = pc[(pc.dataset == ds) & (pc.backbone == bb)]
    t = d.groupby("cls")[["ca", "cb"]].mean(); t["gain_pp"] = (t.cb - t.ca) * 100
    t = t.sort_values("gain_pp")
    return pd.concat([t.head(k), t.tail(k)]).rename(columns={"ca": "A", "cb": "B"})


def main():
    cov = class_covariates()
    out = ["# Почему варианты различаются: парный анализ по изображениям (val)\n",
           "Сгенерировано `sections/03_training/scripts/analyze_effects.py`. Обе модели в паре классифицируют **одни и те же** val-изображения; `b` — A ошибся, B угадал, `c` — наоборот; "
           "`p` — точный тест Мак-Немара (обычно приблизительный: изображения из разных протоколов частично пересекаются, а single seed не учитывает разброс обучения, "
           "поэтому p<0.05 — необходимое, но не достаточное условие). `prot+` — число протоколов, где B лучше A. Test не используется.\n"]
    e5 = R.load("e5_combo"); e5["aug"] = e5.tag.str.rsplit("__", n=1).str[-1]
    both = []
    # --- cov vs mean (tuned), same aug
    d = e5[e5.aug == "none"]
    r, pc = contrast(d, ("e5_combo", "e5_combo"), "mean", "cov-d24-nln", "head")
    out += ["## C1. cov-d24-nln против mean (дообученные модели, без аугментаций; E5)\n", "A = mean, B = cov-d24-nln.\n", md(summarize(r).round(4)), ""]
    s = perclass_report(pc, cov, "C1"); both.append(("C1", pc))
    out += ["По классам: `rho_gain_vs_baseline` < 0 — прирост достаётся слабым классам (возможна регрессия к среднему); `rho_log_lap/aniso/entropy` — связь прироста со свойством класса.\n", md(s.round(2)), ""]
    # --- photo / scale vs none, per head
    for aug in ("photo", "scale", "both"):
        parts = []
        for h, dh in e5.groupby("head"):
            r, pc = contrast(dh[dh.aug.isin(["none", aug])], ("e5_combo", "e5_combo"), "none", aug, "aug")
            if len(r): r["head"] = h; parts.append(r)
        if parts:
            r = pd.concat(parts)
            g = r.groupby(["backbone", "dataset"]).apply(lambda x: pd.Series(dict(
                n_img=int(x.n.sum()), accA=(x.accA * x.n).sum() / x.n.sum(), accB=(x.accB * x.n).sum() / x.n.sum(), b=int(x.b.sum()), c=int(x.c.sum()),
                p=binomtest(int(x.b.sum()), int(x.b.sum() + x.c.sum()), 0.5).pvalue if x.b.sum() + x.c.sum() else 1.0)), include_groups=False)
            g["delta_pp"] = (g.accB - g.accA) * 100
            out += [f"## C2. Аугментация `{aug}` против `none` (обе головы вместе; E5)\n", md(g[["n_img", "accA", "accB", "delta_pp", "b", "c", "p"]].round(4)), ""]
    # --- LoRA/FT vs frozen, same head=mean (E1 frozen vs E5 tuned)
    e1 = R.load("e1_screen"); e1 = e1[(e1["head"] == "mean") & e1.backbone.isin(["dinov2_s14", "efficientnet_b0"])].assign(stage="frozen")
    t5 = e5[(e5.aug == "none") & (e5["head"] == "mean")].assign(stage="tuned")
    x = pd.concat([e1[["tag", "dataset", "protocol", "backbone", "stage"]], t5[["tag", "dataset", "protocol", "backbone", "stage"]]])
    r, pc = contrast(x, ("e1_screen", "e5_combo"), "frozen", "tuned", "stage")
    out += ["## C3. Дообучение (LoRA / FT) против замороженного бэкбона, голова mean (E1 против E5)\n", md(summarize(r).round(4)), ""]
    s = perclass_report(pc, cov, "C3"); both.append(("C3", pc))
    out += [md(s.round(2)), ""]
    # --- frozen cov vs frozen mean
    e3 = R.load("e1_screen"); e3 = e3[e3.backbone.isin(["dinov2_s14", "efficientnet_b0"])]
    r, pc = contrast(e3, ("e1_screen", "e1_screen"), "mean", "cov", "head")
    out += ["## C4. cov против mean на замороженном бэкбоне (E1; cov — голова d48 по умолчанию)\n", md(summarize(r).round(4)), ""]
    s = perclass_report(pc, cov, "C4"); both.append(("C4", pc))
    out += [md(s.round(2)), ""]
    # --- where exactly does the gain come from
    out += ["## Самые выигравшие и проигравшие классы\n", "A → B, п.п. по классам (val, пул протоколов).\n"]
    for nm, pc in both:
        for ds in ("Leather", "KTH-TIPS2-b", "FMD"):
            for bb in ("dinov2_s14", "efficientnet_b0"):
                if len(pc) and ((pc.dataset == ds) & (pc.backbone == bb)).any():
                    out += [f"**{nm} · {ds} · {bb}**\n", md(top_classes(pc, ds, bb, 3).round(3)), ""]
    # --- where are the errors: concentration and the most frequent confusions of the tuned mean model (E5, no aug)
    out += ["## Где сосредоточены ошибки (дообученная модель, голова mean, без аугментаций; пул val-протоколов)\n",
            "`top3_share` — доля всех ошибок, приходящаяся на 3 самых трудных класса; затем самые частые пары «истинный → предсказанный».\n"]
    rows, conf = [], []
    for (bb, ds), d in e5[(e5.aug == "none") & (e5["head"] == "mean")].groupby(["backbone", "dataset"]):
        y, cls = labels(ds); names = pd.Series(cls, index=y).groupby(level=0).first()
        yt, yp = [], []
        for t in d.tag:
            pr = preds("e5_combo", t)
            if pr is not None: yt.append(y[pr[0]]); yp.append(pr[1])
        yt, yp = np.concatenate(yt), np.concatenate(yp); err = yt != yp
        e_by = pd.Series(err).groupby(yt).sum().sort_values(ascending=False)
        rows.append(dict(backbone=bb, dataset=ds, n_img=len(yt), err_rate=err.mean(), hardest=", ".join(names[e_by.index[:3]]), top3_share=e_by.iloc[:3].sum() / max(1, err.sum())))
        pairs = pd.Series(list(zip(yt[err], yp[err]))).value_counts().head(3)
        conf.append(f"- {bb} · {ds}: " + "; ".join(f"{names[a]} → {names[b]} ({n})" for (a, b), n in pairs.items()))
    out += [md(pd.DataFrame(rows).set_index(["backbone", "dataset"]).round(3)), ""] + conf + [""]
    (ROOT / "reports" / "training" / "EFFECTS.md").write_text("\n".join(out) + "\n")
    print("reports/training/EFFECTS.md written")


if __name__ == "__main__":
    main()
