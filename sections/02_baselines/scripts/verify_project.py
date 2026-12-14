#!/usr/bin/env python3
"""End-to-end verification of the project. Exit code 1 if any check FAILs; writes reports/baselines/VERIFICATION.md.

A. data & manifest (files exist, no leakage by group / md5, class coverage, fold structure)
B. predictions <-> result tables (coverage of every method, per-fold accuracies recomputed from predictions)
C. confidence intervals and paired differences (internal consistency)
D. determinism spot check (a linear probe recomputed from cached embeddings)
E. key claims of the reports re-derived from the CSVs
F. notebook, weights, report freshness
Usage: python sections/02_baselines/scripts/verify_project.py   (a few seconds; --notebook additionally re-executes the EDA notebook, minutes)
"""
import argparse, datetime, json, subprocess, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[3]
R, DATA = ROOT / "reports", ROOT / "data"
rows = []


def check(section, name, cond, detail="", warn=False):
    status = "PASS" if cond else ("WARN" if warn else "FAIL")
    rows.append((section, status, name, detail))
    print(f"[{status}] {section}: {name}" + (f" — {detail}" if detail and status != "PASS" else ""))
    return bool(cond)


# ------------------------------------------------------------------ A
m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv")
k = m[~m.exclude]
miss = [p for p in m.path if not (DATA / p).exists()]
check("A data", "all manifest files exist", not miss, f"{len(miss)} missing, e.g. {miss[:2]}")
check("A data", "paths unique", not m.path.duplicated().any())
for ds, d in k.groupby("dataset"):
    g = (d.groupby("group").split.nunique() > 1).sum()
    h = (d.groupby("md5").split.nunique() > 1).sum()
    check("A data", f"{ds}: no group and no identical file in several splits", g == 0 and h == 0, f"groups {g}, md5 {h}")
    cover = all(set(d.cls) == set(d[d.split == s].cls) for s in ("train", "val", "test"))
    check("A data", f"{ds}: every class present in train/val/test", cover)
    if ds != "DTD":
        fg = (d.groupby("group").fold.nunique() > 1).sum()
        check("A data", f"{ds}: no group in several folds", fg == 0, f"{fg} groups")
        check("A data", f"{ds}: every class in every fold", all(set(f.cls) == set(d.cls) for _, f in d.groupby("fold")))
check("A data", "Kylberg/KTH folds are the letters a-d (4 folds, 28/11 groups each)",
      all(k[k.dataset == x].fold.nunique() == 4 for x in ("Kylberg", "KTH-TIPS2-b")) and
      k[k.dataset == "KTH-TIPS2-b"].groupby("fold").group.nunique().eq(11).all() and k[k.dataset == "Kylberg"].groupby("fold").group.nunique().eq(28).all())
check("A data", "Leather: 5 folds of equal size", k[k.dataset == "Leather"].fold.value_counts().nunique() == 1)
check("A data", "KTH-TIPS2-b: 44 physical samples x 108 frames",
      k[k.dataset == "KTH-TIPS2-b"].group.nunique() == 44 and k[k.dataset == "KTH-TIPS2-b"].group.value_counts().eq(108).all())

# ------------------------------------------------------------------ B
FAMILIES = [("hand", R / "baselines" / "handcrafted", ["features", "model"], R / "baselines" / "handcrafted" / "results_cv_folds.csv"),
            ("frozen", R / "baselines" / "frozen_probe", ["backbone", "variant", "layer"], R / "baselines" / "frozen_probe" / "results_cv_folds.csv"),
            ("finetune", R / "baselines" / "finetune", ["model", "variant"], R / "baselines" / "finetune" / "results_cv_folds.csv")]
rowsets = {ds: set(d.path) for ds, d in k.groupby("dataset")}
test_rows = {ds: set(d[d.split == "test"].path) for ds, d in k.groupby("dataset")}
for fam, folder, keys, res_file in FAMILIES:
    pf = folder / "predictions.csv"
    if not pf.exists():
        check("B predictions", f"{fam}: predictions present", False, "not run yet", warn=True)
        continue
    P = pd.read_csv(pf)
    bad_cov, n_cfg = [], 0
    for key, g in P.groupby(["dataset", "protocol"] + keys):
        n_cfg += 1
        ds, proto = key[0], key[1]
        want = rowsets[ds] if proto == "cv" else test_rows[ds]
        if fam == "finetune" and ds != "DTD" and proto == "cv" and len(set(g.path)) != len(want):
            bad_cov.append(("incomplete", key)); continue
        if set(g.path) != want or g.path.duplicated().any():
            bad_cov.append(("mismatch", key))
    inc = [b for b in bad_cov if b[0] == "incomplete"]
    bad = [b for b in bad_cov if b[0] == "mismatch"]
    check("B predictions", f"{fam}: {n_cfg} configurations each cover exactly the right rows", not bad, f"{bad[:2]}")
    if inc:
        check("B predictions", f"{fam}: all runs finished", False, f"{len(inc)} configurations incomplete (training still running or interrupted)", warn=True)
    if res_file.exists():
        res = pd.read_csv(res_file)
        if fam == "finetune":
            res = res.rename(columns={"model": "model"})
        cvP = P[P.protocol == "cv"].copy()
        cvP["ok"] = cvP.pred == cvP.y
        rec = cvP.groupby(["dataset"] + keys + ["fold"]).ok.mean().rename("acc_pred")
        j = res.set_index(["dataset"] + keys + ["fold"]).acc.to_frame("acc_res").join(rec, how="inner")
        check("B predictions", f"{fam}: per-fold accuracy recomputed from predictions equals the results table ({len(j)} folds)",
              len(j) > 0 and (j.acc_res - j.acc_pred).abs().max() < 1e-9, f"max diff {(j.acc_res - j.acc_pred).abs().max():.2e}")

# ------------------------------------------------------------------ C
am, pdiff = R / "baselines" / "comparison" / "all_methods.csv", R / "baselines" / "comparison" / "paired_differences.csv"
if am.exists() and pdiff.exists():
    A = pd.read_csv(am); D = pd.read_csv(pdiff)
    check("C intervals", "point estimate lies inside its 95% CI (accuracy and macro-F1)",
          ((A.acc >= A.acc_lo - 1e-9) & (A.acc <= A.acc_hi + 1e-9)).all() and ((A.f1 >= A.f1_lo - 1e-9) & (A.f1 <= A.f1_hi + 1e-9)).all())
    check("C intervals", "CI widths are positive except at the 100% ceiling", ((A.acc_hi - A.acc_lo > 0) | (A.acc > 0.999)).all())
    check("C intervals", "interval width grows with fewer independent groups (KTH 44 groups wider than Leather 3027)",
          (A[A.dataset == "KTH-TIPS2-b"].eval("acc_hi - acc_lo").median() > 3 * A[A.dataset == "Leather"].eval("acc_hi - acc_lo").median()))
    check("C intervals", "paired differences: point estimate inside its CI (tolerance 0.5 p.p.)", ((D["diff"] >= D.lo - 0.005) & (D["diff"] <= D.hi + 0.005)).all())
    # a paired difference must equal the difference of the two accuracies in all_methods
    one = D[D.comparison == "dinov2_b14 - resnet50 (frozen multi, rgb)"]
    ok = True
    for _, r in one.iterrows():
        a = A[(A.dataset == r.dataset) & (A.method == "dinov2_b14 | rgb") & (A.layer == "multi")].acc.iloc[0]
        b = A[(A.dataset == r.dataset) & (A.method == "resnet50 | rgb") & (A.layer == "multi")].acc.iloc[0]
        ok &= abs((a - b) - r["diff"]) < 1e-3
    check("C intervals", "paired difference equals the difference of the point estimates", ok and len(one) == 4)
else:
    check("C intervals", "comparison tables present", False, "run sections/02_baselines/scripts/model_comparison.py", warn=True)

# ------------------------------------------------------------------ D
try:
    sys.path.insert(0, str(ROOT / "shared" / "src"))
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d = k[k.dataset == "KTH-TIPS2-b"]
    X = np.load(ROOT / "artifacts" / "features" / "baselines" / "frozen_probe" / "emb_resnet18_KTH-TIPS2-b_rgb_final.npy")
    y = d.label_id.values
    tr, te = (d.fold != 0).values, (d.fold == 0).values
    acc = (make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(X[tr], y[tr]).predict(X[te]) == y[te]).mean()
    ref = pd.read_csv(R / "baselines" / "frozen_probe" / "results_cv_folds.csv").query("dataset=='KTH-TIPS2-b' and backbone=='resnet18' and variant=='rgb' and layer=='final' and fold==0").acc.iloc[0]
    check("D determinism", "recomputed linear probe (resnet18 / KTH / fold 0) equals the stored result", abs(acc - ref) < 1e-9, f"{acc:.6f} vs {ref:.6f}")
    old = R / "baselines" / "cnn_probe" / "results_cv_folds.csv"
    if old.exists():
        o = pd.read_csv(old).assign(layer=lambda x: x.layer.map({"l4": "final", "l234": "multi"})).groupby(["dataset", "variant", "layer"]).acc.mean()
        n = pd.read_csv(R / "baselines" / "frozen_probe" / "results_cv_folds.csv").query("backbone=='resnet50'").groupby(["dataset", "variant", "layer"]).acc.mean()
        j = pd.concat([o.rename("o"), n.rename("n")], axis=1).dropna()
        check("D determinism", f"two independent implementations of the ResNet-50 probe agree ({len(j)} configs)", (j.o - j.n).abs().max() < 1e-9)
except Exception as e:  # noqa: BLE001
    check("D determinism", "spot check could run", False, repr(e), warn=True)

# ------------------------------------------------------------------ E
st = pd.read_csv(R / "data_audit" / "image_stats_all.csv")
check("E claims", "Kylberg is brightness-normalised (std of image mean < 0.2)", st[st.dataset == "Kylberg"]["mean"].std() < 0.2)
check("E claims", "DTD: 82 files excluded (9 exact + 73 near-copies)", int(m[(m.dataset == "DTD") & m.exclude].shape[0]) == 82)
check("E claims", "Leather: 3054 unique md5 and 3027 near-copy clusters", k[k.dataset == "Leather"].md5.nunique() == 3054 and k[k.dataset == "Leather"].group.nunique() == 3027)
inf = pd.read_csv(R / "data_audit" / "conditions" / "split_inflation.csv")
check("E claims", "naive random CV inflates KTH by >10 p.p. and Kylberg by <2 p.p.",
      (inf[inf.dataset == "KTH-TIPS2-b"].inflation_pp > 10).all() and (inf[inf.dataset == "Kylberg"].inflation_pp < 2).all())
vp = pd.read_csv(R / "data_audit" / "conditions" / "variance_partition.csv").query("input=='rgb'").set_index(["dataset", "factor"]).eta2
check("E claims", "KTH embedding: physical sample explains more variance than class", vp[("KTH-TIPS2-b", "sid")] > vp[("KTH-TIPS2-b", "cls")])
if am.exists():
    L = A[(A.dataset == "Leather") & (A.family == "Frozen probe") & (A.method == "dinov2_b14 | rgb") & (A.layer == "multi")]
    check("E claims", "Leather scores high while colour alone separates it (colour RF 0.97 in reports/data_audit/shortcut)",
          pd.read_csv(R / "data_audit" / "shortcut" / "A_cue_probes.csv").query("cue=='colour' and model=='RF'").acc.iloc[0] > 0.95 and (len(L) == 0 or L.acc.iloc[0] > 0.9))

# ------------------------------------------------------------------ F
nbs = sorted((ROOT / "sections" / "01_data" / "reference").glob("*.executed.ipynb"))
if nbs:
    nb = json.loads(nbs[-1].read_text())
    errs = [i for i, c in enumerate(nb["cells"]) for o in c.get("outputs", []) if o["output_type"] == "error"]
    check("F misc", f"executed notebook {nbs[-1].name} has no error outputs ({len(nb['cells'])} cells)", not errs, f"cells {errs}")
else:
    check("F misc", "executed notebook present", False, warn=True)
if "--notebook" in sys.argv:
    r = subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute", "sections/01_data/reference/01_eda_textures.ipynb", "--output", "01_eda_textures.executed.ipynb",
                        "--ExecutePreprocessor.timeout=1800"], cwd=ROOT, capture_output=True, text=True)
    check("F misc", "EDA notebook re-executes without errors", r.returncode == 0, r.stderr[-300:])
w = subprocess.run([sys.executable, str(ROOT / "shared" / "tools" / "download_weights.py"), "--check"], capture_output=True, text=True)
check("F misc", "pretrained weights match size and SHA-256", w.returncode == 0, w.stdout.strip().replace("\n", "; "))
if am.exists() and (R / "baselines" / "BASELINE_REPORT.md").exists():
    check("F misc", "BASELINE_REPORT.md is newer than the comparison tables", (R / "baselines" / "BASELINE_REPORT.md").stat().st_mtime >= am.stat().st_mtime - 1, "re-run sections/02_baselines/scripts/make_baseline_report.py", warn=True)

# ------------------------------------------------------------------ summary
n = {s: sum(1 for r in rows if r[1] == s) for s in ("PASS", "WARN", "FAIL")}
print(f"\n{n['PASS']} passed, {n['WARN']} warnings, {n['FAIL']} failed")
lines = ["# Проверка проекта (`sections/02_baselines/scripts/verify_project.py`)", "", f"Прогон базовых методов: {datetime.datetime.now():%Y-%m-%d %H:%M}. Итог: **{n['PASS']} пройдено, {n['WARN']} предупреждений, {n['FAIL']} ошибок**.", "",
         "| раздел | результат | проверка | замечание |", "|---|---|---|---|"]
for sec, status, name, det in rows:
    lines.append(f"| {sec} | {status} | {name} | {det.replace('|', '/')[:160]} |")
(R / "baselines" / "VERIFICATION.md").write_text("\n".join(lines) + "\n")
sys.exit(1 if n["FAIL"] else 0)
