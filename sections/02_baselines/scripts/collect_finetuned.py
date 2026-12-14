#!/usr/bin/env python3
"""Summary of fine-tuning runs and manifest of local checkpoints.

  python sections/02_baselines/scripts/collect_finetuned.py                 # write reports/FINETUNE_SUMMARY.{md,csv} and reports/baselines/finetune/runs_status.csv
  python sections/02_baselines/scripts/collect_finetuned.py --models resnet18 mobilenet_v3_large efficientnet_b0   # grid that counts as "complete"

Needs only pandas (no torch). Run `run_pipeline.py --only compare report` first if reports/baselines/comparison/all_methods.csv should contain the new runs.
"""
import argparse, hashlib, json, textwrap
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FT, WDIR = ROOT / "reports" / "baselines" / "finetune", ROOT / "checkpoints" / "baseline_finetune"
VARIANTS = {"Kylberg": ["rgb"], "KTH-TIPS2-b": ["rgb", "gray_norm"], "DTD": ["rgb", "gray_norm"], "Leather": ["rgb", "gray_norm"]}   # as in finetune.py
FOLDS = {"Kylberg": [0, 1, 2, 3], "KTH-TIPS2-b": [0, 1, 2, 3], "DTD": [-1], "Leather": [0, 1, 2, 3, 4]}

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()[:12]


def status_table(models):
    runs = FT / "runs.jsonl"
    R = pd.DataFrame(map(json.loads, runs.read_text().splitlines())) if runs.exists() else pd.DataFrame()
    key = lambda r: (r["model"], r["dataset"], r["variant"], int(r["fold"]))
    got = {key(r): r for r in R.to_dict("records")}
    rows = []
    for m in models:
        for ds, vs in VARIANTS.items():
            for v in vs:
                for k in FOLDS[ds]:
                    r = got.get((m, ds, v, k))
                    w = WDIR / f"{m}__{ds}__{v}__fold{k}.pt"
                    rows.append(dict(model=m, dataset=ds, variant=v, fold=k, status="done" if r else "missing",
                                     epochs=r["epochs"] if r else None, acc=r["acc"] if r else None, bal_acc=r["bal_acc"] if r else None,
                                     macro_f1=r["macro_f1"] if r else None, seconds=r["seconds"] if r else None,
                                     weights=str(w.relative_to(ROOT)) if w.exists() else "",
                                     weights_mb=round(w.stat().st_size / 2**20, 1) if w.exists() else None))
    return pd.DataFrame(rows)


def pooled(models):
    """Pooled accuracy over folds per (model, dataset, variant), the convention used in the rest of the project."""
    f = FT / "predictions.csv"
    if not f.exists():
        return pd.DataFrame()
    P = pd.read_csv(f)
    P["ok"] = P.y == P.pred
    return P.groupby(["model", "dataset", "variant"]).agg(n=("ok", "size"), acc_pooled=("ok", "mean")).reset_index()


def md_table(df):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}" if abs(x) <= 1.5 else f"{x:.0f}")
    d = d.fillna("").astype(str)
    return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] + ["| " + " | ".join(r) + " |" for r in d.values])


def main(models):
    S = status_table(models)
    S.to_csv(FT / "runs_status.csv", index=False)
    grp = S.groupby(["model", "dataset", "variant"])
    G = grp.agg(runs_done=("status", lambda s: int((s == "done").sum())), runs_total=("status", "size"),
                mean_fold_acc=("acc", "mean"), weights_files=("weights", lambda s: int((s != "").sum())), weights_mb=("weights_mb", "sum")).reset_index()
    G = G.merge(pooled(models), on=["model", "dataset", "variant"], how="left")
    G["state"] = ["complete" if a == b else ("not started" if a == 0 else "PARTIAL") for a, b in zip(G.runs_done, G.runs_total)]
    G = G[["model", "dataset", "variant", "state", "runs_done", "runs_total", "acc_pooled", "mean_fold_acc", "weights_files", "weights_mb"]]

    allm = ROOT / "reports" / "baselines" / "comparison" / "all_methods.csv"
    A = pd.read_csv(allm) if allm.exists() else pd.DataFrame()
    if len(A):
        locations = []
        for row in A.itertuples():
            if row.family == "Fine-tuned":
                model, variant = row.method.split(" | ", maxsplit=1)
                locations.append(f"checkpoints/baseline_finetune/{model}__{row.dataset}__{variant}__fold*.pt")
            elif row.family == "Frozen probe":
                locations.append("checkpoints/pretrained/<pretrained backbone> (frozen, not trained)")
            else:
                locations.append("no weights (hand-crafted features)")
        A["weights_location"] = locations
        A = A.sort_values(["dataset", "protocol", "acc"], ascending=[True, True, False])
        A.to_csv(ROOT / "reports" / "baselines" / "FINETUNE_SUMMARY.csv", index=False)
    else:
        G.to_csv(ROOT / "reports" / "baselines" / "FINETUNE_SUMMARY.csv", index=False)

    total_done, total = int((S.status == "done").sum()), len(S)
    out = [f"# Дообучение: сводка\n", f"Запусков выполнено: **{total_done} из {total}** (модели: {', '.join(models)}). Веса: `checkpoints/baseline_finetune/`, "
           f"всего {int(S.weights.ne('').sum())} файлов, {S.weights_mb.sum():.0f} МБ.\n",
           "## Статус по моделям / датасетам / входам\n", md_table(G), "\n## Каждый запуск\n", md_table(S.drop(columns=[])), ]
    if len(A):
        out += ["\n## Все методы (из reports/baselines/comparison/all_methods.csv)\n", md_table(A[["dataset", "protocol", "family", "method", "layer", "model", "n", "acc", "acc_lo", "acc_hi", "f1", "weights_location"]])]
    (ROOT / "reports" / "baselines" / "FINETUNE_SUMMARY.md").write_text("\n".join(out) + "\n")
    print(G.to_string(index=False))
    print(f"\n{total_done}/{total} runs done, {int(S.weights.ne('').sum())} weight files -> reports/baselines/FINETUNE_SUMMARY.md, reports/baselines/FINETUNE_SUMMARY.csv, reports/baselines/finetune/runs_status.csv")

    files = sorted(WDIR.glob("*.pt"))
    manifest = pd.DataFrame(
        [dict(file=f.name, mb=round(f.stat().st_size / 2**20, 1), sha256_12=sha(f)) for f in files],
        columns=["file", "mb", "sha256_12"],
    )
    manifest.to_csv(FT / "weights_manifest.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=textwrap.dedent(__doc__), formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["resnet18", "mobilenet_v3_large", "efficientnet_b0"])
    a = ap.parse_args()
    main(a.models)
