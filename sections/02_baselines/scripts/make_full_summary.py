#!/usr/bin/env python3
"""Full summary of all models: what is trained, where the weights are, accuracy with CI.

  python sections/02_baselines/scripts/make_full_summary.py            # writes reports/FULL_SUMMARY.{md,csv}

Needs only pandas. Reads reports/baselines/comparison/all_methods.csv, reports/baselines/finetune/runs_status.csv and reports/baselines/finetune/weights_manifest.csv.
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PRETRAINED = {"resnet18": "checkpoints/pretrained/resnet18-f37072fd.pth", "resnet50": "checkpoints/pretrained/resnet50-11ad3fa6.pth",
              "mobilenet_v3_large": "checkpoints/pretrained/mobilenet_v3_large-8738ca79.pth", "efficientnet_b0": "checkpoints/pretrained/efficientnet_b0_rwightman-7f5810bc.pth",
              "dinov2_s14": "checkpoints/pretrained/dinov2_vit_small_patch14.safetensors", "dinov2_b14": "checkpoints/pretrained/dinov2_vit_base_patch14.safetensors"}
DS = ["Kylberg", "KTH-TIPS2-b", "DTD", "Leather"]


def md(df):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")
    d = d.fillna("").astype(str)
    return "\n".join(["| " + " | ".join(d.columns) + " |", "|" + "---|" * len(d.columns)] + ["| " + " | ".join(r) + " |" for r in d.values])


def main():
    A = pd.read_csv(ROOT / "reports" / "baselines" / "comparison" / "all_methods.csv")
    S = pd.read_csv(ROOT / "reports" / "baselines" / "finetune" / "runs_status.csv")
    W = pd.read_csv(ROOT / "reports" / "baselines" / "finetune" / "weights_manifest.csv").set_index("file")

    # 1) fine-tuned: one row per (model, dataset, input), weights = one file per fold
    ft = A[A.family == "Fine-tuned"].copy()
    ft[["backbone", "variant"]] = ft.method.str.split(r" \| ", expand=True)
    rows = []
    for r in ft.itertuples():
        s = S[(S.model == r.backbone) & (S.dataset == r.dataset) & (S.variant == r.variant)].sort_values("fold")
        rows.append(dict(model=r.backbone, dataset=r.dataset, input=r.variant, protocol=r.protocol, epochs=int(s.epochs.iloc[0]), folds=len(s),
                         acc=r.acc, ci95=f"{r.acc_lo:.3f}-{r.acc_hi:.3f}", macro_f1=r.f1,
                         acc_per_fold=" / ".join(f"{a:.3f}" for a in s.acc), train_min=s.seconds.sum() / 60,
                         weights_mb=s.weights_mb.sum(), weights_files=f"checkpoints/baseline_finetune/{r.backbone}__{r.dataset}__{r.variant}__fold*.pt"))
    F = pd.DataFrame(rows)
    F["dataset"] = pd.Categorical(F.dataset, DS)
    F = F.sort_values(["dataset", "model", "input"]).reset_index(drop=True)
    F["dataset"] = F.dataset.astype(str)

    # 2) best config of every method family and backbone, per dataset
    best = []
    for (ds, fam, m), g in A.assign(m=A.method.str.split(" \\| ").str[0]).groupby(["dataset", "family", "m"]):
        b = g.sort_values("acc", ascending=False).iloc[0]
        wt = {"Fine-tuned": f"checkpoints/baseline_finetune/{m}__{ds}__*.pt (trained)", "Frozen probe": f"{PRETRAINED.get(m, '?')} (pretrained, NOT trained; LR head not stored)",
              "LBP+GLCM": "no weights (hand-crafted features)"}[fam]
        best.append(dict(dataset=ds, family=fam, model=m, best_config=f"{b.method.split(' | ', 1)[-1] if ' | ' in b.method else b.method}"
                         + (f" / {b.layer}" if isinstance(b.layer, str) and fam == "Frozen probe" else "") + f" / {b['model']}",
                         protocol=b.protocol, acc=b.acc, ci95=f"{b.acc_lo:.3f}-{b.acc_hi:.3f}", macro_f1=b.f1, weights=wt))
    B = pd.DataFrame(best)
    B["dataset"] = pd.Categorical(B.dataset, DS)
    B = B.sort_values(["dataset", "acc"], ascending=[True, False]).reset_index(drop=True)
    B["dataset"] = B.dataset.astype(str)

    # 3) pretrained backbone files
    P = pd.DataFrame([dict(backbone=k, file=v, mb=round((ROOT / v).stat().st_size / 2**20, 1) if (ROOT / v).exists() else None,
                           role="fine-tuned (3 CNN) + frozen probe" if k in ("resnet18", "mobilenet_v3_large", "efficientnet_b0") else "frozen probe only")
                      for k, v in PRETRAINED.items()])

    ok = int((S.status == "done").sum())
    out = ["# Полная сводка: модели, точность, веса\n",
           f"Дообучено **{ok} из {len(S)}** запусков (3 CNN × 4 датасета × входы × фолды, 5 эпох, GPU RTX 3060). Все веса — `checkpoints/baseline_finetune/*.pt` "
           f"({len(W)} файлов, {W.mb.sum():.0f} МБ). "
           "Протоколы: cv — leave-one-fold-out (Kylberg/KTH 4 фолда, Leather 5), fixed — DTD split1. acc = точность по всем объединённым тестовым предсказаниям, ci95 — доверительный интервал.\n",
           "## 1. Дообученные модели (по строке на модель, датасет и вариант входа)\n", md(F),
           "\n## 2. Лучшая конфигурация каждого метода по датасетам (дообученные / замороженные / ручные признаки)\n", md(B),
           "\n## 3. Предобученные веса (не дообучались)\n", md(P),
           "\nУ замороженных моделей обучается только логистическая регрессия поверх признаков (эмбеддинги в `artifacts/features/baselines/frozen_probe/emb_*.npy`, сама LR не сохраняется — "
           "обучается за секунды). Дообученные CNN сохранены полностью (state_dict после последней эпохи + meta).\n"]
    (ROOT / "reports" / "baselines" / "FULL_SUMMARY.md").write_text("\n".join(out))
    pd.concat([F.assign(table="fine-tuned"), B.assign(table="best_per_method")]).to_csv(ROOT / "reports" / "baselines" / "FULL_SUMMARY.csv", index=False)
    print("reports/baselines/FULL_SUMMARY.md, reports/baselines/FULL_SUMMARY.csv written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    main()
