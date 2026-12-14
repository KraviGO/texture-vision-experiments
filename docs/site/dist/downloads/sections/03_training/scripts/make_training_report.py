#!/usr/bin/env python3
"""Tables of the training experiments E1-E5 (runs/*/metrics.jsonl) -> reports/TRAINING_RESULTS.md. Needs only numpy + pandas (works without data and GPU).

  python sections/03_training/scripts/make_training_report.py

Only VAL accuracy is used (the test columns of runs/*/metrics.jsonl stay sealed until the final stage). Dev protocols, one seed:
the differences below ~2 pp are inside the noise of these protocols and must not be over-interpreted.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from shared.lt import report as R  # noqa: E402
from shared.lt.run_paths import run_log  # noqa: E402


def md(df, nd=3):
    d = df.reset_index() if df.index.names[0] is not None else df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.{nd}f}")
    d = d.fillna("").astype(str)
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)] + ["| " + " | ".join(r) + " |" for r in d.values])


def has(exp):
    return run_log(exp).exists()


def main():
    out = ["# Дообучение и настройки моделей. Эксперименты E1–E5 на валидации\n",
           "Сгенерировано `sections/03_training/scripts/make_training_report.py` из `runs/*/metrics.jsonl`. Метрика — **val accuracy**, среднее по протоколам внутри датасета, затем по датасетам (`mean`). "
           "Один seed; разброс между инициализациями не измерялся. Небольшие различия на валидации следует читать как описательные. Итоговый тест не использовался.\n"]
    if has("e1_screen"):
        d = R.load("e1_screen")
        out += ["## E1. Отбор бэкбонов (замороженные, головы mean / cov)\n", md(R.table(d, ["backbone", "head"]).round(3)), ""]
    if has("e2_tune"):
        d = R.load("e2_tune")
        out += ["## E2. Рецепты дообучения (ft / lp-ft / LoRA × lr)\n", md(R.table(d, ["backbone", "mode", "lr_bb", "lr_lora"]).round(3)), ""]
    if has("e3_head"):
        d = R.load("e3_head")
        out += ["## E3. Варианты cov-головы (замороженный бэкбон)\n", md(R.table(d, ["backbone", "head"]).round(3)), ""]
    if has("e4_pre"):
        d = R.load("e4_pre"); d["variant"] = d.tag.str.rsplit("__", n=1).str[-1]
        t = d.groupby(["backbone", "head", "variant", "dataset"]).val_acc.mean().unstack("dataset"); t["mean"] = t.mean(axis=1)
        out += ["## E4. Доменное предобучение (poolB → группа A: DTD, FMD, Leather), замороженный бэкбон\n",
                "`base` — исходные веса; `pre` — после доменного предобучения (H5+H8); `pre_proj` — то же + проекции cov-головы из предобучения (только у головы `cov` d=48, "
                "у остальных проекции другой формы и не загружаются).\n", md(t.round(3)), ""]
        b = d[d.variant == "base"].set_index(["backbone", "head", "dataset", "protocol"]).val_acc
        rows = []
        for v in ("pre", "pre_proj"):
            x = d[d.variant == v].set_index(["backbone", "head", "dataset", "protocol"]).val_acc
            diff = ((x - b).dropna() * 100).rename("d_pp").reset_index()
            diff["variant"] = v; rows.append(diff)
        dd = pd.concat(rows)
        p = dd.groupby(["variant", "backbone", "head", "dataset"]).d_pp.mean().unstack("dataset"); p["mean"] = p.mean(axis=1)
        out += ["Разность с `base`, п.п. (val, среднее по протоколам):\n", md(p, 2),
                f"\nПротоколов (датасет × split) с улучшением относительно base: {int((dd.d_pp > 0).sum())} из {len(dd)}.\n"]
    if has("e5_combo"):
        d = R.load("e5_combo"); d["aug"] = d.tag.str.rsplit("__", n=1).str[-1]
        t = d.groupby(["backbone", "head", "aug", "dataset"]).val_acc.mean().unstack("dataset"); t["mean"] = t.mean(axis=1)
        out += [f"## E5. Компоненты поверх лучших рецептов дообучения ({len(d)} запусков)\n",
                "Рецепты: DINOv2-S — LoRA (lr 3e-4), EfficientNet-B0 — полное дообучение (lr 1e-4). aug: none / photo (фотометрические) / scale (масштаб 0.6–1) / both.\n",
                md(t.round(3)), ""]
        p = d.pivot_table(index=["backbone", "dataset", "protocol", "aug"], columns="head", values="val_acc")
        if {"mean", "cov-d24-nln"} <= set(p.columns):
            h = ((p["cov-d24-nln"] - p["mean"]) * 100).groupby(["backbone", "dataset"]).mean().unstack("dataset"); h["mean"] = h.mean(axis=1)
            out += ["Вклад cov-головы (`cov-d24-nln` − `mean`), п.п.:\n", md(h, 2), ""]
        q = d.pivot_table(index=["backbone", "head", "dataset", "protocol"], columns="aug", values="val_acc")
        if "none" in q.columns and q.shape[1] > 1:
            a = pd.concat({k: (q[k] - q["none"]) * 100 for k in q.columns if k != "none"}, axis=1).groupby(["backbone", "head"]).mean()
            out += ["Вклад аугментаций (минус `none`), п.п., среднее по датасетам и протоколам:\n", md(a, 2), ""]
    (ROOT / "reports" / "training" / "TRAINING_RESULTS.md").write_text("\n".join(out) + "\n")
    print("reports/training/TRAINING_RESULTS.md written")


if __name__ == "__main__":
    main()
