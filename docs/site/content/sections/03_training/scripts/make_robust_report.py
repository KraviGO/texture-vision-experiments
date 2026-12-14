#!/usr/bin/env python3
"""Robustness tables R1-R6 (runs/r_robust/metrics.jsonl) -> reports/training/ROBUST_RESULTS.md. Needs only numpy + pandas (no data, no GPU).

  python sections/03_training/scripts/make_robust_report.py

R4 (corruptions) and R3 (unseen physical sample) use VAL parts only; R1/R2/R5 use the `test_id` (same condition as training) and `test` (shifted condition) parts
of the dedicated shift protocols - these are diagnostics, no recipe was chosen on them. The sealed test of the main protocols is never read.
Each number is a mean over protocols of a dataset; with one seed, differences below ~2 pp are noise.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from shared.lt import report as R  # noqa: E402
from shared.lt.run_paths import run_log  # noqa: E402

ORDER = ["fz_mean", "fz_cov", "tn_mean", "tn_cov", "tn_cov_photo"]
NAMES = {"fz_mean": "frozen mean", "fz_cov": "frozen cov", "tn_mean": "tuned mean", "tn_cov": "tuned cov", "tn_cov_photo": "tuned cov + photo"}


def md(df, nd=3):
    d = df.reset_index() if df.index.names[0] is not None else df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.{nd}f}")
    d = d.fillna("").astype(str)
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)] + ["| " + " | ".join(r) + " |" for r in d.values])


def srt(df):
    df = df.copy(); idx = df.index.to_frame(index=False)
    df["_o"] = idx["recipe"].map(ORDER.index).values; df = df.sort_values(["_o"]).drop(columns="_o")
    return df


def main():
    f = run_log("r_robust")
    if not f.exists(): sys.exit("runs/r_robust/metrics.jsonl not found")
    d = R.load("r_robust"); parts = d.tag.str.split("__")
    for c in ("test_id_acc", "test_acc", "xdomain_acc", "rob", "rob_clean"):   # absent while the corresponding runs have not finished
        if c not in d: d[c] = np.nan
    d["recipe"] = parts.str[-2]; d["variant"] = parts.str[-1]; d["family"] = d.protocol.str.replace(r"_\d$", "", regex=True)
    out = ["# Результаты устойчивости R1–R6\n",
           f"Сгенерировано `sections/03_training/scripts/make_robust_report.py` из `runs/r_robust/metrics.jsonl` ({len(d)} запусков). Рецепты: frozen / tuned (LoRA для DINOv2-S, полное дообучение для EfficientNet-B0) × голова mean / cov-d24-nln, "
           "+ фотометрическая аугментация. R4 и R3 — val; R1/R2/R5 — диагностические shift-тесты. Один seed; разброс между инициализациями не измерялся. Небольшие различия следует читать как описательные.\n"]
    # --- R4
    r4 = d[d.rob.notna()].copy()
    if len(r4):
        cor = list(next(iter(r4.rob)).keys())
        for c in cor: r4[c] = r4.rob.map(lambda x: x.get(c, np.nan))
        r4["mca"] = r4[cor].mean(axis=1); r4["clean"] = r4.rob_clean
        g = r4.groupby(["backbone", "recipe", "dataset"])[["clean", "mca"] + cor].mean()
        s = g.groupby(["backbone", "recipe"]).mean(); s["rel_drop_%"] = (1 - s.mca / s.clean) * 100
        s = pd.concat([srt(s.loc[b]).assign(backbone=b).set_index("backbone", append=True).swaplevel() for b in s.index.get_level_values(0).unique()])
        out += [f"## R4. Тестовые искажения (val; {r4.groupby(['dataset', 'protocol']).ngroups} протоколов, среднее по датасетам)\n",
                "`clean` — accuracy без искажений, `mca` — средняя по 12 искажениям, `rel_drop_%` — относительное падение.\n",
                md(s[["clean", "mca", "rel_drop_%"]].round(3), 3), "",
                "Падение accuracy по искажениям, п.п. (clean − искажённая), среднее по датасетам:\n"]
        dd = s[cor].rsub(s["clean"], axis=0) * 100
        out += [md(dd.round(1), 1), ""]
        t = g["mca"].unstack("dataset"); t["mean"] = t.mean(axis=1)
        out += ["Mean corruption accuracy по датасетам:\n", md(t.round(3)), ""]
        # R3 = unseen physical sample (val of the rotating folds on KTH)
        k = d[(d.dataset == "KTH-TIPS2-b") & d.protocol.str.fullmatch(r"f\d")]
        if len(k):
            out += ["## R3. Новый физический образец (KTH-TIPS2-b, val ротационных фолдов f0–f3: образец не виден в обучении)\n", md(srt(k.groupby(["backbone", "recipe"]).val_acc.mean().to_frame("val_acc")).round(3)), ""]
        x = k.dropna(subset=["xdomain_acc"]) if "xdomain_acc" in k else pd.DataFrame()
        if len(x):
            t = x.groupby(["backbone", "recipe"])[["val_acc", "xdomain_acc"]].mean(); t["drop_pp"] = (t.val_acc - t.xdomain_acc) * 100
            out += ["## R6. Перенос KTH-TIPS2-b → KTH-TIPS (6 общих классов; все изображения KTH-TIPS как тест)\n",
                    "`val_acc` — in-domain (11 классов, новый образец), `xdomain_acc` — KTH-TIPS (6 классов, другая съёмка/разрешение); числа не строго сопоставимы (разное число классов).\n",
                    md(srt(t).round(3)), ""]
    # --- R1 / R2 / R5 shifts
    def shift(fam_list, title, note):
        s = d[d.family.isin(fam_list) & d.test_acc.notna() & d.test_id_acc.notna()]
        if not len(s): return []
        g = s.groupby(["backbone", "recipe", "family"])[["test_id_acc", "test_acc"]].mean(); g["drop_pp"] = (g.test_id_acc - g.test_acc) * 100
        g["n"] = s.groupby(["backbone", "recipe", "family"]).size()
        g = g.unstack("family"); g.columns = [f"{b}:{a}" for a, b in g.columns]
        return [f"## {title}\n", note, md(srt(g).round(3)), ""]
    out += shift(["scl_up", "scl_dn"], "R1. Сдвиг масштаба (KTH-TIPS2-b)", "`scl_up`: обучение на масштабах 2–4, тест 7–10; `scl_dn` — наоборот. `test_id_acc` — тот же диапазон масштабов, новый образец; `test_acc` — сдвинутый.\n")
    out += shift(["pose0", "pose1", "pose2"], "R2. Сдвиг позы/освещения (KTH-TIPS2-b)", "`pose{g}`: обучение на двух группах поз/освещения, тест на третьей (с новым образцом).\n")
    s5 = d[(d.family == "dark2light") & d.test_acc.notna()]
    if len(s5):
        g = s5.groupby(["backbone", "recipe", "variant"])[["test_id_acc", "test_acc"]].mean(); g["drop_pp"] = (g.test_id_acc - g.test_acc) * 100
        g = g.unstack("variant"); g.columns = [f"{b}:{a}" for a, b in g.columns]
        out += ["## R5. Shortcut Leather: тёмные → светлые файлы\n", "Обучение на самых тёмных 50 % файлов каждого класса, `test_acc` — на самых светлых 30 %; `rgb` против `gray_norm`.\n", md(srt(g).round(3)), ""]
    # --- what each factor changes in robustness (paired, same backbone)
    if len(r4):
        base = r4.groupby(["backbone", "recipe"])[["clean", "mca"]].mean(); base["drop"] = base.clean - base.mca
        rows = []
        for bb in base.index.get_level_values(0).unique():
            for name, a, b in [("настройка бэкбона (frozen → tuned), mean", "fz_mean", "tn_mean"), ("cov вместо mean, frozen", "fz_mean", "fz_cov"), ("cov вместо mean, tuned", "tn_mean", "tn_cov"),
                               ("+ фотометрика (tuned cov)", "tn_cov", "tn_cov_photo")]:
                if (bb, a) in base.index and (bb, b) in base.index:
                    rows.append(dict(backbone=bb, фактор=name, d_clean_pp=(base.loc[(bb, b), "clean"] - base.loc[(bb, a), "clean"]) * 100,
                                     d_mca_pp=(base.loc[(bb, b), "mca"] - base.loc[(bb, a), "mca"]) * 100, d_drop_pp=(base.loc[(bb, b), "drop"] - base.loc[(bb, a), "drop"]) * 100))
        out += ["## Что каждый фактор меняет в устойчивости (R4, п.п.)\n", "`d_drop_pp` < 0 — фактор уменьшает падение под искажениями сверх изменения чистой точности (т.е. даёт настоящую устойчивость, а не просто более высокий уровень).\n", md(pd.DataFrame(rows).round(2)), ""]
    (ROOT / "reports" / "training" / "ROBUST_RESULTS.md").write_text("\n".join(out) + "\n")
    print("reports/training/ROBUST_RESULTS.md written,", len(d), "runs")


if __name__ == "__main__":
    main()
