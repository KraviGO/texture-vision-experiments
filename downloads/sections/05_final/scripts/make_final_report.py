#!/usr/bin/env python3
"""reports/final_test/results.csv (sections/05_final/scripts/final.py, TEST) -> reports/final_test/FINAL_EVALUATION.md: accuracy per dataset, overall mean, paired comparison ours vs probe on the same backbone
(Wilcoxon signed-rank over dataset x split pairs, Holm correction over backbones), ablations, wins per dataset, cost.
  python sections/05_final/scripts/make_final_report.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[3]
DS = ["DTD", "FMD", "KTH-TIPS2-b", "Leather", "MINC-2500", "GTOS-Mobile"]
COST = {"dinov2_s14": (22.1, 6.1), "dinov3_sp16": (28.7, 6.1), "eupe_s16": (21.6, 4.7), "eupe_cnxt": (27.8, 4.5), "REF_dinov3_l16": (303.1, 62.8)}


def md(df, nd=1):
    d = df.reset_index()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda x: "" if pd.isna(x) else f"{x:.{nd}f}")
    d = d.fillna("").astype(str)
    return "\n".join(["| " + " | ".join(map(str, d.columns)) + " |", "|" + "---|" * len(d.columns)] + ["| " + " | ".join(r) + " |" for r in d.values])


def holm(ps):
    order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0
    for r, i in enumerate(order): run = max(run, (m - r) * ps[i]); adj[i] = min(1, run)
    return adj


def main():
    d = pd.read_csv(ROOT / "reports" / "final_test" / "results.csv").drop_duplicates(["pipe", "ds", "protocol"], keep="last")
    d["kth"] = np.where(d.ds == "KTH-TIPS2-b", np.where(d.protocol.str.startswith("std"), "std", "f"), "")
    d["dsx"] = np.where(d.kth == "std", "KTH-TIPS2-b (1 обр.)", d.ds)
    t = d.groupby(["pipe", "dsx"]).acc.mean().unstack("dsx") * 100
    cols = [c for c in DS + ["KTH-TIPS2-b (1 обр.)"] if c in t.columns]; t = t[cols]
    main6 = [c for c in DS if c in t.columns]; t["mean6"] = t[main6].mean(axis=1, skipna=False)
    t["bb"] = [d[d["pipe"] == p].bb.iloc[0] for p in t.index]
    t["params_M"] = t.bb.map(lambda b: COST.get(b, (np.nan, np.nan))[0])
    t["GFLOPs"] = [COST.get(b, (np.nan, np.nan))[1] * (5 if "q" in d[d["pipe"] == p].views.iloc[0] else 1) for p, b in zip(t.index, t.bb)]
    t = t.sort_values("mean6", ascending=False)
    out = ["# Итоговая оценка на тесте с фиксированными весами сети\n",
           "Исходные измерения находятся в [results.csv](results.csv), сводку строит [генератор отчёта](../../sections/05_final/scripts/make_final_report.py). Конфигурация с усреднением выбрана на val до этого запуска (`docs/reference/research-log.md` §15.14); "
           "классификатор обучается на train + val каждого протокола, оценка — на test. DTD — 10 сплитов, FMD — 10, KTH-TIPS2-b — 4 фолда «3 образца → 4-й» "
           "(стандарт литературы) и отдельно «1 образец → 3» (строка «1 обр.», в среднее не входит), Leather — 5 фолдов (`gray_norm`), MINC-2500 — 5 сплитов (полные данные), "
           "GTOS-Mobile — официальный сплит (полные данные). `mean6` — среднее по 6 основным датасетам. GFLOPs — на изображение (5 видов для `c+q`).\n",
           "Усиленный зонд `probeW` посчитан частично. Актуальное покрытие и ограничения описаны в [главе об открытых проверках](../../docs/book/08-status.md#082-усиленный-зонд-и-проверка-lr).\n",
           "Имена строк в таблицах совпадают с полем `pipe` в CSV. `ours` — усреднение признаков целого кадра и квадрантов (`c+q`), `v31` — их склейка в один вектор (`c&q`), `probe` — стандартный линейный зонд.\n",
           md(t.drop(columns="bb").round(2), 1), ""]
    # paired comparisons on the same backbone: (pipeline A, pipeline B, title, note)
    comps = [("ours", "probe", "Наш пайплайн против стандартного линейного зонда на том же бэкбоне",
              "Зонд: CLS + mean последних 4 блоков (у CNN — mean 4 стадий), логистическая регрессия (C по CV на train), один вид 224 px. Наш пайплайн дороже в 5 раз (5 видов)."),
             ("ours", "probeTTA", "При равных GFLOPs: наш пайплайн против зонда с теми же 5 видами",
              "Зонд с тем же мультикропом (признаки целого кадра и 4 квадрантов усредняются) — одинаковая стоимость, разница только в признаках и классификаторе."),
             ("ablB_noms", "probe", "При равных GFLOPs: наш набор признаков на одном виде против зонда",
              "Один вид 224 px у обоих; разница — признаки (CLS + mean + std + ковариация 5 уровней) и ridge вместо LR."),
             ("v31", "ours", "Склейка `c&q` и усреднение `c+q`",
              "Выбрано на val (S12, `docs/reference/research-log.md` §15.16) **после** первого просмотра теста с усреднением. Склейку оценивали на том же тесте как исследовательский вариант. Стоимость одинаковая."),
             ("v31", "probe", "Склейка признаков и стандартный линейный зонд", ""),
             ("ours", "probeW", "Наш пайплайн против усиленного зонда (LR с широкой сеткой λ)",
              "Проверка силы базовой линии (`docs/reference/research-log.md` §16.6): у LR зонда сетка λ 1e-4…1e-2 недообучает Leather; `probeW` — сетка 1e-7…1e-1, 400 / 1500 итераций L-BFGS (выбор по val)."),
             ("v31", "probeW", "Склейка признаков и усиленный линейный зонд", "")]
    for A, Bp, title, note in comps:
        rows = []; ps = []
        for bb in d.bb.unique():
            a, b = f"{A}_{bb}", f"{Bp}_{bb}"
            if a not in set(d["pipe"]) or b not in set(d["pipe"]): continue
            m = d[d["pipe"] == a].merge(d[d["pipe"] == b], on=["ds", "protocol"], suffixes=("_o", "_p")); m = m[m.kth_o != "std"]
            diff = (m.acc_o - m.acc_p) * 100
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0; ps.append(p)
            per = m.assign(diff=diff).groupby("ds")["diff"].mean()
            rows.append(dict(backbone=bb, pairs=len(m), mean_gain_pp=diff.mean(), wins=int((per > 0).sum()), datasets=len(per), wilcoxon_p=p, **{f"Δ {k}": v for k, v in per.items()}))
        if rows:
            r = pd.DataFrame(rows); r["holm_p"] = holm(np.array(ps))
            for c in ("wilcoxon_p", "holm_p"): r[c] = r[c].map(lambda x: f"{x:.1e}")
            out += [f"## {title}\n", f"`{A}` − `{Bp}`, п.п. {note} Пары — (датасет × сплит), KTH «1 обр.» исключён; Уилкоксон, поправка Холма по бэкбонам.\n",
                    md(r.set_index("backbone").round(4), 2), ""]
    abl = t[t.index.str.startswith(("abl", "probeTTA")) | t.index.isin([f"{k}_{b}" for k in ("ours", "probe") for b in ("dinov3_sp16", "eupe_cnxt")])]
    if len(abl): out += ["## Абляции (тот же бэкбон)\n", "`ablA` — тот же зонд, но ridge вместо LR; `ablB` — наш набор признаков без мультикропа; `ablC` — мультикроп, но только mean + std (без CLS и ковариации); "
                         "`probeTTA` — зонд с теми же 5 видами.\n",
                         md(abl.drop(columns="bb").round(2), 1), ""]
    rf = ROOT / "reports" / "validation" / "robust.csv"
    if rf.exists():
        r = pd.read_csv(rf); r["views"] = r.get("views", pd.Series("c", index=r.index)).fillna("c")
        r = r.drop_duplicates(["bb", "ds", "spec", "views", "corruption"], keep="last"); r["cfg"] = r.views + " · " + r.spec
        cl = r[r.corruption == "clean"].groupby(["bb", "cfg"]).acc.mean() * 100; mc = r[r.corruption != "clean"].groupby(["bb", "cfg"]).acc.mean() * 100
        rt = pd.DataFrame({"clean": cl, "mCA (12 искажений)": mc, "падение": cl - mc})
        out += ["## Устойчивость к 12 искажениям (VAL, ridge; `sections/06_open_checks/scripts/fbench_s8_robust.py`)\n",
                "Классификатор обучен на чистых train-признаках, применяется к искажённым val-картинкам (яркость, контраст, гамма ±, сдвиг цвета, размытие, шум, поворот 30°, зум 1.5, даунсэмплинг 0.5). "
                "Среднее по DTD, FMD, KTH-TIPS2-b, Leather. mCA — средняя точность по искажениям.\n", md(rt.round(2), 1), ""]
    (ROOT / "reports" / "final_test" / "FINAL_EVALUATION.md").write_text("\n".join(out) + "\n"); print("reports/final_test/FINAL_EVALUATION.md written")


if __name__ == "__main__":
    main()
