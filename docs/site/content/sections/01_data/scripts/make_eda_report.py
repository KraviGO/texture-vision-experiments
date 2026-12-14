#!/usr/bin/env python3
"""Assemble reports/data_audit/EDA_REPORT.md: the closed EDA datasheet of all datasets (tables are built from splits/ and reports/).

Re-run after any change of the manifest or of the analyses:  python sections/01_data/scripts/make_eda_report.py
Prose numbers come from the analyses listed in the last section; tables are generated here.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
R = ROOT / "reports" / "data_audit"
m = pd.read_csv(ROOT / "splits" / "baseline_audit" / "manifest.csv")
k = m[~m.exclude]
order = ["Kylberg", "KTH-TIPS2-b", "DTD", "Leather"]

ov = ["| датасет | файлов (исключено) | классов | на класс | ширина × высота, px | режим | группа утечки | train / val / test |", "|---|---|---|---|---|---|---|---|"]
unit = {"Kylberg": "класс+исходный снимок (112)", "KTH-TIPS2-b": "физический образец (44)", "DTD": "изображение (официальный split1)", "Leather": "кластер почти-копий (3027)"}
for ds in order:
    d, a = k[k.dataset == ds], m[m.dataset == ds]
    pc = d.cls.value_counts()
    sp = d.split.value_counts()
    modes = ", ".join(sorted(d["mode"].unique()))
    ov.append(f"| {ds} | {len(d)} ({int(a.exclude.sum())}) | {d.cls.nunique()} | {pc.min()}–{pc.max()} | "
              f"{d.width.min()}–{d.width.max()} × {d.height.min()}–{d.height.max()} | {modes} | {unit[ds]} | {sp['train']} / {sp['val']} / {sp['test']} |")

st = pd.read_csv(R / "stats_by_dataset.csv", header=[0, 1], index_col=0)
sl = ["| датасет | средняя яркость | RMS-контраст | p99−p1 | энтропия | дисперсия лапласиана |", "|---|---|---|---|---|---|"]
for ds in order:
    if ds in st.index:
        r = st.loc[ds]
        sl.append(f"| {ds} | {r[('mean','mean')]:.1f} ± {r[('mean','std')]:.1f} | {r[('std','mean')]:.1f} ± {r[('std','std')]:.1f} | "
                  f"{r[('contrast_rng','mean')]:.0f} | {r[('entropy','mean')]:.2f} | {r[('lap_var','mean')]:.0f} |")

infl = pd.read_csv(R / "conditions" / "split_inflation.csv")
il = ["| датасет | модель | случайный CV | честный протокол | завышение, п.п. |", "|---|---|---|---|---|"]
for _, r in infl.iterrows():
    il.append(f"| {r.dataset} | {r.model} | {r.naive_random_cv:.3f} | {r.group_cv:.3f} | {r.inflation_pp:.1f} |")

vp = pd.read_csv(R / "conditions" / "variance_partition.csv")
vp = vp[vp.input == "rgb"].set_index(["dataset", "factor"]).eta2
vl = ["| датасет | класс | физический образец / исходный снимок | масштаб | im |", "|---|---|---|---|---|"]
vl.append(f"| Kylberg | {vp[('Kylberg','cls')]:.2f} | {vp[('Kylberg','src')]:.3f} (снимок a–d) | — | — |")
vl.append(f"| KTH-TIPS2-b | {vp[('KTH-TIPS2-b','cls')]:.2f} | {vp[('KTH-TIPS2-b','sid')]:.2f} (образец) | {vp[('KTH-TIPS2-b','scale')]:.3f} | {vp[('KTH-TIPS2-b','im')]:.3f} |")
vl.append(f"| DTD | {vp[('DTD','cls')]:.2f} | — | — | — |")
vl.append(f"| Leather | {vp[('Leather','cls')]:.2f} | — (кусок кожи неизвестен) | — | — |")

text = f"""# EDA: паспорт датасетов (Kylberg, KTH-TIPS2-b, DTD, Leather, PyAFBF)

Сгенерировано `sections/01_data/scripts/make_eda_report.py`; прогон 2026-10-21. Это закрытый результат этапа «данные»: на него опираются бейзлайны, устойчивость и дальнейшие эксперименты.
Основная задача — классификация; PyAFBF (синтетика, непрерывные метки) отложен под регрессию.

## 1. Сводка
{chr(10).join(ov)}

Файлы с `exclude = True` (DTD: 9 точных md5-дубликатов + 73 почти-копии val/test в train) в обучении и оценке не используются (`splits/baseline_audit/manifest.csv`).

Низкоуровневые статистики (подвыборка ≤ 1500 изображений на датасет, серый, 200×200):
{chr(10).join(sl)}

## 2. Паспорта

### Kylberg (`data/archive`, версия без поворотов)
- 28 классов × 160 PNG 576×576, градации серого; имена `класс-снимок-pNNN`: 4 исходных снимка (a–d) × 40 патчей на класс. Это не материалы, а «домашние» текстуры (ткани, зёрна, камни, стены).
- Яркость нормирована самим датасетом (среднее 126.97 ± 0.08), поэтому яркость сама по себе не отличает классы, но контраст/энтропия отличают: 4 простых признака дают 0.64 (случайный 0.036).
- Патчи одного снимка не пересекаются на уровне пикселей (медиана ближайшего расстояния 1.35 внутри снимка и 1.34 между снимками); наивный случайный CV завышает accuracy лишь на 0.2–0.8 п.п. Защита по снимку (a–d) — дешёвая страховка, не критичная.
- Условий съёмки (освещение, масштаб) в метках нет; снимок (a–d) из эмбеддинга на новых классах не предсказывается (0.247 при случайном 0.25).
- Для сравнения методов датасет слабо подходит: ручные признаки 0.99, CNN ≈ 1.0 (потолок).

### KTH-TIPS2-b (`data/KTH-TIPS2-b`, зеркало mayank-gubba, не официальный архив)
- 11 материалов × 4 физических образца × 108 кадров (9 масштабов × 12 `im`) = 4752 RGB PNG; 4519 кадров 200×200, 233 другого размера (ширина 71–291, высота 85–299; доля таких растёт с масштабом: 0.2% при scale 2 → 15% при scale 10).
- Образцы одного материала реально различаются (corduroy c ≈ 35 по яркости против ≈ 127 у a; wool d ≈ 65 против ≈ 118). В эмбеддинге физический образец объясняет 47% дисперсии, класс — 33%, масштаб и `im` — по ≈ 1%.
- Протокол: leave-one-sample-out по буквам a–d (обучение на 3 образцах каждого материала, тест на 4-м). Наивный случайный CV завышает accuracy на 15–18 п.п.
- **Структура `im` (данные, не документация):** сайт KTH недоступен (502), архивная копия закрыта для запросов. Высокочастотная текстура кадров делится на 3 группы по 4 кадра с общей геометрией — {{1,2,3,10}}, {{4,5,6,11}}, {{7,8,9,12}} (`pose_group`; две независимые кластеризации; ближайший по корреляции кадр лежит в своей группе в 51% против 27% случайно). Индекс освещения `illum_idx` — слабая гипотеза (периодичность контраста внутри троек). Прежнее допущение `(im−1)//3 = освещение` данными не поддерживается.
- Масштаб: центроид спектра растёт с 10.7 (scale 2) до 13.8 (scale 8) и затем выходит на плато (Spearman 0.20); условия (масштаб, `im`, образец) из эмбеддинга на новых материалах почти не предсказываются (масштаб 0.16 при случайном 0.11; `im` 0.11 при 0.08).

### DTD (`data/dtd/dtd`)
- 47 классов-атрибутов × 120 JPEG (RGB), меньшая сторона 231–778 px (медиана 425), большая до 900 (849 у неисключённых файлов), аспект медианно 1.18 (8.8% > 1.5); 10 официальных сплитов (по 40/40/40 на класс).
- Утечки в `split1`: 9 групп точных дубликатов и ещё 73 почти-копии val/test в train (все помечены `exclude`).
- Метки неоднозначны: у 15.9% изображений >1 атрибута (`labels_joint_anno.txt`: polka-dotted+dotted, lined+banded, banded+striped, stained/smeared/marbled+blotchy, braided+woven); доля неоднозначных изображений класса связана с трудностью класса (Spearman −0.54 с F1 CNN, 47 классов).
- Shortcut по яркости/контрасту почти отсутствует (4 простых признака 0.078 при случайном 0.021). Условия съёмки неизвестны («в дикой природе»).

### Leather (`data/leather`, Kaggle praveen2084; не из исходного плана)
- 6 классов × 600 JPEG (227×227 RGB; 2 файла 4608×3288): 5 типов дефектов + `non_defective`. Уникальных файлов 3054 (в `growth_marks` 286 из 600, в `non_defective` 370).
- У 3.5% снимков есть повёрнутая/отражённая/пере-кодированная копия в другом fold; группы — кластеры почти-копий (3027).
- **Сильный shortcut:** цвет (mean RGB, HSV) один даёт RF accuracy 0.97, освещение 0.84, mean+std 0.80; текстура поверх цвета ничего не добавляет. Класс, вероятно, определяется образцом кожи (куски неизвестны). Классы различаются по яркости (131 → 59) при низком контрасте (RMS ≈ 6.5). Метаданные JPEG у всех классов одинаковы.
- Эмбеддинг: класс объясняет лишь 10% дисперсии. Перенос внутри класса «тёмные → яркие» разрушает и ручные признаки (0.34–0.44), и CNN (0.23–0.39).

### PyAFBF (`data/pyafbf`, Kaggle frdricrichard; для будущей регрессии)
- 20000 синтетических 16-битных PNG 64×64 + `features.csv` (индекс Хёрста, длина и центр argmin, размах Хёрста); классов нет. Строка таблицы ↔ картинка подтверждена косвенно (Spearman индекса Хёрста и log-резкости −0.97). `Image.convert("L")` портит 16-бит — использовать `eda_utils.to_gray`.

## 3. Условия съёмки как возможный shortcut
Доля дисперсии эмбеддинга ResNet-50 (PCA-50, RGB), объяснённая фактором (η²):
{chr(10).join(vl)}

Завышение accuracy наивным случайным CV относительно честного протокола:
{chr(10).join(il)}

## 4. Протокол разбиений и аудит утечек
- Единый манифест `splits/baseline_audit/manifest.csv`: Kylberg и KTH — leave-one-fold-out по a–d (4 fold) и фиксированный сплит a,b / c / d; Leather — StratifiedGroupKFold(5) по кластерам почти-копий; DTD — официальный split1.
- Аудит (`sections/01_data/scripts/leakage_check.py`): md5, почти-копии с учётом поворотов/отражений (дескриптор без освещения, порог откалиброван на искусственных копиях), отдельная проверка сдвигов у Leather. Kylberg и KTH — утечек нет; DTD и Leather исправлены. Не ловятся сдвинутые/обрезанные копии (проверено только для Leather).

## 5. Что подтверждено, а что нет
Подтверждено: структура и баланс всех датасетов (в том числе целостность KTH-зеркала по манифесту и git-хешам), отсутствие утечек между фолдами после правок, KTH: образцы принципиально различаются, Leather: shortcut по цвету/освещению, DTD: неоднозначность меток.
Не подтверждено / оставлено как гипотеза: соответствие `im` освещению и позе (только данные-управляемая гипотеза); исходные куски кожи Leather; независимая сверка KTH-зеркала с официальным архивом; условия съёмки DTD.

## 6. Где что лежит
`splits/baseline_audit/manifest.csv`, `splits/baseline_audit/near_dup.csv` · `sections/01_data/scripts/build_manifest.py`, `leakage_check.py`, `conditions_eda.py`, `shortcut_check.py`, `make_eda_report.py` · `sections/01_data/reference/01_eda_textures.ipynb` (инвентаризация, статистики, примеры) ·
`reports/data_audit/conditions/`, `reports/data_audit/leakage/`, `reports/data_audit/shortcut/`, `reports/data_audit/figures/` (рис. 01–11, 14, 20, 21 — EDA).
"""
(R / "EDA_REPORT.md").write_text(text)
print("written", R / "EDA_REPORT.md", len(text), "chars")
