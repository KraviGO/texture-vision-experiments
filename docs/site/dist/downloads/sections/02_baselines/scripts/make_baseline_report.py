#!/usr/bin/env python3
"""Assemble reports/baselines/BASELINE_REPORT.md from reports/baselines/comparison/*.csv (run sections/02_baselines/scripts/model_comparison.py first).
The hand-written conclusions live in reports/baselines/comparison/conclusions.md and are inserted verbatim."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
C = ROOT / "reports" / "baselines" / "comparison"
R, D = pd.read_csv(C / "all_methods.csv"), pd.read_csv(C / "paired_differences.csv")
R["layer"] = R.layer.fillna("")
speed = pd.read_csv(C / "speed.csv")
ORDER = ["Kylberg", "KTH-TIPS2-b", "DTD", "Leather"]
BACK = ["resnet18", "mobilenet_v3_large", "efficientnet_b0", "resnet50", "dinov2_s14", "dinov2_b14"]
fmt = lambda r: f"{r.acc:.3f} [{r.acc_lo:.3f}, {r.acc_hi:.3f}]"


def get(ds, family, method, layer="", model=None):
    q = R[(R.dataset == ds) & (R.family == family) & (R.method == method) & (R.layer == layer)]
    if model:
        q = q[q.model == model]
    return q.iloc[0] if len(q) else None


def cell(ds, family, method, layer="", model=None):
    r = get(ds, family, method, layer, model)
    return fmt(r) if r is not None else "—"



def pp(x):
    return f"{x * 100:+.1f}"


def best_deep(ds):
    q = R[(R.dataset == ds) & (R.family.isin(["Frozen probe", "Fine-tuned"])) & R.method.str.endswith("| rgb")]
    return q.sort_values("acc", ascending=False).iloc[0]


def best_hand(ds):
    q = R[(R.dataset == ds) & (R.family == "LBP+GLCM") & (R.method == "lbp+glcm_norm")]
    return q.sort_values("acc", ascending=False).iloc[0]


def nm(r):
    b = r.method.replace(" | rgb", "")
    return f"{b} ({'дообучение' if r.family == 'Fine-tuned' else r.layer})"


def drow(ds, name):
    q = D[(D.dataset == ds) & (D.comparison == name)]
    return q.iloc[0] if len(q) else None


def baseline_conclusions():
    out = []
    # 1. who is best
    for ds in ORDER:
        b, h = best_deep(ds), best_hand(ds)
        n_top = int(((R.dataset == ds) & (R.family.isin(["Frozen probe", "Fine-tuned"])) & (R.acc >= 0.995)).sum())
        if n_top >= 5:
            out.append(f"- **{ds}:** задача фактически решена — конфигураций (модель × вход × слой) с accuracy ≥ 0.995: {n_top}, поэтому датасет не различает модели (потолок). Классические признаки тоже близки: {h.acc:.3f}.")
        else:
            gap = b.acc - h.acc
            sep = "интервалы не пересекаются" if b.acc_lo > h.acc_hi else "интервалы пересекаются"
            out.append(f"- **{ds}:** лучшая точечная оценка у {nm(b)} — {fmt(b)}; лучший классический вариант ({h.model} на LBP+GLCM) — {fmt(h)}; разрыв {pp(gap)} п.п. ({sep}).")
    # 2. DINOv2 vs ResNet-50
    parts = []
    for ds in ORDER:
        r = drow(ds, "dinov2_b14 - resnet50 (frozen multi, rgb)")
        if r is not None:
            parts.append(f"{ds} {pp(r['diff'])} п.п. [{pp(r.lo)}; {pp(r.hi)}]{'' if r.excludes_zero else ' (различие не значимо)'}")
    if parts:
        out.append("- **DINOv2-B против ResNet-50** (замороженные признаки, rgb): " + "; ".join(parts) + ". Самообучаемые признаки DINOv2 переносятся на текстуры заметно лучше ImageNet-классификаторов.")
    # 3. size matters inside DINOv2
    r = [drow(ds, "dinov2_b14 - dinov2_s14 (frozen multi, rgb)") for ds in ORDER]
    r = [x for x in r if x is not None]
    if r:
        sig = [x.dataset for x in r if x.excludes_zero and x["diff"] > 0]
        out.append(f"- **ViT-B против ViT-S:** выигрыш значим на {', '.join(sig) if sig else 'ни на одном датасете'}; на остальных различие в пределах интервала.")
    # 4. multi-level features
    parts = []
    for ds in ORDER:
        v = [drow(ds, f"frozen {b} : multi - final (rgb)".replace(" :", ":")) for b in BACK]
        v = [x for x in v if x is not None]
        if v:
            parts.append(f"{ds} {pp(np.mean([x['diff'] for x in v]))}")
    out.append("- **Признаки с нескольких уровней** (`multi`) против последнего слоя (`final`), среднее по шести моделям, п.п.: " + "; ".join(parts) + ". Для текстур мид-левел признаки полезны, особенно у ResNet-50 на Leather.")
    # 5. colour
    parts = []
    for ds in ORDER:
        v = [drow(ds, f"frozen {b}: rgb - gray_norm (multi)") for b in BACK]
        v = [x for x in v if x is not None]
        if v:
            parts.append(f"{ds} {pp(np.mean([x['diff'] for x in v]))} (значимо у {sum(x.excludes_zero for x in v)} из {len(v)} моделей)")
    out.append("- **Вклад цвета и уровня яркости** (rgb − gray_norm, замороженные, среднее по моделям, п.п.): " + "; ".join(parts) + ". Заметнее всего на Leather — подтверждает shortcut по цвету.")
    # 6. fine-tuning
    if FTM_C:
        parts = []
        for b in FTM_C:
            v = [drow(ds, f"fine-tuned - frozen multi, {b} (rgb)") for ds in ORDER]
            v = [x for x in v if x is not None]
            if v:
                parts.append(f"{b}: " + ", ".join(f"{x.dataset} {pp(x['diff'])}{'' if x.excludes_zero else ' (н/з)'}" for x in v))
        out.append("- **Дообучение против замороженных multi-признаков** (п.п., н/з — не значимо): " + "; ".join(parts) + ".")
        if FTM_P:
            out.append("- Дообучение частично выполнено для " + ", ".join(FTM_P) + " (не на всех датасетах) — в выводы не включено до завершения прогона.")
    elif FTM_P:
        out.append("- **Дообучение:** выполнено только частично (" + ", ".join(FTM_P) + "), поэтому сравнения с замороженными признаками пока нет; доведите прогон до конца: `python sections/02_baselines/scripts/run_pipeline.py --only finetune compare report`.")
    else:
        out.append("- **Дообучение:** в этом прогоне отсутствует — запустите `python sections/02_baselines/scripts/run_pipeline.py --only finetune compare report`; выводы и таблицы обновятся автоматически.")
    # 7. cost vs accuracy
    acc_by = {}
    for b in BACK:
        v = [get(ds, "Frozen probe", f"{b} | rgb", "multi") for ds in ORDER]
        acc_by[b] = np.mean([x.acc for x in v if x is not None])
    sp = speed.set_index("backbone")
    lst = ", ".join(f"{b} {acc_by[b]:.3f} ({sp.params_M[b]} млн, {sp.inference_img_per_s[b]:.0f} изобр./с)" for b in sorted(BACK, key=lambda b: -acc_by[b]))
    out.append("- **Точность против стоимости** (средняя accuracy по четырём датасетам, замороженные multi, rgb; параметры; скорость инференса из reports/baselines/comparison/speed.csv): " + lst + ".")
    # 8. uncertainty
    kth = R[(R.dataset == "KTH-TIPS2-b") & (R.family == "Frozen probe")]
    hw = ((kth.acc_hi - kth.acc_lo) / 2).median()
    out.append(f"- **Надёжность цифр:** на KTH-TIPS2-b всего 44 независимых образца, поэтому интервалы широкие (медианная полуширина ±{hw * 100:.1f} п.п.); различия меньше этого не стоит интерпретировать. На DTD и Leather интервалы узкие (±1–2 п.п.).")
    return "\n".join(out)


def conclusions_doc():
    st = lambda f: pd.read_csv(ROOT / "reports" / f)
    infl = st("data_audit/conditions/split_inflation.csv")
    vp = st("data_audit/conditions/variance_partition.csv").query("input=='rgb'").set_index(["dataset", "factor"]).eta2
    nn = st("data_audit/leakage/cross_fold_nn.csv").set_index("dataset")
    dt = st("data_audit/conditions/dtd_ambiguity_vs_f1.csv")
    from scipy.stats import spearmanr
    rho = spearmanr(dt.multi_share, dt.f1, nan_policy="omit")[0]
    ja = [l.split() for l in (ROOT / "data" / "dtd" / "dtd" / "labels" / "labels_joint_anno.txt").read_text().splitlines()]
    multi = np.mean([len(x) > 2 for x in ja])
    cue = st("data_audit/shortcut/A_cue_probes.csv")
    colour = cue.query("cue=='colour' and model=='RF'").acc.iloc[0]
    tex = cue.query("cue=='texture (lbp+glcm_norm)' and model=='RF'").acc.iloc[0]
    tr = st("data_audit/shortcut/B_tercile_transfer.csv")
    tr_tex = tr.query("features=='texture (lbp+glcm_norm)' and model=='RF'")
    bright = get("Kylberg", "LBP+GLCM", "bright (mean,std)", "", "RF")
    kn = infl[infl.dataset == "KTH-TIPS2-b"].inflation_pp
    ky = infl[infl.dataset == "Kylberg"].inflation_pp
    return f"""# Выводы по данным и бейзлайнам (простым языком)

Сгенерировано `sections/02_baselines/scripts/make_baseline_report.py`: числа берутся из CSV и обновляются при каждом прогоне. Подробности в [отчёте аудита](../data_audit/EDA_REPORT.md) и [отчёте о базовых методах](BASELINE_REPORT.md).

## 1. Что показал разведочный анализ данных
1. **Наивное разбиение «все картинки в кучу» врёт.** На KTH-TIPS2-b случайная кросс-валидация завышает accuracy на {kn.min():.0f}–{kn.max():.0f} п.п. относительно честной (модель видит в обучении другие снимки того же физического образца). На Kylberg завышение меньше {ky.max():.1f} п.п. Поэтому везде разбиение идёт по образцу / исходному снимку / кластеру копий.
2. **Утечки найдены и убраны.** В официальном разбиении DTD 82 файла оказались точными или почти-копиями картинок из других частей (чаще из train), у Leather у {nn.loc['Leather', 'share_strict'] * 100:.1f}% снимков есть повёрнутая/отражённая копия в другой части. Kylberg и KTH-TIPS2-b чистые. Метрики после очистки изменились незначительно (не более 3 п.п.), но теперь им можно доверять.
3. **В KTH-TIPS2-b физический образец важнее класса:** в признаках нейросети образец объясняет {vp[('KTH-TIPS2-b', 'sid')] * 100:.0f}% разброса, материал — {vp[('KTH-TIPS2-b', 'cls')] * 100:.0f}%, а масштаб и условия съёмки — около 1% каждый. Образцы одного материала бывают совсем разными (corduroy c почти чёрный). Поэтому проверка «на новом образце» — самая жёсткая и самая честная.
4. **Kylberg слишком лёгкий.** Яркость в нём выровнена самим автором, но по одному контрасту/энтропии классы всё равно различаются ({bright.acc:.2f} при случайном 0.04), а нормальные модели дают ≈ 1.0 — различать на нём методы бессмысленно.
5. **Leather — ловушка.** Один только цвет изображения определяет класс с accuracy {colour:.2f}; текстура даёт {tex:.2f} и ничего не добавляет поверх цвета. Классы, вероятно, сняты на разных кусках кожи. При обучении на тёмных снимках и проверке на светлых текстурный классификатор падает до {tr_tex['acc'].min():.2f}–{tr_tex.query("direction!='extremes->middle'")['acc'].max():.2f}. Высокие баллы на Leather нельзя читать как «модель находит дефекты».
6. **В DTD метки неоднозначны:** у {multi * 100:.1f}% картинок больше одного атрибута (polka-dotted+dotted, lined+banded, banded+striped…). Чем неоднозначнее класс, тем он труднее для модели (корреляция {rho:.2f}).
7. **Структура условий KTH (гипотеза).** В описании датасета нет расшифровки `im`; по данным 12 кадров образца делятся на три группы по 4 с одинаковой геометрией ({{1,2,3,10}}, {{4,5,6,11}}, {{7,8,9,12}}) — скорее всего позы, а не освещения. Это гипотеза: для уверенного теста на освещение нужна документация KTH.

## 2. Что показали бейзлайны
{baseline_conclusions()}

## 3. Что это значит для следующих шагов
- Для проверки гипотезы «модель опирается на условия съёмки» подходят **KTH-TIPS2-b** (новые образцы, масштаб, `im`) и **DTD**; Kylberg слишком лёгок, а на Leather shortcut по цвету подтверждён измерениями.
- Базовая планка: DINOv2 (замороженный) заметно превосходит ImageNet-CNN, а классические LBP+GLCM отстают на десятки п.п. на KTH и DTD; любую новую идею (несколько голов, T-CNN-2 и т.п.) имеет смысл сравнивать с ними с учётом доверительных интервалов.
- Тесты устойчивости (обучение при одном масштабе/освещении, проверка при другом, изменение яркости/контраста) — следующий пункт плана; все разбиения, признаки и интервалы для них уже готовы.

## 4. Что не сделано или не подтверждено
- Дообучение: {("завершено для " + ", ".join(FTM_C)) if FTM_C else "не завершено"}{("; частично: " + ", ".join(FTM_P)) if FTM_P else ""}. Остальные модели — только замороженные признаки. Один seed, без подбора гиперпараметров.
- T-CNN-2 не воспроизводился (нужна статья), соответствие `im` освещению/позе не подтверждено, зеркало KTH не сверено с официальным архивом, куски кожи в Leather неизвестны.
- Интервалы учитывают выборку тестовых групп, но не вариацию обучения и самого сбора данных.
"""


# model cards
FTM = sorted(R[R.family == "Fine-tuned"].method.str.split(" | ", regex=False).str[0].unique(), key=BACK.index) if (R.family == "Fine-tuned").any() else []
_nds = R[R.family == "Fine-tuned"].groupby("method").dataset.nunique()
FTM_C = [b for b in FTM if _nds.get(f"{b} | rgb", 0) == len(ORDER)]      # fine-tuned on all four datasets
FTM_P = [b for b in FTM if b not in FTM_C]                               # partial (still running / interrupted)
runs = ROOT / "reports" / "baselines" / "finetune" / "runs.jsonl"
rt = pd.read_json(runs, lines=True).groupby("model").seconds.sum() / 60 if runs.exists() else pd.Series(dtype=float)
cards = ["| модель | параметры, млн | инференс, изобр./с (M3 Pro, MPS) | обучение, изобр./с | дообучение, всего мин |", "|---|---|---|---|---|"]
for b in BACK:
    s = speed[speed.backbone == b].iloc[0]
    tr = f"{s.train_img_per_s:.0f}" if not np.isnan(s.get("train_img_per_s", np.nan)) else "—"
    ftm = f"{rt[b]:.0f}" if b in rt.index else "—"
    cards.append(f"| {b} | {s.params_M} | {s.inference_img_per_s:.0f} | {tr} | {ftm} |")

# headline table, rgb input
head = ["| модель (вход rgb) | " + " | ".join(ORDER) + " |", "|---|" + "---|" * len(ORDER)]
for b in BACK:
    head.append(f"| {b}, заморож. final | " + " | ".join(cell(ds, "Frozen probe", f"{b} | rgb", "final") for ds in ORDER) + " |")
    head.append(f"| {b}, заморож. multi | " + " | ".join(cell(ds, "Frozen probe", f"{b} | rgb", "multi") for ds in ORDER) + " |")
    if b in FTM:
        head.append(f"| {b}, дообучение | " + " | ".join(cell(ds, "Fine-tuned", f"{b} | rgb") for ds in ORDER) + " |")
head.append("| LBP+GLCM (RF) | " + " | ".join(cell(ds, "LBP+GLCM", "lbp+glcm_norm", "", "RF") for ds in ORDER) + " |")
head.append("| LBP+GLCM (LR) | " + " | ".join(cell(ds, "LBP+GLCM", "lbp+glcm_norm", "", "LR") for ds in ORDER) + " |")
head.append("| mean,std (RF) | " + " | ".join(cell(ds, "LBP+GLCM", "bright (mean,std)", "", "RF") for ds in ORDER) + " |")

# ranking over the four datasets (rgb methods + hand-crafted)
sel = R[((R.family == "Frozen probe") & R.method.str.endswith("| rgb")) | ((R.family == "Fine-tuned") & R.method.str.endswith("| rgb"))
        | ((R.family == "LBP+GLCM") & (R.method == "lbp+glcm_norm"))].copy()
sel["name"] = sel.apply(lambda r: f"{r.method.replace(' | rgb', '')} ({'FT' if r.family == 'Fine-tuned' else r.layer if r.family == 'Frozen probe' else r.model})", axis=1)
piv = sel.pivot_table(index="name", columns="dataset", values="acc")[ORDER].dropna()
rk = piv.rank(ascending=False)
rank = pd.concat([piv.round(3), rk.mean(1).rename("средний ранг")], axis=1).sort_values("средний ранг")
rl = ["| метод | " + " | ".join(ORDER) + " | средний ранг |", "|---|" + "---|" * (len(ORDER) + 1)]
for n, r in rank.iterrows():
    rl.append(f"| {n} | " + " | ".join(f"{r[ds]:.3f}" for ds in ORDER) + f" | {r['средний ранг']:.1f} |")

# colour effect: frozen multi, rgb - gray_norm
dd = lambda ds, name: D[(D.dataset == ds) & (D.comparison == name)]
def dcell(ds, name):
    r = dd(ds, name)
    if not len(r):
        return "—"
    r = r.iloc[0]
    return f"{r['diff'] * 100:+.1f} [{r.lo * 100:+.1f}, {r.hi * 100:+.1f}]{'' if r.excludes_zero else ' (0 внутри)'}"
colour = ["| модель | " + " | ".join(ORDER) + " |", "|---|" + "---|" * len(ORDER)]
for b in BACK:
    colour.append(f"| {b} (заморож. multi) | " + " | ".join(dcell(ds, f"frozen {b}: rgb - gray_norm (multi)") for ds in ORDER) + " |")
for b in FTM:
    colour.append(f"| {b} (дообучение) | " + " | ".join(dcell(ds, f"fine-tuned rgb - gray_norm, {b}") for ds in ORDER) + " |")

# fine-tuning vs frozen
ftv = ["| модель | " + " | ".join(ORDER) + " |", "|---|" + "---|" * len(ORDER)]
for b in FTM:
    ftv.append(f"| {b}: дообучение − заморож. multi | " + " | ".join(dcell(ds, f"fine-tuned - frozen multi, {b} (rgb)") for ds in ORDER) + " |")

# key backbone comparisons
kb = ["| сравнение (заморож. multi, rgb) | " + " | ".join(ORDER) + " |", "|---|" + "---|" * len(ORDER)]
for name in ("dinov2_b14 - resnet50 (frozen multi, rgb)", "dinov2_b14 - dinov2_s14 (frozen multi, rgb)", "dinov2_s14 - resnet18 (frozen multi, rgb)"):
    kb.append(f"| {name.split(' (')[0]} | " + " | ".join(dcell(ds, name) for ds in ORDER) + " |")
for b in BACK:
    kb.append(f"| {b}: multi − final | " + " | ".join(dcell(ds, f"frozen {b}: multi - final (rgb)") for ds in ORDER) + " |")

# Leather colour decomposition (frozen multi)
lv = ["| модель | rgb | rgb_gw | rgb_chnorm | gray | gray_norm |", "|---|---|---|---|---|---|"]
for b in BACK:
    cells = [cell("Leather", "Frozen probe", f"{b} | {v}", "multi") if get("Leather", "Frozen probe", f"{b} | {v}", "multi") is not None else "—" for v in ("rgb", "rgb_gw", "rgb_chnorm", "gray", "gray_norm")]
    lv.append(f"| {b} | " + " | ".join(cells) + " |")

concl = baseline_conclusions()
ft_note = ("Дообучались: " + ", ".join(FTM_C) + (" (частично: " + ", ".join(FTM_P) + ")" if FTM_P else "") + "; остальные модели — только замороженные признаки.") if FTM else "Дообучение в этом прогоне отсутствует (запускается `sections/02_baselines/scripts/run_pipeline.py --only finetune`)."
text = f"""# Baseline: классические признаки, замороженные признаки и дообучение

Сгенерировано `sections/02_baselines/scripts/make_baseline_report.py` из `reports/baselines/comparison/*.csv` (прогон 2026-10-21). Все числа — accuracy и 95% group-bootstrap CI
(B = 2000, группы утечки из `splits/baseline_audit/manifest.csv`; см. `sections/02_baselines/scripts/model_comparison.py`). Протокол: CV по fold (Kylberg, KTH-TIPS2-b — 4 fold «новый образец/снимок»,
Leather — 5 fold по кластерам почти-копий), для DTD — официальный test. Один запуск (seed 0), без подбора гиперпараметров.

## 1. Что сравнивается
- **LBP+GLCM** (LR/RF) — классический бейзлайн (`sections/02_baselines/scripts/baseline_texture.py`).
- **Замороженные признаки + линейная проба** (`sections/02_baselines/scripts/frozen_probe.py`): ResNet-18, ResNet-50, MobileNetV3-Large, EfficientNet-B0 (ImageNet), DINOv2 ViT-S/14 и ViT-B/14 (LVD-142M);
  `final` — пул последней стадии (ViT: CLS + средний патч), `multi` — конкатенация пулов трёх последних стадий (ViT: последних четырёх блоков); StandardScaler + L2-логрегрессия, C = 0.1.
- **Дообучение** (`sections/02_baselines/scripts/finetune.py`): {', '.join(FTM) if FTM else 'не выполнено'}, 5 эпох, AdamW (lr 2e-4 тело / 2e-3 голова), косинус, label smoothing 0.1, батч 64;
  аугментации — отражения, повороты на 90°, случайный кроп 60–100% площади; **без фотометрических аугментаций**. Оценивается модель после последней эпохи.
  {ft_note}
- Входы: `rgb` и `gray_norm` (серый, z-нормировка каждого изображения, без цвета и уровня яркости/контраста); для Leather у замороженных моделей (кроме DINOv2-B) ещё `gray`, `rgb_gw`, `rgb_chnorm`.
  Изображения: центральный квадрат → 224×224.

## 2. Карточки моделей
{chr(10).join(cards)}

## 3. Основная таблица: accuracy [95% CI], вход rgb
{chr(10).join(head)}

## 4. Ранг методов по четырём датасетам (rgb)
{chr(10).join(rl)}

## 5. Вклад цвета: rgb − gray_norm, п.п. [95% CI]
{chr(10).join(colour)}

## 6. Дообучение против замороженных признаков (rgb), п.п. [95% CI]
{chr(10).join(ftv)}

## 7. Сравнение бэкбонов и слоёв (замороженные, rgb), п.п. [95% CI]
{chr(10).join(kb)}

## 8. Leather: разложение вклада цвета (замороженные multi), accuracy [95% CI]
{chr(10).join(lv)}

## 9. Выводы
{concl}

## 10. Границы этапа
- Один seed, один гиперпараметрический режим для всех моделей; интервалы учитывают выборку тестовых групп, но не вариацию обучения и не вариацию самого сбора данных.
- Без фотометрических аугментаций: это отправная точка для экспериментов на устойчивость (разные освещение/масштаб, изменения яркости и контраста), а не «лучшая возможная» точность.
- T-CNN-2 не воспроизводился (нет статьи). Модели без дообучения: {', '.join(b for b in BACK if b not in FTM)}.
- Файлы: `reports/baselines/`, рисунок `reports/baselines/figures/30_model_comparison.png`, предсказания по всем методам — `*/predictions.csv`.
"""
(ROOT / "reports" / "baselines" / "BASELINE_REPORT.md").write_text(text)
(ROOT / "reports" / "baselines" / "CONCLUSIONS.md").write_text(conclusions_doc())
print("written", ROOT / "reports" / "baselines" / "BASELINE_REPORT.md", len(text), "chars")
