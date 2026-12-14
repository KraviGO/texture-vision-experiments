# %% [markdown]
# # EDA: Kylberg, KTH-TIPS2-b, DTD, Leather (+ PyAFBF отдельно)
# Цель: понять состав, баланс, условия съёмки и статистики трёх датасетов текстур
# до обучения моделей (группы для разбиений без утечек, различия датасетов по яркости/контрасту/резкости).
# Данные скачиваются `sections/01_data/scripts/download_data.py` (Leather и PyAFBF добавлены вручную с Kaggle).
# Текущая задача — **классификация**: Kylberg, KTH-TIPS2-b, DTD, Leather участвуют во всех классовых разделах.
# PyAFBF (синтетика, непрерывные метки, классов нет) — отдельный раздел для будущей регрессии, в классовые сравнения не входит.

# %%
import os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt, seaborn as sns
from IPython.display import Image as ShowImage, display
warnings.filterwarnings("ignore")
ROOT = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "requirements.txt").is_file() and (p / "sections").is_dir())
sys.path.insert(0, str(ROOT / "shared" / "src"))
import eda_utils as eu

DATA, REP, FIG = ROOT / "data", ROOT / "reports" / "data_audit", ROOT / "reports" / "data_audit" / "figures"
OFF = REP / "offline"   # метаданные и статистики, сохранённые `sections/01_data/scripts/make_offline_cache.py`
# Режим БЕЗ датасетов: включается сам, если папки data/ нет (или принудительно: EDA_OFFLINE=1). Вместо чтения картинок берутся
# уже посчитанные значения (reports/data_audit/offline/*.csv, reports/data_audit/image_stats_all.csv, рисунки reports/data_audit/figures), файлы в reports не перезаписываются.
OFFLINE = os.environ.get("EDA_OFFLINE") == "1" or not any((DATA / n).exists() for n in ("archive", "kylberg", "KTH-TIPS2-b", "dtd", "leather"))
print("Режим:", "OFFLINE (посчитанные значения, датасеты не нужны)" if OFFLINE else "ONLINE (считаем по картинкам из data/)")
if not OFFLINE: FIG.mkdir(parents=True, exist_ok=True)
N_STATS = 1500          # макс. число изображений на датасет для тяжёлых статистик
STAT_SIZE = (200, 200)  # единый размер для сравнимости резкости/энтропии
SEED = 0
rng = np.random.default_rng(SEED)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 100

def savefig(name):
    plt.tight_layout()
    if not OFFLINE: plt.savefig(FIG / f"{name}.png", dpi=130, bbox_inches="tight")
    plt.show()

def show_saved(name):
    """Рисунок, построенный по картинкам (в режиме OFFLINE берём готовый файл из reports/data_audit/figures)."""
    path = FIG / f"{name}.png"
    if path.is_file():
        display(ShowImage(filename=str(path)))
    else:
        print(f"Рисунок {name} доступен после прогона с исходными изображениями.")

# %% [markdown]
# ## 1. Загрузка метаданных (по именам файлов / структуре папок)

# %%
def first_existing(*names):
    """Папки после скачивания могут называться по-разному (Kaggle: archive/, KTH_TIPS/)."""
    for n in names:
        if (DATA / n).exists() and any((DATA / n).rglob("*.*")):
            return DATA / n
    return DATA / names[0]

if OFFLINE:
    KTH_NAME = "KTH-TIPS2-b"
    meta = {k: pd.read_csv(OFF / f"meta_{k}.csv") for k in ("Kylberg", KTH_NAME, "DTD", "Leather") if (OFF / f"meta_{k}.csv").exists()}
    assert meta, "Нет ни данных, ни reports/data_audit/offline/: возьмите архив целиком или запустите sections/01_data/scripts/make_offline_cache.py там, где есть data/"
else:
    KYL_DIR = first_existing("kylberg", "archive")
    KTH_DIR = first_existing("KTH-TIPS2-b", "kth_tips2b", "KTH_TIPS", "kth_tips")  # KTH-TIPS2-b первым: в нём есть образцы
    KTH_NAME = "KTH-TIPS2-b" if "2" in KTH_DIR.name else "KTH-TIPS"
    print("Kylberg:", KYL_DIR.name, "| KTH:", KTH_DIR.name)
    meta = {
        "Kylberg": eu.kylberg_meta(KYL_DIR),
        KTH_NAME: eu.kth_meta(KTH_DIR),
        "DTD": eu.dtd_meta(DATA / "dtd"),
        "Leather": eu.leather_meta(DATA / "leather") if (DATA / "leather").exists() else pd.DataFrame(),
    }
    meta = {k: v for k, v in meta.items() if len(v)}
    assert meta, "Нет данных: запустите python sections/01_data/scripts/download_data.py"
summary = pd.DataFrame({
    k: dict(images=len(v), classes=v.cls.nunique(),
            min_per_class=v.cls.value_counts().min(), max_per_class=v.cls.value_counts().max())
    for k, v in meta.items()}).T
summary

# %% [markdown]
# ## 2. Размеры, режимы, форматы файлов

# %%
size_rows = []
for k, v in meta.items():
    s = v.sample(min(len(v), 400), random_state=SEED)
    if OFFLINE:   # размеры и режимы уже записаны в meta (sections/01_data/scripts/make_offline_cache.py)
        size_rows += [dict(dataset=k, w=r.width, h=r.height, mode=r.mode) for r in s.itertuples()]
        continue
    from PIL import Image
    for p in s.path:
        with Image.open(p) as im:
            size_rows.append(dict(dataset=k, w=im.size[0], h=im.size[1], mode=im.mode))
sz = pd.DataFrame(size_rows)
display(sz.groupby("dataset").agg(w_min=("w", "min"), w_max=("w", "max"), h_min=("h", "min"),
                                   h_max=("h", "max"), modes=("mode", lambda x: dict(x.value_counts()))))
fig, ax = plt.subplots(figsize=(6, 4))
sns.scatterplot(data=sz.drop_duplicates(["dataset", "w", "h"]), x="w", y="h", hue="dataset", s=60, ax=ax)
ax.set_title("Размеры изображений (уникальные пары w×h)"); savefig("01_image_sizes")

# %% [markdown]
# ## 3. Баланс классов

# %%
fig, axes = plt.subplots(1, len(meta), figsize=(5.5 * len(meta), 5))
axes = np.atleast_1d(axes)
for ax, (k, v) in zip(axes, meta.items()):
    vc = v.cls.value_counts().sort_values()
    ax.barh(vc.index, vc.values, color="#4C78A8"); ax.set_title(f"{k}: {len(vc)} классов")
    ax.tick_params(axis="y", labelsize=7); ax.set_xlabel("изображений")
savefig("02_class_balance")

# %% [markdown]
# ## 4. Примеры изображений (по одному на класс)

# %%
def grid(df, name, n_cols=8, n_max=48, tile=(128, 128)):
    cls = sorted(df.cls.unique())[:n_max]
    n_rows = int(np.ceil(len(cls) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.7 * n_cols, 1.85 * n_rows))
    for a in np.ravel(axes): a.axis("off")
    for a, c in zip(np.ravel(axes), cls):
        r = df[df.cls == c].sample(1, random_state=SEED).iloc[0]
        a.imshow(eu.load_gray(r.path, tile), cmap="gray", vmin=0, vmax=255)
        a.set_title(c[:14], fontsize=7)
    fig.suptitle(name, y=1.0); savefig(f"03_examples_{name}")

if OFFLINE:
    print("Примеры исходных изображений доступны по ссылкам в паспорте датасетов.")
else:
    for k, v in meta.items():
        grid(v, k.replace(" ", "_"))

# %% [markdown]
# ## 5. Статистики изображений
# Считаем по стратифицированной подвыборке (≤ `N_STATS` на датасет), всё в градациях серого и на едином размере.
# - `mean`, `std` — яркость и RMS-контраст; `contrast_rng` = p99 − p1
# - `lap_var` — дисперсия лапласиана (резкость/«мелкозернистость»)
# - `entropy` — энтропия гистограммы; `aniso` — анизотропия ориентации градиентов (0 — изотропно, 1 — одно направление)

# %%
if OFFLINE:   # те же статистики, что считал онлайн-прогон (≤ N_STATS на датасет): reports/data_audit/image_stats_all.csv
    _all = pd.read_csv(REP / "image_stats_all.csv")
    _int = ["patch", "rot", "scale", "im", "pose_group", "illum_idx"]
    stats = {}
    for k in meta:
        d = _all[_all.dataset == k].dropna(axis=1, how="all").reset_index(drop=True)
        stats[k] = d.astype({c: int for c in _int if c in d})
else:
    stats = {k: eu.compute_stats(v, n_max=N_STATS, seed=SEED, size=STAT_SIZE) for k, v in meta.items()}
allst = pd.concat([d.assign(dataset=k) for k, d in stats.items()], ignore_index=True)
cols = ["mean", "std", "contrast_rng", "entropy", "lap_var", "aniso"]
tbl = allst.groupby("dataset")[cols].agg(["mean", "std"]).round(2)
if not OFFLINE: tbl.to_csv(REP / "stats_by_dataset.csv")
tbl

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 7))
for ax, c in zip(axes.ravel(), cols):
    d = allst[c] if c != "lap_var" else np.log10(allst[c] + 1)
    sns.kdeplot(data=allst.assign(v=d), x="v", hue="dataset", fill=True, common_norm=False, alpha=.25, ax=ax)
    ax.set_xlabel(c if c != "lap_var" else "log10(1+lap_var)")
fig.suptitle("Распределения статистик изображений по датасетам"); savefig("04_stats_kde")

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (x, y) in zip(axes, [("mean", "std"), ("mean", "entropy"), ("std", "aniso")]):
    sns.scatterplot(data=allst, x=x, y=y, hue="dataset", s=12, alpha=.5, ax=ax)
savefig("05_stats_scatter")

# %% [markdown]
# ### Средняя гистограмма яркости

# %%
if OFFLINE:   # нужны сами пиксели — берём готовый рисунок из онлайн-прогона
    show_saved("06_mean_histograms")
else:
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, v in meta.items():
        s = v.sample(min(len(v), 300), random_state=SEED)
        h = np.zeros(256)
        for p in s.path:
            h += np.bincount(eu.load_gray(p, STAT_SIZE).ravel(), minlength=256)
        ax.plot(h / h.sum(), label=k)
    ax.set_xlabel("уровень серого"); ax.set_ylabel("доля пикселей"); ax.legend(); ax.set_title("Средняя гистограмма яркости")
    savefig("06_mean_histograms")

# %% [markdown]
# ## 6. Какие классы различаются по низкоуровневым статистикам
# Если классы почти полностью разделяются по яркости/контрасту, модель может учить их, а не структуру текстуры
# (shortcut-риск из гипотезы работы). Оценка: 5-fold accuracy логистической регрессии только на 4 простых признаках
# (`mean`, `std`, `contrast_rng`, `entropy`) против случайного уровня. `acc_random_cv` — обычный CV (возможна утечка через образец);
# `acc_grouped_cv` — обучение на 3 образцах (KTH) / 3 исходных снимках (Kylberg), тест на 4-м; Leather — группы по md5; DTD — нет (NaN).

# %%
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
rows = []
for k, d in stats.items():
    X = d[["mean", "std", "contrast_rng", "entropy"]].values
    y = d.cls.to_numpy()    # to_numpy: pandas>=3 с pyarrow отдаёт Arrow-строки, которые sklearn не индексирует
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    acc_rand = cross_val_score(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED)).mean()
    # честный протокол: KTH/Kylberg — обучение на 3 образцах/исходных снимках (a–d), тест на 4-м;
    # Leather — GroupKFold по md5 (точные дубликаты не попадают в train и test одновременно); DTD — обычный CV
    g, n_f = None, 0
    if "fold_group" in d and d.fold_group.nunique() > 1:
        g, n_f = d.fold_group.to_numpy(), min(4, d.fold_group.nunique())
    elif "group" in d and 1 < d.group.nunique() < len(d):
        g, n_f = d.group.to_numpy(), 5
    acc_held = cross_val_score(clf, X, y, groups=g, cv=GroupKFold(n_f)).mean() if g is not None else np.nan
    rows.append(dict(dataset=k, n=len(d), classes=d.cls.nunique(), chance=round(1 / d.cls.nunique(), 3),
                     acc_random_cv=round(acc_rand, 3), acc_grouped_cv=round(acc_held, 3)))
shortcut = pd.DataFrame(rows).set_index("dataset")
if not OFFLINE: shortcut.to_csv(REP / "shortcut_baseline.csv")
shortcut

# %% [markdown]
# ## 7. Kylberg: исходное изображение (a–d), повороты, патчи

# %%
if "Kylberg" in meta:
    ky = stats["Kylberg"]
    display(meta["Kylberg"].groupby("src").size().rename("images per source image"))
    display(meta["Kylberg"].rot.value_counts().sort_index().rename("images per rotation"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    sns.boxplot(data=ky, x="src", y="mean", ax=axes[0]); axes[0].set_title("Яркость по исходному снимку (a–d)")
    top = ky.cls.value_counts().index[:10]
    sns.boxplot(data=ky[ky.cls.isin(top)], x="cls", y="mean", hue="src", ax=axes[1])
    axes[1].tick_params(axis="x", rotation=60); axes[1].set_title("Яркость по классу и исходному снимку")
    savefig("07_kylberg_source_brightness")
    print("Файлов-патчей:", meta["Kylberg"].group.nunique(),
          "| групп (класс, исходный снимок a–d):", meta["Kylberg"].groupby(["cls", "src"]).ngroups,
          "| патчей в группе:", meta["Kylberg"].groupby(["cls", "src"]).size().unique())
    print("Яркость: mean по изображениям =", round(ky["mean"].mean(), 2), "± std", round(ky["mean"].std(), 3),
          "(датасет нормирован по яркости)")

# %% [markdown]
# ## 8. KTH-TIPS (и KTH-TIPS2-b): масштаб / освещение / образец
# KTH-TIPS (оригинал): 10 материалов × 81 изображение (9 масштабов × 9 условий), **образцов нет** — разбиение по образцам невозможно.
# KTH-TIPS2-b: 11 материалов, у каждого 4 физических образца (`sample_a..d`).
# Для разбиения без утечек: обучение на 3 образцах, тест на 4-м.
# Соответствие `im` ↔ освещение/поза в доступных файлах не описано; по данным (`sections/01_data/scripts/conditions_eda.py`, рис. 20) 12 кадров образца делятся на 3 группы
# по 4 кадра с совпадающей геометрией — `pose_group`; `illum_idx` (0–3) — слабая гипотеза. Оба столбца — гипотезы, не факты.

# %%
if KTH_NAME in meta:
    kt = stats[KTH_NAME]
    display(pd.crosstab(meta[KTH_NAME].material, meta[KTH_NAME]["sample"]))
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    sns.boxplot(data=kt, x="scale", y="mean", ax=axes[0]); axes[0].set_title("Яркость по масштабу")
    sns.boxplot(data=kt, x="illum_idx", y="mean", ax=axes[1]); axes[1].set_title("Яркость по индексу освещения (гипотеза)")
    sns.boxplot(data=kt, x="scale", y="lap_var", ax=axes[2]); axes[2].set_yscale("log"); axes[2].set_title("Резкость по масштабу")
    savefig("08_kth_conditions")
    # вариация внутри класса из-за условий съёмки vs между классами
    var_total = kt["mean"].var()
    within_cond = kt.groupby(["cls", "scale", "illum_idx"])["mean"].var().mean()
    print(f"Var(mean) общая: {var_total:.1f}; внутри (класс, масштаб, освещение): {within_cond:.1f}")
    sample_means = kt.pivot_table(index="cls", columns="sample", values="mean")
    display(sample_means.round(1))

# %% [markdown]
# ## 9. DTD: официальные разбиения и размеры

# %%
if "DTD" in meta:
    dt = meta["DTD"]
    if "split1" in dt:
        display(pd.crosstab(dt.cls, dt.split1.fillna("none")).describe().round(1))
    sizes = pd.DataFrame([dict(w=r.width, h=r.height) for r in stats["DTD"].itertuples()])
    fig, ax = plt.subplots(figsize=(6, 4)); sns.histplot(sizes.w.clip(upper=700), ax=ax, label="w", alpha=.5)
    sns.histplot(sizes.h.clip(upper=700), ax=ax, label="h", alpha=.5, color="C1"); ax.legend(); ax.set_title("DTD: размеры")
    savefig("09_dtd_sizes")
    top = stats["DTD"].groupby("cls")[["mean", "std"]].mean().sort_values("mean")
    display(top.head(5).round(1)); display(top.tail(5).round(1))

# %% [markdown]
# ## 10. Leather: дубликаты, размеры, яркость по классам
# 6 классов (5 типов дефектов + `non_defective`) × 600 jpg. Проверяем точные дубликаты (md5), выбросы по размеру и
# не определяется ли класс одной яркостью (возможный shortcut: если класс снимали на отдельном куске кожи/при своём освещении).

# %%
if "Leather" in meta:
    lm, lt = meta["Leather"], stats["Leather"]
    from PIL import Image
    tab = pd.concat([lm.cls.value_counts().rename("files"), lm.groupby("cls").group.nunique().rename("unique_md5")], axis=1)
    tab["dup_share"] = (1 - tab.unique_md5 / tab.files).round(2)
    display(tab)
    if OFFLINE:
        odd = [(Path(p).parent.name, Path(p).name, (w, h)) for p, w, h in zip(lm.path, lm.width, lm.height) if (w, h) != (227, 227)]
    else:
        odd = [(Path(p).parent.name, Path(p).name, Image.open(p).size) for p in lm.path if Image.open(p).size != (227, 227)]
    print("Файлы не 227×227:", odd)
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    sns.boxplot(data=lt, x="cls", y="mean", ax=axes[0]); axes[0].set_title("Яркость по классу")
    sns.boxplot(data=lt, x="cls", y="std", ax=axes[1]); axes[1].set_title("RMS-контраст по классу")
    sns.boxplot(data=lt, x="cls", y="lap_var", ax=axes[2]); axes[2].set_yscale("log"); axes[2].set_title("Резкость по классу")
    for a in axes: a.tick_params(axis="x", rotation=45)
    savefig("10_leather_by_class")
    display(lt.groupby("cls")[["mean", "std", "entropy", "lap_var"]].mean().round(1))

# %% [markdown]
# ## 11. PyAFBF (синтетика, для будущей регрессии; в классификации не участвует)
# 20000 синтетических текстур 64×64, **16-битные PNG**, метки — непрерывные (`hurst_index`, `argmin_len`, `argmin_center`, `hurst_range`).
# Проверяем: режим файлов, что `features.csv` соответствует картинкам (индекс Хёрста ↔ резкость), распределения меток.

# %%
from scipy.stats import spearmanr
if (DATA / "pyafbf").exists() or (OFFLINE and (OFF / "pyafbf_stats.csv").exists()):
    if OFFLINE:
        pf, ps = pd.read_csv(OFF / "pyafbf_features.csv"), pd.read_csv(OFF / "pyafbf_stats.csv")
        print("Режим/размер: I;16 (64, 64) — из онлайн-прогона | строк в features.csv:", len(pf))
    else:
        pf = eu.pyafbf_meta(DATA / "pyafbf")
        with Image.open(pf.path[0]) as im0:
            print("Режим/размер:", im0.mode, im0.size, "| строк в features.csv:", len(pf))
        ps = eu.compute_stats(pf.sample(1000, random_state=SEED))
    ps["log_lap"] = np.log10(ps.lap_var + 1)
    print("Spearman(hurst_index, log10 lap_var) =", round(spearmanr(ps.hurst_index, ps.log_lap)[0], 3),
          "| контроль (перемешано):", round(spearmanr(rng.permutation(ps.hurst_index), ps.log_lap)[0], 3))
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    sns.scatterplot(data=ps, x="hurst_index", y="log_lap", s=10, alpha=.5, ax=axes[0]); axes[0].set_title("Индекс Хёрста vs резкость")
    sns.histplot(pf.hurst_index, bins=40, ax=axes[1]); axes[1].set_title("hurst_index")
    sns.histplot(pf.argmin_len, bins=40, ax=axes[2]); axes[2].set_title("argmin_len")
    savefig("11_pyafbf_features")
    if not OFFLINE:
        srt = pf.sort_values("hurst_index"); pick = srt.index[np.linspace(0, len(srt) - 1, 8).astype(int)]
        fig, axes = plt.subplots(1, 8, figsize=(16, 2.4))
        for a, i in zip(axes, pick):
            a.imshow(eu.load_gray(pf.path[i]), cmap="gray", vmin=0, vmax=255); a.axis("off"); a.set_title(f"H={pf.hurst_index[i]:.2f}", fontsize=8)
        savefig("11_pyafbf_examples")
    display(pf.drop(columns="path", errors="ignore").describe().round(3))

# %% [markdown]
# ## 12. Нужно ли нормировать вход? Классы с экстремальными статистиками

# %%
for k, d in stats.items():
    g = d.groupby("cls")[["mean", "std", "lap_var", "aniso"]].mean()
    print(f"\n{k}: самые тёмные / светлые / контрастные / резкие классы")
    print(" темн:", list(g["mean"].nsmallest(3).index), "| светл:", list(g["mean"].nlargest(3).index),
          "| контр:", list(g["std"].nlargest(3).index), "| резк:", list(g["lap_var"].nlargest(3).index))

# %% [markdown]
# ## 13. Выводы по датасетам (прогон 2026-10-21 на реальных данных; цифры — из таблиц выше)
#
# **Kylberg** (28 классов × 160 PNG 576×576, градации серого, без поворотов)
# - Чистый и сбалансированный: 4480 файлов, имена парсятся целиком, 4 исходных снимка (a–d) × 40 патчей на класс.
# - Яркость нормирована самим датасетом: `mean` = 126.97 ± 0.08 у всех изображений — признак яркости бесполезен, а разница между датасетами по яркости искусственная.
# - Но по `std`/`contrast_rng`/`entropy` (4 простых признака) классы различаются: accuracy 0.64 при случайном уровне 0.036 → **высокий shortcut-риск**. При «обучение на 3 исходных снимках, тест на 4-м» — 0.62, т.е. дело не в утечке между патчами, а в самих различиях контраста.
# - `group` (класс-снимок-патч) без поворотов уникален для каждого файла и от утечки не защищает; но патчи одного исходного снимка на уровне пикселей не пересекаются (`conditions_eda.py`, часть D), и наивный случайный CV завышает accuracy лишь на 0.2–0.8 п.п. (LBP+GLCM 0.996 vs 0.989; CNN 0.999 vs 0.998). `fold_group` (a–d) оставлен как дешёвая страховка, не как критичная защита.
# - Изображения 576×576, при сжатии до 200×200 мелкие зёрна (рис, чечевица, кунжут) могут терять детали — для текстурных признаков стоит попробовать кропы вместо ресайза.
#
# **KTH-TIPS2-b** (11 материалов × 4 образца × 108 = 4752 RGB PNG)
# - Структура подтверждена: у всех 44 образцов полная сетка 9 масштабов × 12 `im`, баланс идеальный (432 на класс).
# - 4519 снимков 200×200, 233 — другого размера (ширина 71–291, высота 85–299 px, 174 уникальных размера): при ресайзе к квадрату искажается пропорция — в загрузчике лучше центральный кроп/паддинг.
# - **Образцы внутри материала сильно различаются** (например, corduroy c ≈ 35 по яркости против ≈ 127 у a; wool d ≈ 65 против ≈ 118) — это реально разные ткани, а не ошибка. Поэтому разбиение по образцам обязательно: на 4 простых признаках accuracy падает с 0.45 (случайный CV) до 0.36 (тест на неувиденном образце), случайный уровень 0.09.
# - Общая дисперсия яркости 439, внутри (класс, масштаб, освещение) — 300: бóльшая часть разброса — между образцами, а не между условиями съёмки.
# - Резкость (`lap_var`) минимальна на крайних масштабах 2 и 10 и примерно постоянна на 3–9 (по boxplot, без теста).
# - Соответствие `im` ↔ освещение/поза в файлах не описано (сайт KTH при проверке отдавал 502). По данным: 12 кадров образца образуют 3 группы по 4 с общей геометрией — {1,2,3,10}, {4,5,6,11}, {7,8,9,12} (две независимые кластеризации; ближайший по высокочастотной корреляции кадр лежит в своей группе в 51% случаев против 27% случайно); индекс освещения слабо подтверждается периодичностью контраста внутри троек. Старая гипотеза `illum_guess = (im-1)//3` (блоки по 3 = освещения) данными не поддерживается: эти блоки скорее соответствуют позам.
# - Эмбеддинги ResNet-50 объясняют физическим образцом 47% дисперсии, классом — 33%, масштабом/`im` — по ~1%; наивный случайный CV завышает accuracy на 15–18 п.п. (LBP+GLCM 0.881 vs 0.697; CNN 0.996 vs 0.845) — разбиение по образцам обязательно.
# - Размер ≠ 200×200 растёт с масштабом (scale 2: 0.2% кадров, scale 10: 15%) — размер файла/паддинг при ресайзе может выдавать масштаб.
#
# **DTD** (47 классов × 120 JPEG, RGB, меньшая сторона 231–778 px, медиана 425)
# - Сбалансирован, официальные 10 сплитов целостны (train/val/test по 40 на класс, без пересечений, покрывают все 5640 файлов — проверено отдельно).
# - Самый разнородный по яркости/контрасту/резкости (std яркости 42, широкие распределения); картинки «в дикой природе», разные размеры и аспекты — нужен ресайз/кроп.
# - Shortcut-риск низкий: 4 простых признака дают 0.078 при случайном уровне 0.021 — классы по яркости/контрасту почти не разделимы.
# - Метки неоднозначны: у 15.9% изображений >1 атрибута (`labels_joint_anno.txt`: polka-dotted+dotted, lined+banded, banded+striped, stained/smeared/marbled+blotchy); доля неоднозначных изображений класса отрицательно связана с F1 CNN (Spearman −0.54, 47 классов).
# - Классы DTD — атрибуты (striped, zigzagged…), а не материалы; на одной картинке могут быть несколько атрибутов, метки шумнее.
#
# **Leather** (6 классов × 600 jpg, 227×227 RGB; 5 типов дефектов + `non_defective`)
# - Классы сбалансированы по числу файлов, но **не по числу уникальных изображений**: уникальных md5 всего 3054 из 3600; `growth_marks` — 286 из 600 (52% копий), `non_defective` — 370 из 600 (38%). Копий между классами нет.
# - Два файла 4608×3288 (`grain_off`, `pinhole`) — выбросы по размеру, нужен ресайз/исключение.
# - Дефекты низкоконтрастные: RMS-контраст изображения ≈ 6.5 (у Kylberg ≈ 37, у DTD ≈ 41), диапазон p1–p99 ≈ 30 — нужна нормировка контраста.
# - **Яркость сильно различается по классам** (folding_marks ≈ 131, grain_off ≈ 98, pinhole ≈ 107, growth_marks ≈ 87, non_defective ≈ 74, loose_grains ≈ 59). Линейный тест по 4 простым признакам даёт лишь 0.465 / 0.454 при случайном 0.167, но он **занижает** shortcut: по `sections/01_data/scripts/shortcut_check.py` цвет (mean RGB/HSV) даёт RF accuracy 0.97, освещение 0.84, mean+std 0.80 (LR хуже: 0.68 / 0.44 / 0.40). Классы, вероятно, сняты на разных кусках кожи (цвет определяет класс); JPEG-метаданные у всех классов одинаковы.
# - Для разбиений — группы по кластерам почти-копий (`splits/baseline_audit/manifest.csv`, `sections/01_data/scripts/leakage_check.py`: у 3.5% снимков есть отражённая/повёрнутая копия в другом fold); без информации об исходных кусках кожи полностью честного разбиения построить нельзя.
#
# **PyAFBF** (20000 синтетических 16-битных PNG 64×64, непрерывные метки; не для классификации)
# - Файлы 16-битные: `convert("L")` насыщает всё до 255, поэтому используется `eda_utils.to_gray`.
# - `features.csv` соответствует картинкам: Spearman индекса Хёрста и log-резкости ≈ −0.965 (контроль с перемешиванием ≈ 0.01).
# - Для будущей регрессии годится как контролируемый эталон (известные шероховатость/направленность); классы можно получить только искусственным биннингом метки — для текущей задачи не используется.
#
# **Для экспериментов**
# - Группы: Kylberg — `fold_group` (a–d); KTH — `fold_group` (образец a–d) или `group` (материал/образец); DTD — официальные `splitK`; Leather — `group` (md5).
# - Для классификации: Kylberg, KTH-TIPS2-b, DTD и Leather — основные кандидаты; Leather ближе всего к прикладной задаче (дефекты), но самый «грязный» (дубликаты, shortcut по яркости).
# - Из-за разных свойств (Kylberg нормирован, KTH резко различается между образцами, DTD — «дикий», Leather — низкоконтрастный и с разной яркостью по классам) нужна нормировка и аугментации яркости/контраста; сравнивать датасеты по абсолютной яркости некорректно.
# - Для проверки гипотезы о shortcut-признаках Kylberg — самый подходящий кандидат.

# %%
if OFFLINE:
    print("OFFLINE: файлы в reports/ не перезаписаны (все значения взяты из reports/data_audit/offline и reports/data_audit/image_stats_all.csv)")
else:
    allst.to_csv(REP / "image_stats_all.csv", index=False)
    print("Saved:", sorted(p.name for p in REP.glob("*.csv")))
