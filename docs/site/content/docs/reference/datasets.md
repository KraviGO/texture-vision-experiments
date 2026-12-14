# Датасеты проекта

Роли: **осн.** — входит в среднюю метрику; **sanity** — только проверка, что ничего не сломалось; **тест-сдвиг** — только для проверки переноса;
**SSL** — используется без меток для доп. предобучения; **внеш.** — отложенный внешний тест.

| # | датасет | роль | классов / изображений | размер кадра | откуда скачан у нас | официальный источник / где ещё взять | лицензия | кратко | папка |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **DTD** (Describable Textures) | осн. | 47 / 5 640 | 300–640 px, RGB jpg | официальный архив [dtd-r1.0.1.tar.gz](https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz) | [robots.ox.ac.uk/~vgg/data/dtd](https://www.robots.ox.ac.uk/~vgg/data/dtd/) | для исследований | текстуры «в дикой природе», описательные атрибуты (полосатый, пятнистый…); 10 официальных сплитов | `data/dtd/dtd` |
| 2 | **KTH-TIPS2-b** | осн. | 11 / 4 752 (44 физ. образца) | 200×200, RGB png | зеркало [github.com/mayank-gubba/KTH-TIPS2-b](https://github.com/mayank-gubba/KTH-TIPS2-b) | [сайт KTH](https://www.csc.kth.se/cvap/databases/kth-tips/download.html) (на 2026-10-29 отвечает 502); Kaggle [ag3ntsp1d3rx/kth-tips-2](https://www.kaggle.com/datasets/ag3ntsp1d3rx/kth-tips-2) | см. сайт KTH | материалы, по 4 образца на класс, 9 масштабов × 12 условий съёмки; главный тест «новый образец» | `data/KTH-TIPS2-b` |
| 3 | **FMD** (Flickr Material Database) | осн. | 10 / 1 000 (+ маски; в архиве лишние Thumbs.db и .m — игнорировать) | 512×384, RGB jpg | официальный [FMD.zip](https://people.csail.mit.edu/celiu/CVPR2010/FMD/FMD.zip) | [MIT, Sharan et al.](https://people.csail.mit.edu/celiu/CVPR2010/FMD/); HF [mcimpoi/fmd_materials](https://huggingface.co/datasets/mcimpoi/fmd_materials) | для исследований | материалы на фото Flickr (стекло, кожа, дерево…), мало данных — тест на малые выборки | `data/fmd` |
| 4 | **GTOS-Mobile** | осн. (сдвиг домена) | 31 / 93 945 train + 6 066 test | train 256×256, test 256×455, RGB jpg | зеркало HF [iSolver-AI/GTOS-Mobile](https://huggingface.co/datasets/iSolver-AI/GTOS-Mobile) (parquet; число кадров совпадает с официальным) | [проект GTOS, Rutgers](http://eceweb1.rutgers.edu/vision/gts/gtos.html); [OneDrive/Drive из репозитория DEP](https://github.com/jiaxue1993/Deep-Encoding-Pooling-Network-DEP-) (без авторизации не скачивается) | Apache-2.0 (по зеркалу) | покрытия земли (асфальт, трава, песок…). Train — снимки GTOS (~178 физ. образцов, разные ракурсы/освещение), test — кадры 80 видео с телефона: встроенный перенос «камера → телефон» | `data/_hf_gtos` → `data/gtos_mobile` |
| 5 | **MINC-2500** | осн. | 23 / 57 500 | 362×362, RGB jpg | официальный [minc-2500.tar.gz](http://opensurfaces.cs.cornell.edu/static/minc/minc-2500.tar.gz) | [Cornell OpenSurfaces / MINC](http://opensurfaces.cs.cornell.edu/publications/minc/) | для исследований | крупный набор фрагментов материалов из интерьерных фото; 5 официальных сплитов | `data/minc-2500` |
| 6 | **Leather Defect** | осн. (вход gray_norm) | 6 / 3 600 (уник. 3 054) | 227×227, RGB jpg | Kaggle [praveen2084/leather-defect-classification](https://www.kaggle.com/datasets/praveen2084/leather-defect-classification) | [IEEE DataPort (Moganam)](https://ieee-dataport.org/documents/leather-defect-detection-and-classification) | см. Kaggle | дефекты кожи (складки, проколы…); есть дубликаты и shortcut по цвету | `data/leather` |
| 7 | **Kylberg** (без поворотов) | sanity | 28 / 4 480 | 576×576, grayscale png | Kaggle [phattanunthabarsa/kylberg-texture-dataset](https://www.kaggle.com/datasets/phattanunthabarsa/kylberg-texture-dataset) | [cb.uu.se/~gustaf/texture](https://www.cb.uu.se/~gustaf/texture/) | не указана, цитировать tech report | лабораторные текстуры с выровненной яркостью; все модели ≈ 1.0 | `data/archive` |
| 8 | **KTH-TIPS** (оригинал) | тест-сдвиг | 10 / 810 | 200×200, RGB png | источник копии не зафиксирован (лежала в `data/`) | [сайт KTH](https://www.csc.kth.se/cvap/databases/kth-tips/) | см. сайт KTH | предшественник KTH-TIPS2; 6 общих классов с KTH-TIPS2-b → перенос между наборами | `data/KTH_TIPS` |
| 9 | **PyAFBF textures – set 001** | SSL / регрессия | — / 20 000 (непрерывные метки) | 64×64, 16-бит png | Kaggle [frdricrichard/pyafbf-textures-set-001](https://www.kaggle.com/datasets/frdricrichard/pyafbf-textures-set-001) | генератор [PyAFBF](https://github.com/fjprichard/PyAFBF) (можно сгенерировать сколько угодно) | CC BY-NC-SA 4.0 | синтетика (анизотропное фрактальное броуновское поле): индекс Хёрста и др. | `data/pyafbf` |
| 10 | **Процедурные текстуры** (будут сгенерированы) | SSL | — / ~50–100 тыс. | 224–256 px | генерируются скриптом | шум Перлина, фракталы, реакция-диффузия, хаотические отображения, PyAFBF | своя | синтетика без утечек для доп. предобучения (H5) | `data/synthetic` |
| 11 | **Криогели ПВС** | внеш. | — | — | будут предоставлены | — | — | целевая прикладная задача; не участвуют в разработке метода | — |

Не удалось получить (отложено): **Outex** (сайт outex.oulu.fi не отвечает), **1200Tex**; официальный архив KTH-TIPS2-b для сверки зеркала (сайт KTH, 502).

Замечания к протоколам — в `docs/reference/research-log.md` §2. Загрузка проверяется по числу файлов и классов, сверка с официальными числами — в `reports/baselines/VERIFICATION.md`.

## Ручная раскладка для первичного анализа

| Набор | Ожидаемые файлы |
|---|---|
| Kylberg | `data/archive/` или `data/kylberg/`. Папки вида `<класс>-without-rotations/`, файлы вида `blanket1-a-p001.png`. |
| KTH-TIPS2-b | `data/KTH-TIPS2-b/` или `data/kth_tips2b/`. Папки `<материал>/sample_<id><a-d>/`, снимки вида `<id>-scale_N_im_K_col.png`. |
| DTD | `data/dtd/dtd/`, внутри `images/<класс>/` и `labels/`. |
| Leather | `data/leather/<класс>/*.jpg`. |
| PyAFBF | `data/pyafbf/all-images/` и `data/pyafbf/features.csv`. В EDA 16-битные изображения читает `eda_utils.to_gray`, чтобы сохранить динамический диапазон. |

Для KTH-TIPS2-b текущая копия сверена с зеркалом. Связь номера `im` с физическим освещением и позой не подтверждена метаданными. Интерпретация групп кадров описана как гипотеза в [отчёте EDA](../../reports/data_audit/EDA_REPORT.md). Команды проверки раскладки приведены в [руководстве по запуску](../run.md).
