# Данные и разбиения

[Открыть ноутбук](study.ipynb) · [Все разделы](../README.md) · [Глава книги](../../docs/book/01-data.md)

Состав датасетов → независимые примеры → утечки → побочные признаки.

| Задача | Файлы |
|---|---|
| Подготовка | [Загрузчик](scripts/download_data.py), [манифест](scripts/build_manifest.py), [манифест базового сравнения](../../splits/baseline_audit/manifest.csv), [полные протоколы](../../splits/README.md#полные-протоколы-по-датасетам), [подвыборки валидации](../../splits/README.md#подвыборки-валидации) |
| Аудит | [Поиск копий](scripts/leakage_check.py), [анализ условий](scripts/conditions_eda.py), [проверка побочных признаков](scripts/shortcut_check.py), [отчёт EDA](../../reports/data_audit/EDA_REPORT.md) |
| Полный EDA | [Ноутбук офлайн-анализа](reference/01_eda_textures.ipynb), [исходник](reference/eda_source.py), [таблицы для офлайн-режима](../../reports/data_audit/offline) |
