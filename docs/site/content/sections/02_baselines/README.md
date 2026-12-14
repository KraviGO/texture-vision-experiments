# Базовые методы

[Открыть ноутбук](study.ipynb) · [Все разделы](../README.md) · [Глава книги](../../docs/book/02-baselines.md)

Ручные признаки → замороженная сеть → первое дообучение → сравнение.

| Задача | Файлы |
|---|---|
| Расчёт | [LBP/GLCM](scripts/baseline_texture.py), [замороженный зонд](scripts/frozen_probe.py), [CNN](scripts/cnn_baseline.py), [дообучение](scripts/finetune.py) |
| Сравнение | [Метрики](../../reports/baselines/comparison/all_methods.csv), [скорость](../../reports/baselines/comparison/speed.csv), [отчёт](../../reports/baselines/BASELINE_REPORT.md) |
| Запуск базовых методов | [Сценарий этапов](scripts/run_pipeline.py). Опция `--list` показывает этапы без расчёта. |
