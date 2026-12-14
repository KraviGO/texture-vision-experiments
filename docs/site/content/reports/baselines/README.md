# Ранние базовые методы

| Что нужно | Куда смотреть |
|---|---|
| Понять, что сравнивали и к каким выводам пришли | [Отчёт о сравнении](BASELINE_REPORT.md) · [Выводы простым языком](CONCLUSIONS.md) |
| Сопоставить результаты и неопределённость | [Таблица всех методов](comparison/all_methods.csv) · [Интервалы](confidence_intervals/intervals.csv) · [Парные различия](confidence_intervals/paired_differences.csv) |
| Найти сводку по моделям или отдельный запуск дообучения | [Общая сводка](FULL_SUMMARY.md) · [Сводка дообучения](FINETUNE_SUMMARY.md) · [Манифест весов](finetune/weights_manifest.csv) |
| Увидеть, что проверял скрипт базовых методов | [Исторический протокол проверки](VERIFICATION.md) |

Таблицы по семействам лежат в `handcrafted/`, `cnn_probe/`, `frozen_probe/` и `finetune/`, графики — в `figures/`. Веса перечислены отдельно в [checkpoints/](../../checkpoints/README.md).

[Разбор базовых методов в книге](../../docs/book/02-baselines.md) · [Все результаты](../README.md)
