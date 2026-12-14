# 02. Базовые методы

[Оглавление](README.md) · [Назад: данные](01-data.md) · [Далее: дообучение](03-training.md)

Здесь используются протоколы базового сравнения. Они дают отправную точку и демонстрируют, почему простой классификатор на хороших признаках нужен в каждом следующем сравнении.

## 02.1. Ручные признаки LBP и GLCM

**Вопрос.** Сколько информации даёт текстура, описанная без нейросети?

**Как проверили.** LBP считает локальные рисунки яркости, GLCM — частоты соседства уровней яркости. В [baseline_texture.py](../../sections/02_baselines/scripts/baseline_texture.py) откройте `features()` и затем `run()`: дескрипторы идут в логистическую регрессию или случайный лес. Последовательность видна в [texture_features.py](../../shared/src/texture_features.py).

**Что получилось.** В сводке базовых методов лучший LBP+GLCM дал 30,6% на DTD и 69,7% на KTH-TIPS2-b. На Kylberg ручные признаки близки к 99%. [Таблицы и интервалы](../../reports/baselines/BASELINE_REPORT.md) · [График](../../reports/baselines/figures/12_baseline_accuracy.png).

**Где пригодилось.** Это нижняя отправная точка для DTD и KTH и быстрая проверка, что эксперимент с Kylberg работает.

## 02.2. Замороженные сети и линейный зонд

**Вопрос.** Какие признаки уже есть в предобученном бэкбоне?

**Как проверили.** `extract()` в [frozen_probe.py](../../sections/02_baselines/scripts/frozen_probe.py) сохраняет эмбеддинги, `evaluate()` обучает линейный классификатор. `final` обозначает признаки последнего уровня, `multi` — признаки нескольких уровней. Сравнение групповых предсказаний и интервалов описано в [confidence_intervals.py](../../sections/02_baselines/scripts/confidence_intervals.py).

```python
import pandas as pd

rows = pd.read_csv('reports/baselines/FULL_SUMMARY.csv')
selected = rows.loc[rows.model.eq('dinov2_b14') & rows.dataset.eq('DTD')]
print(selected[['model', 'best_config', 'acc', 'ci95']].head().to_string(index=False))
```

**Что получилось.** DINOv2-B с `multi` достиг 82,6% на DTD и 96,2% на KTH-TIPS2-b. Многоуровневые признаки в среднем дали +2,0 п.п. на DTD и +2,4 п.п. на Leather. [Сводка базовых методов](../../reports/baselines/FULL_SUMMARY.md) · [Парные сравнения](../../reports/baselines/comparison/paired_differences.csv).

**Где пригодилось.** В дальнейших опытах зонд на том же бэкбоне стал обязательной точкой сравнения. DINOv2-B крупнее целевого бюджета проекта и служит ориентиром.

## 02.3. Первое дообучение CNN

**Вопрос.** Лучше ли обновить веса ResNet-18, MobileNetV3-L или EfficientNet-B0 на целевом наборе?

**Как проверили.** [finetune.py](../../sections/02_baselines/scripts/finetune.py) обучал CNN по фолдам. [FINETUNE_SUMMARY](../../reports/baselines/FINETUNE_SUMMARY.md) связывает 72 запуска с результатами и весами.

**Что получилось.** Использованное расписание из пяти эпох в среднем уступало замороженным `multi`-признакам у всех трёх моделей. Для EfficientNet-B0 на KTH-TIPS2-b разница составила −7,6 п.п. [Сравнение режимов](../../reports/baselines/CONCLUSIONS.md).

**Где пригодилось.** В E2 отдельно проверили скорость обучения и то, какие веса разрешать менять. Этот вывод относится к использованному расписанию и разбиениям.
