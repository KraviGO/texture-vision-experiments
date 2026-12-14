# Запуск и воспроизведение

[Документация](README.md) · [Тематические ноутбуки](../sections/README.md)

Команды ниже выполняются из корня проекта. На машине с готовым окружением используйте `.venv-linux/bin/python` или активируйте `.venv-linux`. Для нового окружения установите [зависимости](../requirements.txt). Версии локального прогона перечислены в [requirements-lock.txt](../requirements-lock.txt).

## Посмотреть готовые результаты на CPU

Шесть тематических ноутбуков содержат сохранённый вывод и читают таблицы из `reports/`, `runs/` и `splits/`. Для повторного выполнения на CPU установите [зависимости для чтения](../requirements-reader.txt). В этом окружении достаточно запустить команды из корня проекта.

```bash
python3 -m venv .venv-reader
./.venv-reader/bin/python -m pip install -r requirements-reader.txt
./.venv-reader/bin/python -m jupyter lab
```

В браузере откройте `sections/<тема>/study.ipynb`. В Windows PowerShell используйте `py -3 -m venv .venv-reader` и `.\.venv-reader\Scripts\python.exe` для двух следующих команд.

Для чтения полного разведочного анализа запустите ноутбук в режиме `EDA_OFFLINE=1`. Он использует готовые таблицы и рисунки даже при наличии датасетов рядом с кодом. Сохранённые результаты в `reports/` остаются прежними.

```bash
EDA_OFFLINE=1 ./.venv-reader/bin/python -m jupyter lab sections/01_data/reference/01_eda_textures.ipynb
```

В Windows PowerShell:

```powershell
$env:EDA_OFFLINE = "1"
.\.venv-reader\Scripts\python.exe -m jupyter lab sections/01_data/reference/01_eda_textures.ipynb
```

В публичной копии EDA автоматически читает готовые таблицы. Команда пересборки тематических ноутбуков приведена в [руководстве для автора](book/contributing.md). Для обучения и извлечения эмбеддингов подготовьте исходные датасеты и полное окружение из `requirements.txt`.

## Подготовить данные и проверить базовые методы

```bash
python sections/01_data/scripts/download_data.py --check
python shared/tools/download_weights.py --check
python sections/02_baselines/scripts/run_pipeline.py --list
python sections/02_baselines/scripts/run_pipeline.py --check
```

Если наборов нет, вызовите `download_data.py` без `--check`. Можно скачать один набор через `--only dtd`, `--only kth` или `--only kylberg`. Для поиска зеркал есть `--list-links`, для ручной ссылки — `--url`. Для Kylberg можно выбрать зеркало через `--only kylberg --source kaggle` с установленным `kagglehub`. Ручная раскладка и источники приведены в [паспорте датасетов](reference/datasets.md). Веса загружает `shared/tools/download_weights.py` без `--check`.

`run_pipeline.py` выполняет этапы базового сравнения. Чтобы выбрать конкретные шаги, используйте `--only`, например `--only compare report`. Эти два шага перезаписывают соответствующие отчёты. Для нового чистого дообучения `bash sections/02_baselines/scripts/run_finetune_gpu.sh` сначала архивирует предыдущие отчёты и веса. Опция `--resume` продолжает существующий прогон.

## Продолжить обучение и оценку признаков на GPU

| Задача | Команда |
|---|---|
| Посчитать оставшиеся конфигурации обучения | `python -m shared.lt.sweep --count e6_explain` |
| Продолжить очередь обучения | `bash sections/03_training/scripts/run_queue.sh` |
| Продолжить оценку фиксированных признаков | `bash sections/04_frozen/scripts/fbench_queue.sh` |
| Посмотреть параметры итогового теста | `python -m shared.lt.final --help` |

При обучении перебор проверяет теги запусков в `runs/*/metrics.jsonl`. Очередь оценки признаков сопоставляет строки команд из `sections/04_frozen/configs/fbench_jobs.txt` с `logs/fbench/jobs.done` и останавливается после ошибки. [Статус открытых проверок](book/08-status.md) объясняет, какие задачи осталось посчитать и как читать частичные результаты.

Для итоговой оценки параметр `--pipe` принимает одну или несколько строк `имя|бэкбон|виды|разрешение|признаки|классификатор`. Берите кавычки вокруг каждой строки, чтобы оболочка не интерпретировала `|` и `&`. Выбор между `c+q` и `c&q` объяснён в [главе о видах кадра](book/06-views.md).

Для сводки обучения можно прочитать журнал E1 и вывести `val accuracy` по датасетам с разбивкой по бэкбону и голове.

```python
from shared.lt import report

rows = report.load('e1_screen')
print(report.table(rows, ['backbone', 'head']).round(3))
```
