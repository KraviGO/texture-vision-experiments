#!/usr/bin/env python3
"""Build the six reading notebooks from the existing book and local tables."""

import argparse
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import nbformat as nb


ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / 'docs/book'
SECTIONS = (
    ('01_data', 'Данные и разбиения', ('01-data',)),
    ('02_baselines', 'Базовые методы', ('02-baselines',)),
    ('03_training', 'Дообучение и контрольные опыты', ('03-training', '04-controls')),
    ('04_frozen', 'Замороженные признаки и виды кадра', ('05-frozen', '06-views')),
    ('05_final', 'Итоговая оценка на тесте', ('07-final',)),
    ('06_open_checks', 'Открытые проверки', ('08-status',)),
)

SETUP = '''from pathlib import Path

cwd = Path.cwd()
ROOT = next(p for p in (cwd, *cwd.parents) if (p / 'requirements.txt').is_file() and (p / 'sections').is_dir())'''

FIGURES = {
    '01_data': (
        '### Сколько даёт случайное разбиение\nСравниваем те же методы на KTH-TIPS2-b. '
        'Разница показывает, насколько выбор единицы разбиения меняет оценку.',
        """import matplotlib.pyplot as plt
import pandas as pd

splits = pd.read_csv(ROOT / 'reports/data_audit/conditions/split_inflation.csv')
kth = splits.loc[splits.dataset.eq('KTH-TIPS2-b')].set_index('model')
kth.inflation_pp.plot.barh(xlabel='Случайное минус групповое, п.п.', color='#167989')
plt.show()""",
    ),
    '02_baselines': (
        '### Сравнение семейств на одном протоколе\nСмотрим лучший сохранённый результат '
        'каждого семейства для DTD на `split1`. Это описательная сводка, максимум по методам '
        'зависит от числа настроек в семействе.',
        """import matplotlib.pyplot as plt
import pandas as pd

methods = pd.read_csv(ROOT / 'reports/baselines/comparison/all_methods.csv')
dtd = methods.loc[methods.dataset.eq('DTD') & methods.protocol.eq('fixed')]
print(dtd.groupby(['protocol', 'family']).acc.max().mul(100).round(2).unstack().to_string())
dtd.groupby(['protocol', 'family']).acc.max().mul(100).unstack().plot.bar(
    ylabel='Лучший сохранённый accuracy, %', xlabel='Протокол', rot=0)
plt.show()""",
    ),
    '03_training': (
        '### Как читать журнал обучения\nОдна строка содержит бэкбон, голову, датасет и метрику. '
        'Ниже — покрытие журнала E1 по головам и наборам.',
        """import pandas as pd

runs = pd.read_json(ROOT / 'runs/e1_screen/metrics.jsonl', lines=True)
print(runs.groupby(['dataset', 'head']).size().unstack().fillna(0).to_string())""",
    ),
    '04_frozen': (
        '### Где склейка меняет результат\nСопоставляем `c+q` и `c&q` для одних и тех же '
        'бэкбона и датасета при полном наборе статистик S12. Положительное значение означает выигрыш склейки.',
        """import matplotlib.pyplot as plt
import pandas as pd

views = pd.read_csv(ROOT / 'reports/validation/s12_viewconcat.csv')
selected = views.loc[views.spec.eq('all:cls+mean+std+cov')]
matched = selected.pivot(index=['bb', 'ds'], columns='combo', values='acc')
effect = matched['c(+)q concat'] - matched['c+q avg']
effect.unstack('bb').plot.bar(ylabel='Прирост, п.п.', rot=25)
plt.axhline(0, color='black', linewidth=0.8)
plt.show()""",
    ),
    '05_final': (
        '### Итог по каждому датасету\nСредние сначала считаются внутри датасета. '
        'Протоколы `std` KTH относятся к отдельному сравнению.',
        """import matplotlib.pyplot as plt
import pandas as pd

rows = pd.read_csv(ROOT / 'reports/final_test/results.csv')
pipelines = ['probe_dinov3_sp16', 'ours_dinov3_sp16', 'v31_dinov3_sp16']
selected = rows.loc[rows['pipe'].isin(pipelines) & ~rows.protocol.str.startswith('std')]
accuracy = selected.groupby(['ds', 'pipe']).acc.mean().mul(100).unstack()[pipelines]
accuracy.columns = ['Зонд', 'Усреднение', 'Склейка']
accuracy.plot.bar(ylabel='Test accuracy, %', xlabel='', rot=25)
plt.show()""",
    ),
    '06_open_checks': (
        '### Сколько сильных зондов записано\nСчитаем уникальные протоколы `probeW` '
        'по семейству и датасету. Целевое покрытие — 156 строк по четырём моделям.',
        """import pandas as pd

rows = pd.read_csv(ROOT / 'reports/final_test/results.csv')
wide = rows.loc[rows['pipe'].str.startswith('probeW_')]
coverage = wide.groupby(['bb', 'ds']).protocol.nunique().unstack().fillna(0)
print(coverage.to_string())
print(f'Сохранено: {int(coverage.sum().sum())} из 156 протоколов')""",
    ),
}


def relocate_link(match, folder):
    url = urlsplit(match[1])
    if not url.path or url.scheme:
        return match[0]
    path = (BOOK / url.path).resolve()
    relative = Path(os.path.relpath(path, folder)).as_posix()
    return f']({relative}{"#" + url.fragment if url.fragment else ""})'


def chapter_cells(chapter, folder):
    lines = chapter.read_text().splitlines()
    # Use the notebook's own navigation in place of the book's navigation row.
    del lines[2:4]
    body = '\n'.join(lines[1:])
    parts = re.split(r'^```python\n(.*?)^```\s*$', body, flags=re.M | re.S)
    for index, part in enumerate(parts):
        if index % 2:
            code = re.sub(r"(['\"])((?:reports|runs|splits)/[^'\"]+)\1", r"ROOT / '\2'", part)
            yield nb.v4.new_code_cell(code.strip())
            continue
        for block in re.split(r'(?=^## )', part, flags=re.M):
            if block.strip():
                content = re.sub(r'\]\(([^ )]+)\)', lambda m: relocate_link(m, folder), block)
                yield nb.v4.new_markdown_cell(content.strip())


def make_notebook(section, title, chapters):
    folder = ROOT / 'sections' / section
    nav = ' · '.join(
        name if slug == section else f'[{name}](../{slug}/study.ipynb)'
        for slug, name, _ in SECTIONS
    )
    cells = [nb.v4.new_markdown_cell(
        f'# {title}\n\n[Карта проекта](../README.md) · [Файлы раздела](README.md)\n\n'
        f'{nav}\n\nЯчейки читают сохранённые результаты. Запуск моделей и GPU не нужны.'
    ), nb.v4.new_code_cell(SETUP)]
    for name in chapters:
        chapter = BOOK / f'{name}.md'
        if len(chapters) > 1:
            heading = chapter.read_text().splitlines()[0].removeprefix('# ')
            cells.append(nb.v4.new_markdown_cell(f'## {heading}'))
        cells.extend(chapter_cells(chapter, folder))
    explanation, code = FIGURES[section]
    cells.extend([nb.v4.new_markdown_cell(explanation), nb.v4.new_code_cell(code)])
    for index, cell in enumerate(cells, start=1):
        cell.id = f'step-{index:02d}'
    return nb.v4.new_notebook(cells=cells, metadata={
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true', help='save outputs from the CPU examples')
    args = parser.parse_args()
    for section, title, chapters in SECTIONS:
        notebook = make_notebook(section, title, chapters)
        folder = ROOT / 'sections' / section
        path = folder / 'study.ipynb'
        if args.execute:
            from nbclient import NotebookClient

            NotebookClient(notebook, timeout=120, resources={'metadata': {'path': str(folder)}}).execute()
        nb.validate(notebook)
        nb.write(notebook, path)
        print(path.relative_to(ROOT), flush=True)


if __name__ == '__main__':
    main()
