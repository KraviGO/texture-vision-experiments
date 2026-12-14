"""Draw two figures for the book from saved CSV results. No training or GPU."""
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

BOOK = Path(__file__).resolve().parent
ROOT = BOOK.parents[1]
FIGURES = BOOK / 'figures'


def comparison(ax, rows, series, bounds, xlabel):
    """Draw one row per dataset and directly label the paired measurements."""
    offsets = [-0.22, 0, 0.22] if len(series) == 3 else [0]
    for (column, label, color, marker), offset in zip(series, offsets):
        values = rows[column]
        positions = [number + offset for number in range(len(rows))]
        ax.scatter(values, positions, color=color, marker=marker, s=48, label=label, zorder=3)
        for x, y in zip(values, positions):
            ax.annotate(f'{x:.1f}'.replace('.', ','), (x, y), xytext=(7, 0),
                        textcoords='offset points', ha='left', va='center', fontsize=9, color=color)
    ax.set_yticks(range(len(rows)), rows.index)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlim(*bounds)
    ax.set_xticks(range(bounds[0], 101 if bounds[1] > 100 else bounds[1], 5))
    ax.set_xlabel(xlabel)
    ax.grid(axis='x', color='#dbe3eb', linewidth=0.8)
    ax.spines[['top', 'left', 'right']].set_visible(False)
    ax.spines['bottom'].set_color('#a3b2c2')
    ax.tick_params(axis='y', length=0, pad=9)
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)


def final_figure():
    rows = pd.read_csv(ROOT / 'reports/final_test/results.csv')
    pipes = ['probe_dinov3_sp16', 'ours_dinov3_sp16', 'v31_dinov3_sp16']
    rows = rows.loc[rows['pipe'].isin(pipes) & ~rows.protocol.str.startswith('std')]
    means = rows.groupby(['ds', 'pipe']).acc.mean().mul(100).unstack()
    means = means.loc[['DTD', 'FMD', 'KTH-TIPS2-b', 'Leather', 'MINC-2500', 'GTOS-Mobile']]
    fig, ax = plt.subplots(figsize=(8.6, 4.7), layout='constrained')
    series = [(pipes[0], 'Зонд', '#435468', 'o'), (pipes[1], 'Усреднение', '#086f84', 's'),
              (pipes[2], 'Склейка', '#943e27', 'D')]
    comparison(ax, means, series, (65, 103), 'Accuracy на test, %')
    fig.suptitle('DINOv3-S+ · итог по датасетам', fontsize=15, fontweight='semibold')
    fig.savefig(FIGURES / 'final-by-dataset.png', dpi=170)
    plt.close(fig)


def capacity_figure():
    rows = pd.read_csv(ROOT / 'reports/validation/s13_capacity.csv').query("bb == 'eupe_cnxt'")
    means = rows.pivot(index='ds', columns='feats', values='val').mul(100)
    means = means.loc[['MINC-2500', 'GTOS-Mobile']]
    fig, ax = plt.subplots(figsize=(8.6, 2.8), layout='constrained')
    series = [('c', 'Целый кадр', '#435468', 'o'), ('c&rf', 'Кадр + случайные', '#086f84', 's'),
              ('c&q', 'Кадр + квадранты', '#943e27', 'D')]
    comparison(ax, means, series, (75, 92), 'Accuracy на полном val, %')
    fig.suptitle('S13 · EUPE-ConvNeXt-T', fontsize=15, fontweight='semibold')
    fig.savefig(FIGURES / 's13-capacity.png', dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    FIGURES.mkdir(exist_ok=True)
    final_figure()
    capacity_figure()
