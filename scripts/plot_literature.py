"""Reproduce publication-growth and corpus-statistics figures from the public snapshot."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import LITERATURE_DIR, ensure_dirs, setup_plot

BLUE, ORANGE, GREEN, RED = '#4C78A8', '#F58518', '#54A24B', '#E45756'
YEARS = list(range(2010, 2027))


def plot_growth(corpus, output):
    counts = Counter(corpus.loc[corpus.evidence_role.isin(['direct', 'adjacent']), 'year'])
    annual = [counts.get(year, 0) for year in YEARS]
    cumulative = np.cumsum(annual)
    assert cumulative[-1] == 140
    fig, ax = plt.subplots(figsize=(11, 5.5))
    bars = ax.bar(YEARS, annual, color=BLUE, alpha=.85, width=.62, label='Annual publications')
    for bar, value in zip(bars, annual):
        if value:
            ax.text(bar.get_x() + bar.get_width() / 2, value + .15, str(value), ha='center', fontsize=10, fontweight='bold')
    ax.set(xlabel='Year', ylabel='Annual publications', xticks=YEARS, ylim=(0, max(annual) * 1.25))
    second = ax.twinx()
    second.plot(YEARS, cumulative, color=RED, marker='o', lw=2.4, ms=5.5, label='Cumulative publications', zorder=4)
    second.set_ylabel('Cumulative publications', color=RED)
    second.tick_params(axis='y', colors=RED)
    second.grid(False)
    handles, labels = ax.get_legend_handles_labels()
    other_handles, other_labels = second.get_legend_handles_labels()
    ax.legend(handles + other_handles, labels + other_labels, loc='upper left')
    fig.savefig(output / 'fig01_publication_growth.png', dpi=300, bbox_inches='tight')
    fig.savefig(output / 'fig01_publication_growth.svg', bbox_inches='tight')
    plt.close(fig)
    return annual


def plot_corpus(corpus, bibliography, venues, output):
    counts = dict(zip(venues.Venue, venues.Count))
    show = ['CVPR', 'ICRA/IROS', 'ICCV', 'IEEE RAL', 'AAAI', 'IEEE TMM', 'ECCV', 'IEEE TIM', 'IEEE TCSVT', 'IEEE TPAMI', 'ACM MM', 'NeurIPS', 'Other conferences', 'Other journals', 'ICLR', 'Sensors/Systems', 'Preprints/other outlets']
    other_ieee = sum(value for key, value in counts.items() if key.startswith('IEEE ') and key not in show)
    labels = show + ['Other named IEEE journals']
    values = [counts[key] for key in show] + [other_ieee]
    assert sum(counts.values()) == 165
    fig = plt.figure(figsize=(13, 13))
    grid = fig.add_gridspec(2, 2, height_ratios=[1.12, 1], hspace=.18, wspace=.32)
    ax = fig.add_subplot(grid[0, :])
    order = np.argsort(values)
    ax.barh(np.arange(len(values)), np.array(values)[order], color=GREEN, alpha=.8)
    ax.set_yticks(range(len(values)), np.array(labels)[order], fontsize=9)
    ax.set_xlabel('Number of papers')
    ax.set_title('(a)', loc='left', fontweight='bold')
    for index, value in enumerate(np.array(values)[order]):
        ax.text(value + .12, index, str(value), va='center', fontsize=9, fontweight='bold')
    ax.set_xlim(0, max(values) * 1.13)
    ax = fig.add_subplot(grid[1, 0])
    direct = [sum((corpus.year == year) & (corpus.evidence_role == 'direct')) for year in YEARS]
    adjacent = [sum((corpus.year == year) & (corpus.evidence_role == 'adjacent')) for year in YEARS]
    ax.bar(YEARS, direct, color=BLUE, label='Direct LiDAR SOT')
    ax.bar(YEARS, adjacent, bottom=direct, color=ORANGE, label='Adjacent tracking')
    ax.set_xticks(YEARS)
    ax.tick_params(axis='x', labelsize=8, rotation=90)
    ax.set(xlabel='Year', ylabel='Publications')
    ax.legend(fontsize=8, loc='upper left')
    ax.set_title('(b)', loc='left', fontweight='bold')
    roles = bibliography.evidence_role.value_counts()
    values = [int(roles['direct_LiDAR_SOT']), int(roles['adjacent_tracking']), int(roles['supporting_work'])]
    assert values == [122, 18, 25]
    ax = fig.add_subplot(grid[1, 1])
    role_labels = [f'Direct LiDAR SOT\n({values[0]})', f'Adjacent tracking\n({values[1]})', f'Supporting works\n({values[2]})']
    ax.pie(values, labels=role_labels, colors=[BLUE, ORANGE, GREEN], autopct=lambda value: f'{value:.1f}%', startangle=90, textprops={'fontsize': 9})
    ax.set_title('(c)', loc='left', fontweight='bold')
    fig.savefig(output / 'fig02_corpus_statistics.png', dpi=300, bbox_inches='tight')
    fig.savefig(output / 'fig02_corpus_statistics.svg', bbox_inches='tight')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ensure_dirs())
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup_plot()
    corpus = pd.read_csv(LITERATURE_DIR / 'corpus_statistics_140.csv', encoding='utf-8-sig')
    bibliography = pd.read_csv(LITERATURE_DIR / 'literature_audit_165.csv', encoding='utf-8-sig')
    venues = pd.read_csv(LITERATURE_DIR / 'venue_counts.csv', encoding='utf-8-sig')
    assert len(corpus) == 140 and len(bibliography) == 165
    annual = plot_growth(corpus, args.output)
    plot_corpus(corpus, bibliography, venues, args.output)
    print(json.dumps({'references': len(bibliography), 'direct_and_adjacent': len(corpus), 'annual_counts': dict(zip(YEARS, annual)), 'output': str(args.output)}, indent=2))


if __name__ == '__main__':
    main()
