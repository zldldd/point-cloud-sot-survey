"""Reproduce Figure 12(a-c) from the disclosed multi-tracklet summary data."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import EVALUATION_DIR, ensure_dirs, setup_plot
from plot_benchmarks import combine

METHODS = ['bat', 'm2track', 'stnet', 'cxtrack', 'trackany']
LABELS = {'bat': 'BAT', 'm2track': 'M2-Track', 'stnet': 'STNet', 'cxtrack': 'CXTrack', 'trackany': 'TrackAny3D'}
COLORS = {'bat': '#1f77b4', 'm2track': '#d62728', 'stnet': '#9467bd', 'cxtrack': '#ff7f0e', 'trackany': '#17becf'}
SETTINGS = [('KITTI', 'Car'), ('KITTI', 'Pedestrian'), ('KITTI', 'Van'), ('KITTI', 'Cyclist'), ('nuScenes', 'Car')]


def overall_figure(overall):
    original = overall[overall.operator_backend == 'original_cuda']
    assert len(original) == 19
    values = np.full((len(METHODS), len(SETTINGS)), np.nan)
    for row, method in enumerate(METHODS):
        for column, (dataset, category) in enumerate(SETTINGS):
            selected = original[(original.method == method) & (original.dataset == dataset) & (original.category == category)]
            if len(selected):
                assert len(selected) == 1
                values[row, column] = selected.iloc[0].success_frame_weighted
    fig, ax = plt.subplots(figsize=(11, 5))
    image = ax.imshow(values, cmap='YlGnBu', vmin=25, vmax=80, aspect='auto')
    ax.set_xticks(range(len(SETTINGS)), ['KITTI Car', 'KITTI Pedestrian', 'KITTI Van', 'KITTI Cyclist', 'nuScenes Car'])
    ax.set_yticks(range(len(METHODS)), [LABELS[method] for method in METHODS])
    for row in range(len(METHODS)):
        for column in range(len(SETTINGS)):
            value = values[row, column]
            ax.text(column, row, 'n/a' if np.isnan(value) else f'{value:.1f}', ha='center', va='center', color='black' if np.isnan(value) or value < 58 else 'white', fontsize=10)
    fig.colorbar(image, ax=ax, label='Frame-weighted Success (%)')
    ax.set_title('Multi-tracklet real-data evaluation')
    fig.tight_layout()
    return fig


def stratified_figure(stratified):
    variables = [('distance_stratum', 'Initial distance'), ('density_stratum', 'Mean in-box points'), ('motion_stratum', 'Mean displacement'), ('occlusion_stratum', 'Occlusion')]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for ax, (variable, title) in zip(axes.flat, variables):
        selected = stratified[(stratified.operator_backend == 'original_cuda') & (stratified.dataset == 'KITTI') & (stratified.category == 'Car') & (stratified.stratum_variable == variable)]
        order = list(dict.fromkeys(selected.stratum_value.tolist()))
        for method in METHODS:
            values = selected[selected.method == method].set_index('stratum_value').reindex(order)
            ax.plot(range(len(order)), values.success_frame_weighted, marker='o', label=LABELS[method], color=COLORS[method])
        ax.set_title(title)
        ax.set_xticks(range(len(order)), order)
        ax.set_ylabel('Success (%)')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def sensitivity_figure(paired):
    fig, ax = plt.subplots(figsize=(10, 5))
    data = [paired.loc[paired.method == method, 'delta_cuda_minus_fallback'] for method in METHODS]
    assert all(len(values) == 104 for values in data)
    ax.boxplot(data, showmeans=True)
    ax.set_xticks(range(1, len(METHODS) + 1), [LABELS[method] for method in METHODS])
    ax.axhline(0, color='black', lw=.8)
    ax.set_ylabel('Original CUDA − fallback Success (points)')
    ax.set_title('Paired tracklet-level backend sensitivity on KITTI Car')
    ax.grid(axis='y', alpha=.25)
    fig.tight_layout()
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ensure_dirs())
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup_plot()
    plt.rcParams.update({'axes.facecolor': 'white', 'axes.edgecolor': 'black', 'axes.grid': False, 'grid.color': '#b0b0b0'})
    analysis = EVALUATION_DIR / 'analysis'
    overall = pd.read_csv(analysis / 'overall_by_category.csv', encoding='utf-8-sig')
    stratified = pd.read_csv(analysis / 'stratified_metrics.csv', encoding='utf-8-sig')
    paired = pd.read_csv(analysis / 'backend_paired_tracklets.csv', encoding='utf-8-sig')
    paths = [args.output / name for name in ['fig12a_overall_success.png', 'fig12b_condition_stratified.png', 'fig12c_backend_sensitivity.png']]
    for figure, path in zip([overall_figure(overall), stratified_figure(stratified), sensitivity_figure(paired)], paths):
        figure.savefig(path, dpi=300)
        plt.close(figure)
    combine(paths, args.output / 'fig12_multitracklet_analysis.png')
    print(f'Saved Figure 12(a-c) and three component plots to {args.output}')


if __name__ == '__main__':
    main()
