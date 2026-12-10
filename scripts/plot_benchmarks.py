"""Reproduce the current Figure 7: KITTI evolution and cross-benchmark evidence."""
import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont
from config import BENCHMARK_DIR, ensure_dirs, setup_plot

BLUE, RED = '#4C78A8', '#E45756'
SCATTER_METHODS = ['SC3D', 'P2B', 'V2B', 'PTTR', 'TAT', 'STNet', 'M2-Track', 'CXTrack', 'MBPTrack', 'SyncTrack', 'M3SOT', 'StreamTrack', 'VoxelTrack', 'HVTrack', 'MoCUT', 'P2P', 'FocusTrack', 'TrackAny3D', 'CompTrack', 'SiamMo', 'PointRePar']
HEATMAP_METHODS = ['P2B', 'M2-Track', 'CXTrack', 'MBPTrack', 'PTTR++', 'StreamTrack', 'HVTrack', 'MoCUT', 'P2P-voxel', 'FocusTrack', 'TrackAny3D', 'CompTrack', 'SiamMo', 'PointRePar-CU', 'UniKPT']
LABEL_POSITIONS = {'SC3D': (2019, 32.2), 'P2B': (2020, 43.2), 'V2B': (2021, 59.7), 'PTTR': (2021.62, 56.6), 'STNet': (2021.78, 59.5), 'M2-Track': (2022.12, 61.5), 'TAT': (2022.16, 65.4), 'MBPTrack': (2022.94, 71.9), 'CXTrack': (2023.04, 66.7), 'SyncTrack': (2023.08, 63.0), 'M3SOT': (2023.60, 69.1), 'StreamTrack': (2024.50, 69.5), 'VoxelTrack': (2023.65, 71.5), 'HVTrack': (2023.62, 63.5), 'MoCUT': (2024.25, 64.7), 'SiamMo': (2024.06, 74.0), 'P2P': (2025.05, 73.3), 'FocusTrack': (2025.25, 70.5), 'TrackAny3D': (2025.08, 65.7), 'CompTrack': (2025.80, 70.0), 'PointRePar': (2026.07, 73.5)}


def pair(value):
    if pd.isna(value) or str(value) == 'n.r.':
        return np.nan, np.nan
    left, right = str(value).split('/')
    return float(left), float(right)


def indexed(path):
    frame = pd.read_csv(path, encoding='utf-8-sig')
    assert not frame.Method.duplicated().any(), path
    return frame.set_index('Method', drop=False)


def evolution(kitti):
    points = [(method, int(re.search(r'20\d{2}', kitti.loc[method, 'Venue']).group()), pair(kitti.loc[method, 'Mean'])[0]) for method in SCATTER_METHODS]
    fig, ax = plt.subplots(figsize=(12, 7))
    groups = defaultdict(list)
    for point in points:
        groups[point[1]].append(point)
    for year, methods in groups.items():
        methods.sort(key=lambda point: point[2])
        for index, (method, _, value) in enumerate(methods):
            x = year + (index - (len(methods) - 1) / 2) * .07
            ax.scatter(x, value, s=68, color=BLUE, alpha=.85, edgecolor='white', zorder=5)
            label_x, label_y = LABEL_POSITIONS[method]
            ax.annotate(method, (x, value), xytext=(label_x, label_y), ha='center', fontsize=7.5, arrowprops={'arrowstyle': '-', 'color': '#888888', 'lw': .35})
    best = {year: max(point[2] for point in methods) for year, methods in groups.items()}
    ax.plot(list(best), list(best.values()), color=RED, lw=2, ls='--', marker='D', ms=6, label='Best displayed report of the year')
    ax.scatter([], [], s=65, color=BLUE, label='Representative methods')
    ax.set(xlabel='Publication year', ylabel='KITTI Mean Success (%)', xlim=(2018.55, 2026.55), ylim=(25, 80), xticks=range(2019, 2027))
    ax.legend(loc='lower right', fontsize=9)
    return fig


def heatmap(kitti, nuscenes, waymo):
    values = np.full((len(HEATMAP_METHODS), 3), np.nan)
    for index, method in enumerate(HEATMAP_METHODS):
        kitti_method = 'PointRePar' if method == 'PointRePar-CU' else ('P2P' if method == 'P2P-voxel' else method)
        if kitti_method in kitti.index:
            values[index, 0] = pair(kitti.loc[kitti_method, 'Mean'])[0]
        if method in nuscenes.index:
            values[index, 1] = pair(nuscenes.loc[method, 'Mean'])[0]
        if method in waymo.index:
            values[index, 2] = pair(waymo.loc[method, 'Vehicle-Avg'])[0]
    fig, ax = plt.subplots(figsize=(9, 9))
    image = ax.imshow(values, aspect='auto', cmap='YlGnBu', vmin=15, vmax=75)
    ax.set_xticks(range(3), ['KITTI\nseparate training', 'nuScenes\nseparate training', 'Waymo Vehicle\nunchanged KITTI weights'])
    ax.set_yticks(range(len(HEATMAP_METHODS)), HEATMAP_METHODS)
    for row in range(len(HEATMAP_METHODS)):
        for column in range(3):
            value = values[row, column]
            ax.text(column, row, 'n.r.' if np.isnan(value) else f'{value:.1f}', ha='center', va='center', fontsize=8.5, color='black' if np.isnan(value) or value < 52 else 'white')
    fig.colorbar(image, ax=ax, label='Mean Success (%)')
    fig.tight_layout()
    return fig


def combine(paths, output):
    images = [Image.open(path).convert('RGB') for path in paths]
    height = 1200
    images = [image.resize((round(image.width * height / image.height), height), Image.Resampling.LANCZOS) for image in images]
    gap, label_height = 30, 70
    canvas = Image.new('RGB', (sum(image.width for image in images) + gap * (len(images) - 1), height + label_height), 'white')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.truetype(font_manager.findfont('DejaVu Sans'), 36)
    x = 0
    for index, image in enumerate(images):
        draw.text((x + image.width / 2, label_height / 2), f'({chr(97 + index)})', font=font, fill='black', anchor='mm')
        canvas.paste(image, (x, label_height))
        x += image.width + gap
    canvas.save(output, dpi=(300, 300))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ensure_dirs())
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    setup_plot()
    kitti = indexed(BENCHMARK_DIR / 'kitti.csv')
    nuscenes = indexed(BENCHMARK_DIR / 'nuscenes.csv')
    waymo = indexed(BENCHMARK_DIR / 'waymo.csv')
    first = args.output / 'fig07a_kitti_evolution.png'
    second = args.output / 'fig07b_cross_benchmark_heatmap.png'
    evolution(kitti).savefig(first, dpi=300, bbox_inches='tight')
    heatmap(kitti, nuscenes, waymo).savefig(second, dpi=300)
    combine([first, second], args.output / 'fig07_cross_benchmark.png')
    plt.close('all')
    print(f'Saved Figure 7(a,b) and two component plots to {args.output}')


if __name__ == '__main__':
    main()
