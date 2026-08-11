# -*- coding: utf-8 -*-
"""Benchmark comparison figures of the point-cloud SOT survey.

Reproduces from ``data/tables/``:
  * fig06.png -- KITTI per-category Success bars for representative methods
  * fig07.png -- cross-dataset Mean-Success heat map (KITTI / nuScenes /
                 Waymo-Vehicle / Waymo-Pedestrian)

Usage:  python scripts/plot_benchmarks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import TABLES_DIR, FIGURES_DIR, ensure_dirs, setup_plot

# Curated method set of fig06 (a subset of table5, spanning the paradigm
# generations). Kept explicit for reproducibility of the paper figure.
FIG06_METHODS = [
    "SC3D", "P2B", "MLVSNet", "V2B", "PTTR", "STNet",
    "M2-Track", "GLT-T", "CXTrack", "MoCUT",
]
FIG06_CATEGORIES = ["Car", "Pedestrian", "Van", "Cyclist"]
FIG06_COLORS = ["#4C78A8", "#F28E2B", "#59A14F", "#E45756"]


def _success(v: str) -> float:
    """Parse the Success part of a 'Success/Precision' cell like '41.3/57.9'."""
    if isinstance(v, float) and np.isnan(v):
        return np.nan
    return float(str(v).split("/")[0])


def _col(df: pd.DataFrame, prefix: str) -> str:
    """Find a column by prefix (headers carry frame counts, e.g. 'Car[6424]')."""
    for c in df.columns:
        if str(c).startswith(prefix):
            return c
    raise KeyError(f"No column starting with {prefix!r}")


def fig_kitti_per_category() -> None:
    df = pd.read_csv(TABLES_DIR / "table5_kitti_benchmark.csv",
                     encoding="utf-8-sig")
    df = df[df["Method"].isin(FIG06_METHODS)].set_index("Method")
    df = df.reindex(FIG06_METHODS)
    vals = {c: [_success(v) for v in df[_col(df, c)]] for c in FIG06_CATEGORIES}

    x = np.arange(len(FIG06_METHODS))
    w = 0.2
    fig, ax = plt.subplots(figsize=(12.5, 6))
    for i, (cat, color) in enumerate(zip(FIG06_CATEGORIES, FIG06_COLORS)):
        ax.bar(x + (i - 1.5) * w, vals[cat], w, label=cat, color=color, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(FIG06_METHODS, fontsize=10)
    ax.set_ylabel("Success (%)", fontsize=12)
    ax.set_ylim(0, 90)
    ax.legend(title="Category", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(FIGURES_DIR / "fig06.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig06.svg", bbox_inches="tight")
    plt.close(fig)


# Cross-dataset Mean-Success matrix. Values are the *Mean* Success reported by
# the original papers, consolidated under the CUTrack (arXiv:2401.11204)
# protocol; the same numbers appear in tables 5-7 of data/tables/.
CROSS_DATASET = pd.DataFrame(
    {
        "KITTI":     [31.2, 42.4, 45.7, 55.1, 58.4, 57.9, 64.7, 61.3, 62.9, 60.1, 67.5, 64.1, 65.8],
        "nuScenes":  [20.70, 36.48, None, 36.33, None, 44.50, None, None, 49.32, 44.42, None, None, 51.19],
        "Waymo-Veh": [None, 52.6, None, None, 57.6, None, None, 59.7, 61.1, None, 57.1, None, 61.9],
        "Waymo-Ped": [None, 17.9, None, None, 23.7, None, None, 25.5, 32.0, None, 30.7, None, 32.4],
    },
    index=["SC3D", "P2B", "MLVSNet", "PTT", "V2B", "PTTR", "TAT",
           "STNet", "M2-Track", "GLT-T", "CXTrack", "SyncTrack", "MoCUT"],
)


def fig_cross_dataset_heatmap() -> None:
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    sns.heatmap(CROSS_DATASET.astype(float), annot=True, fmt=".1f",
                cmap="YlGnBu", cbar_kws={"label": "Mean Success (%)"},
                linewidths=0.5, ax=ax)
    ax.set_ylabel("")
    ax.set_xlabel("")
    fig.savefig(FIGURES_DIR / "fig07.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig07.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    setup_plot()
    plt.rcParams["svg.fonttype"] = "path"
    fig_kitti_per_category()
    fig_cross_dataset_heatmap()
    print("Saved fig06.png, fig07.png (+svg).")


if __name__ == "__main__":
    main()
