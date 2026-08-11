# -*- coding: utf-8 -*-
"""Statistics figures and tables of the point-cloud SOT survey.

Reproduces from ``data/literature/point_cloud_sot_master.csv``:
  * fig01.png       -- annual and cumulative publication volume (2010-2026)
  * fig020305.png   -- 3-in-1: (a) venue distribution, (b) paradigm evolution,
                       (c) tier share
  * fig04.png       -- KITTI Mean-Success evolution over publication years
and writes the underlying tables 1-4 to ``data/tables/``.

Usage:  python scripts/plot_statistics.py
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

# Allow running as `python scripts/plot_statistics.py` from the repo root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from config import LITERATURE_CSV, TABLES_DIR, FIGURES_DIR, ensure_dirs, setup_plot

YEARS = list(range(2010, 2027))  # 2010-2026

# ---------------------------------------------------------------------------
# Chinese -> English mappings used by the master CSV
# ---------------------------------------------------------------------------
VENUE_MAP = {
    "CVPR": "CVPR", "ICCV": "ICCV", "ECCV": "ECCV", "NeurIPS": "NeurIPS",
    "AAAI": "AAAI", "IJCAI": "IJCAI", "BMVC": "BMVC", "ACCV": "ACCV",
    "WACV": "WACV", "3DV": "3DV", "ICLR": "ICLR", "ACM MM": "ACM MM",
    "ICRA": "ICRA/IROS", "IROS": "ICRA/IROS",
    "IEEE T-ITS": "IEEE T-ITS", "IEEE TCSVT": "IEEE TCSVT", "TIM": "IEEE TIM",
    "IEEE TIM": "IEEE TIM", "IEEE TIV": "IEEE TIV", "IEEE TMM": "IEEE TMM",
    "IEEE Sensors J.": "IEEE Sensors J.", "Sensors": "Sensors (MDPI)",
    "Systems": "Systems", "IEEE RAL": "IEEE RAL", "IEEE Access": "IEEE Access",
    "IEEE SPL": "IEEE SPL", "IEEE TPAMI": "IEEE TPAMI",
    "IEEE Trans.": "IEEE Trans. (unspec.)",
    "CMC": "CMC", "arXiv": "arXiv", "arXiv/IJCAI": "ICLR",
    "Pattern Recognition": "Pattern Recognition",
    # grouped into "Others"
    "CAC": "Others", "CCC": "Others", "CCECE": "Others",
    "CVPR Workshops": "Others", "IEEE IV": "Others", "IROS Workshop": "Others",
    "ProQuest": "Others", "J. Electronic Imaging": "Others",
    "Springer PS": "Others",
}
VENUE_ORDER = [
    "CVPR", "ICCV", "ECCV", "NeurIPS", "AAAI", "IJCAI", "ICLR",
    "ICRA/IROS", "BMVC", "ACCV", "IEEE TIM", "IEEE RAL", "IEEE TCSVT",
    "IEEE T-ITS", "IEEE TIV", "IEEE TPAMI", "IEEE Sensors J.",
    "Sensors (MDPI)", "IEEE Access", "IEEE TMM", "IEEE Trans. (unspec.)",
    "Pattern Recognition", "Systems", "ACM MM", "arXiv", "CMC", "Others",
]

PARADIGM_MAP = {
    "传统方法": "Traditional", "早期点云": "Early point cloud",
    "相似性匹配": "Similarity matching", "运动建模": "Motion modeling",
    "注意力机制": "Attention", "时序记忆": "Temporal memory",
    "形状补全": "Shape completion", "混合范式": "Hybrid",
    "多模态": "Multi-modal", "统一模型": "Unified model",
    "轻量化": "Lightweight", "跨模态蒸馏": "Cross-modal distillation",
    "预训练": "Pre-training", "鲁棒性分析": "Robustness analysis",
    "综述": "Survey", "检测跟踪联合": "Joint det. & tracking",
    "LLM驱动": "LLM-driven",
}
PARADIGM_ORDER = [
    "Traditional", "Early point cloud", "Similarity matching", "Motion modeling",
    "Attention", "Temporal memory", "Shape completion", "Hybrid", "Multi-modal",
    "Unified model", "Lightweight", "Cross-modal distillation", "Pre-training",
    "Robustness analysis", "Survey", "Joint det. & tracking", "LLM-driven",
]
PARADIGM_COLORS = [
    "#9C9C9C", "#B7B7A4", "#4C78A8", "#E45756", "#F28E2B", "#76B7B2",
    "#59A14F", "#EDC948", "#B07AA1", "#FF9DA7", "#86BCB6", "#D37295",
    "#FABFD2", "#79706E", "#BAB0AC", "#D4A6C8", "#2CA02C",
]

TOP_VENUES = [
    "CVPR", "ICCV", "ECCV", "NeurIPS", "AAAI", "IJCAI", "ICLR",
    "ICRA/IROS", "BMVC", "ACCV", "ACM MM",
]
JOURNAL_VENUES = [
    "IEEE TIM", "IEEE TCSVT", "IEEE T-ITS", "IEEE TIV", "IEEE TPAMI",
    "IEEE RAL", "IEEE Sensors J.", "Sensors (MDPI)", "IEEE Access",
    "IEEE SPL", "IEEE TMM", "IEEE Trans. (unspec.)", "CMC",
    "Pattern Recognition", "Systems",
]

# KITTI Mean-Success evolution (values reported by the original papers,
# consolidated under the CUTrack (arXiv:2401.11204) protocol).
KITTI_EVOLUTION = [
    ("SC3D", 2019, 31.2), ("P2B", 2020, 42.4), ("MLVSNet", 2021, 45.7),
    ("PTT", 2021, 55.1), ("V2B", 2021, 58.4), ("PTTR", 2022, 57.9),
    ("TAT", 2022, 64.7), ("STNet", 2022, 61.3), ("M2-Track", 2022, 62.9),
    ("DMT", 2023, 55.1), ("GLT-T", 2023, 60.1), ("OSP2B", 2023, 60.5),
    ("SyncTrack", 2023, 64.1), ("MoCUT", 2024, 65.8), ("CXTrack", 2023, 67.5),
]


def load_core() -> pd.DataFrame:
    df = pd.read_csv(LITERATURE_CSV, encoding="utf-8-sig")
    core = df[df["role"] == "core"].copy()
    core["year"] = core["year"].astype(int)
    core["venue_group"] = core["venue"].map(lambda v: VENUE_MAP.get(v, "Others"))
    core["paradigm_en"] = core["paradigm"].map(lambda p: PARADIGM_MAP.get(p, p))
    return core


# ---------------------------------------------------------------------------
# Tables 1-4
# ---------------------------------------------------------------------------
def write_stats_tables(core: pd.DataFrame, kdf: pd.DataFrame) -> None:
    cnt = Counter(core["year"])
    year_df = pd.DataFrame({"year": YEARS,
                            "annual": [cnt.get(y, 0) for y in YEARS]})
    year_df["cumulative"] = year_df["annual"].cumsum()
    year_df.to_csv(TABLES_DIR / "table1_annual_stats.csv",
                   index=False, encoding="utf-8-sig")

    vc = Counter(core["venue_group"])
    order = [o for o in VENUE_ORDER if o in vc]
    venue_df = pd.DataFrame({"venue": order, "n": [vc[o] for o in order]})
    venue_df.to_csv(TABLES_DIR / "table2_venue_stats.csv",
                    index=False, encoding="utf-8-sig")

    para_year = core.groupby(["year", "paradigm_en"]).size().unstack(fill_value=0)
    para_year = para_year.reindex(index=YEARS, fill_value=0)
    para_year = para_year[[c for c in PARADIGM_ORDER if c in para_year.columns]]
    para_year.to_csv(TABLES_DIR / "table3_paradigm_by_year.csv",
                     encoding="utf-8-sig")

    kdf.to_csv(TABLES_DIR / "table4_kitti_evolution.csv",
               index=False, encoding="utf-8-sig")


# ---------------------------------------------------------------------------
# fig01: annual + cumulative publications
# ---------------------------------------------------------------------------
def fig_annual(year_df: pd.DataFrame) -> None:
    fig, ax1 = plt.subplots(figsize=(11, 5.5))
    bars = ax1.bar(year_df["year"], year_df["annual"], color="#4C78A8",
                   alpha=0.85, width=0.62, label="Annual publications")
    for b, v in zip(bars, year_df["annual"]):
        if v > 0:
            ax1.text(b.get_x() + b.get_width() / 2, v + 0.15, str(v),
                     ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.set_xlabel("Year", fontsize=12)
    ax1.set_ylabel("Annual publications", fontsize=12)
    ax1.set_xticks(YEARS)
    ax1.set_ylim(0, max(year_df["annual"]) * 1.35)
    ax2 = ax1.twinx()
    ax2.plot(year_df["year"], year_df["cumulative"], color="#E45756",
             marker="o", lw=2.4, ms=5.5, label="Cumulative publications")
    ax2.set_ylabel("Cumulative publications", fontsize=12, color="#E45756")
    ax2.tick_params(axis="y", labelcolor="#E45756")
    ax2.grid(False)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=10)
    fig.savefig(FIGURES_DIR / "fig01.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# fig04: KITTI Mean-Success evolution
# ---------------------------------------------------------------------------
def fig_kitti_evolution(kdf: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 6))
    best = kdf.groupby("year")["KITTI_Mean_Success"].max()
    ax.plot(best.index, best.values, color="#E45756", lw=2.2, ls="--",
            marker="D", ms=7, label="Best of the year (envelope)")
    jitter = np.random.RandomState(0).uniform(-0.13, 0.13, len(kdf))
    ax.scatter(kdf["year"] + jitter, kdf["KITTI_Mean_Success"], s=90,
               color="#4C78A8", alpha=0.85, zorder=5, edgecolor="white",
               label="Representative methods")
    for _, r in kdf.iterrows():
        ax.annotate(r["method"], (r["year"], r["KITTI_Mean_Success"]),
                    textcoords="offset points", xytext=(0, 8), ha="center",
                    fontsize=8.6)
    ax.set_xlabel("Publication year", fontsize=12)
    ax.set_ylabel("KITTI Mean Success (%)", fontsize=12)
    ax.set_ylim(25, 80)
    ax.legend(fontsize=10, loc="lower right")
    fig.savefig(FIGURES_DIR / "fig04.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# fig020305: 3-in-1 (a) venue (b) paradigm (c) tier
# ---------------------------------------------------------------------------
def fig_3in1(core: pd.DataFrame) -> None:
    vc = Counter(core["venue_group"])
    order = [o for o in VENUE_ORDER if o in vc]
    venue_df = pd.DataFrame({"venue": order, "n": [vc[o] for o in order]})

    para_year = core.groupby(["year", "paradigm_en"]).size().unstack(fill_value=0)
    para_year = para_year.reindex(index=YEARS, fill_value=0)
    para_year = para_year[[c for c in PARADIGM_ORDER if c in para_year.columns]]

    top = sum(vc.get(k, 0) for k in TOP_VENUES)
    jr = sum(vc.get(k, 0) for k in JOURNAL_VENUES)
    other = len(core) - top - jr

    fig = plt.figure(figsize=(11.5, 12.8))
    gs = fig.add_gridspec(2, 5, height_ratios=[1.05, 0.85],
                          hspace=0.28, wspace=0.55)

    # (a) venue distribution
    ax1 = fig.add_subplot(gs[0, :])
    ypos = np.arange(len(venue_df))
    ax1.barh(ypos, venue_df["n"], color="#59A14F", alpha=0.9)
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(venue_df["venue"], fontsize=9)
    ax1.invert_yaxis()
    for i, v in enumerate(venue_df["n"]):
        ax1.text(v + 0.08, i, str(v), va="center", fontsize=9, fontweight="bold")
    ax1.set_xlabel("Number of papers", fontsize=10.5)
    ax1.set_xlim(0, max(venue_df["n"]) * 1.16)
    ax1.set_title("(a)", fontsize=12.5, loc="left", fontweight="bold")

    # (b) paradigm evolution (stacked bars)
    ax2 = fig.add_subplot(gs[1, 0:3])
    bottom = np.zeros(len(para_year))
    for i, col in enumerate(para_year.columns):
        vals = para_year[col].values
        ax2.bar(para_year.index, vals, bottom=bottom, label=col,
                color=PARADIGM_COLORS[i % len(PARADIGM_COLORS)], width=0.66,
                edgecolor="white", linewidth=0.5)
        bottom += vals
    ax2.set_xlabel("Year", fontsize=10.5)
    ax2.set_ylabel("Publications", fontsize=10.5)
    ax2.set_xticks(YEARS)
    ax2.set_xticklabels(YEARS, fontsize=8.5)
    ax2.legend(ncol=3, fontsize=6.5, loc="upper left", framealpha=0.9)
    ax2.set_title("(b)", fontsize=12.5, loc="left", fontweight="bold")

    # (c) tier share (pie)
    ax3 = fig.add_subplot(gs[1, 3:])
    ax3.pie([top, jr, other],
            labels=[f"Top conferences\n({top})", f"Journals/Trans.\n({jr})",
                    f"Preprints & others\n({other})"],
            autopct="%1.1f%%", colors=["#4C78A8", "#59A14F", "#B7B7A4"],
            startangle=110, textprops={"fontsize": 9.5},
            wedgeprops={"edgecolor": "white", "linewidth": 1.5}, radius=1.15)
    ax3.set_title("(c)", fontsize=12.5, loc="left", fontweight="bold")

    fig.savefig(FIGURES_DIR / "fig020305.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / "fig020305.svg", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ensure_dirs()
    setup_plot()
    plt.rcParams["svg.fonttype"] = "path"

    core = load_core()
    kdf = pd.DataFrame(KITTI_EVOLUTION,
                       columns=["method", "year", "KITTI_Mean_Success"])

    write_stats_tables(core, kdf)

    cnt = Counter(core["year"])
    year_df = pd.DataFrame({"year": YEARS,
                            "annual": [cnt.get(y, 0) for y in YEARS]})
    year_df["cumulative"] = year_df["annual"].cumsum()

    fig_annual(year_df)
    fig_kitti_evolution(kdf)
    fig_3in1(core)
    print("Saved fig01.png, fig04.png, fig020305.png(+svg) and tables 1-4.")


if __name__ == "__main__":
    main()
