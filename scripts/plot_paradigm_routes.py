# -*- coding: utf-8 -*-
"""Paradigm route diagrams of the point-cloud SOT survey (fig04-fig06 and fig15).

Reproduces the technical-route diagrams:
  * fig04.png -- similarity-matching (Siamese) paradigm
  * fig05.png -- motion-centric paradigm
  * fig06.png -- attention (Transformer) paradigm
  * fig15.png -- possible LLM-assisted scene-adaptive route (outlook)

These are schematic diagrams drawn with pure matplotlib (no image assets).

Usage:  python scripts/plot_paradigm_routes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
from config import FIGURES_DIR, ensure_dirs, setup_plot

rng = np.random.RandomState(7)

C = {
    "input": "#DCE9F7", "backbone": "#B8CCE4", "fusion": "#FCD9B6",
    "head": "#C5E0B4", "output": "#F4B8B8", "aux": "#E2D5F1",
    "llm": "#FFE699", "tool": "#D9E1F2", "mem": "#D0CECE", "dash": "#7F7F7F",
}


def rbox(ax, x, y, w, h, text, fc, ec="#44546A", fs=10.5, bold=True,
         ls="-", lw=1.4):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
                       fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=3)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal", zorder=4, linespacing=1.5)


def arrow(ax, p1, p2, color="#44546A", lw=1.8, ls="-", label=None, fs=9,
          lab_off=(0, 1.2), connectionstyle="arc3,rad=0"):
    a = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=16, color=color,
                        lw=lw, linestyle=ls, zorder=2,
                        connectionstyle=connectionstyle)
    ax.add_patch(a)
    if label:
        mx = (p1[0] + p2[0]) / 2 + lab_off[0]
        my = (p1[1] + p2[1]) / 2 + lab_off[1]
        ax.text(mx, my, label, ha="center", va="center", fontsize=fs,
                color=color, zorder=4,
                bbox=dict(fc="white", ec="none", alpha=0.85, pad=0.8))


def pc_icon(ax, cx, cy, s=1.0, n=42, color="#2E75B6", box=True):
    pts = rng.normal(0, 1, (n, 2)) * s
    pts[:, 0] *= 1.6
    ax.scatter(pts[:, 0] + cx, pts[:, 1] + cy, s=7, c=color, alpha=0.85,
               zorder=4, linewidths=0)
    if box:
        ax.add_patch(plt.Rectangle((cx - 1.9 * s, cy - 1.25 * s), 3.8 * s,
                                   2.5 * s, fill=False, ec="#00a050", lw=1.6,
                                   zorder=4))


def bbox3d_icon(ax, cx, cy, s=1.0, color="#C00000"):
    dx, dy, dz = 2.2 * s, 1.1 * s, 0.9 * s
    for (x0, y0) in [(0, 0), (0, dy), (dx, 0), (dx, dy)]:
        ax.plot([cx + x0, cx + x0 + dz], [cy + y0, cy + y0 + dz],
                color=color, lw=1.5, zorder=4)
    for (x0, y0, x1, y1) in [(0, 0, dx, 0), (0, dy, dx, dy), (0, 0, 0, dy),
                             (dx, 0, dx, dy), (dz, dz, dz + dx, dz),
                             (dz, dz + dy, dz + dx, dz + dy),
                             (dz, dz, dz, dz + dy),
                             (dz + dx, dz, dz + dx, dz + dy)]:
        ax.plot([cx + x0, cx + x1], [cy + y0, cy + y1], color=color, lw=1.5,
                zorder=4)


def new_canvas(w=15.5, h=8.6):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(FIGURES_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIGURES_DIR / f"{name}.svg", bbox_inches="tight")
    plt.close(fig)


# ===================== fig04: similarity-matching (Siamese) paradigm =========
def fig04():
    fig, ax = new_canvas()
    rbox(ax, 41, 47, 18, 6, "Template point cloud\n(first + previous frame)",
         C["input"], fs=8.5)
    pc_icon(ax, 50, 44.5, 0.75)
    rbox(ax, 41, 20, 18, 6, "Search-area point cloud\n(current frame)",
         C["input"], fs=8.5)
    pc_icon(ax, 50, 17.5, 0.75)
    rbox(ax, 40, 36.5, 20, 7, "Shared-weight backbone\nPointNet++ / voxel-BEV",
         C["backbone"], fs=9.5)
    rbox(ax, 40, 6.5, 20, 7, "Shared-weight backbone\nPointNet++ / voxel-BEV",
         C["backbone"], fs=9.5)
    arrow(ax, (50, 47), (50, 43.8))
    arrow(ax, (50, 26), (50, 30), connectionstyle="arc3,rad=0")
    arrow(ax, (50, 20), (50, 13.8))
    rbox(ax, 40, 25.5, 20, 6, "Feature enhancement / cross-correlation\n"
                              "(cosine similarity, box-aware, attention)",
         C["fusion"], fs=8)
    arrow(ax, (50, 36.5), (50, 31.8))
    arrow(ax, (50, 13.5), (50, 25.2), connectionstyle="arc3,rad=-0.35")
    rbox(ax, 66, 25.5, 15, 6, "Hough voting for\npotential centers",
         C["fusion"], fs=9)
    arrow(ax, (60.2, 28.5), (65.8, 28.5))
    rbox(ax, 84, 25.5, 14, 6, "3D RPN\nproposal + verification",
         C["head"], fs=9)
    arrow(ax, (81.2, 28.5), (83.8, 28.5))
    bbox3d_icon(ax, 86, 17.5, 1.0)
    ax.text(91, 15.5, r"Tracked box ($x, y, z, \theta$)", fontsize=10,
            fontweight="bold", color="#C00000")
    arrow(ax, (91, 25.2), (91, 20.5))
    rbox(ax, 8, 25.5, 20, 6, "Geometric-prior regularization\n"
                             "(shape completion / BoxCloud)", C["aux"], fs=8.5)
    arrow(ax, (28.2, 28.5), (39.8, 28.5), color="#7030A0", ls="--")
    rbox(ax, 8, 6.5, 20, 6, "Template update strategy\n"
                            "(first frame + history aggregation)", C["aux"],
         fs=8.5)
    arrow(ax, (18, 12.8), (44, 20), color="#7030A0", ls="--",
          connectionstyle="arc3,rad=0.25")
    handles = [Line2D([], [], color="#44546A", lw=2, label="Forward data flow"),
               Line2D([], [], color="#7030A0", lw=2, ls="--",
                      label="Prior/update (training regularizer)")]
    ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.95)
    save(fig, "fig04")


# ===================== fig05: motion-centric paradigm ========================
def fig05():
    fig, ax = new_canvas()
    rbox(ax, 5, 40, 16, 6, "Frame t−1\ntarget points", C["input"], fs=9)
    pc_icon(ax, 13, 37.5, 0.7)
    rbox(ax, 5, 22, 16, 6, "Frame t\nsearch points", C["input"], fs=9)
    pc_icon(ax, 13, 19.5, 0.7)
    rbox(ax, 26, 31, 16, 8, "Channel concat.\n+ timestamp/mask",
         C["backbone"], fs=9)
    arrow(ax, (21.2, 43), (27, 37), connectionstyle="arc3,rad=0.2")
    arrow(ax, (21.2, 25), (27, 33), connectionstyle="arc3,rad=-0.2")
    rbox(ax, 47, 31, 17, 8, "Spatio-temporal segmentation\n"
                            "(point-wise foreground/\nbackground)",
         C["backbone"], fs=8)
    arrow(ax, (42.2, 35), (46.8, 35))
    rbox(ax, 69, 31, 15, 8, "Motion MLP\n($\\Delta x, \\Delta y, \\Delta z, \\Delta\\theta$)",
         C["fusion"], fs=9)
    arrow(ax, (64.2, 35), (68.8, 35))
    rbox(ax, 26, 8, 20, 7, "Motion-assisted shape completion\n"
                           "(adjacent-frame aggregation)", C["aux"], fs=8)
    arrow(ax, (55.5, 30.8), (40, 15.2), color="#7030A0", ls="--",
          connectionstyle="arc3,rad=0.25")
    rbox(ax, 64, 8, 20, 7, "Box update\n$B(t) = B(t-1) \\oplus \\Delta B$",
         C["head"], fs=10)
    arrow(ax, (46.2, 11.5), (63.8, 11.5), color="#7030A0", ls="--")
    arrow(ax, (76.5, 30.8), (76.5, 15.2))
    bbox3d_icon(ax, 88, 20, 1.0)
    ax.text(93, 18, r"Tracked box ($x, y, z, \theta$)", fontsize=10,
            fontweight="bold", color="#C00000")
    arrow(ax, (84.2, 11.5), (89, 20.5), connectionstyle="arc3,rad=-0.3")
    rbox(ax, 40, 47, 40, 5,
         "No appearance matching; naturally suited to sparse, textureless scenes",
         "#EAF3E2", fs=9.5, bold=False)
    handles = [Line2D([], [], color="#44546A", lw=2, label="Forward data flow"),
               Line2D([], [], color="#7030A0", lw=2, ls="--",
                      label="Optional refinement (M2-Track stage 2)")]
    ax.legend(handles=handles, loc="lower left", fontsize=9, framealpha=0.95)
    save(fig, "fig05")


# ===================== fig06: attention (Transformer) paradigm ===============
def fig06():
    fig, ax = new_canvas()
    rbox(ax, 4, 40, 15, 6, "Template\npoint cloud", C["input"], fs=9)
    pc_icon(ax, 11.5, 37.5, 0.65)
    rbox(ax, 4, 22, 15, 6, "Search-area\npoint cloud", C["input"], fs=9)
    pc_icon(ax, 11.5, 19.5, 0.65)
    rbox(ax, 24, 31, 16, 8, "Backbone encoding\n(point/voxel/pillar)",
         C["backbone"], fs=9)
    arrow(ax, (19.2, 43), (26, 39.5), connectionstyle="arc3,rad=0.2")
    arrow(ax, (19.2, 25), (26, 34), connectionstyle="arc3,rad=-0.2")
    rbox(ax, 45, 40, 21, 7, "Intra-frame self-attention\n"
                            "(local geometry enhancement)", C["fusion"], fs=8.5)
    rbox(ax, 45, 22, 21, 7, "Inter-frame cross-attention\n"
                            "(template $\\leftrightarrow$ search area)", C["fusion"], fs=8.5)
    arrow(ax, (40.2, 36), (45, 41), connectionstyle="arc3,rad=0.15")
    arrow(ax, (40.2, 33.5), (45, 27.5), connectionstyle="arc3,rad=-0.1")
    arrow(ax, (55.5, 39.8), (55.5, 29.2))
    rbox(ax, 72, 31, 13, 8, "Centerness-weighted\n/ voting localization\nhead",
         C["head"], fs=8)
    arrow(ax, (66.2, 25.5), (72, 32.5), connectionstyle="arc3,rad=-0.15")
    rbox(ax, 45, 8, 24, 6, "Historical context propagation\n"
                           "(target centers / memory bank)", C["aux"], fs=8.5)
    arrow(ax, (57, 14.2), (57, 21.8), color="#7030A0", ls="--")
    arrow(ax, (69.2, 11), (76, 30.8), color="#7030A0", ls="--",
          connectionstyle="arc3,rad=-0.2")
    bbox3d_icon(ax, 89, 20, 1.0)
    ax.text(94, 18, "Tracked box", fontsize=10, fontweight="bold",
            color="#C00000")
    arrow(ax, (85.2, 35), (91, 23.5), connectionstyle="arc3,rad=-0.2")
    rbox(ax, 4, 8, 22, 6, "Relation-aware sampling\n"
                          "(keep highly correlated foreground)", C["aux"],
         fs=8)
    arrow(ax, (26.2, 11), (40, 30.8), color="#7030A0", ls="--",
          connectionstyle="arc3,rad=0.2")
    handles = [Line2D([], [], color="#44546A", lw=2, label="Forward data flow"),
               Line2D([], [], color="#7030A0", lw=2, ls="--",
                      label="Temporal context / sampling augmentation")]
    ax.legend(handles=handles, loc="lower right", fontsize=9, framealpha=0.95)
    save(fig, "fig06")


# ===================== fig15: possible LLM-driven route ======================
def fig15():
    fig, ax = new_canvas(15.5, 9.2)
    ax.set_ylim(0, 60)
    ax.add_patch(FancyBboxPatch((1.5, 1.5), 97, 53,
                                boxstyle="round,pad=0.5,rounding_size=1.2",
                                fc="none", ec=C["dash"], lw=1.6, ls="--",
                                zorder=1))
    rbox(ax, 4, 44, 28, 8, "1. Scene perception & description\n"
                           "Statistical probes + point-cloud foundation\n"
                           "model → scene semantics (sparsity, occlusion,\n"
                           "weather, compute budget)", C["input"], fs=8)
    pc_icon(ax, 12, 41.5, 0.55, color="#2E75B6")
    rbox(ax, 38, 44, 26, 8, "2. LLM decision hub (envisioned)\n"
                            "Scene understanding, tool selection,\n"
                            "parameter configuration (structured\n"
                            "decisions via function calling)", C["llm"], fs=8)
    arrow(ax, (32.2, 48), (37.8, 48), label="scene\ndescription", fs=7.5,
          lab_off=(0, 3.6))
    ax.add_patch(FancyBboxPatch((4, 22), 60, 16,
                                boxstyle="round,pad=0.4,rounding_size=1.0",
                                fc="#F2F6FC", ec="#8EAADB", lw=1.2, zorder=1))
    ax.text(34, 36.2, "3. Tool layer: Tracker Zoo (heterogeneous, replaceable)",
            fontsize=9.5, fontweight="bold", ha="center", zorder=4)
    rbox(ax, 6, 29.5, 12, 4.5, "Matching\nBAT/STNet", C["tool"], fs=8)
    rbox(ax, 20.5, 29.5, 12, 4.5, "Motion\nM2/FocusTrack", C["tool"], fs=8)
    rbox(ax, 35, 29.5, 12, 4.5, "Attention\nCXTrack", C["tool"], fs=8)
    rbox(ax, 49.5, 29.5, 12, 4.5, "Unified\nTrackAny3D", C["tool"], fs=8)
    rbox(ax, 6, 23.5, 17, 4.5, "Shape completer", C["aux"], fs=8.5)
    rbox(ax, 26, 23.5, 17, 4.5, "Failure re-detector", C["aux"], fs=8.5)
    rbox(ax, 46, 23.5, 17, 4.5, "Temporal memory bank", C["aux"], fs=8)
    arrow(ax, (51, 43.8), (40, 38.6), connectionstyle="arc3,rad=0.25",
          label="select/configure", fs=7.5, lab_off=(8, 1))
    rbox(ax, 70, 30, 27, 8, "4. Tracking execution & output\n"
                            "Per-frame boxes + confidence estimation\n"
                            "(geometric accuracy guaranteed by\n"
                            "dedicated trackers)", C["head"], fs=8)
    arrow(ax, (64.2, 31.5), (69.8, 33), label="invoke", fs=7.5, lab_off=(1, 1.5))
    bbox3d_icon(ax, 90, 22, 0.75)
    rbox(ax, 70, 8, 27, 8, "5. Experience memory (RAG)\n"
                           "Scene descriptions of failure events +\n"
                           "decision outcomes → retrieval-augmented\n"
                           "future decisions", C["mem"], fs=8)
    arrow(ax, (83.5, 29.8), (83.5, 16.4), label="confidence /\nfailure events",
          fs=7.5, lab_off=(10.5, 0))
    arrow(ax, (69.8, 12), (44, 43.6), color="#7030A0", ls="--",
          connectionstyle="arc3,rad=0.35", label="experience\nfeedback",
          fs=7.5, lab_off=(18, -7))
    rbox(ax, 4, 8, 60, 8, "6. Model variability (envisioned): one foundation "
                          "model + hot-swappable scene adapters\n"
                          "(LoRA/Prompt); or an LLM router dynamically "
                          "switching within the Tracker Zoo\n"
                          "(hysteresis against oscillation + switch auditing)",
         "#FFF2CC", fs=8.5)
    arrow(ax, (34, 22), (34, 16.4))
    ax.text(50, 3.2,
            "Note: an exploratory outlook proposed in this paper; candidate "
            "techniques exist for each module, but no complete implementation "
            "has been reported yet.",
            fontsize=8.5, ha="center", color="#7F7F7F", style="italic")
    save(fig, "fig15")


def main() -> None:
    ensure_dirs()
    setup_plot()
    plt.rcParams["svg.fonttype"] = "path"
    fig04()
    fig05()
    fig06()
    fig15()
    print("Saved fig04-fig06 and fig15.png (+svg).")


if __name__ == "__main__":
    main()
