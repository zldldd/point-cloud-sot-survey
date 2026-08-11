# -*- coding: utf-8 -*-
"""Central paths and plot styling for the point-cloud SOT survey figure scripts.

Everything is resolved relative to the repository root, so the scripts run from
anywhere as long as ``config`` is importable (run ``python scripts/plot_*.py``
from the repository root, or add the repo root to ``PYTHONPATH``).
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
LITERATURE_CSV = DATA_DIR / "literature" / "point_cloud_sot_master.csv"
TABLES_DIR = DATA_DIR / "tables"

OUTPUT_DIR = ROOT / "output"
FIGURES_DIR = OUTPUT_DIR / "figures"

QUALITATIVE_DIR = ROOT / "qualitative"
QUALITATIVE_RESULTS_DIR = QUALITATIVE_DIR / "results"


def ensure_dirs() -> None:
    """Create output directories if they do not exist yet."""
    for d in (OUTPUT_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Plot styling (self-contained replacement for the former Daimon runtime
# ``setup_plot`` -- no external runtime dependency).
# ---------------------------------------------------------------------------
_CJK_FONT_CANDIDATES = [
    # Windows
    r"C:\Windows\Fonts\simhei.ttf",        # SimHei
    r"C:\Windows\Fonts\msyh.ttc",          # Microsoft YaHei
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simsun.ttc",        # SimSun
    # macOS
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    # Linux
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
]


def setup_plot() -> None:
    """Configure matplotlib for headless, CJK-capable chart output.

    Registers a CJK-capable font when one is found on the system so that both
    English and Chinese labels render correctly. Never raises: if no CJK font
    is available, English-only figures still work.
    """
    import matplotlib

    matplotlib.use("Agg", force=True)

    import seaborn as sns
    from matplotlib import font_manager

    sns.set_theme()

    registered = False
    for fp in _CJK_FONT_CANDIDATES:
        p = Path(fp)
        if not p.is_file():
            continue
        try:
            font_manager.fontManager.addfont(str(p))
            name = font_manager.FontProperties(fname=str(p)).get_name()
            family = matplotlib.rcParams.get("font.sans-serif", [])
            if isinstance(family, str):
                family = [family]
            # Keep the Latin default (e.g. DejaVu Sans, which has a real bold
            # weight) first and append the CJK font at the end so it is used
            # only as a per-glyph fallback for Chinese characters.
            if name and name not in family:
                family.append(name)
            matplotlib.rcParams["font.sans-serif"] = family
            registered = True
        except Exception:  # noqa: BLE001 - best-effort font registration
            continue
        if registered:
            break

    matplotlib.rcParams["axes.unicode_minus"] = False
