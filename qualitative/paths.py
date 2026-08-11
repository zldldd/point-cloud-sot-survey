# -*- coding: utf-8 -*-
"""Path configuration for the qualitative experiments.

All raw-data and third-party paths are read from environment variables so the
pipeline is portable. Defaults fall back to the repository layout (external
tracker repos cloned under ``<repo>/external``) and to empty strings for the
large raw datasets, which must be set explicitly.

Recommended environment variables::

    PCSOT_KITTI_ROOT        KITTI tracking dataset root (contains
                            data_tracking_velodyne/ etc.)
    PCSOT_NUSCENES_ROOT     nuScenes dataset root (contains v1.0-mini/)
    PCSOT_OPEN3DSOT_DIR     Open3DSOT repo  (BAT / M2-Track)
    PCSOT_CXTRACK_DIR       CXTrack repo
    PCSOT_STNET_DIR         STNet repo
    PCSOT_TRACKANY3D_DIR    TrackAny3D repo
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repository root
QUALITATIVE_DIR = ROOT / "qualitative"
RESULTS_DIR = QUALITATIVE_DIR / "results"
EXTERNAL_DIR = ROOT / "external"                    # clone tracker repos here

KITTI_TRACKING_ROOT = Path(os.environ.get("PCSOT_KITTI_ROOT", ""))
NUSCENES_ROOT = Path(os.environ.get("PCSOT_NUSCENES_ROOT", ""))

OPEN3DSOT_DIR = Path(os.environ.get("PCSOT_OPEN3DSOT_DIR",
                                    str(EXTERNAL_DIR / "Open3DSOT-main")))
CXTRACK_DIR = Path(os.environ.get("PCSOT_CXTRACK_DIR",
                                  str(EXTERNAL_DIR / "cxtrack3d-main")))
STNET_DIR = Path(os.environ.get("PCSOT_STNET_DIR",
                                str(EXTERNAL_DIR / "STNet-main")))
TRACKANY3D_DIR = Path(os.environ.get("PCSOT_TRACKANY3D_DIR",
                                     str(EXTERNAL_DIR / "TrackAny3D-master")))


def require(env_name: str, path: Path) -> Path:
    """Return the path or raise a clear message if an env var is unset."""
    if not path:
        raise FileNotFoundError(
            f"Set the environment variable {env_name} (currently empty) "
            "to point at the required data / repository directory.")
    return path
