"""Environment-driven paths for the real-data experiments."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUALITATIVE_DIR = ROOT / 'qualitative'
RESULTS_DIR = QUALITATIVE_DIR / 'results'
EXTERNAL_DIR = ROOT / 'external'
KITTI_TRACKING_ROOT = Path(os.environ['PCSOT_KITTI_ROOT']) if os.environ.get('PCSOT_KITTI_ROOT') else None
NUSCENES_ROOT = Path(os.environ['PCSOT_NUSCENES_ROOT']) if os.environ.get('PCSOT_NUSCENES_ROOT') else None
OPEN3DSOT_DIR = Path(os.environ.get('PCSOT_OPEN3DSOT_DIR', EXTERNAL_DIR / 'Open3DSOT-main'))
CXTRACK_DIR = Path(os.environ.get('PCSOT_CXTRACK_DIR', EXTERNAL_DIR / 'cxtrack3d-main'))
STNET_DIR = Path(os.environ.get('PCSOT_STNET_DIR', EXTERNAL_DIR / 'STNet-main'))
TRACKANY3D_DIR = Path(os.environ.get('PCSOT_TRACKANY3D_DIR', EXTERNAL_DIR / 'TrackAny3D-master'))


def require(env_name: str, path: Path | None) -> Path:
    if path is None:
        raise FileNotFoundError(f'Set {env_name} to the required dataset or repository directory.')
    if not path.is_dir():
        raise FileNotFoundError(f'{env_name} does not identify an existing directory: {path}')
    return path


def nuscenes_metadata(root: str | Path) -> Path:
    configured = os.environ.get('PCSOT_NUSCENES_METADATA_DIR')
    if configured:
        path = Path(configured)
    else:
        version = os.environ.get('PCSOT_NUSCENES_VERSION')
        path = Path(root) / version if version else Path(root)
    if not (path / 'instance.json').is_file():
        raise FileNotFoundError(f'No instance.json in {path}. Set PCSOT_NUSCENES_METADATA_DIR to the metadata directory.')
    return path
