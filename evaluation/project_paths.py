import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / 'data/evaluation'
RESULTS_DIR = Path(os.environ.get('PCSOT_RESULTS_DIR', ROOT / 'results/multitracklet'))
OUTPUT_DIR = Path(os.environ.get('PCSOT_OUTPUT_DIR', ROOT / 'output'))
EXTERNAL_DIR = Path(os.environ.get('PCSOT_EXTERNAL_DIR', ROOT / 'external'))
QUALITATIVE_DIR = ROOT / 'qualitative'
KITTI_ROOT = Path(os.environ.get('PCSOT_KITTI_ROOT', ROOT / 'data/raw/kitti/tracking'))
NUSCENES_ROOT = Path(os.environ.get('PCSOT_NUSCENES_ROOT', ROOT / 'data/raw/nuscenes'))
NUSCENES_METADATA = Path(os.environ.get('PCSOT_NUSCENES_METADATA_DIR', NUSCENES_ROOT))
CUDA_BIN = Path(os.environ.get('PCSOT_CUDA_BIN', EXTERNAL_DIR / 'cuda_extensions'))
