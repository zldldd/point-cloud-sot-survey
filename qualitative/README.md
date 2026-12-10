# Qualitative real-scene experiments (Figures 8–11)

The qualitative pipeline runs **BAT, M2-Track, STNet, CXTrack, and TrackAny3D** with official pretrained weights on selected KITTI and nuScenes trajectories. These are explicitly bounded single-tracklet illustrations, not the 249-tracklet main evaluation.

Thirteen small NPZ files are included under `results/` (about 0.3 MB total). They contain per-frame ground truth, predictions, 3D IoU, center error, and frame identifiers. You can inspect them without downloading a dataset or installing a tracker.

## Requirements for new inference or point-cloud rendering

- Packages in `requirements-qualitative.txt` and a suitable PyTorch build.
- KITTI tracking `data_tracking_velodyne`, `data_tracking_label_2`, and `data_tracking_calib`.
- nuScenes samples/sweeps and the corresponding metadata directory.
- Official Open3DSOT, STNet, CXTrack, and TrackAny3D repositories and compatible checkpoints.

Set these variables before running:

```bash
export PCSOT_KITTI_ROOT=/path/to/kitti/tracking
export PCSOT_NUSCENES_ROOT=/path/to/nuscenes
export PCSOT_NUSCENES_METADATA_DIR=/path/to/nuscenes/metadata
export PCSOT_OPEN3DSOT_DIR=$PWD/external/Open3DSOT-main
export PCSOT_CXTRACK_DIR=$PWD/external/cxtrack3d-main
export PCSOT_STNET_DIR=$PWD/external/STNet-main
export PCSOT_TRACKANY3D_DIR=$PWD/external/TrackAny3D-master
```

`data_loader.py` resolves metadata through `PCSOT_NUSCENES_METADATA_DIR`; `PCSOT_NUSCENES_VERSION` can instead name a subdirectory beneath the dataset root. There is no fixed local absolute path.

## Run the original qualitative examples

From the repository root:

```bash
python qualitative/run_inference.py --help
python qualitative/run_cxtrack.py --help
python qualitative/run_stnet.py --help
python qualitative/run_trackany.py --help
```

Each help message lists its checkpoint, configuration, dataset, category, and output arguments. Output NPZ files should be written under `qualitative/results/` using the existing method/tracklet names if the renderer is to find them.

The original three illustrations use pure-PyTorch CPU fallbacks (torch 2.13 in the disclosed illustrative environment). They are not claimed to be original-CUDA measurements. The multi-tracklet main experiments separately compile and validate the original CUDA operators; see `../evaluation/README.md`.

## Render Figures 8–11

```bash
python qualitative/render_qual2_en.py
```

Raw datasets are required even though result NPZ files are included, because the renderer reads the original scans to display point-cloud backgrounds. KITTI camera-coordinate predictions are transformed into the common LiDAR BEV frame using the actual scene calibration. The English renderer writes figures to `output/figures/`.

## Inspect a saved result without raw data

```python
import numpy as np

with np.load('qualitative/results/cxtrack_kitti_car_tk25.npz', allow_pickle=True) as result:
    print(result.files)
    print('IoU:', result['iou'])
    print('Center error:', result['ce'])
```

## File map

| File | Purpose |
|---|---|
| `metrics3d.py` | Standalone 3D IoU, BEV-corner, and polygon-clipping functions |
| `data_loader.py` | KITTI tracking and nuScenes sequence loaders |
| `env_setup.py` | Tracker imports and explicitly labelled CPU fallbacks |
| `run_inference.py` | BAT/M2-Track inference |
| `run_cxtrack.py`, `run_stnet.py`, `run_trackany.py` | Other tracker runners |
| `render_qual2_en.py` | English qualitative figures |
| `paths.py` | Environment-variable-driven paths |
| `results/*.npz` | Compact per-frame outputs for the three illustrative trajectories |
