# Qualitative real-scene experiments (fig08–fig11)

This folder reproduces the qualitative comparisons of the paper: five
representative trackers — **BAT** (ICCV 2021), **M2-Track** (CVPR 2022),
**STNet** (ECCV 2022), **CXTrack** (CVPR 2023) and **TrackAny3D** (ICCV 2025) —
run with their **official pretrained weights** on real-world **KITTI tracking**
and **nuScenes mini** sequences, covering similarity matching, motion-centric,
Siamese-Transformer, contextual-Transformer and category-unification routes.

## What it does

1. **Inference** — run each official tracker frame-by-frame on a hand-picked
   tracklet and record per-frame ground truth / prediction / 3D IoU / center
   error into `results/*.npz`.
2. **Rendering** — draw the BEV qualitative comparisons (fig08–fig10) and the
   frame-wise error curves (fig11).

The per-tracklet results already committed in `results/` were produced this
way; `render_qual2_en.py` re-renders the figures from them.

## Requirements

This pipeline is **not reproducible in a bare environment**. You need:

* Python 3.8+ and the packages in [`requirements.txt`](requirements.txt);
* a **PyTorch** build matching your platform (`pip install torch --index-url https://download.pytorch.org/whl/cu118`);
* the **raw datasets**:
  * KITTI tracking — `data_tracking_velodyne`, `data_tracking_label_2`,
    `data_tracking_calib` (set `PCSOT_KITTI_ROOT`);
  * nuScenes mini — the `v1.0-mini` split (set `PCSOT_NUSCENES_ROOT`);
* the **official tracker repositories** and their **pretrained weights**
  (set `PCSOT_OPEN3DSOT_DIR`, `PCSOT_CXTRACK_DIR`, `PCSOT_STNET_DIR`,
  `PCSOT_TRACKANY3D_DIR`), e.g.:

```bash
export PCSOT_KITTI_ROOT=/path/to/kitti_tracking
export PCSOT_NUSCENES_ROOT=/path/to/nuscenes
export PCSOT_OPEN3DSOT_DIR=$PWD/external/Open3DSOT-main
export PCSOT_CXTRACK_DIR=$PWD/external/cxtrack3d-main
export PCSOT_STNET_DIR=$PWD/external/STNet-main
export PCSOT_TRACKANY3D_DIR=$PWD/external/TrackAny3D-master
```

All paths can also be configured in [`paths.py`](paths.py).

> Note: several official CUDA custom operators (PointNet++ FPS / ball query /
> grouping, pytorch3d kNN, CUDA voxelization) were replaced with equivalent
> pure-PyTorch implementations so that inference runs on CPU. Set the
> corresponding environment variables and run the runners as described below.

## Reproduce

### 1. Run inference

```bash
# BAT / M2-Track (Open3DSOT)
python run_inference.py --model bat      --dataset kitti --category Car \
    --ckpt <path/to/bat.ckpt> --cfg <path/to/config.yaml> --out results/bat_kitti_car.npz
python run_inference.py --model m2track --dataset nuscenes --category car \
    --ckpt <path/to/mmtrack.ckpt> --cfg <path/to/config.yaml> --out results/m2_nusc_car.npz

# CXTrack / STNet / TrackAny3D
python run_cxtrack.py   --ckpt <cxtrack_kitti_*.ckpt> --out results/cxtrack_kitti_car.npz
python run_stnet.py     --ckpt <netR_30.pth>          --out results/stnet_kitti_car.npz
python run_trackany.py  --ckpt <kitti.ckpt>           --out results/trackany_kitti_car.npz
```

See the `--help` of each runner for the full argument list.

### 2. Render the figures

```bash
# English renderer (recommended for the paper): fig08–fig11
python render_qual2_en.py

# Chinese renderer
python render_qual2.py
```

Figures are written to `output/figures/` at the repository root; the summary
tables (`table10_real_frame_errors.csv`, `table11_real_summary.csv`) are
written to `output/tables/`.

### 3. Inspect the results without re-running

```python
import numpy as np
z = np.load("results/cxtrack_kitti_car_tk25.npz", allow_pickle=True)
print(z.files)          # ['gt', 'pred', 'iou', 'ce', 'frame_id']
print(z["iou"], z["ce"])
```

## File map

| File | Purpose |
|------|---------|
| `metrics3d.py` | Standalone 3D IoU / BEV-corner / polygon-clip metrics |
| `data_loader.py` | KITTI tracking and nuScenes mini sequence loaders (replicates the Open3DSOT pipeline) |
| `env_setup.py` | Adds a tracker repository to `sys.path` before importing its models |
| `run_inference.py` | BAT / M2-Track evaluation with checkpoint stubbing and resume |
| `run_cxtrack.py` / `run_stnet.py` / `run_trackany.py` | CXTrack / STNet / TrackAny3D evaluation |
| `render_qual2_en.py` | English qualitative figures fig08–fig11 |
| `render_qual2.py` | Chinese qualitative figures fig08–fig11 |
| `paths.py` | Environment-variable-driven path configuration |
