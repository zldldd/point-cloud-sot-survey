# Multi-tracklet evaluation and original-CUDA checks

This directory contains the inference, selection, aggregation, point-cloud rendering, and CUDA-comparison code used for the manuscript's multi-tracklet experiments. The static CSV/JSON results are in `../data/evaluation/`.

Most users should start with the CPU-only commands in the root README. The commands below require raw datasets, official tracker source trees, compatible checkpoints, and (for `--original-cuda`) a working CUDA compiler.

## External resources

Arrange the official projects as follows, or set the corresponding environment variables in `qualitative/paths.py`:

| Expected path | Purpose |
|---|---|
| `external/Open3DSOT-main/` | BAT and M2-Track |
| `external/STNet-main/` | STNet and its voxelization source |
| `external/cxtrack3d-main/` | CXTrack |
| `external/TrackAny3D-master/` | TrackAny3D |
| `external/trackany_ckpt/` | TrackAny3D KITTI/nuScenes checkpoints |
| `external/Pointnet2_PyTorch/` | Original PointNet++ operators |

For the PointNet++ comparison, use `https://github.com/erikwijmans/Pointnet2_PyTorch` at commit `b5ceb6d9ca0467ea34beb81023f96ee82228f626`. Follow each tracker's own license and checkpoint instructions; no third-party weights are bundled here.

The runners look for the checkpoint layouts used in the reported experiments: Open3DSOT `pretrained_models/`, CXTrack `pretrained/`, STNet `results/kitti_<category>/netR_30.pth`, and TrackAny3D `kitti.ckpt`/`nuscenes.ckpt`. Adjust paths if an official release changes its file layout.

## Configure paths

Linux/macOS example:

```bash
export PCSOT_KITTI_ROOT=/path/to/kitti/tracking
export PCSOT_NUSCENES_ROOT=/path/to/nuscenes
export PCSOT_NUSCENES_METADATA_DIR=/path/to/nuscenes/metadata
export PCSOT_RESULTS_DIR=$PWD/results/multitracklet
export PCSOT_CUDA_BIN=$PWD/external/cuda_extensions
```

On Windows, set the same variables with PowerShell `$env:PCSOT_KITTI_ROOT="..."` or the system environment dialog. The metadata directory must contain `instance.json`, `sample.json`, `sample_annotation.json`, `sample_data.json`, `ego_pose.json`, and the other standard nuScenes tables. No machine-specific dataset path is hard-coded.

Install dependencies and a platform-appropriate PyTorch build separately:

```bash
python -m pip install -r requirements.txt -r requirements-qualitative.txt
# Install PyTorch using the selector at https://pytorch.org/get-started/locally/
```

## Build the inventory and measure point density

```bash
python evaluation/build_manifest.py
python evaluation/enrich_density.py
```

KITTI includes every contiguous tracklet with at least ten annotated frames in scenes 0019/0020. nuScenes selection uses length, first-frame ego-relative distance, and mean-displacement strata, scene round-robin, and deterministic fill with seed 20261209. The shipped inventory is the reference for the manuscript: regenerating it from another data release can produce a different eligible set.

## Run inference

Examples from the repository root:

```bash
python evaluation/run_open3dsot.py --model bat --dataset kitti --category Car --device cuda:0 --original-cuda
python evaluation/run_open3dsot.py --model m2track --dataset nuscenes --category Car --device cuda:0 --original-cuda
python evaluation/run_stnet.py --category Car --device cuda:0 --original-cuda
python evaluation/run_cxtrack.py --category Pedestrian --device cuda:0 --original-cuda
python evaluation/run_trackany.py --dataset kitti --device cuda:0 --original-cuda
python evaluation/run_trackany.py --dataset nuscenes --device cuda:0 --original-cuda
```

Use `--max-tracklets`, `--max-frames`, or the supported single-tracklet option for debugging only. The aggregation script discards records shorter than the manifest length, so smoke tests cannot silently enter the main summary. Completed NPZ files are skipped; do not mix results from different code/weight/backend configurations in one output directory.

Without `--original-cuda`, runners use the separately labelled PyTorch fallback path. Fallback outputs are for paired sensitivity analysis, not for the 19 main result cells.

## Aggregate results

```bash
python evaluation/aggregate_results.py \
  --manifest data/evaluation/manifest_enriched.csv \
  --results results/multitracklet \
  --output output/analysis
```

This produces coverage, frame-weighted and tracklet-macro metrics, 5,000 complete-tracklet bootstrap intervals, condition strata, failure/recovery proxies, and paired backend differences. If per-tracklet results are unavailable, inspect the shipped `data/evaluation/analysis/` files or run the CPU-only Figure 12 script instead.

## Original CUDA comparison

```bash
# Reproduce the reported driver-JIT setup when the toolchain requires it:
export PCSOT_ALLOW_DRIVER_JIT=1
export TORCH_CUDA_ARCH_LIST='8.0+PTX'
python evaluation/cuda_operator_comparison.py
```

The reported environment is RTX 4090, PyTorch 2.9.1+cu126, NVCC 11.5, and `8.0+PTX` driver JIT. The version guard is bypassed only when `PCSOT_ALLOW_DRIVER_JIT=1`; otherwise the normal PyTorch toolchain check remains active. The script records the actual runtime versions in its new output summary.

Compiled `_ext` and `_backend4` modules are copied to `PCSOT_CUDA_BIN` for subsequent `--original-cuda` inference. Binaries and build trees are Git-ignored. One hundred checks cover sampling, gather/grouping, ball query, three-neighbor search, interpolation, and STNet voxelization forward/backward operations. The 10 old-fallback ball-query discrepancies arise from distance sorting versus CUDA input order; the corrected input-order fallback matches the corresponding original-CUDA checks.

## Render covariate-selected cases

```bash
python evaluation/render_cases.py
```

This requires the raw datasets and per-tracklet NPZ arrays for the fixed cases in `data/evaluation/analysis/selected_cases.json`. It writes `output/figures/fig13_covariate_cases.png` and a point-cloud validation report. All 24 panels contain raw scans. Empty-target frames are marked and shown with a wider field of view; no points are synthesized.
